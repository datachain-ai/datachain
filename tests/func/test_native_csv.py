"""Parity and edge-case tests for native CSV ingestion."""

from pathlib import Path

import pytest

import datachain as dc
from datachain.query.parquet import NativeScanDeclined


@pytest.fixture(autouse=True)
def _require_native_csv(test_session):
    if not test_session.catalog.warehouse.supports_local_native_scan:
        pytest.skip("Warehouse does not support local native CSV ingestion")


def _run_both(fn, session):
    native = fn(session, "require")
    py = fn(session, "off")
    assert native == py
    return native


def test_native_csv_basic_quotes_nulls_and_projection(tmp_path, test_session):
    (tmp_path / "a.csv").write_text(
        'id,name,score,flag\n1,alice,1.5,true\n2,"bob, jr",NA,false\n3,,3.25,\n',
        encoding="utf-8",
    )
    (tmp_path / "b.csv").write_text(
        'id,name,score,flag\n4,"carol ""c""",4.0,true\n5,NULL,nan,false\n',
        encoding="utf-8",
    )

    def _q(session, mode):
        return (
            dc.read_csv(
                tmp_path.as_uri(),
                source=False,
                session=session,
                settings={"native_scan": mode},
            )
            .order_by("id")
            .to_list("id", "name", "flag")
        )

    assert _run_both(_q, test_session) == [
        (1, "alice", True),
        (2, "bob, jr", False),
        (3, None, None),
        (4, 'carol "c"', True),
        (5, None, False),
    ]

    # Projection pushdown + source.file.path without source.index
    def _q_src(session, mode):
        rows = (
            dc.read_csv(
                tmp_path.as_uri(),
                source=True,
                session=session,
                settings={"native_scan": mode},
            )
            .select("id", "source.file.path")
            .order_by("id")
            .to_list("id", "source.file.path")
        )
        return [(r[0], Path(r[1]).name) for r in rows]

    assert _run_both(_q_src, test_session) == [
        (1, "a.csv"),
        (2, "a.csv"),
        (3, "a.csv"),
        (4, "b.csv"),
        (5, "b.csv"),
    ]


def test_native_csv_no_header_tsv_and_column_types(tmp_path, test_session):
    tsv = tmp_path / "data.tsv"
    tsv.write_text("00123\talice\t10\n00456\tbob\t20\n", encoding="utf-8")

    def _q(session, mode):
        return (
            dc.read_csv(
                tsv.as_uri(),
                delimiter="\t",
                header=False,
                output={"zip": str, "name": str, "age": int},
                column_types={"zip": "string"},
                source=False,
                session=session,
                settings={"native_scan": mode},
            )
            .order_by("age")
            .to_list("zip", "name", "age")
        )

    assert _run_both(_q, test_session) == [
        ("00123", "alice", 10),
        ("00456", "bob", 20),
    ]


def test_native_csv_delta_incremental(tmp_path, test_session, monkeypatch):
    (tmp_path / "f1.csv").write_text("id,v\n1,a\n2,b\n", encoding="utf-8")
    (tmp_path / "f2.csv").write_text("id,v\n3,c\n", encoding="utf-8")

    wh = test_session.catalog.warehouse
    inserted: list[list[str]] = []
    orig_insert = wh.insert_native_files

    def spy(table, plan, batch, *, first_id=1):
        inserted.append([f.uri for f in batch.files])
        return orig_insert(table, plan, batch, first_id=first_id)

    monkeypatch.setattr(wh, "supports_single_pass_native_copy", False)
    monkeypatch.setattr(wh, "insert_native_files", spy)

    def _run():
        return (
            dc.read_csv(
                tmp_path.as_uri(),
                delta=True,
                delta_on="file.path",
                delta_result_on="source.file.path",
                update=True,
                session=test_session,
                settings={"native_scan": "require"},
            )
            .select("id", "v", "source.file.path")
            .save("delta_csv_ds")
        )

    ds1 = _run()
    assert sum(len(b) for b in inserted) == 2
    assert sorted(ds1.to_list("id", "v")) == [(1, "a"), (2, "b"), (3, "c")]

    inserted.clear()
    (tmp_path / "f3.csv").write_text("id,v\n4,d\n", encoding="utf-8")
    ds2 = _run()
    assert sum(len(b) for b in inserted) == 1
    assert sorted(ds2.to_list("id", "v")) == [(1, "a"), (2, "b"), (3, "c"), (4, "d")]


def test_native_csv_declines_cleanly_on_unsupported_options_and_malformed(
    tmp_path, test_session
):
    # 1. ignore_empty_lines=False declines cleanly to Python
    single = tmp_path / "single.csv"
    single.write_text("a\nx\n\ny\n", encoding="utf-8")
    with pytest.raises(NativeScanDeclined, match="ignore_empty_lines"):
        dc.read_csv(
            single.as_uri(),
            source=False,
            parse_options={"ignore_empty_lines": False},
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("a")
    assert dc.read_csv(
        single.as_uri(),
        source=False,
        parse_options={"ignore_empty_lines": False},
        session=test_session,
        settings={"native_scan": "auto"},
    ).to_values("a") == ["x", None, "y"]

    # 2. source.index works natively on CSV (both single-file and multi-file)
    basic = tmp_path / "basic"
    basic.mkdir()
    (basic / "a.csv").write_text("id,v\n1,a\n2,b\n", encoding="utf-8")
    (basic / "b.csv").write_text("id,v\n3,c\n4,d\n5,e\n", encoding="utf-8")

    def _q_idx(session, mode):
        rows = (
            dc.read_csv(
                basic.as_uri(),
                source=True,
                session=session,
                settings={"native_scan": mode},
            )
            .order_by("id")
            .to_list("id", "source.index", "source.file.path")
        )
        return [(r[0], r[1], Path(r[2]).name) for r in rows]

    assert _run_both(_q_idx, test_session) == [
        (1, 0, "a.csv"),
        (2, 1, "a.csv"),
        (3, 0, "b.csv"),
        (4, 1, "b.csv"),
        (5, 2, "b.csv"),
    ]


def test_native_csv_p0_p1_regressions(tmp_path, test_session):
    import gzip

    # 1. Single-column CSV with blank lines falls back to Python (no extra None row)
    one_col = tmp_path / "one.csv"
    one_col.write_text("x\n1\n\n2\n", encoding="utf-8")
    with pytest.raises(NativeScanDeclined, match="single-column"):
        dc.read_csv(
            one_col.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_values("x")
    assert dc.read_csv(
        one_col.as_uri(),
        source=False,
        session=test_session,
        settings={"native_scan": "auto"},
    ).to_values("x") == [1, 2]

    # 2. Unsupported compressed .csv.bz2 declines cleanly to Python
    import bz2

    bz2_path = tmp_path / "comp.csv.bz2"
    bz2_path.write_bytes(bz2.compress(b"id,v\n1,a\n2,b\n"))
    with pytest.raises(NativeScanDeclined, match="compressed CSV"):
        dc.read_csv(
            bz2_path.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("id", "v")
    assert sorted(
        dc.read_csv(
            bz2_path.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": "auto"},
        ).to_list("id", "v")
    ) == [(1, "a"), (2, "b")]

    # 3. Multi-file CSV with source=True preserves deterministic sys.id row order
    ord_dir = tmp_path / "ord"
    ord_dir.mkdir()
    (ord_dir / "f0.csv").write_text(
        "id,v\n" + "".join(f"{i},a{i}\n" for i in range(2000)), encoding="utf-8"
    )
    (ord_dir / "f1.csv").write_text(
        "id,v\n" + "".join(f"{i},b{i}\n" for i in range(2000, 4000)), encoding="utf-8"
    )
    no_src = (
        dc.read_csv(
            ord_dir.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": "require"},
        )
        .settings(sys=True)
        .order_by("sys.id")
        .to_list("sys.id", "id")
    )
    with_src = (
        dc.read_csv(
            ord_dir.as_uri(),
            source=True,
            session=test_session,
            settings={"native_scan": "require"},
        )
        .settings(sys=True)
        .select("sys.id", "id", "source.file.path")
        .order_by("sys.id")
        .to_list("sys.id", "id")
    )
    assert with_src == no_src

    # 4. escape_char and invalid_row_handler decline cleanly at planning time
    esc = tmp_path / "esc.csv"
    esc.write_text("id,s\n1,a\\xb\n", encoding="utf-8")
    with pytest.raises(NativeScanDeclined, match="escape_char"):
        dc.read_csv(
            esc.as_uri(),
            source=False,
            parse_options={"escape_char": "\\", "double_quote": False},
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("id", "s")
    with pytest.raises(NativeScanDeclined, match="invalid_row_handler"):
        dc.read_csv(
            esc.as_uri(),
            source=False,
            parse_options={"invalid_row_handler": lambda _row: "skip"},
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("id", "s")

    # 5. Strict int/bool parsing rejects '1.5' and 'yes' past the 1 MB inference block
    pad = "x" * 100
    bad_int = tmp_path / "bad_int.csv"
    bad_int.write_text(
        "id,n,pad\n" + f"1,10,{pad}\n" * 11_000 + f"2,1.5,{pad}\n",
        encoding="utf-8",
    )
    with pytest.raises(NativeScanDeclined):
        dc.read_csv(
            bad_int.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("id", "n")

    bad_bool = tmp_path / "bad_bool.csv"
    bad_bool.write_text(
        "id,b,pad\n" + f"1,true,{pad}\n" * 11_000 + f"2,yes,{pad}\n",
        encoding="utf-8",
    )
    with pytest.raises(NativeScanDeclined):
        dc.read_csv(
            bad_bool.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("id", "b")

    # 6. Strict float rejects '1_0' past 1 MB, .csv.gzip runs natively, float32 declines
    bad_flt = tmp_path / "bad_flt.csv"
    bad_flt.write_text(
        "id,f,pad\n" + f"1,1.5,{pad}\n" * 11_000 + f"2,1_0,{pad}\n",
        encoding="utf-8",
    )
    with pytest.raises(NativeScanDeclined):
        dc.read_csv(
            bad_flt.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("id", "f")

    gzip_path = tmp_path / "comp.csv.gzip"
    gzip_path.write_bytes(gzip.compress(b"id,v\n1,a\n2,b\n"))
    assert sorted(
        dc.read_csv(
            gzip_path.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("id", "v")
    ) == [(1, "a"), (2, "b")]

    f32_path = tmp_path / "f32.csv"
    f32_path.write_text("id,x\n1,0.1\n", encoding="utf-8")
    with pytest.raises(NativeScanDeclined, match="unsupported native CSV type"):
        dc.read_csv(
            f32_path.as_uri(),
            source=False,
            column_types={"x": "float32"},
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("id", "x")


def test_native_csv_leading_blank_line_float_whitespace_and_pii_redaction(
    tmp_path, test_session
):
    # 1. Leading blank line before CSV header (plain and UTF-8 BOM) declines to Python
    for fname, raw in (
        ("lead_blank.csv", b"\nname,city\nann,NYC\n"),
        ("lead_blank_bom.csv", b"\xef\xbb\xbf\r\nname,city\nann,NYC\n"),
    ):
        p = tmp_path / fname
        p.write_bytes(raw)
        with pytest.raises(
            NativeScanDeclined, match="leading blank line before CSV header"
        ):
            dc.read_csv(
                p.as_uri(),
                source=False,
                session=test_session,
                settings={"native_scan": "require"},
            ).to_list("name", "city")
        assert dc.read_csv(
            p.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": "auto"},
        ).to_list("name", "city") == [("ann", "NYC")]

    # 2. Quoted "\n3.0\n" float token is rejected natively (matches PyArrow)
    pad = "x" * 100
    nl_flt = tmp_path / "nl_flt.csv"
    nl_flt.write_text(
        "id,f,pad\n" + f"1,1.5,{pad}\n" * 11_000 + f'2,"\n3.0\n",{pad}\n',
        encoding="utf-8",
    )
    with pytest.raises(NativeScanDeclined, match="local native csv scan failed"):
        dc.read_csv(
            nl_flt.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("id", "f")

    # 3. Malformed CSV row PII content must NOT leak into NativeScanDeclined
    pii_marker = "PII_ROW_MARKER_999_88_7777"
    pii_csv = tmp_path / "pii_malformed.csv"
    pii_csv.write_text(
        "id,note,pad\n"
        + f"1,ok,{pad}\n" * 11_000
        + f"2,{pii_marker},extra_unexpected_col,{pad}\n",
        encoding="utf-8",
    )
    with pytest.raises(NativeScanDeclined) as exc_info:
        dc.read_csv(
            pii_csv.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("id", "note")
    assert pii_marker not in str(exc_info.value)
    assert "local native csv scan failed:" in str(exc_info.value)


def test_native_csv_fast_parse_int_and_float_parity(tmp_path, test_session):
    import math

    # 1. Valid tricky INT tokens (canonical, leading zeros, -0, space/tab, hex)
    valid_ints = [
        "0",
        "1",
        "-1",
        "9223372036854775807",
        "-9223372036854775808",
        "00",
        "01",
        "-0",
        " 42 ",
        "\t42\t",
        " -7 ",
        "0x10",
        "0X10",
        "0x1e",
        "0x1E",
        "0xb1",
        "0xB1",
        " 0x1e ",
        "\t0X1B\t",
        "0x0000000000000001",
        "0x7fffffffffffffff",
        "",
        "NA",
        "NULL",
    ]
    int_csv = tmp_path / "valid_ints.csv"
    int_csv.write_text(
        "id,x\n" + "".join(f"{i},{tok}\n" for i, tok in enumerate(valid_ints)),
        encoding="utf-8",
    )

    def _q_int(session, mode):
        return (
            dc.read_csv(
                int_csv.as_uri(),
                column_types={"id": "int64", "x": "int64"},
                source=False,
                session=session,
                settings={"native_scan": mode},
            )
            .order_by("id")
            .to_list("id", "x")
        )

    int_rows = _run_both(_q_int, test_session)
    assert len(int_rows) == len(valid_ints)
    assert int_rows[13] == (13, 30)  # 0x1e

    # 2. Unsigned 64-bit hex wrap declines natively and falls back cleanly in auto
    wrap_csv = tmp_path / "wrap_hex.csv"
    wrap_csv.write_text("id,x\n1,0x8000000000000000\n", encoding="utf-8")
    with pytest.raises(NativeScanDeclined):
        dc.read_csv(
            wrap_csv.as_uri(),
            column_types={"id": "int64", "x": "int64"},
            source=False,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("id", "x")
    assert dc.read_csv(
        wrap_csv.as_uri(),
        column_types={"id": "int64", "x": "int64"},
        source=False,
        session=test_session,
        settings={"native_scan": "auto"},
    ).to_list("id", "x") == [(1, -9223372036854775808)]

    # 3. Valid tricky FLOAT tokens (scientific, inf, nan, space/tab, nulls)
    valid_flts = [
        "0",
        "-0.0",
        "+1.5",
        ".5",
        "1.",
        "1e5",
        "1.5E-3",
        " 1.5 ",
        "\t2.5\t",
        "inf",
        "-inf",
        "+inf",
        "infinity",
        "-infinity",
        "NAN",
        "+nan",
        "",
        "nan",
        "NaN",
        "NULL",
    ]
    flt_csv = tmp_path / "valid_flts.csv"
    flt_csv.write_text(
        "id,x\n" + "".join(f"{i},{tok}\n" for i, tok in enumerate(valid_flts)),
        encoding="utf-8",
    )

    def _q_flt(session, mode):
        rows = (
            dc.read_csv(
                flt_csv.as_uri(),
                column_types={"id": "int64", "x": "float64"},
                source=False,
                session=session,
                settings={"native_scan": mode},
            )
            .order_by("id")
            .to_list("id", "x")
        )
        return [
            (i, "NaN" if isinstance(v, float) and math.isnan(v) else v) for i, v in rows
        ]

    _run_both(_q_flt, test_session)


def test_native_csv_rejects_invalid_int_and_float_tokens(tmp_path, test_session):
    """Every token PyArrow rejects past the schema-inference block must be
    rejected natively by DuckDB (never silently rounded or coerced)."""
    import io

    import pyarrow as pa
    import pyarrow.csv as pcsv

    invalid_ints = [
        "1.0",
        "1.5",
        "1.9",
        ".5",
        "1.",
        "1e5",
        "1E5",
        "1e0",
        "1e-2",
        "+1",
        "+0",
        "1_000",
        "0x1_0",
        "0b10",
        "0B10",
        "0o10",
        "0x00000000000000001",
        "0X00000000000000001",
        "-0x10",
        "+0x10",
        "0x",
        "\n42",
        "42\n",
        "\r42",
        "\x0b42",
        "\x0c42",
        "9223372036854775808",
        "-9223372036854775809",
        "abc",
        " ",
    ]
    invalid_floats = [
        "1_000",
        "1_000.5",
        "1.5_0",
        "1e1_0",
        "+-0",
        "+-1",
        "+-1.5",
        " +-1.5 ",
        "+-inf",
        "+-nan",
        "-+1.5",
        "++1.5",
        "--1.5",
        "\n1.5",
        "1.5\n",
        "\r1.5",
        "\x0b1.5",
        "\x0c1.5",
        " \n1.5 ",
        "0x1p2",
        "0x10",
        "abc",
        " ",
    ]
    pad = "x" * 100
    for kind, col_t, pa_t, ok_val, tokens in (
        ("int", "int64", pa.int64(), "10", invalid_ints),
        ("flt", "float64", pa.float64(), "1.5", invalid_floats),
    ):
        prefix = "id,x,p\n" + f"1,{ok_val},{pad}\n" * 11_000
        for idx, tok in enumerate(tokens):
            cell = (
                '"' + tok.replace('"', '""') + '"'
                if any(c in tok for c in '",\n\r')
                else tok
            )
            # Confirm two-sided parity: PyArrow itself rejects every token.
            with pytest.raises(pa.ArrowInvalid):
                pcsv.read_csv(
                    io.BytesIO(f"id,x\n1,{cell}\n".encode()),
                    convert_options=pcsv.ConvertOptions(
                        column_types={"id": pa.int64(), "x": pa_t}
                    ),
                )
            p = tmp_path / f"bad_{kind}_{idx}.csv"
            p.write_text(f"{prefix}2,{cell},{pad}\n", encoding="utf-8")
            with pytest.raises(
                NativeScanDeclined, match="local native csv scan failed:"
            ):
                dc.read_csv(
                    p.as_uri(),
                    column_types={"id": "int64", "x": col_t, "p": "string"},
                    source=False,
                    session=test_session,
                    settings={"native_scan": "require"},
                ).to_list("id", "x")
            p.unlink()


def test_native_csv_file_row_number_col_and_unprojected_output_validation(
    tmp_path, test_session
):
    # 1. Physical column named 'file_row_number' works natively with source=True on CSV
    frn = tmp_path / "frn.csv"
    frn.write_text("file_row_number,v\n10,a\n20,b\n", encoding="utf-8")

    def _q_frn(session, mode):
        rows = (
            dc.read_csv(
                frn.as_uri(),
                source=True,
                session=session,
                settings={"native_scan": mode},
            )
            .select("file_row_number", "source.file.path")
            .order_by("file_row_number")
            .to_list("file_row_number", "source.file.path")
        )
        return [(r[0], Path(r[1]).name) for r in rows]

    assert _run_both(_q_frn, test_session) == [(10, "frn.csv"), (20, "frn.csv")]

    # 2. Explicit output= (projectable=False) still validates projected-out columns
    pad = "x" * 100
    bad_unproj = tmp_path / "bad_unproj.csv"
    bad_unproj.write_text(
        "id,bad_int,p\n" + f"1,10,{pad}\n" * 11_000 + f"2,NOT_AN_INT,{pad}\n",
        encoding="utf-8",
    )
    with pytest.raises(NativeScanDeclined, match="local native csv scan failed:"):
        dc.read_csv(
            bad_unproj.as_uri(),
            output={"id": int | None, "bad_int": int | None, "p": str | None},
            source=False,
            session=test_session,
            settings={"native_scan": "require"},
        ).select("id").to_list("id")


def test_read_csv_uniform_schema_o1_discovery_and_native_parity(
    tmp_path, test_session, monkeypatch
):
    """uniform_schema=True inspects only 1 CSV file during schema discovery (O(1))
    and runs natively with full parity against native_scan='off'."""
    import datachain.lib.arrow as arrow_mod

    n_files = 12
    for i in range(n_files):
        (tmp_path / f"part_{i:02d}.csv").write_text(
            f"id,name,score\n{i * 2},u{i}_a,{i + 0.5}\n{i * 2 + 1},u{i}_b,{i + 1.5}\n",
            encoding="utf-8",
        )

    opened: list[str] = []
    orig_file_dataset = arrow_mod.file_dataset

    def spy_file_dataset(file, *args, **kwargs):
        opened.append(file.path)
        return orig_file_dataset(file, *args, **kwargs)

    monkeypatch.setattr(arrow_mod, "file_dataset", spy_file_dataset)

    # Default uniform_schema=False opens all N files during schema discovery.
    _ = dc.read_csv(tmp_path.as_uri(), source=False, session=test_session)
    assert len(opened) == n_files

    # uniform_schema=True opens ONLY 1 file during schema discovery.
    opened.clear()
    chain_req = dc.read_csv(
        tmp_path.as_uri(),
        source=False,
        uniform_schema=True,
        session=test_session,
        settings={"native_scan": "require"},
    )
    assert len(opened) == 1
    native_rows = chain_req.order_by("id").to_list("id", "name", "score")
    assert len(opened) == 1  # Native scan never falls back to PyArrow.

    py_rows = (
        dc.read_csv(
            tmp_path.as_uri(),
            source=False,
            uniform_schema=True,
            session=test_session,
            settings={"native_scan": "off"},
        )
        .order_by("id")
        .to_list("id", "name", "score")
    )
    assert native_rows == py_rows
    assert len(native_rows) == n_files * 2

    # source=True (including source.index and source.file.path) runs natively
    def _q_src(session, mode):
        rows = (
            dc.read_csv(
                tmp_path.as_uri(),
                source=True,
                uniform_schema=True,
                session=session,
                settings={"native_scan": mode},
            )
            .order_by("id")
            .to_list("id", "source.index", "source.file.path")
        )
        return [(r[0], r[1], Path(r[2]).name) for r in rows]

    src_rows = _run_both(_q_src, test_session)
    assert len(src_rows) == n_files * 2
    assert all(r[1] in (0, 1) for r in src_rows)


def test_read_csv_uniform_schema_header_and_type_mismatches(tmp_path, test_session):
    """Mismatched headers/order/types across files never corrupt data under
    uniform_schema=True: native scan declines cleanly and auto matches Python."""
    import pyarrow as pa

    # 1. Swapped header order (a,b vs b,a) must NOT bind positionally!
    swapped = tmp_path / "swapped"
    swapped.mkdir()
    (swapped / "1.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (swapped / "2.csv").write_text("b,a\n20,10\n", encoding="utf-8")

    with pytest.raises(NativeScanDeclined, match="CSV header mismatch"):
        dc.read_csv(
            swapped.as_uri(),
            source=False,
            uniform_schema=True,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("a", "b")

    auto_rows = (
        dc.read_csv(
            swapped.as_uri(),
            source=False,
            uniform_schema=True,
            session=test_session,
            settings={"native_scan": "auto"},
        )
        .order_by("a")
        .to_list("a", "b")
    )
    py_rows = (
        dc.read_csv(
            swapped.as_uri(),
            source=False,
            uniform_schema=True,
            session=test_session,
            settings={"native_scan": "off"},
        )
        .order_by("a")
        .to_list("a", "b")
    )
    assert auto_rows == py_rows == [(1, 2), (10, 20)]

    # 2. Different header names (a,b vs x,y) decline and match Python
    diff_names = tmp_path / "diff_names"
    diff_names.mkdir()
    (diff_names / "1.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (diff_names / "2.csv").write_text("x,y\n10,20\n", encoding="utf-8")

    with pytest.raises(NativeScanDeclined, match="CSV header mismatch"):
        dc.read_csv(
            diff_names.as_uri(),
            source=False,
            uniform_schema=True,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("a", "b")
    assert dc.read_csv(
        diff_names.as_uri(),
        source=False,
        uniform_schema=True,
        session=test_session,
        settings={"native_scan": "auto"},
    ).order_by("a").to_list("a", "b") == dc.read_csv(
        diff_names.as_uri(),
        source=False,
        uniform_schema=True,
        session=test_session,
        settings={"native_scan": "off"},
    ).order_by("a").to_list("a", "b")

    # 3. Quoted identical header and header-only file (with newline) succeed natively
    good = tmp_path / "good"
    good.mkdir()
    (good / "1.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (good / "2.csv").write_text('"a","b"\n3,4\n', encoding="utf-8")
    (good / "3.csv").write_text("a,b\n", encoding="utf-8")

    def _q_good(session, mode):
        return (
            dc.read_csv(
                good.as_uri(),
                source=False,
                uniform_schema=True,
                session=session,
                settings={"native_scan": mode},
            )
            .order_by("a")
            .to_list("a", "b")
        )

    assert _run_both(_q_good, test_session) == [(1, 2), (3, 4)]

    # 4. Type mismatch in file 2 (float 1.5 in int column) declines cleanly
    bad_type = tmp_path / "bad_type"
    bad_type.mkdir()
    (bad_type / "1.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (bad_type / "2.csv").write_text("a,b\n1.5,4\n", encoding="utf-8")

    with pytest.raises(NativeScanDeclined, match="local native csv scan failed"):
        dc.read_csv(
            bad_type.as_uri(),
            source=False,
            uniform_schema=True,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("a", "b")

    # 5. Header-only without newline and empty file decline and match PyArrow error
    for sub_name, content in (("no_nl", "a,b"), ("empty", "")):
        sub = tmp_path / sub_name
        sub.mkdir()
        (sub / "1.csv").write_text("a,b\n1,2\n", encoding="utf-8")
        (sub / "2.csv").write_text(content, encoding="utf-8")
        with pytest.raises(NativeScanDeclined):
            dc.read_csv(
                sub.as_uri(),
                source=False,
                uniform_schema=True,
                session=test_session,
                settings={"native_scan": "require"},
            ).to_list("a", "b")
        with pytest.raises(pa.ArrowInvalid):
            dc.read_csv(
                sub.as_uri(),
                source=False,
                uniform_schema=True,
                session=test_session,
                settings={"native_scan": "auto"},
            ).to_list("a", "b")


def test_read_csv_uniform_schema_no_header_and_custom_options(tmp_path, test_session):
    """header=False, explicit output, and custom delimiter/quote work natively
    with uniform_schema=True across multiple files."""
    import pyarrow as pa

    nohdr = tmp_path / "nohdr"
    nohdr.mkdir()
    (nohdr / "1.csv").write_text("1;alice\n2;bob\n", encoding="utf-8")
    (nohdr / "2.csv").write_text("3;carol\n4;dave\n", encoding="utf-8")

    def _q_nohdr(session, mode):
        return (
            dc.read_csv(
                nohdr.as_uri(),
                delimiter=";",
                header=False,
                output={"id": int, "name": str},
                source=False,
                uniform_schema=True,
                session=session,
                settings={"native_scan": mode},
            )
            .order_by("id")
            .to_list("id", "name")
        )

    assert _run_both(_q_nohdr, test_session) == [
        (1, "alice"),
        (2, "bob"),
        (3, "carol"),
        (4, "dave"),
    ]

    # Empty file under header=False + uniform_schema=True declines to Python
    (nohdr / "3.csv").write_text("", encoding="utf-8")
    with pytest.raises(NativeScanDeclined, match="empty CSV file"):
        dc.read_csv(
            nohdr.as_uri(),
            delimiter=";",
            header=False,
            output={"id": int, "name": str},
            source=False,
            uniform_schema=True,
            update=True,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("id", "name")
    with pytest.raises(pa.ArrowInvalid):
        dc.read_csv(
            nohdr.as_uri(),
            delimiter=";",
            header=False,
            output={"id": int, "name": str},
            source=False,
            uniform_schema=True,
            update=True,
            session=test_session,
            settings={"native_scan": "auto"},
        ).to_list("id", "name")

    # Custom single-quote header and unquoted header
    qdir = tmp_path / "squote"
    qdir.mkdir()
    (qdir / "1.csv").write_text("'a';'b'\n1;'x'\n", encoding="utf-8")
    (qdir / "2.csv").write_text("a;b\n2;'y'\n", encoding="utf-8")

    def _q_sq(session, mode):
        return (
            dc.read_csv(
                qdir.as_uri(),
                delimiter=";",
                parse_options={"quote_char": "'"},
                source=False,
                uniform_schema=True,
                session=session,
                settings={"native_scan": mode},
            )
            .order_by("a")
            .to_list("a", "b")
        )

    assert _run_both(_q_sq, test_session) == [(1, "x"), (2, "y")]

    # BOM-only 3-byte file under header=False + uniform_schema=True declines to Python
    bom_dir = tmp_path / "bom_nohdr"
    bom_dir.mkdir()
    (bom_dir / "1.csv").write_text("1,x\n", encoding="utf-8")
    (bom_dir / "2.csv").write_bytes(b"\xef\xbb\xbf")
    with pytest.raises(NativeScanDeclined, match="empty CSV file"):
        dc.read_csv(
            bom_dir.as_uri(),
            header=False,
            output={"a": int, "b": str},
            source=False,
            uniform_schema=True,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("a", "b")
    with pytest.raises(pa.ArrowInvalid):
        dc.read_csv(
            bom_dir.as_uri(),
            header=False,
            output={"a": int, "b": str},
            source=False,
            uniform_schema=True,
            session=test_session,
            settings={"native_scan": "auto"},
        ).to_list("a", "b")

    # Delimiter appearing in STR_NA_VALUES declines cleanly at planning time
    dash_csv = tmp_path / "dash.csv"
    dash_csv.write_text("a-b\n1-2\n", encoding="utf-8")
    with pytest.raises(NativeScanDeclined, match="conflicts with null_values"):
        dc.read_csv(
            dash_csv.as_uri(),
            delimiter="-",
            source=False,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("a", "b")

    # Multi-file CSV source=True preserves sys.id / intra-file row order on limit()
    ord_dir = tmp_path / "multi_ord"
    ord_dir.mkdir()
    for fi in range(3):
        (ord_dir / f"f{fi}.csv").write_text(
            "a,b\n" + "".join(f"{fi * 5000 + r},{r}\n" for r in range(5000)),
            encoding="utf-8",
        )
    nat_first5 = (
        dc.read_csv(
            ord_dir.as_uri(),
            source=True,
            uniform_schema=True,
            session=test_session,
            settings={"native_scan": "require"},
        )
        .settings(sys=True)
        .limit(5)
        .to_list("sys.id", "source.index", "a")
    )
    py_first5 = (
        dc.read_csv(
            ord_dir.as_uri(),
            source=True,
            uniform_schema=True,
            session=test_session,
            settings={"native_scan": "off"},
        )
        .settings(sys=True)
        .limit(5)
        .to_list("sys.id", "source.index", "a")
    )
    assert nat_first5 == py_first5
    assert [(r[0], r[1]) for r in nat_first5] == [(i + 1, i) for i in range(5)]


def test_native_csv_compressed_gzip_zstd_mixed_and_fallback(
    tmp_path, test_session, monkeypatch
):
    import bz2
    import gzip

    import pyarrow as pa

    def _write_zst(path: Path, data: bytes) -> None:
        with pa.CompressedOutputStream(str(path), "zstd") as out:
            out.write(data)

    # 1. Single .csv.gz and .csv.zst native parity
    gz = tmp_path / "single.csv.gz"
    gz.write_bytes(gzip.compress(b"id,name\n1,alice\n2,bob\n"))
    zst = tmp_path / "single.csv.zst"
    _write_zst(zst, b"id,name\n3,carol\n4,dave\n")

    for p, expected in (
        (gz, [(1, "alice"), (2, "bob")]),
        (zst, [(3, "carol"), (4, "dave")]),
    ):
        assert (
            _run_both(
                lambda s, m, fp=p: (
                    dc.read_csv(
                        fp.as_uri(),
                        source=False,
                        session=s,
                        settings={"native_scan": m},
                    )
                    .order_by("id")
                    .to_list("id", "name")
                ),
                test_session,
            )
            == expected
        )

    # 2. Mixed uncompressed + .csv.gz + .csv.zst directory splits cleanly by codec
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    (mixed / "01_plain.csv").write_text("id,name\n1,a\n2,b\n", encoding="utf-8")
    (mixed / "02_gzip.csv.gz").write_bytes(gzip.compress(b"id,name\n3,c\n4,d\n"))
    _write_zst(mixed / "03_zstd.csv.zst", b"id,name\n5,e\n6,f\n")

    wh = test_session.catalog.warehouse
    seen_codecs: list[str] = []
    orig_insert = wh.insert_native_files

    def _spy(table, plan, batch, *, first_id=1):
        seen_codecs.append(batch.compression)
        return orig_insert(table, plan, batch, first_id=first_id)

    monkeypatch.setattr(wh, "insert_native_files", _spy)
    rows = (
        dc.read_csv(
            mixed.as_uri(),
            source=True,
            session=test_session,
            settings={"native_scan": "require"},
        )
        .order_by("id")
        .to_list("id", "name", "source.index")
    )
    monkeypatch.undo()
    assert rows == [
        (1, "a", 0),
        (2, "b", 1),
        (3, "c", 0),
        (4, "d", 1),
        (5, "e", 0),
        (6, "f", 1),
    ]
    assert set(seen_codecs) == {"uncompressed", "gzip", "zstd"}

    # 3. uniform_schema=True on .csv.gz (O(1) discovery + compressed header check)
    u_dir = tmp_path / "uniform_gz"
    u_dir.mkdir()
    (u_dir / "a.csv.gz").write_bytes(gzip.compress(b"id,name\n10,x\n"))
    (u_dir / "b.csv.gz").write_bytes(gzip.compress(b"id,name\n20,y\n"))
    assert _run_both(
        lambda s, m: (
            dc.read_csv(
                u_dir.as_uri(),
                source=False,
                uniform_schema=True,
                session=s,
                settings={"native_scan": m},
            )
            .order_by("id")
            .to_list("id", "name")
        ),
        test_session,
    ) == [(10, "x"), (20, "y")]

    # Header mismatch in second .csv.gz under uniform_schema=True declines cleanly
    (u_dir / "c.csv.gz").write_bytes(gzip.compress(b"id,other\n30,z\n"))
    with pytest.raises(NativeScanDeclined, match="header mismatch"):
        dc.read_csv(
            u_dir.as_uri(),
            source=False,
            uniform_schema=True,
            update=True,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("id", "name")

    # 4. Bad-row fallback on .csv.gz (strict int rejects '1.5' past inference block)
    pad = "x" * 100
    bad_gz = tmp_path / "bad.csv.gz"
    bad_gz.write_bytes(
        gzip.compress(
            ("id,n,pad\n" + f"1,10,{pad}\n" * 11_000 + f"2,1.5,{pad}\n").encode()
        )
    )
    with pytest.raises(NativeScanDeclined):
        dc.read_csv(
            bad_gz.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("id", "n")
    with pytest.raises(pa.ArrowInvalid):
        dc.read_csv(
            bad_gz.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": "auto"},
        ).to_list("id", "n")

    # 5. Warehouse without gzip in supported_native_compressions declines cleanly
    monkeypatch.setattr(
        wh, "supported_native_compressions", frozenset({"uncompressed"})
    )
    with pytest.raises(NativeScanDeclined, match="compressed CSV"):
        dc.read_csv(
            gz.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("id", "name")
    monkeypatch.undo()

    # 6. Unsupported .csv.bz2 still declines cleanly
    bz2_p = tmp_path / "unsupported.csv.bz2"
    bz2_p.write_bytes(bz2.compress(b"id,name\n1,a\n"))
    with pytest.raises(NativeScanDeclined, match="compressed CSV"):
        dc.read_csv(
            bz2_p.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("id", "name")


def test_read_csv_wide_projection_count_matches_to_list(tmp_path, test_session):
    """Native CSV is used consistently across narrow and wide projections in auto mode,
    so count() and len(to_list()) always agree on the same filtered chain."""
    cols = [f"c{i}" for i in range(12)]
    header = ",".join(cols)
    row = ", ".join(f'"v0_{i}"' for i in range(12))
    csv_p = tmp_path / "wide.csv"
    csv_p.write_text(f"{header}\n{row}\n", encoding="utf-8")

    chain_auto = dc.read_csv(
        csv_p.as_uri(),
        source=False,
        session=test_session,
        settings={"native_scan": "auto"},
    ).filter(dc.C("c1") == "v0_1")
    assert chain_auto.count() == 1
    assert len(chain_auto.to_list()) == 1

    chain_off = dc.read_csv(
        csv_p.as_uri(),
        source=False,
        session=test_session,
        settings={"native_scan": "off"},
    ).filter(dc.C("c1") == "v0_1")
    assert chain_off.count() == 0
    assert len(chain_off.to_list()) == 0


@pytest.mark.parametrize("mode", ["auto", "off"])
def test_native_csv_schema_drift_and_deferred_conflicts(tmp_path, test_session, mode):
    from datachain.lib.dc.utils import DatasetPrepareError

    d = tmp_path / "csv_conflict"
    d.mkdir()
    (d / "1.csv").write_text("good,bad\n1,10\n", encoding="utf-8")
    (d / "2.csv").write_text("good,bad\n2,hello\n", encoding="utf-8")

    chain = dc.read_csv(
        d.as_uri(), source=False, session=test_session, settings={"native_scan": mode}
    )
    assert chain.count() == 2
    assert chain.select("good").order_by("good").to_list("good") == [(1,), (2,)]
    with pytest.raises(DatasetPrepareError, match="bad"):
        chain.to_list()

    # Single CSV where column b is inferred as int64 from the first block, then
    # has a non-int value in a later block: count() picks one clean column and
    # must not fail converting b.
    bad_later = tmp_path / "bad_later.csv"
    n_valid = 270_000
    bad_later.write_text(
        "a,b\n" + "1,2\n" * n_valid + "3,oops\n",
        encoding="utf-8",
    )
    assert (
        dc.read_csv(
            bad_later.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": "off"},
        ).count()
        == n_valid + 1
    )
