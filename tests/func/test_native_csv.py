"""Parity and edge-case tests for native CSV ingestion."""

from pathlib import Path

import pytest

import datachain as dc
from datachain.query.parquet import NativeScanDeclined


@pytest.fixture(autouse=True)
def _require_native_csv(test_session):
    if "csv" not in test_session.catalog.warehouse.supported_native_formats:
        pytest.skip("Warehouse does not support native CSV ingestion")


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

    # 2. source.index is declined cleanly on CSV (no file_row_number in read_csv)
    basic = tmp_path / "basic.csv"
    basic.write_text("id,v\n1,a\n2,b\n", encoding="utf-8")
    with pytest.raises(NativeScanDeclined):
        dc.read_csv(
            basic.as_uri(),
            source=True,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("id", "source.index")
    assert sorted(
        dc.read_csv(
            basic.as_uri(),
            source=True,
            session=test_session,
            settings={"native_scan": "auto"},
        ).to_list("id", "source.index")
    ) == [(1, 0), (2, 1)]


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

    # 2. Compressed .csv.gz declines cleanly to Python (no silent 0-row cache bug)
    gz_path = tmp_path / "comp.csv.gz"
    gz_path.write_bytes(gzip.compress(b"id,v\n1,a\n2,b\n"))
    with pytest.raises(NativeScanDeclined, match="compressed CSV"):
        dc.read_csv(
            gz_path.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("id", "v")
    assert sorted(
        dc.read_csv(
            gz_path.as_uri(),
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

    # 6. Strict float rejects '1_0' past 1 MB, .csv.gzip declines, float32 declines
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
    with pytest.raises(NativeScanDeclined, match="compressed CSV"):
        dc.read_csv(
            gzip_path.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("id", "v")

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
