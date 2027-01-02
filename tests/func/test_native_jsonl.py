"""Parity and edge-case tests for native JSONL ingestion."""

import gzip
import json
import zlib

import pytest
from pydantic import root_validator, validator

import datachain as dc
from datachain.query.parquet import NativeScanDeclined


@pytest.fixture(autouse=True)
def _require_native_jsonl(test_session):
    if not test_session.catalog.warehouse.supports_local_native_scan:
        pytest.skip("Warehouse does not support local native JSONL ingestion")


class _Event(dc.DataModel):
    id: int
    name: str | None = None
    score: float | None = None
    active: bool | None = None
    tags: list[str] | None = None


def _run_both(fn, session):
    native = fn(session, "require")
    py = fn(session, "off")
    assert native == py
    return native


def test_native_jsonl_basic_types_lists_nulls_and_projection(tmp_path, test_session):
    rows_a = [
        {"id": 1, "name": "alice", "score": 1.5, "active": True, "tags": ["a", "b"]},
        {"id": 2, "name": None, "score": 2.25, "active": False, "tags": []},
    ]
    rows_b = [
        {"id": 3, "extra_ignored": 999},
        {"id": 4, "name": "café", "score": 4.0, "active": True, "tags": ["x"]},
    ]
    (tmp_path / "a.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows_a) + "\n", encoding="utf-8"
    )
    (tmp_path / "b.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows_b) + "\n", encoding="utf-8"
    )

    def _q(session, mode):
        return (
            dc.read_json(
                tmp_path.as_uri(),
                format="jsonl",
                spec=_Event,
                session=session,
                settings={"native_scan": mode},
            )
            .order_by("jsonl.id")
            .to_list(
                "jsonl.id",
                "jsonl.name",
                "jsonl.score",
                "jsonl.active",
                "jsonl.tags",
            )
        )

    assert _run_both(_q, test_session) == [
        (1, "alice", 1.5, True, ["a", "b"]),
        (2, None, 2.25, False, []),
        (3, None, None, None, None),
        (4, "café", 4.0, True, ["x"]),
    ]

    # Projection pushdown reads only selected fields
    def _q_proj(session, mode):
        return (
            dc.read_json(
                tmp_path.as_uri(),
                format="jsonl",
                spec=_Event,
                session=session,
                settings={"native_scan": mode},
            )
            .select("jsonl.id", "jsonl.name")
            .order_by("jsonl.id")
            .to_list("jsonl.id", "jsonl.name")
        )

    assert _run_both(_q_proj, test_session) == [
        (1, "alice"),
        (2, None),
        (3, None),
        (4, "café"),
    ]

    # Auto-inferred schema (schema_from="auto", no explicit spec) also runs natively
    clean = tmp_path / "clean.jsonl"
    clean.write_text(
        '{"id": 1, "name": "alice", "score": 1.5, "active": true}\n'
        '{"id": 2, "name": "bob", "score": 2.25, "active": false}\n',
        encoding="utf-8",
    )

    def _q_auto(session, mode):
        return (
            dc.read_json(
                clean.as_uri(),
                format="jsonl",
                session=session,
                settings={"native_scan": mode},
            )
            .order_by("jsonl.id")
            .to_list("jsonl.id", "jsonl.name", "jsonl.score", "jsonl.active")
        )

    assert _run_both(_q_auto, test_session) == [
        (1, "alice", 1.5, True),
        (2, "bob", 2.25, False),
    ]


def test_native_jsonl_declines_cleanly_on_jmespath_bad_rows_and_compressed(
    tmp_path, test_session
):
    p = tmp_path / "ok.jsonl"
    p.write_text('{"id": 1, "name": "a"}\n{"id": 2, "name": "b"}\n', encoding="utf-8")

    # 1. jmespath declines cleanly
    with pytest.raises(NativeScanDeclined, match="jmespath"):
        dc.read_json(
            p.as_uri(),
            format="jsonl",
            spec=_Event,
            jmespath="@",
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("jsonl.id")

    # 2. format="json" (non-jsonl) succeeds even under native_scan="require"
    pj = tmp_path / "single.json"
    pj.write_text('{"id": 7, "name": "ok"}', encoding="utf-8")
    assert dc.read_json(
        pj.as_uri(),
        format="json",
        spec=_Event,
        session=test_session,
        settings={"native_scan": "require"},
    ).to_list("json.id", "json.name") == [(7, "ok")]

    # 3. Type mismatch / bad row declines cleanly under require
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": 1}\n{"id": "not_int"}\n', encoding="utf-8")
    with pytest.raises(NativeScanDeclined):
        dc.read_json(
            bad.as_uri(),
            format="jsonl",
            spec=_Event,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("jsonl.id")

    # 4. Unsupported compressed .jsonl.bz2 declines cleanly
    import bz2

    bz2_p = tmp_path / "c.jsonl.bz2"
    bz2_p.write_bytes(bz2.compress(b'{"id": 1, "name": "z"}\n'))
    with pytest.raises(NativeScanDeclined, match="compressed JSONL"):
        dc.read_json(
            bz2_p.as_uri(),
            format="jsonl",
            spec=_Event,
            schema_from=None,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("jsonl.id")


@pytest.mark.filterwarnings("ignore:Pydantic V1 style")
@pytest.mark.parametrize("style", ["validator", "root_validator"])
def test_native_jsonl_declines_models_with_v1_style_validators(
    tmp_path, test_session, style
):
    def strip(value):
        return value.strip()

    if style == "validator":

        class _Stripped(dc.DataModel):
            name: str

            _strip = validator("name")(strip)

    else:

        class _Stripped(dc.DataModel):  # type: ignore[no-redef]
            name: str

            @root_validator(skip_on_failure=True)
            def _strip(cls, values):  # noqa: N805
                return {"name": strip(values["name"])}

    (tmp_path / "a.jsonl").write_text('{"name": " ok "}\n')

    def read(mode):
        return dc.read_json(
            tmp_path.as_uri(),
            format="jsonl",
            spec=_Stripped,
            session=test_session,
            settings={"native_scan": mode},
        ).to_values("jsonl.name")

    assert read("auto") == ["ok"]
    with pytest.raises(NativeScanDeclined):
        read("require")


def test_native_jsonl_qc_regressions_auto_vs_off(tmp_path, test_session):
    def _assert_auto_matches_off(fn):
        assert fn(test_session, "auto") == fn(test_session, "off")

    # 1. Count-only query still validates rows (does not bypass via _narrow_plan)
    bad = tmp_path / "bad_count.jsonl"
    bad.write_text('{"id": 1, "name": "a"}\n{"id": "BAD", "name": "b"}\n')
    _assert_auto_matches_off(
        lambda s, m: dc.read_json(
            bad.as_uri(),
            format="jsonl",
            spec=_Event,
            schema_from=None,
            session=s,
            settings={"native_scan": m},
        ).count()
    )

    # 2. Required-but-nullable field (no default) rejects missing keys
    class _ReqNullable(dc.DataModel):
        id: int
        name: str | None

    rn = tmp_path / "req_nullable.jsonl"
    rn.write_text('{"id": 1}\n{"id": 2, "name": null}\n{"id": 3, "name": "ok"}\n')
    _assert_auto_matches_off(
        lambda s, m: (
            dc.read_json(
                rn.as_uri(),
                format="jsonl",
                spec=_ReqNullable,
                schema_from=None,
                session=s,
                settings={"native_scan": m},
            )
            .order_by("jsonl.id")
            .to_list("jsonl.id", "jsonl.name")
        )
    )

    # 3. Custom model_validate_json is not bypassed
    class _CustomValidate(dc.DataModel):
        id: int

        @classmethod
        def model_validate_json(cls, json_data, **kwargs):
            obj = super().model_validate_json(json_data, **kwargs)
            obj.id += 10
            return obj

    cv = tmp_path / "custom_validate.jsonl"
    cv.write_text('{"id": 1}\n')
    _assert_auto_matches_off(
        lambda s, m: dc.read_json(
            cv.as_uri(),
            format="jsonl",
            spec=_CustomValidate,
            schema_from=None,
            session=s,
            settings={"native_scan": m},
        ).to_list("jsonl.id")
    )

    # 4. Non-object lines (scalar, array, top-level null) match Python
    class _AllOpt(dc.DataModel):
        id: int | None = None

    non_obj = tmp_path / "non_obj.jsonl"
    non_obj.write_text('{"id": 1}\nnull\n123\n[1, 2]\n{"id": 2}\n')
    for spec_cls in (_Event, _AllOpt):
        _assert_auto_matches_off(
            lambda s, m, sc=spec_cls: dc.read_json(
                non_obj.as_uri(),
                format="jsonl",
                spec=sc,
                schema_from=None,
                session=s,
                settings={"native_scan": m},
            ).to_list("jsonl.id")
        )

    # 5. Dotted column= declines cleanly without crashing in both auto and off
    class _IdOnly(dc.DataModel):
        id: int

    ok = tmp_path / "dotted.jsonl"
    ok.write_text('{"id": 7}\n')
    _assert_auto_matches_off(
        lambda s, m: dc.read_json(
            ok.as_uri(),
            format="jsonl",
            spec=_IdOnly,
            schema_from=None,
            column="foo.bar",
            session=s,
            settings={"native_scan": m},
        ).count()
    )


def test_native_jsonl_extra_allow_str_max_length_zero_and_bom(tmp_path, test_session):
    from pydantic import ConfigDict

    # 1. extra="allow" declines cleanly so __pydantic_extra__ validation is preserved
    class _ExtraAllow(dc.DataModel):
        model_config = ConfigDict(extra="allow")
        id: int

    ea = tmp_path / "extra_allow.jsonl"
    ea.write_text('{"id": 1, "bonus": "x"}\n', encoding="utf-8")
    with pytest.raises(NativeScanDeclined, match="extra='allow'"):
        dc.read_json(
            ea.as_uri(),
            format="jsonl",
            spec=_ExtraAllow,
            schema_from=None,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("jsonl.id")

    # 2. ConfigDict(str_max_length=0) must not be treated as falsy/disabled
    class _ZeroStrMax(dc.DataModel):
        model_config = ConfigDict(str_max_length=0)
        id: int
        name: str

    zsm = tmp_path / "zero_str_max.jsonl"
    zsm.write_text('{"id": 1, "name": "nonempty"}\n{"id": 2, "name": ""}\n')
    with pytest.raises(NativeScanDeclined, match="non-value-preserving"):
        dc.read_json(
            zsm.as_uri(),
            format="jsonl",
            spec=_ZeroStrMax,
            schema_from=None,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("jsonl.id", "jsonl.name")
    assert dc.read_json(
        zsm.as_uri(),
        format="jsonl",
        spec=_ZeroStrMax,
        schema_from=None,
        session=test_session,
        settings={"native_scan": "auto"},
    ).to_list("jsonl.id", "jsonl.name") == [(2, "")]

    # 3. UTF-8 BOM-prefixed JSONL matches between native ("require") and Python ("off")
    bom = tmp_path / "bom.jsonl"
    bom.write_bytes(
        b'\xef\xbb\xbf{"id": 1, "name": "alice"}\n{"id": 2, "name": "bob"}\n'
    )
    assert _run_both(
        lambda s, m: (
            dc.read_json(
                bom.as_uri(),
                format="jsonl",
                spec=_Event,
                schema_from=None,
                session=s,
                settings={"native_scan": m},
            )
            .order_by("jsonl.id")
            .to_list("jsonl.id", "jsonl.name")
        ),
        test_session,
    ) == [(1, "alice"), (2, "bob")]
    # Also works with auto-inferred schema (gen_datamodel_code)
    assert _run_both(
        lambda s, m: (
            dc.read_json(
                bom.as_uri(),
                format="jsonl",
                session=s,
                settings={"native_scan": m},
            )
            .order_by("jsonl.id")
            .to_list("jsonl.id", "jsonl.name")
        ),
        test_session,
    ) == [(1, "alice"), (2, "bob")]


def test_native_jsonl_compressed_gzip_zstd_mixed_and_fallback(
    tmp_path, test_session, monkeypatch
):
    import bz2

    import pyarrow as pa

    def _write_zst(path, data: bytes) -> None:
        with pa.CompressedOutputStream(str(path), "zstd") as out:
            out.write(data)

    # 1. Single .jsonl.gz and .jsonl.zst native parity (both explicit spec and auto)
    gz = tmp_path / "single.jsonl.gz"
    gz.write_bytes(
        gzip.compress(b'{"id": 1, "name": "alice"}\n{"id": 2, "name": "bob"}\n')
    )
    zst = tmp_path / "single.jsonl.zst"
    _write_zst(zst, b'{"id": 3, "name": "carol"}\n{"id": 4, "name": "dave"}\n')

    for p, expected in (
        (gz, [(1, "alice"), (2, "bob")]),
        (zst, [(3, "carol"), (4, "dave")]),
    ):
        assert (
            _run_both(
                lambda s, m, fp=p: (
                    dc.read_json(
                        fp.as_uri(),
                        format="jsonl",
                        spec=_Event,
                        schema_from=None,
                        session=s,
                        settings={"native_scan": m},
                    )
                    .order_by("jsonl.id")
                    .to_list("jsonl.id", "jsonl.name")
                ),
                test_session,
            )
            == expected
        )
        assert (
            _run_both(
                lambda s, m, fp=p: (
                    dc.read_json(
                        fp.as_uri(),
                        format="jsonl",
                        session=s,
                        settings={"native_scan": m},
                    )
                    .order_by("jsonl.id")
                    .to_list("jsonl.id", "jsonl.name")
                ),
                test_session,
            )
            == expected
        )

    # 2. Mixed uncompressed + .jsonl.gz + .jsonl.zst directory splits cleanly by codec
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    (mixed / "01_plain.jsonl").write_text(
        '{"id": 1, "name": "a"}\n{"id": 2, "name": "b"}\n', encoding="utf-8"
    )
    (mixed / "02_gzip.jsonl.gz").write_bytes(
        gzip.compress(b'{"id": 3, "name": "c"}\n{"id": 4, "name": "d"}\n')
    )
    _write_zst(
        mixed / "03_zstd.jsonl.zst",
        b'{"id": 5, "name": "e"}\n{"id": 6, "name": "f"}\n',
    )

    wh = test_session.catalog.warehouse
    seen_codecs: list[str] = []
    orig_insert = wh.insert_native_files

    def _spy(table, plan, batch, *, first_id=1):
        seen_codecs.append(batch.compression)
        return orig_insert(table, plan, batch, first_id=first_id)

    monkeypatch.setattr(wh, "insert_native_files", _spy)
    rows = (
        dc.read_json(
            mixed.as_uri(),
            format="jsonl",
            spec=_Event,
            schema_from=None,
            session=test_session,
            settings={"native_scan": "require"},
        )
        .order_by("jsonl.id")
        .to_list("jsonl.id", "jsonl.name")
    )
    monkeypatch.undo()
    assert rows == [
        (1, "a"),
        (2, "b"),
        (3, "c"),
        (4, "d"),
        (5, "e"),
        (6, "f"),
    ]
    assert set(seen_codecs) == {"uncompressed", "gzip", "zstd"}

    # 3. Bad-row fallback on .jsonl.gz matches Python ("auto" == "off")
    bad_gz = tmp_path / "bad.jsonl.gz"
    bad_gz.write_bytes(
        gzip.compress(
            b'{"id": 1, "name": "ok"}\n'
            b'{"id": "not_int", "name": "bad"}\n'
            b'{"id": 2, "name": "also_ok"}\n'
        )
    )
    with pytest.raises(NativeScanDeclined):
        dc.read_json(
            bad_gz.as_uri(),
            format="jsonl",
            spec=_Event,
            schema_from=None,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("jsonl.id", "jsonl.name")

    auto_rows = (
        dc.read_json(
            bad_gz.as_uri(),
            format="jsonl",
            spec=_Event,
            schema_from=None,
            session=test_session,
            settings={"native_scan": "auto"},
        )
        .order_by("jsonl.id")
        .to_list("jsonl.id", "jsonl.name")
    )
    off_rows = (
        dc.read_json(
            bad_gz.as_uri(),
            format="jsonl",
            spec=_Event,
            schema_from=None,
            session=test_session,
            settings={"native_scan": "off"},
        )
        .order_by("jsonl.id")
        .to_list("jsonl.id", "jsonl.name")
    )
    assert auto_rows == off_rows == [(1, "ok"), (2, "also_ok")]

    # 4. Unsupported .jsonl.bz2 and warehouse without gzip decline cleanly
    bz2_p = tmp_path / "unsupported.jsonl.bz2"
    bz2_p.write_bytes(bz2.compress(b'{"id": 1, "name": "x"}\n'))
    with pytest.raises(NativeScanDeclined, match="compressed JSONL"):
        dc.read_json(
            bz2_p.as_uri(),
            format="jsonl",
            spec=_Event,
            schema_from=None,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("jsonl.id")

    monkeypatch.setattr(
        wh, "supported_native_compressions", frozenset({"uncompressed"})
    )
    with pytest.raises(NativeScanDeclined, match="compressed JSONL"):
        dc.read_json(
            gz.as_uri(),
            format="jsonl",
            spec=_Event,
            schema_from=None,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("jsonl.id")
    monkeypatch.undo()


def test_jsonl_python_fallback_corrupt_zst_and_crlf(tmp_path, test_session):
    corrupt_zst = tmp_path / "corrupt.jsonl.zst"
    corrupt_zst.write_bytes(b"not-valid-zstd-stream")
    with pytest.raises(OSError):
        dc.read_json(
            corrupt_zst.as_uri(),
            format="jsonl",
            spec=_Event,
            schema_from=None,
            session=test_session,
            settings={"native_scan": "off"},
        ).to_list("jsonl.id")

    corrupt_gz = tmp_path / "corrupt.jsonl.gz"
    corrupt_gz.write_bytes(b"not-valid-gzip-stream")
    with pytest.raises(gzip.BadGzipFile):
        dc.read_json(
            corrupt_gz.as_uri(),
            format="jsonl",
            spec=_Event,
            schema_from=None,
            session=test_session,
            settings={"native_scan": "off"},
        ).to_list("jsonl.id")

    crlf = tmp_path / "crlf.jsonl"
    crlf.write_bytes(
        b'\xef\xbb\xbf{"id": 1, "name": "a"}\r\n{"id": 2, "name": "b"}\r\n'
    )
    assert (
        dc.read_json(
            crlf.as_uri(),
            format="jsonl",
            spec=_Event,
            schema_from=None,
            session=test_session,
            settings={"native_scan": "off"},
        )
        .order_by("jsonl.id")
        .to_list("jsonl.id", "jsonl.name")
    ) == [(1, "a"), (2, "b")]


@pytest.mark.parametrize("native_scan", ["off", "auto"])
def test_jsonl_truncated_gzip_raises(tmp_path, test_session, native_scan):
    raw = gzip.compress(
        b'{"id": 1, "name": "a"}\n{"id": 2, "name": "b"}\n{"id": 3, "name": "c"}\n'
    )
    trunc = tmp_path / "truncated.jsonl.gz"
    trunc.write_bytes(raw[:-10])
    with pytest.raises((EOFError, zlib.error, gzip.BadGzipFile)):
        dc.read_json(
            trunc.as_uri(),
            format="jsonl",
            spec=_Event,
            schema_from=None,
            session=test_session,
            settings={"native_scan": native_scan},
        ).to_list("jsonl.id")


@pytest.mark.parametrize("native_scan", ["off", "auto"])
def test_jsonl_truncated_zst_raises(tmp_path, test_session, native_scan):
    import pyarrow as pa

    full = tmp_path / "full.jsonl.zst"
    payload = "".join(f'{{"id": {i}, "name": "row_{i}"}}\n' for i in range(20_000))
    with pa.CompressedOutputStream(str(full), "zstd") as out:
        out.write(payload.encode())
    raw = full.read_bytes()
    trunc = tmp_path / "truncated.jsonl.zst"
    trunc.write_bytes(raw[: len(raw) // 2])
    with pytest.raises(OSError):
        dc.read_json(
            trunc.as_uri(),
            format="jsonl",
            spec=_Event,
            schema_from=None,
            session=test_session,
            settings={"native_scan": native_scan},
        ).to_list("jsonl.id")
