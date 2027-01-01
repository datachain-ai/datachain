"""Tests for E3v2-PR 1: uniform Parquet planner, batch orchestrator, local DuckDB."""

import sys
from datetime import UTC, datetime

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import datachain as dc
from datachain.lib.arrow import ArrowGenerator
from datachain.query.parquet import NativeScanDeclined


@pytest.fixture(autouse=True)
def _require_native_parquet(test_session):
    if not test_session.catalog.warehouse.supports_local_native_scan:
        pytest.skip("Warehouse does not support native Parquet ingestion")


def _write_multi_parquet(tmp_path):
    d = tmp_path / "pq_multi"
    d.mkdir()
    pq.write_table(
        pa.table(
            {
                "id": pa.array([1, 2, 3], type=pa.int64()),
                "val": pa.array([1.5, None, 3.5], type=pa.float64()),
                "tag": pa.array(["a", "b", None], type=pa.string()),
                "flag": pa.array([True, False, True], type=pa.bool_()),
            }
        ),
        d / "p1.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "id": pa.array([4, 5], type=pa.int64()),
                "val": pa.array([4.5, 5.5], type=pa.float64()),
                "tag": pa.array(["d", "e"], type=pa.string()),
                "flag": pa.array([False, True], type=pa.bool_()),
            }
        ),
        d / "p2.parquet",
    )
    return d


def _run_both(fn, test_session):
    ref = fn(test_session, "off")
    nat = fn(test_session, "require")
    assert nat == ref
    return nat


def test_native_parquet_local_parity_and_bypass(tmp_path, test_session, monkeypatch):
    d = _write_multi_parquet(tmp_path)

    # source=False runs natively and matches ArrowGenerator exactly
    def _q_no_source(session, mode):
        return (
            dc.read_parquet(
                d.as_uri(),
                source=False,
                session=session,
                settings={"native_scan": mode},
            )
            .filter(dc.C("id") >= 2)
            .order_by("id")
            .to_list("id", "val", "tag", "flag")
        )

    assert _run_both(_q_no_source, test_session) == [
        (2, None, "b", False),
        (3, 3.5, None, True),
        (4, 4.5, "d", False),
        (5, 5.5, "e", True),
    ]

    # source=True with .select() projecting out source ALSO runs natively!
    called = []
    orig_proc = ArrowGenerator.process
    monkeypatch.setattr(
        ArrowGenerator,
        "process",
        lambda self, *a, **kw: (called.append(True), orig_proc(self, *a, **kw))[1],
    )
    res = (
        dc.read_parquet(
            d.as_uri(),
            source=True,
            session=test_session,
            settings={"native_scan": "require"},
        )
        .select("id", "tag")
        .order_by("id")
        .to_list("id", "tag")
    )
    assert res == [(1, "a"), (2, "b"), (3, None), (4, "d"), (5, "e")]
    assert not called

    # source=True with full source (file.*, index, kwargs) runs natively on DuckDB
    def _q_full_source(session, mode):
        return (
            dc.read_parquet(
                d.as_uri(),
                source=True,
                session=session,
                settings={"native_scan": mode},
            )
            .filter(dc.C("id") >= 2)
            .order_by("id")
            .to_list("source", "id", "tag")
        )

    full_rows = _run_both(_q_full_source, test_session)
    assert [(r[0].file.path, r[0].index, r[1], r[2]) for r in full_rows] == [
        ("p1.parquet", 1, 2, "b"),
        ("p1.parquet", 2, 3, None),
        ("p2.parquet", 0, 4, "d"),
        ("p2.parquet", 1, 5, "e"),
    ]
    called.clear()
    _q_full_source(test_session, "require")
    assert not called

    # When warehouse does not support file_row_number (e.g. ClickHouse),
    # source.index declines cleanly under require while source.file.* works.
    monkeypatch.setattr(
        test_session.catalog.warehouse, "supports_native_file_row_number", False
    )
    with pytest.raises(NativeScanDeclined, match=r"source\.index"):
        dc.read_parquet(
            d.as_uri(),
            source=True,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("id", "source.index")
    assert dc.read_parquet(
        d.as_uri(),
        source=True,
        session=test_session,
        settings={"native_scan": "require"},
    ).select("id", "source.file.path").order_by("id").to_list(
        "id", "source.file.path"
    ) == [
        (1, "p1.parquet"),
        (2, "p1.parquet"),
        (3, "p1.parquet"),
        (4, "p2.parquet"),
        (5, "p2.parquet"),
    ]
    monkeypatch.undo()

    # Physical column named 'file_row_number' declines source.index cleanly
    conflict_dir = tmp_path / "pq_frn_conflict"
    conflict_dir.mkdir()
    pq.write_table(
        pa.table({"id": [1, 2], "file_row_number": [10, 20]}),
        conflict_dir / "c.parquet",
    )
    with pytest.raises(NativeScanDeclined, match="file_row_number"):
        dc.read_parquet(
            conflict_dir.as_uri(),
            source=True,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("id", "source.index")


def test_native_parquet_hive_pruning_and_multi_batch(
    tmp_path, test_session, monkeypatch
):
    hroot = tmp_path / "hive_ds"
    for part, rows in [("p=10", [1, 2]), ("p=20", [3, 4]), ("p=30", [5, 6])]:
        sub = hroot / part
        sub.mkdir(parents=True)
        pq.write_table(pa.table({"x": rows}), sub / "data.parquet")

    # Force 1-file batches to exercise multi-batch INSERT loop & continuous sys__id
    monkeypatch.setattr("datachain.query.parquet.DEFAULT_BATCH_MAX_FILES", 1)

    def _q_hive(session, mode):
        return (
            dc.read_parquet(
                hroot.as_uri(),
                source=False,
                partitioning="hive",
                session=session,
                settings={"native_scan": mode},
            )
            .filter(dc.C("p") >= 20)
            .order_by("x")
            .to_list("p", "x")
        )

    assert _run_both(_q_hive, test_session) == [(20, 3), (20, 4), (30, 5), (30, 6)]

    # Verify sys.id is strictly unique across multi-batch inserts
    ids = (
        dc.read_parquet(
            hroot.as_uri(),
            source=False,
            partitioning="hive",
            session=test_session,
            settings={"native_scan": "require"},
        )
        .order_by("sys.id")
        .to_values("sys.id")
    )
    assert ids == [1, 2, 3, 4, 5, 6]


def test_native_parquet_timestamps_fixed_size_list_and_empty(tmp_path, test_session):
    f = tmp_path / "types.parquet"
    ts = datetime(2025, 6, 1, 12, 0, 0, tzinfo=UTC)
    pq.write_table(
        pa.table(
            {
                "id": pa.array([1, 2], type=pa.int32()),
                "ts": pa.array([ts, None], type=pa.timestamp("us", tz="UTC")),
                "vec": pa.array([[1, 2], [3, 4]], type=pa.list_(pa.int64(), 2)),
            }
        ),
        f,
    )

    def _q_types(session, mode):
        return (
            dc.read_parquet(
                f.as_uri(),
                source=False,
                session=session,
                settings={"native_scan": mode},
            )
            .order_by("id")
            .to_list("id", "ts", "vec")
        )

    res = _run_both(_q_types, test_session)
    assert res[0][2] == [1, 2]
    assert isinstance(res[0][2], list)

    # Empty result after Hive pruning returns 0 rows cleanly
    hroot = tmp_path / "empty_hive" / "p=1"
    hroot.mkdir(parents=True)
    pq.write_table(pa.table({"x": [1]}), hroot / "a.parquet")
    assert (
        dc.read_parquet(
            (tmp_path / "empty_hive").as_uri(),
            source=False,
            partitioning="hive",
            session=test_session,
            settings={"native_scan": "require"},
        )
        .filter(dc.C("p") == 999)
        .to_list("p", "x")
        == []
    )


def test_native_parquet_save_and_explicit_output(tmp_path, test_session):
    d = _write_multi_parquet(tmp_path)
    single_f = min(d.glob("*.parquet"))

    # Single-file explicit output={...} works natively; multi-file declines safely
    out_spec = {
        "id": int | None,
        "val": float | None,
        "tag": str | None,
        "flag": bool | None,
    }

    def _q_explicit_single(session, mode):
        return (
            dc.read_parquet(
                single_f.as_uri(),
                source=False,
                output=out_spec,
                session=session,
                settings={"native_scan": mode},
            )
            .order_by("id")
            .to_list("id", "tag")
        )

    assert _run_both(_q_explicit_single, test_session) == [
        (1, "a"),
        (2, "b"),
        (3, None),
    ]

    with pytest.raises(NativeScanDeclined, match="multi-file explicit output"):
        dc.read_parquet(
            d.as_uri(),
            source=False,
            output=out_spec,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("id")

    # Positional output list swaps names properly (not by name!)
    def _q_pos(session, mode):
        return (
            dc.read_parquet(
                single_f.as_uri(),
                source=False,
                output=["c1", "c2", "c3", "c4"],
                session=session,
                settings={"native_scan": mode},
            )
            .order_by("c1")
            .to_list("c1", "c3")
        )

    assert _run_both(_q_pos, test_session) == [(1, "a"), (2, "b"), (3, None)]

    # Save + read back
    dc.read_parquet(
        d.as_uri(),
        source=False,
        session=test_session,
        settings={"native_scan": "require"},
    ).filter(dc.C("id") <= 3).save("e3v2_saved_ds")
    assert dc.read_dataset("e3v2_saved_ds", session=test_session).order_by(
        "id"
    ).to_list("id", "tag") == [(1, "a"), (2, "b"), (3, None)]


def test_native_parquet_astra_regressions(tmp_path, test_session):
    # 1. Physical column named `filename` works with multi-file Hive scan
    hroot = tmp_path / "fn_hive"
    for part, val in [("p=A", "f1"), ("p=B", "f2")]:
        sub = hroot / part
        sub.mkdir(parents=True)
        pq.write_table(pa.table({"filename": [val]}), sub / "d.parquet")

    assert dc.read_parquet(
        hroot.as_uri(),
        source=False,
        partitioning="hive",
        session=test_session,
        settings={"native_scan": "require"},
    ).order_by("p").to_list("p", "filename") == [("A", "f1"), ("B", "f2")]

    # 2. Physical column containing `:colon` does not confuse SQLAlchemy bindparams
    col_f = tmp_path / "colon.parquet"
    pq.write_table(pa.table({":example": [42]}), col_f)
    assert dc.read_parquet(
        col_f.as_uri(),
        source=False,
        session=test_session,
        settings={"native_scan": "require"},
    ).to_list("example") == [(42,)]

    # 3. Local path containing literal `%20` reads exact file (no double-unquote)
    pct_dir = tmp_path / "dir%20literal"
    pct_dir.mkdir()
    pq.write_table(pa.table({"x": [7]}), pct_dir / "a.parquet")
    assert dc.read_parquet(
        str(pct_dir),
        source=False,
        session=test_session,
        settings={"native_scan": "require"},
    ).to_values("x") == [7]

    # 4. filter(...).select(...) runs natively (does not false-decline on implicit sys)
    f4 = tmp_path / "f4.parquet"
    pq.write_table(pa.table({"x": [1, 2, 3, 4], "y": [10, 20, 30, 40]}), f4)
    assert dc.read_parquet(
        f4.as_uri(),
        source=False,
        session=test_session,
        settings={"native_scan": "require"},
    ).filter(dc.C("x") >= 2).select("x").order_by("x").to_values("x") == [2, 3, 4]

    # 5. filter(...) followed by sys.id filter falls back safely in auto == off
    def _q_sys_after_filter(session, mode):
        return (
            dc.read_parquet(
                f4.as_uri(),
                source=False,
                session=session,
                settings={"native_scan": mode},
            )
            .filter(dc.C("x") >= 2)
            .filter(dc.C("sys.id") <= 2)
            .order_by("x")
            .to_values("x")
        )

    assert _q_sys_after_filter(test_session, "off") == [2, 3]
    assert _q_sys_after_filter(test_session, "auto") == [2, 3]
    with pytest.raises(NativeScanDeclined, match=r"observable sys\.id"):
        _q_sys_after_filter(test_session, "require")

    # 6. partitioning=None ignores k=v directory segments
    kv_dir = tmp_path / "x=5"
    kv_dir.mkdir()
    pq.write_table(pa.table({"x": [99]}), kv_dir / "a.parquet")
    assert dc.read_parquet(
        str(kv_dir),
        source=False,
        partitioning=None,
        session=test_session,
        settings={"native_scan": "require"},
    ).to_values("x") == [99]


def test_native_parquet_v2_qc_regressions(tmp_path, test_session):
    from pydantic import BaseModel, ConfigDict, Field

    from datachain.lib.file import File
    from datachain.lib.parquet_urls import resolve_http_access

    # 1. Filtered self-join on sys.id preserves row identity (auto == off)
    p = tmp_path / "self_join.parquet"
    pq.write_table(pa.table({"x": [0, 1], "a": [1, 2]}), p)
    for mode in ("off", "auto"):
        c = dc.read_parquet(
            p.as_uri(),
            session=test_session,
            settings={"native_scan": mode, "prefetch": 0},
        ).filter(dc.C("x") >= 1)
        assert c.select("x").merge(c, on="sys.id", inner=True).to_list(
            "x", "right_x"
        ) == [(1, 1)]

    # 2. Pydantic Field(alias=...) and allow_inf_nan=False fall back safely
    class Swapped(BaseModel):
        x: int | None = Field(alias="a")
        a: int | None = Field(alias="x")

    assert dc.read_parquet(
        p.as_uri(),
        source=False,
        output=Swapped,
        session=test_session,
        settings={"native_scan": "auto"},
    ).to_list("x", "a") == [(1, 0), (2, 1)]

    p_inf = tmp_path / "inf.parquet"
    pq.write_table(pa.table({"f": [1.0, float("inf")]}), p_inf)

    class Finite(BaseModel):
        model_config = ConfigDict(allow_inf_nan=False)
        f: float | None

    with pytest.raises(Exception, match=r"(?i)finite|validation"):
        dc.read_parquet(
            p_inf.as_uri(),
            source=False,
            output=Finite,
            session=test_session,
            settings={"native_scan": "auto"},
        ).to_list("f")

    # 3. partition_base_dir falls back to PyArrow Hive extraction
    nested = tmp_path / "p=1" / "base" / "p=2"
    nested.mkdir(parents=True)
    pq.write_table(pa.table({"x": [2]}), nested / "a.parquet")
    assert dc.read_storage(
        str(nested), session=test_session, settings={"native_scan": "auto"}
    ).parse_tabular(
        format="parquet",
        partitioning="hive",
        partition_base_dir=(tmp_path / "p=1" / "base").as_posix(),
        source=False,
    ).to_list("x", "p") == [(2, 2)]

    # 4. Ambiguous-key rejection redacts query secrets
    f = File(source="https://example.com", path="a.parquet?sig=SECRET_TOK")
    f._set_stream(test_session.catalog, caching_enabled=False)
    _, err = resolve_http_access(f)
    assert err is not None and "SECRET_TOK" not in err and "<REDACTED>" in err


def test_native_parquet_release_audit_regressions(tmp_path, test_session):
    from datachain.query.parquet import parse_hive_value
    from datachain.sql import types as dc_types

    # 1. Source metadata join preserves deterministic row identity across row groups
    rg_dir = tmp_path / "rg_order"
    rg_dir.mkdir()
    pq.write_table(
        pa.table({"x": list(range(5000))}),
        rg_dir / "a.parquet",
        row_group_size=1666,
    )
    pq.write_table(
        pa.table({"x": list(range(5000, 10000))}),
        rg_dir / "b.parquet",
        row_group_size=1666,
    )
    c_no_src = (
        dc.read_parquet(
            rg_dir.as_uri(),
            source=False,
            uniform_schema=True,
            session=test_session,
            settings={"native_scan": "require"},
        )
        .settings(sys=True)
        .order_by("sys.id")
        .to_list("sys.id", "x")
    )
    c_with_src = (
        dc.read_parquet(
            rg_dir.as_uri(),
            source=True,
            uniform_schema=True,
            session=test_session,
            settings={"native_scan": "require"},
        )
        .settings(sys=True)
        .order_by("sys.id")
        .select("sys.id", "x", "source.file.path")
        .to_list("sys.id", "x")
    )
    assert c_with_src == c_no_src

    # 2. Strict UTF-8 decoding in Hive values declines malformed %FF
    ok, _ = parse_hive_value("%FF", dc_types.String())
    assert ok is False

    # 3. Non-parquet CSV read succeeds even with native_scan='require'
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text("a,b\n1,hello\n2,world\n", encoding="utf-8")
    assert (
        dc.read_csv(
            csv_path.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": "require"},
        )
        .order_by("a")
        .to_list("a", "b")
    ) == [(1, "hello"), (2, "world")]


def test_native_parquet_post_insert_file_changed_and_hive_row_number_and_md5(
    tmp_path, test_session, monkeypatch
):
    from datachain.lib.file import File, FileChangedError
    from datachain.query import parquet as pq_mod
    from datachain.query.parquet import NativeScanDeclined

    # 1. FileChangedError raised during post-insert verification must propagate
    #    (not be caught by OSError and turned into NativeScanDeclined).
    p = tmp_path / "post_changed.parquet"
    pq.write_table(pa.table({"x": [1, 2, 3]}), p)

    def _boom_verify(_files):
        raise FileChangedError("file://", "post_changed.parquet", "changed mid-read")

    monkeypatch.setattr(pq_mod, "_verify_unpinned_files", _boom_verify)
    with pytest.raises(FileChangedError, match="changed mid-read"):
        dc.read_parquet(
            p.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": "auto"},
        ).to_list("x")
    monkeypatch.undo()

    # 2. Physical 'file_row_number' column with Hive partitioning declines up front
    hive_dir = tmp_path / "hive_frn" / "part=a"
    hive_dir.mkdir(parents=True)
    pq.write_table(
        pa.table({"file_row_number": [10, 20], "v": [1, 2]}), hive_dir / "f.parquet"
    )
    with pytest.raises(NativeScanDeclined, match="file_row_number"):
        dc.read_parquet(
            (tmp_path / "hive_frn").as_uri(),
            source=False,
            partitioning="hive",
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("file_row_number", "part", "v")
    # In auto mode it falls back cleanly to Python reader
    assert (
        dc.read_parquet(
            (tmp_path / "hive_frn").as_uri(),
            source=False,
            partitioning="hive",
            session=test_session,
            settings={"native_scan": "auto"},
        )
        .order_by("file_row_number")
        .to_list("file_row_number", "part", "v")
    ) == [(10, "a", 1), (20, "a", 2)]

    # 3. Custom File subclass overriding md5 with a non-str type works natively
    class CustomMd5File(File):
        md5: int = 0  # type: ignore[assignment]

    p2 = tmp_path / "custom_md5.parquet"
    pq.write_table(pa.table({"x": [7, 8]}), p2)
    f_obj = CustomMd5File.at(p2.as_uri(), session=test_session)
    f_obj.md5 = 42
    files_chain = dc.read_values(file=[f_obj], session=test_session)
    res = (
        files_chain.settings(native_scan="require")
        .parse_tabular(format="parquet", source=False)
        .order_by("x")
        .to_values("x")
    )
    assert res == [7, 8]


def test_resolve_local_path_rejects_glob_metacharacters(tmp_path, test_session):
    """Paths containing `*`, `?`, or `[` must NOT expand as DuckDB globs.

    Specifically, reading `q[1]/a.parquet` must read `q[1]/a.parquet` (via Python
    fallback) and must NEVER match `q1/a.parquet`!
    """
    decoy_dir = tmp_path / "q1"
    decoy_dir.mkdir()
    pq.write_table(pa.table({"x": [999]}), decoy_dir / "a.parquet")

    bracket_dir = tmp_path / "q[1]"
    bracket_dir.mkdir()
    pq.write_table(pa.table({"x": [42]}), bracket_dir / "a.parquet")

    listed = dc.read_storage(str(tmp_path), session=test_session).filter(
        dc.C("file.path").like("%q[1]%")
    )

    with pytest.raises(NativeScanDeclined, match="glob metacharacters"):
        listed.settings(native_scan="require").parse_tabular(
            format="parquet", source=False
        ).to_values("x")

    assert listed.settings(native_scan="auto").parse_tabular(
        format="parquet", source=False
    ).to_values("x") == [42]

    # Also verify `*` and `?` metacharacters are rejected by _resolve_local_path.
    # Windows forbids `*` and `?` in filesystem names, so test via real dirs on POSIX
    # and always exercise _resolve_local_path directly with mocked paths everywhere.
    if sys.platform != "win32":
        for bad_dir in ("star*dir", "quest?dir"):
            d = tmp_path / bad_dir
            d.mkdir()
            pq.write_table(pa.table({"x": [7]}), d / "a.parquet")
            sub = dc.read_storage(str(tmp_path), session=test_session).filter(
                dc.C("file.path").like(f"%{bad_dir}%")
            )
            with pytest.raises(NativeScanDeclined, match="glob metacharacters"):
                sub.settings(native_scan="require").parse_tabular(
                    format="parquet", source=False
                ).to_values("x")

    from types import SimpleNamespace

    from fsspec.implementations.local import LocalFileSystem

    from datachain.query.parquet import _resolve_local_path

    fake_client = SimpleNamespace(fs=LocalFileSystem(), check_unchanged=lambda _f: None)
    fake_catalog = SimpleNamespace(get_client=lambda _s: fake_client)
    for bad_path in (
        "C:/tmp/star*dir/a.parquet",
        r"C:\tmp\star*dir\a.parquet",
        "C:/tmp/quest?dir/a.parquet",
    ):
        fake_file = SimpleNamespace(
            source="file:///",
            _catalog=fake_catalog,
            get_fs_path=lambda p=bad_path: p,
        )
        with pytest.raises(NativeScanDeclined, match="glob metacharacters"):
            _resolve_local_path(fake_file)  # type: ignore[arg-type]


def test_verify_parquet_batch_schemas_catches_type_mismatch(tmp_path, test_session):
    """Incompatible Parquet footers must decline when ``all_schemas_verified=False``."""
    import sqlalchemy as sa

    from datachain.data_storage.warehouse.duckdb_parquet import insert_native_files
    from datachain.lib.arrow_native import FileScanColumn, FileScanPlan
    from datachain.query.parquet import FileScanBatch, FileScanFile
    from datachain.sql import types as dc_types

    wh = test_session.catalog.warehouse
    f_int = tmp_path / "f1.parquet"
    f_flt = tmp_path / "f2.parquet"
    pq.write_table(pa.table({"x": pa.array([1, 2], type=pa.int64())}), f_int)
    pq.write_table(pa.table({"x": pa.array([3.7, 4.2], type=pa.float64())}), f_flt)

    plan = FileScanPlan(
        columns=(
            FileScanColumn(
                name="x",
                physical_name="x",
                sql_type=dc_types.Int64(),
                expected_type="int64",
            ),
        ),
        hive=(),
        all_schemas_verified=False,
        physical_names=frozenset({"x"}),
    )
    tbl = wh.create_udf_table([sa.Column("x", dc_types.Int64())])
    try:
        batch = FileScanBatch(
            files=(
                FileScanFile(uri=str(f_int)),
                FileScanFile(uri=str(f_flt)),
            )
        )
        with pytest.raises(NativeScanDeclined, match="schema mismatch"):
            insert_native_files(wh, tbl, plan, batch)
    finally:
        wh.drop_table(tbl)


def test_native_scan_warns_on_runtime_failure_not_upfront_decline(
    tmp_path, test_session, monkeypatch, caplog
):
    """Runtime native scan failure emits a redacted WARNING; upfront declines do not."""
    import logging

    f = tmp_path / "data.parquet"
    pq.write_table(pa.table({"id": pa.array([1, 2, 3], type=pa.int64())}), f)

    with caplog.at_level(logging.INFO, logger="datachain"):
        # Upfront eligibility declines (nested column= and limit/nrows) must NOT warn.
        caplog.clear()
        recs = (
            dc.read_parquet(str(f), session=test_session, column="rec", source=False)
            .settings(native_scan="auto")
            .to_values("rec.id")
        )
        assert sorted(recs) == [1, 2, 3]
        lim = (
            dc.read_parquet(str(f), session=test_session, source=False)
            .settings(native_scan="auto")
            .limit(2)
            .to_values("id")
        )
        assert len(lim) == 2
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

        # Runtime scan failure in auto mode emits one redacted WARNING and falls back.
        caplog.clear()
        wh = test_session.catalog.warehouse

        def _boom(*args, **kwargs):
            raise RuntimeError(
                "HTTP 500 on https://b.s3.amazonaws.com/a.parquet"
                "?X-Amz-Signature=SECRET_SIG_999"
            )

        monkeypatch.setattr(wh, "supports_single_pass_native_copy", False)
        monkeypatch.setattr(wh, "insert_native_files", _boom)
        vals = (
            dc.read_parquet(str(f), session=test_session, source=False)
            .settings(native_scan="auto")
            .to_values("id")
        )
        assert sorted(vals) == [1, 2, 3]
        warnings = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ]
        assert len(warnings) == 1
        assert warnings[0].startswith("Fast parquet scan failed (")
        assert warnings[0].endswith("); retrying with slower fallback reader.")
        assert "SECRET_SIG_999" not in warnings[0]
        assert "<REDACTED>" in warnings[0]

        # In require mode, runtime failure raises NativeScanDeclined without warning.
        caplog.clear()
        with pytest.raises(NativeScanDeclined):
            (
                dc.read_parquet(str(f), session=test_session, source=False)
                .settings(native_scan="require")
                .to_values("id")
            )
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_native_parquet_multifile_row_offset_parity_and_no_sort(
    tmp_path, test_session, monkeypatch
):
    """Multi-file Parquet with source=True / Hive uses footer row_offsets (no
    WINDOW / ORDER_BY) and matches Python sys.id/sys.rand even with 0-row files."""
    from datachain.data_storage.warehouse import duckdb_parquet as dp

    root = tmp_path / "hive_zero"
    specs = [
        ("part=a", "f0.parquet", [10, 20, 30]),
        ("part=b", "f1.parquet", []),  # 0-row Parquet in the middle
        ("part=c", "f2.parquet", [40, 50]),
        ("part=d", "f3.parquet", []),  # second 0-row Parquet
        ("part=e", "f4.parquet", [60, 70, 80, 90]),
    ]
    for sub, fname, vals in specs:
        d = root / sub
        d.mkdir(parents=True)
        pq.write_table(
            pa.table({"val": pa.array(vals, type=pa.int64())}),
            d / fname,
        )

    def _run(mode: str, *, source: bool):
        cols = (
            ("sys.id", "sys.rand", "val", "part", "source.index", "source.file.path")
            if source
            else ("sys.id", "sys.rand", "val", "part")
        )
        rows = (
            dc.read_storage(
                root.as_uri(),
                session=test_session,
                settings={"native_scan": mode},
            )
            .order_by("file.path")
            .parse_tabular(
                format="parquet",
                partitioning="hive",
                source=source,
            )
            .settings(sys=True)
            .order_by("sys.id")
            .to_list(*cols)
        )
        if source:
            return [(*r[:-1], str(r[-1]).rsplit("/", 1)[-1]) for r in rows]
        return rows

    native_src = _run("require", source=True)
    py_src = _run("off", source=True)
    native_nosrc = _run("require", source=False)

    assert [r[0] for r in native_src] == list(range(1, 10))
    assert [(r[0], r[2], r[3], r[4], r[5]) for r in native_src] == [
        (r[0], r[2], r[3], r[4], r[5]) for r in py_src
    ]
    assert [(r[0], r[1], r[2], r[3]) for r in native_src] == native_nosrc
    # Exact file-relative source.index across non-empty files skipping 0-row files
    assert [(r[2], r[4], r[5]) for r in native_src] == [
        (10, 0, "f0.parquet"),
        (20, 1, "f0.parquet"),
        (30, 2, "f0.parquet"),
        (40, 0, "f2.parquet"),
        (50, 1, "f2.parquet"),
        (60, 0, "f4.parquet"),
        (70, 1, "f4.parquet"),
        (80, 2, "f4.parquet"),
        (90, 3, "f4.parquet"),
    ]

    # Verify fallback to row_number() OVER (ORDER BY ...) gives identical output
    monkeypatch.setattr(
        dp, "inspect_parquet_batch_footers", lambda *_a, **_kw: (False, None)
    )
    fallback_src = _run("require", source=True)
    assert fallback_src == native_src
    monkeypatch.undo()

    # Verify EXPLAIN plan of the generated scan SELECT has no WINDOW / ORDER_BY
    wh = test_session.catalog.warehouse
    captured_sql: list[tuple[str, list]] = []
    orig_build = wh.build_native_scan_select

    def _spy_build(*args, **kwargs):
        sel = orig_build(*args, **kwargs)
        args_compiled = wh.db.compile_to_args(sel)
        sql_text = args_compiled[0]
        params = list(args_compiled[1]) if len(args_compiled) > 1 else []
        captured_sql.append((sql_text, params))
        return sel

    monkeypatch.setattr(wh, "build_native_scan_select", _spy_build)
    _run("require", source=True)
    monkeypatch.undo()

    assert captured_sql, "Expected native scan SELECT to be built"
    sql_text, params = captured_sql[-1]
    plan_text = "\n".join(
        str(r[1])
        for r in wh.db.execute_str(f"EXPLAIN (FORMAT JSON) {sql_text}", params)
    )
    assert '"WINDOW"' not in plan_text
    assert '"ORDER_BY"' not in plan_text


@pytest.mark.parametrize("mode", ["auto", "off"])
def test_native_parquet_schema_drift_and_deferred_conflicts(
    tmp_path, test_session, mode
):
    from decimal import Decimal

    from datachain.lib.dc.utils import DatasetPrepareError

    d_mixed = tmp_path / "mixed"
    d_mixed.mkdir()
    t1 = {
        "id": pa.array([1, 2], pa.int32()),
        "score": pa.array([1.5, 2.5], pa.float32()),
        "bad": pa.array([10, 20], pa.int64()),
    }
    t2 = {
        "id": pa.array([3, 4], pa.int64()),
        "score": pa.array([3.25, 4.75], pa.float64()),
        "bad": pa.array(["x", "y"], pa.string()),
    }
    pq.write_table(pa.table(t1), d_mixed / "1.parquet")
    pq.write_table(pa.table(t2), d_mixed / "2.parquet")
    chain = dc.read_parquet(
        d_mixed.as_uri(),
        source=False,
        session=test_session,
        settings={"native_scan": mode},
    )
    assert chain.count() == 4
    if mode == "auto":
        assert (
            dc.read_parquet(
                d_mixed.as_uri(),
                source=False,
                session=test_session,
                settings={"native_scan": "require"},
            ).count()
            == 4
        )
    assert chain.select("id", "score").order_by("id").to_list("id", "score") == [
        (1, 1.5),
        (2, 2.5),
        (3, 3.25),
        (4, 4.75),
    ]
    for fn in (chain.to_list, lambda: chain.select("bad").to_list()):
        with pytest.raises(DatasetPrepareError, match="bad"):
            fn()

    d_dec = tmp_path / "dec"
    d_dec.mkdir()
    dec = pa.array([Decimal("1.25"), Decimal("2.50")], pa.decimal256(40, 2))
    pq.write_table(
        pa.table({"id": pa.array([1, 2], pa.int64()), "bad": dec}), d_dec / "1.parquet"
    )
    dec_mode = "require" if mode == "auto" else "off"
    dec_chain = dc.read_parquet(
        d_dec.as_uri(),
        source=False,
        session=test_session,
        settings={"native_scan": dec_mode},
    )
    assert dec_chain.count() == 2
    assert dec_chain.select("id").order_by("id").to_list("id") == [(1,), (2,)]
    with pytest.raises(DatasetPrepareError, match="bad") as exc:
        dec_chain.to_list()
    assert "Unable to merge fields across files" not in str(exc.value)
