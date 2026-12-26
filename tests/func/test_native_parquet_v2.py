"""Tests for E3v2-PR 1: uniform Parquet planner, batch orchestrator, local DuckDB."""

from datetime import UTC, datetime

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import datachain as dc
from datachain.lib.arrow import ArrowGenerator
from datachain.query.parquet import NativeScanDeclined


@pytest.fixture(autouse=True)
def _require_native_parquet(test_session):
    if not test_session.catalog.warehouse.supports_native_parquet:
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
        test_session.catalog.warehouse, "supports_parquet_file_row_number", False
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
