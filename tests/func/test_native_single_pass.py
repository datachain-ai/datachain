"""Tests for single-pass DuckDB COPY fusion (read_<format> -> COPY TO)."""

import datetime as dt
import os
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import datachain as dc
from datachain import C
from datachain.data_storage.warehouse import duckdb_parquet as ddb_pq
from datachain.error import DatasetNotFoundError
from datachain.lib.file import FileChangedError
from datachain.query import parquet as dc_pq
from datachain.query.parquet import NativeScanDeclined


@pytest.fixture(autouse=True)
def _require_single_pass(test_session):
    wh = test_session.catalog.warehouse
    if not getattr(wh, "supports_single_pass_native_copy", False):
        pytest.skip("Warehouse does not support single-pass native COPY")
    if getattr(wh.db, "datasets_dir", None) is None:
        pytest.skip("Warehouse has no datasets_dir for managed Parquet staging")


class _Event(dc.DataModel):
    id: int
    name: str
    score: float


def _spy_single_pass(monkeypatch):
    """Spy on single-pass vs eager tmp_table without touching warehouse.__dict__."""
    counts = {"single_pass": 0, "insert": 0}
    orig_build = ddb_pq.build_native_scan_select
    orig_insert = ddb_pq.insert_native_files

    def spy_build(plan, batch, **kwargs):
        counts["single_pass"] += 1
        return orig_build(plan, batch, **kwargs)

    def spy_insert(warehouse, table, plan, batch, *, first_id=1):
        counts["insert"] += 1
        return orig_insert(warehouse, table, plan, batch, first_id=first_id)

    monkeypatch.setattr(ddb_pq, "build_native_scan_select", spy_build)
    monkeypatch.setattr(ddb_pq, "insert_native_files", spy_insert)
    return counts


def _tmp_parquet_files(ds_dir: str) -> set[str]:
    if not os.path.isdir(ds_dir):
        return set()
    return {f for f in os.listdir(ds_dir) if f.endswith(".tmp.parquet")}


def _make_sample_files(tmp_path):
    pq_dir = tmp_path / "pq"
    pq_dir.mkdir()
    t0 = dt.datetime(2024, 1, 2, 3, 4, 5, 123456, tzinfo=dt.UTC)
    t1 = dt.datetime(2025, 6, 7, 8, 9, 10, tzinfo=dt.UTC)
    tbl1 = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "name": pa.array(["alice", "bob"], type=pa.string()),
            "score": pa.array([1.5, 2.5], type=pa.float64()),
            "ts": pa.array([t0, t1], type=pa.timestamp("us", tz="UTC")),
        }
    )
    tbl2 = pa.table(
        {
            "id": pa.array([3, 4], type=pa.int64()),
            "name": pa.array(["carol", "dave"], type=pa.string()),
            "score": pa.array([3.5, 4.5], type=pa.float64()),
            "ts": pa.array([t1, t0], type=pa.timestamp("us", tz="UTC")),
        }
    )
    pq.write_table(tbl1, pq_dir / "p1.parquet")
    pq.write_table(tbl2, pq_dir / "p2.parquet")

    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    (csv_dir / "c1.csv").write_text("id,name,score\n1,alice,1.5\n2,bob,2.5\n")
    (csv_dir / "c2.csv").write_text("id,name,score\n3,carol,3.5\n4,dave,4.5\n")

    jsonl_dir = tmp_path / "jsonl"
    jsonl_dir.mkdir()
    (jsonl_dir / "j1.jsonl").write_text(
        '{"id": 1, "name": "alice", "score": 1.5}\n'
        '{"id": 2, "name": "bob", "score": 2.5}\n'
    )
    (jsonl_dir / "j2.jsonl").write_text(
        '{"id": 3, "name": "carol", "score": 3.5}\n'
        '{"id": 4, "name": "dave", "score": 4.5}\n'
    )
    return pq_dir, csv_dir, jsonl_dir


@pytest.mark.parametrize("fmt", ["parquet", "csv", "jsonl"])
def test_single_pass_triggers_for_save_and_exports(
    tmp_path, test_session, monkeypatch, fmt
):
    pq_dir, csv_dir, jsonl_dir = _make_sample_files(tmp_path)

    def _chain(mode="auto"):
        if fmt == "parquet":
            return dc.read_parquet(
                pq_dir.as_uri(),
                source=False,
                session=test_session,
                settings={"native_scan": mode},
            )
        if fmt == "csv":
            return dc.read_csv(
                csv_dir.as_uri(),
                source=False,
                session=test_session,
                settings={"native_scan": mode},
            )
        return dc.read_json(
            jsonl_dir.as_uri(),
            format="jsonl",
            spec=_Event,
            schema_from=None,
            session=test_session,
            settings={"native_scan": mode},
        )

    counts = _spy_single_pass(monkeypatch)

    # 1. save() — parity vs native_scan="off" and vs eager tmp_table (with sys.rand)
    ds_sp = _chain("require").save(f"sp_save_{fmt}")
    assert counts == {"single_pass": 1, "insert": 0}
    ds_off = _chain("off").save(f"off_save_{fmt}")
    wh = test_session.catalog.warehouse
    with monkeypatch.context() as mp:
        mp.setattr(wh, "supports_single_pass_native_copy", False)
        ds_eager = _chain("require").save(f"eager_save_{fmt}")
    data_cols = (
        ["sys.id", "jsonl.id", "jsonl.name", "jsonl.score"]
        if fmt == "jsonl"
        else ["sys.id", "id", "name", "score"] + (["ts"] if fmt == "parquet" else [])
    )
    assert ds_sp.to_list(*data_cols) == ds_off.to_list(*data_cols)
    assert ds_sp.to_list("sys.rand", *data_cols) == ds_eager.to_list(
        "sys.rand", *data_cols
    )

    # 2. to_parquet()
    counts["single_pass"] = counts["insert"] = 0
    out_pq_sp = tmp_path / f"out_sp_{fmt}.parquet"
    out_pq_off = tmp_path / f"out_off_{fmt}.parquet"
    _chain("require").to_parquet(out_pq_sp)
    assert counts == {"single_pass": 1, "insert": 0}
    _chain("off").to_parquet(out_pq_off)
    assert pq.read_table(out_pq_sp).to_pydict() == pq.read_table(out_pq_off).to_pydict()

    # 3. to_csv()
    counts["single_pass"] = counts["insert"] = 0
    out_csv_sp = tmp_path / f"out_sp_{fmt}.csv"
    out_csv_off = tmp_path / f"out_off_{fmt}.csv"
    # Parquet sample has ts (datetime) which native CSV declines; project scalar cols.
    c_sp = (
        _chain("require").select("id", "name", "score")
        if fmt == "parquet"
        else _chain("require")
    )
    c_off = (
        _chain("off").select("id", "name", "score")
        if fmt == "parquet"
        else _chain("off")
    )
    c_sp.to_csv(out_csv_sp)
    assert counts == {"single_pass": 1, "insert": 0}
    c_off.to_csv(out_csv_off)
    assert out_csv_sp.read_text() == out_csv_off.read_text()

    # 4. to_jsonl()
    counts["single_pass"] = counts["insert"] = 0
    out_jl_sp = tmp_path / f"out_sp_{fmt}.jsonl"
    out_jl_off = tmp_path / f"out_off_{fmt}.jsonl"
    c_sp.to_jsonl(out_jl_sp)
    assert counts == {"single_pass": 1, "insert": 0}
    c_off.to_jsonl(out_jl_off)
    assert out_jl_sp.read_text() == out_jl_off.read_text()


def test_single_pass_disabled_falls_back_to_insert_native_files(
    tmp_path, test_session, monkeypatch
):
    pq_dir, _, _ = _make_sample_files(tmp_path)
    wh = test_session.catalog.warehouse
    orig = wh.insert_native_files
    insert_calls = []

    def spy(table, plan, batch, *, first_id=1):
        insert_calls.append(len(batch.files))
        return orig(table, plan, batch, first_id=first_id)

    monkeypatch.setattr(wh, "supports_single_pass_native_copy", False)
    monkeypatch.setattr(wh, "insert_native_files", spy)
    dc.read_parquet(
        pq_dir.as_uri(),
        source=False,
        session=test_session,
        settings={"native_scan": "require"},
    ).save("spy_fallback_ds")
    assert insert_calls == [2]


def test_single_pass_parity_stored_rand_hive_source_and_empty(
    tmp_path, test_session, monkeypatch
):
    counts = _spy_single_pass(monkeypatch)

    # 1. DataChain-written Parquet with stored sys.rand (save(..., to=...))
    dc_pq_path = tmp_path / "dc_written.parquet"
    dc.read_values(
        id=[10, 20, 30],
        ts=[
            dt.datetime(2024, 5, 1, 12, 0, tzinfo=dt.UTC),
            dt.datetime(2024, 5, 2, 12, 0, tzinfo=dt.UTC),
            dt.datetime(2024, 5, 3, 12, 0, tzinfo=dt.UTC),
        ],
        session=test_session,
    ).save("src_dc_ds", to=dc_pq_path)

    counts["single_pass"] = counts["insert"] = 0
    ds_sp = dc.read_parquet(
        dc_pq_path.as_uri(),
        source=False,
        session=test_session,
        settings={"native_scan": "require"},
    ).save("stored_rand_sp")
    assert counts == {"single_pass": 1, "insert": 0}
    ds_off = dc.read_parquet(
        dc_pq_path.as_uri(),
        source=False,
        session=test_session,
        settings={"native_scan": "off"},
    ).save("stored_rand_off")
    assert ds_sp.to_list("sys.id", "sys.rand", "id", "ts") == ds_off.to_list(
        "sys.id", "sys.rand", "id", "ts"
    )

    # 2. Hive partitions + source=True
    hive_root = tmp_path / "hive"
    for yr, val in [(2024, 1), (2025, 2)]:
        d = hive_root / f"year={yr}"
        d.mkdir(parents=True)
        pq.write_table(pa.table({"v": [val, val + 10]}), d / "data.parquet")

    counts["single_pass"] = counts["insert"] = 0
    hive_sp = dc.read_parquet(
        hive_root.as_uri(),
        partitioning="hive",
        source=True,
        session=test_session,
        settings={"native_scan": "require"},
    ).save("hive_sp")
    assert counts == {"single_pass": 1, "insert": 0}
    hive_off = dc.read_parquet(
        hive_root.as_uri(),
        partitioning="hive",
        source=True,
        session=test_session,
        settings={"native_scan": "off"},
    ).save("hive_off")
    wh = test_session.catalog.warehouse
    with monkeypatch.context() as mp:
        mp.setattr(wh, "supports_single_pass_native_copy", False)
        hive_eager = dc.read_parquet(
            hive_root.as_uri(),
            partitioning="hive",
            source=True,
            session=test_session,
            settings={"native_scan": "require"},
        ).save("hive_eager")
    hive_cols = [
        "sys.id",
        "source.file.path",
        "source.index",
        "v",
        "year",
    ]
    assert hive_sp.to_list(*hive_cols) == hive_off.to_list(*hive_cols)
    assert hive_sp.to_list("sys.rand", *hive_cols) == hive_eager.to_list(
        "sys.rand", *hive_cols
    )

    # 3. Empty file list (all Hive partitions pruned)
    counts["single_pass"] = counts["insert"] = 0
    empty_sp = (
        dc.read_parquet(
            hive_root.as_uri(),
            partitioning="hive",
            source=False,
            session=test_session,
            settings={"native_scan": "require"},
        )
        .filter(C("year") == 1999)
        .save("empty_sp")
    )
    assert counts == {"single_pass": 1, "insert": 0}
    assert empty_sp.count() == 0
    assert empty_sp.to_list("v", "year") == []

    # Empty to_parquet / to_csv / to_jsonl
    empty_pq = tmp_path / "empty.parquet"
    empty_csv = tmp_path / "empty.csv"
    empty_jl = tmp_path / "empty.jsonl"
    base_empty = dc.read_parquet(
        hive_root.as_uri(),
        partitioning="hive",
        source=False,
        session=test_session,
        settings={"native_scan": "require"},
    ).filter(C("year") == 1999)
    base_empty.to_parquet(empty_pq)
    base_empty.to_csv(empty_csv)
    base_empty.to_jsonl(empty_jl)
    assert pq.read_table(empty_pq).num_rows == 0
    assert empty_csv.read_text() == '"v","year"\n'
    assert empty_jl.read_text() == ""


def test_single_pass_parquet_trailing_sql_fuses(tmp_path, test_session, monkeypatch):
    pq_dir, _, _ = _make_sample_files(tmp_path)
    counts = _spy_single_pass(monkeypatch)

    def _build(mode):
        return (
            dc.read_parquet(
                pq_dir.as_uri(),
                source=False,
                session=test_session,
                settings={"native_scan": mode},
            )
            .filter(C("id") >= 2)
            .mutate(doubled=C("id") * 2)
            .order_by("id", descending=True)
            .offset(1)
            .limit(2)
            .select("id", "name", "doubled")
        )

    ds_sp = _build("require").save("pq_fused_ops_sp")
    assert counts == {"single_pass": 1, "insert": 0}
    ds_off = _build("off").save("pq_fused_ops_off")
    wh = test_session.catalog.warehouse
    with monkeypatch.context() as mp:
        mp.setattr(wh, "supports_single_pass_native_copy", False)
        ds_eager = _build("require").save("pq_fused_ops_eager")
    assert ds_sp.to_list("sys.id", "id", "name", "doubled") == ds_off.to_list(
        "sys.id", "id", "name", "doubled"
    )
    assert ds_sp.to_list("sys.id", "sys.rand", "id", "name", "doubled") == (
        ds_eager.to_list("sys.id", "sys.rand", "id", "name", "doubled")
    )


def test_single_pass_csv_jsonl_no_fuse_with_filter_or_limit(
    tmp_path, test_session, monkeypatch
):
    # Bad row appears past PyArrow's 1 MiB inference block (CSV) and at the tail
    # (JSONL), so pushing filter/limit below error() would silently hide it!
    pad = "x" * 100
    bad_csv = tmp_path / "bad_tail.csv"
    bad_csv.write_text(
        "id,val,p\n" + f"1,10,{pad}\n" * 11_000 + f"3,not_an_int,{pad}\n"
    )

    bad_jsonl = tmp_path / "bad_tail.jsonl"
    bad_jsonl.write_text(
        '{"id": 1, "name": "a", "score": 1.0}\n'
        '{"id": 2, "name": "b", "score": 2.0}\n'
        '{"id": "BAD", "name": "c", "score": 3.0}\n'
    )

    counts = _spy_single_pass(monkeypatch)

    # CSV + limit(1) must NOT fuse (falls back to insert_native_files)
    with pytest.raises(NativeScanDeclined):
        (
            dc.read_csv(
                bad_csv.as_uri(),
                source=False,
                session=test_session,
                settings={"native_scan": "require"},
            )
            .limit(1)
            .save("csv_limit_req")
        )
    assert counts["insert"] >= 1

    # CSV + filter(id == 1) must NOT fuse
    counts["single_pass"] = counts["insert"] = 0
    with pytest.raises(NativeScanDeclined):
        (
            dc.read_csv(
                bad_csv.as_uri(),
                source=False,
                session=test_session,
                settings={"native_scan": "require"},
            )
            .filter(C("id") == 1)
            .save("csv_filter_req")
        )
    assert counts["insert"] >= 1

    # JSONL + filter / limit must NOT fuse, and in auto mode matches Python skipping
    counts["single_pass"] = counts["insert"] = 0
    with pytest.raises(NativeScanDeclined):
        (
            dc.read_json(
                bad_jsonl.as_uri(),
                format="jsonl",
                spec=_Event,
                schema_from=None,
                session=test_session,
                settings={"native_scan": "require"},
            )
            .limit(1)
            .save("jl_limit_req")
        )
    assert counts["insert"] >= 1

    jl_auto = (
        dc.read_json(
            bad_jsonl.as_uri(),
            format="jsonl",
            spec=_Event,
            schema_from=None,
            session=test_session,
            settings={"native_scan": "auto"},
        )
        .filter(C("jsonl.id") >= 1)
        .save("jl_filter_auto")
    )
    jl_off = (
        dc.read_json(
            bad_jsonl.as_uri(),
            format="jsonl",
            spec=_Event,
            schema_from=None,
            session=test_session,
            settings={"native_scan": "off"},
        )
        .filter(C("jsonl.id") >= 1)
        .save("jl_filter_off")
    )
    assert jl_auto.to_list("jsonl.id", "jsonl.name") == jl_off.to_list(
        "jsonl.id", "jsonl.name"
    )


def test_single_pass_csv_jsonl_runtime_error_fallback_and_cleanup(
    tmp_path, test_session, monkeypatch
):
    wh = test_session.catalog.warehouse
    ds_dir = wh.db.datasets_dir
    assert ds_dir is not None

    # JSONL with a bad row: auto mode falls back cleanly to Python (skips bad row);
    # require mode raises NativeScanDeclined.
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text(
        '{"id": 1, "name": "ok", "score": 1.0}\n'
        '{"id": "oops", "name": "bad", "score": 2.0}\n'
        '{"id": 3, "name": "ok2", "score": 3.0}\n'
    )

    counts = _spy_single_pass(monkeypatch)
    before_tmp = _tmp_parquet_files(ds_dir)

    with pytest.raises(NativeScanDeclined):
        dc.read_json(
            bad_jsonl.as_uri(),
            format="jsonl",
            spec=_Event,
            schema_from=None,
            session=test_session,
            settings={"native_scan": "require"},
        ).save("jl_bad_req")
    assert counts["single_pass"] >= 1 and counts["insert"] == 0
    assert _tmp_parquet_files(ds_dir) == before_tmp

    # Auto mode save() skips bad row and does NOT redundantly call insert_native_files
    counts["single_pass"] = counts["insert"] = 0
    ds_auto = dc.read_json(
        bad_jsonl.as_uri(),
        format="jsonl",
        spec=_Event,
        schema_from=None,
        session=test_session,
        settings={"native_scan": "auto"},
    ).save("jl_bad_auto")
    assert counts == {"single_pass": 1, "insert": 0}
    assert ds_auto.to_list("jsonl.id", "jsonl.name") == [(1, "ok"), (3, "ok2")]

    # Auto mode to_parquet() also skips bad row and leaves no staging dir
    out_dir = tmp_path / "out_jl"
    out_dir.mkdir()
    out_pq = out_dir / "res.parquet"
    counts["single_pass"] = counts["insert"] = 0
    dc.read_json(
        bad_jsonl.as_uri(),
        format="jsonl",
        spec=_Event,
        schema_from=None,
        session=test_session,
        settings={"native_scan": "auto"},
    ).to_parquet(out_pq)
    assert counts == {"single_pass": 1, "insert": 0}
    assert pq.read_table(out_pq).column("jsonl.id").to_pylist() == [1, 3]
    assert [f for f in os.listdir(out_dir) if f.startswith(".datachain-staging-")] == []

    # select_except dropping the invalid JSONL column STILL validates it!
    counts["single_pass"] = counts["insert"] = 0
    with pytest.raises(NativeScanDeclined):
        (
            dc.read_json(
                bad_jsonl.as_uri(),
                format="jsonl",
                spec=_Event,
                schema_from=None,
                session=test_session,
                settings={"native_scan": "require"},
            )
            .select_except("jsonl.id")
            .save("jl_except_bad")
        )
    assert counts == {"single_pass": 1, "insert": 0}

    # CSV non-projectable (output=...) with select() still validates dropped cols
    pad = "x" * 100
    bad_csv = tmp_path / "bad_col.csv"
    bad_csv.write_text("a,b,p\n" + f"1,10,{pad}\n" * 11_000 + f"2,1_000,{pad}\n")
    counts["single_pass"] = counts["insert"] = 0
    with pytest.raises(NativeScanDeclined):
        (
            dc.read_csv(
                bad_csv.as_uri(),
                source=False,
                output={"a": int, "b": int, "p": str},
                session=test_session,
                settings={"native_scan": "require"},
            )
            .select("a")
            .save("csv_out_proj_bad")
        )
    assert counts["single_pass"] >= 1 and counts["insert"] == 0
    assert _tmp_parquet_files(ds_dir) == before_tmp


def test_single_pass_toctou_before_publish(tmp_path, test_session, monkeypatch):
    pq_dir, _, _ = _make_sample_files(tmp_path)
    wh = test_session.catalog.warehouse
    ds_dir = wh.db.datasets_dir
    assert ds_dir is not None
    before_tmp = _tmp_parquet_files(ds_dir)

    def _boom_verify(files):
        raise FileChangedError("file://", "p1.parquet", "changed mid-copy")

    monkeypatch.setattr(dc_pq, "_verify_unpinned_files", _boom_verify)

    # 1. save() must NOT publish dataset or leak temp Parquet
    with pytest.raises(FileChangedError):
        dc.read_parquet(
            pq_dir.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": "require"},
        ).save("toctou_save_ds")
    assert _tmp_parquet_files(ds_dir) == before_tmp
    with pytest.raises(DatasetNotFoundError):
        dc.read_dataset("toctou_save_ds", session=test_session)

    # 2. to_parquet() must NOT publish target file or leak staging dir
    out_dir = tmp_path / "toctou_out"
    out_dir.mkdir()
    out_pq = out_dir / "never_created.parquet"
    with pytest.raises(FileChangedError):
        dc.read_parquet(
            pq_dir.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_parquet(out_pq)
    assert not out_pq.exists()
    assert os.listdir(out_dir) == []


def test_single_pass_multi_batch_falls_back_to_tmp_table(
    tmp_path, test_session, monkeypatch
):
    pq_dir, _, _ = _make_sample_files(tmp_path)
    counts = _spy_single_pass(monkeypatch)
    monkeypatch.setattr(dc_pq, "DEFAULT_BATCH_MAX_FILES", 1)

    ds_multi = dc.read_parquet(
        pq_dir.as_uri(),
        source=False,
        session=test_session,
        settings={"native_scan": "require"},
    ).save("multi_batch_fallback_ds")
    # 2 files with batch limit 1 -> 2 insert_native_files calls (which each call build)
    assert counts["insert"] == 2
    assert sorted(ds_multi.to_values("id")) == [1, 2, 3, 4]


def test_single_pass_records_lineage_and_storage_union(
    tmp_path, test_session, monkeypatch
):
    pq_dir, _, _ = _make_sample_files(tmp_path)
    dir_a = tmp_path / "u_a"
    dir_b = tmp_path / "u_b"
    dir_a.mkdir()
    dir_b.mkdir()
    pq.write_table(pa.table({"x": [1, 2]}), dir_a / "a.parquet")
    pq.write_table(pa.table({"x": [3, 4]}), dir_b / "b.parquet")

    counts = _spy_single_pass(monkeypatch)
    ds_sp = dc.read_parquet(
        pq_dir.as_uri(),
        source=False,
        session=test_session,
        settings={"native_scan": "require"},
    ).save("lineage_sp")
    assert counts == {"single_pass": 1, "insert": 0}

    ds_off = dc.read_parquet(
        pq_dir.as_uri(),
        source=False,
        session=test_session,
        settings={"native_scan": "off"},
    ).save("lineage_off")

    ms = test_session.catalog.metastore
    deps_sp = [
        (d.name, d.version)
        for d in ms.get_direct_dataset_dependencies(
            ds_sp._query.starting_step.dataset,
            ds_sp._query.starting_step.dataset_version,
        )
        if d
    ]
    deps_off = [
        (d.name, d.version)
        for d in ms.get_direct_dataset_dependencies(
            ds_off._query.starting_step.dataset,
            ds_off._query.starting_step.dataset_version,
        )
        if d
    ]
    assert deps_sp and deps_sp == deps_off

    # Multi-URI storage union (SQLUnion(from_storage=True)) fuses too!
    counts["single_pass"] = counts["insert"] = 0
    ds_union = dc.read_parquet(
        [dir_a.as_uri(), dir_b.as_uri()],
        source=False,
        session=test_session,
        settings={"native_scan": "require"},
    ).save("union_sp")
    assert counts == {"single_pass": 1, "insert": 0}
    assert sorted(ds_union.to_values("x")) == [1, 2, 3, 4]
    union_deps = [
        d.name
        for d in ms.get_direct_dataset_dependencies(
            ds_union._query.starting_step.dataset,
            ds_union._query.starting_step.dataset_version,
        )
        if d
    ]
    assert len(union_deps) == 2


def test_single_pass_qc_regressions_guards_and_errors(
    tmp_path, test_session, monkeypatch
):
    import duckdb

    from datachain.data_storage.warehouse.duckdb import DuckDBWarehouse
    from datachain.error import DataChainError

    # 1. Corrupt DataChain Parquet (NULL sys.rand & NULL non-nullable col)
    # must NOT bypass error() via filter/limit pushdown OR mutate overwrite!
    dc_pq = tmp_path / "dc_src.parquet"
    dc.read_values(id=[1, 2], val=[10, 20], session=test_session).save(
        "qc_dc_src", to=dc_pq
    )
    tbl = pq.read_table(dc_pq)
    bad_sr = tmp_path / "bad_sr.parquet"
    pq.write_table(
        tbl.set_column(
            tbl.schema.get_field_index("sys.rand"),
            "sys.rand",
            pa.array([111, None], type=pa.int64()),
        ),
        bad_sr,
    )
    for fn in (
        lambda c: c.filter(C("id") == 1).save("qc_sr_filter"),
        lambda c: c.limit(1).save("qc_sr_limit"),
    ):
        with pytest.raises(duckdb.InvalidInputException, match=r"NULL sys\.rand"):
            fn(
                dc.read_parquet(
                    bad_sr.as_uri(),
                    source=False,
                    session=test_session,
                    settings={"native_scan": "require"},
                )
            )

    bad_nn = tmp_path / "bad_nn.parquet"
    pq.write_table(
        tbl.set_column(
            tbl.schema.get_field_index("val"),
            "val",
            pa.array([10, None], type=pa.int64()),
        ),
        bad_nn,
    )
    with pytest.raises(
        duckdb.InvalidInputException, match="NULL value in non-nullable"
    ):
        (
            dc.read_parquet(
                bad_nn.as_uri(),
                source=False,
                session=test_session,
                settings={"native_scan": "require"},
            )
            .mutate(val=C("id") * 10)
            .save("qc_nn_mutate")
        )

    # 2. Duplicate case-insensitive column in save() raises DataChainError,
    # NOT NativeScanDeclined!
    pq_dir, csv_dir, _ = _make_sample_files(tmp_path)
    with pytest.raises(DataChainError, match="Duplicate column name") as exc_info:
        (
            dc.read_parquet(
                pq_dir.as_uri(),
                source=False,
                session=test_session,
                settings={"native_scan": "require"},
            )
            .mutate(ID=C("id") + 1)
            .save("qc_dup_col")
        )
    assert not isinstance(exc_info.value, NativeScanDeclined)

    # 3. Suffix arithmetic overflow raises OutOfRangeException, NOT NativeScanDeclined!
    with pytest.raises(duckdb.OutOfRangeException):
        (
            dc.read_parquet(
                pq_dir.as_uri(),
                source=False,
                session=test_session,
                settings={"native_scan": "require"},
            )
            .mutate(ovf=C("id") * (1 << 62))
            .save("qc_pq_ovf")
        )
    with pytest.raises(duckdb.OutOfRangeException):
        (
            dc.read_csv(
                csv_dir.as_uri(),
                source=False,
                session=test_session,
                settings={"native_scan": "require"},
            )
            .order_by(C("id") * (1 << 62))
            .save("qc_csv_ovf")
        )

    # 4. Target write I/O error (read-only datasets_dir) raises IOException /
    # PermissionError, NOT NativeScanDeclined! (POSIX only; Windows chmod does
    # not restrict directory writes.)
    if sys.platform != "win32":
        wh = test_session.catalog.warehouse
        ds_dir = wh.db.datasets_dir
        assert ds_dir is not None
        os.makedirs(ds_dir, exist_ok=True)
        chain_ro = dc.read_parquet(
            pq_dir.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": "require"},
        )
        os.chmod(ds_dir, 0o500)
        try:
            with pytest.raises((duckdb.IOException, PermissionError)) as ro_exc:
                chain_ro.save("qc_ro_dir")
            assert not isinstance(ro_exc.value, NativeScanDeclined)
        finally:
            os.chmod(ds_dir, 0o700)

    # 5. Computed SQLSelect overwriting dropped CSV column name still validates!
    pad = "x" * 100
    bad_csv = tmp_path / "qc_bad_label.csv"
    bad_csv.write_text("a,b,p\n" + f"1,10,{pad}\n" * 11_000 + f"2,1_000,{pad}\n")
    with pytest.raises(NativeScanDeclined):
        (
            dc.read_csv(
                bad_csv.as_uri(),
                source=False,
                output={"a": int, "b": int, "p": str},
                session=test_session,
                settings={"native_scan": "require"},
            )
            ._query.select((C("a") * 2).label("b"))
            .save("qc_csv_label")
        )

    # 6. Class-level supports_single_pass_native_copy=False declines single-pass fusion
    orig_cls_insert = DuckDBWarehouse.insert_native_files
    cls_calls = []

    def cls_spy(self, table, plan, batch, *, first_id=1):
        cls_calls.append(len(batch.files))
        return orig_cls_insert(self, table, plan, batch, first_id=first_id)

    monkeypatch.setattr(DuckDBWarehouse, "supports_single_pass_native_copy", False)
    monkeypatch.setattr(DuckDBWarehouse, "insert_native_files", cls_spy)
    dc.read_parquet(
        pq_dir.as_uri(),
        source=False,
        session=test_session,
        settings={"native_scan": "require"},
    ).save("qc_cls_spy")
    assert cls_calls == [2]


@pytest.mark.parametrize("cloud_type,version_aware", [("s3", False)], indirect=True)
def test_single_pass_csv_default_source_and_remote_export(
    tmp_path, cloud_test_catalog_upload, monkeypatch
):
    """Default dc.read_csv(dir, uniform_schema=True).to_parquet(...) with
    source=True fuses into a single-pass COPY for both local and remote targets."""
    import pyarrow.parquet as pq

    ctc = cloud_test_catalog_upload
    session = ctc.session
    csv_dir = tmp_path / "csv_src"
    csv_dir.mkdir()
    (csv_dir / "a.csv").write_text("id,name\n1,alice\n2,bob\n", encoding="utf-8")
    (csv_dir / "b.csv").write_text("id,name\n3,carol\n", encoding="utf-8")

    spies = _spy_single_pass(monkeypatch)
    out_local = tmp_path / "local.parquet"
    out_py = tmp_path / "py.parquet"
    dc.read_csv(
        csv_dir.as_uri(),
        uniform_schema=True,
        session=session,
        settings={"native_scan": "require"},
    ).to_parquet(out_local)
    assert spies["insert"] == 0
    assert spies["single_pass"] == 1

    dc.read_csv(
        csv_dir.as_uri(),
        uniform_schema=True,
        session=session,
        settings={"native_scan": "off"},
    ).to_parquet(out_py)
    t_nat, t_py = pq.read_table(out_local), pq.read_table(out_py)
    assert t_nat.schema.names == t_py.schema.names
    assert [f.type for f in t_nat.schema] == [f.type for f in t_py.schema]
    assert sorted(t_nat.column("id").to_pylist()) == [1, 2, 3]
    assert sorted(t_nat.column("source.index").to_pylist()) == [0, 0, 1]

    # Single-pass COPY + remote S3 emulator upload
    remote_uri = f"{ctc.src_uri}/single_pass_src.parquet"
    f_rem = dc.read_csv(
        csv_dir.as_uri(),
        uniform_schema=True,
        session=session,
        settings={"native_scan": "require"},
    ).to_parquet(remote_uri)
    assert spies["insert"] == 0
    assert spies["single_pass"] == 2
    assert f_rem.size > 0
    assert dc.read_parquet(remote_uri, source=False, session=session).order_by(
        "id"
    ).to_list("id", "name") == [(1, "alice"), (2, "bob"), (3, "carol")]

    # Non-path-bearing write OSError (e.g. ENOSPC) propagates, NOT NativeScanDeclined
    def _enospc(*args, **kwargs):
        raise OSError("IO Error: No space left on device")

    monkeypatch.setattr(session.catalog.warehouse, "copy_query_to_file", _enospc)
    with pytest.raises(OSError, match="No space left on device") as os_exc:
        dc.read_csv(
            csv_dir.as_uri(),
            uniform_schema=True,
            session=session,
            settings={"native_scan": "require"},
        ).to_parquet(tmp_path / "enospc.parquet")
    assert not isinstance(os_exc.value, NativeScanDeclined)
    monkeypatch.undo()

    # uniform_schema=True Parquet footer mismatch is NOT double-wrapped
    pq_mis = tmp_path / "pq_mismatch"
    pq_mis.mkdir()
    pq.write_table(
        pa.table({"a": pa.array([1, 2], type=pa.int64())}), pq_mis / "1.parquet"
    )
    pq.write_table(
        pa.table({"a": pa.array([1.5, 2.5], type=pa.float64())}), pq_mis / "2.parquet"
    )
    with pytest.raises(NativeScanDeclined) as mis_exc:
        dc.read_parquet(
            pq_mis.as_uri(),
            source=False,
            uniform_schema=True,
            session=session,
            settings={"native_scan": "require"},
        ).to_parquet(tmp_path / "mismatch.parquet")
    assert str(mis_exc.value).count("Native scan required but declined:") == 1


def test_single_pass_save_to_external_parquet(tmp_path, test_session, monkeypatch):
    """read_csv(...).save('ds', to=out_pq) and read_parquet(...).filter(...).save(...)
    fuse into a single-pass COPY without intermediate temp tables, preserving
    lineage, preview, stats, and clean fallback on bad CSV."""
    pq_dir, csv_dir, _ = _make_sample_files(tmp_path)
    cat = test_session.catalog
    counts = _spy_single_pass(monkeypatch)

    # 1. read_csv(dir).save("ds", to=out_pq) with default source=True
    out_csv_sp = tmp_path / "csv_sp.parquet"
    out_csv_py = tmp_path / "csv_py.parquet"
    ds_csv_sp = dc.read_csv(
        csv_dir.as_uri(),
        uniform_schema=True,
        session=test_session,
        settings={"native_scan": "require"},
    ).save("sp_ext_csv", to=out_csv_sp)
    assert counts == {"single_pass": 1, "insert": 0}

    ds_csv_py = dc.read_csv(
        csv_dir.as_uri(),
        uniform_schema=True,
        session=test_session,
        settings={"native_scan": "off"},
    ).save("py_ext_csv", to=out_csv_py)
    v_sp = cat.get_dataset(
        "sp_ext_csv", versions=["1.0.0"], include_preview=True
    ).get_version("1.0.0")
    v_py = cat.get_dataset(
        "py_ext_csv", versions=["1.0.0"], include_preview=True
    ).get_version("1.0.0")
    assert (v_sp.num_objects, v_sp.size, v_sp.feature_schema) == (
        v_py.num_objects,
        v_py.size,
        v_py.feature_schema,
    )
    from datachain.lib.arrow import derive_sys_rand

    assert v_sp.size > 0
    assert v_sp.preview is not None and v_py.preview is not None
    assert [{k: v for k, v in r.items() if k != "sys__rand"} for r in v_sp.preview] == [
        {k: v for k, v in r.items() if k != "sys__rand"} for r in v_py.preview
    ]
    assert [r["sys__rand"] for r in v_sp.preview] == derive_sys_rand(
        [1, 2, 3, 4]
    ).to_pylist()
    assert ds_csv_sp.settings(sys=True).order_by("sys.id").to_list(
        "sys.id", "id", "name", "source.index", "source.file.size"
    ) == ds_csv_py.settings(sys=True).order_by("sys.id").to_list(
        "sys.id", "id", "name", "source.index", "source.file.size"
    )
    deps_sp = [
        (d.name, d.version)
        for d in cat.get_dataset_dependencies("sp_ext_csv", "1.0.0")
        if d is not None
    ]
    deps_py = [
        (d.name, d.version)
        for d in cat.get_dataset_dependencies("py_ext_csv", "1.0.0")
        if d is not None
    ]
    assert deps_sp == deps_py and len(deps_sp) == 1

    # 2. read_parquet(dir, uniform_schema=True).filter(...).save("ds", to=out_pq)
    # with default source=True
    counts["single_pass"] = counts["insert"] = 0
    out_pq_sp = tmp_path / "pq_sp.parquet"
    out_pq_py = tmp_path / "pq_py.parquet"
    ds_pq_sp = (
        dc.read_parquet(
            pq_dir.as_uri(),
            uniform_schema=True,
            session=test_session,
            settings={"native_scan": "require"},
        )
        .filter(dc.C("id") >= 2)
        .save("sp_ext_pq", to=out_pq_sp)
    )
    assert counts == {"single_pass": 1, "insert": 0}
    ds_pq_py = (
        dc.read_parquet(
            pq_dir.as_uri(),
            uniform_schema=True,
            session=test_session,
            settings={"native_scan": "off"},
        )
        .filter(dc.C("id") >= 2)
        .save("py_ext_pq", to=out_pq_py)
    )
    assert sorted(ds_pq_sp.to_list("id", "source.index", "source.file.size")) == sorted(
        ds_pq_py.to_list("id", "source.index", "source.file.size")
    )

    # 3. Bad CSV falls back cleanly under auto mode without leaking CREATED version
    bad_csv = tmp_path / "bad_ext.csv"
    bad_csv.write_text("a,b\n1,10\n2,1_000\n", encoding="utf-8")
    counts["single_pass"] = counts["insert"] = 0
    out_bad = tmp_path / "bad_ext.parquet"
    ds_bad = dc.read_csv(
        bad_csv.as_uri(),
        source=False,
        output={"a": int, "b": int},
        session=test_session,
        settings={"native_scan": "auto"},
    ).save("sp_ext_bad_auto", to=out_bad)
    assert counts["insert"] == 0
    assert ds_bad.version == "1.0.0"
    assert sorted(ds_bad.to_list("a", "b")) == [(1, 10), (2, 1000)]


def test_single_pass_parquet_footer_null_free_unblocks_filter_and_limit(
    tmp_path, test_session, monkeypatch
):
    """Footer stats_null_count == 0 unblocks single-pass COPY for filtered/limited
    DataChain Parquet (not_null + stored_rand), while NULLs or missing stats still
    safely fall back and raise exact errors."""
    import duckdb

    counts = _spy_single_pass(monkeypatch)

    # 1. Clean DataChain-written Parquet (has stored_rand + non-nullable id/val)
    dc_pq = tmp_path / "clean_dc.parquet"
    dc.read_values(
        id=[10, 20, 30, 40],
        val=["a", "b", "c", "d"],
        session=test_session,
    ).order_by("id").save("nf_src", to=dc_pq)

    for tag, transform in [
        ("filter", lambda c: c.filter(C("id") >= 20)),
        ("limit", lambda c: c.limit(2)),
        ("offset_limit", lambda c: c.offset(1).limit(2)),
    ]:
        counts["single_pass"] = counts["insert"] = 0
        ds_sp = transform(
            dc.read_parquet(
                dc_pq.as_uri(),
                source=False,
                session=test_session,
                settings={"native_scan": "require"},
            )
        ).save(f"nf_{tag}_sp")
        assert counts == {"single_pass": 1, "insert": 0}, tag

        ds_off = transform(
            dc.read_parquet(
                dc_pq.as_uri(),
                source=False,
                session=test_session,
                settings={"native_scan": "off"},
            )
        ).save(f"nf_{tag}_off")
        assert ds_sp.to_list("sys.rand", "id", "val") == ds_off.to_list(
            "sys.rand", "id", "val"
        ), tag

    # Also fuses filter -> to_parquet
    counts["single_pass"] = counts["insert"] = 0
    out_pq = tmp_path / "filtered_out.parquet"
    dc.read_parquet(
        dc_pq.as_uri(),
        source=False,
        session=test_session,
        settings={"native_scan": "require"},
    ).filter(C("id") >= 30).to_parquet(out_pq)
    assert counts == {"single_pass": 1, "insert": 0}
    assert pq.read_table(out_pq).column("id").to_pylist() == [30, 40]

    # 2. Multi-row-group Parquet where RG 0 is clean and RG 1 has NULL in not_null col:
    # filter/limit skipping RG 1 must still fall back and raise NULL error!
    tbl = pq.read_table(dc_pq)
    bad_rg = tmp_path / "bad_rg2.parquet"
    bad_tbl = tbl.set_column(
        tbl.schema.get_field_index("val"),
        "val",
        pa.array(["a", "b", "c", None], type=pa.string()),
    )
    pq.write_table(bad_tbl, bad_rg, row_group_size=2)
    counts["single_pass"] = counts["insert"] = 0
    with pytest.raises(
        duckdb.InvalidInputException, match="NULL value in non-nullable"
    ):
        (
            dc.read_parquet(
                bad_rg.as_uri(),
                source=False,
                session=test_session,
                settings={"native_scan": "require"},
            )
            .filter(C("id") == 10)
            .save("nf_bad_rg2")
        )
    assert counts["insert"] == 1

    # 3. Missing stats (write_statistics=False): safely falls back to tmp_table!
    nostats_clean = tmp_path / "nostats_clean.parquet"
    pq.write_table(tbl, nostats_clean, write_statistics=False)
    counts["single_pass"] = counts["insert"] = 0
    ds_ns = (
        dc.read_parquet(
            nostats_clean.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": "require"},
        )
        .limit(2)
        .save("nf_nostats_clean")
    )
    assert counts["insert"] == 1
    assert ds_ns.to_values("id") == [10, 20]

    nostats_bad = tmp_path / "nostats_bad.parquet"
    pq.write_table(bad_tbl, nostats_bad, write_statistics=False)
    with pytest.raises(
        duckdb.InvalidInputException, match="NULL value in non-nullable"
    ):
        (
            dc.read_parquet(
                nostats_bad.as_uri(),
                source=False,
                session=test_session,
                settings={"native_scan": "require"},
            )
            .limit(1)
            .save("nf_nostats_bad")
        )


def test_single_pass_batch_limit_fails_fast_before_probes_and_batches(
    tmp_path, test_session, monkeypatch
):
    """Manifests exceeding single-batch file count or byte limits fail fast in SQL
    before probing CSV headers or iterating batches; a single large file still fuses."""
    csv_dir = tmp_path / "csv3"
    csv_dir.mkdir()
    for i in range(3):
        (csv_dir / f"f{i}.csv").write_text(f"id,name\n{i},n{i}\n", encoding="utf-8")

    probe_calls: list[int] = []
    orig_check = dc_pq._check_csv_headers

    def _spy_check(files, plan):
        probe_calls.append(len(files))
        return orig_check(files, plan)

    monkeypatch.setattr(dc_pq, "_check_csv_headers", _spy_check)
    monkeypatch.setattr(dc_pq, "DEFAULT_BATCH_MAX_FILES", 1)

    ds = dc.read_csv(
        csv_dir.as_uri(),
        source=False,
        uniform_schema=True,
        session=test_session,
        settings={"native_scan": "require"},
    ).save("fast_fail_csv3")
    assert sorted(ds.to_values("id")) == [0, 1, 2]
    # Header probing ran ONLY in execute_native_file_scan (1 page of 3 files),
    # NOT twice (0 probes wasted in _try_single_pass_native_copy).
    assert probe_calls == [3]

    # Byte limit: 2 files exceeding byte cap fail fast before _iter_batches yields;
    # 1 single file exceeding byte cap STILL runs single-pass COPY!
    pq_dir = tmp_path / "pq_bytes"
    pq_dir.mkdir()
    p1 = pq_dir / "a.parquet"
    pq.write_table(pa.table({"id": [1, 2]}), p1)
    monkeypatch.setattr(dc_pq, "DEFAULT_BATCH_MAX_FILES", 1000)
    monkeypatch.setattr(dc_pq, "DEFAULT_BATCH_MAX_DATA_BYTES", 1)

    counts = _spy_single_pass(monkeypatch)
    ds_one = dc.read_parquet(
        p1.as_uri(),
        source=False,
        session=test_session,
        settings={"native_scan": "require"},
    ).save("single_large_file_sp")
    assert counts == {"single_pass": 1, "insert": 0}
    assert ds_one.to_values("id") == [1, 2]

    pq.write_table(pa.table({"id": [3, 4]}), pq_dir / "b.parquet")
    resolved_local_calls = 0
    orig_resolve_local = dc_pq._resolve_local_path

    def _spy_resolve_local(f):
        nonlocal resolved_local_calls
        resolved_local_calls += 1
        return orig_resolve_local(f)

    monkeypatch.setattr(dc_pq, "_resolve_local_path", _spy_resolve_local)
    counts["single_pass"] = counts["insert"] = 0
    ds_two = dc.read_parquet(
        pq_dir.as_uri(),
        source=False,
        session=test_session,
        settings={"native_scan": "require"},
    ).save("two_large_files_fallback")
    assert counts["insert"] == 2
    # _resolve_local_path runs only in execute_native_file_scan (2 files), NOT in
    # _try_single_pass_native_copy (which failed fast via _SinglePassFallbackError).
    assert resolved_local_calls == 2
    assert sorted(ds_two.to_values("id")) == [1, 2, 3, 4]


def test_single_pass_warns_once_on_runtime_failure_not_upfront_decline(
    tmp_path, test_session, monkeypatch, caplog
):
    """Single-pass runtime scan failure logs one WARNING and falls back cleanly;
    upfront declines (e.g. ``nrows=10``) stay at INFO without warning."""
    import logging

    csv_file = tmp_path / "data.csv"
    csv_file.write_text("id,name\n1,alice\n2,bob\n3,carol\n")

    with caplog.at_level(logging.INFO, logger="datachain"):
        # Upfront decline (nrows=10) must NOT emit a warning.
        caplog.clear()
        ds_nrows = dc.read_csv(
            csv_file.as_uri(),
            nrows=10,
            source=False,
            session=test_session,
            settings={"native_scan": "auto"},
        ).save("sp_nrows_no_warn")
        assert sorted(ds_nrows.to_list("id", "name")) == [
            (1, "alice"),
            (2, "bob"),
            (3, "carol"),
        ]
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

        # Runtime single-pass scan failure emits one WARNING and falls back once.
        caplog.clear()
        wh = test_session.catalog.warehouse
        orig_stage = wh.stage_dataset_from_query

        def _fail_first_copy(query, cols, **kw):
            if "_copy_runner" in kw:
                return kw["_copy_runner"](
                    lambda: (_ for _ in ()).throw(RuntimeError("mid-scan boom")),
                    None,
                )
            return orig_stage(query, cols, **kw)

        monkeypatch.setattr(wh, "stage_dataset_from_query", _fail_first_copy)
        ds_fb = dc.read_csv(
            csv_file.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": "auto"},
        ).save("sp_runtime_warn_fb")
        assert sorted(ds_fb.to_list("id", "name")) == [
            (1, "alice"),
            (2, "bob"),
            (3, "carol"),
        ]
        warnings = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ]
        assert len(warnings) == 1
        assert warnings[0] == (
            "Fast csv scan failed (local native csv scan failed: RuntimeError);"
            " retrying with slower fallback reader."
        )


def test_single_pass_parquet_analytics_and_reads(
    tmp_path, test_session, monkeypatch, capsys
):
    """80/20 lazy analytics pushdown: count, scalar aggs, filter+limit show/to_pandas/
    to_arrow, group_by, and distinct run single-pass (insert == 0) on Parquet
    while CSV/JSONL keep arbitrary SQL disabled."""
    from datachain import func

    pq_dir = tmp_path / "pq_analytics"
    pq_dir.mkdir()
    pq.write_table(
        pa.table(
            {
                "k": pa.array(["a", "b", "a", "c", "b"], type=pa.string()),
                "v": pa.array([10, 20, 30, 40, 50], type=pa.int64()),
                "opt": pa.array([1, None, 3, None, 5], type=pa.int64()),
            }
        ),
        pq_dir / "part0.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "k": pa.array(["a", "c"], type=pa.string()),
                "v": pa.array([60, 70], type=pa.int64()),
                "opt": pa.array([None, 7], type=pa.int64()),
            }
        ),
        pq_dir / "part1.parquet",
    )

    def _pq(mode: str = "require"):
        return dc.read_parquet(
            pq_dir.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": mode},
        )

    counts = _spy_single_pass(monkeypatch)

    # 1. count() & scalar aggregations (sum, min, max, avg)
    assert _pq().count() == 7
    assert counts["insert"] == 0
    assert _pq().sum("v") == 280
    assert _pq().min("v") == 10
    assert _pq().max("v") == 70
    assert _pq().avg("v") == 40.0
    assert counts["insert"] == 0

    # Empty / all-NULL scalar returns None cleanly through run_with_single_pass.
    assert _pq().filter(dc.C("v") > 9999).min("v") is None
    assert counts["insert"] == 0

    # 2. filter().limit().to_arrow() / .to_pandas() / .show()
    arr = _pq().filter(dc.C("v") >= 30).order_by("v").limit(3).to_arrow()
    assert arr.column("v").to_pylist() == [30, 40, 50]
    assert counts["insert"] == 0

    pdf = _pq().filter(dc.C("v") >= 30).order_by("v").limit(3).to_pandas()
    assert pdf["v"].tolist() == [30, 40, 50]
    assert counts["insert"] == 0

    _pq().filter(dc.C("v") >= 30).order_by("v").limit(3).show()
    out = capsys.readouterr().out
    assert "30" in out and "None" in out
    assert counts["insert"] == 0

    # 3. group_by(...).to_pandas() and .save(...)
    gb_df = (
        _pq()
        .group_by(partition_by="k", cnt=func.count(), total=func.sum("v"))
        .order_by("k")
        .to_pandas()
    )
    gb_py = (
        _pq("off")
        .group_by(partition_by="k", cnt=func.count(), total=func.sum("v"))
        .order_by("k")
        .to_pandas()
    )
    assert gb_df.to_dict(orient="list") == gb_py.to_dict(orient="list")
    assert counts["insert"] == 0

    gb_ds = (
        _pq()
        .group_by(partition_by="k", cnt=func.count(), total=func.sum("v"))
        .order_by("k")
        .save("sp_pq_gb")
    )
    assert gb_ds.to_list("k", "cnt", "total") == [
        ("a", 3, 100),
        ("b", 2, 70),
        ("c", 2, 110),
    ]
    assert counts["insert"] == 0

    # 4. distinct("k").count() and distinct("k", "v").count()
    assert _pq().distinct("k").count() == 3
    assert _pq().distinct("k", "v").count() == 7
    assert counts["insert"] == 0

    # 5. CSV keeps single_pass_arbitrary_sql=False (no single-pass SQLCount/GroupBy).
    csv_file = tmp_path / "analytics.csv"
    csv_file.write_text("k,v\na,1\nb,2\na,3\n", encoding="utf-8")
    counts["single_pass"] = counts["insert"] = 0
    assert (
        dc.read_csv(
            csv_file.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": "require"},
        ).count()
        == 3
    )
    assert counts["insert"] == 1
