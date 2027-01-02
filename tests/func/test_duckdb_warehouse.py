import concurrent.futures
import contextlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import sqlalchemy as sa

import datachain as dc
from datachain import C, func
from datachain.catalog import Catalog
from datachain.data_storage.duckdb import DuckDBWarehouse
from datachain.data_storage.job import JobStatus
from datachain.data_storage.sqlite import SQLiteMetastore
from datachain.error import TableRenameError
from datachain.query.session import Session
from datachain.sql.types import Int64, String
from tests.utils import skip_if_not_sqlite


def _make_duckdb_session(tmp_path, *, in_memory: bool = False):
    metastore = SQLiteMetastore(db_file=str(tmp_path / "meta.db"))
    warehouse = DuckDBWarehouse(
        datasets_dir=None if in_memory else str(tmp_path / "datasets"),
        checkpoints_dir=None if in_memory else str(tmp_path / "checkpoints"),
        temp_dir=str(tmp_path / "tmp"),
        in_memory=in_memory,
    )
    catalog = Catalog(metastore=metastore, warehouse=warehouse)
    session = Session("DuckTest", catalog=catalog)
    return metastore, warehouse, catalog, session


def test_managed_parquet_persistence_across_connections_and_in_memory(tmp_path):
    t0 = datetime(2024, 6, 15, 12, 30, 45, 123456, tzinfo=UTC)
    _m1, w1, c1, s1 = _make_duckdb_session(tmp_path)
    try:
        dc.read_values(
            id=[1, 2, 3],
            name=["alpha", "beta", "gamma"],
            score=[1.5, float("nan"), None],
            tags=[["a", "b"], [], ["c"]],
            payload=[b"\x00\x01", b"", b"xyz"],
            meta=[{"k": 1}, {"k": 2}, {"k": 3}],
            ts=[t0, t0, t0],
            output={
                "id": int,
                "name": str,
                "score": float | None,
                "tags": list[str],
                "payload": bytes,
                "meta": dict,
                "ts": datetime,
            },
            session=s1,
        ).save("persisted_ds")

        # Session temp dataset via persist() also publishes to Parquet so
        # clone_params() / worker readers can access it, and is cleaned up on close.
        persisted_tmp = dc.read_values(x=[10, 20], session=s1).persist()
        w_cloned_fn, w_cloned_args, w_cloned_kwargs = w1.clone_params()
        w_reopened = w_cloned_fn(*w_cloned_args, **w_cloned_kwargs)
        try:
            assert w_reopened.has_table(
                w_reopened.dataset_table_name(persisted_tmp.dataset, "1.0.0")
            )
        finally:
            w_reopened.close_on_exit()

        ds = c1.get_dataset("persisted_ds", versions=["1.0.0"])
        ver = ds.get_version("1.0.0")
        assert not ver.is_external
        assert ver.storage is None

        pq_files = sorted(os.listdir(tmp_path / "datasets"))
        assert len(pq_files) >= 2
        assert all(f.endswith(".parquet") for f in pq_files)
        expected_pq = f"v_{ver.id}_{ver.uuid.replace('-', '').lower()}.parquet"
        assert expected_pq in pq_files
    finally:
        s1._close()
        c1.close()

    # After session close, temp persist() Parquets are removed while saved ds remains
    assert len(os.listdir(tmp_path / "datasets")) == 1

    # Reopen a completely new DuckDBWarehouse pointing to the same directories
    _m2, _w2, c2, s2 = _make_duckdb_session(tmp_path)
    try:
        rows = (
            dc.read_dataset("persisted_ds", session=s2)
            .order_by("id")
            .to_list("id", "name", "score", "tags", "payload", "meta", "ts")
        )
        assert len(rows) == 3
        assert rows[0] == (1, "alpha", 1.5, ["a", "b"], b"\x00\x01", {"k": 1}, t0)
        assert rows[1][0] == 2 and math.isnan(rows[1][2]) and rows[1][3] == []
        assert rows[2] == (3, "gamma", None, ["c"], b"xyz", {"k": 3}, t0)

        # Rename dataset -> metadata-only, physical Parquet file stays invariant
        c2.edit_dataset("persisted_ds", new_name="renamed_ds")
        pq_after_rename = sorted(os.listdir(tmp_path / "datasets"))
        assert pq_after_rename == [expected_pq]
        assert dc.read_dataset("renamed_ds", session=s2).order_by("id").to_values(
            "name"
        ) == ["alpha", "beta", "gamma"]

        # Remove dataset -> Parquet file unlinked
        c2.remove_dataset("renamed_ds", force=True)
        assert os.listdir(tmp_path / "datasets") == []
    finally:
        s2._close()
        c2.close()

    # Pure in_memory=True must create zero Parquet/checkpoint files on disk
    mem_dir = tmp_path / "in_mem"
    mem_dir.mkdir()
    _m3, _w3, c3, s3 = _make_duckdb_session(mem_dir, in_memory=True)
    try:
        dc.read_values(a=[1, 2, 3], session=s3).save("mem_ds")
        assert dc.read_dataset("mem_ds", session=s3).count() == 3
        assert not (mem_dir / "datasets").exists()
        assert not (mem_dir / "checkpoints").exists()
    finally:
        s3._close()
        c3.close()


def test_parquet_column_pruning_through_4_level_nested_select_star(tmp_path):
    _, w, c, s = _make_duckdb_session(tmp_path)
    try:
        dc.read_values(
            c0=list(range(200)),
            c1=[i * 2 for i in range(200)],
            c2=[i * 3 for i in range(200)],
            c3=[f"row_{i}" for i in range(200)],
            c4=[float(i) for i in range(200)],
            session=s,
        ).save("wide_ds")

        ds = c.get_dataset("wide_ds", versions=["1.0.0"])
        pq_path = w.db.parquet_path_for_table(w.dataset_table_name(ds, "1.0.0"))
        assert pq_path is not None
        plan_rows = list(
            w.db.execute_str(
                "EXPLAIN (FORMAT JSON) SELECT c0 FROM ("  # noqa: S608
                "  SELECT * FROM ("
                "    SELECT * FROM ("
                "      SELECT * FROM read_parquet("
                f"'{pq_path}', hive_partitioning=false)"
                "    ) l1"
                "  ) l2"
                ") l3 WHERE c0 < 10"
            )
        )
        nodes: list[dict] = []
        for _, raw_json in plan_rows:
            stack = list(json.loads(raw_json))
            while stack:
                node = stack.pop()
                nodes.append(node)
                stack.extend(node.get("children", ()))
        scan_nodes = [n for n in nodes if "READ_PARQUET" in str(n.get("name", ""))]
        assert scan_nodes
        projections = " ".join(
            str(n.get("extra_info", {}).get("Projections", "")) for n in scan_nodes
        )
        assert "c0" in projections
        assert "c3" not in projections
        assert "c4" not in projections
    finally:
        s._close()
        c.close()


def test_clone_cursor_does_not_close_root_and_checkpoint_reopen(tmp_path):
    _, w, c, s = _make_duckdb_session(tmp_path)
    try:
        tbl = w.create_dataset_rows_table("tmp_alive", [sa.Column("v", Int64())])
        w.insert_block(tbl, ["v", "sys__id"], [(42, 1)])

        # Closing a clone must NOT close the root connection
        with w.clone() as cloned:
            assert list(cloned.db.execute(sa.select(tbl.c.v))) == [(42,)]
        assert list(w.db.execute(sa.select(tbl.c.v))) == [(42,)]
        w.drop_table(tbl, if_exists=True)

        # Checkpoint persistence across close_on_exit + reopen (under an active job)
        rg = "run-group-reopen-test"
        prev_job = Session._CURRENT_JOB
        Session._CURRENT_JOB = SimpleNamespace(id="job-reopen-1", run_group_id=rg)
        try:
            alias = w.db.ensure_checkpoint_db()
            assert alias is not None
            udf_tbl = w.create_udf_table(
                [sa.Column("val", String())], name="udf_cp_out"
            )
            parts_tbl = w.create_parts_table("udf_cp_out_parts")
            writer_no = w.claim_writer_no(parts_tbl)
            assert writer_no == 0
            with w.writer(udf_tbl, ["val"], writer_no=writer_no, parts=parts_tbl) as wr:
                wr.extend([("committed_1",), ("committed_2",)])
                wr.commit(100)
                # Simulate uncommitted trailing rows written before crash
                wr.extend([("uncommitted_3",)])
                wr.flush()
        finally:
            Session._CURRENT_JOB = prev_job
    finally:
        s._close()
        c.close()

    # Reopen fresh warehouse and attach same run-group checkpoint DB
    _, w2, c2, s2 = _make_duckdb_session(tmp_path)
    try:
        prev_job = Session._CURRENT_JOB
        Session._CURRENT_JOB = SimpleNamespace(
            id="job-reopen-2", run_group_id="run-group-reopen-test"
        )
        try:
            assert w2.db.ensure_checkpoint_db() is not None
            assert w2.has_table("udf_cp_out")
            assert w2.has_table("udf_cp_out_parts")
            t_out = w2.get_table("udf_cp_out")
            t_parts = w2.get_table("udf_cp_out_parts")
            assert w2.table_rows_count(t_out) == 3
            w2.trim_to_ledger(t_out, t_parts)
            rows = sorted(r[0] for r in w2.execute(sa.select(t_out.c.val)))
            assert rows == ["committed_1", "committed_2"]
        finally:
            Session._CURRENT_JOB = prev_job
    finally:
        s2._close()
        c2.close()


def test_session_substring_dataset_name_persists(tmp_path):
    _, _, c1, s1 = _make_duckdb_session(tmp_path)
    try:
        dc.read_values(x=[1, 2, 3], session=s1).save("user_session_logs")
        dc.read_values(x=[4, 5], session=s1).save("session_stats")
        dc.read_values(y=[10], session=s1).persist()
        v1 = c1.get_dataset("user_session_logs", versions=["1.0.0"]).get_version(
            "1.0.0"
        )
        v2 = c1.get_dataset("session_stats", versions=["1.0.0"]).get_version("1.0.0")
        pq_files = os.listdir(tmp_path / "datasets")
        assert len(pq_files) >= 3
        assert f"v_{v1.id}_{v1.uuid.replace('-', '').lower()}.parquet" in pq_files
        assert f"v_{v2.id}_{v2.uuid.replace('-', '').lower()}.parquet" in pq_files
    finally:
        s1._close()
        c1.close()
    assert len(os.listdir(tmp_path / "datasets")) == 2

    _, _, c2, s2 = _make_duckdb_session(tmp_path)
    try:
        assert dc.read_dataset("user_session_logs", session=s2).order_by("x").to_values(
            "x"
        ) == [1, 2, 3]
        assert dc.read_dataset("session_stats", session=s2).order_by("x").to_values(
            "x"
        ) == [4, 5]
    finally:
        s2._close()
        c2.close()


def test_no_clobber_parquet_publication_and_case_persistence(tmp_path):
    _, w1, c1, s1 = _make_duckdb_session(tmp_path)
    try:
        dc.read_values(x=[1, 2, 3], session=s1).save("cats")
        dc.read_values(x=[999], session=s1).save("Cats")

        # No-clobber publication: existing destination file cannot be overwritten
        t_src = w1.create_dataset_rows_table(
            "ds_v_999999__deadbeef",
            [sa.Column("v", Int64())],
        )
        w1.insert_block(t_src, ["v", "sys__id"], [(1, 1)])
        dst_name = "ds_v_999999"
        dst_pq = w1.db.parquet_path_for_table(dst_name)
        assert dst_pq is not None
        os.makedirs(os.path.dirname(dst_pq), exist_ok=True)
        with open(dst_pq, "wb") as fh:
            fh.write(b"sentinel")
        with pytest.raises(TableRenameError):
            w1.db.rename_table(t_src.name, dst_name)
        with open(dst_pq, "rb") as fh:
            assert fh.read() == b"sentinel"
        os.unlink(dst_pq)
        w1.drop_table(t_src, if_exists=True)
    finally:
        s1._close()
        c1.close()

    # Reopen from disk and verify both 'cats' and 'Cats' persisted intact
    _, _, c2, s2 = _make_duckdb_session(tmp_path)
    try:
        assert dc.read_dataset("cats", session=s2).order_by("x").to_values("x") == [
            1,
            2,
            3,
        ]
        assert dc.read_dataset("Cats", session=s2).order_by("x").to_values("x") == [999]
    finally:
        s2._close()
        c2.close()


def test_concurrent_insert_dataframe(tmp_path):
    _, w, c, s = _make_duckdb_session(tmp_path)
    try:
        tbl = w.create_dataset_rows_table(
            "tmp_conc_df",
            [sa.Column("v", Int64())],
        )

        def insert_batch(worker_idx: int):
            tbl_arrow = pa.table({"v": [worker_idx * 1000 + i for i in range(250)]})
            with w.clone() as wh:
                return wh.db.insert_dataframe(tbl.name, tbl_arrow)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            counts = list(pool.map(insert_batch, range(4)))
        assert counts == [250, 250, 250, 250]

        rows = list(w.db.execute(sa.select(tbl.c.sys__id, tbl.c.v)))
        assert len(rows) == 1000
        assert len({r[0] for r in rows}) == 1000
    finally:
        s._close()
        c.close()


def test_checkpoint_gc_and_lock_fallback(tmp_path):
    # 1. Checkpoint GC detaches & deletes expired run-group `.duckdb` files
    m1, w1, c1, s1 = _make_duckdb_session(tmp_path)
    rg = "rg-gc-test"
    try:
        job_id = m1.create_job(name="gc-job", query="q", run_group_id=rg)
        prev_job = Session._CURRENT_JOB
        Session._CURRENT_JOB = SimpleNamespace(id=job_id, run_group_id=rg)
        try:
            assert w1.db.ensure_checkpoint_db() is not None
            cp = m1.get_or_create_checkpoint(job_id, "h1")
            w1.create_udf_table([sa.Column("v", Int64())], name=cp.table_name)
        finally:
            Session._CURRENT_JOB = prev_job
        m1.set_job_status(job_id, JobStatus.COMPLETE)
        # Without an active job, ensure_checkpoint_db() returns None (no stale alias)
        assert w1.db.ensure_checkpoint_db() is None
    finally:
        s1._close()
        c1.close()

    cp_files_before = [
        f for f in os.listdir(tmp_path / "checkpoints") if f.endswith(".duckdb")
    ]
    assert len(cp_files_before) == 1

    # Fresh GC warehouse (no active job) cleans up expired checkpoints + .duckdb file
    _, _, c2, s2 = _make_duckdb_session(tmp_path)
    try:
        removed = c2.cleanup_checkpoints(ttl_seconds=0)
        assert removed == 1
        assert [
            f for f in os.listdir(tmp_path / "checkpoints") if f.endswith(".duckdb")
        ] == []
    finally:
        s2._close()
        c2.close()

    # 2. Lock contention falls back to None and retries once released;
    #    non-lock I/O errors propagate
    w_a = DuckDBWarehouse(
        datasets_dir=str(tmp_path / "d_lock"),
        checkpoints_dir=str(tmp_path / "cp_lock"),
        temp_dir=str(tmp_path / "t_lock"),
    )
    w_b = DuckDBWarehouse(
        datasets_dir=str(tmp_path / "d_lock"),
        checkpoints_dir=str(tmp_path / "cp_lock"),
        temp_dir=str(tmp_path / "t_lock"),
    )
    try:
        assert w_a.db.ensure_checkpoint_db("rg-retry") is not None
        assert w_b.db.ensure_checkpoint_db("rg-retry") is None
        w_a.close_on_exit()
        assert w_b.db.ensure_checkpoint_db("rg-retry") is not None
    finally:
        w_a.close_on_exit()
        w_b.close_on_exit()

    # Non-lock error (e.g. file exists at checkpoints_dir path) must propagate
    bad_cp = tmp_path / "not_a_dir"
    bad_cp.write_text("file")
    w_bad = DuckDBWarehouse(
        datasets_dir=str(tmp_path / "d_bad"),
        checkpoints_dir=str(bad_cp),
        temp_dir=str(tmp_path / "t_bad"),
    )
    try:
        with pytest.raises(OSError):
            w_bad.db.ensure_checkpoint_db("rg-bad")
    finally:
        w_bad.close_on_exit()


def test_strict_in_memory_and_true_lazy_init(tmp_path):
    # 1. Strict in_memory=True ignores temp_dir and sets temp_directory=''
    unused_tmp = tmp_path / "should_not_exist"
    w_mem = DuckDBWarehouse(temp_dir=str(unused_tmp), in_memory=True)
    try:
        assert w_mem.db._root.temp_dir is None
        rows = list(w_mem.db.execute_str("SELECT current_setting('temp_directory')"))
        assert rows == [("",)]
        assert not unused_tmp.exists()
    finally:
        w_mem.close_on_exit()

    # 2. True lazy init: constructing DuckDBWarehouse / Catalog / SQLite serializer
    #    in a fresh subprocess never imports `duckdb` or creates spill dir
    env = {
        **os.environ,
        "DATACHAIN_ROOT_DIR": str(tmp_path / "lazy_root"),
        "DATACHAIN_NO_ANALYTICS": "1",
    }
    code = (
        "import os, sys\n"
        "from datachain.data_storage.sqlite import SQLiteMetastore\n"
        "from datachain.data_storage.serializer import deserialize\n"
        # SQLiteMetastore serialize/deserialize must NOT import duckdb
        "sm = SQLiteMetastore(db_file=':memory:')\n"
        "raw = sm.serialize()\n"
        "sm2 = deserialize(raw)\n"
        "sm.close_on_exit(); sm2.close_on_exit()\n"
        "assert 'duckdb' not in sys.modules\n"
        "assert 'datachain.data_storage.duckdb' not in sys.modules\n"
        "assert 'datachain.data_storage.warehouse.duckdb' not in sys.modules\n"
        # Constructing, cloning, serializing, and closing DuckDBWarehouse must NOT
        # import the native `duckdb` package or create temp_dir!
        "from datachain.data_storage.duckdb import DuckDBWarehouse\n"
        f"tmp_dir = {str(tmp_path / 'lazy_spill')!r}\n"
        "dw = DuckDBWarehouse(temp_dir=tmp_dir)\n"
        "_ = dw.dialect\n"
        "dw_clone = dw.clone()\n"
        "dw_raw = dw.serialize()\n"
        "dw_deser = deserialize(dw_raw)\n"
        "dw_deser.close_on_exit(); dw_clone.close(); dw.close_on_exit()\n"
        "assert 'duckdb' not in sys.modules, 'duckdb imported eagerly!'\n"
        "assert not os.path.exists(tmp_dir), 'spill dir created eagerly!'\n"
        # Metadata-only CLI `datachain ds ls` with DuckDB must NOT import duckdb
        "from datachain.cli import main as cli_main\n"
        "assert cli_main(['ds', 'ls']) == 0\n"
        "assert 'duckdb' not in sys.modules, 'duckdb imported by CLI ds ls!'\n"
    )
    env["DATACHAIN_WAREHOUSE"] = "datachain.data_storage.DuckDBWarehouse"
    subprocess.run([sys.executable, "-c", code], env=env, check=True)  # noqa: S603


def test_r2_bool_arg_link_fallback_and_nan_df(tmp_path, monkeypatch):
    from datachain.data_storage.duckdb import _publish_no_clobber
    from datachain.sql.types import Float64

    # 1. String boolean parsing for in_memory ("false"/"0"/"" -> False)
    for raw_false in ("false", "False", "0", "", "no", "off"):
        w_f = DuckDBWarehouse(
            datasets_dir=str(tmp_path / "bool_ds"),
            checkpoints_dir=str(tmp_path / "bool_cp"),
            temp_dir=str(tmp_path / "bool_tmp"),
            in_memory=raw_false,
        )
        try:
            assert w_f.db._root.in_memory is False
            assert w_f.db._root.datasets_dir is not None
        finally:
            w_f.close_on_exit()
    for raw_true in ("true", "1", "yes"):
        w_t = DuckDBWarehouse(in_memory=raw_true)
        try:
            assert w_t.db._root.in_memory is True
            assert w_t.db._root.datasets_dir is None
        finally:
            w_t.close_on_exit()

    # 2. _publish_no_clobber publishes atomically without overwriting dst
    src1 = tmp_path / "src1.parquet"
    dst1 = tmp_path / "dst1.parquet"
    src1.write_bytes(b"ok")
    _publish_no_clobber(str(src1), str(dst1))
    assert dst1.read_bytes() == b"ok" and not src1.exists()
    src2 = tmp_path / "src2.parquet"
    src2.write_bytes(b"clobber")
    with pytest.raises(TableRenameError):
        _publish_no_clobber(str(src2), str(dst1))
    assert dst1.read_bytes() == b"ok"

    # 3. insert_dataframe preserves float NaN separately from SQL NULL
    nan_dir = tmp_path / "nan_df"
    nan_dir.mkdir()
    _, w_df, c_df, s_df = _make_duckdb_session(nan_dir)
    try:
        tbl = w_df.create_dataset_rows_table(
            "tmp_nan_df",
            [sa.Column("f_np", Float64()), sa.Column("f_obj", Float64())],
        )
        arrow_tbl = pa.table(
            {
                "f_np": pa.array([1.5, float("nan"), 2.5], from_pandas=False),
                "f_obj": pa.array([1.0, float("nan"), None], from_pandas=False),
            }
        )
        assert w_df.db.insert_dataframe(tbl.name, arrow_tbl) == 3
        rows = list(
            w_df.db.execute_str(
                f"SELECT f_np, isnan(f_np), f_np IS NULL, "  # noqa: S608
                f"f_obj, isnan(f_obj), f_obj IS NULL FROM {tbl.name} ORDER BY sys__id"
            )
        )
        assert rows[0] == (1.5, False, False, 1.0, False, False)
        assert math.isnan(rows[1][0]) and rows[1][1] is True and rows[1][2] is False
        assert math.isnan(rows[1][3]) and rows[1][4] is True and rows[1][5] is False
        assert rows[2] == (2.5, False, False, None, None, True)
        w_df.drop_table(tbl, if_exists=True)
    finally:
        s_df._close()
        c_df.close()


def test_r2_managed_glob_path_and_standalone_checkpoint_gc(tmp_path):
    # 1. Managed Parquet inside a directory with glob metacharacters (`dir[1]`)
    glob_root = tmp_path / "dir[1]"
    glob_root.mkdir()
    (tmp_path / "dir1" / "datasets").mkdir(parents=True)
    _, _, c_g1, s_g1 = _make_duckdb_session(glob_root)
    try:
        dc.read_values(v=[10, 20], session=s_g1).save("glob_managed")
    finally:
        s_g1._close()
        c_g1.close()
    _, _, c_g2, s_g2 = _make_duckdb_session(glob_root)
    try:
        assert dc.read_dataset("glob_managed", session=s_g2).order_by("v").to_values(
            "v"
        ) == [10, 20]
    finally:
        s_g2._close()
        c_g2.close()

    # 2. Standalone job (NULL run_group_id in metastore) checkpoint GC removes .duckdb
    gc_dir = tmp_path / "standalone_gc"
    gc_dir.mkdir()
    m_st, w_st, c_st, s_st = _make_duckdb_session(gc_dir)
    prev_job = Session._CURRENT_JOB
    try:
        job_id = m_st.create_job(name="standalone", query="q", run_group_id=None)
        # Force NULL run_group_id to exercise legacy standalone job GC path
        m_st.db.execute_str(
            "UPDATE jobs SET run_group_id = NULL WHERE id = ?", [job_id]
        )
        Session._CURRENT_JOB = SimpleNamespace(id=job_id, run_group_id=None)
        assert w_st.db.ensure_checkpoint_db() is not None
        cp = m_st.get_or_create_checkpoint(job_id, "h_st")
        w_st.create_udf_table([sa.Column("v", Int64())], name=cp.table_name)
        m_st.set_job_status(job_id, JobStatus.COMPLETE)
    finally:
        Session._CURRENT_JOB = None
        s_st._close()
        c_st.close()
    assert (
        len([f for f in os.listdir(gc_dir / "checkpoints") if f.endswith(".duckdb")])
        == 1
    )
    _, _, c_st2, s_st2 = _make_duckdb_session(gc_dir)
    try:
        assert c_st2.cleanup_checkpoints(ttl_seconds=0) == 1
        assert [
            f for f in os.listdir(gc_dir / "checkpoints") if f.endswith(".duckdb")
        ] == []
    finally:
        Session._CURRENT_JOB = prev_job
        s_st2._close()
        c_st2.close()


@pytest.mark.parametrize("parts_first", [False, True])
def test_checkpoint_storage_pinned_for_execution_attempt_after_lock(
    tmp_path, parts_first
):
    import duckdb

    from datachain.data_storage.duckdb import _checkpoint_db_path
    from datachain.data_storage.schema import parts_table_name

    run_dir = tmp_path / f"cp_pin_{int(parts_first)}"
    run_dir.mkdir()
    m, w, c, s = _make_duckdb_session(run_dir)
    prev_job = Session._CURRENT_JOB
    rg = "rg-pinned-attempt"
    job_id = m.create_job(name="pinned-job", query="q", run_group_id=rg)
    cp_dir = str(run_dir / "checkpoints")
    os.makedirs(cp_dir, exist_ok=True)
    cp_path = _checkpoint_db_path(cp_dir, rg)
    partial_name = f"udf_{job_id.replace('-', '')}_hash1_partial"
    parts_name = parts_table_name(partial_name)

    lock_conn = duckdb.connect(cp_path)
    try:
        Session._CURRENT_JOB = SimpleNamespace(id=job_id, run_group_id=rg)
        if parts_first:
            parts_tbl = w.create_parts_table(parts_name)
            # Release lock before creating companion partial output table.
            lock_conn.close()
            lock_conn = None
            partial_tbl = w.create_udf_table(
                [sa.Column("v", Int64())], name=partial_name
            )
        else:
            partial_tbl = w.create_udf_table(
                [sa.Column("v", Int64())], name=partial_name
            )
            # Release lock before creating companion _parts ledger table.
            lock_conn.close()
            lock_conn = None
            parts_tbl = w.create_parts_table(parts_name)

        # Both tables MUST be pinned in memory (never split across memory and cp).
        assert w.db._find_table_db(partial_name) == "memory"
        assert w.db._find_table_db(parts_name) == "memory"

        # Single-transaction write to both partial + _parts must succeed!
        w.insert_block(
            partial_tbl,
            ["sys__id", "sys__rand", "v"],
            [(1, 100, 42)],
            parts=parts_tbl,
            ledger=[(1, 0, 1, 1)],
        )
        assert w.table_rows_count(partial_tbl) == 1
        assert w.table_rows_count(parts_tbl) == 1
    finally:
        if lock_conn is not None:
            lock_conn.close()
        Session._CURRENT_JOB = prev_job
        s._close()
        c.close()


def test_move_dataset_preserves_version_id_table_name(tmp_path):
    _, w, c, s = _make_duckdb_session(tmp_path)
    try:
        dc.read_values(v=[1, 2], session=s).save("Alpha")
        dc.read_values(v=[3, 4], session=s).save("beta")
        beta_tbl = w.dataset_table_name(
            c.get_dataset("beta", versions=["1.0.0"]), "1.0.0"
        )

        dc.move_dataset("beta", "alpha", session=s)

        # Physical version-ID Parquet identity is invariant across rename
        assert (
            w.dataset_table_name(c.get_dataset("alpha", versions=["1.0.0"]), "1.0.0")
            == beta_tbl
        )
    finally:
        s._close()
        c.close()


def test_studio_pull_preserves_arrow_int64_and_nan(tmp_path):
    import io

    from datachain.catalog.catalog import DatasetRowsFetcher
    from datachain.sql.types import DateTime, Float64

    _, w, c, s = _make_duckdb_session(tmp_path)
    try:
        big1 = (1 << 53) + 1
        big2 = (1 << 62) + 7
        ts = 1700000000.25
        pq_tbl = pa.table(
            {
                "sys__id": pa.array([10, 20, 30], type=pa.int64()),
                "big": pa.array([big1, None, big2], type=pa.int64()),
                "score": pa.array([1.5, float("nan"), None], type=pa.float64()),
                "ts": pa.array([ts, None, ts + 1.0], type=pa.float64()),
            }
        )
        buf = io.BytesIO()
        pq.write_table(pq_tbl, buf)
        raw_bytes = buf.getvalue()

        tbl = w.create_dataset_rows_table(
            "tmp_studio_arrow",
            [
                sa.Column("big", Int64(), nullable=True),
                sa.Column("score", Float64(), nullable=True),
                sa.Column("ts", DateTime(), nullable=True),
            ],
        )

        class _DummyFetcher(DatasetRowsFetcher):
            def __init__(self):
                self.warehouse = w
                self.temp_table_name = tbl.name
                self.schema = {"big": Int64, "score": Float64, "ts": DateTime}
                self.last_status_check = time.time()
                self.progress_bar = None
                self._count = 0

            def should_check_for_status(self):
                return False

            def get_parquet_content(self, url):
                return raw_bytes

            def increase_counter(self, n):
                self._count += n

            def update_progress_bar(self, _bar):
                pass

        fetcher = _DummyFetcher()
        fetcher.do_task(["https://example.invalid/chunk.parquet"])
        assert fetcher._count == 3

        rows = list(
            w.db.execute_str(
                f"SELECT big, score, isnan(score), score IS NULL, ts "  # noqa: S608
                f"FROM {tbl.name} ORDER BY sys__id"
            )
        )
        assert rows[0][0] == big1 and rows[0][1] == 1.5 and rows[0][3] is False
        assert rows[0][4] is not None
        assert rows[1][0] is None and math.isnan(rows[1][1]) and rows[1][2] is True
        assert rows[1][3] is False and rows[1][4] is None
        assert rows[2][0] == big2 and rows[2][1] is None and rows[2][3] is True
        w.drop_table(tbl, if_exists=True)
    finally:
        s._close()
        c.close()


def test_duckdb_euclidean_distance_overflow_and_mismatched_lengths(tmp_path):
    _, _, c, s = _make_duckdb_session(tmp_path)
    try:
        rows = (
            dc.read_values(
                id=[1, 2, 3],
                a=[[0.0, 0.0], [1e308, 0.0], [1.0]],
                b=[[3.0, 4.0], [-1e308, 0.0], [1.0, 2.0]],
                session=s,
            )
            .mutate(d=func.array.euclidean_distance("a", "b"))
            .order_by("id")
            .to_list("id", "d")
        )
        by_id = dict(rows)
        assert by_id[1] == pytest.approx(5.0)
        assert math.isnan(by_id[2])
        assert math.isnan(by_id[3])
    finally:
        s._close()
        c.close()


def test_duckdb_array_slice_two_arg_null_offset(tmp_path):
    _, _, c, s = _make_duckdb_session(tmp_path)
    try:
        chain = dc.read_values(
            id=[1, 2],
            a=[[10, 20, 30], [40, 50]],
            off=[1, None],
            output={"id": int, "a": list[int], "off": int | None},  # type: ignore[dict-item]
            session=s,
        )
        rows = (
            chain.mutate(
                s2=func.array.slice(C("a"), C("off")),
                s3=func.array.slice(C("a"), C("off"), 2),
            )
            .order_by("id")
            .to_list("id", "s2", "s3")
        )
        assert rows == [(1, [20, 30], [20, 30]), (2, None, None)]
    finally:
        s._close()
        c.close()


def test_duckdb_not_between_ieee_nan_and_null_3vl(tmp_path):
    _, _, c, s = _make_duckdb_session(tmp_path)
    try:
        chain = dc.read_values(
            id=[1, 2, 3, 4],
            score=[float("nan"), 0.2, 0.9, None],
            output={"id": int, "score": float | None},  # type: ignore[dict-item]
            session=s,
        )
        assert chain.filter(~C("score").between(0.0, 1.0)).to_values("id") == [1]

        c2 = dc.read_values(
            id=[1, 2],
            x=[float("nan"), float("nan")],
            y=[None, 1.0],
            output={"id": int, "x": float | None, "y": float | None},  # type: ignore[dict-item]
            session=s,
        )
        assert c2.filter(~C("x").between(C("y"), C("y"))).to_values("id") == [2]
    finally:
        s._close()
        c.close()


def test_insert_block_arrow_roundtrip_all_types_and_fallback(tmp_path, mocker):
    from datachain.sql.types import (
        JSON,
        Array,
        Binary,
        Boolean,
        DateTime,
        Float32,
        Float64,
        Int32,
        SQLType,
        UInt32,
        UInt64,
    )

    _, w, c, s = _make_duckdb_session(tmp_path)
    try:
        cols = [
            sa.Column("s", SQLType.as_nullable(String)),
            sa.Column("b", SQLType.as_nullable(Boolean)),
            sa.Column("i32", SQLType.as_nullable(Int32)),
            sa.Column("u32", SQLType.as_nullable(UInt32)),
            sa.Column("i64", SQLType.as_nullable(Int64)),
            sa.Column("u64", SQLType.as_nullable(UInt64)),
            sa.Column("f32", SQLType.as_nullable(Float32)),
            sa.Column("f64", SQLType.as_nullable(Float64)),
            sa.Column("dt", SQLType.as_nullable(DateTime)),
            sa.Column("bin", SQLType.as_nullable(Binary)),
            sa.Column("js", SQLType.as_nullable(JSON)),
            sa.Column("arr_s", SQLType.as_nullable(Array(String()))),
            sa.Column("arr_f", SQLType.as_nullable(Array(Float64()))),
            sa.Column("arr_j", SQLType.as_nullable(Array(JSON()))),
            sa.Column("arr_u", SQLType.as_nullable(Array(UInt64()))),
        ]
        tbl = w.create_dataset_rows_table("tmp_all_types_bulk", cols)
        parts = w.create_parts_table("tmp_all_types_bulk_parts")
        col_names = [col.name for col in cols] + ["sys__id"]
        codec = w.row_codec([*cols, sa.Column("sys__id", Int64())])

        t0 = datetime(2024, 6, 15, 12, 30, 45, 123456, tzinfo=UTC)
        t_naive = datetime(2024, 1, 2, 3, 4, 5)
        u64_big = (1 << 64) - 1

        raw_rows = []
        for i in range(1, 25):  # > 16 rows -> triggers Arrow bulk path
            if i == 1:
                raw_rows.append(
                    (
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        i,
                    )
                )
            elif i == 2:
                raw_rows.append(
                    (
                        "nan_row",
                        False,
                        -42,
                        0,
                        -(1 << 60),
                        u64_big,
                        float("nan"),
                        float("nan"),
                        t_naive,
                        b"\x00\xff",
                        {"k": [1, 2]},
                        ["a", None, "b"],
                        [1, 2.5, float("nan"), None],
                        [{"x": 1}, None],
                        [0, u64_big],
                        i,
                    )
                )
            else:
                raw_rows.append(
                    (
                        f"s_{i}",
                        bool(i % 2),
                        i,
                        i * 2,
                        i * 1000,
                        i * 10,
                        float(i) * 0.5,
                        i if i % 3 == 0 else float(i) + 0.25,
                        t0,
                        f"b_{i}".encode(),
                        {"i": i},
                        [f"t_{i}"],
                        [float(i)],
                        [{"n": i}],
                        [i],
                        i,
                    )
                )

        encoded_rows = [codec.encode(r) for r in raw_rows]
        ledger = [(i, 0, i, i) for i in range(1, 25)]

        from datachain.data_storage.warehouse import duckdb as ddb_mod

        mocker.patch.object(ddb_mod, "_APPENDER_MAX_ROWS", 16)
        mocker.patch.object(ddb_mod, "_APPENDER_COLD_MAX_ROWS", 16)
        reg_spy = mocker.spy(w.db, "_insert_registered")
        w.insert_block(tbl, col_names, encoded_rows, parts=parts, ledger=ledger)
        assert reg_spy.call_count == 2  # both bulk rows and bulk ledger used Arrow

        fetched = list(
            w.dataset_rows_select(
                sa.select(*(tbl.c[n] for n in col_names)).order_by(tbl.c.sys__id)
            )
        )
        assert len(fetched) == 24
        assert fetched[0] == (None,) * 15 + (1,)
        r2 = fetched[1]
        assert r2[0] == "nan_row"
        assert r2[1] is False
        assert r2[2] == -42
        assert r2[3] == 0
        assert r2[4] == -(1 << 60)
        assert r2[5] == u64_big
        assert math.isnan(r2[6]) and math.isnan(r2[7])
        assert r2[8] == t_naive.replace(tzinfo=UTC)
        assert r2[9] == b"\x00\xff"
        assert r2[10] == {"k": [1, 2]}
        assert r2[11] == ["a", None, "b"]
        assert r2[12][0] == 1.0 and r2[12][1] == 2.5
        assert math.isnan(r2[12][2]) and r2[12][3] is None
        assert r2[13] == [{"x": 1}, None]
        assert r2[14] == [0, u64_big]
        assert r2[15] == 2
        assert w.table_rows_count(parts) == 24

        # Direct insert_block with bytearray + naive datetime (> 16 rows) uses Arrow
        direct_rows = [
            (
                f"ba_{i}",
                True,
                i,
                i,
                i,
                i,
                1.0,
                1.0,
                t_naive,
                bytearray(b"\x01\x02"),
                '{"ok": true}',
                [],
                [],
                [],
                [],
                50 + i,
            )
            for i in range(20)
        ]
        reg_spy.reset_mock()
        w.insert_block(tbl, col_names, direct_rows)
        assert reg_spy.call_count == 1
        assert w.table_rows_count(tbl) == 44

        # Exotic fallback path: raw dicts in JSON column (bypassing RowCodec) > 16 rows
        fallback_rows = [
            (
                f"fb_{i}",
                True,
                i,
                i,
                i,
                i,
                1.0,
                1.0,
                t0,
                b"x",
                {"raw_dict": i},
                [],
                [],
                [],
                [],
                100 + i,
            )
            for i in range(20)
        ]
        execmany_spy = mocker.spy(w.db, "executemany")
        w.insert_block(tbl, col_names, fallback_rows)
        assert execmany_spy.call_count == 1
        assert w.table_rows_count(tbl) == 64
        w.drop_table(tbl, if_exists=True)
        w.drop_table(parts, if_exists=True)
    finally:
        s._close()
        c.close()


def test_bulk_listing_insert_500k_performance(tmp_path):
    _, w, c, s = _make_duckdb_session(tmp_path)
    try:
        columns = w.dataset_row_cls.listing_columns()
        names = [col.name for col in columns]
        tbl = w.create_dataset_rows_table("tmp_perf_listing_500k", columns=columns)

        n_rows = 500_000
        ts0 = datetime(2024, 6, 15, 0, 0, 0, tzinfo=UTC)
        # Stored-form listing tuples matching listing_columns() order
        defaults_by_name = {
            "file__source": "s3://bench-bucket",
            "file__size": 4096,
            "file__version": "",
            "file__etag": "deadbeef",
            "file__is_latest": True,
            "file__last_modified": ts0,
            "file__location": None,
            "file__dir_type": 0,
            "file__md5": "",
        }
        path_idx = names.index("file__path")
        size_idx = names.index("file__size")
        base_row = [defaults_by_name.get(name) for name in names]

        rows: list[tuple] = []
        for i in range(n_rows):
            row = base_row.copy()
            row[path_idx] = f"prefix/shard_{i // 1000:04d}/obj_{i:07d}.bin"
            row[size_idx] = i
            rows.append(tuple(row))

        t0 = time.perf_counter()
        w.insert_stored_rows(tbl, names, rows, batch_size=50_000)
        elapsed = time.perf_counter() - t0
        throughput = n_rows / elapsed
        print(
            f"\n[perf] DuckDB 500K listing insert: "
            f"{elapsed:.3f}s ({throughput:,.0f} rows/sec)"
        )

        assert w.table_rows_count(tbl) == n_rows
        assert elapsed < 15.0, (
            f"500K insert too slow: {elapsed:.3f}s ({throughput:,.0f} rows/sec)"
        )

        # Verify exact values at boundaries and midpoint
        sample = list(
            w.dataset_rows_select(
                sa.select(
                    tbl.c.sys__id,
                    tbl.c.file__source,
                    tbl.c.file__path,
                    tbl.c.file__size,
                    tbl.c.file__is_latest,
                    tbl.c.file__last_modified,
                )
                .where(tbl.c.sys__id.in_([1, 250_000, n_rows]))
                .order_by(tbl.c.sys__id)
            )
        )
        assert sample == [
            (1, "s3://bench-bucket", "prefix/shard_0000/obj_0000000.bin", 0, True, ts0),
            (
                250_000,
                "s3://bench-bucket",
                "prefix/shard_0249/obj_0249999.bin",
                249_999,
                True,
                ts0,
            ),
            (
                500_000,
                "s3://bench-bucket",
                "prefix/shard_0499/obj_0499999.bin",
                499_999,
                True,
                ts0,
            ),
        ]
        w.drop_table(tbl, if_exists=True)
    finally:
        s._close()
        c.close()


def test_insert_block_arrow_float32_overflow_raises_conversion_error(tmp_path, mocker):
    import duckdb

    from datachain.sql.types import Array, Float32

    _, w, c, s = _make_duckdb_session(tmp_path)
    try:
        tbl = w.create_dataset_rows_table(
            "tmp_f32_ovf",
            [sa.Column("f32", Float32()), sa.Column("arr_f32", Array(Float32()))],
        )
        execmany_spy = mocker.spy(w.db, "executemany")

        # Scalar Float32 overflow on bulk (> 16 rows) must raise ConversionException
        scalar_rows = [(1e40 if i == 10 else float(i), [1.0], i) for i in range(1, 22)]
        with pytest.raises(duckdb.ConversionException):
            w.insert_block(tbl, ["f32", "arr_f32", "sys__id"], scalar_rows)
        assert execmany_spy.call_count == 0
        assert w.table_rows_count(tbl) == 0

        # Array(Float32) overflow on bulk (> 16 rows) must raise ConversionException
        arr_rows = [(1.0, [1e40] if i == 10 else [float(i)], i) for i in range(1, 22)]
        with pytest.raises(duckdb.ConversionException):
            w.insert_block(tbl, ["f32", "arr_f32", "sys__id"], arr_rows)
        assert execmany_spy.call_count == 0
        assert w.table_rows_count(tbl) == 0

        w.drop_table(tbl, if_exists=True)
    finally:
        s._close()
        c.close()


def test_insert_block_arrow_preserves_constraint_exception(tmp_path):
    import duckdb

    _, w, c, s = _make_duckdb_session(tmp_path)
    try:
        w.db._ensure_open()
        w.db.conn.execute("CREATE TABLE tmp_pk_bulk (id BIGINT PRIMARY KEY, v VARCHAR)")
        tbl = w.get_table("tmp_pk_bulk")

        # Duplicate primary key in > 16 row Arrow bulk insert must surface
        # ConstraintException, never TransactionException from unregister()
        rows = [(i, f"v{i}") for i in range(1, 20)]
        rows.append((1, "dup"))
        with pytest.raises(duckdb.ConstraintException):
            w.insert_block(tbl, ["id", "v"], rows)

        # Transaction rolled back cleanly and connection remains usable
        assert w.table_rows_count(tbl) == 0
        w.insert_block(tbl, ["id", "v"], [(i, f"ok{i}") for i in range(1, 20)])
        assert w.table_rows_count(tbl) == 19
        w.drop_table(tbl, if_exists=True)
    finally:
        s._close()
        c.close()


def test_memory_limit_env_override_and_temp_directory(tmp_path, monkeypatch):
    from datachain.data_storage import duckdb as ddb
    from datachain.error import DataChainError

    v2 = tmp_path / "memory.max"
    v1 = tmp_path / "memory.limit_in_bytes"
    monkeypatch.setattr(ddb, "_CGROUP_V2_MEMORY_MAX", str(v2))
    monkeypatch.setattr(ddb, "_CGROUP_V1_MEMORY_LIMIT", str(v1))
    monkeypatch.setattr(ddb, "_PROC_SELF_CGROUP", str(tmp_path / "no_proc_cg"))
    monkeypatch.setattr(ddb, "_PROC_SELF_MOUNTINFO", str(tmp_path / "no_mountinfo"))
    monkeypatch.setattr(ddb, "_detect_host_memory_bytes", lambda: 16 * 1024**3)
    monkeypatch.delenv(ddb._DUCKDB_MEMORY_LIMIT_ENV, raising=False)

    # Default limit without cgroup is 50% of system RAM (16 GiB -> 8 GiB)
    assert ddb._resolve_duckdb_memory_limit() == f"{8 * 1024**3}B"
    assert ddb._resolve_duckdb_memory_limit(in_memory=True) is None

    # Hierarchical cgroup v2 ancestor walk picks minimum across leaf & parent
    if sys.platform != "win32":
        cg_root = tmp_path / "cg2"
        cg_leaf = cg_root / "kubepods" / "pod1"
        cg_leaf.mkdir(parents=True)
        (cg_root / "kubepods" / "memory.max").write_text(
            "4294967296\n", encoding="utf-8"
        )
        (cg_leaf / "memory.max").write_text("8589934592\n", encoding="utf-8")
        proc_cg = tmp_path / "proc_cgroup"
        proc_mi = tmp_path / "proc_mountinfo"
        proc_cg.write_text("0::/kubepods/pod1\n", encoding="utf-8")
        proc_mi.write_text(
            f"29 22 0:26 / {cg_root} rw,nosuid - cgroup2 cgroup2 rw\n", encoding="utf-8"
        )
        with monkeypatch.context() as mp:
            mp.setattr(ddb, "_PROC_SELF_CGROUP", str(proc_cg))
            mp.setattr(ddb, "_PROC_SELF_MOUNTINFO", str(proc_mi))
            # min(8 GiB leaf, 4 GiB parent, 16 GiB host) = 4 GiB -> 50% = 2 GiB
            assert ddb._resolve_duckdb_memory_limit() == f"{4294967296 // 2}B"

    # cgroup v1 fallback when v2 is absent (4 GiB -> 2 GiB)
    v1.write_text("4294967296\n", encoding="utf-8")
    assert ddb._resolve_duckdb_memory_limit() == f"{4294967296 // 2}B"
    v1.unlink()

    # Floor (128 MiB) when 50% is below 128 MiB, capped at effective RAM
    v2.write_text(f"{160 * 1024 * 1024}\n", encoding="utf-8")
    assert ddb._resolve_duckdb_memory_limit() == f"{128 * 1024 * 1024}B"
    v2.write_text(f"{64 * 1024 * 1024}\n", encoding="utf-8")
    assert ddb._resolve_duckdb_memory_limit() == f"{64 * 1024 * 1024}B"
    v2.unlink()

    # Invalid DATACHAIN_DUCKDB_MEMORY_LIMIT raises DataChainError
    monkeypatch.setenv(ddb._DUCKDB_MEMORY_LIMIT_ENV, "not-a-size")
    with pytest.raises(DataChainError, match="Invalid DATACHAIN_DUCKDB_MEMORY_LIMIT"):
        ddb._resolve_duckdb_memory_limit()


def test_memory_limit_env_override_applies_to_duckdb_engine(tmp_path, monkeypatch):
    from datachain.data_storage import duckdb as ddb
    from datachain.error import DataChainError

    monkeypatch.setenv(ddb._DUCKDB_MEMORY_LIMIT_ENV, "  512MB  ")
    assert ddb._resolve_duckdb_memory_limit() == "512MB"

    w1 = DuckDBWarehouse(
        datasets_dir=str(tmp_path / "ds1"),
        checkpoints_dir=str(tmp_path / "cp1"),
        temp_dir=str(tmp_path / "tmp1"),
    )
    try:
        w1.db._ensure_open()
        (mem_setting,) = w1.db.conn.execute(
            "SELECT current_setting('memory_limit')"
        ).fetchone()
        assert "MiB" in mem_setting and mem_setting.startswith("488.")
        assert w1.db._root._root_temp_dir is None
        w1.db._root.ensure_spill_dir()
        (tmp_setting,) = w1.db.conn.execute(
            "SELECT current_setting('temp_directory')"
        ).fetchone()
        assert tmp_setting and os.path.isdir(tmp_setting)
        assert tmp_setting.startswith(str(tmp_path / "tmp1"))
    finally:
        w1.close_on_exit()

    # Explicit DATACHAIN_DUCKDB_MEMORY_LIMIT override applies to in_memory=True too
    w2 = DuckDBWarehouse(in_memory=True)
    try:
        w2.db._ensure_open()
        (mem_setting,) = w2.db.conn.execute(
            "SELECT current_setting('memory_limit')"
        ).fetchone()
        assert "MiB" in mem_setting and mem_setting.startswith("488.")
    finally:
        w2.close_on_exit()

    # Invalid DATACHAIN_DUCKDB_MEMORY_LIMIT fails cleanly on open and closes conn
    monkeypatch.setenv(ddb._DUCKDB_MEMORY_LIMIT_ENV, "bogus")
    w_bad = DuckDBWarehouse(
        datasets_dir=str(tmp_path / "ds_bad"),
        checkpoints_dir=str(tmp_path / "cp_bad"),
        temp_dir=str(tmp_path / "tmp_bad"),
    )
    try:
        with pytest.raises(DataChainError) as exc_info:
            w_bad.db._ensure_open()
        assert ddb._DUCKDB_MEMORY_LIMIT_ENV in str(exc_info.value)
        assert "bogus" in str(exc_info.value)
        assert w_bad.db._root.conn is None
        assert w_bad.db._root._root_temp_dir is None
    finally:
        w_bad.close_on_exit()


def test_underscore_boundary_datasets_parquet_paths_and_reopen(tmp_path):
    """Distinct logical datasets with identical underscore concatenations get
    distinct version-ID Parquet paths and persist independently across reopen."""
    m, w, c, s = _make_duckdb_session(tmp_path)
    try:
        m.create_project("team", "train")
        m.create_project("team", "train_a")
        dc.read_values(v=[1, 2], session=s).save("team.train.a_b", version="1.0.0")
        dc.read_values(v=[30, 40], session=s).save("team.train_a.b", version="1.0.0")

        ds1 = c.get_dataset(
            "a_b", namespace_name="team", project_name="train", versions=["1.0.0"]
        )
        ds2 = c.get_dataset(
            "b", namespace_name="team", project_name="train_a", versions=["1.0.0"]
        )
        t1 = w.dataset_table_name(ds1, "1.0.0")
        t2 = w.dataset_table_name(ds2, "1.0.0")
        assert w.db.parquet_path_for_table(t1) != w.db.parquet_path_for_table(t2)
    finally:
        s._close()
        c.close()

    _, _, c2, s2 = _make_duckdb_session(tmp_path)
    try:
        assert dc.read_dataset("team.train.a_b", version="1.0.0", session=s2).order_by(
            "v"
        ).to_values("v") == [1, 2]
        assert dc.read_dataset("team.train_a.b", version="1.0.0", session=s2).order_by(
            "v"
        ).to_values("v") == [30, 40]
    finally:
        s2._close()
        c2.close()


def test_concurrent_move_dataset_during_save_leaves_no_missing_versions(
    tmp_path, monkeypatch
):
    """Interleaving move_dataset() after version reservation and before physical
    publication must leave both versions COMPLETE and readable under the new name."""
    _, w, c, s = _make_duckdb_session(tmp_path)
    try:
        dc.read_values(x=[1, 2], session=s).save("old_ds", version="1.0.0")
        chain_v2 = dc.read_values(x=[10, 20, 30], session=s)

        orig_publish = w.publish_staged_dataset
        moved = [False]

        def interleaved_publish(staged, dataset, version):
            if not moved[0]:
                moved[0] = True
                dc.move_dataset("old_ds", "new_ds", session=s)
            return orig_publish(staged, dataset, version)

        from contextlib import suppress

        from datachain.error import DatasetNotFoundError

        monkeypatch.setattr(w, "publish_staged_dataset", interleaved_publish)
        with suppress(DatasetNotFoundError):
            chain_v2.save("old_ds", version="1.0.1")
        monkeypatch.undo()

        assert moved[0] is True
        assert dc.read_dataset("new_ds", version="1.0.0", session=s).order_by(
            "x"
        ).to_values("x") == [1, 2]
        assert dc.read_dataset("new_ds", version="1.0.1", session=s).order_by(
            "x"
        ).to_values("x") == [10, 20, 30]
    finally:
        s._close()
        c.close()


def test_duckdb_insert_dataframe_column_mismatch_and_streaming_fetchmany(tmp_path):
    from datachain.error import DataChainError

    _, w, c, s = _make_duckdb_session(tmp_path)
    try:
        tbl = w.create_dataset_rows_table(
            "tmp_mismatch",
            [sa.Column("v", Int64()), sa.Column("other", String())],
        )
        # 1. insert_dataframe raises DataChainError on zero overlapping columns
        with pytest.raises(DataChainError, match="No overlapping columns"):
            w.db.insert_dataframe(tbl.name, pa.table({"unrelated": [1, 2]}))

        # 2. dataset_rows_select streams in bounded fetchmany() chunks (no fetchall)
        w.insert_block(tbl, ["v", "other"], [(i, f"r{i}") for i in range(10)])
        q = sa.select(tbl.c.v).order_by(tbl.c.v)
        orig_clone = w.clone
        fetchmany_sizes: list[int] = []

        class _SpyCursor:
            def __init__(self, inner):
                self._inner = inner
                self.description = inner.description

            def fetchmany(self, size):
                fetchmany_sizes.append(size)
                return self._inner.fetchmany(size)

            def fetchall(self):
                raise AssertionError("dataset_rows_select must not call fetchall()")

        class _SpyWh:
            def __init__(self, inner):
                self._inner = inner
                self.db = SimpleNamespace(
                    execute_cursor=lambda query: _SpyCursor(
                        inner.db.execute_cursor(query)
                    )
                )

            def __enter__(self):
                self._inner.__enter__()
                return self

            def __exit__(self, *args):
                return self._inner.__exit__(*args)

        w.clone = lambda *a, **kw: _SpyWh(orig_clone(*a, **kw))  # type: ignore[method-assign]
        try:
            rows = list(w.dataset_rows_select(q, batch_size=3))
        finally:
            w.clone = orig_clone  # type: ignore[method-assign]
        assert [r[0] for r in rows] == list(range(10))
        assert fetchmany_sizes and all(sz == 3 for sz in fetchmany_sizes)
    finally:
        s._close()
        c.close()


@skip_if_not_sqlite
def test_managed_parquet_uses_zstd(tmp_path):
    _, w, c, s = _make_duckdb_session(tmp_path)
    try:
        rows = ["alpha\nbeta", "prefix_only", "only_suffix", "exact_match", None]
        # 1. rename_table path (read_values().save()) writes ZSTD Parquet
        dc.read_values(id=[1, 2, 3, 4, 5], txt=rows, session=s).save("zstd_base")
        # 2. copy_query_to_parquet path (filtered save()) writes ZSTD Parquet
        dc.read_dataset("zstd_base", session=s).filter(C("id") > 0).save("zstd_copy")

        for ds_name in ("zstd_base", "zstd_copy"):
            ds = c.get_dataset(ds_name, versions=["1.0.0"])
            pq_path = w.db.parquet_path_for_table(w.dataset_table_name(ds, "1.0.0"))
            assert pq_path is not None
            meta = pq.ParquetFile(pq_path).metadata
            assert meta.row_group(0).column(0).compression == "ZSTD"
    finally:
        s._close()
        c.close()


def test_insert_into_distinct_preserves_rows_differing_only_by_sys_id(tmp_path):
    """DuckDB insert_into() must strip sys__id AFTER subquerying so SELECT DISTINCT
    including sys__id does not collapse duplicate non-sys__id rows."""
    _, w, c, s = _make_duckdb_session(tmp_path)
    try:
        src = w.create_dataset_rows_table("tmp_dist_src", [sa.Column("v", Int64())])
        dst = w.create_dataset_rows_table("tmp_dist_dst", [sa.Column("v", Int64())])
        w.insert_block(src, ["sys__id", "v"], [(1, 1), (2, 1), (3, 2)])

        w.insert_into(dst, sa.select(src.c.sys__id, src.c.v).distinct())
        got = sorted(r[0] for r in w.dataset_rows_select(sa.select(dst.c.v)))
        assert got == [1, 1, 2]

        dst2 = w.create_dataset_rows_table("tmp_dist_dst2", [sa.Column("v", Int64())])
        w.insert_into(dst2, sa.select(src.c.v).distinct())
        got2 = sorted(r[0] for r in w.dataset_rows_select(sa.select(dst2.c.v)))
        assert got2 == [1, 2]
    finally:
        s._close()
        c.close()


@skip_if_not_sqlite
def test_case_collision_save_raises_and_unnest_unicode_json_key(tmp_path):
    from datachain.error import DataChainError

    _, w, c, s = _make_duckdb_session(tmp_path)
    try:
        # Case-insensitive column collision raises DataChainError (rejected on mutate)
        with pytest.raises(DataChainError, match="same export column"):
            dc.read_values(a=[1, 2], session=s).mutate(A=C("a") * 10).save(
                "case_collision_ds"
            )

        # unnest() JSONPath preserves Unicode keys (ensure_ascii=False)
        from datachain.data_storage.warehouse import UnnestColumnSpec
        from datachain.sql import types as dc_types

        tbl = w.create_dataset_rows_table(
            "tmp_unnest_uni", [sa.Column("items", dc_types.JSON())]
        )
        w.insert_block(
            tbl,
            ["sys__id", "sys__rand", "items"],
            [(1, 10, '[{"café": "espresso", "日本語": 7}]')],
        )
        q = w.unnest_query(
            sa.select(tbl.c["sys__id"], tbl.c["sys__rand"], tbl.c["items"]),
            "items",
            [
                UnnestColumnSpec(
                    name="drink", sql_type=dc_types.String(), field_path=("café",)
                ),
                UnnestColumnSpec(
                    name="num", sql_type=dc_types.Int64(), field_path=("日本語",)
                ),
            ],
        )
        assert list(w.dataset_rows_select(q)) == [("espresso", 7)]
    finally:
        s._close()
        c.close()


def test_checkpoint_cleanup_respects_is_checkpoint_group_ready(tmp_path):
    """Mutation test #1: cleanup_checkpoint_tables must not delete a checkpoint DB
    file that is currently locked/held by another process."""
    from datachain.checkpoint import Checkpoint, CheckpointStatus
    from datachain.data_storage.duckdb import _checkpoint_db_path

    _, w, c, s = _make_duckdb_session(tmp_path)
    holder = None
    try:
        cp_dir = w.db.checkpoints_dir
        assert cp_dir is not None
        os.makedirs(cp_dir, exist_ok=True)
        rg = "active_other_proc_rg"
        cp_path = _checkpoint_db_path(cp_dir, rg)
        ready_flag = tmp_path / "locked.flag"
        stop_flag = tmp_path / "stop.flag"
        holder = subprocess.Popen(  # noqa: S603
            [
                sys.executable,
                "-c",
                (
                    "import duckdb, pathlib, sys, time\n"
                    "con = duckdb.connect(sys.argv[1])\n"
                    "con.execute('CREATE TABLE udf_live_tbl (x BIGINT)')\n"
                    "con.execute('INSERT INTO udf_live_tbl VALUES (42)')\n"
                    "pathlib.Path(sys.argv[2]).write_text('1')\n"
                    "while not pathlib.Path(sys.argv[3]).exists():\n"
                    "    time.sleep(0.05)\n"
                    "con.close()\n"
                ),
                cp_path,
                str(ready_flag),
                str(stop_flag),
            ]
        )
        deadline = time.monotonic() + 15.0
        while not ready_flag.exists() and time.monotonic() < deadline:
            assert holder.poll() is None, "holder exited unexpectedly"
            time.sleep(0.05)
        assert ready_flag.exists()

        ch = Checkpoint(
            id="cp-1",
            job_id="job-held",
            hash="h1",
            created_at=datetime.now(UTC),
            status=CheckpointStatus.ACTIVE,
            partial=False,
        )
        assert not w.db.is_checkpoint_group_ready(rg)
        cleaned = w.cleanup_checkpoint_tables([ch], [rg], job_to_group={"job-held": rg})
        assert cleaned == []
        assert os.path.exists(cp_path), "Held checkpoint DB must not be deleted!"

        stop_flag.write_text("1")
        holder.wait(timeout=10)
        holder = None

        # Verify table written by the other process is still intact
        assert w.db.is_checkpoint_group_ready(rg)
        assert list(w.db.execute_str("SELECT x FROM udf_live_tbl")) == [(42,)]
    finally:
        if holder is not None:
            holder.kill()
            holder.wait(timeout=5)
        s._close()
        c.close()


def test_drop_empty_checkpoint_db_uses_lock_file(tmp_path, monkeypatch):
    """_drop_empty_checkpoint_db must hold the checkpoint lock across detach+unlink
    so another process cannot attach in between and lose its table."""
    from datachain.data_storage import duckdb as duckdb_mod
    from datachain.data_storage.duckdb import (
        _checkpoint_db_path,
        _checkpoint_lock_path,
    )

    _, w, c, s = _make_duckdb_session(tmp_path)
    try:
        cp_dir = w.db.checkpoints_dir
        assert cp_dir is not None
        rg = "race_rg"
        assert w.db.ensure_checkpoint_db(rg) is not None
        cp_path = _checkpoint_db_path(cp_dir, rg)
        assert os.path.exists(cp_path)

        lock_events: list[str] = []
        orig_lock = duckdb_mod.interprocess_file_lock

        @contextlib.contextmanager
        def spy_lock(path, *args, **kwargs):
            lock_events.append(f"enter:{path}")
            with orig_lock(path, *args, **kwargs):
                yield
            lock_events.append(f"exit:{path}")

        orig_detach = w.db._detach_checkpoint_db_locked

        def spy_detach(group_id):
            lock_events.append("detach")
            return orig_detach(group_id)

        monkeypatch.setattr(duckdb_mod, "interprocess_file_lock", spy_lock)
        monkeypatch.setattr(w.db, "_detach_checkpoint_db_locked", spy_detach)

        assert w.db._drop_empty_checkpoint_db(rg) is True
        assert not os.path.exists(cp_path)
        expected_lock = _checkpoint_lock_path(cp_dir)
        assert lock_events == [
            f"enter:{expected_lock}",
            "detach",
            f"exit:{expected_lock}",
        ]
    finally:
        s._close()
        c.close()


def test_transaction_rolls_back_on_error(tmp_path):
    """Mutation test #3: failed transaction() must roll back instead of committing."""
    _, w, c, s = _make_duckdb_session(tmp_path)
    try:
        tbl = w.create_dataset_rows_table("tx_test", [sa.Column("v", Int64())])
        w.insert_block(tbl, ["sys__id", "v"], [(1, 100)])
        with pytest.raises(RuntimeError, match="abort tx"):
            with w.db.transaction():
                w.db.execute_str("INSERT INTO tx_test (sys__id, v) VALUES (2, 200)")
                raise RuntimeError("abort tx")
        rows = list(w.db.execute_str("SELECT sys__id, v FROM tx_test ORDER BY sys__id"))
        assert rows == [(1, 100)]
    finally:
        s._close()
        c.close()


def test_insert_block_writes_rows_and_ledger_atomically(tmp_path):
    """Mutation test #4: if ledger insert fails, data rows in insert_block roll back."""
    from datachain.data_storage.writer import parts_columns

    _, w, c, s = _make_duckdb_session(tmp_path)
    try:
        tbl = w.create_dataset_rows_table("atomic_rows", [sa.Column("v", Int64())])
        parts = w.create_dataset_rows_table("atomic_rows_parts", parts_columns())
        w.db.execute_str("DROP TABLE atomic_rows_parts")
        with pytest.raises(Exception):  # noqa: B017
            w.insert_block(
                tbl,
                ["sys__id", "v"],
                [(1, 10), (2, 20)],
                parts=parts,
                ledger=[(0, 0, 1, 2)],
            )
        assert list(w.db.execute_str("SELECT sys__id, v FROM atomic_rows")) == []
    finally:
        s._close()
        c.close()


def test_insert_select_continues_sys_id(tmp_path):
    """Mutation test #5: second insert_select continues from last sys__id."""
    _, w, c, s = _make_duckdb_session(tmp_path)
    try:
        src = w.create_dataset_rows_table("ins_src", [sa.Column("v", Int64())])
        w.create_dataset_rows_table("ins_dst", [sa.Column("v", Int64())])
        w.insert_block(src, ["sys__id", "v"], [(1, 10), (2, 20)])
        q = sa.select(src.c.v)
        w.db.insert_select("ins_dst", q)
        w.db.insert_select("ins_dst", q)
        rows = list(w.db.execute_str("SELECT sys__id, v FROM ins_dst ORDER BY sys__id"))
        assert rows == [(1, 10), (2, 20), (3, 10), (4, 20)]
    finally:
        s._close()
        c.close()


def test_dead_pid_orphan_cleanup_on_open_and_gc_preserves_live_pid(tmp_path):
    """Killed saves leave .<pid>_<hex>.tmp.parquet and root_<pid>_*; dead-PID
    files are cleaned up on next open and datachain gc, while live-PID files stay."""
    from uuid import uuid4

    from datachain.cli.commands.misc import garbage_collect

    dead_pid = 999_999_999
    live_pid = os.getpid()

    ds_dir = tmp_path / "datasets"
    cp_dir = tmp_path / "checkpoints"
    tmp_dir = tmp_path / "duckdb_tmp"
    ds_dir.mkdir()
    cp_dir.mkdir()
    tmp_dir.mkdir()

    dead_pq = ds_dir / f".{dead_pid}_{uuid4().hex}.tmp.parquet"
    live_pq = ds_dir / f".{live_pid}_{uuid4().hex}.tmp.parquet"
    dead_spill = tmp_dir / f"root_{dead_pid}_deadbeef"
    live_spill = tmp_dir / f"root_{live_pid}_cafebabe"
    dead_pq.write_bytes(b"partial")
    live_pq.write_bytes(b"in-flight")
    dead_spill.mkdir()
    (dead_spill / "spill.tmp").write_bytes(b"x")
    live_spill.mkdir()

    # Opening a new DuckDB root cleans dead-PID orphans and preserves live-PID files
    ms = SQLiteMetastore(db_file=str(tmp_path / "db"))
    wh = DuckDBWarehouse(
        datasets_dir=str(ds_dir),
        checkpoints_dir=str(cp_dir),
        temp_dir=str(tmp_dir),
    )
    cat = Catalog(ms, wh)
    try:
        wh.db._ensure_open()
        wh.db._root.ensure_spill_dir()
        assert not dead_pq.exists()
        assert not dead_spill.exists()
        assert live_pq.exists()
        assert live_spill.exists()

        # Re-create dead-PID orphans and verify datachain gc cleans them too
        dead_pq2 = ds_dir / f".{dead_pid}_{uuid4().hex}.tmp.parquet"
        dead_spill2 = tmp_dir / f"root_{dead_pid}_12345678"
        dead_pq2.write_bytes(b"partial2")
        dead_spill2.mkdir()
        garbage_collect(cat)
        assert not dead_pq2.exists()
        assert not dead_spill2.exists()
        assert live_pq.exists()
        assert live_spill.exists()
    finally:
        cat.close()


def test_subtract_preserves_large_int_against_float_key(tmp_path):
    """subtract must not drop 2**53 + 1 when subtracting float(2**53)."""
    _, _w, c, s = _make_duckdb_session(tmp_path)
    try:
        big_plus_1 = 2**53 + 1
        big_exact = 2**53
        left = dc.read_values(k=[big_plus_1, big_exact, 42], session=s)
        right = dc.read_values(k=[float(2**53)], session=s)
        rem = sorted(left.subtract(right, on="k").to_values("k"))
        assert rem == [42, big_plus_1]
    finally:
        s._close()
        c.close()


def test_order_by_string_float_nan_descending(tmp_path):
    """order_by('f', descending=True) places NaN last even when projecting id."""
    _, _w, c, s = _make_duckdb_session(tmp_path)
    try:
        chain = dc.read_values(id=[1, 2, 3], f=[1.0, float("nan"), 0.5], session=s)
        assert chain.order_by("f", descending=True).to_values("id") == [1, 3, 2]
        assert chain.order_by(dc.C("f").desc()).to_values("id") == [1, 3, 2]
        assert chain.order_by("f", descending=True).limit(3).to_values("id") == [
            1,
            3,
            2,
        ]
        assert chain.order_by("f").to_values("id") == [3, 1, 2]
    finally:
        s._close()
        c.close()


def test_orphan_cleanup_preserves_cross_container_locked_tmp_parquet_and_spill_dir(
    tmp_path,
):
    """An active writer in another PID namespace (non-existent PID locally) that
    holds its sidecar .lock file must NEVER have its .tmp.parquet or spill dir
    deleted by orphan cleanup, and must be cleaned up once the lock is released."""
    from uuid import uuid4

    from filelock import FileLock

    from datachain.data_storage.duckdb import (
        _cleanup_orphan_tmp_parquets,
        _cleanup_stale_spill_dirs,
        parquet_publish_target,
    )

    foreign_pid = 999_999_999
    ds_dir = tmp_path / "datasets"
    tmp_dir = tmp_path / "duckdb_tmp"
    ds_dir.mkdir()
    tmp_dir.mkdir()

    locked_pq = ds_dir / f".{foreign_pid}_{uuid4().hex}.tmp.parquet"
    locked_pq_lock = ds_dir / f"{locked_pq.name}.lock"
    locked_spill = tmp_dir / f"root_{foreign_pid}_deadbeef"
    locked_spill_lock = tmp_dir / f"{locked_spill.name}.lock"

    pq_fl = FileLock(str(locked_pq_lock))
    spill_fl = FileLock(str(locked_spill_lock))
    pq_fl.acquire(timeout=0)
    spill_fl.acquire(timeout=0)
    try:
        locked_pq.write_bytes(b"active-writer-from-other-container")
        locked_spill.mkdir()
        (locked_spill / "spill.tmp").write_bytes(b"active-spill")

        # While locks are held, cleanup MUST NOT delete either file or spill dir
        # even though `foreign_pid` does not exist in our local PID namespace.
        assert _cleanup_orphan_tmp_parquets(str(ds_dir)) == 0
        assert _cleanup_stale_spill_dirs(str(tmp_dir)) == 0
        assert locked_pq.exists()
        assert locked_pq_lock.exists()
        assert locked_spill.exists()
        assert locked_spill_lock.exists()
    finally:
        pq_fl.release()
        spill_fl.release()

    # Once the foreign writer dies (OS releases flock), cleanup removes both
    # data and .lock sidecars.
    assert _cleanup_orphan_tmp_parquets(str(ds_dir)) == 1
    assert _cleanup_stale_spill_dirs(str(tmp_dir)) == 1
    assert not locked_pq.exists()
    assert not locked_pq_lock.exists()
    assert not locked_spill.exists()
    assert not locked_spill_lock.exists()

    # Normal publish via parquet_publish_target holds a lock during write and
    # leaves zero .lock sidecars behind after publish.
    dst_pq = ds_dir / "v_42.parquet"
    with parquet_publish_target(str(dst_pq)) as tmp_pq:
        Path(tmp_pq).write_bytes(b"parquet-bytes")
        assert Path(f"{tmp_pq}.lock").exists()
        assert _cleanup_orphan_tmp_parquets(str(ds_dir)) == 0
        assert Path(tmp_pq).exists()
    assert dst_pq.exists()
    assert [p.name for p in ds_dir.iterdir()] == ["v_42.parquet"]

    # Cross-thread release: acquiring on thread A and releasing on thread B
    # must release the OS lock and unlink the sidecar cleanly.
    import threading

    from datachain.data_storage.duckdb import (
        _acquire_nonblocking_file_lock,
        _release_and_unlink_lock,
    )

    xt_lock_path = str(ds_dir / ".xt_test.tmp.parquet.lock")
    holder: list[object] = []
    t_acq = threading.Thread(
        target=lambda: holder.append(_acquire_nonblocking_file_lock(xt_lock_path))
    )
    t_acq.start()
    t_acq.join()
    assert holder and holder[0] is not None
    # Still locked from main thread while held.
    assert _acquire_nonblocking_file_lock(xt_lock_path) is None
    # Release from main thread (different thread than acquirer).
    _release_and_unlink_lock(holder[0], xt_lock_path)
    assert not Path(xt_lock_path).exists()


def test_group_by_same_name_as_source_column_order_by(tmp_path):
    """group_by() aliasing an aggregate to the same name as its float or integer
    source column must ORDER BY the aggregate expression (including NaN handling)."""
    _, _, c, s = _make_duckdb_session(tmp_path)
    try:
        chain = dc.read_values(
            id=[1, 1, 2, 2, 3, 3],
            score=[1.0, 3.0, float("nan"), float("nan"), 2.0, float("nan")],
            n=[1, 3, 10, 20, 4, 6],
            session=s,
        )

        gb_f = chain.group_by(score=func.max("score"), partition_by="id")
        assert gb_f.order_by("score", descending=True).to_values("id") == [1, 3, 2]
        assert gb_f.order_by("score").to_values("id") == [3, 1, 2]
        assert gb_f.order_by(-C("score")).to_values("id") == [1, 3, 2]

        gb_i = chain.group_by(n=func.avg("n"), partition_by="id")
        assert gb_i.order_by("n", descending=True).to_values("id") == [2, 3, 1]
        assert gb_i.order_by("n").to_values("id") == [1, 3, 2]

        gb_sum = chain.group_by(n=func.sum("n"), partition_by="id")
        assert gb_sum.order_by(-C("n")).to_values("id") == [2, 3, 1]
    finally:
        s._close()
        c.close()


def test_save_streams_directly_via_copy_without_staging_table(tmp_path, monkeypatch):
    """Persistent DuckDB save() streams via COPY TO parquet without creating a
    tmp_* staging table, preserves DISTINCT semantics, respects preserve_sys_ids,
    and cleans up on failure."""
    _, w, c, s = _make_duckdb_session(tmp_path)
    try:
        dc.read_values(x=[3, 1, 2, 2], label=["c", "a", "b", "b"], session=s).save(
            "src_ds"
        )

        created_tables: list[str] = []
        executed_sql: list[str] = []
        orig_create = w.create_dataset_rows_table
        orig_exec_raw = w.db._execute_raw

        def spy_create(name, *args, **kwargs):
            created_tables.append(name)
            return orig_create(name, *args, **kwargs)

        def spy_exec_raw(sql, params=None):
            executed_sql.append(sql)
            return orig_exec_raw(sql, params)

        monkeypatch.setattr(w, "create_dataset_rows_table", spy_create)
        monkeypatch.setattr(w.db, "_execute_raw", spy_exec_raw)

        saved = (
            dc.read_dataset("src_ds", session=s)
            .filter(dc.C("x") >= 2)
            .order_by("x")
            .save("dst_ds")
        )
        assert not any(t.startswith("tmp_") for t in created_tables)
        assert any(
            sql.startswith("COPY (SELECT ")
            and "(FORMAT PARQUET, COMPRESSION ZSTD)" in sql
            for sql in executed_sql
        )
        assert saved.settings(sys=True).order_by("sys.id").to_list(
            "sys.id", "x", "label"
        ) == [(1, 2, "b"), (2, 2, "b"), (3, 3, "c")]

        # preserve_sys_ids=True keeps source sys__id values
        q = sa.select(
            sa.literal(101).label("sys__id"), sa.literal(2).label("x")
        ).union_all(
            sa.select(sa.literal(102).label("sys__id"), sa.literal(3).label("x"))
        )
        staged = w.stage_dataset_from_query(
            q, [sa.Column("x", Int64())], preserve_sys_ids=True
        )
        try:
            assert isinstance(staged, str) and os.path.isfile(staged)
            rows = list(
                w.db.execute_str(
                    "SELECT sys__id, x FROM read_parquet(?) ORDER BY sys__id",
                    [staged],
                )
            )
            assert rows == [(101, 2), (102, 3)]
        finally:
            w.cleanup_staged_dataset(staged)
        assert not os.path.exists(staged)

        # Failed save after staging cleans up temporary .tmp.parquet file
        datasets_dir = w.db.datasets_dir
        assert datasets_dir is not None

        def fail_create(*args, **kwargs):
            raise RuntimeError("boom during reservation")

        monkeypatch.setattr(c, "create_dataset", fail_create)
        with pytest.raises(RuntimeError, match="boom during reservation"):
            dc.read_dataset("src_ds", session=s).save("never_published")
        assert not any(
            fn.endswith((".tmp.parquet", ".tmp.parquet.lock"))
            for fn in os.listdir(datasets_dir)
        )
    finally:
        s._close()
        c.close()


def test_checkpoint_lock_fallback_warns_once(tmp_path, caplog):
    """Lock contention falling back to :memory: emits one clear warning per fallback,
    while read-only cleanup probes (create=False, no active job) stay quiet."""
    import logging
    from types import SimpleNamespace

    from datachain.query.session import Session

    w_a = DuckDBWarehouse(
        datasets_dir=str(tmp_path / "d_lock"),
        checkpoints_dir=str(tmp_path / "cp_lock"),
        temp_dir=str(tmp_path / "t_lock"),
    )
    w_b = DuckDBWarehouse(
        datasets_dir=str(tmp_path / "d_lock"),
        checkpoints_dir=str(tmp_path / "cp_lock"),
        temp_dir=str(tmp_path / "t_lock"),
    )
    prev_job = Session._CURRENT_JOB
    try:
        assert w_a.db.ensure_checkpoint_db("rg-warn") is not None

        # Cleanup probe without active job should NOT warn
        with caplog.at_level(logging.WARNING, logger="datachain"):
            assert not w_b.db.is_checkpoint_group_ready("rg-warn")
        assert not [r for r in caplog.records if "rg-warn" in r.message]

        # Active job falling back to volatile :memory: warns exactly once
        Session._CURRENT_JOB = SimpleNamespace(id="job-1", run_group_id="rg-warn")  # type: ignore[assignment]
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="datachain"):
            assert w_b.db.ensure_checkpoint_db() is None
            assert ("rg-warn", "job-1") in w_b.db._root.cp_fallback_pins
            # Second call hits cp_fallback_pins and does not emit a duplicate warning
            assert w_b.db.ensure_checkpoint_db() is None

        warnings_logged = [
            r.message
            for r in caplog.records
            if r.levelno == logging.WARNING and "rg-warn" in r.message
        ]
        assert len(warnings_logged) == 1
        assert "in-memory" in warnings_logged[0].lower()
        assert "durability" in warnings_logged[0].lower()

        # Without active job, create=True warns once, stays quiet on repeat,
        # and warns again after a successful attach + detach cycle
        Session._CURRENT_JOB = None
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="datachain"):
            assert w_b.db.ensure_checkpoint_db("rg-warn", create=True) is None
            assert w_b.db.ensure_checkpoint_db("rg-warn", create=True) is None
        assert (
            len(
                [
                    r
                    for r in caplog.records
                    if r.levelno == logging.WARNING and "rg-warn" in r.message
                ]
            )
            == 1
        )
        w_a.close_on_exit()
        assert w_b.db.ensure_checkpoint_db("rg-warn", create=True) is not None
        assert w_b.db.detach_checkpoint_db("rg-warn")
    finally:
        Session._CURRENT_JOB = prev_job
        w_a.close_on_exit()
        w_b.close_on_exit()


def test_gc_reaps_orphan_dataset_parquets(tmp_path, capsys):
    """datachain gc reaps old unreferenced v_*.parquet files while preserving
    referenced versions (any status), fresh unreferenced files, and fail-closed mode."""
    import time
    from pathlib import Path
    from uuid import uuid4

    from datachain.cli.commands.misc import garbage_collect

    ds_dir, cp_dir, duckdb_tmp = (
        tmp_path / "datasets",
        tmp_path / "checkpoints",
        tmp_path / "duckdb_tmp",
    )
    for d in (ds_dir, cp_dir, duckdb_tmp):
        d.mkdir()

    ms = SQLiteMetastore(db_file=str(tmp_path / "db"))
    wh = DuckDBWarehouse(
        datasets_dir=str(ds_dir),
        checkpoints_dir=str(cp_dir),
        temp_dir=str(duckdb_tmp),
    )
    cat = Catalog(
        ms, wh, cache_dir=str(tmp_path / "cache"), tmp_dir=str(tmp_path / "t")
    )
    sess = Session("gcOrphanPqTest", catalog=cat)
    try:
        dc.read_values(x=[1, 2, 3], session=sess).save("kept_ds")
        kept_ds = ms.get_dataset("kept_ds", versions=None, include_incomplete=True)
        kept_pq_str = wh.db.parquet_path_for_table(
            wh.dataset_table_name(kept_ds, kept_ds.latest_version)
        )
        assert kept_pq_str is not None
        kept_pq = Path(kept_pq_str)

        # In-progress (CREATED) version belonging to a running job
        running_job_id = ms.create_job("active-writer", "")
        inprog_ds = ms.create_dataset("inprog_ds", project_id=ms.default_project.id)
        inprog_ds, _ = ms.create_dataset_version(
            inprog_ds, "1.0.0", status=1, job_id=running_job_id
        )
        inprog_pq_str = wh.db.parquet_path_for_table(
            wh.dataset_table_name(inprog_ds, "1.0.0")
        )
        assert inprog_pq_str is not None
        inprog_pq = Path(inprog_pq_str)
        inprog_pq.write_bytes(b"in-progress")

        old_ts = time.time() - 7200.0
        os.utime(kept_pq, (old_ts, old_ts))
        os.utime(inprog_pq, (old_ts, old_ts))

        old_orphan = ds_dir / f"v_999999_{uuid4().hex}.parquet"
        fresh_orphan = ds_dir / f"v_888888_{uuid4().hex}.parquet"
        old_orphan.write_bytes(b"orphan-old")
        fresh_orphan.write_bytes(b"orphan-fresh")
        os.utime(old_orphan, (old_ts, old_ts))

        garbage_collect(cat)
        assert "Removed 1 orphaned files/directories." in capsys.readouterr().out
        assert not old_orphan.exists()
        assert fresh_orphan.exists()
        assert kept_pq.exists()
        assert inprog_pq.exists()

        # Second run finds nothing and emits no extra orphan line
        garbage_collect(cat)
        assert "orphaned files/directories" not in capsys.readouterr().out

        # Deterministic min_age_seconds=0 reaps the fresh orphan but keeps referenced
        assert wh.cleanup_orphan_files(min_age_seconds=0.0) == 1
        assert not fresh_orphan.exists()
        assert kept_pq.exists()
        assert inprog_pq.exists()
    finally:
        sess._close()
        cat.close()


def test_gc_orphan_cleanup_fail_closed_and_validation(tmp_path):
    """Unbound, read-only, or failing-metastore warehouses fail closed on v_*.parquet,
    and non-finite/negative min_age_seconds raise ValueError."""
    import time
    from uuid import uuid4

    ds_dir, cp_dir, duckdb_tmp = (
        tmp_path / "datasets",
        tmp_path / "checkpoints",
        tmp_path / "duckdb_tmp",
    )
    for d in (ds_dir, cp_dir, duckdb_tmp):
        d.mkdir()
    old_ts = time.time() - 7200.0
    keep_pq = ds_dir / f"v_777777_{uuid4().hex}.parquet"
    keep_pq.write_bytes(b"unbound")
    os.utime(keep_pq, (old_ts, old_ts))

    unbound = DuckDBWarehouse(
        datasets_dir=str(ds_dir),
        checkpoints_dir=str(cp_dir),
        temp_dir=str(duckdb_tmp),
    )
    try:
        assert unbound.cleanup_orphan_files(min_age_seconds=0.0) == 0
        assert keep_pq.exists()
        for bad_age in (-1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="finite non-negative"):
                unbound.cleanup_orphan_files(min_age_seconds=bad_age)
        assert (
            unbound.cleanup_orphan_files(
                known_version_ids=lambda: (_ for _ in ()).throw(
                    RuntimeError("db busy")
                ),
                min_age_seconds=0.0,
            )
            == 0
        )
        assert keep_pq.exists()
    finally:
        unbound.close_on_exit()

    ro_wh = DuckDBWarehouse(
        datasets_dir=str(ds_dir),
        checkpoints_dir=str(cp_dir),
        temp_dir=str(duckdb_tmp),
        read_only=True,
    )
    try:
        assert (
            ro_wh.cleanup_orphan_files(known_version_ids=set, min_age_seconds=0.0) == 0
        )
        assert keep_pq.exists()
    finally:
        ro_wh.close_on_exit()


def test_gc_reaps_stale_staging_dirs(tmp_path, capsys):
    """datachain gc removes old .datachain-staging-* dirs while preserving fresh
    staging dirs, dirs with freshly modified files, and unrelated dirs."""
    import time

    from datachain.cli.commands.misc import garbage_collect

    cache_tmp = tmp_path / "cache_tmp"
    cache_tmp.mkdir()
    ms = SQLiteMetastore(db_file=str(tmp_path / "db"))
    wh = DuckDBWarehouse(
        datasets_dir=str(tmp_path / "datasets"),
        checkpoints_dir=str(tmp_path / "checkpoints"),
        temp_dir=str(tmp_path / "duckdb_tmp"),
    )
    cat = Catalog(ms, wh, cache_dir=str(tmp_path / "cache"), tmp_dir=str(cache_tmp))
    try:
        old_ts = time.time() - 7200.0

        old_staging = cache_tmp / ".datachain-staging-old"
        old_staging.mkdir()
        old_file = old_staging / "data"
        old_file.write_bytes(b"stale")
        os.utime(old_file, (old_ts, old_ts))
        os.utime(old_staging, (old_ts, old_ts))

        fresh_staging = cache_tmp / ".datachain-staging-fresh"
        fresh_staging.mkdir()
        (fresh_staging / "data").write_bytes(b"active")

        active_staging = cache_tmp / ".datachain-staging-active"
        nested = active_staging / "sub"
        nested.mkdir(parents=True)
        (nested / "data").write_bytes(b"still-writing")
        os.utime(nested, (old_ts, old_ts))
        os.utime(active_staging, (old_ts, old_ts))

        # Symlink named .datachain-staging-* must never be deleted or followed
        symlink_target = tmp_path / "external_dir"
        symlink_target.mkdir()
        os.utime(symlink_target, (old_ts, old_ts))
        staging_link = cache_tmp / ".datachain-staging-symlink"
        staging_link.symlink_to(symlink_target, target_is_directory=True)

        unrelated = cache_tmp / "keep-me"
        unrelated.mkdir()
        os.utime(unrelated, (old_ts, old_ts))

        # NaN min_age_seconds must raise and NOT delete any staging directory
        with pytest.raises(ValueError, match="finite non-negative"):
            wh.cleanup_orphan_files(
                staging_dirs=[str(cache_tmp)], min_age_seconds=float("nan")
            )
        assert old_staging.exists()
        assert fresh_staging.exists()

        garbage_collect(cat)
        assert "Removed 1 orphaned files/directories." in capsys.readouterr().out
        assert not old_staging.exists()
        assert fresh_staging.exists()
        assert active_staging.exists()
        assert staging_link.is_symlink()
        assert symlink_target.exists()
        assert unrelated.exists()

        removed = wh.cleanup_orphan_files(
            staging_dirs=[str(cache_tmp)], min_age_seconds=0.0
        )
        assert removed == 2
        assert not fresh_staging.exists()
        assert not active_staging.exists()
        assert staging_link.is_symlink()
        assert symlink_target.exists()
        assert unrelated.exists()
    finally:
        cat.close()


def test_threads_env_override_applies_to_duckdb_engine(tmp_path, monkeypatch):
    from datachain.data_storage import duckdb as ddb
    from datachain.error import DataChainError

    monkeypatch.delenv(ddb._DUCKDB_THREADS_ENV, raising=False)
    assert ddb._resolve_duckdb_threads() is None

    monkeypatch.setenv(ddb._DUCKDB_THREADS_ENV, "   ")
    assert ddb._resolve_duckdb_threads() is None

    monkeypatch.setenv(ddb._DUCKDB_THREADS_ENV, " 1 ")
    assert ddb._resolve_duckdb_threads() == 1

    w = DuckDBWarehouse(
        datasets_dir=str(tmp_path / "ds"),
        checkpoints_dir=str(tmp_path / "cp"),
        temp_dir=str(tmp_path / "tmp"),
    )
    try:
        w.db._ensure_open()
        (threads_setting,) = w.db.conn.execute(
            "SELECT current_setting('threads')"
        ).fetchone()
        assert int(threads_setting) == 1
    finally:
        w.close_on_exit()

    w_mem = DuckDBWarehouse(in_memory=True)
    try:
        w_mem.db._ensure_open()
        (threads_setting,) = w_mem.db.conn.execute(
            "SELECT current_setting('threads')"
        ).fetchone()
        assert int(threads_setting) == 1
    finally:
        w_mem.close_on_exit()

    for bad in ("0", "-2", "not-an-int", str(10**30)):
        monkeypatch.setenv(ddb._DUCKDB_THREADS_ENV, bad)
        w_bad = DuckDBWarehouse(in_memory=True)
        try:
            with pytest.raises(DataChainError, match=ddb._DUCKDB_THREADS_ENV):
                w_bad.db._ensure_open()
            assert w_bad.db._root.conn is None
        finally:
            w_bad.close_on_exit()


def test_teardown_catches_leaked_temp_table(tmp_path_factory):
    from tests.conftest import _duckdb_test_warehouse

    with (
        pytest.raises(
            AssertionError,
            match=r"Temporary tables not cleaned up: \['tmp_leaked_table'\]",
        ),
        _duckdb_test_warehouse(tmp_path_factory) as wh,
    ):
        wh.create_dataset_rows_table("tmp_leaked_table")

    with _duckdb_test_warehouse(tmp_path_factory) as unused_wh:
        assert unused_wh.db._root.conn is None
    assert unused_wh.db._root.conn is None


def test_get_temp_table_names_does_not_create_checkpoint_db(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from datachain.query.session import Session

    cp_dir = tmp_path / "checkpoints"
    w = DuckDBWarehouse(
        datasets_dir=str(tmp_path / "datasets"),
        checkpoints_dir=str(cp_dir),
        temp_dir=str(tmp_path / "tmp"),
    )
    try:
        monkeypatch.setattr(
            Session,
            "_CURRENT_JOB",
            SimpleNamespace(id="job-1", run_group_id="rg-1"),
        )
        w.create_dataset_rows_table("tmp_check_me")
        assert w.get_temp_table_names() == ["tmp_check_me"]
        assert w.list_tables(pattern="udf_%") == []
        assert w.list_tables() == ["tmp_check_me"]
        assert w.db._root.attached_cps == {}
        assert not cp_dir.exists()
    finally:
        w.close_on_exit()


def _local_duckdb_subprocess_env(tmp_path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("DATACHAIN_")}
    env["DATACHAIN_ROOT_DIR"] = str(tmp_path / "root")
    env["DATACHAIN_NO_ANALYTICS"] = "1"
    return env


def test_insert_block_small_batch_no_arrow_pandas_import(tmp_path):
    """Inserting 100 rows with diverse types (Array, Binary, DateTime, JSON, NaN)
    via DuckDBWarehouse.insert_block must not import pyarrow or pandas."""
    code = """
import datetime, math, sys
import sqlalchemy as sa
from datachain.data_storage.warehouse.duckdb import DuckDBWarehouse
from datachain.sql import types as dc_types

wh = DuckDBWarehouse(in_memory=True)
cols = [
    sa.Column("i64", dc_types.Int64()),
    sa.Column("u64", dc_types.UInt64()),
    sa.Column("f64", dc_types.Float64()),
    sa.Column("bin", dc_types.Binary()),
    sa.Column("dt", dc_types.DateTime()),
    sa.Column("j", dc_types.JSON()),
    sa.Column("arr", dc_types.Array(dc_types.String())),
    sa.Column("narr", dc_types.Array(dc_types.Array(dc_types.Int64()))),
]
tbl = wh.create_dataset_rows_table("t_small", columns=cols)
dt_utc = datetime.datetime(2025, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc)
dt_naive = datetime.datetime(2025, 1, 2, 3, 4, 5)
rows = []
for i in range(100):
    if i == 0:
        rows.append((
            1, 0, (1 << 63) + 7, float("nan"), b"\\x00\\xff",
            dt_utc, '{"k": 1}', ["a", "b"], [[1, 2], [3]],
        ))
    elif i == 1:
        rows.append((2, None, None, float("inf"), None, None, None, None, None))
    elif i == 2:
        rows.append((3, -5, 0, float("-inf"), b"", dt_naive, "[]", [], []))
    else:
        rows.append((
            i + 1, i, i, i * 0.5, f"b{i}".encode(),
            dt_utc, f'{{"i": {i}}}', [f"s{i}"], [[i]],
        ))

col_names = ["sys__id", "i64", "u64", "f64", "bin", "dt", "j", "arr", "narr"]
wh.insert_block(tbl, col_names, rows)
assert "pyarrow" not in sys.modules, "pyarrow imported on small insert_block!"
assert "pandas" not in sys.modules, "pandas imported on small insert_block!"

fetched = list(wh.db.execute_str(
    "SELECT sys__id, i64, u64, f64, bin, dt, j, arr, narr "
    "FROM t_small ORDER BY sys__id"
))
assert len(fetched) == 100
assert fetched[0][2] == (1 << 63) + 7
assert math.isnan(fetched[0][3])
assert fetched[0][4] == b"\\x00\\xff"
assert fetched[0][5].replace(tzinfo=datetime.timezone.utc) == dt_utc
assert fetched[0][6] == '{"k": 1}'
assert fetched[0][7] == ["a", "b"]
assert fetched[0][8] == [[1, 2], [3]]
assert fetched[1][1] is None and math.isinf(fetched[1][3]) and fetched[1][3] > 0
assert fetched[2][3] < 0 and math.isinf(fetched[2][3])
assert fetched[2][4] == b"" and fetched[2][6] == "[]" and fetched[2][7] == []
wh.close_on_exit()
"""
    res = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        env=_local_duckdb_subprocess_env(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"


def test_read_values_small_batch_no_seed_no_arrow_pandas(tmp_path):
    """read_values with 100 rows inserts directly without creating a seed
    dataset/UDF or importing pyarrow/pandas, preserving full schema/output parity."""
    code = """
import importlib.util, sys
import datachain as dc

has_saas_plugin = importlib.util.find_spec("datachain_saas") is not None

class Point(dc.DataModel):
    x: int
    y: int

# 1. 100 scalar + list rows
c1 = dc.read_values(
    id=list(range(100)),
    name=[f"n{i}" for i in range(100)],
    tags=[[f"t{i}"] for i in range(100)],
    opt=[None if i % 10 == 0 else i * 0.5 for i in range(100)],
).save("vals_100")
if not has_saas_plugin:
    assert "pyarrow" not in sys.modules, "pyarrow imported by read_values!"
assert "pandas" not in sys.modules, "pandas imported by read_values!"
assert c1.count() == 100
rows = c1.order_by("id").to_list("id", "name", "tags", "opt")
assert rows[0] == (0, "n0", ["t0"], None)
assert rows[99] == (99, "n99", ["t99"], 49.5)

# Verify no seed temp dataset or udf_ tables exist
tables = c1.session.catalog.warehouse.db.list_tables()
assert not any(t.startswith("udf_") for t in tables), f"unexpected udf table: {tables}"

# 2. DataModel + column nesting + empty input parity
c2 = dc.read_values(pt=[Point(x=1, y=2), Point(x=3, y=4)])
assert c2.to_list("pt.x", "pt.y") == [(1, 2), (3, 4)]

c3 = dc.read_values(a=[1, 2], b=[True, False], column="row")
assert c3.to_list("row.a", "row.b") == [(1, True), (2, False)]

c4 = dc.read_values(empty=[])
assert c4.count() == 0
if not has_saas_plugin:
    assert "pyarrow" not in sys.modules
assert "pandas" not in sys.modules
"""
    res = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        env=_local_duckdb_subprocess_env(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"


def test_lazy_spill_dir_created_on_write_and_cleaned_on_close(tmp_path):
    """Spill dir is not created on metadata/read-only open, IS created on
    COPY/write, and is removed on close_on_exit()."""
    tmp_dir = tmp_path / "spill_tmp"
    w = DuckDBWarehouse(
        datasets_dir=str(tmp_path / "ds"),
        checkpoints_dir=str(tmp_path / "cp"),
        temp_dir=str(tmp_dir),
    )
    try:
        # Simple open + metadata queries do NOT create spill dir or default to '.tmp'
        w.db._ensure_open()
        (tmp_setting,) = w.db.conn.execute(
            "SELECT current_setting('temp_directory')"
        ).fetchone()
        assert tmp_setting == ""
        assert w.db.has_table("nonexistent") is False
        assert w.db.list_tables("ds_%") == []
        assert w.db._root._root_temp_dir is None
        assert not tmp_dir.exists()

        # Writing a managed Parquet table (COPY) triggers lazy spill dir creation
        tbl = w.create_dataset_rows_table("tmp_src", columns=[sa.Column("x", Int64())])
        w.insert_block(tbl, ["sys__id", "x"], [(1, 10), (2, 20)])
        w.rename_table(tbl, "ds_v_1")
        spill = w.db._root._root_temp_dir
        assert spill is not None and os.path.isdir(spill)
        assert spill.startswith(str(tmp_dir))
    finally:
        w.close_on_exit()

    assert w.db._root._root_temp_dir is None
    assert not os.path.exists(spill)


def test_read_query_spills_to_disk_under_low_memory_limit(tmp_path, monkeypatch):
    """Read queries (dataset_rows_select / execute) lazily initialize the spill
    dir so large sorts under a low DATACHAIN_DUCKDB_MEMORY_LIMIT spill to disk
    instead of raising OutOfMemoryException, and clean up the spill dir on close."""
    import duckdb

    from datachain.data_storage import duckdb as ddb

    n = 500_000
    src_pq = tmp_path / "src_spill.parquet"
    with duckdb.connect(":memory:") as gen:
        gen.execute(
            f"COPY ("  # noqa: S608
            f"  SELECT {n} - i AS k, "
            f"    i * 2 AS c1, i * 3 AS c2, i * 5 AS c3, i * 7 AS c4, "
            f"    i * 11 AS c5, i * 13 AS c6, i * 17 AS c7, i * 19 AS c8 "
            f"  FROM range({n}) t(i)"
            f") TO '{src_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)"
        )

    _, _, c1, s1 = _make_duckdb_session(tmp_path)
    try:
        dc.read_parquet(str(src_pq), session=s1).save("spill_sort_ds")
    finally:
        s1._close()
        c1.close()

    monkeypatch.setenv(ddb._DUCKDB_MEMORY_LIMIT_ENV, "32MB")
    cols = ("k", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8")

    # 1. Fresh read session: order_by(...).to_iter(...) via dataset_rows_select()
    spill_read_dir = tmp_path / "spill_read"
    w2 = DuckDBWarehouse(
        datasets_dir=str(tmp_path / "datasets"),
        checkpoints_dir=str(tmp_path / "checkpoints"),
        temp_dir=str(spill_read_dir),
    )
    c2 = Catalog(SQLiteMetastore(db_file=str(tmp_path / "meta.db")), w2)
    s2 = Session("DuckSpillRead", catalog=c2)
    try:
        # Metadata probes + config must still stay lazy and NOT create spill dir
        w2.db._ensure_open()
        w2.db.conn.execute("SET threads = 1")
        assert not w2.db.has_table("nonexistent") and w2.db.list_tables("ds_%")
        assert w2.db._root._root_temp_dir is None and not spill_read_dir.exists()

        it = dc.read_dataset("spill_sort_ds", session=s2).order_by("k").to_iter(*cols)
        first_k = last_k = next(it)[0]
        count = 1
        for row in it:
            last_k = row[0]
            count += 1
        assert (count, first_k, last_k) == (n, 1, n)

        spill_read = w2.db._root._root_temp_dir
        assert spill_read and os.path.isdir(spill_read)
        assert spill_read.startswith(str(spill_read_dir))
    finally:
        s2._close()
        c2.close()
    assert w2.db._root._root_temp_dir is None and not os.path.exists(spill_read)

    # 2. Fresh warehouse: direct db.execute() read query also spills and cleans up
    spill_exec_dir = tmp_path / "spill_exec"
    w3 = DuckDBWarehouse(
        datasets_dir=str(tmp_path / "datasets"),
        checkpoints_dir=str(tmp_path / "checkpoints"),
        temp_dir=str(spill_exec_dir),
    )
    try:
        w3.db._ensure_open()
        w3.db.conn.execute("SET threads = 1")
        ds_tables = w3.db.list_tables("ds_%")
        assert len(ds_tables) == 1
        assert w3.db._root._root_temp_dir is None and not spill_exec_dir.exists()

        tbl = w3.get_table(ds_tables[0])
        sorted_sub = (
            sa.select(*(tbl.c[col] for col in cols)).order_by(tbl.c.k).subquery()
        )
        assert list(
            w3.db.execute(sa.select(sa.func.count()).select_from(sorted_sub))
        ) == [(n,)]

        spill_exec = w3.db._root._root_temp_dir
        assert spill_exec and os.path.isdir(spill_exec)
        assert spill_exec.startswith(str(spill_exec_dir))
    finally:
        w3.close_on_exit()
    assert w3.db._root._root_temp_dir is None and not os.path.exists(spill_exec)


def test_read_values_chunk_hashability_and_validation(tmp_path):
    from datachain.lib.udf import UdfError
    from datachain.lib.utils import DataChainParamsError

    class Point(dc.DataModel):
        x: int
        y: int

    _, _, c, s = _make_duckdb_session(tmp_path)
    try:
        vals = list(range(40))
        base = dc.read_values(x=vals, session=s)
        assert isinstance(hash(base._query.steps[0]), int)

        c0 = base.chunk(0, 2).to_values("x")
        c1 = base.chunk(1, 2).to_values("x")
        assert c0 and c1
        assert set(c0).isdisjoint(set(c1))
        assert sorted([*c0, *c1]) == vals

        with pytest.raises(UdfError):
            dc.read_values(a=[1], output={"a": Point}, session=s).to_list("a.x")

        with pytest.raises(DataChainParamsError):
            dc.read_values(a=[object()], output={"a": object}, column="row", session=s)
    finally:
        s._close()
        c.close()


def test_insert_block_raw_dict_and_literal_neg_zero_fallback(tmp_path):
    import json as py_json
    import math

    from datachain.data_storage.warehouse.duckdb import _format_literal_rows
    from datachain.sql.types import JSON, Float64

    w = DuckDBWarehouse(in_memory=True)
    try:
        tbl_j = w.create_dataset_rows_table("t_json", columns=[sa.Column("j", JSON())])
        w.insert_block(tbl_j, ["sys__id", "j"], [(1, {"a": 1, "b": "x"})])
        (raw_json,) = next(w.db.execute_str("SELECT j FROM t_json"))
        assert py_json.loads(raw_json) == {"a": 1, "b": "x"}

        w.create_dataset_rows_table("t_float", columns=[sa.Column("f", Float64())])
        lit_rows = _format_literal_rows([(1, -0.0), (2, 0.0)])
        assert lit_rows is not None
        w._insert_with_literals(
            w.db.qualified_table_name("t_float"), ["sys__id", "f"], lit_rows
        )
        rows = list(w.db.execute_str("SELECT sys__id, f FROM t_float ORDER BY sys__id"))
        assert rows[0][1] == 0.0 and math.copysign(1.0, rows[0][1]) < 0
        assert rows[1][1] == 0.0 and math.copysign(1.0, rows[1][1]) > 0

        # Conversion error in literal insert propagates cleanly
        import duckdb

        bad_lit = _format_literal_rows([(3, "not_a_float")])
        assert bad_lit is not None
        with pytest.raises(duckdb.ConversionException):
            w._insert_with_literals(
                w.db.qualified_table_name("t_float"), ["sys__id", "f"], bad_lit
            )
    finally:
        w.close_on_exit()


def test_list_tables_attaches_current_group_when_other_group_attached(tmp_path):
    from types import SimpleNamespace

    from datachain.query.session import Session

    cp_dir = tmp_path / "cp"
    w1 = DuckDBWarehouse(
        datasets_dir=str(tmp_path / "ds"),
        checkpoints_dir=str(cp_dir),
        temp_dir=str(tmp_path / "tmp"),
    )
    prev_job = Session._CURRENT_JOB
    try:
        Session._CURRENT_JOB = SimpleNamespace(id="j1", run_group_id="rg_cur")
        w1.create_udf_table([sa.Column("x", Int64())], name="udf_cur_tbl")
    finally:
        Session._CURRENT_JOB = prev_job
        w1.close_on_exit()

    w2 = DuckDBWarehouse(
        datasets_dir=str(tmp_path / "ds"),
        checkpoints_dir=str(cp_dir),
        temp_dir=str(tmp_path / "tmp"),
    )
    try:
        # Attach another group first, then list_tables under rg_cur
        w2.db.ensure_checkpoint_db("rg_other", create=True)
        Session._CURRENT_JOB = SimpleNamespace(id="j2", run_group_id="rg_cur")
        assert "udf_cur_tbl" in w2.db.list_tables("udf_%")
    finally:
        Session._CURRENT_JOB = prev_job
        w2.close_on_exit()


def test_read_values_cleans_up_temp_tables(tmp_path):
    _, w, c, s = _make_duckdb_session(tmp_path)
    try:
        assert dc.read_values(x=[1, 2, 3], session=s).to_values("x") == [1, 2, 3]
        assert w.get_temp_table_names() == []

        dc.read_values(x=[1, 2, 3], session=s).save("rv_clean")
        assert w.get_temp_table_names() == []

        # to_storage preflight collision check also cleans up temp tables
        src_file = tmp_path / "a.txt"
        src_file.write_text("hi", encoding="utf-8")
        out_dir = tmp_path / "out_storage"
        dc.read_values(
            file=[dc.File(source=tmp_path.as_uri(), path="a.txt")],
            session=s,
        ).to_storage(out_dir.as_uri())
        assert w.get_temp_table_names() == []

        # Direct apply_steps() without cleanup() is still cleaned on session close
        dc.read_values(x=[1, 2], session=s)._query.apply_steps()
        assert len(w.get_temp_table_names()) == 1
        s._close()
        assert w.get_temp_table_names() == []
    finally:
        s._close()
        c.close()
