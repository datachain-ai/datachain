import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta, timezone

import pandas as pd
import pytest

import datachain as dc
from datachain.data_storage import JobStatus
from datachain.data_storage.warehouse.duckdb import (
    DuckDBWarehouse,
    _checkpoint_db_path,
)
from datachain.lib.file import File, TextFile
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.utils import DataChainColumnError
from tests.utils import reset_session_job_state


def _checkpoint_files(cp_dir: str) -> list[str]:
    if not os.path.isdir(cp_dir):
        return []
    return [fn for fn in os.listdir(cp_dir) if fn.endswith((".duckdb", ".wal", ".tmp"))]


def _local_duckdb_env() -> dict[str, str]:
    """Return a clean subprocess env forcing local DuckDB + SQLite metastore."""
    skip_prefixes = (
        "DATACHAIN_WAREHOUSE",
        "DATACHAIN_METASTORE",
        "DATACHAIN_CH_",
        "DATACHAIN_PG_",
        "DATACHAIN_STUDIO",
        "DATACHAIN_JOB_ID",
        "DATACHAIN_DIR",
    )
    return {k: v for k, v in os.environ.items() if not k.startswith(skip_prefixes)}


def test_completed_udf_job_cleans_up_checkpoint_db(tmp_path):
    """Completed UDF script leaves no stale .duckdb checkpoint files on disk,
    while preserving dataset-save checkpoints for unmodified reruns."""
    setup_script = tmp_path / "setup_src.py"
    setup_script.write_text(
        "import datachain as dc\ndc.read_values(num=list(range(20))).save('src')\n"
    )
    script = tmp_path / "run_job.py"
    marker = tmp_path / "udf_calls.txt"
    script.write_text(
        "import datachain as dc\n"
        f"MARKER = {str(marker)!r}\n"
        "def mapper(num: int) -> str:\n"
        "    with open(MARKER, 'a') as f:\n"
        "        f.write(f'{num}\\n')\n"
        "    return f'val_{num}'\n"
        "dc.read_dataset('src').map(out=mapper, output=str).save('dst')\n"
    )
    env = _local_duckdb_env()
    subprocess.run(  # noqa: S603
        [sys.executable, str(setup_script)],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    # First run: executes UDF, saves dataset, finalizes job on exit -> cleans .duckdb
    res1 = subprocess.run(  # noqa: S603
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res1.returncode == 0, res1.stderr
    assert "Exception ignored in atexit callback" not in res1.stderr

    cp_dir = str(tmp_path / ".datachain" / "checkpoints")
    assert _checkpoint_files(cp_dir) == []
    assert len(marker.read_text().splitlines()) == 20

    # Second run (unmodified): dataset-save checkpoint is still active -> skips UDF
    marker.unlink()
    res2 = subprocess.run(  # noqa: S603
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res2.returncode == 0, res2.stderr
    assert not marker.exists()
    assert _checkpoint_files(cp_dir) == []


def test_failed_udf_job_preserves_checkpoint_db_and_resumes(tmp_path):
    """A failed UDF job keeps its checkpoint .duckdb on disk and resumes on retry."""
    script = tmp_path / "run_fail_resume.py"
    flag = tmp_path / "should_fail"
    calls = tmp_path / "calls.txt"
    flag.write_text("1")
    script.write_text(
        "import os\n"
        "import datachain as dc\n"
        f"FLAG = {str(flag)!r}\n"
        f"CALLS = {str(calls)!r}\n"
        "def mapper(num: int) -> int:\n"
        "    if num == 5 and os.path.exists(FLAG):\n"
        "        raise RuntimeError('boom')\n"
        "    with open(CALLS, 'a') as f:\n"
        "        f.write(f'{num}\\n')\n"
        "    return num * 10\n"
        "dc.read_values(num=list(range(10))).save('src')\n"
        "dc.read_dataset('src').settings(batch_size=1)"
        ".map(out=mapper, output=int).save('dst')\n"
    )
    env = _local_duckdb_env()

    res1 = subprocess.run(  # noqa: S603
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res1.returncode != 0
    cp_dir = str(tmp_path / ".datachain" / "checkpoints")
    assert any(fn.endswith(".duckdb") for fn in _checkpoint_files(cp_dir))

    # Retry succeeds and cleans up checkpoint .duckdb upon completion
    flag.unlink()
    res2 = subprocess.run(  # noqa: S603
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res2.returncode == 0, res2.stderr
    assert _checkpoint_files(cp_dir) == []


def test_completed_job_skips_cleanup_when_run_group_has_active_job(test_session):
    """Concurrent active job in the same run_group_id prevents checkpoint deletion."""
    catalog = test_session.catalog
    if not isinstance(catalog.warehouse, DuckDBWarehouse):
        pytest.skip("DuckDB-specific checkpoint test")
    cp_dir = catalog.warehouse.db.checkpoints_dir
    if cp_dir is None:
        pytest.skip("Requires persistent checkpoint directory")

    reset_session_job_state()
    dc.read_values(num=[1, 2, 3], session=test_session).save("src_conc")
    dc.read_dataset("src_conc", session=test_session).map(
        doubled=lambda num: num * 2, output=int
    ).save("dst_conc")
    job1 = test_session.get_or_create_job()
    rg = job1.run_group_id or job1.id
    cp_path = _checkpoint_db_path(cp_dir, rg)
    assert os.path.exists(cp_path)

    # Simulate another active RUNNING job in the same run group
    job2_id = catalog.metastore.create_job(
        "concurrent-peer",
        "",
        status=JobStatus.RUNNING,
        run_group_id=rg,
    )
    catalog.metastore.set_job_status(job1.id, JobStatus.COMPLETE)
    cleaned = catalog.cleanup_completed_job_checkpoints(job1)
    assert cleaned == 0
    assert os.path.exists(cp_path)

    # Once peer finishes, cleanup removes the checkpoint .duckdb file
    catalog.metastore.set_job_status(job2_id, JobStatus.COMPLETE)
    catalog.cleanup_completed_job_checkpoints(job1)
    assert not os.path.exists(cp_path)


@pytest.mark.parametrize(
    ("with_save", "ttl_seconds"),
    [
        (False, 3600),
        (True, 0),
    ],
)
def test_completed_job_cleanup_crash_after_before_drop_still_collectable(
    test_session, monkeypatch, with_save, ttl_seconds
):
    """If cleanup crashes after before_drop marks checkpoints EXPIRED and before
    dropping tables, cleanup_checkpoints still deletes the .duckdb under both
    non-zero TTL (no remaining active checkpoints) and zero TTL."""
    from datachain.checkpoint import CheckpointStatus

    catalog = test_session.catalog
    if not isinstance(catalog.warehouse, DuckDBWarehouse):
        pytest.skip("DuckDB-specific checkpoint test")
    cp_dir = catalog.warehouse.db.checkpoints_dir
    if cp_dir is None:
        pytest.skip("Requires persistent checkpoint directory")

    reset_session_job_state()
    if with_save:
        dc.read_values(num=[1, 2, 3], session=test_session).save("src_crash")
        dc.read_dataset("src_crash", session=test_session).map(
            doubled=lambda num: num * 2, output=int
        ).save("dst_crash")
    else:
        dc.read_values(num=[1, 2, 3], session=test_session).map(
            doubled=lambda num: num * 2, output=int
        ).to_list()
    job = test_session.get_or_create_job()
    rg = job.run_group_id or job.id
    cp_path = _checkpoint_db_path(cp_dir, rg)
    assert os.path.exists(cp_path)

    catalog.metastore.set_job_status(job.id, JobStatus.COMPLETE)

    orig_update = catalog.metastore.update_checkpoints

    def _crash_after_before_drop(ids, **kwargs):
        orig_update(ids, **kwargs)
        raise RuntimeError("simulated crash after before_drop")

    monkeypatch.setattr(
        catalog.metastore, "update_checkpoints", _crash_after_before_drop
    )
    with pytest.raises(RuntimeError, match="simulated crash after before_drop"):
        catalog.cleanup_completed_job_checkpoints(job)
    monkeypatch.undo()

    # File still exists and checkpoints are EXPIRED (not DELETED).
    assert os.path.exists(cp_path)
    expired = list(
        catalog.metastore.list_checkpoints(
            job_ids=[job.id], status=CheckpointStatus.EXPIRED
        )
    )
    assert expired

    # TTL cleanup collects EXPIRED checkpoints and deletes the .duckdb file.
    removed = catalog.cleanup_checkpoints(ttl_seconds=ttl_seconds)
    assert removed >= len(expired)
    assert not os.path.exists(cp_path)


def test_local_listing_multi_uri_and_to_objects(tmp_path, test_session):
    """Multi-URI local listing emits FileRows directly and to_objects() constructs
    valid File/TextFile instances without Pydantic validation overhead."""
    d1 = tmp_path / "a"
    d2 = tmp_path / "b"
    d1.mkdir()
    d2.mkdir()
    (d1 / "one.txt").write_text("hello")
    (d2 / "two.txt").write_text("world")

    rows = dc.list_storage([str(d1), str(d2)], session=test_session).to_list()
    assert sorted(r.path for r in rows) == ["one.txt", "two.txt"]

    objs = dc.list_storage(str(d1), session=test_session).to_objects(type="text")
    assert len(objs) == 1
    assert isinstance(objs[0], TextFile)
    assert isinstance(objs[0], File)
    assert objs[0].path == "one.txt"
    assert objs[0].read() == "hello"
    assert objs[0].model_dump()["path"] == "one.txt"


def test_read_values_and_pandas_zero_copy_save(test_session, monkeypatch):
    """Unmodified read_values()/read_pandas().save() stages via hardlink/copy
    without re-compressing and keeps the source chain readable and re-saveable."""
    warehouse = test_session.catalog.warehouse
    if not isinstance(warehouse, DuckDBWarehouse) or warehouse.db.datasets_dir is None:
        pytest.skip("Requires persistent DuckDBWarehouse")

    called = []
    orig = warehouse.stage_dataset_from_parquet

    def spy(src_pq: str) -> str:
        called.append(src_pq)
        return orig(src_pq)

    monkeypatch.setattr(warehouse, "stage_dataset_from_parquet", spy)

    chain = dc.read_values(
        id=list(range(1000)),
        val=[f"item_{i}" for i in range(1000)],
        session=test_session,
    )
    ds1 = chain.save("rv_first")
    ds2 = chain.save("rv_second")
    assert len(called) == 2
    assert chain.count() == 1000
    assert ds1.to_list("id", "val") == ds2.to_list("id", "val")

    df = pd.DataFrame({"x": [1, 2, 3], "y": ["a", "b", "c"]})
    ds_pd = dc.read_pandas(df, session=test_session).save("rp_saved")
    assert len(called) == 3
    assert ds_pd.to_list("x", "y") == [(1, "a"), (2, "b"), (3, "c")]


def test_duckdb_datetime_codec_fast_path_and_normalization(test_session):
    """UTC datetimes pass through RowCodec.encode without copying the row tuple,
    while naive and offset-aware datetimes are still normalized to UTC."""
    warehouse = test_session.catalog.warehouse
    if not isinstance(warehouse, DuckDBWarehouse):
        pytest.skip("DuckDB-specific codec test")

    import sqlalchemy as sa

    from datachain.sql import types as dc_types

    codec = warehouse.row_codec(
        [sa.Column("id", dc_types.Int64()), sa.Column("ts", dc_types.DateTime())]
    )
    utc_dt = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    row = (42, utc_dt)
    assert codec.encode(row) is row

    naive_dt = datetime(2026, 1, 2, 3, 4, 5)
    assert codec.encode((1, naive_dt)) == (1, utc_dt)

    plus2 = timezone(timedelta(hours=2))
    offset_dt = datetime(2026, 1, 2, 5, 4, 5, tzinfo=plus2)
    assert codec.encode((2, offset_dt)) == (2, utc_dt)


def test_wide_table_slice_and_signal_schema_or(test_session):
    """Wide table slicing works cleanly and SignalSchema.__or__ enforces root
    conflict checks in O(N)."""
    cols = {
        f"col_{i:02d}": list(range(20)) if i % 2 == 0 else [f"v_{j}" for j in range(20)]
        for i in range(85)
    }
    ds = dc.read_values(**cols, session=test_session).save("wide85_test")

    all_rows = ds.limit(5).offset(3).to_list()
    assert len(all_rows) == 5
    assert all_rows[0][0] == 3
    assert all_rows[0][1] == "v_3"

    narrow_rows = ds.select("col_00", "col_01", "col_84").limit(5).offset(3).to_list()
    assert narrow_rows == [(i, f"v_{i}", i) for i in range(3, 8)]

    # SignalSchema.__or__ still rejects conflicting roots and types
    s1 = SignalSchema({"a": int, "b": str})
    s2 = SignalSchema({"c": float})
    merged = s1 | s2
    assert set(merged.values) == {"a", "b", "c"}
    with pytest.raises(DataChainColumnError):
        _ = s1 | SignalSchema({"a": str})
    with pytest.raises(DataChainColumnError):
        _ = SignalSchema({"a.x": int}) | SignalSchema({"a.y": int})


def test_sql_select_preserves_limit_offset_and_where_label_semantics(test_session):
    """SQLSelect fast path must not bypass LIMIT/OFFSET or WHERE on computed labels."""
    base = dc.read_values(a=[1, 2, 3, 4], b=[10, 20, 30, 40], session=test_session)

    assert base.limit(2).select("a").filter(dc.C("a") > 2).to_values("a") == []
    assert len(base.limit(2).select("a").limit(5).to_values("a")) == 2
    assert base.offset(2).select("a").filter(dc.C("a") <= 2).to_values("a") == []

    # Computed Label referenced in WHERE must not cause a Binder Error when dropped
    q = base._query.clone(new_table=False)
    q = q.select("a", "b", x=dc.C("a") + 1).filter(dc.C("x") > 2).select("a")
    assert sorted(r[0] for r in q.db_results()) == [2, 3, 4]

    # Shadowed Label followed by select("a") + filter must filter on the computed label
    q_shadow = base._query.clone(new_table=False)
    q_shadow = q_shadow.select(a=dc.C("a") + 10).select("a").filter(dc.C("a") > 12)
    assert sorted(r[0] for r in q_shadow.db_results()) == [13, 14]


def test_chunked_env_does_not_hardlink_unchunked_parquet(test_session, monkeypatch):
    """DATACHAIN_QUERY_CHUNK_INDEX/TOTAL must bypass unmodified Parquet hardlink."""
    warehouse = test_session.catalog.warehouse
    if not isinstance(warehouse, DuckDBWarehouse) or warehouse.db.datasets_dir is None:
        pytest.skip("Requires persistent DuckDBWarehouse")

    called = []
    orig = warehouse.stage_dataset_from_parquet

    def spy(src_pq: str) -> str:
        called.append(src_pq)
        return orig(src_pq)

    monkeypatch.setattr(warehouse, "stage_dataset_from_parquet", spy)
    src = dc.read_values(id=list(range(20)), session=test_session).save("chunk_src")
    called.clear()

    monkeypatch.setenv("DATACHAIN_QUERY_CHUNK_INDEX", "0")
    monkeypatch.setenv("DATACHAIN_QUERY_CHUNK_TOTAL", "2")
    chunked = dc.read_dataset(src.name, session=test_session).save("chunk_dst")
    assert called == []
    assert chunked.count() < 20


def test_cleanup_completed_job_checkpoints_toctou_preserves_peer(
    test_session, monkeypatch
):
    """A peer job starting between initial check and cleanup keeps its checkpoints."""
    catalog = test_session.catalog
    if not isinstance(catalog.warehouse, DuckDBWarehouse):
        pytest.skip("DuckDB-specific checkpoint test")
    cp_dir = catalog.warehouse.db.checkpoints_dir
    if cp_dir is None:
        pytest.skip("Requires persistent checkpoint directory")

    reset_session_job_state()
    dc.read_values(num=[1, 2, 3], session=test_session).save("src_toctou")
    dc.read_dataset("src_toctou", session=test_session).map(
        doubled=lambda num: num * 2, output=int
    ).save("dst_toctou")
    job1 = test_session.get_or_create_job()
    rg = job1.run_group_id or job1.id
    cp_path = _checkpoint_db_path(cp_dir, rg)
    assert os.path.exists(cp_path)
    catalog.metastore.set_job_status(job1.id, JobStatus.COMPLETE)

    # Inject a RUNNING peer job right when list_job_ids_by_run_group is called
    # (simulating a peer starting after the first has_active_jobs_in_run_group check).
    orig_list = catalog.metastore.list_job_ids_by_run_group
    peer_id: str | None = None

    def _inject_peer(run_group_id: str) -> list[str]:
        nonlocal peer_id
        if peer_id is None:
            peer_id = catalog.metastore.create_job(
                "late-peer",
                "",
                status=JobStatus.RUNNING,
                run_group_id=run_group_id,
            )
            catalog.metastore.get_or_create_checkpoint(peer_id, "peer_hash")
        return orig_list(run_group_id)

    monkeypatch.setattr(catalog.metastore, "list_job_ids_by_run_group", _inject_peer)
    cleaned = catalog.cleanup_completed_job_checkpoints(job1)
    assert cleaned == 0
    assert os.path.exists(cp_path)
    assert peer_id is not None
    from datachain.checkpoint import CheckpointStatus

    peer_cps = list(catalog.metastore.list_checkpoints(job_ids=[peer_id]))
    assert len(peer_cps) == 1
    assert peer_cps[0].status == CheckpointStatus.ACTIVE


def test_file_from_row_runs_validators_on_custom_subclass(test_session):
    """Custom 10-field File subclasses and invalid fields do not bypass Pydantic."""
    from pydantic import ValidationError, model_validator

    from datachain.lib.listing import FileRow

    validated_paths: list[str] = []

    class CustomFile(File):
        @model_validator(mode="after")
        def _record_and_check(self) -> "CustomFile":
            validated_paths.append(self.path)
            if self.path == "forbidden.txt":
                raise ValueError("forbidden path")
            return self

    row = FileRow(
        source="file:///",
        path="ok.txt",
        size=1,
        version="",
        etag="",
        is_latest=True,
        last_modified=datetime(2026, 1, 1, tzinfo=UTC),
        location=None,
        md5="",
        is_deleted=False,
    )
    f = CustomFile._from_row(row, test_session.catalog)
    assert isinstance(f, CustomFile)
    assert validated_paths == ["ok.txt"]

    bad_row = row._replace(path="forbidden.txt")
    with pytest.raises(ValidationError, match="forbidden path"):
        CustomFile._from_row(bad_row, test_session.catalog)

    # Built-in File also validates string location and bad source scheme via Pydantic
    str_loc_row = row._replace(location='[{"vtype": "tar"}]')
    f_loc = File._from_row(str_loc_row, test_session.catalog)
    assert f_loc.location == [{"vtype": "tar"}]

    bad_src_row = row._replace(source="no-scheme")
    with pytest.raises(ValidationError, match="URI scheme"):
        File._from_row(bad_src_row, test_session.catalog)


def test_cleanup_run_group_checkpoints_scoped_to_alias_and_no_orphan_scan(
    test_session, monkeypatch
):
    """cleanup_run_group_checkpoints scopes drops to the target checkpoint DB
    (never touching 'memory' tables) and does not call cleanup_orphan_files()."""
    catalog = test_session.catalog
    warehouse = catalog.warehouse
    if not isinstance(warehouse, DuckDBWarehouse):
        pytest.skip("DuckDB-specific checkpoint test")
    if warehouse.db.checkpoints_dir is None:
        pytest.skip("Requires persistent checkpoint directory")

    reset_session_job_state()
    dc.read_values(num=[1, 2], session=test_session).save("src_scoped")
    dc.read_dataset("src_scoped", session=test_session).map(
        doubled=lambda num: num * 2, output=int
    ).save("dst_scoped")
    job = test_session.get_or_create_job()

    # Create a table in 'memory' with a tmp_ name; cleanup must not drop it.
    warehouse.db._ensure_open()
    warehouse.db.conn.execute("CREATE TABLE memory.main.tmp_keep_me (x INT)")

    orphan_calls = 0

    def _spy_orphans(*args, **kwargs):
        nonlocal orphan_calls
        orphan_calls += 1
        return 0

    monkeypatch.setattr(warehouse.db, "cleanup_orphan_files", _spy_orphans)
    catalog.metastore.set_job_status(job.id, JobStatus.COMPLETE)
    catalog.cleanup_completed_job_checkpoints(job)

    assert orphan_calls == 0
    rows = warehouse.db._tables_query(
        "table_name",
        " AND database_name = 'memory' AND table_name = 'tmp_keep_me'",
    )
    assert len(rows) == 1
    warehouse.db.conn.execute("DROP TABLE IF EXISTS memory.main.tmp_keep_me")


def test_sql_select_preserves_subquery_when_column_quote_is_false():
    """SQLSelect.apply_sql_clause does not bypass subquery wrapping when a
    selected ColumnClause has quote=False."""
    import sqlalchemy as sa

    from datachain.query.dataset import SQLSelect

    tbl = sa.Table(
        "t",
        sa.MetaData(),
        sa.Column("a", sa.Integer, quote=False),
        sa.Column("b", sa.Integer),
    )
    q = sa.select(tbl.c.a, tbl.c.b).select_from(tbl)

    res = SQLSelect(("a",)).apply_sql_clause(q)
    # Must wrap in a subquery rather than mutating via with_only_columns.
    assert any(isinstance(f, sa.Subquery) for f in res.get_final_froms())
