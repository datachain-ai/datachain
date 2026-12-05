import gc
import os
import re
import sqlite3
from weakref import ref

import pytest

import datachain as dc
from datachain.catalog import Catalog, get_catalog
from datachain.data_storage import JobQueryType, JobStatus, sqlite
from datachain.data_storage.sqlite import SQLiteMetastore, SQLiteWarehouse
from datachain.dataset import SESSION_DATASET_PREFIX, DatasetStatus
from datachain.error import DataChainError, DatasetNotFoundError, TableMissingError
from datachain.query import DatasetQuery
from datachain.query.session import Session
from tests.utils import skip_if_not_sqlite


@pytest.fixture
def project(catalog):
    return catalog.metastore.create_project("dev", "animals")


def _fqn(project, name):
    return f"{project.namespace.name}.{project.name}.{name}"


def test_ephemeral_dataset_naming(catalog, project):
    session_name = "qwer45"

    with pytest.raises(ValueError):
        Session("wrong-ds_name", catalog=catalog)

    with Session(session_name, catalog=catalog) as session:
        fqn = _fqn(project, "my_test_ds12")
        dc.read_values(name=["a"], session=session).save(fqn)
        tmp_name = session.generate_temp_dataset_name()
        ds_tmp = dc.read_dataset(fqn, session=session).save(tmp_name)
        session_uuid = f"[0-9a-fA-F]{{{Session.SESSION_UUID_LEN}}}"
        table_uuid = f"[0-9a-fA-F]{{{Session.TEMP_TABLE_UUID_LEN}}}"

        name_prefix = f"{SESSION_DATASET_PREFIX}{session_name}"
        pattern = rf"^{name_prefix}_{session_uuid}_{table_uuid}$"

        assert re.match(pattern, ds_tmp.name) is not None


def test_global_session_naming(catalog, project):
    session_uuid = f"[0-9a-fA-F]{{{Session.SESSION_UUID_LEN}}}"
    table_uuid = f"[0-9a-fA-F]{{{Session.TEMP_TABLE_UUID_LEN}}}"

    fqn = _fqn(project, "qwsd")
    global_session = Session.get(catalog=catalog)
    dc.read_values(name=["a"], session=global_session).save(fqn)
    tmp_name = global_session.generate_temp_dataset_name()
    ds_tmp = dc.read_dataset(fqn, session=global_session).save(tmp_name)
    global_prefix = f"{SESSION_DATASET_PREFIX}{Session.GLOBAL_SESSION_NAME}"
    pattern = rf"^{global_prefix}_{session_uuid}_{table_uuid}$"
    assert re.match(pattern, ds_tmp.name) is not None


def test_session_empty_name(catalog):
    with Session("", catalog=catalog) as session:
        name = session.name
    assert name.startswith(Session.GLOBAL_SESSION_NAME + "_")


@pytest.mark.parametrize(
    "name,is_temp",
    (
        ("session_global_456b5d_0cda3b", True),
        ("session_TestSession_456b5d_0cda3b", True),
        ("cats", False),
    ),
)
def test_is_temp_dataset(name, is_temp):
    assert Session.is_temp_dataset(name) is is_temp


def test_ephemeral_dataset_lifecycle(catalog, project):
    session_name = "asd3d4"
    with Session(session_name, catalog=catalog) as session:
        fqn = _fqn(project, "my_test_ds12")
        dc.read_values(name=["a"], session=session).save(fqn)
        tmp_name = session.generate_temp_dataset_name()
        ds_tmp = dc.read_dataset(fqn, session=session).save(tmp_name)

        assert ds_tmp.name != "my_test_ds12"
        assert ds_tmp.name is not None
        assert ds_tmp.name.startswith(SESSION_DATASET_PREFIX)
        assert session_name in ds_tmp.name

        ds = catalog.get_dataset(ds_tmp.name)
        assert ds is not None

    with pytest.raises(DatasetNotFoundError):
        catalog.get_dataset(ds_tmp.name)


def test_session_datasets_not_in_ls_datasets(catalog, project):
    session_name = "testls"
    with Session(session_name, catalog=catalog) as session:
        # Create a regular dataset
        fqn = _fqn(project, "regular_dataset")
        dc.read_values(num=[1, 2, 3], session=session).save(fqn)

        # Create a temp dataset by re-saving the regular one
        tmp_name = session.generate_temp_dataset_name()
        ds_tmp = dc.read_dataset(fqn, session=session).save(tmp_name)

        datasets = list(catalog.ls_datasets())
        dataset_names = [d.name for d in datasets]

        assert "regular_dataset" in dataset_names

        assert ds_tmp.name not in dataset_names
        assert all(not Session.is_temp_dataset(name) for name in dataset_names)


def test_cleanup_temp_datasets_all_states(catalog, project):
    session_name = "testcleanup"
    with Session(session_name, catalog=catalog) as session:
        fqn = _fqn(project, "test_dataset")
        dc.read_values(name=["a"], session=session).save(fqn)

        # Create temp datasets in different states

        # 1. CREATED state (default after save — mark it back to CREATED)
        ds_created = dc.read_dataset(fqn, session=session).save(
            session.generate_temp_dataset_name()
        )
        ds_created_record = catalog.get_dataset(ds_created.name, versions=["1.0.0"])
        catalog.metastore.update_dataset_status(
            ds_created_record, DatasetStatus.CREATED, version="1.0.0"
        )

        # 2. COMPLETE state (save already marks COMPLETE)
        ds_complete = dc.read_dataset(fqn, session=session).save(
            session.generate_temp_dataset_name()
        )

        # 3. FAILED state
        ds_failed = dc.read_dataset(fqn, session=session).save(
            session.generate_temp_dataset_name()
        )
        ds_failed_record = catalog.get_dataset(ds_failed.name, versions=["1.0.0"])
        catalog.metastore.update_dataset_status(
            ds_failed_record, DatasetStatus.FAILED, version="1.0.0"
        )

        # Verify all three exist before cleanup
        assert catalog.get_dataset(ds_created.name, include_incomplete=True)
        assert catalog.get_dataset(ds_complete.name, include_incomplete=True)
        assert catalog.get_dataset(ds_failed.name, include_incomplete=True)

    # After session exit, all temp datasets should be cleaned up
    for temp_name in [ds_created.name, ds_complete.name, ds_failed.name]:
        with pytest.raises(DatasetNotFoundError):
            catalog.get_dataset(temp_name, include_incomplete=True)


def test_get_in_memory_returns_one_shared_session_apart_from_default(tmp_dir):
    session = Session.get(in_memory=True)
    default = Session.get()
    assert session.catalog.in_memory
    assert not default.catalog.in_memory
    assert Session.get(in_memory=True) is session


def test_get_inside_in_memory_session_stays_in_memory():
    with Session("mem", in_memory=True) as active:
        assert Session.get(in_memory=True) is active
    assert active not in Session.SESSION_CONTEXTS


def test_get_with_config_as_third_positional_argument_raises():
    with pytest.raises(TypeError):
        Session.get(None, None, {"anon": True})


@pytest.mark.parametrize("in_memory", [False, True], ids=["global", "in-memory"])
def test_enter_shared_session_raises_and_keeps_its_data(tmp_dir, in_memory):
    chain = dc.read_values(x=[1, 2], in_memory=in_memory)

    with pytest.raises(RuntimeError, match="Cannot enter"), chain.session:
        pass

    assert chain.to_values("x") == [1, 2]


def test_enter_active_session_again_raises_and_keeps_its_data(test_session):
    chain = dc.read_values(x=[1, 2], session=test_session)

    with pytest.raises(RuntimeError, match="Cannot enter"), test_session:
        pass

    assert Session.active() is test_session
    assert chain.to_values("x") == [1, 2]


in_memory_catalog_session = pytest.mark.parametrize(
    "session_of",
    [
        lambda catalog: catalog.session,
        lambda catalog: DatasetQuery(catalog=catalog).session,
    ],
    ids=["catalog-session", "dataset-query"],
)


@in_memory_catalog_session
def test_save_through_in_memory_catalog_as_first_call_writes_no_database(
    tmp_dir, session_of
):
    with get_catalog(in_memory=True) as scratch:
        dc.read_values(x=[1], session=session_of(scratch)).save("scratch")

        assert scratch.get_dataset("scratch")
        assert not (tmp_dir / ".datachain" / "db").exists()


@in_memory_catalog_session
def test_default_session_after_in_memory_catalog_session_stays_persistent(
    tmp_dir, session_of
):
    with get_catalog(in_memory=True) as scratch:
        dc.read_values(x=[1], session=session_of(scratch)).save("scratch")

        assert scratch.get_dataset("scratch")
        assert not dc.read_values(x=[2]).session.catalog.in_memory


def test_save_in_new_in_memory_catalog_records_a_job_of_that_catalog(tmp_dir):
    assert not Session.get().catalog.in_memory
    with get_catalog(in_memory=True) as first:
        dc.read_values(x=[1], session=first.session).save("scratch")

    with get_catalog(in_memory=True) as second:
        dc.read_values(x=[2], session=second.session).save("scratch")
        dataset = second.get_dataset("scratch", versions=None)
        job_id = dataset.get_version(dataset.latest_version).job_id

        assert second.metastore.get_job(job_id) is not None


def test_read_values_in_memory_with_persistent_session_raises(test_session):
    with pytest.raises(ValueError, match="can't be used with the persistent session"):
        dc.read_values(x=[1], session=test_session, in_memory=True)


def test_read_storage_in_memory_with_persistent_session_raises(test_session, tmp_dir):
    with pytest.raises(ValueError, match="can't be used with the persistent session"):
        dc.read_storage(tmp_dir.as_uri(), session=test_session, in_memory=True)


def test_read_in_memory_with_in_memory_session_uses_it():
    with Session("mem", in_memory=True) as mem:
        chain = dc.read_values(x=[1], session=mem, in_memory=True)
        assert chain.to_values("x") == [1]
        assert chain.session.catalog is mem.catalog


def test_in_memory_chain_in_studio_job_writes_nothing_to_job_catalog(
    catalog_tmpfile, tmp_path, monkeypatch
):
    job_id = catalog_tmpfile.metastore.create_job(
        "studio-job", "", query_type=JobQueryType.PYTHON, status=JobStatus.RUNNING
    )
    monkeypatch.setenv("DATACHAIN_IS_STUDIO", "True")
    monkeypatch.setenv("DATACHAIN_JOB_ID", job_id)
    monkeypatch.setenv("DATACHAIN__METASTORE", catalog_tmpfile.metastore.serialize())
    monkeypatch.setenv("DATACHAIN__WAREHOUSE", catalog_tmpfile.warehouse.serialize())
    results = tmp_path / "results"
    results.mkdir()
    (results / "a.txt").write_text("a")
    default = Session.get(catalog=catalog_tmpfile)
    assert default.get_or_create_job().id == job_id

    saved = (
        dc.read_storage(results.as_uri(), in_memory=True)
        .map(size=lambda file: file.size, output=int)
        .save("sizes")
    )

    assert saved.to_values("size") == [1]
    in_memory_job = Session.get(in_memory=True).get_job()
    assert in_memory_job is not None
    assert saved.job.id == in_memory_job.id != job_id
    assert default.get_job().id == job_id
    assert catalog_tmpfile.listings() == []
    with pytest.raises(DatasetNotFoundError):
        catalog_tmpfile.get_dataset("sizes")


def test_get_job_returns_none_without_env_or_cached_job(catalog, monkeypatch):
    monkeypatch.delenv("DATACHAIN_JOB_ID", raising=False)
    with Session("testjob", catalog=catalog) as session:
        assert session.get_job() is None


def test_get_job_fetches_from_env_var(catalog, monkeypatch):
    job_id = catalog.metastore.create_job(
        "env-job", "", query_type=JobQueryType.PYTHON, status=JobStatus.RUNNING
    )
    monkeypatch.setenv("DATACHAIN_JOB_ID", job_id)
    with Session("testjob", catalog=catalog) as session:
        job = session.get_job()
        assert job is not None
        assert job.id == job_id
        assert Session._OWNS_JOB is False


def test_get_job_returns_cached_job(catalog, monkeypatch):
    monkeypatch.delenv("DATACHAIN_JOB_ID", raising=False)
    with Session("testjob", catalog=catalog) as session:
        first = session.get_or_create_job()
        second = session.get_job()
        assert second is first


def test_get_job_returns_none_for_missing_env_job(catalog, monkeypatch):
    monkeypatch.setenv("DATACHAIN_JOB_ID", "00000000-0000-0000-0000-000000000000")
    with Session("testjob", catalog=catalog) as session:
        assert session.get_job() is None


def test_get_or_create_job_raises_in_studio_without_env(catalog, monkeypatch):
    monkeypatch.delenv("DATACHAIN_JOB_ID", raising=False)
    monkeypatch.setenv("DATACHAIN_IS_STUDIO", "True")
    with Session("testjob", catalog=catalog) as session:
        with pytest.raises(DataChainError, match="Cannot create job in Studio"):
            session.get_or_create_job()


@pytest.mark.parametrize("catalog_view", [False, True])
def test_reenter_session_cleans_each_temporary_scope(catalog, catalog_view):
    parent = Session("reenter", catalog=catalog)
    session = parent._with_catalog(catalog.copy()) if catalog_view else parent
    for _ in range(2):
        with parent:
            chain = dc.read_values(value=[1], session=session).persist()
            temporary_name = chain.name
            assert catalog.get_dataset(temporary_name)
        with pytest.raises(DatasetNotFoundError):
            catalog.get_dataset(temporary_name)


# db.is_closed is SQLite-specific; other backends have different connection lifetimes.
@skip_if_not_sqlite
def test_session_cleanup_does_not_reopen_closed_sqlite_catalog(catalog):
    with Session("owner", catalog=catalog) as parent:
        dc.read_values(value=[1], session=parent).save("source")
        with Catalog(
            metastore=catalog.metastore.clone(),
            warehouse=catalog.warehouse.clone(),
        ) as borrowed:
            chain = dc.read_dataset("source", session=parent._with_catalog(borrowed))
            assert chain.to_values("value") == [1]
        assert borrowed.metastore.db.is_closed
    assert borrowed.metastore.db.is_closed
    assert borrowed.warehouse.db.is_closed


def test_catalog_view_keeps_cleanup_owner_alive(catalog):
    parent = Session("owner", catalog=catalog)
    view = parent._with_catalog(catalog.copy())
    owner = ref(parent)
    del parent
    gc.collect()
    assert owner() is not None
    with owner():
        chain = dc.read_values(value=[1], session=view).persist()
        temporary_name = chain.name
        assert chain.to_values("value") == [1]
    with pytest.raises(DatasetNotFoundError):
        catalog.get_dataset(temporary_name)


def test_catalog_view_cannot_exit_parent_scope(catalog):
    with Session("owner", catalog=catalog) as parent:
        chain = dc.read_values(value=[1], session=parent).persist()
        view = parent._with_catalog(catalog.copy())
        with pytest.raises(RuntimeError, match="Cannot enter a view"):
            with view:
                pass
        assert Session.get() is parent
        assert chain.to_values("value") == [1]


def _check_closed_catalog_cleanup(catalog, backing):
    with Session("owner", catalog=catalog) as parent:
        parent.get_or_create_job()
        with Catalog(
            metastore=backing.metastore.clone(),
            warehouse=backing.warehouse.clone(),
        ) as borrowed:
            chain = dc.read_values(value=[1], session=borrowed.session).persist()
            temporary_name = chain.name
        assert borrowed.metastore.db.is_closed
        assert borrowed.warehouse.db.is_closed
    assert borrowed.metastore.db.is_closed
    assert borrowed.warehouse.db.is_closed
    with pytest.raises(DatasetNotFoundError):
        backing.get_dataset(temporary_name)


# These tests inspect SQLite connection state after the borrowed catalog exits.
@skip_if_not_sqlite
def test_cleanup_keeps_closed_writing_catalog_closed(catalog):
    _check_closed_catalog_cleanup(catalog, catalog)


@skip_if_not_sqlite
def test_cleanup_removes_temporary_data_from_closed_separate_database(
    catalog, catalog_tmpfile
):
    _check_closed_catalog_cleanup(catalog, catalog_tmpfile)


@skip_if_not_sqlite
def test_session_cleanup_tolerates_dropped_metastore_tables(catalog):
    metastore = catalog.metastore
    session = Session("dropped", catalog=catalog)
    metastore.db.drop_table(metastore._datasets_dependencies, if_exists=True)
    metastore.db.drop_table(metastore._dataset_version_jobs, if_exists=True)
    metastore.db.drop_table(metastore._datasets_versions)
    with pytest.raises(TableMissingError):
        list(metastore.list_datasets_by_prefix("session_"))
    session._cleanup_temp_datasets()


def test_session_stack_after_failed_cleanup_drops_the_session(catalog, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("cleanup failed")

    with pytest.raises(RuntimeError, match="cleanup failed"):
        with Session("failing", catalog=catalog) as session:
            dc.read_values(x=[1], session=session).persist()
            monkeypatch.setattr(session.catalog, "remove_dataset", fail)

    assert session not in Session.SESSION_CONTEXTS


def _pragma(cat, q):
    return cat.warehouse.db.execute_str(f"PRAGMA {q}").fetchone()[0]


def _fresh_catalog(path):
    return Catalog(SQLiteMetastore(db_file=path), SQLiteWarehouse(db_file=path))


@skip_if_not_sqlite
def test_sqlite_session_cleanup_reclaims_temp_dataset_pages(tmp_path, monkeypatch):
    monkeypatch.setattr(sqlite, "RECLAIM_BATCH_PAGES", 16)  # several batches
    fresh = str(tmp_path / "fresh.db")
    with _fresh_catalog(fresh) as cat:
        assert _pragma(cat, "auto_vacuum") == 2
        with Session("reclaim", catalog=cat) as s:
            rows = [{"id": i, "s": "x" * 1000} for i in range(2000)]
            dc.read_records(rows, schema={"id": int, "s": str}, session=s)
            before = _pragma(cat, "page_count")
            _pragma(cat, "wal_checkpoint(TRUNCATE)")
            before_bytes = os.path.getsize(fresh)
        assert _pragma(cat, "freelist_count") == 0
        assert _pragma(cat, "page_count") < before
    assert os.path.getsize(fresh) < before_bytes / 2
    ddl = "CREATE TABLE meta(id INT PRIMARY KEY,schema_version INT)"
    for mode in (0, 1):
        p = str(tmp_path / f"m{mode}.db")
        c = sqlite3.connect(p)
        c.executescript(f"PRAGMA auto_vacuum={mode};{ddl}")
        c.close()
        with _fresh_catalog(p) as cat:
            assert _pragma(cat, "auto_vacuum") == mode
            with Session("existing", catalog=cat) as s:
                dc.read_records([{"id": 1}], schema={"id": int}, session=s)


@skip_if_not_sqlite
def test_sqlite_reclaim_stops_at_time_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(sqlite, "RECLAIM_BATCH_PAGES", 16)
    monkeypatch.setattr(sqlite, "RECLAIM_BUDGET_SEC", 0)
    with _fresh_catalog(str(tmp_path / "budget.db")) as cat:
        with Session("budget", catalog=cat) as s:
            rows = [{"id": i, "s": "x" * 1000} for i in range(2000)]
            dc.read_records(rows, schema={"id": int, "s": str}, session=s)
        assert _pragma(cat, "freelist_count") > 0  # one batch only


@skip_if_not_sqlite
def test_sqlite_reclaim_skips_open_transaction_and_locked_db(tmp_path):
    path = str(tmp_path / "locked.db")
    with _fresh_catalog(path) as cat:
        conn = cat.warehouse.db.db
        conn.execute("CREATE TABLE t(s)")
        conn.executemany("INSERT INTO t VALUES (?)", [("x" * 1000,)] * 2000)
        conn.execute("DROP TABLE t")
        free = _pragma(cat, "freelist_count")
        assert free > 0

        conn.execute("BEGIN")
        conn.execute("CREATE TABLE u(x)")
        cat.warehouse.reclaim_space()
        assert conn.in_transaction  # not committed by the reclaim
        conn.execute("ROLLBACK")

        other = sqlite3.connect(path, isolation_level=None)
        other.execute("BEGIN IMMEDIATE")
        conn.execute("PRAGMA busy_timeout = 0")
        cat.warehouse.reclaim_space()  # "database is locked" is skipped
        other.execute("ROLLBACK")
        other.close()
        assert _pragma(cat, "freelist_count") == free

        cat.warehouse.reclaim_space()
        assert _pragma(cat, "freelist_count") == 0
