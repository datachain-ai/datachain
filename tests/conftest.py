import copy
import functools
import http.server
import io
import os
import os.path
import signal
import socketserver
import subprocess  # nosec B404
import tarfile
import threading
import uuid
from collections.abc import Generator, Iterable
from datetime import datetime
from pathlib import Path, PosixPath
from time import sleep

import attrs
import pytest
import sqlalchemy
from pytest import MonkeyPatch, TempPathFactory
from upath.implementations.cloud import CloudPath

import datachain as dc
from datachain.catalog import Catalog
from datachain.catalog.loader import get_metastore, get_warehouse
from datachain.cli.utils import CommaSeparatedArgs
from datachain.data_storage import AbstractMetastore, JobQueryType, JobStatus
from datachain.data_storage.sqlite import (
    SQLiteDatabaseEngine,
    SQLiteMetastore,
    SQLiteWarehouse,
)
from datachain.dataset import (
    DatasetListRecord,
    DatasetListVersion,
    DatasetRecord,
    DatasetVersion,
)
from datachain.error import DatasetNotFoundError
from datachain.lib.file import File
from datachain.lib.model_store import ModelStore
from datachain.lib.tar import build_tar_member
from datachain.namespace import Namespace
from datachain.project import Project
from datachain.query.session import Session
from datachain.testing import drop_all_tables
from datachain.utils import (
    ENV_DATACHAIN_GLOBAL_CONFIG_DIR,
    ENV_DATACHAIN_SYSTEM_CONFIG_DIR,
    STUDIO_URL,
    DataChainDir,
)

from .utils import (
    DEFAULT_TREE,
    _is_non_sqlite_env,
    _is_non_sqlite_metastore_env,
    _is_non_sqlite_warehouse_env,
    instantiate_tree,
    make_tar,
    reset_session_job_state,
    run_differential_warehouse,
    studio_login,
)

# gcsfs 2026.3+ turns on HNS/zonal support by default, so every gs op probes the
# Storage Control API over gRPC. The mock gcs server can't answer that, so the
# probe retries for ~60s and the tests crawl. Opt out (gcsfs's own escape hatch);
# gcsfs reads this at import time, so it has to be set here at module load.
os.environ.setdefault("GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT", "false")

DEFAULT_DATACHAIN_BIN = "datachain"
DEFAULT_DATACHAIN_GIT_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

collect_ignore = ["setup.py"]


@pytest.fixture
def empty_model_store():
    """Give the test an empty ModelStore and restore the previous one after it."""
    snapshot = copy.deepcopy(ModelStore.store)
    ModelStore.store = {}
    try:
        yield
    finally:
        ModelStore.store = snapshot


@pytest.fixture(scope="session", autouse=True)
def add_test_env():
    os.environ["DATACHAIN_TEST"] = "true"


@pytest.fixture
def ignore_checkpoints(monkeypatch):
    """Disable the checkpoint cache for the test (DATACHAIN_IGNORE_CHECKPOINTS=True)."""
    monkeypatch.setenv("DATACHAIN_IGNORE_CHECKPOINTS", "True")


@pytest.fixture(autouse=True)
def global_config_dir(monkeypatch, tmp_path_factory):
    global_dir = str(tmp_path_factory.mktemp("studio-login-global"))
    monkeypatch.setenv(ENV_DATACHAIN_GLOBAL_CONFIG_DIR, global_dir)
    yield global_dir


@pytest.fixture(autouse=True)
def system_config_dir(monkeypatch, tmp_path_factory):
    system_dir = str(tmp_path_factory.mktemp("studio-login-system"))
    monkeypatch.setenv(ENV_DATACHAIN_SYSTEM_CONFIG_DIR, system_dir)
    yield system_dir


@pytest.fixture(autouse=True)
def per_thread_im_mem_db(mocker, worker_id):
    if worker_id == "master":
        return
    mocker.patch(
        "datachain.data_storage.sqlite._get_in_memory_uri",
        return_value=f"file:in-mem-db-{worker_id}?mode=memory&cache=shared",
    )


@pytest.fixture(scope="session")
def monkeypatch_session() -> Generator[MonkeyPatch, None, None]:
    """
    Like monkeypatch, but for session scope.
    """
    mpatch = pytest.MonkeyPatch()
    yield mpatch
    mpatch.undo()


@pytest.fixture(autouse=True)
def clean_session() -> Generator[None, None, None]:
    """
    Clean leftover sessions after each test while storage handles are still open.
    """
    yield
    Session.cleanup_for_tests()


@pytest.fixture
def clean_job_state(monkeypatch):
    monkeypatch.delenv("DATACHAIN_JOB_ID", raising=False)
    reset_session_job_state()
    yield
    reset_session_job_state()


@pytest.fixture(scope="session", autouse=True)
def clean_environment(
    monkeypatch_session: MonkeyPatch,
    tmp_path_factory: TempPathFactory,
) -> None:
    """
    Make sure we have a clean environment and won't write to userspace.
    """
    working_dir = str(tmp_path_factory.mktemp("default_working_dir"))
    # Ancestor repositories outside pytest's temporary tree are not test projects.
    outer_git_markers = {
        str(parent / ".git") for parent in tmp_path_factory.getbasetemp().parents
    }
    path_exists = os.path.exists
    monkeypatch_session.setattr(
        os.path,
        "exists",
        lambda path: str(path) not in outer_git_markers and path_exists(path),
    )
    (Path(working_dir) / ".git").mkdir()
    monkeypatch_session.chdir(working_dir)
    monkeypatch_session.delenv(DataChainDir.ENV_VAR, raising=False)
    monkeypatch_session.delenv(DataChainDir.ENV_VAR_DATACHAIN_ROOT, raising=False)
    # A developer's own Studio login must not reach the tests.
    for var in ("TOKEN", "URL", "TEAM"):
        monkeypatch_session.delenv(f"DATACHAIN_STUDIO_{var}", raising=False)


def _create_job(metastore: AbstractMetastore) -> str:
    return metastore.create_job(
        "my-job",
        'import datachain as dc; dc.read_values(num=[1, 2, 3]).save("nums")',
        query_type=JobQueryType.PYTHON,
        status=JobStatus.RUNNING,
    )


@pytest.fixture
def sqlite_db():
    if _is_non_sqlite_env():
        pytest.skip("This test only runs on SQLite")
    with SQLiteDatabaseEngine.from_db_file(":memory:") as db:
        yield db
        cleanup_sqlite_db(db, [])


def cleanup_sqlite_db(
    db: SQLiteDatabaseEngine,
    cleanup_tables: list[str],
):
    # Wipe the DB after the test
    # Using new connection to check that the DB isn't locked
    tables = db.execute_str(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()

    # removing in reversed order because of foreign keys
    for table in reversed(cleanup_tables):
        db.execute_str(f"DROP TABLE IF EXISTS '{table}'")

    # Disable foreign key checks for cleanup to avoid constraint errors
    db.execute_str("PRAGMA foreign_keys = OFF")
    for (table,) in tables:
        name = table.replace("'", "''")
        db.execute_str(f"DROP TABLE IF EXISTS '{name}'")

    # Close the connection so that the SQLite file is no longer open, to avoid
    # pytest throwing: OSError: [Errno 24] Too many open files
    db.close()


@pytest.fixture
def metastore(monkeypatch):
    if _is_non_sqlite_metastore_env():
        _metastore = get_metastore()
        try:
            job_id = _create_job(_metastore)
            monkeypatch.setenv("DATACHAIN_JOB_ID", job_id)

            yield _metastore

            Session.cleanup_for_tests()
            drop_all_tables(_metastore.db)
        finally:
            # Close the connection so that other implementations don't hit
            # "too many clients" errors even if cleanup raises.
            _metastore.close_on_exit()
    else:
        _metastore = SQLiteMetastore(db_file=":memory:")
        try:
            yield _metastore

            Session.cleanup_for_tests()
            cleanup_sqlite_db(_metastore.db.clone(), _metastore.default_table_names)
        finally:
            # Close the connection so that the SQLite file is no longer open, to avoid
            # pytest throwing: OSError: [Errno 24] Too many open files
            _metastore.close_on_exit()


def check_temp_tables_cleaned_up(original_warehouse):
    """Ensure that temporary tables are cleaned up.

    UDF tables are now expected to persist (they're shared across jobs),
    so we only check for temp tables here.
    """
    with original_warehouse.clone() as warehouse:
        temp_tables = warehouse.get_temp_table_names()
        assert temp_tables == [], f"Temporary tables not cleaned up: {temp_tables}"


def cleanup_udf_tables(warehouse):
    """Clean up all UDF tables after each test.

    UDF tables are shared across jobs and persist after chain finishes,
    so we need to clean them up after each test to prevent interference.
    """
    for table_name in warehouse.list_tables(
        pattern=f"{warehouse.UDF_TABLE_NAME_PREFIX}%"
    ):
        warehouse.drop_table(table_name, if_exists=True)


def _has_server_db_engine(warehouse) -> bool:
    engine = getattr(getattr(warehouse, "db", None), "engine", None)
    url = getattr(engine, "url", None)
    if not getattr(url, "database", None):
        return False
    return url.get_backend_name() not in ("sqlite", "duckdb")


def _local_warehouse_storage_path(warehouse) -> str | None:
    db = getattr(warehouse, "db", None)
    for candidate in (
        getattr(db, "db_file", None),
        getattr(warehouse, "db_file", None),
        getattr(getattr(getattr(db, "engine", None), "url", None), "database", None),
    ):
        if candidate:
            return str(candidate)
    return None


def _assert_safe_local_warehouse(warehouse, base_temp: Path) -> None:
    storage = _local_warehouse_storage_path(warehouse)
    if storage is None:
        raise RuntimeError(
            f"Refusing to wipe warehouse {type(warehouse).__name__!r}: "
            "unable to verify storage is inside pytest temp directory"
        )
    if storage == ":memory:" or (
        storage.startswith("file:")
        and ("mode=memory" in storage or storage.startswith("file::memory:"))
    ):
        return
    if not Path(storage).resolve().is_relative_to(base_temp.resolve()):
        raise RuntimeError(
            f"Refusing to wipe local warehouse {storage!r}: "
            f"storage must be inside pytest temp directory {base_temp}"
        )


def _wipe_local_warehouse_tables(warehouse, exclude_tables: Iterable[str]) -> None:
    exclude = set(exclude_tables)
    with warehouse.clone() as wh:
        cleanup_udf_tables(wh)
        for table_name in wh.list_tables():
            if table_name not in exclude:
                wh.drop_table(table_name, if_exists=True)


def _cleanup_local_warehouse(
    warehouse, exclude_tables: Iterable[str], base_temp: Path
) -> None:
    _assert_safe_local_warehouse(warehouse, base_temp)
    try:
        check_temp_tables_cleaned_up(warehouse)
    finally:
        _wipe_local_warehouse_tables(warehouse, exclude_tables)


@pytest.fixture
def assert_warehouses_equal(tmp_path, tmp_path_factory):
    call_idx = 0

    def _compare(
        run_fn,
        *,
        warehouses=None,
        ordered: bool = True,
        float_tol: float = 1e-9,
    ):
        nonlocal call_idx
        call_dir = tmp_path / f"diff_{call_idx}"
        call_idx += 1
        call_dir.mkdir(parents=True, exist_ok=True)

        if warehouses is None:
            if not (
                _is_non_sqlite_warehouse_env() and not _is_non_sqlite_metastore_env()
            ):
                pytest.skip("No second local warehouse backend configured")

            sqlite_db_file = str(call_dir / "sqlite_warehouse.db")
            base_temp = tmp_path_factory.getbasetemp()

            def _make_configured():
                wh = get_warehouse()
                try:
                    if _has_server_db_engine(wh):
                        cleanup_udf_tables(wh)
                        drop_all_tables(wh.db)
                    else:
                        _assert_safe_local_warehouse(wh, base_temp)
                        _wipe_local_warehouse_tables(wh, ())
                except BaseException:
                    wh.close_on_exit()
                    raise
                return wh

            warehouses = {
                "sqlite": lambda: SQLiteWarehouse(db_file=sqlite_db_file),
                "configured": _make_configured,
            }

        return run_differential_warehouse(
            run_fn,
            warehouses,
            tmp_path=call_dir,
            ordered=ordered,
            float_tol=float_tol,
        )

    return _compare


@pytest.fixture
def warehouse(metastore, tmp_path_factory):
    if os.environ.get("DATACHAIN_WAREHOUSE"):
        _warehouse = get_warehouse()
        try:
            if _has_server_db_engine(_warehouse):
                try:
                    check_temp_tables_cleaned_up(_warehouse)
                finally:
                    cleanup_udf_tables(_warehouse)
                    drop_all_tables(_warehouse.db)
                yield _warehouse
            else:
                exclude = getattr(metastore, "default_table_names", ())
                base_temp = tmp_path_factory.getbasetemp()
                _cleanup_local_warehouse(_warehouse, exclude, base_temp)
                yield _warehouse
                _cleanup_local_warehouse(_warehouse, exclude, base_temp)
        finally:
            _warehouse.close_on_exit()
    else:
        _warehouse = SQLiteWarehouse(db_file=":memory:")
        try:
            yield _warehouse
            try:
                check_temp_tables_cleaned_up(_warehouse)
            finally:
                cleanup_sqlite_db(_warehouse.db.clone(), metastore.default_table_names)
        finally:
            # Close the connection so that the SQLite file is no longer open, to avoid
            # pytest throwing: OSError: [Errno 24] Too many open files
            _warehouse.close_on_exit()


@pytest.fixture
def catalog(metastore, warehouse):
    with Catalog(metastore=metastore, warehouse=warehouse) as catalog:
        yield catalog

    # Clean up job-related atexit hooks to prevent errors during pytest shutdown
    reset_session_job_state()


@pytest.fixture
def small_tar_member_data():
    data = b"m" * (100 * 1024)
    raw = make_tar(
        {
            "prefix.bin": b"prefix",
            "member.bin": data,
            "padding.bin": bytes(4 * 1024 * 1024),
        }
    )
    return data, raw


@pytest.fixture
def small_tar_member(catalog, monkeypatch, small_tar_member_data):
    _, raw = small_tar_member_data

    def make_member(client, version=""):
        monkeypatch.setattr(catalog, "get_client", lambda *args, **kwargs: client)
        parent = File(
            source=client.uri, path="archive.tar", size=len(raw), version=version
        )
        parent._set_stream(catalog, caching_enabled=False)
        with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
            member = build_tar_member(parent, archive.getmember("member.bin"))
        member._set_stream(catalog, caching_enabled=False)
        return member

    return make_member


@pytest.fixture
def tar_member_range_requests(monkeypatch, small_tar_member_data):
    _, raw = small_tar_member_data

    def patch_ranges(file_type):
        requests = []

        def fetch_range(file, start, end):
            requests.append((file, start, min(end, len(raw))))
            return raw[start:end]

        monkeypatch.setattr(file_type, "_fetch_range", fetch_range)
        return requests

    return patch_ranges


@pytest.fixture
def test_session(catalog):
    with Session("TestSession", catalog=catalog) as session:
        yield session

    # Clean up job-related atexit hooks to prevent errors during pytest shutdown
    reset_session_job_state()


@pytest.fixture
def local_tree(tmp_dir):
    (tmp_dir / "sub").mkdir()
    (tmp_dir / "a.txt").write_text("a")
    (tmp_dir / "b.csv").write_text("b")
    (tmp_dir / "sub" / "c.txt").write_text("c")
    return tmp_dir.resolve()


@pytest.fixture
def metastore_tmpfile(monkeypatch, tmp_path):
    if _is_non_sqlite_metastore_env():
        _metastore = get_metastore()
        try:
            job_id = _create_job(_metastore)
            monkeypatch.setenv("DATACHAIN_JOB_ID", job_id)

            yield _metastore

            Session.cleanup_for_tests()
            drop_all_tables(_metastore.db)
        finally:
            _metastore.close_on_exit()
    else:
        _metastore = SQLiteMetastore(db_file=str(tmp_path / "test.db"))
        try:
            yield _metastore

            Session.cleanup_for_tests()
            cleanup_sqlite_db(_metastore.db.clone(), _metastore.default_table_names)
        finally:
            # Close the connection so that the SQLite file is no longer open, to avoid
            # pytest throwing: OSError: [Errno 24] Too many open files
            _metastore.close_on_exit()


@pytest.fixture
def warehouse_tmpfile(tmp_path, tmp_path_factory, metastore_tmpfile):
    if os.environ.get("DATACHAIN_WAREHOUSE"):
        _warehouse = get_warehouse()
        try:
            if _has_server_db_engine(_warehouse):
                try:
                    check_temp_tables_cleaned_up(_warehouse)
                finally:
                    cleanup_udf_tables(_warehouse)
                    drop_all_tables(_warehouse.db)
                yield _warehouse
            else:
                exclude = getattr(metastore_tmpfile, "default_table_names", ())
                base_temp = tmp_path_factory.getbasetemp()
                _cleanup_local_warehouse(_warehouse, exclude, base_temp)
                yield _warehouse
                _cleanup_local_warehouse(_warehouse, exclude, base_temp)
        finally:
            _warehouse.close_on_exit()
    else:
        _warehouse = SQLiteWarehouse(db_file=str(tmp_path / "test.db"))
        try:
            yield _warehouse
            try:
                check_temp_tables_cleaned_up(_warehouse)
            finally:
                cleanup_sqlite_db(
                    _warehouse.db.clone(), metastore_tmpfile.default_table_names
                )
        finally:
            # Close the connection so that the SQLite file is no longer open, to avoid
            # pytest throwing: OSError: [Errno 24] Too many open files
            _warehouse.close_on_exit()


@pytest.fixture
def catalog_tmpfile(metastore_tmpfile, warehouse_tmpfile):
    # For testing parallel and distributed processing, as these cannot use
    # in-memory databases.
    with Catalog(metastore=metastore_tmpfile, warehouse=warehouse_tmpfile) as catalog:
        yield catalog


@pytest.fixture
def test_session_tmpfile(catalog_tmpfile):
    # For testing parallel and distributed processing, as these cannot use
    # in-memory databases.
    with Session("TestSession", catalog=catalog_tmpfile) as session:
        yield session

    # Clean up job-related atexit hooks to prevent errors during pytest shutdown
    reset_session_job_state()


@pytest.fixture
def tmp_dir(tmp_path_factory, monkeypatch):
    dpath = tmp_path_factory.mktemp("datachain-test")
    monkeypatch.chdir(dpath)
    return dpath


def pytest_addoption(parser):
    parser.addoption(
        "--disable-remotes",
        action=CommaSeparatedArgs,
        default=[],
        help="Comma separated list of remotes to disable",
    )

    parser.addoption(
        "--datachain-bin",
        type=str,
        default=DEFAULT_DATACHAIN_BIN,
        help="Path to datachain binary",
    )

    parser.addoption(
        "--datachain-revs",
        type=str,
        help="Comma-separated list of DataChain revisions to test "
        "(overrides `--datachain-bin`)",
    )

    parser.addoption(
        "--datachain-git-repo",
        type=str,
        default=DEFAULT_DATACHAIN_GIT_REPO,
        help="Path or url to datachain git repo",
    )
    parser.addoption(
        "--azure-connection-string",
        type=str,
        help=(
            "Connection string to run tests against a real, versioned "
            "Azure storage account"
        ),
    )


class DataChainTestConfig:
    def __init__(self):
        self.datachain_bin = DEFAULT_DATACHAIN_BIN
        self.datachain_revs = None
        self.datachain_git_repo = DEFAULT_DATACHAIN_GIT_REPO


@pytest.fixture(scope="session")
def test_config(request):
    return request.config.datachain_config


def pytest_configure(config):
    config.datachain_config = DataChainTestConfig()

    config.datachain_config.datachain_bin = config.getoption("--datachain-bin")
    config.datachain_config.datachain_revs = config.getoption("--datachain-revs")
    config.datachain_config.datachain_git_repo = config.getoption(
        "--datachain-git-repo"
    )


@pytest.fixture(scope="session")
def tree(request):
    return request.param


@attrs.define
class CloudServer:
    kind: str
    src: CloudPath
    client_config: dict[str, str]

    @property
    def src_uri(self):
        if self.kind == "file":
            return self.src.as_uri()
        return str(self.src).rstrip("/")


def make_cloud_server(src_path, cloud_type, tree):
    fs = src_path.fs
    if cloud_type == "s3":
        client_kwargs = fs.client_kwargs
        # The mock S3 server allows anonymous bucket-HEAD but rejects anon
        # object access, which would mislead the auto-anon probe. Pass creds
        # explicitly so has_explicit_credentials() short-circuits the probe.
        client_config = {
            "aws_endpoint_url": client_kwargs["endpoint_url"],
            "aws_key": client_kwargs["aws_access_key_id"],
            "aws_secret": client_kwargs["aws_secret_access_key"],
            "aws_token": client_kwargs["aws_session_token"],
        }
    elif cloud_type in ("gs", "gcs"):
        endpoint_url = fs._endpoint
        client_config = {"endpoint_url": endpoint_url}
    elif cloud_type == "azure":
        client_config = fs.storage_options.copy()
    elif cloud_type == "file":
        client_config = {}
    else:
        raise ValueError(f"invalid cloud_type: {cloud_type}")

    instantiate_tree(src_path, tree)
    return CloudServer(kind=cloud_type, src=src_path, client_config=client_config)


@attrs.define
class CloudTestCatalog:
    server: CloudServer
    working_dir: PosixPath
    catalog: Catalog

    @property
    def src(self):
        return self.server.src

    @property
    def src_uri(self):
        return self.server.src_uri

    @property
    def client_config(self):
        return self.server.client_config

    @property
    def session(self) -> Session:
        return Session("CTCSession", catalog=self.catalog)


AZURITE_IMAGE = "mcr.microsoft.com/azure-storage/azurite:3.37.0"


@pytest.fixture(scope="session")
def azurite(docker_client, tmp_path_factory):
    """pytest-servers' Azurite at a release that honors ``startFrom``."""
    import requests
    from docker.errors import NotFound
    from filelock import FileLock
    from pytest_servers.azure import AZURITE_CONNECTION_STRING, AZURITE_URL
    from pytest_servers.utils import wait_until, wait_until_running

    name = "datachain-azurite-" + AZURITE_IMAGE.rsplit(":", 1)[1]
    with FileLock(tmp_path_factory.getbasetemp().parent / f"{name}.lock"):
        try:
            container = docker_client.containers.get(name)
        except NotFound:
            container = docker_client.containers.run(
                AZURITE_IMAGE,
                command="azurite-blob --loose --blobHost 0.0.0.0 --skipApiVersionCheck",
                name=name,
                detach=True,
                remove=True,
                ports={"10000/tcp": None},
            )
        wait_until_running(container)
        port = container.ports.get("10000/tcp")[0]["HostPort"]

    def is_healthy() -> bool:
        r = requests.get(AZURITE_URL.format(port=port), timeout=3)
        return r.status_code == 400 and "Azurite" in r.headers.get("Server", "")

    wait_until(is_healthy, timeout=30)
    return AZURITE_CONNECTION_STRING.format(port=port)


cloud_types = ["s3", "gs", "azure"]


@pytest.fixture(scope="session")
def cloud_type(request):
    return request.param


@pytest.fixture(scope="session")
def version_aware(request):
    return request.param


# Defaults applied per-test below, not as fixture `params`: pytest 9.1 forbids
# `params` plus an indirect override of the same arg (pytest #13974).
PARAMETRIZED_FIXTURE_DEFAULTS = {
    "cloud_type": ["file", *cloud_types],
    "version_aware": [False, True],
    "tree": [DEFAULT_TREE],
}


def pytest_generate_tests(metafunc):
    explicit = set()
    for marker in metafunc.definition.iter_markers(name="parametrize"):
        argnames = marker.args[0]
        names = (
            [n.strip() for n in argnames.split(",")]
            if isinstance(argnames, str)
            else list(argnames)
        )
        explicit.update(name for name in names if name)

    for name, params in PARAMETRIZED_FIXTURE_DEFAULTS.items():
        if name in metafunc.fixturenames and name not in explicit:
            metafunc.parametrize(name, params, indirect=True, scope="session")


def pytest_collection_modifyitems(config, items):
    disabled_remotes = config.getoption("--disable-remotes")
    if not disabled_remotes:
        return

    for item in items:
        if "cloud_server" in item.fixturenames:
            cloud_type = item.callspec.params.get("cloud_type")
            if cloud_type not in cloud_types:
                continue
            if "all" in disabled_remotes:
                reason = "Skipping all tests requiring cloud"
                item.add_marker(pytest.mark.skip(reason=reason))
            if cloud_type in disabled_remotes:
                reason = f"Skipping all tests for {cloud_type=}"
                item.add_marker(pytest.mark.skip(reason=reason))


def _moto_lists_after_key_marker(monkeypatch):
    """moto drops the first version after a KeyMarker that names no key; S3 lists
    everything after it. Resume moto after the last key at or before the marker."""
    from moto.s3.models import S3Backend

    list_versions = S3Backend.list_object_versions

    def list_object_versions(self, bucket_name, key_marker=None, **kwargs):
        if key_marker and not kwargs.get("version_id_marker"):
            keys = self.get_bucket(bucket_name).keys
            if before := [name for name in keys if name <= key_marker]:
                key_marker = max(before)
                oldest = min(keys.getlist(key_marker), key=lambda v: v.last_modified)
                kwargs["version_id_marker"] = oldest.version_id
            else:
                key_marker = None
        return list_versions(self, bucket_name, key_marker=key_marker, **kwargs)

    monkeypatch.setattr(S3Backend, "list_object_versions", list_object_versions)


@pytest.fixture
def cloud_server(
    request, tmp_upath_factory, cloud_type, version_aware, tree, monkeypatch
):
    if cloud_type == "s3":
        _moto_lists_after_key_marker(monkeypatch)
        # Avoid 6-char global random() bucket collisions in pytest-servers.
        monkeypatch.setattr(
            "pytest_servers.factory.random_string",
            lambda *_args, **_kw: uuid.uuid4().hex,
        )
    if cloud_type == "azure" and version_aware:
        if conn_str := request.config.getoption("--azure-connection-string"):
            src_path = tmp_upath_factory.azure(conn_str)
        else:
            pytest.skip("Can't test versioning with Azure")
    elif cloud_type == "file":
        if version_aware:
            pytest.skip("Local storage can't be versioned")
        else:
            src_path = tmp_upath_factory.mktemp("local")
    else:
        src_path = tmp_upath_factory.mktemp(cloud_type, version_aware=version_aware)
    return make_cloud_server(src_path, cloud_type, tree)


@pytest.fixture
def cloud_prefix(cloud_test_catalog):
    """A fresh prefix in the session's shared bucket, removed after the test."""
    prefix = f"scratch-{uuid.uuid4().hex[:8]}"
    yield prefix
    path = cloud_test_catalog.src / prefix
    if path.exists():
        path.fs.rm(str(path), recursive=True)


@pytest.fixture
def datachain_job_id(test_session, monkeypatch):
    yield _create_job(test_session.catalog.metastore)


@pytest.fixture
def cloud_server_credentials(cloud_server, monkeypatch):
    if cloud_server.kind == "s3":
        cfg = cloud_server.src.fs.client_kwargs
        monkeypatch.delenv("AWS_PROFILE", raising=False)
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", cfg["aws_access_key_id"])
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", cfg["aws_secret_access_key"])
        monkeypatch.setenv("AWS_SESSION_TOKEN", cfg["aws_session_token"])
        monkeypatch.setenv("AWS_DEFAULT_REGION", cfg["region_name"])


def get_cloud_test_catalog(cloud_server, tmp_path, metastore, warehouse):
    cache_dir = tmp_path / ".datachain" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmpfile_dir = tmp_path / ".datachain" / "tmp"
    tmpfile_dir.mkdir(exist_ok=True)

    catalog = Catalog(
        metastore=metastore,
        warehouse=warehouse,
        cache_dir=str(cache_dir),
        tmp_dir=str(tmpfile_dir),
        client_config=cloud_server.client_config,
    )
    return CloudTestCatalog(server=cloud_server, working_dir=tmp_path, catalog=catalog)


@pytest.fixture
def cloud_test_catalog(
    cloud_server,
    cloud_server_credentials,
    tmp_path,
    metastore,
    warehouse,
):
    catalog = get_cloud_test_catalog(cloud_server, tmp_path, metastore, warehouse)
    try:
        yield catalog
    finally:
        # Ensure catalog shuts down its metastore/warehouse connections between tests
        catalog.catalog.close()
        reset_session_job_state()


@pytest.fixture
def cloud_test_catalog_upload(cloud_test_catalog):
    """This returns a version of the cloud_test_catalog that is suitable for uploading
    files, and will perform the necessary cleanup of any uploaded files."""
    from datachain.client.fsspec import Client

    src = cloud_test_catalog.src_uri
    client = Client.get_implementation(src)
    fsspec_fs = client.create_fs(**cloud_test_catalog.client_config)
    local = cloud_test_catalog.server.kind == "file"
    original_paths = set(fsspec_fs.find(src, withdirs=local))

    yield cloud_test_catalog

    # Cleanup any written files, children before their directories
    new_paths = set(fsspec_fs.find(src, withdirs=local, refresh=True))
    for p in sorted(new_paths - original_paths, reverse=True):
        if local and fsspec_fs.isdir(p):
            fsspec_fs.rmdir(p)
        else:
            fsspec_fs.rm_file(p)


@pytest.fixture
def cloud_test_catalog_tmpfile(
    cloud_server,
    cloud_server_credentials,
    tmp_path,
    metastore_tmpfile,
    warehouse_tmpfile,
):
    catalog = get_cloud_test_catalog(
        cloud_server,
        tmp_path,
        metastore_tmpfile,
        warehouse_tmpfile,
    )
    try:
        yield catalog
    finally:
        # Clean up job-related atexit hooks to prevent errors during pytest shutdown
        from tests.utils import reset_session_job_state

        catalog.catalog.close()
        reset_session_job_state()


@pytest.fixture
def is_studio():
    return False


@pytest.fixture(autouse=True)
def mock_is_studio(monkeypatch, is_studio):
    if is_studio:
        monkeypatch.setenv("DATACHAIN_IS_STUDIO", "True")
    else:
        monkeypatch.delenv("DATACHAIN_IS_STUDIO", raising=False)
    yield


@pytest.fixture
def studio_job(test_session, is_studio, monkeypatch):
    """Pre-create a job for tests that need is_studio=True with job creation."""
    if is_studio:
        job_id = _create_job(test_session.catalog.metastore)
        monkeypatch.setenv("DATACHAIN_JOB_ID", job_id)
        return job_id
    return None


@pytest.fixture
def no_studio_dataset(monkeypatch):
    """Stub remote Studio dataset lookup to behave as "not found".

    Useful for tests that assert DatasetNotFoundError on a missing local
    dataset/version, where the catalog would otherwise fall back to the Studio
    API — which, without Studio credentials, crashes with DataChainError.
    Opt-in so tests that actually exercise Studio communication stay untouched.
    """

    def _not_found(self, namespace, project, name):
        raise DatasetNotFoundError(f"Dataset {namespace}.{project}.{name} not found")

    monkeypatch.setattr(Catalog, "get_remote_dataset", _not_found)


@pytest.fixture
def project(test_session):
    return test_session.catalog.metastore.create_project(
        "dev", "animals", description="Animals project"
    )


@pytest.fixture
def listed_bucket(cloud_test_catalog):
    ctc = cloud_test_catalog
    dc.read_storage(ctc.src_uri, session=ctc.session).exec()


@pytest.fixture
def animal_dataset(listed_bucket, cloud_test_catalog):
    name = uuid.uuid4().hex
    catalog = cloud_test_catalog.catalog
    src_uri = cloud_test_catalog.src_uri
    catalog.create_dataset_from_sources(
        name, [src_uri], catalog.metastore.default_project, recursive=True
    )
    dataset = catalog.get_dataset(name, versions=["1.0.0"])
    return catalog.update_dataset(
        dataset,
        description="animal dataset",
        attrs=["cats", "dogs"],
    )


@pytest.fixture
def dogs_dataset(listed_bucket, cloud_test_catalog):
    name = uuid.uuid4().hex
    catalog = cloud_test_catalog.catalog
    src_uri = cloud_test_catalog.src_uri
    catalog.create_dataset_from_sources(
        name,
        [f"{src_uri}/dogs/"],
        catalog.metastore.default_project,
        recursive=True,
    )
    dataset = catalog.get_dataset(name, versions=["1.0.0"])
    return catalog.update_dataset(
        dataset,
        description="dogs dataset",
        attrs=["dogs", "dataset"],
    )


@pytest.fixture
def cats_dataset(listed_bucket, cloud_test_catalog):
    name = uuid.uuid4().hex
    catalog = cloud_test_catalog.catalog
    src_uri = cloud_test_catalog.src_uri
    catalog.create_dataset_from_sources(
        name, [f"{src_uri}/cats/*"], catalog.metastore.default_project, recursive=True
    )
    dataset = catalog.get_dataset(name, versions=["1.0.0"])
    return catalog.update_dataset(
        dataset,
        description="cats dataset",
        attrs=["cats", "dataset"],
    )


@pytest.fixture
def dataset_record():
    return DatasetRecord(
        id=1,
        uuid=str(uuid.uuid4()),
        name=f"ds_{uuid.uuid4().hex}",
        description="",
        attrs=[],
        _versions=[
            DatasetVersion(
                id=1,
                uuid=uuid.uuid4().hex,
                dataset_id=1,
                version="1.0.0",
                status=1,
                created_at=datetime.now(),
                finished_at=datetime.now(),
                error_message="",
                error_stack="",
                num_objects=6,
                size=100,
                feature_schema=None,
                script_output="",
                schema=None,
                _preview_data=[],
                _preview_loaded=True,
            )
        ],
        _versions_loaded=True,
        status=1,
        schema={},
        feature_schema={},
        project=Project(
            id=1,
            uuid=str(uuid.uuid4()),
            name="animals",
            created_at=datetime.now(),
            descr="",
            namespace=Namespace(
                id=1,
                uuid=str(uuid.uuid4()),
                name="dev",
                created_at=datetime.now(),
                descr="",
            ),
        ),
    )


@pytest.fixture
def dataset_list_record():
    return DatasetListRecord(
        id=1,
        uuid=str(uuid.uuid4()),
        name=f"ds_{uuid.uuid4().hex}",
        project=Project(
            id=1,
            uuid=str(uuid.uuid4()),
            name="animals",
            created_at=datetime.now(),
            descr="",
            namespace=Namespace(
                id=1,
                uuid=str(uuid.uuid4()),
                name="dev",
                created_at=datetime.now(),
                descr="",
            ),
        ),
        description="",
        attrs=[],
        _versions=[
            DatasetListVersion(
                id=1,
                uuid=uuid.uuid4().hex,
                dataset_id=1,
                version="1.0.0",
                status=4,
                created_at=datetime.now(),
                finished_at=datetime.now(),
                error_message="",
                error_stack="",
                num_objects=50,
                size=5000,
                query_script="",
                job_id="",
            ),
            DatasetListVersion(
                id=2,
                uuid=uuid.uuid4().hex,
                dataset_id=1,
                version="2.0.0",
                status=4,
                created_at=datetime.now(),
                finished_at=None,
                error_message="",
                error_stack="",
                num_objects=100,
                size=10000,
            ),
        ],
        created_at=datetime.now(),
    )


@pytest.fixture
def dataset_rows():
    int_example = 25
    return [
        {
            "id": i,
            "location": "",
            "source": "s3://my-bucket",
            "dir_type": 0,
            "parent": "input/text_emd_1m",
            "version": "7e589b7d-382c-49a5-931f-2b999c930c5e",
            "is_latest": True,
            "name": f"dql_1m_meta_text_emd.parquet_3_{i}_0.snappy.parquet",
            "etag": f"72b35c8e9b8eed1636c91eb94241c2f8-{i}",
            "last_modified": "2024-02-23T10:42:31.842944+00:00",
            "size": 49807360,
            "sys__rand": 12123123123,
            "int_col": 5,
            "int_col_32": 5,
            "int_col_64": 5,
            "float_col": 0.5,
            "float_col_32": 0.5,
            "float_col_64": 0.5,
            "array_col": [0.5],
            "array_col_nested": [[0.5]],
            "array_col_32": [0.5],
            "array_col_64": [0.5],
            "string_col": "a string",
            "bool_col": True,
            "json_col": '{"a": 1}',
            "binary_col": int_example.to_bytes(2, "big"),
        }
        for i in range(19)
    ]


@pytest.fixture
def studio_token():
    studio_login(default_team="team_name")


@pytest.fixture
def studio_datasets(requests_mock, studio_token):
    common_version_info = {
        "status": 1,
        "created_at": "2024-02-23T10:42:31.842944+00:00",
        "finished_at": "2024-02-23T10:42:31.842944+00:00",
        "error_message": "",
        "error_stack": "",
        "num_objects": 6,
        "size": 100,
    }

    project = {
        "id": 1,
        "uuid": str(uuid.uuid4()),
        "name": "animals",
        "created_at": "2024-02-23T10:42:31.842944+00:00",
        "descr": "",
        "namespace": {
            "id": 1,
            "name": "dev",
            "uuid": str(uuid.uuid4()),
            "created_at": "2024-02-23T10:42:31.842944+00:00",
            "descr": "",
        },
    }

    dogs_dataset = {
        "id": 1,
        "name": "dogs",
        "description": "dogs dataset",
        "attrs": ["dogs", "dataset"],
        "project": project,
        "uuid": str(uuid.uuid4()),
        "versions": [
            {
                "version": "1.0.0",
                "id": 1,
                "uuid": "dab73bdf-ceb3-4af3-8e01-1d44eb41acf9",
                "dataset_id": 1,
                **common_version_info,
            },
            {
                "version": "2.0.0",
                "id": 2,
                "uuid": "dab73bdf-ceb3-4af3-8e01-1d44eb41acf8",
                "dataset_id": 1,
                **common_version_info,
            },
        ],
    }

    datasets = [
        dogs_dataset,
        {
            "id": 2,
            "name": "cats",
            "description": "cats dataset",
            "attrs": ["cats", "dataset"],
            "project": project,
            "uuid": str(uuid.uuid4()),
            "versions": [
                {
                    "version": "1.0.0",
                    "id": 3,
                    "uuid": "dab73bdf-ceb3-4af3-8e01-1d44eb41acf7",
                    "dataset_id": 2,
                    **common_version_info,
                },
            ],
        },
        {
            "id": 3,
            "name": "both",
            "description": "both dataset",
            "attrs": ["both", "dataset"],
            "project": project,
            "uuid": str(uuid.uuid4()),
            "versions": [
                {
                    "version": "1.0.0",
                    "id": 4,
                    "uuid": "dab73bdf-ceb3-4af3-8e01-1d44eb41acf6",
                    "dataset_id": 3,
                    **common_version_info,
                },
            ],
        },
    ]

    requests_mock.get(f"{STUDIO_URL}/api/datachain/datasets", json=datasets)
    requests_mock.get(
        (
            f"{STUDIO_URL}/api/datachain/datasets/info?namespace=dev&project=animals"
            "&name=dogs&team_name=team_name"
        ),
        json=dogs_dataset,
    )


@pytest.fixture()
def run_datachain_worker(monkeypatch):
    if not os.environ.get("DATACHAIN_DISTRIBUTED"):
        pytest.skip("Distributed tests are disabled")

    job_id = os.environ.get("DATACHAIN_JOB_ID")
    assert job_id, "DATACHAIN_JOB_ID environment variable is required for this test"

    monkeypatch.delenv("DATACHAIN_DISTRIBUTED_DISABLED", raising=False)

    # This worker can take several tasks in parallel, as it's very handy
    # for testing, where we don't want [yet] to constrain the number of
    # available workers.
    workers: list[subprocess.Popen] = []
    queues: list[str] = []
    for i in range(2):
        queue_name = f"udf-{uuid.uuid4()}"
        worker_cmd = [
            "celery",
            "-A",
            "compute.tasks",
            "worker",
            "--loglevel=INFO",
            f"--hostname=tests-datachain-worker-udf-runner-{i}",
            "--pool=solo",
            "--concurrency=1",
            "--max-tasks-per-child=1",
            "--prefetch-multiplier=1",
            "-Q",
            queue_name,
        ]
        queues.append(queue_name)
        print(f"Starting worker with command: {' '.join(worker_cmd)}")
        worker_proc = subprocess.Popen(  # noqa: S603
            worker_cmd,
            env=os.environ,
            shell=False,
        )
        workers.append(worker_proc)
    try:
        from compute.utils.celery import celery_app

        inspect = celery_app.control.inspect()
        attempts = 0
        # Wait 10 seconds for the Celery worker(s) to be up
        while not inspect.active() and attempts < 10:
            print("Waiting for Celery worker(s) to start...")
            sleep(1)
            attempts += 1

        if attempts == 10:
            raise RuntimeError("Celery worker(s) did not start in time")

        monkeypatch.setenv("DATACHAIN_STEP_ID", "1")
        monkeypatch.setenv("UDF_RUNNER_QUEUE_NAME_LIST", ",".join(queues))

        yield workers
    finally:
        for worker in workers:
            print(f"Stopping worker {worker.pid}")
            os.kill(worker.pid, signal.SIGTERM)
        for worker in workers:
            try:
                worker.wait(timeout=30)  # seconds
            except subprocess.TimeoutExpired:
                os.kill(worker.pid, signal.SIGKILL)


# Common constants for remote dataset testing
REMOTE_DATASET_UUID = "20f5a2f1-fc9a-4e36-8b91-5a530f289451"
REMOTE_DATASET_UUID_V2 = "30f5a2f1-fc9a-4e36-8b91-5a530f289452"
REMOTE_NAMESPACE_UUID = "efbc3e84-3eb6-4be1-bec1-704b939e1fe4"
REMOTE_PROJECT_UUID = "0ed3a6c6-f2f7-45aa-869b-39219c86a9d4"

REMOTE_NAMESPACE_NAME = "dev"
REMOTE_PROJECT_NAME = "animals"


@pytest.fixture
def remote_dataset_schema():
    """Common schema for remote datasets."""
    return {
        "id": {"type": "UInt64"},
        "sys__rand": {"type": "UInt64"},
        "file__path": {"type": "String"},
        "file__etag": {"type": "String"},
        "file__version": {"type": "String"},
        "file__is_latest": {"type": "Boolean"},
        "file__last_modified": {"type": "DateTime"},
        "file__size": {"type": "Int64"},
        "file__location": {"type": "String"},
        "file__source": {"type": "String"},
        "version": {"type": "String"},
    }


@pytest.fixture
def remote_file_feature_schema():
    """Common File feature schema for remote datasets."""
    return {
        "file": "File@v1",
        "version": "str",
        "_custom_types": {
            "File@v1": {
                "schema_version": 2,
                "name": "File@v1",
                "fields": {
                    "source": "str",
                    "path": "str",
                    "size": "int",
                    "version": "str",
                    "etag": "str",
                    "is_latest": "bool",
                    "last_modified": "datetime",
                    "location": "Union[dict, list[dict], NoneType]",
                },
                "bases": [
                    ["File", "datachain.lib.file", "File@v1"],
                    ["DataModel", "datachain.lib.data_model", "DataModel@v1"],
                    ["BaseModel", "pydantic.main", None],
                    ["object", "builtins", None],
                ],
                "hidden_fields": [
                    "source",
                    "version",
                    "etag",
                    "is_latest",
                    "last_modified",
                    "location",
                ],
            }
        },
    }


@pytest.fixture
def remote_namespace():
    """Remote namespace fixture for Studio API mocking."""
    return {
        "id": 1,
        "uuid": REMOTE_NAMESPACE_UUID,
        "name": REMOTE_NAMESPACE_NAME,
        "descr": "Dev namespace",
        "created_at": "2024-02-23T10:42:31.842944+00:00",
    }


@pytest.fixture
def remote_project(remote_namespace):
    """Remote project fixture for Studio API mocking."""
    return {
        "id": 1,
        "uuid": REMOTE_PROJECT_UUID,
        "name": REMOTE_PROJECT_NAME,
        "descr": "Animals project",
        "created_at": "2024-02-23T10:42:31.842944+00:00",
        "namespace": remote_namespace,
    }


@pytest.fixture
def parquet_data():
    """
    Factory fixture that creates parquet for datasets.
    Returns a function that can be called with different data.
    """
    import io
    from datetime import datetime

    import pandas as pd

    def create_parquet(data, src_uri=None):
        def _adapt_row(row):
            """
            Adjusting row values to match remote response
            """
            adapted = {}
            for k, v in row.items():
                if isinstance(v, datetime):
                    adapted[k] = v.timestamp()
                elif v is None:
                    adapted[k] = ""
                else:
                    adapted[k] = v

            adapted["sys__id"] = 1
            adapted["sys__rand"] = 1
            adapted["file__location"] = ""
            adapted["file__source"] = src_uri or ""
            adapted["file__version"] = ""
            return adapted

        adapted_data = [_adapt_row(row) for row in data]
        df = pd.DataFrame.from_records(adapted_data)
        buffer = io.BytesIO()
        df.to_parquet(buffer)

        return buffer.getvalue()

    return create_parquet


@pytest.fixture
def dog_entries():
    """Factory function to create version-specific dog entries."""
    from tests.data import ENTRIES

    def _create_dog_entries(version="1.0.0"):
        return [
            {
                "file__path": e.path,
                "file__etag": e.etag,
                "file__version": e.version,
                "file__is_latest": e.is_latest,
                "file__last_modified": e.last_modified,
                "file__size": e.size,
                "version": version,
            }
            for e in ENTRIES
            if e.name.startswith("dog")
        ]

    return _create_dog_entries


PRIMES_UP_TO_73 = (
    2,
    3,
    5,
    7,
    11,
    13,
    17,
    19,
    23,
    29,
    31,
    37,
    41,
    43,
    47,
    53,
    59,
    61,
    67,
    71,
    73,
)


@pytest.fixture
def numbers_ds(test_session) -> Generator[DatasetRecord, None, None]:
    numbers = list(range(1, 74))
    ds = dc.read_values(
        number=numbers,
        parity=["odd" if n % 2 else "even" for n in numbers],
        primality=["prime" if n in PRIMES_UP_TO_73 else "composite" for n in numbers],
        last_digit=[n % 10 for n in numbers],
        session=test_session,
    ).save("numbers_dataset")
    assert ds.dataset is not None
    yield ds.dataset
    dc.delete_dataset(ds.dataset.name, force=True)


@pytest.fixture
def numbers_table(warehouse, numbers_ds) -> Generator[sqlalchemy.Table, None, None]:
    table_name = warehouse.dataset_table_name(numbers_ds, numbers_ds.latest_version)
    yield warehouse.get_table(table_name)


@pytest.fixture
def mock_parquet_data(parquet_data, dog_entries, version="1.0.0"):
    return parquet_data(dog_entries(version))


@pytest.fixture
def mock_parquet_data_cloud(parquet_data, dog_entries, cloud_test_catalog):
    src_uri = cloud_test_catalog.src_uri
    return parquet_data(dog_entries("1.0.0"), src_uri)


@pytest.fixture
def fetched_bytes(monkeypatch):
    from adlfs.spec import AzureBlobFile
    from gcsfs import GCSFileSystem
    from s3fs.core import S3File

    from datachain.client.fsspec import _CheckedFile

    fetched = [0, 0]
    for cls in (S3File, AzureBlobFile, _CheckedFile):

        def fetch_range(self, *args, _orig=cls._fetch_range, **kwargs):
            data = _orig(self, *args, **kwargs)
            fetched[0] += len(data)
            fetched[1] += 1
            return data

        monkeypatch.setattr(cls, "_fetch_range", fetch_range)
    # GCS full reads can bypass GCSFile._fetch_range.
    original_call = GCSFileSystem._call

    async def call(self, method, *args, **kwargs):
        response = await original_call(self, method, *args, **kwargs)
        if method == "GET" and not kwargs.get("json_out"):
            fetched[0] += len(response[1])
            fetched[1] += 1
        return response

    monkeypatch.setattr(GCSFileSystem, "_call", call)
    return fetched


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def send_head(self):
        # Close the file before the body goes out, so tests can delete it on Windows
        f = super().send_head()
        if f is None or isinstance(f, io.BytesIO) or self.command != "GET":
            return f
        with f:
            return io.BytesIO(f.read())

    def end_headers(self):
        path = Path(self.translate_path(self.path))
        if path.is_file():
            stat = path.stat()
            self.send_header("ETag", f'"{stat.st_mtime_ns:x}-{stat.st_size:x}"')
        super().end_headers()

    def log_message(self, format, *args):
        pass

    def handle_error(self, request, client_address):
        pass


class _RangeHandler(_QuietHandler):
    def send_head(self):
        if not (ranges := self.headers.get("Range")):
            return super().send_head()
        with open(self.translate_path(self.path), "rb") as f:
            data = f.read()
        start, end = map(int, ranges.removeprefix("bytes=").split("-"))
        body = data[start : end + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        return io.BytesIO(body)


class _Server(socketserver.TCPServer):
    request_queue_size = 64  # concurrent reads connect at once


def _serve(directory, handler_class):
    handler = functools.partial(handler_class, directory=str(directory))
    with _Server(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_address[1]}"
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture
def http_server(tmp_path):
    """Serve `tmp_path` over HTTP with range support; yields its base URL."""
    yield from _serve(tmp_path, _RangeHandler)


@pytest.fixture
def http_server_without_ranges(tmp_path):
    """Serve `tmp_path` over HTTP without range support; yields its base URL."""
    yield from _serve(tmp_path, _QuietHandler)


@pytest.fixture
def arrow_reads(monkeypatch):
    from datachain.lib import arrow

    reads = []
    for name in ("read_batches", "filter_batches"):
        fn = getattr(arrow, name)

        def record(ds, *args, _fn=fn, **kw):
            columns = kw.get("columns")
            reads.append(ds.schema.names if columns is None else columns)
            return _fn(ds, *args, **kw)

        monkeypatch.setattr(arrow, name, record)
    return reads
