import dataclasses
import io
import math
import os
import posixpath
import subprocess
import sys
import tarfile
from collections.abc import Callable, Mapping
from contextlib import ExitStack, contextmanager
from datetime import date
from pathlib import Path
from string import printable
from tarfile import DIRTYPE, TarInfo
from time import sleep, time
from typing import Any

import pytest
import sqlalchemy as sa
from PIL import Image
from sqlalchemy.engine.default import DefaultDialect
from upath.implementations.cloud import CloudPath

import datachain as dc
from datachain.catalog.catalog import Catalog
from datachain.config import Config, ConfigLevel
from datachain.dataset import DatasetDependency, DatasetRecord
from datachain.lib.tar import process_tar
from datachain.query import C
from datachain.remote.credentials import Login, add_login, load_logins
from datachain.utils import STUDIO_URL

DEFAULT_TREE: dict[str, Any] = {
    "description": "Cats and Dogs",
    "cats": {
        "cat1": "meow",
        "cat2": "mrow",
    },
    "dogs": {
        "dog1": "woof",
        "dog2": "arf",
        "dog3": "bark",
        "others": {"dog4": "ruff"},
    },
}

# Need to run in a distributed mode to at least have a decent amount of tasks
# Has the same structure as the DEFAULT_TREE - cats and dogs
LARGE_TREE: dict[str, Any] = {
    "description": "Cats and Dogs",
    "cats": {f"cat{i}": "a" * i for i in range(1, 128)},
    "dogs": {
        **{f"dogs{i}": "a" * i for i in range(1, 64)},
        "others": {f"dogs{i}": "a" * i for i in range(64, 98)},
    },
}

# Used by test_udf_after_limit (.limit(100)); 256 keeps limit coverage while
# avoiding 1,024 loopback HTTP PUTs that exhaust Windows ephemeral ports.
NUM_TREE = {f"{i:06d}": f"{i}" for i in range(256)}


async def listing_pages(client, prefix="", lo="", hi=None):
    pages, token = [], None
    while True:
        page = await client._list_page(prefix, lo, token, hi)
        pages.append(page)
        if (token := page.token) is None:
            return pages


def _tree_files(tree, prefix=""):
    for key, value in tree.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            yield from _tree_files(value, f"{name}/")
        elif isinstance(value, str):
            yield name, value.encode("utf-8")
        elif isinstance(value, bytes):
            yield name, value
        else:
            raise TypeError(f"{value=}")


def instantiate_tree(path, tree):
    if isinstance(path, CloudPath):
        files = {str(path / name): data for name, data in _tree_files(tree)}
        path.fs.pipe(files, batch_size=8)
        return

    for key, value in tree.items():
        if isinstance(value, str):
            (path / key).write_text(value)
        elif isinstance(value, bytes):
            (path / key).write_bytes(value)
        elif isinstance(value, dict):
            (path / key).mkdir()
            instantiate_tree(path / key, value)
        else:
            raise TypeError(f"{value=}")


def tree_from_path(path, binary=False):
    tree = {}
    for child in path.iterdir():
        if child.is_dir():
            tree[child.name] = tree_from_path(child, binary)
        else:  # noqa: PLR5501
            if binary:
                tree[child.name] = child.read_bytes()
            else:
                tree[child.name] = child.read_text()
    return tree


def make_tar(tree) -> bytes:
    with io.BytesIO() as tmp:
        with tarfile.open(fileobj=tmp, mode="w") as archive:
            write_tar(tree, archive)
        return tmp.getvalue()


def write_tar(tree, archive, curr_dir=""):
    for key, value in tree.items():
        name = f"{curr_dir}/{key}" if curr_dir else key
        if isinstance(value, str):
            value = value.encode("utf-8")
        if isinstance(value, bytes):
            info = TarInfo(name)
            info.size = len(value)
            f = io.BytesIO(value)
            archive.addfile(info, f)
        elif isinstance(value, dict):
            info = TarInfo(name)
            info.type = DIRTYPE
            archive.addfile(info, io.BytesIO())
            write_tar(value, archive, name)


TARRED_TREE: dict[str, Any] = {"animals.tar": make_tar(DEFAULT_TREE)}


def create_tar_dataset(session, uri: str, ds_name: str) -> dc.DataChain:
    """
    Create a dataset from a storage location containing tar archives and other files.
    The resulting dataset contains both the original files (as regular objects)
    and the tar members (as v-objects).
    """
    chain = dc.read_storage(uri, session=session)
    tar_entries = chain.filter(C("file.path").glob("*.tar")).gen(file=process_tar)
    return chain.union(tar_entries).save(ds_name)


posix_only = pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")


def _is_non_sqlite_metastore_env() -> bool:
    metastore = os.environ.get("DATACHAIN_METASTORE")
    return bool(metastore and not metastore.endswith(".SQLiteMetastore"))


def _is_non_sqlite_warehouse_env() -> bool:
    warehouse = os.environ.get("DATACHAIN_WAREHOUSE")
    return bool(warehouse and not warehouse.endswith(".SQLiteWarehouse"))


def _is_non_sqlite_env() -> bool:
    return _is_non_sqlite_metastore_env() or _is_non_sqlite_warehouse_env()


skip_if_not_sqlite = pytest.mark.skipif(
    _is_non_sqlite_env(),
    reason="This test is not supported on other data storages",
)

skip_if_not_local_warehouse = pytest.mark.skipif(
    _is_non_sqlite_metastore_env(),
    reason="This test requires a local metastore/warehouse",
)


def text_embedding(text: str) -> list[float]:
    """
    Compute a simple text embedding based on character counts.

    These aren't the most meaningful, but will produce a 100-element
    vector of floats between 0 and 1 where texts with similar
    character counts will have similar embeddings. Useful for writing
    unit tests without loading a heavy ML model.
    """
    emb = dict.fromkeys(printable, 0.01)
    for c in text:
        try:
            emb[c] += 1.0
        except KeyError:
            pass
    # sqeeze values between 0 and 1 with an adjusted sigmoid function
    return [2.0 / (1.0 + math.e ** (-x)) - 1.0 for x in emb.values()]


def dataset_dependency_asdict(
    dep: DatasetDependency | None,
) -> dict[str, Any] | None:
    """
    Converting to dict with making sure we don't have any additional fields
    that could've been added with subclasses
    """
    if not dep:
        return None
    parsed = {
        k: dataclasses.asdict(dep)[k] for k in DatasetDependency.__dataclass_fields__
    }

    if dep.dependencies:
        parsed["dependencies"] = [
            dataset_dependency_asdict(d) for d in dep.dependencies
        ]

    return parsed


def wait_for_condition(
    callback: Callable,
    message: str,
    check_interval: float = 0.01,
    timeout: float = 1.0,
) -> Any:
    start_time = time()
    while time() - start_time < timeout:
        result = callback()
        if result:
            return result
        sleep(check_interval)
    raise TimeoutError(f"Timeout expired while waiting for: {message}")


def e2e_subprocess_env(catalog: Catalog) -> dict[str, str]:
    # Strip AWS_* so the subprocess talks to real public S3 instead of inheriting
    # moto/pytest-servers credentials and region from cloud-emulator fixtures
    # that ran earlier in the same pytest process.
    env = {k: v for k, v in os.environ.items() if not k.startswith("AWS_")}
    env["DATACHAIN__METASTORE"] = catalog.metastore.serialize()
    env["DATACHAIN__WAREHOUSE"] = catalog.warehouse.serialize()
    # Silence google-api-core's Python-version-deprecation FutureWarning so it does
    # not pollute subprocess stderr (it only appears on older Python versions and
    # would otherwise trip e2e assertions that check stderr for warnings).
    python_warnings = "ignore::FutureWarning:google.api_core._python_version_support"
    if existing := env.get("PYTHONWARNINGS"):
        python_warnings = f"{existing},{python_warnings}"
    env["PYTHONWARNINGS"] = python_warnings
    return env


def run_test_subprocess(command, env: dict[str, str], capture_output: bool = True):
    stdout = subprocess.PIPE if capture_output else None
    stderr = subprocess.PIPE if capture_output else None

    if sys.platform == "win32":
        return subprocess.Popen(  # noqa: S603
            command,
            shell=False,
            encoding="utf-8",
            stdout=stdout,
            stderr=stderr,
            env=env,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )

    return subprocess.Popen(  # noqa: S603
        command,
        shell=False,
        encoding="utf-8",
        stdout=stdout,
        stderr=stderr,
        env=env,
        start_new_session=True,
    )


def wait_for_test_subprocess(proc, timeout: float = 60):
    """Wait for a subprocess to finish with timeout and diagnostic output."""
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate()
        raise AssertionError(
            f"Subprocess timed out after {timeout}s\n"
            f"stdout: {(stdout or '').strip()}\n"
            f"stderr: {(stderr or '').strip()}"
        ) from None
    return proc.returncode, stdout or "", stderr or ""


def wait_for_test_signal_file(
    proc,
    signal_file,
    timeout: float = 30,
    poll_interval: float = 0.05,
):
    """Wait for a subprocess to create a signal file before continuing."""
    deadline = time() + timeout
    while not signal_file.exists():
        if proc.poll() is not None:
            _, stdout, stderr = wait_for_test_subprocess(proc, timeout=1)
            raise AssertionError(
                f"Subprocess exited early (code {proc.returncode})\n"
                f"stdout: {stdout}\n"
                f"stderr: {stderr}"
            )
        if time() >= deadline:
            proc.kill()
            _, stdout, stderr = wait_for_test_subprocess(proc, timeout=1)
            raise AssertionError(
                f"Subprocess did not create signal file within {timeout}s\n"
                f"stdout: {stdout}\n"
                f"stderr: {stderr}"
            )
        sleep(poll_interval)


def assert_row_names(
    catalog: Catalog, dataset: DatasetRecord, version: str, expected_names: set
) -> None:
    dataset_rows = catalog.ls_dataset_rows(dataset, version, limit=20)
    assert dataset_rows
    assert dataset.has_version(version)
    preview = dataset.get_version(version).preview
    assert preview

    assert {r["file__path"] for r in dataset_rows} == {
        r.get("file__path") for r in preview
    }
    assert {posixpath.basename(r["file__path"]) for r in dataset_rows} == expected_names


def images_equal(img1: Image.Image, img2: Image.Image):
    """Checks if two image objects have exactly the same data"""
    # TODO: Remove conditional when Pillow>=12.1.0 is acceptable as minimum
    # version get_flattened_data() was added in Pillow 12.1.0 as replacement
    # for deprecated getdata()
    if hasattr(img1, "get_flattened_data"):
        return img1.get_flattened_data() == img2.get_flattened_data()  # type: ignore[attr-defined]
    return list(img1.getdata()) == list(img2.getdata())


def sorted_dicts(list_of_dicts, *keys):
    return sorted(list_of_dicts, key=lambda x: tuple(x[k] for k in keys))


class ANY_VALUE:  # noqa: N801, PLW1641
    """A helper object that compares equal to any value from the list."""

    def __init__(self, *args):
        self.values = args

    def __eq__(self, other) -> bool:
        return other in self.values

    def __ne__(self, other) -> bool:
        return other not in self.values

    def __repr__(self) -> str:
        return f"<ANY_VALUE: {', '.join(repr(val) for val in self.values)}>"


def sort_df(df):
    """Sorts dataframe by all columns"""
    return df.sort_values(by=df.columns.tolist()).reset_index(drop=True)


def df_equal(df1, df2) -> bool:
    """Helper function to check if two dataframes are equal regardless of ordering"""
    return sort_df(df1).equals(sort_df(df2))


def is_sha256_hex(s: str) -> bool:
    """Check if string is a valid SHA256 hex digest."""
    return len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def table_row_count(db, table_name) -> int | None:
    if not db.has_table(table_name):
        return None
    query = sa.select(sa.func.count()).select_from(sa.table(table_name))
    return next(db.execute(query), (None,))[0]


def reset_session_job_state():
    """
    Reset job state for testing purposes.
    Useful for simulating multiple script runs.
    """
    import atexit

    from datachain.query.session import Session

    atexit.unregister(Session._finalize_job_at_exit)

    # Clear job state (class-level attributes)
    Session._CURRENT_JOB = None
    Session._JOB_STATUS = None
    Session._OWNS_JOB = None
    Session._JOB_HOOKS_REGISTERED = False
    Session._JOB_SESSION = None

    # Clear DATACHAIN_JOB_ID env var to allow new job creation on next run
    # This is important for studio/SaaS mode where job_id comes from env var
    os.environ.pop("DATACHAIN_JOB_ID", None)


def set_studio(level: ConfigLevel, **values: str) -> None:
    """Replace the `[studio]` section of the config at this level."""
    with Config(level).edit() as conf:
        conf["studio"] = values


def saved_tokens() -> list[str]:
    return [login.token for login in load_logins()]


def studio_login(
    token: str = "isat_access_token",  # noqa: S107
    default_team: str | None = None,
    url: str = STUDIO_URL,
    teams: list[str] | None = None,
    expires: date | None = None,
    name: str | None = None,
) -> None:
    """Save a Studio login and, if given, the default team in the user's config."""
    add_login(Login(url=url, token=token, teams=teams, name=name, expires=expires))
    if default_team is not None:
        with Config(ConfigLevel.GLOBAL).edit() as conf:
            studio = conf.get("studio", {})
            studio["team"] = default_team
            conf["studio"] = studio


def assert_registered_preview(chain: dc.DataChain) -> list[dict]:
    from datachain import json

    assert chain.name is not None
    assert chain.version is not None
    version = chain.session.catalog.get_dataset(
        chain.name, versions=[chain.version], include_preview=True
    ).get_version(chain.version)
    query = chain.settings(sys=True).limit(20)._query
    with query.as_iterable() as rows:
        first = [dict(zip(rows.columns, r, strict=True)) for r in rows]
    assert version.preview == (
        json.loads(json.dumps(first, serialize_bytes=True)) or None
    )
    return version.preview or []


def nest_parquet(path, **kwargs) -> None:
    # Rewrites a flat DataChain Parquet file in format 3: each model as a struct.
    import pyarrow as pa
    import pyarrow.parquet as pq

    def nest(columns: dict) -> pa.Table:
        groups: dict[str, dict] = {}
        for name, column in columns.items():
            head, _, rest = name.partition(".")
            groups.setdefault(head, {})[rest] = column
        return pa.table(
            {
                head: group[""] if "" in group else nest(group).to_struct_array()
                for head, group in groups.items()
            }
        )

    table = pq.read_table(path)
    metadata = {**table.schema.metadata, b"DataChain format version": b"3"}
    nested = nest({n: table[n] for n in table.column_names})
    pq.write_table(nested.replace_schema_metadata(metadata), path, **kwargs)


def clickhouse_dialect() -> DefaultDialect:
    """Return the real ClickHouse SQLAlchemy dialect when installed, else a stub."""
    try:
        from clickhouse_sqlalchemy.drivers.base import ClickHouseDialect
    except ImportError:
        return type(
            "_ClickHouseTestDialect", (DefaultDialect,), {"name": "clickhouse"}
        )()
    return ClickHouseDialect()


@contextmanager
def unnarrowed():
    from datachain.query import pushdown

    with pytest.MonkeyPatch.context() as m:
        m.setattr(pushdown, "build_request", lambda *_, **__: None)
        yield


def _unordered_list_equal(
    a: list[Any], b: list[Any], *, float_tol: float = 1e-9
) -> bool:
    if len(a) != len(b):
        return False
    buckets: dict[Any, list[int]] = {}
    for idx, item in enumerate(b):
        try:
            buckets.setdefault(item, []).append(idx)
        except TypeError:
            pass
    used = [False] * len(b)
    remaining_a: list[Any] = []
    for item in a:
        try:
            bucket = buckets.get(item)
        except TypeError:
            bucket = None
        if bucket:
            matched = False
            for pos, idx in enumerate(bucket):
                if _values_equal(item, b[idx], ordered=True, float_tol=float_tol):
                    used[idx] = True
                    bucket.pop(pos)
                    matched = True
                    break
            if matched:
                continue
        remaining_a.append(item)
    remaining_b = [b[i] for i, is_used in enumerate(used) if not is_used]
    if len(remaining_a) != len(remaining_b):
        return False
    used_rem = [False] * len(remaining_b)
    for item in remaining_a:
        for idx, candidate in enumerate(remaining_b):
            if not used_rem[idx] and _values_equal(
                item, candidate, ordered=True, float_tol=float_tol
            ):
                used_rem[idx] = True
                break
        else:
            return False
    return True


def _values_equal(
    a: Any, b: Any, *, ordered: bool = True, float_tol: float = 1e-9
) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or math.isclose(
            a, b, rel_tol=float_tol, abs_tol=float_tol
        )
    if type(a) is not type(b):
        return False
    if isinstance(a, Mapping):
        return a.keys() == b.keys() and all(
            _values_equal(a[k], b[k], ordered=ordered, float_tol=float_tol) for k in a
        )
    if isinstance(a, (list, tuple)):
        if isinstance(a, list) and not ordered:
            return _unordered_list_equal(a, b, float_tol=float_tol)
        return len(a) == len(b) and all(
            _values_equal(x, y, ordered=True, float_tol=float_tol)
            for x, y in zip(a, b, strict=True)
        )
    return a == b


def run_differential_warehouse(
    run_fn: Callable[[Any], Any],
    warehouse_factories: dict[str, Callable[[], Any]],
    *,
    tmp_path: Path | None = None,
    ordered: bool = True,
    float_tol: float = 1e-9,
) -> dict[str, Any]:
    """Run ``run_fn(session)`` on each warehouse and assert equal results."""
    import atexit
    import re
    import tempfile

    from datachain.data_storage.sqlite import SQLiteMetastore
    from datachain.query.session import Session

    if len(warehouse_factories) < 2:
        raise ValueError(
            "run_differential_warehouse requires at least 2 warehouse backends"
        )

    prev_job = Session._CURRENT_JOB
    prev_status = Session._JOB_STATUS
    prev_owns = Session._OWNS_JOB
    prev_hooks = Session._JOB_HOOKS_REGISTERED
    prev_session = Session._JOB_SESSION
    prev_env = os.environ.get("DATACHAIN_JOB_ID")

    results: dict[str, Any] = {}
    try:
        with ExitStack() as stack:
            base_dir = (
                Path(tmp_path)
                if tmp_path is not None
                else Path(stack.enter_context(tempfile.TemporaryDirectory()))
            )
            for idx, (name, make_warehouse) in enumerate(warehouse_factories.items()):
                safe_name = re.sub(r"[^0-9a-zA-Z]", "", name) or f"wh{idx}"
                run_dir = base_dir / f"{idx}_{safe_name}"
                run_dir.mkdir(parents=True, exist_ok=True)
                session_name = f"diff{safe_name}"

                reset_session_job_state()
                metastore = SQLiteMetastore(db_file=str(run_dir / "metastore.db"))
                wh = None
                try:
                    wh = make_warehouse()
                    with (
                        metastore,
                        wh,
                        Catalog(metastore=metastore, warehouse=wh) as cat,
                        Session(session_name, catalog=cat) as session,
                    ):
                        results[name] = run_fn(session)
                finally:
                    try:
                        Session.cleanup_for_tests()
                    finally:
                        reset_session_job_state()
                        if wh is not None:
                            wh.close_on_exit()
                        metastore.close_on_exit()
    finally:
        reset_session_job_state()
        Session._CURRENT_JOB = prev_job
        Session._JOB_STATUS = prev_status
        Session._OWNS_JOB = prev_owns
        Session._JOB_HOOKS_REGISTERED = prev_hooks
        Session._JOB_SESSION = prev_session
        if prev_hooks:
            atexit.register(Session._finalize_job_at_exit)
        if prev_env is not None:
            os.environ["DATACHAIN_JOB_ID"] = prev_env

    names = list(results)
    ref_name = names[0]
    ref = results[ref_name]
    for other_name in names[1:]:
        other = results[other_name]
        assert _values_equal(ref, other, ordered=ordered, float_tol=float_tol), (
            f"Warehouse output mismatch between {ref_name!r} and {other_name!r}:\n"
            f"  {ref_name}: {ref!r}\n"
            f"  {other_name}: {other!r}"
        )
    return results
