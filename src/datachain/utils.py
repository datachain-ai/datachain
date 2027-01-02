import codecs
import glob
import io
import locale
import logging
import numbers
import os
import os.path as osp
import random
import re
import sys
import threading
import time
import tokenize
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, TypeVar

import cloudpickle
import platformdirs
from dateutil.parser import isoparse
from pydantic import BaseModel

if TYPE_CHECKING:
    from typing import Self

    import pandas as pd

    from datachain.dataset import DatasetDependency


DEFAULT_BATCH_SIZE = 2000

logger = logging.getLogger("datachain")


NUL = b"\0"
TIME_ZERO = datetime.fromtimestamp(0, tz=UTC)

APPNAME = "datachain"
APPAUTHOR = "iterative"
ENV_DATACHAIN_SYSTEM_CONFIG_DIR = "DATACHAIN_SYSTEM_CONFIG_DIR"
ENV_DATACHAIN_GLOBAL_CONFIG_DIR = "DATACHAIN_GLOBAL_CONFIG_DIR"
STUDIO_URL = "https://studio.datachain.ai"


T = TypeVar("T")


def internal(obj: T) -> T:
    """Leave `obj` out of the API reference. Does nothing at runtime.

    Put it right above `def`, below `@property` or `@classmethod`.
    """
    return obj


def parent_path(path: str) -> str:
    return path.rpartition("/")[0]


class DataChainDir:
    DEFAULT = ".datachain"
    CACHE = "cache"
    TMP = "tmp"
    DB = "db"
    CONFIG = "config"
    ENV_VAR = "DATACHAIN_DIR"
    ENV_VAR_DATACHAIN_ROOT = "DATACHAIN_ROOT_DIR"

    def __init__(
        self,
        root: str | None = None,
        cache: str | None = None,
        tmp: str | None = None,
        db: str | None = None,
        config: str | None = None,
    ) -> None:
        if root is None:
            root = os.environ.get(self.ENV_VAR)
        self.root = osp.abspath(root) if root is not None else self.default_root()
        self.cache = (
            osp.abspath(cache) if cache is not None else osp.join(self.root, self.CACHE)
        )
        self.tmp = (
            osp.abspath(tmp) if tmp is not None else osp.join(self.root, self.TMP)
        )
        self.db = osp.abspath(db) if db is not None else osp.join(self.root, self.DB)
        self.config = (
            osp.abspath(config)
            if config is not None
            else osp.join(self.root, self.CONFIG)
        )

    def init(self):
        os.makedirs(self.root, exist_ok=True)
        os.makedirs(self.cache, exist_ok=True)
        os.makedirs(self.tmp, exist_ok=True)
        os.makedirs(osp.split(self.db)[0], exist_ok=True)
        os.makedirs(osp.split(self.config)[0], exist_ok=True)

    @classmethod
    def project_root(
        cls, root: str | None = None, db: str | None = None, *, check_db: bool = True
    ) -> str | None:
        from datachain.fs.utils import is_subpath

        r = osp.abspath(root) if root else None
        for d in () if r else (cwd := Path(os.getcwd()), *cwd.parents):
            if osp.exists(d / ".git"):
                r = str(d)
                break
        if not (r and check_db):
            return r
        p = cls().db if db is None else db
        ok = p not in ("", ":memory:") and is_subpath(osp.realpath(r), osp.realpath(p))
        return r if ok else None

    @classmethod
    def default_root(cls) -> str:
        try:
            root_dir = os.environ[cls.ENV_VAR_DATACHAIN_ROOT]
        except KeyError:
            root_dir = os.getcwd()
            cwd = Path(root_dir)
            nearest = None
            for directory in (cwd, *cwd.parents):
                datachain_dir = directory / cls.DEFAULT
                if nearest is None and (
                    osp.isfile(datachain_dir / cls.DB)
                    or osp.isfile(datachain_dir / cls.CONFIG)
                ):
                    nearest = datachain_dir
                # Only reuse ancestor state inside a containing Git project.
                # Worktrees and submodules use a .git file instead of a directory.
                if osp.exists(directory / ".git"):
                    return str(nearest or datachain_dir)

        return osp.join(root_dir, cls.DEFAULT)

    @classmethod
    def find(cls, create: bool = True) -> "Self":
        instance = cls()
        if not osp.isdir(instance.root):
            if create:
                instance.init()
            else:
                raise NotADirectoryError(instance.root)
        return instance


@contextmanager
def interprocess_file_lock(
    lock_path: str,
    *,
    wait_message: str | None = None,
    timeout: float = -1,
) -> Iterator[None]:
    """Acquire an inter-process lock backed by a file.

    Intended for local-only concurrency control (multiple CLI processes sharing
    the same DataChainDir). Locks are released automatically by the OS when the
    process exits, including on SIGKILL.

    Uses `filelock.FileLock` (OS-level file locking).
    """

    from filelock import FileLock, Timeout

    lock_dir = osp.dirname(lock_path)
    if lock_dir:
        os.makedirs(lock_dir, exist_ok=True)
    lock = FileLock(lock_path)
    pid_path = f"{lock_path}.pid"

    def _read_pid() -> int | None:
        try:
            with open(pid_path, encoding="utf-8") as f:
                raw = f.read().strip()
            return int(raw) if raw else None
        except Exception:  # noqa: BLE001
            return None

    def _write_pid() -> None:
        try:
            with open(pid_path, "w", encoding="utf-8") as f:
                f.write(str(os.getpid()))
        except Exception:
            logger.debug(
                "Failed to write PID into lock file %s",
                pid_path,
                exc_info=True,
            )

    def _print_wait_hint(pid: int | None) -> None:
        if not wait_message:
            return
        pid_str = f" (pid={pid})" if pid is not None else ""
        if pid is not None:
            check_hint = (
                f"If this looks stuck, first check the PID is running "
                f"(e.g. `ps -p {pid}`), then if you are sure no process is "
                f"running delete: {lock_path} (and {pid_path})"
            )
        else:
            check_hint = f"If this looks stuck, delete: {lock_path} (and {pid_path})"
        print(f"{wait_message}{pid_str}\n{check_hint}")

    acquired = False
    try:
        if wait_message:
            try:
                lock.acquire(timeout=0)
            except Timeout:
                _print_wait_hint(_read_pid())
                lock.acquire(timeout=timeout)
        else:
            lock.acquire(timeout=timeout)

        acquired = True
        _write_pid()
        yield
    finally:
        if acquired:
            try:
                os.remove(pid_path)
            except OSError:
                logger.debug(
                    "Failed to remove PID file %s during lock cleanup",
                    pid_path,
                    exc_info=True,
                )
            finally:
                lock.release()


@dataclass
class DatasetIdentifier:
    namespace: str
    project: str
    name: str
    version: str | None

    def __hash__(self):
        return hash(f"{self.namespace}_{self.project}_{self.name}_{self.version}")

    def __eq__(self, other):
        if not isinstance(other, DatasetIdentifier):
            return False
        return (
            self.namespace == other.namespace
            and self.project == other.project
            and self.name == other.name
            and self.version == other.version
        )

    @classmethod
    def from_dataset_dependency(
        cls, dataset_dependency: "DatasetDependency"
    ) -> "DatasetIdentifier":
        return cls(
            namespace=dataset_dependency.namespace,
            project=dataset_dependency.project,
            name=dataset_dependency.name,
            version=dataset_dependency.version,
        )

    def __str__(self) -> str:
        """Format DatasetIdentifier as a string: namespace.project.name@version"""
        dataset_name = ".".join(
            v for v in [self.namespace, self.project, self.name] if v
        )
        if self.version:
            dataset_name += f"@{self.version}"
        return dataset_name


def system_config_dir():
    return os.getenv(ENV_DATACHAIN_SYSTEM_CONFIG_DIR) or platformdirs.site_config_dir(
        APPNAME, APPAUTHOR
    )


def global_config_dir():
    return os.getenv(ENV_DATACHAIN_GLOBAL_CONFIG_DIR) or platformdirs.user_config_dir(
        APPNAME, APPAUTHOR
    )


def time_to_str(dt):
    if isinstance(dt, str):
        dt = isoparse(dt)
    return dt.strftime("%Y-%m-%d %H:%M:%S")


SIZE_SUFFIXES = ["", "K", "M", "G", "T", "P", "E", "Z", "Y", "R", "Q"]


def sizeof_fmt(num, suffix="", si=False):
    power = 1000.0 if si else 1024.0
    for unit in SIZE_SUFFIXES[:-1]:
        if abs(num) < power:
            if not unit:
                return f"{num:4.0f}{suffix}"
            return f"{num:3.1f}{unit}{suffix}"
        num /= power
    return f"{num:.1f}Q{suffix}"


def suffix_to_number(num_str: str) -> int:
    try:
        if len(num_str) > 1:
            suffix = num_str[-1].upper()
            if suffix in SIZE_SUFFIXES:
                suffix_idx = SIZE_SUFFIXES.index(suffix)
                return int(num_str[:-1]) * (1024**suffix_idx)
        return int(num_str)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid number/suffix for: {num_str}") from None


def datachain_paths_join(source_path: str, file_paths: Iterable[str]) -> Iterable[str]:
    source_parts = source_path.rstrip("/").split("/")
    if glob.has_magic(source_parts[-1]):
        # Remove last element if it is a glob match (such as *)
        source_parts.pop()
    source_stripped = "/".join(source_parts)
    return (f"{source_stripped}/{path.lstrip('/')}" for path in file_paths)


# Escape character `sql_escape_like()` inserts before `%` and `_`. A LIKE built
# from its output has to declare the same character to SQL (SQLAlchemy's
# `escape=`), or SQLite treats the backslashes literally and matches nothing.
# `AbstractWarehouse.prefix_match()` does both steps together.
LIKE_ESCAPE_CHAR = "\\"


def sql_escape_like(search: str, escape: str = LIKE_ESCAPE_CHAR) -> str:
    return (
        search.replace(escape, escape * 2)
        .replace("%", f"{escape}%")
        .replace("_", f"{escape}_")
    )


def get_envs_by_prefix(prefix: str) -> dict[str, str]:
    """
    Function that searches env variables by some name prefix and returns
    the ones found, but with prefix being excluded from it's names
    """
    variables: dict[str, str] = {}
    for env_name, env_value in os.environ.items():
        if env_name.startswith(prefix):
            variables[env_name[len(prefix) :]] = env_value

    return variables


_T_co = TypeVar("_T_co", covariant=True)


def _dynamic_batched_core(
    iterable: Iterable[_T_co],
    batch_size: int,
) -> Iterator[list[_T_co]]:
    """Core batching logic that yields lists."""

    batch: list[_T_co] = []

    for item in iterable:
        # Check if adding this item would exceed limits
        if len(batch) >= batch_size and batch:  # Yield current batch if we have one
            yield batch
            batch = []

        batch.append(item)

    # Yield any remaining items
    if batch:
        yield batch


def batched(iterable: Iterable[_T_co], batch_size: int) -> Iterator[tuple[_T_co, ...]]:
    """
    Batch data into tuples of length batch_size.
    The last batch may be shorter.
    """
    yield from (tuple(batch) for batch in _dynamic_batched_core(iterable, batch_size))


def _validate_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


_SCALAR_NUM_TYPES = frozenset({int, float, bool})


def estimate_value_bytes(value: Any) -> int:
    """Cheap approximate memory/wire byte estimate for batch byte budgets."""
    if value is None or isinstance(value, (int, float, datetime)):
        size = 1 if isinstance(value, bool) else 8
    elif isinstance(value, str):
        size = 4 + (len(value) if value.isascii() else len(value.encode("utf-8")))
    elif isinstance(value, (bytes, bytearray, memoryview)):
        size = 4 + len(value)
    elif isinstance(value, (list, tuple)):
        if not value:
            size = 4
        elif set(map(type, value)) <= _SCALAR_NUM_TYPES:
            size = 4 + 24 * len(value)
        else:
            size = 4 + sum(estimate_value_bytes(item) for item in value)
    elif isinstance(value, dict):
        size = 4 + sum(
            estimate_value_bytes(k) + estimate_value_bytes(v) for k, v in value.items()
        )
    elif hasattr(value, "nbytes") and hasattr(value, "dtype"):
        if value.dtype == object:
            size = 4 + sum(estimate_value_bytes(x) for x in value.flat)
        else:
            size = 4 + int(value.nbytes)
    else:
        size = sys.getsizeof(value)
    return size


def estimate_row_bytes(row: Sequence[Any]) -> int:
    return 64 + sum(estimate_value_bytes(v) for v in row)


def _byte_bounded_batches(
    rows: Iterable[Any],
    row_limit: int,
    byte_limit: int,
    *,
    is_batching: bool = False,
    row_overhead: int = 0,
) -> Iterator[list[Any]]:
    batch: list[Any] = []
    row_count = byte_count = 0
    for item in rows:
        item_rows = len(item) if is_batching else 1
        item_bytes = (
            sum(row_overhead + sum(estimate_value_bytes(v) for v in r) for r in item)
            if is_batching
            else row_overhead + sum(estimate_value_bytes(v) for v in item)
        )
        if batch and (
            row_count + item_rows > row_limit or byte_count + item_bytes > byte_limit
        ):
            yield batch
            batch, row_count, byte_count = [], 0, 0
        batch.append(item)
        row_count += item_rows
        byte_count += item_bytes
        if row_count >= row_limit or byte_count >= byte_limit:
            yield batch
            batch, row_count, byte_count = [], 0, 0
    if batch:
        yield batch


def row_batcher(
    chunk_size: int, max_batch_bytes: int | None
) -> Callable[[Iterable[tuple[Any, ...]]], Iterator[Sequence[tuple[Any, ...]]]]:
    chunk_size = _validate_positive_int("chunk_size", chunk_size)
    if max_batch_bytes is None:
        return partial(batched, batch_size=chunk_size)
    byte_limit = _validate_positive_int("max_batch_bytes", max_batch_bytes)
    return partial(_byte_bounded_batches, row_limit=chunk_size, byte_limit=byte_limit)


def flatten(items):
    for item in items:
        if isinstance(item, (list, tuple)):
            yield from item
        else:
            yield item


def retry_with_backoff(retries=5, backoff_sec=1, errors=(Exception,)):
    def retry(f):
        def wrapper(*args, **kwargs):
            num_tried = 0
            while True:
                try:
                    return f(*args, **kwargs)
                except errors:
                    if num_tried == retries:
                        raise
                    sleep = (
                        backoff_sec * 2** num_tried + random.uniform(0, 1)  # noqa: S311
                    )
                    logger.exception(
                        "Error in %s, retrying in %ds, attempt %d",
                        f.__name__,
                        sleep,
                        num_tried,
                    )
                    time.sleep(sleep)
                    num_tried += 1

        return wrapper

    return retry


def determine_workers(
    workers: bool | int,
    rows_total: int | None = None,
) -> bool | int:
    """Determine the number of workers to use for distributed processing."""
    if rows_total is not None and rows_total <= 1:
        # Disable distributed processing if there is no rows or only one row.
        return False
    if (
        workers is False
        and os.environ.get("DATACHAIN_DISTRIBUTED")
        and os.environ.get("DATACHAIN_SETTINGS_WORKERS")
    ):
        # Enable distributed processing by default if the module is available,
        # and a default number of workers is provided.
        workers = int(os.environ["DATACHAIN_SETTINGS_WORKERS"])
    if not workers or workers <= 0:
        return False
    return workers


def determine_processes(
    parallel: bool | int | None = None,
    rows_total: int | None = None,
) -> bool | int:
    """Determine the number of processes to use for parallel processing."""
    if rows_total is not None and rows_total <= 1:
        # Disable parallel processing if there is no rows or only one row.
        return False
    if parallel is None and os.environ.get("DATACHAIN_SETTINGS_PARALLEL") is not None:
        parallel = int(os.environ["DATACHAIN_SETTINGS_PARALLEL"])
    if parallel is None or parallel is False or parallel == 0:
        return False
    if parallel is True:
        return True
    if parallel < 0:
        return True
    if parallel == 1:
        # Disable parallel processing if only one process is requested.
        return False
    return parallel


def _cpu_quotas(
    root: str = "/sys/fs/cgroup", membership: str = "/proc/self/cgroup"
) -> list[tuple[int, int]]:
    """``(quota, period)`` of each cgroup this process is in, and their parents."""
    quotas = []
    with suppress(OSError, ValueError):
        for line in Path(membership).read_text().splitlines():
            try:
                _, controllers, path = line.split(":", 2)
            except ValueError:
                continue
            if not controllers:  # v2
                base, files = root, ["cpu.max"]
            elif "cpu" in controllers.split(","):  # v1
                base = os.path.join(root, controllers)
                if not os.path.isdir(base):
                    base = os.path.join(root, "cpu")
                files = ["cpu.cfs_quota_us", "cpu.cfs_period_us"]
            else:
                continue
            parts = [p for p in path.split("/") if p]
            for depth in range(len(parts) + 1):
                folder = os.path.join(base, *parts[:depth])
                with suppress(OSError, ValueError):
                    quota, period = " ".join(
                        Path(folder, name).read_text() for name in files
                    ).split()
                    if quota not in ("max", "-1"):
                        quotas.append((int(quota), int(period)))
    return quotas


def usable_cpu_count() -> int:
    """CPUs this process may use: its affinity, capped by its cgroups' CPU quotas.

    ``os.cpu_count()`` reports the host inside containers; a fractional quota
    rounds up.
    """
    cpus = os.cpu_count() or 1
    with suppress(OSError):
        if hasattr(os, "process_cpu_count"):
            cpus = os.process_cpu_count() or cpus
        elif hasattr(os, "sched_getaffinity"):
            cpus = len(os.sched_getaffinity(0))
    caps = [-(-quota // period) for quota, period in _cpu_quotas() if period > 0]
    return max(min([cpus, *caps]), 1)


def show_df(
    df: "pd.DataFrame", collapse_columns: bool = True, system_columns: bool = False
) -> None:
    import pandas as pd

    if df.empty:
        return

    options: list[Any] = ["display.show_dimensions", False, "display.min_rows", 0]
    if not collapse_columns:
        options.extend(("display.max_columns", None))  # show all columns
        options.extend(("display.max_colwidth", None))  # do not truncate cells
        options.extend(("display.width", None))  #  do not truncate table

    if not system_columns:
        df.drop(
            columns=[
                "dir_type",
                "etag",
                "is_deleted",
                "is_latest",
                "last_modified",
                "md5",
                "size",
                "version",
            ],
            inplace=True,
            errors="ignore",
        )

    with pd.option_context("display.max_rows", None, *options):  # show all rows
        print(df)


def inside_colab() -> bool:
    try:
        from google import colab  # type: ignore[attr-defined]  # noqa: F401
    except ImportError:
        return False
    return True


def inside_notebook() -> bool:
    if inside_colab():
        return True

    try:
        shell = get_ipython().__class__.__name__  # type: ignore[name-defined]
    except NameError:
        return False

    if shell == "ZMQInteractiveShell":
        try:
            import IPython  # type: ignore[import-not-found]

            return IPython.__version__ >= "6.0.0"
        except ImportError:
            return False

    return False


def get_all_subclasses(cls):
    """Return all subclasses of a given class.
    Can return duplicates due to multiple inheritance."""
    for subclass in cls.__subclasses__():
        yield from get_all_subclasses(subclass)
        yield subclass


def filtered_cloudpickle_dumps(obj: Any) -> bytes:
    """Equivalent to cloudpickle.dumps, but this supports Pydantic models."""
    model_namespaces = {}

    with io.BytesIO() as f:
        pickler = cloudpickle.CloudPickler(f)

        for model_class in get_all_subclasses(BaseModel):
            # This "is not None" check is needed, because due to multiple inheritance,
            # it is theoretically possible to get the same class twice from
            # get_all_subclasses.
            if model_class.__pydantic_parent_namespace__ is not None:
                # __pydantic_parent_namespace__ can contain many unnecessary and
                # unpickleable entities, so should be removed for serialization.
                model_namespaces[model_class] = (
                    model_class.__pydantic_parent_namespace__
                )
                model_class.__pydantic_parent_namespace__ = None

        try:
            pickler.dump(obj)
            return f.getvalue()
        finally:
            for model_class, namespace in model_namespaces.items():
                # Restore original __pydantic_parent_namespace__ locally.
                model_class.__pydantic_parent_namespace__ = namespace


def uses_glob(path: str) -> bool:
    """Checks if some URI path has glob syntax in it"""
    return glob.has_magic(os.path.basename(os.path.normpath(path)))


def checkpoints_enabled(ephemeral: bool = False) -> bool:
    """Whether checkpoints are enabled in the current execution context.

    Checkpoints are disabled only in ephemeral mode (no persistent metastore
    objects). Concurrent execution (user threads/subprocesses) is safe -
    each chain has its own deterministic hash seeded from its starting
    dataset, so concurrent saves don't interfere.
    """
    return not ephemeral


def env2bool(var, undefined=False):
    """
    undefined: return value if env var is unset
    """
    var = os.getenv(var, None)
    if var is None:
        return undefined
    return bool(re.search("1|y|yes|true", var, flags=re.IGNORECASE))


def nested_dict_path_set(
    data: dict[str, Any], path: Sequence[str], value: Any
) -> dict[str, Any]:
    """Sets a value inside a nested dict based on the list of dict keys as a path,
    and will create sub-dicts as needed to set the value."""
    sub_data = data
    for element in path[:-1]:
        if element not in sub_data:
            sub_data[element] = {}
        sub_data = sub_data[element]
    sub_data[path[len(path) - 1]] = value
    return data


def row_to_nested_dict(
    headers: Iterable[Sequence[str]], row: Iterable[Any]
) -> dict[str, Any]:
    """Converts a row to a nested dict based on the provided headers."""
    result: dict[str, Any] = {}
    for h, v in zip(headers, row, strict=False):
        nested_dict_path_set(result, h, v)
    return result


@contextmanager
def safe_closing(thing: T) -> Iterator[T]:
    try:
        yield thing
    finally:
        if hasattr(thing, "close"):
            thing.close()  # type: ignore[attr-defined]


def getenv_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.lower() in ("1", "true", "yes", "on")


def ensure_sequence(x) -> Sequence:
    if isinstance(x, Sequence) and not isinstance(x, (str, bytes)):
        return x
    return [x]


_K = TypeVar("_K")
_V = TypeVar("_V")


class BoundedLRU(Generic[_K, _V]):
    """Thread-safe bounded LRU cache with optional external lock."""

    def __init__(
        self, maxsize: int, *, lock: AbstractContextManager[Any] | None = None
    ) -> None:
        self._maxsize = maxsize
        self._lock: AbstractContextManager[Any] = (
            lock if lock is not None else threading.RLock()
        )
        self._data: OrderedDict[_K, _V] = OrderedDict()

    def get(self, key: _K) -> _V | None:
        with self._lock:
            val = self._data.get(key)
            if val is not None:
                self._data.move_to_end(key)
            return val

    def put(self, key: _K, value: _V) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self._maxsize:
                self._data.popitem(last=False)

    def delete_where(self, predicate: Callable[[_K], bool]) -> None:
        with self._lock:
            for key in [k for k in self._data if predicate(k)]:
                self._data.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def __iter__(self) -> Iterator[_K]:
        with self._lock:
            return iter(list(self._data))


_CODING_LINE = re.compile(
    r"\A((?:[ \t\f]*(?:#.*)?\n)??[ \t\f]*#.*?coding[:=][ \t]*)[-\w.]+"
)


def read_source(path: str, errors: str = "strict") -> str:
    """Read a script or a config file in the encoding it was saved in.

    Same order as pip: BOM, `# coding:` line, UTF-8, system encoding. The text
    is stored and sent as UTF-8, so a `# coding:` line is changed to match.
    """
    with open(path, "rb") as f:
        data = f.read()
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        encoding = "utf-16"
    else:
        try:
            encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
            data.decode(encoding)
        except (SyntaxError, UnicodeDecodeError):
            encoding = locale.getencoding()
    with io.TextIOWrapper(io.BytesIO(data), encoding, errors) as text:
        return _CODING_LINE.sub(r"\1utf-8", text.read(), count=1)
