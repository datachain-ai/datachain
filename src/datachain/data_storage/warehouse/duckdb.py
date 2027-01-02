import hashlib
import json
import logging
import math
import os
import re
import shutil
import stat
import sys
import tempfile
import threading
import time
import warnings
import weakref
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import contextmanager, suppress
from datetime import datetime
from functools import lru_cache, partial
from typing import TYPE_CHECKING, Any, NamedTuple, cast
from uuid import uuid4

import sqlalchemy as sa
from sqlalchemy import Column, MetaData, Table
from sqlalchemy.schema import CreateIndex, CreateTable, DropTable
from sqlalchemy.sql import func

import datachain.sql.duckdb
from datachain.data_storage import codec as dc_codec
from datachain.data_storage.db_engine import DatabaseEngine
from datachain.data_storage.schema import PARTITION_COLUMN_ID, DataTable, Schema
from datachain.data_storage.warehouse.base import (
    SELECT_BATCH_SIZE,
    AbstractWarehouse,
    UnnestColumnSpec,
)
from datachain.data_storage.warehouse.writer import ID_BITS, LEDGER_COLUMNS
from datachain.dataset import DatasetRecord, DatasetStatus, StorageURI
from datachain.error import (
    DataChainError,
    DatasetNotFoundError,
    TableMissingError,
    TableRenameError,
)
from datachain.progress import tqdm
from datachain.sql import types as dc_types
from datachain.sql.duckdb import duckdb_dialect
from datachain.sql.duckdb.base import (
    RAND_INT_SQL,
    DeriveSysRand,
    escape_glob_sql,
    quote_ident,
    sql_str_literal,
)
from datachain.utils import BoundedLRU, DataChainDir, interprocess_file_lock

if TYPE_CHECKING:
    import pyarrow as pa
    from sqlalchemy.sql._typing import _FromClauseArgument, _OnClauseArgument
    from sqlalchemy.sql.elements import ClauseElement, ColumnElement
    from sqlalchemy.sql.selectable import FromClause, Select

    from datachain.checkpoint import Checkpoint
    from datachain.data_storage.metastore.base import AbstractMetastore

logger = logging.getLogger("datachain")
datachain.sql.duckdb.setup()
quote = duckdb_dialect.identifier_preparer.quote

_MANAGED_VERSION_TABLE_RE = re.compile(r"^ds_v_(\d+(?:_[0-9a-fA-F]+)?)$")
_VERSION_PARQUET_RE = re.compile(r"^v_(\d+(?:_[0-9a-fA-F]+)?)\.parquet$")
_VERSION_PARQUET_ID_RE = re.compile(r"^v_(\d+)(?:_[0-9a-fA-F]+)?\.parquet$")
_ORPHAN_TMP_PARQUET_RE = re.compile(r"^\.(\d+)_[0-9a-f]{32}\.tmp\.parquet$")
_ORPHAN_TMP_LOCK_RE = re.compile(r"^\.(\d+)_[0-9a-f]{32}\.tmp\.parquet\.lock$")
_SPILL_DIR_RE = re.compile(r"^root_(\d+)_[0-9a-f]{8}$")
_SPILL_LOCK_RE = re.compile(r"^root_(\d+)_[0-9a-f]{8}\.lock$")
_ORPHAN_LOCK_MIN_AGE_SECONDS = 60.0
_STAGING_DIR_PREFIX = ".datachain-staging-"
_ORPHAN_MIN_AGE_SECONDS = 3600.0
_ARROW_INSERT_MIN_ROWS = 16
_APPENDER_MAX_ROWS = 2048
_APPENDER_COLD_MAX_ROWS = 10_000
_LITERAL_INSERT_MAX_ROWS = 512
_LITERAL_INSERT_CHUNK_SIZE = 64
_LITERAL_MAX_BYTES = 4096
_PARQUET_SELECTABLE_CACHE_MAX = 256
_CGROUP_V2_MEMORY_MAX = "/sys/fs/cgroup/memory.max"
_CGROUP_V1_MEMORY_LIMIT = "/sys/fs/cgroup/memory/memory.limit_in_bytes"
_PROC_SELF_CGROUP = "/proc/self/cgroup"
_PROC_SELF_MOUNTINFO = "/proc/self/mountinfo"
_CGROUP_UNLIMITED_SENTINEL = 1 << 60
_MOUNTINFO_OCTAL_RE = re.compile(r"\\([0-7]{3})")
_DUCKDB_MEMORY_LIMIT_ENV = "DATACHAIN_DUCKDB_MEMORY_LIMIT"
_DUCKDB_THREADS_ENV = "DATACHAIN_DUCKDB_THREADS"
_MEMORY_LIMIT_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)?)\s*(B|KB|MB|GB|TB|KiB|MiB|GiB|TiB)\s*$", re.IGNORECASE
)
_LOCK_MARKERS = (
    "could not set lock",
    "conflicting lock",
    "unique file handle conflict",
    "already attached",
    "being used by another process",
    "file is already open",
)


def _parse_bool_arg(value: bool | str | int) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _is_duckdb_lock_error(exc: Exception, duckdb_mod: Any) -> bool:
    riu = getattr(duckdb_mod, "ResourceInUseException", None)
    return (riu is not None and isinstance(exc, riu)) or (
        isinstance(exc, (duckdb_mod.IOException, duckdb_mod.BinderException))
        and any(m in str(exc).lower() for m in _LOCK_MARKERS)
    )


def _is_pid_dead(pid: int) -> bool:  # noqa: PLR0911
    """Return True if process ``pid`` is definitely no longer running."""
    if pid <= 0:
        return True
    if os.name == "nt":
        import ctypes

        win_dll = getattr(ctypes, "WinDLL", None)
        if win_dll is None:
            return False
        k32 = win_dll("kernel32", use_last_error=True)
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_bool, ctypes.c_uint32]
        if not (handle := k32.OpenProcess(0x1000, False, pid)):
            return getattr(ctypes, "get_last_error", lambda: 0)() == 87
        try:
            code = ctypes.c_ulong()
            return (
                bool(k32.GetExitCodeProcess(handle, ctypes.byref(code)))
                and code.value != 259  # STILL_ACTIVE
            )
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except OSError:
        return False
    return False


def _tmp_lock_path(path: str) -> str:
    return f"{path}.lock"


def _acquire_nonblocking_file_lock(lock_path: str) -> Any:
    """Acquire an OS-level lock on ``lock_path`` without blocking.

    Returns the acquired ``FileLock`` or ``None`` if held by another process
    (including across containers sharing a filesystem) or if locking fails.
    """
    from filelock import FileLock, Timeout

    lock = FileLock(lock_path, thread_local=False)
    try:
        lock.acquire(timeout=0)
    except (Timeout, OSError):
        return None
    return lock


def _release_and_unlink_lock(lock: Any, lock_path: str | None) -> None:
    if lock is None:
        return
    if os.name != "nt":
        # Unlink while still holding flock on POSIX so no concurrent cleaner can
        # acquire the same inode before pathname removal.
        if lock_path:
            with suppress(OSError):
                os.unlink(lock_path)
        with suppress(Exception):
            lock.release()
    else:
        with suppress(Exception):
            lock.release()
        if lock_path:
            with suppress(OSError):
                os.unlink(lock_path)


def _cleanup_stale_lock_file(lock_path: str, target_path: str) -> None:
    """Unlink an orphaned ``.lock`` file once its target is gone and age >= 60s."""
    if os.path.exists(target_path):
        return
    try:
        st = os.lstat(lock_path)
    except OSError:
        return
    if (time.time() - st.st_mtime) < _ORPHAN_LOCK_MIN_AGE_SECONDS:
        return
    lock = _acquire_nonblocking_file_lock(lock_path)
    if lock is None:
        return
    try:
        if os.path.exists(target_path):
            lock.release()
            lock = None
            return
    finally:
        _release_and_unlink_lock(lock, lock_path)


def _cleanup_stale_spill_dirs(temp_dir: str | None) -> int:
    if not temp_dir or not os.path.isdir(temp_dir):
        return 0
    removed = 0
    with suppress(OSError):
        for name in os.listdir(temp_dir):
            path = os.path.join(temp_dir, name)
            if m := _SPILL_DIR_RE.match(name):
                lock_path = _tmp_lock_path(path)
                if os.path.exists(lock_path):
                    lock = _acquire_nonblocking_file_lock(lock_path)
                    if lock is None:
                        continue
                    try:
                        if os.path.exists(path):
                            shutil.rmtree(path, ignore_errors=True)
                            removed += 1
                    finally:
                        _release_and_unlink_lock(lock, lock_path)
                elif _is_pid_dead(int(m.group(1))) and os.path.exists(path):
                    shutil.rmtree(path, ignore_errors=True)
                    removed += 1
            elif _SPILL_LOCK_RE.match(name):
                _cleanup_stale_lock_file(path, path[:-5])
    return removed


def _cleanup_orphan_tmp_parquets(datasets_dir: str | None) -> int:
    if not datasets_dir or not os.path.isdir(datasets_dir):
        return 0
    removed = 0
    with suppress(OSError):
        for fn in os.listdir(datasets_dir):
            path = os.path.join(datasets_dir, fn)
            if m := _ORPHAN_TMP_PARQUET_RE.match(fn):
                lock_path = _tmp_lock_path(path)
                if os.path.exists(lock_path):
                    lock = _acquire_nonblocking_file_lock(lock_path)
                    if lock is None:
                        continue
                    try:
                        with suppress(OSError):
                            os.unlink(path)
                            removed += 1
                    finally:
                        _release_and_unlink_lock(lock, lock_path)
                elif _is_pid_dead(int(m.group(1))):
                    with suppress(OSError):
                        os.unlink(path)
                        removed += 1
            elif _ORPHAN_TMP_LOCK_RE.match(fn):
                _cleanup_stale_lock_file(path, path[:-5])
    return removed


def _validate_min_age_seconds(min_age_seconds: float) -> None:
    if not math.isfinite(min_age_seconds) or min_age_seconds < 0:
        raise ValueError("min_age_seconds must be a finite non-negative number")


def _resolve_known_version_ids(
    known_version_ids: set[int] | Callable[[], set[int] | None] | None,
) -> set[int] | None:
    if not callable(known_version_ids):
        return known_version_ids
    try:
        return known_version_ids()
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Skipping orphaned dataset Parquet cleanup: failed to query "
            "metastore version IDs: %s",
            exc,
        )
        return None


def _cleanup_orphan_dataset_parquets(
    datasets_dir: str | None,
    *,
    known_version_ids: set[int] | Callable[[], set[int] | None] | None,
    min_age_seconds: float = _ORPHAN_MIN_AGE_SECONDS,
) -> int:
    _validate_min_age_seconds(min_age_seconds)
    if known_version_ids is None or not datasets_dir or not os.path.isdir(datasets_dir):
        return 0
    now = time.time()
    candidates: list[tuple[str, int]] = []
    with suppress(OSError), os.scandir(datasets_dir) as entries:
        for entry in entries:
            if not (m := _VERSION_PARQUET_ID_RE.match(entry.name)):
                continue
            with suppress(OSError):
                if entry.is_file(follow_symlinks=False):
                    st = entry.stat(follow_symlinks=False)
                    if (now - st.st_mtime) >= min_age_seconds:
                        candidates.append((entry.path, int(m.group(1))))
    if not candidates:
        return 0
    resolved_ids = _resolve_known_version_ids(known_version_ids)
    if resolved_ids is None:
        return 0
    removed = 0
    for path, vid in candidates:
        if vid in resolved_ids:
            continue
        with suppress(OSError):
            st = os.lstat(path)
            if (
                stat.S_ISREG(st.st_mode)
                and (time.time() - st.st_mtime) >= min_age_seconds
            ):
                os.unlink(path)
                removed += 1
    return removed


def _newest_tree_mtime(dir_path: str) -> float | None:
    """Return newest lstat mtime across ``dir_path`` and its entries, or ``None``."""
    try:
        newest = os.lstat(dir_path).st_mtime
    except OSError:
        return None
    stack = [dir_path]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    st = entry.stat(follow_symlinks=False)
                    newest = max(newest, st.st_mtime)
                    if (
                        stat.S_ISDIR(st.st_mode)
                        and not getattr(entry, "is_junction", lambda: False)()
                    ):
                        stack.append(entry.path)
        except OSError:
            return None
    return newest


def _cleanup_stale_staging_dirs(
    staging_dirs: Sequence[str] | None,
    *,
    min_age_seconds: float = _ORPHAN_MIN_AGE_SECONDS,
) -> int:
    _validate_min_age_seconds(min_age_seconds)
    if not staging_dirs:
        return 0
    removed = 0
    seen: set[str] = set()
    for root in staging_dirs:
        if not root:
            continue
        norm = os.path.realpath(root)
        if norm in seen or not os.path.isdir(norm):
            continue
        seen.add(norm)
        with suppress(OSError), os.scandir(norm) as entries:
            for entry in entries:
                if not entry.name.startswith(_STAGING_DIR_PREFIX):
                    continue
                try:
                    if (
                        not entry.is_dir(follow_symlinks=False)
                        or getattr(entry, "is_junction", lambda: False)()
                    ):
                        continue
                except OSError:
                    continue
                newest = _newest_tree_mtime(entry.path)
                if newest is None or not ((time.time() - newest) >= min_age_seconds):
                    continue
                try:
                    shutil.rmtree(entry.path)
                    removed += 1
                except OSError:
                    continue
    return removed


def _checkpoint_db_path(checkpoints_dir: str, run_group_id: str) -> str:
    return os.path.join(
        checkpoints_dir, f"{hashlib.sha256(run_group_id.encode()).hexdigest()}.duckdb"
    )


def _checkpoint_lock_path(checkpoints_dir: str) -> str:
    return os.path.join(checkpoints_dir, ".checkpoint.lock")


def _checkpoint_alias(run_group_id: str) -> str:
    return f"cp_{hashlib.sha256(run_group_id.encode()).hexdigest()[:12]}"


def _publish_no_clobber(src: str, dst: str) -> None:
    """Atomically publish `src` to `dst` without overwriting `dst`."""
    if os.path.exists(dst):
        raise TableRenameError(f"Destination Parquet exists: {dst}")
    os.replace(src, dst)


def _tmp_parquet_path(datasets_dir: str) -> str:
    return os.path.join(datasets_dir, f".{os.getpid()}_{uuid4().hex}.tmp.parquet")


@contextmanager
def parquet_publish_target(
    dst_pq: str, *, ignore_existing: bool = False
) -> Iterator[str]:
    """Yield a temporary Parquet path next to `dst_pq` and publish it atomically."""
    ds_dir = os.path.dirname(dst_pq)
    os.makedirs(ds_dir, exist_ok=True)
    tmp_pq: str | None = _tmp_parquet_path(ds_dir)
    assert tmp_pq is not None
    lock_path = _tmp_lock_path(tmp_pq)
    lock = _acquire_nonblocking_file_lock(lock_path)
    try:
        yield tmp_pq
        try:
            _publish_no_clobber(tmp_pq, dst_pq)
            tmp_pq = None
        except TableRenameError:
            if not (ignore_existing and os.path.isfile(dst_pq)):
                raise
    finally:
        if tmp_pq is not None:
            with suppress(OSError):
                os.unlink(tmp_pq)
        _release_and_unlink_lock(lock, lock_path)


def _import_duckdb():
    import duckdb

    return duckdb


def _parquet_path_literal(path: str) -> str:
    return sql_str_literal("".join(f"[{c}]" if c in "*?[" else c for c in path))


def _sql_like_to_regex(pattern: str) -> re.Pattern[str]:
    parts, i = ["^"], 0
    while i < len(pattern):
        ch = pattern[i]
        if ch == "\\" and i + 1 < len(pattern):
            parts.append(re.escape(pattern[i + 1]))
            i += 2
        else:
            parts.append(".*" if ch == "%" else "." if ch == "_" else re.escape(ch))
            i += 1
    return re.compile("".join([*parts, "$"]), re.DOTALL)


def _decode_duckdb_datetime(v: Any) -> Any:
    d = dc_codec.decode_datetime(v)
    return None if d is None else dc_codec.normalize_utc_datetime(d)


def _decode_duckdb_binary(v: Any) -> Any:
    return (
        bytes(v)
        if isinstance(v, (bytearray, memoryview))
        else dc_codec.decode_binary(v)
    )


def _decode_duckdb(sql_type: Any) -> Callable[[Any], Any] | None:
    if isinstance(sql_type, dc_types.DateTime):
        return _decode_duckdb_datetime
    if isinstance(sql_type, dc_types.Binary):
        return _decode_duckdb_binary
    return dc_codec.base_decode(sql_type, _decode_duckdb)


_DUCKDB_TYPE_MAP: dict[str, type[dc_types.SQLType]] = {
    alias: cls
    for cls, aliases in (
        (dc_types.String, ("VARCHAR", "TEXT", "STRING")),
        (dc_types.Boolean, ("BOOLEAN", "BOOL")),
        (dc_types.Int32, ("INTEGER", "INT", "INT4", "SIGNED")),
        (dc_types.UInt32, ("UINTEGER", "UINT4")),
        (dc_types.Int64, ("BIGINT", "INT8", "LONG", "HUGEINT")),
        (dc_types.UInt64, ("UBIGINT", "UINT8", "UHUGEINT")),
        (dc_types.Float32, ("FLOAT", "REAL", "FLOAT4")),
        (dc_types.Float64, ("DOUBLE", "DOUBLE PRECISION", "FLOAT8")),
        (dc_types.DateTime, ("DATE",)),
        (dc_types.Binary, ("BLOB", "BYTEA", "BINARY", "VARBINARY")),
        (dc_types.JSON, ("JSON",)),
    )
    for alias in aliases
}


def _duckdb_type_to_sql_type(type_str: str) -> dc_types.SQLType:
    s = type_str.strip().upper()
    if s.endswith("[]"):
        return dc_types.Array(_duckdb_type_to_sql_type(s[:-2]))
    if s.startswith("TIMESTAMP"):
        return dc_types.DateTime()
    return _DUCKDB_TYPE_MAP.get(s, dc_types.String)()


def _adapt_param(v: Any) -> Any:
    res: Any = v
    if v is None or isinstance(v, (bool, int, float, str, bytes)):
        res = v
    elif isinstance(v, (bytearray, memoryview)):
        res = bytes(v)
    elif isinstance(v, datetime):
        res = dc_codec.normalize_utc_datetime(v)
    elif hasattr(v, "tolist") and not isinstance(v, (list, tuple)):
        res = _adapt_param(v.tolist())
    elif isinstance(v, dict):
        res = dc_codec.to_json_text(v)
    elif isinstance(v, (list, tuple)):
        res = [_adapt_param(x) for x in v]
    return res


def _insert_sql(table_ref: str, columns: Sequence[str]) -> str:
    if not columns:
        return f"INSERT INTO {table_ref} DEFAULT VALUES"
    names = ", ".join(quote(c) for c in columns)
    return f"INSERT INTO {table_ref} ({names}) VALUES ({', '.join('?' * len(columns))})"  # noqa: S608


def _sql_float_literal(v: float) -> str:
    if math.isnan(v):
        return "CAST('NaN' AS DOUBLE)"
    if math.isinf(v):
        return "CAST('Infinity' AS DOUBLE)" if v > 0 else "CAST('-Infinity' AS DOUBLE)"
    if v == 0.0 and math.copysign(1.0, v) < 0:
        return "CAST('-0.0' AS DOUBLE)"
    return repr(v)


def _has_dict(v: Any) -> bool:
    if isinstance(v, dict):
        return True
    if isinstance(v, (list, tuple)):
        return any(_has_dict(x) for x in v)
    return False


def _is_duckdb_fallback_error(exc: Exception) -> bool:
    ddb = _import_duckdb()
    return isinstance(
        exc,
        (
            ddb.ConversionException,
            ddb.InvalidInputException,
            ddb.NotImplementedException,
            ddb.OutOfRangeException,
        ),
    )


def _sql_str_or_none(v: str) -> str | None:
    return None if ("\x00" in v or len(v) > _LITERAL_MAX_BYTES) else sql_str_literal(v)


def _sql_literal(v: Any) -> str | None:  # noqa: PLR0911
    """Format a Python value as a DuckDB SQL literal, or None to fall back."""
    if v is None:
        return "NULL"
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return _sql_float_literal(v)
    if isinstance(v, str):
        return _sql_str_or_none(v)
    if isinstance(v, (bytes, bytearray, memoryview)):
        raw = bytes(v)
        return None if len(raw) > _LITERAL_MAX_BYTES else f"from_hex('{raw.hex()}')"
    if isinstance(v, datetime):
        dt = dc_codec.normalize_utc_datetime(v)
        return f"TIMESTAMPTZ {sql_str_literal(dt.isoformat())}"
    if isinstance(v, (list, tuple)):
        items = [_sql_literal(elem) for elem in v]
        return None if any(i is None for i in items) else f"[{', '.join(items)}]"  # type: ignore[arg-type]
    if isinstance(v, dict):
        return _sql_str_or_none(dc_codec.to_json_text(v))
    return None


def _format_literal_rows(rows: Sequence[tuple]) -> list[str] | None:
    formatted: list[str] = []
    for row in rows:
        vals: list[str] = []
        for v in row:
            lit = _sql_literal(v)
            if lit is None:
                return None
            vals.append(lit)
        formatted.append(f"({', '.join(vals)})")
    return formatted


def _sql_type_to_arrow(sql_type: Any) -> "pa.DataType | None":
    import pyarrow as pa

    if isinstance(sql_type, type):
        sql_type = sql_type()
    if isinstance(sql_type, dc_types.Array):
        item = _sql_type_to_arrow(sql_type.item_type)
        return pa.list_(item) if item is not None else None
    for cls, arrow_t in (
        (
            (dc_types.String, dc_types.JSON, sa.String, sa.Text, sa.JSON),
            pa.large_string(),
        ),
        ((dc_types.Boolean, sa.Boolean), pa.bool_()),
        (dc_types.Int32, pa.int32()),
        (dc_types.UInt32, pa.uint32()),
        (dc_types.UInt64, pa.uint64()),
        ((dc_types.Int64, dc_types.Int, sa.BigInteger), pa.int64()),
        (sa.Integer, pa.int32()),
        ((dc_types.Float32, dc_types.Float64, dc_types.Float, sa.Float), pa.float64()),
        ((dc_types.DateTime, sa.DateTime), pa.timestamp("us", tz="UTC")),
        ((dc_types.Binary, sa.LargeBinary), pa.large_binary()),
    ):
        if isinstance(sql_type, cls):
            return arrow_t
    return None


def _rows_to_arrow_batch(
    table: Table, columns: Sequence[str], rows: Sequence[tuple]
) -> "pa.Table | None":
    import pyarrow as pa

    if not columns or not rows:
        return None
    col_types = [
        _sql_type_to_arrow(c.type) if (c := table.c.get(n)) is not None else None
        for n in columns
    ]
    if any(t is None for t in col_types):
        return None
    try:
        arrays = [
            pa.array(col_vals, type=arrow_t, from_pandas=False)
            for col_vals, arrow_t in zip(
                zip(*rows, strict=True), col_types, strict=True
            )
        ]
        return pa.Table.from_arrays(arrays, names=list(columns))
    except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError, OverflowError) as exc:
        logger.debug("Falling back to executemany for %s: %s", table.name, exc)
        return None


def _detect_host_memory_bytes() -> int | None:
    if os.name == "nt":
        import ctypes

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = (
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            )

        win_dll = getattr(ctypes, "WinDLL", None)
        if win_dll is None:
            return None
        stat = _MemoryStatusEx(dwLength=ctypes.sizeof(_MemoryStatusEx))
        if win_dll("kernel32").GlobalMemoryStatusEx(ctypes.byref(stat)):
            return int(stat.ullTotalPhys) or None
        return None
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return None
    return int(total) if total > 0 else None


def _read_cgroup_memory_file(path: str) -> int | None:
    try:
        with open(path, encoding="utf-8") as f:
            raw = f.read().strip()
        limit = int(raw) if raw and raw != "max" else 0
    except (OSError, ValueError):
        return None
    return limit if 0 < limit < _CGROUP_UNLIMITED_SENTINEL else None


def _walk_cgroup_memory_limits(
    cg_path: str, mount_root: str, mount_point: str, filename: str
) -> list[int]:
    m_root, cg = os.path.normpath(mount_root), os.path.normpath(cg_path)
    rel = (
        ""
        if cg == m_root
        else cg[len(m_root) + 1 :]
        if m_root != "/" and cg.startswith(m_root + "/")
        else cg.lstrip("/")
    )
    root_dir = os.path.normpath(mount_point)
    cur = os.path.normpath(os.path.join(root_dir, rel)) if rel else root_dir
    with suppress(ValueError):
        if os.path.commonpath([root_dir, cur]) != root_dir:
            cur = root_dir
    limits: list[int] = []
    while True:
        if (lim := _read_cgroup_memory_file(os.path.join(cur, filename))) is not None:
            limits.append(lim)
        if cur == root_dir or (parent := os.path.dirname(cur)) == cur:
            return limits
        cur = parent


def _detect_cgroup_memory_limit_bytes() -> int | None:
    paths: dict[str, str] = {}
    with suppress(OSError):
        with open(_PROC_SELF_CGROUP, encoding="utf-8", errors="surrogateescape") as f:
            for line in f.read().splitlines():
                if len(parts := line.split(":", 2)) == 3:
                    hid, ctrls, cgp = parts
                    if hid == "0" and ctrls == "":
                        paths["v2"] = cgp or "/"
                    elif "memory" in ctrls.split(","):
                        paths["v1"] = cgp or "/"
    mounts: dict[str, tuple[str, str]] = {}
    if paths:
        with suppress(OSError):
            with open(
                _PROC_SELF_MOUNTINFO, encoding="utf-8", errors="surrogateescape"
            ) as f:
                for line in f.read().splitlines():
                    left, sep, right = line.partition(" - ")
                    lp, rp = left.split(), right.split()
                    if not sep or len(lp) < 5 or len(rp) < 3:
                        continue
                    pair = (
                        _MOUNTINFO_OCTAL_RE.sub(
                            lambda m: chr(int(m.group(1), 8)), lp[3]
                        ),
                        _MOUNTINFO_OCTAL_RE.sub(
                            lambda m: chr(int(m.group(1), 8)), lp[4]
                        ),
                    )
                    if rp[0] == "cgroup2":
                        mounts.setdefault("v2", pair)
                    elif rp[0] == "cgroup" and "memory" in rp[2].split(","):
                        mounts.setdefault("v1", pair)
    limits: list[int] = []
    for ver, default_file in (
        ("v2", _CGROUP_V2_MEMORY_MAX),
        ("v1", _CGROUP_V1_MEMORY_LIMIT),
    ):
        if ver in paths:
            m_root, m_pt = mounts.get(ver, ("/", os.path.dirname(default_file)))
            limits.extend(
                _walk_cgroup_memory_limits(
                    paths[ver], m_root, m_pt, os.path.basename(default_file)
                )
            )
    if not limits:
        limits = [
            lim
            for p in (_CGROUP_V2_MEMORY_MAX, _CGROUP_V1_MEMORY_LIMIT)
            if (lim := _read_cgroup_memory_file(p)) is not None
        ]
    return min(limits) if limits else None


_DEFAULT_MEMORY_DETECT = (
    _detect_host_memory_bytes,
    _detect_cgroup_memory_limit_bytes,
    _CGROUP_V2_MEMORY_MAX,
    _CGROUP_V1_MEMORY_LIMIT,
    _PROC_SELF_CGROUP,
    _PROC_SELF_MOUNTINFO,
)


def _compute_system_memory_limit() -> str | None:
    candidates = [
        x
        for x in (_detect_host_memory_bytes(), _detect_cgroup_memory_limit_bytes())
        if x is not None and x > 0
    ]
    if not candidates:
        return None
    effective_ram = min(candidates)
    return f"{min(effective_ram, max(128 * 1024 * 1024, effective_ram // 2))}B"


@lru_cache(maxsize=1)
def _cached_default_memory_limit() -> str | None:
    return _compute_system_memory_limit()


def _resolve_duckdb_memory_limit(*, in_memory: bool = False) -> str | None:
    if raw_env := os.environ.get(_DUCKDB_MEMORY_LIMIT_ENV):
        env_val = raw_env.strip()
        m = _MEMORY_LIMIT_RE.match(env_val)
        if not m or not (math.isfinite(val := float(m.group(1))) and val > 0):
            raise DataChainError(
                f"Invalid {_DUCKDB_MEMORY_LIMIT_ENV}={raw_env!r}: expected positive "
                "finite size with unit (B, KB, MB, GB, TB, KiB, MiB, GiB, TiB)"
            )
        return env_val
    if in_memory:
        return None
    cur = (
        _detect_host_memory_bytes,
        _detect_cgroup_memory_limit_bytes,
        _CGROUP_V2_MEMORY_MAX,
        _CGROUP_V1_MEMORY_LIMIT,
        _PROC_SELF_CGROUP,
        _PROC_SELF_MOUNTINFO,
    )
    if cur == _DEFAULT_MEMORY_DETECT:
        return _cached_default_memory_limit()
    return _compute_system_memory_limit()


def _resolve_duckdb_threads() -> int | None:
    raw_env = os.environ.get(_DUCKDB_THREADS_ENV)
    if raw_env is None or not (env_val := raw_env.strip()):
        return None
    try:
        threads = int(env_val)
    except ValueError:
        threads = 0
    if not (0 < threads <= (1 << 31) - 1):
        raise DataChainError(
            f"Invalid {_DUCKDB_THREADS_ENV}={raw_env!r}: "
            "expected positive 32-bit integer"
        )
    return threads


def _sql_type_cache_key(t: Any) -> Any:
    if isinstance(t, type):
        if issubclass(t, dc_types.Array):
            return (t,)
        t = t()
    if isinstance(t, dc_types.Array):
        return (
            type(t),
            getattr(t, "dc_nullable", False),
            _sql_type_cache_key(t.item_type),
        )
    if isinstance(t, dc_types.SQLType):
        return (type(t), getattr(t, "dc_nullable", False))
    return (type(t), repr(t))


class _ParquetSelectableKey(NamedTuple):
    path: str
    name: str
    col_types_key: tuple[tuple[str, Any], ...]
    file_sig: tuple[int, int, int]


class _DuckDBRoot:
    """Shared root DuckDB `:memory:` instance and catalog state for a process."""

    def __init__(
        self,
        *,
        datasets_dir: str | None = None,
        checkpoints_dir: str | None = None,
        temp_dir: str | None = None,
        legacy_sqlite_db: str | None = None,
        in_memory: bool | str = False,
        read_only: bool = False,
    ) -> None:
        self.in_memory = _parse_bool_arg(in_memory)
        self.read_only = read_only
        self.datasets_dir = None if self.in_memory else datasets_dir
        self.checkpoints_dir = (
            None if (self.in_memory or self.read_only) else checkpoints_dir
        )
        self.temp_dir = None if self.in_memory else temp_dir
        self.legacy_sqlite_db = None if self.in_memory else legacy_sqlite_db
        self.lock = threading.RLock()
        self.attached_cps: dict[str, str] = {}
        self.cp_fallback_pins: set[tuple[str, str | None]] = set()
        self.cp_fallback_warned: set[tuple[str, str | None]] = set()
        self.search_path_gen, self.closed = 0, False
        self._root_temp_dir: str | None = None
        self._root_temp_lock: Any = None
        self._root_temp_lock_path: str | None = None
        self._staged_locks: dict[str, tuple[Any, str]] = {}
        self.conn: Any = None
        self.parquet_selectables: BoundedLRU[_ParquetSelectableKey, Any] = BoundedLRU(
            _PARQUET_SELECTABLE_CACHE_MAX, lock=self.lock
        )

    def _open_root(self):
        mem_limit = _resolve_duckdb_memory_limit(in_memory=self.in_memory)
        threads = _resolve_duckdb_threads()
        ddb = _import_duckdb()
        conn = (
            ddb.connect(":memory:", config={"threads": threads})
            if threads is not None
            else ddb.connect(":memory:")
        )
        try:
            conn.execute("SET GLOBAL TimeZone = 'UTC'; SET TimeZone = 'UTC'")
            conn.execute("SET temp_directory = ''")
            if mem_limit:
                try:
                    conn.execute(f"SET memory_limit = {sql_str_literal(mem_limit)}")
                except Exception as exc:
                    src_label = (
                        _DUCKDB_MEMORY_LIMIT_ENV
                        if os.environ.get(_DUCKDB_MEMORY_LIMIT_ENV)
                        else "DuckDB memory_limit"
                    )
                    raise DataChainError(
                        f"Failed to apply {src_label}={mem_limit!r}: {exc}"
                    ) from exc
        except BaseException:
            with suppress(Exception):
                conn.close()
            raise
        return conn

    def ensure_spill_dir(self) -> str | None:
        if self.in_memory:
            return None
        if (d := self._root_temp_dir) is not None:
            return d
        with self.lock:
            if self._root_temp_dir is not None:
                return self._root_temp_dir
            self.ensure_open()
            root_tmp: str | None = None
            lock: Any = None
            lock_path: str | None = None
            try:
                if self.temp_dir:
                    if not self.read_only:
                        _cleanup_stale_spill_dirs(self.temp_dir)
                    os.makedirs(self.temp_dir, exist_ok=True)
                    root_tmp = os.path.join(
                        self.temp_dir, f"root_{os.getpid()}_{uuid4().hex[:8]}"
                    )
                    lock_path = _tmp_lock_path(root_tmp)
                    lock = _acquire_nonblocking_file_lock(lock_path)
                    os.makedirs(root_tmp, exist_ok=True)
                else:
                    root_tmp = tempfile.mkdtemp(prefix="datachain_duckdb_")
                assert self.conn is not None
                self.conn.execute(f"SET temp_directory = {sql_str_literal(root_tmp)}")
                self._root_temp_dir = root_tmp
                self._root_temp_lock = lock
                self._root_temp_lock_path = lock_path
                if not self.read_only:
                    _cleanup_orphan_tmp_parquets(self.datasets_dir)
                return root_tmp
            except BaseException:
                if root_tmp is not None:
                    shutil.rmtree(root_tmp, ignore_errors=True)
                _release_and_unlink_lock(lock, lock_path)
                raise

    def search_path_sql(self) -> str:
        return ",".join(
            ["memory.main", *(f"{a}.main" for a in self.attached_cps.values())]
        )

    def ensure_open(self) -> None:
        with self.lock:
            if self.conn is None or self.closed:
                self.attached_cps.clear()
                self.cp_fallback_pins.clear()
                self.cp_fallback_warned.clear()
                self.search_path_gen += 1
                self.conn, self.closed = self._open_root(), False

    def close(self) -> None:
        with self.lock:
            if self.conn is not None and not self.closed:
                with suppress(Exception):
                    self.conn.close()
            self.conn, self.closed = None, True
            self.attached_cps.clear()
            self.cp_fallback_pins.clear()
            self.cp_fallback_warned.clear()
            self.parquet_selectables.clear()
            if self._root_temp_dir:
                shutil.rmtree(self._root_temp_dir, ignore_errors=True)
                self._root_temp_dir = None
            _release_and_unlink_lock(self._root_temp_lock, self._root_temp_lock_path)
            self._root_temp_lock = None
            self._root_temp_lock_path = None
            for lock, lock_path in list(self._staged_locks.values()):
                _release_and_unlink_lock(lock, lock_path)
            self._staged_locks.clear()


_SHARED_LOCK = threading.RLock()
_SHARED_ROOT: _DuckDBRoot | None = None
_SHARED_REFS = 0


def _shared_root_acquire(retain: _DuckDBRoot | None = None) -> _DuckDBRoot | None:
    global _SHARED_ROOT, _SHARED_REFS  # noqa: PLW0603
    with _SHARED_LOCK:
        if retain is not None:
            if retain is _SHARED_ROOT and not retain.closed:
                _SHARED_REFS += 1
                return retain
            return None
        if _SHARED_ROOT is None or _SHARED_ROOT.closed:
            _SHARED_ROOT, _SHARED_REFS = _DuckDBRoot(in_memory=True), 0
        _SHARED_REFS += 1
        return _SHARED_ROOT


def _shared_root_release(root: _DuckDBRoot) -> None:
    global _SHARED_ROOT, _SHARED_REFS  # noqa: PLW0603
    with _SHARED_LOCK:
        if root is _SHARED_ROOT:
            _SHARED_REFS = max(0, _SHARED_REFS - 1)
            if _SHARED_REFS == 0:
                _SHARED_ROOT = None
                root.close()


class DuckDBDatabaseEngine(DatabaseEngine):
    dialect = duckdb_dialect

    def __init__(
        self,
        *,
        datasets_dir: str | None = None,
        checkpoints_dir: str | None = None,
        temp_dir: str | None = None,
        legacy_sqlite_db: str | None = None,
        in_memory: bool | str = False,
        read_only: bool = False,
        _root: _DuckDBRoot | None = None,
        _shared_in_memory: bool = False,
    ) -> None:
        self.metadata = MetaData()
        self.is_closed = self._in_transaction = False
        self.conn: Any = None
        self._is_clone = _root is not None
        self._shared_fin: weakref.finalize | None = None
        in_mem = _parse_bool_arg(in_memory)
        if _root is not None:
            self._root, self._owns_root = _root, False
            if _shared_root_acquire(_root) is not None:
                self._shared_fin = weakref.finalize(
                    self, _shared_root_release, self._root
                )
        elif _shared_in_memory and in_mem:
            root = _shared_root_acquire()
            assert root is not None
            self._root, self._owns_root = root, False
            self._shared_fin = weakref.finalize(self, _shared_root_release, self._root)
        else:
            if not in_mem and not read_only:
                explicit_ds = datasets_dir is not None
                if None in (datasets_dir, checkpoints_dir, temp_dir) or (
                    legacy_sqlite_db is None and not explicit_ds
                ):
                    dc_dir = DataChainDir.find()
                    datasets_dir = datasets_dir or os.path.join(dc_dir.root, "datasets")
                    checkpoints_dir = checkpoints_dir or os.path.join(
                        dc_dir.root, "checkpoints"
                    )
                    temp_dir = temp_dir or os.path.join(dc_dir.tmp, "duckdb")
                    if legacy_sqlite_db is None and not explicit_ds:
                        legacy_sqlite_db = dc_dir.db
                if legacy_sqlite_db is None and datasets_dir is not None:
                    legacy_sqlite_db = os.path.join(
                        os.path.dirname(os.path.abspath(datasets_dir)), "db"
                    )
            self._root = _DuckDBRoot(
                datasets_dir=datasets_dir,
                checkpoints_dir=checkpoints_dir,
                temp_dir=temp_dir,
                legacy_sqlite_db=legacy_sqlite_db,
                in_memory=in_mem,
                read_only=read_only,
            )
            self._owns_root = True
        self._search_path_gen = -1

    def _release_lease(self) -> None:
        if self._shared_fin is not None:
            self._shared_fin()

    @property
    def in_memory(self) -> bool:
        return self._root.in_memory

    @property
    def datasets_dir(self) -> str | None:
        return self._root.datasets_dir

    @property
    def checkpoints_dir(self) -> str | None:
        return self._root.checkpoints_dir

    @property
    def legacy_sqlite_db(self) -> str | None:
        return self._root.legacy_sqlite_db

    @property
    def owns_root(self) -> bool:
        return self._owns_root

    def _sync_search_path(self) -> None:
        if self._search_path_gen != self._root.search_path_gen:
            with self._root.lock:
                sp, gen = self._root.search_path_sql(), self._root.search_path_gen
            self.conn.execute(f"SET search_path = '{sp}'")
            self._search_path_gen = gen

    def _bump_search_path(self) -> None:
        self._root.search_path_gen += 1
        self._sync_search_path()

    def _drop_cached(self, *names: str) -> None:
        for name in names:
            if (cached := self.metadata.tables.get(name)) is not None:
                self.metadata.remove(cached)
        if names:
            drop_names = set(names)
            drop_paths = {
                p for n in names if (p := self.parquet_path_for_table(n)) is not None
            }
            self._root.parquet_selectables.delete_where(
                lambda k: k.name in drop_names or k.path in drop_paths
            )

    def _tables_query(
        self, col: str, where: str = "", params: Sequence[str] | None = None
    ) -> list[Any]:
        if params is not None:
            parts = where.split("?")
            if len(parts) - 1 != len(params):
                raise ValueError("Mismatched parameter count in _tables_query")
            where = (
                "".join(
                    p + sql_str_literal(v) for p, v in zip(parts, params, strict=False)
                )
                + parts[-1]
            )
        sql = f"SELECT {col} FROM duckdb_tables() WHERE schema_name = 'main'{where}"  # noqa: S608
        return self.conn.execute(sql).fetchall()

    def _ensure_open(self) -> None:
        if (
            self.conn is None
            or self.is_closed
            or self._root.conn is None
            or self._root.closed
        ):
            with self._root.lock:
                self._root.ensure_open()
                self.conn = self._root.conn.cursor()
                self.conn.execute("SET TimeZone = 'UTC'")
                self.is_closed = False
                self._search_path_gen = (
                    -1 if self._root.attached_cps else self._root.search_path_gen
                )
        self._sync_search_path()

    def clone(self) -> "DuckDBDatabaseEngine":
        return DuckDBDatabaseEngine(_root=self._root)

    def clone_params(self) -> tuple[Callable[..., Any], list[Any], dict[str, Any]]:
        r = self._root
        return (
            DuckDBDatabaseEngine.from_params,
            [],
            {
                "datasets_dir": r.datasets_dir,
                "checkpoints_dir": r.checkpoints_dir,
                "temp_dir": r.temp_dir,
                "legacy_sqlite_db": r.legacy_sqlite_db,
                "in_memory": r.in_memory,
                **({"read_only": True} if r.read_only else {}),
            },
        )

    @classmethod
    def from_params(cls, **kwargs: Any) -> "DuckDBDatabaseEngine":
        return cls(**kwargs)

    @classmethod
    def serialize_callable_name(cls) -> str:
        return "duckdb.from_params"

    def close(self) -> None:
        if self.conn is not None and not self.is_closed:
            with suppress(Exception):
                self.conn.close()
        self.conn, self.is_closed = None, True
        if self._is_clone:
            self._release_lease()

    def close_root(self) -> None:
        self.close()
        self._release_lease()
        if self._owns_root:
            self._root.close()

    def cleanup_orphan_files(
        self,
        *,
        known_version_ids: set[int] | Callable[[], set[int] | None] | None = None,
        staging_dirs: Sequence[str] | None = None,
        min_age_seconds: float = _ORPHAN_MIN_AGE_SECONDS,
    ) -> int:
        _validate_min_age_seconds(min_age_seconds)
        if self._root.read_only:
            return 0
        return (
            _cleanup_orphan_tmp_parquets(self._root.datasets_dir)
            + _cleanup_stale_spill_dirs(self._root.temp_dir)
            + _cleanup_orphan_dataset_parquets(
                self._root.datasets_dir,
                known_version_ids=known_version_ids,
                min_age_seconds=min_age_seconds,
            )
            + _cleanup_stale_staging_dirs(
                staging_dirs,
                min_age_seconds=min_age_seconds,
            )
        )

    def parquet_path_for_table(self, name: str) -> str | None:
        if self._root.datasets_dir is None or not (
            m := _MANAGED_VERSION_TABLE_RE.match(name)
        ):
            return None
        return os.path.join(self._root.datasets_dir, f"v_{m.group(1)}.parquet")

    def is_managed_parquet_name(self, name: str) -> bool:
        return self.parquet_path_for_table(name) is not None

    def parquet_selectable(
        self,
        name: str,
        path: str,
        column_types: dict[str, Any] | None = None,
        *,
        columns: Sequence[sa.Column] | None = None,
        _file_sig: tuple[int, int, int] | None = None,
    ) -> "FromClause":
        cache_key: _ParquetSelectableKey | None = None
        if (
            columns is None
            and self._root.datasets_dir is not None
            and os.path.dirname(path) == self._root.datasets_dir
            and _VERSION_PARQUET_RE.match(os.path.basename(path))
        ):
            file_sig = _file_sig
            if file_sig is None:
                with suppress(OSError):
                    st = os.stat(path)
                    file_sig = (st.st_mtime_ns, st.st_size, st.st_ino)
            if file_sig is not None:
                col_types_key = (
                    tuple(
                        (k, _sql_type_cache_key(v))
                        for k, v in sorted(column_types.items())
                    )
                    if column_types
                    else ()
                )
                cache_key = _ParquetSelectableKey(path, name, col_types_key, file_sig)
                if (
                    cached := self._root.parquet_selectables.get(cache_key)
                ) is not None:
                    return cached

        path_lit = _parquet_path_literal(path)
        if columns is not None:
            cols = [sa.column(c.name, c.type) for c in columns]
        else:
            self._ensure_open()
            desc = self.conn.execute(
                "DESCRIBE SELECT * FROM "  # noqa: S608
                f"read_parquet({path_lit}, hive_partitioning=false)"
            ).fetchall()
            ov_map: dict[str, Any] = {
                "sys__id": dc_types.Int64(),
                "sys__rand": dc_types.Int64(),
                **(column_types or {}),
            }
            cols = [
                sa.column(
                    cn,
                    (ov() if isinstance(ov, type) else ov)
                    if (ov := ov_map.get(cn)) is not None
                    else _duckdb_type_to_sql_type(ct),
                )
                for cn, ct, *_ in desc
            ]
        sel = sa.func.read_parquet(
            sa.literal_column(path_lit),
            sa.literal_column("hive_partitioning=false"),
        ).table_valued(*cols, name=name)
        if cache_key is not None:
            # Materialize the immutable column collection before sharing across queries.
            _ = sel.columns
            self._root.parquet_selectables.put(cache_key, sel)
        return sel

    def managed_selectable(
        self,
        name: str,
        *,
        column_types: dict[str, Any] | None = None,
        columns: Sequence[sa.Column] | None = None,
    ) -> "FromClause | None":
        if (pq := self.parquet_path_for_table(name)) is None:
            return None
        try:
            st = os.stat(pq)
        except OSError:
            raise TableMissingError(f"Table '{name}' not found") from None
        if not stat.S_ISREG(st.st_mode):
            raise TableMissingError(f"Table '{name}' not found")
        return self.parquet_selectable(
            name,
            pq,
            column_types,
            columns=columns,
            _file_sig=(st.st_mtime_ns, st.st_size, st.st_ino),
        )

    def _iter_managed_parquet_names(self) -> Iterator[str]:
        if (d := self._root.datasets_dir) and os.path.isdir(d):
            with suppress(OSError):
                for fn in os.listdir(d):
                    if m := _VERSION_PARQUET_RE.match(fn):
                        yield f"ds_v_{m.group(1)}"

    def _current_job_and_run_group(self) -> tuple[str | None, str | None]:
        from datachain.query.session import Session

        job = Session._CURRENT_JOB
        return (None, None) if job is None else (job.id, job.run_group_id or job.id)

    def _attach_checkpoint_db_locked(
        self,
        cp_dir: str,
        rg: str,
        *,
        create: bool,
        pin: tuple[str, str | None] | None = None,
    ) -> str | None:
        self._ensure_open()
        if rg in self._root.attached_cps:
            self._sync_search_path()
            return self._root.attached_cps[rg]
        if pin is not None and pin in self._root.cp_fallback_pins:
            return None
        cp_path, alias = _checkpoint_db_path(cp_dir, rg), _checkpoint_alias(rg)
        if not create and not os.path.exists(cp_path):
            return None
        try:
            self.conn.execute(f"ATTACH {sql_str_literal(cp_path)} AS {quote(alias)}")
        except Exception as exc:
            if _is_duckdb_lock_error(exc, _import_duckdb()):
                if pin is not None:
                    self._root.cp_fallback_pins.add(pin)
                warn_key = pin if pin is not None else (rg, None)
                if (pin is not None or create) and (
                    warn_key not in self._root.cp_fallback_warned
                ):
                    self._root.cp_fallback_warned.add(warn_key)
                    logger.warning(
                        "Checkpoint database for run group %r is locked by another "
                        "process; falling back to volatile in-memory storage "
                        "(checkpoint durability is degraded for this run group).",
                        rg,
                    )
                return None
            raise
        self._root.cp_fallback_warned = {
            k for k in self._root.cp_fallback_warned if k[0] != rg
        }
        self._root.attached_cps[rg] = alias
        self._bump_search_path()
        return alias

    def ensure_checkpoint_db(
        self, run_group_id: str | None = None, *, create: bool = True
    ) -> str | None:
        cp_dir = self._root.checkpoints_dir
        job_id, cur_rg = self._current_job_and_run_group()
        if cp_dir is None or not (rg := run_group_id or cur_rg):
            return None
        pin = (
            (rg, job_id)
            if job_id is not None and (run_group_id is None or rg == cur_rg)
            else None
        )
        # Strict lock hierarchy across the entire class:
        # self._root.lock FIRST, interprocess_file_lock SECOND (pure DAG, no AB-BA).
        with self._root.lock:
            if (
                rg in self._root.attached_cps
                and self._root.conn is not None
                and not self._root.closed
            ):
                self._ensure_open()
                return self._root.attached_cps[rg]
            if pin is not None and pin in self._root.cp_fallback_pins:
                return None
            if not create and not os.path.exists(_checkpoint_db_path(cp_dir, rg)):
                return None
            os.makedirs(cp_dir, exist_ok=True)
            with interprocess_file_lock(_checkpoint_lock_path(cp_dir)):
                return self._attach_checkpoint_db_locked(
                    cp_dir, rg, create=create, pin=pin
                )

    def _detach_checkpoint_db_locked(self, run_group_id: str) -> bool:
        self._root.cp_fallback_pins = {
            k for k in self._root.cp_fallback_pins if k[0] != run_group_id
        }
        self._root.cp_fallback_warned = {
            k for k in self._root.cp_fallback_warned if k[0] != run_group_id
        }
        if (alias := self._root.attached_cps.get(run_group_id)) is None:
            return True
        if self._root.conn is None or self._root.closed:
            self._root.attached_cps.pop(run_group_id, None)
            return True
        self._ensure_open()
        self._root.attached_cps.pop(run_group_id, None)
        self._bump_search_path()
        try:
            self.conn.execute(f"DETACH {quote(alias)}")
        except Exception:  # noqa: BLE001
            self._root.attached_cps[run_group_id] = alias
            self._bump_search_path()
            return False
        return True

    def detach_checkpoint_db(self, run_group_id: str) -> bool:
        with self._root.lock:
            return self._detach_checkpoint_db_locked(run_group_id)

    def _drop_empty_checkpoint_db_locked(self, cp_dir: str, run_group_id: str) -> bool:
        cp_path = _checkpoint_db_path(cp_dir, run_group_id)
        alias = self._root.attached_cps.get(run_group_id)
        if alias is None and os.path.exists(cp_path):
            alias = self._attach_checkpoint_db_locked(
                cp_dir, run_group_id, create=False
            )
            if alias is None:
                return False
        if alias and self._tables_query(
            "table_name", " AND database_name = ?", [alias]
        ):
            return True
        if not self._detach_checkpoint_db_locked(run_group_id):
            return False
        for sfx in ("", ".wal", ".tmp"):
            if os.path.exists(target := f"{cp_path}{sfx}"):
                try:
                    os.unlink(target)
                except FileNotFoundError:
                    pass
                except OSError:
                    return False
        return True

    def _drop_empty_checkpoint_db(self, run_group_id: str) -> bool:
        if (cp_dir := self._root.checkpoints_dir) is None or not os.path.isdir(cp_dir):
            return True
        # Serialize detach + unlink with ensure_checkpoint_db via file lock so
        # another process cannot attach between detach and unlink and lose data.
        # Strict lock hierarchy: self._root.lock FIRST, interprocess_file_lock SECOND.
        with (
            self._root.lock,
            interprocess_file_lock(_checkpoint_lock_path(cp_dir)),
        ):
            return self._drop_empty_checkpoint_db_locked(cp_dir, run_group_id)

    def _find_table_db(self, name: str) -> str | None:
        self._ensure_open()
        if name.startswith(AbstractWarehouse.UDF_TABLE_NAME_PREFIX):
            self.ensure_checkpoint_db(create=False)
        dbs = [
            r[0]
            for r in self._tables_query("database_name", " AND table_name = ?", [name])
        ]
        return "memory" if "memory" in dbs else dbs[0] if dbs else None

    def qualified_table_name(self, name: str) -> str:
        db = self._find_table_db(name)
        return f"{quote(db)}.main.{quote(name)}" if db else quote(name)

    def _max_sys_id(self, tbl_ref: str) -> int:
        rows = self.conn.execute(
            f"SELECT coalesce(max(sys__id), 0) FROM {tbl_ref}"  # noqa: S608
        ).fetchall()
        return int(rows[0][0]) if rows and rows[0][0] is not None else 0

    @contextmanager
    def _registered(self, obj: Any) -> Iterator[str]:
        tmp_view = f"__dc_reg_{uuid4().hex[:12]}"
        self.conn.register(tmp_view, obj)
        try:
            yield tmp_view
        finally:
            with suppress(Exception):
                self.conn.unregister(tmp_view)

    def _insert_registered(
        self,
        table_name: str,
        obj: Any,
        cols: Sequence[str],
        *,
        add_sys_cols: bool = False,
    ) -> None:
        with self._root.lock:
            self._ensure_open()
            tbl_ref = self.qualified_table_name(table_name)
            insert_cols, select_exprs = list(cols), [quote(c) for c in cols]
            if add_sys_cols:
                tcols = {
                    r[0] for r in self.conn.execute(f"DESCRIBE {tbl_ref}").fetchall()
                }
                if "sys__id" in tcols and "sys__id" not in insert_cols:
                    off = self._max_sys_id(tbl_ref)
                    select_exprs.append(f"CAST(row_number() OVER () + {off} AS BIGINT)")
                    insert_cols.append("sys__id")
                if "sys__rand" in tcols and "sys__rand" not in insert_cols:
                    select_exprs.append(RAND_INT_SQL)
                    insert_cols.append("sys__rand")
            if not insert_cols:
                return
            cols_sql = ", ".join(quote(c) for c in insert_cols)
            with self._registered(obj) as tmp_view:
                self.conn.execute(
                    f"INSERT INTO {tbl_ref} ({cols_sql}) "  # noqa: S608
                    f"SELECT {', '.join(select_exprs)} FROM {quote(tmp_view)}"
                )

    @classmethod
    def compile_to_args(
        cls, statement: "ClauseElement", **kwargs: Any
    ) -> tuple[str] | tuple[str, list[Any]] | tuple[str, dict[str, Any]]:
        result = cls.compile(statement, **kwargs)
        if not (params := result.params):
            return (result.string,)
        if pos := getattr(result, "positiontup", None):
            return result.string, [_adapt_param(params[k]) for k in pos]
        return result.string, {k: _adapt_param(v) for k, v in params.items()}

    def _execute_raw(self, sql: str, params: Any = None) -> Any:
        self._ensure_open()
        self._root.ensure_spill_dir()
        call: tuple[Any, ...] = (sql,) if params is None else (sql, params)
        try:
            return self.conn.execute(*call)
        except _import_duckdb().CatalogException:
            rg = self._current_job_and_run_group()[1]
            if not (
                rg
                and rg not in self._root.attached_cps
                and self.ensure_checkpoint_db(rg) is not None
            ):
                raise
            return self.conn.execute(*call)

    def execute_cursor(self, query: Any) -> Any:
        return self._execute_raw(*self.compile_to_args(query))

    def execute_arrow(self, query: Any) -> "pa.Table":
        import pyarrow as pa

        args = self.compile_to_args(query)
        sql, params = args[0], args[1] if len(args) == 2 else None
        for attempt in range(2):
            self._ensure_open()
            try:
                rel = self.conn.sql(sql, params=params)
                if rel is None:
                    return pa.table({})
                to_arrow = getattr(rel, "to_arrow_table", None) or rel.fetch_arrow_table
                return to_arrow()
            except _import_duckdb().CatalogException:
                if attempt > 0:
                    raise
                rg = self._current_job_and_run_group()[1]
                if not (
                    rg
                    and rg not in self._root.attached_cps
                    and self.ensure_checkpoint_db(rg) is not None
                ):
                    raise
        raise AssertionError("unreachable")  # pragma: no cover

    def execute(self, query: Any) -> Iterator[tuple[Any, ...]]:
        cur = self.execute_cursor(query)
        return iter(()) if cur.description is None else iter(cur.fetchall())

    def execute_str(
        self, sql: str, parameters: Any = None
    ) -> Iterator[tuple[Any, ...]]:
        cur = self._execute_raw(sql, parameters)
        return iter(()) if cur.description is None else iter(cur.fetchall())

    def executemany(self, sql: str, params: Any) -> None:
        self._ensure_open()
        if adapted := [tuple(_adapt_param(v) for v in row) for row in params]:
            self.conn.executemany(sql, adapted)

    def insert_dataframe(self, table_name: str, df: Any) -> int:
        if not (n := df.num_rows):
            return 0
        self._ensure_open()
        tbl_ref = self.qualified_table_name(table_name)
        tcols = [r[0] for r in self.conn.execute(f"DESCRIBE {tbl_ref}").fetchall()]
        src_cols = list(df.column_names)
        if not (cols := [c for c in src_cols if c in tcols]):
            raise DataChainError(
                f"No overlapping columns ({src_cols}) for '{table_name}' ({tcols})"
            )
        self._insert_registered(table_name, df.select(cols), cols, add_sys_cols=True)
        return n

    def insert_select(
        self,
        table_name: str,
        query: "Select",
        *,
        preserve_sys_ids: bool = False,
        need_count: bool = False,
    ) -> int | None:
        with self._root.lock:
            self._root.ensure_spill_dir()
            ref = self.qualified_table_name(table_name)
            if not preserve_sys_ids:
                sub = query.subquery()
                id_expr = sa.cast(
                    func.row_number().over() + self._max_sys_id(ref),
                    dc_types.Int64(),
                ).label("sys__id")
                query = sa.select(
                    id_expr, *(c for c in sub.c if c.name != "sys__id")
                ).select_from(sub)
            cols_sql = ", ".join(quote(c.name) for c in query.selected_columns)
            args = self.compile_to_args(query)
            cur = self._execute_raw(
                f"INSERT INTO {ref} ({cols_sql}) {args[0]}",
                args[1] if len(args) == 2 else None,
            )
            rows = cur.fetchall() if need_count else None
        if need_count and rows and rows[0][0] is not None:
            return int(rows[0][0])
        return None

    def copy_query_to_file(
        self,
        query: "Select",
        projections_sql: str,
        path: str,
        fmt: str,
        options_sql: str = "",
    ) -> None:
        args = self.compile_to_args(query)
        opts = f"FORMAT {fmt}, {options_sql}" if options_sql else f"FORMAT {fmt}"
        null_join = ", (SELECT false AS f) AS __dc_null" if fmt == "PARQUET" else ""
        copy_sql = (
            f"COPY (SELECT {projections_sql} "  # noqa: S608
            f"FROM ({args[0]}) AS __dc_src{null_join}) "
            f"TO {sql_str_literal(path)} ({opts})"
        )
        with self._root.lock:
            self._root.ensure_spill_dir()
            self._execute_raw(copy_sql, args[1] if len(args) == 2 else None)

    def copy_arrow_to_parquet(
        self,
        dst_pq: str,
        arrow_table: "pa.Table",
        projections_sql: str,
    ) -> None:
        with self._root.lock:
            self._ensure_open()
            with self._registered(arrow_table) as tmp_view:
                with parquet_publish_target(dst_pq) as tmp_pq:
                    self.conn.execute(
                        f"COPY (SELECT {projections_sql} "  # noqa: S608
                        f"FROM {quote(tmp_view)} AS __dc_src) "
                        f"TO {sql_str_literal(tmp_pq)} "
                        "(FORMAT PARQUET, COMPRESSION ZSTD)"
                    )

    def claim_writer_no(self, parts_table_name: str) -> int:
        with self._root.lock:
            ref = self.qualified_table_name(parts_table_name)
            sql = (
                f"INSERT INTO {ref} (part_key, writer_no, lo, hi) "  # noqa: S608
                f"SELECT NULL, w, (w << {ID_BITS}) + 1, w << {ID_BITS} FROM "
                f"(SELECT coalesce(max(writer_no), -1) + 1 AS w FROM {ref}) "
                "RETURNING writer_no"
            )
            with self.transaction() as conn:
                return int(conn.execute(sql).fetchone()[0])

    def is_checkpoint_group_ready(self, group_id: str) -> bool:
        if (cp_dir := self._root.checkpoints_dir) is None:
            return False
        with self._root.lock:
            if group_id in self._root.attached_cps:
                return True
        return (
            not os.path.exists(_checkpoint_db_path(cp_dir, group_id))
            or self.ensure_checkpoint_db(group_id, create=False) is not None
        )

    @contextmanager
    def transaction(self):
        self._ensure_open()
        if self._in_transaction:
            yield self.conn
            return
        self.conn.execute("BEGIN TRANSACTION")
        self._in_transaction = True
        try:
            yield self.conn
            self.conn.execute("COMMIT")
        except BaseException:
            with suppress(Exception):
                self.conn.execute("ROLLBACK")
            raise
        finally:
            self._in_transaction = False

    def has_table(self, name: str) -> bool:
        if (pq := self.parquet_path_for_table(name)) and os.path.isfile(pq):
            return True
        self._ensure_open()
        return self._find_table_db(name) is not None

    def list_tables(self, pattern: str = "") -> list[str]:
        self._ensure_open()
        if not pattern or pattern.startswith(
            (
                AbstractWarehouse.UDF_TABLE_NAME_PREFIX,
                AbstractWarehouse.TMP_TABLE_NAME_PREFIX,
                "%",
                "_",
            )
        ):
            self.ensure_checkpoint_db(create=False)
        names = {r[0] for r in self._tables_query("table_name")} | set(
            self._iter_managed_parquet_names()
        )
        if pattern:
            rx = _sql_like_to_regex(pattern)
            return sorted(n for n in names if rx.match(n))
        return sorted(names)

    def get_table(self, name: str) -> Table:
        if (
            not self.is_closed
            and not self.is_managed_parquet_name(name)
            and (tbl := self.metadata.tables.get(name)) is not None
        ):
            return tbl
        return self.reflect_table(name)

    def reflect_table(self, name: str) -> Table:
        if (pq := self.parquet_path_for_table(name)) and os.path.isfile(pq):
            return cast("Table", self.parquet_selectable(name, pq))
        self._ensure_open()
        if (db := self._find_table_db(name)) is None:
            self._drop_cached(name)
            raise TableMissingError(f"Table '{name}' not found")
        try:
            desc = self.conn.execute(
                f"DESCRIBE {quote(db)}.main.{quote(name)}"
            ).fetchall()
        except _import_duckdb().CatalogException as exc:
            raise TableMissingError(f"Table '{name}' not found") from exc
        cols = [
            Column(cn, _duckdb_type_to_sql_type(ct), nullable=(nn != "NO"))
            for cn, ct, nn, *_ in desc
        ]
        cached = self.metadata.tables.get(name)
        if cached is not None and [
            (c.name, c.type.compile(dialect=self.dialect)) for c in cached.columns
        ] == [(c.name, c.type.compile(dialect=self.dialect)) for c in cols]:
            return cached
        self._drop_cached(name)
        return Table(name, self.metadata, *cols, extend_existing=True)

    def _companion_table_db(self, name: str) -> str | None:
        comp = (
            name[:-6]
            if name.endswith("_parts")
            else f"{name}_parts"
            if name.startswith(AbstractWarehouse.UDF_TABLE_NAME_PREFIX)
            else None
        )
        if comp is None:
            return None
        rows = self._tables_query(
            "database_name", " AND table_name = ? LIMIT 1", [comp]
        )
        return rows[0][0] if rows else None

    def create_table(
        self, table: Table, if_not_exists: bool = True, *, kind: str | None = None
    ) -> None:
        self._ensure_open()
        target_db = self._companion_table_db(table.name) or (
            cp
            if (
                kind == "udf"
                or table.name.startswith(AbstractWarehouse.UDF_TABLE_NAME_PREFIX)
            )
            and (cp := self.ensure_checkpoint_db()) is not None
            else "memory"
        )
        sql = str(
            CreateTable(table, if_not_exists=if_not_exists).compile(
                dialect=self.dialect
            )
        )
        qt, qual = quote(table.name), f"{quote(target_db)}.main.{quote(table.name)}"
        if target_db != "memory":
            sql = sql.replace(
                f"TABLE IF NOT EXISTS {qt}", f"TABLE IF NOT EXISTS {qual}", 1
            ).replace(f"TABLE {qt}", f"TABLE {qual}", 1)
        self.conn.execute(sql)
        if kind == "udf" and not table.name.startswith(
            AbstractWarehouse.TMP_TABLE_NAME_PREFIX
        ):
            for idx in table.indexes:
                isql = str(
                    CreateIndex(idx, if_not_exists=if_not_exists).compile(
                        dialect=self.dialect
                    )
                )
                if target_db != "memory":
                    isql = isql.replace(f"ON {qt}", f"ON {qual}", 1)
                self.conn.execute(isql)

    def drop_table(self, table: Table, if_exists: bool = False) -> None:
        name, found = table.name, False
        if (pq := self.parquet_path_for_table(name)) and os.path.isfile(pq):
            with suppress(FileNotFoundError):
                os.unlink(pq)
            found = True
        if not found or (self._root.conn is not None and not self._root.closed):
            self._ensure_open()
            if (db := self._find_table_db(name)) is not None:
                self.conn.execute(
                    f"DROP TABLE IF EXISTS {quote(db)}.main.{quote(name)}"
                )
                found = True
            elif not found and not if_exists:
                self.conn.execute(
                    str(DropTable(table, if_exists=False).compile(dialect=self.dialect))
                )
        self._drop_cached(name)

    def _rename_to_managed_parquet(
        self, old_name: str, new_name: str, old_pq: str | None, src_is_pq: bool
    ) -> None:
        dst_pq = self.parquet_path_for_table(new_name)
        assert dst_pq is not None
        if src_is_pq:
            assert old_pq is not None
            os.makedirs(os.path.dirname(dst_pq), exist_ok=True)
            _publish_no_clobber(old_pq, dst_pq)
            return
        self._root.ensure_spill_dir()
        with parquet_publish_target(dst_pq) as tmp_pq:
            self.conn.execute(
                f"COPY (SELECT * FROM {self.qualified_table_name(old_name)}) TO "  # noqa: S608
                f"{sql_str_literal(tmp_pq)} (FORMAT PARQUET, COMPRESSION ZSTD)"
            )
        src_db = self._find_table_db(old_name) or "memory"
        self.conn.execute(
            f"DROP TABLE IF EXISTS {quote(src_db)}.main.{quote(old_name)}"
        )

    def _rename_db_table(self, old_name: str, new_name: str) -> None:
        if (src_db := self._find_table_db(old_name)) is None:
            raise TableRenameError(f"Table '{old_name}' not found for rename")
        target_db = (
            cp
            if new_name.startswith(AbstractWarehouse.UDF_TABLE_NAME_PREFIX)
            and src_db == "memory"
            and (cp := self.ensure_checkpoint_db()) is not None
            else src_db
        )
        src_q = f"{quote(src_db)}.main.{quote(old_name)}"
        dst_q = f"{quote(target_db)}.main.{quote(new_name)}"
        if target_db == src_db:
            self.conn.execute(f"ALTER TABLE {src_q} RENAME TO {quote(new_name)}")
            return
        ddl = self._tables_query(
            "sql", " AND database_name = ? AND table_name = ?", [src_db, old_name]
        )[0][0]
        for pfx in (
            f"CREATE TABLE {quote(old_name)}",
            f'CREATE TABLE "{old_name}"',
            f"CREATE TABLE {old_name}",
        ):
            if ddl.startswith(pfx):
                ddl = f"CREATE TABLE {dst_q}" + ddl[len(pfx) :]
                break
        self.conn.execute(ddl)
        try:
            self.conn.execute(f"INSERT INTO {dst_q} SELECT * FROM {src_q}")  # noqa: S608
        except BaseException:
            with suppress(Exception):
                self.conn.execute(f"DROP TABLE IF EXISTS {dst_q}")
            raise
        self.conn.execute(f"DROP TABLE {src_q}")

    def rename_table(self, old_name: str, new_name: str) -> None:
        with self._root.lock:
            self._ensure_open()
            if old_name == new_name:
                return
            for (existing,) in self._tables_query(
                "table_name", " AND lower(table_name) = ?", [new_name.lower()]
            ):
                if existing != old_name:
                    raise TableRenameError(
                        f"Cannot rename '{old_name}' to '{new_name}': "
                        f"'{existing}' exists"
                    )
            if (dst_pq := self.parquet_path_for_table(new_name)) and os.path.exists(
                dst_pq
            ):
                raise TableRenameError(
                    f"Cannot rename '{old_name}' to '{new_name}': '{dst_pq}' exists"
                )
            old_pq = self.parquet_path_for_table(old_name)
            try:
                if self.is_managed_parquet_name(new_name):
                    self._rename_to_managed_parquet(
                        old_name,
                        new_name,
                        old_pq,
                        bool(old_pq and os.path.isfile(old_pq)),
                    )
                else:
                    self._rename_db_table(old_name, new_name)
            except TableRenameError:
                raise
            except Exception as e:
                raise TableRenameError(
                    f"Failed to rename '{old_name}' to '{new_name}': {e}"
                ) from e
            self._drop_cached(old_name, new_name)


class DuckDBDataTable(DataTable):
    _cached_table: Table | None = None

    def get_table(self) -> Table:
        if self._cached_table is not None:
            return self._cached_table
        if (
            isinstance(self.engine, DuckDBDatabaseEngine)
            and (
                sel := self.engine.managed_selectable(
                    self.name, column_types=self.column_types or None
                )
            )
            is not None
        ):
            self._cached_table = cast("Table", sel)
            return self._cached_table
        return super().get_table()

    @classmethod
    def sys_columns(cls):
        return [
            sa.Column("sys__id", dc_types.Int64, nullable=True),
            sa.Column(
                "sys__rand",
                dc_types.Int64,
                nullable=False,
                server_default=sa.text(RAND_INT_SQL),
            ),
        ]


class DuckDBSchema(Schema[DuckDBDataTable]):
    def __init__(self) -> None:
        self.dataset_row_cls = DuckDBDataTable


def _cast_extracted_text(ext: Any, sql_t: Any) -> Any:
    if isinstance(sql_t, dc_types.String):
        return ext
    return (
        func.encode(ext) if isinstance(sql_t, dc_types.Binary) else sa.cast(ext, sql_t)
    )


def _duckdb_unnest_expr(
    elem: Any, spec: UnnestColumnSpec, sql_t: Any, *, is_json_elem: bool
) -> Any:
    doc = sa.cast(elem, sa.VARCHAR)
    if spec.field_path:
        path = sa.literal(
            "$"
            + "".join(
                f".{p}" if p.isidentifier() else f".{json.dumps(p, ensure_ascii=False)}"
                for p in spec.field_path
            )
        )
        raw, is_null = (
            func.json_extract(doc, path),
            func.json_type(doc, path) == sa.literal("NULL"),
        )
        if spec.type_tag is not None:
            return sa.case(
                (
                    sa.and_(raw.is_not(None), sa.not_(is_null)),
                    sa.literal(spec.type_tag),
                ),
                else_=sa.null(),
            )
        if isinstance(sql_t, (dc_types.String, dc_types.DateTime, dc_types.Binary)):
            return _cast_extracted_text(
                sa.case(
                    (is_null, sa.null()), else_=func.json_extract_string(doc, path)
                ),
                sql_t,
            )
        return sa.case((is_null, sa.null()), else_=sa.cast(raw, sql_t))

    if spec.type_tag is not None:
        res: Any = sa.case(
            (
                sa.and_(elem.is_not(None), doc != sa.literal("null")),
                sa.literal(spec.type_tag),
            ),
            else_=sa.null(),
        )
    elif not is_json_elem:
        res = elem
    else:
        valid = func.json_valid(doc)
        jtype = sa.case((valid, func.json_type(doc)), else_=sa.null())
        if isinstance(sql_t, dc_types.String):
            cases: list[tuple[Any, Any]] = [(sa.not_(valid), doc)]
            if getattr(sql_t, "dc_nullable", False):
                cases.append((jtype == sa.literal("NULL"), sa.null()))
            cases.append(
                (
                    jtype == sa.literal("VARCHAR"),
                    func.json_extract_string(doc, sa.literal("$")),
                )
            )
            res = sa.case(*cases, else_=doc)
        elif isinstance(sql_t, (dc_types.DateTime, dc_types.Binary)):
            ext = sa.case(
                (jtype == sa.literal("NULL"), sa.null()),
                (valid, func.json_extract_string(doc, sa.literal("$"))),
                else_=doc,
            )
            res = _cast_extracted_text(ext, sql_t)
        else:
            null_cond = (
                doc == sa.literal("null")
                if isinstance(sql_t, (dc_types.Array, dc_types.JSON))
                else jtype == sa.literal("NULL")
            )
            res = sa.case((null_cond, sa.null()), else_=sa.cast(elem, sql_t))
    return res


class DuckDBWarehouse(AbstractWarehouse):
    """In-memory DuckDB Warehouse with managed Parquet datasets and checkpoint DBs."""

    FULL_JOIN_VERSION = 1
    db: DuckDBDatabaseEngine

    supports_native_scan: bool = True
    supports_local_native_scan: bool = True
    supports_native_file_row_number: bool = True
    supports_generic_http_native_scan: bool = True
    supported_native_formats: frozenset[str] = frozenset({"parquet", "csv", "jsonl"})
    supported_native_compressions: frozenset[str] = frozenset(
        {"uncompressed", "gzip", "zstd"}
    )
    remote_native_scan_hint: str = " (for DuckDB, set DATACHAIN_DUCKDB_HTTPFS=install)"
    supports_local_native_export: bool = True
    supports_single_pass_native_copy: bool = True
    supports_arrow_export: bool = True
    supports_arrow_ingestion: bool = True

    def can_single_pass_copy(self, *, save: bool = False) -> bool:
        return bool(self.supports_single_pass_native_copy) and (
            not save or self.db.datasets_dir is not None
        )

    def copy_query_to_file(
        self,
        query: "Select",
        projections_sql: str,
        path: str,
        fmt: str,
        options_sql: str = "",
    ) -> None:
        self.db.copy_query_to_file(query, projections_sql, path, fmt, options_sql)

    def rewrite_parquet_kv_metadata(
        self, path: str, columns: Sequence[str], options_sql: str
    ) -> None:
        rewritten = path + ".rewrite.parquet"
        cols = ", ".join(
            f"CASE WHEN __dc_null.f THEN NULL ELSE __dc_src.{quote_ident(c)} END"
            f" AS {quote_ident(c)}"
            for c in columns
        )
        opts = f"FORMAT PARQUET, {options_sql}" if options_sql else "FORMAT PARQUET"
        src = f"read_parquet({escape_glob_sql(path)}, hive_partitioning=false)"
        sql = (
            f"COPY (SELECT {cols} FROM {src} AS __dc_src,"  # noqa: S608
            f" (SELECT false AS f) AS __dc_null)"
            f" TO {sql_str_literal(rewritten)} ({opts})"
        )
        try:
            with self.db._root.lock:
                self.db._execute_raw(sql)
            os.replace(rewritten, path)
        except BaseException:
            with suppress(OSError):
                os.unlink(rewritten)
            raise

    def read_parquet_stats_and_preview(
        self,
        path: str,
        columns: Sequence[str],
        size_columns: Sequence[str],
        preview_limit: int,
    ) -> tuple[int, list[tuple[Any, ...]]]:
        src = f"read_parquet({escape_glob_sql(path)}, hive_partitioning=false)"
        total_size = 0
        cols = ", ".join(quote_ident(c) for c in columns)
        with self.db._root.lock:
            if size_columns:
                sum_expr = " + ".join(
                    f"COALESCE(SUM(CAST({quote_ident(c)} AS HUGEINT)), 0)"
                    for c in size_columns
                )
                row = next(self.db.execute_str(f"SELECT {sum_expr} FROM {src}"), (0,))  # noqa: S608
                total_size = int(row[0] or 0)
            preview = list(
                self.db.execute_str(f"SELECT {cols} FROM {src} LIMIT {preview_limit}")  # noqa: S608
            )
        return total_size, preview

    def build_native_scan_select(
        self, plan: Any, batch: Any, **kwargs: Any
    ) -> "Select":
        from datachain.data_storage.warehouse import duckdb_parquet as _dp

        return _dp.build_native_scan_select(plan, batch, **kwargs)

    def inspect_parquet_batch_footers(
        self,
        batch: Any,
        plan: Any,
        *,
        check_null_free: bool = False,
        compute_row_offsets: bool = False,
    ) -> tuple[bool, list[int] | None]:
        from datachain.data_storage.warehouse import duckdb_parquet as _dp

        return _dp.inspect_parquet_batch_footers(
            self,
            batch,
            plan,
            check_null_free=check_null_free,
            compute_row_offsets=compute_row_offsets,
        )

    def native_scan_context(self, batch: Any, *, plan: Any = None) -> Any:
        from datachain.data_storage.warehouse import duckdb_parquet as _dp

        return _dp.native_scan_context(self, batch, plan=plan)

    def supports_remote_native_scan(self) -> bool:
        from datachain.data_storage.warehouse import duckdb_parquet as _dp

        return _dp.ensure_httpfs(self)

    def insert_native_files(
        self, table: Table, plan: Any, batch: Any, *, first_id: int = 1
    ) -> int:
        from datachain.data_storage.warehouse import duckdb_parquet as _dp

        return _dp.insert_native_files(self, table, plan, batch, first_id=first_id)

    @classmethod
    def normalize_init_args(cls, args: dict[str, Any]) -> dict[str, Any]:
        if "db_file" not in args:
            return args
        out = dict(args)
        db_file = out.pop("db_file")
        warnings.warn(
            "DATACHAIN_WAREHOUSE_ARG_DB_FILE is deprecated; "
            "mapping to legacy_sqlite_db for DuckDBWarehouse.",
            DeprecationWarning,
            stacklevel=3,
        )
        if db_file == ":memory:":
            out.setdefault("in_memory", True)
        else:
            out.setdefault("legacy_sqlite_db", db_file)
            canon = os.path.realpath(db_file)
            default_db = os.path.realpath(DataChainDir.find().db)
            if canon != default_db:
                scoped_root = f"{canon}.duckdb_data"
                out.setdefault("datasets_dir", os.path.join(scoped_root, "datasets"))
                out.setdefault(
                    "checkpoints_dir", os.path.join(scoped_root, "checkpoints")
                )
                out.setdefault("temp_dir", os.path.join(scoped_root, "tmp"))
        return out

    def __init__(
        self,
        db: DuckDBDatabaseEngine | None = None,
        datasets_dir: str | None = None,
        checkpoints_dir: str | None = None,
        temp_dir: str | None = None,
        legacy_sqlite_db: str | None = None,
        in_memory: bool | str = False,
        team_id: str | None = None,
        read_only: bool = False,
    ) -> None:
        self.schema: DuckDBSchema = DuckDBSchema()
        super().__init__()
        self.team_id = team_id
        self._metastore_ref: weakref.ref[AbstractMetastore] | None = None
        self._migrate_legacy_hook: Callable[[DatasetRecord, str], None] | None = None
        self.db = db or DuckDBDatabaseEngine(
            datasets_dir=datasets_dir,
            checkpoints_dir=checkpoints_dir,
            temp_dir=temp_dir,
            legacy_sqlite_db=legacy_sqlite_db,
            in_memory=in_memory,
            read_only=read_only,
        )

    def _get_metastore(self) -> "AbstractMetastore | None":
        ms = self._metastore_ref() if self._metastore_ref is not None else None
        if ms is None or getattr(getattr(ms, "db", None), "is_closed", False):
            return None
        return ms

    def _resolve_legacy_sqlite_db(
        self, metastore: "AbstractMetastore | None" = None
    ) -> str | None:
        legacy_db = self.db.legacy_sqlite_db
        ms_db = getattr(getattr(metastore, "db", None), "db_file", None)
        if (
            (not legacy_db or not os.path.isfile(legacy_db))
            and isinstance(ms_db, str)
            and ms_db != ":memory:"
            and os.path.isfile(ms_db)
        ):
            legacy_db = ms_db
        return legacy_db if legacy_db and os.path.isfile(legacy_db) else None

    def initialize_storage(self, metastore: "AbstractMetastore") -> None:
        self._metastore_ref = weakref.ref(metastore)
        if self.db._root.read_only:
            return
        ds_dir = self.db.datasets_dir
        if not ds_dir:
            return
        legacy_db = self._resolve_legacy_sqlite_db(metastore)
        if legacy_db:
            with self.db._root.lock:
                self.db._root.legacy_sqlite_db = legacy_db
            from datachain.data_storage.warehouse.legacy_sqlite_migration import (
                check_legacy_sqlite_storage,
            )

            try:
                check_legacy_sqlite_storage(metastore, self, legacy_db)
            except (DataChainError, OSError) as exc:
                logger.warning(
                    "Skipping legacy SQLite migration check for '%s': %s",
                    legacy_db,
                    exc,
                )

    def migrate_legacy_storage(
        self,
        metastore: "AbstractMetastore",
        *,
        prune: bool = False,
        on_migrated: Callable[[str, str], None] | None = None,
    ) -> Any | None:
        if self.db._root.read_only:
            raise DataChainError(
                "Cannot migrate legacy storage on a read-only warehouse"
            )
        legacy_db = self._resolve_legacy_sqlite_db(metastore)
        if not legacy_db:
            return None
        from datachain.data_storage.warehouse.legacy_sqlite_migration import (
            migrate_legacy_sqlite_datasets,
        )

        return migrate_legacy_sqlite_datasets(
            metastore,
            self,
            legacy_db,
            prune=prune,
            on_migrated=on_migrated,
        )

    def _ensure_legacy_migrated(self, dataset: DatasetRecord, version: str) -> None:
        if not self.db.datasets_dir or not dataset.has_version(version):
            return
        dv = dataset.get_version(version)
        if dv.is_external or dv.status != DatasetStatus.COMPLETE:
            return
        name = self.dataset_table_name(dataset, version)
        pq_path = self.db.parquet_path_for_table(name)
        if not pq_path or os.path.isfile(pq_path):
            return
        if not (legacy_db := self._resolve_legacy_sqlite_db(self._get_metastore())):
            return
        if self.db._root.read_only:
            if self._migrate_legacy_hook is not None:
                self._migrate_legacy_hook(dataset, version)
            return
        from datachain.data_storage.warehouse.legacy_sqlite_migration import (
            migrate_legacy_sqlite_dataset_version,
        )

        migrate_legacy_sqlite_dataset_version(
            self, legacy_db, dataset, version, metastore=self._get_metastore()
        )

    def dataset_table_name(self, dataset: DatasetRecord, version: str) -> str:
        dv = dataset.get_version(version)
        uid = (dv.uuid or "").replace("-", "").lower()
        suffix = f"{dv.id}_{uid}" if uid else str(dv.id)
        return f"{self.DATASET_TABLE_PREFIX}v_{suffix}"

    def dataset_rows(
        self,
        dataset: DatasetRecord,
        version: str | None = None,
        column: str = "file",
    ):
        ver = version or dataset.latest_version
        self._ensure_legacy_migrated(dataset, ver)
        return super().dataset_rows(dataset, version=version, column=column)

    def dataset_table_preview(
        self, table: "FromClause", limit: int
    ) -> list[dict[str, Any]]:
        preview_query = sa.select(table).limit(sa.literal_column(str(int(limit))))
        codec = self.row_codec(preview_query.selected_columns)
        col_keys = list(table.c.keys())
        return [
            dict(zip(col_keys, row, strict=True))
            for row in codec.decode_rows(self.db.execute(preview_query))
        ]

    def dataset_version_info(
        self,
        dataset: DatasetRecord,
        version: str,
        *,
        include_stats: bool,
        preview_limit: int,
    ) -> tuple[int | None, int | None, list[dict[str, Any]]]:
        self._ensure_legacy_migrated(dataset, version)
        table_name = self.dataset_table_name(dataset, version)
        if not self.has_table(table_name):
            raise TableMissingError(f"Table '{table_name}' not found")
        table = self.dataset_table_for_version(dataset, version)
        num_objects = size = None
        if include_stats:
            num_objects, size = self._dataset_stats_for_table(dataset, table)
        return num_objects, size, self.dataset_table_preview(table, preview_limit)

    def dataset_stats(
        self, dataset: DatasetRecord, version: str
    ) -> tuple[int | None, int | None]:
        self._ensure_legacy_migrated(dataset, version)
        return super().dataset_stats(dataset, version)

    def dataset_table_selectable(
        self, dataset: DatasetRecord, version: str, columns: Sequence[sa.Column]
    ) -> "FromClause":
        self._ensure_legacy_migrated(dataset, version)
        name = self.dataset_table_name(dataset, version)
        if (sel := self.db.managed_selectable(name, columns=columns)) is not None:
            return sel
        return super().dataset_table_selectable(dataset, version, columns)

    def prepare_rename_dataset_tables(self, dataset: DatasetRecord) -> None:
        # Migrate any unmigrated legacy SQLite versions under the old name BEFORE
        # the metastore commits the rename so a migration failure leaves the
        # legacy table intact and reachable under its original name.
        if not self.db.datasets_dir or not self._resolve_legacy_sqlite_db():
            return
        full_ds = dataset
        if (ms := self._get_metastore()) is not None:
            try:
                full_ds = ms.get_dataset(
                    dataset.name,
                    namespace_name=dataset.project.namespace.name,
                    project_name=dataset.project.name,
                    versions=None,
                    include_incomplete=True,
                )
            except DatasetNotFoundError:
                return
        if not full_ds._versions_loaded:
            return
        for v in full_ds.versions:
            self._ensure_legacy_migrated(full_ds, v.version)

    def rename_dataset_tables(
        self, dataset: DatasetRecord, dataset_updated: DatasetRecord
    ) -> None:
        return  # Version-ID Parquet files make dataset renames/moves metadata-only.

    def cleanup_orphan_files(
        self,
        *,
        known_version_ids: set[int] | Callable[[], set[int] | None] | None = None,
        staging_dirs: Sequence[str] | None = None,
        min_age_seconds: float = _ORPHAN_MIN_AGE_SECONDS,
    ) -> int:
        if known_version_ids is None and (ms := self._get_metastore()) is not None:
            known_version_ids = ms.get_all_dataset_version_ids
        return self.db.cleanup_orphan_files(
            known_version_ids=known_version_ids,
            staging_dirs=staging_dirs,
            min_age_seconds=min_age_seconds,
        )

    def has_checkpoint_storage(self, run_group_id: str) -> bool:
        cp_dir = self.db.checkpoints_dir
        if cp_dir is None:
            return False
        with self.db._root.lock:
            if run_group_id in self.db._root.attached_cps:
                return True
        return os.path.exists(_checkpoint_db_path(cp_dir, run_group_id))

    @staticmethod
    def _checkpoint_tables_to_drop(
        run_group_id: str,
        checkpoints: Sequence["Checkpoint"],
        alias_tables: set[str],
        *,
        inactive: bool,
    ) -> tuple[list["Checkpoint"], set[str]]:
        from datachain.data_storage.schema import parts_table_name

        # Only UDF checkpoints are backed by tables in the checkpoint DB;
        # dataset-save checkpoints live solely in the metastore.
        udf_cps = [
            ch for ch in checkpoints if ch.partial or ch.table_name in alias_tables
        ]
        to_drop: set[str] = set()
        for ch in udf_cps:
            if ch.table_name in alias_tables:
                to_drop.add(ch.table_name)
            if ch.partial:
                pt = parts_table_name(ch.table_name)
                if pt in alias_tables:
                    to_drop.add(pt)
                prefix = f"{ch.table_name}_"
                to_drop.update(t for t in alias_tables if t.startswith(prefix))
        expired_job_ids = {ch.job_id for ch in checkpoints}
        in_prefix = f"udf_{run_group_id}_"
        for t in alias_tables:
            if (
                (inactive and t.startswith("tmp_"))
                or (inactive and t.startswith(in_prefix) and t.endswith("_input"))
                or (
                    t.startswith("udf_")
                    and t.endswith("_partition")
                    and (inactive or any(jid in t for jid in expired_job_ids))
                )
            ):
                to_drop.add(t)
        return udf_cps, to_drop

    def _cleanup_group_checkpoint_db_locked(
        self,
        cp_dir: str,
        run_group_id: str,
        checkpoints: Sequence["Checkpoint"],
        *,
        inactive: bool,
        cur_rg: str | None,
        before_drop: Callable[[list["Checkpoint"]], None] | None = None,
    ) -> tuple[list["Checkpoint"], bool]:
        was_attached = run_group_id in self.db._root.attached_cps
        cp_path = _checkpoint_db_path(cp_dir, run_group_id)
        alias = self.db._root.attached_cps.get(run_group_id)
        if alias is None and os.path.exists(cp_path):
            alias = self.db._attach_checkpoint_db_locked(
                cp_dir, run_group_id, create=False
            )
            if alias is None:
                return [], False
        udf_cps: list[Checkpoint] = []
        dropped = True
        try:
            if alias is not None:
                self.db._ensure_open()
                alias_tables = {
                    r[0]
                    for r in self.db._tables_query(
                        "table_name", " AND database_name = ?", [alias]
                    )
                }
                udf_cps, to_drop = self._checkpoint_tables_to_drop(
                    run_group_id, checkpoints, alias_tables, inactive=inactive
                )
                if before_drop is not None and udf_cps:
                    before_drop(udf_cps)
                for tbl_name in to_drop:
                    self.db.conn.execute(
                        f"DROP TABLE IF EXISTS {quote(alias)}.main.{quote(tbl_name)}"
                    )
            if inactive:
                dropped = self.db._drop_empty_checkpoint_db_locked(cp_dir, run_group_id)
        finally:
            if run_group_id != cur_rg and not was_attached:
                self.db._detach_checkpoint_db_locked(run_group_id)
        return udf_cps, dropped

    def cleanup_run_group_checkpoints(
        self,
        run_group_id: str,
        checkpoints: Sequence["Checkpoint"],
        *,
        check_active: Callable[[], bool],
        before_drop: Callable[[list["Checkpoint"]], None] | None = None,
    ) -> list["Checkpoint"]:
        if (cp_dir := self.db.checkpoints_dir) is None:
            return []
        cur_rg = self.db._current_job_and_run_group()[1]
        # Strict lock hierarchy: self.db._root.lock FIRST,
        # interprocess_file_lock SECOND.
        with self.db._root.lock:
            if not os.path.isdir(cp_dir) and run_group_id not in (
                self.db._root.attached_cps
            ):
                return []
            os.makedirs(cp_dir, exist_ok=True)
            with interprocess_file_lock(_checkpoint_lock_path(cp_dir)):
                if check_active():
                    return []
                udf_cps, dropped = self._cleanup_group_checkpoint_db_locked(
                    cp_dir,
                    run_group_id,
                    checkpoints,
                    inactive=True,
                    cur_rg=cur_rg,
                    before_drop=before_drop,
                )
                return udf_cps if dropped else []

    def cleanup_checkpoint_tables(
        self,
        checkpoints: Sequence["Checkpoint"],
        inactive_group_ids: Sequence[str],
        *,
        job_to_group: dict[str, str] | None = None,
    ) -> list["Checkpoint"]:
        if (cp_dir := self.db.checkpoints_dir) is None:
            return super().cleanup_checkpoint_tables(
                checkpoints, inactive_group_ids, job_to_group=job_to_group
            )
        j2g = job_to_group or {}
        by_group: dict[str, list[Checkpoint]] = {}
        ungrouped: list[Checkpoint] = []
        for ch in checkpoints:
            if (gid := j2g.get(ch.job_id)) is None:
                ungrouped.append(ch)
            else:
                by_group.setdefault(gid, []).append(ch)
        inactive_set = set(inactive_group_ids)
        groups = [g for g in dict.fromkeys([*by_group, *inactive_group_ids]) if g]
        cleaned: list[Checkpoint] = []
        try:
            if ungrouped:
                cleaned.extend(
                    super().cleanup_checkpoint_tables(
                        ungrouped, [], job_to_group=job_to_group
                    )
                )
            cur_rg = self.db._current_job_and_run_group()[1]
            if groups:
                has_storage = os.path.isdir(cp_dir)
                if not has_storage:
                    with self.db._root.lock:
                        has_storage = any(
                            g in self.db._root.attached_cps for g in groups
                        )
                if has_storage:
                    os.makedirs(cp_dir, exist_ok=True)
                    for gid in groups:
                        group_cps = by_group.get(gid, [])
                        with (
                            self.db._root.lock,
                            interprocess_file_lock(_checkpoint_lock_path(cp_dir)),
                        ):
                            _, ok = self._cleanup_group_checkpoint_db_locked(
                                cp_dir,
                                gid,
                                group_cps,
                                inactive=gid in inactive_set,
                                cur_rg=cur_rg,
                            )
                        if ok:
                            cleaned.extend(group_cps)
                else:
                    for gid in groups:
                        cleaned.extend(by_group.get(gid, []))
        finally:
            self.db.cleanup_orphan_files()
        return cleaned

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if not self.db.owns_root:
            self.close()

    def close_on_exit(self) -> None:
        self.db.close_root()

    def clone(self, use_new_connection: bool = False) -> "DuckDBWarehouse":
        cloned = DuckDBWarehouse(db=self.db.clone())
        cloned._metastore_ref = self._metastore_ref
        cloned._migrate_legacy_hook = self._migrate_legacy_hook
        return cloned

    def clone_params(self) -> tuple[Callable[..., Any], list[Any], dict[str, Any]]:
        return (
            DuckDBWarehouse.init_after_clone,
            [],
            {"db_clone_params": self.db.clone_params()},
        )

    @classmethod
    def serialize_callable_name(cls) -> str:
        return "duckdb.warehouse.init_after_clone"

    @classmethod
    def init_after_clone(
        cls, *, db_clone_params: tuple[Callable, list, dict[str, Any]]
    ) -> "DuckDBWarehouse":
        fn, args, kwargs = db_clone_params
        return cls(db=fn(*args, **kwargs))

    @staticmethod
    def _check_case_insensitive_columns(columns: Sequence[sa.Column]) -> None:
        seen: dict[str, str] = {}
        for col in columns:
            low = col.name.lower()
            if (prev := seen.get(low)) is not None:
                raise DataChainError(
                    "Duplicate column name (case-insensitive): "
                    f"{prev!r} and {col.name!r}"
                )
            seen[low] = col.name

    def create_dataset_rows_table(
        self, name: str, columns: Sequence[sa.Column] = (), if_not_exists: bool = True
    ) -> Table:
        if if_not_exists and self.db.has_table(name):
            return self.db.get_table(name)
        table = self.schema.dataset_row_cls.new_table(
            name, columns=columns, metadata=self.db.metadata
        )
        self._check_case_insensitive_columns(list(table.columns))
        self.db.create_table(table, if_not_exists=if_not_exists)
        return table

    def get_dataset_sources(
        self, dataset: DatasetRecord, version: str
    ) -> list[StorageURI]:
        dr = self.dataset_rows(dataset, version)
        return [
            StorageURI(r[0])
            for r in self.db.execute(
                dr.select(dr.c("source", column="file")).distinct()
            )
        ]

    def insert_arrow(self, table: Table, batch: "pa.RecordBatch") -> None:
        if batch.num_rows:
            self.db._insert_registered(table.name, batch, batch.schema.names)

    @staticmethod
    def _needs_arrow(t: Table, cols: Sequence[str], data: Sequence[tuple]) -> bool:
        return len(data) > _ARROW_INSERT_MIN_ROWS or any(
            isinstance(t.c[n].type, dc_types.Array) for n in cols if n in t.c
        )

    def _insert_with_appender(
        self, ref: str, cols: Sequence[str], data: Sequence[tuple]
    ) -> bool:
        try:
            with self.db.conn.appender(ref, columns=list(cols)) as app:
                app.append_rows(data)
            return True
        except (TypeError, ValueError, OverflowError) as exc:
            logger.debug("Appender fallback for %s: %s", ref, exc)
            return False
        except Exception as exc:
            if _is_duckdb_fallback_error(exc):
                logger.debug("Appender fallback for %s: %s", ref, exc)
                return False
            raise

    def _insert_with_literals(
        self, ref: str, cols: Sequence[str], lit_rows: Sequence[str]
    ) -> None:
        names_sql = ", ".join(quote(c) for c in cols)
        prefix = f"INSERT INTO {ref} ({names_sql}) VALUES "  # noqa: S608
        for i in range(0, len(lit_rows), _LITERAL_INSERT_CHUNK_SIZE):
            chunk = lit_rows[i : i + _LITERAL_INSERT_CHUNK_SIZE]
            self.db.conn.execute(prefix + ", ".join(chunk))

    def _insert_fallback(
        self,
        t: Table,
        ref: str,
        cols: Sequence[str],
        data: Sequence[tuple],
        batch: "pa.Table | None" = None,
    ) -> None:
        if batch is None and self._needs_arrow(t, cols, data):
            batch = _rows_to_arrow_batch(t, cols, data)
        if batch is not None:
            self.db._insert_registered(t.name, batch, cols)
        else:
            self.db.executemany(_insert_sql(ref, cols), data)

    def insert_block(
        self,
        table: Table,
        columns: Sequence[str],
        rows: Sequence[tuple],
        parts: Table | None = None,
        ledger: Sequence[tuple] = (),
    ) -> None:
        jobs: list[tuple[Table, Sequence[str], Sequence[tuple]]] = [
            (table, columns, rows)
        ]
        if ledger:
            assert parts is not None
            jobs.append((parts, LEDGER_COLUMNS, ledger))
        active = [(t, cols, data) for t, cols, data in jobs if data]
        if not active:
            return
        self.db._ensure_open()
        has_appender = hasattr(self.db.conn, "appender")
        cold_arrow = "pyarrow" not in sys.modules
        appender_limit = _APPENDER_COLD_MAX_ROWS if cold_arrow else _APPENDER_MAX_ROWS
        literal_limit = (
            _LITERAL_INSERT_MAX_ROWS if cold_arrow else _ARROW_INSERT_MIN_ROWS
        )
        prep: list[tuple[Table, Sequence[str], Sequence[tuple], str, Any]] = []
        for t, cols, data in active:
            if (
                has_appender
                and cols
                and len(data) <= appender_limit
                and not any(_has_dict(v) for row in data for v in row)
            ):
                prep.append((t, cols, data, "appender", None))
            elif (
                not has_appender
                and cols
                and len(data) <= literal_limit
                and (lit_rows := _format_literal_rows(data)) is not None
            ):
                prep.append((t, cols, data, "literal", lit_rows))
            else:
                batch = (
                    _rows_to_arrow_batch(t, cols, data)
                    if self._needs_arrow(t, cols, data)
                    else None
                )
                mode = "arrow" if batch is not None else "exec"
                prep.append((t, cols, data, mode, batch))

        with self.db.transaction():
            for t, cols, data, mode, payload in prep:
                ref = self.db.qualified_table_name(t.name)
                if mode == "appender":
                    if not self._insert_with_appender(ref, cols, data):
                        self._insert_fallback(t, ref, cols, data)
                elif mode == "literal":
                    self._insert_with_literals(ref, cols, payload)
                elif mode == "arrow":
                    self.db._insert_registered(t.name, payload, cols)
                else:
                    self.db.executemany(_insert_sql(ref, cols), data)

    def claim_writer_no(self, parts: Table) -> int:
        return self.db.claim_writer_no(parts.name)

    def dataset_rows_arrow(self, query: "Select") -> "pa.Table":
        with self.clone(use_new_connection=True) as wh:
            return wh.db.execute_arrow(query)

    def _build_parquet_projections(
        self,
        columns: Sequence[sa.Column],
        source_names: set[str],
        *,
        preserve_sys_ids: bool = False,
    ) -> str:
        target_cols = self.schema.dataset_row_cls.new_table(
            "__dc_stage", columns=columns
        ).columns
        self._check_case_insensitive_columns(list(target_cols))
        type_compiler = self.db.dialect.type_compiler_instance
        projections: list[str] = []
        for col in target_cols:
            ddl_type = type_compiler.process(col.type)
            q_col = quote(col.name)
            if col.name == "sys__id" and not (
                preserve_sys_ids and "sys__id" in source_names
            ):
                expr = f"CAST(row_number() OVER () AS {ddl_type})"
            elif col.name == "sys__rand" and "sys__rand" not in source_names:
                expr = f"CAST({RAND_INT_SQL} AS {ddl_type})"
            elif col.name in source_names:
                expr = f"CAST(__dc_src.{q_col} AS {ddl_type})"
            else:
                expr = f"CAST(NULL AS {ddl_type})"
            projections.append(f"{expr} AS {q_col}")
        return ", ".join(projections)

    def create_dataset_from_arrow(
        self,
        table_name: str,
        columns: Sequence[sa.Column],
        arrow_table: "pa.Table",
    ) -> None:
        dst_pq = self.db.parquet_path_for_table(table_name)
        if dst_pq is not None:
            projections_sql = self._build_parquet_projections(
                columns, set(arrow_table.column_names)
            )
            self.db.copy_arrow_to_parquet(dst_pq, arrow_table, projections_sql)
            return

        staging_table = self.create_dataset_rows_table(
            self.temp_table_name(), columns=columns
        )
        try:
            if arrow_table.num_rows:
                self.db._insert_registered(
                    staging_table.name,
                    arrow_table,
                    arrow_table.column_names,
                    add_sys_cols=True,
                )
            self.rename_table(staging_table, table_name)
        except BaseException:
            with suppress(Exception):
                self.drop_table(staging_table, if_exists=True)
            raise

    def dataset_rows_select(
        self, query: "Select", **kwargs
    ) -> Generator[Sequence[Any], None, None]:
        batch_size = kwargs.pop("batch_size", SELECT_BATCH_SIZE)
        codec = self.row_codec(query.selected_columns)
        needs_decode = bool(codec._decoded)
        with self.clone(use_new_connection=True) as wh:
            cur = wh.db.execute_cursor(query)
            if cur.description is None:
                return
            while batch := cur.fetchmany(batch_size):
                if needs_decode:
                    yield from codec.decode_rows(batch)
                else:
                    yield from batch

    def dataset_select_paginated(
        self, query: Any, page_size: int | None = None
    ) -> Generator[Sequence[Any], None, None]:
        cols = query.selected_columns
        if names := [n for n in (PARTITION_COLUMN_ID, "sys__id") if n in cols]:
            query = query.order_by(None).order_by(*(cols[n] for n in names))
        yield from self.dataset_rows_select(
            query, batch_size=page_size or SELECT_BATCH_SIZE
        )

    def instr(self, source: Any, target: Any) -> "ColumnElement":
        return func.instr(source, target) > 0

    def get_table(self, name: str) -> Table:
        return self.db.reflect_table(name)

    def get_temp_table_names(self) -> list[str]:
        if self.db._root.conn is None or self.db._root.closed:
            return []
        return [
            t
            for t in self.list_tables(pattern=f"{self.TMP_TABLE_NAME_PREFIX}%")
            if self.is_temp_table_name(t)
        ]

    def rename_table(self, old_table: Table, new_name: str) -> Table:
        if not self.db.is_managed_parquet_name(new_name):
            return super().rename_table(old_table, new_name)
        self.db.rename_table(old_table.name, new_name)
        sel = self.db.managed_selectable(new_name, columns=list(old_table.columns))
        assert sel is not None
        return cast("Table", sel)

    def type_codec(self, sql_type: Any) -> dc_codec.TypeCodec:
        codec = dc_codec.value_codec(
            sql_type,
            self.column_default(sql_type),
            _decode_duckdb,
            json_array_text=True,
        )
        if isinstance(sql_type, dc_types.DateTime):
            return codec._replace(
                kept=frozenset(),
                encode=dc_codec.encode_utc_datetime,
                encode_column=dc_codec.encode_utc_timestamp_column,
            )
        if codec.kept and (kept := next(iter(codec.kept))) in (
            str,
            bytes,
            bool,
            int,
            float,
        ):
            return codec._replace(
                encode_column=partial(dc_codec.encode_scalar_arrow_column, kept)
            )
        return codec

    def export_dataset_table(
        self,
        bucket: str,
        dataset: DatasetRecord,
        version: str,
        *,
        file_format: str | None = None,
        base_file_name: str,
        client_config: Any = None,
    ) -> None:
        raise NotImplementedError("Exporting dataset table not implemented for DuckDB")

    def dataset_parquet_path(self, table_name: str) -> str | None:
        return self.db.parquet_path_for_table(table_name)

    def stage_dataset_from_parquet(self, src_pq: str) -> str:
        """Stage an immutable managed Parquet file via hardlink (copy fallback)."""
        datasets_dir = self.db.datasets_dir
        assert datasets_dir is not None
        os.makedirs(datasets_dir, exist_ok=True)
        tmp_pq = _tmp_parquet_path(datasets_dir)
        lock_path = _tmp_lock_path(tmp_pq)
        lock = _acquire_nonblocking_file_lock(lock_path)
        try:
            try:
                os.link(src_pq, tmp_pq)
            except OSError:
                shutil.copyfile(src_pq, tmp_pq)
        except BaseException:
            with suppress(OSError):
                os.unlink(tmp_pq)
            _release_and_unlink_lock(lock, lock_path)
            raise
        with self.db._root.lock:
            self.db._root._staged_locks[tmp_pq] = (lock, lock_path)
        return tmp_pq

    def stage_dataset_from_query(
        self,
        query: "Select",
        columns: Sequence[sa.Column],
        *,
        preserve_sys_ids: bool = False,
        _copy_runner: Callable[[Callable[[], Any], str], Any] | None = None,
    ) -> Any:
        datasets_dir = self.db.datasets_dir
        if datasets_dir is None:
            return super().stage_dataset_from_query(
                query, columns, preserve_sys_ids=preserve_sys_ids
            )
        projections_sql = self._build_parquet_projections(
            columns,
            {c.name for c in query.selected_columns},
            preserve_sys_ids=preserve_sys_ids,
        )
        os.makedirs(datasets_dir, exist_ok=True)
        self.db._root.ensure_spill_dir()
        tmp_pq = _tmp_parquet_path(datasets_dir)
        lock_path = _tmp_lock_path(tmp_pq)
        lock = _acquire_nonblocking_file_lock(lock_path)

        def _do_copy() -> None:
            self.db.copy_query_to_file(
                query, projections_sql, tmp_pq, "PARQUET", "COMPRESSION ZSTD"
            )

        try:
            if _copy_runner is not None:
                _copy_runner(_do_copy, tmp_pq)
            else:
                _do_copy()
        except BaseException:
            with suppress(OSError):
                os.unlink(tmp_pq)
            _release_and_unlink_lock(lock, lock_path)
            raise
        with self.db._root.lock:
            self.db._root._staged_locks[tmp_pq] = (lock, lock_path)
        return tmp_pq

    def _release_staged_lock(self, staged: str) -> None:
        with self.db._root.lock:
            entry = self.db._root._staged_locks.pop(staged, None)
        if entry is not None:
            _release_and_unlink_lock(*entry)

    def publish_staged_dataset(
        self,
        staged: Any,
        dataset: DatasetRecord,
        version: str,
    ) -> None:
        if isinstance(staged, str):
            dst_pq = self.db.parquet_path_for_table(
                self.dataset_table_name(dataset, version)
            )
            assert dst_pq is not None
            os.makedirs(os.path.dirname(dst_pq), exist_ok=True)
            _publish_no_clobber(staged, dst_pq)
            self._release_staged_lock(staged)
            return
        super().publish_staged_dataset(staged, dataset, version)

    def cleanup_staged_dataset(self, staged: Any) -> None:
        if isinstance(staged, str):
            try:
                with suppress(OSError):
                    os.unlink(staged)
            finally:
                self._release_staged_lock(staged)
            return
        super().cleanup_staged_dataset(staged)

    def insert_into(
        self,
        table: Table,
        query: "Select",
        progress_cb: Callable[[int], None] | None = None,
        preserve_sys_ids: bool = False,
    ) -> None:
        inserted = self.db.insert_select(
            table.name,
            query,
            preserve_sys_ids=preserve_sys_ids,
            need_count=progress_cb is not None,
        )
        if progress_cb and inserted is not None:
            progress_cb(inserted)

    def join(
        self,
        left: "_FromClauseArgument",
        right: "_FromClauseArgument",
        onclause: "_OnClauseArgument",
        inner: bool = True,
        full: bool = False,
        columns: Any = None,
    ) -> "Select":
        return sa.select(*columns).select_from(
            sa.join(left, right, onclause, isouter=full or not inner, full=full)
        )

    def _system_row_number_expr(self):
        return func.row_number().over()

    def _system_random_expr(self):
        return DeriveSysRand(self._system_row_number_expr())

    def unnest_query(
        self,
        query: "Select",
        source_col: str,
        output_columns: Sequence[UnnestColumnSpec],
        *,
        drop_source: bool = True,
        index_col: tuple[str, Any] | None = None,
        keep_empty: bool = False,
    ) -> "Select":
        src = query.subquery("__dc_unnest_src")
        src_col = src.c[source_col]
        is_json_col = isinstance(src_col.type, dc_types.JSON)
        is_json_elem = is_json_col or isinstance(
            getattr(src_col.type, "item_type", None), dc_types.JSON
        )
        list_expr: Any = (
            sa.cast(
                func.from_json(sa.cast(src_col, sa.VARCHAR), sa.literal('["JSON"]')),
                dc_types.Array(dc_types.String()),
            )
            if is_json_col
            else src_col
        )
        lat = (
            sa.select(
                func.unnest(list_expr).label("__dc_elem"),
                (func.generate_subscripts(list_expr, 1) - 1).label("__dc_idx"),
            )
            .correlate(src)
            .lateral("__dc_unnest")
        )
        joined = src.join(lat, sa.true(), isouter=keep_empty)
        drop = (
            {c.name for c in output_columns}
            | ({source_col} if drop_source else set())
            | ({index_col[0]} if index_col is not None else set())
        )
        select_cols: list[Any] = [
            c for c in src.c if c.name not in drop and not c.name.startswith("sys__")
        ]
        for spec in output_columns:
            st = dc_types.String() if spec.sql_type is str else spec.sql_type
            st = st() if isinstance(st, type) else st
            expr = _duckdb_unnest_expr(
                lat.c["__dc_elem"], spec, st, is_json_elem=is_json_elem
            )
            select_cols.append(sa.type_coerce(expr, st).label(spec.name))
        if index_col is not None:
            select_cols.append(
                sa.type_coerce(lat.c["__dc_idx"], index_col[1]).label(index_col[0])
            )
        inner = sa.select(*select_cols).select_from(joined).subquery()
        return sa.select(*inner.c).select_from(inner)

    def create_pre_udf_table(self, query: "Select", name: str) -> Table:
        columns = [sa.Column(c.name, c.type) for c in query.selected_columns]
        with tqdm(desc="Preparing", unit=" rows", leave=False) as pbar:
            return self.create_table_from_query(
                name,
                query,
                create_fn=lambda n: self.create_udf_table(columns, name=n),
                progress_cb=pbar.update,
            )
