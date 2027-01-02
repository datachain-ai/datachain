"""One-time read-only migrator from legacy SQLiteWarehouse tables to DuckDB Parquet."""

import hashlib
import logging
import os
import sqlite3
import sys
from collections.abc import Callable
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from datachain import json
from datachain.checkpoint import CheckpointStatus
from datachain.data_storage import codec as dc_codec
from datachain.data_storage.warehouse import AbstractWarehouse
from datachain.dataset import DatasetStatus
from datachain.error import DataChainError, DatasetNotFoundError
from datachain.sql import types as dc_types
from datachain.utils import interprocess_file_lock

if TYPE_CHECKING:
    from datachain.data_storage.metastore import AbstractMetastore
    from datachain.data_storage.warehouse.duckdb import DuckDBWarehouse

logger = logging.getLogger("datachain")

_WARNED_LEGACY_DBS: set[tuple[str, str]] = set()
_LOCK_NAME = ".legacy_sqlite_migration.lock"
_LEGACY_TABLE_PREFIXES = ("ds_", "udf_", "src_", "tmp_")


class _VersionRemovedDuringMigrationError(Exception):
    """Internal signal that a dataset version ceased to exist before publish."""


def _fsync_file(path: str) -> None:
    mode = "r+b" if sys.platform == "win32" else "rb"
    with open(path, mode) as fh:
        os.fsync(fh.fileno())


def _fsync_dir(path: str) -> None:
    if sys.platform == "win32":
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        with suppress(OSError):
            os.fsync(fd)
    finally:
        os.close(fd)


def _verify_parquet_footer(path: str) -> None:
    import pyarrow.parquet as pq

    try:
        pq.ParquetFile(path)
    except Exception as exc:
        raise DataChainError(
            f"Migrated Parquet file '{path}' failed footer verification: {exc}"
        ) from exc


@contextmanager
def _migration_lock(
    ds_dir: str, *, wait_message: str | None = None, timeout: float = -1
):
    os.makedirs(ds_dir, exist_ok=True)
    with interprocess_file_lock(
        os.path.join(ds_dir, _LOCK_NAME),
        wait_message=wait_message,
        timeout=timeout,
    ):
        yield


@dataclass(frozen=True)
class LegacyMigrationResult:
    """Outcome summary of a legacy SQLite -> Parquet migration run."""

    migrated: int = 0
    failed: int = 0
    expired_checkpoints: int = 0
    pruned_tables: int = 0
    reclaimed_bytes: int = 0
    found_legacy_tables: bool = False


_SCALARS: dict[str, type[dc_types.SQLType]] = {
    "JSON": dc_types.JSON,
    "BOOLEAN": dc_types.Boolean,
    "BOOL": dc_types.Boolean,
    "DATETIME": dc_types.DateTime,
    "TIMESTAMP": dc_types.DateTime,
    "BLOB": dc_types.Binary,
    "BINARY": dc_types.Binary,
    "VARBINARY": dc_types.Binary,
}


def _infer_scalar(sqlite_type: str, col: str, tbl: str) -> dc_types.SQLType:
    s = (sqlite_type or "").strip().upper()
    if s == "ARRAY":
        raise DataChainError(
            f"Cannot migrate ARRAY column '{col}' in '{tbl}' without metastore schema"
        )
    if cls := _SCALARS.get(s):
        return cls()
    if "INT" in s:
        return dc_types.Int64()
    if any(k in s for k in ("REAL", "FLOA", "DOU" + "B")):
        return dc_types.Float64()
    return dc_types.String()


def _decode_dt(v: Any) -> datetime:
    if isinstance(v, bytes):
        v = v.decode("utf-8")
    if isinstance(v, str):
        v = datetime.fromisoformat(v)
    if isinstance(v, datetime):
        return dc_codec.normalize_utc_datetime(v)
    raise DataChainError(f"Unsupported legacy SQLite datetime {type(v).__name__}")


def _decode_array(item_t: dc_types.SQLType, v: Any) -> list[Any] | None:
    if isinstance(v, bytes):
        v = v.decode("utf-8")
    if isinstance(v, str):
        if not (s := v.strip()) or s.lower() == "null":
            return None
        try:
            items = json.loads(s)
        except Exception as exc:
            raise DataChainError(f"Corrupt legacy SQLite JSON array: {exc}") from exc
        if items is None:
            return None
    elif isinstance(v, list):
        items = v
    else:
        raise DataChainError(f"Expected JSON array, got {type(v).__name__}")
    if not isinstance(items, list):
        raise DataChainError(f"Expected JSON array, got {type(items).__name__}")
    if isinstance(item_t, dc_types.JSON):
        return [
            None
            if e is None
            else e
            if isinstance(e, str)
            else dc_codec.encode_json(e, dc_codec.array_json_key)
            for e in items
        ]
    dec = _make_decoder(item_t)
    return [None if e is None else dec(e) for e in items]


def _decode_bool_strict(v: Any) -> bool:
    res = dc_codec.decode_bool(v)
    if isinstance(res, bool):
        return res
    raise DataChainError(f"Invalid boolean value in legacy SQLite table: {v!r}")


def _decode_str(v: Any) -> str:
    return v.decode("utf-8") if isinstance(v, bytes) else str(v)


def _to_large_arrow(pa: Any, pt: Any) -> Any:
    if pa.types.is_string(pt):
        return pa.large_string()
    if pa.types.is_binary(pt):
        return pa.large_binary()
    if pa.types.is_list(pt):
        return pa.list_(_to_large_arrow(pa, pt.value_type))
    return pt


def _make_decoder(t: dc_types.SQLType) -> Callable[[Any], Any]:  # noqa: PLR0911
    if isinstance(t, dc_types.DateTime):
        return _decode_dt
    if isinstance(t, dc_types.Array):
        it = t.item_type() if isinstance(t.item_type, type) else t.item_type
        return partial(_decode_array, it)
    if isinstance(t, dc_types.JSON):
        return lambda v: (
            v.decode("utf-8")
            if isinstance(v, bytes)
            else v
            if isinstance(v, str)
            else dc_codec.to_json_text(v)
        )
    if isinstance(t, dc_types.Binary):
        return lambda v: v.encode("utf-8") if isinstance(v, str) else bytes(v)
    if isinstance(t, dc_types.Boolean):
        return _decode_bool_strict
    if isinstance(t, dc_types.Float):
        return lambda v: (
            float("nan") if isinstance(v, str) and v.lower() == "nan" else float(v)
        )
    return int if isinstance(t, dc_types.Int) else _decode_str


def _decode_batch(raw, plan, pa_schema, seen_ids: set[int] | None, tbl: str) -> Any:
    import pyarrow as pa

    arrays = []
    for i, (cn, dec, pt) in enumerate(plan):
        try:
            vals = [None if (v := r[i]) is None else dec(v) for r in raw]
            if cn == "sys__id":
                if any(v is None for v in vals):
                    raise DataChainError(f"Invalid sys__id/sys__rand in '{tbl}'")
                if seen_ids is not None:
                    prev = len(seen_ids)
                    seen_ids.update(int(v) for v in vals if v is not None)
                    if len(seen_ids) != prev + len(vals):
                        raise DataChainError(f"Invalid sys__id/sys__rand in '{tbl}'")
            elif cn == "sys__rand" and any(v is None for v in vals):
                raise DataChainError(f"Invalid sys__id/sys__rand in '{tbl}'")
            arrays.append(pa.array(vals, type=pt, from_pandas=False))
        except DataChainError:
            raise
        except (ValueError, TypeError, OverflowError, pa.ArrowException) as exc:
            raise DataChainError(f"Decode '{cn}' in '{tbl}' failed: {exc}") from exc
    return pa.RecordBatch.from_arrays(arrays, schema=pa_schema)


def _migrate_one_table(
    conn: sqlite3.Connection,
    wh: "DuckDBWarehouse",
    legacy: str,
    target: str,
    raw_schema: dict[str, Any] | None,
    num_objects: int | None,
    *,
    pre_publish_check: Callable[[], bool] | None = None,
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from datachain.data_storage.warehouse.duckdb import (
        _sql_type_to_arrow,
        parquet_publish_target,
    )

    v_schema: dict[str, dc_types.SQLType] = {
        k: (t() if isinstance(t, type) else t) for k, t in (raw_schema or {}).items()
    }

    esc = legacy.replace('"', '""')
    dst_pq = wh.db.parquet_path_for_table(target)
    assert dst_pq is not None
    try:
        pragma = conn.execute(f'PRAGMA table_info("{esc}")').fetchall()
        expected = int(conn.execute(f'SELECT COUNT(*) FROM "{esc}"').fetchone()[0])  # noqa: S608
    except sqlite3.Error as exc:
        raise DataChainError(f"Failed to read '{legacy}': {exc}") from exc
    if not pragma:
        raise DataChainError(f"Legacy SQLite table '{legacy}' has no columns")
    if missing := sorted({"sys__id", "sys__rand", *v_schema} - {r[1] for r in pragma}):
        raise DataChainError(f"Table '{legacy}' missing: {', '.join(missing)}")

    plan = [
        (
            n,
            _make_decoder(st),
            _to_large_arrow(pa, _sql_type_to_arrow(st) or pa.string()),
        )
        for _, n, ts, _, _, _ in pragma
        for st in (
            v_schema.get(n)
            or (
                dc_types.Int64()
                if n in ("sys__id", "sys__rand")
                else _infer_scalar(ts, n, legacy)
            ),
        )
    ]
    pa_schema = pa.schema([(n, pt) for n, _, pt in plan])
    sel = ", ".join(f'"{n.replace(chr(34), chr(34) * 2)}"' for n, _, _ in plan)
    pk_cols = [r[1] for r in pragma if r[5]]
    seen_ids: set[int] | None = None if pk_cols == ["sys__id"] else set()
    batch_rows = max(100, min(10_000, 200_000 // max(1, len(plan))))
    cnt = 0
    with parquet_publish_target(dst_pq, ignore_existing=True) as tmp_pq:
        with pq.ParquetWriter(tmp_pq, pa_schema, compression="zstd") as writer:
            try:
                cur = conn.execute(f'SELECT {sel} FROM "{esc}"')  # noqa: S608
                while raw := cur.fetchmany(batch_rows):
                    writer.write_batch(
                        _decode_batch(raw, plan, pa_schema, seen_ids, legacy)
                    )
                    cnt += len(raw)
            except sqlite3.Error as exc:
                raise DataChainError(f"Failed to read '{legacy}': {exc}") from exc
        if cnt != expected or (num_objects is not None and cnt != num_objects):
            raise DataChainError(
                f"Row count mismatch '{legacy}': "
                f"read {cnt}, expected {expected} (num_objects={num_objects})"
            )
        _fsync_file(tmp_pq)
        if pre_publish_check is not None and not pre_publish_check():
            raise _VersionRemovedDuringMigrationError
    _fsync_dir(os.path.dirname(dst_pq))


def legacy_migration_marker_path(
    datasets_dir: str,
    sqlite_db_path: str,
    metastore: "AbstractMetastore | None" = None,
) -> str:
    """Return the per-source-DB migration marker path under ``datasets_dir``."""
    real_src = os.path.realpath(sqlite_db_path)
    ms_file = getattr(getattr(metastore, "db", None), "db_file", None)
    if isinstance(ms_file, str) and ms_file != ":memory:":
        real_ms = os.path.realpath(ms_file)
        key = real_src if real_ms == real_src else f"{real_src}\0{real_ms}"
    elif ms_file == ":memory:":
        key = f"{real_src}\0:memory:"
    else:
        key = real_src
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]
    return os.path.join(datasets_dir, f".legacy_sqlite_migrated_{digest}")


def _write_marker(marker: str) -> None:
    tmp_marker = f"{marker}.{os.getpid()}.{uuid4().hex[:8]}.tmp"
    try:
        Path(tmp_marker).write_text("1\n", encoding="utf-8")
        os.replace(tmp_marker, marker)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp_marker)
        raise


def _db_and_wal_size(path: str) -> int:
    total = 0
    for p in (path, f"{path}-wal"):
        with suppress(OSError):
            total += os.path.getsize(p)
    return total


def _open_sqlite_ro(sqlite_db_path: str) -> sqlite3.Connection:
    uri = Path(sqlite_db_path).resolve().as_uri()
    try:
        return sqlite3.connect(f"{uri}?mode=ro", uri=True, timeout=30.0)
    except sqlite3.Error as exc:
        raise DataChainError(f"Failed to open '{sqlite_db_path}': {exc}") from exc


def _list_legacy_tables(
    conn: sqlite3.Connection, sqlite_db_path: str
) -> tuple[set[str], set[str]]:
    try:
        # SQLite LIKE is ASCII case-insensitive, so filter prefixes in Python
        # to avoid touching user tables like DS_Backup or UDF_custom.
        names = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND ("
                "name LIKE 'ds\\_%' ESCAPE '\\' OR name LIKE 'src\\_%' ESCAPE '\\'"
                " OR name LIKE 'udf\\_%' ESCAPE '\\')"
            ).fetchall()
            if r[0].startswith(("ds_", "src_", "udf_"))
        }
    except sqlite3.Error as exc:
        raise DataChainError(f"Failed to inspect '{sqlite_db_path}': {exc}") from exc
    udf_tbls = {
        n for n in names if n.startswith(AbstractWarehouse.UDF_TABLE_NAME_PREFIX)
    }
    return names - udf_tbls, udf_tbls


def _expire_legacy_checkpoints(
    metastore: "AbstractMetastore", warehouse: "DuckDBWarehouse", udf_tbls: set[str]
) -> int:
    if not udf_tbls:
        return 0
    exp = [
        cp.id
        for cp in metastore.list_checkpoints(status=CheckpointStatus.ACTIVE)
        if cp.table_name in udf_tbls and not warehouse.has_table(cp.table_name)
    ]
    if exp:
        metastore.update_checkpoints(exp, status=CheckpointStatus.EXPIRED)
        logger.debug(
            "Expired %d legacy SQLite UDF checkpoint(s) during migration", len(exp)
        )
    return len(exp)


def _iter_complete_legacy_versions(
    metastore: "AbstractMetastore",
    warehouse: "DuckDBWarehouse",
    item: Any,
    matching: list[tuple[str, str]],
):
    """Yield ``(ds, dv, legacy_table, target_table, is_migrated)`` for complete
    dataset versions in ``matching``."""
    ns, proj = item.project.namespace.name, item.project.name
    try:
        ds = metastore.get_dataset(
            item.name,
            namespace_name=ns,
            project_name=proj,
            versions=[ver for ver, _ in matching],
            include_incomplete=False,
        )
    except DatasetNotFoundError:
        return
    for ver, legacy in matching:
        if not ds.has_version(ver):
            continue
        dv = ds.get_version(ver)
        if dv.status != DatasetStatus.COMPLETE:
            continue
        target = warehouse.dataset_table_name(ds, ver)
        dst_pq = warehouse.db.parquet_path_for_table(target)
        is_migrated = dv.is_external or bool(dst_pq and os.path.isfile(dst_pq))
        yield ds, dv, legacy, target, is_migrated


def _iter_pending_legacy_versions(
    metastore: "AbstractMetastore", warehouse: "DuckDBWarehouse", ds_tbls: set[str]
):
    """Yield ``(ds, dv, legacy_table, target_table)`` for unmigrated
    complete non-external dataset versions present in ``ds_tbls``."""
    if not ds_tbls:
        return
    for item in list(metastore.list_datasets()):
        ns, proj = item.project.namespace.name, item.project.name
        matching = [
            (v.version, tbl)
            for v in item.versions
            if (
                tbl := AbstractWarehouse._construct_dataset_table_name(
                    ns, proj, item.name, v.version
                )
            )
            in ds_tbls
        ]
        if not matching:
            continue
        for ds, dv, legacy, target, is_migrated in _iter_complete_legacy_versions(
            metastore, warehouse, item, matching
        ):
            if not is_migrated:
                yield ds, dv, legacy, target


def check_legacy_sqlite_storage(
    metastore: "AbstractMetastore", warehouse: "DuckDBWarehouse", sqlite_db_path: str
) -> int:
    """Fast startup check: expire legacy SQLite checkpoints and warn if
    unmigrated datasets remain (without converting them eagerly)."""
    ds_dir = warehouse.db.datasets_dir
    if not ds_dir or not sqlite_db_path or not os.path.isfile(sqlite_db_path):
        return 0
    marker = legacy_migration_marker_path(ds_dir, sqlite_db_path, metastore)
    if os.path.isfile(marker):
        return 0

    with closing(_open_sqlite_ro(sqlite_db_path)) as conn:
        ds_tbls, udf_tbls = _list_legacy_tables(conn, sqlite_db_path)

    if not ds_tbls and not udf_tbls:
        return 0

    if udf_tbls:
        _expire_legacy_checkpoints(metastore, warehouse, udf_tbls)

    pending = sum(
        1 for _ in _iter_pending_legacy_versions(metastore, warehouse, ds_tbls)
    )
    if pending == 0:
        from filelock import Timeout

        with suppress(Timeout):
            with _migration_lock(ds_dir, timeout=0):
                if not os.path.isfile(marker):
                    _write_marker(marker)
        return 0

    warn_key = (os.path.realpath(sqlite_db_path), os.path.realpath(ds_dir))
    if warn_key not in _WARNED_LEGACY_DBS:
        _WARNED_LEGACY_DBS.add(warn_key)
        logger.warning(
            "Found %d unmigrated legacy SQLite dataset version(s) in %s. "
            "They will be migrated automatically on first read, or run "
            "'datachain migrate' to convert all at once.",
            pending,
            sqlite_db_path,
        )
    return pending


def _is_version_still_complete(
    metastore: "AbstractMetastore | None",
    conn: sqlite3.Connection,
    dataset: Any,
    version: str,
    expected_version_id: int,
    expected_version_uuid: str,
) -> bool:
    """Re-verify that ``dataset@version`` still exists and is COMPLETE so a
    stale ``DatasetRecord`` cannot resurrect a deleted legacy dataset."""
    if metastore is not None:
        ns, proj = dataset.project.namespace.name, dataset.project.name
        try:
            live_ds = metastore.get_dataset(
                dataset.name,
                namespace_name=ns,
                project_name=proj,
                versions=[version],
                include_incomplete=True,
            )
        except DatasetNotFoundError:
            return False
        if not live_ds.has_version(version):
            return False
        live_dv = live_ds.get_version(version)
        return (
            live_dv.id == expected_version_id
            and live_dv.uuid == expected_version_uuid
            and live_dv.status == DatasetStatus.COMPLETE
            and not live_dv.is_external
        )
    try:
        has_meta = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' "
            "AND name = 'datasets_versions'"
        ).fetchone()
        if has_meta is not None:
            row = conn.execute(
                "SELECT status, uuid FROM datasets_versions WHERE id = ?",
                (expected_version_id,),
            ).fetchone()
            return (
                row is not None
                and row[0] == DatasetStatus.COMPLETE
                and row[1] == expected_version_uuid
            )
    except sqlite3.Error:
        return False
    return True


def migrate_legacy_sqlite_dataset_version(  # noqa: PLR0911
    warehouse: "DuckDBWarehouse",
    sqlite_db_path: str,
    dataset: Any,
    version: str,
    *,
    metastore: "AbstractMetastore | None" = None,
) -> bool:
    """On-demand migration of a single legacy SQLite dataset version to Parquet."""
    ds_dir = warehouse.db.datasets_dir
    if (
        not ds_dir
        or not sqlite_db_path
        or not os.path.isfile(sqlite_db_path)
        or not dataset.has_version(version)
    ):
        return False
    dv = dataset.get_version(version)
    target = warehouse.dataset_table_name(dataset, version)
    dst_pq = warehouse.db.parquet_path_for_table(target)
    if (
        dv.is_external
        or dv.status != DatasetStatus.COMPLETE
        or not dst_pq
        or os.path.isfile(dst_pq)
    ):
        return False

    ns, proj = dataset.project.namespace.name, dataset.project.name
    legacy = AbstractWarehouse._construct_dataset_table_name(
        ns, proj, dataset.name, version
    )
    with _migration_lock(
        ds_dir,
        wait_message="Waiting for ongoing legacy SQLite migration...",
    ):
        if os.path.isfile(dst_pq):
            return True
        with closing(_open_sqlite_ro(sqlite_db_path)) as conn:
            if not _is_version_still_complete(
                metastore, conn, dataset, version, dv.id, dv.uuid
            ):
                return False
            try:
                found = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                    (legacy,),
                ).fetchone()
            except sqlite3.Error as exc:
                raise DataChainError(
                    f"Failed to inspect '{sqlite_db_path}': {exc}"
                ) from exc
            if found is None:
                return False
            logger.info(
                "Migrating legacy SQLite dataset '%s@%s' to Parquet...",
                dataset.name,
                version,
            )
            try:
                _migrate_one_table(
                    conn,
                    warehouse,
                    legacy,
                    target,
                    dv.schema,
                    dv.num_objects,
                    pre_publish_check=lambda: _is_version_still_complete(
                        metastore, conn, dataset, version, dv.id, dv.uuid
                    ),
                )
            except _VersionRemovedDuringMigrationError:
                return False
    return True


def _classify_prunable_ds_tables(
    metastore: "AbstractMetastore",
    warehouse: "DuckDBWarehouse",
    ds_tbls: set[str],
) -> tuple[int, set[str], list[str]]:
    """Return ``(pending_complete, protected_active, migrated_parquets)``."""
    pending = 0
    protected: set[str] = set()
    migrated_parquets: list[str] = []
    # Enforce case-sensitive prefix match even if caller passed raw table names.
    ds_tbls = {t for t in ds_tbls if t.startswith(_LEGACY_TABLE_PREFIXES)}
    if not ds_tbls:
        return pending, protected, migrated_parquets

    for item in metastore.list_datasets_by_prefix(
        "", include_incomplete=True, include_removed=True
    ):
        ns, proj = item.project.namespace.name, item.project.name
        complete_matches: list[tuple[str, str]] = []
        for v in item.all_versions:
            tbl = AbstractWarehouse._construct_dataset_table_name(
                ns, proj, item.name, v.version
            )
            staging = f"{tbl}__{(v.uuid or '')[:8]}" if v.uuid else ""
            if v.status in (
                DatasetStatus.CREATED,
                DatasetStatus.REMOVING,
            ):
                protected.add(tbl)
                if staging:
                    protected.add(staging)
                continue
            if tbl in ds_tbls and v.status == DatasetStatus.COMPLETE:
                complete_matches.append((v.version, tbl))
        if not complete_matches:
            continue
        for _, dv, _, target, is_migrated in _iter_complete_legacy_versions(
            metastore, warehouse, item, complete_matches
        ):
            if not is_migrated:
                pending += 1
            elif not dv.is_external:
                dst_pq = warehouse.db.parquet_path_for_table(target)
                if dst_pq:
                    migrated_parquets.append(dst_pq)
    return pending, protected, migrated_parquets


def _is_owned_legacy_table(conn: sqlite3.Connection, tbl: str) -> bool:
    """Verify ``tbl`` has DataChain's system column(s) so unrelated user tables
    such as ``ds_backup(id INTEGER)`` are never dropped during prune."""
    esc = tbl.replace('"', '""')
    cols = {r[1] for r in conn.execute(f'PRAGMA table_info("{esc}")').fetchall()}
    if tbl.startswith(("ds_", "src_")):
        return {"sys__id", "sys__rand"} <= cols
    return "sys__id" in cols


def _prune_legacy_sqlite_tables_locked(
    metastore: "AbstractMetastore", warehouse: "DuckDBWarehouse", sqlite_db_path: str
) -> tuple[int, int]:
    """Prune verified-migrated legacy tables and VACUUM while holding the
    migration lock. Caller MUST hold ``.legacy_sqlite_migration.lock``."""
    ms_file = getattr(getattr(metastore, "db", None), "db_file", None)
    if (
        not isinstance(ms_file, str)
        or ms_file == ":memory:"
        or os.path.realpath(ms_file) != os.path.realpath(sqlite_db_path)
    ):
        raise DataChainError(
            f"Refusing to prune '{sqlite_db_path}': metastore DB ({ms_file!r}) "
            "does not match the legacy SQLite DB."
        )
    ms_raw = getattr(getattr(metastore, "db", None), "db", None)
    if getattr(ms_raw, "in_transaction", False):
        raise DataChainError(
            f"Refusing to prune '{sqlite_db_path}' while a metastore "
            "transaction is active."
        )

    with closing(_open_sqlite_ro(sqlite_db_path)) as ro_conn:
        ds_tbls, udf_tbls = _list_legacy_tables(ro_conn, sqlite_db_path)
        try:
            tmp_tbls = {
                r[0]
                for r in ro_conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' "
                    "AND name LIKE 'tmp\\_%' ESCAPE '\\'"
                ).fetchall()
                if r[0].startswith("tmp_")
            }
            owned_legacy = {
                t
                for t in (ds_tbls | udf_tbls | tmp_tbls)
                if _is_owned_legacy_table(ro_conn, t)
            }
        except sqlite3.Error as exc:
            raise DataChainError(
                f"Failed to inspect '{sqlite_db_path}': {exc}"
            ) from exc

    _expire_legacy_checkpoints(metastore, warehouse, udf_tbls)
    pending, protected, migrated_parquets = _classify_prunable_ds_tables(
        metastore, warehouse, ds_tbls
    )
    if pending > 0:
        raise DataChainError(
            f"Refusing to prune '{sqlite_db_path}': {pending} legacy dataset "
            "version(s) have not been migrated to Parquet yet."
        )

    # Verify every migrated Parquet footer and flush migrated files + directory
    # to durable storage BEFORE dropping any legacy SQLite tables.
    for pq_path in migrated_parquets:
        _verify_parquet_footer(pq_path)
        _fsync_file(pq_path)
    if migrated_parquets and (ds_dir := warehouse.db.datasets_dir):
        _fsync_dir(ds_dir)

    # All complete metastore versions are verified migrated (pending == 0), so
    # any non-protected owned legacy ds_*/src_*/udf_*/tmp_* table (including
    # renamed, dropped, or orphaned tables) is safe to drop.
    to_drop = sorted(
        t for t in owned_legacy - protected if t.startswith(_LEGACY_TABLE_PREFIXES)
    )
    size_before = _db_and_wal_size(sqlite_db_path)
    try:
        with closing(
            sqlite3.connect(sqlite_db_path, timeout=30.0, isolation_level=None)
        ) as rw_conn:
            if to_drop:
                rw_conn.execute("BEGIN IMMEDIATE")
                try:
                    for tbl in to_drop:
                        esc = tbl.replace('"', '""')
                        rw_conn.execute(f'DROP TABLE IF EXISTS "{esc}"')
                    rw_conn.execute("COMMIT")
                except BaseException:
                    with suppress(sqlite3.Error):
                        rw_conn.execute("ROLLBACK")
                    raise
            freelist = int(rw_conn.execute("PRAGMA freelist_count").fetchone()[0])
            wal_path = f"{sqlite_db_path}-wal"
            wal_size = os.path.getsize(wal_path) if os.path.isfile(wal_path) else 0
            if to_drop or freelist > 0 or wal_size > 0:
                rw_conn.execute("VACUUM")
                busy, _, _ = rw_conn.execute(
                    "PRAGMA wal_checkpoint(TRUNCATE)"
                ).fetchone()
                if busy:
                    logger.warning(
                        "WAL checkpoint on '%s' deferred because another "
                        "connection is active; disk space will be reclaimed "
                        "once active connections close.",
                        sqlite_db_path,
                    )
    except sqlite3.Error as exc:
        raise DataChainError(
            f"Failed to prune legacy SQLite tables from '{sqlite_db_path}': {exc}"
        ) from exc
    size_after = _db_and_wal_size(sqlite_db_path)
    return len(to_drop), max(0, size_before - size_after)


def prune_legacy_sqlite_tables(
    metastore: "AbstractMetastore", warehouse: "DuckDBWarehouse", sqlite_db_path: str
) -> tuple[int, int]:
    """Drop migrated legacy ``ds_*``/``src_*``/``udf_*`` tables from ``sqlite_db_path``
    and run ``VACUUM``. Returns ``(dropped_count, reclaimed_bytes)``."""
    ds_dir = warehouse.db.datasets_dir
    if not ds_dir or not sqlite_db_path or not os.path.isfile(sqlite_db_path):
        return 0, 0
    with _migration_lock(ds_dir):
        return _prune_legacy_sqlite_tables_locked(metastore, warehouse, sqlite_db_path)


def migrate_legacy_sqlite_datasets(
    metastore: "AbstractMetastore",
    warehouse: "DuckDBWarehouse",
    sqlite_db_path: str,
    *,
    prune: bool = False,
    on_migrated: Callable[[str, str], None] | None = None,
) -> LegacyMigrationResult:
    """Migrate all remaining completed legacy SQLite datasets to version-ID Parquet."""
    ds_dir = warehouse.db.datasets_dir
    if not ds_dir or not sqlite_db_path or not os.path.isfile(sqlite_db_path):
        return LegacyMigrationResult()

    marker = legacy_migration_marker_path(ds_dir, sqlite_db_path, metastore)
    migrated = 0
    failed = 0
    expired = 0
    found_legacy = False
    pruned_tables = 0
    reclaimed_bytes = 0

    with _migration_lock(ds_dir):
        with closing(_open_sqlite_ro(sqlite_db_path)) as conn:
            ds_tbls, udf_tbls = _list_legacy_tables(conn, sqlite_db_path)
            found_legacy = bool(ds_tbls or udf_tbls)
            if found_legacy:
                logger.debug(
                    "Migrating legacy SQLite datasets from %s to %s",
                    sqlite_db_path,
                    ds_dir,
                )
                expired = _expire_legacy_checkpoints(metastore, warehouse, udf_tbls)
                for ds, dv, legacy, target in _iter_pending_legacy_versions(
                    metastore, warehouse, ds_tbls
                ):
                    try:
                        _migrate_one_table(
                            conn, warehouse, legacy, target, dv.schema, dv.num_objects
                        )
                    except DataChainError as exc:
                        failed += 1
                        logger.warning(
                            "Failed to migrate legacy SQLite dataset %s@%s (%s): %s",
                            ds.name,
                            dv.version,
                            legacy,
                            exc,
                        )
                    else:
                        migrated += 1
                        if on_migrated is not None:
                            on_migrated(ds.name, dv.version)
                if failed == 0:
                    _write_marker(marker)
                logger.debug(
                    "Migrated %d legacy SQLite dataset version(s) to Parquet", migrated
                )

        if prune:
            if failed > 0:
                raise DataChainError(
                    f"Cannot prune '{sqlite_db_path}': {failed} dataset version(s) "
                    "failed to migrate."
                )
            pruned_tables, reclaimed_bytes = _prune_legacy_sqlite_tables_locked(
                metastore, warehouse, sqlite_db_path
            )

    return LegacyMigrationResult(
        migrated=migrated,
        failed=failed,
        expired_checkpoints=expired,
        pruned_tables=pruned_tables,
        reclaimed_bytes=reclaimed_bytes,
        found_legacy_tables=found_legacy,
    )
