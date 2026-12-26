"""One-time read-only migrator from legacy SQLiteWarehouse tables to DuckDB Parquet."""

import hashlib
import logging
import os
import sqlite3
from collections.abc import Callable
from contextlib import closing
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from datachain import json
from datachain.checkpoint import CheckpointStatus
from datachain.data_storage import codec as dc_codec
from datachain.data_storage.warehouse import AbstractWarehouse
from datachain.dataset import DatasetStatus
from datachain.error import DataChainError
from datachain.sql import types as dc_types
from datachain.utils import interprocess_file_lock

if TYPE_CHECKING:
    from datachain.data_storage.metastore import AbstractMetastore
    from datachain.data_storage.warehouse.duckdb import DuckDBWarehouse

logger = logging.getLogger("datachain")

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
        return lambda v: bool(dc_codec.decode_bool(v))
    if isinstance(t, dc_types.Float):
        return lambda v: (
            float("nan") if isinstance(v, str) and v.lower() == "nan" else float(v)
        )
    return int if isinstance(t, dc_types.Int) else str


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
    v_schema: dict[str, dc_types.SQLType],
    num_objects: int | None,
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from datachain.data_storage.warehouse.duckdb import (
        _sql_type_to_arrow,
        parquet_publish_target,
    )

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
        (n, _make_decoder(st), _sql_type_to_arrow(st) or pa.string())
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
    cnt = 0
    with parquet_publish_target(dst_pq, ignore_existing=True) as tmp_pq:
        with pq.ParquetWriter(tmp_pq, pa_schema, compression="zstd") as writer:
            try:
                cur = conn.execute(f'SELECT {sel} FROM "{esc}"')  # noqa: S608
                while raw := cur.fetchmany(10_000):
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


def migrate_legacy_sqlite_datasets(
    metastore: "AbstractMetastore", warehouse: Any, sqlite_db_path: str
) -> int:
    """One-time migration of completed legacy SQLite datasets to version-ID Parquet."""
    ds_dir = warehouse.db.datasets_dir
    if not ds_dir or not sqlite_db_path or not os.path.isfile(sqlite_db_path):
        return 0
    try:
        conn = sqlite3.connect(
            f"{Path(sqlite_db_path).resolve().as_uri()}?mode=ro", uri=True
        )
    except sqlite3.Error as exc:
        raise DataChainError(f"Failed to open '{sqlite_db_path}': {exc}") from exc

    with closing(conn):
        try:
            names = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' AND ("
                    "name LIKE 'ds\\_%' ESCAPE '\\' OR name LIKE 'src\\_%' ESCAPE '\\'"
                    " OR name LIKE 'udf\\_%' ESCAPE '\\')"
                ).fetchall()
            }
        except sqlite3.Error as exc:
            raise DataChainError(
                f"Failed to inspect '{sqlite_db_path}': {exc}"
            ) from exc
        udf_tbls = {
            n for n in names if n.startswith(AbstractWarehouse.UDF_TABLE_NAME_PREFIX)
        }
        ds_tbls = names - udf_tbls
        if not ds_tbls and not udf_tbls:
            return 0
        os.makedirs(ds_dir, exist_ok=True)
        marker = legacy_migration_marker_path(ds_dir, sqlite_db_path, metastore)
        migrated = 0
        had_errors = False
        with interprocess_file_lock(
            os.path.join(ds_dir, ".legacy_sqlite_migration.lock")
        ):
            if os.path.isfile(marker):
                return 0
            logger.info(
                "Migrating legacy SQLite datasets from %s to %s",
                sqlite_db_path,
                ds_dir,
            )
            if udf_tbls and (
                exp := [
                    cp.id
                    for cp in metastore.list_checkpoints(status=CheckpointStatus.ACTIVE)
                    if cp.table_name in udf_tbls
                    and not warehouse.has_table(cp.table_name)
                ]
            ):
                metastore.update_checkpoints(exp, status=CheckpointStatus.EXPIRED)
                logger.info(
                    "Expired %d legacy SQLite UDF checkpoint(s) during migration",
                    len(exp),
                )
            for item in metastore.list_datasets() if ds_tbls else ():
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
                ds = metastore.get_dataset(
                    item.name,
                    namespace_name=ns,
                    project_name=proj,
                    versions=[v for v, _ in matching],
                    include_incomplete=False,
                )
                for ver, legacy in matching:
                    if not ds.has_version(ver):
                        continue
                    dv = ds.get_version(ver)
                    target = warehouse.dataset_table_name(ds, ver)
                    dst_pq = warehouse.db.parquet_path_for_table(target)
                    if (
                        dv.is_external
                        or dv.status != DatasetStatus.COMPLETE
                        or (dst_pq and os.path.isfile(dst_pq))
                    ):
                        continue
                    schema = {
                        k: (t() if isinstance(t, type) else t)
                        for k, t in (dv.schema or {}).items()
                    }
                    try:
                        _migrate_one_table(
                            conn, warehouse, legacy, target, schema, dv.num_objects
                        )
                    except DataChainError as exc:
                        had_errors = True
                        logger.warning(
                            "Failed to migrate legacy SQLite dataset %s@%s (%s): %s",
                            item.name,
                            ver,
                            legacy,
                            exc,
                        )
                    else:
                        migrated += 1
            if not had_errors:
                tmp_marker = f"{marker}.{os.getpid()}.tmp"
                Path(tmp_marker).write_text("1\n", encoding="utf-8")
                os.replace(tmp_marker, marker)
            logger.info(
                "Migrated %d legacy SQLite dataset version(s) to Parquet", migrated
            )
    return migrated
