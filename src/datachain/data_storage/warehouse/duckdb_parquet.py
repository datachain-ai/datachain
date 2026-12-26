"""DuckDB implementation of ``AbstractWarehouse.insert_parquet``."""

import logging
import os
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, Any

import sqlalchemy as sa
from packaging.version import Version
from sqlalchemy import Table, func

from datachain.error import DataChainError
from datachain.lib.parquet_urls import redact_url_secrets
from datachain.lib.settings import SettingsError
from datachain.sql import types as dc_types
from datachain.sql.duckdb.base import DeriveSysRand, sql_str_literal

if TYPE_CHECKING:
    from datachain.data_storage.warehouse.duckdb import DuckDBWarehouse
    from datachain.lib.arrow_native import ParquetPlan
    from datachain.query.parquet import ParquetBatch

logger = logging.getLogger("datachain")

HTTPFS_ENV_VAR = "DATACHAIN_DUCKDB_HTTPFS"
_HTTPFS_MODES = frozenset({"auto", "off", "install"})
_HTTP_SECRET_NAME = "__dc_http_hdr"  # noqa: S105


_MIN_HTTPFS_DUCKDB_VERSION = Version("1.5.6")


def ensure_httpfs(warehouse: "DuckDBWarehouse") -> bool:  # noqa: PLR0911
    """Ensure DuckDB's ``httpfs`` extension is loaded without implicit downloads."""
    import duckdb

    raw = os.environ.get(HTTPFS_ENV_VAR)
    mode = raw.strip().lower() if raw else "auto"
    if mode not in _HTTPFS_MODES:
        raise SettingsError(
            f"{HTTPFS_ENV_VAR} must be one of {sorted(_HTTPFS_MODES)}, got {raw!r}"
        )
    if (
        mode == "off"
        or Version(duckdb.__version__.lstrip("v")) < _MIN_HTTPFS_DUCKDB_VERSION
    ):
        return False
    db = warehouse.db
    with db._root.lock:
        db._ensure_open()
        conn = db._root.conn
        try:
            row = conn.execute(
                "SELECT installed, loaded FROM duckdb_extensions() "
                "WHERE extension_name = 'httpfs'"
            ).fetchone()
            if not row:
                return False
            installed, loaded = bool(row[0]), bool(row[1])
            if loaded:
                return True
            if installed:
                conn.execute("LOAD httpfs")
                return True
            if mode == "install":
                conn.execute("INSTALL httpfs; LOAD httpfs")
                return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to prepare DuckDB httpfs: %s", exc)
            return False
        return False


def _sql_error_if_null(
    expr: Any, sql_t: dc_types.SQLType, msg: str, *, else_expr: Any = None
) -> Any:
    err = sa.cast(sa.literal_column(f"error({sql_str_literal(msg)})"), sql_t)
    return sa.case(
        (expr.is_(None), err), else_=expr if else_expr is None else else_expr
    )


def _parquet_col_expr(src_col: Any, col: Any) -> Any:
    sql_t = col.sql_type
    if isinstance(sql_t, dc_types.DateTime):
        expr: Any = sa.cast(src_col, sa.DateTime(timezone=True))
    elif col.needs_cast:
        expr = sa.cast(src_col, sql_t)
    else:
        expr = sa.type_coerce(src_col, sql_t)
    if col.not_null:
        return _sql_error_if_null(
            expr, sql_t, f"NULL value in non-nullable column {col.name!r}"
        )
    return expr


@contextmanager
def _http_headers(warehouse: "DuckDBWarehouse", batch: "ParquetBatch"):
    if not batch.is_remote:
        yield
        return
    with warehouse.db._root.lock:
        if not (batch.headers and batch.origin):
            yield
            return
        hdr_pairs = ", ".join(
            f"{sql_str_literal(k)}: {sql_str_literal(v)}" for k, v in batch.headers
        )
        ddl = (
            f"CREATE OR REPLACE TEMPORARY SECRET {_HTTP_SECRET_NAME} ("
            f"TYPE HTTP, SCOPE {sql_str_literal(f'{batch.origin}/')}, "
            f"EXTRA_HTTP_HEADERS MAP {{{hdr_pairs}}})"
        )
        warehouse.db.execute_str(ddl)
        try:
            yield
        finally:
            with suppress(Exception):
                warehouse.db.execute_str(
                    f"DROP TEMPORARY SECRET IF EXISTS {_HTTP_SECRET_NAME}"
                )


def _execute_with_http_headers(
    warehouse: "DuckDBWarehouse",
    ins: Any,
    batch: "ParquetBatch",
) -> int:
    try:
        with _http_headers(warehouse, batch):
            row = next(warehouse.db.execute(ins), None)
            return int(row[0]) if row and row[0] is not None else 0
    except Exception as exc:
        if exc.__class__.__name__ == "InterruptException" or (
            isinstance(exc, RuntimeError) and "Query interrupted" in str(exc)
        ):
            raise KeyboardInterrupt from exc
        if batch.is_remote:
            redacted = redact_url_secrets(str(exc))
            if redacted != str(exc):
                raise DataChainError(
                    f"Remote Parquet scan failed: {redacted}"
                ) from None
        raise


def _build_hive_join(
    src_q: Any,
    uri_array: Any,
    fn_col: str,
    plan: "ParquetPlan",
    batch: "ParquetBatch",
    *,
    need_fn: bool,
) -> tuple[Any, list[Any]]:
    if need_fn:
        meta_cols_sel: list[Any] = [func.unnest(uri_array).label("__dc_meta_uri")]
        for idx, h in enumerate(plan.hive):
            vals = [f.hive_values[h.name] for f in batch.files]
            bp = sa.bindparam(f"dc_h_{idx}", vals, type_=sa.types.NullType())
            meta_cols_sel.append(
                func.unnest(sa.cast(bp, dc_types.Array(h.sql_type))).label(h.name)
            )
        meta_sub = sa.select(*meta_cols_sel).subquery("__dc_pq_meta")
        from_clause = src_q.outerjoin(
            meta_sub, src_q.c[fn_col] == meta_sub.c["__dc_meta_uri"]
        )
        hive_exprs = [
            _sql_error_if_null(
                meta_sub.c["__dc_meta_uri"],
                h.sql_type,
                "Unmatched filename in native Parquet scan",
                else_expr=meta_sub.c[h.name],
            ).label(h.name)
            for h in plan.hive
        ]
        return from_clause, hive_exprs
    if plan.hive:
        hvals = batch.files[0].hive_values
        return src_q, [
            sa.cast(sa.literal(hvals[h.name]), h.sql_type).label(h.name)
            for h in plan.hive
        ]
    return src_q, []


def insert_parquet(
    warehouse: "DuckDBWarehouse",
    table: Table,
    plan: "ParquetPlan",
    batch: "ParquetBatch",
    *,
    first_id: int = 1,
) -> int:
    """Insert one bounded ``ParquetBatch`` into ``table`` via DuckDB
    ``INSERT INTO ... SELECT ... FROM read_parquet(...)``."""
    if not batch.files:
        return 0

    uris = [f.uri for f in batch.files]
    need_fn = len(batch.files) > 1 and bool(plan.hive)
    fn_col = "__dc_fn"
    if need_fn:
        used_phys = {n.lower() for n in plan.physical_names}
        while fn_col.lower() in used_phys:
            fn_col += "_"

    read_cols: list[sa.ColumnClause[Any]] = [
        sa.column(c.physical_name, c.sql_type) for c in plan.columns
    ]
    if plan.stored_rand:
        read_cols.append(sa.column("sys.rand", dc_types.Int64()))
    if need_fn:
        read_cols.append(sa.column(fn_col, dc_types.String()))
    if plan.source_index_col:
        read_cols.append(sa.column("file_row_number", dc_types.Int64()))

    uri_array = sa.cast(
        sa.bindparam("dc_pq_uris", uris, type_=sa.types.NullType()),
        dc_types.Array(dc_types.String()),
    )
    rp_args: list[Any] = [uri_array, sa.literal_column("hive_partitioning=false")]
    if need_fn:
        rp_args.append(sa.literal_column(f"filename={sql_str_literal(fn_col)}"))
    if plan.source_index_col:
        rp_args.append(sa.literal_column("file_row_number=true"))
    rp_call = func.read_parquet(*rp_args)
    src_q = (
        rp_call.table_valued(*read_cols, name="__dc_pq_src")
        if read_cols
        else rp_call.alias("__dc_pq_src")
    )

    from_clause, hive_exprs = _build_hive_join(
        src_q, uri_array, fn_col, plan, batch, need_fn=need_fn
    )

    sys_id_expr = (
        sa.cast(func.row_number().over(), dc_types.Int64()) + (first_id - 1)
    ).label("sys__id")
    data_exprs = [
        _parquet_col_expr(src_q.c[c.physical_name], c).label(c.name)
        for c in plan.columns
    ]
    inner_cols: list[Any] = [sys_id_expr, *data_exprs, *hive_exprs]
    if plan.source_index_col:
        inner_cols.append(
            sa.cast(src_q.c["file_row_number"], dc_types.Int64()).label(
                plan.source_index_col
            )
        )
    if plan.stored_rand:
        inner_cols.append(src_q.c["sys.rand"].label("__dc_stored_rand"))

    inner = sa.select(*inner_cols).select_from(from_clause).subquery("__dc_pq_id")
    rand_expr: Any = (
        _sql_error_if_null(
            inner.c["__dc_stored_rand"],
            dc_types.Int64(),
            "NULL sys.rand in DataChain Parquet file",
        )
        if plan.stored_rand
        else DeriveSysRand(inner.c["sys__id"])
    )

    out_names = [
        *(c.name for c in plan.columns),
        *(h.name for h in plan.hive),
        *((plan.source_index_col,) if plan.source_index_col else ()),
    ]
    select_q = sa.select(
        inner.c["sys__id"],
        rand_expr.label("sys__rand"),
        *(inner.c[n] for n in out_names),
    ).select_from(inner)

    ins = table.insert().from_select(["sys__id", "sys__rand", *out_names], select_q)
    return _execute_with_http_headers(warehouse, ins, batch)
