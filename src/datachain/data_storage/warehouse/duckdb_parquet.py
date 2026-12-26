"""DuckDB implementation of ``AbstractWarehouse.insert_parquet``."""

from typing import TYPE_CHECKING, Any

import sqlalchemy as sa
from sqlalchemy import Table, func

from datachain.sql import types as dc_types
from datachain.sql.duckdb.base import DeriveSysRand, sql_str_literal

if TYPE_CHECKING:
    from datachain.data_storage.warehouse.duckdb import DuckDBWarehouse
    from datachain.lib.arrow_native import ParquetPlan
    from datachain.query.parquet import ParquetBatch


def _parquet_col_expr(
    src_col: Any, sql_t: dc_types.SQLType, *, needs_cast: bool
) -> Any:
    if isinstance(sql_t, dc_types.DateTime):
        return sa.cast(src_col, sa.DateTime(timezone=True))
    if needs_cast:
        return sa.cast(src_col, sql_t)
    return sa.type_coerce(src_col, sql_t)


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

    read_cols: list[sa.ColumnClause[Any]] = [
        sa.column(c.physical_name, c.sql_type) for c in plan.columns
    ]
    if plan.stored_rand:
        read_cols.append(sa.column("sys.rand", dc_types.Int64()))
    if need_fn:
        read_cols.append(sa.column("__dc_fn", dc_types.String()))

    uri_param = sa.bindparam("dc_pq_uris", uris, type_=sa.types.NullType())
    rp_args: list[Any] = [
        sa.cast(uri_param, dc_types.Array(dc_types.String())),
        sa.literal_column("hive_partitioning=false"),
    ]
    if need_fn:
        rp_args.append(sa.literal_column("filename='__dc_fn'"))
    rp_call = func.read_parquet(*rp_args)
    src_q = (
        rp_call.table_valued(*read_cols, name="__dc_pq_src")
        if read_cols
        else rp_call.alias("__dc_pq_src")
    )

    hive_exprs: list[Any] = []
    if need_fn:
        uri_lookup = sa.bindparam("dc_pq_uris_h", uris, type_=sa.types.NullType())
        pos_expr = func.list_position(
            sa.cast(uri_lookup, dc_types.Array(dc_types.String())),
            src_q.c["__dc_fn"],
        )
        guard_msg = sql_str_literal("Unmatched filename in native Parquet scan")
        for idx, h in enumerate(plan.hive):
            vals = [f.hive_values[h.name] for f in batch.files]
            bp = sa.bindparam(f"dc_h_{idx}", vals, type_=sa.types.NullType())
            hive_exprs.append(
                sa.case(
                    (
                        pos_expr.is_(None),
                        sa.cast(sa.literal_column(f"error({guard_msg})"), h.sql_type),
                    ),
                    else_=func.list_extract(
                        sa.cast(bp, dc_types.Array(h.sql_type)), pos_expr
                    ),
                ).label(h.name)
            )
    elif plan.hive:
        hvals = batch.files[0].hive_values
        for h in plan.hive:
            hive_exprs.append(
                sa.cast(sa.literal(hvals[h.name]), h.sql_type).label(h.name)
            )

    sys_id_expr = (
        sa.cast(func.row_number().over(), dc_types.Int64()) + (first_id - 1)
    ).label("sys__id")
    data_exprs = [
        _parquet_col_expr(
            src_q.c[c.physical_name], c.sql_type, needs_cast=c.needs_cast
        ).label(c.name)
        for c in plan.columns
    ]
    inner_cols: list[Any] = [sys_id_expr, *data_exprs, *hive_exprs]
    if plan.stored_rand:
        inner_cols.append(src_q.c["sys.rand"].label("__dc_stored_rand"))

    inner = sa.select(*inner_cols).select_from(src_q).subquery("__dc_pq_id")
    if plan.stored_rand:
        null_msg = sql_str_literal("NULL sys.rand in DataChain Parquet file")
        rand_expr: Any = sa.case(
            (
                inner.c["__dc_stored_rand"].is_(None),
                sa.cast(sa.literal_column(f"error({null_msg})"), dc_types.Int64()),
            ),
            else_=inner.c["__dc_stored_rand"],
        )
    else:
        rand_expr = DeriveSysRand(inner.c["sys__id"])

    out_names = [*(c.name for c in plan.columns), *(h.name for h in plan.hive)]
    select_q = sa.select(
        inner.c["sys__id"],
        rand_expr.label("sys__rand"),
        *(inner.c[n] for n in out_names),
    ).select_from(inner)

    ins = table.insert().from_select(["sys__id", "sys__rand", *out_names], select_q)
    row = next(warehouse.db.execute(ins), None)
    return int(row[0]) if row and row[0] is not None else 0
