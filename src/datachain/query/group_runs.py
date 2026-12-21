import hashlib
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, ClassVar

import sqlalchemy as sa
from attrs import frozen
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql import func as f
from sqlalchemy.sql import operators as sa_ops
from sqlalchemy.sql.elements import (
    ColumnClause,
    ColumnElement,
    Label,
    UnaryExpression,
)
from sqlalchemy.sql.functions import FunctionElement
from sqlalchemy.sql.selectable import Select, SelectBase
from sqlalchemy.sql.visitors import iterate, replacement_traverse

from datachain.hash_utils import hash_column_elements
from datachain.sql.types import Float, Int64, SQLType
from datachain.sql.utils import compiler_not_implemented

from .dataset import Step, _expr_columns, step_result

if TYPE_CHECKING:
    from .dataset import QueryGenerator, QueryState, StepResult


class _datetime_diff_seconds(FunctionElement):  # noqa: N801
    """Return ``(end - start)`` in seconds as a floating-point expression."""

    type = Float()
    name = "datetime_diff_seconds"
    inherit_cache = True


compiler_not_implemented(_datetime_diff_seconds)


@compiles(_datetime_diff_seconds, "sqlite")
def _compile_datetime_diff_seconds_sqlite(element, compiler, **kwargs):
    end, start = element.clauses.clauses
    return compiler.process(f.dc_datetime_diff(end, start), **kwargs)


@compiles(_datetime_diff_seconds, "clickhouse")
def _compile_datetime_diff_seconds_clickhouse(element, compiler, **kwargs):
    end, start = element.clauses.clauses
    kw = {**kwargs, "within_columns_clause": False}
    end_sql = compiler.process(end, **kw)
    start_sql = compiler.process(start, **kw)
    return f"(dateDiff('microsecond', {start_sql}, {end_sql}) / 1000000.0)"


@compiles(_datetime_diff_seconds, "duckdb")
def _compile_datetime_diff_seconds_duckdb(element, compiler, **kwargs):
    end, start = element.clauses.clauses
    kw = {**kwargs, "within_columns_clause": False}
    end_sql = compiler.process(end, **kw)
    start_sql = compiler.process(start, **kw)
    return f"((epoch_us({end_sql}) - epoch_us({start_sql})) / 1000000.0)"


def _bind_to_subquery(expr: ColumnElement, sub: sa.Subquery) -> ColumnElement:
    """Bind ColumnClause references inside ``expr`` to ``sub.c``."""

    def bind(element, **_kwargs):
        if isinstance(element, SelectBase):
            return element
        if (
            isinstance(element, ColumnClause)
            and not element.is_literal
            and element.table is not sub
            and element.name in sub.c
        ):
            return sub.c[element.name]
        return None

    return replacement_traverse(expr, {}, bind)


def _group_runs_order_col(expr: ColumnElement) -> ColumnElement:
    """Apply explicit ``NULLS LAST`` unless the caller specified NULL placement."""
    cur: Any = expr
    has_nulls = False
    while isinstance(cur, UnaryExpression) and cur.modifier in (
        sa_ops.asc_op,
        sa_ops.desc_op,
        sa_ops.nulls_first_op,
        sa_ops.nulls_last_op,
    ):
        if cur.modifier in (sa_ops.nulls_first_op, sa_ops.nulls_last_op):
            has_nulls = True
            break
        cur = cur.element
    if has_nulls:
        return expr
    if isinstance(expr, UnaryExpression) and expr.modifier in (
        sa_ops.asc_op,
        sa_ops.desc_op,
    ):
        return sa.nulls_last(expr)
    return sa.nulls_last(sa.asc(expr))


def _sql_type_hash_key(sql_type: Any) -> str:
    if isinstance(sql_type, SQLType):
        return repr(sql_type.to_dict())
    return repr(sql_type)


def _referenced_subquery_cols(
    exprs: Sequence[ColumnElement], sub: sa.Subquery
) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for expr in exprs:
        for el in iterate(expr):
            if (
                isinstance(el, ColumnClause)
                and not el.is_literal
                and el.table is not sub
                and el.name in sub.c
                and el.name not in seen
            ):
                seen.add(el.name)
                names.append(el.name)
    return names


@frozen
class SQLGroupRuns(Step):
    bounds_columns: ClassVar[bool] = True
    where: ColumnElement
    partition_cols: tuple[str, ...]
    order_by: tuple[ColumnElement, ...]
    time_col: str | None = None
    time_sql_type: Any = None
    duration_sql_type: Any = None
    is_datetime_time: bool = False
    max_gap: float | None = None
    index_col: str | None = None
    aggregates: tuple[Label, ...] = ()
    agg_input_cols: tuple[str, ...] = ()

    def hash_inputs(self) -> str:
        parts = [
            hash_column_elements((self.where,)),
            repr(self.partition_cols),
            repr(self.time_col),
            hash_column_elements(self.order_by),
            _sql_type_hash_key(self.time_sql_type),
            _sql_type_hash_key(self.duration_sql_type),
            str(self.is_datetime_time),
            repr(self.max_gap),
            repr(self.index_col),
            hash_column_elements(self.aggregates),
            repr([_sql_type_hash_key(agg.type) for agg in self.aggregates]),
            repr(self.agg_input_cols),
        ]
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()

    def used_columns(self) -> set[str] | None:
        expr_cols = _expr_columns((self.where, *self.order_by, *self.aggregates))
        if expr_cols is None:
            return None
        cols = set(self.partition_cols) | set(self.agg_input_cols) | expr_cols
        if self.time_col is not None:
            cols.add(self.time_col)
        return cols

    def _build_step1(self, src: sa.Subquery) -> sa.Subquery:
        step1_col_names: list[str] = []
        for name in (
            *self.partition_cols,
            *([self.time_col] if self.time_col is not None else ()),
            *_referenced_subquery_cols(self.order_by, src),
            *self.agg_input_cols,
        ):
            if name not in step1_col_names:
                step1_col_names.append(name)

        bound_where = _bind_to_subquery(self.where, src)
        cond_expr = sa.case((bound_where, sa.literal(1)), else_=sa.literal(0)).label(
            "__dc_run_cond"
        )
        step1_q = sa.select(
            *(src.c[name] for name in step1_col_names),
            cond_expr,
        ).select_from(src)
        if self.time_col is not None:
            step1_q = step1_q.where(src.c[self.time_col].is_not(None))
        return step1_q.subquery()

    def _build_step2(self, step1: sa.Subquery) -> sa.Subquery:
        partition_step1 = [step1.c[name] for name in self.partition_cols]
        order_step1 = [
            _group_runs_order_col(_bind_to_subquery(expr, step1))
            for expr in self.order_by
        ]

        if self.max_gap is None:
            # ClickHouse's analyzer rewrites sum(1 - col) inside a window to
            # count(col) - sum(col) and drops passthrough columns from the block.
            not_cond = sa.case(
                (step1.c["__dc_run_cond"] == 0, sa.literal(1)),
                else_=sa.literal(0),
            )
            grp_expr = (
                f.sum(not_cond)
                .over(
                    partition_by=partition_step1 or None,
                    order_by=order_step1,
                    rows=(None, 0),
                )
                .label("__dc_run_grp")
            )
            step2_src = step1
        else:
            assert self.time_col is not None
            prev_time_expr = (
                f.lag(step1.c[self.time_col])
                .over(partition_by=partition_step1 or None, order_by=order_step1)
                .label("__dc_run_prev_time")
            )
            prev_cond_expr = (
                f.lag(step1.c["__dc_run_cond"])
                .over(partition_by=partition_step1 or None, order_by=order_step1)
                .label("__dc_run_prev_cond")
            )
            lag_sub = (
                sa.select(*step1.c, prev_time_expr, prev_cond_expr)
                .select_from(step1)
                .subquery()
            )
            curr_time = lag_sub.c[self.time_col]
            prev_time = lag_sub.c["__dc_run_prev_time"]
            gap_expr: ColumnElement = (
                sa.func.abs(_datetime_diff_seconds(curr_time, prev_time))
                if self.is_datetime_time
                else sa.func.abs(curr_time - prev_time)
            )
            is_new_run = sa.case(
                (lag_sub.c["__dc_run_cond"] == 0, sa.literal(1)),
                (
                    sa.or_(
                        lag_sub.c["__dc_run_prev_cond"] == 0,
                        lag_sub.c["__dc_run_prev_cond"].is_(None),
                    ),
                    sa.literal(1),
                ),
                (gap_expr > self.max_gap, sa.literal(1)),
                else_=sa.literal(0),
            )
            partition_lag = [lag_sub.c[name] for name in self.partition_cols]
            order_lag = [
                _group_runs_order_col(_bind_to_subquery(expr, lag_sub))
                for expr in self.order_by
            ]
            grp_expr = (
                f.sum(is_new_run)
                .over(
                    partition_by=partition_lag or None,
                    order_by=order_lag,
                    rows=(None, 0),
                )
                .label("__dc_run_grp")
            )
            step2_src = lag_sub

        partition_set = set(self.partition_cols)
        step2_cols: list[ColumnElement] = [
            step2_src.c[name] for name in self.partition_cols
        ]
        if self.time_col is not None:
            step2_cols.append(step2_src.c[self.time_col].label("__dc_run_time"))
        step2_cols.extend(
            step2_src.c[name]
            for name in self.agg_input_cols
            if name not in partition_set
        )
        step2_cols.extend([step2_src.c["__dc_run_cond"], grp_expr])
        return sa.select(*step2_cols).select_from(step2_src).subquery()

    def _build_step3(self, step2: sa.Subquery) -> sa.Subquery:
        partition_step2 = [step2.c[name] for name in self.partition_cols]
        agg_cols_step3 = [
            _bind_to_subquery(agg_expr, step2) for agg_expr in self.aggregates
        ]

        step3_selects: list[ColumnElement] = [*partition_step2]
        if self.index_col is not None:
            step3_selects.append(step2.c["__dc_run_grp"])

        if self.time_col is not None:
            start_expr = f.min(step2.c["__dc_run_time"])
            end_expr = f.max(step2.c["__dc_run_time"])
            dur_expr = (
                _datetime_diff_seconds(end_expr, start_expr)
                if self.is_datetime_time
                else (end_expr - start_expr)
            )
            step3_selects.extend(
                [
                    sa.type_coerce(start_expr, self.time_sql_type).label("start"),
                    sa.type_coerce(end_expr, self.time_sql_type).label("end"),
                    sa.type_coerce(dur_expr, self.duration_sql_type).label("duration"),
                ]
            )

        step3_selects.append(sa.type_coerce(f.count(), Int64()).label("count"))
        step3_selects.extend(agg_cols_step3)

        return (
            sa.select(*step3_selects)
            .select_from(step2)
            .where(step2.c["__dc_run_cond"] == 1)
            .group_by(*partition_step2, step2.c["__dc_run_grp"])
            .subquery()
        )

    def _build_final_query(self, step3: sa.Subquery) -> Select:
        if self.index_col is None:
            return sa.select(*step3.c).select_from(step3)

        partition_step3 = [step3.c[name] for name in self.partition_cols]
        index_expr = sa.type_coerce(
            f.row_number().over(
                partition_by=partition_step3 or None,
                order_by=step3.c["__dc_run_grp"],
            )
            - 1,
            Int64(),
        ).label(self.index_col)

        step4_selects: list[ColumnElement] = [*partition_step3, index_expr]
        if self.time_col is not None:
            step4_selects.extend(
                [step3.c["start"], step3.c["end"], step3.c["duration"]]
            )
        step4_selects.append(step3.c["count"])
        step4_selects.extend(step3.c[agg.name] for agg in self.aggregates)
        step4 = sa.select(*step4_selects).select_from(step3).subquery()
        return sa.select(*step4.c).select_from(step4)

    def apply(
        self,
        query_generator: "QueryGenerator",
        temp_tables: list[str],
        state: "QueryState",
        **kwargs,
    ) -> "StepResult":
        if state.has_finalizing_clause:
            query_generator = state.emit_boundary(query_generator)

        src = query_generator.select().subquery()
        step1 = self._build_step1(src)
        step2 = self._build_step2(step1)
        step3 = self._build_step3(step2)
        new_query = self._build_final_query(step3)
        state.reset()

        def q(*columns):
            return new_query.with_only_columns(*columns)

        return step_result(q, new_query.selected_columns)
