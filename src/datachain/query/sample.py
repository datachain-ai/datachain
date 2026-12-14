import hashlib
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import sqlalchemy as sa
from attrs import frozen
from sqlalchemy import Column
from sqlalchemy.sql import func as f
from sqlalchemy.sql.elements import ColumnElement
from sqlalchemy.sql.selectable import Select

from datachain.sql import types as sql_types
from datachain.sql.functions import numeric as sql_numeric
from datachain.sql.functions import string as sql_string
from datachain.sql.types import SQLType, String

from .dataset import Step, step_result

if TYPE_CHECKING:
    from datachain.data_storage import AbstractWarehouse

    from .dataset import QueryGenerator, QueryState, StepResult

_SAMPLE_HASH_MASK_53 = (1 << 53) - 1
_SAMPLE_HASH_SCALE_53 = float(1 << 53)


def _deterministic_u_expr(
    seed: int, key_cols: Sequence[ColumnElement]
) -> ColumnElement:
    hash_args: list[ColumnElement] = [sa.literal(str(seed))]
    for col in key_cols:
        t = col.type
        str_type = (
            SQLType.as_nullable(String())
            if getattr(t, "dc_nullable", False)
            else String()
        )
        try:
            is_bin = t.python_type is bytes
        except (AttributeError, NotImplementedError):
            is_bin = isinstance(
                t, (sql_types.Binary, sa.LargeBinary, sa.BINARY, sa.VARBINARY)
            )
        raw: ColumnElement = (
            sa.func.hex(col, type_=str_type)
            if is_bin
            else (col if isinstance(t, String) else sa.cast(col, str_type))
        )
        encoded = sa.func.coalesce(raw, sa.literal(""))
        hash_args.extend(
            (
                sa.case((col.is_(None), sa.literal("0")), else_=sa.literal("1")),
                sql_string.length(sa.func.hex(encoded)),
                encoded,
            )
        )
    masked = sql_numeric.bit_and(
        sql_string.string_hash(*hash_args),
        sa.cast(sa.literal(_SAMPLE_HASH_MASK_53), sql_types.Int64()),
    )
    return sa.type_coerce(
        sa.func.divide(
            masked, sa.literal(_SAMPLE_HASH_SCALE_53), type_=sql_types.Float()
        ),
        sql_types.Float(),
    )


def _unique_label(prefix: str, existing_names: set[str]) -> str:
    candidate = prefix
    idx = 0
    while candidate in existing_names:
        idx += 1
        candidate = f"{prefix}_{idx}"
    existing_names.add(candidate)
    return candidate


def _is_orderable_leaf(col: ColumnElement) -> bool:
    t = col.type() if isinstance(col.type, type) else col.type
    if isinstance(
        t,
        (
            sql_types.JSON,
            sql_types.Array,
            sa.types.JSON,
            sa.types.ARRAY,
            sa.types.NullType,
        ),
    ):
        return False
    try:
        return t.python_type not in (dict, list, object)
    except (AttributeError, NotImplementedError):
        return False


def _check_stratum_group_integrity(
    warehouse: "AbstractWarehouse",
    src: Any,
    by_cols: tuple[str, ...],
    non_by_strata: tuple[str, ...],
) -> None:
    total_cnt = sa.func.count()
    split_preds = [
        sa.and_(
            sa.func.count(src.c[c]) > 0,
            sa.or_(
                sa.func.min(src.c[c]) != sa.func.max(src.c[c]),
                sa.func.count(src.c[c]) < total_cnt,
            ),
        )
        for c in non_by_strata
    ]
    chk_q = (
        sa.select(sa.literal(1))
        .select_from(src)
        .group_by(*(src.c[c] for c in by_cols))
        .having(sa.or_(*split_preds))
        .limit(1)
    )
    if next(iter(warehouse.dataset_rows_select(chk_q)), None) is not None:
        raise ValueError("Stratum splits group: a 'by' group spans multiple strata.")


def _stratum_eq(col: ColumnElement, val: Any) -> ColumnElement:
    if val is None:
        return col.is_(None)
    if isinstance(val, (bytes, bytearray)):
        # clickhouse-driver formats bytes binds as invalid b'...';
        # SQLite hex(NULL) returns '', so guard against None matching b''.
        return sa.and_(
            col.is_not(None),
            sa.func.hex(col) == sa.literal(val.hex().upper()),
        )
    return col == val


@frozen
class SQLSample(Step):
    """Deterministic, group-preserving, and stratified SQL sampling step."""

    seed: int
    is_frac: bool
    target: float | tuple[tuple[tuple[Any, ...], float], ...]
    by_cols: tuple[str, ...]
    strata_cols: tuple[str, ...]
    prob_col: str | None = None
    keep_db_cols: tuple[str, ...] | None = None
    materialize: bool = False

    def hash_inputs(self) -> str:
        target = (
            tuple(
                sorted(
                    self.target,
                    key=lambda kv: tuple(
                        (0, "") if v is None else (1, type(v).__qualname__, repr(v))
                        for v in kv[0]
                    ),
                )
            )
            if isinstance(self.target, tuple)
            else self.target
        )
        payload = (
            self.seed,
            self.is_frac,
            target,
            self.by_cols,
            self.strata_cols,
            self.prob_col,
            self.keep_db_cols,
            self.materialize,
        )
        return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()

    def _target_expr(self, strata_exprs: Sequence[ColumnElement]) -> ColumnElement:
        col_type: SQLType = sql_types.Float() if self.is_frac else sql_types.Int64()
        if not isinstance(self.target, tuple):
            return sa.type_coerce(sa.literal(self.target), col_type)
        zero: float = 0.0 if self.is_frac else 0
        whens = [
            (
                sa.and_(
                    *(
                        _stratum_eq(c, v)
                        for c, v in zip(strata_exprs, key_tuple, strict=True)
                    )
                ),
                sa.literal(val),
            )
            for key_tuple, val in self.target
        ]
        expr = sa.case(*whens, else_=sa.literal(zero)) if whens else sa.literal(zero)
        return sa.type_coerce(expr, col_type)

    @staticmethod
    def _ensure_row_keys(
        base_sub: sa.Subquery, by_cols: tuple[str, ...]
    ) -> tuple[sa.Subquery, tuple[str, ...]]:
        if by_cols:
            return base_sub, by_cols
        if "sys__id" in base_sub.c:
            return base_sub, ("sys__id",)
        rid_label = _unique_label("__dc_sample_rid", set(base_sub.c.keys()))
        order_cols = [
            sa.nulls_last(c) for c in base_sub.c if _is_orderable_leaf(c)
        ] or None
        row_id = sa.cast(
            f.row_number().over(order_by=order_cols), sql_types.Int64()
        ).label(rid_label)
        return (
            sa.select(*base_sub.c, row_id).select_from(base_sub).subquery(),
            (rid_label,),
        )

    def _build_query(self, base_query: Select, orig_col_names: list[str]) -> Select:
        base_sub, key_names = self._ensure_row_keys(base_query.subquery(), self.by_cols)
        used = set(base_sub.c.keys())
        u_label = _unique_label("__dc_sample_u", used)
        u_expr = _deterministic_u_expr(
            self.seed, [base_sub.c[c] for c in key_names]
        ).label(u_label)
        keep = set(self.keep_db_cols) if self.keep_db_cols is not None else None

        def _out_cols(src: sa.Subquery) -> list[ColumnElement]:
            return [
                src.c[name]
                for name in orig_col_names
                if (keep is None or name in keep) and name != self.prob_col
            ]

        def _order_cols(src: sa.Subquery) -> list[ColumnElement]:
            return [
                src.c[u_label],
                *(sa.nulls_last(src.c[c]) for c in key_names),
            ]

        if (
            not self.is_frac
            and not self.by_cols
            and not self.strata_cols
            and self.prob_col is None
        ):
            assert not isinstance(self.target, tuple)
            src_sub = sa.select(*base_sub.c, u_expr).select_from(base_sub).subquery()
            return (
                sa.select(*_out_cols(src_sub))
                .select_from(src_sub)
                .order_by(*_order_cols(src_sub))
                .limit(int(self.target))
            )

        t_label = _unique_label(
            "__dc_sample_p" if self.is_frac else "__dc_sample_q", used
        )
        t_expr = self._target_expr([base_sub.c[c] for c in self.strata_cols]).label(
            t_label
        )
        src_sub = (
            sa.select(*base_sub.c, u_expr, t_expr).select_from(base_sub).subquery()
        )
        prob_expr: ColumnElement | None = None
        if self.is_frac:
            prob_expr = src_sub.c[t_label]
            pred: ColumnElement = src_sub.c[u_label] < src_sub.c[t_label]
        else:
            rn_label = _unique_label("__dc_sample_rn", used)
            part_cols = [src_sub.c[c] for c in self.strata_cols] or None
            rank_fn = f.dense_rank if self.by_cols else f.row_number
            rn_expr = sa.cast(
                rank_fn().over(partition_by=part_cols, order_by=_order_cols(src_sub)),
                sql_types.Int64(),
            ).label(rn_label)
            src_sub = sa.select(*src_sub.c, rn_expr).select_from(src_sub).subquery()
            if self.prob_col is not None:
                ns_label = _unique_label("__dc_sample_ns", used)
                ns_part = [src_sub.c[c] for c in self.strata_cols] or None
                ns_expr = sa.cast(
                    f.max(src_sub.c[rn_label]).over(partition_by=ns_part),
                    sql_types.Int64(),
                ).label(ns_label)
                src_sub = sa.select(*src_sub.c, ns_expr).select_from(src_sub).subquery()
                q_col, ns_col = src_sub.c[t_label], src_sub.c[ns_label]
                prob_expr = sa.case(
                    (sa.or_(ns_col <= 0, q_col <= 0), sa.literal(0.0)),
                    (q_col >= ns_col, sa.literal(1.0)),
                    else_=sa.func.divide(
                        sa.cast(q_col, sql_types.Float()),
                        sa.cast(ns_col, sql_types.Float()),
                    ),
                )
            pred = src_sub.c[rn_label] <= src_sub.c[t_label]

        out_cols = _out_cols(src_sub)
        if self.prob_col is not None:
            assert prob_expr is not None
            out_cols.append(
                sa.type_coerce(prob_expr, sql_types.Float()).label(self.prob_col)
            )
        return sa.select(*out_cols).select_from(src_sub).where(pred)

    def apply(
        self,
        query_generator: "QueryGenerator",
        temp_tables: list[str],
        state: "QueryState",
        **kwargs,
    ) -> "StepResult":
        if state.has_finalizing_clause:
            query_generator = state.emit_boundary(query_generator)

        base_query = cast(
            "Select",
            state.warehouse.normalize_limit_offset(query_generator.select()),
        )
        orig_col_names = [c.name for c in base_query.selected_columns]
        prepared_query = base_query
        non_by_strata = tuple(c for c in self.strata_cols if c not in self.by_cols)

        if self.by_cols and non_by_strata:
            check_src: Any
            if self.materialize:
                has_orig_sys_id = "sys__id" in orig_col_names
                orig_sys_label = (
                    _unique_label("__dc_orig_sys_id", set(orig_col_names))
                    if has_orig_sys_id
                    else None
                )
                sub_cols = base_query.subquery().columns
                insert_query = (
                    sa.select(
                        *(
                            sub_cols[name].label(orig_sys_label)
                            if name == "sys__id" and orig_sys_label
                            else sub_cols[name]
                            for name in orig_col_names
                        )
                    )
                    if has_orig_sys_id
                    else base_query
                )
                columns = [
                    Column(
                        orig_sys_label
                        if c.name == "sys__id" and orig_sys_label
                        else c.name,
                        c.type,
                    )
                    for c in sub_cols
                ]
                temp_table = state.warehouse.create_dataset_rows_table(
                    state.warehouse.temp_table_name(), columns=columns
                )
                temp_tables.append(temp_table.name)
                # Let temp_table synthesize unique PK sys__id while keeping
                # original (possibly duplicated) sys__id under orig_sys_label.
                state.warehouse.insert_into(
                    temp_table,
                    insert_query,
                    preserve_sys_ids=False,
                )
                prepared_query = sa.select(
                    *(
                        temp_table.c[orig_sys_label].label("sys__id")
                        if name == "sys__id" and orig_sys_label
                        else temp_table.c[name]
                        for name in orig_col_names
                    )
                )
                check_src = prepared_query.subquery()
            else:
                check_src = prepared_query.subquery()
            _check_stratum_group_integrity(
                state.warehouse, check_src, self.by_cols, non_by_strata
            )

        built_query = state.warehouse.normalize_limit_offset(
            self._build_query(prepared_query, orig_col_names)
        )
        final_sub = built_query.subquery()
        new_query = sa.select(*final_sub.c).select_from(final_sub)
        state.reset()

        def q(*columns):
            return new_query.with_only_columns(*columns)

        return step_result(q, new_query.selected_columns)
