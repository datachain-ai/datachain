import hashlib
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast

import attrs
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
from datachain.utils import safe_closing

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
        str_type = SQLType.as_nullable(String())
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
    existing_folded = {name.casefold() for name in existing_names}
    candidate = prefix
    idx = 0
    while candidate.casefold() in existing_folded:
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
                sa.func.count(sa.distinct(src.c[c])) > 1,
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
    with safe_closing(warehouse.dataset_rows_select(chk_q)) as rows:
        if next(iter(rows), None) is not None:
            raise ValueError(
                "Stratum splits group: a 'by' group spans multiple strata."
            )


def _stratum_eq(col: ColumnElement, val: Any) -> ColumnElement:
    if val is None:
        return col.is_(None)
    if isinstance(val, datetime):
        utc = (
            val.astimezone(UTC).replace(tzinfo=None) if val.tzinfo is not None else val
        )
        return col == sa.cast(sa.literal(utc.isoformat(" ")), sql_types.DateTime())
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
    target: int | float | tuple[tuple[tuple[Any, ...], int | float], ...]
    by_cols: tuple[str, ...]
    strata_cols: tuple[str, ...]
    prob_col: str | None = None
    materialize: bool = False
    chunk: tuple[int, int] | None = None

    def used_columns(self) -> set[str]:
        return (set(self.by_cols) if self.by_cols else {"sys__id"}) | set(
            self.strata_cols
        )

    def with_chunk(self, index: int, total: int) -> "SQLSample":
        return attrs.evolve(self, chunk=(index, total))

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
            self.materialize,
            self.chunk,
        )
        return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()

    def _target_expr(self, strata_exprs: Sequence[ColumnElement]) -> ColumnElement:
        col_type: SQLType = sql_types.Float() if self.is_frac else sql_types.Int64()
        if not isinstance(self.target, tuple):
            return sa.type_coerce(sa.literal(self.target), col_type)
        zero: int | float = 0.0 if self.is_frac else 0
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

        def _out_cols(src: sa.Subquery) -> list[ColumnElement]:
            return [src.c[name] for name in orig_col_names if name != self.prob_col]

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
            and self.chunk is None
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
        if self.is_frac and (not self.strata_cols or isinstance(self.target, tuple)):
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
            need_ns = self.prob_col is not None or self.is_frac
            ns_label = ""
            if need_ns:
                ns_label = _unique_label("__dc_sample_ns", used)
                ns_part = [src_sub.c[c] for c in self.strata_cols] or None
                ns_expr = sa.cast(
                    f.max(src_sub.c[rn_label]).over(partition_by=ns_part),
                    sql_types.Int64(),
                ).label(ns_label)
                src_sub = sa.select(*src_sub.c, ns_expr).select_from(src_sub).subquery()
            quota_expr: ColumnElement = (
                sa.cast(
                    src_sub.c[t_label] * sa.cast(src_sub.c[ns_label], sql_types.Float())
                    + sa.literal(0.5),
                    sql_types.Int64(),
                )
                if self.is_frac
                else src_sub.c[t_label]
            )
            if self.prob_col is not None:
                ns_col = src_sub.c[ns_label]
                prob_expr = sa.case(
                    (sa.or_(ns_col <= 0, quota_expr <= 0), sa.literal(0.0)),
                    (quota_expr >= ns_col, sa.literal(1.0)),
                    else_=sa.func.divide(
                        sa.cast(quota_expr, sql_types.Float()),
                        sa.cast(ns_col, sql_types.Float()),
                    ),
                )
            pred = src_sub.c[rn_label] <= quota_expr

        out_cols = _out_cols(src_sub)
        selected_names = [name for name in orig_col_names if name != self.prob_col]
        if self.prob_col is not None:
            assert prob_expr is not None
            out_cols.append(
                sa.type_coerce(prob_expr, sql_types.Float()).label(self.prob_col)
            )
            selected_names.append(self.prob_col)

        if self.chunk is None:
            return sa.select(*out_cols).select_from(src_sub).where(pred)

        extra_cols: list[ColumnElement] = []
        seen_ck = set(selected_names)
        for name in (u_label, *key_names):
            if name not in seen_ck:
                seen_ck.add(name)
                extra_cols.append(src_sub.c[name])
        ck_sub = (
            sa.select(*out_cols, *extra_cols)
            .select_from(src_sub)
            .where(pred)
            .subquery()
        )
        ck_label = _unique_label("__dc_sample_ck", used)
        ck_rank_fn = f.dense_rank if self.by_cols else f.row_number
        ck_expr = sa.cast(
            ck_rank_fn().over(order_by=_order_cols(ck_sub)),
            sql_types.Int64(),
        ).label(ck_label)
        ranked_sub = sa.select(*ck_sub.c, ck_expr).select_from(ck_sub).subquery()
        chunk_idx, chunk_total = self.chunk
        return (
            sa.select(*(ranked_sub.c[name] for name in selected_names))
            .select_from(ranked_sub)
            .where((ranked_sub.c[ck_label] - 1) % chunk_total == chunk_idx)
        )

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


@frozen
class SQLChunk(Step):
    """Deterministically partition a finalized relation into ``total`` chunks."""

    index: int
    total: int

    def used_columns(self) -> set[str]:
        return {"sys__id"}

    def hash_inputs(self) -> str:
        return hashlib.sha256(f"{self.index}:{self.total}".encode()).hexdigest()

    def apply(
        self,
        query_generator: "QueryGenerator",
        temp_tables: list[str],
        state: "QueryState",
        **kwargs,
    ) -> "StepResult":
        base_query = cast(
            "Select",
            state.warehouse.normalize_limit_offset(query_generator.select()),
        )
        orig_cols = [c.name for c in base_query.selected_columns]
        sub = base_query.subquery()
        ck_label = _unique_label("__dc_chunk_rn", set(sub.c.keys()))
        order_cols = (
            [sub.c["sys__id"]]
            if "sys__id" in sub.c
            else [sa.nulls_last(c) for c in sub.c if _is_orderable_leaf(c)]
        ) or None
        rn = sa.cast(f.row_number().over(order_by=order_cols), sql_types.Int64()).label(
            ck_label
        )
        ranked = sa.select(*sub.c, rn).select_from(sub).subquery()
        out = (
            sa.select(*(ranked.c[name] for name in orig_cols))
            .select_from(ranked)
            .where((ranked.c[ck_label] - 1) % self.total == self.index)
            .subquery()
        )
        new_q = sa.select(*out.c).select_from(out)
        state.reset()
        return step_result(new_q.with_only_columns, new_q.selected_columns)
