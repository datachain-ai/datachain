import hashlib
import json
import math
from typing import TYPE_CHECKING, Any, ClassVar

import sqlalchemy as sa
from attrs import frozen
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql import func as f
from sqlalchemy.sql.elements import ColumnClause, ColumnElement
from sqlalchemy.sql.functions import FunctionElement
from sqlalchemy.sql.selectable import SelectBase
from sqlalchemy.sql.visitors import iterate, replacement_traverse

from datachain.hash_utils import hash_column_elements
from datachain.lib.data_model import TYPE_TAG_FIELD
from datachain.query.dataset import Step, _expr_columns, step_result
from datachain.query.schema import DEFAULT_DELIMITER
from datachain.sql import types as sql_types
from datachain.sql.types import Boolean, Int64, SQLType, String

if TYPE_CHECKING:
    from datachain.query.dataset import QueryGenerator, QueryState, StepResult


def _unique_label(prefix: str, existing_names: set[str]) -> str:
    candidate = prefix
    idx = 0
    while candidate in existing_names:
        idx += 1
        candidate = f"{prefix}_{idx}"
    existing_names.add(candidate)
    return candidate


def _bind_to_subquery(expr: ColumnElement, sub: sa.Subquery) -> ColumnElement:
    """Bind unbound ColumnClause references inside ``expr`` to ``sub.c``."""

    def bind(element, **_kwargs):
        if isinstance(element, SelectBase):
            return element
        if (
            isinstance(element, ColumnClause)
            and element.table is None
            and element.name in sub.c
        ):
            return sub.c[element.name]
        return None

    return replacement_traverse(expr, {}, bind)


class _IsFinite(FunctionElement):
    """SQL predicate returning true when a numeric value is finite."""

    type = Boolean()
    inherit_cache = True


@compiles(_IsFinite)
def _compile_is_finite(element, compiler, **kwargs):
    s = compiler.process(
        element.clauses.clauses[0], **{**kwargs, "within_columns_clause": False}
    )
    if compiler.dialect.name == "clickhouse":
        return f"isFinite({s})"
    return f"(({s}) - ({s}) = 0)"


class _PairPick(FunctionElement):
    """Aggregate picking the single row matching ``cond`` in a paired GROUP BY."""

    inherit_cache = True

    def __init__(self, val: ColumnElement, cond: ColumnElement) -> None:
        super().__init__(val, cond)
        self.type = val.type


@compiles(_PairPick)
def _compile_pair_pick(element, compiler, **kwargs):
    kw = {**kwargs, "within_columns_clause": False}
    val, cond = (compiler.process(c, **kw) for c in element.clauses.clauses)
    return f"any_value(CASE WHEN {cond} THEN {val} END)"


@compiles(_PairPick, "clickhouse")
def _compile_pair_pick_clickhouse(element, compiler, **kwargs):
    kw = {**kwargs, "within_columns_clause": False}
    val, cond = (compiler.process(c, **kw) for c in element.clauses.clauses)
    return f"anyIf({val}, {cond})"


@compiles(_PairPick, "sqlite")
def _compile_pair_pick_sqlite(element, compiler, **kwargs):
    kw = {**kwargs, "within_columns_clause": False}
    val, cond = (compiler.process(c, **kw) for c in element.clauses.clauses)
    return f"max(CASE WHEN {cond} THEN {val} END)"


def _is_integer_score_type(sql_type: Any) -> bool:
    if isinstance(sql_type, (sql_types.Int, sa.Integer)):
        return True
    try:
        return sql_type.python_type is int
    except (AttributeError, NotImplementedError):
        return False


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


def _int_margin_sql(
    max_s: ColumnElement, min_s: ColumnElement, score_type: Any, min_margin: float
) -> tuple[ColumnElement | None, ColumnElement]:
    bits = 32 if isinstance(score_type, (sql_types.Int32, sql_types.UInt32)) else 64
    lim = (1 << (bits - 1)) - 1
    safe = sa.and_(min_s >= 0, max_s <= lim)
    int_diff = max_s - min_s
    float_diff = sa.cast(max_s, sql_types.Float()) - sa.cast(min_s, sql_types.Float())
    margin_expr = sa.case(
        (safe, sa.cast(int_diff, sql_types.Float())), else_=float_diff
    )
    req = math.ceil(min_margin)
    if req <= 1:
        return None, margin_expr
    if req > (1 << bits) - 1:
        return sa.false(), margin_expr
    if req <= lim:
        having: ColumnElement = sa.case(
            (safe, int_diff >= req), else_=(float_diff >= float(req))
        )
    else:
        having = sa.and_(sa.not_(safe), float_diff >= float(req))
    return having, margin_expr


@frozen
class SQLPairBy(Step):
    """Zero-join, single-sort, single-pass GROUP BY pairing step."""

    bounds_columns: ClassVar[bool] = True
    by_cols: tuple[str, ...]
    value_cols: tuple[tuple[str, str], ...]
    score_expr: ColumnElement
    score_nullable: bool
    k: int | None = 1
    min_margin: float = 0.0
    tie_break: tuple[tuple[ColumnElement, bool, bool], ...] = ()
    value_tag_expr: tuple[str, str, str | None] | None = None
    names: tuple[str, str] = ("high", "low")
    index: str | None = None

    def hash_inputs(self) -> str:
        payload = {
            "by_cols": list(self.by_cols),
            "value_cols": [list(p) for p in self.value_cols],
            "score_expr": hash_column_elements((self.score_expr,)),
            "score_nullable": self.score_nullable,
            "k": self.k,
            "min_margin": float(self.min_margin),
            "tie_break": [
                [hash_column_elements((e,)), d, nf] for e, d, nf in self.tie_break
            ],
            "value_tag_expr": (
                list(self.value_tag_expr) if self.value_tag_expr is not None else None
            ),
            "names": list(self.names),
            "index": self.index,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def used_columns(self) -> set[str] | None:
        expr_cols = _expr_columns((self.score_expr, *(e for e, _, _ in self.tie_break)))
        if expr_cols is None:
            return None
        cols = set(self.by_cols) | {c for c, _ in self.value_cols} | expr_cols
        if self.value_tag_expr is not None:
            cols.add(self.value_tag_expr[0])
        return cols

    def _project_inputs(
        self, query_generator: "QueryGenerator"
    ) -> tuple[
        sa.Subquery,
        bool,
        set[str],
        str | None,
        str,
        bool,
        list[tuple[str, bool, bool]],
    ]:
        has_sys_id = any(c.name == "sys__id" for c in query_generator.columns)
        win_cols = list(
            dict.fromkeys([*self.by_cols, *(c for c, _ in self.value_cols)])
        )
        expr_cols = [
            el.name
            for expr in (self.score_expr, *(e for e, _, _ in self.tie_break))
            for el in iterate(expr)
            if isinstance(el, ColumnClause) and el.table is None and el.name
        ]
        tag_src = [self.value_tag_expr[0]] if self.value_tag_expr else []
        sys_src = ["sys__id"] if has_sys_id else []
        src = query_generator.select(
            list(dict.fromkeys([*win_cols, *tag_src, *expr_cols, *sys_src]))
        ).subquery()

        used, pass_set = set(win_cols), set(win_cols)
        proj_cols: list[ColumnElement] = [src.c[c] for c in win_cols]
        if has_sys_id and "sys__id" not in pass_set:
            proj_cols.append(src.c["sys__id"])
            used.add("sys__id")

        vtag_label: str | None = None
        if self.value_tag_expr is not None:
            enc_tag, arm_name, match_arm = self.value_tag_expr
            vtag_label = _unique_label("__dc_pair_vtag", used)
            cond = (
                src.c[enc_tag].is_not(None)
                if match_arm is None
                else src.c[enc_tag] == match_arm
            )
            vtag_expr = sa.case((cond, sa.literal(arm_name)), else_=sa.null())
            vtag_expr.type = SQLType.as_nullable(String())
            proj_cols.append(vtag_expr.label(vtag_label))

        s_label = _unique_label("__dc_pair_s", used)
        bound_score = _bind_to_subquery(self.score_expr, src)
        is_int = _is_integer_score_type(bound_score.type)
        if not is_int and not (
            isinstance(bound_score.type, sql_types.Float)
            and not isinstance(bound_score.type, sql_types.Float32)
        ):
            float_t: Any = (
                SQLType.as_nullable(sql_types.Float)
                if self.score_nullable
                else sql_types.Float()
            )
            bound_score = sa.cast(bound_score, float_t)
        proj_cols.append(bound_score.label(s_label))

        tb_specs: list[tuple[str, bool, bool]] = []
        for idx, (raw_tb, is_desc, nulls_first) in enumerate(self.tie_break):
            if (
                isinstance(raw_tb, ColumnClause)
                and raw_tb.table is None
                and raw_tb.name in pass_set
            ):
                tb_name = raw_tb.name
            else:
                tb_name = _unique_label(f"__dc_pair_tb_{idx}", used)
                proj_cols.append(_bind_to_subquery(raw_tb, src).label(tb_name))
            tb_specs.append((tb_name, is_desc, nulls_first))

        proj = sa.select(*proj_cols).select_from(src).subquery()
        return proj, has_sys_id, used, vtag_label, s_label, is_int, tb_specs

    def apply(
        self,
        query_generator: "QueryGenerator",
        temp_tables: list[str],
        state: "QueryState",
        **kwargs,
    ) -> "StepResult":
        if state.has_finalizing_clause:
            query_generator = state.emit_boundary(query_generator)

        # 1. Project only columns needed by the window & pairing pass.
        proj, has_sys_id, used, vtag_label, s_label, is_int, tb_specs = (
            self._project_inputs(query_generator)
        )

        # 2. Filter invalid scores and rank rows within each `by` group.
        s_proj, part_cols = proj.c[s_label], [proj.c[c] for c in self.by_cols]
        det_tb = [
            *([proj.c["sys__id"]] if has_sys_id else []),
            *([proj.c[vtag_label]] if vtag_label else []),
            *(proj.c[c] for c, _ in self.value_cols if _is_orderable_leaf(proj.c[c])),
        ]
        order_cols = [
            sa.desc(s_proj),
            *(
                (sa.nulls_first if nf else sa.nulls_last)(
                    (sa.desc if d else sa.asc)(proj.c[c])
                )
                for c, d, nf in tb_specs
            ),
            *(sa.nulls_last(sa.asc(col)) for col in det_tb),
        ]
        rn_label = _unique_label("__dc_pair_rn", used)
        n_label = _unique_label("__dc_pair_n", used)
        pidx_label = _unique_label("__dc_pair_idx", used)
        val_specs = [
            (_unique_label(f"__dc_pair_v{i}", used), c, suf)
            for i, (c, suf) in enumerate(self.value_cols)
        ]
        win_pass_cols = [
            *self.by_cols,
            *([vtag_label] if vtag_label else []),
            s_label,
            *(v_label for v_label, _, _ in val_specs),
        ]
        win_pred = (
            s_proj.is_not(None)
            if is_int
            else sa.and_(s_proj.is_not(None), _IsFinite(s_proj))
        )
        win_base = (
            sa.select(
                *(proj.c[c] for c in self.by_cols),
                *([proj.c[vtag_label]] if vtag_label else []),
                proj.c[s_label],
                *(proj.c[c].label(v_label) for v_label, c, _ in val_specs),
                sa.cast(
                    f.row_number().over(partition_by=part_cols, order_by=order_cols),
                    Int64(),
                ).label(rn_label),
                sa.cast(f.count().over(partition_by=part_cols), Int64()).label(n_label),
            )
            .select_from(proj)
            .where(win_pred)
            .subquery()
        )
        rn_b, n_b = win_base.c[rn_label], win_base.c[n_label]
        pair_idx_expr = sa.type_coerce(
            sa.case((2 * rn_b <= n_b, rn_b - 1), else_=n_b - rn_b), Int64()
        )
        win = (
            sa.select(
                *(win_base.c[c] for c in win_pass_cols),
                win_base.c[rn_label],
                win_base.c[n_label],
                pair_idx_expr.label(pidx_label),
            )
            .select_from(win_base)
            .subquery()
        )

        # 3. Pair rank r with (n + 1 - r) via a single GROUP BY pass.
        rn_w, n_w, s_w, pidx_w = (
            win.c[rn_label],
            win.c[n_label],
            win.c[s_label],
            win.c[pidx_label],
        )
        high_name, low_name = self.names
        sides = (
            (high_name, (2 * rn_w) < (n_w + 1)),
            (low_name, (2 * rn_w) > (n_w + 1)),
        )
        side_cols = (
            [(vtag_label, f"{DEFAULT_DELIMITER}{TYPE_TAG_FIELD}")] if vtag_label else []
        ) + [(v_label, suf) for v_label, _, suf in val_specs]

        by_w = [win.c[c] for c in self.by_cols]
        max_s, min_s = f.max(s_w), f.min(s_w)
        to_float = (
            (lambda e: sa.cast(e, sql_types.Float()))
            if (is_int or self.score_nullable)
            else (lambda e: sa.type_coerce(e, sql_types.Float()))
        )
        if is_int:
            margin_cond, margin_expr = _int_margin_sql(
                max_s, min_s, s_w.type, self.min_margin
            )
        else:
            margin_cond = (
                (max_s - min_s) >= self.min_margin if self.min_margin > 0.0 else None
            )
            margin_expr = to_float(max_s - min_s)

        where = [(2 * rn_w) != (n_w + 1), *([pidx_w < self.k] if self.k else [])]
        having = [max_s > min_s, *([margin_cond] if margin_cond is not None else [])]
        final_cols: list[ColumnElement] = [
            *by_w,
            *(
                _PairPick(win.c[c], cond).label(f"{side}{suf}")
                for side, cond in sides
                for c, suf in side_cols
            ),
            to_float(max_s).label(f"{high_name}_score"),
            to_float(min_s).label(f"{low_name}_score"),
            margin_expr.label("margin"),
            *([pidx_w.label(self.index)] if self.index is not None else []),
        ]
        final_sub = (
            sa.select(*final_cols)
            .select_from(win)
            .where(sa.and_(*where))
            .group_by(*by_w, pidx_w)
            .having(sa.and_(*having))
            .subquery()
        )
        new_query = sa.select(*final_sub.c).select_from(final_sub)
        state.reset()
        return step_result(new_query.with_only_columns, new_query.selected_columns)
