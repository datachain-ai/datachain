import math
from typing import Any

import sqlalchemy as sa
from sqlalchemy import types as sa_types
from sqlalchemy.dialects.postgresql.base import (
    PGCompiler,
    PGDialect,
    PGIdentifierPreparer,
    PGTypeCompiler,
)
from sqlalchemy.exc import CompileError
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql import func
from sqlalchemy.sql.elements import BindParameter, UnaryExpression

from datachain.sql.duckdb.types import (
    DuckDBDBDefaults,
    DuckDBTypeConverter,
    DuckDBTypeDefaults,
)
from datachain.sql.functions import (
    aggregate,
    array,
    conditional,
    conversion,
    numeric,
    random,
    string,
)
from datachain.sql.functions import json as sql_json
from datachain.sql.functions import path as sql_path
from datachain.sql.selectable import Values, base_values_compiler
from datachain.sql.types import (
    JSON,
    Array,
    Binary,
    Boolean,
    Float,
    Int,
    Int64,
    String,
    register_backend_types,
    register_db_defaults,
    register_type_defaults,
    validate_datetime_cast_input_type,
)
from datachain.sql.types import DateTime as DCDateTime

RAND_INT_SQL = (
    "((CAST(floor(random() * 2147483648) AS BIGINT) << 32) "
    "| CAST(floor(random() * 4294967296) AS BIGINT))"
)
MAX_RAND_INT = (1 << 63) - 1
_UINT64_SIGN_BIT, _UINT64_MOD, _UINT64_MASK = 1 << 63, 1 << 64, (1 << 64) - 1
_OPS = sa.sql.operators
_FLOAT_CMP_OPS = frozenset((_OPS.eq, _OPS.ne, _OPS.lt, _OPS.le, _OPS.gt, _OPS.ge))
_DISTINCT_CMP_OPS = frozenset((_OPS.is_not_distinct_from, _OPS.is_distinct_from))
_FLOAT_ARITH_OPS = frozenset((_OPS.mul, _OPS.add, _OPS.sub, _OPS.mod))
_BOOL_ARITH_OPS = frozenset((_OPS.add, _OPS.sub, _OPS.mul, _OPS.truediv))
_INT_ARITH_OPS = frozenset((_OPS.add, _OPS.sub, _OPS.mul, _OPS.floordiv, _OPS.mod))
_BOOL_CMP_OPS = frozenset(
    (
        _OPS.eq,
        _OPS.ne,
        _OPS.lt,
        _OPS.le,
        _OPS.gt,
        _OPS.ge,
        _OPS.is_,
        _OPS.is_not,
        _OPS.is_distinct_from,
        _OPS.is_not_distinct_from,
        _OPS.in_op,
        _OPS.not_in_op,
        _OPS.like_op,
        _OPS.ilike_op,
        _OPS.not_like_op,
        _OPS.not_ilike_op,
        _OPS.between_op,
        _OPS.and_,
        _OPS.or_,
    )
)
_INT_FLOAT_LO = "-9223372036854775808.0"  # -2**63 (exact IEEE-754 double)
_INT_FLOAT_HI = "18446744073709551616.0"  # 2**64 (exact IEEE-754 double)
_SWAP_CMP_OP = {
    _OPS.lt: _OPS.gt,
    _OPS.le: _OPS.ge,
    _OPS.gt: _OPS.lt,
    _OPS.ge: _OPS.le,
}
_ARITH_OP_SQL = {
    _OPS.add: "+",
    _OPS.sub: "-",
    _OPS.mul: "*",
    _OPS.truediv: "/",
}
_FLOAT_FUNC_NAMES = frozenset(
    (  # noqa: SIM905
        "acos asin atan atan2 avg cbrt cos degrees divide exp ln log log10 log2 "
        "mean pi pow power radians sin sqrt stddev stddev_pop stddev_samp "
        "tan var_pop var_samp"
    ).split()
)
_DUCKDB_EXTRA_RESERVED_WORDS = frozenset(
    (  # noqa: SIM905
        "anti asof at by collation columns concurrently describe generated glob "
        "lambda lateral map pivot pivot_longer pivot_wider positional qualify semi "
        "show struct summarize tablesample try_cast tuple unpack unpivot"
    ).split()
)


class DeriveSysRand(sa.sql.functions.FunctionElement):
    """Exact SQL equivalent of `datachain.lib.arrow.derive_sys_rand`."""

    name = "dc_derive_sys_rand"
    type = Int64()
    inherit_cache = True


def _is_non_null_finite_literal(expr: Any) -> bool:
    if not isinstance(expr, BindParameter):
        return False
    val = expr.value
    return (
        val is not None
        and not isinstance(val, bool)
        and (isinstance(val, int) or (isinstance(val, float) and math.isfinite(val)))
    )


def _is_type(typ: Any, dc_cls: type, *sa_cls: type) -> bool:
    if isinstance(typ, (dc_cls, *sa_cls)):
        return True
    if isinstance(typ, sa_types.TypeDecorator):
        impl = typ.impl
        return isinstance(impl, sa_cls) or (
            isinstance(impl, type) and issubclass(impl, sa_cls)
        )
    return False


def _is_binary(typ: Any) -> bool:
    return _is_type(typ, Binary, sa_types.LargeBinary, sa_types.BINARY)


def _case_branches(case: sa.sql.elements.Case) -> list[Any]:
    branches = [r for _, r in case.whens]
    if case.else_ is not None:
        branches.append(case.else_)
    return [b for b in branches if not isinstance(b, sa.sql.elements.Null)]


def _is_bool_expr(expr: Any) -> bool:  # noqa: PLR0911
    if isinstance(expr, BindParameter):
        return isinstance(expr.value, bool)
    if isinstance(
        expr,
        (
            sa.sql.elements.True_,
            sa.sql.elements.False_,
            sa.sql.elements.BooleanClauseList,
            sa.sql.elements.BinaryExpression,
        ),
    ):
        return (
            not isinstance(expr, sa.sql.elements.BinaryExpression)
            or expr.operator in _BOOL_CMP_OPS
        )
    if isinstance(expr, sa.sql.elements.ExpressionClauseList):
        return expr.operator in _BOOL_CMP_OPS
    if isinstance(expr, (sa.sql.elements.Grouping, sa.sql.elements.Label)):
        return _is_bool_expr(expr.element)
    if isinstance(expr, UnaryExpression):
        return (
            expr.operator is _OPS.is_false
            or expr.modifier is _OPS.is_false
            or (expr.operator is not _OPS.neg and _is_bool_expr(expr.element))
        )
    if isinstance(expr, sa.sql.elements.Case):
        non_null = _case_branches(expr)
        return bool(non_null) and all(_is_bool_expr(b) for b in non_null)
    return _is_type(getattr(expr, "type", None), Boolean, sa_types.Boolean)


def _is_int_expr(expr: Any) -> bool:  # noqa: PLR0911
    if isinstance(expr, BindParameter):
        return isinstance(expr.value, int) and not isinstance(expr.value, bool)
    if isinstance(expr, sa.sql.elements.BinaryExpression):
        return (
            expr.operator in _INT_ARITH_OPS
            and (_is_int_expr(expr.left) or _is_bool_expr(expr.left))
            and (_is_int_expr(expr.right) or _is_bool_expr(expr.right))
            and not _is_float_expr(expr.left)
            and not _is_float_expr(expr.right)
        )
    if isinstance(expr, sa.sql.elements.ExpressionClauseList):
        return (
            expr.operator in _INT_ARITH_OPS
            and bool(expr.clauses)
            and all(_is_int_expr(c) or _is_bool_expr(c) for c in expr.clauses)
            and not any(_is_float_expr(c) for c in expr.clauses)
        )
    if isinstance(expr, (sa.sql.elements.Grouping, sa.sql.elements.Label)):
        return _is_int_expr(expr.element)
    if isinstance(expr, UnaryExpression):
        return expr.operator is _OPS.neg and (
            _is_int_expr(expr.element) or _is_bool_expr(expr.element)
        )
    if isinstance(expr, sa.sql.elements.Case):
        non_null = _case_branches(expr)
        return bool(non_null) and all(_is_int_expr(b) for b in non_null)
    return _is_type(getattr(expr, "type", None), Int, sa_types.Integer)


def _compile_int_float_cmp(int_sql: str, flt_sql: str, op: Any) -> str:
    """Exact comparison between a 64-bit integer and an IEEE-754 DOUBLE."""
    lo, hi = _INT_FLOAT_LO, _INT_FLOAT_HI
    if op in _DISTINCT_CMP_OPS:
        is_eq = op is _OPS.is_not_distinct_from
        both_null = "TRUE" if is_eq else "FALSE"
        mismatch = "FALSE" if is_eq else "TRUE"
        cmp_op = "=" if is_eq else "!="
        body = (
            f"WHEN __c.i IS NULL AND __c.f IS NULL THEN {both_null} "
            f"WHEN __c.i IS NULL OR __c.f IS NULL OR isnan(__c.f) "
            f"OR __c.f < {lo} OR __c.f >= {hi} OR trunc(__c.f) != __c.f "
            f"THEN {mismatch} "
            f"ELSE __c.i {cmp_op} CAST(__c.f AS HUGEINT)"
        )
    else:
        nan_res = "TRUE" if op is _OPS.ne else "FALSE"
        if op is _OPS.eq:
            rest = (
                f"WHEN __c.f < {lo} OR __c.f >= {hi} OR trunc(__c.f) != __c.f "
                "THEN FALSE ELSE __c.i = CAST(__c.f AS HUGEINT)"
            )
        elif op is _OPS.ne:
            rest = (
                f"WHEN __c.f < {lo} OR __c.f >= {hi} OR trunc(__c.f) != __c.f "
                "THEN TRUE ELSE __c.i != CAST(__c.f AS HUGEINT)"
            )
        elif op is _OPS.lt:
            rest = (
                f"WHEN __c.f >= {hi} THEN TRUE WHEN __c.f <= {lo} THEN FALSE "
                "ELSE __c.i < CAST(ceil(__c.f) AS HUGEINT)"
            )
        elif op is _OPS.le:
            rest = (
                f"WHEN __c.f >= {hi} THEN TRUE WHEN __c.f < {lo} THEN FALSE "
                "ELSE __c.i <= CAST(floor(__c.f) AS HUGEINT)"
            )
        elif op is _OPS.gt:
            rest = (
                f"WHEN __c.f < {lo} THEN TRUE WHEN __c.f >= {hi} THEN FALSE "
                "ELSE __c.i > CAST(floor(__c.f) AS HUGEINT)"
            )
        else:  # ge
            rest = (
                f"WHEN __c.f <= {lo} THEN TRUE WHEN __c.f >= {hi} THEN FALSE "
                "ELSE __c.i >= CAST(ceil(__c.f) AS HUGEINT)"
            )
        body = (
            f"WHEN __c.i IS NULL OR __c.f IS NULL THEN NULL "
            f"WHEN isnan(__c.f) THEN {nan_res} {rest}"
        )
    return (
        f"list_transform([{{i: CAST(({int_sql}) AS HUGEINT), "
        f"f: CAST(({flt_sql}) AS DOUBLE)}}], "
        f"lambda __c: CASE {body} END)[1]"
    )


_ORDER_BY_MODIFIERS = frozenset(
    (_OPS.desc_op, _OPS.asc_op, _OPS.nulls_first_op, _OPS.nulls_last_op)
)


class _NaNNullIf(sa.sql.elements.ColumnElement):
    inherit_cache = False
    type: Any = sa_types.Float()

    def __init__(self, element: Any) -> None:
        self.element = element


@compiles(_NaNNullIf, "duckdb")
def _compile_nan_nullif(element: _NaNNullIf, compiler: Any, **kw: Any) -> str:
    inner_kw = {**kw, "within_columns_clause": False}
    rendered = compiler.process(element.element, **inner_kw)
    # Cast suffix avoids `) ASC` matching `) AS` in SQL inspection tests.
    return f"nullif({rendered}, 'NaN'::DOUBLE)::DOUBLE"


class _OrderByBind(sa.sql.elements.ColumnElement):
    inherit_cache = False
    type: Any = sa_types.NullType()

    def __init__(self, element: Any) -> None:
        self.element = element


@compiles(_OrderByBind, "duckdb")
def _compile_order_by_bind(element: _OrderByBind, compiler: Any, **kw: Any) -> str:
    inner_kw = {**kw, "within_columns_clause": False}
    return f"(CASE WHEN TRUE THEN {compiler.process(element.element, **inner_kw)} END)"


def _iter_from_columns(from_clause: Any):
    if isinstance(from_clause, sa.sql.selectable.Join):
        yield from _iter_from_columns(from_clause.left)
        yield from _iter_from_columns(from_clause.right)
    elif (cols := getattr(from_clause, "c", None)) is not None:
        yield from cols


def _select_float_context(
    select: Any, from_clauses: Any = None, *, from_only: bool = False
) -> tuple[frozenset[str], dict[str, Any]]:
    """Return ``(float_names, shadowed_float_alias_exprs)`` visible in ``select``.

    When ``from_only=True`` (for ``OVER (ORDER BY ...)``), only ``FROM`` columns
    are considered because window ``ORDER BY`` resolves names against ``FROM``,
    not ``SELECT`` aliases.
    """
    from_floats: set[str] = set()
    from_non_floats: set[str] = set()
    sources = (
        from_clauses
        if from_clauses is not None
        else (
            *getattr(select, "_from_obj", ()),
            *getattr(select, "columns_clause_froms", ()),
        )
    )
    for source in sources:
        for c in _iter_from_columns(source):
            if _is_float_expr(c):
                from_floats.add(c.name)
            elif not isinstance(getattr(c, "type", None), sa_types.NullType):
                from_non_floats.add(c.name)
    from_fset = frozenset(from_floats)
    if from_only:
        return from_fset, {}
    float_names = set(from_floats)
    alias_exprs: dict[str, Any] = {}
    for name, c in getattr(select, "selected_columns", {}).items():
        target = c.element if isinstance(c, sa.sql.elements.Label) else c
        if _is_float_expr(target, from_fset):
            if name in from_non_floats or (
                name in from_floats
                and not isinstance(target, sa.sql.elements.ColumnClause)
            ):
                float_names.discard(name)
                alias_exprs[name] = target
            else:
                float_names.add(name)
        elif not isinstance(getattr(target, "type", None), sa_types.NullType):
            float_names.discard(name)
    return frozenset(float_names), alias_exprs


def _is_float_expr(  # noqa: PLR0911
    expr: Any, float_names: frozenset[str] = frozenset()
) -> bool:
    if (
        _is_type(getattr(expr, "type", None), Float, sa_types.Float)
        or (isinstance(expr, BindParameter) and isinstance(expr.value, float))
        or (
            isinstance(expr, sa.sql.functions.FunctionElement)
            and (expr.name or "").lower() in _FLOAT_FUNC_NAMES
        )
    ):
        return True
    if float_names:
        if (
            isinstance(expr, sa.sql.elements.ColumnClause)
            and expr.table is None
            and isinstance(getattr(expr, "type", None), sa_types.NullType)
            and expr.name in float_names
        ):
            return True
        if (
            isinstance(expr, sa.sql.elements._textual_label_reference)
            and isinstance(expr.element, str)
            and expr.element in float_names
        ):
            return True
    if isinstance(expr, sa.sql.elements.TypeCoerce):
        return _is_float_expr(expr.typed_expression, float_names)
    if isinstance(
        expr, (sa.sql.elements.Grouping, sa.sql.elements.Label, UnaryExpression)
    ):
        return _is_float_expr(expr.element, float_names)
    if isinstance(expr, sa.sql.elements.Case):
        return any(_is_float_expr(r, float_names) for _, r in expr.whens) or (
            expr.else_ is not None and _is_float_expr(expr.else_, float_names)
        )
    if isinstance(expr, sa.sql.elements.BinaryExpression):
        return expr.operator is _OPS.truediv or (
            expr.operator in _FLOAT_ARITH_OPS
            and (
                _is_float_expr(expr.left, float_names)
                or _is_float_expr(expr.right, float_names)
            )
        )
    if isinstance(expr, sa.sql.elements.ExpressionClauseList):
        return expr.operator is _OPS.truediv or (
            expr.operator in _FLOAT_ARITH_OPS
            and any(_is_float_expr(c, float_names) for c in expr.clauses)
        )
    return False


def _bare_name(elem: Any) -> str | None:
    if isinstance(elem, sa.sql.elements.TypeCoerce):
        return _bare_name(elem.typed_expression)
    if isinstance(elem, sa.sql.elements.ColumnClause) and elem.table is None:
        return elem.name
    if isinstance(elem, sa.sql.elements._textual_label_reference) and isinstance(
        elem.element, str
    ):
        return elem.element
    return None


def _inline_aggregates(select: Any, clauses: Any) -> list[Any]:
    """Return ``clauses`` with aggregate aliases inside expressions replaced by
    the aggregates themselves."""
    if not select._group_by_clauses:
        return list(clauses)
    aliases = {
        name: c.element
        for name, c in select.selected_columns.items()
        if isinstance(c, sa.sql.elements.Label)
        and not isinstance(c.element, sa.sql.elements.ColumnClause)
    }

    def inline(elem: Any) -> Any:
        if isinstance(elem, UnaryExpression) and elem.modifier in _ORDER_BY_MODIFIERS:
            return UnaryExpression(
                inline(elem.element), operator=elem.operator, modifier=elem.modifier
            )
        if _bare_name(elem) is not None or isinstance(
            elem, (sa.sql.elements.Label, sa.sql.elements._label_reference)
        ):
            return elem
        return sa.sql.visitors.replacement_traverse(
            elem, {}, lambda element, **_: aliases.get(_bare_name(element) or "")
        )

    return [inline(elem) for elem in clauses]


def _wrap_order_by_ast(  # noqa: PLR0911
    elem: Any,
    float_names: frozenset[str] = frozenset(),
    alias_exprs: dict[str, Any] | None = None,
) -> Any:
    if isinstance(elem, sa.sql.elements._label_reference):
        inner = _wrap_order_by_ast(elem.element, float_names, alias_exprs)
        return elem if inner is elem.element else inner
    if isinstance(elem, BindParameter):
        return _OrderByBind(elem)
    if isinstance(elem, UnaryExpression) and elem.modifier in _ORDER_BY_MODIFIERS:
        inner = _wrap_order_by_ast(elem.element, float_names, alias_exprs)
        if inner is elem.element:
            return elem
        return UnaryExpression(inner, operator=elem.operator, modifier=elem.modifier)
    if alias_exprs:
        if (name := _bare_name(elem)) is not None and name in alias_exprs:
            return _NaNNullIf(alias_exprs[name])
        if isinstance(elem, sa.sql.elements.Label) and elem.name in alias_exprs:
            return _NaNNullIf(elem.element)
    if _is_float_expr(elem, float_names):
        target = elem.element if isinstance(elem, sa.sql.elements.Label) else elem
        return _NaNNullIf(target)
    return elem


def sql_str_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def escape_glob_sql(path: str) -> str:
    """Escape DuckDB read_parquet glob metacharacters (*, ?, [) and SQL quotes."""
    return sql_str_literal(
        path.replace("[", "[[]").replace("*", "[*]").replace("?", "[?]")
    )


class DuckDBSQLCompiler(PGCompiler):
    def group_by_clause(self, select: Any, **kw: Any) -> str:
        if not (clauses := select._group_by_clauses):
            return ""
        # DuckDB treats repeated positional `?` bind params as distinct between
        # SELECT and GROUP BY, and resolves `GROUP BY x` against input columns
        # rather than computed SELECT aliases (`length(x) AS x`).
        labeled: list[tuple[int, sa.sql.elements.Label]] = []
        ordinal = 0
        for col in select._raw_columns:
            if isinstance(col, sa.sql.elements.Label):
                ordinal += 1
                labeled.append((ordinal, col))
            elif isinstance(col, sa.sql.selectable.FromClause):
                ordinal += len(col.columns)
            elif isinstance(col, sa.sql.elements.TextClause) or (
                isinstance(col, sa.sql.elements.ColumnClause) and col.name == "*"
            ):
                break
            else:
                ordinal += 1

        flat = [
            sub
            for c in clauses
            for sub in (
                c.clauses if isinstance(c, sa.sql.elements.ClauseList) else (c,)
            )
        ]
        rendered: list[str] = []
        for elem in flat:
            inner = elem.element if isinstance(elem, sa.sql.elements.Label) else elem
            pos = next(
                (
                    p
                    for p, lbl in labeled
                    if elem is lbl
                    or inner is lbl.element
                    or (
                        not isinstance(inner, sa.sql.elements.ColumnClause)
                        and inner.compare(lbl.element)
                    )
                ),
                None,
            )
            rendered.append(str(pos) if pos is not None else self.process(elem, **kw))
        return " GROUP BY " + ", ".join(rendered)

    def _current_from_float_names(self) -> frozenset[str]:
        for entry in reversed(self.stack):
            sel = entry.get("selectable")
            if isinstance(sel, sa.sql.selectable.Select):
                cs = entry.get("compile_state")
                names, _ = _select_float_context(
                    sel, getattr(cs, "froms", None), from_only=True
                )
                return names
        return frozenset()

    def _wrap_order_by_elem(
        self,
        elem: Any,
        kw: dict[str, Any],
        float_names: frozenset[str] = frozenset(),
        alias_exprs: dict[str, Any] | None = None,
    ) -> str:
        return self.process(_wrap_order_by_ast(elem, float_names, alias_exprs), **kw)

    def order_by_clause(self, select: Any, **kw: Any) -> str:
        # DuckDB rejects bare positional `?` bind parameters in ORDER BY and
        # sorts NaN above +Inf; normalize NaN to NULL for cross-dialect parity.
        if not (clauses := select._order_by_clauses):
            return ""
        cs = self.stack[-1].get("compile_state") if self.stack else None
        float_names, alias_exprs = _select_float_context(
            select, getattr(cs, "froms", None)
        )
        return " ORDER BY " + ", ".join(
            self._wrap_order_by_elem(elem, kw, float_names, alias_exprs)
            for elem in _inline_aggregates(select, clauses)
        )

    def visit_over(self, over: Any, **kwargs: Any) -> str:
        if over.order_by is not None and len(over.order_by):
            float_names = self._current_from_float_names()
            wrapped = tuple(
                _wrap_order_by_ast(c, float_names) for c in over.order_by.clauses
            )
            if any(
                w is not c for w, c in zip(wrapped, over.order_by.clauses, strict=True)
            ):
                over = over._clone()
                over.order_by = sa.sql.elements.ClauseList(*wrapped)
        return super().visit_over(over, **kwargs)

    def visit_unary(
        self,
        unary: Any,
        add_to_result_map: Any = None,
        result_map_targets: Any = (),
        **kw: Any,
    ) -> str:
        if unary.operator is _OPS.neg and _is_bool_expr(unary.element):
            inner_kw = {**kw, "within_columns_clause": False}
            return f"(-CAST(({self.process(unary.element, **inner_kw)}) AS BIGINT))"
        return super().visit_unary(
            unary,
            add_to_result_map=add_to_result_map,
            result_map_targets=result_map_targets,
            **kw,
        )

    def visit_function(
        self, func: Any, add_to_result_map: Any = None, **kwargs: Any
    ) -> str:
        name = (func.name or "").lower()
        clauses = func.clauses.clauses
        if name == "divide" and len(clauses) == 2:
            kw = {**kwargs, "within_columns_clause": False}
            a, b = (
                str(c.value)
                if _is_non_null_finite_literal(c)
                else self.process(c, **kw)
                for c in clauses
            )
            return f"(CAST({a} AS DOUBLE) / CAST({b} AS DOUBLE))"
        if name in ("max", "min") and len(clauses) == 1 and _is_float_expr(clauses[0]):
            kw = {**kwargs, "within_columns_clause": False}
            arg = self.process(clauses[0], **kw)
            return f"{name}(nullif({arg}, 'NaN'::DOUBLE))"
        if name == "avg" and len(clauses) == 1 and _is_bool_expr(clauses[0]):
            kw = {**kwargs, "within_columns_clause": False}
            arg = self.process(clauses[0], **kw)
            return f"avg(CAST(({arg}) AS BIGINT))"
        if name == "random" and not clauses:
            return RAND_INT_SQL
        return super().visit_function(
            func, add_to_result_map=add_to_result_map, **kwargs
        )

    def _guard_nan(
        self,
        base: str,
        exprs: tuple[Any, ...],
        kw: dict[str, Any],
        *,
        is_negated: bool,
    ) -> str:
        operands = tuple((e, _is_float_expr(e)) for e in exprs)
        if not any(f for _, f in operands):
            return base
        inner_kw = {**kw, "within_columns_clause": False}
        checked = [
            (side, f"isnan({self.process(side, **inner_kw)})")
            for side, is_flt in operands
            if is_flt and not _is_non_null_finite_literal(side)
        ]
        if not checked:
            return base
        checks = [c for _, c in checked]
        expr = (
            f"({base} OR {' OR '.join(checks)})"
            if is_negated
            else f"({base} AND {' AND '.join(f'NOT {c}' for c in checks)})"
        )
        if len(checked) == 1 and all(
            _is_non_null_finite_literal(side)
            for side, _ in operands
            if side is not checked[0][0]
        ):
            return expr
        nulls = [
            f"({self.process(side, **inner_kw)}) IS NULL"
            for side, _ in operands
            if not (isinstance(side, BindParameter) and side.value is not None)
        ]
        return (
            f"(CASE WHEN {' OR '.join(nulls)} THEN NULL ELSE {expr} END)"
            if nulls
            else expr
        )

    def _maybe_int_float_cmp(
        self, left: Any, right: Any, op: Any, kw: dict[str, Any]
    ) -> str | None:
        l_int, l_flt = _is_int_expr(left), _is_float_expr(left)
        r_int, r_flt = _is_int_expr(right), _is_float_expr(right)
        inner_kw = {**kw, "within_columns_clause": False}
        if l_int and r_flt:
            return _compile_int_float_cmp(
                self.process(left, **inner_kw), self.process(right, **inner_kw), op
            )
        if l_flt and r_int:
            return _compile_int_float_cmp(
                self.process(right, **inner_kw),
                self.process(left, **inner_kw),
                _SWAP_CMP_OP.get(op, op),
            )
        return None

    def _arith_operand(self, expr: Any, inner_kw: dict[str, Any]) -> str:
        rendered = self.process(expr, **inner_kw)
        return f"CAST(({rendered}) AS BIGINT)" if _is_bool_expr(expr) else rendered

    def visit_expression_clauselist(self, clauselist: Any, **kw: Any) -> str:
        op = getattr(clauselist, "operator", None)
        if op in _BOOL_ARITH_OPS and any(_is_bool_expr(c) for c in clauselist.clauses):
            inner_kw = {**kw, "within_columns_clause": False}
            sep = f" {_ARITH_OP_SQL[op]} "
            return (
                "("
                + sep.join(
                    f"({self._arith_operand(c, inner_kw)})" for c in clauselist.clauses
                )
                + ")"
            )
        return super().visit_expression_clauselist(clauselist, **kw)

    def visit_binary(
        self,
        binary: Any,
        override_operator: Any = None,
        eager_grouping: Any = False,
        from_linter: Any = None,
        lateral_from_linter: Any = None,
        **kw: Any,
    ) -> str:
        op = override_operator or binary.operator
        if op in _BOOL_ARITH_OPS and (
            _is_bool_expr(binary.left) or _is_bool_expr(binary.right)
        ):
            inner_kw = {**kw, "within_columns_clause": False}
            left = self._arith_operand(binary.left, inner_kw)
            right = self._arith_operand(binary.right, inner_kw)
            return f"(({left}) {_ARITH_OP_SQL[op]} ({right}))"
        if op in (_OPS.eq, _OPS.ne):
            left_el = (
                binary.left.element
                if isinstance(binary.left, sa.sql.elements.Grouping)
                else binary.left
            )
            right_el = (
                binary.right.element
                if isinstance(binary.right, sa.sql.elements.Grouping)
                else binary.right
            )
            if (
                isinstance(left_el, sa.sql.elements.Tuple)
                and isinstance(right_el, sa.sql.elements.Tuple)
                and len(left_el.clauses) == len(right_el.clauses)
                and len(left_el.clauses) > 0
            ):
                comb = sa.and_ if op is _OPS.eq else sa.or_
                expanded = comb(
                    *(
                        sa.sql.elements.BinaryExpression(
                            l_el, r_el, op, type_=sa_types.Boolean()
                        )
                        for l_el, r_el in zip(
                            left_el.clauses, right_el.clauses, strict=True
                        )
                    )
                )
                inner_kw = {**kw, "within_columns_clause": False}
                return f"({self.process(expanded, **inner_kw)})"
        if op in _FLOAT_CMP_OPS or op in _DISTINCT_CMP_OPS:
            exact = self._maybe_int_float_cmp(binary.left, binary.right, op, kw)
            if exact is not None:
                return exact
        base = super().visit_binary(
            binary,
            override_operator=override_operator,
            eager_grouping=eager_grouping,
            from_linter=from_linter,
            lateral_from_linter=lateral_from_linter,
            **kw,
        )
        if op in _FLOAT_CMP_OPS:
            return self._guard_nan(
                base, (binary.left, binary.right), kw, is_negated=op is _OPS.ne
            )
        return base

    def _compile_between(self, binary: Any, **kw: Any) -> str:
        clauses = getattr(binary.right, "clauses", None)
        if (
            clauses is not None
            and len(clauses) == 2
            and not binary.modifiers.get("symmetric")
            and any(_is_float_expr(e) for e in (binary.left, *clauses))
        ):
            inner_kw = {**kw, "within_columns_clause": False}
            ge = self._maybe_int_float_cmp(binary.left, clauses[0], _OPS.ge, kw)
            if ge is None:
                left_sql = self.process(binary.left, **inner_kw)
                low_sql = self.process(clauses[0], **inner_kw)
                ge = self._guard_nan(
                    f"({left_sql} >= {low_sql})",
                    (binary.left, clauses[0]),
                    kw,
                    is_negated=False,
                )
            le = self._maybe_int_float_cmp(binary.left, clauses[1], _OPS.le, kw)
            if le is None:
                left_sql = self.process(binary.left, **inner_kw)
                high_sql = self.process(clauses[1], **inner_kw)
                le = self._guard_nan(
                    f"({left_sql} <= {high_sql})",
                    (binary.left, clauses[1]),
                    kw,
                    is_negated=False,
                )
            return f"({ge} AND {le})"
        base = super().visit_between_op_binary(binary, _OPS.between_op, **kw)
        if clauses is not None:
            return self._guard_nan(base, (binary.left, *clauses), kw, is_negated=False)
        return base

    def visit_between_op_binary(self, binary: Any, operator: Any, **kw: Any) -> str:
        return self._compile_between(binary, **kw)

    def visit_mod_binary(self, binary: Any, operator: Any, **kw: Any) -> str:
        inner_kw = {**kw, "within_columns_clause": False}
        left = self._arith_operand(binary.left, inner_kw)
        right = self._arith_operand(binary.right, inner_kw)
        if not _is_float_expr(binary.left) and not _is_float_expr(binary.right):
            return f"(({left}) % nullif(({right}), 0))"
        return f"(({left}) % ({right}))"

    def visit_floordiv_binary(self, binary: Any, operator: Any, **kw: Any) -> str:
        inner_kw = {**kw, "within_columns_clause": False}
        left = self._arith_operand(binary.left, inner_kw)
        right = self._arith_operand(binary.right, inner_kw)
        if not _is_float_expr(binary.left) and not _is_float_expr(binary.right):
            return f"(({left}) // nullif(({right}), 0))"
        return f"trunc(CAST({left} AS DOUBLE) / CAST({right} AS DOUBLE))"

    def visit_not_between_op_binary(self, binary: Any, operator: Any, **kw: Any) -> str:
        return f"(NOT ({self._compile_between(binary, **kw)}))"

    def _compile_glob(self, element: Any, **kw: Any) -> str:
        inner_kw = {**kw, "within_columns_clause": False}
        left = self.process(element.left, **inner_kw)
        right_type = getattr(element.right, "type", None)
        if (
            isinstance(element.right, BindParameter)
            and (element.right.unique or element.right.literal_execute)
            and (right_type is None or right_type.bind_processor(self.dialect) is None)
        ):
            pattern = element.right.value
            if isinstance(pattern, str):
                left_type = getattr(element.left, "type", None)
                is_str_left = (
                    left_type is None
                    or isinstance(left_type, sa_types.NullType)
                    or _is_type(left_type, String, sa_types.String)
                )
                if is_str_left and "?" not in pattern and "[" not in pattern:
                    core = pattern.strip("*")
                    if "*" not in core:
                        lit = sql_str_literal(core)
                        fn = {
                            (True, True): "contains",
                            (False, True): "starts_with",
                            (True, False): "ends_with",
                        }.get((pattern.startswith("*"), pattern.endswith("*")))
                        return f"{fn}({left}, {lit})" if fn else f"({left} = {lit})"
                if any(c in pattern for c in "[\\?"):
                    from datachain.lib.listing import _glob_parts

                    parts = _glob_parts(pattern)
                    if parts is None:
                        return f"(CASE WHEN ({left}) IS NULL THEN NULL ELSE FALSE END)"
                    return (
                        f"regexp_full_match({left}, "
                        f"{sql_str_literal('(?s)' + '.*'.join(parts))})"
                    )
        return f"({left} GLOB {self.process(element.right, **inner_kw)})"

    def visit_custom_op_binary(self, element: Any, operator: Any, **kw: Any) -> str:
        op = (getattr(operator, "opstring", "") or "").upper()
        if op == "REGEXP":
            return self.visit_regexp_match_op_binary(element, operator, **kw)
        if op == "GLOB":
            return self._compile_glob(element, **kw)
        return super().visit_custom_op_binary(element, operator, **kw)

    def visit_regexp_match_op_binary(
        self, binary: Any, operator: Any, **kw: Any
    ) -> str:
        return (
            f"regexp_matches({self.process(binary.left, **kw)}, "
            f"{self.process(binary.right, **kw)})"
        )

    def visit_not_regexp_match_op_binary(
        self, binary: Any, operator: Any, **kw: Any
    ) -> str:
        return f"NOT ({self.visit_regexp_match_op_binary(binary, operator, **kw)})"


class DuckDBIdentifierPreparer(PGIdentifierPreparer):
    reserved_words = PGIdentifierPreparer.reserved_words | _DUCKDB_EXTRA_RESERVED_WORDS


class DuckDBTypeCompiler(PGTypeCompiler):
    def visit_ENUM(  # noqa: N802
        self, type_: Any, identifier_preparer: Any = None, **kw: Any
    ) -> str:
        return "VARCHAR"


class DuckDBDialect(PGDialect):
    name = driver = "duckdb"
    default_paramstyle = "qmark"
    statement_compiler = DuckDBSQLCompiler
    type_compiler_cls = DuckDBTypeCompiler
    preparer = DuckDBIdentifierPreparer
    max_identifier_length = max_index_name_length = 65535
    supports_statement_cache = False
    supports_native_boolean = True
    supports_native_uuid = False
    _backslash_escapes = False
    div_is_floordiv = False
    colspecs = {  # noqa: RUF012
        k: v for k, v in PGDialect.colspecs.items() if k is not sa_types.Uuid
    }


duckdb_dialect = DuckDBDialect(paramstyle="qmark")
setup_is_complete: bool = False


def _proc(compiler: Any, expr: Any, kwargs: dict[str, Any]) -> str:
    return compiler.process(expr, **{**kwargs, "within_columns_clause": False})


def _tpl(template: str):
    """Build a compiler for fixed-arity SQL templates using positional `{0}`, `{1}`."""

    def _compile(element: Any, compiler: Any, **kwargs: Any) -> str:
        return template.format(
            *(_proc(compiler, c, kwargs) for c in element.clauses.clauses)
        )

    return _compile


def _unsigned_hash_to_signed_int64(h: str) -> str:
    return (
        f"CAST(CASE WHEN ({h}) >= CAST({_UINT64_SIGN_BIT} AS UBIGINT) "
        f"THEN CAST(({h}) AS HUGEINT) - CAST({_UINT64_MOD} AS HUGEINT) "
        f"ELSE CAST(({h}) AS HUGEINT) END AS BIGINT)"
    )


def _bitmix64_sql(
    x: str,
    *,
    init_expr: str,
    shifts: tuple[int, int, int],
    muls: tuple[int, int],
    final_expr: str,
) -> str:
    s1, s2, s3 = shifts
    m1, m2 = muls
    u = (
        f"CAST(CASE WHEN __dc_bm_x < 0 "
        f"THEN CAST(__dc_bm_x AS HUGEINT) + CAST({_UINT64_MOD} AS HUGEINT) "
        f"ELSE CAST(__dc_bm_x AS HUGEINT) END AS UBIGINT)"
    )
    steps = [
        f"xor(__dc_bm_v, __dc_bm_v >> {s1})",
        (
            f"CAST((CAST(__dc_bm_v AS UHUGEINT) * CAST({m1} AS UHUGEINT)) "
            f"& CAST({_UINT64_MASK} AS UHUGEINT) AS UBIGINT)"
        ),
        f"xor(__dc_bm_v, __dc_bm_v >> {s2})",
        (
            f"CAST((CAST(__dc_bm_v AS UHUGEINT) * CAST({m2} AS UHUGEINT)) "
            f"& CAST({_UINT64_MASK} AS UHUGEINT) AS UBIGINT)"
        ),
        final_expr.format(v=f"xor(__dc_bm_v, __dc_bm_v >> {s3})"),
    ]
    expr = (
        f"list_transform([CAST(({x}) AS BIGINT)], "
        f"lambda __dc_bm_x: {init_expr.format(u=u)})"
    )
    for step in steps:
        expr = f"list_transform({expr}, lambda __dc_bm_v: {step})"
    return f"{expr}[1]"


def _path_as_str(element: Any, compiler: Any, kwargs: dict[str, Any]) -> str:
    raw = element.clauses.clauses[0]
    val = _proc(compiler, raw, kwargs)
    if _is_binary(getattr(raw, "type", None)):
        return f"decode({val})"
    return f"CAST({val} AS VARCHAR)"


def compile_path_file_stem(element: Any, compiler: Any, **kwargs: Any) -> str:
    p = _path_as_str(element, compiler, kwargs)
    return f"rtrim(parse_filename({p}, true, 'forward_slash'), '.')"


def compile_path_file_ext(element: Any, compiler: Any, **kwargs: Any) -> str:
    p = _path_as_str(element, compiler, kwargs)
    return (
        f"regexp_extract(parse_filename({p}, false, 'forward_slash'), "
        r"'\.([^.]*$)', 1)"
    )


def compile_array_contains(element: Any, compiler: Any, **kwargs: Any) -> str:
    clauses = element.clauses.clauses
    arr, elem_c = _proc(compiler, clauses[0], kwargs), clauses[1]
    is_json = (
        len(clauses) >= 3
        and isinstance(clauses[2], BindParameter)
        and bool(clauses[2].value)
    )
    if isinstance(elem_c, BindParameter):
        if elem_c.value is None:
            res = (
                f"(CASE WHEN ({arr}) IS NULL THEN NULL "
                f"ELSE (coalesce(list_aggregate({arr}, 'count'), 0) < len({arr})) END)"
            )
        elif isinstance(elem_c.value, float) and math.isnan(elem_c.value):
            res = f"(CASE WHEN ({arr}) IS NULL THEN NULL ELSE FALSE END)"
        else:
            res = None
    else:
        res = None
    if res is None:
        elem = _proc(compiler, elem_c, kwargs)
        if (
            is_json
            and isinstance(elem_c, BindParameter)
            and isinstance(elem_c.value, dict)
        ):
            elem = f"CAST({elem} AS VARCHAR)"
        nan_guard = f"WHEN isnan({elem}) THEN FALSE " if _is_float_expr(elem_c) else ""
        res = (
            f"(CASE WHEN ({arr}) IS NULL THEN NULL "
            f"WHEN ({elem}) IS NULL THEN "
            f"(coalesce(list_aggregate({arr}, 'count'), 0) < len({arr})) "
            f"{nan_guard}ELSE list_contains({arr}, {elem}) END)"
        )
    if _is_type(getattr(element, "type", None), Int, sa_types.Integer):
        return f"CAST({res} AS BIGINT)"
    return res


def compile_array_slice(element: Any, compiler: Any, **kwargs: Any) -> str:
    clauses = element.clauses.clauses
    arr, off = _proc(compiler, clauses[0], kwargs), _proc(compiler, clauses[1], kwargs)
    # Clamp start to [0, len(a)] so __s0 + 1 / __s0 + l never overflow INT64_MAX.
    s0_expr = (
        "least(len(__s.a), CASE WHEN __s.o >= 0 THEN __s.o "
        "WHEN __s.o <= -len(__s.a) THEN 0 ELSE len(__s.a) + __s.o END)"
    )
    if len(clauses) == 2:
        return (
            f"list_transform([{{a: ({arr}), o: CAST(({off}) AS BIGINT)}}], "
            "lambda __s: CASE "
            "WHEN __s.a IS NULL OR __s.o IS NULL THEN NULL "
            f"ELSE list_slice(__s.a, ({s0_expr}) + 1, len(__s.a)) END)[1]"
        )
    ln = _proc(compiler, clauses[2], kwargs)
    return (
        f"list_transform([{{a: ({arr}), o: CAST(({off}) AS BIGINT), "
        f"l: CAST(({ln}) AS BIGINT)}}], "
        "lambda __s: CASE "
        "WHEN __s.a IS NULL OR __s.o IS NULL OR __s.l IS NULL THEN NULL "
        "WHEN __s.l = 0 THEN list_slice(__s.a, 1, 0) "
        f"ELSE list_transform([{s0_expr}], lambda __s0: CASE "
        "WHEN __s.l < 0 THEN CASE "
        "WHEN __s.l <= -len(__s.a) OR len(__s.a) + __s.l <= __s0 "
        "THEN list_slice(__s.a, 1, 0) "
        "ELSE list_slice(__s.a, __s0 + 1, len(__s.a) + __s.l) END "
        "ELSE list_slice(__s.a, __s0 + 1, "
        "__s0 + least(len(__s.a) - __s0, __s.l)) END)[1] END)[1]"
    )


def compile_array_get_element(element: Any, compiler: Any, **kwargs: Any) -> str:
    arr, idx = (_proc(compiler, c, kwargs) for c in element.clauses.clauses)
    return (
        f"list_transform([{{a: ({arr}), i: CAST(({idx}) AS BIGINT)}}], "
        "lambda __e: CASE "
        "WHEN __e.a IS NULL OR __e.i IS NULL THEN NULL "
        "WHEN __e.i >= 0 THEN CASE WHEN __e.i < len(__e.a) "
        "THEN list_extract(__e.a, __e.i + 1) END "
        "ELSE list_extract(__e.a, __e.i) END)[1]"
    )


def _compile_vector_distance(
    element: Any, compiler: Any, kwargs: dict[str, Any], fn: str, *, clamp: bool = False
) -> str:
    a, b = (_proc(compiler, c, kwargs) for c in element.clauses.clauses)
    ad, bd = f"CAST(({a}) AS DOUBLE[])", f"CAST(({b}) AS DOUBLE[])"
    guards = [
        "__v.a IS NULL",
        "__v.b IS NULL",
        "len(__v.a) = 0",
        "len(__v.a) != len(__v.b)",
        "list_aggregate(__v.a, 'count') != len(__v.a)",
        "list_aggregate(__v.b, 'count') != len(__v.b)",
    ]
    if clamp:
        ma = "list_max(list_transform(__v.a, lambda __x: abs(__x)))"
        mb = "list_max(list_transform(__v.b, lambda __x: abs(__x)))"
        c_guard = " OR ".join(
            [
                *guards,
                "NOT (__m.ma > 0 AND isfinite(__m.ma))",
                "NOT (__m.mb > 0 AND isfinite(__m.mb))",
            ]
        )
        sa_ = (
            f"CASE WHEN {c_guard} THEN CAST(NULL AS DOUBLE[]) "
            "ELSE list_transform(__v.a, lambda __x: __x / __m.ma) END"
        )
        sb_ = (
            f"CASE WHEN {c_guard} THEN CAST(NULL AS DOUBLE[]) "
            "ELSE list_transform(__v.b, lambda __x: __x / __m.mb) END"
        )
        return (
            f"list_transform([{{a: {ad}, b: {bd}}}], lambda __v: "
            f"list_transform([{{ma: {ma}, mb: {mb}}}], lambda __m: "
            f"list_transform([{fn}({sa_}, {sb_})], "
            "lambda __d: CASE WHEN isfinite(__d) "
            "THEN least(2.0, greatest(0.0, __d)) END)[1])[1])[1]"
        )
    guard = " OR ".join(guards)
    sa_ = (
        f"CASE WHEN {guard} THEN CAST(NULL AS DOUBLE[]) "
        "ELSE list_filter(__v.a, lambda __x: __x IS NOT NULL) END"
    )
    sb_ = (
        f"CASE WHEN {guard} THEN CAST(NULL AS DOUBLE[]) "
        "ELSE list_filter(__v.b, lambda __x: __x IS NOT NULL) END"
    )
    return (
        f"list_transform([{{a: {ad}, b: {bd}}}], lambda __v: "
        f"list_transform([{fn}({sa_}, {sb_})], "
        "lambda __d: CASE WHEN isfinite(__d) THEN __d END)[1])[1]"
    )


def compile_cosine_distance(element: Any, compiler: Any, **kwargs: Any) -> str:
    return _compile_vector_distance(
        element, compiler, kwargs, "list_cosine_distance", clamp=True
    )


def compile_euclidean_distance(element: Any, compiler: Any, **kwargs: Any) -> str:
    return _compile_vector_distance(element, compiler, kwargs, "list_distance")


def compile_string_split(element: Any, compiler: Any, **kwargs: Any) -> str:
    clauses = element.clauses.clauses
    s, sep = _proc(compiler, clauses[0], kwargs), _proc(compiler, clauses[1], kwargs)
    parts = f"string_split({s}, {sep})"
    if len(clauses) == 2:
        return parts
    lim = _proc(compiler, clauses[2], kwargs)
    return (
        f"(CASE WHEN ({s}) IS NULL OR ({sep}) IS NULL OR ({lim}) IS NULL THEN NULL "
        f"WHEN ({lim}) < 0 OR len({parts}) <= ({lim}) + 1 THEN {parts} "
        f"ELSE list_append(list_slice({parts}, 1, ({lim})), "
        f"array_to_string(list_slice({parts}, ({lim}) + 1, len({parts})), {sep})) END)"
    )


def compile_extremum(element: Any, compiler: Any, **kwargs: Any) -> str:
    fn = "greatest" if isinstance(element, conditional.greatest) else "least"
    args = element.clauses.clauses
    if not args:
        raise TypeError(f"conditional.{fn} requires at least 1 argument (0 found)")
    if len(args) == 1:
        return _proc(compiler, args[0], kwargs)
    r = [_proc(compiler, a, kwargs) for a in args]
    nulls = " OR ".join(f"({a}) IS NULL" for a in r)
    return f"(CASE WHEN {nulls} THEN NULL ELSE {fn}({', '.join(r)}) END)"


def compile_group_concat(element: Any, compiler: Any, **kwargs: Any) -> str:
    c = element.clauses.clauses
    sep = _proc(compiler, c[1], kwargs) if len(c) > 1 else "','"
    return f"string_agg({_proc(compiler, c[0], kwargs)}, {sep})"


def _coalesce_collection(expr: str, vt: Any) -> str:
    if isinstance(vt, Array):
        return f"coalesce({expr}, [])"
    if isinstance(vt, JSON):
        return f"coalesce({expr}, '{{}}'::JSON)"
    return expr


def compile_any_value_if(element: Any, compiler: Any, **kwargs: Any) -> str:
    val, cond = element.clauses.clauses
    expr = (
        f"any_value(CASE WHEN {_proc(compiler, cond, kwargs)} "
        f"THEN {_proc(compiler, val, kwargs)} ELSE NULL END)"
    )
    return _coalesce_collection(expr, getattr(val, "type", None))


def compile_arg_extremum(element: Any, compiler: Any, **kwargs: Any) -> str:
    clauses = element.clauses.clauses
    if len(clauses) not in (2, 3):
        raise CompileError(
            f"{element.name} requires 2 or 3 arguments ({len(clauses)} found)"
        )

    def valid(expr: Any) -> str:
        s = _proc(compiler, expr, kwargs)
        if _is_float_expr(expr):
            return f"(({s}) IS NOT NULL AND NOT isnan({s}))"
        return f"(({s}) IS NOT NULL)"

    is_max = isinstance(element, aggregate.arg_max)
    fn = "arg_max" if is_max else "arg_min"
    val, order = clauses[0], clauses[1]
    val_sql, order_sql = _proc(compiler, val, kwargs), _proc(compiler, order, kwargs)
    if len(clauses) == 3:
        tb = clauses[2]
        tb_sql, tb_v = _proc(compiler, tb, kwargs), valid(tb)
        flags = "1 ELSE 0" if is_max else "0 ELSE 1"
        order_key = (
            f"{{'o': {order_sql}, 'f': CASE WHEN {tb_v} THEN {flags} END, "
            f"'t': CASE WHEN {tb_v} THEN {tb_sql} ELSE NULL END}}"
        )
    else:
        order_key = order_sql
    winner = f"({fn}({{'v': {val_sql}}}, {order_key}) FILTER (WHERE {valid(order)})).v"
    return _coalesce_collection(winner, getattr(val, "type", None))


def compile_stddev(element: Any, compiler: Any, **kwargs: Any) -> str:
    clauses = element.clauses.clauses
    if len(clauses) != 1:
        raise CompileError(
            f"{element.name} requires exactly 1 argument ({len(clauses)} found)"
        )
    fn = "stddev_samp" if isinstance(element, aggregate.stddev_samp) else "stddev_pop"
    x = f"CAST({_proc(compiler, clauses[0], kwargs)} AS DOUBLE)"
    agg = f"{fn}({x}) FILTER (WHERE isfinite({x}))"
    return (
        f"(CASE WHEN count(*) FILTER (WHERE NOT isfinite({x})) > 0 THEN NULL "
        f"WHEN isfinite({agg}) THEN {agg} END)"
    )


def compile_int_hash_64(element: Any, compiler: Any, **kwargs: Any) -> str:
    x = _proc(compiler, element.clauses.clauses[0], kwargs)
    mixed = _bitmix64_sql(
        x,
        init_expr=f"xor({{u}}, CAST({0x4CF2D2BAAE6DA887} AS UBIGINT))",
        shifts=(33, 33, 33),
        muls=(0xFF51AFD7ED558CCD, 0xC4CEB9FE1A85EC53),
        final_expr=_unsigned_hash_to_signed_int64("{v}"),
    )
    return f"(CASE WHEN ({x}) IS NULL THEN NULL ELSE {mixed} END)"


def compile_derive_sys_rand(element: Any, compiler: Any, **kwargs: Any) -> str:
    x = _proc(compiler, element.clauses.clauses[0], kwargs)
    return _bitmix64_sql(
        x,
        init_expr=(
            f"CAST((CAST({{u}} AS UHUGEINT) + CAST(11400714819323198485 AS UHUGEINT)) "
            f"& CAST({_UINT64_MASK} AS UHUGEINT) AS UBIGINT)"
        ),
        shifts=(30, 27, 31),
        muls=(13787848793156543929, 10723151780598845931),
        final_expr=f"CAST(({{v}}) & CAST({MAX_RAND_INT} AS UBIGINT) AS BIGINT)",
    )


def compile_string_hash(element: Any, compiler: Any, **kwargs: Any) -> str:
    r = [_proc(compiler, c, kwargs) for c in element.clauses.clauses]
    if not r:
        raise CompileError("string_hash requires at least 1 argument")
    joined = (
        f"CAST({r[0]} AS VARCHAR)"
        if len(r) == 1
        else f"concat_ws('|', {', '.join(f'CAST({a} AS VARCHAR)' for a in r)})"
    )
    nulls = " OR ".join(f"({a}) IS NULL" for a in r)
    h = _unsigned_hash_to_signed_int64(f"hash({joined})")
    return f"(CASE WHEN {nulls} THEN NULL ELSE {h} END)"


def compile_cast(element: Any, compiler: Any, **kwargs: Any) -> str:
    src_t = getattr(element.clause, "type", None)
    if isinstance(element.type, DCDateTime):
        validate_datetime_cast_input_type(element.clause.type)
        inner = _proc(compiler, element.clause, kwargs)
        if _is_binary(src_t):
            inner = f"decode({inner})"
        return f"CAST({inner} AS TIMESTAMPTZ)"
    is_dst_bin, is_src_bin = _is_binary(element.type), _is_binary(src_t)
    if is_dst_bin and _is_type(src_t, String, sa_types.String):
        return f"encode({_proc(compiler, element.clause, kwargs)})"
    if _is_type(element.type, String, sa_types.String) and is_src_bin:
        return f"decode({_proc(compiler, element.clause, kwargs)})"
    if (
        _is_type(element.type, Int, sa_types.Integer)
        and not _is_type(src_t, Int, sa_types.Integer)
        and not isinstance(element.clause, sa.sql.elements.Null)
        and (_is_float_expr(element.clause) or isinstance(src_t, sa_types.Numeric))
    ):
        inner = _proc(compiler, element.clause, kwargs)
        target = compiler.dialect.type_compiler_instance.process(element.type)
        return (
            f"list_transform([({inner})], lambda __dc_f: "
            f"CASE WHEN isfinite(CAST(__dc_f AS DOUBLE)) "
            f"THEN TRY_CAST(trunc(__dc_f) AS {target}) END)[1]"
        )
    return compiler.visit_cast(element, **kwargs)


def compile_datetime_to_string(element: Any, compiler: Any, **kwargs: Any) -> str:
    val = _proc(compiler, element.clauses.clauses[0], kwargs)
    s = f"strftime(CAST({val} AS TIMESTAMP), '%Y-%m-%d %H:%M:%S.%f')"
    return (
        f"(CASE WHEN right({s}, 7) = '.000000' "
        f"THEN left({s}, length({s}) - 7) ELSE {s} END)"
    )


def _json_ptr(parts: tuple[str | int, ...]) -> str:
    if not parts:
        return "$"
    return "".join(
        f"/{p}" if isinstance(p, int) else f"/{p.replace('~', '~0').replace('/', '~1')}"
        for p in parts
    )


def compile_json_extract(
    element: sql_json.json_extract, compiler: Any, **kwargs: Any
) -> str:
    if element.result_type not in (str, int, float, bool):
        raise CompileError(
            f"Unsupported json_extract result_type: {element.result_type!r}"
        )
    col_sql = _proc(compiler, element.clauses.clauses[0], kwargs)
    doc, path = "__dc_j", sql_str_literal(_json_ptr(element.path_parts))
    guards = [
        f"{doc} IS NOT NULL",
        f"json_valid({doc})",
        *(
            f"json_type({doc}, {sql_str_literal(_json_ptr(element.path_parts[:i]))}) "
            f"= '{'ARRAY' if isinstance(p, int) else 'OBJECT'}'"
            for i, p in enumerate(element.path_parts)
        ),
    ]
    jtype = f"json_type({doc}, {path})"
    if element.result_type is str:
        guards.append(f"{jtype} = 'VARCHAR'")
        body = f"json_extract_string({doc}, {path})"
    elif element.result_type is bool:
        guards.append(f"{jtype} = 'BOOLEAN'")
        body = f"CAST(json_extract({doc}, {path}) AS BOOLEAN)"
    elif element.result_type is int:
        guards.append(f"{jtype} IN ('BIGINT', 'UBIGINT')")
        body = f"TRY_CAST(json_extract({doc}, {path}) AS BIGINT)"
    else:
        guards.append(f"{jtype} IN ('BIGINT', 'UBIGINT', 'DOUBLE')")
        v = f"TRY_CAST(json_extract({doc}, {path}) AS DOUBLE)"
        body = f"CASE WHEN isfinite({v}) THEN {v} ELSE NULL END"
    return (
        f"list_transform([CAST(({col_sql}) AS VARCHAR)], lambda {doc}: "
        f"CASE WHEN {' AND '.join(guards)} THEN ({body}) ELSE NULL END)[1]"
    )


def compile_byte_hamming_distance(element: Any, compiler: Any, **kwargs: Any) -> str:
    a, b = (_proc(compiler, c, kwargs) for c in element.clauses.clauses)
    return (
        f"list_transform([{{a: CAST(({a}) AS VARCHAR), "
        f"b: CAST(({b}) AS VARCHAR)}}], lambda __s: "
        "CASE WHEN __s.a IS NULL OR __s.b IS NULL THEN NULL "
        "WHEN least(length(__s.a), length(__s.b)) = 0 "
        "THEN CAST(greatest(length(__s.a), length(__s.b)) AS BIGINT) "
        "ELSE CAST(abs(length(__s.a) - length(__s.b)) + "
        "list_sum(list_transform("
        "range(1, least(length(__s.a), length(__s.b)) + 1), "
        "lambda __i: CAST(__s.a[__i] != __s.b[__i] AS BIGINT))) "
        "AS BIGINT) END)[1]"
    )


def compile_bit_lshift(element: Any, compiler: Any, **kwargs: Any) -> str:
    x, s = (_proc(compiler, c, kwargs) for c in element.clauses.clauses)
    u_x = (
        f"CAST(CASE WHEN __ls.x < 0 "
        f"THEN CAST(__ls.x AS HUGEINT) + CAST({_UINT64_MOD} AS HUGEINT) "
        f"ELSE CAST(__ls.x AS HUGEINT) END AS UHUGEINT)"
    )
    shifted = (
        f"CAST(({u_x} << CAST(greatest(0, least(63, __ls.s)) AS UHUGEINT)) "
        f"& CAST({_UINT64_MASK} AS UHUGEINT) AS UBIGINT)"
    )
    signed = _unsigned_hash_to_signed_int64("__u")
    return (
        f"list_transform([{{x: CAST(({x}) AS BIGINT), "
        f"s: CAST(({s}) AS BIGINT)}}], lambda __ls: "
        "CASE WHEN __ls.x IS NULL OR __ls.s IS NULL THEN NULL "
        "WHEN __ls.s < 0 OR __ls.s >= 64 THEN CAST(0 AS BIGINT) "
        f"ELSE list_transform([{shifted}], lambda __u: {signed})[1] END)[1]"
    )


_COMPILERS: tuple[tuple[Any, Any], ...] = (
    (
        sql_path.parent,
        _tpl(
            "(CASE WHEN instr({0}, '/') = 0 THEN '' "
            "ELSE left({0}, length({0}) - instr(reverse({0}), '/')) END)"
        ),
    ),
    (sql_path.name, _tpl("parse_filename({0}, false, 'forward_slash')")),
    (sql_path.file_stem, compile_path_file_stem),
    (sql_path.file_ext, compile_path_file_ext),
    (array.length, _tpl("len({0})")),
    (array.contains, compile_array_contains),
    (array.slice, compile_array_slice),
    (array.join, _tpl("array_to_string({0}, {1})")),
    (array.get_element, compile_array_get_element),
    (array.cosine_distance, compile_cosine_distance),
    (array.euclidean_distance, compile_euclidean_distance),
    (string.length, _tpl("length({0})")),
    (string.split, compile_string_split),
    (string.regexp_replace, _tpl("regexp_replace({0}, {1}, {2}, 'g')")),
    (string.replace, _tpl("replace({0}, {1}, {2})")),
    (string.byte_hamming_distance, compile_byte_hamming_distance),
    (string.string_hash, compile_string_hash),
    (conditional.greatest, compile_extremum),
    (conditional.least, compile_extremum),
    (
        Values,
        lambda el, comp, **kw: base_values_compiler(
            lambda i: f"col{i - 1}", el, comp, **kw
        ),
    ),
    (random.rand, lambda *_, **__: RAND_INT_SQL),
    (
        aggregate.avg,
        lambda el, comp, **kw: comp.process(func.avg(*el.clauses.clauses), **kw),
    ),
    (aggregate.group_concat, compile_group_concat),
    (aggregate.any_value, _tpl("any_value({0})")),
    (aggregate.any_value_if, compile_any_value_if),
    (aggregate.collect, _tpl("coalesce(list({0}), [])")),
    (aggregate.xor_agg, _tpl("coalesce(bit_xor({0}), 0)")),
    (aggregate.arg_max, compile_arg_extremum),
    (aggregate.arg_min, compile_arg_extremum),
    (aggregate.stddev_samp, compile_stddev),
    (aggregate.stddev_pop, compile_stddev),
    (numeric.bit_and, _tpl("(({0}) & ({1}))")),
    (numeric.bit_or, _tpl("(({0}) | ({1}))")),
    (numeric.bit_xor, _tpl("xor(({0}), ({1}))")),
    (numeric.bit_rshift, _tpl("(({0}) >> ({1}))")),
    (numeric.bit_lshift, compile_bit_lshift),
    (
        numeric.bit_hamming_distance,
        _tpl(
            "CAST(bit_count(xor(CAST({0} AS BIGINT), CAST({1} AS BIGINT))) AS BIGINT)"
        ),
    ),
    (numeric.int_hash_64, compile_int_hash_64),
    (DeriveSysRand, compile_derive_sys_rand),
    (sa.Cast, compile_cast),
    (conversion.datetime_to_string, compile_datetime_to_string),
    (sql_json.json_extract, compile_json_extract),
)


def setup() -> None:
    global setup_is_complete  # noqa: PLW0603
    if setup_is_complete:
        return
    register_backend_types("duckdb", DuckDBTypeConverter())
    register_type_defaults("duckdb", DuckDBTypeDefaults())
    register_db_defaults("duckdb", DuckDBDBDefaults())
    for elem, fn in _COMPILERS:
        compiles(elem, "duckdb")(fn)
    setup_is_complete = True
