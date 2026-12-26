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
_STDDEV_SCALE_UP, _STDDEV_SCALE_DOWN = repr(float(2**600)), repr(float(2**-600))
_OPS = sa.sql.operators
_FLOAT_CMP_OPS = frozenset((_OPS.eq, _OPS.ne, _OPS.lt, _OPS.le, _OPS.gt, _OPS.ge))
_FLOAT_ARITH_OPS = frozenset((_OPS.mul, _OPS.add, _OPS.sub, _OPS.mod))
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


_GLOB_SLOW_CHARS = frozenset("?[]\\")


def _compile_glob_fast_path(left: str, pattern: str) -> str | None:
    if any(ch in _GLOB_SLOW_CHARS for ch in pattern):
        return None
    stripped = pattern.strip("*")
    if "*" in stripped:
        return None
    has_lead = pattern.startswith("*")
    has_trail = pattern.endswith("*")
    lit = sql_str_literal(stripped)
    if has_lead and has_trail:
        return f"contains({left}, {lit})"
    if has_trail:
        return f"starts_with({left}, {lit})"
    if has_lead:
        return f"ends_with({left}, {lit})"
    return f"({left} = {lit})"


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


def _is_float_expr(expr: Any) -> bool:
    if (
        _is_type(getattr(expr, "type", None), Float, sa_types.Float)
        or (isinstance(expr, BindParameter) and isinstance(expr.value, float))
        or (
            isinstance(expr, sa.sql.functions.FunctionElement)
            and (expr.name or "").lower() in _FLOAT_FUNC_NAMES
        )
    ):
        return True
    if isinstance(expr, sa.sql.elements.TypeCoerce):
        return _is_float_expr(expr.typed_expression)
    if isinstance(
        expr, (sa.sql.elements.Grouping, sa.sql.elements.Label, UnaryExpression)
    ):
        return _is_float_expr(expr.element)
    if isinstance(expr, sa.sql.elements.Case):
        return any(_is_float_expr(r) for _, r in expr.whens) or (
            expr.else_ is not None and _is_float_expr(expr.else_)
        )
    if isinstance(expr, sa.sql.elements.BinaryExpression):
        return expr.operator is _OPS.truediv or (
            expr.operator in _FLOAT_ARITH_OPS
            and (_is_float_expr(expr.left) or _is_float_expr(expr.right))
        )
    return False


def sql_str_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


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

    def order_by_clause(self, select: Any, **kw: Any) -> str:
        # DuckDB rejects bare positional `?` bind parameters in ORDER BY.
        if not (clauses := select._order_by_clauses):
            return ""
        rendered: list[str] = []
        for elem in clauses:
            if isinstance(elem, BindParameter):
                rendered.append(f"({self.process(elem, **kw)} + 0)")
            elif isinstance(elem, UnaryExpression) and isinstance(
                elem.element, BindParameter
            ):
                inner = f"({self.process(elem.element, **kw)} + 0)"
                suffix = (
                    " DESC"
                    if elem.modifier is _OPS.desc_op
                    else " ASC"
                    if elem.modifier is _OPS.asc_op
                    else None
                )
                rendered.append(
                    f"{inner}{suffix}" if suffix else self.process(elem, **kw)
                )
            else:
                rendered.append(self.process(elem, **kw))
        return " ORDER BY " + ", ".join(rendered)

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
        if not is_negated:
            return f"({base} AND {' AND '.join(f'NOT {c}' for c in checks)})"
        disj = f"({base} OR {' OR '.join(checks)})"
        if len(checked) == 1 and all(
            _is_non_null_finite_literal(side)
            for side, _ in operands
            if side is not checked[0][0]
        ):
            return disj
        nulls = [
            f"({self.process(side, **inner_kw)}) IS NULL"
            for side, _ in operands
            if not (isinstance(side, BindParameter) and side.value is not None)
        ]
        return (
            f"(CASE WHEN {' OR '.join(nulls)} THEN NULL ELSE {disj} END)"
            if nulls
            else disj
        )

    def visit_binary(
        self,
        binary: Any,
        override_operator: Any = None,
        eager_grouping: Any = False,
        from_linter: Any = None,
        lateral_from_linter: Any = None,
        **kw: Any,
    ) -> str:
        base = super().visit_binary(
            binary,
            override_operator=override_operator,
            eager_grouping=eager_grouping,
            from_linter=from_linter,
            lateral_from_linter=lateral_from_linter,
            **kw,
        )
        op = override_operator or binary.operator
        if op in _FLOAT_CMP_OPS:
            return self._guard_nan(
                base, (binary.left, binary.right), kw, is_negated=op is _OPS.ne
            )
        return base

    def _guard_between(self, base: str, binary: Any, kw: dict[str, Any]) -> str:
        if (clauses := getattr(binary.right, "clauses", None)) is not None:
            return self._guard_nan(base, (binary.left, *clauses), kw, is_negated=False)
        return base

    def visit_between_op_binary(self, binary: Any, operator: Any, **kw: Any) -> str:
        return self._guard_between(
            super().visit_between_op_binary(binary, operator, **kw), binary, kw
        )

    def visit_floordiv_binary(self, binary: Any, operator: Any, **kw: Any) -> str:
        inner_kw = {**kw, "within_columns_clause": False}
        left = self.process(binary.left, **inner_kw)
        right = self.process(binary.right, **inner_kw)
        if not _is_float_expr(binary.left) and not _is_float_expr(binary.right):
            return f"(({left}) // nullif(({right}), 0))"
        return f"trunc(CAST({left} AS DOUBLE) / CAST({right} AS DOUBLE))"

    def visit_not_between_op_binary(self, binary: Any, operator: Any, **kw: Any) -> str:
        pos = self._guard_between(
            super().visit_between_op_binary(binary, _OPS.between_op, **kw), binary, kw
        )
        return f"(NOT ({pos}))"

    def _compile_glob(self, element: Any, **kw: Any) -> str:
        inner_kw = {**kw, "within_columns_clause": False}
        left = self.process(element.left, **inner_kw)
        if isinstance(element.right, BindParameter):
            pattern = element.right.value
            if pattern is None:
                return f"regexp_full_match({left}, NULL)"
            if isinstance(pattern, str):
                if (fast := _compile_glob_fast_path(left, pattern)) is not None:
                    return fast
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
    supports_statement_cache = supports_native_boolean = True
    supports_native_uuid = False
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
                f"ELSE (list_aggregate({arr}, 'count') < len({arr})) END)"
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
        nan_guard = (
            f"WHEN isnan({elem}) THEN FALSE "
            if _is_type(getattr(elem_c, "type", None), Float, sa_types.Float)
            else ""
        )
        res = (
            f"(CASE WHEN ({arr}) IS NULL THEN NULL "
            f"WHEN ({elem}) IS NULL THEN (list_aggregate({arr}, 'count') < len({arr})) "
            f"{nan_guard}ELSE list_contains({arr}, {elem}) END)"
        )
    if _is_type(getattr(element, "type", None), Int, sa_types.Integer):
        return f"CAST({res} AS BIGINT)"
    return res


def compile_array_slice(element: Any, compiler: Any, **kwargs: Any) -> str:
    clauses = element.clauses.clauses
    arr, off = _proc(compiler, clauses[0], kwargs), _proc(compiler, clauses[1], kwargs)
    s0 = (
        f"(CASE WHEN ({off}) >= 0 THEN ({off}) "
        f"ELSE greatest(0, len({arr}) + ({off})) END)"
    )
    if len(clauses) == 2:
        return f"list_slice({arr}, {s0} + 1, len({arr}))"
    ln = _proc(compiler, clauses[2], kwargs)
    return (
        f"(CASE WHEN ({arr}) IS NULL OR ({off}) IS NULL OR ({ln}) IS NULL THEN NULL "
        f"WHEN ({ln}) <= 0 THEN list_slice({arr}, 1, 0) "
        f"ELSE list_slice({arr}, {s0} + 1, {s0} + ({ln})) END)"
    )


def _vector_pair_guard(ad: str, bd: str, body: str) -> str:
    return (
        f"list_transform([{{a: {ad}, b: {bd}}}], lambda __v: CASE "
        "WHEN __v.a IS NULL OR __v.b IS NULL OR len(__v.a) = 0 "
        "OR len(__v.a) != len(__v.b) OR list_aggregate(__v.a, 'count') != len(__v.a) "
        "OR list_aggregate(__v.b, 'count') != len(__v.b) "
        "OR NOT list_bool_and(list_transform(__v.a, lambda __x: isfinite(__x))) "
        "OR NOT list_bool_and(list_transform(__v.b, lambda __x: isfinite(__x))) "
        f"THEN CAST(NULL AS DOUBLE) ELSE {body} END)[1]"
    )


def compile_cosine_distance(element: Any, compiler: Any, **kwargs: Any) -> str:
    a, b = (_proc(compiler, c, kwargs) for c in element.clauses.clauses)
    ad, bd = f"CAST(({a}) AS DOUBLE[])", f"CAST(({b}) AS DOUBLE[])"
    norm_dist = (
        "list_transform([list_cosine_distance("
        "list_transform(__v.a, lambda __x: __x / __m.ma), "
        "list_transform(__v.b, lambda __x: __x / __m.mb))], "
        "lambda __d: CASE WHEN isfinite(__d) THEN least(2.0, greatest(0.0, __d)) "
        "ELSE CAST(NULL AS DOUBLE) END)[1]"
    )
    body = (
        "list_transform([{"
        "ma: list_max(list_transform(__v.a, lambda __x: abs(__x))), "
        "mb: list_max(list_transform(__v.b, lambda __x: abs(__x)))}], "
        "lambda __m: CASE WHEN __m.ma = 0.0 OR __m.mb = 0.0 "
        f"THEN CAST(NULL AS DOUBLE) ELSE {norm_dist} END)[1]"
    )
    return _vector_pair_guard(ad, bd, body)


def compile_euclidean_distance(element: Any, compiler: Any, **kwargs: Any) -> str:
    a, b = (_proc(compiler, c, kwargs) for c in element.clauses.clauses)
    ad, bd = f"CAST(({a}) AS DOUBLE[])", f"CAST(({b}) AS DOUBLE[])"
    norm = (
        "list_transform([__m * sqrt(list_aggregate("
        "list_transform(__d, lambda __x: (__x / __m) * (__x / __m)), 'fsum'))], "
        "lambda __r: CASE WHEN isfinite(__r) THEN __r ELSE CAST(NULL AS DOUBLE) END)[1]"
    )
    fb = _vector_pair_guard(
        ad,
        bd,
        "list_transform(["
        "list_transform(range(1, len(__v.a) + 1), lambda __i: __v.a[__i] - __v.b[__i])"
        "], lambda __d: CASE WHEN NOT list_bool_and("
        "list_transform(__d, lambda __x: isfinite(__x))) "
        "THEN CAST(NULL AS DOUBLE) ELSE list_transform("
        "[list_max(list_transform(__d, lambda __x: abs(__x)))], "
        f"lambda __m: CASE WHEN __m = 0.0 THEN 0.0 ELSE {norm} END)[1] END)[1]",
    )
    return (
        f"(CASE WHEN ({a}) IS NULL OR ({b}) IS NULL OR len({ad}) = 0 "
        f"THEN CAST(NULL AS DOUBLE) "
        f"ELSE list_transform([TRY(list_distance({ad}, {bd}))], lambda __ld: "
        f"CASE WHEN __ld IS NOT NULL AND isfinite(__ld) AND __ld >= 1e-150 THEN __ld "
        f"WHEN __ld = 0.0 AND ({ad}) = ({bd}) THEN 0.0 ELSE {fb} END)[1] END)"
    )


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
        if _is_type(getattr(expr, "type", None), Float, sa_types.Float):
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
    col_expr = clauses[0]
    fn, min_n = (
        ("stddev_samp", 2)
        if isinstance(element, aggregate.stddev_samp)
        else ("stddev_pop", 1)
    )
    c = lambda: _proc(compiler, col_expr, kwargs)  # noqa: E731
    if _is_type(getattr(col_expr, "type", None), Int, sa_types.Integer):
        return (
            f"(CASE WHEN count({c()}) < {min_n} THEN NULL "
            f"ELSE {fn}(CAST({c()} AS DOUBLE)) END)"
        )
    x = lambda: f"CAST({c()} AS DOUBLE)"  # noqa: E731
    return (
        f"(CASE WHEN count({c()}) < {min_n} "
        f"OR count(*) FILTER (WHERE NOT isfinite({x()})) > 0 THEN NULL "
        f"WHEN max(abs({x()})) > 1e100 "
        f"THEN {fn}(CASE WHEN isfinite({x()}) THEN {x()} * {_STDDEV_SCALE_DOWN} END) "
        f"* {_STDDEV_SCALE_UP} "
        f"WHEN max(abs({x()})) > 0 AND max(abs({x()})) < 1e-100 "
        f"THEN {fn}(CASE WHEN isfinite({x()}) AND abs({x()}) < 1e-100 "
        f"THEN {x()} * {_STDDEV_SCALE_UP} END) * {_STDDEV_SCALE_DOWN} "
        f"ELSE {fn}(CASE WHEN isfinite({x()}) AND abs({x()}) <= 1e100 "
        f"THEN {x()} END) END)"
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
            f"THEN CAST(trunc(__dc_f) AS {target}) END)[1]"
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
    (
        array.join,
        _tpl(
            "list_transform([({0})], lambda __dc_a: CASE WHEN __dc_a IS NULL THEN NULL "
            "WHEN len(__dc_a) = 0 THEN '' ELSE array_to_string(__dc_a, {1}) END)[1]"
        ),
    ),
    (
        array.get_element,
        _tpl(
            "(CASE WHEN ({1}) IS NULL THEN NULL "
            "WHEN ({1}) >= 0 THEN list_extract({0}, ({1}) + 1) "
            "ELSE list_extract({0}, ({1})) END)"
        ),
    ),
    (array.cosine_distance, compile_cosine_distance),
    (array.euclidean_distance, compile_euclidean_distance),
    (string.length, _tpl("length({0})")),
    (string.split, compile_string_split),
    (string.regexp_replace, _tpl("regexp_replace({0}, {1}, {2}, 'g')")),
    (string.replace, _tpl("replace({0}, {1}, {2})")),
    (
        string.byte_hamming_distance,
        _tpl(
            "(CASE WHEN ({0}) IS NULL OR ({1}) IS NULL THEN NULL "
            "WHEN least(length({0}), length({1})) = 0 "
            "THEN greatest(length({0}), length({1})) "
            "ELSE abs(length({0}) - length({1})) + "
            "hamming(left({0}, least(length({0}), length({1}))), "
            "left({1}, least(length({0}), length({1})))) END)"
        ),
    ),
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
    (numeric.bit_lshift, _tpl("(({0}) << ({1}))")),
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
