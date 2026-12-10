from typing import Any

from sqlalchemy import case as sa_case
from sqlalchemy import func as sa_func
from sqlalchemy import literal_column
from sqlalchemy import types as sa_types
from sqlalchemy.exc import CompileError
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql.elements import BindParameter, ColumnElement
from sqlalchemy.sql.functions import GenericFunction, ReturnTypeFromArgs
from sqlalchemy.sql.visitors import iterate, replacement_traverse

from datachain.sql.types import JSON, Array, Boolean, Float, Int64, String
from datachain.sql.utils import compiler_not_implemented


class avg(GenericFunction):  # noqa: N801
    """
    Returns the average of the column.
    """

    type = Float()
    package = "array"
    name = "avg"
    inherit_cache = True


class group_concat(GenericFunction):  # noqa: N801
    """
    Returns the concatenated string of the column.
    """

    type = String()
    package = "array"
    name = "group_concat"
    inherit_cache = True


class any_value(ReturnTypeFromArgs):  # noqa: N801
    """
    Returns first value of the column.
    """

    inherit_cache = True


class collect(ReturnTypeFromArgs):  # noqa: N801
    """
    Returns an array of the column.
    """

    inherit_cache = True


class xor_agg(GenericFunction):  # noqa: N801
    """
    Returns the bitwise XOR of all values in the column.
    Order-independent aggregate useful for computing content fingerprints.
    """

    type = Int64()
    package = "aggregate"
    name = "xor_agg"
    inherit_cache = True


class arg_max(ReturnTypeFromArgs):  # noqa: N801
    """Returns val from the row with the maximum non-NULL order value."""

    package = "aggregate"
    inherit_cache = True


class arg_min(ReturnTypeFromArgs):  # noqa: N801
    """Returns val from the row with the minimum non-NULL order value."""

    package = "aggregate"
    inherit_cache = True


class stddev_samp(GenericFunction):  # noqa: N801
    """Returns the sample standard deviation of the column."""

    type = Float()
    package = "aggregate"
    inherit_cache = True


class stddev_pop(GenericFunction):  # noqa: N801
    """Returns the population standard deviation of the column."""

    type = Float()
    package = "aggregate"
    inherit_cache = True


class lag(ReturnTypeFromArgs):  # noqa: N801
    """Returns the value from a preceding row in the partition."""

    package = "aggregate"
    # Constant integer offsets are inlined into ClickHouse SQL at compile time.
    inherit_cache = False


class lead(ReturnTypeFromArgs):  # noqa: N801
    """Returns the value from a following row in the partition."""

    package = "aggregate"
    # Constant integer offsets are inlined into ClickHouse SQL at compile time.
    inherit_cache = False


class pass_at_k(GenericFunction):  # noqa: N801
    """Returns the unbiased Chen et al. pass@k estimator."""

    type = Float()
    package = "aggregate"
    # Constant k values are inlined and unrolled into dialect-specific SQL.
    inherit_cache = False


class pass_hat_k(GenericFunction):  # noqa: N801
    """Returns the unbiased pass^k consistency estimator."""

    type = Float()
    package = "aggregate"
    # Constant k values are inlined and unrolled into dialect-specific SQL.
    inherit_cache = False


compiler_not_implemented(avg)
compiler_not_implemented(group_concat)
compiler_not_implemented(any_value)
compiler_not_implemented(xor_agg)
for _agg in (arg_max, arg_min, stddev_samp, stddev_pop, pass_at_k, pass_hat_k):
    compiler_not_implemented(_agg)

_CH_NULL_F64 = "CAST(NULL AS Nullable(Float64))"


def _is_sql_type(typ: Any, dc_type: type, sa_type: type) -> bool:
    if isinstance(typ, (dc_type, sa_type)):
        return True
    if isinstance(typ, sa_types.TypeDecorator):
        impl = typ.impl
        return isinstance(impl, sa_type) or (
            isinstance(impl, type) and issubclass(impl, sa_type)
        )
    return False


def _sum(value: Any) -> Any:
    if _is_sql_type(getattr(value, "type", None), Boolean, sa_types.Boolean):
        return sa_func.sum(
            sa_case((value.is_(None), None), (value, 1), else_=0),
            type_=Int64(),
        )
    return sa_func.sum(value)


@compiles(arg_max, "clickhouse")
@compiles(arg_min, "clickhouse")
def compile_arg_extremum_clickhouse(element, compiler, **kwargs) -> str:
    clauses = element.clauses.clauses
    if len(clauses) not in (2, 3):
        raise CompileError(
            f"{element.name} requires 2 or 3 arguments ({len(clauses)} found)"
        )

    def p(expr) -> str:
        return compiler.process(expr, **kwargs)

    def valid(expr) -> str:
        cond = f"isNotNull({p(expr)})"
        if _is_sql_type(getattr(expr, "type", None), Float, sa_types.Float):
            return f"{cond} AND NOT isNaN({p(expr)})"
        return cond

    is_max = isinstance(element, arg_max)
    ch_name = "argMaxIf" if is_max else "argMinIf"
    val, order = clauses[0], clauses[1]
    val_type = getattr(val, "type", None)
    fallback = (
        "[]"
        if isinstance(val_type, Array)
        else "'{}'"
        if isinstance(val_type, JSON)
        else "NULL"
    )
    empty = f"countIf({valid(order)}) = 0"
    val_sql = p(val)
    if len(clauses) == 3:
        tb = clauses[2]
        flags = "1, 0" if is_max else "0, 1"
        order_key = f"tuple({p(order)}, if({valid(tb)}, {flags}), {p(tb)})"
    else:
        order_key = p(order)
    # Wrapping val in tuple() prevents ClickHouse from skipping NULL-valued winners.
    winner = (
        f"tupleElement({ch_name}(tuple({val_sql}), {order_key}, {valid(order)}), 1)"
    )
    return f"if({empty}, {fallback}, {winner})"


@compiles(stddev_samp, "clickhouse")
@compiles(stddev_pop, "clickhouse")
def compile_stddev_clickhouse(element, compiler, **kwargs) -> str:
    clauses = element.clauses.clauses
    if len(clauses) != 1:
        raise CompileError(
            f"{element.name} requires exactly 1 argument ({len(clauses)} found)"
        )
    col = clauses[0]
    ch_name, min_count = (
        ("stddevSampStable", 2)
        if isinstance(element, stddev_samp)
        else ("stddevPopStable", 1)
    )
    c1, c2, c3 = (compiler.process(col, **kwargs) for _ in range(3))
    return (
        f"if(count({c1}) < {min_count} "
        f"OR countIf(NOT isFinite(toFloat64(ifNull({c2}, 0)))) > 0, "
        f"{_CH_NULL_F64}, {ch_name}({c3}))"
    )


def _ch_stirling(v: str) -> str:
    return (
        f"((1.0 / 12.0 - (1.0 / 360.0 - pow({v}, -2) / 1260.0) * pow({v}, -2)) / {v})"
    )


def _ch_neg_expm1(u: str) -> str:
    return f"-({u}) * (1.0 + ({u}) * (0.5 + ({u}) * (1.0 / 6.0 + ({u}) / 24.0)))"


def _ch_stirling_log_comb_ratio(
    n_f: str, m_f: str, k_f: str, d_f: str, r_f: str, *, is_hat: bool
) -> str:
    n_1, m_1, k_1, d_1 = (f"greatest(1.0, {v})" for v in (n_f, m_f, k_f, d_f))
    nk_1, r_1 = f"greatest(1.0, {n_f} - {k_f})", f"greatest(1.0, {r_f})"
    r_c = f"least(64.0, greatest(0.0, {r_f}))"
    x = f"(({k_1} / {n_1}) * ({d_1} / {r_1}))"
    term1 = (
        f"if({x} < 1e-8, "
        f"({k_1} / {n_1}) * {d_1} * (1.0 + 0.5 / {r_1}) * (1.0 - 0.5 * {x}), "
        f"({r_f} + 0.5) * log1p({x}))"
    )

    def _log_frac(num: str, diff: str) -> str:
        return (
            f"if({diff} <= {num}, log1p(-least(0.5, {diff} / {n_1})), "
            f"log(greatest(1e-300, {num} / {n_1})))"
        )

    log_mn, log_nkn = _log_frac(m_1, d_1), _log_frac(nk_1, k_1)
    s_base = f"{_ch_stirling(m_1)} + {_ch_stirling(nk_1)} - {_ch_stirling(n_1)}"
    b_r_gt_64 = (
        f"{term1} + {k_1} * {log_mn} + {d_1} * {log_nkn} "
        f"+ {s_base} - {_ch_stirling(r_1)}"
    )
    b_r_small = (
        f"({m_1} + 0.5) * {log_mn} + ({nk_1} + 0.5) * {log_nkn} "
        f"+ ({r_c} + 0.5) * log({n_1}) - {r_c} + 0.9189385332046727 "
        f"- lgamma({r_c} + 1.0) + {s_base}"
    )
    s_v = f"least({k_1}, {d_1})"
    nk_v = f"greatest(1.0, {n_1} - {s_v})"
    log_den = (
        f"if({n_1} <= 256.0, "
        f"lgamma(least(256.0, {n_1}) + 1.0) - lgamma(least(256.0, {nk_v}) + 1.0), "
        f"{s_v} * log({n_1}) - (({nk_v} + 0.5) * log1p(-least(0.5, {s_v} / {n_1})) "
        f"+ {s_v}) + {_ch_stirling(n_1)} - {_ch_stirling(nk_v)})"
    )
    b_s_small = (
        f"lgamma(least(128.0, {r_c} + {s_v}) + 1.0) - lgamma({r_c} + 1.0) - ({log_den})"
    )
    lr = (
        f"least(0.0, if({r_f} > 64.0, {b_r_gt_64}, "
        f"if(least({k_1}, {d_1}) > 64.0, {b_r_small}, {b_s_small})))"
    )
    if is_hat:
        return f"greatest(0.0, exp({lr}))"
    u_tiny = f"greatest(-1.0, least(0.0, {b_r_gt_64}))"
    return (
        f"greatest(0.0, if(({k_1} / {n_1}) * {d_1} <= 1e-3, "
        f"{_ch_neg_expm1(u_tiny)}, 1.0 - exp({lr})))"
    )


def _ch_small_k_body(n_f: str, c_f: str, m_f: str, k_val: int, *, is_hat: bool) -> str:
    prod = " * ".join(
        f"(greatest(0.0, {m_f} - {i}.0) / greatest(1.0, {n_f} - {i}.0))"
        for i in range(k_val)
    )
    if is_hat:
        return prod
    log_fail = " + ".join(
        f"log1p(-least(0.5, {c_f} / greatest(1.0, {n_f} - {i}.0)))"
        for i in range(k_val)
    )
    return (
        f"if(({c_f} / greatest(1.0, {n_f})) * {k_val}.0 > 1e-3, "
        f"1.0 - ({prod}), {_ch_neg_expm1(f'({log_fail})')})"
    )


@compiles(pass_at_k, "clickhouse")
@compiles(pass_hat_k, "clickhouse")
def compile_pass_k_clickhouse(element, compiler, **kwargs) -> str:
    clauses = element.clauses.clauses
    if len(clauses) != 3:
        raise CompileError(
            f"{element.name} requires exactly 3 arguments ({len(clauses)} found)"
        )
    n, c, k = clauses
    is_const_k = (
        isinstance(k, BindParameter)
        and isinstance(k.value, int)
        and not isinstance(k.value, bool)
    )
    if is_const_k and k.value < 1:
        return _CH_NULL_F64

    n_raw, c_raw = compiler.process(n, **kwargs), compiler.process(c, **kwargs)
    k_raw = str(k.value) if is_const_k else compiler.process(k, **kwargs)
    n_s, c_s = f"ifNull({n_raw}, 0)", f"ifNull({c_raw}, 0)"
    k_s = str(k.value) if is_const_k else f"ifNull({k_raw}, 0)"
    n_f, c_f = f"toFloat64({n_s})", f"toFloat64({c_s})"
    k_f = f"{k.value}.0" if is_const_k else f"toFloat64({k_s})"

    def bad_int(raw: str, flt: str) -> str:
        return f"isNull({raw}) OR NOT isFinite({flt}) OR floor({flt}) != {flt}"

    invalid = " OR ".join(
        [
            bad_int(n_raw, n_f),
            bad_int(c_raw, c_f),
            *(() if is_const_k else (bad_int(k_raw, k_f), f"{k_raw} < 1")),
            f"{n_raw} < {k_raw}",
            f"{c_raw} < 0",
            f"{c_raw} > {n_raw}",
        ]
    )

    is_hat = isinstance(element, pass_hat_k)
    nc_diff = f"({n_s} - {c_s})"
    nc_diff_f = (
        f"if({nc_diff} >= 0, toFloat64({nc_diff}), greatest(0.0, {n_f} - {c_f}))"
    )
    m_s, m_f, d_f = (c_s, c_f, nc_diff_f) if is_hat else (nc_diff, nc_diff_f, c_f)

    if is_const_k and k.value == 1:
        body = f"{c_f} / greatest(1.0, {n_f})"
    elif is_const_k and k.value <= 64:
        body = _ch_small_k_body(n_f, c_f, m_f, k.value, is_hat=is_hat)
    else:
        r_f = (
            f"if({m_s} - {k_s} >= 0, toFloat64({m_s} - {k_s}), "
            f"greatest(0.0, {m_f} - {k_f}))"
        )
        general = _ch_stirling_log_comb_ratio(n_f, m_f, k_f, d_f, r_f, is_hat=is_hat)
        body = (
            general
            if is_const_k
            else f"if({k_raw} = 1, {c_f} / greatest(1.0, {n_f}), {general})"
        )

    cond1, val1, cond2, val2 = (
        (f"{c_raw} < {k_raw}", "0.0", f"{c_raw} = {n_raw}", "1.0")
        if is_hat
        else (
            f"if({nc_diff} >= 0, {nc_diff} < {k_s}, {n_f} - {c_f} < {k_f})",
            "1.0",
            f"{c_raw} = 0",
            "0.0",
        )
    )

    return (
        f"if({invalid}, {_CH_NULL_F64}, "
        f"if({cond1}, {val1}, if({cond2}, {val2}, {body})))"
    )


def _rewrite_ch_bytes(expr: ColumnElement[Any]) -> ColumnElement[Any]:
    # clickhouse_driver's escape_param does not escape bytes parameters.
    if not any(
        isinstance(el, BindParameter) and isinstance(el.value, (bytes, bytearray))
        for el in iterate(expr)
    ):
        return expr

    def replace(element: Any, **kw: Any) -> Any:
        if isinstance(element, BindParameter) and isinstance(
            element.value, (bytes, bytearray)
        ):
            return literal_column(
                f"unhex('{bytes(element.value).hex()}')", type_=element.type
            )
        return None

    return replacement_traverse(expr, {}, replace)


@compiles(lag, "clickhouse")
@compiles(lead, "clickhouse")
def compile_lag_lead_clickhouse(element, compiler, **kwargs) -> str:
    clauses = element.clauses.clauses
    if not 1 <= len(clauses) <= 3:
        raise CompileError(
            f"{element.name} requires 1 to 3 arguments ({len(clauses)} found)"
        )
    kw = {**kwargs, "within_columns_clause": False}
    ch_name = "lagInFrame" if isinstance(element, lag) else "leadInFrame"
    args_sql = [compiler.process(_rewrite_ch_bytes(clauses[0]), **kw)]
    if len(clauses) >= 2:
        offset = clauses[1]
        if (
            isinstance(offset, BindParameter)
            and isinstance(offset.value, int)
            and not isinstance(offset.value, bool)
        ):
            args_sql.append(str(offset.value))
        else:
            args_sql.append(compiler.process(offset, **kw))
    if len(clauses) == 3:
        args_sql.append(compiler.process(_rewrite_ch_bytes(clauses[2]), **kw))
    return f"{ch_name}({', '.join(args_sql)})"
