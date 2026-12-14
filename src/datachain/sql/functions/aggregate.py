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


compiler_not_implemented(avg)
compiler_not_implemented(group_concat)
compiler_not_implemented(any_value)
compiler_not_implemented(xor_agg)
for _agg in (arg_max, arg_min, stddev_samp, stddev_pop):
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
