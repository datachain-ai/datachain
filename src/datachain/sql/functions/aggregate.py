import copy
from typing import Any

import sqlalchemy as sa
from sqlalchemy import cast as sa_cast
from sqlalchemy import func as sa_func
from sqlalchemy import literal_column
from sqlalchemy import types as sa_types
from sqlalchemy.exc import CompileError
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql.elements import (
    BindParameter,
    ColumnElement,
    Over,
)
from sqlalchemy.sql.functions import (
    FunctionElement,
    GenericFunction,
    ReturnTypeFromArgs,
)
from sqlalchemy.sql.visitors import iterate, replacement_traverse

from datachain import json
from datachain.sql.types import JSON, Array, Binary, Float, Int64, String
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


class any_value_if(FunctionElement):  # noqa: N801
    """Conditional any_value aggregate returning a value where cond holds."""

    name = "any_value"
    inherit_cache = True

    def __init__(self, val: ColumnElement[Any], cond: ColumnElement[Any]) -> None:
        super().__init__(val, cond)
        self.type = val.type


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


@compiles(any_value_if)
def compile_any_value_if_default(element, compiler, **kwargs) -> str:
    kw = {**kwargs, "within_columns_clause": False}
    val, cond = (compiler.process(c, **kw) for c in element.clauses.clauses)
    return f"any_value(CASE WHEN {cond} THEN {val} ELSE NULL END)"


@compiles(any_value_if, "clickhouse")
def compile_any_value_if_clickhouse(element, compiler, **kwargs) -> str:
    kw = {**kwargs, "within_columns_clause": False}
    val, cond = element.clauses.clauses
    val_sql = compiler.process(val, **kw)
    cond_sql = compiler.process(cond, **kw)
    val_type = getattr(val, "type", None)
    if isinstance(val_type, Array):
        return f"anyIf({val_sql}, ifNull({cond_sql}, 0))"
    if isinstance(val_type, JSON):
        return (
            f"if(countIf(ifNull({cond_sql}, 0)) = 0, '{{}}', "
            f"anyIf({val_sql}, ifNull({cond_sql}, 0)))"
        )
    return f"any(CASE WHEN {cond_sql} THEN {val_sql} ELSE NULL END)"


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


def _has_array_item_type(sql_type: Any, target: type) -> bool:
    while isinstance(sql_type, Array):
        sql_type = sql_type.item_type
    return isinstance(sql_type, target)


def _ch_json_array_type(sql_type: Any) -> Any:
    if isinstance(sql_type, Array):
        return Array(_ch_json_array_type(sql_type.item_type))
    if isinstance(sql_type, JSON):
        return String()
    return sql_type


def _serialize_ch_json(value: Any, sql_type: Any) -> Any:
    if isinstance(sql_type, Array) and isinstance(value, list):
        return [_serialize_ch_json(v, sql_type.item_type) for v in value]
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False)


def _render_ch_binary_literal(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, (bytes, bytearray)):
        return f"unhex('{bytes(value).hex()}')"
    if isinstance(value, list):
        return f"[{', '.join(_render_ch_binary_literal(v) for v in value)}]"
    raise CompileError(f"Unsupported binary array literal element: {value!r}")


def _rewrite_ch_bindparam(el: Any) -> ColumnElement[Any] | None:
    if not isinstance(el, BindParameter) or not el.unique or el.value is None:
        return None
    if isinstance(el.value, (bytes, bytearray)):
        return literal_column(f"unhex('{bytes(el.value).hex()}')", type_=el.type)
    if isinstance(el.type, JSON) or isinstance(el.value, dict):
        return sa.literal(json.dumps(el.value, ensure_ascii=False), type_=String())
    if isinstance(el.value, list) and isinstance(el.type, Array):
        if _has_array_item_type(el.type, JSON):
            return sa.literal(
                _serialize_ch_json(el.value, el.type),
                type_=_ch_json_array_type(el.type),
            )
        if _has_array_item_type(el.type, Binary):
            return literal_column(_render_ch_binary_literal(el.value), type_=el.type)
    return None


def _rewrite_ch_params(expr: ColumnElement[Any]) -> ColumnElement[Any]:
    # clickhouse_driver's escape_param does not escape bytes parameters, and
    # JSON/dict columns are stored as JSON strings in ClickHouse.
    if not any(_rewrite_ch_bindparam(el) is not None for el in iterate(expr)):
        return expr
    return replacement_traverse(
        expr, {}, lambda element, **kw: _rewrite_ch_bindparam(element)
    )


def _ch_cast_nullable(expr: ColumnElement[Any], target_type: Any) -> ColumnElement[Any]:
    if getattr(target_type, "dc_nullable", False) and not getattr(
        getattr(expr, "type", None), "dc_nullable", False
    ):
        return sa_cast(expr, target_type)
    return expr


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
    col_expr = _ch_cast_nullable(_rewrite_ch_params(clauses[0]), element.type)
    args_sql = [compiler.process(col_expr, **kw)]
    if len(clauses) >= 2:
        offset = clauses[1]
        if (
            isinstance(offset, BindParameter)
            and offset.unique
            and isinstance(offset.value, int)
            and not isinstance(offset.value, bool)
        ):
            args_sql.append(str(offset.value))
        else:
            args_sql.append(compiler.process(offset, **kw))
    if len(clauses) == 3:
        def_expr = _ch_cast_nullable(_rewrite_ch_params(clauses[2]), element.type)
        args_sql.append(compiler.process(def_expr, **kw))
    return f"{ch_name}({', '.join(args_sql)})"


_CH_EMPTY_FRAME_GUARDED_FUNCS = frozenset({"sum", "avg", "min", "max", "first_value"})


def _frame_can_be_empty(frame: Any) -> bool:
    """Version-compatible check for SQLAlchemy 2.0 tuples and 2.1 FrameClause."""
    if frame is None:
        return False
    if isinstance(frame, tuple):
        start, end = frame
        return (isinstance(end, int) and end < 0) or (
            isinstance(start, int) and start > 0
        )
    upper_name = getattr(getattr(frame, "upper_type", None), "name", None)
    lower_name = getattr(getattr(frame, "lower_type", None), "name", None)
    return upper_name == "PRECEDING" or lower_name == "FOLLOWING"


@compiles(Over, "clickhouse")
def compile_over_clickhouse(element: Over, compiler: Any, **kwargs: Any) -> str:
    # ClickHouse lagInFrame/leadInFrame read only within the window frame;
    # force a full-partition ROWS frame so they match SQL lag/lead semantics.
    if isinstance(element.element, (lag, lead)):
        full_over = Over(
            element.element,
            partition_by=element.partition_by,
            order_by=element.order_by,
            rows=(None, None),
        )
        return compiler.visit_over(full_over, **kwargs)

    # Guard empty frames with COUNT(...) OVER (...) > 0 so ClickHouse returns
    # NULL (or empty collection) instead of scalar defaults (0, '', NaN).
    frame = element.rows if element.rows is not None else element.range_
    if (
        _frame_can_be_empty(frame)
        and isinstance(element.element, FunctionElement)
        and (func_name := (element.element.name or "").lower())
        in _CH_EMPTY_FRAME_GUARDED_FUNCS
        and element.element.clauses.clauses
    ):
        arg0 = element.element.clauses.clauses[0]
        guard_fn = (
            sa_func.count() if func_name == "first_value" else sa_func.count(arg0)
        )
        guard_over = copy.copy(element)
        guard_over.element = guard_fn
        guard_sql = compiler.visit_over(guard_over, **kwargs)
        over_sql = compiler.visit_over(element, **kwargs)
        res_type = getattr(element, "type", None)
        if not isinstance(res_type, (Array, JSON)):
            res_type = getattr(arg0, "type", None)
        fallback = (
            "[]"
            if isinstance(res_type, Array)
            else "'{}'"
            if isinstance(res_type, JSON)
            else "NULL"
        )
        return f"CASE WHEN ({guard_sql} > 0) THEN {over_sql} ELSE {fallback} END"

    return compiler.visit_over(element, **kwargs)
