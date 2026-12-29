from collections.abc import Iterable
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING, Any

from sqlalchemy import and_ as sql_and
from sqlalchemy import case as sql_case
from sqlalchemy import cast as sql_cast
from sqlalchemy import literal as sql_literal
from sqlalchemy import not_ as sql_not
from sqlalchemy import null as sql_null
from sqlalchemy import or_ as sql_or
from sqlalchemy import true as sql_true
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql import func as sa_func
from sqlalchemy.sql.elements import BindParameter, ColumnElement
from sqlalchemy.sql.expression import FunctionElement
from sqlalchemy.sql.sqltypes import NullType as sa_NullType

from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.convert.sql_to_python import sql_to_python
from datachain.lib.data_model import is_nullable_scalar, unwrap_optional
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.schema import Column, ColumnExpr
from datachain.sql.functions import conditional
from datachain.sql.types import Binary, Float, Int64, SQLType

from .aggregate import (
    _datetime_literal_expr,
    _expr_contains_null,
    _is_non_scalar_type,
)
from .func import (
    Func,
    _is_null_literal,
    _promote_to_float,
    _resolve_expr_operand,
    _source_is_nullable,
    _TagAwareFunc,
    infer_col_type,
)

if TYPE_CHECKING:
    from sqlalchemy import TableClause

    from datachain import DataType
    from datachain.lib.signal_schema import SignalSchema

CaseT = int | float | complex | bool | str | Func | ColumnExpr


class _IsNoneFunc(_TagAwareFunc):
    """``isnone``: a tagged union is None when its ``_type_tag`` is NULL; any other
    column is plain ``col IS NULL``."""

    def is_nullable_result(
        self,
        signals_schema: "SignalSchema | None",
        col_type: "DataType | None" = None,
    ) -> bool:
        # isnone is always True/False, never NULL.
        return False

    def _tag_column(
        self,
        tag_path: str,
        label: str | None,
        table: "TableClause | None",
    ) -> Column:
        tag = Column(tag_path)
        tag.table = table
        func_col = sql_case((tag.is_(None), True), else_=False)
        return self._finalize_column(func_col, python_to_sql(bool), label)


_COALESCE_SCALAR_LITERALS = (bool, int, float, bytes, datetime)


def _promote_numeric_pair(t1: Any, t2: Any) -> Any | None:
    """Return merged type for ``t1`` and ``t2`` (promoting int+float -> float),
    or ``None`` if incompatible."""
    if t1 == t2:
        return t1
    if (t1 is int and t2 is float) or (t1 is float and t2 is int):
        return float
    return None


def _infer_value_type(
    val: Any,
    signals_schema: "SignalSchema | None",
    *,
    str_is_col: bool,
) -> Any:
    res: Any = None
    if _is_null_literal(val):
        return None
    if isinstance(val, Func):
        t = (
            val.get_result_type(signals_schema)
            if signals_schema is not None
            else val.result_type
        )
        return unwrap_optional(t)[0] if t is not None else None
    if isinstance(val, BindParameter):
        if isinstance(val.value, Func):
            return _infer_value_type(val.value, signals_schema, str_is_col=str_is_col)
        res = (
            unwrap_optional(sql_to_python(val))[0]
            if not isinstance(val.type, sa_NullType)
            else type(val.value)
        )
    elif isinstance(val, ColumnElement):
        if signals_schema is not None:
            res = unwrap_optional(infer_col_type(signals_schema, val))[0]
    elif isinstance(val, str):
        if not str_is_col:
            res = str
        elif signals_schema is not None:
            res = unwrap_optional(infer_col_type(signals_schema, val))[0]
    elif isinstance(val, Enum):
        res = type(val.value)
    else:
        res = type(val)
    return res


def _merge_value_types(
    values: Iterable[Any],
    signals_schema: "SignalSchema | None",
    *,
    str_is_col: bool,
    err_prefix: str = "Statement values must be of the same type",
) -> Any:
    inferred: Any = None
    for val in values:
        val_type = _infer_value_type(val, signals_schema, str_is_col=str_is_col)
        if val_type is None:
            continue
        if inferred is None:
            inferred = val_type
        else:
            merged = _promote_numeric_pair(inferred, val_type)
            if merged is None:
                raise DataChainParamsError(
                    f"{err_prefix}, got {inferred} and {val_type}"
                )
            inferred = merged
    return inferred


def _promote_case_val(val: Any) -> Any:
    if _is_null_literal(val):
        return sql_null() if val is None else val
    if isinstance(val, int) and not isinstance(val, bool):
        return sql_literal(float(val), type_=Float())
    if isinstance(val, ColumnElement):
        return _promote_to_float(val)
    return val


def _promote_int_expr(val: Any, sql_type: Any) -> Any:
    """Cast computed integer expressions (e.g. ``length(s)`` / ``count()``,
    which are ``UInt64`` on ClickHouse) to ``Nullable(Int64)`` so
    ``multiIf``/``coalesce`` neither hit ``no supertype for types Int64, UInt64``
    nor fail on ``NULL`` operands."""
    if _is_null_literal(val):
        return sql_null() if val is None else val
    if isinstance(val, ColumnElement) and not isinstance(val, (Column, BindParameter)):
        return sql_cast(val, SQLType.as_nullable(sql_type))
    return val


class _CaseFunc(Func):
    """``case`` preserves nullable return values and unmatched rows."""

    def get_result_type(
        self, signals_schema: "SignalSchema | None" = None
    ) -> "DataType":
        if signals_schema is None:
            return super().get_result_type(None)

        values = [
            *(b[1] for b in self._db_cols if isinstance(b, tuple) and len(b) >= 2),
            self.kwargs.get("else_"),
        ]
        inferred = _merge_value_types(values, signals_schema, str_is_col=False)
        if inferred is None:
            if self.result_type is not None:
                inferred = self.result_type
            else:
                raise DataChainColumnError(
                    str(self),
                    "Column name is required to infer result type",
                )
        if _is_non_scalar_type(inferred) and any(_is_null_literal(v) for v in values):
            type_name = getattr(inferred, "__name__", str(inferred))
            raise DataChainParamsError(
                f"case() with non-scalar type {type_name} requires a non-None "
                "else_ and non-None branch values"
            )
        return inferred

    def _resolve_col(
        self,
        col: Any,
        sql_type: Any,
        signals_schema: "SignalSchema | None",
        table: "TableClause | None",
        *,
        string_as_literal: bool = False,
    ) -> Any:
        if isinstance(col, (Func, ColumnElement)):
            return _resolve_expr_operand(col, signals_schema, table)
        return super()._resolve_col(
            col,
            sql_type,
            signals_schema,
            table,
            string_as_literal=string_as_literal,
        )

    def _build_func_col(
        self,
        cols: list[Any],
        args: list[Any],
        kwargs: dict[str, Any],
        col_type: "DataType",
        sql_type: Any,
    ) -> Any:
        if col_type is float:
            cols = [
                (b[0], _promote_case_val(b[1])) if isinstance(b, tuple) else b
                for b in cols
            ]
            if kwargs.get("else_") is not None:
                kwargs = {**kwargs, "else_": _promote_case_val(kwargs["else_"])}
        elif col_type is int and (sql_type is Int64 or isinstance(sql_type, Int64)):
            cols = [
                (b[0], _promote_int_expr(b[1], sql_type)) if isinstance(b, tuple) else b
                for b in cols
            ]
            if kwargs.get("else_") is not None:
                kwargs = {
                    **kwargs,
                    "else_": _promote_int_expr(kwargs["else_"], sql_type),
                }
        return super()._build_func_col(cols, args, kwargs, col_type, sql_type)

    def is_nullable_result(
        self,
        signals_schema: "SignalSchema | None",
        col_type: "DataType | None" = None,
    ) -> bool:
        else_val = self.kwargs.get("else_")
        if signals_schema is None and col_type is None:
            return _is_null_literal(else_val)
        inner, _ = unwrap_optional(col_type or self.get_result_type(signals_schema))
        if not is_nullable_scalar(inner):
            return False
        values = [
            else_val,
            *(b[1] for b in self.cols if isinstance(b, tuple)),
        ]
        return any(
            _is_null_literal(value)
            or (
                signals_schema is not None
                and isinstance(value, (ColumnElement, Func))
                and (
                    _source_is_nullable(value, signals_schema)
                    or (isinstance(value, ColumnElement) and _expr_contains_null(value))
                )
            )
            for value in values
        )


class _LogicalFunc(Func):
    """``and_``/``or_``/``not_`` are nullable when any operand is (three-valued
    logic). Operands may be ``ColumnExpr`` in ``args``, so check ``cols`` too."""

    def is_nullable_result(
        self,
        signals_schema: "SignalSchema | None",
        col_type: "DataType | None" = None,
    ) -> bool:
        if signals_schema is None:
            return False
        return any(
            _source_is_nullable(op, signals_schema) for op in (*self.cols, *self.args)
        )


class _GreatestLeastFunc(Func):
    """Result type follows the input columns when a schema is available, so a
    string result isn't mis-declared as int (returned as bytes on ClickHouse)."""

    def get_result_type(
        self, signals_schema: "SignalSchema | None" = None
    ) -> "DataType":
        if signals_schema is not None and self._db_cols:
            inferred = self._result_type_from_db_cols(signals_schema)
            if inferred is not None:
                return inferred
        return super().get_result_type(signals_schema)


def greatest(*args: str | Column | Func | float) -> Func:
    """
    Returns the greatest (largest) value from the given input values.

    Args:
        args (str | Column | Func | int | float): The values to compare.
            If a string is provided, it is assumed to be the name of the column.
            If a Column is provided, it is assumed to be a column in the dataset.
            If a Func is provided, it is assumed to be a function returning a value.
            If an int or float is provided, it is assumed to be a literal.

    Returns:
        Func: A `Func` object that represents the greatest function.

    Example:
        ```py
        dc.mutate(
            greatest=func.greatest(dc.C("signal.value"), "signal.value2", 0.5, 1.0),
        )
        ```

    Notes:
        - The result column will always be of the same type as the input columns.
    """
    cols, func_args = [], []

    for arg in args:
        if isinstance(arg, (str, Column, Func)):
            cols.append(arg)
        else:
            func_args.append(arg)

    return _GreatestLeastFunc(
        "greatest",
        inner=conditional.greatest,
        cols=cols,
        args=func_args,
        result_type=int,
    )


def least(*args: str | Column | Func | float) -> Func:
    """
    Returns the least (smallest) value from the given input values.

    Args:
        args (str | Column | Func | int | float): The values to compare.
            If a string is provided, it is assumed to be the name of the column.
            If a Column is provided, it is assumed to be a column in the dataset.
            If a Func is provided, it is assumed to be a function returning a value.
            If an int or float is provided, it is assumed to be a literal.

    Returns:
        Func: A `Func` object that represents the least function.

    Example:
        ```py
        dc.mutate(
            least=func.least(dc.C("signal.value"), "signal.value2", -1.0, 0),
        )
        ```

    Notes:
        - The result column will always be of the same type as the input columns.
    """
    cols, func_args = [], []

    for arg in args:
        if isinstance(arg, (str, Column, Func)):
            cols.append(arg)
        else:
            func_args.append(arg)

    return _GreatestLeastFunc(
        "least",
        inner=conditional.least,
        cols=cols,
        args=func_args,
        result_type=int,
    )


def case(
    *args: tuple[ColumnExpr | Func | bool, CaseT], else_: CaseT | None = None
) -> Func:
    """
    Returns a case expression that evaluates a list of conditions and returns
    corresponding results. Results can be Python primitives (string, numbers, booleans),
    nested functions (including case function), or columns.

    Args:
        args (tuple[ColumnExpr | Func | bool, CaseT]): Tuples of (condition, value)
            pairs. Each condition is evaluated in order, and the corresponding value
            is returned for the first condition that evaluates to True.
        else_ (CaseT, optional): Value to return if no conditions are satisfied.
            If omitted and no conditions are satisfied, the result will be None
            (NULL in DB).

    Returns:
        Func: A `Func` object that represents the case function.

    Example:
        ```py
        dc.mutate(
            res=func.case((dc.C("num") > 0, "P"), (dc.C("num") < 0, "N"), else_="Z"),
        )
        ```

    Notes:
        - The result type is inferred from the values provided in the case statements.
    """
    supported_types = [int, float, complex, str, bool]

    if not args:
        raise DataChainParamsError("Missing statements")

    type_ = _merge_value_types(
        [else_, *(arg[1] for arg in args)],
        signals_schema=None,
        str_is_col=False,
    )

    if type_ is not None and type_ not in supported_types:
        raise DataChainParamsError(
            f"Only python literals ({supported_types}) are supported for values"
        )

    kwargs = {"else_": else_}

    return _CaseFunc(
        "case", inner=sql_case, cols=args, kwargs=kwargs, result_type=type_
    )


def ifelse(condition: ColumnExpr | Func, if_val: CaseT, else_val: CaseT) -> Func:
    """
    Returns an if-else expression that evaluates a condition and returns one
    of two values based on the result. Values can be Python primitives
    (string, numbers, booleans), nested functions, or columns.

    Args:
        condition (ColumnExpr | Func): Condition to evaluate.
        if_val (ColumnExpr | Func | literal): Value to return if condition is True.
        else_val (ColumnExpr | Func | literal): Value to return if condition
            is False.

    Returns:
        Func: A `Func` object that represents the ifelse function.

    Example:
        ```py
        dc.mutate(
            res=func.ifelse(isnone("col"), "EMPTY", "NOT_EMPTY")
        )
        ```

    Notes:
        - The result type is inferred from the values provided in the ifelse statement.
    """
    return case((condition, if_val), else_=else_val)


def isnone(col: str | ColumnExpr) -> Func:
    """
    Args:
        col (str | Column): Column to check if it's None or not.
            If a string is provided, it is assumed to be the name of the column.
            If a Column is provided, it is assumed to be a column in the dataset.

    Returns:
        Func: A `Func` object that represents the isnone function.
            Returns True if column value is None, otherwise False.

    Example:
        ```py
        dc.mutate(test=ifelse(isnone("col"), "EMPTY", "NOT_EMPTY"))
        dc.filter(isnone("address"))  # address: Optional[Address]
        ```

    Notes:
        - The result column will always be of type bool.
    """
    if isinstance(col, str):
        col = Column(col)

    return _IsNoneFunc(
        "isnone",
        inner=lambda c: sql_case(
            (c.is_(None) if c is not None else sql_true(), True), else_=False
        ),
        cols=[col],
        result_type=bool,
    )


def or_(*args: ColumnExpr | Func) -> Func:
    """
    Returns the function that produces conjunction of expressions joined by OR
    logical operator.

    Args:
        args (ColumnExpr | Func): The expressions for OR statement.
            If a string is provided, it is assumed to be the name of the column.
            If a Column is provided, it is assumed to be a column in the dataset.
            If a Func is provided, it is assumed to be a function returning a value.

    Returns:
        Func: A `Func` object that represents the OR function.

    Example:
        ```py
        dc.mutate(
            test=ifelse(or_(isnone("name"), dc.C("name") == ''), "Empty", "Not Empty")
        )
        ```

    Notes:
        - The result column will always be of type bool.
    """
    cols, func_args = [], []

    for arg in args:
        if isinstance(arg, (str, Column, Func)):
            cols.append(arg)
        else:
            func_args.append(arg)

    return _LogicalFunc("or", inner=sql_or, cols=cols, args=func_args, result_type=bool)


def and_(*args: ColumnExpr | Func) -> Func:
    """
    Returns the function that produces conjunction of expressions joined by AND
    logical operator.

    Args:
        args (ColumnExpr | Func): The expressions for AND statement.
            If a string is provided, it is assumed to be the name of the column.
            If a Column is provided, it is assumed to be a column in the dataset.
            If a Func is provided, it is assumed to be a function returning a value.

    Returns:
        Func: A `Func` object that represents the AND function.

    Example:
        ```py
        dc.mutate(
            test=ifelse(and_(isnone("name"), isnone("surname")), "Empty", "Not Empty")
        )
        ```

    Notes:
        - The result column will always be of type bool.
    """
    cols, func_args = [], []

    for arg in args:
        if isinstance(arg, (str, Column, Func)):
            cols.append(arg)
        else:
            func_args.append(arg)

    return _LogicalFunc(
        "and", inner=sql_and, cols=cols, args=func_args, result_type=bool
    )


def not_(arg: ColumnExpr | Func) -> Func:
    """
    Returns the function that produces NOT of the given expressions.

    Args:
        arg (ColumnExpr | Func): The expression for NOT statement.
            If a string is provided, it is assumed to be the name of the column.
            If a Column is provided, it is assumed to be a column in the dataset.
            If a Func is provided, it is assumed to be a function returning a value.

    Returns:
        Func: A `Func` object that represents the NOT function.

    Example:
        ```py
        dc.mutate(
            test=not_(C("value") == 5)
        )
        ```

    Notes:
        - The result column will always be of type bool.
    """
    cols, func_args = [], []

    if isinstance(arg, (str, Column, Func)):
        cols.append(arg)
    else:
        func_args.append(arg)

    return _LogicalFunc(
        "not", inner=sql_not, cols=cols, args=func_args, result_type=bool
    )


CoalesceArgT = (
    str | Column | ColumnExpr | Func | int | float | bool | bytes | datetime | None
)


def _arg_is_non_null(arg: Any, signals_schema: "SignalSchema | None") -> bool:
    if _is_null_literal(arg):
        return False
    if isinstance(arg, _COALESCE_SCALAR_LITERALS):
        return True
    if isinstance(arg, BindParameter):
        return (
            not arg.value.is_nullable_result(signals_schema)
            if isinstance(arg.value, Func)
            else arg.value is not None
        )
    if isinstance(arg, Func):
        return not arg.is_nullable_result(signals_schema)
    if isinstance(arg, (str, ColumnElement)):
        return (
            signals_schema is not None
            and not (isinstance(arg, ColumnElement) and _expr_contains_null(arg))
            and not _source_is_nullable(arg, signals_schema)
        )
    return False


class _BinaryLiteral(FunctionElement):
    """Dialect-portable binary literal (``X'...'`` default, ``unhex`` on ClickHouse)."""

    name = "binary_literal"
    type = Binary()
    inherit_cache = False

    def __init__(self, value: bytes) -> None:
        self.hex_value = bytes(value).hex()
        super().__init__()


@compiles(_BinaryLiteral)
def _compile_binary_literal_default(element, compiler, **kwargs):
    return f"X'{element.hex_value}'"


@compiles(_BinaryLiteral, "clickhouse")
def _compile_binary_literal_clickhouse(element, compiler, **kwargs):
    return f"unhex('{element.hex_value}')"


@compiles(_BinaryLiteral, "duckdb")
def _compile_binary_literal_duckdb(element, compiler, **kwargs):
    return f"from_hex('{element.hex_value}')"


class _CoalesceFunc(Func):
    """Portable SQL ``COALESCE(a, b, ...)`` with type and nullability inference."""

    def get_result_type(
        self, signals_schema: "SignalSchema | None" = None
    ) -> "DataType":
        inferred = _merge_value_types(
            self._db_cols,
            signals_schema,
            str_is_col=True,
            err_prefix=f"{self.name}() arguments must have compatible types",
        )
        if inferred is None:
            if signals_schema is None and any(
                not _is_null_literal(arg)
                and isinstance(arg, (str, ColumnElement, Func))
                for arg in self._db_cols
            ):
                raise DataChainColumnError(
                    str(self),
                    "A dataset context is required to infer result type",
                )
            raise DataChainParamsError(
                f"{self.name}() requires at least one non-None argument to infer "
                "result type"
            )
        if _is_non_scalar_type(inferred):
            type_name = getattr(inferred, "__name__", str(inferred))
            raise DataChainParamsError(
                f"{self.name}() requires scalar arguments, got {type_name}"
            )
        return inferred

    def is_nullable_result(
        self,
        signals_schema: "SignalSchema | None",
        col_type: "DataType | None" = None,
    ) -> bool:
        if any(_arg_is_non_null(arg, signals_schema) for arg in self.cols):
            return False
        if signals_schema is None and col_type is None:
            return True
        inner, _ = unwrap_optional(col_type or self.get_result_type(signals_schema))
        return is_nullable_scalar(inner)

    def _resolve_col(
        self,
        col: Any,
        sql_type: Any,
        signals_schema: "SignalSchema | None",
        table: "TableClause | None",
        *,
        string_as_literal: bool = False,
    ) -> Any:
        if col is None:
            return sql_null()
        raw_val = col.value if isinstance(col, BindParameter) else col
        if isinstance(raw_val, datetime):
            return _datetime_literal_expr(raw_val, sql_type=sql_type)
        if isinstance(raw_val, bytes):
            return _BinaryLiteral(raw_val)
        if isinstance(col, _COALESCE_SCALAR_LITERALS):
            resolved: Any = sql_literal(col, type_=python_to_sql(type(col))())
        elif isinstance(col, (Func, ColumnElement)):
            resolved = _resolve_expr_operand(col, signals_schema, table)
        else:
            resolved = super()._resolve_col(
                col,
                sql_type,
                signals_schema,
                table,
                string_as_literal=string_as_literal,
            )
        if isinstance(sql_type, Float) and isinstance(resolved, ColumnElement):
            return _promote_to_float(resolved)
        if (sql_type is Int64 or isinstance(sql_type, Int64)) and isinstance(
            resolved, ColumnElement
        ):
            return _promote_int_expr(resolved, sql_type)
        return resolved


def _build_coalesce(args: tuple[CoalesceArgT, ...], *, name: str) -> Func:
    if len(args) < 2:
        raise DataChainParamsError(f"{name}() requires at least 2 arguments")

    for arg in args:
        if arg is not None and not isinstance(
            arg, (str, ColumnElement, Func, *_COALESCE_SCALAR_LITERALS)
        ):
            raise DataChainParamsError(
                f"{name}() unsupported argument type: {type(arg).__name__}"
            )
        if isinstance(arg, Func) and arg.is_array:
            raise DataChainParamsError(
                f"{name}() requires scalar arguments, got {arg.name}()"
            )

    known_type = _merge_value_types(
        args,
        signals_schema=None,
        str_is_col=True,
        err_prefix=f"{name}() arguments must have compatible types",
    )
    if known_type is not None and _is_non_scalar_type(known_type):
        type_name = getattr(known_type, "__name__", str(known_type))
        raise DataChainParamsError(
            f"{name}() requires scalar arguments, got {type_name}"
        )

    cols: list[Any] = list(args)
    return _CoalesceFunc(name, inner=sa_func.coalesce, cols=cols)


def coalesce(*args: CoalesceArgT) -> Func:
    """
    Returns the first non-NULL value from the given expressions in order.

    For a single fallback default (especially a string default without
    `func.literal(...)`), prefer `func.ifnone(col, default)`.

    Args:
        args (str | Column | ColumnExpr | Func | literal | None): Two or more
            candidate expressions evaluated left-to-right.
            Strings are interpreted as column names; wrap string literals with
            `func.literal(...)`.

    Returns:
        Func: A `Func` object representing SQL `COALESCE(...)`.

    Example:
        ```py
        dc.mutate(
            score=func.coalesce("opt_score", "fallback_score", 0.0),
            label=func.coalesce("opt_label", "alt_label", func.literal("unknown")),
        )
        ```

    Notes:
        - Requires at least 2 arguments.
        - Result type is inferred from the non-`None` arguments (promoting
          mixed `int` and `float` arguments to `float`).
        - Result is non-nullable if any argument is a non-`None` literal or
          a non-nullable column/expression.
        - Replaces SQL `NULL` (`None`) only; to also replace float `NaN` with
          constants, use `DataChain.fillna()`.
    """
    return _build_coalesce(args, name="coalesce")


def ifnone(col: CoalesceArgT, default: CoalesceArgT) -> Func:
    """
    Returns `col` when it is not `None`, otherwise returns `default`.

    This is the two-argument companion to `func.coalesce(...)` (just as
    `func.ifelse(...)` is to `func.case(...)`). A bare string `col` names a
    column, while a bare string `default` is treated as a string literal; pass
    `dc.C("other_col")` to fall back to another column.

    Args:
        col (str | Column | ColumnExpr | Func | literal): Primary column or
            expression to check for `None`.
        default (str | Column | ColumnExpr | Func | literal): Fallback value
            when `col` is `None`. Must not be `None`. Bare strings are treated
            as string literals; wrap column names with `dc.C(...)`.

    Returns:
        Func: A `Func` object representing SQL `COALESCE(col, default)`.

    Example:
        ```py
        dc.mutate(
            score=func.ifnone("opt_score", 0.0),
            label=func.ifnone("opt_label", "unknown"),
            caption=func.ifnone("caption", dc.C("alt_text")),
        )
        ```

    Notes:
        - Replaces SQL `NULL` (`None`) only (preserving `0`, `False`, `""`, and
          float `NaN` on backends where `NaN` is distinct from `NULL`). To
          replace float `NaN` with constants, use `DataChain.fillna()`.
        - For multi-column fallback chains (`a -> b -> c`), use `func.coalesce()`.
    """
    if _is_null_literal(default):
        raise DataChainParamsError("ifnone() default must not be None")
    if isinstance(default, str):
        default = sql_literal(default)
    return _build_coalesce((col, default), name="ifnone")


class _NanToNull(FunctionElement):
    name = "nan_to_null"
    type = Float()
    inherit_cache = True


@compiles(_NanToNull)
def _compile_nan_to_null(element, compiler, **kwargs):
    (col,) = element.clauses
    dialect_name = getattr(compiler.dialect, "name", "unknown")
    if dialect_name == "sqlite":
        return compiler.process(col, **kwargs)
    if dialect_name in ("clickhouse", "default"):
        return compiler.process(
            sql_case((col != col, sql_null()), else_=col),  # noqa: PLR0124
            **kwargs,
        )
    raise NotImplementedError(
        f"Compiler not implemented for {element.name} with dialect {dialect_name!r}"
    )


@compiles(_NanToNull, "duckdb")
def _compile_nan_to_null_duckdb(element, compiler, **kwargs):
    (col,) = element.clauses
    col_sql = compiler.process(col, **{**kwargs, "within_columns_clause": False})
    return f"CASE WHEN isnan({col_sql}) THEN NULL ELSE {col_sql} END"


def _coalesce_literal(
    col: str | Column,
    default: Any,
    result_type: "DataType",
) -> Func:
    """SQL ``COALESCE`` (NaN-aware for float) with non-nullable ``result_type``."""
    lit = sql_literal(default)
    lit.type = python_to_sql(result_type)()
    inner = (
        (lambda c, val: sa_func.coalesce(_NanToNull(c), val))
        if result_type is float
        else sa_func.coalesce
    )
    return Func(
        "coalesce",
        inner=inner,
        cols=[col],
        args=[lit],
        result_type=result_type,
        nullable=False,
    )


def _is_missing_float(col: str | Column) -> Func:
    """True when a float column is SQL NULL or IEEE 754 NaN."""
    return Func(
        "is_missing_float",
        inner=lambda c: sql_case((_NanToNull(c).is_(None), True), else_=False),
        cols=[col],
        result_type=bool,
        nullable=False,
    )
