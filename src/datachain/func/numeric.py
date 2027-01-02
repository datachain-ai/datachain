from typing import TYPE_CHECKING, Any

from sqlalchemy import func as sa_func
from sqlalchemy import literal as sa_literal
from sqlalchemy.sql.elements import BindParameter, ColumnElement

from datachain.lib.data_model import unwrap_optional
from datachain.lib.utils import DataChainParamsError
from datachain.query.schema import Column, ColumnExpr
from datachain.sql.functions import numeric

from .conditional import _arg_is_non_null
from .func import (
    Func,
    _is_null_literal,
    _promote_to_float,
    _resolve_expr_operand,
    infer_col_type,
)

if TYPE_CHECKING:
    from sqlalchemy import TableClause

    from datachain import DataType
    from datachain.lib.signal_schema import SignalSchema

NumArgT = str | Column | ColumnExpr | Func | int | float


def bit_and(*args: str | Column | Func | int) -> Func:
    """
    Returns a function that computes the bitwise AND operation between two values.

    Args:
        args (str | Column | Func | int): Two values to compute
            the bitwise AND operation between.
            If a string is provided, it is assumed to be the name of the column.
            If a Column is provided, it is assumed to be a column.
            If a Func is provided, it is assumed to be a function returning an int.
            If an integer is provided, it is assumed to be a constant value.

    Returns:
        Func: A `Func` object that represents the bitwise AND function.

    Example:
        ```py
        dc.mutate(
            and1=func.bit_and("signal.value", 0x0F),
            and2=func.bit_and(dc.C("signal.value1"), "signal.value2"),
        )
        ```

    Notes:
        - The result column will always be of type int.
    """
    cols, func_args = [], []
    for arg in args:
        if isinstance(arg, int):
            func_args.append(arg)
        else:
            cols.append(arg)

    if len(cols) + len(func_args) != 2:
        raise ValueError("bit_and() requires exactly two arguments")

    return Func(
        "bit_and",
        inner=numeric.bit_and,
        cols=cols,
        args=func_args,
        result_type=int,
    )


def bit_or(*args: str | Column | Func | int) -> Func:
    """
    Returns a function that computes the bitwise OR operation between two values.

    Args:
        args (str | Column | Func | int): Two values to compute
            the bitwise OR operation between.
            If a string is provided, it is assumed to be the name of the column.
            If a Column is provided, it is assumed to be a column.
            If a Func is provided, it is assumed to be a function returning an int.
            If an integer is provided, it is assumed to be a constant value.

    Returns:
        Func: A `Func` object that represents the bitwise OR function.

    Example:
        ```py
        dc.mutate(
            or1=func.bit_or("signal.value", 0x0F),
            or2=func.bit_or(dc.C("signal.value1"), "signal.value2"),
        )
        ```

    Notes:
        - The result column will always be of type int.
    """
    cols, func_args = [], []
    for arg in args:
        if isinstance(arg, int):
            func_args.append(arg)
        else:
            cols.append(arg)

    if len(cols) + len(func_args) != 2:
        raise ValueError("bit_or() requires exactly two arguments")

    return Func(
        "bit_or",
        inner=numeric.bit_or,
        cols=cols,
        args=func_args,
        result_type=int,
    )


def bit_xor(*args: str | Column | Func | int) -> Func:
    """
    Returns a function that computes the bitwise XOR operation between two values.

    Args:
        args (str | Column | Func | int): Two values to compute
            the bitwise XOR operation between.
            If a string is provided, it is assumed to be the name of the column.
            If a Column is provided, it is assumed to be a column.
            If a Func is provided, it is assumed to be a function returning an int.
            If an integer is provided, it is assumed to be a constant value.

    Returns:
        Func: A `Func` object that represents the bitwise XOR function.

    Example:
        ```py
        dc.mutate(
            xor1=func.bit_xor("signal.value", 0x0F),
            xor2=func.bit_xor(dc.C("signal.value1"), "signal.value2"),
        )
        ```

    Notes:
        - The result column will always be of type int.
    """
    cols, func_args = [], []
    for arg in args:
        if isinstance(arg, int):
            func_args.append(arg)
        else:
            cols.append(arg)

    if len(cols) + len(func_args) != 2:
        raise ValueError("bit_xor() requires exactly two arguments")

    return Func(
        "bit_xor",
        inner=numeric.bit_xor,
        cols=cols,
        args=func_args,
        result_type=int,
    )


def int_hash_64(col: str | Column | Func | int) -> Func:
    """
    Returns a function that computes the 64-bit hash of an integer.

    Args:
        col (str | Column | Func | int): Integer to compute the hash of.
            If a string is provided, it is assumed to be the name of the column.
            If a Column is provided, it is assumed to be a column.
            If a Func is provided, it is assumed to be a function returning an int.
            If an int is provided, it is assumed to be an int literal.

    Returns:
        Func: A `Func` object that represents the 64-bit hash function.

    Example:
        ```py
        dc.mutate(
            val_hash=func.int_hash_64("val"),
            val_hash2=func.int_hash_64(dc.C("val2")),
        )
        ```

    Notes:
        - The result column will always be of type int.
    """
    cols, args = [], []
    if isinstance(col, int):
        args.append(col)
    else:
        cols.append(col)

    return Func(
        "int_hash_64", inner=numeric.int_hash_64, cols=cols, args=args, result_type=int
    )


def bit_hamming_distance(*args: str | Column | Func | int) -> Func:
    """
    Returns a function that computes the Hamming distance between two integers.

    The Hamming distance is the number of positions at which the corresponding bits
    are different. This function returns the dissimilarity between the integers,
    where 0 indicates identical integers and values closer to the number of bits
    in the integer indicate higher dissimilarity.

    Args:
        args (str | Column | Func | int): Two integers to compute
            the Hamming distance between.
            If a string is provided, it is assumed to be the name of the column.
            If a Column is provided, it is assumed to be a column.
            If a Func is provided, it is assumed to be a function returning an int.
            If an int is provided, it is assumed to be an integer literal.

    Returns:
        Func: A `Func` object that represents the Hamming distance function.

    Example:
        ```py
        dc.mutate(
            hd1=func.bit_hamming_distance("signal.value1", "signal.value2"),
            hd2=func.bit_hamming_distance(dc.C("signal.value1"), 0x0F),
        )
        ```

    Notes:
        - The result column will always be of type int.
    """
    cols, func_args = [], []
    for arg in args:
        if isinstance(arg, int):
            func_args.append(arg)
        else:
            cols.append(arg)

    if len(cols) + len(func_args) != 2:
        raise ValueError("bit_hamming_distance() requires exactly two arguments")

    return Func(
        "bit_hamming_distance",
        inner=numeric.bit_hamming_distance,
        cols=cols,
        args=func_args,
        result_type=int,
    )


def _validate_numeric_arg(arg: Any, role: str, *, allow_none: bool = False) -> None:
    if allow_none and arg is None:
        return
    if isinstance(arg, bool):
        raise DataChainParamsError(
            f"safe_divide() '{role}' must be numeric (int or float), got bool"
        )
    if not isinstance(arg, (str, ColumnElement, Func, int, float)):
        raise DataChainParamsError(
            f"safe_divide() '{role}' must be a numeric column, expression, or "
            f"literal, got {type(arg).__name__}"
        )
    if (
        isinstance(arg, BindParameter)
        and arg.value is not None
        and (
            isinstance(arg.value, bool) or not isinstance(arg.value, (int, float, Func))
        )
    ):
        raise DataChainParamsError(
            f"safe_divide() '{role}' must be numeric (int or float), "
            f"got {type(arg.value).__name__}"
        )
    if isinstance(arg, Func) and arg.result_type is not None:
        inner, _ = unwrap_optional(arg.result_type)
        if inner not in (int, float):
            type_name = getattr(inner, "__name__", str(inner))
            raise DataChainParamsError(
                f"safe_divide() '{role}' must be numeric (int or float), "
                f"got {type_name}"
            )


class _SafeDivideFunc(Func):
    """Portable float division returning ``default`` (or ``None``) on zero/NULL."""

    def __init__(
        self,
        num: NumArgT,
        denom: NumArgT,
        default: NumArgT | None = None,
    ) -> None:
        self._has_default = not _is_null_literal(default)
        cols: list[Any] = [num, denom, default] if self._has_default else [num, denom]
        super().__init__(
            "safe_divide",
            inner=sa_func.divide,
            cols=cols,
            result_type=float,
        )

    def _validate_sql_func_columns(
        self,
        signals_schema: "SignalSchema | None",
    ) -> None:
        super()._validate_sql_func_columns(signals_schema)
        if signals_schema is None:
            return
        db_cols: Any = self._db_cols
        for role, arg in zip(("num", "denom", "default"), db_cols, strict=False):
            if _is_null_literal(arg) or (
                isinstance(arg, (int, float)) and not isinstance(arg, bool)
            ):
                continue
            col_type = infer_col_type(signals_schema, arg)
            inner, _ = unwrap_optional(col_type)
            if inner not in (int, float):
                type_name = getattr(inner, "__name__", str(inner))
                raise DataChainParamsError(
                    f"safe_divide() '{role}' must be numeric (int or float), "
                    f"got {type_name}"
                )

    def is_nullable_result(
        self,
        signals_schema: "SignalSchema | None",
        col_type: "DataType | None" = None,
    ) -> bool:
        if not self._has_default:
            return True
        return not _arg_is_non_null(self.cols[2], signals_schema)

    def _resolve_col(
        self,
        col: Any,
        sql_type: Any,
        signals_schema: "SignalSchema | None",
        table: "TableClause | None",
        *,
        string_as_literal: bool = False,
    ) -> Any:
        if isinstance(col, (int, float)) and not isinstance(col, bool):
            return sa_literal(col)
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
        quotient: Any = sa_func.divide(cols[0], sa_func.nullif(cols[1], 0))
        if not self._has_default:
            return quotient
        return sa_func.coalesce(quotient, _promote_to_float(cols[2]))


def safe_divide(
    num: NumArgT,
    denom: NumArgT,
    default: NumArgT | None = None,
) -> Func:
    """
    Divide ``num`` by ``denom`` as floating-point, returning ``default`` (or
    ``None``) whenever the division is undefined (``denom == 0``,
    ``denom IS NULL``, or ``num IS NULL``).

    Args:
        num (str | Column | ColumnExpr | Func | int | float): Numerator column,
            expression, or numeric literal.
        denom (str | Column | ColumnExpr | Func | int | float): Denominator
            column, expression, or numeric literal.
        default (str | Column | ColumnExpr | Func | int | float | None, optional):
            Fallback value returned when ``denom`` is zero or either operand is
            ``None``. Defaults to ``None``.

    Returns:
        Func: A `Func` object representing portable float safe division.

    Example:
        ```py
        dc.group_by(
            n=func.count(),
            n_ok=func.count(where=dc.C("passed")),
            pass_rate=func.safe_divide("n_ok", "n", default=0.0),
            partition_by="model",
        )
        ```

    Notes:
        - Always performs floating-point division (``safe_divide(1, 2) == 0.5``).
        - Result type is ``float`` when ``default`` is a non-null literal or
          non-nullable expression, and ``float | None`` when ``default`` is
          ``None`` or nullable.
    """
    _validate_numeric_arg(num, "num")
    _validate_numeric_arg(denom, "denom")
    _validate_numeric_arg(default, "default", allow_none=True)
    return _SafeDivideFunc(num, denom, default)
