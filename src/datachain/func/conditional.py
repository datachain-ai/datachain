from enum import Enum
from typing import TYPE_CHECKING, Any

from sqlalchemy import Float as sa_Float
from sqlalchemy import Numeric as sa_Numeric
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
from sqlalchemy.sql.sqltypes import NullType

from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.utils import DataChainParamsError
from datachain.query.schema import Column, ColumnExpr
from datachain.sql.functions import conditional
from datachain.sql.types import Float, SQLType

from .binder import ExprBinder
from .func import (
    Func,
    _split_func_args,
    _TagAwareFunc,
    _unify_types,
)

if TYPE_CHECKING:
    from datachain import DataType

CaseT = int | float | complex | bool | str | Func | ColumnExpr


def _literal_type(val: object) -> Any:
    return type(val.value) if isinstance(val, Enum) else type(val)


def _case_val_type(val: object, binder: ExprBinder) -> Any:
    if val is None:
        return None
    if isinstance(val, (ColumnExpr, Func)):
        if binder.schema is None:
            return val.get_result_type(None) if isinstance(val, Func) else None
        t = binder.type_of(val)
        return None if t is Any else t  # type: ignore[comparison-overlap]
    return _literal_type(val)


def _case_mismatch(a: "DataType", b: "DataType") -> DataChainParamsError:
    return DataChainParamsError(
        f"Statement values must be of the same type, got {a} and {b}"
    )


def _promote_to_float(raw: Any, resolved: Any, binder: ExprBinder) -> Any:
    if isinstance(resolved, int) and not isinstance(resolved, bool):
        return float(resolved)
    if isinstance(resolved, ColumnElement) and not isinstance(
        resolved.type, (Float, sa_Float, sa_Numeric, NullType)
    ):
        if (
            isinstance(resolved, BindParameter)
            and resolved.callable is None
            and isinstance(resolved.value, int)
            and not isinstance(resolved.value, bool)
        ):
            return sql_literal(float(resolved.value), type_=Float())
        is_null = (
            binder.without_assumed().can_be_null(raw)
            if isinstance(raw, (str, ColumnExpr, Func))
            else bool(getattr(resolved.type, "dc_nullable", False))
        )
        return sql_cast(resolved, SQLType.as_nullable(Float) if is_null else Float())
    return resolved


class _CaseFunc(Func):
    """``case`` preserves nullable return values and unmatched rows."""

    def _branch_values(self) -> list[Any]:
        vals = [b[1] for b in self.cols if isinstance(b, tuple)]
        if (else_val := self.kwargs.get("else_")) is not None:
            vals.append(else_val)
        return vals

    def _infer_result_type(self, binder: ExprBinder) -> "DataType":
        types = [
            t
            for v in self._branch_values()
            if (t := _case_val_type(v, binder)) is not None
        ]
        if not types:
            raise DataChainParamsError("Cannot infer type of case() expression")
        return _unify_types(types, on_mismatch=_case_mismatch)

    def _can_be_null(self, binder: ExprBinder) -> bool:
        if self.kwargs.get("else_") is None or any(
            v is None for v in self._branch_values()
        ):
            return True
        if binder.schema is None:
            return False
        return any(
            isinstance(v, (ColumnExpr, Func)) and binder.can_be_null(v)
            for v in self._branch_values()
        )

    def _build_func_col(
        self,
        cols: list[Any],
        args: list[Any],
        kwargs: dict[str, Any],
        sql_type: Any,
        binder: ExprBinder,
    ) -> Any:
        if isinstance(sql_type, Float):
            cols = [
                (
                    cond,
                    _promote_to_float(
                        raw[1] if isinstance(raw, tuple) else raw, val, binder
                    ),
                )
                for raw, (cond, val) in zip(self.cols, cols, strict=True)
            ]
            if "else_" in kwargs and kwargs["else_"] is not None:
                kwargs = {
                    **kwargs,
                    "else_": _promote_to_float(
                        self.kwargs.get("else_"), kwargs["else_"], binder
                    ),
                }
        return super()._build_func_col(cols, args, kwargs, sql_type, binder)


class _GreatestLeastFunc(Func):
    """Result type follows the input columns when a schema is available, so a
    string result isn't mis-declared as int (returned as bytes on ClickHouse)."""

    def _infer_result_type(self, binder: ExprBinder) -> "DataType":
        if self.cols and binder.schema is None:
            return super()._infer_result_type(binder)
        types: list[DataType] = [type(a) for a in self.args]
        if binder.schema is not None:
            types.extend(
                t for col in self.cols if (t := binder.type_of(col)) is not Any
            )
        if not types:
            return super()._infer_result_type(binder)
        return _unify_types(
            types,
            on_mismatch=lambda _a, _b: DataChainParamsError(
                f"{self}: Columns must have the same type to infer result type"
            ),
        )

    def _build_func_col(
        self,
        cols: list[Any],
        args: list[Any],
        kwargs: dict[str, Any],
        sql_type: Any,
        binder: ExprBinder,
    ) -> Any:
        if isinstance(sql_type, Float):
            cols = [
                _promote_to_float(raw, val, binder)
                for raw, val in zip(self.cols, cols, strict=True)
            ]
            args = [_promote_to_float(a, a, binder) for a in args]
        return super()._build_func_col(cols, args, kwargs, sql_type, binder)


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
    cols, func_args = _split_func_args(*args)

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
    cols, func_args = _split_func_args(*args)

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

    lit_types = [
        _literal_type(v)
        for v in (*(a[1] for a in args), else_)
        if v is not None and not isinstance(v, (ColumnExpr, Func))
    ]
    for t in lit_types:
        if t not in supported_types:
            raise DataChainParamsError(
                f"Only python literals ({supported_types}) are supported for values"
            )
    type_ = _unify_types(lit_types, on_mismatch=_case_mismatch) if lit_types else None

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
    return _TagAwareFunc(
        "isnone",
        inner=lambda c: sql_case(
            (c.is_(None) if c is not None else sql_true(), True), else_=False
        ),
        cols=[col],
        result_type=bool,
        nullable=False,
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
    cols, func_args = _split_func_args(*args)
    return Func("or", inner=sql_or, cols=cols, args=func_args, result_type=bool)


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
    cols, func_args = _split_func_args(*args)
    return Func("and", inner=sql_and, cols=cols, args=func_args, result_type=bool)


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
    cols, func_args = _split_func_args(arg)
    return Func("not", inner=sql_not, cols=cols, args=func_args, result_type=bool)


class _NanToNull(FunctionElement):
    name = "nan_to_null"
    type = Float()
    inherit_cache = True


@compiles(_NanToNull)
def _compile_nan_to_null(element, compiler, **kwargs):
    (col,) = element.clauses
    return compiler.process(
        sql_case((col != col, sql_null()), else_=col),  # noqa: PLR0124
        **kwargs,
    )


@compiles(_NanToNull, "sqlite")
def _compile_nan_to_null_sqlite(element, compiler, **kwargs):
    (col,) = element.clauses
    return compiler.process(col, **kwargs)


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
