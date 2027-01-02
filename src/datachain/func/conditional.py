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
from sqlalchemy.sql import func as sa_func
from sqlalchemy.sql.elements import BindParameter, ColumnElement

from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.schema import Column, ColumnExpr
from datachain.sql.functions import conditional
from datachain.sql.functions.conditional import (
    BinaryLiteral as _BinaryLiteral,
)
from datachain.sql.functions.conditional import (
    NanToNull as _NanToNull,
)
from datachain.sql.sa_compat import is_null_literal
from datachain.sql.types import Float, Int64, SQLType

from .aggregate import _datetime_literal_expr, _is_non_scalar_type
from .binder import ExprBinder, promote_to_float
from .func import (
    Func,
    _split_func_args,
    _TagAwareFunc,
    _unify_types,
)

if TYPE_CHECKING:
    from datachain import DataType

CaseT = int | float | complex | bool | str | Func | ColumnExpr
_COALESCE_SCALAR_LITERALS = (bool, int, float, bytes, datetime)


def _literal_type(val: object) -> Any:
    return type(val.value) if isinstance(val, Enum) else type(val)


def _val_type(val: object, binder: ExprBinder, *, str_is_col: bool = False) -> Any:
    if isinstance(val, BindParameter) and isinstance(val.value, Func):
        val = val.value
    if is_null_literal(val):
        return None
    if isinstance(val, Func):
        t = val.result_type if binder.schema is None else binder.func_type(val)
        return None if t is Any else t  # type: ignore[comparison-overlap]
    if isinstance(val, ColumnExpr) or (str_is_col and isinstance(val, str)):
        if binder.schema is None:
            return (
                _literal_type(val.value)
                if isinstance(val, BindParameter) and val.callable is None
                else None
            )
        t = binder.type_of(val)
        return None if t is Any else t  # type: ignore[comparison-overlap]
    return _literal_type(val)


def _case_mismatch(a: "DataType", b: "DataType") -> DataChainParamsError:
    return DataChainParamsError(
        f"Statement values must be of the same type, got {a} and {b}"
    )


def _promote_branch(raw: Any, resolved: Any, binder: ExprBinder) -> Any:
    if is_null_literal(resolved):
        return sql_null() if resolved is None else resolved
    is_null = isinstance(raw, (str, ColumnExpr, Func)) and (
        binder.without_assumed().can_be_null(raw)
    )
    return promote_to_float(resolved, nullable=is_null)


def _promote_int_expr(
    raw: Any, resolved: Any, sql_type: Any, binder: ExprBinder
) -> Any:
    """Cast computed integer expressions (``UInt64`` on ClickHouse) to ``Int64``."""
    if is_null_literal(resolved):
        return sql_null() if resolved is None else resolved
    if isinstance(resolved, ColumnElement) and not isinstance(
        resolved, (Column, BindParameter)
    ):
        is_null = isinstance(raw, (str, ColumnExpr, Func)) and (
            binder.without_assumed().can_be_null(raw)
        )
        return sql_cast(
            resolved, SQLType.as_nullable(sql_type) if is_null else sql_type
        )
    return resolved


class _CaseFunc(Func):
    """``case`` preserves nullable return values and unmatched rows."""

    def _branch_values(self) -> list[Any]:
        return [
            *(b[1] for b in self.cols if isinstance(b, tuple)),
            self.kwargs.get("else_"),
        ]

    def _infer_result_type(self, binder: ExprBinder) -> "DataType":
        values = self._branch_values()
        types = [t for v in values if (t := _val_type(v, binder)) is not None]
        if not types:
            raise DataChainParamsError("Cannot infer type of case() expression")
        inferred = _unify_types(types, on_mismatch=_case_mismatch)
        if _is_non_scalar_type(inferred) and any(is_null_literal(v) for v in values):
            type_name = getattr(inferred, "__name__", str(inferred))
            raise DataChainParamsError(
                f"case() with non-scalar type {type_name} requires a non-None "
                "else_ and non-None branch values"
            )
        return inferred

    def _can_be_null(self, binder: ExprBinder) -> bool:
        values = self._branch_values()
        if any(is_null_literal(v) for v in values):
            return True
        if binder.schema is None:
            return False
        return any(
            isinstance(v, (ColumnExpr, Func)) and binder.can_be_null(v) for v in values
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
                    _promote_branch(
                        raw[1] if isinstance(raw, tuple) else raw, val, binder
                    ),
                )
                for raw, (cond, val) in zip(self.cols, cols, strict=True)
            ]
            if "else_" in kwargs and kwargs["else_"] is not None:
                kwargs = {
                    **kwargs,
                    "else_": _promote_branch(
                        self.kwargs.get("else_"), kwargs["else_"], binder
                    ),
                }
        elif sql_type is Int64 or isinstance(sql_type, Int64):
            cols = [
                (
                    cond,
                    _promote_int_expr(
                        raw[1] if isinstance(raw, tuple) else raw, val, sql_type, binder
                    ),
                )
                for raw, (cond, val) in zip(self.cols, cols, strict=True)
            ]
            if "else_" in kwargs and kwargs["else_"] is not None:
                kwargs = {
                    **kwargs,
                    "else_": _promote_int_expr(
                        self.kwargs.get("else_"), kwargs["else_"], sql_type, binder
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
                _promote_branch(raw, val, binder)
                for raw, val in zip(self.cols, cols, strict=True)
            ]
            args = [_promote_branch(a, a, binder) for a in args]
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
        if not is_null_literal(v) and not isinstance(v, (ColumnExpr, Func))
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


CoalesceArgT = (
    str | Column | ColumnExpr | Func | int | float | bool | bytes | datetime | None
)


def _arg_is_non_null(arg: Any, binder: ExprBinder) -> bool:
    if is_null_literal(arg):
        return False
    if isinstance(arg, _COALESCE_SCALAR_LITERALS):
        return True
    if isinstance(arg, BindParameter):
        if isinstance(arg.value, Func):
            return not binder.can_be_null(arg.value)
        return arg.callable is None and arg.value is not None
    if isinstance(arg, (str, ColumnElement, Func)):
        return binder.schema is not None and not binder.can_be_null(arg)
    return False


class _CoalesceFunc(Func):
    """Portable SQL ``COALESCE(a, b, ...)`` with type and nullability inference."""

    def _infer_result_type(self, binder: ExprBinder) -> "DataType":
        types = [
            t
            for arg in self.cols
            if (t := _val_type(arg, binder, str_is_col=True)) is not None
        ]
        if not types:
            if binder.schema is None and any(
                not is_null_literal(arg) and isinstance(arg, (str, ColumnElement, Func))
                for arg in self.cols
            ):
                raise DataChainColumnError(
                    str(self),
                    "A dataset context is required to infer result type",
                )
            raise DataChainParamsError(
                f"{self.name}() requires at least one non-None argument to infer "
                "result type"
            )
        inferred = _unify_types(
            types,
            on_mismatch=lambda a, b: DataChainParamsError(
                f"{self.name}() arguments must have compatible types, got {a} and {b}"
            ),
        )
        if _is_non_scalar_type(inferred):
            type_name = getattr(inferred, "__name__", str(inferred))
            raise DataChainParamsError(
                f"{self.name}() requires scalar arguments, got {type_name}"
            )
        return inferred

    def _can_be_null(self, binder: ExprBinder) -> bool:
        return not any(_arg_is_non_null(arg, binder) for arg in self.cols)

    def _resolve_col(
        self,
        col: Any,
        sql_type: Any,
        binder: ExprBinder,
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
        else:
            resolved = super()._resolve_col(
                col, sql_type, binder, string_as_literal=string_as_literal
            )
        if isinstance(sql_type, Float) and isinstance(resolved, ColumnElement):
            return _promote_branch(col, resolved, binder)
        if (sql_type is Int64 or isinstance(sql_type, Int64)) and isinstance(
            resolved, ColumnElement
        ):
            return _promote_int_expr(col, resolved, sql_type, binder)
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

    empty_binder = ExprBinder(None)
    known = [
        t
        for arg in args
        if (t := _val_type(arg, empty_binder, str_is_col=True)) is not None
    ]
    if known:
        known_type = _unify_types(
            known,
            on_mismatch=lambda a, b: DataChainParamsError(
                f"{name}() arguments must have compatible types, got {a} and {b}"
            ),
        )
        if _is_non_scalar_type(known_type):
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
    if is_null_literal(default):
        raise DataChainParamsError("ifnone() default must not be None")
    if isinstance(default, str):
        default = sql_literal(default)
    return _build_coalesce((col, default), name="ifnone")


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
