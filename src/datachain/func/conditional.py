from typing import TYPE_CHECKING, Any

from sqlalchemy import and_ as sql_and
from sqlalchemy import case as sql_case
from sqlalchemy import not_ as sql_not
from sqlalchemy import or_ as sql_or
from sqlalchemy import true as sql_true

from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.data_model import NULLABLE_SCALARS, unwrap_optional
from datachain.lib.utils import DataChainParamsError
from datachain.query.schema import Column, ColumnExpr
from datachain.sql.functions import conditional

from .func import (
    Func,
    _memo_get,
    _source_is_nullable,
    _TagAwareFunc,
    _unify_types,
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


def _case_val_type(
    val: object,
    signals_schema: "SignalSchema | None",
    *,
    allow_missing_schema: bool = False,
) -> Any:
    from enum import Enum

    if isinstance(val, (ColumnExpr, Func)):
        if signals_schema is None:
            return (
                val.get_result_type(None)
                if allow_missing_schema and isinstance(val, Func)
                else None
            )
        t = infer_col_type(signals_schema, val)
        return None if t is Any else t  # type: ignore[comparison-overlap]
    return type(val.value) if isinstance(val, Enum) else type(val)


class _CaseFunc(Func):
    """``case`` preserves nullable return values and unmatched rows."""

    def get_result_type(
        self, signals_schema: "SignalSchema | None" = None
    ) -> "DataType":
        def _calc() -> "DataType":
            vals = [b[1] for b in self.cols if isinstance(b, tuple)]
            if (else_val := self.kwargs.get("else_")) is not None:
                vals.append(else_val)
            types = [
                t
                for v in vals
                if (t := _case_val_type(v, signals_schema, allow_missing_schema=True))
                is not None
            ]
            if not types:
                if self.result_type is not None:
                    return self.result_type
                raise DataChainParamsError("Cannot infer type of case() expression")
            return _unify_types(
                types,
                on_mismatch=lambda a, b: DataChainParamsError(
                    f"Statement values must be of the same type, got {a} and {b}"
                ),
            )

        return _memo_get(signals_schema, "type", id(self), _calc)

    def is_nullable_result(
        self,
        signals_schema: "SignalSchema | None",
        col_type: "DataType | None" = None,
    ) -> bool:
        def _calc() -> bool:
            if self.kwargs.get("else_") is None:
                return True
            if signals_schema is None:
                return False
            inner, _ = unwrap_optional(col_type or self.get_result_type(signals_schema))
            vals = [
                self.kwargs["else_"],
                *(b[1] for b in self.cols if isinstance(b, tuple)),
            ]
            return inner in NULLABLE_SCALARS and any(
                isinstance(v, (ColumnExpr, Func))
                and _source_is_nullable(v, signals_schema)
                for v in vals
            )

        return _memo_get(signals_schema, "null", id(self), _calc)


class _LogicalFunc(Func):
    """``and_``/``or_``/``not_`` are nullable when any operand is (three-valued
    logic). Operands may be ``ColumnExpr`` in ``args``, so check ``cols`` too."""

    def is_nullable_result(
        self,
        signals_schema: "SignalSchema | None",
        col_type: "DataType | None" = None,
    ) -> bool:
        return signals_schema is not None and any(
            _source_is_nullable(op, signals_schema) for op in (*self.cols, *self.args)
        )


class _GreatestLeastFunc(Func):
    """Result type follows the input columns when a schema is available, so a
    string result isn't mis-declared as int (returned as bytes on ClickHouse)."""

    def get_result_type(
        self, signals_schema: "SignalSchema | None" = None
    ) -> "DataType":
        def _calc() -> "DataType":
            types: list[DataType] = [type(a) for a in self.args]
            if signals_schema is not None and self.cols:
                types.extend(
                    t
                    for col in self.cols
                    if (t := infer_col_type(signals_schema, col)) is not Any
                )
            elif not self.cols and types:
                pass
            else:
                return super(_GreatestLeastFunc, self).get_result_type(signals_schema)
            return _unify_types(
                types,
                on_mismatch=lambda _a, _b: DataChainParamsError(
                    f"{self}: Columns must have the same type to infer result type"
                ),
            )

        return _memo_get(signals_schema, "type", id(self), _calc)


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
        if isinstance(arg, (str, ColumnExpr, Func)):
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
        if isinstance(arg, (str, ColumnExpr, Func)):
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

    lit_types = [
        t
        for v in (*(a[1] for a in args), else_)
        if v is not None and (t := _case_val_type(v, None)) is not None
    ]
    for t in lit_types:
        if t not in supported_types:
            raise DataChainParamsError(
                f"Only python literals ({supported_types}) are supported for values"
            )
    type_ = (
        _unify_types(
            lit_types,
            on_mismatch=lambda a, b: DataChainParamsError(
                f"Statement values must be of the same type, got {a} and {b}"
            ),
        )
        if lit_types
        else None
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
    return _IsNoneFunc(
        "isnone",
        inner=lambda c: sql_case(
            (c.is_(None) if c is not None else sql_true(), True), else_=False
        ),
        cols=[col],
        result_type=bool,
    )


def _split_bool_args(*args: object) -> tuple[list[Any], list[Any]]:
    cols: list[Any] = []
    func_args: list[Any] = []
    for arg in args:
        (cols if isinstance(arg, (str, ColumnExpr, Func)) else func_args).append(arg)
    return cols, func_args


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
    cols, func_args = _split_bool_args(*args)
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
    cols, func_args = _split_bool_args(*args)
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
    cols, func_args = _split_bool_args(arg)
    return _LogicalFunc(
        "not", inner=sql_not, cols=cols, args=func_args, result_type=bool
    )
