from typing import TYPE_CHECKING, Any

from sqlalchemy import Float as sa_Float
from sqlalchemy import and_ as sql_and
from sqlalchemy import case as sql_case
from sqlalchemy import cast as sa_cast
from sqlalchemy import literal as sa_literal
from sqlalchemy import not_ as sql_not
from sqlalchemy import or_ as sql_or
from sqlalchemy import true as sql_true
from sqlalchemy.sql.elements import BindParameter, ColumnElement

from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.data_model import NULLABLE_SCALARS, unwrap_optional
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.schema import Column, ColumnExpr
from datachain.sql.functions import conditional
from datachain.sql.types import Float as DCFloat
from datachain.sql.types import SQLType

from .func import (
    Func,
    _merge_operand_types,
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

    # isnone is always True/False, never NULL.
    _nullable = False

    def _tag_column(
        self,
        tag_path: str,
        label: str | None,
        table: "TableClause | None",
        signals_schema: "SignalSchema | None" = None,
    ) -> Column:
        tag = Column(tag_path)
        tag.table = table
        func_col = sql_case((tag.is_(None), True), else_=False)
        return self._finalize_column(
            func_col, python_to_sql(bool), label, signals_schema
        )


def _cast_to_float(val: Any, sql_type: Any) -> Any:
    raw = val.value if isinstance(val, BindParameter) else val
    if isinstance(raw, int) and not isinstance(raw, bool):
        return sa_literal(float(raw), type_=sql_type)
    if isinstance(val, ColumnElement) and not isinstance(
        getattr(val, "type", None), (DCFloat, sa_Float)
    ):
        target = (
            SQLType.as_nullable(sql_type)
            if getattr(getattr(val, "type", None), "dc_nullable", False)
            else sql_type
        )
        return sa_cast(val, target)
    return val


def _expr_or_literal_type(
    val: Any, signals_schema: "SignalSchema | None" = None
) -> "DataType | None":
    from enum import Enum

    if isinstance(val, Func):
        return (
            val.get_result_type(signals_schema)
            if signals_schema is not None
            else val.result_type
        )
    if isinstance(val, ColumnElement):
        if signals_schema is None:
            return None
        if isinstance(val, BindParameter) and not isinstance(val.value, Func):
            return None if val.value is None else type(val.value)
        return infer_col_type(signals_schema, val)
    return type(val.value) if isinstance(val, Enum) else type(val)


class _CaseFunc(Func):
    """``case`` preserves nullable return values, unmatched rows, and mixed
    int/float numeric widening."""

    def get_result_type(
        self, signals_schema: "SignalSchema | None" = None
    ) -> "DataType":
        if signals_schema is None:
            return super().get_result_type(None)
        values = [b[1] for b in self.cols if isinstance(b, tuple)]
        if (else_val := self.kwargs.get("else_")) is not None:
            values.append(else_val)
        resolved = [
            t
            for val in values
            if (t := _expr_or_literal_type(val, signals_schema)) is not None
        ]
        if resolved:
            inners = {unwrap_optional(t)[0] for t in resolved}
            if inners <= {int, float} and float in inners:
                is_opt = any(unwrap_optional(t)[1] for t in resolved)
                return (float | None) if is_opt else float  # type: ignore[return-value]
            if self.result_type is not None:
                return self.result_type
            return resolved[0]
        return super().get_result_type(signals_schema)

    def _build_func_col(
        self,
        cols: list[Any],
        args: list[Any],
        kwargs: dict[str, Any],
        col_type: "DataType",
        sql_type: Any,
    ) -> Any:
        if isinstance(sql_type, DCFloat):
            cols = [(c, _cast_to_float(v, sql_type)) for c, v in cols]
            if "else_" in kwargs and kwargs["else_"] is not None:
                kwargs = {**kwargs, "else_": _cast_to_float(kwargs["else_"], sql_type)}
        return super()._build_func_col(cols, args, kwargs, col_type, sql_type)

    def is_nullable_result(
        self,
        signals_schema: "SignalSchema | None",
        col_type: "DataType | None" = None,
    ) -> bool:
        if self.kwargs.get("else_") is None:
            return True
        if signals_schema is None:
            return False
        inner, _ = unwrap_optional(col_type or self.get_result_type(signals_schema))
        values = [
            self.kwargs["else_"],
            *(b[1] for b in self.cols if isinstance(b, tuple)),
        ]
        return inner in NULLABLE_SCALARS and any(
            isinstance(value, (ColumnExpr, Func))
            and _source_is_nullable(value, signals_schema)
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
    """Result type follows all input columns and literal/expression args,
    promoting mixed int/float inputs to float instead of keeping int."""

    def get_result_type(
        self, signals_schema: "SignalSchema | None" = None
    ) -> "DataType":
        merged: DataType | None = None
        if signals_schema is not None and self._db_cols:
            merged = self._result_type_from_db_cols(signals_schema)
        for arg in self.args:
            if arg is None:
                continue
            arg_type = _expr_or_literal_type(arg, signals_schema)
            if arg_type is None:
                continue
            if merged is None:
                merged = arg_type
            else:
                promoted = _merge_operand_types(merged, arg_type)
                if promoted is not None:
                    merged = promoted
                elif signals_schema is not None and self._db_cols:
                    raise DataChainColumnError(
                        str(self),
                        "Columns must have the same type to infer result type",
                    )
        if merged is not None:
            return merged
        return super().get_result_type(signals_schema)

    def _build_func_col(
        self,
        cols: list[Any],
        args: list[Any],
        kwargs: dict[str, Any],
        col_type: "DataType",
        sql_type: Any,
    ) -> Any:
        if isinstance(sql_type, DCFloat):
            cols = [_cast_to_float(c, sql_type) for c in cols]
            args = [_cast_to_float(a, sql_type) for a in args]
        return super()._build_func_col(cols, args, kwargs, col_type, sql_type)

    def is_nullable_result(
        self,
        signals_schema: "SignalSchema | None",
        col_type: "DataType | None" = None,
    ) -> bool:
        if super().is_nullable_result(signals_schema, col_type):
            return True
        if signals_schema is None:
            return False
        inner, _ = unwrap_optional(col_type or self.get_result_type(signals_schema))
        return inner in NULLABLE_SCALARS and any(
            _source_is_nullable(arg, signals_schema)
            for arg in self.args
            if isinstance(arg, (ColumnElement, Func))
        )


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

    type_: Any = None
    has_dynamic = False

    def _combine_static(val: Any) -> None:
        nonlocal type_, has_dynamic
        arg_type = _expr_or_literal_type(val)
        if arg_type is None:
            has_dynamic = True
            return
        if arg_type not in supported_types:
            raise DataChainParamsError(
                f"Only python literals ({supported_types}) are supported for values"
            )
        if type_ is None:
            type_ = arg_type
        elif arg_type != type_:
            if {type_, arg_type} == {int, float}:
                type_ = float
            else:
                raise DataChainParamsError(
                    "Statement values must be of the same type, "
                    f"got {type_} and {arg_type}"
                )

    if else_ is not None:
        _combine_static(else_)
    for arg in args:
        _combine_static(arg[1])

    kwargs = {"else_": else_}

    return _CaseFunc(
        "case",
        inner=sql_case,
        cols=args,
        kwargs=kwargs,
        result_type=None if has_dynamic else type_,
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
