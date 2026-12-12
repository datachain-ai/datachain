from typing import TYPE_CHECKING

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

from .func import Func, _source_is_nullable, _TagAwareFunc, infer_col_type

if TYPE_CHECKING:
    from sqlalchemy import TableClause

    from datachain import DataType
    from datachain.lib.signal_schema import SignalSchema

CaseT = int | float | complex | bool | str | Func | ColumnExpr


class _IsNoneFunc(_TagAwareFunc):
    """``isnone``: a tagged union is None when its ``_type_tag`` is NULL; any other
    column is plain ``col IS NULL``."""

    def _can_evaluate_null(self, signals_schema: "SignalSchema | None") -> bool:
        return False

    def _compute_is_nullable(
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


class _CaseFunc(Func):
    """``case`` preserves nullable return values and unmatched rows."""

    def _can_evaluate_null(self, signals_schema: "SignalSchema | None") -> bool:
        if self.kwargs.get("else_") is None:
            return True
        if signals_schema is None:
            return False
        values = [
            self.kwargs["else_"],
            *(b[1] for b in self.cols if isinstance(b, tuple)),
        ]
        return any(
            isinstance(value, (ColumnExpr, Func))
            and _source_is_nullable(value, signals_schema)
            for value in values
        )

    def _compute_is_nullable(
        self,
        signals_schema: "SignalSchema | None",
        col_type: "DataType | None" = None,
    ) -> bool:
        if self.kwargs.get("else_") is None:
            return True
        if signals_schema is None:
            return False
        inner, _ = unwrap_optional(col_type or self.get_result_type(signals_schema))
        return inner in NULLABLE_SCALARS and self._can_evaluate_null(signals_schema)

    def _compute_result_type(
        self, signals_schema: "SignalSchema | None" = None
    ) -> "DataType":
        if signals_schema is not None:
            values = [b[1] for b in self.cols if isinstance(b, tuple)]
            if (else_ := self.kwargs.get("else_")) is not None:
                values.append(else_)
            inferred_types = [
                infer_col_type(signals_schema, v)
                for v in values
                if isinstance(v, (Func, ColumnExpr))
            ]
            if inferred_types:
                base, any_opt = (
                    unwrap_optional(self.result_type)
                    if self.result_type
                    else unwrap_optional(inferred_types[0])
                )
                to_check = inferred_types if self.result_type else inferred_types[1:]
                for t in to_check:
                    inner, opt = unwrap_optional(t)
                    if inner != base:
                        raise DataChainParamsError(
                            f"Statement values must be of the same type, "
                            f"got {base} and {inner}"
                        )
                    any_opt = any_opt or opt
                return (base | None) if any_opt else base  # type: ignore[return-value]
        if self.result_type:
            return self.result_type
        return super()._compute_result_type(signals_schema)


class _LogicalFunc(Func):
    """``and_``/``or_``/``not_`` are nullable when any operand is (three-valued
    logic). Operands may be ``ColumnExpr`` in ``args``, so check ``cols`` too."""

    def _can_evaluate_null(self, signals_schema: "SignalSchema | None") -> bool:
        if signals_schema is None:
            return False
        return any(
            _source_is_nullable(op, signals_schema) for op in (*self.cols, *self.args)
        )

    def _compute_is_nullable(
        self,
        signals_schema: "SignalSchema | None",
        col_type: "DataType | None" = None,
    ) -> bool:
        return self._can_evaluate_null(signals_schema)


class _GreatestLeastFunc(Func):
    """Result type follows the input columns when a schema is available, so a
    string result isn't mis-declared as int (returned as bytes on ClickHouse)."""

    def _compute_result_type(
        self, signals_schema: "SignalSchema | None" = None
    ) -> "DataType":
        if signals_schema is not None and self.cols:
            inferred = self._result_type_from_db_cols(signals_schema)
            if inferred is not None:
                return inferred
        if not self.cols and self.args:
            return (
                float
                if any(isinstance(a, float) for a in self.args)
                else type(self.args[0])
            )
        if signals_schema is None:
            for col in self.cols:
                if isinstance(col, Func) and col.result_type is not None:
                    return col.result_type
            return int
        return super()._compute_result_type(signals_schema)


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
        result_type=None,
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
        result_type=None,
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

    def _get_type(val):
        from enum import Enum

        if isinstance(val, Func):
            # nested functions
            return val.result_type
        if isinstance(val, ColumnExpr):
            # at this point we cannot know what is the type of a column expression
            return None
        if isinstance(val, Enum):
            return type(val.value)
        return type(val)

    if not args:
        raise DataChainParamsError("Missing statements")

    type_ = _get_type(else_) if else_ is not None else None

    for arg in args:
        arg_type = _get_type(arg[1])
        if arg_type is None:
            # we couldn't figure out the type of case value
            continue
        if type_ and arg_type != type_:
            raise DataChainParamsError(
                f"Statement values must be of the same type, got {type_} and {arg_type}"
            )
        type_ = arg_type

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
    return _IsNoneFunc(
        "isnone",
        inner=lambda c: sql_case(
            (c.is_(None) if c is not None else sql_true(), True), else_=False
        ),
        cols=[col],
        result_type=bool,
    )


def _split_logical_args(args: tuple) -> tuple[list, list]:
    cols, func_args = [], []
    for arg in args:
        if isinstance(arg, (str, ColumnExpr, Func)):
            cols.append(arg)
        else:
            func_args.append(arg)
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
    cols, func_args = _split_logical_args(args)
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
    cols, func_args = _split_logical_args(args)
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
    cols, func_args = _split_logical_args((arg,))
    return _LogicalFunc(
        "not", inner=sql_not, cols=cols, args=func_args, result_type=bool
    )
