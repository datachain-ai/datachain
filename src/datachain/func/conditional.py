from typing import TYPE_CHECKING, Any

from sqlalchemy import and_ as sql_and
from sqlalchemy import case as sql_case
from sqlalchemy import literal as sql_literal
from sqlalchemy import not_ as sql_not
from sqlalchemy import null as sql_null
from sqlalchemy import or_ as sql_or
from sqlalchemy import true as sql_true
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql import func as sa_func
from sqlalchemy.sql.expression import FunctionElement

from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.data_model import is_nullable_scalar, unwrap_optional
from datachain.lib.utils import DataChainParamsError
from datachain.query.schema import Column, ColumnExpr
from datachain.sql.functions import conditional
from datachain.sql.types import Float

from .func import Func, _source_is_nullable, _TagAwareFunc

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


class _CaseFunc(Func):
    """``case`` preserves nullable return values and unmatched rows."""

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
        return is_nullable_scalar(inner) and any(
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

    def _get_type(val):
        from enum import Enum

        if isinstance(val, Func):
            # nested functions
            return val.result_type
        if isinstance(val, Column):
            # at this point we cannot know what is the type of a column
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


class _CoalesceFunc(Func):
    """``coalesce(col, default)``: replaces SQL NULL with a non-null literal default."""

    def is_nullable_result(
        self,
        signals_schema: "SignalSchema | None",
        col_type: "DataType | None" = None,
    ) -> bool:
        return False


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
    return _CoalesceFunc(
        "coalesce",
        inner=inner,
        cols=[col],
        args=[lit],
        result_type=result_type,
    )


def _is_missing_float(col: str | Column) -> Func:
    """True when a float column is SQL NULL or IEEE 754 NaN."""
    return _CoalesceFunc(
        "is_missing_float",
        inner=lambda c: sql_case((_NanToNull(c).is_(None), True), else_=False),
        cols=[col],
        result_type=bool,
    )
