import copy
import inspect
import operator
from collections.abc import Callable, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any, Union, get_args, get_origin
from typing import cast as typing_cast

from sqlalchemy import Integer, asc, desc, nulls_last
from sqlalchemy import cast as sa_cast
from sqlalchemy.sql import func as sa_func
from sqlalchemy.sql.elements import ColumnElement

from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.data_model import NULLABLE_SCALARS, unwrap_optional
from datachain.lib.model_store import ModelStore
from datachain.lib.schema.expr import bind_expr
from datachain.lib.schema.graph import SchemaNode
from datachain.lib.schema.resolver import (
    resolve_db_column,
    resolve_user_path,
)
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.schema import Column, ColumnExpr, ColumnMeta
from datachain.sql.functions import numeric
from datachain.sql.functions.conversion import datetime_to_string
from datachain.sql.types import SQLType

from .base import Function

if TYPE_CHECKING:
    from sqlalchemy import TableClause

    from datachain import DataType
    from datachain.lib.signal_schema import SignalSchema

    from .window import Window


ColT = Union[str, tuple, Column, ColumnExpr, "Func"]


def _col_node(
    schema: "SignalSchema", col: str | Column, *, with_subtree: bool = False
) -> SchemaNode:
    if isinstance(col, str):
        return resolve_user_path(schema._graph, col, allow_subtree=with_subtree)
    return resolve_db_column(schema._graph, col.signal_name, with_subtree=with_subtree)


def _source_is_nullable(col: ColT, signals_schema: "SignalSchema | None") -> bool:
    """True when ``col`` resolves to a column that may hold NULL — a leaf under an
    ``Optional[DataModel]`` or an ``Optional[basic]`` column, a nullable ``Func``
    operand, or a ``ColumnExpr`` referencing a nullable column."""
    if signals_schema is None:
        return False
    if isinstance(col, Func):
        return col.is_nullable_result(signals_schema)
    if isinstance(col, str):
        node = _col_node(signals_schema, col, with_subtree=True)
        return bool(node.enclosing_tag_col is not None or unwrap_optional(node.typ)[1])
    return bind_expr(col, signals_schema._graph).nullable


class Func(Function):  # noqa: PLW1641
    """A built-in function applied to dataset columns, created by calling functions
    from the `func` module.

    There are three kinds of functions:

    - **Row-level** — transform each row independently, used in
      [`mutate`][datachain.lib.dc.DataChain.mutate],
      [`filter`][datachain.lib.dc.DataChain.filter], and
      [`merge`][datachain.lib.dc.DataChain.merge]:
      `func.path.file_stem(C("file.path"))`, `func.string.length(C("name"))`
    - **Aggregate** — collapse rows into a single value, used in
      [`group_by`][datachain.lib.dc.DataChain.group_by]:
      `func.count()`, `func.sum("file.size")`, `func.avg("score")`
    - **Window** — compute over a partition of rows, require `.over()`:
      `func.row_number().over(window)`, `func.rank().over(window)`
    """

    cols: Sequence[ColT]
    args: Sequence[Any]

    def __init__(
        self,
        name: str,
        inner: Callable,
        cols: Sequence[ColT] | None = None,
        args: Sequence[Any] | None = None,
        kwargs: dict[str, Any] | None = None,
        result_type: "DataType | None" = None,
        type_from_args: Callable[..., "DataType"] | None = None,
        is_array: bool = False,
        from_array: bool = False,
        is_window: bool = False,
        window: "Window | None" = None,
        label: str | None = None,
    ) -> None:
        self.name = name
        self.inner = inner
        self.cols = cols or []
        self.args = args or []
        self.kwargs = kwargs or {}
        self.result_type = result_type
        self.type_from_args = type_from_args
        self.is_array = is_array
        self.from_array = from_array
        self.is_window = is_window
        self.window = window
        self.col_label = label

    def __str__(self) -> str:
        return self.name + "()"

    def over(self, window: "Window") -> "Func":
        if not self.is_window:
            raise DataChainParamsError(f"{self} doesn't support window (over())")

        return Func(
            "over",
            self.inner,
            self.cols,
            self.args,
            self.kwargs,
            self.result_type,
            self.type_from_args,
            self.is_array,
            self.from_array,
            self.is_window,
            window,
            self.col_label,
        )

    @property
    def _raw_cols(self) -> Sequence[ColT]:
        return [c.signal_name if isinstance(c, Column) else c for c in self.cols]

    @property
    def _db_cols(self) -> Sequence[ColT]:
        db_cols: list[ColT] = []
        for col in self.cols:
            if isinstance(col, Column):
                db_cols.append(col.name)
            elif isinstance(col, str):
                db_cols.append(ColumnMeta.to_db_name(col))
            else:
                db_cols.append(col)
        return db_cols

    def _result_type_from_db_cols(
        self, signals_schema: "SignalSchema"
    ) -> "DataType | None":
        if not self.cols:
            return None

        col_type = infer_col_type(signals_schema, self.cols[0])
        for col in self.cols[1:]:
            if infer_col_type(signals_schema, col) != col_type:
                raise DataChainColumnError(
                    str(self),
                    "Columns must have the same type to infer result type",
                )

        if self.from_array:
            # an Optional[list] column is still an array source
            inner_type, _ = unwrap_optional(col_type)
            if get_origin(inner_type) is not list:
                raise DataChainColumnError(
                    str(self),
                    "Array column must be of type list",
                )
            if self.is_array:
                return inner_type
            col_args = get_args(inner_type)
            if len(col_args) != 1:
                raise DataChainColumnError(
                    str(self),
                    "Array column must have a single type argument",
                )
            return col_args[0]

        return list[col_type] if self.is_array else col_type  # type: ignore[valid-type]

    def _binop(
        self,
        name: str,
        fn: Callable,
        other: ColT | float,
        *,
        reverse: bool = False,
        result_type: "DataType | None" = None,
        literal_types: tuple[type, ...] = (int, float),
    ) -> "Func":
        if isinstance(other, literal_types):
            inner = (
                (lambda a, fn=fn, other=other: fn(other, a))
                if reverse
                else (lambda a, fn=fn, other=other: fn(a, other))
            )
            return Func(name, inner, [self], result_type=result_type)
        operand = typing_cast("ColT", other)
        cols = [operand, self] if reverse else [self, operand]
        return Func(name, fn, cols, result_type=result_type)

    def __add__(self, other: ColT | float) -> "Func":
        return self._binop("add", operator.add, other)

    def __radd__(self, other: ColT | float) -> "Func":
        return self._binop("add", operator.add, other, reverse=True)

    def __sub__(self, other: ColT | float) -> "Func":
        return self._binop("sub", operator.sub, other)

    def __rsub__(self, other: ColT | float) -> "Func":
        return self._binop("sub", operator.sub, other, reverse=True)

    def __mul__(self, other: ColT | float) -> "Func":
        return self._binop("mul", operator.mul, other)

    def __rmul__(self, other: ColT | float) -> "Func":
        return self._binop("mul", operator.mul, other, reverse=True)

    def __truediv__(self, other: ColT | float) -> "Func":
        return self._binop("div", _truediv, other, result_type=float)

    def __rtruediv__(self, other: ColT | float) -> "Func":
        return self._binop("div", _truediv, other, reverse=True, result_type=float)

    def __floordiv__(self, other: ColT | float) -> "Func":
        return self._binop("floordiv", _floordiv, other, result_type=int)

    def __rfloordiv__(self, other: ColT | float) -> "Func":
        return self._binop("floordiv", _floordiv, other, reverse=True, result_type=int)

    def __mod__(self, other: ColT | float) -> "Func":
        return self._binop("mod", operator.mod, other, result_type=int)

    def __rmod__(self, other: ColT | float) -> "Func":
        return self._binop("mod", operator.mod, other, reverse=True, result_type=int)

    def __and__(self, other: ColT | float) -> "Func":
        return self._binop("and", numeric.bit_and, other, result_type=int)

    def __rand__(self, other: ColT | float) -> "Func":
        return self._binop("and", numeric.bit_and, other, reverse=True, result_type=int)

    def __or__(self, other: ColT | float) -> "Func":
        return self._binop("or", numeric.bit_or, other, result_type=int)

    def __ror__(self, other: ColT | float) -> "Func":
        return self._binop("or", numeric.bit_or, other, reverse=True, result_type=int)

    def __xor__(self, other: ColT | float) -> "Func":
        return self._binop("xor", numeric.bit_xor, other, result_type=int)

    def __rxor__(self, other: ColT | float) -> "Func":
        return self._binop("xor", numeric.bit_xor, other, reverse=True, result_type=int)

    def __rshift__(self, other: ColT | float) -> "Func":
        return self._binop("rshift", numeric.bit_rshift, other, result_type=int)

    def __rrshift__(self, other: ColT | float) -> "Func":
        return self._binop(
            "rshift", numeric.bit_rshift, other, reverse=True, result_type=int
        )

    def __lshift__(self, other: ColT | float) -> "Func":
        return self._binop("lshift", numeric.bit_lshift, other, result_type=int)

    def __rlshift__(self, other: ColT | float) -> "Func":
        return self._binop(
            "lshift", numeric.bit_lshift, other, reverse=True, result_type=int
        )

    def __lt__(self, other: ColT | float) -> "Func":
        return self._binop(
            "lt", operator.lt, other, result_type=bool, literal_types=(int, float, str)
        )

    def __le__(self, other: ColT | float) -> "Func":
        return self._binop(
            "le", operator.le, other, result_type=bool, literal_types=(int, float, str)
        )

    def __eq__(self, other):
        return self._binop(
            "eq", operator.eq, other, result_type=bool, literal_types=(int, float, str)
        )

    def __ne__(self, other):
        return self._binop(
            "ne", operator.ne, other, result_type=bool, literal_types=(int, float, str)
        )

    def __gt__(self, other: ColT | float) -> "Func":
        return self._binop(
            "gt", operator.gt, other, result_type=bool, literal_types=(int, float, str)
        )

    def __ge__(self, other: ColT | float) -> "Func":
        return self._binop(
            "ge", operator.ge, other, result_type=bool, literal_types=(int, float, str)
        )

    def label(self, label: str) -> "Func":
        new = copy.copy(self)
        new.col_label = label
        return new

    def get_col_name(self, label: str | None = None) -> str:
        if label:
            return label
        if self.col_label:
            return self.col_label
        if (db_cols := self._db_cols) and len(db_cols) == 1:
            first_col = db_cols[0]
            if isinstance(first_col, str):
                return first_col
            if isinstance(first_col, Func):
                return first_col.get_col_name()
        return self.name

    def is_nullable_result(
        self,
        signals_schema: "SignalSchema | None",
        col_type: "DataType | None" = None,
    ) -> bool:
        """Whether this func's result column may hold NULL: a result type in
        NULLABLE_SCALARS over a nullable source."""
        if signals_schema is None:
            return False
        if col_type is None:
            col_type = self.get_result_type(signals_schema)
        inner, _ = unwrap_optional(col_type)
        return inner in NULLABLE_SCALARS and any(
            _source_is_nullable(c, signals_schema) for c in self.cols
        )

    def get_result_type(
        self, signals_schema: "SignalSchema | None" = None
    ) -> "DataType":
        if self.result_type:
            return self.result_type

        if (
            signals_schema is not None
            and (result_type := self._result_type_from_db_cols(signals_schema))
            is not None
        ):
            return result_type

        if self._db_cols:
            raise DataChainColumnError(
                str(self),
                "A dataset context is required to infer result type",
            )

        if self.type_from_args and not self.cols and self.args:
            inferred_result_type = self.type_from_args(*self.args)
            if inferred_result_type is not None:
                return inferred_result_type

        raise DataChainColumnError(
            str(self),
            "Column name is required to infer result type",
        )

    def _validate_sql_func_columns(
        self,
        signals_schema: "SignalSchema | None",
    ) -> None:
        if not signals_schema:
            return

        for arg in self.cols:
            if not isinstance(arg, (str, Column)):
                continue
            if ModelStore.is_pydantic(
                _col_node(signals_schema, arg, with_subtree=True).typ
            ):
                user_col = arg if isinstance(arg, str) else arg.signal_name
                raise DataChainParamsError(
                    f"Function {self.name} doesn't support complex object "
                    f"columns like '{user_col}'. Use a leaf field (e.g., "
                    f"'{user_col}.path') or use UDFs to operate on complex objects."
                )

    def _resolve_col(
        self,
        col: ColT,
        sql_type: Any,
        signals_schema: "SignalSchema | None",
        table: "TableClause | None",
        *,
        string_as_literal: bool = False,
    ) -> ColT:
        # string_as_literal is used only for conditionals like `case()` where
        # literals are nested inside ColT as tuples of condition/value pairs.
        # If a user wants to reference a column in that position, they must use
        # explicit `C("col")` syntax so it isn't treated as a literal.
        if isinstance(col, tuple):
            return tuple(
                self._resolve_col(
                    x,
                    sql_type,
                    signals_schema,
                    table,
                    string_as_literal=True,
                )
                for x in col
            )

        if isinstance(col, Func):
            return col.get_column(signals_schema, table=table)

        if isinstance(col, Column) or (isinstance(col, str) and not string_as_literal):
            if signals_schema is not None:
                node = _col_node(signals_schema, col)
                c_sql, c_name = python_to_sql(node.typ), node.dotted
            else:
                c_sql = col.type if isinstance(col, Column) else sql_type
                c_name = col.signal_name if isinstance(col, Column) else col
            column = Column(c_name, c_sql() if inspect.isclass(c_sql) else c_sql)
            column.table = table
            return column

        if isinstance(col, ColumnElement) and signals_schema is not None:
            # resolve arm paths inside an expression operand (e.g. case/ifelse)
            return bind_expr(col, signals_schema._graph, table=table).sa_expr

        return col

    def _window_col(self, key, signals_schema):
        if isinstance(key, str):
            if signals_schema is None:
                return ColumnMeta.to_db_name(key)
            return resolve_user_path(
                signals_schema._graph, key, allow_subtree=False
            ).db_name
        if isinstance(key, ColumnExpr) and signals_schema is not None:
            return bind_expr(key, signals_schema._graph).sa_expr
        return key

    def _finalize_column(
        self,
        func_col: Any,
        sql_type: Any,
        label: str | None,
        signals_schema: "SignalSchema | None" = None,
    ) -> Any:
        result: Any = func_col

        if self.is_window:
            if not self.window:
                raise DataChainParamsError(
                    f"Window function {self} requires over() clause with a window spec",
                )
            order_by = self._window_col(self.window.order_by, signals_schema)
            ordering: ColumnElement[Any] = (
                desc(order_by) if self.window.desc else asc(order_by)
            )
            # NULLS LAST so window ordering matches across backends (SQLite
            # orders NULLs first by default, ClickHouse last).
            result = result.over(
                partition_by=self._window_col(self.window.partition_by, signals_schema),
                order_by=nulls_last(ordering),
            )

        result.type = sql_type() if inspect.isclass(sql_type) else sql_type

        if col_name := self.get_col_name(label):
            result = result.label(col_name)

        return result

    def get_column(
        self,
        signals_schema: "SignalSchema | None" = None,
        label: str | None = None,
        table: "TableClause | None" = None,
    ) -> Column:
        self._validate_sql_func_columns(signals_schema)

        col_type = self.get_result_type(signals_schema)
        sql_type = python_to_sql(col_type)

        if self.is_nullable_result(signals_schema, col_type):
            sql_type = SQLType.as_nullable(sql_type)

        cols = [
            self._resolve_col(col, sql_type, signals_schema, table) for col in self.cols
        ]

        kwargs = {
            k: self._resolve_col(
                v,
                sql_type,
                signals_schema,
                table,
                string_as_literal=True,
            )
            for k, v in self.kwargs.items()
        }
        args = [
            bind_expr(a, signals_schema._graph, table=table).sa_expr
            if signals_schema is not None and isinstance(a, ColumnElement)
            else a
            for a in self.args
        ]
        func_col = self.inner(*cols, *args, **kwargs)
        return self._finalize_column(func_col, sql_type, label, signals_schema)


class _TagAwareFunc(Func):
    """A ``Func`` whose first argument may be a tagged union (no single real column);
    it then resolves to that node's ``_type_tag``, else the plain column."""

    def get_column(
        self,
        signals_schema: "SignalSchema | None" = None,
        label: str | None = None,
        table: "TableClause | None" = None,
    ) -> Column:
        col = self.cols[0] if self.cols else None
        if signals_schema is not None and isinstance(col, (str, Column)):
            node = _col_node(signals_schema, col, with_subtree=True)
            if node.type_tag_col is not None:
                return self._tag_column(node.type_tag_col, label, table)
        return super().get_column(signals_schema, label, table)

    def _tag_column(
        self,
        tag_path: str,
        label: str | None,
        table: "TableClause | None",
    ) -> Column:
        raise NotImplementedError


class CastFunc(Func):
    def __init__(
        self,
        col: str | ColumnExpr | Func,
        result_type: "DataType",
        sql_type: Any,
    ) -> None:
        self.cast_col: str | ColumnExpr | Func = col
        super().__init__(
            "cast",
            inner=sa_cast,
            cols=[col],
            args=[sql_type],
            result_type=result_type,
        )

    def get_column(
        self,
        signals_schema: "SignalSchema | None" = None,
        label: str | None = None,
        table: "TableClause | None" = None,
    ) -> Column:
        self._validate_sql_func_columns(signals_schema)

        sql_type = self.args[0]
        source_col = self.cols[0]
        value = self._resolve_col(
            source_col,
            sql_type,
            signals_schema,
            table,
        )
        source_type = infer_col_type(signals_schema, source_col)

        # Cast to the Nullable variant when the source can be NULL, otherwise
        # ClickHouse fails casting a NULL to a non-Nullable target.
        target = sql_type()
        if self.is_nullable_result(signals_schema):
            target = SQLType.as_nullable(target)

        func_col: ColumnElement[Any]
        if self.result_type is str and source_type is datetime:
            func_col = datetime_to_string(value)
        else:
            func_col = sa_cast(value, target)

        return self._finalize_column(func_col, target, label)


def infer_col_type(
    signals_schema: "SignalSchema | None",
    col: ColT | ColumnElement,
) -> "DataType":
    if isinstance(col, tuple):
        # we can only get tuple from case statement where the first tuple item
        # is condition, and second one is value which type is important
        col = col[1]

    if isinstance(col, Func):
        result_type = col.get_result_type(signals_schema)
    elif signals_schema is None:
        raise DataChainColumnError(
            str(col),
            "A dataset context is required to infer column type",
        )
    elif isinstance(col, (str, Column)):
        result_type = _col_node(signals_schema, col).typ
    elif isinstance(col, ColumnElement):
        result_type = bind_expr(col, signals_schema._graph).py_type
    else:
        raise DataChainColumnError(
            str(col),
            "Unsupported value type to infer column type",
        )

    return result_type


def _truediv(a, b):
    # Using sqlalchemy.sql.func.divide here instead of / operator
    # because of a bug in ClickHouse SQLAlchemy dialect
    # See https://github.com/xzkostyan/clickhouse-sqlalchemy/issues/335
    return sa_func.divide(a, b)


def _floordiv(a, b):
    return sa_cast(_truediv(a, b), Integer)


def cast(col: str | ColumnExpr | Func, type_: Any) -> Func:
    """
    Cast a column or expression to a target DataChain type.

    Args:
        col (str | ColumnExpr | Func): Column, column expression, or DataChain
            expression to cast.
            If a string is provided, it is treated as a column name.
        type_ (type): Supported target types are int, float, str, bool, bytes,
            and datetime.

    Returns:
        Func: A `Func` object representing the cast expression.

    Example:
        ```py
        from datachain import func

        chain = dc.read_values(id_str=["1", "2", "3"])
        chain = chain.mutate(id_int=func.cast("id_str", int))
        ```

    Notes:
        - This is a regular DataChain expression and can be used anywhere other
          functions are accepted, including `mutate()`, `filter()`, `order_by()`,
          and `merge()`.
        - Strings are interpreted as column names. To cast a string literal,
          wrap it with `func.literal(...)` first.
        - Casting datetimes to strings materializes to a canonical DataChain
          datetime string in Python: `YYYY-MM-DD HH:MM:SS[.ffffff]`.
    """
    if not isinstance(col, (str, ColumnElement, Func)):
        raise DataChainParamsError(
            "func.cast() expects its first argument to be a dataset column "
            "or expression, for example 'file.path', C('file.path'), or "
            "another DataChain expression. To cast a literal value, wrap "
            "it with func.literal(...)."
        )

    supported_scalar_types = {int, float, str, bool, bytes, datetime}
    if type_ not in supported_scalar_types:
        raise TypeError(
            "func.cast() supports target types int, float, str, bool, bytes, "
            "and datetime."
        )

    return CastFunc(col, type_, python_to_sql(type_))
