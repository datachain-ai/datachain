import copy
import inspect
import operator
from collections.abc import Callable, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal, Union, get_args, get_origin
from typing import cast as typing_cast

from sqlalchemy import Integer
from sqlalchemy import cast as sa_cast
from sqlalchemy import literal as sa_literal
from sqlalchemy.sql import func as sa_func
from sqlalchemy.sql.elements import ColumnElement

from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.data_model import (
    NULLABLE_SCALARS,
    is_nullable_scalar,
    unwrap_optional,
)
from datachain.lib.schema.graph import extract_col_ref, resolve_node
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.schema import Column, ColumnExpr, ColumnMeta
from datachain.query.schema_sql import node_column
from datachain.sql.functions import numeric
from datachain.sql.functions.conversion import datetime_to_string
from datachain.sql.sa_compat import (
    const_val as _const_val,  # noqa: F401
)
from datachain.sql.sa_compat import (
    is_nonzero_int_divisor,
    is_zero_constant,
)
from datachain.sql.sa_compat import (
    is_null_literal as _is_null_literal,  # noqa: F401
)
from datachain.sql.types import Float as dc_Float
from datachain.sql.types import SQLType

from .base import Function
from .binder import ExprBinder
from .window import Window, contains_unwindowed_aggregate, contains_window

if TYPE_CHECKING:
    from sqlalchemy import TableClause

    from datachain import DataType
    from datachain.lib.signal_schema import SignalSchema


ColT = Union[str, tuple, Column, ColumnExpr, "Func"]


def _unwrap_literal(typ: Any) -> Any:
    if get_origin(typ) is Literal:
        vals = [v for v in get_args(typ) if v is not None]
        if vals and len({type(v) for v in vals}) == 1:
            return type(vals[0])
    return typ


def _unify_types(
    types: Sequence["DataType"],
    *,
    on_mismatch: Callable[["DataType", "DataType"], Exception],
) -> "DataType":
    cur, any_opt = unwrap_optional(types[0])
    for raw in types[1:]:
        nxt, is_opt = unwrap_optional(raw)
        any_opt = any_opt or is_opt
        if nxt == cur:
            continue
        c_base, n_base = _unwrap_literal(cur), _unwrap_literal(nxt)
        if c_base == n_base:
            cur = c_base
        elif {c_base, n_base} == {int, float}:
            cur = float
        else:
            raise on_mismatch(cur, nxt)
    if any_opt and not is_nullable_scalar(cur):
        return cur | None  # type: ignore[return-value]
    return cur


def _split_func_args(
    *args: object, literal_fn: Callable[[Any], Any] | None = None
) -> tuple[list[Any], list[Any]]:
    cols: list[Any] = []
    func_args: list[Any] = []
    for arg in args:
        if isinstance(arg, (str, ColumnExpr, Func)):
            cols.append(arg)
        else:
            func_args.append(literal_fn(arg) if literal_fn is not None else arg)
    return cols, func_args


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
    _uses_window_frame: bool = True
    _nullable: bool | None = None
    is_agg: bool = False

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
        supports_window: bool = False,
        nullable: bool | None = None,
        is_agg: bool | None = None,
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
        self.supports_window = supports_window
        if nullable is not None:
            self._nullable = nullable
        if is_agg is not None:
            self.is_agg = is_agg

    def __str__(self) -> str:
        return self.name + "()"

    def over(self, window: "Window") -> "Func":
        if not (self.is_window or self.supports_window):
            raise DataChainParamsError(f"{self} doesn't support window (over())")
        if not isinstance(window, Window):
            raise DataChainParamsError(
                f"over() requires a Window specification, got {type(window).__name__}"
            )
        if self.has_window():
            raise DataChainParamsError(
                f"Window function {self} cannot be nested inside another window"
            )
        if any(
            contains_unwindowed_aggregate(arg)
            for arg in (*self.cols, *self.args, *self.kwargs.values())
        ):
            raise DataChainParamsError(
                f"{self} cannot contain unwindowed aggregate functions; "
                "compute the aggregate in a separate step first."
            )

        new = copy.copy(self)
        new.window = window
        return new

    def has_window(self) -> bool:
        """Whether this expression or any nested operand uses a window clause."""
        return self.window is not None or any(
            contains_window(arg)
            for arg in (*self.cols, *self.args, *self.kwargs.values())
        )

    def _child_binder(self, binder: "ExprBinder") -> "ExprBinder":
        return (
            binder.without_assumed()
            if (self.is_window or self.window is not None or self.is_agg)
            else binder
        )

    def _result_type_from_db_cols(self, binder: "ExprBinder") -> "DataType | None":
        if not self.cols:
            return None

        child = self._child_binder(binder)
        col_type = _unify_types(
            [child.type_of(c) for c in self.cols],
            on_mismatch=lambda _a, _b: DataChainColumnError(
                str(self),
                "Columns must have the same type to infer result type",
            ),
        )
        inner_type, _ = unwrap_optional(col_type)

        if self.from_array:
            if get_origin(inner_type) is not list:
                raise DataChainColumnError(
                    str(self),
                    "Array column must be of type list",
                )
            if self.is_array:
                return col_type
            col_args = get_args(inner_type)
            if len(col_args) != 1:
                raise DataChainColumnError(
                    str(self),
                    "Array column must have a single type argument",
                )
            return col_args[0]

        if self.is_array:
            # collect(): keep NULLable scalar elements inside list[T | None]
            elem_type: Any = (
                inner_type | None
                if is_nullable_scalar(inner_type) and child.can_be_null(self.cols[0])
                else inner_type
            )
            return list[elem_type]  # type: ignore[valid-type]

        return col_type

    def _binop(
        self,
        name: str,
        fn: Callable,
        other: ColT | float,
        *,
        reverse: bool = False,
        result_type: "DataType | None" = None,
        literal_types: tuple[type, ...] = (int, float),
        nullable: bool | None = None,
    ) -> "Func":
        if isinstance(other, literal_types):
            if result_type is None and isinstance(other, float):
                result_type = float
            rhs = (
                sa_literal(other, type_=dc_Float())
                if isinstance(other, float)
                else other
            )
            inner = (
                (lambda a, fn=fn, rhs=rhs: fn(rhs, a))
                if reverse
                else (lambda a, fn=fn, rhs=rhs: fn(a, rhs))
            )
            return Func(name, inner, [self], result_type=result_type, nullable=nullable)
        operand = typing_cast("ColT", other)
        cols = [operand, self] if reverse else [self, operand]
        return Func(name, fn, cols, result_type=result_type, nullable=nullable)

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
        zero = is_zero_constant(other)
        return self._binop(
            "div", _truediv, other, result_type=float, nullable=True if zero else None
        )

    def __rtruediv__(self, other: ColT | float) -> "Func":
        return self._binop("div", _truediv, other, reverse=True, result_type=float)

    def __floordiv__(self, other: ColT | float) -> "Func":
        nonzero = is_nonzero_int_divisor(other)
        return self._binop(
            "floordiv",
            _floordiv,
            other,
            result_type=int,
            nullable=None if nonzero else True,
        )

    def __rfloordiv__(self, other: ColT | float) -> "Func":
        return self._binop(
            "floordiv",
            _floordiv,
            other,
            reverse=True,
            result_type=int,
            nullable=True,
        )

    def __mod__(self, other: ColT | float) -> "Func":
        nonzero = is_nonzero_int_divisor(other)
        return self._binop(
            "mod",
            operator.mod if nonzero else _safe_mod,
            other,
            result_type=int,
            nullable=None if nonzero else True,
        )

    def __rmod__(self, other: ColT | float) -> "Func":
        return self._binop(
            "mod", _safe_mod, other, reverse=True, result_type=int, nullable=True
        )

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
            "eq",
            operator.eq,
            other,
            result_type=bool,
            literal_types=(int, float, str),
            nullable=False if other is None else None,
        )

    def __ne__(self, other):
        return self._binop(
            "ne",
            operator.ne,
            other,
            result_type=bool,
            literal_types=(int, float, str),
            nullable=False if other is None else None,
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
        if len(self.cols) == 1:
            first_col = self.cols[0]
            if isinstance(first_col, Column):
                return first_col.name
            if isinstance(first_col, str):
                return ColumnMeta.to_db_name(first_col)
            if isinstance(first_col, Func):
                return first_col.get_col_name()
        return self.name

    def _can_be_null(self, binder: "ExprBinder") -> bool:
        """Whether this func can evaluate to NULL (independent of whether its own
        result type is a nullable SQL scalar, so outer funcs over containers/windows
        propagate nullability accurately)."""
        if self._nullable is not None:
            return self._nullable
        if binder.schema is None:
            return False
        if (
            self.window is not None
            and self._uses_window_frame
            and self.cols
            and self.window.can_frame_be_empty()
        ):
            return True
        child = self._child_binder(binder)
        return any(child.can_be_null(c) for c in self.cols)

    def _validate_nullable(self, binder: "ExprBinder", col_type: "DataType") -> None:
        """Hook for subclasses to validate operand compatibility before nullability."""

    def is_nullable_result(
        self,
        signals_schema: "SignalSchema | None",
        col_type: "DataType | None" = None,
    ) -> bool:
        """Whether this func's result column may hold NULL: a nullable scalar
        over a nullable source (or a window frame that can be empty for
        boundary rows), unless overridden by ``_nullable``."""
        return ExprBinder(signals_schema).func_is_nullable(self, col_type)

    def get_result_type(
        self, signals_schema: "SignalSchema | None" = None
    ) -> "DataType":
        return ExprBinder(signals_schema).func_type(self)

    def _infer_result_type(self, binder: "ExprBinder") -> "DataType":
        if self.result_type:
            return self.result_type

        if (
            binder.schema is not None
            and (result_type := self._result_type_from_db_cols(binder)) is not None
        ):
            return result_type

        if self.cols:
            raise DataChainColumnError(
                str(self),
                "A dataset context is required to infer result type",
            )

        if self.type_from_args and self.args:
            inferred_result_type = self.type_from_args(*self.args)
            if inferred_result_type is not None:
                return inferred_result_type

        raise DataChainColumnError(
            str(self),
            "Column name is required to infer result type",
        )

    def _validate_sql_func_columns(self, binder: "ExprBinder") -> None:
        if binder.schema is None:
            return

        for arg in self.cols:
            if not isinstance(arg, (str, Column)):
                continue
            if isinstance(arg, Column) and extract_col_ref(arg)[1]:
                continue
            node = resolve_node(binder.schema.graph, arg, allow_subtree=True)
            if node.kind == "model":
                raise DataChainParamsError(
                    f"Function {self.name} doesn't support complex object "
                    f"columns like '{node.dotted}'. Use a leaf field (e.g., "
                    f"'{node.dotted}.path') or use UDFs to operate on complex objects."
                )

    def _resolve_col(
        self,
        col: ColT,
        sql_type: Any,
        binder: "ExprBinder",
        *,
        string_as_literal: bool = False,
    ) -> ColT:
        # string_as_literal is used only for conditionals like `case()` where
        # literals are nested inside ColT as tuples of condition/value pairs.
        # If a user wants to reference a column in that position, they must use
        # explicit `C("col")` syntax so it isn't treated as a literal.
        if isinstance(col, tuple):
            return tuple(
                self._resolve_col(x, sql_type, binder, string_as_literal=True)
                for x in col
            )

        if isinstance(col, Func):
            return binder.func_col(col)

        if isinstance(col, Column) or (isinstance(col, str) and not string_as_literal):
            if binder.schema is not None:
                return binder.bind_col(col)
            c_name = extract_col_ref(col)[0]
            c_sql = col.type if isinstance(col, Column) else sql_type
            column = Column(c_name, c_sql() if inspect.isclass(c_sql) else c_sql)
            column.table = binder.table
            return column

        if isinstance(col, ColumnElement) and binder.schema is not None:
            # resolve arm paths inside an expression operand (e.g. case/ifelse)
            return binder.bind_sa_expr(col)

        return col

    def _finalize_column(
        self,
        func_col: Any,
        sql_type: Any,
        label: str | None,
        binder: ExprBinder,
    ) -> Any:
        result: Any = func_col

        if self.is_window or self.window is not None:
            if not self.window:
                raise DataChainParamsError(
                    f"Window function {self} requires over() clause with a window spec",
                )
            result = result.over(
                **binder.bind_window(self.window, use_frame=self._uses_window_frame)
            )

        result.type = sql_type() if inspect.isclass(sql_type) else sql_type

        if col_name := self.get_col_name(label):
            result = result.label(col_name)

        return result

    def _build_func_col(
        self,
        cols: list[Any],
        args: list[Any],
        kwargs: dict[str, Any],
        sql_type: Any,
        binder: "ExprBinder",
    ) -> Any:
        return self.inner(*cols, *args, **kwargs)

    def _resolve_kwargs(
        self,
        sql_type: Any,
        binder: "ExprBinder",
    ) -> dict[str, Any]:
        return {
            k: self._resolve_col(v, sql_type, binder, string_as_literal=True)
            for k, v in self.kwargs.items()
        }

    def get_column(
        self,
        signals_schema: "SignalSchema | None" = None,
        label: str | None = None,
        table: "TableClause | None" = None,
    ) -> Column:
        return ExprBinder(signals_schema, table=table).func_col(self, label)

    def _build_column(
        self,
        binder: ExprBinder,
        label: str | None = None,
    ) -> Column:
        self._validate_sql_func_columns(binder)

        col_type = binder.func_type(self)
        sql_type = python_to_sql(col_type)

        if binder.func_is_nullable(self, col_type):
            sql_type = SQLType.as_nullable(sql_type)
        elif inspect.isclass(sql_type):
            sql_type = sql_type()

        child = self._child_binder(binder)
        cols = [self._resolve_col(col, sql_type, child) for col in self.cols]
        kwargs = self._resolve_kwargs(sql_type, child)
        args = [
            self._resolve_col(a, sql_type, child, string_as_literal=True)
            for a in self.args
        ]
        func_col = self._build_func_col(cols, args, kwargs, sql_type, child)
        return self._finalize_column(func_col, sql_type, label, binder)


class _TagAwareFunc(Func):
    """A ``Func`` whose first argument may be a tagged union (no single real
    column); it then applies ``inner`` to that node's presence discriminator."""

    def _tag_column(
        self,
        tag: Column,
        label: str | None,
        binder: ExprBinder,
    ) -> Column:
        sql_type = python_to_sql(binder.func_type(self))
        return self._finalize_column(self.inner(tag), sql_type, label, binder)

    def _build_column(
        self,
        binder: "ExprBinder",
        label: str | None = None,
    ) -> Column:
        col = self.cols[0] if self.cols else None
        if binder.schema is not None and isinstance(col, (str, Column)):
            node = binder.lookup_col(col, allow_subtree=True)
            if node is not None and (tag := node.tag_node) is not None:
                return self._tag_column(node_column(tag, binder.table), label, binder)
        return super()._build_column(binder, label)


class CastFunc(Func):
    def __init__(
        self,
        col: str | ColumnExpr | Func,
        result_type: "DataType",
        sql_type: Any,
    ) -> None:
        super().__init__(
            "cast",
            inner=sa_cast,
            cols=[col],
            args=[sql_type],
            result_type=result_type,
        )

    def _build_column(
        self,
        binder: "ExprBinder",
        label: str | None = None,
    ) -> Column:
        self._validate_sql_func_columns(binder)

        sql_type, source_col = self.args[0], self.cols[0]
        value = self._resolve_col(source_col, sql_type, binder)
        source_type = binder.type_of(source_col)

        # Cast to the Nullable variant when the source can be NULL on any row
        # (including inactive optional/union rows), otherwise ClickHouse fails
        # casting NULL inside CASE/multiIf branches.
        target = sql_type()
        if binder.without_assumed().func_is_nullable(self):
            target = SQLType.as_nullable(target)

        func_col: ColumnElement[Any] = (
            datetime_to_string(value, type_=target)
            if self.result_type is str and unwrap_optional(source_type)[0] is datetime
            else sa_cast(value, target)
        )

        return self._finalize_column(func_col, target, label, binder)


def _safe_mod(a, b):
    return operator.mod(a, sa_func.nullif(b, 0))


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

    if type_ not in NULLABLE_SCALARS:
        raise TypeError(
            "func.cast() supports target types int, float, str, bool, bytes, "
            "and datetime."
        )

    return CastFunc(col, type_, python_to_sql(type_))
