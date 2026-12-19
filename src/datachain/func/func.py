import copy
import inspect
import operator
from collections.abc import Callable, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any, Union, get_args, get_origin
from typing import cast as typing_cast

from sqlalchemy import Float as sa_Float
from sqlalchemy import Integer
from sqlalchemy import cast as sa_cast
from sqlalchemy import column as sa_column
from sqlalchemy import literal as sa_literal
from sqlalchemy.sql import func as sa_func
from sqlalchemy.sql.elements import (
    BindParameter,
    ColumnClause,
    ColumnElement,
    Label,
    Null,
)
from sqlalchemy.sql.selectable import Exists
from sqlalchemy.sql.sqltypes import NullType as sa_NullType
from sqlalchemy.sql.visitors import iterate, replacement_traverse

from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.convert.sql_to_python import sql_to_python
from datachain.lib.data_model import (
    NULLABLE_SCALARS,
    is_nullable_scalar,
    unwrap_optional,
)
from datachain.lib.schema.graph import extract_col_ref, resolve_node
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.schema import (
    Column,
    ColumnExpr,
    ColumnMeta,
    bind_column,
    column_with_table,
)
from datachain.query.schema_expr import bind_expr
from datachain.query.schema_sql import node_column
from datachain.sql.functions import numeric
from datachain.sql.functions.conversion import datetime_to_string
from datachain.sql.types import Float as DCFloat
from datachain.sql.types import SQLType

from .base import Function
from .window import _SUBQUERY_TYPES, Window, contains_window

if TYPE_CHECKING:
    from sqlalchemy import TableClause

    from datachain import DataType
    from datachain.lib.signal_schema import SignalSchema


ColT = Union[str, tuple, Column, ColumnExpr, "Func"]


def _is_null_literal(val: Any) -> bool:
    return (
        val is None
        or isinstance(val, Null)
        or (isinstance(val, BindParameter) and val.value is None)
    )


def _shield_col(element: Any, **_kw: Any) -> Any:
    if not (isinstance(element, Column) and not element.is_literal):
        return None
    col = sa_column(element.name, element.type)
    col.table = element.table
    return col


def _promote_to_float(expr: ColumnElement[Any]) -> ColumnElement[Any]:
    """Ensure a non-NULL SQL operand evaluates as Float64 on ClickHouse & SQLite."""
    if _is_null_literal(expr):
        return expr
    if (
        isinstance(expr, BindParameter)
        and isinstance(expr.value, (int, float))
        and not isinstance(expr.value, bool)
    ):
        return sa_literal(float(expr.value), type_=DCFloat())
    if not isinstance(getattr(expr, "type", None), (DCFloat, sa_Float)):
        return expr * sa_literal(1.0, type_=DCFloat())
    return expr


def _enrich_and_bind(
    expr: ColumnElement[Any],
    signals_schema: "SignalSchema | None",
    table: "TableClause | None",
    *,
    normalize_sa_cols: bool = False,
) -> ColumnElement[Any]:
    exists_map: dict[str, Any] = {}

    if signals_schema is not None:

        def _pre(element: Any, **_kw: Any) -> Any:
            if isinstance(element, Exists):
                key = f"__dc_ex_{len(exists_map)}"
                exists_map[key] = element
                return sa_column(key, element.type, is_literal=True)
            if isinstance(element, _SUBQUERY_TYPES):
                return replacement_traverse(element, {}, _shield_col)
            if not (isinstance(element, ColumnClause) and not element.is_literal):
                return None
            if (
                table is not None
                and element.table is not None
                and element.table is not table
            ):
                return _shield_col(element)
            if (
                normalize_sa_cols
                and not isinstance(element, Column)
                and isinstance(element.type, sa_NullType)
                and element.table is None
            ):
                return Column(element.name)
            return None

        expr = bind_expr(
            replacement_traverse(expr, {}, _pre), signals_schema.graph
        ).sa_expr

    if table is not None or exists_map:

        def _post(element: Any, **_kw: Any) -> Any:
            if isinstance(element, _SUBQUERY_TYPES):
                return element
            if isinstance(element, ColumnClause):
                if element.is_literal:
                    return exists_map.get(element.name)
                if table is not None and element.table is None:
                    col = Column(element.name, element.type)
                    col.table = table
                    return col
            return None

        expr = replacement_traverse(expr, {}, _post)
    return expr


def _resolve_expr_operand(
    col: "Function | ColumnElement[Any]",
    signals_schema: "SignalSchema | None",
    table: "TableClause | None",
) -> ColumnElement[Any]:
    """Resolve a ``Function`` or ``ColumnElement`` operand, binding ``table`` and
    unwrapping any top-level ``Label``."""
    if isinstance(col, Function):
        resolved: ColumnElement[Any] = col.get_column(signals_schema, table=table)
    else:
        resolved = expand_func_binds(col, signals_schema, table=table)
        if signals_schema is not None or table is not None:
            resolved = _enrich_and_bind(resolved, signals_schema, table)
    while isinstance(resolved, Label):
        resolved = resolved.element
    return resolved


def expand_func_binds(
    expr: ColumnElement[Any],
    signals_schema: "SignalSchema | None",
    table: "TableClause | None" = None,
    _seen: frozenset[int] = frozenset(),
) -> ColumnElement[Any]:
    """Replace ``Function``-valued ``BindParameter`` nodes with SQL expressions."""
    plain_binds: list[BindParameter[Any]] = []
    replacements: dict[int, ColumnElement[Any]] = {}
    for el in iterate(expr):
        if not isinstance(el, BindParameter):
            continue
        if isinstance(el.value, Function) and id(el.value) not in _seen:
            res: ColumnElement[Any] = el.value.get_column(signals_schema, table=table)
            while isinstance(res, Label):
                res = res.element
            replacements[id(el)] = expand_func_binds(
                res, signals_schema, table=table, _seen=_seen | {id(el.value)}
            )
        else:
            plain_binds.append(el)
    if not replacements:
        return expr
    return replacement_traverse(
        expr,
        {"stop_on": plain_binds},
        lambda element, _r=replacements, **_kw: _r.get(id(element)),
    )


def _referenced_column_names(expr: Any) -> list[str]:
    """Column names referenced in a ``ColumnExpr`` tree, e.g. ``["a"]`` for
    ``C("a") > 5``."""
    names: list[str] = []

    def _walk(node: Any) -> None:
        if isinstance(node, Column) and getattr(node, "name", None):
            names.append(node.name)
        get_children = getattr(node, "get_children", None)
        if get_children is not None:
            for child in get_children():
                _walk(child)

    _walk(expr)
    return names


def _source_is_nullable(col: ColT, signals_schema: "SignalSchema | None") -> bool:
    """True when ``col`` resolves to a column that may hold NULL — a leaf under an
    ``Optional[DataModel]`` or an ``Optional[basic]`` column, a nullable ``Func``
    operand, or a ``ColumnExpr`` referencing a nullable column."""
    if signals_schema is None:
        return False
    if isinstance(col, Func):
        return col.is_nullable_result(signals_schema)
    if isinstance(col, str):
        node = resolve_node(signals_schema.graph, col, allow_subtree=True)
        return node.can_be_null() or node.is_multiarm_union
    if isinstance(col, ColumnElement) and any(
        isinstance(el, BindParameter)
        and isinstance(el.value, Func)
        and el.value.is_nullable_result(signals_schema)
        for el in iterate(col)
    ):
        return True
    return bind_expr(col, signals_schema.graph).nullable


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

        new = copy.copy(self)
        new.window = window
        return new

    def has_window(self) -> bool:
        """Whether this expression or any nested operand uses a window clause."""
        if self.window is not None:
            return True
        return any(
            contains_window(item)
            for item in (*self.cols, *self.args, *self.kwargs.values())
        )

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
            if result_type is None and isinstance(other, float):
                result_type = float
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
        if len(self.cols) == 1:
            first_col = self.cols[0]
            if isinstance(first_col, Column):
                return first_col.name
            if isinstance(first_col, str):
                return ColumnMeta.to_db_name(first_col)
            if isinstance(first_col, Func):
                return first_col.get_col_name()
        return self.name

    def is_nullable_result(
        self,
        signals_schema: "SignalSchema | None",
        col_type: "DataType | None" = None,
    ) -> bool:
        """Whether this func's result column may hold NULL: a result type in
        NULLABLE_SCALARS over a nullable source (or a window frame that can be
        empty for boundary rows), unless overridden by ``_nullable``."""
        if self._nullable is False or (
            self._nullable is None and signals_schema is None
        ):
            return False
        if col_type is None:
            if self._nullable is True and self.result_type is not None:
                col_type = self.result_type
            elif signals_schema is not None:
                col_type = self.get_result_type(signals_schema)
            else:
                return False
        inner, _ = unwrap_optional(col_type)
        if not is_nullable_scalar(inner):
            return False
        if self._nullable is True:
            return True
        return bool(
            (
                self.window is not None
                and self._uses_window_frame
                and self.cols
                and self.window.can_frame_be_empty()
            )
            or any(_source_is_nullable(c, signals_schema) for c in self.cols)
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

        if self.cols:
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
            if isinstance(arg, Column) and extract_col_ref(arg)[1]:
                continue
            node = resolve_node(signals_schema.graph, arg, allow_subtree=True)
            if node.kind == "model":
                raise DataChainParamsError(
                    f"Function {self.name} doesn't support complex object "
                    f"columns like '{node.dotted}'. Use a leaf field (e.g., "
                    f"'{node.dotted}.path') or use UDFs to operate on complex objects."
                )

    def _resolve_col(  # noqa: PLR0911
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
            c_name, is_bound = extract_col_ref(col)
            if isinstance(col, Column) and is_bound:
                if (
                    col.table is not None
                    and table is not None
                    and col.table is not table
                ):
                    return col
                ref = (
                    signals_schema.graph.by_db.get(col.name)
                    if signals_schema is not None
                    else None
                )
                if ref is not None and ref.is_leaf:
                    column = node_column(ref, table=table)
                else:
                    column = column_with_table(col, table)
            elif signals_schema is not None:
                node = resolve_node(signals_schema.graph, col, allow_subtree=False)
                c_sql = python_to_sql(node.typ)
                column = bind_column(
                    node.db_name,
                    c_sql() if inspect.isclass(c_sql) else c_sql,
                    table=table,
                    signal_name=node.dotted,
                )
            else:
                c_sql = col.type if isinstance(col, Column) else sql_type
                column = Column(c_name, c_sql() if inspect.isclass(c_sql) else c_sql)
                column.table = table
            return column

        if isinstance(col, ColumnElement):
            col = expand_func_binds(col, signals_schema, table=table)
            if signals_schema is not None:
                return bind_expr(col, signals_schema.graph, table=table).sa_expr
            if table is not None:
                return _enrich_and_bind(col, None, table)
            return col

        return col

    def _finalize_column(
        self,
        func_col: Any,
        sql_type: Any,
        label: str | None,
        signals_schema: "SignalSchema | None" = None,
        table: "TableClause | None" = None,
    ) -> Any:
        result: Any = func_col

        if self.is_window or self.window is not None:
            if not self.window:
                raise DataChainParamsError(
                    f"Window function {self} requires over() clause with a window spec",
                )
            result = result.over(
                **self.window.to_over_kwargs(
                    signals_schema, use_frame=self._uses_window_frame, table=table
                )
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
        col_type: "DataType",
        sql_type: Any,
    ) -> Any:
        return self.inner(*cols, *args, **kwargs)

    def _resolve_kwargs(
        self,
        sql_type: Any,
        signals_schema: "SignalSchema | None",
        table: "TableClause | None",
    ) -> dict[str, Any]:
        return {
            k: self._resolve_col(
                v,
                sql_type,
                signals_schema,
                table,
                string_as_literal=True,
            )
            for k, v in self.kwargs.items()
        }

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
        elif inspect.isclass(sql_type):
            sql_type = sql_type()

        cols = [
            self._resolve_col(col, sql_type, signals_schema, table) for col in self.cols
        ]
        kwargs = self._resolve_kwargs(sql_type, signals_schema, table)
        args = [
            a.get_column(signals_schema, table=table)
            if isinstance(a, Func)
            else self._resolve_col(
                a, sql_type, signals_schema, table, string_as_literal=True
            )
            if isinstance(a, ColumnElement)
            else a
            for a in self.args
        ]
        func_col = self._build_func_col(cols, args, kwargs, col_type, sql_type)
        return self._finalize_column(
            func_col, sql_type, label, signals_schema, table=table
        )


class _TagAwareFunc(Func):
    """A ``Func`` whose first argument may be a tagged union (no single real column);
    it then resolves to that node's presence discriminator, else the plain column."""

    def get_column(
        self,
        signals_schema: "SignalSchema | None" = None,
        label: str | None = None,
        table: "TableClause | None" = None,
    ) -> Column:
        col = self.cols[0] if self.cols else None
        if signals_schema is not None and isinstance(col, (str, Column)):
            node = resolve_node(signals_schema.graph, col, allow_subtree=True)
            if (tag := node.tag_node) is not None:
                return self._tag_column(
                    node_column(tag, table), label, signals_schema, table
                )
        return super().get_column(signals_schema, label, table)

    def _tag_column(
        self,
        tag: Column,
        label: str | None,
        signals_schema: "SignalSchema",
        table: "TableClause | None" = None,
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
        if isinstance(col, Column) and extract_col_ref(col)[1]:
            node = signals_schema.graph.by_db.get(col.name)
            result_type = node.typ if node is not None else sql_to_python(col)
        else:
            result_type = resolve_node(
                signals_schema.graph, col, allow_subtree=False
            ).typ
    elif isinstance(col, ColumnElement):
        result_type = bind_expr(
            expand_func_binds(col, signals_schema), signals_schema.graph
        ).py_type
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

    if type_ not in NULLABLE_SCALARS:
        raise TypeError(
            "func.cast() supports target types int, float, str, bool, bytes, "
            "and datetime."
        )

    return CastFunc(col, type_, python_to_sql(type_))
