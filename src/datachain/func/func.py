import copy
import inspect
from collections.abc import Callable, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any, Union, get_args, get_origin

from sqlalchemy import Integer, asc, desc, nulls_first, nulls_last
from sqlalchemy import case as sa_case
from sqlalchemy import cast as sa_cast
from sqlalchemy import literal as sa_literal
from sqlalchemy.sql import func as sa_func
from sqlalchemy.sql import operators
from sqlalchemy.sql.elements import (
    BindParameter,
    ColumnElement,
    Over,
    UnaryExpression,
)

from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.convert.sql_to_python import sql_to_python
from datachain.lib.data_model import NULLABLE_SCALARS, unwrap_optional
from datachain.lib.model_store import ModelStore
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.schema import DEFAULT_DELIMITER, Column, ColumnExpr, ColumnMeta
from datachain.sql.functions import numeric
from datachain.sql.functions.conversion import datetime_to_string
from datachain.sql.functions.datetime import (
    normalize_datetime_utc,
)
from datachain.sql.functions.datetime import (
    timestamp_diff as sql_timestamp_diff,
)
from datachain.sql.types import DateTime as DCDateTime
from datachain.sql.types import Float as DCFloat
from datachain.sql.types import SQLType
from datachain.sql.types import String as DCString

from .base import Function
from .window import Window, normalize_window_cols

if TYPE_CHECKING:
    from sqlalchemy import TableClause

    from datachain import DataType
    from datachain.lib.signal_schema import SignalSchema


ColT = Union[str, tuple, Column, ColumnExpr, "Func"]


def _iter_expr_refs(expr: Any) -> tuple[list[str], list["Func"]]:
    """Column names and embedded ``Func`` nodes referenced in an expression tree."""
    names: list[str] = []
    funcs: list[Func] = []

    def _walk(node: Any) -> None:
        if isinstance(node, Column) and getattr(node, "name", None):
            names.append(node.name)
        elif isinstance(node, BindParameter) and isinstance(node.value, Func):
            funcs.append(node.value)
        elif isinstance(node, Func):
            funcs.append(node)
        get_children = getattr(node, "get_children", None)
        if get_children is not None:
            for child in get_children():
                _walk(child)

    _walk(expr)
    return names, funcs


def _referenced_column_names(expr: Any) -> list[str]:
    """Column names referenced in a ``ColumnExpr`` tree, e.g. ``["a"]`` for
    ``C("a") > 5``."""
    return _iter_expr_refs(expr)[0]


def _source_is_nullable(col: ColT, signals_schema: "SignalSchema | None") -> bool:
    """True when ``col`` resolves to a column that may hold NULL — a leaf under an
    ``Optional[DataModel]`` or an ``Optional[basic]`` column, a nullable ``Func``
    operand, or a ``ColumnExpr`` referencing a nullable column or ``Func``."""
    if signals_schema is None:
        return False
    if isinstance(col, Func):
        return col.is_nullable_result(signals_schema)
    if not isinstance(col, str):
        # ColumnExpr operand: nullable if any referenced column or embedded Func is.
        names, funcs = _iter_expr_refs(col)
        return any(_source_is_nullable(name, signals_schema) for name in names) or any(
            fn.is_nullable_result(signals_schema) for fn in funcs
        )
    db_col = signals_schema.to_db_col(col)
    if signals_schema.enclosing_type_tag(db_col) is not None:
        return True
    _, is_optional = unwrap_optional(signals_schema.get_column_type(db_col))
    return is_optional


def _merge_operand_types(t1: "DataType", t2: "DataType") -> "DataType | None":
    """Return a common type for two operands, promoting mixed numeric types to
    ``float``, or ``None`` if the types are incompatible."""
    if t1 == t2:
        return t1
    inner1, opt1 = unwrap_optional(t1)
    inner2, opt2 = unwrap_optional(t2)
    if inner1 == inner2:
        return (inner1 | None) if (opt1 or opt2) else inner1  # type: ignore[return-value]
    if {inner1, inner2} == {int, float}:
        return (float | None) if (opt1 or opt2) else float  # type: ignore[return-value]
    return None


def _contains_window(obj: Any) -> bool:
    if isinstance(obj, Over):
        return True
    if isinstance(obj, Func):
        return obj.has_window()
    if isinstance(obj, (tuple, list)):
        return any(_contains_window(item) for item in obj)
    if isinstance(obj, BindParameter):
        return _contains_window(obj.value)
    if isinstance(obj, ColumnElement):
        return any(_contains_window(child) for child in obj.get_children())
    return False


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
    _default_window_rows: tuple[int | None, int | None] | None = None
    _nullable: bool | None = None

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

    def __str__(self) -> str:
        return self.name + "()"

    def over(self, window: "Window") -> "Func":
        if not (self.is_window or self.supports_window):
            raise DataChainParamsError(f"{self} doesn't support window (over())")
        if not isinstance(window, Window):
            raise DataChainParamsError(
                f"over() requires a Window specification, got {type(window).__name__}"
            )

        new = copy.copy(self)
        new.window = window
        return new

    def has_window(self) -> bool:
        """Whether this expression or any nested operand uses a window clause."""
        if self.window is not None:
            return True
        return any(
            _contains_window(item)
            for item in (*self.cols, *self.args, *self.kwargs.values())
        )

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
        if not self._db_cols:
            return None

        col_type = infer_col_type(signals_schema, self._db_cols[0])
        for col in self._db_cols[1:]:
            merged = _merge_operand_types(col_type, infer_col_type(signals_schema, col))
            if merged is None:
                raise DataChainColumnError(
                    str(self),
                    "Columns must have the same type to infer result type",
                )
            col_type = merged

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

    def __add__(self, other: ColT | float) -> "Func":
        if isinstance(other, (int, float)):
            res_type = float if isinstance(other, float) else None
            return Func("add", lambda a: a + other, [self], result_type=res_type)
        return Func("add", lambda a1, a2: a1 + a2, [self, other])

    def __radd__(self, other: ColT | float) -> "Func":
        if isinstance(other, (int, float)):
            res_type = float if isinstance(other, float) else None
            return Func("add", lambda a: other + a, [self], result_type=res_type)
        return Func("add", lambda a1, a2: a1 + a2, [other, self])

    def __sub__(self, other: ColT | float) -> "Func":
        if isinstance(other, (int, float)):
            res_type = float if isinstance(other, float) else None
            return Func("sub", lambda a: a - other, [self], result_type=res_type)
        return Func("sub", lambda a1, a2: a1 - a2, [self, other])

    def __rsub__(self, other: ColT | float) -> "Func":
        if isinstance(other, (int, float)):
            res_type = float if isinstance(other, float) else None
            return Func("sub", lambda a: other - a, [self], result_type=res_type)
        return Func("sub", lambda a1, a2: a1 - a2, [other, self])

    def __mul__(self, other: ColT | float) -> "Func":
        if isinstance(other, (int, float)):
            res_type = float if isinstance(other, float) else None
            return Func("mul", lambda a: a * other, [self], result_type=res_type)
        return Func("mul", lambda a1, a2: a1 * a2, [self, other])

    def __rmul__(self, other: ColT | float) -> "Func":
        if isinstance(other, (int, float)):
            res_type = float if isinstance(other, float) else None
            return Func("mul", lambda a: other * a, [self], result_type=res_type)
        return Func("mul", lambda a1, a2: a1 * a2, [other, self])

    def __truediv__(self, other: ColT | float) -> "Func":
        if isinstance(other, (int, float)):
            return Func("div", lambda a: _truediv(a, other), [self], result_type=float)
        return Func("div", _truediv, [self, other], result_type=float)

    def __rtruediv__(self, other: ColT | float) -> "Func":
        if isinstance(other, (int, float)):
            return Func("div", lambda a: _truediv(other, a), [self], result_type=float)
        return Func("div", _truediv, [other, self], result_type=float)

    def __floordiv__(self, other: ColT | float) -> "Func":
        if isinstance(other, (int, float)):
            return Func(
                "floordiv", lambda a: _floordiv(a, other), [self], result_type=int
            )
        return Func("floordiv", _floordiv, [self, other], result_type=int)

    def __rfloordiv__(self, other: ColT | float) -> "Func":
        if isinstance(other, (int, float)):
            return Func(
                "floordiv", lambda a: _floordiv(other, a), [self], result_type=int
            )
        return Func("floordiv", _floordiv, [other, self], result_type=int)

    def __mod__(self, other: ColT | float) -> "Func":
        if isinstance(other, (int, float)):
            return Func("mod", lambda a: a % other, [self], result_type=int)
        return Func("mod", lambda a1, a2: a1 % a2, [self, other], result_type=int)

    def __rmod__(self, other: ColT | float) -> "Func":
        if isinstance(other, (int, float)):
            return Func("mod", lambda a: other % a, [self], result_type=int)
        return Func("mod", lambda a1, a2: a1 % a2, [other, self], result_type=int)

    def __and__(self, other: ColT | float) -> "Func":
        if isinstance(other, (int, float)):
            return Func(
                "and", lambda a: numeric.bit_and(a, other), [self], result_type=int
            )
        return Func(
            "and",
            numeric.bit_and,
            [self, other],
            result_type=int,
        )

    def __rand__(self, other: ColT | float) -> "Func":
        if isinstance(other, (int, float)):
            return Func(
                "and", lambda a: numeric.bit_and(other, a), [self], result_type=int
            )
        return Func(
            "and",
            numeric.bit_and,
            [other, self],
            result_type=int,
        )

    def __or__(self, other: ColT | float) -> "Func":
        if isinstance(other, (int, float)):
            return Func(
                "or", lambda a: numeric.bit_or(a, other), [self], result_type=int
            )
        return Func("or", numeric.bit_or, [self, other], result_type=int)

    def __ror__(self, other: ColT | float) -> "Func":
        if isinstance(other, (int, float)):
            return Func(
                "or", lambda a: numeric.bit_or(other, a), [self], result_type=int
            )
        return Func("or", numeric.bit_or, [other, self], result_type=int)

    def __xor__(self, other: ColT | float) -> "Func":
        if isinstance(other, (int, float)):
            return Func(
                "xor", lambda a: numeric.bit_xor(a, other), [self], result_type=int
            )
        return Func(
            "xor",
            numeric.bit_xor,
            [self, other],
            result_type=int,
        )

    def __rxor__(self, other: ColT | float) -> "Func":
        if isinstance(other, (int, float)):
            return Func(
                "xor", lambda a: numeric.bit_xor(other, a), [self], result_type=int
            )
        return Func(
            "xor",
            numeric.bit_xor,
            [other, self],
            result_type=int,
        )

    def __rshift__(self, other: ColT | float) -> "Func":
        if isinstance(other, (int, float)):
            return Func(
                "rshift",
                lambda a: numeric.bit_rshift(a, other),
                [self],
                result_type=int,
            )
        return Func(
            "rshift",
            numeric.bit_rshift,
            [self, other],
            result_type=int,
        )

    def __rrshift__(self, other: ColT | float) -> "Func":
        if isinstance(other, (int, float)):
            return Func(
                "rshift",
                lambda a: numeric.bit_rshift(other, a),
                [self],
                result_type=int,
            )
        return Func(
            "rshift",
            numeric.bit_rshift,
            [other, self],
            result_type=int,
        )

    def __lshift__(self, other: ColT | float) -> "Func":
        if isinstance(other, (int, float)):
            return Func(
                "lshift",
                lambda a: numeric.bit_lshift(a, other),
                [self],
                result_type=int,
            )
        return Func(
            "lshift",
            numeric.bit_lshift,
            [self, other],
            result_type=int,
        )

    def __rlshift__(self, other: ColT | float) -> "Func":
        if isinstance(other, (int, float)):
            return Func(
                "lshift",
                lambda a: numeric.bit_lshift(other, a),
                [self],
                result_type=int,
            )
        return Func(
            "lshift",
            numeric.bit_lshift,
            [other, self],
            result_type=int,
        )

    def __lt__(self, other: ColT | float) -> "Func":
        if isinstance(other, (int, float, str)):
            return Func("lt", lambda a: a < other, [self], result_type=bool)
        return Func("lt", lambda a1, a2: a1 < a2, [self, other], result_type=bool)

    def __le__(self, other: ColT | float) -> "Func":
        if isinstance(other, (int, float, str)):
            return Func("le", lambda a: a <= other, [self], result_type=bool)
        return Func("le", lambda a1, a2: a1 <= a2, [self, other], result_type=bool)

    def __eq__(self, other):
        if isinstance(other, (int, float, str)):
            return Func("eq", lambda a: a == other, [self], result_type=bool)
        return Func("eq", lambda a1, a2: a1 == a2, [self, other], result_type=bool)

    def __ne__(self, other):
        if isinstance(other, (int, float, str)):
            return Func("ne", lambda a: a != other, [self], result_type=bool)
        return Func("ne", lambda a1, a2: a1 != a2, [self, other], result_type=bool)

    def __gt__(self, other: ColT | float) -> "Func":
        if isinstance(other, (int, float, str)):
            return Func("gt", lambda a: a > other, [self], result_type=bool)
        return Func("gt", lambda a1, a2: a1 > a2, [self, other], result_type=bool)

    def __ge__(self, other: ColT | float) -> "Func":
        if isinstance(other, (int, float, str)):
            return Func("ge", lambda a: a >= other, [self], result_type=bool)
        return Func("ge", lambda a1, a2: a1 >= a2, [self, other], result_type=bool)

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

    def _frame_can_be_empty(self) -> bool:
        if not self._uses_window_frame or self.window is None:
            return False
        bounds = (
            self.window.rows if self.window.rows is not None else self.window.range_
        )
        if bounds is None:
            return False
        start, end = bounds
        return (end is not None and end < 0) or (start is not None and start > 0)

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
        if inner not in NULLABLE_SCALARS:
            return False
        if self._nullable is True:
            return True
        return bool(
            (
                (self.is_window or self.window is not None)
                and self._db_cols
                and self._frame_can_be_empty()
            )
            or any(_source_is_nullable(c, signals_schema) for c in self._db_cols)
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

        for arg in self._db_cols:
            if not isinstance(arg, str):
                continue
            t_with_sub = signals_schema.get_column_type(arg, with_subtree=True)
            if ModelStore.is_pydantic(t_with_sub):
                user_col = arg.replace(DEFAULT_DELIMITER, ".")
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

        if isinstance(col, str) and not string_as_literal:
            if (
                signals_schema is not None
                and (resolved := signals_schema.resolve_arm_path(col)) is not None
            ):
                col = ColumnMeta.to_db_name(resolved)
            column_sql_type = (
                python_to_sql(signals_schema.get_column_type(col))
                if signals_schema
                else sql_type
            )
            if inspect.isclass(column_sql_type):
                column_sql_type = column_sql_type()
            column = Column(col, column_sql_type)
            column.table = table
            return column

        if isinstance(col, ColumnElement) and signals_schema is not None:
            # resolve arm paths inside an expression operand (e.g. case/ifelse)
            return signals_schema.enrich_expr_types(col)

        return col

    def _window_col(
        self,
        key: Any,
        signals_schema: "SignalSchema | None",
        *,
        expand_model: bool = False,
    ) -> list[Any]:
        if not isinstance(key, str):
            if signals_schema is not None and isinstance(key, ColumnElement):
                return [signals_schema.enrich_expr_types(key)]
            return [key]
        if signals_schema is None:
            return [ColumnMeta.to_db_name(key)]
        if (err := signals_schema.multiarm_root_error(key)) is not None:
            raise err
        db_col = signals_schema.to_db_col(key)
        col_type = signals_schema.get_column_type(db_col, with_subtree=True)
        if ModelStore.is_pydantic(col_type):
            if expand_model:
                return list(signals_schema.db_signals(name=key))
            user_col = db_col.replace(DEFAULT_DELIMITER, ".")
            raise DataChainParamsError(
                f"Window specification cannot order by complex object "
                f"column '{user_col}'; use a scalar leaf field instead."
            )
        return [db_col]

    def _window_cols(
        self,
        spec: Any,
        signals_schema: "SignalSchema | None",
        *,
        expand_model: bool = False,
    ) -> list[Any]:
        cols: list[Any] = []
        for item in normalize_window_cols(spec) or ():
            cols.extend(
                self._window_col(item, signals_schema, expand_model=expand_model)
            )
        return cols

    def _window_order_col(self, col: Any, default_desc: bool) -> Any:
        direction_mod = None
        nulls_mod = None
        node = col
        while isinstance(node, UnaryExpression) and node.modifier in (
            operators.asc_op,
            operators.desc_op,
            operators.nulls_first_op,
            operators.nulls_last_op,
        ):
            if node.modifier in (operators.asc_op, operators.desc_op):
                if direction_mod is None:
                    direction_mod = node.modifier
            elif nulls_mod is None:
                nulls_mod = node.modifier
            node = node.element

        if direction_mod is None:
            ordering: ColumnElement[Any] = desc(node) if default_desc else asc(node)
        elif direction_mod is operators.desc_op:
            ordering = desc(node)
        else:
            ordering = asc(node)

        if nulls_mod is operators.nulls_first_op:
            return nulls_first(ordering)
        return nulls_last(ordering)

    def _validate_range_order_by(
        self, order_by_raw: list[Any], signals_schema: "SignalSchema | None"
    ) -> None:
        if signals_schema is None or not order_by_raw:
            return
        key = order_by_raw[0]
        while isinstance(key, UnaryExpression) and key.modifier in (
            operators.asc_op,
            operators.desc_op,
            operators.nulls_first_op,
            operators.nulls_last_op,
        ):
            key = key.element
        order_type = infer_col_type(signals_schema, key)
        order_inner, _ = unwrap_optional(order_type)
        if order_inner not in (int, float):
            type_name = getattr(order_inner, "__name__", str(order_inner))
            raise DataChainParamsError(
                "Window with 'range_' frame requires a numeric (int or float) "
                f"'order_by' column, got {type_name}"
            )

    def _finalize_column(
        self,
        func_col: Any,
        sql_type: Any,
        label: str | None,
        signals_schema: "SignalSchema | None" = None,
        guard_col: Any = None,
    ) -> Any:
        result: Any = func_col

        if self.is_window or self.window is not None:
            if not self.window:
                raise DataChainParamsError(
                    f"Window function {self} requires over() clause with a window spec",
                )
            partition_by = self._window_cols(
                self.window.partition_by, signals_schema, expand_model=True
            )
            order_by_raw = self._window_cols(self.window.order_by, signals_schema)
            if self._uses_window_frame and self.window.range_ is not None:
                self._validate_range_order_by(order_by_raw, signals_schema)
            # NULLS LAST so window ordering matches across backends (SQLite
            # orders NULLs first by default, ClickHouse last).
            order_by = [
                self._window_order_col(item, self.window.desc) for item in order_by_raw
            ]
            over_kwargs: dict[str, Any] = {
                "partition_by": partition_by or None,
                "order_by": order_by or None,
            }
            if self._uses_window_frame:
                if self.window.rows is not None:
                    over_kwargs["rows"] = self.window.rows
                if self.window.range_ is not None:
                    over_kwargs["range_"] = self.window.range_
            elif self._default_window_rows is not None:
                over_kwargs["rows"] = self._default_window_rows
            result = result.over(**over_kwargs)
            if (
                self._uses_window_frame
                and self._frame_can_be_empty()
                and self._db_cols
                and self.name != "count"
            ):
                # Guard empty frames with COUNT(...) OVER (...) > 0 so ClickHouse
                # returns NULL instead of type defaults (0, '', NaN), matching SQLite.
                guard = (
                    sa_func.count().over(**over_kwargs)
                    if self.name == "first"
                    else sa_func.count(guard_col).over(**over_kwargs)
                )
                result = sa_case((guard > 0, result), else_=None)

        result.type = sql_type() if inspect.isclass(sql_type) else sql_type

        if col_name := self.get_col_name(label):
            result = result.label(col_name)

        return result

    def _resolve_arg(
        self,
        arg: Any,
        signals_schema: "SignalSchema | None",
        table: "TableClause | None",
    ) -> Any:
        if isinstance(arg, Func):
            return arg.get_column(signals_schema, table=table)
        if signals_schema is not None and isinstance(arg, ColumnElement):
            return signals_schema.enrich_expr_types(arg)
        return arg

    def _build_func_col(
        self,
        cols: list[Any],
        args: list[Any],
        kwargs: dict[str, Any],
        col_type: "DataType",
        sql_type: Any,
    ) -> Any:
        return self.inner(*cols, *args, **kwargs)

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
            self._resolve_col(col, sql_type, signals_schema, table)
            for col in self._db_cols
        ]

        guard_col: Any = None
        if self._frame_can_be_empty() and cols and self.name != "count":
            guard_col = cols[0]
            if signals_schema is not None:
                cols[0] = _cast_nullable_scalar(
                    cols[0], infer_col_type(signals_schema, self._db_cols[0])
                )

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
        args = [self._resolve_arg(a, signals_schema, table) for a in self.args]
        func_col = self._build_func_col(cols, args, kwargs, col_type, sql_type)
        return self._finalize_column(
            func_col, sql_type, label, signals_schema, guard_col=guard_col
        )


class _TagAwareFunc(Func):
    """A ``Func`` whose first argument may be a tagged union (no single real column);
    it then resolves to that node's ``_type_tag``, else the plain column."""

    def get_column(
        self,
        signals_schema: "SignalSchema | None" = None,
        label: str | None = None,
        table: "TableClause | None" = None,
    ) -> Column:
        col = self._db_cols[0] if self._db_cols else None
        if signals_schema is not None and isinstance(col, str):
            tag_path = signals_schema.type_tag_column(col)
            if tag_path is not None:
                return self._tag_column(tag_path, label, table, signals_schema)
        return super().get_column(signals_schema, label, table)

    def _tag_column(
        self,
        tag_path: str,
        label: str | None,
        table: "TableClause | None",
        signals_schema: "SignalSchema | None" = None,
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
        source_col = self._db_cols[0]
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
    elif isinstance(col, str):
        result_type = signals_schema.get_column_type(col)
    elif isinstance(col, Column):
        result_type = signals_schema.get_column_type(col.name)
    elif isinstance(col, ColumnElement):
        result_type = sql_to_python(signals_schema.enrich_expr_types(col))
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


def _cast_nullable_scalar(
    expr: Any, data_type: "DataType", sql_type: Any = None
) -> Any:
    """Cast a non-nullable scalar expression to its Nullable SQL type."""
    inner, _ = unwrap_optional(data_type)
    if (
        inner in NULLABLE_SCALARS
        and isinstance(expr, ColumnElement)
        and not getattr(expr.type, "dc_nullable", False)
    ):
        target = (
            sql_type
            if sql_type is not None
            else SQLType.as_nullable(python_to_sql(data_type))
        )
        return sa_cast(expr, target)
    return expr


def _datetime_literal_expr(
    value: datetime, *, sql_type: Any = None
) -> ColumnElement[Any]:
    """Build a typed ``CAST('YYYY-MM-DD HH:MM:SS.ffffff' AS DateTime)`` literal.

    Normalizes aware datetimes to UTC and preserves microsecond precision across
    both SQLite and ClickHouse.
    """
    iso_str = normalize_datetime_utc(value).isoformat(" ", timespec="microseconds")
    target = sql_type if sql_type is not None else DCDateTime()
    return sa_cast(sa_literal(iso_str, type_=DCString()), target)


def _literal_or_expr(value: Any, *, sql_type: Any) -> ColumnElement[Any]:
    """Convert a literal or resolved ``ColumnElement`` into a typed SQL expression."""
    raw_val = value.value if isinstance(value, BindParameter) else value
    if isinstance(raw_val, datetime):
        return _datetime_literal_expr(raw_val, sql_type=sql_type)
    if (
        isinstance(sql_type, DCFloat)
        and isinstance(raw_val, int)
        and not isinstance(raw_val, bool)
    ):
        return sa_literal(float(raw_val), type_=sql_type)
    if isinstance(value, ColumnElement):
        return value
    return sa_literal(value, type_=sql_type)


class _TimestampDiffFunc(Func):
    """Computes ``(end - start)`` in seconds as ``float`` (or ``float | None``)."""

    def _validate_datetime_args(self, signals_schema: "SignalSchema | None") -> None:
        if signals_schema is None:
            return
        for col in self._db_cols:
            col_type = infer_col_type(signals_schema, col)
            inner, _ = unwrap_optional(col_type)
            if inner is not datetime:
                type_name = getattr(inner, "__name__", str(inner))
                raise DataChainParamsError(
                    f"timestamp_diff() requires datetime arguments, got {type_name}"
                )

    def get_result_type(
        self, signals_schema: "SignalSchema | None" = None
    ) -> "DataType":
        self._validate_datetime_args(signals_schema)
        return super().get_result_type(signals_schema)


def timestamp_diff(
    end: str | Column | ColumnExpr | Func | datetime,
    start: str | Column | ColumnExpr | Func | datetime,
) -> Func:
    """
    Compute the elapsed time ``(end - start)`` in seconds as a ``float``.

    Works consistently across local and distributed runs with microsecond
    precision, including with window functions such as ``func.lag()`` and
    ``func.lead()``.

    Args:
        end: End timestamp column, expression, ``Func``, or ``datetime`` value.
        start: Start timestamp column, expression, ``Func``, or ``datetime`` value.

    Returns:
        Func: A ``Func`` object returning ``float`` (or ``float | None`` when
            either operand is nullable).

    Example:
        ```py
        w = func.window(partition_by="episode_id", order_by="ts")
        dc.mutate(
            dt=func.timestamp_diff(C("ts"), func.lag("ts", 1).over(w)),
        )
        ```
    """
    cols: list[ColT] = []
    for arg_name, arg in (("end", end), ("start", start)):
        dt_val = arg.value if isinstance(arg, BindParameter) else arg
        if isinstance(dt_val, datetime):
            cols.append(_datetime_literal_expr(dt_val))
        elif isinstance(arg, (str, ColumnElement, Func)):
            cols.append(arg)
        else:
            raise DataChainParamsError(
                f"timestamp_diff() expects '{arg_name}' to be a datetime column, "
                f"expression, Func, or datetime literal, got {type(arg).__name__}"
            )

    return _TimestampDiffFunc(
        "timestamp_diff",
        inner=sql_timestamp_diff,
        cols=cols,
        result_type=float,
    )
