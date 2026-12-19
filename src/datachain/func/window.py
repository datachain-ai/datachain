from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import asc, desc, nulls_first, nulls_last
from sqlalchemy.sql import operators
from sqlalchemy.sql.elements import (
    BindParameter,
    ClauseElement,
    ColumnElement,
    Over,
    UnaryExpression,
)
from sqlalchemy.sql.functions import FunctionElement, _FunctionGenerator
from sqlalchemy.sql.selectable import Exists, ScalarSelect, SelectBase, Subquery
from sqlalchemy.sql.sqltypes import NullType as sa_NullType
from sqlalchemy.sql.visitors import iterate

from datachain.lib.data_model import unwrap_optional
from datachain.lib.schema.graph import resolve_node
from datachain.lib.utils import DataChainParamsError
from datachain.query.schema import Column, ColumnExpr, ColumnMeta
from datachain.query.schema_expr import bind_expr
from datachain.query.schema_sql import node_column

from .base import Function

if TYPE_CHECKING:
    from sqlalchemy import TableClause

    from datachain.lib.signal_schema import SignalSchema

WindowColT = str | ColumnExpr | Function
FrameBoundT = int | None
FrameBoundsT = tuple[FrameBoundT, FrameBoundT]
_MAX_INT64 = (1 << 63) - 1


def normalize_window_cols(cols: Any) -> list[Any] | None:
    if cols is None:
        return []
    if isinstance(cols, (str, ColumnElement, Function)):
        return [cols]
    if isinstance(cols, Sequence) and not isinstance(cols, bytes):
        return list(cols)
    return None


def _validate_window_cols(name: str, cols: Any) -> list[WindowColT]:
    from .aggregate import _contains_unwindowed_aggregate, _has_order_modifier

    items = normalize_window_cols(cols)
    if items is None:
        raise DataChainParamsError(
            f"Invalid {name} {cols!r}: expected str, ColumnExpr, Func, "
            "or a sequence of them"
        )
    for item in items:
        if not isinstance(item, (str, ColumnElement, Function)):
            raise DataChainParamsError(
                f"Invalid {name} element {item!r}: expected str, ColumnExpr, or Func"
            )
        if contains_window(item):
            raise DataChainParamsError(f"Window {name} cannot contain window functions")
        if _contains_unwindowed_aggregate(item):
            raise DataChainParamsError(
                f"Window {name} cannot contain aggregate functions"
            )
        if name == "partition_by" and _has_order_modifier(item):
            raise DataChainParamsError(
                "Window partition_by cannot use ordering modifiers "
                "(.asc()/.desc()/nulls_first()/nulls_last())"
            )
    return items


def _validate_frame_bounds(name: str, bounds: Any) -> FrameBoundsT:
    if (
        not isinstance(bounds, Sequence)
        or isinstance(bounds, (str, bytes))
        or len(bounds) != 2
    ):
        raise DataChainParamsError(
            f"Invalid {name} frame bounds {bounds!r}: expected a 2-tuple (start, end)"
        )
    start, end = bounds
    for bound in (start, end):
        if bound is not None and (
            isinstance(bound, bool) or not isinstance(bound, int)
        ):
            raise DataChainParamsError(
                f"Invalid {name} frame bound {bound!r}: expected int or None"
            )
        if bound is not None and abs(bound) > _MAX_INT64:
            raise DataChainParamsError(
                f"Invalid {name} frame bound {bound!r}: exceeds 64-bit integer range"
            )
    if start is not None and end is not None and start > end:
        raise DataChainParamsError(
            f"Invalid {name} frame bounds ({start}, {end}): "
            "start cannot be greater than end"
        )
    return (start, end)


def _inner_eq(a: Any, b: Any) -> bool:
    if a == b:
        return True
    if type(a) is not type(b):
        return False
    if hasattr(a, "__code__") and hasattr(b, "__code__"):
        return (
            a.__code__.co_code == b.__code__.co_code
            and a.__code__.co_consts == b.__code__.co_consts
            and _window_val_eq(
                [c.cell_contents for c in (a.__closure__ or ())],
                [c.cell_contents for c in (b.__closure__ or ())],
            )
        )
    if isinstance(a, _FunctionGenerator):
        return a.__dict__ == b.__dict__
    return False


def _window_val_eq(a: Any, b: Any) -> bool:  # noqa: PLR0911
    """Structural equality safe for ``Function`` and ``ColumnElement`` values."""
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, Function):
        return (
            a.name == b.name
            and _inner_eq(getattr(a, "inner", None), getattr(b, "inner", None))
            and _window_val_eq(a.cols, b.cols)
            and _window_val_eq(a.args, b.args)
            and _window_val_eq(getattr(a, "kwargs", {}), getattr(b, "kwargs", {}))
            and getattr(a, "window", None) == getattr(b, "window", None)
            and getattr(a, "col_label", None) == getattr(b, "col_label", None)
            and getattr(a, "result_type", None) == getattr(b, "result_type", None)
            and getattr(a, "is_window", False) == getattr(b, "is_window", False)
            and getattr(a, "is_agg", False) == getattr(b, "is_agg", False)
        )
    if isinstance(a, ClauseElement):
        if isinstance(a, BindParameter):
            return _window_val_eq(a.value, b.value) and type(a.type) is type(b.type)
        return bool(a.compare(b)) and _window_val_eq(
            [el.value for el in iterate(a) if isinstance(el, BindParameter)],
            [el.value for el in iterate(b) if isinstance(el, BindParameter)],
        )
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(
            _window_val_eq(x, y) for x, y in zip(a, b, strict=True)
        )
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_window_val_eq(a[k], b[k]) for k in a)
    return bool(a == b)


@dataclass
class Window:  # noqa: PLW1641
    """Represents a window specification for DataChain window functions."""

    partition_by: WindowColT | Sequence[WindowColT] | None = None
    order_by: WindowColT | Sequence[WindowColT] | None = None
    desc: bool = False
    rows: FrameBoundsT | None = None
    range_: FrameBoundsT | None = None

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Window):
            return NotImplemented
        return (
            _window_val_eq(self.partition_by, other.partition_by)
            and _window_val_eq(self.order_by, other.order_by)
            and self.desc == other.desc
            and self.rows == other.rows
            and self.range_ == other.range_
        )

    def __post_init__(self) -> None:
        _validate_window_cols("partition_by", self.partition_by)
        order_by = _validate_window_cols("order_by", self.order_by)
        if self.rows is not None and self.range_ is not None:
            raise DataChainParamsError(
                "Window cannot specify both 'rows' and 'range_' frame bounds"
            )
        if self.rows is not None:
            self.rows = _validate_frame_bounds("rows", self.rows)
        if self.range_ is not None:
            self.range_ = _validate_frame_bounds("range_", self.range_)
            if self.order_by is None:
                raise DataChainParamsError(
                    "Window with 'range_' frame requires 'order_by'"
                )
            if len(order_by) != 1:
                raise DataChainParamsError(
                    "Window with 'range_' frame requires a single 'order_by' column"
                )

    def can_frame_be_empty(self) -> bool:
        """Return True if the explicit frame bounds can exclude the current row."""
        bounds = self.rows if self.rows is not None else self.range_
        if bounds is None:
            return False
        start, end = bounds
        return (end is not None and end < 0) or (start is not None and start > 0)

    def to_over_kwargs(
        self,
        signals_schema: "SignalSchema | None",
        *,
        use_frame: bool = True,
        table: "TableClause | None" = None,
    ) -> dict[str, Any]:
        """Resolve window clauses into keyword arguments for SQLAlchemy ``over()``."""
        partition_by = _resolve_window_cols(
            self.partition_by, signals_schema, expand_model=True, table=table
        )
        order_by_raw = _resolve_window_cols(self.order_by, signals_schema, table=table)
        if use_frame and self.range_ is not None:
            _validate_range_order_by(
                normalize_window_cols(self.order_by) or [], signals_schema
            )
        # NULLS LAST so window ordering matches across backends (SQLite
        # orders NULLs first by default, ClickHouse last).
        order_by = [_window_order_col(item, self.desc) for item in order_by_raw]
        over_kwargs: dict[str, Any] = {
            "partition_by": partition_by or None,
            "order_by": order_by or None,
        }
        if use_frame:
            if self.rows is not None:
                over_kwargs["rows"] = self.rows
            if self.range_ is not None:
                over_kwargs["range_"] = self.range_
        return over_kwargs


_ORDER_MODIFIERS = (
    operators.asc_op,
    operators.desc_op,
    operators.nulls_first_op,
    operators.nulls_last_op,
)
_ORDER_MODIFIER_WRAPPERS: dict[Any, Callable[[Any], ColumnElement[Any]]] = {
    operators.asc_op: asc,
    operators.desc_op: desc,
    operators.nulls_first_op: nulls_first,
    operators.nulls_last_op: nulls_last,
}


def _unwrap_order_modifiers(col: Any) -> tuple[Any, list[Any]]:
    modifiers: list[Any] = []
    node = col
    while isinstance(node, UnaryExpression) and node.modifier in _ORDER_MODIFIERS:
        modifiers.append(node.modifier)
        node = node.element
    return node, modifiers


def _attach_order_modifiers(node: Any, modifiers: list[Any]) -> Any:
    for mod in reversed(modifiers):
        node = _ORDER_MODIFIER_WRAPPERS[mod](node)
    return node


def _bind_col_name(
    name: str | Column, table: "TableClause | None", modifiers: list[Any]
) -> Any:
    if table is not None:
        col_node = Column(name.name if isinstance(name, Column) else name)
        col_node.table = table
        return _attach_order_modifiers(col_node, modifiers)
    node = Column(name) if modifiers and isinstance(name, str) else name
    return _attach_order_modifiers(node, modifiers)


def _resolve_window_col(
    key: Any,
    signals_schema: "SignalSchema | None",
    *,
    expand_model: bool = False,
    table: "TableClause | None" = None,
) -> list[Any]:
    key, modifiers = _unwrap_order_modifiers(key)
    is_col_ref = isinstance(key, str) or (
        isinstance(key, Column) and bool(key.name) and signals_schema is not None
    )
    if not is_col_ref:
        if isinstance(key, (Function, ColumnElement)):
            from .func import _resolve_expr_operand

            resolved_expr: Any = _resolve_expr_operand(key, signals_schema, table)
        else:
            resolved_expr = key
        return [_attach_order_modifiers(resolved_expr, modifiers)]
    if signals_schema is None:
        assert isinstance(key, str)
        return [_bind_col_name(ColumnMeta.to_db_name(key), table, modifiers)]
    resolved = resolve_node(
        signals_schema.graph,
        key,
        allow_subtree=True,
        allow_tagged_root=False,
    )
    if resolved.model_cls is not None:
        if expand_model and not modifiers:
            return [
                _bind_col_name(leaf.db_name, table, [])
                for leaf in resolved.iter_leaves()
            ]
        raise DataChainParamsError(
            f"Window specification cannot order by complex object "
            f"column '{resolved.dotted}'; use a scalar leaf field instead."
        )
    if modifiers:
        return [_attach_order_modifiers(node_column(resolved, table), modifiers)]
    return [_bind_col_name(resolved.db_name, table, [])]


def _resolve_window_cols(
    spec: Any,
    signals_schema: "SignalSchema | None",
    *,
    expand_model: bool = False,
    table: "TableClause | None" = None,
) -> list[Any]:
    cols: list[Any] = []
    for item in normalize_window_cols(spec) or ():
        cols.extend(
            _resolve_window_col(
                item, signals_schema, expand_model=expand_model, table=table
            )
        )
    return cols


def _window_order_col(col: Any, default_desc: bool) -> Any:
    node, modifiers = _unwrap_order_modifiers(col)
    direction_mod = next(
        (m for m in modifiers if m in (operators.asc_op, operators.desc_op)), None
    )
    nulls_mod = next(
        (
            m
            for m in modifiers
            if m in (operators.nulls_first_op, operators.nulls_last_op)
        ),
        None,
    )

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
    order_by_raw: list[Any], signals_schema: "SignalSchema | None"
) -> None:
    if signals_schema is None or not order_by_raw:
        return
    key, _ = _unwrap_order_modifiers(order_by_raw[0])
    if isinstance(key, (str, Column)):
        order_type = resolve_node(signals_schema.graph, key, allow_subtree=False).typ
    else:
        from .func import _is_null_literal, expand_func_binds

        if _is_null_literal(key) or isinstance(getattr(key, "type", None), sa_NullType):
            raise DataChainParamsError(
                "Window with 'range_' frame requires a numeric (int or float) "
                "'order_by' column, got None"
            )
        order_type = bind_expr(
            expand_func_binds(key, signals_schema), signals_schema.graph
        ).py_type
    order_inner, _ = unwrap_optional(order_type)
    if order_inner not in (int, float):
        type_name = getattr(order_inner, "__name__", str(order_inner))
        raise DataChainParamsError(
            "Window with 'range_' frame requires a numeric (int or float) "
            f"'order_by' column, got {type_name}"
        )


_SQL_WINDOW_NAMES = frozenset(
    str.split(
        "row_number rank dense_rank first first_value last_value nth_value "
        "ntile lag lead cume_dist percent_rank"
    )
)
_SUBQUERY_TYPES = (SelectBase, ScalarSelect, Subquery, Exists)


def _is_sql_window(obj: Any) -> bool:
    return isinstance(obj, Over) or (
        isinstance(obj, FunctionElement)
        and (getattr(obj, "name", None) or "").lower() in _SQL_WINDOW_NAMES
    )


def contains_window(obj: Any) -> bool:
    """Return True if ``obj`` contains a window expression outside a nested subquery."""
    if isinstance(obj, _SUBQUERY_TYPES):
        return False
    if _is_sql_window(obj):
        return True
    if isinstance(obj, Function):
        if getattr(obj, "is_window", False) or getattr(obj, "window", None) is not None:
            return True
        has_window = getattr(obj, "has_window", None)
        return bool(has_window()) if callable(has_window) else False
    if isinstance(obj, BindParameter):
        return contains_window(obj.value)
    children = (
        obj.values()
        if isinstance(obj, dict)
        else obj
        if isinstance(obj, (tuple, list))
        else obj.get_children()
        if isinstance(obj, ClauseElement)
        else ()
    )
    return any(contains_window(child) for child in children)


def validate_window_placement(op_name: str, *exprs: Any) -> None:
    """Reject window expressions in SQL clauses that forbid them (WHERE/GROUP BY)."""
    if any(contains_window(expr) for expr in exprs):
        raise DataChainParamsError(
            f"Window functions cannot be used in {op_name}(); "
            "compute the window column with mutate() first."
        )


def window(
    partition_by: WindowColT | Sequence[WindowColT] | None = None,
    order_by: WindowColT | Sequence[WindowColT] | None = None,
    desc: bool = False,
    *,
    rows: FrameBoundsT | None = None,
    range_: FrameBoundsT | None = None,
) -> Window:
    """
    Defines a window specification for DataChain window functions.

    The `window` function specifies how to partition, order, and frame the result
    set for the associated window function.

    Args:
        partition_by (WindowColT | Sequence[WindowColT] | None, optional):
            Column name(s), `ColumnExpr` expression(s), or scalar `Func` expression(s)
            by which to partition the result set. Rows with the same partition key
            values are grouped together. If None, all rows form a single partition.
        order_by (WindowColT | Sequence[WindowColT] | None, optional):
            Column name(s), `ColumnExpr` expression(s), or scalar `Func` expression(s)
            by which to order rows within each partition. Individual `ColumnExpr`
            expressions may carry explicit direction modifiers such as `C("ts").desc()`.
        desc (bool, optional): If True, order expressions without an explicit
            direction modifier are ordered descending. Defaults to False (ascending).
        rows (tuple[int | None, int | None] | None, optional): Row-offset frame
            bounds `(start, end)` relative to the current row: `None` means
            unbounded from the start of the partition (for `start`) or to the end
            of the partition (for `end`), `0` means the current row, negative ints
            mean rows before the current row, and positive ints mean rows after
            the current row. Mutually exclusive with `range_`.
        range_ (tuple[int | None, int | None] | None, optional): Value-range frame
            bounds `(start, end)` relative to the current row's `order_by` value.
            Uses the same bound conventions as `rows`. Requires a single numeric
            (`int` or `float`) `order_by` column. Note that `None` values in
            `order_by` may behave differently across execution environments when
            using `range_` frames. Mutually exclusive with `rows`.

    Returns:
        Window: A `Window` object representing the window specification.

    Example:
        ```py
        w = func.window(partition_by=["episode_id", "sensor"], order_by="ts")
        w_roll = func.window(
            partition_by=["episode_id", "sensor"],
            order_by="ts",
            rows=(-2, 0),
        )
        dc.mutate(
            row_number=func.row_number().over(w),
            prev_value=func.lag("value", 1).over(w),
            rolling_avg=func.avg("value").over(w_roll),
        )
        ```
    """
    return Window(partition_by, order_by, desc, rows=rows, range_=range_)
