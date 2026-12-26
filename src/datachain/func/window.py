from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy.sql.elements import (
    BindParameter,
    ClauseElement,
    ColumnClause,
    ColumnElement,
    FunctionFilter,
    Over,
    UnaryExpression,
    WithinGroup,
)
from sqlalchemy.sql.functions import FunctionElement, _FunctionGenerator
from sqlalchemy.sql.selectable import Exists, SelectBase

from datachain.lib.utils import DataChainParamsError
from datachain.query.schema import (
    ORDER_MODIFIERS,
    ColumnExpr,
    ColumnMeta,
    iter_expr_nodes,
)
from datachain.sql.sa_compat import frame_can_be_empty

from .base import Function

WindowColT = str | ColumnExpr | Function
FrameBoundT = int | None
FrameBoundsT = tuple[FrameBoundT, FrameBoundT]
_MAX_INT64 = (1 << 63) - 1


def _normalize_window_cols(cols: Any) -> list[Any] | None:
    if cols is None:
        return []
    if isinstance(cols, (str, ColumnElement, Function)):
        return [cols]
    if isinstance(cols, Sequence) and not isinstance(cols, bytes):
        return list(cols)
    return None


def _validate_window_cols(name: str, cols: Any) -> list[WindowColT]:
    items = _normalize_window_cols(cols)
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
        if contains_unwindowed_aggregate(item):
            raise DataChainParamsError(
                f"Window {name} cannot contain aggregate functions"
            )
        if name == "partition_by" and has_order_modifier(item):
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
            and _window_val_eq(a.__defaults__, b.__defaults__)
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
            and _window_val_eq(a.kwargs, b.kwargs)
            and a.window == b.window
            and a.col_label == b.col_label
            and a.result_type == b.result_type
            and a.is_window == b.is_window
            and a.is_agg == b.is_agg
        )
    if isinstance(a, ClauseElement):
        if isinstance(a, BindParameter):
            return _window_val_eq(a.value, b.value) and type(a.type) is type(b.type)
        return bool(a.compare(b)) and _window_val_eq(
            [el.value for el in iter_expr_nodes(a) if isinstance(el, BindParameter)],
            [el.value for el in iter_expr_nodes(b) if isinstance(el, BindParameter)],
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
        return frame_can_be_empty(self.rows if self.rows is not None else self.range_)


def _func_children(node: Any) -> Iterable[Any]:
    if isinstance(node, BindParameter):
        items = node.value if isinstance(node.value, (list, tuple)) else (node.value,)
        return [x for x in items if isinstance(x, (ClauseElement, Function))]
    if isinstance(node, ClauseElement):
        return node.get_children()
    if isinstance(node, Function):
        return (*node.cols, *node.args, *node.kwargs.values())
    if isinstance(node, (tuple, list)):
        return node
    if isinstance(node, dict):
        return node.values()
    return ()


def iter_func_nodes(
    expr: Any, *, stop_at: Callable[[Any], bool] | None = None
) -> Iterator[Any]:
    """Yield every SA and DataChain ``Function`` node in ``expr`` once."""
    return iter_expr_nodes(expr, stop_at=stop_at, children=_func_children)


def has_order_modifier(expr: Any) -> bool:
    """Whether ``expr`` contains an ORDER BY modifier outside nested subqueries."""
    return any(
        isinstance(node, UnaryExpression) and node.modifier in ORDER_MODIFIERS
        for node in iter_func_nodes(expr, stop_at=lambda n: isinstance(n, SelectBase))
    )


def _is_window_node(node: Any) -> bool:
    if isinstance(node, Function):
        return node.is_window or node.window is not None
    return is_sa_window(node)


def _is_agg_node(node: Any) -> bool:
    return node.is_agg if isinstance(node, Function) else is_sa_agg(node)


def contains_window(obj: Any) -> bool:
    """Return True if ``obj`` contains a window expression outside a nested subquery."""
    return any(
        _is_window_node(node)
        for node in iter_func_nodes(obj, stop_at=lambda n: isinstance(n, SelectBase))
    )


def contains_unwindowed_aggregate(obj: Any) -> bool:
    """Whether ``obj`` has a DataChain or SQLAlchemy aggregate outside any window."""
    return any(
        _is_agg_node(node)
        for node in iter_func_nodes(
            obj,
            stop_at=lambda n: (
                isinstance(n, (Over, SelectBase))
                or (isinstance(n, Function) and n.window is not None)
            ),
        )
    )


_SQL_WINDOW_FUNC_NAMES = frozenset(
    str.split(
        "cume_dist dense_rank first_value lag last_value lead nth_value "
        "ntile percent_rank rank row_number"
    )
)
_SQL_AGG_FUNC_NAMES = frozenset(
    str.split(
        "aggregate_strings any_value arg_max arg_min argmax argmin array_agg "
        "avg avgif bit_and bit_or bit_xor bool_and bool_or collect count "
        "count_distinct countif every group_concat grouparray json_agg "
        "json_group_array json_object_agg max median min mode percentile_cont "
        "percentile_disc stddev stddev_pop stddev_samp string_agg sum sumif "
        "total uniq uniqexact var_pop var_samp variance xor_agg"
    )
)
_SCALAR_MULTIARG_FUNCS = frozenset({"min", "max", "bit_and", "bit_or", "bit_xor"})


def is_sa_window(el: Any) -> bool:
    return isinstance(el, Over) or (
        isinstance(el, FunctionElement)
        and (getattr(el, "name", None) or "").lower() in _SQL_WINDOW_FUNC_NAMES
    )


def is_sa_agg(el: Any) -> bool:
    if isinstance(el, (WithinGroup, FunctionFilter)):
        return True
    if not isinstance(el, FunctionElement):
        return False
    name = (getattr(el, "name", None) or "").lower()
    if name in _SCALAR_MULTIARG_FUNCS and len(tuple(el.clauses)) > 1:
        return False
    return name in _SQL_AGG_FUNC_NAMES


def inspect_expr(expr: Any) -> tuple[bool, set[str], set[str]]:
    """Return ``(has_unwindowed_agg, outside_refs, all_refs)`` for ``expr``."""
    has_agg, outside, refs = False, set(), set()
    seen: set[tuple[int, bool, bool]] = set()
    stack: list[tuple[Any, bool, bool]] = [(expr, False, False)]
    while stack:
        node, in_agg, str_lit = stack.pop()
        if not isinstance(node, str):
            key = (id(node), in_agg, str_lit)
            if key in seen:
                continue
            seen.add(key)
        if isinstance(node, ColumnClause):
            name = node.name if not node.is_literal and node.name else None
        elif isinstance(node, str) and not str_lit:
            name = node
        else:
            if isinstance(node, (SelectBase, Exists, Over)):
                pass
            elif isinstance(node, Function) and node.window is None:
                has_agg, ca = has_agg or node.is_agg, in_agg or node.is_agg
                stack.extend((c, ca, isinstance(c, tuple)) for c in node.cols)
                stack.extend((x, ca, True) for x in (*node.args, *node.kwargs.values()))
            elif isinstance(node, BindParameter):
                stack.append((node.value, in_agg, True))
            elif isinstance(node, ClauseElement):
                is_agg = is_sa_agg(node)
                has_agg = has_agg or is_agg
                stack.extend((c, in_agg or is_agg, True) for c in node.get_children())
            elif isinstance(node, (tuple, list)):
                stack.extend((x, in_agg, str_lit) for x in node)
            elif isinstance(node, dict):
                stack.extend((x, in_agg, True) for x in node.values())
            continue
        if name:
            db = ColumnMeta.to_db_name(name)
            refs.add(db)
            if not in_agg:
                outside.add(db)
    return has_agg, outside, refs


def validate_no_window_or_agg(
    node: Any,
    op_name: str,
    param_name: str,
    *,
    exc_cls: type[Exception] = DataChainParamsError,
) -> None:
    """Reject DataChain or native SQLAlchemy window/aggregate functions."""
    for el in iter_func_nodes(node):
        if _is_window_node(el):
            raise exc_cls(f"{op_name} '{param_name}' cannot contain window functions")
        if _is_agg_node(el):
            raise exc_cls(
                f"{op_name} '{param_name}' cannot contain aggregate functions"
            )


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
