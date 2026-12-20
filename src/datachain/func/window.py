from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import asc, desc, nulls_first, nulls_last
from sqlalchemy.sql import operators
from sqlalchemy.sql.elements import (
    BindParameter,
    ClauseElement,
    ColumnClause,
    ColumnElement,
    FunctionFilter,
    Label,
    Over,
    UnaryExpression,
    WithinGroup,
)
from sqlalchemy.sql.functions import FunctionElement, _FunctionGenerator
from sqlalchemy.sql.selectable import Exists, SelectBase

from datachain.lib.data_model import unwrap_optional
from datachain.lib.schema.graph import resolve_node
from datachain.lib.utils import DataChainParamsError
from datachain.query.schema import (
    ORDER_MODIFIERS,
    Column,
    ColumnExpr,
    ColumnMeta,
    extract_order_flags,
    iter_expr_nodes,
    unwrap_order_modifiers,
)
from datachain.query.schema_sql import node_column
from datachain.sql.sa_compat import is_null_literal

from .base import Function

if TYPE_CHECKING:
    from sqlalchemy import TableClause

    from datachain.lib.signal_schema import SignalSchema

WindowColT = str | ColumnExpr | Function
FrameBoundT = int | None
FrameBoundsT = tuple[FrameBoundT, FrameBoundT]
_MAX_INT64 = (1 << 63) - 1

_ORDER_MODIFIER_WRAPPERS: dict[Any, Callable[[Any], ColumnElement[Any]]] = {
    operators.asc_op: asc,
    operators.desc_op: desc,
    operators.nulls_first_op: nulls_first,
    operators.nulls_last_op: nulls_last,
}


def _attach_order_modifiers(node: Any, modifiers: Sequence[Any]) -> Any:
    for mod in reversed(modifiers):
        node = _ORDER_MODIFIER_WRAPPERS[mod](node)
    return node


def normalize_window_cols(cols: Any) -> list[Any] | None:
    if cols is None:
        return []
    if isinstance(cols, (str, ColumnElement, Function)):
        return [cols]
    if isinstance(cols, Sequence) and not isinstance(cols, bytes):
        return list(cols)
    return None


def _validate_window_cols(name: str, cols: Any) -> list[WindowColT]:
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
        if contains_window(item) or (
            isinstance(item, Function) and getattr(item, "is_window", False)
        ):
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
        bind_expr: Callable[[Any], Any] | None = None,
    ) -> dict[str, Any]:
        """Resolve window clauses into keyword arguments for SQLAlchemy ``over()``."""
        partition_by = _resolve_window_cols(
            self.partition_by,
            signals_schema,
            expand_model=True,
            table=table,
            bind_expr=bind_expr,
        )
        order_by_raw = _resolve_window_cols(
            self.order_by, signals_schema, table=table, bind_expr=bind_expr
        )
        if use_frame and self.range_ is not None:
            _validate_range_order_by(
                normalize_window_cols(self.order_by) or [],
                signals_schema,
                bind_expr=bind_expr,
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


def _bind_col_name(
    name: str | Column, table: "TableClause | None", modifiers: Sequence[Any]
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
    bind_expr: Callable[[Any], Any] | None = None,
) -> list[Any]:
    key, modifiers = unwrap_order_modifiers(key)
    is_col_ref = isinstance(key, str) or (
        isinstance(key, Column) and bool(key.name) and signals_schema is not None
    )
    if not is_col_ref:
        if isinstance(key, (Function, ColumnElement)):
            if bind_expr is not None:
                resolved_expr: Any = bind_expr(key).sa_expr
            elif isinstance(key, Function):
                resolved_expr = key.get_column(None, table=table)
            else:
                resolved_expr = key
            while isinstance(resolved_expr, Label):
                resolved_expr = resolved_expr.element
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
    bind_expr: Callable[[Any], Any] | None = None,
) -> list[Any]:
    cols: list[Any] = []
    for item in normalize_window_cols(spec) or ():
        cols.extend(
            _resolve_window_col(
                item,
                signals_schema,
                expand_model=expand_model,
                table=table,
                bind_expr=bind_expr,
            )
        )
    return cols


def _window_order_col(col: Any, default_desc: bool) -> Any:
    node, modifiers = unwrap_order_modifiers(col)
    direction_mod, nulls_mod = extract_order_flags(modifiers)
    use_desc = (
        default_desc if direction_mod is None else direction_mod is operators.desc_op
    )
    ordering: ColumnElement[Any] = desc(node) if use_desc else asc(node)
    return (
        nulls_first(ordering)
        if nulls_mod is operators.nulls_first_op
        else nulls_last(ordering)
    )


def _validate_range_order_by(
    order_by_raw: list[Any],
    signals_schema: "SignalSchema | None",
    *,
    bind_expr: Callable[[Any], Any] | None = None,
) -> None:
    if signals_schema is None or not order_by_raw:
        return
    key, _ = unwrap_order_modifiers(order_by_raw[0])
    if isinstance(key, (str, Column)):
        order_type = resolve_node(signals_schema.graph, key, allow_subtree=False).typ
    else:
        assert bind_expr is not None
        order_type = bind_expr(key).py_type
    order_inner, _ = unwrap_optional(order_type)
    if order_inner not in (int, float):
        type_name = (
            "None"
            if order_inner is Any and is_null_literal(key)
            else getattr(order_inner, "__name__", str(order_inner))
        )
        raise DataChainParamsError(
            "Window with 'range_' frame requires a numeric (int or float) "
            f"'order_by' column, got {type_name}"
        )


def _func_children(node: Any) -> Iterable[Any]:
    if isinstance(node, BindParameter):
        items = node.value if isinstance(node.value, (list, tuple)) else (node.value,)
        return [x for x in items if isinstance(x, (ClauseElement, Function))]
    if isinstance(node, ClauseElement):
        return node.get_children()
    if isinstance(node, Function):
        return (
            *getattr(node, "cols", ()),
            *getattr(node, "args", ()),
            *getattr(node, "kwargs", {}).values(),
        )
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


def contains_window(obj: Any) -> bool:
    """Return True if ``obj`` contains a window expression outside a nested subquery."""
    return any(
        is_sa_window(node)
        or (
            isinstance(node, Function)
            and (
                getattr(node, "is_window", False)
                or getattr(node, "window", None) is not None
            )
        )
        for node in iter_func_nodes(obj, stop_at=lambda n: isinstance(n, SelectBase))
    )


def contains_unwindowed_aggregate(obj: Any) -> bool:
    """Whether ``obj`` has a DataChain or SQLAlchemy aggregate outside any window."""
    return any(
        (isinstance(node, Function) and getattr(node, "is_agg", False))
        or is_sa_agg(node)
        for node in iter_func_nodes(
            obj,
            stop_at=lambda n: (
                isinstance(n, (Over, SelectBase))
                or (isinstance(n, Function) and getattr(n, "window", None) is not None)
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
    stack: list[tuple[Any, bool, bool]] = [(expr, False, False)]
    while stack:
        node, in_agg, str_lit = stack.pop()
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
        is_fn = isinstance(el, Function)
        if (
            getattr(el, "is_window", False) or getattr(el, "window", None)
            if is_fn
            else isinstance(el, ColumnElement) and is_sa_window(el)
        ):
            raise exc_cls(f"{op_name} '{param_name}' cannot contain window functions")
        if (
            getattr(el, "is_agg", False)
            if is_fn
            else isinstance(el, ColumnElement) and is_sa_agg(el)
        ):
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
