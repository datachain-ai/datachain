from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy.sql.elements import ColumnElement

from datachain.lib.utils import DataChainParamsError
from datachain.query.schema import ColumnExpr

WindowColT = str | ColumnExpr
FrameBoundT = int | None
FrameBoundsT = tuple[FrameBoundT, FrameBoundT]


def normalize_window_cols(cols: Any) -> list[Any] | None:
    if cols is None:
        return []
    if isinstance(cols, (str, ColumnElement)):
        return [cols]
    if isinstance(cols, Sequence) and not isinstance(cols, bytes):
        return list(cols)
    return None


def _validate_window_cols(name: str, cols: Any) -> list[WindowColT]:
    items = normalize_window_cols(cols)
    if items is None:
        raise DataChainParamsError(
            f"Invalid {name} {cols!r}: expected str, ColumnExpr, or a sequence of them"
        )
    for item in items:
        if not isinstance(item, (str, ColumnElement)):
            raise DataChainParamsError(
                f"Invalid {name} element {item!r}: expected str or ColumnExpr"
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
    if start is not None and end is not None and start > end:
        raise DataChainParamsError(
            f"Invalid {name} frame bounds ({start}, {end}): "
            "start cannot be greater than end"
        )
    return (start, end)


@dataclass
class Window:
    """Represents a window specification for DataChain window functions."""

    partition_by: WindowColT | Sequence[WindowColT] | None = None
    order_by: WindowColT | Sequence[WindowColT] | None = None
    desc: bool = False
    rows: FrameBoundsT | None = None
    range_: FrameBoundsT | None = None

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
        partition_by (str | ColumnExpr | Sequence[str | ColumnExpr] | None, optional):
            Column name(s) or expression(s) by which to partition the result set.
            Rows with the same partition key values are grouped together. If None,
            all rows form a single partition.
        order_by (str | ColumnExpr | Sequence[str | ColumnExpr] | None, optional):
            Column name(s) or expression(s) by which to order rows within each
            partition. Individual expressions may carry explicit direction modifiers
            such as `C("ts").desc()`.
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
