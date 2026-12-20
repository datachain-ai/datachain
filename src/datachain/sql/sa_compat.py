"""SQLAlchemy 2.0/2.1 compatibility helpers and pure SA constant predicates.

Single owner for inspecting SQLAlchemy ``Over`` window frames (2.0 tuples and
2.1 ``FrameClause``) and SQLAlchemy ``BindParameter``/``Null`` literal checks.
"""

import math
from typing import Any

from sqlalchemy.sql.elements import BindParameter, Null, Over


def const_val(expr: Any) -> Any:
    """Unwrap a non-callable SQLAlchemy ``BindParameter`` to its Python value."""
    return (
        expr.value
        if isinstance(expr, BindParameter) and expr.callable is None
        else expr
    )


def is_null_literal(val: Any) -> bool:
    """Whether ``val`` is Python ``None``, SQLAlchemy ``Null``, or a ``None`` bind."""
    return (
        val is None
        or isinstance(val, Null)
        or (
            isinstance(val, BindParameter)
            and val.callable is None
            and val.value is None
        )
    )


def is_nonzero_int_divisor(expr: Any) -> bool:
    """True when ``expr`` is a finite constant whose integer part is nonzero."""
    val = const_val(expr)
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(val)
        and int(val) != 0
    )


def is_zero_constant(expr: Any) -> bool:
    """True when ``expr`` is a numeric (or ``False``) zero constant."""
    val = const_val(expr)
    return isinstance(val, (int, float)) and val == 0


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _frame_bound_offset(bound_type: Any, bind: Any) -> int | float | None:
    name = getattr(bound_type, "name", None)
    if name == "CURRENT_ROW":
        return 0
    if name in ("OFFSET_PRECEDING", "PRECEDING", "OFFSET_FOLLOWING", "FOLLOWING"):
        val = const_val(bind)
        if _is_num(val):
            return -abs(val) if name.endswith("PRECEDING") else abs(val)
        return -1 if name.endswith("PRECEDING") else 1
    return None


def frame_bounds(frame: Any) -> tuple[Any, Any] | None:
    """Extract ``(start, end)`` across SQLAlchemy 2.0 tuples and 2.1 ``FrameClause``."""
    if frame is None:
        return None
    if hasattr(frame, "lower_type") or hasattr(frame, "upper_type"):
        return (
            _frame_bound_offset(
                getattr(frame, "lower_type", None),
                getattr(frame, "lower_bind", None),
            ),
            _frame_bound_offset(
                getattr(frame, "upper_type", None),
                getattr(frame, "upper_bind", None),
            ),
        )
    if isinstance(frame, tuple) and len(frame) == 2:
        return frame
    return None


def frame_can_be_empty(frame: Any) -> bool:
    """Whether ``frame`` (2.0 tuple or 2.1 ``FrameClause``) can exclude current row."""
    bounds = frame_bounds(frame)
    if bounds is None:
        return False
    start, end = bounds
    return (
        (_is_num(end) and end < 0)
        or (_is_num(start) and start > 0)
        or (_is_num(start) and _is_num(end) and start > end)
    )


def over_frame_can_be_empty(node: Over) -> bool:
    """Whether any window frame on ``Over`` (ROWS/RANGE/GROUPS) can be empty."""
    return any(
        frame_can_be_empty(getattr(node, attr, None))
        for attr in ("rows", "range_", "groups")
    )
