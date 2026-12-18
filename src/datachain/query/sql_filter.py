import operator
from collections.abc import Callable, Iterable, Iterator
from datetime import datetime
from functools import reduce
from operator import and_, or_
from typing import Any

import sqlalchemy as sa
from sqlalchemy.sql import operators as sa_op
from sqlalchemy.sql.elements import (
    BindParameter,
    BooleanClauseList,
    ColumnClause,
    False_,
    Grouping,
    True_,
    UnaryExpression,
    _anonymous_label,
)
from sqlalchemy.sql.selectable import TableClause

from datachain.sql import types as dt

COMPARISONS = (
    operator.eq,
    operator.ne,
    operator.lt,
    operator.le,
    operator.gt,
    operator.ge,
)
UNARY_OPS = (sa_op.inv, sa_op.is_false, sa_op.is_true)
BINARY_OPS = (
    *COMPARISONS,
    sa_op.is_,
    sa_op.is_not,
    sa_op.in_op,
    sa_op.not_in_op,
    sa_op.between_op,
    sa_op.not_between_op,
)

_EXACT_TYPES = (
    sa.Integer,
    sa.BigInteger,
    sa.String,
    sa.Boolean,
    sa.LargeBinary,
    sa.DateTime,
    dt.Int,
    dt.Int32,
    dt.UInt32,
    dt.Int64,
    dt.UInt64,
    dt.String,
    dt.Boolean,
    dt.Binary,
    dt.DateTime,
)


def is_static_bind(node: BindParameter[Any]) -> bool:
    """Whether ``node`` is an anonymous static bind."""
    return not node.callable and isinstance(node.key, _anonymous_label)


def literal(node: Any) -> Any:
    """The value of a static literal, else None."""
    if isinstance(node, BindParameter):
        # another type or a dialect variant may convert the value (e.g. an int as
        # Float); bytes or a time written into the SQL read as text or wall time
        kind = node.type.python_type if type(node.type) in _EXACT_TYPES else None
        if (
            kind is None
            or not is_static_bind(node)
            or node.type._variant_mapping
            or (kind in (bytes, datetime) and node.literal_execute)
        ):
            return None
        values = node.value if isinstance(node.value, (list, tuple)) else [node.value]
        return node.value if all(type(v) is kind for v in values) else None
    if isinstance(node, (True_, False_)):
        return isinstance(node, True_)
    return None


def plain_column(expr: Any, table: TableClause | None = None) -> bool:
    """A column of the relation read: not SQL text, a name written unquoted (it may
    be a keyword), or another relation's column."""
    return (
        isinstance(expr, ColumnClause)
        and not expr.is_literal
        and getattr(expr.name, "quote", None) is not False
        and (expr.table is None or expr.table is table)
    )


def conjuncts(exprs: Iterable[Any]) -> Iterator[Any]:
    for expr in exprs:
        if isinstance(expr, BooleanClauseList) and expr.operator is and_:
            yield from conjuncts(expr.clauses)
        else:
            yield expr


def between_bounds(right: Any) -> tuple[Any, Any] | None:
    bounds = tuple(map(literal, getattr(right, "clauses", ())))
    return bounds if len(bounds) == 2 and None not in bounds else None  # type: ignore[return-value]


def translate(expr: Any, leaf: Callable[[Any, bool], Any], neg: bool = False) -> Any:
    while isinstance(expr, Grouping):
        expr = expr.element
    if isinstance(expr, BooleanClauseList) and expr.operator in (and_, or_):
        parts = [translate(c, leaf, neg) for c in expr.clauses]
        return (
            None
            if not parts or any(p is None for p in parts)
            else reduce(expr.operator, parts)  # type: ignore[arg-type,return-value]
        )
    if isinstance(expr, UnaryExpression) and expr.operator in UNARY_OPS:
        flip = expr.operator is not sa_op.is_true
        inner = translate(expr.element, leaf, neg ^ flip)
        return None if inner is None else (~inner if flip else inner)  # type: ignore[operator]
    return leaf(expr, neg)
