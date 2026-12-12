import operator
from collections.abc import Iterable, Iterator
from operator import and_
from typing import Any

import sqlalchemy as sa
from sqlalchemy.sql.elements import (
    BindParameter,
    BooleanClauseList,
    ColumnClause,
    False_,
    True_,
    _anonymous_label,
)

from datachain.sql import types as dt

COMPARISONS = (
    operator.eq,
    operator.ne,
    operator.lt,
    operator.le,
    operator.gt,
    operator.ge,
)

_EXACT_TYPES = (
    sa.Integer,
    sa.BigInteger,
    sa.String,
    sa.Boolean,
    sa.LargeBinary,
    dt.Int,
    dt.Int32,
    dt.UInt32,
    dt.Int64,
    dt.UInt64,
    dt.String,
    dt.Boolean,
    dt.Binary,
)


def literal(node: Any) -> Any:
    """The value of a static literal, else None."""
    if isinstance(node, BindParameter):
        # a callable's or a named parameter's value is known only at execution
        named = not isinstance(node.key, _anonymous_label)
        if node.callable or named:
            return None
        # another type or a dialect variant may convert the value (e.g. an int as
        # Float), and SQLite reads bytes written into the SQL as text
        if (
            type(node.type) not in _EXACT_TYPES
            or node.type._variant_mapping
            or (node.type.python_type is bytes and node.literal_execute)
            or not _fits_type(node)
        ):
            return None
        return node.value
    if isinstance(node, (True_, False_)):
        return isinstance(node, True_)
    return None


def _fits_type(node: BindParameter) -> bool:
    """Whether the bind's value is of its declared type, which SQL converts it to."""
    python_type = node.type.python_type
    values = (node.value or []) if node.expanding else [node.value]
    return all(isinstance(v, python_type) for v in values if v is not None)


def plain_column(expr: Any) -> bool:
    """A column of the relation read: not SQL text, a name written unquoted (it may
    be a keyword), or another relation's column."""
    return (
        isinstance(expr, ColumnClause)
        and not expr.is_literal
        and getattr(expr.name, "quote", None) is not False
        and expr.table is None
    )


def conjuncts(exprs: Iterable[Any], _seen: set[int] | None = None) -> Iterator[Any]:
    seen = _seen if _seen is not None else set()
    for expr in exprs:
        expr_id = id(expr)
        if expr_id in seen:
            continue
        seen.add(expr_id)
        if isinstance(expr, BooleanClauseList) and expr.operator is and_:
            yield from conjuncts(expr.clauses, seen)
        else:
            yield expr
