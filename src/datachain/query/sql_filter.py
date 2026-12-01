import operator
from collections.abc import Iterable, Iterator
from operator import and_
from typing import Any

import sqlalchemy as sa
from sqlalchemy.sql.elements import (
    BindParameter,
    BooleanClauseList,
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
        ):
            return None
        values = node.value if isinstance(node.value, (list, tuple)) else [node.value]
        kind = node.type.python_type
        return node.value if all(type(v) is kind for v in values) else None
    if isinstance(node, (True_, False_)):
        return isinstance(node, True_)
    return None


def conjuncts(exprs: Iterable[Any]) -> Iterator[Any]:
    for expr in exprs:
        if isinstance(expr, BooleanClauseList) and expr.operator is and_:
            yield from conjuncts(expr.clauses)
        else:
            yield expr
