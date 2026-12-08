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
        if node.callable or named or not _fits_type(node):
            return None
        # another type or a dialect variant may convert the value (e.g. an int as
        # Float), and SQLite reads bytes written into the SQL as text
        if (
            type(node.type) not in _EXACT_TYPES
            or node.type._variant_mapping
            or (node.type.python_type is bytes and node.literal_execute)
        ):
            return None
        return node.value
    if isinstance(node, (True_, False_)):
        return isinstance(node, True_)
    return None


def _fits_type(node: BindParameter) -> bool:
    """Whether the bind's value is of its declared type, which SQL converts it to."""
    try:
        python_type = node.type.python_type
    except NotImplementedError:  # an untyped bind takes the value as it is
        return True
    values = (node.value or []) if node.expanding else [node.value]
    return all(isinstance(v, python_type) for v in values if v is not None)


def conjuncts(exprs: Iterable[Any]) -> Iterator[Any]:
    for expr in exprs:
        if isinstance(expr, BooleanClauseList) and expr.operator is and_:
            yield from conjuncts(expr.clauses)
        else:
            yield expr
