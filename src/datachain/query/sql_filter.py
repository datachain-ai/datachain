import operator
from collections.abc import Iterable, Iterator
from operator import and_
from typing import Any

from sqlalchemy.sql.elements import (
    BindParameter,
    BooleanClauseList,
    False_,
    True_,
    _anonymous_label,
)

COMPARISONS = (
    operator.eq,
    operator.ne,
    operator.lt,
    operator.le,
    operator.gt,
    operator.ge,
)


def literal(node: Any) -> Any:
    """The value of a static literal, else None."""
    if isinstance(node, BindParameter):
        # a callable's or a named parameter's value is known only at execution
        named = not isinstance(node.key, _anonymous_label)
        if node.callable or named or not _fits_type(node):
            return None
        # SQLite reads bytes written into the SQL as text
        if node.literal_execute and isinstance(node.value, bytes):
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
