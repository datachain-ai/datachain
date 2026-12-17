from collections.abc import Iterable
from typing import Any

from sqlalchemy.sql import elements
from sqlalchemy.sql.visitors import iterate

from datachain.query.schema import C

# Expressions that give the same result next to any other columns. Functions and
# unary operators are not listed: count(), rand() and DISTINCT depend on the SELECT.
_ROW_BY_ROW = (
    elements.BindParameter,
    elements.Case,
    elements.Cast,
    elements.False_,
    elements.Grouping,
    elements.Label,
    elements.Null,
    elements.OperatorExpression,
    elements.True_,
    elements.TypeClause,
    elements.TypeCoerce,
)


class SelectScope:
    """Tells whether a ``mutate()`` can add its columns to the current SELECT or
    needs a new one."""

    def __init__(self, columns: Iterable[str] = (), closed: bool = False) -> None:
        self.columns = set(columns)
        self.closed = closed
        self.computed = False

    def _row_by_row(self, exprs: Iterable[Any]) -> bool:
        return all(
            isinstance(element, _ROW_BY_ROW)
            or (isinstance(element, C) and element.name in self.columns)
            for expr in exprs
            for element in iterate(expr)
        )

    def accepts(self, exprs: Iterable[Any]) -> bool:
        return not self.closed and (not self.computed or self._row_by_row(exprs))

    def close(self) -> None:
        self.closed = True

    def add_filter(self, exprs: Iterable[Any]) -> None:
        self.closed = self.closed or not self._row_by_row(exprs)

    def add_mutate(self, exprs: Iterable[Any], output: Iterable[Any]) -> None:
        self.closed = not self._row_by_row(exprs)
        self.columns = self.columns & set(output) - {expr.name for expr in exprs}
        self.computed = True
