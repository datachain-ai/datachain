from collections.abc import Iterable, Sequence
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
    elements.TypeCoerce,
)


class SelectScope:
    """Tells whether a ``mutate()`` can add its columns to the current SELECT or
    needs a new one."""

    def __init__(self, columns: Iterable[str] | None = None) -> None:
        self.columns = set(columns or ())
        self.closed = columns is None
        self.computed = False

    def _reads_only(self, exprs: Iterable[Any], kinds: Any) -> bool:
        return all(
            element.name in self.columns
            if isinstance(element, C)
            else isinstance(element, kinds)
            for expr in exprs
            for element in iterate(expr)
        )

    def accepts(self, exprs: Iterable[Any]) -> bool:
        # A table can have columns outside the dataset, such as SQLite's oid.
        kinds = _ROW_BY_ROW if self.computed else elements.ClauseElement
        return not self.closed and self._reads_only(exprs, kinds)

    def close(self) -> None:
        self.closed = True

    def add_mutate(self, exprs: Sequence[Any], output: Iterable[Any]) -> None:
        self.closed = not self._reads_only(exprs, _ROW_BY_ROW)
        self.columns = self.columns & set(output) - {expr.name for expr in exprs}
        self.computed = True
