from collections.abc import Iterable
from typing import Any

from sqlalchemy.sql.functions import FunctionElement
from sqlalchemy.sql.visitors import iterate


class SelectScope:
    """Tells whether a ``mutate()`` can add its columns to the current SELECT or
    needs a new one."""

    def __init__(self, columns: Iterable[str] = (), closed: bool = False) -> None:
        self.passthrough = set(columns)
        self.closed = closed
        self.computed = False

    def accepts(self, reads: set[str] | None) -> bool:
        return not self.closed and reads is not None and reads <= self.passthrough

    def add_clause(self, exprs: Iterable[Any], reads: set[str] | None) -> None:
        # Aggregates, window functions and rand() can change their result when
        # columns are added next to them.
        self.closed |= reads is None or any(
            isinstance(element, FunctionElement)
            for expr in exprs
            if not isinstance(expr, str)
            for element in iterate(expr)
        )

    def add_columns(
        self, args: Iterable[Any], reads: set[str] | None, output: Iterable[Any]
    ) -> None:
        self.add_clause(args, reads)
        self.computed = True
        self.passthrough = self.passthrough & set(output) - {arg.name for arg in args}
