from collections.abc import Iterable
from typing import Any

from sqlalchemy.sql.elements import ClauseElement, Label, Over
from sqlalchemy.sql.functions import FunctionElement


class SelectScope:
    """Tracks what a SELECT reads and computes, to tell whether a ``mutate()`` can
    add its columns to it or needs a new SELECT."""

    def __init__(self, columns: Iterable[str] | None = None) -> None:
        self.closed = columns is None
        self.passthrough = set(columns or ())
        self.reads: set[str] = set()
        self.computed = False

    def accepts(self, args: tuple[Label, ...], reads: set[str] | None) -> bool:
        return (
            not self.closed
            and reads is not None
            and reads <= self.passthrough
            and self.reads.isdisjoint(arg.name for arg in args)
            and all(map(_is_shareable, args))
        )

    def add_reads(self, names: set[str] | None) -> None:
        if names is None:
            self.closed = True
        else:
            self.reads |= names

    def add_columns(
        self, args: tuple[Label, ...], reads: set[str] | None, output: Iterable[Any]
    ) -> None:
        self.add_reads(reads)
        self.closed |= not all(map(_is_shareable, args))
        self.computed = True
        self.passthrough &= set(output)
        self.passthrough -= {arg.name for arg in args}


def _is_shareable(expr: ClauseElement, windowed: bool = False) -> bool:
    """False for aggregates, rand() and unknown functions: their result can depend
    on what else is in the SELECT."""
    if isinstance(expr, FunctionElement) and not windowed:
        package, _, module = type(expr).__module__.rpartition(".")
        if expr.name not in ("coalesce", "divide") and (
            package != "datachain.sql.functions" or module in ("aggregate", "random")
        ):
            return False
    return all(
        _is_shareable(child, isinstance(expr, Over) and child is expr.element)
        for child in expr.get_children()
    )
