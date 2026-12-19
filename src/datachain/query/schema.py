from collections.abc import Callable, Iterator
from typing import Any, TypeAlias

import sqlalchemy as sa
from sqlalchemy import Float, Integer, cast
from sqlalchemy.sql import func as sa_func

DEFAULT_DELIMITER = "__"


class ColumnMeta(type):
    @staticmethod
    def to_db_name(name: str) -> str:
        return name.replace(".", DEFAULT_DELIMITER)

    def __getattr__(cls, name: str):
        return cls(name)

    @staticmethod
    def is_nested(name: str) -> bool:
        return DEFAULT_DELIMITER in name


class Column(sa.ColumnClause, metaclass=ColumnMeta):
    inherit_cache: bool | None = True

    def __init__(self, text, type_=None, is_literal=False, _selectable=None):
        """Dataset column."""
        self.__dict__["_signal_name"] = text
        self.name = ColumnMeta.to_db_name(text)
        super().__init__(
            self.name, type_=type_, is_literal=is_literal, _selectable=_selectable
        )

    def __getattr__(self, name: str):
        if name == "negation_clause" or (name.startswith("__") and name.endswith("__")):
            raise AttributeError(name)
        sig = self.__dict__.get("_signal_name") or self.__dict__.get("name")
        if sig is None:
            raise AttributeError(name)
        return Column(f"{sig}.{name}")

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        if "_signal_name" not in self.__dict__ and "name" in self.__dict__:
            self.__dict__["_signal_name"] = self.__dict__["name"]

    def __truediv__(self, other):
        return sa_func.divide(self, other, type_=Float)

    def __rtruediv__(self, other):
        return sa_func.divide(other, self, type_=Float)

    def __floordiv__(self, other):
        return cast(sa_func.divide(self, other), Integer)

    def __rfloordiv__(self, other):
        return cast(sa_func.divide(other, self), Integer)

    def glob(self, glob_str):
        """Search for matches using glob pattern matching."""
        return self.op("GLOB", is_comparison=True)(glob_str)

    def regexp(self, regexp_str):
        """Search for matches using regexp pattern matching."""
        return self.op("REGEXP", is_comparison=True)(regexp_str)


C = Column

ColumnExpr: TypeAlias = sa.ColumnElement


def bind_column(
    db_name: str,
    type_: Any = None,
    table: Any = None,
    *,
    signal_name: str | None = None,
) -> Column:
    """Create a pre-resolved physical DB column reference."""
    col = Column.__new__(Column)
    col.__dict__["_signal_name"] = db_name if signal_name is None else signal_name
    col.__dict__["_bound"] = True
    col.name = db_name
    sa.ColumnClause.__init__(col, db_name, type_=type_)
    col.table = table
    return col


def column_with_table(col: Column, table: Any) -> Column:
    """Return ``col`` bound to ``table`` (reusing ``col`` when unchanged)."""
    if col.table is table:
        return col
    return bind_column(
        col.name, col.type, table=table, signal_name=col.__dict__.get("_signal_name")
    )


def _expr_children(node: Any, *, follow_func: bool) -> Any:
    if follow_func:
        if isinstance(node, sa.sql.elements.BindParameter):
            items = (
                node.value if isinstance(node.value, (list, tuple)) else (node.value,)
            )
            return [
                x
                for x in items
                if isinstance(x, sa.sql.ClauseElement) or hasattr(x, "get_column")
            ]
        if not isinstance(node, sa.sql.ClauseElement):
            if hasattr(node, "get_column"):
                return (
                    *getattr(node, "cols", ()),
                    *getattr(node, "args", ()),
                    *getattr(node, "kwargs", {}).values(),
                )
            if isinstance(node, (tuple, list)):
                return node
            if isinstance(node, dict):
                return tuple(node.values())
    get_children = getattr(node, "get_children", None)
    return () if get_children is None else tuple(get_children())


def iter_expr_nodes(
    expr: Any,
    *,
    stop_at: Callable[[Any], bool] | None = None,
    follow_func: bool = False,
) -> Iterator[Any]:
    """Yield each distinct node in an expression DAG once in pre-order.

    When ``follow_func=True``, also descends into DataChain ``Function``/``Func``
    operands, ``BindParameter.value`` carrying expressions/functions, and
    ``tuple``/``list``/``dict`` containers. ``stop_at(node)`` skips ``node`` and
    its descendants.
    """
    if expr is None:
        return
    seen: set[int] = set()
    stack = [expr]
    while stack:
        node = stack.pop()
        if (stop_at is not None and stop_at(node)) or (nid := id(node)) in seen:
            continue
        seen.add(nid)
        yield node
        stack.extend(reversed(_expr_children(node, follow_func=follow_func)))
