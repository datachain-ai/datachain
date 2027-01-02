from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any, TypeAlias, TypeVar

import sqlalchemy as sa
from sqlalchemy import Float, cast
from sqlalchemy.sql import func as sa_func
from sqlalchemy.sql import operators as sa_ops
from sqlalchemy.sql.elements import (
    ClauseElement,
    ColumnClause,
    Label,
    UnaryExpression,
)
from sqlalchemy.sql.selectable import Exists, SelectBase
from sqlalchemy.sql.visitors import replacement_traverse

import datachain.sql  # noqa: F401
from datachain.lib.data_model import DEFAULT_DELIMITER
from datachain.sql.types import Int64

_T = TypeVar("_T")


class ColumnMeta(type):
    @staticmethod
    def to_db_name(name: str) -> str:
        return name.replace(".", DEFAULT_DELIMITER)

    def __getattr__(cls, name: str):
        return cls(name)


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
        return cast(sa_func.divide(self, other), Int64)

    def __rfloordiv__(self, other):
        return cast(sa_func.divide(other, self), Int64)

    def glob(self, glob_str):
        """Search for matches using glob pattern matching."""
        return self.op("GLOB", is_comparison=True)(glob_str)

    def regexp(self, regexp_str):
        """Search for matches using regexp pattern matching."""
        return self.op("REGEXP", is_comparison=True)(regexp_str)


C = Column

ColumnExpr: TypeAlias = sa.ColumnElement


def expr_label(expr: Any) -> str | None:
    """Name given to a ``Func`` or SQLAlchemy expression with ``.label()``."""
    if isinstance(expr, ClauseElement):  # Column.col_label would be a nested path
        return expr.name if isinstance(expr, Label) else None
    return getattr(expr, "col_label", None)


def bind_column(
    db_name: str,
    type_: Any = None,
    table: Any = None,
    *,
    signal_name: str | None = None,
) -> Column:
    """Create a pre-resolved physical DB column reference."""
    col = Column(db_name, type_=type_)
    if signal_name is not None:
        col.__dict__["_signal_name"] = signal_name
    col.__dict__["_bound"] = True
    col.table = table
    return col


def column_with_table(col: Column, table: Any) -> Column:
    """Return ``col`` bound to ``table`` (reusing ``col`` when unchanged)."""
    if col.table is table:
        return col
    return bind_column(
        col.name, col.type, table=table, signal_name=col.__dict__.get("_signal_name")
    )


def iter_expr_nodes(
    expr: Any,
    *,
    stop_at: Callable[[Any], bool] | None = None,
    children: Callable[[Any], Iterable[Any]] | None = None,
) -> Iterator[Any]:
    """Yield each distinct node in an expression DAG once in pre-order.

    ``stop_at(node)`` skips ``node`` and its descendants. ``children(node)``
    overrides default ``ClauseElement.get_children()`` traversal when walking
    higher-level expression wrappers.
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
        if children is not None:
            kids = tuple(children(node))
        else:
            get_children = getattr(node, "get_children", None)
            kids = () if get_children is None else tuple(get_children())
        stack.extend(reversed(kids))


ORDER_MODIFIERS = (
    sa_ops.asc_op,
    sa_ops.desc_op,
    sa_ops.nulls_first_op,
    sa_ops.nulls_last_op,
)


def unwrap_order_modifiers(col: Any) -> tuple[Any, list[Any]]:
    modifiers: list[Any] = []
    node = col
    while isinstance(node, UnaryExpression) and node.modifier in ORDER_MODIFIERS:
        modifiers.append(node.modifier)
        node = node.element
    return node, modifiers


def extract_order_flags(modifiers: Sequence[Any]) -> tuple[Any | None, Any | None]:
    """Return ``(direction_op, nulls_op)`` extracted from order-modifier ops."""
    direction = next(
        (m for m in modifiers if m in (sa_ops.asc_op, sa_ops.desc_op)), None
    )
    nulls = next(
        (m for m in modifiers if m in (sa_ops.nulls_first_op, sa_ops.nulls_last_op)),
        None,
    )
    return direction, nulls


def rebuild_children(node: ClauseElement, replace_child: Callable[[Any], Any]) -> Any:
    def _replace(element: Any, **_: Any) -> Any:
        return None if element is node else replace_child(element)

    return replacement_traverse(node, {}, _replace)


def walk_sa_dag(
    root: Any,
    *,
    leaf: Callable[[Any], _T | None],
    combine: Callable[[Any, Callable[[Any], _T]], _T],
    cache: dict[int, _T] | None = None,
) -> _T:
    """Iterative post-order DAG walk over SQLAlchemy expressions with memoization."""
    memo: dict[int, _T] = {} if cache is None else cache

    def _run(start: Any) -> _T:
        stack: list[tuple[Any, bool]] = [(start, False)]
        while stack:
            node, expanded = stack.pop()
            nid = id(node)
            if nid in memo:
                continue
            if not expanded:
                if (res := leaf(node)) is not None:
                    memo[nid] = res
                else:
                    stack.append((node, True))
                    stack.extend((child, False) for child in node.get_children())
            else:
                memo[nid] = combine(
                    node,
                    lambda sub: memo[id(sub)] if id(sub) in memo else _run(sub),
                )
        return memo[id(start)]

    return _run(root)


def map_sa_expr(
    expr: Any,
    transform: Callable[[Any], Any | None],
) -> Any:
    """Clone ``expr`` iteratively with memoization, applying ``transform`` top-down."""
    return walk_sa_dag(
        expr,
        leaf=lambda node: (
            rep
            if (rep := transform(node)) is not None
            else (
                node
                if isinstance(node, (SelectBase, Exists))
                or not isinstance(node, ClauseElement)
                else None
            )
        ),
        combine=rebuild_children,
    )


def referenced_columns(
    expr: Any,
    *,
    exclude_table: Any = None,
    unbound_only: bool = False,
) -> list[str]:
    """Return deduplicated non-literal column names in ``expr`` outside subqueries."""
    return list(
        dict.fromkeys(
            el.name
            for el in iter_expr_nodes(
                expr, stop_at=lambda n: isinstance(n, (SelectBase, Exists))
            )
            if isinstance(el, ColumnClause)
            and not el.is_literal
            and el.name
            and (not unbound_only or el.table is None)
            and (exclude_table is None or el.table is not exclude_table)
        )
    )


def bind_to_subquery(
    expr: Any,
    subquery: sa.Subquery,
    *,
    unbound_only: bool = True,
    preserve_type: bool = False,
) -> Any:
    """Bind non-literal ``ColumnClause`` references in ``expr`` to ``subquery.c``."""

    def bind(element: Any) -> Any:
        if (
            isinstance(element, ColumnClause)
            and not element.is_literal
            and (
                element.table is None if unbound_only else element.table is not subquery
            )
            and getattr(element.name, "quote", None) is not False
            and (col := subquery.c.get(element.name)) is not None
        ):
            if (
                preserve_type
                and not isinstance(element.type, sa.types.NullType)
                and element.type is not col.type
            ):
                return sa.type_coerce(col, element.type)
            return col
        return None

    return map_sa_expr(expr, bind)
