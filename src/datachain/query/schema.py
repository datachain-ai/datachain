from typing import Any, TypeAlias

import sqlalchemy as sa
from sqlalchemy import Float, cast
from sqlalchemy.sql import func as sa_func
from sqlalchemy.sql.elements import ClauseElement, ColumnClause, Label
from sqlalchemy.sql.selectable import Exists, SelectBase
from sqlalchemy.sql.visitors import replacement_traverse

import datachain.sql  # noqa: F401
from datachain.lib.data_model import DEFAULT_DELIMITER
from datachain.sql.types import Int64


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


def referenced_columns(
    expr: Any,
    *,
    exclude_table: Any = None,
    unbound_only: bool = False,
) -> list[str]:
    """Return deduplicated non-literal column names in ``expr`` outside subqueries."""
    names: list[str] = []
    seen_names: set[str] = set()
    seen_ids: set[int] = set()
    stack: list[Any] = [expr]
    while stack:
        el = stack.pop()
        eid = id(el)
        if eid in seen_ids or isinstance(el, (SelectBase, Exists)):
            continue
        seen_ids.add(eid)
        if (
            isinstance(el, ColumnClause)
            and not el.is_literal
            and el.name
            and (not unbound_only or el.table is None)
            and (exclude_table is None or el.table is not exclude_table)
            and el.name not in seen_names
        ):
            seen_names.add(el.name)
            names.append(el.name)
        elif hasattr(el, "get_children"):
            stack.extend(reversed(tuple(el.get_children())))
    return names


def bind_to_subquery(
    expr: Any,
    subquery: sa.Subquery,
    *,
    unbound_only: bool = True,
    preserve_type: bool = False,
) -> Any:
    """Bind non-literal ``ColumnClause`` references in ``expr`` to ``subquery.c``."""

    def bind(element: Any, **_kwargs: Any) -> Any:
        if isinstance(element, (SelectBase, Exists)):
            return element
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

    return replacement_traverse(expr, {}, bind)
