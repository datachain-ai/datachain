from collections.abc import Callable, Iterable, Iterator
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
        return cls(ColumnMeta.to_db_name(name))

    @staticmethod
    def is_nested(name: str) -> bool:
        return DEFAULT_DELIMITER in name


class Column(sa.ColumnClause, metaclass=ColumnMeta):
    inherit_cache: bool | None = True

    def __init__(self, text, type_=None, is_literal=False, _selectable=None):
        """Dataset column."""
        self.signal_name = text
        self.name = ColumnMeta.to_db_name(text)
        super().__init__(
            self.name, type_=type_, is_literal=is_literal, _selectable=_selectable
        )

    def _clone(self, detect_subquery_cols=False, **kw):
        c = super()._clone(detect_subquery_cols=detect_subquery_cols, **kw)
        if hasattr(self, "signal_name"):
            c.signal_name = self.signal_name
        return c

    def __getattr__(self, name: str):
        if name == "negation_clause":
            raise AttributeError(name)
        return Column(f"{self.signal_name}.{name}")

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


def merge_root_mapping(
    used_roots: set[str],
    right_roots: Iterable[str],
    rname: str,
    should_rename: Callable[[str], bool] | None = None,
    conflict: Callable[[str, str], bool] | None = None,
) -> dict[str, str]:
    """Compute collision-free target names for right-side signal or column roots."""
    right_root_set = set(right_roots)
    mapping: dict[str, str] = {}
    for root in right_roots:
        target = root
        if root in used_roots or (should_rename is not None and should_rename(root)):
            base = rname if root in rname else rname + root
            target = base
            suffix = 0
            while (
                target in used_roots
                or target in right_root_set
                or (conflict is not None and conflict(root, target))
            ):
                suffix += 1
                target = f"{base}_{suffix}"
        mapping[root] = target
        used_roots.add(target)
    return mapping


def remap_right_column_names(
    left_names: Iterable[str], right_names: Iterable[str], rname: str
) -> dict[str, str]:
    """Fallback right->renamed column mapping when no SignalSchema plan exists."""
    paths = [name.partition(DEFAULT_DELIMITER) for name in right_names]
    used = {name.partition(DEFAULT_DELIMITER)[0] for name in left_names}
    roots = list(dict.fromkeys(root for root, _, _ in paths))
    root_map = merge_root_mapping(used, roots, rname)
    return {root + sep + tail: root_map[root] + sep + tail for root, sep, tail in paths}


def iter_expr_nodes(expr: Any) -> Iterator[Any]:
    """Yield each distinct node in an expression DAG once in pre-order."""
    if expr is None:
        return
    seen: set[int] = set()
    stack = [expr]
    while stack:
        node = stack.pop()
        node_id = id(node)
        if node_id in seen:
            continue
        seen.add(node_id)
        yield node
        get_children = getattr(node, "get_children", None)
        if get_children is not None:
            stack.extend(reversed(tuple(get_children())))
