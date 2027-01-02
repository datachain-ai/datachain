"""The conditions of a chain's filters that a listing checks as it lists."""

import functools
import operator
import os
import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from sqlalchemy.sql import operators as sa_op
from sqlalchemy.sql.elements import (
    BinaryExpression,
    BooleanClauseList,
    Case,
    ClauseList,
    ColumnClause,
    ColumnElement,
    False_,
    Grouping,
    Label,
    True_,
)

from datachain.client import Client
from datachain.lib.file import FileRow
from datachain.lib.listing import (
    ListingWrite,
    _glob_regex,
    _PatternMatch,
    resolve_listings,
)
from datachain.query import pushdown
from datachain.query.sql_filter import COMPARISONS, literal
from datachain.sql.functions import path as pathfunc
from datachain.utils import parent_path

if TYPE_CHECKING:
    from datachain.query.dataset import DatasetQuery, Step

_TYPES: dict[str, Any] = {
    "file__path": str,
    "file__size": int,
    "file__etag": str,
    "file__last_modified": datetime,
    "file__is_latest": bool,
}
FILTER_COLUMNS = frozenset(_TYPES)
_UNSAFE = frozenset("\0'\\")  # backends disagree on a pattern with one of these
_LIKE_GLOB = {"%": "*", "_": "?", "*": "[*]", "?": "[?]", "[": "[[]"}
_TIME_SLACK = {"lt": 1, "le": 1, "gt": -1, "ge": -1}  # seconds
_OPS = {"eq": "=", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}
_MAX_DESCRIPTION = 400  # Studio stores Dataset.description in varchar(400).
_LISTING_LEAVES = (Label, Case, ClauseList, pathfunc.parent, _PatternMatch)


@dataclass(frozen=True)
class RowFilter:
    """Picklable ``(field, op, value)`` conditions that a ``FileRow`` passes all
    of, or for ``any`` one of its value's: a superset of the SQL filter's rows."""

    conditions: tuple[tuple[str, str, Any], ...]

    def matcher(self) -> Callable[[tuple], bool]:
        return _matcher(self.conditions)

    def path_conditions(self) -> list[tuple[str, str]]:
        """The ``(op, value)`` conditions that narrow a ``ListScope``."""
        ops = ("eq", "parent", "glob")
        return [(op, v) for f, op, v in self.conditions if f == "path" and op in ops]

    def describe(self) -> str:
        text = _format_conditions(c for c in self.conditions if c[0] != "is_latest")
        if len(text) > _MAX_DESCRIPTION:
            return text[: _MAX_DESCRIPTION - 1] + "…"
        return text


def _format_value(value: Any) -> str:
    if isinstance(value, str):
        s = value.replace("\0", "\\0").replace("'", "''")
        return f"'{s.encode('utf-8', 'backslashreplace').decode()}'"
    if isinstance(value, datetime):
        return f"'{value.isoformat()}'"
    return str(value)


def _format_condition(field: str, op: str, value: Any) -> str:
    if op == "any":
        return f"({' OR '.join(_format_conditions(c) for c in value)})"
    if op == "parent":
        return f"parent({field}) = {_format_value(value)}"
    return f"{field} {_OPS.get(op, op.upper())} {_format_value(value)}"


def _format_conditions(conditions: Iterable[tuple[str, str, Any]]) -> str:
    return " AND ".join(_format_condition(*c) for c in conditions)


@functools.lru_cache(maxsize=64)
def _matcher(conditions: tuple) -> Callable[[tuple], bool]:
    checks = [_check(*c) for c in conditions]
    return lambda row: all(check(row) for check in checks)


def _check(field: str, op: str, value: Any) -> Callable[[tuple], bool]:
    if op == "any":
        choices = [_matcher(conditions) for conditions in value]
        return lambda row: any(choice(row) for choice in choices)
    i = FileRow._fields.index(field)
    if op == "glob":
        # a backend that compiles GLOB to LIKE reads brackets as themselves
        readings = {value, value.replace("[", "[[]")}
        glob = re.compile("|".join(_glob_regex(p).pattern for p in readings), re.DOTALL)
        return lambda row: glob.fullmatch(row[i]) is not None
    if op == "parent":
        # a backend may end a folder at "\\" as well
        def in_folder(row: tuple) -> bool:
            path = row[i]
            end = max(path.rfind("/"), path.rfind("\\"), 0)
            return value in (parent_path(path), path[:end])

        return in_folder
    compare = getattr(operator, op)

    def check(row: tuple) -> bool:
        try:
            return compare(row[i], value)
        except TypeError:  # no order between them, such as a time with no zone
            return True

    return check


def _unlabeled(expr: Any) -> Any:
    while isinstance(expr, (Label, Grouping)):
        expr = expr.element
    return expr


def _conjuncts(exprs: Iterable[Any]) -> Iterator[Any]:
    for expr in exprs:
        expr = _unlabeled(expr)
        if isinstance(expr, BooleanClauseList) and expr.operator is operator.and_:
            yield from _conjuncts(expr.clauses)
        else:
            yield expr


def _disjuncts(expr: Any) -> Iterator[Any]:
    expr = _unlabeled(expr)
    if isinstance(expr, BooleanClauseList) and expr.operator is operator.or_:
        for clause in expr.clauses:
            yield from _disjuncts(clause)
    else:
        yield expr


def _any_of_clauses(clauses: Iterable[Any]) -> tuple[str, str, Any] | None:
    choices = {_conditions([clause]) for clause in clauses}
    on_path = all(
        c and all(f == "path" or op == "any" for f, op, _ in c) for c in choices
    )
    return (
        ("", "any", tuple(sorted(choices, key=repr))) if choices and on_path else None
    )


def _any_of(expr: Case | BooleanClauseList) -> tuple[str, str, Any] | None:
    """A CASE or OR that is true when one of its branches is: None unless each
    branch has conditions, all on the path."""
    if isinstance(expr, Case):
        if expr.value is not None or not isinstance(expr.else_, False_):
            return None
        if not all(isinstance(then, True_) for _, then in expr.whens):
            return None
        return _any_of_clauses(when for when, _ in expr.whens)
    if expr.operator is not operator.or_:
        return None
    return _any_of_clauses(_disjuncts(expr))


def _condition(expr: Any) -> tuple[str, str, Any] | None:
    if not isinstance(expr := _unlabeled(expr), BinaryExpression):
        return None
    left, op, value = _unlabeled(expr.left), expr.operator, literal(expr.right)
    if by_parent := isinstance(left, pathfunc.parent):
        args = left.clauses.clauses
        left = args[0] if len(args) == 1 else None
    if not isinstance(left, ColumnClause):
        return None
    kind = _TYPES.get(left.name)
    if kind is None or type(value) is not kind:
        return None
    field, name = left.name.removeprefix("file__"), None
    is_glob = getattr(op, "opstring", None) == "GLOB"
    if by_parent:
        name = "parent" if (field, op) == ("path", operator.eq) else None
    elif field == "path" and (is_glob or op is sa_op.like_op):
        unsafe = _UNSAFE | {"%"} if is_glob else _UNSAFE
        if not (unsafe & set(value) or expr.modifiers.get("escape")):
            # a LIKE is case-sensitive: the GLOB of the same paths
            like = "".join(_LIKE_GLOB.get(c, c) for c in value)
            name, value = "glob", value if is_glob else like
    elif op in COMPARISONS:
        name = op.__name__
    if name and kind is datetime:
        # a backend may store times to the second: a second around the bound passes
        if value.utcoffset() is None or name not in _TIME_SLACK:
            return None
        try:
            value = value.astimezone(UTC) + timedelta(seconds=_TIME_SLACK[name])
        except OverflowError:
            return None
    return (field, name, value) if name else None


def _prefix_condition(prefix: str) -> tuple[str, str, Any] | None:
    if not prefix:
        return None
    return (
        "",
        "any",
        (
            (("path", "eq", prefix),),
            (("path", "glob", f"{prefix.removesuffix('/')}/*"),),
        ),
    )


def row_filter(filters: Sequence[Any], prefix: str = "") -> RowFilter | None:
    """The conditions of the validated SQL ``filters``; None when they select by
    ``is_latest`` (and the listing's own ``prefix``) at most."""
    found = _conditions(filters)
    if (redundant := _prefix_condition(prefix)) is not None:
        found = tuple(c for c in found if c != redundant)
    if all(field == "is_latest" for field, _, _ in found):
        return None
    return RowFilter(found)


def _conditions(filters: Iterable[Any]) -> tuple[tuple[str, str, Any], ...]:
    found = {
        _any_of(expr)
        if isinstance(expr, (Case, BooleanClauseList))
        else _condition(expr)
        for expr in _conjuncts(filters)
    } - {None}
    # in one order: a filtered listing is named by its conditions
    return tuple(sorted(found, key=repr))  # type: ignore[arg-type]


def _is_listing_node(node: Any) -> bool:
    return isinstance(node, _LISTING_LEAVES) or (
        isinstance(node, BinaryExpression)
        and (
            node.operator is sa_op.like_op
            or getattr(node.operator, "opstring", None) == "GLOB"
        )
    )


def _listing_leaves(
    query: "DatasetQuery",
    narrow: bool,
    later: tuple[ColumnElement[Any], ...] = (),
) -> Iterator[tuple["DatasetQuery", RowFilter | None]]:
    """The queries that read a listing, each with the row filter of the
    filters that its rows pass: its own and, of a storage union's arm, the
    ``later`` ones that follow the union."""
    from datachain.query.dataset import SQLFilter, SQLUnion

    chunk = os.getenv("DATACHAIN_QUERY_CHUNK_INDEX", query._chunk_index)
    narrow = narrow and chunk is None
    tail = (SQLFilter(later),) if later else ()

    def terms(steps: Sequence["Step"]) -> tuple[ColumnElement[Any], ...]:
        req = pushdown.build_request(
            (*steps, *tail),
            FILTER_COLUMNS,
            table=query.table,
            extra_node=_is_listing_node,
        )
        return req.terms if req else ()

    if query.list_ds_name:
        prefix = ""
        if narrow and isinstance(query.listing_fn, ListingWrite):
            _, prefix = Client.parse_url(query.listing_fn.uri)
        yield query, row_filter(terms(query.steps), prefix=prefix) if narrow else None
    elif query.require_complete_listing and query.starting_step is not None:
        yield query, None
    for i, step in enumerate(query.steps):
        below = narrow and not step.reads_sub_query_sys
        storage = below and isinstance(step, SQLUnion) and step.from_storage
        handed = terms(query.steps[i + 1 :]) if storage else ()
        for sub_query in step.sub_queries:
            yield from _listing_leaves(sub_query, below, handed)


def resolve_query_listings(
    query: "DatasetQuery", *, narrow: bool = False, recursive: bool = True
) -> None:
    """Resolve query leaves once per snapshot before compiling their SQL.
    With ``narrow``, a listing to write is a filtered one, of the rows its
    reader's filters keep: not in a delta query or a chunk of a query, nor
    a listing that several queries read."""
    if not recursive:
        resolve_listings([(query, None)])
        return
    leaves = list(_listing_leaves(query, narrow and not query.delta_sources()))
    names = Counter(node.list_ds_name for node, _ in leaves if node.list_ds_name)
    resolve_listings(
        (
            node,
            keep if node.list_ds_name and names[node.list_ds_name] == 1 else None,
        )
        for node, keep in leaves
    )
