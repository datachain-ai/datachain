from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from operator import and_, or_
from typing import TYPE_CHECKING, Any, Generic, TypeVar

import attrs
from sqlalchemy.sql import elements as sa_el
from sqlalchemy.sql.selectable import TableClause
from sqlalchemy.sql.visitors import iterate

from datachain.hash_utils import hash_column_elements
from datachain.query import sql_filter as sf

if TYPE_CHECKING:
    from datachain.query.dataset import Step

T = TypeVar("T")
_SYS = frozenset({"sys__id", "sys__rand"})
_SYS_NAMES = _SYS | {"rowid", "_rowid_", "oid"}  # SQLite's names of sys__id
_VALID_LEAVES = (sa_el.Grouping, sa_el.Null, sa_el.True_, sa_el.False_)


@dataclass(frozen=True)
class ReadRequest:
    columns: frozenset[str] | None = None
    terms: tuple[sa_el.ColumnElement[Any], ...] = ()
    limit: int | None = None
    table: TableClause | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class Narrowed(Generic[T]):
    """Narrowed source and pushed pre-filter terms; SQL always re-applies filters."""

    source: T
    pushed_terms: tuple[sa_el.ColumnElement[Any], ...] = ()


def kept_signals(
    output: dict[str, Any], columns: frozenset[str] | None
) -> dict[str, Any]:
    if columns is None:
        return dict(output)
    from datachain.lib.signal_schema import SignalSchema

    return {
        name: anno
        for name, anno in output.items()
        if not columns.isdisjoint(SignalSchema({name: anno}).db_signals())
    }


def _names_sys(cols: set[str] | None) -> bool:
    return cols is None or any(c.lower() in _SYS_NAMES for c in cols)


def _valid_term(
    term: Any,
    known: frozenset[str],
    table: TableClause | None,
    extra_node: Callable[[Any], bool] | None = None,
) -> bool:
    if not isinstance(term, sa_el.ColumnElement):
        return False
    has_col = False
    for n in iterate(term):
        if isinstance(n, sa_el.BindParameter):
            if not sf.is_static_bind(n):
                return False
        elif isinstance(n, sa_el.ColumnClause):
            if not sf.plain_column(n, table) or n.name not in known:
                return False
            has_col = True
        elif not (
            isinstance(n, _VALID_LEAVES)
            or (isinstance(n, sa_el.BooleanClauseList) and n.operator in (and_, or_))
            or (isinstance(n, sa_el.ExpressionClauseList) and n.operator is and_)
            or (isinstance(n, sa_el.UnaryExpression) and n.operator in sf.UNARY_OPS)
            or (
                isinstance(n, sa_el.BinaryExpression)
                and n.operator in sf.BINARY_OPS
                # e.g. between(..., symmetric=True); "_" keys are SQLAlchemy internals
                and not any(v for k, v in n.modifiers.items() if not k.startswith("_"))
            )
            or (extra_node is not None and extra_node(n))
        ):
            return False
    return has_col


def validate_terms(
    filters: Sequence[Any],
    known: Collection[str],
    *,
    table: TableClause | None = None,
    extra_node: Callable[[Any], bool] | None = None,
) -> tuple[sa_el.ColumnElement[Any], ...]:
    cols = frozenset(known)
    return tuple(
        t for t in sf.conjuncts(filters) if _valid_term(t, cols, table, extra_node)
    )


def _used_columns(
    steps: Sequence["Step"],
    step_cols: Sequence[set[str] | None],
    *,
    stable_row_ids: bool = False,
) -> set[str] | None:
    """Return the DB columns read up to the first bounding step, or None to keep all."""
    import datachain.query.dataset as ds

    if not any(s.bounds_columns for s in steps):
        return None
    used: set[str] = set()
    bounded = False
    after_bound = (ds.SQLFilter, ds.SQLOrderBy, ds.SQLDistinct)
    for step, cols in zip(steps, step_cols, strict=True):
        if not bounded and isinstance(step, ds.UDFStep) and not step.bounds_columns:
            return None
        if bounded and not isinstance(step, after_bound):
            break  # later steps sit behind a subquery boundary
        if cols is None or (
            not stable_row_ids and any(c.lower() == "sys__rand" for c in cols)
        ):
            return None
        used |= cols
        if step.bounds_columns and not isinstance(step, ds.SQLSelect):
            break  # later steps see this step's rows, not the read's columns
        bounded = bounded or step.bounds_columns
    return used


def _read_filters(
    steps: Sequence["Step"], *, table: TableClause | None = None
) -> list[Any]:
    """Return the filters that apply to a read's rows as it emits them."""
    import datachain.query.dataset as ds

    filters: list[Any] = []
    kept: set[str] | None = None  # the columns the selects so far keep
    for step in steps:
        if isinstance(step, ds.SQLFilter):
            used = step.used_columns()
            # SQLite reads a quoted name no select kept as a string
            if used is None or (kept is not None and not used <= kept):
                break
            filters.extend(step.parse_cols(step.expressions))
        elif isinstance(step, ds.SQLSelect):
            if not all(
                isinstance(a, str) or sf.plain_column(a, table) for a in step.args
            ):
                break
            if (names := step.used_columns()) is not None:
                kept = names if kept is None else kept & names
        elif not isinstance(step, ds.SQLOrderBy):
            break
    return filters


def _read_limit(
    steps: Sequence["Step"], *, table: TableClause | None = None
) -> int | None:
    """Return a safe global row limit for an external scan, or None."""
    import datachain.query.dataset as ds

    limit: int | None = None
    for step in steps:
        if isinstance(step, ds.SQLLimit):
            if step.n < 0:
                return None
            limit = step.n if limit is None else min(limit, step.n)
        elif isinstance(step, ds.SQLSelectExcept):
            continue
        elif isinstance(step, ds.SQLSelect):
            if not all(
                isinstance(a, str) or sf.plain_column(a, table) for a in step.args
            ):
                break
        elif isinstance(step, ds.SQLOffset):
            # OFFSET after LIMIT combines into LIMIT N OFFSET M in SQL.
            return None
        else:
            break
    return limit


def build_request(
    steps: Sequence["Step"],
    known: Collection[str],
    *,
    table: TableClause | None = None,
    uses_sys: bool = False,
    stable_row_ids: bool = False,
    allow_limit: bool = False,
    extra_node: Callable[[Any], bool] | None = None,
) -> ReadRequest | None:
    step_cols = [s.used_columns() for s in steps]
    columns: frozenset[str] | None = None
    if (used := _used_columns(steps, step_cols, stable_row_ids=stable_row_ids)) is not (
        None
    ):
        lower = {u.lower() for u in used}
        res = frozenset(c for c in known if c.lower() in lower)
        columns = None if len(res) == len(known) else res

    raw = (
        _read_filters(steps, table=table)
        if stable_row_ids or not (uses_sys or any(_names_sys(c) for c in step_cols))
        else []
    )
    terms = (
        validate_terms(raw, known, table=table, extra_node=extra_node) if raw else ()
    )
    limit = _read_limit(steps, table=table) if allow_limit else None
    if columns is None and not terms and limit is None:
        return None
    return ReadRequest(columns, terms, limit, table)


def narrow_step(
    step: "Step",
    later_steps: Sequence["Step"],
    *,
    table: TableClause | None = None,
) -> "Step":
    import datachain.query.dataset as ds
    from datachain.lib.udf import UDFBase

    if (
        not isinstance(step, ds.RowGenerator)
        or not step.bounds_columns
        or (src := step.udf.inner).output is None
        or getattr(src, "delta_key", None)
        or type(src).narrow is UDFBase.narrow
    ):
        return step
    req = build_request(
        later_steps,
        src.output.db_signals(),
        table=table,
        stable_row_ids=True,
        allow_limit=src.supports_limit_pushdown,
    )
    if req is None or (res := src.narrow(req)) is None:
        return step
    assert res.source.output is not None
    fh = hash_column_elements(res.pushed_terms) if res.pushed_terms else ""
    res.source._set_read_identity(fh)
    from datachain.query.schema_sql import schema_udf_spec

    udf = attrs.evolve(
        step.udf, inner=res.source, output=schema_udf_spec(res.source.output)
    )
    return attrs.evolve(step, udf=udf)
