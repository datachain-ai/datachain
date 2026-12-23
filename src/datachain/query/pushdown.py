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
    from datachain.query.dataset import (
        DatasetQuery,
        SQLJoin,
        SQLMutate,
        SQLUnion,
        Step,
    )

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


def _apply_mutate_needed(
    step: "SQLMutate",
    needed: set[str],
    *,
    stable_row_ids: bool,
) -> set[str] | None:
    import datachain.query.dataset as ds

    # SQLMutate drops overwritten base columns and emits every expression in step.args,
    # so retain dependencies for all emitted expressions while dropping pure overwrites.
    overwritten_lower = {lbl.name.lower() for lbl in step.args}
    expr_cols = ds._expr_columns(tuple(lbl.element for lbl in step.args))
    if expr_cols is None or (
        not stable_row_ids and any(c.lower() == "sys__rand" for c in expr_cols)
    ):
        return None
    return {c for c in needed if c.lower() not in overwritten_lower} | expr_cols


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
    prefix: list[tuple[Step, set[str] | None]] = []
    bounded = False
    after_bound = (ds.SQLFilter, ds.SQLOrderBy, ds.SQLDistinct)
    for step, cols in zip(steps, step_cols, strict=True):
        if not bounded and isinstance(step, ds.UDFStep) and not step.bounds_columns:
            return None
        if bounded and not isinstance(step, after_bound):
            break  # later steps sit behind a subquery boundary
        if not isinstance(step, ds.SQLMutate) and (
            cols is None
            or (not stable_row_ids and any(c.lower() == "sys__rand" for c in cols))
        ):
            return None
        prefix.append((step, cols))
        if step.bounds_columns and not isinstance(step, ds.SQLSelect):
            break  # later steps see this step's rows, not the read's columns
        bounded = bounded or step.bounds_columns

    needed: set[str] = set()
    for step, cols in reversed(prefix):
        if isinstance(step, ds.SQLMutate):
            updated = _apply_mutate_needed(step, needed, stable_row_ids=stable_row_ids)
            if updated is None:
                return None
            needed = updated
        else:
            assert cols is not None
            needed |= cols
    return needed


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


def _downstream_used_columns(later_steps: Sequence["Step"]) -> set[str] | None:
    step_cols = [s.used_columns() for s in later_steps]
    return _used_columns(later_steps, step_cols, stable_row_ids=True)


def _has_narrowable_source(dq: "DatasetQuery") -> bool:
    import datachain.query.dataset as ds

    return any(
        isinstance(s, (ds.RowGenerator, ds.SQLUnion, ds.SQLJoin)) for s in dq.steps
    )


def _project_child_query(
    dq: "DatasetQuery", needed: Collection[str], *, require_source: bool = True
) -> "DatasetQuery":
    import datachain.query.dataset as ds

    if not needed or (require_source and not _has_narrowable_source(dq)):
        return dq
    child = dq.clone(new_table=False)
    child.steps.append(
        ds.SQLSelect(tuple(sorted(needed)), implicit_sys=True)  # type: ignore[arg-type]
    )
    return child


def _narrow_union(step: "SQLUnion", later_steps: Sequence["Step"]) -> "SQLUnion":
    if not (_has_narrowable_source(step.query1) or _has_narrowable_source(step.query2)):
        return step
    used = _downstream_used_columns(later_steps)
    if used is None:
        return step
    needed = {c for c in used if not c.lower().startswith("sys__")}
    if not needed:
        return step
    # Project both arms identically so mixed-source unions keep matching schemas.
    q1 = _project_child_query(step.query1, needed, require_source=False)
    q2 = _project_child_query(step.query2, needed, require_source=False)
    return attrs.evolve(step, query1=q1, query2=q2)


def _join_predicate_columns(
    predicates: Sequence[Any], left_table: str, right_table: str
) -> tuple[set[str], set[str]] | None:
    left_cols: set[str] = set()
    right_cols: set[str] = set()
    for pred in predicates:
        if isinstance(pred, str):
            left_cols.add(pred)
            right_cols.add(pred)
        elif isinstance(pred, sa_el.ColumnClause):
            left_cols.add(pred.name)
            right_cols.add(pred.name)
        elif isinstance(pred, sa_el.ColumnElement):
            for node in iterate(pred):
                if not isinstance(node, sa_el.ColumnClause):
                    continue
                t = node.table
                if t is None:
                    left_cols.add(node.name)
                    right_cols.add(node.name)
                elif isinstance(t, TableClause) and t.name == left_table:
                    left_cols.add(node.name)
                elif isinstance(t, TableClause) and t.name == right_table:
                    right_cols.add(node.name)
                else:
                    return None
        else:
            return None
    return left_cols, right_cols


def _narrow_join(step: "SQLJoin", later_steps: Sequence["Step"]) -> "SQLJoin":
    import datachain.query.dataset as ds

    if step.right_renames is None or step.reads_sub_query_sys:
        return step
    used = _downstream_used_columns(later_steps)
    if used is None:
        return step
    predicates = (
        ds.ensure_sequence(step.predicates) if step.predicates is not None else []
    )
    pred_cols = _join_predicate_columns(
        predicates, step.query1.table.name, step.query2.table.name
    )
    if pred_cols is None:
        return step
    left_needed, right_needed = pred_cols

    right_by_output = {renamed: orig for orig, renamed in step.right_renames}
    tag_names = {c for c, _ in step.left_tags} | {c for c, _ in step.right_tags}
    for col in used:
        if col.lower().startswith("sys__") or col in tag_names:
            continue
        if col in right_by_output:
            right_needed.add(right_by_output[col])
        else:
            left_needed.add(col)

    left_needed = {c for c in left_needed if not c.lower().startswith("sys__")}
    right_needed = {c for c in right_needed if not c.lower().startswith("sys__")}
    q1 = _project_child_query(step.query1, left_needed)
    q2 = _project_child_query(step.query2, right_needed)
    if q1 is step.query1 and q2 is step.query2:
        return step
    return attrs.evolve(step, query1=q1, query2=q2)


def narrow_step(
    step: "Step",
    later_steps: Sequence["Step"],
    *,
    table: TableClause | None = None,
) -> "Step":
    import datachain.query.dataset as ds
    from datachain.lib.udf import UDFBase

    if isinstance(step, ds.SQLUnion):
        return _narrow_union(step, later_steps)
    if isinstance(step, ds.SQLJoin):
        return _narrow_join(step, later_steps)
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
    udf = attrs.evolve(
        step.udf, inner=res.source, output=res.source.output.to_udf_spec()
    )
    return attrs.evolve(step, udf=udf)
