from collections.abc import Callable, Sequence
from enum import StrEnum
from typing import TYPE_CHECKING, cast

import sqlalchemy as sa

from datachain.func import ifelse
from datachain.lib.signal_schema import (
    KeyPresence,
    SignalResolvingError,
    SignalSchema,
)
from datachain.lib.utils import DataChainColumnError, unique_name
from datachain.query.schema import Column
from datachain.sql.types import String

if TYPE_CHECKING:
    from datachain.lib.dc import DataChain

C = Column


STATUS_COL_NAME = "diff_7aeed3aa17ba4d50b8d1c368c76e16a6"
LEFT_DIFF_COL_NAME = "diff_95f95344064a4b819c8625cd1a5cfc2b"
RIGHT_DIFF_COL_NAME = "diff_5808838a49b54849aa461d7387376d34"


class CompareStatus(StrEnum):
    ADDED = "A"
    DELETED = "D"
    MODIFIED = "M"
    SAME = "S"


def _differs(left: Column, right: Column) -> sa.ColumnElement[bool]:
    return sa.func.coalesce(left != right, left.is_(None) != right.is_(None))


def _md5_differs(left: Column, right: Column) -> sa.ColumnElement[bool]:
    both = sa.func.coalesce(sa.and_(left != "", right != ""), sa.false())
    return sa.and_(both, _differs(left, right))


def _check_status_col(name: str | None, schema: SignalSchema) -> None:
    if name and (
        "." in name
        or C.is_nested(name)
        or name == "sys"
        or schema.values.get(name, str) is not str
    ):
        raise DataChainColumnError(
            name, "status_col must be a top-level str signal other than sys"
        )


def _default_compare(
    left: SignalSchema, right: SignalSchema, on: list[str], right_on: list[str]
) -> list[str] | None:
    """Non-key columns to compare; None when the schemas differ, which makes
    every matched row modified."""

    def nodes(schema: SignalSchema, keys: list[str]) -> list[tuple[str, bool]]:
        key_paths = [
            entry.path
            if (entry := schema.resolve_node(k)) is not None
            else tuple(k.split("."))
            for k in keys
        ]
        # Skip keys with their fields and parent models; the parents' other
        # fields stay.
        return [
            (e.db_name, e.has_subtree)
            for e in schema.schema_entries(include_sys=False)
            if not any(
                e.path[: len(kp)] == kp or kp[: len(e.path)] == e.path
                for kp in key_paths
            )
        ]

    left_nodes = nodes(left, on)
    if set(left_nodes) != set(nodes(right, right_on)):
        return None
    return [n for n, sub in left_nodes if not sub]


def _pair_leaves(
    left: SignalSchema, right: SignalSchema, names: list[str], right_names: list[str]
) -> tuple[list[str] | None, list[str] | None]:
    """DB columns of each compared pair, matched by their path under it; None when
    the shapes differ."""
    return left.pair_compare_leaves(right, names, right_names)


def _pair_keys(
    left: SignalSchema, right: SignalSchema, on: list[str], right_on: list[str] | None
) -> tuple[list[str], list[str], list[tuple[KeyPresence, KeyPresence]]]:
    return left.pair_diff_keys(right, on, right_on or on)


def _presence_expr(ds: "DataChain", presence: KeyPresence) -> sa.ColumnElement:
    if presence is None:
        return sa.literal(1)
    tag, arm = presence
    col = Column(tag, ds.signals_schema.leaf_sql_type(C(tag)))
    col.table = ds._query.table
    cond = sa.and_(col.is_not(None), col != "")
    if arm is not None:
        cond = sa.and_(cond, col == arm)
    return sa.case((cond, 1), else_=0)


def _status(
    branches: list, modified_cond: sa.ColumnElement, same: bool, modified: bool
) -> sa.ColumnElement:
    # The diff filter leaves matched rows of one status unless both are kept.
    matched: sa.ColumnElement = sa.literal(
        CompareStatus.SAME if same else CompareStatus.MODIFIED
    )
    if same and modified:
        matched = sa.case((modified_cond, CompareStatus.MODIFIED), else_=matched)
    return sa.case(*branches, else_=matched) if branches else matched


def _deleted_key_projection(
    schema: SignalSchema,
    diff_schema: SignalSchema,
    left_presence: str,
    on: list[str],
    right_on: list[str],
    presence: list[tuple[KeyPresence, KeyPresence]],
    right_column: Callable[[str], Column],
) -> dict[str, sa.ColumnElement]:
    pairs: list[tuple[str, Column | str]] = [
        (lc, right_column(rc)) for lc, rc in zip(on, right_on, strict=False)
    ]
    for lp, rp in presence:
        if lp is not None:
            ltag, larm = lp
            pairs.append(
                (
                    ltag,
                    right_column(rp[0])
                    if rp is not None
                    else (larm or schema.default_tag_value(ltag)),
                )
            )
    return {
        lc: ifelse(C(left_presence).is_(None), rv, C(lc))
        .get_column(diff_schema)
        .label(lc)
        for lc, rv in pairs
    }


def _merge_for_diff(
    left: "DataChain",
    right: "DataChain",
    on: list[str],
    right_on: list[str],
    presence: list[tuple[KeyPresence, KeyPresence]],
    inner: bool,
    deleted: bool,
) -> tuple["DataChain", dict[str, str]]:
    left_on: list[str | sa.ColumnElement] = [C(c) for c in on]
    right_merge_on: list[str | sa.ColumnElement] = [C(c) for c in right_on]
    for lp, rp in presence:
        if lp != rp:
            left_on.append(_presence_expr(left, lp))
            right_merge_on.append(_presence_expr(right, rp))
    return left._merge_with_renames(right, left_on, right_merge_on, inner, deleted)


def _compare(  # noqa: C901
    left: "DataChain",
    right: "DataChain",
    on: str | Sequence[str],
    right_on: str | Sequence[str] | None = None,
    compare: str | Sequence[str] | None = None,
    right_compare: str | Sequence[str] | None = None,
    added: bool = True,
    deleted: bool = True,
    modified: bool = True,
    same: bool = True,
    status_col: str | None = None,
    md5: tuple[str, str] | None = None,
) -> "DataChain":
    """Comparing two chains by identifying rows that are added, deleted, modified
    or same. ``md5`` names a File's left and right MD5 signals: where both are
    set, they decide instead of the last ``compare`` pair (the etag)."""
    schema = left.signals_schema.clone_without_sys_signals()

    def _to_list(obj: str | Sequence[str] | None) -> list[str] | None:
        if obj is None:
            return None
        return [obj] if isinstance(obj, str) else list(obj)

    on = _to_list(on)  # type: ignore[assignment]
    right_on = _to_list(right_on)
    compare = _to_list(compare)
    right_compare = _to_list(right_compare)

    if not any([added, deleted, modified, same]):
        raise ValueError(
            "At least one of added, deleted, modified, same flags must be set"
        )
    if on is None:
        raise ValueError("'on' must be specified")
    if right_on and len(on) != len(right_on):
        raise ValueError("'on' and 'right_on' must be have the same length")
    if right_compare and not compare:
        raise ValueError("'compare' must be defined if 'right_compare' is defined")
    if compare and right_compare and len(compare) != len(right_compare):
        raise ValueError("'compare' and 'right_compare' must have the same length")
    _check_status_col(status_col, left.signals_schema)

    right_schema = right.signals_schema.clone_without_sys_signals()

    left.signals_schema.reject_union_keys("diff", *on)
    right.signals_schema.reject_union_keys("diff", *(right_on or on))

    default_compare = not compare
    if compare:
        compare, right_compare = _pair_leaves(
            schema, right_schema, compare, right_compare or compare
        )
    else:
        compare = right_compare = _default_compare(
            schema,
            right_schema,
            on,  # type: ignore[arg-type]
            right_on or on,  # type: ignore[arg-type]
        )

    on, right_on, presence = _pair_keys(schema, right_schema, on, right_on)  # type: ignore[arg-type]

    names = {name.partition(".")[0] for name in (*schema.values, *right_schema.values)}
    inner = not added and not deleted
    branches = []
    # A merge can drop sys__id, and a present row can have all NULL keys.
    if deleted:
        left_presence = unique_name(LEFT_DIFF_COL_NAME, names)
        left = left.mutate(**{left_presence: 1})
        branches.append((C(left_presence).is_(None), CompareStatus.DELETED))
    if not inner:
        right_presence = unique_name(RIGHT_DIFF_COL_NAME, names)
        right = right.mutate(**{right_presence: 1})
        branches.append((C(right_presence).is_(None), CompareStatus.ADDED))
    dc_diff, renames = _merge_for_diff(
        left, right, on, right_on, presence, inner, deleted
    )

    def right_column(name: str) -> Column:
        return C(renames[name])

    synthesized_md5 = (
        left._query._synthesized_added_file_columns()
        | right._query._synthesized_added_file_columns()
        if default_compare
        else set()
    )
    default_md5_cols = (
        schema.inherited_file_columns("md5")
        & right_schema.inherited_file_columns("md5")
        & synthesized_md5
        if default_compare
        else set()
    )

    modified_cond = (
        sa.or_(
            *_by_md5(
                [
                    _md5_differs(C(lc), right_column(rc))
                    if lc == rc and lc in default_md5_cols
                    else _differs(C(lc), right_column(rc))
                    for lc, rc in zip(compare, right_compare or (), strict=False)
                ],
                schema,
                right_schema,
                right_column,
                md5,
            )
        )
        if compare
        else sa.literal(compare is None)
    )

    query = dc_diff._query.select()
    missing = [condition for condition, _ in branches]
    if same != modified:
        keep_matched = modified_cond if modified else ~modified_cond
        query = query.filter(sa.or_(keep_matched, *missing))
    elif not same:
        query = query.filter(sa.or_(*missing))
    if deleted and not added:
        query = query.filter(C(right_presence).is_not(None))

    projection: dict[str, sa.ColumnElement] = (
        _deleted_key_projection(
            schema,
            dc_diff.signals_schema,
            left_presence,
            on,  # type: ignore[arg-type]
            right_on,  # type: ignore[arg-type]
            presence,
            right_column,
        )
        if deleted
        else {}
    )
    if status_col:
        status = _status(branches, modified_cond, same, modified)
        projection[status_col] = sa.type_coerce(status, String()).label(status_col)
        schema = SignalSchema({status_col: str}) | schema

    query = query.select(
        *(projection.get(c, c) for c in cast("list[str]", schema.db_signals()))
    )
    if projection:
        query = query.select()  # later clauses see the projection, not its sources
    return dc_diff._evolve(query=query, signal_schema=schema)


def compare_and_split(
    left: "DataChain",
    right: "DataChain",
    on: str | Sequence[str],
    right_on: str | Sequence[str] | None = None,
    compare: str | Sequence[str] | None = None,
    right_compare: str | Sequence[str] | None = None,
    added: bool = True,
    deleted: bool = True,
    modified: bool = True,
    same: bool = False,
) -> dict[str, "DataChain"]:
    """Comparing two chains and returning multiple chains, one for each of `added`,
    `deleted`, `modified` and `same` status. Result is returned in form of
    dictionary where each item represents one of the statuses and key values
    are `A`, `D`, `M`, `S` corresponding. Note that status column is not in the
    resulting chains.

    Parameters:
        left: Chain to calculate diff on.
        right: Chain to calculate diff from.
        on: Column or list of columns to match on. If both chains have the
            same columns then this column is enough for the match. Otherwise,
            `right_on` parameter has to specify the columns for the other chain.
            This value is used to find corresponding row in other dataset. If not
            found there, row is considered as added (or removed if vice versa), and
            if found then row can be either modified or same.
        right_on: Optional column or list of columns
            for the `other` to match.
        compare: Column or list of columns to compare on. If both chains have
            the same columns then this column is enough for the compare. Otherwise,
            `right_compare` parameter has to specify the columns for the other
            chain. This value is used to see if row is modified or same. If
            not set, all columns will be used for comparison
        right_compare: Optional column or list of columns
                for the `other` to compare to.
        added (bool): Whether to return chain containing only added rows.
        deleted (bool): Whether to return chain containing only deleted rows.
        modified (bool): Whether to return chain containing only modified rows.
        same (bool): Whether to return chain containing only same rows.

    Example:
        ```py
        chains = compare(
            persons,
            new_persons,
            on=["id"],
            right_on=["other_id"],
            compare=["name"],
            added=True,
            deleted=True,
            modified=True,
            same=True,
        )
        ```
    """
    status_col = unique_name(
        STATUS_COL_NAME,
        left.signals_schema.values.keys() | right.signals_schema.values.keys(),
    )
    res = left.diff(
        right,
        on,
        right_on=right_on,
        compare=compare,
        right_compare=right_compare,
        added=added,
        deleted=deleted,
        modified=modified,
        same=same,
        status_col=status_col,
    )

    chains = {}

    def filter_by_status(compare_status) -> "DataChain":
        return res.filter(C(status_col) == compare_status).select_except(status_col)

    if added:
        chains[CompareStatus.ADDED.value] = filter_by_status(CompareStatus.ADDED)
    if deleted:
        chains[CompareStatus.DELETED.value] = filter_by_status(CompareStatus.DELETED)
    if modified:
        chains[CompareStatus.MODIFIED.value] = filter_by_status(CompareStatus.MODIFIED)
    if same:
        chains[CompareStatus.SAME.value] = filter_by_status(CompareStatus.SAME)

    return chains


def _by_md5(
    differs: list[sa.ColumnElement[bool]],
    left: SignalSchema,
    right: SignalSchema,
    right_column: Callable[[str], Column],
    md5: tuple[str, str] | None,
) -> list[sa.ColumnElement[bool]]:
    """``differs`` with its last item, the etag, replaced by comparing the MD5
    signals ``md5`` where both rows have one."""
    if not md5:
        return differs
    try:
        lm = cast("list[str]", left.resolve(md5[0]).db_signals())[0]
        rm = cast("list[str]", right.resolve(md5[1]).db_signals())[0]
    except SignalResolvingError:
        return differs
    if not (
        left.has_inherited_file_field(lm, "md5")
        and right.has_inherited_file_field(rm, "md5")
    ):
        return differs
    left_md5, right_md5 = C(lm), right_column(rm)
    both = sa.func.coalesce(sa.and_(left_md5 != "", right_md5 != ""), sa.false())
    return [
        *differs[:-1],
        sa.case((both, _differs(left_md5, right_md5)), else_=differs[-1]),
    ]
