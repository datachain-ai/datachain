from collections.abc import Callable, Sequence
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, Literal, cast, get_args, get_origin

import sqlalchemy as sa

from datachain.func import ifelse
from datachain.lib.signal_schema import SignalResolvingError, SignalSchema
from datachain.lib.utils import DataChainColumnError, unique_name
from datachain.query.schema import DEFAULT_DELIMITER, Column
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
        or DEFAULT_DELIMITER in name
        or name == "sys"
        or schema.values.get(name, str) is not str
    ):
        raise DataChainColumnError(
            name, "status_col must be a top-level str signal other than sys"
        )


def _normalize_leaf_type(typ: object) -> object:
    from datachain.lib.data_model import unwrap_optional

    while get_origin(typ) is Annotated:
        typ = get_args(typ)[0]
    inner, _ = unwrap_optional(typ)
    while get_origin(inner) is Annotated:
        inner = get_args(inner)[0]
    if get_origin(inner) is Literal:
        arg_types = {type(v) for v in get_args(inner)}
        if len(arg_types) == 1:
            return next(iter(arg_types))
    return inner


def _same_leaf_type(left: object, right: object) -> bool:
    from datachain.lib.dc.schema_widening import _same_type

    return _same_type(_normalize_leaf_type(left), _normalize_leaf_type(right))


def _default_compare(
    left: SignalSchema, right: SignalSchema, on: list[str], right_on: list[str]
) -> list[str] | None:
    """Non-key columns to compare; None when the schemas differ, which makes
    every matched row modified."""

    def nodes(schema: SignalSchema, keys: list[str]) -> dict[str, tuple[bool, object]]:
        paths = [schema.to_db_col(k) for k in keys]
        tree = schema.get_flat_tree(include_sys=False)
        items = [(DEFAULT_DELIMITER.join(p), sub, typ) for p, typ, sub, _ in tree]
        # Skip keys with their fields and parent models; the parents' other
        # fields stay.
        return {
            n: (sub, typ)
            for n, sub, typ in items
            if not any(
                k == n
                or k.startswith(n + DEFAULT_DELIMITER)
                or n.startswith(k + DEFAULT_DELIMITER)
                for k in paths
            )
        }

    left_nodes = nodes(left, on)
    right_nodes = nodes(right, right_on)
    if left_nodes.keys() != right_nodes.keys():
        return None
    for n, (l_sub, l_typ) in left_nodes.items():
        r_sub, r_typ = right_nodes[n]
        if l_sub != r_sub or (not l_sub and not _same_leaf_type(l_typ, r_typ)):
            return None
    return [n for n, (sub, _) in left_nodes.items() if not sub]


def _paths(schema: SignalSchema, name: str) -> dict[str, tuple[str, bool, object]]:
    """Each node under ``name`` by its DB path relative to ``name``: its DB name,
    whether it is a model node, and its type."""
    prefix = schema.to_db_col(name)
    nodes = (
        (DEFAULT_DELIMITER.join(path), sub, typ)
        for path, typ, sub, _ in schema.resolve(name).get_flat_tree(include_sys=False)
    )
    return {db.removeprefix(prefix): (db, sub, typ) for db, sub, typ in nodes}


def _pair_leaves(
    left: SignalSchema,
    right: SignalSchema,
    names: list[str],
    right_names: list[str],
    *,
    check_types: bool = False,
) -> tuple[list[str] | None, list[str] | None]:
    """DB columns of each compared pair, matched by their path under it; None when
    the shapes (or leaf types, if ``check_types`` is set) differ."""
    lpaths = [_paths(left, name) for name in names]
    rpaths = [_paths(right, name) for name in right_names]
    lcols: list[str] = []
    rcols: list[str] = []
    for lp, rp in zip(lpaths, rpaths, strict=True):
        if lp.keys() != rp.keys():
            return None, None
        for path, (col, sub, l_typ) in lp.items():
            r_col, r_sub, r_typ = rp[path]
            if sub != r_sub:
                return None, None
            if not sub:
                if check_types and not _same_leaf_type(l_typ, r_typ):
                    return None, None
                lcols.append(col)
                rcols.append(r_col)
    return lcols, rcols


def _pair_keys(
    left: SignalSchema, right: SignalSchema, on: list[str], right_on: list[str] | None
) -> tuple[list[str], list[str]]:
    lcols, rcols = _pair_leaves(left, right, on, right_on or on)
    if lcols is None or rcols is None:  # differently shaped keys pair positionally
        lcols = cast("list[str]", left.resolve(*on).db_signals())
        rcols = cast("list[str]", right.resolve(*(right_on or on)).db_signals())
    return lcols, rcols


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
            schema, right_schema, compare, right_compare or compare, check_types=True
        )
    else:
        compare = right_compare = _default_compare(
            schema,
            right_schema,
            on,  # type: ignore[arg-type]
            right_on or on,  # type: ignore[arg-type]
        )

    on, right_on = _pair_keys(schema, right_schema, on, right_on)  # type: ignore[arg-type]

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
    dc_diff, renames = left._merge_with_renames(right, on, right_on, inner, deleted)

    def right_column(name: str) -> Column:
        return C(renames[name])

    synthesized_md5 = (
        left._query._synthesized_added_file_columns()
        | right._query._synthesized_added_file_columns()
        if default_compare
        else set()
    )
    default_md5_cols = (
        {
            DEFAULT_DELIMITER.join(info.path)
            for info in schema.added_file_columns()
            if info.field == "md5"
        }
        & {
            DEFAULT_DELIMITER.join(info.path)
            for info in right_schema.added_file_columns()
            if info.field == "md5"
        }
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

    projection: dict[str, sa.ColumnElement] = {}
    if deleted:
        # Restore deleted keys with their model field types.
        projection = {
            lc: ifelse(C(left_presence).is_(None), right_column(rc), C(lc))
            .get_column(dc_diff.signals_schema)
            .label(lc)
            for lc, rc in zip(on, right_on, strict=False)  # type: ignore[arg-type]
        }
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


def _is_file_md5_col(schema: SignalSchema, db_col: str) -> bool:
    return any(
        info.field == "md5" and DEFAULT_DELIMITER.join(info.path) == db_col
        for info in schema.added_file_columns()
    )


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
    if not (_is_file_md5_col(left, lm) and _is_file_md5_col(right, rm)):
        return differs
    left_md5, right_md5 = C(lm), right_column(rm)
    both = sa.func.coalesce(sa.and_(left_md5 != "", right_md5 != ""), sa.false())
    return [
        *differs[:-1],
        sa.case((both, _differs(left_md5, right_md5)), else_=differs[-1]),
    ]
