from collections.abc import Callable, Sequence
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, Literal, get_args, get_origin

import sqlalchemy as sa

from datachain.error import DatasetMergeError
from datachain.lib.data_model import unwrap_optional
from datachain.lib.schema.graph import (
    ascii_lower,
    lookup_node,
    pair_subtrees,
    paths_overlap,
    reject_union_keys,
    resolve_node,
    validate_signal_names,
)
from datachain.lib.schema.transform import (
    KeyOverlayPlan,
    UnrestorableKeyError,
    plan_key_overlay,
    same_type,
    widen_leaf_paths,
)
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.utils import DataChainColumnError, type_to_str, unique_name
from datachain.query.schema import DEFAULT_DELIMITER, Column
from datachain.query.schema_sql import (
    make_model_optional,
    node_column,
    overlay_key_projection,
)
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


def _both_non_empty(left: Column, right: Column) -> sa.ColumnElement[bool]:
    return sa.func.coalesce(sa.and_(left != "", right != ""), sa.false())


def _differs(left: Column, right: Column) -> sa.ColumnElement[bool]:
    return sa.func.coalesce(left != right, left.is_(None) != right.is_(None))


def _md5_differs(left: Column, right: Column) -> sa.ColumnElement[bool]:
    return sa.and_(_both_non_empty(left, right), _differs(left, right))


def _check_status_col(name: str | None, schema: SignalSchema) -> None:
    if not name:
        return
    try:
        validate_signal_names((name,), allow_sys=False)
    except DataChainColumnError as exc:
        raise DataChainColumnError(
            name, "status_col must be a top-level str signal other than sys"
        ) from exc
    hit = schema.graph.by_db_lower.get(ascii_lower(name))
    if (
        DEFAULT_DELIMITER in name
        or schema.values.get(name, str) is not str
        or (hit is not None and hit.db_name != name)
    ):
        raise DataChainColumnError(
            name, "status_col must be a top-level str signal other than sys"
        )


def _normalize_leaf_type(typ: object) -> object:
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
    return same_type(_normalize_leaf_type(left), _normalize_leaf_type(right))


def _default_compare(
    left: SignalSchema, right: SignalSchema, on: list[str], right_on: list[str]
) -> list[str] | None:
    """Non-key columns to compare; None when the schemas differ, which makes
    every matched row modified."""

    def nodes(schema: SignalSchema, keys: list[str]) -> dict[str, tuple[bool, object]]:
        key_paths = [resolve_node(schema.graph, k).path for k in keys]
        # Skip keys with their fields and parent models (and their discriminators);
        # the parents' other fields stay.
        return {
            node.db_name: (not node.is_leaf, node.typ)
            for node in schema.graph.all_nodes
            if node.path[0] != "sys"
            and not any(paths_overlap(node.logical_path, kp) for kp in key_paths)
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


def _pair_leaves(
    left: SignalSchema,
    right: SignalSchema,
    names: list[str],
    right_names: list[str],
) -> tuple[list[str] | None, list[str] | None]:
    """DB columns of each compared pair, matched by logical path under it; None when
    the shapes or leaf types differ."""
    left_nodes = [resolve_node(left.graph, n) for n in names]
    right_nodes = [resolve_node(right.graph, n) for n in right_names]
    lcols: list[str] = []
    rcols: list[str] = []
    for ln, rn in zip(left_nodes, right_nodes, strict=True):
        paired = pair_subtrees(ln, rn, exact_shape=True)
        if paired is None:
            return None, None
        for l_leaf, r_leaf in paired.leaves:
            if not _same_leaf_type(l_leaf.typ, r_leaf.typ):
                return None, None
            lcols.append(l_leaf.db_name)
            rcols.append(r_leaf.db_name)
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


def _to_str_list(obj: str | Sequence[str] | None) -> list[str] | None:
    if obj is None:
        return None
    return [obj] if isinstance(obj, str) else list(obj)


def _plan_diff_keys(
    left: "DataChain",
    right: "DataChain",
    on_cols: list[str],
    right_on_cols: list[str] | None,
    *,
    deleted: bool,
):
    """Validate/promote key columns and build the diff key overlay plan."""
    schema = left.signals_schema.clone_without_sys_signals()
    right_schema = right.signals_schema.clone_without_sys_signals()
    eff_right_on = right_on_cols or on_cols
    for sch, paths in (
        (left.signals_schema, on_cols),
        (right.signals_schema, eff_right_on),
    ):
        reject_union_keys(sch.graph, paths, "diff()")

    if deleted:
        for name, right_name in zip(on_cols, eff_right_on, strict=True):
            left_key = schema.graph.roots.get(name)
            right_key = lookup_node(right_schema.graph, right_name)
            if (
                left_key is not None
                and left_key.kind == "model"
                and right_key is not None
                and right_key.kind == "optional_model"
            ):
                # The key of a deleted row can be None.
                schema, tag = make_model_optional(schema, name)
                left = left._evolve(
                    query=left._query.mutate(tag, new_schema=schema),
                    signal_schema=schema,
                )

    try:
        key_plan = plan_key_overlay(
            schema.graph,
            right_schema.graph,
            on_cols,
            right_on_cols,
            include_overlay=deleted,
        )
        for left_leaf, right_leaf in key_plan.leaf_map.items() if deleted else ():
            left_type = _normalize_leaf_type(left_leaf.typ)
            right_type = _normalize_leaf_type(right_leaf.typ)
            if (left_type, right_type) != (float, int) and not same_type(
                left_type, right_type
            ):
                raise ValueError(
                    "deleted rows need keys of the same type, got "
                    f"{left_leaf.dotted!r}: {type_to_str(left_leaf.typ)} and "
                    f"{right_leaf.dotted!r}: {type_to_str(right_leaf.typ)}"
                )
    except UnrestorableKeyError as err:
        raise DatasetMergeError(
            on_cols,
            right_on_cols,
            f"cannot include deleted rows when diffing on a subfield of "
            f"optional model {err.owner!r}; set deleted=False, or use "
            f"right.subtract(left, ...)",
        ) from err
    except ValueError as err:
        raise DatasetMergeError(on_cols, right_on_cols, str(err)) from err

    return left, schema, right_schema, key_plan


def _build_modified_cond(
    schema: SignalSchema,
    right_schema: SignalSchema,
    compare_cols: list[str] | None,
    right_compare_cols: list[str] | None,
    left_column: Callable[[str], Column],
    right_column: Callable[[str], Column],
    *,
    need_modified: bool,
    synthesized_md5: set[str],
    md5: tuple[str, str] | None,
) -> sa.ColumnElement:
    if not (need_modified and compare_cols):
        return sa.literal(need_modified and compare_cols is None)
    default_md5_cols = (
        {n.db_name for n in schema.graph.added_file_nodes if n.raw_name == "md5"}
        & {
            n.db_name
            for n in right_schema.graph.added_file_nodes
            if n.raw_name == "md5"
        }
        & synthesized_md5
        if synthesized_md5
        else set()
    )
    differs = [
        _md5_differs(left_column(lc), right_column(rc))
        if lc == rc and lc in default_md5_cols
        else _differs(left_column(lc), right_column(rc))
        for lc, rc in zip(compare_cols, right_compare_cols or (), strict=False)
    ]
    return sa.or_(*_by_md5(differs, schema, right_schema, right_column, md5))


def _project_diff(
    dc_diff: "DataChain",
    schema: SignalSchema,
    key_plan: KeyOverlayPlan,
    on_cols: list[str],
    branches: list,
    modified_cond: sa.ColumnElement,
    left_column: Callable[[str], Column],
    right_column: Callable[[str], Column],
    *,
    added: bool,
    deleted: bool,
    modified: bool,
    same: bool,
    status_col: str | None,
    left_presence: str | None,
    right_presence: str | None,
) -> "DataChain":
    query = dc_diff._query.select()
    missing = [condition for condition, _ in branches]
    if same != modified:
        keep_matched = modified_cond if modified else ~modified_cond
        query = query.filter(sa.or_(keep_matched, *missing))
    elif not same:
        query = query.filter(sa.or_(*missing))
    if deleted and not added and right_presence is not None:
        query = query.filter(C(right_presence).is_not(None))

    proj = (
        overlay_key_projection(
            key_plan, C(left_presence).is_(None), left_column, right_column
        )
        if deleted and left_presence is not None
        else {}
    )
    if deleted:
        # Only whole-signal keys change type; a nested key keeps its model class and
        # just its SQL column turns nullable.
        whole = [n for n in key_plan.widened_leaves if n.path[0] in on_cols]
        schema = SignalSchema(schema.values | widen_leaf_paths(schema.graph, whole))
    if status_col:
        status_expr = sa.type_coerce(
            _status(branches, modified_cond, same, modified), String()
        )
        schema = SignalSchema({status_col: str}) | schema

    output_cols = schema.db_signals()
    diff_graph = dc_diff.signals_schema.graph
    if status_col and ascii_lower(status_col) in diff_graph.by_db_lower:
        # Isolate status_col via a temp alias when it shadows an input column so
        # ClickHouse does not resolve the output alias inside sibling expressions.
        tmp_status = unique_name(
            f"__dc_status_{status_col}", set(diff_graph.by_db) | set(output_cols)
        )
        stage0_cols = [proj.get(c, c) for c in output_cols if c != status_col]
        stage0_cols.append(status_expr.label(tmp_status))
        query = query.select(*stage0_cols).select(
            *(
                sa.type_coerce(C(tmp_status), String()).label(status_col)
                if c == status_col
                else c
                for c in output_cols
            )
        )
    else:
        if status_col:
            proj[status_col] = status_expr.label(status_col)
        query = query.select(*(proj.get(c, c) for c in output_cols))
    if proj or status_col:
        query = query.select()
    return dc_diff._evolve(query=query, signal_schema=schema)


def _compare(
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
    if not any([added, deleted, modified, same]):
        raise ValueError(
            "At least one of added, deleted, modified, same flags must be set"
        )
    if not on:
        raise ValueError("'on' must be specified")
    on_cols = [on] if isinstance(on, str) else list(on)
    right_on_cols = _to_str_list(right_on)
    compare_cols = _to_str_list(compare)
    right_compare_cols = _to_str_list(right_compare)

    if right_on_cols and len(on_cols) != len(right_on_cols):
        raise ValueError("'on' and 'right_on' must be have the same length")
    if right_compare_cols and not compare_cols:
        raise ValueError("'compare' must be defined if 'right_compare' is defined")
    if (
        compare_cols
        and right_compare_cols
        and len(compare_cols) != len(right_compare_cols)
    ):
        raise ValueError("'compare' and 'right_compare' must have the same length")
    _check_status_col(status_col, left.signals_schema)

    left, schema, right_schema, key_plan = _plan_diff_keys(
        left, right, on_cols, right_on_cols, deleted=deleted
    )

    need_modified = (same != modified) or (bool(status_col) and same and modified)
    default_compare = not compare_cols
    if compare_cols:
        compare_cols, right_compare_cols = _pair_leaves(
            schema,
            right_schema,
            compare_cols,
            right_compare_cols or compare_cols,
        )
    elif need_modified:
        compare_cols = right_compare_cols = _default_compare(
            schema, right_schema, on_cols, right_on_cols or on_cols
        )
    else:
        compare_cols = right_compare_cols = []

    names = {name.partition(".")[0] for name in (*schema.values, *right_schema.values)}
    synthesized_md5 = (
        left._query._synthesized_added_file_columns()
        | right._query._synthesized_added_file_columns()
        if default_compare and need_modified and compare_cols
        else set()
    )
    needed_right_db = (
        set(key_plan.right_cols)
        | set(key_plan.right_overlay_cols)
        | {rp[0] for _, rp in key_plan.presence_pairs if rp is not None}
    )
    if need_modified:
        if right_compare_cols:
            needed_right_db.update(right_compare_cols)
        if md5 and (rn := lookup_node(right_schema.graph, md5[1])) is not None:
            needed_right_db.add(rn.db_name)
    if len(needed_right_db) < len(right_schema.graph.all_leaves):
        needed_paths = right_schema.graph.select_paths_for_db_cols(needed_right_db)
        if needed_paths and set(needed_paths) != right_schema.values.keys():
            right = right.select(*needed_paths)
            right_schema = right.signals_schema.clone_without_sys_signals()

    inner = not added and not deleted
    branches = []
    left_presence = right_presence = None
    # A merge can drop sys__id, and a present row can have all NULL keys.
    if deleted:
        left_presence = unique_name(LEFT_DIFF_COL_NAME, names)
        left = left.mutate(**{left_presence: 1})
        branches.append((C(left_presence).is_(None), CompareStatus.DELETED))
    if not inner:
        right_presence = unique_name(RIGHT_DIFF_COL_NAME, names)
        right = right.mutate(**{right_presence: 1})
        branches.append((C(right_presence).is_(None), CompareStatus.ADDED))
    dc_diff, renames = left._join_on_db_cols(
        right,
        key_plan.left_cols,
        key_plan.right_cols,
        inner,
        deleted,
        presence_pairs=key_plan.presence_pairs,
    )

    diff_graph = dc_diff.signals_schema.graph
    left_column = lambda name: node_column(diff_graph.by_db[name])  # noqa: E731
    right_column = lambda name: node_column(diff_graph.by_db[renames[name]])  # noqa: E731
    modified_cond = _build_modified_cond(
        schema,
        right_schema,
        compare_cols,
        right_compare_cols,
        left_column,
        right_column,
        need_modified=need_modified,
        synthesized_md5=synthesized_md5,
        md5=md5,
    )
    return _project_diff(
        dc_diff,
        schema,
        key_plan,
        on_cols,
        branches,
        modified_cond,
        left_column,
        right_column,
        added=added,
        deleted=deleted,
        modified=modified,
        same=same,
        status_col=status_col,
        left_presence=left_presence,
        right_presence=right_presence,
    )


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

    return {
        status.value: res.filter(C(status_col) == status).select_except(status_col)
        for enabled, status in (
            (added, CompareStatus.ADDED),
            (deleted, CompareStatus.DELETED),
            (modified, CompareStatus.MODIFIED),
            (same, CompareStatus.SAME),
        )
        if enabled
    }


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
    ln = lookup_node(left.graph, md5[0])
    rn = lookup_node(right.graph, md5[1])
    if (
        ln is None
        or rn is None
        or ln.added_file_owner is None
        or rn.added_file_owner is None
        or ln.raw_name != "md5"
        or rn.raw_name != "md5"
    ):
        return differs
    left_md5 = node_column(ln)
    right_md5 = right_column(rn.db_name)
    return [
        *differs[:-1],
        sa.case(
            (_both_non_empty(left_md5, right_md5), _differs(left_md5, right_md5)),
            else_=differs[-1],
        ),
    ]
