"""Operation-specific schema planners (`group_by`, `merge`, `diff`)."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import sqlalchemy as sa
from sqlalchemy import func as sa_func

from datachain.func.base import Function
from datachain.func.func import Func
from datachain.lib.convert.sql_to_python import sql_to_python
from datachain.lib.data_model import as_optional, unwrap_optional, widen_nullable
from datachain.lib.utils import DataChainColumnError
from datachain.query.schema import Column, ColumnExpr

from .expr import bind_expr
from .graph import (
    ArmGuard,
    SchemaNode,
    ascii_lower,
    merge_root_mapping,
    tag_col,
    validate_signal_names,
)
from .resolver import pair_subtrees, resolve_node

if TYPE_CHECKING:
    from datachain.lib.signal_schema import SignalSchema


def _next_group_label(
    label: str | None,
    used_ci: set[str],
    seen_expr_labels: set[str],
    counter: list[int],
) -> str:
    if not label:
        while (cand := f"gr_{counter[0]}") in used_ci:
            counter[0] += 1
        label = cand
        counter[0] += 1
    if label in seen_expr_labels:
        raise DataChainColumnError(
            label, f"duplicate partition_by column name '{label}'"
        )
    seen_expr_labels.add(label)
    used_ci.add(ascii_lower(label))
    return label


def plan_group_by(
    schema: "SignalSchema",
    partition_by: Sequence[str | Func | ColumnExpr],
    aggs: Mapping[str, Func],
) -> tuple["SignalSchema", list[Column], list[Column]]:
    """Plan ``group_by()``, returning ``(schema, select_cols, group_by_cols)``."""
    graph = schema.graph
    partition_cols: list[Column] = []
    seen_partition: set[str] = set()
    signal_cols: list[Column] = []
    schema_partition_by: list[str] = []

    def _add_partition(column: Column) -> None:
        if column.name not in seen_partition:
            seen_partition.add(column.name)
            partition_cols.append(column)

    used_ci: set[str] = {
        ascii_lower(name)
        for name in (
            *schema.values,
            *(n.db_name for n in graph.all_leaves),
            *aggs,
            *(
                col.col_label
                for col in partition_by
                if isinstance(col, Function) and col.col_label
            ),
        )
    }
    partition_counter = [0]
    seen_expr_labels: set[str] = set()

    for col in partition_by:
        if isinstance(col, (str, Column)):
            node = resolve_node(graph, col)
            node = graph.multiarm_root_for(node) or node
            for leaf in node.iter_leaves():
                _add_partition(leaf.column())
            schema_partition_by.append(node.dotted)
        elif isinstance(col, Function):
            label = _next_group_label(
                col.col_label, used_ci, seen_expr_labels, partition_counter
            )
            column = col.get_column(schema, label=label)
            _add_partition(column)
            signal_cols.append(column)
        elif isinstance(col, ColumnExpr):
            col_label = _next_group_label(
                None, used_ci, seen_expr_labels, partition_counter
            )
            enriched = bind_expr(col, graph).sa_expr
            labeled = cast("Column", enriched.label(col_label))
            _add_partition(labeled)
            signal_cols.append(labeled)
        else:
            raise DataChainColumnError(
                col,
                (
                    f"partition_by column {col} has type {type(col)}"
                    " but expected str, Function, or ColumnExpr"
                ),
            )

    if not aggs:
        raise ValueError("At least one column should be provided for group_by")

    partial = schema.to_partial(*schema_partition_by)
    if dup := seen_expr_labels & set(partial.values):
        name = next(iter(dup))
        raise DataChainColumnError(name, f"duplicate partition_by column name '{name}'")
    if overlap := (seen_expr_labels | set(partial.values)) & set(aggs):
        name = next(iter(overlap))
        raise DataChainColumnError(
            name,
            f"partition_by name '{name}' conflicts with aggregation column name",
        )

    for col_name, fn in aggs.items():
        if not isinstance(fn, Func):
            raise DataChainColumnError(
                col_name,
                f"Column {col_name} has type {type(fn)} but expected Func object",
            )
        signal_cols.append(fn.get_column(schema, label=col_name))

    validate_signal_names([c.name for c in signal_cols], allow_sys=False)
    vals = {
        c.name: as_optional(sql_to_python(c), getattr(c.type, "dc_nullable", False))
        for c in signal_cols
    }
    result = type(schema)(partial.values | vals)
    result.graph.validate_collisions(with_sys=True)

    # Carry outer Optional[Model] tags not in GROUP BY via MAX(...) so partial
    # parent models remain readable and savable without splitting NULL groups.
    signal_cols.extend(
        cast("Column", sa_func.max(n.column()).label(n.db_name))
        for n in result.graph.all_leaves
        if n.is_type_tag and n.db_name not in seen_partition
    )
    return result, signal_cols, partition_cols


def plan_merge(
    left: "SignalSchema",
    right: "SignalSchema",
    rname: str,
    left_nullable: bool = False,
    right_nullable: bool = False,
) -> tuple[
    "SignalSchema",
    dict[str, str],
    tuple[tuple[str, str], ...],
    tuple[tuple[str, str], ...],
]:
    """Return ``(merged, right_renames, left_tags, right_tags)`` for ``merge``."""
    left_entries = left.graph.promoted_model_tags() if left_nullable else []
    right_entries = right.graph.promoted_model_tags() if right_nullable else []
    left_tags = tuple((tc, sel) for _, tc, sel in left_entries)
    right_tags = tuple((tc, sel) for _, tc, sel in right_entries)

    left_ci = {
        ascii_lower(col)
        for col in (
            *(n.db_name for n in left.graph.all_leaves),
            *(tc for _, tc, _ in left_entries),
        )
    }
    right_tails: dict[str, list[str]] = {}
    for node in right.graph.all_leaves:
        right_tails.setdefault(node.path[0], []).append(
            node.db_name.removeprefix(node.path[0])
        )
    for root, _, _ in right_entries:
        right_tails.setdefault(root, []).append(tag_col(""))
    roots = merge_root_mapping(
        (k.partition(".")[0] for k in left.values),
        (k.partition(".")[0] for k in right.values),
        rname,
        left_cols_ci=left_ci,
        right_tails=right_tails,
    )
    validate_signal_names(roots.values(), allow_sys=False)

    def merged_name(name: str) -> str:
        root, sep, tail = name.partition(".")
        return roots[root] + sep + tail

    merged = {
        k: (widen_nullable(t) if left_nullable else t) for k, t in left.values.items()
    }
    merged.update(
        (merged_name(k), widen_nullable(t) if right_nullable else t)
        for k, t in right.values.items()
    )

    renames = {
        node.db_name: f"{roots[node.path[0]]}{node.db_name.removeprefix(node.path[0])}"
        for node in right.graph.all_leaves
    }
    for root, tc, _ in right_entries:
        renames[tc] = tag_col(roots[root])
    result = type(left)(merged)
    result.graph.validate_collisions(with_sys=True)
    return result, renames, left_tags, right_tags


@dataclass(frozen=True)
class DiffKeyPlan:
    """Paired diff key DB columns and paired leaf/tag nodes for deleted-row overlay."""

    left_cols: list[str]
    right_cols: list[str]
    leaf_map: dict[SchemaNode, SchemaNode]
    tag_map: dict[SchemaNode, SchemaNode]


def plan_diff_keys(
    left: "SignalSchema",
    right: "SignalSchema",
    on: Sequence[str],
    right_on: Sequence[str] | None,
) -> DiffKeyPlan:
    """Pair ``diff()`` key subtrees across ``left`` and ``right``."""
    from datachain.lib.dc.merge import DatasetMergeError

    pairs: dict[tuple[str, str], None] = {}
    leaf_map: dict[SchemaNode, SchemaNode] = {}
    tag_map: dict[SchemaNode, SchemaNode] = {}
    for l_name, r_name in zip(on, right_on or on, strict=True):
        ln, rn = resolve_node(left.graph, l_name), resolve_node(right.graph, r_name)
        paired = pair_subtrees(ln, rn, exact_shape=True) or pair_subtrees(
            ln, rn, exact_shape=False
        )
        if paired is None:
            l_leaves = list(ln.iter_leaves(include_sentinels=False))
            r_leaves = list(rn.iter_leaves(include_sentinels=False))
            if not l_leaves and not r_leaves:
                l_leaves = list(ln.iter_leaves())
                r_leaves = list(rn.iter_leaves())
            if len(l_leaves) != len(r_leaves):
                raise DatasetMergeError(
                    on, right_on, "'on' and 'right_on' must have the same length"
                )
            if ln.kind == "optional_model" and rn.kind == "optional_model":
                tag_map[ln] = rn
            for l_leaf, r_leaf in zip(l_leaves, r_leaves, strict=True):
                pairs[(l_leaf.db_name, r_leaf.db_name)] = None
                if not l_leaf.is_type_tag:
                    leaf_map[l_leaf] = r_leaf
            continue
        tag_map.update(
            (lm, rm) for lm, rm in paired.models if lm.kind == "optional_model"
        )
        for l_leaf, r_leaf in paired.leaves:
            pairs[(l_leaf.db_name, r_leaf.db_name)] = None
            if not l_leaf.is_type_tag:
                leaf_map[l_leaf] = r_leaf
    return DiffKeyPlan(
        [lc for lc, _ in pairs], [rc for _, rc in pairs], leaf_map, tag_map
    )


def _required_right_leaves(
    node: SchemaNode, leaf_map: Mapping[SchemaNode, SchemaNode]
) -> list[SchemaNode] | None:
    """Mapped right leaves for ``node``'s required fields, or None if incomplete."""
    out: list[SchemaNode] = []
    for c in node.data_children:
        if c.kind == "optional_model":
            continue
        if c.kind == "model":
            if (sub := _required_right_leaves(c, leaf_map)) is None:
                return None
            out.extend(sub)
        elif not unwrap_optional(c.typ)[1]:
            if not c.is_leaf or (r := leaf_map.get(c)) is None:
                return None
            out.append(r)
    return out


def _nodes_pred(
    nodes: Sequence[SchemaNode],
    op: Callable[..., Any],
    not_null: Callable[[SchemaNode], bool],
    right_column: Callable[[str], Column],
) -> tuple[sa.ColumnElement[bool] | None, ArmGuard | None, frozenset[str]]:
    if op is sa.or_:
        guard_set = {r.innermost_guard for r in nodes if r.innermost_guard}
        guards = list(
            dict.fromkeys(
                r.innermost_guard
                for r in nodes
                if r.innermost_guard is not None
                and not any(anc in guard_set for anc in r.guards[:-1])
            )
        )
    else:
        ancestors = {anc for r in nodes for anc in r.guards[:-1]}
        guards = list(
            dict.fromkeys(
                r.innermost_guard
                for r in nodes
                if r.innermost_guard is not None and r.innermost_guard not in ancestors
            )
        )
    cols = list(dict.fromkeys(r.db_name for r in nodes if not_null(r)))
    atoms = [
        *(g.predicate(right_column) for g in guards),
        *(right_column(c).is_not(None) for c in cols),
    ]
    pred = None if not atoms else (atoms[0] if len(atoms) == 1 else op(*atoms))
    single_guard = guards[0] if len(guards) == 1 and not cols else None
    or_cols = frozenset(cols) if op is sa.or_ and not guards and cols else frozenset()
    return pred, single_guard, or_cols


def _local_restore_pred(
    node: SchemaNode,
    req_r: Sequence[SchemaNode],
    leaf_map: Mapping[SchemaNode, SchemaNode],
    tag_map: Mapping[SchemaNode, SchemaNode],
    right_column: Callable[[str], Column],
) -> tuple[
    sa.ColumnElement[bool] | None,
    ArmGuard | None,
    frozenset[ArmGuard],
    frozenset[str],
]:
    if req_r:
        pred, single, _ = _nodes_pred(
            req_r, sa.and_, lambda r: unwrap_optional(r.typ)[1], right_column
        )
        return (
            pred,
            single,
            frozenset(g for r in req_r for g in r.guards),
            frozenset(),
        )
    if (r_owner := tag_map.get(node)) is not None:
        g = r_owner.innermost_guard
        return (
            None if g is None else g.predicate(right_column),
            g,
            frozenset(r_owner.guards),
            frozenset(),
        )
    under = [
        leaf_map[n] for n in node.iter_leaves(include_sentinels=False) if n in leaf_map
    ]
    if any(r.innermost_guard is None and not unwrap_optional(r.typ)[1] for r in under):
        return None, None, frozenset(), frozenset()
    pred, single, or_cols = _nodes_pred(
        under, sa.or_, lambda r: r.innermost_guard is None, right_column
    )
    implied = (
        frozenset.intersection(*(frozenset(r.guards) for r in under))
        if under
        else frozenset()
    )
    return pred, single, implied, or_cols


def deleted_key_projection(
    left: "SignalSchema",
    key_plan: DiffKeyPlan,
    is_deleted: sa.ColumnElement[bool],
    left_column: Callable[[str], Column],
    right_column: Callable[[str], Column],
) -> list[dict[str, sa.ColumnElement]]:
    """Overlay ``right`` key values onto ``left`` for deleted rows with valid tags.

    Only introduces a new projection stage when a parent's restoration predicate
    is compound and not implied by its child, avoiding both repeated compound
    predicates and redundant intermediate subqueries on simple nesting chains.
    """
    stages: list[dict[str, sa.ColumnElement]] = [
        {
            lc: sa.type_coerce(
                sa.case((is_deleted, right_column(rc)), else_=left_column(lc)),
                left.graph.by_db[lc].sql_type(),
            ).label(lc)
            for lc, rc in zip(key_plan.left_cols, key_plan.right_cols, strict=False)
            if not left.graph.by_db[lc].is_type_tag
        }
    ]
    leaf_map, tag_map = key_plan.leaf_map, key_plan.tag_map
    if not leaf_map and not tag_map:
        return stages

    touched = {
        anc
        for n in (*leaf_map, *tag_map)
        for i in range(1, len(n.path) + 1)
        if (anc := left.graph.by_dotted.get(".".join(n.path[:i]))) is not None
    }

    def _visit(
        node: SchemaNode,
        stage_idx: int,
        parent_opt: SchemaNode | None,
        parent_req: ArmGuard | frozenset[str] | bool | None,
    ) -> None:
        if node not in touched or node.is_leaf or node.is_multiarm_union:
            return
        next_stage, next_parent, next_req = stage_idx, parent_opt, parent_req
        if node.kind == "optional_model":
            if (req_r := _required_right_leaves(node, leaf_map)) is None:
                return
            local_p, local_guard, implied, or_cols = _local_restore_pred(
                node, req_r, leaf_map, tag_map, right_column
            )
            local_req: ArmGuard | frozenset[str] | bool = local_guard or or_cols or True
            if parent_req is None:
                pred, cur_stage = local_p, stage_idx
                cur_req: ArmGuard | frozenset[str] | bool | None = (
                    None if local_p is None else local_req
                )
            elif (isinstance(parent_req, ArmGuard) and parent_req in implied) or (
                isinstance(parent_req, frozenset) and or_cols and or_cols <= parent_req
            ):
                pred, cur_stage, cur_req = local_p, stage_idx, local_req
            elif isinstance(parent_req, ArmGuard) and local_p is None:
                pred = parent_req.predicate(right_column)
                cur_stage, cur_req = stage_idx, parent_req
            else:
                assert parent_opt is not None and parent_opt.tag_node is not None
                # Prior stage emits only arm_tag or NULL on deleted rows, so a single
                # IS NOT NULL avoids duplicating stacked subqueries on flattening.
                parent_p = parent_opt.tag_node.column().is_not(None)
                pred = sa.and_(parent_p, local_p) if local_p is not None else parent_p
                cur_stage, cur_req = stage_idx + 1, True
            tag_name, restored = node.optional_tag_expr(pred)
            tag_node = node.tag_node
            assert tag_node is not None
            while len(stages) <= cur_stage:
                stages.append({})
            stages[cur_stage][tag_name] = sa.type_coerce(
                sa.case((is_deleted, restored), else_=tag_node.column()),
                tag_node.sql_type(),
            ).label(tag_name)
            next_stage, next_parent, next_req = cur_stage, node, cur_req
        for child in node.data_children:
            _visit(child, next_stage, next_parent, next_req)

    for root in left.graph.roots.values():
        if root in touched:
            _visit(root, 0, None, None)
    return stages
