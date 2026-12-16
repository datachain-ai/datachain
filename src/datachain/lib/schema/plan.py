"""Operation-specific schema planners (`group_by`, `merge`, `diff`, `mutate`)."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import sqlalchemy as sa
from sqlalchemy import func as sa_func
from sqlalchemy.sql.sqltypes import NullType

from datachain.func import literal
from datachain.func.base import Function
from datachain.func.func import Func
from datachain.func.window import contains_unwindowed_aggregate
from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.data_model import as_optional, unwrap_optional, widen_nullable
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.schema import Column, ColumnExpr, ColumnMeta

from .errors import AmbiguousSignalError, SignalResolvingError
from .graph import (
    ArmGuard,
    SchemaGraph,
    SchemaNode,
    ascii_lower,
    merge_root_mapping,
    tag_col,
    validate_signal_names,
)
from .resolver import extract_col_ref, pair_subtrees, resolve_node

if TYPE_CHECKING:
    from datachain.lib.data_model import DataType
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
    col_types: dict[str, DataType] = {}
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
        elif isinstance(col, (Function, ColumnExpr)):
            label = _next_group_label(
                col.col_label if isinstance(col, Function) else None,
                used_ci,
                seen_expr_labels,
                partition_counter,
            )
            bound = schema.bind_expr(col, label=label)
            column = cast("Column", bound.sa_expr)
            _add_partition(column)
            signal_cols.append(column)
            col_types[column.name] = bound.py_type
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
        bound = schema.bind_expr(fn, label=col_name)
        signal_cols.append(cast("Column", bound.sa_expr))
        col_types[col_name] = bound.py_type

    validate_signal_names([c.name for c in signal_cols], allow_sys=False)
    result = type(schema)(partial.values | col_types)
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


_MUTATE_PRIMITIVES = (bool, str, int, float)


def _guard_write(node: SchemaNode, expr: Any) -> Any:
    """Guard a nested field write so inactive union/Optional rows stay default."""
    if not node.guards:
        return sa.type_coerce(expr, node.sql_type()) if node.is_nullable() else expr
    fallback = None if node.is_nullable() else node.column()
    guarded = sa.case((node.presence_expr(), expr), else_=fallback)
    return sa.type_coerce(guarded, node.sql_type()) if node.is_nullable() else guarded


def _plan_mutate_targets(
    graph: SchemaGraph, args_map: Mapping[str, Any]
) -> tuple[dict[str, SchemaNode], set[str], set[str]]:
    """Resolve nested/arm mutate targets and reject duplicates/renames/overlaps."""
    targets: dict[str, SchemaNode] = {}
    renamed: dict[str, str] = {}
    seen_leaves: dict[tuple[str, ...], str] = {}
    changed_roots: set[str] = set()
    for name, value in args_map.items():
        if name not in graph.roots and ColumnMeta.is_nested(name):
            try:
                node = resolve_node(
                    graph,
                    name,
                    allow_dunder=True,
                    allow_subtree=True,
                )
            except AmbiguousSignalError:
                raise
            except SignalResolvingError as err:
                raise ValueError(
                    f"Creating new nested columns directly is not allowed: {name}"
                ) from err
            if node.path[0] == "sys":
                raise DataChainColumnError(
                    name, "reserved 'sys' signal cannot be modified"
                )
            if not node.is_leaf:
                raise ValueError(
                    "Mutating nested model or union column directly is not allowed: "
                    f"{name}"
                )
            if (prev := seen_leaves.setdefault(node.path, name)) != name:
                msg = f"Duplicate mutate target '{node.dotted}' from '{prev}'/{name!r}"
                raise DataChainColumnError(name, msg)
            targets[name] = node
        else:
            changed_roots.add(name)
        if (
            isinstance(value, Column)
            and (src := extract_col_ref(value)[0]) in graph.roots
        ):
            if src == "sys":
                raise DataChainColumnError(
                    name, "reserved 'sys' signal cannot be renamed"
                )
            if (prev := renamed.setdefault(src, name)) != name:
                raise DataChainColumnError(
                    name, f"Cannot rename '{src}' twice (already renamed to '{prev}')"
                )
            changed_roots.add(src)
    for name, node in targets.items():
        if (root := node.path[0]) in changed_roots:
            raise DataChainColumnError(
                root, f"Cannot modify both '{root}' and '{name}' in mutate()"
            )
    return targets, {src for src in renamed if src not in args_map}, changed_roots


def _bind_mutate_column(
    schema: "SignalSchema",
    name: str,
    value: Column,
    t_node: SchemaNode | None,
    assumed: frozenset[ArmGuard],
) -> tuple["DataType", Any, bool]:
    src_node = resolve_node(schema.graph, value)
    has_unassumed = any(g not in assumed for g in src_node.enclosing_guards)
    if has_unassumed and not src_node.is_leaf:
        raw_name = extract_col_ref(value)[0]
        raise DataChainColumnError(
            raw_name,
            f"Cannot copy model or union '{raw_name}' out of "
            "an optional or union parent; copy its scalar fields instead",
        )
    new_type = as_optional(src_node.typ, has_unassumed)
    is_nullable = has_unassumed or unwrap_optional(src_node.typ)[1]
    if t_node is None:
        return (
            new_type,
            {
                name + leaf.db_name.removeprefix(src_node.db_name): leaf.column()
                for leaf in src_node.iter_leaves()
            },
            is_nullable,
        )
    return new_type, (src_node.column() if src_node.is_leaf else None), is_nullable


def _bind_mutate_entry(
    schema: "SignalSchema",
    name: str,
    value: Any,
    t_node: SchemaNode | None,
    *,
    method: str,
) -> tuple["DataType", Any, bool]:
    assumed: frozenset[ArmGuard] = (
        frozenset(t_node.guards) if t_node is not None else frozenset()
    )
    if isinstance(value, Column):
        return _bind_mutate_column(schema, name, value, t_node, assumed)
    if isinstance(value, _MUTATE_PRIMITIVES):
        lit = literal(value)
        lit.type = python_to_sql(type(value))()
        return type(value), lit, False
    if isinstance(value, (Func, ColumnExpr)):
        if t_node is not None and contains_unwindowed_aggregate(value):
            raise DataChainParamsError(
                f"{method} cannot write an unwindowed aggregate to nested column "
                f"{name!r}; use a window function (.over(...)) or group_by() instead"
            )
        bound = schema.bind_expr(
            value,
            assumed_present=assumed,
            coerce=not isinstance(value, Func),
        )
        if not isinstance(value, Func) and isinstance(bound.sa_expr.type, NullType):
            raise DataChainColumnError(
                name,
                f"{method} cannot infer type for expression {bound.sa_expr}",
            )
        return bound.py_type, bound.sa_expr, bound.nullable
    raise DataChainColumnError(
        name,
        f"{method} value has type {type(value)} but expected "
        "bool, str, int, float, Column, Func, or ColumnExpr",
    )


def plan_mutate(
    schema: "SignalSchema",
    args_map: Mapping[str, Any],
    *,
    method: str = "mutate()",
) -> tuple["SignalSchema", dict[str, Any], frozenset[str]]:
    """Plan ``mutate()``, returning ``(new_schema, mutated_cols, dropped_cols)``."""
    graph = schema.graph
    targets, dropped_roots, changed_roots = _plan_mutate_targets(graph, args_map)
    new_values = {k: v for k, v in schema.values.items() if k not in dropped_roots}
    mutated: dict[str, Any] = {}

    for name, value in args_map.items():
        t_node = targets.get(name)
        new_type, sql_val, is_nullable = _bind_mutate_entry(
            schema, name, value, t_node, method=method
        )
        if t_node is not None:
            cur_inner, cur_opt = unwrap_optional(t_node.typ)
            if (not cur_opt and is_nullable) or (
                t_node.typ != new_type and not (cur_opt and new_type == cur_inner)
            ):
                raise ValueError(
                    f"Altering nested column type is not allowed: {name}, "
                    f"current type: {t_node.typ}, "
                    f"new type: {as_optional(new_type, is_nullable)}"
                )
            mutated[t_node.db_name] = _guard_write(t_node, sql_val)
        else:
            new_values[name] = new_type
            if isinstance(sql_val, dict):
                mutated.update(sql_val)
            else:
                mutated[name] = sql_val

    dropped_cols = frozenset(
        leaf.db_name
        for root_name in dropped_roots | (changed_roots & graph.roots.keys())
        for leaf in graph.roots[root_name].iter_leaves()
        if leaf.db_name not in mutated
    )
    result = (
        schema
        if (
            not dropped_roots
            and not schema.setup_func
            and not schema.setup_values
            and not schema._read_guards
            and new_values == schema.values
        )
        else type(schema)(new_values)
    )
    result.graph.validate_collisions(with_sys=False)
    return result, mutated, dropped_cols
