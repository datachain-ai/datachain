"""Operation-specific schema planners (`group_by`, `merge`)."""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, cast

from sqlalchemy import func as sa_func

from datachain.func.base import Function
from datachain.func.func import Func
from datachain.lib.convert.sql_to_python import sql_to_python
from datachain.lib.data_model import as_optional, widen_nullable
from datachain.lib.utils import DataChainColumnError
from datachain.query.schema import Column, ColumnExpr

from .expr import bind_expr
from .graph import (
    ascii_lower,
    merge_root_mapping,
    tag_col,
    validate_signal_names,
)
from .resolver import resolve_node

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
            node = resolve_node(graph, col, allow_type_tag=False)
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
