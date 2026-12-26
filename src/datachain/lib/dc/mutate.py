"""Guarded nested/union ``mutate()`` planner."""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import sqlalchemy as sa
from sqlalchemy.sql.sqltypes import NullType

from datachain.func.binder import bind_expr
from datachain.func.func import Func
from datachain.func.window import contains_unwindowed_aggregate
from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.data_model import DEFAULT_DELIMITER, as_optional, unwrap_optional
from datachain.lib.schema.graph import (
    AmbiguousSignalError,
    SchemaGraph,
    SchemaNode,
    SignalResolvingError,
    extract_col_ref,
    resolve_node,
)
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.schema import Column, ColumnExpr
from datachain.query.schema_sql import (
    copy_node_columns,
    guarded_write_expr,
    node_column,
)

if TYPE_CHECKING:
    from datachain.lib.data_model import DataType
    from datachain.lib.signal_schema import SignalSchema

_MUTATE_PRIMITIVES = (bool, str, int, float)


def _plan_mutate_targets(
    graph: SchemaGraph, args_map: Mapping[str, Any]
) -> tuple[dict[str, SchemaNode], set[str], set[str]]:
    """Resolve nested/arm mutate targets and reject duplicates/renames/overlaps."""
    targets: dict[str, SchemaNode] = {}
    renamed: dict[str, str] = {}
    seen_leaves: dict[SchemaNode, str] = {}
    changed_roots: set[str] = set()
    for name, value in args_map.items():
        if name not in graph.roots and DEFAULT_DELIMITER in name:
            try:
                node = resolve_node(graph, name, allow_dunder=True, allow_subtree=True)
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
            if (prev := seen_leaves.setdefault(node, name)) != name:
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
                        name,
                        f"Cannot rename '{src}' twice (already renamed to '{prev}')",
                    )
                changed_roots.add(src)
    for name, node in targets.items():
        if (root := node.path[0]) in changed_roots:
            raise DataChainColumnError(
                root, f"Cannot modify both '{root}' and '{name}' in mutate()"
            )
    return targets, {src for src in renamed if src not in args_map}, changed_roots


def _bind_mutate_value(
    schema: "SignalSchema",
    name: str,
    value: Any,
    t_node: SchemaNode | None,
    *,
    method: str,
) -> tuple["DataType", Any]:
    assumed = frozenset(t_node.guards) if t_node is not None else frozenset()
    if isinstance(value, Column):
        src_node = resolve_node(schema.graph, value)
        has_unassumed = any(g not in assumed for g in src_node.enclosing_guards)
        new_type = as_optional(src_node.typ, has_unassumed)
        if t_node is None:
            return (
                new_type,
                copy_node_columns(
                    src_node, name, synthesize_optional_tag=has_unassumed
                ),
            )
        return new_type, (node_column(src_node) if src_node.is_leaf else None)
    if isinstance(value, _MUTATE_PRIMITIVES):
        return type(value), sa.literal(value, type_=python_to_sql(type(value))())
    if isinstance(value, (Func, ColumnExpr)):
        if t_node is not None and contains_unwindowed_aggregate(value):
            raise DataChainParamsError(
                f"{method} cannot write an unwindowed aggregate to nested column "
                f"{name!r}; use a window function (.over(...)) or group_by() instead"
            )
        bound = bind_expr(
            schema,
            value,
            assumed_present=assumed,
            coerce=True,
            strict=t_node is not None,
            case_op=method if t_node is not None else None,
        )
        if not isinstance(value, Func) and isinstance(bound.sa_expr.type, NullType):
            raise DataChainColumnError(
                name, f"{method} cannot infer type for expression {bound.sa_expr}"
            )
        return bound.py_type, bound.sa_expr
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
        new_type, sql_val = _bind_mutate_value(
            schema, name, value, t_node, method=method
        )
        if t_node is not None:
            cur_inner, cur_opt = unwrap_optional(t_node.typ)
            if new_type != t_node.typ and not (cur_opt and new_type == cur_inner):
                raise ValueError(
                    f"Altering nested column type is not allowed: {name}, "
                    f"current type: {t_node.typ}, new type: {new_type}"
                )
            mutated[t_node.db_name] = guarded_write_expr(t_node, sql_val)
        else:
            new_values[name] = new_type
            mutated.update(sql_val if isinstance(sql_val, dict) else {name: sql_val})

    dropped_cols = frozenset(
        leaf.db_name
        for root_name in changed_roots & graph.roots.keys()
        for leaf in graph.roots[root_name].iter_leaves()
        if leaf.db_name not in mutated
    )
    reuse = new_values == schema.values and not (
        schema.setup_func or schema.setup_values or schema._read_guards
    )
    result = schema if reuse else type(schema)(new_values)
    if not reuse:
        result.graph.validate_collisions(with_sys=False)
    return result, mutated, dropped_cols
