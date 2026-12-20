from collections.abc import Iterable, Mapping, Sequence
from itertools import count
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast, get_args, get_origin

from datachain.func.aggregate import count as agg_count
from datachain.func.base import Function
from datachain.func.binder import bind_expr
from datachain.func.func import Func
from datachain.func.window import has_order_modifier, inspect_expr
from datachain.lib.convert.sql_to_python import sql_to_python
from datachain.lib.data_model import as_optional, unwrap_optional
from datachain.lib.schema.graph import (
    ascii_lower,
    lookup_node,
    resolve_node,
    validate_signal_names,
)
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.schema import DEFAULT_DELIMITER, Column, ColumnExpr, expr_label
from datachain.query.schema_sql import carry_optional_tags, partition_leaf_columns
from datachain.sql.sa_compat import is_null_literal

if TYPE_CHECKING:
    from datachain.lib.data_model import DataType
    from datachain.lib.dc.datachain import DataChain
    from datachain.lib.signal_schema import SignalSchema

    DataChainT = TypeVar("DataChainT", bound=DataChain)


def _plan_partitions(
    schema: "SignalSchema",
    partition_by: Sequence[str | Func | ColumnExpr],
    aggs: Mapping[str, object],
) -> tuple[list[Column], list[Column], "SignalSchema", dict[str, "DataType"]]:
    """Plan partition columns, the partial schema they keep, and computed signals."""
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
            *filter(None, map(expr_label, partition_by)),
        )
    }
    counter = count()
    seen_expr_labels: set[str] = set()

    def _next_label(label: str | None) -> str:
        name = label or next(
            c for c in map("gr_{}".format, counter) if c not in used_ci
        )
        if name in seen_expr_labels:
            raise DataChainColumnError(
                name, f"duplicate partition_by column name '{name}'"
            )
        seen_expr_labels.add(name)
        used_ci.add(ascii_lower(name))
        return name

    for col in partition_by:
        if isinstance(col, (str, Column)):
            node = resolve_node(graph, col)
            node = graph.multiarm_root_for(node) or node
            for part_col in partition_leaf_columns(node):
                _add_partition(part_col)
            schema_partition_by.append(node.dotted)
        elif isinstance(col, (Function, ColumnExpr)):
            label = _next_label(expr_label(col))
            bound = bind_expr(schema, col, label=label)
            column = cast("Column", bound.sa_expr)
            _add_partition(column)
            signal_cols.append(column)
            col_types[column.name] = as_optional(sql_to_python(column), bound.nullable)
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
        name = next(n for n in aggs if n in overlap)
        raise DataChainColumnError(
            name,
            f"partition_by name '{name}' conflicts with aggregation column name",
        )
    return partition_cols, signal_cols, partial, col_types


def _without_literal(typ: Any) -> Any:
    """``Literal`` is stored as a string and reloads as ``str``, also inside a list."""
    inner, is_opt = unwrap_optional(typ)
    if get_origin(inner) is Literal:
        return as_optional(str, is_opt)
    if get_origin(inner) is list:
        return as_optional(list[_without_literal(get_args(inner)[0])], is_opt)  # type: ignore[arg-type,misc]
    return typ


def _group_schema(
    partial: "SignalSchema", col_types: "dict[str, DataType]"
) -> "SignalSchema":
    validate_signal_names(col_types, allow_sys=False)
    types = {name: _without_literal(typ) for name, typ in col_types.items()}
    result = type(partial)(partial.values | types)
    result.graph.validate_collisions(with_sys=True)
    return result


def _col_exists(schema: "SignalSchema", ref: str) -> bool:
    return lookup_node(schema.graph, ref, allow_dunder=True) is not None


def _check_agg_refs(
    schema: "SignalSchema",
    col: str,
    outside: set[str],
    refs: set[str],
    all_names: set[str],
    forbidden: set[str] | None = None,
) -> None:
    if bad := sorted(outside & (forbidden or all_names)):
        raise DataChainParamsError(
            f"Column '{col}' cannot mix aggregates with sibling/partition: {bad}"
        )
    for ref in sorted((refs - outside) & all_names):
        if not _col_exists(schema, ref):
            raise DataChainParamsError(f"Aggregate '{col}' references sibling '{ref}'")


def topo_layers(
    deps: Mapping[str, set[str]], order: Sequence[str], *, caller: str = "group_by()"
) -> list[list[str]]:
    """Group derived columns into minimal topological layers preserving ``order``."""
    resolved: set[str] = set()
    remaining, layers = list(order), []
    while remaining:
        layer = [n for n in remaining if deps[n] <= resolved]
        if not layer:
            rem, node, seen, path = set(remaining), remaining[0], {}, list[str]()
            while node not in seen:
                seen[node] = len(path)
                path.append(node)
                node = min(deps[node] & rem)
            cycle = " -> ".join([*path[seen[node] :], node])
            raise DataChainParamsError(f"Cyclic dependency in {caller}: {cycle}")
        layers.append(layer)
        resolved.update(layer)
        remaining = [n for n in remaining if n not in resolved]
    return layers


def build_derived_deps(
    input_schema: "SignalSchema",
    base_schema: "SignalSchema",
    derived_kwargs: Mapping[str, Func | ColumnExpr],
    inspected: Mapping[str, tuple[set[str], set[str]]],
    extra_allowed: Iterable[str] = (),
) -> dict[str, set[str]]:
    """Validate derived references and return sibling dependency graph."""
    allowed, deps = set(extra_allowed), {}
    for col in derived_kwargs:
        refs = inspected[col][1]
        deps[col] = refs & set(derived_kwargs)
        for ref in sorted(refs - deps[col] - allowed):
            if not _col_exists(base_schema, ref):
                name = ref.replace(DEFAULT_DELIMITER, ".")
                if _col_exists(input_schema, ref):
                    msg = (
                        f"non-aggregated input column '{name}' "
                        "(needs aggregate function)"
                    )
                else:
                    msg = f"unknown column '{name}'"
                raise DataChainParamsError(f"Derived '{col}' references {msg}")
    return deps


def apply_derived_layers(
    result: "DataChainT",
    *,
    method: str,
    layers: Sequence[Sequence[str]],
    derived_kwargs: Mapping[str, Func | ColumnExpr],
    desired_cols: Sequence[str],
) -> "DataChainT":
    """Apply topological derived mutation layers and restore column order."""
    for layer in layers:
        vals = result.signals_schema.values
        kw = {
            n: (e.label(n) if isinstance(e, Column) and e.name in vals else e)
            for n in layer
            for e in (derived_kwargs[n],)
        }
        result = result._mutate(method, **kw)
    if list(result.signals_schema.values) != list(desired_cols):
        return result.select(*desired_cols)
    return result


def normalize_having(
    having: ColumnExpr | Func | Sequence[ColumnExpr | Func] | None,
) -> tuple[ColumnExpr | Func, ...]:
    """Validate and normalize ``group_by(..., having=...)`` into a tuple."""
    raw: Any = having
    if raw is None:
        return ()
    if isinstance(raw, (ColumnExpr, Func)):
        return (raw,)
    if (
        isinstance(raw, Sequence)
        and not isinstance(raw, (str, bytes, bytearray))
        and raw
        and all(isinstance(p, (ColumnExpr, Func)) for p in raw)
    ):
        return tuple(raw)
    raise DataChainParamsError(
        "group_by() 'having' must be a ColumnExpr, Func, or non-empty sequence"
    )


def _apply_having(
    result: "DataChainT", preds: Sequence[ColumnExpr | Func]
) -> "DataChainT":
    schema = result.signals_schema
    for pred in preds:
        if has_order_modifier(pred):
            raise DataChainParamsError("group_by() 'having' forbids ordering modifiers")
        has_agg, _, refs = inspect_expr(pred)
        if has_agg:
            raise DataChainParamsError(
                "group_by() 'having' forbids direct aggregate functions"
            )
        for ref in sorted(refs):
            if not _col_exists(schema, ref):
                name = ref.replace(DEFAULT_DELIMITER, ".")
                raise DataChainParamsError(
                    f"group_by() 'having' references unavailable column '{name}'"
                )
        bound = bind_expr(schema, pred)
        got: Any = (
            None
            if is_null_literal(bound.sa_expr) or bound.py_type is Any
            else unwrap_optional(bound.py_type)[0]
        )
        if got is not bool:
            raise DataChainParamsError(
                f"group_by() 'having' must evaluate to bool, got {got}"
            )
    return result.filter(*preds)


def execute_group_by(
    chain: "DataChainT",
    partition_by: Sequence[str | Func | ColumnExpr],
    kwargs: Mapping[str, Any],
    having_preds: Sequence[ColumnExpr | Func],
) -> "DataChainT":
    """Validate and execute ``DataChain.group_by()``."""
    schema, all_names = chain.signals_schema, set(kwargs)
    partition_cols, signal_cols, partial, signal_types = _plan_partitions(
        schema, partition_by, kwargs
    )
    computed = {c.name for c in signal_cols}
    agg_kwargs: dict[str, Func] = {}
    derived_kwargs: dict[str, Func | ColumnExpr] = {}
    inspected: dict[str, tuple[set[str], set[str]]] = {}
    for col, expr in kwargs.items():
        if DEFAULT_DELIMITER in col:
            raise DataChainColumnError(col, f"Column '{col}' cannot contain '__'")
        if not isinstance(expr, (Func, ColumnExpr)):
            raise DataChainColumnError(
                col,
                f"Column {col} has type {type(expr)} but expected Func object or "
                "ColumnExpr",
            )
        has_agg, outside, refs = inspect_expr(expr)
        inspected[col] = (outside, refs)
        if has_agg:
            if not isinstance(expr, Func):
                raise DataChainParamsError(f"Aggregate '{col}' must be a Func")
            _check_agg_refs(schema, col, outside, refs, all_names, all_names | computed)
            agg_kwargs[col] = expr
        else:
            derived_kwargs[col] = expr

    agg_bound = {
        col: bind_expr(schema, fn, label=col) for col, fn in agg_kwargs.items()
    }
    part_schema = _group_schema(partial, signal_types)
    deps = build_derived_deps(
        schema, part_schema, derived_kwargs, inspected, agg_kwargs
    )
    layers = topo_layers(deps, list(derived_kwargs))
    cols = [*signal_cols, *(b.sa_expr for b in agg_bound.values())]
    types = {**signal_types, **{col: b.py_type for col, b in agg_bound.items()}}
    if not cols and not partition_cols:
        stub = "_dc_gb_stub"
        while stub in schema.values or stub in kwargs:
            stub += "_"
        cols, types = [agg_count().get_column(schema, label=stub)], {stub: int}
    base_schema = _group_schema(partial, types)
    cols += carry_optional_tags(base_schema.graph, {c.name for c in partition_cols})
    result = apply_derived_layers(
        chain._evolve(
            query=chain._query.group_by(cols or partition_cols, partition_cols),
            signal_schema=base_schema,
        ),
        method="group_by()",
        layers=layers,
        derived_kwargs=derived_kwargs,
        desired_cols=[*part_schema.values, *kwargs],
    )
    return _apply_having(result, having_preds) if having_preds else result
