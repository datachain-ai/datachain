from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeVar

import sqlalchemy as sa
from sqlalchemy.sql.elements import BindParameter, ClauseElement, Over
from sqlalchemy.sql.sqltypes import NullType as sa_NullType

from datachain.func.aggregate import _has_order_modifier, _is_sql_aggregate
from datachain.func.aggregate import count as agg_count
from datachain.func.func import (
    _SUBQUERY_TYPES,
    Func,
    _is_null_literal,
    expand_func_binds,
)
from datachain.lib.convert.sql_to_python import sql_to_python
from datachain.lib.data_model import unwrap_optional
from datachain.lib.signal_schema import SignalResolvingError
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.schema import DEFAULT_DELIMITER, Column, ColumnExpr, ColumnMeta

if TYPE_CHECKING:
    from datachain.lib.dc.datachain import DataChain
    from datachain.lib.signal_schema import SignalSchema

    DataChainT = TypeVar("DataChainT", bound=DataChain)


def _inspect_expr(expr: Any) -> tuple[bool, set[str], set[str]]:
    """Return ``(has_agg, outside_refs, all_refs)`` for ``expr``."""
    has_agg, outside, refs = False, set(), set()
    stack: list[tuple[Any, bool, bool]] = [(expr, False, False)]
    while stack:
        node, in_agg, str_lit = stack.pop()
        if isinstance(node, sa.ColumnClause):
            name = node.name if not node.is_literal and node.name else None
        elif isinstance(node, str) and not str_lit:
            name = node
        else:
            if isinstance(node, (*_SUBQUERY_TYPES, Over)):
                pass
            elif isinstance(node, Func) and node.window is None:
                has_agg, ca = has_agg or node.is_agg, in_agg or node.is_agg
                stack.extend((c, ca, isinstance(c, tuple)) for c in node.cols)
                stack.extend((x, ca, True) for x in (*node.args, *node.kwargs.values()))
            elif isinstance(node, BindParameter):
                stack.append((node.value, in_agg, True))
            elif isinstance(node, ClauseElement):
                is_agg = _is_sql_aggregate(node)
                has_agg = has_agg or is_agg
                stack.extend((c, in_agg or is_agg, True) for c in node.get_children())
            elif isinstance(node, (tuple, list)):
                stack.extend((x, in_agg, str_lit) for x in node)
            elif isinstance(node, dict):
                stack.extend((x, in_agg, True) for x in node.values())
            continue
        if name:
            db = ColumnMeta.to_db_name(name)
            refs.add(db)
            if not in_agg:
                outside.add(db)
    return has_agg, outside, refs


def contains_aggregate(expr: Any) -> bool:
    """Return True if ``expr`` contains any unwindowed aggregate."""
    return _inspect_expr(expr)[0]


def extract_referenced_columns(
    expr: Any, *, outside_aggregate_only: bool = False
) -> set[str]:
    """Return DB-normalized column names referenced by ``expr``."""
    _, outside, refs = _inspect_expr(expr)
    return outside if outside_aggregate_only else refs


def _col_exists(schema: "SignalSchema", ref: str) -> bool:
    try:
        schema.get_column_type(ref, with_subtree=True)
    except (SignalResolvingError, DataChainColumnError):
        return False
    return True


def _check_overlap(names: Iterable[str], kwargs: Mapping[str, Any]) -> None:
    if overlap := set(names) & set(kwargs):
        name = next(n for n in kwargs if n in overlap)
        raise DataChainColumnError(
            name, f"partition_by name '{name}' conflicts with aggregation column name"
        )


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
        if _has_order_modifier(pred):
            raise DataChainParamsError("group_by() 'having' forbids ordering modifiers")
        has_agg, _, refs = _inspect_expr(pred)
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
        if isinstance(pred, Func):
            got: Any = unwrap_optional(pred.get_result_type(schema))[0]
        else:
            e = schema.enrich_expr_types(expand_func_binds(pred, schema))
            got = (
                None
                if _is_null_literal(e) or isinstance(e.type, sa_NullType)
                else sql_to_python(e)
            )
        if got is not bool:
            raise DataChainParamsError(
                f"group_by() 'having' must evaluate to bool, got {got}"
            )
    return result.filter(*preds)


def execute_group_by(
    chain: "DataChainT",
    *,
    partition_by_columns: list[Column],
    partition_signal_columns: list[Column],
    schema_partition_by: list[str],
    kwargs: Mapping[str, Any],
    having_preds: Sequence[ColumnExpr | Func] = (),
) -> "DataChainT":
    """Validate and execute ``DataChain.group_by()``."""
    computed = {c.name for c in partition_signal_columns}
    _check_overlap(computed, kwargs)
    schema, all_names = chain.signals_schema, set(kwargs)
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
        has_agg, outside, refs = _inspect_expr(expr)
        inspected[col] = (outside, refs)
        if has_agg:
            if not isinstance(expr, Func):
                raise DataChainParamsError(f"Aggregate '{col}' must be a Func")
            _check_agg_refs(schema, col, outside, refs, all_names, all_names | computed)
            agg_kwargs[col] = expr
        else:
            derived_kwargs[col] = expr

    base_cols = [
        *partition_signal_columns,
        *(fn.get_column(schema, label=col) for col, fn in agg_kwargs.items()),
    ]
    if not derived_kwargs:
        result = chain._evolve(
            query=chain._query.group_by(base_cols, partition_by_columns),
            signal_schema=schema.group_by(schema_partition_by, base_cols),
        )
    else:
        part_schema = schema.group_by(schema_partition_by, partition_signal_columns)
        _check_overlap(part_schema.values, kwargs)
        deps = build_derived_deps(
            schema, part_schema, derived_kwargs, inspected, agg_kwargs
        )
        layers = topo_layers(deps, list(derived_kwargs))
        if base_cols:
            q_cols, b_schema = (
                base_cols,
                schema.group_by(schema_partition_by, base_cols),
            )
        elif partition_by_columns:
            q_cols, b_schema = partition_by_columns, part_schema
        else:
            stub = "_dc_gb_stub"
            while stub in schema.values or stub in kwargs:
                stub += "_"
            q_cols = [agg_count().get_column(schema, label=stub)]
            b_schema = schema.group_by(schema_partition_by, q_cols)
        result = apply_derived_layers(
            chain._evolve(
                query=chain._query.group_by(q_cols, partition_by_columns),
                signal_schema=b_schema,
            ),
            method="group_by()",
            layers=layers,
            derived_kwargs=derived_kwargs,
            desired_cols=[*part_schema.values, *kwargs],
        )
    return _apply_having(result, having_preds) if having_preds else result
