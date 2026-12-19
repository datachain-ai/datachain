import inspect
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import partial
from typing import TYPE_CHECKING, Any, TypeVar, cast

import sqlalchemy as sa
from sqlalchemy.sql import operators as sa_ops
from sqlalchemy.sql.elements import (
    BindParameter,
    ColumnClause,
    ColumnElement,
    FunctionFilter,
    Label,
    Over,
    UnaryExpression,
    WithinGroup,
)
from sqlalchemy.sql.functions import FunctionElement

from datachain.func.base import Function
from datachain.func.func import Func
from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.data_model import unwrap_optional
from datachain.lib.schema.graph import SchemaNode, validate_signal_names
from datachain.lib.schema.resolver import extract_col_ref, resolve_node
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.schema import (
    DEFAULT_DELIMITER,
    Column,
    ColumnExpr,
    iter_expr_nodes,
)
from datachain.sql.types import Float

if TYPE_CHECKING:
    from datachain.lib.data_model import DataType

    from .datachain import DataChain

    _ChainT = TypeVar("_ChainT", bound=DataChain)


_GROUP_RUNS_AGG_NAMES = frozenset(
    {
        "count",
        "sum",
        "avg",
        "min",
        "max",
        "any_value",
        "collect",
        "concat",
        "xor_agg",
        "group_concat",
        "aggregate_strings",
        "json_group_array",
        "count_distinct",
        "stddev",
        "stddev_samp",
        "stddev_pop",
        "arg_max",
        "arg_min",
    }
)
_GROUP_RUNS_WINDOW_NAMES = frozenset(
    {"row_number", "rank", "dense_rank", "first", "lag", "lead"}
)
_GROUP_RUNS_ORDER_MODS = (
    sa_ops.asc_op,
    sa_ops.desc_op,
    sa_ops.nulls_first_op,
    sa_ops.nulls_last_op,
)


@dataclass(frozen=True)
class _TimeSpec:
    db_col: str | None
    py_type: "DataType | None"
    sql_type: Any
    duration_py_type: "DataType | None"
    duration_sql_type: Any
    is_datetime: bool


def _validate_top_level_name(name: str, kind: str) -> None:
    """Validate that an output column name is a valid top-level identifier."""
    if isinstance(name, str) and (name == "sys" or name.startswith("sys__")):
        raise DataChainColumnError(
            name,
            f"{kind.capitalize()} column name '{name}' is reserved for system columns",
        )
    if (
        not isinstance(name, str)
        or not name.strip()
        or "." in name
        or DEFAULT_DELIMITER in name
        or not name.isidentifier()
    ):
        raise DataChainParamsError(
            f"Invalid {kind} column name for group_runs(): {name!r}"
        )
    validate_signal_names((name,), allow_sys=False)


def _validate_scalar_node(node: Any, param_name: str) -> None:
    """Reject window and aggregate expressions inside scalar group_runs() inputs."""
    for el in iter_expr_nodes(node, follow_func=True):
        if isinstance(el, Func):
            if el.is_window or el.window is not None:
                raise DataChainParamsError(
                    f"group_runs() '{param_name}' cannot contain window functions"
                )
            if el.is_agg or el.name.lower() in _GROUP_RUNS_AGG_NAMES:
                raise DataChainParamsError(
                    f"group_runs() '{param_name}' cannot contain aggregate functions"
                )
            continue
        if (
            param_name == "conditions"
            and isinstance(el, UnaryExpression)
            and el.modifier in _GROUP_RUNS_ORDER_MODS
        ):
            raise DataChainParamsError(
                "group_runs() 'conditions' cannot contain ORDER BY expressions"
            )
        fn = (
            (getattr(el, "name", None) or "").lower()
            if isinstance(el, FunctionElement)
            else ""
        )
        if isinstance(el, Over) or fn in _GROUP_RUNS_WINDOW_NAMES:
            raise DataChainParamsError(
                f"group_runs() '{param_name}' cannot contain window functions"
            )
        if isinstance(el, (WithinGroup, FunctionFilter)) or fn in _GROUP_RUNS_AGG_NAMES:
            raise DataChainParamsError(
                f"group_runs() '{param_name}' cannot contain aggregate functions"
            )


def _validate_agg_sa_node(cur: ColumnElement, in_agg: bool, agg_name: str) -> bool:
    """Validate one SQLAlchemy node inside an aggregate expression.

    Returns whether this node itself enters an aggregate scope.
    """
    fn = (
        (getattr(cur, "name", None) or "").lower()
        if isinstance(cur, FunctionElement)
        else ""
    )
    if isinstance(cur, Over) or fn in _GROUP_RUNS_WINDOW_NAMES:
        raise DataChainParamsError(
            f"group_runs() aggregate '{agg_name}' cannot contain window functions"
        )
    if isinstance(cur, (WithinGroup, FunctionFilter)) or fn in _GROUP_RUNS_AGG_NAMES:
        if in_agg:
            raise DataChainParamsError(
                f"group_runs() aggregate '{agg_name}' cannot nest aggregate functions"
            )
        return True
    if isinstance(cur, ColumnClause) and not cur.is_literal and not in_agg:
        raise DataChainParamsError(
            f"group_runs() aggregate '{agg_name}' cannot reference unaggregated columns"
        )
    return False


def _validate_aggregate_node(node: Any, agg_name: str) -> bool:
    """Validate that an aggregate Func uses aggregates without window functions."""
    has_agg = False
    seen: set[tuple[int, bool]] = set()
    stack: list[tuple[Any, bool]] = [(node, False)]
    while stack:
        cur, in_agg = stack.pop()
        key = (id(cur), in_agg)
        if key in seen:
            continue
        seen.add(key)
        if isinstance(cur, Func):
            if cur.is_window or cur.window is not None:
                raise DataChainParamsError(
                    f"group_runs() aggregate '{agg_name}' cannot contain "
                    "window functions"
                )
            is_agg = cur.is_agg or cur.name.lower() in _GROUP_RUNS_AGG_NAMES
            if is_agg and in_agg:
                raise DataChainParamsError(
                    f"group_runs() aggregate '{agg_name}' cannot nest "
                    "aggregate functions"
                )
            if not is_agg and not in_agg and any(isinstance(c, str) for c in cur.cols):
                raise DataChainParamsError(
                    f"group_runs() aggregate '{agg_name}' must be an aggregate "
                    f"function (got non-aggregate '{cur.name}')"
                )
            has_agg = has_agg or is_agg
            child_in_agg = in_agg or is_agg
            for child in reversed((*cur.cols, *cur.args, *cur.kwargs.values())):
                stack.append((child, child_in_agg))
        elif isinstance(cur, BindParameter) and isinstance(cur.value, Function):
            stack.append((cur.value, in_agg))
        elif isinstance(cur, ColumnElement):
            entered = _validate_agg_sa_node(cur, in_agg, agg_name)
            has_agg = has_agg or entered
            child_in_agg = in_agg or entered
            for child in reversed(tuple(cur.get_children())):
                stack.append((child, child_in_agg))
        elif isinstance(cur, (tuple, list)):
            for item in reversed(cur):
                stack.append((item, in_agg))
    return has_agg


def _reject_unbound_group_col(
    el: ColumnClause, signals_schema: SignalSchema, param_name: str
) -> None:
    node = resolve_node(
        signals_schema.graph,
        el if isinstance(el, Column) else el.name,
        allow_dunder=True if not isinstance(el, Column) else None,
        allow_subtree=True,
        allow_tagged_root=False,
    )
    if not node.is_leaf:
        raise DataChainParamsError(
            f"group_runs() '{param_name}' cannot reference complex object "
            f"column {node.dotted!r}; reference a scalar leaf field instead"
        )


def _resolve_scalar_expr(
    signals_schema: SignalSchema,
    item: Any,
    param_name: str,
    *,
    require_bool: bool = False,
) -> ColumnElement:
    if isinstance(item, str):
        if not item.strip():
            raise DataChainParamsError(
                f"group_runs() '{param_name}' column name must be non-empty"
            )
        node = resolve_node(
            signals_schema.graph,
            item,
            allow_subtree=True,
            allow_tagged_root=False,
        )
        col_type = node.typ
        inner_type, _ = unwrap_optional(col_type)
        if node.model_cls is not None:
            raise DataChainParamsError(
                f"group_runs() '{param_name}' cannot reference complex object "
                f"column {item!r}; reference a scalar leaf field instead"
            )
        if require_bool and inner_type is not bool:
            raise DataChainColumnError(
                item,
                f"group_runs() '{param_name}' column must be boolean (bool), "
                f"got {col_type}",
            )
        return node.column()

    if isinstance(item, (Function, ColumnElement)):
        _validate_scalar_node(item, param_name)
        bound = signals_schema.bind_expr(
            item,
            on_unbound=lambda el: _reject_unbound_group_col(
                el, signals_schema, param_name
            ),
        )
        enriched = (
            bound.sa_expr.element if isinstance(bound.sa_expr, Label) else bound.sa_expr
        )
        _validate_scalar_node(enriched, param_name)
        if (
            require_bool
            and bound.py_type is not Any
            and unwrap_optional(bound.py_type)[0] is not bool
        ):
            raise DataChainParamsError(
                f"group_runs() '{param_name}' must evaluate to a boolean predicate, "
                f"got {bound.py_type}"
            )
        return enriched

    raise DataChainParamsError(
        f"group_runs() '{param_name}' must be a column expression, Func, or "
        f"column name, got {type(item).__name__}"
    )


def _resolve_col_node(
    signals_schema: SignalSchema, col: Any, param_name: str
) -> tuple[SchemaNode, str]:
    if not isinstance(col, (str, Column)):
        raise DataChainParamsError(
            f"group_runs() '{param_name}' must be a column name or Column, "
            f"got {type(col).__name__}"
        )
    raw = extract_col_ref(col)[0]
    if not raw.strip():
        raise DataChainParamsError(
            f"group_runs() '{param_name}' column name must be non-empty"
        )
    return (
        resolve_node(signals_schema.graph, col, allow_subtree=True),
        raw,
    )


def _resolve_partition_by(
    signals_schema: SignalSchema,
    partition_by: str | Column | Sequence[str | Column] | None,
    fixed_names: set[str],
) -> tuple[list[str], set[str]]:
    if partition_by is None:
        return [], set()
    if isinstance(partition_by, (str, Column)):
        raw_partition: Sequence[Any] = [partition_by]
    elif isinstance(partition_by, Sequence) and not isinstance(
        cast("Any", partition_by), (bytes, bytearray)
    ):
        raw_partition = partition_by
    else:
        raise DataChainParamsError(
            f"group_runs() 'partition_by' must be a column name, Column, or "
            f"sequence of them, got {type(partition_by).__name__}"
        )

    schema_names: list[str] = []
    top_names: set[str] = set()
    for col in raw_partition:
        node, col_name = _resolve_col_node(signals_schema, col, "partition_by")
        union_root = signals_schema.graph.multiarm_root_for(node)
        if union_root is not None and union_root.db_name != node.db_name:
            raise DataChainColumnError(
                col_name,
                f"group_runs() cannot partition by union field '{col_name}' directly "
                f"(union '{union_root.dotted}' is atomic). Project it first with "
                f".mutate(key=C('{col_name}')).group_runs(..., partition_by='key'), "
                f"or pass partition_by='{union_root.dotted}' to partition by the "
                "whole union.",
            )
        top_name = node.path[0]
        if top_name in fixed_names:
            raise DataChainColumnError(
                col_name,
                f"Partition column '{col_name}' conflicts with reserved "
                f"group_runs() output column '{top_name}'",
            )
        top_names.add(top_name)
        if node.dotted not in schema_names:
            schema_names.append(node.dotted)
    return schema_names, top_names


def _resolve_time_col(
    signals_schema: SignalSchema, time: str | Column | None
) -> _TimeSpec:
    if time is None:
        return _TimeSpec(
            db_col=None,
            py_type=None,
            sql_type=None,
            duration_py_type=None,
            duration_sql_type=None,
            is_datetime=False,
        )

    time_node, time_name = _resolve_col_node(signals_schema, time, "time")
    time_type, time_db_col = time_node.typ, time_node.db_name
    time_inner, _ = unwrap_optional(time_type)
    if time_inner is bool or time_inner not in (int, float, datetime):
        raise DataChainColumnError(
            time_name,
            f"group_runs() 'time' must be a numeric (int, float) or datetime "
            f"column, got {time_type}",
        )
    is_datetime = time_inner is datetime
    time_sql_cls = python_to_sql(time_inner)
    time_sql_type: Any = (
        time_sql_cls() if inspect.isclass(time_sql_cls) else time_sql_cls
    )
    duration_py_type: DataType = float if is_datetime else time_inner
    duration_sql_type: Any = Float() if is_datetime else time_sql_type
    return _TimeSpec(
        db_col=time_db_col,
        py_type=time_inner,
        sql_type=time_sql_type,
        duration_py_type=duration_py_type,
        duration_sql_type=duration_sql_type,
        is_datetime=is_datetime,
    )


def _resolve_order_by(
    signals_schema: SignalSchema,
    order_by: Any,
    time_db_col: str | None,
) -> list[ColumnElement]:
    if order_by is None:
        assert time_db_col is not None
        return [Column(time_db_col)]

    if isinstance(order_by, (str, ColumnElement, Function)):
        raw_order: Sequence[Any] = [order_by]
    elif isinstance(order_by, Sequence) and not isinstance(
        order_by, (bytes, bytearray)
    ):
        raw_order = order_by
    else:
        raise DataChainParamsError(
            f"group_runs() 'order_by' must be a column, expression, or "
            f"sequence of them, got {type(order_by).__name__}"
        )

    if not raw_order:
        raise DataChainParamsError("group_runs() 'order_by' must not be empty")

    return [
        _resolve_scalar_expr(signals_schema, item, "order_by") for item in raw_order
    ]


def _parse_max_gap(
    max_gap: float | timedelta | None,
    *,
    has_time: bool,
    is_datetime: bool,
) -> float | None:
    if max_gap is None:
        return None
    if not has_time:
        raise DataChainParamsError("group_runs() 'max_gap' requires 'time'")
    if isinstance(max_gap, bool):
        raise DataChainParamsError("max_gap must be a non-negative number or timedelta")
    if isinstance(max_gap, timedelta):
        if not is_datetime:
            raise DataChainParamsError(
                "timedelta max_gap is only supported when 'time' is a datetime column"
            )
        val: float = max_gap.total_seconds()
    elif isinstance(max_gap, (int, float)):
        val = max_gap
    else:
        raise DataChainParamsError(
            f"max_gap must be a non-negative number or timedelta, "
            f"got {type(max_gap).__name__}"
        )
    if not math.isfinite(val) or val < 0:
        raise DataChainParamsError("max_gap must be finite and >= 0")
    return float(val) if is_datetime else val


def _resolve_aggregates(
    signals_schema: SignalSchema,
    aggregates: dict[str, Func],
    taken_names: set[str],
) -> tuple[list[Label], list[str], dict[str, "DataType"]]:
    typed_cols = {n.db_name for n in signals_schema.graph.all_leaves}
    agg_labels: list[Label] = []
    agg_input_cols: list[str] = []
    agg_input_seen: set[str] = set()
    agg_schema_types: dict[str, DataType] = {}

    for col_name, agg_func in aggregates.items():
        _validate_top_level_name(col_name, "aggregate")
        if col_name in taken_names:
            raise DataChainColumnError(
                col_name,
                f"Aggregate column '{col_name}' conflicts with existing "
                "group_runs() output column",
            )
        if not isinstance(agg_func, Func):
            raise DataChainColumnError(
                col_name,
                f"Column {col_name} has type {type(agg_func)} but expected Func object",
            )
        if not _validate_aggregate_node(agg_func, col_name):
            raise DataChainParamsError(
                f"group_runs() aggregate '{col_name}' must be an aggregate function"
            )

        bound = signals_schema.bind_expr(
            agg_func,
            label=col_name,
            on_unbound=partial(
                _reject_unbound_group_col,
                signals_schema=signals_schema,
                param_name=f"aggregates['{col_name}']",
            ),
        )
        col_sql_type = bound.sa_expr.type
        resolved_elem = (
            bound.sa_expr.element if isinstance(bound.sa_expr, Label) else bound.sa_expr
        )
        for el in iter_expr_nodes(resolved_elem):
            fn = (
                (getattr(el, "name", None) or "").lower()
                if isinstance(el, FunctionElement)
                else ""
            )
            if isinstance(el, Over) or fn in _GROUP_RUNS_WINDOW_NAMES:
                raise DataChainParamsError(
                    f"group_runs() aggregate '{col_name}' cannot contain "
                    "window functions"
                )
            if (
                isinstance(el, ColumnClause)
                and not el.is_literal
                and el.name in typed_cols
                and el.name not in agg_input_seen
            ):
                agg_input_seen.add(el.name)
                agg_input_cols.append(el.name)

        agg_labels.append(sa.type_coerce(resolved_elem, col_sql_type).label(col_name))
        agg_schema_types[col_name] = bound.py_type

    return agg_labels, agg_input_cols, agg_schema_types


def group_runs_chain(
    chain: "_ChainT",
    *conditions: str | ColumnExpr | Func | Function,
    time: str | Column | None = None,
    partition_by: str | Column | Sequence[str | Column] | None = None,
    order_by: (
        str | ColumnExpr | Function | Sequence[str | ColumnExpr | Function] | None
    ) = None,
    max_gap: float | timedelta | None = None,
    index: str | None = None,
    **aggregates: Func,
) -> "_ChainT":
    """Validate inputs and build the run-grouping step for ``DataChain.group_runs``."""
    if not conditions:
        raise DataChainParamsError("group_runs() requires at least one condition")
    if time is None and order_by is None:
        raise DataChainParamsError(
            "group_runs() requires at least one of 'time' or 'order_by'"
        )

    cond_exprs = [
        _resolve_scalar_expr(
            chain.signals_schema, cond, "conditions", require_bool=True
        )
        for cond in conditions
    ]
    where_expr: ColumnElement = (
        cond_exprs[0] if len(cond_exprs) == 1 else sa.and_(*cond_exprs)
    )

    time_spec = _resolve_time_col(chain.signals_schema, time)
    has_time = time_spec.db_col is not None
    max_gap_val = _parse_max_gap(
        max_gap, has_time=has_time, is_datetime=time_spec.is_datetime
    )

    fixed_names = {"start", "end", "duration", "count"} if has_time else {"count"}
    partition_schema_names, partition_top_names = _resolve_partition_by(
        chain.signals_schema, partition_by, fixed_names
    )

    if index is not None:
        _validate_top_level_name(index, "index")
        if index in partition_top_names or index in fixed_names:
            raise DataChainColumnError(
                index,
                f"Index column '{index}' conflicts with existing group_runs() "
                "output column",
            )

    order_exprs = _resolve_order_by(chain.signals_schema, order_by, time_spec.db_col)
    taken_names = partition_top_names | fixed_names | ({index} if index else set())
    agg_labels, agg_input_cols, agg_schema_types = _resolve_aggregates(
        chain.signals_schema, aggregates, taken_names
    )

    base_schema = (
        chain.signals_schema.to_partial(*partition_schema_names)
        if partition_schema_names
        else SignalSchema({})
    )
    partition_db_cols = list(base_schema.db_signals())

    run_fields: dict[str, DataType] = {}
    if index is not None:
        run_fields[index] = int
    if has_time:
        assert time_spec.py_type is not None
        assert time_spec.duration_py_type is not None
        run_fields["start"] = time_spec.py_type
        run_fields["end"] = time_spec.py_type
        run_fields["duration"] = time_spec.duration_py_type
    run_fields["count"] = int
    run_fields.update(agg_schema_types)
    signal_schema = SignalSchema(base_schema.values | run_fields)
    signal_schema.graph.validate_collisions(with_sys=True)

    return chain._evolve(
        query=chain._query.group_runs(
            where=where_expr,
            partition_cols=partition_db_cols,
            order_by=order_exprs,
            time_col=time_spec.db_col,
            time_sql_type=time_spec.sql_type,
            duration_sql_type=time_spec.duration_sql_type,
            is_datetime_time=time_spec.is_datetime,
            max_gap=max_gap_val,
            index_col=index,
            aggregates=agg_labels,
            agg_input_cols=agg_input_cols,
        ),
        signal_schema=signal_schema,
        _sys="sys" in signal_schema.values,
    )
