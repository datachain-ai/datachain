import math
import types
from collections.abc import Mapping, Sequence
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    TypeVar,
    Union,
    get_args,
    get_origin,
)

from sqlalchemy.sql import elements as sa_el
from sqlalchemy.sql import operators as sa_ops

from datachain.func.binder import bind_expr
from datachain.func.func import Func
from datachain.func.window import validate_no_window_or_agg
from datachain.lib.convert.sql_to_python import sql_to_python
from datachain.lib.data_model import (
    DataType,
    is_mapping_annotation,
    is_sequence_annotation,
    unwrap_optional,
)
from datachain.lib.model_store import ModelStore
from datachain.lib.schema.graph import (
    extract_col_ref,
    multiarm_root_error,
    resolve_node,
    validate_signal_names,
)
from datachain.lib.signal_schema import SignalResolvingError, SignalSchema
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.pair_by import SQLPairBy
from datachain.query.schema import (
    DEFAULT_DELIMITER,
    ORDER_MODIFIERS,
    Column,
    ColumnExpr,
    extract_order_flags,
    unwrap_order_modifiers,
)
from datachain.query.schema_sql import node_column

if TYPE_CHECKING:
    from datachain.lib.dc.datachain import DataChain
    from datachain.lib.schema.graph import PromotedTag

D = TypeVar("D", bound="DataChain")


def _score_or_check_error(col: str, col_type: Any) -> ValueError | None:
    from datachain.checks.types import Check
    from datachain.evals.types import Score

    inner, _ = unwrap_optional(col_type)
    if not isinstance(inner, type):
        return None
    if issubclass(inner, Score):
        return ValueError(
            f"pair_by() 'score' cannot use Score column {col!r} directly; "
            f"use {f'{col}.value'!r} instead"
        )
    if issubclass(inner, Check):
        return ValueError(
            f"pair_by() 'score' cannot use Check column {col!r} directly "
            "(status is 'pass'/'fail'/'error'); map it to a numeric score "
            "or use a numeric expression instead"
        )
    return None


def _complex_column_error(col: str, col_type: Any, param_name: str) -> ValueError:
    if (
        param_name == "score"
        and (err := _score_or_check_error(col, col_type)) is not None
    ):
        return err
    return ValueError(
        f"pair_by() '{param_name}' cannot reference complex object "
        f"column {col!r}; reference a scalar leaf field instead"
    )


def _validate_pair_key_type(
    col: str, typ: Any, path: str | None = None, seen: set[type] | None = None
) -> None:
    """Reject non-scalar collection types recursively inside pair_by keys."""
    cur, orig = path or col, get_origin(typ)
    if orig in (Annotated, Union, types.UnionType):
        arms = get_args(typ)[:1] if orig is Annotated else get_args(typ)
        for arm in arms:
            if arm is not type(None):
                _validate_pair_key_type(col, arm, cur, seen)
        return
    base_t = orig or typ
    if (
        is_mapping_annotation(typ)
        or is_sequence_annotation(typ)
        or (
            isinstance(base_t, type)
            and not issubclass(base_t, (str, bytes, bytearray))
            and issubclass(base_t, (Mapping, Sequence, set, frozenset))
        )
    ):
        raise ValueError(
            f"pair_by() column {col!r} contains non-scalar collection "
            f"{cur!r} ({typ!r}); only scalar fields are supported"
        )
    visited = set() if seen is None else seen
    if (model := ModelStore.to_pydantic(typ)) is not None and model not in visited:
        visited.add(model)
        for fname, finfo in model.model_fields.items():
            if finfo.annotation is not None:
                _validate_pair_key_type(
                    col, finfo.annotation, f"{cur}.{fname}", visited
                )
        visited.remove(model)


def _resolve_pair_expr(
    signals_schema: SignalSchema, expr: ColumnExpr | Func, param_name: str
) -> tuple[sa_el.ColumnElement, bool]:
    validate_no_window_or_agg(expr, "pair_by()", param_name, exc_cls=ValueError)
    bound = bind_expr(signals_schema, expr, strict=True, case_op="pair_by()")
    enriched: sa_el.ColumnElement = (
        bound.sa_expr.element
        if isinstance(bound.sa_expr, sa_el.Label)
        else bound.sa_expr
    )
    is_bare = isinstance(enriched, sa_el.ColumnClause) and enriched.table is None
    return enriched, (not is_bare) or bound.nullable


def _resolve_pair_score(
    signals_schema: SignalSchema, score: Any
) -> tuple[sa_el.ColumnElement, bool]:
    if isinstance(score, (str, Column)):
        if isinstance(score, str) and not score.strip():
            raise ValueError("score must be a non-empty column name")
        raw = extract_col_ref(score)[0]
        node = resolve_node(signals_schema.graph, score, allow_subtree=True)
        if not node.is_leaf:
            if (hint := _score_or_check_error(raw, node.typ)) is not None:
                raise hint
            if (err := multiarm_root_error(raw, node)) is not None:
                raise err
            raise _complex_column_error(raw, node.typ, "score")
        py_type = node.typ
        col: sa_el.ColumnElement = node_column(node)
        nullable = node.can_be_null()
    elif isinstance(score, (Func, sa_el.ColumnElement)):
        if (
            isinstance(score, sa_el.UnaryExpression)
            and score.modifier in ORDER_MODIFIERS
        ):
            raise ValueError("score cannot be an ORDER BY expression")
        col, nullable = _resolve_pair_expr(signals_schema, score, "score")
        py_type = sql_to_python(col)
    else:
        raise TypeError(
            f"score must be a column name, ColumnExpr, or Func, "
            f"got {type(score).__name__}"
        )
    inner, _ = unwrap_optional(py_type)
    if inner is bool or inner not in (int, float):
        raise ValueError(
            f"score must resolve to numeric (int or float), got {py_type!r}"
        )
    return col, nullable


def _resolve_pair_tie_break(
    signals_schema: SignalSchema, tie_break: Any
) -> tuple[tuple[sa_el.ColumnElement, bool, bool], ...]:
    if isinstance(tie_break, (str, Func, sa_el.ColumnElement)):
        items: list[Any] = [tie_break]
    elif isinstance(tie_break, Sequence) and not isinstance(
        tie_break, (bytes, bytearray)
    ):
        items = list(tie_break)
    else:
        raise TypeError(
            "tie_break must be a column name, ColumnExpr, Func, or sequence thereof, "
            f"got {type(tie_break).__name__}"
        )
    resolved: list[tuple[sa_el.ColumnElement, bool, bool]] = []
    for item in items:
        if not isinstance(item, (str, Func, sa_el.ColumnElement)):
            raise TypeError(
                "tie_break entries must be column names, ColumnExpr, or Func, "
                f"got {type(item).__name__}"
            )
        cur, mods = (
            (item, []) if isinstance(item, str) else unwrap_order_modifiers(item)
        )
        direction_mod, nulls_mod = extract_order_flags(mods)
        is_desc = direction_mod is sa_ops.desc_op
        nulls_first = nulls_mod is sa_ops.nulls_first_op
        if isinstance(cur, (str, Column)):
            if isinstance(cur, str) and not cur.strip():
                raise ValueError("tie_break entries must be non-empty column names")
            node = resolve_node(
                signals_schema.graph, cur, allow_subtree=True, allow_tagged_root=False
            )
            if not node.is_leaf:
                raise _complex_column_error(node.dotted, node.typ, "tie_break")
            _validate_pair_key_type(node.dotted, node.typ)
            col_expr: sa_el.ColumnElement = node_column(node)
        else:
            col_expr, _ = _resolve_pair_expr(signals_schema, cur, "tie_break")
            _validate_pair_key_type("tie_break", sql_to_python(col_expr))
        resolved.append((col_expr, is_desc, nulls_first))
    return tuple(resolved)


def _resolve_pair_by_and_value(
    signals_schema: SignalSchema, by: Any, value: Any
) -> tuple[
    SignalSchema,
    tuple[str, ...],
    DataType,
    tuple[tuple[str, str], ...],
    "PromotedTag | None",
]:
    if isinstance(by, (bytes, bytearray)) or not isinstance(by, (str, Sequence)):
        raise TypeError(
            f"by must be a non-empty column name or sequence, got {type(by).__name__}"
        )
    raw_by_cols = [by] if isinstance(by, str) else list(by)
    if not raw_by_cols:
        raise ValueError("pair_by() requires at least one column in 'by'")
    seen_names: set[str] = set()
    by_cols: list[str] = []
    for raw_col in raw_by_cols:
        if not isinstance(raw_col, str):
            raise TypeError(f"by entries must be str, got {type(raw_col).__name__}")
        if not raw_col.strip():
            raise ValueError("by entries must be non-empty column names")
        raw_node = resolve_node(signals_schema.graph, raw_col, allow_subtree=True)
        union_root = signals_schema.graph.multiarm_root_for(raw_node)
        if union_root is not None and union_root.db_name != raw_node.db_name:
            hint = (
                f"Project it first with .mutate(key=C('{raw_col}')) and pass "
                f"by='key', or pass by='{union_root.dotted}' to group by the "
                "whole union."
                if raw_node.is_leaf
                else f"Pass by='{union_root.dotted}' to group by the whole union."
            )
            raise DataChainColumnError(
                raw_col,
                f"pair_by() cannot group by union field '{raw_col}' directly "
                f"(union '{union_root.dotted}' is atomic). {hint}",
            )
        target_node = union_root or raw_node
        col = target_node.dotted
        if col in seen_names:
            raise ValueError(f"Duplicate column {col!r} in 'by'")
        seen_names.add(col)
        _validate_pair_key_type(col, target_node.typ)
        by_cols.append(col)
    base_schema = signals_schema.to_partial(*by_cols)
    by_db_cols = tuple(base_schema.db_signals())

    if not isinstance(value, str):
        raise TypeError(f"value must be a str column name, got {type(value).__name__}")
    if not value.strip():
        raise ValueError("value must be a non-empty column name")
    val_node = resolve_node(signals_schema.graph, value, allow_subtree=True)
    value_type = val_node.typ
    val_db_col = val_node.db_name
    leaves = [leaf.db_name for leaf in val_node.iter_leaves()]
    if not leaves:
        raise SignalResolvingError([value], "is not found")
    value_cols = tuple(
        (leaf, "" if leaf == val_db_col else leaf[len(val_db_col) :]) for leaf in leaves
    )
    value_tag_expr = val_node.promoted_tag()
    if val_node.enclosing_guards and not unwrap_optional(value_type)[1]:
        value_type = value_type | None  # type: ignore[assignment]
    return base_schema, by_db_cols, value_type, value_cols, value_tag_expr


def _validate_pair_output_name(name: Any, param_name: str) -> str:
    if not isinstance(name, str):
        raise TypeError(
            f"pair_by() {param_name} must be a str column name, "
            f"got {type(name).__name__}"
        )
    if not name:
        raise ValueError(f"pair_by() {param_name} must be a non-empty column name")
    if any(ch.isspace() for ch in name):
        raise ValueError(
            f"pair_by() {param_name} column name {name!r} cannot contain whitespace"
        )
    if "." in name or DEFAULT_DELIMITER in name:
        raise ValueError(
            f"pair_by() {param_name} column name {name!r} cannot contain "
            f"'.' or {DEFAULT_DELIMITER!r}"
        )
    validate_signal_names((name,), allow_sys=False)
    return name


def _resolve_pair_output_names(
    names: Any, index: Any
) -> tuple[tuple[str, str], str | None]:
    if isinstance(names, (str, bytes, bytearray)) or not isinstance(names, Sequence):
        raise TypeError(
            "pair_by() 'names' must be a 2-tuple or 2-element sequence of column "
            f"names, got {type(names).__name__}"
        )
    if len(names) != 2:
        raise ValueError(
            f"pair_by() 'names' must contain exactly 2 column names, got {len(names)}"
        )
    high_name = _validate_pair_output_name(names[0], "names[0]")
    low_name = _validate_pair_output_name(names[1], "names[1]")
    if high_name == low_name:
        raise ValueError(
            f"pair_by() 'names' entries must be distinct, got duplicate {high_name!r}"
        )

    index_name = None if index is None else _validate_pair_output_name(index, "index")

    seen: dict[str, str] = {}
    outputs = [
        ("names[0]", high_name),
        ("names[1]", low_name),
        (f"{high_name}_score", f"{high_name}_score"),
        (f"{low_name}_score", f"{low_name}_score"),
        ("reserved output 'margin'", "margin"),
        *([("index", index_name)] if index_name is not None else []),
    ]
    for role, col in outputs:
        folded = col.casefold()
        if (prev := seen.get(folded)) is not None:
            raise DataChainParamsError(
                f"pair_by() {role} ({col!r}) collides with output column {prev!r}"
            )
        seen[folded] = col

    return (high_name, low_name), index_name


def _parse_pair_by_args(
    signals_schema: SignalSchema,
    by: Any,
    score: Any,
    value: Any,
    k: Any,
    min_margin: Any,
    tie_break: Any,
    names: Any = ("high", "low"),
    index: Any = None,
) -> tuple[SignalSchema, SQLPairBy]:
    if k is not None:
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError(f"k must be None or an int >= 1, got {k!r}")
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k!r}")
        if k >= (1 << 63) - 1:
            k = None
    if isinstance(min_margin, bool) or not isinstance(min_margin, (int, float)):
        raise TypeError(f"min_margin must be a finite float >= 0.0, got {min_margin!r}")
    try:
        m = float(min_margin)
    except OverflowError as e:
        raise DataChainParamsError(
            f"min_margin must be finite >= 0.0, got {min_margin!r}"
        ) from e
    margin_val = 0.0 if m == 0.0 else m
    if not math.isfinite(margin_val) or margin_val < 0.0:
        raise ValueError(f"min_margin must be finite >= 0.0, got {min_margin!r}")

    pair_names, index_name = _resolve_pair_output_names(names, index)
    high_name, low_name = pair_names

    base_schema, by_db_cols, value_type, value_cols, value_tag_expr = (
        _resolve_pair_by_and_value(signals_schema, by, value)
    )
    pair_fields: dict[str, DataType] = {
        high_name: value_type,
        low_name: value_type,
        f"{high_name}_score": float,
        f"{low_name}_score": float,
        "margin": float,
        **({index_name: int} if index_name is not None else {}),
    }
    out_names = {n.casefold(): n for n in pair_fields}
    sufs = [
        *([value_tag_expr.col_suffix] if value_tag_expr else []),
        *(s for _, s in value_cols),
    ]
    for p in pair_names:
        for s in sufs:
            out_names.setdefault(f"{p}{s}".casefold(), f"{p}{s}")
    for name in (*base_schema.values, *by_db_cols):
        if (hit := out_names.get(name.casefold())) is not None:
            raise DataChainParamsError(
                f"by column {name!r} collides with reserved pair_by() output {hit!r}"
            )
    seen_folded: dict[str, str] = {}
    for db_col in by_db_cols:
        if (prev := seen_folded.setdefault(db_col.casefold(), db_col)) != db_col:
            raise DataChainParamsError(
                f"by column {db_col!r} collides case-insensitively with {prev!r}"
            )

    score_expr, score_nullable = _resolve_pair_score(signals_schema, score)
    tie_break_exprs = _resolve_pair_tie_break(signals_schema, tie_break)
    out_schema = SignalSchema(base_schema.values | pair_fields)
    out_schema.graph.validate_collisions(with_sys=True)
    return out_schema, SQLPairBy(
        by_cols=by_db_cols,
        value_cols=value_cols,
        score_expr=score_expr,
        score_nullable=score_nullable,
        k=k,
        min_margin=margin_val,
        tie_break=tie_break_exprs,
        value_tag_expr=value_tag_expr,
        names=pair_names,
        index=index_name,
    )


def pair_by(
    chain: D,
    by: str | Sequence[str],
    *,
    score: str | ColumnExpr | Func,
    value: str,
    k: int | None = 1,
    min_margin: float = 0.0,
    tie_break: str | ColumnExpr | Func | Sequence[str | ColumnExpr | Func] = (),
    names: tuple[str, str] = ("high", "low"),
    index: str | None = None,
) -> D:
    """Build preference pairs within each group from high- and low-scoring rows.

    Ranks non-`None`, finite `score` rows per `by` group and pairs top rows
    with bottom rows symmetrically (1st with Nth, 2nd with (N-1)th, ...),
    dropping ties or pairs below `min_margin`. Returns columns `*by`,
    `high`, `low`, `high_score`, `low_score`, `margin`, and
    (when `index` is set) the index column — or the custom names given by
    `names` and `index`.

    Parameters:
        chain: Input `DataChain` containing grouped candidate rows to pair.
        by: Column(s) defining groups to pair within (`None` keys are
            kept as valid groups).
        score: Numeric score column or expression used to rank descending
            (for a `Score` column such as `grade`, pass `"grade.value"`).
        value: Column copied into the paired output columns from `names`.
        k: Max disjoint pairs per group, or `None` for all `N // 2`.
        min_margin: Minimum positive `high_score - low_score` kept.
        tie_break: Optional column(s) or expression(s) ordered ascending
            (`None` last) to break score ties—smaller values win `high`, larger
            values fall toward `low`. Pass `C("col").desc()` to reverse
            (differs from `func.arg_max`'s descending default).
        names: Two-tuple `(high_name, low_name)` naming the paired value
            columns and their `<name>_score` columns. Defaults to
            `("high", "low")`.
        index: Optional column name for the zero-based within-group pair
            index (for example `"pair_idx"`), or `None` to omit it.
            Defaults to `None`.

    Example:
        ```py
        import datachain as dc

        # Pair the highest- and lowest-scoring responses per group:
        pairs = dc.evals.pair_by(
            scored, "task_id", score="grade.value", value="answer", min_margin=0.2
        )

        # Use DPO-friendly column names with an explicit pair index column:
        dpo_pairs = dc.evals.pair_by(
            scored,
            "task_id",
            score="grade.value",
            value="answer",
            names=("chosen", "rejected"),
            index="pair_idx",
        )
        ```
    """
    from datachain.lib.dc import DataChain

    if not isinstance(chain, DataChain):
        raise TypeError(
            f"pair_by() expects a DataChain as its first argument, "
            f"got {type(chain).__name__}"
        )
    if chain.delta and not chain.delta_unsafe:
        raise NotImplementedError(
            "Cannot use pair_by with delta datasets - may cause inconsistency."
            " Set delta_unsafe=True on every participating delta source"
            " to allow this operation."
        )

    signal_schema, step = _parse_pair_by_args(
        chain.signals_schema,
        by,
        score,
        value,
        k,
        min_margin,
        tie_break,
        names,
        index,
    )
    return chain._evolve(
        query=chain._query.pair_by(step),
        signal_schema=signal_schema,
        _sys=False,
    )
