import copy
import math
import types
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    TypeVar,
    Union,
    cast,
    get_args,
    get_origin,
)

import sqlalchemy as sa
from sqlalchemy.sql import elements as sa_el
from sqlalchemy.sql import operators as sa_ops
from sqlalchemy.sql.elements import BindParameter
from sqlalchemy.sql.functions import FunctionElement
from sqlalchemy.sql.visitors import iterate, replacement_traverse

# Resolve the parent package before func.base to keep import-lock ordering consistent.
import datachain.func.aggregate as _agg_mod
from datachain.func import base
from datachain.func.func import Func
from datachain.lib.convert.sql_to_python import sql_to_python
from datachain.lib.data_model import (
    TYPE_TAG_FIELD,
    DataType,
    arm_selector,
    is_mapping_annotation,
    is_sequence_annotation,
    unwrap_optional,
)
from datachain.lib.model_store import ModelStore
from datachain.lib.signal_schema import SignalResolvingError, SignalSchema
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.pair_by import SQLPairBy
from datachain.query.schema import DEFAULT_DELIMITER, Column, ColumnExpr, ColumnMeta
from datachain.sql import types as sql_types
from datachain.sql.types import SQLType

if TYPE_CHECKING:
    from datachain.lib.dc.datachain import DataChain

Function = base.Function
D = TypeVar("D", bound="DataChain")

_ORDER_OPS = (
    sa_ops.asc_op,
    sa_ops.desc_op,
    sa_ops.nulls_first_op,
    sa_ops.nulls_last_op,
)
_WINDOW_FUNC_NAMES = {"cume_dist", "dense_rank", "first_value", "lag", "last_value"} | {
    "lead",
    "nth_value",
    "ntile",
    "percent_rank",
    "rank",
    "row_number",
}
_AGG_FUNC_NAMES = (
    {"any_value", "arg_max", "arg_min", "argmax", "argmin", "array_agg", "avg"}
    | {"avgif", "bit_and", "bit_or", "bit_xor", "bool_and", "bool_or", "collect"}
    | {"count", "count_distinct", "countif", "every", "group_concat", "grouparray"}
    | {"json_agg", "json_group_array", "json_object_agg", "max", "median", "min"}
    | {"mode", "percentile_cont", "percentile_disc"}
    | {"stddev", "stddev_pop", "stddev_samp", "string_agg", "sum", "sumif"}
    | {"total", "uniq", "uniqexact", "var_pop", "var_samp", "variance", "xor_agg"}
)


_AGG_FUNC_CLASSES: tuple[type, ...] = tuple(
    cls
    for cls in (
        getattr(_agg_mod, "_AggFunc", None),
        getattr(_agg_mod, "_CountFunc", None),
        getattr(_agg_mod, "_SumFunc", None),
    )
    if isinstance(cls, type)
)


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


def _validate_pair_scalar_node(node: Any, param_name: str) -> None:
    """Reject DataChain or native SQLAlchemy window/aggregate functions."""
    if isinstance(node, Func):
        has_win = getattr(node, "has_window", None)
        if (
            node.is_window
            or node.window is not None
            or (callable(has_win) and has_win())
        ):
            raise ValueError(
                f"pair_by() '{param_name}' cannot contain window functions"
            )
        if (
            (_AGG_FUNC_CLASSES and isinstance(node, _AGG_FUNC_CLASSES))
            or type(node).__name__ == "_AggFunc"
            or getattr(node, "supports_window", False)
            or getattr(node, "is_aggregate", False)
            or node.name == "concat"
            or node.name.lower() in _AGG_FUNC_NAMES
        ):
            raise ValueError(
                f"pair_by() '{param_name}' cannot contain aggregate functions"
            )
        for child in (*node.cols, *node.args, *node.kwargs.values()):
            _validate_pair_scalar_node(child, param_name)
    elif isinstance(node, sa_el.ColumnElement):
        for el in iterate(node):
            if isinstance(el, BindParameter) and isinstance(el.value, Function):
                _validate_pair_scalar_node(el.value, param_name)
                continue
            fn = (
                (getattr(el, "name", None) or "").lower()
                if isinstance(el, FunctionElement)
                else ""
            )
            if isinstance(el, sa_el.Over) or fn in _WINDOW_FUNC_NAMES:
                raise ValueError(
                    f"pair_by() '{param_name}' cannot contain window functions"
                )
            if (
                isinstance(el, (sa_el.WithinGroup, sa_el.FunctionFilter))
                or fn in _AGG_FUNC_NAMES
            ):
                raise ValueError(
                    f"pair_by() '{param_name}' cannot contain aggregate functions"
                )
    elif isinstance(node, (tuple, list)):
        for item in node:
            _validate_pair_scalar_node(item, param_name)


def _get_scalar_col(signals_schema: SignalSchema, name: str) -> Column:
    db_col = signals_schema.to_db_col(name)
    cols = cast("list[Column]", signals_schema.db_signals(name=name, as_columns=True))
    return next(c for c in cols if c.name == db_col)


def _is_nullable_branch(expr: Any) -> bool:
    return SignalSchema._expr_references_nullable(expr) or any(
        isinstance(n, sa_el.Case) and n.else_ is None for n in iterate(expr)
    )


def _cast_case_branch_to_float(branch: Any, float_type: Any) -> Any:
    if isinstance(branch.type, sa.types.NullType):
        return branch
    if isinstance(branch, BindParameter) and (
        (isinstance(branch.value, int) and not isinstance(branch.value, bool))
        or isinstance(branch.value, Decimal)
    ):
        return sa.literal(float(branch.value), type_=float_type)
    if not isinstance(branch.type, (sql_types.Float, sa.Float)):
        target: Any = (
            SQLType.as_nullable(float_type)
            if _is_nullable_branch(branch)
            else float_type
        )
        return sa.cast(branch, target)
    return branch


_FLOAT_SQL_TYPES = (sql_types.Float, sa.Float, sa.Numeric, sa.DECIMAL)
_ARITH_OPS = (sa_ops.add, sa_ops.sub, sa_ops.mul, sa_ops.truediv, sa_ops.mod)
_OPERAND_TYPED_FUNCS = {"least", "greatest", "coalesce", "ifnull", "abs"}


def _has_float_operand(node: Any) -> bool:
    if isinstance(getattr(node, "type", None), _FLOAT_SQL_TYPES) or (
        isinstance(node, BindParameter) and isinstance(node.value, (float, Decimal))
    ):
        return True
    if isinstance(node, (sa_el.Cast, sa_el.TypeCoerce)):
        return False
    children: Sequence[Any]
    if isinstance(node, (sa_el.Label, sa_el.Grouping)) or (
        isinstance(node, sa_el.UnaryExpression) and node.operator is sa_ops.neg
    ):
        children = (node.element,)
    elif isinstance(node, sa_el.BinaryExpression) and node.operator in _ARITH_OPS:
        children = (node.left, node.right)
    elif (
        isinstance(node, FunctionElement)
        and (getattr(node, "name", None) or "").lower() in _OPERAND_TYPED_FUNCS
    ):
        children = tuple(node.clauses)
    elif isinstance(node, sa_el.Case):
        children = [val for _, val in node.whens] + (
            [node.else_] if node.else_ is not None else []
        )
    else:
        return False
    return any(_has_float_operand(c) for c in children)


def _promote_fractional_type(
    node: sa_el.ColumnElement, *, nullable: bool
) -> sa_el.ColumnElement:
    for el in iterate(node):
        if (
            isinstance(el, BindParameter)
            and isinstance(el.value, (float, Decimal))
            and isinstance(el.type, (sql_types.Int, sa.Integer))
        ):
            el.type = sql_types.Float()
    if isinstance(node, sa_el.Label):
        elem = _promote_fractional_type(node.element, nullable=nullable)
        return elem.label(node.name) if elem.type is not node.type else node
    if isinstance(node.type, (sql_types.Int, sa.Integer)) and _has_float_operand(node):
        node.type = (
            SQLType.as_nullable(sql_types.Float) if nullable else sql_types.Float()
        )
    return node


def _resolve_func_col(
    signals_schema: SignalSchema, fn: Function
) -> sa_el.ColumnElement:
    col: sa_el.ColumnElement = fn.get_column(signals_schema)
    if isinstance(col, sa_el.Label):
        col = col.element
    if any(isinstance(el, sa_el.Case) for el in iterate(col)):
        col = _enrich_pair_expr(signals_schema, col)
    is_null = (
        fn.is_nullable_result(signals_schema)
        if isinstance(fn, Func)
        else _is_nullable_branch(col)
    )
    return _promote_fractional_type(col, nullable=is_null)


def _rebuild_pair_case(node: sa_el.Case, enrich: Callable[[Any], Any]) -> sa_el.Case:
    whens = [(enrich(cond), enrich(val)) for cond, val in node.whens]
    else_ = enrich(node.else_) if node.else_ is not None else None
    value = enrich(node.value) if node.value is not None else None
    branches = [val for _, val in whens] + ([else_] if else_ is not None else [])
    py_types: set[Any] = set()
    for branch in branches:
        if isinstance(branch.type, sa.types.NullType):
            continue
        try:
            py_types.add(branch.type.python_type)
        except NotImplementedError:
            py_types.add(object)
    if len(py_types) > 1 and not (py_types <= {int, float, Decimal}):
        type_names = ", ".join(
            sorted(getattr(t, "__name__", repr(t)) for t in py_types)
        )
        raise ValueError(
            f"pair_by() CASE expression mixes incompatible branch types: {type_names}"
        )
    if py_types <= {int, float, Decimal} and (
        Decimal in py_types or py_types == {int, float}
    ):
        float_t = sql_types.Float()
        whens = [
            (cond, _cast_case_branch_to_float(val, float_t)) for cond, val in whens
        ]
        if else_ is not None:
            else_ = _cast_case_branch_to_float(else_, float_t)
        rebuilt = sa.case(*whens, value=value, else_=else_)
        cast_branches = [val for _, val in whens] + (
            [else_] if else_ is not None else []
        )
        is_nullable = else_ is None or any(
            isinstance(b.type, sa.types.NullType) or _is_nullable_branch(b)
            for b in cast_branches
        )
        rebuilt.type = SQLType.as_nullable(sql_types.Float) if is_nullable else float_t
        return rebuilt
    return sa.case(*whens, value=value, else_=else_)


def _enrich_pair_expr(
    signals_schema: SignalSchema, node: sa_el.ColumnElement
) -> sa_el.ColumnElement:
    """Enrich ``node`` while handling Case, AsBoolean, and embedded Func nodes."""
    if not any(
        isinstance(el, (sa_el.Case, sa_el.AsBoolean))
        or (isinstance(el, BindParameter) and isinstance(el.value, Function))
        for el in iterate(node)
    ):
        enriched = signals_schema.enrich_expr_types(node)
        return _promote_fractional_type(
            enriched, nullable=_is_nullable_branch(enriched)
        )

    def _enrich(n: Any) -> Any:
        return _enrich_pair_expr(signals_schema, n)

    if isinstance(node, BindParameter) and isinstance(node.value, Function):
        out: Any = _resolve_func_col(signals_schema, node.value)
    elif isinstance(node, sa_el.Case):
        out = _rebuild_pair_case(node, _enrich)
    elif isinstance(node, sa_el.AsBoolean):
        out = sa_el.AsBoolean(_enrich(node.element), node.operator, node.negate)
    elif isinstance(node, sa_el.Label):
        out = _enrich(node.element).label(node.name)
    elif isinstance(node, sa_el.Grouping):
        out = sa_el.Grouping(_enrich(node.element))
    elif isinstance(node, sa_el.BinaryExpression):
        if node.operator in (sa_ops.between_op, sa_ops.not_between_op) and hasattr(
            node.right, "clauses"
        ):
            res = _enrich(node.left).between(
                *[_enrich(c) for c in node.right.clauses],
                symmetric=bool(node.modifiers.get("symmetric", False)),
            )
            out = ~res if node.operator is sa_ops.not_between_op else res
        else:
            out = _enrich(node.left).operate(node.operator, _enrich(node.right))
    elif isinstance(node, sa_el.BooleanClauseList):
        joiner = sa.or_ if node.operator is sa_ops.or_ else sa.and_
        out = joiner(*[_enrich(c) for c in node.clauses])
    elif type(node) is sa_el.UnaryExpression and node.operator is not None:
        out = _enrich(node.element).operate(node.operator)
    elif isinstance(node, sa_el.Cast):
        out = sa.cast(_enrich(node.clause), node.typeclause.type)
    else:

        def _replace(element: Any, **kw: Any) -> Any:
            if isinstance(element, (sa_el.Case, sa_el.AsBoolean)) or (
                isinstance(element, BindParameter)
                and isinstance(element.value, Function)
            ):
                return _enrich(element)
            return None

        out = signals_schema.enrich_expr_types(replacement_traverse(node, {}, _replace))
    return _promote_fractional_type(out, nullable=_is_nullable_branch(out))


def _resolve_pair_expr(
    signals_schema: SignalSchema, expr: ColumnExpr, param_name: str
) -> tuple[sa_el.ColumnElement, bool]:
    _validate_pair_scalar_node(expr, param_name)
    enriched = _enrich_pair_expr(signals_schema, expr)
    typed_cols = {
        c.name
        for c in signals_schema.db_signals(as_columns=True)
        if isinstance(c, Column)
    }
    for el in iterate(enriched):
        if (
            isinstance(el, sa_el.ColumnClause)
            and el.table is None
            and signals_schema.to_db_col(el.name) not in typed_cols
        ):
            if (err := signals_schema.multiarm_root_error(el.name)) is not None:
                if param_name == "score":
                    sub_type = signals_schema.get_column_type(
                        el.name, with_subtree=True
                    )
                    col_display = el.name.replace(DEFAULT_DELIMITER, ".")
                    if (
                        hint := _score_or_check_error(col_display, sub_type)
                    ) is not None:
                        raise hint
                raise err
            sub_type = signals_schema.get_column_type(el.name, with_subtree=True)
            col_display = el.name.replace(DEFAULT_DELIMITER, ".")
            raise _complex_column_error(col_display, sub_type, param_name)
    if isinstance(enriched, sa_el.Label):
        enriched = enriched.element
    is_bare = isinstance(enriched, sa_el.ColumnClause) and enriched.table is None
    return enriched, (not is_bare) or bool(getattr(enriched.type, "dc_nullable", False))


def _resolve_pair_score(
    signals_schema: SignalSchema, score: Any
) -> tuple[sa_el.ColumnElement, bool]:
    if isinstance(score, str):
        if not score.strip():
            raise ValueError("score must be a non-empty column name")
        try:
            py_type = signals_schema.get_column_type(score)
        except (SignalResolvingError, DataChainColumnError) as err:
            sub_type = signals_schema.get_column_type(score, with_subtree=True)
            if (hint := _score_or_check_error(score, sub_type)) is not None:
                raise hint from None
            if isinstance(err, DataChainColumnError):
                raise
            raise _complex_column_error(score, sub_type, "score") from None
        col: sa_el.ColumnElement = _get_scalar_col(signals_schema, score)
        nullable = unwrap_optional(py_type)[1] or (
            signals_schema.enclosing_type_tag(col.name) is not None
        )
    elif isinstance(score, Func):
        _validate_pair_scalar_node(score, "score")
        col = _resolve_func_col(signals_schema, score)
        py_type = sql_to_python(col)
        is_bare = isinstance(col, sa_el.ColumnClause) and col.table is None
        nullable = (not is_bare) or score.is_nullable_result(signals_schema, py_type)
    elif isinstance(score, sa_el.ColumnElement):
        if isinstance(score, sa_el.UnaryExpression) and score.modifier in _ORDER_OPS:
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
        if isinstance(item, str):
            if not item.strip():
                raise ValueError("tie_break entries must be non-empty column names")
            try:
                col_type = signals_schema.get_column_type(item)
            except SignalResolvingError:
                sub_type = signals_schema.get_column_type(item, with_subtree=True)
                raise _complex_column_error(item, sub_type, "tie_break") from None
            _validate_pair_key_type(item, col_type)
            resolved.append((_get_scalar_col(signals_schema, item), False, False))
        elif isinstance(item, Func):
            _validate_pair_scalar_node(item, "tie_break")
            _validate_pair_key_type("tie_break", item.get_result_type(signals_schema))
            tb_col: sa_el.ColumnElement = item.get_column(signals_schema)
            if isinstance(tb_col, sa_el.Label):
                tb_col = tb_col.element
            resolved.append((tb_col, False, False))
        elif isinstance(item, sa_el.ColumnElement):
            cur = item
            is_desc: bool | None = None
            nulls_first: bool | None = None
            while isinstance(cur, sa_el.UnaryExpression) and cur.modifier in _ORDER_OPS:
                if cur.modifier in (sa_ops.asc_op, sa_ops.desc_op) and is_desc is None:
                    is_desc = cur.modifier is sa_ops.desc_op
                elif (
                    cur.modifier in (sa_ops.nulls_first_op, sa_ops.nulls_last_op)
                    and nulls_first is None
                ):
                    nulls_first = cur.modifier is sa_ops.nulls_first_op
                cur = cur.element
            enriched, _ = _resolve_pair_expr(signals_schema, cur, "tie_break")
            _validate_pair_key_type("tie_break", sql_to_python(enriched))
            resolved.append((enriched, bool(is_desc), bool(nulls_first)))
        else:
            raise TypeError(
                "tie_break entries must be column names, ColumnExpr, or Func, "
                f"got {type(item).__name__}"
            )
    return tuple(resolved)


def _resolve_pair_by_and_value(
    signals_schema: SignalSchema, by: Any, value: Any
) -> tuple[
    SignalSchema,
    tuple[str, ...],
    DataType,
    tuple[tuple[str, str], ...],
    tuple[str, str, str | None] | None,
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
        signals_schema.get_column_type(raw_col, with_subtree=True)
        raw_db_col = signals_schema.to_db_col(raw_col)
        union_root = signals_schema.multiarm_union_root(raw_col)
        if (
            union_root is not None
            and signals_schema.to_db_col(union_root) != raw_db_col
        ):
            hint = (
                f"Project it first with .mutate(key=C('{raw_col}')) and pass "
                f"by='key', or pass by='{union_root}' to group by the whole union."
                if signals_schema.db_signals(name=raw_col) == [raw_db_col]
                else f"Pass by='{union_root}' to group by the whole union."
            )
            raise DataChainColumnError(
                raw_col,
                f"pair_by() cannot group by union field '{raw_col}' directly "
                f"(union '{union_root}' is atomic). {hint}",
            )
        col = union_root or raw_col
        if col in seen_names:
            raise ValueError(f"Duplicate column {col!r} in 'by'")
        seen_names.add(col)
        _validate_pair_key_type(
            col, signals_schema.get_column_type(col, with_subtree=True)
        )
        by_cols.append(col)
    base_schema = SignalSchema(copy.deepcopy(signals_schema.values)).to_partial(
        *by_cols
    )
    by_db_cols = tuple(cast("list[str]", base_schema.db_signals()))

    if not isinstance(value, str):
        raise TypeError(f"value must be a str column name, got {type(value).__name__}")
    if not value.strip():
        raise ValueError("value must be a non-empty column name")
    value_type = signals_schema.get_column_type(value, with_subtree=True)
    val_db_col = signals_schema.to_db_col(value)
    leaves = cast("list[str]", signals_schema.db_signals(name=value))
    if not leaves:
        raise SignalResolvingError([value], "is not found")
    value_cols = tuple(
        (leaf, "" if leaf == val_db_col else leaf[len(val_db_col) :]) for leaf in leaves
    )
    tp = signals_schema.tagged_parent(val_db_col)
    value_tag_expr: tuple[str, str, str | None] | None = None
    if tp is not None and not unwrap_optional(value_type)[1]:
        if ModelStore.is_pydantic(value_type):
            enclosing_tag = (
                f"{ColumnMeta.to_db_name(tp[0])}{DEFAULT_DELIMITER}{TYPE_TAG_FIELD}"
            )
            match_arm = arm_selector(tp[2]) if tp[1].use_slots else None
            value_tag_expr = (enclosing_tag, arm_selector(value_type), match_arm)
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
        *([f"{DEFAULT_DELIMITER}{TYPE_TAG_FIELD}"] if value_tag_expr else []),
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
    return SignalSchema(base_schema.values | pair_fields), SQLPairBy(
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
