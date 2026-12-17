from collections.abc import Mapping, Sequence
from functools import reduce
from operator import and_, or_
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
from sqlalchemy.sql import operators as sa_op
from sqlalchemy.sql.elements import (
    BinaryExpression,
    BooleanClauseList,
    ColumnClause,
    Grouping,
    Null,
    UnaryExpression,
)
from sqlalchemy.sql.visitors import iterate

from datachain.hash_utils import hash_column_elements
from datachain.lib.data_model import unwrap_optional
from datachain.lib.utils import normalize_col_names
from datachain.query.sql_filter import COMPARISONS, conjuncts, literal, plain_column

_NOT = (sa_op.inv, sa_op.is_false, sa_op.is_true)


def filter_type_compatible(col_type: pa.DataType, kind: type) -> bool:
    """Whether an Arrow column type supports pushing predicates of Python `kind`."""
    if isinstance(col_type, pa.BaseExtensionType) or pa.types.is_dictionary(col_type):
        return False
    if kind is int:
        return pa.types.is_integer(col_type) and not pa.types.is_uint64(col_type)
    if kind is str:
        return (
            pa.types.is_string(col_type)
            or pa.types.is_large_string(col_type)
            or pa.types.is_string_view(col_type)
        )
    if kind is bool:
        return pa.types.is_boolean(col_type)
    if kind is bytes:
        return (
            pa.types.is_binary(col_type)
            or pa.types.is_large_binary(col_type)
            or pa.types.is_fixed_size_binary(col_type)
            or pa.types.is_binary_view(col_type)
        )
    return False


def filter_fields(
    schema: pa.Schema,
    output: dict[str, Any],
    reads: Mapping[str, tuple[str, list[str]]] | None = None,
) -> dict[str, tuple[str, type]]:
    """Return the read columns of a basic type, as (raw_name, python_type)."""
    fields: dict[str, tuple[str, type]] = {}
    col_map = (
        {k: v[0] for k, v in reads.items()}
        if reads is not None
        else normalize_col_names(schema.names)
    )
    for name, raw in col_map.items():
        if name not in output:
            continue
        field = schema.field(raw)
        col_type = field.type
        anno, optional = unwrap_optional(output[name])
        if filter_type_compatible(col_type, anno) and (optional or not field.nullable):
            fields[name] = (raw, anno)
    return fields


def _filter_field(
    expr: Any, fields: dict[str, tuple[str, type]]
) -> tuple[str, type] | None:
    return fields.get(expr.name) if plain_column(expr) else None


def _compare(
    col: pc.Expression, op: Any, right: Any, kind: type
) -> pc.Expression | None:
    value = literal(right)
    if op in (sa_op.is_, sa_op.is_not) and isinstance(right, Null):
        return col.is_null() if op is sa_op.is_ else col.is_valid()
    if op in (sa_op.is_, sa_op.is_not) and type(value) is kind is bool:
        return (
            (col.is_valid() & (col == value))
            if op is sa_op.is_
            else (col.is_null() | (col != value))
        )
    try:
        if op in COMPARISONS and type(value) is kind:
            return op(col, value)  # type: ignore[arg-type,return-value]
        if (
            op in (sa_op.in_op, sa_op.not_in_op)
            and value
            and all(type(v) is kind for v in value)
        ):
            # NULL is never a member, so NOT IN keeps it, as ClickHouse does
            isin = col.is_valid() & col.isin(value)
            return isin if op is sa_op.in_op else ~isin
        if op in (sa_op.between_op, sa_op.not_between_op):
            lo, hi = (literal(b) for b in right.clauses)
            if type(lo) is kind and type(hi) is kind:
                between = (col >= lo) & (col <= hi)
                return between if op is sa_op.between_op else ~between
    except OverflowError:
        pass
    return None


def _arrow_predicate(
    expr: Any, fields: dict[str, tuple[str, type]], ref: Any = pc.field
) -> pc.Expression | None:
    """Translate a SQL predicate over `fields` to Arrow, or None if it can't be."""
    while isinstance(expr, Grouping):
        expr = expr.element
    if isinstance(expr, BooleanClauseList) and expr.operator in (and_, or_):
        parts = [_arrow_predicate(c, fields, ref) for c in expr.clauses]
        return (
            None
            if not parts or any(p is None for p in parts)
            else reduce(expr.operator, parts)  # type: ignore[arg-type,return-value]
        )
    if isinstance(expr, UnaryExpression) and expr.operator in _NOT:
        inner = _arrow_predicate(expr.element, fields, ref)
        return (
            None
            if inner is None
            else (inner if expr.operator is sa_op.is_true else ~inner)
        )
    if (field := _filter_field(expr, fields)) is not None and field[1] is bool:
        # a dictionary-encoded bool has no `invert`/`and` kernel; `==` decodes it
        return ref(field[0]) == True  # noqa: E712
    if (
        isinstance(expr, BinaryExpression)
        # e.g. between(..., symmetric=True); "_" keys are SQLAlchemy internals
        and not any(v for k, v in expr.modifiers.items() if not k.startswith("_"))
        and (field := _filter_field(expr.left, fields)) is not None
    ):
        return _compare(ref(field[0]), expr.operator, expr.right, field[1])
    return None


def to_arrow_filter(
    filters: Sequence[Any], fields: dict[str, tuple[str, type]], nested: bool = False
) -> tuple[pc.Expression, tuple[str, ...], str] | None:
    """Translate the pushable conjuncts of `filters` over `fields` (by DB name, as
    (raw_name, python_type)) to an Arrow predicate, the input column names it
    reads, and a hash of the SQL clauses translated. With `nested`, a dotted raw
    name refers to a struct child."""
    ref = (lambda n: pc.field(*n.split("."))) if nested else pc.field
    pushed = [
        (clause, expr)
        for clause in conjuncts(filters)
        if (expr := _arrow_predicate(clause, fields, ref)) is not None
    ]
    if not pushed:
        return None
    clauses, exprs = zip(*pushed, strict=True)
    used = {c.name for e in clauses for c in iterate(e) if isinstance(c, ColumnClause)}
    columns = tuple(raw for n, (raw, _) in fields.items() if n in used)
    return reduce(and_, exprs), columns, hash_column_elements(list(clauses))
