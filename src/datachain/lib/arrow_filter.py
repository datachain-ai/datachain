from collections.abc import Sequence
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

from datachain.hash_utils import hash_column_elements
from datachain.lib.data_model import unwrap_optional
from datachain.lib.utils import normalize_col_names
from datachain.query.schema import iter_expr_nodes
from datachain.query.sql_filter import COMPARISONS, conjuncts, literal, plain_column

_NOT = (sa_op.inv, sa_op.is_false, sa_op.is_true)


def _filter_fields(
    schema: pa.Schema, output: dict[str, Any]
) -> dict[str, tuple[str, type]]:
    """Return the read columns of a basic type, as (raw_name, python_type)."""
    fields: dict[str, tuple[str, type]] = {}
    for name, raw in normalize_col_names(schema.names).items():
        if name not in output:
            continue
        field = schema.field(raw)
        col_type = field.type
        anno, optional = unwrap_optional(output[name])
        if (
            not isinstance(col_type, pa.BaseExtensionType)
            and anno in (int, str, bool, bytes)
            and (optional or not field.nullable)
            and not pa.types.is_null(col_type)
            and not pa.types.is_uint64(col_type)
            # pyarrow < 26 wrongly skips row groups with nulls in a dictionary column
            and not pa.types.is_dictionary(col_type)
        ):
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
    expr: Any,
    fields: dict[str, tuple[str, type]],
    _memo: dict[int, pc.Expression | None] | None = None,
) -> pc.Expression | None:
    """Translate a SQL predicate over `fields` to Arrow, or None if it can't be."""
    memo = _memo if _memo is not None else {}
    expr_id = id(expr)
    if expr_id in memo:
        return memo[expr_id]

    res: pc.Expression | None = None
    cur = expr
    while isinstance(cur, Grouping):
        cur = cur.element
    if isinstance(cur, BooleanClauseList) and cur.operator in (and_, or_):
        parts = [_arrow_predicate(c, fields, memo) for c in cur.clauses]
        if parts and not any(p is None for p in parts):
            res = reduce(cur.operator, parts)  # type: ignore[arg-type,return-value]
    elif isinstance(cur, UnaryExpression) and cur.operator in _NOT:
        inner = _arrow_predicate(cur.element, fields, memo)
        if inner is not None:
            res = inner if cur.operator is sa_op.is_true else ~inner
    elif (field := _filter_field(cur, fields)) is not None and field[1] is bool:
        # a dictionary-encoded bool has no `invert`/`and` kernel; `==` decodes it
        res = pc.field(field[0]) == True  # noqa: E712
    elif (
        isinstance(cur, BinaryExpression)
        # e.g. between(..., symmetric=True); "_" keys are SQLAlchemy internals
        and not any(v for k, v in cur.modifiers.items() if not k.startswith("_"))
        and (field := _filter_field(cur.left, fields)) is not None
    ):
        res = _compare(pc.field(field[0]), cur.operator, cur.right, field[1])
    memo[expr_id] = res
    return res


def to_arrow_filter(
    filters: Sequence[Any], schema: pa.Schema, output: dict[str, Any]
) -> tuple[pc.Expression, tuple[str, ...], str] | None:
    """Translate the pushable conjuncts of `filters` to an Arrow predicate, the
    input column names it reads, and a hash of the SQL clauses translated."""
    fields = _filter_fields(schema, output)
    memo: dict[int, pc.Expression | None] = {}
    pushed = [
        (clause, expr)
        for clause in conjuncts(filters)
        if (expr := _arrow_predicate(clause, fields, memo)) is not None
    ]
    if not pushed:
        return None
    clauses, exprs = zip(*pushed, strict=True)
    used = {
        c.name
        for e in clauses
        for c in iter_expr_nodes(e)
        if isinstance(c, ColumnClause)
    }
    columns = tuple(raw for n, (raw, _) in fields.items() if n in used)
    return reduce(and_, exprs), columns, hash_column_elements(list(clauses))
