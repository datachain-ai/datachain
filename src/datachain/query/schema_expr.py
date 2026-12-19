r"""Attach schema types and nullability to SQLAlchemy ``C(...)`` expressions.

Invariants:
- Leave unknown ``Column`` nodes untouched (reading their ``dc_nullable`` flag)
  so synthetic/external columns continue to work.
- Return ``py_type=Any`` for ``None`` / ``NullType`` so callers decide how to
  handle untyped expressions.
"""

from dataclasses import dataclass
from typing import Any

from sqlalchemy import String as sa_String
from sqlalchemy import and_, or_
from sqlalchemy import cast as sa_cast
from sqlalchemy.sql import operators as sa_operators
from sqlalchemy.sql.elements import (
    AsBoolean,
    BinaryExpression,
    BooleanClauseList,
    Cast,
    ColumnElement,
    Grouping,
    Label,
    UnaryExpression,
)
from sqlalchemy.sql.sqltypes import NullType
from sqlalchemy.sql.visitors import iterate, replacement_traverse

from datachain.lib.convert.sql_to_python import sql_to_python
from datachain.lib.schema.graph import (
    SchemaGraph,
    SchemaNode,
    SignalResolvingError,
    ascii_lower,
    extract_col_ref,
    lookup_node,
    scalar_column_error,
    type_tag_error,
)
from datachain.query.schema import Column, column_with_table
from datachain.query.schema_sql import node_column
from datachain.sql.types import String as dc_String


@dataclass(frozen=True, slots=True)
class BoundExpr:
    """Typed, schema-bound SQLAlchemy expression with nullability."""

    sa_expr: Any
    py_type: Any
    nullable: bool


def _resolve_col_ref(graph: SchemaGraph, col: Any) -> SchemaNode | None:
    """Resolve a ``C(...)`` expression node; returns ``None`` if unknown."""
    raw, _ = extract_col_ref(col)
    node = lookup_node(graph, col)
    if node is None:
        if "." in raw:
            head = raw.partition(".")[0]
            if (root := graph.roots.get(head)) is not None and root.is_leaf:
                raise SignalResolvingError(raw.split("."), "is not found")
        if (hit := graph.by_db_lower.get(ascii_lower(col.name))) is None:
            return None
        if not hit.is_type_tag:
            if "." in raw or len(hit.path) > 1:
                raise SignalResolvingError(
                    raw.split(".") if "." in raw else [raw], "is not found"
                )
            return None
        node = hit
    if node.is_type_tag:
        raise type_tag_error(raw)
    if node.is_leaf:
        return node
    raise scalar_column_error(raw, node)


def _bind_column(
    node: Column,
    graph: SchemaGraph,
    table: Any,
) -> tuple[Any, bool]:
    raw, is_bound = extract_col_ref(node)
    if is_bound:
        if node.table is not None and table is not None and node.table is not table:
            return (node, bool(getattr(node.type, "dc_nullable", False)))
        ref = graph.by_db.get(node.name)
        if ref is not None:
            if not ref.is_leaf:
                raise scalar_column_error(raw, ref)
            return (node_column(ref, table=table), ref.can_be_null())
        return (
            column_with_table(node, table),
            bool(getattr(node.type, "dc_nullable", False)),
        )
    if (ref_node := _resolve_col_ref(graph, node)) is not None:
        return (node_column(ref_node, table=table), ref_node.can_be_null())
    return (node, bool(getattr(node.type, "dc_nullable", False)))


def bind_expr(
    expr: Any,
    graph: SchemaGraph,
    *,
    table: Any = None,
) -> BoundExpr:
    """Bind column references, propagate SQL types, and compute nullability."""

    def visit(node: Any) -> tuple[Any, bool]:  # noqa: PLR0911
        if isinstance(node, Column):
            return _bind_column(node, graph, table)
        if isinstance(node, Label):
            elt_e, elt_n = visit(node.element)
            return (elt_e.label(node.name), elt_n)
        if isinstance(node, Grouping):
            elt_e, elt_n = visit(node.element)
            return (Grouping(elt_e), elt_n)
        if isinstance(node, BinaryExpression):
            if node.operator in (
                sa_operators.between_op,
                sa_operators.not_between_op,
            ) and hasattr(node.right, "clauses"):
                left_e, left_n = visit(node.left)
                clauses = [visit(c) for c in node.right.clauses]
                out = left_e.operate(
                    node.operator,
                    *[c for c, _ in clauses],
                    symmetric=bool(node.modifiers.get("symmetric")),
                )
                return (out, left_n or any(n for _, n in clauses))
            left_e, left_n = visit(node.left)
            right_e, right_n = visit(node.right)
            op = (
                sa_operators.add
                if (
                    node.operator is sa_operators.concat_op
                    and isinstance(node.left.type, (sa_String, dc_String))
                    and not isinstance(left_e.type, (sa_String, dc_String))
                )
                else node.operator
            )
            return (left_e.operate(op, right_e), left_n or right_n)
        if isinstance(node, BooleanClauseList):
            parts = [visit(c) for c in node.clauses]
            joiner = or_ if node.operator is sa_operators.or_ else and_
            return (joiner(*(e for e, _ in parts)), any(n for _, n in parts))
        if isinstance(node, UnaryExpression) and node.operator is not None:
            elt_e, elt_n = visit(node.element)
            out = (
                AsBoolean(elt_e, node.operator, node.negate)
                if isinstance(node, AsBoolean)
                else elt_e.operate(node.operator)
            )
            return (out, elt_n)
        if isinstance(node, Cast):
            clause_e, clause_n = visit(node.clause)
            return (sa_cast(clause_e, node.typeclause.type), clause_n)
        if isinstance(node, ColumnElement) and any(
            isinstance(n, Column) for n in iterate(node)
        ):
            any_nullable = False

            def _replace(sub: Any, **_kw: Any) -> Any:
                nonlocal any_nullable
                if isinstance(sub, Column):
                    rep, is_n = visit(sub)
                    any_nullable = any_nullable or is_n
                    return rep if rep is not sub else None
                return None

            rebuilt = replacement_traverse(  # type: ignore[call-overload]
                node, {}, _replace
            )
            return (rebuilt, any_nullable)
        return (node, False)

    sa_expr, nullable = visit(expr)
    expr_type = getattr(sa_expr, "type", None)
    py_type: Any = (
        Any
        if (expr_type is None or isinstance(expr_type, NullType))
        else sql_to_python(sa_expr)
    )
    return BoundExpr(sa_expr=sa_expr, py_type=py_type, nullable=nullable)
