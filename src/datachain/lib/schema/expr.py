from dataclasses import dataclass
from typing import Any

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
from sqlalchemy.sql.visitors import replacement_traverse

from datachain.lib.convert.sql_to_python import sql_to_python
from datachain.query.schema import Column, iter_expr_nodes

from .graph import ArmGuard, SchemaGraph, SchemaNode
from .resolver import resolve_col_ref


@dataclass(frozen=True, slots=True)
class BoundExpr:
    """Typed, schema-bound SQLAlchemy expression with nullability and references."""

    sa_expr: Any
    py_type: Any
    nullable: bool
    refs: tuple[SchemaNode, ...]


def bind_expr(
    expr: Any,
    graph: SchemaGraph,
    *,
    table: Any = None,
    assumed_present: frozenset[ArmGuard] = frozenset(),
    memo: dict[int, tuple[Any, bool]] | None = None,
) -> BoundExpr:
    """Bind column references, propagate SQL types, and compute nullability in one
    memoized pass over ``expr``."""
    cache = {} if memo is None else memo
    refs: list[SchemaNode] = []

    def visit(node: Any) -> tuple[Any, bool]:
        nid = id(node)
        if (cached := cache.get(nid)) is not None:
            return cached

        res: tuple[Any, bool]
        if isinstance(node, Column):
            ref_node = resolve_col_ref(graph, node)
            if ref_node is not None:
                typed = Column(ref_node.dotted, ref_node.sql_type())
                typed.table = table
                refs.append(ref_node)
                res = (typed, ref_node.is_nullable(assumed_present))
            else:
                res = (node, bool(getattr(node.type, "dc_nullable", False)))
        elif isinstance(node, Label):
            elt_e, elt_n = visit(node.element)
            res = (elt_e.label(node.name), elt_n)
        elif isinstance(node, Grouping):
            elt_e, elt_n = visit(node.element)
            res = (Grouping(elt_e), elt_n)
        elif isinstance(node, BinaryExpression):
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
                res = (out, left_n or any(n for _, n in clauses))
            else:
                left_e, left_n = visit(node.left)
                right_e, right_n = visit(node.right)
                res = (left_e.operate(node.operator, right_e), left_n or right_n)
        elif isinstance(node, BooleanClauseList):
            parts = [visit(c) for c in node.clauses]
            joiner = or_ if node.operator is sa_operators.or_ else and_
            res = (joiner(*(e for e, _ in parts)), any(n for _, n in parts))
        elif isinstance(node, UnaryExpression) and node.operator is not None:
            elt_e, elt_n = visit(node.element)
            out = (
                AsBoolean(elt_e, node.operator, node.negate)
                if isinstance(node, AsBoolean)
                else elt_e.operate(node.operator)
            )
            res = (out, elt_n)
        elif isinstance(node, Cast):
            clause_e, clause_n = visit(node.clause)
            res = (sa_cast(clause_e, node.typeclause.type), clause_n)
        elif isinstance(node, ColumnElement) and any(
            isinstance(n, Column) for n in iter_expr_nodes(node)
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
            res = (rebuilt, any_nullable)
        else:
            res = (node, False)

        cache[nid] = res
        return res

    sa_expr, nullable = visit(expr)
    expr_type = getattr(sa_expr, "type", None)
    py_type: Any = (
        Any
        if (expr_type is None or isinstance(expr_type, NullType))
        else sql_to_python(sa_expr)
    )
    return BoundExpr(
        sa_expr=sa_expr,
        py_type=py_type,
        nullable=nullable,
        refs=tuple(refs),
    )
