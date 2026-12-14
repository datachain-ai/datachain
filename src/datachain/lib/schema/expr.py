from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sqlalchemy.sql import operators as sa_operators
from sqlalchemy.sql.elements import (
    AsBoolean,
    BinaryExpression,
    BooleanClauseList,
    ColumnElement,
    ExpressionClauseList,
    Grouping,
    Label,
    UnaryExpression,
)
from sqlalchemy.sql.selectable import SelectBase
from sqlalchemy.sql.sqltypes import NullType

from datachain.lib.convert.sql_to_python import sql_to_python
from datachain.query.schema import (
    _ASSOC_BINARY_OPS,
    _BOOL_OPS,
    Column,
    _make_dag_binary,
    _make_dag_bool,
    _wrap_dag,
)

from .graph import ArmGuard, SchemaGraph, SchemaNode
from .resolver import resolve_col_ref


@dataclass(frozen=True, slots=True)
class BoundExpr:
    """Typed, schema-bound SQLAlchemy expression with nullability and references."""

    sa_expr: Any
    py_type: Any
    nullable: bool
    refs: tuple[SchemaNode, ...]


def _rebuild_binary(
    node: BinaryExpression, visit: Callable[..., tuple[Any, bool]]
) -> tuple[Any, bool]:
    op = node.operator
    if op in (
        sa_operators.between_op,
        sa_operators.not_between_op,
    ) and hasattr(node.right, "clauses"):
        le, ln = visit(node.left)
        parts = [visit(c) for c in node.right.clauses]
        out = le.operate(
            op,
            *(c for c, _ in parts),
            symmetric=bool(node.modifiers.get("symmetric")),
        )
        return (_wrap_dag(out), ln or any(n for _, n in parts))
    le, ln = visit(node.left)
    re, rn = visit(node.right)
    if op in _BOOL_OPS:
        out = _make_dag_bool(op, le, re)
    elif op in _ASSOC_BINARY_OPS:
        out = _make_dag_binary(le, re, op)
    else:
        out = _wrap_dag(le.operate(op, re))
    nullable = False if op in (sa_operators.is_, sa_operators.is_not) else (ln or rn)
    return (out, nullable)


def _rebuild_node(
    node: Any, visit: Callable[..., tuple[Any, bool]]
) -> tuple[Any, bool]:
    res: tuple[Any, bool] = (node, False)
    if isinstance(node, SelectBase):
        pass
    elif isinstance(node, Label):
        e, n = visit(node.element)
        res = (_wrap_dag(e.label(node.name)), n)
    elif isinstance(node, Grouping):
        e, n = visit(node.element)
        res = (_wrap_dag(Grouping(e)), n)
    elif isinstance(node, UnaryExpression) and node.operator is not None:
        e, n = visit(node.element)
        out = (
            AsBoolean(e, node.operator, node.negate)
            if isinstance(node, AsBoolean)
            else e.operate(node.operator)
        )
        res = (_wrap_dag(out), n)
    elif isinstance(node, BinaryExpression):
        res = _rebuild_binary(node, visit)
    elif isinstance(node, BooleanClauseList):
        parts = [visit(c) for c in node.clauses]
        res = (
            _make_dag_bool(node.operator, *(e for e, _ in parts)),
            any(n for _, n in parts),
        )
    elif isinstance(node, ExpressionClauseList):
        parts = [visit(c) for c in node.clauses]
        op = node.operator
        if op in _ASSOC_BINARY_OPS and parts:
            cur = parts[0][0]
            for e, _ in parts[1:]:
                cur = _make_dag_binary(cur, e, op)
            res = (cur, any(n for _, n in parts))
        else:
            res = (
                _wrap_dag(ExpressionClauseList(op, *(e for e, _ in parts))),
                any(n for _, n in parts),
            )
    elif isinstance(node, ColumnElement):
        any_nullable = False

        def clone_child(sub: Any, **kw: Any) -> Any:
            nonlocal any_nullable
            e, n = visit(sub, **kw)
            any_nullable = any_nullable or n
            return e

        cloned = node._clone()
        cloned._copy_internals(clone=clone_child)
        res = (_wrap_dag(cloned), any_nullable)
    return res


def _map_sa_dag(
    expr: Any,
    leaf_fn: Callable[[Any], tuple[Any, bool] | None],
    *,
    memo: dict[int, tuple[Any, bool]] | None = None,
) -> tuple[Any, bool]:
    """Single memoized pass over a SQLAlchemy AST DAG, keeping DAG wrappers binary."""
    cache = {} if memo is None else memo

    def visit(node: Any, **_kw: Any) -> tuple[Any, bool]:
        nid = id(node)
        if (cached := cache.get(nid)) is not None:
            return cached
        res = (
            override
            if (override := leaf_fn(node)) is not None
            else _rebuild_node(node, visit)
        )
        cache[nid] = res
        return res

    return visit(expr)


def map_sa_expr(
    expr: Any,
    transform: Callable[[Any], Any | None],
    *,
    memo: dict[int, tuple[Any, bool]] | None = None,
) -> Any:
    """Rebuild ``expr`` in one memoized pass, applying ``transform`` top-down."""
    return _map_sa_dag(
        expr,
        lambda node: (rep, False) if (rep := transform(node)) is not None else None,
        memo=memo,
    )[0]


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
    refs: list[SchemaNode] = []

    def _bind_leaf(node: Any) -> tuple[Any, bool] | None:
        if not isinstance(node, Column):
            return None
        ref_node = resolve_col_ref(graph, node)
        if ref_node is not None:
            typed = Column(ref_node.dotted, ref_node.sql_type())
            typed.table = table
            refs.append(ref_node)
            return (typed, ref_node.is_nullable(assumed_present))
        return (node, bool(getattr(node.type, "dc_nullable", False)))

    sa_expr, nullable = _map_sa_dag(expr, _bind_leaf, memo=memo)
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
