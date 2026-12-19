r"""Attach schema types and nullability to SQLAlchemy ``C(...)`` expressions.

Invariants:
- Keep ``id(node)`` memoization on every branch so binding shared expression
  DAGs stays ``O(|DAG|)`` without exhausting Python's recursion limit, and
  rebuild flat ``ExpressionClauseList`` nodes in one linear pass.
- Leave unknown ``Column`` nodes untouched (reading their ``dc_nullable`` flag)
  so synthetic/external columns continue to work.
- Return ``py_type=Any, nullable=True`` for SQL ``NULL`` and ``None`` bind
  parameters so conditional and required-field checks never treat literal
  ``NULL`` as non-nullable.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sqlalchemy import Boolean as sa_Boolean
from sqlalchemy import String as sa_String
from sqlalchemy import and_ as sa_and
from sqlalchemy import case as sa_case
from sqlalchemy import collate as sa_collate
from sqlalchemy import or_ as sa_or
from sqlalchemy.sql import operators as sa_operators
from sqlalchemy.sql.elements import (
    AsBoolean,
    BinaryExpression,
    BindParameter,
    BooleanClauseList,
    Case,
    ClauseElement,
    CollationClause,
    ColumnClause,
    ExpressionClauseList,
    Grouping,
    Label,
    Null,
    Over,
    UnaryExpression,
)
from sqlalchemy.sql.functions import FunctionElement
from sqlalchemy.sql.selectable import Exists, SelectBase
from sqlalchemy.sql.sqltypes import NullType
from sqlalchemy.sql.visitors import cloned_traverse

from datachain.lib.convert.sql_to_python import sql_to_python
from datachain.query.schema import Column, column_with_table
from datachain.sql.types import String as dc_String

from .graph import ArmGuard, SchemaGraph
from .resolver import extract_col_ref, resolve_col_ref, scalar_column_error

_NON_NULL_BINARY_OPS = frozenset(
    {
        sa_operators.is_,
        sa_operators.is_not,
        sa_operators.is_distinct_from,
        sa_operators.is_not_distinct_from,
    }
)


@dataclass(frozen=True, slots=True)
class BoundExpr:
    """Typed, schema-bound SQLAlchemy expression with nullability."""

    sa_expr: Any
    py_type: Any
    nullable: bool


def _const_val(expr: Any) -> Any:
    return (
        expr.value
        if isinstance(expr, BindParameter) and expr.callable is None
        else expr
    )


def is_nonzero_int_divisor(expr: Any) -> bool:
    """True when ``expr`` is a finite constant whose integer part is nonzero."""
    val = _const_val(expr)
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(val)
        and int(val) != 0
    )


def is_zero_constant(expr: Any) -> bool:
    """True when ``expr`` is a numeric (or ``False``) zero constant."""
    val = _const_val(expr)
    return isinstance(val, (int, float)) and val == 0


def _is_string_type(sql_type: Any) -> bool:
    return isinstance(sql_type, (sa_String, dc_String))


def _adapt_concat_op(op: Any, orig_left_type: Any, new_left_type: Any) -> Any:
    if (
        op is sa_operators.concat_op
        and _is_string_type(orig_left_type)
        and not _is_string_type(new_left_type)
    ):
        return sa_operators.add
    return op


def _rebuild_children(node: ClauseElement, replace_child: Callable[[Any], Any]) -> Any:
    return cloned_traverse(
        node,
        {"replace": lambda el: None if el is node else replace_child(el)},
        {},
    )


def _bind_column(
    node: Column,
    graph: SchemaGraph,
    table: Any,
    assumed_present: frozenset[ArmGuard],
    on_unbound: Callable[[ColumnClause], Any] | None = None,
) -> tuple[Any, bool]:
    raw, is_bound = extract_col_ref(node)
    if is_bound:
        if node.table is not None and table is not None and node.table is not table:
            return (node, bool(getattr(node.type, "dc_nullable", False)))
        ref = graph.by_db.get(node.name)
        if ref is not None:
            if not ref.is_leaf:
                raise scalar_column_error(raw, ref)
            return (ref.column(table=table), ref.can_be_null(assumed_present))
        return (
            column_with_table(node, table),
            bool(getattr(node.type, "dc_nullable", False)),
        )
    if (ref_node := resolve_col_ref(graph, node)) is not None:
        return (ref_node.column(table=table), ref_node.can_be_null(assumed_present))
    if on_unbound is not None:
        on_unbound(node)
    return (node, bool(getattr(node.type, "dc_nullable", False)))


def map_sa_expr(
    expr: Any,
    transform: Callable[[Any], Any | None],
    *,
    memo: dict[int, Any] | None = None,
) -> Any:
    """Clone ``expr`` iteratively with memoization, applying ``transform`` top-down."""
    cache = {} if memo is None else memo
    stack: list[tuple[Any, bool]] = [(expr, False)]
    while stack:
        node, expanded = stack.pop()
        nid = id(node)
        if nid in cache:
            continue
        if not expanded:
            if (rep := transform(node)) is not None:
                cache[nid] = rep
            elif isinstance(node, (SelectBase, Exists)) or not isinstance(
                node, ClauseElement
            ):
                cache[nid] = node
            else:
                stack.append((node, True))
                stack.extend((child, False) for child in node.get_children())
        else:
            cache[nid] = _rebuild_children(
                node,
                lambda sub: (
                    cache[id(sub)]
                    if id(sub) in cache
                    else map_sa_expr(sub, transform, memo=cache)
                ),
            )
    return cache[id(expr)]


def bind_to_subquery(expr: Any, sub: Any) -> Any:
    """Bind non-literal ``ColumnClause`` references in ``expr`` to ``sub.c``."""

    def _bind(el: Any) -> Any | None:
        if (
            isinstance(el, ColumnClause)
            and not el.is_literal
            and el.table is not sub
            and el.name in sub.c
        ):
            return sub.c[el.name]
        return None

    return map_sa_expr(expr, _bind)


def _rebuild_clause_list(op: Any, exprs: list[Any]) -> Any:
    """Rebuild an ``ExpressionClauseList`` with adapted operator/type in ``O(N)``."""
    if len(exprs) == 1:
        return exprs[0]
    cur_op, cur_type = op, exprs[0].type
    step_cache: dict[tuple[Any, type, type], tuple[Any, Any]] = {}
    for e in exprs[1:]:
        key = (cur_op, type(cur_type), type(e.type))
        if (cached := step_cache.get(key)) is not None:
            cur_op, cur_type = cached
        else:
            res = ColumnClause("_", cur_type).operate(cur_op, ColumnClause("_", e.type))
            cur_op, cur_type = res.operator, res.type
            step_cache[key] = (cur_op, cur_type)
    grouped = (
        e.self_group(against=cur_op) if hasattr(e, "self_group") else e for e in exprs
    )
    return ExpressionClauseList(cur_op, *grouped, type_=cur_type)


def _rebuild_case(
    node: Case, visit: Callable[..., tuple[Any, bool]]
) -> tuple[Any, bool]:
    whens = [(visit(c)[0], *visit(r)) for c, r in node.whens]
    else_e, else_n = visit(node.else_) if node.else_ is not None else (None, True)
    val_e = visit(node.value)[0] if node.value is not None else None
    return (
        sa_case(*((c, r) for c, r, _ in whens), value=val_e, else_=else_e),
        else_n or any(n for _, _, n in whens),
    )


def _rebuild_binary(
    node: BinaryExpression, visit: Callable[..., tuple[Any, bool]]
) -> tuple[Any, bool]:
    op = node.operator
    mods = {k: v for k, v in node.modifiers.items() if not k.startswith("_")}
    le, ln = visit(node.left)
    if op in (
        sa_operators.between_op,
        sa_operators.not_between_op,
    ) and hasattr(node.right, "clauses"):
        parts = [visit(c) for c in node.right.clauses]
        out = le.between(*(c for c, _ in parts), **mods)
        if op is sa_operators.not_between_op:
            out = ~out
        out.type = sa_Boolean()
        return (out, ln or any(n for _, n in parts))
    if op is sa_operators.collate and isinstance(node.right, CollationClause):
        return (sa_collate(le, node.right.collation), ln)
    re, rn = visit(node.right)
    if op in (sa_operators.in_op, sa_operators.not_in_op):
        return (
            _rebuild_children(node, lambda sub: le if sub is node.left else re),
            ln or rn,
        )
    op = _adapt_concat_op(op, node.left.type, le.type)
    if op in _NON_NULL_BINARY_OPS:
        nullable = False
    elif op in (sa_operators.mod, sa_operators.floordiv):
        nullable = ln or rn or not is_nonzero_int_divisor(re)
    elif op is sa_operators.truediv:
        nullable = ln or rn or is_zero_constant(re)
    else:
        nullable = ln or rn
    return (le.operate(op, re, **mods), nullable)


def _is_null_bind(node: BindParameter) -> bool:
    return node.callable is None and (
        node.value is None
        or (
            node.expanding
            and isinstance(node.value, (list, tuple, set, frozenset))
            and any(v is None for v in node.value)
        )
    )


def _rebuild_label(
    node: Label, visit: Callable[..., tuple[Any, bool]]
) -> tuple[Any, bool]:
    e, n = visit(node.element)
    is_null = n or bool(getattr(node.type, "dc_nullable", False))
    if e is node.element:
        return (node, is_null)
    out = e.label(node.name)
    if node.type is not node.element.type:
        out.type = node.type
    return (out, is_null)


def _rebuild_node(  # noqa: PLR0911
    node: Any,
    visit: Callable[..., tuple[Any, bool]],
    on_unbound: Callable[[ColumnClause], Any] | None = None,
) -> tuple[Any, bool]:
    if isinstance(node, Case):
        return _rebuild_case(node, visit)
    if isinstance(node, Label):
        return _rebuild_label(node, visit)
    if isinstance(node, Grouping):
        e, n = visit(node.element)
        return (Grouping(e), n)
    if isinstance(node, Over):
        elem_e, elem_n = visit(node.element)
        return (
            _rebuild_children(
                node,
                lambda sub: elem_e if sub is node.element else visit(sub)[0],
            ),
            elem_n,
        )
    if isinstance(node, UnaryExpression) and node.operator is not None:
        e, n = visit(node.element)
        out = (
            AsBoolean(e, node.operator, node.negate)
            if isinstance(node, AsBoolean)
            else e.operate(node.operator)
        )
        return (out, n)
    if isinstance(node, BinaryExpression):
        return _rebuild_binary(node, visit)
    if isinstance(node, BooleanClauseList):
        parts = [visit(c) for c in node.clauses]
        if not parts:
            return (node, False)
        comb = sa_and if node.operator is sa_operators.and_ else sa_or
        return (comb(*(e for e, _ in parts)), any(n for _, n in parts))
    if isinstance(node, ExpressionClauseList):
        parts = [visit(c) for c in node.clauses]
        if not parts:
            return (node, False)
        op = _adapt_concat_op(node.operator, node.clauses[0].type, parts[0][0].type)
        return (
            _rebuild_clause_list(op, [e for e, _ in parts]),
            any(n for _, n in parts),
        )
    if isinstance(node, ClauseElement):
        if (
            on_unbound is not None
            and isinstance(node, ColumnClause)
            and not node.is_literal
            and node.table is None
        ):
            on_unbound(node)
        fn_name = (
            (getattr(node, "name", None) or "").lower()
            if isinstance(node, FunctionElement)
            else ""
        )
        any_nullable = fn_name == "nullif" or (
            fn_name == "divide"
            and isinstance(node, FunctionElement)
            and len(clauses := tuple(node.clauses)) >= 2
            and is_zero_constant(clauses[1])
        )

        def clone_child(sub: Any) -> Any:
            nonlocal any_nullable
            e, n = visit(sub)
            any_nullable = any_nullable or n
            return e

        return (_rebuild_children(node, clone_child), any_nullable)
    return (node, False)


def _bind_iter(
    root: Any,
    graph: SchemaGraph,
    table: Any,
    assumed_present: frozenset[ArmGuard],
    replace: Callable[[Any], tuple[Any, bool] | None] | None,
    on_unbound: Callable[[ColumnClause], Any] | None,
    cache: dict[int, tuple[Any, bool]],
) -> tuple[Any, bool]:
    stack: list[tuple[Any, bool]] = [(root, False)]
    while stack:
        node, expanded = stack.pop()
        nid = id(node)
        if nid in cache:
            continue
        if not expanded:
            if replace is not None and (rep := replace(node)) is not None:
                cache[nid] = rep
            elif isinstance(node, Column):
                cache[nid] = _bind_column(
                    node, graph, table, assumed_present, on_unbound
                )
            elif isinstance(node, (SelectBase, Exists)):
                cache[nid] = (node, False)
            elif isinstance(node, Null):
                cache[nid] = (node, True)
            elif isinstance(node, BindParameter):
                cache[nid] = (node, _is_null_bind(node))
            elif not isinstance(node, ClauseElement):
                cache[nid] = (node, False)
            else:
                stack.append((node, True))
                stack.extend((child, False) for child in node.get_children())
        else:
            cache[nid] = _rebuild_node(
                node,
                lambda sub: (
                    cache[id(sub)]
                    if id(sub) in cache
                    else _bind_iter(
                        sub,
                        graph,
                        table,
                        assumed_present,
                        replace,
                        on_unbound,
                        cache,
                    )
                ),
                on_unbound,
            )
    return cache[id(root)]


def bind_sa_expr(
    expr: Any,
    graph: SchemaGraph,
    *,
    table: Any = None,
    assumed_present: frozenset[ArmGuard] = frozenset(),
    replace: Callable[[Any], tuple[Any, bool] | None] | None = None,
    on_unbound: Callable[[ColumnClause], Any] | None = None,
    memo: dict[int, tuple[Any, bool]] | None = None,
) -> BoundExpr:
    """Bind column references, propagate SQL types, and compute nullability in one
    memoized iterative pass over ``expr``."""
    cache = {} if memo is None else memo
    sa_expr, nullable = _bind_iter(
        expr, graph, table, assumed_present, replace, on_unbound, cache
    )
    expr_type = getattr(sa_expr, "type", None)
    py_type: Any = (
        Any
        if (expr_type is None or isinstance(expr_type, NullType))
        else sql_to_python(sa_expr)
    )
    return BoundExpr(sa_expr=sa_expr, py_type=py_type, nullable=nullable)


bind_expr = bind_sa_expr
