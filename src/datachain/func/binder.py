r"""Unified per-expression schema binder with DAG memoization for ``Func`` and SA.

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

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import sqlalchemy as sa
from sqlalchemy import asc, desc, nulls_first, nulls_last
from sqlalchemy.sql import func as sa_func
from sqlalchemy.sql import operators as sa_operators
from sqlalchemy.sql.elements import (
    AsBoolean,
    BinaryExpression,
    BindParameter,
    BooleanClauseList,
    Case,
    Cast,
    ClauseElement,
    CollationClause,
    ColumnClause,
    ColumnElement,
    ExpressionClauseList,
    FunctionFilter,
    Grouping,
    Label,
    Null,
    Over,
    UnaryExpression,
)
from sqlalchemy.sql.functions import FunctionElement
from sqlalchemy.sql.selectable import Exists, SelectBase
from sqlalchemy.sql.sqltypes import NullType

from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.convert.sql_to_python import sql_to_python
from datachain.lib.data_model import (
    as_optional,
    is_nullable_scalar,
    unwrap_optional,
)
from datachain.lib.schema.graph import (
    ArmGuard,
    SchemaGraph,
    SchemaNode,
    SignalResolvingError,
    ascii_lower,
    extract_col_ref,
    lookup_node,
    resolve_node,
    scalar_column_error,
    type_tag_error,
)
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.schema import (
    Column,
    ColumnMeta,
    column_with_table,
    extract_order_flags,
    rebuild_children,
    unwrap_order_modifiers,
    walk_sa_dag,
)
from datachain.query.schema_sql import node_column
from datachain.sql.sa_compat import (
    is_nonzero_int_divisor,
    is_null_literal,
    is_zero_constant,
    over_frame_can_be_empty,
)
from datachain.sql.types import Float as dc_Float
from datachain.sql.types import Int as dc_Int
from datachain.sql.types import SQLType
from datachain.sql.types import String as dc_String

from .base import Function
from .window import Window, _normalize_window_cols

if TYPE_CHECKING:
    from sqlalchemy import TableClause

    from datachain import DataType
    from datachain.lib.signal_schema import SignalSchema

_NON_NULL_BINARY_OPS = frozenset(
    {
        sa_operators.is_,
        sa_operators.is_not,
        sa_operators.is_distinct_from,
        sa_operators.is_not_distinct_from,
    }
)
_PRESERVED_BINARY_OPS = frozenset(
    {
        sa_operators.in_op,
        sa_operators.not_in_op,
    }
)
_INT_SQL_TYPES = (dc_Int, sa.Integer)
_FLOAT_SQL_TYPES = (dc_Float, sa.Float, sa.Numeric)
_ARITH_OPS = (
    sa_operators.add,
    sa_operators.sub,
    sa_operators.mul,
    sa_operators.truediv,
    sa_operators.mod,
)
_OPERAND_TYPED_FUNCS = frozenset({"least", "greatest", "coalesce", "ifnull", "abs"})
_NULLABLE_WINDOW_FUNCS = frozenset({"lag", "lead", "nth_value"})
_FRAME_NULLABLE_FUNCS = frozenset(
    {"first_value", "last_value", "min", "max", "avg", "sum", "any_value"}
)


def _window_order_col(
    node: Any, modifiers: list[Any], default_desc: bool
) -> ColumnElement[Any]:
    direction_mod, nulls_mod = extract_order_flags(modifiers)
    use_desc = (
        default_desc if direction_mod is None else direction_mod is sa_operators.desc_op
    )
    ordering: ColumnElement[Any] = desc(node) if use_desc else asc(node)
    return (
        nulls_first(ordering)
        if nulls_mod is sa_operators.nulls_first_op
        else nulls_last(ordering)
    )


def _window_leaf_ref(db_name: str, table: "TableClause | None") -> Any:
    if table is None:
        return db_name
    col = Column(db_name)
    col.table = table
    return col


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


def _fn_name(node: Any) -> str:
    return (getattr(node, "name", None) or "").lower()


def _sa_py_type(sa_expr: Any) -> Any:
    et = getattr(sa_expr, "type", None)
    return Any if et is None or isinstance(et, NullType) else sql_to_python(sa_expr)


@dataclass(frozen=True, slots=True)
class BoundExpr:
    """Typed, schema-bound SQLAlchemy expression with nullability."""

    sa_expr: Any
    py_type: Any
    nullable: bool


def _float_sql_type(nullable: bool) -> Any:
    return SQLType.as_nullable(dc_Float) if nullable else dc_Float()


def _widen_int_to_float(sql_type: Any, has_float: bool, nullable: bool) -> Any:
    if has_float and isinstance(sql_type, _INT_SQL_TYPES):
        return _float_sql_type(nullable)
    return sql_type


def promote_to_float(expr: Any, *, nullable: bool) -> Any:
    """Cast or re-type an integer/Decimal expression to Float when mixed with floats."""
    if isinstance(expr, int) and not isinstance(expr, bool):
        return float(expr)
    if not isinstance(expr, ColumnElement) or isinstance(
        expr.type, (dc_Float, sa.Float, NullType)
    ):
        return expr
    if (
        isinstance(expr, BindParameter)
        and expr.callable is None
        and (
            (isinstance(expr.value, int) and not isinstance(expr.value, bool))
            or isinstance(expr.value, Decimal)
        )
    ):
        return sa.literal(float(expr.value), type_=dc_Float())
    return sa.cast(
        expr,
        _float_sql_type(nullable or bool(getattr(expr.type, "dc_nullable", False))),
    )


def _is_coercible_sql_type(sql_type: Any) -> bool:
    if isinstance(sql_type, type):
        return issubclass(sql_type, SQLType)
    if not isinstance(sql_type, SQLType):
        return False
    item_type = getattr(sql_type, "item_type", None)
    return item_type is None or _is_coercible_sql_type(item_type)


def _adapt_concat_op(op: Any, orig_left_type: Any, new_left_type: Any) -> Any:
    if (
        op is sa_operators.concat_op
        and isinstance(orig_left_type, (sa.String, dc_String))
        and not isinstance(new_left_type, (sa.String, dc_String))
    ):
        return sa_operators.add
    return op


def _is_null_bind(node: BindParameter) -> bool:
    return node.callable is None and (
        node.value is None
        or (
            node.expanding
            and isinstance(node.value, (list, tuple, set, frozenset))
            and any(v is None for v in node.value)
        )
    )


def _rebuild_clause_list(
    node: ExpressionClauseList, op: Any, exprs: list[Any], nullable: bool
) -> Any:
    """Rebuild an ``ExpressionClauseList`` with adapted operator/type in ``O(N)``."""
    if len(exprs) == 1:
        return exprs[0]
    if isinstance(node, BooleanClauseList) and op in (
        sa_operators.and_,
        sa_operators.or_,
    ):
        return sa.and_(*exprs) if op is sa_operators.and_ else sa.or_(*exprs)
    if op is sa_operators.and_:
        # Preserve non-boolean AND clause lists (e.g., BETWEEN bounds) verbatim so
        # SQLAlchemy 2.1 never sees ``and_`` applied to numeric/string operand types.
        return ExpressionClauseList(op, *exprs, type_=node.type)
    cur_op, cur_type = op, exprs[0].type
    for e in exprs[1:]:
        res = ColumnClause("_", cur_type).operate(cur_op, ColumnClause("_", e.type))
        cur_op, cur_type = res.operator, res.type
    if cur_op in _ARITH_OPS:
        cur_type = _widen_int_to_float(
            cur_type,
            any(isinstance(e.type, _FLOAT_SQL_TYPES) for e in exprs),
            nullable,
        )
    grouped = (
        e.self_group(against=cur_op) if hasattr(e, "self_group") else e for e in exprs
    )
    return ExpressionClauseList(cur_op, *grouped, type_=cur_type)


def _rebuild_binary(
    node: BinaryExpression, visit: Callable[[Any], tuple[Any, bool]]
) -> tuple[Any, bool]:
    op = node.operator
    le, ln = visit(node.left)
    if op is sa_operators.collate and isinstance(node.right, CollationClause):
        return (le.collate(node.right.collation), ln)
    if op in (sa_operators.between_op, sa_operators.not_between_op):
        rhs = node.right.element if isinstance(node.right, Grouping) else node.right
        if isinstance(rhs, ExpressionClauseList):
            bounds = [visit(c) for c in rhs.clauses]
            out = le.operate(
                op,
                *(e for e, _ in bounds),
                symmetric=bool(node.modifiers.get("symmetric")),
            )
            out.type = sa.Boolean()
            return (out, ln or any(n for _, n in bounds))
    re, rn = visit(node.right)
    if op in _PRESERVED_BINARY_OPS:
        out = rebuild_children(node, lambda sub: le if sub is node.left else re)
        out.type = sa.Boolean()
        return (out, ln or rn)
    op = _adapt_concat_op(op, node.left.type, le.type)
    if op in _NON_NULL_BINARY_OPS:
        nullable = False
    elif op in (sa_operators.mod, sa_operators.floordiv):
        nonzero = is_nonzero_int_divisor(re)
        nullable = ln or rn or not nonzero
        if op is sa_operators.mod and not nonzero:
            re = sa_func.nullif(re, 0, type_=re.type)
    elif op is sa_operators.truediv:
        nullable = ln or rn or is_zero_constant(re)
    else:
        nullable = ln or rn
    mods = {k: v for k, v in node.modifiers.items() if not k.startswith("_")}
    out = le.operate(op, re, **mods)
    if op in _ARITH_OPS:
        out.type = _widen_int_to_float(
            out.type,
            isinstance(le.type, _FLOAT_SQL_TYPES)
            or isinstance(re.type, _FLOAT_SQL_TYPES),
            nullable,
        )
    return (out, nullable)


def _rebuild_case(
    node: Case,
    visit: Callable[[Any], tuple[Any, bool]],
    *,
    case_op: str | None = None,
) -> tuple[Any, bool]:
    whens = [(visit(c)[0], *visit(r)) for c, r in node.whens]
    else_e, else_n = visit(node.else_) if node.else_ is not None else (None, True)
    val_e = visit(node.value)[0] if node.value is not None else None
    nullable = else_n or any(n for _, _, n in whens)
    py_types: set[Any] = set()
    for branch in (
        *(r for _, r, _ in whens),
        *([else_e] if else_e is not None else []),
    ):
        if isinstance(branch.type, NullType):
            continue
        try:
            py_types.add(branch.type.python_type)
        except NotImplementedError:
            py_types.add(object)
    if (
        case_op is not None
        and len(py_types) > 1
        and not (py_types <= {int, float, Decimal})
    ):
        type_names = ", ".join(
            sorted(getattr(t, "__name__", repr(t)) for t in py_types)
        )
        raise ValueError(
            f"{case_op} CASE expression mixes incompatible branch types: {type_names}"
        )
    promote = py_types <= {int, float, Decimal} and (
        Decimal in py_types or py_types == {int, float}
    )
    if promote:
        whens = [(c, promote_to_float(r, nullable=rn), rn) for c, r, rn in whens]
        if else_e is not None:
            else_e = promote_to_float(else_e, nullable=else_n)
    rebuilt = sa.case(*((c, r) for c, r, _ in whens), value=val_e, else_=else_e)
    if promote:
        rebuilt.type = _float_sql_type(nullable)
    return (rebuilt, nullable)


def _over_can_be_null(
    node: Over, elem_n: bool, visit: Callable[[Any], tuple[Any, bool]]
) -> bool:
    if elem_n:
        return True
    inner = node.element
    if not isinstance(inner, FunctionElement):
        return False
    fn_name = _fn_name(inner)
    if fn_name in _NULLABLE_WINDOW_FUNCS:
        clauses = tuple(inner.clauses) if fn_name in ("lag", "lead") else ()
        if len(clauses) >= 2 and is_zero_constant(clauses[1]):
            return False
        return visit(clauses[2])[1] if len(clauses) >= 3 else True
    return fn_name in _FRAME_NULLABLE_FUNCS and over_frame_can_be_empty(node)


def _is_nullable_int_divide_cast(node: Any) -> bool:
    return (
        isinstance(node, Cast)
        and isinstance(node.type, _INT_SQL_TYPES)
        and isinstance(node.clause, FunctionElement)
        and _fn_name(node.clause) == "divide"
        and len(clauses := tuple(node.clause.clauses)) >= 2
        and not is_nonzero_int_divisor(clauses[1])
    )


def _rebuild_sa_node(  # noqa: PLR0911
    node: Any,
    visit: Callable[[Any], tuple[Any, bool]],
    *,
    case_op: str | None = None,
) -> tuple[Any, bool]:
    if isinstance(node, Case):
        return _rebuild_case(node, visit, case_op=case_op)
    if isinstance(node, Label):
        e, n = visit(node.element)
        is_null = n or bool(getattr(node.type, "dc_nullable", False))
        out = node if e is node.element else e.label(node.name)
        if out is not node and node.type is not node.element.type:
            out.type = node.type
        return (out, is_null)
    if isinstance(node, Grouping):
        e, n = visit(node.element)
        return (Grouping(e), n)
    if isinstance(node, Over):
        elem_e, elem_n = visit(node.element)
        return (
            rebuild_children(
                node, lambda sub: elem_e if sub is node.element else visit(sub)[0]
            ),
            _over_can_be_null(node, elem_n, visit),
        )
    if (
        isinstance(node, UnaryExpression)
        and not isinstance(node, AsBoolean)
        and node.operator is not None
    ):
        e, n = visit(node.element)
        return (e.operate(node.operator), n)
    if isinstance(node, BinaryExpression):
        return _rebuild_binary(node, visit)
    if isinstance(node, ExpressionClauseList):
        parts = [visit(c) for c in node.clauses]
        if not parts:
            return (node, False)
        op = _adapt_concat_op(node.operator, node.clauses[0].type, parts[0][0].type)
        any_null = any(n for _, n in parts)
        return (
            _rebuild_clause_list(node, op, [e for e, _ in parts], any_null),
            any_null,
        )
    if isinstance(node, ClauseElement):
        fn_name = _fn_name(node) if isinstance(node, FunctionElement) else ""
        any_nullable = (
            bool(getattr(getattr(node, "type", None), "dc_nullable", False))
            or fn_name == "nullif"
            or (isinstance(node, FunctionFilter) and _fn_name(node.func) != "count")
            or _is_nullable_int_divide_cast(node)
            or (
                isinstance(node, FunctionElement)
                and fn_name == "divide"
                and len(clauses := tuple(node.clauses)) >= 2
                and is_zero_constant(clauses[1])
            )
        )
        has_float = False

        def clone_child(sub: Any) -> Any:
            nonlocal any_nullable, has_float
            e, n = visit(sub)
            any_nullable = any_nullable or n
            if isinstance(getattr(e, "type", None), _FLOAT_SQL_TYPES):
                has_float = True
            return e

        out = rebuild_children(node, clone_child)
        if fn_name in _OPERAND_TYPED_FUNCS:
            out.type = _widen_int_to_float(
                getattr(out, "type", None), has_float, any_nullable
            )
        return (out, any_nullable)
    return (node, False)


class ExprBinder:
    """Per-expression schema binder with explicit DAG memoization.

    Owns memo tables for SQLAlchemy expression binding, ``Func`` type
    inference, logical nullability, and compiled SQLAlchemy columns under one
    ``assumed_present`` guard set (with a lazily cached child binder for window
    scopes where ``assumed_present`` resets to empty).
    """

    __slots__ = (
        "_col_memo",
        "_keep",
        "_null_memo",
        "_sa_memo",
        "_type_memo",
        "_unassumed",
        "assumed_present",
        "case_op",
        "schema",
        "strict",
        "table",
    )

    def __init__(
        self,
        schema: "SignalSchema | None",
        *,
        table: "TableClause | None" = None,
        assumed_present: frozenset[ArmGuard] = frozenset(),
        strict: bool = False,
        case_op: str | None = None,
    ) -> None:
        self.schema = schema
        self.table = table
        self.assumed_present = assumed_present
        self.strict = strict
        self.case_op = case_op
        self._keep: list[Any] = []
        self._sa_memo: dict[int, tuple[Any, bool]] = {}
        self._type_memo: dict[int, Any] = {}
        self._null_memo: dict[int, bool] = {}
        self._col_memo: dict[tuple[int, str | None], Column] = {}
        self._unassumed: ExprBinder | None = None

    def without_assumed(self) -> "ExprBinder":
        """Child binder with empty ``assumed_present`` (for window operands)."""
        if not self.assumed_present:
            return self
        if self._unassumed is None:
            self._unassumed = ExprBinder(
                self.schema,
                table=self.table,
                strict=self.strict,
                case_op=self.case_op,
            )
        return self._unassumed

    def _resolve_window_item(
        self, key: Any, *, expand_model: bool = False
    ) -> tuple[list[Any], list[Any], Any]:
        key, modifiers = unwrap_order_modifiers(key)
        is_col_ref = isinstance(key, str) or (
            isinstance(key, Column) and bool(key.name) and self.schema is not None
        )
        if not is_col_ref:
            py_type: Any = Any
            if self.schema is not None:
                bound = self.without_assumed().bind(key)
                resolved_expr: Any = bound.sa_expr
                py_type = bound.py_type
            elif isinstance(key, Function):
                resolved_expr = self.func_col(key)
            else:
                resolved_expr = key
            while isinstance(resolved_expr, Label):
                resolved_expr = resolved_expr.element
            return [resolved_expr], modifiers, py_type
        if self.schema is None:
            assert isinstance(key, str)
            return (
                [_window_leaf_ref(ColumnMeta.to_db_name(key), self.table)],
                modifiers,
                Any,
            )
        resolved = resolve_node(
            self.schema.graph, key, allow_subtree=True, allow_tagged_root=False
        )
        if resolved.model_cls is not None:
            if expand_model and not modifiers:
                return (
                    [
                        _window_leaf_ref(leaf.db_name, self.table)
                        for leaf in resolved.iter_leaves()
                    ],
                    [],
                    resolved.typ,
                )
            raise DataChainParamsError(
                f"Window specification cannot order by complex object "
                f"column '{resolved.dotted}'; use a scalar leaf field instead."
            )
        ref: Any = (
            node_column(resolved, self.table)
            if modifiers
            else _window_leaf_ref(resolved.db_name, self.table)
        )
        return [ref], modifiers, resolved.typ

    def bind_window(self, window: Window, *, use_frame: bool = True) -> dict[str, Any]:
        """Bind a ``Window`` spec into SQLAlchemy ``over()`` keyword arguments."""
        partition_by = [
            col
            for item in _normalize_window_cols(window.partition_by) or ()
            for col in self._resolve_window_item(item, expand_model=True)[0]
        ]
        order_items = _normalize_window_cols(window.order_by) or ()
        order_by: list[Any] = []
        for idx, item in enumerate(order_items):
            nodes, modifiers, py_type = self._resolve_window_item(item)
            if (
                idx == 0
                and use_frame
                and window.range_ is not None
                and self.schema is not None
            ):
                order_inner, _ = unwrap_optional(py_type)
                if order_inner not in (int, float):
                    raw_key, _ = unwrap_order_modifiers(item)
                    type_name = (
                        "None"
                        if order_inner is Any and is_null_literal(raw_key)
                        else getattr(order_inner, "__name__", str(order_inner))
                    )
                    raise DataChainParamsError(
                        "Window with 'range_' frame requires a numeric (int or float) "
                        f"'order_by' column, got {type_name}"
                    )
            # NULLS LAST so window ordering matches across backends (SQLite
            # orders NULLs first by default, ClickHouse last).
            order_by.append(_window_order_col(nodes[0], modifiers, window.desc))
        over_kwargs: dict[str, Any] = {
            "partition_by": partition_by or None,
            "order_by": order_by or None,
        }
        if use_frame:
            if window.rows is not None:
                over_kwargs["rows"] = window.rows
            if window.range_ is not None:
                over_kwargs["range_"] = window.range_
        return over_kwargs

    def _is_foreign_col(self, col: Column) -> bool:
        return (
            col.table is not None
            and self.table is not None
            and col.table is not self.table
        )

    def lookup_col(
        self, col: str | Column, *, allow_subtree: bool = False
    ) -> SchemaNode | None:
        assert self.schema is not None
        raw, is_bound = extract_col_ref(col)
        if isinstance(col, Column):
            if self._is_foreign_col(col):
                return None
            if is_bound:
                ref = self.schema.graph.by_db.get(col.name)
                if ref is not None and not allow_subtree and not ref.is_leaf:
                    raise scalar_column_error(raw, ref)
                return ref
        return resolve_node(self.schema.graph, col, allow_subtree=allow_subtree)

    def bind_col(self, col: str | Column) -> Column:
        """Bind a schema column reference (raises if missing or non-leaf)."""
        node = self.lookup_col(col, allow_subtree=False)
        if node is not None:
            return node_column(node, table=self.table)
        assert isinstance(col, Column)
        return col if self._is_foreign_col(col) else column_with_table(col, self.table)

    def _bind_sa_column(self, col: Column) -> tuple[Any, bool]:
        assert self.schema is not None
        nullable = bool(getattr(col.type, "dc_nullable", False))
        if self._is_foreign_col(col):
            return (col, nullable)
        raw, is_bound = extract_col_ref(col)
        if is_bound:
            ref = self.schema.graph.by_db.get(col.name)
            if ref is None:
                return (column_with_table(col, self.table), nullable)
            if not ref.is_leaf:
                raise scalar_column_error(raw, ref)
        elif (ref := _resolve_col_ref(self.schema.graph, col)) is None:
            if self.strict:
                resolve_node(self.schema.graph, col, allow_subtree=False)
            return (col, nullable)
        return (
            node_column(ref, table=self.table),
            ref.can_be_null(self.assumed_present),
        )

    def _bind_param(self, node: BindParameter) -> tuple[Any, bool]:
        if isinstance(node.value, Function):
            return (self.func_col(node.value), self.can_be_null(node.value))
        if isinstance(node.value, (float, Decimal)) and isinstance(
            node.type, _INT_SQL_TYPES
        ):
            node = sa.bindparam(
                node.key,
                node.value,
                type_=dc_Float(),
                unique=node.unique,
                expanding=node.expanding,
                literal_execute=node.literal_execute,
            )
        return (node, _is_null_bind(node))

    def _bind_sa_pair(self, expr: Any) -> tuple[Any, bool]:
        assert self.schema is not None
        self._keep.append(expr)

        def _leaf(node: Any) -> tuple[Any, bool] | None:
            if isinstance(node, Over) and self.assumed_present:
                return self.without_assumed()._bind_sa_pair(node)
            if isinstance(node, BindParameter):
                return self._bind_param(node)
            if isinstance(node, Column):
                return self._bind_sa_column(node)
            if (
                self.strict
                and isinstance(node, ColumnClause)
                and not node.is_literal
                and node.table is None
            ):
                assert self.schema is not None
                ref = resolve_node(
                    self.schema.graph, node.name, allow_dunder=True, allow_subtree=True
                )
                if not ref.is_leaf:
                    raise scalar_column_error(node.name, ref)
                return (
                    node_column(ref, table=self.table),
                    ref.can_be_null(self.assumed_present),
                )
            if isinstance(node, (Null, SelectBase, Exists)) or not isinstance(
                node, ClauseElement
            ):
                return (node, isinstance(node, Null))
            return None

        return walk_sa_dag(
            expr,
            leaf=_leaf,
            combine=lambda node, visit: _rebuild_sa_node(
                node, visit, case_op=self.case_op
            ),
            cache=self._sa_memo,
        )

    def bind_sa_expr(self, expr: Any) -> Any:
        """Bind a SQLAlchemy expression to this schema and return its SA node."""
        return self._bind_sa_pair(expr)[0]

    def _memo(self, cache: dict[Any, Any], key: Any, fn: Function, compute: Any) -> Any:
        if (cached := cache.get(key)) is None:
            self._keep.append(fn)
            cached = compute()
            cache[key] = cached
        return cached

    def func_type(self, fn: Function) -> "DataType":
        return self._memo(
            self._type_memo, id(fn), fn, lambda: fn._infer_result_type(self)
        )

    def _func_can_be_null(self, fn: Function) -> bool:
        return self._memo(self._null_memo, id(fn), fn, lambda: fn._can_be_null(self))

    def func_is_nullable(
        self, fn: Function, col_type: "DataType | None" = None
    ) -> bool:
        if fn._nullable is False:
            return False
        if col_type is None:
            if self.schema is not None:
                col_type = self.func_type(fn)
            elif (col_type := fn.result_type) is None:
                return fn._can_be_null(self)
        fn._validate_nullable(self, col_type)
        inner, is_opt = unwrap_optional(col_type)
        return is_nullable_scalar(inner) and (is_opt or self._func_can_be_null(fn))

    def func_col(self, fn: Function, label: str | None = None) -> Column:
        return self._memo(
            self._col_memo, (id(fn), label), fn, lambda: fn._build_column(self, label)
        )

    def type_of(self, col: Any) -> "DataType":
        if isinstance(col, Function):
            return self.func_type(col)
        if self.schema is None:
            raise DataChainColumnError(
                str(col), "A dataset context is required to infer column type"
            )
        if isinstance(col, (str, Column)):
            node = self.lookup_col(col, allow_subtree=False)
            if node is None:
                assert isinstance(col, Column)
                return sql_to_python(col)
            inner, is_opt = unwrap_optional(node.typ)
            if (
                not is_opt
                and not is_nullable_scalar(inner)
                and node.can_be_null(self.assumed_present)
            ):
                return inner | None  # type: ignore[return-value]
            return node.typ
        if isinstance(col, ColumnElement):
            return _sa_py_type(self._bind_sa_pair(col)[0])
        raise DataChainColumnError(
            str(col), "Unsupported value type to infer column type"
        )

    def can_be_null(self, col: Any) -> bool:
        if self.schema is None:
            return False
        if isinstance(col, Function):
            if col._nullable is False:
                return False
            return (
                self._func_can_be_null(col) or unwrap_optional(self.func_type(col))[1]
            )
        if isinstance(col, (str, Column)):
            node = self.lookup_col(col, allow_subtree=True)
            if node is None:
                assert isinstance(col, Column)
                return bool(getattr(col.type, "dc_nullable", False))
            return node.can_be_null(self.assumed_present)
        return self._bind_sa_pair(col)[1]

    def bind(
        self, expr: Any, *, label: str | None = None, coerce: bool = False
    ) -> BoundExpr:
        """Bind a ``Func`` or ``ColumnExpr`` into a ``BoundExpr``."""
        if isinstance(expr, Function):
            sa_expr: Any = self.func_col(expr, label=label)
            py_type: Any = self.func_type(expr)
            nullable = self.can_be_null(expr)
        else:
            sa_expr, nullable = self._bind_sa_pair(expr)
            py_type = _sa_py_type(sa_expr)
            needs_null_sql = (
                nullable
                and py_type is not Any
                and is_nullable_scalar(unwrap_optional(py_type)[0])
            )
            sql_type: Any = getattr(sa_expr, "type", None)
            if (coerce or (label is not None and needs_null_sql)) and not isinstance(
                sql_type, SQLType
            ):
                try:
                    sql_type = python_to_sql(py_type)
                except TypeError:
                    sql_type = None
            if coerce and _is_coercible_sql_type(sql_type):
                sa_expr = sa.type_coerce(
                    sa_expr,
                    SQLType.as_nullable(sql_type) if needs_null_sql else sql_type,
                )
            if label is not None:
                sa_expr = sa_expr.label(label)
                if needs_null_sql and sql_type is not None:
                    sa_expr.type = SQLType.as_nullable(sql_type)
        return BoundExpr(
            sa_expr=sa_expr,
            py_type=py_type if py_type is Any else as_optional(py_type, nullable),
            nullable=nullable,
        )


def bind_expr(
    schema: "SignalSchema",
    expr: Any,
    *,
    label: str | None = None,
    table: Any = None,
    assumed_present: frozenset[ArmGuard] = frozenset(),
    coerce: bool = False,
    strict: bool = False,
    case_op: str | None = None,
) -> BoundExpr:
    """Bind a ``Func`` or SQLAlchemy ``ColumnExpr`` against ``schema``."""
    return ExprBinder(
        schema,
        table=table,
        assumed_present=assumed_present,
        strict=strict,
        case_op=case_op,
    ).bind(expr, label=label, coerce=coerce)
