"""Per-expression schema binder with DAG memoization for ``Func`` and SQLAlchemy."""

import inspect
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from sqlalchemy import type_coerce
from sqlalchemy.sql.elements import BindParameter, ColumnClause, ColumnElement, Over

from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.convert.sql_to_python import sql_to_python
from datachain.lib.data_model import (
    as_optional,
    is_nullable_scalar,
    unwrap_optional,
)
from datachain.lib.schema.expr import BoundExpr, bind_sa_expr
from datachain.lib.schema.graph import ArmGuard, SchemaNode
from datachain.lib.schema.resolver import extract_col_ref, resolve_node
from datachain.lib.utils import DataChainColumnError
from datachain.query.schema import Column
from datachain.sql.types import SQLType

from .base import Function
from .func import Func

if TYPE_CHECKING:
    from sqlalchemy import TableClause

    from datachain import DataType
    from datachain.lib.signal_schema import SignalSchema


def _is_coercible_sql_type(sql_type: Any) -> bool:
    if inspect.isclass(sql_type):
        return issubclass(sql_type, SQLType)
    if not isinstance(sql_type, SQLType):
        return False
    item_type = getattr(sql_type, "item_type", None)
    return item_type is None or _is_coercible_sql_type(item_type)


class ExprBinder:
    """Per-expression schema binder with explicit DAG memoization.

    Owns memo tables for SQLAlchemy expression binding, ``Func`` type
    inference, logical nullability, and compiled SQLAlchemy columns under one
    ``assumed_present`` guard set (with a lazily cached child binder for window
    scopes where ``assumed_present`` resets to empty).
    """

    __slots__ = (
        "_col_memo",
        "_null_memo",
        "_sa_memo",
        "_type_memo",
        "_unassumed",
        "assumed_present",
        "on_unbound",
        "schema",
        "table",
    )

    def __init__(
        self,
        schema: "SignalSchema | None",
        *,
        table: "TableClause | None" = None,
        assumed_present: frozenset[ArmGuard] = frozenset(),
        on_unbound: Callable[[ColumnClause], Any] | None = None,
    ) -> None:
        self.schema = schema
        self.table = table
        self.assumed_present = assumed_present
        self.on_unbound = on_unbound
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
                self.schema, table=self.table, on_unbound=self.on_unbound
            )
        return self._unassumed

    def _replace_func_param(self, node: Any) -> tuple[Any, bool] | None:
        if isinstance(node, Over) and self.assumed_present:
            b = self.without_assumed().bind_sa(node)
            return (b.sa_expr, b.nullable)
        if isinstance(node, BindParameter) and isinstance(node.value, Function):
            fn = node.value
            if isinstance(fn, Func):
                col = self.func_col(fn)
                return (col, self._func_can_be_null(fn))
            col = fn.get_column(self.schema, table=self.table)
            return (col, bool(getattr(col.type, "dc_nullable", False)))
        return None

    def bind_sa(self, expr: Any) -> BoundExpr:
        assert self.schema is not None
        return bind_sa_expr(
            expr,
            self.schema.graph,
            table=self.table,
            assumed_present=self.assumed_present,
            replace=self._replace_func_param,
            on_unbound=self.on_unbound,
            memo=self._sa_memo,
        )

    def func_type(self, fn: Func) -> "DataType":
        fid = id(fn)
        if (cached := self._type_memo.get(fid)) is None:
            cached = fn._infer_result_type(self)
            self._type_memo[fid] = cached
        return cached

    def _func_can_be_null(self, fn: Func) -> bool:
        fid = id(fn)
        if (cached := self._null_memo.get(fid)) is None:
            cached = fn._can_be_null(self)
            self._null_memo[fid] = cached
        return cached

    def func_is_nullable(self, fn: Func, col_type: "DataType | None" = None) -> bool:
        if fn._nullable is False:
            return False
        if col_type is None:
            col_type = self.func_type(fn) if self.schema is not None else fn.result_type
            if col_type is None:
                return False
        fn._validate_nullable(self, col_type)
        inner, is_opt = unwrap_optional(col_type)
        return is_nullable_scalar(inner) and (is_opt or self._func_can_be_null(fn))

    def func_col(self, fn: Func, label: str | None = None) -> Column:
        key = (id(fn), label)
        if (cached := self._col_memo.get(key)) is None:
            cached = fn._build_column(self, label)
            self._col_memo[key] = cached
        return cached

    def _lookup_col(
        self, col: str | Column, *, allow_subtree: bool
    ) -> SchemaNode | None:
        assert self.schema is not None
        if isinstance(col, Column) and extract_col_ref(col)[1]:
            if (
                col.table is not None
                and self.table is not None
                and col.table is not self.table
            ):
                return None
            return self.schema.graph.by_db.get(col.name)
        return resolve_node(self.schema.graph, col, allow_subtree=allow_subtree)

    def type_of(self, col: Any) -> "DataType":
        if isinstance(col, Func):
            return self.func_type(col)
        if self.schema is None:
            raise DataChainColumnError(
                str(col), "A dataset context is required to infer column type"
            )
        if isinstance(col, (str, Column)):
            node = self._lookup_col(col, allow_subtree=False)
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
            return self.bind_sa(col).py_type
        raise DataChainColumnError(
            str(col), "Unsupported value type to infer column type"
        )

    def can_be_null(self, col: Any) -> bool:
        if self.schema is None:
            return False
        if isinstance(col, Func):
            if col._nullable is False:
                return False
            return (
                self._func_can_be_null(col) or unwrap_optional(self.func_type(col))[1]
            )
        if isinstance(col, (str, Column)):
            node = self._lookup_col(col, allow_subtree=True)
            if node is None:
                assert isinstance(col, Column)
                return bool(getattr(col.type, "dc_nullable", False))
            return node.can_be_null(self.assumed_present)
        return self.bind_sa(col).nullable

    def bind(
        self, expr: Any, *, label: str | None = None, coerce: bool = False
    ) -> BoundExpr:
        """Bind a ``Func``, ``Function``, or ``ColumnExpr`` into a ``BoundExpr``
        whose ``py_type`` and ``nullable`` preserve logical optionality."""
        if isinstance(expr, Func):
            sa_expr = self.func_col(expr, label=label)
            py_type = self.func_type(expr)
            logical_nullable = (
                False
                if expr._nullable is False
                else (self._func_can_be_null(expr) or unwrap_optional(py_type)[1])
            )
            return BoundExpr(
                sa_expr=sa_expr,
                py_type=as_optional(py_type, logical_nullable),
                nullable=logical_nullable,
            )
        if isinstance(expr, Function):
            sa_expr = expr.get_column(self.schema, label=label, table=self.table)
            nullable = bool(getattr(sa_expr.type, "dc_nullable", False))
            py_type = sql_to_python(sa_expr)
            return BoundExpr(
                sa_expr=sa_expr,
                py_type=as_optional(py_type, nullable),
                nullable=nullable,
            )
        bound = self.bind_sa(expr)
        res_expr: Any = bound.sa_expr
        if coerce:
            sql_type: Any = res_expr.type
            if not isinstance(sql_type, SQLType):
                try:
                    sql_type = python_to_sql(bound.py_type)
                except TypeError:
                    sql_type = None
            if _is_coercible_sql_type(sql_type):
                if bound.nullable and is_nullable_scalar(
                    unwrap_optional(bound.py_type)[0]
                ):
                    sql_type = SQLType.as_nullable(sql_type)
                res_expr = type_coerce(res_expr, sql_type)
        if label is not None:
            res_expr = res_expr.label(label)
            if (
                bound.nullable
                and bound.py_type is not Any
                and is_nullable_scalar(unwrap_optional(bound.py_type)[0])
            ):
                res_expr.type = SQLType.as_nullable(python_to_sql(bound.py_type))
        return BoundExpr(
            sa_expr=res_expr,
            py_type=as_optional(bound.py_type, bound.nullable),
            nullable=bound.nullable,
        )
