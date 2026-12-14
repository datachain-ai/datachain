from collections.abc import Iterator
from typing import Any, TypeAlias

import sqlalchemy as sa
from sqlalchemy import Float, Integer, cast
from sqlalchemy.sql import coercions, roles
from sqlalchemy.sql import func as sa_func
from sqlalchemy.sql import operators as sa_operators
from sqlalchemy.sql.elements import (
    AsBoolean,
    BinaryExpression,
    BooleanClauseList,
    Case,
    Cast,
    ExpressionClauseList,
    Grouping,
    Label,
    UnaryExpression,
)
from sqlalchemy.sql.functions import Function as SAFunction

DEFAULT_DELIMITER = "__"
_BOOL_OPS = (sa_operators.and_, sa_operators.or_)
_ASSOC_BINARY_OPS = (sa_operators.add, sa_operators.mul)


def _wrap_dag(node: Any) -> Any:
    sub = _DAG_SUBS.get(type(node))
    if sub is not None:
        node.__class__ = sub
    return node


def _make_dag_bool(op: Any, *clauses: Any) -> Any:
    coerced = [_wrap_dag(coercions.expect(roles.WhereHavingRole, c)) for c in clauses]
    cur = coerced[0] if coerced else BooleanClauseList._construct_raw(op, [])
    for nxt in coerced[1:]:
        cur = _DAG_SUBS[BooleanClauseList]._construct_raw(
            op, [cur.self_group(op), nxt.self_group(op)]
        )
    return cur


def _make_dag_binary(left: Any, right: Any, op: Any) -> Any:
    le = _wrap_dag(coercions.expect(roles.ExpressionElementRole, left))
    re = _wrap_dag(coercions.expect(roles.ExpressionElementRole, right))
    probe = sa.column("_l", le.type).operate(op, sa.column("_r", re.type))
    return _wrap_dag(
        BinaryExpression(
            le.self_group(probe.operator),
            re.self_group(probe.operator),
            probe.operator,
            type_=probe.type,
        )
    )


def _dag_methods(base: Any) -> dict[str, Any]:
    return {
        "operate": lambda s, op, *o, **kw: (
            _make_dag_bool(op, s, o[0])
            if len(o) == 1 and not kw and op in _BOOL_OPS
            else (
                _make_dag_binary(s, o[0], op)
                if len(o) == 1 and not kw and op in _ASSOC_BINARY_OPS
                else _wrap_dag(base.operate(s, op, *o, **kw))
            )
        ),
        "reverse_operate": lambda s, op, o, **kw: (
            _make_dag_binary(o, s, op)
            if not kw and op in _ASSOC_BINARY_OPS
            else _wrap_dag(base.reverse_operate(s, op, o, **kw))
        ),
        "self_group": lambda s, against=None: _wrap_dag(
            base.self_group(s, against=against)
        ),
    }


_DAG_SUBS: dict[type, Any] = {
    b: type(
        f"_Dag{b.__name__}",
        (b,),
        {"__slots__": (), "inherit_cache": True, **_dag_methods(b)},
    )
    for b in (
        AsBoolean,
        BinaryExpression,
        BooleanClauseList,
        Case,
        Cast,
        ExpressionClauseList,
        Grouping,
        Label,
        SAFunction,
        UnaryExpression,
    )
}
_COL_DAG = _dag_methods(sa.ColumnClause)


class ColumnMeta(type):
    @staticmethod
    def to_db_name(name: str) -> str:
        return name.replace(".", DEFAULT_DELIMITER)

    def __getattr__(cls, name: str):
        return cls(name)

    @staticmethod
    def is_nested(name: str) -> bool:
        return DEFAULT_DELIMITER in name


class Column(sa.ColumnClause, metaclass=ColumnMeta):
    inherit_cache: bool | None = True
    operate = _COL_DAG["operate"]
    reverse_operate = _COL_DAG["reverse_operate"]
    self_group = _COL_DAG["self_group"]

    def __init__(self, text, type_=None, is_literal=False, _selectable=None):
        """Dataset column."""
        self.signal_name = text
        self.name = ColumnMeta.to_db_name(text)
        super().__init__(
            self.name, type_=type_, is_literal=is_literal, _selectable=_selectable
        )

    def __getattr__(self, name: str):
        if name == "negation_clause":
            raise AttributeError(name)
        return Column(f"{self.signal_name}.{name}")

    def __truediv__(self, other):
        return _wrap_dag(sa_func.divide(self, other, type_=Float))

    def __rtruediv__(self, other):
        return _wrap_dag(sa_func.divide(other, self, type_=Float))

    def __floordiv__(self, other):
        return _wrap_dag(cast(sa_func.divide(self, other), Integer))

    def __rfloordiv__(self, other):
        return _wrap_dag(cast(sa_func.divide(other, self), Integer))

    def glob(self, glob_str):
        """Search for matches using glob pattern matching."""
        return _wrap_dag(self.op("GLOB", is_comparison=True)(glob_str))

    def regexp(self, regexp_str):
        """Search for matches using regexp pattern matching."""
        return _wrap_dag(self.op("REGEXP", is_comparison=True)(regexp_str))


C = Column

ColumnExpr: TypeAlias = sa.ColumnElement


def iter_expr_nodes(expr: Any) -> Iterator[Any]:
    """Yield each distinct node in an expression DAG once in pre-order."""
    if expr is None:
        return
    seen: set[int] = set()
    stack = [expr]
    while stack:
        node = stack.pop()
        nid = id(node)
        if nid in seen:
            continue
        seen.add(nid)
        yield node
        get_children = getattr(node, "get_children", None)
        if get_children is not None:
            stack.extend(reversed(tuple(get_children())))
