from collections.abc import Callable, Iterable, Iterator
from functools import reduce
from typing import Any, TypeAlias

import sqlalchemy as sa
from sqlalchemy import Float, Integer
from sqlalchemy.sql import coercions, elements, operators, roles
from sqlalchemy.sql.elements import (
    BinaryExpression,
    BooleanClauseList,
    ColumnElement,
    Grouping,
    UnaryExpression,
)
from sqlalchemy.sql.functions import Function as SAFunction
from sqlalchemy.sql.sqltypes import NullType
from sqlalchemy.sql.visitors import replacement_traverse

DEFAULT_DELIMITER = "__"


def _make_dag_binary(left: Any, right: Any, op: Any, *, reverse: bool = False) -> Any:
    coerced = coercions.expect(roles.BinaryElementRole, right, expr=left, operator=op)
    lhs, rhs = (coerced, left) if reverse else (left, coerced)
    op, result_type = lhs.comparator._adapt_expression(op, rhs.comparator)
    return _DagBinary(
        lhs.self_group(against=op),
        rhs.self_group(against=op),
        op,
        type_=result_type,
    )


def _make_dag_bool(op: Any, left: Any, right: Any) -> Any:
    # Keep binary BooleanClauseList nodes so shared DAGs stay O(|DAG|) instead of
    # flattening `_flattened_operator_clauses` into O(2^depth) tuples.
    clauses = (
        coercions.expect(roles.WhereHavingRole, left).self_group(against=op),
        coercions.expect(roles.WhereHavingRole, right).self_group(against=op),
    )
    return _DagBoolList._construct_raw(op, clauses)


class _DagMixin(ColumnElement):
    """Mixin preventing associative flattening on SQLAlchemy DAG expressions."""

    __slots__ = ()

    def operate(self, op: Any, *other: Any, **kwargs: Any) -> Any:
        if op in (operators.add, operators.mul) and len(other) == 1 and not kwargs:
            return _make_dag_binary(self, other[0], op)
        if op in (operators.and_, operators.or_) and len(other) == 1 and not kwargs:
            return _make_dag_bool(op, self, other[0])
        return _wrap_dag(super().operate(op, *other, **kwargs))

    def reverse_operate(self, op: Any, other: Any, **kwargs: Any) -> Any:
        if op in (operators.add, operators.mul) and not kwargs:
            return _make_dag_binary(self, other, op, reverse=True)
        if op in (operators.and_, operators.or_) and not kwargs:
            return _make_dag_bool(op, other, self)
        return _wrap_dag(super().reverse_operate(op, other, **kwargs))

    def self_group(self, against: Any = None) -> Any:
        grouped = super().self_group(against=against)
        return _wrap_dag(grouped) if grouped is not self else self


class _DagBinary(_DagMixin, BinaryExpression):
    pass


class _DagUnary(_DagMixin, UnaryExpression):
    pass


class _DagBoolList(_DagMixin, BooleanClauseList):
    pass


class _DagGrouping(_DagMixin, Grouping):
    pass


class _DagFunction(_DagMixin, SAFunction):
    pass


class _DagAsBoolean(_DagMixin, elements.AsBoolean):
    pass


class _DagCast(_DagMixin, sa.Cast):
    pass


_DAG_WRAPPERS: dict[type, Any] = {
    BinaryExpression: lambda n: _DagBinary(
        n.left,
        n.right,
        n.operator,
        type_=n.type,
        negate=n.negate,
        modifiers=n.modifiers,
    ),
    UnaryExpression: lambda n: _DagUnary(
        n.element,
        operator=n.operator,
        modifier=n.modifier,
        type_=n.type,
    ),
    BooleanClauseList: lambda n: _DagBoolList._construct_raw(n.operator, n.clauses),
    Grouping: lambda n: _DagGrouping(n.element),
    elements.AsBoolean: lambda n: _DagAsBoolean(n.element, n.operator, n.negate),
    sa.Cast: lambda n: _DagCast(n.clause, n.typeclause.type),
    SAFunction: lambda n: _DagFunction(
        n.name, *n.clauses, type_=n.type, packagenames=n.packagenames
    ),
}


def _wrap_dag(node: Any) -> Any:
    wrapper = _DAG_WRAPPERS.get(type(node))
    return wrapper(node) if wrapper is not None else node


class ColumnMeta(type):
    @staticmethod
    def to_db_name(name: str) -> str:
        return name.replace(".", DEFAULT_DELIMITER)

    def __getattr__(cls, name: str):
        return cls(ColumnMeta.to_db_name(name))

    @staticmethod
    def is_nested(name: str) -> bool:
        return DEFAULT_DELIMITER in name


class Column(_DagMixin, sa.ColumnClause, metaclass=ColumnMeta):
    inherit_cache: bool | None = True

    def __init__(self, text, type_=None, is_literal=False, _selectable=None):
        """Dataset column."""
        self.signal_name = text
        self.name = ColumnMeta.to_db_name(text)
        super().__init__(
            self.name, type_=type_, is_literal=is_literal, _selectable=_selectable
        )

    def _clone(self, detect_subquery_cols=False, **kw):
        c = super()._clone(detect_subquery_cols=detect_subquery_cols, **kw)
        if hasattr(self, "signal_name"):
            c.signal_name = self.signal_name
        return c

    def __getattr__(self, name: str):
        if name == "negation_clause":
            raise AttributeError(name)
        return Column(f"{self.signal_name}.{name}")

    def __truediv__(self, other):
        return _DagFunction("divide", self, other, type_=Float())

    def __rtruediv__(self, other):
        return _DagFunction("divide", other, self, type_=Float())

    def __floordiv__(self, other):
        return _DagCast(_DagFunction("divide", self, other, type_=Float()), Integer())

    def __rfloordiv__(self, other):
        return _DagCast(_DagFunction("divide", other, self, type_=Float()), Integer())

    def glob(self, glob_str):
        """Search for matches using glob pattern matching."""
        return _wrap_dag(self.op("GLOB", is_comparison=True)(glob_str))

    def regexp(self, regexp_str):
        """Search for matches using regexp pattern matching."""
        return _wrap_dag(self.op("REGEXP", is_comparison=True)(regexp_str))


C = Column

ColumnExpr: TypeAlias = sa.ColumnElement


def merge_root_mapping(
    used_roots: set[str],
    right_roots: Iterable[str],
    rname: str,
    should_rename: Callable[[str], bool] | None = None,
    conflict: Callable[[str, str], bool] | None = None,
) -> dict[str, str]:
    """Compute collision-free target names for right-side signal or column roots."""
    right_root_set = set(right_roots)
    mapping: dict[str, str] = {}
    for root in right_roots:
        target = root
        if root in used_roots or (should_rename is not None and should_rename(root)):
            base = rname if root in rname else rname + root
            target = base
            suffix = 0
            while (
                target in used_roots
                or target in right_root_set
                or (conflict is not None and conflict(root, target))
            ):
                suffix += 1
                target = f"{base}_{suffix}"
        mapping[root] = target
        used_roots.add(target)
    return mapping


def remap_right_column_names(
    left_names: Iterable[str], right_names: Iterable[str], rname: str
) -> dict[str, str]:
    """Fallback right->renamed column mapping when no SignalSchema plan exists."""
    paths = [name.partition(DEFAULT_DELIMITER) for name in right_names]
    used = {name.partition(DEFAULT_DELIMITER)[0] for name in left_names}
    roots = list(dict.fromkeys(root for root, _, _ in paths))
    root_map = merge_root_mapping(used, roots, rname)
    return {root + sep + tail: root_map[root] + sep + tail for root, sep, tail in paths}


def iter_expr_nodes(expr: Any) -> Iterator[Any]:
    """Yield each distinct node in an expression DAG once in pre-order."""
    if expr is None:
        return
    seen: set[int] = set()
    stack = [expr]
    while stack:
        node = stack.pop()
        node_id = id(node)
        if node_id in seen:
            continue
        seen.add(node_id)
        yield node
        get_children = getattr(node, "get_children", None)
        if get_children is not None:
            stack.extend(reversed(tuple(get_children())))


def _rebuild_unary(node: UnaryExpression, element: Any) -> Any:
    if isinstance(node, elements.AsBoolean):
        return _DagAsBoolean(element, node.operator, node.negate)
    return element.operate(node.operator)


def _rebuild_clause_list(
    node: BooleanClauseList | elements.ExpressionClauseList,
    replace_col: Callable[..., Any],
    memo: dict[int, Any],
) -> Any:
    clauses = [rebuild_expr(c, replace_col, memo) for c in node.clauses]
    if not isinstance(node, BooleanClauseList):
        return reduce(lambda a, b: a.operate(node.operator, b), clauses)
    if len(clauses) >= 2:
        return reduce(lambda a, b: _make_dag_bool(node.operator, a, b), clauses)
    if clauses:
        return clauses[0]
    return BooleanClauseList._construct_raw(node.operator)


def _rebuild_binary(
    node: BinaryExpression,
    replace_col: Callable[..., Any],
    memo: dict[int, Any],
) -> Any:
    if node.operator in (
        operators.between_op,
        operators.not_between_op,
    ) and hasattr(node.right, "clauses"):
        return rebuild_expr(node.left, replace_col, memo).operate(
            node.operator,
            *[rebuild_expr(c, replace_col, memo) for c in node.right.clauses],
            symmetric=bool(node.modifiers.get("symmetric")),
        )
    return rebuild_expr(node.left, replace_col, memo).operate(
        node.operator, rebuild_expr(node.right, replace_col, memo)
    )


def _rebuild_func_or_case(
    node: Any,
    replace_col: Callable[..., Any],
    memo: dict[int, Any],
) -> Any:
    if isinstance(node, elements.Case):
        whens = [
            (
                rebuild_expr(cond, replace_col, memo),
                rebuild_expr(val, replace_col, memo),
            )
            for cond, val in node.whens
        ]
        value = (
            None if node.value is None else rebuild_expr(node.value, replace_col, memo)
        )
        else_ = (
            None if node.else_ is None else rebuild_expr(node.else_, replace_col, memo)
        )
        return sa.case(*whens, value=value, else_=else_)
    args = [rebuild_expr(c, replace_col, memo) for c in node.clauses]
    if type(node) in (SAFunction, _DagFunction):
        return _DagFunction(
            node.name, *args, type_=node.type, packagenames=node.packagenames
        )
    if all(a is c for a, c in zip(args, node.clauses, strict=True)):
        return node
    res = type(node)(*args)
    if not isinstance(node.type, NullType) and isinstance(res.type, NullType):
        res.type = node.type
    return res


def rebuild_expr(
    node: Any,
    replace_col: Callable[..., Any],
    memo: dict[int, Any] | None = None,
) -> Any:
    """Rebuild ``node`` via ``replace_col`` in O(|DAG|) while keeping DAG nodes."""
    if memo is None:
        memo = {}
    node_id = id(node)
    if node_id in memo:
        return memo[node_id]
    res: Any
    if isinstance(node, Column):
        replaced = replace_col(node)
        res = node if replaced is None else replaced
    elif isinstance(node, elements.Label):
        res = rebuild_expr(node.element, replace_col, memo).label(node.name)
    elif isinstance(node, Grouping):
        res = _DagGrouping(rebuild_expr(node.element, replace_col, memo))
    elif isinstance(node, BinaryExpression):
        res = _rebuild_binary(node, replace_col, memo)
    elif isinstance(node, (BooleanClauseList, elements.ExpressionClauseList)):
        res = _rebuild_clause_list(node, replace_col, memo)
    elif isinstance(node, UnaryExpression) and node.operator is not None:
        res = _rebuild_unary(node, rebuild_expr(node.element, replace_col, memo))
    elif isinstance(node, sa.Cast):
        res = _DagCast(
            rebuild_expr(node.clause, replace_col, memo), node.typeclause.type
        )
    elif isinstance(node, elements.TypeCoerce):
        res = sa.type_coerce(rebuild_expr(node.clause, replace_col, memo), node.type)
    elif isinstance(node, (elements.Case, SAFunction)):
        res = _rebuild_func_or_case(node, replace_col, memo)
    elif any(isinstance(n, Column) for n in iter_expr_nodes(node)):
        res = replacement_traverse(node, {}, replace_col)
    else:
        res = node
    memo[node_id] = res
    return res


def expr_is_nullable(
    expr: ColumnExpr,
    is_col_nullable: Callable[[Column], bool] | None = None,
    *,
    memo: dict[int, bool] | None = None,
) -> bool:
    """Whether ``expr`` can evaluate to SQL NULL, walking the DAG in O(|DAG|)."""
    if memo is None:
        memo = {}

    def _walk(node: Any) -> bool:
        node_id = id(node)
        if (cached := memo.get(node_id)) is not None:
            return cached
        res = False
        if isinstance(node, Column):
            res = (
                is_col_nullable(node)
                if is_col_nullable is not None
                else bool(getattr(node.type, "dc_nullable", False))
            )
        elif isinstance(node, (elements.Label, Grouping)):
            res = _walk(node.element)
        elif isinstance(node, (sa.Cast, elements.TypeCoerce)):
            res = _walk(node.clause)
        elif isinstance(node, UnaryExpression):
            res = _walk(node.element)
        elif isinstance(node, BinaryExpression):
            if node.operator in (operators.is_, operators.is_not) and isinstance(
                node.right, (elements.Null, elements.True_, elements.False_)
            ):
                res = False
            else:
                res = _walk(node.left) or _walk(node.right)
        elif isinstance(
            node,
            (
                BooleanClauseList,
                elements.ExpressionClauseList,
                elements.ClauseList,
                SAFunction,
            ),
        ):
            res = any(_walk(c) for c in node.clauses)
        elif isinstance(node, elements.Case):
            res = (
                node.else_ is None
                or _walk(node.else_)
                or any(_walk(val) for _, val in node.whens)
            )
        else:
            res = any(isinstance(n, Column) and _walk(n) for n in iter_expr_nodes(node))
        memo[node_id] = res
        return res

    return _walk(expr)
