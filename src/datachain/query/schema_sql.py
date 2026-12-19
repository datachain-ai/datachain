"""Single ADT-to-SQL lowering bridge for compiled ``SchemaGraph`` nodes.

Every SQLAlchemy expression derived from ``SchemaNode``, ``ArmGuard``,
``PromotedTag``, or ``KeyPresence`` lives here so ``datachain.lib.schema``
remains pure Python and higher-level operations never touch discriminators or
guard SQL directly.
"""

from collections.abc import Sequence
from inspect import isclass
from typing import TYPE_CHECKING, Any, cast

import sqlalchemy as sa

from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.data_model import resolve_added_columns_origin
from datachain.lib.schema.graph import (
    ArmGuard,
    KeyPresence,
    PromotedTag,
    SchemaGraph,
    SchemaNode,
    SignalSchemaError,
    lookup_node,
)
from datachain.lib.signal_schema import SignalSchema
from datachain.query.schema import Column, bind_column
from datachain.sql.types import SQLType, String

if TYPE_CHECKING:
    from datachain.lib.data_model import DataType


def _col_ref(name: str, cols: Any) -> Any:
    return (
        bind_column(name)
        if cols is None
        else (cols(name) if callable(cols) else cols[name])
    )


def node_sql_type(node: SchemaNode) -> Any:
    """Physical SQL type for a leaf ``SchemaNode`` with nullability applied."""
    sql_t = python_to_sql(node.typ)
    return SQLType.as_nullable(sql_t) if node.is_nullable() else sql_t


def node_column(node: SchemaNode, table: Any = None) -> Column:
    """Bound SQLAlchemy ``Column`` for a leaf ``SchemaNode``."""
    return bind_column(
        node.db_name, node_sql_type(node), table=table, signal_name=node.dotted
    )


def schema_from_column_types(col_types: dict[str, Any]) -> SignalSchema:
    """Build a ``SignalSchema`` from a flat mapping of column names to ``SQLType``s."""
    signals: dict[str, DataType] = {}
    for field, col_type in col_types.items():
        if isinstance(col_type, SQLType):
            signals[field] = col_type.python_type
        elif isclass(col_type) and issubclass(col_type, SQLType):
            signals[field] = col_type().python_type
        else:
            raise SignalSchemaError(
                f"signal schema cannot be obtained for column '{field}':"
                f" unsupported type '{col_type}'"
            )
    return SignalSchema(signals)


def schema_udf_spec(schema: SignalSchema) -> dict[str, type[SQLType] | SQLType]:
    """Map non-setup leaf DB column names to their physical SQL types."""
    return {node.db_name: node_sql_type(node) for node in schema.data_leaves()}


def schema_columns(
    schema: SignalSchema,
    name: str | None = None,
    *,
    include_hidden: bool = True,
    include_sentinels: bool = True,
) -> list[Column]:
    """Return typed SQLAlchemy ``Column``s for ``schema``, optionally under ``name``."""
    root = (
        lookup_node(schema.graph, name, allow_dunder=True) if name is not None else None
    )
    if name is not None and root is None:
        return []
    return [
        Column(n.db_name, node_sql_type(n))
        for n in schema.graph.walk(
            include_hidden=include_hidden,
            include_sentinels=include_sentinels,
            root=root,
        )
        if n.is_leaf
    ]


def presence_predicate(
    presence: KeyPresence, cols: Any = None
) -> sa.ColumnElement[bool]:
    """SQL predicate testing whether an optional/union guard holds a value."""
    if presence is None:
        return sa.true()
    tag, arm = presence
    col = _col_ref(tag, cols)
    if arm is not None:
        return col == arm
    return sa.and_(col.is_not(None), col != "")


def guard_predicate(guard: ArmGuard, cols: Any = None) -> sa.ColumnElement[bool]:
    """SQL predicate testing whether ``guard`` is active."""
    return presence_predicate(guard.presence, cols)


def node_presence_expr(node: SchemaNode, cols: Any = None) -> sa.ColumnElement[bool]:
    """SQL predicate holding when ``node``'s enclosing optional/union arm is active."""
    if node.kind == "union" and (tag := node.tag_node) is not None:
        own = (
            presence_predicate((tag.db_name, None), cols)
            if node.can_be_null()
            else _col_ref(tag.db_name, cols).is_not(None)
        )
        if (enc := node.enclosing_guard) is not None:
            return sa.and_(guard_predicate(enc, cols), own)
        return own
    return presence_predicate(node.presence, cols)


def _tag_case_expr(arm_tag: str, when: sa.ColumnElement[bool] | None) -> Any:
    tag_lit = sa.literal(arm_tag)
    expr: Any = (
        sa.case((when, tag_lit), else_=sa.null()) if when is not None else tag_lit
    )
    expr.type = SQLType.as_nullable(String())
    return expr


def optional_tag_expr(
    node: SchemaNode, when: sa.ColumnElement[bool] | None = None
) -> tuple[str, Any]:
    """Return ``(tag_db_col, typed_expr)`` setting an optional model's tag."""
    tag = node.tag_node
    assert node.kind == "optional_model" and tag is not None
    return tag.db_name, _tag_case_expr(node.guards[-1].arm_tag, when)


def promoted_tag_expr(ptag: PromotedTag, cols: Any) -> sa.ColumnElement:
    """SQL expression synthesizing a promoted optional-model tag."""
    return _tag_case_expr(
        ptag.arm_tag, presence_predicate((ptag.source_col, ptag.match_arm), cols)
    )


def guarded_write_expr(node: SchemaNode, value: Any) -> Any:
    """Gate a nested/union leaf write on ``node``'s active presence predicate."""
    if node.guards:
        fallback = None if node.is_nullable() else node_column(node)
        value = sa.case((node_presence_expr(node), value), else_=fallback)
    return sa.type_coerce(value, node_sql_type(node)) if node.is_nullable() else value


def active_arms_predicate(
    sig_node: SchemaNode, arms: Sequence[SchemaNode]
) -> sa.ColumnElement[bool] | None:
    """SQL predicate keeping rows where one of ``arms`` is active on ``sig_node``."""
    preds: list[sa.ColumnElement[bool]] = (
        [node_presence_expr(sig_node)]
        if sig_node.guards or sig_node.is_multiarm_union
        else []
    )
    if sig_node.is_multiarm_union and (
        other := [c for c in sig_node.data_children if c not in arms]
    ):
        is_other = sa.or_(*(node_presence_expr(c) for c in other))
        preds.append(~sa.func.coalesce(is_other, sa.false()))
    if not preds:
        return None
    return preds[0] if len(preds) == 1 else sa.and_(*preds)


def coalesce_arm_field(
    arms: Sequence[SchemaNode],
    field: str,
    cols: Any,
    *,
    inherited_only: bool = False,
) -> Any:
    """SQL expression extracting ``field`` from whichever model arm is active."""
    whens = []
    for arm in arms:
        child = arm.children_by_name.get(field)
        if (
            child is None
            or (inherited_only and child.added_file_owner is None)
            or child.db_name not in cols
        ):
            continue
        val = cols[child.db_name]
        if len(arms) == 1:
            return val
        whens.append((node_presence_expr(arm, cols), val))
    return sa.case(*whens, else_=None) if whens else None


def coerce_type(expr: Any, sql_type: Any) -> sa.ColumnElement:
    """Coerce ``expr`` to ``sql_type`` via SQLAlchemy ``type_coerce``."""
    return sa.type_coerce(expr, sql_type)


def typed_null_expr(sql_type: Any, dialect: Any) -> sa.ColumnElement:
    """Typed SQL NULL (or dialect default for non-nullable non-SQLite types)."""
    if (
        isinstance(sql_type, SQLType)
        and not getattr(sql_type, "dc_nullable", False)
        and dialect.name != "sqlite"
    ):
        return sa.literal(sql_type.default_value(dialect), type_=sql_type)
    return sa.cast(sa.null(), sql_type)


def added_field_expr(
    owner_cls: type,
    field: str,
    presence: KeyPresence,
    cols: Any = None,
) -> sa.ColumnElement:
    """SQL expression synthesizing an added ``DataModel`` field default."""
    orig = resolve_added_columns_origin(owner_cls)
    assert orig is not None, f"Model {owner_cls} has no _ADDED_COLUMNS origin"
    col_types = getattr(orig, "_datachain_column_types", None)
    sql_t = (
        col_types[field]()
        if col_types and field in col_types
        else python_to_sql(orig.model_fields[field].annotation)()
    )
    value: Any = sa.literal(orig._ADDED_COLUMNS[field])
    if presence is not None:
        value = sa.case((presence_predicate(presence, cols), value), else_=sa.null())
        sql_t = SQLType.as_nullable(sql_t)
    return sa.type_coerce(value, sql_t)


def carry_optional_tags(graph: SchemaGraph, seen_cols: set[str]) -> list[Column]:
    """Emit ``MAX(tag_col)`` carry columns for outer optional models in ``group_by``."""
    return [
        cast("Column", sa.func.max(node_column(n)).label(n.db_name))
        for n in graph.all_leaves
        if n.is_type_tag and n.db_name not in seen_cols
    ]
