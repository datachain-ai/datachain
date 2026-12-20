"""Single ADT-to-SQL lowering bridge for compiled ``SchemaGraph`` nodes.

Every SQLAlchemy expression derived from ``SchemaNode``, ``ArmGuard``,
``PromotedTag``, or ``Presence`` lives here so ``datachain.lib.schema``
remains pure Python and higher-level operations never touch tags or
guard SQL directly.
"""

from collections.abc import Callable
from inspect import isclass
from typing import TYPE_CHECKING, Any, cast

import sqlalchemy as sa

from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.data_model import (
    arm_selector,
    as_optional,
    resolve_added_columns_origin,
)
from datachain.lib.schema.graph import (
    Presence,
    PromotedTag,
    SchemaGraph,
    SchemaNode,
    SignalSchemaError,
    tag_col,
)
from datachain.lib.schema.transform import KeyOverlayPlan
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


def partition_leaf_columns(node: SchemaNode) -> list[Column]:
    """Partition key columns for ``group_by``, including enclosing presence tags
    for non-nullable leaves under optional/union parents (e.g. ClickHouse lists)."""
    cols: list[Column] = []
    for leaf in node.iter_leaves():
        cols.append(node_column(leaf))
        if leaf.guards and not leaf.is_nullable():
            cols.append(Column(leaf.guards[-1].tag_db_col))
    return cols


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


def schema_signal_types(
    schema: SignalSchema,
    *,
    parent_schema: SignalSchema | None = None,
    include_hidden: bool = True,
    include_sentinels: bool = False,
) -> list[tuple[str, Any]]:
    """Return ``(db_col_name, sql_type_instance_or_None)`` for every leaf."""
    null_graph = parent_schema.graph if parent_schema is not None else None
    result: list[tuple[str, Any]] = []
    for node in schema.graph.leaves(
        include_hidden=include_hidden, include_sentinels=include_sentinels
    ):
        try:
            sql_t: Any = python_to_sql(node.typ)
        except TypeError:
            sql_t = None
        if sql_t is str:
            sql_t = String()
        elif isinstance(sql_t, type):
            sql_t = sql_t()
        if isinstance(sql_t, SQLType) and not sql_t.dc_nullable:
            parent_node = (
                null_graph.by_db.get(node.db_name) if null_graph is not None else None
            )
            if node.is_nullable() or (
                parent_node is not None and parent_node.is_nullable()
            ):
                sql_t = SQLType.as_nullable(sql_t)
        result.append((node.db_name, sql_t))
    return result


def schema_columns(
    schema: SignalSchema, *, include_sentinels: bool = True
) -> list[Column]:
    """Return typed SQLAlchemy ``Column``s for ``schema``."""
    return [
        Column(n.db_name, node_sql_type(n))
        for n in schema.graph.leaves(include_sentinels=include_sentinels)
    ]


def presence_predicate(presence: Presence, cols: Any = None) -> sa.ColumnElement[bool]:
    """SQL predicate testing whether an optional/union guard holds a value."""
    if presence is None:
        return sa.true()
    tag, arm = presence
    col = _col_ref(tag, cols)
    if arm is not None:
        return col == arm
    return sa.and_(col.is_not(None), col != "")


def node_presence_expr(node: SchemaNode, cols: Any = None) -> sa.ColumnElement[bool]:
    """SQL predicate holding when ``node``'s enclosing optional/union arm is active."""
    if node.kind == "union" and (tag := node.tag_node) is not None:
        own = (
            presence_predicate((tag.db_name, None), cols)
            if node.can_be_null()
            else _col_ref(tag.db_name, cols).is_not(None)
        )
        if (enc := node.enclosing_guard) is not None:
            return sa.and_(presence_predicate(enc.presence, cols), own)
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


def make_model_optional(
    schema: SignalSchema, name: str
) -> tuple[SignalSchema, tuple[str, Any]]:
    """Make model signal ``name`` optional; also return the tag column to add."""
    schema = SignalSchema(schema.values | {name: as_optional(schema.values[name])})
    return schema, optional_tag_expr(schema.graph.roots[name])


def promoted_tag_expr(ptag: PromotedTag, cols: Any) -> sa.ColumnElement:
    """SQL expression synthesizing a promoted optional-model tag."""
    return _tag_case_expr(
        ptag.arm_tag, presence_predicate((ptag.source_col, ptag.match_arm), cols)
    )


def lifted_tag_expr(node: SchemaNode) -> sa.ColumnElement | None:
    """Tag for a required model read out of an optional or union parent, else None."""
    if node.kind != "model" or node.model_cls is None or not node.guards:
        return None
    return _tag_case_expr(arm_selector(node.model_cls), node_presence_expr(node))


def guarded_write_expr(node: SchemaNode, value: Any) -> Any:
    """Gate a nested/union leaf write on ``node``'s active presence predicate."""
    if node.guards:
        fallback = None if node.is_nullable() else node_column(node)
        value = sa.case((node_presence_expr(node), value), else_=fallback)
    return sa.type_coerce(value, node_sql_type(node)) if node.is_nullable() else value


def copy_node_columns(src_node: SchemaNode, dest_name: str) -> dict[str, Any]:
    """Map ``src_node``'s leaves onto ``dest_name``."""
    cols: dict[str, Any] = {
        dest_name + leaf.db_name.removeprefix(src_node.db_name): node_column(leaf)
        for leaf in src_node.iter_leaves()
    }
    if (tag := lifted_tag_expr(src_node)) is not None:
        cols = {tag_col(dest_name): tag, **cols}
    return cols


def coerce_type(expr: Any, sql_type: Any) -> sa.ColumnElement:
    """Coerce ``expr`` to ``sql_type`` via SQLAlchemy ``type_coerce``."""
    return sa.type_coerce(expr, sql_type)


def typed_null_expr(sql_type: Any, dialect: Any) -> sa.ColumnElement:
    """Typed SQL NULL (or dialect default for non-nullable ClickHouse types)."""
    if (
        isinstance(sql_type, SQLType)
        and not getattr(sql_type, "dc_nullable", False)
        and dialect.name == "clickhouse"
    ):
        return sa.literal(sql_type.default_value(dialect), type_=sql_type)
    return sa.cast(sa.null(), sql_type)


def added_field_expr(
    owner_cls: type,
    field: str,
    presence: Presence,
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


def overlay_key_projection(
    plan: KeyOverlayPlan,
    when: sa.ColumnElement[bool],
    left_col: Callable[[str], Column],
    right_col: Callable[[str], Column],
) -> dict[str, sa.ColumnElement]:
    """Lower a pure L1 ``KeyOverlayPlan`` into a single-stage SQL overlay."""
    widened = set(plan.widened_leaves)
    proj: dict[str, sa.ColumnElement] = {
        l_leaf.db_name: sa.type_coerce(
            sa.case(
                (when, right_col(r_leaf.db_name)),
                else_=left_col(l_leaf.db_name),
            ),
            SQLType.as_nullable(node_sql_type(l_leaf))
            if l_leaf in widened
            else node_sql_type(l_leaf),
        ).label(l_leaf.db_name)
        for l_leaf, r_leaf in plan.leaf_map.items()
    }
    for l_model, r_model in plan.paired_models:
        pred = (
            presence_predicate(p, right_col)
            if (p := r_model.presence) is not None
            else None
        )
        tag_name, restored = optional_tag_expr(l_model, pred)
        tag_node = l_model.tag_node
        assert tag_node is not None
        proj[tag_name] = sa.type_coerce(
            sa.case((when, restored), else_=left_col(tag_name)),
            node_sql_type(tag_node),
        ).label(tag_name)
    return proj
