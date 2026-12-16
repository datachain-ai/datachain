r"""Single-pass compiled schema graph (``SchemaGraph`` / ``SchemaNode``).

Invariants:
- Frozen physical naming: ``db_name`` uses ``DEFAULT_DELIMITER`` (``"__"``) and
  ``tag_col(prefix)`` produces ``f"{prefix}__{TYPE_TAG_FIELD}"``.
- Tree-nesting ``_type_tag`` invariant: on every valid row, an active child
  ``_type_tag`` implies every enclosing ``_type_tag`` is active (absent
  enclosing models/arms always carry NULL/empty descendants; an active parent
  may legitimately have an absent optional child). Checking the innermost
  guard via ``node.presence_expr()`` therefore suffices when gating writes or
  reading nested scalars.
- ``SchemaNode.is_nullable()`` is ``True`` only for nullable scalars (never
  containers, since warehouse backends like ClickHouse forbid ``Nullable(Array/Map)``).
- ``SchemaNode`` and ``SchemaGraph`` are ``frozen=True, slots=True, eq=False``
  for identity hashing and O(1) equality.
- ASCII case-insensitive leaf collisions are tracked in ``db_collisions`` and
  enforced via ``validate_signal_names`` / ``SchemaGraph.validate_collisions``.
"""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from inspect import isclass
from typing import Any, Literal

import sqlalchemy as sa
from pydantic import BaseModel

from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.data_model import (
    TYPE_TAG_FIELD,
    DataType,
    UnionLayout,
    arm_for_tag,
    arm_selector,
    is_nullable_scalar,
    union_layout,
    unwrap_optional,
)
from datachain.lib.file import File
from datachain.lib.model_store import ModelStore
from datachain.lib.utils import DataChainColumnError
from datachain.query.schema import DEFAULT_DELIMITER, Column, bind_column
from datachain.sql.types import SQLType, String

from .compat import resolve_file_origin
from .errors import SignalSchemaError


def validate_signal_names(names: Iterable[str], *, allow_sys: bool = True) -> None:
    """Validate user-created top-level signal or column names."""
    reserved_suffix = f"{DEFAULT_DELIMITER}{TYPE_TAG_FIELD}"
    for name in names:
        if not name or not name.strip():
            raise DataChainColumnError(name, "signal name cannot be empty")
        folded = ascii_lower(name)
        if "." in name:
            raise DataChainColumnError(
                name,
                "dotted signal names are not allowed; use nested DataModels instead",
            )
        if folded.endswith(reserved_suffix):
            raise DataChainColumnError(
                name,
                f"signal names ending with reserved '{reserved_suffix}'"
                " suffix are not allowed",
            )
        if folded == "_custom_types":
            raise DataChainColumnError(
                name, "reserved '_custom_types' signal cannot be defined by user"
            )
        if not allow_sys and folded == "sys":
            raise DataChainColumnError(
                name, "reserved 'sys' signal cannot be defined by user"
            )


ReadGuard = tuple[str, str | None]
KeyPresence = ReadGuard | None
NodeKind = Literal[
    "leaf", "model", "optional_model", "union", "union_tag", "optional_tag"
]

_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def ascii_lower(name: str) -> str:
    """Case-fold ASCII letters only, matching SQLite/ClickHouse identifier folding."""
    return name.translate(_ASCII_LOWER)


def tag_col(prefix: str) -> str:
    """DB name of the ``_type_tag`` discriminator under ``prefix``."""
    return f"{prefix}{DEFAULT_DELIMITER}{TYPE_TAG_FIELD}"


def dotted_tag_col(prefix: str) -> str:
    """Dotted logical/Parquet name of ``_type_tag`` under ``prefix``."""
    return f"{prefix}.{TYPE_TAG_FIELD}"


def paths_overlap(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    """Whether two logical path tuples denote the same node or ancestor/descendant."""
    n = min(len(a), len(b))
    return a[:n] == b[:n]


def presence_predicate(
    presence: KeyPresence, cols: Any = None
) -> sa.ColumnElement[bool]:
    """SQL predicate testing whether an optional/union guard holds a value."""
    if presence is None:
        return sa.true()
    tag, arm = presence
    col = (
        bind_column(tag)
        if cols is None
        else (cols(tag) if callable(cols) else cols[tag])
    )
    if arm is not None:
        return col == arm
    return sa.and_(col.is_not(None), col != "")


def presence_matches(value: Any, arm: str | None) -> bool:
    """Whether a Python ``_type_tag`` value satisfies an optional/union guard."""
    if value is None or value == "":
        return False
    return arm is None or value == arm


def is_file_owner(owner: Any, field: str) -> bool:
    """Whether ``owner`` is ``File``, a ``File`` subclass, or a partial of one
    that did not override ``field``."""
    orig = resolve_file_origin(owner)
    return orig is not None and orig._inherits_added_field(field)


@dataclass(frozen=True, slots=True)
class ArmGuard:
    """Enclosing Optional-model or multi-arm Union condition on a schema node."""

    owner_path: tuple[str, ...]
    tag_db_col: str
    arm_tag: str
    owner_layout: UnionLayout
    arm_type: Any

    @property
    def is_multiarm(self) -> bool:
        return self.owner_layout.use_slots

    @property
    def owner_dotted(self) -> str:
        return ".".join(self.owner_path)

    @property
    def tag_dotted(self) -> str:
        return dotted_tag_col(self.owner_dotted)

    @property
    def presence(self) -> ReadGuard:
        return (self.tag_db_col, self.arm_tag if self.is_multiarm else None)

    def matches_tag(self, value: Any) -> bool:
        return arm_for_tag(self.owner_layout, value) is self.arm_type

    def predicate(self, cols: Any = None) -> sa.ColumnElement[bool]:
        return presence_predicate(self.presence, cols)


@dataclass(frozen=True, slots=True)
class PromotedTag:
    """Synthesized tag spec when lifting a nested model to a top-level optional."""

    source_col: str
    arm_tag: str
    match_arm: str | None

    @property
    def col_suffix(self) -> str:
        return tag_col("")

    def expr(self, cols: Any) -> sa.ColumnElement:
        cond = presence_predicate((self.source_col, self.match_arm), cols)
        out: Any = sa.case((cond, sa.literal(self.arm_tag)), else_=sa.null())
        out.type = SQLType.as_nullable(String())
        return out


def _added_file_owner(
    raw_name: str,
    typ: Any,
    parent_owner: type[BaseModel] | None,
) -> type[BaseModel] | None:
    if (
        raw_name in File._ADDED_COLUMNS
        and parent_owner is not None
        and is_file_owner(parent_owner, raw_name)
        and typ == File.model_fields[raw_name].annotation
    ):
        return parent_owner
    return None


@dataclass(frozen=True, slots=True, eq=False)
class SchemaNode:
    """Single node in a compiled ``SchemaGraph``."""

    kind: NodeKind
    path: tuple[str, ...]
    raw_name: str
    dotted: str
    db_name: str
    typ: Any
    depth: int
    is_hidden: bool
    model_cls: type[BaseModel] | None
    guards: tuple[ArmGuard, ...]
    children: tuple["SchemaNode", ...] = ()
    added_file_owner: type[BaseModel] | None = None
    children_by_name: Mapping[str, "SchemaNode"] = field(default_factory=dict)

    @property
    def is_leaf(self) -> bool:
        return self.kind in ("leaf", "union_tag", "optional_tag")

    @property
    def is_type_tag(self) -> bool:
        return self.kind in ("union_tag", "optional_tag")

    @property
    def is_multiarm_union(self) -> bool:
        return self.kind == "union"

    @property
    def is_tagged_root(self) -> bool:
        return self.kind in ("union", "optional_model")

    @property
    def type_tag_col(self) -> str | None:
        return tag_col(self.db_name) if self.is_tagged_root else None

    @property
    def presence(self) -> KeyPresence:
        return g.presence if (g := self.innermost_guard) is not None else None

    @property
    def data_children(self) -> tuple["SchemaNode", ...]:
        return self.children[1:] if self.is_tagged_root else self.children

    def child(self, name: str) -> "SchemaNode | None":
        return self.children_by_name.get(name)

    def iter_arms(self) -> Iterator[tuple[str, "SchemaNode"]]:
        if self.kind == "union":
            yield from self.children_by_name.items()
        elif self.kind == "optional_model":
            yield self.guards[-1].arm_tag, self

    @property
    def logical_path(self) -> tuple[str, ...]:
        return self.path[:-1] if self.is_type_tag else self.path

    @property
    def enclosing_guards(self) -> tuple[ArmGuard, ...]:
        return self.guards[:-1] if self.kind == "optional_model" else self.guards

    def enclosing_guard(self) -> ArmGuard | None:
        return self.enclosing_guards[-1] if self.enclosing_guards else None

    @property
    def read_guards(self) -> tuple[ReadGuard, ...]:
        return () if self.is_leaf else tuple(g.presence for g in self.enclosing_guards)

    def can_be_null(self, assumed_present: frozenset[ArmGuard] = frozenset()) -> bool:
        _, is_opt = unwrap_optional(self.typ)
        return is_opt or any(g not in assumed_present for g in self.guards)

    def is_nullable(self) -> bool:
        inner, is_opt = unwrap_optional(self.typ)
        return is_nullable_scalar(inner) and (is_opt or bool(self.guards))

    def sql_type(self) -> Any:
        sql_t = python_to_sql(self.typ)
        return SQLType.as_nullable(sql_t) if self.is_nullable() else sql_t

    def column(self, table: Any = None) -> Column:
        return bind_column(
            self.db_name, self.sql_type(), table=table, signal_name=self.dotted
        )

    def presence_column(self, table: Any = None) -> Column | None:
        """Bound ``_type_tag`` column for a tagged root node, else ``None``."""
        return (
            bind_column(self.type_tag_col, table=table)
            if self.type_tag_col is not None
            else None
        )

    def promoted_tag(self) -> PromotedTag | None:
        """Tag spec when promoting a required model out of an optional parent."""
        if self.kind != "model" or self.model_cls is None:
            return None
        if (guard := self.enclosing_guard()) is None:
            return None
        source_col, match_arm = guard.presence
        return PromotedTag(source_col, arm_selector(self.model_cls), match_arm)

    @property
    def innermost_guard(self) -> ArmGuard | None:
        return self.guards[-1] if self.guards else None

    def presence_expr(self, cols: Any = None) -> sa.ColumnElement[bool]:
        return presence_predicate(self.presence, cols)

    def optional_tag_expr(
        self, when: sa.ColumnElement[bool] | None = None
    ) -> tuple[str, Any]:
        """Return ``(tag_db_col, typed_expr)`` setting this optional model's tag."""
        assert self.kind == "optional_model" and self.type_tag_col is not None
        tag_lit = sa.literal(self.guards[-1].arm_tag)
        expr: Any = (
            sa.case((when, tag_lit), else_=sa.null()) if when is not None else tag_lit
        )
        expr.type = SQLType.as_nullable(python_to_sql(str))
        return self.type_tag_col, expr

    def active_arms_filter(
        self, arms: Sequence["SchemaNode"]
    ) -> sa.ColumnElement[bool] | None:
        """SQL predicate keeping rows where ``arms`` (or an unknown tag) is active."""
        preds: list[sa.ColumnElement[bool]] = []
        if self.guards:
            preds.append(self.presence_expr())
        if self.is_multiarm_union:
            assert self.type_tag_col is not None
            tag = bind_column(self.type_tag_col)
            is_opt = unwrap_optional(self.typ)[1]
            if is_opt:
                preds.extend((tag.is_not(None), tag != ""))
            arm_set = set(arms)
            if other := [c.raw_name for c in self.data_children if c not in arm_set]:
                preds.append(
                    tag.notin_(other)
                    if is_opt
                    else sa.or_(tag.is_(None), tag.notin_(other))
                )
        if not preds:
            return None
        return preds[0] if len(preds) == 1 else sa.and_(*preds)

    def iter_subtree(self) -> Iterator["SchemaNode"]:
        yield self
        for child in self.children:
            yield from child.iter_subtree()

    def iter_leaves(self, *, include_sentinels: bool = True) -> Iterator["SchemaNode"]:
        for sub in self.iter_subtree():
            if sub.is_leaf and (include_sentinels or not sub.is_type_tag):
                yield sub


def _classify_node(
    typ: Any, tag_kind: NodeKind | None
) -> tuple[NodeKind, UnionLayout | None, type[BaseModel] | None]:
    if tag_kind is not None:
        return tag_kind, None, None
    layout = union_layout(typ)
    if layout is not None and layout.use_slots:
        return "union", layout, None
    inner, is_opt = unwrap_optional(typ)
    fr = ModelStore.to_pydantic(inner)
    if fr is not None:
        return ("optional_model" if is_opt else "model"), layout, fr
    return "leaf", layout, None


def _build_schema_node(
    raw_name: str,
    typ: Any,
    parent_path: tuple[str, ...],
    parent_db: str,
    depth: int,
    is_hidden: bool,
    owner: type[BaseModel] | None,
    guards: tuple[ArmGuard, ...],
    all_nodes: list[Any],
    tag_kind: NodeKind | None = None,
) -> SchemaNode:
    seg = tuple(raw_name.split("."))
    path = parent_path + seg
    dotted = ".".join(path)
    seg_db = DEFAULT_DELIMITER.join(seg)
    db_name = f"{parent_db}{DEFAULT_DELIMITER}{seg_db}" if parent_db else seg_db

    kind, layout, fr = _classify_node(typ, tag_kind)
    node_guards = child_guards = guards
    if kind == "optional_model":
        assert layout is not None and fr is not None
        g = ArmGuard(path, tag_col(db_name), arm_selector(fr), layout, fr)
        node_guards = child_guards = (*guards, g)

    pos = len(all_nodes)
    all_nodes.append(None)

    child_specs: list[
        tuple[
            str,
            Any,
            bool,
            type[BaseModel] | None,
            tuple[ArmGuard, ...],
            NodeKind | None,
        ]
    ] = []
    if kind == "union":
        assert layout is not None
        child_specs.append(
            (TYPE_TAG_FIELD, str | None, is_hidden, None, guards, "union_tag")
        )
        for arm in layout.arms:
            aname = arm_selector(arm)
            ag = ArmGuard(path, tag_col(db_name), aname, layout, arm)
            child_specs.append((aname, arm, is_hidden, owner, (*guards, ag), None))
    elif fr is not None:
        if kind == "optional_model":
            child_specs.append(
                (TYPE_TAG_FIELD, str | None, is_hidden, None, guards, "optional_tag")
            )
        hidden = getattr(fr, "_hidden_fields", None) or ()
        for fname, finfo in fr.model_fields.items():
            child_specs.append(
                (
                    fname,
                    finfo.annotation,
                    is_hidden or fname in hidden,
                    fr,
                    child_guards,
                    None,
                )
            )

    children = tuple(
        _build_schema_node(
            cname, ctyp, path, db_name, depth + 1, ch, cown, cg, all_nodes, ctag
        )
        for cname, ctyp, ch, cown, cg, ctag in child_specs
    )

    node = SchemaNode(
        kind,
        path,
        raw_name,
        dotted,
        db_name,
        typ,
        depth,
        is_hidden,
        fr,
        node_guards,
        children,
        _added_file_owner(raw_name, typ, owner) if kind == "leaf" else None,
        {c.raw_name: c for c in children if not c.is_type_tag},
    )
    all_nodes[pos] = node
    return node


@dataclass(frozen=True, slots=True, eq=False)
class SchemaGraph:
    """Single-pass compiled view of ``SignalSchema.values``."""

    values: Mapping[str, DataType]
    roots: dict[str, SchemaNode]
    all_nodes: tuple[SchemaNode, ...]
    by_dotted: dict[str, SchemaNode]
    by_db: dict[str, SchemaNode]
    by_db_lower: dict[str, SchemaNode]
    all_leaves: tuple[SchemaNode, ...]
    tagged_roots: tuple[SchemaNode, ...]
    added_file_nodes: tuple[SchemaNode, ...]
    db_collisions: tuple[tuple[SchemaNode, SchemaNode], ...]

    @classmethod
    def from_values(cls, values: Mapping[str, DataType]) -> "SchemaGraph":
        all_nodes: list[Any] = []
        roots = {
            name: _build_schema_node(name, typ, (), "", 0, False, None, (), all_nodes)
            for name, typ in values.items()
        }
        by_dotted: dict[str, SchemaNode] = {}
        by_db: dict[str, SchemaNode] = {}
        by_db_lower: dict[str, SchemaNode] = {}
        leaf_ci: dict[str, SchemaNode] = {}
        all_leaves: list[SchemaNode] = []
        tagged_roots: list[SchemaNode] = []
        added_file_nodes: list[SchemaNode] = []
        db_collisions: list[tuple[SchemaNode, SchemaNode]] = []
        for node in all_nodes:
            by_dotted[node.dotted] = node
            folded = ascii_lower(node.db_name)
            if node.is_tagged_root:
                tagged_roots.append(node)
            if node.is_leaf:
                all_leaves.append(node)
                prev = leaf_ci.setdefault(folded, node)
                if prev is not node:
                    db_collisions.append((prev, node))
                if (
                    (cur := by_db.get(node.db_name)) is None
                    or not cur.is_leaf
                    or node.depth < cur.depth
                ):
                    by_db[node.db_name] = node
                if (
                    (cur_ci := by_db_lower.get(folded)) is None
                    or not cur_ci.is_leaf
                    or node.depth < cur_ci.depth
                ):
                    by_db_lower[folded] = node
                if node.added_file_owner is not None:
                    added_file_nodes.append(node)
            else:
                by_db.setdefault(node.db_name, node)
                by_db_lower.setdefault(folded, node)
        return cls(
            values,
            roots,
            tuple(all_nodes),
            by_dotted,
            by_db,
            by_db_lower,
            tuple(all_leaves),
            tuple(tagged_roots),
            tuple(added_file_nodes),
            tuple(db_collisions),
        )

    def walk(
        self,
        *,
        include_hidden: bool = True,
        include_sys: bool = True,
        include_sentinels: bool = True,
        root: SchemaNode | None = None,
    ) -> Iterator[SchemaNode]:
        nodes: Iterable[SchemaNode] = (
            self.all_nodes if root is None else root.iter_subtree()
        )
        for node in nodes:
            if (
                (include_sys or node.path[0] != "sys")
                and (include_sentinels or not node.is_type_tag)
                and (include_hidden or not node.is_hidden)
            ):
                yield node

    def multiarm_root_for(self, node: SchemaNode | None) -> SchemaNode | None:
        if node is None:
            return None
        g = next((g for g in node.guards if g.is_multiarm), None)
        return (
            self.by_dotted.get(g.owner_dotted)
            if g
            else (node if node.is_multiarm_union else None)
        )

    def promoted_model_tags(
        self, roots: Iterable[str] | None = None
    ) -> list[tuple[str, str, str]]:
        """Return ``(root_name, tag_db_col, arm_tag)`` for required root models."""
        allowed = None if roots is None else set(roots)
        return [
            (n.raw_name, tag_col(n.db_name), arm_selector(n.model_cls))
            for n in self.roots.values()
            if n.kind == "model"
            and n.model_cls is not None
            and (allowed is None or n.raw_name in allowed)
        ]

    def non_string_tag_cols(self, column_types: Mapping[str, Any]) -> list[str]:
        """Return tag DB columns whose stored SQL type is not ``String``."""
        return [
            node.type_tag_col
            for node in self.tagged_roots
            if node.type_tag_col is not None
            and (stored := column_types.get(node.type_tag_col)) is not None
            and not issubclass(stored if isclass(stored) else type(stored), String)
        ]

    def missing_type_tag_cols(self, present: set[str]) -> list[str]:
        """Return dotted ``_type_tag`` columns missing from ``present``."""
        return [
            node.dotted
            for node in self.all_leaves
            if node.is_type_tag and node.dotted not in present
        ]

    def optional_tag_arm(self, node: SchemaNode) -> str | None:
        """Return arm tag name if ``node`` is an ``optional_tag`` leaf, else None."""
        if node.kind != "optional_tag":
            return None
        owner = self.by_dotted[".".join(node.logical_path)]
        return owner.guards[-1].arm_tag

    def validate_collisions(self, *, with_sys: bool = False) -> None:
        """Raise DataChainColumnError if any two leaves share a physical DB column."""

        def _label(node: SchemaNode) -> str:
            return ".".join(node.logical_path)

        for first, second in self.db_collisions:
            raise DataChainColumnError(
                _label(second),
                f"maps to the same export column as '{_label(first)}'; "
                "rename one of the columns",
            )
        if with_sys and "sys" not in self.roots:
            for node in self.all_leaves:
                cf = ascii_lower(node.db_name)
                if cf in ("sys__id", "sys__rand"):
                    sys_col = "sys.id" if cf == "sys__id" else "sys.rand"
                    raise DataChainColumnError(
                        node.dotted,
                        f"maps to the same export column as '{sys_col}'; "
                        "rename one of the columns",
                    )

    def missing_file_fields(self, table_cols: Iterable[str]) -> list[SchemaNode]:
        added_set = set(self.added_file_nodes)
        for first, second in self.db_collisions:
            if second in added_set or first in added_set:
                added, existing = (
                    (second, first) if second in added_set else (first, second)
                )
                raise SignalSchemaError(
                    f"Physical column name collision on '{added.db_name}': "
                    f"added File field '{added.dotted}' collides with existing "
                    f"signal '{existing.dotted}'"
                )
        present = set(table_cols)
        return [
            n
            for n in self.added_file_nodes
            if n.db_name not in present
            and any(c.startswith(n.db_name.removesuffix(n.raw_name)) for c in present)
        ]


def merge_root_mapping(
    left_roots: Iterable[str],
    right_roots: Iterable[str],
    prefix: str,
    *,
    left_cols_ci: Iterable[str] = (),
    right_tails: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, str]:
    left_roots_ci = {ascii_lower(r) for r in left_roots}
    left_db_ci = {ascii_lower(c) for c in left_cols_ci}
    roots = list(dict.fromkeys(right_roots))
    tails_map = right_tails or {}

    def _cols_for(cand: str, tails: Sequence[str]) -> set[str]:
        return {ascii_lower(cand + t) for t in tails}

    used_roots_ci = left_roots_ci | {ascii_lower(r) for r in roots}
    used_cols_ci = set(left_db_ci)
    entries: list[tuple[str, Sequence[str], bool]] = []
    for root in roots:
        tails = tails_map.get(root, ("",))
        cols = _cols_for(root, tails)
        collides = ascii_lower(root) in left_roots_ci or not cols.isdisjoint(left_db_ci)
        if not collides:
            used_cols_ci.update(cols)
        entries.append((root, tails, collides))

    mapping: dict[str, str] = {}
    for root, tails, collides in entries:
        target = root
        if collides:
            base = prefix if root in prefix else prefix + root
            target = base
            suffix = 0
            while ascii_lower(target) in used_roots_ci or not _cols_for(
                target, tails
            ).isdisjoint(used_cols_ci):
                suffix += 1
                target = f"{base}_{suffix}"
            used_roots_ci.add(ascii_lower(target))
            used_cols_ci.update(_cols_for(target, tails))
        mapping[root] = target
    return mapping
