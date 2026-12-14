from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple

from pydantic import BaseModel
from sqlalchemy import and_, case

from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.data_model import (
    NULLABLE_SCALARS,
    TYPE_TAG_FIELD,
    DataType,
    UnionLayout,
    arm_selector,
    union_layout,
    unwrap_optional,
)
from datachain.lib.file import File
from datachain.lib.model_store import ModelStore
from datachain.lib.utils import DataChainColumnError
from datachain.query.schema import DEFAULT_DELIMITER, Column
from datachain.sql.types import SQLType

from .errors import SignalSchemaError


def validate_signal_names(names: Iterable[str], *, allow_sys: bool = True) -> None:
    """Validate user-created top-level signal or column names."""
    reserved_suffix = f"{DEFAULT_DELIMITER}{TYPE_TAG_FIELD}"
    for name in names:
        if "." in name:
            raise DataChainColumnError(
                name,
                "dotted signal names are not allowed; use nested DataModels instead",
            )
        if name.endswith(reserved_suffix):
            raise DataChainColumnError(
                name,
                f"signal names ending with reserved '{reserved_suffix}'"
                " suffix are not allowed",
            )
        if not allow_sys and name == "sys":
            raise DataChainColumnError(
                name, "reserved 'sys' signal cannot be defined by user"
            )


KeyPresence = tuple[str, str | None] | None
NodeKind = Literal[
    "leaf", "model", "optional_model", "union", "union_tag", "optional_tag"
]


def tag_col(prefix: str) -> str:
    """DB name of the ``_type_tag`` discriminator under ``prefix``."""
    return f"{prefix}{DEFAULT_DELIMITER}{TYPE_TAG_FIELD}"


class AddedFileColumn(NamedTuple):
    path: list[str]
    field: str
    presence: KeyPresence
    owner: type
    tagged_parent: "tuple[list[str], UnionLayout, Any] | None"


def is_file_owner(owner: Any, field: str | None = None) -> bool:
    """Whether ``owner`` is ``File``, a ``File`` subclass, or a partial of one
    that did not override ``field``."""
    if not isinstance(owner, type):
        return False
    if issubclass(owner, File):
        return field is None or owner._inherits_added_field(field)
    if getattr(owner, "_partial_fingerprint", None) is None:
        return False
    base_name = getattr(owner, "_modelstore_base_name", owner.__name__)
    orig_name, sep, _ = base_name.partition("Partial_")
    if not sep or not orig_name:
        return False
    orig = ModelStore.get(orig_name)
    return (
        orig is not None
        and issubclass(orig, File)
        and (field is None or orig._inherits_added_field(field))
    )


@dataclass(frozen=True, slots=True)
class ArmGuard:
    """Enclosing Optional-model or multi-arm Union condition on a schema node."""

    owner_path: tuple[str, ...]
    tag_db_col: str
    arm_tag: str
    is_multiarm: bool
    owner_layout: UnionLayout
    arm_type: Any

    @property
    def owner_dotted(self) -> str:
        return ".".join(self.owner_path)

    @property
    def presence(self) -> tuple[str, str | None]:
        return (self.tag_db_col, self.arm_tag if self.is_multiarm else None)


def _added_file_info(
    raw_name: str,
    path: tuple[str, ...],
    typ: Any,
    depth: int,
    parent_owner: type[BaseModel] | None,
    guards: tuple[ArmGuard, ...],
) -> AddedFileColumn | None:
    if (
        depth == 0
        or raw_name not in File._ADDED_COLUMNS
        or parent_owner is None
        or not is_file_owner(parent_owner, raw_name)
        or typ != File.model_fields[raw_name].annotation
    ):
        return None
    pg = guards[-1] if guards else None
    return AddedFileColumn(
        list(path),
        raw_name,
        pg.presence if pg is not None else None,
        parent_owner,
        (list(pg.owner_path), pg.owner_layout, pg.arm_type) if pg else None,
    )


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
    layout: UnionLayout | None
    model_cls: type[BaseModel] | None
    guards: tuple[ArmGuard, ...]
    children: tuple["SchemaNode", ...] = ()
    added_file_info: AddedFileColumn | None = None

    @property
    def is_leaf(self) -> bool:
        return self.kind in ("leaf", "union_tag", "optional_tag")

    @property
    def is_type_tag(self) -> bool:
        return self.kind in ("union_tag", "optional_tag")

    @property
    def is_optional_tag(self) -> bool:
        return self.kind == "optional_tag"

    @property
    def is_multiarm_union(self) -> bool:
        return self.kind == "union"

    @property
    def is_optional_model(self) -> bool:
        return self.kind == "optional_model"

    @property
    def is_tagged_root(self) -> bool:
        return self.kind in ("union", "optional_model")

    @property
    def type_tag_col(self) -> str | None:
        return tag_col(self.db_name) if self.is_tagged_root else None

    @property
    def enclosing_tag_col(self) -> str | None:
        if self.is_type_tag:
            return None
        return (
            tag_col(self.db_name)
            if self.is_multiarm_union
            else (self.guards[-1].tag_db_col if self.guards else None)
        )

    def tagged_parent_tuple(self) -> "tuple[str, UnionLayout, Any] | None":
        g = next((g for g in reversed(self.guards) if g.owner_path != self.path), None)
        return None if g is None else (g.owner_dotted, g.owner_layout, g.arm_type)

    def multiarm_guard(self) -> ArmGuard | None:
        return next((g for g in self.guards if g.is_multiarm), None)

    def is_nullable(self, assumed_present: frozenset[ArmGuard] = frozenset()) -> bool:
        inner, is_opt = unwrap_optional(self.typ)
        return inner in NULLABLE_SCALARS and (
            is_opt or any(g not in assumed_present for g in self.guards)
        )

    def sql_type(self) -> Any:
        sql_t = python_to_sql(self.typ)
        return SQLType.as_nullable(sql_t) if self.is_nullable() else sql_t

    def presence_expr(self) -> Any:
        """Predicate holding when every enclosing optional/union arm is active."""
        if not self.guards:
            return None
        preds = [Column(g.tag_db_col) == g.arm_tag for g in self.guards]
        return preds[0] if len(preds) == 1 else and_(*preds)

    def guard_write(self, expr: Any) -> Any:
        """Guard a nested field write so inactive union/Optional rows stay default."""
        if (cond := self.presence_expr()) is None:
            return expr
        fallback = None if self.is_nullable() else Column(self.db_name, self.sql_type())
        return case((cond, expr), else_=fallback)

    def key_presence_for(self, root_path: tuple[str, ...]) -> KeyPresence:
        for g in reversed(self.guards):
            if len(g.owner_path) < len(root_path):
                break
            if g.owner_path == root_path and g.is_multiarm and self.path == root_path:
                continue
            return g.presence
        return None

    def iter_subtree(self) -> Iterator["SchemaNode"]:
        yield self
        for child in self.children:
            yield from child.iter_subtree()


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
        g = ArmGuard(path, tag_col(db_name), arm_selector(fr), False, layout, fr)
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
            ag = ArmGuard(path, tag_col(db_name), aname, True, layout, arm)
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
        layout,
        fr,
        node_guards,
        children,
        _added_file_info(raw_name, path, typ, depth, owner, node_guards)
        if kind == "leaf"
        else None,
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
    leaf_by_db: dict[str, SchemaNode]
    node_by_db: dict[str, SchemaNode]
    all_leaves: tuple[SchemaNode, ...]
    tagged_roots: tuple[SchemaNode, ...]
    added_file_nodes: tuple[SchemaNode, ...]
    db_collisions: tuple[tuple[str, SchemaNode, SchemaNode], ...]

    @classmethod
    def from_values(cls, values: Mapping[str, DataType]) -> "SchemaGraph":
        all_nodes: list[Any] = []
        roots = {
            name: _build_schema_node(name, typ, (), "", 0, False, None, (), all_nodes)
            for name, typ in values.items()
        }
        by_dotted: dict[str, SchemaNode] = {}
        leaf_by_db: dict[str, SchemaNode] = {}
        leaf_ci: dict[str, SchemaNode] = {}
        node_by_db: dict[str, SchemaNode] = {}
        all_leaves: list[SchemaNode] = []
        tagged_roots: list[SchemaNode] = []
        added_file_nodes: list[SchemaNode] = []
        db_collisions: list[tuple[str, SchemaNode, SchemaNode]] = []
        for node in all_nodes:
            by_dotted[node.dotted] = node
            node_by_db.setdefault(node.db_name, node)
            if node.is_tagged_root:
                tagged_roots.append(node)
            if node.is_leaf:
                all_leaves.append(node)
                prev = leaf_ci.setdefault(node.db_name.casefold(), node)
                if prev is not node:
                    db_collisions.append((node.db_name, prev, node))
                leaf_by_db.setdefault(node.db_name, node)
                if node.added_file_info is not None:
                    added_file_nodes.append(node)
        return cls(
            values,
            roots,
            tuple(all_nodes),
            by_dotted,
            leaf_by_db,
            node_by_db,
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
    ) -> Iterator[SchemaNode]:
        for node in self.all_nodes:
            if (
                (include_sys or node.path[0] != "sys")
                and (include_sentinels or not node.is_type_tag)
                and (include_hidden or not node.is_hidden)
            ):
                yield node

    def multiarm_root_for(self, node: SchemaNode) -> SchemaNode | None:
        g = node.multiarm_guard()
        return (
            self.by_dotted.get(g.owner_dotted)
            if g
            else (node if node.is_multiarm_union else None)
        )

    def inherited_file_columns(self, field: str) -> set[str]:
        return {
            n.db_name
            for n in self.added_file_nodes
            if n.added_file_info and n.added_file_info.field == field
        }

    def validate_collisions(self, *, with_sys: bool = False) -> None:
        """Raise DataChainColumnError if any two leaves share a physical DB column."""

        def _label(node: SchemaNode) -> str:
            return ".".join(node.path[:-1]) if node.is_type_tag else node.dotted

        for _, first, second in self.db_collisions:
            raise DataChainColumnError(
                _label(second),
                f"maps to the same export column as '{_label(first)}'; "
                "rename one of the columns",
            )
        if with_sys and "sys" not in self.roots:
            for node in self.all_leaves:
                cf = node.db_name.casefold()
                if cf in ("sys__id", "sys__rand"):
                    sys_col = "sys.id" if cf == "sys__id" else "sys.rand"
                    raise DataChainColumnError(
                        node.dotted,
                        f"maps to the same export column as '{sys_col}'; "
                        "rename one of the columns",
                    )

    def missing_file_fields(self, table_cols: Iterable[str]) -> list[AddedFileColumn]:
        added_set = set(self.added_file_nodes)
        for _, first, second in self.db_collisions:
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
            n.added_file_info
            for n in self.added_file_nodes
            if n.added_file_info
            and n.db_name not in present
            and any(
                c.startswith(
                    n.db_name.rsplit(DEFAULT_DELIMITER, 1)[0] + DEFAULT_DELIMITER
                )
                for c in present
            )
        ]


def pair_key_nodes(
    left_node: SchemaNode, right_node: SchemaNode
) -> tuple[list[tuple[str, str]], list[tuple[KeyPresence, KeyPresence]]] | None:
    """Pair key leaf DB columns and optional/arm presence specs under two nodes."""

    def collect(
        node: SchemaNode,
    ) -> tuple[dict[str, str], dict[str, SchemaNode], set[str]]:
        prefix = node.db_name
        cols: dict[str, str] = {}
        nodes_by_rel: dict[str, SchemaNode] = {}
        opt_rels: set[str] = set()
        for sub in node.iter_subtree():
            rel = sub.db_name.removeprefix(prefix)
            if sub.is_leaf:
                if sub.is_optional_tag:
                    opt_rels.add(rel.removesuffix(DEFAULT_DELIMITER + TYPE_TAG_FIELD))
                else:
                    cols[rel] = sub.db_name
            else:
                nodes_by_rel[rel] = sub
        return cols, nodes_by_rel, opt_rels

    lcols, lnodes, lopts = collect(left_node)
    rcols, rnodes, ropts = collect(right_node)
    if lcols.keys() != rcols.keys():
        return None
    pairs = [(col, rcols[rel]) for rel, col in lcols.items()]
    presence = [
        (
            lnodes[rel].key_presence_for(left_node.path) if rel in lnodes else None,
            rnodes[rel].key_presence_for(right_node.path) if rel in rnodes else None,
        )
        for rel in sorted(lopts | ropts)
    ]
    return pairs, presence


def pair_compare_nodes(
    left_nodes: Sequence[SchemaNode], right_nodes: Sequence[SchemaNode]
) -> tuple[list[str] | None, list[str] | None]:
    """DB columns of each compared pair matched by relative DB path under each node."""

    def paths(node: SchemaNode) -> dict[str, tuple[str, bool]]:
        prefix = node.db_name
        return {
            sub.db_name.removeprefix(prefix): (sub.db_name, not sub.is_leaf)
            for sub in node.iter_subtree()
            if sub.path[0] != "sys"
        }

    lcols, rcols = [], []
    for ln, rn in zip(left_nodes, right_nodes, strict=True):
        lp, rp = paths(ln), paths(rn)
        if {(k, s) for k, (_, s) in lp.items()} != {(k, s) for k, (_, s) in rp.items()}:
            return None, None
        for rel, (col, sub) in lp.items():
            if not sub:
                lcols.append(col)
                rcols.append(rp[rel][0])
    return lcols, rcols


def merge_root_mapping(
    left_roots: Iterable[str], right_roots: Iterable[str], prefix: str
) -> dict[str, str]:
    used = set(left_roots)
    roots = dict.fromkeys(right_roots)
    mapping = {}
    for root in roots:
        target = root
        if root in used:
            base = prefix if root in prefix else prefix + root
            target = base
            suffix = 0
            while target in used or target in roots:
                suffix += 1
                target = f"{base}_{suffix}"
        mapping[root] = target
        used.add(target)
    return mapping
