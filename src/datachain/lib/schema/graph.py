r"""Single-pass compiled schema graph (``SchemaGraph`` / ``SchemaNode``).

Invariants:
- Frozen physical naming: ``db_name`` uses ``DEFAULT_DELIMITER`` (``"__"``) and
  ``tag_col(prefix)`` produces ``f"{prefix}__{TYPE_TAG_FIELD}"``.
- Tree-nesting ``_type_tag`` invariant: on every valid row, an active child
  ``_type_tag`` implies every enclosing ``_type_tag`` is active (absent
  enclosing models/arms always carry NULL/empty descendants; an active parent
  may legitimately have an absent optional child). Checking the innermost
  guard via ``node_presence_expr()`` in ``datachain.query.schema_sql`` therefore
  suffices when gating writes or reading nested scalars.
- ``SchemaNode.is_nullable()`` is ``True`` only for nullable scalars (never
  containers, since warehouse backends like ClickHouse forbid ``Nullable(Array/Map)``).
- ``SchemaNode`` and ``SchemaGraph`` are ``frozen=True, slots=True, eq=False``
  for identity hashing and O(1) equality.
- ASCII case-insensitive leaf collisions are tracked in ``db_collisions`` and
  enforced via ``validate_signal_names`` / ``SchemaGraph.validate_collisions``.
"""

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple

from pydantic import BaseModel

from datachain.lib.data_model import (
    DEFAULT_DELIMITER,
    TYPE_TAG_FIELD,
    DataType,
    UnionLayout,
    arm_for_tag,
    arm_selector,
    inherits_added_field,
    is_nullable_scalar,
    resolve_added_columns_origin,
    union_layout,
    unwrap_optional,
)
from datachain.lib.model_store import ModelStore
from datachain.lib.utils import DataChainColumnError, DataChainParamsError


class SignalSchemaError(DataChainParamsError):
    pass


class SignalSchemaWarning(RuntimeWarning):
    pass


class SignalResolvingError(SignalSchemaError):
    def __init__(self, path: list[str] | None, msg: str):
        self._path = path
        self._msg = msg
        if path:
            msg = f"cannot resolve signal name '{'.'.join(path)}': {msg}"
        super().__init__(msg)

    def __reduce__(self):
        return self.__class__, (self._path, self._msg)


class AmbiguousSignalError(SignalResolvingError):
    def __init__(self, path: list[str] | None, msg: str, owner: str | None = None):
        self.owner = owner
        super().__init__(path, msg)

    def __reduce__(self):
        return self.__class__, (self._path, self._msg, self.owner)


class SetupError(SignalSchemaError):
    def __init__(self, name: str, msg: str):
        self._name = name
        self._msg = msg
        super().__init__(f"cannot setup value '{name}': {msg}")

    def __reduce__(self):
        return self.__class__, (self._name, self._msg)


class SignalResolvingTypeError(SignalResolvingError):
    def __init__(self, method: str, field: Any, supported_types: str = "`str` type"):
        self._method = method
        msg = (
            field
            if isinstance(field, str)
            else (
                f"{method} supports only {supported_types}"
                f" while '{field!r}' has type '{type(field).__name__}'"
            )
        )
        super().__init__(None, msg)

    def __reduce__(self) -> tuple[type, tuple]:
        return self.__class__, (self._method, self._msg)


class SignalRemoveError(SignalSchemaError):
    def __init__(self, path: list[str] | None, msg: str):
        self._path = path
        self._msg = msg
        name = f" '{'.'.join(path)}'" if path else ""
        super().__init__(f"cannot remove signal name{name}: {msg}")

    def __reduce__(self):
        return self.__class__, (self._path, self._msg)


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
        if not (allow_sys and name == "sys") and folded == "sys":
            raise DataChainColumnError(
                name, "reserved 'sys' signal cannot be defined by user"
            )


def validate_top_level_name(
    name: Any,
    op: str,
    kind: str,
    *,
    noun: str = "column",
    require_identifier: bool = False,
    reject_whitespace: bool = False,
) -> None:
    """Validate an operation's top-level output/index signal name."""
    if not isinstance(name, str):
        raise DataChainParamsError(f"Invalid {kind} {noun} name for {op}: {name!r}")
    cf = ascii_lower(name)
    if cf in ("sys", "_custom_types") or cf.startswith(
        ("sys.", f"sys{DEFAULT_DELIMITER}")
    ):
        raise DataChainColumnError(
            name,
            f"{kind.capitalize()} {noun} name '{name}' is reserved for system {noun}s",
        )
    if (
        not name.strip()
        or (reject_whitespace and name != name.strip())
        or "." in name
        or DEFAULT_DELIMITER in name
        or (require_identifier and not name.isidentifier())
    ):
        raise DataChainParamsError(f"Invalid {kind} {noun} name for {op}: {name!r}")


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


def presence_matches(value: Any, arm: str | None) -> bool:
    """Whether a Python ``_type_tag`` value satisfies an optional/union guard."""
    if value is None or value == "":
        return False
    return arm is None or value == arm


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
    def tag_dotted(self) -> str:
        return dotted_tag_col(".".join(self.owner_path))

    @property
    def presence(self) -> ReadGuard:
        return (self.tag_db_col, self.arm_tag if self.is_multiarm else None)

    def matches_tag(self, value: Any) -> bool:
        return arm_for_tag(self.owner_layout, value) is self.arm_type


@dataclass(frozen=True, slots=True)
class PromotedTag:
    """Synthesized tag spec when lifting a nested model to a top-level optional."""

    source_col: str
    arm_tag: str
    match_arm: str | None

    @property
    def col_suffix(self) -> str:
        return tag_col("")


def _added_file_owner(
    raw_name: str,
    typ: Any,
    parent_owner: type[BaseModel] | None,
) -> type[BaseModel] | None:
    if (
        parent_owner is not None
        and (orig := resolve_added_columns_origin(parent_owner)) is not None
        and raw_name in orig._ADDED_COLUMNS
        and inherits_added_field(parent_owner, raw_name)
        and typ == orig.model_fields[raw_name].annotation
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
    arm_tag: str | None = None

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
    def tag_node(self) -> "SchemaNode | None":
        return self.children[0] if self.is_tagged_root else None

    @property
    def presence(self) -> KeyPresence:
        return g.presence if (g := self.innermost_guard) is not None else None

    @property
    def data_children(self) -> tuple["SchemaNode", ...]:
        return self.children[1:] if self.is_tagged_root else self.children

    @property
    def logical_path(self) -> tuple[str, ...]:
        return self.path[:-1] if self.is_type_tag else self.path

    @property
    def enclosing_guards(self) -> tuple[ArmGuard, ...]:
        return self.guards[:-1] if self.kind == "optional_model" else self.guards

    @property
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

    def promoted_tag(self) -> PromotedTag | None:
        """Tag spec when promoting a required model out of an optional parent."""
        if self.kind != "model" or self.model_cls is None:
            return None
        if (guard := self.enclosing_guard) is None:
            return None
        source_col, match_arm = guard.presence
        return PromotedTag(source_col, arm_selector(self.model_cls), match_arm)

    @property
    def innermost_guard(self) -> ArmGuard | None:
        return self.guards[-1] if self.guards else None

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


def _build_node(
    all_nodes: list[Any],
    raw_name: str,
    typ: Any,
    parent_path: tuple[str, ...],
    parent_db: str,
    depth: int,
    is_hidden: bool,
    owner: type[BaseModel] | None,
    guards: tuple[ArmGuard, ...],
    tag_kind: NodeKind | None = None,
    arm_tag: str | None = None,
) -> SchemaNode:
    seg = tuple(raw_name.split("."))
    path = parent_path + seg
    seg_db = DEFAULT_DELIMITER.join(seg)
    db_name = f"{parent_db}{DEFAULT_DELIMITER}{seg_db}" if parent_db else seg_db

    kind, layout, fr = _classify_node(typ, tag_kind)
    if kind == "optional_model":
        assert layout is not None and fr is not None
        guards = (
            *guards,
            ArmGuard(path, tag_col(db_name), arm_selector(fr), layout, fr),
        )

    pos = len(all_nodes)
    all_nodes.append(None)
    child_nodes: list[SchemaNode] = []
    if kind == "union":
        assert layout is not None
        child_nodes.append(
            _build_node(
                all_nodes,
                TYPE_TAG_FIELD,
                str | None,
                path,
                db_name,
                depth + 1,
                is_hidden,
                None,
                guards,
                "union_tag",
            )
        )
        for arm in layout.arms:
            aname = arm_selector(arm)
            ag = ArmGuard(path, tag_col(db_name), aname, layout, arm)
            child_nodes.append(
                _build_node(
                    all_nodes,
                    aname,
                    arm,
                    path,
                    db_name,
                    depth + 1,
                    is_hidden,
                    owner,
                    (*guards, ag),
                )
            )
    elif fr is not None:
        if kind == "optional_model":
            child_nodes.append(
                _build_node(
                    all_nodes,
                    TYPE_TAG_FIELD,
                    str | None,
                    path,
                    db_name,
                    depth + 1,
                    is_hidden,
                    None,
                    guards[:-1],
                    "optional_tag",
                    guards[-1].arm_tag,
                )
            )
        hidden = getattr(fr, "_hidden_fields", None) or ()
        for fname, finfo in fr.model_fields.items():
            child_nodes.append(
                _build_node(
                    all_nodes,
                    fname,
                    finfo.annotation,
                    path,
                    db_name,
                    depth + 1,
                    is_hidden or fname in hidden,
                    fr,
                    guards,
                )
            )

    children = tuple(child_nodes)
    node = SchemaNode(
        kind,
        path,
        raw_name,
        ".".join(path),
        db_name,
        typ,
        depth,
        is_hidden,
        fr,
        guards,
        children,
        _added_file_owner(raw_name, typ, owner) if kind == "leaf" else None,
        {c.raw_name: c for c in children if not c.is_type_tag},
        arm_tag,
    )
    all_nodes[pos] = node
    return node


@dataclass(frozen=True, slots=True, eq=False)
class SchemaGraph:
    """Single-pass compiled view of ``SignalSchema.values``."""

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
            name: _build_node(all_nodes, name, typ, (), "", 0, False, None, ())
            for name, typ in values.items()
        }
        by_dotted: dict[str, SchemaNode] = {}
        by_db: dict[str, SchemaNode] = {}
        by_db_lower: dict[str, SchemaNode] = {}
        leaf_ci: dict[str, SchemaNode] = {}
        nonleaf_roots_ci = {
            ascii_lower(r.db_name): r for r in roots.values() if not r.is_leaf
        }
        all_leaves: list[SchemaNode] = []
        tagged_roots: list[SchemaNode] = []
        added_file_nodes: list[SchemaNode] = []
        db_collisions: list[tuple[SchemaNode, SchemaNode]] = []
        for node in all_nodes:
            by_dotted[node.dotted] = node
            folded = ascii_lower(node.db_name)
            if node.is_tagged_root:
                tagged_roots.append(node)
            if (
                other := nonleaf_roots_ci.get(folded)
            ) is not None and other is not node:
                db_collisions.append((other, node))
            if node.is_leaf:
                all_leaves.append(node)
                prev = leaf_ci.setdefault(folded, node)
                if prev is not node:
                    db_collisions.append((prev, node))
                if node.added_file_owner is not None:
                    added_file_nodes.append(node)
            prio = (node.is_leaf, -node.depth)
            for idx, key in ((by_db, node.db_name), (by_db_lower, folded)):
                if (cur := idx.get(key)) is None or prio > (cur.is_leaf, -cur.depth):
                    idx[key] = node
        return cls(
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
            self.by_dotted.get(".".join(g.owner_path))
            if g
            else (node if node.is_multiarm_union else None)
        )

    def promoted_model_tags(
        self, roots: Iterable[str] | None = None
    ) -> list[tuple[str, str, str]]:
        """Return ``(root_key, tag_db_col, arm_tag)`` for required root models."""
        allowed = None if roots is None else set(roots)
        return [
            (n.path[0], tag_col(n.db_name), arm_selector(n.model_cls))
            for n in self.roots.values()
            if n.kind == "model"
            and n.model_cls is not None
            and (allowed is None or n.raw_name in allowed)
        ]

    def validate_collisions(self, *, with_sys: bool = False) -> None:
        """Raise DataChainColumnError if any two leaves share a physical DB column."""
        for first, second in self.db_collisions:
            a, b = ".".join(first.logical_path), ".".join(second.logical_path)
            raise DataChainColumnError(
                b, f"maps to the same export column as '{a}'; rename one of the columns"
            )
        sys_root = self.roots.get("sys")
        if with_sys and (sys_root is None or sys_root.is_leaf):
            for cf in ("sys", "sys__id", "sys__rand"):
                if (node := self.by_db_lower.get(cf)) is not None:
                    sys_col = cf.replace(DEFAULT_DELIMITER, ".")
                    raise DataChainColumnError(
                        node.dotted,
                        f"maps to the same export column as '{sys_col}'; "
                        "rename one of the columns",
                    )

    def select_paths_for_db_cols(self, db_cols: set[str]) -> list[str]:
        """Minimal logical dotted paths covering physical columns in ``db_cols``."""
        paths: dict[str, None] = {}
        for node in self.all_leaves:
            if node.db_name not in db_cols:
                continue
            if node.is_type_tag:
                owner = self.by_dotted[".".join(node.logical_path)]
                if any(
                    lf is not node and lf.db_name in db_cols
                    for lf in owner.iter_leaves()
                ):
                    continue
                target = owner
            else:
                target = self.multiarm_root_for(node) or node
            paths[target.dotted] = None
        return list(paths)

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
    collides: Callable[[str, str, bool], bool] | None = None,
    commit: Callable[[str, str], None] | None = None,
) -> dict[str, str]:
    left_ci = {ascii_lower(r) for r in left_roots}
    roots = list(dict.fromkeys(right_roots))
    used = left_ci | {ascii_lower(r) for r in roots}
    pending: list[tuple[str, bool]] = []
    for root in roots:
        hit = ascii_lower(root) in left_ci or (
            collides is not None and collides(root, root, True)
        )
        if not hit and commit is not None:
            commit(root, root)
        pending.append((root, hit))
    mapping: dict[str, str] = {}
    for root, hit in pending:
        target = root
        if hit:
            base = prefix if root in prefix else prefix + root
            target, suffix = base, 0
            while ascii_lower(target) in used or (
                collides is not None and collides(root, target, False)
            ):
                suffix += 1
                target = f"{base}_{suffix}"
            used.add(ascii_lower(target))
            if commit is not None:
                commit(root, target)
        mapping[root] = target
    return mapping


# ── Path, union-arm, C(...), and key resolution ──────────────────────────────


def is_col_ref(ref: Any) -> bool:
    """Return True for a signal name string or a ``Column`` reference."""
    return isinstance(ref, str) or (
        hasattr(ref, "__dict__") and "_signal_name" in ref.__dict__
    )


def extract_col_ref(ref: Any) -> tuple[str, bool]:
    """Return ``(raw_name, is_bound_column)`` for a string or ``Column`` ref."""
    if isinstance(ref, str):
        return ref, False
    raw = ref.__dict__.get("_signal_name") or ref.name
    return raw, bool(ref.__dict__.get("_bound", False))


def _unpack_ref(ref: Any, allow_dunder: bool | None) -> tuple[str, bool]:
    return (
        extract_col_ref(ref)[0],
        (not isinstance(ref, str)) if allow_dunder is None else allow_dunder,
    )


def _iter_prefixes(
    mapping: Mapping[str, SchemaNode],
    path: str,
    sep: str,
    *,
    require_rem: bool = False,
) -> Iterator[tuple[SchemaNode, str]]:
    if not require_rem and (exact := mapping.get(path)) is not None:
        yield exact, ""
    sep_len = len(sep)
    end = len(path)
    while (idx := path.rfind(sep, 0, end)) != -1:
        if (
            (cand := mapping.get(path[:idx])) is not None
            and not cand.is_leaf
            and (rem := path[idx + sep_len :])
        ):
            yield cand, rem
        end = idx + sep_len - 1


def _walk_from(cur: SchemaNode, rem: str, sep: str) -> SchemaNode | None:
    if not rem:
        return cur
    for hit, rem_after in _iter_prefixes(cur.children_by_name, rem, sep):
        if (found := _walk_from(hit, rem_after, sep)) is not None:
            return found
    if not cur.is_multiarm_union:
        return None
    matches = [
        a
        for a in cur.data_children
        if next(_iter_prefixes(a.children_by_name, rem, sep), None) is not None
    ]
    if len(matches) > 1:
        names = ", ".join(m.raw_name for m in matches)
        raise AmbiguousSignalError(
            [rem.split(sep, 1)[0]],
            f"is ambiguous across union arms ({names}); reference it with a "
            "type-qualified path like '<signal>.<ArmType>' or "
            "'<signal>.<ArmType>.<field>'",
            owner=cur.dotted,
        )
    return _walk_from(matches[0], rem, sep) if matches else None


def _walk_sep(graph: SchemaGraph, path: str, sep: str) -> SchemaNode | None:
    for root, rem in _iter_prefixes(graph.roots, path, sep, require_rem=True):
        if (found := _walk_from(root, rem, sep)) is not None:
            return found
    return None


def lookup_node(
    graph: SchemaGraph,
    ref: Any,
    *,
    allow_dunder: bool | None = None,
) -> SchemaNode | None:
    """Return the ``SchemaNode`` matching ``ref``, or ``None`` if absent."""
    name, dunder = _unpack_ref(ref, allow_dunder)
    if (node := graph.by_dotted.get(name)) is not None:
        return node
    if "." in name:
        if (hit := _walk_sep(graph, name, ".")) is not None:
            return hit
        head, _, tail = name.partition(".")
        if (
            dunder
            and DEFAULT_DELIMITER in head
            and head not in graph.roots
            and (prefix := lookup_node(graph, head, allow_dunder=True)) is not None
        ):
            return _walk_from(prefix, tail, ".")
        return None
    if dunder and DEFAULT_DELIMITER in name:
        return graph.by_db.get(name) or _walk_sep(graph, name, DEFAULT_DELIMITER)
    return None


def multiarm_root_error(name: str, node: SchemaNode) -> DataChainColumnError | None:
    if not node.is_tagged_root:
        return None
    hint = (
        "a multi-arm Union signal has no single column; reference "
        "a specific arm (e.g. C('col.int')) or a scalar key instead"
        if node.is_multiarm_union
        else "an Optional model signal has no single column; reference "
        "a nested field (e.g. C('addr.city')) or use func.isnone"
    )
    return DataChainColumnError(name, hint)


def type_tag_error(name: str) -> DataChainColumnError:
    return DataChainColumnError(
        name, "internal _type_tag column cannot be selected directly"
    )


def scalar_column_error(name: str, node: SchemaNode) -> DataChainColumnError:
    if (err := multiarm_root_error(name, node)) is not None:
        return err
    return DataChainColumnError(
        name,
        f"model signal '{node.dotted}' has no single column; "
        "reference a nested field instead",
    )


def resolve_node(
    graph: SchemaGraph,
    ref: Any,
    *,
    allow_dunder: bool | None = None,
    allow_subtree: bool = True,
    allow_tagged_root: bool = True,
) -> SchemaNode:
    """Resolve ``ref`` in ``graph``, enforcing type-tag, subtree, and naming rules."""
    name, dunder = _unpack_ref(ref, allow_dunder)
    node = lookup_node(graph, name, allow_dunder=dunder)
    if node is not None:
        if node.is_type_tag:
            raise type_tag_error(name)
        if (not allow_tagged_root or not allow_subtree) and (
            err := multiarm_root_error(name, node)
        ) is not None:
            raise err
        if not allow_subtree and not node.is_leaf:
            raise SignalResolvingError([name], "is not found")
        return node

    parts = name.split(".") if "." in name else [name]
    if not dunder and "." not in name and DEFAULT_DELIMITER in name:
        try:
            cand = lookup_node(graph, name, allow_dunder=True)
        except AmbiguousSignalError:
            cand = None
        if cand is not None:
            if cand.is_type_tag:
                raise type_tag_error(name)
            raise SignalResolvingError(
                parts, f"is not found (did you mean '{cand.dotted}'?)"
            )
    raise SignalResolvingError(parts, "is not found")


def resolve_col_ref(graph: SchemaGraph, col: Any) -> SchemaNode | None:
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


def reject_union_keys(
    graph: SchemaGraph,
    keys: str | Sequence[str],
    op: str,
    *,
    allow_missing: bool = False,
) -> None:
    """Reject multi-arm Union roots, arms, or enclosing models as diff/delta keys."""
    for key in (keys,) if isinstance(keys, str) else keys:
        node = lookup_node(graph, key) if allow_missing else resolve_node(graph, key)
        if node is not None and (
            (root := graph.multiarm_root_for(node)) is not None
            or any(s.is_multiarm_union for s in node.iter_subtree())
        ):
            raise DataChainColumnError(
                root.dotted if root is not None else key,
                f"a Union cannot be a {op} key: its inactive arms are NULL"
                " and never compare equal; key on another column",
            )


class SubtreePairing(NamedTuple):
    """Paired leaf nodes and optional-model presence across two schema subtrees."""

    leaves: tuple[tuple[SchemaNode, SchemaNode], ...]
    presence_pairs: tuple[tuple[KeyPresence, KeyPresence], ...] = ()

    @property
    def db_pairs(self) -> list[tuple[str, str]]:
        return [(ln.db_name, rn.db_name) for ln, rn in self.leaves]

    @property
    def data_leaves(self) -> tuple[tuple[SchemaNode, SchemaNode], ...]:
        return tuple((ln, rn) for ln, rn in self.leaves if not ln.is_type_tag)


def pair_subtrees(
    left_node: SchemaNode,
    right_node: SchemaNode,
    *,
    exact_shape: bool = False,
) -> SubtreePairing | None:
    """Pair leaf nodes (and optional-model presence) under two schema subtrees."""

    def _collect(
        node: SchemaNode,
    ) -> tuple[dict[tuple[str, ...], SchemaNode], dict[tuple[str, ...], SchemaNode]]:
        depth = len(node.path)
        leaves: dict[tuple[str, ...], SchemaNode] = {}
        models: dict[tuple[str, ...], SchemaNode] = {}
        for sub in node.iter_subtree():
            rel = sub.path[depth:]
            if sub.is_leaf:
                if exact_shape or sub.kind != "optional_tag":
                    leaves[rel] = sub
            else:
                models[rel] = sub
        return leaves, models

    l_leaves, l_models = _collect(left_node)
    r_leaves, r_models = _collect(right_node)
    if l_leaves.keys() != r_leaves.keys() or (
        exact_shape and l_models.keys() != r_models.keys()
    ):
        return None
    presence_pairs: list[tuple[KeyPresence, KeyPresence]] = []
    if not (left_node.is_leaf and right_node.is_leaf):
        if left_node.guards or right_node.guards:
            presence_pairs.append((left_node.presence, right_node.presence))
        if not exact_shape:
            opt_rels = {
                rel
                for models in (l_models, r_models)
                for rel, m in models.items()
                if rel and m.kind == "optional_model"
            }
            for rel in sorted(opt_rels):
                presence_pairs.append(
                    (
                        l_models[rel].presence if rel in l_models else None,
                        r_models[rel].presence if rel in r_models else None,
                    )
                )
    return SubtreePairing(
        tuple((ln, r_leaves[rel]) for rel, ln in l_leaves.items()),
        tuple(presence_pairs),
    )


def pair_keys(
    left: SchemaGraph,
    on: Sequence[str],
    right: SchemaGraph,
    right_on: Sequence[str],
) -> tuple[list[tuple[str, str]], list[tuple[KeyPresence, KeyPresence]]]:
    """Pair key leaf DB columns and presence specs across two schemas."""
    pairs: list[tuple[str, str]] = []
    presence: list[tuple[KeyPresence, KeyPresence]] = []
    for lk, rk in zip(on, right_on, strict=True):
        paired = pair_subtrees(resolve_node(left, lk), resolve_node(right, rk))
        if paired is None:
            raise DataChainParamsError(
                f"'on' key {lk!r} and 'right_on' key {rk!r} have different"
                " fields; the key must have the same shape on both sides"
            )
        pairs.extend(paired.db_pairs)
        presence.extend(paired.presence_pairs)
    return pairs, presence


def common_keys(
    left: SchemaGraph, right: SchemaGraph
) -> tuple[list[tuple[str, str]], list[tuple[KeyPresence, KeyPresence]]]:
    """Common DB key pairs and optional/union presence specs across two schemas."""
    other_cols = {n.db_name for n in right.all_leaves}
    common = [n.db_name for n in left.all_leaves if n.db_name in other_cols]
    if not common:
        return [], []
    dropped: set[str] = set()
    extra: list[tuple[str, str]] = []
    presence: list[tuple[KeyPresence, KeyPresence]] = []
    for name in sorted(left.roots.keys() & right.roots.keys()):
        paired = pair_subtrees(left.roots[name], right.roots[name])
        if paired is None or not paired.presence_pairs:
            continue
        dropped.update(s.db_name for s in left.roots[name].iter_leaves())
        dropped.update(s.db_name for s in right.roots[name].iter_leaves())
        extra.extend(paired.db_pairs)
        presence.extend(paired.presence_pairs)
    return [(c, c) for c in common if c not in dropped] + extra, presence
