r"""Path, union-arm, ``C(...)``, DB-column, and key resolution over ``SchemaGraph``.

Invariants:
- An explicit top-level signal named ``o__v`` always wins over nested ``o.v``.
- In ``_walk_union``, matching an arm's type selector wins over a field of the
  same name on a sibling arm; a field matching multiple arms raises
  ``AmbiguousSignalError``.
- ``resolve_col_ref`` returns ``None`` for columns absent from ``graph``
  (synthetic / external columns).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.schema import DEFAULT_DELIMITER, Column

from .errors import (
    AmbiguousSignalError,
    SignalResolvingError,
    SignalResolvingTypeError,
)
from .graph import KeyPresence, SchemaGraph, SchemaNode, ascii_lower


def extract_col_ref(ref: str | Column) -> tuple[str, bool]:
    """Return ``(raw_name, is_bound_column)`` for a string or ``Column`` ref."""
    if isinstance(ref, Column):
        raw = ref.__dict__.get("_signal_name") or ref.name
        return raw, bool(ref.__dict__.get("_bound", False))
    return ref, False


def _unpack_ref(ref: str | Column, allow_dunder: bool | None) -> tuple[str, bool]:
    if isinstance(ref, Column):
        return (
            extract_col_ref(ref)[0],
            True if allow_dunder is None else allow_dunder,
        )
    return ref, False if allow_dunder is None else allow_dunder


def _match_prefix(
    mapping: Mapping[str, SchemaNode],
    path: str,
    sep: str,
    *,
    require_rem: bool = False,
) -> tuple[SchemaNode | None, str]:
    if not require_rem and (exact := mapping.get(path)) is not None:
        return exact, ""
    best: SchemaNode | None = None
    best_idx = 0
    sep_len = len(sep)
    idx = path.find(sep)
    while idx != -1:
        if (cand := mapping.get(path[:idx])) is not None:
            best = cand
            best_idx = idx
        idx = path.find(sep, idx + 1)
    if best is not None:
        rem = path[best_idx + sep_len :]
        return (best, rem) if rem else (None, path)
    return None, path


def _walk_from(cur: SchemaNode | None, rem: str, sep: str) -> SchemaNode | None:
    """Walk ``rem`` from ``cur`` using ``sep``, resolving union arms and shorthands."""
    while cur is not None and rem:
        if cur.is_multiarm_union:
            hit, rem_after = _match_prefix(cur.children_by_name, rem, sep)
            if hit is not None:
                cur, rem = hit, rem_after
                continue
            matches = [
                a
                for a in cur.data_children
                if _match_prefix(a.children_by_name, rem, sep)[0] is not None
            ]
            if len(matches) > 1:
                candidates = tuple(m.raw_name for m in matches)
                names = ", ".join(candidates)
                raise AmbiguousSignalError(
                    [rem.split(sep, 1)[0]],
                    f"is ambiguous across union arms ({names}); reference it with a "
                    "type-qualified path like '<signal>.<ArmType>' or "
                    "'<signal>.<ArmType>.<field>'",
                    owner=cur.dotted,
                    candidates=candidates,
                )
            cur = matches[0] if matches else None
        else:
            cur, rem = _match_prefix(cur.children_by_name, rem, sep)
    return cur if not rem else None


def _walk_sep(graph: SchemaGraph, path: str, sep: str) -> SchemaNode | None:
    root, rem = _match_prefix(graph.roots, path, sep, require_rem=True)
    return _walk_from(root, rem, sep) if root is not None else None


def lookup_node(
    graph: SchemaGraph,
    ref: str | Column,
    *,
    allow_dunder: bool | None = None,
) -> SchemaNode | None:
    """Return the ``SchemaNode`` matching ``ref``, or ``None`` if absent.

    Raises ``AmbiguousSignalError`` if ``ref`` is an ambiguous union shorthand.
    """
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
            candidates = (
                prefix,
                *(
                    n
                    for n in graph.all_nodes
                    if n is not prefix and not n.is_leaf and n.db_name == head
                ),
            )
            return next(
                (
                    hit
                    for cand in candidates
                    if (hit := _walk_from(cand, tail, ".")) is not None
                ),
                None,
            )
        return None
    if dunder and DEFAULT_DELIMITER in name:
        return graph.by_db.get(name) or _walk_sep(graph, name, DEFAULT_DELIMITER)
    return None


def multiarm_root_error(name: str, node: SchemaNode) -> DataChainColumnError | None:
    """Error for referencing a tagged union or Optional model root as a single
    scalar column, else ``None``."""
    if not node.is_tagged_root:
        return None
    if node.is_multiarm_union:
        hint = (
            "a multi-arm Union signal has no single column; reference "
            "a specific arm (e.g. C('col.int')) or a scalar key instead"
        )
    else:
        hint = (
            "an Optional model signal has no single column; reference "
            "a nested field (e.g. C('addr.city')) or use func.isnone"
        )
    return DataChainColumnError(name, hint)


def type_tag_error(name: str) -> DataChainColumnError:
    return DataChainColumnError(
        name, "internal _type_tag column cannot be selected directly"
    )


def resolve_node(
    graph: SchemaGraph,
    ref: str | Column,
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


def scalar_column_error(name: str, node: SchemaNode) -> DataChainColumnError:
    """Error for referencing a non-leaf node (union, Optional, or model) as a scalar."""
    if (err := multiarm_root_error(name, node)) is not None:
        return err
    return DataChainColumnError(
        name,
        f"model signal '{node.dotted}' has no single column; "
        "reference a nested field instead",
    )


def resolve_col_ref(graph: SchemaGraph, col: Column) -> SchemaNode | None:
    """Resolve a ``C(...)`` expression node; returns ``None`` if unknown (preserving
    legacy behavior for unknown columns like ``Column('nope')``), or raises
    ``DataChainColumnError`` / ``SignalResolvingError`` if referencing a non-leaf
    node, internal ``_type_tag``, or nonexistent path colliding with an existing DB
    column."""
    raw, _ = extract_col_ref(col)
    node = lookup_node(graph, col)
    if node is None:
        if (hit := graph.by_db_lower.get(ascii_lower(col.name))) is None:
            return None
        if not hit.is_type_tag and ("." in raw or len(hit.path) > 1):
            raise SignalResolvingError(
                raw.split(".") if "." in raw else [raw], "is not found"
            )
        node = hit
    if node.is_type_tag:
        raise type_tag_error(raw)
    if node.is_leaf:
        return node
    raise scalar_column_error(raw, node)


def resolve_leaf_db_cols(
    graph: SchemaGraph, *names: str, atomic_unions: bool = False
) -> list[str]:
    """Leaf DB column names for user-facing signal paths (no throwaway schema)."""
    seen: set[str] = set()
    cols: list[str] = []
    for name in names:
        if not isinstance(name, str):
            raise SignalResolvingTypeError("select()", name)
        node = resolve_node(graph, name)
        if atomic_unions:
            node = graph.multiarm_root_for(node) or node
        for sub in node.iter_leaves():
            if sub.db_name not in seen:
                seen.add(sub.db_name)
                cols.append(sub.db_name)
    return cols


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
        if node is None:
            continue
        if (root := graph.multiarm_root_for(node)) is not None or any(
            s.is_multiarm_union for s in node.iter_subtree()
        ):
            raise DataChainColumnError(
                root.dotted if root is not None else key,
                f"a Union cannot be a {op} key: its inactive arms are NULL"
                " and never compare equal; key on another column",
            )


@dataclass(frozen=True, slots=True)
class SubtreePairing:
    """Paired leaf nodes and optional-model presence across two schema subtrees."""

    leaves: tuple[tuple[SchemaNode, SchemaNode], ...]
    presence_pairs: tuple[tuple[KeyPresence, KeyPresence], ...] = ()
    models: tuple[tuple[SchemaNode, SchemaNode], ...] = ()

    @property
    def db_pairs(self) -> list[tuple[str, str]]:
        return [(ln.db_name, rn.db_name) for ln, rn in self.leaves]


def pair_subtrees(
    left_node: SchemaNode,
    right_node: SchemaNode,
    *,
    exact_shape: bool = False,
) -> SubtreePairing | None:
    """Pair leaf nodes (and optional-model presence) under two schema subtrees by
    logical relative path; returns ``None`` when the shapes differ."""

    def _collect(
        node: SchemaNode,
    ) -> tuple[
        dict[tuple[str, ...], SchemaNode],
        dict[tuple[str, ...], SchemaNode],
        set[tuple[str, ...]],
    ]:
        depth = len(node.path)
        leaves: dict[tuple[str, ...], SchemaNode] = {}
        models: dict[tuple[str, ...], SchemaNode] = {}
        opt_rels: set[tuple[str, ...]] = set()
        for sub in node.iter_subtree():
            rel = sub.path[depth:]
            if sub.is_leaf:
                if not exact_shape and sub.kind == "optional_tag":
                    opt_rels.add(rel[:-1])
                else:
                    leaves[rel] = sub
            else:
                models[rel] = sub
        return leaves, models, opt_rels

    l_leaves, l_models, l_opts = _collect(left_node)
    r_leaves, r_models, r_opts = _collect(right_node)
    if l_leaves.keys() != r_leaves.keys() or (
        exact_shape and l_models.keys() != r_models.keys()
    ):
        return None
    opt_rels = sorted(l_opts | r_opts)
    pres: list[tuple[KeyPresence, KeyPresence]] = []
    if not (left_node.is_leaf and right_node.is_leaf):
        if left_node.guards or right_node.guards:
            pres.append((left_node.presence, right_node.presence))
        for rel in opt_rels:
            if rel:
                pres.append(
                    (
                        l_models[rel].presence if rel in l_models else None,
                        r_models[rel].presence if rel in r_models else None,
                    )
                )
    return SubtreePairing(
        leaves=tuple((ln, r_leaves[rel]) for rel, ln in l_leaves.items()),
        presence_pairs=tuple(pres),
        models=tuple(
            (lm, r_models[rel]) for rel, lm in l_models.items() if rel in r_models
        ),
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
        raise DataChainParamsError("subtract(): no common columns")
    dropped: set[str] = set()
    extra: list[tuple[str, str]] = []
    presence: list[tuple[KeyPresence, KeyPresence]] = []
    for name in sorted(left.values.keys() & right.values.keys()):
        paired = pair_subtrees(left.roots[name], right.roots[name])
        if paired is None or not paired.presence_pairs:
            continue
        dropped.update(s.db_name for s in left.roots[name].iter_leaves())
        dropped.update(s.db_name for s in right.roots[name].iter_leaves())
        extra.extend(paired.db_pairs)
        presence.extend(paired.presence_pairs)
    signals = [(c, c) for c in common if c not in dropped] + extra
    return signals, presence
