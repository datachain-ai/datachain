from collections.abc import Sequence

from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.schema import DEFAULT_DELIMITER, Column, ColumnMeta

from .errors import SignalResolvingError
from .graph import KeyPresence, SchemaGraph, SchemaNode, pair_key_nodes


def _select_union_arm(
    union_node: SchemaNode, segment: str
) -> tuple[SchemaNode | None, int]:
    """Select the single arm of ``union_node`` matching ``segment`` by arm name
    (consuming it) or unique model field name (not consuming it)."""
    arms = [c for c in union_node.children if not c.is_type_tag]
    for arm_node in arms:
        if arm_node.raw_name == segment:
            return arm_node, 1
    matches = [
        arm_node
        for arm_node in arms
        if arm_node.model_cls is not None and segment in arm_node.model_cls.model_fields
    ]
    if len(matches) > 1:
        names = ", ".join(m.raw_name for m in matches)
        raise SignalResolvingError(
            [segment],
            f"is ambiguous across union arms ({names}); reference it with a "
            "type-qualified path like '<signal>.<ArmType>' or "
            "'<signal>.<ArmType>.<field>'",
        )
    if matches:
        return matches[0], 0
    return None, 0


def resolve_arm_node(graph: SchemaGraph, path: str) -> SchemaNode | None:
    """Resolve a readable union arm path (``block.name`` -> ``block.Text.name``).
    Returns the canonical ``SchemaNode`` only when at least one union arm was
    traversed/rewritten, else ``None``. Raises ``SignalResolvingError`` if
    ambiguous across arms."""
    parts = path.split(".") if "." in path else path.split(DEFAULT_DELIMITER)
    if len(parts) < 2:
        return None
    cur = graph.roots.get(parts[0])
    if cur is None:
        return None
    rewrote = False
    i = 1
    while i < len(parts):
        if cur.is_multiarm_union:
            arm_node, consumed = _select_union_arm(cur, parts[i])
            if arm_node is None:
                return None
            cur = arm_node
            rewrote = True
            i += consumed
        else:
            seg = parts[i]
            nxt = next(
                (c for c in cur.children if not c.is_type_tag and c.raw_name == seg),
                None,
            )
            if nxt is None:
                return None
            cur = nxt
            i += 1
    return cur if rewrote else None


def multiarm_root_error(
    graph: SchemaGraph, name: str, node: SchemaNode | None = None
) -> DataChainColumnError | None:
    """Error for referencing a tagged union or Optional model root as a single
    scalar column, else ``None``."""
    if node is None:
        dotted = name if "." in name else name.replace(DEFAULT_DELIMITER, ".")
        node = graph.by_dotted.get(dotted) or graph.node_by_db.get(
            ColumnMeta.to_db_name(name)
        )
    if node is None or not node.is_tagged_root:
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


def resolve_user_path(
    graph: SchemaGraph, name: str, *, allow_subtree: bool = True
) -> SchemaNode:
    """Resolve a user-facing signal path (``'file.path'``, ``'block.name'``, etc.)."""
    node = graph.by_dotted.get(name)
    if node is None and "." in name:
        node = resolve_arm_node(graph, name)
    if node is not None:
        if not allow_subtree and not node.is_leaf:
            if (err := multiarm_root_error(graph, name, node)) is not None:
                raise err
            raise SignalResolvingError([name], "is not found")
        return node

    if ("." in name or DEFAULT_DELIMITER not in name) and (
        err := multiarm_root_error(graph, name)
    ) is not None:
        raise err
    raise SignalResolvingError(
        name.split(".") if "." in name else [name], "is not found"
    )


def resolve_db_column(
    graph: SchemaGraph, db_name: str, *, with_subtree: bool = False
) -> SchemaNode:
    """Resolve an internal physical DB column name (e.g. ``file__path``)."""
    node = graph.by_dotted.get(db_name)
    if node is not None:
        if not with_subtree and not node.is_leaf:
            if (err := multiarm_root_error(graph, db_name, node)) is not None:
                raise err
            raise SignalResolvingError([db_name], "is not found")
        return node
    node = graph.leaf_by_db.get(db_name)
    if node is None and with_subtree:
        node = graph.node_by_db.get(db_name)
    if node is None:
        # Handle DB-style arm shorthand or dotted inputs passed internally.
        arm = resolve_arm_node(graph, db_name)
        if arm is not None and (with_subtree or arm.is_leaf):
            node = arm
        elif "." in db_name:
            cand = graph.by_dotted.get(db_name)
            if cand is not None and (with_subtree or cand.is_leaf):
                node = cand
            else:
                db_mapped = ColumnMeta.to_db_name(db_name)
                cand = graph.leaf_by_db.get(db_mapped)
                if cand is None and with_subtree:
                    cand = graph.node_by_db.get(db_mapped)
                node = cand
    if node is not None:
        return node
    if (err := multiarm_root_error(graph, db_name)) is not None:
        raise err
    raise SignalResolvingError([db_name], "is not found")


def resolve_col_ref(graph: SchemaGraph, col: Column) -> SchemaNode | None:
    """Resolve a ``C(...)`` expression node; returns ``None`` if unknown (preserving
    legacy behavior for unknown columns like ``Column('nope')``), or raises
    ``DataChainColumnError`` if referencing a multi-arm/optional root."""
    raw = getattr(col, "signal_name", col.name)
    node = graph.by_dotted.get(raw)
    if node is None and ("." in raw or DEFAULT_DELIMITER in raw):
        node = resolve_arm_node(graph, raw)
    if node is None:
        node = graph.leaf_by_db.get(col.name)
    if node is not None:
        if node.is_leaf:
            return node
        if (err := multiarm_root_error(graph, raw, node)) is not None:
            raise err
        return None
    if (err := multiarm_root_error(graph, raw)) is not None:
        raise err
    return None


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
        paired = pair_key_nodes(
            resolve_user_path(left, lk), resolve_user_path(right, rk)
        )
        if paired is None:
            raise DataChainParamsError(
                f"'on' key {lk!r} and 'right_on' key {rk!r} have different"
                " fields; the key must have the same shape on both sides"
            )
        pairs.extend(paired[0])
        presence.extend(paired[1])
    return pairs, presence


def common_keys(
    left: SchemaGraph, right: SchemaGraph
) -> tuple[list[tuple[str, str]], list[tuple[KeyPresence, KeyPresence]]]:
    """Common DB key pairs and optional/union presence specs across two schemas."""
    other_cols = {n.db_name for n in right.all_leaves}
    common = [n.db_name for n in left.all_leaves if n.db_name in other_cols]
    if not common:
        raise DataChainParamsError("subtract(): no common columns")
    signals = list(zip(common, common, strict=False))
    presence: list[tuple[KeyPresence, KeyPresence]] = []
    for name in sorted(left.values.keys() & right.values.keys()):
        paired = pair_key_nodes(left.roots[name], right.roots[name])
        if paired is None or not paired[1]:
            continue
        cols = {
            *(s.db_name for s in left.roots[name].iter_subtree() if s.is_leaf),
            *(s.db_name for s in right.roots[name].iter_subtree() if s.is_leaf),
        }
        signals = [(a, b) for a, b in signals if a not in cols] + paired[0]
        presence.extend(paired[1])
    return signals, presence
