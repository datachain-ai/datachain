from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.schema import DEFAULT_DELIMITER, Column, ColumnMeta

from .errors import SignalResolvingError
from .graph import KeyPresence, SchemaGraph, SchemaNode, is_file_owner, pair_key_nodes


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


def _match_seg(
    candidates: list[SchemaNode], rem: str, sep: str
) -> tuple[SchemaNode | None, str]:
    best: SchemaNode | None = None
    for cand in candidates:
        n = cand.raw_name
        if (rem == n or rem.startswith(n + sep)) and (
            best is None or len(n) > len(best.raw_name)
        ):
            best = cand
    if best is None:
        return None, rem
    return best, rem[len(best.raw_name) + len(sep) :]


def resolve_arm_node(
    graph: SchemaGraph, path: str, *, allow_dunder: bool = False
) -> SchemaNode | None:
    """Resolve a readable union arm path (``block.name`` -> ``block.Text.name``).
    Returns the canonical ``SchemaNode`` only when at least one union arm was
    traversed/rewritten, else ``None``. Raises ``SignalResolvingError`` if
    ambiguous across arms."""
    if "." in path:
        sep = "."
    elif allow_dunder and DEFAULT_DELIMITER in path:
        sep = DEFAULT_DELIMITER
    else:
        return None

    cur, rem = _match_seg(list(graph.roots.values()), path, sep)
    rewrote = False
    while cur is not None and rem:
        if cur.is_multiarm_union:
            arms = [c for c in cur.children if not c.is_type_tag]
            hit, rem_after = _match_seg(arms, rem, sep)
            if hit is not None:
                cur, rem, rewrote = hit, rem_after, True
                continue
            matches = [
                a
                for a in arms
                if _match_seg([c for c in a.children if not c.is_type_tag], rem, sep)[0]
                is not None
            ]
            if len(matches) > 1:
                _select_union_arm(cur, rem.split(sep, 1)[0])
            cur = matches[0] if matches else None
            rewrote = True
        else:
            cur, rem = _match_seg(
                [c for c in cur.children if not c.is_type_tag], rem, sep
            )
    return cur if cur is not None and rewrote else None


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
        if node.is_type_tag:
            raise DataChainColumnError(
                name, "internal _type_tag column cannot be selected directly"
            )
        if not allow_subtree and not node.is_leaf:
            if (err := multiarm_root_error(graph, name, node)) is not None:
                raise err
            raise SignalResolvingError([name], "is not found")
        return node

    if ("." in name or DEFAULT_DELIMITER not in name) and (
        err := multiarm_root_error(graph, name)
    ) is not None:
        raise err
    parts = name.split(".") if "." in name else [name]
    if (
        "." not in name
        and DEFAULT_DELIMITER in name
        and (cand := graph.leaf_by_db.get(name) or graph.node_by_db.get(name))
        is not None
    ):
        raise SignalResolvingError(
            parts, f"is not found (did you mean '{cand.dotted}'?)"
        )
    raise SignalResolvingError(parts, "is not found")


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
        arm = resolve_arm_node(graph, db_name, allow_dunder=True)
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
        node = resolve_arm_node(graph, raw, allow_dunder=True)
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


def resolve_mutate_targets(
    graph: SchemaGraph, names: Iterable[str]
) -> dict[str, SchemaNode]:
    """Resolve all nested/arm targets in ``names`` for ``mutate()``."""
    targets: dict[str, SchemaNode] = {}
    for name in names:
        if name in graph.roots or not ColumnMeta.is_nested(name):
            continue
        try:
            node = resolve_arm_node(
                graph, name, allow_dunder=True
            ) or resolve_db_column(graph, name, with_subtree=True)
        except SignalResolvingError as err:
            raise ValueError(
                f"Creating new nested columns directly is not allowed: {name}"
            ) from err
        if node.is_type_tag:
            raise DataChainColumnError(
                name, f"Mutating internal type tag column '{name}' is not allowed"
            )
        targets[name] = node
    return targets


def validate_mutate_plan(
    graph: SchemaGraph,
    args_map: Mapping[str, Any],
    targets: Mapping[str, SchemaNode],
) -> None:
    """Reject duplicate targets, duplicate renames, and parent/field overlaps."""
    seen: dict[str, str] = {}
    renamed: dict[str, str] = {}
    touched: list[tuple[tuple[str, ...], str]] = []
    for name, value in args_map.items():
        if (node := targets.get(name)) is not None:
            if (prev := seen.setdefault(node.db_name, name)) != name:
                msg = f"Duplicate mutate target '{node.dotted}' from '{prev}'/{name!r}"
                raise DataChainColumnError(name, msg)
            path = node.path
        else:
            path = (name,)
        touched.append((path, name))
        if isinstance(value, Column) and (src := value.signal_name) in graph.roots:
            if (prev := renamed.setdefault(src, name)) != name:
                raise DataChainColumnError(
                    name, f"Cannot rename '{src}' twice (already renamed to '{prev}')"
                )
            touched.append(((src,), src))
    for i, (p1, n1) in enumerate(touched):
        for p2, n2 in touched[i + 1 :]:
            short, long_ = (p1, p2) if len(p1) < len(p2) else (p2, p1)
            if len(short) < len(long_) and long_[: len(short)] == short:
                parent, child = (n1, n2) if len(p1) < len(p2) else (n2, n1)
                raise DataChainColumnError(
                    parent, f"Cannot modify both '{parent}' and '{child}' in mutate()"
                )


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


def _has_file_union(node: SchemaNode) -> bool:
    return is_file_owner(node.model_cls) or (
        node.is_multiarm_union
        and any(not c.is_type_tag and is_file_owner(c.model_cls) for c in node.children)
    )


def _suggest_file_paths(root: SchemaNode, prefix: str) -> list[str]:
    if _has_file_union(root):
        return [prefix]
    return [
        path
        for c in root.children
        if not c.is_type_tag
        for path in _suggest_file_paths(c, f"{prefix}.{c.raw_name}")
    ]


def resolve_file_export_arms(
    graph: SchemaGraph, signal: str | Column
) -> tuple[str, list[SchemaNode]]:
    """Resolve ``to_storage(signal=...)`` to ``(iter_signal, file_arm_nodes)``."""
    if isinstance(signal, Column):
        sig_name = signal.signal_name
        arm = (
            resolve_arm_node(graph, sig_name, allow_dunder=True)
            if "." in sig_name or DEFAULT_DELIMITER in sig_name
            else None
        )
        node = (
            graph.by_dotted.get(sig_name)
            or arm
            or resolve_db_column(graph, signal.name, with_subtree=True)
        )
    else:
        sig_name = signal
        node = resolve_user_path(graph, signal, allow_subtree=True)

    arms = (
        [c for c in node.children if not c.is_type_tag and is_file_owner(c.model_cls)]
        if node.is_multiarm_union
        else ([node] if is_file_owner(node.model_cls) else [])
    )
    if arms:
        return sig_name, arms

    suggestions = [
        p
        for c in node.children
        if not c.is_type_tag
        for p in _suggest_file_paths(c, f"{sig_name}.{c.raw_name}")
    ]
    hint = f"; did you mean {', '.join(suggestions)}?" if suggestions else ""
    raise DataChainParamsError(f"Signal '{sig_name}' is not a file{hint}")
