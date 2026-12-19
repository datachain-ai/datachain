"""Pure logical schema transforms (partial projection, schema merge, widening).

Zero SQLAlchemy, zero ``File``, zero query/func imports.
"""

import hashlib
import types
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Annotated, Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel, Field

from datachain.lib.data_model import (
    DataModel,
    DataType,
    fingerprint_field_entry,
    hash_model_fingerprint,
    inherited_added_fields,
    widen_nullable,
)
from datachain.lib.model_store import ModelStore

from .graph import (
    SchemaGraph,
    SchemaNode,
    SignalResolvingTypeError,
    SignalSchemaError,
    ascii_lower,
    lookup_node,
    type_tag_error,
    validate_signal_names,
)
from .serialization import create_feature_model

if TYPE_CHECKING:
    from datachain.lib.signal_schema import SignalSchema


def _same_origin_type(
    t1: Any, t2: Any, o1: Any, o2: Any, seen: set[tuple[int, int]] | None
) -> bool:
    if o1 is Literal and o2 is Literal:
        return {(type(v), v) for v in get_args(t1)} == {
            (type(v), v) for v in get_args(t2)
        }
    if o1 in (Union, types.UnionType) and o2 in (Union, types.UnionType):
        a1, a2 = list(get_args(t1)), list(get_args(t2))
        if len(a1) != len(a2):
            return False
        remaining = list(a2)
        for x in a1:
            idx = next(
                (i for i, y in enumerate(remaining) if same_type(x, y, seen)), None
            )
            if idx is None:
                return False
            remaining.pop(idx)
        return True
    if o1 != o2:
        return False
    args1, args2 = get_args(t1), get_args(t2)
    return len(args1) == len(args2) and all(
        same_type(x, y, seen) for x, y in zip(args1, args2, strict=True)
    )


def same_type(t1: Any, t2: Any, _seen: set[tuple[int, int]] | None = None) -> bool:
    """Compare two annotations structurally across containers, unions, and models."""
    while get_origin(t1) is Annotated:
        t1 = get_args(t1)[0]
    while get_origin(t2) is Annotated:
        t2 = get_args(t2)[0]
    if t1 == t2:
        return True
    o1, o2 = get_origin(t1), get_origin(t2)
    if o1 is not None or o2 is not None:
        return _same_origin_type(t1, t2, o1, o2, _seen)
    m1, m2 = ModelStore.to_pydantic(t1), ModelStore.to_pydantic(t2)
    if m1 is None or m2 is None:
        return False
    pair = (id(m1), id(m2))
    seen = set() if _seen is None else _seen
    if pair in seen:
        return True
    seen.add(pair)
    try:
        return (
            ModelStore.get_name(m1) == ModelStore.get_name(m2)
            and m1.model_fields.keys() == m2.model_fields.keys()
            and set(getattr(m1, "_hidden_fields", ()))
            == set(getattr(m2, "_hidden_fields", ()))
            and set(getattr(m1, "_excluded_file_fields", ()))
            == set(getattr(m2, "_excluded_file_fields", ()))
            and inherited_added_fields(m1) == inherited_added_fields(m2)
            and all(
                same_type(
                    m1.model_fields[k].annotation,
                    m2.model_fields[k].annotation,
                    seen,
                )
                for k in m1.model_fields
            )
        )
    finally:
        seen.discard(pair)


def _preserve_field_spec(field_info: Any, field_type: Any) -> Any:
    if field_type != field_info.annotation or field_info.is_required():
        return field_type
    if field_info.default_factory is not None:
        return (field_type, Field(default_factory=field_info.default_factory))
    return (field_type, field_info.default)


def _root_split_path(graph: SchemaGraph, path: tuple[str, ...]) -> list[str]:
    return next(
        (
            [p, *path[i:]]
            for i in range(len(path), 0, -1)
            if (p := ".".join(path[:i])) in graph.roots
        ),
        list(path),
    )


def _insert_path_tree(tree: dict[str, Any], parts: Sequence[str]) -> None:
    """Insert ``parts`` into a nested dict tree (``None`` marks a selected leaf)."""
    curr = tree
    for part in parts[:-1]:
        if (nxt := curr.setdefault(part, {})) is None:
            return
        curr = nxt
    curr[parts[-1]] = None


def _validate_partial_path(graph: SchemaGraph, column: str) -> list[str]:
    if (node := lookup_node(graph, column)) is not None:
        if node.is_type_tag:
            raise type_tag_error(column)
        return _root_split_path(graph, node.path)
    parts = column.split(".")
    for i in range(1, len(parts) + 1):
        prefix = ".".join(parts[:i])
        if prefix not in graph.by_dotted:
            parent = graph.by_dotted.get(".".join(parts[: i - 1])) if i > 1 else None
            if parent is not None and parent.model_cls is not None:
                raise SignalSchemaError(
                    f"Field {parts[i - 1]} not found in custom type "
                    f"{parent.model_cls.__name__}"
                )
            break
    raise SignalSchemaError(f"Column {column} not found in the schema")


def _make_partial_model(
    model: type[BaseModel],
    field_types: dict[str, Any],
    fp_tree: dict[str, object],
) -> type[BaseModel]:
    excluded_added = tuple(
        sorted(
            {
                *getattr(model, "_excluded_file_fields", ()),
                *(inherited_added_fields(model) - field_types.keys()),
            }
        )
    )
    fingerprint = hash_model_fingerprint(model, fp_tree)
    if excluded_added:
        fingerprint = hashlib.sha256(
            f"{fingerprint}:excl={','.join(excluded_added)}".encode()
        ).hexdigest()
    base_name, _ = ModelStore.parse_name_version(ModelStore.get_name(model))
    base_partial_name = f"{base_name}Partial_{fingerprint[:10]}"
    version = 1
    existing = ModelStore.get(base_partial_name, version)
    if existing is None:
        return create_feature_model(
            f"{base_partial_name}@v{version}",
            field_types,
            base=DataModel,
            partial_fingerprint=fingerprint,
            hidden_fields=[
                f for f in getattr(model, "_hidden_fields", []) if f in field_types
            ],
            excluded_added_fields=list(excluded_added) or None,
        )
    if getattr(existing, "_partial_fingerprint", None) != fingerprint:
        raise SignalSchemaError(
            f"partial model name collision '{base_partial_name}@v{version}' "
            "with a different fingerprint"
        )
    return existing


def _rebuild_model_node(
    node: SchemaNode,
    field_types: dict[str, Any],
    fp_tree: dict[str, object],
) -> Any:
    assert node.model_cls is not None
    rebuilt = _make_partial_model(node.model_cls, field_types, fp_tree)
    return (rebuilt | None) if node.kind == "optional_model" else rebuilt


def _build_partial_type(
    node: SchemaNode, selection: dict[str, Any] | None
) -> tuple[Any, dict[str, object] | None]:
    if selection is None or node.is_multiarm_union:
        return node.typ, None
    model = node.model_cls
    assert model is not None, "Expected complex type to be a Pydantic model"

    field_types: dict[str, Any] = {}
    fp_tree: dict[str, object] = {}
    all_unchanged = len(selection) == len(model.model_fields)
    for field_name, sub_selection in selection.items():
        field_info = model.model_fields[field_name]
        assert field_info.annotation is not None, "Model fields must be typed"
        partial_type, child_tree = _build_partial_type(
            node.children_by_name[field_name], sub_selection
        )
        fp_tree[field_name] = fingerprint_field_entry(field_info, child_tree)
        if partial_type != field_info.annotation:
            all_unchanged = False
        field_types[field_name] = _preserve_field_spec(field_info, partial_type)
    if all_unchanged:
        return node.typ, fp_tree
    return _rebuild_model_node(node, field_types, fp_tree), fp_tree


def build_partial_values(
    graph: SchemaGraph, columns: Sequence[str]
) -> dict[str, DataType]:
    """Project ``graph`` onto ``columns``, generating partial models as needed."""
    if not columns:
        return {}
    selections: dict[str, Any] = {}
    for col in columns:
        if not isinstance(col, str):
            raise SignalResolvingTypeError("to_partial()", col)
        _insert_path_tree(selections, _validate_partial_path(graph, col))

    return {
        sig: _build_partial_type(graph.roots[sig], sel)[0]
        for sig, sel in selections.items()
    }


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


def plan_merge(
    left: "SignalSchema",
    right: "SignalSchema",
    rname: str,
    left_nullable: bool = False,
    right_nullable: bool = False,
) -> tuple[
    "SignalSchema",
    dict[str, str],
    tuple[tuple[str, str], ...],
    tuple[tuple[str, str], ...],
]:
    """Return ``(merged, right_renames, left_tags, right_tags)`` for ``merge``."""
    left_entries = left.graph.promoted_model_tags() if left_nullable else []
    right_entries = right.graph.promoted_model_tags() if right_nullable else []
    left_tags = tuple((tag_col, sel) for _, tag_col, sel in left_entries)
    right_tags = tuple((tag_col, sel) for _, tag_col, sel in right_entries)

    left_leaves = {ascii_lower(n.db_name) for n in left.graph.all_leaves} | {
        ascii_lower(tag_col) for _, tag_col, _ in left_entries
    }
    left_models = {
        ascii_lower(n.db_name) for n in left.graph.roots.values() if not n.is_leaf
    }
    left_nodes = {ascii_lower(n.db_name) for n in left.graph.all_nodes} | left_leaves
    used_leaves, used_models, used_nodes = (
        set(left_leaves),
        set(left_models),
        set(left_nodes),
    )

    right_leaf_tails: dict[str, list[str]] = {}
    right_node_tails_ci: dict[str, list[str]] = {}
    right_leaf_tails_ci: dict[str, list[str]] = {}
    right_model_roots = {
        n.raw_name for n in right.graph.roots.values() if not n.is_leaf
    }
    for node in right.graph.all_nodes:
        root = node.path[0]
        tail = node.db_name.removeprefix(root)
        tail_ci = ascii_lower(tail)
        right_node_tails_ci.setdefault(root, []).append(tail_ci)
        if node.is_leaf:
            right_leaf_tails.setdefault(root, []).append(tail)
            right_leaf_tails_ci.setdefault(root, []).append(tail_ci)
    for root, tag_col, _ in right_entries:
        tail = tag_col.removeprefix(root)
        tail_ci = ascii_lower(tail)
        right_leaf_tails.setdefault(root, []).append(tail)
        right_leaf_tails_ci.setdefault(root, []).append(tail_ci)
        right_node_tails_ci.setdefault(root, []).append(tail_ci)

    def _collides(root: str, candidate: str, against_left: bool) -> bool:
        leaves, models, nodes = (
            (left_leaves, left_models, left_nodes)
            if against_left
            else (used_leaves, used_models, used_nodes)
        )
        cand_ci = ascii_lower(candidate)
        return (
            any(cand_ci + t in leaves for t in right_leaf_tails_ci.get(root, ("",)))
            or any(cand_ci + t in models for t in right_node_tails_ci.get(root, ("",)))
            or (root in right_model_roots and cand_ci in nodes)
        )

    def _commit(root: str, candidate: str) -> None:
        cand_ci = ascii_lower(candidate)
        used_leaves.update(cand_ci + t for t in right_leaf_tails_ci.get(root, ("",)))
        used_nodes.update(cand_ci + t for t in right_node_tails_ci.get(root, ("",)))
        if root in right_model_roots:
            used_models.add(cand_ci)

    roots = merge_root_mapping(
        (k.partition(".")[0] for k in left.values),
        (k.partition(".")[0] for k in right.values),
        rname,
        collides=_collides,
        commit=_commit,
    )
    validate_signal_names(roots.values(), allow_sys=False)

    merged = {
        k: (widen_nullable(t) if left_nullable else t) for k, t in left.values.items()
    }
    for k, t in right.values.items():
        root, sep, tail = k.partition(".")
        merged[roots[root] + sep + tail] = widen_nullable(t) if right_nullable else t

    renames = {
        root + tail: roots[root] + tail
        for root, tails in right_leaf_tails.items()
        for tail in tails
    }
    result = type(left)(merged)
    result.graph.validate_collisions(with_sys=True)
    return result, renames, left_tags, right_tags
