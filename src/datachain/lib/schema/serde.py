r"""Persisted schema wire format and dynamic/partial model reconstruction.

Invariants (reading older persisted datasets):
- Persisted JSON wire formats (schema_version 1 flat dicts, version 2
  ``CustomType``, and older ``File`` schemas missing ``File._ADDED_COLUMNS``)
  remain backward-compatible for reads.
- Wrap dynamic ``create_model`` calls in ``skip_optional_promotion(register=False)``
  and keep ``ModelStore`` version/base metadata intact.
"""

import hashlib
import types
import warnings
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, ClassVar, Final, Optional, Union, get_args, get_origin

from pydantic import BaseModel, Field, ValidationError, create_model

from datachain import json
from datachain.lib.data_model import (
    NULLABLE_SCALARS,
    DataModel,
    DataType,
    fingerprint_field_entry,
    hash_model_fingerprint,
    is_nullable_scalar,
    skip_optional_promotion,
    unwrap_optional,
)
from datachain.lib.file import File
from datachain.lib.model_store import BUILTIN_MODELS, ModelStore
from datachain.lib.utils import type_to_str

from .compat import (
    CustomType,
    can_reuse_builtin_model,
    inherited_added_file_fields,
    matches_stored,
    resolve_base_model,
    split_subtypes,
)
from .errors import SignalResolvingTypeError, SignalSchemaError, SignalSchemaWarning
from .graph import SchemaGraph, SchemaNode
from .resolver import lookup_node, type_tag_error

_NAMES_TO_TYPES: dict[str, Any] = {
    "int": int,
    "str": str,
    "float": float,
    "bool": bool,
    "list": list,
    "dict": dict,
    "tuple": tuple,
    "bytes": bytes,
    "datetime": datetime,
    "Final": Final,
    "Union": Union,
    "Optional": Optional,
    "List": list,
    "Dict": dict,
    "Tuple": tuple,
    "Literal": Any,
    "Any": Any,
}


def create_feature_model(
    name: str,
    fields: Mapping[str, Any],
    base: type | None = None,
    *,
    partial_fingerprint: str | None = None,
    hidden_fields: list[str] | None = None,
    excluded_added_fields: list[str] | None = None,
    module: str | None = None,
) -> type[BaseModel]:
    """Build and register a dynamic feature model so it can be resolved by name."""
    base_name, parsed_version = ModelStore.parse_name_version(name)
    class_name = f"{base_name}_v{parsed_version}" if parsed_version > 0 else base_name
    model_name = class_name.replace("@", "_")
    meta_attrs: dict[str, Any] = {
        "_version": (ClassVar[int], parsed_version),
        "_modelstore_base_name": (ClassVar[str], base_name),
        "_is_synthetic": (ClassVar[bool], True),
    }
    if module is not None:
        meta_attrs["_modelstore_module"] = (ClassVar[str], module)
    # Generated models replay stored schemas; skip the strict-Optional validators
    # and wait until _version / _modelstore_* are set before registering.
    with skip_optional_promotion(register=False):
        model = create_model(
            model_name,
            __base__=base or DataModel,  # type: ignore[call-overload]
            __module__="datachain.lib.signal_schema",
            **meta_attrs,
            **{
                field_name: anno if isinstance(anno, tuple) else (anno, None)
                for field_name, anno in fields.items()
            },  # type: ignore[arg-type]
        )

    if partial_fingerprint is not None:
        model._partial_fingerprint = partial_fingerprint  # type: ignore[attr-defined]
    if hidden_fields is not None:
        model._hidden_fields = hidden_fields  # type: ignore[attr-defined]
    if excluded_added_fields:
        model._excluded_file_fields = tuple(excluded_added_fields)  # type: ignore[attr-defined]

    ModelStore.register(model)
    return model


def format_type_str(
    type_: type | types.EllipsisType | None,
    subtypes: list | None = None,
) -> str:
    """Convert a Python/DataModel annotation to its persisted string form."""

    def _warn(msg: str) -> None:
        warnings.warn(msg, SignalSchemaWarning, stacklevel=2)

    return type_to_str(type_, subtypes, warn_with=_warn, register_pydantic=False)


def _get_bases(fr: type) -> list[tuple[str, str, str | None]]:
    return [
        (
            ModelStore._base_name(base),
            ModelStore.get_module(base),
            ModelStore.get_name(base) if issubclass(base, DataModel) else None,
        )
        for base in fr.__mro__
    ]


@dataclass
class _SerializeCtx:
    custom_types: dict[str, Any]
    seen_models: dict[str, type[BaseModel]] = field(default_factory=dict)
    active: set[str] = field(default_factory=set)
    seen_ids: set[int] = field(default_factory=set)
    pending: list[type[BaseModel]] | None = None

    def fork(self, active_name: str) -> "_SerializeCtx":
        return _SerializeCtx(
            custom_types=dict(self.custom_types),
            seen_models=dict(self.seen_models),
            active={*self.active, active_name},
            seen_ids=set(self.seen_ids),
            pending=list(self.pending) if self.pending is not None else None,
        )

    def commit_to(self, parent: "_SerializeCtx", model_id: int) -> None:
        parent.custom_types.update(self.custom_types)
        for key, model in self.seen_models.items():
            parent.seen_models.setdefault(key, model)
        parent.seen_ids.update(self.seen_ids)
        parent.seen_ids.add(model_id)
        if parent.pending is not None and self.pending is not None:
            parent.pending[:] = self.pending


def _serialize_model_fields(fr: type[BaseModel], ctx: _SerializeCtx) -> dict[str, str]:
    fields: dict[str, str] = {}
    for field_name, info in fr.model_fields.items():
        field_type = info.annotation
        assert field_type
        fields[field_name] = _serialize_type_ctx(field_type, ctx)
    return fields


def _serialize_custom_model(
    version_name: str, fr: type[BaseModel], ctx: _SerializeCtx
) -> str:
    if id(fr) in ctx.seen_ids or ctx.seen_models.get(version_name) is fr:
        return version_name
    if version_name in ctx.active:
        raise SignalSchemaError(
            f"cannot serialize schema: recursive or conflicting definitions for "
            f"custom type '{version_name}'"
        )

    if version_name in ctx.custom_types:
        existing = ctx.custom_types[version_name]
        existing_fields = (
            existing["fields"]
            if isinstance(existing, dict) and "fields" in existing
            else existing
        )
        first = ctx.seen_models.get(version_name)
        existing_module = (
            existing["bases"][0][1]
            if isinstance(existing, dict) and existing.get("bases")
            else None
        )
        first_module = (
            ModelStore.get_module(first) if first is not None else existing_module
        )
        model_name, _ = ModelStore.parse_name_version(version_name)
        builtin_module = BUILTIN_MODELS.get(model_name)
        builtin_collision = (
            builtin_module is not None
            and first_module is not None
            and (first_module == builtin_module)
            != (ModelStore.get_module(fr) == builtin_module)
        )
        if not builtin_collision:
            candidate = ctx.fork(version_name)
            if _serialize_model_fields(fr, candidate) == existing_fields:
                candidate.commit_to(ctx, id(fr))
                return version_name
        first_desc = (
            f"{ModelStore.get_module(first)}.{first.__qualname__}"
            if first is not None
            else version_name
        )
        second_desc = f"{ModelStore.get_module(fr)}.{fr.__qualname__}"
        reason = (
            "conflict between built-in and user models"
            if builtin_collision
            else "have incompatible schemas"
        )
        raise SignalSchemaError(
            f"cannot serialize schema: conflicting definitions for custom type "
            f"'{version_name}' ('{first_desc}' and '{second_desc}' {reason}). "
            "Rename one of the conflicting models."
        )

    ctx.active.add(version_name)
    try:
        fields = _serialize_model_fields(fr, ctx)
        ct = CustomType(
            schema_version=2,
            name=version_name,
            fields=fields,
            bases=_get_bases(fr),
            hidden_fields=getattr(fr, "_hidden_fields", []),
            partial_fingerprint=getattr(fr, "_partial_fingerprint", None),
            excluded_added_fields=list(excluded)
            if (excluded := getattr(fr, "_excluded_file_fields", ()))
            else None,
        )
        ctx.custom_types[version_name] = ct.model_dump(exclude_none=True)
        ctx.seen_ids.add(id(fr))
        ctx.seen_models[version_name] = fr
    finally:
        ctx.active.discard(version_name)

    return version_name


def _serialize_type_ctx(fr: Any, ctx: _SerializeCtx) -> str:
    inner, is_opt = unwrap_optional(fr)
    if is_nullable_scalar(inner) and inner not in NULLABLE_SCALARS:
        return "Optional[str]" if is_opt else "str"
    subtypes: list[Any] = []
    type_name = format_type_str(fr, subtypes)
    for st in subtypes:
        if st is None or not ModelStore.is_pydantic(st):
            continue
        st_version_name = ModelStore.get_name(st)
        if st is fr:
            type_name = st_version_name
        _serialize_custom_model(st_version_name, st, ctx)
        if ctx.pending is not None:
            ctx.pending.append(st)
    return type_name


def serialize_schema(
    values: Mapping[str, DataType],
    *,
    include_sys: bool = True,
    register_pydantic: bool = True,
) -> dict[str, Any]:
    signals: dict[str, Any] = {}
    ctx = _SerializeCtx(
        custom_types={},
        pending=[] if register_pydantic else None,
    )
    for name, fr_type in values.items():
        if not include_sys and name == "sys":
            continue
        signals[name] = _serialize_type_ctx(fr_type, ctx)
    if ctx.pending:
        for st in ctx.pending:
            ModelStore.register(st)
    if ctx.custom_types:
        signals["_custom_types"] = ctx.custom_types
    return signals


def schema_hash(values: Mapping[str, DataType]) -> str:
    """Create deterministic SHA-256 hash of a schema's serialized wire form."""
    json_str = json.dumps(
        serialize_schema(values), sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(json_str.encode("utf-8")).hexdigest()


def _matches_live_model(
    existing: type[BaseModel], ct: CustomType, custom_types: Mapping[str, Any]
) -> bool:
    try:
        live_cts = serialize_schema(
            {"_": existing}, include_sys=False, register_pydantic=False
        ).get("_custom_types", {})
    except SignalSchemaError:
        return False
    return matches_stored(existing, ct, custom_types, live_cts)


def _deserialize_custom_type(
    type_name: str, custom_types: dict[str, Any]
) -> type | None:
    model_name, target_version = ModelStore.parse_name_version(type_name)
    if type_name not in custom_types:
        return ModelStore.get(model_name, target_version)

    try:
        ct = CustomType.deserialize(custom_types[type_name], type_name)
    except ValidationError as exc:
        raise SignalSchemaError(
            f"cannot deserialize custom type '{type_name}': {exc}"
        ) from exc

    module = ct.bases[0][1] if ct.bases else None
    existing = ModelStore.get(
        model_name, target_version, module=module, autoload=bool(ct.bases)
    )
    if existing is not None and (
        can_reuse_builtin_model(existing, model_name, ct, existing.model_fields.keys())
        or (
            (
                bool(ct.bases)
                or ModelStore.get_module(existing) != BUILTIN_MODELS.get(model_name)
                or existing.model_fields.keys() == ct.fields.keys()
            )
            and _matches_live_model(existing, ct, custom_types)
        )
    ):
        return existing

    fields = {
        field_name: resolve_serialized_type(field_type_str, custom_types)
        for field_name, field_type_str in ct.fields.items()
    }
    base_model = resolve_base_model(ct)

    if base_model is not None and issubclass(base_model, File):
        for added_field in File._ADDED_COLUMNS:
            if (
                added_field in fields
                and added_field in base_model.model_fields
                and fields[added_field]
                == base_model.model_fields[added_field].annotation
            ):
                del fields[added_field]

    return _get_or_create_synthetic_model(
        type_name,
        model_name,
        target_version,
        fields,
        base_model,
        ct,
        module,
    )


_SYNTHETIC_MODELS: weakref.WeakValueDictionary[tuple[Any, ...], type[BaseModel]] = (
    weakref.WeakValueDictionary()
)


def _get_or_create_synthetic_model(
    type_name: str,
    model_name: str,
    target_version: int,
    fields: Mapping[str, Any],
    base_model: type[BaseModel] | None,
    ct: CustomType,
    module: str | None,
) -> type[BaseModel]:
    cache_key = (
        type_name,
        base_model,
        tuple(fields.items()),
        tuple(ct.hidden_fields or ()),
        ct.partial_fingerprint,
        tuple(ct.excluded_added_fields or ()),
        module,
    )
    if (cached := _SYNTHETIC_MODELS.get(cache_key)) is not None:
        if (
            ModelStore.get(cached.__name__, target_version, autoload=False) is None
            or ModelStore.get(model_name, target_version, autoload=False) is None
        ):
            ModelStore.register(cached)
        return cached

    model = create_feature_model(
        type_name,
        fields,
        base=base_model,
        hidden_fields=ct.hidden_fields,
        partial_fingerprint=ct.partial_fingerprint,
        excluded_added_fields=ct.excluded_added_fields,
        module=module,
    )
    _SYNTHETIC_MODELS[cache_key] = model
    return model


def resolve_serialized_type(  # noqa: PLR0911
    type_name: str, custom_types: dict[str, Any]
) -> object | None:
    """Convert a persisted type string back into a Python/DataModel type."""
    type_name = type_name.strip()
    if not type_name:
        raise ValueError("Type cannot be empty")
    if type_name == "NoneType":
        return None

    bracket_idx = type_name.find("[")
    subtypes: tuple[object | types.EllipsisType | None, ...] | None = None
    if bracket_idx > -1:
        if bracket_idx == 0:
            raise ValueError("Type cannot start with '['")
        close_bracket_idx = type_name.rfind("]")
        if close_bracket_idx == -1:
            raise ValueError("Unclosed square bracket when parsing type")
        if close_bracket_idx < bracket_idx:
            raise ValueError("Square brackets are out of order when parsing type")
        if close_bracket_idx == bracket_idx + 1:
            raise ValueError("Empty square brackets when parsing type")
        subtype_names = split_subtypes(type_name[bracket_idx + 1 : close_bracket_idx])
        subtypes = tuple(
            Ellipsis if st == "..." else resolve_serialized_type(st, custom_types)
            for st in subtype_names
        )
        type_name = type_name[:bracket_idx].strip()

    fr = _NAMES_TO_TYPES.get(type_name)
    if fr:
        if subtypes:
            if len(subtypes) == 1:
                return fr[subtypes[0]]
            if fr is tuple and len(subtypes) == 2 and subtypes[1] is Ellipsis:
                return fr[subtypes[0], ...]
            return fr[subtypes]
        return fr

    if (custom := _deserialize_custom_type(type_name, custom_types)) is not None:
        return custom

    warnings.warn(
        f"Could not resolve type: '{type_name}'.", SignalSchemaWarning, stacklevel=2
    )
    return Any


def deserialize_schema(schema: dict[str, Any]) -> dict[str, DataType]:
    if not isinstance(schema, dict):
        raise SignalSchemaError(f"cannot deserialize signal schema: {schema}")

    signals: dict[str, DataType] = {}
    custom_types: dict[str, Any] = schema.get("_custom_types", {})
    for signal, type_name in schema.items():
        if signal == "_custom_types":
            continue
        if not isinstance(type_name, str):
            raise SignalSchemaError(
                f"cannot deserialize '{type_name}': serialized types must be a string"
            )
        try:
            fr = resolve_serialized_type(type_name, custom_types)
            unresolved = fr is Any or (
                get_origin(fr) in (Union, types.UnionType)
                and any(a is Any for a in get_args(fr))
            )
            if unresolved:
                warnings.warn(
                    f"In signal '{signal}': unknown type '{type_name}'."
                    f" Try to add it with `ModelStore.register({type_name})`.",
                    SignalSchemaWarning,
                    stacklevel=2,
                )
                continue
        except ValueError as err:
            raise SignalSchemaError(f"cannot deserialize '{signal}': {err}") from err
        signals[signal] = fr  # type: ignore[assignment]
    return signals


def _validate_partial_path(graph: SchemaGraph, column: str) -> list[str]:
    if (node := lookup_node(graph, column)) is not None:
        if node.is_type_tag:
            raise type_tag_error(column)
        if node.path[0] in graph.roots:
            return list(node.path)
        for i in range(len(node.path), 0, -1):
            prefix = ".".join(node.path[:i])
            if prefix in graph.roots:
                return [prefix, *node.path[i:]]
        return list(node.path)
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


def _merge_selection(
    selections: dict[str, dict[str, Any] | None], parts: list[str]
) -> None:
    curr: dict[str, dict[str, Any] | None] = selections
    missing = object()
    for idx, part in enumerate(parts):
        existing = curr.get(part, missing)
        if existing is None:
            return
        if idx == len(parts) - 1:
            curr[part] = None
            return
        if existing is missing:
            next_sel: dict[str, Any] = {}
            curr[part] = next_sel
            curr = next_sel
        else:
            curr = existing  # type: ignore[assignment]


def _make_partial_model(
    model: type[BaseModel],
    field_types: dict[str, Any],
    fingerprint_tree: dict[str, object],
) -> type[BaseModel]:
    excluded_added = tuple(
        sorted(
            {
                *getattr(model, "_excluded_file_fields", ()),
                *(inherited_added_file_fields(model) - field_types.keys()),
            }
        )
    )
    fingerprint = hash_model_fingerprint(model, fingerprint_tree)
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


def _build_partial_type(
    node: SchemaNode,
    selection: dict[str, Any] | None,
) -> tuple[Any, dict[str, object] | None]:
    if selection is None or node.is_multiarm_union:
        return node.typ, None
    model = node.model_cls
    assert model is not None, "Expected complex type to be a Pydantic model"

    field_types: dict[str, Any] = {}
    tree: dict[str, object] = {}
    all_unchanged = len(selection) == len(model.model_fields)
    for field_name, sub_selection in selection.items():
        field_info = model.model_fields[field_name]
        assert field_info.annotation is not None, "Model fields must be typed"
        partial_type, child_tree = _build_partial_type(
            node.children_by_name[field_name], sub_selection
        )
        tree[field_name] = fingerprint_field_entry(field_info, child_tree)
        if partial_type != field_info.annotation:
            all_unchanged = False
            field_types[field_name] = partial_type
        elif field_info.is_required():
            field_types[field_name] = partial_type
        elif field_info.default_factory is not None:
            field_types[field_name] = (
                partial_type,
                Field(default_factory=field_info.default_factory),
            )
        else:
            field_types[field_name] = (partial_type, field_info.default)
    if all_unchanged:
        return node.typ, tree
    partial_model = _make_partial_model(model, field_types, tree)
    return (
        (partial_model | None) if node.kind == "optional_model" else partial_model
    ), tree


def build_partial_values(
    graph: SchemaGraph, columns: Sequence[str]
) -> dict[str, DataType]:
    """Project ``graph`` onto ``columns``, generating partial models as needed."""
    if not columns:
        return {}
    selections: dict[str, dict[str, Any] | None] = {}
    for col in columns:
        if not isinstance(col, str):
            raise SignalResolvingTypeError("to_partial()", col)
        _merge_selection(selections, _validate_partial_path(graph, col))

    return {
        sig: _build_partial_type(graph.roots[sig], sel)[0]
        for sig, sel in selections.items()
    }
