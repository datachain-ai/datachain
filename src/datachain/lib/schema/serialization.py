r"""Persisted schema wire format and dynamic/partial model reconstruction.

Invariants (reading older persisted datasets):
- Persisted JSON wire formats (schema_version 1 flat dicts, version 2
  ``CustomType``, and older ``File`` schemas missing ``_ADDED_COLUMNS``)
  remain backward-compatible for reads.
- Wrap dynamic ``create_model`` calls in ``skip_optional_promotion(register=False)``
  and keep ``ModelStore`` version/base metadata intact.
"""

import inspect
import types
import typing
import warnings
import weakref
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import (
    Annotated,
    Any,
    ClassVar,
    Final,
    ForwardRef,
    Optional,
    Union,
    get_args,
    get_origin,
)

from pydantic import BaseModel, Field, ValidationError, create_model

from datachain.lib.data_model import (
    NULLABLE_SCALARS,
    DataModel,
    DataType,
    inherited_added_fields,
    is_nullable_scalar,
    skip_optional_promotion,
    unwrap_optional,
)
from datachain.lib.model_store import BUILTIN_MODELS, ModelStore
from datachain.lib.utils import type_to_str

from .graph import (
    SignalSchemaError,
    SignalSchemaWarning,
)

_TYPING_ALIAS_HEADS = {
    "List": "list",
    "Dict": "dict",
    "Tuple": "tuple",
    "Set": "set",
    "FrozenSet": "frozenset",
}
_TYPE_ALIAS_TYPE: Any = getattr(typing, "TypeAliasType", None)


class CustomType(BaseModel):
    schema_version: int = Field(ge=1, le=2, strict=True)
    name: str
    fields: dict[str, str]
    bases: list[tuple[str, str, str | None]]
    hidden_fields: list[str] | None = None
    partial_fingerprint: str | None = None
    excluded_added_fields: list[str] | None = None

    @classmethod
    def deserialize(cls, data: dict[str, Any], type_name: str) -> "CustomType":
        if data.get("schema_version", 1) == 1:
            data = {
                "schema_version": 1,
                "name": type_name,
                "fields": data,
                "bases": [],
                "hidden_fields": [],
                "partial_fingerprint": None,
            }
        return cls(**data)


def split_subtypes(type_name: str) -> list[str]:
    start = 0
    depth = 0
    subtypes = []
    for i, c in enumerate(type_name):
        if c == "[":
            depth += 1
        elif c == "]":
            if depth == 0:
                raise ValueError(
                    "Extra closing square bracket when parsing subtype list"
                )
            depth -= 1
        elif c == "," and depth == 0:
            subtypes.append(type_name[start:i].strip())
            start = i + 1
    if depth > 0:
        raise ValueError("Unclosed square bracket when parsing subtype list")
    subtypes.append(type_name[start:].strip())
    return subtypes


def can_reuse_builtin_model(
    model: type[BaseModel],
    model_name: str,
    ct: CustomType,
) -> bool:
    """Whether ``ct`` can safely reuse the live built-in model ``model``."""
    model_keys = model.model_fields.keys()
    added: dict[str, Any] = getattr(model, "_ADDED_COLUMNS", {})
    legacy: frozenset[str] = getattr(model, "_LEGACY_SERIALIZED_FIELDS", frozenset())
    return (
        not ct.excluded_added_fields
        and is_real_builtin_model(model, model_name)
        and (
            ct.bases[0][1] == BUILTIN_MODELS.get(model_name)
            if ct.bases
            else (
                ct.fields.keys() == model_keys
                or (
                    bool(added)
                    and (
                        model_keys - added.keys()
                        <= ct.fields.keys()
                        <= model_keys | legacy
                    )
                )
            )
        )
    )


def _canonical_union_str(type_str: str) -> str:
    type_str = type_str.strip()
    b = type_str.find("[")
    if b <= 0 or not type_str.endswith("]"):
        return _TYPING_ALIAS_HEADS.get(type_str, type_str)
    try:
        subtypes = split_subtypes(type_str[b + 1 : -1])
    except ValueError:
        return type_str
    head = _TYPING_ALIAS_HEADS.get(type_str[:b].strip(), type_str[:b].strip())
    args = [_canonical_union_str(st) for st in subtypes]
    if head == "Optional" and len(args) == 1:
        head = "Union"
        args.append("NoneType")
    if head == "Union":
        flat: list[str] = []
        for a in args:
            if a.startswith("Union[") and a.endswith("]"):
                flat.extend(split_subtypes(a[6:-1]))
            else:
                flat.append(a)
        args = sorted(dict.fromkeys(flat), key=lambda a: (a == "NoneType", a))
    return f"{head}[{', '.join(args)}]"


def _raw_field_annotation(live_model: type[BaseModel], field_name: str) -> Any:
    fmt = getattr(inspect, "Format", None)
    get_annotations: Any = inspect.get_annotations
    for cls in live_model.__mro__:
        try:
            annos = (
                get_annotations(cls, format=fmt.FORWARDREF)
                if fmt is not None
                else get_annotations(cls)
            )
        except NameError:
            return None
        if field_name in annos:
            return annos[field_name]
    return None


def _is_legacy_promoted_field(
    live_model: type[BaseModel] | None,
    field_name: str,
    live_field_info: Any,
) -> bool:
    """Whether ``field_name`` on a real (non-synthetic) model was auto-promoted
    from ``x: T = None`` to ``Optional[T] = None`` by ``promote_default_none``."""
    if (
        live_model is None
        or live_field_info is None
        or vars(live_model).get("_is_synthetic", False)
        or live_field_info.is_required()
        or live_field_info.default is not None
    ):
        return False
    live_inner, is_opt = unwrap_optional(live_field_info.annotation)
    if not is_opt or ModelStore.is_pydantic(live_inner):
        return False
    raw = _raw_field_annotation(live_model, field_name)
    while get_origin(raw) is Annotated:
        raw = get_args(raw)[0]
    if (
        raw is None
        or raw is Any
        or isinstance(raw, (str, ForwardRef))
        or (_TYPE_ALIAS_TYPE is not None and isinstance(raw, _TYPE_ALIAS_TYPE))
    ):
        return False
    return not unwrap_optional(raw)[1]


def _field_str_matches(
    stored: str,
    live: str,
    custom_types: Mapping[str, Any],
    *,
    allow_legacy_promotion: bool = False,
) -> bool:
    canon_live = _canonical_union_str(live)
    if stored == live or _canonical_union_str(stored) == canon_live:
        return True
    if not allow_legacy_promotion:
        return False
    return (
        stored not in custom_types
        and _canonical_union_str(f"Optional[{stored}]") == canon_live
    )


def is_real_builtin_model(model: type[BaseModel], model_name: str) -> bool:
    builtin_module = BUILTIN_MODELS.get(model_name)
    return (
        builtin_module is not None
        and not vars(model).get("_is_synthetic", False)
        and ModelStore.get_module(model) == builtin_module
    )


def _entry_matches_stored(
    target_ct: CustomType,
    live_data: Mapping[str, Any],
    live_model: type[BaseModel] | None,
    custom_types: Mapping[str, Any],
) -> bool:
    live_fields = live_data["fields"]
    excluded = set(target_ct.excluded_added_fields or ())
    missing_added = live_fields.keys() - target_ct.fields.keys()
    if not (
        target_ct.fields.keys() <= live_fields.keys()
        and missing_added <= inherited_added_fields(live_model) - excluded
    ):
        return False
    hidden_ok = target_ct.schema_version < 2 or [
        f for f in sorted(target_ct.hidden_fields or ()) if f not in missing_added
    ] == [
        f
        for f in sorted(live_data.get("hidden_fields") or ())
        if f not in missing_added
    ]
    live_model_fields = live_model.model_fields if live_model is not None else {}
    return (
        hidden_ok
        and sorted(excluded) == sorted(live_data.get("excluded_added_fields") or ())
        and all(
            _field_str_matches(
                s,
                live_fields[k],
                custom_types,
                allow_legacy_promotion=_is_legacy_promoted_field(
                    live_model, k, live_model_fields.get(k)
                ),
            )
            for k, s in target_ct.fields.items()
        )
    )


def _matches_stored(
    existing: type[BaseModel],
    ct: CustomType,
    custom_types: Mapping[str, Any],
) -> bool:
    ctx = _SerializeCtx(custom_types={})
    try:
        _serialize_type_ctx(existing, ctx)
    except SignalSchemaError:
        return False
    live_cts, live_models = ctx.custom_types, ctx.seen_models
    if ct.name not in live_cts:
        return False
    for name, live_data in live_cts.items():
        if name == ct.name:
            target_ct = ct
        elif name in custom_types:
            try:
                target_ct = CustomType.deserialize(custom_types[name], name)
            except ValidationError:
                return False
        else:
            continue
        live_model = live_models.get(name)
        base_name, _ = ModelStore.parse_name_version(name)
        if (
            name != ct.name
            and live_model is not None
            and can_reuse_builtin_model(live_model, base_name, target_ct)
        ):
            continue
        if not _entry_matches_stored(target_ct, live_data, live_model, custom_types):
            return False
    return True


def _resolve_base_model(ct: CustomType) -> type[BaseModel] | None:
    excluded_added = set(ct.excluded_added_fields or ())
    for _, base_module, model_store_name in ct.bases[1:]:
        if not model_store_name:
            continue
        base_name, base_version = ModelStore.parse_name_version(model_store_name)
        candidate = ModelStore.get(base_name, base_version, module=base_module)
        if candidate is None:
            continue
        inherited_added = inherited_added_fields(candidate)
        if (excluded_added & inherited_added) - ct.fields.keys():
            continue
        if is_real_builtin_model(candidate, base_name) or (
            candidate.model_fields.keys() - (inherited_added - excluded_added)
            <= ct.fields.keys()
        ):
            return candidate
    return None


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
        existing_fields = ctx.custom_types[version_name]["fields"]
        first = ctx.seen_models[version_name]
        first_module = ModelStore.get_module(first)
        model_name, _ = ModelStore.parse_name_version(version_name)
        builtin_module = BUILTIN_MODELS.get(model_name)
        builtin_collision = builtin_module is not None and (
            first_module == builtin_module
        ) != (ModelStore.get_module(fr) == builtin_module)
        if not builtin_collision:
            candidate = _SerializeCtx(
                dict(ctx.custom_types),
                dict(ctx.seen_models),
                {*ctx.active, version_name},
                set(ctx.seen_ids),
                list(ctx.pending) if ctx.pending is not None else None,
            )
            if _serialize_model_fields(fr, candidate) == existing_fields:
                ctx.custom_types.update(candidate.custom_types)
                for key, model in candidate.seen_models.items():
                    ctx.seen_models.setdefault(key, model)
                ctx.seen_ids.update(candidate.seen_ids, (id(fr),))
                if ctx.pending is not None and candidate.pending is not None:
                    ctx.pending[:] = candidate.pending
                return version_name
        first_desc = f"{first_module}.{first.__qualname__}"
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
        can_reuse_builtin_model(existing, model_name, ct)
        or (
            (
                bool(ct.bases)
                or ModelStore.get_module(existing) != BUILTIN_MODELS.get(model_name)
                or existing.model_fields.keys() == ct.fields.keys()
            )
            and _matches_stored(existing, ct, custom_types)
        )
    ):
        return existing

    fields = {
        field_name: resolve_serialized_type(field_type_str, custom_types)
        for field_name, field_type_str in ct.fields.items()
    }
    base_model = _resolve_base_model(ct)

    if base_model is not None and (
        added := getattr(base_model, "_ADDED_COLUMNS", None)
    ):
        for added_field in added:
            if (
                added_field in fields
                and added_field in base_model.model_fields
                and fields[added_field]
                == base_model.model_fields[added_field].annotation
            ):
                del fields[added_field]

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


_SYNTHETIC_MODELS: weakref.WeakValueDictionary[tuple[Any, ...], type[BaseModel]] = (
    weakref.WeakValueDictionary()
)


def resolve_serialized_type(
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
            return fr[subtypes[0]] if len(subtypes) == 1 else fr[subtypes]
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
