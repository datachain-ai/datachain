"""Compatibility helpers for matching stored `CustomType` schemas against live
`ModelStore` classes and caching reconstructed synthetic models."""

import weakref
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ValidationError

from datachain.lib.data_model import annotation_parts, unwrap_optional
from datachain.lib.file import File
from datachain.lib.model_store import BUILTIN_MODELS, ModelStore

if TYPE_CHECKING:
    from datachain.lib.signal_schema import CustomType

_SYNTHETIC_MODELS: weakref.WeakValueDictionary[tuple[Any, ...], type[BaseModel]] = (
    weakref.WeakValueDictionary()
)

_TYPING_ALIAS_HEADS = {
    "List": "list",
    "Dict": "dict",
    "Tuple": "tuple",
    "Set": "set",
    "FrozenSet": "frozenset",
}


def is_real_builtin_model(model: type[BaseModel], model_name: str) -> bool:
    builtin_module = BUILTIN_MODELS.get(model_name)
    return (
        builtin_module is not None
        and not vars(model).get("_is_synthetic", False)
        and ModelStore.get_module(model) == builtin_module
    )


def _inherited_added_file_fields(model: type[BaseModel] | None) -> set[str]:
    if model is None or not issubclass(model, File):
        return set()
    return {
        f
        for f in File._ADDED_COLUMNS
        if f in model.model_fields and model._inherits_added_field(f)
    }


def _canonical_union_str(type_str: str) -> str:
    from datachain.lib.signal_schema import SignalSchema

    type_str = type_str.strip()
    b = type_str.find("[")
    if b <= 0 or not type_str.endswith("]"):
        return _TYPING_ALIAS_HEADS.get(type_str, type_str)
    try:
        subtypes = SignalSchema._split_subtypes(type_str[b + 1 : -1])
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
                flat.extend(SignalSchema._split_subtypes(a[6:-1]))
            else:
                flat.append(a)
        args = sorted(dict.fromkeys(flat), key=lambda a: (a == "NoneType", a))
    return f"{head}[{', '.join(args)}]"


def _field_str_matches(
    stored: str,
    live: str,
    custom_types: Mapping[str, Any],
    live_field_info: Any = None,
) -> bool:
    if stored == live or _canonical_union_str(stored) == _canonical_union_str(live):
        return True
    # Legacy pre-promotion schemas stored `x: T = None` as `T` instead of `Optional[T]`.
    has_none_default = live_field_info is None or (
        not live_field_info.is_required() and live_field_info.default is None
    )
    return (
        has_none_default
        and live == f"Optional[{stored}]"
        and stored not in custom_types
        and not stored.startswith("Union[")
    )


def _index_models(anno: Any, out: dict[str, type[BaseModel]]) -> None:
    inner, _ = unwrap_optional(anno)
    if (m := ModelStore.to_pydantic(inner)) is not None:
        mname = ModelStore.get_name(m)
        if mname not in out:
            out[mname] = m
            for fi in m.model_fields.values():
                _index_models(fi.annotation, out)
    else:
        for part in annotation_parts(anno):
            _index_models(part, out)


def _entry_matches_stored(
    target_ct: "CustomType",
    live_data: Mapping[str, Any],
    live_model: type[BaseModel] | None,
    custom_types: Mapping[str, Any],
) -> bool:
    live_fields = live_data["fields"]
    excluded = set(target_ct.excluded_added_fields or ())
    missing_added = live_fields.keys() - target_ct.fields.keys()
    if not (
        target_ct.fields.keys() <= live_fields.keys()
        and missing_added <= _inherited_added_file_fields(live_model) - excluded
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
                s, live_fields[k], custom_types, live_model_fields.get(k)
            )
            for k, s in target_ct.fields.items()
        )
    )


def matches_stored(
    existing: type[BaseModel], ct: "CustomType", custom_types: Mapping[str, Any]
) -> bool:
    from datachain.lib.signal_schema import CustomType, SignalSchema, SignalSchemaError

    live_cts: dict[str, Any] = {}
    try:
        SignalSchema._serialize_type(existing, live_cts, register_pydantic=False)
    except SignalSchemaError:
        return False
    if ct.name not in live_cts:
        return False
    live_models: dict[str, type[BaseModel]] = {}
    _index_models(existing, live_models)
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
            and not target_ct.excluded_added_fields
            and is_real_builtin_model(live_model, base_name)
        ):
            continue
        if not _entry_matches_stored(target_ct, live_data, live_model, custom_types):
            return False
    return True


def resolve_base_model(ct: "CustomType") -> type[BaseModel] | None:
    excluded_added = set(ct.excluded_added_fields or ())
    for _, base_module, model_store_name in ct.bases[1:]:
        if not model_store_name:
            continue
        base_name, base_version = ModelStore.parse_name_version(model_store_name)
        candidate = ModelStore.get(base_name, base_version, module=base_module)
        if candidate is None:
            continue
        inherited_added = _inherited_added_file_fields(candidate)
        if (excluded_added & inherited_added) - ct.fields.keys():
            continue
        if is_real_builtin_model(candidate, base_name) or (
            candidate.model_fields.keys() - (inherited_added - excluded_added)
            <= ct.fields.keys()
        ):
            return candidate
    return None


def get_or_create_synthetic_model(
    type_name: str,
    model_name: str,
    target_version: int,
    fields: Mapping[str, Any],
    base_model: type[BaseModel] | None,
    ct: "CustomType",
    module: str | None,
) -> type[BaseModel]:
    from datachain.lib import signal_schema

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

    model = signal_schema.create_feature_model(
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
