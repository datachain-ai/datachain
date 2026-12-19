"""Pure physical row codec (flatten and hydrate).

Derived directly from ``SchemaGraph`` — zero SQLAlchemy, zero ``File``, zero
query/func imports.
"""

import logging
import math
import types
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from functools import reduce
from operator import itemgetter
from operator import or_ as bitwise_or
from typing import Any, NamedTuple, Union, get_args, get_origin

from pydantic import BaseModel, ValidationError

from datachain import json
from datachain.error import UdfError
from datachain.lib.convert.flatten import flatten_value
from datachain.lib.convert.unflatten import read_union, unflatten_to_json_pos
from datachain.lib.data_model import (
    DataType,
    UnionLayout,
    annotation_parts,
    is_mapping_annotation,
    is_sequence_annotation,
    is_tuple_annotation,
    union_layout,
    unwrap_optional,
)
from datachain.lib.model_store import ModelStore

from .graph import SchemaGraph, TagGuard, presence_matches

logger = logging.getLogger(__name__)

_PLAIN_VALUE_TYPES = frozenset({str, int, float, bool, bytes, datetime, type(None)})


class SignalReader(NamedTuple):
    """How one signal is read: annotation, layout/model, DB columns, conversion."""

    anno: DataType
    layout: UnionLayout | None
    model: type[BaseModel] | None
    columns: list[str]
    needs_convert: bool
    guards: tuple[TagGuard, ...] = ()
    has_compat: bool = False

    @property
    def is_plain(self) -> bool:
        return not self.needs_convert and self.layout is None and self.model is None


def _has_compat_target(cls: Any) -> bool:
    return isinstance(cls, type) and "_compat_target" in cls.__dict__


def _to_compat(obj: Any) -> Any:
    return obj._to_compat() if _has_compat_target(type(obj)) else obj


def _key_needs_json_decode(t: Any) -> bool:
    """Whether mapping keys of type ``t`` are JSON-encoded in the DB."""
    if t is str or t is Any:
        return False
    if get_origin(t) in (Union, types.UnionType):
        return all(_key_needs_json_decode(p) for p in annotation_parts(t))
    return True


def _union_value_match(
    obj: Any, anno: Any, cover_names: Sequence[str], cover_start: int
) -> bool:
    """Whether ``obj`` is a value of tagged union ``anno`` rather than a wrapper."""
    layout = union_layout(anno)
    if layout is None:
        return False
    if obj is None or not isinstance(obj, BaseModel):
        return True
    if any(isinstance(arm, type) and isinstance(obj, arm) for arm in layout.arms):
        return True
    return tuple(type(obj).model_fields) != tuple(cover_names[cover_start:])


def resolve_compat_annotation(anno: Any) -> Any:
    """Map compat model classes (``_compat_target``) to their runtime target type."""
    if isinstance(anno, type):
        return anno.__dict__.get("_compat_target", anno)
    origin = get_origin(anno)
    args = get_args(anno) if origin is not None else ()
    if not args:
        return anno
    resolved = tuple(resolve_compat_annotation(a) for a in args)
    if resolved == args:
        return anno
    if origin in (types.UnionType, Union):
        return reduce(bitwise_or, resolved)
    return origin[resolved[0] if len(resolved) == 1 else resolved]


def _requires_row_conversion(annotation: DataType) -> bool:
    if ModelStore.is_pydantic(annotation):
        return True
    if get_origin(annotation) in (Union, types.UnionType):
        inner, has_none = unwrap_optional(annotation)
        return has_none and _requires_row_conversion(inner)
    parts = annotation_parts(annotation)
    if is_mapping_annotation(annotation):
        return len(parts) == 2 and (
            _key_needs_json_decode(parts[0]) or _requires_row_conversion(parts[1])
        )
    if is_sequence_annotation(annotation):
        return (
            bool(parts)
            if is_tuple_annotation(annotation)
            else any(_requires_row_conversion(part) for part in parts)
        )
    return False


def _all_values_none(value: Any) -> bool:
    if isinstance(value, dict):
        return all(_all_values_none(v) for v in value.values())
    if isinstance(value, (list, tuple, set)):
        return all(_all_values_none(v) for v in value)
    if isinstance(value, float):
        return math.isnan(value)
    if isinstance(value, (str, bytes)):
        return len(value) == 0
    return value is None


def _convert_feature_value(annotation: DataType, value: Any) -> Any:  # noqa: PLR0911
    if value is None:
        return None
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        inner, has_none = unwrap_optional(annotation)
        if not has_none or get_origin(inner) in (Union, types.UnionType):
            return value
        annotation = inner

    if ModelStore.is_pydantic(annotation):
        if isinstance(value, annotation):
            obj = value
        elif isinstance(value, Mapping):
            obj = annotation(**value)
        else:
            return value
        return _to_compat(obj)
    if is_sequence_annotation(annotation):
        parts = annotation_parts(annotation)
        if parts and isinstance(value, (list, tuple)):
            is_tuple = is_tuple_annotation(annotation)
            positional = is_tuple and len(parts) > 1
            converted = (
                list(value)
                if not positional and not _requires_row_conversion(parts[0])
                else [
                    _convert_feature_value(
                        parts[i] if positional and i < len(parts) else parts[0], item
                    )
                    for i, item in enumerate(value)
                ]
            )
            return tuple(converted) if is_tuple else converted
    elif is_mapping_annotation(annotation):
        parts = annotation_parts(annotation)
        if len(parts) == 2 and isinstance(value, Mapping):
            key_type, val_type = parts
            decode_keys = _key_needs_json_decode(key_type)
            out: dict[Any, Any] = {}
            for key, val in value.items():
                converted_key = key
                if decode_keys:
                    try:
                        converted_key = _convert_feature_value(
                            key_type, json.loads(key)
                        )
                    except ValueError:
                        converted_key = key
                out[converted_key] = (
                    _convert_feature_value(val_type, val)
                    if val_type is not Any
                    else val
                )
            return out
    return value


def build_signal_plan(
    graph: SchemaGraph,
    setup_names: Mapping[str, Any],
    read_guards: Mapping[str, tuple[TagGuard, ...]],
) -> dict[str, SignalReader]:
    """Compile per-signal read descriptors from ``graph``."""
    plan: dict[str, SignalReader] = {}
    for name, root in graph.roots.items():
        anno = root.typ
        layout = union_layout(anno) if root.is_tagged_root else None
        model = root.model_cls if layout is None else None
        has_compat = (
            any(_has_compat_target(arm) for arm in layout.arms)
            if layout is not None
            else _has_compat_target(model)
        )
        plan[name] = SignalReader(
            anno=anno,
            layout=layout,
            model=model,
            columns=(
                []
                if name in setup_names
                else [leaf.db_name for leaf in root.iter_leaves()]
            ),
            needs_convert=(
                False
                if layout is not None or model is not None
                else _requires_row_conversion(anno)
            ),
            guards=read_guards.get(name, ()),
            has_compat=has_compat,
        )
    return plan


def compile_row_reader(
    signal_plan: Mapping[str, SignalReader],
    columns: Sequence[str],
    get_setup: Callable[[], dict[str, Any] | None],
) -> Callable[[Any], list[Any]]:
    """Compile a per-row hydrator for ``columns`` once per query."""
    positions = {name: i for i, name in enumerate(columns)}

    def build_model(fr: type[BaseModel], j: dict) -> Any:
        try:
            return fr(**j)
        except ValidationError as e:
            if _all_values_none(j):
                logger.debug("Failed to create input for %s: %s", fr, e)
                return None
            raise

    def read_model(fr: type[BaseModel], row: Sequence[Any], pos: int):
        values, pos = unflatten_to_json_pos(fr, row, pos, build_model)
        return build_model(fr, values), pos

    plan = [
        (
            name,
            reader,
            itemgetter(*keys)
            if (keys := [positions[c] for c in reader.columns])
            else None,
            len(keys),
            tuple(
                (positions[tag], arm) for tag, arm in reader.guards if tag in positions
            ),
        )
        for name, reader in signal_plan.items()
    ]

    def read(row: Any) -> list[Any]:
        setup = get_setup()
        objs = []
        for name, reader, getter, size, guard_checks in plan:
            if setup and name in setup:
                objs.append(setup[name])
                continue
            if guard_checks and not all(
                presence_matches(row[pos], arm) for pos, arm in guard_checks
            ):
                objs.append(None)
                continue
            values: Sequence[Any] = getter(row) if getter is not None else ()
            if size == 1:
                values = (values,)
            if reader.layout is not None:
                obj, _ = read_union(reader.layout, values, 0, read_model)
                if reader.has_compat:
                    obj = _to_compat(obj)
            elif reader.model is not None:
                obj, _ = read_model(reader.model, values, 0)
                if reader.has_compat and obj is not None:
                    obj = obj._to_compat()
            else:
                obj = values[0]
                if reader.needs_convert:
                    obj = _convert_feature_value(reader.anno, obj)
            objs.append(obj)
        return objs

    return read


def is_model_value(obj: Any, model: type[BaseModel]) -> bool:
    """Accept another class with the same fields: a re-run notebook cell, or a File."""
    return isinstance(obj, model) or (
        isinstance(obj, BaseModel)
        and type(obj).model_fields.keys() == model.model_fields.keys()
    )


class _RowFlattener:
    """Compiled UDF-result flattener in DB column order."""

    __slots__ = ("annos", "is_tagged", "models", "names", "plain", "size")

    def __init__(self, graph: SchemaGraph) -> None:
        self.names = tuple(graph.roots)
        roots = tuple(graph.roots.values())
        self.annos = tuple(r.typ for r in roots)
        self.models = tuple(r.model_cls for r in roots)
        self.is_tagged = tuple(r.is_tagged_root for r in roots)
        self.size = len(self.annos)
        self.plain = all(r.is_leaf for r in roots)

    def _flatten_wrapper(self, obj: BaseModel, start: int) -> tuple:
        obj = _to_compat(obj)
        fields = tuple(type(obj).model_fields)
        rem = self.size - start
        if len(fields) != rem:
            raise ValueError(
                f"UDF returned {type(obj).__name__} with {len(fields)} fields, "
                f"expected {rem} values declared in output"
            )
        vals = tuple(getattr(obj, f) for f in fields)
        if self.plain and all(map(_PLAIN_VALUE_TYPES.__contains__, map(type, vals))):
            return vals
        return self._flatten_seq(vals, start)

    def _flatten_seq(self, seq: Sequence[Any], start: int) -> tuple:
        flat: list[Any] = []
        last = len(seq) - 1
        for offset, obj in enumerate(seq):
            i = start + offset
            obj = _to_compat(obj)
            anno, model = self.annos[i], self.models[i]
            if (self.is_tagged[i] and _union_value_match(obj, anno, self.names, i)) or (
                model is not None and (obj is None or is_model_value(obj, model))
            ):
                flat.extend(flatten_value(obj, anno))
            elif isinstance(obj, BaseModel):
                fields = list(type(obj).model_fields)
                if offset == last and (i < self.size - 1 or fields == [self.names[i]]):
                    flat.extend(self._flatten_wrapper(obj, i))
                else:
                    expected = model.__name__ if model is not None else str(anno)
                    raise ValueError(
                        f"UDF returned {type(obj).__name__} for output "
                        f"{self.names[i]!r}, expected {expected}"
                    )
            elif model is not None:
                raise ValueError(
                    f"UDF returned {type(obj).__name__} for output {self.names[i]!r}, "
                    f"expected {model.__name__}"
                )
            else:
                flat.append(obj)
        return tuple(flat)

    def __call__(self, result: Any) -> tuple:
        if self.plain:
            is_plain = _PLAIN_VALUE_TYPES.__contains__
            if self.size == 1 and is_plain(type(result)):
                return (result,)
            if (
                type(result) is tuple
                and len(result) == self.size
                and all(map(is_plain, map(type, result)))
            ):
                return result
        if self.size > 1:
            if isinstance(result, BaseModel):
                return self._flatten_wrapper(result, 0)
            if len(result) > self.size:
                raise ValueError(
                    f"UDF returned {len(result)} values but {self.size} are "
                    "declared in output"
                )
            return self._flatten_seq(result, 0)
        if isinstance(result, tuple):
            return result
        if (
            not self.is_tagged[0]
            and (model := self.models[0]) is not None
            and result is not None
            and not isinstance(result, model)
            and not model.model_fields.keys()
            <= getattr(type(result), "model_fields", {}).keys()
        ):
            raise UdfError(
                f"UDF returned an invalid value for output column {self.names[0]!r}. "
                f"Expected {model.__name__}, got {result!r} "
                f"(type: {type(result).__name__})."
            )
        return flatten_value(result, self.annos[0])


def make_row_flattener(graph: SchemaGraph) -> Callable[[Any], tuple]:
    """Compile a UDF-result flattener into DB column order once per schema."""
    return _RowFlattener(graph)
