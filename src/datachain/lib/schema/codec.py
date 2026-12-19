"""Pure physical row codec (flatten, hydrate, presence inference).

Derived directly from ``SchemaGraph`` — zero SQLAlchemy, zero ``File``, zero
query/func imports.
"""

import logging
import math
import types
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from functools import reduce
from inspect import isclass
from operator import itemgetter
from operator import or_ as bitwise_or
from typing import Any, NamedTuple, Union, get_args, get_origin

from pydantic import BaseModel, ValidationError

from datachain import json
from datachain.error import RowEncodeError
from datachain.lib.convert.flatten import flatten_value, union_value_match
from datachain.lib.convert.unflatten import read_union, unflatten_to_json_pos
from datachain.lib.data_model import (
    DataType,
    UnionLayout,
    annotation_parts,
    is_mapping_annotation,
    is_sequence_annotation,
    is_tuple_annotation,
    key_needs_json_decode,
    union_layout,
    unwrap_optional,
)
from datachain.lib.model_store import ModelStore

from .graph import ReadGuard, SchemaGraph, SchemaNode, presence_matches

logger = logging.getLogger(__name__)

_PLAIN_VALUE_TYPES = frozenset({str, int, float, bool, bytes, datetime, type(None)})


class SignalReader(NamedTuple):
    """How one signal is read: annotation, layout/model, DB columns, conversion."""

    anno: DataType
    layout: UnionLayout | None
    model: type[BaseModel] | None
    columns: list[str]
    needs_convert: bool
    guards: tuple[ReadGuard, ...] = ()
    has_compat: bool = False

    @property
    def is_plain(self) -> bool:
        return not self.needs_convert and self.layout is None and self.model is None


def has_compat_target(cls: Any) -> bool:
    return isinstance(cls, type) and "_compat_target" in cls.__dict__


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
            key_needs_json_decode(parts[0]) or _requires_row_conversion(parts[1])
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
        return (
            obj._to_compat()  # type: ignore[union-attr]
            if "_compat_target" in type(obj).__dict__
            else obj
        )
    if is_sequence_annotation(annotation):
        parts = annotation_parts(annotation)
        if parts and isinstance(value, (list, tuple)):
            positional = is_tuple_annotation(annotation) and len(parts) > 1
            converted = (
                list(value)
                if not positional and not _requires_row_conversion(parts[0])
                else [
                    _convert_feature_value(
                        parts[i] if positional and i < len(parts) else parts[0], item
                    )
                    if item is not None
                    else None
                    for i, item in enumerate(value)
                ]
            )
            return tuple(converted) if is_tuple_annotation(annotation) else converted
    elif is_mapping_annotation(annotation):
        parts = annotation_parts(annotation)
        if len(parts) == 2 and isinstance(value, Mapping):
            key_type, val_type = parts
            decode_keys = key_needs_json_decode(key_type)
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


def annotation_contains_type(annotation: Any, target: type) -> bool:
    """Whether a value declared as ``annotation`` could contain a ``target``."""

    def contains(current: Any, seen: set[type]) -> bool:
        if isclass(current) and issubclass(current, target):
            return True
        if parts := annotation_parts(current):
            return any(contains(part, seen) for part in parts)
        model = ModelStore.to_pydantic(current)
        if model is None or model in seen:
            return False
        seen.add(model)
        return any(
            contains(field.annotation, seen)
            for field in model.model_fields.values()
            if field.annotation is not None
        )

    return contains(annotation, set())


def build_signal_plan(
    graph: SchemaGraph,
    setup_names: Mapping[str, Any],
    read_guards: Mapping[str, tuple[ReadGuard, ...]],
) -> dict[str, SignalReader]:
    """Compile per-signal read descriptors from ``graph``."""
    plan: dict[str, SignalReader] = {}
    for name, root in graph.roots.items():
        anno = root.typ
        layout = union_layout(anno) if root.is_tagged_root else None
        model = root.model_cls if layout is None else None
        has_compat = (
            any(has_compat_target(arm) for arm in layout.arms)
            if layout is not None
            else has_compat_target(model)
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
                if reader.has_compat and "_compat_target" in type(obj).__dict__:
                    obj = obj._to_compat()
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


def _flatten_wrapper(
    obj: BaseModel,
    start: int,
    names: tuple[str, ...],
    annos: tuple[Any, ...],
    models: tuple[type[BaseModel] | None, ...],
    is_tagged: tuple[bool, ...],
    plain: bool,
) -> tuple:
    if "_compat_target" in type(obj).__dict__:
        obj = obj._to_compat()  # type: ignore[attr-defined]
    fields = tuple(type(obj).model_fields)
    rem = len(annos) - start
    if len(fields) != rem:
        raise ValueError(
            f"UDF returned {type(obj).__name__} with {len(fields)} fields, "
            f"expected {rem} values declared in output"
        )
    vals = tuple(getattr(obj, f) for f in fields)
    if plain and all(map(_PLAIN_VALUE_TYPES.__contains__, map(type, vals))):
        return vals
    return _flatten_seq(vals, start, names, annos, models, is_tagged, plain)


def _flatten_seq(
    seq: Sequence[Any],
    start: int,
    names: tuple[str, ...],
    annos: tuple[Any, ...],
    models: tuple[type[BaseModel] | None, ...],
    is_tagged: tuple[bool, ...],
    plain: bool,
) -> tuple:
    size = len(annos)
    flat: list[Any] = []
    last = len(seq) - 1
    for offset, obj in enumerate(seq):
        i = start + offset
        if "_compat_target" in type(obj).__dict__:
            obj = obj._to_compat()
        anno, model = annos[i], models[i]
        if (is_tagged[i] and union_value_match(obj, anno, names, i)) or (
            model is not None and (obj is None or isinstance(obj, model))
        ):
            flat.extend(flatten_value(obj, anno))
        elif isinstance(obj, BaseModel):
            fields = list(type(obj).model_fields)
            if offset == last and (i < size - 1 or fields == [names[i]]):
                flat.extend(
                    _flatten_wrapper(obj, i, names, annos, models, is_tagged, plain)
                )
            else:
                expected = model.__name__ if model is not None else str(anno)
                raise ValueError(
                    f"UDF returned {type(obj).__name__} for output {names[i]!r}, "
                    f"expected {expected}"
                )
        elif model is not None:
            raise ValueError(
                f"UDF returned {type(obj).__name__} for output {names[i]!r}, "
                f"expected {model.__name__}"
            )
        else:
            flat.append(obj)
    return tuple(flat)


def make_row_flattener(graph: SchemaGraph) -> Callable[[Any], tuple]:
    """Compile a UDF-result flattener into DB column order once per schema."""
    names = tuple(graph.roots)
    roots = tuple(graph.roots.values())
    annos = tuple(r.typ for r in roots)
    models = tuple(r.model_cls for r in roots)
    is_tagged = tuple(r.is_tagged_root for r in roots)
    size = len(annos)
    plain = all(r.is_leaf for r in roots)
    is_plain = _PLAIN_VALUE_TYPES.__contains__

    def flatten_row(result: Any) -> tuple:
        if plain:
            if size == 1 and is_plain(type(result)):
                return (result,)
            if (
                type(result) is tuple
                and len(result) == size
                and all(map(is_plain, map(type, result)))
            ):
                return result
        if size > 1:
            if isinstance(result, BaseModel):
                return _flatten_wrapper(
                    result, 0, names, annos, models, is_tagged, plain
                )
            if len(result) > size:
                raise ValueError(
                    f"UDF returned {len(result)} values but {size} are "
                    "declared in output"
                )
            return _flatten_seq(result, 0, names, annos, models, is_tagged, plain)
        if isinstance(result, tuple):
            return result
        if (
            not is_tagged[0]
            and models[0] is not None
            and result is not None
            and not isinstance(result, BaseModel)
        ):
            raise RowEncodeError(0, result)
        return flatten_value(result, annos[0])

    return flatten_row


def _arm_probe_cols(arm: SchemaNode) -> tuple[str, ...]:
    if arm.is_leaf:
        return (arm.db_name,)
    cols: list[str] = []
    stack = list(reversed(arm.data_children))
    while stack:
        cur = stack.pop()
        if cur.is_tagged_root:
            assert cur.tag_node is not None
            cols.append(cur.tag_node.db_name)
        elif cur.is_leaf:
            cols.append(cur.db_name)
        else:
            stack.extend(reversed(cur.data_children))
    return tuple(cols)


def make_record_presence_inferrer(
    graph: SchemaGraph,
) -> Callable[[dict[str, Any]], None] | None:
    """Compile a per-record presence discriminator inferrer for ``read_records()``."""
    if not graph.tagged_roots:
        return None
    plan = [
        (
            node.tag_node.db_name,
            tuple(g.presence for g in node.enclosing_guards),
            [(node.guards[-1].arm_tag, _arm_probe_cols(node))]
            if node.kind == "optional_model"
            else [(arm.raw_name, _arm_probe_cols(arm)) for arm in node.data_children],
        )
        for node in reversed(graph.tagged_roots)
        if node.tag_node is not None
    ]

    def infer(flat: dict[str, Any]) -> None:
        for tc, enclosing, arms in plan:
            if tc in flat or any(
                enc_tc in flat and not presence_matches(flat[enc_tc], enc_arm)
                for enc_tc, enc_arm in enclosing
            ):
                continue
            for name, arm_leaves in arms:
                if any(flat.get(col) is not None for col in arm_leaves):
                    flat[tc] = name
                    break

    return infer
