r"""Runtime row codecs, UDF slicing, type-tag inference, and ``File`` streams.

Invariants:
- Weak-keyed ``_FILE_BEARING_FIELDS`` cache stores field names only so dynamic
  models stay GC-able.
- ``_all_values_none`` treats SQLite ``NaN`` floats and ClickHouse empty strings
  for absent collections consistently when hydrating optional models.
- ``make_type_tag_inferrer`` preserves ``to_records()`` round-trips.
"""

import logging
import math
import types
import weakref
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from datetime import datetime
from inspect import isclass
from operator import itemgetter
from typing import TYPE_CHECKING, Any, NamedTuple, Union, get_args, get_origin

from fsspec import Callback
from fsspec.callbacks import DEFAULT_CALLBACK
from pydantic import BaseModel, ValidationError

from datachain import json
from datachain.lib.convert.flatten import (
    flatten,
    flatten_value,
    union_value_match,
)
from datachain.lib.convert.unflatten import (
    read_union,
    unflatten_to_json_pos,
)
from datachain.lib.data_model import (
    DataType,
    UnionLayout,
    annotation_parts,
    arm_for_tag,
    is_mapping_annotation,
    is_sequence_annotation,
    is_tuple_annotation,
    key_needs_json_decode,
    union_layout,
    unwrap_optional,
)
from datachain.lib.file import File
from datachain.lib.model_store import ModelStore

from .errors import SignalResolvingError
from .graph import ReadGuard, SchemaGraph, SchemaNode, presence_matches
from .resolver import resolve_node

if TYPE_CHECKING:
    from datachain.catalog import Catalog

logger = logging.getLogger(__name__)

# Values a plain output column takes as they are: a result of them is its own row.
_PLAIN_VALUE_TYPES = frozenset({str, int, float, bool, bytes, datetime, type(None)})

# Weak keys keep dynamically created models collectable in long-lived processes.
_FILE_BEARING_FIELDS: MutableMapping[type[BaseModel], tuple[str, ...]] = (
    weakref.WeakKeyDictionary()
)


class SignalReader(NamedTuple):
    """How one signal is read: annotation, layout/model, DB columns, conversion."""

    anno: DataType
    layout: UnionLayout | None
    model: type[BaseModel] | None
    columns: list[str]
    needs_convert: bool
    guards: tuple[ReadGuard, ...] = ()

    @property
    def is_plain(self) -> bool:
        return (
            not self.needs_convert
            and self.layout is None
            and self.model is None
            and not self.guards
        )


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
        if is_tuple_annotation(annotation):
            return bool(parts)
        return any(_requires_row_conversion(part) for part in parts)
    return False


def _reader_for_node(
    node: SchemaNode,
    *,
    columns: list[str] | None = None,
    guards: tuple[ReadGuard, ...] = (),
) -> SignalReader:
    anno = node.typ
    layout = union_layout(anno) if node.is_tagged_root else None
    model = node.model_cls if layout is None else None
    return SignalReader(
        anno=anno,
        layout=layout,
        model=model,
        columns=(
            [leaf.db_name for leaf in node.iter_leaves()]
            if columns is None
            else columns
        ),
        needs_convert=(
            False
            if layout is not None or model is not None
            else _requires_row_conversion(anno)
        ),
        guards=guards,
    )


def build_signal_plan(
    graph: SchemaGraph,
    setup_func: Mapping[str, Callable],
    read_guards: Mapping[str, tuple[ReadGuard, ...]] | None = None,
) -> dict[str, SignalReader]:
    """Compute each signal's reader once per schema instead of on every row."""
    return {
        name: _reader_for_node(
            root,
            columns=[] if name in setup_func else None,
            guards=read_guards.get(name, ()) if read_guards else (),
        )
        for name, root in graph.roots.items()
    }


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


def _convert_feature_value(annotation: DataType, value: Any) -> Any:
    """Convert raw warehouse value into declared Python annotation if needed."""
    if value is None:
        return None

    result = value
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        inner, has_none = unwrap_optional(annotation)
        if not has_none or get_origin(inner) in (Union, types.UnionType):
            return result
        annotation = inner

    if ModelStore.is_pydantic(annotation):
        if not isinstance(value, annotation) and isinstance(value, Mapping):
            result = annotation(**value)
    elif is_sequence_annotation(annotation):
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
            result = tuple(converted) if is_tuple_annotation(annotation) else converted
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
            result = out
    return result


def make_row_reader(
    signal_plan: Mapping[str, SignalReader],
    get_setup_values: Callable[[], dict[str, Any] | None],
    columns: Sequence[str],
) -> Callable[[Any], list[Any]]:
    """Compile a per-row reader for ``columns`` once per query."""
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

    plan = []
    for name, reader in signal_plan.items():
        keys = [positions[c] for c in reader.columns]
        getter = itemgetter(*keys) if keys else None
        guard_checks = tuple(
            (positions[tag], arm) for tag, arm in reader.guards if tag in positions
        )
        plan.append((name, reader, getter, len(keys), guard_checks))

    def read(row: Any) -> list[Any]:
        setup = get_setup_values()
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
            elif reader.model is not None:
                obj, _ = read_model(reader.model, values, 0)
            else:
                obj = values[0]
                if reader.needs_convert:
                    obj = _convert_feature_value(reader.anno, obj)
            objs.append(obj)
        return objs

    return read


def make_row_flattener(graph: SchemaGraph) -> Callable[[Any], tuple]:
    """Compile a UDF-result flattener into DB column order once per schema."""
    annos = list(graph.values.values())
    names = list(graph.values)
    size = len(annos)
    plain = all(r.is_leaf for r in graph.roots.values())
    is_plain = _PLAIN_VALUE_TYPES.__contains__

    def obj_values(obj: Any) -> Sequence[Any]:
        return flatten(obj) if isinstance(obj, BaseModel) else [obj]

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
        if size > 1 and not isinstance(result, BaseModel):
            if len(result) > size:
                raise ValueError(
                    f"UDF returned {len(result)} values but {size} are "
                    "declared in output"
                )
            flat: list[Any] = []
            for i, (obj, anno) in enumerate(zip(result, annos, strict=False)):
                if union_value_match(obj, anno, names[i:]):
                    flat.extend(flatten_value(obj, anno))
                else:
                    flat.extend(obj_values(obj))
            return tuple(flat)
        if isinstance(result, tuple):
            return result
        if size == 1:
            return flatten_value(result, annos[0])
        return tuple(obj_values(result))

    return flatten_row


def _annotation_contains_type(annotation: Any, target: type) -> bool:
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


def _file_bearing_fields(model: type[BaseModel]) -> tuple[str, ...]:
    try:
        return _FILE_BEARING_FIELDS[model]
    except KeyError:
        pass
    fields = tuple(
        name
        for name, finfo in model.model_fields.items()
        if finfo.annotation is not None
        and _annotation_contains_type(finfo.annotation, File)
    )
    if getattr(model, "__pydantic_complete__", True):
        _FILE_BEARING_FIELDS[model] = fields
    return fields


def file_stream_params(
    values: Mapping[str, DataType], setup_func: Mapping[str, Callable]
) -> dict[str, bool]:
    return {
        name: name in setup_func
        for name, annotation in values.items()
        if name in setup_func or _annotation_contains_type(annotation, File)
    }


def _set_file_stream(
    obj: Any,
    catalog: "Catalog",
    cache: bool = False,
    download_cb: Callback = DEFAULT_CALLBACK,
    _seen: set[int] | None = None,
) -> None:
    seen = _seen if _seen is not None else set()
    if id(obj) in seen:
        return
    seen.add(id(obj))

    if isinstance(obj, File):
        obj._set_stream(catalog, caching_enabled=cache, download_cb=download_cb)

    if isinstance(obj, BaseModel):
        for field in _file_bearing_fields(type(obj)):
            _set_file_stream(getattr(obj, field), catalog, cache, download_cb, seen)
    elif isinstance(obj, Mapping):
        for key, value in obj.items():
            _set_file_stream(key, catalog, cache, download_cb, seen)
            _set_file_stream(value, catalog, cache, download_cb, seen)
    elif isinstance(obj, (set, Sequence)) and not isinstance(obj, (str, bytes)):
        for value in obj:
            _set_file_stream(value, catalog, cache, download_cb, seen)


def set_file_streams(
    values: Mapping[str, DataType],
    stream_params: Mapping[str, bool],
    objs: Sequence[Any],
    catalog: "Catalog",
    cache: bool = False,
    download_cb: Callback = DEFAULT_CALLBACK,
) -> None:
    """Bind ``Catalog`` streams on every ``File`` reachable from ``objs``."""
    if not stream_params:
        return
    for obj, name in zip(objs, values, strict=True):
        if (is_setup := stream_params.get(name)) is None:
            continue
        if is_setup and not isinstance(obj, BaseModel):
            continue
        _set_file_stream(obj, catalog, cache, download_cb)


def slice_schema_values(
    graph: SchemaGraph,
    params: dict[str, DataType | Any],
    setup: dict[str, Callable] | None = None,
    is_batch: bool = False,
) -> tuple[dict[str, DataType], dict[str, tuple[ReadGuard, ...]]]:
    """Validate and resolve UDF input parameter types against ``graph``."""
    setup_params = setup.keys() if setup else ()
    schema: dict[str, DataType] = {}
    guards: dict[str, tuple[ReadGuard, ...]] = {}

    for param, param_type in params.items():
        if param in setup_params:
            schema[param] = str
            continue

        node = resolve_node(graph, param)
        key = node.dotted
        if key in schema:
            raise SignalResolvingError(
                param.split("."), f"resolves to duplicate signal '{key}'"
            )
        if node.read_guards:
            guards[key] = node.read_guards
        schema_type = node.typ
        if param_type is Any:
            schema[key] = schema_type
            continue

        param_origin = get_origin(param_type)
        schema_inner, schema_opt = unwrap_optional(schema_type)
        can_be_none = schema_opt or bool(node.enclosing_guards)
        if can_be_none:
            if schema_opt and node.is_leaf:
                schema_type = schema_inner
            param_inner, param_opt = unwrap_optional(param_type)
            if param_opt:
                param_type = param_inner

        if is_batch:
            if param_type is list:
                schema[key] = schema_type
                continue
            if param_origin is not list:
                raise SignalResolvingError(
                    param.split("."), "is not a list; annotate it as list[T]"
                )
            param_type = get_args(param_type)[0]
            if param_type is Any:
                schema[key] = schema_type
                continue
            if can_be_none:
                param_type = unwrap_optional(param_type)[0]

        if param_type == schema_inner or (
            isclass(param_type)
            and isclass(schema_inner)
            and issubclass(param_type, File)
            and issubclass(schema_inner, File)
        ):
            schema[key] = schema_type
            continue

        raise SignalResolvingError(
            param.split("."), f"types mismatch: {param_type} != {schema_inner}"
        )

    return schema, guards


def _arm_probe_cols(arm: SchemaNode) -> tuple[str, ...]:
    """Direct non-tag leaves + immediate nested tagged roots' ``_type_tag`` cols."""
    if arm.is_leaf:
        return (arm.db_name,)
    cols: list[str] = []
    stack = list(reversed(arm.data_children))
    while stack:
        cur = stack.pop()
        if cur.is_tagged_root:
            assert cur.type_tag_col is not None
            cols.append(cur.type_tag_col)
        elif cur.is_leaf:
            cols.append(cur.db_name)
        else:
            stack.extend(reversed(cur.data_children))
    return tuple(cols)


def make_type_tag_inferrer(graph: SchemaGraph) -> Callable[[dict[str, Any]], None]:
    """Compile a per-record ``_type_tag`` inferrer for ``read_records()``."""
    plan = [
        (
            node.type_tag_col,
            tuple(g.presence for g in node.enclosing_guards),
            [(name, _arm_probe_cols(arm)) for name, arm in node.iter_arms()],
        )
        for node in reversed(graph.tagged_roots)
        if node.type_tag_col is not None
    ]

    def infer(flat: dict[str, Any]) -> None:
        for tc, enclosing, arms in plan:
            if tc in flat:
                continue
            if any(
                enc_tc in flat and not presence_matches(flat[enc_tc], enc_arm)
                for enc_tc, enc_arm in enclosing
            ):
                continue
            for name, arm_leaves in arms:
                if any(flat.get(col) is not None for col in arm_leaves):
                    flat[tc] = name
                    break

    return infer


def make_arm_subset_reader(
    sig_node: SchemaNode,
    arms: Sequence[SchemaNode],
    catalog: "Catalog",
    cache: bool = False,
) -> tuple[list[str], Callable[[Sequence[Any]], Any]]:
    """Compile a narrow projection & reader hydrating only ``arms`` of a union node."""
    assert sig_node.type_tag_col is not None
    layout = union_layout(sig_node.typ)
    assert layout is not None
    db_cols: list[str] = [sig_node.type_tag_col]
    arm_readers: dict[Any, tuple[Callable[[Any], list[Any]], int, int]] = {}
    for arm in arms:
        reader = _reader_for_node(arm)
        start = len(db_cols)
        db_cols.extend(reader.columns)
        arm_readers[arm.typ] = (
            make_row_reader({arm.dotted: reader}, lambda: None, reader.columns),
            start,
            len(db_cols),
        )

    def read_row(row: Sequence[Any]) -> Any:
        active = arm_for_tag(layout, row[0])
        if active is None or active not in arm_readers:
            return None
        read, start, end = arm_readers[active]
        obj = read(row[start:end])[0]
        _set_file_stream(obj, catalog, cache)
        return obj

    return db_cols, read_row
