"""How DataChain lays out signals in Parquet, Lance and CSV files."""

from collections.abc import Collection, Iterable, Iterator, Sequence
from datetime import datetime
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
    TypeGuard,
    get_args,
)

import pyarrow as pa
import pyarrow.compute as pc

from datachain import json
from datachain.data_storage.codec import to_json_text
from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.data_model import (
    TYPE_TAG_FIELD,
    arm_for_tag,
    arm_selector,
    is_sequence_annotation,
    is_tuple_annotation,
    union_layout,
    unwrap_optional,
)
from datachain.lib.file import File
from datachain.lib.model_store import ModelStore
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.utils import normalize_col_names
from datachain.sql.types import Array, Binary, Boolean, DateTime, Float, Int64, String

if TYPE_CHECKING:
    from pydantic import BaseModel

    from datachain.lib.data_model import UnionLayout
    from datachain.lib.signal_schema import AddedFileColumn

    # A parent's tag column, its layout, and the arm holding the path read.
    ParentTag = tuple[str, UnionLayout, Any]


# Rows per scanned batch: small enough to bound memory over many files.
DEFAULT_BATCH_SIZE = 2**14

DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY = b"DataChain SignalSchema"
DATACHAIN_FORMAT_VERSION_PARQUET_KEY = b"DataChain format version"
# The table version DataChain committed; a later version may hold other rows.
DATACHAIN_TABLE_VERSION_KEY = b"DataChain table version"
# Immutable dataset-version UUID owning a committed Lance table version.
DATACHAIN_LANCE_OWNER_KEY = b"datachain:lance_owner"
# Version 2 marks optional every signal that holds a null, one column per leaf;
# version 3 also nests DataModel signals as Arrow structs. Files without the key
# are version 1 and may hold nulls in non-optional signals.
# The newest version read, and the one Lance is written in.
DATACHAIN_FORMAT_VERSION = 3
# Parquet is written flat: released readers find a model's leaves by column name.
PARQUET_FORMAT_VERSION = 2
CSV_FORMAT_VERSION = 2


DATASET_FORMAT_BY_EXT = {
    ".parquet": "parquet",
    ".pq": "parquet",
    ".lance": "lance",
    ".csv": "csv",
    ".tsv": "tsv",
}
# The dataset file formats, as `format=` names them.
DATASET_FORMATS = tuple(dict.fromkeys(DATASET_FORMAT_BY_EXT.values()))


def infer_dataset_format(path: str) -> str | None:
    low = path.lower()
    return next((v for k, v in DATASET_FORMAT_BY_EXT.items() if low.endswith(k)), None)


def parquet_metadata(signal_schema: SignalSchema, version: int) -> dict[bytes, bytes]:
    return {
        DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY: json.dumps(
            signal_schema.serialize(), ensure_ascii=False
        ).encode(),
        DATACHAIN_FORMAT_VERSION_PARQUET_KEY: str(version).encode(),
    }


def optional_unless_null_free(
    signals: dict[str, Any], null_free: Collection[str]
) -> dict[str, Any]:
    """Make each signal optional unless its column, or its union tag, is in
    `null_free`. A model is left as declared: its fields have their own columns."""
    return {
        path: anno
        if ModelStore.is_pydantic(anno)
        or path in null_free
        or f"{path}.{TYPE_TAG_FIELD}" in null_free
        or unwrap_optional(anno)[1]
        else anno | None
        for path, anno in signals.items()
    }


def format_version(schema: pa.Schema) -> int:
    """The DataChain format version of a file written by DataChain."""
    return int((schema.metadata or {}).get(DATACHAIN_FORMAT_VERSION_PARQUET_KEY, 1))


def check_format_version(
    path: str, version: int, newest: int = DATACHAIN_FORMAT_VERSION
) -> None:
    if version > newest:
        raise ValueError(
            f"'{path}' was written by a newer DataChain (format {version}); "
            "upgrade datachain"
        )


class Leaf(NamedTuple):
    """A leaf column of the output in a file written by DataChain: the file column,
    whether it may hold None, and the tag leaf, by index, and arm name that must
    match for it to hold a value. A tag has its union layout, and the parent's
    when its file column is the parent's tag."""

    column: str
    optional: bool
    gate: tuple[int, str] | None = None
    layout: "UnionLayout | None" = None
    parent: "ParentTag | None" = None


def add_leaves(
    leaves: list[Leaf],
    anno: Any,
    path: str,
    gate: tuple[int, str] | None,
    parent: "ParentTag | None" = None,
) -> None:
    """Add the leaves of a field at `path`, in `iter_field_columns` order."""
    if (layout := union_layout(anno)) is not None:
        tag = f"{path}.{TYPE_TAG_FIELD}"
        if parent is not None:
            tag = parent[0]
        leaves.append(Leaf(tag, layout.has_none, gate, layout, parent))
        tag_index = len(leaves) - 1
        for arm in layout.arms:
            name = arm_selector(arm)
            arm_path = f"{path}.{name}" if layout.use_slots else path
            _add_model_leaves(leaves, arm, arm_path, (tag_index, name))
        return
    _add_model_leaves(leaves, anno, path, gate)


def _add_model_leaves(
    leaves: list[Leaf], anno: Any, path: str, gate: tuple[int, str] | None
) -> None:
    inner, optional = unwrap_optional(anno)
    if (model := ModelStore.to_pydantic(inner)) is None:
        leaves.append(Leaf(path, optional, gate))
        return
    for name, info in model.model_fields.items():
        add_leaves(leaves, info.annotation, f"{path}.{name}", gate)


def leaf_batch(
    file: File, leaves: list[Leaf], batch: pa.RecordBatch | pa.Table
) -> pa.RecordBatch:
    """The leaves' columns as the DB stores them: a tag as the name of the arm it
    selects, and a leaf None where its tag doesn't select its arm."""
    columns: list[pa.Array] = []
    for leaf in leaves:
        col = batch.column(leaf.column)
        column = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
        if leaf.layout is not None:
            column = _type_tags(column, leaf.layout, leaf.parent)
        present = None
        if leaf.gate is not None:
            tag, arm = leaf.gate
            present = pc.fill_null(pc.equal(columns[tag], arm), False)
        if not leaf.optional and _holds_none(column, present):
            raise ValueError(f"'{file.path}' holds None in {leaf.column}")
        if present is not None:
            column = _masked(column, present)
        columns.append(column)
    return pa.RecordBatch.from_arrays(
        columns, names=[str(i) for i in range(len(columns))]
    )


def _type_tags(
    column: pa.Array, layout: "UnionLayout", parent: "ParentTag | None"
) -> pa.Array:
    """Each tag as the name of the arm it selects, None where none. A parent's tag
    selects an arm only where it selects the arm of the parent holding it."""
    encoded = column.dictionary_encode()
    names = []
    for tag in encoded.dictionary.to_pylist():
        if parent is not None and arm_for_tag(parent[1], tag) is not parent[2]:
            tag = None
        arm = arm_for_tag(layout, tag)
        names.append(None if arm is None else arm_selector(arm))
    return pa.array(names, pa.string()).take(encoded.indices)


def _holds_none(column: pa.Array, present: pa.Array | None) -> bool:
    if present is None:
        return column.null_count > 0
    nulls = _storage(column).is_null()
    return pc.any(pc.and_(present, nulls)).as_py()


def _masked(column: pa.Array, present: pa.Array) -> pa.Array:
    """The column, None where not present."""
    storage = _storage(column)
    masked = pc.if_else(present, storage, pa.scalar(None, storage.type))
    if isinstance(column.type, pa.BaseExtensionType):
        return pa.ExtensionArray.from_storage(column.type, masked)
    return masked


def _storage(column: pa.Array) -> pa.Array:
    return column.storage if isinstance(column.type, pa.BaseExtensionType) else column


# The SQL types of the signals' Python types, see `python_to_sql`.
_ARROW_TYPES: dict[Any, pa.DataType] = {
    String: pa.string(),
    Boolean: pa.bool_(),
    Int64: pa.int64(),
    Float: pa.float64(),
    DateTime: pa.timestamp("us", tz="UTC"),
    Binary: pa.binary(),
}


def _arrow_type(sql_type: Any) -> pa.DataType:
    """The Arrow type a column of this SQL type is written as. A column holding
    JSON at any depth, or of a type with no Arrow type here, is JSON text, which
    keeps any value."""
    if isinstance(sql_type, Array):
        item = _arrow_type(sql_type.item_type)
        return item if isinstance(item, pa.JsonType) else pa.list_(item)
    key = sql_type if isinstance(sql_type, type) else type(sql_type)
    return _ARROW_TYPES.get(key, pa.json_())


def _model_struct_type(model: type["BaseModel"]) -> pa.DataType:
    # A fixed struct can't hold extras or custom-serialized values: keep JSON.
    cfg, dec = model.model_config, model.__pydantic_decorators__
    if (
        not model.model_fields
        or cfg.get("extra") == "allow"
        or cfg.get("ser_json_bytes", "utf8") != "utf8"
        or cfg.get("val_json_bytes", "utf8") != "utf8"
        or dec.field_serializers
        or dec.model_serializers
    ):
        return pa.json_()
    fields = []
    for name, info in model.model_fields.items():
        if info.serialization_alias not in (None, name) or (
            cfg.get("serialize_by_alias") and info.alias not in (None, name)
        ):
            return pa.json_()
        f_inner = unwrap_optional(info.annotation)[0]
        if (sub := ModelStore.to_pydantic(f_inner)) is not None:
            ft = _model_struct_type(sub)
        else:
            ft = _anno_arrow_type(info.annotation)
        if isinstance(ft, pa.JsonType):
            return pa.json_()
        fields.append(pa.field(name, ft))
    return pa.struct(fields)


def _anno_arrow_type(anno: Any) -> pa.DataType:
    inner, _ = unwrap_optional(anno)
    if (
        is_sequence_annotation(inner)
        and not is_tuple_annotation(inner)
        and (args := get_args(inner))
    ):
        item_inner = unwrap_optional(args[0])[0]
        if (model := ModelStore.to_pydantic(item_inner)) is not None:
            st = _model_struct_type(model)
            return pa.json_() if isinstance(st, pa.JsonType) else pa.list_(st)
        item = _anno_arrow_type(args[0])
        return item if isinstance(item, pa.JsonType) else pa.list_(item)
    try:
        sql_type = python_to_sql(inner)
    except TypeError:
        sql_type = None
    return _arrow_type(sql_type)


def parquet_schema(
    signal_schema: SignalSchema, *, include_sentinels: bool = True
) -> pa.Schema:
    """The Arrow schema of the signals' columns, as Parquet stores them."""
    fields = [
        pa.field(".".join(path), _anno_arrow_type(anno))
        for path, anno, has_subtree, _ in signal_schema.get_flat_tree(
            include_sentinels=include_sentinels
        )
        if not has_subtree
    ]
    return pa.schema(fields)


def has_struct(arrow_type: pa.DataType) -> bool:
    if pa.types.is_struct(arrow_type):
        return True
    if isinstance(arrow_type, pa.ListType):
        return has_struct(arrow_type.value_type)
    return False


def _prep_struct(value: Any, arrow_type: pa.DataType) -> Any:
    if value is None:
        return None
    if isinstance(arrow_type, pa.ListType):
        return [_prep_struct(v, arrow_type.value_type) for v in value]
    if pa.types.is_struct(arrow_type):
        d = (
            {f.name: getattr(value, f.name, None) for f in arrow_type}
            if hasattr(type(value), "model_fields")
            else value
        )
        return {f.name: _prep_struct(d.get(f.name), f.type) for f in arrow_type}
    if pa.types.is_timestamp(arrow_type) and isinstance(value, str):
        return datetime.fromisoformat(value)
    if pa.types.is_binary(arrow_type) and isinstance(value, str):
        return value.encode("utf-8")
    return value


def to_arrow(values: list[Any], arrow_type: pa.DataType) -> pa.Array:
    """The values as an Arrow array of `arrow_type`; raises on a value of another
    kind or a fraction for an int."""
    if isinstance(arrow_type, pa.JsonType):
        texts = [None if v is None else to_json_text(v) for v in values]
        return pa.array(texts, arrow_type)
    if has_struct(arrow_type):
        return pa.array([_prep_struct(v, arrow_type) for v in values], arrow_type)
    if (arr := pa.array(values)).type == arrow_type:
        return arr
    arr.cast(arrow_type)
    return pa.array(values, arrow_type)


def is_written_by_datachain(schema: "pa.Schema | None") -> TypeGuard["pa.Schema"]:
    if schema is None or not schema.metadata:
        return False
    return DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY in schema.metadata


def get_datachain_schema(schema: "pa.Schema | None") -> SignalSchema | None:
    """Return a restored SignalSchema from parquet metadata, if any is found."""
    if is_written_by_datachain(schema):
        return SignalSchema.deserialize(
            json.loads(schema.metadata[DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY])
        )
    return None


def missing_file_columns(
    schema: pa.Schema, signal_schema: SignalSchema
) -> Iterator[tuple[str, "AddedFileColumn", bool]]:
    """Missing inherited File fields under a stored parent, and whether the
    writer predated each field."""
    present = set(schema.names)
    custom_types = None
    for info in signal_schema.added_file_columns():
        name = ".".join(info.path)
        prefix = ".".join(info.path[:-1]) + "."
        if name in present or not any(c.startswith(prefix) for c in present):
            continue
        if custom_types is None:
            raw = json.loads(schema.metadata[DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY])
            types = raw.get("_custom_types")
            custom_types = types if isinstance(types, dict) else {}
        entry = custom_types.get(ModelStore.get_name(info.owner))
        fields = entry if isinstance(entry, dict) else {}
        if isinstance(nested := fields.get("fields"), dict):
            fields = nested
        yield name, info, info.field not in fields


def col_name_map(names: Sequence[str]) -> dict[str, str]:
    return {n: n for n in names} | normalize_col_names(list(names))


def _storage_field(f: pa.Field) -> pa.Field:
    """The field with Lance extension types as their storage, and blobs as the
    bytes a table scan reads."""
    if (ext := getattr(f.type, "extension_name", "")).startswith("lance."):
        blob = ext.startswith("lance.blob")
        return f.with_type(pa.large_binary() if blob else f.type.storage_type)
    t = f.type
    if pa.types.is_struct(t):
        children = [_storage_field(t.field(i)) for i in range(t.num_fields)]
        return f.with_type(pa.struct(children))
    if pa.types.is_fixed_size_list(t):
        return f.with_type(pa.list_(_storage_field(t.value_field), t.list_size))
    if pa.types.is_list(t) or pa.types.is_large_list(t):
        make = pa.large_list if pa.types.is_large_list(t) else pa.list_
        return f.with_type(make(_storage_field(t.value_field)))
    if pa.types.is_map(t):
        key, item = _storage_field(t.key_field), _storage_field(t.item_field)
        return f.with_type(pa.map_(key, item, t.keys_sorted))
    return f


def _flat_fields(
    fields: Iterable[pa.Field], prefix: str = "", nullable: bool = False
) -> Iterator[pa.Field]:
    """The leaf fields of nested structs, as Table.flatten makes them."""
    for f in fields:
        if pa.types.is_struct(f.type):
            yield from _flat_fields(
                f.type, f"{prefix}{f.name}.", nullable or f.nullable
            )
        else:
            yield f.with_name(prefix + f.name).with_nullable(nullable or f.nullable)


def flatten_structs(t: pa.Table) -> pa.Table:
    while any(pa.types.is_struct(f.type) for f in t.schema):
        t = t.flatten()
    return t


def align_arrow(
    raw: pa.RecordBatch | pa.Table | None,
    schema: pa.Schema,
    columns: Sequence[str],
    *,
    as_batch: bool | None = None,
    rows: int = 0,
) -> Any:
    if as_batch is None:
        as_batch = isinstance(raw, pa.RecordBatch)
    present = set(raw.schema.names) if raw is not None else set()
    n = raw.num_rows if raw is not None else rows
    fields = [schema.field(c) for c in columns]
    cls = pa.RecordBatch if as_batch else pa.Table
    if not fields:  # from_arrays([]) would drop the row count
        return cls.from_arrays([pa.nulls(n)], names=["_"]).select([])
    arrays = []
    for f in fields:
        if raw is not None and f.name in present:
            col = raw.column(f.name)
            if as_batch and isinstance(col, pa.ChunkedArray):
                col = col.combine_chunks()
            arrays.append(col if col.type == f.type else col.cast(f.type))
        else:
            arrays.append(pa.nulls(n, f.type))
    return cls.from_arrays(arrays, schema=pa.schema(fields, metadata=schema.metadata))


def decode_struct_schema(
    schema: pa.Schema, dc_read: bool = False, *, validate_metadata: bool = False
) -> pa.Schema:
    schema = pa.schema(map(_storage_field, schema), metadata=schema.metadata)
    signal_schema = get_datachain_schema(schema)
    if signal_schema is None and not dc_read:
        return schema
    written = (
        {f.name: f.type for f in parquet_schema(signal_schema)}
        if signal_schema is not None
        else {}
    )
    fields = (
        leaf
        for f in schema
        for leaf in ([f] if f.name in written else _flat_fields([f]))
    )
    flat = pa.schema(
        [
            f.with_type(pa.json_())
            if (f.metadata or {}).get(b"datachain:json") == b"true"
            else f
            for f in fields
        ],
        metadata=schema.metadata,
    )
    if validate_metadata and not dc_read and signal_schema is not None:
        legacy = format_version(schema) < 3
        for name, _, writer_lacked in missing_file_columns(flat, signal_schema):
            if writer_lacked:
                written.pop(name, None)
        if (
            len(flat) != len(written)
            or set(flat.names) != written.keys()
            or any(
                f.type != written[f.name]
                and not (
                    legacy
                    and isinstance(f.type, pa.JsonType)
                    and has_struct(written[f.name])
                )
                for f in flat
            )
        ):
            meta = {
                k: v
                for k, v in (schema.metadata or {}).items()
                if k != DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY
            }
            return schema.with_metadata(meta or None)
    return flat
