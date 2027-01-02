"""The one conversion between Python values and a warehouse's stored values: a
`TypeCodec` per SQL type (`AbstractWarehouse.type_codec`), compiled per row of
columns into a `RowCodec`. Codecs hold functions and partials only, so they pickle."""

import math
import numbers
import sys
from collections.abc import Callable, Iterable, Iterator, Sequence
from copy import deepcopy
from datetime import MAXYEAR, MINYEAR, UTC, datetime
from functools import partial
from itertools import islice
from typing import TYPE_CHECKING, Any, NamedTuple

from pydantic import BaseModel, RootModel

from datachain import json
from datachain.error import RowEncodeError
from datachain.lib.model_store import ModelStore

if TYPE_CHECKING:
    import pyarrow as pa

DECODE_BATCH_SIZE = 16
_IMMUTABLE_DEFAULT_TYPES = frozenset(
    {type(None), str, bytes, bool, int, float, datetime}
)


class TypeCodec(NamedTuple):
    """`kept` value types are stored as they are, `encode` converts (or rejects)
    any other non-None value, None is stored and NULL read as `default`, `decode`
    reads a stored value (None: as it is); `encode_column` encodes an Arrow column."""

    kept: frozenset[type]
    encode: Callable[[Any], Any]
    default: Any = None
    decode: Callable[[Any], Any] | None = None
    encode_column: "Callable[[pa.Array], pa.Array | None] | None" = None


def _identity(value: Any) -> Any:
    return value


# A column whose values are stored and read as they are (sys and non-DataChain types).
PASSTHROUGH = TypeCodec(kept=frozenset(), encode=_identity)


def _fresh_default(default: Any) -> Any:
    # deepcopy treats float as atomic; NaN identity affects container equality.
    if type(default) is float and math.isnan(default):
        return float("nan")
    return deepcopy(default)


class RowCodec:
    """Encodes and decodes rows of a fixed list of columns, one `TypeCodec` each."""

    def __init__(self, codecs: Sequence[TypeCodec]) -> None:
        self.codecs = tuple(codecs)
        # values of these types are stored as they are, by column (None: all)
        self._kept = [
            None
            if c is PASSTHROUGH
            else c.kept | ({type(None)} if c.default is None else set())
            for c in self.codecs
        ]
        self._encoded = [
            (i, c, kept)
            for i, (c, kept) in enumerate(zip(self.codecs, self._kept, strict=True))
            if kept is not None
        ]
        self._decoded = [
            (
                i,
                c.decode or _identity,
                c.default,
                type(c.default) not in _IMMUTABLE_DEFAULT_TYPES
                or (type(c.default) is float and math.isnan(c.default)),
            )
            for i, c in enumerate(self.codecs)
            if c.decode is not None or c.default is not None
        ]

    def for_encode(self) -> "RowCodec":
        """Return an encode-only copy free of backend decoder references."""
        return RowCodec([c._replace(decode=None) for c in self.codecs])

    @staticmethod
    def _encode_one(i: int, codec: TypeCodec, value: Any) -> Any:
        if type(value) in codec.kept:
            return value
        if value is None:
            return codec.default
        try:
            return codec.encode(value)
        except Exception as e:
            raise RowEncodeError(i, value) from e

    def encode(self, row: Sequence[Any]) -> tuple:
        """One row of leaf values, one per column, as stored values."""
        values = None
        for i, codec, kept in self._encoded:
            value = row[i]
            if type(value) in kept:
                continue
            encoded = self._encode_one(i, codec, value)
            if encoded is value:
                continue
            if values is None:
                values = list(row)
            values[i] = encoded
        if values is not None:
            return tuple(values)
        return row if type(row) is tuple else tuple(row)

    def encode_arrow(self, batch: "pa.RecordBatch") -> "pa.RecordBatch | list[tuple]":
        """Stored columns if every codec supports Arrow, otherwise stored tuples.
        Missing trailing columns are None."""
        import pyarrow as pa
        import pyarrow.compute as pc

        n, columns = batch.num_rows, []
        if not self.codecs:
            return [()] * n
        for i, codec in enumerate(self.codecs):
            kept, values = self._kept[i], None
            if i >= batch.num_columns:
                column = pa.nulls(n)
            else:
                column = batch.column(i)
                if hasattr(column, "dictionary_decode"):
                    column = column.dictionary_decode()
                if isinstance(column.type, pa.JsonType):
                    # JSON text, kept as text where the codec keeps str, else parsed
                    column = column.storage
                    if kept is not None and str not in kept:
                        values = [
                            None if v is None else json.loads(v)
                            for v in column.to_pylist()
                        ]
            if values is None and codec.encode_column:
                values = codec.encode_column(column)
            if isinstance(values, pa.Array):
                if values.null_count and codec.default is not None:
                    default = self._encode_one(i, codec, codec.default)
                    values = pc.fill_null(values, pa.scalar(default).cast(values.type))
            elif i >= batch.num_columns:
                values = [codec.default] * n
            else:
                if values is None:
                    values = column.to_pylist()
                if kept is not None and not set(map(type, values)) <= kept:
                    values = [self._encode_one(i, codec, v) for v in values]
            columns.append(values)
        if all(isinstance(c, pa.Array) for c in columns):
            return pa.RecordBatch.from_arrays(
                columns, names=[str(i) for i in range(len(columns))]
            )
        columns = [c.to_pylist() if isinstance(c, pa.Array) else c for c in columns]
        return list(zip(*columns, strict=True))

    def decode_columns(self, columns: list[Sequence[Any]]) -> list[Sequence[Any]]:
        """Stored columns, each a sequence of values, as Python values. A column
        that reads back as it is stays the same object."""
        for i, decode, default, copy_default in self._decoded:
            if copy_default:
                columns[i] = [
                    _fresh_default(default) if v is None else decode(v)
                    for v in columns[i]
                ]
            else:
                columns[i] = [default if v is None else decode(v) for v in columns[i]]
        return columns

    def decode_rows(
        self, rows: Iterable[Sequence[Any]], batch_size: int = DECODE_BATCH_SIZE
    ) -> Iterator[Sequence[Any]]:
        """Stored rows as Python values, decoded column by column a batch at a time.
        Rows come back as they are when no column needs decoding."""
        if not self._decoded:
            yield from rows
            return
        rows = iter(rows)
        while batch := list(islice(rows, batch_size)):
            columns: list[Sequence[Any]] = list(zip(*batch, strict=True))
            yield from zip(*self.decode_columns(columns), strict=True)


def _numpy_to_python(value: Any) -> Any:
    np = sys.modules.get("numpy")
    if np is not None and isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    return value


def check_scalar(python_type: type, type_name: str, value: Any) -> Any:
    """A value of `python_type`, or an int for a float; raises on anything else."""
    value = _numpy_to_python(value)
    if isinstance(value, python_type):
        if isinstance(value, datetime) and type(value) is not datetime:
            # sqlite3 can't bind subclasses such as pandas.Timestamp.
            # This drops nanoseconds, as the ClickHouse driver does.
            return datetime.combine(value.date(), value.timetz())
        return value
    if python_type is float and isinstance(value, int):
        return float(value)
    raise ValueError(
        f"Value {value!r} with type {type(value)} incompatible for "
        f"column type {type_name}"
    )


def cast_arrow_column(python_type: type, target: Any, column: Any) -> Any:
    """`column` as `target` when its Arrow type holds values that a codec of
    `python_type` keeps. None when it doesn't, or when a value doesn't fit."""
    import pyarrow as pa

    t = pa.types
    accepts: dict[type, tuple[Callable[[Any], bool], ...]] = {
        str: (t.is_string, t.is_large_string),
        bytes: (t.is_binary,),
        bool: (t.is_boolean,),
        int: (t.is_integer, t.is_boolean),
        float: (t.is_integer, t.is_boolean, t.is_floating),
        datetime: (t.is_timestamp,),
    }
    checks = (t.is_null, *accepts.get(python_type, ()))
    if not any(check(column.type) for check in checks):
        return None
    try:
        if python_type is str:
            column.validate(full=True)
        return column.cast(target)
    except pa.ArrowException:
        # Invalid UTF-8 or out-of-range integer keeps the tuple path's error.
        return None


def normalize_utc_datetime(value: datetime) -> datetime:
    if value.tzinfo is None:
        normalized = value.replace(tzinfo=UTC)
    else:
        try:
            normalized = value.astimezone(UTC)
        except (OverflowError, ValueError, OSError):
            if value.year == MAXYEAR:
                return datetime.max.replace(tzinfo=UTC)
            if value.year == MINYEAR:
                return datetime.min.replace(tzinfo=UTC)
            raise
    if type(normalized) is not datetime:
        return datetime.combine(normalized.date(), normalized.time(), tzinfo=UTC)
    return normalized


def encode_utc_datetime(value: Any) -> datetime:
    if type(value) is datetime and value.tzinfo is UTC:
        return value
    return normalize_utc_datetime(check_scalar(datetime, "DateTime", value))


_MIN_DATETIME_US = -62_135_596_800_000_000  # 0001-01-01 00:00:00
_MAX_DATETIME_US = 253_402_300_799_999_999  # 9999-12-31 23:59:59.999999


def encode_utc_timestamp_column(
    column: Any,
    *,
    tz: str = "UTC",
    floor_ns: bool = False,
    allow_date: bool = False,
) -> Any:
    import pyarrow as pa
    import pyarrow.compute as pc

    target = pa.timestamp("us", tz=tz)
    t = column.type
    if pa.types.is_null(t):
        return column.cast(target)
    is_date = allow_date and pa.types.is_date(t)
    if not is_date and not pa.types.is_timestamp(t):
        return None
    if not is_date and floor_ns and t.unit == "ns":
        column = pc.floor_temporal(column, unit="microsecond").cast(
            pa.timestamp("us", tz=t.tz)
        )
        t = column.type
    is_tz_aware = not is_date and bool(t.tz)
    try:
        if not is_tz_aware:
            usts = column.cast(pa.timestamp("us")).cast(target, safe=False)
        else:
            usts = column if t == target else column.cast(target)
    except pa.ArrowException:
        return None
    i64 = usts.cast(pa.int64())
    bounds = pc.min_max(i64).as_py()
    if (bounds["min"] is not None and bounds["min"] < _MIN_DATETIME_US) or (
        bounds["max"] is not None and bounds["max"] > _MAX_DATETIME_US
    ):
        if not is_tz_aware:
            return None
        i64 = pc.max_element_wise(
            pc.min_element_wise(i64, _MAX_DATETIME_US, skip_nulls=False),
            _MIN_DATETIME_US,
            skip_nulls=False,
        )
        usts = i64.cast(target)
    return usts


def encode_scalar_arrow_column(python_type: type, column: Any) -> Any:
    import pyarrow as pa

    target = {
        str: pa.string(),
        bytes: pa.binary(),
        bool: pa.bool_(),
        float: pa.float64(),
        int: pa.int64(),
    }.get(python_type, pa.int64())
    return cast_arrow_column(python_type, target, column)


def check_list(
    item_type: type,
    item: Callable[[Any], Any],
    value: Any,
    *,
    json_array_text: bool = False,
) -> list:
    """A list, tuple, set or array as a list. Every item is checked by `item`,
    unless all already are `item_type`; a None item stays None. JSON items are
    made JSON-ready one by one."""
    value = _numpy_to_python(value)
    if not isinstance(value, (list, tuple, set)):
        raise ValueError(  # noqa: TRY004
            f"Value {value!r} with type {type(value)} incompatible for "
            "column type Array"
        )
    if item_type is dict:
        first = next((v for v in value if v is not None), None)
        if json_array_text or (
            first is not None and not isinstance(first, (dict, BaseModel))
        ):
            # Array(JSON) stores each item as JSON text when json_array_text=True
            # or in the legacy non-dict shape; "null" decodes to None.
            return [encode_json(v, array_json_key) for v in value]
        return [None if v is None else to_jsonable(v, array_json_key) for v in value]
    value = list(value)
    first = next((v for v in value if v is not None), None)
    keep_compatible = item_type is not list and isinstance(first, item_type)
    if item_type is not list:
        # the types of every item, not of the first: one item cannot answer
        # for the rest
        kinds = set(map(type, value)) - {type(None)}
        if kinds <= {item_type}:
            return value
        if item_type is float and kinds <= {int, float}:
            return (
                value
                if keep_compatible
                else [v if v is None else float(v) for v in value]
            )
    checked = [None if v is None else item(v) for v in value]
    return value if keep_compatible else checked


def array_json_key(key: Any) -> str:
    if isinstance(key, str):
        return str.__str__(key)
    if key is None:
        return "null"
    if isinstance(key, bool):
        return "true" if key else "false"
    if isinstance(key, bytes):
        return bytes.decode(key)
    return str(key)


def _model_fields_dict(obj: BaseModel) -> Any:
    if isinstance(obj, RootModel):
        return obj.root
    out = dict(obj.__pydantic_extra__ or {})
    for name, field in type(obj).model_fields.items():
        val = getattr(obj, name)
        out[name] = val
        if field.alias:
            out[field.alias] = val
        if field.serialization_alias:
            out[field.serialization_alias] = val
    return out


def _check_merged_keys(obj: Any, dumped: Any) -> None:
    """Raises when the JSON dump of a model merged two keys of one of its dicts."""
    obj = _numpy_to_python(obj)
    if isinstance(obj, BaseModel):
        obj = _model_fields_dict(obj)
        if isinstance(obj, dict) and isinstance(dumped, dict):
            for k, dumped_value in dumped.items():
                if k in obj:
                    _check_merged_keys(obj[k], dumped_value)
            return
    if isinstance(obj, dict) and isinstance(dumped, dict):
        if len(dumped) < len(obj) and any(type(k) is not str for k in obj):
            from datachain.lib.udf import JsonSerializationError

            raise JsonSerializationError(
                "Two keys serialize to the same JSON key, so one of their values "
                "would be lost.",
                column_name="",
                value_repr=repr(obj),
            )
        if len(obj) == len(dumped):
            for value, dumped_value in zip(obj.values(), dumped.values(), strict=True):
                _check_merged_keys(value, dumped_value)
    elif (
        isinstance(obj, (list, tuple, set))
        and isinstance(dumped, list)
        and len(obj) == len(dumped)
    ):
        for value, dumped_value in zip(obj, dumped, strict=True):
            _check_merged_keys(value, dumped_value)


def to_jsonable(obj: Any, key_converter: Callable[[Any], str] | None = None) -> Any:
    """Python and pydantic structures as JSON-serializable objects. Raises
    JsonSerializationError when two keys of a dict become one JSON key."""
    obj = _numpy_to_python(obj)  # an object array can hold dicts
    if ModelStore.is_pydantic(type(obj)):
        # Use Pydantic's JSON mode to ensure datetime and other non-JSON
        # native types are serialized in a compatible way. Numpy is the one
        # thing it refuses and this project's encoder handles.
        dumped = obj.model_dump(mode="json", fallback=json.numpy_to_python)
        _check_merged_keys(obj, dumped)
        return dumped

    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        items = dict.items(obj) if key_converter is array_json_key else obj.items()
        for k, v in items:
            # str.__str__: the key json writes for a str subclass (an enum)
            key = (
                key_converter(k)
                if key_converter is not None
                else str.__str__(k)
                if isinstance(k, str)
                else to_json_text(k)
            )
            if key in out:
                from datachain.lib.udf import JsonSerializationError

                raise JsonSerializationError(
                    f"Two keys serialize to the JSON key {key!r}, so one of "
                    "their values would be lost.",
                    column_name="",
                    value_repr=repr(obj),
                )
            out[key] = to_jsonable(v, key_converter)
        return out

    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(i, key_converter) for i in obj]

    return obj


def to_json_text(value: Any) -> str:
    """A value as the JSON text a JSON column stores."""
    return json.dumps(to_jsonable(value), ensure_ascii=False, serialize_numpy=True)


def encode_json(value: Any, key_converter: Callable[[Any], str] | None = None) -> str:
    from datachain.lib.udf import JsonSerializationError

    value = _numpy_to_python(value)
    if type(value) is str:
        return value
    json_ready = to_jsonable(value, key_converter)
    try:
        return json.dumps(json_ready, ensure_ascii=False, serialize_numpy=True)
    except TypeError as e:
        raise JsonSerializationError(
            f"JSON serialization error: {e}", column_name="", value_repr=repr(value)
        ) from e


def decode_json(value: Any) -> Any:
    if isinstance(value, str):
        return json.loads(value) if value else {}
    return value


def decode_bool(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, numbers.Integral)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "t", "yes", "y", "1"}:
            return True
        if normalized in {"false", "f", "no", "n", "0"}:
            return False
    return value


def decode_float(value: Any) -> Any:
    if isinstance(value, str) and value.lower() == "nan":
        return float("nan")
    return value


def decode_datetime(value: Any) -> Any:
    if value is None or isinstance(value, datetime):
        return value
    if isinstance(value, str):
        return datetime.fromisoformat(value)
    raise TypeError(
        f"datetime decoder expected str, datetime, or None; got {type(value).__name__}"
    )


def decode_binary(value: Any) -> Any:
    return value.encode() if isinstance(value, str) else value


def decode_list(item: Callable[[Any], Any] | None, value: Any) -> Any:
    """A list with each item decoded by `item`; a None item stays None."""
    np = sys.modules.get("numpy")
    if np is not None and isinstance(value, np.ndarray):
        value = list(value)
    if not isinstance(value, (list, tuple)):
        return value
    if item is None or (item is decode_float and set(map(type, value)) <= {float, int}):
        return list(value)  # items read back as they are
    return [None if v is None else item(v) for v in value]


def compose(outer: Callable, inner: Callable, value: Any) -> Any:
    return outer(inner(value))


def base_decode(
    sql_type: Any, decode_of: Callable[[Any], Callable[[Any], Any] | None]
) -> Callable[[Any], Any] | None:
    """How `sql_type` reads back; `decode_of` decodes an array's items."""
    from datachain.sql.types import JSON, Array, Binary, Boolean, DateTime, Float

    if isinstance(sql_type, Array):
        return partial(decode_list, decode_of(sql_type.item_type))
    for type_, decode in (
        (JSON, decode_json),
        (Boolean, decode_bool),
        (Float, decode_float),
        (DateTime, decode_datetime),
        (Binary, decode_binary),
    ):
        if isinstance(sql_type, type_):
            return decode
    return None


def default_decode(sql_type: Any) -> Callable[[Any], Any] | None:
    return base_decode(sql_type, default_decode)


def check_value(sql_type: Any, *, json_array_text: bool = False) -> Callable:
    """The check and normalization of a Python value for `sql_type`."""
    py_type = sql_type.python_type
    if py_type is list:
        item_type = sql_type.item_type
        return partial(
            check_list,
            item_type.python_type,
            check_value(item_type, json_array_text=json_array_text),
            json_array_text=json_array_text,
        )
    if py_type is dict:
        return encode_json
    return partial(check_scalar, py_type, type(sql_type).__name__)


def value_codec(
    sql_type: Any,
    default: Any,
    decode_of: Callable[[Any], Callable[[Any], Any] | None] = default_decode,
    *,
    json_array_text: bool = False,
) -> TypeCodec:
    """`sql_type`'s codec for a warehouse that stores Python values as they are."""
    from datachain.sql.types import SQLType

    if not isinstance(sql_type, SQLType):
        return PASSTHROUGH
    py_type = sql_type.python_type
    encode = check_value(sql_type, json_array_text=json_array_text)
    if py_type is list:
        kept: frozenset[type] = frozenset()
    elif encode is encode_json:
        kept = frozenset({str})
    else:
        kept = frozenset({py_type})
    return TypeCodec(kept, encode, default, decode_of(sql_type))
