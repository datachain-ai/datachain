"""ROS 2 CDR decoding and typed sensor models for MCAP messages."""

import functools
import json
import math
import struct
from collections.abc import Callable, Mapping
from itertools import islice
from typing import TYPE_CHECKING, Any, NamedTuple, TypeGuard, TypeVar

from pydantic import Field, PrivateAttr

from datachain.lib.data_model import DataModel
from datachain.lib.mcap import McapFile

if TYPE_CHECKING:
    import numpy as np

__all__ = [
    "Ros2CdrDecoderFactory",
    "RosDiagnosticArray",
    "RosDiagnosticStatus",
    "RosImage",
    "RosImu",
    "RosJointState",
    "RosKeyValue",
    "extract_ros2_header",
    "serialize_decoded_json",
]

_HEADER_SIZE = 4
# Plain CDR only (CDR_BE, CDR_LE); parameter-list and XCDR2 kinds are rejected.
_ENCAPSULATION_LITTLE_ENDIAN = {0x00: False, 0x01: True}
_MAX_TRAILING_PADDING = 3
_ROS2_SCHEMA_ENCODINGS = ("ros2msg", "ros2idl", "")

_Decoded = dict[str, Any]
_M = TypeVar("_M", bound=DataModel)


def _is_ros2_cdr(message_encoding: str, schema_encoding: str) -> bool:
    return message_encoding == "cdr" and schema_encoding in _ROS2_SCHEMA_ENCODINGS


def _check_encapsulation(buf: memoryview) -> bool:
    """Validate a plain-CDR encapsulation header; return if it's little-endian."""
    if len(buf) < _HEADER_SIZE:
        raise ValueError("CDR buffer is shorter than its 4-byte header")
    if buf[0] != 0 or buf[1] not in _ENCAPSULATION_LITTLE_ENDIAN:
        raise ValueError(
            f"unsupported CDR encapsulation kind 0x{buf[0]:02x}{buf[1]:02x}"
        )
    return _ENCAPSULATION_LITTLE_ENDIAN[buf[1]]


class _CdrReader:
    """Bounds-checked reader of a plain CDR buffer after its encapsulation header.

    Alignment is relative to the end of the 4-byte header.
    """

    def __init__(self, data: bytes | bytearray | memoryview):
        buf = memoryview(data).cast("B")
        self._prefix = "<" if _check_encapsulation(buf) else ">"
        self._buf = buf
        self._pos = _HEADER_SIZE

    def finish(self) -> None:
        """Require that only up to 3 zero padding bytes remain."""
        rest = self._buf[self._pos :]
        if len(rest) > _MAX_TRAILING_PADDING or any(rest):
            raise ValueError(
                f"CDR buffer has {len(rest)} unexpected trailing bytes "
                f"at offset {self._pos}"
            )

    def _align(self, size: int) -> None:
        self._pos += -(self._pos - _HEADER_SIZE) % size

    def _take(self, n: int) -> memoryview:
        end = self._pos + n
        if n < 0 or end > len(self._buf):
            raise ValueError(
                f"truncated CDR buffer: need {n} bytes at offset {self._pos}, "
                f"have {len(self._buf) - self._pos}"
            )
        out = self._buf[self._pos : end]
        self._pos = end
        return out

    def _unpack(self, fmt: str, size: int, count: int = 1) -> tuple:
        if count:
            self._align(size)
        return struct.unpack(f"{self._prefix}{count}{fmt}", self._take(size * count))

    def uint8(self) -> int:
        return self._take(1)[0]

    def int32(self) -> int:
        return self._unpack("i", 4)[0]

    def uint32(self) -> int:
        return self._unpack("I", 4)[0]

    def float64_array(self, count: int) -> list[float]:
        return list(self._unpack("d", 8, count))

    def string(self) -> str:
        n = self.uint32()
        if n == 0:
            return ""
        raw = bytes(self._take(n))
        if raw[-1] != 0:
            raise ValueError("CDR string is not NUL-terminated")
        if 0 in raw[:-1]:
            raise ValueError("CDR string has an embedded NUL")
        return raw[:-1].decode("utf-8")

    def sequence_length(self, min_element_size: int = 1) -> int:
        n = self.uint32()
        if n * min_element_size > len(self._buf) - self._pos:
            raise ValueError(f"CDR sequence length {n} exceeds the remaining buffer")
        return n

    def string_sequence(self) -> list[str]:
        return [self.string() for _ in range(self.sequence_length(4))]

    def float64_sequence(self) -> list[float]:
        return self.float64_array(self.sequence_length(8))

    def uint8_sequence(self) -> bytes:
        return bytes(self._take(self.sequence_length()))


def _read_header(r: _CdrReader) -> _Decoded:
    sec = r.int32()
    nanosec = r.uint32()
    return {"stamp": {"sec": sec, "nanosec": nanosec}, "frame_id": r.string()}


def _read_vector3(r: _CdrReader) -> _Decoded:
    x, y, z = r.float64_array(3)
    return {"x": x, "y": y, "z": z}


def _read_joint_state(r: _CdrReader) -> _Decoded:
    return {
        "header": _read_header(r),
        "name": r.string_sequence(),
        "position": r.float64_sequence(),
        "velocity": r.float64_sequence(),
        "effort": r.float64_sequence(),
    }


def _read_imu(r: _CdrReader) -> _Decoded:
    header = _read_header(r)
    x, y, z, w = r.float64_array(4)
    return {
        "header": header,
        "orientation": {"x": x, "y": y, "z": z, "w": w},
        "orientation_covariance": r.float64_array(9),
        "angular_velocity": _read_vector3(r),
        "angular_velocity_covariance": r.float64_array(9),
        "linear_acceleration": _read_vector3(r),
        "linear_acceleration_covariance": r.float64_array(9),
    }


def _read_image(r: _CdrReader) -> _Decoded:
    return {
        "header": _read_header(r),
        "height": r.uint32(),
        "width": r.uint32(),
        "encoding": r.string(),
        "is_bigendian": r.uint8(),
        "step": r.uint32(),
        "data": r.uint8_sequence(),
    }


def _read_diagnostic_status(r: _CdrReader) -> _Decoded:
    return {
        "level": r.uint8(),
        "name": r.string(),
        "message": r.string(),
        "hardware_id": r.string(),
        "values": [
            {"key": r.string(), "value": r.string()}
            for _ in range(r.sequence_length(8))
        ],
    }


def _read_diagnostic_array(r: _CdrReader) -> _Decoded:
    return {
        "header": _read_header(r),
        "status": [_read_diagnostic_status(r) for _ in range(r.sequence_length(17))],
    }


class _RosType(NamedTuple):
    """A bundled ROS 2 type: its CDR reader and, if typed, its model and converter."""

    name: str
    read: Callable[[_CdrReader], _Decoded]
    model: type[DataModel] | None = None
    convert: Callable[[Any], Any] | None = None

    def decode(self, data: bytes) -> _Decoded:
        r = _CdrReader(data)
        decoded = self.read(r)
        r.finish()
        return decoded


def _normalize_schema_name(name: str) -> str:
    """Return a ROS 2 type name in `pkg/msg/Type` form (accepts `pkg/Type`)."""
    name = name.strip()
    parts = name.split("/")
    if len(parts) == 2 and all(parts):
        return f"{parts[0]}/msg/{parts[1]}"
    return name


def _bundled_ros_type(
    message_encoding: str, schema_encoding: str, schema_name: str
) -> _RosType | None:
    """Return the bundled type of a ROS 2 CDR channel, if it has one."""
    if not _is_ros2_cdr(message_encoding, schema_encoding):
        return None
    return _ROS_TYPES.get(_normalize_schema_name(schema_name))


def _typed_ros_type(model: type[_M]) -> tuple[_RosType, Callable[[Any], _M]]:
    """Return the bundled type converted to `model`, and its converter."""
    for ros_type in _ROS_TYPES.values():
        if ros_type.model is model and ros_type.convert is not None:
            return ros_type, ros_type.convert
    raise KeyError(model)


def _gate_encapsulation(decoder: Callable[[bytes], Any]) -> Callable[[bytes], Any]:
    def decode(data: bytes) -> Any:
        _check_encapsulation(memoryview(data).cast("B"))
        return decoder(data)

    return decode


class Ros2CdrDecoderFactory:
    """`mcap` decoder factory for ROS 2 CDR messages.

    Handles `cdr` channels whose schema encoding is `ros2msg`, `ros2idl` or
    empty, in plain CDR encapsulation (parameter-list CDR is rejected).
    Standard sensor types (`sensor_msgs/msg/JointState`, `Imu`, `Image`,
    `diagnostic_msgs/msg/DiagnosticArray`, `DiagnosticStatus`) are decoded into
    plain dicts without extra dependencies. Other schemas are delegated to
    `mcap_ros2.decoder.DecoderFactory` when `mcap-ros2-support` is installed.
    A factory can be reused across files.
    """

    def __init__(self) -> None:
        self._fallback_decoders: dict[tuple, Callable[[bytes], Any] | None] = {}

    @functools.cached_property
    def _fallback_factory_cls(self) -> Any:
        try:
            from mcap_ros2.decoder import DecoderFactory
        except ImportError:
            return None
        return DecoderFactory

    def _fallback_decoder(self, schema: Any) -> Callable[[bytes], Any] | None:
        if (factory_cls := self._fallback_factory_cls) is None:
            return None
        # Upstream factories cache by the file-local schema id, so each distinct
        # schema gets its own factory.
        key = (schema.name, schema.encoding, bytes(schema.data or b""))
        if key not in self._fallback_decoders:
            decoder = factory_cls().decoder_for("cdr", schema)
            self._fallback_decoders[key] = (
                None if decoder is None else _gate_encapsulation(decoder)
            )
        return self._fallback_decoders[key]

    def _resolve(
        self, message_encoding: str, schema: Any
    ) -> tuple[Callable[[bytes], Any] | None, bool]:
        """Return `(decoder, is_bundled)` for messages of `schema`."""
        if schema is None or not _is_ros2_cdr(message_encoding, schema.encoding):
            return None, False
        ros_type = _ROS_TYPES.get(_normalize_schema_name(schema.name))
        if ros_type is None:
            return self._fallback_decoder(schema), False
        return ros_type.decode, True

    def decoder_for(
        self, message_encoding: str, schema: Any
    ) -> Callable[[bytes], Any] | None:
        """Return a decoder for ROS 2 `cdr` messages of `schema`, or `None`."""
        return self._resolve(message_encoding, schema)[0]


def _is_protobuf(value: Any) -> bool:
    return getattr(value, "DESCRIPTOR", None) is not None and callable(
        getattr(value, "SerializeToString", None)
    )


def _field(obj: Any, name: str) -> Any:
    if _is_protobuf(obj):
        field = obj.DESCRIPTOR.fields_by_name.get(name)
        if field is None:
            return None
        if (
            field.type in (field.TYPE_MESSAGE, field.TYPE_GROUP)
            and not _is_repeated_proto_field(field)
            and not obj.HasField(name)
        ):
            return None
        return getattr(obj, name, None)
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def extract_ros2_header(decoded: Any) -> tuple[int | None, str]:
    """Return `(header_stamp_ns, frame_id)` of a decoded ROS 2 message.

    Accepts dicts and attribute-style objects (e.g. from `mcap_ros2`). A
    missing header gives `(None, "")` and a missing stamp gives `(None, frame_id)`.
    A malformed stamp (`sec` outside signed 32 bits, `nanosec` outside
    `[0, 1e9)`, or non-integers) makes the whole header invalid: `(None, "")`.
    """
    if decoded is None or isinstance(decoded, (str, bytes, bytearray, memoryview)):
        return None, ""
    header = _field(decoded, "header")
    if header is None:
        return None, ""
    frame_id = _field(header, "frame_id")
    frame_id = frame_id if isinstance(frame_id, str) else ""
    stamp = _field(header, "stamp")
    if stamp is None:
        return None, frame_id
    sec = _field(stamp, "sec")
    nanosec = _field(stamp, "nanosec")
    if not (
        _is_int(sec)
        and _is_int(nanosec)
        and _INT32_MIN <= sec <= _INT32_MAX
        and 0 <= nanosec < 1_000_000_000
    ):
        return None, ""
    return sec * 1_000_000_000 + nanosec, frame_id


_OMIT = object()


def _attr_names(obj: Any) -> list[str]:
    names: list[str] = list(getattr(obj, "__dict__", ()))
    for cls in type(obj).__mro__:
        slots = cls.__dict__.get("__slots__", ())
        names.extend([slots] if isinstance(slots, str) else slots)
    return [n for n in dict.fromkeys(names) if not n.startswith("_")]


def _is_repeated_proto_field(field: Any) -> bool:
    if (is_repeated := getattr(field, "is_repeated", None)) is not None:
        return bool(is_repeated)
    return bool(field.label == field.LABEL_REPEATED)


def _is_proto_map_field(field: Any, type_message: int) -> bool:
    return bool(
        field.type == type_message and field.message_type.GetOptions().map_entry
    )


def _is_proto_bytes_field(field: Any, type_bytes: int, type_message: int) -> bool:
    return bool(
        field.type == type_bytes
        or (
            field.type == type_message
            and field.message_type.full_name == "google.protobuf.BytesValue"
        )
    )


def _has_protobuf_bytes(message: Any, type_bytes: int, type_message: int) -> bool:
    for field, val in message.ListFields():
        if _is_proto_bytes_field(field, type_bytes, type_message):
            return True
        if field.type != type_message:
            continue
        if _is_proto_map_field(field, type_message):
            val_field = field.message_type.fields_by_name["value"]
            if _is_proto_bytes_field(val_field, type_bytes, type_message) or (
                val_field.type == type_message
                and any(
                    _has_protobuf_bytes(v, type_bytes, type_message)
                    for v in val.values()
                )
            ):
                return True
        elif _is_repeated_proto_field(field):
            if any(_has_protobuf_bytes(v, type_bytes, type_message) for v in val):
                return True
        elif _has_protobuf_bytes(val, type_bytes, type_message):
            return True
    return False


def _strip_protobuf_bytes(message: Any, type_bytes: int, type_message: int) -> Any:
    if not _has_protobuf_bytes(message, type_bytes, type_message):
        return message
    dst = type(message)()
    for field, val in message.ListFields():
        if _is_proto_bytes_field(field, type_bytes, type_message) or getattr(
            field, "is_extension", False
        ):
            continue
        if field.type == type_message:
            if _is_proto_map_field(field, type_message):
                val_field = field.message_type.fields_by_name["value"]
                if _is_proto_bytes_field(val_field, type_bytes, type_message):
                    continue
                dst_map = getattr(dst, field.name)
                if val_field.type == type_message:
                    for k, v in val.items():
                        dst_map[k].CopyFrom(
                            _strip_protobuf_bytes(v, type_bytes, type_message)
                        )
                else:
                    dst_map.update(val)
            elif _is_repeated_proto_field(field):
                dst_list = getattr(dst, field.name)
                for item in val:
                    dst_list.add().CopyFrom(
                        _strip_protobuf_bytes(item, type_bytes, type_message)
                    )
            else:
                getattr(dst, field.name).CopyFrom(
                    _strip_protobuf_bytes(val, type_bytes, type_message)
                )
        elif _is_repeated_proto_field(field):
            getattr(dst, field.name).extend(val)
        else:
            setattr(dst, field.name, val)
    return dst


def _protobuf_to_json_value(message: Any) -> Any:
    from google.protobuf.descriptor import FieldDescriptor
    from google.protobuf.json_format import MessageToDict

    if message.DESCRIPTOR.full_name == "google.protobuf.BytesValue":
        return _OMIT
    stripped = _strip_protobuf_bytes(
        message, FieldDescriptor.TYPE_BYTES, FieldDescriptor.TYPE_MESSAGE
    )
    return MessageToDict(stripped, preserving_proto_field_name=True)


def _null_if_omitted(value: Any) -> Any:
    return None if value is _OMIT else value


# The converters below return their input unchanged when it is already
# JSON-ready, so large decoded sequences aren't copied.


def _json_object(value: Mapping) -> Mapping:
    out: dict[str, Any] | None = None
    for i, (k, v) in enumerate(value.items()):
        j = _to_json_value(v)
        if out is None and (j is not v or not isinstance(k, str)):
            out = dict(islice(value.items(), i))
        if out is not None and j is not _OMIT:
            out[str(k)] = j
    if out is not None:
        return out
    return value if isinstance(value, dict) else dict(value)


def _json_array(value: list | tuple) -> list | tuple:
    for i, x in enumerate(value):
        if (j := _to_json_value(x)) is not x:
            out = list(islice(value, i))
            out.append(_null_if_omitted(j))
            rest = islice(value, i + 1, None)
            out.extend(_null_if_omitted(_to_json_value(y)) for y in rest)
            return out
    return value


def _to_json_value(value: Any) -> Any:  # noqa: PLR0911
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return _OMIT
    if _is_protobuf(value):
        converted = _protobuf_to_json_value(value)
        return _OMIT if converted is _OMIT else _to_json_value(converted)
    if isinstance(value, Mapping):
        return _json_object(value)
    if isinstance(value, (list, tuple)):
        return _json_array(value)
    if callable(tolist := getattr(value, "tolist", None)):
        return _to_json_value(tolist())
    if names := _attr_names(value):
        return _json_object({n: getattr(value, n, None) for n in names})
    raise TypeError(f"cannot serialize {type(value).__name__} to JSON")


def serialize_decoded_json(decoded: Any) -> str:
    """Serialize a decoded message to compact JSON.

    Accepts dicts, attribute-style objects (e.g. from `mcap_ros2`) and
    Protobuf messages, which use Protobuf's JSON mapping with their original
    field names. Byte buffers (e.g. `Image.data`) are left out of objects and
    become `null` in lists; the raw message bytes stay in `McapMessage.data`.
    Non-finite floats become `null`, so the result is strict JSON. Returns
    `""` for unstructured values (e.g. raw `bytes`) and values JSON can't
    represent.
    """
    if decoded is None or isinstance(
        decoded, (str, bytes, bytearray, memoryview, bool, int, float)
    ):
        return ""
    try:
        value = _to_json_value(decoded)
        if value is _OMIT:
            return ""
        if not _is_protobuf(decoded) and not isinstance(value, (dict, list, tuple)):
            return ""
        return json.dumps(value, separators=(",", ":"), allow_nan=False)
    except (ImportError, TypeError, ValueError, RecursionError):
        return ""


def _floats(value: Any) -> list[float]:
    return [] if value is None else [float(v) for v in value]


def _xyz(value: Any, names: str) -> list[float]:
    if value is None:
        return []
    return [float(_field(value, n)) for n in names]


def _int_level(value: Any) -> int:
    if isinstance(value, (bytes, bytearray)):
        return int.from_bytes(value, "little") if value else 0
    return int(value or 0)


class RosJointState(DataModel):
    """A `sensor_msgs/msg/JointState` message.

    Attributes:
        header_stamp_ns: Header stamp, in nanoseconds.
        frame_id: Header frame.
        name: Joint names.
        position: Joint positions, aligned with `name`.
        velocity: Joint velocities, aligned with `name` (may be empty).
        effort: Joint efforts, aligned with `name` (may be empty).
    """

    header_stamp_ns: int = 0
    frame_id: str = ""
    name: list[str] = Field(default_factory=list)
    position: list[float] = Field(default_factory=list)
    velocity: list[float] = Field(default_factory=list)
    effort: list[float] = Field(default_factory=list)


class RosImu(DataModel):
    """A `sensor_msgs/msg/Imu` message.

    Attributes:
        header_stamp_ns: Header stamp, in nanoseconds.
        frame_id: Header frame.
        orientation_xyzw: Orientation quaternion `[x, y, z, w]`.
        orientation_covariance: Row-major 3x3 orientation covariance;
            `orientation_covariance[0] == -1` marks the orientation as
            unavailable, all zeros means unknown covariance.
        angular_velocity: Angular velocity `[x, y, z]`, in rad/s.
        angular_velocity_covariance: Row-major 3x3 covariance of
            `angular_velocity`, with the same conventions.
        linear_acceleration: Linear acceleration `[x, y, z]`, in m/s^2.
        linear_acceleration_covariance: Row-major 3x3 covariance of
            `linear_acceleration`, with the same conventions.
    """

    header_stamp_ns: int = 0
    frame_id: str = ""
    orientation_xyzw: list[float] = Field(default_factory=list)
    orientation_covariance: list[float] = Field(default_factory=list)
    angular_velocity: list[float] = Field(default_factory=list)
    angular_velocity_covariance: list[float] = Field(default_factory=list)
    linear_acceleration: list[float] = Field(default_factory=list)
    linear_acceleration_covariance: list[float] = Field(default_factory=list)


_RGB_ENCODINGS: dict[str, tuple[int, tuple[int, ...] | None]] = {
    "rgb8": (3, (0, 1, 2)),
    "bgr8": (3, (2, 1, 0)),
    "rgba8": (4, (0, 1, 2)),
    "bgra8": (4, (2, 1, 0)),
    "mono8": (1, None),
    "8UC1": (1, None),
}


class RosImage(DataModel):  # noqa: PLW1641
    """A `sensor_msgs/msg/Image` message with lightweight persisted metadata.

    Raw pixel bytes (`data`) are kept in memory only and are **not** persisted
    to SQLite/ClickHouse when saving a dataset, avoiding multi-megabyte BLOB
    columns in the metadata warehouse. Instead, `RosImage` stores a typed
    pointer back to its source `mcap` (`mcap`, `topic`, `log_time`,
    `message_index`) so `to_rgb()` works both in memory and lazily after
    chained `.map()` / `.gen()` operations or `.save()` + `read_dataset()`.

    Attributes:
        mcap: Source MCAP file for lazy pixel reloading, or `None` if created
            without a backing file.
        topic: Channel topic of the image message.
        log_time: Message log time in nanoseconds.
        message_index: Zero-based index among messages sharing `(topic, log_time)`.
        header_stamp_ns: Header stamp, in nanoseconds.
        frame_id: Header frame.
        height: Image height, in rows.
        width: Image width, in columns.
        encoding: Pixel encoding (e.g. `"rgb8"`, `"bgr8"`, `"mono8"`).
        step: Row length in bytes, including any padding.
        is_bigendian: Whether multi-byte pixel values are big-endian.
        data_len: Length of the raw pixel buffer, in bytes.
    """

    mcap: McapFile | None = None
    topic: str = ""
    log_time: int = 0
    message_index: int = 0
    header_stamp_ns: int = 0
    frame_id: str = ""
    height: int = 0
    width: int = 0
    encoding: str = ""
    step: int = 0
    is_bigendian: int = 0
    data_len: int = 0
    _data: bytes | None = PrivateAttr(default=None)

    def __init__(self, *, data: bytes | None = None, **kwargs: Any) -> None:
        raw = None if data is None else bytes(data)
        if raw is not None and "data_len" not in kwargs:
            kwargs["data_len"] = len(raw)
        super().__init__(**kwargs)
        self._data = raw

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other):
            return NotImplemented
        return self.__dict__ == other.__dict__

    def __getstate__(self) -> dict[Any, Any]:
        state = super().__getstate__()
        if self.mcap is not None and (priv := state.get("__pydantic_private__")):
            state = dict(state)
            state["__pydantic_private__"] = {**priv, "_data": None}
        return state

    @property
    def data(self) -> bytes:
        """In-memory raw pixel rows (`step` bytes each); not stored in the dataset."""
        return b"" if self._data is None else self._data

    def _load_data(self) -> bytes:
        if self._data is not None:
            return self._data
        if self.mcap is None:
            if self.data_len > 0:
                raise ValueError(
                    "image pixel data is not loaded and no source mcap is attached "
                    "(create RosImage via msg.to_image() from an McapFile or pass "
                    "data= in memory)"
                )
            return b""
        if not self.topic:
            raise ValueError("cannot lazily load RosImage pixel data without a topic")
        if self.message_index < 0:
            raise ValueError(
                f"invalid message_index {self.message_index}: must be non-negative"
            )
        msgs = self.mcap.messages(
            topics=[self.topic],
            start=self.log_time,
            end=self.log_time + 1,
            decoder_factories=(),
            allow_full_scan=True,
        )
        msg = next(islice(msgs, self.message_index, None), None)
        if msg is None:
            raise ValueError(
                f"no message found for topic {self.topic!r} at "
                f"log_time={self.log_time} (index {self.message_index}) "
                f"in {self.mcap.path!r}"
            )
        decoded = msg.decode_ros2()
        raw = bytes(_field(decoded, "data") or b"")
        self._data = raw
        return raw

    def to_rgb(self) -> "np.ndarray":
        """Return the image as a `(height, width, 3)` `uint8` RGB array.

        Supports `rgb8`, `bgr8`, `rgba8`, `bgra8`, `mono8` and `8UC1`; row
        padding beyond `width` pixels is dropped and alpha is discarded.
        If pixel bytes are not already in memory (e.g. after a chained `.map()`,
        `.gen()`, or `.save()` + `read_dataset()`), lazily re-reads the message
        from `self.mcap` at `(self.topic, self.log_time, self.message_index)`.
        Raises `ValueError` if pixel data is not loaded and `self.mcap` is
        `None`, on unsupported encodings (including `8UC3`, whose channel order
        is unspecified), or on inconsistent sizes.
        """
        import numpy as np

        raw = self._load_data()
        if self.encoding == "8UC3":
            raise ValueError(
                "image encoding '8UC3' has an unspecified channel order; "
                "convert `data` explicitly"
            )
        if self.encoding not in _RGB_ENCODINGS:
            raise ValueError(f"unsupported image encoding {self.encoding!r}")
        channels, order = _RGB_ENCODINGS[self.encoding]
        if self.height <= 0 or self.width <= 0:
            raise ValueError(
                f"invalid image size {self.width}x{self.height}: "
                "width and height must be positive"
            )
        row_bytes = self.width * channels
        if self.step < row_bytes:
            raise ValueError(
                f"image step {self.step} is smaller than width * channels ({row_bytes})"
            )
        size = self.height * self.step
        if len(raw) != size:
            raise ValueError(
                f"image data has {len(raw)} bytes, expected height * step = {size}"
            )
        rows = np.frombuffer(raw, dtype=np.uint8, count=size)
        pixels = rows.reshape(self.height, self.step)[:, :row_bytes].reshape(
            self.height, self.width, channels
        )
        if order is None:
            return np.repeat(pixels, 3, axis=2)
        return np.ascontiguousarray(pixels[:, :, list(order)])


class RosKeyValue(DataModel):
    """A `diagnostic_msgs/msg/KeyValue` entry.

    Attributes:
        key: Entry key.
        value: Entry value.
    """

    key: str = ""
    value: str = ""


class RosDiagnosticStatus(DataModel):
    """A `diagnostic_msgs/msg/DiagnosticStatus` entry.

    Attributes:
        header_stamp_ns: Header stamp of the enclosing `DiagnosticArray`, in
            nanoseconds.
        level: Status level (0 OK, 1 WARN, 2 ERROR, 3 STALE).
        name: Component name.
        message: Status description.
        hardware_id: Hardware identifier.
        values: Status key-value entries, in order (keys may repeat).
    """

    header_stamp_ns: int = 0
    level: int = 0
    name: str = ""
    message: str = ""
    hardware_id: str = ""
    values: list[RosKeyValue] = Field(default_factory=list)


class RosDiagnosticArray(DataModel):
    """A `diagnostic_msgs/msg/DiagnosticArray` message.

    Attributes:
        header_stamp_ns: Header stamp, in nanoseconds.
        frame_id: Header frame.
        statuses: The array's status entries.
    """

    header_stamp_ns: int = 0
    frame_id: str = ""
    statuses: list[RosDiagnosticStatus] = Field(default_factory=list)


def _header_fields(decoded: Any) -> dict[str, Any]:
    stamp_ns, frame_id = extract_ros2_header(decoded)
    return {
        "header_stamp_ns": 0 if stamp_ns is None else stamp_ns,
        "frame_id": frame_id,
    }


def _joint_state_from(decoded: Any) -> RosJointState:
    return RosJointState(
        **_header_fields(decoded),
        name=[str(n) for n in _field(decoded, "name") or ()],
        position=_floats(_field(decoded, "position")),
        velocity=_floats(_field(decoded, "velocity")),
        effort=_floats(_field(decoded, "effort")),
    )


def _imu_from(decoded: Any) -> RosImu:
    return RosImu(
        **_header_fields(decoded),
        orientation_xyzw=_xyz(_field(decoded, "orientation"), "xyzw"),
        orientation_covariance=_floats(_field(decoded, "orientation_covariance")),
        angular_velocity=_xyz(_field(decoded, "angular_velocity"), "xyz"),
        angular_velocity_covariance=_floats(
            _field(decoded, "angular_velocity_covariance")
        ),
        linear_acceleration=_xyz(_field(decoded, "linear_acceleration"), "xyz"),
        linear_acceleration_covariance=_floats(
            _field(decoded, "linear_acceleration_covariance")
        ),
    )


def _image_from(decoded: Any) -> RosImage:
    return RosImage(
        **_header_fields(decoded),
        height=int(_field(decoded, "height") or 0),
        width=int(_field(decoded, "width") or 0),
        encoding=str(_field(decoded, "encoding") or ""),
        step=int(_field(decoded, "step") or 0),
        is_bigendian=int(_field(decoded, "is_bigendian") or 0),
        data=bytes(_field(decoded, "data") or b""),
    )


def _diagnostic_status_from(
    status: Any, header_stamp_ns: int = 0
) -> RosDiagnosticStatus:
    values = [
        RosKeyValue(key=str(_field(kv, "key")), value=str(_field(kv, "value")))
        for kv in _field(status, "values") or ()
    ]
    return RosDiagnosticStatus(
        header_stamp_ns=header_stamp_ns,
        level=_int_level(_field(status, "level")),
        name=str(_field(status, "name") or ""),
        message=str(_field(status, "message") or ""),
        hardware_id=str(_field(status, "hardware_id") or ""),
        values=values,
    )


def _diagnostic_array_from(decoded: Any) -> RosDiagnosticArray:
    header = _header_fields(decoded)
    return RosDiagnosticArray(
        **header,
        statuses=[
            _diagnostic_status_from(s, header["header_stamp_ns"])
            for s in _field(decoded, "status") or ()
        ],
    )


_ROS_TYPES: dict[str, _RosType] = {
    t.name: t
    for t in (
        _RosType(
            "sensor_msgs/msg/JointState",
            _read_joint_state,
            RosJointState,
            _joint_state_from,
        ),
        _RosType("sensor_msgs/msg/Imu", _read_imu, RosImu, _imu_from),
        _RosType("sensor_msgs/msg/Image", _read_image, RosImage, _image_from),
        _RosType(
            "diagnostic_msgs/msg/DiagnosticArray",
            _read_diagnostic_array,
            RosDiagnosticArray,
            _diagnostic_array_from,
        ),
        _RosType("diagnostic_msgs/msg/DiagnosticStatus", _read_diagnostic_status),
    )
}
