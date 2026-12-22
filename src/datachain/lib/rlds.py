import base64
import gzip
import hashlib
import logging
import math
import struct
import zlib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, BinaryIO, Literal

from pydantic import Field

from datachain.lib.data_model import DataModel
from datachain.lib.file import File, FileError
from datachain.lib.udf import Generator

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger("datachain")

_CRC32C_POLY = 0x82F63B78
_MASK_DELTA = 0xA282EAD8
_HEADER_STRUCT = struct.Struct("<QI")
_FOOTER_STRUCT = struct.Struct("<I")
_MAX_RECORD_BYTES = 1 << 31  # 2 GiB safety cap per TFRecord frame
_READ_CHUNK_SIZE = 8 * 1024 * 1024
_MAX_METADATA_BINARY_BYTES = 4096
_MAX_GROUP_DEPTH = 64
_MAX_FIELD_NUM = (1 << 29) - 1

_STEPS_PREFIX = "steps/"
_RAGGED_SUFFIX = "/ragged_row_lengths_0"
_RAGGED_FLAT_SUFFIX = "/ragged_flat_values"
_STANDARD_SCALAR_STEP_KEYS = (
    "is_first",
    "is_last",
    "is_terminal",
    "reward",
    "discount",
)
_BOOL_STEP_KEYS = frozenset(
    {"is_first", "is_last", "is_terminal", "is_action_valid", "is_reward_valid"}
)
_INSTRUCTION_STEP_KEYS = (
    "language_instruction",
    "observation/natural_language_instruction",
    "observation/instruction",
)
_SUMMARY_STEP_KEYS = frozenset({*_STANDARD_SCALAR_STEP_KEYS, *_INSTRUCTION_STEP_KEYS})
_SYNTHETIC_STEP_KEYS = frozenset({"is_action_valid", "is_reward_valid"})


def _build_crc32c_table() -> tuple[int, ...]:
    table: list[int] = []
    for i in range(256):
        crc = i
        for _ in range(8):
            crc = (crc >> 1) ^ _CRC32C_POLY if (crc & 1) else (crc >> 1)
        table.append(crc)
    return tuple(table)


_CRC32C_TABLE = _build_crc32c_table()
_WARNED_PURE_CRC32C = False

_google_crc32c: Any = None
try:
    import google_crc32c as _google_crc32c_mod  # type: ignore[import-not-found]

    _google_crc32c = _google_crc32c_mod
except ImportError:
    pass


def _crc32c_pure(data: bytes | bytearray | memoryview) -> int:
    crc = 0xFFFFFFFF
    table = _CRC32C_TABLE
    for byte in data:
        crc = table[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def crc32c(data: bytes | bytearray | memoryview) -> int:
    """Compute CRC32C (Castagnoli) checksum."""
    global _WARNED_PURE_CRC32C  # noqa: PLW0603
    if _google_crc32c is not None:
        return int(_google_crc32c.value(data))
    if not _WARNED_PURE_CRC32C:
        _WARNED_PURE_CRC32C = True
        logger.warning(
            "google-crc32c is not installed; falling back to pure-Python CRC32C "
            "(install google-crc32c for faster TFRecord scanning)"
        )
    return _crc32c_pure(data)


def masked_crc32c(data: bytes | bytearray | memoryview) -> int:
    """Compute TensorFlow's masked CRC32C checksum."""
    crc = crc32c(data)
    return (((crc >> 15) | (crc << 17)) + _MASK_DELTA) & 0xFFFFFFFF


class TFRecordCorruptionError(ValueError):
    """Raised when a TFRecord stream or protobuf payload is corrupt or truncated."""

    def __init__(
        self,
        message: str,
        *,
        offset: int = 0,
        length: int = 0,
        framing_intact: bool = False,
    ) -> None:
        super().__init__(message)
        self.offset = offset
        self.length = length
        self.framing_intact = framing_intact


def _read_exact(stream: BinaryIO, n: int) -> bytes:
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = stream.read(min(remaining, _READ_CHUNK_SIZE))
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks) if len(chunks) != 1 else chunks[0]


def _read_part(
    stream: BinaryIO,
    n: int,
    part: str,
    offset: int,
    length: int = 0,
) -> bytes:
    try:
        data = _read_exact(stream, n)
    except (gzip.BadGzipFile, zlib.error, EOFError) as exc:
        raise TFRecordCorruptionError(
            f"Corrupt stream reading TFRecord {part} at offset {offset}: {exc}",
            offset=offset,
            length=length,
        ) from exc
    if len(data) < n and (data or (part != "header" and n > 0)):
        raise TFRecordCorruptionError(
            f"Truncated TFRecord {part} at offset {offset}: "
            f"expected {n} bytes, got {len(data)}",
            offset=offset,
            length=length,
        )
    return data


def _read_single_tfrecord(
    stream: BinaryIO,
    offset: int,
    *,
    expected_length: int | None = None,
) -> bytes | None:
    header = _read_part(stream, 12, "header", offset)
    if not header:
        return None

    length, expected_len_crc = _HEADER_STRUCT.unpack(header)
    actual_len_crc = masked_crc32c(header[:8])
    if actual_len_crc != expected_len_crc:
        raise TFRecordCorruptionError(
            f"TFRecord length CRC32C mismatch at offset {offset}: "
            f"expected {expected_len_crc:#010x}, got {actual_len_crc:#010x} "
            "(if this file is gzip-compressed without a .gz suffix, pass "
            "compression='gzip')",
            offset=offset,
        )

    if expected_length is not None and length != expected_length:
        raise TFRecordCorruptionError(
            f"TFRecord length mismatch at offset {offset}: "
            f"expected {expected_length}, got {length}",
            offset=offset,
            length=length,
        )

    if length > _MAX_RECORD_BYTES:
        raise TFRecordCorruptionError(
            f"TFRecord length {length} at offset {offset} exceeds maximum "
            f"supported record size ({_MAX_RECORD_BYTES} bytes)",
            offset=offset,
        )

    payload = _read_part(stream, length, "payload", offset, length)
    footer = _read_part(stream, 4, "data CRC32C footer", offset, length)

    (expected_data_crc,) = _FOOTER_STRUCT.unpack(footer)
    actual_data_crc = masked_crc32c(payload)
    if actual_data_crc != expected_data_crc:
        raise TFRecordCorruptionError(
            f"TFRecord payload CRC32C mismatch at offset {offset}: "
            f"expected {expected_data_crc:#010x}, got {actual_data_crc:#010x}",
            offset=offset,
            length=length,
            framing_intact=True,
        )

    return payload


def iter_tfrecords(stream: BinaryIO) -> Iterator[tuple[int, int, bytes]]:
    """Yield `(offset, length, payload)` for each record in a TFRecord stream."""
    offset = 0
    while (payload := _read_single_tfrecord(stream, offset)) is not None:
        length = len(payload)
        yield offset, length, payload
        offset += 12 + length + 4


def read_tfrecord_at(stream: BinaryIO, offset: int, expected_length: int) -> bytes:
    """Seek to `offset` in a TFRecord stream, verify CRCs, and return payload bytes."""
    if offset < 0 or expected_length < 0:
        raise ValueError(
            f"Invalid TFRecord bounds: offset={offset}, length={expected_length}"
        )
    try:
        stream.seek(offset)
    except (gzip.BadGzipFile, zlib.error, EOFError) as exc:
        raise TFRecordCorruptionError(
            f"Corrupt stream seeking TFRecord to offset {offset}: {exc}",
            offset=offset,
        ) from exc
    payload = _read_single_tfrecord(stream, offset, expected_length=expected_length)
    if payload is None:
        raise TFRecordCorruptionError(
            f"Unexpected EOF reading TFRecord at offset {offset}",
            offset=offset,
        )
    return payload


def _read_varint(buf: memoryview, pos: int, end: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < end:
        byte = buf[pos]
        pos += 1
        if shift == 63 and byte > 1:
            raise ValueError("Malformed protobuf varint (uint64 overflow)")
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, pos
        shift += 7
    raise ValueError("Truncated protobuf varint")


def _read_tag(buf: memoryview, pos: int, end: int) -> tuple[int, int, int]:
    tag, pos = _read_varint(buf, pos, end)
    field_num = tag >> 3
    if field_num < 1 or field_num > _MAX_FIELD_NUM:
        raise ValueError(f"Invalid protobuf field number: {field_num}")
    return field_num, tag & 0x07, pos


def _to_int64(val: int) -> int:
    val &= 0xFFFFFFFFFFFFFFFF
    return val - 0x10000000000000000 if val >= 0x8000000000000000 else val


def _skip_field(
    buf: memoryview,
    pos: int,
    end: int,
    wire_type: int,
    field_num: int = 0,
    depth: int = 0,
) -> int:
    if wire_type == 0:
        _, pos = _read_varint(buf, pos, end)
        return pos
    if wire_type == 1:
        if pos + 8 > end:
            raise ValueError("Truncated 64-bit protobuf field")
        return pos + 8
    if wire_type == 2:
        length, pos = _read_varint(buf, pos, end)
        if pos + length > end:
            raise ValueError("Truncated length-delimited protobuf field")
        return pos + length
    if wire_type == 3:
        if depth >= _MAX_GROUP_DEPTH:
            raise ValueError("Protobuf group nesting depth exceeded")
        while pos < end:
            sub_field, sub_wire, pos = _read_tag(buf, pos, end)
            if sub_wire == 4:
                if sub_field != field_num:
                    raise ValueError(
                        f"Mismatched protobuf end-group tag: expected {field_num}, "
                        f"got {sub_field}"
                    )
                return pos
            pos = _skip_field(buf, pos, end, sub_wire, sub_field, depth + 1)
        raise ValueError("Unterminated protobuf group")
    if wire_type == 5:
        if pos + 4 > end:
            raise ValueError("Truncated 32-bit protobuf field")
        return pos + 4
    raise ValueError(f"Unsupported protobuf wire type: {wire_type}")


def _iter_len_fields(
    buf: memoryview,
    pos: int,
    end: int,
    field_nums: tuple[int, ...],
    label: str,
) -> Iterator[tuple[int, int, int]]:
    while pos < end:
        field_num, wire_type, pos = _read_tag(buf, pos, end)
        if field_num in field_nums and wire_type == 2:
            length, pos = _read_varint(buf, pos, end)
            sub_end = pos + length
            if sub_end > end:
                raise ValueError(f"Truncated {label}")
            yield field_num, pos, sub_end
            pos = sub_end
        else:
            pos = _skip_field(buf, pos, end, wire_type, field_num)


def _decode_bytes_list(buf: memoryview, pos: int, end: int) -> list[bytes]:
    return [
        bytes(buf[s:e])
        for _, s, e in _iter_len_fields(buf, pos, end, (1,), "BytesList value")
    ]


def _iter_float_runs(buf: memoryview, pos: int, end: int) -> Iterator[tuple[int, int]]:
    while pos < end:
        field_num, wire_type, pos = _read_tag(buf, pos, end)
        if field_num == 1 and wire_type == 2:
            length, pos = _read_varint(buf, pos, end)
            if pos + length > end:
                raise ValueError("Truncated packed FloatList")
            if length % 4 != 0:
                raise ValueError(f"Invalid packed FloatList byte length: {length}")
            yield pos, length // 4
            pos += length
        elif field_num == 1 and wire_type == 5:
            if pos + 4 > end:
                raise ValueError("Truncated unpacked FloatList value")
            yield pos, 1
            pos += 4
        else:
            pos = _skip_field(buf, pos, end, wire_type, field_num)


def _decode_float_list(buf: memoryview, pos: int, end: int) -> list[float]:
    values: list[float] = []
    for offset, count in _iter_float_runs(buf, pos, end):
        values.extend(struct.unpack_from(f"<{count}f", buf, offset))
    return values


def _iter_int64_raw(buf: memoryview, pos: int, end: int) -> Iterator[int]:
    while pos < end:
        field_num, wire_type, pos = _read_tag(buf, pos, end)
        if field_num == 1 and wire_type == 2:
            length, pos = _read_varint(buf, pos, end)
            sub_end = pos + length
            if sub_end > end:
                raise ValueError("Truncated packed Int64List")
            while pos < sub_end:
                val, pos = _read_varint(buf, pos, sub_end)
                yield val
        elif field_num == 1 and wire_type == 0:
            val, pos = _read_varint(buf, pos, end)
            yield val
        else:
            pos = _skip_field(buf, pos, end, wire_type, field_num)


def _decode_int64_list(buf: memoryview, pos: int, end: int) -> list[int]:
    return [_to_int64(v) for v in _iter_int64_raw(buf, pos, end)]


def _iter_feature_kinds(
    buf: memoryview, spans: Sequence[tuple[int, int]]
) -> Iterator[tuple[int, int, int]]:
    for pos, end in spans:
        yield from _iter_len_fields(buf, pos, end, (1, 2, 3), "Feature submessage")


def _decode_feature_spans(
    buf: memoryview, spans: Sequence[tuple[int, int]]
) -> list[Any]:
    kind: int | None = None
    values: list[Any] = []
    for field_num, pos, sub_end in _iter_feature_kinds(buf, spans):
        if field_num == 1:
            decoded: list[Any] = _decode_bytes_list(buf, pos, sub_end)
        elif field_num == 2:
            decoded = _decode_float_list(buf, pos, sub_end)
        else:
            decoded = _decode_int64_list(buf, pos, sub_end)
        if kind == field_num:
            values.extend(decoded)
        else:
            kind = field_num
            values = decoded
    return values


def _count_list_kind(buf: memoryview, pos: int, end: int, kind: int) -> int:
    if kind == 1:
        return sum(1 for _ in _iter_len_fields(buf, pos, end, (1,), "BytesList value"))
    if kind == 2:
        return sum(count for _, count in _iter_float_runs(buf, pos, end))
    return sum(1 for _ in _iter_int64_raw(buf, pos, end))


def _count_feature_spans(buf: memoryview, spans: Sequence[tuple[int, int]]) -> int:
    kind: int | None = None
    count = 0
    for field_num, pos, sub_end in _iter_feature_kinds(buf, spans):
        sub_count = _count_list_kind(buf, pos, sub_end, field_num)
        if kind == field_num:
            count += sub_count
        else:
            kind = field_num
            count = sub_count
    return count


def _iter_feature_list_items(
    buf: memoryview, spans: Sequence[tuple[int, int]]
) -> Iterator[tuple[int, int]]:
    for pos, end in spans:
        for _, s, e in _iter_len_fields(buf, pos, end, (1,), "FeatureList entry"):
            yield s, e


def _decode_feature_list_spans(
    buf: memoryview, spans: Sequence[tuple[int, int]]
) -> list[list[Any]]:
    return [
        _decode_feature_spans(buf, [(pos, sub_end)])
        for pos, sub_end in _iter_feature_list_items(buf, spans)
    ]


def _count_feature_list_spans(buf: memoryview, spans: Sequence[tuple[int, int]]) -> int:
    count = 0
    for pos, sub_end in _iter_feature_list_items(buf, spans):
        _count_feature_spans(buf, [(pos, sub_end)])
        count += 1
    return count


def _parse_map_entry(
    buf: memoryview, pos: int, end: int
) -> tuple[str, list[tuple[int, int]]]:
    key = ""
    val_spans: list[tuple[int, int]] = []
    for field_num, s, e in _iter_len_fields(buf, pos, end, (1, 2), "protobuf map"):
        if field_num == 1:
            try:
                key = bytes(buf[s:e]).decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"Invalid UTF-8 protobuf map key: {exc}") from exc
        else:
            val_spans.append((s, e))
    return key, val_spans


def _iter_map_entries(
    buf: memoryview, pos: int, end: int
) -> Iterator[tuple[str, list[tuple[int, int]]]]:
    for _, s, e in _iter_len_fields(buf, pos, end, (1,), "protobuf map entry"):
        yield _parse_map_entry(buf, s, e)


def _top_level_sections(
    buf: memoryview,
) -> tuple[bool, list[tuple[int, int, int]]]:
    sections = list(
        _iter_len_fields(buf, 0, len(buf), (1, 2), "top-level protobuf message")
    )
    return any(fn == 2 for fn, _, _ in sections), sections


@dataclass
class _ParsedProto:
    is_sequence_example: bool
    features: dict[str, list[Any]]
    feature_lists: dict[str, list[list[Any]]]


def _decode_tf_record_proto(
    payload: bytes,
    *,
    include_features: set[str] | None = None,
    include_feature_lists: set[str] | None = None,
) -> _ParsedProto:
    buf = memoryview(payload)
    is_seq, sections = _top_level_sections(buf)
    features: dict[str, list[Any]] = {}
    feature_lists: dict[str, list[list[Any]]] = {}

    for field_num, start, sub_end in sections:
        if field_num == 1:
            for key, spans in _iter_map_entries(buf, start, sub_end):
                if include_features is None or key in include_features:
                    features[key] = _decode_feature_spans(buf, spans)
        else:
            for key, spans in _iter_map_entries(buf, start, sub_end):
                if include_feature_lists is None or key in include_feature_lists:
                    feature_lists[key] = _decode_feature_list_spans(buf, spans)

    return _ParsedProto(
        is_sequence_example=is_seq,
        features=features,
        feature_lists=feature_lists,
    )


def _normalize_step_key(key: str) -> str:
    return key.removeprefix(_STEPS_PREFIX)


def _decode_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _json_safe_feature(values: list[Any]) -> Any:
    def _convert(v: Any) -> Any:
        if isinstance(v, bytes):
            try:
                return v.decode("utf-8")
            except UnicodeDecodeError:
                if len(v) > _MAX_METADATA_BINARY_BYTES:
                    return {"__bytes__": len(v)}
                return {"__base64__": base64.b64encode(v).decode("ascii")}
        if isinstance(v, float) and not math.isfinite(v):
            return None
        return v

    converted = [_convert(v) for v in values]
    return converted[0] if len(converted) == 1 else converted


def _decode_codepoints(values: Sequence[int]) -> str:
    chars: list[str] = []
    for code in values:
        if code == 0:
            break
        if 0xD800 <= code <= 0xDFFF:
            chars.append("\ufffd")
        elif 0 < code <= 0x10FFFF:
            chars.append(chr(code))
        else:
            chars.append("\ufffd")
    return "".join(chars).strip()


def _decode_instruction_values(values: Sequence[Any]) -> str:
    if not values:
        return ""
    first = values[0]
    if isinstance(first, int) and not isinstance(first, bool):
        return _decode_codepoints(values)
    for item in values:
        if item is not None and (text := _decode_text(item).strip()):
            return text
    return ""


def _extract_instruction_from_values(
    candidate: Sequence[Any], *, num_steps: int, is_sequence: bool
) -> str:
    if not candidate:
        return ""
    if is_sequence:
        for step_vals in candidate:
            if text := _decode_instruction_values(step_vals):
                return text
        return ""
    first = candidate[0]
    if isinstance(first, int) and not isinstance(first, bool):
        count = len(candidate)
        if num_steps > 0 and count >= num_steps and count % num_steps == 0:
            step_len = count // num_steps
            for step_idx in range(num_steps):
                chunk = candidate[step_idx * step_len : (step_idx + 1) * step_len]
                if text := _decode_codepoints(chunk):
                    return text
            return ""
    return _decode_instruction_values(candidate)


def _extract_language_instruction(
    step_values: dict[str, list[Any]],
    meta_features: dict[str, list[Any]],
    *,
    num_steps: int = 1,
    is_sequence: bool = False,
) -> str:
    for key in _INSTRUCTION_STEP_KEYS:
        if (candidate := step_values.get(key)) and (
            text := _extract_instruction_from_values(
                candidate, num_steps=num_steps, is_sequence=is_sequence
            )
        ):
            return text
    for meta_key in (
        "episode_metadata/language_instruction",
        "episode_metadata/natural_language_instruction",
        "language_instruction",
    ):
        if (candidate := meta_features.get(meta_key)) and (
            text := _extract_instruction_from_values(
                candidate, num_steps=1, is_sequence=False
            )
        ):
            return text
    return ""


def _parse_row_lengths(values: Sequence[Any], key: str) -> list[int]:
    result: list[int] = []
    for x in values:
        if not isinstance(x, int) or isinstance(x, bool):
            raise ValueError(  # noqa: TRY004
                f"Expected integer ragged_row_lengths_0 values for {key!r}, "
                f"got {type(x).__name__}"
            )
        result.append(x)
    return result


def _valid_row_lengths(rlen: list[int], num_steps: int, count: int) -> bool:
    if len(rlen) != num_steps or any(x < 0 for x in rlen):
        return False
    total = sum(rlen)
    if total == 0:
        return count == 0
    return count > 0 and count % total == 0


def _infer_num_steps_example(
    step_counts: dict[str, int],
    ragged_lengths: dict[str, list[int]],
) -> tuple[int, list[str]]:
    issues: list[str] = []
    any_nonzero = any(c > 0 for c in step_counts.values())
    for key in (*_STANDARD_SCALAR_STEP_KEYS, *_INSTRUCTION_STEP_KEYS):
        if key in step_counts:
            if step_counts[key] > 0 or not any_nonzero:
                return step_counts[key], issues
            issues.append(
                f"Step marker {key!r} is empty while other step features are non-empty"
            )
    if ragged_lengths:
        return len(next(iter(ragged_lengths.values()))), issues
    nonzero = [c for c in step_counts.values() if c > 0]
    if not nonzero:
        return 0, issues
    inferred = math.gcd(*nonzero) if len(nonzero) > 1 else nonzero[0]
    issues.append(f"Inferred num_steps={inferred} without standard scalar step markers")
    return inferred, issues


def _infer_num_steps_sequence(norm_counts: dict[str, int]) -> tuple[int, list[str]]:
    if not norm_counts:
        return 0, []
    lengths = set(norm_counts.values())
    issues: list[str] = []
    if len(lengths) > 1:
        summary = ", ".join(f"{k}={v}" for k, v in sorted(norm_counts.items()))
        issues.append(f"Inconsistent SequenceExample feature_list lengths: {summary}")
    return max(lengths), issues


def _is_nested_ragged_key(norm: str) -> bool:
    if "/" not in norm:
        return False
    leaf = norm.rsplit("/", 1)[-1]
    if not leaf.startswith("ragged_row_lengths_"):
        return False
    suffix = leaf.removeprefix("ragged_row_lengths_")
    return suffix.isascii() and suffix.isdigit() and suffix.strip("0") != ""


def _check_step_shape_issues(
    step_counts: dict[str, int],
    ragged_lengths: dict[str, list[int]],
    num_steps: int,
    nested_ragged: set[str] | None = None,
) -> list[str]:
    issues: list[str] = [
        f"Unsupported nested ragged feature {key!r}"
        for key in sorted(nested_ragged or ())
    ]
    if num_steps <= 0:
        return issues
    for key, count in sorted(step_counts.items()):
        if key.endswith(_RAGGED_SUFFIX) or (nested_ragged and key in nested_ragged):
            continue
        base: str | None = None
        if key.endswith(_RAGGED_FLAT_SUFFIX):
            stripped = key.removesuffix(_RAGGED_FLAT_SUFFIX)
            if stripped in ragged_lengths:
                base = stripped
        if base is None and key in ragged_lengths:
            base = key
        if base is not None:
            rlen = ragged_lengths[base]
            if not _valid_row_lengths(rlen, num_steps, count):
                issues.append(
                    f"Invalid ragged_row_lengths_0 for {base!r}: "
                    f"len={len(rlen)}, sum={sum(rlen)}, count={count}, "
                    f"num_steps={num_steps}"
                )
            continue
        if count > 0 and count % num_steps != 0:
            issues.append(
                f"Step feature {key!r} has {count} values, "
                f"not divisible by num_steps={num_steps}"
            )
    return issues


def _record_example_step_key(
    buf: memoryview,
    norm: str,
    val_spans: list[tuple[int, int]],
    summary_step_features: dict[str, list[Any]],
    step_counts: dict[str, int],
    ragged_lengths: dict[str, list[int]],
    ragged_flat_bases: set[str],
    nested_ragged: set[str],
) -> None:
    if norm in _SUMMARY_STEP_KEYS:
        vals = _decode_feature_spans(buf, val_spans)
        summary_step_features[norm] = vals
        step_counts[norm] = len(vals)
    elif norm.endswith(_RAGGED_SUFFIX):
        rvals = _decode_feature_spans(buf, val_spans)
        base_key = norm.removesuffix(_RAGGED_SUFFIX)
        ragged_lengths[base_key] = _parse_row_lengths(rvals, base_key)
        step_counts[norm] = len(rvals)
    elif _is_nested_ragged_key(norm):
        nested_ragged.add(norm)
        step_counts[norm] = _count_feature_spans(buf, val_spans)
    elif norm.endswith(_RAGGED_FLAT_SUFFIX):
        base_key = norm.removesuffix(_RAGGED_FLAT_SUFFIX)
        ragged_flat_bases.add(base_key)
        step_counts[norm] = _count_feature_spans(buf, val_spans)
    else:
        step_counts[norm] = _count_feature_spans(buf, val_spans)


def _summarize_payload(payload: bytes) -> dict[str, Any]:
    buf = memoryview(payload)
    is_seq, sections = _top_level_sections(buf)

    meta_features: dict[str, list[Any]] = {}
    summary_step_features: dict[str, list[Any]] = {}
    step_counts: dict[str, int] = {}
    ragged_lengths: dict[str, list[int]] = {}
    ragged_flat_bases: set[str] = set()
    nested_ragged: set[str] = set()
    step_keys_set: set[str] = set()
    seq_norm_counts: dict[str, int] = {}
    seq_raw_by_norm: dict[str, str] = {}

    for field_num, start, sub_end in sections:
        if field_num == 1:
            for key, val_spans in _iter_map_entries(buf, start, sub_end):
                if not is_seq and key.startswith(_STEPS_PREFIX):
                    norm = _normalize_step_key(key)
                    step_keys_set.add(norm)
                    _record_example_step_key(
                        buf,
                        norm,
                        val_spans,
                        summary_step_features,
                        step_counts,
                        ragged_lengths,
                        ragged_flat_bases,
                        nested_ragged,
                    )
                else:
                    meta_features[key] = _decode_feature_spans(buf, val_spans)
        else:
            for key, val_spans in _iter_map_entries(buf, start, sub_end):
                norm = _normalize_step_key(key)
                if norm in seq_raw_by_norm and seq_raw_by_norm[norm] != key:
                    raise ValueError(
                        f"Conflicting SequenceExample feature_list keys "
                        f"{seq_raw_by_norm[norm]!r} and {key!r} normalize to {norm!r}"
                    )
                seq_raw_by_norm[norm] = key
                step_keys_set.add(norm)
                if norm in _SUMMARY_STEP_KEYS:
                    flist = _decode_feature_list_spans(buf, val_spans)
                    if norm in _INSTRUCTION_STEP_KEYS:
                        summary_step_features[norm] = flist
                    else:
                        summary_step_features[norm] = [
                            item[0] if item else None for item in flist
                        ]
                    seq_norm_counts[norm] = len(flist)
                else:
                    seq_norm_counts[norm] = _count_feature_list_spans(buf, val_spans)

    if is_seq:
        num_steps, issues = _infer_num_steps_sequence(seq_norm_counts)
    else:
        for base_key in ragged_flat_bases & ragged_lengths.keys():
            step_keys_set.add(base_key)
            step_keys_set.discard(f"{base_key}{_RAGGED_FLAT_SUFFIX}")
        num_steps, issues = _infer_num_steps_example(step_counts, ragged_lengths)
        issues.extend(
            _check_step_shape_issues(
                step_counts, ragged_lengths, num_steps, nested_ragged
            )
        )

    if num_steps == 0:
        issues.append("TFRecord contains no step features (num_steps=0)")

    meta_dict = {k: _json_safe_feature(v) for k, v in sorted(meta_features.items())}
    return {
        "num_steps": num_steps,
        "language_instruction": _extract_language_instruction(
            summary_step_features,
            meta_features,
            num_steps=num_steps,
            is_sequence=is_seq,
        ),
        "has_terminal": any(summary_step_features.get("is_terminal") or ()),
        "step_keys": sorted(step_keys_set),
        "metadata": meta_dict,
        "issues": issues,
    }


@contextmanager
def _open_tfrecord_stream(
    file: File, compression: Literal["none", "gzip"], *, random_access: bool = False
) -> Iterator[BinaryIO]:
    open_kwargs: dict[str, Any] = (
        {"block_size": 0} if (random_access and compression != "gzip") else {}
    )
    with file.open(**open_kwargs) as raw:
        if compression == "gzip":
            magic = raw.read(2)
            if magic != b"\x1f\x8b":
                raise gzip.BadGzipFile(
                    f"Not a gzipped file (expected 0x1f8b magic, got {magic!r})"
                )
            raw.seek(0)
            with gzip.GzipFile(fileobj=raw, mode="rb") as gz:
                yield gz  # type: ignore[misc]
        else:
            yield raw


def _resolve_compression(
    file_path: str, compression: Literal["auto", "none", "gzip"]
) -> Literal["none", "gzip"]:
    if compression == "auto":
        return "gzip" if file_path.lower().endswith(".gz") else "none"
    return compression


def _episode_uid(file: File, record_index: int) -> str:
    return f"{file.source.rstrip('/')}/{file.path.lstrip('/')}#{record_index}"


def _split_ragged(
    values: list[Any], row_lengths: list[int], num_steps: int
) -> list[list[Any]] | None:
    if not _valid_row_lengths(row_lengths, num_steps, len(values)):
        return None
    total = sum(row_lengths)
    if total == 0:
        return [[] for _ in row_lengths]
    inner = len(values) // total
    slices: list[list[Any]] = []
    pos = 0
    for r in row_lengths:
        span = r * inner
        slices.append(values[pos : pos + span])
        pos += span
    return slices


def _unpack_example_step_value(
    norm_key: str, values: list[Any], num_steps: int, step_idx: int
) -> Any:
    n = len(values)
    if n == 0 or num_steps <= 0:
        return None
    if n == num_steps:
        val = values[step_idx]
        return bool(val) if norm_key in _BOOL_STEP_KEYS else val
    if n > num_steps and n % num_steps == 0:
        dim = n // num_steps
        return values[step_idx * dim : (step_idx + 1) * dim]
    return None


def _is_scalar_feature_list(flist: list[list[Any]]) -> bool:
    return bool(flist) and all(len(v) <= 1 for v in flist)


def _unpack_sequence_step_value(
    norm_key: str, flist: list[list[Any]], step_idx: int, *, scalar: bool
) -> Any:
    if step_idx >= len(flist):
        return None if scalar else []
    vals = flist[step_idx]
    if scalar:
        if not vals:
            return None
        return bool(vals[0]) if norm_key in _BOOL_STEP_KEYS else vals[0]
    return vals


def _attach_validity_flags(
    row: dict[str, Any],
    is_last: Any,
    step_idx: int,
    num_steps: int,
    requested_norm: list[str] | None,
    *,
    present_keys: set[str] | frozenset[str] = frozenset(),
) -> None:
    valid = (not bool(is_last)) if is_last is not None else (step_idx < num_steps - 1)
    if "is_action_valid" not in present_keys and (
        requested_norm is None or "is_action_valid" in requested_norm
    ):
        row["is_action_valid"] = valid
    if "is_reward_valid" not in present_keys and (
        requested_norm is None or "is_reward_valid" in requested_norm
    ):
        row["is_reward_valid"] = valid


def _build_steps(
    parsed: _ParsedProto,
    num_steps: int,
    requested_norm: list[str] | None,
    need_validity: bool,
) -> list[dict[str, Any]]:
    value_at: Callable[[str, int], Any]
    if parsed.is_sequence_example:
        seq_data = {_normalize_step_key(k): v for k, v in parsed.feature_lists.items()}
        scalar_flags = {k: _is_scalar_feature_list(v) for k, v in seq_data.items()}
        present_keys = set(seq_data)
        out_keys = (
            list(requested_norm) if requested_norm is not None else sorted(seq_data)
        )

        def value_at(k: str, t: int) -> Any:
            return _unpack_sequence_step_value(
                k, seq_data.get(k, []), t, scalar=scalar_flags.get(k, True)
            )

    else:
        ex_data = {
            _normalize_step_key(k): v
            for k, v in parsed.features.items()
            if k.startswith(_STEPS_PREFIX)
        }
        ragged_map: dict[str, list[list[Any]] | None] = {}
        ragged_flat_keys: dict[str, str] = {}
        for k, v in ex_data.items():
            if k.endswith(_RAGGED_SUFFIX):
                base = k.removesuffix(_RAGGED_SUFFIX)
                flat_key = f"{base}{_RAGGED_FLAT_SUFFIX}"
                src_key = (
                    flat_key
                    if flat_key in ex_data
                    else base
                    if base in ex_data
                    else None
                )
                if src_key is not None:
                    ragged_map[base] = _split_ragged(
                        ex_data[src_key], _parse_row_lengths(v, base), num_steps
                    )
                    if src_key == flat_key:
                        ragged_flat_keys[flat_key] = base
        present_keys = (set(ex_data) - set(ragged_flat_keys)) | set(ragged_map)
        out_keys = (
            list(requested_norm) if requested_norm is not None else sorted(present_keys)
        )

        def value_at(k: str, t: int) -> Any:
            target = ragged_flat_keys.get(k, k)
            if target in ragged_map:
                rslices = ragged_map[target]
                return rslices[t] if rslices is not None else None
            return _unpack_example_step_value(k, ex_data.get(k, []), num_steps, t)

    steps: list[dict[str, Any]] = []
    for t in range(num_steps):
        row = {
            k: value_at(k, t)
            for k in out_keys
            if k in present_keys or k not in _SYNTHETIC_STEP_KEYS
        }
        if need_validity:
            _attach_validity_flags(
                row,
                value_at("is_last", t),
                t,
                num_steps,
                requested_norm,
                present_keys=present_keys,
            )
        steps.append(row)
    return steps


class RldsEpisode(DataModel):
    """Metadata and lazy step accessor for a single RLDS episode in a TFRecord shard.

    Each `RldsEpisode` corresponds to one TFRecord record (`tf.train.Example` with
    flattened `steps/*` keys as in TFDS/DROID/OXE, or `tf.train.SequenceExample`
    with `feature_lists`). Call `read_steps()` to seek directly to `record_offset`
    and decode only the requested step features on demand.

    Attributes:
        uid: Unique episode identifier (`"<source>/<path>#<record_index>"`).
        file: Backing TFRecord shard `File`.
        record_index: Zero-based episode index within the shard.
        record_offset: Byte offset of the TFRecord frame in the (uncompressed) stream.
        record_length: Payload byte length of the TFRecord frame.
        num_steps: Number of steps in the episode (`0` if corrupt or empty).
        language_instruction: Extracted natural-language task instruction, or `""`.
        has_terminal: Whether any step has `is_terminal=True`.
        step_keys: Sorted list of normalized step feature keys (without `steps/`).
        metadata: Episode-level metadata features.
        compression: Resolved shard compression (`"none"` or `"gzip"`).
        issues: Diagnostic messages for corrupt records or step-shape anomalies.
    """

    uid: str
    file: File
    record_index: int
    record_offset: int
    record_length: int
    num_steps: int
    language_instruction: str = ""
    has_terminal: bool = False
    step_keys: list[str] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)
    compression: Literal["none", "gzip"] = "none"
    issues: list[str] = Field(default_factory=list)

    def read_steps(
        self,
        columns: str | Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Seek to this episode in the shard and decode step records lazily.

        Note: Uncompressed shards support O(1) random-access seeks. For
        gzip-compressed shards, seeking decompresses from the start of the
        shard up to `record_offset`.

        Parameters:
            columns: Optional step key or subset of step keys to decode (e.g.
                `["action", "reward", "observation/state"]` or with `steps/`
                prefix). When `None`, all step features are returned; recorded
                `is_action_valid` and `is_reward_valid` values are preserved
                when present in the TFRecord, and synthesized as `not is_last`
                (or `step_index < num_steps - 1` when `is_last` is absent) only
                when absent.

        Returns:
            List of step dictionaries (length `num_steps`), each mapping
            normalized step feature keys to decoded Python values.
        """
        if self.issues and self.num_steps == 0:
            raise FileError(self.issues[0], self.file.source, self.file.path)

        step_keys_set = set(self.step_keys)
        requested_norm: list[str] | None = None
        if columns is not None:
            col_list = [columns] if isinstance(columns, str) else list(columns)
            if not col_list:
                return [{} for _ in range(self.num_steps)]
            requested_norm = [_normalize_step_key(c) for c in col_list]
            known = step_keys_set | _SYNTHETIC_STEP_KEYS
            if unknown := [c for c in requested_norm if c not in known]:
                raise KeyError(
                    f"Unknown RLDS step column(s) {unknown!r} for {self.uid}; "
                    f"available: {self.step_keys}"
                )

        synthetic_needed = (
            _SYNTHETIC_STEP_KEYS - step_keys_set
            if requested_norm is None
            else (_SYNTHETIC_STEP_KEYS & set(requested_norm)) - step_keys_set
        )
        need_validity = bool(synthetic_needed)
        include_features: set[str] | None = None
        include_feature_lists: set[str] | None = None
        if requested_norm is not None:
            decode_norm = {
                k
                for k in requested_norm
                if k not in _SYNTHETIC_STEP_KEYS or k in step_keys_set
            }
            for k in list(decode_norm):
                companion = f"{k}{_RAGGED_SUFFIX}"
                if companion in step_keys_set:
                    decode_norm.add(companion)
                    decode_norm.add(f"{k}{_RAGGED_FLAT_SUFFIX}")
                elif k.endswith(_RAGGED_FLAT_SUFFIX):
                    base = k.removesuffix(_RAGGED_FLAT_SUFFIX)
                    base_companion = f"{base}{_RAGGED_SUFFIX}"
                    if base_companion in step_keys_set:
                        decode_norm.add(base_companion)
            if need_validity:
                decode_norm.add("is_last")
            include_features = {f"{_STEPS_PREFIX}{k}" for k in decode_norm}
            include_feature_lists = decode_norm | include_features

        try:
            with _open_tfrecord_stream(
                self.file, self.compression, random_access=True
            ) as stream:
                payload = read_tfrecord_at(
                    stream, self.record_offset, self.record_length
                )
        except (TFRecordCorruptionError, gzip.BadGzipFile, zlib.error, EOFError) as exc:
            raise FileError(str(exc), self.file.source, self.file.path) from exc

        try:
            parsed = _decode_tf_record_proto(
                payload,
                include_features=include_features,
                include_feature_lists=include_feature_lists,
            )
            return _build_steps(parsed, self.num_steps, requested_norm, need_validity)
        except ValueError as exc:
            raise FileError(
                f"Failed to decode protobuf at offset {self.record_offset}: {exc}",
                self.file.source,
                self.file.path,
            ) from exc


class RldsGenerator(Generator):
    """Stream TFRecord shards and emit one `RldsEpisode` row per episode."""

    prefetch_max_size = 0

    def __init__(
        self,
        compression: Literal["auto", "none", "gzip"],
        missing: Literal["raise", "keep", "skip"],
    ) -> None:
        super().__init__()
        self.compression = compression
        self.missing = missing

    def hash(self, include_body: bool = True) -> str:
        base = super().hash(include_body)
        opts = repr((self.compression, self.missing))
        return hashlib.sha256((base + opts).encode()).hexdigest()

    def _on_error(
        self,
        file: File,
        comp: Literal["none", "gzip"],
        message: str,
        exc: Exception,
        *,
        record_index: int = 0,
        offset: int = 0,
        length: int = 0,
    ) -> Iterator[RldsEpisode]:
        if self.missing == "raise":
            raise FileError(message, file.source, file.path) from exc
        if self.missing == "skip":
            logger.warning(
                "Skipping record %d in '%s/%s': %s",
                record_index,
                file.source,
                file.path,
                message,
            )
            return
        yield RldsEpisode(
            uid=_episode_uid(file, record_index),
            file=file,
            record_index=record_index,
            record_offset=offset,
            record_length=length,
            num_steps=0,
            compression=comp,
            issues=[message],
        )

    def process(self, file: File) -> Iterator[RldsEpisode]:
        comp = _resolve_compression(file.path, self.compression)
        try:
            with _open_tfrecord_stream(file, comp) as stream:
                yield from self._scan_stream(file, stream, comp)
        except (gzip.BadGzipFile, zlib.error, EOFError) as exc:
            yield from self._on_error(
                file, comp, f"Failed to open TFRecord: {exc}", exc
            )

    def _scan_stream(
        self, file: File, stream: BinaryIO, comp: Literal["none", "gzip"]
    ) -> Iterator[RldsEpisode]:
        offset = 0
        record_index = 0
        while True:
            try:
                payload = _read_single_tfrecord(stream, offset)
            except TFRecordCorruptionError as exc:
                yield from self._on_error(
                    file,
                    comp,
                    str(exc),
                    exc,
                    record_index=record_index,
                    offset=exc.offset,
                    length=exc.length,
                )
                if exc.framing_intact:
                    offset += 12 + exc.length + 4
                    record_index += 1
                    continue
                return

            if payload is None:
                return

            rec_offset = offset
            rec_length = len(payload)
            offset += 12 + rec_length + 4

            try:
                summary = _summarize_payload(payload)
            except ValueError as exc:
                msg = (
                    f"Malformed protobuf in record {record_index} "
                    f"at offset {rec_offset}: {exc}"
                )
                yield from self._on_error(
                    file,
                    comp,
                    msg,
                    exc,
                    record_index=record_index,
                    offset=rec_offset,
                    length=rec_length,
                )
                record_index += 1
                continue

            yield RldsEpisode(
                uid=_episode_uid(file, record_index),
                file=file,
                record_index=record_index,
                record_offset=rec_offset,
                record_length=rec_length,
                compression=comp,
                **summary,
            )
            record_index += 1
