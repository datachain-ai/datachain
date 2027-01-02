import io
import struct
from collections.abc import Sequence

from datachain.lib.rlds import masked_crc32c


def encode_varint(val: int) -> bytes:
    if val < 0:
        val += 1 << 64
    out = bytearray()
    while True:
        byte = val & 0x7F
        val >>= 7
        if val:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def encode_tag(field_num: int, wire_type: int) -> bytes:
    return encode_varint((field_num << 3) | wire_type)


def encode_len_delim(field_num: int, data: bytes) -> bytes:
    return encode_tag(field_num, 2) + encode_varint(len(data)) + data


def encode_bytes_feature(values: Sequence[bytes]) -> bytes:
    inner = b"".join(encode_len_delim(1, v) for v in values)
    return encode_len_delim(1, inner)


def encode_float_feature(values: Sequence[float], *, packed: bool = True) -> bytes:
    if packed:
        inner = encode_len_delim(1, struct.pack(f"<{len(values)}f", *values))
    else:
        inner = b"".join(encode_tag(1, 5) + struct.pack("<f", v) for v in values)
    return encode_len_delim(2, inner)


def encode_int64_feature(values: Sequence[int], *, packed: bool = True) -> bytes:
    if packed:
        inner = encode_len_delim(1, b"".join(encode_varint(v) for v in values))
    else:
        inner = b"".join(encode_tag(1, 0) + encode_varint(v) for v in values)
    return encode_len_delim(3, inner)


def encode_map_entry(
    key: str, val_bytes: bytes, *, reverse_order: bool = False
) -> bytes:
    k_part = encode_len_delim(1, key.encode("utf-8"))
    v_part = encode_len_delim(2, val_bytes)
    return (v_part + k_part) if reverse_order else (k_part + v_part)


def encode_example(
    features: dict[str, bytes], *, reverse_map_order: bool = False
) -> bytes:
    entries = b"".join(
        encode_len_delim(1, encode_map_entry(k, v, reverse_order=reverse_map_order))
        for k, v in features.items()
    )
    return encode_len_delim(1, entries)


def encode_sequence_example(
    context: dict[str, bytes],
    feature_lists: dict[str, list[bytes]],
) -> bytes:
    parts: list[bytes] = []
    if context:
        ctx_entries = b"".join(
            encode_len_delim(1, encode_map_entry(k, v)) for k, v in context.items()
        )
        parts.append(encode_len_delim(1, ctx_entries))
    fl_entries = []
    for k, feats in feature_lists.items():
        fl_body = b"".join(encode_len_delim(1, f) for f in feats)
        fl_entries.append(encode_len_delim(1, encode_map_entry(k, fl_body)))
    parts.append(encode_len_delim(2, b"".join(fl_entries)))
    return b"".join(parts)


def write_tfrecords(records: Sequence[bytes]) -> bytes:
    buf = io.BytesIO()
    for payload in records:
        len_bytes = struct.pack("<Q", len(payload))
        buf.write(len_bytes)
        buf.write(struct.pack("<I", masked_crc32c(len_bytes)))
        buf.write(payload)
        buf.write(struct.pack("<I", masked_crc32c(payload)))
    return buf.getvalue()
