import io
import struct

import pytest

from datachain.lib.rlds import (
    TFRecordCorruptionError,
    _build_steps,
    _crc32c_pure,
    _decode_tf_record_proto,
    _summarize_payload,
    crc32c,
    iter_tfrecords,
    masked_crc32c,
    read_tfrecord_at,
)
from tests.rlds_utils import (
    encode_bytes_feature,
    encode_example,
    encode_float_feature,
    encode_int64_feature,
    encode_len_delim,
    encode_sequence_example,
    encode_tag,
    encode_varint,
    write_tfrecords,
)


def test_crc32c_pure_standard_vectors():
    assert _crc32c_pure(b"") == 0x00000000
    assert _crc32c_pure(b"123456789") == 0xE3069283
    c = _crc32c_pure(b"123456789")
    expected_masked = (((c >> 15) | (c << 17)) + 0xA282EAD8) & 0xFFFFFFFF
    assert masked_crc32c(b"123456789") == expected_masked


def test_crc32c_google_crc32c_parity():
    pytest.importorskip("google_crc32c")
    for sample in (b"", b"123456789", bytes(range(256)) * 5):
        assert crc32c(sample) == _crc32c_pure(sample)


def test_tfrecord_framing_roundtrip_and_random_access():
    payloads = [b"first-episode", b"", b"third-episode-" * 10]
    raw = write_tfrecords(payloads)

    records = list(iter_tfrecords(io.BytesIO(raw)))
    assert len(records) == 3
    assert [p for _, _, p in records] == payloads

    for offset, length, expected in records:
        assert read_tfrecord_at(io.BytesIO(raw), offset, length) == expected


def test_tfrecord_empty_stream():
    assert list(iter_tfrecords(io.BytesIO(b""))) == []


@pytest.mark.parametrize(
    ("mutate", "match", "framing_intact"),
    [
        (lambda r: r[:5], "Truncated TFRecord header", False),
        (
            lambda r: r[:8] + bytes([r[8] ^ 0xFF]) + r[9:],
            "length CRC32C mismatch",
            False,
        ),
        (lambda r: r[:14], "Truncated TFRecord payload", False),
        (lambda r: r[:19], "Truncated TFRecord data CRC32C", False),
        (
            lambda r: r[:12] + bytes([r[12] ^ 0x01]) + r[13:],
            "payload CRC32C mismatch",
            True,
        ),
    ],
)
def test_tfrecord_corruption_detection(mutate, match, framing_intact):
    raw = write_tfrecords([b"hello", b"world"])
    with pytest.raises(TFRecordCorruptionError, match=match) as exc:
        list(iter_tfrecords(io.BytesIO(mutate(raw))))
    assert exc.value.framing_intact is framing_intact


def test_tfrecord_random_access_length_mismatch():
    raw = write_tfrecords([b"hello"])
    with pytest.raises(TFRecordCorruptionError, match="length mismatch"):
        read_tfrecord_at(io.BytesIO(raw), 0, 999)


def test_tfrecord_huge_length_rejected_not_overflow():
    len_bytes = struct.pack("<Q", 1 << 63)
    header = len_bytes + struct.pack("<I", masked_crc32c(len_bytes))
    with pytest.raises(TFRecordCorruptionError, match="exceeds maximum"):
        list(iter_tfrecords(io.BytesIO(header)))


def test_tfrecord_io_oserror_propagates():
    class _FailingStream(io.RawIOBase):
        def read(self, size=-1):
            raise ConnectionResetError("transient network failure")

    with pytest.raises(ConnectionResetError):
        list(iter_tfrecords(_FailingStream()))  # type: ignore[arg-type]


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("reverse_map_order", [False, True])
def test_decode_example_all_types_and_negative_int64(packed, reverse_map_order):
    payload = encode_example(
        {
            "steps/bytes": encode_bytes_feature([b"abc", b"\x00\xff"]),
            "steps/floats": encode_float_feature([1.5, -2.25, 0.0], packed=packed),
            "steps/ints": encode_int64_feature(
                [0, 1, -1, -1234567890123, (1 << 62)], packed=packed
            ),
        },
        reverse_map_order=reverse_map_order,
    )
    parsed = _decode_tf_record_proto(payload)
    assert parsed.is_sequence_example is False
    assert parsed.features["steps/bytes"] == [b"abc", b"\x00\xff"]
    assert parsed.features["steps/floats"] == pytest.approx([1.5, -2.25, 0.0])
    assert parsed.features["steps/ints"] == [0, 1, -1, -1234567890123, 1 << 62]


def test_decode_example_selective_include_and_unknown_fields():
    unknowns = (
        encode_tag(9, 0)
        + encode_varint(42)
        + encode_tag(10, 1)
        + struct.pack("<Q", 99)
        + encode_tag(11, 2)
        + encode_varint(3)
        + b"xyz"
        + encode_tag(12, 5)
        + struct.pack("<I", 7)
    )
    payload = (
        encode_example(
            {
                "steps/reward": encode_float_feature([0.0, 1.0]),
                "steps/observation/image": encode_bytes_feature([b"img0", b"img1"]),
            }
        )
        + unknowns
    )
    parsed = _decode_tf_record_proto(payload, include_features={"steps/reward"})
    assert list(parsed.features.keys()) == ["steps/reward"]


def test_decode_sequence_example():
    payload = encode_sequence_example(
        context={"episode_id": encode_int64_feature([7])},
        feature_lists={
            "is_first": [encode_int64_feature([1]), encode_int64_feature([0])],
            "is_last": [encode_int64_feature([0]), encode_int64_feature([1])],
            "action": [
                encode_float_feature([0.1, 0.2]),
                encode_float_feature([0.3, 0.4]),
            ],
        },
    )
    parsed = _decode_tf_record_proto(payload)
    assert parsed.is_sequence_example is True
    assert parsed.features["episode_id"] == [7]
    assert parsed.feature_lists["is_first"] == [[1], [0]]
    assert parsed.feature_lists["action"][0] == pytest.approx([0.1, 0.2])
    assert parsed.feature_lists["action"][1] == pytest.approx([0.3, 0.4])


def test_sequence_example_variable_length_feature_list_keeps_list_shape():
    payload = encode_sequence_example(
        context={},
        feature_lists={
            "tokens": [
                encode_int64_feature([1, 2]),
                encode_int64_feature([3]),
                encode_int64_feature([]),
            ]
        },
    )
    parsed = _decode_tf_record_proto(payload)
    steps = _build_steps(parsed, 3, ["tokens"], need_validity=False)
    assert [s["tokens"] for s in steps] == [[1, 2], [3], []]


def test_summarize_payload_extracts_instruction_and_terminal():
    payload = encode_example(
        {
            "episode_metadata/file_path": encode_bytes_feature([b"/droid/ep1.h5"]),
            "steps/is_first": encode_int64_feature([1, 0, 0]),
            "steps/is_last": encode_int64_feature([0, 0, 1]),
            "steps/is_terminal": encode_int64_feature([0, 0, 1]),
            "steps/reward": encode_float_feature([0.0, 0.0, 1.0]),
            "steps/language_instruction": encode_bytes_feature(
                [b"pick up the cup"] * 3
            ),
            "steps/observation/image": encode_bytes_feature(
                [b"\xff\xd8a", b"\xff\xd8b", b"\xff\xd8c"]
            ),
        }
    )
    summary = _summarize_payload(payload)
    assert summary["num_steps"] == 3
    assert summary["language_instruction"] == "pick up the cup"
    assert summary["has_terminal"] is True
    assert "observation/image" in summary["step_keys"]
    assert "is_terminal" in summary["step_keys"]
    assert summary["metadata"]["episode_metadata/file_path"] == "/droid/ep1.h5"
    assert summary["issues"] == []


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        (b"\x80", "Truncated protobuf varint"),
        (b"\x80" * 11 + b"\x01", "uint64 overflow"),
        (b"\x80" * 9 + b"\x02", "uint64 overflow"),
        (b"\x00", "Invalid protobuf field number"),
        (encode_tag(1, 6), "Unsupported protobuf wire type"),
        (
            encode_example(
                {"steps/reward": encode_len_delim(2, encode_len_delim(1, b"123"))}
            ),
            "Invalid packed FloatList byte length",
        ),
        (encode_tag(7, 3) + encode_tag(1, 0) + b"\x01", "Unterminated protobuf group"),
        (encode_tag(7, 3) + encode_tag(8, 4), "Mismatched protobuf end-group"),
        (
            encode_len_delim(
                1,
                encode_len_delim(
                    1,
                    encode_len_delim(1, b"\xff\xfe")
                    + encode_len_delim(2, encode_int64_feature([1])),
                ),
            ),
            "Invalid UTF-8 protobuf map key",
        ),
    ],
)
def test_malformed_protobuf_errors(payload, match):
    with pytest.raises(ValueError, match=match):
        _decode_tf_record_proto(payload)


def test_protobuf_unknown_group_skipped():
    group = encode_tag(7, 3) + encode_tag(1, 0) + encode_varint(123) + encode_tag(7, 4)
    payload = encode_example({"steps/reward": encode_float_feature([2.5])}) + group
    parsed = _decode_tf_record_proto(payload)
    assert parsed.features["steps/reward"] == pytest.approx([2.5])


def test_protobuf_map_entry_repeated_value_merges():
    merged_entry = (
        encode_len_delim(1, b"steps/x")
        + encode_len_delim(2, encode_int64_feature([1]))
        + encode_len_delim(2, encode_int64_feature([2]))
    )
    payload = encode_len_delim(1, encode_len_delim(1, merged_entry))
    assert _decode_tf_record_proto(payload).features["steps/x"] == [1, 2]


def test_summarize_metadata_nan_inf_is_valid_json():
    payload = encode_example(
        {
            "episode_metadata/stats": encode_float_feature(
                [1.0, float("nan"), float("inf"), float("-inf")]
            ),
            "steps/is_first": encode_int64_feature([1, 0]),
            "steps/is_last": encode_int64_feature([0, 1]),
        }
    )
    summary = _summarize_payload(payload)
    assert summary["num_steps"] == 2
    assert summary["has_terminal"] is False
    assert summary["issues"] == []
    assert summary["metadata"]["episode_metadata/stats"] == [
        1.0,
        None,
        None,
        None,
    ]


def test_summarize_rt1_natural_language_instruction_and_shape_mismatch():
    payload = encode_example(
        {
            "steps/is_first": encode_int64_feature([1, 0, 0]),
            "steps/observation/natural_language_instruction": encode_bytes_feature(
                [b"move apple to bowl"] * 3
            ),
            "steps/ragged_tokens": encode_int64_feature([1, 2, 3, 4, 5]),
        }
    )
    summary = _summarize_payload(payload)
    assert summary["num_steps"] == 3
    assert summary["language_instruction"] == "move apple to bowl"
    assert summary["has_terminal"] is False
    assert len(summary["issues"]) == 1
    assert "not divisible by num_steps=3" in summary["issues"][0]


def test_summarize_multidim_only_uses_gcd_with_issue():
    payload = encode_example(
        {
            "steps/action": encode_float_feature([0.0] * 14),
            "steps/observation/state": encode_float_feature([0.0] * 8),
        }
    )
    summary = _summarize_payload(payload)
    assert summary["num_steps"] == 2
    assert any("without standard scalar" in i for i in summary["issues"])


def test_sequence_example_context_steps_prefix_and_empty_instruction():
    payload = encode_sequence_example(
        context={"steps/is_terminal": encode_int64_feature([1])},
        feature_lists={
            "action": [encode_float_feature([0.1]), encode_float_feature([0.2])],
            "language_instruction": [
                encode_bytes_feature([]),
                encode_bytes_feature([b"go"]),
            ],
        },
    )
    summary = _summarize_payload(payload)
    assert summary["num_steps"] == 2
    assert summary["language_instruction"] == "go"
    assert summary["has_terminal"] is False
    assert "is_terminal" not in summary["step_keys"]
    assert summary["metadata"]["steps/is_terminal"] == 1
    assert summary["issues"] == []


def test_sequence_example_validates_nested_feature_and_conflicts():
    bad_payload = encode_sequence_example(
        context={}, feature_lists={"action": [b"\x80"]}
    )
    with pytest.raises(ValueError, match="Truncated protobuf varint"):
        _summarize_payload(bad_payload)

    conflict = encode_sequence_example(
        context={},
        feature_lists={
            "is_last": [encode_int64_feature([1])],
            "steps/is_last": [encode_int64_feature([0]), encode_int64_feature([1])],
        },
    )
    with pytest.raises(ValueError, match="Conflicting SequenceExample"):
        _summarize_payload(conflict)

    uneven = encode_sequence_example(
        context={},
        feature_lists={
            "is_first": [encode_int64_feature([1])],
            "action": [encode_float_feature([1.0]), encode_float_feature([2.0])],
        },
    )
    summary = _summarize_payload(uneven)
    assert summary["num_steps"] == 2
    assert any("Inconsistent SequenceExample" in i for i in summary["issues"])


def test_ragged_unicode_suffix_and_literal_flat_values_key():
    # Unicode superscript digit in suffix must not raise ValueError via int().
    unicode_payload = encode_example(
        {
            "steps/is_first": encode_int64_feature([1, 0]),
            "steps/a/ragged_row_lengths_²": encode_int64_feature([1, 2]),
        }
    )
    summary = _summarize_payload(unicode_payload)
    assert summary["num_steps"] == 2
    assert summary["issues"] == []

    # Feature literally named a/ragged_flat_values with its own ragged_row_lengths_0.
    literal_flat_payload = encode_example(
        {
            "steps/is_first": encode_int64_feature([1, 0]),
            "steps/a/ragged_flat_values": encode_int64_feature([10, 20, 30]),
            "steps/a/ragged_flat_values/ragged_row_lengths_0": encode_int64_feature(
                [1, 2]
            ),
        }
    )
    summary_flat = _summarize_payload(literal_flat_payload)
    assert summary_flat["num_steps"] == 2
    assert summary_flat["issues"] == []


def test_build_steps_preserves_recorded_validity_flags():
    ex_payload = encode_example(
        {
            "steps/is_first": encode_int64_feature([1, 0, 0]),
            "steps/is_last": encode_int64_feature([0, 0, 1]),
            "steps/is_action_valid": encode_int64_feature([0, 1, 1]),
            "steps/is_reward_valid": encode_int64_feature([0, 0, 1]),
        }
    )
    ex_steps = _build_steps(_decode_tf_record_proto(ex_payload), 3, None, True)
    assert [s["is_action_valid"] for s in ex_steps] == [False, True, True]
    assert [s["is_reward_valid"] for s in ex_steps] == [False, False, True]

    # Partial: only is_reward_valid recorded; is_action_valid falls back to not is_last
    partial_payload = encode_example(
        {
            "steps/is_first": encode_int64_feature([1, 0, 0]),
            "steps/is_last": encode_int64_feature([0, 0, 1]),
            "steps/is_reward_valid": encode_int64_feature([0, 0, 1]),
        }
    )
    partial_steps = _build_steps(
        _decode_tf_record_proto(partial_payload), 3, None, True
    )
    assert [s["is_action_valid"] for s in partial_steps] == [True, True, False]
    assert [s["is_reward_valid"] for s in partial_steps] == [False, False, True]

    # SequenceExample with recorded validity flags
    seq_payload = encode_sequence_example(
        context={},
        feature_lists={
            "is_last": [
                encode_int64_feature([0]),
                encode_int64_feature([1]),
            ],
            "is_action_valid": [
                encode_int64_feature([0]),
                encode_int64_feature([1]),
            ],
            "is_reward_valid": [
                encode_int64_feature([0]),
                encode_int64_feature([1]),
            ],
        },
    )
    seq_steps = _build_steps(_decode_tf_record_proto(seq_payload), 2, None, True)
    assert [s["is_action_valid"] for s in seq_steps] == [False, True]
    assert [s["is_reward_valid"] for s in seq_steps] == [False, True]


def test_summarize_oxe_language_table_int_codepoint_instruction():
    def _encode_codepoints(text: str, width: int = 64) -> list[int]:
        codes = [ord(ch) for ch in text]
        return codes + [0] * (width - len(codes))

    # Flat Example: zero-padded int64 codepoints repeated per step
    step_codes = _encode_codepoints("push the blue block", width=64)
    ex_payload = encode_example(
        {
            "steps/is_first": encode_int64_feature([1, 0, 0]),
            "steps/is_last": encode_int64_feature([0, 0, 1]),
            "steps/observation/instruction": encode_int64_feature(step_codes * 3),
        }
    )
    ex_summary = _summarize_payload(ex_payload)
    assert ex_summary["num_steps"] == 3
    assert ex_summary["language_instruction"] == "push the blue block"
    assert ex_summary["issues"] == []

    # SequenceExample: full int64 codepoint list per step
    seq_payload = encode_sequence_example(
        context={},
        feature_lists={
            "is_first": [encode_int64_feature([1]), encode_int64_feature([0])],
            "is_last": [encode_int64_feature([0]), encode_int64_feature([1])],
            "observation/instruction": [
                encode_int64_feature(_encode_codepoints("slide green star", width=32)),
                encode_int64_feature(_encode_codepoints("slide green star", width=32)),
            ],
        },
    )
    seq_summary = _summarize_payload(seq_payload)
    assert seq_summary["num_steps"] == 2
    assert seq_summary["language_instruction"] == "slide green star"
    assert seq_summary["issues"] == []


def test_ragged_inner_shape_and_zero_lengths():
    # Boxes of shape (4,) with row lengths [1, 2] -> 12 floats total
    boxes = [float(i) for i in range(12)]
    payload = encode_example(
        {
            "steps/is_first": encode_int64_feature([1, 0]),
            "steps/is_last": encode_int64_feature([0, 1]),
            "steps/boxes/ragged_flat_values": encode_float_feature(boxes),
            "steps/boxes/ragged_row_lengths_0": encode_int64_feature([1, 2]),
        }
    )
    summary = _summarize_payload(payload)
    assert summary["num_steps"] == 2
    assert summary["issues"] == []
    steps = _build_steps(_decode_tf_record_proto(payload), 2, ["boxes"], False)
    assert [s["boxes"] for s in steps] == [
        pytest.approx([0.0, 1.0, 2.0, 3.0]),
        pytest.approx([4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]),
    ]

    # All-zero row lengths with empty values -> valid [[], []]
    empty_ragged = encode_example(
        {
            "steps/is_first": encode_int64_feature([1, 0]),
            "steps/boxes/ragged_flat_values": encode_float_feature([]),
            "steps/boxes/ragged_row_lengths_0": encode_int64_feature([0, 0]),
        }
    )
    empty_summary = _summarize_payload(empty_ragged)
    assert empty_summary["issues"] == []
    empty_steps = _build_steps(
        _decode_tf_record_proto(empty_ragged), 2, ["boxes"], False
    )
    assert [s["boxes"] for s in empty_steps] == [[], []]

    # Non-zero row lengths with empty values -> invalid
    missing_vals = encode_example(
        {
            "steps/is_first": encode_int64_feature([1, 0]),
            "steps/boxes/ragged_flat_values": encode_float_feature([]),
            "steps/boxes/ragged_row_lengths_0": encode_int64_feature([1, 2]),
        }
    )
    missing_summary = _summarize_payload(missing_vals)
    assert any("Invalid ragged_row_lengths_0" in i for i in missing_summary["issues"])
    missing_steps = _build_steps(
        _decode_tf_record_proto(missing_vals), 2, ["boxes"], False
    )
    assert [s["boxes"] for s in missing_steps] == [None, None]


def test_summarize_caps_large_binary_metadata_and_flags_zero_steps():
    small_bin = b"\xff\xd8\xff\xe0" + b"\xab" * 100
    large_bin = b"\xff\xd8\xff\xe0" + b"\xcd" * 10_000
    payload = encode_example(
        {
            "episode_metadata/thumb": encode_bytes_feature([small_bin]),
            "episode_metadata/goal_image": encode_bytes_feature([large_bin]),
            "steps/is_first": encode_int64_feature([1, 0]),
            "steps/is_last": encode_int64_feature([0, 1]),
        }
    )
    summary = _summarize_payload(payload)
    assert summary["num_steps"] == 2
    assert summary["issues"] == []
    meta = summary["metadata"]
    assert "__base64__" in meta["episode_metadata/thumb"]
    assert meta["episode_metadata/goal_image"] == {"__bytes__": len(large_bin)}
    assert len(meta["episode_metadata/thumb"]["__base64__"]) < 1000

    # Non-RLDS image TFRecord with no step features -> num_steps=0 + issue
    non_rlds = encode_example(
        {
            "image/encoded": encode_bytes_feature([large_bin]),
            "image/label": encode_int64_feature([42]),
        }
    )
    non_rlds_summary = _summarize_payload(non_rlds)
    assert non_rlds_summary["num_steps"] == 0
    assert any("no step features" in i for i in non_rlds_summary["issues"])
    non_rlds_meta = non_rlds_summary["metadata"]
    assert non_rlds_meta["image/encoded"] == {"__bytes__": len(large_bin)}


def test_ragged_flat_values_excluded_from_step_keys_and_aligned():
    payload = encode_example(
        {
            "steps/is_first": encode_int64_feature([1, 0]),
            "steps/is_last": encode_int64_feature([0, 1]),
            "steps/tok/ragged_flat_values": encode_int64_feature([10, 20, 30, 40]),
            "steps/tok/ragged_row_lengths_0": encode_int64_feature([1, 3]),
        }
    )
    summary = _summarize_payload(payload)
    assert summary["issues"] == []
    assert "tok" in summary["step_keys"]
    assert "tok/ragged_flat_values" not in summary["step_keys"]

    parsed = _decode_tf_record_proto(payload)
    assert [s["tok"] for s in _build_steps(parsed, 2, ["tok"], False)] == [
        [10],
        [20, 30, 40],
    ]
    # Defense in depth: direct projection of the physical key stays ragged-aligned.
    assert [
        s["tok/ragged_flat_values"]
        for s in _build_steps(parsed, 2, ["tok/ragged_flat_values"], False)
    ] == [[10], [20, 30, 40]]


def test_codepoints_sanitize_surrogates_and_out_of_range():
    payload = encode_example(
        {
            "steps/is_first": encode_int64_feature([1]),
            "steps/is_last": encode_int64_feature([1]),
            "steps/observation/instruction": encode_int64_feature(
                [0xD800, 0xDFFF, ord("x"), 0x110000, -5, 0]
            ),
        }
    )
    summary = _summarize_payload(payload)
    assert summary["language_instruction"] == "\ufffd\ufffdx\ufffd\ufffd"
    summary["language_instruction"].encode("utf-8")


@pytest.mark.parametrize(
    "bad_lengths",
    [
        encode_float_feature([0.5, 1.5]),
        encode_float_feature([float("inf"), 1.0]),
        encode_bytes_feature([b"1", b"2"]),
    ],
)
def test_ragged_row_lengths_rejects_non_int(bad_lengths):
    payload = encode_example(
        {
            "steps/is_first": encode_int64_feature([1, 0]),
            "steps/is_last": encode_int64_feature([0, 1]),
            "steps/tok/ragged_flat_values": encode_int64_feature([10, 20, 30]),
            "steps/tok/ragged_row_lengths_0": bad_lengths,
        }
    )
    with pytest.raises(ValueError, match="Expected integer ragged_row_lengths_0"):
        _summarize_payload(payload)
    parsed = _decode_tf_record_proto(payload)
    with pytest.raises(ValueError, match="Expected integer ragged_row_lengths_0"):
        _build_steps(parsed, 2, ["tok"], False)
