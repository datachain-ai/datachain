import json
import math
import os
import struct
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import datachain as dc
from datachain.lib.mcap import McapFile, McapMessage
from datachain.lib.mcap_ros2 import (
    Ros2CdrDecoderFactory,
    RosDiagnosticArray,
    RosDiagnosticStatus,
    RosImage,
    RosImu,
    RosJointState,
    RosKeyValue,
    _CdrReader,
    _normalize_schema_name,
    extract_ros2_header,
    serialize_decoded_json,
)
from tests import ros2_cdr
from tests.ros2_cdr import (
    BGR_PADDED_PIXELS,
    CDR_BE,
    CDR_LE,
    PL_CDR_BE,
    PL_CDR_LE,
    CdrWriter,
    bgr_padded_data,
    with_encapsulation,
)

ALL_KINDS = [CDR_LE, CDR_BE]


def schema(name: str, encoding: str = "ros2msg", data: bytes = b"", sid: int = 1):
    return SimpleNamespace(name=name, encoding=encoding, data=data, id=sid)


def decode(schema_name: str, data: bytes):
    decoder = Ros2CdrDecoderFactory().decoder_for("cdr", schema(schema_name))
    assert decoder is not None
    return decoder(data)


def message(
    schema_name: str,
    data: bytes,
    encoding: str = "cdr",
    topic="/t",
    schema_encoding: str = "ros2msg",
):
    return McapMessage(
        topic=topic,
        log_time=1,
        publish_time=1,
        data=data,
        message_encoding=encoding,
        schema_name=schema_name,
        schema_encoding=schema_encoding,
    )


def reloaded(msg: McapMessage) -> McapMessage:
    return McapMessage(**msg.model_dump())


def test_cdr_reader_aligns_relative_to_payload_start():
    # Header (sec, nanosec, "a\0") ends at 18; names count at 20; "j\0" ends
    # at 30; position count at 32; float64 at 36, 8-aligned relative to 4.
    data = (
        b"\x00\x01\x00\x00"
        + struct.pack("<iI", 10, 20)
        + struct.pack("<I", 2)
        + b"a\x00\x00\x00"
        + struct.pack("<I", 1)
        + struct.pack("<I", 2)
        + b"j\x00\x00\x00"
        + struct.pack("<I", 1)
        + struct.pack("<d", 1.5)
        + struct.pack("<II", 0, 0)
    )
    assert decode("sensor_msgs/msg/JointState", data) == {
        "header": {"stamp": {"sec": 10, "nanosec": 20}, "frame_id": "a"},
        "name": ["j"],
        "position": [1.5],
        "velocity": [],
        "effort": [],
    }


@pytest.mark.parametrize("kind", ALL_KINDS)
@pytest.mark.parametrize(
    "name", ["sensor_msgs/msg/JointState", "sensor_msgs/JointState"]
)
def test_decode_joint_state(kind, name):
    data = ros2_cdr.joint_state(
        sec=-3,
        nanosec=999_999_999,
        frame_id="odd",
        name=["shoulder", "e"],
        position=[0.5, -1.25],
        velocity=[],
        effort=[3.0, 4.0],
        kind=kind,
        pad=0xAB,
    )
    assert decode(name, data) == {
        "header": {"stamp": {"sec": -3, "nanosec": 999_999_999}, "frame_id": "odd"},
        "name": ["shoulder", "e"],
        "position": [0.5, -1.25],
        "velocity": [],
        "effort": [3.0, 4.0],
    }


@pytest.mark.parametrize("frame_id", ["", "a", "ab", "abc", "abcd", "abcdefg"])
@pytest.mark.parametrize("kind", [CDR_LE, CDR_BE])
def test_decode_joint_state_string_lengths_force_each_padding(frame_id, kind):
    data = ros2_cdr.joint_state(frame_id=frame_id, name=[frame_id], kind=kind)
    decoded = decode("sensor_msgs/msg/JointState", data)
    assert decoded["header"]["frame_id"] == frame_id
    assert decoded["name"] == [frame_id]
    assert decoded["position"] == [0.5, -1.25]
    assert decoded["velocity"] == [1.0, 2.0]


def test_decode_joint_state_all_empty_sequences_without_trailing_padding():
    data = ros2_cdr.joint_state(
        frame_id="", name=[], position=[], velocity=[], effort=[]
    )
    assert len(data) == 36
    decoded = decode("sensor_msgs/JointState", data)
    assert decoded["name"] == decoded["position"] == decoded["effort"] == []


@pytest.mark.parametrize("kind", ALL_KINDS)
@pytest.mark.parametrize("name", ["sensor_msgs/msg/Imu", "sensor_msgs/Imu"])
@pytest.mark.parametrize("frame_id", ["imu", "imu_link"])
def test_decode_imu(kind, name, frame_id):
    data = ros2_cdr.imu(frame_id=frame_id, kind=kind, pad=0xFF)
    decoded = decode(name, data)
    assert decoded["header"] == {
        "stamp": {"sec": 3, "nanosec": 4},
        "frame_id": frame_id,
    }
    assert decoded["orientation"] == {"x": 0.0, "y": 0.0, "z": 0.7071, "w": 0.7071}
    assert decoded["orientation_covariance"] == [0.01 * i for i in range(9)]
    assert decoded["angular_velocity"] == {"x": 0.1, "y": 0.2, "z": 0.3}
    assert decoded["angular_velocity_covariance"] == [0.02 * i for i in range(9)]
    assert decoded["linear_acceleration"] == {"x": 0.0, "y": 0.0, "z": 9.81}
    assert decoded["linear_acceleration_covariance"] == [0.03 * i for i in range(9)]


@pytest.mark.parametrize("kind", ALL_KINDS)
@pytest.mark.parametrize("name", ["sensor_msgs/msg/Image", "sensor_msgs/Image"])
def test_decode_image(kind, name):
    pixels = bgr_padded_data()
    data = ros2_cdr.image(2, 3, "bgr8", 12, pixels, kind=kind)
    assert decode(name, data) == {
        "header": {"stamp": {"sec": 5, "nanosec": 6}, "frame_id": "camera"},
        "height": 2,
        "width": 3,
        "encoding": "bgr8",
        "is_bigendian": 0,
        "step": 12,
        "data": pixels,
    }


@pytest.mark.parametrize("kind", ALL_KINDS)
@pytest.mark.parametrize(
    "name", ["diagnostic_msgs/msg/DiagnosticArray", "diagnostic_msgs/DiagnosticArray"]
)
def test_decode_diagnostic_array(kind, name):
    assert decode(name, ros2_cdr.diagnostic_array(kind=kind, pad=0x55)) == {
        "header": {"stamp": {"sec": 7, "nanosec": 8}, "frame_id": ""},
        "status": [
            {
                "level": 0,
                "name": "motor",
                "message": "ok",
                "hardware_id": "hw-1",
                "values": [
                    {"key": "temp", "value": "41.5"},
                    {"key": "rpm", "value": "1200"},
                ],
            },
            {
                "level": 2,
                "name": "battery",
                "message": "low voltage",
                "hardware_id": "",
                "values": [],
            },
        ],
    }


def test_decode_empty_diagnostic_array():
    data = ros2_cdr.diagnostic_array(statuses=())
    decoded = decode("diagnostic_msgs/msg/DiagnosticArray", data)
    assert decoded["status"] == []


@pytest.mark.parametrize("kind", [CDR_LE, CDR_BE])
def test_decode_diagnostic_status(kind):
    data = ros2_cdr.diagnostic_status(kind=kind)
    assert decode("diagnostic_msgs/DiagnosticStatus", data) == {
        "level": 0,
        "name": "motor",
        "message": "ok",
        "hardware_id": "hw-1",
        "values": [
            {"key": "temp", "value": "41.5"},
            {"key": "rpm", "value": "1200"},
        ],
    }


def test_decode_utf8_strings():
    data = ros2_cdr.joint_state(frame_id="Kamera-Öl", name=["肘"])
    decoded = decode("sensor_msgs/msg/JointState", data)
    assert (decoded["header"]["frame_id"], decoded["name"]) == ("Kamera-Öl", ["肘"])


def test_decode_string_with_zero_length():
    w = CdrWriter()
    w.int32(0)
    w.uint32(0)
    w.uint32(0)  # frame_id length 0, no NUL
    w.uint32(0)
    w.uint32(0)
    w.uint32(0)
    w.uint32(0)
    decoded = decode("sensor_msgs/msg/JointState", w.getvalue())
    assert decoded["header"]["frame_id"] == ""


SENSOR_CASES = [
    ("sensor_msgs/msg/JointState", ros2_cdr.joint_state()),
    ("sensor_msgs/msg/Imu", ros2_cdr.imu()),
    ("sensor_msgs/msg/Image", ros2_cdr.image(1, 1, "mono8", 1, b"\x01")),
    ("diagnostic_msgs/msg/DiagnosticArray", ros2_cdr.diagnostic_array()),
]


@pytest.mark.parametrize("name,data", SENSOR_CASES)
def test_every_truncation_raises_value_error(name, data):
    decode(name, data)
    for n in range(len(data)):
        with pytest.raises(ValueError):
            decode(name, data[:n])


@pytest.mark.parametrize("header", [b"\x01\x01\x00\x00", b"\x00\x06\x00\x00"])
def test_unsupported_encapsulation_kind_raises(header):
    with pytest.raises(ValueError, match="encapsulation"):
        decode("sensor_msgs/msg/JointState", header + ros2_cdr.joint_state()[4:])


@pytest.mark.parametrize("data", [b"", b"\x00", b"\x00\x01\x00"])
def test_buffer_shorter_than_encapsulation_header_raises(data):
    with pytest.raises(ValueError, match="header"):
        decode("sensor_msgs/msg/JointState", data)


def test_string_without_nul_terminator_raises():
    w = CdrWriter()
    w.int32(0)
    w.uint32(0)
    w.uint32(2)
    w.buf += b"ab"
    with pytest.raises(ValueError, match="NUL"):
        decode("sensor_msgs/msg/JointState", w.getvalue())


def test_huge_sequence_length_raises_without_allocating():
    w = CdrWriter()
    w.header(0, 0, "")
    w.uint32(0xFFFFFFFF)
    with pytest.raises(ValueError, match="sequence length"):
        decode("sensor_msgs/msg/JointState", w.getvalue())


def test_sequence_length_requires_minimum_bytes_per_element():
    w = CdrWriter()
    w.uint32(3)
    w.buf += bytes(12)
    assert _CdrReader(w.getvalue()).sequence_length(4) == 3
    with pytest.raises(ValueError, match="sequence length 3 exceeds"):
        _CdrReader(w.getvalue()).sequence_length(5)


def _joint_names(w: CdrWriter) -> None:
    w.header(0, 0, "a")


def _joint_positions(w: CdrWriter) -> None:
    w.header(0, 0, "a")
    w.string_seq([])


def _status_values(w: CdrWriter) -> None:
    w.uint8(0)
    for _ in range(3):
        w.string("")


@pytest.mark.parametrize(
    "name,prefix,element_size",
    [
        ("sensor_msgs/msg/JointState", _joint_names, 4),
        ("sensor_msgs/msg/JointState", _joint_positions, 8),
        ("diagnostic_msgs/msg/DiagnosticStatus", _status_values, 8),
        ("diagnostic_msgs/msg/DiagnosticArray", _joint_names, 17),
    ],
)
def test_impossible_sequence_count_fails_before_reading_elements(
    name, prefix, element_size
):
    w = CdrWriter()
    prefix(w)
    w.uint32(2)
    w.buf += bytes(2 * element_size - 1)
    with pytest.raises(ValueError, match="sequence length 2 exceeds"):
        decode(name, w.getvalue())


def test_invalid_utf8_string_raises_value_error():
    w = CdrWriter()
    w.int32(0)
    w.uint32(0)
    w.uint32(3)
    w.buf += b"\xff\xfe\x00"
    with pytest.raises(ValueError):
        decode("sensor_msgs/msg/JointState", w.getvalue())


def test_cdr_reader_accepts_memoryview():
    reader = _CdrReader(memoryview(ros2_cdr.joint_state()))
    assert reader.int32() == 1


@pytest.mark.parametrize(
    "name",
    [
        " sensor_msgs/msg/JointState ",
        "\tsensor_msgs/JointState\n",
        "sensor_msgs/msg/JointState ",
    ],
)
def test_schema_names_are_stripped(name):
    assert _normalize_schema_name(name) == "sensor_msgs/msg/JointState"
    assert decode(name, ros2_cdr.joint_state())["name"] == ["j1", "j2"]


def _fake_mcap_ros2(monkeypatch, factory_cls) -> None:
    module = types.ModuleType("mcap_ros2.decoder")
    module.DecoderFactory = factory_cls  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mcap_ros2", types.ModuleType("mcap_ros2"))
    monkeypatch.setitem(sys.modules, "mcap_ros2.decoder", module)


def _no_mcap_ros2(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "mcap_ros2", None)
    monkeypatch.setitem(sys.modules, "mcap_ros2.decoder", None)


def test_fallback_decoder_accepts_schema_without_data(monkeypatch):
    seen = []

    class Factory:
        def decoder_for(self, message_encoding, schema):
            seen.append(schema.data)
            return lambda data: {"ok": True}

    _fake_mcap_ros2(monkeypatch, Factory)
    decoder = Ros2CdrDecoderFactory().decoder_for(
        "cdr", schema("pkg/msg/Custom", data=None)
    )
    assert decoder is not None
    assert decoder(b"\x00\x01\x00\x00") == {"ok": True}
    assert seen == [None]


def test_factory_ignores_non_cdr_and_missing_schema():
    factory = Ros2CdrDecoderFactory()
    assert factory.decoder_for("json", schema("sensor_msgs/msg/Imu")) is None
    assert factory.decoder_for("cdr", None) is None


def test_factory_without_mcap_ros2_returns_none_for_unknown_schema(monkeypatch):
    _no_mcap_ros2(monkeypatch)
    factory = Ros2CdrDecoderFactory()
    assert factory.decoder_for("cdr", schema("nav_msgs/msg/Odometry")) is None
    assert factory.decoder_for("cdr", schema("sensor_msgs/msg/Imu")) is not None


def test_factory_delegates_unknown_schemas_to_mcap_ros2(monkeypatch):
    calls = []

    class FakeFactory:
        def decoder_for(self, message_encoding, schema):
            calls.append((message_encoding, schema.name))
            return bytes.upper

    _fake_mcap_ros2(monkeypatch, FakeFactory)
    factory = Ros2CdrDecoderFactory()
    odom = factory.decoder_for("cdr", schema("nav_msgs/msg/Odometry"))
    assert odom is not None
    assert odom(b"\x00\x01\x00\x00ab") == b"\x00\x01\x00\x00AB"
    assert factory.decoder_for("cdr", schema("nav_msgs/msg/Odometry")) is odom
    imu = factory.decoder_for("cdr", schema("sensor_msgs/Imu"))
    assert imu is not None
    assert imu(ros2_cdr.imu())["header"]["frame_id"] == "imu_link"
    assert factory.decoder_for("json", schema("nav_msgs/msg/Odometry")) is None
    assert calls == [("cdr", "nav_msgs/msg/Odometry")]


def ros2_obj(**fields):
    cls = type("Ros2Msg", (), {"__slots__": tuple(fields), "_type": "x/msg/Y"})
    obj = cls()
    for k, v in fields.items():
        setattr(obj, k, v)
    return obj


def test_extract_header_from_dict_and_object():
    decoded = decode("sensor_msgs/msg/Imu", ros2_cdr.imu())
    assert extract_ros2_header(decoded) == (3_000_000_004, "imu_link")
    obj = ros2_obj(
        header=ros2_obj(stamp=ros2_obj(sec=2, nanosec=5), frame_id="map"),
        data=b"x",
    )
    assert extract_ros2_header(obj) == (2_000_000_005, "map")


@pytest.mark.parametrize(
    "decoded",
    [
        None,
        b"raw",
        "text",
        42,
        {},
        {"header": None},
        {"level": 1},
        SimpleNamespace(),
        [1, 2],
    ],
)
def test_extract_header_without_header(decoded):
    assert extract_ros2_header(decoded) == (None, "")


@pytest.mark.parametrize(
    "sec,nanosec,expected",
    [
        (0, 0, (0, "f")),
        (0, 999_999_999, (999_999_999, "f")),
        (1, 0, (1_000_000_000, "f")),
        (-(1 << 31), 0, (-(1 << 31) * 1_000_000_000, "f")),
        (
            (1 << 31) - 1,
            999_999_999,
            (((1 << 31) - 1) * 1_000_000_000 + 999_999_999, "f"),
        ),
        (-3, 500, (-3 * 1_000_000_000 + 500, "f")),
        (0, 1_000_000_000, (None, "")),
        (0, -1, (None, "")),
        (1 << 31, 0, (None, "")),
        (-(1 << 31) - 1, 0, (None, "")),
        (10**30, 0, (None, "")),
    ],
)
def test_extract_header_validates_time_bounds(sec, nanosec, expected):
    decoded = {"header": {"stamp": {"sec": sec, "nanosec": nanosec}, "frame_id": "f"}}
    assert extract_ros2_header(decoded) == expected


def test_extract_header_with_partial_or_malformed_header():
    assert extract_ros2_header({"header": {"frame_id": "f"}}) == (None, "f")
    bad_stamp = {"header": {"stamp": {"sec": "1", "nanosec": 2}, "frame_id": 3}}
    assert extract_ros2_header(bad_stamp) == (None, "")
    bool_stamp = {"header": {"stamp": {"sec": True, "nanosec": 0}}}
    assert extract_ros2_header(bool_stamp) == (None, "")


def test_extract_header_respects_protobuf_field_presence():
    pytest.importorskip("google.protobuf")
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
    from google.protobuf.descriptor import FieldDescriptor

    fdp = descriptor_pb2.FileDescriptorProto(
        name="ros_header.proto", package="test_ros_pb", syntax="proto3"
    )
    stamp_desc = fdp.message_type.add(name="Stamp")
    stamp_desc.field.add(
        name="sec",
        number=1,
        type=FieldDescriptor.TYPE_INT32,
        label=FieldDescriptor.LABEL_OPTIONAL,
    )
    stamp_desc.field.add(
        name="nanosec",
        number=2,
        type=FieldDescriptor.TYPE_UINT32,
        label=FieldDescriptor.LABEL_OPTIONAL,
    )
    header_desc = fdp.message_type.add(name="Header")
    header_desc.field.add(
        name="stamp",
        number=1,
        type=FieldDescriptor.TYPE_MESSAGE,
        type_name=".test_ros_pb.Stamp",
        label=FieldDescriptor.LABEL_OPTIONAL,
    )
    header_desc.field.add(
        name="frame_id",
        number=2,
        type=FieldDescriptor.TYPE_STRING,
        label=FieldDescriptor.LABEL_OPTIONAL,
    )
    env_desc = fdp.message_type.add(name="Envelope")
    env_desc.field.add(
        name="header",
        number=1,
        type=FieldDescriptor.TYPE_MESSAGE,
        type_name=".test_ros_pb.Header",
        label=FieldDescriptor.LABEL_OPTIONAL,
    )

    pool = descriptor_pool.DescriptorPool()
    pool.Add(fdp)
    stamp_cls = message_factory.GetMessageClass(
        pool.FindMessageTypeByName("test_ros_pb.Stamp")
    )
    header_cls = message_factory.GetMessageClass(
        pool.FindMessageTypeByName("test_ros_pb.Header")
    )
    envelope_cls = message_factory.GetMessageClass(
        pool.FindMessageTypeByName("test_ros_pb.Envelope")
    )

    # 1. Absent header -> (None, "")
    assert extract_ros2_header(envelope_cls()) == (None, "")

    # 2. Present header, absent stamp -> (None, frame_id)
    assert extract_ros2_header(envelope_cls(header=header_cls(frame_id="cam"))) == (
        None,
        "cam",
    )

    # 3. Explicit epoch-zero stamp -> (0, frame_id)
    explicit_zero = envelope_cls(
        header=header_cls(stamp=stamp_cls(sec=0, nanosec=0), frame_id="cam")
    )
    assert extract_ros2_header(explicit_zero) == (0, "cam")

    explicit_zero_parent = envelope_cls()
    explicit_zero_parent.header.frame_id = "cam"
    explicit_zero_parent.header.stamp.SetInParent()
    assert extract_ros2_header(explicit_zero_parent) == (0, "cam")

    # 4. Non-zero stamp -> exact nanoseconds
    nonzero = envelope_cls(
        header=header_cls(stamp=stamp_cls(sec=12, nanosec=345), frame_id="cam")
    )
    assert extract_ros2_header(nonzero) == (12_000_000_345, "cam")


def test_serialize_decoded_json_omits_byte_buffers():
    decoded = decode("sensor_msgs/msg/Image", ros2_cdr.image(1, 1, "mono8", 1, b"\x07"))
    out = serialize_decoded_json(decoded)
    assert " " not in out
    parsed = json.loads(out)
    assert "data" not in parsed
    assert parsed["encoding"] == "mono8"
    assert parsed["header"]["stamp"] == {"sec": 5, "nanosec": 6}


def test_serialize_decoded_json_of_objects_and_nested_values():
    obj = ros2_obj(
        header=ros2_obj(stamp=ros2_obj(sec=1, nanosec=2), frame_id="f"),
        values=[ros2_obj(key="k", value="v")],
        blobs=[b"a", 1],
        arr=np.array([1.5, 2.5]),
        n=np.int64(3),
        bad=float("nan"),
    )
    assert json.loads(serialize_decoded_json(obj)) == {
        "header": {"stamp": {"sec": 1, "nanosec": 2}, "frame_id": "f"},
        "values": [{"key": "k", "value": "v"}],
        "blobs": [None, 1],
        "arr": [1.5, 2.5],
        "n": 3,
        "bad": None,
    }


@pytest.mark.parametrize(
    "decoded",
    [None, b"raw", bytearray(b"x"), memoryview(b"x"), "s", 1, 1.5, True, object()],
)
def test_serialize_decoded_json_of_unstructured_values(decoded):
    assert serialize_decoded_json(decoded) == ""


def test_serialize_decoded_json_of_plain_objects():
    obj = SimpleNamespace(header=SimpleNamespace(frame_id="f"), _private=1)
    assert serialize_decoded_json(obj) == '{"header":{"frame_id":"f"}}'


def test_serialize_decoded_json_of_unserializable_nested_value():
    assert serialize_decoded_json({"x": object()}) == ""


def image_model(encoding, height, width, step, data) -> RosImage:
    return RosImage(height=height, width=width, encoding=encoding, step=step, data=data)


def test_to_rgb_bgr8_with_row_padding():
    img = image_model("bgr8", 2, 3, 12, bgr_padded_data())
    rgb = img.to_rgb()
    assert rgb.shape == (2, 3, 3)
    assert rgb.dtype == np.uint8
    assert rgb.tolist() == [[list(p) for p in row] for row in BGR_PADDED_PIXELS]
    assert 0xEE not in rgb


def test_to_rgb_rgb8_with_row_padding():
    data = bytes([1, 2, 3, 4, 5, 6, 99, 99, 7, 8, 9, 10, 11, 12, 99, 99])
    rgb = image_model("rgb8", 2, 2, 8, data).to_rgb()
    assert rgb.tolist() == [
        [[1, 2, 3], [4, 5, 6]],
        [[7, 8, 9], [10, 11, 12]],
    ]


def test_to_rgb_bgra8_drops_alpha_and_swaps():
    data = bytes([30, 20, 10, 255, 60, 50, 40, 128, 99, 99])
    rgb = image_model("bgra8", 1, 2, 10, data).to_rgb()
    assert rgb.tolist() == [[[10, 20, 30], [40, 50, 60]]]


def test_to_rgb_rgba8_drops_alpha():
    data = bytes([10, 20, 30, 255, 40, 50, 60, 128, 99, 99, 99, 99])
    data += bytes([1, 2, 3, 0, 4, 5, 6, 0, 99, 99, 99, 99])
    rgb = image_model("rgba8", 2, 2, 12, data).to_rgb()
    assert rgb.tolist() == [
        [[10, 20, 30], [40, 50, 60]],
        [[1, 2, 3], [4, 5, 6]],
    ]


@pytest.mark.parametrize("encoding", ["mono8", "8UC1"])
def test_to_rgb_mono8_with_row_padding(encoding):
    data = bytes([0, 128, 255, 77, 10, 20, 30, 77])
    rgb = image_model(encoding, 2, 3, 4, data).to_rgb()
    assert rgb.shape == (2, 3, 3)
    assert rgb.tolist() == [
        [[0, 0, 0], [128, 128, 128], [255, 255, 255]],
        [[10, 10, 10], [20, 20, 20], [30, 30, 30]],
    ]


def test_to_rgb_returns_writable_copy():
    img = image_model("rgb8", 1, 1, 3, b"\x01\x02\x03")
    rgb = img.to_rgb()
    rgb[0, 0, 0] = 9
    assert img.data == b"\x01\x02\x03"


@pytest.mark.parametrize(
    "encoding,height,width,step,data,match",
    [
        ("bgr8", 2, 3, 12, bgr_padded_data()[:-1], "data has 23 bytes"),
        ("bgr8", 2, 3, 12, bgr_padded_data() + b"\x00", "data has 25 bytes"),
        ("mono8", 1, 1, 1, b"\x01\x02", "data has 2 bytes"),
        ("8UC3", 1, 1, 3, b"\x00" * 3, "unspecified channel order"),
        ("bgr8", 2, 3, 8, b"\x00" * 16, "step 8"),
        ("rgba8", 1, 2, 7, b"\x00" * 8, "step 7"),
        ("rgb8", 0, 3, 9, b"", "invalid image size"),
        ("rgb8", 1, 0, 0, b"", "invalid image size"),
        ("rgb8", -1, 1, 3, b"\x00" * 3, "invalid image size"),
        ("16UC1", 1, 1, 2, b"\x00\x00", "unsupported image encoding"),
        ("", 1, 1, 3, b"\x00" * 3, "unsupported image encoding"),
        ("BGR8", 1, 1, 3, b"\x00" * 3, "unsupported image encoding"),
    ],
)
def test_to_rgb_errors(encoding, height, width, step, data, match):
    with pytest.raises(ValueError, match=match):
        image_model(encoding, height, width, step, data).to_rgb()


def test_message_to_joint_state():
    msg = message(
        "sensor_msgs/JointState",
        ros2_cdr.joint_state(sec=1, nanosec=2, frame_id="base", kind=CDR_BE),
    )
    assert msg.to_joint_state() == RosJointState(
        header_stamp_ns=1_000_000_002,
        frame_id="base",
        name=["j1", "j2"],
        position=[0.5, -1.25],
        velocity=[1.0, 2.0],
        effort=[],
    )


def test_message_to_imu():
    msg = message("sensor_msgs/msg/Imu", ros2_cdr.imu())
    assert msg.to_imu() == RosImu(
        header_stamp_ns=3_000_000_004,
        frame_id="imu_link",
        orientation_xyzw=[0.0, 0.0, 0.7071, 0.7071],
        orientation_covariance=list(ros2_cdr.ORIENTATION_COVARIANCE),
        angular_velocity=[0.1, 0.2, 0.3],
        angular_velocity_covariance=list(ros2_cdr.ANGULAR_VELOCITY_COVARIANCE),
        linear_acceleration=[0.0, 0.0, 9.81],
        linear_acceleration_covariance=list(ros2_cdr.LINEAR_ACCELERATION_COVARIANCE),
    )


def test_message_to_image():
    data = bgr_padded_data()
    msg = message("sensor_msgs/msg/Image", ros2_cdr.image(2, 3, "bgr8", 12, data))
    img = msg.to_image()
    assert img == RosImage(
        topic="/t",
        log_time=1,
        header_stamp_ns=5_000_000_006,
        frame_id="camera",
        height=2,
        width=3,
        encoding="bgr8",
        step=12,
        is_bigendian=0,
        data=data,
    )
    assert img.data_len == len(data)
    assert img.data == data
    assert img.to_rgb()[0, 0].tolist() == [255, 0, 0]


def test_ros_image_does_not_persist_raw_pixel_data():
    assert "data" not in RosImage.model_fields
    assert "data_len" in RosImage.model_fields
    data = bgr_padded_data()
    img = image_model("bgr8", 2, 3, 12, data)
    dumped = img.model_dump()
    assert "data" not in dumped
    assert dumped["data_len"] == len(data)
    reloaded_img = RosImage(**dumped)
    assert reloaded_img == img
    assert reloaded_img.data == b""
    assert reloaded_img.data_len == len(data)
    with pytest.raises(ValueError, match="image pixel data is not loaded"):
        reloaded_img.to_rgb()


def test_message_to_diagnostics():
    msg = message("diagnostic_msgs/msg/DiagnosticArray", ros2_cdr.diagnostic_array())
    assert msg.to_diagnostics() == RosDiagnosticArray(
        header_stamp_ns=7_000_000_008,
        frame_id="",
        statuses=[
            RosDiagnosticStatus(
                header_stamp_ns=7_000_000_008,
                level=0,
                name="motor",
                message="ok",
                hardware_id="hw-1",
                values=[
                    RosKeyValue(key="temp", value="41.5"),
                    RosKeyValue(key="rpm", value="1200"),
                ],
            ),
            RosDiagnosticStatus(
                header_stamp_ns=7_000_000_008,
                level=2,
                name="battery",
                message="low voltage",
                values=[],
            ),
        ],
    )


@pytest.mark.parametrize(
    "convert,schema_name",
    [
        ("to_joint_state", "sensor_msgs/msg/Imu"),
        ("to_imu", "sensor_msgs/msg/JointState"),
        ("to_image", "sensor_msgs/msg/CompressedImage"),
        ("to_diagnostics", "diagnostic_msgs/msg/DiagnosticStatus"),
        ("to_joint_state", ""),
    ],
)
def test_message_conversion_rejects_wrong_schema(convert, schema_name):
    msg = message(schema_name, ros2_cdr.imu())
    with pytest.raises(ValueError, match="expected a CDR"):
        getattr(msg, convert)()


def test_message_conversion_rejects_non_cdr_encoding():
    msg = message("sensor_msgs/msg/Imu", ros2_cdr.imu(), encoding="json")
    with pytest.raises(ValueError, match="expected a CDR"):
        msg.to_imu()


def test_message_conversion_of_malformed_data_raises_value_error():
    msg = message("sensor_msgs/msg/Imu", ros2_cdr.imu()[:-1], topic="/imu")
    with pytest.raises(ValueError, match="cannot decode '/imu' message"):
        msg.to_imu()
    assert msg.decoded is None


def test_decode_ros2_decodes_cdr_data_without_mutating():
    msg = message("sensor_msgs/msg/JointState", ros2_cdr.joint_state())
    before = msg.model_dump()
    decoded = msg.decode_ros2()
    assert decoded["name"] == ["j1", "j2"]
    assert msg.model_dump() == before
    assert msg.decoded is None


def test_decode_ros2_ignores_non_bundled_cached_decode():
    msg = message("sensor_msgs/msg/JointState", ros2_cdr.joint_state())
    msg._decoded = b"RAW"
    decoded = msg.decode_ros2()
    assert decoded["name"] == ["j1", "j2"]
    assert msg.decoded == b"RAW"
    assert msg.frame_id == ""


def test_decode_ros2_falls_back_to_decoded_json():
    msg = message("pkg/msg/Custom", b"\x00\x01\x00\x00")
    msg.decoded_json = '{"a":1}'
    assert msg.decode_ros2() == {"a": 1}


def test_decode_ros2_without_decoder_raises():
    with pytest.raises(ValueError, match="no ROS 2 CDR decoder"):
        message("pkg/msg/Custom", b"\x00\x01\x00\x00").decode_ros2()
    with pytest.raises(ValueError, match="no ROS 2 CDR decoder"):
        message("", b"{}", encoding="json").decode_ros2()


def test_decoded_is_parsed_from_decoded_json_and_cached():
    msg = message("x", b"", encoding="json")
    assert msg.decoded is None
    msg = message("x", b"", encoding="json")
    msg.decoded_json = '{"header":{"frame_id":"f"}}'
    first = msg.decoded
    assert first == {"header": {"frame_id": "f"}}
    assert msg.decoded is first


def test_new_message_fields_default_to_empty():
    msg = message("sensor_msgs/msg/Imu", ros2_cdr.imu())
    assert (msg.decoded_json, msg.header_stamp_ns, msg.frame_id) == ("", None, "")


def test_message_equality_ignores_transient_decoder_state():
    msg1 = decoded_message("sensor_msgs/msg/JointState", ros2_cdr.joint_state())
    msg2 = reloaded(msg1)
    assert msg1 == msg2
    # Accessing .decoded populates _decoded_json_cache without breaking equality.
    assert msg2.decoded == msg1.decoded
    assert msg1 == msg2

    # Custom live _decoded object also does not break value equality.
    custom1 = message("x", b"{}", encoding="json")
    custom1.decoded_json = '{"a":1}'
    custom1._decoded = SimpleNamespace(a=1)
    custom2 = reloaded(custom1)
    assert custom1 == custom2
    assert custom2.decoded == {"a": 1}
    assert custom1 == custom2


def test_ros_models_not_exported_at_top_level():
    assert dc.McapMessage is McapMessage
    for name in (
        "RosJointState",
        "RosImu",
        "RosImage",
        "RosKeyValue",
        "RosDiagnosticStatus",
        "RosDiagnosticArray",
    ):
        assert name not in dc.__all__
        assert not hasattr(dc, name)


@pytest.mark.parametrize("kind", [PL_CDR_BE, PL_CDR_LE, 0x06, 0x07, 0x10])
@pytest.mark.parametrize("name,data", SENSOR_CASES)
def test_non_plain_cdr_encapsulation_raises(kind, name, data):
    with pytest.raises(ValueError, match="encapsulation"):
        decode(name, with_encapsulation(data, kind))


def test_cdr_writer_rejects_parameter_list_kinds():
    for kind in (PL_CDR_BE, PL_CDR_LE):
        with pytest.raises(ValueError):
            CdrWriter(kind)


class _IdCachingFactory:
    """Mimics `mcap_ros2.decoder.DecoderFactory`, which caches by `schema.id`."""

    def __init__(self):
        self._decoders = {}

    def decoder_for(self, message_encoding, schema):
        if schema.id not in self._decoders:
            fmt = {b"int32 x": "<i", b"float32 y": "<f"}[bytes(schema.data)]
            field = bytes(schema.data).split()[1].decode()

            def decoder(data, fmt=fmt, field=field):
                return {field: struct.unpack(fmt, bytes(data[4:8]))[0]}

            self._decoders[schema.id] = decoder
        return self._decoders[schema.id]


def test_fallback_decoders_are_keyed_by_schema_not_file_local_id(monkeypatch):
    _fake_mcap_ros2(monkeypatch, _IdCachingFactory)
    factory = Ros2CdrDecoderFactory()
    file_a = schema("pkg/msg/A", data=b"int32 x", sid=1)
    file_b = schema("pkg/msg/B", data=b"float32 y", sid=1)
    file_b_same_name = schema("pkg/msg/A", data=b"float32 y", sid=1)

    decode_a = factory.decoder_for("cdr", file_a)
    decode_b = factory.decoder_for("cdr", file_b)
    decode_b_same_name = factory.decoder_for("cdr", file_b_same_name)
    assert decode_a is not None
    assert decode_b is not None
    assert decode_b_same_name is not None

    header = b"\x00\x01\x00\x00"
    assert decode_a(header + struct.pack("<i", 7)) == {"x": 7}
    assert decode_b(header + struct.pack("<f", 1.0)) == {"y": 1.0}
    assert decode_b_same_name(header + struct.pack("<f", 1.0)) == {"y": 1.0}
    assert factory.decoder_for("cdr", schema("pkg/msg/A", data=b"int32 x", sid=9)) is (
        decode_a
    )


@pytest.mark.parametrize("kind", [PL_CDR_BE, PL_CDR_LE, 0x06, 0x0A])
def test_fallback_decoder_rejects_non_plain_cdr_encapsulation(monkeypatch, kind):
    calls = []

    class Factory:
        def decoder_for(self, message_encoding, schema):
            return calls.append

    _fake_mcap_ros2(monkeypatch, Factory)
    decoder = Ros2CdrDecoderFactory().decoder_for("cdr", schema("pkg/msg/Custom"))
    assert decoder is not None
    with pytest.raises(ValueError, match="encapsulation"):
        decoder(bytes([0, kind, 0, 0, 1, 2, 3, 4]))
    with pytest.raises(ValueError, match="header"):
        decoder(b"\x00\x01")
    assert calls == []
    decoder(b"\x00\x00\x00\x00")
    assert calls == [b"\x00\x00\x00\x00"]


def test_fallback_factory_returning_none_is_cached(monkeypatch):
    created = []

    class Factory:
        def __init__(self):
            created.append(self)

        def decoder_for(self, message_encoding, schema):
            return None

    _fake_mcap_ros2(monkeypatch, Factory)
    factory = Ros2CdrDecoderFactory()
    assert factory.decoder_for("cdr", schema("pkg/msg/Custom")) is None
    assert factory.decoder_for("cdr", schema("pkg/msg/Custom")) is None
    assert len(created) == 1


@pytest.mark.parametrize("schema_encoding", ["jsonschema", "protobuf", "ros1msg"])
def test_factory_ignores_non_ros2_schema_encodings(monkeypatch, schema_encoding):
    class Factory:
        def decoder_for(self, message_encoding, schema):
            raise AssertionError("fallback must not be consulted")

    _fake_mcap_ros2(monkeypatch, Factory)
    factory = Ros2CdrDecoderFactory()
    assert (
        factory.decoder_for("cdr", schema("sensor_msgs/msg/Imu", schema_encoding))
        is None
    )
    assert factory.decoder_for("cdr", schema("pkg/msg/Custom", schema_encoding)) is None


@pytest.mark.parametrize("schema_encoding", ["ros2msg", "ros2idl", ""])
def test_factory_accepts_ros2_schema_encodings(monkeypatch, schema_encoding):
    _no_mcap_ros2(monkeypatch)
    decoder = Ros2CdrDecoderFactory().decoder_for(
        "cdr", schema("sensor_msgs/msg/Imu", schema_encoding)
    )
    assert decoder is not None
    assert decoder(ros2_cdr.imu())["header"]["frame_id"] == "imu_link"


def test_message_with_non_ros2_schema_encoding_is_not_decoded_as_ros2():
    msg = message("sensor_msgs/msg/Imu", ros2_cdr.imu(), schema_encoding="jsonschema")
    with pytest.raises(ValueError, match="expected a CDR"):
        msg.to_imu()
    with pytest.raises(ValueError, match="no ROS 2 CDR decoder"):
        msg.decode_ros2()
    assert msg.decoded is None


@pytest.mark.parametrize("padding", [b"", b"\x00", b"\x00\x00", b"\x00\x00\x00"])
@pytest.mark.parametrize(
    "name,data",
    [
        *SENSOR_CASES,
        ("diagnostic_msgs/msg/DiagnosticStatus", ros2_cdr.diagnostic_status()),
    ],
)
def test_trailing_zero_padding_up_to_three_bytes_is_accepted(name, data, padding):
    assert decode(name, data + padding) == decode(name, data)


@pytest.mark.parametrize(
    "trailing",
    [
        b"\x00\x00\x00\x00",
        b"\x01",
        b"\x00\x00\x07",
        ros2_cdr.joint_state()[4:],
        ros2_cdr.joint_state(),
    ],
)
def test_trailing_payload_bytes_raise(trailing):
    with pytest.raises(ValueError, match="trailing"):
        decode("sensor_msgs/msg/JointState", ros2_cdr.joint_state() + trailing)
    msg = message("sensor_msgs/msg/JointState", ros2_cdr.joint_state() + trailing)
    with pytest.raises(ValueError, match="trailing"):
        msg.to_joint_state()


def test_decode_canonical_empty_string():
    w = CdrWriter()
    w.header(0, 0, "")
    assert bytes(w.buf[12:17]) == b"\x01\x00\x00\x00\x00"
    for _ in range(4):
        w.uint32(0)
    decoded = decode("sensor_msgs/msg/JointState", w.getvalue())
    assert decoded["header"]["frame_id"] == ""


@pytest.mark.parametrize("raw", [b"a\x00b\x00", b"\x00\x00", b"ab\x00\x00"])
def test_string_with_embedded_nul_raises(raw):
    w = CdrWriter()
    w.int32(0)
    w.uint32(0)
    w.uint32(len(raw))
    w.buf += raw
    for _ in range(4):
        w.uint32(0)
    with pytest.raises(ValueError, match="embedded NUL"):
        decode("sensor_msgs/msg/JointState", w.getvalue())


def test_serialize_decoded_json_of_protobuf_messages():
    pytest.importorskip("google.protobuf")
    from google.protobuf import descriptor_pb2, struct_pb2, timestamp_pb2

    assert serialize_decoded_json(timestamp_pb2.Timestamp(seconds=3)) == (
        '"1970-01-01T00:00:03Z"'
    )
    proto = descriptor_pb2.FileDescriptorProto(name="a.proto", package="pkg")
    proto.message_type.add(name="Msg").field.add(name="frame_id", number=1)
    assert json.loads(serialize_decoded_json(proto)) == {
        "name": "a.proto",
        "package": "pkg",
        "message_type": [{"name": "Msg", "field": [{"name": "frame_id", "number": 1}]}],
    }
    value = struct_pb2.Struct()
    value.update({"temp": 41.5})
    assert serialize_decoded_json({"nested": value, "raw": b"x"}) == (
        '{"nested":{"temp":41.5}}'
    )


def test_message_with_protobuf_decoded_saves_decoded_json():
    pytest.importorskip("google.protobuf")
    from google.protobuf import struct_pb2

    value = struct_pb2.Struct()
    value.update({"robot": "r1", "speed": 2.5})
    row = (
        schema("google.protobuf.Struct", "protobuf"),
        SimpleNamespace(topic="/p", message_encoding="protobuf"),
        SimpleNamespace(log_time=1, publish_time=1, data=value.SerializeToString()),
        value,
    )
    (msg,) = McapFile._yield_messages([row], None)
    assert msg.decoded is value
    assert json.loads(msg.decoded_json) == {"robot": "r1", "speed": 2.5}
    assert reloaded(msg).decoded == {"robot": "r1", "speed": 2.5}


def test_serialize_decoded_json_of_protobuf_strips_bytes_fields():
    pytest.importorskip("google.protobuf")
    from google.protobuf import (
        descriptor_pb2,
        descriptor_pool,
        message_factory,
        wrappers_pb2,
    )
    from google.protobuf.descriptor import FieldDescriptor

    fdp = descriptor_pb2.FileDescriptorProto(
        name="frame_bytes.proto", package="test_pb", syntax="proto3"
    )
    sub = fdp.message_type.add(name="Sub")
    sub.field.add(
        name="tag",
        number=1,
        type=FieldDescriptor.TYPE_STRING,
        label=FieldDescriptor.LABEL_OPTIONAL,
    )
    sub.field.add(
        name="blob",
        number=2,
        type=FieldDescriptor.TYPE_BYTES,
        label=FieldDescriptor.LABEL_OPTIONAL,
    )
    sub.field.add(
        name="chunks",
        number=3,
        type=FieldDescriptor.TYPE_BYTES,
        label=FieldDescriptor.LABEL_REPEATED,
    )

    frame_desc = fdp.message_type.add(name="Frame")
    frame_desc.field.add(
        name="width",
        number=1,
        type=FieldDescriptor.TYPE_INT32,
        label=FieldDescriptor.LABEL_OPTIONAL,
    )
    frame_desc.field.add(
        name="encoding",
        number=2,
        type=FieldDescriptor.TYPE_STRING,
        label=FieldDescriptor.LABEL_OPTIONAL,
    )
    frame_desc.field.add(
        name="data",
        number=3,
        type=FieldDescriptor.TYPE_BYTES,
        label=FieldDescriptor.LABEL_OPTIONAL,
    )
    frame_desc.field.add(
        name="slices",
        number=4,
        type=FieldDescriptor.TYPE_BYTES,
        label=FieldDescriptor.LABEL_REPEATED,
    )
    frame_desc.field.add(
        name="sub",
        number=5,
        type=FieldDescriptor.TYPE_MESSAGE,
        type_name=".test_pb.Sub",
        label=FieldDescriptor.LABEL_OPTIONAL,
    )
    frame_desc.field.add(
        name="subs",
        number=6,
        type=FieldDescriptor.TYPE_MESSAGE,
        type_name=".test_pb.Sub",
        label=FieldDescriptor.LABEL_REPEATED,
    )

    raw_map = frame_desc.nested_type.add(name="RawMapEntry")
    raw_map.options.map_entry = True
    raw_map.field.add(
        name="key",
        number=1,
        type=FieldDescriptor.TYPE_STRING,
        label=FieldDescriptor.LABEL_OPTIONAL,
    )
    raw_map.field.add(
        name="value",
        number=2,
        type=FieldDescriptor.TYPE_BYTES,
        label=FieldDescriptor.LABEL_OPTIONAL,
    )
    frame_desc.field.add(
        name="raw_map",
        number=7,
        type=FieldDescriptor.TYPE_MESSAGE,
        type_name=".test_pb.Frame.RawMapEntry",
        label=FieldDescriptor.LABEL_REPEATED,
    )

    sub_map = frame_desc.nested_type.add(name="SubMapEntry")
    sub_map.options.map_entry = True
    sub_map.field.add(
        name="key",
        number=1,
        type=FieldDescriptor.TYPE_STRING,
        label=FieldDescriptor.LABEL_OPTIONAL,
    )
    sub_map.field.add(
        name="value",
        number=2,
        type=FieldDescriptor.TYPE_MESSAGE,
        type_name=".test_pb.Sub",
        label=FieldDescriptor.LABEL_OPTIONAL,
    )
    frame_desc.field.add(
        name="sub_map",
        number=8,
        type=FieldDescriptor.TYPE_MESSAGE,
        type_name=".test_pb.Frame.SubMapEntry",
        label=FieldDescriptor.LABEL_REPEATED,
    )

    pool = descriptor_pool.DescriptorPool()
    pool.Add(fdp)
    frame_cls = message_factory.GetMessageClass(
        pool.FindMessageTypeByName("test_pb.Frame")
    )

    pixel_buf = b"\xab" * 100_000
    sub_buf = b"\x11" * 10_000
    frame = frame_cls(
        width=640,
        encoding="rgb8",
        data=pixel_buf,
        slices=[b"\xcd" * 10_000, b"\xef" * 10_000],
    )
    frame.sub.tag = "cam0"
    frame.sub.blob = sub_buf
    frame.sub.chunks.extend([b"\x22" * 5_000])
    frame.subs.add(tag="cam1", blob=b"\x33" * 10_000)
    frame.raw_map["k"] = b"\x44" * 10_000
    frame.sub_map["m"].tag = "mapped"
    frame.sub_map["m"].blob = b"\x55" * 10_000

    row = (
        schema("test_pb.Frame", "protobuf"),
        SimpleNamespace(topic="/cam", message_encoding="protobuf"),
        SimpleNamespace(log_time=1, publish_time=1, data=b""),
        frame,
    )
    (msg,) = McapFile._yield_messages([row], None)

    assert len(msg.decoded_json) < 500
    assert json.loads(msg.decoded_json) == {
        "width": 640,
        "encoding": "rgb8",
        "sub": {"tag": "cam0"},
        "subs": [{"tag": "cam1"}],
        "sub_map": {"m": {"tag": "mapped"}},
    }
    # Live Protobuf object is preserved without mutating its byte buffers.
    assert msg.decoded is frame
    assert msg.decoded.data == pixel_buf
    assert msg.decoded.sub.blob == sub_buf
    assert len(msg.decoded.slices) == 2
    assert msg.decoded.raw_map["k"] == b"\x44" * 10_000
    # After reload, decoded falls back to decoded_json without byte buffers.
    assert reloaded(msg).decoded == json.loads(msg.decoded_json)
    # Top-level BytesValue serializes to "".
    assert serialize_decoded_json(wrappers_pb2.BytesValue(value=b"secret")) == ""


def test_serialize_decoded_json_reuses_json_ready_values():
    from datachain.lib.mcap_ros2 import _to_json_value

    decoded = decode("sensor_msgs/msg/JointState", ros2_cdr.joint_state())
    assert _to_json_value(decoded) is decoded

    image = decode("sensor_msgs/msg/Image", ros2_cdr.image(1, 1, "mono8", 1, b"\x07"))
    projected = _to_json_value(image)
    assert "data" not in projected
    assert "data" in image
    assert projected["header"] is image["header"]

    position = [1.0, float("nan"), 2.0, float("inf")]
    converted = _to_json_value({"position": position, 1: "k"})
    assert converted == {"position": [1.0, None, 2.0, None], "1": "k"}
    assert math.isnan(position[1])
    assert _to_json_value((1, b"x", 2)) == [1, None, 2]


class _ProtobufStub:
    DESCRIPTOR = object()

    def __init__(self, value):
        self.value = value

    def SerializeToString(self):  # noqa: N802
        return b""


def test_serialize_decoded_json_of_protobuf_nulls_non_finite_floats(monkeypatch):
    from datachain.lib import mcap_ros2

    monkeypatch.setattr(mcap_ros2, "_protobuf_to_json_value", lambda m: m.value)
    value = {"a": [1.0, float("nan")], "b": {"c": float("-inf")}}
    assert serialize_decoded_json(_ProtobufStub(value)) == (
        '{"a":[1.0,null],"b":{"c":null}}'
    )
    assert serialize_decoded_json(_ProtobufStub([float("inf")])) == "[null]"
    assert serialize_decoded_json({"p": _ProtobufStub(float("nan"))}) == ('{"p":null}')


def test_serialize_decoded_json_of_tuples():
    assert serialize_decoded_json((1, 2.5, "a")) == '[1,2.5,"a"]'


def test_message_to_imu_keeps_covariance_sentinels():
    zeros = [0.0] * 9
    unavailable = [-1.0] + [0.0] * 8
    msg = message(
        "sensor_msgs/msg/Imu",
        ros2_cdr.imu(
            orientation_covariance=unavailable,
            angular_velocity_covariance=zeros,
            linear_acceleration_covariance=[float(i) for i in range(9)],
        ),
    )
    imu = msg.to_imu()
    assert imu.orientation_covariance == unavailable
    assert imu.orientation_covariance[0] == -1.0
    assert imu.angular_velocity_covariance == zeros
    assert imu.linear_acceleration_covariance == [float(i) for i in range(9)]


def test_diagnostic_values_keep_repeated_keys_in_order():
    statuses = ((1, "motor", "hot", "hw", (("temp", "41"), ("temp", "43"))),)
    msg = message(
        "diagnostic_msgs/msg/DiagnosticArray",
        ros2_cdr.diagnostic_array(statuses=statuses),
    )
    (status,) = msg.to_diagnostics().statuses
    assert status.values == [
        RosKeyValue(key="temp", value="41"),
        RosKeyValue(key="temp", value="43"),
    ]
    assert RosDiagnosticStatus().values == []


IMAGE_PIXELS = bgr_padded_data()


def decoded_message(schema_name: str, data: bytes) -> McapMessage:
    from datachain.lib.mcap import _AutoRos2Decoder

    row = (
        schema(schema_name),
        SimpleNamespace(id=1, topic="/t", message_encoding="cdr"),
        SimpleNamespace(log_time=1, publish_time=1, data=data),
        None,
    )
    (msg,) = McapFile._yield_messages([row], _AutoRos2Decoder())
    return msg


def image_message() -> McapMessage:
    data = ros2_cdr.image(2, 3, "bgr8", 12, IMAGE_PIXELS)
    return decoded_message("sensor_msgs/msg/Image", data)


@pytest.mark.parametrize("decoded_first", [True, False])
def test_reloaded_image_decode_ros2_restores_pixels(decoded_first):
    in_memory = image_message()
    msg = reloaded(in_memory)
    assert msg.decoded == in_memory.decoded
    if decoded_first:
        assert "data" not in msg.decoded
    full = msg.decode_ros2()
    assert full["data"] == IMAGE_PIXELS
    assert "data" not in msg.decoded
    assert msg.decoded == in_memory.decoded
    assert msg.to_image().to_rgb()[0, 0].tolist() == [255, 0, 0]
    assert reloaded(msg).decoded == json.loads(msg.decoded_json)


def nan_message() -> McapMessage:
    data = ros2_cdr.joint_state(position=[float("nan"), 1.0], velocity=[float("inf")])
    return decoded_message("sensor_msgs/msg/JointState", data)


@pytest.mark.parametrize("decoded_first", [True, False])
def test_reloaded_nan_message_decode_ros2_keeps_non_finite_floats(decoded_first):
    in_memory = nan_message()
    msg = reloaded(in_memory)
    assert msg.decoded == in_memory.decoded
    if decoded_first:
        assert msg.decoded["position"] == [None, 1.0]
        assert msg.decoded["velocity"] == [None]
    full = msg.decode_ros2()
    assert math.isnan(full["position"][0])
    assert full["position"][1] == 1.0
    assert full["velocity"] == [math.inf]
    assert msg.decoded == in_memory.decoded
    assert msg.to_joint_state().velocity == [math.inf]


def test_decoded_json_cache_follows_field_changes():
    msg = message("x", b"", encoding="json")
    msg.decoded_json = '{"a":1}'
    assert msg.decoded == {"a": 1}
    msg.decoded_json = '{"a":2}'
    assert msg.decoded == {"a": 2}
    msg.decoded_json = ""
    assert msg.decoded is None


def test_decode_ros2_leaves_saved_fields_unchanged():
    msg = message("sensor_msgs/msg/JointState", ros2_cdr.joint_state())
    before = msg.model_dump()
    decoded = msg.decode_ros2()
    assert decoded["name"] == ["j1", "j2"]
    assert msg.model_dump() == before
    assert msg.decoded is None


def test_decode_ros2_keeps_already_set_saved_fields():
    msg = message("sensor_msgs/msg/JointState", ros2_cdr.joint_state())
    msg.decoded_json = '{"custom":1}'
    msg.header_stamp_ns = 5
    msg.frame_id = "kept"
    msg.decode_ros2()
    assert (msg.decoded_json, msg.header_stamp_ns, msg.frame_id) == (
        '{"custom":1}',
        5,
        "kept",
    )
    assert msg.decoded == {"custom": 1}


@pytest.mark.parametrize(
    "convert,schema_name,data",
    [
        ("to_joint_state", "sensor_msgs/msg/JointState", ros2_cdr.joint_state()),
        ("to_imu", "sensor_msgs/msg/Imu", ros2_cdr.imu()),
        (
            "to_image",
            "sensor_msgs/msg/Image",
            ros2_cdr.image(1, 1, "mono8", 1, b"\x01"),
        ),
        (
            "to_diagnostics",
            "diagnostic_msgs/msg/DiagnosticArray",
            ros2_cdr.diagnostic_array(),
        ),
    ],
)
def test_typed_conversions_leave_saved_fields_unchanged(convert, schema_name, data):
    msg = message(schema_name, data)
    before = msg.model_dump()
    getattr(msg, convert)()
    assert msg.model_dump() == before


def test_typed_conversion_reuses_cached_bundled_decode(monkeypatch):
    from datachain.lib import mcap_ros2

    data = ros2_cdr.image(2, 3, "bgr8", 12, IMAGE_PIXELS)
    msg = message("sensor_msgs/msg/Image", data)
    cached = decode("sensor_msgs/msg/Image", data)
    msg._ros2_decoded = cached

    def fail(reader):
        raise AssertionError("re-decoded")

    entry = mcap_ros2._ROS_TYPES["sensor_msgs/msg/Image"]
    monkeypatch.setitem(
        mcap_ros2._ROS_TYPES, "sensor_msgs/msg/Image", entry._replace(read=fail)
    )
    image = msg.to_image()
    assert image.data == cached["data"]
    assert msg.decode_ros2() is cached


def test_typed_conversion_leaves_decoded_unset():
    msg = message("sensor_msgs/msg/JointState", ros2_cdr.joint_state())
    assert msg.to_joint_state().name == ["j1", "j2"]
    assert (msg.decoded, msg.decoded_json) == (None, "")


def test_typed_conversion_ignores_non_bundled_cached_decode():
    data = ros2_cdr.joint_state()
    msg = message("sensor_msgs/msg/JointState", data)
    msg._decoded = {"name": ["other"]}
    assert msg.to_joint_state().name == ["j1", "j2"]
    assert msg.decoded == {"name": ["other"]}


ROS_MODELS = [
    RosJointState,
    RosImu,
    RosImage,
    RosKeyValue,
    RosDiagnosticStatus,
    RosDiagnosticArray,
]


@pytest.mark.parametrize("model", ROS_MODELS, ids=lambda m: m.__name__)
def test_ros_models_are_builtin_models(model):
    from datachain.lib.model_store import BUILTIN_MODELS

    assert (
        BUILTIN_MODELS[model.__name__] == model.__module__ == "datachain.lib.mcap_ros2"
    )


@pytest.mark.usefixtures("empty_model_store")
@pytest.mark.parametrize("model", ROS_MODELS, ids=lambda m: m.__name__)
def test_ros_models_restore_from_an_empty_model_store(model):
    from datachain.lib.signal_schema import SignalSchema

    saved = SignalSchema({"value": model}).serialize()
    from datachain.lib.model_store import ModelStore

    ModelStore.store.clear()
    assert SignalSchema.deserialize(saved).values["value"] is model


COLD_RELOAD = """
import json, sys
from datachain.lib.signal_schema import SignalSchema
assert "datachain.lib.mcap_ros2" not in sys.modules
values = SignalSchema.deserialize(json.loads(sys.argv[1])).values
for name, cls in values.items():
    assert cls.__module__ == "datachain.lib.mcap_ros2", (name, cls)
image = values["image"](
    height=1, width=2, encoding="bgr8", step=6, data=bytes(range(6))
)
assert image.to_rgb().tolist() == [[[2, 1, 0], [5, 4, 3]]]
"""


def test_ros_models_restore_in_a_fresh_interpreter():
    from datachain.lib.signal_schema import SignalSchema

    saved = SignalSchema(
        {
            "joint": RosJointState,
            "imu": RosImu,
            "image": RosImage,
            "kv": RosKeyValue,
            "status": RosDiagnosticStatus,
            "diag": RosDiagnosticArray,
        }
    ).serialize()
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", COLD_RELOAD, json.dumps(saved)],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
        env={**os.environ, "PYTHONPATH": str(Path(dc.__file__).parents[1])},
    )
    assert proc.returncode == 0, proc.stderr
