import io
import json
import math
import struct
import sys
import types

import pytest
from mcap.exceptions import DecoderNotFoundError
from mcap.writer import Writer as McapWriter

import datachain as dc
from datachain.lib import mcap as mcap_module
from datachain.lib.mcap import McapFile, McapMessage
from datachain.lib.mcap_ros2 import (
    Ros2CdrDecoderFactory,
    RosDiagnosticArray,
    RosDiagnosticStatus,
    RosImage,
    RosImu,
    RosJointState,
    RosKeyValue,
)
from tests import ros2_cdr
from tests.ros2_cdr import BGR_PADDED_PIXELS, CDR_BE, PL_CDR_LE, bgr_padded_data

T0 = 1_700_000_000_000_000_000
SEC = 1_000_000_000

JOINT = ros2_cdr.joint_state(sec=1, nanosec=2, frame_id="base")
IMU = ros2_cdr.imu(sec=3, nanosec=4, frame_id="imu_link", kind=CDR_BE)
IMAGE = ros2_cdr.image(2, 3, "bgr8", 12, bgr_padded_data())
DIAG = ros2_cdr.diagnostic_array(sec=7, nanosec=8)
META = b'{"robot":"r1"}'
RAW_CDR = b"\x00\x01\x00\x00" + b"\x00" * 16
INT32_7 = b"\x00\x01\x00\x00" + struct.pack("<i", 7)

# (topic, schema name, schema encoding, message encoding, payload, log offset);
# a `None` schema name writes a channel without a schema.
TOPICS = [
    ("/joint_states", "sensor_msgs/msg/JointState", "ros2msg", "cdr", JOINT, 0),
    ("/imu/data", "sensor_msgs/Imu", "ros2msg", "cdr", IMU, 1),
    ("/camera/image_raw", "sensor_msgs/msg/Image", "ros2msg", "cdr", IMAGE, 2),
    ("/diagnostics", "diagnostic_msgs/msg/DiagnosticArray", "ros2msg", "cdr", DIAG, 3),
    ("/meta", "Meta", "jsonschema", "json", META, 4),
    ("/raw_cdr", None, "", "cdr", RAW_CDR, 5),
]


def ros2_bag_bytes(
    topics=TOPICS,
    repeats: int = 2,
    schema_data: bytes = b"",
    use_statistics: bool = True,
) -> bytes:
    buf = io.BytesIO()
    w = McapWriter(buf, chunk_size=256, use_statistics=use_statistics)
    w.start(profile="ros2")
    channels = []
    for topic, schema_name, schema_enc, msg_enc, _, _ in topics:
        sid = (
            0
            if schema_name is None
            else w.register_schema(schema_name, schema_enc, schema_data)
        )
        channels.append(w.register_channel(topic, msg_enc, sid))
    for i in range(repeats):
        for ch, (_, _, _, _, payload, offset) in zip(channels, topics, strict=True):
            t = T0 + i * 10 * SEC + offset * SEC
            w.add_message(ch, log_time=t, data=payload, publish_time=t)
    w.finish()
    return buf.getvalue()


@pytest.fixture
def bag_dir(tmp_dir):
    (tmp_dir / "robot.mcap").write_bytes(ros2_bag_bytes())
    return tmp_dir


@pytest.fixture
def bag(bag_dir, test_session):
    return dc.read_mcap(bag_dir.as_uri(), session=test_session).to_values("mcap")[0]


def by_topic(messages) -> dict[str, McapMessage]:
    return {m.topic: m for m in messages}


def expected_rgb():
    return [[list(p) for p in row] for row in BGR_PADDED_PIXELS]


@pytest.mark.parametrize("allow_full_scan", [False, True])
def test_messages_auto_decode_ros2_cdr(bag, allow_full_scan):
    msgs = list(bag.messages(decoder_factories=None, allow_full_scan=allow_full_scan))
    assert len(msgs) == 12
    first = by_topic(msgs[:6])

    joint = first["/joint_states"]
    assert joint.decoded["name"] == ["j1", "j2"]
    assert (joint.header_stamp_ns, joint.frame_id) == (1_000_000_002, "base")
    assert json.loads(joint.decoded_json) == joint.decoded

    imu = first["/imu/data"]
    assert imu.decoded["linear_acceleration"] == {"x": 0.0, "y": 0.0, "z": 9.81}
    assert (imu.header_stamp_ns, imu.frame_id) == (3_000_000_004, "imu_link")

    image = first["/camera/image_raw"]
    assert "data" not in image.decoded
    assert "data" not in json.loads(image.decoded_json)
    assert image.decode_ros2()["data"] == bgr_padded_data()
    assert image.to_image().to_rgb().tolist() == expected_rgb()
    assert (image.header_stamp_ns, image.frame_id) == (5_000_000_006, "camera")

    diag = first["/diagnostics"]
    assert [s["name"] for s in diag.decoded["status"]] == ["motor", "battery"]
    assert (diag.header_stamp_ns, diag.frame_id) == (7_000_000_008, "")

    for topic in ("/meta", "/raw_cdr"):
        undecoded = first[topic]
        assert undecoded.decoded is None
        assert (undecoded.decoded_json, undecoded.header_stamp_ns) == ("", None)
        assert undecoded.frame_id == ""


def test_messages_auto_decode_skips_malformed_known_schema(tmp_dir, test_session):
    topics = [
        ("/bad", "sensor_msgs/msg/Imu", "ros2msg", "cdr", IMU[:-3], 0),
        ("/good", "sensor_msgs/msg/JointState", "ros2msg", "cdr", JOINT, 1),
    ]
    (tmp_dir / "bad.mcap").write_bytes(ros2_bag_bytes(topics, repeats=1))
    (bag,) = dc.read_mcap(tmp_dir.as_uri(), session=test_session).to_values("mcap")
    bad, good = bag.messages(decoder_factories=None)
    assert (bad.topic, bad.decoded, bad.decoded_json) == ("/bad", None, "")
    assert good.decoded["header"]["frame_id"] == "base"
    with pytest.raises(ValueError, match="cannot decode '/bad' message"):
        bad.to_imu()


def test_messages_default_does_not_decode_eagerly(bag):
    msgs = list(bag.messages())
    assert len(msgs) == 12
    for msg in msgs:
        assert msg.decoded is None
        assert (msg.decoded_json, msg.header_stamp_ns, msg.frame_id) == ("", None, "")
    first = by_topic(msgs[:6])
    assert first["/joint_states"].to_joint_state().name == ["j1", "j2"]
    assert first["/imu/data"].to_imu().frame_id == "imu_link"
    assert first["/camera/image_raw"].to_image().to_rgb().tolist() == expected_rgb()
    assert [s.name for s in first["/diagnostics"].to_diagnostics().statuses] == [
        "motor",
        "battery",
    ]
    decoded = first["/joint_states"].decode_ros2()
    assert decoded["name"] == ["j1", "j2"]
    assert first["/joint_states"].header_stamp_ns is None
    assert first["/joint_states"].decoded is None


def test_empty_decoder_factories_disable_decoding(bag):
    for msg in bag.messages(decoder_factories=()):
        assert msg.decoded is None
        assert (msg.decoded_json, msg.header_stamp_ns, msg.frame_id) == ("", None, "")


def test_typed_conversion_of_undecoded_message_keeps_it_undecoded(bag):
    (msg,) = list(bag.messages("/joint_states", end=T0 + 5 * SEC, decoder_factories=()))
    assert msg.to_joint_state().name == ["j1", "j2"]
    assert (msg.decoded, msg.decoded_json) == (None, "")


@pytest.mark.parametrize("allow_full_scan", [False, True])
def test_explicit_decoder_factories_are_strict(bag, allow_full_scan):
    with pytest.raises(DecoderNotFoundError):
        list(
            bag.messages(
                decoder_factories=[Ros2CdrDecoderFactory()],
                allow_full_scan=allow_full_scan,
            )
        )
    msgs = list(
        bag.messages(
            ["/imu/data", "/joint_states"],
            decoder_factories=[Ros2CdrDecoderFactory()],
            allow_full_scan=allow_full_scan,
        )
    )
    assert [m.topic for m in msgs] == ["/joint_states", "/imu/data"] * 2
    assert msgs[1].frame_id == "imu_link"


class _UpperJson:
    def decoder_for(self, message_encoding, schema):
        return bytes.upper if message_encoding == "json" else None


class _JsonDict:
    def decoder_for(self, message_encoding, schema):
        if message_encoding == "json":
            return json.loads
        return None


def test_explicit_decoder_factories_populate_saved_fields(bag):
    (raw,) = list(
        bag.messages("/meta", end=T0 + 5 * SEC, decoder_factories=[_UpperJson()])
    )
    assert raw.decoded == b'{"ROBOT":"R1"}'
    assert (raw.decoded_json, raw.header_stamp_ns) == ("", None)

    (parsed,) = list(
        bag.messages("/meta", end=T0 + 5 * SEC, decoder_factories=[_JsonDict()])
    )
    assert parsed.decoded == {"robot": "r1"}
    assert parsed.decoded_json == '{"robot":"r1"}'


class _RawCdr:
    def decoder_for(self, message_encoding, schema):
        return (lambda data: b"RAW") if message_encoding == "cdr" else None


def test_decode_ros2_ignores_custom_decoded_value(bag):
    (msg,) = list(
        bag.messages("/joint_states", end=T0 + 5 * SEC, decoder_factories=[_RawCdr()])
    )
    assert msg.decoded == b"RAW"
    decoded = msg.decode_ros2()
    assert decoded["name"] == ["j1", "j2"]
    assert msg.decoded_json == ""
    assert (msg.header_stamp_ns, msg.frame_id) == (None, "")
    assert msg.decoded == b"RAW"


def test_slice_messages_auto_decode(bag_dir, test_session):
    chain = dc.read_mcap(bag_dir.as_uri(), duration=10, session=test_session)
    windows = chain.order_by("mcap.start").to_values("mcap")
    assert len(windows) == 2
    for i, window in enumerate(windows):
        msgs = by_topic(window.messages(decoder_factories=None))
        assert set(msgs) == {t[0] for t in TOPICS}
        assert msgs["/imu/data"].header_stamp_ns == 3_000_000_004
        assert msgs["/joint_states"].to_joint_state().position == [0.5, -1.25]
        assert msgs["/meta"].decoded is None
        assert msgs["/joint_states"].log_time == T0 + i * 10 * SEC
    window = windows[0]
    assert all(m.decoded is None for m in window.messages())
    assert all(m.decoded is None for m in window.messages(decoder_factories=()))
    with pytest.raises(DecoderNotFoundError):
        list(window.messages(decoder_factories=[Ros2CdrDecoderFactory()]))


def emit_messages(mcap: McapFile):
    yield from mcap.messages(decoder_factories=None)


def test_saved_messages_keep_decoded_fields(bag_dir, test_session):
    chain = dc.read_mcap(bag_dir.as_uri(), session=test_session).gen(
        msg=emit_messages, params=["mcap"], output={"msg": McapMessage}
    )
    chain.save("mcap_msgs")
    in_memory = chain.order_by("msg.log_time").to_values("msg")

    reloaded = dc.read_dataset("mcap_msgs", session=test_session)
    msgs = reloaded.order_by("msg.log_time").to_values("msg")
    assert len(msgs) == 12
    for before, after in zip(in_memory, msgs, strict=True):
        assert after == before
        assert after.decoded == before.decoded
        expected = json.loads(before.decoded_json) if before.decoded_json else None
        assert after.decoded == expected

    first = by_topic(msgs[:6])
    assert first["/joint_states"].decoded["header"] == {
        "stamp": {"sec": 1, "nanosec": 2},
        "frame_id": "base",
    }
    assert first["/meta"].decoded is None
    assert first["/camera/image_raw"].to_image().to_rgb().tolist() == expected_rgb()
    assert first["/diagnostics"].to_diagnostics().statuses[0].name == "motor"

    imu_frames = (
        reloaded.filter(dc.C("msg.frame_id") == "imu_link")
        .order_by("msg.header_stamp_ns")
        .to_values("msg.header_stamp_ns")
    )
    assert imu_frames == [3_000_000_004, 3_000_000_004]
    decoded_topics = (
        reloaded.filter(dc.C("msg.decoded_json") != "")
        .distinct("msg.topic")
        .order_by("msg.topic")
        .to_values("msg.topic")
    )
    assert decoded_topics == [
        "/camera/image_raw",
        "/diagnostics",
        "/imu/data",
        "/joint_states",
    ]


def emit_typed(mcap: McapFile):
    msgs = by_topic(mcap.messages(end=T0 + 10 * SEC))
    yield (
        msgs["/joint_states"].to_joint_state(),
        msgs["/imu/data"].to_imu(),
        msgs["/camera/image_raw"].to_image(),
        msgs["/diagnostics"].to_diagnostics(),
    )


def emit_statuses(mcap: McapFile):
    for msg in mcap.messages("/diagnostics"):
        yield from msg.to_diagnostics().statuses


def test_typed_models_round_trip(bag_dir, test_session):
    chain = dc.read_mcap(bag_dir.as_uri(), session=test_session).gen(
        emit_typed,
        params=["mcap"],
        output={
            "joint": RosJointState,
            "imu": RosImu,
            "image": RosImage,
            "diag": RosDiagnosticArray,
        },
    )
    chain.save("ros_typed")
    expected = chain.to_list("joint", "imu", "image", "diag")

    reloaded = dc.read_dataset("ros_typed", session=test_session)
    assert "data" not in RosImage.model_fields
    rows = reloaded.to_list("joint", "imu", "image", "diag")
    assert rows == expected
    ((joint, imu, image, diag),) = rows
    assert joint == RosJointState(
        header_stamp_ns=1_000_000_002,
        frame_id="base",
        name=["j1", "j2"],
        position=[0.5, -1.25],
        velocity=[1.0, 2.0],
    )
    assert imu.orientation_xyzw == [0.0, 0.0, 0.7071, 0.7071]
    assert imu.orientation_covariance == list(ros2_cdr.ORIENTATION_COVARIANCE)
    assert imu.linear_acceleration == [0.0, 0.0, 9.81]
    assert (image.step, image.encoding, image.data_len, image.data) == (
        12,
        "bgr8",
        len(bgr_padded_data()),
        b"",
    )
    assert image.mcap is not None
    assert image.topic == "/camera/image_raw"
    assert image.log_time == T0 + 2 * SEC
    assert image.to_rgb().tolist() == expected_rgb()
    assert [s.level for s in diag.statuses] == [0, 2]
    assert diag.statuses[0].values == [
        RosKeyValue(key="temp", value="41.5"),
        RosKeyValue(key="rpm", value="1200"),
    ]
    assert diag.statuses[1].values == []
    assert reloaded.to_values("image.width") == [3]
    assert reloaded.to_values("image.data_len") == [len(bgr_padded_data())]
    assert reloaded.to_values("joint.position") == [[0.5, -1.25]]


def test_diagnostic_statuses_round_trip(bag_dir, test_session):
    chain = dc.read_mcap(bag_dir.as_uri(), session=test_session).gen(
        status=emit_statuses, params=["mcap"], output={"status": RosDiagnosticStatus}
    )
    chain.save("ros_statuses")
    reloaded = dc.read_dataset("ros_statuses", session=test_session)
    statuses = reloaded.order_by("status.name").to_values("status")
    assert [(s.name, s.level, s.header_stamp_ns) for s in statuses] == [
        ("battery", 2, 7_000_000_008),
        ("battery", 2, 7_000_000_008),
        ("motor", 0, 7_000_000_008),
        ("motor", 0, 7_000_000_008),
    ]
    errors = reloaded.filter(dc.C("status.level") >= 2).count()
    assert errors == 2


def read_bag(tmp_dir, test_session, data: bytes, name: str = "b.mcap", **kwargs):
    (tmp_dir / name).write_bytes(data)
    uri = (tmp_dir / name).as_uri()
    (bag,) = dc.read_mcap(uri, session=test_session, **kwargs).to_values("mcap")
    return bag


def _no_mcap_ros2(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "mcap_ros2", None)
    monkeypatch.setitem(sys.modules, "mcap_ros2.decoder", None)


def _fake_mcap_ros2(monkeypatch, decode) -> None:
    class Factory:
        def decoder_for(self, message_encoding, schema):
            return decode

    module = types.ModuleType("mcap_ros2.decoder")
    module.DecoderFactory = Factory  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mcap_ros2", types.ModuleType("mcap_ros2"))
    monkeypatch.setitem(sys.modules, "mcap_ros2.decoder", module)


UNDECODABLE_TOPICS = [
    ("/no_schema", None, "", "cdr", JOINT, 0),
    ("/imu_jsonschema", "sensor_msgs/msg/Imu", "jsonschema", "cdr", IMU, 1),
    ("/joint_protobuf", "sensor_msgs/msg/JointState", "protobuf", "cdr", JOINT, 2),
    (
        "/joint_pl_cdr",
        "sensor_msgs/msg/JointState",
        "ros2msg",
        "cdr",
        ros2_cdr.with_encapsulation(JOINT, PL_CDR_LE),
        3,
    ),
]


@pytest.mark.parametrize("mcap_ros2", ["missing", "fake"])
def test_undecodable_cdr_channels_stay_undecoded(
    tmp_dir, test_session, monkeypatch, mcap_ros2
):
    if mcap_ros2 == "missing":
        _no_mcap_ros2(monkeypatch)
    else:
        _fake_mcap_ros2(monkeypatch, lambda data: {"fake": True})
    data = ros2_bag_bytes(UNDECODABLE_TOPICS, repeats=1)
    msgs = list(read_bag(tmp_dir, test_session, data).messages())
    assert [m.topic for m in msgs] == [t[0] for t in UNDECODABLE_TOPICS]
    for msg in msgs:
        assert msg.decoded is None, msg.topic
        assert (msg.decoded_json, msg.header_stamp_ns, msg.frame_id) == ("", None, "")
    with pytest.raises(ValueError, match="expected a CDR"):
        msgs[1].to_imu()
    with pytest.raises(ValueError, match="encapsulation"):
        msgs[3].to_joint_state()


def test_unknown_cdr_schema_without_mcap_ros2_stays_undecoded(
    tmp_dir, test_session, monkeypatch
):
    _no_mcap_ros2(monkeypatch)
    topics = [("/custom", "pkg/msg/Custom", "ros2msg", "cdr", INT32_7, 0)]
    bag = read_bag(
        tmp_dir, test_session, ros2_bag_bytes(topics, 1, schema_data=b"int32 x")
    )
    (msg,) = bag.messages()
    assert (msg.decoded, msg.decoded_json) == (None, "")


def test_unknown_cdr_schema_uses_mcap_ros2_fallback(tmp_dir, test_session, monkeypatch):
    def decode(data):
        return {"header": {"stamp": {"sec": 2, "nanosec": 0}, "frame_id": "odom"}}

    _fake_mcap_ros2(monkeypatch, decode)
    topics = [("/custom", "pkg/msg/Custom", "ros2msg", "cdr", INT32_7, 0)]
    bag = read_bag(
        tmp_dir, test_session, ros2_bag_bytes(topics, 1, schema_data=b"int32 x")
    )
    (msg,) = bag.messages(decoder_factories=None)
    assert (msg.header_stamp_ns, msg.frame_id) == (2 * SEC, "odom")
    assert json.loads(msg.decoded_json) == decode(b"")


def test_real_mcap_ros2_fallback_keys_schemas_by_definition(tmp_dir, test_session):
    pytest.importorskip("mcap_ros2")
    factory = Ros2CdrDecoderFactory()
    a = read_bag(
        tmp_dir,
        test_session,
        ros2_bag_bytes(
            [("/a", "pkg/msg/Custom", "ros2msg", "cdr", INT32_7, 0)],
            1,
            schema_data=b"int32 x",
        ),
        name="a.mcap",
    )
    b_payload = b"\x00\x01\x00\x00" + struct.pack("<f", 1.0)
    b = read_bag(
        tmp_dir,
        test_session,
        ros2_bag_bytes(
            [("/b", "pkg/msg/Custom", "ros2msg", "cdr", b_payload, 0)],
            1,
            schema_data=b"float32 x",
        ),
        name="b.mcap",
    )
    (msg_a,) = a.messages(decoder_factories=[factory])
    (msg_b,) = b.messages(decoder_factories=[factory])
    assert msg_a.decoded.x == 7
    assert msg_b.decoded.x == 1.0
    assert json.loads(msg_a.decoded_json) == {"x": 7}
    assert json.loads(msg_b.decoded_json) == {"x": 1.0}


@pytest.fixture
def unfinalized_bag(tmp_dir, test_session):
    data = ros2_bag_bytes(use_statistics=False)
    return read_bag(tmp_dir, test_session, data, allow_full_scan=True)


@pytest.fixture
def scan_calls(monkeypatch):
    calls = []
    real = mcap_module._scan_messages

    def spy(*args, **kwargs):
        calls.append(args[4])
        return real(*args, **kwargs)

    monkeypatch.setattr(mcap_module, "_scan_messages", spy)
    return calls


def test_unfinalized_bag_scan_auto_decodes(unfinalized_bag, scan_calls):
    msgs = by_topic(
        list(unfinalized_bag.messages(decoder_factories=None, allow_full_scan=True))[:6]
    )
    assert scan_calls == [()]
    assert msgs["/joint_states"].decoded["name"] == ["j1", "j2"]
    assert (msgs["/imu/data"].header_stamp_ns, msgs["/imu/data"].frame_id) == (
        3_000_000_004,
        "imu_link",
    )
    assert "data" not in msgs["/camera/image_raw"].decoded
    assert msgs["/camera/image_raw"].decode_ros2()["data"] == bgr_padded_data()
    assert msgs["/camera/image_raw"].to_image().to_rgb().tolist() == expected_rgb()
    assert msgs["/meta"].decoded is None
    assert msgs["/raw_cdr"].decoded is None


def test_unfinalized_bag_scan_without_decoding(unfinalized_bag, scan_calls):
    msgs = list(unfinalized_bag.messages(decoder_factories=(), allow_full_scan=True))
    assert scan_calls == [()]
    assert len(msgs) == 12
    for msg in msgs:
        assert msg.decoded is None
        assert (msg.decoded_json, msg.header_stamp_ns, msg.frame_id) == ("", None, "")


def test_unfinalized_bag_scan_with_explicit_factories(unfinalized_bag, scan_calls):
    factory = Ros2CdrDecoderFactory()
    with pytest.raises(DecoderNotFoundError):
        list(
            unfinalized_bag.messages(decoder_factories=[factory], allow_full_scan=True)
        )
    msgs = list(
        unfinalized_bag.messages(
            ["/joint_states", "/meta"],
            decoder_factories=[factory, _JsonDict()],
            allow_full_scan=True,
        )
    )
    assert len(scan_calls) == 2
    assert all(len(factories) == 2 for factories in scan_calls[1:])
    assert [m.topic for m in msgs] == ["/joint_states", "/meta"] * 2
    assert msgs[0].frame_id == "base"
    assert msgs[1].decoded == {"robot": "r1"}


def emit_imu(mcap: McapFile):
    for msg in mcap.messages("/imu"):
        yield msg.to_imu()


def test_imu_covariance_sentinels_round_trip(tmp_dir, test_session):
    unavailable = [-1.0] + [0.0] * 8
    zeros = [0.0] * 9
    imu = ros2_cdr.imu(
        orientation_covariance=unavailable,
        angular_velocity_covariance=zeros,
        linear_acceleration_covariance=[0.5] * 9,
    )
    topics = [("/imu", "sensor_msgs/msg/Imu", "ros2msg", "cdr", imu, 0)]
    (tmp_dir / "imu.mcap").write_bytes(ros2_bag_bytes(topics, repeats=1))
    dc.read_mcap(tmp_dir.as_uri(), session=test_session).gen(
        imu=emit_imu, params=["mcap"], output={"imu": RosImu}
    ).save("ros_imu")
    (saved,) = dc.read_dataset("ros_imu", session=test_session).to_values("imu")
    assert saved.orientation_covariance == unavailable
    assert saved.orientation_covariance[0] == -1.0
    assert saved.angular_velocity_covariance == zeros
    assert saved.linear_acceleration_covariance == [0.5] * 9


def test_diagnostic_repeated_keys_round_trip(tmp_dir, test_session):
    statuses = ((1, "motor", "hot", "hw", (("temp", "41"), ("temp", "43"))),)
    diag = ros2_cdr.diagnostic_array(statuses=statuses)
    topics = [
        (
            "/diagnostics",
            "diagnostic_msgs/msg/DiagnosticArray",
            "ros2msg",
            "cdr",
            diag,
            0,
        )
    ]
    (tmp_dir / "diag.mcap").write_bytes(ros2_bag_bytes(topics, repeats=1))
    dc.read_mcap(tmp_dir.as_uri(), session=test_session).gen(
        status=emit_statuses, params=["mcap"], output={"status": RosDiagnosticStatus}
    ).save("ros_dup_keys")
    (status,) = dc.read_dataset("ros_dup_keys", session=test_session).to_values(
        "status"
    )
    assert status.values == [
        RosKeyValue(key="temp", value="41"),
        RosKeyValue(key="temp", value="43"),
    ]


def emit_nan_and_image(mcap: McapFile):
    yield from mcap.messages(
        ["/camera/image_raw", "/nan_joint"], decoder_factories=None
    )


@pytest.mark.parametrize("decoded_first", [True, False])
def test_reloaded_messages_decode_ros2_in_either_access_order(
    tmp_dir, test_session, decoded_first
):
    nan_joint = ros2_cdr.joint_state(position=[float("nan"), 1.0])
    topics = [
        ("/camera/image_raw", "sensor_msgs/msg/Image", "ros2msg", "cdr", IMAGE, 0),
        ("/nan_joint", "sensor_msgs/msg/JointState", "ros2msg", "cdr", nan_joint, 1),
    ]
    (tmp_dir / "nan.mcap").write_bytes(ros2_bag_bytes(topics, repeats=1))
    name = f"ros_access_{decoded_first}"
    dc.read_mcap(tmp_dir.as_uri(), session=test_session).gen(
        msg=emit_nan_and_image, params=["mcap"], output={"msg": McapMessage}
    ).save(name)
    image, joint = (
        dc.read_dataset(name, session=test_session)
        .order_by("msg.log_time")
        .to_values("msg")
    )
    if decoded_first:
        assert "data" not in image.decoded
        assert joint.decoded["position"] == [None, 1.0]
    full_image = image.decode_ros2()
    full_joint = joint.decode_ros2()
    assert full_image["data"] == bgr_padded_data()
    assert math.isnan(full_joint["position"][0])
    assert "data" not in image.decoded
    assert joint.decoded["position"] == [None, 1.0]
    assert image.to_image().to_rgb().tolist() == expected_rgb()


def emit_auto_decoded_subset(mcap: McapFile):
    yield from mcap.messages(["/joint_states", "/imu/data"], decoder_factories=None)


def test_auto_decoded_messages_save_and_reload_identically(bag_dir, test_session):
    dc.read_mcap(bag_dir.as_uri(), session=test_session).gen(
        msg=emit_auto_decoded_subset, params=["mcap"], output={"msg": McapMessage}
    ).save("ros_on_demand")
    reloaded = dc.read_dataset("ros_on_demand", session=test_session)
    msgs = reloaded.order_by("msg.log_time").to_values("msg")
    assert [(m.topic, m.header_stamp_ns, m.frame_id) for m in msgs[:2]] == [
        ("/joint_states", 1_000_000_002, "base"),
        ("/imu/data", 3_000_000_004, "imu_link"),
    ]
    assert msgs[0].decoded["name"] == ["j1", "j2"]
    assert reloaded.filter(dc.C("msg.frame_id") == "imu_link").count() == 2


def emit_images(mcap: McapFile):
    for msg in mcap.messages("/camera/image_raw"):
        yield msg.to_image()


def test_image_dataset_reloads_with_an_empty_model_store(
    bag_dir, test_session, empty_model_store
):
    dc.read_mcap(bag_dir.as_uri(), session=test_session).gen(
        image=emit_images, params=["mcap"], output={"image": RosImage}
    ).save("ros_images_only")
    from datachain.lib.model_store import ModelStore

    ModelStore.store.clear()
    reloaded = dc.read_dataset("ros_images_only", session=test_session)
    assert reloaded.schema["image"] is RosImage
    images = reloaded.to_values("image")
    assert len(images) == 2
    for image in images:
        assert type(image) is RosImage
        assert (image.height, image.width, image.encoding, image.step) == (
            2,
            3,
            "bgr8",
            12,
        )
        assert image.data_len == len(bgr_padded_data())
        assert image.data == b""


class _CompressedImageObj:
    def __init__(self, frame_id: str, fmt: str, data: bytes):
        self.header = types.SimpleNamespace(
            stamp=types.SimpleNamespace(sec=7, nanosec=8), frame_id=frame_id
        )
        self.format = fmt
        self.data = data


class _Float32ArrayObj:
    def __init__(self, values: list[float]):
        self.data = values


class _NonBundledRosDecoderFactory:
    def decoder_for(self, message_encoding, schema):
        if message_encoding != "cdr" or schema is None:
            return None
        if schema.name == "sensor_msgs/msg/CompressedImage":
            return lambda raw: _CompressedImageObj("cam0", "jpeg", raw)
        if schema.name == "std_msgs/msg/Float32MultiArray":
            return lambda raw: _Float32ArrayObj(list(struct.unpack("<3f", raw)))
        return None


def test_non_bundled_decoder_preserves_live_decoded_object_and_falls_back_on_reload(
    tmp_dir, test_session
):
    jpeg_bytes = b"\xff\xd8\xff\xe0" + b"\x12\x34" * 64
    float_bytes = struct.pack("<3f", 1.0, float("inf"), float("nan"))
    topics = [
        (
            "/cam/compressed",
            "sensor_msgs/msg/CompressedImage",
            "ros2msg",
            "cdr",
            jpeg_bytes,
            0,
        ),
        (
            "/floats",
            "std_msgs/msg/Float32MultiArray",
            "ros2msg",
            "cdr",
            float_bytes,
            1,
        ),
    ]
    bag = read_bag(tmp_dir, test_session, ros2_bag_bytes(topics, repeats=1))
    msgs = by_topic(bag.messages(decoder_factories=[_NonBundledRosDecoderFactory()]))

    comp = msgs["/cam/compressed"]
    assert isinstance(comp.decoded, _CompressedImageObj)
    assert comp.decoded.format == "jpeg"
    assert comp.decoded.data == jpeg_bytes
    assert comp.decoded.header.frame_id == "cam0"
    assert comp.decode_ros2() is comp.decoded
    assert (comp.header_stamp_ns, comp.frame_id) == (7 * SEC + 8, "cam0")
    assert json.loads(comp.decoded_json) == {
        "header": {"stamp": {"sec": 7, "nanosec": 8}, "frame_id": "cam0"},
        "format": "jpeg",
    }

    floats = msgs["/floats"]
    assert isinstance(floats.decoded, _Float32ArrayObj)
    assert floats.decoded.data[0] == 1.0
    assert math.isinf(floats.decoded.data[1])
    assert math.isnan(floats.decoded.data[2])
    assert floats.decode_ros2() is floats.decoded
    assert json.loads(floats.decoded_json) == {"data": [1.0, None, None]}

    # After SQL save/reload, private _decoded is gone and .decoded falls back to JSON.
    reloaded_comp = McapMessage.model_validate(comp.model_dump())
    assert reloaded_comp.decoded == {
        "header": {"stamp": {"sec": 7, "nanosec": 8}, "frame_id": "cam0"},
        "format": "jpeg",
    }
    reloaded_floats = McapMessage.model_validate(floats.model_dump())
    assert reloaded_floats.decoded == {"data": [1.0, None, None]}


def test_ros_image_lazy_to_rgb_chained_map_without_saving(bag_dir, test_session):
    shapes = (
        dc.read_mcap(bag_dir.as_uri(), session=test_session)
        .gen(img=emit_images, params=["mcap"], output={"img": RosImage})
        .map(shape=lambda img: list(img.to_rgb().shape), output={"shape": list[int]})
        .to_values("shape")
    )
    assert shapes == [[2, 3, 3], [2, 3, 3]]


def test_ros_image_lazy_to_rgb_after_save_and_read_dataset(bag_dir, test_session):
    chain = dc.read_mcap(bag_dir.as_uri(), session=test_session).gen(
        img=emit_images, params=["mcap"], output={"img": RosImage}
    )
    in_memory = chain.order_by("img.log_time").to_values("img")
    chain.save("ros_images_lazy")

    reloaded = dc.read_dataset("ros_images_lazy", session=test_session)
    images = reloaded.order_by("img.log_time").to_values("img")
    assert len(images) == 2
    for before, after in zip(in_memory, images, strict=True):
        assert after == before
        assert after.data == b""
        assert after.to_rgb().tolist() == expected_rgb()
        assert after == before


def test_ros_image_lazy_to_rgb_disambiguates_duplicate_log_time(tmp_dir, test_session):
    img_a = ros2_cdr.image(1, 1, "rgb8", 3, bytes([10, 20, 30]))
    img_b = ros2_cdr.image(1, 1, "rgb8", 3, bytes([40, 50, 60]))
    buf = io.BytesIO()
    w = McapWriter(buf, chunk_size=256, use_statistics=True)
    w.start(profile="ros2")
    sid = w.register_schema("sensor_msgs/msg/Image", "ros2msg", b"")
    ch = w.register_channel("/camera/image_raw", "cdr", sid)
    w.add_message(ch, log_time=T0, data=img_a, publish_time=T0)
    w.add_message(ch, log_time=T0, data=img_b, publish_time=T0)
    w.finish()
    (tmp_dir / "dup_time.mcap").write_bytes(buf.getvalue())

    dc.read_mcap(tmp_dir.as_uri(), session=test_session).gen(
        img=emit_images, params=["mcap"], output={"img": RosImage}
    ).save("ros_images_dup_time")
    reloaded = (
        dc.read_dataset("ros_images_dup_time", session=test_session)
        .order_by("img.message_index")
        .to_values("img")
    )
    assert [img.message_index for img in reloaded] == [0, 1]
    assert reloaded[0].to_rgb().tolist() == [[[10, 20, 30]]]
    assert reloaded[1].to_rgb().tolist() == [[[40, 50, 60]]]


def test_ros_image_lazy_to_rgb_via_intermediate_mcap_message(tmp_dir, test_session):
    img_a = ros2_cdr.image(1, 1, "rgb8", 3, bytes([10, 20, 30]))
    img_b = ros2_cdr.image(1, 1, "rgb8", 3, bytes([40, 50, 60]))
    buf = io.BytesIO()
    w = McapWriter(buf, chunk_size=256, use_statistics=True)
    w.start(profile="ros2")
    sid = w.register_schema("sensor_msgs/msg/Image", "ros2msg", b"")
    ch = w.register_channel("/camera/image_raw", "cdr", sid)
    w.add_message(ch, log_time=T0, data=img_a, publish_time=T0)
    w.add_message(ch, log_time=T0, data=img_b, publish_time=T0)
    w.finish()
    (tmp_dir / "dup_time_msg.mcap").write_bytes(buf.getvalue())

    chain = dc.read_mcap(tmp_dir.as_uri(), session=test_session)
    messages = chain.gen(
        msg=emit_messages, params=["mcap"], output={"msg": dc.McapMessage}
    )
    images = messages.map(
        frame=lambda msg: msg.to_image(),
        output={"frame": RosImage},
    )
    images.save("frames_via_mcap_message")

    reloaded = (
        dc.read_dataset("frames_via_mcap_message", session=test_session)
        .order_by("frame.message_index")
        .to_values("frame")
    )
    assert len(reloaded) == 2
    assert [f.message_index for f in reloaded] == [0, 1]
    assert all(f.mcap is not None and f.data == b"" for f in reloaded)
    assert reloaded[0].to_rgb().tolist() == [[[10, 20, 30]]]
    assert reloaded[1].to_rgb().tolist() == [[[40, 50, 60]]]


def test_epoch_zero_header_stamp_distinct_from_undecoded(tmp_dir, test_session):
    epoch_zero_joint = ros2_cdr.joint_state(sec=0, nanosec=0, frame_id="epoch0")
    topics = [
        (
            "/joint_epoch0",
            "sensor_msgs/msg/JointState",
            "ros2msg",
            "cdr",
            epoch_zero_joint,
            0,
        ),
        ("/meta", "Meta", "jsonschema", "json", META, 1),
    ]
    (tmp_dir / "epoch0.mcap").write_bytes(ros2_bag_bytes(topics, repeats=1))
    dc.read_mcap(tmp_dir.as_uri(), session=test_session).gen(
        msg=emit_messages, params=["mcap"], output={"msg": McapMessage}
    ).save("mcap_epoch0")
    reloaded = dc.read_dataset("mcap_epoch0", session=test_session)
    msgs = by_topic(reloaded.to_values("msg"))
    assert msgs["/joint_epoch0"].header_stamp_ns == 0
    assert msgs["/meta"].header_stamp_ns is None
    assert reloaded.filter(dc.C("msg.header_stamp_ns").is_not(None)).to_values(
        "msg.topic"
    ) == ["/joint_epoch0"]
