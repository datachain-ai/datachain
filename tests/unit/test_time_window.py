from __future__ import annotations

import builtins
import io
import sys
import types
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest
from PIL import Image as PilImage
from pydantic import ValidationError

import datachain as dc
from datachain.lib.file import File, VideoFile, VideoFragment
from datachain.lib.mcap import McapFile, McapSlice
from datachain.lib.time_window import TimeWindow, to_rerun


def _make_image_bytes(
    fmt: str = "PNG", color: tuple[int, int, int] = (255, 0, 0)
) -> bytes:
    buf = io.BytesIO()
    PilImage.new("RGB", (4, 4), color=color).save(buf, format=fmt)
    return buf.getvalue()


def test_top_level_exports():
    assert dc.TimeWindow is TimeWindow
    assert not hasattr(dc, "to_rerun")
    assert "TimeWindow" in dc.__all__
    assert "to_rerun" not in dc.__all__


def _make_deep_dict(depth: int) -> dict:
    cur: dict = {"leaf": 1}
    for _ in range(depth):
        cur = {"a": cur}
    return cur


def test_time_window_defaults_and_properties():
    w = TimeWindow(uid="ep_001", start_s=1.5, end_s=4.0)
    assert w.file is None
    assert w.clock == "episode"
    assert w.streams == []
    assert w.reason == ""
    assert w.severity == "warn"
    assert w.measurements == {}
    assert w.start_ns is None
    assert w.end_ns is None
    assert w.duration_s == pytest.approx(2.5)


def test_time_window_coerces_file_subclass_to_base_file():
    class DummyCatalog:
        pass

    catalog = DummyCatalog()
    mcap = McapFile(
        source="s3://bucket",
        path="runs/ep_001.mcap",
        size=1024,
        version="v1",
        etag="abc",
        is_latest=False,
    )
    mcap._set_stream(catalog)  # type: ignore[arg-type]

    w = TimeWindow(uid="ep_001", file=mcap, start_s=0.0, end_s=1.0)
    assert type(w.file) is File
    assert w.file.source == "s3://bucket"
    assert w.file.path == "runs/ep_001.mcap"
    assert w.file.size == 1024
    assert w.file.version == "v1"
    assert w.file.etag == "abc"
    assert w.file.is_latest is False
    assert w.file._catalog is catalog


def test_time_window_zero_duration_and_pre_epoch_utc():
    point = TimeWindow(uid="ep", start_s=3.0, end_s=3.0)
    assert point.duration_s == 0.0

    pre_epoch = TimeWindow(
        uid="hist",
        start_s=-10.0,
        end_s=-5.0,
        clock="utc_epoch",
    )
    assert pre_epoch.duration_s == pytest.approx(5.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"start_s": 5.0, "end_s": 4.0},
        {"start_s": -0.1, "end_s": 1.0, "clock": "episode"},
        {"start_s": -1.0, "end_s": 1.0, "clock": "log_ns"},
        {"start_s": -1.0, "end_s": 1.0, "clock": "header_stamp"},
        {"start_s": float("nan"), "end_s": 1.0},
        {"start_s": 0.0, "end_s": float("inf")},
        {"start_s": float("-inf"), "end_s": 1.0, "clock": "utc_epoch"},
        {"start_s": True, "end_s": 2.0},
        {"start_s": 0.0, "end_s": False},
        {"start_s": 0.0, "end_s": 1.0, "start_ns": 10},
        {"start_s": 0.0, "end_s": 1.0, "start_ns": 20, "end_ns": 10},
        {"start_s": 0.0, "end_s": 1.0, "start_ns": True, "end_ns": 10},
        {"start_s": 0.0, "end_s": 1.0, "clock": "utc_epoch", "epoch_origin_ns": True},
        {"start_s": 0.0, "end_s": 1.0, "clock": "episode", "epoch_origin_ns": 100},
        {
            "start_s": 5.0,
            "end_s": 6.0,
            "start_ns": 100,
            "end_ns": 200,
            "clock": "log_ns",
        },
        {
            "start_s": 1_700_000_001.0,
            "end_s": 1_700_000_001.0,
            "start_ns": 1_700_000_000_000_000_000,
            "end_ns": 1_700_000_000_000_000_000,
            "clock": "log_ns",
        },
        {"start_s": 0.0, "end_s": 1.0, "start_ns": 2**70, "end_ns": 2**70 + 1},
        {
            "start_s": -1e10,
            "end_s": 0.0,
            "start_ns": -(1 << 63),
            "end_ns": 0,
            "clock": "utc_epoch",
        },
        {"start_s": 0.0, "end_s": 1.0, "clock": "monotonic"},
        {"start_s": 0.0, "end_s": 1.0, "severity": "critical"},
        {"start_s": 0.0, "end_s": 1.0, "measurements": "not a dict"},
        {"start_s": 0.0, "end_s": 1.0, "measurements": [1, 2, 3]},
        {"start_s": 0.0, "end_s": 1.0, "measurements": {1: "bad"}},
        {"start_s": 0.0, "end_s": 1.0, "measurements": {"x": float("nan")}},
        {"start_s": 0.0, "end_s": 1.0, "measurements": {"n": float("inf")}},
        {"start_s": 0.0, "end_s": 1.0, "measurements": {"n": np.float32("nan")}},
        {"start_s": 0.0, "end_s": 1.0, "measurements": {"bad": object()}},
        {"start_s": 0.0, "end_s": 1.0, "measurements": _make_deep_dict(70)},
    ],
)
def test_time_window_validation_errors(kwargs):
    with pytest.raises(ValidationError):
        TimeWindow(uid="ep", **kwargs)


def test_time_window_validate_assignment_prevents_invalid_mutation():
    w = TimeWindow(uid="ep", start_s=1.0, end_s=2.0)
    with pytest.raises(ValidationError):
        w.end_s = 0.0
    with pytest.raises(ValidationError):
        w.severity = "bogus"
    assert w.end_s == 2.0
    assert w.severity == "warn"


def test_from_mcap_slice():
    t0 = 1_700_000_000_000_000_000
    mcap = McapFile(source="s3://robotics-bucket", path="runs/ep_42.mcap")
    sl = McapSlice(
        mcap=mcap, start=t0, end=t0 + 2_500_000_000, topics=["/cam/front", "/imu"]
    )

    w = TimeWindow.from_mcap_slice(
        sl,
        reason="frozen_camera",
        severity="fail",
        measurements={"drift_ms": 18.5, "dropped": 3},
    )
    assert w.uid == "s3://robotics-bucket/runs/ep_42.mcap"
    assert type(w.file) is File
    assert w.file.source == "s3://robotics-bucket"
    assert w.file.path == "runs/ep_42.mcap"
    assert w.clock == "log_ns"
    assert w.start_ns == t0
    assert w.end_ns == t0 + 2_500_000_000
    assert w.start_s == pytest.approx(1_700_000_000.0)
    assert w.end_s == pytest.approx(1_700_000_002.5)
    assert w.duration_s == pytest.approx(2.5)
    assert w.streams == ["/cam/front", "/imu"]
    assert w.reason == "frozen_camera"
    assert w.severity == "fail"
    assert w.measurements == {"drift_ms": 18.5, "dropped": 3}


def test_from_mcap_slice_default_uid_avoids_stem_collisions():
    t0 = 1_700_000_000_000_000_000
    w_a = TimeWindow.from_mcap_slice(
        McapSlice(
            mcap=McapFile(source="s3://bucket", path="a/run_001.mcap"),
            start=t0,
            end=t0 + 1_000_000_000,
        )
    )
    w_b = TimeWindow.from_mcap_slice(
        McapSlice(
            mcap=McapFile(source="s3://bucket", path="b/run_001.mcap"),
            start=t0,
            end=t0 + 1_000_000_000,
        )
    )
    assert w_a.uid == "s3://bucket/a/run_001.mcap"
    assert w_b.uid == "s3://bucket/b/run_001.mcap"
    assert w_a.uid != w_b.uid


def test_from_mcap_slice_preserves_one_nanosecond_interval_and_single_stream():
    t0 = 1_700_000_000_000_000_000
    mcap = McapFile(source="https://cdn.example.com", path="ep.mcap")
    sl = McapSlice(mcap=mcap, start=t0, end=t0 + 1)

    w = TimeWindow.from_mcap_slice(sl, streams="/imu")
    assert w.start_ns == t0
    assert w.end_ns == t0 + 1
    assert w.duration_s == pytest.approx(1e-9)
    assert w.streams == ["/imu"]

    w_ns = TimeWindow.from_mcap_slice(McapSlice(mcap=mcap, start=t0 + 1, end=t0 + 2))
    qs = parse_qs(urlsplit(w_ns.foxglove_url()).query)
    assert qs["time"] == ["2023-11-14T22:13:20.000000001Z"]


def test_from_mcap_slice_rejects_inverted_nanosecond_bounds():
    t0 = 1_700_000_000_000_000_000
    mcap = McapFile(source="s3://bucket", path="ep.mcap")
    sl = McapSlice(mcap=mcap, start=t0 + 1, end=t0)
    with pytest.raises(ValueError, match="must be >= start"):
        TimeWindow.from_mcap_slice(sl)


def test_from_mcap_slice_boot_relative_and_epoch_origin():
    mcap = McapFile(source="s3://bucket", path="ep.mcap")
    sl = McapSlice(mcap=mcap, start=5_000_000_000, end=7_000_000_000)

    rel = TimeWindow.from_mcap_slice(sl, clock="episode")
    assert rel.clock == "episode"
    assert rel.start_ns == 5_000_000_000
    assert rel.end_ns == 7_000_000_000

    shifted = TimeWindow.from_mcap_slice(
        sl, clock="utc_epoch", epoch_origin_s=1_700_000_000.0
    )
    assert shifted.clock == "utc_epoch"
    assert shifted.start_ns == 1_700_000_005_000_000_000
    assert shifted.end_ns == 1_700_000_007_000_000_000

    exact = TimeWindow.from_mcap_slice(
        sl,
        clock="utc_epoch",
        epoch_origin_ns=1_700_000_000_123_456_789,
        measurements={"max_luma": np.float32(12.5), "count": np.int64(7)},
    )
    assert exact.start_ns == 1_700_000_005_123_456_789
    assert exact.measurements == {"count": 7, "max_luma": 12.5}

    with pytest.raises(ValueError, match="at most one"):
        TimeWindow.from_mcap_slice(
            sl, clock="utc_epoch", epoch_origin_s=1.0, epoch_origin_ns=1
        )

    with pytest.raises(ValueError, match="require an absolute clock"):
        TimeWindow.from_mcap_slice(sl, clock="episode", epoch_origin_s=1_700_000_000.0)

    with pytest.raises(ValidationError, match="Measurement keys must be strings"):
        TimeWindow.from_mcap_slice(sl, measurements={1: "bad"})  # type: ignore[dict-item]


def test_from_video_fragment_and_epoch_origin():
    video = VideoFile(source="gs://fleet-videos", path="cam0/clip_07.mp4")
    frag = VideoFragment(video=video, start=12.25, end=15.75)

    w_default = TimeWindow.from_video_fragment(frag)
    assert w_default.uid == "gs://fleet-videos/cam0/clip_07.mp4"
    assert type(w_default.file) is File
    assert w_default.file.source == "gs://fleet-videos"
    assert w_default.file.path == "cam0/clip_07.mp4"

    w = TimeWindow.from_video_fragment(
        frag,
        uid="custom_uid",
        reason="idle_tail",
        severity="info",
        streams="cam0",
        measurements={"luma_mean": 42.1},
    )
    assert w.uid == "custom_uid"
    assert type(w.file) is File
    assert w.file.source == "gs://fleet-videos"
    assert w.file.path == "cam0/clip_07.mp4"
    assert w.clock == "episode"
    assert w.start_s == pytest.approx(12.25)
    assert w.end_s == pytest.approx(15.75)
    assert w.duration_s == pytest.approx(3.5)
    assert w.streams == ["cam0"]

    with pytest.raises(ValueError, match="epoch_origin_s is required"):
        TimeWindow.from_video_fragment(frag, clock="utc_epoch")

    with pytest.raises(ValueError, match="requires an absolute clock"):
        TimeWindow.from_video_fragment(
            frag, clock="episode", epoch_origin_s=1_700_000_000.0
        )

    abs_w = TimeWindow.from_video_fragment(
        frag, clock="utc_epoch", epoch_origin_s=1_700_000_000.0
    )
    assert abs_w.start_s == pytest.approx(1_700_000_012.25)
    assert abs_w.end_s == pytest.approx(1_700_000_015.75)

    inverted = VideoFragment(video=video, start=1e-8, end=0.0)
    with pytest.raises(ValueError, match="must be >= start"):
        TimeWindow.from_video_fragment(
            inverted, clock="utc_epoch", epoch_origin_s=1_700_000_000.0
        )


def test_foxglove_url_absolute_clocks_and_encoding():
    file = File(source="https://cdn.example.com", path="bags/ep 1.mcap?sig=a&b=c#frag")
    expected_url = "https://cdn.example.com/bags/ep 1.mcap?sig=a&b=c#frag"
    w = TimeWindow(
        uid="ep1",
        file=file,
        start_s=1_700_000_000.5,
        end_s=1_700_000_005.0,
        clock="log_ns",
    )
    url = w.foxglove_url()
    parsed = urlsplit(url)
    assert parsed.scheme == "https"
    assert parsed.netloc == "app.foxglove.dev"
    assert parsed.path == "/~/view"
    qs = parse_qs(parsed.query)
    assert qs["ds"] == ["remote-file"]
    assert qs["ds.url"] == [expected_url]
    assert qs["time"] == ["2023-11-14T22:13:20.500000Z"]
    assert "sig=a&b=c" not in parsed.query


def test_foxglove_url_relative_clocks_omit_time():
    http_file = File(source="https://cdn.example.com", path="ep1.mcap")
    for clock in ("episode", "header_stamp"):
        w = TimeWindow(
            uid="ep1",
            file=http_file,
            start_s=12.0,
            end_s=20.0,
            clock=clock,
        )
        qs = parse_qs(urlsplit(w.foxglove_url()).query)
        assert qs["ds"] == ["remote-file"]
        assert qs["ds.url"] == ["https://cdn.example.com/ep1.mcap"]
        assert "time" not in qs


def test_foxglove_url_custom_base_and_file_url_override():
    w = TimeWindow(
        uid="ep1",
        file=File(source="", path="local/path/ep1.mcap"),
        start_s=1_700_000_000.0,
        end_s=1_700_000_010.0,
        clock="utc_epoch",
    )
    url = w.foxglove_url(
        base_url="https://studio.internal/view?layoutId=abc&ds=old",
        file_url="https://storage.internal/presigned/ep1.mcap",
    )
    parsed = urlsplit(url)
    assert parsed.path == "/view"
    qs = parse_qs(parsed.query)
    assert qs["layoutId"] == ["abc"]
    assert qs["ds"] == ["remote-file"]
    assert qs["ds.url"] == ["https://storage.internal/presigned/ep1.mcap"]
    assert qs["time"] == ["2023-11-14T22:13:20Z"]


@pytest.mark.parametrize(
    "file,base_url,file_url",
    [
        (None, "https://app.foxglove.dev", None),
        (File(source="", path="local/ep.mcap"), "https://app.foxglove.dev", None),
        (File(source="s3://bucket", path="ep.mcap"), "https://app.foxglove.dev", None),
        (
            File(source="https://example.com", path="a.mcap"),
            "javascript:alert(1)",
            None,
        ),
        (File(source="https://example.com", path="a.mcap"), "https://:443", None),
        (File(source="https://example.com", path="a.mcap"), "https://host:99999", None),
        (
            File(source="https://example.com", path="a.mcap"),
            "https://app.foxglove.dev",
            "data:text/html,hi",
        ),
        (None, "https://app.foxglove.dev", "javascript:alert(1)"),
    ],
)
def test_foxglove_url_validation_errors(file, base_url, file_url):
    w = TimeWindow(uid="ep1", file=file, start_s=0.0, end_s=1.0)
    with pytest.raises(ValueError):
        w.foxglove_url(base_url=base_url, file_url=file_url)


def test_foxglove_url_out_of_range_timestamp():
    huge = TimeWindow(
        uid="ep1",
        file=File(source="https://example.com", path="a.mcap"),
        start_s=1e20,
        end_s=1e20 + 1,
        clock="utc_epoch",
    )
    with pytest.raises(ValueError, match="RFC3339"):
        huge.foxglove_url()


def test_to_rerun_missing_dependency_error(monkeypatch, tmp_path):
    real_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "rerun" or name.startswith("rerun."):
            raise ImportError("No module named 'rerun'")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.delitem(sys.modules, "rerun", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)

    w = TimeWindow(uid="ep1", start_s=1.0, end_s=2.0)
    with pytest.raises(ImportError, match="pip install rerun-sdk"):
        w.to_rerun(tmp_path / "out.rrd")


def _install_modern_fake_rerun(monkeypatch):
    events: list[tuple] = []

    class FakeRecordingStream:
        def __init__(self, app_id: str, recording_id: str | None = None):
            self._path: Path | None = None
            events.append(("init", app_id, recording_id))

        def save(self, path: str):
            self._path = Path(path)
            self._path.write_bytes(b"RRD-MOCK")
            events.append(("save", path))

        def set_time(self, timeline: str, **kwargs):
            events.append(("set_time", timeline, kwargs))

        def log(self, entity_path: str, archetype):
            events.append(("log", entity_path, archetype))

        def flush(self):
            events.append(("flush",))

        def disconnect(self):
            events.append(("disconnect",))

    def fake_encoded_image(
        contents: bytes | None = None, *, media_type: str | None = None
    ):
        if contents is not None and media_type is None:
            raise ValueError("Must provide 'media_type' when 'contents' is provided")
        return (
            "EncodedImage",
            len(contents) if contents is not None else 0,
            media_type,
        )

    fake_rr = types.SimpleNamespace(
        RecordingStream=FakeRecordingStream,
        TextLog=lambda text, level=None: ("TextLog", text, level),
        Scalars=lambda val: ("Scalars", val),
        EncodedImage=fake_encoded_image,
        Image=lambda arr: ("Image", arr.shape),
    )
    monkeypatch.setitem(sys.modules, "rerun", fake_rr)
    return events


def test_to_rerun_modern_sdk_mock_and_reversible_entity_paths(monkeypatch, tmp_path):
    events = _install_modern_fake_rerun(monkeypatch)

    w = TimeWindow(
        uid="ep/1",
        file=File(source="s3://b", path="ep1.mcap"),
        start_s=10.0,
        end_s=12.5,
        clock="episode",
        streams=["/cam0"],
        reason="frozen_camera",
        severity="fail",
        measurements={
            "": 0.5,
            "unnamed": 0.75,
            "a/b": 1.0,
            "a_b": 2.0,
            "huge_int": 10**401,
            "note": "dark",
            "flag": True,
        },
    )
    out = tmp_path / "nested" / "review.rrd"
    png = _make_image_bytes("PNG")
    jpeg = _make_image_bytes("JPEG")
    gif = _make_image_bytes("GIF")
    webp = _make_image_bytes("WEBP")
    pil_img = PilImage.new("CMYK", (2, 3))
    arr = np.full((2, 2, 3), 0.5, dtype=np.float32)

    result = w.to_rerun(
        out,
        recording_id="rec-1",
        frames={
            "cam/png": [(10.5, png)],
            "cam/jpeg": [(10.6, jpeg)],
            "cam/gif": [(10.7, gif)],
            "cam/webp": [(10.8, webp)],
            "cam/pil": [(11.0, pil_img)],
            "cam/np": [(11.5, arr)],
        },
        scalars={"metrics/jerk": [(10.0, 9.2)]},
    )
    assert result == out
    assert out.read_bytes() == b"RRD-MOCK"
    assert events[0] == ("init", "datachain", "rec-1")
    assert ("set_time", "time", {"duration": 10.0}) in events
    assert ("set_time", "time", {"duration": 12.5}) in events

    scalar_paths = [
        ev[1] for ev in events if ev[0] == "log" and "/measurements/" in ev[1]
    ]
    assert len(scalar_paths) == 4
    assert len(set(scalar_paths)) == 4
    assert ("log", "cam/png", ("EncodedImage", len(png), "image/png")) in events
    assert ("log", "cam/jpeg", ("EncodedImage", len(jpeg), "image/jpeg")) in events
    assert ("log", "cam/gif", ("Image", (4, 4, 3))) in events
    assert ("log", "cam/webp", ("Image", (4, 4, 3))) in events
    assert ("log", "cam/pil", ("Image", (3, 2, 3))) in events
    assert ("log", "cam/np", ("Image", (2, 2, 3))) in events
    assert ("log", "metrics/jerk", ("Scalars", 9.2)) in events
    assert ("flush",) in events
    assert events[-1] == ("disconnect",)


def test_to_rerun_one_ns_mcap_window_logs_end_marker(monkeypatch, tmp_path):
    events = _install_modern_fake_rerun(monkeypatch)
    t0 = 1_700_000_000_000_000_000
    mcap = McapFile(source="s3://b", path="ep.mcap")
    w = TimeWindow.from_mcap_slice(McapSlice(mcap=mcap, start=t0, end=t0 + 1))

    to_rerun([w], tmp_path / "ns.rrd")
    text_logs = [ev for ev in events if ev[0] == "log" and ev[2][0] == "TextLog"]
    assert len(text_logs) == 2
    assert text_logs[1][2][1].startswith("[END]")


def test_to_rerun_mixed_clocks_rejected_and_dual_absolute_clocks_keep_timestamp(
    monkeypatch, tmp_path
):
    events = _install_modern_fake_rerun(monkeypatch)
    w_ep = TimeWindow(uid="ep1", start_s=1.0, end_s=2.0, clock="episode")
    w_utc = TimeWindow(
        uid="ep2",
        start_s=1_700_000_000.0,
        end_s=1_700_000_001.0,
        clock="utc_epoch",
    )
    w_log = TimeWindow(
        uid="ep3",
        start_s=1_700_000_002.0,
        end_s=1_700_000_003.0,
        clock="log_ns",
    )

    out_mixed = tmp_path / "mixed.rrd"
    with pytest.raises(ValueError, match="Cannot mix absolute"):
        to_rerun([w_ep, w_utc], out_mixed)
    assert not out_mixed.exists()
    assert events == []

    out_abs = tmp_path / "abs.rrd"
    to_rerun(
        [w_log, w_utc],
        out_abs,
        scalars={"m": [(1_700_000_002.5, 3.0)]},
    )
    time_calls = [ev[2] for ev in events if ev[0] == "set_time"]
    assert all("timestamp" in kw for kw in time_calls)


def test_to_rerun_preserves_existing_file_on_invalid_late_sample(monkeypatch, tmp_path):
    _install_modern_fake_rerun(monkeypatch)
    existing = tmp_path / "good.rrd"
    existing.write_bytes(b"PREVIOUS-GOOD-RRD")

    w = TimeWindow(uid="ep1", start_s=1.0, end_s=2.0)
    with pytest.raises(ValueError, match="Corrupted or truncated"):
        to_rerun(
            [w],
            existing,
            frames={
                "cam": [(1.0, _make_image_bytes("PNG")), (1.5, b"\x89PNG\r\n\x1a\n")]
            },
        )
    assert existing.read_bytes() == b"PREVIOUS-GOOD-RRD"

    with pytest.raises(TypeError, match="finite number"):
        to_rerun([w], existing, scalars={"s": [(True, 1.0)]})
    assert existing.read_bytes() == b"PREVIOUS-GOOD-RRD"

    with pytest.raises(ValueError, match="must be finite"):
        to_rerun([w], existing, scalars={"s": [(1.0, float("nan"))]})
    assert existing.read_bytes() == b"PREVIOUS-GOOD-RRD"


def test_to_rerun_legacy_sdk_uses_new_recording_factory(monkeypatch, tmp_path):
    events: list[tuple] = []

    class LegacyRecordingStream:
        def __init__(self, native_handle):
            if not isinstance(native_handle, object) or isinstance(native_handle, str):
                raise TypeError("Legacy RecordingStream requires native handle")
            self._handle = native_handle

        def save(self, path: str):
            Path(path).write_bytes(b"LEGACY-RRD")
            events.append(("save", path))

        def set_time_seconds(self, timeline: str, seconds: float):
            events.append(("set_time_seconds", timeline, seconds))

        def log(self, entity_path: str, archetype):
            events.append(("log", entity_path, archetype))

    def fake_new_recording(*, application_id: str, recording_id: str | None = None):
        events.append(("new_recording", application_id, recording_id))
        return LegacyRecordingStream(object())

    fake_rr = types.SimpleNamespace(
        RecordingStream=LegacyRecordingStream,
        new_recording=fake_new_recording,
        TextLog=lambda text, level=None: ("TextLog", text, level),
        Scalar=lambda val: ("Scalar", val),
        Image=lambda arr: ("Image", arr.shape),
    )
    monkeypatch.setitem(sys.modules, "rerun", fake_rr)

    w = TimeWindow(
        uid="ep2",
        start_s=1_700_000_000.0,
        end_s=1_700_000_000.0,
        clock="log_ns",
        severity="info",
    )
    out = tmp_path / "legacy.rrd"
    to_rerun(
        [w],
        out,
        frames={"cam": [(1_700_000_000.0, _make_image_bytes("PNG"))]},
        scalars={"s": [(1_700_000_000.0, 1.0)]},
    )
    assert out.read_bytes() == b"LEGACY-RRD"
    assert events[0] == ("new_recording", "datachain", None)
    assert ("set_time_seconds", "time", 1_700_000_000.0) in events
    assert ("log", "cam", ("Image", (4, 4, 3))) in events
    assert ("log", "s", ("Scalar", 1.0)) in events


def test_image_normalization_uint16_signed_float_and_la_pil(monkeypatch, tmp_path):
    from datachain.lib.time_window import _normalize_array_to_uint8

    depth = np.array([[0, 1000, 65535]], dtype=np.uint16)
    assert _normalize_array_to_uint8(depth).tolist() == [[0, 4, 255]]

    signed_float = np.array([[-1.0, 0.0, 1.0]], dtype=np.float32)
    assert _normalize_array_to_uint8(signed_float).tolist() == [[0, 128, 255]]

    wide_float = np.array([[-1e308, 0.0, 1e308]], dtype=np.float64)
    assert _normalize_array_to_uint8(wide_float).tolist() == [[0, 128, 255]]

    high_i64 = np.array([[2**62, 2**62 + 1]], dtype=np.int64)
    assert _normalize_array_to_uint8(high_i64).tolist() == [[0, 255]]

    events = _install_modern_fake_rerun(monkeypatch)
    w = TimeWindow(uid="ep1", start_s=0.0, end_s=1.0)
    la_img = PilImage.new("LA", (3, 2))
    i16_img = PilImage.fromarray(np.array([[0, 32768, 65535]], dtype=np.uint16))
    to_rerun(
        [w],
        tmp_path / "img.rrd",
        frames={"cam/la": [(0.0, la_img)], "cam/depth": [(0.5, i16_img)]},
    )
    assert ("log", "cam/la", ("Image", (2, 3, 4))) in events
    assert ("log", "cam/depth", ("Image", (1, 3))) in events


def test_to_rerun_disconnects_before_cleanup_on_mid_export_failure(
    monkeypatch, tmp_path
):
    events: list[str] = []

    class FailingStream:
        def __init__(self, app_id: str, recording_id: str | None = None):
            pass

        def save(self, path: str):
            Path(path).write_bytes(b"PARTIAL")

        def set_time(self, timeline: str, **kwargs):
            pass

        def log(self, entity_path: str, archetype):
            raise RuntimeError("disk full")

        def disconnect(self):
            events.append("disconnect")

    fake_rr = types.SimpleNamespace(
        RecordingStream=FailingStream,
        TextLog=lambda text, level=None: text,
    )
    monkeypatch.setitem(sys.modules, "rerun", fake_rr)

    out = tmp_path / "keep.rrd"
    out.write_bytes(b"ORIGINAL")
    w = TimeWindow(uid="ep1", start_s=0.0, end_s=1.0)
    with pytest.raises(RuntimeError, match="disk full"):
        to_rerun([w], out)
    assert events == ["disconnect"]
    assert out.read_bytes() == b"ORIGINAL"


def test_to_rerun_real_sdk_smoke(tmp_path):
    pytest.importorskip("rerun")
    w = TimeWindow(uid="ep_real", start_s=0.0, end_s=1.0)
    out = to_rerun(
        [w],
        tmp_path / "real.rrd",
        frames={
            "cam/png": [(0.25, _make_image_bytes("PNG"))],
            "cam/jpeg": [(0.5, _make_image_bytes("JPEG"))],
            "cam/gif": [(0.75, _make_image_bytes("GIF"))],
        },
    )
    assert out.is_file()
    assert out.stat().st_size > 0


def test_from_mcap_slice_rejects_header_stamp_clock():
    from datachain.lib.mcap import McapFile, McapSlice

    sl = McapSlice(
        mcap=McapFile(path="run.mcap"),
        start=1_700_000_000_000_000_000,
        end=1_700_000_001_000_000_000,
        topics=["/cam"],
    )
    with pytest.raises(ValueError, match="header_stamp"):
        TimeWindow.from_mcap_slice(sl, clock="header_stamp")


def test_from_file_preserves_uri_scheme_and_presigned_foxglove_url(tmp_path):
    t0 = 1_700_000_000_000_000_000
    runs_dir = tmp_path / "runs"
    local_mcap = McapFile(source=runs_dir.as_uri(), path="ep_01.mcap")
    w_local = TimeWindow.from_mcap_slice(
        McapSlice(mcap=local_mcap, start=t0, end=t0 + 1)
    )
    assert w_local.uid == (runs_dir / "ep_01.mcap").as_uri()
    assert type(w_local.file) is File
    assert w_local.file.source == runs_dir.as_uri()
    assert w_local.file.path == "ep_01.mcap"

    videos_dir = tmp_path / "videos"
    local_video = VideoFile(source=videos_dir.as_uri(), path="clip.mp4")
    w_vid = TimeWindow.from_video_fragment(
        VideoFragment(video=local_video, start=0.0, end=2.0)
    )
    assert w_vid.uid == (videos_dir / "clip.mp4").as_uri()
    assert type(w_vid.file) is File
    assert w_vid.file.source == videos_dir.as_uri()
    assert w_vid.file.path == "clip.mp4"

    # Catalog-backed cloud file resolves presigned URL for foxglove_url()
    calls: list[tuple[str, int, str | None]] = []

    class FakeClient:
        def get_uri(self, rel_path: str) -> str:
            return f"s3://robotics-bucket/{rel_path}"

        def url(
            self,
            path: str,
            expires: int = 3600,
            version_id: str | None = None,
        ) -> str:
            calls.append((path, expires, version_id))
            return f"https://signed.example.com/{path}?v={version_id}&exp={expires}"

    class FakeCatalog:
        def get_client(self, source: str) -> FakeClient:
            assert source == "s3://robotics-bucket"
            return FakeClient()

    cloud_mcap = McapFile(
        source="s3://robotics-bucket", path="runs/ep_99.mcap", version="v42"
    )
    cloud_mcap._set_stream(FakeCatalog())  # type: ignore[arg-type]
    w_cloud = TimeWindow.from_mcap_slice(
        McapSlice(mcap=cloud_mcap, start=t0, end=t0 + 1_000_000_000)
    )
    assert w_cloud.uid == "s3://robotics-bucket/runs/ep_99.mcap"
    assert type(w_cloud.file) is File
    fg_url = w_cloud.foxglove_url(expires=600)
    qs = parse_qs(urlsplit(fg_url).query)
    assert qs["ds.url"] == ["https://signed.example.com/runs/ep_99.mcap?v=v42&exp=600"]
    assert qs["time"] == ["2023-11-14T22:13:20Z"]
    assert calls == [("runs/ep_99.mcap", 600, "v42")]


@pytest.mark.parametrize(
    "remote_path",
    [
        "s3://bucket/out.rrd",
        Path("s3://bucket/out.rrd"),
        r"s3:\bucket\out.rrd",
        "gs://bucket/out.html",
        "az://container/out.rrd",
        "https://example.com/out.html",
        "http://example.com/out.rrd",
        "file:///tmp/out.html",
    ],
)
def test_remote_output_uri_rejected_explicitly(tmp_path, monkeypatch, remote_path):
    monkeypatch.chdir(tmp_path)
    w = TimeWindow(uid="ep1", start_s=0.0, end_s=1.0)

    with pytest.raises(ValueError, match="Remote or URI output_path is not supported"):
        to_rerun([w], remote_path)

    # Must not create stray local directories like ./s3:/...
    assert list(tmp_path.iterdir()) == []


def test_to_rerun_disabled_or_noop_save_preserves_existing_file(monkeypatch, tmp_path):
    existing = tmp_path / "existing.rrd"
    existing.write_bytes(b"VALID-EXISTING-RRD")
    w = TimeWindow(uid="ep1", start_s=0.0, end_s=1.0)

    # Case 1: RecordingStream reports is_enabled() == False (e.g. RERUN=off)
    save_calls: list[str] = []

    class DisabledStream:
        def __init__(self, app_id: str, recording_id: str | None = None):
            pass

        def is_enabled(self) -> bool:
            return False

        def save(self, path: str):
            save_calls.append(path)

        def disconnect(self):
            pass

    monkeypatch.setitem(
        sys.modules,
        "rerun",
        types.SimpleNamespace(
            RecordingStream=DisabledStream,
            TextLog=lambda text, level=None: text,
        ),
    )

    with pytest.raises(RuntimeError, match="disabled"):
        to_rerun([w], existing)
    assert save_calls == []
    assert existing.read_bytes() == b"VALID-EXISTING-RRD"
    assert [p.name for p in tmp_path.iterdir()] == ["existing.rrd"]

    # Case 2: save() silently no-ops and leaves a 0-byte temp file
    class NoopSaveStream:
        def __init__(self, app_id: str, recording_id: str | None = None):
            pass

        def save(self, path: str):
            pass

        def set_time(self, timeline: str, **kwargs):
            pass

        def log(self, entity_path: str, archetype):
            pass

        def flush(self):
            pass

        def disconnect(self):
            pass

    monkeypatch.setitem(
        sys.modules,
        "rerun",
        types.SimpleNamespace(
            RecordingStream=NoopSaveStream,
            TextLog=lambda text, level=None: text,
        ),
    )

    with pytest.raises(RuntimeError, match="empty"):
        to_rerun([w], existing)
    assert existing.read_bytes() == b"VALID-EXISTING-RRD"
    assert [p.name for p in tmp_path.iterdir()] == ["existing.rrd"]


def test_foxglove_url_epoch_shifted_mcap_seeks_original_recording_time():
    origin_ns = 1_700_000_000_000_000_000
    mcap = McapFile(source="https://cdn.example.com", path="boot.mcap")
    boot_slice = McapSlice(mcap=mcap, start=5_000_000_000, end=8_000_000_000)

    shifted_ns = TimeWindow.from_mcap_slice(
        boot_slice, clock="utc_epoch", epoch_origin_ns=origin_ns
    )
    assert shifted_ns.start_ns == origin_ns + 5_000_000_000
    assert shifted_ns.epoch_origin_ns == origin_ns
    qs_ns = parse_qs(urlsplit(shifted_ns.foxglove_url()).query)
    assert qs_ns["time"] == ["1970-01-01T00:00:05Z"]

    shifted_s = TimeWindow.from_mcap_slice(
        boot_slice, clock="utc_epoch", epoch_origin_s=1_700_000_000.0
    )
    assert shifted_s.epoch_origin_ns == origin_ns
    qs_s = parse_qs(urlsplit(shifted_s.foxglove_url()).query)
    assert qs_s["time"] == ["1970-01-01T00:00:05Z"]

    # Unshifted UTC-epoch MCAP seeks directly using start_ns
    utc_slice = McapSlice(
        mcap=mcap,
        start=origin_ns + 5_000_000_000,
        end=origin_ns + 8_000_000_000,
    )
    unshifted = TimeWindow.from_mcap_slice(utc_slice, clock="utc_epoch")
    assert unshifted.epoch_origin_ns is None
    qs_utc = parse_qs(urlsplit(unshifted.foxglove_url()).query)
    assert qs_utc["time"] == ["2023-11-14T22:13:25Z"]


def test_file_uri_scheme_only_http_and_leading_slash_s3_keys():
    t0 = 1_700_000_000_000_000_000
    http_mcap = McapFile(source="https://", path="cdn.example.com/f.mcap")
    w_http = TimeWindow.from_mcap_slice(
        McapSlice(mcap=http_mcap, start=t0, end=t0 + 1_000_000_000)
    )
    assert w_http.uid == "https://cdn.example.com/f.mcap"
    qs = parse_qs(urlsplit(w_http.foxglove_url()).query)
    assert qs["ds.url"] == ["https://cdn.example.com/f.mcap"]

    w_rel = TimeWindow.from_mcap_slice(
        McapSlice(
            mcap=McapFile(source="s3://bucket", path="ep.mcap"),
            start=t0,
            end=t0 + 1,
        )
    )
    w_slash = TimeWindow.from_mcap_slice(
        McapSlice(
            mcap=McapFile(source="s3://bucket", path="/ep.mcap"),
            start=t0,
            end=t0 + 1,
        )
    )
    assert w_rel.uid == "s3://bucket/ep.mcap"
    assert w_slash.uid == "s3://bucket//ep.mcap"
    assert w_rel.uid != w_slash.uid


def test_transparent_palette_gif_preserves_alpha():
    from datachain.lib.time_window import _prepare_rerun_image

    img = PilImage.new("P", (2, 1))
    # Palette index 0 = red (transparent), index 1 = blue (opaque)
    palette = [255, 0, 0, 0, 0, 255] + [0] * (768 - 6)
    img.putpalette(palette)
    img.putpixel((0, 0), 0)
    img.putpixel((1, 0), 1)
    buf = io.BytesIO()
    img.save(buf, format="GIF", transparency=0)

    kind, arr = _prepare_rerun_image(buf.getvalue())
    assert kind == "array"
    assert arr.shape == (1, 2, 4)
    assert arr[0, 0, 3] == 0
    assert arr[0, 1].tolist() == [0, 0, 255, 255]
