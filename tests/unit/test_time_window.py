from __future__ import annotations

import builtins
import io
import json
import sys
import types
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest
from PIL import Image as PilImage
from pydantic import ValidationError

import datachain as dc
from datachain.lib.file import VideoFile, VideoFragment
from datachain.lib.mcap import McapFile, McapSlice
from datachain.lib.time_window import TimeWindow, contact_sheet_html, to_rerun


def _make_image_bytes(
    fmt: str = "PNG", color: tuple[int, int, int] = (255, 0, 0)
) -> bytes:
    buf = io.BytesIO()
    PilImage.new("RGB", (4, 4), color=color).save(buf, format=fmt)
    return buf.getvalue()


def test_top_level_exports():
    assert dc.TimeWindow is TimeWindow
    assert not hasattr(dc, "to_rerun")
    assert not hasattr(dc, "contact_sheet_html")
    assert "TimeWindow" in dc.__all__
    assert "to_rerun" not in dc.__all__
    assert "contact_sheet_html" not in dc.__all__


def test_time_window_defaults_and_properties():
    w = TimeWindow(
        uid="ep_001", source="s3://bucket/ep_001.mcap", start_s=1.5, end_s=4.0
    )
    assert w.clock == "episode"
    assert w.streams == []
    assert w.reason == ""
    assert w.severity == "warn"
    assert w.measurements_json == "{}"
    assert w.measurements == {}
    assert w.start_ns is None
    assert w.end_ns is None
    assert w.duration_s == pytest.approx(2.5)


def test_time_window_zero_duration_and_pre_epoch_utc():
    point = TimeWindow(uid="ep", source="s3://b/a.mcap", start_s=3.0, end_s=3.0)
    assert point.duration_s == 0.0

    pre_epoch = TimeWindow(
        uid="hist",
        source="s3://b/h.mcap",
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
        {"start_s": 0.0, "end_s": 1.0, "measurements_json": "not json"},
        {"start_s": 0.0, "end_s": 1.0, "measurements_json": "[1, 2, 3]"},
        {"start_s": 0.0, "end_s": 1.0, "measurements_json": '{"x": NaN}'},
        {"start_s": 0.0, "end_s": 1.0, "measurements_json": '{"n": 1e400}'},
        {
            "start_s": 0.0,
            "end_s": 1.0,
            "measurements_json": '{"a":' * 10000 + "1" + "}" * 10000,
        },
    ],
)
def test_time_window_validation_errors(kwargs):
    with pytest.raises(ValidationError):
        TimeWindow(uid="ep", source="s3://b/f.mcap", **kwargs)


def test_time_window_validate_assignment_prevents_invalid_mutation():
    w = TimeWindow(uid="ep", source="s3://b/f.mcap", start_s=1.0, end_s=2.0)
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
    assert w.uid == "ep_42"
    assert w.source == "s3://robotics-bucket/runs/ep_42.mcap"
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
    assert w.measurements_json == '{"drift_ms":18.5,"dropped":3}'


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

    with pytest.raises(TypeError, match="Measurement keys must be strings"):
        TimeWindow.from_mcap_slice(sl, measurements={1: "bad"})  # type: ignore[dict-item]


def test_from_video_fragment_and_epoch_origin():
    video = VideoFile(source="gs://fleet-videos", path="cam0/clip_07.mp4")
    frag = VideoFragment(video=video, start=12.25, end=15.75)

    w = TimeWindow.from_video_fragment(
        frag,
        uid="custom_uid",
        reason="idle_tail",
        severity="info",
        streams="cam0",
        measurements={"luma_mean": 42.1},
    )
    assert w.uid == "custom_uid"
    assert w.source == "gs://fleet-videos/cam0/clip_07.mp4"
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
    source_url = "https://cdn.example.com/bags/ep 1.mcap?sig=a&b=c#frag"
    w = TimeWindow(
        uid="ep1",
        source=source_url,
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
    assert qs["ds.url"] == [source_url]
    assert qs["time"] == ["2023-11-14T22:13:20.500000Z"]
    assert "sig=a&b=c" not in parsed.query


def test_foxglove_url_relative_clocks_omit_time():
    for clock in ("episode", "header_stamp"):
        w = TimeWindow(
            uid="ep1",
            source="https://cdn.example.com/ep1.mcap",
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
        source="/local/path/ep1.mcap",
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
    "source,base_url,file_url",
    [
        ("", "https://app.foxglove.dev", None),
        ("/local/ep.mcap", "https://app.foxglove.dev", None),
        ("s3://bucket/ep.mcap", "https://app.foxglove.dev", None),
        ("javascript:alert(1)", "https://app.foxglove.dev", None),
        ("https://example.com/a.mcap", "javascript:alert(1)", None),
        ("https://example.com/a.mcap", "https://:443", None),
        ("https://example.com/a.mcap", "https://host:99999", None),
        ("https://example.com/a.mcap", "https://app.foxglove.dev", "data:text/html,hi"),
    ],
)
def test_foxglove_url_validation_errors(source, base_url, file_url):
    w = TimeWindow(uid="ep1", source=source, start_s=0.0, end_s=1.0)
    with pytest.raises(ValueError):
        w.foxglove_url(base_url=base_url, file_url=file_url)


def test_foxglove_url_out_of_range_timestamp():
    huge = TimeWindow(
        uid="ep1",
        source="https://example.com/a.mcap",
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

    w = TimeWindow(uid="ep1", source="s3://b/a.mcap", start_s=1.0, end_s=2.0)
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

    fake_rr = types.SimpleNamespace(
        RecordingStream=FakeRecordingStream,
        TextLog=lambda text, level=None: ("TextLog", text, level),
        Scalars=lambda val: ("Scalars", val),
        EncodedImage=lambda contents: ("EncodedImage", len(contents)),
        Image=lambda arr: ("Image", arr.shape),
    )
    monkeypatch.setitem(sys.modules, "rerun", fake_rr)
    return events


def test_to_rerun_modern_sdk_mock_and_reversible_entity_paths(monkeypatch, tmp_path):
    events = _install_modern_fake_rerun(monkeypatch)

    w = TimeWindow(
        uid="ep/1",
        source="s3://b/ep1.mcap",
        start_s=10.0,
        end_s=12.5,
        clock="episode",
        streams=["/cam0"],
        reason="frozen_camera",
        severity="fail",
        measurements_json=json.dumps(
            {
                "": 0.5,
                "unnamed": 0.75,
                "a/b": 1.0,
                "a_b": 2.0,
                "huge_int": 10**401,
                "note": "dark",
                "flag": True,
            }
        ),
    )
    out = tmp_path / "nested" / "review.rrd"
    png = _make_image_bytes("PNG")
    pil_img = PilImage.new("CMYK", (2, 3))
    arr = np.full((2, 2, 3), 0.5, dtype=np.float32)

    result = w.to_rerun(
        out,
        recording_id="rec-1",
        frames={
            "cam/bytes": [(10.5, png)],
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
    assert ("log", "cam/bytes", ("EncodedImage", len(png))) in events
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
    w_ep = TimeWindow(
        uid="ep1", source="s3://b/a.mcap", start_s=1.0, end_s=2.0, clock="episode"
    )
    w_utc = TimeWindow(
        uid="ep2",
        source="s3://b/b.mcap",
        start_s=1_700_000_000.0,
        end_s=1_700_000_001.0,
        clock="utc_epoch",
    )
    w_log = TimeWindow(
        uid="ep3",
        source="s3://b/c.mcap",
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

    w = TimeWindow(uid="ep1", source="s3://b/a.mcap", start_s=1.0, end_s=2.0)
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
        source="s3://b/ep2.mcap",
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


def test_contact_sheet_html_renders_keyframes_and_escapes_xss(tmp_path):
    xss = '<script>alert("xss")</script>'
    w1 = TimeWindow(
        uid=f"ep_{xss}",
        source=f"https://example.com/a.mcap?q={xss}",
        start_s=1_700_000_000.0,
        end_s=1_700_000_003.0,
        clock="utc_epoch",
        streams=[f"/cam/{xss}"],
        reason=f"frozen_{xss}",
        severity="fail",
        measurements_json=json.dumps({f"k_{xss}": f"v_{xss}", "drift_ms": 42.5}),
    )
    w2 = TimeWindow(
        uid="ep_2",
        source="https://example.com/video.mp4",
        start_s=1.0,
        end_s=2.0,
        clock="episode",
        severity="info",
    )
    out = tmp_path / "sheets" / "index.html"
    doc = contact_sheet_html(
        [w1, w2],
        output_path=out,
        title=f"Audit {xss}",
        keyframes={
            0: [_make_image_bytes("PNG"), _make_image_bytes("JPEG", (0, 255, 0))],
            "ep_2": [
                np.full((4, 4, 3), 0.25, dtype=np.float32),
                PilImage.new("CMYK", (4, 4)),
            ],
        },
    )
    assert out.is_file()
    assert out.read_text(encoding="utf-8") == doc
    assert doc.startswith("<!DOCTYPE html>")
    assert "<script>" not in doc
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in doc
    assert "data:image/png;base64," in doc
    assert "data:image/jpeg;base64," in doc
    assert doc.count("Open in Foxglove") == 1
    assert "drift_ms" in doc and "42.5" in doc


def test_contact_sheet_html_omits_non_remote_foxglove_links_and_detects_uid_ambiguity():
    w_local = TimeWindow(uid="clip", source="/local/clip.mcap", start_s=0.0, end_s=1.0)
    w_s3 = TimeWindow(
        uid="clip", source="s3://bucket/clip.mcap", start_s=1.0, end_s=2.0
    )

    doc = contact_sheet_html([w_local, w_s3])
    assert "Open in Foxglove" not in doc

    with pytest.raises(ValueError, match="Ambiguous uid-keyed lookup"):
        contact_sheet_html(
            [w_local, w_s3],
            file_urls={"clip": "https://cdn.example.com/clip.mcap"},
        )

    # Distinct integer index 0 vs string uid "0"
    w_zero_a = TimeWindow(uid="first", source="/a.mcap", start_s=0.0, end_s=1.0)
    w_zero_b = TimeWindow(uid="0", source="/b.mcap", start_s=1.0, end_s=2.0)
    doc2 = contact_sheet_html(
        [w_zero_a, w_zero_b],
        file_urls={
            0: "https://cdn.example.com/first.mcap",
            "0": "https://cdn.example.com/second.mcap",
        },
    )
    assert "first.mcap" in doc2
    assert "second.mcap" in doc2


def test_contact_sheet_html_empty_and_validation():
    empty_doc = contact_sheet_html([])
    assert "No time windows to display." in empty_doc

    w = TimeWindow(
        uid="ep1", source="https://example.com/a.mcap", start_s=0.0, end_s=1.0
    )
    with pytest.raises(ValueError, match="Unsupported image bytes"):
        contact_sheet_html([w], keyframes=[b"<svg><script>alert(1)</script></svg>"])

    with pytest.raises(ValueError, match="Corrupted or truncated"):
        contact_sheet_html([w], keyframes=[b"\x89PNG\r\n\x1a\n"])

    with pytest.raises(ValueError, match="http:// or https://"):
        contact_sheet_html([w], foxglove_base_url="javascript:alert(1)")

    with pytest.raises(ValueError, match="Expected 0 entries"):
        contact_sheet_html([], file_urls=["unexpected"])

    with pytest.raises(ValueError, match="Expected 1 entries"):
        contact_sheet_html(
            [w], keyframes=[_make_image_bytes("PNG"), _make_image_bytes("PNG")]
        )

    with pytest.raises(TypeError, match="Boolean keys"):
        contact_sheet_html([w, w], keyframes={True: _make_image_bytes("PNG")})

    blank_doc = contact_sheet_html([w], file_urls=[""])
    assert "Open in Foxglove" not in blank_doc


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
    w = TimeWindow(uid="ep1", source="s3://b/a.mcap", start_s=0.0, end_s=1.0)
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
    w = TimeWindow(uid="ep1", source="s3://b/a.mcap", start_s=0.0, end_s=1.0)
    with pytest.raises(RuntimeError, match="disk full"):
        to_rerun([w], out)
    assert events == ["disconnect"]
    assert out.read_bytes() == b"ORIGINAL"


def test_to_rerun_real_sdk_smoke(tmp_path):
    pytest.importorskip("rerun")
    w = TimeWindow(uid="ep_real", source="s3://b/a.mcap", start_s=0.0, end_s=1.0)
    out = to_rerun([w], tmp_path / "real.rrd")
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


def test_from_file_preserves_uri_scheme_and_presigned_foxglove_url():
    t0 = 1_700_000_000_000_000_000
    local_mcap = McapFile(source="file:///tmp/runs", path="ep_01.mcap")
    w_local = TimeWindow.from_mcap_slice(
        McapSlice(mcap=local_mcap, start=t0, end=t0 + 1)
    )
    assert w_local.source == "file:///tmp/runs/ep_01.mcap"

    local_video = VideoFile(source="file:///tmp/videos", path="clip.mp4")
    w_vid = TimeWindow.from_video_fragment(
        VideoFragment(video=local_video, start=0.0, end=2.0)
    )
    assert w_vid.source == "file:///tmp/videos/clip.mp4"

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
    assert w_cloud.source == "s3://robotics-bucket/runs/ep_99.mcap"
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
        "gs://bucket/out.html",
        "az://container/out.rrd",
        "https://example.com/out.html",
        "http://example.com/out.rrd",
        "file:///tmp/out.html",
    ],
)
def test_remote_output_uri_rejected_explicitly(tmp_path, monkeypatch, remote_path):
    monkeypatch.chdir(tmp_path)
    w = TimeWindow(uid="ep1", source="s3://b/a.mcap", start_s=0.0, end_s=1.0)

    with pytest.raises(ValueError, match="Remote or URI output_path is not supported"):
        to_rerun([w], remote_path)

    with pytest.raises(ValueError, match="Remote or URI output_path is not supported"):
        contact_sheet_html([w], output_path=remote_path)

    # Must not create stray local directories like ./s3:/...
    assert list(tmp_path.iterdir()) == []
