from __future__ import annotations

import io
import os
import subprocess
import sys
from urllib.parse import parse_qs, urlsplit

import pytest
from mcap.writer import Writer as McapWriter

import datachain as dc
from datachain import C, TimeWindow
from datachain.lib.mcap import McapSlice
from datachain.lib.time_window import contact_sheet_html


def _build_mcap(t0: int) -> bytes:
    buf = io.BytesIO()
    w = McapWriter(buf, chunk_size=64)
    w.start()
    schema = w.register_schema("Cam", "jsonschema", b"{}")
    cam = w.register_channel("/cam/front", "json", schema)
    for i in range(4):
        w.add_message(cam, log_time=t0 + i * 1_000_000_000, data=b"{}", publish_time=t0)
    w.finish()
    return buf.getvalue()


def test_time_window_save_reload_sql_filter_and_exports(test_session):
    windows = [
        TimeWindow(
            uid="ep_001",
            source="s3://bucket/ep_001.mcap",
            start_s=10.0,
            end_s=15.0,
            clock="episode",
            streams=["/cam/front", "/imu"],
            reason="frozen_camera",
            severity="fail",
            measurements_json='{"luma_delta":0.0}',
        ),
        TimeWindow(
            uid="ep_002",
            source="s3://bucket/ep_002.mcap",
            start_s=1_700_000_000.0,
            end_s=1_700_000_001.5,
            start_ns=1_700_000_000_000_000_000,
            end_ns=1_700_000_001_500_000_000,
            clock="log_ns",
            streams=["/arm/joint_states"],
            reason="idle_tail",
            severity="warn",
            measurements_json='{"velocity_norm":0.001}',
        ),
        TimeWindow(
            uid="ep_003",
            source="s3://bucket/ep_003.mp4",
            start_s=0.0,
            end_s=0.5,
            clock="episode",
            streams=[],
            reason="estop",
            severity="info",
            measurements_json="{}",
        ),
    ]

    dc.read_values(w=windows, session=test_session).save("time_windows_ds")

    reloaded = dc.read_dataset("time_windows_ds", session=test_session)
    all_windows = reloaded.order_by("w.uid").to_values("w")
    assert len(all_windows) == 3
    assert all(isinstance(item, TimeWindow) for item in all_windows)
    assert all_windows[0].streams == ["/cam/front", "/imu"]
    assert all_windows[0].measurements == {"luma_delta": 0.0}
    assert all_windows[0].duration_s == pytest.approx(5.0)
    assert all_windows[1].start_ns == 1_700_000_000_000_000_000
    assert all_windows[1].end_ns == 1_700_000_001_500_000_000
    assert all_windows[2].streams == []

    fails = (
        reloaded.filter(C("w.severity") == "fail")
        .filter((C("w.end_s") - C("w.start_s")) > 2.0)
        .to_values("w")
    )
    assert [w.uid for w in fails] == ["ep_001"]

    log_ns_rows = reloaded.filter(C("w.clock") == "log_ns").to_values("w")
    assert [w.uid for w in log_ns_rows] == ["ep_002"]

    records = reloaded.order_by("w.uid").to_records()
    assert records[0]["w__streams"] == ["/cam/front", "/imu"]
    assert records[0]["w__measurements_json"] == '{"luma_delta":0.0}'

    df = reloaded.order_by("w.uid").to_pandas()
    assert list(df[("w", "uid")]) == ["ep_001", "ep_002", "ep_003"]
    assert df[("w", "measurements_json")].iloc[0] == '{"luma_delta":0.0}'


def test_time_window_from_mcap_one_ns_roundtrip_and_contact_sheet(
    tmp_dir, test_session
):
    t0 = 1_700_000_000_000_000_000
    (tmp_dir / "ep_01.mcap").write_bytes(_build_mcap(t0))

    mcap_file = dc.read_mcap(tmp_dir.as_uri(), session=test_session).to_values("mcap")[
        0
    ]
    sl = McapSlice(mcap=mcap_file, start=t0, end=t0 + 1, topics=["/cam/front"])
    window = TimeWindow.from_mcap_slice(
        sl,
        reason="frozen_camera",
        severity="fail",
        measurements={"drift_ms": 12.0},
    )

    dc.read_values(w=[window], session=test_session).save("mcap_windows")
    (loaded,) = dc.read_dataset("mcap_windows", session=test_session).to_values("w")

    assert isinstance(loaded, TimeWindow)
    assert loaded.uid == "ep_01"
    assert loaded.source.startswith("file://")
    assert loaded.source.endswith("/ep_01.mcap")
    assert loaded.clock == "log_ns"
    assert loaded.start_ns == t0
    assert loaded.end_ns == t0 + 1
    assert loaded.duration_s == pytest.approx(1e-9)
    assert loaded.streams == ["/cam/front"]
    assert loaded.measurements == {"drift_ms": 12.0}

    local_html = contact_sheet_html([loaded])
    assert "Open in Foxglove" not in local_html

    fg_url = loaded.foxglove_url(file_url="https://files.example.com/ep_01.mcap")
    qs = parse_qs(urlsplit(fg_url).query)
    assert qs["ds"] == ["remote-file"]
    assert qs["ds.url"] == ["https://files.example.com/ep_01.mcap"]
    assert qs["time"] == ["2023-11-14T22:13:20Z"]

    html_path = tmp_dir / "contact_sheet.html"
    html_doc = contact_sheet_html(
        [loaded],
        output_path=html_path,
        file_urls=["https://files.example.com/ep_01.mcap"],
    )
    assert html_path.is_file()
    assert "frozen_camera" in html_doc
    assert "Open in Foxglove" in html_doc
    assert "https://files.example.com/ep_01.mcap" not in html_doc
    assert "files.example.com" in html_doc


def test_time_window_fresh_process_dataset_reload(tmp_path):
    env = {**os.environ, "DATACHAIN_ROOT_DIR": str(tmp_path / ".datachain")}
    save_code = (
        "import datachain as dc\n"
        "w = dc.TimeWindow(\n"
        "    uid='ep_proc',\n"
        "    source='https://cdn.example.com/ep.mcap',\n"
        "    start_s=1700000000.0,\n"
        "    end_s=1700000002.0,\n"
        "    start_ns=1700000000000000000,\n"
        "    end_ns=1700000002000000000,\n"
        "    clock='log_ns',\n"
        "    streams=['/cam0'],\n"
        "    reason='estop',\n"
        "    severity='fail',\n"
        "    measurements_json='{\"jerk\":5.5}',\n"
        ")\n"
        "dc.read_values(w=[w]).save('tw_fresh')\n"
    )
    reload_code = (
        "import datachain as dc\n"
        "(w,) = dc.read_dataset('tw_fresh').to_values('w')\n"
        "assert type(w).__name__ == 'TimeWindow'\n"
        "assert w.uid == 'ep_proc'\n"
        "assert w.start_ns == 1700000000000000000\n"
        "assert w.end_ns == 1700000002000000000\n"
        "assert w.duration_s == 2.0\n"
        "assert w.streams == ['/cam0']\n"
        "assert w.measurements == {'jerk': 5.5}\n"
    )
    for code in (save_code, reload_code):
        proc = subprocess.run(  # noqa: S603
            [sys.executable, "-c", code],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
