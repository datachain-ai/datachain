from __future__ import annotations

import io
import os
import subprocess
import sys
from urllib.parse import parse_qs, urlsplit

import pytest
from mcap.writer import Writer as McapWriter

import datachain as dc
from datachain import C, File, TimeWindow
from datachain.lib.mcap import McapSlice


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
            file=File(source="s3://bucket", path="ep_001.mcap"),
            start_s=10.0,
            end_s=15.0,
            clock="episode",
            streams=["/cam/front", "/imu"],
            reason="frozen_camera",
            severity="fail",
            measurements={"luma_delta": 0.0},
        ),
        TimeWindow(
            uid="ep_002",
            file=File(source="s3://bucket", path="ep_002.mcap", version="v2"),
            start_s=1_700_000_000.0,
            end_s=1_700_000_001.5,
            start_ns=1_700_000_000_000_000_000,
            end_ns=1_700_000_001_500_000_000,
            clock="log_ns",
            streams=["/arm/joint_states"],
            reason="idle_tail",
            severity="warn",
            measurements={"velocity_norm": 0.001},
        ),
        TimeWindow(
            uid="ep_003",
            file=None,
            start_s=0.0,
            end_s=0.5,
            clock="episode",
            streams=[],
            reason="estop",
            severity="info",
            measurements={},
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
    assert all_windows[0].file is not None
    assert all_windows[0].file.source == "s3://bucket"
    assert all_windows[0].file.path == "ep_001.mcap"
    assert all_windows[1].start_ns == 1_700_000_000_000_000_000
    assert all_windows[1].end_ns == 1_700_000_001_500_000_000
    assert all_windows[2].streams == []
    assert all_windows[2].file is None

    # Equality holds cleanly after save() -> read_dataset()
    assert all_windows == windows

    fails = (
        reloaded.filter(C("w.severity") == "fail")
        .filter((C("w.end_s") - C("w.start_s")) > 2.0)
        .to_values("w")
    )
    assert [w.uid for w in fails] == ["ep_001"]

    log_ns_rows = reloaded.filter(C("w.clock") == "log_ns").to_values("w")
    assert [w.uid for w in log_ns_rows] == ["ep_002"]

    by_file_path = reloaded.filter(C("w.file.path") == "ep_002.mcap").to_values("w.uid")
    assert by_file_path == ["ep_002"]

    extracted = (
        reloaded.order_by("w.uid")
        .mutate(
            luma=dc.func.json_extract(
                "w.measurements", "$.luma_delta", result_type=float
            )
        )
        .to_values("luma")
    )
    assert extracted == [0.0, None, None]

    records = reloaded.order_by("w.uid").to_records()
    assert records[0]["w__streams"] == ["/cam/front", "/imu"]
    assert records[0]["w__measurements"] == {"luma_delta": 0.0}

    df = reloaded.order_by("w.uid").to_pandas(flatten=True)
    assert list(df["w.uid"]) == ["ep_001", "ep_002", "ep_003"]
    assert df["w.measurements"].iloc[0] == {"luma_delta": 0.0}


def test_time_window_from_mcap_one_ns_roundtrip_and_foxglove_url(tmp_dir, test_session):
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
    assert loaded == window
    assert type(loaded.file) is File
    assert loaded.file._catalog is not None
    assert loaded.uid == (tmp_dir / "ep_01.mcap").as_uri()
    assert loaded.file.path == "ep_01.mcap"
    assert loaded.clock == "log_ns"
    assert loaded.start_ns == t0
    assert loaded.end_ns == t0 + 1
    assert loaded.duration_s == pytest.approx(1e-9)
    assert loaded.streams == ["/cam/front"]
    assert loaded.measurements == {"drift_ms": 12.0}

    fg_url = loaded.foxglove_url(file_url="https://files.example.com/ep_01.mcap")
    qs = parse_qs(urlsplit(fg_url).query)
    assert qs["ds"] == ["remote-file"]
    assert qs["ds.url"] == ["https://files.example.com/ep_01.mcap"]
    assert qs["time"] == ["2023-11-14T22:13:20Z"]


def test_time_window_epoch_shifted_mcap_save_reload_foxglove_seek(
    tmp_dir, test_session
):
    boot_start = 5_000_000_000
    origin_ns = 1_700_000_000_000_000_000
    (tmp_dir / "boot.mcap").write_bytes(_build_mcap(boot_start))

    mcap_file = dc.read_mcap(tmp_dir.as_uri(), session=test_session).to_values("mcap")[
        0
    ]
    sl = McapSlice(
        mcap=mcap_file,
        start=boot_start,
        end=boot_start + 3_000_000_000,
        topics=["/cam/front"],
    )
    window = TimeWindow.from_mcap_slice(
        sl,
        clock="utc_epoch",
        epoch_origin_ns=origin_ns,
        reason="boot_spike",
    )

    dc.read_values(w=[window], session=test_session).save("shifted_mcap_windows")
    (loaded,) = dc.read_dataset("shifted_mcap_windows", session=test_session).to_values(
        "w"
    )

    assert loaded == window
    assert loaded.start_ns == origin_ns + boot_start
    assert loaded.end_ns == origin_ns + boot_start + 3_000_000_000
    assert loaded.epoch_origin_ns == origin_ns

    fg_url = loaded.foxglove_url(file_url="https://files.example.com/boot.mcap")
    qs = parse_qs(urlsplit(fg_url).query)
    assert qs["ds"] == ["remote-file"]
    assert qs["ds.url"] == ["https://files.example.com/boot.mcap"]
    assert qs["time"] == ["1970-01-01T00:00:05Z"]


def test_time_window_foxglove_presign_works_after_save_reload(
    test_session, monkeypatch
):
    t0 = 1_700_000_000_000_000_000
    cloud_file = File(
        source="s3://robotics-bucket",
        path="runs/ep_99.mcap",
        version="v42",
    )
    window = TimeWindow(
        uid="s3://robotics-bucket/runs/ep_99.mcap",
        file=cloud_file,
        start_s=t0 / 1e9,
        end_s=(t0 + 1_000_000_000) / 1e9,
        start_ns=t0,
        end_ns=t0 + 1_000_000_000,
        clock="log_ns",
        streams=["/cam/front"],
        reason="frozen_camera",
        severity="fail",
    )

    dc.read_values(w=[window], session=test_session).save("cloud_windows")
    (loaded,) = dc.read_dataset("cloud_windows", session=test_session).to_values("w")

    assert loaded == window
    assert loaded.file is not None
    assert loaded.file._catalog is not None

    calls: list[tuple[str, int, str | None]] = []

    class FakeS3Client:
        def url(
            self,
            path: str,
            expires: int = 3600,
            version_id: str | None = None,
        ) -> str:
            calls.append((path, expires, version_id))
            return f"https://signed.s3.example.com/{path}?v={version_id}&exp={expires}"

    monkeypatch.setattr(
        loaded.file._catalog,
        "get_client",
        lambda source: FakeS3Client(),
    )

    fg_url = loaded.foxglove_url(expires=900)
    qs = parse_qs(urlsplit(fg_url).query)
    assert qs["ds"] == ["remote-file"]
    assert qs["ds.url"] == [
        "https://signed.s3.example.com/runs/ep_99.mcap?v=v42&exp=900"
    ]
    assert qs["time"] == ["2023-11-14T22:13:20Z"]
    assert calls == [("runs/ep_99.mcap", 900, "v42")]


def test_time_window_fresh_process_dataset_reload(tmp_path):
    env = {**os.environ, "DATACHAIN_ROOT_DIR": str(tmp_path / ".datachain")}
    save_code = (
        "import datachain as dc\n"
        "w = dc.TimeWindow(\n"
        "    uid='ep_proc',\n"
        "    file=dc.File(source='https://cdn.example.com', path='ep.mcap'),\n"
        "    start_s=1700000000.0,\n"
        "    end_s=1700000002.0,\n"
        "    start_ns=1700000000000000000,\n"
        "    end_ns=1700000002000000000,\n"
        "    clock='log_ns',\n"
        "    streams=['/cam0'],\n"
        "    reason='estop',\n"
        "    severity='fail',\n"
        "    measurements={'jerk': 5.5},\n"
        ")\n"
        "dc.read_values(w=[w]).save('tw_fresh')\n"
    )
    reload_code = (
        "import datachain as dc\n"
        "(w,) = dc.read_dataset('tw_fresh').to_values('w')\n"
        "assert type(w).__name__ == 'TimeWindow'\n"
        "assert w.uid == 'ep_proc'\n"
        "assert w.file is not None and w.file.path == 'ep.mcap'\n"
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
