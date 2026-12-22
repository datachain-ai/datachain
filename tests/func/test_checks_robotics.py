import pyarrow as pa
import pyarrow.parquet as pq

import datachain as dc
from datachain.checks.robotics_checks import RoboticsCheck
from datachain.lib.lerobot import LeRobotFrames


def test_persist_episode_evidence(tmp_path, test_session):
    path = tmp_path / "frames.parquet"
    pq.write_table(
        pa.table(
            {
                "timestamp": [0.0, 1.0, 2.0, 3.0],
                "observation.state": [[0.0, 1.5, -2.0, 3.1]] * 4,
            }
        ),
        path,
    )
    frames = LeRobotFrames(file=dc.File.at(path, session=test_session), start=0, end=4)
    chain = dc.read_values(frames=[frames], episode=["trial"], session=test_session)
    spec = dc.checks.robotics(
        videos_col=None,
        uid_col="episode",
        checks=["idle_head", "action_chunk_boundary", "black_camera"],
    )
    mapped = chain.map(qa=spec)
    ((qa_live,),) = mapped.to_list("qa")
    mapped.save("robotics_qa_test")
    ((qa,),) = dc.read_dataset("robotics_qa_test", session=test_session).to_list("qa")
    assert qa == qa_live
    assert isinstance(qa, RoboticsCheck)
    assert isinstance(qa, dc.checks.Check)
    assert qa.status == "fail"
    assert qa.rules == ["idle_head"]
    assert qa.total_windows == 1
    assert [s.split(":")[0] for s in qa.abstained] == [
        "action_chunk_boundary",
        "black_camera",
    ]
    assert qa.error is None
    (window,) = qa.windows
    assert isinstance(window, dc.TimeWindow)
    assert (window.uid, window.clock, window.severity) == (
        "trial",
        "episode",
        "fail",
    )
    assert window.file == frames.file
    assert type(window.file) is dc.File
    assert (window.start_s, window.end_s, window.streams) == (
        0,
        3,
        ["observation.state"],
    )
    assert window.reason == "idle_head"
    assert window.duration_s == 3.0
    assert window.measurements == {"idle_s": 3, "max_delta": 0}
    fg_url = window.foxglove_url(file_url="https://example.com/trial.mcap")
    assert "ds=remote-file" in fg_url and "trial.mcap" in fg_url


def test_persist_capped_windows_preserves_equality_and_total(tmp_path, test_session):
    from datachain.checks.robotics_checks import _MAX_CHECK_WINDOWS

    path = tmp_path / "capped.parquet"
    pq.write_table(pa.table({"timestamp": [0.0] * 150}), path)
    frames = LeRobotFrames(
        file=dc.File.at(path, session=test_session), start=0, end=150
    )
    spec = dc.checks.robotics(videos_col=None, checks=["timestamp_drift"])
    mapped = dc.read_values(frames=[frames], session=test_session).map(qa=spec)
    ((qa_live,),) = mapped.to_list("qa")
    mapped.save("robotics_qa_capped")
    ((qa_reloaded,),) = dc.read_dataset(
        "robotics_qa_capped", session=test_session
    ).to_list("qa")
    assert qa_reloaded == qa_live
    assert len(qa_reloaded.windows) == _MAX_CHECK_WINDOWS
    assert qa_reloaded.total_windows == 149
    assert qa_reloaded.windows[0].file == frames.file


def test_unsupported_frames_abstains_instead_of_crashing(test_session):
    class UnsupportedEpisode(dc.DataModel):
        uid: str
        file: dc.File

    ep = UnsupportedEpisode(uid="h5:0", file=dc.File(path="demo.hdf5"))
    res = dc.checks.check_episode(ep, None, checks=["idle_tail"])
    assert res.status == "error"
    assert res.abstained and "UnsupportedEpisode" in res.abstained[0]

    chain = dc.read_values(episode=[ep], session=test_session).map(
        qa=dc.checks.robotics(
            frames_col="episode", videos_col=None, checks=["idle_tail"]
        )
    )
    [qa] = chain.to_values("qa")
    assert qa.status == "error"
    assert qa.abstained and "UnsupportedEpisode" in qa.abstained[0]


def test_robotics_auto_binds_uid_and_source_and_checks_fps_grid(tmp_path, test_session):
    import json

    from datachain.lib.lerobot import LeRobotSource

    path = tmp_path / "drift.parquet"
    pq.write_table(
        pa.table(
            {
                "timestamp": [0.0, 0.101, 0.2],
                "observation.state": [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]],
            }
        ),
        path,
    )
    frames = LeRobotFrames(file=dc.File.at(path, session=test_session), start=0, end=3)
    src = LeRobotSource(
        uri="file:///camp",
        name="camp",
        robot_type="arm",
        fps=10.0,
        codebase_version="v3.0",
        features_json=json.dumps(
            {
                "observation.state": {"dtype": "float32", "shape": [2]},
                "timestamp": {"dtype": "float64", "shape": [1]},
            }
        ),
    )
    base = dc.read_values(
        uid=["file:///camp:0"],
        source=[src],
        frames=[frames],
        session=test_session,
    )
    spec = dc.checks.robotics(videos_col=None, checks=["timestamp_drift"])
    [qa_single] = base.map(qa=spec).to_values("qa")
    [qa_multi] = base.map(qa=spec, tag=lambda uid: uid).to_values("qa")
    assert qa_single == qa_multi
    assert qa_single.status == "fail"
    assert qa_single.rules == ["timestamp_drift"]
    assert len(qa_single.windows) == 1
    w = qa_single.windows[0]
    assert w.uid == "file:///camp:0"
    assert w.file == frames.file
    assert w.measurements["kind"] == "fps_grid_drift"
    assert w.measurements["frame_index"] == 1


def _make_lerobot_camp(root, cam_key, *, black: bool = False):
    import json

    import av
    import numpy as np

    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    (root / f"videos/{cam_key}/chunk-000").mkdir(parents=True)
    (root / "meta/info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "fps": 10,
                "total_episodes": 1,
                "data_path": (
                    "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
                ),
                "video_path": (
                    "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
                ),
                "features": {
                    "observation.state": {"dtype": "float32", "shape": [2]},
                    "action": {"dtype": "float32", "shape": [2]},
                    cam_key: {"dtype": "video", "shape": [16, 16, 3]},
                },
            }
        )
    )
    pq.write_table(
        pa.table({"__index_level_0__": ["pick"], "task_index": [0]}),
        root / "meta/tasks.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "episode_index": [0],
                "length": [5],
                "tasks": [["pick"]],
                "data/chunk_index": [0],
                "data/file_index": [0],
                "dataset_from_index": [0],
                "dataset_to_index": [5],
                f"videos/{cam_key}/chunk_index": [0],
                f"videos/{cam_key}/file_index": [0],
                f"videos/{cam_key}/from_timestamp": [0.0],
                f"videos/{cam_key}/to_timestamp": [0.5],
            }
        ),
        root / "meta/episodes/chunk-000/file-000.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "index": list(range(5)),
                "episode_index": [0] * 5,
                "frame_index": list(range(5)),
                "timestamp": [i * 0.1 for i in range(5)],
                "observation.state": [[float(i), float(i)] for i in range(5)],
                "action": [[float(i), float(i)] for i in range(5)],
            }
        ),
        root / "data/chunk-000/file-000.parquet",
    )
    vid = root / f"videos/{cam_key}/chunk-000/file-000.mp4"
    with av.open(str(vid), "w") as c:
        s = c.add_stream("libx264", rate=10)
        s.codec_context.width = s.codec_context.height = 16
        s.codec_context.pix_fmt = "yuv420p"
        for i in range(5):
            arr = np.zeros((16, 16, 3), dtype=np.uint8)
            if not black:
                arr[:, :, 0] = (i * 40 + 40) % 255
                arr[i * 2 : i * 2 + 4, i * 2 : i * 2 + 4, 1] = 255
            c.mux(s.encode(av.VideoFrame.from_ndarray(arr, "rgb24")))
        c.mux(s.encode())
    return root


def test_multicampaign_qa_checks_only_declared_cameras(tmp_path, test_session):
    c1 = _make_lerobot_camp(tmp_path / "wrist_camp", "observation.images.wrist")
    c2 = _make_lerobot_camp(tmp_path / "front_camp", "observation.images.front")
    qa_rows = (
        dc.read_lerobot([c1, c2], session=test_session)
        .map(qa=dc.checks.robotics(checks=["black_camera", "frozen_camera"]))
        .to_values("qa")
    )
    assert len(qa_rows) == 2
    assert all(q.abstained == [] for q in qa_rows)


def test_robotics_cold_reload_resolves_lerobot_cameras(
    tmp_path, test_session, monkeypatch
):
    from datachain.lib.model_store import ModelStore

    cam_key = "observation.images.wrist"
    root = _make_lerobot_camp(tmp_path / "cold_qa_camp", cam_key, black=True)

    live = dc.read_lerobot(root, session=test_session)
    videos_type = live.schema["videos"]
    live.save("cold_qa_episodes")
    spec = dc.checks.robotics(checks=["black_camera"])
    [qa_live] = live.map(qa=spec).to_values("qa")

    monkeypatch.delitem(ModelStore.store, videos_type.__name__, raising=False)
    reloaded = dc.read_dataset("cold_qa_episodes", session=test_session)
    assert not hasattr(reloaded.schema["videos"], "_model_fields_by_aliases")
    [qa_reloaded] = reloaded.map(qa=spec).to_values("qa")

    assert qa_reloaded == qa_live
    assert qa_reloaded.status == "fail"
    assert qa_reloaded.abstained == []
    assert qa_reloaded.windows[0].streams == [cam_key]
    assert qa_reloaded.windows[0].file is not None
    assert qa_reloaded.windows[0].file.path.endswith(".mp4")


def test_fps_grid_violations_tolerates_float32_long_episode():
    import numpy as np

    from datachain.checks.robotics_checks import timestamp_drift
    from datachain.lib.lerobot_common import _fps_grid_violations

    fps = 30.0
    ts_f32 = (np.arange(120_000, dtype=np.float64) / fps).astype(np.float32)
    assert _fps_grid_violations(ts_f32, fps).size == 0
    assert _fps_grid_violations(ts_f32.astype(np.float64), fps).size == 0
    bad = ts_f32.copy()
    bad[90_000] += np.float32(0.005)
    assert _fps_grid_violations(bad, fps).tolist() == [90_000]

    # Exact float32-representable grid point with 1-ULP (~0.98 ms) drift must fail.
    qa = timestamp_drift([8192.0, 8192.0322265625], expected_fps=32)
    assert qa.status == "fail"
    assert qa.rules == ["timestamp_drift"]


def test_partial_video_fields_mapping_still_checks_aliased_cameras(
    tmp_path, test_session
):
    import json

    import av
    import numpy as np
    from pydantic import BaseModel, ConfigDict, Field

    from datachain.lib.file import VideoFile
    from datachain.lib.lerobot import LeRobotSource

    white = tmp_path / "left.mp4"
    black = tmp_path / "right.mp4"
    for path, value in ((white, 220), (black, 0)):
        with av.open(str(path), "w") as c:
            s = c.add_stream("libx264", rate=10)
            s.codec_context.width = s.codec_context.height = 16
            s.codec_context.pix_fmt = "yuv420p"
            arr = np.full((16, 16, 3), value, dtype=np.uint8)
            for _ in range(6):
                c.mux(s.encode(av.VideoFrame.from_ndarray(arr, "rgb24")))
            c.mux(s.encode())

    class PartialVideos(BaseModel):
        model_config = ConfigDict(populate_by_name=True)

        left: VideoFile
        cam_right: VideoFile = Field(alias="cam.right")
        extra_cam: VideoFile

    source = LeRobotSource(
        name="partial",
        uri=str(tmp_path),
        robot_type="arm",
        codebase_version="v3.0",
        fps=10.0,
        features_json=json.dumps(
            {
                "left": {"dtype": "video"},
                "cam.right": {"dtype": "video"},
            }
        ),
        video_fields_json=json.dumps({"left": "left"}),
    )
    videos = PartialVideos.model_validate(
        {
            "left": VideoFile.at(white, session=test_session),
            "cam.right": VideoFile.at(black, session=test_session),
            "extra_cam": VideoFile.at(black, session=test_session),
        }
    )
    [qa] = (
        dc.read_values(videos=[videos], source=[source], session=test_session)
        .map(
            qa=dc.checks.robotics(
                frames_col=None,
                checks=["black_camera"],
                min_black_s=0.1,
            )
        )
        .to_values("qa")
    )
    assert qa.status == "fail"
    assert qa.rules == ["black_camera"]
    assert qa.abstained == []
    assert [w.streams for w in qa.windows] == [["cam.right"]]
    assert qa.windows[0].file is not None
    assert qa.windows[0].file.path.endswith("right.mp4")


def test_missing_declared_camera_records_abstention(tmp_path, test_session):
    import json

    import av
    import numpy as np
    from pydantic import BaseModel

    from datachain.lib.file import VideoFile
    from datachain.lib.lerobot import LeRobotSource

    left_path = tmp_path / "left.mp4"
    with av.open(str(left_path), "w") as c:
        s = c.add_stream("libx264", rate=10)
        s.codec_context.width = s.codec_context.height = 16
        s.codec_context.pix_fmt = "yuv420p"
        for i in range(6):
            arr = np.full((16, 16, 3), (i * 40 + 40) % 255, dtype=np.uint8)
            c.mux(s.encode(av.VideoFrame.from_ndarray(arr, "rgb24")))
        c.mux(s.encode())

    class LeftOnlyVideos(BaseModel):
        left: VideoFile

    source = LeRobotSource(
        name="missing_right",
        uri=str(tmp_path),
        robot_type="arm",
        codebase_version="v3.0",
        fps=10.0,
        features_json=json.dumps(
            {
                "left": {"dtype": "video"},
                "right": {"dtype": "video"},
            }
        ),
    )
    videos = LeftOnlyVideos(left=VideoFile.at(left_path, session=test_session))
    [qa] = (
        dc.read_values(videos=[videos], source=[source], session=test_session)
        .map(
            qa=dc.checks.robotics(
                frames_col=None,
                checks=["black_camera"],
                min_black_s=0.1,
            )
        )
        .to_values("qa")
    )
    assert qa.status == "pass"
    assert qa.error is None
    assert qa.abstained == ["black_camera: right: missing video"]
