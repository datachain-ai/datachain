from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import datachain as dc
from datachain.checks.robotics_checks import (
    action_chunk_boundary,
    black_camera,
    blur_camera,
    check_episode,
    frozen_camera,
    gripper_noop,
    idle_head,
    idle_tail,
    joint_spikes,
    timestamp_drift,
)
from datachain.lib.dc.lerobot import _videos_model
from datachain.lib.file import VideoFile, VideoFragment
from datachain.lib.lerobot import LeRobotFrames, LeRobotSource


def planted_images():
    checker = (np.indices((32, 32)).sum(axis=0) // 3 % 2 * 220 + 20).astype("uint8")
    return [
        (
            i * 0.25,
            np.zeros_like(checker) if 4 <= i < 10 else np.roll(checker, i, axis=1),
        )
        for i in range(16)
    ]


def test_sampled_faults():
    qa = check_episode(
        videos={"wrist": planted_images()},
        checks=["frozen_camera", "black_camera", "blur_camera"],
    )
    assert qa.rules == ["frozen_camera", "black_camera", "blur_camera"]
    assert [(w.start_s, w.end_s) for w in qa.windows] == [
        (1, 2.25),
        (1, 2.25),
        (1, 2.25),
    ]
    assert qa.windows[0].measurements == {
        "frame_pairs": 5,
        "mean_abs_diff": 0,
        "distinct_frames": 6,
        "stalled": False,
    }
    assert qa.windows[1].measurements == {"min_luma": 0, "mean_luma": 0}
    assert qa.windows[2].measurements == {
        "min_laplacian_var": 0,
        "mean_laplacian_var": 0,
    }
    assert all(w.streams == ["wrist"] for w in qa.windows)


def encode_clip(path, test_session, images, pts):
    av = pytest.importorskip("av")
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=4)
        stream.codec_context.width = stream.codec_context.height = 32
        for stamp, (_, image) in zip(pts, images, strict=True):
            frame = av.VideoFrame.from_ndarray(image, format="gray")
            frame.pts = stamp
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return VideoFile.at(path, session=test_session)


def test_encoded_vfr_fragment(tmp_path, test_session):
    pytest.importorskip("av")
    from datachain.lib import video as video_module

    # The dark segment lasts 2s (from PTS 4 to PTS 12 at 4 Hz).
    pts = [0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 12, 13, 14, 15, 16, 17]
    file = encode_clip(tmp_path / "vfr.mp4", test_session, planted_images(), pts)
    targets = np.linspace(0, 4.5, 36)
    assert (
        black_camera(file, num_frames=36).windows[0].end_s == targets[targets < 3][-1]
    )
    clip = VideoFragment(video=file, start=0.5, end=3.5)
    key = "observation.images.wrist"
    cameras = _videos_model([key])(**{key: clip})
    with patch.object(
        video_module, "video_frames_at", wraps=video_module.video_frames_at
    ) as sample:
        qa = check_episode(
            videos=cameras,
            checks=["frozen_camera", "black_camera", "blur_camera"],
            num_frames=32,
        )
    sample.assert_called_once()
    targets = sample.call_args.args[1]
    assert len(targets) == 32 and targets[0] == 0.5 and 3.49 < targets[-1] < 3.5
    assert qa.rules == ["frozen_camera", "black_camera", "blur_camera"]
    # Lossy compression can delay the first below-threshold pair by a frame or two.
    assert all(w.streams == [key] for w in qa.windows)
    assert all(w.file is not None and w.file.path == file.path for w in qa.windows)
    assert all(type(w.file) is dc.File for w in qa.windows)
    freeze, dark, blur = qa.windows
    local = np.asarray(targets) - clip.start
    dark_start = local[local >= 0.5][0]
    dark_end = local[local < 2.5][-1]
    assert dark_start <= freeze.start_s <= dark_start + 0.6
    assert freeze.end_s == dark_end
    assert (
        (dark.start_s, dark.end_s)
        == (blur.start_s, blur.end_s)
        == (dark_start, dark_end)
    )


def test_luma_negative_controls_and_small_blur():
    samples = [(t, np.full((2, 2), 25.0)) for t in (0, 1)]
    assert black_camera(samples).status == "pass"
    small_blur = blur_camera(samples)
    assert small_blur.status == "pass"
    assert small_blur.error is None
    assert small_blur.abstained == ["blur_camera: camera: image smaller than 3x3"]
    # Blue-only image has Rec. 709 luminance 7.22.
    blue = [(t, np.full((4, 4, 3), [0, 0, 100])) for t in (0, 1)]
    assert black_camera(blue).windows[0].measurements["mean_luma"] == pytest.approx(
        7.22
    )


def test_idle_per_axis_and_short_holds():
    base = np.array([0.0, 1.5, -2.0, 3.1])
    t = np.arange(7.0)
    q = np.tile(base, (7, 1))
    for fn in (idle_head, idle_tail):
        assert fn(t, q).windows[0].measurements == {"idle_s": 6, "max_delta": 0}
    q[3:, 1] += 1
    q[4:, 2] -= 2
    for fn, interval in [(idle_head, (0, 2)), (idle_tail, (4, 6))]:
        (w,) = fn(t, q).windows
        assert (w.start_s, w.end_s) == interval
        assert fn(t * 0.1, q).status == "pass"


@pytest.mark.parametrize(("cmd", "mode"), [(None, "inactive"), ([0, 0, 1], "stuck")])
def test_gripper(cmd, mode):
    state = [[1, 0], [2, 0], [3, 0]]
    assert gripper_noop([0, 1, 2], state, cmd).windows[0].measurements["mode"] == mode
    assert gripper_noop([0, 1, 2], state, gripper_index=0).status == "pass"
    assert gripper_noop([0, 1, 2], action=[1, 1, 1]).rules == ["gripper_noop"]


def test_drift():
    t = [0, 0.1, 0.1, 0.05, 0.15, 0.25, 1.0]
    qa = timestamp_drift(t, video_durations={"front": 2.0})
    assert [w.measurements["kind"] for w in qa.windows] == [
        "non_monotonic",
        "non_monotonic",
        "gap",
        "duration_mismatch",
    ]
    assert [(w.start_s, w.end_s) for w in qa.windows] == [
        (0.1, 0.1),
        (0.1, 0.1),
        (0.25, 1.0),
        (0, 2),
    ]
    assert timestamp_drift([0, 0.09, 0.21, 0.31, 0.44]).status == "pass"
    assert timestamp_drift([0, 0.09, 0.21, 0.31, 0.44], max_dt_s=0.125).rules == [
        "timestamp_drift"
    ]


def test_joint_spikes():
    t = np.array([0, 0.1, 0.3, 0.4, 0.5])
    cases = [
        (2 * t, {"max_vel": 1.5}, "velocity"),
        (t**3, {"max_jerk": 4.0, "max_vel": 10}, "jerk"),
        (t, {"joint_limits": ([-1.0], [0.35])}, "joint_limit"),
    ]
    for q, options, kind in cases:
        (w,) = joint_spikes(t, q, **options).windows
        assert w.measurements["violation_kinds"] == [kind]
        assert w.measurements[kind] > 0
    with np.errstate(all="raise"):
        qa = joint_spikes([0, 0.1, 0.1, 0.2, 0.3, 0.4], [0, 0, 5, 5, 5, 5])
    assert qa.status == "pass"
    assert joint_spikes([0, 1, 2, 3], [0, 1, np.nan, 1]).status == "error"


def test_chunks():
    t = np.arange(28.0)
    a = np.column_stack((t * 0.01, t * 0.02))
    assert action_chunk_boundary(t, a, chunk_size=8).status == "pass"
    a[:, 1] += t // 8
    windows = action_chunk_boundary(t, a, chunk_size=8).windows
    assert [(w.start_s, w.end_s) for w in windows] == [(7, 8), (15, 16), (23, 24)]
    short = action_chunk_boundary(t[:8], a[:8], chunk_size=8)
    assert short.status == "pass"
    assert short.error is None
    assert short.abstained == ["action_chunk_boundary: no chunk boundary"]


def test_missing_columns_and_capped_diagnostics():
    from datachain.checks.robotics_checks import _MAX_CHECK_WINDOWS

    qa = check_episode({"timestamp": [0, 1]})
    assert qa.status == "pass" and qa.error is None
    assert qa.windows == qa.rules == qa.details == []
    assert len(qa.abstained) == 8
    qa = check_episode(
        {"timestamp": np.zeros(150)}, checks=["timestamp_drift", "black_camera"]
    )
    assert qa.status == "fail" and qa.abstained and qa.error is None
    assert len(qa.windows) == _MAX_CHECK_WINDOWS
    assert qa.details[-1] == f"... (+{149 - _MAX_CHECK_WINDOWS} more)"


def test_column_projection(tmp_path, test_session):
    path = tmp_path / "frames.parquet"
    pq.write_table(
        pa.table({"t": [0.0, 1.0, 2.0], "grip": [1.0, 1.0, 1.0], "other": [1, 2, 3]}),
        path,
    )
    frames = LeRobotFrames(file=dc.File.at(path, session=test_session), start=0, end=3)
    with patch.object(
        LeRobotFrames,
        "_read_arrow",
        autospec=True,
        side_effect=LeRobotFrames._read_arrow,
    ) as read:
        qa = check_episode(
            frames,
            checks=["gripper_noop", "action_chunk_boundary"],
            timestamp_col="t",
            gripper_state_col="grip",
        )
    read.assert_called_once_with(
        frames, columns=["t", "action", "grip"], missing_ok=True
    )
    assert qa.rules == ["gripper_noop"]
    assert qa.windows[0].streams == ["grip"]
    assert qa.windows[0].file == frames.file
    assert len(qa.abstained) == 1


def test_fixed_size_list_arrow_frames():
    from datachain.checks.robotics_checks import _arrow_column

    vectors = pa.array([[i, 1, 2, 3] for i in range(6)], type=pa.list_(pa.float64(), 4))
    frames = pa.table(
        {
            "timestamp": [0, 1, 2, 3],
            "observation.state": pa.chunked_array(
                [vectors.slice(1, 2), vectors.slice(3, 2)]
            ),
        }
    )
    for name in frames.column_names:
        values = _arrow_column(frames[name])
        assert isinstance(values, np.ndarray)
        np.testing.assert_array_equal(values, frames[name].to_pylist())
    assert check_episode(frames, checks=["joint_spikes"]).status == "pass"


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("timestamp_col", ""),
        ("state_col", 123),
        ("action_col", None),
        ("gripper_state_col", ""),
        ("gripper_action_col", 123),
    ],
)
def test_invalid_column_option(column, value):
    with pytest.raises(ValueError, match=column):
        dc.checks.robotics(**{column: value})


def test_duplicate_episode_inputs():
    spec = dc.checks.robotics(frames_col="obs")
    with pytest.raises(TypeError, match=r"^duplicate episode inputs: \['frames'\]$"):
        spec.evaluate({}, frames={})


def test_spec():
    spec = dc.checks.robotics(
        frames_col="obs",
        videos_col=None,
        uid_col="id",
        checks=["idle_head"],
    )
    assert spec.input_columns() == ["obs", "id"]
    qa = spec.evaluate({"timestamp": [0, 1], "observation.state": [1, 1]}, "abc")
    assert qa.windows[0].uid == "abc"
    assert qa.windows[0].file is None
    assert spec.identity() == spec.identity() and len(spec.identity()) == 64
    assert (
        dc.checks.robotics().identity() != dc.checks.robotics(min_idle_s=2).identity()
    )
    for bad in ({"checks": ["typo"]}, {"chunk_size": 1}, {"num_frames": 1}):
        with pytest.raises(ValueError):
            dc.checks.robotics(**bad)
    with pytest.raises(TypeError, match="source_col"):
        dc.checks.robotics(source_col="source")  # type: ignore[call-arg]


def test_clean_episode_all_checks():
    t = np.arange(21) * 0.1
    texture = planted_images()[0][1]
    images = [(stamp, np.roll(texture, i, axis=1)) for i, stamp in enumerate(t)]
    qa = check_episode(
        {"timestamp": t, "observation.state": t, "action": t}, {"front": images}
    )
    assert qa == dc.checks.RoboticsCheck()


def test_camera_abstention_preserves_findings():
    qa = check_episode(
        videos={"wrist": None, "front": planted_images()}, checks=["black_camera"]
    )
    assert qa.rules == ["black_camera"] and qa.status == "fail"
    assert qa.windows[0].streams == ["front"]
    assert qa.abstained == ["black_camera: wrist: missing video"]


def test_derivatives_on_irregular_grid_and_extreme_dt():
    t = np.array([0.0, 0.01, 0.23, 0.37, 1.7])
    assert joint_spikes(t, 2 * t + 1, max_vel=2.1, max_jerk=0.01).status == "pass"
    with np.errstate(all="raise"):
        qa = joint_spikes([0.0, 1e-310, 0.1, 1.0], [0.0, 1.0, 1.0, 1.0])
    assert qa.status == "error" and "float64" in qa.error


def test_reject_batched_targets():
    from datachain.lib.udf import BatchMapper, BindContext
    from datachain.lib.utils import DataChainParamsError

    with pytest.raises(DataChainParamsError, match="one row"):
        dc.checks.robotics().bind(BindContext(settings=None, target=BatchMapper))


@pytest.mark.parametrize("encoded", [False, True])
def test_blur_at_constant_brightness(tmp_path, test_session, encoded):
    # A six-pixel box average removes this periodic texture while preserving
    # its mean luminance. Only texture disappears during the middle segment.
    texture = planted_images()[0][1]
    smooth = np.mean([np.roll(texture, k, axis=1) for k in range(6)], axis=0)
    images = [
        (i / 4, (smooth if 4 <= i < 10 else texture).astype("uint8")) for i in range(16)
    ]
    video = (
        encode_clip(tmp_path / "blur.mp4", test_session, images, range(16))
        if encoded
        else images
    )
    result = check_episode(
        videos=video,
        checks=["blur_camera", "black_camera"],
        num_frames=32,
        blur_threshold=1000,
    )
    assert result.rules == ["blur_camera"]
    (window,) = result.windows
    times = np.linspace(0, 4, 32) if encoded else np.arange(16) / 4
    assert (window.start_s, window.end_s) == (
        times[times >= 1][0],
        times[times < 2.5][-1],
    )


def test_stalled_vfr_fragment(tmp_path, test_session):
    # The second frame stays on screen from 0.5s through the fragment end.
    bright = np.full((32, 32), 255, dtype=np.uint8)
    dark = np.zeros_like(bright)
    file = encode_clip(
        tmp_path / "stall.mp4",
        test_session,
        [(0, bright), (0.5, dark), (5, bright)],
        [0, 2, 20],
    )
    fragment = VideoFragment(video=file, start=0, end=5)
    qa = check_episode(
        videos=fragment,
        checks=["frozen_camera", "black_camera", "blur_camera"],
        num_frames=10,
    )
    assert qa.rules == ["frozen_camera", "black_camera", "blur_camera"]
    freeze, black, blur = qa.windows
    first_dark = 5 / 9
    assert freeze.start_s == black.start_s == pytest.approx(first_dark)
    assert freeze.measurements["distinct_frames"] == 1
    assert freeze.measurements["stalled"] is True
    assert freeze.measurements["frame_pairs"] == 8
    assert freeze.end_s == black.end_s == blur.end_s == 5


def test_single_frame_frozen_through_end(tmp_path, test_session):
    file = encode_clip(
        tmp_path / "single.mp4",
        test_session,
        [(0, np.zeros((32, 32), dtype=np.uint8))],
        [0],
    )
    qa = check_episode(
        videos=file,
        checks=["frozen_camera", "black_camera", "blur_camera"],
        min_frozen_s=0.25,
        min_black_s=0.25,
    )
    assert qa.rules == ["frozen_camera", "black_camera", "blur_camera"]
    assert [(w.start_s, w.end_s) for w in qa.windows] == [(0, 0.25)] * 3


def test_robotics_exports_and_module_patch():
    from datachain.checks import robotics_checks
    from datachain.lib.model_store import BUILTIN_MODELS

    assert dc.checks.robotics is robotics_checks.robotics
    assert dc.checks.RoboticsCheckSpec is robotics_checks.RoboticsCheckSpec
    assert dc.checks.check_episode is check_episode
    assert BUILTIN_MODELS["RoboticsCheck"] == robotics_checks.__name__
    with patch("datachain.checks.robotics_checks.check_episode") as mocked:
        assert robotics_checks.check_episode is mocked


@pytest.mark.parametrize(
    "limits",
    [
        ([np.nan], [1]),
        ([0, 1], [1]),
        ([-1, False], [0, 1]),
        ([0], [np.inf]),
        ([1], [0]),
        (["0"], [1]),
        ([0],),
        ([], []),
        ([[0]], [[1]]),
    ],
)
def test_invalid_joint_limits(limits):
    with pytest.raises(ValueError, match="joint_limits"):
        dc.checks.robotics(joint_limits=limits)
    with pytest.raises(ValueError, match="joint_limits"):
        joint_spikes([0, 1], [0, 0], joint_limits=limits)


def test_joint_limits_must_match_observed_axes():
    with pytest.raises(ValueError, match="joint_limits"):
        joint_spikes([0, 1], [0, 0], joint_limits=([0, 0], [1, 1]))


@pytest.mark.parametrize(
    ("fn", "args", "name", "spec_name", "value"),
    [
        (frozen_camera, (None,), "threshold", "frozen_threshold", np.nan),
        (black_camera, (None,), "threshold", "black_threshold", True),
        (blur_camera, (None,), "min_blur_s", "min_blur_s", -1),
        (idle_head, ([], []), "motion_threshold", "motion_threshold", np.inf),
        (idle_tail, ([], []), "min_idle_s", "min_idle_s", False),
        (gripper_noop, ([],), "min_actuation", "min_actuation", -1),
        (timestamp_drift, ([],), "max_dt_s", "max_dt_s", False),
        (joint_spikes, ([], []), "max_jerk", "max_jerk", -1),
        (joint_spikes, ([], []), "max_jerk", "max_jerk", np.inf),
        (joint_spikes, ([], []), "max_vel", "max_vel", 10**400),
        (joint_spikes, ([], []), "max_vel", "max_vel", np.bool_(True)),
        (action_chunk_boundary, ([], []), "boundary_ratio", "boundary_ratio", -1),
        (action_chunk_boundary, ([], []), "chunk_size", "chunk_size", True),
        (black_camera, (None,), "num_frames", "num_frames", 2.5),
        *[
            (gripper_noop, ([],), "gripper_index", "gripper_index", value)
            for value in (True, "bad", 1.5)
        ],
    ],
)
def test_invalid_check_options(fn, args, name, spec_name, value):
    with pytest.raises(ValueError, match=name):
        fn(*args, **{name: value})
    with pytest.raises(ValueError, match=spec_name):
        dc.checks.robotics(**{spec_name: value})


@pytest.mark.parametrize("fn", [check_episode, dc.checks.robotics])
def test_empty_selection(fn):
    with pytest.raises(ValueError, match="at least one robotics check"):
        fn(checks=[])


def test_drift_uses_observed_time_span_and_rejects_bool_duration():
    qa = timestamp_drift(
        [10, 11, 2], video_durations={"invalid": True, "front": 12, "aligned": 9}
    )
    assert qa.abstained == ["timestamp_drift: invalid: missing video duration"]
    ordering, mismatch = qa.windows
    assert ordering.measurements["kind"] == "non_monotonic"
    assert mismatch.measurements["joint_duration"] == 9
    assert (mismatch.start_s, mismatch.end_s) == (2, 14)


@pytest.mark.parametrize("dtype", [bool, str, object, complex])
def test_invalid_image_dtype(dtype):
    image = np.zeros((4, 4), dtype=dtype)
    qa = black_camera([(0, image), (1, image)])
    assert qa.status == "error"
    assert "intensities" in qa.error


@pytest.mark.parametrize("times", [[0, 2, 1], [0, 0, 1]])
def test_duration_only_requires_increasing_video_times(times):
    qa = check_episode(
        {"timestamp": [0, 1]},
        videos=[(t, None) for t in times],
        checks=["timestamp_drift"],
    )
    assert qa.status == "error"
    assert qa.abstained == ["timestamp_drift: camera: missing video duration"]


def test_nullable_identifiers_and_bound_name():
    from datachain.lib.udf import BindContext, Mapper

    spec = dc.checks.robotics(checks=["idle_tail"], videos_col=None, uid_col="uid")
    run = spec.bind(BindContext(settings=None, target=Mapper))
    assert run.__name__ == run.__qualname__ == "checks_robotics"
    (window,) = run({"timestamp": [0, 1], "observation.state": [0, 0]}, None).windows
    assert (window.uid, window.file) == ("episode", None)


def test_gripper_index_on_single_axis():
    qa = gripper_noop([0, 1], [1, 2], gripper_index=5)
    assert qa.status == "error" and "index 5" in qa.error


@pytest.mark.parametrize("dedicated", ["state", "action"])
def test_dedicated_gripper_axis_alongside_vector(dedicated):
    frames = {
        "timestamp": [0, 1],
        "grip": [0, 0],
        "action": [[0, 0], [0, 1]],
        "observation.state": [[0, 0], [1, 0]],
    }
    qa = check_episode(
        frames,
        checks=["gripper_noop"],
        gripper_index=1,
        **{f"gripper_{dedicated}_col": "grip"},
    )
    (w,) = qa.windows
    assert w.measurements["mode"] == ("stuck" if dedicated == "state" else "inactive")


def test_empty_parquet_projection(tmp_path, test_session):
    path = tmp_path / "other.parquet"
    pq.write_table(pa.table({"other": [1, 2]}), path)
    frames = LeRobotFrames(file=dc.File.at(path, session=test_session), start=0, end=2)
    with patch.object(LeRobotFrames, "to_arrow") as read:
        qa = check_episode(frames, checks=["timestamp_drift"])
    read.assert_not_called()
    assert qa.status == "pass"
    assert qa.error is None
    assert qa.abstained == ["timestamp_drift: missing timestamps"]


@pytest.mark.parametrize("hz", [30, 50, 100])
def test_joint_spikes_static_encoder_noise(hz):
    t = np.arange(hz) / hz
    noise = np.random.default_rng(42).integers(-1, 2, size=(hz, 6)) * (2 * np.pi / 4096)
    assert joint_spikes(t, noise).status == "pass"
    state = np.column_stack((noise, t))  # Six encoders and an actuating gripper.
    frames = {"timestamp": t, "observation.state": state, "action": t}
    texture = planted_images()[0][1]
    video = [(stamp, np.roll(texture, i, axis=1)) for i, stamp in enumerate(t)]
    assert check_episode(frames, video).status == "pass"

    state[hz // 2, 0] += 0.04
    qa = check_episode(frames, checks=["joint_spikes"], max_jerk=0.03 * hz**3)
    assert qa.windows[0].measurements["violation_kinds"] == ["jerk"]


def test_short_episode_optional_jerk():
    t = [0, 1, 2]
    assert joint_spikes(t, t).status == "pass"
    short_jerk = joint_spikes(t, t, max_jerk=0)
    assert short_jerk.status == "pass"
    assert short_jerk.error is None
    assert short_jerk.abstained == [
        "joint_spikes: jerk needs four consecutive increasing timestamps"
    ]
    assert joint_spikes(t, t, max_vel=0).rules == ["joint_spikes"]


def test_chunk_boundary_smooth_reach_with_idle_ends():
    t = np.arange(180) / 30
    phase = np.clip((t - 2) / 1.5, 0, 1)
    reach = 0.85 * (1 - np.cos(np.pi * phase))
    assert np.max(np.diff(reach)[15::16]) > 0.05
    assert action_chunk_boundary(t, reach).status == "pass"


@pytest.mark.parametrize("check", [idle_head, idle_tail])
def test_slow_joint_drift(check):
    t = np.arange(301) / 30
    assert check(t, 0.02 * t).status == "pass"


def test_fragment_past_eof_reports_playable_duration(tmp_path, test_session):
    texture = planted_images()[0][1]
    images = [(i / 4, np.roll(texture, i, axis=1)) for i in range(16)]
    video = encode_clip(tmp_path / "short.mp4", test_session, images, range(16))
    fragment = VideoFragment(video=video, start=1.0, end=8.0)
    qa = check_episode(
        {"timestamp": np.arange(29) / 4},
        videos=fragment,
        checks=["timestamp_drift", "frozen_camera"],
    )
    assert not qa.abstained
    (window,) = qa.windows
    assert window.measurements == {
        "kind": "duration_mismatch",
        "video_duration": 3.0,
        "joint_duration": 7.0,
    }
    assert (
        "fragment extends past end of video"
        in frozen_camera(VideoFragment(video=video, start=5, end=8)).error
    )


def test_constant_image_with_distinct_pts(tmp_path, test_session):
    images = [(i / 4, np.zeros((32, 32), np.uint8)) for i in range(8)]
    video = encode_clip(tmp_path / "still.mp4", test_session, images, range(8))
    (window,) = frozen_camera(video, num_frames=8).windows
    assert window.measurements["distinct_frames"] == 8
    assert window.measurements["stalled"] is False


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_normalized_float_camera_images(channels):
    texture = planted_images()[0][1].astype(np.float32) / 255
    image = np.repeat(texture[..., None], channels, axis=2)
    images = [(i / 4, np.roll(image, i, axis=1)) for i in range(12)]
    spec = dc.checks.robotics(frames_col=None)
    assert spec.evaluate(images).status == "pass"
    assert black_camera([(t, np.zeros_like(a)) for t, a in images]).rules == [
        "black_camera"
    ]


def test_default_kinematics_with_pandas_frames(tmp_path, test_session):
    t = np.arange(21) * 0.1
    path = tmp_path / "frames.parquet"
    vectors = [[-v, v] for v in t]
    pq.write_table(
        pa.table({"timestamp": t, "observation.state": vectors, "action": vectors}),
        path,
    )
    frames = LeRobotFrames(
        file=dc.File.at(path, session=test_session), start=0, end=len(t)
    )
    spec = dc.checks.robotics(videos_col=None)
    assert spec.evaluate(frames.to_pandas()).status == "pass"
    with pytest.raises(
        ValueError, match="at least one of frames_col or videos_col must be set"
    ):
        dc.checks.robotics(frames_col=None, videos_col=None, checks=["idle_head"])


def test_nonstring_camera_name_abstains():
    qa = check_episode(videos={0: planted_images()}, checks=["black_camera"])
    assert qa.abstained == ["black_camera: camera names must be strings"]


def test_huge_duration_abstains():
    qa = timestamp_drift([0, 1], video_durations={"front": 10**400})
    assert qa.abstained == ["timestamp_drift: front: missing video duration"]


def test_numpy_integer_options():
    options = {"gripper_index": -1, "chunk_size": 2, "num_frames": 8}
    spec = dc.checks.robotics(**{k: np.int64(v) for k, v in options.items()})
    assert spec.identity() == dc.checks.robotics(**options).identity()


@pytest.mark.parametrize("fn", [dc.checks.robotics, check_episode])
def test_unknown_robotics_option(fn):
    with pytest.raises(TypeError, match=r"^unknown robotics options: .*typo"):
        fn(typo=42)


def test_evidence_file_pointers(tmp_path, test_session):
    frames_path = tmp_path / "frames.parquet"
    pq.write_table(
        pa.table({"timestamp": [0.0, 1.0], "observation.state": [1.0, 1.0]}),
        frames_path,
    )
    frames_file = dc.File.at(frames_path, session=test_session)
    frames = LeRobotFrames(file=frames_file, start=0, end=2)

    (w_lerobot,) = check_episode(frames, checks=["idle_head"]).windows
    assert w_lerobot.file == frames_file

    explicit_file = dc.File.at(frames_path, session=test_session)
    (w_explicit,) = check_episode(
        {"timestamp": [0.0, 1.0], "observation.state": [1.0, 1.0]},
        file=explicit_file,
        checks=["idle_head"],
    ).windows
    assert w_explicit.file == explicit_file

    clip = encode_clip(
        tmp_path / "black.mp4",
        test_session,
        [(i / 4, np.zeros((32, 32), np.uint8)) for i in range(8)],
        range(8),
    )
    (w_video,) = black_camera(clip, num_frames=8).windows
    assert w_video.file is not None
    assert type(w_video.file) is dc.File
    assert w_video.file.path == clip.path

    frag = VideoFragment(video=clip, start=0.0, end=2.0)
    (w_frag,) = check_episode(videos={"top": frag}, checks=["black_camera"]).windows
    assert w_frag.file is not None
    assert type(w_frag.file) is dc.File
    assert w_frag.file.path == clip.path


def test_identity_includes_algorithm_version(monkeypatch):
    spec = dc.checks.robotics()
    identity = spec.identity()
    monkeypatch.setattr("datachain.checks.robotics_checks._ROBOTICS_CHECK_VERSION", 2)
    assert spec.identity() != identity


@pytest.mark.parametrize("fps", [1, 1.5, 2])
def test_duration_mismatch_allows_one_frame(fps):
    t = np.arange(10) / fps
    assert timestamp_drift(t, video_durations={"front": 10 / fps}).status == "pass"
    (window,) = timestamp_drift(t, video_durations={"front": 11 / fps}).windows
    assert window.measurements["kind"] == "duration_mismatch"


def test_checkpoint_hash_callable_varies_with_options():
    from datachain.hash_utils import hash_callable
    from datachain.lib.udf import BindContext, Mapper

    ctx = BindContext(settings=None, target=Mapper)
    spec_a1 = dc.checks.robotics(min_idle_s=1.0)
    spec_a2 = dc.checks.robotics(min_idle_s=1.0)
    spec_b = dc.checks.robotics(min_idle_s=2.5)
    spec_c = dc.checks.robotics(frozen_threshold=5.0)
    spec_d = dc.checks.robotics(checks=["idle_head"])
    spec_e = dc.checks.robotics(checks=["idle_tail"])

    for include_body in (True, False):
        h_a1 = hash_callable(spec_a1.bind(ctx), include_body=include_body)
        h_a2 = hash_callable(spec_a2.bind(ctx), include_body=include_body)
        h_b = hash_callable(spec_b.bind(ctx), include_body=include_body)
        h_c = hash_callable(spec_c.bind(ctx), include_body=include_body)
        h_d = hash_callable(spec_d.bind(ctx), include_body=include_body)
        h_e = hash_callable(spec_e.bind(ctx), include_body=include_body)

        assert h_a1 == h_a2
        assert len({h_a1, h_b, h_c, h_d, h_e}) == 5

    # Schema-resolved uid and LeRobotSource columns change the bound callable hash,
    # whereas non-LeRobotSource `source` columns (e.g. str / ArrowRow) are ignored.
    ctx_with_uid = BindContext(
        settings=None, target=Mapper, schema={"frames": object, "uid": str}
    )
    ctx_with_str_source = BindContext(
        settings=None,
        target=Mapper,
        schema={"frames": object, "uid": str, "source": str},
    )
    ctx_with_lerobot_source = BindContext(
        settings=None,
        target=Mapper,
        schema={"frames": object, "uid": str, "source": LeRobotSource},
    )
    spec_single = dc.checks.robotics(videos_col=None, checks=["idle_head"])
    assert hash_callable(spec_single.bind(ctx)) != hash_callable(
        spec_single.bind(ctx_with_uid)
    )
    assert hash_callable(spec_single.bind(ctx_with_uid)) == hash_callable(
        spec_single.bind(ctx_with_str_source)
    )
    assert hash_callable(spec_single.bind(ctx_with_uid)) != hash_callable(
        spec_single.bind(ctx_with_lerobot_source)
    )


def test_abstained_vs_error_contract():
    from pydantic import ValidationError

    # Healthy short episode: action_chunk_boundary abstains, missing videos abstain,
    # status remains "pass" with error=None and abstained populated for coverage checks.
    t = np.arange(5) * 0.1
    qa = check_episode({"timestamp": t, "observation.state": t})
    assert qa.status == "pass"
    assert qa.error is None
    assert any(a.startswith("action_chunk_boundary:") for a in qa.abstained)
    assert any(a.startswith("frozen_camera:") for a in qa.abstained)

    # Real corrupt-data / runtime errors produce status="error" with error set.
    bad = check_episode(
        {"timestamp": [0.0, 1.0], "observation.state": [0.0, np.nan]},
        checks=["joint_spikes"],
    )
    assert bad.status == "error"
    assert bad.error is not None

    # RoboticsCheck state validator enforces windows consistency.
    w = dc.TimeWindow(uid="ep", start_s=0.0, end_s=1.0, reason="idle_head")
    with pytest.raises(ValidationError, match="cannot have windows"):
        dc.checks.RoboticsCheck(status="pass", windows=[w])
    with pytest.raises(ValidationError, match="requires at least one window"):
        dc.checks.RoboticsCheck(status="fail", rules=["idle_head"], windows=[])


def test_windows_capped_at_max():
    from datachain.checks.robotics_checks import _MAX_CHECK_WINDOWS

    n = 10_000
    t = np.zeros(n)
    qa = check_episode(
        {"timestamp": t, "observation.state": np.zeros(n)},
        checks=["timestamp_drift", "idle_head"],
    )
    assert qa.status == "fail"
    assert len(qa.windows) == _MAX_CHECK_WINDOWS
    assert qa.total_windows == n - 1
    assert qa.details[-1] == f"... (+{n - 1 - _MAX_CHECK_WINDOWS} more)"
    assert qa.rules == ["timestamp_drift"]


def test_autobind_uid_opt_out_and_source_filtering():
    from datachain.lib.udf import BindContext, Mapper

    schema_non_lr = {"frames": object, "uid": str, "source": str}
    ctx_non_lr = BindContext(settings=None, target=Mapper, schema=schema_non_lr)

    default_spec = dc.checks.robotics(videos_col=None, checks=["idle_head"])
    assert default_spec.bind_columns(ctx_non_lr) == ["frames", "uid"]

    schema_lr = {"frames": object, "uid": str, "source": LeRobotSource}
    ctx_lr = BindContext(settings=None, target=Mapper, schema=schema_lr)
    assert default_spec.bind_columns(ctx_lr) == ["frames", "uid", "source"]

    from typing import Optional

    for optional_lr in (
        LeRobotSource | None,
        Optional[LeRobotSource],  # noqa: UP045
    ):
        ctx_opt_lr = BindContext(
            settings=None,
            target=Mapper,
            schema={"frames": object, "uid": str, "source": optional_lr},
        )
        assert default_spec.bind_columns(ctx_opt_lr) == ["frames", "uid", "source"]

    ctx_mixed_union = BindContext(
        settings=None,
        target=Mapper,
        schema={"frames": object, "uid": str, "source": LeRobotSource | str},
    )
    assert default_spec.bind_columns(ctx_mixed_union) == ["frames", "uid"]

    for opt_out in (False, ""):
        spec = dc.checks.robotics(
            videos_col=None,
            uid_col=opt_out,
            checks=["idle_head"],
        )
        assert spec.bind_columns(ctx_non_lr) == ["frames"]
        run = spec.bind(ctx_non_lr)
        qa = run({"timestamp": [0.0, 2.0], "observation.state": [1.0, 1.0]})
        assert qa.status == "fail"
        assert qa.windows[0].uid == "episode"
        assert qa.windows[0].file is None

    with pytest.raises(ValueError, match="expected non-empty input column names"):
        dc.checks.robotics(uid_col=True)  # type: ignore[arg-type]


def test_camera_sparse_sampling_abstains_and_flash_not_overstated(
    tmp_path, test_session
):
    av = pytest.importorskip("av")
    texture = planted_images()[0][1]
    dark = np.zeros_like(texture)

    def _make_60s_clip(path, black_range):
        fps = 10
        with av.open(str(path), "w") as container:
            stream = container.add_stream("mpeg4", rate=fps)
            stream.codec_context.width = stream.codec_context.height = 32
            for idx in range(60 * fps):
                t_s = idx / fps
                img = (
                    dark
                    if black_range[0] <= t_s < black_range[1]
                    else np.roll(texture, idx % 32, axis=1)
                )
                frame = av.VideoFrame.from_ndarray(img, format="gray")
                frame.pts = idx
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        return VideoFile.at(path, session=test_session)

    # (a) 3.7s blackout between sparse samples (t=4.1..7.8s, samples at 0, 4, 8, ...).
    gap_clip = _make_60s_clip(tmp_path / "gap_60s.mp4", (4.1, 7.8))
    qa_sparse = check_episode(
        videos=gap_clip,
        checks=["black_camera", "frozen_camera"],
        num_frames=16,
    )
    assert qa_sparse.status == "pass"
    assert any(
        "black_camera" in a and "sample_step_exceeds_min_duration" in a
        for a in qa_sparse.abstained
    )
    assert any(
        "frozen_camera" in a and "sample_step_exceeds_min_duration" in a
        for a in qa_sparse.abstained
    )

    qa_dense = check_episode(
        videos=gap_clip,
        checks=["black_camera", "frozen_camera"],
        num_frames=300,
    )
    assert qa_dense.status == "fail"
    assert qa_dense.abstained == []
    assert "black_camera" in qa_dense.rules

    # (b) 0.2s black flash landing directly on the t=8.0s sample.
    flash_clip = _make_60s_clip(tmp_path / "flash_60s.mp4", (7.9, 8.1))
    qa_flash_sparse = check_episode(
        videos=flash_clip,
        checks=["black_camera"],
        num_frames=16,
    )
    assert qa_flash_sparse.status == "pass"
    assert qa_flash_sparse.windows == []
    assert any(
        "sample_step_exceeds_min_duration" in a for a in qa_flash_sparse.abstained
    )

    qa_flash_dense = check_episode(
        videos=flash_clip,
        checks=["black_camera"],
        num_frames=300,
    )
    assert qa_flash_dense.status == "pass"
    assert qa_flash_dense.windows == []
    assert qa_flash_dense.abstained == []


def test_joint_spikes_unwraps_pi_angle_wrap_but_catches_real_spikes():
    fps = 15.0
    t = np.arange(150) / fps
    # Smooth roll trajectory at ~0.27 rad/s crossing ±π multiple times.
    raw_angle = 2.9 + 0.27 * t
    wrapped_roll = (raw_angle + np.pi) % (2 * np.pi) - np.pi
    # Verify raw finite-difference velocity would falsely exceed 90 rad/s.
    assert np.max(np.abs(np.diff(wrapped_roll)) * fps) > 90.0

    other_joint = 0.5 * np.sin(0.5 * t)
    state = np.column_stack([wrapped_roll, other_joint])

    # (a) Smooth ±π wrap must NOT trigger joint_spikes (velocity or jerk).
    qa_wrap = joint_spikes(t, state, max_vel=10.0, max_jerk=100.0)
    assert qa_wrap.status == "pass"
    assert qa_wrap.windows == []
    assert qa_wrap.abstained == []

    # (b) Genuine mechanical spike of 50+ rad/s MUST still trigger joint_spikes.
    spiked_in_range = state.copy()
    spiked_in_range[60:, 1] += 3.5  # 3.5 * 15 = 52.5 rad/s (exceeds π bound)
    qa_spike_unbounded = joint_spikes(t, spiked_in_range, max_vel=10.0)
    assert qa_spike_unbounded.status == "fail"
    assert qa_spike_unbounded.rules == ["joint_spikes"]
    assert qa_spike_unbounded.windows[0].measurements["velocity"] > 50.0

    # Also test a genuine 50+ rad/s spike whose values stay inside [-π, π].
    spiked_bounded = np.column_stack([wrapped_roll, np.zeros_like(t)])
    spiked_bounded[60:, 1] = 2.5  # jump of 2.5 rad at 15 fps = 37.5 rad/s
    spiked_bounded[90:, 1] = -1.5  # jump of -4.0 rad at 15 fps = 60.0 rad/s
    qa_spike_bounded = joint_spikes(t, spiked_bounded, max_vel=10.0)
    assert qa_spike_bounded.status == "fail"
    assert qa_spike_bounded.rules == ["joint_spikes"]
    assert max(w.measurements["velocity"] for w in qa_spike_bounded.windows) > 55.0

    # (c) Near-2π jump on a joint whose explicit limits preclude wrapping across ±π
    # MUST NOT be unwrapped away.
    qa_limited = joint_spikes(
        [0, 0.1, 0.2, 0.3],
        [-3, -3, 3, 3],
        joint_limits=([-3], [3]),
        max_vel=10,
    )
    assert qa_limited.status == "fail"
    assert qa_limited.rules == ["joint_spikes"]
    assert qa_limited.windows[0].measurements["velocity"] == pytest.approx(60.0)


def test_encoded_camera_boundary_blackout_not_missed(tmp_path, test_session):
    av = pytest.importorskip("av")
    texture = planted_images()[0][1]
    dark = np.zeros_like(texture)
    fps = 10
    path = tmp_path / "boundary_7_5s.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.codec_context.width = stream.codec_context.height = 32
        for idx in range(75):
            t_s = idx / fps
            img = dark if 1.0 <= t_s < 2.0 else np.roll(texture, idx % 32, axis=1)
            frame = av.VideoFrame.from_ndarray(img, format="gray")
            frame.pts = idx
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    clip = VideoFile.at(path, session=test_session)
    qa = check_episode(
        videos=clip,
        checks=["black_camera"],
        num_frames=16,
        min_black_s=0.5,
    )
    assert qa.status == "fail"
    assert qa.rules == ["black_camera"]
    assert qa.abstained == []
    assert len(qa.windows) == 1
    assert qa.windows[0].start_s == pytest.approx(1.0)
    assert qa.windows[0].end_s == pytest.approx(1.5)


def test_adaptive_num_frames_default_healthy_16s_video(tmp_path, test_session):
    av = pytest.importorskip("av")
    texture = planted_images()[0][1]
    fps = 10
    path = tmp_path / "healthy_16s.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.codec_context.width = stream.codec_context.height = 32
        for idx in range(16 * fps):
            img = np.roll(texture, idx % 32, axis=1)
            frame = av.VideoFrame.from_ndarray(img, format="gray")
            frame.pts = idx
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    clip = VideoFile.at(path, session=test_session)

    # Default check_episode() and robotics() adapt num_frames to cover min_black_s=0.5
    # on a 16s clip without abstaining.
    qa_episode = check_episode(
        videos=clip,
        checks=["frozen_camera", "black_camera", "blur_camera"],
    )
    assert qa_episode.status == "pass"
    assert qa_episode.abstained == []
    assert qa_episode.windows == []

    spec = dc.checks.robotics(frames_col=None)
    qa_spec = spec.evaluate(clip)
    assert qa_spec.status == "pass"
    assert qa_spec.abstained == []
    assert qa_spec.windows == []

    # Explicit num_frames=16 still preserves sparse-sampling abstention on >7.5s clips.
    qa_explicit = check_episode(
        videos=clip,
        checks=["frozen_camera", "black_camera"],
        num_frames=16,
    )
    assert qa_explicit.status == "pass"
    assert any("sample_step_exceeds_min_duration" in a for a in qa_explicit.abstained)
