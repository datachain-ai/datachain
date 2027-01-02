"""Deterministic, episode-clock QA for robotics recordings."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from itertools import pairwise
from numbers import Integral
from types import UnionType
from typing import TYPE_CHECKING, Any, Literal, Self, Union, get_args, get_origin

import numpy as np
import pyarrow as pa
from pydantic import AliasChoices, BaseModel, Field, model_validator

from datachain.checks.security import _cap_details
from datachain.checks.types import Check
from datachain.lib.file import PARTIAL_READ_BLOCK_SIZE, VideoFile, VideoFragment
from datachain.lib.lerobot import LeRobotFrames, LeRobotSource
from datachain.lib.lerobot_common import (
    _declared_video_keys,
    _fps_grid_violations,
    _match_video_fields,
)
from datachain.lib.time_window import TimeWindow
from datachain.lib.udf import BoundSpec
from datachain.lib.utils import DataChainParamsError

if TYPE_CHECKING:
    import pandas as pd

    from datachain.lib.file import File

CameraInput = VideoFile | VideoFragment | Sequence[tuple[float, np.ndarray]]
EpisodeVideos = CameraInput | Mapping[str, CameraInput | None] | BaseModel


_ROBOTICS_CHECK_VERSION = 1
_MAX_CHECK_WINDOWS = 64
_DEFAULT_NUM_FRAMES = 16
_MAX_AUTO_NUM_FRAMES = 512


class _AbstainError(Exception):
    """Raised when a check is inapplicable (missing optional data or too short)."""


class RoboticsCheck(Check):
    """Episode QA outcome with `TimeWindow` evidence and explicit coverage gaps.

    Inherits `status`, `rules`, `details`, and `error` from `Check`. `status` is
    `"fail"` when at least one evidence window is emitted, `"error"` when checks
    errored with no confirmed windows, and `"pass"` otherwise (even if some
    checks abstained due to missing optional signals).

    Attributes:
        windows: Evidence `TimeWindow`s for failed checks, capped at 64 per
            episode (overflow is noted in `details` as `"... (+N more)"`).
            Non-empty if and only if `status == "fail"`.
        abstained: Unique `"<rule>: <reason>"` entries for checks that could not
            be evaluated (missing optional signals, too few samples, or errors).
        total_windows: Uncapped count of findings emitted for the episode (at
            least `len(windows)`).
    """

    windows: list[TimeWindow] = Field(default_factory=list)
    abstained: list[str] = Field(default_factory=list)
    total_windows: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _validate_robotics_state(self) -> Self:
        if self.status == "fail":
            if not self.windows:
                raise ValueError(
                    "RoboticsCheck(status='fail') requires at least one window"
                )
        elif self.windows:
            raise ValueError(
                f"RoboticsCheck(status={self.status!r}) cannot have windows"
            )
        self.total_windows = max(self.total_windows, len(self.windows))
        return self


def _result(
    windows=(),
    abstained=(),
    errors=(),
    *,
    rules=None,
    total_windows: int | None = None,
):
    window_list = list(windows)
    capped_windows = window_list[:_MAX_CHECK_WINDOWS]
    total = (
        len(window_list)
        if total_windows is None
        else max(len(window_list), total_windows)
    )
    detail_lines = [
        f"{w.reason}: {', '.join(w.streams)} [{w.start_s:g}, {w.end_s:g})"
        for w in capped_windows
    ]
    if total > len(capped_windows):
        detail_lines.append(f"... (+{total - len(capped_windows)} more)")
    details = _cap_details(detail_lines)
    error_list = list(dict.fromkeys(errors))
    abstained_list = list(dict.fromkeys(abstained))
    fired_rules = (
        list(dict.fromkeys(rules))
        if rules is not None
        else list(dict.fromkeys(w.reason for w in window_list))
    )
    return RoboticsCheck(
        status="fail" if capped_windows else "error" if error_list else "pass",
        rules=fired_rules,
        details=details,
        windows=capped_windows,
        abstained=abstained_list,
        total_windows=total,
        error="; ".join(error_list) if error_list else None,
    )


def _window(rule, uid, file, streams, start, end, **metrics):
    return TimeWindow(
        uid="episode" if uid is None else str(uid),
        file=file,
        start_s=start,
        end_s=end,
        streams=streams,
        reason=rule,
        severity="fail",
        measurements=metrics,
    )


def _video_file(video: Any, fallback: File | None = None) -> File | None:
    if isinstance(video, VideoFragment):
        return video.video
    if isinstance(video, VideoFile):
        return video
    return fallback


def _runs(mask):
    """Yield half-open index ranges of consecutive true values."""
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return zip(edges[::2], edges[1::2], strict=True)


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        return False
    try:
        return np.isfinite(float(value))
    except OverflowError:
        return False


def _validate_threshold(name, value):
    if not _finite_number(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")


def _validate_int(name, value, minimum=None):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")  # noqa: TRY004
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return int(value)


def _joint_limits(limits, axes=None):
    if not isinstance(limits, tuple) or len(limits) != 2:
        raise ValueError("joint_limits must be a (lower, upper) tuple")
    lower, upper = (np.asarray(side, dtype=object) for side in limits)
    if (
        lower.ndim != 1
        or not lower.size
        or lower.shape != upper.shape
        or (axes is not None and lower.size != axes)
        or not all(_finite_number(value) for side in (lower, upper) for value in side)
    ):
        raise ValueError("joint_limits must contain finite bounds for each state axis")
    if np.any(lower > upper):
        raise ValueError("joint_limits must have lower <= upper")
    return tuple(map(float, lower)), tuple(map(float, upper))


def _times(data):
    if data is None:
        raise _AbstainError("missing timestamps")
    t = np.asarray(data, dtype=np.float64)
    if t.ndim != 1 or not np.all(np.isfinite(t)) or np.any(t < 0):
        raise ValueError("need at least two finite non-negative timestamps")
    if len(t) < 2:
        raise _AbstainError("need at least two finite non-negative timestamps")
    return t


def _signal(data, t, name):
    if data is None:
        raise _AbstainError(f"{name}: missing signal")
    q = np.asarray(data, dtype=np.float64)
    if q.ndim == 1:
        q = q[:, None]
    if q.ndim != 2 or len(q) != len(t) or not q.size or not np.all(np.isfinite(q)):
        raise ValueError(f"{name}: need finite signal values aligned to timestamps")
    return q


@dataclass
class _Samples:
    times: np.ndarray
    images: list[np.ndarray]
    end: float
    pts: np.ndarray | None = None


def _bounds(video):
    from datachain.lib.video import _open_video_stream, _stream_duration

    file = video.video if isinstance(video, VideoFragment) else video
    with _open_video_stream(file, 0, PARTIAL_READ_BLOCK_SIZE, "missing video") as (
        _,
        container,
        stream,
        _,
    ):
        duration = _stream_duration(container, stream)
    if isinstance(video, VideoFragment):
        if not 0 <= video.start < video.end or not np.isfinite(video.end):
            raise ValueError("invalid video duration")
        end = min(video.end, duration) if duration > 0 else video.end
        return file, video.start, end
    return file, 0.0, duration


def _video_times(pairs):
    t = _times([p[0] for p in pairs])
    if np.any(np.diff(t) <= 0):
        raise ValueError("video timestamps must increase")
    return t


def _samples(video, num_frames, bounds=None):
    pts = None
    if video is None:
        raise _AbstainError("missing video")
    if isinstance(video, (VideoFragment, VideoFile)):
        from datachain.lib.video import video_frames_at

        file, start, end = bounds or _bounds(video)
        if isinstance(video, VideoFragment) and end <= start:
            raise ValueError("fragment extends past end of video")
        if not 0 <= start < end or not np.isfinite(end):
            raise ValueError("invalid video duration")
        inset = min(1e-7, (end - start) / (2 * max(num_frames - 1, 1)))
        grid = np.linspace(start, end, num_frames)
        grid[-1] = min(end - inset, np.nextafter(end, start))
        targets = grid.tolist()
        decoded = video_frames_at(file, targets)
        pts = np.asarray([stamp for stamp, _ in decoded])
        pairs = [
            (target - start, image)
            for target, (_, image) in zip(targets, decoded, strict=True)
        ]
        episode_end = end - start
    else:
        pairs = list(video)
        episode_end = pairs[-1][0] if pairs else 0.0
    t = _video_times(pairs)
    images = [np.asarray(p[1]) for p in pairs]
    shape = images[0].shape
    if len(shape) not in (2, 3) or (len(shape) == 3 and shape[-1] not in (1, 3, 4)):
        raise ValueError("expected grayscale or RGB image")
    if any(
        a.shape != shape
        or a.dtype.kind not in "iuf"
        or not a.size
        or not np.all((a >= 0) & (a <= 255))
        for a in images
    ):
        raise ValueError(
            "expected same-sized non-empty images with finite intensities in [0, 255]"
        )
    if all(np.issubdtype(a.dtype, np.floating) and a.max() <= 1.0 for a in images):
        images = [a.astype(np.float64) * 255.0 for a in images]
    return _Samples(t, images, episode_end, pts)


def _pixels(image):
    a = image.astype(np.float64, copy=False)
    return a[..., :3] if a.ndim == 3 else a


def _luma(image):
    a = _pixels(image)
    if a.ndim == 2:
        return a
    if a.shape[2] == 1:
        return a[..., 0]
    return a @ [0.2126, 0.7152, 0.0722]


def _camera(rule, video, camera_name, uid, file, num_frames, threshold, minimum):
    num_frames = _validate_int("num_frames", num_frames, 2)
    _validate_threshold("threshold", threshold)
    _validate_threshold(f"min_{rule.removesuffix('_camera')}_s", minimum)
    try:
        samples = _samples(video, num_frames)
    except _AbstainError as exc:
        return _result(abstained=[f"{rule}: {camera_name}: {exc}"])
    except Exception as exc:  # noqa: BLE001 - storage and optional codec failures
        msg = f"{rule}: {camera_name}: {exc}"
        return _result(abstained=[msg], errors=[msg])
    return _camera_findings(
        rule,
        samples,
        camera_name,
        uid,
        _video_file(video, file),
        threshold,
        minimum,
    )


def _camera_findings(rule, samples, camera_name, uid, file, threshold, minimum):
    images, t = samples.images, samples.times
    if rule == "frozen_camera":
        scores = [np.abs(_pixels(b) - _pixels(a)).mean() for a, b in pairwise(images)]
    elif rule == "black_camera":
        scores = [_luma(a).mean() for a in images]
    else:
        if min(images[0].shape[:2]) < 3:
            return _result(abstained=[f"{rule}: {camera_name}: image smaller than 3x3"])
        scores = []
        for a in images:
            y = _luma(a)
            lap = (
                4 * y[1:-1, 1:-1]
                - y[:-2, 1:-1]
                - y[2:, 1:-1]
                - y[1:-1, :-2]
                - y[1:-1, 2:]
            )
            scores.append(lap.var())
    values = np.asarray(scores)
    abstained = []
    sample_step = float(np.max(np.diff(t)))
    if minimum > 0 and sample_step > minimum + 1e-9:
        abstained.append(
            f"{rule}: {camera_name}: sample_step_exceeds_min_duration "
            f"({sample_step:.3g}s > {minimum:g}s)"
        )
    windows = []
    for i, j in _runs(values < threshold):
        if j < len(values):
            end = t[j] if rule == "frozen_camera" else t[j - 1]
        else:
            end = samples.end
        if end - t[i] < minimum - 1e-6:
            continue
        run = values[i:j]
        if rule == "frozen_camera":
            pts = samples.pts[i : j + 1] if samples.pts is not None else None
            metrics = {
                "mean_abs_diff": run.mean(),
                "frame_pairs": int(j - i),
                "distinct_frames": int(j - i + 1)
                if pts is None
                else len(np.unique(pts)),
                "stalled": pts is not None and bool(np.any(pts[1:] == pts[:-1])),
            }
        else:
            key = "luma" if rule == "black_camera" else "laplacian_var"
            metrics = {f"min_{key}": run.min(), f"mean_{key}": run.mean()}
        windows.append(_window(rule, uid, file, [camera_name], t[i], end, **metrics))
    return _result(windows, abstained)


def frozen_camera(
    video: CameraInput,
    *,
    threshold=1.0,
    min_frozen_s=1.0,
    num_frames=16,
    camera_name="camera",
    uid="episode",
    file: File | None = None,
) -> RoboticsCheck:
    """Flag consecutive low-difference pairs spanning at least min_frozen_s.

    The duration spans sampled frames. Repeated decoded PTS indicate that
    multiple sample times displayed the same frame.
    """
    return _camera(
        "frozen_camera",
        video,
        camera_name,
        uid,
        file,
        num_frames,
        threshold,
        min_frozen_s,
    )


def black_camera(
    video: CameraInput,
    *,
    threshold=10.0,
    min_black_s=0.5,
    num_frames=16,
    camera_name="camera",
    uid="episode",
    file: File | None = None,
) -> RoboticsCheck:
    """Find runs of low Rec. 709 mean luminance (0..255)."""
    return _camera(
        "black_camera",
        video,
        camera_name,
        uid,
        file,
        num_frames,
        threshold,
        min_black_s,
    )


def blur_camera(
    video: CameraInput,
    *,
    threshold=50.0,
    min_blur_s=0.0,
    num_frames=16,
    camera_name="camera",
    uid="episode",
    file: File | None = None,
) -> RoboticsCheck:
    """Find runs of low spatial Laplacian variance."""
    return _camera(
        "blur_camera",
        video,
        camera_name,
        uid,
        file,
        num_frames,
        threshold,
        min_blur_s,
    )


def _idle(
    rule, timestamps, state, signal_name, uid, file, motion_threshold, min_idle_s
):
    _validate_threshold("motion_threshold", motion_threshold)
    _validate_threshold("min_idle_s", min_idle_s)
    try:
        t = _times(timestamps)
        q = _signal(state, t, signal_name)
        if np.any(np.diff(t) <= 0):
            raise _AbstainError("idle duration requires increasing timestamps")
    except _AbstainError as exc:
        return _result(abstained=[f"{rule}: {exc}"])
    except (TypeError, ValueError) as exc:
        msg = f"{rule}: {exc}"
        return _result(abstained=[msg], errors=[msg])
    anchor = q[0] if rule == "idle_head" else q[-1]
    disp = np.abs(q - anchor).max(axis=1)
    moving = np.flatnonzero(disp > motion_threshold)
    i, j = 0, len(t) - 1
    if moving.size:
        if rule == "idle_head":
            j = moving[0] - 1
        else:
            i = moving[-1] + 1
    duration = t[j] - t[i]
    if j > i and duration >= min_idle_s:
        return _result(
            [
                _window(
                    rule,
                    uid,
                    file,
                    [signal_name],
                    t[i],
                    t[j],
                    idle_s=duration,
                    max_delta=disp[i : j + 1].max(),
                )
            ]
        )
    return _result()


def idle_head(
    timestamps,
    state,
    *,
    signal_name="observation.state",
    uid="episode",
    file: File | None = None,
    motion_threshold=1e-3,
    min_idle_s=1.0,
) -> RoboticsCheck:
    """Measure the leading hold by displacement from the first sample.

    motion_threshold uses the state signal's units (radians by default).
    """
    return _idle(
        "idle_head",
        timestamps,
        state,
        signal_name,
        uid,
        file,
        motion_threshold,
        min_idle_s,
    )


def idle_tail(
    timestamps,
    state,
    *,
    signal_name="observation.state",
    uid="episode",
    file: File | None = None,
    motion_threshold=1e-3,
    min_idle_s=1.0,
) -> RoboticsCheck:
    """Measure the trailing hold by displacement from the last sample.

    motion_threshold uses the state signal's units (radians by default).
    """
    return _idle(
        "idle_tail",
        timestamps,
        state,
        signal_name,
        uid,
        file,
        motion_threshold,
        min_idle_s,
    )


def gripper_noop(
    timestamps,
    state=None,
    action=None,
    *,
    gripper_index=-1,
    state_name="observation.state",
    action_name="action",
    min_actuation=0.05,
    uid="episode",
    file: File | None = None,
) -> RoboticsCheck:
    """Check gripper excursion and distinguish inactive from commanded-but-stuck."""
    return _gripper_result(
        timestamps,
        [
            (state_name, state, "state_ptp", False),
            (action_name, action, "command_ptp", False),
        ],
        gripper_index,
        min_actuation,
        uid,
        file,
    )


def _gripper_result(timestamps, signals, gripper_index, min_actuation, uid, file):
    gripper_index = _validate_int("gripper_index", gripper_index)
    _validate_threshold("min_actuation", min_actuation)
    try:
        t = _times(timestamps)
        if np.any(np.diff(t) <= 0):
            raise _AbstainError("gripper duration requires increasing timestamps")
        metrics = {}
        streams = []
        for name, data, key, dedicated in signals:
            if data is not None:
                q = _signal(data, t, name)
                index = 0 if dedicated and q.shape[1] == 1 else gripper_index
                metrics[key] = np.ptp(q[:, index])
                streams.append(name)
        if not metrics:
            raise _AbstainError("missing gripper state and command")
    except _AbstainError as exc:
        return _result(abstained=[f"gripper_noop: {exc}"])
    except (TypeError, ValueError, IndexError) as exc:
        msg = f"gripper_noop: {exc}"
        return _result(abstained=[msg], errors=[msg])
    if metrics.get("state_ptp", metrics.get("command_ptp")) < min_actuation:
        mode = "stuck" if metrics.get("command_ptp", 0) >= min_actuation else "inactive"
        return _result(
            [
                _window(
                    "gripper_noop",
                    uid,
                    file,
                    streams,
                    t[0],
                    t[-1],
                    mode=mode,
                    **metrics,
                )
            ]
        )
    return _result()


def timestamp_drift(
    timestamps,
    *,
    video_durations=None,
    max_dt_s=None,
    max_dt_ratio=2.5,
    min_gap_excess_s=0.001,
    max_duration_mismatch_s=0.5,
    expected_fps=None,
    fps_tolerance_s=1e-4,
    signal_name="timestamp",
    uid="episode",
    file: File | None = None,
) -> RoboticsCheck:
    """Check timestamp ordering, inter-sample gaps, optional FPS grid, and durations."""
    _validate_threshold("max_dt_ratio", max_dt_ratio)
    _validate_threshold("min_gap_excess_s", min_gap_excess_s)
    _validate_threshold("max_duration_mismatch_s", max_duration_mismatch_s)
    _validate_threshold("fps_tolerance_s", fps_tolerance_s)
    if max_dt_s is not None:
        _validate_threshold("max_dt_s", max_dt_s)
    if expected_fps is not None and (
        not _finite_number(expected_fps) or expected_fps <= 0
    ):
        raise ValueError("expected_fps must be a positive finite number")
    try:
        t = _times(timestamps)
    except _AbstainError as exc:
        return _result(abstained=[f"timestamp_drift: {exc}"])
    except (TypeError, ValueError) as exc:
        msg = f"timestamp_drift: {exc}"
        return _result(abstained=[msg], errors=[msg])
    dt = np.diff(t)
    positive = dt[dt > 0]
    median = np.median(positive) if positive.size else 0.0
    gaps = dt > (max_dt_s if max_dt_s is not None else max_dt_ratio * median)
    if max_dt_s is None:
        gaps &= dt - median > min_gap_excess_s
    bad_idx = np.flatnonzero(gaps | (dt <= 0))
    total_windows = len(bad_idx)
    windows = [
        _window(
            "timestamp_drift",
            uid,
            file,
            [signal_name],
            t[i],
            max(t[i], t[i + 1]),
            kind="gap" if gaps[i] else "non_monotonic",
            dt=dt[i],
            median_pos_dt=median,
        )
        for i in bad_idx[:_MAX_CHECK_WINDOWS]
    ]
    if expected_fps is not None and not windows:
        bad = _fps_grid_violations(t, float(expected_fps), float(fps_tolerance_s))
        if bad.size:
            i = int(bad[0])
            prev = max(0, i - 1)
            windows.append(
                _window(
                    "timestamp_drift",
                    uid,
                    file,
                    [signal_name],
                    t[prev],
                    max(t[prev], t[i]),
                    kind="fps_grid_drift",
                    frame_index=i,
                    expected_s=float(t[0] + i / float(expected_fps)),
                    actual_s=float(t[i]),
                    fps=float(expected_fps),
                    tolerance_s=float(fps_tolerance_s),
                )
            )
            total_windows += 1
    abstained = []
    errors = []
    start, end = t.min(), t.max()
    joint = end - start
    # Allow one sample period plus roundoff from subtracting timestamps.
    slack = max(max_duration_mismatch_s, median) + np.spacing(joint)
    for camera, duration in sorted((video_durations or {}).items()):
        if not _finite_number(duration) or duration < 0:
            msg = f"timestamp_drift: {camera}: missing video duration"
            abstained.append(msg)
            errors.append(msg)
        elif abs(duration - joint) > slack:
            total_windows += 1
            if len(windows) < _MAX_CHECK_WINDOWS:
                windows.append(
                    _window(
                        "timestamp_drift",
                        uid,
                        file,
                        [camera, signal_name],
                        start,
                        max(end, start + duration),
                        kind="duration_mismatch",
                        video_duration=float(duration),
                        joint_duration=joint,
                    )
                )
    return _result(windows, abstained, errors, total_windows=total_windows)


def _derivative(values, times, valid):
    """Differentiate adjacent valid samples on their interval midpoints."""
    dt = np.diff(times)
    mask = valid[:-1] & valid[1:] & (dt > 0)
    out = np.zeros_like(values[1:])
    out[mask] = (values[1:][mask] - values[:-1][mask]) / dt[mask, None]
    return out, times[:-1] + 0.5 * dt, mask


def _unwrap_angle_axes(
    q: np.ndarray,
    joint_limits: tuple[tuple[float, ...], tuple[float, ...]] | None = None,
) -> np.ndarray:
    """Unwrap ±π circular angle discontinuities on axes bounded in [-π, π]."""
    bound = np.pi + 1e-2
    bounded = (q.min(axis=0) >= -bound) & (q.max(axis=0) <= bound)
    if joint_limits is not None:
        lower = np.asarray(joint_limits[0], dtype=np.float64)
        upper = np.asarray(joint_limits[1], dtype=np.float64)
        # Exclude axes whose explicit mechanical limits preclude wrapping across ±π.
        bounded &= (lower <= -np.pi + 1e-6) & (upper >= np.pi - 1e-6)
    if not np.any(bounded):
        return q
    out = q.copy()
    out[:, bounded] = np.unwrap(q[:, bounded], discont=1.5 * np.pi, axis=0)
    return out


def _spike_derivatives(q, t, max_vel, max_jerk, peaks, *, joint_limits=None):
    q_unwrapped = _unwrap_angle_axes(q, joint_limits=joint_limits)
    vel, tv, valid = _derivative(q_unwrapped, t, np.ones(len(t), dtype=bool))
    speed = np.abs(vel).max(axis=1)
    peaks["velocity"] = np.where(valid & (speed > max_vel), speed, 0.0)
    if max_jerk is None:
        return False
    acc, ta, valid_a = _derivative(vel, tv, valid)
    jerk, _, valid_j = _derivative(acc, ta, valid_a)
    mag = np.abs(jerk).max(axis=1)
    peaks["jerk"] = np.zeros_like(speed)
    peaks["jerk"][2:] = np.where(valid_j & (mag > max_jerk), mag, 0.0)
    return valid_j.any()


def joint_spikes(
    timestamps,
    state,
    *,
    joint_limits=None,
    max_vel=10.0,
    max_jerk: float | None = None,
    signal_name="observation.state",
    uid="episode",
    file: File | None = None,
) -> RoboticsCheck:
    """Check axis limits and derivatives on consecutive valid time intervals.

    max_vel and optional max_jerk use input signal units (radians by default)
    per second and per second cubed, respectively.
    """
    _validate_threshold("max_vel", max_vel)
    if max_jerk is not None:
        _validate_threshold("max_jerk", max_jerk)
    try:
        t = _times(timestamps)
        q = _signal(state, t, signal_name)
    except _AbstainError as exc:
        return _result(abstained=[f"joint_spikes: {exc}"])
    except (TypeError, ValueError) as exc:
        msg = f"joint_spikes: {exc}"
        return _result(abstained=[msg], errors=[msg])
    # Attribute each violation to the transition ending at its sample.
    peaks = {}
    parsed_limits: tuple[tuple[float, ...], tuple[float, ...]] | None = None
    if joint_limits is not None:
        parsed_limits = _joint_limits(joint_limits, q.shape[1])
        lower, upper = parsed_limits
        excess = np.maximum(lower - q, q - upper).max(axis=1)
        peaks["joint_limit"] = np.maximum(excess[:-1], excess[1:])
    abstained = []
    errors = []
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            has_jerk = _spike_derivatives(
                q, t, max_vel, max_jerk, peaks, joint_limits=parsed_limits
            )
    except FloatingPointError:
        msg = "joint_spikes: derivative exceeds float64 range"
        abstained.append(msg)
        errors.append(msg)
    else:
        if max_jerk is not None and not has_jerk:
            abstained.append(
                "joint_spikes: jerk needs four consecutive increasing timestamps"
            )
    windows = []
    offending = np.zeros(len(t) - 1, dtype=bool)
    for peak in peaks.values():
        offending |= peak > 0
    runs = list(_runs(offending))
    for i, j in runs[:_MAX_CHECK_WINDOWS]:
        metrics = {k: v[i:j].max() for k, v in peaks.items() if v[i:j].max() > 0}
        windows.append(
            _window(
                "joint_spikes",
                uid,
                file,
                [signal_name],
                t[i : j + 1].min(),
                t[i : j + 1].max(),
                violation_kinds=list(metrics),
                **metrics,
            )
        )
    return _result(windows, abstained, errors, total_windows=len(runs))


def action_chunk_boundary(
    timestamps,
    actions,
    *,
    chunk_size=16,
    boundary_ratio=4.0,
    min_jump=0.05,
    signal_name="action",
    uid="episode",
    file: File | None = None,
) -> RoboticsCheck:
    """Compare boundary jumps with the median of nearby intra-chunk steps.

    min_jump uses the action signal's units (radians by default).
    """
    chunk_size = _validate_int("chunk_size", chunk_size, 2)
    _validate_threshold("min_jump", min_jump)
    _validate_threshold("boundary_ratio", boundary_ratio)
    try:
        t = _times(timestamps)
        a = _signal(actions, t, signal_name)
        if len(t) <= chunk_size:
            raise _AbstainError("no chunk boundary")
        if np.any(np.diff(t) <= 0):
            raise _AbstainError("boundary timing requires increasing timestamps")
    except _AbstainError as exc:
        return _result(abstained=[f"action_chunk_boundary: {exc}"])
    except (TypeError, ValueError) as exc:
        msg = f"action_chunk_boundary: {exc}"
        return _result(abstained=[msg], errors=[msg])
    steps = np.abs(np.diff(a, axis=0)).max(axis=1)
    boundary = np.arange(1, len(t)) % chunk_size == 0
    windows: list[TimeWindow] = []
    total_windows = 0
    for i in np.flatnonzero(boundary & (steps > min_jump)):
        region = slice(max(0, i - chunk_size + 1), i + chunk_size)
        local = steps[region][~boundary[region]]
        median = np.median(local if local.size else steps[~boundary])
        if steps[i] > boundary_ratio * max(median, 1e-6):
            total_windows += 1
            if len(windows) < _MAX_CHECK_WINDOWS:
                windows.append(
                    _window(
                        "action_chunk_boundary",
                        uid,
                        file,
                        [signal_name],
                        t[i],
                        t[i + 1],
                        step_norm=steps[i],
                        intra_median=median,
                    )
                )
    return _result(windows, total_windows=total_windows)


_VIDEO = (frozen_camera, black_camera, blur_camera)
_ALL = tuple(
    f.__name__
    for f in (
        *_VIDEO,
        idle_head,
        idle_tail,
        gripper_noop,
        timestamp_drift,
        joint_spikes,
        action_chunk_boundary,
    )
)
_VIDEO_NAMES = tuple(f.__name__ for f in _VIDEO)


@dataclass(frozen=True)
class _Options:
    timestamp_col: str = "timestamp"
    state_col: str = "observation.state"
    action_col: str = "action"
    gripper_state_col: str | None = None
    gripper_action_col: str | None = None
    gripper_index: int = -1
    num_frames: int | None = None
    frozen_threshold: float = 1.0
    black_threshold: float = 10.0
    blur_threshold: float = 50.0
    min_frozen_s: float = 1.0
    min_black_s: float = 0.5
    min_blur_s: float = 0.0
    motion_threshold: float = 1e-3
    min_idle_s: float = 1.0
    min_actuation: float = 0.05
    max_dt_s: float | None = None
    max_dt_ratio: float = 2.5
    min_gap_excess_s: float = 0.001
    max_duration_mismatch_s: float = 0.5
    fps_tolerance_s: float = 1e-4
    joint_limits: tuple[Sequence[float], Sequence[float]] | None = None
    max_vel: float = 10.0
    max_jerk: float | None = None
    chunk_size: int = 16
    boundary_ratio: float = 4.0
    min_jump: float = 0.05

    def __post_init__(self):
        for name, value in vars(self).items():
            if value is None and name in (
                "gripper_state_col",
                "gripper_action_col",
                "num_frames",
                "max_dt_s",
                "max_jerk",
            ):
                continue
            if name.endswith("_col"):
                if not isinstance(value, str) or not value:
                    raise ValueError(f"{name} must be a non-empty string")
            elif name in ("num_frames", "chunk_size"):
                object.__setattr__(self, name, _validate_int(name, value, 2))
            elif name == "gripper_index":
                object.__setattr__(self, name, _validate_int(name, value))
            elif name == "joint_limits":
                if value is not None:
                    object.__setattr__(self, name, _joint_limits(value))
            else:
                _validate_threshold(name, value)
                object.__setattr__(self, name, float(value))


def _options(values):
    unknown = values.keys() - {field.name for field in fields(_Options)}
    if unknown:
        raise TypeError(f"unknown robotics options: {sorted(unknown)}")
    return _Options(**values)


def _selection(checks):
    selected = tuple(dict.fromkeys(_ALL if checks is None else checks))
    if not selected:
        raise ValueError("at least one robotics check must be selected")
    if unknown := set(selected) - set(_ALL):
        raise ValueError(f"unknown robotics checks: {sorted(unknown)}")
    return selected


def _arrow_column(col: pa.ChunkedArray):
    if col.null_count == 0:
        dtype = col.type
        fixed = pa.types.is_fixed_size_list(dtype)
        value_type = dtype.value_type if fixed else dtype
        if pa.types.is_integer(value_type) or pa.types.is_floating(value_type):
            if not fixed:
                return col.to_numpy(zero_copy_only=False)
            values = col.combine_chunks().values
            if values.null_count == 0:
                return values.to_numpy(zero_copy_only=False).reshape(
                    len(col), dtype.list_size
                )
    return col.to_pylist()


def _columns(frames, selected, opt):
    names = [opt.timestamp_col]
    if selected.intersection(("idle_head", "idle_tail", "joint_spikes")):
        names.append(opt.state_col)
    if "action_chunk_boundary" in selected:
        names.append(opt.action_col)
    if "gripper_noop" in selected:
        names.extend(
            [
                opt.gripper_state_col or opt.state_col,
                opt.gripper_action_col or opt.action_col,
            ]
        )
    if isinstance(frames, LeRobotFrames):
        frames = frames._read_arrow(columns=list(dict.fromkeys(names)), missing_ok=True)
        if not frames.num_columns:
            return {}
    if isinstance(frames, pa.Table):
        return {
            n: _arrow_column(frames[n])
            for n in dict.fromkeys(names)
            if n in frames.column_names
        }
    pd_mod = sys.modules.get("pandas")
    if pd_mod is not None and isinstance(frames, pd_mod.DataFrame):
        return {n: frames[n].tolist() for n in dict.fromkeys(names) if n in frames}
    if frames is None:
        return {}
    if isinstance(frames, Mapping):
        return frames
    raise TypeError(
        f"unsupported frames type {type(frames).__name__}; expected LeRobotFrames, "
        "pyarrow.Table, pandas.DataFrame, or a mapping of column names to arrays"
    )


def _kinematics(rule, cols, durations, opt, ctx, lerobot_source=None):
    t = cols.get(opt.timestamp_col)
    q = cols.get(opt.state_col)
    if rule in ("idle_head", "idle_tail"):
        fn = idle_head if rule == "idle_head" else idle_tail
        return fn(
            t,
            q,
            signal_name=opt.state_col,
            motion_threshold=opt.motion_threshold,
            min_idle_s=opt.min_idle_s,
            **ctx,
        )
    if rule == "joint_spikes":
        return joint_spikes(
            t,
            q,
            signal_name=opt.state_col,
            joint_limits=opt.joint_limits,
            max_vel=opt.max_vel,
            max_jerk=opt.max_jerk,
            **ctx,
        )
    if rule == "gripper_noop":
        state = opt.gripper_state_col or opt.state_col
        action = opt.gripper_action_col or opt.action_col
        return _gripper_result(
            t,
            [
                (
                    state,
                    cols.get(state),
                    "state_ptp",
                    opt.gripper_state_col is not None,
                ),
                (
                    action,
                    cols.get(action),
                    "command_ptp",
                    opt.gripper_action_col is not None,
                ),
            ],
            opt.gripper_index,
            opt.min_actuation,
            **ctx,
        )
    if rule == "timestamp_drift":
        expected_fps = (
            lerobot_source.fps
            if lerobot_source is not None
            and _finite_number(lerobot_source.fps)
            and lerobot_source.fps > 0
            else None
        )
        return timestamp_drift(
            t,
            video_durations=durations,
            signal_name=opt.timestamp_col,
            max_dt_s=opt.max_dt_s,
            max_dt_ratio=opt.max_dt_ratio,
            min_gap_excess_s=opt.min_gap_excess_s,
            max_duration_mismatch_s=opt.max_duration_mismatch_s,
            expected_fps=expected_fps,
            fps_tolerance_s=opt.fps_tolerance_s,
            **ctx,
        )
    return action_chunk_boundary(
        t,
        cols.get(opt.action_col),
        signal_name=opt.action_col,
        chunk_size=opt.chunk_size,
        boundary_ratio=opt.boundary_ratio,
        min_jump=opt.min_jump,
        **ctx,
    )


def _cameras(videos, lerobot_source: LeRobotSource | None = None):
    if isinstance(videos, Mapping):
        if not all(isinstance(name, str) for name in videos):
            raise ValueError("camera names must be strings")
        return videos
    if isinstance(videos, BaseModel) and not isinstance(
        videos, (VideoFile, VideoFragment)
    ):
        if lerobot_source is not None:
            keys = _declared_video_keys(lerobot_source)
            fields, _ = _match_video_fields(videos, lerobot_source, keys)
            cameras = {k: getattr(videos, field) for k, field in fields.items()}
            unresolved: set[str] | None = set(keys) - fields.keys()
            if not unresolved:
                return cameras
        else:
            cameras = {}
            unresolved = None
        for name, field in type(videos).model_fields.items():
            # LeRobot uses AliasChoices(normalized_name, original_camera_name).
            alias = field.validation_alias
            key = field.alias or name
            if isinstance(alias, AliasChoices) and isinstance(alias.choices[-1], str):
                key = alias.choices[-1]
            if unresolved is not None and key not in unresolved:
                continue
            cameras[key] = getattr(videos, name)
        if unresolved is not None:
            for key in unresolved:
                cameras.setdefault(key, None)
        return cameras
    return {"camera": videos} if videos is not None else {}


def _resolve_num_frames(
    num_frames: int | None,
    duration: float | None,
    minimums: Sequence[float],
) -> int:
    if num_frames is not None:
        return num_frames
    if duration is None or not _finite_number(duration) or duration <= 0:
        return _DEFAULT_NUM_FRAMES
    positive = [m for m in minimums if m > 0]
    if not positive:
        return _DEFAULT_NUM_FRAMES
    ratio = float(duration) / min(positive)
    if not math.isfinite(ratio) or ratio >= _MAX_AUTO_NUM_FRAMES - 1:
        return _MAX_AUTO_NUM_FRAMES
    return min(_MAX_AUTO_NUM_FRAMES, max(_DEFAULT_NUM_FRAMES, math.ceil(ratio) + 1))


def _camera_results(videos, selected, opt, ctx, lerobot_source=None):
    durations = {}
    results = {rule: [] for rule in selected if rule in _VIDEO_NAMES}
    thresholds = {
        "frozen_camera": (opt.frozen_threshold, opt.min_frozen_s),
        "black_camera": (opt.black_threshold, opt.min_black_s),
        "blur_camera": (opt.blur_threshold, opt.min_blur_s),
    }
    try:
        cameras = _cameras(videos, lerobot_source)
    except ValueError as exc:
        return {
            rule: [
                _result(
                    abstained=[f"{rule}: {exc}"],
                    errors=[f"{rule}: {exc}"],
                )
            ]
            for rule in results
        }, {"camera": None}
    for name, video in sorted((cameras or {"camera": None}).items()):
        bounds = None
        try:
            if video is None:
                raise _AbstainError("missing video")
            if isinstance(video, (VideoFile, VideoFragment)):
                bounds = _bounds(video)
                durations[name] = (
                    max(0.0, bounds[2] - bounds[1])
                    if isinstance(video, VideoFragment)
                    else bounds[2]
                )
            if results:
                num_frames = _resolve_num_frames(
                    opt.num_frames,
                    durations.get(name),
                    [thresholds[rule][1] for rule in results],
                )
                samples = _samples(video, num_frames, bounds)
                if not bounds:
                    durations[name] = samples.end - samples.times[0]
            elif not bounds and cameras:
                times = _video_times(video)
                durations[name] = times[-1] - times[0]
        except _AbstainError as exc:
            for rule, items in results.items():
                items.append(_result(abstained=[f"{rule}: {name}: {exc}"]))
            continue
        except Exception as exc:  # noqa: BLE001 - preserve other cameras' evidence
            if cameras:
                durations.setdefault(name, None)
            for rule, items in results.items():
                msg = f"{rule}: {name}: {exc}"
                items.append(_result(abstained=[msg], errors=[msg]))
            continue
        video_ctx = {**ctx, "file": _video_file(video, ctx.get("file"))}
        for rule, items in results.items():
            threshold, minimum = thresholds[rule]
            items.append(
                _camera_findings(
                    rule,
                    samples,
                    name,
                    threshold=threshold,
                    minimum=minimum,
                    **video_ctx,
                )
            )
    return results, durations


def _evaluate(
    selected,
    opt,
    frames=None,
    videos=None,
    uid="episode",
    file: File | None = None,
    lerobot_source: LeRobotSource | None = None,
):
    frames_file = frames.file if isinstance(frames, LeRobotFrames) else file
    camera_ctx = {"uid": uid, "file": file}
    kinematics_ctx = {"uid": uid, "file": frames_file}
    results = {}
    durations = {}
    if set(selected).intersection((*_VIDEO_NAMES, "timestamp_drift")):
        results, durations = _camera_results(
            videos, selected, opt, camera_ctx, lerobot_source=lerobot_source
        )
    kinematics = set(selected) - set(_VIDEO_NAMES)
    if kinematics:
        try:
            cols = _columns(frames, kinematics, opt)
        except Exception as exc:  # noqa: BLE001 - unreadable parquet / unsupported type
            results.update(
                {
                    rule: [
                        _result(
                            abstained=[f"{rule}: {exc}"],
                            errors=[f"{rule}: {exc}"],
                        )
                    ]
                    for rule in kinematics
                }
            )
        else:
            for rule in kinematics:
                try:
                    results[rule] = [
                        _kinematics(
                            rule, cols, durations, opt, kinematics_ctx, lerobot_source
                        )
                    ]
                except Exception as exc:  # noqa: BLE001 - record error instead of crash
                    msg = f"{rule}: {exc}"
                    results[rule] = [_result(abstained=[msg], errors=[msg])]
    ordered = [item for rule in selected for item in results[rule]]
    return _result(
        [w for item in ordered for w in item.windows],
        [a for item in ordered for a in item.abstained],
        [item.error for item in ordered if item.error],
        rules=[r for item in ordered for r in item.rules],
        total_windows=sum(item.total_windows or len(item.windows) for item in ordered),
    )


def check_episode(
    frames: LeRobotFrames | pa.Table | pd.DataFrame | Mapping[str, Any] | None = None,
    videos: EpisodeVideos | None = None,
    *,
    uid: str | None = "episode",
    file: File | None = None,
    checks: Sequence[str] | None = None,
    **options: Any,
) -> RoboticsCheck:
    """Evaluate deterministic robotics QA checks on a single episode.

    Runs camera and/or kinematics checks in episode-local seconds and returns a
    `RoboticsCheck` with `status` (`"pass"`, `"fail"`, or `"error"`),
    `abstained` coverage gaps, `error` diagnostics, and at most 64 `windows`
    per episode (overflow is noted in `details` and counted in
    `total_windows`). `status == "fail"` takes precedence over `"error"` when
    findings were recorded; missing optional signals abstain without failing.

    Parameters:
        frames: Episode tabular signals (`LeRobotFrames`, PyArrow `Table`,
            pandas `DataFrame`, or column mapping), or `None`.
        videos: Single camera (`VideoFile`, `VideoFragment`, or
            `(timestamp_s, ndarray)` pairs), mapping of camera names to inputs,
            Pydantic camera model, or `None`. Float images may use `0..1` or
            `0..255` intensities; fragment timestamps are normalized to local
            seconds.
        uid: Episode identifier attached to emitted `TimeWindow`s.
        file: Fallback `File` pointer attached to emitted `TimeWindow`s when
            the evidence input itself does not carry one. Camera checks prefer
            `fragment.video` / `VideoFile` and kinematics checks prefer
            `frames.file` when `frames` is a `LeRobotFrames`.
        checks: Subset of built-in check names to run (defaults to all 9):
            `frozen_camera`, `black_camera`, `blur_camera`, `idle_head`,
            `idle_tail`, `gripper_noop`, `timestamp_drift`, `joint_spikes`,
            `action_chunk_boundary`.
        **options: Per-check column names and thresholds:
            - Columns: `timestamp_col="timestamp"`,
              `state_col="observation.state"`, `action_col="action"`,
              `gripper_state_col=None`, `gripper_action_col=None`,
              `gripper_index=-1`.
            - Camera: `num_frames=None` (adaptive: minimum 16, scaled per
              camera to cover the smallest positive `min_*_s` threshold up to
              512 frames; pass an explicit `int >= 2` to fix the frame count),
              `frozen_threshold=1.0`, `black_threshold=10.0`,
              `blur_threshold=50.0`, `min_frozen_s=1.0`, `min_black_s=0.5`,
              `min_blur_s=0.0`.
            - Kinematics: `motion_threshold=1e-3`, `min_idle_s=1.0`,
              `min_actuation=0.05`, `max_dt_s=None`, `max_dt_ratio=2.5`,
              `min_gap_excess_s=0.001`, `max_duration_mismatch_s=0.5`,
              `fps_tolerance_s=1e-4`, `joint_limits=None`, `max_vel=10.0`,
              `max_jerk=None`, `chunk_size=16`, `boundary_ratio=4.0`,
              `min_jump=0.05`.

    Returns:
        `RoboticsCheck` with `status`, `rules`, `details`, `windows` (capped at
        64), `abstained`, `total_windows`, and `error`.

    Example:
        ```py
        res = dc.checks.check_episode(
            frames=episode_df,
            videos={"top": top_cam},
            checks=["frozen_camera", "joint_spikes"],
            max_vel=8.0,
        )
        ```
    """
    return _evaluate(_selection(checks), _options(options), frames, videos, uid, file)


def _is_lerobot_source_type(annotation: Any) -> bool:
    if isinstance(annotation, type):
        return issubclass(annotation, LeRobotSource)
    if get_origin(annotation) in (Union, UnionType):
        non_none = [arg for arg in get_args(annotation) if arg is not type(None)]
        return bool(non_none) and all(
            isinstance(arg, type) and issubclass(arg, LeRobotSource) for arg in non_none
        )
    return False


@dataclass(frozen=True)
class RoboticsCheckSpec(BoundSpec):
    """A configured row-wise robotics QA check (`dc.checks.robotics()`) for `.map()`."""

    columns: tuple[tuple[str, str], ...]
    checks: tuple[str, ...]
    options: _Options
    auto_uid: bool = True

    def _resolved_columns(self, ctx=None) -> tuple[tuple[str, str], ...]:
        cols = list(self.columns)
        schema = getattr(ctx, "schema", None) if ctx is not None else None
        if schema is not None:
            keys = {k for k, _ in cols}
            if self.auto_uid and "uid" not in keys and "uid" in schema:
                cols.append(("uid", "uid"))
            source_type = schema.get("source")
            if _is_lerobot_source_type(source_type) and "lerobot_source" not in keys:
                cols.append(("lerobot_source", "source"))
        return tuple(cols)

    def input_columns(self) -> list[str]:
        return list(dict.fromkeys(col for _, col in self.columns))

    def bind_columns(self, ctx) -> list[str]:
        return list(dict.fromkeys(col for _, col in self._resolved_columns(ctx)))

    @property
    def output_count(self) -> int:
        return 1

    def identity(self) -> str:
        raw = json.dumps(
            ["robotics", _ROBOTICS_CHECK_VERSION, asdict(self)],
            sort_keys=True,
            allow_nan=False,
        )
        return hashlib.sha256(raw.encode()).hexdigest()

    def _resolved_identity(self, resolved: tuple[tuple[str, str], ...]) -> str:
        raw = json.dumps(
            [self.identity(), [list(pair) for pair in resolved]],
            sort_keys=True,
            allow_nan=False,
        )
        return hashlib.sha256(raw.encode()).hexdigest()

    def _evaluate_columns(
        self, resolved: tuple[tuple[str, str], ...], values, inputs
    ) -> RoboticsCheck:
        cols = list(dict.fromkeys(col for _, col in resolved))
        if len(values) > len(cols):
            raise TypeError("too many positional episode inputs")
        row = dict(zip(cols[: len(values)], values, strict=True))
        mapped = {key: row[col] for key, col in resolved if col in row}
        if overlap := mapped.keys() & inputs.keys():
            raise TypeError(f"duplicate episode inputs: {sorted(overlap)}")
        return _evaluate(self.checks, self.options, **mapped, **inputs)

    def evaluate(self, *values, **inputs) -> RoboticsCheck:
        return self._evaluate_columns(self.columns, values, inputs)

    def bind(self, ctx):
        if getattr(ctx.target, "is_output_batched", False) or getattr(
            ctx.target, "is_input_batched", False
        ):
            raise DataChainParamsError(
                "robotics() processes one row at a time; use .map()"
            )

        resolved = self._resolved_columns(ctx)
        cols = list(dict.fromkeys(col for _, col in resolved))
        cache_id = self._resolved_identity(resolved)

        # Positional default `_id` goes into `__defaults__` so DataChain's
        # `hash_callable()` includes the full check config in checkpoint hashes.
        if len(cols) == 1:

            def run1(v0: Any, _id: str = cache_id) -> RoboticsCheck:
                return self._evaluate_columns(resolved, (v0,), {})

            run1.__name__ = run1.__qualname__ = "checks_robotics"
            return run1
        if len(cols) == 2:

            def run2(v0: Any, v1: Any, _id: str = cache_id) -> RoboticsCheck:
                return self._evaluate_columns(resolved, (v0, v1), {})

            run2.__name__ = run2.__qualname__ = "checks_robotics"
            return run2
        if len(cols) == 3:

            def run3(v0: Any, v1: Any, v2: Any, _id: str = cache_id) -> RoboticsCheck:
                return self._evaluate_columns(resolved, (v0, v1, v2), {})

            run3.__name__ = run3.__qualname__ = "checks_robotics"
            return run3

        def run4(
            v0: Any, v1: Any, v2: Any, v3: Any, _id: str = cache_id
        ) -> RoboticsCheck:
            return self._evaluate_columns(resolved, (v0, v1, v2, v3), {})

        run4.__name__ = run4.__qualname__ = "checks_robotics"
        return run4


def _parse_optional_col(
    value: str | Literal[False] | None,
) -> tuple[str | None, bool]:
    """Return `(explicit_col, allow_auto_bind)` for `uid_col`."""
    if value is None:
        return None, True
    if value is False or value == "":
        return None, False
    if isinstance(value, str):
        return value, False
    raise ValueError("expected non-empty input column names")


def robotics(
    *,
    frames_col: str | None = "frames",
    videos_col: str | None = "videos",
    uid_col: str | Literal[False] | None = None,
    checks: Sequence[str] | None = None,
    **options: Any,
) -> RoboticsCheckSpec:
    """Build a row-wise robotics episode QA spec for `.map()`.

    Evaluates selected camera and kinematics checks per episode row, returning a
    `RoboticsCheck` column (`status` in `{"pass", "fail", "error"}`, `rules`,
    `details`, `windows` capped at 64 per episode, `abstained`,
    `total_windows`, `error`). Emitted `TimeWindow`s carry the real evidence
    `File` pointer (`fragment.video` / `VideoFile` for camera checks,
    `frames.file` for `LeRobotFrames` kinematics checks). When `checks=None`,
    the default check set follows the bound input columns (video checks only if
    `frames_col=None`; kinematics checks only if `videos_col=None`; all 9 when
    both are set).

    Parameters:
        frames_col: Column holding episode signals (`LeRobotFrames`, Arrow
            table, DataFrame, or mapping), or `None` to omit.
        videos_col: Column holding camera video(s), or `None` to omit.
        uid_col: Column for `TimeWindow.uid`. Defaults to `None` (auto-binds
            `"uid"` if present in the chain schema); pass `False` or `""` to
            disable auto-binding.
        checks: Subset of built-in check names to run: `frozen_camera`,
            `black_camera`, `blur_camera`, `idle_head`, `idle_tail`,
            `gripper_noop`, `timestamp_drift`, `joint_spikes`,
            `action_chunk_boundary`.
        **options: Check column names and thresholds forwarded to
            `check_episode()` (e.g., `num_frames=None` — adaptive minimum 16,
            scaled per camera to cover `min_*_s` up to 512 frames —
            `frozen_threshold=1.0`, `black_threshold=10.0`,
            `blur_threshold=50.0`, `min_frozen_s=1.0`, `min_idle_s=1.0`,
            `max_vel=10.0`, `joint_limits=None`, `chunk_size=16`,
            `timestamp_col="timestamp"`, `state_col="observation.state"`,
            `action_col="action"`).

    Returns:
        `RoboticsCheckSpec` for `.map()`, producing a `RoboticsCheck` column.

    Example:
        ```py
        checked = (
            dc.read_lerobot("hf://datasets/lerobot/pusht")
            .settings(parallel=True)
            .map(qa=dc.checks.robotics(max_vel=10.0, min_frozen_s=1.0))
            .save("pusht_qa")
        )
        passed = checked.filter(
            (dc.C("qa.status") == "pass")
            & (dc.func.array.length("qa.abstained") == 0)
        )
        ```
    """
    if frames_col is None and videos_col is None:
        raise ValueError("at least one of frames_col or videos_col must be set")
    if checks is None:
        if frames_col is None:
            checks = _VIDEO_NAMES
        elif videos_col is None:
            checks = tuple(name for name in _ALL if name not in _VIDEO_NAMES)
    uid_explicit, auto_uid = _parse_optional_col(uid_col)
    columns = tuple(
        (key, col)
        for key, col in (
            ("frames", frames_col),
            ("videos", videos_col),
            ("uid", uid_explicit),
        )
        if col is not None
    )
    if any(not isinstance(col, str) or not col for _, col in columns):
        raise ValueError("expected non-empty input column names")
    return RoboticsCheckSpec(
        columns,
        _selection(checks),
        _options(options),
        auto_uid=auto_uid,
    )
