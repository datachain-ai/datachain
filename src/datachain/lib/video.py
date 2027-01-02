import os
import posixpath
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from math import atan2, ceil, degrees, floor, hypot, isfinite
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from fsspec.utils import stringify_path
from numpy import ndarray
from PIL import Image as PilImage

from datachain.lib.file import (
    PARTIAL_READ_BLOCK_SIZE,
    File,
    FileError,
    VFileRegistry,
    Video,
    VideoFile,
    VideoFrame,
    sha256,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from datachain.client.writeconfig import WriteConfig

try:
    import av
    import ffmpeg
    from av.sidedata.sidedata import Type as _SideDataType
except ImportError as exc:
    raise ImportError(
        "Missing dependencies for processing video.\n"
        "To install run:\n\n"
        "  pip install 'datachain[video]'\n"
    ) from exc

_DISPLAYMATRIX = _SideDataType.DISPLAYMATRIX

VIDEO_TIME_BASE = 1_000_000
# DISPLAYMATRIX rotation entries are 16.16 fixed point (FFmpeg libavutil/display.h).
DISPLAY_MATRIX_FIXED_POINT = 1 << 16
FFMPEG_FRAGMENT_TIMEOUT_MIN = 60.0
FFMPEG_FRAGMENT_TIMEOUT_FACTOR = 10.0
FFMPEG_FRAGMENT_EXECUTABLE = "ffmpeg"
FFMPEG_FRAGMENT_ARGS = ("-nostdin", "-hide_banner", "-loglevel", "error")
FRAME_INDEX_EPSILON = 1e-9
# Frame windows up to this estimated size are read in small blocks
SMALL_BLOCK_WINDOW_MAX_SIZE = 16 * 1024 * 1024


class _SeekLandedAfterStartError(Exception):
    pass


def _display_matrix_rotation(frame) -> int:
    """
    Clockwise display rotation (0/90/180/270) from a frame's DISPLAYMATRIX,
    matching what FFmpeg/OpenCV apply on playback (PyAV does not autorotate).

    Only right-angle rotation is applied: scale is normalized out and any
    flipped or off-axis matrix is snapped to the nearest 0/90/180/270, as
    OpenCV does. Returns 0 when there is no rotation metadata.
    """
    try:
        side_data = frame.side_data.get(_DISPLAYMATRIX)
        if side_data is None:
            return 0
        matrix = np.frombuffer(bytes(side_data), dtype=np.int32)  # native int32
    except Exception:  # noqa: BLE001  # malformed side data -> no rotation
        return 0
    if matrix.size < 9:
        return 0

    # Rotation angle, normalizing out scale (FFmpeg av_display_rotation_get).
    a = matrix[0] / DISPLAY_MATRIX_FIXED_POINT
    b = matrix[1] / DISPLAY_MATRIX_FIXED_POINT
    c = matrix[3] / DISPLAY_MATRIX_FIXED_POINT
    d = matrix[4] / DISPLAY_MATRIX_FIXED_POINT
    scale_x = hypot(a, c)
    scale_y = hypot(b, d)
    if scale_x == 0 or scale_y == 0:
        return 0

    theta = degrees(atan2(b / scale_y, a / scale_x))
    return round(theta / 90) % 4 * 90


def _frame_to_ndarray(frame) -> ndarray:
    """Decode a frame to an RGB array, applying display-matrix rotation."""
    array = frame.to_ndarray(format="rgb24")
    rotation = _display_matrix_rotation(frame)
    if rotation == 0:
        return array
    # np.rot90 is counter-clockwise; negate k for clockwise.
    return np.ascontiguousarray(np.rot90(array, k=-(rotation // 90) % 4))


def _video_stream_rotation(container, video_stream) -> int:
    """Stream display rotation. Rotation is a per-stream property, but PyAV
    exposes the DISPLAYMATRIX only on frames, so the first frame is decoded.
    Decode failure or absence -> 0, never blocks metadata."""
    try:
        frame = next(container.decode(video_stream), None)
    except Exception:  # noqa: BLE001
        return 0
    if frame is None:
        return 0
    return _display_matrix_rotation(frame)


def _stream_frames(container, video_stream, fps: float) -> int:
    frames = int(video_stream.frames or 0)
    if frames <= 0 and fps > 0:
        duration = _video_duration(container, video_stream)
        if duration > 0:
            frames = ceil(duration * fps)
    return frames


def video_info(file: File | VideoFile, video_stream_index: int = 0) -> Video:
    """
    Returns video file information.

    Args:
        file (VideoFile): Video file object.
        video_stream_index: Zero-based index among video streams.

    Returns:
        Video: Video file information.
    """
    return _video_info(file, video_stream_index=video_stream_index)


def _video_info(
    file: File | VideoFile,
    video_stream_index: int = 0,
    *,
    include_rotation: bool = True,
) -> Video:
    file = file.as_video_file()
    _validate_video_stream_index(video_stream_index)

    try:
        with file._open_read(block_size=PARTIAL_READ_BLOCK_SIZE, cache=False) as f:
            with av.open(f) as container:
                video_stream = _video_stream(
                    container,
                    video_stream_index,
                    file.source,
                    file.path,
                    "unable to extract metadata from video file",
                )
                return _stream_video_info(
                    container, video_stream, include_rotation=include_rotation
                )
    except FileError:
        raise
    except Exception as exc:
        raise FileError(
            "unable to extract metadata from video file", file.source, file.path
        ) from exc


def _stream_video_info(
    container, video_stream, *, include_rotation: bool = False
) -> Video:
    fps = _video_fps(video_stream)
    width = int(video_stream.codec_context.width or 0)
    height = int(video_stream.codec_context.height or 0)
    rotation = (
        _video_stream_rotation(container, video_stream) if include_rotation else 0
    )
    # 90/270 rotation swaps the display dimensions, as get_np() does.
    if rotation in (90, 270):
        width, height = height, width
    return Video(
        width=width,
        height=height,
        fps=fps,
        duration=_video_duration(container, video_stream),
        frames=_stream_frames(container, video_stream, fps),
        format=container.format.name or "",
        codec=video_stream.codec_context.name or "",
    )


def _validate_video_stream_index(video_stream_index: int) -> None:
    if video_stream_index < 0:
        raise ValueError("video_stream_index must be a non-negative integer")


def _video_stream(
    container, video_stream_index: int, source: str, path: str, error: str
):
    video_streams = list(container.streams.video)
    if video_stream_index >= len(video_streams):
        raise FileError(
            f"{error}: video_stream_index {video_stream_index} is out of range",
            source,
            path,
        )
    return video_streams[video_stream_index]


def _video_fps(video_stream) -> float:
    for rate in (
        video_stream.average_rate,
        video_stream.base_rate,
        video_stream.guessed_rate,
    ):
        if rate:
            return float(rate)
    return -1.0


def _video_duration(container, video_stream) -> float:
    if container.duration is not None:
        return float(container.duration / VIDEO_TIME_BASE)
    if video_stream.duration is not None and video_stream.time_base is not None:
        return float(video_stream.duration * video_stream.time_base)
    return -1.0


def _stream_duration(container, video_stream) -> float:
    """Selected video stream duration in seconds, falling back to container."""
    if video_stream.duration is not None and video_stream.time_base is not None:
        return float(video_stream.duration * video_stream.time_base)
    if container.duration is not None:
        return float(container.duration / VIDEO_TIME_BASE)
    return -1.0


def _has_constant_frame_rate(video_stream) -> bool:
    average_rate = video_stream.average_rate
    base_rate = video_stream.base_rate
    guessed_rate = video_stream.guessed_rate
    if not average_rate or not base_rate or average_rate != base_rate:
        return False
    return not guessed_rate or guessed_rate == average_rate


def _stream_start_time(video_stream) -> float:
    if video_stream.start_time is None or video_stream.time_base is None:
        return 0.0
    return float(video_stream.start_time * video_stream.time_base)


def _seekable(file_obj) -> bool:
    seekable = getattr(file_obj, "seekable", None)
    if seekable is not None:
        try:
            return bool(seekable())
        except OSError:
            return False
    return hasattr(file_obj, "seek") and hasattr(file_obj, "tell")


def _seek_to_frame(container, file_obj, video_stream, frame: int, fps: float) -> bool:
    if (
        frame <= 0
        or fps <= 0
        or video_stream.start_time not in (None, 0)
        or video_stream.time_base is None
        or not _seekable(file_obj)
        or not _has_constant_frame_rate(video_stream)
    ):
        return False

    offset = (video_stream.start_time or 0) + int(
        (frame / fps) / video_stream.time_base
    )
    try:
        container.seek(offset, backward=True, any_frame=False, stream=video_stream)
    except (av.error.FFmpegError, OSError, ValueError):
        return False
    return True


def _decoded_frame_index(decoded_frame, fps: float, video_stream) -> int:
    if decoded_frame.pts is not None and decoded_frame.time_base is not None:
        timestamp = float(decoded_frame.pts * decoded_frame.time_base)
    elif decoded_frame.time is not None:
        timestamp = float(decoded_frame.time)
    else:
        return 0

    frame_position = (timestamp - _stream_start_time(video_stream)) * fps
    return max(0, floor(frame_position + FRAME_INDEX_EPSILON))


def _find_decoded_frame(container, video_stream, frame: int, fps: float, seeked: bool):
    start_frame_index = 0
    for decoded_offset, decoded_frame in enumerate(container.decode(video_stream)):
        if decoded_offset == 0 and seeked:
            start_frame_index = _decoded_frame_index(decoded_frame, fps, video_stream)
            if start_frame_index > frame:
                return None

        frame_index = start_frame_index + decoded_offset
        if frame_index == frame:
            return decoded_frame
        if frame_index > frame:
            return None

    return None


def _decoded_frames(container, video_stream, start: int, fps: float, seeked: bool):
    start_frame_index = 0
    for decoded_offset, decoded_frame in enumerate(container.decode(video_stream)):
        if decoded_offset == 0 and seeked:
            start_frame_index = _decoded_frame_index(decoded_frame, fps, video_stream)
            if start_frame_index > start:
                raise _SeekLandedAfterStartError

        yield start_frame_index + decoded_offset, decoded_frame


def _video_frames_from_decoded(
    video: VideoFile,
    decoded_frames,
    start: int,
    end: int,
    step: int,
    fps: float,
    video_stream_index: int,
) -> Iterator[VideoFrame]:
    for frame_index, frame in decoded_frames:
        if frame_index >= end:
            break
        if frame_index < start or (frame_index - start) % step:
            continue

        video_frame = VideoFrame(
            video=video,
            frame=frame_index,
            video_stream_index=video_stream_index,
            timestamp=_frame_timestamp(frame, frame_index, fps),
        )
        video_frame._decoded = frame
        yield video_frame


def video_frame_np(
    video: VideoFile, frame: int, video_stream_index: int = 0
) -> ndarray:
    """
    Reads video frame from a file and returns as numpy array.

    Display rotation is applied, matching FFmpeg/OpenCV; channels are RGB.

    Args:
        video (VideoFile): Video file object.
        frame (int): Frame index.
        video_stream_index: Zero-based index among video streams.

    Returns:
        ndarray: Video frame.
    """
    if frame < 0:
        raise ValueError("frame must be a non-negative integer")

    decoded_frame, _ = _decode_video_frame(video, frame, video_stream_index)
    return _frame_to_ndarray(decoded_frame)


class _FrameRangeError(ValueError):
    pass


def _validate_frame_end(start: int, end: int) -> None:
    if end < 0:
        raise _FrameRangeError("end_frame must be a non-negative integer.")
    if start > end:
        raise _FrameRangeError("start_frame must be less than or equal to end_frame.")


def _validate_frame_bounds(
    start: int, end: int | None, step: int, video_stream_index: int
) -> None:
    if start < 0:
        raise ValueError("start_frame must be a non-negative integer.")
    if step < 1:
        raise ValueError("step must be a positive integer.")
    _validate_video_stream_index(video_stream_index)
    if end is not None:
        _validate_frame_end(start, end)


def validate_frame_range(
    video: VideoFile,
    start: int = 0,
    end: int | None = None,
    step: int = 1,
    video_stream_index: int = 0,
) -> tuple[int, int, int]:
    """
    Validates frame range for a video file.

    Args:
        video (VideoFile): Video file object.
        start (int): Start frame index (default: 0).
        end (int, optional): End frame index (default: None).
        step (int): Step between frames (default: 1).
        video_stream_index: Zero-based index among video streams.

    Returns:
        tuple[int, int, int]: Start frame index, end frame index, and step.
    """
    _validate_frame_bounds(start, end, step, video_stream_index)

    if end is None:
        end = video._get_stream_info(video_stream_index=video_stream_index).frames
        _validate_frame_end(start, end)

    return start, end, step


def _frame_timestamp(
    frame, frame_index: int, fps: float, *, start_time: float = 0.0
) -> float:
    if frame.pts is not None and frame.time_base is not None:
        return float(frame.pts * frame.time_base) - start_time

    if frame.time is not None:
        return float(frame.time) - start_time

    if fps > 0:
        return frame_index / fps

    raise ValueError("unable to determine frame timestamp")


def _needs_default_blocks(video: VideoFile, start: int, end: int, frames: int) -> bool:
    return (
        frames <= 0 or video.size * (end - start) > SMALL_BLOCK_WINDOW_MAX_SIZE * frames
    )


def _frames_block_size(
    video: VideoFile, start: int, end: int | None, video_stream_index: int
) -> int | None:
    """Small blocks for a short window from mid-file, where read-ahead is wasted."""
    if start == 0 or video.size <= 0:
        return None
    info = video._cached_stream_info(video_stream_index)
    if info is None:
        return PARTIAL_READ_BLOCK_SIZE
    frames = info.frames
    if _needs_default_blocks(video, start, frames if end is None else end, frames):
        return None
    return PARTIAL_READ_BLOCK_SIZE


class _SequentialDecodeError(Exception):
    """Decoding has to start from frame 0, so small blocks would only slow it."""


class _LargeWindowError(Exception):
    """Window is large or frame count unknown, so default blocks fit better."""


def video_frames(
    video: VideoFile,
    start: int,
    end: int | None,
    step: int,
    video_stream_index: int = 0,
) -> Iterator[VideoFrame]:
    """Yield video frames with decoded timestamps when available."""
    _validate_frame_bounds(start, end, step, video_stream_index)

    try:
        block_size = _frames_block_size(video, start, end, video_stream_index)
        try:
            yield from _read_video_frames(
                video, start, end, step, video_stream_index, block_size
            )
        except (_SequentialDecodeError, _LargeWindowError):
            yield from _read_video_frames(
                video, start, end, step, video_stream_index, None
            )
    except (FileError, _FrameRangeError):
        raise
    except Exception as exc:
        raise FileError(
            "unable to read video frames", video.source, video.path
        ) from exc


@contextmanager
def _open_video_stream(
    video: VideoFile, video_stream_index: int, block_size: int | None, error: str
):
    with video.open(block_size=block_size) as f, av.open(f) as container:
        input_container: Any = container
        stream = _video_stream(
            input_container, video_stream_index, video.source, video.path, error
        )
        yield f, input_container, stream, _video_fps(stream)


def _read_video_frames(
    video: VideoFile,
    start: int,
    end: int | None,
    step: int,
    video_stream_index: int,
    block_size: int | None,
) -> Iterator[VideoFrame]:
    cache = video._stream_info_cache()
    with _open_video_stream(
        video, video_stream_index, block_size, "unable to read video frames"
    ) as (f, container, stream, fps):
        frames = _stream_frames(container, stream, fps)
        if video._cached_stream_info(video_stream_index, cache=cache) is None:
            info = _stream_video_info(container, stream)
            cache[(video_stream_index, False)] = info
        if end is None:
            end = frames
            _validate_frame_end(start, end)
        resolved_end = end
        if start == resolved_end:
            return
        if block_size and _needs_default_blocks(video, start, resolved_end, frames):
            raise _LargeWindowError
        seeked = _seek_to_frame(container, f, stream, start, fps)
        if block_size and not seeked:
            raise _SequentialDecodeError

        def emit(is_seeked: bool) -> Iterator[VideoFrame]:
            return _video_frames_from_decoded(
                video,
                _decoded_frames(container, stream, start, fps, is_seeked),
                start,
                resolved_end,
                step,
                fps,
                video_stream_index,
            )

        try:
            yield from emit(seeked)
        except _SeekLandedAfterStartError:
            if not seeked:
                raise
            if block_size:
                raise _SequentialDecodeError from None
            container.seek(
                stream.start_time or 0, backward=True, any_frame=False, stream=stream
            )
            yield from emit(False)


def video_frame(
    video: VideoFile, frame: int, video_stream_index: int = 0
) -> VideoFrame:
    """Return one video frame reference with an FPS-derived timestamp."""
    _validate_video_stream_index(video_stream_index)
    info = video._get_stream_info(video_stream_index=video_stream_index)
    timestamp = frame / info.fps if info.fps > 0 else -1.0
    return VideoFrame(
        video=video,
        frame=frame,
        video_stream_index=video_stream_index,
        timestamp=timestamp,
    )


def _decode_video_frame(video: VideoFile, frame: int, video_stream_index: int = 0):
    _validate_video_stream_index(video_stream_index)

    try:
        block_size = PARTIAL_READ_BLOCK_SIZE if frame > 0 else None
        try:
            decoded = _find_video_frame(video, frame, video_stream_index, block_size)
        except _SequentialDecodeError:
            decoded = _find_video_frame(video, frame, video_stream_index, None)
    except FileError:
        raise
    except Exception as exc:
        raise FileError("unable to read video frame", video.source, video.path) from exc

    if decoded is None:
        raise FileError("unable to read video frame", video.source, video.path)
    return decoded


def _find_video_frame(
    video: VideoFile, frame: int, video_stream_index: int, block_size: int | None
):
    with _open_video_stream(
        video, video_stream_index, block_size, "unable to read video frame"
    ) as (f, container, stream, fps):
        seeked = _seek_to_frame(container, f, stream, frame, fps)
        if block_size and not seeked:
            raise _SequentialDecodeError

        decoded_frame = _find_decoded_frame(container, stream, frame, fps, seeked)
        if decoded_frame is not None:
            return decoded_frame, fps

        if seeked:
            if block_size:
                raise _SequentialDecodeError
            container.seek(
                stream.start_time or 0, backward=True, any_frame=False, stream=stream
            )
            decoded_frame = _find_decoded_frame(container, stream, frame, fps, False)
            if decoded_frame is not None:
                return decoded_frame, fps
    return None


def _pick_frames(
    decoded, targets: list[float], fps: float, start_time: float
) -> list[tuple[float, Any]]:
    """For each ascending target, the frame on screen at that time: the last frame
    with time <= target, or the first frame if the target precedes it."""
    picked: list[tuple[float, Any]] = []
    prev: tuple[float, Any] | None = None
    i = 0
    for index, frame in enumerate(decoded):
        time = _frame_timestamp(frame, index, fps, start_time=start_time)
        while i < len(targets) and time > targets[i] + FRAME_INDEX_EPSILON:
            picked.append(prev or (time, frame))
            i += 1
        if i == len(targets):
            break
        prev = (time, frame)
    if prev:
        picked.extend([prev] * (len(targets) - i))
    return picked


def _seek_pick(
    container, file_obj, stream, targets: list[float], fps: float
) -> list[tuple[float, Any]]:
    """Seek by PTS for each target; raise _SequentialDecodeError to fall back."""
    if stream.time_base is None or not _seekable(file_obj):
        raise _SequentialDecodeError
    first_pts = stream.start_time or 0
    start_time = _stream_start_time(stream)
    picked: list[tuple[float, Any]] = []
    for target in targets:
        try:
            pts = first_pts + int(target / stream.time_base)
            container.seek(pts, backward=True, any_frame=False, stream=stream)
            got = _pick_frames(container.decode(stream), [target], fps, start_time)
        except (av.error.FFmpegError, OSError, OverflowError, ValueError) as exc:
            raise _SequentialDecodeError from exc
        if not got or got[0][1].pts is None:
            raise _SequentialDecodeError
        if got[0][0] > target + FRAME_INDEX_EPSILON:
            raise _SequentialDecodeError
        picked.append(got[0])
    return picked


class _PastEOFError(Exception):
    def __init__(self, duration: float) -> None:
        self.duration = duration


def _read_frames_at(
    video: VideoFile,
    targets: list[float],
    video_stream_index: int,
    seek: bool,
    *,
    not_after: float | None = None,
) -> list[tuple[float, ndarray]]:
    block_size = PARTIAL_READ_BLOCK_SIZE if seek else None
    with _open_video_stream(
        video, video_stream_index, block_size, "unable to read video frames"
    ) as (f, container, stream, fps):
        if not_after is not None:
            duration = _stream_duration(container, stream)
            if duration > 0 and not_after >= duration:
                raise _PastEOFError(duration)
        if seek:
            picked = _seek_pick(container, f, stream, targets, fps)
        else:
            picked = _pick_frames(
                container.decode(stream), targets, fps, _stream_start_time(stream)
            )
        return [(time, _frame_to_ndarray(frame)) for time, frame in picked]


def _video_frames_at(
    video: VideoFile,
    timestamps: "Sequence[float]",
    video_stream_index: int = 0,
    *,
    not_after: float | None = None,
) -> list[tuple[float, ndarray]]:
    _validate_video_stream_index(video_stream_index)
    if any(not isfinite(t) or t < 0 for t in timestamps):
        raise ValueError("timestamps must be finite and non-negative")
    if not timestamps:
        return []

    unique_targets = sorted(set(timestamps))
    try:
        try:
            frames = _read_frames_at(
                video, unique_targets, video_stream_index, True, not_after=not_after
            )
        except _SequentialDecodeError:
            frames = _read_frames_at(
                video, unique_targets, video_stream_index, False, not_after=not_after
            )
    except (FileError, _PastEOFError):
        raise
    except Exception as exc:
        raise FileError(
            "unable to read video frames", video.source, video.path
        ) from exc

    if len(frames) != len(unique_targets):
        raise FileError("video has no frames", video.source, video.path)
    by_target = dict(zip(unique_targets, frames, strict=True))
    return [by_target[t] for t in timestamps]


def video_frames_at(
    video: VideoFile, timestamps: list[float], video_stream_index: int = 0
) -> list[tuple[float, ndarray]]:
    """Decode the frame on screen at each timestamp (seconds from stream start).

    Locates frames by presentation timestamp (PTS) and applies display rotation.
    """
    return _video_frames_at(video, timestamps, video_stream_index=video_stream_index)


def _image_format(format: str) -> str:
    extension = format.lower()
    if not extension.startswith("."):
        extension = f".{extension}"

    image_format = PilImage.registered_extensions().get(extension)
    if image_format is not None:
        return image_format

    return format.upper()


def _ffmpeg_output_options(format: str) -> dict[str, str]:
    options = {"format": format}
    if format.lower() in {"m4v", "mov", "mp4"}:
        options["movflags"] = "frag_keyframe+empty_moov"
    return options


def _ffmpeg_fragment_timeout(
    start: float, end: float, timeout: float | None
) -> float | None:
    if timeout is not None:
        if timeout < 0:
            raise ValueError("timeout must be a non-negative float")
        if timeout == 0:
            return None
        return timeout

    return max(
        FFMPEG_FRAGMENT_TIMEOUT_MIN,
        (end - start) * FFMPEG_FRAGMENT_TIMEOUT_FACTOR,
    )


def _ffmpeg_fragment_cmd(video: VideoFile) -> tuple[str, ...]:
    ffmpeg_path = shutil.which(FFMPEG_FRAGMENT_EXECUTABLE)
    if ffmpeg_path is None:
        raise FileError("ffmpeg executable not found in PATH", video.source, video.path)
    return (ffmpeg_path, *FFMPEG_FRAGMENT_ARGS)


def _run_ffmpeg(stream_spec: Any, video: VideoFile, timeout: float | None) -> None:
    process = subprocess.Popen(  # noqa: S603
        stream_spec.compile(cmd=_ffmpeg_fragment_cmd(video)),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        _, err = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        process.kill()
        process.communicate()
        raise TimeoutError(f"ffmpeg timed out after {timeout:.3f} seconds") from exc

    if process.poll():
        raise ffmpeg.Error("ffmpeg", b"", err or b"")


def _video_fragment_format(video: VideoFile, format: str | None) -> str:
    if format is None:
        format = video.get_file_ext()
    format = format.removeprefix(".").lower()
    if not format:
        raise ValueError(
            f"Can't save video fragment for '{video.path}', "
            "output format must be specified when source has no extension"
        )
    return format


@contextmanager
def _local_video_input(video: VideoFile) -> Iterator[str]:
    video._raise_if_deleted()
    if cached_path := video.get_local_path():
        yield cached_path
        return

    if not video.location:
        if not video.source or video.source.startswith("file://"):
            if video._catalog is not None:
                video._catalog.get_client(video.source).check_unchanged(video)
            yield video.get_fs_path()
            return

        if video._caching_enabled:
            video.ensure_cached()
            if cached_path := video.get_local_path():
                yield cached_path
                return
    elif video._caching_enabled:
        location = cast("list[dict]", video.location)
        VFileRegistry.parent(video, location).ensure_cached()

    with tempfile.TemporaryDirectory(prefix="datachain-video-") as temp_dir:
        temp_input_name = os.path.join(temp_dir, video.name or "video")
        video.save(temp_input_name)
        yield temp_input_name


def save_video_fragment(
    video: VideoFile,
    start: float,
    end: float,
    destination: str | os.PathLike[str],
    format: str | None = None,
    client_config: dict | None = None,
    timeout: float | None = None,
    write_config: "WriteConfig | None" = None,
) -> VideoFile:
    """
    Saves video interval as a new video file. If ``destination`` is a remote
    path, the video will be uploaded to remote storage.

    The output is named ``{stem}_{hash}_{start_ms}_{end_ms}.{format}``, where
    ``hash`` is derived from the source video's ``source`` and ``path``, so
    videos with the same name in different directories don't overwrite each
    other.

    Args:
        video: Video file object.
        start: Start time in seconds.
        end: End time in seconds.
        destination: Output directory path or URI (e.g. ``s3://…``, ``gs://…``).
        format: Output format. If None, inferred from the file extension.
        client_config: Optional client configuration (e.g. credentials).
        timeout: FFmpeg subprocess timeout in seconds. If None, a timeout is
            computed from the fragment duration. Set to 0 to disable.
        write_config: Normalized object write metadata (content type/disposition,
            cache control, custom metadata) applied to the uploaded object.

    Returns:
        VideoFile: Video fragment model.
    """
    catalog = video._catalog
    if catalog is None:
        raise RuntimeError("Cannot save video fragment: catalog is not set")

    destination = stringify_path(destination)

    if start < 0 or end < 0 or start >= end:
        raise ValueError(
            f"Can't save video fragment for '{video.path}', "
            f"invalid time range: ({start:.3f}, {end:.3f})"
        )

    format = _video_fragment_format(video, format)
    timeout = _ffmpeg_fragment_timeout(start, end, timeout)

    start_ms = int(start * 1000)
    end_ms = int(end * 1000)
    path_hash = sha256(f"{video.source}/{video.path}".encode()).hexdigest()[:16]
    output_file = posixpath.join(
        destination,
        f"{video.get_file_stem()}_{path_hash}_{start_ms:06d}_{end_ms:06d}.{format}",
    )

    client, rel_path = video._resolve_destination(output_file, client_config)
    with _local_video_input(video) as input_file:
        with tempfile.TemporaryDirectory(
            prefix="datachain-video-fragment-"
        ) as temp_dir:
            temp_output = os.path.join(temp_dir, f"fragment.{format}")
            try:
                _run_ffmpeg(
                    ffmpeg.input(input_file, ss=start, to=end).output(
                        temp_output, **_ffmpeg_output_options(format)
                    ),
                    video,
                    timeout,
                )
            except TimeoutError as exc:
                raise FileError(
                    "ffmpeg timed out while saving video fragment",
                    video.source,
                    video.path,
                ) from exc

            with open(temp_output, "rb") as data:
                result = client.upload(data, rel_path, write_config=write_config)
    vf = VideoFile(**result.model_dump())
    vf._set_stream(catalog)
    return vf
