from __future__ import annotations

import contextlib
import io
import json
import math
import os
import tempfile
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import numpy as np
from pydantic import ConfigDict, Field, PrivateAttr, field_validator, model_validator

from datachain.lib.data_model import DataModel

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence

    from PIL import Image as PilImage

    from datachain.lib.file import File, VideoFragment
    from datachain.lib.mcap import McapSlice

CLOCK_DOMAINS: tuple[str, ...] = ("episode", "log_ns", "header_stamp", "utc_epoch")
ABSOLUTE_CLOCKS: frozenset[str] = frozenset({"log_ns", "utc_epoch"})
NON_NEGATIVE_CLOCKS: frozenset[str] = frozenset({"episode", "log_ns", "header_stamp"})
SEVERITIES: tuple[str, ...] = ("info", "warn", "fail")

_MIN_NS = -(1 << 63) + 1
_MAX_NS = (1 << 63) - 1
_RERUN_LOG_LEVELS: dict[str, str] = {
    "info": "INFO",
    "warn": "WARN",
    "fail": "ERROR",
}
_FOXGLOVE_PARAMS = frozenset({"ds", "ds.url", "time"})
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def _parse_finite_json_float(raw: str) -> float:
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite float in measurements_json: {raw!r}")
    return val


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _serialize_measurements(measurements: Mapping[str, Any] | None) -> str:
    if measurements is None:
        return "{}"
    if not isinstance(measurements, Mapping):
        raise TypeError("measurements must be a mapping")
    normalized: dict[str, Any] = {}
    for key, val in measurements.items():
        if not isinstance(key, str):
            raise TypeError(
                f"Measurement keys must be strings, got {type(key).__name__}"
            )
        normalized[key] = val
    return json.dumps(
        normalized,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
        default=_json_default,
    )


def _normalize_streams(
    streams: str | Sequence[str] | None,
    default: Sequence[str],
) -> list[str]:
    if streams is None:
        return list(default)
    if isinstance(streams, str):
        return [streams]
    return list(streams)


def _resolve_uid(file: File, uid: str | None) -> str:
    return uid if uid is not None else (file.get_file_stem() or file.path)


def _resolve_source_uri(file: File) -> str:
    """Resolve a full URI from a `File`, preserving its scheme when present."""
    if file._catalog is not None and file.source:
        return file._catalog.get_client(file.source).get_uri(file.path)
    fs_path = file.get_fs_path()
    if file.source.lower().startswith("file://"):
        from datachain.fs.utils import path_to_fsspec_uri

        return path_to_fsspec_uri(fs_path)
    return fs_path


def _validate_local_output_path(output_path: str | os.PathLike[str]) -> Path:
    raw = os.fspath(output_path)
    if not isinstance(raw, str):
        raise TypeError(
            f"output_path must be a str or os.PathLike[str], "
            f"got {type(output_path).__name__}"
        )
    normalized = raw.replace("\\", "/")
    parsed = urlsplit(normalized)
    if (
        parsed.scheme
        and len(parsed.scheme) > 1
        and (
            "://" in normalized
            or normalized.lower().startswith(f"{parsed.scheme.lower()}:/")
        )
    ):
        raise ValueError(
            f"Remote or URI output_path is not supported ({raw!r}); "
            "pass a local filesystem path"
        )
    return Path(raw)


def _validate_finite_number(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _validate_http_url(url: str, *, name: str) -> Any:
    parts = urlsplit(url)
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        raise ValueError(f"{name} must be an http:// or https:// URL, got {url!r}")
    try:
        _ = parts.port
    except ValueError as exc:
        raise ValueError(f"{name} has an invalid port: {url!r}") from exc
    return parts


def _format_rfc3339(seconds: float, *, timestamp_ns: int | None = None) -> str:
    if timestamp_ns is not None:
        whole_s, rem_ns = divmod(timestamp_ns, 1_000_000_000)
        try:
            dt = _EPOCH + timedelta(seconds=whole_s)
        except (OverflowError, OSError, ValueError) as exc:
            raise ValueError(
                f"Timestamp {timestamp_ns!r} ns cannot be represented as RFC3339"
            ) from exc
        base = dt.strftime("%Y-%m-%dT%H:%M:%S")
        if rem_ns == 0:
            return f"{base}Z"
        frac = f"{rem_ns:09d}".rstrip("0")
        return f"{base}.{frac}Z"

    try:
        dt = _EPOCH + timedelta(seconds=seconds)
    except (OverflowError, OSError, ValueError) as exc:
        raise ValueError(
            f"Timestamp {seconds!r} cannot be represented as an RFC3339 UTC datetime"
        ) from exc
    return dt.isoformat().replace("+00:00", "Z")


def _encode_entity_part(value: str) -> str:
    """Bijectively encode an arbitrary string into a single Rerun path segment."""
    if not value:
        return "_"
    out: list[str] = []
    for ch in value:
        if ch == "_":
            out.append("__")
        elif ch.isascii() and (ch.isalnum() or ch in ".-"):
            out.append(ch)
        else:
            out.append(f"_{ord(ch):x}_")
    return "".join(out)


def _detect_and_verify_image_bytes(data: bytes) -> str:
    from PIL import Image as PilImage
    from PIL import UnidentifiedImageError

    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif data.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        mime = "image/webp"
    elif data.startswith((b"GIF87a", b"GIF89a")):
        mime = "image/gif"
    else:
        raise ValueError(
            "Unsupported image bytes; expected PNG, JPEG, WEBP, or GIF header"
        )
    try:
        with PilImage.open(io.BytesIO(data)) as img:
            img.load()
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        raise ValueError(f"Corrupted or truncated image bytes: {exc}") from exc
    return mime


def _normalize_array_to_uint8(array: np.ndarray) -> np.ndarray:
    if array.ndim not in (2, 3):
        raise ValueError(f"Image array must be 2D or 3D, got shape {array.shape}")
    if array.ndim == 3 and array.shape[2] not in (1, 3, 4):
        raise ValueError(
            f"Image array channel count must be 1, 3, or 4, got shape {array.shape}"
        )
    if array.size == 0:
        raise ValueError("Image array must not be empty")

    arr = array
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise ValueError("Floating-point image array must contain finite values")
        f64 = arr.astype(np.float64)
        min_val = float(np.min(f64))
        max_val = float(np.max(f64))
        if min_val >= 0.0 and max_val <= 1.0:
            arr = np.rint(f64 * 255.0).astype(np.uint8)
        elif max_val > min_val:
            half_min = min_val * 0.5
            half_span = (max_val * 0.5) - half_min
            arr = np.rint(((f64 * 0.5) - half_min) / half_span * 255.0).astype(np.uint8)
        else:
            arr = np.zeros(arr.shape, dtype=np.uint8)
    elif arr.dtype == np.bool_:
        arr = arr.astype(np.uint8) * 255
    elif np.issubdtype(arr.dtype, np.unsignedinteger) and arr.dtype != np.uint8:
        max_dtype = float(np.iinfo(arr.dtype).max)
        arr = np.rint((arr.astype(np.float64) / max_dtype) * 255.0).astype(np.uint8)
    elif np.issubdtype(arr.dtype, np.signedinteger):
        u64 = arr.astype(np.int64).view(np.uint64) ^ np.uint64(1 << 63)
        u_min = np.min(u64)
        span = int(np.max(u64)) - int(u_min)
        if span > 0:
            arr = np.rint(((u64 - u_min).astype(np.float64) / span) * 255.0).astype(
                np.uint8
            )
        else:
            arr = np.zeros(arr.shape, dtype=np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    return arr


def _normalize_pil_image(img: PilImage.Image) -> PilImage.Image:
    from PIL import Image as PilImage

    if img.mode in ("I", "F") or img.mode.startswith("I;16"):
        return PilImage.fromarray(_normalize_array_to_uint8(np.asarray(img)))
    if img.mode == "LA":
        return img.convert("RGBA")
    if img.mode in ("RGB", "RGBA", "L"):
        return img
    return img.convert("RGB")


def _prepare_image(image: Any) -> tuple[str, Any]:
    from PIL import Image as PilImage

    if isinstance(image, (bytes, bytearray, memoryview)):
        raw = bytes(image)
        mime = _detect_and_verify_image_bytes(raw)
        return ("bytes", (mime, raw))
    if isinstance(image, PilImage.Image):
        return ("pil", _normalize_pil_image(image))
    if isinstance(image, np.ndarray):
        return ("array", _normalize_array_to_uint8(image))
    raise TypeError(
        f"Unsupported frame type {type(image).__name__}; "
        "expected bytes, PIL.Image.Image, or numpy.ndarray"
    )


@contextlib.contextmanager
def _atomic_output_path(path: Path, *, suffix: str = ".tmp") -> Iterator[Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.stem}.",
        suffix=suffix,
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        yield tmp_path
        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def _timeline_kind(clock: str) -> str:
    return "timestamp" if clock in ABSOLUTE_CLOCKS else "duration"


def _set_rerun_time(
    rec: Any,
    timeline: str,
    seconds: float,
    kind: str,
    *,
    timestamp_ns: int | None = None,
) -> None:
    if hasattr(rec, "set_time"):
        if kind == "timestamp":
            if timestamp_ns is not None:
                rec.set_time(timeline, timestamp=np.datetime64(timestamp_ns, "ns"))
            else:
                rec.set_time(timeline, timestamp=seconds)
        elif timestamp_ns is not None:
            rec.set_time(timeline, duration=np.timedelta64(timestamp_ns, "ns"))
        else:
            rec.set_time(timeline, duration=seconds)
    elif timestamp_ns is not None and hasattr(rec, "set_time_nanos"):
        rec.set_time_nanos(timeline, timestamp_ns)
    elif hasattr(rec, "set_time_seconds"):
        rec.set_time_seconds(timeline, seconds)
    else:
        raise RuntimeError(
            "Unsupported rerun-sdk RecordingStream API: "
            "missing set_time / set_time_seconds"
        )


def _log_rerun_scalar(rr: Any, rec: Any, entity_path: str, value: float) -> None:
    if hasattr(rr, "Scalars"):
        rec.log(entity_path, rr.Scalars(value))
    else:
        rec.log(entity_path, rr.Scalar(value))


_RERUN_ENCODED_IMAGE_MIMES: frozenset[str] = frozenset({"image/png", "image/jpeg"})


def _prepare_rerun_image(image: Any) -> tuple[str, Any]:
    kind, payload = _prepare_image(image)
    if kind == "bytes":
        mime, raw = payload
        if mime in _RERUN_ENCODED_IMAGE_MIMES:
            return ("bytes", (mime, raw))
        from PIL import Image as PilImage

        with PilImage.open(io.BytesIO(raw)) as img:
            return ("array", np.asarray(_normalize_pil_image(img)))
    if kind == "pil":
        return ("array", np.asarray(payload))
    return ("array", payload)


def _log_prepared_rerun_image(
    rr: Any,
    rec: Any,
    entity_path: str,
    prepared: tuple[str, Any],
) -> None:
    kind, payload = prepared
    if kind == "bytes":
        mime, raw = payload
        if hasattr(rr, "EncodedImage"):
            rec.log(entity_path, rr.EncodedImage(contents=raw, media_type=mime))
        else:
            from PIL import Image as PilImage

            with PilImage.open(io.BytesIO(raw)) as img:
                norm = _normalize_pil_image(img)
                rec.log(entity_path, rr.Image(np.asarray(norm)))
        return
    rec.log(entity_path, rr.Image(payload))


def _try_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        result = float(value)
    except OverflowError:
        return None
    return result if math.isfinite(result) else None


def _open_rerun_recording(
    rr: Any,
    application_id: str,
    recording_id: str | None,
) -> Any:
    try:
        return rr.RecordingStream(application_id, recording_id=recording_id)
    except TypeError:
        if hasattr(rr, "new_recording"):
            return rr.new_recording(
                application_id=application_id,
                recording_id=recording_id,
            )
        raise


class TimeWindow(DataModel):
    """Evidence interval `[start_s, end_s)` referencing a recording or dataset.

    Attributes:
        uid: Episode or recording identifier.
        source: URI or path of the source bag, video, or dataset.
        start_s: Inclusive window start in seconds.
        end_s: Exclusive window end in seconds (`end_s >= start_s`).
        clock: Explicit clock domain (`"episode"`, `"log_ns"`, `"header_stamp"`,
            or `"utc_epoch"`).
        streams: Affected cameras, topics, or signals.
        reason: Rule or finding tag (e.g. `"frozen_camera"`, `"idle_tail"`, `"estop"`).
        severity: Finding severity (`"info"`, `"warn"`, or `"fail"`).
        measurements_json: Compact JSON object of numeric/categorical metrics.
        start_ns: Optional exact integer nanosecond start (e.g. from `McapSlice`).
        end_ns: Optional exact integer nanosecond end (e.g. from `McapSlice`).
    """

    model_config = ConfigDict(frozen=True)

    uid: str
    source: str
    start_s: float = Field(allow_inf_nan=False)
    end_s: float = Field(allow_inf_nan=False)
    clock: str = "episode"
    streams: list[str] = Field(default_factory=list)
    reason: str = ""
    severity: str = "warn"
    measurements_json: str = "{}"
    start_ns: int | None = Field(default=None, ge=_MIN_NS, le=_MAX_NS)
    end_ns: int | None = Field(default=None, ge=_MIN_NS, le=_MAX_NS)
    _source_file: File | None = PrivateAttr(default=None)

    @field_validator("start_s", "end_s", "start_ns", "end_ns", mode="before")
    @classmethod
    def _reject_bool_timestamp(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Timestamp must be numeric, not bool")  # noqa: TRY004
        return value

    @field_validator("clock")
    @classmethod
    def _validate_clock(cls, value: str) -> str:
        if value not in CLOCK_DOMAINS:
            raise ValueError(
                f"Invalid clock domain {value!r}; expected one of {CLOCK_DOMAINS}"
            )
        return value

    @field_validator("severity")
    @classmethod
    def _validate_severity(cls, value: str) -> str:
        if value not in SEVERITIES:
            raise ValueError(
                f"Invalid severity {value!r}; expected one of {SEVERITIES}"
            )
        return value

    @field_validator("measurements_json")
    @classmethod
    def _validate_measurements_json(cls, value: str) -> str:
        try:
            parsed = json.loads(
                value,
                parse_float=_parse_finite_json_float,
                parse_constant=_parse_finite_json_float,
            )
        except (json.JSONDecodeError, RecursionError) as exc:
            raise ValueError(f"measurements_json must be valid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("measurements_json must encode a JSON object")  # noqa: TRY004
        # Guard against deeply nested JSON even on runtimes with iterative JSON parsers.
        stack: list[tuple[Any, int]] = [(parsed, 1)]
        while stack:
            node, depth = stack.pop()
            if depth > 64:
                raise ValueError("measurements_json nesting depth exceeds limit (64)")
            if isinstance(node, dict):
                stack.extend((v, depth + 1) for v in node.values())
            elif isinstance(node, list):
                stack.extend((v, depth + 1) for v in node)
        return value

    @model_validator(mode="after")
    def _validate_interval(self) -> TimeWindow:
        if self.end_s < self.start_s:
            raise ValueError(
                f"end_s ({self.end_s}) must be greater than or equal to "
                f"start_s ({self.start_s})"
            )
        if self.clock in NON_NEGATIVE_CLOCKS and self.start_s < 0:
            raise ValueError(
                f"start_s ({self.start_s}) must be non-negative for "
                f"clock={self.clock!r}"
            )
        if (self.start_ns is None) != (self.end_ns is None):
            raise ValueError("start_ns and end_ns must both be set or both be None")
        if self.start_ns is not None and self.end_ns is not None:
            if self.end_ns < self.start_ns:
                raise ValueError(
                    f"end_ns ({self.end_ns}) must be greater than or equal to "
                    f"start_ns ({self.start_ns})"
                )
            if self.clock in NON_NEGATIVE_CLOCKS and self.start_ns < 0:
                raise ValueError(
                    f"start_ns ({self.start_ns}) must be non-negative for "
                    f"clock={self.clock!r}"
                )
            start_proj = self.start_ns / 1e9
            end_proj = self.end_ns / 1e9
            start_tol = max(1e-6, 4.0 * math.ulp(start_proj))
            end_tol = max(1e-6, 4.0 * math.ulp(end_proj))
            if (
                abs(self.start_s - start_proj) > start_tol
                or abs(self.end_s - end_proj) > end_tol
            ):
                raise ValueError(
                    "start_s/end_s must be consistent with start_ns/end_ns"
                )
        return self

    @property
    def duration_s(self) -> float:
        """Window duration in seconds (exact nanosecond diff when available)."""
        if self.start_ns is not None and self.end_ns is not None:
            return (self.end_ns - self.start_ns) / 1e9
        return self.end_s - self.start_s

    @property
    def measurements(self) -> dict[str, Any]:
        """Parsed dictionary from `measurements_json`."""
        return json.loads(self.measurements_json)

    @classmethod
    def from_mcap_slice(
        cls,
        slice: McapSlice,
        *,
        uid: str | None = None,
        reason: str = "",
        severity: str = "warn",
        clock: str = "log_ns",
        epoch_origin_s: float | None = None,
        epoch_origin_ns: int | None = None,
        streams: str | Sequence[str] | None = None,
        measurements: Mapping[str, Any] | None = None,
    ) -> TimeWindow:
        """Build a `TimeWindow` from an `McapSlice` (nanosecond log-time window).

        By default `clock="log_ns"` treats MCAP `log_time` as Unix-epoch
        nanoseconds. For boot-relative MCAP logs, pass `clock="episode"`, or
        supply `epoch_origin_ns` / `epoch_origin_s` with an absolute clock
        (`"utc_epoch"` or `"log_ns"`) to shift relative timestamps into wall time.

        Parameters:
            slice: Source `McapSlice` with nanosecond `start` and `end`.
            uid: Optional episode or recording identifier; defaults to the MCAP
                file stem (or path).
            reason: Optional rule or finding tag.
            severity: Finding severity (`"info"`, `"warn"`, or `"fail"`).
            clock: Target clock domain (`"log_ns"`, `"utc_epoch"`, or `"episode"`).
            epoch_origin_s: Optional Unix-epoch origin in seconds to add to
                relative MCAP timestamps (requires an absolute `clock`).
            epoch_origin_ns: Optional Unix-epoch origin in nanoseconds to add to
                relative MCAP timestamps (mutually exclusive with
                `epoch_origin_s`).
            streams: Optional topic or sequence of topics; defaults to
                `slice.topics`.
            measurements: Optional mapping of JSON-serializable metric values.

        Returns:
            `TimeWindow` preserving exact `start_ns`/`end_ns` nanoseconds.
        """
        if clock == "header_stamp":
            raise ValueError(
                "McapSlice only carries log_time; clock='header_stamp' is not supported"
            )
        if slice.end < slice.start:
            raise ValueError(
                f"McapSlice end ({slice.end}) must be >= start ({slice.start})"
            )
        if epoch_origin_s is not None and epoch_origin_ns is not None:
            raise ValueError("Specify at most one of epoch_origin_s or epoch_origin_ns")
        if (
            epoch_origin_s is not None or epoch_origin_ns is not None
        ) and clock not in ABSOLUTE_CLOCKS:
            raise ValueError(
                f"epoch_origin_s/epoch_origin_ns require an absolute clock, "
                f"got clock={clock!r}"
            )

        offset_ns = 0
        if epoch_origin_ns is not None:
            if isinstance(epoch_origin_ns, bool) or not isinstance(
                epoch_origin_ns, int
            ):
                raise TypeError("epoch_origin_ns must be an int")
            offset_ns = epoch_origin_ns
        elif epoch_origin_s is not None:
            origin = _validate_finite_number(epoch_origin_s, name="epoch_origin_s")
            offset_ns = round(origin * 1_000_000_000)

        start_ns = slice.start + offset_ns
        end_ns = slice.end + offset_ns
        window = cls(
            uid=_resolve_uid(slice.mcap, uid),
            source=_resolve_source_uri(slice.mcap),
            start_s=start_ns / 1e9,
            end_s=end_ns / 1e9,
            start_ns=start_ns,
            end_ns=end_ns,
            clock=clock,
            streams=_normalize_streams(streams, slice.topics),
            reason=reason,
            severity=severity,
            measurements_json=_serialize_measurements(measurements),
        )
        window._source_file = slice.mcap
        return window

    @classmethod
    def from_video_fragment(
        cls,
        fragment: VideoFragment,
        *,
        uid: str | None = None,
        reason: str = "",
        severity: str = "warn",
        clock: str = "episode",
        epoch_origin_s: float | None = None,
        streams: str | Sequence[str] | None = None,
        measurements: Mapping[str, Any] | None = None,
    ) -> TimeWindow:
        """Build a `TimeWindow` from a `VideoFragment` (second-based video window).

        If `clock` is an absolute clock (`"utc_epoch"` or `"log_ns"`),
        `epoch_origin_s` is required to convert the video's relative offsets into
        absolute wall-clock timestamps. For relative clocks, `epoch_origin_s`
        must be `None`.

        Parameters:
            fragment: Source `VideoFragment` with second-based `start` and `end`.
            uid: Optional episode or recording identifier; defaults to the video
                file stem (or path).
            reason: Optional rule or finding tag.
            severity: Finding severity (`"info"`, `"warn"`, or `"fail"`).
            clock: Target clock domain (default `"episode"`).
            epoch_origin_s: Unix-epoch origin in seconds; required for absolute
                clocks and disallowed for relative clocks.
            streams: Optional camera or stream name(s).
            measurements: Optional mapping of JSON-serializable metric values.

        Returns:
            `TimeWindow` referencing `fragment.video`.
        """
        start = float(fragment.start)
        end = float(fragment.end)
        if end < start:
            raise ValueError(f"VideoFragment end ({end}) must be >= start ({start})")

        origin = 0.0
        if clock in ABSOLUTE_CLOCKS:
            if epoch_origin_s is None:
                raise ValueError(
                    "epoch_origin_s is required when converting a VideoFragment "
                    f"to absolute clock={clock!r}"
                )
            origin = _validate_finite_number(epoch_origin_s, name="epoch_origin_s")
        elif epoch_origin_s is not None:
            raise ValueError(
                f"epoch_origin_s requires an absolute clock, got clock={clock!r}"
            )

        window = cls(
            uid=_resolve_uid(fragment.video, uid),
            source=_resolve_source_uri(fragment.video),
            start_s=origin + start,
            end_s=origin + end,
            clock=clock,
            streams=_normalize_streams(streams, ()),
            reason=reason,
            severity=severity,
            measurements_json=_serialize_measurements(measurements),
        )
        window._source_file = fragment.video
        return window

    def _resolve_presigned_file_url(self, *, expires: int = 3600) -> str | None:
        source_file = self._source_file
        if (
            source_file is None
            or source_file._catalog is None
            or not source_file.source
        ):
            return None
        client = source_file._catalog.get_client(source_file.source)
        try:
            return client.url(
                source_file.path,
                expires=expires,
                version_id=source_file.version or None,
            )
        except (TypeError, NotImplementedError):
            return None

    def foxglove_url(
        self,
        base_url: str = "https://app.foxglove.dev",
        file_url: str | None = None,
        *,
        expires: int = 3600,
    ) -> str:
        """Build a Foxglove Studio `remote-file` deep link for this window.

        Includes `ds=remote-file`, URL-encoded `ds.url` (must be an `http://` or
        `https://` URL), and an RFC3339 UTC `time` seek parameter when
        `self.clock` is an absolute epoch clock (`"utc_epoch"` or `"log_ns"`).

        When `file_url` is omitted and `self.source` is not an `http://` or
        `https://` URL (for example `s3://` or `gs://`), if this window was
        constructed from a catalog-backed `File`, a presigned URL is requested
        from its storage client via `client.url(..., expires=expires)`.

        When `self.clock` is a relative or non-UTC clock (`"episode"` or
        `"header_stamp"`), `time` is omitted because a relative offset cannot be
        converted to an absolute RFC3339 seek timestamp without an external epoch
        origin.

        Parameters:
            base_url: Foxglove Studio base URL (default `"https://app.foxglove.dev"`).
            file_url: Optional explicit `http://` or `https://` URL to the remote
                recording; overrides `self.source` and presigned URL lookup.
            expires: Presigned URL expiration in seconds when resolving a
                catalog-backed cloud `File`.

        Returns:
            Foxglove Studio deep-link URL string.
        """
        parts = _validate_http_url(base_url, name="base_url")
        if file_url is not None:
            target_url = file_url
        else:
            target_url = self.source
            try:
                _validate_http_url(target_url, name="file_url")
            except ValueError:
                presigned = self._resolve_presigned_file_url(expires=expires)
                if presigned is not None:
                    target_url = presigned
        if not target_url or not target_url.strip():
            raise ValueError(
                "A non-empty http:// or https:// source or file_url is required "
                "for Foxglove URLs"
            )
        _validate_http_url(target_url, name="file_url")

        path = parts.path
        if parts.hostname == "app.foxglove.dev" and path in ("", "/"):
            path = "/~/view"

        query_items = [
            (k, v)
            for k, v in parse_qsl(parts.query, keep_blank_values=True)
            if k not in _FOXGLOVE_PARAMS
        ]
        query_items.append(("ds", "remote-file"))
        query_items.append(("ds.url", target_url))
        if self.clock in ABSOLUTE_CLOCKS:
            query_items.append(
                ("time", _format_rfc3339(self.start_s, timestamp_ns=self.start_ns))
            )

        return urlunsplit(
            (
                parts.scheme,
                parts.netloc,
                path,
                urlencode(query_items, safe=""),
                parts.fragment,
            )
        )

    def to_rerun(
        self,
        output_path: str | os.PathLike[str],
        *,
        application_id: str = "datachain",
        recording_id: str | None = None,
        frames: Mapping[str, Sequence[tuple[float, Any]]] | None = None,
        scalars: Mapping[str, Sequence[tuple[float, float]]] | None = None,
        timeline: str = "time",
        clock: str | None = None,
    ) -> Path:
        """Export this `TimeWindow` (and optional frames/scalars) to a `.rrd` file.

        Parameters:
            output_path: Local destination `.rrd` file path.
            application_id: Rerun application identifier.
            recording_id: Optional Rerun recording identifier.
            frames: Optional mapping of entity path -> sequence of `(time_s, image)`
                pairs where `image` is encoded PNG/JPEG/WEBP/GIF `bytes`, a
                `PIL.Image.Image`, or a `numpy.ndarray`.
            scalars: Optional mapping of entity path -> sequence of `(time_s, value)`
                scalar samples.
            timeline: Rerun timeline name (default `"time"`).
            clock: Optional explicit clock domain for `frames`/`scalars` (must be
                compatible with `self.clock`).

        Returns:
            `Path` to the written `.rrd` file.
        """
        return to_rerun(
            [self],
            output_path,
            application_id=application_id,
            recording_id=recording_id,
            frames=frames,
            scalars=scalars,
            timeline=timeline,
            clock=clock,
        )


def _prepare_series(
    series_map: Mapping[str, Sequence[tuple[float, Any]]] | None,
    ts_name: str,
    prepare_value: Callable[[Any], Any],
) -> list[tuple[str, float, Any]]:
    if series_map is None:
        return []
    return [
        (
            entity_path,
            _validate_finite_number(ts, name=ts_name),
            prepare_value(value),
        )
        for entity_path, series in series_map.items()
        for ts, value in series
    ]


def _prepare_rerun_inputs(
    windows: TimeWindow | Iterable[TimeWindow],
    frames: Mapping[str, Sequence[tuple[float, Any]]] | None,
    scalars: Mapping[str, Sequence[tuple[float, float]]] | None,
    clock: str | None,
) -> tuple[
    list[TimeWindow],
    str,
    list[tuple[str, float, tuple[str, Any]]],
    list[tuple[str, float, float]],
]:
    window_list = [windows] if isinstance(windows, TimeWindow) else list(windows)
    for w in window_list:
        if not isinstance(w, TimeWindow):
            raise TypeError(f"Expected TimeWindow instances, got {type(w).__name__}")

    if clock is not None and clock not in CLOCK_DOMAINS:
        raise ValueError(
            f"Invalid clock domain {clock!r}; expected one of {CLOCK_DOMAINS}"
        )

    kinds = {_timeline_kind(w.clock) for w in window_list}
    if clock is not None:
        kinds.add(_timeline_kind(clock))
    if len(kinds) > 1:
        raise ValueError(
            "Cannot mix absolute (log_ns/utc_epoch) and relative "
            "(episode/header_stamp) clocks on the same Rerun timeline"
        )
    timeline_kind = next(iter(kinds)) if kinds else "duration"

    prepared_frames = _prepare_series(frames, "frame timestamp", _prepare_rerun_image)
    prepared_scalars = _prepare_series(
        scalars,
        "scalar timestamp",
        lambda v: _validate_finite_number(v, name="scalar value"),
    )
    return window_list, timeline_kind, prepared_frames, prepared_scalars


def _log_rerun_window(
    rr: Any,
    rec: Any,
    idx: int,
    window: TimeWindow,
    timeline: str,
    timeline_kind: str,
) -> None:
    entity_path = f"windows/{_encode_entity_part(window.uid)}/{idx}"
    level = _RERUN_LOG_LEVELS[window.severity]
    summary = (
        f"[{window.severity.upper()}] {window.reason or 'window'} "
        f"uid={window.uid} [{window.start_s:.6f}, {window.end_s:.6f}) "
        f"clock={window.clock} streams={window.streams} "
        f"source={window.source} measurements={window.measurements_json}"
    )
    _set_rerun_time(
        rec,
        timeline,
        window.start_s,
        timeline_kind,
        timestamp_ns=window.start_ns,
    )
    rec.log(entity_path, rr.TextLog(summary, level=level))

    for key, val in sorted(window.measurements.items()):
        fval = _try_finite_float(val)
        if fval is not None:
            _log_rerun_scalar(
                rr,
                rec,
                f"{entity_path}/measurements/{_encode_entity_part(str(key))}",
                fval,
            )

    if window.duration_s > 0:
        _set_rerun_time(
            rec,
            timeline,
            window.end_s,
            timeline_kind,
            timestamp_ns=window.end_ns,
        )
        rec.log(
            entity_path,
            rr.TextLog(
                f"[END] {window.reason or 'window'} "
                f"uid={window.uid} end_s={window.end_s:.6f}",
                level=level,
            ),
        )


def to_rerun(
    windows: TimeWindow | Iterable[TimeWindow],
    output_path: str | os.PathLike[str],
    *,
    application_id: str = "datachain",
    recording_id: str | None = None,
    frames: Mapping[str, Sequence[tuple[float, Any]]] | None = None,
    scalars: Mapping[str, Sequence[tuple[float, float]]] | None = None,
    timeline: str = "time",
    clock: str | None = None,
) -> Path:
    """Export one or more `TimeWindow` records to a Rerun `.rrd` recording.

    Requires the optional `rerun-sdk` package (`pip install rerun-sdk`). Writes
    atomically via a temporary sibling file so a failed export never clobbers an
    existing `.rrd`.

    All exported windows (and optional `frames`/`scalars`) must agree on a single
    Rerun timeline type: either absolute timestamps (`"log_ns"`, `"utc_epoch"`)
    or relative durations (`"episode"`, `"header_stamp"`).

    Parameters:
        windows: A `TimeWindow` or iterable of `TimeWindow` instances.
        output_path: Destination `.rrd` file path.
        application_id: Rerun application identifier.
        recording_id: Optional Rerun recording identifier.
        frames: Optional mapping of entity path -> sequence of `(time_s, image)`
            pairs where `image` is encoded PNG/JPEG/WEBP/GIF `bytes`, a
            `PIL.Image.Image`, or a `numpy.ndarray`.
        scalars: Optional mapping of entity path -> sequence of `(time_s, value)`
            scalar samples.
        timeline: Rerun timeline name (default `"time"`).
        clock: Optional explicit clock domain for `frames`/`scalars` (must be
            compatible with `windows` if both are provided).

    Returns:
        `Path` to the written `.rrd` file.
    """
    out_path = _validate_local_output_path(output_path)

    try:
        import rerun as rr
    except ImportError as exc:
        raise ImportError(
            "rerun-sdk is required for Rerun export. "
            "Install it with: pip install rerun-sdk"
        ) from exc

    window_list, timeline_kind, prepared_frames, prepared_scalars = (
        _prepare_rerun_inputs(windows, frames, scalars, clock)
    )

    with _atomic_output_path(out_path, suffix=".tmp.rrd") as tmp_path:
        rec: Any = None
        try:
            rec = _open_rerun_recording(rr, application_id, recording_id)
            rec.save(str(tmp_path))

            for idx, window in enumerate(window_list):
                _log_rerun_window(rr, rec, idx, window, timeline, timeline_kind)

            for entity_path, ts_val, prepared_img in prepared_frames:
                _set_rerun_time(rec, timeline, ts_val, timeline_kind)
                _log_prepared_rerun_image(rr, rec, entity_path, prepared_img)

            for entity_path, ts_val, scalar_val in prepared_scalars:
                _set_rerun_time(rec, timeline, ts_val, timeline_kind)
                _log_rerun_scalar(rr, rec, entity_path, scalar_val)

            if hasattr(rec, "flush"):
                rec.flush()
            if hasattr(rec, "disconnect"):
                rec.disconnect()
            rec = None
        except BaseException:
            if rec is not None and hasattr(rec, "disconnect"):
                with contextlib.suppress(Exception):
                    rec.disconnect()
            raise

    return out_path
