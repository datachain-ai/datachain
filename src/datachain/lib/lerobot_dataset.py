"""Map-style PyTorch training view of LeRobot v3 episode rows."""

import io
import json
import logging
from bisect import bisect_right
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
from itertools import accumulate
from types import UnionType
from typing import TYPE_CHECKING, Any, Literal, Union, cast, get_args, get_origin

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from datachain.lib.lerobot import _as_int, _load_tasks

try:
    import torch
    from torch.utils.data import Dataset
except ImportError as exc:
    raise ImportError(
        "LeRobot training requires PyTorch: pip install 'datachain[torch]'"
    ) from exc

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from datachain.lib.dc.datachain import DataChain
    from datachain.lib.file import File, VideoFragment
    from datachain.lib.lerobot import LeRobotFrames, LeRobotSource

Features = dict[str, dict[str, Any]]
Stats = dict[str, dict[str, np.ndarray]]
_IDS = frozenset({"index", "episode_index", "task_index"})
_OPTIONAL_META_COLS = frozenset({"timestamp", "frame_index", "task_index"})
_EPISODE_CACHE_SIZE = 8
logger = logging.getLogger("datachain")


@dataclass
class LeRobotMetadata:
    """Dataset-level metadata attached to `LeRobotDataset.meta`."""

    features: Features
    fps: float
    tasks: dict[int, str]
    stats: Stats = field(default_factory=dict)

    @property
    def camera_keys(self) -> list[str]:
        return [
            k for k, f in self.features.items() if f.get("dtype") in ("image", "video")
        ]

    @property
    def stored_keys(self) -> set[str]:
        return {k for k, f in self.features.items() if f["dtype"] != "video"} - {
            "index",
            "episode_index",
            "task",
        }


@dataclass
class _Episode:
    uid: str
    index: int
    uri: str
    task: str | None
    frames: "LeRobotFrames"
    cameras: dict[str, "VideoFragment"]


def _numeric_dtype(dtype: Any) -> np.dtype | None:
    if dtype is None:
        return None
    try:
        np_dtype = np.dtype(dtype)
    except TypeError:  # LeRobot also declares image, video and string features.
        return None
    return np_dtype if np_dtype.kind in "biuf" else None


def _cast_numeric(key: str, array: pa.Array, dtype: np.dtype) -> np.ndarray:
    if array.null_count:
        raise ValueError(f"Expected numeric values without nulls for {key!r}")
    if dtype.kind == "b" and not pa.types.is_boolean(array.type):
        raw_vals = array.to_numpy(zero_copy_only=False)
        if raw_vals.dtype.kind not in "biuf" or not np.isin(raw_vals, (0, 1)).all():
            raise ValueError(f"Expected boolean values for {key!r}")
    check_overflow = (
        dtype.kind == "f"
        and pa.types.is_floating(array.type)
        and array.type.bit_width > dtype.itemsize * 8
    )
    raw_finite = (
        np.isfinite(array.to_numpy(zero_copy_only=False)) if check_overflow else None
    )
    try:
        casted = array.cast(pa.from_numpy_dtype(dtype), safe=True)
    except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError) as e:
        raise ValueError(f"Cannot cast frame feature {key!r} to {dtype}: {e}") from e
    values = casted.to_numpy(zero_copy_only=False).astype(dtype, copy=False)
    if raw_finite is not None and (raw_finite & ~np.isfinite(values)).any():
        raise ValueError(f"Overflow casting frame feature {key!r} to {dtype}")
    return values


def _columns(table: pa.Table, features: Features) -> dict[str, np.ndarray]:
    columns: dict[str, np.ndarray] = {}
    for key, column in zip(table.column_names, table.columns, strict=True):
        feature = features.get(key, {})
        array = column.chunk(0) if column.num_chunks == 1 else column.combine_chunks()
        shape: list[int] = []
        while True:
            if isinstance(array, pa.ExtensionArray):
                array = array.storage
                continue
            if not isinstance(
                array, (pa.ListArray, pa.LargeListArray, pa.FixedSizeListArray)
            ):
                break
            lengths = array.value_lengths().to_numpy(zero_copy_only=False)
            if (
                not len(lengths)
                or array.null_count
                or not (lengths == lengths[0]).all()
            ):
                raise ValueError(f"Null or ragged frame feature {key!r}")
            shape.append(int(lengths[0]))
            array = array.flatten()
        dtype = _numeric_dtype(feature.get("dtype"))
        if dtype is not None:
            values = _cast_numeric(key, array, dtype)
        else:
            if key in _OPTIONAL_META_COLS:
                valid_type = (
                    pa.types.is_floating(array.type) or pa.types.is_integer(array.type)
                    if key == "timestamp"
                    else pa.types.is_integer(array.type)
                )
                if array.null_count or shape not in ([], [1]) or not valid_type:
                    raise ValueError(f"Invalid metadata column {key!r}")
            values = array.to_numpy(zero_copy_only=False)
        declared = feature.get("shape", shape)
        is_image = feature.get("dtype") == "image"
        if not is_image and shape != declared and not (not shape and declared == [1]):
            raise ValueError(
                f"Unexpected shape {shape} for feature {key!r}, expected {declared}"
            )
        if not is_image:
            if key in _OPTIONAL_META_COLS and shape == [1]:
                shape = []
            elif key not in _OPTIONAL_META_COLS and not shape and declared == [1]:
                shape = [1]
        columns[key] = values.reshape(len(table), *shape)
    return columns


def _compatible(first: "LeRobotSource", source: "LeRobotSource") -> None:
    if source.fps != first.fps:
        raise ValueError(
            f"Incompatible fps in {source.uri!r}: {source.fps} (expected {first.fps})"
        )
    if source.features_json != first.features_json:
        sig = lambda s: {  # noqa: E731
            k: (f["dtype"], f.get("shape"), f.get("names"))
            for k, f in json.loads(s.features_json).items()
        }
        if sig(source) != sig(first):
            raise ValueError(f"Incompatible features in {source.uri!r}")


def _video_fields_map(source: "LeRobotSource") -> dict[str, str]:
    raw = source.video_fields_json
    if not raw:
        return {}
    mapping = json.loads(raw)
    return mapping if isinstance(mapping, dict) else {}


def _has_video_field(videos: Any, field_name: str) -> bool:
    model = videos if isinstance(videos, type) else type(videos)
    if hasattr(model, "model_fields"):
        return field_name in model.model_fields
    return hasattr(videos, field_name)


def _resolve_video_fields(
    videos: Any, source: "LeRobotSource", keys: list[str]
) -> dict[str, str]:
    model = videos if isinstance(videos, type) else type(videos)
    if hasattr(model, "_model_fields_by_aliases"):
        aliases = model._model_fields_by_aliases()
        if missing_cams := [k for k in keys if k not in aliases]:
            raise ValueError(f"Missing camera columns in videos: {missing_cams}")
        return {k: aliases[k][0] for k in keys}
    video_fields = _video_fields_map(source)
    if missing_cams := [
        k
        for k in keys
        if k not in video_fields or not _has_video_field(videos, video_fields[k])
    ]:
        raise ValueError(f"Missing camera field mapping for videos: {missing_cams}")
    return {k: video_fields[k] for k in keys}


def _schema_videos_type(chain: "DataChain") -> Any:
    schema_videos = chain.schema.get("videos")
    if get_origin(schema_videos) in (Union, UnionType):
        non_none = [t for t in get_args(schema_videos) if t is not type(None)]
        return non_none[0] if len(non_none) == 1 else None
    return None if schema_videos is type(None) else schema_videos


def _check_source_snapshot(
    sources: dict[str, "LeRobotSource"], source: "LeRobotSource"
) -> None:
    prev = sources.setdefault(source.uri, source)
    if prev is source:
        return
    for attr in ("tasks_file", "stats_file"):
        old, new = getattr(prev, attr), getattr(source, attr)
        if (old and old.get_hash()) != (new and new.get_hash()):
            raise ValueError(
                f"Conflicting snapshots of {source.uri!r}: different {attr}"
            )


def _extract_cameras(
    videos: Any,
    fields: dict[str, str],
    uid: str,
    missing: Literal["raise", "skip"],
) -> dict[str, "VideoFragment"] | None:
    cameras: dict[str, VideoFragment] = {}
    missing_cams: list[str] = []
    for k, field_name in fields.items():
        frag = None if videos is None else getattr(videos, field_name)
        if frag is None:
            missing_cams.append(k)
        else:
            cameras[k] = frag
    if missing_cams:
        if missing == "raise":
            cams = ", ".join(repr(c) for c in missing_cams)
            raise ValueError(
                f"Missing video for camera {cams} in episode {uid}; "
                "filter dc.func.array.length('issues') == 0 or pass missing='skip'"
            )
        return None
    return cameras


def _resolve_row_fields(
    videos: Any,
    schema_videos: Any,
    source: "LeRobotSource",
    keys: list[str],
    fields_cache: dict[tuple[str, str, type[Any]], dict[str, str]],
) -> dict[str, str]:
    video_target = videos if videos is not None else schema_videos
    model = video_target if isinstance(video_target, type) else type(video_target)
    if hasattr(model, "model_fields"):
        cache_key = (source.features_json, source.video_fields_json, model)
        if cache_key not in fields_cache:
            fields_cache[cache_key] = _resolve_video_fields(video_target, source, keys)
        return fields_cache[cache_key]
    return _resolve_video_fields(video_target, source, keys)


def _row_cameras(
    videos: Any,
    schema_videos: Any,
    has_videos: bool,
    source: "LeRobotSource",
    keys: list[str],
    uid: str,
    missing: Literal["raise", "skip"],
    fields_cache: dict[tuple[str, str, type[Any]], dict[str, str]],
) -> dict[str, "VideoFragment"] | None:
    if not keys:
        return {}
    if not has_videos:
        raise ValueError(f"Missing videos column for cameras {keys}")
    if videos is None and schema_videos is None:
        return _extract_cameras(None, dict.fromkeys(keys, ""), uid, missing)
    fields = _resolve_row_fields(videos, schema_videos, source, keys, fields_cache)
    return _extract_cameras(videos, fields, uid, missing)


def _check_episode_frames(
    frames: "LeRobotFrames | None", uid: str, missing: Literal["raise", "skip"]
) -> str | None:
    """Return skip reason if frames are invalid, or raise under missing='raise'."""
    if frames is not None:
        try:
            if frames.length > 0:
                return None
        except ValueError:
            pass
    if missing == "raise":
        if frames is None:
            reason = "Missing frames"
        elif frames.start is not None or frames.end is not None:
            reason = f"Empty or invalid frames [{frames.start}, {frames.end})"
        else:
            reason = (
                "Empty or invalid frames "
                f"[{frames.dataset_from_index}, {frames.dataset_to_index})"
            )
        raise ValueError(
            f"{reason} for episode {uid}; "
            "filter dc.func.array.length('issues') == 0 "
            "or pass missing='skip'"
        )
    return "missing_frames" if frames is None else "empty_frames"


def _read_episodes(
    chain: "DataChain",
    missing: Literal["raise", "skip"] = "raise",
) -> tuple[list[_Episode], dict[str, "LeRobotSource"], float, Features]:
    if missing not in ("raise", "skip"):
        raise ValueError(f"Invalid missing policy: {missing!r}")
    has_videos = "videos" in chain.schema
    cols = (
        ("uid", "episode_index", "task", "frames", "videos")
        if has_videos
        else ("uid", "episode_index", "task", "frames")
    )
    if missing_cols := {*cols, "source"} - chain.schema.keys():
        raise ValueError(
            f"to_pytorch_lerobot requires LeRobot episode columns: "
            f"{sorted(missing_cols)}"
        )

    schema_videos = _schema_videos_type(chain) if has_videos else None
    sources: dict[str, LeRobotSource] = {}
    episodes: list[_Episode] = []
    skipped: Counter[str] = Counter()
    first: LeRobotSource | None = None
    first_features: Features = {}
    features_cache: dict[str, tuple[Features, list[str]]] = {}
    fields_cache: dict[tuple[str, str, type[Any]], dict[str, str]] = {}

    with closing(chain.to_iter(*cols, "source")) as raw_rows:
        for row in raw_rows:
            if has_videos:
                uid, index, task, frames, videos, source = cast(
                    "tuple["
                    "str, Any, str | None, LeRobotFrames | None, Any, LeRobotSource"
                    "]",
                    row,
                )
            else:
                uid, index, task, frames, source = cast(
                    "tuple[str, Any, str | None, LeRobotFrames | None, LeRobotSource]",
                    row,
                )
                videos = None
            if (frame_err := _check_episode_frames(frames, uid, missing)) is not None:
                skipped[frame_err] += 1
                continue
            assert frames is not None

            cached = features_cache.get(source.features_json)
            if cached is None:
                parsed = json.loads(source.features_json)
                cached = (
                    parsed,
                    [k for k, f in parsed.items() if f["dtype"] == "video"],
                )
                features_cache[source.features_json] = cached
            row_features, keys = cached

            cameras = _row_cameras(
                videos,
                schema_videos,
                has_videos,
                source,
                keys,
                uid,
                missing,
                fields_cache,
            )
            if cameras is None:
                skipped["missing_video"] += 1
                continue

            if first is None:
                if not np.isfinite(source.fps) or source.fps <= 0:
                    raise ValueError(
                        f"Expected a positive finite fps, got {source.fps}"
                    )
                first = source
                first_features = row_features
            else:
                _compatible(first, source)
            _check_source_snapshot(sources, source)

            ep_idx = _as_int(index)
            if ep_idx is None:
                ep_idx = frames.episode_index
            if ep_idx is None:
                raise ValueError(f"Invalid episode_index {index!r} for episode {uid}")
            episodes.append(_Episode(uid, ep_idx, source.uri, task, frames, cameras))

    if skipped:
        logger.warning(
            "Skipped %d incomplete episodes: %s",
            sum(skipped.values()),
            dict(skipped),
        )
    if not episodes or first is None:
        raise ValueError("Cannot create a LeRobot dataset without complete episodes")
    return episodes, sources, first.fps, first_features


def _campaign_stats(sources: "Sequence[LeRobotSource]", features: Features) -> Stats:
    allowed = features.keys() - _IDS
    summaries: list[dict[str, dict[str, Any]]] = []
    for s in sources:
        raw = json.loads(s.stats_file.read()) if s.stats_file else {}
        if not isinstance(raw, dict):
            raise TypeError(f"Invalid meta/stats.json for {s.uri!r}")
        summary: dict[str, dict[str, Any]] = {}
        for k, v in raw.items():
            if k in allowed:
                if not isinstance(v, dict):
                    raise TypeError(f"Invalid stats entry {k!r} in {s.uri!r}")
                summary[k] = v
        summaries.append(summary)
    if not all(summaries) or any(s != summaries[0] for s in summaries[1:]):
        if len(sources) > 1 or any(summaries):
            logger.warning(
                "Campaign meta/stats.json differ or are missing across %d campaigns; "
                "meta.stats left empty",
                len(sources),
            )
        return {}
    return {
        key: {stat: np.asarray(val) for stat, val in entry.items()}
        for key, entry in summaries[0].items()
    }


def _window_offsets(
    deltas: dict[str, list[float]] | None,
    features: Features,
    fps: float,
    tolerance: float,
) -> dict[str, np.ndarray]:
    offsets: dict[str, np.ndarray] = {}
    for key, values in (deltas or {}).items():
        if key not in features:
            raise ValueError(f"Unknown delta_timestamps feature {key!r}")
        seconds = np.asarray(values, dtype=float)
        if seconds.ndim != 1 or not len(seconds):
            raise ValueError(
                f"delta_timestamps for {key!r} must be a non-empty 1D sequence"
            )
        if not np.isfinite(seconds).all():
            raise ValueError(f"delta_timestamps for {key!r} must be finite")
        steps = np.rint(seconds * fps)
        if not (np.abs(steps) < 2**53).all():
            raise ValueError(f"delta_timestamps for {key!r} exceed representable range")
        if not (np.abs(steps / fps - seconds) <= tolerance + 1e-9).all():
            raise ValueError(
                f"delta_timestamps for {key!r} exceed tolerance_s on the FPS grid"
            )
        offsets[key] = steps.astype(np.int64)
    return offsets


def _pixels(rgb: Any) -> torch.Tensor:
    return torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float().div_(255)


def _image(value: Any, key: str) -> torch.Tensor:
    from PIL import Image

    if not isinstance(value, dict) or value.get("bytes") is None:
        raise ValueError(f"Image feature {key!r} requires embedded bytes")
    with Image.open(io.BytesIO(value["bytes"])) as image:
        return _pixels(image.convert("RGB"))


def _bound_eps(bound: float, min_eps: float) -> float:
    f32 = np.float32(abs(bound))
    ulp = float(np.spacing(f32)) if np.isfinite(f32) else min_eps
    return max(min_eps, ulp)


class LeRobotDataset(Dataset):
    """Map-style PyTorch `Dataset` over LeRobot v3 episodes.

    Created by `DataChain.to_pytorch_lerobot()`.
    """

    def __init__(
        self,
        chain: "DataChain",
        deltas: dict[str, list[float]] | None = None,
        tolerance_s: float = 1e-4,
        transform: "Callable | None" = None,
        missing: Literal["raise", "skip"] = "raise",
    ) -> None:
        if missing not in ("raise", "skip"):
            raise ValueError(f"Invalid missing policy: {missing!r}")
        if not np.isfinite(tolerance_s) or tolerance_s < 0:
            raise ValueError("tolerance_s must be finite and non-negative")
        self.tolerance_s, self.transform = tolerance_s, transform
        self.episodes, sources, fps, features = _read_episodes(chain, missing=missing)
        self.offsets = _window_offsets(deltas, features, fps, tolerance_s)
        reserved = {"dc_uid", *(f"{key}_is_pad" for key in self.offsets)}
        if conflicts := reserved.intersection(features):
            raise ValueError(f"Reserved frame feature names: {sorted(conflicts)}")

        local = {
            uri: _load_tasks(s.tasks_file.read()) if s.tasks_file else {}
            for uri, s in sources.items()
        }
        names = {name for ts in local.values() for name in ts.values()}
        names.update(ep.task for ep in self.episodes if ep.task is not None)
        tasks = dict(enumerate(sorted(names)))
        self._task_names = np.array(list(tasks.values()), dtype=object)
        self.task_indices = {name: i for i, name in tasks.items()}
        self.local = {
            uri: {i: self.task_indices[t] for i, t in ts.items()}
            for uri, ts in local.items()
        }
        self.ends = list(accumulate(ep.frames.length for ep in self.episodes))

        file_sources = {ep.frames.file.source for ep in self.episodes}
        file_sources.update(
            frag.video.source for ep in self.episodes for frag in ep.cameras.values()
        )
        self._file_catalog = chain.session.catalog.copy(db=False)
        self._file_catalog.source_client_configs = {
            src: self._file_catalog.client_config_for(src) for src in file_sources
        }
        self._file_catalog.client_config = {}
        self._file_catalog.lance_storage_options = {}

        self.meta = LeRobotMetadata(
            features, fps, tasks, _campaign_stats(list(sources.values()), features)
        )
        self._wanted_cols = sorted(self.meta.stored_keys | _OPTIONAL_META_COLS)
        self._required_cols = self.meta.stored_keys - _OPTIONAL_META_COLS
        self._shard_cols: dict[str, list[str]] = {}
        self._cache: dict[int, dict[str, np.ndarray]] = {}

    def __getstate__(self) -> dict[str, Any]:
        return {**vars(self), "_cache": {}, "_shard_cols": {}}

    def __len__(self) -> int:
        return self.ends[-1]

    def _stream_file(self, file: "File") -> "File":
        if file._catalog is not self._file_catalog:
            file._set_stream(self._file_catalog, file._caching_enabled)
        return file

    def _read_episode_table(self, frames: "LeRobotFrames") -> pa.Table:
        self._stream_file(frames.file)
        file_hash = frames.file.get_hash()
        cols = self._shard_cols.get(file_hash, self._wanted_cols)
        try:
            return frames.to_arrow(columns=cols)
        except KeyError:
            with frames.file._open_read(block_size=0, cache=False) as stream:
                names = set(pq.ParquetFile(stream).schema_arrow.names)
            if missing := self._required_cols - names:
                raise ValueError(
                    f"Missing frame features {sorted(missing)} in {frames.file.path}"
                ) from None
            cols = [c for c in self._wanted_cols if c in names]
            self._shard_cols[file_hash] = cols
            return frames.to_arrow(columns=cols)

    def _load_episode(self, number: int) -> dict[str, np.ndarray]:
        if number in self._cache:
            cols = self._cache.pop(number)
            self._cache[number] = cols
            return cols

        ep = self.episodes[number]
        table = self._read_episode_table(ep.frames)
        cols = _columns(table, self.meta.features)
        n = len(table)
        frame = np.arange(n, dtype=np.int64)
        fi_dtype = (
            _numeric_dtype(self.meta.features.get("frame_index", {}).get("dtype"))
            or np.int64
        )
        cols.setdefault("frame_index", frame.astype(fi_dtype, copy=False))
        if "timestamp" in cols:
            times = cols["timestamp"].astype(float)
            expected = float(times[0]) + frame / self.meta.fps
            if (
                not np.isfinite(times).all()
                or (len(times) > 1 and not np.all(np.diff(times) > 0))
                or not (np.abs(times - expected) <= self.tolerance_s + 1e-6).all()
            ):
                raise ValueError(f"Frame timestamp exceeds tolerance_s in {ep.uid}")
        else:
            ts_dtype = (
                _numeric_dtype(self.meta.features.get("timestamp", {}).get("dtype"))
                or np.float64
            )
            cols["timestamp"] = (frame / self.meta.fps).astype(ts_dtype, copy=False)
        cols["index"] = frame + (self.ends[number] - n)
        cols["episode_index"] = np.full(n, ep.index, dtype=np.int64)
        local = self.local[ep.uri]
        if local and "task_index" in cols:
            ids, inverse = np.unique(cols["task_index"], return_inverse=True)
            try:
                cols["task_index"] = np.array([local[i] for i in ids], dtype=np.int64)[
                    inverse
                ]
            except KeyError as exc:
                raise ValueError(f"Unknown task_index {exc} in {ep.uid}") from exc
        elif ep.task is not None:
            if "task_index" in cols and len(np.unique(cols["task_index"])) > 1:
                raise ValueError(
                    f"Multiple task_index values without tasks.parquet in {ep.uid}"
                )
            cols["task_index"] = np.full(n, self.task_indices[ep.task], dtype=np.int64)
        else:
            raise ValueError(f"No task for episode {ep.uid}")
        cols["task"] = self._task_names[cols["task_index"]]

        if len(self._cache) >= _EPISODE_CACHE_SIZE:
            self._cache.pop(next(iter(self._cache)))
        self._cache[number] = cols
        return cols

    def _video(self, ep: _Episode, key: str, timestamps: np.ndarray) -> torch.Tensor:
        from datachain.lib.video import FRAME_INDEX_EPSILON, video_frames_at

        frag = ep.cameras[key]
        self._stream_file(frag.video)
        times = frag.start + timestamps.astype(float)
        tol = self.tolerance_s + 1e-6
        start_eps = _bound_eps(frag.start, FRAME_INDEX_EPSILON)
        end_eps = _bound_eps(frag.end, FRAME_INDEX_EPSILON)
        align_tol = tol + start_eps
        if np.any(
            (times < frag.start - tol)
            | (times >= frag.end if frag.end > frag.start else times > frag.end + tol)
        ):
            raise ValueError(f"Frame timestamp outside video fragment for {key!r}")
        targets = np.maximum(0.0, times + min(align_tol, 0.5 / self.meta.fps))
        if frag.end > frag.start:
            lo = max(0.0, float(frag.start))
            hi = float(frag.end) - end_eps - FRAME_INDEX_EPSILON
            if hi >= lo:
                targets = np.clip(targets, lo, hi)
        frames = video_frames_at(frag.video, targets.tolist())
        pts = np.asarray([p for p, _ in frames], dtype=float)
        if frag.end > frag.start and np.any(
            (pts < frag.start - start_eps) | (pts >= frag.end - end_eps)
        ):
            raise ValueError(f"Video timestamp outside fragment for {key!r}")
        if not (np.abs(times - pts) <= align_tol).all():
            raise ValueError(f"Video timestamp for {key!r} exceeds tolerance_s")
        return torch.stack([_pixels(rgb) for _, rgb in frames])

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if idx < 0:
            idx += len(self)
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        number = bisect_right(self.ends, idx)
        ep, cols = self.episodes[number], self._load_episode(number)
        times = cols["timestamp"]
        i = idx - self.ends[number] + len(times)
        item: dict[str, Any] = {"dc_uid": ep.uid}
        current = np.array([i])
        for key in (*cols, *ep.cameras):
            window = key in self.offsets
            indices = current
            if window:
                steps = self.offsets[key]
                indices = np.clip(i + steps, 0, len(times) - 1)
                item[key + "_is_pad"] = torch.from_numpy(indices != i + steps)
            if key in ep.cameras:
                value = self._video(ep, key, times[indices])
            elif self.meta.features.get(key, {}).get("dtype") == "image":
                value = torch.stack([_image(v, key) for v in cols[key][indices]])
            else:
                selected = cols[key][indices]
                value = (
                    torch.from_numpy(selected)
                    if selected.dtype.kind in "biuf"
                    else selected.tolist()
                )
            item[key] = value if window else value[0]
        return self.transform(item) if self.transform is not None else item
