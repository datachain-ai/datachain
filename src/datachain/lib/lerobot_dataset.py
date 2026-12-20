"""Map-style PyTorch training view of LeRobot episode rows."""

import io
import json
import logging
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import accumulate
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from datachain.lib.lerobot import _json_objects
from datachain.lib.lerobot_common import (
    _IDS,
    _MERGE_FIELDS,
    _OPTIONAL_META_COLS,
    Features,
    Stats,
    _accumulate_numeric_stats,
    _columns,
    _default_meta,
    _Episode,
    _merge_stats,
    _numeric_keys,
    _read_episodes,
    _task_ids,
    _task_vocabulary,
)

try:
    import torch
    from torch.utils.data import Dataset
except ImportError as exc:
    raise ImportError(
        "LeRobot training requires PyTorch: pip install 'datachain[torch]'"
    ) from exc

if TYPE_CHECKING:
    from collections.abc import Callable

    from datachain.lib.dc.datachain import DataChain
    from datachain.lib.file import File
    from datachain.lib.lerobot import LeRobotFrames, LeRobotSource

_STATS_ADVICE = (
    "Use compute_stats=True for numeric frame features only "
    "(excluding image/video pixels)."
)
_EPISODE_CACHE_SIZE = 8
logger = logging.getLogger("datachain")


def _warn_stats(msg: str, *args: Any) -> None:
    logger.warning("%s %s", msg % args, _STATS_ADVICE)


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


def _summary(raw: Any, allowed: set[str], path: str) -> dict[str, dict]:
    if not isinstance(raw, dict):
        raise TypeError(f"Invalid {path}: expected a stats object")
    result = {}
    for key in allowed.intersection(raw):
        entry = raw[key]
        if not isinstance(entry, dict):
            raise TypeError(f"Invalid stats entry {key!r} in {path}")
        result[key] = entry
    return result


def _episode_stats(
    file: "File", retained: Counter[int], allowed: set[str]
) -> Stats | None:
    total: Stats = {}
    keys = None
    seen: set[int] = set()
    extras: set[str] = set()
    with file.open() as stream:
        for row in _json_objects(stream, file.path):
            idx = row.get("episode_index")
            if type(idx) is not int or idx < 0:
                raise ValueError(f"Invalid episode_index in {file.path}")
            if idx not in retained:
                continue
            if idx in seen:
                raise ValueError(f"Duplicate episode_index in {file.path}")
            seen.add(idx)
            group = _summary(row.get("stats"), allowed, file.path)
            if keys is not None and group.keys() != keys:
                raise ValueError(f"Inconsistent episode stats features in {file.path}")
            keys = group.keys()
            extras |= _merge_stats(total, group, repeat=retained[idx])
    if missing := retained.keys() - seen:
        logger.warning(
            "%s is missing stats for %d retained episode(s)", file.path, len(missing)
        )
        return None
    if extras:
        logger.warning(
            "Dropped non-mergeable stats fields in %s: %s", file.path, sorted(extras)
        )
    if not total:
        _warn_stats("No matching feature stats in %s.", file.path)
    return total


def _source_stats(
    source: "LeRobotSource", counts: Counter[int], allowed: set[str]
) -> dict[str, dict]:
    if source.episodes_stats_file is not None:
        try:
            stats = _episode_stats(source.episodes_stats_file, counts, allowed)
        except (TypeError, ValueError, OverflowError) as exc:
            _warn_stats("Invalid episode stats in %s: %s.", source.uri, exc)
        else:
            if stats is not None:
                return stats
    if len(counts) != source.total_episodes or any(n != 1 for n in counts.values()):
        _warn_stats(
            "Cannot verify full campaign coverage for %s. Skipping potentially stale "
            "meta/stats.json.",
            source.uri,
        )
        return {}
    if source.stats_file is None:
        _warn_stats("Missing campaign stats for %s.", source.uri)
        return {}
    summary = _summary(
        json.loads(source.stats_file.read()), allowed, source.stats_file.path
    )
    if not summary:
        _warn_stats("No matching feature stats in %s.", source.stats_file.path)
    return summary


def _campaign_stats(
    sources: dict[str, "LeRobotSource"], episodes: list[_Episode], features: Features
) -> Stats:
    allowed = features.keys() - _IDS
    retained: dict[str, Counter[int]] = defaultdict(Counter)
    for ep in episodes:
        retained[ep.uri][ep.index] += 1

    summaries: list[dict[str, dict]] = []
    for uri, source in sources.items():
        counts = retained[uri]
        summary = _source_stats(source, counts, allowed)
        if not summary:
            return {}
        summaries.append(summary)

    first = summaries[0]
    if len(summaries) == 1 or (
        all(
            all(not _MERGE_FIELDS.issubset(entry) for entry in summary.values())
            for summary in summaries
        )
        and all(summary == first for summary in summaries[1:])
    ):
        return {
            key: {k: np.asarray(v) for k, v in entry.items()}
            for key, entry in first.items()
        }

    common = {
        key
        for key in set.intersection(*map(set, summaries))
        if all(_MERGE_FIELDS.issubset(summary[key]) for summary in summaries)
    }
    if dropped := set.union(*map(set, summaries)) - common:
        _warn_stats(
            "Dropped missing or incomplete campaign stats for %s.", sorted(dropped)
        )
    total: Stats = {}
    extras: set[str] = set()
    try:
        for summary in summaries:
            group = {k: summary[k] for k in common}
            extras |= _merge_stats(total, group)
    except (TypeError, ValueError, OverflowError) as exc:
        _warn_stats("Cannot merge campaign stats: %s.", exc)
        return {}
    if extras:
        logger.warning(
            "Dropped non-mergeable campaign stats fields: %s", sorted(extras)
        )
    return total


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
    """Map-style PyTorch `Dataset` over LeRobot episodes.

    Created by `DataChain.to_pytorch_lerobot()`.
    """

    def __init__(
        self,
        chain: "DataChain",
        deltas: dict[str, list[float]] | None = None,
        tolerance_s: float = 1e-4,
        transform: "Callable | None" = None,
        missing: Literal["raise", "skip"] = "raise",
        compute_stats: bool = False,
    ) -> None:
        if not np.isfinite(tolerance_s) or tolerance_s < 0:
            raise ValueError("tolerance_s must be finite and non-negative")
        self.tolerance_s, self.transform = tolerance_s, transform
        selection = _read_episodes(chain, missing=missing)
        self.episodes = selection.episodes
        sources, fps, features = selection.sources, selection.fps, selection.features
        self.offsets = _window_offsets(deltas, features, fps, tolerance_s)
        reserved = {"dc_uid", *(f"{key}_is_pad" for key in self.offsets)}
        if conflicts := reserved.intersection(features):
            raise ValueError(f"Reserved frame feature names: {sorted(conflicts)}")

        tasks, self.task_indices, self.local = _task_vocabulary(self.episodes, sources)
        self._task_names = np.array(list(tasks.values()), dtype=object)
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

        self.meta = LeRobotMetadata(features, fps, tasks)
        self._wanted_cols = sorted(self.meta.stored_keys | _OPTIONAL_META_COLS)
        self._required_cols = self.meta.stored_keys - _OPTIONAL_META_COLS
        self._shard_cols: dict[str, set[str]] = {}
        self._cache: dict[int, dict[str, np.ndarray]] = {}

        self.meta.stats = (
            self._compute_stats()
            if compute_stats
            else _campaign_stats(sources, self.episodes, features)
        )

    def _default_meta(self, key: str, n: int) -> np.ndarray:
        return _default_meta(
            key, np.arange(n, dtype=np.int64), self.meta.features, self.meta.fps
        )

    def _compute_stats(self) -> Stats:
        numeric = _numeric_keys(self.meta.features)
        total: Stats = {}
        if not numeric:
            return total
        columns = sorted(numeric)
        for ep in self.episodes:
            table = self._read_episode_table(ep.frames, columns)
            values = _columns(table, self.meta.features)
            for key in (numeric & {"frame_index", "timestamp"}) - values.keys():
                values[key] = self._default_meta(key, len(table))
            _accumulate_numeric_stats(total, values)
        return total

    def __getstate__(self) -> dict[str, Any]:
        return {**vars(self), "_cache": {}, "_shard_cols": {}}

    def __len__(self) -> int:
        return self.ends[-1]

    def _stream_file(self, file: "File") -> "File":
        if file._catalog is not self._file_catalog:
            file._set_stream(self._file_catalog, file._caching_enabled)
        return file

    def _read_episode_table(
        self, frames: "LeRobotFrames", columns: list[str] | None = None
    ) -> pa.Table:
        self._stream_file(frames.file)
        file_hash = frames.file.get_hash()
        wanted = self._wanted_cols if columns is None else columns
        names = self._shard_cols.get(file_hash)
        cols = wanted if names is None else [k for k in wanted if k in names]
        try:
            return frames.to_arrow(columns=cols)
        except KeyError:
            with frames.file._open_read(block_size=0, cache=False) as stream:
                names = set(pq.ParquetFile(stream).schema_arrow.names)
            if missing := self._required_cols - names:
                raise ValueError(
                    f"Missing frame features {sorted(missing)} in {frames.file.path}"
                ) from None
            self._shard_cols[file_hash] = names
            cols = [k for k in wanted if k in names]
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
        if "frame_index" not in cols:
            cols["frame_index"] = self._default_meta("frame_index", n)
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
            cols["timestamp"] = self._default_meta("timestamp", n)
        cols["index"] = frame + (self.ends[number] - n)
        cols["episode_index"] = np.full(n, ep.index, dtype=np.int64)
        cols["task_index"] = _task_ids(
            ep, cols.get("task_index"), n, self.task_indices, self.local[ep.uri]
        )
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
