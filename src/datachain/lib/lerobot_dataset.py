"""Map-style training view of LeRobot v3 episode rows."""

import io
import json
import logging
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate
from typing import TYPE_CHECKING, Any

import numpy as np

from datachain.lib.dc.lerobot import _identity, _load_tasks
from datachain.lib.lerobot_metadata import LeRobotMetadata, _columns, _precision
from datachain.lib.utils import normalize_col_names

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
    from datachain.lib.dc.lerobot import LeRobotFrames, LeRobotSource
    from datachain.lib.file import VideoFragment
    from datachain.lib.lerobot_metadata import Features

logger = logging.getLogger("datachain")
_OPTIONAL_META_COLS = frozenset({"timestamp", "frame_index", "task_index"})


@dataclass
class _Episode:
    uid: str
    index: int
    uri: str
    task: str | None
    frames: "LeRobotFrames"
    cameras: dict[str, "VideoFragment | None"]


def _signature(source: "LeRobotSource") -> dict:
    return {
        k: (f["dtype"], f.get("shape"), f.get("names"))
        for k, f in json.loads(source.features_json).items()
    }


def _compatible(first: "LeRobotSource", source: "LeRobotSource") -> None:
    if source.fps != first.fps:
        raise ValueError(
            f"Incompatible fps in {source.uri!r}: {source.fps} (expected {first.fps})"
        )
    if source.features_json != first.features_json:
        expected, actual = _signature(first), _signature(source)
        for key in expected.keys() | actual.keys():
            if expected.get(key) != actual.get(key):
                raise ValueError(
                    f"Incompatible features in {source.uri!r}: {key!r} is "
                    f"{actual.get(key)}, expected {expected.get(key)}"
                )


def _episode_rows(chain, sources):
    def register(source):
        previous = sources.setdefault(source.uri, source)
        if previous is source:
            return
        _compatible(previous, source)
        for field in ("tasks_file", "stats"):
            old, new = getattr(previous, field), getattr(source, field)
            if (old and (old.source, _identity(old))) != (
                new and (new.source, _identity(new))
            ):
                raise ValueError(
                    f"Conflicting snapshots of {source.uri!r}: different {field}"
                )

    cols = ("uid", "episode_index", "task", "frames", "videos")
    if missing := {*cols, "source"} - chain.schema.keys():
        raise ValueError(
            f"to_lerobot requires LeRobot episode columns: {sorted(missing)}"
        )
    if chain._query.attached:
        distinct = chain.distinct(
            "source.uri",
            "source.fps",
            "source.features_json",
            *(
                f"source.{field}.{attr}"
                for field in ("tasks_file", "stats")
                for attr in ("source", "path", "etag", "version", "size")
            ),
        )
        for (source,) in distinct.to_iter("source"):
            register(source)
        for *row, uri in chain.to_iter(*cols, "source.uri"):
            yield *row, sources[uri]
    else:
        for *row, source in chain.to_iter(*cols, "source"):
            register(source)
            yield *row, source


def _read_episodes(
    chain: "DataChain",
) -> tuple[list[_Episode], dict[str, "LeRobotSource"], float, "Features"]:
    sources: dict[str, LeRobotSource] = {}
    episodes: list[_Episode] = []
    skipped: Counter[str] = Counter()
    missing: Counter[str] = Counter()
    first = None
    for uid, index, task, frames, videos, source in _episode_rows(chain, sources):
        if first is None:
            first = source
            if not np.isfinite(first.fps) or first.fps <= 0:
                raise ValueError(f"Expected a positive finite fps, got {first.fps}")
            features = json.loads(first.features_json)
            keys = [k for k, f in features.items() if f["dtype"] == "video"]
            model = type(videos)
            if hasattr(model, "_model_fields_by_aliases"):
                aliases = model._model_fields_by_aliases()
                fields = {key: aliases[key][0] for key in keys}
            elif getattr(source, "video_fields", None) is not None:
                fields = source.video_fields
            else:  # Legacy snapshots predate the persisted alias mapping.
                fields = {
                    k: field for field, k in normalize_col_names(sorted(keys)).items()
                }
        _compatible(first, source)
        if frames is None or frames.end <= frames.start:
            skipped["frames=None" if frames is None else "end <= start"] += 1
            continue
        cameras = {k: getattr(videos, field) for k, field in fields.items()}
        missing.update(k for k, frag in cameras.items() if frag is None)
        episodes.append(_Episode(uid, index, source.uri, task, frames, cameras))
    if skipped or missing:
        logger.warning(
            "Skipped episodes: %s; episodes missing each camera: %s",
            dict(skipped),
            dict(missing),
        )
    if not episodes or first is None:
        raise ValueError("Cannot create a LeRobot dataset without frames")
    return episodes, sources, first.fps, features


def _window_offsets(
    deltas: dict[str, list[float]] | None,
    features: "Features",
    fps: float,
    tolerance: float,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    offsets = {}
    for key, values in (deltas or {}).items():
        if key not in features:
            raise ValueError(f"Unknown delta_timestamps feature {key!r}")
        seconds = np.asarray(values, dtype=float)
        steps = np.rint(seconds * fps)
        if not len(steps) or not (np.abs(steps / fps - seconds) <= tolerance).all():
            raise ValueError(
                f"delta_timestamps for {key!r} exceed tolerance_s on the FPS grid"
            )
        offsets[key] = steps.astype(np.int64), seconds
    return offsets


def _pixels(rgb):
    return torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float().div_(255)


def _image(value, key):
    from PIL import Image

    if not value or value.get("bytes") is None:
        raise ValueError(f"Image feature {key!r} requires embedded bytes")
    with Image.open(io.BytesIO(value["bytes"])) as image:
        return _pixels(image.convert("RGB"))


class LeRobotDataset(Dataset):
    """Map-style PyTorch `Dataset` over LeRobot v3 episodes.

    Created by `DataChain.to_lerobot()`. Missing cameras return zero tensors
    with `<key>_is_missing=True`.
    """

    def __init__(
        self,
        chain: "DataChain",
        deltas: dict[str, list[float]] | None,
        stats: str,
        tolerance_s: float,
        transform: "Callable | None",
        video_backend: str | None,
    ) -> None:
        if stats not in ("recompute", "source", "merge"):
            raise ValueError(f"Unknown stats mode {stats!r}")
        if video_backend not in (None, "pyav"):
            raise ValueError(
                f"Unsupported video_backend {video_backend!r}; expected 'pyav'"
            )
        if not np.isfinite(tolerance_s) or tolerance_s < 0:
            raise ValueError("tolerance_s must be finite and non-negative")
        self.tolerance_s, self.transform = tolerance_s, transform
        self.episodes, sources, fps, features = _read_episodes(chain)
        self.offsets = _window_offsets(deltas, features, fps, tolerance_s)
        reserved = {"dc_uid", *(f"{key}_is_pad" for key in self.offsets)}
        reserved.update(f"{key}_is_missing" for key in self.episodes[0].cameras)
        if conflicts := reserved.intersection(features):
            raise ValueError(f"Reserved frame feature names: {sorted(conflicts)}")
        local = {
            uri: _load_tasks(s.tasks_file.read()) if s.tasks_file else {}
            for uri, s in sources.items()
        }
        names = {name for tasks in local.values() for name in tasks.values()}
        names.update(ep.task for ep in self.episodes if ep.task is not None)
        tasks = dict(enumerate(sorted(names)))
        self._task_names = np.array(list(tasks.values()), dtype=object)
        self.task_indices = {name: i for i, name in tasks.items()}
        self.local = {
            uri: {i: self.task_indices[t] for i, t in ts.items()}
            for uri, ts in local.items()
        }
        for ep in self.episodes:
            if ep.task is None and not self.local[ep.uri]:
                raise ValueError(f"No task for episode {ep.uid}")
        self.ends = list(
            accumulate(ep.frames.end - ep.frames.start for ep in self.episodes)
        )
        self._file_catalog = chain.session.catalog.copy(db=False)
        self._bind()
        self.meta = LeRobotMetadata(features, fps, tasks)
        shard_columns = self.meta.read_stats(
            stats, sources.values(), self.episodes, tolerance_s
        )
        stored = self.meta.stored_keys
        self._projections = {
            file_hash: sorted(stored | (_OPTIONAL_META_COLS & available))
            for file_hash, available in shard_columns.items()
        }
        self._projection = sorted(stored | _OPTIONAL_META_COLS)

    def _bind(self):
        files = {}

        def bind(file):
            key = file.get_hash()
            if key not in files:
                file._set_stream(self._file_catalog, file._caching_enabled)
                files[key] = file
            return files[key]

        for ep in self.episodes:
            ep.frames.file = bind(ep.frames.file)
            for frag in ep.cameras.values():
                if frag:
                    frag.video = bind(frag.video)
        sources = {file.source for file in files.values()}
        self._file_catalog.source_client_configs = {
            source: self._file_catalog.client_config_for(source) for source in sources
        }
        self._file_catalog.client_config = {}
        self._load = lru_cache(maxsize=8)(self._load_episode)

    def __getstate__(self):
        return {k: v for k, v in vars(self).items() if k != "_load"}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._bind()

    def __len__(self) -> int:
        return self.ends[-1]

    def _load_episode(self, number: int) -> dict[str, np.ndarray]:
        ep = self.episodes[number]
        columns = self._projections.get(ep.frames.file.get_hash(), self._projection)
        table = ep.frames.to_arrow(columns=columns)
        cols = _columns(table, self.meta.features)
        n = len(table)
        frame = np.arange(n)
        cols.setdefault("frame_index", frame)
        if "timestamp" not in cols:
            cols["timestamp"] = frame / self.meta.fps
        cols["index"] = frame + (self.ends[number] - n)
        cols["episode_index"] = np.full(n, ep.index)
        local = self.local[ep.uri]
        if local and "task_index" in cols:
            ids, inverse = np.unique(cols["task_index"], return_inverse=True)
            try:
                cols["task_index"] = np.array([local[i] for i in ids])[inverse]
            except KeyError as exc:
                raise ValueError(f"Unknown task_index {exc} in {ep.uid}") from exc
        elif ep.task is not None:
            cols["task_index"] = np.full(n, self.task_indices[ep.task])
        else:
            raise ValueError(f"No task for episode {ep.uid}")
        cols["task"] = self._task_names[cols["task_index"]]
        return cols

    def _video(self, ep: _Episode, key: str, timestamps: np.ndarray) -> torch.Tensor:
        from datachain.lib.video import video_frames_at

        frag = ep.cameras[key]
        if frag is None:
            feature = self.meta.features[key]
            shape = feature["shape"]
            axes = feature.get("names") or []
            if "height" in axes and "width" in axes:
                h, w = axes.index("height"), axes.index("width")
                channel = next(i for i in range(3) if i not in (h, w))
                return torch.zeros(len(timestamps), shape[channel], shape[h], shape[w])
            height, width, channels = shape
            return torch.zeros(len(timestamps), channels, height, width)
        times = frag.start + timestamps.astype(float)
        if np.any((times < frag.start) | (times >= frag.end)):
            raise ValueError(f"Frame timestamp outside video fragment for {key!r}")
        tol = self.tolerance_s + _precision(timestamps) + np.spacing(times)
        targets = times + np.minimum(tol, 0.5 / self.meta.fps)
        frames = video_frames_at(frag.video, targets.tolist())
        if not (np.abs(times - [pts for pts, _ in frames]) <= tol).all():
            raise ValueError(f"Video timestamp for {key!r} exceeds tolerance_s")
        return torch.stack([_pixels(rgb) for _, rgb in frames])

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if idx < 0:
            idx += len(self)
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        number = bisect_right(self.ends, idx)
        ep, cols = self.episodes[number], self._load(number)
        times = cols["timestamp"]
        i = idx - self.ends[number] + len(times)
        item: dict[str, Any] = {"dc_uid": ep.uid}
        current = np.array([i])
        for key in (*cols, *ep.cameras):
            window = key in self.offsets
            indices = current
            if window:
                steps, seconds = self.offsets[key]
                indices = np.clip(i + steps, 0, len(times) - 1)
                pad = indices != i + steps
                tol = (
                    self.tolerance_s + _precision(times[i]) + _precision(times[indices])
                )
                error = np.abs(times[indices].astype(float) - float(times[i]) - seconds)
                if not (pad | (error <= tol)).all():
                    raise ValueError(f"Frame timestamp for {key!r} exceeds tolerance_s")
                item[key + "_is_pad"] = torch.from_numpy(pad)
            if key in ep.cameras:
                value = self._video(ep, key, times[indices])
                item[key + "_is_missing"] = ep.cameras[key] is None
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
