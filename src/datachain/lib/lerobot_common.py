import json
import logging
from collections import Counter
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from types import UnionType
from typing import TYPE_CHECKING, Any, Literal, Union, cast, get_args, get_origin

import numpy as np
import pyarrow as pa

from datachain.lib.lerobot import _as_int, _load_tasks

if TYPE_CHECKING:
    from datachain.lib.dc.datachain import DataChain
    from datachain.lib.file import VideoFragment
    from datachain.lib.lerobot import LeRobotFrames, LeRobotSource

Features = dict[str, dict[str, Any]]
Stats = dict[str, dict[str, np.ndarray]]
_IDS = frozenset({"index", "episode_index", "task_index"})
_OPTIONAL_META_COLS = frozenset({"timestamp", "frame_index", "task_index"})
_STAT_FIELDS = ("mean", "std", "min", "max")
_MERGE_FIELDS = frozenset({"count", *_STAT_FIELDS})
logger = logging.getLogger("datachain")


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


def _default_meta(
    key: str, frame: np.ndarray, features: Features, fps: float
) -> np.ndarray:
    dtype = _numeric_dtype(features.get(key, {}).get("dtype"))
    if key == "frame_index":
        return frame.astype(dtype or np.int64, copy=False)
    return (frame / fps).astype(dtype or np.float64, copy=False)


def _numeric_keys(features: Features) -> set[str]:
    return {
        k
        for k, f in features.items()
        if k not in _IDS and _numeric_dtype(f["dtype"]) is not None
    }


def _required_frame_cols(features: Features) -> set[str]:
    return {
        k
        for k, f in features.items()
        if f["dtype"] != "video"
        and k not in _IDS
        and k not in _OPTIONAL_META_COLS
        and k != "task"
    }


def _fps_grid_violations(
    times: np.ndarray, fps: float, tolerance_s: float = 1e-4
) -> np.ndarray:
    """Return indices of timestamps that deviate from the uniform FPS grid."""
    raw = np.asarray(times)
    t = raw.astype(float, copy=False)
    if t.size == 0:
        return np.empty(0, dtype=np.int64)
    expected = float(t[0]) + np.arange(len(t), dtype=np.int64) / fps
    finite = np.isfinite(t)
    tol = tolerance_s + 1e-6
    with np.errstate(over="ignore"):
        is_f32 = raw.dtype == np.float32 or (
            finite.any() and np.array_equal(np.float32(t[finite]), t[finite])
        )
        if is_f32:
            lo = np.float32(expected - tol).astype(float)
            hi = np.float32(expected + tol).astype(float)
            bad = ~finite | ~((t >= lo) & (t <= hi))
        else:
            bad = ~finite | (np.abs(t - expected) > tol)
    return np.flatnonzero(bad)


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


def _declared_video_keys(source: "LeRobotSource") -> list[str]:
    if source.features_json:
        features = json.loads(source.features_json)
        if isinstance(features, dict):
            keys = [
                k
                for k, f in features.items()
                if isinstance(f, dict) and f.get("dtype") == "video"
            ]
            if keys:
                return keys
    return list(_video_fields_map(source))


def _match_video_fields(
    videos: Any, source: "LeRobotSource", keys: Sequence[str]
) -> tuple[dict[str, str], bool]:
    model = videos if isinstance(videos, type) else type(videos)
    if hasattr(model, "_model_fields_by_aliases"):
        aliases = model._model_fields_by_aliases()
        return {k: aliases[k][0] for k in keys if k in aliases}, True
    video_fields = _video_fields_map(source)
    return {
        k: video_fields[k]
        for k in keys
        if k in video_fields and _has_video_field(videos, video_fields[k])
    }, False


def _resolve_video_fields(
    videos: Any, source: "LeRobotSource", keys: list[str]
) -> dict[str, str]:
    fields, by_alias = _match_video_fields(videos, source, keys)
    if missing_cams := [k for k in keys if k not in fields]:
        msg = (
            "Missing camera columns in videos"
            if by_alias
            else "Missing camera field mapping for videos"
        )
        raise ValueError(f"{msg}: {missing_cams}")
    return fields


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
    if (
        prev.total_episodes is not None
        and source.total_episodes is not None
        and prev.total_episodes != source.total_episodes
    ):
        raise ValueError(
            f"Conflicting snapshots of {source.uri!r}: different total_episodes"
        )
    for attr in ("tasks_file", "stats_file", "episodes_stats_file", "modality_file"):
        old, new = getattr(prev, attr), getattr(source, attr)
        if (old and old.get_hash()) != (new and new.get_hash()):
            raise ValueError(
                f"Conflicting snapshots of {source.uri!r}: different {attr}"
            )
    if prev.total_episodes is None and source.total_episodes is not None:
        sources[source.uri] = source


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
    fields = (
        dict.fromkeys(keys, "")
        if videos is None and schema_videos is None
        else _resolve_row_fields(videos, schema_videos, source, keys, fields_cache)
    )
    return _extract_cameras(videos, fields, uid, missing)


def _check_episode_frames(
    frames: "LeRobotFrames | None", uid: str, missing: Literal["raise", "skip"]
) -> str | None:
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


@dataclass
class _EpisodeSelection:
    episodes: list[_Episode]
    sources: dict[str, "LeRobotSource"]
    fps: float
    features: Features
    source_uris: set[str]
    skipped_uids: list[str]


def _read_episodes(
    chain: "DataChain",
    missing: Literal["raise", "skip"] = "raise",
) -> _EpisodeSelection:
    if missing not in ("raise", "skip"):
        raise ValueError(f"Invalid missing policy: {missing!r}")
    has_videos = "videos" in chain.schema
    cols = (
        ("uid", "episode_index", "task", "frames", "videos")
        if has_videos
        else ("uid", "episode_index", "task", "frames")
    )
    if missing_cols := {*cols, "source"} - chain.schema.keys():
        raise ValueError(f"Expected LeRobot episode columns: {sorted(missing_cols)}")

    schema_videos = _schema_videos_type(chain) if has_videos else None
    sources: dict[str, LeRobotSource] = {}
    episodes: list[_Episode] = []
    source_uris: set[str] = set()
    skipped_uids: list[str] = []
    skipped: Counter[str] = Counter()
    first: LeRobotSource | None = None
    first_features: Features = {}
    features_cache: dict[str, tuple[Features, list[str]]] = {}
    fields_cache: dict[tuple[str, str, type[Any]], dict[str, str]] = {}

    with closing(chain.to_iter(*cols, "source")) as raw_rows:
        row: tuple[Any, ...]
        for row in raw_rows:
            if not has_videos:
                row = (*row[:4], None, row[4])
            uid, index, task, frames, videos, source = cast(
                "tuple[str, Any, str | None, LeRobotFrames | None, Any, LeRobotSource]",
                row,
            )
            source_uris.add(source.uri)
            if (frame_err := _check_episode_frames(frames, uid, missing)) is not None:
                skipped_uids.append(uid)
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
                skipped_uids.append(uid)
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
    return _EpisodeSelection(
        episodes, sources, first.fps, first_features, source_uris, skipped_uids
    )


def _merge_stats(total: Stats, group: dict[str, dict], repeat: int = 1) -> set[str]:
    extras: set[str] = set()
    for key, entry in group.items():
        extras.update(entry.keys() - _MERGE_FIELDS)
        if not _MERGE_FIELDS.issubset(entry):
            raise ValueError(f"Incomplete stats for {key!r}")
        count = np.asarray(entry["count"])
        if count.shape not in ((), (1,)) or count.dtype.kind not in "iu":
            raise ValueError(f"Invalid stats count for {key!r}")
        n = int(count.item()) * repeat
        if n < 0:
            raise ValueError(f"Negative stats count for {key!r}")
        if n == 0:
            continue
        arrays = [np.asarray(entry[f]) for f in _STAT_FIELDS]
        if any(a.dtype.kind not in "biuf" for a in arrays):
            raise ValueError(f"Expected numeric stats for {key!r}")
        mean, std = (a.astype(np.float64, copy=False) for a in arrays[:2])
        lo, hi = arrays[2:]
        if not mean.shape == std.shape == lo.shape == hi.shape:
            raise ValueError(f"Incompatible stats shapes for {key!r}")
        if not all(np.isfinite(a).all() for a in arrays):
            raise ValueError(f"Non-finite stats for {key!r}")
        if (std < 0).any() or (lo > hi).any():
            raise ValueError(f"Invalid stats for {key!r}")
        if key in total:
            old = total[key]
            if old["mean"].shape != mean.shape:
                raise ValueError(f"Incompatible stats shapes for {key!r}")
            m = int(old["count"].item())
            old_weight, weight = m / (m + n), n / (m + n)
            delta = mean - old["mean"]
            variance = (
                old_weight * old["std"] ** 2
                + weight * std**2
                + old_weight * weight * delta**2
            )
            std = np.sqrt(np.maximum(variance, 0))
            mean = old["mean"] + weight * delta
            lo, hi = np.minimum(old["min"], lo), np.maximum(old["max"], hi)
            n += m
        if n > np.iinfo(np.int64).max:
            raise ValueError(f"Stats count exceeds int64 for {key!r}")
        total[key] = {
            "count": np.array([n], dtype=np.int64),
            "mean": mean,
            "std": std,
            "min": lo,
            "max": hi,
        }
    return extras


def _frame_task_names(
    ep: _Episode, ids: np.ndarray, mapping: dict[int, str]
) -> set[str]:
    try:
        return {mapping[int(i)] for i in np.unique(ids)}
    except KeyError as exc:
        raise ValueError(f"Unknown task_index {exc} in {ep.uid}") from exc


def _task_vocabulary(
    episodes: list[_Episode],
    sources: dict[str, "LeRobotSource"],
    *,
    retained_only: bool = False,
    source_tasks: dict[str, dict[int, str]] | None = None,
) -> tuple[dict[int, str], dict[str, int], dict[str, dict[int, int]]]:
    local = (
        source_tasks
        if source_tasks is not None
        else {
            uri: _load_tasks(s.tasks_file.read(), s.tasks_file.path)
            if s.tasks_file
            else {}
            for uri, s in sources.items()
        }
    )
    if retained_only:
        names: set[str] = set()
        for ep in episodes:
            mapping = local[ep.uri]
            frame_names: set[str] | None = None
            if mapping:
                try:
                    table = ep.frames.to_arrow(columns=["task_index"])
                except KeyError:
                    table = None
                if table is not None:
                    ids = _columns(table, {})["task_index"]
                    frame_names = _frame_task_names(ep, ids, mapping)
            if frame_names is not None:
                if ep.task and ep.task not in mapping.values():
                    names.add(ep.task)
                else:
                    names.update(frame_names)
            elif ep.task is not None:
                names.add(ep.task)
    else:
        names = {ep.task for ep in episodes if ep.task is not None}
        names.update(t for ts in local.values() for t in ts.values())
    tasks = dict(enumerate(sorted(names)))
    indices = {name: i for i, name in tasks.items()}
    remap = {
        uri: {i: indices[t] for i, t in ts.items() if t in indices}
        for uri, ts in local.items()
    }
    return tasks, indices, remap


def _task_ids(
    ep: _Episode,
    ids: np.ndarray | None,
    n: int,
    indices: dict[str, int],
    local: dict[int, int],
    source_tasks: dict[int, str] | None = None,
) -> np.ndarray:
    if (local or source_tasks) and ids is not None:
        unique_ids, inverse = np.unique(ids, return_inverse=True)
        if source_tasks:
            _frame_task_names(ep, unique_ids, source_tasks)
            if ep.task and ep.task not in source_tasks.values():
                return np.full(n, indices[ep.task], dtype=np.int64)
        try:
            return np.array([local[int(i)] for i in unique_ids], dtype=np.int64)[
                inverse
            ]
        except KeyError as exc:
            raise ValueError(f"Unknown task_index {exc} in {ep.uid}") from exc
    elif ep.task is not None:
        if ids is not None and len(np.unique(ids)) > 1:
            raise ValueError(
                f"Multiple task_index values without tasks.parquet in {ep.uid}"
            )
        return np.full(n, indices[ep.task], dtype=np.int64)
    else:
        raise ValueError(f"No task for episode {ep.uid}")


def _accumulate_numeric_stats(total: Stats, values: dict[str, np.ndarray]) -> None:
    group = {}
    for key, arr in values.items():
        if key in _OPTIONAL_META_COLS:
            arr = arr.reshape(-1, 1)
        group[key] = {
            "count": len(arr),
            "mean": arr.mean(axis=0, dtype=np.float64),
            "std": arr.std(axis=0, dtype=np.float64),
            "min": arr.min(axis=0),
            "max": arr.max(axis=0),
        }
    _merge_stats(total, group)
