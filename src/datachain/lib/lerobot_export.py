"""Write LeRobot v3 datasets from episode chains."""

import json
import logging
import os
import shutil
import subprocess
from collections import Counter
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel

from datachain.lib.data_model import unwrap_optional
from datachain.lib.lerobot import _load_tasks
from datachain.lib.lerobot_common import (
    _IDS,
    Features,
    _accumulate_numeric_stats,
    _columns,
    _default_meta,
    _Episode,
    _fps_grid_violations,
    _merge_stats,
    _numeric_keys,
    _read_episodes,
    _required_frame_cols,
    _task_ids,
    _task_vocabulary,
)

if TYPE_CHECKING:
    from datachain.lib.dc.datachain import DataChain
    from datachain.lib.file import VideoFragment
    from datachain.lib.lerobot import LeRobotSource
    from datachain.lib.lerobot_common import Stats

logger = logging.getLogger("datachain")

_DEFAULT_DATA_FILES_SIZE_IN_MB = 100
_DEFAULT_VIDEO_FILES_SIZE_IN_MB = 500
_IMAGENET_MEAN = [[[0.485]], [[0.456]], [[0.406]]]
_IMAGENET_STD = [[[0.229]], [[0.224]], [[0.225]]]


def _path_templates(num_episodes: int, chunks_size: int) -> tuple[str, str]:
    max_chunk = max(0, num_episodes - 1) // chunks_size
    chunk_width = max(3, len(str(max_chunk)))
    file_width = max(3, len(str(chunks_size - 1)))
    data_tpl = (
        f"data/chunk-{{chunk_index:0{chunk_width}d}}"
        f"/file-{{file_index:0{file_width}d}}.parquet"
    )
    video_tpl = (
        f"videos/{{video_key}}/chunk-{{chunk_index:0{chunk_width}d}}"
        f"/file-{{file_index:0{file_width}d}}.mp4"
    )
    return data_tpl, video_tpl


def _validate_uid(uid: Any, *, source: str) -> str:
    if uid is None:
        raise ValueError(f"{source} contains a null 'uid' value")
    if not isinstance(uid, str):
        raise ValueError(  # noqa: TRY004
            f"{source} contains a non-string 'uid' value: {uid!r} "
            f"(expected str, got {type(uid).__name__})"
        )
    return uid


def _parquet(path: Path, table: pa.Table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def _last_playable_pts(container, stream, origin: float, target: float) -> float | None:
    import av

    def _max_pts() -> float | None:
        last: float | None = None
        for frame in container.decode(stream):
            if frame.pts is not None:
                pts = float(frame.pts * stream.time_base) - origin
                if last is None or pts > last:
                    last = pts
        return last

    if target > 1.0 and stream.time_base:
        seek_pts = (stream.start_time or 0) + int(
            max(0.0, target - 1.0) / stream.time_base
        )
        try:
            container.seek(seek_pts, stream=stream, backward=True)
        except av.error.FFmpegError:
            container.seek(0)
    last_pts = _max_pts()
    if last_pts is None and target > 1.0:
        container.seek(0)
        last_pts = _max_pts()
    return last_pts


def _video(
    path: Path,
    src: str,
    frag: "VideoFragment",
    duration: float,
    mode: Literal["auto", "copy", "reencode"],
    required_end: float | None = None,
) -> tuple[float, dict]:
    import av

    from datachain.lib.video import (
        _ffmpeg_fragment_cmd,
        _ffmpeg_fragment_timeout,
        _stream_start_time,
        _video_fps,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    start = frag.start
    offset = 0.0
    with av.open(src) as video:
        stream = video.streams.video[0]
        origin = _stream_start_time(stream)
        src_fps = _video_fps(stream) or 30.0
        min_end = (
            max(0.0, duration - 1.0 / src_fps) if required_end is None else required_end
        )
        tol = max(1e-3, 0.25 / src_fps)
        stream_dur = (
            float(stream.duration * stream.time_base)
            if stream.duration is not None and stream.time_base
            else None
        )
        full_mp4 = (
            start == 0
            and "mp4" in video.format.name.split(",")
            and frag.video.get_file_ext().lower() == "mp4"
            and stream_dur is not None
            and stream_dur <= duration + 1e-6
            and stream_dur >= min_end - tol
        )
        time_base = stream.time_base
        if full_mp4:
            shutil.copyfile(src, path)
        elif mode == "copy" and start:
            if time_base is None:
                raise ValueError(f"Video {frag.video.path} has no stream time_base")
            video.seek((stream.start_time or 0) + int(start / time_base), stream=stream)
            first = next(video.decode(stream), None)
            key_time = (
                float(first.pts * time_base) - origin
                if first is not None and first.key_frame and first.pts is not None
                else None
            )
            if key_time is None or start - key_time < -1e-6:
                raise ValueError(
                    f"No preceding keyframe for {frag.video.path} at {start}"
                )
            offset = max(0.0, start - key_time)
        seek = start - offset + origin - (video.start_time or 0) / av.time_base
        if mode == "copy" and start > 0:
            if time_base is None:
                raise ValueError(f"Video {frag.video.path} has no stream time_base")
            # Keep ffmpeg on the selected keyframe when seek rounded down.
            seek = max(0.0, seek + 0.5 * float(time_base))
        even_size = not (
            stream.codec_context.width % 2 or stream.codec_context.height % 2
        )

    if not full_mp4:
        args = [
            *_ffmpeg_fragment_cmd(frag.video),
            "-y",
            "-ss",
            str(seek),
            "-i",
            src,
            "-t",
            str(duration + offset),
            "-map",
            "0:v:0",
        ]
        codecs = (
            [["-map", "0:a?", "-c", "copy"]]
            if mode == "copy"
            else [
                ["-c:v", codec, "-pix_fmt", "yuv420p" if even_size else "yuv444p"]
                for codec in ("libx264", "mpeg4")
            ]
        )
        errors = []
        for codec in codecs:
            proc = subprocess.run(  # noqa: S603
                [*args, *codec, str(path)],
                capture_output=True,
                check=False,
                timeout=_ffmpeg_fragment_timeout(
                    start - offset, start + duration, None
                ),
            )
            if proc.returncode == 0:
                break
            errors.append(f"{' '.join(codec)}: {proc.stderr.decode(errors='replace')}")
        else:
            raise RuntimeError(
                f"Failed to trim {frag.video.path}: " + "\n".join(errors)
            )
    with av.open(str(path)) as written:
        stream = written.streams.video[0]
        written_fps = _video_fps(stream) or src_fps
        written_origin = _stream_start_time(stream)
        verify_tol = max(1e-3, 0.25 / written_fps)
        target_end = offset + min_end
        last_pts = _last_playable_pts(written, stream, written_origin, target_end)
        if last_pts is None or last_pts < target_end - verify_tol:
            raise ValueError(
                f"Video {frag.video.path} does not cover required frame timestamp "
                f"{target_end:.3f}s (last playable PTS: {last_pts})"
            )
        return offset, {
            "video.codec": stream.codec_context.name,
            "video.pix_fmt": stream.codec_context.pix_fmt,
            "video.width": stream.codec_context.width,
            "video.height": stream.codec_context.height,
            "video.channels": (
                len(stream.codec_context.format.components)
                if stream.codec_context.format is not None
                else 3
            ),
            "video.fps": written_fps,
            "has_audio": bool(written.streams.audio),
        }


def _normalize_singleton_list_columns(table: pa.Table) -> pa.Table:
    for pos, field in enumerate(table.schema):
        col_type = field.type
        if not (
            pa.types.is_list(col_type)
            or pa.types.is_large_list(col_type)
            or pa.types.is_fixed_size_list(col_type)
        ):
            continue
        val_type = col_type.value_type
        if not (
            pa.types.is_integer(val_type)
            or pa.types.is_floating(val_type)
            or pa.types.is_boolean(val_type)
        ):
            continue
        col = table.column(pos)
        array = col.chunk(0) if col.num_chunks == 1 else col.combine_chunks()
        if not len(array) or array.null_count:
            continue
        if pa.types.is_fixed_size_list(col_type):
            if col_type.list_size != 1:
                continue
        else:
            lengths = array.value_lengths().to_numpy(zero_copy_only=False)
            if not (lengths == 1).all():
                continue
        table = table.set_column(pos, field.name, array.flatten())
    return table


def _frame_table(
    ep: _Episode,
    index: int,
    offset: int,
    fps: float,
    features: Features,
    indices: dict[str, int],
    local: dict[int, int],
    source_tasks: dict[int, str],
) -> pa.Table:
    table = ep.frames.to_arrow()
    frame = np.arange(len(table), dtype=np.int64)
    ids = (
        _columns(table.select(["task_index"]), features)["task_index"]
        if "task_index" in table.column_names
        else None
    )
    updates = {
        "index": frame + offset,
        "episode_index": np.full(len(table), index, dtype=np.int64),
        "frame_index": frame,
        "task_index": _task_ids(ep, ids, len(table), indices, local, source_tasks),
    }
    if "timestamp" in table.column_names:
        raw_ts = _columns(table.select(["timestamp"]), features)["timestamp"]
        times = raw_ts.astype(float, copy=False)
        if (
            not np.isfinite(times).all()
            or (len(times) > 1 and not np.all(np.diff(times) > 0))
            or _fps_grid_violations(raw_ts, fps).size > 0
        ):
            raise ValueError(f"Frame timestamp exceeds FPS grid tolerance in {ep.uid}")
        if len(times) > 0 and times[0] < -1e-4:
            raise ValueError(
                f"Negative starting frame timestamp {times[0]} in {ep.uid}"
            )
        if len(times) > 0 and (
            (ep.frames.start is not None and ep.frames.start > 0) or times[0] != 0.0
        ):
            updates["timestamp"] = (times - times[0]).astype(raw_ts.dtype, copy=False)
    else:
        updates["timestamp"] = _default_meta("timestamp", frame, features, fps)
    for key, values in updates.items():
        pos = table.schema.get_field_index(key)
        if pos >= 0:
            table = table.set_column(pos, key, pa.array(values))
        else:
            table = table.append_column(key, pa.array(values))
    table = _normalize_singleton_list_columns(table)
    return table.replace_schema_metadata(None)


def _output_features(table: pa.Table, source: Features) -> Features:
    features = {k: f for k, f in source.items() if f["dtype"] == "video"}
    for field in table.schema:
        key = field.name
        feature = source.get(key, {})
        if feature and key not in _IDS | {"frame_index", "timestamp"}:
            features[key] = feature
            continue
        values = _columns(table.select([key]), {})[key]
        dtype = (
            "string"
            if pa.types.is_string(field.type) or pa.types.is_large_string(field.type)
            else values.dtype.name
        )
        features[key] = {
            **feature,
            "dtype": dtype,
            "shape": list(values.shape[1:]) or [1],
        }
    return features


def _write_videos(
    root: Path,
    episodes: list[_Episode],
    rows: list[dict],
    fps: float,
    mode: Literal["auto", "copy", "reencode"],
    video_tpl: str,
) -> dict[str, dict]:
    if not episodes[0].cameras:
        return {}
    from datachain.lib.video import _local_video_input

    remaining = Counter(
        frag.video.get_hash() for ep in episodes for frag in ep.cameras.values()
    )
    inputs: dict[str, tuple[ExitStack, str]] = {}
    video_info: dict[str, dict] = {}
    with ExitStack() as files:
        for ep, row in zip(episodes, rows, strict=True):
            chunk, file = row["data/chunk_index"], row["data/file_index"]
            for key, frag in ep.cameras.items():
                duration = frag.end - frag.start
                frames_in_window = duration * fps
                if duration <= 0 or not (
                    row["length"] - 1 - 1e-3 <= frames_in_window <= row["length"] + 1.0
                ):
                    raise ValueError(
                        f"Invalid video duration {duration} for {ep.uid}, "
                        f"{row['length']} frames at {fps} fps"
                    )
                # FFmpeg trims at an exclusive end, even for last-frame timestamps.
                duration = row["length"] / fps
                file_id = frag.video.get_hash()
                if file_id not in inputs:
                    lifetime = files.enter_context(ExitStack())
                    inputs[file_id] = (
                        lifetime,
                        lifetime.enter_context(_local_video_input(frag.video)),
                    )
                lifetime, src = inputs[file_id]
                clip_offset, properties = _video(
                    root
                    / video_tpl.format(
                        video_key=key, chunk_index=chunk, file_index=file
                    ),
                    src,
                    frag,
                    duration,
                    mode,
                    required_end=max(0.0, (row["length"] - 1) / fps),
                )
                remaining[file_id] -= 1
                if not remaining[file_id]:
                    lifetime.close()
                    del inputs[file_id]
                previous = video_info.setdefault(key, properties)
                video_info[key] = {
                    k: v for k, v in previous.items() if properties[k] == v
                }
                prefix = f"videos/{key}/"
                row.update(
                    {
                        prefix + "chunk_index": chunk,
                        prefix + "file_index": file,
                        prefix + "from_timestamp": clip_offset,
                        prefix + "to_timestamp": clip_offset + duration,
                    }
                )
    return video_info


def _default_camera_stats(channels: int, count: int) -> dict[str, list]:
    if channels == 3:
        mean = _IMAGENET_MEAN
        std = _IMAGENET_STD
    else:
        mean = [[[0.5]]] * channels
        std = [[[0.5]]] * channels
    return {
        "mean": mean,
        "std": std,
        "min": [[[0.0]]] * channels,
        "max": [[[1.0]]] * channels,
        "count": [count],
    }


def _source_camera_stats(
    sources: dict[str, "LeRobotSource"],
    video_keys: set[str],
) -> dict[str, dict[str, list]]:
    if not video_keys or not all(s.stats_file for s in sources.values()):
        return {}
    loaded: list[dict] = []
    for source in sources.values():
        assert source.stats_file is not None
        try:
            raw = json.loads(source.stats_file.read())
        except (OSError, ValueError):
            return {}
        if not isinstance(raw, dict):
            return {}
        loaded.append(raw)
    merged: Stats = {}
    for key in sorted(video_keys):
        if not all(key in raw and isinstance(raw[key], dict) for raw in loaded):
            continue
        try:
            key_merged: Stats = {}
            for raw in loaded:
                _merge_stats(key_merged, {key: raw[key]})
            if key in key_merged:
                merged[key] = key_merged[key]
        except ValueError:
            continue
    return {
        key: {name: x.tolist() for name, x in entry.items()}
        for key, entry in merged.items()
    }


def _write_dataset(
    chain: "DataChain",
    root: Path,
    missing: Literal["raise", "skip"],
    video_mode: Literal["auto", "copy", "reencode"],
    chunks_size: int,
    quarantined_uids: set[str] | None = None,
) -> dict:
    selection = _read_episodes(chain, missing)
    episodes, sources = selection.episodes, selection.sources
    for ep in episodes:
        _validate_uid(ep.uid, source="exported chain")
    for skipped_uid in selection.skipped_uids:
        _validate_uid(skipped_uid, source="exported chain")
    episodes.sort(key=lambda ep: (ep.uri, ep.index, ep.uid))
    if quarantined_uids:
        exported_uids = {ep.uid for ep in episodes}
        if overlap := sorted(exported_uids & quarantined_uids):
            raise ValueError(
                "Overlapping UIDs between exported episodes and quarantine_chain: "
                f"{overlap[:5]}"
            )
    data_tpl, video_tpl = _path_templates(len(episodes), chunks_size)
    for key in episodes[0].cameras:
        if Path(key).name != key or key in (".", "..", ""):
            raise ValueError(f"Invalid video key {key!r}")
    fps = selection.fps
    source_features = json.loads(sources[episodes[0].uri].features_json)
    required_cols = _required_frame_cols(source_features)
    features: Features = {}
    source_tasks = {
        uri: _load_tasks(s.tasks_file.read(), s.tasks_file.path) if s.tasks_file else {}
        for uri, s in sources.items()
    }
    tasks, indices, local = _task_vocabulary(
        episodes, sources, retained_only=True, source_tasks=source_tasks
    )
    stats: Stats = {}
    rows = []
    offset = 0

    for index, ep in enumerate(episodes):
        chunk, file = divmod(index, chunks_size)
        coords = {"chunk_index": chunk, "file_index": file}
        table = _frame_table(
            ep,
            index,
            offset,
            fps,
            source_features,
            indices,
            local[ep.uri],
            source_tasks[ep.uri],
        )
        if missing_features := sorted(required_cols - set(table.column_names)):
            raise ValueError(
                f"Missing frame features {missing_features} in episode {ep.uid}"
            )
        current_features = _output_features(table, source_features)
        if features and features != current_features:
            raise ValueError(f"Incompatible frame features in episode {ep.uid}")
        features = current_features
        numeric = sorted(_numeric_keys(features))
        _accumulate_numeric_stats(stats, _columns(table.select(numeric), features))
        _parquet(root / data_tpl.format(**coords), table)
        row = {
            "episode_index": index,
            "length": len(table),
            "tasks": [tasks[int(i)] for i in np.unique(table["task_index"])],
            "data/chunk_index": chunk,
            "data/file_index": file,
            "meta/episodes/chunk_index": 0,
            "meta/episodes/file_index": 0,
            "dataset_from_index": offset,
            "dataset_to_index": offset + len(table),
        }
        rows.append(row)
        offset += len(table)

    video_info = _write_videos(root, episodes, rows, fps, video_mode, video_tpl)
    for key, common in video_info.items():
        source_info = features[key].get("info", {})
        if "video.is_depth_map" in source_info:
            common["video.is_depth_map"] = source_info["video.is_depth_map"]
        features[key] = {**features[key], "info": common}
    camera_stats = _source_camera_stats(sources, set(video_info))
    for key, common in video_info.items():
        if key not in camera_stats:
            channels = int(common.get("video.channels") or 3)
            camera_stats[key] = _default_camera_stats(channels, offset)
    if video_info:
        logger.warning(
            "Video pixel features are excluded from recomputed meta/stats.json; "
            "using source or default ImageNet stats: %s",
            ", ".join(sorted(video_info)),
        )
    meta = root / "meta"
    _parquet(meta / "episodes/chunk-000/file-000.parquet", pa.Table.from_pylist(rows))
    tasks_df = pd.DataFrame(
        {"task_index": np.array(list(tasks), dtype=np.int64)},
        index=pd.Index(list(tasks.values()), dtype="object"),
    )
    _parquet(
        meta / "tasks.parquet",
        pa.Table.from_pandas(tasks_df, preserve_index=True),
    )
    robot_types = {s.robot_type for s in sources.values()}
    info = {
        "codebase_version": "v3.0",
        "robot_type": robot_types.pop() if len(robot_types) == 1 else None,
        "total_episodes": len(rows),
        "total_frames": offset,
        "total_tasks": len(tasks),
        "chunks_size": chunks_size,
        "fps": fps,
        "splits": {"train": f"0:{len(rows)}"},
        "data_path": data_tpl,
        "video_path": video_tpl if video_info else None,
        "data_files_size_in_mb": _DEFAULT_DATA_FILES_SIZE_IN_MB,
        "video_files_size_in_mb": _DEFAULT_VIDEO_FILES_SIZE_IN_MB,
        "features": features,
    }
    (meta / "info.json").write_text(json.dumps(info, sort_keys=True, allow_nan=False))
    stats_json = {
        key: {name: x.tolist() for name, x in entry.items()}
        for key, entry in stats.items()
    }
    stats_json.update(camera_stats)
    (meta / "stats.json").write_text(
        json.dumps(stats_json, sort_keys=True, allow_nan=False)
    )
    return {
        "format": "lerobot_v3.0",
        "source_uris": sorted(selection.source_uris),
        "kept_count": len(rows),
        "skipped_count": len(selection.skipped_uids),
        "skipped_uids": sorted(selection.skipped_uids),
        "episodes": [
            {
                "episode_index": i,
                "source_uid": ep.uid,
                "source_uri": ep.uri,
                "source_episode_index": ep.index,
            }
            for i, ep in enumerate(episodes)
        ],
    }


def _quarantine_value(value):
    if isinstance(value, BaseModel):
        return _quarantine_value(value.model_dump(mode="json"))
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _quarantine_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_quarantine_value(v) for v in value]
    return value


def _quarantine_columns(chain: "DataChain", reason_col: str | None) -> dict[str, str]:
    if "uid" not in chain.schema:
        raise ValueError("quarantine_chain must include a 'uid' column")
    cols = {key: key for key in ("uid", "episode_index") if key in chain.schema}
    if "source" in chain.schema and "uri" in getattr(
        unwrap_optional(chain.schema["source"])[0], "model_fields", {}
    ):
        cols["source_uri"] = "source.uri"
    if reason_col is None:
        if "reason" in chain.schema:
            reason_col = "reason"
        elif "qa" in chain.schema and (
            {"rules", "abstained"}
            & set(getattr(unwrap_optional(chain.schema["qa"])[0], "model_fields", {}))
        ):
            cols["_qa"] = "qa"
            if "issues" in chain.schema:
                cols["_issues"] = "issues"
        elif "issues" in chain.schema:
            reason_col = "issues"
    if reason_col is not None:
        from datachain.lib.signal_schema import SignalResolvingError

        try:
            chain.signals_schema.get_column_type(reason_col, with_subtree=True)
        except SignalResolvingError as exc:
            raise ValueError(f"Unknown quarantine_reason_col {reason_col!r}") from exc
        cols["reason"] = reason_col
    if not cols:
        raise ValueError("quarantine_chain has no episode or reason columns")
    return cols


def _quarantine(
    path: Path, chain: "DataChain | None", reason_col: str | None
) -> tuple[int, set[str]]:
    records = []
    if chain is not None:
        cols = _quarantine_columns(chain, reason_col)
        use_qa_default = "_qa" in cols
        for row in chain.to_iter(*cols.values()):
            raw = dict(zip(cols, row, strict=True))
            raw["uid"] = _validate_uid(raw["uid"], source="quarantine_chain")
            if use_qa_default:
                qa = raw.pop("_qa")
                issues = raw.pop("_issues", None)
                reasons: list = []
                if qa is not None:
                    reasons.extend(getattr(qa, "rules", None) or ())
                    reasons.extend(getattr(qa, "abstained", None) or ())
                if not reasons and issues:
                    if isinstance(issues, (list, tuple)):
                        reasons.extend(issues)
                    else:
                        reasons.append(issues)
                raw["reason"] = reasons
            records.append(_quarantine_value(raw))
    records.sort(
        key=lambda r: (
            str(r.get("uid", "")),
            str(r.get("episode_index", "")),
            json.dumps(r, sort_keys=True, default=str),
        )
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(
                json.dumps(record, sort_keys=True, default=str, allow_nan=False) + "\n"
            )
    uids = {r["uid"] for r in records}
    return len(records), uids


def _quarantine_target(
    out: Path,
    root: Path,
    quarantine_path: str | os.PathLike[str] | None,
    overwrite: bool,
    cleanup: ExitStack,
) -> tuple[Path, Path | None, str]:
    dest = (
        Path(quarantine_path)
        if quarantine_path is not None
        else out / "quarantine.jsonl"
    )
    if dest.is_dir():
        raise ValueError(f"quarantine_path is a directory: {dest}")
    if dest.is_symlink():
        raise ValueError("quarantine_path must not be a symlink")
    resolved, dataset = dest.resolve(), out.resolve()
    if resolved.is_relative_to(dataset):
        rel = resolved.relative_to(dataset)
        if not rel.parts or rel.parts[0] in (
            "_manifest.json",
            "meta",
            "videos",
            "data",
        ):
            raise ValueError("quarantine_path overlaps the dataset")
        return root / rel, None, str(rel)
    if dest.absolute().is_relative_to(out):
        raise ValueError("quarantine_path traverses a symlink outside the dataset")
    if resolved.exists() and not overwrite:
        raise FileExistsError(resolved)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    stage = cleanup.enter_context(TemporaryDirectory(dir=resolved.parent))
    return Path(stage) / "quarantine.jsonl", resolved, str(resolved)


def _validate_local_path(path: str | os.PathLike[str], *, name: str = "path") -> Path:
    raw = os.fspath(path)
    if not isinstance(raw, str):
        raise TypeError(
            f"{name} must be a str or os.PathLike[str], got {type(path).__name__}"
        )
    parsed = urlsplit(raw)
    if (
        parsed.scheme
        and len(parsed.scheme) > 1
        and ("://" in raw or raw.lower().startswith(f"{parsed.scheme.lower()}:/"))
    ):
        raise ValueError(
            f"Remote or URI {name} is not supported ({raw!r}); "
            "pass a local filesystem path"
        )
    return Path(raw)


def _parse_manifest_relpath(raw: Any, out: Path) -> Path:
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"Invalid file entry {raw!r} in {out / '_manifest.json'}")
    posix = PurePosixPath(raw)
    if posix.is_absolute() or any(part in ("", ".", "..") for part in posix.parts):
        raise ValueError(f"Unsafe file entry {raw!r} in {out / '_manifest.json'}")
    return Path(*posix.parts)


def _previous_owned_files(out: Path) -> list[Path]:
    manifest_path = out / "_manifest.json"
    if not manifest_path.exists() and not manifest_path.is_symlink():
        return []
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError(f"Cannot safely overwrite {out}: _manifest.json is not a file")
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"Cannot safely overwrite {out}: invalid _manifest.json"
        ) from exc
    if not isinstance(data, dict) or not isinstance(data.get("files"), list):
        raise ValueError(  # noqa: TRY004
            f"Cannot safely overwrite {out}: _manifest.json is missing 'files'"
        )
    owned = [_parse_manifest_relpath(entry, out) for entry in data["files"]]
    manifest_rel = Path("_manifest.json")
    if manifest_rel not in owned:
        owned.append(manifest_rel)
    return owned


def _validate_target_path(out: Path, rel: Path, *, creating: bool) -> None:
    cur = out
    for part in rel.parts[:-1]:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Refusing to traverse symlink {cur}")
        if cur.exists() and not cur.is_dir():
            if creating:
                raise FileExistsError(f"Refusing to overwrite non-directory {cur}")
            return
        if not cur.exists():
            return
    target = out / rel
    if target.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink {target}")
    if target.exists() and not target.is_file():
        raise FileExistsError(f"Refusing to overwrite non-file path {target}")


def _ensure_parent_dirs(path: Path, stop: Path, created: list[Path]) -> None:
    missing: list[Path] = []
    cur = path.parent
    while not cur.exists() and cur != stop:
        missing.append(cur)
        cur = cur.parent
    for directory in reversed(missing):
        directory.mkdir()
        created.append(directory)


def _rollback_install(
    installed: list[tuple[Path, Path]],
    backed_up: list[tuple[Path, Path]],
    created_dirs: list[Path],
) -> None:
    for src, dest in reversed(installed):
        if dest.exists() or dest.is_symlink():
            dest.rename(src)
    for orig, bkp in reversed(backed_up):
        if bkp.exists() or bkp.is_symlink():
            bkp.rename(orig)
    for directory in reversed(created_dirs):
        try:
            directory.rmdir()
        except OSError:
            pass


def _check_stale_episode_shards(out: Path, known_files: set[Path]) -> None:
    meta_dir = out / "meta"
    episodes_dir = meta_dir / "episodes"
    if meta_dir.is_symlink() or episodes_dir.is_symlink() or not episodes_dir.is_dir():
        return
    stale = sorted(
        p.relative_to(out).as_posix()
        for p in episodes_dir.rglob("*.parquet")
        if p.is_file() and p.relative_to(out) not in known_files
    )
    if stale:
        raise ValueError(
            f"Cannot safely overwrite {out}: overwriting would leave stale "
            f"episode shards in meta/episodes/: {stale}"
        )


def _install_dataset_in_place(
    root: Path,
    out: Path,
    backup: Path,
    overwrite: bool,
    staged: tuple[Path, Path] | None,
    written_files: list[str],
) -> None:
    if out.is_symlink() or not out.is_dir() or (not overwrite and any(out.iterdir())):
        raise FileExistsError(out)
    prev_owned = _previous_owned_files(out) if overwrite else []
    new_paths = [Path(*PurePosixPath(rel).parts) for rel in written_files]
    new_set = set(new_paths)
    prev_set = set(prev_owned)
    if overwrite:
        _check_stale_episode_shards(out, prev_set | new_set)
    to_backup = sorted(prev_set | new_set)
    for rel in to_backup:
        _validate_target_path(out, rel, creating=rel in new_set)
    backup.mkdir()
    backed_up: list[tuple[Path, Path]] = []
    installed: list[tuple[Path, Path]] = []
    created_dirs: list[Path] = []
    try:
        for i, rel in enumerate(to_backup):
            existing = out / rel
            if existing.exists():
                if not overwrite:
                    raise FileExistsError(existing)
                bkp = backup / f"entry_{i}"
                existing.rename(bkp)
                backed_up.append((existing, bkp))
        for rel in new_paths:
            src = root / rel
            dest = out / rel
            _ensure_parent_dirs(dest, out, created_dirs)
            src.rename(dest)
            installed.append((src, dest))
        if staged is not None:
            dest, external = staged
            if overwrite:
                dest.replace(external)
            else:
                external.hardlink_to(dest)
    except BaseException:
        _rollback_install(installed, backed_up, created_dirs)
        raise
    for rel in sorted(prev_set - new_set, reverse=True):
        cur = (out / rel).parent
        while cur != out:
            try:
                cur.rmdir()
            except OSError:
                break
            cur = cur.parent


def _install_dataset(
    root: Path,
    out: Path,
    backup: Path,
    overwrite: bool,
    staged: tuple[Path, Path] | None,
    written_files: list[str],
) -> None:
    if out.exists() or out.is_symlink():
        _install_dataset_in_place(root, out, backup, overwrite, staged, written_files)
        return
    try:
        root.rename(out)
        if staged is not None:
            dest, external = staged
            if overwrite:
                dest.replace(external)
            else:
                # Publish the staged file only if the name is still available.
                external.hardlink_to(dest)
    except BaseException as exc:
        if not root.exists() and out.exists():
            out.rename(root)
        if (
            isinstance(exc, OSError)
            and not overwrite
            and out.is_dir()
            and any(out.iterdir())
        ):
            raise FileExistsError(out) from exc
        raise


def export_lerobot(
    chain: "DataChain",
    path: str | os.PathLike[str],
    *,
    missing: Literal["raise", "skip"] = "raise",
    overwrite: bool = False,
    chunks_size: int = 1000,
    video_mode: Literal["auto", "copy", "reencode"] = "auto",
    quarantine_chain: "DataChain | None" = None,
    quarantine_path: str | os.PathLike[str] | None = None,
    quarantine_reason_col: str | None = None,
    source_revision: str | None = None,
) -> Path:
    """Write a local LeRobot v3 dataset and return its directory."""
    if video_mode not in ("auto", "copy", "reencode"):
        raise ValueError(f"Invalid video_mode {video_mode!r}")
    if type(chunks_size) is not int or chunks_size < 1:
        raise ValueError("chunks_size must be a positive integer")
    if quarantine_reason_col is not None and quarantine_chain is None:
        raise ValueError("quarantine_reason_col requires quarantine_chain")
    out = _validate_local_path(path, name="path").absolute()
    if quarantine_path is not None:
        quarantine_path = _validate_local_path(quarantine_path, name="quarantine_path")
    if out.is_symlink() or (
        out.exists() and (not out.is_dir() or (not overwrite and any(out.iterdir())))
    ):
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp, ExitStack() as cleanup:
        root = Path(tmp) / "dataset"
        name = None
        count = 0
        quarantined_uids: set[str] = set()
        staged = None
        if quarantine_chain is not None or quarantine_path is not None:
            dest, external, name = _quarantine_target(
                out, root, quarantine_path, overwrite, cleanup
            )
            if external is not None:
                staged = dest, external
            count, quarantined_uids = _quarantine(
                dest, quarantine_chain, quarantine_reason_col
            )
        manifest = _write_dataset(
            chain, root, missing, video_mode, chunks_size, quarantined_uids
        )
        written_files = sorted(
            [
                *(
                    p.relative_to(root).as_posix()
                    for p in root.rglob("*")
                    if p.is_file()
                ),
                "_manifest.json",
            ]
        )
        manifest.update(
            source_revision=source_revision,
            quarantined_count=count,
            quarantine_file=name,
            files=written_files,
        )
        (root / "_manifest.json").write_text(json.dumps(manifest, sort_keys=True))
        _install_dataset(
            root, out, Path(tmp) / "previous", overwrite, staged, written_files
        )
    return out
