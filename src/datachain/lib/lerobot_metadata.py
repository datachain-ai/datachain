"""Arrow frame columns and LeRobot campaign statistics."""

import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

if TYPE_CHECKING:
    from collections.abc import Iterable

    from datachain.lib.dc.lerobot import LeRobotSource
    from datachain.lib.lerobot_dataset import _Episode

Features = dict[str, dict[str, Any]]
Stats = dict[str, dict[str, np.ndarray]]
_IDS = {"index", "episode_index", "task_index"}


def _numeric_dtype(dtype):
    try:
        dtype = np.dtype(dtype)
    except TypeError:  # LeRobot also declares image, video and string features.
        return None
    return dtype if dtype.kind in "biuf" else None


def _columns(table: pa.Table, features: Features) -> dict[str, np.ndarray]:
    columns = {}
    for key, column in zip(table.column_names, table.columns, strict=True):
        feature = features.get(key, {})
        array = column.chunk(0) if column.num_chunks == 1 else column.combine_chunks()
        shape = []
        while isinstance(
            array, (pa.ListArray, pa.LargeListArray, pa.FixedSizeListArray)
        ):
            lengths = array.value_lengths().to_numpy(zero_copy_only=False)
            if (
                not len(lengths)
                or array.null_count
                or not (lengths == lengths[0]).all()
            ):
                raise ValueError(f"Null or ragged frame feature {key!r}")
            shape.append(int(lengths[0]))
            array = array.flatten()
        values = array.to_numpy(zero_copy_only=False)
        dtype = _numeric_dtype(feature.get("dtype", values.dtype))
        if dtype is not None:
            if array.null_count or values.dtype.kind not in "biuf":
                raise ValueError(f"Expected numeric values without nulls for {key!r}")
            if (
                dtype.kind in "biu"
                and values.dtype.kind == "f"
                and not np.isfinite(values).all()
            ):
                raise ValueError(f"Non-finite values in frame feature {key!r}")
            values = values.astype(dtype, copy=False)
        declared = feature.get("shape", shape)
        # Embedded images carry encoded bytes, with the decoded shape in metadata.
        if (
            feature.get("dtype") != "image"
            and shape != declared
            and not (not shape and declared == [1])
        ):
            raise ValueError(
                f"Unexpected shape {shape} for feature {key!r}, expected {declared}"
            )
        if shape == [1] and key in ("timestamp", "frame_index", "task_index"):
            shape = []
        columns[key] = values.reshape(len(table), *shape)
    return columns


def _precision(times: np.ndarray) -> np.ndarray:
    """Half a unit in the last place of each stored floating-point timestamp."""
    return np.abs(np.spacing(times)) * 0.5


def _exact(key: str, chunks: list[np.ndarray]) -> dict[str, np.ndarray]:
    data = np.concatenate(chunks)
    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite values in frame feature {key!r}")
    if data.ndim == 1:
        data = data[:, None]
    percent = (1, 10, 50, 90, 99)
    quantiles = np.percentile(data.astype(np.float64, copy=False), percent, axis=0)
    return {
        "count": np.array([len(data)]),
        "min": data.min(axis=0),
        "max": data.max(axis=0),
        "mean": data.mean(axis=0, dtype=np.float64),
        "std": data.std(axis=0, dtype=np.float64),
        **{f"q{q:02}": v for q, v in zip(percent, quantiles, strict=True)},
    }


def _pool(key, entries):
    if any({"count", "mean", "std", "min", "max"} - e.keys() for e in entries):
        raise ValueError(f"Cannot merge incomplete statistics for {key!r}")
    counts = np.array([np.asarray(e["count"]).item() for e in entries])
    if not np.all((counts > 0) & (counts == counts.astype(int))):
        raise ValueError(f"Expected positive integer counts for {key!r}")
    means, stds, mins, maxes = np.array(
        [[e[field] for e in entries] for field in ("mean", "std", "min", "max")],
        dtype=np.float64,
    )
    mean = np.average(means, axis=0, weights=counts)
    variance = np.average(stds**2 + (means - mean) ** 2, axis=0, weights=counts)
    return {
        "count": np.array([int(counts.sum())]),
        "mean": mean,
        "std": np.sqrt(variance),
        "min": mins.min(axis=0),
        "max": maxes.max(axis=0),
    }


def _campaign_stats(mode, sources, meta):
    summaries = []
    for source in sources:
        summary = json.loads(source.stats.read()) if source.stats else {}
        if mode != "recompute" and not summary:
            reason = "empty" if source.stats else "missing"
            raise ValueError(f"{reason} meta/stats.json for {source.uri!r}")
        summaries.append(summary)
    first = summaries[0]
    if mode == "source" and any(s != first for s in summaries):
        raise ValueError("Incompatible source stats across campaigns")
    if mode == "merge" and any(s.keys() != first.keys() for s in summaries):
        raise ValueError("Incompatible stats keys across campaigns")
    if mode == "merge" and any(
        k.startswith("q") and k[1:].isdigit()
        for s in summaries
        for e in s.values()
        for k in e
    ):
        raise ValueError("Cannot merge quantiles; use stats='recompute'")
    result = {}
    keys = (
        meta.camera_keys
        if mode == "recompute"
        else (first.keys() & meta.features.keys()) - _IDS
    )
    for key in keys:
        entries = [s[key] for s in summaries if key in s]
        if not entries:
            continue
        if len(entries) < len(summaries):
            logging.getLogger("datachain").warning(
                "Visual stats for %s cover %d of %d campaigns",
                key,
                len(entries),
                len(summaries),
            )
        entry = (
            _pool(key, entries)
            if mode == "merge" or any(e != entries[0] for e in entries)
            else entries[0]
        )
        result[key] = {k: np.asarray(v) for k, v in entry.items()}
    return result


def _frame_identifiers(span: Any) -> dict[str, int]:
    if callable(get_ids := getattr(span, "_identifiers", None)):
        return dict(get_ids())
    ids: dict[str, int] = {}
    if (dataset_from := getattr(span, "dataset_from_index", None)) is not None:
        ids["index"] = dataset_from
    if (episode_idx := getattr(span, "episode_index", None)) is not None:
        ids["episode_index"] = episode_idx
    return ids


def _matches_ids(table: pa.Table, ids: dict[str, int]) -> bool:
    if "index" in ids:
        start = ids["index"]
        if table["index"].to_pylist() != list(range(start, start + len(table))):
            return False
    return "episode_index" not in ids or all(
        e == ids["episode_index"] for e in table["episode_index"].to_pylist()
    )


def _slice_episode(table: pa.Table, span: Any, value_cols: list[str]) -> pa.Table:
    expected = span.end - span.start
    identifiers = _frame_identifiers(span)
    ids = {k: v for k, v in identifiers.items() if k in table.column_names}
    if identifiers and not ids:
        raise ValueError(
            f"No frame identifiers to verify the range in {span.file.path}"
        )
    sliced = table.slice(span.start, expected)
    if ids and (len(sliced) != expected or not _matches_ids(sliced, ids)):
        # A missing earlier metadata shard can shift the inferred bounds.
        import pyarrow.compute as pc

        cond: pa.Array | None = None
        if "index" in ids:
            cond = pc.fill_null(
                pc.and_(
                    pc.greater_equal(table["index"], ids["index"]),
                    pc.less(table["index"], ids["index"] + expected),
                ),
                False,
            )
        if "episode_index" in ids:
            ep_cond = pc.fill_null(
                pc.equal(table["episode_index"], ids["episode_index"]), False
            )
            cond = ep_cond if cond is None else pc.and_(cond, ep_cond)
        sliced = table.filter(cond) if cond is not None else sliced
        if not _matches_ids(sliced, ids):
            raise ValueError(
                f"Frame identifiers do not match {ids} in {span.file.path}"
            )
    if len(sliced) != expected:
        raise ValueError(
            f"Expected {expected} frames in [{span.start}, {span.end}), "
            f"read {len(sliced)} from {span.file.path}"
        )
    return sliced.select(value_cols)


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

    def read_stats(
        self,
        mode: str,
        sources: "Iterable[LeRobotSource]",
        episodes: "Iterable[_Episode]",
        tolerance: float,
    ) -> dict[str, frozenset[str]]:
        result = _campaign_stats(mode, sources, self)
        shards: dict[str, list[_Episode]] = defaultdict(list)
        for ep in episodes:
            shards[ep.frames.file.get_hash()].append(ep)
        chunks: dict[str, list[np.ndarray]] = defaultdict(list)
        shard_columns: dict[str, frozenset[str]] = {}
        stored = self.stored_keys
        numeric = {
            k
            for k in stored - _IDS
            if _numeric_dtype(self.features[k]["dtype"]) is not None
        }
        for file_hash, group in shards.items():
            file = group[0].frames.file
            with file.open(block_size=0) as stream:
                pf = pq.ParquetFile(stream, pre_buffer=True)
                schema = pf.schema_arrow
                shard_columns[file_hash] = frozenset(schema.names)
                if missing := stored.difference(schema.names):
                    raise ValueError(
                        f"Missing frame features {sorted(missing)} in {file.path}"
                    )
                if "task_index" not in schema.names and any(
                    ep.task is None for ep in group
                ):
                    raise ValueError(f"No task or frame task_index for {file.path}")
                if any(
                    ep.frames.start < 0
                    or (
                        not _frame_identifiers(ep.frames)
                        and ep.frames.end > pf.metadata.num_rows
                    )
                    for ep in group
                ):
                    raise ValueError(f"Invalid episode frame range in {file.path}")
                if mode != "recompute":
                    continue
                value_cols = [
                    k for k in schema.names if k in numeric or k == "timestamp"
                ]
                id_cols = [
                    k
                    for k in ("index", "episode_index")
                    if k in schema.names and k not in value_cols
                ]
                table = pf.read(columns=[*value_cols, *id_cols])
            for ep in group:
                cols = _columns(
                    _slice_episode(table, ep.frames, value_cols), self.features
                )
                if "timestamp" in cols:
                    times = cols["timestamp"]
                    expected = float(times[0]) + np.arange(len(times)) / self.fps
                    if not (
                        np.abs(times.astype(float) - expected)
                        <= tolerance + _precision(times) + _precision(times[:1])
                    ).all():
                        raise ValueError(
                            f"Frame timestamp exceeds tolerance_s in {ep.uid}"
                        )
                for key in numeric:
                    chunks[key].append(
                        cols[key].copy() if len(cols[key]) < len(table) else cols[key]
                    )
        for key in list(chunks):
            result[key] = _exact(key, chunks.pop(key))
        self.stats = result
        return shard_columns
