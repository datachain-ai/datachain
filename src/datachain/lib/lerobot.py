import copy
import hashlib
import io
import json
import logging
import math
from bisect import bisect_right
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import accumulate
from types import UnionType
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Union, get_args, get_origin

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pa_ds
import pyarrow.parquet as pq
import sqlalchemy as sa
from pyarrow.fs import PyFileSystem

from datachain.data_storage.codec import to_json_text
from datachain.lib import arrow
from datachain.lib.arrow_filter import (
    filter_fields,
    filter_type_compatible,
    to_arrow_filter,
)
from datachain.lib.convert.flatten import flatten, flatten_value
from datachain.lib.data_model import DataModel, arm_selector
from datachain.lib.file import File, VideoFragment
from datachain.lib.model_store import ModelStore
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.udf import Generator
from datachain.query.pushdown import Narrowed, ReadRequest, kept_signals
from datachain.sql.types import JSON, Array
from datachain.utils import safe_closing

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger("datachain")

_CAM_COLS = ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
_FRAME_CTRL_COLS = (
    "length",
    "data/chunk_index",
    "data/file_index",
    "dataset_from_index",
    "dataset_to_index",
)
_TASK_CTRL_COLS = ("tasks", "task", "task_index")
_LISTING_LOOKUP_BATCH = 500


def _path_coords(c: int, fi: int) -> dict[str, int]:
    return {"chunk_index": c, "file_index": fi, "episode_chunk": c, "episode_index": fi}


def _as_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float) and math.isfinite(val) and val.is_integer():
        return int(val)
    return None


def _as_nonneg_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) and f >= 0 else None
    return None


def _json_objects(lines: Iterable[bytes], path: str) -> Iterator[dict[str, Any]]:
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"Invalid JSON in {path} at line {line_number}") from exc
        if not isinstance(row, dict):
            raise TypeError(f"Expected an object in {path} at line {line_number}")
        yield row


def read_episode_jsonl(file: File) -> pa.Table:
    """Read v2 episode metadata, including fields introduced after the first row."""
    file._raise_if_deleted()
    with open_uncached(file) as stream:
        rows = list(_json_objects(stream, file.path))
    if not rows:
        raise ValueError(f"Empty {file.path}")
    for row in rows:
        if type(row.get("episode_index")) is not int or row["episode_index"] < 0:
            raise ValueError(f"Invalid episode_index in {file.path}")
    names = dict.fromkeys(k for row in rows for k in row)
    try:
        return pa.table({k: [row.get(k) for row in rows] for k in names})
    except (pa.ArrowInvalid, pa.ArrowTypeError, OverflowError) as exc:
        raise ValueError(f"Invalid episode metadata in {file.path}: {exc}") from exc


def _load_tasks(raw: bytes, path: str) -> dict[int, str]:
    tasks: dict[int, str] = {}
    rows = (
        _json_objects(io.BytesIO(raw), path)
        if path.endswith(".jsonl")
        else pq.read_table(pa.BufferReader(raw)).to_pylist()
    )
    for r in rows:
        t = r.get("task")
        if t is None:
            t = r.get("__index_level_0__")
        if isinstance(t, str) and (idx := _as_int(r.get("task_index"))) is not None:
            tasks[idx] = t
    return tasks


def _parse_task(
    tasks_val: Any, task_val: Any, task_idx_val: Any, tasks: dict[int, str]
) -> str | None:
    task = tasks_val
    if isinstance(task, list):
        task = next((t for t in task if t is not None), None)
    if task is None:
        task = task_val
    if task is None:
        task = task_idx_val
    if (idx := _as_int(task)) is not None:
        return tasks.get(idx)
    return task if isinstance(task, str) else None


def _matches_frame_ids(table: pa.Table, ids: dict[str, int]) -> bool:
    if "index" in ids:
        start = ids["index"]
        if table["index"].to_pylist() != list(range(start, start + len(table))):
            return False
    return "episode_index" not in ids or all(
        e == ids["episode_index"] for e in table["episode_index"].to_pylist()
    )


def _empty_table(schema: pa.Schema, cols: list[str] | None) -> pa.Table:
    target = schema if cols is None else pa.schema([schema.field(c) for c in cols])
    return target.empty_table()


def open_uncached(file: File):
    """Open a listed file uncached, failing if it changed since listing.

    Each read fetches only the bytes asked for: the Parquet footer or requested
    columns, not the stats.
    """
    client = file._catalog.get_client(file.source)  # type: ignore[union-attr]
    return client.open_object(file, use_cache=False, block_size=0)


def _shard_key(file: File) -> tuple[Any, ...]:
    return (
        file.source,
        file.path,
        file.size,
        file.etag,
        file.version,
        file.last_modified,
    )


def _normalize_arrow_type(arrow_type: pa.DataType) -> pa.DataType:
    result = arrow_type
    if pa.types.is_date(arrow_type):
        result = pa.timestamp("us", tz="UTC")
    elif pa.types.is_timestamp(arrow_type):
        result = pa.timestamp(arrow_type.unit, tz="UTC")
    elif pa.types.is_struct(arrow_type):
        result = pa.struct(
            [
                pa.field(f.name, _normalize_arrow_type(f.type), nullable=True)
                for f in arrow_type
            ]
        )
    elif (
        pa.types.is_list(arrow_type)
        or pa.types.is_large_list(arrow_type)
        or pa.types.is_fixed_size_list(arrow_type)
    ):
        elem = pa.field(
            arrow_type.value_field.name,
            _normalize_arrow_type(arrow_type.value_type),
            nullable=True,
        )
        if pa.types.is_large_list(arrow_type):
            result = pa.large_list(elem)
        elif pa.types.is_fixed_size_list(arrow_type):
            result = pa.list_(elem, arrow_type.list_size)
        else:
            result = pa.list_(elem)
    elif pa.types.is_map(arrow_type):
        result = pa.map_(
            _normalize_arrow_type(arrow_type.key_type),
            pa.field(
                arrow_type.item_field.name,
                _normalize_arrow_type(arrow_type.item_type),
                nullable=True,
            ),
        )
    return result


def _unify_schemas(schemas: list[pa.Schema]) -> pa.Schema:
    nullable = [
        pa.schema(
            [pa.field(f.name, _normalize_arrow_type(f.type), nullable=True) for f in s]
        )
        for s in schemas
    ]
    try:
        return pa.unify_schemas(nullable, promote_options="permissive")
    except pa.ArrowException as exc:
        raise ValueError(f"Incompatible episode metadata schemas: {exc}") from exc


def _align_batch(
    batch: pa.RecordBatch, target: pa.Schema, col_names: Sequence[str]
) -> pa.RecordBatch:
    if not col_names:
        return pa.RecordBatch.from_arrays([], names=[])
    present = set(batch.schema.names)
    fields: list[pa.Field] = []
    cols: list[pa.Array] = []
    for name in col_names:
        field = target.field(name)
        fields.append(field)
        if name not in present:
            cols.append(pa.nulls(batch.num_rows, type=field.type))
        else:
            col = batch.column(name)
            if col.type != field.type:
                try:
                    col = col.cast(field.type)
                except pa.ArrowException as exc:
                    raise ValueError(
                        f"Cannot cast episode metadata column {field.name!r} "
                        f"from {col.type} to {field.type}: {exc}"
                    ) from exc
            cols.append(col)
    return pa.RecordBatch.from_arrays(cols, schema=pa.schema(fields))


def _build_model_validator(ann: Any):
    origin = get_origin(ann)
    if origin in (Union, UnionType):
        non_none = [a for a in get_args(ann) if a is not type(None)]
        if len(non_none) == 1:
            return _build_model_validator(non_none[0])
        return None
    if ModelStore.is_pydantic(ann):
        return ann.model_validate
    if origin is list:
        args = get_args(ann)
        if args and (inner := _build_model_validator(args[0])) is not None:
            return lambda vals, _fn=inner: [
                None if item is None else _fn(item) for item in vals
            ]
    return None


def _model_validators(names: Sequence[str], annotations: Iterable[Any]):
    return {
        n: fn
        for n, ann in zip(names, annotations, strict=True)
        if (fn := _build_model_validator(ann)) is not None
    }


def _is_json_leaf(t: Any) -> bool:
    while isinstance(t, Array):
        t = t.item_type
    return t is JSON or isinstance(t, JSON)


def _col_json_kinds(name: str, anno: Any) -> tuple[bool, ...]:
    spec = SignalSchema({name: anno}).to_udf_spec()
    return tuple(_is_json_leaf(t) for t in spec.values())


def _has_map(arrow_type: pa.DataType) -> bool:
    if pa.types.is_map(arrow_type):
        return True
    if (
        pa.types.is_list(arrow_type)
        or pa.types.is_large_list(arrow_type)
        or pa.types.is_fixed_size_list(arrow_type)
        or pa.types.is_list_view(arrow_type)
        or pa.types.is_large_list_view(arrow_type)
        or pa.types.is_dictionary(arrow_type)
    ):
        return _has_map(arrow_type.value_type)
    if pa.types.is_struct(arrow_type):
        return any(_has_map(f.type) for f in arrow_type)
    return False


def _leaf_array(values: Sequence[Any], *, is_json: bool = False) -> pa.Array:
    if is_json:
        return pa.array(
            [None if v is None else to_json_text(v) for v in values],
            type=pa.json_(),
        )
    return pa.array(values)


def _rows_to_arrays(
    rows: Sequence[tuple[Any, ...]], kinds: tuple[bool, ...]
) -> list[pa.Array]:
    return [
        _leaf_array(col_vals, is_json=j)
        for col_vals, j in zip(zip(*rows, strict=True), kinds, strict=True)
    ]


class LeRobotSource(DataModel):
    """Shared LeRobot campaign metadata from `meta/info.json`.

    Attributes:
        uri: Normalized root URI of the LeRobot dataset.
        name: Campaign name derived from the root URI.
        robot_type: Robot identifier from `meta/info.json`, if present.
        fps: Recording frame rate in frames per second.
        codebase_version: LeRobot dataset format version (e.g. `"v2.0"`, `"v2.1"`,
            `"v3.0"`).
        features_json: JSON-encoded `features` map from `meta/info.json`.
        tasks_file: Pointer to `meta/tasks.parquet` or `meta/tasks.jsonl`, if present.
        stats_file: Pointer to campaign-level `meta/stats.json`, if present.
        video_fields_json: JSON-encoded mapping of normalized `videos.*` column names
            to original LeRobot camera feature keys.
        modality_file: Pointer to `meta/modality.json` (GR00T / v2), if present.
        episodes_stats_file: Pointer to per-episode `meta/episodes_stats.jsonl` (v2.1),
            if present.
        total_episodes: Total episode count declared in `meta/info.json`, if present.
    """

    _version: ClassVar[int] = 2
    _compat_versions: ClassVar[tuple[type[DataModel], ...]] = ()

    uri: str
    name: str
    robot_type: str | None
    fps: float
    codebase_version: str
    features_json: str
    tasks_file: File | None = None
    stats_file: File | None = None
    video_fields_json: str = "{}"
    modality_file: File | None = None
    episodes_stats_file: File | None = None
    total_episodes: int | None = None


class _LeRobotSourceV1(DataModel):
    _version: ClassVar[int] = 1
    _modelstore_base_name: ClassVar[str] = "LeRobotSource"
    _compat_target: ClassVar[type[DataModel]] = LeRobotSource

    uri: str
    name: str
    robot_type: str | None
    fps: float
    codebase_version: str
    features_json: str
    tasks_file: File | None = None
    stats_file: File | None = None
    video_fields_json: str = "{}"

    def _to_compat(self) -> LeRobotSource:
        return LeRobotSource.model_validate(self, from_attributes=True)


LeRobotSource._compat_versions = (_LeRobotSourceV1,)


class LeRobotFrames(DataModel):
    """An episode's frame range in one data parquet file.

    Either `start`/`end` (file-local bounds) or
    `dataset_from_index`/`dataset_to_index` (dataset-wide bounds) specifies the
    episode's slice. Reads verify against the frame identifiers when supplied.
    """

    _version: ClassVar[int] = 2
    _compat_versions: ClassVar[tuple[type[DataModel], ...]] = ()

    file: File
    start: int | None = None
    end: int | None = None
    dataset_from_index: int | None = None
    dataset_to_index: int | None = None
    episode_index: int | None = None

    def _bounds(self) -> tuple[int, int]:
        if self.start is not None or self.end is not None:
            if (
                self.start is None
                or self.end is None
                or self.start < 0
                or self.end < self.start
            ):
                raise ValueError(
                    f"Invalid frame bounds [{self.start}, {self.end}) "
                    f"for {self.file.path}"
                )
            return self.start, self.end
        if (
            self.dataset_from_index is not None
            and self.dataset_to_index is not None
            and self.dataset_from_index >= 0
            and self.dataset_to_index >= self.dataset_from_index
        ):
            return self.dataset_from_index, self.dataset_to_index
        raise ValueError(
            f"Invalid frame bounds [{self.dataset_from_index}, "
            f"{self.dataset_to_index}) for {self.file.path}"
        )

    @property
    def length(self) -> int:
        lo, hi = self._bounds()
        return hi - lo

    def _identifiers(self) -> dict[str, int]:
        ids: dict[str, int] = {}
        if self.dataset_from_index is not None:
            ids["index"] = self.dataset_from_index
        if self.episode_index is not None:
            ids["episode_index"] = self.episode_index
        return ids

    def to_pandas(self, columns: Sequence[str] | None = None) -> "pd.DataFrame":
        """Read this episode's frames into a pandas DataFrame."""
        return self.to_arrow(columns).to_pandas()

    def to_arrow(self, columns: Sequence[str] | None = None) -> pa.Table:
        """Read this episode's frames, pruning row groups via Parquet metadata."""
        return self._read_arrow(columns=columns)

    def _select_columns(
        self,
        available: set[str],
        columns: Sequence[str] | None,
        *,
        missing_ok: bool,
        required: set[str] | None,
    ) -> list[str] | None:
        if required and (missing := required - available):
            raise ValueError(
                f"Missing frame features {sorted(missing)} in {self.file.path}"
            )
        if columns is None:
            return None
        cols = list(columns)
        if missing_ok:
            return [c for c in cols if c in available]
        if missing := set(cols) - available:
            raise KeyError(f"Columns {sorted(missing)} not found in {self.file.path}")
        return cols

    def _read_arrow(
        self,
        columns: Sequence[str] | None = None,
        *,
        missing_ok: bool = False,
        required: set[str] | None = None,
    ) -> pa.Table:
        lo, hi = self._bounds()
        expected = hi - lo
        use_local = self.start is not None and self.end is not None
        with self.file.open(block_size=0) as stream:
            pf = pq.ParquetFile(stream)
            names = pf.schema_arrow.names
            cols = self._select_columns(
                set(names), columns, missing_ok=missing_ok, required=required
            )
            identifiers = self._identifiers()
            ids = {k: v for k, v in identifiers.items() if k in names}
            if use_local:
                if identifiers and not ids:
                    raise ValueError(
                        f"No frame identifiers to verify the range in {self.file.path}"
                    )
                if (not ids or expected == 0) and hi > pf.metadata.num_rows:
                    raise ValueError(
                        f"Expected {expected} frames in [{lo}, {hi}), "
                        f"file has {pf.metadata.num_rows} rows in {self.file.path}"
                    )
                sizes = [
                    pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)
                ]
                starts = list(accumulate(sizes, initial=0))
                if (
                    lo == 0
                    and self.dataset_from_index is None
                    and self.dataset_to_index is None
                    and self.episode_index is not None
                    and hi < pf.metadata.num_rows
                ):
                    group = bisect_right(starts, hi) - 1
                    trailing = pf.read_row_group(group, columns=["episode_index"])
                    next_id = trailing["episode_index"][hi - starts[group]].as_py()
                    if next_id == self.episode_index:
                        raise ValueError(
                            f"Expected {expected} frames, file has "
                            f"{pf.metadata.num_rows} rows in {self.file.path}"
                        )
            elif not ids:
                raise ValueError(
                    f"No frame identifiers to verify the range in {self.file.path}"
                )
            if expected == 0:
                return _empty_table(pf.schema_arrow, cols)

            read_cols = None if cols is None else list(dict.fromkeys([*cols, *ids]))
            if use_local:
                groups = [
                    i
                    for i, size in enumerate(sizes)
                    if starts[i] < hi and starts[i] + size > lo
                ]
                if groups:
                    table = pf.read_row_groups(groups, columns=read_cols)
                    offset = lo - starts[groups[0]]
                    table = table.slice(offset, expected)
                else:
                    table = _empty_table(pf.schema_arrow, read_cols)

                if ids and (
                    len(table) != expected or not _matches_frame_ids(table, ids)
                ):
                    # A missing earlier metadata shard can shift the inferred bounds.
                    table = self._read_filtered(pf, read_cols, ids, expected)
            else:
                table = self._read_filtered(pf, read_cols, ids, expected)

            if len(table) != expected:
                raise ValueError(
                    f"Expected {expected} frames in [{lo}, {hi}), "
                    f"read {len(table)} from {self.file.path}"
                )
            return table if cols is None else table.select(cols)

    @staticmethod
    def _rg_matches(
        rg: pq.RowGroupMetaData,
        col_indices: dict[str, int],
        bounds: list[tuple[str, int, int, bool]],
    ) -> bool:
        for col_name, lo_val, hi_val, inclusive_hi in bounds:
            idx = col_indices.get(col_name)
            if idx is None:
                continue
            chunk = rg.column(idx)
            if not chunk.is_stats_set or (stats := chunk.statistics) is None:
                continue
            if stats.has_null_count and stats.null_count == rg.num_rows:
                return False
            if (
                not stats.has_min_max
                or stats.min is None
                or stats.max is None
                or isinstance(stats.min, bool)
                or isinstance(stats.max, bool)
            ):
                continue
            try:
                if stats.max < lo_val:
                    return False
                if inclusive_hi:
                    if stats.min > hi_val:
                        return False
                elif stats.min >= hi_val:
                    return False
            except TypeError:
                continue
        return True

    def _read_filtered(
        self,
        pf: pq.ParquetFile,
        read_cols: list[str] | None,
        ids: dict[str, int],
        expected: int,
    ) -> pa.Table:
        md = pf.metadata
        col_indices = {md.schema.column(j).path: j for j in range(len(md.schema))}
        bounds: list[tuple[str, int, int, bool]] = []
        if "index" in ids:
            start = ids["index"]
            bounds.append(("index", start, start + expected, False))
        if "episode_index" in ids:
            ep = ids["episode_index"]
            bounds.append(("episode_index", ep, ep, True))
        groups = [
            i
            for i in range(pf.num_row_groups)
            if (rg := md.row_group(i)).num_rows > 0
            and self._rg_matches(rg, col_indices, bounds)
        ]
        if groups:
            table = pf.read_row_groups(groups, columns=read_cols)
            expr: pc.Expression | None = None
            if "index" in ids:
                start = ids["index"]
                expr = (pc.field("index") >= start) & (
                    pc.field("index") < start + expected
                )
            if "episode_index" in ids:
                ep_expr = pc.field("episode_index") == ids["episode_index"]
                expr = ep_expr if expr is None else (expr & ep_expr)
            if expr is not None:
                table = table.filter(expr)
        else:
            table = _empty_table(pf.schema_arrow, read_cols)
        if not _matches_frame_ids(table, ids):
            raise ValueError(
                f"Frame identifiers do not match {ids} in {self.file.path}"
            )
        return table


class _LeRobotFramesV1(DataModel):
    """Legacy `LeRobotFrames@v1` without `dataset_to_index`."""

    _version: ClassVar[int] = 1
    _modelstore_base_name: ClassVar[str] = "LeRobotFrames"
    _compat_target: ClassVar[type[DataModel]] = LeRobotFrames

    file: File
    start: int
    end: int
    dataset_from_index: int | None = None
    episode_index: int | None = None

    def _to_compat(self) -> LeRobotFrames:
        return LeRobotFrames(
            file=self.file,
            start=self.start,
            end=self.end,
            dataset_from_index=self.dataset_from_index,
            episode_index=self.episode_index,
        )


LeRobotFrames._compat_versions = (_LeRobotFramesV1,)


_FRAMES_TAG = arm_selector(LeRobotFrames)
_VIDEO_TAG = arm_selector(VideoFragment)
_SOURCE_JSON_KINDS = _col_json_kinds("source", LeRobotSource)
_FRAMES_JSON_KINDS = _col_json_kinds("frames", LeRobotFrames | None)
_VIDEO_JSON_KINDS = _col_json_kinds("video", VideoFragment | None)
_VIDEO_LEAF_COUNT = len(_VIDEO_JSON_KINDS)
_NONE_FRAMES = (None,) * len(_FRAMES_JSON_KINDS)
_NONE_VIDEO = (None,) * _VIDEO_LEAF_COUNT


def read_shard_schemas(
    shards: list[File],
) -> tuple[pa.Schema, dict[tuple[Any, ...], bytes], dict[tuple[str, str], int], int]:
    """Read Parquet footers of episode shards in parallel without scanning rows."""

    def _read(file: File) -> tuple[pa.Schema, bytes | None, int]:
        with open_uncached(file) as f:
            pf = pq.ParquetFile(f)
            cols = [c for c in pf.schema_arrow if not c.name.startswith("stats/")]
            md = pf.metadata
            meta = None
            if md.num_row_groups > 0:
                md.set_file_path("shard.parquet")
                buf = io.BytesIO()
                md.write_metadata_file(buf)
                meta = buf.getvalue()
            return pa.schema(cols), meta, md.num_rows

    with ThreadPoolExecutor(min(arrow.SCHEMA_READ_THREADS, len(shards))) as pool:
        res = list(pool.map(_read, shards))
    schemas = [s for s, _, _ in res]
    unified = _unify_schemas(schemas)
    shard_meta = {
        _shard_key(f): m
        for f, (_, m, _) in zip(shards, res, strict=True)
        if m is not None
    }
    row_offsets: dict[tuple[str, str], int] = {}
    offset = 0
    for f, (_, _, n) in zip(shards, res, strict=True):
        row_offsets[(f.source, f.path)] = offset
        offset += n
    return unified, shard_meta, row_offsets, offset


class _ShardMetaHandler(arrow._PartialReadHandler):
    def __init__(self, client: Any, file: File, meta: bytes):
        super().__init__(client, file, block_size=0)
        self._meta = meta

    def open_input_file(self, path):
        if path == "_metadata":
            return pa.BufferReader(self._meta)
        return super().open_input_file(path)


@dataclass
class CampaignSpec:
    """Per-campaign metadata carried by `LeRobotGenerator`."""

    source: LeRobotSource
    prefix: str
    data_path: str | None
    video_path: str | None
    tasks: dict[int, str]
    video_keys: tuple[str, ...]
    listing_table: str
    listing_source: str
    listing_columns: tuple[str, ...] = ()
    is_v2: bool = False
    chunks_size: int = 1000


class LeRobotGenerator(Generator):
    """Lazy generator reading LeRobot episode metadata."""

    filter: Any = None
    filter_columns: tuple[str, ...] = ()
    filter_types: tuple[tuple[str, type], ...] = ()

    def __init__(
        self,
        input_schema: pa.Schema,
        meta_cols: dict[str, str],
        all_video_keys: tuple[str, ...],
        campaigns: dict[str, CampaignSpec],
        shard_campaigns: dict[tuple[str, str], str],
        shard_meta: dict[tuple[Any, ...], bytes] | None = None,
        shard_row_offsets: dict[tuple[str, str], int] | None = None,
        missing: Literal["raise", "keep", "skip"] = "raise",
    ):
        super().__init__()
        self.input_schema = input_schema
        self.meta_cols = meta_cols
        self.columns = list(meta_cols.values())
        self.all_video_keys = all_video_keys
        self.campaigns = campaigns
        self.shard_campaigns = shard_campaigns
        self.shard_meta = shard_meta or {}
        self.shard_row_offsets = shard_row_offsets or {}
        self.missing = missing
        self.setup()

    def setup(self) -> None:
        self._read: dict[str, int] = {}
        self._skipped: dict[str, int] = {}
        self._seen_episodes: dict[str, set[int]] = {}
        self._file_cache: dict[tuple[str, str], tuple[Any, ...] | None] = {}
        self._video_cache: dict[tuple[str, str], tuple[Any, ...] | None] = {}
        self._source_cache: dict[str, tuple[Any, ...]] = {}
        self._listing_tables: dict[tuple[str, tuple[str, ...]], sa.Table] = {}
        self._validators: dict[str, Any] | None = None
        self._json_kinds_cache: dict[str, tuple[bool, ...]] = {}

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        for k in (
            "_read",
            "_skipped",
            "_seen_episodes",
            "_file_cache",
            "_video_cache",
            "_source_cache",
            "_listing_tables",
            "_validators",
            "_json_kinds_cache",
        ):
            state.pop(k, None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.setup()

    def teardown(self) -> None:
        for uri, skipped in self._skipped.items():
            if skipped:
                logger.warning(
                    "Skipped %d of %d episodes with missing files in '%s'",
                    skipped,
                    self._read.get(uri, skipped),
                    uri,
                )
        self.setup()

    def hash(self, include_body: bool = True) -> str:
        base = super().hash(include_body=include_body)
        return hashlib.sha256(f"{base}:missing={self.missing}".encode()).hexdigest()

    def narrow(self, request: ReadRequest) -> Narrowed["LeRobotGenerator"] | None:
        assert self.output is not None
        out, mc = self.output.values, self.meta_cols
        kept = kept_signals(out, request.columns)
        if not kept:
            s = self.input_schema
            pick = min(
                (k for k in mc if k in out),
                key=lambda k: arrow._read_width(s, [mc[k]]),
                default=None,
            )
            if pick is None:
                pick = next(iter(out))
            kept[pick] = out[pick]
        meta = {k: v for k, v in kept.items() if k in mc}
        pushed = None
        fields: dict[str, tuple[str, type]] = {}
        if request.terms:
            fields = filter_fields(self.input_schema, meta, mc)
            pushed = to_arrow_filter(request.terms, fields)
        if len(kept) == len(out) and pushed is None:
            return None
        proj = copy.copy(self)
        proj.setup()
        proj.columns = [mc[k] for k in meta]
        proj.output = SignalSchema(kept)
        pushed_terms: tuple[Any, ...] = ()
        if pushed is not None:
            proj.filter, proj.filter_columns, pushed_terms = pushed
            used_cols = set(proj.filter_columns)
            proj.filter_types = tuple(
                (raw, kind) for raw, kind in fields.values() if raw in used_cols
            )
        return Narrowed(proj, pushed_terms)

    def _open_shard(self, file: File):
        file._raise_if_deleted()
        if (meta := self.shard_meta.get(_shard_key(file))) is None:
            return arrow.file_dataset(file, {"format": "parquet"}, use_cache=False)
        client = file._catalog.get_client(file.source)  # type: ignore[union-attr]
        pfs = PyFileSystem(_ShardMetaHandler(client, file, meta))
        return pa_ds.parquet_dataset("_metadata", filesystem=pfs)

    def _holds_schema(self, schema: pa.Schema) -> bool:
        if not set(schema.names).issuperset(self.filter_columns):
            return False
        return all(
            (i := schema.get_field_index(col)) >= 0
            and filter_type_compatible(schema.field(i).type, kind)
            for col, kind in self.filter_types
        )

    def _get_validators(self) -> dict[str, Any]:
        if self._validators is None:
            assert self.output is not None
            out = self.output.values
            names = [self.meta_cols[k] for k in out if k in self.meta_cols]
            anns = [out[k] for k in out if k in self.meta_cols]
            self._validators = _model_validators(names, anns)
        return self._validators

    def _get_json_kinds(self, name: str, anno: Any) -> tuple[bool, ...]:
        if name not in self._json_kinds_cache:
            self._json_kinds_cache[name] = _col_json_kinds(name, anno)
        return self._json_kinds_cache[name]

    def _get_listing_table(self, warehouse: Any, camp: CampaignSpec) -> sa.Table:
        key = (camp.listing_table, camp.listing_columns)
        if key not in self._listing_tables:
            all_cols = warehouse.dataset_row_cls.listing_columns()
            if camp.listing_columns:
                allowed = set(camp.listing_columns)
                cols = [c for c in all_cols if c.name in allowed]
            else:
                cols = all_cols
            table = sa.Table(camp.listing_table, sa.MetaData(), *cols)
            if (
                getattr(getattr(warehouse.db, "dialect", None), "name", None)
                == "sqlite"
            ):
                idx_name = (
                    "ix_lr_"
                    + hashlib.sha256(camp.listing_table.encode()).hexdigest()[:16]
                    + "_src_path"
                )
                idx = sa.Index(idx_name, table.c.file__source, table.c.file__path)
                try:
                    warehouse.db.execute(sa.schema.CreateIndex(idx, if_not_exists=True))
                except Exception as exc:  # noqa: BLE001
                    logger.debug(
                        "Could not create listing lookup index %s: %s", idx_name, exc
                    )
            self._listing_tables[key] = table
        return self._listing_tables[key]

    def _lookup_listing_files(
        self, warehouse: Any, camp: CampaignSpec, paths: Sequence[str]
    ) -> dict[str, File]:
        table = self._get_listing_table(warehouse, camp)
        field_names = [c.name.removeprefix("file__") for c in table.columns]
        found: dict[str, File] = {}
        for start in range(0, len(paths), _LISTING_LOOKUP_BATCH):
            chunk = paths[start : start + _LISTING_LOOKUP_BATCH]
            stmt = sa.select(*table.columns).where(
                table.c.file__source == camp.listing_source,
                table.c.file__is_latest == sa.true(),
                table.c.file__path.in_(chunk),
            )
            for row in warehouse.dataset_rows_select(stmt):
                file_obj = File(**dict(zip(field_names, row, strict=True)))
                found[file_obj.path] = file_obj
        return found

    def _prefetch_batch_files(
        self,
        warehouse: Any,
        camp: CampaignSpec,
        n: int,
        ep_vals: list[Any],
        frame_cols: tuple[list[Any], ...],
        cam_cols: list[tuple[str, list[Any], list[Any], list[Any], list[Any]]],
        *,
        check_frames: bool,
        check_videos: bool,
    ) -> None:
        uri = camp.source.uri
        missing_data: set[str] = set()
        if check_frames and camp.data_path:
            chunks, files = frame_cols[1], frame_cols[2]
            for i in range(n):
                if _as_int(ep_vals[i]) is None:
                    continue
                c, fi = _as_int(chunks[i]), _as_int(files[i])
                if c is not None and fi is not None and c >= 0 and fi >= 0:
                    dpath = camp.data_path.format(**_path_coords(c, fi))
                    if (uri, dpath) not in self._file_cache:
                        missing_data.add(dpath)

        missing_videos: set[str] = set()
        if check_videos and camp.video_path:
            for k, chs, fls, _, _ in cam_cols:
                for i in range(n):
                    c, fi = _as_int(chs[i]), _as_int(fls[i])
                    if c is not None and fi is not None and c >= 0 and fi >= 0:
                        vpath = camp.video_path.format(
                            video_key=k, **_path_coords(c, fi)
                        )
                        if (uri, vpath) not in self._video_cache:
                            missing_videos.add(vpath)

        if not missing_data and not missing_videos:
            return

        full_paths = sorted(
            {camp.prefix + p for p in missing_data}
            | {camp.prefix + p for p in missing_videos}
        )
        found = self._lookup_listing_files(warehouse, camp, full_paths)
        for dpath in missing_data:
            data = found.get(camp.prefix + dpath)
            self._file_cache[(uri, dpath)] = flatten(data) if data is not None else None
        for vpath in missing_videos:
            vid = found.get(camp.prefix + vpath)
            self._video_cache[(uri, vpath)] = (
                flatten(vid.as_video_file()) if vid is not None else None
            )

    def _flat_data_file(
        self, warehouse: Any, camp: CampaignSpec, path: str
    ) -> tuple[Any, ...] | None:
        key = (camp.source.uri, path)
        if key not in self._file_cache:
            full_path = camp.prefix + path
            data = self._lookup_listing_files(warehouse, camp, [full_path]).get(
                full_path
            )
            self._file_cache[key] = flatten(data) if data is not None else None
        return self._file_cache[key]

    def _flat_video_file(
        self, warehouse: Any, camp: CampaignSpec, path: str
    ) -> tuple[Any, ...] | None:
        key = (camp.source.uri, path)
        if key not in self._video_cache:
            full_path = camp.prefix + path
            vid = self._lookup_listing_files(warehouse, camp, [full_path]).get(
                full_path
            )
            self._video_cache[key] = (
                flatten(vid.as_video_file()) if vid is not None else None
            )
        return self._video_cache[key]

    def _flat_source(self, camp: CampaignSpec) -> tuple[Any, ...]:
        uri = camp.source.uri
        if uri not in self._source_cache:
            self._source_cache[uri] = flatten(camp.source)
        return self._source_cache[uri]

    def _shard_columns(
        self,
        camp: CampaignSpec,
        phys_names: set[str],
        *,
        check_frames: bool,
        need_task: bool,
        check_videos: bool,
    ) -> list[str]:
        ctrl: list[str] = []
        if "episode_index" in phys_names:
            ctrl.append("episode_index")
        if check_videos and camp.is_v2 and "length" in phys_names:
            ctrl.append("length")
        if check_frames:
            ctrl.extend(c for c in _FRAME_CTRL_COLS if c in phys_names)
        if need_task:
            ctrl.extend(c for c in _TASK_CTRL_COLS if c in phys_names)
        if check_videos:
            ctrl.extend(
                c
                for k in camp.video_keys
                for col in _CAM_COLS
                if (c := f"videos/{k}/{col}") in phys_names
            )
        present_meta = [c for c in self.columns if c in phys_names]
        return list(dict.fromkeys((*present_meta, *ctrl)))

    def process(self, file: File) -> Iterator[pa.RecordBatch]:
        assert self.output is not None
        camp_uri = self.shard_campaigns[(file.source, file.path)]
        camp = self.campaigns[camp_uri]
        base_row = self.shard_row_offsets.get((file.source, file.path), 0)
        out = self.output.values

        need_frames_col = "frames" in out
        need_videos_col = "videos" in out and bool(self.all_video_keys)
        validate_all = self.missing in ("raise", "skip")
        check_frames = validate_all or need_frames_col or "issues" in out
        check_videos = (validate_all or need_videos_col or "issues" in out) and bool(
            camp.video_keys
        )

        dataset = (
            pa_ds.dataset(read_episode_jsonl(file))
            if camp.is_v2
            else self._open_shard(file)
        )
        with safe_closing(dataset) as ds:
            physical = ds.schema
            cols = self._shard_columns(
                camp,
                set(physical.names),
                check_frames=check_frames,
                need_task="task" in out,
                check_videos=check_videos,
            )
            kw: dict[str, Any] = {
                "batch_size": arrow.ArrowGenerator.DEFAULT_BATCH_SIZE,
                "batch_readahead": 1,
                "columns": cols,
            }
            push_filter = self.filter is not None and self._holds_schema(physical)
            if push_filter and not camp.is_v2:
                batches: Any = arrow.filter_batches(
                    ds, self.filter, self.filter_columns, **kw
                )
            else:
                if push_filter:
                    kw["filter"] = self.filter
                batches = arrow.read_batches(ds, None, **kw)

            warehouse = file._catalog.warehouse  # type: ignore[union-attr]
            seen_episodes = self._seen_episodes.setdefault(camp_uri, set())
            for start, batch in batches:
                if not batch.num_rows:
                    continue
                self._read[camp_uri] = self._read.get(camp_uri, 0) + batch.num_rows
                result = self._process_batch(
                    warehouse,
                    camp,
                    batch,
                    start,
                    base_row,
                    seen_episodes,
                    out,
                    check_frames=check_frames,
                    check_videos=check_videos,
                )
                if result is not None:
                    yield result

    def _process_batch(
        self,
        warehouse: Any,
        camp: CampaignSpec,
        batch: pa.RecordBatch,
        start: int | pa.Array,
        base_row: int,
        seen_episodes: set[int],
        out: dict[str, Any],
        *,
        check_frames: bool,
        check_videos: bool,
    ) -> pa.RecordBatch | None:
        collected = self._collect_rows(
            warehouse,
            camp,
            batch,
            start,
            base_row,
            seen_episodes,
            out,
            check_frames=check_frames,
            check_videos=check_videos,
        )
        if collected is None:
            return None
        keep_idx, uids, resolved_tasks, frame_rows, cam_rows, issues_list = collected
        kept_n = len(keep_idx)
        if kept_n < batch.num_rows:
            batch = batch.take(keep_idx)
        return self._build_batch(
            camp,
            batch,
            out,
            kept_n,
            uids,
            resolved_tasks,
            frame_rows,
            cam_rows,
            issues_list,
        )

    def _extract_ctrl_cols(
        self,
        camp: CampaignSpec,
        batch: pa.RecordBatch,
        *,
        check_frames: bool,
        need_task: bool,
        check_videos: bool,
    ) -> tuple[
        list[Any],
        tuple[list[Any], ...],
        tuple[list[Any], ...],
        list[tuple[str, list[Any], list[Any], list[Any], list[Any]]],
    ]:
        n = batch.num_rows
        bnames = set(batch.schema.names)

        def _col(name: str) -> list[Any]:
            return batch.column(name).to_pylist() if name in bnames else [None] * n

        ep_vals = _col("episode_index")
        task_cols = tuple(_col(c) for c in _TASK_CTRL_COLS) if need_task else ()
        if camp.is_v2:
            lengths = _col("length")
            chunks = [idx // camp.chunks_size for idx in ep_vals]
            zeros = [0] * n
            frame_cols: tuple[list[Any], ...] = (
                (lengths, chunks, ep_vals, zeros, lengths) if check_frames else ()
            )
            cams = []
            if check_videos:
                ends = [
                    v / camp.source.fps if _as_int(v) is not None and v > 0 else None
                    for v in lengths
                ]
                cams = [(k, chunks, ep_vals, zeros, ends) for k in camp.video_keys]
            return ep_vals, frame_cols, task_cols, cams
        frame_cols = tuple(_col(c) for c in _FRAME_CTRL_COLS) if check_frames else ()
        cam_cols: list[tuple[str, list[Any], list[Any], list[Any], list[Any]]] = (
            [
                (
                    k,
                    _col(f"videos/{k}/chunk_index"),
                    _col(f"videos/{k}/file_index"),
                    _col(f"videos/{k}/from_timestamp"),
                    _col(f"videos/{k}/to_timestamp"),
                )
                for k in camp.video_keys
            ]
            if check_videos
            else []
        )
        return ep_vals, frame_cols, task_cols, cam_cols

    def _collect_rows(
        self,
        warehouse: Any,
        camp: CampaignSpec,
        batch: pa.RecordBatch,
        start: int | pa.Array,
        base_row: int,
        seen_episodes: set[int],
        out: dict[str, Any],
        *,
        check_frames: bool,
        check_videos: bool,
    ):
        n = batch.num_rows
        need_uid, need_task, need_frames_col, need_issues = (
            "uid" in out,
            "task" in out,
            "frames" in out,
            "issues" in out,
        )
        need_videos_col = "videos" in out and bool(self.all_video_keys)
        ep_vals, frame_cols, task_cols, cam_cols = self._extract_ctrl_cols(
            camp,
            batch,
            check_frames=check_frames,
            need_task=need_task,
            check_videos=check_videos,
        )
        self._prefetch_batch_files(
            warehouse,
            camp,
            n,
            ep_vals,
            frame_cols,
            cam_cols,
            check_frames=check_frames,
            check_videos=check_videos,
        )
        row_idxs: Sequence[int] | None = None
        if need_uid:
            row_idxs = (
                range(base_row + start, base_row + start + n)
                if isinstance(start, int)
                else [base_row + idx for idx in start.to_pylist()]
            )

        keep_idx: list[int] = []
        uids: list[str] = []
        resolved_tasks: list[str | None] = []
        frame_rows: list[tuple[Any, ...]] = []
        cam_rows: dict[str, list[tuple[Any, ...]]] = (
            {k: [] for k in camp.video_keys} if need_videos_col else {}
        )
        issues_list: list[list[str]] = []
        missing_policy, uri = self.missing, camp.source.uri

        for i in range(n):
            ep_idx = _as_int(ep_vals[i])
            if ep_idx is not None:
                if ep_idx in seen_episodes:
                    raise ValueError(f"Duplicate episode_index {ep_idx} in {uri}")
                seen_episodes.add(ep_idx)

            issues: list[str] = []

            def record_missing(
                issue: str,
                *,
                exc_cls: type[Exception] = FileNotFoundError,
                _ep=ep_idx,
                _issues=issues,
            ) -> None:
                if missing_policy == "raise":
                    ep_label = _ep if _ep is not None else "?"
                    raise exc_cls(f"Episode {ep_label} in {uri}: {issue}")
                _issues.append(issue)

            frame_tuple = (
                self._resolve_frames_row(
                    warehouse,
                    camp,
                    ep_idx,
                    frame_cols[1][i],
                    frame_cols[2][i],
                    frame_cols[3][i],
                    frame_cols[4][i],
                    frame_cols[0][i],
                    record_missing,
                    need_frames_col,
                )
                if check_frames
                else _NONE_FRAMES
            )
            row_cams = [
                (
                    k,
                    self._resolve_video_row(
                        warehouse,
                        camp,
                        k,
                        chs[i],
                        fls[i],
                        ss[i],
                        es[i],
                        record_missing,
                        need_videos_col,
                    ),
                )
                for k, chs, fls, ss, es in cam_cols
            ]

            if issues and missing_policy == "skip":
                self._skipped[uri] = self._skipped.get(uri, 0) + 1
                continue

            keep_idx.append(i)
            if need_uid:
                assert row_idxs is not None
                uids.append(
                    f"{uri}:{ep_idx}"
                    if ep_idx is not None
                    else f"{uri}:row:{row_idxs[i]}"
                )
            if need_task:
                resolved_tasks.append(
                    _parse_task(
                        task_cols[0][i], task_cols[1][i], task_cols[2][i], camp.tasks
                    )
                )
            if need_frames_col:
                frame_rows.append(frame_tuple)
            if need_videos_col:
                for k, vtuple in row_cams:
                    cam_rows[k].append(vtuple)
            if need_issues:
                issues_list.append(issues)

        if not keep_idx:
            return None
        return keep_idx, uids, resolved_tasks, frame_rows, cam_rows, issues_list

    def _build_batch(
        self,
        camp: CampaignSpec,
        batch: pa.RecordBatch,
        out: dict[str, Any],
        kept_n: int,
        uids: list[str],
        resolved_tasks: list[str | None],
        frame_rows: list[tuple[Any, ...]],
        cam_rows: dict[str, list[tuple[Any, ...]]],
        issues_list: list[list[str]],
    ) -> pa.RecordBatch:
        aligned = _align_batch(batch, self.input_schema, self.columns)
        validators = self._get_validators()
        arrs: list[pa.Array] = []
        for name, anno in out.items():
            if name == "uid":
                arrs.append(pa.array(uids, type=pa.string()))
            elif name == "source":
                arrs.extend(self._source_arrays(camp, kept_n))
            elif name == "task":
                arrs.append(pa.array(resolved_tasks, type=pa.string()))
            elif name == "frames":
                arrs.extend(_rows_to_arrays(frame_rows, _FRAMES_JSON_KINDS))
            elif name == "videos" and self.all_video_keys:
                arrs.extend(self._video_arrays(cam_rows, kept_n))
            elif name == "issues":
                arrs.append(pa.array(issues_list, type=pa.list_(pa.string())))
            else:
                arrs.extend(
                    self._meta_arrays(
                        name, anno, aligned.column(self.meta_cols[name]), validators
                    )
                )
        names = [str(i) for i in range(len(arrs))]
        return pa.RecordBatch.from_arrays(arrs, names=names)

    def _source_arrays(self, camp: CampaignSpec, kept_n: int) -> list[pa.Array]:
        out: list[pa.Array] = []
        for val, is_json in zip(
            self._flat_source(camp), _SOURCE_JSON_KINDS, strict=True
        ):
            if val is None:
                out.append(pa.nulls(kept_n))
            elif is_json:
                out.append(pa.array([to_json_text(val)] * kept_n, type=pa.json_()))
            else:
                out.append(pa.array([val] * kept_n))
        return out

    def _video_arrays(
        self, cam_rows: dict[str, list[tuple[Any, ...]]], kept_n: int
    ) -> list[pa.Array]:
        out: list[pa.Array] = []
        for k in self.all_video_keys:
            if k not in cam_rows:
                out.extend(pa.nulls(kept_n) for _ in range(_VIDEO_LEAF_COUNT))
            else:
                out.extend(_rows_to_arrays(cam_rows[k], _VIDEO_JSON_KINDS))
        return out

    def _meta_arrays(
        self, name: str, anno: Any, col: pa.Array, validators: dict[str, Any]
    ) -> list[pa.Array]:
        raw = self.meta_cols[name]
        if pa.types.is_struct(col.type):
            vfn = validators[raw]
            vals = col.to_pylist(maps_as_pydicts="strict")
            flat_rows = [
                flatten_value(None if v is None else vfn(v), anno) for v in vals
            ]
            kinds = self._get_json_kinds(name, anno)
            return _rows_to_arrays(flat_rows, kinds)
        if raw in validators or _has_map(col.type):
            vals = col.to_pylist(maps_as_pydicts="strict")
            if (vfn := validators.get(raw)) is not None:
                vals = [None if v is None else vfn(v) for v in vals]
            return [_leaf_array(vals, is_json=True)]
        return [arrow._microseconds(col)]

    def _resolve_frames_row(
        self,
        warehouse: Any,
        camp: CampaignSpec,
        ep_idx: int | None,
        dc_chunk: Any,
        dc_file: Any,
        raw_from: Any,
        raw_to: Any,
        raw_len: Any,
        record_missing,
        keep_tuple: bool,
    ) -> tuple[Any, ...]:
        err: str | None = None
        exc_cls: type[Exception] = ValueError
        c, fi = _as_int(dc_chunk), _as_int(dc_file)
        if ep_idx is None:
            err = "missing_data: missing episode_index"
        elif not camp.data_path:
            err = "missing_data: missing data_path in meta/info.json"
        elif c is None or fi is None or c < 0 or fi < 0:
            err = "missing_data: missing shard coordinates"
        else:
            dpath = camp.data_path.format(**_path_coords(c, fi))
            flat_file = self._flat_data_file(warehouse, camp, dpath)
            from_idx = _as_int(raw_from)
            to_idx = _as_int(raw_to)
            ep_len = _as_int(raw_len)
            if flat_file is None:
                err, exc_cls = f"missing_data: {dpath}", FileNotFoundError
            elif (
                from_idx is None or to_idx is None or from_idx < 0 or to_idx <= from_idx
            ):
                err = (
                    "missing_data: invalid frame range "
                    f"[{raw_from}, {raw_to}) for {dpath}"
                )
            elif raw_len is not None and (
                ep_len is None or to_idx - from_idx != ep_len
            ):
                err = (
                    "missing_data: frame range "
                    f"[{from_idx}, {to_idx}) does not match "
                    f"length={raw_len!r} for {dpath}"
                )
            else:
                if not keep_tuple:
                    return _NONE_FRAMES
                bounds = (
                    (from_idx, to_idx, None, None)
                    if camp.is_v2
                    else (None, None, from_idx, to_idx)
                )
                return (_FRAMES_TAG, *flat_file, *bounds, ep_idx)
        assert err is not None
        record_missing(err, exc_cls=exc_cls)
        return _NONE_FRAMES

    def _resolve_video_row(
        self,
        warehouse: Any,
        camp: CampaignSpec,
        key: str,
        vc_chunk: Any,
        vc_file: Any,
        raw_start: Any,
        raw_end: Any,
        record_missing,
        keep_tuple: bool,
    ) -> tuple[Any, ...]:
        if not camp.video_path:
            record_missing(
                f"missing_video ({key}): missing video_path in meta/info.json",
                exc_cls=ValueError,
            )
            return _NONE_VIDEO
        c, fi = _as_int(vc_chunk), _as_int(vc_file)
        if c is None or fi is None or c < 0 or fi < 0:
            record_missing(
                f"missing_video ({key}): missing shard coordinates", exc_cls=ValueError
            )
            return _NONE_VIDEO
        vpath = camp.video_path.format(video_key=key, **_path_coords(c, fi))
        flat_vid = self._flat_video_file(warehouse, camp, vpath)
        if flat_vid is None:
            record_missing(f"missing_video ({key}): {vpath}")
            return _NONE_VIDEO
        s = _as_nonneg_float(raw_start)
        e = _as_nonneg_float(raw_end)
        if s is None or e is None or e < s:
            record_missing(
                f"missing_video ({key}): invalid timestamp range "
                f"[{raw_start}, {raw_end}) for {vpath}",
                exc_cls=ValueError,
            )
            return _NONE_VIDEO
        if not keep_tuple:
            return _NONE_VIDEO
        return (_VIDEO_TAG, *flat_vid, s, e)
