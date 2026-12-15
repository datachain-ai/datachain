import glob
import hashlib
import json
import logging
import math
import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import reduce
from types import UnionType
from typing import TYPE_CHECKING, Any, Literal, Union, cast, get_args, get_origin

from pydantic import AliasChoices

from datachain.fs.utils import path_to_fsspec_uri
from datachain.lib.data_model import dict_to_data_model
from datachain.lib.file import File, VideoFragment
from datachain.lib.lerobot import LeRobotFrames, LeRobotSource
from datachain.query import Session

if TYPE_CHECKING:
    import pyarrow as pa

    from .datachain import DataChain

logger = logging.getLogger("datachain")

# data_path and video_path come from the dataset, so format() gets only these
# fields, padded to 99 digits at most.
DATA_PATH_FIELD = re.compile(r"\{(?:chunk_index|file_index)(?::0?\d{0,2}d?)?\}")
VIDEO_PATH_FIELD = re.compile(
    r"\{(?:video_key|chunk_index|file_index)(?::0?\d{0,2}d?)?\}"
)
_BRACE_RANGE = re.compile(r"(?:[0-9]+\.\.[0-9]+|[A-Za-z]\.\.[A-Za-z])")
_ALLOWED_STORAGE_KWARGS = frozenset(
    {"anon", "client_config", "in_memory", "update", "versions"}
)


def _identity(file: File) -> tuple[str, str, str, int]:
    return file.path, file.etag, file.version, file.size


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


def _coords(row: dict[str, Any], prefix: str) -> tuple[int, int] | None:
    c = _as_int(row.get(prefix + "chunk_index"))
    i = _as_int(row.get(prefix + "file_index"))
    return None if c is None or i is None or c < 0 or i < 0 else (c, i)


def _format_path(
    info: dict[str, Any], key: str, coords: tuple[int, int], video_key: str = ""
) -> str | None:
    if not (tmpl := info.get(key)):
        return None
    c, i = coords
    return tmpl.format(video_key=video_key, chunk_index=c, file_index=i)


def _parse_task(row: dict[str, Any], tasks: dict[int, str]) -> str | None:
    task = row.get("tasks")
    if isinstance(task, list):
        task = next((t for t in task if t is not None), None)
    if task is None:
        task = row.get("task")
    if task is None:
        task = row.get("task_index")
    if (idx := _as_int(task)) is not None:
        return tasks.get(idx)
    return task if isinstance(task, str) else None


def _load_tasks(raw: bytes) -> dict[int, str]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    tasks: dict[int, str] = {}
    for r in pq.read_table(pa.BufferReader(raw)).to_pylist():
        t = r.get("task")
        if t is None:
            t = r.get("__index_level_0__")
        if isinstance(t, str) and (idx := _as_int(r.get("task_index"))) is not None:
            tasks[idx] = t
    return tasks


def _open(file: File):
    """Open a listed file uncached, failing if it changed since listing.

    Each read fetches only the bytes asked for: the Parquet columns, not the stats.
    """
    client = file._catalog.get_client(file.source)  # type: ignore[union-attr]
    return client.open_object(file, use_cache=False, block_size=0)


def _normalize_root_uri(p: str | os.PathLike[str]) -> str:
    uri = path_to_fsspec_uri(os.fspath(p))
    scheme, sep, rest = uri.partition("://")
    if sep:
        return f"{scheme}://{rest.rstrip('/') or '/'}"
    return uri


def _has_brace_pattern(pattern: str) -> bool:
    """Detect brace expansion syntax (`{a,b}`, `{1..3}`, `{a..z}`) without expanding."""
    start = 0
    while (open_ := pattern.find("{", start)) >= 0:
        start = open_ + 1
        depth, has_comma = 0, False
        for close in range(open_, len(pattern)):
            ch = pattern[close]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if not depth:
                    break
            elif ch == "," and depth == 1:
                has_comma = True
        else:
            continue
        if has_comma or _BRACE_RANGE.fullmatch(pattern[open_ + 1 : close]):
            return True
    return False


def _videos_model(keys: list[str]):
    if not keys:
        return None
    digest = hashlib.sha256(json.dumps(keys).encode()).hexdigest()[:8]
    return dict_to_data_model(
        f"LeRobotVideos_{digest}",
        dict.fromkeys(keys, cast("Any", VideoFragment | None)),
    )


def _normalize_arrow_type(arrow_type: "pa.DataType") -> "pa.DataType":
    import pyarrow as pa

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


def _unify_schemas(schemas: list["pa.Schema"]) -> "pa.Schema":
    import pyarrow as pa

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


def _align_table(table: "pa.Table", target: "pa.Schema") -> "pa.Table":
    import pyarrow as pa

    cols = []
    for field in target:
        if field.name not in table.column_names:
            cols.append(pa.nulls(len(table), type=field.type))
        else:
            col = table.column(field.name)
            if col.type != field.type:
                try:
                    col = col.cast(field.type)
                except pa.ArrowException as exc:
                    raise ValueError(
                        f"Cannot cast episode metadata column {field.name!r} "
                        f"from {col.type} to {field.type}: {exc}"
                    ) from exc
            cols.append(col)
    return pa.table(cols, schema=target)


def _annotation_signature(ann: Any) -> Any:
    from datachain.lib.model_store import ModelStore

    origin = get_origin(ann)
    if origin in (Union, UnionType):
        return ["union", sorted(repr(_annotation_signature(a)) for a in get_args(ann))]
    if origin is list:
        args = get_args(ann)
        return ["list", _annotation_signature(args[0]) if args else None]
    if origin is dict:
        args = get_args(ann)
        return ["dict", [_annotation_signature(a) for a in args]]
    if ModelStore.is_pydantic(ann):
        return [
            "model",
            [
                (fname, _annotation_signature(finfo.annotation))
                for fname, finfo in ann.model_fields.items()
            ],
        ]
    return getattr(ann, "__qualname__", repr(ann))


def _make_models_optional(ann: Any, *, wrap_top: bool = False) -> Any:
    from datachain.lib.model_store import ModelStore

    origin = get_origin(ann)
    if origin in (Union, UnionType):
        args = get_args(ann)
        has_none = type(None) in args
        non_none = [_make_models_optional(a) for a in args if a is not type(None)]
        rebuilt = reduce(lambda a, b: a | b, non_none)
        return rebuilt | None if (has_none or wrap_top) else rebuilt
    if origin is list:
        args = get_args(ann)
        if args:
            elem = _make_models_optional(args[0], wrap_top=False)
            return list[elem]  # type: ignore[valid-type]
        return ann
    if ModelStore.is_pydantic(ann):
        fields: dict[str, Any] = {}
        orig_names: list[str] = []
        changed = False
        for fname, finfo in ann.model_fields.items():
            va = finfo.validation_alias
            orig = (
                str(va.choices[-1])
                if isinstance(va, AliasChoices) and va.choices
                else (finfo.alias or fname)
            )
            new_ann = _make_models_optional(finfo.annotation, wrap_top=True)
            if new_ann != finfo.annotation:
                changed = True
            fields[fname] = new_ann
            orig_names.append(orig)
        is_arrow = ann.__name__.startswith("ArrowDataModel_")
        if changed or is_arrow:
            sig = [
                (k, orig, _annotation_signature(v))
                for (k, v), orig in zip(fields.items(), orig_names, strict=True)
            ]
            digest = hashlib.sha256(json.dumps(sig).encode()).hexdigest()[:8]
            model_name = f"{ann.__name__}_{digest}" if is_arrow else ann.__name__
            model = dict_to_data_model(model_name, fields, original_names=orig_names)
        else:
            model = ann
        return model | None if wrap_top else model
    return ann


def _build_model_validator(ann: Any):
    from datachain.lib.model_store import ModelStore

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


@dataclass
class _Campaign:
    source: LeRobotSource
    info: dict[str, Any]
    prefix: str
    tasks: dict[int, str]
    table: "pa.Table"
    meta_schema: "pa.Schema"
    files: dict[str, File]
    offsets: dict[tuple[int, int], int]

    @property
    def video_keys(self) -> list[str]:
        return [k for k, f in self.info["features"].items() if f["dtype"] == "video"]


def _resolve_markers(uri: str, listing: "DataChain"):
    from .datachain import C

    p = C("file.path")
    globs = (p.glob(f"*meta/{n}") for n in ("info.json", "tasks.parquet", "stats.json"))
    markers = cast(
        "list[File]",
        listing.filter(reduce(lambda a, b: a | b, globs)).to_values("file"),
    )
    found = {path_to_fsspec_uri(f.get_fs_path()): f for f in markers}
    base = uri.rstrip("/")
    if f"{base}/meta/info.json" not in found:
        roots = [
            "file:///" if (r := u[:-15]) == "file://" else r
            for u in found
            if u.endswith("/meta/info.json")
        ]
        if len(roots) != 1:
            raise ValueError(
                f"Expected one meta/info.json under '{uri}', found {len(roots)}"
            )
        uri = roots[0]
        base = uri.rstrip("/")
    return (
        uri,
        found[f"{base}/meta/info.json"],
        found.get(f"{base}/meta/tasks.parquet"),
        found.get(f"{base}/meta/stats.json"),
    )


def _validate_info(uri: str, info: dict[str, Any]) -> str:
    version = info.get("codebase_version")
    if not str(version).startswith("v3."):
        raise ValueError(f"'{uri}' is LeRobot {version}, only v3 is supported")
    for field_name, pattern, allowed in (
        ("data_path", DATA_PATH_FIELD, "{chunk_index} and {file_index}"),
        (
            "video_path",
            VIDEO_PATH_FIELD,
            "{video_key}, {chunk_index} and {file_index}",
        ),
    ):
        tmpl = info.get(field_name) or ""
        rest = pattern.sub("", tmpl)
        if "{" in rest or "}" in rest:
            raise ValueError(
                f"'{uri}' has an unsupported {field_name} '{tmpl}': only {allowed} "
                "can be used, padded like {chunk_index:03d}"
            )
    return str(version)


def _load_campaign(uri: str, listing: "DataChain") -> _Campaign:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from .datachain import C

    uri, marker, tasks_file, stats_file = _resolve_markers(uri, listing)
    prefix = marker.path.removesuffix("meta/info.json")
    with _open(marker) as stream:
        info = json.load(stream)
    version = _validate_info(uri, info)
    tasks: dict[int, str] = {}
    if tasks_file is not None:
        with _open(tasks_file) as stream:
            tasks = _load_tasks(stream.read())

    shard_filter = C("file.path").glob(glob.escape(prefix) + "meta/episodes/*.parquet")
    shards = cast(
        "list[File]",
        listing.filter(shard_filter).order_by("file.path").to_values("file"),
    )
    if not shards:
        raise ValueError(f"No meta/episodes/ parquet files under '{uri}'")

    tables = []
    for shard in shards:
        with _open(shard) as stream:
            pf = pq.ParquetFile(stream)
            cols = [c for c in pf.schema_arrow.names if not c.startswith("stats/")]
            tables.append(pf.read(columns=cols))
    shard_schema = _unify_schemas([t.schema.remove_metadata() for t in tables])
    table = pa.concat_tables([_align_table(t, shard_schema) for t in tables])

    meta_cols = [c for c in table.column_names if not c.startswith("videos/")]
    meta_schema = table.select(meta_cols).schema.remove_metadata()

    video_keys = [k for k, f in info["features"].items() if f["dtype"] == "video"]
    coord_cols = [
        c
        for c in table.column_names
        if c
        in (
            "dataset_from_index",
            "dataset_to_index",
            "data/chunk_index",
            "data/file_index",
        )
        or (c.startswith("videos/") and c.endswith(("/chunk_index", "/file_index")))
    ]
    offsets: dict[tuple[int, int], int] = {}
    referenced: set[str] = set()
    for row in table.select(coord_cols).to_pylist():
        if dc := _coords(row, "data/"):
            if (p := _format_path(info, "data_path", dc)) is not None:
                referenced.add(prefix + p)
            from_idx = _as_int(row.get("dataset_from_index"))
            to_idx = _as_int(row.get("dataset_to_index"))
            if from_idx is not None and to_idx is not None and 0 <= from_idx <= to_idx:
                offsets[dc] = min(from_idx, offsets.get(dc, from_idx))
        for k in video_keys:
            if (vc := _coords(row, f"videos/{k}/")) and (
                p := _format_path(info, "video_path", vc, k)
            ) is not None:
                referenced.add(prefix + p)

    files: dict[str, File] = {}
    ordered = sorted(referenced)
    for i in range(0, len(ordered), 500):
        batch = ordered[i : i + 500]
        matched = cast(
            "list[File]", listing.filter(C("file.path").in_(batch)).to_values("file")
        )
        for f in matched:
            files[f.path] = f

    source = LeRobotSource(
        uri=uri,
        name=uri.rstrip("/").rsplit("/", 1)[-1],
        robot_type=info.get("robot_type"),
        fps=info["fps"],
        codebase_version=version,
        features_json=json.dumps(info["features"], sort_keys=True),
        tasks_file=tasks_file,
        stats_file=stats_file,
    )
    return _Campaign(
        source=source,
        info=info,
        prefix=prefix,
        tasks=tasks,
        table=table,
        meta_schema=meta_schema,
        files=files,
        offsets=offsets,
    )


def _resolve_episode_frames(
    campaign: _Campaign,
    raw: dict[str, Any],
    ep_idx: int | None,
    record_missing,
) -> LeRobotFrames | None:
    if ep_idx is None:
        record_missing("missing_data: missing episode_index", exc_cls=ValueError)
        return None
    if not campaign.info.get("data_path"):
        record_missing(
            "missing_data: missing data_path in meta/info.json", exc_cls=ValueError
        )
        return None
    if (dc := _coords(raw, "data/")) is None:
        record_missing("missing_data: missing shard coordinates", exc_cls=ValueError)
        return None
    dpath = _format_path(campaign.info, "data_path", dc)
    data = campaign.files.get(campaign.prefix + dpath) if dpath else None
    if data is None:
        record_missing(f"missing_data: {dpath}")
        return None
    from_idx = _as_int(raw.get("dataset_from_index"))
    to_idx = _as_int(raw.get("dataset_to_index"))
    raw_len = raw.get("length")
    ep_len = _as_int(raw_len)
    if (
        from_idx is None
        or to_idx is None
        or from_idx < 0
        or to_idx <= from_idx
        or dc not in campaign.offsets
    ):
        err = (
            "missing_data: invalid frame range "
            f"[{raw.get('dataset_from_index')}, "
            f"{raw.get('dataset_to_index')}) for {dpath}"
        )
    elif raw_len is not None and (ep_len is None or to_idx - from_idx != ep_len):
        err = (
            "missing_data: frame range "
            f"[{from_idx}, {to_idx}) does not match length={raw_len!r} for {dpath}"
        )
    else:
        off = campaign.offsets[dc]
        return LeRobotFrames(
            file=data,
            start=from_idx - off,
            end=to_idx - off,
            dataset_from_index=from_idx,
            episode_index=ep_idx,
        )
    record_missing(err, exc_cls=ValueError)
    return None


def _resolve_episode_videos(
    campaign: _Campaign,
    raw: dict[str, Any],
    keys: Sequence[str],
    record_missing,
) -> dict[str, VideoFragment | None]:
    cameras: dict[str, VideoFragment | None] = {}
    for k in keys:
        pfx = f"videos/{k}/"
        if not campaign.info.get("video_path"):
            record_missing(
                f"missing_video ({k}): missing video_path in meta/info.json",
                exc_cls=ValueError,
            )
            continue
        if (vc := _coords(raw, pfx)) is None:
            record_missing(
                f"missing_video ({k}): missing shard coordinates", exc_cls=ValueError
            )
            continue
        vpath = _format_path(campaign.info, "video_path", vc, k)
        vid = campaign.files.get(campaign.prefix + vpath) if vpath else None
        if vid is None:
            record_missing(f"missing_video ({k}): {vpath}")
            continue
        s = _as_nonneg_float(raw.get(pfx + "from_timestamp"))
        e = _as_nonneg_float(raw.get(pfx + "to_timestamp"))
        if s is None or e is None or e < s:
            record_missing(
                f"missing_video ({k}): invalid timestamp range "
                f"[{raw.get(pfx + 'from_timestamp')}, "
                f"{raw.get(pfx + 'to_timestamp')}) for {vpath}",
                exc_cls=ValueError,
            )
            continue
        cameras[k] = VideoFragment(video=vid.as_video_file(), start=s, end=e)
    return cameras


def _campaign_records(
    campaign: _Campaign,
    meta_schema: "pa.Schema",
    col_map: list[tuple[str, str]],
    validators: dict[str, Any],
    videos_model: Any,
    missing: Literal["raise", "keep", "skip"],
) -> list[dict[str, Any]]:
    ctrl_cols = [
        c
        for c in campaign.table.column_names
        if c
        in (
            "episode_index",
            "length",
            "tasks",
            "task",
            "task_index",
            "data/chunk_index",
            "data/file_index",
            "dataset_from_index",
            "dataset_to_index",
        )
        or c.startswith("videos/")
    ]
    raw_rows = (
        campaign.table.select(ctrl_cols).to_pylist(maps_as_pydicts="strict")
        if ctrl_cols
        else [{} for _ in range(campaign.table.num_rows)]
    )
    meta_rows = (
        _align_table(campaign.table, meta_schema).to_pylist(maps_as_pydicts="strict")
        if len(meta_schema)
        else [{} for _ in range(campaign.table.num_rows)]
    )
    keys = campaign.video_keys
    records: list[dict[str, Any]] = []
    seen_episodes: set[int] = set()
    skipped = 0

    for idx, (raw, meta) in enumerate(zip(raw_rows, meta_rows, strict=True)):
        issues: list[str] = []
        ep_idx = _as_int(raw.get("episode_index"))
        if ep_idx is not None:
            if ep_idx in seen_episodes:
                raise ValueError(
                    f"Duplicate episode_index {ep_idx} in {campaign.source.uri}"
                )
            seen_episodes.add(ep_idx)

        def record_missing(
            issue: str,
            *,
            exc_cls: type[Exception] = FileNotFoundError,
            _ep=ep_idx,
            _issues=issues,
        ) -> None:
            if missing == "raise":
                ep_label = _ep if _ep is not None else "?"
                raise exc_cls(f"Episode {ep_label} in {campaign.source.uri}: {issue}")
            _issues.append(issue)

        frames = _resolve_episode_frames(campaign, raw, ep_idx, record_missing)
        cameras = _resolve_episode_videos(campaign, raw, keys, record_missing)
        if issues and missing == "skip":
            skipped += 1
            continue

        uid = (
            f"{campaign.source.uri}:{ep_idx}"
            if ep_idx is not None
            else f"{campaign.source.uri}:row:{idx}"
        )
        record: dict[str, Any] = {
            "uid": uid,
            "source": campaign.source,
            "task": _parse_task(raw, campaign.tasks),
            "frames": frames,
            "issues": issues,
        }
        if videos_model is not None:
            record["videos"] = videos_model(**cameras)
        for col, orig in col_map:
            val = meta[orig]
            if val is not None and (validate := validators.get(orig)) is not None:
                val = validate(val)
            record[col] = val
        records.append(record)

    if skipped:
        logger.warning(
            "Skipped %d of %d episodes with missing files in '%s'",
            skipped,
            len(raw_rows),
            campaign.source.uri,
        )
    return records


def read_lerobot(
    path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    session: Session | None = None,
    settings: dict | None = None,
    *,
    missing: Literal["raise", "keep", "skip"] = "raise",
    **kwargs: Any,
) -> "DataChain":
    """Generate a chain with one row per episode of a LeRobot v3 dataset.

    Each row holds a unique `uid`, campaign metadata (`source`: `LeRobotSource`),
    resolved `task` (first entry of `tasks`, else `task`, else `task_index` from
    `meta/tasks.parquet`), lazy per-frame data (`frames`: `LeRobotFrames`),
    per-camera `VideoFragment` signals under `videos` (omitted when the dataset has
    no cameras; `source.video_fields_json` maps camera keys to field names), any
    missing-asset diagnostics in `issues`, and episode metadata from
    `meta/episodes/` (excluding `stats/*` and `videos/*`).

    Only `meta/` files (`meta/info.json`, `meta/tasks.parquet`, and
    `meta/episodes/*.parquet`) are read upfront; video and per-frame data parquet
    files are opened lazily when accessed.

    Parameters:
        path: Dataset path(s), e.g. `"s3://bucket/campaign_a/"` or
            `["s3://bucket/a/", "s3://bucket/b/"]`. Glob and brace patterns are
            not supported.
        session: Session to use for the chain.
        settings: Settings to use for the chain.
        missing: How to handle episodes with missing data or video files:
            `"raise"` (default) raises `FileNotFoundError` (or `ValueError` for
            corrupt bounds); `"keep"` keeps the row with `None` in the missing
            field and records a description in `issues`; `"skip"` drops the row
            with a warning.
        kwargs: Storage options forwarded to `read_storage` (`anon`, `client_config`,
            `in_memory`, `update`, `versions`; `versions="all"`, `delta=True`, and
            `delta_*` are not supported).

    Example:
        ```py
        import datachain as dc

        chain = dc.read_lerobot(
            ["s3://bucket/campaign_a/", "s3://bucket/campaign_b/"],
            anon=True,
        )
        chain.filter(dc.C("length") > 100).show(5)
        ```
    """
    from datachain.lib.arrow import schema_to_output
    from datachain.lib.utils import unique_name

    from .records import read_records
    from .storage import read_storage

    if missing not in ("keep", "skip", "raise"):
        raise ValueError(f"Invalid missing policy: {missing!r}")
    delta = kwargs.pop("delta", False)
    if delta is not False or any(k.startswith("delta_") for k in kwargs):
        raise ValueError(
            "delta is not supported by read_lerobot(); save the chain and use "
            "read_dataset(..., delta=True, delta_on='uid') for incremental processing"
        )
    if bad_kw := sorted(k for k in kwargs if k not in _ALLOWED_STORAGE_KWARGS):
        raise ValueError(f"Unsupported keyword arguments: {', '.join(bad_kw)}")
    if kwargs.get("versions") == "all":
        raise ValueError("versions='all' is not supported by read_lerobot()")

    paths = [path] if isinstance(path, (str, os.PathLike)) else path
    roots = sorted({_normalize_root_uri(p) for p in paths})
    if not roots:
        raise ValueError("At least one LeRobot campaign root is required")
    for root in roots:
        if glob.has_magic(root) or _has_brace_pattern(root):
            raise ValueError(
                f"Glob and brace patterns are not supported in read_lerobot(): {root!r}"
            )

    campaigns: dict[str, _Campaign] = {}
    configs: dict[str, Any] = {}
    result_session: Session | None = None
    for root in roots:
        listing = read_storage(
            root if root.endswith("/") else root + "/",
            session=session,
            settings=settings,
            **kwargs,
        )
        campaign = _load_campaign(root, listing)
        if campaign.source.uri in campaigns:
            continue
        campaigns[campaign.source.uri] = campaign
        configs.update(listing.session.catalog.source_client_configs)
        if result_session is None:
            result_session = listing.session

    assert result_session is not None
    result_session.catalog.source_client_configs.update(configs)

    meta_schema = _unify_schemas([c.meta_schema for c in campaigns.values()])
    meta_out, meta_names = schema_to_output(meta_schema)
    keys = sorted({k for c in campaigns.values() for k in c.video_keys})
    videos_model = _videos_model(keys)
    if videos_model is not None:
        aliases = videos_model._model_fields_by_aliases()
        for campaign in campaigns.values():
            mapping = {k: aliases[k][0] for k in campaign.video_keys}
            campaign.source = campaign.source.model_copy(
                update={"video_fields_json": json.dumps(mapping, sort_keys=True)}
            )

    output: dict[str, Any] = {
        "uid": str,
        "source": LeRobotSource,
        "task": str | None,
        "frames": LeRobotFrames | None,
    }
    if videos_model is not None:
        output["videos"] = videos_model
    output["issues"] = list[str]
    reserved = set(output) | {"sys"}
    col_map: list[tuple[str, str]] = []
    normalized_anns: list[Any] = []
    for norm_name, orig_name in zip(meta_out, meta_names, strict=True):
        col = (
            unique_name(norm_name, reserved | meta_out.keys())
            if norm_name in reserved
            else norm_name
        )
        reserved.add(col)
        ann = _make_models_optional(meta_out[norm_name], wrap_top=True)
        output[col] = ann
        col_map.append((col, orig_name))
        normalized_anns.append(ann)

    validators = _model_validators(meta_names, normalized_anns)
    records = [
        rec
        for campaign in campaigns.values()
        for rec in _campaign_records(
            campaign, meta_schema, col_map, validators, videos_model, missing
        )
    ]
    return read_records(
        records,
        output,
        session=result_session,
        settings=settings,
    )
