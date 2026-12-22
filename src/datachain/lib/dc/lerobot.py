import glob
import hashlib
import json
import math
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import reduce
from types import UnionType
from typing import TYPE_CHECKING, Any, Literal, Union, cast, get_args, get_origin

from pydantic import AliasChoices

from datachain.fs.utils import path_to_fsspec_uri
from datachain.lib.data_model import dict_to_data_model
from datachain.lib.file import File, VideoFragment
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.utils import assert_unique_export_columns
from datachain.query import Session
from datachain.query.schema import DEFAULT_DELIMITER

if TYPE_CHECKING:
    import pyarrow as pa

    from datachain.lib.lerobot import CampaignSpec

    from .datachain import DataChain

_PATH_FIELD = re.compile(r"\{([a-z_]+)(?::(0?[0-9]{0,2}d?))?\}")
_MARKERS = (
    "info.json",
    "episodes.jsonl",
    "tasks.parquet",
    "tasks.jsonl",
    "stats.json",
    "episodes_stats.jsonl",
    "modality.json",
)
_BRACE_RANGE = re.compile(r"(?:[0-9]+\.\.[0-9]+|[A-Za-z]\.\.[A-Za-z])")
_ALLOWED_STORAGE_KWARGS = frozenset(
    {"anon", "client_config", "in_memory", "update", "versions"}
)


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


@dataclass
class _LoadedCampaign:
    listing: "DataChain"
    shards: list[File]
    spec: "CampaignSpec"
    meta_schema: "pa.Schema"
    shard_meta: dict[tuple[Any, ...], bytes]
    row_offsets: dict[tuple[str, str], int]


def _resolve_markers(uri: str, listing: "DataChain"):
    from .datachain import C

    p = C("file.path")
    globs = (p.glob(f"*meta/{n}") for n in _MARKERS)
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
    return uri, {
        name: found[f"{base}/meta/{name}"]
        for name in _MARKERS
        if f"{base}/meta/{name}" in found
    }


def _validate_info(uri: str, info: dict[str, Any]) -> str:
    version = str(info.get("codebase_version"))
    if version.startswith("v3."):
        indices = ("chunk_index", "file_index")
    elif re.fullmatch(r"v2\.[01](?:\.\d+)?", version):
        indices = ("episode_chunk", "episode_index")
        size = info.get("chunks_size", 1000)
        if type(size) is not int or size <= 0:
            raise ValueError(
                f"Invalid chunks_size in '{uri}': expected a positive integer"
            )
        fps = info.get("fps")
        if (
            not isinstance(fps, (int, float))
            or isinstance(fps, bool)
            or not 0 < fps < math.inf
        ):
            raise ValueError(
                f"Invalid fps in '{uri}': expected a positive finite number"
            )
    else:
        raise ValueError(
            f"Unsupported LeRobot {version} in '{uri}': expected v2.0, v2.1 or v3.x"
        )
    for name in ("data_path", "video_path"):
        tmpl = info.get(name)
        if tmpl in (None, ""):
            continue
        if not isinstance(tmpl, str):
            raise ValueError(f"'{uri}' has an unsupported {name} {tmpl!r}")  # noqa: TRY004
        expected = {*indices, *(["video_key"] if name == "video_path" else [])}
        fields = _PATH_FIELD.findall(tmpl)
        keys = {key for key, _ in fields}
        if (
            not keys <= expected
            or (version.startswith("v2.") and keys != expected)
            or any(spec for key, spec in fields if key == "video_key")
            or re.search(r"[{}]", _PATH_FIELD.sub("", tmpl))
        ):
            raise ValueError(f"'{uri}' has an unsupported {name} {tmpl!r}")
    return version


def _load_campaign(uri: str, listing: "DataChain") -> _LoadedCampaign:
    import pyarrow as pa

    from datachain.lib.lerobot import (
        CampaignSpec,
        LeRobotSource,
        _load_tasks,
        open_uncached,
        read_episode_jsonl,
        read_shard_schemas,
    )

    from .datachain import C

    uri, markers = _resolve_markers(uri, listing)
    marker = markers["info.json"]
    prefix = marker.path.removesuffix("meta/info.json")
    with open_uncached(marker) as stream:
        info = json.load(stream)
    version = _validate_info(uri, info)
    v2 = version.startswith("v2.")
    tasks_file = markers.get("tasks.jsonl" if v2 else "tasks.parquet")
    tasks: dict[int, str] = {}
    if tasks_file is not None:
        with open_uncached(tasks_file) as stream:
            tasks = _load_tasks(stream.read(), tasks_file.path)

    video_keys = tuple(k for k, f in info["features"].items() if f["dtype"] == "video")
    if v2:
        if "episodes.jsonl" not in markers:
            raise ValueError(f"Missing meta/episodes.jsonl under '{uri}'")
        shards = [markers["episodes.jsonl"]]
        episodes = read_episode_jsonl(shards[0])
        unified, count = episodes.schema, len(episodes)
        shard_meta: dict[tuple[Any, ...], bytes] = {}
        row_offsets: dict[tuple[str, str], int] = {}
    else:
        shard_prefix = prefix + "meta/episodes/"
        p = C("file.path")
        discovered = cast(
            "list[File]",
            listing.filter(p.glob(glob.escape(shard_prefix) + "*.parquet")).to_values(
                "file"
            ),
        )
        shards = sorted(
            (
                f
                for f in discovered
                if f.path.startswith(shard_prefix) and f.path.endswith(".parquet")
            ),
            key=lambda f: f.path,
        )
        if not shards:
            raise ValueError(f"No meta/episodes/ parquet files under '{uri}'")
        unified, shard_meta, row_offsets, count = read_shard_schemas(shards)
    meta_schema = pa.schema(
        [f for f in unified if not f.name.startswith(("videos/", "stats/"))]
    ).remove_metadata()

    step = listing._query.starting_step
    assert step is not None
    warehouse = listing.session.catalog.warehouse
    listing_table = warehouse.dataset_table_name(step.dataset, step.dataset_version)
    stored_schema = step.dataset.get_schema(step.dataset_version)
    listing_columns = tuple(
        c.name
        for c in warehouse.dataset_row_cls.listing_columns()
        if c.name in stored_schema
    )

    declared = info.get("total_episodes")
    total = count if type(declared) is int and declared == count else None
    source = LeRobotSource(
        uri=uri,
        name=uri.rstrip("/").rsplit("/", 1)[-1],
        robot_type=info.get("robot_type"),
        fps=info["fps"],
        codebase_version=version,
        features_json=json.dumps(info["features"], sort_keys=True),
        tasks_file=tasks_file,
        stats_file=markers.get("stats.json"),
        episodes_stats_file=markers.get("episodes_stats.jsonl"),
        modality_file=markers.get("modality.json"),
        total_episodes=total,
    )
    spec = CampaignSpec(
        source=source,
        prefix=prefix,
        data_path=info.get("data_path"),
        video_path=info.get("video_path"),
        tasks=tasks,
        video_keys=video_keys,
        listing_table=listing_table,
        listing_source=marker.source,
        listing_columns=listing_columns,
        is_v2=v2,
        chunks_size=info.get("chunks_size", 1000) if v2 else 1000,
    )
    return _LoadedCampaign(
        listing=listing,
        shards=shards,
        spec=spec,
        meta_schema=meta_schema,
        shard_meta=shard_meta,
        row_offsets=row_offsets,
    )


def _select_shards(listing: "DataChain", shards: list[File]) -> "DataChain":
    from .datachain import C

    paths = [f.path for f in shards]
    preds: list[Any] = [
        C("file.path").in_(paths[i : i + 500]) for i in range(0, len(paths), 500)
    ]
    return listing.filter(reduce(lambda a, b: a | b, preds))


def _validate_read_args(
    path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    missing: Literal["raise", "keep", "skip"],
    kwargs: dict[str, Any],
) -> list[str]:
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
    return roots


def read_lerobot(
    path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    session: Session | None = None,
    settings: dict | None = None,
    *,
    missing: Literal["raise", "keep", "skip"] = "raise",
    **kwargs: Any,
) -> "DataChain":
    """Generate a chain with one row per episode of a LeRobot v2.0, v2.1 or v3 dataset.

    Each row holds a unique `uid`, campaign metadata (`source`: `LeRobotSource`),
    resolved `task` (first entry of `tasks`, else `task`, else `task_index` from
    the task metadata), lazy per-frame data (`frames`: `LeRobotFrames`),
    per-camera `VideoFragment` signals under `videos` (omitted when the dataset has
    no cameras; `source.video_fields_json` maps camera keys to field names), any
    missing-asset diagnostics in `issues`, and episode metadata columns
    (excluding `stats/*` and `videos/*`).

    Reading campaign metadata opens the info and task files, and either the
    v2 episode JSONL or the v3 episode Parquet footers. Frame data and video
    files open on access. Missing-asset diagnostics surface on execution.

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
    from datachain.lib.lerobot import (
        LeRobotFrames,
        LeRobotGenerator,
        LeRobotSource,
        _unify_schemas,
    )
    from datachain.lib.utils import unique_name

    from .storage import read_storage

    roots = _validate_read_args(path, missing, kwargs)

    listings = [
        (
            root,
            read_storage(
                root if root.endswith("/") else root + "/",
                session=session,
                settings=settings,
                **kwargs,
            ),
        )
        for root in roots
    ]
    if len(listings) > 1:
        reduce(
            lambda a, b: a.union(b), (listing for _, listing in listings)
        )._query.resolve_all_listings()
        for _, listing in listings:
            listing._query.update = False

    loaded_campaigns: dict[str, _LoadedCampaign] = {}
    configs: dict[str, Any] = {}
    for root, listing in listings:
        listing._query.resolve_all_listings()
        loaded = _load_campaign(root, listing)
        if loaded.spec.source.uri in loaded_campaigns:
            continue
        loaded_campaigns[loaded.spec.source.uri] = loaded
        configs.update(listing.session.catalog.source_client_configs)

    meta_schema = _unify_schemas([c.meta_schema for c in loaded_campaigns.values()])
    meta_out, meta_names = schema_to_output(meta_schema)
    keys = sorted({k for c in loaded_campaigns.values() for k in c.spec.video_keys})
    videos_model = _videos_model(keys)
    if videos_model is not None:
        aliases = videos_model._model_fields_by_aliases()
        for loaded in loaded_campaigns.values():
            mapping = {k: aliases[k][0] for k in loaded.spec.video_keys}
            loaded.spec.source = loaded.spec.source.model_copy(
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
    meta_cols: dict[str, str] = {}
    for norm_name, orig_name in zip(meta_out, meta_names, strict=True):
        col = (
            unique_name(norm_name, reserved | meta_out.keys())
            if norm_name in reserved
            else norm_name
        )
        reserved.add(col)
        output[col] = _make_models_optional(meta_out[norm_name], wrap_top=True)
        meta_cols[col] = orig_name

    sig = SignalSchema(output)
    assert_unique_export_columns(
        [c.split(DEFAULT_DELIMITER) for c in sig.db_signals()], DEFAULT_DELIMITER
    )

    campaigns = {uri: c.spec for uri, c in loaded_campaigns.items()}
    shard_campaigns: dict[tuple[str, str], str] = {}
    shard_meta: dict[tuple[Any, ...], bytes] = {}
    shard_row_offsets: dict[tuple[str, str], int] = {}
    for uri, loaded in loaded_campaigns.items():
        for shard in loaded.shards:
            shard_campaigns[(shard.source, shard.path)] = uri
        shard_meta.update(loaded.shard_meta)
        shard_row_offsets.update(loaded.row_offsets)

    gen = LeRobotGenerator(
        meta_schema,
        meta_cols,
        tuple(keys),
        campaigns,
        shard_campaigns,
        shard_meta,
        shard_row_offsets,
        missing=missing,
    )
    shard_chains = [
        _select_shards(c.listing, c.shards) for c in loaded_campaigns.values()
    ]
    shards_chain = (
        shard_chains[0]
        if len(shard_chains) == 1
        else reduce(lambda a, b: a.union(b), shard_chains)
    )
    shards_chain.session.catalog.source_client_configs.update(configs)
    return (
        shards_chain.order_by("file.source", "file.path")
        .settings(prefetch=0)
        .gen(gen, params="file", output=output)
        ._evolve(settings=shards_chain._settings)
    )
