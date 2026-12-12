import glob
import hashlib
import json
import logging
import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from functools import reduce
from itertools import accumulate, chain
from typing import TYPE_CHECKING, Any, Literal, cast

from datachain.error import DatasetNotFoundError
from datachain.fs.utils import path_to_fsspec_uri
from datachain.lib.data_model import DataModel, dict_to_data_model
from datachain.lib.file import File, VideoFragment
from datachain.query import Session

if TYPE_CHECKING:
    import pandas as pd
    import pyarrow as pa

    from datachain.data_storage.schema import DataTable
    from datachain.lib.dc.datachain import DataChain

logger = logging.getLogger("datachain")

# data_path and video_path come from the dataset, so format() gets only these
# fields, padded to 99 digits at most.
DATA_PATH_FIELD = re.compile(r"\{(?:chunk_index|file_index)(?::0?\d{0,2}d?)?\}")
VIDEO_PATH_FIELD = re.compile(
    r"\{(?:video_key|chunk_index|file_index)(?::0?\d{0,2}d?)?\}"
)
_DatasetRef = tuple[str, str, str, str]


class LeRobotSource(DataModel):
    """Shared LeRobot v3 campaign metadata from `meta/info.json`."""

    uri: str
    name: str
    robot_type: str | None
    fps: float
    codebase_version: str
    features_json: str
    video_fields: dict[str, str] | None = None
    tasks_file: File | None = None
    stats: File | None = None


class LeRobotFrames(DataModel):
    """An episode's frame range in one data parquet file.

    `start` and `end` are the file-local bounds inferred from episode metadata.
    Reads verify them against the frame identifiers when supplied.
    """

    file: File
    start: int
    end: int

    def _identifiers(self) -> dict[str, int]:
        return {}

    def to_pandas(self, columns: Sequence[str] | None = None) -> "pd.DataFrame":
        """Read this episode's frames into a pandas DataFrame."""
        return self.to_arrow(columns).to_pandas()

    def to_arrow(self, columns: Sequence[str] | None = None) -> "pa.Table":
        """Read this episode's frames, resolving incomplete metadata at read time."""
        import pyarrow.parquet as pq

        expected = self.end - self.start
        with self.file.open(block_size=0) as stream:
            pf = pq.ParquetFile(stream)
            names = pf.schema_arrow.names
            cols = None if columns is None else list(columns)
            if cols is not None and (missing := set(cols) - set(names)):
                raise KeyError(
                    f"Columns {sorted(missing)} not found in {self.file.path}"
                )
            identifiers = self._identifiers()
            ids = {k: v for k, v in identifiers.items() if k in names}
            if identifiers and not ids:
                raise ValueError(
                    f"No frame identifiers to verify the range in {self.file.path}"
                )

            sizes = [
                pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)
            ]
            starts = list(accumulate(sizes, initial=0))
            groups = [
                i
                for i, size in enumerate(sizes)
                if starts[i] < self.end and starts[i] + size > self.start
            ]
            read_cols = None if cols is None else list(dict.fromkeys([*cols, *ids]))
            table = pf.read_row_groups(groups, columns=read_cols)
            offset = self.start - starts[groups[0]] if groups else 0
            table = table.slice(offset, expected)

            def matches(table: "pa.Table") -> bool:
                if "index" in ids:
                    start = ids["index"]
                    if table["index"].to_pylist() != list(
                        range(start, start + len(table))
                    ):
                        return False
                return "episode_index" not in ids or all(
                    e == ids["episode_index"]
                    for e in table["episode_index"].to_pylist()
                )

            if ids and (len(table) != expected or not matches(table)):
                # A missing earlier metadata shard can shift the inferred bounds.
                filters = []
                if "index" in ids:
                    start = ids["index"]
                    filters.extend(
                        [("index", ">=", start), ("index", "<", start + expected)]
                    )
                if "episode_index" in ids:
                    filters.append(("episode_index", "=", ids["episode_index"]))
                table = pq.read_table(
                    stream, columns=read_cols, filters=filters, pre_buffer=False
                )
                if not matches(table):
                    raise ValueError(
                        f"Frame identifiers do not match {ids} in {self.file.path}"
                    )
            if len(table) != expected:
                raise ValueError(
                    f"Expected {expected} frames in [{self.start}, {self.end}), "
                    f"read {len(table)} from {self.file.path}"
                )
            return table if cols is None else table.select(cols)


class IndexedLeRobotFrames(LeRobotFrames):
    """A metadata-derived range with identifiers to verify its physical rows."""

    dataset_from_index: int
    episode_index: int

    def _identifiers(self) -> dict[str, int]:
        return {"index": self.dataset_from_index, "episode_index": self.episode_index}


def _coords(row: dict[str, Any], prefix: str) -> tuple[int, int] | None:
    c, i = row.get(prefix + "chunk_index"), row.get(prefix + "file_index")
    return None if c is None or i is None else (c, i)


def _identity(file: File) -> tuple[str, str, str, int]:
    return file.path, file.etag, file.version, file.size


def _sha256(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _system_name(chain: "DataChain", kind: str, key: Any) -> str:
    p = chain.session.catalog.metastore.listing_project
    return f"{p.namespace.name}.{p.name}.lerobot_{kind}_{_sha256(key)}"


def _dataset_ref(chain: "DataChain") -> _DatasetRef:
    step = chain._query.starting_step
    assert step is not None
    ds = step.dataset
    return ds.project.namespace.name, ds.project.name, ds.name, step.dataset_version


def _dataset_table(catalog, ref: _DatasetRef) -> "DataTable":
    ns, proj, name, version = ref
    ds = catalog.get_dataset(
        name, namespace_name=ns, project_name=proj, versions=[version]
    )
    return catalog.warehouse.dataset_rows(ds, version)


def _gen_no_prefetch(chain: "DataChain", fn, params, output) -> "DataChain":
    return (
        chain.settings(prefetch=0)
        .gen(fn, params=params, output=output)
        .reset_settings(chain._settings)
    )


_TRUE_STRS = frozenset({"true", "1", "yes", "y", "pass", "passed"})
_FALSE_STRS = frozenset({"false", "0", "no", "n", "fail", "failed"})


def _parse_bool(raw: Any) -> bool | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float, Decimal)):
        if raw in (0, 1):
            return bool(raw)
        raise ValueError(f"cannot parse numeric {raw!r} as bool")
    if isinstance(raw, str):
        s = raw.strip().lower()
        if not s:
            return None
        if s in _TRUE_STRS:
            return True
        if s in _FALSE_STRS:
            return False
        raise ValueError(f"cannot parse string {raw!r} as bool")
    raise ValueError(f"cannot parse {raw!r} as bool")


def _parse_outcome(row: dict[str, Any], shard: File, issues: list[Any]):
    from datachain.evals.types import Issue, Outcome

    lkeys = ("success", "episode_success", "is_success")
    raw = next((row[k] for k in lkeys if row.get(k) is not None), None)
    try:
        ok = _parse_bool(raw)
    except ValueError as exc:
        issues.append(Issue(kind="invalid_outcome", detail=str(exc), file=shard))
        return None
    return None if ok is None else Outcome(status="success" if ok else "failure")


def _parse_task(row: dict[str, Any], tasks: dict[int, str]) -> str | None:
    task = row.get("tasks") if row.get("tasks") is not None else row.get("task")
    task = next(iter(task), None) if isinstance(task, list) else task
    task = row.get("task_index") if task is None else task
    return tasks.get(task) if isinstance(task, int) else task


def _unify_schemas(schemas: list[Any]) -> tuple[Any, set[str]]:
    import pyarrow as pa

    nullable = [pa.schema([f.with_nullable(True) for f in s]) for s in schemas]
    try:
        return pa.unify_schemas(nullable, promote_options="permissive"), set()
    except pa.ArrowTypeError:
        fields, coerced = [], set()
        for name in dict.fromkeys(n for s in nullable for n in s.names):
            col_schemas = [
                pa.schema([s.field(name)]) for s in nullable if name in s.names
            ]
            try:
                field = pa.unify_schemas(
                    col_schemas, promote_options="permissive"
                ).field(0)
            except pa.ArrowTypeError:
                field = pa.field(name, pa.string(), nullable=True)
                coerced.add(name)
            fields.append(field)
        return pa.schema(fields), coerced


def _open(file: File):
    """Open a listed file uncached, failing if it changed since listing.

    Each read fetches only the bytes asked for: the Parquet columns, not the stats.
    """
    client = file._catalog.get_client(file.source)  # type: ignore[union-attr]
    return client.open_object(file, use_cache=False, block_size=0)


def _summary(file: File):
    """Store projected episode batches for replay and emit a planning row."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    with _open(file) as stream:
        if file.path.endswith(("meta/info.json", "meta/tasks.parquet")):
            yield file, -1, stream.read(), {}, {}
            return
        pf = pq.ParquetFile(stream)
        fields = [f for f in pf.schema_arrow if not f.name.startswith("stats/")]
        schema = pa.schema(fields)
        vcols = {c for c in schema.names if c.startswith("videos/")}
        videos: dict[str, set[tuple[int, int]]] = {
            c[7:-12]: set() for c in vcols if c.endswith("/chunk_index")
        }
        coord_cols = [
            c
            for c in schema.names
            if c in ("dataset_from_index", "data/chunk_index", "data/file_index")
            or (c in vcols and c.endswith(("/chunk_index", "/file_index")))
        ]
        offsets: dict[str, int] = {}
        for i, batch in enumerate(
            pf.iter_batches(batch_size=1024, columns=schema.names)
        ):
            buf = pa.BufferOutputStream()
            with pa.ipc.new_stream(buf, batch.schema) as w:
                w.write_batch(batch)
            yield file, i, buf.getvalue().to_pybytes(), {}, {}
            for row in batch.select(coord_cols).to_pylist():
                if (dc := _coords(row, "data/")) and (
                    s := row.get("dataset_from_index")
                ) is not None:
                    k = f"{dc[0]}/{dc[1]}"
                    offsets[k] = min(s, offsets.get(k, s))
                for k, pairs in videos.items():
                    if vc := _coords(row, f"videos/{k}/"):
                        pairs.add(vc)
        meta = pa.schema(
            [f.with_nullable(True) for f in fields if not f.name.startswith("videos/")]
        )
        vid_out = {k: sorted(v) for k, v in videos.items()}
        yield file, -1, meta.serialize().to_pybytes(), offsets, vid_out


@dataclass
class _Campaign:
    source: LeRobotSource
    info: dict[str, Any]
    prefix: str
    tasks: dict[int, str]
    offsets: dict[str, int]
    listing: _DatasetRef
    metadata: _DatasetRef

    @property
    def video_keys(self) -> list[str]:
        return [k for k, f in self.info["features"].items() if f["dtype"] == "video"]

    def _path(
        self, key: str, coords: tuple[int, int], video_key: str = ""
    ) -> str | None:
        if not (tmpl := self.info.get(key)):
            return None
        c, i = coords
        return tmpl.format(video_key=video_key, chunk_index=c, file_index=i)

    def _refs(
        self,
        data_coords: Iterable[tuple[int, int]],
        video_coords: Iterable[tuple[str, tuple[int, int]]],
        catalog,
        table,
    ) -> dict[str, File]:
        raw_rel = [self._path("data_path", c) for c in data_coords] + [
            self._path("video_path", c, k) for k, c in video_coords
        ]
        rel = {p for p in raw_rel if p}
        files, ordered = {}, sorted(self.prefix + p for p in rel)
        for i in range(0, len(ordered), 500):
            q = table.select().where(
                table.c("is_latest"), table.c("path").in_(ordered[i : i + 500])
            )
            nodes = catalog.warehouse.get_nodes(q, table)
            files.update({n.path: n.to_file() for n in nodes})
        return files

    def _episode(self, row, keys, files, videos_model, missing, shard):
        from datachain.evals.types import Issue

        issues: list[Issue] = []

        def miss(kind: str, rel: str | None, label: str) -> None:
            msg = (
                f"Episode {row['episode_index']} in {self.source.uri}: "
                f"missing {label} ({rel or 'missing shard coordinates'})"
            )
            if missing == "raise":
                raise FileNotFoundError(msg)
            full = self.prefix + rel if rel else ""
            ref = files.get(full) or File(source=shard.source, path=full)
            issues.append(Issue(kind=kind, detail=msg, file=ref if rel else shard))

        dc = _coords(row, "data/")
        dpath = self._path("data_path", dc) if dc else None
        frames: LeRobotFrames | None = None
        if (
            dpath
            and dc
            and (data := files.get(self.prefix + dpath))
            and (from_idx := row.get("dataset_from_index")) is not None
            and (to_idx := row.get("dataset_to_index")) is not None
            and (key := f"{dc[0]}/{dc[1]}") in self.offsets
        ):
            off = self.offsets[key]
            frames = IndexedLeRobotFrames(
                file=data,
                start=from_idx - off,
                end=to_idx - off,
                dataset_from_index=from_idx,
                episode_index=row["episode_index"],
            )
        else:
            miss("missing_data", dpath, "data")

        cameras = {}
        for k in keys:
            pfx = f"videos/{k}/"
            vc = _coords(row, pfx)
            vpath = self._path("video_path", vc, k) if vc else None
            vid = files.get(self.prefix + vpath) if vpath else None
            s, e = row.get(pfx + "from_timestamp"), row.get(pfx + "to_timestamp")
            if vid is not None and s is not None and e is not None:
                cameras[k] = VideoFragment(video=vid.as_video_file(), start=s, end=e)
            else:
                miss("missing_video", vpath, f"video for {k}")
        if issues and missing == "skip":
            return None

        outcome = _parse_outcome(row, shard, issues)
        task = _parse_task(row, self.tasks)
        return task, frames, videos_model(**cameras), outcome, issues

    def manifest(self, shard_rows, shared, catalog):
        table, vset = _dataset_table(catalog, self.listing), set(self.video_keys)
        for file, _, shard_offsets, videos in shard_rows:
            dcoords = [
                (int(a), int(b)) for k in shard_offsets for a, b in [k.split("/")]
            ]
            vcoords = [
                (k, (p[0], p[1]))
                for k, pairs in videos.items()
                if k in vset
                for p in pairs
            ]
            files = self._refs(dcoords, vcoords, catalog, table)
            stamp = [
                shared,
                _identity(file),
                sorted(_identity(f) for f in files.values()),
                {k: self.offsets[k] for k in shard_offsets},
            ]
            yield {
                "file": file,
                "campaign_uri": self.source.uri,
                "digest": _sha256(stamp),
            }

    def episodes(self, file: File, names, models, str_cols, videos_model, missing: str):
        import pyarrow as pa

        catalog = file._catalog
        assert catalog is not None
        table, skipped, total = _dataset_table(catalog, self.listing), 0, 0
        meta_tbl = _dataset_table(catalog, self.metadata)
        q = (
            meta_tbl.select(meta_tbl.columns.content)
            .where(meta_tbl.c("path") == file.path, meta_tbl.columns.part >= 0)
            .order_by(meta_tbl.columns.part)
        )
        for (content,) in catalog.warehouse.dataset_rows_select(q):
            for batch in pa.ipc.open_stream(content):
                keys = self.video_keys
                rows = batch.to_pylist(maps_as_pydicts="strict")
                dcoords = [dc for r in rows if (dc := _coords(r, "data/"))]
                vcoords = [
                    (k, vc)
                    for r in rows
                    for k in keys
                    if (vc := _coords(r, f"videos/{k}/"))
                ]
                files = self._refs(dcoords, vcoords, catalog, table)
                total += len(rows)
                for row in rows:
                    extra = self._episode(row, keys, files, videos_model, missing, file)
                    if extra is None:
                        skipped += 1
                        continue
                    for n, m in models.items():
                        if row.get(n) is not None:
                            row[n] = m.model_validate(row[n])
                    for c in str_cols:
                        if row.get(c) is not None:
                            row[c] = str(row[c])
                    yield (
                        f"{self.source.uri}:{row['episode_index']}",
                        self.source.uri,
                        self.source.name,
                        self.source,
                        *extra,
                        file.source,
                        file.path,
                        *(row.get(c) for c in names),
                    )
        if skipped:
            logger.warning(
                "Skipped %d of %d episodes with missing files in %s",
                skipped,
                total,
                file.get_fs_path(),
            )


def _resolve_markers(uri, listing):
    from .datachain import C

    p = C("file.path")
    globs = (p.glob(f"*meta/{n}") for n in ("info.json", "tasks.parquet", "stats.json"))
    found = {
        path_to_fsspec_uri(f.get_fs_path()): f
        for f in listing.filter(reduce(lambda a, b: a | b, globs)).to_values("file")
    }
    if uri + "/meta/info.json" not in found:
        roots = [u[:-15] for u in found if u.endswith("/meta/info.json")]
        if len(roots) != 1:
            raise ValueError(
                f"Expected one meta/info.json under '{uri}', found {len(roots)}"
            )
        uri = roots[0]
    return (
        uri,
        found[uri + "/meta/info.json"],
        found.get(uri + "/meta/tasks.parquet"),
        found.get(uri + "/meta/stats.json"),
    )


def _load_tasks(raw: bytes) -> dict[int, str]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    tasks: dict[int, str] = {}
    for r in pq.read_table(pa.BufferReader(raw)).to_pylist():
        t = r.get("task")
        if t is None:
            t = r.get("__index_level_0__")
        if t is not None and (idx := r.get("task_index")) is not None:
            tasks[idx] = t
    return tasks


def _campaign(uri: str, listing: "DataChain", delta: bool):
    import pyarrow as pa

    from .datachain import C

    uri, marker, tasks_file, stats = _resolve_markers(uri, listing)
    path = C("file.path")
    prefix = marker.path.removesuffix("meta/info.json")
    shard_filter = path.glob(glob.escape(prefix) + "meta/episodes/*.parquet")
    selected = shard_filter | (path == marker.path)
    if tasks_file:
        selected |= path == tasks_file.path

    out = {
        "file": File,
        "part": int,
        "content": bytes,
        "offsets": dict,
        "video_coords": dict,
    }
    summaries = _gen_no_prefetch(listing.filter(selected), _summary, "file", out)
    if delta:
        summaries = summaries.save(_system_name(listing, "metadata", uri))
    else:
        summaries._query.checkpoints_enabled = False
        summaries = summaries.persist()
    metadata = _dataset_ref(summaries)
    planning = summaries.filter(C("part") == -1)

    def meta_bytes(f: File) -> bytes:
        return cast("bytes", planning.filter(path == f.path).to_values("content")[0])

    # data_path and video_path come from the dataset, so validate placeholders upfront.
    info = json.loads(meta_bytes(marker))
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
    tasks = _load_tasks(meta_bytes(tasks_file)) if tasks_file else {}
    shard_rows = cast(
        "list[tuple[File, bytes, dict, dict]]",
        planning.filter(shard_filter)
        .order_by("file.path")
        .to_list("file", "content", "offsets", "video_coords"),
    )
    if not shard_rows:
        raise ValueError(f"No meta/episodes/ parquet files under '{uri}'")
    offsets: dict[str, int] = {}
    for _, _, shard_offsets, _ in shard_rows:
        for k, s in shard_offsets.items():
            offsets[k] = min(s, offsets.get(k, s))

    campaign = _Campaign(
        LeRobotSource(
            uri=uri,
            name=uri.rsplit("/", 1)[-1],
            robot_type=info.get("robot_type"),
            fps=info["fps"],
            codebase_version=version,
            features_json=json.dumps(info["features"], sort_keys=True),
            tasks_file=tasks_file,
            stats=stats,
        ),
        info,
        prefix,
        tasks,
        offsets,
        _dataset_ref(listing),
        metadata,
    )
    schemas = [pa.ipc.read_schema(pa.BufferReader(enc)) for _, enc, _, _ in shard_rows]
    if not delta:
        return campaign, schemas, listing.filter(shard_filter).mutate(campaign_uri=uri)
    shared = [_identity(f) if f else None for f in (marker, tasks_file, stats)]
    return (
        campaign,
        schemas,
        campaign.manifest(shard_rows, shared, listing.session.catalog),
    )


def _shard_manifest_version(
    name: str, records: list[dict], session: Session, settings: dict | None
) -> str:
    from .records import read_records

    fingerprint = _sha256(
        sorted((r["campaign_uri"], r["file"].source, r["digest"]) for r in records)
    )
    catalog = session.catalog
    ns, project, ds_name = catalog.get_full_dataset_name(name)
    try:
        ds = catalog.get_dataset(
            ds_name, ns, project, versions=None, include_incomplete=False
        )
        latest = ds.get_version(ds.latest_version)
    except DatasetNotFoundError:
        latest = None
    if latest and (latest.content_hash or "").partition(":")[0] == fingerprint:
        return latest.version

    manifest = read_records(
        iter(records),
        schema={"file": File, "campaign_uri": str, "digest": str},
        session=session,
        settings=settings,
    )
    # A return to earlier content starts a new delta transition.
    revision = latest.uuid if latest else ""
    version = manifest.save(name, content_hash=f"{fingerprint}:{revision}").version
    assert version is not None
    return version


def read_lerobot(
    path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    session: Session | None = None,
    settings: dict | None = None,
    *,
    missing: Literal["keep", "skip", "raise"] = "keep",
    delta: bool = False,
    update: bool = True,
    **kwargs: Any,
) -> "DataChain":
    """Index one or more LeRobot v3 campaigns as one row per episode.

    Reads only `meta/` files (0 bytes of video or data parquet).
    `frames` uses file-local `[start, end)` row indices; `videos` holds lazy
    `VideoFragment` handles.

    Args:
        path: Campaign root, a parent dir with one campaign, or a list of roots.
        session: DataChain session.
        settings: DataChain settings.
        missing: Missing data/video handling: `"keep"` (default, records `Issue`),
            `"skip"` (drops episode and warns), or `"raise"` (`FileNotFoundError`).
        delta: Incremental indexing. Unchanged shards do 0 GETs; editing
            `meta/info.json`, `meta/tasks.parquet`, or `meta/stats.json` replays
            that campaign.
        update: Refresh storage listings before indexing (default `True`).
        **kwargs: Forwarded to `read_storage` (`delta_*` args are rejected).

    Returns:
        DataChain with `uid`, `source_uri`, `source_name`, `source`, `task`,
        `frames`, `videos`, `outcome`, `issues`, `shard_source`, `shard_path`,
        and episode metadata (excluding `stats/*` and `videos/*`).

    Example:
        ```py
        import datachain as dc

        chain = dc.read_lerobot(
            ["s3://bucket/campaign_a/", "s3://bucket/campaign_b/"],
            missing="keep",
            delta=True,
        )
        chain.show(5)
        ```
    """
    from datachain.evals.types import Issue, Outcome
    from datachain.lib.arrow import schema_to_output
    from datachain.lib.model_store import ModelStore
    from datachain.lib.utils import unique_name

    from .datasets import read_dataset
    from .storage import read_storage

    if missing not in ("keep", "skip", "raise"):
        raise ValueError(f"Invalid missing policy: {missing!r}")
    if bad := sorted(k for k in kwargs if k.startswith("delta_")):
        raise ValueError(f"Unsupported delta keyword arguments: {', '.join(bad)}")
    paths = [path] if isinstance(path, (str, os.PathLike)) else path
    roots = sorted({path_to_fsspec_uri(os.fspath(p)).rstrip("/") for p in paths})
    if not roots:
        raise ValueError("At least one LeRobot campaign root is required")

    schemas: list[Any] = []
    campaigns: dict[str, _Campaign] = {}
    inputs: list[Any] = []
    configs: dict[str, Any] = {}
    for root in roots:
        listing = read_storage(
            glob.escape(root) + "/",
            expand_braces=False,
            session=session,
            settings=settings,
            update=update,
            delta=delta,
            delta_on=("file.source", "file.path"),
            delta_compare=("file.etag", "file.version", "file.size"),
            **kwargs,
        )
        listing._query.resolve_all_listings()
        campaign, camp_schemas, source_input = _campaign(root, listing, delta)
        uri = campaign.source.uri
        if uri in campaigns:
            continue
        campaigns[uri] = campaign
        configs.update(listing.session.catalog.source_client_configs)
        schemas.extend(camp_schemas)
        inputs.append(source_input)

    schema, str_cols = _unify_schemas(schemas)
    meta, names = schema_to_output(schema)
    keys = sorted({k for c in campaigns.values() for k in c.video_keys})
    if delta:
        shash = hashlib.sha256(schema.serialize()).hexdigest()
        name = _system_name(
            listing,
            "shards",
            [sorted(campaigns), missing, keys, shash, IndexedLeRobotFrames.__name__],
        )
        version = _shard_manifest_version(
            name, list(chain.from_iterable(inputs)), listing.session, settings
        )
        shards = read_dataset(
            name,
            version=version,
            session=listing.session,
            settings=settings,
            delta=True,
            delta_on=("file.source", "file.path"),
            delta_result_on=("shard_source", "shard_path"),
            delta_compare="digest",
        )
    else:
        shards = reduce(lambda a, b: a.union(b), inputs)
    shards.session.catalog.source_client_configs.update(configs)

    videos_model = dict_to_data_model(
        "LeRobotVideos", dict.fromkeys(keys, cast("Any", VideoFragment | None))
    )
    # A persisted dynamic model retains its field names but can lose its aliases.
    aliases = videos_model._model_fields_by_aliases()  # type: ignore[attr-defined]
    for campaign in campaigns.values():
        campaign.source.video_fields = {k: aliases[k][0] for k in campaign.video_keys}
    output: dict[str, Any] = {
        "uid": str,
        "source_uri": str,
        "source_name": str,
        "source": LeRobotSource,
        "task": str | None,
        "frames": IndexedLeRobotFrames | None,
        "videos": videos_model,
        "outcome": Outcome | None,
        "issues": list[Issue],
        "shard_source": str,
        "shard_path": str,
    }
    reserved = set(output) | {"sys"}
    for n, a in meta.items():
        col = unique_name(n, reserved | meta.keys()) if n in reserved else n
        reserved.add(col)
        output[col] = a | None if ModelStore.is_pydantic(a) else a
    models = {
        n: a
        for n, a in zip(names, meta.values(), strict=True)
        if ModelStore.is_pydantic(a)
    }

    def episodes(file: File, campaign_uri: str, policy: str = missing):
        c = campaigns[campaign_uri]
        yield from c.episodes(file, names, models, str_cols, videos_model, policy)

    return _gen_no_prefetch(shards, episodes, ["file", "campaign_uri"], output)
