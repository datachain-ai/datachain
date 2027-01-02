"""Writers of Parquet and Lance files."""

import base64
import errno
import os
import re
from bisect import bisect_right
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import nullcontext, suppress
from functools import partial
from typing import TYPE_CHECKING, Any, BinaryIO, Literal, cast
from urllib.parse import quote
from uuid import uuid4

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from fsspec.implementations.local import LocalFileSystem

from datachain.client import Client
from datachain.client.publish import (
    is_dir_target,
    staged_file,
    staged_stream,
    target_client,
    target_ext,
    write_target,
    written_file_info,
)
from datachain.client.s3 import ClientS3
from datachain.dataset import DatasetStatus
from datachain.lib.arrow_format import (
    DATACHAIN_FORMAT_VERSION,
    DATACHAIN_LANCE_OWNER_KEY,
    DATACHAIN_TABLE_VERSION_KEY,
    PARQUET_FORMAT_VERSION,
    add_leaves,
    leaf_batch,
    optional_unless_null_free,
    parquet_metadata,
    parquet_schema,
    to_arrow,
)
from datachain.lib.data_model import union_layout
from datachain.lib.external_storage import HIVE_NULL
from datachain.lib.file import File
from datachain.lib.lance_io import (
    has_lance_versions,
    holds_non_lance,
    lance_commit_time,
    lance_storage_options,
    lance_table_version,
    nest_lance,
    open_lance_dataset,
    require_lance,
)
from datachain.lib.model_store import ModelStore
from datachain.lib.signal_schema import SignalSchema
from datachain.utils import _validate_positive_int, safe_closing

if TYPE_CHECKING:
    from datachain.lib.arrow_format import Leaf
    from datachain.lib.dc.datachain import DataChain
    from datachain.lib.external import ExternalDatasetWrite


_COMPLETE_LANCE_STATUSES = (DatasetStatus.COMPLETE, DatasetStatus.REMOVED)
_DEFAULT_MAX_ROWS_PER_FILE = 1024 * 1024
DEFAULT_SHARD_ROW_GROUP_BYTES = 32 * 2**20
# Rows buffered for one Lance data file, at most; Lance reads a stream on its own
# thread, where the warehouse connection can't be used.
LANCE_WRITE_BUFFER_BYTES = 256 * 2**20


def _write_parquet_tables(
    sink: str | BinaryIO,
    signal_schema: SignalSchema,
    schema: pa.Schema,
    tables: Iterable[pa.Table],
    *,
    target: File | None = None,
    null_free_out: set[str] | None = None,
    extra_null_free: set[str] | None = None,
    **kwargs: Any,
) -> SignalSchema:
    null_free = set(schema.names)
    with (
        pa.OSFile(sink, "wb") if isinstance(sink, str) else nullcontext(sink) as out,
        pq.ParquetWriter(out, schema, **kwargs) as writer,
    ):
        for table in _checked_tables(tables, signal_schema, null_free, target):
            writer.write_table(table)
        marked = _marked_signal_schema(
            signal_schema,
            null_free | extra_null_free if extra_null_free else null_free,
        )
        _write_parquet_metadata(writer, schema, marked)
    if null_free_out is not None:
        null_free_out.intersection_update(null_free)
    return marked


def _write_parquet_metadata(
    writer: pq.ParquetWriter, schema: pa.Schema, marked: SignalSchema
) -> None:
    meta = parquet_metadata(marked, PARQUET_FORMAT_VERSION)
    arrow_schema = base64.b64encode(schema.with_metadata(meta).serialize().to_pybytes())
    writer.add_key_value_metadata({**meta, b"ARROW:schema": arrow_schema})


def _checked_tables(
    tables: Iterable[pa.Table],
    signal_schema: SignalSchema,
    null_free: set[str],
    target: File | None,
) -> Iterator[pa.Table]:
    leaves = _required_nested_leaves(signal_schema) if target is not None else []
    for table in tables:
        if leaves and target is not None and table.num_rows:
            leaf_batch(target, leaves, table)
        null_free.intersection_update(_null_free(table))
        yield table


def write_single_file(
    target: File | BinaryIO,
    signal_schema: SignalSchema,
    column_chunks: Iterable[Sequence[list[Any]]],
    *,
    fs_kwargs: dict[str, Any] | None = None,
    mode: str = "overwrite",
    save: "ExternalDatasetWrite | None" = None,
    **kwargs: Any,
) -> File | None:
    if not isinstance(target, File) and mode != "overwrite":
        raise ValueError("A stream target requires mode='overwrite'")
    schema = parquet_schema(signal_schema)
    committed: list[File] = []
    stage_cm = (
        staged_file(target, fs_kwargs, mode=mode, committed=committed, save=save)
        if isinstance(target, File)
        else staged_stream(target)
    )
    with safe_closing(column_chunks), stage_cm as sink:
        marked = _write_parquet_tables(
            sink,
            signal_schema,
            schema,
            _tables(schema, column_chunks),
            target=target if save is not None and isinstance(target, File) else None,
            **kwargs,
        )
        if save is not None:
            save.signal_schema = marked
    return committed[0] if isinstance(target, File) else None


def _write_lance_file(
    sink: str,
    signal_schema: SignalSchema,
    schema: pa.Schema,
    column_chunks: Iterable[Sequence[list[Any]]],
    **kwargs: Any,
) -> None:
    null_free = set(schema.names)
    out_schema = pa.schema(nest_lance(schema)[0])
    with require_lance().file.LanceFileWriter(sink, out_schema, **kwargs) as writer:
        for table in _tables(schema, column_chunks):
            null_free &= _null_free(table)
            cols = nest_lance(schema, table.columns)[1]
            writer.write_batch(pa.Table.from_arrays(cols, schema=out_schema))
        marked = _marked_signal_schema(signal_schema, null_free)
        for k, v in parquet_metadata(marked, DATACHAIN_FORMAT_VERSION).items():
            writer.add_schema_metadata(k.decode(), v.decode())


def to_lance(
    chain: "DataChain",
    path: str | os.PathLike[str],
    /,
    *,
    chunk_size: int,
    table: bool,
    **kwargs: Any,
) -> File | None:
    target = write_target(path, chain.session, dirs=table)
    _, chunks = chain.to_columnar_data_with_names(chunk_size, include_sentinels=True)
    return write_lance(
        target, chain._effective_signals_schema, chunks, table=table, **kwargs
    )


def _lance_owner(ds: Any) -> str | None:
    raw = (ds.schema.metadata or {}).get(DATACHAIN_LANCE_OWNER_KEY)
    return raw.decode("utf-8") if isinstance(raw, bytes) else None


def _can_rebase_orphan_lance(
    target: File,
    storage_options: dict[str, Any] | None,
    head_ds: Any,
    expected_head: dict[str, Any] | None,
    owners: Mapping[str, int] | None,
) -> bool:
    """Whether ``head_ds`` is an unfinalized commit of this dataset with no later
    commits."""
    head_meta = head_ds.schema.metadata or {}
    head_ver = int(head_ds.version)
    head_owner = _lance_owner(head_ds)
    if (
        head_meta.get(DATACHAIN_TABLE_VERSION_KEY) != str(head_ver).encode()
        or head_owner is None
        or (
            owners is not None
            and head_owner in owners
            and owners[head_owner] != DatasetStatus.FAILED
        )
    ):
        return False
    if expected_head is None:
        return (
            head_ver == 1
            and owners is not None
            and owners.get(head_owner) == DatasetStatus.FAILED
        )
    if head_ver != int(expected_head["version"]) + 1 or owners is None:
        return False
    pin = {
        "source": target.source,
        "path": target.path,
        **expected_head,
        "storage_options": storage_options,
    }
    try:
        prev_ds = open_lance_dataset(target, pin)
    except (OSError, ValueError):
        return False
    prev_owner = _lance_owner(prev_ds)
    return prev_owner is not None and owners.get(prev_owner) in _COMPLETE_LANCE_STATUSES


def write_lance(  # noqa: C901, PLR0912, PLR0915
    target: File,
    signal_schema: SignalSchema,
    column_chunks: Iterable[Sequence[list[Any]]],
    *,
    mode: Literal["create", "overwrite"] = "overwrite",
    table: bool = True,
    fs_kwargs: dict[str, Any] | None = None,
    storage_options: dict[str, Any] | None = None,
    save: "ExternalDatasetWrite | None" = None,
    expected_head: dict[str, Any] | None = None,
    owner: str | None = None,
    history: Callable[[], Mapping[str, int]] | None = None,
    **kwargs: Any,
) -> File | None:
    """`expected_head`, a table's recorded `version` and `timestamp`, makes an
    overwrite require that the table's current head still holds that commit.
    `owner`, when provided, records the committing version's immutable identity;
    `history` returns ``{owner_uuid: status}`` for this dataset's other versions
    to validate overwrite ownership and safe orphan recovery."""
    with safe_closing(column_chunks):
        if mode not in ("create", "overwrite"):
            raise ValueError(f"Unsupported mode {mode!r}")
        if storage_options and not table:
            raise TypeError("storage_options apply to Lance tables only")
        lance, s = require_lance(), parquet_schema(signal_schema)
        catalog, dst_path = target._catalog, target.get_fs_path()
        assert catalog is not None
        cfg = catalog.client_config_for(target.source) | (fs_kwargs or {})
        client = catalog.get_client(target.source, client_config=cfg)
        opts = (
            lance_storage_options(target.source, cfg, storage_options)
            if table
            else None
        )
        version = lance_table_version(dst_path, opts) if storage_options else None
        has_table = (
            version is not None
            if storage_options
            else has_lance_versions(target, client)
        )
        client.fs.invalidate_cache(dst_path)
        uri = client.get_uri(target.path)
        if has_table and not table:
            raise FileExistsError(errno.EEXIST, "Lance table already exists", uri)
        if not table:
            exists = False
            with suppress(PermissionError):
                exists = mode == "create" and client.fs.exists(dst_path)
            if exists:
                raise FileExistsError(errno.EEXIST, "File already exists", uri)
            committed: list[File] = []
            with staged_file(target, fs_kwargs, mode=mode, committed=committed) as sink:
                _write_lance_file(sink, signal_schema, s, column_chunks, **kwargs)
            return committed[0]
        has_file = False
        with suppress(Exception):
            has_file = not has_table and holds_non_lance(client, dst_path)
        if has_file:
            raise FileExistsError(
                errno.EEXIST, "Not a Lance table, already exists", uri
            )
        rebased = False
        read_ver = version or 0
        if has_table:
            head_ds = lance.dataset(dst_path, storage_options=opts)
            owners = history() if history is not None else None
            read_ver = int(head_ds.version)
            # Verify the current head matches the expected version, timestamp, and
            # writer owner so an intervening commit or registered table cannot be
            # silently overwritten. Allow rebasing only onto an unfinalized orphan
            # commit of this dataset with no commits on top of it.
            if mode == "create" or (
                expected_head is not None and read_ver > int(expected_head["version"])
            ):
                if not _can_rebase_orphan_lance(
                    target, storage_options, head_ds, expected_head, owners
                ):
                    raise FileExistsError(
                        errno.EEXIST, "Lance table already exists", uri
                    )
                rebased = True
            elif expected_head is not None:
                if read_ver != int(expected_head["version"]):
                    raise FileExistsError(
                        errno.EEXIST, "Lance table already exists", uri
                    )
                pin = {"source": target.source, "path": target.path, **expected_head}
                try:
                    pinned_ds = open_lance_dataset(
                        target, pin | {"storage_options": storage_options}
                    )
                except (OSError, ValueError) as exc:
                    raise FileExistsError(
                        errno.EEXIST, "Lance table already exists", uri
                    ) from exc
                head_owner = _lance_owner(pinned_ds)
                owned = (
                    head_owner is not None
                    and owners.get(head_owner) in _COMPLETE_LANCE_STATUSES
                    if owners is not None
                    else owner is None or head_owner == owner
                )
                if not owned:
                    raise FileExistsError(
                        errno.EEXIST,
                        "Lance table is not owned by this dataset",
                        uri,
                    )
        lance_meta = parquet_metadata(signal_schema, DATACHAIN_FORMAT_VERSION)
        raw_schema = pa.schema(nest_lance(s)[0], metadata=lance_meta)
        created_dir = isinstance(client.fs, LocalFileSystem) and not os.path.exists(
            dst_path
        )
        limit = kwargs.get("max_rows_per_file") or _DEFAULT_MAX_ROWS_PER_FILE
        fragments: list[Any] = []
        buf: list[pa.RecordBatch] = []
        null_free = set(s.names)
        rows = size = 0
        write_mode = "overwrite" if rebased else mode
        write_frags = partial(
            lance.fragment.write_fragments,
            dataset_uri=dst_path,
            schema=raw_schema,
            mode=write_mode,
            storage_options=opts,
            **kwargs,
        )
        try:
            for tbl in _checked_tables(
                _tables(s, column_chunks),
                signal_schema,
                null_free,
                target if save is not None else None,
            ):
                buf.append(
                    pa.RecordBatch.from_arrays(
                        nest_lance(s, tbl.columns)[1], schema=raw_schema
                    )
                )
                rows += tbl.num_rows
                size += buf[-1].nbytes
                if rows >= limit or size >= LANCE_WRITE_BUFFER_BYTES:
                    # whole files of `limit` rows; the rest starts the next one
                    cut = rows - rows % limit if rows >= limit else rows
                    done, buf = _split_batches(buf, cut, rows)
                    fragments.extend(write_frags(done))
                    rows, size = rows - cut, sum(b.nbytes for b in buf)
            if buf:
                fragments.extend(write_frags(buf))
            marked = _marked_signal_schema(signal_schema, null_free)
            commit_meta = parquet_metadata(marked, DATACHAIN_FORMAT_VERSION) | {
                DATACHAIN_TABLE_VERSION_KEY: str(read_ver + 1).encode()
            }
            if owner is not None:
                commit_meta[DATACHAIN_LANCE_OWNER_KEY] = owner.encode("utf-8")
            committed_ds = lance.LanceDataset.commit(
                dst_path,
                lance.LanceOperation.Overwrite(
                    raw_schema.with_metadata(commit_meta),
                    fragments,
                ),
                read_version=read_ver,
                max_retries=0,
                storage_options=opts,
                enable_stable_row_ids=kwargs.get("enable_stable_row_ids"),
            )
            if save is not None:
                save.published_uri = uri
        except BaseException as exc:
            if isinstance(client.fs, LocalFileSystem):
                _cleanup_local_lance_fragments(dst_path, fragments, created_dir)
            msg = str(exc).lower()
            # A table replaced under a bound overwrite conflicts or lacks read_ver.
            bound = expected_head is not None or rebased
            if (mode == "create" or bound) and (
                isinstance(exc, lance.commit.CommitConflictError)
                or "already exists" in msg
                or (bound and "was not found" in msg)
            ):
                raise FileExistsError(
                    errno.EEXIST, "Lance table already exists", uri
                ) from exc
            raise
        if save is not None:
            save.signal_schema = marked
            save.table = {
                "version": int(committed_ds.version),
                "timestamp": lance_commit_time(committed_ds),
            }
        return None


def _cleanup_local_lance_fragments(
    dst_path: str, fragments: Sequence[Any], created_dir: bool
) -> None:
    referenced: set[str] = set()
    if fragments and os.path.isdir(os.path.join(dst_path, "_versions")):
        try:
            ds = require_lance().dataset(dst_path)
            referenced = {
                str(df.path) for frag in ds.get_fragments() for df in frag.data_files()
            }
        except ValueError as exc:
            if "was not found" not in str(exc):
                return
        except Exception:  # noqa: BLE001
            return
    for frag in fragments:
        for df in frag.files:
            rel_path = str(df.path)
            if rel_path not in referenced:
                with suppress(OSError):
                    os.unlink(os.path.join(dst_path, "data", rel_path))
    if created_dir:
        with suppress(OSError):
            os.rmdir(os.path.join(dst_path, "data"))
        with suppress(OSError):
            os.rmdir(dst_path)


def _split_batches(
    batches: list[pa.RecordBatch], cut: int, rows: int
) -> tuple[list[pa.RecordBatch], list[pa.RecordBatch]]:
    """The batches' first `cut` of `rows` rows, and the rest."""
    if cut == rows:
        return batches, []
    full = pa.Table.from_batches(batches)
    return full.slice(0, cut).to_batches(), full.slice(cut).to_batches()


def _rows_that_fit(table: pa.Table, rows: int, budget: int) -> int:
    if table.slice(0, rows).nbytes <= budget:
        return rows
    return bisect_right(range(1, rows), budget, key=lambda n: table.slice(0, n).nbytes)


def _parquet_shards(
    tables: Iterable[pa.Table], row_limit: int, byte_limit: int | None
) -> Iterator[Iterator[pa.Table]]:
    nonempty = (t for t in tables if t.num_rows)
    remaining = next(nonempty, None)

    def shard() -> Iterator[pa.Table]:
        nonlocal remaining
        rows = size = 0
        while remaining is not None and rows < row_limit:
            take = min(remaining.num_rows, row_limit - rows)
            if byte_limit is not None:
                take = _rows_that_fit(remaining, take, byte_limit - size)
                if not take and rows:
                    return
                take = max(1, take)
            piece = remaining.slice(0, take)
            yield piece
            rows += take
            if byte_limit is not None:
                size += piece.nbytes
            remaining = (
                remaining.slice(take)
                if take < remaining.num_rows
                else next(nonempty, None)
            )

    while True:
        yield shard()
        if remaining is None:
            return


def is_dir_occupied(client: Client, target: File) -> bool:
    """Whether target already exists as a file or non-empty directory."""
    fs_path = target.get_fs_path()
    client.fs.invalidate_cache(fs_path)
    try:
        if not client.fs.exists(fs_path):
            return False
        if client.fs.isfile(fs_path):
            return True
        return bool(client.fs.ls(fs_path, detail=False))
    except Exception:  # noqa: BLE001
        return False


def _rollback_published_shards(
    client: Client,
    target: File,
    published: Sequence[File],
    save: "ExternalDatasetWrite | None",
    *,
    remove_root: bool,
    attempted_paths: Sequence[str] = (),
    exc: BaseException | None = None,
) -> None:
    """Remove files created by this call; clear ``save.published_uri`` only
    when every created file was removed cleanly."""
    all_removed = True
    paths = [f.get_fs_path() for f in published]
    for p in attempted_paths:
        if p not in paths and (
            not isinstance(exc, FileExistsError) or p != attempted_paths[-1]
        ):
            paths.append(p)
    for path in paths:
        try:
            client.fs.rm_file(path)
        except FileNotFoundError:
            pass
        except Exception:  # noqa: BLE001
            all_removed = False
    if remove_root and isinstance(client.fs, LocalFileSystem):
        root = client.fs._strip_protocol(target.get_fs_path())
        prune_candidates = list(dict.fromkeys([*paths, *attempted_paths]))
        if prune_candidates:
            _prune_empty_dirs(root, prune_candidates, client.fs)
        with suppress(OSError):
            os.rmdir(root)
    if save is not None:
        save.published_uri = None if all_removed else client.get_uri(target.path)


def _write_parquet_shards(
    target: File,
    signal_schema: SignalSchema,
    column_chunks: Iterable[Sequence[list[Any]]],
    limit: int,
    *,
    max_shard_bytes: int | None = None,
    fs_kwargs: dict[str, Any] | None = None,
    mode: str = "overwrite",
    save: "ExternalDatasetWrite | None" = None,
    **kwargs: Any,
) -> list[File]:
    """Publish at least one shard and replace the previous parts on success."""
    base, tag = target.path.rstrip("/"), uuid4().hex[:12]
    client = target_client(target, fs_kwargs)
    if mode == "create":
        if is_dir_occupied(client, target):
            raise FileExistsError(
                errno.EEXIST,
                "Directory already exists",
                client.get_uri(target.path),
            )
        old: list[str] = []
    else:
        old = _parquet_parts(client, target)

    def part(idx: int) -> File:
        rel = f"{base}/part-{idx:05d}-{tag}.parquet".lstrip("/")
        f = File(source=target.source, path=rel)
        f._set_stream(target._catalog)  # type: ignore[arg-type]
        return f

    shards: list[File] = []
    attempted_paths: list[str] = []
    schema = parquet_schema(signal_schema)
    overall_null_free = set(schema.names)
    try:
        with safe_closing(column_chunks):
            tables = _tables(schema, column_chunks)
            for shard in _parquet_shards(tables, limit, max_shard_bytes):
                file = part(len(shards))
                attempted_paths.append(file.get_fs_path())
                with staged_file(
                    file, fs_kwargs, mode=mode, save=save, committed=shards
                ) as sink:
                    _write_parquet_tables(
                        sink,
                        signal_schema,
                        schema,
                        shard,
                        target=file if save is not None else None,
                        null_free_out=overall_null_free,
                        **kwargs,
                    )
    except BaseException as exc:
        _rollback_published_shards(
            client,
            target,
            shards,
            save,
            remove_root=mode == "create",
            attempted_paths=attempted_paths,
            exc=exc,
        )
        raise
    if save is not None:
        save.signal_schema = _marked_signal_schema(signal_schema, overall_null_free)
        save.published_uri = client.get_uri(target.path)
    if old:
        _remove_partition_files(
            client, target.get_fs_path(), old, keep_rels={f.path for f in shards}
        )
    return shards


_SHARD_PART_RE = re.compile(r"part-[0-9]{5,}-[0-9a-f]{12}\.parquet")


def _is_hive_segment(segment: str) -> bool:
    name, eq, _ = segment.partition("=")
    return bool(eq and name)


def _is_managed_parquet_rel(sub_rel: str) -> bool:
    *dirs, filename = sub_rel.split("/")
    if not dirs:
        return _SHARD_PART_RE.fullmatch(filename) is not None
    return filename.endswith(".parquet") and all(_is_hive_segment(d) for d in dirs)


def _parquet_parts(client: Client, target: File) -> list[str]:
    """Managed Parquet files under the target directory: root shards and
    Hive-partitioned ``*.parquet`` files."""
    fs = client.fs
    root = fs._strip_protocol(target.get_fs_path()).rstrip("/")
    fs.invalidate_cache(root)
    try:
        entries = fs.ls(root, detail=True)
    except (FileNotFoundError, PermissionError):
        return []
    prefix = f"{target.path.rstrip('/')}/"
    found: list[str] = []

    def add_if_managed(name: str, info: dict[str, Any]) -> None:
        if info.get("type") != "file":
            return
        rel = client.rel_path(name)
        if rel.startswith(prefix) and _is_managed_parquet_rel(rel.removeprefix(prefix)):
            found.append(name)

    for entry in entries:
        name = entry["name"]
        if entry.get("type") == "directory":
            rel = client.rel_path(name)
            seg = rel.removeprefix(prefix).rstrip("/")
            if rel.startswith(prefix) and "/" not in seg and _is_hive_segment(seg):
                try:
                    sub_entries = fs.find(name.rstrip("/"), detail=True)
                except (FileNotFoundError, PermissionError):
                    continue
                for sub_name, info in sub_entries.items():
                    add_if_managed(sub_name, info)
        else:
            add_if_managed(name, entry)
    return found


def _prune_empty_dirs(root: str, paths: Sequence[str], fs: LocalFileSystem) -> None:
    root_norm = os.path.normpath(root)
    for p in paths:
        parent = os.path.dirname(os.path.normpath(fs._strip_protocol(p)))
        while parent != root_norm and parent.startswith(root_norm + os.sep):
            try:
                os.rmdir(parent)
            except OSError:
                break
            parent = os.path.dirname(parent)


def _remove_partition_files(
    client: Client,
    root: str,
    paths: Sequence[str],
    *,
    keep_rels: set[str],
    best_effort: bool = False,
) -> None:
    fs = client.fs
    stale = [p for p in paths if client.rel_path(p) not in keep_rels]
    if not stale:
        return
    caught: tuple[type[Exception], ...] = (
        (Exception,) if best_effort else (FileNotFoundError,)
    )
    try:
        for p in stale:
            with suppress(*caught):
                fs.rm_file(p)
        if isinstance(fs, LocalFileSystem):
            _prune_empty_dirs(fs._strip_protocol(root), stale, fs)
    finally:
        with suppress(Exception):
            fs.invalidate_cache(fs._strip_protocol(root).rstrip("/"))


def parquet_directory(target: File) -> bool:
    ext = target_ext(target)
    if ext and ext not in (".parquet", ".pq"):
        raise ValueError(f"Unsupported Parquet target extension: {ext!r}")
    return not ext


def _validate_parquet_args(
    target: File | BinaryIO,
    *,
    partition_cols: Sequence[str] | None,
    mode: str,
    max_rows_per_file: int | None,
    max_shard_bytes: int | None,
) -> tuple[bool, int | None, int | None]:
    if max_rows_per_file is not None:
        max_rows_per_file = _validate_positive_int(
            "max_rows_per_file", max_rows_per_file
        )
    if max_shard_bytes is not None:
        max_shard_bytes = _validate_positive_int("max_shard_bytes", max_shard_bytes)
        if partition_cols:
            raise ValueError("max_shard_bytes cannot be combined with partition_cols")
    is_dir = isinstance(target, File) and parquet_directory(target)
    if not is_dir:
        if partition_cols or max_rows_per_file or max_shard_bytes:
            raise ValueError(
                "partition_cols, max_rows_per_file and max_shard_bytes require "
                "a directory target without a .parquet or .pq extension"
            )
        if not isinstance(target, File) and mode != "overwrite":
            raise ValueError("A stream target requires mode='overwrite'")
    elif mode != "overwrite":
        raise ValueError("A directory target requires mode='overwrite'")
    if mode not in ("overwrite", "create"):
        raise ValueError(f"Unsupported write mode: {mode!r}")
    return is_dir, max_rows_per_file, max_shard_bytes


def to_parquet(
    chain: "DataChain",
    path: str | os.PathLike[str] | BinaryIO,
    /,
    *,
    partition_cols: Sequence[str] | None,
    chunk_size: int,
    max_row_group_bytes: int | None,
    max_shard_bytes: int | None,
    **kwargs: Any,
) -> File | list[File] | None:
    _validate_positive_int("chunk_size", chunk_size)
    if max_row_group_bytes is not None:
        max_row_group_bytes = _validate_positive_int(
            "max_row_group_bytes", max_row_group_bytes
        )
    target: File | BinaryIO
    if hasattr(path, "write"):
        target = cast("BinaryIO", path)
    else:
        raw = os.fspath(path)
        target = write_target(raw, chain.session, dirs=True)
        if is_dir_target(raw) and not parquet_directory(target):
            raise ValueError(f"Invalid write target: {raw!r}")

    fs_kwargs = kwargs.get("fs_kwargs")
    mode = kwargs.get("mode", "overwrite")
    is_dir, max_rows_per_file, max_shard_bytes = _validate_parquet_args(
        target,
        partition_cols=partition_cols,
        mode=mode,
        max_rows_per_file=kwargs.get("max_rows_per_file"),
        max_shard_bytes=max_shard_bytes,
    )
    if max_rows_per_file is not None:
        kwargs["max_rows_per_file"] = max_rows_per_file

    from datachain.lib.native_export import try_native_export_parquet

    extra_kwargs = {
        k: v
        for k, v in kwargs.items()
        if k not in ("fs_kwargs", "mode", "max_rows_per_file")
    }
    native = try_native_export_parquet(
        chain,
        target,
        partition_cols=partition_cols,
        chunk_size=chunk_size,
        fs_kwargs=fs_kwargs,
        mode=mode,
        max_rows_per_file=max_rows_per_file,
        max_row_group_bytes=max_row_group_bytes,
        max_shard_bytes=max_shard_bytes,
        is_directory=is_dir,
        extra_kwargs=extra_kwargs,
    )
    if native is not None:
        return native

    def column_chunks() -> Iterator[list[list[Any]]]:
        group_bytes = max_row_group_bytes
        if group_bytes is None and max_shard_bytes is not None:
            group_bytes = min(max_shard_bytes, DEFAULT_SHARD_ROW_GROUP_BYTES)
        _, chunks = chain.to_columnar_data_with_names(
            chunk_size, include_sentinels=True, max_batch_bytes=group_bytes
        )
        yield from chunks

    return write_parquet(
        target,
        chain._effective_signals_schema,
        column_chunks(),
        partition_cols=list(partition_cols) if partition_cols else None,
        max_shard_bytes=max_shard_bytes,
        **kwargs,
    )


def write_parquet(
    target: File | BinaryIO,
    signal_schema: SignalSchema,
    column_chunks: Iterable[Sequence[list[Any]]],
    *,
    fs_kwargs: dict[str, Any] | None = None,
    partition_cols: list[str] | None = None,
    mode: str = "overwrite",
    max_rows_per_file: int | None = None,
    max_shard_bytes: int | None = None,
    **kwargs: Any,
) -> File | list[File] | None:
    """Write the signals' columns to Parquet, typed by the signals. The signal
    schema each file stores marks optional each signal the file holds a null for."""
    is_dir, max_rows_per_file, max_shard_bytes = _validate_parquet_args(
        target,
        partition_cols=partition_cols,
        mode=mode,
        max_rows_per_file=max_rows_per_file,
        max_shard_bytes=max_shard_bytes,
    )
    if not is_dir:
        return write_single_file(
            target, signal_schema, column_chunks,
            fs_kwargs=fs_kwargs, mode=mode, **kwargs,
        )  # fmt: skip
    assert isinstance(target, File)
    if not partition_cols:
        limit = max_rows_per_file or _DEFAULT_MAX_ROWS_PER_FILE
        return _write_parquet_shards(
            target, signal_schema, column_chunks, limit,
            max_shard_bytes=max_shard_bytes, fs_kwargs=fs_kwargs, **kwargs,
        )  # fmt: skip
    return _write_partitioned_parquet(
        target,
        signal_schema,
        column_chunks,
        partition_cols=partition_cols,
        max_rows_per_file=max_rows_per_file,
        fs_kwargs=fs_kwargs,
        **kwargs,
    )


def _hive_segment_value(val: Any, col_type: pa.DataType) -> str:
    if val is None:
        return HIVE_NULL
    if isinstance(val, str) and val == HIVE_NULL:
        raise ValueError(
            f"Partition value {HIVE_NULL!r} is reserved for Hive NULL partitions"
        )
    if pa.types.is_boolean(col_type):
        return "true" if val else "false"
    if isinstance(val, str):
        return quote(val, safe="")
    formatted = pc.cast(pa.scalar(val, type=col_type), pa.string()).as_py()
    return quote(str(formatted), safe="")


def _write_partitioned_save(
    target: File,
    signal_schema: SignalSchema,
    column_chunks: Iterable[Sequence[list[Any]]],
    *,
    partition_cols: Sequence[str],
    max_rows_per_file: int | None,
    save: "ExternalDatasetWrite",
    fs_kwargs: dict[str, Any] | None = None,
    **kwargs: Any,
) -> list[File]:
    """Publish Hive-partitioned Parquet files through ``staged_file(mode="create")``
    so write-only cloud buckets, local pins, case-insensitive filesystems, and
    atomic rollback work identically to single-file and sharded saves."""
    client = target_client(target, fs_kwargs)
    if is_dir_occupied(client, target):
        raise FileExistsError(
            errno.EEXIST, "Directory already exists", client.get_uri(target.path)
        )
    schema = parquet_schema(signal_schema)
    part_list = list(partition_cols)
    part_set = set(part_list)
    if set(schema.names) <= part_set:
        raise ValueError("partition_cols must leave at least one column in the files")
    body_schema = pa.schema([f for f in schema if f.name not in part_set])
    col_types = [schema.field(c).type for c in part_list]
    encoded_cols = [quote(c, safe="") for c in part_list]
    base, tag = target.path.rstrip("/"), uuid4().hex[:12]
    overall_null_free = set(schema.names)
    leaves = _required_nested_leaves(signal_schema)
    out: list[File] = []
    attempted_paths: list[str] = []
    seg_cache: list[dict[Any, str]] = [{} for _ in part_list]
    local_root = (
        client.fs._strip_protocol(target.get_fs_path())
        if isinstance(client.fs, LocalFileSystem)
        else None
    )
    seen_prefixes: set[tuple[str, ...]] = set()

    try:
        with safe_closing(column_chunks):
            for table in _tables(schema, column_chunks):
                if not table.num_rows:
                    continue
                groups: dict[tuple[str, ...], list[int]] = {}
                key_rows = zip(
                    *(table.column(c).to_pylist() for c in part_list), strict=True
                )
                for row_idx, raw_vals in enumerate(key_rows):
                    segs = tuple(
                        cache.get(v)
                        or cache.setdefault(v, f"{ec}={_hive_segment_value(v, ct)}")
                        for ec, v, ct, cache in zip(
                            encoded_cols, raw_vals, col_types, seg_cache, strict=True
                        )
                    )
                    groups.setdefault(segs, []).append(row_idx)
                for segs, indices in groups.items():
                    if local_root is not None:
                        for depth in range(1, len(segs) + 1):
                            prefix = segs[:depth]
                            if prefix not in seen_prefixes:
                                if os.path.exists(os.path.join(local_root, *prefix)):
                                    raise ValueError(
                                        f"Hive partition {segs[depth - 1]!r} conflicts "
                                        "with another partition on this filesystem"
                                    )
                                seen_prefixes.add(prefix)
                    part = table.take(indices)
                    step = max_rows_per_file or part.num_rows
                    for start in range(0, part.num_rows, step):
                        sub = part.slice(start, step)
                        if leaves and sub.num_rows:
                            leaf_batch(target, leaves, sub)
                        sub_nf = _null_free(sub)
                        overall_null_free.intersection_update(sub_nf)
                        rel = (
                            f"{base}/{'/'.join(segs)}/part-{len(out):05d}-{tag}.parquet"
                        ).lstrip("/")
                        part_file = File(source=target.source, path=rel)
                        part_file._set_stream(target._catalog)  # type: ignore[arg-type]
                        attempted_paths.append(part_file.get_fs_path())
                        body = sub.drop_columns(part_list)
                        with staged_file(
                            part_file,
                            fs_kwargs,
                            mode="create",
                            save=save,
                            committed=out,
                        ) as sink:
                            _write_parquet_tables(
                                sink,
                                signal_schema,
                                body_schema,
                                (body,),
                                extra_null_free=sub_nf & part_set,
                                **kwargs,
                            )
        if not out:
            rel = f"{base}/part-00000-{tag}.parquet".lstrip("/")
            empty_target = File(source=target.source, path=rel)
            empty_target._set_stream(target._catalog)  # type: ignore[arg-type]
            attempted_paths.append(empty_target.get_fs_path())
            written = write_single_file(
                empty_target,
                signal_schema,
                (),
                fs_kwargs=fs_kwargs,
                mode="create",
                save=save,
            )
            assert written is not None
            return [written]
    except BaseException as exc:
        _rollback_published_shards(
            client,
            target,
            out,
            save,
            remove_root=True,
            attempted_paths=attempted_paths,
            exc=exc,
        )
        raise
    save.signal_schema = _marked_signal_schema(signal_schema, overall_null_free)
    save.published_uri = client.get_uri(target.path)
    return out


def write_parquet_directory(
    target: File,
    signal_schema: SignalSchema,
    column_chunks: Iterable[Sequence[list[Any]]],
    *,
    partition_cols: Sequence[str] = (),
    max_rows_per_file: int | None = None,
    max_shard_bytes: int | None = None,
    save: "ExternalDatasetWrite",
    fs_kwargs: dict[str, Any] | None = None,
    **kwargs: Any,
) -> list[File]:
    """Write a new versioned Parquet directory (sharded or Hive-partitioned)
    for ``save(to=)`` without overwriting existing files."""
    if not partition_cols:
        limit = max_rows_per_file or _DEFAULT_MAX_ROWS_PER_FILE
        return _write_parquet_shards(
            target,
            signal_schema,
            column_chunks,
            limit,
            max_shard_bytes=max_shard_bytes,
            fs_kwargs=fs_kwargs,
            mode="create",
            save=save,
            **kwargs,
        )
    return _write_partitioned_save(
        target,
        signal_schema,
        column_chunks,
        partition_cols=partition_cols,
        max_rows_per_file=max_rows_per_file,
        save=save,
        fs_kwargs=fs_kwargs,
        **kwargs,
    )


def _write_partitioned_parquet(  # noqa: C901
    target: File,
    signal_schema: SignalSchema,
    column_chunks: Iterable[Sequence[list[Any]]],
    *,
    partition_cols: list[str],
    max_rows_per_file: int | None = None,
    fs_kwargs: dict[str, Any] | None = None,
    **kwargs: Any,
) -> list[File]:
    kwargs["max_rows_per_file"] = max_rows_per_file
    # write_to_dataset takes its row-group limit from row_group_size or chunk_size.
    if kwargs.get("row_group_size") is None and kwargs.get("chunk_size") is None:
        group_size = kwargs.pop("max_rows_per_group", None)
        if group_size is None and max_rows_per_file is not None:
            group_size = min(max_rows_per_file, _DEFAULT_MAX_ROWS_PER_FILE)
        kwargs["row_group_size"] = group_size
    schema = parquet_schema(signal_schema)
    # Hive keeps partition values in the path: a file with no other column has no rows.
    if set(schema.names) <= set(partition_cols):
        raise ValueError("partition_cols must leave at least one column in the files")
    client = target_client(target, fs_kwargs)
    fs, root = client.fs, target.get_fs_path()
    if isinstance(client, ClientS3):
        kwargs.setdefault("create_dir", False)
    paths: dict[str, int] = {}
    user_visitor = kwargs.pop("file_visitor", None)
    metadata_collector = kwargs.pop("metadata_collector", None)
    if metadata_collector is not None and user_visitor is not None:
        raise ValueError(
            "The 'metadata_collector' argument is not supported. "
            "Use only 'file_visitor' instead."
        )
    tmpl = kwargs.pop("basename_template", None)
    behavior = kwargs.pop("existing_data_behavior", None)
    old = _parquet_parts(client, target) if behavior is None else []
    old_rels = {client.rel_path(p) for p in old}
    if behavior is None and tmpl is None:
        tmpl = f"part-{{i}}-{uuid4().hex[:12]}.parquet"
    part_counts: dict[tuple, int] = {}

    def visit(wf: Any) -> None:
        if user_visitor is not None:
            user_visitor(wf)
        if metadata_collector is not None:
            metadata_collector.append(wf.metadata)
        paths[wf.path] = wf.size

    try:
        with safe_closing(column_chunks):
            for table in _tables(schema, column_chunks):
                for key, part in _partition_parts(table, partition_cols):
                    wrote = bool(part_counts)
                    idx = part_counts.get(key, 0)
                    part_counts[key] = idx + 1
                    part_kw = dict(kwargs)
                    if tmpl is not None:
                        part_kw["basename_template"] = (
                            tmpl.replace("{i}", f"{idx}-{{i}}")
                            if idx and "{i}" in tmpl
                            else tmpl
                        )
                    if behavior is not None:
                        part_kw["existing_data_behavior"] = (
                            "overwrite_or_ignore"
                            if (behavior == "error" and wrote)
                            or (behavior == "delete_matching" and idx)
                            else behavior
                        )
                    marked = _marked_signal_schema(signal_schema, _null_free(part))
                    pq.write_to_dataset(
                        part.replace_schema_metadata(
                            parquet_metadata(marked, PARQUET_FORMAT_VERSION)
                        ),
                        root_path=root,
                        partition_cols=partition_cols,
                        filesystem=fs,
                        file_visitor=visit,
                        **part_kw,
                    )
        prefix, base = f"{root.rstrip('/')}/", target.path.rstrip("/")
        out: list[File] = []
        for p, size in paths.items():
            rel = f"{base}/{p.removeprefix(prefix)}" if base else p.removeprefix(prefix)
            f = written_file_info(client, rel, size)
            f._set_stream(target._catalog)  # type: ignore[arg-type]
            out.append(f)
    except BaseException:
        if behavior is None:
            _remove_partition_files(
                client, root, list(paths), keep_rels=old_rels, best_effort=True
            )
        raise
    if behavior is None and old:
        written_rels = {client.rel_path(p) for p in paths}
        _remove_partition_files(client, root, old, keep_rels=written_rels)
    return out


def _tables(
    schema: pa.Schema, column_chunks: Iterable[Sequence[list[Any]]]
) -> Iterator[pa.Table]:
    for chunk in column_chunks:
        arrays = [to_arrow(v, f.type) for v, f in zip(chunk, schema, strict=True)]
        yield pa.Table.from_arrays(arrays, schema=schema)


def _null_free(table: pa.Table) -> set[str]:
    columns = zip(table.column_names, table.columns, strict=True)
    return {name for name, column in columns if not column.null_count}


def _marked_signal_schema(
    signal_schema: SignalSchema, null_free: set[str]
) -> SignalSchema:
    """The signal schema with each signal holding a null optional."""
    return SignalSchema(optional_unless_null_free(signal_schema.values, null_free))


def _required_nested_leaves(signal_schema: SignalSchema) -> list["Leaf"]:
    leaves: list[Leaf] = []
    for name, anno in signal_schema.values.items():
        if name != "sys" and (
            ModelStore.is_pydantic(anno) or union_layout(anno) is not None
        ):
            add_leaves(
                leaves,
                anno if ModelStore.is_pydantic(anno) else anno | None,
                name,
                None,
            )
    return leaves


def _partition_parts(
    table: pa.Table, partition_cols: list[str]
) -> Iterator[tuple[tuple[str, ...], pa.Table]]:
    """The table's rows split by their partition values, one part per file."""
    rows: dict[tuple[str, ...], list[int]] = {}
    keys = zip(*(table.column(c).to_pylist() for c in partition_cols), strict=True)
    for i, key in enumerate(keys):
        k = tuple(HIVE_NULL if v is None else str(v) for v in key)
        rows.setdefault(k, []).append(i)
    for key, indices in rows.items():
        yield key, table.take(indices)
