"""Writers of Parquet and Lance files."""

import base64
import errno
import os
from collections.abc import Iterable, Iterator, Sequence
from contextlib import nullcontext, suppress
from functools import partial
from typing import Any, BinaryIO, Literal

import pyarrow as pa
import pyarrow.parquet as pq
from fsspec.implementations.local import LocalFileSystem

from datachain.client.publish import (
    staged_file,
    target_client,
)
from datachain.lib.arrow_format import (
    DATACHAIN_FORMAT_VERSION,
    DATACHAIN_TABLE_VERSION_KEY,
    PARQUET_FORMAT_VERSION,
    optional_unless_null_free,
    parquet_metadata,
    parquet_schema,
    to_arrow,
)
from datachain.lib.file import File
from datachain.lib.lance_io import (
    has_lance_versions,
    holds_non_lance,
    lance_storage_options,
    lance_table_version,
    nest_lance,
    require_lance,
)
from datachain.lib.signal_schema import SignalSchema
from datachain.utils import safe_closing

# A Hive directory's value for null, as Hive, Spark and pyarrow write it.
HIVE_NULL = "__HIVE_DEFAULT_PARTITION__"
_DEFAULT_MAX_ROWS_PER_FILE = 1024 * 1024
# Rows buffered for one Lance data file, at most; Lance reads a stream on its own
# thread, where the warehouse connection can't be used.
LANCE_WRITE_BUFFER_BYTES = 256 * 2**20


def write_single_file(
    fmt: str,
    target: File | BinaryIO,
    signal_schema: SignalSchema,
    column_chunks: Iterable[Sequence[list[Any]]],
    *,
    fs_kwargs: dict[str, Any] | None = None,
    mode: str = "overwrite",
    **kwargs: Any,
) -> None:
    if mode not in ("overwrite", "create"):
        raise ValueError(f"Unsupported write mode: {mode!r}")
    if mode == "create" and not isinstance(target, File):
        raise ValueError("mode='create' requires a File target")
    pq_schema = parquet_schema(signal_schema)
    is_l = fmt == "lance"
    out_schema = pa.schema(nest_lance(pq_schema)[0]) if is_l else pq_schema
    stage_cm = (
        staged_file(target, fs_kwargs, mode=mode)
        if isinstance(target, File)
        else nullcontext(target)
    )

    with safe_closing(column_chunks), stage_cm as sink:
        if fmt == "parquet":
            writer_cm: Any = pq.ParquetWriter(sink, out_schema, **kwargs)
        else:
            writer_cm = require_lance().file.LanceFileWriter(
                str(sink), out_schema, **kwargs
            )
        null_free = set(pq_schema.names)
        with writer_cm as writer:
            for table in _tables(pq_schema, column_chunks):
                null_free &= _null_free(table)
                if is_l:
                    cols = nest_lance(pq_schema, table.columns)[1]
                    table = pa.Table.from_arrays(cols, schema=out_schema)
                (writer.write_batch if is_l else writer.write_table)(table)
            marked = _marked_signal_schema(signal_schema, null_free)
            if fmt == "parquet":
                meta = parquet_metadata(marked, PARQUET_FORMAT_VERSION)
                final = out_schema.with_metadata(meta)
                arrow_schema = base64.b64encode(final.serialize().to_pybytes())
                writer.add_key_value_metadata({**meta, b"ARROW:schema": arrow_schema})
            elif is_l:
                for k, v in parquet_metadata(marked, DATACHAIN_FORMAT_VERSION).items():
                    writer.add_schema_metadata(k.decode(), v.decode())


def write_lance(
    target: File,
    signal_schema: SignalSchema,
    column_chunks: Iterable[Sequence[list[Any]]],
    *,
    mode: Literal["create", "overwrite"] = "create",
    table: bool = True,
    fs_kwargs: dict[str, Any] | None = None,
    storage_options: dict[str, Any] | None = None,
    **kwargs: Any,
) -> None:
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
        if has_table and (not table or mode == "create"):
            raise FileExistsError(errno.EEXIST, "Lance table already exists", uri)
        if not table:
            if mode == "create" and client.fs.exists(dst_path):
                raise FileExistsError(errno.EEXIST, "File already exists", uri)
            write_single_file(
                "lance",
                target,
                signal_schema,
                column_chunks,
                fs_kwargs=fs_kwargs,
                mode=mode,
                **kwargs,
            )
            return
        has_file = False
        if not has_table:
            with suppress(Exception):
                has_file = holds_non_lance(client, dst_path)
        if has_file:
            raise FileExistsError(
                errno.EEXIST, "Not a Lance table, already exists", uri
            )
        if has_table and version is None:
            version = lance.dataset(dst_path, storage_options=opts).version
        read_ver = version or 0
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
        write_frags = partial(
            lance.fragment.write_fragments,
            dataset_uri=dst_path,
            schema=raw_schema,
            mode=mode,
            storage_options=opts,
            **kwargs,
        )
        try:
            for tbl in _tables(s, column_chunks):
                null_free &= _null_free(tbl)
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
            lance.LanceDataset.commit(
                dst_path,
                lance.LanceOperation.Overwrite(
                    raw_schema.with_metadata(
                        parquet_metadata(marked, DATACHAIN_FORMAT_VERSION)
                        | {DATACHAIN_TABLE_VERSION_KEY: str(read_ver + 1).encode()}
                    ),
                    fragments,
                ),
                read_version=read_ver,
                max_retries=0,
                storage_options=opts,
                enable_stable_row_ids=kwargs.get("enable_stable_row_ids"),
            )
        except BaseException as exc:
            if isinstance(client.fs, LocalFileSystem):
                _cleanup_local_lance_fragments(dst_path, fragments, created_dir)
            msg = str(exc).lower()
            if mode == "create" and (
                isinstance(exc, lance.commit.CommitConflictError)
                or "already exists" in msg
            ):
                raise FileExistsError(
                    errno.EEXIST, "Lance table already exists", uri
                ) from exc
            raise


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


def write_parquet(
    target: File | BinaryIO,
    signal_schema: SignalSchema,
    column_chunks: Iterable[Sequence[list[Any]]],
    *,
    fs_kwargs: dict[str, Any] | None = None,
    partition_cols: list[str] | None = None,
    **kwargs: Any,
) -> None:
    """Write the signals' columns to Parquet, typed by the signals. The signal
    schema each file stores marks optional each signal the file holds a null for."""
    if not partition_cols:
        write_single_file(
            "parquet", target, signal_schema, column_chunks, fs_kwargs=fs_kwargs,
            **kwargs,
        )  # fmt: skip
        return
    assert isinstance(target, File)
    schema = parquet_schema(signal_schema)
    # Hive keeps partition values in the path: a file with no other column has no rows.
    if set(schema.names) <= set(partition_cols):
        raise ValueError("partition_cols must leave at least one column in the files")
    fs, root = target_client(target, fs_kwargs).fs, target.get_fs_path()
    user_visitor = kwargs.pop("file_visitor", None)
    metadata_collector = kwargs.pop("metadata_collector", None)
    if metadata_collector is not None and user_visitor is not None:
        raise ValueError(
            "The 'metadata_collector' argument is not supported. "
            "Use only 'file_visitor' instead."
        )
    tmpl = kwargs.pop("basename_template", None)
    behavior = kwargs.pop("existing_data_behavior", None)
    part_counts: dict[tuple, int] = {}

    def visit(wf: Any) -> None:
        if user_visitor is not None:
            user_visitor(wf)
        if metadata_collector is not None:
            metadata_collector.append(wf.metadata)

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
