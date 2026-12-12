import errno
import logging
import numbers
import os
import posixpath
import stat
import sys
import uuid
from collections.abc import Iterator, Sequence
from contextlib import suppress
from datetime import datetime
from typing import TYPE_CHECKING, Any, BinaryIO

from datachain import json
from datachain.lib.data_model import DataType
from datachain.query import Session
from datachain.utils import safe_closing

if TYPE_CHECKING:
    from typing import Self

    from typing_extensions import ParamSpec

    from .datachain import DataChain

    P = ParamSpec("P")

logger = logging.getLogger("datachain")

DEFAULT_PARQUET_CHUNK_SIZE = 100_000
DEFAULT_PARQUET_SHARD_ROW_GROUP_BYTES = 32 * 1024 * 1024


def _validate_positive_int(name: str, value: Any) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Integral)
        or int(value) <= 0
    ):
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _estimate_value_bytes(val: Any) -> int:
    """Approximate uncompressed byte size of a flattened DB leaf value."""
    if val is None or isinstance(val, (int, float, datetime)):
        return 1 if isinstance(val, bool) else 8
    if isinstance(val, str):
        return 4 + (len(val) if val.isascii() else len(val.encode("utf-8")))
    if isinstance(val, (bytes, bytearray)):
        return 4 + len(val)
    if isinstance(val, (list, tuple)):
        return 4 + sum(_estimate_value_bytes(x) for x in val)
    if isinstance(val, dict):
        return 4 + sum(
            _estimate_value_bytes(k) + _estimate_value_bytes(v) for k, v in val.items()
        )
    return sys.getsizeof(val)


def _iter_columnar_chunks(
    chain: "DataChain",
    chunk_size: int,
    max_row_group_bytes: int | None,
    *,
    has_columns: bool,
) -> Iterator[list[list[Any]]]:
    """Yield columnar chunks bounded by `chunk_size` and `max_row_group_bytes`."""
    if max_row_group_bytes is None:
        _, chunks = chain.to_columnar_data_with_names(
            chunk_size, include_sentinels=True
        )
        yield from chunks
        return

    with safe_closing(chain._leaf_values(include_sentinels=True)) as rows_iter:
        buf: list[tuple[Any, ...]] = []
        buf_bytes = 0
        for row in rows_iter:
            row_bytes = sum(_estimate_value_bytes(v) for v in row)
            if buf and (
                len(buf) >= chunk_size or buf_bytes + row_bytes > max_row_group_bytes
            ):
                yield (
                    [list(col) for col in zip(*buf, strict=True)] if has_columns else []
                )
                buf = []
                buf_bytes = 0
            buf.append(row)
            buf_bytes += row_bytes
        if buf:
            yield [list(col) for col in zip(*buf, strict=True)] if has_columns else []


def _prepare_shard_dir(
    dir_path: str | os.PathLike[str], fsspec_fs: Any, *, is_remote_uri: bool
) -> bool:
    """Ensure shard directory exists and has no existing `part-*.parquet` files."""
    dir_str = os.fspath(dir_path)
    if fsspec_fs is not None:
        try:
            entries = fsspec_fs.ls(dir_str, detail=True)
            created = False
        except FileNotFoundError:
            entries = []
            created = True
        strip = getattr(fsspec_fs, "_strip_protocol", None)
        stripped = (strip(dir_str) if strip else dir_str).rstrip("/")
        if any(
            e["name"].rstrip("/") == stripped
            and e.get("type") != "directory"
            and not (e["name"].endswith("/") and e.get("size", 0) == 0)
            for e in entries
        ):
            raise FileExistsError(f"{dir_str!r} is a file, expected a directory")
        names = [
            posixpath.basename(e["name"].rstrip("/"))
            for e in entries
            if e["name"].rstrip("/") != stripped
        ]
    else:
        try:
            os.makedirs(dir_path)
            created = True
        except FileExistsError:
            if not os.path.isdir(dir_path):
                raise
            created = False
        names = os.listdir(dir_path)

    for name in names:
        if name.startswith("part-") and name.endswith(".parquet"):
            raise FileExistsError(f"{dir_str!r} already contains shard file {name!r}")
    return created and not is_remote_uri


class _ParquetSink:
    """Single-file or byte-sharded Parquet writer with safe cleanup on error."""

    def __init__(
        self,
        path: str | os.PathLike[str] | BinaryIO,
        fsspec_fs: Any,
        max_shard_bytes: int | None,
        is_remote_uri: bool,
        pq_kwargs: dict[str, Any],
        created_dir: bool = False,
    ) -> None:
        self._path = path
        self._fs = fsspec_fs
        self._max_shard_bytes = max_shard_bytes
        self._join = posixpath.join if is_remote_uri else os.path.join
        self._kwargs = pq_kwargs
        self._created_dir = created_dir
        self._writer: Any = None
        self._stream: Any = None
        self._tmp_path: str | None = None
        self._final_path: str | None = None
        self._created: list[str] = []

    @staticmethod
    def _abort_remote(writer: Any, stream: Any) -> None:
        # Keep writer alive until stream is discarded and marked closed so C++
        # ~FileWriterImpl() cannot flush a footer into an open remote upload,
        # and AbstractBufferedFile.__del__ cannot commit on GC.
        if writer is not None:
            writer.is_open = False
        if stream is not None:
            try:
                if hasattr(stream, "discard"):
                    stream.discard()
            finally:
                try:
                    stream.closed = True
                except AttributeError:
                    with suppress(Exception):
                        stream.close()

    def _close_writer(self, *, abort: bool = False) -> None:
        writer, self._writer = self._writer, None
        stream, self._stream = self._stream, None
        if self._fs is not None:
            if abort:
                self._abort_remote(writer, stream)
                return
            try:
                if writer is not None:
                    writer.close()
            except Exception:
                with suppress(Exception):
                    self._abort_remote(writer, stream)
                raise
            if stream is not None:
                stream.close()
            return
        try:
            if writer is not None:
                if abort and stream is not None:
                    writer.is_open = False
                else:
                    writer.close()
        finally:
            if stream is not None:
                stream.close()

    def _open_writer(self, schema: Any) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        if self._max_shard_bytes is not None:
            assert isinstance(self._path, (str, os.PathLike))
            target: Any = self._join(
                os.fspath(self._path), f"part-{len(self._created):05d}.parquet"
            )
        else:
            target = self._path

        if isinstance(target, (str, os.PathLike)):
            path_str = os.fspath(target)
            if self._fs is not None:
                self._stream = self._fs.open(path_str, "wb")
                if self._max_shard_bytes is not None:
                    self._created.append(path_str)
            elif self._max_shard_bytes is None:
                trailing_sep = path_str.endswith(os.sep) or (
                    os.altsep is not None and path_str.endswith(os.altsep)
                )
                if trailing_sep or os.path.isdir(path_str):
                    raise IsADirectoryError(
                        errno.EISDIR, os.strerror(errno.EISDIR), path_str
                    )
                resolved = os.path.realpath(path_str)
                try:
                    st = os.stat(resolved)
                except FileNotFoundError:
                    st = None
                if st is None or stat.S_ISREG(st.st_mode):
                    # Stage local regular-file writes so errors never clobber targets.
                    parent = os.path.dirname(resolved)
                    tmp = os.path.join(parent, f".dc-{uuid.uuid4().hex}.tmp")
                    if st is not None:
                        existing_mode = stat.S_IMODE(st.st_mode)
                        fd = os.open(
                            tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, existing_mode
                        )
                        os.close(fd)
                        self._created.append(tmp)
                        with suppress(OSError):
                            os.chmod(tmp, existing_mode)
                    self._stream = pa.OSFile(tmp, "wb")
                    self._tmp_path = tmp
                    self._final_path = resolved
                    if st is None:
                        self._created.append(tmp)
                else:
                    # Special files (/dev/null, FIFOs, etc.) must be written directly.
                    self._stream = pa.OSFile(resolved, "wb")
            else:
                self._stream = pa.OSFile(path_str, "wb")
                self._created.append(path_str)
            writer_target: Any = self._stream
        else:
            writer_target = target

        self._writer = pq.ParquetWriter(writer_target, schema, **self._kwargs)

    def write(self, table: Any) -> None:
        if self._writer is None:
            self._open_writer(table.schema)
        self._writer.write_table(table)
        if (
            self._max_shard_bytes is not None
            and table.num_rows > 0
            and self._stream is not None
            and self._stream.tell() >= self._max_shard_bytes
        ):
            self._close_writer()

    def __enter__(self) -> "Self":
        return self

    def __exit__(self, exc_type: type[BaseException] | None, *_: object) -> None:
        completed = False
        try:
            try:
                self._close_writer(abort=exc_type is not None)
                if exc_type is None and self._tmp_path and self._final_path:
                    os.replace(self._tmp_path, self._final_path)
                    self._created.remove(self._tmp_path)
            except Exception:
                if exc_type is None:
                    raise
                logger.debug(
                    "Failed to close ParquetWriter during cleanup", exc_info=True
                )
            completed = exc_type is None
        finally:
            if not completed:
                if self._created:
                    rm = self._fs.rm if self._fs is not None else os.unlink
                    for p in self._created:
                        with suppress(Exception):
                            rm(p)
                if self._created_dir:
                    assert isinstance(self._path, (str, os.PathLike))
                    with suppress(Exception):
                        os.rmdir(os.fspath(self._path))


def _resolve_fs(
    chain: "DataChain",
    path: str | os.PathLike[str] | BinaryIO,
    fs_kwargs: dict[str, Any] | None,
) -> tuple[str | os.PathLike[str] | BinaryIO, Any, bool]:
    if not (isinstance(path, str) and "://" in path):
        return path, None, False

    if path.lower().startswith("file://"):
        from urllib.parse import urlparse
        from urllib.request import url2pathname

        parsed = urlparse(path)
        netloc = (
            "" if parsed.netloc.lower() in ("", "localhost") else f"//{parsed.netloc}"
        )
        return url2pathname(netloc + parsed.path), None, False

    from datachain.client.fsspec import Client

    client = Client.get_implementation(path)
    storage = client.storage_uri(client.split_url(path)[0])
    merged_kwargs = {
        **chain._query.catalog.client_config_for(storage),
        **(fs_kwargs or {}),
    }
    return path, client.create_fs(**merged_kwargs), True


def to_parquet_chain(
    chain: "DataChain",
    path: str | os.PathLike[str] | BinaryIO,
    partition_cols: Sequence[str] | None = None,
    chunk_size: int = DEFAULT_PARQUET_CHUNK_SIZE,
    fs_kwargs: dict[str, Any] | None = None,
    *,
    max_row_group_bytes: int | None = None,
    max_shard_bytes: int | None = None,
    **kwargs: Any,
) -> None:
    """Save a chain to a Parquet file, partitioned dataset, or sharded directory."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from datachain.lib.arrow import (
        DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY,
        _to_arrow,
        export_schema,
    )

    chunk_size = _validate_positive_int("chunk_size", chunk_size)
    if max_row_group_bytes is not None:
        max_row_group_bytes = _validate_positive_int(
            "max_row_group_bytes", max_row_group_bytes
        )
    if max_shard_bytes is not None:
        max_shard_bytes = _validate_positive_int("max_shard_bytes", max_shard_bytes)
        if partition_cols:
            raise ValueError("max_shard_bytes cannot be combined with partition_cols")
        if not isinstance(path, (str, os.PathLike)):
            raise ValueError(
                "max_shard_bytes requires a directory path, not a file-like object"
            )
        if max_row_group_bytes is None:
            max_row_group_bytes = min(
                DEFAULT_PARQUET_SHARD_ROW_GROUP_BYTES, max_shard_bytes
            )

    path, fsspec_fs, is_remote_uri = _resolve_fs(chain, path, fs_kwargs)
    _partition_cols = list(partition_cols) if partition_cols else None

    signal_schema = chain._effective_signals_schema
    meta = json.dumps(signal_schema.serialize(), ensure_ascii=False).encode("utf-8")
    schema = export_schema(signal_schema).with_metadata(
        {DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY: meta}
    )

    def _to_table(chunk: Sequence[list[Any]]) -> pa.Table:
        arrays = [_to_arrow(col, f.type) for col, f in zip(chunk, schema, strict=True)]
        return pa.Table.from_arrays(arrays, schema=schema)

    chunks = _iter_columnar_chunks(
        chain, chunk_size, max_row_group_bytes, has_columns=bool(len(schema))
    )

    with safe_closing(chunks):
        if _partition_cols:
            for chunk in chunks:
                pq.write_to_dataset(
                    _to_table(chunk),
                    root_path=path,
                    partition_cols=_partition_cols,
                    filesystem=fsspec_fs,
                    **kwargs,
                )
            return

        created_shard_dir = False
        if max_shard_bytes is not None:
            assert isinstance(path, (str, os.PathLike))
            created_shard_dir = _prepare_shard_dir(
                path, fsspec_fs, is_remote_uri=is_remote_uri
            )

        with _ParquetSink(
            path,
            fsspec_fs,
            max_shard_bytes,
            is_remote_uri,
            kwargs,
            created_dir=created_shard_dir,
        ) as sink:
            wrote = False
            for chunk in chunks:
                sink.write(_to_table(chunk))
                wrote = True
            if not wrote:
                empty = pa.Table.from_arrays(
                    [pa.array([], f.type) for f in schema], schema=schema
                )
                sink.write(empty)


def read_parquet(
    path: str | os.PathLike[str] | list[str] | list[os.PathLike[str]],
    partitioning: Any = "hive",
    output: dict[str, DataType] | None = None,
    column: str = "",
    model_name: str = "",
    source: bool = True,
    session: Session | None = None,
    settings: dict | None = None,
    columns: Sequence[str] | None = None,
    **kwargs: Any,
) -> "DataChain":
    """Generate chain from Parquet files.

    Files written with `to_parquet()` include embedded schema metadata, so
    reading them back restores exact Python types (models, `File`, `dict`,
    `Union`, etc.); for external Parquet files, types are inferred from the
    file schema.

    Parameters:
        path: Local path or storage URI, e.g. `s3://`, `gs://`, `az://`, `hf://`.
            Supports `*`, `**`, `?`, `{a,b}`, and `{1..9}` glob patterns.
        partitioning: Any pyarrow partitioning schema.
        output: Result names and Python types as a dictionary, assigned by
            insertion order with exactly one field per column read. Use `columns`
            to select inputs by name. Omit to infer names and types. For Parquet
            written by DataChain, each field takes one signal picked by `columns`,
            or one top-level signal.
        column: Created column name.
        model_name: Generated model name.
        source: Whether to include info about the source file. It is named
            "source", or the first free "cN_source" if that name is taken.
        session: Session to use for the chain.
        settings: Settings to use for the chain.
        columns: Input columns to read, in order. Accepts original or normalized
            names, e.g. "ZIP Code" or "zip_code". For Parquet exported by DataChain,
            it picks signals as `select()` does, e.g. "p.x". Omit to read only the
            columns the chain uses; all are read with `output` or `column`, or for
            Parquet exported by DataChain.
        kwargs: Parameters to pass to `read_storage`. A directory or glob is
            listed once and the listing is reused for 4 hours, so files added or
            changed since are missed or fail to read. Pass `update=True` to list
            it again.

    Example:
        Read a file or files matching a pattern:
        ```py
        import datachain as dc

        chain = dc.read_parquet("s3://mybucket/file.parquet")
        chain = dc.read_parquet("s3://mybucket/dir/**/*.parquet")
        ```

        Select and rename columns from an ordinary Parquet file with `a, b, c`:
        ```py
        chain = dc.read_parquet(
            "s3://mybucket/file.parquet",
            columns=["c", "a"],
            output={"x": float, "y": float},
        )  # x receives c; y receives a
        ```
        `output={"c": float}` alone supplies one field for three columns and raises
        an error. Use `columns=["c"]` to select c.
    """
    from .storage import read_storage

    chain = read_storage(path, session=session, settings=settings, **kwargs)
    return chain.parse_tabular(
        output=output,
        column=column,
        model_name=model_name,
        source=source,
        columns=columns,
        format="parquet",
        partitioning=partitioning,
    )
