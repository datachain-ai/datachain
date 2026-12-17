import asyncio
import copy
import hashlib
import io
import shutil
import sys
import tempfile
import threading
import types
import weakref
import zipfile
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, suppress
from datetime import datetime
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Literal,
    Union,
    get_args,
    get_origin,
)
from urllib.parse import unquote

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from fsspec.implementations.local import LocalFileSystem
from pyarrow._csv import ParseOptions
from pyarrow.dataset import (
    CsvFileFormat,
    Dataset,
    FileSystemDataset,
    HivePartitioning,
    ParquetFileFormat,
    ParquetFileFragment,
    dataset,
    get_partition_keys,
)
from pyarrow.fs import FileInfo, FileType, FSSpecHandler, PyFileSystem

from datachain import json
from datachain.data_storage.codec import to_json_text
from datachain.fs.reference import ReferenceFileSystem
from datachain.lib import parquet_ranges
from datachain.lib.arrow_filter import (
    filter_fields,
    filter_type_compatible,
    to_arrow_filter,
)
from datachain.lib.arrow_format import (
    DEFAULT_BATCH_SIZE,
    add_leaves,
    align_arrow,
    check_format_version,
    col_name_map,
    decode_struct_schema,
    flatten_structs,
    format_version,
    get_datachain_schema,
    has_struct,
    is_written_by_datachain,
    leaf_batch,
    missing_file_columns,
    optional_unless_null_free,
    parquet_schema,
)
from datachain.lib.convert.flatten import classify_field, flatten, iter_field_columns
from datachain.lib.convert.unflatten import ABSENT, unflatten_to_json_pos
from datachain.lib.data_model import (
    NULLABLE_SCALARS,
    TYPE_TAG_FIELD,
    arm_for_tag,
    arm_selector,
    dict_to_data_model,
    is_mapping_annotation,
    is_sequence_annotation,
    is_tuple_annotation,
    union_layout,
    unwrap_optional,
)
from datachain.lib.dc.utils import DatasetPrepareError, Sys, SysRand
from datachain.lib.file import ArrowRow, File
from datachain.lib.lance_io import (
    LanceDataset,
    LanceTableDataset,
    open_lance_dataset,
)
from datachain.lib.model_store import ModelStore
from datachain.lib.signal_schema import SignalSchema, SignalSchemaError
from datachain.lib.udf import Generator
from datachain.lib.utils import normalize_col_names, unique_name
from datachain.progress import tqdm
from datachain.query.schema import DEFAULT_DELIMITER
from datachain.utils import safe_closing

if TYPE_CHECKING:
    import pyarrow.parquet as pq
    from datasets.features.features import Features
    from fsspec import Callback
    from pydantic import BaseModel

    from datachain.client import Client
    from datachain.lib.arrow_format import Leaf, ParentTag
    from datachain.lib.data_model import DataType, UnionLayout
    from datachain.lib.dc import DataChain


SCHEMA_READ_THREADS = 32


_SYS_RAND = "sys.rand"


_MIXED_FILES = (
    "With columns or output, files written by DataChain can't be read with other files"
)


def fix_pyarrow_format(format, parse_options=None):
    # Re-init invalid row handler: https://issues.apache.org/jira/browse/ARROW-17641
    if (
        format
        and isinstance(format, CsvFileFormat)
        and parse_options
        and isinstance(parse_options, ParseOptions)
    ):
        format.parse_options = parse_options
    return format


def is_parquet(format) -> bool:
    return format == "parquet" or isinstance(format, ParquetFileFormat)


# CSV options that decide where a file's rows and columns start.
_CSV_READ_OPTIONS = (
    "column_names",
    "autogenerate_column_names",
    "skip_rows",
    "skip_rows_after_names",
)
_CSV_PARSE_OPTIONS = (
    "delimiter",
    "quote_char",
    "double_quote",
    "escape_char",
    "newlines_in_values",
    "ignore_empty_lines",
)


# A partial read prefetches files up to this size and reads larger ones in parts.
PARTIAL_READ_PREFETCH_MAX_SIZE = 8 * 1024 * 1024
# Row groups smaller than this on average are scanned in one pass rather than
# reading filter columns and rest columns separately per group.
SMALL_ROW_GROUP_BYTES = 16 * 2**20


_SPOOL_CHUNK_SIZE = 1024 * 1024


class _ManagedStream:
    """Keeps a context-managed stream open until closed by PyArrow."""

    def __init__(self, cm: Any):
        self._stream = cm.__enter__()
        self._finalizer = weakref.finalize(self, cm.__exit__, None, None, None)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    @property
    def closed(self) -> bool:
        return not self._finalizer.alive or getattr(self._stream, "closed", False)

    def close(self) -> None:
        self._finalizer()


def _spool_to_tempfile(stream: Any, chunk_size: int = _SPOOL_CHUNK_SIZE) -> Any:
    tmp = tempfile.TemporaryFile()  # noqa: SIM115
    try:
        with closing(stream):
            shutil.copyfileobj(stream, tmp, length=chunk_size)
        tmp.seek(0)
        return _ManagedStream(tmp)
    except BaseException:
        tmp.close()
        raise


class _PartialReadHandler(FSSpecHandler):
    """Lets pyarrow read the exact object a File describes.

    A File can come from a listing that is hours old or saved in a dataset, so the
    object at its path may have changed since. pyarrow's default handler opens
    whatever is at the path now. This handler opens the File through its client,
    which reads the File's version id when it has one.

    Parquet is read without read-ahead, so reading some columns downloads only
    those columns. CSV and JSON are read from the start, so they keep read-ahead.
    """

    def __init__(
        self,
        client: "Client",
        file: File,
        block_size: int | None,
        parts: tuple[int, list[tuple[int, bytes]]] | None = None,
    ):
        super().__init__(client.fs)
        self.client = client
        self.file = file
        self.block_size = block_size
        self.parts = parts

    def get_file_info(self, paths):
        # Describes the recorded file without looking up the latest object, which a
        # versioned bucket may have deleted since.
        return [FileInfo(path, FileType.File) for path in paths]

    def open_input_stream(self, path):
        return self.open_input_file(path)

    def open_input_file(self, path):
        if self.parts is not None:
            f: Any = parquet_ranges.ParquetBufferedFile(
                self.client, self.file, *self.parts
            )
        else:
            if self.file.location:
                f = _ManagedStream(self.file.open("rb", block_size=self.block_size))
                raw = f._stream
            else:
                raw = self.client.open_object(
                    self.file,
                    use_cache=False,
                    cb=self.file._download_cb,
                    block_size=self.block_size,
                )
                f = raw
            if self.block_size == 0:
                if isinstance(raw, zipfile.ZipExtFile):
                    f = _spool_to_tempfile(f)
                else:
                    try:
                        if hasattr(f, "seekable") and not f.seekable():
                            raise ValueError("stream is not seekable")
                        f.seek(0, io.SEEK_END)
                        f.seek(0)
                    except ValueError:
                        f = _spool_to_tempfile(f)
                    except BaseException:
                        f.close()
                        raise
        try:
            return pa.PythonFile(f, mode="r")
        except BaseException:
            f.close()
            raise


def pyarrow_fs(
    file: File,
    format,
    parts: tuple[int, list[tuple[int, bytes]]] | None = None,
):
    file._raise_if_deleted()
    client = file._catalog.get_client(file.source)  # type: ignore[union-attr]
    if isinstance(client.fs, LocalFileSystem) and not file.location:
        client.check_unchanged(file)
        return client.fs
    block_size = 0 if is_parquet(format) else None
    return PyFileSystem(
        _PartialReadHandler(client, file, block_size=block_size, parts=parts)
    )


def _frag_cols(raw_schema: pa.Schema, columns: Sequence[str]) -> Any:
    raw = set(raw_schema.names)
    if set(columns) <= raw:
        return list(columns)
    return {c: pc.field(c) if c in raw else pc.field(*c.split(".")) for c in columns}


class _StructParquetDataset:
    def __init__(
        self,
        ds: Dataset,
        decoded: pa.Schema,
        target: pa.Schema | None = None,
    ):
        self._ds = ds
        self._decoded = decoded
        self.schema = target if target is not None else decoded

    def get_fragments(self) -> Any:
        return self._ds.get_fragments()

    def to_batches(self, **kw: Any) -> Iterator[pa.RecordBatch]:
        c = kw.get("columns")
        cols = list(self.schema.names if c is None else c)
        decoded_names = set(self._decoded.names)
        present = [name for name in cols if name in decoded_names]
        proj = _frag_cols(self._ds.schema, present)
        needs_align = self.schema != self._decoded or len(present) != len(cols)
        for batch in self._ds.to_batches(**{**kw, "columns": proj}):
            yield align_arrow(batch, self.schema, cols) if needs_align else batch

    def take(self, indices: Sequence[int]) -> pa.Table:
        return flatten_structs(self._ds.take(indices)).replace_schema_metadata(
            self.schema.metadata
        )


def read_batches(
    ds: Dataset | _StructParquetDataset | LanceDataset,
    nrows: int | None = None,
    **kw: Any,
) -> Iterator[tuple[int, pa.RecordBatch]]:
    """Yield the file's batches up to nrows rows, each with its first row's
    index."""
    start, remaining = 0, nrows
    with (
        tqdm(desc="Parsed by pyarrow", unit="rows", total=nrows, leave=False) as pbar,
        safe_closing(ds.to_batches(**kw)) as batches,
    ):
        for batch in batches:
            if remaining is not None:
                batch = batch.slice(0, remaining)
                remaining -= batch.num_rows
            yield start, batch
            start += batch.num_rows
            pbar.update(batch.num_rows)
            if remaining == 0:
                break


def _frag_batches(
    part: Any,
    schema: pa.Schema,
    columns: Sequence[str],
    batch_size: int,
) -> Any:
    return safe_closing(
        part.to_batches(
            schema=schema,
            columns=_frag_cols(schema, columns),
            batch_size=batch_size,
            batch_readahead=1,
        )
    )


def _scan_groups(
    frag: Any,
    groups: Sequence[Any],
    starts: np.ndarray,
    schema: pa.Schema,
    columns: list[str],
    keys: list[str],
    filter: pc.Expression,
    batch_size: int,
    index: str,
    pbar: Any,
) -> Iterator[tuple[pa.Array, pa.RecordBatch]]:
    part = frag.subset(row_group_ids=[rg.id for rg in groups])
    rgs = iter(groups)
    start = left = 0
    cols = list(dict.fromkeys([*columns, *keys]))
    with _frag_batches(part, schema, cols, batch_size) as batches:
        for batch in batches:
            if not batch.num_rows:
                continue
            while left == 0:
                rg = next(rgs)
                start, left = int(starts[rg.id]), rg.num_rows
            indices = pa.arange(start, start + batch.num_rows)
            assert batch.num_rows <= left, "a batch spans row groups"
            start += batch.num_rows
            left -= batch.num_rows
            pbar.update(batch.num_rows)
            hits = batch.append_column(index, indices).filter(filter)
            if hits.num_rows:
                yield hits.column(index), hits.select(columns)


def _probe_group(
    part: Any,
    schema: pa.Schema,
    keys: list[str],
    filter: pc.Expression,
    batch_size: int,
    index: str,
) -> pa.Table:
    """The rows of a row group that the filter keeps, and their positions."""
    hits, offset = [], 0
    with _frag_batches(part, schema, keys, batch_size) as batches:
        for batch in batches:
            n = batch.num_rows
            hits.append(
                batch.append_column(index, pa.arange(offset, offset + n)).filter(filter)
            )
            offset += n
    if not hits:
        fields = [*((c, pa.null()) for c in keys), (index, pa.int64())]
        return pa.schema(fields).empty_table()
    return pa.Table.from_batches(hits)


def _scan_group_rest(
    part: Any,
    hits: pa.Table,
    start: int,
    schema: pa.Schema,
    columns: list[str],
    keys: list[str],
    rest: list[str],
    batch_size: int,
    index: str,
) -> Iterator[tuple[pa.Array, pa.RecordBatch]]:
    pos = hits[index].to_numpy()
    with _frag_batches(part, schema, rest, batch_size) as batches:
        offset = lo = 0
        while lo < len(pos):
            data = next(batches)
            end = offset + data.num_rows
            hi = int(np.searchsorted(pos, end))
            if hi > lo:
                n = hi - lo
                data = data.take(pa.array(pos[lo:hi] - offset))
                read = {
                    **{c: hits[c].slice(lo, n).combine_chunks() for c in keys},
                    **dict(zip(rest, data.columns, strict=True)),
                }
                yield (
                    pa.array(pos[lo:hi] + start, pa.int64()),
                    pa.RecordBatch.from_arrays(
                        [read[c] for c in columns], names=columns
                    ),
                )
                lo = hi
            offset = end


def filter_batches(
    ds: Dataset | _StructParquetDataset | LanceDataset | LanceTableDataset,
    filter: pc.Expression,
    filter_columns: Sequence[str],
    nested_filter: pc.Expression | None = None,
    **kw: Any,
) -> Iterator[tuple[pa.Array, pa.RecordBatch]]:
    """Yield the rows the filter keeps. A large row group is read in two passes:
    filter columns, then the rest of the matching rows. After two groups match,
    groups are read whole, four at a time, until a window of four has no match."""
    if isinstance(ds, LanceTableDataset):
        yield from ds.scan_batches(filter, **kw)
        return
    columns = list(ds.schema.names if (c := kw.get("columns")) is None else c)
    if isinstance(ds, LanceDataset):
        yield from ds.filtered_batches(
            filter, filter_columns, columns, kw["batch_size"]
        )
        return
    (frag,) = ds.get_fragments()
    schema = ds.schema
    is_struct = isinstance(ds, _StructParquetDataset)
    raw_schema = ds._ds.schema if is_struct else schema
    decoded_schema = ds._decoded if is_struct else schema
    needs_align = is_struct and schema != decoded_schema
    decoded_names = set(decoded_schema.names)
    read_columns = (
        [c for c in columns if c in decoded_names] if needs_align else columns
    )
    keys = [c for c in filter_columns if c in decoded_names]
    rest = [c for c in read_columns if c not in keys]
    batch_size = kw["batch_size"]
    starts = np.cumsum([0, *(rg.num_rows for rg in frag.row_groups)])
    prune = filter if raw_schema is schema else nested_filter
    groups = frag.row_groups
    if prune is not None:
        with suppress(pa.ArrowException):
            groups = frag.subset(prune, schema=raw_schema).row_groups
    if not groups:
        return
    small = sum(rg.total_byte_size for rg in groups) < SMALL_ROW_GROUP_BYTES * len(
        groups
    )
    index = unique_name("index", decoded_schema.names)

    def _emit(
        items: Iterator[tuple[pa.Array, pa.RecordBatch]],
    ) -> Iterator[tuple[pa.Array, pa.RecordBatch]]:
        for idx, batch in items:
            yield idx, align_arrow(batch, schema, columns) if needs_align else batch

    with tqdm(desc="Parsed by pyarrow", unit="rows", leave=False) as pbar:

        def _scan(rgs: Sequence[Any]) -> Iterator[tuple[pa.Array, pa.RecordBatch]]:
            return _emit(
                _scan_groups(
                    frag,
                    rgs,
                    starts,
                    raw_schema,
                    read_columns,
                    keys,
                    filter,
                    batch_size,
                    index,
                    pbar,
                )
            )

        if not rest or small:
            yield from _scan(groups)
            return
        i = matched = 0
        while i < len(groups):
            if matched == 2:
                window = groups[i : i + 4]
                i += len(window)
                matched = 0
                for indices, batch in _scan(window):
                    matched = 2
                    yield indices, batch
                continue
            rg = groups[i]
            i += 1
            part = frag.subset(row_group_ids=[rg.id])
            hits = _probe_group(part, raw_schema, keys, filter, batch_size, index)
            pbar.update(rg.num_rows)
            if not hits.num_rows:
                continue
            matched += 1
            yield from _emit(
                _scan_group_rest(
                    part,
                    hits,
                    int(starts[rg.id]),
                    raw_schema,
                    read_columns,
                    keys,
                    rest,
                    batch_size,
                    index,
                )
            )


class ArrowGenerator(Generator):
    DEFAULT_BATCH_SIZE = DEFAULT_BATCH_SIZE
    # The Arrow predicate (a superset of the SQL filter), its columns, and the
    # SQL's hash.
    filter: pc.Expression | None = None
    filter_columns: tuple[str, ...] = ()
    filter_types: tuple[tuple[str, type], ...] = ()
    filter_hash: str = ""
    # The same predicate over struct children, for files written with structs.
    nested_filter: pc.Expression | None = None

    def __init__(
        self,
        input_schema: pa.Schema | None,
        output_schema: type["BaseModel"],
        source: bool = True,
        nrows: int | None = None,
        columns: list[str] | None = None,
        written_by_datachain: bool | None = None,
        output_from_types: bool = False,
        prefetch_max_size: int | None = None,
        projectable: bool = False,
        **kwargs,
    ):
        """
        Generator for getting rows from tabular files.

        Parameters:

        input_schema : Optional pyarrow schema for validation.
        output_schema : Pydantic model of the output.
        source : Whether to include info about the source file.
        nrows : Optional row limit per file.
        columns : Optional columns to read from each file by name, in output order.
            For files written by DataChain, signal paths such as "p.x".
        written_by_datachain : Whether every file must be written by DataChain, or
            none. Not checked if None.
        output_from_types : Whether output_schema was built from types alone, with no
            validators, so rows of plain values can skip it.
        prefetch_max_size : Files larger than this, or of unknown size, aren't
            prefetched.
        projectable : Whether the query planner may narrow this read to the
            columns that later steps use.
        kwargs: Parameters to pass to pyarrow.dataset.dataset.
        """
        super().__init__()
        self.prefetch_max_size = prefetch_max_size
        self.input_schema = input_schema
        self.output_schema = output_schema
        self.source = source
        self.nrows = nrows
        self.columns = columns
        self.written_by_datachain = written_by_datachain
        self.output_from_types = output_from_types
        # Every file of a read of DataChain files is read by its column names, even
        # one whose metadata a tool such as Polars dropped when rewriting it.
        self.datachain_read = is_written_by_datachain(input_schema)
        self.projectable = projectable
        self.parse_options = kwargs.pop("parse_options", None)
        self.kwargs = kwargs
        # By id(file); the file is held so the id stays its own until process().
        self._parts: dict[
            int, tuple[File, int, tuple[int, list[tuple[int, bytes]]]]
        ] = {}
        self._parts_bytes = 0
        self._parts_lock = threading.Lock()
        self._lance_tables: dict[Any, Any] = {}

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_parts_lock", None)
        state["_parts"] = {}
        state["_parts_bytes"] = 0
        state["_lance_tables"] = {}
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._parts = {}
        self._parts_bytes = 0
        self._parts_lock = threading.Lock()
        self._lance_tables = {}

    def teardown(self) -> None:
        self._lance_tables.clear()
        with self._parts_lock:
            for _, reserved, _ in self._parts.values():
                self._parts_bytes = max(0, self._parts_bytes - reserved)
            self._parts.clear()

    def hash(self, include_body: bool = True) -> str:
        # The read schema, field-to-column mapping, row limit and pushed filter
        # decide what is read, so reads that differ in them must not reuse each
        # other's results.
        schema = self.input_schema.to_string() if self.input_schema else ""
        fields = list(self.output_schema.model_fields)
        if self.columns is not None:
            paths = list(self.columns)
        elif self.input_schema is not None and not self.datachain_read:
            paths = list(self.input_schema.names[: len(fields)])
        else:
            paths = fields
        mapping = list(zip(fields, paths, strict=False))
        read = (
            schema + json.dumps([mapping, self.columns, self.nrows]) + self.filter_hash
        )
        return hashlib.sha256((super().hash(include_body) + read).encode()).hexdigest()

    def project(
        self, names: set[str] | None, filters: Sequence[Any] = ()
    ) -> "ArrowGenerator | None":
        """Return a copy reading only the top-level signals used by ``names`` (all
        if None) and the rows ``filters`` may keep, or None if it reads the same."""
        if (
            not self.projectable
            or self.delta_key
            or not self.output_schema.model_fields
        ):
            return None
        assert self.input_schema is not None
        assert self.output is not None
        # SQLite resolves column names case-insensitively.
        used = None if names is None else {n.lower() for n in names}
        kept = {
            name: anno
            for name, anno in self.output.values.items()
            if used is None
            or anno in (Sys, SysRand)
            or not used.isdisjoint(
                c.lower() for c in SignalSchema({name: anno}).db_signals()
            )
        }
        data = {k: v for k, v in kept.items() if k in self.output_schema.model_fields}
        schema = self.input_schema
        reads = self._field_reads()
        if not data:
            pick = min(reads, key=lambda k: _read_width(schema, reads[k][1]))
            others = {k: v for k, v in self.output.values.items() if k not in reads}
            if _read_width(schema, reads[pick][1])[0] < 2 or not others:
                kept[pick] = data[pick] = self.output.values[pick]
            elif not kept:
                kept = others
        fmt = self.kwargs.get("format")
        pushed = None
        if is_parquet(fmt) or fmt == "lance":
            fields = (
                _datachain_filter_fields(schema, data)
                if self.datachain_read
                else filter_fields(schema, data, reads)
            )
            pushed = to_arrow_filter(filters, fields)
        if len(kept) == len(self.output.values) and pushed is None:
            return None
        projected = copy.copy(self)
        projected._parts = {}
        projected._parts_bytes = 0
        projected._parts_lock = threading.Lock()
        projected._lance_tables = {}
        projected.columns = [reads[k][0] for k in data]
        projected.output_schema = dict_to_data_model(
            self.output_schema.__name__,
            data,
            original_names=list(data),
            optional=False,
        )
        projected.source = self.source and len(kept) > len(data)
        projected.output = SignalSchema(kept)
        if pushed is not None:
            projected.filter, projected.filter_columns, projected.filter_hash = pushed
            used_cols = set(projected.filter_columns)
            projected.filter_types = tuple(
                (raw, kind) for raw, kind in fields.values() if raw in used_cols
            )
            projected.nested_filter = to_arrow_filter(filters, fields, nested=True)[0]  # type: ignore[index]
        if is_parquet(fmt):
            projected.prefetch_max_size = PARTIAL_READ_PREFETCH_MAX_SIZE
        return projected

    def _field_reads(self) -> dict[str, tuple[str, list[str]]]:
        """Map each output field to the column, or for files written by DataChain
        the signal, it reads, and the file columns that hold it."""
        assert self.input_schema is not None
        fields = self.output_schema.model_fields
        if not self.datachain_read:
            if self.columns is not None:
                return {k: (c, [c]) for k, c in zip(fields, self.columns, strict=True)}
            raw = col_name_map(self.input_schema.names)
            return {k: (raw[k], [raw[k]]) for k in fields}
        paths = self.columns or list(fields)
        return {
            name: (
                path,
                [".".join(c) for c in iter_field_columns(f.annotation, (path,))],
            )
            for (name, f), path in zip(fields.items(), paths, strict=True)
        }

    async def _prefetch_file(
        self, file: File, download_cb: "Callback | None" = None
    ) -> bool:
        if self.params is not None and "lance_fragment" in self.params.values:
            return False
        if self.kwargs.get("format") == "lance" and not file._caching_enabled:
            return False
        if (
            not is_parquet(self.kwargs.get("format"))
            or self.prefetch_max_size is not None
            or 0 < file.size <= PARTIAL_READ_PREFETCH_MAX_SIZE
        ) and await super()._prefetch_file(file, download_cb):
            return True
        if not (columns := self._parquet_columns(file)):
            return False
        cancelled = threading.Event()
        try:
            _, _, fit = await asyncio.to_thread(
                self._read_parquet_parts, file, columns, True, cancelled
            )
        except BaseException:
            with self._parts_lock:
                cancelled.set()
                _, reserved, _ = self._parts.pop(id(file), (None, 0, None))
                self._parts_bytes = max(0, self._parts_bytes - reserved)
            raise
        return fit

    def _parquet_columns(self, file: File) -> list[str] | None:
        if (
            file._is_deleted_object()
            or file.location
            or not self.prefetch_max_size
            or 0 < file.size <= self.prefetch_max_size
            or not is_parquet(self.kwargs.get("format"))
            or self.datachain_read
            or file._caching_enabled
            or file.get_local_path()
        ):
            return None
        client = file._catalog.get_client(file.source)  # type: ignore[union-attr]
        if isinstance(client.fs, LocalFileSystem):
            return None
        # Picked columns are in self.columns with output, else in self.input_schema.
        if self.columns is None:
            assert self.input_schema is not None
            return self.input_schema.names
        return self.columns

    def _read_parquet_parts(
        self,
        file: File,
        columns: Sequence[str],
        prefetch: bool = False,
        cancelled: threading.Event | None = None,
    ) -> tuple[int, tuple[int, list[tuple[int, bytes]]] | None, bool]:
        reserved = 0

        def reserve(n: int) -> bool:
            nonlocal reserved
            if not prefetch:
                return n <= parquet_ranges.PARQUET_RANGE_MAX_BYTES
            max_bytes = parquet_ranges.PARQUET_RANGE_MAX_BYTES
            if self._prefetch_bytes is not None:
                max_bytes = min(max_bytes, self._prefetch_bytes)
            with self._parts_lock:
                if (
                    cancelled is not None and cancelled.is_set()
                ) or n > max_bytes - self._parts_bytes:
                    return False
                self._parts_bytes += n
                reserved = n
                return True

        client = file._catalog.get_client(file.source)  # type: ignore[union-attr]
        try:
            parts, fit = parquet_ranges.read_parquet_parts(
                client,
                file,
                columns,
                reserve=reserve,
                keep=None if self.filter is None else self._kept_row_groups(file),
            )
        except BaseException:
            self._release_parts_bytes(reserved)
            raise
        if prefetch and fit and parts is not None:
            with self._parts_lock:
                if cancelled is not None and cancelled.is_set():
                    self._parts_bytes = max(0, self._parts_bytes - reserved)
                    return 0, parts, False
                self._parts[id(file)] = (file, reserved, parts)
        return reserved, parts, fit

    def _kept_row_groups(self, file: File) -> Callable[[int, int, bytes], list[int]]:
        """The row groups the filter's statistics keep, from the footer sample."""

        def keep(size: int, start: int, sample: bytes) -> list[int]:
            fs = pyarrow_fs(file, "parquet", (size, [(start, sample)]))
            fragment = ParquetFileFormat().make_fragment(
                file.get_fs_path(), filesystem=fs
            )
            if not self._holds_schema(fragment.physical_schema):
                return list(range(fragment.num_row_groups))
            subset = fragment.subset(self.filter, schema=self.input_schema)
            return [group.id for group in subset.row_groups]

        return keep

    def _release_parts_bytes(self, n: int) -> None:
        with self._parts_lock:
            self._parts_bytes = max(0, self._parts_bytes - n)

    def process(self, file: File, lance_fragment: str = ""):
        file._raise_if_deleted()
        t = json.loads(lance_fragment) if lance_fragment else None
        if file._caching_enabled and t is None and not file.location:
            file.ensure_cached()
        kwargs = self.kwargs
        if format := kwargs.get("format"):
            kwargs["format"] = fix_pyarrow_format(format, self.parse_options)

        # With datachain_read, each file is read with its own columns and types.
        in_schema = None if self.datachain_read else self.input_schema
        if t is not None:
            key = (t["source"], t["path"], t["version"], t["timestamp"])
            if (lds := self._lance_tables.get(key)) is None:
                so = {"storage_options": kwargs.get("storage_options")}
                lds = self._lance_tables[key] = open_lance_dataset(file, t | so)
            table_ds = LanceTableDataset(
                lds,
                in_schema,
                datachain_read=self.datachain_read,
                fragment=t.get("fragment"),
            )
            yield from self._rows(file, table_ds, t)
            return
        with safe_closing(
            file_dataset(file, kwargs, in_schema, self.datachain_read, gen=self)
        ) as ds:
            yield from self._rows(file, ds)

    def _rows(
        self,
        file: File,
        ds: Dataset | _StructParquetDataset | LanceTableDataset | LanceDataset,
        table: dict[str, Any] | None = None,
    ):
        with self._parts_lock:
            _, reserved, _ = self._parts.pop(id(file), (None, 0, None))
        try:
            if self.datachain_read:
                physical = (
                    ds._physical_schema
                    if isinstance(ds, (LanceDataset, LanceTableDataset))
                    else ds.schema
                )
                check_file_schema(file, physical)

            use_datachain_schema = is_written_by_datachain(
                ds._decoded if isinstance(ds, _StructParquetDataset) else ds.schema
            )
            if self.written_by_datachain not in (None, use_datachain_schema):
                kind = "is" if use_datachain_schema else "isn't"
                raise ValueError(
                    f"{_MIXED_FILES}, and '{file.path}' {kind} written by DataChain"
                )
            source_kwargs = self._source_kwargs() if self.source else None
            if source_kwargs is not None and table is not None:
                source_kwargs = {**source_kwargs, "lance_table": table}
            schema = ds.schema
            kw: dict[str, Any] = {
                "batch_size": min(self.DEFAULT_BATCH_SIZE, self.nrows or sys.maxsize),
                "batch_readahead": 1,
            }
            if self.datachain_read:
                if (leaves := self._leaves(ds)) is not None:
                    wanted = {leaf.column for leaf in leaves}
                    kw["columns"] = [c for c in schema.names if c in wanted]
                    batches = (
                        (start, leaf_batch(file, leaves, batch))
                        for start, batch in self._batches(ds, kw)
                    )
                    yield from self._column_batches(batches, file, source_kwargs)
                    return
                for index, obj in self._signal_objects(ds, kw):
                    yield self._process_record(obj, file, index, source_kwargs)
                return
            if (names := self._flat_columns(schema)) is not None:
                kw["columns"] = names
                yield from self._column_batches(
                    self._batches(ds, kw), file, source_kwargs
                )
                return
            if self.columns is not None:
                present = set(schema.names)
                kw["columns"] = [c for c in self.columns if c in present]
                # Decode Hugging Face features only for the columns being read.
                fields = [schema.field(c) for c in kw["columns"]]
                schema = pa.schema(fields, metadata=schema.metadata)
            hf_schema = _get_hf_schema(schema)
            for start, batch in self._batches(ds, kw):
                # Maps are read as dicts. Duplicate keys raise an error.
                records = batch.to_pylist(maps_as_pydicts="strict")
                for index, record in zip(_indices(start, batch), records, strict=True):
                    obj = self._process_non_datachain_record(record, hf_schema)
                    yield self._process_record(obj, file, index, source_kwargs)
        finally:
            self._release_parts_bytes(reserved)

    def _batches(
        self,
        ds: Dataset | _StructParquetDataset | LanceTableDataset | LanceDataset,
        kw: dict[str, Any],
    ) -> Iterator[tuple[int | pa.Array, pa.RecordBatch]]:
        if (
            self.filter is not None
            and (self.nrows is None or isinstance(ds, LanceTableDataset))
            and self._has_columns(ds)
        ):
            return filter_batches(
                ds, self.filter, self.filter_columns, self.nested_filter, **kw
            )
        if isinstance(ds, LanceTableDataset):
            return ds.scan_batches(**kw)
        return read_batches(ds, self.nrows, **kw)

    def _has_columns(
        self, ds: Dataset | _StructParquetDataset | LanceTableDataset | LanceDataset
    ) -> bool:
        if isinstance(ds, (LanceTableDataset, LanceDataset)):
            return self._holds_schema(ds._physical_schema)
        fragment = next(ds.get_fragments())
        partition = get_partition_keys(fragment.partition_expression)
        physical = (
            ds._decoded
            if isinstance(ds, _StructParquetDataset)
            else fragment.physical_schema
        )
        if not self._holds([*physical.names, *partition]):
            return False
        schema = ds._decoded if isinstance(ds, _StructParquetDataset) else ds.schema
        return self._holds_types(schema)

    def _holds_schema(self, schema: pa.Schema) -> bool:
        return self._holds(schema.names) and self._holds_types(schema)

    def _holds_types(self, schema: pa.Schema) -> bool:
        return all(
            (i := schema.get_field_index(col)) >= 0
            and filter_type_compatible(schema.field(i).type, kind)
            for col, kind in self.filter_types
        )

    def _holds(self, names: Iterable[str]) -> bool:
        """Whether a file holds the filter's columns: Arrow reads an absent one
        as NULLs, which the warehouse may store as a default."""
        return set(names).issuperset(self.filter_columns)

    def _source_kwargs(self) -> dict[str, Any]:
        """Return the read options that each row's source keeps."""
        kwargs = {k: v for k, v in self.kwargs.items() if k != "storage_options"}
        # Can't JSON-serialize CsvFileFormat; may lose formatting options.
        if isinstance(format := kwargs.get("format"), CsvFileFormat):
            # Keep the options that split the file into the same rows and
            # columns, so the row can be found again.
            read = format.default_fragment_scan_options.read_options
            parse = format.parse_options
            # The format doesn't return its handler (ARROW-17641).
            handler = getattr(self.parse_options, "invalid_row_handler", None)
            csv = {
                "read_options": {n: getattr(read, n) for n in _CSV_READ_OPTIONS},
                "parse_options": {n: getattr(parse, n) for n in _CSV_PARSE_OPTIONS},
                # A read that finished skipped every invalid row, so the
                # handler can be replaced by skipping them all.
                "skip_invalid_rows": handler is not None,
            }
            # A copy, so the files read after this one keep their CSV options.
            kwargs = {**kwargs, "format": "csv", "csv": csv}
        return kwargs

    def _flat_columns(self, schema: pa.Schema) -> list[str] | None:
        """Return the columns that the output fields take, when each takes its
        values as pyarrow gives them. Then no model is built per row. Else None."""
        if not self.output_from_types:
            return None
        fields = list(self.output_schema.model_fields.values())
        names = (self.columns or schema.names)[: len(fields)]
        for name, field in zip(names, fields, strict=True):
            i = schema.get_field_index(name)
            if i < 0 or not _is_plain_type(
                col_type := schema.field(i).type, top_level=True
            ):
                return None
            if classify_field(field.annotation).inner != arrow_type_mapper(col_type):
                return None
        return names

    def _column_batches(
        self,
        batches: Iterator[tuple[int | pa.Array, pa.RecordBatch]],
        file: File,
        source_kwargs: dict[str, Any] | None,
    ) -> Iterator[pa.RecordBatch]:
        """The batches as the output's leaf columns, with no row built in Python."""
        if source_kwargs is not None:
            # Every row's source is the same but its index: the file's columns,
            # the index, then the read options.
            source = ArrowRow(file=file, index=0, kwargs=source_kwargs)
            *file_values, _, stored_options = map(_json_text, flatten(source))
        for start, batch in batches:
            n = batch.num_rows
            if not n:
                continue
            columns = [_microseconds(c) for c in batch.columns]
            if source_kwargs is not None:
                indices = (
                    pa.array(np.arange(start, start + n, dtype=np.int64))
                    if isinstance(start, int)
                    else start
                )
                columns = [
                    *(pa.repeat(v, n) for v in file_values),
                    indices,
                    pa.repeat(stored_options, n),
                    *columns,
                ]
            yield pa.RecordBatch.from_arrays(
                columns, names=[str(i) for i in range(len(columns))]
            )

    def _leaves(
        self, ds: Dataset | _StructParquetDataset | LanceTableDataset | LanceDataset
    ) -> list["Leaf"] | None:
        """The output's leaf columns as the file stores them, in output order, or
        None when its rows must be built as models: the output has a model with
        validators, or the file lacks a leaf's column or stores it with another
        Arrow type than the leaf's type is written with."""
        schema = ds.schema
        if not self.output_from_types or not is_written_by_datachain(schema):
            return None
        fields = self.output_schema.model_fields
        if not all(
            not info.metadata and _is_value_preserving_anno(info.annotation)
            for info in fields.values()
        ):
            return None
        paths = self.columns or list(fields)
        parents = {}
        if self.columns is not None and (signal_schema := get_datachain_schema(schema)):
            parents = _parent_tags(signal_schema, schema.names, paths)
        leaves: list[Leaf] = []
        for info, path in zip(fields.values(), paths, strict=True):
            add_leaves(leaves, info.annotation, path, None, parents.get(path))
        annotations = {name: info.annotation for name, info in fields.items()}
        types = parquet_schema(SignalSchema(annotations)).types  # type: ignore[arg-type]
        names = set(schema.names)
        if not leaves or any(
            leaf.column not in names
            or (
                (actual := schema.field(leaf.column).type) != col_type
                and not (isinstance(actual, pa.JsonType) and pa.types.is_list(col_type))
            )
            # Model serialization converts nested bytes to their JSON representation.
            or (has_struct(actual) and _contains_binary(actual))
            for leaf, col_type in zip(leaves, types, strict=True)
        ):
            return None
        return leaves

    def _signal_objects(
        self,
        ds: Dataset | _StructParquetDataset | LanceTableDataset | LanceDataset,
        kw: dict[str, Any],
    ) -> Iterator[tuple[int, "BaseModel"]]:
        """Read each row of a file written by DataChain into the output model by
        column position, as rows are read from the DB, with its index. A column
        the file lacks leaves its field out, so the field takes its default."""
        model, schema = self.output_schema, ds.schema
        paths = self.columns or list(model.model_fields)
        parents: dict[str, ParentTag] = {}
        signal_schema = get_datachain_schema(schema)
        if self.columns is not None and signal_schema:
            parents = _parent_tags(signal_schema, schema.names, paths)
        names = [
            ".".join(column)
            for info, path in zip(model.model_fields.values(), paths, strict=True)
            for column in iter_field_columns(info.annotation, (path,))
        ]
        defaults: dict[str, tuple[Any, ParentTag | None]] = {}
        wanted = {*names, *(tag for tag, _, _ in parents.values())}
        if signal_schema:
            for col, info, writer_lacked in missing_file_columns(schema, signal_schema):
                if col not in wanted or not writer_lacked:
                    continue
                parent = None
                if info.tagged_parent is not None:
                    path_parts, layout, arm = info.tagged_parent
                    tag = ".".join([*path_parts, TYPE_TAG_FIELD])
                    wanted.add(tag)
                    parent = (tag, layout, arm)
                defaults[col] = (File._ADDED_COLUMNS[info.field], parent)
        kw["columns"] = [c for c in schema.names if c in wanted]
        json_cols = json_columns(schema) or json_columns(self.input_schema)
        for start, batch in self._batches(ds, kw):
            values = {
                name: column_values(column, name in json_cols)
                for name, column in zip(batch.schema.names, batch.columns, strict=True)
            }
            for path, (tag, layout, arm) in parents.items():
                # The parent's tag stands in for the path's own, set where it
                # selects the arm holding the path.
                values[f"{path}.{TYPE_TAG_FIELD}"] = [
                    t if arm_for_tag(layout, t) is arm else None for t in values[tag]
                ]
            for col, (default, parent_tag) in defaults.items():
                if parent_tag is None:
                    values[col] = [default] * batch.num_rows
                else:
                    tag, layout, arm = parent_tag
                    values[col] = [
                        default if arm_for_tag(layout, t) is arm else None
                        for t in values[tag]
                    ]
            absent = [ABSENT] * batch.num_rows
            # An output with no fields still takes one object per row.
            columns = [values.get(n, absent) for n in names] or [absent]
            rows = zip(*columns, strict=True)
            for index, row in zip(_indices(start, batch), rows, strict=True):
                obj = unflatten_to_json_pos(model, row, 0, _build_model)[0]
                yield index, model(**obj)

    def _process_record(
        self,
        obj: "BaseModel",
        file: File,
        index: int,
        source_kwargs: dict[str, Any] | None,
    ):
        vals: list[Any] = [obj]
        if source_kwargs is not None:
            arrow_file = ArrowRow(file=file, index=index, kwargs=source_kwargs)
            vals = [arrow_file, *vals]

        if self.output is not None and len(self.output.values) == 1:
            # A single output signal takes its value itself, not a list of values.
            ((name, signal_type),) = self.output.values.items()
            row = vals[0]
            return row if type(row) is signal_type else getattr(row, name)
        return vals

    def _process_non_datachain_record(
        self,
        record: dict[str, Any],
        hf_schema: tuple["Features", dict[str, "DataType"]] | None,
    ):
        names = self.columns or list(record)
        fields = self.output_schema.model_fields
        values = {}
        for (field, field_info), name in zip(fields.items(), names, strict=False):
            value = record.get(name)
            anno = field_info.annotation
            if hf_schema and (feat := hf_schema[0].get(name)) is not None:
                from datachain.lib.hf import convert_feature

                value = convert_feature(value, feat, anno)
            elif value is not None and ModelStore.is_pydantic(anno):
                value = anno(**value)  # type: ignore[misc]
            values[field] = value
        return self.output_schema(**values)


def column_values(column: pa.Array, from_json: bool) -> list[Any]:
    """The column's values, parsed where `from_json` and it holds JSON text. Maps
    are read as dicts, and duplicate keys raise an error."""
    values = column.to_pylist(maps_as_pydicts="strict")
    if from_json and isinstance(column.type, pa.JsonType):
        return [None if v is None else json.loads(v) for v in values]
    return values


def json_columns(schema: pa.Schema | None) -> set[str]:
    """The columns files written by DataChain with this schema store as JSON."""
    signal_schema = get_datachain_schema(schema)
    if signal_schema is None:
        return set()
    fields = parquet_schema(signal_schema)
    actual = {f.name for f in (schema or ()) if isinstance(f.type, pa.JsonType)}
    return {
        f.name
        for f in fields
        if isinstance(f.type, pa.JsonType)
        or (f.name in actual and f.type != pa.string())
    }


def _dataset_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    kwargs = dict(kwargs)
    parse_options = kwargs.pop("parse_options", None)
    if format := kwargs.get("format"):
        kwargs["format"] = fix_pyarrow_format(format, parse_options)
    return kwargs


def _is_hive_scalar_type(t: pa.DataType) -> bool:
    return not isinstance(t, pa.BaseExtensionType) and (
        pa.types.is_integer(t)
        or pa.types.is_floating(t)
        or pa.types.is_boolean(t)
        or pa.types.is_string(t)
        or pa.types.is_large_string(t)
        or pa.types.is_binary(t)
        or pa.types.is_timestamp(t)
    )


def _hive_partition_keys(path: str) -> list[str]:
    parts = path.replace("\\", "/").split("/")[:-1]
    seen: list[str] = []
    for seg in parts:
        if "=" in seg:
            key = unquote(seg.split("=", 1)[0])
            if key and key not in seen:
                seen.append(key)
    return seen


def _open_parquet_dataset(
    fs_path: str,
    fs: Any,
    kwargs: dict[str, Any],
) -> Dataset:
    partitioning = kwargs.get("partitioning")
    hive_keys = _hive_partition_keys(fs_path) if partitioning == "hive" else []
    if (
        not hive_keys
        and set(kwargs) <= {"format", "partitioning"}
        and partitioning
        in (
            None,
            "hive",
        )
    ):
        if isinstance(fs, pa.fs.FileSystem):
            pa_fs = fs
        elif isinstance(fs, LocalFileSystem):
            pa_fs = pa.fs.LocalFileSystem()
        else:
            pa_fs = PyFileSystem(FSSpecHandler(fs))
        fmt = (
            kwargs["format"]
            if isinstance(kwargs.get("format"), ParquetFileFormat)
            else ParquetFileFormat()
        )
        # Keep the single fragment whose footer was read so downstream schema
        # checks and row-group scans reuse its cached metadata instead of
        # re-fetching the footer over the network.
        frag = fmt.make_fragment(fs_path, pa_fs)
        return FileSystemDataset([frag], frag.physical_schema, fmt, pa_fs)
    if hive_keys:
        raw_ds = dataset(fs_path, filesystem=fs, **{**kwargs, "partitioning": None})
        if signal_schema := get_datachain_schema(raw_ds.schema):
            pq_fields = {f.name: f for f in parquet_schema(signal_schema)}
            existing = set(raw_ds.schema.names)
            part_fields = [
                f
                for k in hive_keys
                if k not in existing
                and (f := pq_fields.get(k)) is not None
                and _is_hive_scalar_type(f.type)
            ]
            if part_fields:
                raw_frag = next(raw_ds.get_fragments())
                hp = HivePartitioning(pa.schema(part_fields))
                try:
                    part_expr = hp.parse(raw_frag.path)
                except pa.ArrowInvalid:
                    pass
                else:
                    frag = raw_ds.format.make_fragment(
                        raw_frag.path,
                        raw_ds.filesystem,
                        partition_expression=part_expr,
                    )
                    full_schema = pa.schema(
                        [*raw_ds.schema, *part_fields],
                        metadata=raw_ds.schema.metadata,
                    )
                    return FileSystemDataset(
                        [frag], full_schema, raw_ds.format, raw_ds.filesystem
                    )
    return dataset(fs_path, filesystem=fs, **kwargs)


def file_dataset(
    file: File,
    kwargs: dict[str, Any],
    schema: pa.Schema | None = None,
    datachain_read: bool = False,
    gen: ArrowGenerator | None = None,
    metadata_only: bool = False,
) -> Dataset | _StructParquetDataset | LanceDataset:
    file._raise_if_deleted()
    if kwargs.get("format") == "lance":
        return LanceDataset(
            file,
            schema,
            datachain_read=datachain_read,
            metadata_only=metadata_only,
            storage_options=kwargs.get("storage_options"),
        )
    fs_path = file.get_fs_path()
    reserved = 0
    parts = None
    if gen is not None:
        with gen._parts_lock:
            _, reserved, parts = gen._parts.get(id(file), (None, 0, None))
    try:
        if not file.location and (cache_path := file.get_local_path()):
            fs: Any = ReferenceFileSystem({fs_path: [cache_path]})
        else:
            if (
                parts is None
                and gen is not None
                and (columns := gen._parquet_columns(file))
            ):
                _, parts, _ = gen._read_parquet_parts(file, columns)
            fs = pyarrow_fs(file, kwargs.get("format"), parts)
        if is_parquet(kwargs.get("format")):
            ds = _open_parquet_dataset(fs_path, fs, kwargs)
            check_format_version(file.path, format_version(ds.schema))
            decoded = decode_struct_schema(ds.schema, datachain_read)
            if decoded != ds.schema:
                return _StructParquetDataset(ds, decoded, target=schema)
            if schema is not None and ds.schema != schema:
                return FileSystemDataset(
                    list(ds.get_fragments()), schema, ds.format, ds.filesystem
                )
            return ds
        ds = dataset(fs_path, schema=schema, filesystem=fs, **kwargs)
        check_format_version(file.path, format_version(ds.schema))
        return ds
    except BaseException:
        if gen is not None:
            with gen._parts_lock:
                gen._parts.pop(id(file), None)
            gen._release_parts_bytes(reserved)
        raise


def tabular_generator(
    chain: "DataChain | None",
    output: Any,
    column: str,
    model_name: str,
    source: bool,
    columns: Sequence[str] | None,
    nrows: int | None = None,
    schemas: list[pa.Schema] | None = None,
    name: str | None = None,
    schemas_null_free: set[str] | None = None,
    **kwargs: Any,
) -> tuple[ArrowGenerator, dict[str, Any]]:
    format = kwargs.setdefault("format", "lance")
    schema, read, written_by_datachain = None, None, None
    col_names = output if isinstance(output, Sequence) else None
    infer = bool(col_names) or not output
    from_types = infer
    try:
        ordered = schemas
        null_free: set[str] = schemas_null_free or set()
        if infer and ordered is None:
            ordered, null_free = file_schemas(chain, **kwargs)  # type: ignore[arg-type]
        if infer:
            assert ordered is not None
            schema, output, read = infer_output(
                ordered, null_free, col_names, columns, source and not column
            )
        if isinstance(output, dict):
            declared = infer and is_written_by_datachain(schema)
            model = dict_to_data_model(
                model_name or column or "", output, optional=not declared
            )
        else:
            model = output
        if not infer:
            read, schema = read_columns(
                chain,  # type: ignore[arg-type]
                columns,
                model,
                source and not column,
                schema=ordered[0] if ordered else None,
                **kwargs,
            )
            written_by_datachain = schema is not None
    except (ValueError, pa.ArrowTypeError) as e:
        raise DatasetPrepareError(
            name if name is not None else chain.name,  # type: ignore[union-attr]
            e,
        ) from e

    out: dict[str, Any] = (
        {column: model}
        if column
        else {k: v.annotation for k, v in model.model_fields.items()}
    )
    if source:
        out = {unique_name("source", out): ArrowRow} | out
    partial = nrows or (columns is not None and is_parquet(format))
    return (
        ArrowGenerator(
            schema,
            model,
            source,
            nrows,
            columns=read,
            written_by_datachain=written_by_datachain,
            output_from_types=from_types,
            prefetch_max_size=PARTIAL_READ_PREFETCH_MAX_SIZE if partial else None,
            projectable=infer and not col_names and not column and columns is None,
            **kwargs,
        ),
        out,
    )


def _file_datasets(chain: "DataChain", **kwargs) -> Iterator[Dataset | LanceDataset]:
    kwargs = _dataset_kwargs(kwargs)
    for (file,) in chain.to_iter("file"):
        yield file_dataset(file, kwargs, metadata_only=True)  # type: ignore[arg-type]


def file_schemas(chain: "DataChain", **kwargs) -> tuple[list[pa.Schema], set[str]]:
    """Return the schema of each file in the chain, by path, so the first file
    gives the saved DataChain schema, as in `read_columns`, and the signals and
    columns no file written by DataChain holds a null in."""
    kwargs = _dataset_kwargs(kwargs)
    files = chain.order_by("file.path").to_values("file")

    def file_schema(file: File) -> tuple[pa.Schema, set[str]]:
        with safe_closing(file_dataset(file, kwargs, metadata_only=True)) as ds:
            schema, null_free = ds.schema, null_free_columns(ds)
        check_file_schema(file, schema)
        return schema, null_free

    # one remote footer read per file
    with ThreadPoolExecutor(max(1, min(SCHEMA_READ_THREADS, len(files)))) as pool:
        found = list(pool.map(file_schema, files))
    if not found:
        raise ValueError(
            "Cannot infer schema (no files to process or can't access them)"
        )
    return [s for s, _ in found], set.intersection(*(n for _, n in found))


def null_free_columns(
    ds: "Dataset | LanceDataset | LanceTableDataset",
) -> set[str]:
    """Return the signals and columns of a file written by DataChain that hold no
    nulls: from version 2, those its SignalSchema doesn't mark optional, else the
    top-level columns that footer statistics show hold none in any leaf. A list's
    leaf statistics also count empty lists, so they don't tell."""
    if isinstance(ds, LanceTableDataset) and not ds.at_written_version():
        # Another writer may have added nulls to a later version.
        return set()
    signal_schema = get_datachain_schema(ds.schema)
    if signal_schema is None:
        return set()
    if format_version(ds.schema) in (2, 3):
        return {
            ".".join(path)
            for path, anno, _, _ in signal_schema.get_flat_tree(include_sentinels=True)
            if not unwrap_optional(anno)[1]
        }
    fragment = (
        next(ds.get_fragments(), None)
        if isinstance(ds, (Dataset, _StructParquetDataset))
        else None
    )
    if not isinstance(fragment, ParquetFileFragment):
        return set()
    metadata = fragment.metadata
    fields = (
        ds.schema if isinstance(ds, _StructParquetDataset) else fragment.physical_schema
    )
    owners = [f.name for f in fields for _ in range(parquet_ranges.leaf_count(f.type))]
    if len(owners) != metadata.num_columns:
        return set()
    with_nulls = {
        owners[j]
        for i in range(metadata.num_row_groups)
        for j in range(metadata.num_columns)
        if not _no_nulls(metadata.row_group(i).column(j).statistics)
    }
    lists = {f.name for f in fields if _is_list(f.type)}
    return set(owners) - with_nulls - lists


def _no_nulls(stats: "pq.Statistics | None") -> bool:
    return stats is not None and stats.has_null_count and stats.null_count == 0


def _is_list(col_type: pa.DataType) -> bool:
    return (
        pa.types.is_list(col_type)
        or pa.types.is_large_list(col_type)
        or pa.types.is_fixed_size_list(col_type)
    )


def infer_output(
    schemas: list[pa.Schema],
    null_free: set[str],
    col_names: Sequence[str] | None,
    columns: Sequence[str] | None,
    replace_source: bool,
) -> tuple[pa.Schema, dict[str, type], list[str] | None]:
    """Return the schema to read the files with, the output types, and, for files
    written by DataChain, the signal each output field reads (None when the fields
    take the columns read, in order).

    Files written by DataChain pick signals as `select()` does. With `columns` or
    `col_names`, they can't be mixed with other files. A signal keeps its declared
    type only where it, or its column, is in `null_free`, else it reads as optional.
    """
    kinds = {is_written_by_datachain(s) for s in schemas}
    if (columns is not None or col_names) and len(kinds) > 1:
        raise ValueError(_MIXED_FILES)
    signal_schema = get_datachain_schema(schemas[0])
    if not signal_schema:
        schema, names = merge_schemas(schemas, columns)
        return schema, schema_to_output(schema, col_names or names)[0], None
    values = optional_unless_null_free(signal_schema.values, null_free)
    # Rows read get fresh ids, and keep a stored sys.rand.
    values.pop("sys", None)
    if any(_SYS_RAND in s.names for s in schemas):
        values = {"sys": SysRand, **values}
    signal_schema = SignalSchema(values)

    signals = _signal_paths(signal_schema, columns, replace_source)
    if columns is None:
        schema = _unify_datachain_schemas(schemas)
    else:
        columns = list(signals)  # as stored, e.g. "u.Model.x" for "u.x"
        schema = _picked_schema(schemas, columns)
    if col_names:
        _check_fields_fit(len(col_names), len(signals))
        names = list(normalize_col_names(col_names))
        # A model field read alone takes the rule its column follows.
        types = optional_unless_null_free(signals, null_free).values()
        return schema, dict(zip(names, types, strict=True)), list(signals)
    if columns is None:
        return schema, signals, None
    # Picked signals keep their names, as select() returns them.
    output = signal_schema.to_partial(*columns).values
    return schema, output, list(output)


def read_columns(
    chain: "DataChain",
    columns: Sequence[str] | None,
    model: type["BaseModel"],
    replace_source: bool,
    schema: pa.Schema | None = None,
    **kwargs,
) -> tuple[list[str], pa.Schema | None]:
    """Return the columns the output fields read, in order, and for files written
    by DataChain, the schema to read them with (None for other files).

    Like pyarrow, they come from the first file (by path). Each file is read by
    these names with its own types. Partition and pandas index columns at the end
    are left out when output has no fields for them.
    """
    fragments = None
    if schema is None:
        with safe_closing(
            next(_file_datasets(chain.order_by("file.path").limit(1), **kwargs))
        ) as ds:
            schema = ds.schema
            fragments = ds.get_fragments() if isinstance(ds, Dataset) else None
    fields = len(model.model_fields)
    if signal_schema := get_datachain_schema(schema):
        signals = _signal_paths(signal_schema, columns, replace_source)
        _check_fields_fit(fields, len(signals))
        for (field, info), (path, stored) in zip(
            model.model_fields.items(), signals.items(), strict=True
        ):
            _check_output_shape(field, info.annotation, path, stored)
        return list(signals), _picked_schema([schema], list(signals))

    if columns is not None:
        schema, _ = merge_schemas([schema], columns)
    elif len(schema) > fields and fragments is not None:
        physical = next(fragments).physical_schema
        extra = set(schema.names) - set(physical.names)
        index = (schema.pandas_metadata or {}).get("index_columns", [])
        extra |= {c for c in index if isinstance(c, str)}
        if set(schema.names[fields:]) <= extra:
            schema = pa.schema(list(schema)[:fields])
    _check_fields_fit(fields, len(schema))
    return schema.names, None


def _check_fields_fit(fields: int, read: int) -> None:
    if fields != read:
        raise ValueError(
            f"output has {fields} fields but {read} columns are read. "
            "output names the columns read, in order; pick columns with columns=."
        )


def merge_schemas(
    schemas: list[pa.Schema], columns: Sequence[str] | None = None
) -> tuple[pa.Schema, list[str] | None]:
    """Merge the files' schemas. With `columns`, keep only those, in that order.

    Column names can be written as in the file or as DataChain cleans them, e.g.
    "Unit Price (USD)" or "unit_price_usd". With `columns`, also returns the
    cleaned names of the kept columns, cleaned over the whole header as in a
    full read.
    """
    _check_columns(columns)
    if columns is None:
        return pa.unify_schemas(schemas), None
    names = list(dict.fromkeys(n for s in schemas for n in s.names))
    raw = col_name_map(names)
    if missing := [c for c in columns if c not in raw]:
        raise ValueError(f"Columns {missing} not found. Available columns: {names}")
    selected = [raw[c] for c in columns]
    if len(set(selected)) < len(selected):
        raise ValueError(f"Columns {list(columns)} name a column more than once")
    # Only the selected columns need compatible types across files.
    wanted = set(selected)
    merged = pa.unify_schemas(
        [pa.schema([f for f in s if f.name in wanted]) for s in schemas]
    )
    schema = pa.schema(
        [merged.field(c) for c in selected], metadata=schemas[0].metadata
    )
    clean = {r: c for c, r in normalize_col_names(names).items()}
    return schema, [clean[c] for c in selected]


def _check_columns(columns: Sequence[str] | None) -> None:
    if columns is not None and (isinstance(columns, str) or not columns):
        raise ValueError("columns must be a non-empty list of column names")


def _signal_paths(
    signal_schema: SignalSchema, columns: Sequence[str] | None, replace_source: bool
) -> dict[str, "DataType"]:
    """Return the signals read from files written by DataChain, with the types they
    read as.

    They are `columns`, or else the top-level signals. With `replace_source`, a
    stored `source` from an earlier read is left out, as the reader adds its own.
    A signal inside an optional model or a union is None where that parent
    doesn't hold it, so it reads as optional.
    """
    _check_columns(columns)
    if columns is None:
        paths = [
            name
            for name, anno in signal_schema.values.items()
            if not (replace_source and _is_read_source(name, anno))
        ]
    else:
        paths = list(columns)
    try:
        signals = signal_schema.resolve(*paths).values
    except SignalSchemaError as e:
        available = list(signal_schema.values)
        raise ValueError(f"{e}. Available signals: {available}") from e
    # A readable path such as "u.x" resolves to the same signal as "u.Model.x".
    if len(signals) < len(paths):
        raise ValueError(f"Columns {list(paths)} name a column more than once")
    return {
        path: anno | None if signal_schema.tagged_parent(path) else anno  # type: ignore[misc]
        for path, anno in signals.items()
    }


def _is_read_source(name: str, anno: Any) -> bool:
    """Whether a stored signal is the `source` an earlier tabular read added."""
    return name == "source" and unwrap_optional(anno)[0] is ArrowRow


def _check_output_shape(field: str, anno: Any, path: str, stored: Any) -> None:
    """Raise unless the output field has the shape of the signal it reads: a model,
    optional where the signal is, a union of the same types, or a plain value,
    down through the fields it declares and the union arms' fields."""
    output_kind, stored_kind = classify_field(anno), classify_field(stored)
    if output_kind.is_model != stored_kind.is_model:
        kind = "a model" if output_kind.is_model else "not a model"
        raise ValueError(f"output field {field} is {kind}, unlike {path}")
    output_layout, stored_layout = union_layout(anno), union_layout(stored)
    if not output_kind.is_model:
        if (arms := _union_arms(output_layout)) != _union_arms(stored_layout):
            kind = f"a union of {arms}" if arms else "not a union"
            raise ValueError(f"output field {field} is {kind}, unlike {path}")
        if output_layout is None:
            return
    if stored_kind.is_optional and not output_kind.is_optional:
        raise ValueError(
            f"output field {field} must be optional, as {path} can be None"
        )
    # A union reads its own tag, so it may be optional where the signal isn't.
    if output_kind.is_model and output_kind.is_optional and not stored_kind.is_optional:
        raise ValueError(
            f"output field {field} can't be optional, as {path} is never None"
        )
    if output_layout and stored_layout and not output_kind.is_model:
        for arm, stored_arm in zip(output_layout.arms, stored_layout.arms, strict=True):
            name = arm_selector(arm)
            _check_output_shape(f"{field}.{name}", arm, f"{path}.{name}", stored_arm)
        return
    fields = stored_kind.inner.model_fields
    for name, info in output_kind.inner.model_fields.items():
        if name in fields:
            _check_output_shape(
                f"{field}.{name}",
                info.annotation,
                f"{path}.{name}",
                fields[name].annotation,
            )


def _union_arms(layout: "UnionLayout | None") -> str | None:
    """Return the arms of a tagged union, which name its columns, else None."""
    return None if layout is None else ", ".join(map(arm_selector, layout.arms))


def _in_signals(column: str, signals: Sequence[str]) -> bool:
    """Whether a stored column belongs to one of the signals, e.g. "p.x" to "p"."""
    return any(column == s or column.startswith(f"{s}.") for s in signals)


def _picked_schema(schemas: list[pa.Schema], signals: Sequence[str]) -> pa.Schema:
    """Unify the files' schemas over the picked signals, as only these need
    compatible types across files."""
    picked = [
        pa.schema(
            [
                f
                for f in decode_struct_schema(s, dc_read=True)
                if _in_signals(f.name, signals)
            ],
            metadata=s.metadata,
        )
        for s in schemas
    ]
    return _unify_datachain_schemas(picked)


def _unify_datachain_schemas(schemas: list[pa.Schema]) -> pa.Schema:
    """Unify the schemas of files written by DataChain. A column that one file
    stores as JSON text unifies as JSON, as each file is read with its own types."""
    schemas = [decode_struct_schema(s, dc_read=True) for s in schemas]
    json_cols = {f.name for s in schemas for f in s if isinstance(f.type, pa.JsonType)}
    return pa.unify_schemas(
        [
            pa.schema(
                [f.with_type(pa.json_()) if f.name in json_cols else f for f in s],
                metadata=s.metadata,
            )
            for s in schemas
        ]
    )


def _parent_tags(
    signal_schema: SignalSchema, columns: Sequence[str], paths: Sequence[str]
) -> dict[str, "ParentTag"]:
    """Map each path of the file that only its parent's ``_type_tag`` tells is
    present to that tag column, the parent's layout and the arm holding the path.

    A column, or a model with its own tag, is null where its parent is absent.
    """
    names = set(columns)
    parents = {}
    for path in paths:
        if path in names or f"{path}.{TYPE_TAG_FIELD}" in names:
            continue
        # A path the file lacks is left out of the row, so no tag decides it.
        if not any(c.startswith(f"{path}.") for c in names):
            continue
        if (found := signal_schema.tagged_parent(path)) is not None:
            parent, layout, arm = found
            parents[path] = (f"{parent}.{TYPE_TAG_FIELD}", layout, arm)
    return parents


def _indices(start: int | pa.Array, batch: pa.RecordBatch) -> Iterable[int]:
    """The file row index of each row of a batch, from its first row's index or
    the indices themselves."""
    if isinstance(start, int):
        return range(start, start + batch.num_rows)
    return start.to_pylist()


def _contains_binary(t: pa.DataType) -> bool:
    return (
        pa.types.is_binary(t)
        or pa.types.is_large_binary(t)
        or pa.types.is_binary_view(t)
        or any(_contains_binary(t.field(i).type) for i in range(t.num_fields))
    )


def _read_width(schema: pa.Schema, columns: list[str]) -> tuple[int, int]:
    """Order reads of these columns from narrowest: one primitive column first."""
    for name in columns:
        i = schema.get_field_index(name)
        if i < 0:
            continue
        t = schema.field(i).type
        if len(columns) == 1 and pa.types.is_primitive(t):
            return 0, t.bit_width
        if _contains_binary(t):
            return 2, len(columns)
    return 1, len(columns)


def _datachain_filter_fields(
    schema: pa.Schema, signals: dict[str, Any]
) -> dict[str, tuple[str, type]]:
    """The columns of files written by DataChain that filters on the signals can
    read, by DB name: leaves of a basic type outside an optional model or union,
    as (column, python_type)."""
    signal_schema = SignalSchema(signals)
    names = set(schema.names)
    fields = {}
    for path, anno, has_subtree, _ in signal_schema.get_flat_tree():
        db_name = DEFAULT_DELIMITER.join(path)
        column = ".".join(path)
        inner = unwrap_optional(anno)[0]
        if (
            has_subtree
            or column not in names
            or path[-1] == TYPE_TAG_FIELD
            or signal_schema.enclosing_type_tag(db_name) is not None
            or not filter_type_compatible(schema.field(column).type, inner)
        ):
            continue
        fields[db_name] = (column, inner)
    return fields


_FILE_VALIDATORS = (
    frozenset(File.__pydantic_decorators__.field_validators),
    frozenset(File.__pydantic_decorators__.model_validators),
)
_PLAIN_SCALARS = (int, float, str, bool, bytes, datetime)
_MUTATING_MODEL_CONFIG = (
    "str_strip_whitespace",
    "str_to_lower",
    "str_to_upper",
    "str_min_length",
    "str_max_length",
)


def _is_value_preserving_model(
    model: type["BaseModel"], visited: set[type[Any]]
) -> bool:
    if model in visited:
        return True
    dec, cfg = model.__pydantic_decorators__, model.model_config
    if issubclass(model, File):
        if (
            not dec.field_validators.keys() <= _FILE_VALIDATORS[0]
            or not dec.model_validators.keys() <= _FILE_VALIDATORS[1]
        ):
            return False
    elif dec.field_validators or dec.model_validators:
        return False
    if any(cfg.get(k) not in (None, False) for k in _MUTATING_MODEL_CONFIG):
        return False
    visited.add(model)
    return all(
        not info.metadata and _is_value_preserving_anno(info.annotation, visited)
        for info in model.model_fields.values()
    )


def _is_value_preserving_anno(anno: Any, seen: set[type[Any]] | None = None) -> bool:
    inner, _ = unwrap_optional(anno)
    origin = get_origin(inner)
    if origin in (Annotated, Literal) or inner is Literal:
        return False
    if inner in _PLAIN_SCALARS or inner is Any:
        return True
    if origin in (Union, types.UnionType):
        return all(
            _is_value_preserving_anno(a, seen)
            for a in get_args(inner)
            if a is not type(None)
        )
    if (
        inner in (dict, list)
        or is_mapping_annotation(inner)
        or (is_sequence_annotation(inner) and not is_tuple_annotation(inner))
    ):
        args = get_args(inner)
        return not args or all(_is_value_preserving_anno(a, seen) for a in args)
    if (model := ModelStore.to_pydantic(inner)) is not None:
        return _is_value_preserving_model(model, set() if seen is None else seen)
    return False


def schema_to_output(
    schema: pa.Schema, col_names: Sequence[str] | None = None
) -> tuple[dict[str, type], list[str]]:
    """
    Generate UDF output schema from pyarrow schema.
    Returns a tuple of output schema and original column names (since they may be
    normalized in the output dict).
    """
    signal_schema = get_datachain_schema(schema)
    if signal_schema:
        return signal_schema.values, list(signal_schema.values)

    if col_names and (len(schema) != len(col_names)):
        raise ValueError(
            "Error generating output from Arrow schema - "
            f"Schema has {len(schema)} columns but got {len(col_names)} column names."
        )
    if not col_names:
        col_names = schema.names or []

    normalized_col_dict = normalize_col_names(col_names)
    col_names = list(normalized_col_dict)

    hf_schema = _get_hf_schema(schema)
    if hf_schema:
        return {
            column: hf_type
            for hf_type, column in zip(hf_schema[1].values(), col_names, strict=False)
        }, list(normalized_col_dict.values())

    output = {}
    for field, column in zip(schema, col_names, strict=False):
        output[column] = _arrow_field_type_mapper(field, column)

    return output, list(normalized_col_dict.values())


def arrow_type_mapper(col_type: pa.DataType, column: str = "") -> type:  # noqa: PLR0911
    """Convert pyarrow types to basic types."""
    if pa.types.is_timestamp(col_type):
        return datetime
    if (
        pa.types.is_binary(col_type)
        or pa.types.is_large_binary(col_type)
        or pa.types.is_fixed_size_binary(col_type)
    ):
        return bytes
    if pa.types.is_floating(col_type):
        return float
    if pa.types.is_integer(col_type):
        return int
    if pa.types.is_boolean(col_type):
        return bool
    if pa.types.is_date(col_type):
        return datetime
    if (
        pa.types.is_string(col_type)
        or pa.types.is_large_string(col_type)
        or isinstance(col_type, pa.JsonType)
    ):
        return str
    if (
        pa.types.is_list(col_type)
        or pa.types.is_large_list(col_type)
        or pa.types.is_fixed_size_list(col_type)
    ):
        item_type = _arrow_field_type_mapper(
            col_type.value_field, column, nullable_scalars_only=True
        )
        return list[item_type]  # type: ignore[return-value, valid-type]
    if pa.types.is_struct(col_type):
        type_dict = {}
        for field in col_type:
            type_dict[field.name] = _arrow_field_type_mapper(field, field.name)
        return dict_to_data_model(f"ArrowDataModel_{column}", type_dict)
    if pa.types.is_map(col_type):
        # JSON storage keeps these values, and the dict type restores the keys.
        if _is_scalar_type(col_type.key_type) and _is_scalar_type(col_type.item_type):
            key_type = arrow_type_mapper(col_type.key_type, column)
            item_type = _arrow_field_type_mapper(col_type.item_field, column)
            return dict[key_type, item_type]  # type: ignore[return-value, valid-type]
        return dict
    if isinstance(col_type, pa.lib.DictionaryType):
        return arrow_type_mapper(col_type.value_type)  # type: ignore[return-value]
    if pa.types.is_null(col_type):
        return str  # use strings for null columns
    raise TypeError(f"{col_type!r} datatypes not supported, column: {column}")


def _arrow_field_type_mapper(
    field: pa.Field, column: str = "", *, nullable_scalars_only: bool = False
) -> type:
    dtype = arrow_type_mapper(field.type, column)
    if not field.nullable:
        return dtype
    if nullable_scalars_only and dtype not in NULLABLE_SCALARS:
        # https://github.com/datachain-ai/datachain/issues/1873
        return dtype
    if ModelStore.is_pydantic(dtype):
        return dtype
    return dtype | None  # type: ignore[return-value]


def _is_scalar_type(col_type: pa.DataType) -> bool:
    return (
        pa.types.is_integer(col_type)
        or pa.types.is_floating(col_type)
        or pa.types.is_boolean(col_type)
        or pa.types.is_string(col_type)
        or pa.types.is_large_string(col_type)
    )


def _is_plain_type(col_type: pa.DataType, top_level: bool = False) -> bool:
    """Whether pyarrow gives the column's values as pydantic and the DB keep them,
    typed as `arrow_type_mapper` types them. A top-level column counts after
    `_microseconds`."""
    if (
        pa.types.is_dictionary(col_type)
        or pa.types.is_list(col_type)
        or pa.types.is_large_list(col_type)
        or pa.types.is_fixed_size_list(col_type)
    ):
        return _is_plain_type(col_type.value_type)
    if pa.types.is_timestamp(col_type):
        # pyarrow gives nanoseconds as pandas Timestamps.
        return top_level or col_type.unit != "ns"
    return (
        pa.types.is_integer(col_type)
        or pa.types.is_float32(col_type)
        or pa.types.is_float64(col_type)
        or pa.types.is_boolean(col_type)
        or pa.types.is_string(col_type)
        or pa.types.is_large_string(col_type)
        or pa.types.is_binary(col_type)
        or pa.types.is_large_binary(col_type)
        or pa.types.is_fixed_size_binary(col_type)
        or pa.types.is_null(col_type)
    )


def _microseconds(column: pa.Array) -> pa.Array:
    """A nanosecond timestamp column floored to microseconds, as the DB stores it."""
    col_type = column.type
    if not pa.types.is_timestamp(col_type) or col_type.unit != "ns":
        return column
    naive = column.cast(pa.timestamp("ns"))
    micros = naive.cast(pa.timestamp("us"), safe=False)
    # A cast truncates towards zero. Correct negative fractions without flooring
    # in ns, which would overflow int64 at the earliest representable timestamp.
    rounded_up = pc.greater(micros.cast(pa.timestamp("ns")), naive).cast(pa.int64())
    return pc.subtract(micros.cast(pa.int64()), rounded_up).cast(
        pa.timestamp("us", tz=col_type.tz)
    )


def _json_text(value: Any) -> Any:
    """Return a dict or list as the JSON text the DB stores, other values as they
    are."""
    if not isinstance(value, (dict, list)):
        return value
    return to_json_text(value)


def _get_hf_schema(
    schema: "pa.Schema",
) -> tuple["Features", dict[str, "DataType"]] | None:
    if schema.metadata and b"huggingface" in schema.metadata:
        from datachain.lib.hf import get_output_schema, schema_from_arrow

        features = schema_from_arrow(schema)
        return features, get_output_schema(features)[0]
    return None


def check_file_schema(file: File, schema: pa.Schema) -> None:
    if not (signal_schema := get_datachain_schema(schema)):
        return
    names = set(schema.names)
    for path, *_ in signal_schema.get_flat_tree(include_sentinels=True):
        if path[-1] == TYPE_TAG_FIELD and (tag := ".".join(path)) not in names:
            raise ValueError(
                f"'{file.path}' has no {tag}, as it was written before union "
                "types. Export it again to read it."
            )

    dropped = [
        col
        for col, _, writer_lacked in missing_file_columns(schema, signal_schema)
        if not writer_lacked
    ]
    if dropped:
        raise ValueError(
            f"'{file.path}' is missing {', '.join(dropped)} advertised in its "
            "DataChain schema metadata; export or drop the stale metadata to read it."
        )


def _build_model(model: type["BaseModel"], values: dict[str, Any]) -> "BaseModel":
    return model(**values)
