import asyncio
import copy
import hashlib
import io
import itertools
import re
import shutil
import sys
import tempfile
import threading
import types
import weakref
import zipfile
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Literal,
    TypeAlias,
    TypeVar,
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
from pydantic import BaseModel, create_model

from datachain import json
from datachain.data_storage.codec import to_json_text
from datachain.data_storage.schema import DataTable
from datachain.data_storage.writer import ID_BITS, MAX_ID
from datachain.dataset import DATASET_PREVIEW_ROWS
from datachain.error import DataChainError
from datachain.fs.reference import ReferenceFileSystem
from datachain.lib import external_storage as _ext_storage
from datachain.lib import parquet_ranges
from datachain.lib.arrow_filter import (
    filter_fields,
    filter_type_compatible,
    to_arrow_filter,
)
from datachain.lib.arrow_format import (
    DATASET_FORMATS,
    DEFAULT_BATCH_SIZE,
    add_leaves,
    align_arrow,
    check_format_version,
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
from datachain.lib.csv_io import CsvDataset, csv_dataset_kwargs
from datachain.lib.data_model import (
    NULLABLE_SCALARS,
    TYPE_TAG_FIELD,
    DataModel,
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
from datachain.lib.external import decode_storage_file
from datachain.lib.file import ArrowRow, File, FileChangedError
from datachain.lib.lance_io import (
    LanceDataset,
    LanceTableDataset,
    open_lance_dataset,
)
from datachain.lib.model_store import ModelStore
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.udf import Generator, OutputRows
from datachain.lib.udf_signature import UdfSignature
from datachain.lib.utils import DataChainParamsError, normalize_col_names, unique_name
from datachain.progress import tqdm
from datachain.query.pushdown import Narrowed, ReadRequest, kept_signals
from datachain.query.schema import DEFAULT_DELIMITER
from datachain.utils import safe_closing

if TYPE_CHECKING:
    import pyarrow.parquet as pq
    from datasets.features.features import Features
    from fsspec import Callback

    from datachain.client import Client
    from datachain.dataset import DatasetVersion
    from datachain.lib.arrow_format import Leaf, ParentTag
    from datachain.lib.data_model import DataType, UnionLayout
    from datachain.lib.dc import DataChain
    from datachain.query.session import Session


SCHEMA_READ_THREADS = 32
_MAX_ROWS_PER_FILE = 1 << ID_BITS


_SYS_RAND = "sys.rand"


_HIVE_INT = re.compile(rb"0|-?[1-9][0-9]*")
_MIXED_FILES = "With output, files written by DataChain can't be read with other files"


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
_CSV_CONVERT_OPTIONS = (
    "check_utf8",
    "column_types",
    "null_values",
    "true_values",
    "false_values",
    "decimal_point",
    "strings_can_be_null",
    "quoted_strings_can_be_null",
    "include_columns",
    "include_missing_columns",
    "auto_dict_encode",
    "auto_dict_max_cardinality",
    "timestamp_parsers",
)


def _schema_fingerprint(schema: pa.Schema | None) -> str:
    if schema is None:
        return ""
    return hashlib.sha256(schema.serialize().to_pybytes()).hexdigest()


def _stable_config_value(val: Any) -> Any:  # noqa: PLR0911
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, bytes):
        return {"__bytes__": val.hex()}
    if isinstance(val, (list, tuple)):
        return [_stable_config_value(v) for v in val]
    if isinstance(val, dict):
        return {str(k): _stable_config_value(v) for k, v in sorted(val.items())}
    if isinstance(val, pa.DataType):
        return str(val)
    if isinstance(val, pa.Schema):
        return {"__schema__": _schema_fingerprint(val)}
    return repr(val)


def _narrow_datachain_annotation(
    path: tuple[str, ...], anno: Any, used: frozenset[str]
) -> Any:
    """Narrow a DataChain signal annotation to only the leaf fields referenced
    by ``used`` (in DB column notation), preserving optional wrappers and
    leaving non-model or tagged-union annotations unchanged."""
    if union_layout(anno) is not None:
        return anno
    inner, is_optional = unwrap_optional(anno)
    model = ModelStore.to_pydantic(inner)
    if model is None or not model.model_fields:
        return anno
    # Keep validator-bearing models intact so validation semantics don't change.
    if not _is_value_preserving_model(model, set()):
        return anno
    narrowed_fields: dict[str, tuple[Any, Any]] = {}
    changed = False
    for fname, finfo in model.model_fields.items():
        sub_path = (*path, fname)
        sub_db = DEFAULT_DELIMITER.join(sub_path)
        prefix = sub_db + DEFAULT_DELIMITER
        if not any(c == sub_db or c.startswith(prefix) for c in used):
            changed = True
            continue
        sub_anno = _narrow_datachain_annotation(sub_path, finfo.annotation, used)
        if sub_anno is not finfo.annotation:
            changed = True
        narrowed_fields[fname] = (sub_anno, finfo)
    if not changed or not narrowed_fields:
        return anno
    narrowed_model = create_model(
        f"{model.__name__}_narrowed_{'_'.join(narrowed_fields)}",
        __base__=BaseModel,
        **narrowed_fields,  # type: ignore[call-overload]
    )
    return narrowed_model | None if is_optional else narrowed_model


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
    bounded: bool = False,
):
    file._raise_if_deleted()
    client = file._catalog.get_client(file.source)  # type: ignore[union-attr]
    if isinstance(client.fs, LocalFileSystem) and not file.location:
        client.check_unchanged(file)
        return client.fs
    block_size = 0 if bounded or is_parquet(format) else None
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


_AnyDataset: TypeAlias = (
    Dataset | _StructParquetDataset | LanceTableDataset | LanceDataset | CsvDataset
)


def read_batches(
    ds: Dataset | _StructParquetDataset | LanceDataset | CsvDataset,
    nrows: int | None = None,
    **kw: Any,
) -> Iterator[tuple[int, pa.RecordBatch]]:
    """Yield the file's batches up to nrows rows, each with its first row's
    index."""
    start, remaining = 0, nrows
    if remaining == 0:
        return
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


@dataclass(frozen=True)
class SchemaConflict:
    """An unresolved physical column type conflict across input files."""

    column: str
    types: tuple[str, ...]
    reason: str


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
    schema_conflicts: tuple[SchemaConflict, ...] = ()
    dataset_name: str | None = None
    _row_count_only: bool = False
    _file_entries: dict[tuple[str, str], int] | None = None
    _multi_file: bool = False
    _table_spec: dict[str, Any] | None = None
    _table_fragments: dict[str, int] | None = None
    _global_limit: int | None = None
    _global_remaining: int | None = None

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
        filterable: bool = False,
        file_schema: pa.Schema | None = None,
        schema_conflicts: tuple[SchemaConflict, ...] = (),
        dataset_name: str | None = None,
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
            For files written by DataChain, top-level signal names.
        written_by_datachain : Whether every file must be written by DataChain, or
            none. Not checked if None.
        output_from_types : Whether output_schema was built from types alone, with no
            validators, so rows of plain values can skip it.
        prefetch_max_size : Files larger than this, or of unknown size, aren't
            prefetched.
        projectable : Whether the query planner may narrow this read to the
            columns that later steps use.
        filterable : Whether the query planner may push filters into this read.
        file_schema : First file's pyarrow schema for filter pushdown when
            input_schema is None.
        kwargs: Parameters to pass to pyarrow.dataset.dataset.
        """
        super().__init__()
        self.prefetch_max_size = prefetch_max_size
        self.input_schema = input_schema
        self._orig_schema_fingerprint = _schema_fingerprint(input_schema)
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
        self.filterable = projectable or (filterable and not self.datachain_read)
        self.file_schema = file_schema
        self.schema_conflicts = schema_conflicts
        self.dataset_name = dataset_name
        self.parse_options = kwargs.pop("parse_options", None)
        self.kwargs = kwargs
        # By id(file); the file is held so the id stays its own until process().
        self._parts: dict[
            int, tuple[File, int, tuple[int, list[tuple[int, bytes]]]]
        ] = {}
        self._parts_bytes = 0
        self._parts_lock = threading.Lock()
        self._lance_tables: dict[Any, Any] = {}
        self._lance_unique_sys_ids: dict[Any, bool] = {}

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_parts_lock", None)
        state["_parts"] = {}
        state["_parts_bytes"] = 0
        state["_lance_tables"] = {}
        state["_lance_unique_sys_ids"] = {}
        state["_global_remaining"] = state.get("_global_limit")
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._parts = {}
        self._parts_bytes = 0
        self._parts_lock = threading.Lock()
        self._lance_tables = {}
        self._lance_unique_sys_ids = {}

    def teardown(self) -> None:
        self._lance_tables.clear()
        self._lance_unique_sys_ids.clear()
        self._global_remaining = self._global_limit
        with self._parts_lock:
            for _, reserved, _ in self._parts.values():
                self._parts_bytes = max(0, self._parts_bytes - reserved)
            self._parts.clear()

    def external_scan_hash(self) -> str:
        """Deterministic key of an external scan's effective projection, pushed
        predicate, and pushed row limit."""
        sig_names = list(self.output.values) if self.output is not None else []
        payload = json.dumps(
            [sig_names, self.columns, self.filter_hash, self.nrows],
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _effective_nrows(self) -> int | None:
        if self._global_remaining is not None:
            return max(0, self._global_remaining)
        return self.nrows

    def _set_read_identity(self, filter_hash: str) -> None:
        self.filter_hash = filter_hash

    def _reader_config_fingerprint(self) -> str:
        config: dict[str, Any] = {}
        fmt = self.kwargs.get("format")
        if isinstance(fmt, CsvFileFormat):
            read = fmt.default_fragment_scan_options.read_options
            parse = fmt.parse_options
            convert = fmt.default_fragment_scan_options.convert_options
            handler = getattr(self.parse_options, "invalid_row_handler", None)
            config["format"] = {
                "kind": "csv",
                "read_options": {
                    n: _stable_config_value(getattr(read, n))
                    for n in (*_CSV_READ_OPTIONS, "encoding")
                },
                "parse_options": {
                    n: _stable_config_value(getattr(parse, n))
                    for n in _CSV_PARSE_OPTIONS
                },
                "convert_options": {
                    n: _stable_config_value(getattr(convert, n))
                    for n in _CSV_CONVERT_OPTIONS
                },
                "skip_invalid_rows": handler is not None,
            }
        elif isinstance(fmt, ParquetFileFormat):
            config["format"] = "parquet"
        else:
            config["format"] = _stable_config_value(fmt)
            if self.parse_options is not None:
                config["parse_options"] = _stable_config_value(self.parse_options)
        for k, v in sorted(self.kwargs.items()):
            if k in ("storage_options", "format"):
                continue
            config[k] = _stable_config_value(v)
        return json.dumps(config, sort_keys=True)

    def hash(self, include_body: bool = True) -> str:
        # The original and effective read schemas, reader options, field-to-column
        # mapping, row limit and pushed filter decide what is read, so reads that
        # differ in them must not reuse each other's results.
        orig_schema = getattr(self, "_orig_schema_fingerprint", "")
        eff_schema = _schema_fingerprint(self.input_schema)
        fields = list(self.output_schema.model_fields)
        if self.columns is not None:
            paths = list(self.columns)
        elif self.input_schema is not None and not self.datachain_read:
            paths = list(self.input_schema.names[: len(fields)])
        else:
            paths = fields
        mapping = list(zip(fields, paths, strict=False))
        read = json.dumps(
            [
                orig_schema,
                eff_schema,
                self._reader_config_fingerprint(),
                mapping,
                self.columns,
                self.nrows,
                self._row_count_only,
                self.filter_hash,
            ],
            sort_keys=True,
        )
        return hashlib.sha256((super().hash(include_body) + read).encode()).hexdigest()

    def _conflict_columns(self) -> set[str]:
        return {c.column for c in self.schema_conflicts}

    def _required_physical_columns(self) -> set[str]:
        if self._row_count_only:
            return set()
        schema = (
            self.input_schema if self.input_schema is not None else self.file_schema
        )
        if schema is None:
            return set(self.columns or ()) | set(self.filter_columns)
        reads = self._field_reads(schema)
        required = {col for _, cols in reads.values() for col in cols}
        required.update(self.filter_columns)
        return required

    def validate_read(self) -> None:
        if not self.schema_conflicts:
            return
        required = self._required_physical_columns()
        applicable = [c for c in self.schema_conflicts if c.column in required]
        if not applicable:
            return
        schema = (
            self.input_schema if self.input_schema is not None else self.file_schema
        )
        signal_by_col: dict[str, str] = {}
        if schema is not None:
            for signal, (_, cols) in self._field_reads(schema).items():
                for col in cols:
                    signal_by_col.setdefault(col, signal)
        can_project = self.projectable and not self.delta_key
        if len(applicable) == 1:
            conflict = applicable[0]
            sig = signal_by_col.get(conflict.column)
            sig_note = f" (signal {sig!r})" if sig and sig != conflict.column else ""
            remediation = (
                "Exclude this field with select() or select_except(), "
                "or normalize the input files."
                if can_project
                else "Normalize the input files (or omit fixed output/column "
                "parameters to allow column projection)."
                if not self.delta_key
                else "Normalize the input files."
            )
            if len(conflict.types) == 1:
                msg = (
                    f"Unable to read field {conflict.column!r}{sig_note}: "
                    f"{conflict.reason}. {remediation}"
                )
            else:
                msg = (
                    f"Unable to merge field {conflict.column!r}{sig_note} "
                    f"across files. Incompatible types: "
                    f"{' vs '.join(conflict.types)}. {remediation}"
                )
        else:
            parts = []
            for c in applicable:
                sig = signal_by_col.get(c.column)
                note = f" (signal {sig!r})" if sig and sig != c.column else ""
                parts.append(f"{c.column!r}{note} ({' vs '.join(c.types)})")
            details = "; ".join(parts)
            remediation = (
                "Exclude conflicting fields with select() or select_except(), "
                "or normalize the input files."
                if can_project
                else "Normalize the input files (or omit fixed output/column "
                "parameters to allow column projection)."
                if not self.delta_key
                else "Normalize the input files."
            )
            msg = f"Unable to merge fields across files: {details}. {remediation}"
        raise DatasetPrepareError(self.dataset_name, msg)

    def narrow(self, request: ReadRequest) -> Narrowed["ArrowGenerator"] | None:
        """Return a narrowed copy of this read and the filter terms it pushed,
        or None if it reads the same."""
        schema = (
            self.input_schema if self.input_schema is not None else self.file_schema
        )
        if (
            not self.filterable
            or self.delta_key
            or not self.output_schema.model_fields
            or schema is None
            or (self.input_schema is None and not self._has_plain_schema(schema))
        ):
            return None
        assert self.output is not None
        used = request.columns if self.projectable else None
        keep = kept_signals(self.output.values, used)
        kept = {
            k: v
            for k, v in self.output.values.items()
            if k in keep or v in (Sys, SysRand)
        }
        data = {k: v for k, v in kept.items() if k in self.output_schema.model_fields}
        narrowed_nested = False
        if self.datachain_read and used is not None:
            for k, v in list(data.items()):
                narrowed_anno = _narrow_datachain_annotation((k,), v, used)
                if narrowed_anno is not v:
                    data[k] = kept[k] = narrowed_anno
                    narrowed_nested = True
        reads = self._field_reads(schema)
        conflict_cols = self._conflict_columns()
        row_count_only = False
        if not data and not kept:
            kept = {unique_name("_row", self.output.values): int}
            row_count_only = True
        fmt = self.kwargs.get("format")
        pushed = None
        if request.terms and (is_parquet(fmt) or fmt == "lance"):
            fields = (
                _datachain_filter_fields(schema, data)
                if self.datachain_read
                else filter_fields(schema, data, {k: v[0] for k, v in reads.items()})
            )
            if conflict_cols:
                fields = {
                    db_name: col_info
                    for db_name, col_info in fields.items()
                    if col_info[0] not in conflict_cols
                }
            pushed = to_arrow_filter(request.terms, fields, table=request.table)
        limit = request.limit if self.is_external else None
        eff_limit = (
            limit
            if self.nrows is None
            else (min(self.nrows, limit) if limit is not None else None)
        )
        if (
            not row_count_only
            and not narrowed_nested
            and len(kept) == len(self.output.values)
            and pushed is None
            and eff_limit is None
        ):
            return None
        projected = copy.copy(self)
        projected._parts = {}
        projected._parts_bytes = 0
        projected._parts_lock = threading.Lock()
        projected._lance_tables = {}
        projected._lance_unique_sys_ids = {}
        projected._row_count_only = row_count_only
        projected.columns = [reads[k][0] for k in data]
        projected.output_schema = dict_to_data_model(
            self.output_schema.__name__,
            data,
            original_names=list(data),
            optional=False,
        )
        projected.source = self.source and not row_count_only and len(kept) > len(data)
        projected.output = SignalSchema(kept)
        pushed_terms: tuple[Any, ...] = ()
        if pushed is not None:
            projected.filter, projected.filter_columns, pushed_terms = pushed
            used_cols = set(projected.filter_columns)
            projected.filter_types = tuple(
                (raw, kind) for raw, kind in fields.values() if raw in used_cols
            )
            projected.nested_filter = to_arrow_filter(
                pushed_terms, fields, nested=True, table=request.table
            )[0]  # type: ignore[index]
        if (
            not self.datachain_read
            and not self.is_external
            and self.input_schema is not None
        ):
            needed_cols = list(
                dict.fromkeys([*projected.columns, *projected.filter_columns])
            )
            projected.input_schema = pa.schema(
                [
                    self.input_schema.field(c)
                    for c in needed_cols
                    if self.input_schema.get_field_index(c) >= 0
                ],
                metadata=self.input_schema.metadata,
            )
        if eff_limit is not None:
            projected.nrows = eff_limit
            projected._global_limit = eff_limit
            projected._global_remaining = eff_limit
        if is_parquet(fmt):
            projected.prefetch_max_size = PARTIAL_READ_PREFETCH_MAX_SIZE
        return Narrowed(projected, pushed_terms)

    def _field_reads(self, schema: pa.Schema) -> dict[str, tuple[str, list[str]]]:
        """Map each output field to the column, or for files written by DataChain
        the signal, it reads, and the file columns that hold it."""
        fields = self.output_schema.model_fields
        if not self.datachain_read:
            # Other files' output fields take the columns read, in order.
            names = self.columns if self.columns is not None else schema.names
            return {k: (c, [c]) for k, c in zip(fields, names, strict=False)}
        paths = self.columns if self.columns is not None else list(fields)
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
            or self.is_external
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
        if self._global_remaining is not None and self._global_remaining <= 0:
            return
        file._raise_if_deleted()
        client = (
            file._catalog.get_client(file.source)
            if self.is_external and file._catalog
            else None
        )
        local = client is not None and isinstance(client.fs, LocalFileSystem)
        t = json.loads(lance_fragment) if lance_fragment else self._table_spec
        if file._caching_enabled and t is None and not local and not file.location:
            file.ensure_cached()
        kwargs = self.kwargs
        if format := kwargs.get("format"):
            kwargs["format"] = fix_pyarrow_format(format, self.parse_options)

        # With datachain_read, each file is read with its own columns and types.
        in_schema = (
            None if self.datachain_read or self.is_external else self.input_schema
        )
        with _local_scan(client, file):
            if t is not None:
                key = (t["source"], t["path"], t["version"], t["timestamp"])
                if (lds := self._lance_tables.get(key)) is None:
                    so = {"storage_options": kwargs.get("storage_options")}
                    lds = self._lance_tables[key] = open_lance_dataset(file, t | so)
                fid = (self._table_fragments or {}).get(file.path, t.get("fragment"))
                table_ds = LanceTableDataset(
                    lds, in_schema, datachain_read=self.datachain_read, fragment=fid
                )
                yield from self._rows(file, table_ds, t if lance_fragment else None)
                return
            with safe_closing(
                file_dataset(
                    file, kwargs, in_schema, self.datachain_read, not local, gen=self
                )
            ) as ds:
                yield from self._rows(file, ds)

    def _rows(
        self,
        file: File,
        ds: _AnyDataset,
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
            eff_nrows = self._effective_nrows()
            kw: dict[str, Any] = {
                "batch_size": min(
                    self.DEFAULT_BATCH_SIZE,
                    max(1, eff_nrows) if eff_nrows is not None else sys.maxsize,
                ),
                "batch_readahead": 1,
            }
            if self._row_count_only or not self.output_schema.model_fields:
                kw["columns"] = []
                yield from self._column_batches(
                    self._ext_batches(file, ds, kw), file, source_kwargs
                )
                return
            if self.datachain_read or (isinstance(ds, CsvDataset) and ds.is_typed):
                if (leaves := self._leaves(ds)) is not None:
                    wanted = {leaf.column for leaf in leaves}
                    kw["columns"] = [c for c in schema.names if c in wanted]
                    batches = (
                        (start, leaf_batch(file, leaves, batch), ext_sys)
                        for start, batch, ext_sys in self._ext_batches(file, ds, kw)
                    )
                    yield from self._column_batches(batches, file, source_kwargs)
                    return
                for index, obj, sys_obj in self._signal_objects(ds, kw, file):
                    yield self._process_record(obj, file, index, source_kwargs, sys_obj)
                return
            if (names := self._flat_columns(schema)) is not None:
                kw["columns"] = names
                req_cols = (
                    [
                        (i, name)
                        for i, (name, field) in enumerate(
                            zip(
                                names,
                                self.output_schema.model_fields.values(),
                                strict=True,
                            )
                        )
                        if not classify_field(field.annotation).is_optional
                    ]
                    if self.is_external
                    else ()
                )
                yield from self._column_batches(
                    self._ext_batches(file, ds, kw),
                    file,
                    source_kwargs,
                    required_cols=req_cols,
                )
                return
            if self.columns is not None:
                present = set(schema.names)
                kw["columns"] = [c for c in self.columns if c in present]
                # Decode Hugging Face features only for the columns being read.
                fields = [schema.field(c) for c in kw["columns"]]
                schema = pa.schema(fields, metadata=schema.metadata)
            hf_schema = _get_hf_schema(schema)
            for start, batch, ext_sys in self._ext_batches(file, ds, kw):
                # Maps are read as dicts. Duplicate keys raise an error.
                records = batch.to_pylist(maps_as_pydicts="strict")
                for index, record, sys_obj in zip(
                    _indices(start, batch),
                    records,
                    _sys_objs(batch.num_rows, ext_sys),
                    strict=True,
                ):
                    obj = self._process_non_datachain_record(record, hf_schema, schema)
                    yield self._process_record(obj, file, index, source_kwargs, sys_obj)
        finally:
            self._release_parts_bytes(reserved)

    def _batches(
        self,
        ds: _AnyDataset,
        kw: dict[str, Any],
    ) -> Iterator[tuple[int | pa.Array, pa.RecordBatch]]:
        eff_nrows = self._effective_nrows()
        if eff_nrows == 0:
            return iter(())
        if (
            self.filter is not None
            and not isinstance(ds, CsvDataset)
            and (eff_nrows is None or isinstance(ds, LanceTableDataset))
            and self._has_columns(ds)
        ):
            return filter_batches(
                ds, self.filter, self.filter_columns, self.nested_filter, **kw
            )
        if isinstance(ds, LanceTableDataset):
            return ds.scan_batches(limit=eff_nrows, **kw)
        if isinstance(ds, LanceDataset) and eff_nrows is not None:
            kw["limit"] = eff_nrows
        return read_batches(ds, eff_nrows, **kw)

    def _resolve_keep_id(
        self,
        ds: _AnyDataset,
        batches_iter: Iterator[tuple[int | pa.Array, pa.RecordBatch]],
        eff_nrows: int | None,
    ) -> tuple[bool, list[tuple[int | pa.Array, pa.RecordBatch]]]:
        if isinstance(ds, LanceTableDataset) and bool(
            self._table_fragments and len(self._table_fragments) > 1
        ):
            cache_key = id(ds._ds)
            if cache_key not in self._lance_unique_sys_ids:

                def _scan_table() -> Iterator[pa.RecordBatch]:
                    for b in ds._ds.scanner(columns=["sys.id"]).to_batches():
                        yield b.select(["sys.id"])

                self._lance_unique_sys_ids[cache_key] = _unique_int64_column(
                    _scan_table, "sys.id"
                )
            return self._lance_unique_sys_ids[cache_key], []

        def _scan() -> Iterator[pa.RecordBatch]:
            if isinstance(ds, LanceTableDataset):
                for _, b in ds.scan_batches(columns=["sys.id"]):
                    yield b
                return
            yield from ds.to_batches(columns=["sys.id"])

        if self.filter is not None or eff_nrows is not None:
            return _unique_int64_column(_scan, "sys.id"), []
        first = next(batches_iter, None)
        if first is None:
            return False, []
        if not _unique_int64_column(lambda: iter((first[1],)), "sys.id"):
            return False, [first]
        second = next(batches_iter, None)
        if second is None:
            return True, [first]
        return _unique_int64_column(_scan, "sys.id"), [first, second]

    def _ext_batches(
        self,
        file: File | None,
        ds: _AnyDataset,
        kw: dict[str, Any],
    ) -> Iterator[tuple[int | pa.Array, pa.RecordBatch, Any]]:
        if not self.is_external:
            for start, batch in self._batches(ds, kw):
                yield start, batch, None
            return
        eff_nrows = self._effective_nrows()
        if eff_nrows == 0:
            return
        entries = self._file_entries
        file_offset = entries[(file.source, file.path)] if entries and file else 0
        schema = ds.schema
        keep_rand = (
            is_written_by_datachain(schema)
            and "sys.rand" in schema.names
            and pa.types.is_int64(schema.field("sys.rand").type)
        )
        candidate_id = (
            keep_rand
            and not self._multi_file
            and "sys.id" in schema.names
            and pa.types.is_int64(schema.field("sys.id").type)
        )
        sys_cols = (
            ("sys.id", "sys.rand")
            if candidate_id
            else (("sys.rand",) if keep_rand else ())
        )
        if sys_cols:
            cols = kw.get("columns")
            names = [*(schema.names if cols is None else cols), *sys_cols]
            kw = {**kw, "columns": list(dict.fromkeys(names))}
        batches_iter = iter(self._batches(ds, kw))
        keep_id, prefix = (
            self._resolve_keep_id(ds, batches_iter, eff_nrows)
            if candidate_id
            else (False, [])
        )
        for start, batch in itertools.chain(prefix, batches_iter):
            n = batch.num_rows
            if self._global_remaining is not None:
                self._global_remaining = max(0, self._global_remaining - n)
            if keep_id:
                sids = batch.column("sys.id")
            else:
                idx = (
                    np.arange(start, start + n, dtype=np.int64)
                    if isinstance(start, int)
                    else start.to_numpy()
                )
                if isinstance(ds, LanceTableDataset):
                    idx = idx & 0xFFFFFFFF
                if n and (
                    int(idx[-1]) >= _MAX_ROWS_PER_FILE
                    or file_offset + int(idx[-1]) + 1 > MAX_ID
                ):
                    raise DataChainError(
                        f"File {(file.path if file else '')!r} row offset "
                        f"exceeds maximum ({_MAX_ROWS_PER_FILE})"
                    )
                sids = pa.array(idx + (file_offset + 1), type=pa.int64())
            rc = batch.column("sys.rand") if keep_rand else None
            if rc is None:
                rc = derive_sys_rand(sids)
            elif rc.null_count:
                rc = pc.coalesce(rc, derive_sys_rand(sids))
            yield start, batch, (sids, rc)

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
        return self._holds_types(schema) and (
            self.input_schema is not None
            or self._has_plain_schema(schema, allow_missing=True)
        )

    def _holds_schema(self, schema: pa.Schema) -> bool:
        return (
            self._holds(schema.names)
            and self._holds_types(schema)
            and (
                self.input_schema is not None
                or self._has_plain_schema(schema, allow_missing=True)
            )
        )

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

    def _has_plain_schema(
        self, schema: pa.Schema, *, allow_missing: bool = False
    ) -> bool:
        """Whether every output field has a plain type matching ``schema`` as
        pyarrow gives it (no Hugging Face metadata, validators, Literal,
        Annotated, or type coercion)."""
        fields = list(self.output_schema.model_fields.values())
        names = (self.columns if self.columns is not None else schema.names)[
            : len(fields)
        ]
        if (schema.metadata and b"huggingface" in schema.metadata) or len(names) != len(
            fields
        ):
            return False
        for name, field in zip(names, fields, strict=True):
            if field.metadata:
                return False
            i = schema.get_field_index(name)
            if i < 0:
                if allow_missing:
                    continue
                return False
            inner, _ = unwrap_optional(field.annotation)
            if (
                not _is_plain_type(col_type := schema.field(i).type, top_level=True)
                or not isinstance(inner, type)
                or inner != arrow_type_mapper(col_type)
            ):
                return False
        return True

    def _flat_columns(self, schema: pa.Schema) -> list[str] | None:
        """Return the columns that the output fields take, when each takes its
        values as pyarrow gives them. Then no model is built per row. Else None."""
        if not self.output_from_types:
            return None
        fields = list(self.output_schema.model_fields.values())
        names = (self.columns if self.columns is not None else schema.names)[
            : len(fields)
        ]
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
        batches: Iterator[tuple[int | pa.Array, pa.RecordBatch, Any]],
        file: File,
        source_kwargs: dict[str, Any] | None,
        *,
        required_cols: Sequence[tuple[int, str]] = (),
    ) -> Iterator[pa.RecordBatch]:
        """The batches as the output's leaf columns, with no row built in Python."""
        if source_kwargs is not None:
            # Every row's source is the same but its index: the file's columns,
            # the index, then the read options.
            source = ArrowRow(file=file, index=0, kwargs=source_kwargs)
            *file_values, _, stored_options = map(_json_text, flatten(source))
        for start, batch, ext_sys in batches:
            n = batch.num_rows if ext_sys is None else len(ext_sys[0])
            if not n:
                continue
            for idx, col_name in required_cols:
                if batch.column(idx).null_count > 0:
                    raise ValueError(f"'{file.path}' holds None in {col_name}")
            if self._row_count_only:
                columns = [pa.repeat(pa.scalar(1, pa.int64()), n)]
            else:
                columns = [_microseconds(c) for c in batch.columns]
            if ext_sys is not None:
                columns = [*ext_sys, *columns]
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

    def _leaves(self, ds: _AnyDataset) -> list["Leaf"] | None:
        """The output's leaf columns as the file stores them, in output order, or
        None when its rows must be built as models: the output has a model with
        validators, or the file lacks a leaf's column or stores it with another
        Arrow type than the leaf's type is written with."""
        schema = ds.schema
        is_typed_csv = isinstance(ds, CsvDataset) and ds.is_typed
        if not self.output_from_types or not (
            is_written_by_datachain(schema) or is_typed_csv
        ):
            return None
        fields = self.output_schema.model_fields
        if not all(
            not info.metadata and _is_value_preserving_anno(info.annotation)
            for info in fields.values()
        ):
            return None
        paths = (
            list(fields)
            if is_typed_csv
            else (self.columns if self.columns is not None else list(fields))
        )
        leaves: list[Leaf] = []
        for info, path in zip(fields.values(), paths, strict=True):
            add_leaves(leaves, info.annotation, path, None)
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
        ds: _AnyDataset,
        kw: dict[str, Any],
        file: File | None = None,
    ) -> Iterator[tuple[int, "BaseModel", Sys | None]]:
        """Read each row of a file written by DataChain into the output model by
        column position, as rows are read from the DB, with its index. A column
        the file lacks leaves its field out, so the field takes its default."""
        model, schema = self.output_schema, ds.schema
        paths = self.columns if self.columns is not None else list(model.model_fields)
        signal_schema = get_datachain_schema(schema)
        names = [
            ".".join(column)
            for info, path in zip(model.model_fields.values(), paths, strict=True)
            for column in iter_field_columns(info.annotation, (path,))
        ]
        defaults: dict[str, tuple[Any, ParentTag | None]] = {}
        wanted = set(names)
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
        for start, batch, ext_sys in self._ext_batches(file, ds, kw):
            values = {
                name: column_values(column, name in json_cols)
                for name, column in zip(batch.schema.names, batch.columns, strict=True)
            }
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
            for index, row, sys_obj in zip(
                _indices(start, batch),
                rows,
                _sys_objs(batch.num_rows, ext_sys),
                strict=True,
            ):
                obj = unflatten_to_json_pos(model, row, 0, _build_model)[0]
                yield index, model(**obj), sys_obj

    def _process_record(
        self,
        obj: "BaseModel",
        file: File,
        index: int,
        source_kwargs: dict[str, Any] | None,
        sys_obj: Sys | None = None,
    ):
        vals: list[Any] = [obj]
        if source_kwargs is not None:
            arrow_file = ArrowRow(file=file, index=index, kwargs=source_kwargs)
            vals = [arrow_file, *vals]
        if sys_obj is not None:
            vals = [sys_obj, *vals]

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
        arrow_schema: pa.Schema | None = None,
    ):
        names = self.columns if self.columns is not None else list(record)
        fields = self.output_schema.model_fields
        values = {}
        for (field, field_info), name in zip(fields.items(), names, strict=False):
            value = record.get(name)
            anno = field_info.annotation
            if (
                value is not None
                and hf_schema
                and (feat := hf_schema[0].get(name)) is not None
            ):
                from datachain.lib.hf import convert_feature

                value = convert_feature(value, feat, anno)
            elif value is not None:
                col_type = (
                    arrow_schema.field(name).type
                    if arrow_schema is not None
                    and arrow_schema.get_field_index(name) >= 0
                    else None
                )
                value = _coerce_arrow_value(value, col_type, anno)
            values[field] = value
        return self.output_schema(**values)


def _coerce_arrow_value(
    value: Any,
    arrow_type: pa.DataType | None,
    anno: Any,
) -> Any:
    if value is None:
        return None
    inner = unwrap_optional(anno)[0]
    if isinstance(value, list) and is_sequence_annotation(inner):
        args = get_args(inner)
        if args:
            item_anno = args[0]
            item_type = (
                arrow_type.value_type
                if arrow_type is not None
                and (
                    pa.types.is_list(arrow_type)
                    or pa.types.is_large_list(arrow_type)
                    or pa.types.is_fixed_size_list(arrow_type)
                )
                else None
            )
            if (
                item_type is None
                or pa.types.is_struct(item_type)
                or pa.types.is_list(item_type)
                or pa.types.is_large_list(item_type)
                or pa.types.is_fixed_size_list(item_type)
                or ModelStore.to_pydantic(unwrap_optional(item_anno)[0]) is not None
            ):
                return [
                    _coerce_arrow_value(item, item_type, item_anno) for item in value
                ]
        return value
    if isinstance(value, dict) and (model := ModelStore.to_pydantic(inner)) is not None:
        mfields = model.model_fields
        field_names = list(mfields)
        if arrow_type is not None and pa.types.is_struct(arrow_type):
            raw_fields = [arrow_type.field(i) for i in range(arrow_type.num_fields)]
            raw_names = [f.name for f in raw_fields]
            raw_types: dict[str, pa.DataType] = {f.name: f.type for f in raw_fields}
        else:
            raw_names = list(value)
            raw_types = {}
        norm_by_raw = {
            orig: norm for norm, orig in normalize_col_names(raw_names).items()
        }
        aliases = (
            model._model_fields_by_aliases()
            if hasattr(model, "_model_fields_by_aliases")
            else {}
        )
        remapped: dict[str, Any] = {}
        for idx, raw_name in enumerate(raw_names):
            if raw_name not in value:
                continue
            if raw_name in mfields:
                target_name = raw_name
            elif raw_name in aliases:
                target_name = aliases[raw_name][0]
            elif (norm := norm_by_raw.get(raw_name)) is not None and norm in mfields:
                target_name = norm
            elif len(raw_names) == len(field_names):
                target_name = field_names[idx]
            else:
                target_name = raw_name
            child_anno = (
                mfields[target_name].annotation if target_name in mfields else Any
            )
            remapped[target_name] = _coerce_arrow_value(
                value[raw_name], raw_types.get(raw_name), child_anno
            )
        return model(**remapped)
    return value


def _iter_limited_column(
    scan: Callable[[], Iterator[pa.RecordBatch]], col_name: str, limit: int | None
) -> Iterator[pa.Array]:
    remaining = limit
    with safe_closing(scan()) as batches:
        for batch in batches:
            if not batch.num_rows:
                continue
            if remaining is not None:
                if remaining <= 0:
                    break
                batch = batch.slice(0, remaining)
                remaining -= batch.num_rows
            yield batch.column(col_name)


def _unique_int64_column(
    scan: Callable[[], Iterator[pa.RecordBatch]],
    col_name: str,
    limit: int | None = None,
) -> bool:
    """Return True iff every value in ``col_name`` (up to ``limit``) is non-null
    and unique, using an O(1)-memory monotonic fast path."""
    prev_max: int | None = None
    monotonic = True
    with safe_closing(_iter_limited_column(scan, col_name, limit)) as cols:
        for col in cols:
            if col.null_count:
                return False
            arr = col.to_numpy(zero_copy_only=False)
            if (prev_max is not None and int(arr[0]) <= prev_max) or (
                len(arr) > 1 and not bool(np.all(arr[1:] > arr[:-1]))
            ):
                if len(np.unique(arr)) != len(arr):
                    return False
                monotonic = prev_max is None and next(cols, None) is None
                break
            prev_max = int(arr[-1])
    if monotonic:
        return True
    seen: set[int] = set()
    for col in _iter_limited_column(scan, col_name, limit):
        if col.null_count:
            return False
        vals = col.to_pylist()
        before = len(seen)
        seen.update(vals)
        if len(seen) != before + len(vals):
            return False
    return True


def derive_sys_rand(sys_ids: Any) -> pa.Array:
    with np.errstate(over="ignore"):
        z = np.asarray(sys_ids, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = (z ^ (z >> np.uint64(31))) & np.uint64(DataTable.MAX_RANDOM)
    return pa.array(z.astype(np.int64), type=pa.int64())


def _sys_objs(n: int, ext_sys: tuple[pa.Array, pa.Array] | None) -> list[Sys | None]:
    if ext_sys is None:
        return [None] * n
    sids, srands = ext_sys[0].to_pylist(), ext_sys[1].to_pylist()
    return [Sys(id=i, rand=r) for i, r in zip(sids, srands, strict=True)]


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
    use_cache: bool = True,
    gen: ArrowGenerator | None = None,
    metadata_only: bool = False,
) -> Dataset | _StructParquetDataset | LanceDataset | CsvDataset:
    file._raise_if_deleted()
    if kwargs.get("format") == "lance":
        return LanceDataset(
            file,
            schema,
            datachain_read=datachain_read,
            use_cache=use_cache,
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
        limit = 1 if metadata_only else (gen._effective_nrows() if gen else None)
        if use_cache and not file.location and (cache_path := file.get_local_path()):
            fs: Any = ReferenceFileSystem({fs_path: [cache_path]})
        else:
            if (
                parts is None
                and gen is not None
                and (columns := gen._parquet_columns(file))
            ):
                _, parts, _ = gen._read_parquet_parts(file, columns)
            fs = pyarrow_fs(
                file,
                kwargs.get("format"),
                parts,
                bounded=limit is not None and "csv_options" in kwargs,
            )
        if (csv_opts := kwargs.get("csv_options")) is not None:
            return CsvDataset(file, csv_opts, fs=fs, nrows=limit)
        kw = {k: v for k, v in kwargs.items() if k != "hive_partitioning"}
        if is_parquet(kw.get("format")):
            ds = _open_parquet_dataset(fs_path, fs, kw)
            if (hive := kwargs.get("hive_partitioning")) is not None:
                expr = hive_expression(f"{file.source}/{file.path}", hive)
                (raw_frag,) = ds.get_fragments()
                frag = ds.format.make_fragment(raw_frag.path, ds.filesystem, expr)
                ds = FileSystemDataset(
                    [frag], with_fields(ds.schema, hive), ds.format, ds.filesystem
                )
            if limit is not None and not metadata_only:
                # The scanner prebuffers column chunks across all selected row groups.
                (frag,) = ds.get_fragments()
                groups = []
                remaining = limit
                for group in frag.row_groups:
                    if remaining <= 0:
                        break
                    groups.append(group.id)
                    remaining -= group.num_rows
                ds = FileSystemDataset(
                    [frag.subset(row_group_ids=groups)],
                    ds.schema,
                    ds.format,
                    ds.filesystem,
                )
            check_format_version(file.path, format_version(ds.schema))
            decoded = decode_struct_schema(ds.schema, datachain_read)
            if decoded != ds.schema:
                return _StructParquetDataset(ds, decoded, target=schema)
            if schema is not None and ds.schema != schema:
                return FileSystemDataset(
                    list(ds.get_fragments()), schema, ds.format, ds.filesystem
                )
            return ds
        ds = dataset(fs_path, schema=schema, filesystem=fs, **kw)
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
    nrows: int | None = None,
    schemas: list[pa.Schema] | None = None,
    name: str | None = None,
    schemas_null_free: set[str] | None = None,
    **kwargs: Any,
) -> tuple[ArrowGenerator, dict[str, Any]]:
    kwargs.setdefault("format", "lance")
    schema, read, written_by_datachain, file_schema = None, None, None, None
    conflicts: tuple[SchemaConflict, ...] = ()
    dataset_name = (
        name if name is not None else (chain.name if chain is not None else None)
    )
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
            schema, output, read, conflicts = infer_output(
                ordered, null_free, col_names, source and not column
            )
        if isinstance(output, dict):
            declared = infer and is_written_by_datachain(schema)
            model = dict_to_data_model(
                model_name or column or "", output, optional=not declared
            )
        else:
            model = output
        if not infer:
            read, schema, file_schema = read_columns(
                chain,  # type: ignore[arg-type]
                model,
                source and not column,
                schema=ordered[0] if ordered else None,
                **kwargs,
            )
            written_by_datachain = schema is not None
    except (ValueError, pa.ArrowTypeError) as e:
        raise DatasetPrepareError(dataset_name, e) from e

    out: dict[str, Any] = (
        {column: model}
        if column
        else {k: v.annotation for k, v in model.model_fields.items()}
    )
    if source:
        out = {unique_name("source", out): ArrowRow} | out
    return (
        ArrowGenerator(
            schema,
            model,
            source,
            nrows,
            columns=read,
            written_by_datachain=written_by_datachain,
            output_from_types=from_types,
            prefetch_max_size=PARTIAL_READ_PREFETCH_MAX_SIZE if nrows else None,
            projectable=infer and not col_names and not column,
            filterable=(infer or isinstance(output, dict))
            and not col_names
            and not column,
            file_schema=file_schema,
            schema_conflicts=conflicts,
            dataset_name=dataset_name,
            **kwargs,
        ),
        out,
    )


_EXT_CHANGED_HINT = "Restore the original file or register/save a new dataset version."


@contextmanager
def _local_scan(client: "Client | None", file: File) -> Iterator[None]:
    try:
        yield
    except FileChangedError as e:
        if client is None:
            raise
        change = (
            f"{e.change}, a git checkout or branch switch may be the cause"
            if isinstance(client.fs, LocalFileSystem)
            else e.change
        )
        raise FileChangedError(e.source, e.path, change, hint=_EXT_CHANGED_HINT) from e
    except FileNotFoundError as e:
        if client is None or not isinstance(client.fs, LocalFileSystem):
            raise
        h = "a git checkout or branch switch may be the cause"
        m = (
            f"{file.source}/{file.path} is missing"
            if e.errno
            else f"{str(e).split('. Re-run ', 1)[0]}; file changed"
        )
        raise (
            FileNotFoundError(e.errno, f"{m} ({h})", e.filename)
            if e.errno
            else FileNotFoundError(f"{m} ({h})")
        ) from e


def _resolve_ext_uri(raw_uri: str, catalog: Any) -> tuple[str, bool]:
    loc = _ext_storage.is_local_storage_uri(raw_uri)
    try:
        if loc and not catalog._allows_local_storage():
            raise ValueError(
                f"Local path ({raw_uri!r}) is not accessible with this metastore"
            )
        return _ext_storage.resolve_storage_uri(raw_uri, catalog.project_root), loc
    except ValueError as exc:
        raise DataChainError(str(exc)) from exc


def _external_storage_format(version: "DatasetVersion") -> tuple[dict[str, Any], str]:
    storage = version.storage
    fmt = storage.get("format") if isinstance(storage, dict) else None
    if not isinstance(storage, dict) or fmt not in DATASET_FORMATS:
        raise DataChainError(
            f"Unsupported dataset storage format {fmt!r}; please upgrade datachain"
        )
    try:
        _ext_storage.validate_storage(storage, complete=True)
    except ValueError as exc:
        raise DataChainError(
            "Unsupported dataset storage descriptor; please upgrade datachain"
        ) from exc
    return storage, fmt


@contextmanager
def _open_pinned_lance_table(
    tbl: dict[str, Any], session: "Session"
) -> Iterator[tuple[Any, File, dict[str, Any], bool]]:
    resolved_uri, is_local = _resolve_ext_uri(tbl["uri"], session.catalog)
    t_file = File.at(resolved_uri.rstrip("/\\"), session=session)
    t_file._set_stream(session.catalog, caching_enabled=False)
    client = session.catalog.get_client(t_file.source)
    table_spec = {
        "source": t_file.source,
        "path": t_file.path,
        "version": tbl["version"],
        "timestamp": tbl["timestamp"],
    }
    with _local_scan(client, t_file):
        yield open_lance_dataset(t_file, table_spec), t_file, table_spec, is_local


def _iter_pinned_files(
    storage: dict[str, Any], session: "Session", *, caching_enabled: bool
) -> Iterator[tuple[File, bool]]:
    for entry in storage["files"]:
        resolved_uri, is_local = _resolve_ext_uri(entry["uri"], session.catalog)
        file = decode_storage_file(entry, File.at(resolved_uri, session=session))
        file._set_stream(session.catalog, caching_enabled=caching_enabled)
        yield file, is_local


def verify_external_storage(version: "DatasetVersion", session: "Session") -> None:
    """Verify that an external dataset version's pinned storage is accessible
    and unchanged without reading its rows."""
    storage, _ = _external_storage_format(version)
    if "table" in storage:
        with _open_pinned_lance_table(storage["table"], session):
            return
    for file, _ in _iter_pinned_files(storage, session, caching_enabled=False):
        client = session.catalog.get_client(file.source)
        with _local_scan(client, file):
            client.check_unchanged(file)


def external_arrow_generator(
    version: "DatasetVersion",
    session: "Session",
    settings: dict[str, Any],
    *,
    input_schema: pa.Schema | None = None,
) -> tuple[list[File], ArrowGenerator]:
    storage, fmt = _external_storage_format(version)
    col_types = {
        k: v
        for k, v in (version.schema or {}).items()
        if k not in ("sys__id", "sys__rand")
    }
    user_schema = (
        SignalSchema.deserialize(version.feature_schema)
        if version.feature_schema
        else SignalSchema.from_column_types(col_types)
    ).clone_without_sys_signals()
    ds_kwargs = csv_dataset_kwargs(
        fmt, storage.get("options"), signal_schema=user_schema
    )
    files: list[File] = []
    file_entries: dict[tuple[str, str], int] = {}
    table_spec: dict[str, Any] | None = None
    table_fragments: dict[str, int] | None = None
    any_local = False
    if "table" in storage:
        with _open_pinned_lance_table(storage["table"], session) as (
            lds,
            t_file,
            table_spec,
            any_local,
        ):
            input_schema = decode_struct_schema(lds.schema, validate_metadata=True)
            table_fragments = {}
            for idx, frag in enumerate(lds.get_fragments()):
                df = frag.data_files()[0]
                f_path = f"{t_file.path}/data/{df.path}".lstrip("/")
                f = File(
                    source=t_file.source, path=f_path, size=df.file_size_bytes or 0
                )
                f._set_stream(session.catalog, caching_enabled=False)
                file_entries[(f.source, f.path)] = idx << ID_BITS
                table_fragments[f.path] = frag.fragment_id
                files.append(f)
    else:
        for idx, (file, loc) in enumerate(
            _iter_pinned_files(
                storage, session, caching_enabled=bool(settings.get("cache"))
            )
        ):
            any_local = any_local or loc
            file_entries[(file.source, file.path)] = idx << ID_BITS
            files.append(file)
        if input_schema is None:
            file = files[0]
            client = session.catalog.get_client(file.source)
            is_local = isinstance(client.fs, LocalFileSystem)
            with (
                _local_scan(client, file),
                safe_closing(
                    file_dataset(
                        file, ds_kwargs, use_cache=not is_local, metadata_only=True
                    )
                ) as ds,
            ):
                input_schema = ds.schema
        if part := storage.get("partitioning"):
            hive = hive_partitioning([e["uri"] for e in storage["files"]], input_schema)
            if hive is None or set(hive[0].names) != set(part["fields"]):
                raise DataChainError("Files don't match the version's partitioning")
            ds_kwargs["hive_partitioning"] = hive[0]
            input_schema = with_fields(input_schema, hive[0])

    full_schema = SignalSchema({"sys": Sys}) | user_schema
    is_dc = is_written_by_datachain(input_schema)
    model = dict_to_data_model(
        "", user_schema.values, original_names=list(user_schema.values), optional=False
    )
    gen = ArrowGenerator(
        input_schema=input_schema, output_schema=model, source=False,
        columns=None if is_dc else list(input_schema.names),
        written_by_datachain=is_dc, output_from_types=True, projectable=True,
        **ds_kwargs,
    )  # fmt: skip
    gen._is_external = True
    gen._file_entries = file_entries
    gen._table_spec = table_spec
    gen._table_fragments = table_fragments
    gen._multi_file = table_spec is None and len(files) > 1
    if any_local or fmt == "lance":
        gen._prefetch = 0
    elif (prefetch := settings.get("prefetch")) is not None:
        gen._prefetch = prefetch
    sign = UdfSignature.parse(
        "", {}, func=gen, params=None, output=full_schema.values, is_generator=True
    )
    DataModel.register(list(sign.output_schema.values.values()))
    gen._init(sign, SignalSchema({"file": File}), None)
    return files, gen


def _external_preview(
    version: "DatasetVersion", session: "Session", input_schema: pa.Schema | None
) -> list[dict[str, Any]]:
    files, gen = external_arrow_generator(
        version, session, {}, input_schema=input_schema
    )
    output = OutputRows(gen, session.catalog.warehouse)
    stored: list[Sequence[Any]] = []
    with gen._teardown_on_exit():
        for file in files:
            gen.nrows = DATASET_PREVIEW_ROWS - len(stored)
            with safe_closing(gen.process(file)) as results:
                for result in results:
                    if isinstance(result, pa.RecordBatch):
                        batch = output.encode_batch(result)
                        if isinstance(batch, pa.RecordBatch):
                            stored.extend(zip(*batch.to_pydict().values(), strict=True))
                        else:
                            stored.extend(batch)
                    else:
                        stored.append(output(result))
            if len(stored) == DATASET_PREVIEW_ROWS:
                break
    return [
        dict(zip(output.names, row, strict=True))
        for row in output.codec.decode_rows(stored)
    ]


def _file_datasets(chain: "DataChain", **kwargs) -> Iterator[Dataset | LanceDataset]:
    kwargs = _dataset_kwargs(kwargs)
    for (file,) in chain.to_iter("file"):
        yield file_dataset(file, kwargs, metadata_only=True)  # type: ignore[arg-type]


def file_schemas(chain: "DataChain", **kwargs) -> tuple[list[pa.Schema], set[str]]:
    """Return the schema of each file in the chain, by path, so the first file
    gives the saved DataChain schema, as in `read_columns`, and the signals and
    columns no file written by DataChain holds a null in."""
    files: list[File] = chain.order_by("file.path").to_values("file")  # type: ignore[assignment]
    schemas, null_free, _ = schemas_from_files(files, **kwargs)
    for file, schema in zip(files, schemas, strict=True):
        check_file_schema(file, schema)
    return schemas, null_free


def schemas_from_files(
    files: Sequence[File],
    *,
    count_rows: bool = False,
    **kwargs: Any,
) -> tuple[list[pa.Schema], set[str], int | None]:
    kwargs = _dataset_kwargs(kwargs)
    fmt = kwargs.get("format")

    def file_schema(file: File) -> tuple[pa.Schema, set[str], int | None]:
        file._raise_if_deleted()
        use_cache = not isinstance(file.get_fs(), LocalFileSystem)
        with safe_closing(
            file_dataset(file, kwargs, use_cache=use_cache, metadata_only=True)
        ) as ds:
            schema, null_free, rows = ds.schema, null_free_columns(ds), None
            if count_rows and isinstance(ds, LanceDataset):
                rows = ds.num_rows
            elif (
                count_rows
                and is_parquet(fmt)
                and isinstance(ds, (Dataset, _StructParquetDataset))
            ):
                rows = sum(f.metadata.num_rows for f in ds.get_fragments())
        return schema, null_free, rows

    with ThreadPoolExecutor(max(1, min(SCHEMA_READ_THREADS, len(files)))) as pool:
        found = list(pool.map(file_schema, files))
    if not found:
        raise ValueError(
            "Cannot infer schema (no files to process or can't access them)"
        )
    total = (
        sum(r for _, _, r in found if r is not None)
        if count_rows and all(r is not None for _, _, r in found)
        else None
    )
    return [s for s, _, _ in found], set.intersection(*(n for _, n, _ in found)), total


def _user_names(schema: pa.Schema) -> list[str]:
    if is_written_by_datachain(schema):
        return [c for c in schema.names if c not in ("sys.id", "sys.rand")]
    return list(schema.names)


def _norm_col(name: str) -> str:
    return re.sub(r"[^0-9a-z]+", "_", name.lower()).strip("_")


def _bad_names(names: Sequence[str]) -> bool:
    """Whether third-party column names are reserved, invalid or collide."""
    norms = [_norm_col(c) for c in names]
    return (
        any(c.strip().lower().startswith(("sys.", "sys__")) for c in names)
        or any(
            not n.isidentifier()
            or n in ("sys", "sys_id", "sys_rand")
            or (n.startswith("model_") and hasattr(BaseModel, n))
            for n in norms
        )
        or len(set(norms)) != len(norms)
    )


def parse_schema_arg(
    schema: Any, *, header: bool = True
) -> tuple[SignalSchema | None, list[str] | None]:
    if not header and schema is None:
        raise DataChainParamsError("schema is required when header=False")
    if schema is None:
        return None, None
    if isinstance(schema, Sequence) and not isinstance(schema, (str, bytes, bytearray)):
        if not schema or not all(isinstance(c, str) and c for c in schema):
            raise DataChainParamsError(
                "schema sequence must be a non-empty list of column names"
            )
        return None, list(schema)
    if isinstance(schema, dict) and schema and all(isinstance(k, str) for k in schema):
        return SignalSchema(schema), None
    if ModelStore.is_pydantic(schema) and schema.model_fields:
        annos = {k: v.annotation for k, v in schema.model_fields.items()}
        return SignalSchema(annos), None  # type: ignore[arg-type]
    raise DataChainParamsError(f"Invalid schema: {schema!r}")


def _raw_header(schema: pa.Schema) -> list[str]:
    if raw := (schema.metadata or {}).get(b"datachain:raw_cols"):
        return json.loads(raw)
    return _user_names(schema)


def _missing_stored_fields(schema: pa.Schema, dc: SignalSchema) -> list[pa.Field]:
    present = set(schema.names)
    present.update(
        name
        for name, _, writer_lacked in missing_file_columns(schema, dc)
        if writer_lacked
    )
    return [f for f in parquet_schema(dc) if f.name not in present]


def _check_stored_columns(ds_name: str, schema: pa.Schema) -> None:
    """Raise unless the file stores every column its DataChain schema declares."""
    if (dc := get_datachain_schema(schema)) is None:
        return
    if missing := _missing_stored_fields(schema, dc.clone_without_sys_signals()):
        raise DatasetPrepareError(
            ds_name,
            f"Columns {[f.name for f in missing]} are not stored in the files "
            "or their Hive directories",
        )


def hive_partitioning(
    uris: Sequence[str], schema: pa.Schema
) -> tuple[pa.Schema, set[str]] | None:
    """The Hive partition fields of the files and those no path holds a null in:
    the columns a DataChain schema declares but the files don't store, or else
    the keys of the directories, as int if every value is an int64, else str."""
    dirs = [_ext_storage.hive_dirs(u) for u in uris]
    keys = dirs[0].keys()
    if (dc := get_datachain_schema(schema)) is not None:
        types = {f.name: f.type for f in _missing_stored_fields(schema, dc)}
    elif _bad_names([*schema.names, *keys]) or any(d.keys() != keys for d in dirs):
        return None
    else:
        types = {k: _hive_type([d[k] for d in dirs]) for k in keys}
    if not types or any(not types.keys() <= d.keys() for d in dirs):
        return None
    free = {k for k in types if all(d[k] is not None for d in dirs)}
    return pa.schema([(k, types[k]) for k in keys if k in types]), free


def _hive_type(values: Sequence[bytes | None]) -> pa.DataType:
    given = [v for v in values if v is not None]
    ints = all(_HIVE_INT.fullmatch(v) and -(1 << 63) <= int(v) < 1 << 63 for v in given)
    return pa.int64() if given and ints else pa.string()


def with_fields(schema: pa.Schema, fields: pa.Schema) -> pa.Schema:
    return pa.schema([*schema, *fields], metadata=schema.metadata)


def hive_expression(uri: str, schema: pa.Schema) -> pc.Expression:
    """A file's values of the Hive partition fields, as the filter they meet."""
    expr, values = pc.scalar(True), _ext_storage.hive_dirs(uri)
    for f in schema:
        if (v := values[f.name]) is None:
            expr &= pc.field(f.name).is_null()
        else:
            s = pa.scalar(v if pa.types.is_binary(f.type) else v.decode())
            expr &= pc.field(f.name) == s.cast(f.type)
    return expr


def _hf_feature_sig(s: pa.Schema, cols: list[str]) -> dict[str, Any] | None:
    if not (s.metadata and b"huggingface" in s.metadata):
        return None
    from datachain.lib.hf import schema_from_arrow

    feats_dict = schema_from_arrow(s).to_dict()
    return {k: feats_dict[k] for k in cols if k in feats_dict}


def _check_consistent_schemas(ds_name: str, schemas: list[pa.Schema]) -> None:
    def _sig(s: pa.Schema) -> Any:
        cols = _user_names(s)
        dc_s = get_datachain_schema(s)
        sigs = dc_s.clone_without_sys_signals().values.items() if dc_s else None
        return (
            _raw_header(s),
            [(f.name, f.type) for f in s if f.name in cols],
            sigs
            and SignalSchema({k: unwrap_optional(v)[0] for k, v in sigs}).serialize(),
            _hf_feature_sig(s, cols),
        )

    sig_0 = _sig(schemas[0])
    for s in schemas[1:]:
        if (got := _sig(s)) != sig_0:
            if sig_0[:2] == got[:2] and sig_0[3] != got[3]:
                raise DatasetPrepareError(
                    ds_name,
                    f"Inconsistent Hugging Face features across registered files: "
                    f"expected {sig_0[3]}, got {got[3]}",
                )
            a, b = (sig_0[1], got[1]) if sig_0[0] == got[0] else (sig_0[0], got[0])
            raise DatasetPrepareError(
                ds_name,
                f"Inconsistent physical columns across registered files: "
                f"expected {a}, got {b}",
            )


def resolve_registered_schema(
    ds_name: str,
    schemas: list[pa.Schema],
    null_free: set[str],
    declared: SignalSchema | None,
    col_names: list[str] | None = None,
) -> SignalSchema:
    if len({is_written_by_datachain(s) for s in schemas}) > 1:
        raise DatasetPrepareError(
            ds_name,
            "Cannot mix files written by DataChain with other files in one dataset",
        )
    is_dc = is_written_by_datachain(schemas[0])
    if not (expected := _user_names(schemas[0])):
        raise DatasetPrepareError(ds_name, "Registered files contain no user columns")
    _check_consistent_schemas(ds_name, schemas)
    norms = [] if is_dc else [_norm_col(c) for c in expected]
    if not is_dc and _bad_names(expected):
        raise DatasetPrepareError(
            ds_name, f"Column names {expected} are invalid or collide"
        )
    _check_stored_columns(ds_name, schemas[0])
    try:
        dc_0 = get_datachain_schema(schemas[0])
        merged_schema = pa.unify_schemas(schemas) if len(schemas) > 1 else schemas[0]
        inferred = SignalSchema(
            optional_unless_null_free(
                dc_0.clone_without_sys_signals().values, null_free
            )
            if dc_0 is not None
            else schema_to_output(merged_schema, norms, external=True)[0]
        )
        target = list(inferred.values) if is_dc else expected
        want = list(declared.values) if declared is not None else col_names
        if want is not None:
            if any(not k.isidentifier() or _norm_col(k) == "sys" for k in want):
                raise DatasetPrepareError(ds_name, "Signal name 'sys' is reserved")
            if not (
                want == target
                if is_dc
                else len(want) == len(target)
                and all(
                    c in (r, n) for c, r, n in zip(want, expected, norms, strict=True)
                )
            ):
                raise DatasetPrepareError(
                    ds_name,
                    f"Schema fields {want} do not match file columns {target}",
                )
        if declared is None:
            return inferred
        if b"datachain:raw_cols" not in (schemas[0].metadata or {}):
            for (f, a), p, st in zip(
                declared.values.items(),
                target,
                inferred.values.values(),
                strict=True,
            ):
                _check_output_shape(f, a, p, st, null_free)
        return declared
    except (DatasetPrepareError, DataChainParamsError):
        raise
    except (ValueError, TypeError, pa.ArrowException) as exc:
        raise DatasetPrepareError(ds_name, exc) from exc


def _field_leaves(
    fields: Iterable[pa.Field], prefix: tuple[str, ...] = ()
) -> Iterator[tuple[tuple[str, ...], int]]:
    for f in fields:
        p = (*prefix, f.name)
        if pa.types.is_struct(f.type):
            yield from _field_leaves(
                (f.type.field(i) for i in range(f.type.num_fields)), p
            )
        else:
            yield p, parquet_ranges.leaf_count(f.type)


def _non_nullable_paths(
    fields: Iterable[pa.Field], prefix: tuple[str, ...] = ()
) -> set[str]:
    """Return dot-separated field paths declared non-nullable at every level."""
    out: set[str] = set()
    for f in fields:
        if f.nullable:
            continue
        path = (*prefix, f.name)
        out.add(".".join(path))
        if pa.types.is_struct(f.type):
            out.update(
                _non_nullable_paths(
                    (f.type.field(i) for i in range(f.type.num_fields)), path
                )
            )
    return out


def _required_declared_paths(
    declared: SignalSchema,
    schemas: Sequence[pa.Schema],
) -> dict[str, set[tuple[str, ...]]]:
    """Map top-level physical column names to required (non-optional) nested
    field paths requested by ``declared`` for third-party schemas."""
    if not schemas or is_written_by_datachain(schemas[0]):
        return {}
    expected = _user_names(schemas[0])
    norms = [_norm_col(c) for c in expected]
    if len(declared.values) != len(expected):
        return {}
    col_paths: dict[str, set[tuple[str, ...]]] = {}

    def _collect(anno: Any, root: str, sub: tuple[str, ...]) -> None:
        kind = classify_field(anno)
        if not kind.is_optional:
            col_paths.setdefault(root, set()).add(sub)
        if kind.is_model:
            for fname, info in kind.inner.model_fields.items():
                _collect(info.annotation, root, (*sub, fname))

    for (sig_name, anno), raw, norm in zip(
        declared.values.items(), expected, norms, strict=True
    ):
        if sig_name not in (raw, norm):
            return {}
        _collect(anno, raw, ())
    return col_paths


_OwnerT = TypeVar("_OwnerT")


def _check_batch_nulls(
    arr: pa.Array,
    sub_paths: set[tuple[str, ...]],
    root: str,
    has_null: set[str],
) -> None:
    if () in sub_paths and arr.null_count > 0:
        has_null.add(root)
    if not pa.types.is_struct(arr.type):
        return
    base: pa.Array | None = None
    for sub in sub_paths:
        if not sub:
            continue
        if base is None:
            base = arr.drop_null() if arr.null_count else arr
        if len(base) == 0:
            return
        cur, cur_path = base, root
        for i, part in enumerate(sub):
            if (
                not pa.types.is_struct(cur.type)
                or (idx := cur.type.get_field_index(part)) < 0
            ):
                break
            cur = cur.field(idx)
            cur_path = f"{cur_path}.{part}"
            if cur.null_count > 0 and sub[: i + 1] in sub_paths:
                has_null.add(cur_path)
            if i + 1 < len(sub):
                if cur.null_count:
                    cur = cur.drop_null()
                if len(cur) == 0:
                    break


def validate_lance_null_free(
    sources: Sequence[File] | LanceTableDataset,
    schemas: Sequence[pa.Schema],
    null_free: set[str],
    declared: SignalSchema | None,
) -> set[str]:
    """Validate requested non-optional columns in third-party Lance files or a
    Lance table by scanning only the requested unverified columns."""
    if declared is None:
        return null_free
    needed: dict[str, set[tuple[str, ...]]] = {}
    requested: set[str] = set()
    for root, subs in _required_declared_paths(declared, schemas).items():
        missing = {s for s in subs if ".".join((root, *s)) not in null_free}
        if missing:
            needed[root] = missing
            requested.update(".".join((root, *s)) for s in missing)
    if not needed:
        return null_free
    cols, total = list(needed), len(requested)
    has_null: set[str] = set()
    visited = False

    def _scan_batches(batches: Iterable[pa.RecordBatch]) -> None:
        nonlocal visited
        for batch in batches:
            visited = True
            for col in cols:
                _check_batch_nulls(batch.column(col), needed[col], col, has_null)
            if len(has_null) >= total and requested <= has_null:
                break

    if isinstance(sources, LanceTableDataset):
        _scan_batches(sources._ds.scanner(columns=cols).to_batches())
    else:
        for file in sources:
            use_cache = not isinstance(file.get_fs(), LocalFileSystem)
            with safe_closing(
                LanceDataset(file, use_cache=use_cache, metadata_only=False)
            ) as ds:
                _scan_batches(ds.to_batches(columns=cols))
            if len(has_null) >= total and requested <= has_null:
                break
    return null_free | (requested - has_null) if visited else null_free


def _parquet_fragment(ds: _AnyDataset) -> ParquetFileFragment | None:
    frag = (
        next(ds.get_fragments(), None)
        if isinstance(ds, (Dataset, _StructParquetDataset))
        else None
    )
    return frag if isinstance(frag, ParquetFileFragment) else None


def _parquet_null_free_owners(
    md: "pq.FileMetaData", owners: Sequence[_OwnerT]
) -> set[_OwnerT]:
    if len(owners) != md.num_columns:
        return set()
    return set(owners) - {
        owners[j]
        for i in range(md.num_row_groups)
        for j in range(md.num_columns)
        if not _no_nulls(md.row_group(i).column(j).statistics)
    }


def _path_prefixes(paths: Iterable[tuple[str, ...]]) -> set[str]:
    return {".".join(p[:k]) for p in paths for k in range(1, len(p) + 1)}


def _third_party_null_free(ds: _AnyDataset) -> set[str]:
    owners = [p for p, n in _field_leaves(ds.schema) for _ in range(n)]
    if (frag := _parquet_fragment(ds)) is not None:
        md = frag.metadata
        free = _parquet_null_free_owners(md, owners) if md.num_row_groups else owners
        return _path_prefixes(free)
    if (isinstance(ds, LanceDataset) and ds.num_rows == 0) or (
        isinstance(ds, LanceTableDataset) and ds._ds.count_rows() == 0
    ):
        return _path_prefixes(owners)
    return _non_nullable_paths(ds.schema)


def null_free_columns(ds: _AnyDataset) -> set[str]:
    """Return the signals and columns of a file written by DataChain that hold no
    nulls: from version 2, those its SignalSchema doesn't mark optional, else the
    top-level columns that footer statistics show hold none in any leaf. A list's
    leaf statistics also count empty lists, so they don't tell."""
    if isinstance(ds, LanceTableDataset) and not ds.at_written_version():
        # Another writer may have added nulls to a later version.
        return set()
    signal_schema = get_datachain_schema(ds.schema)
    if signal_schema is None:
        return _third_party_null_free(ds)
    if format_version(ds.schema) in (2, 3):
        return {
            ".".join(path)
            for path, anno, _, _ in signal_schema.get_flat_tree(include_sentinels=True)
            if not unwrap_optional(anno)[1]
        }
    if (fragment := _parquet_fragment(ds)) is None:
        return set()
    fields = (
        ds.schema if isinstance(ds, _StructParquetDataset) else fragment.physical_schema
    )
    owners = [f.name for f in fields for _ in range(parquet_ranges.leaf_count(f.type))]
    lists = {f.name for f in fields if _is_list(f.type)}
    return _parquet_null_free_owners(fragment.metadata, owners) - lists


def _no_nulls(stats: "pq.Statistics | None") -> bool:
    return stats is not None and stats.has_null_count and stats.null_count == 0


def _is_list(col_type: pa.DataType) -> bool:
    return (
        pa.types.is_list(col_type)
        or pa.types.is_large_list(col_type)
        or pa.types.is_fixed_size_list(col_type)
    )


_INT_BOUNDS: dict[pa.DataType, tuple[int, int]] = {
    pa.int8(): (-(1 << 7), (1 << 7) - 1),
    pa.int16(): (-(1 << 15), (1 << 15) - 1),
    pa.int32(): (-(1 << 31), (1 << 31) - 1),
    pa.int64(): (-(1 << 63), (1 << 63) - 1),
    pa.uint8(): (0, (1 << 8) - 1),
    pa.uint16(): (0, (1 << 16) - 1),
    pa.uint32(): (0, (1 << 32) - 1),
    pa.uint64(): (0, (1 << 64) - 1),
}
_SIGNED_INTS: tuple[pa.DataType, ...] = (
    pa.int8(),
    pa.int16(),
    pa.int32(),
    pa.int64(),
)
_UNSIGNED_INTS: tuple[pa.DataType, ...] = (
    pa.uint8(),
    pa.uint16(),
    pa.uint32(),
    pa.uint64(),
)
# (float_type, bit_width, max_exact_int_bit_width)
_FLOAT_TYPES: tuple[tuple[pa.DataType, int, int], ...] = (
    (pa.float16(), 16, 8),
    (pa.float32(), 32, 16),
    (pa.float64(), 64, 32),
)


def _validate_type_no_duplicate_fields(col_type: pa.DataType, path: str) -> None:
    if pa.types.is_struct(col_type):
        seen: set[str] = set()
        for child in col_type:
            child_path = f"{path}.{child.name}"
            if child.name in seen:
                raise pa.ArrowInvalid(
                    f"Can't unify schema with duplicate nested field names: "
                    f"{child_path!r}"
                )
            seen.add(child.name)
            _validate_type_no_duplicate_fields(child.type, child_path)
    elif (
        pa.types.is_list(col_type)
        or pa.types.is_large_list(col_type)
        or pa.types.is_fixed_size_list(col_type)
    ):
        _validate_type_no_duplicate_fields(col_type.value_type, f"{path}[]")
    elif pa.types.is_map(col_type):
        _validate_type_no_duplicate_fields(col_type.key_type, f"{path}.key")
        _validate_type_no_duplicate_fields(col_type.item_type, f"{path}.value")
    elif pa.types.is_dictionary(col_type):
        _validate_type_no_duplicate_fields(col_type.value_type, path)


def _validate_no_duplicate_fields(schema: pa.Schema) -> None:
    seen: set[str] = set()
    for field in schema:
        if field.name in seen:
            raise pa.ArrowInvalid(
                f"Can't unify schema with duplicate field names: {field.name!r}"
            )
        seen.add(field.name)
        _validate_type_no_duplicate_fields(field.type, field.name)


def _reconcile_numeric_types(types: Sequence[pa.DataType]) -> pa.DataType | None:
    """Compute a deterministic, order-independent lossless numeric supertype."""
    if all(t in _INT_BOUNDS for t in types):
        min_v = min(_INT_BOUNDS[t][0] for t in types)
        max_v = max(_INT_BOUNDS[t][1] for t in types)
        if min_v >= 0:
            for u in _UNSIGNED_INTS:
                if _INT_BOUNDS[u][1] >= max_v:
                    return u
            return None
        for s in _SIGNED_INTS:
            lo, hi = _INT_BOUNDS[s]
            if lo <= min_v and hi >= max_v:
                return s
        return None
    max_float_bits = max(t.bit_width for t in types if pa.types.is_floating(t))
    max_int_bits = max(
        (t.bit_width for t in types if pa.types.is_integer(t)), default=0
    )
    for ftype, f_bits, max_exact_int_bits in _FLOAT_TYPES:
        if f_bits >= max_float_bits and max_exact_int_bits >= max_int_bits:
            return ftype
    return None


def _reconcile_struct_types(structs: Sequence[pa.DataType]) -> pa.DataType | None:
    children_by_name: dict[str, list[pa.Field]] = {}
    for st in structs:
        for child in st:
            children_by_name.setdefault(child.name, []).append(child)
    num_structs = len(structs)
    reconciled_children: list[pa.Field] = []
    for child_fields in children_by_name.values():
        rec = _reconcile_field(
            child_fields, absent_in_some=len(child_fields) < num_structs
        )
        if rec is None:
            return None
        reconciled_children.append(rec)
    return pa.struct(reconciled_children)


def _reconcile_type(types: Sequence[pa.DataType]) -> pa.DataType | None:  # noqa: PLR0911
    """Recursively compute a deterministic, lossless reconciled Arrow type."""
    non_null = [t for t in types if not pa.types.is_null(t)]
    if not non_null:
        return pa.null()
    if all(pa.types.is_integer(t) or pa.types.is_floating(t) for t in non_null):
        return _reconcile_numeric_types(non_null)
    if all(pa.types.is_list(t) for t in non_null):
        elem = _reconcile_field([t.value_field for t in non_null], absent_in_some=False)
        return pa.list_(elem) if elem is not None else None
    if all(pa.types.is_large_list(t) for t in non_null):
        elem = _reconcile_field([t.value_field for t in non_null], absent_in_some=False)
        return pa.large_list(elem) if elem is not None else None
    if all(pa.types.is_fixed_size_list(t) for t in non_null):
        size = non_null[0].list_size
        if any(t.list_size != size for t in non_null[1:]):
            return None
        elem = _reconcile_field([t.value_field for t in non_null], absent_in_some=False)
        return pa.list_(elem, size) if elem is not None else None
    if all(pa.types.is_map(t) for t in non_null):
        key = _reconcile_field([t.key_field for t in non_null], absent_in_some=False)
        item = _reconcile_field([t.item_field for t in non_null], absent_in_some=False)
        if key is None or item is None:
            return None
        keys_sorted = all(t.keys_sorted for t in non_null)
        return pa.map_(key.type, item, keys_sorted=keys_sorted)
    if all(pa.types.is_struct(t) for t in non_null):
        return _reconcile_struct_types(non_null)
    if all(t == non_null[0] for t in non_null[1:]):
        return non_null[0]
    try:
        return (
            pa.unify_schemas([pa.schema([pa.field("v", t)]) for t in non_null])
            .field(0)
            .type
        )
    except (pa.ArrowTypeError, pa.ArrowInvalid):
        return None


def _reconcile_field(
    fields: Sequence[pa.Field], *, absent_in_some: bool
) -> pa.Field | None:
    rec_type = _reconcile_type([f.type for f in fields])
    if rec_type is None:
        return None
    nullable = absent_in_some or any(
        f.nullable or pa.types.is_null(f.type) for f in fields
    )
    return pa.field(
        fields[0].name,
        rec_type,
        nullable=nullable,
        metadata=fields[0].metadata,
    )


def _provisional_field(fields: Sequence[pa.Field], *, nullable: bool) -> pa.Field:
    """Choose a representable provisional field for an incompatible column."""
    is_nullable = nullable or any(f.nullable for f in fields)
    for field in fields:
        try:
            arrow_type_mapper(field.type, field.name)
        except TypeError:
            continue
        return field.with_nullable(is_nullable)
    return pa.field(
        fields[0].name,
        pa.string(),
        nullable=True,
        metadata=fields[0].metadata,
    )


def _reconcile_schemas(
    schemas: Sequence[pa.Schema],
) -> tuple[pa.Schema, tuple[SchemaConflict, ...]]:
    """Unify schemas across files, widening compatible numeric types and
    recording genuinely incompatible columns as deferred conflicts."""
    for schema in schemas:
        _validate_no_duplicate_fields(schema)

    schema_metadata = schemas[0].metadata if schemas else None
    is_special = bool(
        schemas
        and (
            (schema_metadata and b"huggingface" in schema_metadata)
            or is_written_by_datachain(schemas[0])
        )
    )

    fields_by_name: dict[str, list[pa.Field]] = {}
    for schema in schemas:
        for field in schema:
            fields_by_name.setdefault(field.name, []).append(field)

    num_schemas = len(schemas)
    resolved: list[pa.Field] = []
    conflicts: list[SchemaConflict] = []

    for name, fields in fields_by_name.items():
        absent_in_some = len(fields) < num_schemas
        reconciled = _reconcile_field(fields, absent_in_some=absent_in_some)
        if reconciled is not None:
            if not is_special:
                try:
                    arrow_type_mapper(reconciled.type, name)
                except TypeError as err:
                    distinct_types = tuple(dict.fromkeys(str(f.type) for f in fields))
                    conflicts.append(
                        SchemaConflict(
                            column=name, types=distinct_types, reason=str(err)
                        )
                    )
                    resolved.append(_provisional_field(fields, nullable=absent_in_some))
                    continue
            resolved.append(reconciled)
            continue

        distinct_types = tuple(dict.fromkeys(str(f.type) for f in fields))
        conflicts.append(
            SchemaConflict(
                column=name,
                types=distinct_types,
                reason=f"Incompatible types: {' vs '.join(distinct_types)}",
            )
        )
        resolved.append(_provisional_field(fields, nullable=absent_in_some))

    return pa.schema(resolved, metadata=schema_metadata), tuple(conflicts)


def infer_output(
    schemas: list[pa.Schema],
    null_free: set[str],
    col_names: Sequence[str] | None,
    replace_source: bool,
) -> tuple[pa.Schema, dict[str, type], list[str] | None, tuple[SchemaConflict, ...]]:
    """Return the schema to read the files with, the output types, for files
    written by DataChain the signal each output field reads (None when the fields
    take the columns read, in order), and any deferred physical schema conflicts.

    With `col_names`, files written by DataChain can't be mixed with other files.
    A signal keeps its declared type only where it, or its column, is in
    `null_free`, else it reads as optional.
    """
    kinds = {is_written_by_datachain(s) for s in schemas}
    if col_names and len(kinds) > 1:
        raise ValueError(_MIXED_FILES)
    signal_schema = get_datachain_schema(schemas[0])
    if not signal_schema:
        schema, conflicts = _reconcile_schemas(schemas)
        return schema, schema_to_output(schema, col_names)[0], None, conflicts
    values = optional_unless_null_free(signal_schema.values, null_free)
    signals = _top_level_signals(SignalSchema(values), replace_source)
    # Rows read get fresh ids, and keep a stored sys.rand.
    sys_signal: dict[str, Any] = (
        {"sys": SysRand} if any(_SYS_RAND in s.names for s in schemas) else {}
    )
    schema, conflicts = _unify_datachain_schemas(schemas)
    if col_names:
        _check_fields_fit(len(col_names), len(signals))
        names = list(normalize_col_names(col_names))
        out = dict(zip(names, signals.values(), strict=True))
        read = list(signals)
        if sys_signal and "sys" not in out:
            out = {**sys_signal, **out}
            read = ["sys", *read]
        return schema, out, read, conflicts
    return schema, {**sys_signal, **signals}, None, conflicts


def read_columns(
    chain: "DataChain",
    model: type["BaseModel"],
    replace_source: bool,
    schema: pa.Schema | None = None,
    **kwargs,
) -> tuple[list[str], pa.Schema | None, pa.Schema | None]:
    """Return the columns the output fields read, in order, and for files written
    by DataChain, the schema to read them with (None for other files), plus the
    first file's schema for other files (None for DataChain files).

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
        signals = _top_level_signals(signal_schema, replace_source)
        _check_fields_fit(fields, len(signals))
        for (field, info), (path, stored) in zip(
            model.model_fields.items(), signals.items(), strict=True
        ):
            _check_output_shape(field, info.annotation, path, stored)
        return list(signals), decode_struct_schema(schema, dc_read=True), None

    if len(schema) > fields and fragments is not None:
        physical = next(fragments).physical_schema
        extra = set(schema.names) - set(physical.names)
        index = (schema.pandas_metadata or {}).get("index_columns", [])
        extra |= {c for c in index if isinstance(c, str)}
        if set(schema.names[fields:]) <= extra:
            schema = pa.schema(list(schema)[:fields])
    _check_fields_fit(fields, len(schema))
    return schema.names, None, schema


def _check_fields_fit(fields: int, read: int) -> None:
    if fields != read:
        raise ValueError(
            f"output has {fields} fields but {read} columns are read. "
            "output maps every column in order; use .select(...) to pick columns "
            "(and .mutate(...=func.cast(...)) to cast one)."
        )


def _top_level_signals(
    signal_schema: SignalSchema, replace_source: bool
) -> dict[str, "DataType"]:
    """Return the top-level user signals of files written by DataChain.

    Internal `sys` is excluded. With `replace_source`, a stored `source` from
    an earlier read is left out, as the reader adds its own.
    """
    return {
        name: anno
        for name, anno in signal_schema.values.items()
        if name != "sys" and not (replace_source and _is_read_source(name, anno))
    }


def _is_read_source(name: str, anno: Any) -> bool:
    """Whether a stored signal is the `source` an earlier tabular read added."""
    return name == "source" and unwrap_optional(anno)[0] is ArrowRow


def _types_match(a: Any, b: Any) -> bool:
    a, b = unwrap_optional(a)[0], unwrap_optional(b)[0]
    oa, ob = getattr(a, "__origin__", None), getattr(b, "__origin__", None)
    if a == b or (a in (list, dict) and ob is a):
        return True
    if (ma := ModelStore.to_pydantic(a)) is not None and (
        mb := ModelStore.to_pydantic(b)
    ) is not None:
        return list(ma.model_fields) == list(mb.model_fields) and all(
            _types_match(fa.annotation, fb.annotation)
            for fa, fb in zip(
                ma.model_fields.values(), mb.model_fields.values(), strict=True
            )
        )
    if oa is not None and oa is ob:
        ga, gb = getattr(a, "__args__", ()), getattr(b, "__args__", ())
        return len(ga) == len(gb) and all(
            _types_match(x, y) for x, y in zip(ga, gb, strict=True)
        )
    return False


def _check_output_shape(
    field: str,
    anno: Any,
    path: str,
    stored: Any,
    null_free: Collection[str] | None = None,
) -> None:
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
            if null_free is not None:
                if path not in null_free and not output_kind.is_optional:
                    raise ValueError(
                        f"output field {field} must be optional, as {path} can be None "
                        "(use Optional)"
                    )
                if not _types_match(output_kind.inner, stored_kind.inner):
                    raise ValueError(f"Field {field!r} type {anno} != {stored}")
            return
    if (
        path not in null_free if null_free is not None else stored_kind.is_optional
    ) and not output_kind.is_optional:
        raise ValueError(
            f"output field {field} must be optional, as {path} can be None"
            + (" (use Optional)" if null_free is not None else "")
        )
    # A union reads its own tag, so it may be optional where the signal isn't.
    if (
        null_free is None
        and output_kind.is_model
        and output_kind.is_optional
        and not stored_kind.is_optional
    ):
        raise ValueError(
            f"output field {field} can't be optional, as {path} is never None"
        )
    if output_layout and stored_layout and not output_kind.is_model:
        for arm, stored_arm in zip(output_layout.arms, stored_layout.arms, strict=True):
            name = arm_selector(arm)
            _check_output_shape(
                f"{field}.{name}", arm, f"{path}.{name}", stored_arm, null_free
            )
        return
    fields = stored_kind.inner.model_fields
    if null_free is not None and list(output_kind.inner.model_fields) != list(fields):
        raise ValueError(f"output field {field} fields do not match {path}")
    for name, info in output_kind.inner.model_fields.items():
        if name in fields:
            _check_output_shape(
                f"{field}.{name}",
                info.annotation,
                f"{path}.{name}",
                fields[name].annotation,
                null_free,
            )


def _union_arms(layout: "UnionLayout | None") -> str | None:
    """Return the arms of a tagged union, which name its columns, else None."""
    return None if layout is None else ", ".join(map(arm_selector, layout.arms))


def _datachain_col_annotations(schema: pa.Schema) -> dict[str, Any]:
    """Map each physical column name of a DataChain schema to its logical
    annotation from the saved SignalSchema."""
    signal_schema = get_datachain_schema(schema)
    if signal_schema is None:
        return {}
    return {
        ".".join(path): anno
        for path, anno, has_subtree, _ in signal_schema.get_flat_tree(
            include_sentinels=True
        )
        if not has_subtree
    }


def _unify_datachain_schemas(
    schemas: list[pa.Schema],
) -> tuple[pa.Schema, tuple[SchemaConflict, ...]]:
    """Unify the schemas of files written by DataChain. A column that one file
    stores as JSON text unifies as JSON only when all files declare compatible
    logical annotations for that column; genuine logical type mismatches are
    recorded as deferred conflicts."""
    schemas = [decode_struct_schema(s, dc_read=True) for s in schemas]
    json_cols = {f.name for s in schemas for f in s if isinstance(f.type, pa.JsonType)}
    safe_json_cols: set[str] = set()
    logical_conflicts: dict[str, SchemaConflict] = {}
    if json_cols:
        per_schema_annos = [_datachain_col_annotations(s) for s in schemas]
        for col in json_cols:
            annos = [a[col] for a in per_schema_annos if col in a]
            unannotated_types = [
                s.field(col).type
                for s, a in zip(schemas, per_schema_annos, strict=True)
                if col not in a and s.get_field_index(col) >= 0
            ]
            annos_compatible = bool(annos) and all(
                _types_match(annos[0], a) for a in annos[1:]
            )
            unannotated_ok = all(
                isinstance(t, pa.JsonType)
                or pa.types.is_list(t)
                or pa.types.is_large_list(t)
                or pa.types.is_null(t)
                for t in unannotated_types
            )
            if annos_compatible and unannotated_ok:
                safe_json_cols.add(col)
            elif len(annos) > 1 and not annos_compatible:
                distinct = tuple(dict.fromkeys(str(a) for a in annos))
                logical_conflicts[col] = SchemaConflict(
                    column=col,
                    types=distinct,
                    reason=f"Incompatible types: {' vs '.join(distinct)}",
                )

    schema, conflicts = _reconcile_schemas(
        [
            pa.schema(
                [f.with_type(pa.json_()) if f.name in safe_json_cols else f for f in s],
                metadata=s.metadata,
            )
            for s in schemas
        ]
    )
    existing = {c.column for c in conflicts}
    extra = tuple(c for col, c in logical_conflicts.items() if col not in existing)
    return schema, (*conflicts, *extra)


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
    schema: pa.Schema,
    col_names: Sequence[str] | None = None,
    *,
    external: bool = False,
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

    hf_schema = _get_hf_schema(schema, external=external)
    if hf_schema:
        return {
            col: t | None if external and f.nullable else t  # type: ignore[operator, misc]
            for t, col, f in zip(hf_schema[1].values(), col_names, schema, strict=False)
        }, list(normalized_col_dict.values())

    output = {}
    for field, column in zip(schema, col_names, strict=False):
        output[column] = _arrow_field_type_mapper(field, column, external=external)

    return output, list(normalized_col_dict.values())


def arrow_type_mapper(  # noqa: PLR0911
    col_type: pa.DataType, column: str = "", *, external: bool = False
) -> type:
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
            col_type.value_field,
            column,
            nullable_scalars_only=True,
            external=external,
        )
        return list[item_type]  # type: ignore[return-value, valid-type]
    if pa.types.is_struct(col_type):
        type_dict = {}
        for field in col_type:
            type_dict[field.name] = _arrow_field_type_mapper(
                field, field.name, external=external
            )
        model = dict_to_data_model(
            f"ArrowDataModel_{column}", type_dict, optional=not external
        )
        DataModel.register(model)
        return model
    if pa.types.is_map(col_type):
        # JSON storage keeps these values, and the dict type restores the keys.
        if _is_scalar_type(col_type.key_type) and _is_scalar_type(col_type.item_type):
            key_type = arrow_type_mapper(col_type.key_type, column, external=external)
            item_type = _arrow_field_type_mapper(
                col_type.item_field, column, external=external
            )
            return dict[key_type, item_type]  # type: ignore[return-value, valid-type]
        return dict
    if isinstance(col_type, pa.lib.DictionaryType):
        return arrow_type_mapper(col_type.value_type, external=external)  # type: ignore[return-value]
    if pa.types.is_null(col_type):
        return str  # use strings for null columns
    raise TypeError(f"{col_type!r} datatypes not supported, column: {column}")


def _arrow_field_type_mapper(
    field: pa.Field,
    column: str = "",
    *,
    nullable_scalars_only: bool = False,
    external: bool = False,
) -> type:
    dtype = arrow_type_mapper(field.type, column, external=external)
    if not field.nullable:
        return dtype
    if nullable_scalars_only and dtype not in NULLABLE_SCALARS:
        # https://github.com/datachain-ai/datachain/issues/1873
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
    *,
    external: bool = False,
) -> tuple["Features", dict[str, "DataType"]] | None:
    if schema.metadata and b"huggingface" in schema.metadata:
        from datachain.lib.hf import get_output_schema, schema_from_arrow

        features = schema_from_arrow(schema)
        out = get_output_schema(features, schema=schema, external=external)[0]
        return features, out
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
