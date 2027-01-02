"""Write CSV files with Arrow, encoding nested cells as JSON and bytes as base64."""

import base64
import csv
import os
import re
import types
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from functools import lru_cache, reduce
from typing import TYPE_CHECKING, Any, Union, get_origin

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
from pyarrow.dataset import CsvFileFormat, Dataset, FileSystemDataset, dataset
from pyarrow.fs import FileSystem, FSSpecHandler, PyFileSystem
from pydantic import ConfigDict, TypeAdapter

from datachain import json
from datachain.client.publish import staged_file, write_target
from datachain.data_storage.codec import to_json_text
from datachain.lib.arrow_format import (
    CSV_FORMAT_VERSION,
    check_format_version,
    col_name_map,
    has_struct,
    parquet_metadata,
    parquet_schema,
    to_arrow,
)
from datachain.lib.data_model import (
    annotation_parts,
    is_mapping_annotation,
    is_sequence_annotation,
    unwrap_optional,
)
from datachain.lib.file import File
from datachain.lib.model_store import ModelStore
from datachain.lib.signal_schema import SignalSchema
from datachain.utils import safe_closing

if TYPE_CHECKING:
    from datachain.lib.dc.datachain import DataChain
    from datachain.lib.external import ExternalDatasetWrite

_BYTES = (bytes, bytearray, memoryview)
_CFG = ConfigDict(val_json_bytes="base64", ser_json_bytes="base64", strict=True)


@lru_cache(maxsize=256)
def _adapter(tp: Any) -> TypeAdapter:
    return TypeAdapter(tp, config=None if ModelStore.is_pydantic(tp) else _CFG)


def is_json_csv_leaf(anno: Any) -> bool:
    t = unwrap_optional(anno)[0]
    if (orig := get_origin(t) or t) in (Union, types.UnionType):
        return any(is_json_csv_leaf(a) for a in annotation_parts(t))
    return (
        orig in (dict, list, tuple)
        or is_mapping_annotation(t)
        or is_sequence_annotation(t)
        or ModelStore.is_pydantic(t)
    )


def _elem(p: Any, i: int) -> Any:
    return p[min(i, len(p) - 1)] if p else None


def _normalize(val: Any, anno: Any = None, b_fmt: str = "utf8") -> Any:
    if val is None:
        return None
    inner, _ = unwrap_optional(anno)
    arms = (
        annotation_parts(inner)
        if (get_origin(inner) or inner) in (Union, types.UnionType)
        else (inner,)
    )
    if isinstance(val, _BYTES) or (
        isinstance(val, str) and str not in arms and bytes in arms
    ):
        if isinstance(val, str):
            if b_fmt == "base64":
                raw = base64.urlsafe_b64decode(val)
            elif b_fmt == "hex":
                raw = bytes.fromhex(val)
            else:
                raw = val.encode("utf-8")
        else:
            raw = bytes(val)
        return base64.b64encode(raw).decode("ascii")
    if isinstance(val, datetime) or (
        isinstance(val, str) and str not in arms and datetime in arms
    ):
        return val.strip('"') if isinstance(val, str) else json._format_datetime(val)
    if ModelStore.is_pydantic(type(val)):
        inner, arms, val = type(val), (type(val),), dict(val)
    if isinstance(val, dict):
        models = [m for a in arms if (m := ModelStore.to_pydantic(a))]
        m = next(
            (m for m in models if val.keys() <= m.model_fields.keys()),
            models[0] if models else None,
        )
        if m is not None and (cfg := getattr(m, "model_config", None)):
            b_fmt = cfg.get("ser_json_bytes", b_fmt)
        f = m.model_fields if m else {}
        d_arm = next((a for a in arms if a is dict or is_mapping_annotation(a)), inner)
        k_a, v_a = p if len(p := annotation_parts(d_arm)) == 2 else (None, None)
        return {
            _normalize(k, k_a, b_fmt): _normalize(
                v, f[k].annotation if k in f else v_a, b_fmt
            )
            for k, v in val.items()
        }
    if isinstance(val, (list, tuple)):
        s_arm = next(
            (a for a in arms if a in (list, tuple) or is_sequence_annotation(a)), inner
        )
        p = annotation_parts(s_arm)
        items = [_normalize(v, _elem(p, i), b_fmt) for i, v in enumerate(val)]
        is_t = isinstance(val, tuple) or (get_origin(s_arm) or s_arm) is tuple
        return tuple(items) if is_t else items
    return val


def encode_csv_cell(value: Any, anno: Any = None) -> Any:
    if value is not None and (is_json_csv_leaf(anno) or is_json_csv_leaf(type(value))):
        if isinstance(value, str):
            with suppress(ValueError):
                value = json.loads(value)
        return None if (res := _normalize(value, anno)) is None else to_json_text(res)
    if unwrap_optional(anno)[0] is bytes or isinstance(value, _BYTES):
        return _normalize(value, bytes)
    return value


def decode_csv_cell(value: str, anno: Any = None, *, for_json: bool = False) -> Any:
    if (inner := unwrap_optional(anno)[0]) is bytes:
        return base64.b64decode(value.encode("ascii"), validate=True)
    if inner is datetime:
        dt = datetime.fromisoformat(value)
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    if for_json or is_json_csv_leaf(inner):
        res = _adapter(inner).validate_json(value)
        return (
            (None if res is None else to_json_text(_normalize(res, inner)))
            if for_json
            else res
        )
    return value


CSV_DELIMITERS = {"csv": ",", "tsv": "\t"}
_CSV_QUOTING = {
    csv.QUOTE_MINIMAL: "needed",
    csv.QUOTE_ALL: "all_valid",
    csv.QUOTE_NONE: "none",
}


def leaf_annos(
    signal_schema: SignalSchema, err_cls: type[Exception] | None = ValueError
) -> dict[str, Any]:
    tree = signal_schema.get_flat_tree(include_sentinels=True)
    annos = {".".join(p): a for p, a, sub, _ in tree if not sub}
    if err_cls is not None:
        for col, a in annos.items():
            if is_json_csv_leaf(a) and SignalSchema._annotation_contains_type(a, bytes):
                raise err_cls(
                    f"CSV/TSV does not support bytes nested inside JSON column {col!r}"
                )
    return annos


def parse_csv_options(
    fmt: str,
    opts: Any,
    allow_ver: bool = True,
    is_save: bool = False,
    err_cls: type[Exception] = ValueError,
    schema: SignalSchema | None = None,
) -> tuple[str, bool, bool, dict[str, Any]]:
    if fmt not in CSV_DELIMITERS:
        if opts:
            raise err_cls("delimiter and header options require CSV/TSV format")
        return "", True, False, {}
    ver_k = ("datachain_format_version",) if allow_ver else ()
    if not isinstance(opts, dict) or set(opts) - {"delimiter", "header", *ver_k}:
        raise err_cls("Invalid CSV/TSV options")
    d = opts.get("delimiter")
    h, v = opts.get("header", True), opts.get("datachain_format_version")
    if d is not None and (
        not isinstance(d, str) or len(d) != 1 or not d.isascii() or d in "\r\n\x00"
    ):
        raise err_cls("delimiter must be a 1-character ASCII string")
    if not isinstance(h, bool):
        raise err_cls("header must be a boolean")
    if v is not None and (type(v) is not int or v != CSV_FORMAT_VERSION):
        raise err_cls(f"Unsupported CSV format version: {v!r}")
    if schema is not None:
        leaf_annos(schema, err_cls)
    delim = d or CSV_DELIMITERS[fmt]
    st = {
        **({"datachain_format_version": CSV_FORMAT_VERSION} if is_save else {}),
        **({"delimiter": delim} if delim != CSV_DELIMITERS[fmt] else {}),
        **({"header": False} if not h else {}),
    }
    return delim, h, v == CSV_FORMAT_VERSION, ({"options": st} if st else {})


def csv_dataset_kwargs(
    fmt: str,
    options: dict[str, Any] | None = None,
    *,
    signal_schema: SignalSchema | None = None,
    column_names: list[str] | None = None,
) -> dict[str, Any]:
    if fmt not in CSV_DELIMITERS:
        return {"format": fmt}
    csv_opts: dict[str, Any] = {
        **(options or {}),
        "format": fmt,
        "signal_schema": signal_schema,
    }
    if column_names is not None:
        csv_opts["column_names"] = column_names
    return {"format": fmt, "csv_options": csv_opts}


def csv_write_options(
    delimiter: str | None, kwargs: dict[str, Any]
) -> pacsv.WriteOptions:
    delimiter = parse_csv_options("csv", {"delimiter": delimiter})[0]
    eol = kwargs.pop("lineterminator", "\n")
    q = kwargs.pop("quoting", csv.QUOTE_MINIMAL)
    if not isinstance(eol, str) or not eol:
        raise ValueError(f"Unsupported CSV option: lineterminator={eol!r}")
    if isinstance(q, bool) or q not in _CSV_QUOTING:
        raise ValueError(f"Unsupported CSV option: quoting={q!r}")
    if kwargs:
        raise ValueError(f"Unsupported CSV option: {next(iter(kwargs))!r}")
    options = pacsv.WriteOptions(delimiter=delimiter, quoting_style=_CSV_QUOTING[q])
    if hasattr(options, "eol"):
        options.eol = eol
    elif eol != "\n":
        raise ValueError(f"Unsupported CSV option: lineterminator={eol!r}")
    return options


def csv_col(v: list[Any], t: pa.DataType, tf: pa.DataType, a: Any) -> pa.Array:
    if isinstance(t, pa.JsonType) or (a is not None and is_json_csv_leaf(a)):
        return pa.array(
            [
                None
                if x is None or (r := encode_csv_cell(x, a)) is None
                else (r if isinstance(r, str) else to_json_text(r))
                for x in v
            ],
            tf,
        )
    arr = to_arrow(v, t)
    if t == tf:
        return arr
    return pa.array(
        [None if x is None else str(encode_csv_cell(x, a)) for x in arr.to_pylist()],
        tf,
    )


def _decode_csv_column(
    col: pa.Array,
    target_type: pa.DataType,
    anno: Any = None,
    required: bool = False,
    fill_empty: bool = False,
    err_ctx: str = "",
) -> pa.Array:
    try:
        is_text = pa.types.is_string(target_type) or pa.types.is_binary(target_type)
        if not is_text and pa.types.is_string(col.type):
            col = pc.if_else(pc.equal(col, ""), pa.scalar(None, col.type), col)
        elif fill_empty and required and is_text and col.null_count:
            col = pc.fill_null(col, "")
        if required and col.null_count:
            raise ValueError("Null value in required column")
        if pa.types.is_string(target_type) or col.type == target_type:
            return col
        if anno is None or target_type in (pa.int64(), pa.float64(), pa.bool_()):
            return col.cast(target_type)
        for_json = isinstance(target_type, pa.JsonType)
        vals = [
            None if v is None else decode_csv_cell(v, anno, for_json=for_json)
            for v in col.to_pylist()
        ]
        return (
            to_arrow(vals, target_type)
            if has_struct(target_type)
            else pa.array(vals, target_type)
        )
    except (ValueError, TypeError, pa.ArrowException) as exc:
        raise ValueError(f"Invalid CSV in {err_ctx}: {exc}") from exc


# Rows are inferred from and read in blocks of this size; no record may exceed it.
CSV_BLOCK_SIZE = 16 << 20


def check_record_sizes(table: pa.Table) -> None:
    """Raise if the header or a row may encode to more than `CSV_BLOCK_SIZE` bytes."""
    strs = [c.cast(pa.large_string()) for c in table.columns if c.type == pa.string()]
    lens = [
        pc.fill_null(pc.add(pc.binary_length(c), pc.count_substring(c, '"')), 0)
        for c in strs
    ]
    longest = pc.max(reduce(pc.add, lens)).as_py() if lens and table.num_rows else 0
    header = sum(2 * len(n.encode()) for n in table.column_names)
    if max(longest, header) + 64 * table.num_columns > CSV_BLOCK_SIZE:
        raise ValueError(f"A CSV record exceeds {CSV_BLOCK_SIZE >> 20} MiB")


@contextmanager
def _record_fits(path: str) -> Iterator[None]:
    try:
        yield
    except pa.ArrowInvalid as exc:
        if "straddling object" not in str(exc):
            raise
        mib = CSV_BLOCK_SIZE >> 20
        raise ValueError(f"A CSV record in {path!r} exceeds {mib} MiB") from exc


def _csv_prefix(file: File, fs: Any, delimiter: str, records: int) -> pa.Buffer:
    # Keep complete records from the first inference block, including quoted
    # newlines. Extend it only when the requested rows span blocks.
    sep = re.escape(delimiter.encode())
    quoted = rb'"(?:[^"]++|"")*+"'
    field = rb"(?:" + quoted + rb'|(?!"))[^' + sep + rb"\r\n]*+"
    record = re.compile(field + rb"(?:" + sep + field + rb")*+(?:\r\n?|\n)")
    data = bytearray()
    start = count = 0
    arrow_fs = fs if isinstance(fs, FileSystem) else PyFileSystem(FSSpecHandler(fs))
    with arrow_fs.open_input_stream(file.get_fs_path()) as stream:
        size = None if isinstance(stream, pa.CompressedInputStream) else file.size
        while block := stream.read(CSV_BLOCK_SIZE):
            data.extend(block)
            if len(block) < CSV_BLOCK_SIZE or len(data) == size:
                break
            if start == 0 and data.startswith(b"\xef\xbb\xbf"):
                start = 3
            end = len(data) - int(data.endswith(b"\r"))
            while match := record.match(data, start, end):
                start = match.end()
                count += 1
            if count >= records:
                return pa.py_buffer(data).slice(0, start)
            if len(data) - start >= 2 * CSV_BLOCK_SIZE:
                raise ValueError(
                    f"A CSV record in {file.path!r} exceeds {CSV_BLOCK_SIZE >> 20} MiB"
                )
    return pa.py_buffer(data)


class CsvDataset:
    def __init__(
        self,
        file: File,
        csv_options: dict[str, Any],
        *,
        fs: Any,
        nrows: int | None = None,
    ):
        self._path, opts = file.path, dict(csv_options)
        fs_path = file.get_fs_path()
        fmt, user_schema = opts.pop("format", "csv"), opts.pop("signal_schema", None)
        col_names: list[str] | None = opts.pop("column_names", None)
        if type(ver := opts.get("datachain_format_version")) is int:
            check_format_version(file.path, ver, CSV_FORMAT_VERSION)
        delim, header, is_dc, _ = parse_csv_options(fmt, opts)
        sample = (
            _csv_prefix(file, fs, delim, int(header) + nrows)
            if nrows is not None
            else None
        )
        self._is_dc = is_dc
        self._nrows = nrows
        pq_u = parquet_schema(user_schema) if user_schema is not None else None
        if not header and col_names is None and pq_u is not None:
            col_names = pq_u.names
        p_opts = pacsv.ParseOptions(
            delimiter=delim, newlines_in_values=True, ignore_empty_lines=False
        )
        r_opts = pacsv.ReadOptions(
            column_names=None if header else col_names, block_size=CSV_BLOCK_SIZE
        )
        sys_t = {"sys.id": pa.int64(), "sys.rand": pa.int64()} if is_dc else {}
        ctypes = (
            {**dict.fromkeys(pq_u.names, pa.string()), **sys_t}
            if pq_u is not None
            else {}
        )

        def _open(ct: dict[str, pa.DataType]) -> Dataset:
            conv = pacsv.ConvertOptions(
                strings_can_be_null=True,
                quoted_strings_can_be_null=False,
                null_values=[""],
                column_types=ct,
            )
            fmt_obj = CsvFileFormat(p_opts, convert_options=conv, read_options=r_opts)
            if sample is not None:
                fragment = fmt_obj.make_fragment(sample)
                return FileSystemDataset([fragment], fragment.physical_schema, fmt_obj)
            return dataset(fs_path, filesystem=fs, format=fmt_obj)

        with _record_fits(file.path):
            self._ds = _open(ctypes)
        if pq_u is None and any(pa.types.is_binary(f.type) for f in self._ds.schema):
            raise ValueError(f"Non-UTF-8 CSV text in {file.path!r}")
        # A column empty in the first block may hold text later.
        if pq_u is None and (
            nulls := [f.name for f in self._ds.schema if pa.types.is_null(f.type)]
        ):
            self._ds = _open(dict.fromkeys(nulls, pa.string()))
        raw_names = self._ds.schema.names
        raw_user = [c for c in raw_names if c not in sys_t]
        raw_meta = {b"datachain:raw_cols": json.dumps(raw_names).encode("utf-8")}
        self._raw_map = col_name_map(raw_user)
        self._annos: dict[str, Any] = {}
        self._req: set[str] = set()
        if (
            user_schema is not None
            and pq_u is not None
            and [self._raw_map.get(c) for c in pq_u.names] == raw_user
        ):
            if raw_user != pq_u.names:
                self._ds = _open({**dict.fromkeys(raw_user, pa.string()), **sys_t})
            self._annos = leaf_annos(user_schema)
            self._req = {
                k
                for k, a in self._annos.items()
                if not unwrap_optional(a)[1]
                and not user_schema.enclosing_type_tag(k.replace(".", "__"))
            }
            sys_f = [pa.field(n, pa.int64()) for n in raw_names if n in sys_t]
            meta = parquet_metadata(user_schema, CSV_FORMAT_VERSION) if is_dc else {}
            self.schema = pa.schema([*sys_f, *pq_u], metadata={**meta, **raw_meta})
        else:
            self.schema = self._ds.schema.with_metadata(raw_meta)

    @property
    def is_typed(self) -> bool:
        return bool(self._annos)

    def to_batches(self, **kw: Any) -> Iterator[pa.RecordBatch]:
        c = kw.get("columns")
        cols = list(self.schema.names if c is None else c)
        raw_cols = [self._raw_map.get(c, c) for c in cols]
        fields = [self.schema.field(c) for c in cols]
        target_schema = pa.schema(fields, metadata=self.schema.metadata)
        remaining = self._nrows
        with _record_fits(self._path):
            for batch in self._ds.to_batches(**{**kw, "columns": raw_cols}):
                if remaining is not None:
                    batch = batch.slice(0, remaining)
                    remaining -= batch.num_rows
                if not cols:
                    yield batch.replace_schema_metadata(target_schema.metadata)
                    if remaining == 0:
                        break
                    continue
                arrays = [
                    _decode_csv_column(
                        batch.column(rc),
                        f.type,
                        self._annos.get(f.name),
                        f.name in self._req,
                        not self._is_dc,
                        f"{self._path!r} ({rc!r})",
                    )
                    for f, rc in zip(fields, raw_cols, strict=True)
                ]
                yield pa.RecordBatch.from_arrays(arrays, schema=target_schema)
                if remaining == 0:
                    break


def to_csv(
    chain: "DataChain",
    path: str | os.PathLike[str],
    /,
    *,
    chunk_size: int,
    **kwargs: Any,
) -> File:
    from datachain.lib.native_export import try_native_export_csv
    from datachain.utils import _validate_positive_int

    _validate_positive_int("chunk_size", chunk_size)
    target = write_target(path, chain.session)
    extra_kwargs = {
        k: v
        for k, v in kwargs.items()
        if k not in ("delimiter", "fs_kwargs", "mode", "save")
    }
    native = try_native_export_csv(
        chain,
        target,
        delimiter=kwargs.get("delimiter", ","),
        fs_kwargs=kwargs.get("fs_kwargs"),
        mode=kwargs.get("mode", "overwrite"),
        save=kwargs.get("save"),
        extra_kwargs=extra_kwargs,
    )
    if native is not None:
        return native
    _, chunks = chain.to_columnar_data_with_names(chunk_size)
    return write_csv(target, chain._effective_signals_schema, chunks, **kwargs)


def write_csv(
    target: File,
    signal_schema: SignalSchema,
    column_chunks: Iterable[Sequence[list[Any]]],
    *,
    delimiter: str = ",",
    fs_kwargs: dict[str, Any] | None = None,
    mode: str = "overwrite",
    save: "ExternalDatasetWrite | None" = None,
    **kwargs: Any,
) -> File:
    from datachain.lib.arrow_write import _checked_tables, _marked_signal_schema

    options = csv_write_options(delimiter, kwargs)
    schema = parquet_schema(signal_schema, include_sentinels=save is not None)
    csv_schema = pa.schema(
        [
            f.with_type(pa.string())
            if isinstance(f.type, (pa.JsonType, pa.ListType))
            or f.type in (pa.binary(), pa.float64())
            else f
            for f in schema
        ]
    )
    annos = leaf_annos(signal_schema, None)
    tables = (
        pa.Table.from_arrays(
            [
                csv_col(values, f.type, tf.type, annos[f.name])
                for values, f, tf in zip(chunk, schema, csv_schema, strict=True)
            ],
            schema=csv_schema,
        )
        for chunk in column_chunks
    )
    null_free = set(schema.names)
    committed: list[File] = []
    with (
        safe_closing(column_chunks),
        staged_file(
            target, fs_kwargs, mode=mode, committed=committed, save=save
        ) as sink,
        pa.OSFile(sink, "wb") as out,
        pacsv.CSVWriter(out, csv_schema, write_options=options) as writer,
    ):
        batches = (
            tables
            if save is None
            else _checked_tables(tables, signal_schema, null_free, target)
        )
        for table in batches:
            if save is not None:
                check_record_sizes(table)
            writer.write_table(table)
        if save is not None:
            save.signal_schema = _marked_signal_schema(signal_schema, null_free)
    return committed[0]
