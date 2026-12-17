"""Write CSV files with Arrow, encoding nested cells as JSON and bytes as base64."""

import base64
import csv
import os
import types
from collections.abc import Iterable, Sequence
from contextlib import suppress
from datetime import datetime
from typing import TYPE_CHECKING, Any, Union, get_origin

import pyarrow as pa
import pyarrow.csv as pacsv

from datachain import json
from datachain.client.publish import staged_file, write_target
from datachain.data_storage.codec import to_json_text
from datachain.lib.arrow_format import parquet_schema, to_arrow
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

_BYTES = (bytes, bytearray, memoryview)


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


_CSV_QUOTING = {
    csv.QUOTE_MINIMAL: "needed",
    csv.QUOTE_ALL: "all_valid",
    csv.QUOTE_NONE: "none",
}


def csv_write_options(
    delimiter: str | None, kwargs: dict[str, Any]
) -> pacsv.WriteOptions:
    if delimiter is None:
        delimiter = ","
    if (
        not isinstance(delimiter, str)
        or len(delimiter) != 1
        or not delimiter.isascii()
        or delimiter in "\r\n\x00"
    ):
        raise ValueError("delimiter must be a 1-character ASCII string")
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


def to_csv(
    chain: "DataChain",
    path: str | os.PathLike[str],
    /,
    *,
    chunk_size: int,
    **kwargs: Any,
) -> File:
    target = write_target(path, chain.session)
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
    **kwargs: Any,
) -> File:
    options = csv_write_options(delimiter, kwargs)
    schema = parquet_schema(signal_schema, include_sentinels=False)
    csv_schema = pa.schema(
        [
            f.with_type(pa.string())
            if isinstance(f.type, (pa.JsonType, pa.ListType))
            or f.type in (pa.binary(), pa.float64())
            else f
            for f in schema
        ]
    )
    tree = signal_schema.get_flat_tree(include_sentinels=False)
    annos = {".".join(path): anno for path, anno, sub, _ in tree if not sub}
    committed: list[File] = []
    with (
        safe_closing(column_chunks),
        staged_file(target, fs_kwargs, mode=mode, committed=committed) as sink,
        pa.OSFile(sink, "wb") as out,
        pacsv.CSVWriter(out, csv_schema, write_options=options) as writer,
    ):
        for chunk in column_chunks:
            arrays = [
                csv_col(values, f.type, tf.type, annos[f.name])
                for values, f, tf in zip(chunk, schema, csv_schema, strict=True)
            ]
            writer.write_table(pa.Table.from_arrays(arrays, schema=csv_schema))
    return committed[0]
