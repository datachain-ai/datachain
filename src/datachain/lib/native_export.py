"""Native warehouse COPY export for Parquet, CSV, and JSONL with Python fallback."""

import base64
import csv
import os
import shutil
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, Any, BinaryIO, get_args, get_origin

import pyarrow as pa
import pyarrow.parquet as pq
import sqlalchemy as sa
from fsspec.implementations.local import LocalFileSystem

from datachain.client.publish import staged_file, target_client
from datachain.lib.arrow_format import (
    PARQUET_FORMAT_VERSION,
    optional_unless_null_free,
    parquet_metadata,
    parquet_schema,
)
from datachain.lib.data_model import TYPE_TAG_FIELD, unwrap_optional
from datachain.lib.file import File
from datachain.lib.model_store import ModelStore
from datachain.lib.signal_schema import SignalSchema
from datachain.query.parquet import NativeScanDeclined, resolve_native_scan_mode

if TYPE_CHECKING:
    from pydantic import BaseModel
    from sqlalchemy.sql.selectable import Select

    from datachain.lib.dc.datachain import DataChain

_PARQUET_SCALAR_SQL: dict[pa.DataType, str] = {
    pa.int64(): "BIGINT",
    pa.float64(): "DOUBLE",
    pa.string(): "VARCHAR",
    pa.bool_(): "BOOLEAN",
    pa.binary(): "BLOB",
    pa.timestamp("us", tz="UTC"): "TIMESTAMPTZ",
}

_CSV_SCALAR_SQL: dict[pa.DataType, str] = {
    pa.int64(): "BIGINT",
    pa.float64(): "DOUBLE",
    pa.string(): "VARCHAR",
    pa.bool_(): "BOOLEAN",
}

_JSONL_SCALAR_SQL: dict[type, str] = {
    int: "BIGINT",
    float: "DOUBLE",
    str: "VARCHAR",
    bool: "BOOLEAN",
}


class _DeclineError(Exception):
    """Internal control-flow signal when a native export declines cleanly."""


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _sql_str(val: str) -> str:
    return "'" + val.replace("'", "''") + "'"


def _arrow_to_duckdb_type(
    t: pa.DataType, scalars: dict[pa.DataType, str]
) -> str | None:
    if (sql_t := scalars.get(t)) is not None:
        return sql_t
    if (
        isinstance(t, pa.ListType)
        and (elem := _arrow_to_duckdb_type(t.value_type, scalars)) is not None
    ):
        return f"{elem}[]"
    return None


def _has_sentinel_columns(signal_schema: SignalSchema) -> bool:
    return any(
        TYPE_TAG_FIELD in path
        for path, _, _, _ in signal_schema.get_flat_tree(include_sentinels=True)
    )


def _check_base_eligibility(
    chain: "DataChain",
    target: File | BinaryIO,
    fs_kwargs: dict[str, Any] | None,
) -> str | None:
    """Return native mode ('auto'/'require'), None when 'off', or raise."""
    mode = resolve_native_scan_mode(chain._query.ext_settings)
    if mode == "off":
        return None
    warehouse = chain.session.catalog.warehouse
    if not getattr(warehouse, "supports_local_native_export", False):
        raise _DeclineError("warehouse does not support local native export")
    if not isinstance(target, File):
        raise _DeclineError("target is not a File")
    client = target_client(target, fs_kwargs)
    if not isinstance(client.fs, LocalFileSystem):
        raise _DeclineError("target is not on the local filesystem")
    return mode


@contextmanager
def _export_select_query(
    chain: "DataChain", db_signals: Sequence[Any]
) -> Iterator["Select"]:
    dq = chain._query.ordered_select(*db_signals)
    try:
        yield dq.apply_steps(uses_sys=False).select()
    finally:
        dq.cleanup()


def _parquet_kv_options_sql(pa_schema: pa.Schema, marked: SignalSchema) -> str:
    meta = parquet_metadata(marked, PARQUET_FORMAT_VERSION)
    arrow_schema = base64.b64encode(
        pa_schema.with_metadata(meta).serialize().to_pybytes()
    )
    kv = {**meta, b"ARROW:schema": arrow_schema}
    kv_items = ", ".join(
        f"{_sql_str(k.decode('utf-8'))}: {_sql_str(v.decode('utf-8'))}"
        for k, v in kv.items()
    )
    return f"COMPRESSION ZSTD, KV_METADATA {{{kv_items}}}"


def _actual_null_free_from_parquet(path: str, pa_schema: pa.Schema) -> set[str]:
    pf = pq.ParquetFile(path)
    meta = pf.metadata
    if meta.num_row_groups == 0:
        return set(pa_schema.names)
    null_free: set[str] = set()
    for idx, field in enumerate(pa_schema):
        is_list = isinstance(field.type, pa.ListType)
        has_nulls = False
        needs_exact_check = False
        for rg_idx in range(meta.num_row_groups):
            stats = meta.row_group(rg_idx).column(idx).statistics
            if stats is None or not stats.has_null_count:
                needs_exact_check = True
                break
            if stats.null_count > 0:
                if is_list:
                    # Parquet list null_count includes empty lists and null elements.
                    needs_exact_check = True
                    break
                has_nulls = True
                break
        if needs_exact_check:
            col = pq.read_table(path, columns=[field.name]).column(0)
            has_nulls = col.null_count > 0
        if not has_nulls:
            null_free.add(field.name)
    return null_free


def _resolve_parquet_plan(
    chain: "DataChain",
    *,
    partition_cols: Sequence[str] | None,
    max_rows_per_file: int | None,
    max_row_group_bytes: int | None,
    max_shard_bytes: int | None,
    is_directory: bool,
    extra_kwargs: dict[str, Any] | None,
) -> tuple[SignalSchema, pa.Schema, Sequence[Any], list[str]]:
    if is_directory:
        raise _DeclineError("directory Parquet targets use Python writer")
    if partition_cols:
        raise _DeclineError("partition_cols requires Python writer")
    if (
        max_rows_per_file is not None
        or max_row_group_bytes is not None
        or max_shard_bytes is not None
    ):
        raise _DeclineError("sharding/row-group byte limits require Python writer")
    if extra_kwargs:
        raise _DeclineError(
            f"extra Parquet options {sorted(extra_kwargs)!r} require Python writer"
        )
    signal_schema = chain._effective_signals_schema
    if _has_sentinel_columns(signal_schema):
        raise _DeclineError("union or optional DataModel columns use Python writer")
    pa_schema = parquet_schema(signal_schema, include_sentinels=False)
    db_signals = signal_schema.db_signals(include_hidden=True, include_sentinels=False)
    if not db_signals or len(db_signals) != len(pa_schema):
        raise _DeclineError("schema/column mismatch for native Parquet export")
    duck_types: list[str] = []
    for field in pa_schema:
        dt = _arrow_to_duckdb_type(field.type, _PARQUET_SCALAR_SQL)
        if dt is None:
            raise _DeclineError(
                f"column {field.name!r} type {field.type} is not supported natively"
            )
        duck_types.append(dt)
    return signal_schema, pa_schema, db_signals, duck_types


def try_native_export_parquet(
    chain: "DataChain",
    target: File | BinaryIO,
    *,
    partition_cols: Sequence[str] | None = None,
    fs_kwargs: dict[str, Any] | None = None,
    mode: str = "overwrite",
    max_rows_per_file: int | None = None,
    max_row_group_bytes: int | None = None,
    max_shard_bytes: int | None = None,
    is_directory: bool = False,
    extra_kwargs: dict[str, Any] | None = None,
) -> File | None:
    """Try to export ``chain`` directly to a local Parquet file via warehouse COPY."""
    native_mode = resolve_native_scan_mode(chain._query.ext_settings)
    if native_mode == "off":
        return None
    try:
        _check_base_eligibility(chain, target, fs_kwargs)
        assert isinstance(target, File)
        signal_schema, pa_schema, db_signals, duck_types = _resolve_parquet_plan(
            chain,
            partition_cols=partition_cols,
            max_rows_per_file=max_rows_per_file,
            max_row_group_bytes=max_row_group_bytes,
            max_shard_bytes=max_shard_bytes,
            is_directory=is_directory,
            extra_kwargs=extra_kwargs,
        )
    except _DeclineError as exc:
        if native_mode == "require":
            raise NativeScanDeclined([str(exc)]) from None
        return None

    warehouse = chain.session.catalog.warehouse
    optimistic_marked = SignalSchema(
        optional_unless_null_free(signal_schema.values, set(pa_schema.names))
    )
    could_have_null_downgrade = (
        optional_unless_null_free(signal_schema.values, ()) != optimistic_marked.values
    )
    options_sql = _parquet_kv_options_sql(pa_schema, optimistic_marked)

    committed: list[File] = []
    with (
        _export_select_query(chain, db_signals) as query,
        staged_file(target, fs_kwargs, mode=mode, committed=committed) as staged,
    ):
        selected = list(query.selected_columns)
        if len(selected) != len(pa_schema):
            if native_mode == "require":
                raise NativeScanDeclined(["selected column count mismatch"])
            return None
        projections = ", ".join(
            f"CAST(__dc_src.{_quote_ident(col.name)} AS {dt}) AS {_quote_ident(f.name)}"
            for col, f, dt in zip(selected, pa_schema, duck_types, strict=True)
        )
        warehouse.copy_query_to_file(query, projections, staged, "PARQUET", options_sql)

        if could_have_null_downgrade:
            actual_nf = _actual_null_free_from_parquet(staged, pa_schema)
            actual_marked = SignalSchema(
                optional_unless_null_free(signal_schema.values, actual_nf)
            )
            if actual_marked.serialize() != optimistic_marked.serialize():
                rewritten = staged + ".rewrite.parquet"
                new_opts = _parquet_kv_options_sql(pa_schema, actual_marked)
                rewrite_q: sa.Select[Any] = sa.select(
                    sa.literal_column(f"* FROM read_parquet({_sql_str(staged)})")
                )
                try:
                    warehouse.copy_query_to_file(
                        rewrite_q, "*", rewritten, "PARQUET", new_opts
                    )
                    os.replace(rewritten, staged)
                except BaseException:
                    with suppress(OSError):
                        os.unlink(rewritten)
                    raise

    return committed[0]


def _resolve_csv_plan(
    chain: "DataChain",
    *,
    delimiter: str,
    kw: dict[str, Any],
) -> tuple[pa.Schema, Sequence[Any], list[str], list[str]]:
    quoting = kw.get("quoting", csv.QUOTE_MINIMAL)
    lineterminator = kw.get("lineterminator", "\n")
    if quoting != csv.QUOTE_MINIMAL:
        raise _DeclineError(f"quoting={quoting!r} requires Python CSV writer")
    if lineterminator != "\n":
        raise _DeclineError(
            f"lineterminator={lineterminator!r} requires Python CSV writer"
        )
    if delimiter in ('"', "\\"):
        raise _DeclineError(f"delimiter={delimiter!r} requires Python CSV writer")

    signal_schema = chain._effective_signals_schema
    if _has_sentinel_columns(signal_schema):
        raise _DeclineError("union or optional DataModel columns use Python writer")

    pa_schema = parquet_schema(signal_schema, include_sentinels=False)
    db_signals = signal_schema.db_signals(include_hidden=True, include_sentinels=False)
    if not db_signals or len(db_signals) != len(pa_schema):
        raise _DeclineError("schema/column mismatch for native CSV export")

    duck_types: list[str] = []
    quoted_cols: list[str] = []
    for field in pa_schema:
        dt = _CSV_SCALAR_SQL.get(field.type)
        if dt is None:
            raise _DeclineError(
                f"column {field.name!r} type {field.type} is unsupported natively"
            )
        duck_types.append(dt)
        if field.type in (pa.string(), pa.float64()):
            quoted_cols.append(field.name)
    return pa_schema, db_signals, duck_types, quoted_cols


def try_native_export_csv(
    chain: "DataChain",
    target: File,
    *,
    delimiter: str = ",",
    fs_kwargs: dict[str, Any] | None = None,
    mode: str = "overwrite",
    extra_kwargs: dict[str, Any] | None = None,
) -> File | None:
    """Try to export ``chain`` directly to a local CSV file via warehouse COPY."""
    from datachain.lib.csv_io import csv_write_options

    kw = dict(extra_kwargs or {})
    # Validate options first so invalid kwargs raise identical ValueError.
    csv_write_options(delimiter, dict(kw))

    native_mode = resolve_native_scan_mode(chain._query.ext_settings)
    if native_mode == "off":
        return None
    try:
        _check_base_eligibility(chain, target, fs_kwargs)
        pa_schema, db_signals, duck_types, quoted_cols = _resolve_csv_plan(
            chain, delimiter=delimiter, kw=kw
        )
    except _DeclineError as exc:
        if native_mode == "require":
            raise NativeScanDeclined([str(exc)]) from None
        return None

    warehouse = chain.session.catalog.warehouse
    committed: list[File] = []
    with (
        _export_select_query(chain, db_signals) as query,
        staged_file(target, fs_kwargs, mode=mode, committed=committed) as staged,
    ):
        selected = list(query.selected_columns)
        if len(selected) != len(pa_schema):
            if native_mode == "require":
                raise NativeScanDeclined(["selected column count mismatch"])
            return None
        projections = ", ".join(
            f"CAST(__dc_src.{_quote_ident(col.name)} AS {dt}) AS {_quote_ident(f.name)}"
            for col, f, dt in zip(selected, pa_schema, duck_types, strict=True)
        )
        delim_sql = _sql_str(delimiter)
        if len(quoted_cols) == len(pa_schema):
            opts = f"HEADER true, DELIMITER {delim_sql}, FORCE_QUOTE *"
            warehouse.copy_query_to_file(query, projections, staged, "CSV", opts)
        else:
            fq = (
                f", FORCE_QUOTE ({', '.join(_quote_ident(c) for c in quoted_cols)})"
                if quoted_cols
                else ""
            )
            opts = f"HEADER false, DELIMITER {delim_sql}{fq}"
            body_path = staged + ".body"
            try:
                warehouse.copy_query_to_file(query, projections, body_path, "CSV", opts)
                header_line = (
                    delimiter.join(_quote_ident(f.name) for f in pa_schema) + "\n"
                ).encode("utf-8")
                with open(staged, "wb") as dst, open(body_path, "rb") as src:
                    dst.write(header_line)
                    shutil.copyfileobj(src, dst, 4 << 20)
            finally:
                with suppress(OSError):
                    os.unlink(body_path)

    return committed[0]


def _jsonl_duckdb_type(anno: Any) -> str | None:
    inner, _ = unwrap_optional(anno)
    if (sql_t := _JSONL_SCALAR_SQL.get(inner)) is not None:
        return sql_t
    if get_origin(inner) is list:
        args = get_args(inner)
        if len(args) == 1 and (elem := _jsonl_duckdb_type(args[0])) is not None:
            return f"{elem}[]"
    return None


def _is_plain_pydantic_model(model: type["BaseModel"]) -> bool:
    cfg, dec = model.model_config, model.__pydantic_decorators__
    if (
        not model.model_fields
        or cfg.get("extra") == "allow"
        or dec.field_serializers
        or dec.model_serializers
    ):
        return False
    for name, info in model.model_fields.items():
        if info.serialization_alias not in (None, name) or (
            cfg.get("serialize_by_alias") and info.alias not in (None, name)
        ):
            return False
    return True


def _build_jsonl_expr(anno: Any, col_iter: Iterator[Any]) -> str | None:
    # Non-optional Pydantic DataModel -> struct_pack(...)
    if ModelStore.is_pydantic(anno):
        model = ModelStore.to_pydantic(anno)
        if model is None or not _is_plain_pydantic_model(model):
            return None
        parts: list[str] = []
        for fname, finfo in model.model_fields.items():
            sub_expr = _build_jsonl_expr(finfo.annotation, col_iter)
            if sub_expr is None:
                return None
            parts.append(f"{_quote_ident(fname)} := {sub_expr}")
        return f"struct_pack({', '.join(parts)})"

    dt = _jsonl_duckdb_type(anno)
    if dt is None:
        return None
    col = next(col_iter, None)
    if col is None:
        return None
    return f"CAST(__dc_src.{_quote_ident(col.name)} AS {dt})"


def _resolve_jsonl_plan(
    chain: "DataChain",
) -> tuple[SignalSchema, Sequence[Any]]:
    signal_schema = chain._effective_signals_schema
    if _has_sentinel_columns(signal_schema):
        raise _DeclineError("union or optional DataModel columns use Python writer")
    db_signals = signal_schema.db_signals(include_hidden=True, include_sentinels=False)
    if not db_signals or not signal_schema.values:
        raise _DeclineError("no columns to export for native JSONL")
    dummy_cols = [type("_Col", (), {"name": str(s)})() for s in db_signals]
    dummy_iter = iter(dummy_cols)
    for name, anno in signal_schema.values.items():
        if _build_jsonl_expr(anno, dummy_iter) is None:
            raise _DeclineError(
                f"column {name!r} type {anno!r} is not supported natively for JSONL"
            )
    if next(dummy_iter, None) is not None:
        raise _DeclineError("column count mismatch for native JSONL export")
    return signal_schema, db_signals


def try_native_export_jsonl(
    chain: "DataChain",
    target: File,
    *,
    fs_kwargs: dict[str, Any] | None = None,
) -> File | None:
    """Try to export ``chain`` directly to a local JSONL file via warehouse COPY."""
    native_mode = resolve_native_scan_mode(chain._query.ext_settings)
    if native_mode == "off":
        return None
    try:
        _check_base_eligibility(chain, target, fs_kwargs)
        signal_schema, db_signals = _resolve_jsonl_plan(chain)
    except _DeclineError as exc:
        if native_mode == "require":
            raise NativeScanDeclined([str(exc)]) from None
        return None

    warehouse = chain.session.catalog.warehouse
    committed: list[File] = []
    with (
        _export_select_query(chain, db_signals) as query,
        staged_file(target, fs_kwargs, mode="overwrite", committed=committed) as staged,
    ):
        selected = list(query.selected_columns)
        if len(selected) != len(db_signals):
            if native_mode == "require":
                raise NativeScanDeclined(["selected column count mismatch"])
            return None
        col_iter = iter(selected)
        exprs: list[str] = []
        for name, anno in signal_schema.values.items():
            expr = _build_jsonl_expr(anno, col_iter)
            if expr is None:
                if native_mode == "require":
                    raise NativeScanDeclined(
                        [f"failed building JSONL projection for {name!r}"]
                    )
                return None
            exprs.append(f"{expr} AS {_quote_ident(name)}")
        warehouse.copy_query_to_file(query, ", ".join(exprs), staged, "JSON")

        # Match Python _write_json_stream (no trailing newline on non-empty output).
        size = os.path.getsize(staged)
        if size > 0:
            with open(staged, "rb") as f:
                f.seek(size - 1)
                if f.read(1) == b"\n":
                    os.truncate(staged, size - 1)

    return committed[0]
