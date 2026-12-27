"""Native warehouse COPY export for Parquet, CSV, and JSONL with Python fallback."""

import base64
import csv
import datetime as dt
import math
import os
import shutil
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, Annotated, Any, BinaryIO, get_args, get_origin

import pyarrow as pa
import pyarrow.parquet as pq
import sqlalchemy as sa
from fsspec.implementations.local import LocalFileSystem
from pydantic import BaseModel, RootModel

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

_JSONL_SCALAR_SQL: dict[type, str | None] = {
    int: None,  # Keep native integer width (supports HUGEINT/UBIGINT >= 2**63).
    float: "DOUBLE",
    str: "VARCHAR",
    bool: "BOOLEAN",
}

# Delimiters that can appear inside numbers/booleans or conflict with CSV quoting.
_CSV_UNSAFE_DELIMITERS = frozenset({'"', "\\", "-", "+", ".", "e", "E", "t", "f"})


class _DeclineError(Exception):
    """Internal control-flow signal when a native export declines cleanly."""


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _sql_str(val: str) -> str:
    return "'" + val.replace("'", "''") + "'"


def _escape_glob_sql(path: str) -> str:
    """Escape DuckDB read_parquet glob metacharacters (*, ?, [) and SQL quotes."""
    escaped = path.replace("[", "[[]").replace("*", "[*]").replace("?", "[?]")
    return _sql_str(escaped)


def _sql_default_literal(default: Any, duck_type: str | None) -> str | None:
    res: str | None = None
    if isinstance(default, bool):
        res = "TRUE" if default else "FALSE"
    elif isinstance(default, int):
        res = str(default)
    elif isinstance(default, float):
        if math.isnan(default):
            res = "CAST('nan' AS DOUBLE)"
        elif math.isinf(default):
            res = "CAST('inf' AS DOUBLE)" if default > 0 else "CAST('-inf' AS DOUBLE)"
        else:
            res = f"CAST({default!r} AS DOUBLE)"
    elif isinstance(default, str):
        res = _sql_str(default)
    elif isinstance(default, bytes):
        res = f"from_hex({_sql_str(default.hex())})"
    elif isinstance(default, dt.datetime):
        iso = default.astimezone(dt.UTC).strftime("%Y-%m-%d %H:%M:%S.%f+00")
        res = f"TIMESTAMPTZ {_sql_str(iso)}"
    elif isinstance(default, list) and not default and duck_type is not None:
        res = f"CAST([] AS {duck_type})"
    return res


def _col_expr(
    warehouse: Any, col: Any, duck_type: str | None, *, cast_expr: bool = True
) -> str:
    ident = f"__dc_src.{_quote_ident(col.name)}"
    expr = f"CAST({ident} AS {duck_type})" if (cast_expr and duck_type) else ident
    default = warehouse.column_default(col.type)
    if default is not None:
        sql_def = _sql_default_literal(default, duck_type)
        if sql_def is None:
            raise _DeclineError(
                f"column {col.name!r} default {default!r} is not supported natively"
            )
        return f"COALESCE({expr}, {sql_def})"
    return expr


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
) -> None:
    """Validate warehouse and local-file target, or raise _DeclineError."""
    warehouse = chain.session.catalog.warehouse
    if not getattr(warehouse, "supports_local_native_export", False):
        raise _DeclineError("warehouse does not support local native export")
    if not isinstance(target, File):
        raise _DeclineError("target is not a File")
    client = target_client(target, fs_kwargs)
    if not isinstance(client.fs, LocalFileSystem):
        raise _DeclineError("target is not on the local filesystem")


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


def _actual_null_free_from_parquet(
    path: str, pa_schema: pa.Schema, check_names: set[str]
) -> set[str]:
    pf = pq.ParquetFile(path)
    meta = pf.metadata
    if meta.num_row_groups == 0:
        return set(pa_schema.names)
    null_free: set[str] = set(pa_schema.names) - check_names
    for idx, field in enumerate(pa_schema):
        if field.name not in check_names:
            continue
        is_list = isinstance(field.type, pa.ListType)
        has_nulls = False
        for rg_idx in range(meta.num_row_groups):
            stats = meta.row_group(rg_idx).column(idx).statistics
            if stats is None or not stats.has_null_count:
                if pf.read_row_group(rg_idx, columns=[field.name]).column(0).null_count:
                    has_nulls = True
                    break
                continue
            if stats.null_count > 0:
                if not is_list:
                    has_nulls = True
                    break
                # Parquet list null_count includes empty lists and null elements.
                if pf.read_row_group(rg_idx, columns=[field.name]).column(0).null_count:
                    has_nulls = True
                    break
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
        dt_sql = _arrow_to_duckdb_type(field.type, _PARQUET_SCALAR_SQL)
        if dt_sql is None:
            raise _DeclineError(
                f"column {field.name!r} type {field.type} is not supported natively"
            )
        duck_types.append(dt_sql)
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
        warehouse = chain.session.catalog.warehouse
        optimistic_marked = SignalSchema(
            optional_unless_null_free(signal_schema.values, set(pa_schema.names))
        )
        downgradeable = {
            name
            for name, anno in signal_schema.values.items()
            if not ModelStore.is_pydantic(anno) and not unwrap_optional(anno)[1]
        } & set(pa_schema.names)
        options_sql = _parquet_kv_options_sql(pa_schema, optimistic_marked)

        committed: list[File] = []
        with (
            staged_file(target, fs_kwargs, mode=mode, committed=committed) as staged,
            _export_select_query(chain, db_signals) as query,
        ):
            selected = list(query.selected_columns)
            if len(selected) != len(pa_schema):
                raise _DeclineError("selected column count mismatch")
            projections = ", ".join(
                f"{_col_expr(warehouse, col, dt_sql)} AS {_quote_ident(f.name)}"
                for col, f, dt_sql in zip(selected, pa_schema, duck_types, strict=True)
            )
            warehouse.copy_query_to_file(
                query, projections, staged, "PARQUET", options_sql
            )

            if downgradeable:
                actual_nf = _actual_null_free_from_parquet(
                    staged, pa_schema, downgradeable
                )
                actual_marked = SignalSchema(
                    optional_unless_null_free(signal_schema.values, actual_nf)
                )
                if actual_marked.serialize() != optimistic_marked.serialize():
                    rewritten = staged + ".rewrite.parquet"
                    new_opts = _parquet_kv_options_sql(pa_schema, actual_marked)
                    col_list = ", ".join(_quote_ident(f.name) for f in pa_schema)
                    src_expr = (
                        f"{col_list} FROM read_parquet("
                        f"{_escape_glob_sql(staged)}, hive_partitioning=false)"
                    )
                    rewrite_q: sa.Select[Any] = sa.select(sa.literal_column(src_expr))
                    try:
                        warehouse.copy_query_to_file(
                            rewrite_q, col_list, rewritten, "PARQUET", new_opts
                        )
                        os.replace(rewritten, staged)
                    except BaseException:
                        with suppress(OSError):
                            os.unlink(rewritten)
                        raise
    except _DeclineError as exc:
        if native_mode == "require":
            raise NativeScanDeclined([str(exc)]) from None
        return None

    return committed[0]


def _resolve_csv_plan(
    chain: "DataChain",
    *,
    delimiter: str,
    save: Any,
    kw: dict[str, Any],
) -> tuple[pa.Schema, Sequence[Any], list[str], list[str]]:
    if save is not None:
        raise _DeclineError("save= requires Python CSV writer")
    quoting = kw.get("quoting", csv.QUOTE_MINIMAL)
    lineterminator = kw.get("lineterminator", "\n")
    if quoting != csv.QUOTE_MINIMAL:
        raise _DeclineError(f"quoting={quoting!r} requires Python CSV writer")
    if lineterminator != "\n":
        raise _DeclineError(
            f"lineterminator={lineterminator!r} requires Python CSV writer"
        )
    if delimiter in _CSV_UNSAFE_DELIMITERS or delimiter.isdigit():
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
        dt_sql = _CSV_SCALAR_SQL.get(field.type)
        if dt_sql is None:
            raise _DeclineError(
                f"column {field.name!r} type {field.type} is unsupported natively"
            )
        duck_types.append(dt_sql)
        if field.type in (pa.string(), pa.float64()):
            quoted_cols.append(field.name)
    return pa_schema, db_signals, duck_types, quoted_cols


def try_native_export_csv(
    chain: "DataChain",
    target: File,
    *,
    delimiter: str | None = ",",
    fs_kwargs: dict[str, Any] | None = None,
    mode: str = "overwrite",
    save: Any = None,
    extra_kwargs: dict[str, Any] | None = None,
) -> File | None:
    """Try to export ``chain`` directly to a local CSV file via warehouse COPY."""
    from datachain.lib.csv_io import csv_write_options

    kw = dict(extra_kwargs or {})
    # Validate options first so invalid kwargs raise identical ValueError.
    parsed_opts = csv_write_options(delimiter, dict(kw))
    delim = parsed_opts.delimiter
    if mode not in ("overwrite", "create"):
        raise ValueError(f"Unsupported write mode: {mode!r}")

    native_mode = resolve_native_scan_mode(chain._query.ext_settings)
    if native_mode == "off":
        return None
    try:
        _check_base_eligibility(chain, target, fs_kwargs)
        pa_schema, db_signals, duck_types, quoted_cols = _resolve_csv_plan(
            chain, delimiter=delim, save=save, kw=kw
        )
        warehouse = chain.session.catalog.warehouse
        committed: list[File] = []
        with (
            staged_file(target, fs_kwargs, mode=mode, committed=committed) as staged,
            _export_select_query(chain, db_signals) as query,
        ):
            selected = list(query.selected_columns)
            if len(selected) != len(pa_schema):
                raise _DeclineError("selected column count mismatch")
            projections = ", ".join(
                f"{_col_expr(warehouse, col, dt_sql)} AS {_quote_ident(f.name)}"
                for col, f, dt_sql in zip(selected, pa_schema, duck_types, strict=True)
            )
            delim_sql = _sql_str(delim)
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
                    warehouse.copy_query_to_file(
                        query, projections, body_path, "CSV", opts
                    )
                    header_line = (
                        delim.join(_quote_ident(f.name) for f in pa_schema) + "\n"
                    ).encode("utf-8")
                    with open(staged, "wb") as dst, open(body_path, "rb") as src:
                        dst.write(header_line)
                        shutil.copyfileobj(src, dst, 4 << 20)
                finally:
                    with suppress(OSError):
                        os.unlink(body_path)
    except _DeclineError as exc:
        if native_mode == "require":
            raise NativeScanDeclined([str(exc)]) from None
        return None

    return committed[0]


def _jsonl_duckdb_type(anno: Any) -> tuple[bool, str | None]:
    """Return ``(supported, cast_type_or_None)`` for a JSONL leaf annotation."""
    if get_origin(anno) is Annotated:
        return False, None
    inner, _ = unwrap_optional(anno)
    if get_origin(inner) is Annotated:
        return False, None
    if inner in _JSONL_SCALAR_SQL:
        return True, _JSONL_SCALAR_SQL[inner]
    if get_origin(inner) is list:
        args = get_args(inner)
        if len(args) == 1:
            ok, elem = _jsonl_duckdb_type(args[0])
            if ok:
                return True, f"{elem}[]" if elem is not None else None
    return False, None


def _is_plain_pydantic_model(model: type[BaseModel]) -> bool:
    cfg, dec = model.model_config, model.__pydantic_decorators__
    if (
        issubclass(model, RootModel)
        or not model.model_fields
        or model.model_computed_fields
        or model.model_dump is not BaseModel.model_dump
        or getattr(model, "_compat_target", None) is not None
        or cfg.get("extra") == "allow"
        or cfg.get("str_strip_whitespace")
        or cfg.get("str_to_lower")
        or cfg.get("str_to_upper")
        or dec.field_serializers
        or dec.model_serializers
        or dec.field_validators
        or dec.model_validators
        or dec.root_validators
    ):
        return False
    for name, info in model.model_fields.items():
        if (
            info.exclude
            or info.metadata
            or info.alias not in (None, name)
            or info.serialization_alias not in (None, name)
            or info.validation_alias is not None
            or get_origin(info.annotation) is Annotated
        ):
            return False
    return True


def _build_jsonl_expr(
    warehouse: Any | None, anno: Any, col_iter: Iterator[Any]
) -> tuple[str, list[str]] | None:
    """Return ``(sql_expr, leaf_col_idents)`` or ``None`` if unsupported."""
    if ModelStore.is_pydantic(anno):
        model = ModelStore.to_pydantic(anno)
        if model is None or not _is_plain_pydantic_model(model):
            return None
        parts: list[str] = []
        leaf_idents: list[str] = []
        for fname, finfo in model.model_fields.items():
            sub = _build_jsonl_expr(warehouse, finfo.annotation, col_iter)
            if sub is None:
                return None
            sub_expr, sub_leaves = sub
            parts.append(f"{_quote_ident(fname)} := {sub_expr}")
            leaf_idents.extend(sub_leaves)
        struct_expr = f"struct_pack({', '.join(parts)})"
        all_null = " AND ".join(f"{ident} IS NULL" for ident in leaf_idents)
        return f"CASE WHEN {all_null} THEN NULL ELSE {struct_expr} END", leaf_idents

    ok, dt_sql = _jsonl_duckdb_type(anno)
    if not ok or (col := next(col_iter, None)) is None:
        return None
    ident = f"__dc_src.{_quote_ident(col.name)}"
    expr = (
        ident
        if warehouse is None
        else _col_expr(warehouse, col, dt_sql, cast_expr=dt_sql is not None)
    )
    return expr, [ident]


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
        if _build_jsonl_expr(None, anno, dummy_iter) is None:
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
        warehouse = chain.session.catalog.warehouse
        committed: list[File] = []
        with (
            staged_file(
                target, fs_kwargs, mode="overwrite", committed=committed
            ) as staged,
            _export_select_query(chain, db_signals) as query,
        ):
            selected = list(query.selected_columns)
            if len(selected) != len(db_signals):
                raise _DeclineError("selected column count mismatch")
            col_iter = iter(selected)
            exprs: list[str] = []
            for name, anno in signal_schema.values.items():
                built = _build_jsonl_expr(warehouse, anno, col_iter)
                if built is None:
                    raise _DeclineError(
                        f"failed building JSONL projection for {name!r}"
                    )
                exprs.append(f"{built[0]} AS {_quote_ident(name)}")
            warehouse.copy_query_to_file(query, ", ".join(exprs), staged, "JSON")

            # Match Python _write_json_stream (no trailing newline on non-empty output).
            size = os.path.getsize(staged)
            if size > 0:
                with open(staged, "rb") as f:
                    f.seek(size - 1)
                    if f.read(1) == b"\n":
                        os.truncate(staged, size - 1)
    except _DeclineError as exc:
        if native_mode == "require":
            raise NativeScanDeclined([str(exc)]) from None
        return None

    return committed[0]
