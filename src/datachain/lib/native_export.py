"""Native warehouse COPY export for Parquet, CSV, and JSONL with Python fallback."""

import base64
import csv
import logging
import math
import os
import shutil
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    BinaryIO,
    NamedTuple,
    get_args,
    get_origin,
)

import pyarrow as pa
import pyarrow.parquet as pq
import sqlalchemy as sa
from fsspec.implementations.local import LocalFileSystem
from pydantic import BaseModel, RootModel

from datachain.client.publish import staged_file, target_client
from datachain.dataset import DATASET_PREVIEW_ROWS
from datachain.lib.arrow_format import (
    PARQUET_FORMAT_VERSION,
    optional_unless_null_free,
    parquet_metadata,
    parquet_schema,
)
from datachain.lib.arrow_native import _overrides_init, has_case_collision
from datachain.lib.arrow_write import _required_nested_leaves
from datachain.lib.data_model import TYPE_TAG_FIELD, unwrap_optional
from datachain.lib.file import File
from datachain.lib.model_store import ModelStore
from datachain.lib.signal_schema import SignalSchema
from datachain.query.parquet import NativeScanDeclined, resolve_native_scan_mode
from datachain.sql import types as dc_types
from datachain.sql.duckdb.base import DeriveSysRand, sql_str_literal

if TYPE_CHECKING:
    from sqlalchemy.sql.selectable import Select

    from datachain.lib.dc.datachain import DataChain
    from datachain.lib.external import ExternalDatasetWrite

logger = logging.getLogger("datachain")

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
    pa.timestamp("us", tz="UTC"): "TIMESTAMPTZ",
}

_JSONL_SCALAR_SQL: dict[type, str | None] = {
    int: None,  # Keep native integer width (supports HUGEINT/UBIGINT >= 2**63).
    float: "DOUBLE",
    str: "VARCHAR",
    bool: "BOOLEAN",
}

# Delimiters that appear inside numbers/booleans/timestamps or conflict with quoting.
_CSV_UNSAFE_DELIMITERS = frozenset(
    {'"', "\\", "-", "+", ".", "e", "E", "t", "f", " ", ":", "Z"}
)


class _DeclineError(Exception):
    """Internal control-flow signal when a native export declines cleanly."""


class _FlatPlan(NamedTuple):
    signal_schema: SignalSchema
    pa_schema: pa.Schema
    db_signals: Sequence[Any]
    duck_types: list[str]


class NativeSaveResult(NamedTuple):
    file: File
    num_objects: int
    size: int
    preview: list[dict[str, Any]]


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _escape_glob_sql(path: str) -> str:
    """Escape DuckDB read_parquet glob metacharacters (*, ?, [) and SQL quotes."""
    return sql_str_literal(
        path.replace("[", "[[]").replace("*", "[*]").replace("?", "[?]")
    )


def _col_expr(
    warehouse: Any, col: Any, duck_type: str | None, *, for_csv: bool = False
) -> str:
    ident = f"__dc_src.{_quote_ident(col.name)}"
    if duck_type == "JSON":
        s = f"CAST({ident} AS VARCHAR)"
        empty = "'{}'" if for_csv else "CAST('{}' AS JSON)"
        is_null = (
            f"trim({s}) = 'null'"
            if for_csv
            else f"json_type(CAST({ident} AS JSON)) = 'NULL'"
        )
        val = s if for_csv else f"CAST({ident} AS JSON)"
        return (
            f"CASE WHEN {ident} IS NULL THEN NULL "
            f"WHEN {s} = '' THEN {empty} "
            f"WHEN {is_null} THEN NULL "
            f"ELSE {val} END"
        )
    if for_csv and duck_type == "TIMESTAMPTZ":
        return (
            f"strftime(CAST({ident} AS TIMESTAMPTZ) AT TIME ZONE 'UTC', "
            f"'%Y-%m-%d %H:%M:%S.%fZ')"
        )
    expr = f"CAST({ident} AS {duck_type})" if duck_type else ident
    default = warehouse.column_default(col.type)
    if isinstance(default, float) and math.isnan(default):
        return f"COALESCE({expr}, CAST('nan' AS DOUBLE))"
    return expr


def _arrow_to_duckdb_type(
    t: pa.DataType, scalars: dict[pa.DataType, str], *, allow_lists: bool
) -> str | None:
    if (sql_t := scalars.get(t)) is not None:
        return sql_t
    if (
        allow_lists
        and isinstance(t, pa.ListType)
        and (elem := _arrow_to_duckdb_type(t.value_type, scalars, allow_lists=True))
        is not None
    ):
        return f"{elem}[]"
    return None


def _has_sentinel_columns(signal_schema: SignalSchema) -> bool:
    return any(
        TYPE_TAG_FIELD in path
        for path, _, _, _ in signal_schema.get_flat_tree(include_sentinels=True)
    )


def _check_target_fs(
    target: File,
    fs_kwargs: dict[str, Any] | None,
) -> None:
    """Validate local-file target or remote local-staging preconditions."""
    client = target_client(target, fs_kwargs)
    if not isinstance(client.fs, LocalFileSystem):
        staging = client.cache.tmp_dir
        if not os.path.isdir(staging) or not os.access(staging, os.W_OK):
            raise _DeclineError(
                "non-writable remote staging directory requires Python writer"
            )
        return
    local_path = client.fs._strip_protocol(target.get_fs_path())
    if os.path.exists(local_path) and not os.path.isfile(local_path):
        raise _DeclineError("non-regular local target path requires Python writer")
    parent = os.path.dirname(os.path.abspath(local_path))
    if os.path.exists(parent) and not os.access(parent, os.W_OK):
        raise _DeclineError("non-writable target directory requires Python writer")


@contextmanager
def _export_select_query(
    chain: "DataChain", db_signals: Sequence[Any]
) -> Iterator["Select"]:
    dq = chain._query.ordered_select(*db_signals)
    try:
        yield dq.apply_steps(uses_sys=False).select()
    finally:
        dq.cleanup()


def _flat_plan(
    signal_schema: SignalSchema,
    scalars: dict[pa.DataType, str],
    *,
    allow_lists: bool,
    allow_json: bool = False,
) -> _FlatPlan:
    if _has_sentinel_columns(signal_schema):
        raise _DeclineError("union or optional DataModel columns use Python writer")
    pa_schema = parquet_schema(signal_schema, include_sentinels=False)
    db_signals = signal_schema.db_signals(include_hidden=True, include_sentinels=False)
    if not db_signals or len(db_signals) != len(pa_schema):
        raise _DeclineError("schema/column mismatch for native export")
    if has_case_collision(pa_schema.names):
        raise _DeclineError("case-insensitive column collision requires Python writer")
    udf_spec = (
        signal_schema.to_udf_spec()
        if allow_json and any(isinstance(f.type, pa.JsonType) for f in pa_schema)
        else {}
    )
    duck_types: list[str] = []
    for db_name, field in zip(db_signals, pa_schema, strict=True):
        if allow_json and isinstance(field.type, pa.JsonType):
            sql_t = udf_spec.get(db_name) if isinstance(db_name, str) else None
            dt_sql = (
                "JSON"
                if sql_t is dc_types.JSON or isinstance(sql_t, dc_types.JSON)
                else None
            )
        else:
            dt_sql = _arrow_to_duckdb_type(field.type, scalars, allow_lists=allow_lists)
        if dt_sql is None:
            raise _DeclineError(
                f"column {field.name!r} type {field.type} is unsupported natively"
            )
        duck_types.append(dt_sql)
    return _FlatPlan(signal_schema, pa_schema, db_signals, duck_types)


def _flat_projections(
    warehouse: Any, query: "Select", plan: _FlatPlan, *, for_csv: bool = False
) -> str:
    return ", ".join(
        f"{_col_expr(warehouse, col, dt_sql, for_csv=for_csv)} "
        f"AS {_quote_ident(f.name)}"
        for col, f, dt_sql in zip(
            query.selected_columns, plan.pa_schema, plan.duck_types, strict=True
        )
    )


def _resolve_native_plan(
    chain: "DataChain",
    target: File | BinaryIO,
    fs_kwargs: dict[str, Any] | None,
    plan_fn: Callable[[], Any],
    *,
    fmt: str,
) -> Any:
    native_mode = resolve_native_scan_mode(chain._query.ext_settings)
    if native_mode == "off":
        return None
    try:
        if not chain.session.catalog.warehouse.supports_local_native_export:
            raise _DeclineError("warehouse does not support local native export")
        if not isinstance(target, File):
            raise _DeclineError("target is not a File")
        result = plan_fn()
        _check_target_fs(target, fs_kwargs)
    except _DeclineError as exc:
        if native_mode == "require":
            raise NativeScanDeclined([str(exc)]) from None
        logger.debug("Native %s export declined: %s", fmt, exc)
        return None
    return result


def _run_native(
    chain: "DataChain",
    target: File | BinaryIO,
    *,
    fmt: str,
    fs_kwargs: dict[str, Any] | None,
    mode: str,
    plan_fn: Callable[[], tuple[Sequence[Any], Any]],
    write_fn: Callable[[Any, "Select", str], None],
) -> File | None:
    resolved = _resolve_native_plan(chain, target, fs_kwargs, plan_fn, fmt=fmt)
    if resolved is None:
        return None
    assert isinstance(target, File)
    db_signals, plan = resolved

    committed: list[File] = []
    with (
        staged_file(target, fs_kwargs, mode=mode, committed=committed) as staged,
        _export_select_query(chain, db_signals) as query,
    ):
        write_fn(plan, query, staged)
    return committed[0]


def _parquet_kv_options_sql(pa_schema: pa.Schema, marked: SignalSchema) -> str:
    meta = parquet_metadata(marked, PARQUET_FORMAT_VERSION)
    arrow_schema = base64.b64encode(
        pa_schema.with_metadata(meta).serialize().to_pybytes()
    )
    kv = {**meta, b"ARROW:schema": arrow_schema}
    kv_items = ", ".join(
        f"{sql_str_literal(k.decode('utf-8'))}: {sql_str_literal(v.decode('utf-8'))}"
        for k, v in kv.items()
    )
    return f"COMPRESSION ZSTD, KV_METADATA {{{kv_items}}}"


def _actual_null_free_from_parquet(
    pf: pq.ParquetFile, pa_schema: pa.Schema, check_names: set[str]
) -> set[str]:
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
            if stats.null_count > 0 and (
                not is_list
                or pf.read_row_group(rg_idx, columns=[field.name]).column(0).null_count
            ):
                has_nulls = True
                break
        if not has_nulls:
            null_free.add(field.name)
    return null_free


def _write_parquet_staged(
    warehouse: Any,
    plan: _FlatPlan,
    query: "Select",
    projections: str,
    staged: str,
    *,
    target_for_required_check: File | None = None,
) -> tuple[SignalSchema, int]:
    """Run Parquet COPY TO ``staged``, validate required nested leaves, and
    rewrite KV metadata if any non-optional top-level scalar contains nulls."""
    optimistic_marked = SignalSchema(
        optional_unless_null_free(plan.signal_schema.values, set(plan.pa_schema.names))
    )
    downgradeable = {
        name
        for name, anno in plan.signal_schema.values.items()
        if not ModelStore.is_pydantic(anno) and not unwrap_optional(anno)[1]
    } & set(plan.pa_schema.names)
    required_leaves = (
        [
            leaf
            for leaf in _required_nested_leaves(plan.signal_schema)
            if not leaf.optional
        ]
        if target_for_required_check is not None
        else []
    )
    check_names = downgradeable | {leaf.column for leaf in required_leaves}

    warehouse.copy_query_to_file(
        query,
        projections,
        staged,
        "PARQUET",
        _parquet_kv_options_sql(plan.pa_schema, optimistic_marked),
    )
    with pq.ParquetFile(staged) as pf:
        num_rows = pf.metadata.num_rows
        if not check_names or num_rows == 0:
            return optimistic_marked, num_rows
        actual_nf = _actual_null_free_from_parquet(pf, plan.pa_schema, check_names)
    if target_for_required_check is not None:
        for leaf in required_leaves:
            if leaf.column not in actual_nf:
                raise ValueError(
                    f"'{target_for_required_check.path}' holds None in {leaf.column}"
                )

    actual_marked = SignalSchema(
        optional_unless_null_free(plan.signal_schema.values, actual_nf)
    )
    if actual_marked.serialize() == optimistic_marked.serialize():
        return actual_marked, num_rows

    rewritten = staged + ".rewrite.parquet"
    col_list = ", ".join(_quote_ident(f.name) for f in plan.pa_schema)
    src_expr = (
        f"{col_list} FROM read_parquet("
        f"{_escape_glob_sql(staged)}, hive_partitioning=false)"
    )
    rewrite_q: sa.Select[Any] = sa.select(sa.literal_column(src_expr))
    warehouse.copy_query_to_file(
        rewrite_q,
        col_list,
        rewritten,
        "PARQUET",
        _parquet_kv_options_sql(plan.pa_schema, actual_marked),
    )
    os.replace(rewritten, staged)
    return actual_marked, num_rows


def plan_native_save_parquet(
    chain: "DataChain",
    export_schema: SignalSchema,
    check_target: File,
    *,
    multi_file: bool,
    chunk_size: int,
) -> _FlatPlan | None:
    """Validate eligibility for native DuckDB COPY TO in ``save(..., to=...)``."""
    from datachain.lib.dc.datachain import DEFAULT_PARQUET_CHUNK_SIZE

    def _plan() -> _FlatPlan:
        if multi_file:
            raise _DeclineError("multi-file Parquet save requires Python writer")
        if chunk_size != DEFAULT_PARQUET_CHUNK_SIZE:
            raise _DeclineError(
                f"custom chunk_size={chunk_size} requires Python Parquet writer"
            )
        return _flat_plan(
            export_schema, _PARQUET_SCALAR_SQL, allow_lists=True, allow_json=True
        )

    return _resolve_native_plan(chain, check_target, None, _plan, fmt="save")


def _save_projections(warehouse: Any, query: "Select", plan: _FlatPlan) -> str:
    col_by_name = {c.name: c for c in query.selected_columns}
    derived_rand = str(
        DeriveSysRand(sa.literal_column("row_number() OVER ()")).compile(
            dialect=warehouse.db.dialect
        )
    )
    rand_expr = (
        f'COALESCE(CAST(__dc_src."sys__rand" AS BIGINT), {derived_rand})'
        if "sys__rand" in col_by_name
        else derived_rand
    )
    parts = [
        'CAST(row_number() OVER () AS BIGINT) AS "sys.id"',
        f'{rand_expr} AS "sys.rand"',
    ]
    for db_name, field, dt_sql in zip(
        plan.db_signals[2:], list(plan.pa_schema)[2:], plan.duck_types[2:], strict=True
    ):
        parts.append(
            f"{_col_expr(warehouse, col_by_name[db_name], dt_sql)} "
            f"AS {_quote_ident(field.name)}"
        )
    return ", ".join(parts)


def _staged_save_stats(
    warehouse: Any,
    plan: _FlatPlan,
    col_by_name: dict[str, Any],
    staged: str,
    num_rows: int,
) -> tuple[int, list[dict[str, Any]]]:
    if num_rows == 0:
        return 0, []
    staged_lit = _escape_glob_sql(staged)
    size_cols = [
        col
        for signal in plan.signal_schema.get_signals(File)
        if (col := f"{signal}.size") in plan.pa_schema.names
        and pa.types.is_integer(plan.pa_schema.field(col).type)
    ]
    if size_cols:
        sum_expr = " + ".join(
            f"COALESCE(SUM(CAST({_quote_ident(c)} AS HUGEINT)), 0)" for c in size_cols
        )
        row = next(
            warehouse.db.execute_str(
                f"SELECT {sum_expr} FROM read_parquet("  # noqa: S608
                f"{staged_lit}, hive_partitioning=false)"
            ),
            (0,),
        )
        total_size = int(row[0] or 0)
    else:
        total_size = 0

    preview_cols_sql = ", ".join(_quote_ident(f.name) for f in plan.pa_schema)
    raw_preview = list(
        warehouse.db.execute_str(
            f"SELECT {preview_cols_sql} FROM read_parquet("  # noqa: S608
            f"{staged_lit}, hive_partitioning=false) LIMIT {DATASET_PREVIEW_ROWS}"
        )
    )
    preview_sa_cols = [
        sa.Column("sys__id", dc_types.Int64()),
        sa.Column("sys__rand", dc_types.Int64()),
        *(col_by_name[name] for name in plan.db_signals[2:]),
    ]
    codec = warehouse.row_codec(preview_sa_cols)
    preview = [
        dict(zip(plan.db_signals, decoded, strict=True))
        for decoded in codec.decode_rows(raw_preview)
    ]
    return total_size, preview


def write_native_save_parquet(
    warehouse: Any,
    plan: _FlatPlan,
    select_query: "Select",
    target: File,
    save: "ExternalDatasetWrite",
) -> NativeSaveResult:
    """Write a single external Parquet dataset version natively via DuckDB COPY."""
    col_by_name = {c.name: c for c in select_query.selected_columns}
    projections = _save_projections(warehouse, select_query, plan)
    committed: list[File] = []
    with staged_file(
        target, None, mode="create", save=save, committed=committed
    ) as staged:
        marked, num_rows = _write_parquet_staged(
            warehouse,
            plan,
            select_query,
            projections,
            staged,
            target_for_required_check=target,
        )
        save.signal_schema = marked
        total_size, preview = _staged_save_stats(
            warehouse, plan, col_by_name, staged, num_rows
        )
    return NativeSaveResult(committed[0], num_rows, total_size, preview)


def try_native_export_parquet(
    chain: "DataChain",
    target: File | BinaryIO,
    *,
    partition_cols: Sequence[str] | None = None,
    chunk_size: int | None = None,
    fs_kwargs: dict[str, Any] | None = None,
    mode: str = "overwrite",
    max_rows_per_file: int | None = None,
    max_row_group_bytes: int | None = None,
    max_shard_bytes: int | None = None,
    is_directory: bool = False,
    extra_kwargs: dict[str, Any] | None = None,
) -> File | None:
    """Try to export ``chain`` directly to a local Parquet file via warehouse COPY."""

    def _plan() -> tuple[Sequence[Any], _FlatPlan]:
        from datachain.lib.dc.datachain import DEFAULT_PARQUET_CHUNK_SIZE

        if is_directory:
            raise _DeclineError("directory Parquet targets use Python writer")
        if partition_cols:
            raise _DeclineError("partition_cols requires Python writer")
        if chunk_size is not None and chunk_size != DEFAULT_PARQUET_CHUNK_SIZE:
            raise _DeclineError(
                f"custom chunk_size={chunk_size} requires Python Parquet writer"
            )
        if (
            max_rows_per_file is not None
            or max_row_group_bytes is not None
            or max_shard_bytes is not None
        ):
            raise _DeclineError("sharding/row-group byte limits require Python writer")
        kw = dict(extra_kwargs or {})
        comp = kw.get("compression")
        if isinstance(comp, str) and comp.lower() == "zstd":
            kw.pop("compression")
        if kw:
            raise _DeclineError(
                f"extra Parquet options {sorted(kw)!r} require Python writer"
            )
        p = _flat_plan(
            chain._effective_signals_schema,
            _PARQUET_SCALAR_SQL,
            allow_lists=True,
            allow_json=True,
        )
        return p.db_signals, p

    def _write(plan: _FlatPlan, query: "Select", staged: str) -> None:
        warehouse = chain.session.catalog.warehouse
        _write_parquet_staged(
            warehouse,
            plan,
            query,
            _flat_projections(warehouse, query, plan),
            staged,
        )

    return _run_native(
        chain,
        target,
        fmt="parquet",
        fs_kwargs=fs_kwargs,
        mode=mode,
        plan_fn=_plan,
        write_fn=_write,
    )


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
    from datachain.lib.csv_io import csv_write_options, leaf_annos

    kw = dict(extra_kwargs or {})
    # Validate options first so invalid kwargs raise identical ValueError.
    delim = csv_write_options(delimiter, dict(kw)).delimiter
    if mode not in ("overwrite", "create"):
        raise ValueError(f"Unsupported write mode: {mode!r}")

    def _plan() -> tuple[Sequence[Any], _FlatPlan]:
        if save is not None:
            raise _DeclineError("save= requires Python CSV writer")
        if (quoting := kw.get("quoting", csv.QUOTE_MINIMAL)) != csv.QUOTE_MINIMAL:
            raise _DeclineError(f"quoting={quoting!r} requires Python CSV writer")
        if (eol := kw.get("lineterminator", "\n")) != "\n":
            raise _DeclineError(f"lineterminator={eol!r} requires Python CSV writer")
        if delim in _CSV_UNSAFE_DELIMITERS or delim.isdigit():
            raise _DeclineError(f"delimiter={delim!r} requires Python CSV writer")
        p = _flat_plan(
            chain._effective_signals_schema,
            _CSV_SCALAR_SQL,
            allow_lists=False,
            allow_json=True,
        )
        if any(isinstance(f.type, pa.JsonType) for f in p.pa_schema):
            leaf_annos(p.signal_schema, _DeclineError)
        return p.db_signals, p

    def _write(plan: _FlatPlan, query: "Select", staged: str) -> None:
        warehouse = chain.session.catalog.warehouse
        projections = _flat_projections(warehouse, query, plan, for_csv=True)
        quoted_cols = [
            f.name
            for f in plan.pa_schema
            if f.type in (pa.string(), pa.float64()) or isinstance(f.type, pa.JsonType)
        ]
        delim_sql = sql_str_literal(delim)
        if len(quoted_cols) == len(plan.pa_schema):
            opts = f"HEADER true, DELIMITER {delim_sql}, FORCE_QUOTE *"
            warehouse.copy_query_to_file(query, projections, staged, "CSV", opts)
            return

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
                delim.join(_quote_ident(f.name) for f in plan.pa_schema) + "\n"
            ).encode("utf-8")
            with open(staged, "wb") as dst, open(body_path, "rb") as src:
                dst.write(header_line)
                shutil.copyfileobj(src, dst, 4 << 20)
        finally:
            with suppress(OSError):
                os.unlink(body_path)

    return _run_native(
        chain,
        target,
        fmt="csv",
        fs_kwargs=fs_kwargs,
        mode=mode,
        plan_fn=_plan,
        write_fn=_write,
    )


def _jsonl_leaf_type(anno: Any) -> tuple[bool, str | None]:
    """Return ``(supported, cast_type_or_None)`` for a JSONL leaf annotation."""
    if get_origin(anno) is Annotated:
        return False, None
    inner, _ = unwrap_optional(anno)
    if get_origin(inner) is Annotated:
        return False, None
    if inner in _JSONL_SCALAR_SQL:
        return True, _JSONL_SCALAR_SQL[inner]
    if get_origin(inner) is list and len(args := get_args(inner)) == 1:
        ok, elem = _jsonl_leaf_type(args[0])
        if ok:
            return True, f"{elem}[]" if elem is not None else None
    return False, None


def _is_plain_pydantic_model(model: type[BaseModel]) -> bool:
    cfg, dec = model.model_config, model.__pydantic_decorators__
    if (
        issubclass(model, RootModel)
        or not model.model_fields
        or has_case_collision(list(model.model_fields))
        or model.model_computed_fields
        or model.model_dump is not BaseModel.model_dump
        or getattr(model, "_compat_target", None) is not None
        or _overrides_init(model)
        or cfg.get("allow_inf_nan") is False
        or cfg.get("extra") == "allow"
        or cfg.get("json_encoders")
        or cfg.get("str_strip_whitespace")
        or cfg.get("str_to_lower")
        or cfg.get("str_to_upper")
        or dec.field_serializers
        or dec.model_serializers
        or dec.field_validators
        or dec.model_validators
        or dec.root_validators
        or getattr(dec, "validators", None)
    ):
        return False
    return all(
        not (
            info.exclude
            or getattr(info, "exclude_if", None) is not None
            or info.metadata
            or info.alias not in (None, name)
            or info.serialization_alias not in (None, name)
            or info.validation_alias is not None
            or get_origin(info.annotation) is Annotated
            or (not unwrap_optional(info.annotation)[1] and info.default is None)
        )
        for name, info in model.model_fields.items()
    )


def _model_needs_null_guard(model: type[BaseModel]) -> bool:
    """Return True if ``model`` fails validation when every leaf is at its
    SQL NULL/default value (so Python ``row_reader`` returns ``None``)."""
    for finfo in model.model_fields.values():
        anno = finfo.annotation
        if ModelStore.is_pydantic(anno):
            sub = ModelStore.to_pydantic(anno)
            if sub is not None and _model_needs_null_guard(sub):
                return True
            continue
        inner, is_opt = unwrap_optional(anno)
        if not is_opt and inner is not float:
            return True
    return False


def _jsonl_supported(anno: Any) -> bool:
    if ModelStore.is_pydantic(anno):
        model = ModelStore.to_pydantic(anno)
        return (
            model is not None
            and _is_plain_pydantic_model(model)
            and all(_jsonl_supported(f.annotation) for f in model.model_fields.values())
        )
    return _jsonl_leaf_type(anno)[0]


def _build_jsonl_expr(
    warehouse: Any, anno: Any, col_iter: Iterator[Any]
) -> tuple[str, list[str]]:
    if ModelStore.is_pydantic(anno):
        model = ModelStore.to_pydantic(anno)
        assert model is not None
        parts: list[str] = []
        null_checks: list[str] = []
        for fname, finfo in model.model_fields.items():
            sub_expr, sub_checks = _build_jsonl_expr(
                warehouse, finfo.annotation, col_iter
            )
            parts.append(f"{_quote_ident(fname)} := {sub_expr}")
            null_checks.extend(sub_checks)
        struct_expr = f"struct_pack({', '.join(parts)})"
        if _model_needs_null_guard(model):
            all_null = " AND ".join(null_checks)
            return f"CASE WHEN {all_null} THEN NULL ELSE {struct_expr} END", null_checks
        return struct_expr, null_checks

    _, dt_sql = _jsonl_leaf_type(anno)
    col = next(col_iter)
    ident = f"__dc_src.{_quote_ident(col.name)}"
    inner, _ = unwrap_optional(anno)
    null_check = (
        f"({ident} IS NULL OR isnan(CAST({ident} AS DOUBLE)))"
        if inner is float
        else f"{ident} IS NULL"
    )
    return _col_expr(warehouse, col, dt_sql), [null_check]


def try_native_export_jsonl(
    chain: "DataChain",
    target: File,
    *,
    fs_kwargs: dict[str, Any] | None = None,
) -> File | None:
    """Try to export ``chain`` directly to a local JSONL file via warehouse COPY."""

    def _plan() -> tuple[Sequence[Any], SignalSchema]:
        signal_schema = chain._effective_signals_schema
        if _has_sentinel_columns(signal_schema):
            raise _DeclineError("union or optional DataModel columns use Python writer")
        db_signals = signal_schema.db_signals(
            include_hidden=True, include_sentinels=False
        )
        if not db_signals or not signal_schema.values:
            raise _DeclineError("no columns to export for native JSONL")
        if has_case_collision(list(signal_schema.values)):
            raise _DeclineError(
                "case-insensitive column collision requires Python writer"
            )
        for name, anno in signal_schema.values.items():
            if not _jsonl_supported(anno):
                raise _DeclineError(
                    f"column {name!r} type {anno!r} is unsupported natively for JSONL"
                )
        return db_signals, signal_schema

    def _write(signal_schema: SignalSchema, query: "Select", staged: str) -> None:
        warehouse = chain.session.catalog.warehouse
        col_iter = iter(query.selected_columns)
        exprs = [
            f"{_build_jsonl_expr(warehouse, anno, col_iter)[0]} AS {_quote_ident(name)}"
            for name, anno in signal_schema.values.items()
        ]
        if next(col_iter, None) is not None:
            raise RuntimeError("Unexpected trailing column in native JSONL export")
        warehouse.copy_query_to_file(query, ", ".join(exprs), staged, "JSON")

        # Match Python _write_json_stream (no trailing newline on non-empty output).
        size = os.path.getsize(staged)
        if size > 0:
            with open(staged, "rb") as f:
                f.seek(size - 1)
                if f.read(1) == b"\n":
                    os.truncate(staged, size - 1)

    return _run_native(
        chain,
        target,
        fmt="jsonl",
        fs_kwargs=fs_kwargs,
        mode="overwrite",
        plan_fn=_plan,
        write_fn=_write,
    )
