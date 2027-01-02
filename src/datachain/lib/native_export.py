"""Native warehouse COPY export for Parquet, CSV, and JSONL with Python fallback."""

import base64
import csv
import logging
import math
import os
import shutil
from collections.abc import Callable, Iterator, Sequence
from contextlib import suppress
from typing import (
    TYPE_CHECKING,
    Any,
    BinaryIO,
    NamedTuple,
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
    file_size_columns,
    optional_unless_null_free,
    parquet_metadata,
    parquet_schema,
)
from datachain.lib.arrow_native import (
    _overrides_init,
    has_case_collision,
    unwrap_jsonl_type,
)
from datachain.lib.arrow_write import _required_nested_leaves
from datachain.lib.data_model import TYPE_TAG_FIELD, unwrap_optional
from datachain.lib.file import File
from datachain.lib.model_store import ModelStore
from datachain.lib.signal_schema import SignalSchema
from datachain.query.parquet import (
    NativeScanDeclined,
    resolve_native_scan_mode,
    run_with_single_pass,
)
from datachain.sql import types as dc_types
from datachain.sql.duckdb.base import (
    DeriveSysRand,
    quote_ident,
    sql_str_literal,
)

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
    k: v for k, v in _PARQUET_SCALAR_SQL.items() if k != pa.binary()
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


def _col_expr(
    warehouse: Any, col: Any, duck_type: str | None, *, for_csv: bool = False
) -> str:
    ident = f"__dc_src.{quote_ident(col.name)}"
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
            raise NativeScanDeclined(
                ["non-writable remote staging directory requires Python writer"]
            )
        return
    local_path = client.fs._strip_protocol(target.get_fs_path())
    if os.path.exists(local_path) and not os.path.isfile(local_path):
        raise NativeScanDeclined(
            ["non-regular local target path requires Python writer"]
        )
    parent = os.path.dirname(os.path.abspath(local_path))
    if os.path.exists(parent) and not os.access(parent, os.W_OK):
        raise NativeScanDeclined(
            ["non-writable target directory requires Python writer"]
        )


def _flat_plan(
    signal_schema: SignalSchema,
    scalars: dict[pa.DataType, str],
    *,
    allow_lists: bool,
    allow_json: bool = False,
) -> _FlatPlan:
    if _has_sentinel_columns(signal_schema):
        raise NativeScanDeclined(
            ["union or optional DataModel columns use Python writer"]
        )
    pa_schema = parquet_schema(signal_schema, include_sentinels=False)
    db_signals = signal_schema.db_signals(include_hidden=True, include_sentinels=False)
    if not db_signals or len(db_signals) != len(pa_schema):
        raise NativeScanDeclined(["schema/column mismatch for native export"])
    if has_case_collision(pa_schema.names):
        raise NativeScanDeclined(
            ["case-insensitive column collision requires Python writer"]
        )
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
            raise NativeScanDeclined(
                [f"column {field.name!r} type {field.type} is unsupported natively"]
            )
        duck_types.append(dt_sql)
    return _FlatPlan(signal_schema, pa_schema, db_signals, duck_types)


def _nullable_parquet_expr(expr: str) -> str:
    # Prevent DuckDB from writing REQUIRED Parquet fields for null-free columns,
    # keeping Arrow fields nullable=True so tables can be concatenated.
    return f"CASE WHEN __dc_null.f THEN NULL ELSE {expr} END"


def _flat_projections(
    warehouse: Any,
    query: "Select",
    plan: _FlatPlan,
    *,
    for_csv: bool = False,
    synthesize_sys: bool = False,
) -> str:
    prefix: list[str] = []
    if synthesize_sys:
        col_by_name = {c.name: c for c in query.selected_columns}
        derived_rand = str(
            DeriveSysRand(sa.literal_column("row_number() OVER ()")).compile(
                dialect=warehouse.dialect
            )
        )
        rand_expr = (
            f'COALESCE(CAST(__dc_src."sys__rand" AS BIGINT), {derived_rand})'
            if "sys__rand" in col_by_name
            else derived_rand
        )
        id_expr = "CAST(row_number() OVER () AS BIGINT)"
        if not for_csv:
            id_expr = _nullable_parquet_expr(id_expr)
            rand_expr = _nullable_parquet_expr(rand_expr)
        prefix = [
            f'{id_expr} AS "sys.id"',
            f'{rand_expr} AS "sys.rand"',
        ]
        cols: Sequence[Any] = [col_by_name[n] for n in plan.db_signals[2:]]
        fields = list(plan.pa_schema)[2:]
        types = plan.duck_types[2:]
    else:
        cols = list(query.selected_columns)
        fields = list(plan.pa_schema)
        types = plan.duck_types

    def _proj(col: Any, dt_sql: str) -> str:
        expr = _col_expr(warehouse, col, dt_sql, for_csv=for_csv)
        return expr if for_csv else _nullable_parquet_expr(expr)

    return ", ".join(
        (
            *prefix,
            *(
                f"{_proj(col, dt_sql)} AS {quote_ident(f.name)}"
                for col, f, dt_sql in zip(cols, fields, types, strict=True)
            ),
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
            raise NativeScanDeclined(["warehouse does not support local native export"])
        if not isinstance(target, File):
            raise NativeScanDeclined(["target is not a File"])
        result = plan_fn()
        _check_target_fs(target, fs_kwargs)
    except NativeScanDeclined as exc:
        if native_mode == "require":
            raise
        logger.debug("Native %s export declined: %s", fmt, "; ".join(exc.reasons))
        return None
    return result


def _copy_to_file(
    warehouse: Any,
    query: "Select",
    projections: str,
    path: str,
    fmt: str,
    opts: str = "",
    *,
    copy_runner: Callable[[Callable[[], Any], str | None], Any] | None = None,
) -> None:
    def _do() -> Any:
        return warehouse.copy_query_to_file(query, projections, path, fmt, opts)

    if copy_runner is not None:
        copy_runner(_do, path)
    else:
        _do()


def _run_native(
    chain: "DataChain",
    target: File | BinaryIO,
    *,
    fmt: str,
    fs_kwargs: dict[str, Any] | None,
    mode: str,
    plan_fn: Callable[[], tuple[Sequence[Any], Any]],
    write_fn: Callable[
        [Any, "Select", str, Callable[[Callable[[], Any], str | None], Any] | None],
        None,
    ],
) -> File | None:
    resolved = _resolve_native_plan(chain, target, fs_kwargs, plan_fn, fmt=fmt)
    if resolved is None:
        return None
    assert isinstance(target, File)
    db_signals, plan = resolved

    dq = chain._query.ordered_select(*db_signals)
    committed: list[File] = []

    def _write_staged(
        query: "Select",
        run_copy: Callable[[Callable[[], Any], str | None], Any] | None = None,
    ) -> File:
        with staged_file(target, fs_kwargs, mode=mode, committed=committed) as staged:
            write_fn(plan, query, staged, run_copy)
        return committed[0]

    try:
        return run_with_single_pass(dq, lambda qg, rc: _write_staged(qg.select(), rc))
    finally:
        dq.cleanup()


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
    copy_runner: Callable[[Callable[[], Any], str | None], Any] | None = None,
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

    opts = _parquet_kv_options_sql(plan.pa_schema, optimistic_marked)
    _copy_to_file(
        warehouse, query, projections, staged, "PARQUET", opts, copy_runner=copy_runner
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

    warehouse.rewrite_parquet_kv_metadata(
        staged,
        plan.pa_schema.names,
        _parquet_kv_options_sql(plan.pa_schema, actual_marked),
    )
    return actual_marked, num_rows


def _parquet_plan(schema: SignalSchema, chunk_size: int | None) -> _FlatPlan:
    from datachain.lib.dc.datachain import DEFAULT_PARQUET_CHUNK_SIZE

    if chunk_size is not None and chunk_size != DEFAULT_PARQUET_CHUNK_SIZE:
        raise NativeScanDeclined(
            [f"custom chunk_size={chunk_size} requires Python Parquet writer"]
        )
    return _flat_plan(schema, _PARQUET_SCALAR_SQL, allow_lists=True, allow_json=True)


def plan_native_save_parquet(
    chain: "DataChain",
    export_schema: SignalSchema,
    check_target: File,
    *,
    multi_file: bool,
    chunk_size: int,
) -> _FlatPlan | None:
    """Validate eligibility for native DuckDB COPY TO in ``save(..., to=...)``."""

    def _plan() -> _FlatPlan:
        if multi_file:
            raise NativeScanDeclined(["multi-file Parquet save requires Python writer"])
        return _parquet_plan(export_schema, chunk_size)

    return _resolve_native_plan(chain, check_target, None, _plan, fmt="save")


def _staged_save_stats(
    warehouse: Any,
    plan: _FlatPlan,
    col_by_name: dict[str, Any],
    staged: str,
    num_rows: int,
) -> tuple[int, list[dict[str, Any]]]:
    if num_rows == 0:
        return 0, []
    size_cols = file_size_columns(plan.signal_schema, plan.pa_schema)
    total_size, raw_preview = warehouse.read_parquet_stats_and_preview(
        staged, plan.pa_schema.names, size_cols, DATASET_PREVIEW_ROWS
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
    *,
    copy_runner: Callable[[Callable[[], Any], str | None], Any] | None = None,
) -> NativeSaveResult:
    """Write a single external Parquet dataset version natively via DuckDB COPY."""
    col_by_name = {c.name: c for c in select_query.selected_columns}
    projections = _flat_projections(warehouse, select_query, plan, synthesize_sys=True)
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
            copy_runner=copy_runner,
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
        if is_directory or partition_cols:
            raise NativeScanDeclined(
                ["directory/partitioned Parquet targets use Python writer"]
            )
        if any(
            x is not None
            for x in (max_rows_per_file, max_row_group_bytes, max_shard_bytes)
        ):
            raise NativeScanDeclined(
                ["sharding/row-group byte limits require Python writer"]
            )
        kw = dict(extra_kwargs or {})
        if isinstance(comp := kw.get("compression"), str) and comp.lower() == "zstd":
            kw.pop("compression")
        if kw:
            raise NativeScanDeclined(
                [f"extra Parquet options {sorted(kw)!r} require Python writer"]
            )
        p = _parquet_plan(chain._effective_signals_schema, chunk_size)
        return p.db_signals, p

    def _write(
        plan: _FlatPlan,
        query: "Select",
        staged: str,
        copy_runner: Callable[[Callable[[], Any], str | None], Any] | None,
    ) -> None:
        warehouse = chain.session.catalog.warehouse
        _write_parquet_staged(
            warehouse,
            plan,
            query,
            _flat_projections(warehouse, query, plan),
            staged,
            copy_runner=copy_runner,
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
            raise NativeScanDeclined(["save= requires Python CSV writer"])
        if (quoting := kw.get("quoting", csv.QUOTE_MINIMAL)) != csv.QUOTE_MINIMAL:
            raise NativeScanDeclined(
                [f"quoting={quoting!r} requires Python CSV writer"]
            )
        if (eol := kw.get("lineterminator", "\n")) != "\n":
            raise NativeScanDeclined(
                [f"lineterminator={eol!r} requires Python CSV writer"]
            )
        if delim in _CSV_UNSAFE_DELIMITERS or delim.isdigit():
            raise NativeScanDeclined(
                [f"delimiter={delim!r} requires Python CSV writer"]
            )
        p = _flat_plan(
            chain._effective_signals_schema,
            _CSV_SCALAR_SQL,
            allow_lists=False,
            allow_json=True,
        )
        if any(isinstance(f.type, pa.JsonType) for f in p.pa_schema):
            try:
                leaf_annos(p.signal_schema, ValueError)
            except ValueError as exc:
                raise NativeScanDeclined([str(exc)]) from None
        return p.db_signals, p

    def _write(
        plan: _FlatPlan,
        query: "Select",
        staged: str,
        copy_runner: Callable[[Callable[[], Any], str | None], Any] | None,
    ) -> None:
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
            _copy_to_file(
                warehouse,
                query,
                projections,
                staged,
                "CSV",
                opts,
                copy_runner=copy_runner,
            )
            return

        fq = (
            f", FORCE_QUOTE ({', '.join(quote_ident(c) for c in quoted_cols)})"
            if quoted_cols
            else ""
        )
        opts = f"HEADER false, DELIMITER {delim_sql}{fq}"
        body_path = staged + ".body"
        try:
            _copy_to_file(
                warehouse,
                query,
                projections,
                body_path,
                "CSV",
                opts,
                copy_runner=copy_runner,
            )
            header_line = (
                delim.join(quote_ident(f.name) for f in plan.pa_schema) + "\n"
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
    if (res := unwrap_jsonl_type(anno, nested_lists=True)) is None:
        return False, None
    scalar, depth, _ = res
    base = _JSONL_SCALAR_SQL[scalar]
    return True, f"{base}{'[]' * depth}" if base is not None else None


def _is_plain_pydantic_model(model: type[BaseModel]) -> bool:
    from datachain.lib.arrow import _is_value_preserving_model

    cfg, dec = model.model_config, model.__pydantic_decorators__
    if (
        issubclass(model, RootModel)
        or not model.model_fields
        or has_case_collision(list(model.model_fields))
        or not _is_value_preserving_model(model, set())
        or _overrides_init(model)
        or model.model_computed_fields
        or model.model_dump is not BaseModel.model_dump
        or getattr(model, "_compat_target", None) is not None
        or cfg.get("extra") == "allow"
        or cfg.get("json_encoders")
        or dec.field_serializers
        or dec.model_serializers
    ):
        return False
    return all(
        not (
            info.exclude
            or getattr(info, "exclude_if", None) is not None
            or info.serialization_alias not in (None, name)
            or info.validation_alias is not None
            or (not unwrap_optional(info.annotation)[1] and info.default is None)
        )
        for name, info in model.model_fields.items()
    )


def _model_needs_null_guard(model: type[BaseModel]) -> bool:
    """Return True if ``model`` fails validation when every leaf is NULL/default."""
    for finfo in model.model_fields.values():
        if ModelStore.is_pydantic(anno := finfo.annotation):
            if (sub := ModelStore.to_pydantic(anno)) and _model_needs_null_guard(sub):
                return True
        else:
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
            parts.append(f"{quote_ident(fname)} := {sub_expr}")
            null_checks.extend(sub_checks)
        struct_expr = f"struct_pack({', '.join(parts)})"
        if _model_needs_null_guard(model):
            all_null = " AND ".join(null_checks)
            return f"CASE WHEN {all_null} THEN NULL ELSE {struct_expr} END", null_checks
        return struct_expr, null_checks

    _, dt_sql = _jsonl_leaf_type(anno)
    col = next(col_iter)
    ident = f"__dc_src.{quote_ident(col.name)}"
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
            raise NativeScanDeclined(
                ["union or optional DataModel columns use Python writer"]
            )
        db_signals = signal_schema.db_signals(
            include_hidden=True, include_sentinels=False
        )
        if not db_signals or not signal_schema.values:
            raise NativeScanDeclined(["no columns to export for native JSONL"])
        if has_case_collision(list(signal_schema.values)):
            raise NativeScanDeclined(
                ["case-insensitive column collision requires Python writer"]
            )
        for name, anno in signal_schema.values.items():
            if not _jsonl_supported(anno):
                raise NativeScanDeclined(
                    [f"column {name!r} type {anno!r} is unsupported natively for JSONL"]
                )
        return db_signals, signal_schema

    def _write(
        signal_schema: SignalSchema,
        query: "Select",
        staged: str,
        copy_runner: Callable[[Callable[[], Any], str | None], Any] | None,
    ) -> None:
        warehouse = chain.session.catalog.warehouse
        col_iter = iter(query.selected_columns)
        exprs = [
            f"{_build_jsonl_expr(warehouse, anno, col_iter)[0]} AS {quote_ident(name)}"
            for name, anno in signal_schema.values.items()
        ]
        if next(col_iter, None) is not None:
            raise RuntimeError("Unexpected trailing column in native JSONL export")
        _copy_to_file(
            warehouse, query, ", ".join(exprs), staged, "JSON", copy_runner=copy_runner
        )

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
