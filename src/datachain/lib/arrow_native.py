"""Static uniform-schema file-scan planner for warehouse-native ingestion.

Dialect-neutral: produces an O(columns) ``FileScanPlan`` shared by DuckDB (CLI)
and ClickHouse (Studio). Performs zero extra I/O and stores no per-file state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, get_args, get_origin

from datachain.lib.data_model import is_chain_type
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.utils import normalize_col_names
from datachain.sql import types as dc_types

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import pyarrow as pa

    from datachain.lib.arrow import ArrowGenerator


def hive_type_spec(sql_t: dc_types.SQLType) -> tuple[pa.DataType, type] | None:
    import pyarrow as pa

    specs: tuple[tuple[type[dc_types.SQLType], pa.DataType, type], ...] = (
        (dc_types.String, pa.string(), str),
        (dc_types.Int64, pa.int64(), int),
        (dc_types.Int32, pa.int64(), int),
        (dc_types.Float64, pa.float64(), float),
        (dc_types.Boolean, pa.bool_(), bool),
    )
    for cls, pa_t, py_t in specs:
        if isinstance(sql_t, cls):
            return pa_t, py_t
    return None


@dataclass(frozen=True)
class FileScanColumn:
    """One output column mapped from a physical file or Hive column."""

    name: str
    physical_name: str
    sql_type: dc_types.SQLType
    needs_cast: bool = False
    not_null: bool = False
    expected_type: str = ""


@dataclass(frozen=True)
class FileScanPlan:
    """O(columns) plan for uniform-schema warehouse-native file ingestion.

    ``hive`` holds all per-file constant columns (Hive partitions and, after
    narrowing, projected ``source.file.*`` metadata).
    """

    columns: tuple[FileScanColumn, ...]
    hive: tuple[FileScanColumn, ...]
    validate_only: tuple[FileScanColumn, ...] = ()
    format: str = "parquet"
    format_options: tuple[tuple[str, Any], ...] = ()
    stored_rand: bool = False
    source_col_name: str | None = None
    source_index_col: str | None = None
    schemas_checked: bool = True
    all_schemas_verified: bool = True
    physical_names: frozenset[str] = frozenset()
    hive_enabled: bool = False


@dataclass(frozen=True)
class NativeScanSpec:
    """Native file-scan descriptor exposed by ``Generator.native_scan_spec()``."""

    format: str
    plan: FileScanPlan | None
    decline_reasons: Sequence[str] = ()
    has_pushed_filter: bool = False
    delta_key: Sequence[tuple[str, str]] = ()
    delta_key_presence: Any = None
    source_kwargs: Mapping[str, Any] | None = None
    projectable: bool = True


def has_case_collision(names: Sequence[str]) -> bool:
    return len({n.lower() for n in names}) != len(names)


def _is_arrow_list(pt: pa.DataType) -> bool:
    import pyarrow as pa

    t = pa.types
    return t.is_list(pt) or t.is_large_list(pt) or t.is_fixed_size_list(pt)


def arrow_type_sig(pt: pa.DataType) -> str:  # noqa: PLR0911
    """Canonical Parquet-comparable type signature for a native-eligible Arrow type."""
    import pyarrow as pa

    t = pa.types
    if _is_arrow_list(pt):
        inner = arrow_type_sig(pt.value_type)
        return f"list<{inner}>" if inner else ""
    if t.is_boolean(pt):
        return "bool"
    for pred, sig in (
        (t.is_int8, "int8"),
        (t.is_int16, "int16"),
        (t.is_int32, "int32"),
        (t.is_int64, "int64"),
        (t.is_uint8, "uint8"),
        (t.is_uint16, "uint16"),
        (t.is_uint32, "uint32"),
        (t.is_uint64, "uint64"),
        (t.is_float16, "float16"),
        (t.is_float32, "float32"),
        (t.is_float64, "float64"),
    ):
        if pred(pt):
            return sig
    if t.is_string(pt) or t.is_large_string(pt):
        return "string"
    if (
        t.is_binary(pt)
        or t.is_large_binary(pt)
        or (t.is_fixed_size_binary(pt) and pt.byte_width != 12)
    ):
        return "binary"
    if t.is_timestamp(pt) and pt.unit != "ns":
        unit = "ms" if pt.unit in ("s", "ms") else pt.unit
        tz = "tz" if pt.tz else "naive"
        return f"timestamp[{unit},{tz}]"
    return ""


def scan_cast_required(pt: pa.DataType, sql_t: dc_types.SQLType) -> bool | None:  # noqa: PLR0911
    """Return ``None`` if ``pt`` cannot map cleanly to ``sql_t`` in native SQL,
    else whether an explicit SQL ``CAST`` is needed to preserve Arrow semantics."""
    import pyarrow as pa

    t = pa.types
    if isinstance(sql_t, dc_types.Array):
        if not _is_arrow_list(pt):
            return None
        inner = scan_cast_required(pt.value_type, sql_t.item_type)
        return None if inner is None else (t.is_fixed_size_list(pt) or inner)
    if isinstance(sql_t, dc_types.Boolean):
        return False if t.is_boolean(pt) else None
    if isinstance(sql_t, dc_types.UInt32):
        ok = t.is_uint8(pt) or t.is_uint16(pt) or t.is_uint32(pt)
        return (not t.is_uint32(pt)) if ok else None
    if isinstance(sql_t, dc_types.UInt64):
        return (not t.is_uint64(pt)) if t.is_unsigned_integer(pt) else None
    if isinstance(sql_t, dc_types.Int32):
        return (
            (not t.is_int32(pt))
            if (t.is_int8(pt) or t.is_int16(pt) or t.is_int32(pt))
            else None
        )
    if isinstance(sql_t, (dc_types.Int64, dc_types.Int)):
        ok = (
            t.is_signed_integer(pt)
            or t.is_uint8(pt)
            or t.is_uint16(pt)
            or t.is_uint32(pt)
        )
        return (not t.is_int64(pt)) if ok else None
    if isinstance(sql_t, dc_types.Float32):
        ok = t.is_float32(pt) or t.is_float16(pt)
        return (not t.is_float32(pt)) if ok else None
    if isinstance(sql_t, (dc_types.Float64, dc_types.Float)):
        return (not t.is_float64(pt)) if t.is_floating(pt) else None
    if isinstance(sql_t, dc_types.String):
        return False if (t.is_string(pt) or t.is_large_string(pt)) else None
    if isinstance(sql_t, dc_types.Binary):
        if t.is_fixed_size_binary(pt) and pt.byte_width == 12:
            return None  # Parquet INTERVAL maps to fixed_size_binary(12) in PyArrow
        ok = t.is_binary(pt) or t.is_large_binary(pt) or t.is_fixed_size_binary(pt)
        return False if ok else None
    if isinstance(sql_t, dc_types.DateTime):
        # Reject ns timestamps: negative pre-1970 ns truncate differently in DuckDB.
        return True if (t.is_timestamp(pt) and pt.unit != "ns") else None
    return None


def _anno_allows_nulls(anno: Any, pt: pa.DataType, *, is_null_free: bool) -> bool:
    from datachain.lib.arrow import unwrap_optional

    inner, is_opt = unwrap_optional(anno)
    if not is_opt and not is_null_free:
        return False
    if get_origin(inner) is list:
        args = get_args(inner)
        if args and _is_arrow_list(pt):
            return _anno_allows_nulls(args[0], pt.value_type, is_null_free=False)
    return True


def _overrides_init(model: Any) -> bool:
    from pydantic import BaseModel

    from datachain.lib.data_model import DataModel
    from datachain.lib.file import File

    if not (isinstance(model, type) and issubclass(model, BaseModel)) or issubclass(
        model, File
    ):
        return False
    bases = (DataModel, BaseModel, object)
    if any(
        not any(getattr(model, attr, None) is getattr(b, attr, None) for b in bases)
        for attr in ("model_post_init", "__init__", "__new__")
    ):
        return True
    core_fn = getattr(
        getattr(model, "__get_pydantic_core_schema__", None), "__func__", None
    )
    return core_fn is not None and not any(
        core_fn
        is getattr(getattr(b, "__get_pydantic_core_schema__", None), "__func__", None)
        for b in (DataModel, BaseModel)
    )


def _is_supported_csv_arrow_type(pt: pa.DataType) -> bool:
    import pyarrow as pa

    return any(
        pred(pt)
        for pred in (
            pa.types.is_string,
            pa.types.is_large_string,
            pa.types.is_int64,
            pa.types.is_float64,
            pa.types.is_boolean,
        )
    )


def _is_csv_format(fmt: Any) -> bool:
    from pyarrow.dataset import CsvFileFormat

    return fmt == "csv" or isinstance(fmt, CsvFileFormat)


def _extract_csv_options(
    fmt: Any, phys: pa.Schema, *, gen_parse_options: Any = None
) -> tuple[tuple[tuple[str, Any], ...], tuple[str, ...]]:
    from pyarrow.csv import ConvertOptions
    from pyarrow.dataset import CsvFileFormat

    if not isinstance(fmt, CsvFileFormat):
        return (), ("bare 'csv' string format requires CsvFileFormat",)
    scan_opts = fmt.default_fragment_scan_options
    po, ro, co = fmt.parse_options, scan_opts.read_options, scan_opts.convert_options
    default_co = ConvertOptions()
    enc = (ro.encoding or "utf8").lower().replace("-", "")
    reasons = [
        msg
        for cond, msg in (
            (
                getattr(gen_parse_options, "invalid_row_handler", None) is not None
                or getattr(po, "invalid_row_handler", None) is not None,
                "CSV invalid_row_handler requires Python reader",
            ),
            (
                not po.ignore_empty_lines,
                "CSV ignore_empty_lines=False requires Python reader",
            ),
            (
                len(phys) == 1,
                "single-column CSV requires Python reader for blank-line parity",
            ),
            (po.escape_char is not False, "CSV escape_char requires Python reader"),
            (
                po.quote_char is not False and not po.double_quote,
                "CSV double_quote=False with quote_char requires Python reader",
            ),
            (
                bool(
                    ro.skip_rows
                    or ro.skip_rows_after_names
                    or ro.autogenerate_column_names
                ),
                "CSV custom skip_rows/autogenerate_column_names requires Python",
            ),
            (
                enc not in ("utf8", "utf_8", ""),
                f"CSV encoding {ro.encoding!r} requires Python reader",
            ),
            (
                any(po.delimiter in s for s in co.null_values),
                f"CSV delimiter {po.delimiter!r} conflicts with null_values",
            ),
            (
                bool(
                    not co.strings_can_be_null
                    or not co.null_values
                    or not co.check_utf8
                    or co.decimal_point != "."
                    or co.include_columns
                    or co.include_missing_columns
                    or co.true_values != default_co.true_values
                    or co.false_values != default_co.false_values
                    or co.timestamp_parsers
                ),
                "CSV custom convert_options require Python reader",
            ),
        )
        if cond
    ]
    if reasons:
        return (), tuple(reasons)

    csv_cols: list[str] = []
    for f in phys:
        if not f.name:
            return (), ("empty physical CSV column name",)
        if not _is_supported_csv_arrow_type(f.type):
            return (), (f"unsupported native CSV type {f.type!r} for {f.name!r}",)
        csv_cols.append(f.name)

    quote = "" if po.quote_char is False else po.quote_char
    escape = quote if quote and po.double_quote else ""

    opts: tuple[tuple[str, Any], ...] = (
        ("delim", po.delimiter),
        ("header", not bool(ro.column_names)),
        ("quote", quote),
        ("escape", escape),
        ("nullstr", tuple(co.null_values)),
        ("allow_quoted_nulls", bool(co.quoted_strings_can_be_null)),
        ("csv_columns", tuple(csv_cols)),
    )
    return opts, ()


def _check_static_eligibility(
    gen: ArrowGenerator, *, is_dc: bool, column: str
) -> tuple[str, ...]:
    from datachain.lib.arrow import _is_value_preserving_model, get_datachain_schema

    kw, part = gen.kwargs, gen.kwargs.get("partitioning")
    fmt = kw.get("format")
    reasons = [
        msg
        for cond, msg in (
            (
                fmt != "parquet" and not _is_csv_format(fmt),
                f"format {fmt!r} is not native",
            ),
            (gen.nrows is not None, "nrows limit is not supported natively"),
            (bool(column), "nested column= output is not supported natively"),
            (
                part not in (None, "hive"),
                f"custom partitioning {part!r} is not supported natively",
            ),
            (
                kw.get("partition_base_dir") is not None,
                "partition_base_dir is not supported natively",
            ),
            (
                kw.get("schema") is not None,
                "explicit Arrow schema is not supported natively",
            ),
            (
                kw.get("hive_partitioning") is not None,
                "explicit hive_partitioning is not supported natively",
            ),
        )
        if cond
    ]
    if is_dc and gen.input_schema is not None:
        dc_meta = get_datachain_schema(gen.input_schema)
        if dc_meta and any(
            not is_chain_type(v) for v in dc_meta.values.values() if isinstance(v, type)
        ):
            reasons.append("unsupported DataChain nested type")
    if not _is_value_preserving_model(gen.output_schema, set()) or _overrides_init(
        gen.output_schema
    ):
        reasons.append("non-value-preserving Pydantic model requires Python reader")
    return tuple(reasons)


def _build_columns_and_hive(  # noqa: PLR0911
    data_out: Mapping[str, Any],
    full_schema: pa.Schema,
    phys: pa.Schema,
    read_names: Sequence[str],
    *,
    null_free: set[str],
    positional_output: bool = False,
) -> tuple[list[FileScanColumn], list[FileScanColumn], tuple[str, ...]]:
    import pyarrow as pa

    from datachain.lib.arrow import _user_names, unwrap_optional

    db_cols = SignalSchema(dict(data_out)).to_udf_spec()
    phys_names = set(phys.names)
    hive_names = set(full_schema.names) - phys_names
    user_names = _user_names(full_schema)
    norm_to_raw = normalize_col_names(user_names)
    out_keys = list(data_out.keys())

    if len(read_names) == len(out_keys):
        source_names: Sequence[str] | None = read_names
    elif positional_output and len(user_names) == len(out_keys):
        source_names = user_names
    else:
        source_names = None

    columns: list[FileScanColumn] = []
    hive_cols: list[FileScanColumn] = []
    for idx, out_key in enumerate(out_keys):
        if out_key not in db_cols:
            return [], [], (f"nested or compound output field {out_key!r} not native",)
        sql_t = db_cols[out_key]
        if isinstance(sql_t, type):
            sql_t = sql_t()
        raw_name = (
            source_names[idx]
            if source_names is not None
            else norm_to_raw.get(out_key, out_key)
        )
        if not raw_name:
            return [], [], ("empty physical Parquet column name",)
        needs_cast = False
        expected_type = ""
        if raw_name in hive_names:
            hive_pt = full_schema.field(raw_name).type
            hive_ok = hive_type_spec(sql_t) is not None and (
                scan_cast_required(hive_pt, sql_t) is not None
                or (
                    isinstance(sql_t, dc_types.Boolean) and pa.types.is_integer(hive_pt)
                )
            )
            if not hive_ok:
                return [], [], (f"unsupported Hive column type {sql_t!r}",)
            target = hive_cols
        elif raw_name in phys_names:
            pt = phys.field(raw_name).type
            req_cast = scan_cast_required(pt, sql_t)
            if req_cast is None:
                return (
                    [],
                    [],
                    (f"unsupported Parquet type {pt} for {out_key!r} ({sql_t})",),
                )
            if not _anno_allows_nulls(
                data_out[out_key], pt, is_null_free=raw_name in null_free
            ):
                return (
                    [],
                    [],
                    (f"non-nullable output {out_key!r} requires Python validation",),
                )
            needs_cast = req_cast
            expected_type = arrow_type_sig(pt)
            target = columns
        else:
            return [], [], (f"column {raw_name!r} not in physical or Hive schema",)

        _, is_opt = unwrap_optional(data_out[out_key])
        target.append(
            FileScanColumn(
                name=out_key,
                physical_name=raw_name,
                sql_type=sql_t,
                needs_cast=needs_cast,
                not_null=not is_opt,
                expected_type=expected_type,
            )
        )

    if has_case_collision(out_keys):
        return [], [], ("case-insensitive output column collision",)
    return columns, hive_cols, ()


def plan_native_files(  # noqa: PLR0911
    gen: ArrowGenerator,
    out: Mapping[str, Any],
    full_schema: pa.Schema | None,
    *,
    first_physical_schema: pa.Schema | None,
    is_dc: bool,
    uniform: bool = True,
    schemas_checked: bool = True,
    all_schemas_verified: bool | None = None,
    null_free: set[str] | None = None,
    positional_output: bool = False,
    column: str = "",
) -> tuple[FileScanPlan | None, tuple[str, ...]]:
    """Build an O(columns) ``FileScanPlan`` from ``tabular_generator`` outputs."""
    import pyarrow as pa

    from datachain.lib.arrow import ArrowRow, SysRand

    if reasons := _check_static_eligibility(gen, is_dc=is_dc, column=column):
        return None, reasons
    fmt = gen.kwargs.get("format")
    if not uniform and not (
        fmt == "parquet" and getattr(gen, "_row_count_only", False)
    ):
        return None, ("heterogeneous file schemas require Python reader",)

    phys = first_physical_schema
    if full_schema is None or phys is None:
        return None, ("missing physical file schema",)
    if (full_schema.metadata or {}).get(b"huggingface") or (phys.metadata or {}).get(
        b"huggingface"
    ):
        return None, ("HuggingFace metadata requires Python reader",)
    if has_case_collision(phys.names):
        return None, ("case-insensitive physical column collision",)

    fmt_kind = "csv" if _is_csv_format(fmt) else "parquet"
    fmt_opts: tuple[tuple[str, Any], ...] = ()
    if fmt_kind == "csv":
        fmt_opts, csv_err = _extract_csv_options(
            fmt, phys, gen_parse_options=gen.parse_options
        )
        if csv_err:
            return None, csv_err

    if getattr(gen, "_row_count_only", False):
        return (
            FileScanPlan(
                columns=(),
                hive=(),
                format=fmt_kind,
                format_options=fmt_opts,
                schemas_checked=schemas_checked,
                all_schemas_verified=(
                    schemas_checked
                    if all_schemas_verified is None
                    else all_schemas_verified
                ),
                physical_names=frozenset(phys.names),
                hive_enabled=gen.kwargs.get("partitioning") == "hive",
            ),
            (),
        )

    first_k = next(iter(out), None)
    source_col = first_k if gen.source and out.get(first_k or "") is ArrowRow else None
    data_out = {k: v for k, v in out.items() if k != source_col and v is not SysRand}
    if not data_out:
        return None, ("no data columns to scan",)

    read_names = [
        n
        for n in (gen.columns or ())
        if not (is_dc and n in ("sys", "sys.rand", "sys.id"))
    ]
    columns, hive_cols, err = _build_columns_and_hive(
        data_out,
        full_schema,
        phys,
        read_names,
        null_free=null_free or set(),
        positional_output=positional_output,
    )
    if err:
        return None, err

    phys_names = frozenset(phys.names)

    stored_rand = False
    if is_dc and any(v is SysRand for v in out.values()):
        if "sys.rand" not in phys_names or not pa.types.is_int64(
            phys.field("sys.rand").type
        ):
            return None, ("stored sys.rand must be int64 for native Parquet scan",)
        stored_rand = True

    return (
        FileScanPlan(
            columns=tuple(columns),
            hive=tuple(hive_cols),
            format=fmt_kind,
            format_options=fmt_opts,
            stored_rand=stored_rand,
            source_col_name=source_col,
            schemas_checked=schemas_checked,
            all_schemas_verified=(
                schemas_checked
                if all_schemas_verified is None
                else all_schemas_verified
            ),
            physical_names=phys_names,
            hive_enabled=gen.kwargs.get("partitioning") == "hive",
        ),
        (),
    )


JSONL_SCALARS = frozenset({int, float, str, bool})


def unwrap_jsonl_type(
    anno: Any, *, nested_lists: bool = False
) -> tuple[type, int, bool] | None:
    """Return ``(scalar_type, list_depth, is_optional)`` for a natively
    supported JSONL scalar or ``list[...]`` annotation, or ``None``."""
    from datachain.lib.data_model import unwrap_optional

    if get_origin(anno) is Annotated:
        return None
    inner, is_opt = unwrap_optional(anno)
    if get_origin(inner) is Annotated:
        return None
    if inner in JSONL_SCALARS:
        return inner, 0, is_opt
    if get_origin(inner) is list and len(args := get_args(inner)) == 1:
        if nested_lists:
            if (sub := unwrap_jsonl_type(args[0], nested_lists=True)) is not None:
                return sub[0], sub[1] + 1, is_opt
        elif args[0] in JSONL_SCALARS:
            return args[0], 1, is_opt
    return None


def _jsonl_model_decline_reason(model: Any) -> str | None:
    from pydantic import BaseModel

    from datachain.lib.arrow import _is_value_preserving_model

    if not (isinstance(model, type) and issubclass(model, BaseModel)):
        return "JSONL output must be a Pydantic BaseModel"
    extra = model.model_config.get("extra")
    if extra in ("forbid", "allow"):
        return f"JSONL extra={extra!r} requires Python reader"
    if (
        not _is_value_preserving_model(model, set())
        or _overrides_init(model)
        or getattr(model.model_validate_json, "__func__", None)
        is not getattr(BaseModel.model_validate_json, "__func__", None)
    ):
        return "non-value-preserving Pydantic model requires Python reader"
    if not model.model_fields:
        return "empty JSONL model requires Python reader"
    if has_case_collision(list(model.model_fields)):
        return "case-insensitive JSONL field collision"
    return None


def plan_native_jsonl(  # noqa: PLR0911
    col_name: str,
    model: Any,
    *,
    jmespath: str | None = None,
    nrows: int | None = None,
) -> tuple[FileScanPlan | None, tuple[str, ...]]:
    """Build an O(columns) ``FileScanPlan`` for native JSONL ingestion."""
    from pydantic_core import PydanticUndefined

    if jmespath is not None:
        return None, ("JSONL jmespath requires Python reader",)
    if nrows is not None:
        return None, ("JSONL nrows limit requires Python reader",)
    if reason := _jsonl_model_decline_reason(model):
        return None, (reason,)

    db_cols = SignalSchema({col_name: model}).to_udf_spec()
    columns: list[FileScanColumn] = []
    for fname, finfo in model.model_fields.items():
        if finfo.alias or finfo.validation_alias:
            return None, (f"JSONL field alias on {fname!r} requires Python reader",)
        if finfo.default_factory is not None or (
            finfo.default is not PydanticUndefined and finfo.default is not None
        ):
            return None, (f"JSONL non-None default on {fname!r} requires Python",)
        if (unwrapped := unwrap_jsonl_type(finfo.annotation)) is None:
            return None, (f"unsupported native JSONL field type on {fname!r}",)
        is_opt = unwrapped[2]
        if is_opt and finfo.is_required():
            return None, (
                f"JSONL required nullable field {fname!r} requires Python reader",
            )
        db_name = f"{col_name}__{fname}" if col_name else fname
        if db_name not in db_cols:
            return None, (f"unsupported JSONL column name {db_name!r}",)
        sql_t = db_cols[db_name]
        if isinstance(sql_t, type):
            sql_t = sql_t()
        columns.append(
            FileScanColumn(
                name=db_name,
                physical_name=fname,
                sql_type=sql_t,
                not_null=not is_opt,
            )
        )

    if not any(c.not_null for c in columns):
        return None, ("JSONL all-nullable model requires Python reader",)

    return (
        FileScanPlan(
            columns=tuple(columns),
            hive=(),
            format="jsonl",
            physical_names=frozenset(c.physical_name for c in columns),
        ),
        (),
    )
