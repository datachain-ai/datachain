"""Static uniform-schema Parquet planner for warehouse-native ingestion.

Dialect-neutral: produces an O(columns) ``ParquetPlan`` shared by DuckDB (CLI)
and ClickHouse (Studio). Performs zero extra I/O and stores no per-file state.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, get_args, get_origin

import pyarrow as pa

from datachain.lib.data_model import is_chain_type
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.utils import normalize_col_names
from datachain.sql import types as dc_types

if TYPE_CHECKING:
    from datachain.lib.arrow import ArrowGenerator

# Hive SQL types supported natively -> (Arrow type, Python kind).
HIVE_TYPE_SPECS: tuple[tuple[type[dc_types.SQLType], pa.DataType, type], ...] = (
    (dc_types.String, pa.string(), str),
    (dc_types.Int64, pa.int64(), int),
    (dc_types.Int32, pa.int64(), int),
    (dc_types.Float64, pa.float64(), float),
    (dc_types.Boolean, pa.bool_(), bool),
)


def hive_type_spec(sql_t: dc_types.SQLType) -> tuple[pa.DataType, type] | None:
    for cls, pa_t, py_t in HIVE_TYPE_SPECS:
        if isinstance(sql_t, cls):
            return pa_t, py_t
    return None


@dataclass(frozen=True)
class ParquetColumn:
    """One output column mapped from a physical Parquet or Hive column."""

    name: str
    physical_name: str
    sql_type: dc_types.SQLType
    needs_cast: bool = False


@dataclass(frozen=True)
class ParquetPlan:
    """O(columns) plan for uniform-schema warehouse-native Parquet ingestion."""

    columns: tuple[ParquetColumn, ...]
    hive: tuple[ParquetColumn, ...]
    stored_rand: bool = False
    source_col_name: str | None = None
    schemas_checked: bool = True
    physical_names: frozenset[str] = frozenset()


def has_case_collision(names: Sequence[str]) -> bool:
    return len({n.lower() for n in names}) != len(names)


def scan_cast_required(pt: pa.DataType, sql_t: dc_types.SQLType) -> bool | None:  # noqa: PLR0911
    """Return ``None`` if ``pt`` cannot map cleanly to ``sql_t`` in native SQL,
    else whether an explicit SQL ``CAST`` is needed to preserve Arrow semantics."""
    t = pa.types
    if isinstance(sql_t, dc_types.Array):
        if not (t.is_list(pt) or t.is_large_list(pt) or t.is_fixed_size_list(pt)):
            return None
        inner = scan_cast_required(pt.value_type, sql_t.item_type)
        return None if inner is None else (t.is_fixed_size_list(pt) or inner)
    if isinstance(sql_t, dc_types.Boolean):
        return False if t.is_boolean(pt) else None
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
    if isinstance(sql_t, dc_types.UInt32):
        ok = t.is_uint8(pt) or t.is_uint16(pt) or t.is_uint32(pt)
        return (not t.is_uint32(pt)) if ok else None
    if isinstance(sql_t, dc_types.UInt64):
        return (not t.is_uint64(pt)) if t.is_unsigned_integer(pt) else None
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
        if args and (
            pa.types.is_list(pt)
            or pa.types.is_large_list(pt)
            or pa.types.is_fixed_size_list(pt)
        ):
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
    return any(
        not any(getattr(model, attr, None) is getattr(b, attr, None) for b in bases)
        for attr in ("model_post_init", "__init__", "__new__")
    )


def _check_static_eligibility(
    gen: "ArrowGenerator", *, is_dc: bool, column: str
) -> tuple[str, ...]:
    from datachain.lib.arrow import _is_value_preserving_model, get_datachain_schema

    reasons: list[str] = []
    if gen.kwargs.get("format") != "parquet":
        reasons.append(f"non-parquet format {gen.kwargs.get('format')!r} is not native")
    if gen.nrows is not None:
        reasons.append("nrows limit is not supported natively")
    if getattr(gen, "delta_key", None):
        reasons.append("delta reads are not supported natively yet")
    if column:
        reasons.append("nested column= output is not supported natively")
    if (part := gen.kwargs.get("partitioning")) not in (None, "hive"):
        reasons.append(f"custom partitioning {part!r} is not supported natively")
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
) -> tuple[list[ParquetColumn], list[ParquetColumn], tuple[str, ...]]:
    from datachain.lib.arrow import _user_names

    db_cols: dict[str, Any] = {
        c.name: c.type
        for c in SignalSchema(dict(data_out)).db_signals(as_columns=True)
        if not isinstance(c, str)
    }
    phys_names = set(phys.names)
    hive_names = set(full_schema.names) - phys_names
    norm_to_raw = normalize_col_names(full_schema.names)
    out_keys = list(data_out.keys())
    user_names = _user_names(full_schema)

    if len(read_names) == len(out_keys):
        source_names: Sequence[str] | None = read_names
    elif positional_output and len(user_names) == len(out_keys):
        source_names = user_names
    else:
        source_names = None

    columns: list[ParquetColumn] = []
    hive_cols: list[ParquetColumn] = []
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
        if raw_name in hive_names:
            hive_pt = full_schema.field(raw_name).type
            hive_ok = hive_type_spec(sql_t) is not None and (
                scan_cast_required(hive_pt, sql_t) is not None
                or (
                    isinstance(sql_t, dc_types.Boolean)
                    and pa.types.is_integer(hive_pt)
                )
            )
            if not hive_ok:
                return [], [], (f"unsupported Hive column type {sql_t!r}",)
            hive_cols.append(
                ParquetColumn(name=out_key, physical_name=raw_name, sql_type=sql_t)
            )
        elif raw_name in phys_names:
            pt = phys.field(raw_name).type
            needs_cast = scan_cast_required(pt, sql_t)
            if needs_cast is None:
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
            columns.append(
                ParquetColumn(
                    name=out_key,
                    physical_name=raw_name,
                    sql_type=sql_t,
                    needs_cast=needs_cast,
                )
            )
        else:
            return [], [], (f"column {raw_name!r} not in physical or Hive schema",)

    if has_case_collision([c.name for c in columns] + [h.name for h in hive_cols]):
        return [], [], ("case-insensitive output column collision",)
    return columns, hive_cols, ()


def plan_native_parquet(  # noqa: PLR0911
    gen: "ArrowGenerator",
    out: Mapping[str, Any],
    full_schema: pa.Schema | None,
    *,
    first_physical_schema: pa.Schema | None,
    is_dc: bool,
    uniform: bool = True,
    schemas_checked: bool = True,
    null_free: set[str] | None = None,
    positional_output: bool = False,
    column: str = "",
) -> tuple[ParquetPlan | None, tuple[str, ...]]:
    """Build an O(columns) ``ParquetPlan`` from ``tabular_generator`` outputs."""
    from datachain.lib.arrow import ArrowRow, SysRand

    if reasons := _check_static_eligibility(gen, is_dc=is_dc, column=column):
        return None, reasons
    if not uniform:
        return None, ("heterogeneous Parquet schemas require Python reader",)

    phys = first_physical_schema
    if full_schema is None or phys is None:
        return None, ("missing physical Parquet schema",)
    if (full_schema.metadata or {}).get(b"huggingface") or (
        phys.metadata or {}
    ).get(b"huggingface"):
        return None, ("HuggingFace metadata requires Python reader",)
    if has_case_collision(phys.names):
        return None, ("case-insensitive physical column collision",)

    first_k = next(iter(out), None)
    source_col = (
        first_k
        if gen.source and first_k is not None and out[first_k] is ArrowRow
        else None
    )
    data_out = {k: v for k, v in out.items() if k != source_col and v is not SysRand}
    if not data_out:
        return None, ("no data columns to scan",)

    columns, hive_cols, err = _build_columns_and_hive(
        data_out,
        full_schema,
        phys,
        list(gen.columns or ()),
        null_free=null_free or set(),
        positional_output=positional_output,
    )
    if err:
        return None, err

    phys_names = frozenset(phys.names)
    if hive_cols and any(n.lower() == "__dc_fn" for n in phys_names):
        return None, ("physical column '__dc_fn' conflicts with Hive scan",)

    stored_rand = False
    if is_dc and any(v is SysRand for v in out.values()):
        if "sys.rand" not in phys_names or not pa.types.is_int64(
            phys.field("sys.rand").type
        ):
            return None, ("stored sys.rand must be int64 for native Parquet scan",)
        stored_rand = True

    return (
        ParquetPlan(
            columns=tuple(columns),
            hive=tuple(hive_cols),
            stored_rand=stored_rand,
            source_col_name=source_col,
            schemas_checked=schemas_checked,
            physical_names=phys_names,
        ),
        (),
    )
