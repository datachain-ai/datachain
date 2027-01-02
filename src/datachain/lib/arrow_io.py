"""PyArrow/pandas conversion helpers for ``DataChain`` export and ingestion."""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd
    import pyarrow as pa


def sql_scalar_to_arrow(sql_type: Any, *, sized: bool = True) -> "pa.DataType | None":
    """Map a scalar DataChain ``SQLType`` (class or instance) to its Arrow type."""
    import pyarrow as pa

    from datachain.sql import types as dc_types

    key = sql_type if isinstance(sql_type, type) else type(sql_type)
    mapping: dict[Any, Any] = {
        dc_types.String: pa.string(),
        dc_types.Boolean: pa.bool_(),
        dc_types.Int64: pa.int64(),
        dc_types.Float: pa.float64(),
        dc_types.DateTime: pa.timestamp("us", tz="UTC"),
        dc_types.Binary: pa.binary(),
    }
    if sized:
        mapping.update(
            {
                dc_types.Int: pa.int64(),
                dc_types.Int32: pa.int32(),
                dc_types.UInt32: pa.uint32(),
                dc_types.UInt64: pa.uint64(),
                dc_types.Float32: pa.float32(),
                dc_types.Float64: pa.float64(),
            }
        )
    return mapping.get(key)


def map_list_values(
    col: Any, fn: Callable[[Any], Any], *, recursive: bool = True
) -> Any:
    """Apply ``fn`` to leaf values inside a list/large-list Array or ChunkedArray."""
    import pyarrow as pa
    import pyarrow.compute as pc

    def _apply(arr: Any) -> Any:
        if pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type):
            values, offsets = arr.values, arr.offsets
            if len(arr):
                start, end = offsets[0].as_py(), offsets[-1].as_py()
                if start != 0 or end != len(values):
                    values = values.slice(start, end - start)
                    if start:
                        offsets = pc.subtract(
                            offsets, pa.scalar(start, type=offsets.type)
                        )
            elif len(values):
                values = values.slice(0, 0)
                offsets = pa.array([0], type=offsets.type)
            inner = _apply(values) if recursive else fn(values)
            if inner is None:
                return None
            cls = (
                pa.LargeListArray if pa.types.is_large_list(arr.type) else pa.ListArray
            )
            return cls.from_arrays(offsets, inner, mask=arr.is_null())
        return fn(arr)

    if isinstance(col, pa.ChunkedArray):
        chunks = [_apply(c) for c in col.chunks]
        if any(c is None for c in chunks):
            return None
        if not chunks:
            empty = _apply(pa.array([], type=col.type))
            return None if empty is None else pa.chunked_array([], type=empty.type)
        return pa.chunked_array(chunks)
    return _apply(col)


def fill_non_nullable_float(col: Any, *, nullable: bool = False) -> Any:
    """Cast to float if needed and replace NULLs with NaN when non-nullable."""
    import pyarrow as pa
    import pyarrow.compute as pc

    if not pa.types.is_floating(col.type):
        col = col.cast(pa.float64())
    if not nullable and col.null_count:
        col = pc.fill_null(col, pa.scalar(float("nan"), type=col.type))
    return col


def _is_arrow_binary(t: Any) -> bool:
    import pyarrow as pa

    return (
        pa.types.is_binary(t)
        or pa.types.is_large_binary(t)
        or pa.types.is_fixed_size_binary(t)
    )


def _array_leaf(sql_type: Any) -> Any:
    from datachain.sql import types as dc_types

    while isinstance(sql_type, dc_types.Array):
        sql_type = sql_type.item_type
    return sql_type


def _normalize_arrow_ts(col: Any, tz: str) -> Any:
    from datachain.data_storage.codec import (
        decode_datetime,
        encode_utc_timestamp_column,
        normalize_utc_datetime,
    )

    if (
        norm := encode_utc_timestamp_column(col, tz=tz, floor_ns=True, allow_date=True)
    ) is not None:
        return norm
    import pyarrow as pa

    return pa.array(
        [
            None if v is None else normalize_utc_datetime(decode_datetime(v))
            for v in col.to_pylist()
        ],
        type=pa.timestamp("us", tz=tz),
    )


def _normalize_array_ts(col: Any, tz: str) -> Any:
    import pyarrow as pa

    return map_list_values(
        col, lambda a: a if pa.types.is_null(a.type) else _normalize_arrow_ts(a, tz)
    )


def _cast_decimal_int64(col: Any) -> Any | None:
    import pyarrow as pa

    try:
        return col.cast(pa.int64())
    except pa.ArrowException:
        return None


def _map_non_null(col: Any, fn: Callable[[Any], Any]) -> list[Any]:
    return [None if v is None else fn(v) for v in col.to_pylist()]


def arrow_col_to_pylist(col: Any, sql_type: Any) -> list[Any]:  # noqa: PLR0911
    import pyarrow as pa

    from datachain.data_storage.codec import (
        base_decode,
        decode_binary,
        decode_bool,
        decode_datetime,
        decode_json,
        normalize_utc_datetime,
    )
    from datachain.sql import types as dc_types

    if isinstance(sql_type, dc_types.JSON):
        return _map_non_null(col, decode_json)
    if isinstance(sql_type, dc_types.Array):
        leaf = _array_leaf(sql_type)
        if isinstance(leaf, dc_types.JSON):

            def _json_dec(t: Any) -> Any:
                return base_decode(t, _json_dec)

            dec = _json_dec(sql_type)
            return _map_non_null(col, dec) if dec else col.to_pylist()
        if isinstance(leaf, dc_types.DateTime):
            try:
                return _normalize_array_ts(col, "+00:00").to_pylist()
            except pa.ArrowException:

                def _dt_dec(t: Any) -> Any:
                    if isinstance(t, dc_types.DateTime):
                        return lambda v: normalize_utc_datetime(decode_datetime(v))
                    return base_decode(t, _dt_dec)

                dec = _dt_dec(sql_type)
                return _map_non_null(col, dec) if dec else col.to_pylist()
        return col.to_pylist()
    if isinstance(sql_type, dc_types.DateTime):
        return _normalize_arrow_ts(col, "+00:00").to_pylist()
    if isinstance(sql_type, dc_types.Float):
        return fill_non_nullable_float(
            col, nullable=getattr(sql_type, "dc_nullable", False)
        ).to_pylist()
    if isinstance(sql_type, dc_types.Int) and pa.types.is_decimal(col.type):
        casted = _cast_decimal_int64(col)
        return casted.to_pylist() if casted is not None else _map_non_null(col, int)
    if isinstance(sql_type, dc_types.Boolean) and not pa.types.is_boolean(col.type):
        return _map_non_null(col, decode_bool)
    if isinstance(sql_type, dc_types.Binary) and not _is_arrow_binary(col.type):
        return _map_non_null(col, decode_binary)
    return col.to_pylist()


def normalize_export_col(col: Any, sql_type: Any) -> Any:  # noqa: PLR0911
    import pyarrow as pa
    import pyarrow.compute as pc

    from datachain.sql import types as dc_types

    if isinstance(sql_type, dc_types.DateTime):
        return _normalize_arrow_ts(col, "UTC")
    if isinstance(sql_type, dc_types.JSON) and not isinstance(col.type, pa.JsonType):
        if not (pa.types.is_string(col.type) or pa.types.is_large_string(col.type)):
            col = col.cast(pa.string())
        return pc.if_else(pc.equal(col, ""), "{}", col).cast(pa.json_())
    if isinstance(sql_type, dc_types.Float):
        return fill_non_nullable_float(
            col, nullable=getattr(sql_type, "dc_nullable", False)
        )
    if isinstance(sql_type, dc_types.Int) and pa.types.is_decimal(col.type):
        return col if (casted := _cast_decimal_int64(col)) is None else casted
    if isinstance(sql_type, dc_types.Array):
        leaf = _array_leaf(sql_type)
        if isinstance(leaf, dc_types.DateTime):
            return _normalize_array_ts(col, "UTC")
        if isinstance(leaf, dc_types.JSON):
            return map_list_values(
                col,
                lambda a: (
                    pc.if_else(pc.equal(a, "null"), pa.scalar(None, type=a.type), a)
                    if pa.types.is_string(a.type) or pa.types.is_large_string(a.type)
                    else a
                ),
            )
    return col


def _export_arrow_type(sql_type: Any, *, in_list: bool = False) -> Any:
    import pyarrow as pa

    from datachain.sql import types as dc_types

    if isinstance(sql_type, dc_types.Array):
        return pa.list_(_export_arrow_type(sql_type.item_type, in_list=True))
    if isinstance(sql_type, dc_types.JSON):
        return pa.string() if in_list else pa.json_()
    return sql_scalar_to_arrow(sql_type) or pa.string()


def py_col_to_arrow(values: Sequence[Any], sql_type: Any) -> Any:
    import pyarrow as pa

    from datachain.data_storage.codec import to_json_text
    from datachain.sql import types as dc_types

    def _enc_json(st: Any, v: Any) -> Any:
        if v is None:
            return None
        if isinstance(st, dc_types.Array):
            return [_enc_json(st.item_type, x) for x in v]
        return to_json_text(v) if isinstance(st, dc_types.JSON) else v

    if sql_type is None:
        return pa.array(values, from_pandas=False)
    if isinstance(sql_type, dc_types.JSON):
        return pa.array(
            [None if v is None else to_json_text(v) for v in values],
            type=pa.string(),
            from_pandas=False,
        ).cast(pa.json_())
    if isinstance(sql_type, dc_types.Array) and isinstance(
        _array_leaf(sql_type), dc_types.JSON
    ):
        values = [_enc_json(sql_type, v) for v in values]
    return pa.array(values, type=_export_arrow_type(sql_type), from_pandas=False)


def _arrow_col_to_pandas_series(
    col: "pa.ChunkedArray",
    sql_type: Any,
    num_rows: int,
    *,
    coerce_ns: bool,
) -> Any:
    import pandas as pd
    import pyarrow as pa

    from datachain.sql import types as dc_types

    if col.null_count == num_rows and not (
        isinstance(sql_type, dc_types.Float)
        and not getattr(sql_type, "dc_nullable", False)
    ):
        res: Any = pd.Series([None] * num_rows, dtype=object)
    elif isinstance(sql_type, (dc_types.JSON, dc_types.Array)) or (
        isinstance(sql_type, dc_types.Binary) and not _is_arrow_binary(col.type)
    ):
        res = pd.Series(arrow_col_to_pylist(col, sql_type), dtype=object)
    elif isinstance(sql_type, dc_types.DateTime):
        norm = _normalize_arrow_ts(col, "UTC")
        if coerce_ns:
            try:
                res = norm.to_pandas(coerce_temporal_nanoseconds=True)
            except pa.ArrowInvalid:
                res = norm.to_pandas(coerce_temporal_nanoseconds=False)
        else:
            res = norm.to_pandas()
    elif isinstance(sql_type, dc_types.Float):
        if not pa.types.is_float64(col.type):
            col = col.cast(pa.float64())
        res = fill_non_nullable_float(
            col, nullable=getattr(sql_type, "dc_nullable", False)
        ).to_pandas()
    elif isinstance(sql_type, dc_types.Int):
        if pa.types.is_decimal(col.type):
            if (casted := _cast_decimal_int64(col)) is None:
                return pd.Series(arrow_col_to_pylist(col, sql_type), dtype=object)
            col = casted
        if col.null_count == 0 and (
            pa.types.is_int32(col.type) or pa.types.is_uint32(col.type)
        ):
            col = col.cast(pa.int64())
        res = col.to_pandas()
    elif isinstance(sql_type, dc_types.Boolean) and not pa.types.is_boolean(col.type):
        res = pd.Series(arrow_col_to_pylist(col, sql_type))
    else:
        res = col.to_pandas()
    return res


def arrow_table_to_pandas(
    tbl: "pa.Table",
    sql_types: Sequence[Any],
    columns: "list[str] | pd.MultiIndex",
    *,
    as_object: bool = False,
) -> "pd.DataFrame":
    import pandas as pd

    if as_object:
        rows_data: list[tuple[Any, ...]] = (
            list(
                zip(
                    *(
                        arrow_col_to_pylist(col, sql_t)
                        for col, sql_t in zip(tbl.columns, sql_types, strict=True)
                    ),
                    strict=True,
                )
            )
            if tbl.num_rows
            else []
        )
        df = pd.DataFrame(rows_data, columns=columns, dtype=object)
        df.where(pd.notna(df), None, inplace=True)
        return df

    if tbl.num_rows == 0:
        return pd.DataFrame(columns=columns)

    coerce_ns = int(pd.__version__.split(".", 1)[0]) < 3
    series_map = {
        idx: _arrow_col_to_pandas_series(
            col, sql_type, tbl.num_rows, coerce_ns=coerce_ns
        )
        for idx, (col, sql_type) in enumerate(zip(tbl.columns, sql_types, strict=True))
    }
    df = pd.DataFrame(series_map)
    df.columns = columns
    return df
