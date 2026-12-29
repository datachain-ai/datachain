from datetime import datetime
from typing import TYPE_CHECKING, Any, cast

from datachain.data_storage.codec import encode_utc_timestamp_column
from datachain.lib.convert.values_to_tuples import infer_type_from_sequence
from datachain.lib.dc.records import maybe_create_arrow_dataset
from datachain.query import Session

from .values import read_values

if TYPE_CHECKING:
    import pandas as pd
    import pyarrow as pa
    from typing_extensions import ParamSpec

    from datachain.lib.data_model import DataType

    from .datachain import DataChain

    P = ParamSpec("P")


def _opt_type(base: type, nullable: bool) -> "DataType":
    return cast("DataType", base | None if nullable else base)


def _normalize_arrow_series(arr: "pa.Array") -> "tuple[pa.Array, DataType] | None":
    import pyarrow as pa

    t = arr.type
    if pa.types.is_timestamp(t):
        norm = encode_utc_timestamp_column(arr, floor_ns=True)
        return (
            None if norm is None else (norm, _opt_type(datetime, bool(norm.null_count)))
        )
    for check, target, py_t in (
        (pa.types.is_floating, pa.float64(), float),
        (pa.types.is_boolean, pa.bool_(), bool),
        (pa.types.is_integer, pa.int64(), int),
        (
            lambda x: pa.types.is_string(x) or pa.types.is_large_string(x),
            pa.large_string(),
            str,
        ),
    ):
        if check(t):
            if t != target:
                arr = arr.cast(target)
            return arr, _opt_type(py_t, bool(arr.null_count))
    return None


def _series_to_arrow(series: "pd.Series") -> "tuple[pa.Array, DataType] | None":  # noqa: PLR0911
    import numpy as np
    import pandas as pd
    import pyarrow as pa

    dtype = series.dtype
    try:
        if isinstance(dtype, np.dtype):
            kind = dtype.kind
            if kind in ("f", "i", "u", "b"):
                np_arr = series.to_numpy(
                    dtype=np.float64 if kind == "f" else None, copy=False
                )
                arrow_t, py_t = (
                    (pa.float64(), float)
                    if kind == "f"
                    else (pa.bool_(), bool)
                    if kind == "b"
                    else (pa.int64(), int)
                )
                arr = pa.array(
                    np_arr,
                    type=None if kind in ("i", "u") else arrow_t,
                    from_pandas=False,
                )
                return (arr if arr.type == arrow_t else arr.cast(arrow_t)), py_t
            if kind == "O":
                inferred = pd.api.types.infer_dtype(series, skipna=True)
                if inferred in ("empty", "string"):
                    arr = (
                        pa.nulls(len(series), type=pa.string())
                        if inferred == "empty"
                        else pa.array(series, type=pa.large_string(), from_pandas=True)
                    )
                    return arr, _opt_type(str, bool(arr.null_count))
                return None
            return (
                _normalize_arrow_series(pa.array(series, from_pandas=True))
                if kind == "M"
                else None
            )
        if isinstance(dtype, pd.ArrowDtype):
            return _normalize_arrow_series(series.array._pa_array.combine_chunks())
        if isinstance(dtype, pd.CategoricalDtype):
            if len(dtype.categories) == 0:
                return pa.nulls(len(series), type=pa.string()), _opt_type(str, True)
            if pd.api.types.is_string_dtype(dtype.categories):
                arr = pa.array(series, from_pandas=True).dictionary_decode()
                return arr, _opt_type(str, bool(arr.null_count))
            return None
        if isinstance(dtype, pd.DatetimeTZDtype) or any(
            fn(dtype)
            for fn in (
                pd.api.types.is_float_dtype,
                pd.api.types.is_bool_dtype,
                pd.api.types.is_integer_dtype,
                pd.api.types.is_string_dtype,
            )
        ):
            return _normalize_arrow_series(pa.array(series, from_pandas=True))
    except (pa.ArrowException, TypeError, ValueError, OverflowError):
        return None
    return None


def _dataframe_to_arrow(
    columns: dict[str, "pd.Series"],
) -> "tuple[pa.Table, dict[str, DataType]] | None":
    import pyarrow as pa

    arrays: list[Any] = []
    output: dict[str, DataType] = {}
    for col_name, series in columns.items():
        if (conv := _series_to_arrow(series)) is None:
            return None
        arrays.append(conv[0])
        output[col_name] = conv[1]
    return pa.Table.from_arrays(arrays, names=list(output)), output


def read_pandas(  # type: ignore[override]
    df: "pd.DataFrame",
    *,
    session: Session | None = None,
    settings: dict | None = None,
    in_memory: bool = False,
    column: str = "",
) -> "DataChain":
    """Generate chain from pandas data-frame.

    Example:
        ```py
        import pandas as pd
        import datachain as dc

        df = pd.DataFrame({"fib": [1, 2, 3, 5, 8]})
        dc.read_pandas(df)
        ```
    """
    import pandas as pd

    from .utils import DatasetPrepareError

    def get_col_name(col):
        if isinstance(col, tuple):
            # Join tuple elements with underscore for MultiIndex columns
            return "_".join(map(str, col)).lower()
        # Handle regular string column names
        return str(col).lower()

    columns = {get_col_name(col): df[col] for col in df.columns}

    for c in columns:
        if not c.isidentifier():
            raise DatasetPrepareError(
                "",
                f"import from pandas error - '{c}' cannot be a column name",
            )

    if (
        len(df) > 0
        and columns
        and all(isinstance(s, pd.Series) for s in columns.values())
    ):
        session_obj = Session.get(session, in_memory=in_memory)
        if (
            session_obj.catalog.warehouse.supports_arrow_ingestion
            and (converted := _dataframe_to_arrow(columns)) is not None
            and (
                chain := maybe_create_arrow_dataset(
                    *converted,
                    column=column,
                    session=session_obj,
                    settings=settings,
                    in_memory=in_memory,
                )
            )
            is not None
        ):
            return chain

    fr_map = {c: _column_values(s) for c, s in columns.items()}
    output = {c: _column_type(s, fr_map[c], c) for c, s in columns.items()}

    return read_values(
        session=session,
        settings=settings,
        column=column,
        in_memory=in_memory,
        output=output,
        **fr_map,
    )


def _column_values(series: "pd.Series") -> list:
    import pandas as pd

    values = series.tolist()
    if series.dtype.kind == "f":
        # Float NaN is a value, so only NA becomes None.
        return [None if v is pd.NA else v for v in values]
    # Other columns mark missing values with NaN, NaT or NA.
    return [None if m else v for v, m in zip(values, series.isna(), strict=True)]


def _column_type(series: "pd.Series", values: list, signal_name: str) -> "DataType":
    typ = _KIND_TYPES.get(series.dtype.kind)
    if typ is None:
        return infer_type_from_sequence(values, signal_name)
    # Float NaN is a value, while NaT and NA are stored as None.
    return typ | None if None in values else typ  # type: ignore[return-value]


_KIND_TYPES = {"b": bool, "i": int, "u": int, "f": float, "M": datetime}
