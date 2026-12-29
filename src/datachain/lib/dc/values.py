import sys
from collections.abc import Iterator, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any, get_args, get_origin

from datachain.data_storage.codec import (
    encode_scalar_arrow_column,
    encode_utc_timestamp_column,
)
from datachain.lib.convert.flatten import flatten_value
from datachain.lib.convert.values_to_tuples import (
    infer_and_validate_values,
    values_to_tuples,
)
from datachain.lib.data_model import dict_to_data_model, unwrap_optional
from datachain.lib.dc.records import (
    create_records_dataset,
    maybe_create_arrow_dataset,
)
from datachain.lib.dc.utils import OutputType
from datachain.query import Session

if TYPE_CHECKING:
    import pyarrow as pa
    from typing_extensions import ParamSpec

    from datachain.lib.data_model import DataType

    from .datachain import DataChain

    P = ParamSpec("P")

_ARROW_SCALARS = frozenset({str, int, float, bool, bytes, datetime})
_ARROW_VALUES_MIN_ROWS = 1000


def _unwrap_supported_type(anno: Any) -> tuple[type, bool, bool] | None:
    """Return ``(scalar_type, is_list, is_optional)`` if supported by Arrow
    ingestion, else ``None``.
    """
    inner, is_opt = unwrap_optional(anno)
    if inner in _ARROW_SCALARS:
        return inner, False, is_opt
    if get_origin(inner) is list:
        args = get_args(inner)
        if len(args) == 1 and args[0] in _ARROW_SCALARS:
            return args[0], True, is_opt
    return None


def _py_types_ok(kinds: set[type], scalar_type: type) -> bool:
    if scalar_type is datetime:
        return all(t is type(None) or issubclass(t, datetime) for t in kinds)
    allowed = (
        {float, int, type(None)} if scalar_type is float else {scalar_type, type(None)}
    )
    return kinds <= allowed


def _encode_scalar_values(
    arr: "pa.Array", scalar_type: type, *, fill_float_nan: bool
) -> "pa.Array | None":
    from datachain.lib.arrow_io import fill_non_nullable_float

    encoded = (
        encode_utc_timestamp_column(arr, floor_ns=True)
        if scalar_type is datetime
        else encode_scalar_arrow_column(scalar_type, arr)
    )
    if encoded is None:
        return None
    if fill_float_nan:
        encoded = fill_non_nullable_float(encoded)
    return encoded


def _list_values_to_arrow(vals: Sequence, scalar_type: type) -> "pa.Array | None":
    import pyarrow as pa

    from datachain.lib.arrow_io import map_list_values

    if not all(el is None or isinstance(el, list) for el in vals):
        return None
    inner_kinds = {type(x) for el in vals if el is not None for x in el}
    if not _py_types_ok(inner_kinds, scalar_type):
        return None
    arr = pa.array(vals, from_pandas=False)
    if pa.types.is_null(arr.type):
        elem = _encode_scalar_values(pa.nulls(0), scalar_type, fill_float_nan=False)
        return None if elem is None else arr.cast(pa.list_(elem.type))
    if not (pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type)):
        return None
    return map_list_values(
        arr,
        lambda v: _encode_scalar_values(v, scalar_type, fill_float_nan=False),
        recursive=False,
    )


def _values_to_arrow(
    fr_map: dict[str, Sequence],
    output: dict[str, "DataType"],
    *,
    allow_float_null: bool = False,
) -> "pa.Table | None":
    import pyarrow as pa

    arrays: list[Any] = []
    names = list(output)
    for name in names:
        if (spec := _unwrap_supported_type(output[name])) is None:
            return None
        scalar_type, is_list, is_opt = spec
        vals = fr_map[name]
        try:
            if is_list:
                arr = _list_values_to_arrow(vals, scalar_type)
            else:
                if not (
                    isinstance(vals, range) and scalar_type in (int, float)
                ) and not _py_types_ok(set(map(type, vals)), scalar_type):
                    return None
                arr = _encode_scalar_values(
                    pa.array(vals, from_pandas=False),
                    scalar_type,
                    fill_float_nan=scalar_type is float
                    and not is_opt
                    and not allow_float_null,
                )
        except (pa.ArrowException, TypeError, ValueError, OverflowError):
            return None
        if arr is None:
            return None
        arrays.append(arr)
    return pa.Table.from_arrays(arrays, names=names)


def read_values(
    *,
    session: Session | None = None,
    settings: dict | None = None,
    in_memory: bool = False,
    output: OutputType = None,
    column: str = "",
    **fr_map: Sequence,
) -> "DataChain":
    """Generate chain from lists of values, one list per signal.

    All values are held in memory. For large data, use `read_records()`.

    Parameters:
        session: Session to use for the chain.
        settings: Settings to use for the chain.
        in_memory: If True, the chain uses the in-memory session, so what it
            saves is gone when the process exits. Defaults to False.
        output: Signal types as a dictionary of names to types, covering every
            signal. Omit to infer each type from the values: a `None` among them
            makes the type optional, e.g. `float | None`.
        column: Created column name. Signals are nested under it, e.g. `fib`
            becomes `row.fib` with `column="row"`.
        fr_map: Signals as keyword arguments, each a list of values. All lists
            must have the same length. Values can be str, int, float, bool, bytes,
            datetime, lists, dicts, DataModel objects or `None`.

    Example:
        Create a chain with one signal:
        ```py
        import datachain as dc

        chain = dc.read_values(fib=[1, 2, 3, 5, 8])
        ```

        Create several signals, with one value per row in each list:
        ```py
        chain = dc.read_values(name=["cat.jpg", "dog.jpg"], size=[1024, 2048])
        ```

        `None` marks a missing value:
        ```py
        chain = dc.read_values(score=[0.5, None])  # score: float | None
        ```

        Declare the types when the values can't show them, e.g. all missing:
        ```py
        from datetime import datetime

        chain = dc.read_values(
            id=[1, 2],
            seen=[None, None],
            output={"id": int, "seen": datetime | None},
        )
        ```

        Store DataModel objects, with each field in its own column:
        ```py
        class Point(dc.DataModel):
            x: int
            y: int

        chain = dc.read_values(point=[Point(x=1, y=2), Point(x=3, y=4)])
        chain.to_values("point.x")  # [1, 3]
        ```

        Nest all signals under one column:
        ```py
        chain = dc.read_values(fib=[1, 2, 3], odd=[True, False, True], column="row")
        chain.to_values("row.fib")  # [1, 2, 3]
        ```
    """
    resolved_output, length = infer_and_validate_values(output, **fr_map)
    if length > 0 and (length >= _ARROW_VALUES_MIN_ROWS or "pyarrow" in sys.modules):
        session_obj = Session.get(session, in_memory=in_memory)
        if (
            session_obj.catalog.warehouse.supports_arrow_ingestion
            and (
                arrow_table := _values_to_arrow(
                    fr_map, resolved_output, allow_float_null=bool(column)
                )
            )
            is not None
            and (
                chain := maybe_create_arrow_dataset(
                    arrow_table,
                    resolved_output,
                    column=column,
                    session=session_obj,
                    settings=settings,
                    in_memory=in_memory,
                )
            )
            is not None
        ):
            return chain

    tuple_type, resolved_output, tuples = values_to_tuples(resolved_output, **fr_map)
    if column:
        rows = tuples if len(fr_map) > 1 else [(v,) for v in tuples]
        # The UDF stores tuples as they are, so rows are flattened here.
        tuples = [_flat_row(r, resolved_output) for r in rows]  # type: ignore[arg-type]
        resolved_output = {column: dict_to_data_model(column, resolved_output)}  # type: ignore[arg-type]

    def _func_fr() -> Iterator[tuple_type]:  # type: ignore[valid-type]
        yield from tuples

    _func_fr.__name__ = "read_values"

    # Seed for .gen() iteration. content_hash=None because hash_callable
    # doesn't capture _func_fr's closure (which holds `tuples`) — auto-hashing
    # the seed would collide every read_values() call saved under the same
    # name. Drop this once hash_callable becomes closure-aware.
    chain = create_records_dataset(
        [{"seed": 0}],
        schema={"seed": int},
        content_hash=None,
        session=session,
        settings=settings,
        in_memory=in_memory,
    )
    return chain.gen(_func_fr, output=resolved_output)


def _flat_row(values: tuple, output: dict[str, "DataType"]) -> tuple:
    return tuple(
        v
        for value, typ in zip(values, output.values(), strict=True)
        for v in flatten_value(value, typ)
    )
