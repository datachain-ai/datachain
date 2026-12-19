import random
from collections.abc import Callable, Iterable, Iterator, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any, get_args, get_origin
from uuid import uuid4

import sqlalchemy as sa
from attrs import evolve, field, frozen
from pydantic import BaseModel

from datachain.data_storage.codec import (
    encode_scalar_arrow_column,
    encode_utc_timestamp_column,
)
from datachain.error import RowEncodeError, UdfError
from datachain.lib.convert.flatten import classify_field, flatten_value, union_layout
from datachain.lib.convert.values_to_tuples import (
    infer_and_validate_values,
    values_to_tuples,
)
from datachain.lib.data_model import dict_to_data_model, unwrap_optional
from datachain.lib.dc.records import _validate_schema, maybe_create_arrow_dataset
from datachain.lib.dc.utils import OutputType, Sys
from datachain.lib.model_store import ModelStore
from datachain.lib.schema.codec import resolve_compat_annotation
from datachain.lib.schema.graph import validate_signal_names
from datachain.lib.settings import Settings
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.udf import output_value_error
from datachain.lib.utils import DataChainParamsError
from datachain.query import Session
from datachain.query.dataset import DatasetQuery, Step, step_result
from datachain.query.schema_sql import schema_columns
from datachain.telemetry import telemetry

if TYPE_CHECKING:
    import pyarrow as pa

    from datachain.catalog import Catalog
    from datachain.lib.data_model import DataType
    from datachain.query.dataset import QueryGenerator, QueryState, StepResult

    from .datachain import DataChain


@frozen(eq=False)
class _ValuesStep(Step):
    catalog: "Catalog"
    rows_fn: Callable[[], Iterable[tuple]]
    signal_schema: SignalSchema
    columns: tuple[sa.Column, ...]
    chunk: tuple[int, int] | None = None
    _id: str = field(factory=lambda: uuid4().hex)

    def with_chunk(self, index: int, total: int) -> "_ValuesStep":
        return evolve(self, chunk=(index, total))

    def _infer_sql_types(self, cols: dict[str, Any]) -> dict[str, Any]:
        return {
            c.name: st
            for c in self.columns
            if (st := self._to_sql_type(c.type)) is not None
        }

    def apply(
        self,
        query_generator: "QueryGenerator",
        temp_tables: list[str],
        state: "QueryState",
        **kwargs,
    ) -> "StepResult":
        warehouse = self.catalog.warehouse
        table_name = warehouse.temp_table_name()
        names = [c.name for c in self.columns]
        ncols = len(names)
        codec = warehouse.row_codec(self.columns)
        table = warehouse.create_dataset_rows_table(table_name, columns=self.columns)
        temp_tables.append(table_name)
        rng = random.Random(self._id)  # noqa: S311

        def _encode_rows() -> Iterator[tuple]:
            for row in self.rows_fn():
                if len(row) != ncols:
                    raise UdfError(
                        f"Expected {ncols} values for columns {names}, got {len(row)}"
                    )
                yield (*codec.encode(row), rng.getrandbits(63))

        try:
            warehouse.insert_stored_rows(table, [*names, "sys__rand"], _encode_rows())
        except RowEncodeError as exc:
            raise output_value_error(exc, names, self.signal_schema) from exc.__cause__

        def _select(*cols):
            q = sa.select(*cols).select_from(table)
            if self.chunk is not None:
                index, total = self.chunk
                q = q.where(table.c.sys__id % total == index)
            return q

        return step_result(_select, table.columns)

    def hash_inputs(self) -> str:
        return f"{self._id}:{self.chunk}" if self.chunk is not None else self._id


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
        if (
            not is_opt
            and not allow_float_null
            and (is_list or scalar_type is not float)
            and arr.null_count > 0
        ):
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
    from .datachain import DataChain

    validate_signal_names([column] if column else fr_map, allow_sys=False)
    if isinstance(output, dict) and not column:
        validate_signal_names(output, allow_sys=False)

    resolved_output, length = infer_and_validate_values(output, **fr_map)
    fr_map = {
        k: v if isinstance(v, (tuple, range)) else list(v) for k, v in fr_map.items()
    }
    if (
        length >= _ARROW_VALUES_MIN_ROWS
        and (
            chain := maybe_create_arrow_dataset(
                lambda: (
                    (tbl, resolved_output)
                    if (
                        tbl := _values_to_arrow(
                            fr_map, resolved_output, allow_float_null=bool(column)
                        )
                    )
                    is not None
                    else None
                ),
                column=column,
                session=session,
                settings=settings,
                in_memory=in_memory,
            )
        )
        is not None
    ):
        return chain

    _, flat_schema, tuples = values_to_tuples(resolved_output, **fr_map)
    flat_schema = {k: resolve_compat_annotation(v) for k, v in flat_schema.items()}
    needs_flatten = bool(column) or any(
        union_layout(t) is not None or classify_field(t).is_model
        for t in flat_schema.values()
    )
    multi = len(fr_map) > 1

    def _iter_rows() -> Iterable[tuple]:
        raw = tuples if multi else ((v,) for v in tuples)
        if needs_flatten:
            return (_flat_row(r, flat_schema, declared=bool(output)) for r in raw)
        return raw

    _validate_schema(flat_schema)
    schema = (
        {column: dict_to_data_model(column, flat_schema)} if column else flat_schema
    )

    session = Session.get(session, in_memory=in_memory)
    signal_schema = SignalSchema(schema)
    signal_schema.validate(allow_sys=False, with_sys=True)
    columns = tuple(
        sa.Column(c.name, c.type)  # type: ignore[union-attr]
        for c in schema_columns(signal_schema)
    )
    step = _ValuesStep(session.catalog, _iter_rows, signal_schema, columns)
    query = DatasetQuery(steps=[step], session=session, in_memory=in_memory)
    _settings = Settings(**settings) if settings else Settings()
    telemetry.send_event_once("class", "datachain_init", source="temp")
    return DataChain(query, _settings, SignalSchema({"sys": Sys}) | signal_schema)


def _flat_row(values: tuple, output: dict[str, "DataType"], *, declared: bool) -> tuple:
    row: list = []
    for value, (name, typ) in zip(values, output.items(), strict=True):
        model = classify_field(typ).inner
        if (
            type(value) is not model
            and isinstance(value, BaseModel)
            and ModelStore.is_pydantic(model)
        ):
            cls = resolve_compat_annotation(type(value))
            # A subclass is cut to a declared type, not to one inferred from a value.
            if cls.model_fields.keys() != model.model_fields.keys() and not (
                declared and isinstance(value, model)
            ):
                raise DataChainParamsError(
                    f"Expected model value of type {model.__name__} for signal "
                    f"{name!r}, got {type(value).__name__}"
                )
        row.extend(flatten_value(value, typ))
    return tuple(row)
