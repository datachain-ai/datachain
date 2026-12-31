import random
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING
from uuid import uuid4

import sqlalchemy as sa
from attrs import evolve, field, frozen

from datachain.error import RowEncodeError
from datachain.lib.convert.flatten import classify_field, flatten_value, union_layout
from datachain.lib.convert.values_to_tuples import values_to_tuples
from datachain.lib.data_model import dict_to_data_model
from datachain.lib.dc.records import _validate_schema
from datachain.lib.dc.utils import OutputType, Sys
from datachain.lib.settings import Settings
from datachain.lib.signal_schema import SignalSchema, _resolve_compat_annotation
from datachain.lib.udf import UdfError, output_value_error
from datachain.lib.utils import assert_unique_export_columns
from datachain.query import Session
from datachain.query.dataset import DatasetQuery, Step, step_result
from datachain.query.schema import DEFAULT_DELIMITER
from datachain.telemetry import telemetry

if TYPE_CHECKING:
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

    _, flat_schema, tuples = values_to_tuples(output, **fr_map)
    flat_schema = {k: _resolve_compat_annotation(v) for k, v in flat_schema.items()}
    needs_flatten = bool(column) or any(
        union_layout(t) is not None or classify_field(t).is_model
        for t in flat_schema.values()
    )
    multi = len(fr_map) > 1

    def _iter_rows() -> Iterable[tuple]:
        raw = tuples if multi else ((v,) for v in tuples)
        if needs_flatten:
            return (_flat_row(r, flat_schema) for r in raw)
        return raw

    _validate_schema(flat_schema)
    schema = (
        {column: dict_to_data_model(column, flat_schema)} if column else flat_schema
    )

    session = Session.get(session, in_memory=in_memory)
    signal_schema = SignalSchema(schema)
    assert_unique_export_columns(
        [c.split(DEFAULT_DELIMITER) for c in signal_schema.db_signals()],
        DEFAULT_DELIMITER,
    )
    columns = tuple(
        sa.Column(c.name, c.type)  # type: ignore[union-attr]
        for c in signal_schema.db_signals(as_columns=True)
    )
    step = _ValuesStep(session.catalog, _iter_rows, signal_schema, columns)
    query = DatasetQuery(steps=[step], session=session, in_memory=in_memory)
    _settings = Settings(**settings) if settings else Settings()
    telemetry.send_event_once("class", "datachain_init", source="temp")
    return DataChain(query, _settings, SignalSchema({"sys": Sys}) | signal_schema)


def _flat_row(values: tuple, output: dict[str, "DataType"]) -> tuple:
    return tuple(
        v
        for value, typ in zip(values, output.values(), strict=True)
        for v in flatten_value(value, typ)
    )
