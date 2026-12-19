import contextlib
import hashlib
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

import sqlalchemy
from pydantic import BaseModel

from datachain.error import RowEncodeError
from datachain.lib.convert.flatten import flatten_value
from datachain.lib.data_model import (
    DataType,
    dict_to_data_model,
    is_chain_type,
    validate_chain_type,
)
from datachain.lib.schema.codec import is_model_value
from datachain.lib.schema.graph import (
    SchemaGraph,
    SchemaNode,
    ascii_lower,
    presence_matches,
)
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.udf import output_value_error
from datachain.lib.utils import DataChainParamsError
from datachain.query import Session
from datachain.query.schema_sql import schema_columns

if TYPE_CHECKING:
    import pyarrow as pa

    from .datachain import DataChain


def _arm_probe_cols(arm: SchemaNode) -> tuple[str, ...]:
    if arm.is_leaf:
        return (arm.db_name,)

    def _walk(node: SchemaNode) -> Iterable[str]:
        for cur in node.data_children:
            if cur.tag_node is not None:
                yield cur.tag_node.db_name
            elif cur.is_leaf:
                yield cur.db_name
            else:
                yield from _walk(cur)

    return tuple(_walk(arm))


def _make_record_presence_inferrer(
    graph: SchemaGraph,
) -> Callable[[dict[str, Any]], None] | None:
    """Compile a per-record presence discriminator inferrer for ``read_records()``."""
    if not graph.tagged_roots:
        return None
    plan = [
        (
            node.tag_node.db_name,
            node.read_guards,
            [(node.guards[-1].arm_tag, _arm_probe_cols(node))]
            if node.kind == "optional_model"
            else [(arm.raw_name, _arm_probe_cols(arm)) for arm in node.data_children],
        )
        for node in reversed(graph.tagged_roots)
        if node.tag_node is not None
    ]

    def infer(flat: dict[str, Any]) -> None:
        for tc, enclosing, arms in plan:
            if tc in flat or any(
                enc_tc in flat and not presence_matches(flat[enc_tc], enc_arm)
                for enc_tc, enc_arm in enclosing
            ):
                continue
            for name, arm_leaves in arms:
                if any(flat.get(col) is not None for col in arm_leaves):
                    flat[tc] = name
                    break

    return infer


def _flatten_record(
    record: dict,
    plan: dict[str, tuple[Any, list[str], type[BaseModel] | None]],
    infer_tags: Callable[[dict[str, Any]], None] | None,
) -> dict:
    """Flatten model and union field values into their DB columns, e.g.
    {"person": Person(...)} -> {"person__name": "Alice", ...}. Plain scalars and
    already-flattened keys (e.g. "person__name") pass through unchanged.
    """
    flattened: dict[str, Any] = {}
    for key, value in record.items():
        if (entry := plan.get(key)) is not None:
            anno, db_columns, model_cls = entry
            if (
                model_cls is not None
                and value is not None
                and not is_model_value(value, model_cls)
            ):
                raise DataChainParamsError(
                    f"Expected model value of type {model_cls.__name__} for signal "
                    f"{key!r}, got {type(value).__name__}"
                )
            flattened.update(zip(db_columns, flatten_value(value, anno), strict=True))
        else:
            flattened[key] = value
    if infer_tags is not None:
        infer_tags(flattened)
    return flattened


def _flatten_plan(
    signal_schema: SignalSchema,
) -> dict[str, tuple[Any, list[str], type[BaseModel] | None]]:
    """Model and union signals mapped to ``(anno, db_cols, model_cls)``."""
    return {
        name: (
            root.typ,
            [n.db_name for n in root.iter_leaves()],
            root.model_cls,
        )
        for name, root in signal_schema.graph.roots.items()
        if not root.is_leaf
    }


def _content_hash(
    flat_records: Iterable[dict],
    signal_schema: SignalSchema,
) -> str:
    """Compute a deterministic content hash for a concrete batch of records.

    Records must be pre-flattened (no pydantic values). Stored as the
    temp-dataset version's `content_hash` so chains starting from
    materialized records (read_records, single-file read_storage) produce
    the same chain hash on identical inputs across runs — a precondition
    for checkpoint reuse.
    """
    # Sum per-record digests mod 2^256 so order doesn't matter but duplicates
    # don't cancel (XOR would: [r, r] would collide with []).
    modulus = 1 << 256
    combined = 0
    count = 0
    for rec in flat_records:
        h = hashlib.sha256()
        for k in sorted(rec):
            h.update(k.encode())
            h.update(b"\0")
            h.update(repr(rec[k]).encode())
            h.update(b"\0")
        combined = (combined + int.from_bytes(h.digest(), "big")) % modulus
        count += 1
    h = hashlib.sha256()
    h.update(signal_schema.hash().encode())
    h.update(b"\0")
    h.update(count.to_bytes(8, "big"))
    h.update(b"\0")
    h.update(combined.to_bytes(32, "big"))
    return h.hexdigest()


def _validate_schema(schema: dict[str, DataType]) -> None:
    for signal, anno in schema.items():
        validate_chain_type(anno)
        if not is_chain_type(anno):
            raise DataChainParamsError(
                f"schema type '{getattr(anno, '__name__', anno)}' of signal"
                f" {signal!r} is not supported"
            )


def _create_temp_dataset(
    schema: dict[str, DataType],
    content_hash: str | None,
    populate: Callable[
        [Any, Any, list[sqlalchemy.Column], str, str, SignalSchema], None
    ],
    *,
    session: Session | None = None,
    settings: dict | None = None,
    in_memory: bool = False,
    signal_schema: SignalSchema | None = None,
) -> "DataChain":
    from .datasets import read_dataset

    session = Session.get(session, in_memory=in_memory)
    catalog = session.catalog

    _validate_schema(schema)

    name = session.generate_temp_dataset_name()
    if signal_schema is None:
        from .utils import Sys

        signal_schema = SignalSchema(schema)
        signal_schema.validate(allow_sys=schema.get("sys") is Sys, with_sys=True)
    columns = [
        sqlalchemy.Column(c.name, c.type)  # type: ignore[union-attr]
        for c in schema_columns(signal_schema)
    ]

    dsr = catalog.create_dataset(
        name,
        catalog.metastore.default_project,
        columns=columns,
        feature_schema=signal_schema.serialize(include_sys=False),
        content_hash=content_hash,
    )

    warehouse = catalog.warehouse
    assert len(dsr.versions) == 1
    version = dsr.versions[0]
    dataset_version = version.version
    table_name = warehouse.dataset_table_name(dsr, dataset_version)

    try:
        populate(
            warehouse, version, columns, table_name, dataset_version, signal_schema
        )
        catalog.complete_dataset_version(dsr, dataset_version)
    except BaseException:
        with contextlib.suppress(Exception):
            catalog.release_reservation(dsr, dataset_version, version.job_id)
        raise

    return read_dataset(name=dsr.full_name, session=session, settings=settings)


def create_records_dataset(
    flat_records: Iterable[dict],
    schema: dict[str, DataType],
    content_hash: str | None,
    session: Session | None = None,
    settings: dict | None = None,
    in_memory: bool = False,
    signal_schema: SignalSchema | None = None,
) -> "DataChain":
    """Create a temp dataset from pre-flattened records with caller-supplied
    ``content_hash``. Pass ``content_hash=None`` to anchor identity on UUID
    only (used by ``read_values`` to opt out of content-derived hashing).
    """

    def _populate(
        warehouse: Any,
        version: Any,
        columns: list[sqlalchemy.Column],
        table_name: str,
        _dataset_version: str,
        signal_schema: SignalSchema,
    ) -> None:
        staging_name = f"{table_name}__{version.uuid[:8]}"
        names = [c.name for c in columns]
        known = set(names) | {c.name for c in warehouse.dataset_row_cls.sys_columns()}

        def _row(record: dict) -> tuple:
            if extra := record.keys() - known:
                raise DataChainParamsError(
                    f"Unexpected keys in record: {', '.join(sorted(extra))}"
                )
            return tuple(record.get(name) for name in names)

        codec = warehouse.row_codec(columns)
        staging_table = None
        try:
            staging_table = warehouse.create_dataset_rows_table(
                staging_name, columns=columns
            )
            warehouse.insert_stored_rows(
                staging_table, names, map(codec.encode, map(_row, flat_records))
            )
            warehouse.rename_table(staging_table, table_name)
        except BaseException as exc:
            if staging_table is not None:
                with contextlib.suppress(Exception):
                    warehouse.drop_table(staging_table, if_exists=True)
            if isinstance(exc, RowEncodeError):
                raise output_value_error(exc, names, signal_schema) from exc.__cause__
            raise

    return _create_temp_dataset(
        schema,
        content_hash,
        _populate,
        session=session,
        settings=settings,
        in_memory=in_memory,
        signal_schema=signal_schema,
    )


def create_arrow_dataset(
    arrow_table: "pa.Table",
    schema: dict[str, DataType],
    *,
    session: Session | None = None,
    settings: dict | None = None,
    in_memory: bool = False,
) -> "DataChain":
    """Create a temp dataset directly from a PyArrow Table on warehouses with
    native Arrow ingestion (bypassing Python UDFs and row-by-row encoding).
    """

    def _populate(
        warehouse: Any,
        _version: Any,
        columns: list[sqlalchemy.Column],
        table_name: str,
        _dataset_version: str,
        _signal_schema: SignalSchema,
    ) -> None:
        try:
            warehouse.create_dataset_from_arrow(table_name, columns, arrow_table)
        except BaseException:
            with contextlib.suppress(Exception):
                warehouse.drop_table(table_name, if_exists=True)
            raise

    return _create_temp_dataset(
        schema,
        None,
        _populate,
        session=session,
        settings=settings,
        in_memory=in_memory,
    )


def maybe_create_arrow_dataset(
    build: Callable[[], "tuple[pa.Table, dict[str, DataType]] | None"],
    *,
    column: str = "",
    session: Session | None = None,
    settings: dict | None = None,
    in_memory: bool = False,
) -> "DataChain | None":
    """Check warehouse Arrow ingestion support, build the Arrow table, wrap
    optional ``column`` nesting, guard against sys column collisions, and
    ingest directly. Returns ``None`` to fall back.
    """
    session_obj = Session.get(session, in_memory=in_memory)
    if not session_obj.catalog.warehouse.supports_arrow_ingestion:
        return None
    if (built := build()) is None:
        return None
    arrow_table, output = built
    sys_names = {
        c.name for c in session_obj.catalog.warehouse.dataset_row_cls.sys_columns()
    }
    schema: dict[str, DataType] = output
    if column:
        schema = {column: dict_to_data_model(column, output)}
        db_names = SignalSchema(schema).db_signals()
        if len(db_names) != arrow_table.num_columns or (sys_names & set(db_names)):
            return None
        arrow_table = arrow_table.rename_columns(db_names)
    elif sys_names & set(arrow_table.column_names):
        return None
    if (
        len({ascii_lower(n) for n in arrow_table.column_names})
        != arrow_table.num_columns
    ):
        return None
    return create_arrow_dataset(
        arrow_table,
        schema,
        session=session_obj,
        settings=settings,
        in_memory=in_memory,
    )


def read_records(
    to_insert: dict | Iterable[dict] | None,
    schema: dict[str, DataType],
    session: Session | None = None,
    settings: dict | None = None,
    in_memory: bool = False,
) -> "DataChain":
    """Create a DataChain from the provided records. This is a low-level function
    that directly inserts records into the database. Unlike convenience functions
    like `read_values()` or `read_csv()`, you have to provide the schema and records
    explicitly.

    Compare it with `read_values()` which infers schema automatically and is using
    higher-level abstractions which makes it less efficient. E.g. `read_values()` cannot
    handle large datasets efficiently since it needs to load all data into memory.

    Parameters:
        to_insert: records to insert (empty list / None to create an empty chain). Can
                    be a list, iterator, or generator. Iterators are processed lazily
                    without loading all records into memory at once.

                    Each record must be a dictionary with keys matching the schema.
                    Dictionary values can be:
                    - Primitive types (str, int, etc.)
                    - DataModel objects (automatically flattened to match schema)
                    - Raw flattened data (e.g., {"person__name": "Alice", ...})
        schema: describes chain signals and their corresponding types.

    Example:
        ```py
        import datachain as dc
        from datachain import DataModel

        # Simple records with primitive types
        records = [
            {"name": "Alice", "age": 30},
            {"name": "Bob", "age": 25}
        ]
        chain = dc.read_records(records, schema={"name": str, "age": int})

        # Complex records with DataModel objects (automatically flattened)
        class Person(DataModel):
            name: str
            age: int
            city: str

        people = [
            Person(name="Alice", age=30, city="NYC"),
            Person(name="Bob", age=25, city="LA"),
        ]
        records = [{"person": p} for p in people]
        chain = dc.read_records(records, schema={"person": Person})

        # Raw pre-flattened data (also works)
        records = [
            {"person__name": "Alice", "person__age": 30, "person__city": "NYC"},
            {"person__name": "Bob", "person__age": 25, "person__city": "LA"},
        ]
        chain = dc.read_records(records, schema={"person": Person})

        # Using an iterator/generator for memory efficiency
        def generate_records():
            for i in range(1000000):
                yield {"id": i, "value": i * 2}

        chain = dc.read_records(generate_records(), schema={"id": int, "value": int})
        ```

    Notes:
        This call blocks until all records are inserted, but iterators are processed
        in batches to avoid loading all data into memory at once.
    """
    if isinstance(to_insert, dict):
        to_insert = [to_insert]
    elif not to_insert:
        to_insert = []

    from .utils import Sys

    signal_schema = SignalSchema(schema)
    signal_schema.validate(allow_sys=schema.get("sys") is Sys, with_sys=True)
    flat: Iterable[dict] = to_insert
    if plan := _flatten_plan(signal_schema):
        infer_tags = _make_record_presence_inferrer(signal_schema.graph)
        flat = (_flatten_record(rec, plan, infer_tags) for rec in to_insert)
    content_hash: str | None = None
    if isinstance(to_insert, (list, tuple)):
        flat = list(flat)
        content_hash = _content_hash(flat, signal_schema)

    return create_records_dataset(
        flat,
        schema,
        content_hash,
        session=session,
        settings=settings,
        in_memory=in_memory,
        signal_schema=signal_schema,
    )
