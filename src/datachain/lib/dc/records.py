import hashlib
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

import sqlalchemy
from pydantic import BaseModel

from datachain.error import RowEncodeError
from datachain.lib.convert.flatten import flatten_value
from datachain.lib.data_model import DataType, is_chain_type, validate_chain_type
from datachain.lib.schema.codec import make_type_tag_inferrer
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.udf import output_value_error
from datachain.lib.utils import (
    DataChainParamsError,
    assert_unique_export_columns,
)
from datachain.query import Session
from datachain.query.schema import DEFAULT_DELIMITER

if TYPE_CHECKING:
    from typing_extensions import ParamSpec

    from .datachain import DataChain

    P = ParamSpec("P")


def _classify_logical_keys(
    record: dict,
    plan: dict[str, tuple[Any, list[str], frozenset[str], str | None, bool]],
    has_collisions: bool,
) -> set[str]:
    """Return keys in ``record`` to expand as logical roots (rest stay flat)."""
    if not has_collisions:
        return {k for k in record if k in plan}

    logical = {
        k
        for k, v in record.items()
        if (entry := plan.get(k)) is not None
        and (entry[3] is None or isinstance(v, BaseModel))
    }
    changed = True
    while changed:
        changed = False
        for k in record:
            if (
                k not in logical
                and (entry := plan.get(k)) is not None
                and entry[3] in logical
            ):
                logical.add(k)
                changed = True

    flat = {k for k in record if k not in plan}
    changed = True
    while changed:
        changed = False
        for k in record:
            if (
                k not in logical
                and k not in flat
                and (entry := plan.get(k)) is not None
                and not entry[2].isdisjoint(flat)
            ):
                flat.add(k)
                changed = True

    for k in record:
        if (entry := plan.get(k)) is None:
            continue
        if k in logical:
            if not entry[2].isdisjoint(flat):
                raise DataChainParamsError(
                    f"Ambiguous record key {k!r}: mixes logical model and "
                    "flattened columns"
                )
        elif k not in flat:
            raise DataChainParamsError(
                f"Ambiguous record key {k!r}: matches both flat column of "
                f"{entry[3]!r} and signal {k!r}"
            )
    return logical


def _flatten_record(
    record: dict,
    plan: dict[str, tuple[Any, list[str], frozenset[str], str | None, bool]],
    has_collisions: bool,
    infer_tags: Callable[[dict[str, Any]], None],
) -> dict:
    """Flatten model and union field values into their DB columns, e.g.
    {"person": Person(...)} -> {"person__name": "Alice", ...}. Plain scalars and
    already-flattened keys (e.g. "person__name") pass through unchanged.
    """
    logical = _classify_logical_keys(record, plan, has_collisions)
    flattened: dict[str, Any] = {}

    for key, value in record.items():
        if key in logical:
            anno, db_columns, _, _, is_union = plan[key]
            if not is_union and value is not None and not isinstance(value, BaseModel):
                raise DataChainParamsError(
                    f"Expected model value for signal {key!r}, got "
                    f"{type(value).__name__}"
                )
            flattened.update(zip(db_columns, flatten_value(value, anno), strict=True))
        else:
            flattened[key] = value

    infer_tags(flattened)
    return flattened


def _flatten_plan(
    signal_schema: SignalSchema,
) -> dict[str, tuple[Any, list[str], frozenset[str], str | None, bool]]:
    """Model and union signals with their DB columns and any colliding leaf owner."""
    leaf_owners = {n.db_name: n.path[0] for n in signal_schema.graph.all_leaves}
    return {
        name: (
            root.typ,
            (cols := [n.db_name for n in root.iter_leaves()]),
            frozenset(cols),
            leaf_owners.get(name),
            root.is_multiarm_union,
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
    from .datasets import read_dataset

    session = Session.get(session, in_memory=in_memory)
    catalog = session.catalog

    for signal, anno in schema.items():
        validate_chain_type(anno)
        if not is_chain_type(anno):
            raise DataChainParamsError(
                f"schema type '{getattr(anno, '__name__', anno)}' of signal"
                f" {signal!r} is not supported"
            )

    name = session.generate_temp_dataset_name()
    if signal_schema is None:
        signal_schema = SignalSchema(schema)
    columns = [
        sqlalchemy.Column(c.name, c.type)  # type: ignore[union-attr]
        for c in signal_schema.db_signals(as_columns=True)
    ]

    dsr = catalog.create_dataset(
        name,
        catalog.metastore.default_project,
        columns=columns,
        feature_schema=signal_schema.serialize(include_sys=False),
        content_hash=content_hash,
    )

    warehouse = catalog.warehouse

    # Create the rows table (create_dataset only creates metadata).
    assert len(dsr.versions) == 1
    dataset_version = dsr.versions[0].version
    table_name = warehouse.dataset_table_name(dsr, dataset_version)
    warehouse.create_dataset_rows_table(table_name, columns=columns)

    dr = warehouse.dataset_rows(dsr)
    table = dr.get_table()

    names = [c.name for c in columns]
    known = set(names) | {c.name for c in warehouse.dataset_row_cls.sys_columns()}

    def _row(record: dict) -> tuple:
        if extra := record.keys() - known:
            raise DataChainParamsError(
                f"Unexpected keys in record: {', '.join(sorted(extra))}"
            )
        return tuple(record.get(name) for name in names)

    codec = warehouse.row_codec(columns)
    try:
        warehouse.insert_stored_rows(
            table, names, map(codec.encode, map(_row, flat_records))
        )
    except RowEncodeError as e:
        raise output_value_error(e, names, signal_schema) from e.__cause__

    # Finalize warehouse-derived metadata before marking the version COMPLETE.
    catalog.complete_dataset_version(dsr, dataset_version)

    return read_dataset(name=dsr.full_name, session=session, settings=settings)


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

    signal_schema = SignalSchema(schema)
    assert_unique_export_columns(
        [n.path for n in signal_schema.graph.all_leaves],
        DEFAULT_DELIMITER,
    )
    flat: Iterable[dict] = to_insert
    if plan := _flatten_plan(signal_schema):
        has_collisions = any(e[3] is not None for e in plan.values())
        infer_tags = make_type_tag_inferrer(signal_schema.graph)
        flat = (
            _flatten_record(rec, plan, has_collisions, infer_tags) for rec in to_insert
        )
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
