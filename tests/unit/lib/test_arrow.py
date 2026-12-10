import asyncio
import io
import multiprocessing
import os
import threading
import weakref
from datetime import UTC, datetime
from typing import Annotated, Literal, get_args

import cloudpickle
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset
from fsspec.implementations.http import HTTPFile
from fsspec.implementations.local import LocalFileSystem
from pyarrow import feather
from pyarrow.dataset import CsvFileFormat, JsonFileFormat, ParquetFileFormat
from pydantic import AllowInfNan, BaseModel, ConfigDict, Field, field_validator

import datachain as dc
from datachain.client.s3 import ClientS3
from datachain.data_storage.sqlite import SQLiteWarehouse
from datachain.lib import arrow as arrow_mod
from datachain.lib import parquet_ranges
from datachain.lib.arrow import (
    DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY,
    ArrowGenerator,
    arrow_type_mapper,
    file_schemas,
    has_opaque_json,
    is_parquet,
    schema_to_output,
)
from datachain.lib.data_model import DataModel, OpaqueJson, dict_to_data_model
from datachain.lib.dc.parquet import (
    _estimate_value_bytes,
    _resolve_null_parquet_columns,
)
from datachain.lib.file import ArrowRow, File, FileError
from datachain.lib.hf import HFClassLabel
from datachain.lib.model_store import ModelStore
from datachain.lib.parquet_ranges import ParquetBufferedFile, column_ranges
from datachain.utils import filtered_cloudpickle_dumps
from tests.utils import skip_if_not_sqlite


@pytest.mark.parametrize("source", ["local", "http"])
@pytest.mark.parametrize("format", ["parquet", "csv", "json"])
def test_parse_tabular_rejects_a_file_changed_since_listing(
    tmp_path, test_session, http_server, source, format
):
    path = tmp_path / f"table.{format}"

    def write(value):
        frame = pd.DataFrame({"value": [value]})
        if format == "parquet":
            frame.to_parquet(path, index=False)
        elif format == "csv":
            frame.to_csv(path, index=False)
        else:
            frame.to_json(path, orient="records", lines=True)

    write(1)
    base = tmp_path.as_uri() if source == "local" else http_server
    files = dc.read_storage(f"{base}/{path.name}", session=test_session)
    files.exec()
    mtime = path.stat().st_mtime + 1
    write(2)
    os.utime(path, (mtime, mtime))
    with pytest.raises(FileNotFoundError, match="changed on the source"):
        files.parse_tabular(format=format).exec()


@pytest.mark.parametrize("cache", [True, False])
def test_read_parquet_source_reads_back_its_row(tmp_path, test_session, cache):
    path = tmp_path / "rows.parquet"
    pq.write_table(pa.table({"id": [34, 12345], "text": ["we", "28"]}), path)
    chain = dc.read_parquet(
        path.as_uri(), settings={"cache": cache}, session=test_session
    )
    rows = chain.order_by("id").to_list("source", "id", "text")
    assert [(s.read(), i, t) for s, i, t in rows] == [
        ({"id": 34, "text": "we"}, 34, "we"),
        ({"id": 12345, "text": "28"}, 12345, "28"),
    ]


def test_arrow_generator_output_schema(tmp_path, catalog):
    ids = [12345, 67890, 34, 0xF0123]
    texts = ["28", "22", "we", "hello world"]
    dicts = [{"a": 1, "b": 2}, {"a": 3, "b": 4}, {"a": 5, "b": 6}, {"a": 7, "b": 8}]
    df = pd.DataFrame({"id": ids, "text": texts, "dict": dicts})
    table = pa.Table.from_pandas(df)

    name = "111.parquet"
    pq_path = tmp_path / name
    pq.write_table(table, pq_path)
    stream = File(path=name, source=f"file://{tmp_path}")
    stream._set_stream(catalog, caching_enabled=False)

    output, original_names = schema_to_output(table.schema)
    output_schema = dict_to_data_model("", output, original_names)
    func = ArrowGenerator(None, output_schema)
    objs = list(func.process(stream))

    assert len(objs) == len(ids)
    for o, id, text, dict in zip(objs, ids, texts, dicts, strict=False):
        assert isinstance(o[0], ArrowRow)
        assert o[1].id == id
        assert o[1].text == text
        assert o[1].dict.a == dict["a"]
        assert o[1].dict.b == dict["b"]


def test_arrow_generator_hf(tmp_path, catalog):
    ds = Dataset.from_dict({"pokemon": ["bulbasaur", "squirtle"]})
    ds = ds.class_encode_column("pokemon")

    name = "111.parquet"
    pq_path = tmp_path / name
    ds.to_parquet(pq_path)
    stream = File(path=name, source=f"file://{tmp_path}")
    stream._set_stream(catalog, caching_enabled=False)

    output, original_names = schema_to_output(ds._data.schema, ["col"])

    output_schema = dict_to_data_model("", output, original_names)
    func = ArrowGenerator(None, output_schema)
    for obj in func.process(stream):
        assert isinstance(obj[1].col, HFClassLabel)


@pytest.mark.parametrize("cache", [True, False])
def test_read_parquet_partitioned(tmp_path, test_session, cache):
    pylist = [
        {"first_name": "Alice", "age": 25, "city": "New York"},
        {"first_name": "Bob", "age": 30, "city": "Los Angeles"},
        {"first_name": "Charlie", "age": 35, "city": "Chicago"},
    ]
    pq_path = tmp_path / "parquets"
    table = pa.Table.from_pylist(pylist)
    pq.write_to_dataset(table, pq_path, partition_cols=["first_name"])

    chain = dc.read_parquet(
        pq_path.as_uri(),
        partitioning="hive",
        settings={"cache": cache},
        session=test_session,
    )

    rows = chain.to_list("first_name", "age", "city", "source")
    assert sorted(row[:3] for row in rows) == sorted(tuple(r.values()) for r in pylist)
    for name, *_, source in rows:
        assert f"first_name={name}/" in source.file.path
        assert source.index == 0
        assert source.kwargs["partitioning"] == "hive"


class PlainTypes(dc.DataModel):
    i8: int | None = None
    u32: int | None = None
    f32: float | None = None
    f64: float | None = None
    b: bool | None = None
    s: str | None = None
    ls: str | None = None
    bin: bytes | None = None
    ts: datetime | None = None
    tz: datetime | None = None
    cat: str | None = None
    empty: str | None = None
    fl: list[float | None] | None = None
    il: list[int | None] | None = None
    sl: list[str | None] | None = None


@pytest.fixture
def plain_types_parquet(tmp_path):
    when = datetime(2026, 1, 2, 3, 4, 5, 6)
    table = pa.table(
        {
            "i8": pa.array([-1, 2, 3], pa.int8()),
            "u32": pa.array([2**32 - 1, 0, None], pa.uint32()),
            "f32": pa.array([1.5, None, -2.5], pa.float32()),
            "f64": pa.array([None, 2.25, -0.0], pa.float64()),
            "b": pa.array([True, False, None]),
            "s": pa.array(["x", None, ""]),
            "ls": pa.array([None, "ü", "z"], pa.large_string()),
            "bin": pa.array([b"\x00", None, b""]),
            "ts": pa.array([when, None, None]),
            "tz": pa.array(
                [None, when.replace(tzinfo=UTC), None], pa.timestamp("ms", tz="UTC")
            ),
            "cat": pa.array(["a", None, "a"]).dictionary_encode(),
            "empty": pa.array([None, None, None]),
            "fl": pa.array([[1.5, -2.0], None, []]),
            "il": pa.array([[1], [2, None], None]),
            "sl": pa.array([None, ["x", None], ["ü"]]),
        }
    )
    path = tmp_path / "plain.parquet"
    pq.write_table(table, path, row_group_size=1)
    return path


@pytest.mark.parametrize("source", [True, False])
@pytest.mark.parametrize("column", ["", "p"])
def test_read_parquet_dict_output_matches_model_output(
    plain_types_parquet, test_session, column, source
):
    output = {name: info.annotation for name, info in PlainTypes.model_fields.items()}
    prefix = f"{column}." if column else ""
    signals = [prefix + name for name in PlainTypes.model_fields]
    if source:
        signals.append("source")
    by_types, by_model = (
        dc.read_parquet(
            plain_types_parquet.as_uri(),
            output=out,
            column=column,
            source=source,
            session=test_session,
        )
        .order_by(prefix + "i8")
        .to_list(*signals)
        for out in (output, PlainTypes)
    )

    assert by_types == by_model
    assert [row[:2] for row in by_types] == [(-1, 2**32 - 1), (2, 0), (3, None)]
    if source:
        assert [row[-1].index for row in by_types] == [0, 1, 2]


def test_read_parquet_dict_output_converts_values_to_its_types(tmp_path, test_session):
    path = tmp_path / "t.parquet"
    pq.write_table(pa.table({"i": [0, 1], "s": ["1.5", "2"]}), path)
    chain = dc.read_parquet(
        path.as_uri(), output={"i": bool, "s": float}, session=test_session
    )
    rows = sorted(chain.to_list("i", "s"))
    assert [tuple(map(repr, row)) for row in rows] == [
        ("False", "1.5"),
        ("True", "2.0"),
    ]


def test_read_parquet_dict_output_after_file_without_column_reads_none(
    tmp_path, test_session
):
    pq.write_table(pa.table({"a": [1], "b": ["x"]}), tmp_path / "1.parquet")
    pq.write_table(pa.table({"a": [2], "c": ["y"]}), tmp_path / "2.parquet")
    chain = dc.read_parquet(
        f"{tmp_path.as_uri()}/",
        output={"a": int, "b": str},
        source=False,
        session=test_session,
    )
    assert chain.order_by("a").to_list() == [(1, "x"), (2, None)]


def test_read_parquet_after_to_parquet_reads_its_signals(tmp_path, test_session):
    pq.write_table(pa.table({"text": ["hello", "world"]}), tmp_path / "plain.parquet")
    path = tmp_path / "exported.parquet"
    dc.read_parquet(
        (tmp_path / "plain.parquet").as_uri(), session=test_session
    ).to_parquet(path)
    chain = dc.read_parquet(path.as_uri(), session=test_session)
    assert chain.order_by("text").to_values("text") == ["hello", "world"]


@skip_if_not_sqlite  # ClickHouse driver shifts pre-1970 sub-second timestamps by +1s
def test_read_parquet_ns_timestamp_before_1970_drops_nanoseconds(
    tmp_path, test_session
):
    path = tmp_path / "ns.parquet"
    pq.write_table(pa.table({"t": pa.array([-1], pa.timestamp("ns", tz="UTC"))}), path)

    chain = dc.read_parquet(path.as_uri(), session=test_session)

    assert chain.to_values("t") == [
        datetime(1969, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)
    ]


class Declared(dc.DataModel):
    a: int | None = None


@pytest.mark.parametrize("base", [Declared, dict_to_data_model("Inferred", {"a": int})])
def test_read_parquet_output_model_runs_its_validators(tmp_path, test_session, base):
    class Doubled(base):
        @field_validator("a")
        @classmethod
        def double(cls, value):
            return value * 2

    path = tmp_path / "a.parquet"
    pq.write_table(pa.table({"a": [1, 2]}), path)
    chain = dc.read_parquet(path.as_uri(), output=Doubled, session=test_session)
    assert sorted(chain.to_values("a")) == [2, 4]


@pytest.mark.parametrize(
    "col_type,expected",
    (
        (pa.timestamp("us"), datetime),
        (pa.binary(), bytes),
        (pa.float32(), float),
        (pa.float64(), float),
        (pa.float16(), float),
        (pa.int8(), int),
        (pa.int16(), int),
        (pa.int32(), int),
        (pa.int64(), int),
        (pa.uint8(), int),
        (pa.bool_(), bool),
        (pa.date32(), datetime),
        (pa.string(), str),
        (pa.large_string(), str),
        (pa.map_(pa.string(), pa.int32()), dict[str, int | None]),
        (pa.map_(pa.string(), pa.struct([("x", pa.int64())])), dict),
        (pa.map_(pa.string(), pa.list_(pa.int64(), 2)), dict),
        (pa.map_(pa.decimal128(5, 2), pa.int64()), dict),
        (pa.dictionary(pa.int64(), pa.string()), str),
        (pa.list_(pa.string()), list[str | None]),
        (pa.list_(pa.field("item", pa.string(), nullable=False)), list[str]),
        (pa.null(), str),
    ),
)
def test_arrow_type_mapper(col_type, expected):
    assert arrow_type_mapper(col_type) == expected


def test_arrow_type_mapper_struct():
    col_type = pa.struct({"x": pa.int32(), "y": pa.string(), "z": pa.null()})
    fields = arrow_type_mapper(col_type).model_fields
    assert list(fields.keys()) == ["x", "y", "z"]
    dtypes = [field.annotation for field in fields.values()]
    assert dtypes == [int | None, str | None, str | None]


def test_arrow_type_mapper_list_struct_models_distinct_per_column():
    users = pa.list_(pa.struct({"name": pa.string()}))
    orders = pa.list_(pa.struct({"amount": pa.int32()}))

    (users_model,) = get_args(arrow_type_mapper(users, "users"))
    (orders_model,) = get_args(arrow_type_mapper(orders, "orders"))

    assert users_model.__name__ != orders_model.__name__
    assert "users" in users_model.__name__


def test_arrow_type_mapper_nested_list_only_nullable_scalars():
    nested = pa.list_(pa.list_(pa.string()))

    assert arrow_type_mapper(nested) == list[list[str | None]]


def test_read_parquet_nested_lists_keep_their_values(tmp_path, test_session):
    path = tmp_path / "nested.parquet"
    values = [[[1], [2, None]], [[], [3]]]
    nested = pa.list_(pa.list_(pa.int64()))
    pq.write_table(pa.table({"i": [0, 1], "v": pa.array(values, nested)}), path)
    chain = dc.read_parquet(path.as_uri(), session=test_session)
    assert chain.order_by("i").to_values("v") == values


@skip_if_not_sqlite  # ClickHouse arrays hold no NULL
def test_read_parquet_nested_list_keeps_a_null_inner_list(tmp_path, test_session):
    path = tmp_path / "nested.parquet"
    nested = pa.list_(pa.list_(pa.int64()))
    pq.write_table(pa.table({"v": pa.array([[[1], None]], nested)}), path)
    chain = dc.read_parquet(path.as_uri(), session=test_session)
    assert chain.to_values("v") == [[[1], None]]


def test_read_parquet_multiple_struct_list_columns_roundtrip(test_session, tmp_path):
    df = pd.DataFrame(
        {
            "users": [[{"name": "alice"}, {"name": "bob"}]],
            "orders": [[{"amount": 5}]],
        }
    )
    path = tmp_path / "data.parquet"
    df.to_parquet(path)

    dc.read_parquet(path.as_posix(), session=test_session).save("two_structs")
    back = dc.read_dataset("two_structs", session=test_session)

    (users,) = back.to_values("users")
    (orders,) = back.to_values("orders")
    assert [user.name for user in users] == ["alice", "bob"]
    assert [order.amount for order in orders] == [5]


def test_read_parquet_map_columns_as_dicts(test_session, tmp_path):
    counts = pa.map_(pa.string(), pa.int64())
    table = pa.table(
        {
            "counts": pa.array([[("a", 1), ("b", 2)]], counts),
            "event": pa.array([{"tags": [("k", 3)]}], pa.struct([("tags", counts)])),
            "history": pa.array([[[("c", 4)]]], pa.list_(counts)),
            "nested": pa.array([[("d", [("e", 5)])]], pa.map_(pa.string(), counts)),
        }
    )
    path = tmp_path / "maps.parquet"
    pq.write_table(table, path)

    chain = dc.read_parquet(path.as_posix(), source=True, session=test_session)

    ((counts, tags, history, nested, source),) = chain.to_list(
        "counts", "event.tags", "history", "nested", "source"
    )
    assert (counts, tags, history) == ({"a": 1, "b": 2}, {"k": 3}, [{"c": 4}])
    assert nested == {"d": {"e": 5}}
    assert source.read() == {
        "counts": {"a": 1, "b": 2},
        "event": {"tags": {"k": 3}},
        "history": [{"c": 4}],
        "nested": {"d": {"e": 5}},
    }


@pytest.mark.parametrize(
    "values,col_type",
    [
        ([[("a", 1), ("a", 2)]], pa.map_(pa.string(), pa.int64())),
        (
            [[("d", [("e", 1), ("e", 2)])]],
            pa.map_(pa.string(), pa.map_(pa.string(), pa.int64())),
        ),
    ],
)
def test_read_parquet_maps_with_duplicate_keys_raise(
    test_session, tmp_path, values, col_type
):
    path = tmp_path / "maps.parquet"
    pq.write_table(pa.table({"m": pa.array(values, col_type)}), path)

    with pytest.raises(KeyError, match="duplicate keys"):
        dc.read_parquet(path.as_posix(), session=test_session).exec()
    with pytest.raises(KeyError, match="duplicate keys"):
        ArrowRow(file=File.at(path.as_posix()), index=0, kwargs={}).read()


def test_read_parquet_maps_of_structs(test_session, tmp_path):
    amounts = pa.map_(pa.string(), pa.struct([("amount", pa.int64())]))
    table = pa.table(
        {
            "orders": pa.array([[("a", {"amount": 1}), ("b", None)]], amounts),
            "history": pa.array([[[("c", {"amount": 2})]]], pa.list_(amounts)),
        }
    )
    path = tmp_path / "maps.parquet"
    pq.write_table(table, path)

    chain = dc.read_parquet(path.as_posix(), session=test_session)

    assert chain.to_list("orders", "history") == [
        ({"a": {"amount": 1}, "b": None}, [{"c": {"amount": 2}}])
    ]


def test_read_parquet_map_keys_keep_their_type(test_session, tmp_path):
    table = pa.table(
        {
            "ints": pa.array([[(1, 10)]], pa.map_(pa.int64(), pa.int64())),
            "flags": pa.array([[(True, 3)]], pa.map_(pa.bool_(), pa.int64())),
        }
    )
    path = tmp_path / "maps.parquet"
    pq.write_table(table, path)

    chain = dc.read_parquet(path.as_posix(), session=test_session)

    assert chain.to_list("ints", "flags") == [({1: 10}, {True: 3})]


def test_read_parquet_maps_of_fixed_and_large_lists(test_session, tmp_path):
    fixed = pa.map_(pa.string(), pa.list_(pa.int64(), 2))
    large = pa.map_(pa.string(), pa.large_list(pa.int64()))
    table = pa.table(
        {
            "fixed": pa.array([[("k", [1, 2])]], fixed),
            "large": pa.array([[("k", [3])]], large),
        }
    )
    path = tmp_path / "maps.parquet"
    pq.write_table(table, path)

    chain = dc.read_parquet(path.as_posix(), session=test_session)

    assert chain.to_list("fixed", "large") == [({"k": [1, 2]}, {"k": [3]})]


# The 1969 value floors to a whole second because the ClickHouse driver stores
# pre-1970 timestamps that have microseconds one second late.
NANOSECONDS_1969 = pd.Timestamp("1969-12-31 23:59:59.0000005")
FLOORED_1969 = datetime(1969, 12, 31, 23, 59, 59, tzinfo=UTC)


def test_read_parquet_nanosecond_timestamps_floored_to_microseconds(
    test_session, tmp_path
):
    timestamps = pa.array(
        [NANOSECONDS_1969, pd.Timestamp("2024-01-01 00:00:00.123456789")],
        type=pa.timestamp("ns"),
    )
    table = pa.table(
        {
            "ts": timestamps,
            "utc": timestamps.cast(pa.timestamp("ns", tz="UTC")),
            "event": pa.StructArray.from_arrays([timestamps], ["ts"]),
            "history": pa.ListArray.from_arrays([0, 1, 2], timestamps),
        }
    )
    path = tmp_path / "data.parquet"
    pq.write_table(table, path)

    chain = dc.read_parquet(path.as_posix(), session=test_session).order_by("ts")

    expected = [FLOORED_1969, datetime(2024, 1, 1, 0, 0, 0, 123456, tzinfo=UTC)]
    assert chain.to_values("ts") == expected
    assert chain.to_values("utc") == expected
    assert [e.ts for e in chain.to_values("event")] == expected
    assert [h[0] for h in chain.to_values("history")] == expected


def test_parse_tabular_nanosecond_timestamp_dictionary_floored_to_microseconds(
    test_session, tmp_path
):
    timestamps = pa.array([NANOSECONDS_1969], type=pa.timestamp("ns"))
    path = tmp_path / "data.arrow"
    feather.write_feather(pa.table({"ts": timestamps.dictionary_encode()}), path)

    chain = dc.read_storage(path.as_posix(), session=test_session).parse_tabular(
        format="ipc"
    )

    assert chain.to_values("ts") == [FLOORED_1969]


def test_read_csv_fractional_timestamps_floored_to_microseconds(test_session, tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("ts\n2024-01-01 00:00:00.5\n2024-01-01 00:00:00.123456789\n")

    chain = dc.read_csv(path.as_posix(), session=test_session)

    assert chain.order_by("ts").to_values("ts") == [
        datetime(2024, 1, 1, 0, 0, 0, 123456, tzinfo=UTC),
        datetime(2024, 1, 1, 0, 0, 0, 500000, tzinfo=UTC),
    ]


def test_arrow_type_error():
    col_type = pa.union(
        [pa.field("a", pa.binary(10)), pa.field("b", pa.string())],
        mode=pa.lib.UnionMode_DENSE,
    )
    with pytest.raises(TypeError):
        arrow_type_mapper(col_type)


def test_schema_to_output():
    schema = pa.schema(
        [
            ("some_int", pa.int32()),
            ("some_string", pa.string()),
            ("strict_int", pa.int32(), False),
        ]
    )

    output, original_names = schema_to_output(schema)

    assert original_names == ["some_int", "some_string", "strict_int"]
    assert output == {
        "some_int": int | None,
        "some_string": str | None,
        "strict_int": int,
    }


def test_parquet_convert_column_names():
    schema = pa.schema(
        [
            ("UpperCaseCol", pa.int32()),
            ("dot.notation.col", pa.int32()),
            ("with-dashes", pa.int32()),
            ("with spaces", pa.int32()),
            ("with-multiple--dashes", pa.int32()),
            ("with__underscores", pa.int32()),
            ("__leading__underscores", pa.int32()),
            ("trailing__underscores__", pa.int32()),
        ]
    )

    output, original_names = schema_to_output(schema)

    assert original_names == [
        "UpperCaseCol",
        "dot.notation.col",
        "with-dashes",
        "with spaces",
        "with-multiple--dashes",
        "with__underscores",
        "__leading__underscores",
        "trailing__underscores__",
    ]
    assert list(output) == [
        "uppercasecol",
        "dot_notation_col",
        "with_dashes",
        "with_spaces",
        "with_multiple_dashes",
        "with_underscores",
        "leading_underscores",
        "trailing_underscores",
    ]


def test_parquet_missing_column_names():
    schema = pa.schema(
        [
            ("", pa.int32()),
            ("", pa.int32()),
        ]
    )

    output, original_names = schema_to_output(schema)

    assert original_names == ["", ""]
    assert list(output) == ["c0", "c1"]


def test_parquet_override_column_names():
    schema = pa.schema([("some_int", pa.int32()), ("some_string", pa.string())])
    col_names = ["n1", "n2"]

    output, original_names = schema_to_output(schema, col_names)

    assert original_names == ["n1", "n2"]
    assert output == {
        "n1": int | None,
        "n2": str | None,
    }


def test_parquet_override_column_names_invalid():
    schema = pa.schema([("some_int", pa.int32()), ("some_string", pa.string())])
    col_names = ["n1", "n2", "n3"]
    with pytest.raises(ValueError):
        schema_to_output(schema, col_names)


def test_file_schemas_no_files(test_session):
    schema = {"file": File, "my_col": int}
    chain = dc.read_records([], schema=schema, session=test_session)
    with pytest.raises(ValueError):
        file_schemas(chain)


@pytest.mark.parametrize(
    "format,expected",
    [
        ("parquet", True),
        (ParquetFileFormat(), True),
        (ParquetFileFormat(buffer_size=4096), True),
        ("csv", False),
        (CsvFileFormat(), False),
        (JsonFileFormat(), False),
    ],
)
def test_is_parquet(format, expected):
    assert is_parquet(format) is expected


@skip_if_not_sqlite
@pytest.mark.parametrize("format", ["parquet", "csv", "json"])
@pytest.mark.parametrize("source", [False, True])
def test_tabular_load_uses_native_arrow(tmp_path, test_session_tmpfile, format, source):
    path = tmp_path / f"native.{format}"
    frame = pd.DataFrame({"n": list(range(2048)), "text": ["one"] * 2048})
    if format == "parquet":
        frame.to_parquet(path, index=False)
    elif format == "csv":
        frame.to_csv(path, index=False)
    else:
        frame.to_json(path, orient="records", lines=True)
    result = (
        dc.read_storage(path.as_uri(), session=test_session_tmpfile)
        .parse_tabular(format=format, source=source)
        .save("native")
    )
    assert result.order_by("n").to_list("n", "text") == [
        (i, "one") for i in range(2048)
    ]
    if source:
        assert [
            row.read() for row in result.order_by("n").limit(3).to_values("source")
        ] == frame.head(3).to_dict("records")


@skip_if_not_sqlite  # includes SQLite's PRAGMA integrity_check
def test_read_parquet_with_parallel_keeps_every_row(tmp_path, test_session_tmpfile):
    for i in range(8):
        pq.write_table(
            pa.table({"n": list(range(i * 200, (i + 1) * 200))}),
            tmp_path / f"part{i}.parquet",
        )
    result = dc.read_parquet(
        f"{tmp_path.as_uri()}/*.parquet",
        session=test_session_tmpfile,
        settings={"parallel": 2},
    ).save("parallel_arrow")
    assert result.order_by("n").to_values("n") == list(range(1600))
    db = test_session_tmpfile.catalog.warehouse.db
    assert db.execute_str("PRAGMA integrity_check").fetchall() == [("ok",)]


def test_parquet_column_ranges():
    table = pa.table(
        {
            "cat": pa.array(["a", "b", "a", "b"]).dictionary_encode(),
            "pad1": [b"x" * 40_000] * 4,
            "nested": pa.array(
                [
                    [{"x": 1, "y": "p"}],
                    [{"x": 2, "y": "q"}],
                    [{"x": 3, "y": "r"}],
                    [{"x": 4, "y": "s"}],
                ]
            ),
            "pad2": [b"y" * 40_000] * 4,
        }
    )
    buf = pa.BufferOutputStream()
    pq.write_table(
        table, buf, row_group_size=2, compression="NONE", use_dictionary=["cat"]
    )
    meta = pq.read_metadata(pa.BufferReader(buf.getvalue()))

    expected = []
    for r in range(meta.num_row_groups):
        group = meta.row_group(r)
        cat = group.column(0)
        assert cat.has_dictionary_page
        assert cat.dictionary_page_offset < cat.data_page_offset
        expected.append(
            (
                cat.dictionary_page_offset,
                cat.dictionary_page_offset + cat.total_compressed_size,
            )
        )
        nx, ny = group.column(2), group.column(3)
        expected.append(
            (
                nx.dictionary_page_offset or nx.data_page_offset,
                (ny.dictionary_page_offset or ny.data_page_offset)
                + ny.total_compressed_size,
            )
        )

    assert column_ranges(meta, ["cat", "nested"]) == expected
    assert column_ranges(meta, ["cat", "nested"], gap=200_000) == [
        (expected[0][0], expected[-1][1])
    ]


@pytest.fixture
def http_requests(monkeypatch):
    calls: list[tuple[str, int, int]] = []
    orig = HTTPFile._fetch_range

    def fetch_range(self, start, end):
        calls.append((self.url, start, end))
        return orig(self, start, end)

    monkeypatch.setattr(HTTPFile, "_fetch_range", fetch_range)
    return calls


def test_read_parquet_columns_falls_back_when_chunks_exceed_budget(
    tmp_path, test_session, http_server, http_requests, monkeypatch
):
    path = tmp_path / "over.parquet"
    table = pa.table({"a": list(range(1000)), "pad": [b"z" * 200] * 1000})
    pq.write_table(
        table, path, row_group_size=500, compression="NONE", use_dictionary=False
    )
    size = path.stat().st_size
    monkeypatch.setattr(arrow_mod, "PARTIAL_READ_PREFETCH_MAX_SIZE", 1)
    monkeypatch.setattr(parquet_ranges, "PARQUET_FOOTER_SAMPLE_SIZE", 4096)
    # Column chunks (~8 KiB) fit under 10 KiB, but 4 KiB footer + chunks exceed it.
    monkeypatch.setattr(parquet_ranges, "PARQUET_RANGE_MAX_BYTES", 10_000)
    chain = dc.read_parquet(
        f"{http_server}/over.parquet",
        columns=["a"],
        settings={"prefetch": 0},
        session=test_session,
    )
    http_requests.clear()

    values = chain.to_values("a")

    ranges = [(s, e) for _, s, e in http_requests]
    assert ranges[:2] == [(size - 4096, size), (size - 65536, size)]
    assert len(ranges) >= 3
    assert sorted(values) == list(range(1000))


def test_read_parquet_columns_falls_back_when_footer_exceeds_budget(
    tmp_path, test_session, http_server, http_requests, monkeypatch
):
    path = tmp_path / "over.parquet"
    table = pa.table({"a": list(range(1000)), "pad": [b"z" * 200] * 1000})
    pq.write_table(
        table, path, row_group_size=500, compression="NONE", use_dictionary=False
    )
    size = path.stat().st_size
    monkeypatch.setattr(arrow_mod, "PARTIAL_READ_PREFETCH_MAX_SIZE", 1)
    # Full footer (~500 B) exceeds PARQUET_RANGE_MAX_BYTES when expanding a 64 B sample.
    monkeypatch.setattr(parquet_ranges, "PARQUET_FOOTER_SAMPLE_SIZE", 64)
    monkeypatch.setattr(parquet_ranges, "PARQUET_RANGE_MAX_BYTES", 128)
    chain = dc.read_parquet(
        f"{http_server}/over.parquet",
        columns=["a"],
        settings={"prefetch": 0},
        session=test_session,
    )
    http_requests.clear()

    values = chain.to_values("a")

    ranges = [(s, e) for _, s, e in http_requests]
    # 64 B probe does not expand the oversized footer; pyarrow reads its 64 KiB tail.
    assert ranges[:2] == [(size - 64, size), (size - 65536, size)]
    assert sorted(values) == list(range(1000))


def test_read_parquet_columns_shares_byte_budget_across_prefetched_files(
    tmp_path, test_session, http_server, http_requests, monkeypatch
):
    urls = []
    for i in range(6):
        pq.write_table(
            pa.table(
                {
                    "a": [2 * i, 2 * i + 1],
                    "b": [b"x" * 35_000, b"y" * 35_000],
                    "c": [10 * i, 10 * i + 5],
                }
            ),
            tmp_path / f"part{i}.parquet",
            row_group_size=1,
            compression="NONE",
            use_dictionary=False,
        )
        urls.append(f"{http_server}/part{i}.parquet")
    file_size = (tmp_path / "part0.parquet").stat().st_size
    monkeypatch.setattr(arrow_mod, "PARTIAL_READ_PREFETCH_MAX_SIZE", 1)
    monkeypatch.setattr(parquet_ranges, "PARQUET_FOOTER_SAMPLE_SIZE", 65536)
    # prefetch=1 can have 3 files in flight (process, result_queue, worker);
    # the extra 64 KiB lets a 4th file probe its footer if process() never releases.
    monkeypatch.setattr(
        parquet_ranges, "PARQUET_RANGE_MAX_BYTES", 3 * file_size + 65536
    )
    chain = dc.read_parquet(
        urls,
        columns=["a"],
        settings={"prefetch": 1},
        session=test_session,
    )
    http_requests.clear()

    rows = chain.order_by("a").to_values("a")

    assert rows == list(range(12))
    last_calls = [r for r in http_requests if r[0].endswith("part5.parquet")]
    assert len(last_calls) == 2
    assert len(http_requests) == 6 * 2


@pytest.mark.parametrize("use_prefetch_bytes", [False, True])
def test_read_parquet_columns_fetches_ranges_in_process_when_prefetch_budget_full(
    tmp_path, test_session, http_server, http_requests, monkeypatch, use_prefetch_bytes
):
    urls = []
    for i in range(2):
        pq.write_table(
            pa.table(
                {
                    "a": [2 * i, 2 * i + 1],
                    "b": [b"x" * 70_000, b"y" * 70_000],
                    "c": [10 * i, 10 * i + 5],
                }
            ),
            tmp_path / f"part{i}.parquet",
            row_group_size=1,
            compression="NONE",
            use_dictionary=False,
        )
        urls.append(f"{http_server}/part{i}.parquet")
    monkeypatch.setattr(arrow_mod, "PARTIAL_READ_PREFETCH_MAX_SIZE", 1)
    monkeypatch.setattr(parquet_ranges, "PARQUET_FOOTER_SAMPLE_SIZE", 65536)
    # Holds 1 file (~66 KiB), so a second prefetched file defers to process().
    settings = {"prefetch": 2}
    if use_prefetch_bytes:
        settings["prefetch_bytes"] = 70_000
    else:
        monkeypatch.setattr(parquet_ranges, "PARQUET_RANGE_MAX_BYTES", 70_000)
    chain = dc.read_parquet(
        urls,
        columns=["a"],
        settings=settings,
        session=test_session,
    )
    http_requests.clear()
    # a column chunk waits for both footers: the first file holds its bytes
    # while the second reserves
    footers: list[str] = []
    seen = threading.Condition()
    fetch = HTTPFile._fetch_range

    def fetch_range(self, start, end):
        with seen:
            if end - start == 65536:
                footers.append(self.url)
                seen.notify_all()
            else:
                seen.wait_for(lambda: len(footers) >= 2, timeout=5)
        return fetch(self, start, end)

    monkeypatch.setattr(HTTPFile, "_fetch_range", fetch_range)

    rows = chain.order_by("a").to_values("a")

    assert rows == list(range(4))
    sizes = [
        [end - start for url, start, end in http_requests if url.endswith(name)]
        for name in ("part0.parquet", "part1.parquet")
    ]
    assert sorted(sizes) == [[65536, 77, 77], [65536, 65536, 77, 77]]


def test_read_parquet_columns_releases_budget_on_failed_range_fetch(
    tmp_path, test_session, http_server, monkeypatch
):
    urls = []
    for i in range(2):
        pq.write_table(
            pa.table(
                {
                    "a": [2 * i, 2 * i + 1],
                    "b": [b"x" * 35_000, b"y" * 35_000],
                    "c": [10 * i, 10 * i + 5],
                }
            ),
            tmp_path / f"part{i}.parquet",
            row_group_size=1,
            compression="NONE",
            use_dictionary=False,
        )
        urls.append(f"{http_server}/part{i}.parquet")
    file_size = (tmp_path / "part0.parquet").stat().st_size
    monkeypatch.setattr(arrow_mod, "PARTIAL_READ_PREFETCH_MAX_SIZE", 1)
    monkeypatch.setattr(parquet_ranges, "PARQUET_FOOTER_SAMPLE_SIZE", 65536)
    monkeypatch.setattr(parquet_ranges, "PARQUET_RANGE_MAX_BYTES", file_size)
    chain = dc.read_parquet(
        urls,
        columns=["a"],
        settings={"prefetch": 1},
        session=test_session,
    )
    orig_fetch = HTTPFile._fetch_range
    calls: list[tuple[str, int, int]] = []
    failed_once = False

    def flaky_fetch(self, start, end):
        nonlocal failed_once
        calls.append((self.url, start, end))
        if not failed_once and self.url.endswith("part0.parquet") and start < 100:
            failed_once = True
            raise FileError("transient range failure", http_server, "part0.parquet")
        return orig_fetch(self, start, end)

    monkeypatch.setattr(HTTPFile, "_fetch_range", flaky_fetch)

    rows = chain.order_by("a").to_values("a")

    assert failed_once
    assert rows == list(range(4))
    part1_calls = [r for r in calls if r[0].endswith("part1.parquet")]
    assert len(part1_calls) == 2


def test_read_parquet_without_columns_does_not_prefetch_column_ranges(
    tmp_path, test_session, http_server, http_requests, monkeypatch
):
    path = tmp_path / "full.parquet"
    pq.write_table(pa.table({"a": [1, 2], "b": ["x", "y"]}), path)
    size = path.stat().st_size
    monkeypatch.setattr(parquet_ranges, "PARQUET_FOOTER_SAMPLE_SIZE", 64)
    chain = dc.read_parquet(
        f"{http_server}/full.parquet",
        settings={"prefetch": 0},
        session=test_session,
    )
    http_requests.clear()

    assert sorted((a, b) for _, a, b in chain.to_list()) == [(1, "x"), (2, "y")]
    assert (size - 64, size) not in [(s, e) for _, s, e in http_requests]


def test_read_parquet_columns_after_file_without_etag_changed_reads_new_rows(
    tmp_path, test_session, http_server_without_ranges, monkeypatch
):
    path = tmp_path / "mutable.parquet"
    monkeypatch.setattr(arrow_mod, "PARTIAL_READ_PREFETCH_MAX_SIZE", 1)
    url = f"{http_server_without_ranges}/mutable.parquet"

    pq.write_table(pa.table({"a": [1], "b": ["x"]}), path)
    assert dc.read_parquet(url, columns=["a"], session=test_session).to_values("a") == [
        1
    ]

    pq.write_table(pa.table({"a": [2], "b": ["y"]}), path)
    assert dc.read_parquet(url, columns=["a"], session=test_session).to_values("a") == [
        2
    ]


def test_read_parquet_columns_merges_trailing_chunk_with_footer_sample(
    tmp_path, test_session, http_server, http_requests, monkeypatch
):
    path = tmp_path / "merge.parquet"
    table = pa.table({"a": [b"a" * 40_000] * 2, "b": [b"x" * 40_000, b"y" * 40_000]})
    pq.write_table(
        table, path, row_group_size=2, compression="NONE", use_dictionary=False
    )
    raw = path.read_bytes()
    meta = pq.read_metadata(path)
    col_b = meta.row_group(0).column(1)
    col_b_end = col_b.data_page_offset + col_b.total_compressed_size
    # Place sample_start inside column b's chunk so its span ends right at sample_start.
    monkeypatch.setattr(arrow_mod, "PARTIAL_READ_PREFETCH_MAX_SIZE", 1)
    monkeypatch.setattr(
        parquet_ranges, "PARQUET_FOOTER_SAMPLE_SIZE", len(raw) - (col_b_end - 64)
    )
    chain = dc.read_parquet(
        f"{http_server}/merge.parquet", columns=["b"], session=test_session
    )
    http_requests.clear()

    rows = chain.to_values("b")

    # 1 footer sample + 1 span [col_b_start, sample_start), merged with no 3rd read.
    assert len(http_requests) == 2
    assert sorted(rows) == [b"x" * 40_000, b"y" * 40_000]


@pytest.mark.parametrize(
    "payload,sample_size",
    [
        (b"not a parquet file", 4096),
        (b"PAR1" + b"\x00" * 100 + (50).to_bytes(4, "little") + b"PAR1", 4096),
        (b"PAR1" + b"\x00" * 100 + (50).to_bytes(4, "little") + b"PAR1", 16),
    ],
    ids=["non_parquet", "corrupt_footer", "corrupt_expanded_footer"],
)
def test_read_parquet_columns_invalid_files_fail_like_full_read(
    tmp_path, test_session, http_server, monkeypatch, payload, sample_size
):
    valid = tmp_path / "0_valid.parquet"
    pq.write_table(pa.table({"a": [1]}), valid)
    broken = tmp_path / "1_broken.parquet"
    broken.write_bytes(payload)
    monkeypatch.setattr(arrow_mod, "PARTIAL_READ_PREFETCH_MAX_SIZE", 1)
    monkeypatch.setattr(parquet_ranges, "PARQUET_FOOTER_SAMPLE_SIZE", sample_size)
    urls = [f"{http_server}/0_valid.parquet", f"{http_server}/1_broken.parquet"]

    with pytest.raises((pa.ArrowInvalid, OSError)) as full_exc:
        dc.read_parquet(urls, output={"a": int}, session=test_session).exec()

    with pytest.raises(type(full_exc.value)) as col_exc:
        dc.read_parquet(
            urls, output={"a": int}, columns=["a"], session=test_session
        ).exec()

    assert (
        str(col_exc.value).split(": ")[-1].strip()
        == str(full_exc.value).split(": ")[-1].strip()
    )


def test_parquet_buffered_file_freed_by_refcount(tmp_path, catalog):
    class Parts(list):
        pass

    file = File(path="table.parquet", source=tmp_path.as_uri())
    client = catalog.get_client(file.source)
    parts = Parts([(0, b"PAR1")])
    parts_ref = weakref.ref(parts)
    f = ParquetBufferedFile(client, file, 4, parts)
    file_ref = weakref.ref(f)
    assert f.read() == b"PAR1"
    del f, parts
    assert file_ref() is None
    assert parts_ref() is None


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason="requires POSIX fork",
)
def test_read_parquet_columns_in_forked_child_after_parent_read(
    tmp_path, test_session, http_server, monkeypatch
):
    path = tmp_path / "fork.parquet"
    pq.write_table(
        pa.table({"a": [1, 2], "pad": [b"x" * 100_000, b"y" * 100_000]}),
        path,
        row_group_size=1,
        compression="NONE",
        use_dictionary=False,
    )
    monkeypatch.setattr(arrow_mod, "PARTIAL_READ_PREFETCH_MAX_SIZE", 1)
    monkeypatch.setattr(parquet_ranges, "PARQUET_FOOTER_SAMPLE_SIZE", 4096)
    url = f"{http_server}/fork.parquet"

    assert sorted(
        dc.read_parquet(url, columns=["a"], session=test_session).to_values("a")
    ) == [1, 2]

    file = File(source=http_server, path="fork.parquet", size=path.stat().st_size)
    client = test_session.catalog.get_client(file.source)
    ctx = multiprocessing.get_context("fork")
    parent_conn, child_conn = ctx.Pipe()
    proc = ctx.Process(
        target=lambda conn: conn.send(
            len(
                parquet_ranges.read_parquet_parts(client, file, ["a"], lambda n: True)[
                    0
                ][1]
            )
        ),
        args=(child_conn,),
    )
    try:
        proc.start()
        child_conn.close()
        proc.join(timeout=10)
        assert proc.exitcode == 0
        assert parent_conn.recv() == 3
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=2)
            if proc.is_alive():
                proc.kill()
                proc.join()
        parent_conn.close()
        child_conn.close()


def test_arrow_generator_is_picklable_and_resets_prefetch_state(tmp_path, catalog):
    path = tmp_path / "picklable.parquet"
    pq.write_table(pa.table({"a": [1, 2]}), path)
    file = File(
        path="picklable.parquet", source=tmp_path.as_uri(), size=path.stat().st_size
    )
    file._set_stream(catalog, caching_enabled=False)

    model = dict_to_data_model("Row", {"a": int})
    gen = ArrowGenerator(
        pa.schema([("a", pa.int64())]),
        model,
        source=False,
        columns=["a"],
        prefetch_max_size=1,
        format="parquet",
    )
    gen._parts[id(file)] = (file, 128, (file.size, [(0, b"PAR1")]))
    gen._parts_bytes = 128

    restored = cloudpickle.loads(filtered_cloudpickle_dumps(gen))
    assert restored._parts == {}
    assert restored._parts_bytes == 0
    assert [row.a for (row,) in restored.process(file)] == [1, 2]


def test_arrow_generator_cancel_and_teardown_release_prefetch_budget(
    tmp_path, catalog, http_server, monkeypatch
):
    path = tmp_path / "cancel.parquet"
    pq.write_table(
        pa.table({"a": [1, 2], "pad": [b"x" * 20_000, b"y" * 20_000]}),
        path,
        row_group_size=1,
        compression="NONE",
        use_dictionary=False,
    )
    monkeypatch.setattr(parquet_ranges, "PARQUET_FOOTER_SAMPLE_SIZE", 4096)
    size = path.stat().st_size

    model = dict_to_data_model("Row", {"a": int})
    gen = ArrowGenerator(
        pa.schema([("a", pa.int64()), ("pad", pa.binary())]),
        model,
        columns=["a"],
        prefetch_max_size=1,
        format="parquet",
    )

    f1 = File(source=http_server, path="cancel.parquet", size=size)
    f1._set_stream(catalog, caching_enabled=False)
    assert asyncio.run(gen._prefetch_file(f1)) is True
    assert id(f1) in gen._parts
    assert gen._parts_bytes > 0
    gen.teardown()
    assert gen._parts == {}
    assert gen._parts_bytes == 0

    orig_fetch = HTTPFile._fetch_range
    in_chunk_fetch = threading.Event()
    allow_chunk_finish = threading.Event()

    def slow_chunk_fetch(self, start, end):
        if start < 100:
            in_chunk_fetch.set()
            allow_chunk_finish.wait(timeout=5)
        return orig_fetch(self, start, end)

    monkeypatch.setattr(HTTPFile, "_fetch_range", slow_chunk_fetch)
    f2 = File(source=http_server, path="cancel.parquet", size=size)
    f2._set_stream(catalog, caching_enabled=False)

    async def cancel_during_chunk_fetch():
        task = asyncio.create_task(gen._prefetch_file(f2))
        assert await asyncio.to_thread(in_chunk_fetch.wait, 5)
        assert gen._parts_bytes > 0
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        allow_chunk_finish.set()
        for _ in range(50):
            if gen._parts_bytes == 0:
                break
            await asyncio.sleep(0.01)
        assert gen._parts == {}
        assert gen._parts_bytes == 0

    asyncio.run(cancel_during_chunk_fetch())


def test_read_parquet_columns_missing_column_fetches_footer_once(
    tmp_path, test_session, http_server, http_requests, monkeypatch
):
    pq.write_table(pa.table({"a": [1]}), tmp_path / "f0.parquet")
    pq.write_table(pa.table({"a": [2], "b": ["x"]}), tmp_path / "f1.parquet")
    monkeypatch.setattr(arrow_mod, "PARTIAL_READ_PREFETCH_MAX_SIZE", 1)
    urls = [f"{http_server}/f0.parquet", f"{http_server}/f1.parquet"]
    chain = dc.read_parquet(
        urls,
        columns=["b"],
        settings={"prefetch": 2},
        session=test_session,
    )
    http_requests.clear()

    values = chain.to_values("b")

    assert sorted(values, key=lambda v: v or "") == [None, "x"]
    f0_calls = [r for r in http_requests if r[0].endswith("f0.parquet")]
    assert len(f0_calls) == 1


@pytest.mark.parametrize("prefetch", [2, 0])
def test_read_parquet_columns_fetches_footer_and_chunk_ranges_once_per_file(
    tmp_path, test_session, http_server, http_requests, monkeypatch, prefetch
):
    rng = np.random.default_rng(0)
    monkeypatch.setattr(arrow_mod, "PARTIAL_READ_PREFETCH_MAX_SIZE", 1)
    monkeypatch.setattr(parquet_ranges, "PARQUET_FOOTER_SAMPLE_SIZE", 128 * 1024)
    # Footer > 64 KiB so pyarrow alone would read the 64 KiB tail and then the footer.
    table = pa.table(
        {f"c{i}": rng.random(8_000) for i in range(10)}
    ).replace_schema_metadata({b"pad": b"x" * 35_000})
    urls = []
    for i in range(2):
        path = tmp_path / f"f{i}.parquet"
        pq.write_table(table, path, row_group_size=8_000)
        file_size = path.stat().st_size
        urls.append(f"{http_server}/f{i}.parquet")
    local = dc.read_parquet(
        tmp_path.as_uri(), columns=["c1", "c8"], session=test_session
    ).order_by("c1", "c8")
    chain = dc.read_parquet(
        urls,
        columns=["c1", "c8"],
        settings={"prefetch": prefetch},
        session=test_session,
    ).order_by("c1", "c8")
    http_requests.clear()

    assert chain.to_list("c1", "c8") == local.to_list("c1", "c8")
    # Per file: 1 footer sample + 2 non-adjacent column chunk ranges (not 4 sequential).
    assert len(http_requests) == 2 * 3
    fetched_bytes = sum(end - start for _, start, end in http_requests)
    assert 0 < fetched_bytes < 2 * (file_size // 2)


def test_to_parquet_null_first_chunk_single_file(tmp_path, test_session):
    chain = dc.read_values(
        id=[1, 2],
        score=[None, 0.5],
        label=[None, "abc"],
        count=[None, 42],
        flag=[None, True],
        tags=[None, ["x", "y"]],
        session=test_session,
    )
    out = tmp_path / "sparse.parquet"
    chain.to_parquet(out, chunk_size=1)

    # ClickHouse stores Array(T) without Nullable, coercing None -> [].
    is_sqlite = isinstance(test_session.catalog.warehouse, SQLiteWarehouse)
    expected_first_tags = None if is_sqlite else []

    table = pq.read_table(out)
    assert table.to_pydict() == {
        "id": [1, 2],
        "score": [None, 0.5],
        "label": [None, "abc"],
        "count": [None, 42],
        "flag": [None, True],
        "tags": [expected_first_tags, ["x", "y"]],
    }
    roundtrip = dc.read_parquet(out, session=test_session).order_by("id")
    assert roundtrip.to_list("id", "score", "label", "count", "flag", "tags") == [
        (1, None, None, None, None, expected_first_tags),
        (2, 0.5, "abc", 42, True, ["x", "y"]),
    ]


def test_to_parquet_null_first_chunk_partitioned(tmp_path, test_session):
    chain = dc.read_values(
        grp=["a", "b"],
        score=[None, 0.5],
        label=[None, "abc"],
        count=[None, 42],
        session=test_session,
    )
    out_dir = tmp_path / "parted"
    chain.to_parquet(out_dir, chunk_size=1, partition_cols=["grp"])

    table = pq.read_table(out_dir)
    rows = sorted(
        zip(
            table["grp"].to_pylist(),
            table["score"].to_pylist(),
            table["label"].to_pylist(),
            table["count"].to_pylist(),
            strict=True,
        )
    )
    assert rows == [("a", None, None, None), ("b", 0.5, "abc", 42)]


def test_to_parquet_containers_and_dynamic_dicts(tmp_path, test_session):
    class Item(dc.DataModel):
        a: int
        b: str | None = None

    chain = dc.read_values(
        id=[1, 2],
        strs=[[], ["x", "y"]],
        nums=[[None], [1, 2]],
        dyn=[{"x": 1}, {"x": 2, "y": 3}],
        opt_dict=[None, {"k": 7}],
        null_val_dict=[{"x": None}, {"x": 1}],
        items=[None, [Item(a=1, b="hi")]],
        output={
            "id": int,
            "strs": list[str],
            "nums": list[int | None],
            "dyn": dict[str, int],
            "opt_dict": dict[str, int] | None,
            "null_val_dict": dict[str, int | None],
            "items": list[Item] | None,
        },
        session=test_session,
    )
    out = tmp_path / "containers.parquet"
    chain.to_parquet(out, chunk_size=1)

    table = pq.read_table(out)
    assert table["strs"].to_pylist() == [[], ["x", "y"]]
    assert table["nums"].to_pylist() == [[None], [1, 2]]
    assert [dict(row) for row in table["dyn"].to_pylist()] == [
        {"x": 1},
        {"x": 2, "y": 3},
    ]
    assert table["opt_dict"].to_pylist()[0] is None
    assert dict(table["opt_dict"].to_pylist()[1]) == {"k": 7}
    assert [dict(row) for row in table["null_val_dict"].to_pylist()] == [
        {"x": None},
        {"x": 1},
    ]
    # ClickHouse stores Array(T) without Nullable, coercing None -> [].
    expected_first_items = (
        None if isinstance(test_session.catalog.warehouse, SQLiteWarehouse) else []
    )
    assert table["items"].to_pylist() == [
        expected_first_items,
        [{"a": 1, "b": "hi"}],
    ]


def test_to_parquet_nested_json_dicts_and_models_with_datetime_and_nulls(
    tmp_path, test_session
):
    class Ev(dc.DataModel):
        ts: datetime
        note: str | None = None

    dt1 = datetime(2025, 1, 2, 3, 4, 5, tzinfo=UTC)
    dt2 = datetime(2025, 6, 7, 8, 9, 10, tzinfo=UTC)

    chain = dc.read_records(
        [
            {
                "id": 1,
                "int_dict": {1: "a"},
                "dt_dict": {"k": dt1},
                "evs": [Ev(ts=dt1, note=None)],
                "dts": [],
            },
            {
                "id": 2,
                "int_dict": {2: "b"},
                "dt_dict": {"m": dt2},
                "evs": [Ev(ts=dt2, note="hi")],
                "dts": [dt2],
            },
        ],
        schema={
            "id": int,
            "int_dict": dict[int, str],
            "dt_dict": dict[str, datetime],
            "evs": list[Ev],
            "dts": list[datetime],
        },
        session=test_session,
    ).order_by("id")

    buf = io.BytesIO()
    chain.to_parquet(buf)
    assert pq.read_table(io.BytesIO(buf.getvalue())).num_rows == 2
    out = tmp_path / "nested_json.parquet"
    chain.to_parquet(out, chunk_size=1)

    tbl = pq.read_table(out)
    assert tbl.schema.field("int_dict").type == pa.map_(pa.string(), pa.string())
    assert tbl.schema.field("dt_dict").type == pa.map_(pa.string(), pa.string())
    assert tbl.schema.field("dts").type == pa.list_(pa.timestamp("us", tz="UTC"))
    assert [dict(row) for row in tbl["dt_dict"].to_pylist()] == [
        {"k": "2025-01-02T03:04:05Z"},
        {"m": "2025-06-07T08:09:10Z"},
    ]

    roundtrip = dc.read_parquet(out, session=test_session).order_by("id")
    assert roundtrip.to_list("id", "int_dict", "evs", "dts") == [
        (1, {1: "a"}, [Ev(ts=dt1, note=None)], []),
        (2, {2: "b"}, [Ev(ts=dt2, note="hi")], [dt2]),
    ]

    # Per-column retype fallback: mismatched runtime values keep inferred fields.
    raw = {"dt_dict": [{"k": dt1}], "bad_int": [{"k": "nope"}]}
    inferred = pa.Table.from_pydict(raw)
    resolved = _resolve_null_parquet_columns(
        inferred,
        raw,
        {"dt_dict": dict[str, datetime], "bad_int": dict[str, int]},
    )
    assert resolved.schema == inferred.schema


def _rich_parquet_chain(test_session):
    class Inner(dc.DataModel):
        k: str
        v: int | None = None

    class Outer(dc.DataModel):
        tag: str
        inner: Inner

    rows_data = [
        (0, None, None, "🚀" * 80, Outer(tag="t0", inner=Inner(k="a", v=None))),
        (
            1,
            0.5,
            {"a": 1, "b": 2},
            "é" * 160,
            Outer(tag="t1", inner=Inner(k="b", v=10)),
        ),
        (2, None, {"c": 3}, "z" * 600, Outer(tag="t2", inner=Inner(k="c", v=None))),
        (3, 1.5, {"d": 4}, "w" * 600, Outer(tag="t3", inner=Inner(k="d", v=20))),
        (4, 2.5, None, "v" * 600, Outer(tag="t4", inner=Inner(k="e", v=30))),
    ]
    chain = dc.read_values(
        id=[r[0] for r in rows_data],
        score=[r[1] for r in rows_data],
        dyn=[r[2] for r in rows_data],
        text=[r[3] for r in rows_data],
        outer=[r[4] for r in rows_data],
        output={
            "id": int,
            "score": float | None,
            "dyn": dict[str, int] | None,
            "text": str,
            "outer": Outer,
        },
        session=test_session,
    )
    return chain, rows_data


def test_to_parquet_max_row_group_bytes_multiple_row_groups_and_schemas(
    tmp_path, test_session
):
    chain, rows_data = _rich_parquet_chain(test_session)

    out = tmp_path / "bounded.parquet"
    chain.to_parquet(out, max_row_group_bytes=300)

    pf = pq.ParquetFile(out)
    assert pf.num_row_groups > 1

    table = pq.read_table(out)
    assert table.num_rows == len(rows_data)
    assert DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY in (table.schema.metadata or {})
    assert table.schema.field("score").type == pa.float64()
    assert table.schema.field("dyn").type == pa.map_(pa.string(), pa.int64())
    assert [None if v is None else dict(v) for v in table["dyn"].to_pylist()] == [
        r[2] for r in rows_data
    ]

    roundtrip = dc.read_parquet(out, session=test_session).order_by("id")
    assert roundtrip.to_list("id", "score", "text", "outer") == [
        (r[0], r[1], r[3], r[4]) for r in rows_data
    ]


def test_to_parquet_max_row_group_bytes_oversized_single_row(tmp_path, test_session):
    big_text = "x" * 2048
    big_vec = [float(i) for i in range(400)]
    chain = dc.read_values(
        id=[1, 2, 3],
        text=["a", big_text, "b"],
        vec=[[1.0], big_vec, [2.0]],
        session=test_session,
    )

    out = tmp_path / "oversized.parquet"
    chain.to_parquet(out, max_row_group_bytes=128)

    pf = pq.ParquetFile(out)
    assert pf.num_row_groups == 3
    assert [pf.metadata.row_group(i).num_rows for i in range(3)] == [1, 1, 1]

    roundtrip = dc.read_parquet(out, session=test_session).order_by("id")
    assert roundtrip.to_list("id", "text", "vec") == [
        (1, "a", [1.0]),
        (2, big_text, big_vec),
        (3, "b", [2.0]),
    ]

    single_out = tmp_path / "single_oversized"
    dc.read_values(
        id=[1], text=[big_text], vec=[big_vec], session=test_session
    ).to_parquet(single_out, max_row_group_bytes=128, max_shard_bytes=128)
    assert [p.name for p in sorted(single_out.iterdir())] == ["part-00000.parquet"]
    assert dc.read_parquet(single_out, session=test_session).to_list(
        "id", "text", "vec"
    ) == [(1, big_text, big_vec)]


@pytest.mark.parametrize("use_uri", [False, True])
def test_to_parquet_max_shard_bytes_roundtrip_and_metadata(
    tmp_path, test_session, use_uri
):
    chain, rows_data = _rich_parquet_chain(test_session)

    out_dir = tmp_path / "nested" / "shards"
    target = out_dir.as_uri() if use_uri else out_dir
    chain.to_parquet(target, max_shard_bytes=1024)

    shards = sorted(out_dir.iterdir())
    assert len(shards) >= 2
    assert [p.name for p in shards] == [
        f"part-{i:05d}.parquet" for i in range(len(shards))
    ]

    expected_schema = pq.read_schema(shards[0])
    assert DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY in (expected_schema.metadata or {})
    assert expected_schema.field("score").type == pa.float64()
    assert expected_schema.field("dyn").type == pa.map_(pa.string(), pa.int64())
    for shard in shards:
        shard_schema = pq.read_schema(shard)
        assert DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY in (shard_schema.metadata or {})
        assert shard_schema == expected_schema

    concatenated = pq.read_table(out_dir)
    assert concatenated.num_rows == len(rows_data)
    assert sorted(concatenated["id"].to_pylist()) == [r[0] for r in rows_data]

    roundtrip = dc.read_parquet(target, session=test_session).order_by("id")
    assert roundtrip.to_list("id", "score", "text", "outer") == [
        (r[0], r[1], r[3], r[4]) for r in rows_data
    ]


@pytest.mark.parametrize("max_shard_bytes", [None, 1024])
def test_to_parquet_empty_chain(tmp_path, test_session, max_shard_bytes):
    target = tmp_path / ("empty.parquet" if max_shard_bytes is None else "empty_shards")
    dc.read_values(
        id=[],
        name=[],
        tags=[],
        dyn=[],
        output={
            "id": int,
            "name": str,
            "tags": list[str],
            "dyn": dict[str, int],
        },
        session=test_session,
    ).to_parquet(target, max_shard_bytes=max_shard_bytes)

    if max_shard_bytes is None:
        assert target.exists()
        parquet_file = target
    else:
        shards = list(target.iterdir())
        assert [p.name for p in shards] == ["part-00000.parquet"]
        parquet_file = shards[0]

    tbl = pq.read_table(parquet_file)
    assert tbl.num_rows == 0
    assert tbl.column_names == ["id", "name", "tags", "dyn"]
    assert DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY in (tbl.schema.metadata or {})
    assert tbl.schema.field("id").type == pa.int64()
    assert tbl.schema.field("name").type == pa.string()
    assert tbl.schema.field("tags").type == pa.list_(pa.string())
    assert tbl.schema.field("dyn").type == pa.map_(pa.string(), pa.int64())

    roundtrip = dc.read_parquet(target, session=test_session)
    assert roundtrip.count() == 0
    assert set(roundtrip.schema) >= {"id", "name", "tags", "dyn"}


def test_to_parquet_byte_limit_validation_errors(tmp_path, test_session):
    chain = dc.read_values(id=[1, 2], grp=["a", "b"], session=test_session)

    invalid_values = [
        0,
        -5,
        True,
        False,
        1.5,
        float("nan"),
        float("inf"),
        float("-inf"),
    ]
    for bad in invalid_values:
        with pytest.raises(ValueError, match="chunk_size"):
            chain.to_parquet(tmp_path / "bad.parquet", chunk_size=bad)
        with pytest.raises(ValueError, match="max_row_group_bytes"):
            chain.to_parquet(tmp_path / "bad.parquet", max_row_group_bytes=bad)
        with pytest.raises(ValueError, match="max_shard_bytes"):
            chain.to_parquet(tmp_path / "bad_shards", max_shard_bytes=bad)
        with pytest.raises(ValueError, match="chunk_size"):
            chain.to_columnar_data_with_names(chunk_size=bad)
        with pytest.raises(ValueError, match="max_row_group_bytes"):
            chain.to_columnar_data_with_names(max_row_group_bytes=bad)

    with pytest.raises(ValueError, match="partition_cols"):
        chain.to_parquet(
            tmp_path / "bad_shards",
            partition_cols=["grp"],
            max_shard_bytes=1024,
        )
    with pytest.raises(ValueError, match="directory path"):
        chain.to_parquet(io.BytesIO(), max_shard_bytes=1024)


def test_to_parquet_max_row_group_bytes_respects_chunk_size_and_binaryio(
    tmp_path, test_session
):
    chain = dc.read_values(
        id=[1, 2, 3, 4, 5],
        text=["a", "b", "c", "d", "e"],
        session=test_session,
    )

    out = tmp_path / "chunk_capped.parquet"
    chain.to_parquet(out, chunk_size=2, max_row_group_bytes=10_000_000)

    pf = pq.ParquetFile(out)
    assert [pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)] == [
        2,
        2,
        1,
    ]

    buf = io.BytesIO()
    chain.to_parquet(buf, max_row_group_bytes=20)
    buf.seek(0)
    buf_pf = pq.ParquetFile(buf)
    assert buf_pf.num_row_groups > 1
    assert buf_pf.read().to_pydict()["id"] == [1, 2, 3, 4, 5]


def test_to_parquet_max_shard_bytes_default_row_group_cap_and_optional_model(
    tmp_path, test_session, monkeypatch
):
    class Payload(dc.DataModel):
        tag: str
        data: str

    recorded_caps: list[int | None] = []
    orig_columnar = dc.DataChain.to_columnar_data_with_names

    def spy_columnar(self, *args, **kwargs):
        recorded_caps.append(kwargs.get("max_row_group_bytes"))
        return orig_columnar(self, *args, **kwargs)

    monkeypatch.setattr(dc.DataChain, "to_columnar_data_with_names", spy_columnar)

    chain = dc.read_values(
        id=[1, 2],
        item=[None, Payload(tag="ok", data="x" * 600)],
        output={"id": int, "item": Payload | None},
        session=test_session,
    )

    small_dir = tmp_path / "small_cap"
    chain.to_parquet(small_dir, max_shard_bytes=512)
    large_dir = tmp_path / "large_cap"
    chain.to_parquet(large_dir, max_shard_bytes=64 * 1024 * 1024)
    explicit_dir = tmp_path / "explicit_cap"
    chain.to_parquet(
        explicit_dir, max_row_group_bytes=256, max_shard_bytes=64 * 1024 * 1024
    )

    assert recorded_caps == [512, 32 * 1024 * 1024, 256]

    shards = sorted(small_dir.iterdir())
    assert len(shards) == 2
    assert dc.read_parquet(small_dir, session=test_session).order_by("id").to_list(
        "id", "item"
    ) == [(1, None), (2, Payload(tag="ok", data="x" * 600))]


def _mapped_s3_fs_class(tmp_path):
    class MappedS3FS(LocalFileSystem):
        protocol = ("file", "s3")

        @classmethod
        def _strip_protocol(cls, path):
            if isinstance(path, str) and path.startswith("s3://"):
                rel = path.removeprefix("s3://").split("/", 1)[-1]
                return os.path.join(tmp_path, rel)
            return super()._strip_protocol(path)

    return MappedS3FS


def _make_failing_writer(
    *,
    fail_on_write: int = 1,
    exc_cls: type[BaseException] = RuntimeError,
    exc_msg: str = "boom",
    close_exc_cls: type[BaseException] | None = None,
    closed: list[bool] | None = None,
):
    writes = 0

    class _FailingWriter(pq.ParquetWriter):
        def write_table(self, table, row_group_size=None):
            nonlocal writes
            writes += 1
            if writes == fail_on_write:
                raise exc_cls(exc_msg)
            return super().write_table(table, row_group_size=row_group_size)

        def close(self):
            if closed is not None:
                closed.append(True)
            if close_exc_cls is not None and writes >= fail_on_write:
                try:
                    super().close()
                finally:
                    raise close_exc_cls()
            return super().close()

    return _FailingWriter


def test_to_parquet_sharded_rejects_existing_shards_and_preserves_unrelated_files(
    tmp_path, test_session, monkeypatch
):
    out_dir = tmp_path / "reused_shards"
    out_dir.mkdir()
    keep_file = out_dir / "keep.txt"
    keep_file.write_text("keep")

    first_chain = dc.read_values(
        id=list(range(10)), payload=["x" * 200] * 10, session=test_session
    )
    first_chain.to_parquet(out_dir, max_shard_bytes=500)
    initial_shards = sorted(out_dir.glob("part-*.parquet"))
    assert len(initial_shards) >= 2
    assert keep_file.read_text() == "keep"

    smaller_chain = dc.read_values(id=[99], payload=["y"], session=test_session)
    with pytest.raises(FileExistsError, match="part-"):
        smaller_chain.to_parquet(out_dir, max_shard_bytes=500)

    empty_chain = dc.read_values(
        id=[], payload=[], output={"id": int, "payload": str}, session=test_session
    )
    with pytest.raises(FileExistsError, match="part-"):
        empty_chain.to_parquet(out_dir, max_shard_bytes=500)

    assert sorted(out_dir.glob("part-*.parquet")) == initial_shards
    assert keep_file.read_text() == "keep"
    assert dc.read_parquet(initial_shards, session=test_session).order_by("id").to_list(
        "id"
    ) == [(i,) for i in range(10)]

    existing_file = tmp_path / "already_a_file.parquet"
    existing_file.write_bytes(b"not a dir")
    with pytest.raises(FileExistsError):
        smaller_chain.to_parquet(existing_file, max_shard_bytes=500)

    mapped_fs = _mapped_s3_fs_class(tmp_path)
    monkeypatch.setattr(
        ClientS3, "create_fs", classmethod(lambda cls, **kw: mapped_fs())
    )
    with pytest.raises(FileExistsError, match="part-"):
        smaller_chain.to_parquet("s3://bucket/reused_shards", max_shard_bytes=500)


@pytest.mark.parametrize(
    ("max_row_group_bytes", "rows", "oversized_text"),
    [
        pytest.param(None, [(i, "x") for i in range(100)], None, id="uniform-default"),
        pytest.param(10_000, [(i, "x") for i in range(100)], None, id="uniform-capped"),
        pytest.param(
            10_000,
            [(0, "a"), (1, "b"), (2, "z" * 400), (3, "c"), (4, "d")],
            "z" * 400,
            id="mixed-oversized",
        ),
    ],
)
def test_to_parquet_sharded_splits_oversized_and_mixed_rows(
    tmp_path, test_session, max_row_group_bytes, rows, oversized_text
):
    chain = dc.read_values(
        id=[r[0] for r in rows],
        text=[r[1] for r in rows],
        session=test_session,
    )

    out_dir = tmp_path / "split_shards"
    chain.to_parquet(
        out_dir,
        max_row_group_bytes=max_row_group_bytes,
        max_shard_bytes=90,
    )

    tables = [pq.read_table(s) for s in sorted(out_dir.iterdir())]
    assert len(tables) > 1
    for tbl in tables:
        assert tbl.num_rows >= 1
        if tbl.num_rows > 1:
            assert tbl.nbytes <= 90
    if oversized_text is not None:
        assert any(
            t.num_rows == 1 and t["text"].to_pylist() == [oversized_text]
            for t in tables
        )

    assert (
        dc.read_parquet(out_dir, session=test_session)
        .order_by("id")
        .to_list("id", "text")
        == rows
    )


@pytest.mark.parametrize("exc_cls", [OSError, KeyboardInterrupt])
def test_to_parquet_empty_chain_closes_writer_and_cleans_up_on_error(
    tmp_path, test_session, monkeypatch, exc_cls
):
    closed: list[bool] = []
    monkeypatch.setattr(
        pq,
        "ParquetWriter",
        _make_failing_writer(
            fail_on_write=1,
            exc_cls=exc_cls,
            exc_msg="empty write failed",
            closed=closed,
        ),
    )

    empty_chain = dc.read_values(
        id=[], name=[], output={"id": int, "name": str}, session=test_session
    )
    shard_dir = tmp_path / "empty_fail_shards"
    with pytest.raises(exc_cls, match="empty write failed"):
        empty_chain.to_parquet(shard_dir, max_shard_bytes=500)

    assert closed == [True]
    assert not shard_dir.exists()


@pytest.mark.parametrize("preexists", [False, True])
@pytest.mark.parametrize("use_s3", [False, True])
def test_to_parquet_sharded_cleans_up_newly_created_empty_dir_only(
    tmp_path, test_session, monkeypatch, preexists, use_s3
):
    if use_s3:
        mapped_fs = _mapped_s3_fs_class(tmp_path)
        monkeypatch.setattr(
            ClientS3, "create_fs", classmethod(lambda cls, **kw: mapped_fs())
        )

    local_dir = tmp_path / "shard_cleanup_dir"
    if preexists:
        local_dir.mkdir()
    target = f"s3://bucket/{local_dir.name}" if use_s3 else local_dir

    with pytest.raises(ZeroDivisionError, match="zero"):
        dc.read_values(id=[1], session=test_session).map(
            bad=lambda id: 1 // 0, output=int
        ).to_parquet(target, max_shard_bytes=500)

    assert local_dir.exists() is preexists
    if preexists:
        assert list(local_dir.iterdir()) == []

    monkeypatch.setattr(
        pq,
        "ParquetWriter",
        _make_failing_writer(fail_on_write=2, exc_msg="boom on shard 2"),
    )

    chain2 = dc.read_values(
        id=[1, 2], payload=["x" * 600, "y" * 600], session=test_session
    )
    with pytest.raises(RuntimeError, match="boom on shard 2"):
        chain2.to_parquet(target, max_shard_bytes=500)

    assert local_dir.exists() is preexists
    if preexists:
        assert list(local_dir.iterdir()) == []


def test_to_parquet_single_file_succeeds_on_write_only_fsspec(
    tmp_path, test_session, monkeypatch
):
    class WriteOnlyS3FS(_mapped_s3_fs_class(tmp_path)):
        def exists(self, path, **kwargs):
            raise PermissionError("exists denied")

        def info(self, path, **kwargs):
            raise PermissionError("info denied")

        def ls(self, path, detail=True, **kwargs):
            raise PermissionError("ls denied")

    monkeypatch.setattr(
        ClientS3, "create_fs", classmethod(lambda cls, **kw: WriteOnlyS3FS())
    )

    chain = dc.read_values(id=[1, 2, 3], text=["a", "b", "c"], session=test_session)
    chain.to_parquet("s3://write-only-bucket/single.parquet", max_row_group_bytes=20)

    written = tmp_path / "single.parquet"
    assert pq.read_table(written).to_pydict() == {
        "id": [1, 2, 3],
        "text": ["a", "b", "c"],
    }

    empty_chain = dc.read_values(
        id=[], text=[], output={"id": int, "text": str}, session=test_session
    )
    empty_chain.to_parquet("s3://write-only-bucket/empty.parquet")
    empty_tbl = pq.read_table(tmp_path / "empty.parquet")
    assert empty_tbl.num_rows == 0
    assert empty_tbl.column_names == ["id", "text"]


@pytest.mark.parametrize(
    "mode", ["path", "str", "bytesio", "sharded", "sharded_interrupt_close"]
)
def test_to_parquet_closes_writer_and_cleans_up_on_write_error(
    tmp_path, test_session, monkeypatch, mode
):
    closed: list[bool] = []
    close_exc_cls = KeyboardInterrupt if mode == "sharded_interrupt_close" else None
    monkeypatch.setattr(
        pq,
        "ParquetWriter",
        _make_failing_writer(
            fail_on_write=2,
            exc_msg="boom on write 2",
            close_exc_cls=close_exc_cls,
            closed=closed,
        ),
    )

    if mode.startswith("sharded"):
        out_dir = tmp_path / f"fail_{mode}"
        out_dir.mkdir()
        keep_file = out_dir / "keep.txt"
        keep_file.write_text("do not delete")
        chain = dc.read_values(
            id=[1, 2], payload=["x" * 600, "y" * 600], session=test_session
        )
        expected_exc = KeyboardInterrupt if close_exc_cls else RuntimeError
        with pytest.raises(expected_exc):
            chain.to_parquet(out_dir, max_shard_bytes=500)
        assert closed == [True, True]
        assert list(out_dir.glob("*.parquet")) == []
        assert keep_file.read_text() == "do not delete"
        return

    chain = dc.read_values(id=[1, 2, 3], text=["a", "b", "c"], session=test_session)
    out_path = tmp_path / f"partial_{mode}.parquet"
    target = (
        io.BytesIO()
        if mode == "bytesio"
        else (str(out_path) if mode == "str" else out_path)
    )
    with pytest.raises(RuntimeError, match="boom on write 2"):
        chain.to_parquet(target, chunk_size=1)
    assert closed == [True]
    if mode != "bytesio":
        assert not out_path.exists()


def test_to_parquet_invalid_kwargs_cleans_up_empty_file(
    tmp_path, test_session, monkeypatch
):
    import psutil

    proc = psutil.Process()
    root = os.path.realpath(tmp_path)

    def _guard_open_unlink(orig_fn):
        def _checked(path, *args, **kwargs):
            try:
                in_tmp = os.path.commonpath([os.path.realpath(path), root]) == root
            except ValueError:
                in_tmp = False
            if in_tmp:
                for f in proc.open_files():
                    try:
                        if os.path.exists(f.path) and os.path.samefile(f.path, path):
                            raise PermissionError(
                                f"Simulated Windows lock: {path} still open"
                            )
                    except OSError:
                        continue
            return orig_fn(path, *args, **kwargs)

        return _checked

    monkeypatch.setattr(os, "unlink", _guard_open_unlink(os.unlink))
    monkeypatch.setattr(os, "remove", _guard_open_unlink(os.remove))

    mapped_fs = _mapped_s3_fs_class(tmp_path)
    monkeypatch.setattr(
        ClientS3, "create_fs", classmethod(lambda cls, **kw: mapped_fs())
    )

    chain = dc.read_values(id=[1, 2], text=["a", "b"], session=test_session)
    for bad_kwargs, exc_cls, match in (
        ({"compression": "bogus_codec"}, pa.ArrowException, "Unsupported compression"),
        ({"not_a_parquet_kwarg": 1}, TypeError, "not_a_parquet_kwarg"),
    ):
        for use_str in (False, True):
            out_path = tmp_path / f"bad_{exc_cls.__name__}_{use_str}.parquet"
            with pytest.raises(exc_cls, match=match):
                chain.to_parquet(
                    str(out_path) if use_str else out_path,
                    **bad_kwargs,
                )
            assert not out_path.exists()

        shard_dir = tmp_path / f"bad_shards_{exc_cls.__name__}"
        with pytest.raises(exc_cls, match=match):
            chain.to_parquet(shard_dir, max_shard_bytes=500, **bad_kwargs)
        assert not shard_dir.exists()

        s3_name = f"bad_s3_{exc_cls.__name__}.parquet"
        with pytest.raises(exc_cls, match=match):
            chain.to_parquet(f"s3://bucket/{s3_name}", **bad_kwargs)
        assert not (tmp_path / s3_name).exists()

        uri_path = tmp_path / f"bad_uri_{exc_cls.__name__}.parquet"
        with pytest.raises(exc_cls, match=match):
            chain.to_parquet(uri_path.as_uri(), **bad_kwargs)
        assert not uri_path.exists()


def test_estimate_value_bytes_accuracy_and_defensive_guards():
    assert _estimate_value_bytes("x") == 5
    assert _estimate_value_bytes("") == 4
    assert _estimate_value_bytes(b"x") == 5
    assert _estimate_value_bytes(b"") == 4
    assert _estimate_value_bytes(None) == 8
    assert _estimate_value_bytes(True) == 1
    assert _estimate_value_bytes([True, False]) == 6
    assert _estimate_value_bytes(["x"] * 100) == 504
    assert _estimate_value_bytes({"a": 1, "b": 2}) == 30

    class ExtraModel(BaseModel):
        model_config = ConfigDict(extra="allow")
        a: int

    m = ExtraModel(a=1, b="hello")
    assert _estimate_value_bytes(m) == 8 + (4 + 5)

    class BadNbytes:
        def __init__(self, nbytes):
            self.nbytes = nbytes

    assert _estimate_value_bytes(BadNbytes(-100)) > 0
    assert _estimate_value_bytes(BadNbytes(True)) > 1
    assert _estimate_value_bytes(BadNbytes("invalid")) > 0

    class GoodNbytes:
        nbytes = 256

    assert _estimate_value_bytes(GoodNbytes()) == 256

    cyclic_list: list = []
    cyclic_list.append(cyclic_list)
    assert _estimate_value_bytes(cyclic_list) > 0

    cyclic_dict: dict = {}
    cyclic_dict["self"] = cyclic_dict
    assert _estimate_value_bytes(cyclic_dict) > 0


def test_annotated_allow_inf_nan_nullable_roundtrip_save_and_parquet(
    tmp_path, test_session
):
    class StepMetrics(DataModel):
        advantage: Annotated[float, AllowInfNan(False)] | None = None
        scores: list[Annotated[float, AllowInfNan(False)] | None] = Field(
            default_factory=list
        )

    chain = dc.read_values(
        id=[1, 2, 3],
        step=[
            StepMetrics(advantage=None, scores=[None, 1.0]),
            StepMetrics(advantage=1.25, scores=[2.5]),
            StepMetrics(advantage=None, scores=[]),
        ],
        top_adv=[None, 3.5, None],
        output={
            "id": int,
            "step": StepMetrics,
            "top_adv": Annotated[float, AllowInfNan(False)] | None,
        },
        session=test_session,
    )

    schema = chain.signals_schema
    assert schema.is_nullable_column(
        "step__advantage", schema.get_column_type("step__advantage")
    )
    assert schema.is_nullable_column("top_adv", schema.get_column_type("top_adv"))
    assert sorted(chain.filter(dc.func.isnone("step.advantage")).to_values("id")) == [
        1,
        3,
    ]
    ordered_ids = chain.order_by("step.advantage").to_values("id")
    assert ordered_ids[0] == 2 and set(ordered_ids[1:]) == {1, 3}

    ds_name = "ann_allow_inf_nan_ds"
    pq_path = tmp_path / "ann_allow_inf_nan.parquet"
    chain.save(ds_name)
    chain.to_parquet(pq_path, chunk_size=1)

    saved_before = dc.read_dataset(ds_name, session=test_session).order_by("id")
    pq_before = dc.read_parquet(pq_path, session=test_session).order_by("id")
    expected = [
        (1, None, [None, 1.0], None),
        (2, 1.25, [2.5], 3.5),
        (3, None, [], None),
    ]
    cols = ("id", "step.advantage", "step.scores", "top_adv")
    assert saved_before.to_list(*cols) == expected
    assert pq_before.to_list(*cols) == expected

    saved_store = {k: v.copy() for k, v in ModelStore.store.items()}
    try:
        ModelStore.store = {}
        saved_after = dc.read_dataset(ds_name, session=test_session).order_by("id")
        pq_after = dc.read_parquet(pq_path, session=test_session).order_by("id")
        assert saved_after.to_list(*cols) == expected
        assert pq_after.to_list(*cols) == expected
    finally:
        ModelStore.store = saved_store


def test_opaque_json_file_location_roundtrip_and_containers(tmp_path, test_session):
    class Note(DataModel):
        kind: Literal["note"] = "note"
        text: str

    class LocCarrier(DataModel):
        tag: str
        meta: dict[str, int]

    chain = dc.read_values(
        id=[1, 2, 3],
        file=[
            File(source="file:///a", path="a", location=None),
            File(
                source="file:///b",
                path="b",
                location={"type": "slice", "offset": 4, "size": 12},
            ),
            File(
                source="file:///c",
                path="c",
                location=[
                    {"type": "parquet_row", "row": 7},
                    {"type": "zip", "offset": 99},
                ],
            ),
        ],
        opt_file=[
            None,
            File(source="file:///d", path="d", location={"type": "slice", "offset": 1}),
            File(source="file:///e", path="e", location=None),
        ],
        file_list=[
            [],
            [
                File(
                    source="file:///f",
                    path="f",
                    location={"type": "parquet_row", "row": 2},
                )
            ],
            [File(source="file:///g", path="g", location=None)],
        ],
        file_map=[
            {},
            {"x": File(source="file:///h", path="h", location={"type": "zip"})},
            {"y": File(source="file:///i", path="i", location=None)},
        ],
        union_item=[
            Note(text="plain"),
            File(source="file:///j", path="j", location={"type": "slice", "offset": 8}),
            File(source="file:///k", path="k", location=None),
        ],
        carrier=[
            LocCarrier(tag="t1", meta={"a": 1}),
            LocCarrier(tag="t2", meta={"b": 2}),
            LocCarrier(tag="t3", meta={}),
        ],
        output={
            "id": int,
            "file": File,
            "opt_file": File | None,
            "file_list": list[File],
            "file_map": dict[str, File],
            "union_item": File | Note,
            "carrier": LocCarrier,
        },
        session=test_session,
    )

    pq_path = tmp_path / "opaque_json.parquet"
    chain.to_parquet(pq_path, chunk_size=1)

    arrow_schema = pq.read_schema(pq_path)
    assert pa.types.is_string(arrow_schema.field("file.location").type)
    assert pa.types.is_string(arrow_schema.field("opt_file.location").type)
    assert pa.types.is_map(arrow_schema.field("carrier.meta").type)

    rows = (
        dc.read_parquet(pq_path, session=test_session)
        .order_by("id")
        .to_list(
            "id", "file", "opt_file", "file_list", "file_map", "union_item", "carrier"
        )
    )
    assert rows[0][1].location is None
    assert rows[1][1].location == {"type": "slice", "offset": 4, "size": 12}
    assert rows[2][1].location == [
        {"type": "parquet_row", "row": 7},
        {"type": "zip", "offset": 99},
    ]
    assert rows[0][2] is None
    assert rows[1][2].location == {"type": "slice", "offset": 1}
    assert rows[0][3] == []
    assert rows[1][3][0].location == {"type": "parquet_row", "row": 2}
    assert rows[0][4] == {}
    assert rows[1][4]["x"].location == {"type": "zip"}
    assert isinstance(rows[0][5], Note)
    assert rows[1][5].location == {"type": "slice", "offset": 8}
    assert rows[2][5].location is None
    assert rows[0][6].meta == {"a": 1}

    # Partial select preserves OpaqueJson decoding and avoids decode on non-loc subsets.
    assert (
        dc.read_parquet(pq_path, session=test_session)
        .order_by("id")
        .select("id", "file.location")
        .to_list("id", "file.location")
    ) == [
        (1, None),
        (2, {"type": "slice", "offset": 4, "size": 12}),
        (3, [{"type": "parquet_row", "row": 7}, {"type": "zip", "offset": 99}]),
    ]
    assert (
        dc.read_parquet(pq_path, session=test_session)
        .order_by("id")
        .select("id", "file.path")
        .to_list("id", "file.path")
    ) == [(1, "a"), (2, "b"), (3, "c")]

    sel_pq_path = tmp_path / "selected_file_loc.parquet"
    chain.select("file.location").to_parquet(sel_pq_path, chunk_size=1)
    assert dc.read_parquet(sel_pq_path, session=test_session).to_list(
        "file.location"
    ) == [
        (None,),
        ({"type": "slice", "offset": 4, "size": 12},),
        ([{"type": "parquet_row", "row": 7}, {"type": "zip", "offset": 99}],),
    ]


def test_has_opaque_json_sibling_structs_and_output_model_roundtrip(
    tmp_path, test_session
):
    class SubLoc(DataModel):
        x: int
        loc: Annotated[dict | None, OpaqueJson] = None

    class PairLoc(DataModel):
        a: SubLoc
        b: SubLoc

    pair_arrow = pa.struct(
        [
            ("a", pa.struct([("x", pa.int64())])),
            ("b", pa.struct([("x", pa.int64()), ("loc", pa.string())])),
        ]
    )
    assert has_opaque_json(PairLoc, pair_arrow) is True

    # Hoisted OpaqueJson marker survives read_parquet into re-export.
    class TopLocRow(DataModel):
        id: int
        loc: Annotated[dict | None, OpaqueJson] = None

    c1 = dc.read_values(
        id=[1, 2],
        loc=[None, {"type": "slice", "offset": 5}],
        output={"id": int, "loc": Annotated[dict | None, OpaqueJson]},
        session=test_session,
    )
    pq1 = tmp_path / "top_loc_1.parquet"
    pq2 = tmp_path / "top_loc_2.parquet"
    c1.to_parquet(pq1, chunk_size=1)

    c_read = dc.read_parquet(pq1, output=TopLocRow, session=test_session)
    assert c_read.order_by("id").to_list("id", "loc") == [
        (1, None),
        (2, {"type": "slice", "offset": 5}),
    ]
    c_read.to_parquet(pq2, chunk_size=1)
    assert pa.types.is_string(pq.read_schema(pq2).field("loc").type)
    assert dc.read_parquet(pq2, output=TopLocRow, session=test_session).order_by(
        "id"
    ).to_list("id", "loc") == [
        (1, None),
        (2, {"type": "slice", "offset": 5}),
    ]


def test_bare_dict_and_list_dict_parquet_roundtrip(tmp_path, test_session):
    is_sqlite = isinstance(test_session.catalog.warehouse, SQLiteWarehouse)
    # ClickHouse maps list[T] | None to Array(...), which cannot hold NULL (None -> []).
    list_none = None if is_sqlite else []
    for idx, (col_type, values, expected_first) in enumerate(
        [
            (dict | None, [None, {"a": 1}], None),
            (list[dict], [[], [{"a": 1}]], []),
            (dict, [{"a": 1}, {"b": "x"}], {"a": 1}),
            (list[dict] | None, [None, [{"a": 1}]], list_none),
        ]
    ):
        pq_path = tmp_path / f"bare_dict_{idx}.parquet"
        dc.read_values(
            id=[1, 2],
            d=values,
            output={"id": int, "d": col_type},
            session=test_session,
        ).to_parquet(pq_path, chunk_size=1)
        assert pa.types.is_string(pq.read_schema(pq_path).field("d").type)
        assert dc.read_parquet(pq_path, session=test_session).order_by("id").to_list(
            "id", "d"
        ) == [(1, expected_first), (2, values[1])]

    class BareDictHolder(DataModel):
        meta: dict | None = None
        items: list[dict] = Field(default_factory=list)
        extra: dict | list[dict] | None = None

    nested_pq = tmp_path / "nested_bare_dict.parquet"
    dc.read_values(
        id=[1, 2, 3, 4],
        holders=[
            None,
            [],
            [BareDictHolder(meta=None, items=[], extra={"a": 1})],
            [
                BareDictHolder(
                    meta={"b": "x"},
                    items=[{"k": 1}, {"m": "y"}],
                    extra=[{"p": 2}],
                )
            ],
        ],
        output={"id": int, "holders": list[BareDictHolder] | None},
        session=test_session,
    ).to_parquet(nested_pq, chunk_size=1)
    assert dc.read_parquet(nested_pq, session=test_session).order_by("id").to_list(
        "id", "holders"
    ) == [
        (1, list_none),
        (2, []),
        (3, [BareDictHolder(meta=None, items=[], extra={"a": 1})]),
        (
            4,
            [
                BareDictHolder(
                    meta={"b": "x"},
                    items=[{"k": 1}, {"m": "y"}],
                    extra=[{"p": 2}],
                )
            ],
        ),
    ]
