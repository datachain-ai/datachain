import contextlib
import datetime as dt
import enum
import hashlib
import io
import json
import math
import os
import re
import uuid
from collections import Counter
from collections.abc import Generator, Iterator
from unittest.mock import ANY, patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import sqlalchemy
from datasets import ClassLabel, Dataset, Features
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

import datachain as dc
import datachain.query.dataset as query_dataset
from datachain import Column, func
from datachain.data_storage.warehouse import AbstractWarehouse
from datachain.dataset import DatasetStatus
from datachain.error import (
    DatasetInvalidVersionError,
    DatasetNotFoundError,
    DatasetVersionNotFoundError,
    InvalidDatasetNameError,
    InvalidNamespaceNameError,
    InvalidProjectNameError,
    ProjectCreateNotAllowedError,
    ProjectNotFoundError,
)
from datachain.func import string
from datachain.lib.arrow_format import DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY
from datachain.lib.arrow_write import write_parquet
from datachain.lib.data_model import DataModel
from datachain.lib.dc import C, DatasetPrepareError, Sys
from datachain.lib.dc.listings import read_listing_dataset
from datachain.lib.file import ArrowRow, File
from datachain.lib.hf import HFClassLabel
from datachain.lib.listing import LISTING_PREFIX, parse_listing_uri
from datachain.lib.listing_info import ListingInfo
from datachain.lib.model_store import ModelStore
from datachain.lib.settings import DEFAULT_PREFETCH
from datachain.lib.signal_schema import (
    SignalResolvingError,
    SignalResolvingTypeError,
    SignalSchema,
    SignalSchemaWarning,
)
from datachain.lib.udf import BindContext, BoundSpec, UDFAdapter, UdfError
from datachain.lib.udf_signature import UdfSignatureError
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.sql.types import Array, Float, Float32, Int64, SQLType, String
from datachain.utils import STUDIO_URL
from tests.utils import (
    ANY_VALUE,
    df_equal,
    skip_if_not_sqlite,
    sort_df,
    sorted_dicts,
)

DF_DATA = {
    "first_name": ["Alice", "Bob", "Charlie", "David", "Eva"],
    "age": [25, 30, 35, 40, 45],
    "city": ["New York", "Los Angeles", "Chicago", "Houston", "Phoenix"],
}

DF_DATA_NESTED_NOT_NORMALIZED = {
    "nA-mE": [
        {"first-SELECT": "Ivan"},
        {"first-SELECT": "Alice", "l--as@t": "Smith"},
        {"l--as@t": "Jones", "first-SELECT": "Bob"},
        {"first-SELECT": "Charlie", "l--as@t": "Brown"},
        {"first-SELECT": "David", "l--as@t": "White"},
        {"first-SELECT": "Eva", "l--as@t": "Black"},
    ],
    "AgE": [41, 25, 30, 35, 40, 45],
    "citY": ["San Francisco", "New York", "Los Angeles", None, "Houston", "Phoenix"],
}

DF_OTHER_DATA = {
    "last_name": ["Smith", "Jones"],
    "country": ["USA", "Russia"],
}


class MyFr(BaseModel):
    nnn: str
    count: int


class MyNested(BaseModel):
    label: str
    fr: MyFr


class Person(DataModel):
    name: str
    age: int
    city: str


features = sorted(
    [MyFr(nnn="n1", count=3), MyFr(nnn="n2", count=5), MyFr(nnn="n1", count=1)],
    key=lambda f: (f.nnn, f.count),
)

features_nested = [
    MyNested(fr=fr, label=f"label_{num}") for num, fr in enumerate(features)
]


def sort_files(files):
    return sorted(files, key=lambda f: (f.path, f.size))


def test_repr(test_session):
    chain = dc.read_values(
        sign1=features_nested, col1=["a", "b", "c"], session=test_session
    )
    assert (
        repr(chain)
        == """\
sign1: MyNested
  label: str
  fr: MyFr
    nnn: str
    count: int
col1: str
"""
    )

    # datachain without any columns
    assert repr(chain.select_except("col1", "sign1")) == "Empty DataChain"

    chain = chain.map(col2=lambda col1: col1 * 2)
    assert (
        repr(chain)
        == """\
sign1: MyNested
  label: str
  fr: MyFr
    nnn: str
    count: int
col1: str
col2: str
"""
    )

    chain = chain.mutate(countplusone=chain.column("sign1.fr.count") + 1)
    assert (
        repr(chain)
        == """\
sign1: MyNested
  label: str
  fr: MyFr
    nnn: str
    count: int
col1: str
col2: str
countplusone: int
"""
    )


def test_pandas_conversion(test_session):
    df = pd.DataFrame(DF_DATA)
    df1 = dc.read_pandas(df, session=test_session)
    df1 = df1.select("first_name", "age", "city").to_pandas()
    assert df_equal(df1, df)


def test_pandas_conversion_in_memory():
    df = pd.DataFrame(DF_DATA)
    chain = dc.read_pandas(df, in_memory=True)
    assert chain.session.catalog.in_memory is True
    assert chain.session.catalog.metastore.db.db_file == ":memory:"
    assert chain.session.catalog.warehouse.db.db_file == ":memory:"
    chain = chain.select("first_name", "age", "city").to_pandas()
    assert chain.equals(df)


@pytest.mark.parametrize("dtype", ["datetime64[ns]", "timestamp[ns][pyarrow]", object])
def test_pandas_datetimes_floored_to_microseconds_with_missing_as_none(
    test_session, dtype
):
    values = [pd.NaT, pd.Timestamp("2024-01-01 00:00:00.123456789"), pd.NaT]
    df = pd.DataFrame({"id": [1, 2, 3], "ts": pd.Series(values, dtype=dtype)})

    chain = dc.read_pandas(df, session=test_session).order_by("id")

    assert chain.to_values("ts") == [
        None,
        dt.datetime(2024, 1, 1, 0, 0, 0, 123456, tzinfo=dt.UTC),
        None,
    ]


def test_pandas_nullable_ints_with_na_as_none(test_session):
    df = pd.DataFrame({"id": [1, 2], "n": pd.Series([1, None], dtype="Int64")})

    chain = dc.read_pandas(df, session=test_session).order_by("id")

    assert chain.to_values("n") == [1, None]


@pytest.mark.parametrize("dtype", ["str", "category", object])
def test_pandas_text_columns_with_nan_as_none(test_session, dtype):
    df = pd.DataFrame({"id": [1, 2], "s": pd.Series(["a", np.nan], dtype=dtype)})

    chain = dc.read_pandas(df, session=test_session).order_by("id")

    assert chain.schema["s"] == str | None
    assert chain.to_values("s") == ["a", None]


@pytest.mark.parametrize("dtype", ["str", "category", "string[pyarrow]", object])
def test_pandas_all_missing_text_columns_as_nullable_str(test_session, dtype):
    df = pd.DataFrame({"id": [1, 2], "s": pd.Series([np.nan, np.nan], dtype=dtype)})

    chain = dc.read_pandas(df, session=test_session)

    assert chain.schema["s"] == str | None
    assert chain.to_values("s") == [None, None]


def test_pandas_lists_of_datetimes_floored_to_microseconds(test_session):
    ts = [pd.Timestamp("2024-01-01 00:00:00.123456789"), pd.Timestamp("2024-01-02")]
    df = pd.DataFrame({"user": [1, 1], "ts": ts})
    lists = df.groupby("user")["ts"].agg(list).reset_index()

    chain = dc.read_pandas(lists, session=test_session)

    assert chain.to_values("ts") == [
        [
            dt.datetime(2024, 1, 1, 0, 0, 0, 123456, tzinfo=dt.UTC),
            dt.datetime(2024, 1, 2, tzinfo=dt.UTC),
        ]
    ]


@pytest.mark.parametrize(
    "dtype,expected",
    [
        ("datetime64[ns]", dt.datetime | None),
        ("timestamp[ns][pyarrow]", dt.datetime | None),
        ("Int64", int | None),
        ("boolean", bool | None),
    ],
)
def test_pandas_all_missing_columns_keep_dtype_type(test_session, dtype, expected):
    df = pd.DataFrame({"id": [1, 2], "c": pd.Series([None, None], dtype=dtype)})

    chain = dc.read_pandas(df, session=test_session)

    assert chain.schema["c"] == expected
    assert chain.to_values("c") == [None, None]


@pytest.mark.parametrize("missing_first", [True, False])
def test_pandas_all_missing_columns_union_with_populated(test_session, missing_first):
    missing = dc.read_pandas(
        pd.DataFrame(
            {
                "id": [1],
                "n": pd.Series([None], dtype="Int64"),
                "ts": pd.Series([None], dtype="datetime64[ns]"),
            }
        ),
        session=test_session,
    )
    populated = dc.read_pandas(
        pd.DataFrame({"id": [2], "n": [5], "ts": [pd.Timestamp("2024-01-01")]}),
        session=test_session,
    )

    chain = missing.union(populated) if missing_first else populated.union(missing)

    assert (chain.schema["n"], chain.schema["ts"]) == (int | None, dt.datetime | None)
    assert chain.order_by("id").to_list("n", "ts") == [
        (None, None),
        (5, dt.datetime(2024, 1, 1, tzinfo=dt.UTC)),
    ]


def test_pandas_all_missing_column_carried_through_merge(test_session):
    ids = dc.read_values(id=[1, 2], session=test_session)
    missing = dc.read_pandas(
        pd.DataFrame({"id": [1], "n": pd.Series([None], dtype="Int64")}),
        session=test_session,
    )

    chain = ids.merge(missing, on="id", inner=False)

    assert chain.schema["n"] == int | None
    assert chain.order_by("id").to_values("n") == [None, None]


def test_read_records_pandas_timestamps_floored_to_microseconds(test_session):
    ts = pd.Timestamp("2024-01-01 00:00:00.123456789", tz="Europe/Berlin")

    chain = dc.read_records(
        [{"ts": ts}], schema={"ts": dt.datetime}, session=test_session
    )

    assert chain.to_values("ts") == [
        dt.datetime(2023, 12, 31, 23, 0, 0, 123456, tzinfo=dt.UTC)
    ]


def test_map_returning_pandas_timestamps_floored_to_microseconds(test_session):
    ts = pd.Timestamp("2024-01-01 00:00:00.123456789", tz="Europe/Berlin")

    chain = dc.read_values(id=[1], session=test_session).map(
        ts=lambda id: ts, output=dt.datetime
    )

    assert chain.to_values("ts") == [
        dt.datetime(2023, 12, 31, 23, 0, 0, 123456, tzinfo=dt.UTC)
    ]


def test_pandas_uppercase_columns(test_session):
    data = {
        "FirstName": ["Alice", "Bob", "Charlie", "David", "Eva"],
        "Age": [25, 30, 35, 40, 45],
        "City": ["New York", "Los Angeles", "Chicago", "Houston", "Phoenix"],
    }
    df = dc.read_pandas(pd.DataFrame(data), session=test_session).to_pandas()
    assert all(col not in df.columns for col in data)
    assert all(col.lower() in df.columns for col in data)


def test_pandas_incorrect_column_names(test_session):
    with pytest.raises(DataChainParamsError):
        dc.read_pandas(
            pd.DataFrame({"First Name": ["Alice", "Bob", "Charlie", "David", "Eva"]}),
            session=test_session,
        )

    with pytest.raises(DataChainParamsError):
        dc.read_pandas(
            pd.DataFrame({"": ["Alice", "Bob", "Charlie", "David", "Eva"]}),
            session=test_session,
        )

    with pytest.raises(DataChainParamsError):
        dc.read_pandas(
            pd.DataFrame({"First@Name": ["Alice", "Bob", "Charlie", "David", "Eva"]}),
            session=test_session,
        )


def test_from_features_basic(test_session):
    ds = dc.read_records([{"seed": 0}], schema={"seed": int}, session=test_session)
    ds = ds.gen(lambda prm: [File(path="")] * 5, params="seed", output={"file": File})

    ds_name = "my_ds"
    ds.save(ds_name)
    ds = dc.read_dataset(name=ds_name)

    assert isinstance(ds._query.feature_schema, dict)
    assert isinstance(ds.signals_schema, SignalSchema)
    assert ds.schema.keys() == {"file"}
    assert set(ds.schema.values()) == {File}


def test_read_records_basic_in_memory():
    ds = dc.read_records([{"seed": 0}], schema={"seed": int}, in_memory=True)
    assert ds.session.catalog.in_memory is True
    assert ds.session.catalog.metastore.db.db_file == ":memory:"
    assert ds.session.catalog.warehouse.db.db_file == ":memory:"
    ds = ds.gen(lambda prm: [File(path="")] * 5, params="seed", output={"file": File})

    ds_name = "my_ds"
    ds.save(ds_name)
    ds = dc.read_dataset(name=ds_name, in_memory=True)

    assert isinstance(ds._query.feature_schema, dict)
    assert isinstance(ds.signals_schema, SignalSchema)
    assert ds.schema.keys() == {"file"}
    assert set(ds.schema.values()) == {File}


def test_read_json_in_memory_inside_persistent_session_lists_nothing_there(
    catalog_tmpfile, tmp_dir
):
    results = tmp_dir / "results"
    results.mkdir()
    (results / "r1.json").write_text('{"id": 1}')

    with dc.Session("persistent", catalog=catalog_tmpfile):
        chain = dc.read_json(results.as_uri(), in_memory=True)
        assert chain.to_values("json.id") == [1]

    assert catalog_tmpfile.listings() == []


def test_read_storage_in_memory_inside_configured_session_uses_no_config(tmp_dir):
    with dc.Session("p", client_config={"anon": True}):
        chain = dc.read_storage(tmp_dir.as_uri(), in_memory=True)

    assert chain.session.catalog.client_config == {}


def test_list_storage_in_memory_inside_configured_session_saves_with_no_config(
    tmp_dir,
):
    with dc.Session("p", client_config={"anon": True}):
        listing = dc.list_storage(tmp_dir.as_uri(), in_memory=True)

        assert listing.session.catalog.client_config == {}


def test_read_storage_inside_configured_in_memory_session_uses_its_config(tmp_dir):
    with dc.Session("m", client_config={"anon": True}, in_memory=True):
        chain = dc.read_storage(tmp_dir.as_uri(), in_memory=True)

    assert chain.session.catalog.client_config == {"anon": True}


def test_map_in_memory_with_studio_workers_and_parallel_defaults_runs(monkeypatch):
    monkeypatch.setenv(
        "DATACHAIN_DISTRIBUTED", "tests.unit.test_catalog_loader.DistributedClass"
    )
    monkeypatch.delenv("DATACHAIN_DISTRIBUTED_DISABLED", raising=False)
    monkeypatch.setenv("DATACHAIN_SETTINGS_WORKERS", "2")
    monkeypatch.setenv("DATACHAIN_SETTINGS_PARALLEL", "2")

    chain = dc.read_values(x=[1, 2, 3], in_memory=True).map(
        y=lambda x: x + 1, output=int
    )

    assert sorted(chain.to_values("y")) == [2, 3, 4]


def test_map_in_memory_with_explicit_workers_raises():
    chain = (
        dc.read_values(x=[1, 2, 3], in_memory=True)
        .settings(workers=2)
        .map(y=lambda x: x + 1, output=int)
    )

    with pytest.raises(RuntimeError, match="In-memory databases cannot be used"):
        chain.to_values("y")


def test_map_in_memory_with_explicit_parallel_raises():
    chain = (
        dc.read_values(x=[1, 2, 3], in_memory=True)
        .settings(parallel=2)
        .map(y=lambda x: x + 1, output=int)
    )

    with pytest.raises(RuntimeError, match="In-memory databases cannot be used"):
        chain.to_values("y")


def test_union_in_memory_with_persistent_chain_raises(test_session):
    in_memory = dc.read_values(x=[1], in_memory=True)
    persistent = dc.read_values(x=[1], session=test_session)

    with pytest.raises(ValueError, match="in-memory chain with a persistent one"):
        in_memory.union(persistent)


def test_union_persistent_with_in_memory_chain_raises(test_session):
    in_memory = dc.read_values(x=[1], in_memory=True)
    persistent = dc.read_values(x=[1], session=test_session)

    with pytest.raises(ValueError, match="in-memory chain with a persistent one"):
        persistent.union(in_memory)


def test_merge_in_memory_with_persistent_chain_raises(test_session):
    in_memory = dc.read_values(x=[1], in_memory=True)
    persistent = dc.read_values(x=[1], session=test_session)

    with pytest.raises(ValueError, match="in-memory chain with a persistent one"):
        in_memory.merge(persistent, on="x")


def test_subtract_in_memory_with_persistent_chain_raises(test_session):
    in_memory = dc.read_values(x=[1], in_memory=True)
    persistent = dc.read_values(x=[1], session=test_session)

    with pytest.raises(ValueError, match="in-memory chain with a persistent one"):
        in_memory.subtract(persistent, on="x")


def test_read_records_and_gen(test_session):
    ds = dc.read_records([{"seed": 0}], schema={"seed": int}, session=test_session)
    ds = ds.gen(
        lambda prm: list(zip([File(path="")] * len(features), features, strict=False)),
        params="seed",
        output={"file": File, "t1": MyFr},
    )

    assert [r[1] for r in ds.order_by("t1.nnn", "t1.count").to_list()] == features


def test_read_records_populates_dataset_metadata(test_session):
    chain = dc.read_records([{"seed": 0}], schema={"seed": int}, session=test_session)

    dataset = test_session.catalog.get_dataset(
        chain.name,
        versions=[chain.version],
        include_preview=True,
    )
    version = dataset.get_version(chain.version)

    assert version.status == DatasetStatus.COMPLETE
    assert version.num_objects == 1
    assert version.size is not None
    assert version.preview
    assert version.preview[0]["seed"] == 0


def test_read_record_empty_chain_with_schema(test_session):
    schema = {"my_file": File, "my_col": int}
    ds = dc.read_records([], schema=schema, session=test_session)

    ds_name = "my_ds"
    ds.save(ds_name)
    ds = dc.read_dataset(name=ds_name)

    assert isinstance(ds._query.feature_schema, dict)
    assert isinstance(ds.signals_schema, SignalSchema)
    assert ds.schema.keys() == {"my_file", "my_col"}
    assert set(ds.schema.values()) == {File, int}
    assert ds.count() == 0

    # check that columns have actually been created from schema
    catalog = test_session.catalog
    dr = catalog.warehouse.dataset_rows(
        catalog.get_dataset(ds_name, versions=["1.0.0"])
    )
    assert sorted([c.name for c in dr.columns]) == sorted(
        ds.signals_schema.db_signals()
    )


def test_empty(test_session):
    assert (
        dc.read_records([], schema={"file": File}, session=test_session).empty is True
    )


def test_read_records_with_file_objects(test_session):
    """Test that read_records automatically flattens DataModel objects."""
    # Create File objects
    file1 = File(path="file1.txt", size=100, source="s3://bucket")
    file2 = File(path="file2.txt", size=200, source="s3://bucket")
    file3 = File(path="file3.txt", size=300, source="s3://bucket")

    # DataModel objects are automatically flattened - no need to manually create
    # flattened dictionaries anymore!
    records = [
        {"file": file1},
        {"file": file2},
        {"file": file3},
    ]

    # Insert records
    ds = dc.read_records(records, schema={"file": File}, session=test_session)

    assert ds.count() == 3

    # Verify we can retrieve File objects back
    files = ds.order_by("file.path").to_values("file")
    assert len(files) == 3
    assert all(isinstance(f, File) for f in files)
    assert files[0].path == "file1.txt"
    assert files[0].size == 100
    assert files[1].path == "file2.txt"
    assert files[1].size == 200
    assert files[2].path == "file3.txt"
    assert files[2].size == 300


def test_read_records_with_nested_datamodel(test_session):
    """Test that read_records automatically flattens nested DataModel objects."""
    # Create nested DataModel objects
    record1 = MyNested(label="first", fr=MyFr(nnn="n1", count=3))
    record2 = MyNested(label="second", fr=MyFr(nnn="n2", count=5))
    record3 = MyNested(label="third", fr=MyFr(nnn="n1", count=1))

    # DataModel objects are automatically flattened, including nested ones
    records = [
        {"data": record1},
        {"data": record2},
        {"data": record3},
    ]

    # Insert records
    ds = dc.read_records(records, schema={"data": MyNested}, session=test_session)

    assert ds.count() == 3

    # Verify we can retrieve nested DataModel objects back
    nested_objs = ds.order_by("data.label").to_values("data")
    assert len(nested_objs) == 3
    assert all(isinstance(obj, MyNested) for obj in nested_objs)

    # Verify first record
    assert nested_objs[0].label == "first"
    assert nested_objs[0].fr.nnn == "n1"
    assert nested_objs[0].fr.count == 3

    # Verify second record
    assert nested_objs[1].label == "second"
    assert nested_objs[1].fr.nnn == "n2"
    assert nested_objs[1].fr.count == 5

    # Verify third record
    assert nested_objs[2].label == "third"
    assert nested_objs[2].fr.nnn == "n1"
    assert nested_objs[2].fr.count == 1


@skip_if_not_sqlite
def test_read_records_with_iterator_is_lazy(test_session, monkeypatch):
    from datachain.data_storage.sqlite import SQLiteWarehouse

    # Use a small batch size to ensure multiple batches with our test data
    BATCH_SIZE = 100  # noqa: N806
    monkeypatch.setattr(SQLiteWarehouse, "INSERT_BATCH_SIZE", BATCH_SIZE)

    TOTAL_RECORDS = 1000  # noqa: N806
    yielded_count = 0
    batch_executions = []

    def record_generator():
        nonlocal yielded_count
        for i in range(TOTAL_RECORDS):
            yielded_count += 1
            yield {"id": i, "value": i * 2}

    original_executemany = test_session.catalog.warehouse.db.executemany

    def spy_executemany(stmt, params):
        batch_executions.append(
            {"yielded_so_far": yielded_count, "batch_size": len(params)}
        )

        return original_executemany(stmt, params)

    monkeypatch.setattr(
        test_session.catalog.warehouse.db, "executemany", spy_executemany
    )

    ds = dc.read_records(
        record_generator(), schema={"id": int, "value": int}, session=test_session
    )

    expected_batches = (TOTAL_RECORDS + BATCH_SIZE - 1) // BATCH_SIZE
    assert len(batch_executions) == expected_batches, (
        f"Expected {expected_batches} batch executions, got {len(batch_executions)}"
    )

    assert yielded_count == TOTAL_RECORDS, (
        f"Not all records were yielded (only {yielded_count}/{TOTAL_RECORDS})"
    )

    # Verify each batch processed incrementally, not all at once
    for i, batch_info in enumerate(batch_executions):
        # At each batch execution, only records up to that batch should be yielded
        # (with some buffer for the next batch being prepared)
        max_expected = (i + 2) * BATCH_SIZE  # +2 to allow for next batch preparation
        assert batch_info["yielded_so_far"] <= max_expected, (
            f"Batch {i}: too many records yielded ({batch_info['yielded_so_far']})"
        )

    # Verify data integrity
    assert ds.count() == TOTAL_RECORDS
    df = ds.order_by("id").select("id", "value").to_pandas()
    assert len(df) == TOTAL_RECORDS
    assert df.iloc[0]["id"] == 0
    assert df.iloc[999]["id"] == 999
    assert df.iloc[999]["value"] == 1998


def test_read_records_with_pre_flattened_data(test_session):
    records = [
        {"person__name": "Alice", "person__age": 30, "person__city": "NYC"},
        {"person__name": "Bob", "person__age": 25, "person__city": "LA"},
        {"person__name": "Charlie", "person__age": 35, "person__city": "SF"},
    ]

    ds = dc.read_records(records, schema={"person": Person}, session=test_session)

    assert ds.count() == 3

    people = ds.order_by("person.name").to_values("person")
    assert len(people) == 3
    assert all(isinstance(p, Person) for p in people)

    assert people[0].name == "Alice"
    assert people[0].age == 30
    assert people[0].city == "NYC"

    assert people[1].name == "Bob"
    assert people[1].age == 25
    assert people[1].city == "LA"

    assert people[2].name == "Charlie"
    assert people[2].age == 35
    assert people[2].city == "SF"


def test_read_records_mixed_flatten_plan_per_call(test_session, mocker):
    spy = mocker.spy(SignalSchema, "db_signals")
    p1 = Person(name="Alice", age=30, city="NYC")
    p2 = Person(name="Bob", age=25, city="LA")
    flat = {"id": 2, "person__name": "Bob", "person__age": 25, "person__city": "LA"}
    rows = [
        {"id": 1, "person": p1, "tag": 7},
        {**flat, "tag__str": "hi"},
        {"id": 3, "person": p2, "tag": None},
        {**flat, "id": 4, "tag": "ok"},
    ]
    schema = {"id": int, "person": Person, "tag": int | str | None}
    ds = dc.read_records(rows, schema=schema, session=test_session)
    named = [c.kwargs["name"] for c in spy.call_args_list if "name" in c.kwargs]
    assert sorted(named) == ["person", "tag"]
    got = ds.order_by("id").to_list("id", "person", "tag")
    assert got == [(1, p1, 7), (2, p2, "hi"), (3, p2, None), (4, p2, "ok")]
    ds = dc.read_records([{"person": 5}], schema={"person": int}, session=test_session)
    assert ds.to_values("person") == [5]


def test_empty_chain_skip_udf_run(test_session):
    # Test that UDF is not called for empty chain
    with patch.object(UDFAdapter, "run") as mock_udf_run:
        (
            dc.read_records([], schema={"val": int}, session=test_session)
            .map(lambda val: val * 2, params="val", output={"val2": int})
            .exec()
        )
        mock_udf_run.assert_not_called()


def test_datasets(test_session):
    ds = dc.datasets(column="dataset", session=test_session)
    datasets = [d for d in ds.to_values("dataset") if d.name == "fibonacci"]
    assert len(datasets) == 0

    dc.read_values(fib=[1, 1, 2, 3, 5, 8], session=test_session).save("fibonacci")

    ds = dc.datasets(column="dataset", session=test_session)
    datasets = [d for d in ds.to_values("dataset") if d.name == "fibonacci"]
    assert len(datasets) == 1
    assert datasets[0].num_objects == 6

    ds = dc.datasets(column="foo", session=test_session)
    datasets = [d for d in ds.to_values("foo") if d.name == "fibonacci"]
    assert len(datasets) == 1
    assert datasets[0].num_objects == 6


def test_datasets_without_column_name(test_session):
    dc.read_values(fib=[1, 1, 2, 3, 5, 8], session=test_session).save("fibonacci")
    ds = dc.datasets(session=test_session)
    names = [name for name in ds.to_values("name") if name == "fibonacci"]
    assert len(names) == 1


def test_datasets_studio(studio_datasets, test_session):
    dc.read_values(fib=[1, 1, 2, 3, 5, 8], session=test_session).save("fibonacci")
    ds = dc.datasets(column="dataset", studio=True, session=test_session)
    # Local datasets are not included in the list
    datasets = [d for d in ds.to_values("dataset") if d.name == "fibonacci"]
    assert len(datasets) == 0

    # Studio datasets are included in the list
    datasets = [d for d in ds.to_values("dataset") if d.name == "cats"]
    assert len(datasets) == 1
    assert datasets[0].num_objects == 6

    # Exclude studio datasets
    ds = dc.datasets(column="dataset", studio=False, session=test_session)
    datasets = [d for d in ds.to_values("dataset") if d.name == "cats"]
    assert len(datasets) == 0


def test_describe_in_memory_after_in_memory_save_finds_it():
    dc.read_values(x=[1, 2], in_memory=True).save("in_memory_ds")

    description = dc.describe("in_memory_ds", in_memory=True)

    assert description.selected_version.num_objects == 2


def test_datasets_in_memory():
    ds = dc.datasets(column="dataset", in_memory=True)
    assert ds.session.catalog.in_memory is True
    assert ds.session.catalog.metastore.db.db_file == ":memory:"
    assert ds.session.catalog.warehouse.db.db_file == ":memory:"
    datasets = [d for d in ds.to_values("dataset") if d.name == "fibonacci"]
    assert len(datasets) == 0

    dc.read_values(fib=[1, 1, 2, 3, 5, 8], in_memory=True).save("fibonacci")

    ds = dc.datasets(column="dataset", in_memory=True)
    assert ds.session.catalog.in_memory is True
    assert ds.session.catalog.metastore.db.db_file == ":memory:"
    assert ds.session.catalog.warehouse.db.db_file == ":memory:"
    datasets = [d for d in ds.to_values("dataset") if d.name == "fibonacci"]
    assert len(datasets) == 1
    assert datasets[0].num_objects == 6

    ds = dc.datasets(column="foo", in_memory=True)
    assert ds.session.catalog.in_memory is True
    assert ds.session.catalog.metastore.db.db_file == ":memory:"
    assert ds.session.catalog.warehouse.db.db_file == ":memory:"
    datasets = [d for d in ds.to_values("foo") if d.name == "fibonacci"]
    assert len(datasets) == 1
    assert datasets[0].num_objects == 6


@pytest.mark.parametrize(
    "attrs,result",
    [
        (["number"], ["evens", "primes"]),
        (["num=prime"], ["primes"]),
        (["num=even"], ["evens"]),
        (["num=*"], ["evens", "primes"]),
        (["num=*", "small"], ["primes"]),
        (["letter"], ["letters"]),
        (["missing"], []),
        (["num=*", "missing"], []),
        (None, ["evens", "letters", "primes"]),
        ([], ["evens", "letters", "primes"]),
    ],
)
def test_datasets_filtering(test_session, attrs, result):
    dc.read_values(num=[1, 2, 3], session=test_session).save(
        "primes", attrs=["number", "num=prime", "small"]
    )

    dc.read_values(num=[2, 4, 6], session=test_session).save(
        "evens", attrs=["number", "num=even"]
    )

    dc.read_values(letter=["a", "b", "c"], session=test_session).save(
        "letters", attrs=["letter"]
    )

    assert sorted(
        dc.datasets(attrs=attrs, session=test_session).to_values("name")
    ) == sorted(result)


def test_listings(test_session, tmp_dir):
    df = pd.DataFrame(DF_DATA)
    df.to_parquet(tmp_dir / "df.parquet")

    uri = tmp_dir.as_uri()
    dc.read_storage(uri, session=test_session).exec()

    # check that listing is not returned as normal dataset
    assert not any(
        n.startswith(LISTING_PREFIX)
        for n in dc.datasets(session=test_session).to_values("name")
    )

    listings = list(dc.listings(session=test_session).to_values("listing"))
    assert len(listings) == 1
    listing = listings[0]
    assert isinstance(listing, ListingInfo)
    assert listing.uri.rstrip("/") == uri
    assert listing.is_expired is False
    assert listing.expires
    assert listing.version == "1.0.0"
    assert listing.num_objects == 1
    # Exact number if unreliable here since it depends on the PyArrow version
    assert listing.size > 1000
    assert listing.size < 5000
    assert listing.status == 4


def test_listings_reindex(test_session, tmp_dir):
    df = pd.DataFrame(DF_DATA)
    df.to_parquet(tmp_dir / "df.parquet")

    uri = tmp_dir.as_uri()

    dc.read_storage(uri, session=test_session).exec()
    assert len(list(dc.listings(session=test_session).to_values("listing"))) == 1

    dc.read_storage(uri, session=test_session).exec()
    assert len(list(dc.listings(session=test_session).to_values("listing"))) == 1

    dc.read_storage(uri, session=test_session, update=True).exec()
    listings = list(dc.listings(session=test_session).to_values("listing"))
    assert len(listings) == 1
    assert listings[0].uri.rstrip("/") == uri
    assert listings[0].version == "1.0.0"


def test_listings_reindex_subpath_local_file_system(test_session, tmp_dir):
    subdir = tmp_dir / "subdir"
    os.mkdir(subdir)

    df = pd.DataFrame(DF_DATA)
    df.to_parquet(tmp_dir / "df.parquet")
    df.to_parquet(tmp_dir / "df2.parquet")
    df.to_parquet(subdir / "df3.parquet")

    assert dc.read_storage(tmp_dir.as_uri(), session=test_session).count() == 3
    assert dc.read_storage(subdir.as_uri(), session=test_session).count() == 1


def test_read_storage_plain_local_path_keeps_root(test_session, tmp_dir, monkeypatch):
    monkeypatch.chdir(tmp_dir)

    nested = tmp_dir / "nested"
    nested.mkdir()
    (nested / "file.txt").write_text("data")

    files = dc.read_storage(tmp_dir, session=test_session).to_values("file")

    assert len(files) == 1
    assert files[0].source == tmp_dir.as_uri()
    assert files[0].path == "nested/file.txt"


@pytest.mark.parametrize(
    "uri_factory",
    [
        lambda p: p,
        lambda p: p.as_uri(),
        lambda p: p.as_uri() + "/",
        lambda p: f"{p}{os.sep}",
    ],
)
def test_read_storage_local_variants_consistent(test_session, tmp_dir, uri_factory):
    nested = tmp_dir / "dir" / "file.bin"
    nested.parent.mkdir(parents=True)
    nested.write_bytes(b"x")

    uri = uri_factory(tmp_dir)
    files = dc.read_storage(uri, session=test_session).to_values("file")

    assert len(files) == 1
    assert files[0].source == tmp_dir.as_uri()
    assert files[0].path == "dir/file.bin"


@pytest.mark.parametrize("version", [None, "1.0.0"])
def test_listings_read_listing_dataset(test_session, tmp_dir, version):
    df = pd.DataFrame(DF_DATA)
    df.to_parquet(tmp_dir / "df.parquet")
    uri = tmp_dir.as_uri()

    ds_name, _, _ = parse_listing_uri(uri)
    dc.read_storage(uri, session=test_session).exec()

    chain, listing_version = read_listing_dataset(
        ds_name, version=version, session=test_session
    )
    assert listing_version.num_objects == 1
    assert listing_version.size > 1000
    assert listing_version.size < 5000
    assert listing_version.status == 4

    assert chain.count() == 1
    files = chain.to_values("file")
    assert len(files) == 1
    assert files[0].path == "df.parquet"
    assert files[0].source == uri


def test_listings_read_listing_dataset_with_subpath(test_session, tmp_dir):
    subdir = tmp_dir / "subdir"
    os.mkdir(subdir)

    df = pd.DataFrame(DF_DATA)
    df.to_parquet(tmp_dir / "df.parquet")
    df.to_parquet(tmp_dir / "df2.parquet")
    df.to_parquet(subdir / "df3.parquet")

    ds_name, _, _ = parse_listing_uri(tmp_dir.as_uri())
    ds_name = ds_name.removeprefix(LISTING_PREFIX)
    dc.read_storage(tmp_dir.as_uri(), session=test_session).exec()

    chain, listing_version = read_listing_dataset(
        ds_name, path="subdir", session=test_session
    )
    assert listing_version.num_objects == 3

    # Chain is filtered for subdir
    assert chain.count() == 1
    files = chain.to_values("file")
    assert len(files) == 1
    assert files[0].path == "subdir/df3.parquet"
    assert files[0].source == tmp_dir.as_uri()


def test_read_listing_dataset_in_memory_after_in_memory_listing_reads_it(tmp_dir):
    (tmp_dir / "a.txt").write_text("a")
    uri = tmp_dir.as_uri()
    dc.read_storage(uri, in_memory=True).exec()
    ds_name, _, _ = parse_listing_uri(uri)

    chain, listing_version = read_listing_dataset(ds_name, in_memory=True)

    assert listing_version.num_objects == 1
    assert chain.to_values("file.path") == ["a.txt"]


def test_preserve_feature_schema(test_session):
    ds = dc.read_records([{"seed": 0}], schema={"seed": int}, session=test_session)
    ds = ds.gen(
        lambda prm: list(
            zip([File(path="")] * len(features), features, features, strict=False)
        ),
        params="seed",
        output={"file": File, "t1": MyFr, "t2": MyFr},
    )

    ds_name = "my_ds1"
    ds.save(ds_name)
    ds = dc.read_dataset(name=ds_name)

    assert isinstance(ds._query.feature_schema, dict)
    assert isinstance(ds.signals_schema, SignalSchema)
    assert ds.schema.keys() == {"t1", "t2", "file"}
    assert set(ds.schema.values()) == {MyFr, File}


def test_from_features_simple_types(test_session):
    fib = [1, 1, 2, 3, 5, 8]
    values = ["odd" if num % 2 else "even" for num in fib]

    ds = dc.read_values(fib=fib, odds=values, session=test_session)

    df = sort_df(ds.to_pandas())
    assert len(df) == len(fib)
    assert df["fib"].tolist() == fib
    assert df["odds"].tolist() == values


def test_from_features_simple_types_in_memory():
    fib = [1, 1, 2, 3, 5, 8]
    values = ["odd" if num % 2 else "even" for num in fib]

    ds = dc.read_values(fib=fib, odds=values, in_memory=True)
    assert ds.session.catalog.in_memory is True
    assert ds.session.catalog.metastore.db.db_file == ":memory:"
    assert ds.session.catalog.warehouse.db.db_file == ":memory:"

    df = ds.to_pandas()
    assert len(df) == len(fib)
    assert df["fib"].tolist() == fib
    assert df["odds"].tolist() == values


@skip_if_not_sqlite
def test_to_pandas_as_object_preserves_none(test_session):
    timestamp = dt.datetime(2020, 1, 1, tzinfo=dt.UTC)
    chain = dc.read_values(
        id=[1, None],
        value=[3.14, None],
        ts=[timestamp, None],
        session=test_session,
    )

    df_default = chain.to_pandas()
    assert df_default["id"].dtype != object
    assert df_default["value"].dtype != object
    assert df_default["id"].isna().sum() == 1
    assert df_default["value"].isna().sum() == 1
    assert pd.isna(df_default.loc[df_default["id"].isna(), "ts"]).all()

    df_object = chain.to_pandas(as_object=True)
    assert df_object["id"].dtype == object
    assert df_object["value"].dtype == object
    assert df_object["ts"].dtype == object
    assert Counter(df_object["id"].tolist()) == Counter([1, None])
    assert Counter(df_object["value"].tolist()) == Counter([3.14, None])
    assert Counter(df_object["ts"].tolist()) == Counter([timestamp, None])


def test_from_features_more_simple_types(test_session):
    ds = dc.read_values(
        t1=features,
        num=range(len(features)),
        bb=[True, True, False],
        dd=[{}, {"ee": 3}, {"ww": 1, "qq": 2}],
        ll1=[[], [1, 2, 3], [3, 4, 5]],
        ll=[[None, 1, 2], [3, 4], []],
        dd2=[{"a": 1}, {"b": 2}, {"c": 3}],
        nn=[None, None, None],
        ss=["x", None, "y"],
        time=[
            dt.datetime.now(),
            dt.datetime.today(),
            dt.datetime.today(),
        ],
        f=[3.14, 2.72, 1.62],
        session=test_session,
    )

    assert ds.schema.keys() == {
        "t1",
        "num",
        "bb",
        "dd",
        "ll1",
        "ll",
        "dd2",
        "nn",
        "ss",
        "time",
        "f",
    }
    assert set(ds.schema.values()) == {
        MyFr,
        int,
        bool,
        dict[str, str],  # from dd (starts with empty dict)
        dict[str, int],  # from dd2
        list[str],  # from ll1 (starts with empty list)
        list[int],  # from ll
        str | None,  # from nn (all None) and ss (has a None)
        dt.datetime,
        float,
    }


def test_file_list(test_session):
    names = ["f1.jpg", "f1.json", "f1.txt", "f2.jpg", "f2.json"]
    sizes = [1, 2, 3, 4, 5]
    files = [
        File(path=name, size=size) for name, size in zip(names, sizes, strict=False)
    ]

    ds = dc.read_values(file=files, session=test_session)

    assert sort_files(files) == [
        r[0] for r in ds.order_by("file.path", "file.size").to_list()
    ]


def test_gen(test_session):
    class _TestFr(BaseModel):
        file: File
        sqrt: float
        my_name: str

    ds = dc.read_values(t1=features, session=test_session)
    ds = ds.gen(
        x=lambda m_fr: [
            _TestFr(
                file=File(path=""),
                sqrt=math.sqrt(m_fr.count),
                my_name=m_fr.nnn,
            )
        ],
        params="t1",
        output={"x": _TestFr},
    )

    for i, (x,) in enumerate(ds.order_by("x.my_name", "x.sqrt").to_list()):
        assert isinstance(x, _TestFr)

        fr = features[i]
        test_fr = _TestFr(file=File(path=""), sqrt=math.sqrt(fr.count), my_name=fr.nnn)
        assert x.file == test_fr.file
        assert np.isclose(x.sqrt, test_fr.sqrt)
        assert x.my_name == test_fr.my_name


def test_map(test_session):
    class _TestFr(BaseModel):
        sqrt: float
        my_name: str

    chain = dc.read_values(t1=features, session=test_session).map(
        x=lambda m_fr: _TestFr(
            sqrt=math.sqrt(m_fr.count),
            my_name=m_fr.nnn + "_suf",
        ),
        params="t1",
        output={"x": _TestFr},
    )

    x_list = chain.order_by("x.my_name", "x.sqrt").to_values("x")
    test_frs = [
        _TestFr(sqrt=math.sqrt(fr.count), my_name=fr.nnn + "_suf") for fr in features
    ]

    assert len(x_list) == len(test_frs)

    for x, test_fr in zip(x_list, test_frs, strict=False):
        assert np.isclose(x.sqrt, test_fr.sqrt)
        assert x.my_name == test_fr.my_name


def test_map_hydrates_models_in_nested_list_param(test_session):
    class ListCollection(DataModel):
        items: list[MyFr]

    def get_count(items: list[MyFr]) -> int:
        assert isinstance(items[0], MyFr)
        return items[0].count

    chain = dc.read_values(
        collection=[ListCollection(items=[MyFr(nnn="item", count=2)])],
        session=test_session,
    ).map(count=get_count, params=["collection.items"])

    assert chain.to_values("count") == [2]


def test_map_hydrates_models_in_optional_dict_param(test_session):
    class OptionalDictCollection(DataModel):
        lookup: dict[str, MyFr] | None

    def get_count(lookup: dict[str, MyFr] | None) -> int:
        assert lookup is not None
        return lookup["item"].count

    chain = dc.read_values(
        collection=[OptionalDictCollection(lookup={"item": MyFr(nnn="item", count=3)})],
        session=test_session,
    ).map(count=get_count, params=["collection.lookup"])

    assert chain.to_values("count") == [3]


def test_map_hydrates_models_in_variadic_tuple_param(test_session):
    class TupleCollection(DataModel):
        items: tuple[MyFr, ...]

    def total(items: tuple[MyFr, ...]) -> int:
        assert isinstance(items, tuple)
        assert all(isinstance(item, MyFr) for item in items)
        return sum(item.count for item in items)

    chain = dc.read_values(
        collection=[
            TupleCollection(items=(MyFr(nnn="a", count=4), MyFr(nnn="b", count=5)))
        ],
        session=test_session,
    ).map(count=total, params=["collection.items"])

    assert chain.to_values("count") == [9]


def test_map_preserves_json_looking_key_for_optional_str_key(test_session):
    class OptionalStringKeyCollection(DataModel):
        lookup: dict[str | None, int]

    # "null" is valid JSON, so a decoded key would come back as None
    def first_key(lookup: dict[str | None, int]) -> str | None:
        (key,) = lookup
        return key

    chain = dc.read_values(
        collection=[OptionalStringKeyCollection(lookup={"null": 5})],
        session=test_session,
    ).map(key=first_key, params=["collection.lookup"])

    assert chain.to_values("key") == ["null"]


def test_map_hydrates_models_in_top_level_list_param(test_session):
    def get_count(items: list[MyFr]) -> int:
        assert isinstance(items[0], MyFr)
        return items[0].count

    chain = dc.read_values(
        items=[[MyFr(nnn="item", count=7)]],
        session=test_session,
    ).map(count=get_count)

    assert chain.to_values("count") == [7]


def test_gen_hydrates_models_in_nested_list_param(test_session):
    class GenListCollection(DataModel):
        items: list[MyFr]

    def spread(items: list[MyFr]) -> Iterator[int]:
        assert isinstance(items[0], MyFr)
        yield from (item.count for item in items)

    chain = dc.read_values(
        collection=[
            GenListCollection(items=[MyFr(nnn="a", count=1), MyFr(nnn="b", count=2)])
        ],
        session=test_session,
    ).gen(count=spread, params=["collection.items"])

    assert sorted(chain.to_values("count")) == [1, 2]


def test_map_can_name_a_signal_batch(test_session):
    result = (
        dc.read_values(value=[1, 2], session=test_session)
        .map(batch=lambda value: value * 2, output=int)
        .order_by("value")
        .to_values("batch")
    )
    assert result == [2, 4]


def test_map_multiple_signals(test_session):
    chain = dc.read_values(name=["foo.txt", "bar.md"], session=test_session).map(
        stem=lambda name: name.rsplit(".", 1)[0],
        ext=lambda name: name.rsplit(".", 1)[1],
    )
    rows = sorted(chain.to_iter("name", "stem", "ext"))
    assert rows == [("bar.md", "bar", "md"), ("foo.txt", "foo", "txt")]


def test_map_multiple_signals_typed_returns(test_session):
    def stem(name: str) -> str:
        return name.rsplit(".", 1)[0]

    def count_chars(name: str) -> int:
        return len(name)

    chain = dc.read_values(name=["foo.txt", "bar.md"], session=test_session).map(
        stem=stem, n=count_chars
    )
    rows = sorted(chain.to_iter("name", "stem", "n"))
    assert rows == [("bar.md", "bar", 6), ("foo.txt", "foo", 7)]


def test_map_multiple_signals_disjoint_params(test_session):
    chain = dc.read_values(
        name=["foo", "bar"], ext=["txt", "md"], session=test_session
    ).map(
        upper=lambda name: name.upper(),
        full=lambda name, ext: f"{name}.{ext}",
    )
    rows = sorted(chain.to_iter("name", "ext", "upper", "full"))
    assert rows == [
        ("bar", "md", "BAR", "bar.md"),
        ("foo", "txt", "FOO", "foo.txt"),
    ]


def test_map_multiple_signals_rejects_func(test_session):
    chain = dc.read_values(name=["x"], session=test_session)
    with pytest.raises(DataChainParamsError, match="can't combine 'func'"):
        chain.map(lambda n: n, a=lambda n: n, b=lambda n: n)


def test_map_multiple_signals_rejects_output(test_session):
    chain = dc.read_values(name=["x"], session=test_session)
    with pytest.raises(DataChainParamsError, match="can't combine 'output'"):
        chain.map(a=lambda n: n, b=lambda n: n, output={"a": str, "b": str})


def test_map_multiple_signals_rejects_params(test_session):
    chain = dc.read_values(name=["x"], session=test_session)
    with pytest.raises(DataChainParamsError, match="can't combine 'params'"):
        chain.map(a=lambda n: n, b=lambda n: n, params=["name"])


def test_map_multiple_signals_rejects_bound_spec_multi_output(test_session):
    class TwoOutputSpec(BoundSpec):
        def bind(self, ctx: BindContext):
            return lambda name: (name.upper(), len(name))

        def input_columns(self):
            return ["name"]

        @property
        def output_count(self):
            return 2

    chain = dc.read_values(name=["foo"], session=test_session)
    with pytest.raises(
        DataChainParamsError, match=r"produces 2 outputs.*output=\{\.\.\.\}"
    ):
        chain.map(bad=TwoOutputSpec(), ok=lambda name: name.lower())


def test_map_multiple_signals_rejects_tuple_output(test_session):
    def pair(name: str) -> tuple[str, int]:
        return name, len(name)

    chain = dc.read_values(name=["ab", "cde"], session=test_session)
    with pytest.raises(DataChainParamsError, match="tuple of 2 values"):
        chain.map(p=pair, u=lambda name: name.upper())


def test_map_multiple_signals_rejects_self_shadow(test_session):
    chain = dc.read_values(name=["foo"], session=test_session)
    with pytest.raises(DataChainParamsError, match="declares a parameter"):
        chain.map(a=lambda a: a.upper(), b=lambda name: name)


def test_map_multiple_signals_rejects_non_mapper_udf(test_session):
    class SomeGen(dc.Generator):
        def process(self, name: str):
            yield (name.upper(),)

    chain = dc.read_values(name=["foo"], session=test_session)
    with pytest.raises(DataChainParamsError, match=r"use \.gen"):
        chain.map(bad=SomeGen(), ok=lambda name: name.lower())


def test_map_multiple_signals_rejects_positional_only(test_session):
    def upper_only(name, /):
        return name.upper()

    chain = dc.read_values(name=["foo"], session=test_session)
    with pytest.raises(DataChainParamsError, match="can't be passed by name"):
        chain.map(up=upper_only, lower=lambda name: name.lower())


def _var_args_fn(*args) -> str:
    return str(args)


def _var_kwargs_fn(**kwargs) -> str:
    return str(kwargs)


@pytest.mark.parametrize(
    "fn,match",
    [(_var_args_fn, r"\*args"), (_var_kwargs_fn, r"\*\*kwargs")],
)
def test_map_single_signal_rejects_var_params(test_session, fn, match):
    chain = dc.read_values(name=["foo"], session=test_session)
    with pytest.raises(DataChainParamsError, match=match):
        chain.map(fn)


def _kwargs_passthrough(name, **options) -> str:
    return name.upper()


def _args_passthrough(*args) -> str:
    return args[0].upper()


@pytest.mark.parametrize("fn", [_kwargs_passthrough, _args_passthrough])
def test_map_single_signal_allows_var_params_with_explicit_params(test_session, fn):
    chain = dc.read_values(name=["foo", "bar"], session=test_session).map(
        fn, params=["name"], output={"res": str}
    )
    assert sorted(chain.to_values("res")) == ["BAR", "FOO"]


def _kwargs_only(**row) -> str:
    return row["name"]


def _keyword_only(*, name) -> str:
    return name


@pytest.mark.parametrize("fn", [_kwargs_only, _keyword_only])
def test_map_single_signal_rejects_no_positional_params_with_explicit_params(
    test_session, fn
):
    chain = dc.read_values(name=["foo"], session=test_session)
    with pytest.raises(DataChainParamsError, match="no positional parameters"):
        chain.map(fn, params=["name"], output={"res": str})


@pytest.mark.parametrize(
    "fn,match",
    [(_var_args_fn, r"'args'"), (_var_kwargs_fn, r"'kwargs'")],
)
def test_map_multiple_signals_rejects_var_params(test_session, fn, match):
    chain = dc.read_values(name=["foo"], session=test_session)
    with pytest.raises(DataChainParamsError, match=match):
        chain.map(bad=fn, ok=lambda name: name.lower())


def test_map_multiple_signals_chained(test_session):
    """Second function receives first function's output as its param."""
    chain = dc.read_values(name=["foo.txt", "bar.md"], session=test_session).map(
        stem=lambda name: name.rsplit(".", 1)[0],
        upper=lambda stem: stem.upper(),
    )
    rows = sorted(chain.to_iter("name", "stem", "upper"))
    assert rows == [("bar.md", "bar", "BAR"), ("foo.txt", "foo", "FOO")]


def test_map_multiple_signals_chained_three_deep(test_session):
    """Three-function chain: f1 -> f2 -> f3, and f2 also uses an input col."""

    def wc(text: str) -> int:
        return len(text.split())

    def avg_len(text: str, wc: int) -> float:
        return len(text) / wc

    def is_short(avg_len: float) -> bool:
        return avg_len < 10.0

    chain = dc.read_values(text=["hello world"], session=test_session).map(
        wc=wc, avg_len=avg_len, is_short=is_short
    )
    rows = list(chain.to_iter("wc", "avg_len", "is_short"))
    assert rows == [(2, 5.5, True)]


def test_map_multiple_signals_chained_ignores_kwarg_order(test_session):
    """Producer declared AFTER consumer still runs first (topological order)."""
    chain = dc.read_values(name=["foo.txt"], session=test_session).map(
        upper=lambda stem: stem.upper(),  # consumer written first
        stem=lambda name: name.rsplit(".", 1)[0],  # producer written second
    )
    rows = list(chain.to_iter("name", "upper", "stem"))
    assert rows == [("foo.txt", "FOO", "foo")]


def test_map_multiple_signals_chained_rejects_cycle(test_session):
    chain = dc.read_values(name=["foo"], session=test_session)
    with pytest.raises(ValueError, match="Cyclic dependency"):
        chain.map(
            a=lambda b: b,
            b=lambda a: a,
        )


def test_map_multiple_signals_all_zero_arg(test_session):
    """All entries take zero args; nothing to read from chain."""
    chain = dc.read_values(name=["a", "b"], session=test_session).map(
        x=lambda: "X",
        y=lambda: "Y",
    )
    rows = list(chain.to_iter("x", "y"))
    assert rows == [("X", "Y"), ("X", "Y")]


def test_map_multiple_signals_zero_arg_producer_with_consumers(test_session):
    """Producer takes no args; consumers chain off its output only."""

    def seed() -> int:
        return 10

    def double(seed: int) -> int:
        return seed * 2

    def triple(seed: int) -> int:
        return seed * 3

    chain = dc.read_values(name=["a"], session=test_session).map(
        seed=seed, double=double, triple=triple
    )
    rows = list(chain.to_iter("seed", "double", "triple"))
    assert rows == [(10, 20, 30)]


def test_map_multiple_signals_hash_varies_with_bound_column(test_session):
    class ColSpec(BoundSpec):
        def __init__(self, col: str):
            self._col = col

        def bind(self, ctx: BindContext):
            return lambda value: f"V:{value}"

        def input_columns(self):
            return [self._col]

        @property
        def output_count(self):
            return 1

    base = dc.read_values(c1=["a"], c2=["b"], session=test_session)
    udf_a = base.map(x=lambda c1, c2: c1 + c2, a=ColSpec("c1"))._query.steps[-1].udf
    udf_b = base.map(x=lambda c1, c2: c1 + c2, a=ColSpec("c2"))._query.steps[-1].udf
    assert udf_a.hash() != udf_b.hash()


def test_map_multiple_signals_hash_respects_mapper_hash_override(test_session):
    class Tagged(dc.Mapper):
        def __init__(self, tag: str):
            super().__init__()
            self._tag = tag

        def process(self, name: str) -> str:
            return f"{self._tag}:{name}"

        def hash(self, include_body: bool = True) -> str:
            return hashlib.sha256(f"Tagged:{self._tag}".encode()).hexdigest()

    base = dc.read_values(name=["x"], session=test_session)
    udf_a = base.map(t=Tagged("a"), u=lambda name: name)._query.steps[-1].udf
    udf_b = base.map(t=Tagged("b"), u=lambda name: name)._query.steps[-1].udf
    assert udf_a.hash() != udf_b.hash()


def test_map_multiple_signals_mapper_subclass(test_session):
    """A Mapper subclass instance can be used alongside plain lambdas."""
    setup_calls = []
    teardown_calls = []

    class Upper(dc.Mapper):
        def setup(self) -> None:
            setup_calls.append("Upper")

        def teardown(self) -> None:
            teardown_calls.append("Upper")

        def process(self, name: str) -> str:
            return name.upper()

    chain = dc.read_values(name=["foo", "bar"], session=test_session).map(
        upper=Upper(),
        lower=lambda name: name.lower(),
    )
    rows = sorted(chain.to_iter("upper", "lower"))
    assert rows == [("BAR", "bar"), ("FOO", "foo")]
    assert setup_calls == ["Upper"]
    assert teardown_calls == ["Upper"]


def test_map_multiple_signals_mapper_subclass_reads_signal_names(test_session):
    class UsesSignalNames(dc.Mapper):
        def process(self, name: str) -> str:
            return ",".join(self.signal_names)

    chain = dc.read_values(name=["a", "b"], session=test_session).map(
        sig=UsesSignalNames(),
        low=lambda name: name.lower(),
    )
    rows = sorted(chain.to_iter("name", "sig", "low"))
    assert rows == [("a", "sig", "a"), ("b", "sig", "b")]


def test_map_multiple_signals_mapper_subclass_reads_output(test_session):
    class UsesOutput(dc.Mapper):
        def process(self, name: str) -> str:
            return next(iter(self.output.values))

    chain = dc.read_values(name=["a", "b"], session=test_session).map(
        sig=UsesOutput(),
        low=lambda name: name.lower(),
    )
    rows = sorted(chain.to_iter("name", "sig", "low"))
    assert rows == [("a", "sig", "a"), ("b", "sig", "b")]


def test_map_multiple_signals_mapper_subclass_reads_params(test_session):
    class UsesParams(dc.Mapper):
        def process(self, name: str) -> str:
            assert self.params is not None
            return next(iter(self.params.values))

    chain = dc.read_values(name=["a", "b"], session=test_session).map(
        sig=UsesParams(),
        low=lambda name: name.lower(),
    )
    rows = sorted(chain.to_iter("name", "sig", "low"))
    assert rows == [("a", "name", "a"), ("b", "name", "b")]


def test_map_multiple_signals_mapper_subclass_reads_sibling_output_type(test_session):
    class ReadsMixed(dc.Mapper):
        def process(self, name: str, prepared: str) -> str:
            assert self.params is not None
            types = self.params.values
            return (
                f"{types['name'].__name__}+{types['prepared'].__name__}"
                f":{name}:{prepared}"
            )

    chain = dc.read_values(name=["x"], session=test_session).map(
        prepared=lambda name: name.upper(),
        final=ReadsMixed(),
    )
    rows = sorted(chain.to_iter("final"))
    assert rows == [("str+str:x:X",)]


def test_map_multiple_signals_mapper_subclass_without_super_init(test_session):
    class Prefix(dc.Mapper):
        def __init__(self, prefix: str):
            self.prefix = prefix

        def process(self, name: str) -> str:
            return self.prefix + name

    chain = dc.read_values(name=["x"], session=test_session).map(
        prefixed=Prefix("p:"),
        unchanged=lambda name: name,
    )
    rows = sorted(chain.to_iter("prefixed", "unchanged"))
    assert rows == [("p:x", "x")]


def test_map_multiple_signals_single_stage(test_session):
    """Verify multi-kwarg map adds exactly one UDF stage, not N chained ones."""
    base = dc.read_values(name=["foo.txt"], session=test_session)
    before = len(base._query.steps)
    chain = base.map(
        stem=lambda name: name[:-4],
        ext=lambda name: name[-3:],
    )
    after = len(chain._query.steps)
    assert after - before == 1


def test_map_multiple_signals_parent_and_child_overlap(test_session):
    class ChildSpec(BoundSpec):
        def bind(self, ctx: BindContext):
            return lambda value: value.upper()

        def input_columns(self):
            return ["t1.nnn"]

        @property
        def output_count(self):
            return 1

    base = dc.read_values(t1=features, session=test_session)
    before = len(base._query.steps)
    chain = base.map(
        child=ChildSpec(),
        parent=lambda t1: f"{t1.nnn}:{t1.count}",
    )

    assert len(chain._query.steps) - before == 1
    assert sorted(chain.to_iter("child", "parent")) == sorted(
        (fr.nnn.upper(), f"{fr.nnn}:{fr.count}") for fr in features
    )


def test_to_iter_parent_and_child_overlap(test_session):
    chain = dc.read_values(t1=features, session=test_session)
    key = lambda r: (r[1].nnn, r[1].count)  # noqa: E731
    rows = sorted(chain.to_iter("t1.nnn", "t1"), key=key)
    expected = sorted(((fr.nnn, fr) for fr in features), key=key)
    assert rows == expected


def test_to_iter_parent_and_nested_child_overlap(test_session):
    chain = dc.read_values(top=features_nested, session=test_session)
    key = lambda r: r[1].label  # noqa: E731
    rows = sorted(chain.to_iter("top.fr.nnn", "top"), key=key)
    expected = sorted(((n.fr.nnn, n) for n in features_nested), key=key)
    assert rows == expected


def test_to_iter_parent_and_child_overlap_reversed(test_session):
    chain = dc.read_values(t1=features, session=test_session)
    key = lambda r: (r[0].nnn, r[0].count)  # noqa: E731
    rows = sorted(chain.to_iter("t1", "t1.nnn"), key=key)
    expected = sorted(((fr, fr.nnn) for fr in features), key=key)
    assert rows == expected


def test_map_params_parent_and_child_overlap(test_session):
    def combine(nnn: str, t1: MyFr) -> str:
        return f"{t1.nnn}:{nnn}:{t1.count}"

    chain = dc.read_values(t1=features, session=test_session).map(
        out=combine,
        params=["t1.nnn", "t1"],
        output={"out": str},
    )
    assert sorted(chain.to_values("out")) == sorted(
        f"{fr.nnn}:{fr.nnn}:{fr.count}" for fr in features
    )


def test_map_params_parent_and_nested_child_overlap(test_session):
    def combine(fr_nnn: str, top: MyNested) -> str:
        return f"{top.label}:{top.fr.nnn}:{fr_nnn}"

    chain = dc.read_values(top=features_nested, session=test_session).map(
        out=combine,
        params=["top.fr.nnn", "top"],
        output={"out": str},
    )
    assert sorted(chain.to_values("out")) == sorted(
        f"{n.label}:{n.fr.nnn}:{n.fr.nnn}" for n in features_nested
    )


def test_map_existing_column_after_step(test_session):
    chain = dc.read_values(t1=features, session=test_session).map(
        x=lambda _: "test",
        params="t1",
        output={"x": str},
    )

    with pytest.raises(ValueError):
        chain.map(
            x=lambda _: "test",
            params="t1",
            output={"x": str},
        ).exec()


def test_agg(test_session):
    class _TestFr(BaseModel):
        f: File
        cnt: int
        my_name: str

    chain = dc.read_values(t1=features, session=test_session).agg(
        x=lambda frs: [
            _TestFr(
                f=File(path=""),
                cnt=sum(f.count for f in frs),
                my_name="-".join([fr.nnn for fr in frs]),
            )
        ],
        partition_by=C.t1.nnn,
        params="t1",
        output={"x": _TestFr},
    )

    assert chain.order_by("x.my_name").to_values("x") == [
        _TestFr(
            f=File(path=""),
            cnt=sum(fr.count for fr in features if fr.nnn == "n1"),
            my_name="-".join([fr.nnn for fr in features if fr.nnn == "n1"]),
        ),
        _TestFr(
            f=File(path=""),
            cnt=sum(fr.count for fr in features if fr.nnn == "n2"),
            my_name="-".join([fr.nnn for fr in features if fr.nnn == "n2"]),
        ),
    ]


def test_agg_two_params(test_session):
    class _TestFr(BaseModel):
        f: File
        cnt: int
        my_name: str

    features2 = [
        MyFr(nnn="n1", count=6),
        MyFr(nnn="n2", count=10),
        MyFr(nnn="n1", count=2),
    ]

    ds = (
        dc.read_values(t1=features, t2=features2, session=test_session)
        .order_by("t1.nnn", "t2.nnn")
        .agg(
            x=lambda frs1, frs2: [
                _TestFr(
                    f=File(path=""),
                    cnt=sum(
                        f1.count + f2.count for f1, f2 in zip(frs1, frs2, strict=False)
                    ),
                    my_name="-".join([fr.nnn for fr in frs1]),
                )
            ],
            partition_by=C.t1.nnn,
            params=("t1", "t2"),
            output={"x": _TestFr},
        )
    )

    assert ds.order_by("x.my_name").to_values("x.my_name") == ["n1-n1", "n2"]
    assert ds.order_by("x.cnt").to_values("x.cnt") == [7, 20]


def test_agg_simple_iterator(test_session):
    def func(key, val) -> Iterator[tuple[File, str]]:
        for i in range(val):
            yield File(path=""), f"{key}_{i}"

    keys = ["a", "b", "c"]
    values = [3, 1, 2]
    ds = dc.read_values(key=keys, val=values, session=test_session).gen(res=func)

    df = sort_df(ds.to_pandas())
    res = df["res_1"].tolist()
    assert res == ["a_0", "a_1", "a_2", "b_0", "c_0", "c_1"]


def test_agg_simple_iterator_error(test_session):
    chain = dc.read_values(key=["a", "b", "c"], session=test_session)

    with pytest.raises(UdfSignatureError):

        def func(key) -> int:
            return 1

        chain.gen(res=func)

    with pytest.raises(UdfSignatureError):

        class _MyCls(BaseModel):
            x: int

        def func(key) -> _MyCls:  # type: ignore[misc]
            return _MyCls(x=2)

        chain.gen(res=func)

    with pytest.raises(UdfSignatureError):

        def func(key) -> tuple[File, str]:  # type: ignore[misc]
            yield None, "qq"

        chain.gen(res=func)


def test_agg_tuple_result_iterator(test_session):
    class _ImageGroup(BaseModel):
        name: str
        size: int

    def func(key, val) -> Iterator[tuple[File, _ImageGroup]]:
        n = "-".join(key)
        v = sum(val)
        yield File(path=n), _ImageGroup(name=n, size=v)

    keys = ["n1", "n2", "n1"]
    values = [1, 5, 9]
    ds = dc.read_values(key=keys, val=values, session=test_session).agg(
        x=func, partition_by=C("key")
    )

    assert ds.order_by("x_1.name").to_values("x_1.name") == ["n1-n1", "n2"]
    assert ds.order_by("x_1.size").to_values("x_1.size") == [5, 10]


def test_agg_tuple_result_generator(test_session):
    class _ImageGroup(BaseModel):
        name: str
        size: int

    def func(key, val) -> Generator[tuple[File, _ImageGroup], None, None]:
        n = "-".join(key)
        v = sum(val)
        yield File(path=n), _ImageGroup(name=n, size=v)

    keys = ["n1", "n2", "n1"]
    values = [1, 5, 9]
    ds = (
        dc.read_values(key=keys, val=values, session=test_session)
        .agg(x=func, partition_by=C("key"))
        .order_by("x_1.name")
    )

    assert ds.order_by("x_1.name").to_values("x_1.name") == ["n1-n1", "n2"]
    assert ds.order_by("x_1.size").to_values("x_1.size") == [5, 10]


def test_read_dataset_name_version(test_session):
    name = "test-version"
    dc.read_values(
        first_name=["Alice", "Bob", "Charlie"],
        age=[40, 30, None],
        city=[
            "Houston",
            "Los Angeles",
            None,
        ],
        session=test_session,
    ).save(name)

    chain = dc.read_dataset(name)
    assert chain.name == name
    assert chain.version


@contextlib.contextmanager
def _trace_sqlite_statements(session):
    executed: list[str] = []
    conns = {session.catalog.metastore.db.db, session.catalog.warehouse.db.db}
    for conn in conns:
        conn.set_trace_callback(executed.append)
    try:
        yield executed
    finally:
        for conn in conns:
            conn.set_trace_callback(None)


@skip_if_not_sqlite
@pytest.mark.parametrize(
    ("version", "expected"),
    [(None, 3), ("1.0.0", 1), (1, 2), (">=1.0.0,<2.0.0", 2)],
    ids=["latest", "exact", "major-int", "range"],
)
def test_read_dataset_to_list_runs_two_statements(test_session, version, expected):
    dc.read_values(num=[1], session=test_session).save("selected", version="1.0.0")
    dc.read_values(num=[2], session=test_session).save("selected", version="1.10.0")
    dc.read_values(num=[3], session=test_session).save("selected", version="2.0.0")

    with _trace_sqlite_statements(test_session) as executed:
        rows = dc.read_dataset(
            "selected", version=version, session=test_session
        ).to_list("num")

    assert rows == [(expected,)]
    assert len(executed) == 2

    test_session.catalog.warehouse.db.metadata.clear()
    with _trace_sqlite_statements(test_session) as cold_executed:
        cold_rows = dc.read_dataset(
            "selected", version=version, session=test_session
        ).to_list("num")

    assert cold_rows == [(expected,)]
    assert len(cold_executed) == 3


@skip_if_not_sqlite
def test_save_in_default_project_skips_projects_query(test_session):
    dc.read_values(num=[1, 2], session=test_session).save("proj_shortcut_src")

    with _trace_sqlite_statements(test_session) as executed:
        dc.read_dataset("proj_shortcut_src", session=test_session).filter(
            dc.C("num") == 1
        ).save("proj_shortcut_out")

    assert not any("FROM projects" in sql for sql in executed)


def test_chain_of_maps(test_session):
    chain = (
        dc.read_values(my_n=features_nested, session=test_session)
        .map(full_name=lambda my_n: my_n.label + "-" + my_n.fr.nnn, output=str)
        .map(square=lambda my_n: my_n.fr.count**2, output=int)
    )

    signals = ["my_n", "full_name", "square"]
    assert len(chain.schema) == len(signals)
    for signal in signals:
        assert signal in chain.schema

    preserved = chain.persist()
    for signal in signals:
        assert signal in preserved.schema


def test_vector(test_session):
    vector = [3.14, 2.72, 1.62]

    def get_vector(key) -> list[float]:
        return vector

    ds = dc.read_values(key=[123], session=test_session).map(emd=get_vector)

    df = ds.to_pandas()
    assert np.allclose(df["emd"].tolist()[0], vector)


def test_vector_of_vectors(test_session):
    vector = [[3.14, 2.72, 1.62], [1.0, 2.0, 3.0]]

    def get_vector(key) -> list[list[float]]:
        return vector

    ds = dc.read_values(key=[123], session=test_session).map(emd_list=get_vector)

    df = ds.to_pandas()
    actual = df["emd_list"].tolist()[0]
    assert len(actual) == 2
    assert np.allclose(actual[0], vector[0])
    assert np.allclose(actual[1], vector[1])


def test_persist_restores_sys_signals_after_merge(test_session):
    left = dc.read_values(ids=[1, 2], session=test_session)
    right = dc.read_values(ids=[1, 2], extra=["x", "y"], session=test_session)

    merged = left.merge(right, on="ids")

    with pytest.raises(SignalResolvingError):
        merged.signals_schema.resolve("sys.rand")

    persisted = merged.persist()

    sys_schema = persisted.signals_schema.resolve("sys.id", "sys.rand").values
    assert sys_schema["sys.id"] is int
    assert sys_schema["sys.rand"] is int


def test_persist_in_non_default_project(test_session):
    persisted = (
        dc.read_values(num=[1, 2], session=test_session)
        .settings(project="numbers")
        .persist()
    )
    assert persisted.dataset.project.name == "numbers"
    assert sorted(persisted.to_values("num")) == [1, 2]


def test_shuffle_after_merge(test_session):
    left = dc.read_values(ids=[1, 2], session=test_session)
    right = dc.read_values(ids=[1, 2], extra=["x", "y"], session=test_session)

    shuffled = left.merge(right, on="ids").shuffle()

    sys_schema = shuffled.signals_schema.resolve("sys.id", "sys.rand").values
    assert sys_schema["sys.id"] is int
    assert sys_schema["sys.rand"] is int

    rows = set(shuffled.to_list("ids", "extra"))
    assert rows == {(1, "x"), (2, "y")}


def test_unsupported_output_type(test_session):
    vector = [3.14, 2.72, 1.62]

    def get_vector(key) -> list[np.float64]:
        return [vector]

    with pytest.raises(UdfSignatureError, match="is not supported"):
        dc.read_values(key=[123], session=test_session).map(emd=get_vector)


def test_default_output_type(test_session):
    names = sorted(["f1.jpg", "f1.json", "f1.txt", "f2.jpg", "f2.json"])
    suffix = "-new"

    chain = dc.read_values(name=names, session=test_session).map(
        res1=lambda name: name + suffix
    )

    assert chain.order_by("name").to_values("res1") == [t + suffix for t in names]


def test_parse_tabular(tmp_dir, test_session):
    df = pd.DataFrame(DF_DATA)
    path = tmp_dir / "test.parquet"
    df.to_parquet(path)
    chain = dc.read_storage(path.as_uri(), session=test_session).parse_tabular()
    df1 = chain.select("first_name", "age", "city").to_pandas()

    assert df_equal(df1, df)


def test_parse_tabular_in_memory(tmp_dir):
    df = pd.DataFrame(DF_DATA)
    path = tmp_dir / "test.parquet"
    df.to_parquet(path)
    chain = dc.read_storage(path.as_uri(), in_memory=True).parse_tabular()
    assert chain.session.catalog.in_memory is True
    assert chain.session.catalog.metastore.db.db_file == ":memory:"
    assert chain.session.catalog.warehouse.db.db_file == ":memory:"
    df1 = chain.select("first_name", "age", "city").to_pandas()

    assert df_equal(df1, df)


def test_parse_tabular_format(tmp_dir, test_session):
    df = pd.DataFrame(DF_DATA)
    path = tmp_dir / "test.jsonl"
    path.write_text(df.to_json(orient="records", lines=True))
    chain = dc.read_storage(path.as_uri(), session=test_session).parse_tabular(
        format="json"
    )
    df1 = chain.select("first_name", "age", "city").to_pandas()
    assert df_equal(df1, df)


def test_parse_nested_json(tmp_dir, test_session):
    df = pd.DataFrame(DF_DATA_NESTED_NOT_NORMALIZED)
    path = tmp_dir / "test.jsonl"
    path.write_text(df.to_json(orient="records", lines=True))
    chain = dc.read_storage(path.as_uri(), session=test_session).parse_tabular(
        format="json"
    )
    # Field names are normalized, values are preserved
    # E.g. nAmE -> name, l--as@t -> l_as_t, etc
    df1 = chain.select("na_me", "age", "city").to_pandas()

    assert sorted(df1["na_me"]["first_select"].to_list()) == sorted(
        d["first-SELECT"] for d in df["nA-mE"].to_list()
    )

    # Normalize nan/None to None for comparison (pandas 3.0 returns nan instead of None)
    def normalize_null(x):
        return None if pd.isna(x) else x

    # ``l_as_t`` is inferred Optional[str]; a missing value now round-trips as None
    # on both backends (previously the ClickHouse type default "").
    assert sorted(
        [normalize_null(x) for x in df1["na_me"]["l_as_t"].to_list()],
        key=lambda x: (x is None, "" if x is None else x),
    ) == sorted(
        [normalize_null(d.get("l--as@t")) for d in df["nA-mE"].to_list()],
        key=lambda x: (x is None, "" if x is None else x),
    )


def test_parse_tabular_partitions(tmp_dir, test_session):
    df = pd.DataFrame(DF_DATA)
    path = tmp_dir / "test.parquet"
    df.to_parquet(path, partition_cols=["first_name"])
    chain = (
        dc.read_storage(path.as_uri(), session=test_session)
        .filter(C("file.path").glob("*first_name=Alice*"))
        .parse_tabular(partitioning="hive")
    )
    df1 = chain.select("first_name", "age", "city").to_pandas()
    df1 = df1.sort_values("first_name").reset_index(drop=True)
    assert df_equal(df1, df.loc[:0])


def test_parse_tabular_no_files(test_session):
    chain = dc.read_values(f1=features, num=range(len(features)), session=test_session)
    with pytest.raises(DatasetPrepareError):
        chain.parse_tabular()

    schema = {"file": File, "my_col": int}
    chain = dc.read_records([], schema=schema, session=test_session)

    with pytest.raises(DatasetPrepareError):
        chain.parse_tabular()


def test_parse_tabular_unify_schema(tmp_dir, test_session):
    df1 = pd.DataFrame(DF_DATA)
    df2 = pd.DataFrame(DF_OTHER_DATA)
    path1 = tmp_dir / "df1.parquet"
    path2 = tmp_dir / "df2.parquet"
    df1.to_parquet(path1)
    df2.to_parquet(path2)

    df_combined = (
        pd.concat([df1, df2], ignore_index=True)
        .replace({"": None, 0: None, np.nan: None})
        .sort_values("first_name")
        .reset_index(drop=True)
    )
    chain = (
        dc.read_storage(tmp_dir.as_uri(), session=test_session)
        .filter(C("file.path").glob("*.parquet"))
        .parse_tabular()
    )
    df = chain.select("first_name", "age", "city", "last_name", "country").to_pandas()
    df = (
        df.replace({"": None, 0: None, np.nan: None})
        .sort_values("first_name")
        .reset_index(drop=True)
    )
    assert df_equal(df, df_combined)


def test_parse_tabular_output_dict(tmp_dir, test_session):
    df = pd.DataFrame(DF_DATA)
    path = tmp_dir / "test.jsonl"
    path.write_text(df.to_json(orient="records", lines=True))
    output = {"fname": str, "age": int, "loc": str}
    chain = dc.read_storage(path.as_uri(), session=test_session).parse_tabular(
        format="json", output=output
    )
    df1 = chain.select("fname", "age", "loc").to_pandas()
    df.columns = ["fname", "age", "loc"]
    assert df_equal(df1, df)


def test_parse_tabular_output_feature(tmp_dir, test_session):
    class Output(BaseModel):
        fname: str
        age: int
        loc: str

    df = pd.DataFrame(DF_DATA)
    path = tmp_dir / "test.jsonl"
    path.write_text(df.to_json(orient="records", lines=True))
    chain = dc.read_storage(path.as_uri(), session=test_session).parse_tabular(
        format="json", output=Output
    )
    df1 = chain.select("fname", "age", "loc").to_pandas()
    df.columns = ["fname", "age", "loc"]
    assert df_equal(df1, df)


def test_parse_tabular_output_list(tmp_dir, test_session):
    df = pd.DataFrame(DF_DATA)
    path = tmp_dir / "test.jsonl"
    path.write_text(df.to_json(orient="records", lines=True))
    output = ["fname", "age", "loc"]
    chain = dc.read_storage(path.as_uri(), session=test_session).parse_tabular(
        format="json", output=output
    )
    df1 = chain.select("fname", "age", "loc").to_pandas()
    df.columns = ["fname", "age", "loc"]
    assert df_equal(df1, df)


def test_parse_tabular_nrows(tmp_dir, test_session):
    df = pd.DataFrame(DF_DATA)
    path = tmp_dir / "test.parquet"
    df.to_json(path, orient="records", lines=True)
    chain = dc.read_storage(path.as_uri(), session=test_session).parse_tabular(
        nrows=2, format="json"
    )
    df1 = chain.select("first_name", "age", "city").to_pandas()

    assert df_equal(df1, df[:2])


def test_parse_tabular_nrows_invalid(tmp_dir, test_session):
    df = pd.DataFrame(DF_DATA)
    path = tmp_dir / "test.parquet"
    df.to_parquet(path)
    with pytest.raises(DataChainParamsError):
        dc.read_storage(path.as_uri(), session=test_session).parse_tabular(nrows=2)


def test_read_csv(tmp_dir, test_session):
    df = pd.DataFrame(DF_DATA)
    path = tmp_dir / "test.csv"
    df.to_csv(path, index=False)
    chain = dc.read_csv(path.as_uri(), session=test_session)
    df1 = chain.select("first_name", "age", "city").to_pandas()
    assert df_equal(df1, df)


def test_to_read_csv(tmp_dir, test_session):
    df = pd.DataFrame({**DF_DATA, "score": [0.0, 1.0, 2.0, 3.0, 4.0]})
    dc_to = dc.read_pandas(df, session=test_session)
    path = tmp_dir / "test.csv"
    dc_to.to_csv(path)
    dc_from = dc.read_csv(path.as_uri(), session=test_session)
    df1 = dc_from.select("first_name", "age", "city", "score").to_pandas()
    assert df_equal(df1, df) and dc_from.schema["score"] == float | None


def test_read_csv_in_memory(tmp_dir):
    df = pd.DataFrame(DF_DATA)
    path = tmp_dir / "test.csv"
    df.to_csv(path, index=False)
    chain = dc.read_csv(path.as_uri(), in_memory=True)
    df1 = chain.select("first_name", "age", "city").to_pandas()
    assert df_equal(df1, df)


def test_to_read_csv_in_memory(tmp_dir):
    df = pd.DataFrame(DF_DATA)
    dc_to = dc.read_pandas(df, in_memory=True)
    path = tmp_dir / "test.csv"
    dc_to.to_csv(path)
    dc_from = dc.read_csv(path.as_uri(), in_memory=True)
    df1 = dc_from.select("first_name", "age", "city").to_pandas()
    assert df_equal(df1, df)


def test_read_csv_no_header_error(tmp_dir, test_session):
    df = pd.DataFrame(DF_DATA.values()).transpose()
    path = tmp_dir / "test.csv"
    df.to_csv(path, header=False, index=False)
    with pytest.raises(DataChainParamsError):
        dc.read_csv(path.as_uri(), header=False, session=test_session)


def test_read_csv_no_header_output_dict(tmp_dir, test_session):
    df = pd.DataFrame(DF_DATA.values()).transpose()
    path = tmp_dir / "test.csv"
    df.to_csv(path, header=False, index=False)
    chain = dc.read_csv(
        path.as_uri(),
        header=False,
        output={"first_name": str, "age": int, "city": str},
        session=test_session,
    )
    df1 = chain.select("first_name", "age", "city").to_pandas()
    assert (sort_df(df1).values != sort_df(df).values).sum() == 0


def test_read_csv_no_header_output_feature(tmp_dir, test_session):
    class Output(BaseModel):
        first_name: str
        age: int
        city: str

    df = pd.DataFrame(DF_DATA.values()).transpose()
    path = tmp_dir / "test.csv"
    df.to_csv(path, header=False, index=False)
    chain = dc.read_csv(
        path.as_uri(), header=False, output=Output, session=test_session
    )
    df1 = chain.select("first_name", "age", "city").to_pandas()
    assert (sort_df(df1).values != sort_df(df).values).sum() == 0


def test_read_csv_no_header_output_list(tmp_dir, test_session):
    df = pd.DataFrame(DF_DATA.values()).transpose()
    path = tmp_dir / "test.csv"
    df.to_csv(path, header=False, index=False)
    chain = dc.read_csv(
        path.as_uri(),
        header=False,
        output=["first_name", "age", "city"],
        session=test_session,
    )
    df1 = chain.select("first_name", "age", "city").to_pandas()
    assert (sort_df(df1).values != sort_df(df).values).sum() == 0


def test_read_csv_no_header_several_files(tmp_dir, test_session):
    (tmp_dir / "1.csv").write_text("1,10\n")
    (tmp_dir / "2.csv").write_text("2,20\n")
    chain = dc.read_csv(
        tmp_dir.as_uri(), header=False, output=["a", "b"], session=test_session
    )
    assert sorted(chain.to_list("a", "b")) == [(1, 10), (2, 20)]


def test_read_csv_column_types_several_files(tmp_dir, test_session):
    (tmp_dir / "1.csv").write_text("zip\n02134\n")
    (tmp_dir / "2.csv").write_text("zip\n10001\n")
    chain = dc.read_csv(
        tmp_dir.as_uri(),
        output={"zip": str},
        column_types={"zip": "string"},
        session=test_session,
    )
    assert sorted(chain.to_values("zip")) == ["02134", "10001"]


@pytest.mark.parametrize(
    "content,kwargs,expected",
    [
        ("1,10\n2,20\n", {"header": False, "output": ["a", "b"]}, None),
        ("a;b\n1;10\n2;20\n", {"delimiter": ";"}, None),
        (
            "a,b\n'x\ny',10\n'z',20\n",
            {"parse_options": {"quote_char": "'", "newlines_in_values": True}},
            [{"a": "x\ny", "b": 10}, {"a": "z", "b": 20}],
        ),
        (
            "a,b\n1,10\n# comment\n2,20\n",
            {"parse_options": {"invalid_row_handler": lambda row: "skip"}},
            None,
        ),
    ],
)
def test_read_csv_source_reads_its_row(
    tmp_dir, test_session, content, kwargs, expected
):
    path = tmp_dir / "test.csv"
    path.write_bytes(content.encode())  # "\n" line ends on every platform
    chain = dc.read_csv(path.as_uri(), session=test_session, **kwargs)
    rows = chain.order_by("source.index").to_values("source")
    expected = expected or [{"a": 1, "b": 10}, {"a": 2, "b": 20}]
    assert [row.read() for row in rows] == expected
    assert [row.read() for row in rows] == expected  # a source can be read again


def test_read_csv_select_and_column_types(tmp_dir, test_session):
    path = tmp_dir / "messy.csv"
    path.write_text("Customer First Name,ZIP Code,Notes\nAlice,02134,first\n")
    chain = dc.read_csv(
        path.as_uri(),
        column_types={"ZIP Code": "string"},
        session=test_session,
    ).select("zip_code", "customer_first_name")
    assert chain.to_list("zip_code", "customer_first_name") == [("02134", "Alice")]


def test_read_csv_select_keeps_cleaned_names(tmp_dir, test_session):
    path = tmp_dir / "names.csv"
    path.write_text("First Name,First-Name\nAlice,Bob\n")
    chain = dc.read_csv(path.as_uri(), session=test_session)
    assert chain.select("c0_first_name", "first_name").to_list(
        "first_name", "c0_first_name"
    ) == [("Alice", "Bob")]
    assert chain.select("c0_first_name").to_values("c0_first_name") == ["Bob"]


def test_read_csv_tab_delimited(tmp_dir, test_session):
    df = pd.DataFrame(DF_DATA)
    path = tmp_dir / "test.csv"
    df.to_csv(path, sep="\t", index=False)
    chain = dc.read_csv(path.as_uri(), delimiter="\t", session=test_session)
    df1 = chain.select("first_name", "age", "city").to_pandas()
    assert df_equal(df1, df)


@skip_if_not_sqlite
def test_read_csv_null_collect(tmp_dir, test_session):
    # Clickhouse requires setting type to Nullable(Type).
    # See https://github.com/xzkostyan/clickhouse-sqlalchemy/issues/189.
    df = pd.DataFrame(DF_DATA)
    height = [70, 65, None, 72, 68]
    gender = ["f", "m", None, "m", "f"]
    df["height"] = height
    df["gender"] = gender
    path = tmp_dir / "test.csv"
    df.to_csv(path, index=False)
    chain = dc.read_csv(path.as_uri(), column="csv", session=test_session)
    for i, row in enumerate(chain.to_list()):
        if not height[i]:
            assert row[1].height is None or math.isnan(row[1].height)
        else:
            assert row[1].height == height[i]
        assert row[1].gender == gender[i]


def test_read_csv_nrows(tmp_dir, test_session):
    df = pd.DataFrame(DF_DATA)
    path = tmp_dir / "test.csv"
    df.to_csv(path, index=False)
    chain = dc.read_csv(path.as_uri(), nrows=2, session=test_session)
    df1 = chain.select("first_name", "age", "city").to_pandas()
    assert df_equal(df1, df[:2])


def test_read_csv_column_types(tmp_dir, test_session):
    df = pd.DataFrame(DF_DATA)
    path = tmp_dir / "test.csv"
    df.to_csv(path, index=False)
    chain = dc.read_csv(
        path.as_uri(), column_types={"age": "str"}, session=test_session
    )
    df1 = chain.select("first_name", "age", "city").to_pandas()
    assert pd.api.types.is_string_dtype(df1["age"])


def test_read_csv_parse_options(tmp_dir, test_session):
    def skip_comment(row):
        if row.text.startswith("# "):
            return "skip"
        return "error"

    s = (
        "animals;n_legs;entry\n"
        "Flamingo;2;2022-03-01\n"
        "# Comment here:\n"
        "Horse;4;2022-03-02\n"
        "Brittle stars;5;2022-03-03\n"
        "Centipede;100;2022-03-04"
    )

    path = tmp_dir / "test.csv"
    path.write_text(s)

    chain = dc.read_csv(
        path.as_uri(),
        session=test_session,
        parse_options={"invalid_row_handler": skip_comment, "delimiter": ";"},
    )

    df = chain.select("animals", "n_legs", "entry").to_pandas()
    assert set(df["animals"]) == {"Horse", "Centipede", "Brittle stars", "Flamingo"}


@pytest.mark.parametrize("column_type", (str, dict))
@pytest.mark.parametrize("column", (None, "test_column"))
@pytest.mark.parametrize("model_name", (None, "TestModelNameExploded"))
def test_explode(tmp_dir, test_session, column_type, column, model_name):
    df = pd.DataFrame(DF_DATA_NESTED_NOT_NORMALIZED)
    path = tmp_dir / "test.json"
    df.to_json(path, orient="records", lines=True)

    chain = (
        dc.read_storage(path.as_uri(), session=test_session)
        .gen(
            content=lambda file: (ln for ln in file.read_text().split("\n") if ln),
            output=column_type,
        )
        .explode(
            "content",
            column=column,
            model_name=model_name,
            schema_sample_size=2,
        )
    )

    column = column or "content_expl"
    model_name = model_name or "ContentExplodedModel"

    # ``city`` is inferred Optional[str] (Charlie's row omits it); a missing value
    # now round-trips as None on both backends (previously the ClickHouse type
    # default "" for the non-nullable column).
    assert set(
        chain.to_list(
            f"{column}.na_me.first_select",
            f"{column}.age",
            f"{column}.city",
        )
    ) == {
        ("Alice", 25, "New York"),
        ("Bob", 30, "Los Angeles"),
        ("Charlie", 35, None),
        ("David", 40, "Houston"),
        ("Eva", 45, "Phoenix"),
        ("Ivan", 41, "San Francisco"),
    }

    assert chain.limit(1).to_values(column)[0].__class__.__name__ == model_name


def test_explode_list_with_null_items(test_session):
    chain = dc.read_values(
        json=[{"email": ["user@example.com", None]}], session=test_session
    ).explode("json")

    assert chain.to_values("json_expl.email") == [["user@example.com", None]]


def test_explode_raises_on_wrong_column_type(test_session):
    chain = dc.read_values(f1=features, session=test_session)

    with pytest.raises(TypeError):
        chain.explode("f1.count")


def test_to_json_features(tmp_dir, test_session):
    dc_to = dc.read_values(f1=features, num=range(len(features)), session=test_session)
    path = tmp_dir / "test.json"
    dc_to.order_by("f1.nnn", "f1.count").to_json(path)
    with open(path) as f:
        values = json.load(f)
    assert values == [
        {"f1": {"nnn": f.nnn, "count": f.count}, "num": n}
        for n, f in enumerate(features)
    ]


def test_to_json_features_nested(tmp_dir, test_session):
    dc_to = dc.read_values(sign1=features_nested, session=test_session)
    path = tmp_dir / "test.json"
    dc_to.order_by("sign1.fr.nnn", "sign1.fr.count").to_json(path)
    with open(path) as f:
        values = json.load(f)
    assert values == [
        {"sign1": {"label": f"label_{n}", "fr": {"nnn": f.nnn, "count": f.count}}}
        for n, f in enumerate(features)
    ]


def test_to_json_datetime(tmp_dir, test_session):
    timestamp = dt.datetime.now(dt.UTC)
    chain = dc.read_values(ts=[timestamp], session=test_session)

    path = tmp_dir / "dt.json"
    chain.to_json(path)

    with path.open() as fh:
        values = json.load(fh)

    expected_ts = timestamp.isoformat().replace("+00:00", "Z")
    assert values == [{"ts": expected_ts}]
    assert dt.datetime.fromisoformat(values[0]["ts"]) == timestamp


# These deprecation warnings occur in the datamodel-code-generator package.
@pytest.mark.filterwarnings("ignore::pydantic.warnings.PydanticDeprecatedSince20")
def test_to_read_jsonl(tmp_dir, test_session):
    df = pd.DataFrame(DF_DATA)
    dc_to = dc.read_pandas(df, session=test_session)
    path = tmp_dir / "test.jsonl"
    dc_to.order_by("first_name", "age").to_jsonl(path)

    with open(path) as f:
        values = [json.loads(line) for line in f.read().split("\n")]
    assert values == [
        {"first_name": n, "age": a, "city": c}
        for n, a, c in zip(
            DF_DATA["first_name"], DF_DATA["age"], DF_DATA["city"], strict=False
        )
    ]

    dc_from = dc.read_json(path.as_uri(), format="jsonl", session=test_session)
    df1 = dc_from.select("jsonl.first_name", "jsonl.age", "jsonl.city").to_pandas()
    df1 = df1["jsonl"]
    assert df_equal(df1, df)


# These deprecation warnings occur in the datamodel-code-generator package.
@pytest.mark.filterwarnings("ignore::pydantic.warnings.PydanticDeprecatedSince20")
def test_read_jsonl_jmespath(tmp_dir, test_session):
    df = pd.DataFrame(DF_DATA)
    values = [
        {"first_name": n, "age": a, "city": c}
        for n, a, c in zip(
            DF_DATA["first_name"], DF_DATA["age"], DF_DATA["city"], strict=False
        )
    ]
    path = tmp_dir / "test.jsonl"
    with open(path, "w") as f:
        for v in values:
            f.write(
                json.dumps({"data": "Contained Within", "row_version": 5, "value": v})
            )
            f.write("\n")

    dc_from = dc.read_json(
        path.as_uri(), format="jsonl", jmespath="value", session=test_session
    )
    df1 = dc_from.select("value.first_name", "value.age", "value.city").to_pandas()
    df1 = df1["value"]
    assert df_equal(df1, df)


def test_to_jsonl_features(tmp_dir, test_session):
    dc_to = dc.read_values(f1=features, num=range(len(features)), session=test_session)
    path = tmp_dir / "test.json"
    dc_to.order_by("f1.nnn", "f1.count").to_jsonl(path)
    with open(path) as f:
        values = [json.loads(line) for line in f.read().split("\n")]
    assert values == [
        {"f1": {"nnn": f.nnn, "count": f.count}, "num": n}
        for n, f in enumerate(features)
    ]


def test_to_jsonl_features_nested(tmp_dir, test_session):
    dc_to = dc.read_values(sign1=features_nested, session=test_session)
    path = tmp_dir / "test.json"
    dc_to.order_by("sign1.fr.nnn", "sign1.fr.count").to_jsonl(path)
    with open(path) as f:
        values = [json.loads(line) for line in f.read().split("\n")]
    assert values == [
        {"sign1": {"label": f"label_{n}", "fr": {"nnn": f.nnn, "count": f.count}}}
        for n, f in enumerate(features)
    ]


def test_read_parquet(tmp_dir, test_session):
    df = pd.DataFrame(DF_DATA)
    path = tmp_dir / "test.parquet"
    df.to_parquet(path)
    chain = dc.read_parquet(path.as_uri(), session=test_session)
    df1 = chain.select("first_name", "age", "city").to_pandas()

    assert df_equal(df1, df)


@pytest.fixture
def abc_parquet(tmp_dir):
    path = tmp_dir / "abc.parquet"
    pq.write_table(pa.table({"a": [1.0], "b": [10.0], "c": [100.0]}), path)
    return path.as_uri()


def test_read_parquet_select(abc_parquet, test_session):
    chain = dc.read_parquet(abc_parquet, session=test_session).select("c", "a")
    assert list(chain.schema) == ["c", "a"]
    assert chain.to_list("c", "a") == [(100.0, 1.0)]


def test_read_parquet_files_in_different_order(tmp_dir, test_session):
    pq.write_table(pa.table({"a": [1], "b": [10]}), tmp_dir / "1.parquet")
    pq.write_table(pa.table({"b": [20], "a": [2]}), tmp_dir / "2.parquet")
    chain = dc.read_parquet(tmp_dir.as_uri(), session=test_session).select("a", "b")
    assert sorted(chain.to_list("a", "b")) == [(1, 10), (2, 20)]


@pytest.mark.parametrize("missing", ["1.parquet", "2.parquet"])
def test_read_parquet_column_missing_in_some_files(tmp_dir, test_session, missing):
    full = "2.parquet" if missing == "1.parquet" else "1.parquet"
    pq.write_table(pa.table({"a": [1], "b": [10]}), tmp_dir / full)
    pq.write_table(pa.table({"b": [20]}), tmp_dir / missing)
    chain = dc.read_parquet(tmp_dir.as_uri(), session=test_session).select("a")
    values = chain.to_values("a")
    assert len(values) == 2
    assert set(values) == {1, None}


def test_read_parquet_with_incompatible_types(tmp_dir, test_session):
    pq.write_table(pa.table({"a": [1]}), tmp_dir / "1.parquet")
    pq.write_table(pa.table({"a": ["x"]}), tmp_dir / "2.parquet")
    chain = dc.read_parquet(tmp_dir.as_uri(), session=test_session)
    with pytest.raises(DatasetPrepareError, match="Unable to merge"):
        chain.to_list()


@pytest.mark.parametrize("reverse", [False, True])
def test_read_parquet_numeric_schema_drift(tmp_dir, test_session, reverse):
    raw = "observation.state.gripper_position"
    specs = [
        (0, pa.float32(), 0.125),
        (1, pa.float64(), 1.1250000001),
    ]
    if reverse:
        specs.reverse()

    for pos, (idx, typ, val) in enumerate(specs):
        pq.write_table(
            pa.table(
                {
                    "index": [idx],
                    "episode_index": [idx],
                    "frame_index": [0],
                    "building": ["A"],
                    "is_episode_successful": [True],
                    raw: pa.array([val], type=typ),
                }
            ),
            tmp_dir / f"{pos}.parquet",
        )

    chain = dc.read_parquet(tmp_dir.as_uri(), source=True, session=test_session)
    selected = chain.select(
        "source",
        "index",
        "episode_index",
        "frame_index",
        "building",
        "is_episode_successful",
    )
    assert sorted(selected.to_values("index")) == [0, 1]
    assert sorted(chain.to_values("observation_state_gripper_position")) == [
        0.125,
        1.1250000001,
    ]


def test_read_parquet_schema_widening_matrix(tmp_dir, test_session):
    pq.write_table(
        pa.table(
            {
                "id": pa.array([1], type=pa.int32()),
                "vec": pa.array([[0.125, 0.25]], type=pa.list_(pa.float32())),
                "nested": pa.array(
                    [{"x": 0.5, "n": 1}],
                    type=pa.struct([("x", pa.float32()), ("n", pa.int32())]),
                ),
                "maybe": pa.array([None], type=pa.null()),
            }
        ),
        tmp_dir / "1.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "maybe": pa.array([3.5], type=pa.float64()),
                "nested": pa.array(
                    [{"x": 1.1250000001, "n": 2**40}],
                    type=pa.struct([("x", pa.float64()), ("n", pa.int64())]),
                ),
                "vec": pa.array([[1.1250000001]], type=pa.list_(pa.float64())),
                "id": pa.array([2**40], type=pa.int64()),
                "only_second": pa.array([7], type=pa.int32()),
            }
        ),
        tmp_dir / "2.parquet",
    )
    # Empty shard with narrow types
    pq.write_table(
        pa.table(
            {
                "id": pa.array([], type=pa.int32()),
                "vec": pa.array([], type=pa.list_(pa.float32())),
                "nested": pa.array(
                    [], type=pa.struct([("x", pa.float32()), ("n", pa.int32())])
                ),
                "maybe": pa.array([], type=pa.float32()),
            }
        ),
        tmp_dir / "3.parquet",
    )

    chain = dc.read_parquet(tmp_dir.as_uri(), session=test_session).order_by("id")
    assert chain.to_values("id") == [1, 2**40]
    assert chain.to_values("vec") == [[0.125, 0.25], [1.1250000001]]
    assert chain.to_list("nested.x", "nested.n") == [
        (0.5, 1),
        (1.1250000001, 2**40),
    ]
    assert chain.to_values("maybe") == [None, 3.5]
    assert chain.to_values("only_second") == [None, 7]


def test_read_parquet_deferred_schema_conflict(tmp_dir, test_session):
    pq.write_table(
        pa.table(
            {
                "id": [1],
                "bad.col": [123],
                "other_bad": [1],
            }
        ),
        tmp_dir / "1.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "id": [2],
                "bad.col": ["abc"],
                "other_bad": [{"x": 1}],
            }
        ),
        tmp_dir / "2.parquet",
    )

    chain = dc.read_parquet(tmp_dir.as_uri(), session=test_session)

    # Selecting or filtering compatible columns works.
    assert sorted(chain.to_values("id")) == [1, 2]
    assert sorted(chain.select_except("bad_col", "other_bad").to_values("id")) == [1, 2]
    assert chain.filter(C("id") == 2).select("id").to_values("id") == [2]
    assert chain.count() == 2
    assert len(chain.select("source").to_list()) == 2

    # Selecting one conflicting column reports only that column and its signal name.
    with pytest.raises(DatasetPrepareError, match="Unable to merge") as exc_info:
        chain.to_values("bad_col")
    assert "bad.col" in str(exc_info.value)
    assert "bad_col" in str(exc_info.value)
    assert "other_bad" not in str(exc_info.value)

    # Filtering or ordering on a conflicting column raises even when not selected.
    with pytest.raises(DatasetPrepareError, match=r"bad\.col"):
        chain.filter(C("bad_col") == 123).select("id").to_list()
    with pytest.raises(DatasetPrepareError, match=r"bad\.col"):
        chain.order_by("bad_col").select("id").to_list()

    # Unprojected read raises.
    with pytest.raises(DatasetPrepareError, match="Unable to merge"):
        chain.to_list()
    with pytest.raises(DatasetPrepareError, match="Unable to merge"):
        chain.filter(C("id") == 1).to_list()

    # Failed executions must not corrupt the original chain.
    assert sorted(chain.to_values("id")) == [1, 2]

    # Non-projectable list output= and column= raise on execution; list output=
    # must not recommend select()/select_except().
    with pytest.raises(DatasetPrepareError, match="Unable to merge") as exc_info:
        dc.read_parquet(
            tmp_dir.as_uri(), output=["a", "b", "c"], session=test_session
        ).select("a").to_list()
    assert "select()" not in str(exc_info.value)
    assert "Normalize the input files" in str(exc_info.value)
    with pytest.raises(DatasetPrepareError, match="Unable to merge"):
        dc.read_parquet(tmp_dir.as_uri(), column="rec", session=test_session).to_list()


@pytest.mark.parametrize("source", [True, False])
def test_read_parquet_count_when_all_columns_conflict(tmp_dir, test_session, source):
    pq.write_table(pa.table({"bad": [1, 2]}), tmp_dir / "1.parquet")
    pq.write_table(pa.table({"bad": ["a", "b", "c"]}), tmp_dir / "2.parquet")

    chain = dc.read_parquet(tmp_dir.as_uri(), source=source, session=test_session)
    assert chain.count() == 5
    if source:
        assert len(chain.select("source").to_list()) == 5
    with pytest.raises(DatasetPrepareError, match="bad"):
        chain.to_list()


def test_read_csv_and_parse_tabular_schema_drift(tmp_dir, test_session):
    csv_dir = tmp_dir / "csv"
    csv_dir.mkdir()
    (csv_dir / "1.csv").write_text("id,bad\n1,123\n2,456\n")
    (csv_dir / "2.csv").write_text("id,bad\n3,abc\n")

    bad_dir = tmp_dir / "all_bad_csv"
    bad_dir.mkdir()
    (bad_dir / "1.csv").write_text("bad\n1\n2\n")
    (bad_dir / "2.csv").write_text("bad\na\nb\nc\n")

    pq_dir = tmp_dir / "pt"
    pq_dir.mkdir()
    pq.write_table(pa.table({"id": [1], "bad": [10]}), pq_dir / "1.parquet")
    pq.write_table(pa.table({"id": [2], "bad": ["x"]}), pq_dir / "2.parquet")

    chain = dc.read_csv(csv_dir.as_uri(), session=test_session)
    assert sorted(chain.to_values("id")) == [1, 2, 3]
    assert chain.count() == 3
    with pytest.raises(DatasetPrepareError, match="bad"):
        chain.to_list()

    # All-conflicting CSV with source=False supports count().
    bad_csv = dc.read_csv(bad_dir.as_uri(), source=False, session=test_session)
    assert bad_csv.count() == 5

    # Direct parse_tabular() also defers conflicts until read planning.
    pt_chain = dc.read_storage(pq_dir.as_uri(), session=test_session).parse_tabular(
        format="parquet"
    )
    assert sorted(pt_chain.to_values("id")) == [1, 2]
    with pytest.raises(DatasetPrepareError, match="bad"):
        pt_chain.to_list()


def test_read_parquet_output_with_mixed_integer_widths(tmp_dir, test_session):
    pq.write_table(pa.table({"a": pa.array([1], pa.int32())}), tmp_dir / "1.parquet")
    pq.write_table(
        pa.table({"a": pa.array([2**40], pa.int64())}), tmp_dir / "2.parquet"
    )
    chain = dc.read_parquet(tmp_dir.as_uri(), output={"x": int}, session=test_session)
    assert sorted(chain.to_values("x")) == [1, 2**40]


@pytest.fixture(params=["1.parquet", "2.parquet"])
def some_files_written_by_datachain(tmp_dir, test_session, request):
    exported = request.param
    plain = "2.parquet" if exported == "1.parquet" else "1.parquet"
    pq.write_table(pa.table({"x": [1], "y": [10]}), tmp_dir / plain)
    dc.read_values(x=[2], y=[20], session=test_session).to_parquet(tmp_dir / exported)
    return tmp_dir.as_uri()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"output": {"u": int, "v": int}},
        {"output": ["u", "v"]},
    ],
)
def test_read_parquet_output_some_files_written_by_datachain(
    some_files_written_by_datachain, test_session, kwargs
):
    with pytest.raises((DatasetPrepareError, ValueError), match="written by DataChain"):
        dc.read_parquet(
            some_files_written_by_datachain, session=test_session, **kwargs
        ).to_list()


def test_read_parquet_after_a_part_loses_its_metadata_reads_it_by_column_names(
    tmp_dir, test_session
):
    path = tmp_dir / "parts"
    path.mkdir()
    chain = dc.read_values(id=[1], p=[PointX(x=1)], session=test_session)
    chain.to_parquet(path / "1.parquet")
    table = pq.read_table(path / "1.parquet").replace_schema_metadata(None)
    pq.write_table(table, path / "2.parquet")
    chain = dc.read_parquet(path.as_uri(), source=False, session=test_session)
    assert chain.to_list("id", "p.x") == [(1, 1), (1, 1)]


def test_read_parquet_after_a_part_loses_its_metadata_reads_its_scalars_by_name(
    tmp_dir, test_session
):
    path = tmp_dir / "parts"
    path.mkdir()
    dc.read_values(a=[1], b=[2], session=test_session).to_parquet(path / "1.parquet")
    table = pq.read_table(path / "1.parquet").replace_schema_metadata(None)
    pq.write_table(table.select(["b", "a"]), path / "2.parquet")
    chain = dc.read_parquet(path.as_uri(), source=False, session=test_session)
    assert chain.to_list("a", "b") == [(1, 2), (1, 2)]


def test_read_parquet_output_names_the_file_unlike_the_first(
    some_files_written_by_datachain, test_session
):
    with pytest.raises(ValueError, match=r"'2\.parquet' is"):
        dc.read_parquet(
            some_files_written_by_datachain,
            output={"u": int, "v": int},
            session=test_session,
        ).to_list()


class Point(DataModel):
    x: int
    y: int


class PointX(DataModel):
    x: int


@pytest.fixture
def point_parquet(tmp_dir, test_session):
    path = tmp_dir / "exported.parquet"
    dc.read_values(
        a=[1], p=[Point(x=2, y=3)], b=["z"], session=test_session
    ).to_parquet(path)
    return path.as_uri()


def test_read_parquet_select_keeps_the_requested_signal_order(
    point_parquet, test_session
):
    chain = dc.read_parquet(point_parquet, session=test_session).select("p", "a")
    assert list(chain.schema) == ["p", "a"]
    ((p, a),) = chain.to_list("p", "a")
    assert (p.x, p.y, a) == (2, 3, 1)


def test_read_parquet_select_builds_a_partial_model(point_parquet, test_session):
    chain = dc.read_parquet(point_parquet, session=test_session).select("p.x")
    assert [p.model_dump() for p in chain.to_values("p")] == [{"x": 2}]


@pytest.mark.parametrize("output", [["n", "q", "s"], {"n": int, "q": Point, "s": str}])
def test_read_parquet_output_written_by_datachain_takes_signals_by_position(
    point_parquet, test_session, output
):
    chain = dc.read_parquet(point_parquet, output=output, session=test_session)
    assert chain.to_list("n", "q.y", "s") == [(1, 3, "z")]


@pytest.mark.parametrize("output", [["p"], {"p": Point}])
def test_read_parquet_output_must_fit_signals_written_by_datachain(
    point_parquet, test_session, output
):
    with pytest.raises(DatasetPrepareError, match="1 fields but 3 columns"):
        dc.read_parquet(point_parquet, output=output, session=test_session)


def test_read_parquet_list_output_renames_repeated_names_written_by_datachain(
    tmp_dir, test_session
):
    path = tmp_dir / "abc.parquet"
    dc.read_values(a=[1], b=[2], c=[3], session=test_session).to_parquet(path)
    chain = dc.read_parquet(path.as_uri(), output=["q", "q", "r"], session=test_session)
    assert chain.to_list("q", "c0_q", "r") == [(1, 2, 3)]


@pytest.mark.parametrize(
    "output,error",
    [
        ({"n": int, "q": int, "s": str}, "q is not a model, unlike p"),
        ({"n": PointX, "q": Point, "s": str}, "n is a model, unlike a"),
        (
            {"n": int, "q": Point | None, "s": str},
            "q can't be optional, as p is never None",
        ),
    ],
)
def test_read_parquet_output_models_must_fit_signals_written_by_datachain(
    point_parquet, test_session, output, error
):
    with pytest.raises(DatasetPrepareError, match=error):
        dc.read_parquet(point_parquet, output=output, session=test_session)


@pytest.fixture
def reexported_parquet(tmp_dir, test_session):
    pq.write_table(pa.table({"a": [1]}), tmp_dir / "orig.parquet")
    path = tmp_dir / "re.parquet"
    chain = dc.read_parquet((tmp_dir / "orig.parquet").as_uri(), session=test_session)
    chain.to_parquet(path)
    return path.as_uri()


def test_read_parquet_column_keeps_stored_source_alongside_new_source(
    reexported_parquet, test_session
):
    chain = dc.read_parquet(reexported_parquet, column="data", session=test_session)
    paths = chain.to_list("data.source.file.path", "source.file.path")
    assert paths == [("orig.parquet", "re.parquet")]


def test_read_parquet_keeps_a_stored_source_of_another_type(tmp_dir, test_session):
    path = tmp_dir / "s.parquet"
    dc.read_values(source=["x"], n=[1], session=test_session).to_parquet(path)
    chain = dc.read_parquet(path.as_uri(), session=test_session)
    assert chain.to_list("source", "c0_source.file.path") == [("x", "s.parquet")]


def test_read_parquet_keeps_stored_source_without_source(
    reexported_parquet, test_session
):
    chain = dc.read_parquet(reexported_parquet, source=False, session=test_session)
    assert chain.to_list("a", "source.file.path") == [(1, "orig.parquet")]


@pytest.mark.parametrize("output", [["n"], {"n": int}])
def test_read_parquet_output_skips_stored_source_with_source(
    reexported_parquet, test_session, output
):
    chain = dc.read_parquet(reexported_parquet, output=output, session=test_session)
    assert chain.to_list("n", "source.file.path") == [(1, "re.parquet")]


def test_read_parquet_output_partial_model_written_by_datachain(
    point_parquet, test_session
):
    output = {"n": int, "q": PointX, "s": str}
    chain = dc.read_parquet(point_parquet, output=output, session=test_session)
    ((n, q, s),) = chain.to_list("n", "q", "s")
    assert (n, q.model_dump(), s) == (1, {"x": 2}, "z")


class NullablePoint(DataModel):
    x: int | None = None
    y: int


def test_read_parquet_select_keeps_a_present_optional_parent_with_null_fields(
    tmp_dir, test_session
):
    path = tmp_dir / "optional.parquet"
    points = [NullablePoint(x=None, y=3), None]
    output = {"id": int, "p": NullablePoint | None}
    dc.read_values(id=[1, 2], p=points, output=output, session=test_session).to_parquet(
        path
    )
    chain = dc.read_parquet(path.as_uri(), session=test_session).select("id", "p.x")
    rows = chain.order_by("id").to_list("id", "p")
    assert [(i, p and p.model_dump()) for i, p in rows] == [(1, {"x": None}), (2, None)]


class DefaultX(DataModel):
    x: int | None = 5
    y: int


class OnlyY(DataModel):
    y: int


def _write_x_then_no_x(path, session, optional=False, names=("1", "2")):
    path.mkdir()
    points = [DefaultX(x=1, y=2), OnlyY(y=7)]
    for name, i, point in zip(names, [1, 2], points, strict=True):
        model = type(point) | None if optional else type(point)
        output = {"id": int, "p": model}
        dc.read_values(id=[i], p=[point], output=output, session=session).to_parquet(
            path / f"{name}.parquet"
        )
    return path.as_uri()


@pytest.mark.parametrize("with_output", [False, True])
@pytest.mark.parametrize("optional", [False, True])
def test_read_parquet_reads_a_field_missing_from_a_file_as_its_default(
    tmp_dir, test_session, optional, with_output
):
    uri = _write_x_then_no_x(tmp_dir / "parts", test_session, optional)
    model = DefaultX | None if optional else DefaultX
    if with_output:
        chain = dc.read_parquet(
            uri, output={"id": int, "p": model}, source=False, session=test_session
        )
    else:
        chain = dc.read_parquet(uri, source=False, session=test_session).select(
            "id", "p.x"
        )
    assert chain.order_by("id").to_values("p.x") == [1, 5]


@pytest.mark.parametrize("names", [("1", "2"), ("2", "1")])
def test_read_parquet_output_field_a_file_lacks_takes_its_default_in_any_file_order(
    tmp_dir, test_session, names
):
    uri = _write_x_then_no_x(tmp_dir / "parts", test_session, names=names)
    chain = dc.read_parquet(
        uri, output={"id": int, "p": DefaultX}, source=False, session=test_session
    )
    assert chain.order_by("id").to_values("p.x") == [1, 5]


@pytest.mark.parametrize("model", [Point, PointX])
def test_read_parquet_output_field_a_file_lacks_with_no_default_raises(
    tmp_dir, test_session, model
):
    uri = _write_x_then_no_x(tmp_dir / "parts", test_session)
    chain = dc.read_parquet(
        uri, output={"id": int, "p": model}, source=False, session=test_session
    )
    with pytest.raises(ValidationError, match=r"p\.x\n  Field required"):
        chain.to_list()


def test_read_parquet_field_a_file_lacks_after_its_model_is_rebuilt_reads_the_rest(
    tmp_dir, empty_model_store, test_session
):
    path = tmp_dir / "parts"
    path.mkdir()
    for i, point in enumerate([Point(x=1, y=2), OnlyY(y=7)], 1):
        chain = dc.read_values(id=[i], p=[point], session=test_session)
        chain.to_parquet(path / f"{i}.parquet")
    # Without the model's code, x: int is rebuilt with a default of None. Only a DB
    # with nullable int columns keeps that None, so p.x isn't checked.
    ModelStore.store.clear()
    chain = dc.read_parquet(path.as_uri(), source=False, session=test_session)
    assert chain.order_by("id").to_values("p.y") == [2, 7]


class XWithDefaults(DataModel):
    x: int
    name: str = Field(default_factory=lambda data: f"point-{data['x']}")
    label: str = "default"

    @field_validator("label")
    @classmethod
    def shout(cls, value: str) -> str:
        return f"{value}!"


def test_read_parquet_output_field_a_file_lacks_takes_its_default_per_row_unvalidated(
    tmp_dir, test_session
):
    path = tmp_dir / "points.parquet"
    points = [PointX(x=1), PointX(x=2)]
    dc.read_values(id=[1, 2], p=points, session=test_session).to_parquet(path)
    chain = dc.read_parquet(
        path.as_uri(),
        output={"id": int, "p": XWithDefaults},
        source=False,
        session=test_session,
    )
    assert chain.order_by("id").to_list("p.name", "p.label") == [
        ("point-1", "default"),
        ("point-2", "default"),
    ]


class XWithRequiredLabel(DataModel):
    x: int
    label: str


def test_read_parquet_after_inactive_arms_lack_a_required_field_reads_the_rows(
    tmp_dir, test_session
):
    path = tmp_dir / "rows.parquet"
    output = {"id": int, "p": PointX | None, "u": XWithRequiredLabel | int}
    dc.read_values(
        id=[1, 2], p=[None, None], u=[3, 4], output=output, session=test_session
    ).to_parquet(path)
    pq.write_table(
        pq.read_table(path).drop_columns(["u.XWithRequiredLabel.label"]),
        path,
    )
    chain = dc.read_parquet(
        path.as_uri(),
        output={
            "id": int,
            "p": XWithRequiredLabel | None,
            "u": XWithRequiredLabel | int,
        },
        source=False,
        session=test_session,
    )
    assert chain.order_by("id").to_list("p", "u") == [(None, 3), (None, 4)]


class OnlyDefaultX(DataModel):
    x: int | None = 5


@pytest.mark.parametrize("optional", [False, True])
def test_read_parquet_after_a_present_model_lacks_its_fields_takes_their_defaults(
    tmp_dir, test_session, optional
):
    path = tmp_dir / "y.parquet"
    stored = OnlyY | None if optional else OnlyY
    output = {"p": stored}
    dc.read_values(p=[OnlyY(y=7)], output=output, session=test_session).to_parquet(path)
    read = OnlyDefaultX | None if optional else OnlyDefaultX
    chain = dc.read_parquet(
        path.as_uri(), output={"p": read}, source=False, session=test_session
    )
    assert chain.to_values("p.x") == [5]


@pytest.mark.parametrize("column", ["p.x", "p.DefaultX.x"])
def test_read_parquet_select_reads_a_union_field_missing_from_a_file_as_its_default(
    tmp_dir, test_session, column
):
    path = tmp_dir / "parts"
    path.mkdir()
    for i in (1, 2):
        dc.read_values(
            id=[i],
            p=[DefaultX(x=i, y=2)],
            output={"id": int, "p": DefaultX | int},
            session=test_session,
        ).to_parquet(path / f"{i}.parquet")
    table = pq.read_table(path / "2.parquet")
    pq.write_table(table.drop_columns(["p.DefaultX.x"]), path / "2.parquet")
    chain = dc.read_parquet(path.as_uri(), source=False, session=test_session).select(
        "id", column
    )
    assert [p.x for p in chain.order_by("id").to_values("p")] == [1, 5]


class Note(DataModel):
    text: str | None = None


class Card(DataModel):
    note: Note


class MaybeCard(DataModel):
    note: Note | None = None


@pytest.fixture
def nested_parquet(tmp_dir, test_session):
    path = tmp_dir / "nested.parquet"
    dc.read_values(
        id=[0, 1, 2, 3],
        u=[Note(), Note(text="a"), Card(note=Note(text="b")), None],
        c=[Card(note=Note()), Card(note=Note(text="a")), None, None],
        m=[MaybeCard(note=Note()), MaybeCard(note=Note(text="a")), MaybeCard(), None],
        output={
            "id": int,
            "u": Note | Card | None,
            "c": Card | None,
            "m": MaybeCard | None,
        },
        session=test_session,
    ).to_parquet(path)
    return path


@pytest.fixture
def card_in_first_file_only(tmp_dir, test_session):
    path = tmp_dir / "parts"
    path.mkdir()
    dc.read_values(
        id=[1],
        c=[Card(note=Note(text="a"))],
        output={"id": int, "c": Card | None},
        session=test_session,
    ).to_parquet(path / "1.parquet")
    dc.read_values(id=[2], session=test_session).to_parquet(path / "2.parquet")
    return path.as_uri()


@pytest.mark.parametrize(
    "kwargs,signal",
    [
        ({}, "c"),
        ({"output": {"id": int, "v": Card | None}}, "v"),
    ],
)
def test_read_parquet_reads_a_parent_missing_from_a_file_as_none(
    card_in_first_file_only, test_session, kwargs, signal
):
    chain = dc.read_parquet(
        card_in_first_file_only, source=False, session=test_session, **kwargs
    )
    first, second = chain.order_by("id").to_values(signal)
    assert first is not None
    assert second is None


def test_read_parquet_rejects_a_tag_the_file_does_not_declare(tmp_dir, test_session):
    path = tmp_dir / "bad_tag.parquet"
    dc.read_values(
        id=[1],
        u=[Note(text="a")],
        output={"id": int, "u": Note | int | None},
        session=test_session,
    ).to_parquet(path)
    table = pq.read_table(path)
    i = table.column_names.index("u._type_tag")
    table = table.set_column(i, "u._type_tag", pa.array(["Bogus"]))
    pq.write_table(table, path)
    with pytest.raises(
        DataChainParamsError, match="'Bogus' is not one of the declared"
    ):
        dc.read_parquet(
            path.as_uri(),
            output={"id": int, "u": Note | int | None},
            session=test_session,
        ).to_list()


class PointAndNote(DataModel):
    x: int
    note: Note | None = Note(text="default")


def test_read_parquet_output_model_field_not_in_the_file_keeps_its_default(
    point_parquet, test_session
):
    output = {"n": int, "v": PointAndNote, "s": str}
    chain = dc.read_parquet(point_parquet, output=output, session=test_session)
    assert [(v.x, v.note) for v in chain.to_values("v")] == [(2, Note(text="default"))]


def drop_type_tags(path):
    table = pq.read_table(path)
    tags = [c for c in table.column_names if c.endswith("._type_tag")]
    pq.write_table(table.drop_columns(tags), path)


def test_read_parquet_rejects_a_file_written_before_union_types(
    nested_parquet, test_session
):
    drop_type_tags(nested_parquet)
    with pytest.raises(DatasetPrepareError, match="written before union types"):
        dc.read_parquet(nested_parquet.as_uri(), session=test_session)


def test_read_parquet_output_reading_rejects_a_file_written_before_union_types(
    nested_parquet, test_session
):
    drop_type_tags(nested_parquet)
    chain = dc.read_parquet(
        nested_parquet.as_uri(),
        output={
            "id": int,
            "u": Note | Card | None,
            "c": Card | None,
            "m": MaybeCard | None,
        },
        session=test_session,
    )
    with pytest.raises(ValueError, match="written before union types"):
        chain.to_list()


class RequiredUnionRow(DataModel):
    id: int
    u: Note | Card
    c: Card | None
    m: MaybeCard | None


@pytest.mark.parametrize(
    "output,error",
    [
        (
            {
                "id": int,
                "u": Note | Card | None,
                "c": Card,
                "m": MaybeCard | None,
            },
            "c must be optional, as c can be None",
        ),
        (
            RequiredUnionRow,
            "u must be optional, as u can be None",
        ),
    ],
)
def test_read_parquet_output_must_be_optional_as_its_signal(
    nested_parquet, test_session, output, error
):
    with pytest.raises(DatasetPrepareError, match=error):
        dc.read_parquet(nested_parquet.as_uri(), output=output, session=test_session)


@pytest.mark.parametrize(
    "output,error",
    [
        (
            {
                "id": int | str | None,
                "u": Note | Card | None,
                "c": Card | None,
                "m": MaybeCard | None,
            },
            "id is a union of int, str, unlike id",
        ),
        (
            {
                "id": int,
                "u": int,
                "c": Card | None,
                "m": MaybeCard | None,
            },
            "u is not a union, unlike u",
        ),
        (
            {
                "id": int,
                "u": Note | int | None,
                "c": Card | None,
                "m": MaybeCard | None,
            },
            "u is a union of Note, int, unlike u",
        ),
    ],
)
def test_read_parquet_output_must_be_a_union_where_its_signal_is(
    nested_parquet, test_session, output, error
):
    with pytest.raises(DatasetPrepareError, match=error):
        dc.read_parquet(nested_parquet.as_uri(), output=output, session=test_session)


@pytest.mark.parametrize(
    "stored,read,error",
    [
        (Card(note=Note()), MaybeCard, "q.note can't be optional, as p.note is never"),
        (MaybeCard(), Card, "q.note must be optional, as p.note can be None"),
    ],
)
def test_read_parquet_output_nested_models_must_be_optional_as_their_signals(
    tmp_dir, test_session, stored, read, error
):
    path = tmp_dir / "card.parquet"
    dc.read_values(p=[stored], session=test_session).to_parquet(path)
    with pytest.raises(DatasetPrepareError, match=error):
        dc.read_parquet(path.as_uri(), output={"q": read}, session=test_session)


@pytest.mark.parametrize("output", [None, ["id", "value"]])
def test_read_parquet_reads_a_list_empty_in_one_file(tmp_dir, test_session, output):
    path = tmp_dir / "parts"
    path.mkdir()
    for i, value in [(0, []), (1, [1])]:
        dc.read_values(
            id=[i],
            value=[value],
            output={"id": int, "value": list[int]},
            session=test_session,
        ).to_parquet(path / f"{i}.parquet")
    chain = dc.read_parquet(
        path.as_uri(),
        output=output,
        source=False,
        session=test_session,
    )
    assert chain.order_by("id").to_values("value") == [[], [1]]


def test_parse_tabular_takes_signals_from_the_first_file_by_path(tmp_dir, test_session):
    uri = _write_x_then_no_x(tmp_dir / "parts", test_session)
    files = dc.read_storage(uri, session=test_session).order_by("file.path")
    chain = (
        dc.read_values(file=files.to_values("file")[::-1], session=test_session)
        .parse_tabular(source=False)
        .select("id", "p.x")
    )
    assert chain.order_by("id").to_values("p.x") == [1, 5]


def test_read_parquet_output_must_fit_columns_read(abc_parquet, test_session):
    with pytest.raises(
        DatasetPrepareError, match=r"1 fields but 3 columns.*\.select\(\.\.\.\)"
    ):
        dc.read_parquet(abc_parquet, output={"c": float}, session=test_session)


def test_read_parquet_output_reads_files_by_the_first_file_columns(
    tmp_dir, test_session
):
    pq.write_table(pa.table({"a": [1], "b": [10]}), tmp_dir / "1.parquet")
    pq.write_table(pa.table({"b": [20], "a": [2]}), tmp_dir / "2.parquet")
    chain = dc.read_parquet(
        tmp_dir.as_uri(), output={"x": int, "y": int}, session=test_session
    )
    assert sorted(chain.to_list("x", "y")) == [(1, 10), (2, 20)]


@pytest.mark.parametrize(
    "first,second,output,expected",
    [
        (pa.array([1]), pa.array([1.5]), float, [1.0, 1.5]),
        (pa.array([1], pa.int32()), pa.array([2**40]), int, [1, 2**40]),
    ],
)
def test_read_parquet_output_keeps_each_file_types(
    tmp_dir, test_session, first, second, output, expected
):
    pq.write_table(pa.table({"a": first}), tmp_dir / "1.parquet")
    pq.write_table(pa.table({"a": second}), tmp_dir / "2.parquet")
    chain = dc.read_parquet(
        tmp_dir.as_uri(), output={"a": output}, session=test_session
    )
    assert sorted(chain.to_values("a")) == expected


def test_read_parquet_output_keeps_each_file_struct_fields(tmp_dir, test_session):
    class Item(DataModel):
        a: int
        b: int | None = None

    pq.write_table(pa.table({"item": [{"a": 1}]}), tmp_dir / "1.parquet")
    pq.write_table(pa.table({"item": [{"a": 2, "b": 3}]}), tmp_dir / "2.parquet")
    chain = dc.read_parquet(
        tmp_dir.as_uri(), output={"item": Item}, session=test_session
    )
    assert chain.order_by("item.a").to_list("item.a", "item.b") == [(1, None), (2, 3)]


def test_read_parquet_output_decodes_each_file_hf_labels(tmp_dir, test_session):
    for name, labels in [("1.parquet", ["no", "yes"]), ("2.parquet", ["yes", "no"])]:
        features = Features({"label": ClassLabel(names=labels)})
        Dataset.from_dict({"label": [0]}, features=features).to_parquet(tmp_dir / name)
    chain = dc.read_parquet(
        tmp_dir.as_uri(), output={"label": HFClassLabel}, session=test_session
    )
    assert sorted(chain.to_values("label.string")) == ["no", "yes"]


def test_read_parquet_output_skips_partition_columns(tmp_dir, test_session):
    (tmp_dir / "year=2024").mkdir()
    pq.write_table(pa.table({"a": [1], "b": [2]}), tmp_dir / "year=2024" / "p.parquet")
    uri = tmp_dir.as_uri()
    chain = dc.read_parquet(uri, output={"a": int, "b": int}, session=test_session)
    assert chain.to_list("a", "b") == [(1, 2)]
    output = {"a": int, "b": int, "year": int}
    chain = dc.read_parquet(uri, output=output, session=test_session)
    assert chain.to_list("a", "b", "year") == [(1, 2, 2024)]


def test_read_parquet_output_skips_pandas_index(tmp_dir, test_session):
    path = tmp_dir / "indexed.parquet"
    pd.DataFrame({"a": [1], "b": [2]}, index=["r1"]).to_parquet(path)
    output = {"a": int, "b": int}
    chain = dc.read_parquet(path.as_uri(), output=output, session=test_session)
    assert chain.to_list("a", "b") == [(1, 2)]


def test_read_parquet_output_renames_by_position(abc_parquet, test_session):
    output = {"c": float, "b": float, "a": float}
    chain = dc.read_parquet(abc_parquet, output=output, session=test_session)
    assert chain.to_list("c", "b", "a") == [(1.0, 10.0, 100.0)]


@pytest.mark.parametrize("settings", [{}, {"prefetch": 8}])
def test_read_parquet_select_keeps_the_chain_prefetch(
    abc_parquet, test_session, settings
):
    chain = dc.read_parquet(
        abc_parquet, settings=settings, session=test_session
    ).select("a")
    assert chain._settings.prefetch == settings.get("prefetch", DEFAULT_PREFETCH)


def test_read_csv_nrows_keep_the_chain_prefetch(tmp_dir, test_session):
    path = tmp_dir / "test.csv"
    path.write_text("a\n1\n2\n")
    chain = dc.read_csv(path.as_uri(), nrows=1, session=test_session)
    assert chain._settings.prefetch == DEFAULT_PREFETCH


@pytest.mark.parametrize(
    "format,content",
    [("json", '[{"a": 1}, {"a": 2}]'), ("jsonl", '{"a": 1}\n{"a": 2}\n')],
)
def test_read_json_nrows_keep_the_chain_prefetch(
    tmp_dir, test_session, format, content
):
    path = tmp_dir / f"test.{format}"
    path.write_text(content)
    chain = dc.read_json(path.as_uri(), format=format, nrows=1, session=test_session)
    assert chain._settings.prefetch == DEFAULT_PREFETCH


def _narrowed_json_fields(monkeypatch) -> list[list[str]]:
    """The model fields of each narrowed JSON read."""
    from datachain.lib.dc.json import _ReadJson

    narrowed: list[list[str]] = []
    narrow = _ReadJson.narrow

    def spy(self, request):
        if (projected := narrow(self, request)) is not None:
            [model] = projected.source.output.values.values()
            narrowed.append(list(model.model_fields))
        return projected

    monkeypatch.setattr(_ReadJson, "narrow", spy)
    return narrowed


def test_read_json_stores_only_the_fields_a_chain_uses(
    tmp_dir, test_session, monkeypatch
):
    rows = [
        {"user-id": i, "ts": f"t{i}", "nested": {"a": i, "b": [i]}} for i in range(3)
    ]
    (tmp_dir / "t.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    narrowed = _narrowed_json_fields(monkeypatch)
    chain = dc.read_json(tmp_dir.as_uri(), format="jsonl", session=test_session)

    narrow = chain.select("jsonl.user_id", "jsonl.nested.a")
    values = narrow.to_list("jsonl.user_id", "jsonl.nested.a")

    assert sorted(values) == [(0, 0), (1, 1), (2, 2)]
    assert narrowed == [["user_id", "nested"]]
    assert chain.order_by("jsonl.ts").to_values("jsonl")[0].nested.b == [0]
    assert narrowed == [["user_id", "nested"]]  # the whole model is not narrowed


def test_read_json_narrowed_keeps_the_spec_model_whole(tmp_dir, test_session):
    class Rec(dc.DataModel):
        id: int
        value: int

    dc.read_values(r=[Rec(id=1, value=10)], session=test_session).save("recs")
    (tmp_dir / "t.jsonl").write_text(json.dumps({"id": 2, "value": 20}) + "\n")
    chain = dc.read_json(
        tmp_dir.as_uri(), format="jsonl", spec=Rec, session=test_session
    )

    assert chain.select("jsonl.id").to_values("jsonl.id") == [2]
    assert dc.read_dataset("recs", session=test_session).to_values("r") == [
        Rec(id=1, value=10)
    ]


def test_read_json_narrowed_with_a_delta_result_key(tmp_dir, test_session):
    # the read keeps the file's path in `src`, the delta result key
    (tmp_dir / "t.jsonl").write_text(json.dumps({"id": 1, "src": "t.jsonl"}) + "\n")
    chain = dc.read_json(
        tmp_dir.as_uri(),
        format="jsonl",
        delta=True,
        delta_on="file.path",
        delta_result_on="jsonl.src",
        session=test_session,
    )

    assert chain.select("jsonl.id").to_values("jsonl.id") == [1]
    assert chain.count() == 1


def test_narrowed_json_reads_with_other_arguments_share_no_results(
    tmp_dir, test_session
):
    class Rec(dc.DataModel):
        id: int
        value: int

    rows = [{"id": i, "value": i, "a": {"id": 10 + i, "value": 0}} for i in range(3)]
    (tmp_dir / "t.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def ids(**kwargs):
        chain = dc.read_json(
            tmp_dir.as_uri(), format="jsonl", spec=Rec, session=test_session, **kwargs
        )
        return sorted(chain.select("jsonl.id").to_values("jsonl.id"))

    assert ids(nrows=1) == [0]
    assert ids(nrows=3) == [0, 1, 2]
    assert ids(jmespath="a", column="jsonl") == [10, 11, 12]


def test_read_json_counts_a_model_without_fields(tmp_dir, test_session):
    class Empty(dc.DataModel):
        pass

    (tmp_dir / "t.jsonl").write_text("{}\n{}\n")
    chain = dc.read_json(
        tmp_dir.as_uri(), format="jsonl", spec=Empty, session=test_session
    )

    assert chain.count() == 2


@pytest.mark.parametrize("checkpoints", [True, False])
@pytest.mark.parametrize("given_spec", [True, False])
def test_read_json_narrowed_keeps_the_rows_a_full_read_keeps(
    tmp_dir, test_session, monkeypatch, checkpoints, given_spec
):
    if not checkpoints:
        monkeypatch.setenv("DATACHAIN_IGNORE_CHECKPOINTS", "True")

    class Rec(dc.DataModel):
        id: int
        value: int

    # the schema comes from the first row: `value` is a required int
    (tmp_dir / "sample.jsonl").write_text(json.dumps({"id": 0, "value": 0}) + "\n")
    rows = [{"id": 1, "value": 2}, {"id": 2, "value": "bad"}, {"id": 3}]
    (tmp_dir / "data" / "t.jsonl").parent.mkdir()
    (tmp_dir / "data" / "t.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    chain = dc.read_json(
        (tmp_dir / "data").as_uri(),
        format="jsonl",
        session=test_session,
        **(
            {"spec": Rec}
            if given_spec
            else {"schema_from": (tmp_dir / "sample.jsonl").as_uri()}
        ),
    )

    assert chain.select("jsonl.id").to_values("jsonl.id") == [1]
    assert chain.count() == 1
    assert chain.to_values("jsonl.id") == [1]


@pytest.mark.parametrize(
    "order,expected",
    [
        (("ints", "strings"), ([1], [2])),
        (("strings", "ints"), ([2], [1])),
    ],
)
def test_read_json_narrowed_same_model_name_different_schemas(
    tmp_dir, test_session, order, expected
):
    data_path = tmp_dir / "data.jsonl"
    data_path.write_text('{"id":1,"v":42}\n{"id":2,"v":"text"}\n')
    samples = {
        "ints": tmp_dir / "ints.jsonl",
        "strings": tmp_dir / "strings.jsonl",
    }
    samples["ints"].write_text('{"id":0,"v":1}\n')
    samples["strings"].write_text('{"id":0,"v":"sample"}\n')

    from datachain.query.pushdown import ReadRequest

    req = ReadRequest(frozenset({"jsonl__id"}))
    projected = {}
    results = []
    for key in order:
        chain = dc.read_json(
            data_path.as_uri(),
            schema_from=samples[key].as_uri(),
            format="jsonl",
            model_name="Record",
            session=test_session,
        )
        nar = chain._query.steps[-1].udf.inner.narrow(req)
        assert nar is not None
        projected[key] = nar.source
        results.append(chain.to_values("jsonl.id"))

    assert tuple(results) == expected
    for include_body in (True, False):
        assert projected["ints"].hash(include_body) != projected["strings"].hash(
            include_body
        )

    repeat = dc.read_json(
        data_path.as_uri(),
        schema_from=samples[order[0]].as_uri(),
        format="jsonl",
        model_name="Record",
        session=test_session,
    )
    repeat_nar = repeat._query.steps[-1].udf.inner.narrow(req)
    assert repeat_nar is not None
    repeat_udf = repeat_nar.source
    for include_body in (True, False):
        assert repeat_udf.hash(include_body) == projected[order[0]].hash(include_body)


def test_read_parquet_select_is_part_of_the_step(abc_parquet, test_session):
    def read(column):
        return (
            dc.read_parquet(abc_parquet, session=test_session)
            .select(column)
            .to_values(column)
        )

    assert read("a") == [1.0]
    assert read("b") == [10.0]


@pytest.mark.parametrize("written_by_datachain", [False, True])
@pytest.mark.parametrize(
    "kwargs,signal",
    [({}, "b"), ({"output": {"b": int}}, "b"), ({"column": "t"}, "t.b")],
)
def test_read_parquet_one_column_without_source(
    tmp_dir, test_session, kwargs, signal, written_by_datachain
):
    path = tmp_dir / "one.parquet"
    if written_by_datachain:
        dc.read_values(b=[2], session=test_session).to_parquet(path)
    else:
        pq.write_table(pa.table({"b": [2]}), path)
    chain = dc.read_parquet(path.as_uri(), source=False, session=test_session, **kwargs)
    assert chain.to_values(signal) == [2]


@pytest.mark.parametrize("source_type", [ArrowRow, ArrowRow | None])
def test_read_parquet_exported_with_only_source_reads_new_source(
    test_session, tmp_dir, source_type
):
    csv = tmp_dir / "df.csv"
    csv.write_text("n\n1\n")
    old = dc.read_csv(csv.as_uri(), session=test_session).to_values("source")
    path = tmp_dir / "df.parquet"
    dc.read_values(
        source=old, output={"source": source_type}, session=test_session
    ).to_parquet(path)

    chain = dc.read_parquet(path.as_uri(), session=test_session)
    assert [(s.file.path, s.index) for s in chain.to_values("source")] == [
        ("df.parquet", 0)
    ]


def test_read_parquet_exported_with_source(test_session, tmp_dir):
    path = tmp_dir / "df.parquet"
    path2 = tmp_dir / "df2.parquet"
    df = pd.DataFrame(DF_DATA)

    df.to_parquet(path)
    dc.read_parquet(path, source=True).to_parquet(path2)
    df1 = (
        dc.read_parquet(path2, source=True)
        .select("first_name", "age", "city")
        .to_pandas()
    )

    assert df_equal(df1, df)


def test_read_parquet_exported_with_source_into_column_keeps_both_sources(
    test_session, tmp_dir
):
    path = tmp_dir / "df.parquet"
    exported = tmp_dir / "exported.parquet"
    pd.DataFrame({"n": [1]}).to_parquet(path)
    dc.read_parquet(path.as_uri(), session=test_session).to_parquet(exported)

    chain = dc.read_parquet(exported.as_uri(), column="data", session=test_session)
    ((source, data),) = chain.to_list("source", "data")
    assert source.file.path == "exported.parquet"
    assert data.source.file.path == "df.parquet"
    assert data.n == 1


def test_read_parquet_exported_with_optional_source_replaces_it(test_session, tmp_dir):
    path = tmp_dir / "df.parquet"
    dc.read_values(
        source=[None],
        n=[1],
        output={"source": ArrowRow | None, "n": int},
        session=test_session,
    ).to_parquet(path)

    chain = dc.read_parquet(path.as_uri(), session=test_session)
    ((source, n),) = chain.to_list("source", "n")
    assert (source.file.path, n) == ("df.parquet", 1)


def test_read_parquet_exported_with_str_source_names_new_source_c0_source(
    test_session, tmp_dir
):
    path = tmp_dir / "df.parquet"
    dc.read_values(source=["s3"], session=test_session).to_parquet(path)

    chain = dc.read_parquet(path.as_uri(), session=test_session)
    ((c0_source, source),) = chain.to_list("c0_source", "source")
    assert (c0_source.file.path, source) == ("df.parquet", "s3")


@pytest.mark.parametrize("name", ["source", "Source"])
@pytest.mark.parametrize("fmt", ["csv", "parquet"])
def test_read_file_with_source_column_names_new_source_c0_source(
    tmp_dir, test_session, fmt, name
):
    path = tmp_dir / f"df.{fmt}"
    getattr(pd.DataFrame({name: ["s3"], "n": [1]}), f"to_{fmt}")(path, index=False)

    chain = getattr(dc, f"read_{fmt}")(path.as_uri(), session=test_session)
    ((c0_source, source, n),) = chain.to_list("c0_source", "source", "n")
    assert c0_source.read() == {name: "s3", "n": 1}
    assert (source, n) == ("s3", 1)


def test_read_csv_with_source_and_c0_source_columns_names_new_source_c1_source(
    tmp_dir, test_session
):
    path = tmp_dir / "df.csv"
    path.write_text("source,c0_source\na,b\n")

    chain = dc.read_csv(path.as_uri(), session=test_session)
    ((c1_source, source, c0_source),) = chain.to_list(
        "c1_source", "source", "c0_source"
    )
    assert c1_source.read() == {"source": "a", "c0_source": "b"}
    assert (source, c0_source) == ("a", "b")


def test_read_csv_with_source_column_into_column_keeps_its_name(tmp_dir, test_session):
    path = tmp_dir / "df.csv"
    path.write_text("source,n\ns3,1\n")

    chain = dc.read_csv(path.as_uri(), column="data", session=test_session)
    ((source, data_source),) = chain.to_list("source", "data.source")
    assert source.read() == {"source": "s3", "n": 1}
    assert data_source == "s3"


@pytest.mark.parametrize(
    "kwargs,signal",
    [
        ({"output": ["source", "n"]}, "source"),
        ({"output": {"source": str, "n": int}}, "source"),
        ({"column": "source"}, "source.a"),
    ],
)
def test_read_csv_with_output_named_source_names_new_source_c0_source(
    tmp_dir, test_session, kwargs, signal
):
    path = tmp_dir / "df.csv"
    path.write_text("a,n\ns3,1\n")

    chain = dc.read_csv(path.as_uri(), session=test_session, **kwargs)
    ((c0_source, value),) = chain.to_list("c0_source", signal)
    assert c0_source.read() == {"a": "s3", "n": 1}
    assert value == "s3"


def test_read_parquet_in_memory(tmp_dir):
    df = pd.DataFrame(DF_DATA)
    path = tmp_dir / "test.parquet"
    df.to_parquet(path)
    chain = dc.read_parquet(path.as_uri(), in_memory=True)
    df1 = chain.select("first_name", "age", "city").to_pandas()

    assert df_equal(df1, df)


def test_read_parquet_partitioned(tmp_dir, test_session):
    df = pd.DataFrame(DF_DATA)
    path = tmp_dir / "test.parquet"
    df.to_parquet(path, partition_cols=["first_name"])
    chain = dc.read_parquet(path.as_uri(), session=test_session)
    df1 = chain.select("first_name", "age", "city").to_pandas()
    df1 = df1.sort_values("first_name").reset_index(drop=True)
    assert df_equal(df1, df)


def test_to_parquet(tmp_dir, test_session):
    df = pd.DataFrame(DF_DATA)
    chain = dc.read_pandas(df, session=test_session)

    path = tmp_dir / "test.parquet"
    chain.to_parquet(path)

    assert path.is_file()
    pd.testing.assert_frame_equal(sort_df(pd.read_parquet(path)), sort_df(df))


def test_to_parquet_partitioned(tmp_dir, test_session):
    df = pd.DataFrame(DF_DATA)
    chain = dc.read_pandas(df, session=test_session)

    path = tmp_dir / "parquets"
    chain.to_parquet(path, partition_cols=["first_name"])

    assert set(path.iterdir()) == {
        path / f"first_name={name}" for name in df["first_name"]
    }
    df1 = pd.read_parquet(path)
    df1 = df1.reindex(columns=df.columns)
    df1["first_name"] = df1["first_name"].astype("str")
    df1 = df1.sort_values("first_name").reset_index(drop=True)
    pd.testing.assert_frame_equal(df1, df)


@pytest.mark.parametrize("chunk_size", (1000, 2))
@pytest.mark.parametrize("kwargs", ({}, {"compression": "gzip"}))
def test_to_read_parquet(tmp_dir, test_session, chunk_size, kwargs):
    df = pd.DataFrame(DF_DATA)
    dc_to = dc.read_pandas(df, session=test_session)

    path = tmp_dir / "test.parquet"
    dc_to.to_parquet(path, chunk_size=chunk_size, **kwargs)

    assert path.is_file()
    pd.testing.assert_frame_equal(sort_df(pd.read_parquet(path)), sort_df(df))

    dc_from = dc.read_parquet(path.as_uri(), session=test_session)
    df1 = dc_from.select("first_name", "age", "city").to_pandas()

    assert df_equal(df1, df)


@pytest.mark.parametrize("chunk_size", (1000, 2))
def test_to_read_parquet_partitioned(tmp_dir, test_session, chunk_size):
    df = pd.DataFrame(DF_DATA)
    dc_to = dc.read_pandas(df, session=test_session)

    path = tmp_dir / "parquets"
    dc_to.to_parquet(path, partition_cols=["first_name"], chunk_size=chunk_size)

    assert set(path.iterdir()) == {
        path / f"first_name={name}" for name in df["first_name"]
    }
    df1 = pd.read_parquet(path)
    df1 = df1.reindex(columns=df.columns)
    df1["first_name"] = df1["first_name"].astype("str")
    df1 = df1.sort_values("first_name").reset_index(drop=True)
    pd.testing.assert_frame_equal(df1, df)

    dc_from = dc.read_parquet(path.as_uri(), session=test_session)
    df1 = dc_from.select("first_name", "age", "city").to_pandas()
    df1 = df1.sort_values("first_name").reset_index(drop=True)
    assert df1.equals(df)


@pytest.mark.parametrize("chunk_size", (1000, 2))
def test_to_read_parquet_features(tmp_dir, test_session, chunk_size):
    dc_to = dc.read_values(f1=features, num=range(len(features)), session=test_session)

    path = tmp_dir / "test.parquet"
    dc_to.to_parquet(path, chunk_size=chunk_size)

    assert path.is_file()

    dc_from = dc.read_parquet(path.as_uri(), session=test_session)

    n = 0
    for sample in dc_from.order_by("f1.nnn", "f1.count").select("f1", "num").to_list():
        assert len(sample) == 2
        fr, num = sample

        assert isinstance(fr, MyFr)
        assert isinstance(num, int)
        assert num == n
        assert fr == features[n]

        n += 1

    assert n == len(features)


@pytest.mark.parametrize("chunk_size", (1000, 2))
def test_to_read_parquet_nested_features(tmp_dir, test_session, chunk_size):
    dc_to = dc.read_values(sign1=features_nested, session=test_session)

    path = tmp_dir / "test.parquet"
    dc_to.to_parquet(path, chunk_size=chunk_size)

    assert path.is_file()

    dc_from = dc.read_parquet(path.as_uri(), session=test_session)

    for n, sample in enumerate(
        dc_from.order_by("sign1.fr.nnn", "sign1.fr.count").select("sign1").to_list()
    ):
        assert len(sample) == 1
        nested = sample[0]

        assert isinstance(nested, MyNested)
        assert nested == features_nested[n]


@pytest.mark.parametrize("chunk_size", (1000, 2))
def test_to_read_parquet_two_top_level_features(tmp_dir, test_session, chunk_size):
    dc_to = dc.read_values(f1=features, nest1=features_nested, session=test_session)

    path = tmp_dir / "test.parquet"
    dc_to.to_parquet(path, chunk_size=chunk_size)

    assert path.is_file()

    dc_from = dc.read_parquet(path.as_uri(), session=test_session)

    for n, sample in enumerate(
        dc_from.order_by("f1.nnn", "f1.count").select("f1", "nest1").to_list()
    ):
        assert len(sample) == 2
        fr, nested = sample

        assert isinstance(fr, MyFr)
        assert fr == features[n]
        assert isinstance(nested, MyNested)
        assert nested == features_nested[n]


class Labeled(DataModel):
    name: str
    score: float | None = None
    tags: list[str] | None = None


class WithExtra(DataModel):
    model_config = ConfigDict(extra="allow")
    a__b: int


ROUND_TRIP_CASES = {
    "optional_int_none_in_the_first_chunk": ([None, None, None, 5], int | None),
    "list_of_dicts_with_a_key_after_the_first_chunk": (
        [[{"x": 1}], [{"x": 2}], [{"x": 1, "y": 2}]],
        None,
    ),
    "dicts_with_varying_keys": ([{"x": 1}, {"y": 2}, {"x": 3, "z": 4}], None),
    "dicts_empty_in_the_first_chunk": ([{}, {}, {"x": 1}], dict[str, int]),
    "untyped_dicts": ([{"a": [1, {"b": None}]}, {}, {"c": "d"}], dict),
    "optional_dicts": ([None, None, {"x": 1}], dict[str, int] | None),
    "dicts_with_int_keys": ([{1: 10}, {}, {2: 20, 3: 30}], dict[int, int]),
    "lists_of_floats": ([[1.5, -2.0], [], [3.25]], None),
    "big_ints": ([2**63 - 1, -(2**63), 0], None),
    "non_utf8_bytes": ([b"\xff\xfe\x00", b"", b"abc"], None),
    "strings_with_nul_and_unicode": (["a\x00b", "ü日本", ""], None),
    "naive_datetimes": (
        [
            dt.datetime(2020, 1, 1, 1, 2, 3, 456789),
            dt.datetime(1969, 12, 31, 23, 59, 59, 999999),
            dt.datetime(2021, 1, 1),
        ],
        None,
    ),
    "aware_datetimes": (
        [
            dt.datetime(2020, 1, 1, 1, 2, 3, 456789, tzinfo=dt.UTC),
            dt.datetime(
                2021, 6, 1, 12, 0, 0, 1, tzinfo=dt.timezone(dt.timedelta(hours=-7))
            ),
            dt.datetime(2021, 1, 1, tzinfo=dt.UTC),
        ],
        None,
    ),
    "lists_of_datetimes": (
        [[dt.datetime(2020, 1, 1, 1, 2, 3, 456789, tzinfo=dt.UTC)], [], []],
        list[dt.datetime],
    ),
    "optional_bools": ([True, None, False], None),
    "nested_lists": ([[[1, 2], []], [], [[3]]], None),
    "models_with_optional_fields": (
        [Labeled(name="a"), Labeled(name="b", score=0.5, tags=["x"]), Labeled(name="")],
        None,
    ),
    "lists_of_models": (
        [[Labeled(name="a")], [], [Labeled(name="b", score=1.0)]],
        None,
    ),
    "lists_of_models_with_extra_fields": (
        [[WithExtra(a__b=1, extra="e")], [], [WithExtra(a__b=2)]],  # type: ignore[call-arg]
        None,
    ),
    "files": (
        [File(source="s3://bucket", path="a/b.txt", size=3), File(path="c")] * 2,
        None,
    ),
    "optional_models_none_in_the_first_chunk": (
        [None, None, PointX(x=1)],
        PointX | None,
    ),
    "unions": ([PointX(x=1), Note(text="a"), 3], PointX | Note | int),
}


@pytest.mark.parametrize(
    "values,output", ROUND_TRIP_CASES.values(), ids=list(ROUND_TRIP_CASES)
)
@pytest.mark.parametrize("chunk_size", [1, 2, 1000])
def test_to_read_parquet_round_trips_values(
    tmp_dir, test_session, values, output, chunk_size
):
    chain = dc.read_values(
        id=range(len(values)),
        v=values,
        output={"id": int, "v": output} if output else None,
        session=test_session,
    )
    path = tmp_dir / "test.parquet"
    chain.to_parquet(path, chunk_size=chunk_size)

    read = dc.read_parquet(path.as_uri(), source=False, session=test_session)
    assert read.signals_schema.values["v"] == chain.signals_schema.values["v"]
    assert read.order_by("id").to_values("v") == chain.order_by("id").to_values("v")


def test_read_parquet_json_columns(tmp_dir, test_session):
    dc_path = tmp_dir / "dc.parquet"
    chain = dc.read_values(
        id=[1, 2],
        d=[{"x": 1}, {"y": 2}],
        m=[[Labeled(name="a")], []],
        j=["text", "more"],
        session=test_session,
    )
    chain.to_parquet(dc_path)
    read = dc.read_parquet(dc_path.as_uri(), session=test_session).select(
        "id", "d", "m", "source"
    )
    assert read.order_by("id").to_list("d", "m") == chain.order_by("id").to_list(
        "d", "m"
    )
    assert read.order_by("id").to_values("source")[0].read()["d"] == {"x": 1}

    other = tmp_dir / "other.parquet"
    pq.write_table(
        pa.table({"id": [3], "j": pa.array(['{"x":1}'], pa.json_())}),
        other,
    )
    assert dc.read_parquet(other.as_uri(), session=test_session).to_values("source")[
        0
    ].read() == {"id": 3, "j": '{"x":1}'}
    dc_j = tmp_dir / "dc_j.parquet"
    dc.read_values(id=[1], j=["text"], session=test_session).to_parquet(dc_j)
    mixed = dc.read_parquet(
        [dc_j.as_uri(), other.as_uri()], source=False, session=test_session
    )
    assert mixed.order_by("id").to_values("j") == ["text", '{"x":1}']

    pq.write_table(pq.read_table(dc_path).replace_schema_metadata(None), dc_path)
    stripped = dc.read_parquet(dc_path.as_uri(), source=False, session=test_session)
    assert stripped.signals_schema.values["d"] == str | None
    assert stripped.order_by("id").to_values("d") == ['{"x":1}', '{"y":2}']


def test_to_parquet_takes_column_types_from_the_signal_schema(tmp_dir, test_session):
    path = tmp_dir / "test.parquet"
    dc.read_values(
        n=[None],
        d=[{}],
        floats=[[]],
        t=[None],
        output={
            "n": int | None,
            "d": dict[str, int],
            "floats": list[float],
            "t": dt.datetime | None,
        },
        session=test_session,
    ).to_parquet(path)
    schema = pq.read_schema(path)
    assert (
        schema.field("n").type,
        schema.field("d").type,
        schema.field("floats").type,
        schema.field("t").type,
    ) == (
        pa.int64(),
        pa.json_(),
        pa.list_(pa.float64()),
        pa.timestamp("us", tz="UTC"),
    )


def test_to_read_parquet_empty_chain(tmp_dir, test_session):
    chain = dc.read_values(n=[1], d=[{"x": 1}], session=test_session).filter(C("n") > 1)
    path = tmp_dir / "new" / "dir" / "test.parquet"
    chain.to_parquet(path)

    assert pq.read_schema(path).names == ["n", "d"]
    read = dc.read_parquet(path.as_uri(), source=False, session=test_session)
    assert read.signals_schema.values["n"] is int
    assert read.to_list() == []


def _write_with_inferred_types(path, signal_schema, columns):
    table = pa.Table.from_pydict(columns)
    text = json.dumps(signal_schema.serialize())
    table = table.replace_schema_metadata(
        {DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY: text.encode()}
    )
    pq.write_table(table, path)


def _write_parquet_with_inferred_types(chain, path):
    names, chunks = chain.to_columnar_data_with_names(include_sentinels=True)
    columns = dict(zip(names, next(chunks), strict=True))
    _write_with_inferred_types(path, chain._effective_signals_schema, columns)


def test_read_parquet_with_column_types_inferred_from_values(tmp_dir, test_session):
    chain = dc.read_values(
        id=[1, 2],
        f=[1.5, float("inf")],
        s=["a\x00b", "ü"],
        b=[b"\xff", b""],
        t=[dt.datetime(2020, 1, 1, 1, 2, 3, 456789, tzinfo=dt.UTC)] * 2,
        ok=[True, None],
        floats=[[1.5], []],
        nested=[[[1]], [[2, 3]]],
        d=[{"x": 1}, {"x": 2}],
        dicts=[[{"x": 1}], [{"x": 2}]],
        m=[Labeled(name="a"), Labeled(name="b", score=1.0, tags=["t"])],
        models=[[Labeled(name="a")], [Labeled(name="b", tags=[])]],
        session=test_session,
    )
    path = tmp_dir / "test.parquet"
    _write_parquet_with_inferred_types(chain, path)
    assert pa.types.is_struct(pq.read_schema(path).field("d").type)

    read = dc.read_parquet(path.as_uri(), source=False, session=test_session)
    assert read.order_by("id").to_list() == chain.order_by("id").to_list()


@pytest.mark.parametrize("inferred", [False, True])
def test_read_parquet_keeps_declared_types_of_columns_without_nulls(
    tmp_dir, test_session, inferred
):
    chain = dc.read_values(
        id=[1, 2],
        f=[float("nan"), float("inf")],
        s=["a", ""],
        d=[{"x": 1}, {"x": 2}],
        floats=[[1.5], []],
        u=[PointX(x=1), 2],
        output={
            "id": int,
            "f": float,
            "s": str,
            "d": dict[str, int],
            "floats": list[float],
            "u": PointX | int,
        },
        session=test_session,
    )
    path = tmp_dir / "test.parquet"
    if inferred:
        _write_parquet_with_inferred_types(chain, path)
    else:
        chain.to_parquet(path, chunk_size=1)

    read = dc.read_parquet(path.as_uri(), source=False, session=test_session)
    types = read.signals_schema.values
    assert {n: types[n] for n in ["id", "f", "s", "d", "floats", "u"]} == {
        "id": int,
        "f": float,
        "s": str,
        "d": dict[str, int],
        "floats": list[float] | None if inferred else list[float],
        "u": PointX | int,
    }
    nan, rest = read.order_by("id").to_values("f")
    assert math.isnan(nan) and rest == float("inf")
    assert read.order_by("id").to_values("floats") == [[1.5], []]


@pytest.mark.parametrize("inferred", [False, True])
def test_read_parquet_reads_a_column_with_nulls_by_format_version(
    tmp_dir, test_session, inferred
):
    signal_schema = SignalSchema({"id": int, "v": int, "w": int, "p": PointX})
    path = tmp_dir / "test.parquet"
    if inferred:
        _write_with_inferred_types(
            path,
            signal_schema,
            {"id": [1, 2], "v": [1, 2], "w": [None, None], "p.x": [1, 2]},
        )
    else:
        write_parquet(
            File.at(path, session=test_session),
            signal_schema,
            [[[1], [1], [None], [1]], [[2], [2], [None], [2]]],
        )
    assert pq.read_schema(path).metadata.get(b"DataChain format version") == (
        None if inferred else b"2"
    )

    read = dc.read_parquet(path.as_uri(), source=False, session=test_session)
    assert read.signals_schema.values["w"] == int | None
    assert read.signals_schema.values["v"] is int
    assert read.order_by("id").to_values("w") == [None, None]
    assert read.order_by("id").select("id", "p.x").to_values("p.x") == [1, 2]


def test_to_parquet_marks_a_signal_with_nulls_optional(tmp_dir, test_session):
    path = tmp_dir / "test.parquet"
    collected: list[pq.FileMetaData] = []
    write_parquet(
        File.at(path, session=test_session),
        SignalSchema({"id": int, "w": int, "li": list[int]}),
        [[[1], [None], [None]], [[2], [2], [[]]]],
        metadata_collector=collected,
    )

    (footer,) = collected
    for raw in (pq.read_schema(path).metadata, footer.metadata):
        stored = SignalSchema.deserialize(
            json.loads(raw[DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY])
        ).values
        assert stored == {"id": int, "w": int | None, "li": list[int] | None}


@pytest.mark.parametrize(("typ", "value"), [(int, 1.75), (bool, 0.5)])
def test_to_parquet_rejects_a_value_its_type_can_not_hold(
    tmp_dir, test_session, typ, value
):
    path = tmp_dir / "test.parquet"
    dc.read_values(w=[1], session=test_session).to_parquet(path)
    stored = path.read_bytes()

    with pytest.raises((pa.ArrowInvalid, pa.ArrowTypeError)):
        write_parquet(
            File.at(path, session=test_session), SignalSchema({"w": typ}), [[[value]]]
        )
    assert path.read_bytes() == stored


class Kind(enum.Enum):
    A = 1


def test_to_parquet_writes_signals_of_other_types_as_json(tmp_dir, test_session):
    chain = dc.read_values(id=[1, 2], session=test_session).mutate(
        k=sqlalchemy.cast(sqlalchemy.literal(1), sqlalchemy.Enum(Kind))
    )
    path = tmp_dir / "test.parquet"
    chain.to_parquet(path)

    assert pq.read_schema(path).field("k").type == pa.json_()
    stored = pq.read_table(path).column("k").to_pylist()
    assert [type(json.loads(v)) for v in stored] == [str, str]


def test_to_parquet_partitioned_marks_each_part_by_its_own_nulls(tmp_dir, test_session):
    path = tmp_dir / "parts"
    write_parquet(
        File.at(path, session=test_session),
        SignalSchema({"p": str, "w": int}),
        [[["a", "b"], [None, 2]]],
        partition_cols=["p"],
    )

    stored = {
        part.parent.name: json.loads(
            pq.read_schema(part).metadata[DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY]
        )["w"]
        for part in path.glob("*/*.parquet")
    }
    assert stored == {"p=a": "Optional[int]", "p=b": "int"}


@pytest.mark.parametrize("chunk_size", [1, 1000])
def test_to_parquet_keeps_the_existing_file_when_the_chain_fails(
    tmp_dir, test_session, chunk_size
):
    path = tmp_dir / "test.parquet"
    chain = dc.read_values(v=[1, 2], session=test_session)
    chain.to_parquet(path)
    stored = path.read_bytes()

    def fail_on_two(v: int) -> int:
        if v == 2:
            raise RuntimeError("failed")
        return v

    with pytest.raises(RuntimeError, match="failed"):
        chain.map(w=fail_on_two).to_parquet(path, chunk_size=chunk_size)
    assert path.read_bytes() == stored
    assert not list(tmp_dir.glob("tmp*"))


def test_read_parquet_with_dicts_stored_as_structs_and_as_json(tmp_dir, test_session):
    path = tmp_dir / "parts"
    path.mkdir()
    old = dc.read_values(id=[1], v=[{"x": 1}], session=test_session)
    _write_parquet_with_inferred_types(old, path / "1.parquet")
    dc.read_values(id=[2], v=[{"y": 2}], session=test_session).to_parquet(
        path / "2.parquet"
    )

    read = dc.read_parquet(path.as_uri(), source=False, session=test_session)
    assert read.order_by("id").to_values("v") == [{"x": 1}, {"y": 2}]


@skip_if_not_sqlite
def test_parallel_in_memory():
    prefix = "t & "
    vals = ["a", "b", "c", "d", "e", "f", "g", "h", "i"]

    with pytest.raises(RuntimeError):
        (
            dc.read_values(key=vals, in_memory=True)
            .settings(parallel=True)
            .map(res=lambda key: prefix + key)
        ).to_values("res")


def test_exec(test_session, monkeypatch):
    monkeypatch.delenv("DATACHAIN_DISTRIBUTED", raising=False)

    names = ("f1.jpg", "f1.json", "f1.txt", "f2.jpg", "f2.json")
    all_names = set()

    chain = (
        dc.read_values(name=names, session=test_session)
        .map(nop=lambda name: all_names.add(name))  # noqa: PLW0108
        .exec()
    )
    assert isinstance(chain, dc.DataChain)
    assert all_names == set(names)


def test_extend_features(test_session):
    chain = dc.read_values(f1=features, num=range(len(features)), session=test_session)

    res = chain._extend_to_data_model("sum", "num")
    assert res == sum(range(len(features)))


def test_from_features_column(test_session):
    fib = [1, 1, 2, 3, 5, 8]
    values = ["odd" if num % 2 else "even" for num in fib]

    chain = dc.read_values(fib=fib, odds=values, column="custom", session=test_session)
    assert "custom.fib" in chain.to_pandas(flatten=True).columns


@pytest.mark.parametrize(
    "value", [1, MyFr(nnn="n1", count=3), File(source="s3://bucket", path="a.txt")]
)
def test_read_values_one_signal_into_column(test_session, value):
    chain = dc.read_values(v=[value], column="row", session=test_session)

    assert chain.to_values("row.v") == [value]


def test_read_values_model_and_scalar_into_column(test_session):
    fr = MyFr(nnn="n1", count=3)

    chain = dc.read_values(fr=[fr], n=[1], column="row", session=test_session)

    assert chain.to_list("row.fr", "row.n") == [(fr, 1)]


def test_read_values_dicts_into_column_kept_as_given(test_session):
    dicts = [{}, {"a": 1, "b": None}]

    chain = dc.read_values(d=dicts, n=[1, 2], column="row", session=test_session)

    assert chain.order_by("row.n").to_values("row.d") == dicts


@pytest.mark.parametrize("name", ["cls", "model_extra", "model_fields_set"])
def test_read_values_signals_named_like_model_attributes_into_column(
    test_session, name
):
    chain = dc.read_values(**{name: [1], "n": [2]}, column="row", session=test_session)

    assert chain.to_list(f"row.{name}", "row.n") == [(1, 2)]


@pytest.mark.parametrize(
    "typ,value",
    [
        (int | str, 1),
        (int | str, "a"),
        (int | str | None, "a"),
        (int | str | None, None),
    ],
)
def test_read_values_union_into_column_read_back_after_save(test_session, typ, value):
    chain = dc.read_values(
        u=[value], output={"u": typ}, column="row", session=test_session
    )
    chain.save("unions")

    assert chain.to_values("row.u") == [value]
    assert dc.read_dataset("unions", session=test_session).to_values("row.u") == [value]


@pytest.mark.parametrize(
    "typ,values", [(int | str, [1, "a"]), (int | str | None, [1, "a", None])]
)
def test_read_values_union_and_scalar_into_column_read_back_after_save(
    test_session, typ, values
):
    n = list(range(len(values)))
    chain = dc.read_values(
        u=values, n=n, output={"u": typ, "n": int}, column="row", session=test_session
    )
    chain.save("unions")

    assert chain.order_by("row.n").to_values("row.u") == values
    saved = dc.read_dataset("unions", session=test_session)
    assert saved.order_by("row.n").to_values("row.u") == values


def test_parse_tabular_column(tmp_dir, test_session):
    df = pd.DataFrame(DF_DATA)
    path = tmp_dir / "test.parquet"
    df.to_parquet(path)
    chain = dc.read_storage(path.as_uri(), session=test_session).parse_tabular(
        column="tbl"
    )
    assert "tbl.first_name" in chain.to_pandas(flatten=True).columns


def test_sys_feature(test_session, monkeypatch):
    monkeypatch.delenv("DATACHAIN_DISTRIBUTED", raising=False)

    ds = dc.read_values(t1=features, session=test_session).order_by(
        "t1.nnn", "t1.count"
    )
    ds_sys = ds.settings(sys=True)
    assert not ds._sys
    assert ds_sys._sys

    args = []
    ds_sys.map(res=lambda sys, t1: args.append((sys, t1))).save("ds_sys")

    sys_cls = Sys.model_construct
    assert args == [
        (sys_cls(id=1, rand=ANY), MyFr(nnn="n1", count=1)),
        (sys_cls(id=2, rand=ANY), MyFr(nnn="n1", count=3)),
        (sys_cls(id=3, rand=ANY), MyFr(nnn="n2", count=5)),
    ]
    assert "sys" not in test_session.catalog.get_dataset("ds_sys").feature_schema

    ds_no_sys = ds_sys.settings(sys=False)
    assert not ds_no_sys._sys

    args = []
    ds_no_sys.map(res=lambda t1: args.append(t1)).save("ds_no_sys")  # noqa: PLW0108
    assert args == [
        MyFr(nnn="n1", count=1),
        MyFr(nnn="n1", count=3),
        MyFr(nnn="n2", count=5),
    ]
    assert "sys" not in test_session.catalog.get_dataset("ds_no_sys").feature_schema


def test_to_pandas_multi_level(test_session):
    df = dc.read_values(t1=features, session=test_session).to_pandas()

    assert "t1" in df.columns
    assert "nnn" in df["t1"].columns
    assert "count" in df["t1"].columns
    assert sort_df(df)["t1"]["count"].tolist() == [1, 3, 5]


def test_to_pandas_multi_level_flatten(test_session):
    df = dc.read_values(t1=features, session=test_session).to_pandas(flatten=True)

    assert "t1.nnn" in df.columns
    assert "t1.count" in df.columns
    assert len(df.columns) == 2
    assert sort_df(df)["t1.count"].tolist() == [1, 3, 5]


def test_to_pandas_empty(test_session):
    df = (
        dc.read_values(t1=[1, 2, 3], session=test_session)
        .limit(0)
        .to_pandas(flatten=True)
    )

    assert df.empty
    assert "t1" in df.columns
    assert df["t1"].tolist() == []

    df = (
        dc.read_values(my_n=features_nested, session=test_session)
        .limit(0)
        .to_pandas(flatten=False)
    )

    assert df.empty
    assert df["my_n"].empty
    assert list(df.columns) == [
        ("my_n", "label", ""),
        ("my_n", "fr", "nnn"),
        ("my_n", "fr", "count"),
    ]

    df = (
        dc.read_values(my_n=features_nested, session=test_session)
        .limit(0)
        .to_pandas(flatten=True)
    )

    assert df.empty
    assert df["my_n.fr.nnn"].tolist() == []
    assert list(df.columns) == ["my_n.label", "my_n.fr.nnn", "my_n.fr.count"]


def test_mutate(test_session):
    chain = (
        dc.read_values(t1=features, session=test_session)
        .order_by("t1.nnn", "t1.count")
        .mutate(circle=2 * 3.14 * Column("t1.count"), place="pref_" + Column("t1.nnn"))
    )

    assert chain.signals_schema.values["circle"] is float
    assert chain.signals_schema.values["place"] is str

    expected = [fr.count * 2 * 3.14 for fr in features]
    np.testing.assert_allclose(chain.to_values("circle"), expected)


@pytest.mark.parametrize("with_function", [True, False])
def test_order_by_with_nested_columns(test_session, with_function):
    names = ["a.txt", "c.txt", "d.txt", "a.txt", "b.txt"]

    chain = dc.read_values(
        file=[File(path=name) for name in names], session=test_session
    )
    if with_function:
        from datachain.sql.functions.random import rand

        chain = chain.order_by("file.path", rand())
    else:
        chain = chain.order_by("file.path")

    assert chain.to_values("file.path") == [
        "a.txt",
        "a.txt",
        "b.txt",
        "c.txt",
        "d.txt",
    ]


def test_order_by_with_column_expression(test_session):
    chain = dc.read_values(id=[2, 1, 3], session=test_session).order_by(
        dc.C("id"), descending=True
    )

    assert chain.to_values("id") == [3, 2, 1]


def test_order_by_with_multi_column_expression(test_session):
    chain = dc.read_values(
        row_id=[1, 2, 3],
        a=[10, 1, 5],
        b=[1, 20, 2],
        session=test_session,
    ).order_by(dc.C("a") + dc.C("b"), descending=True)

    assert chain.to_values("row_id") == [2, 1, 3]


def test_order_by_with_multiple_expression_keys_descending(test_session):
    chain = dc.read_values(
        row_id=[1, 2, 3, 4],
        a=[1, 1, 1, 2],
        b=[1, 1, 2, 0],
        c=[1, 3, 0, 2],
        session=test_session,
    ).order_by(dc.C("a") + dc.C("b"), dc.C("c") * 2, descending=True)

    assert chain.to_values("row_id") == [3, 2, 4, 1]


def test_order_by_with_labeled_expression(test_session):
    chain = dc.read_values(
        row_id=[1, 2, 3],
        a=[10, 1, 5],
        b=[1, 20, 2],
        session=test_session,
    ).order_by((dc.C("a") + dc.C("b")).label("ab_total"), descending=True)

    assert chain.to_values("row_id") == [2, 1, 3]


def test_order_by_with_func_and_column_expression(test_session):
    files = [
        File(source="s3://bucket", path="a.txt", size=5),
        File(source="s3://bucket", path="ccc.txt", size=4),
        File(source="s3://bucket", path="bb.txt", size=6),
    ]

    chain = dc.read_values(file=files, session=test_session).order_by(
        func.string.length(dc.C("file.path")) + dc.C("file.size")
    )

    assert chain.to_values("file.path") == ["a.txt", "ccc.txt", "bb.txt"]


def test_order_by_to_list(test_session):
    numbers = [6, 2, 3, 1, 5, 7, 4]
    letters = ["u", "y", "x", "z", "v", "t", "w"]

    chain = dc.read_values(number=numbers, letter=letters, session=test_session)
    assert chain.order_by("number").to_list() == [
        (1, "z"),
        (2, "y"),
        (3, "x"),
        (4, "w"),
        (5, "v"),
        (6, "u"),
        (7, "t"),
    ]

    assert chain.order_by("letter").to_list() == [
        (7, "t"),
        (6, "u"),
        (5, "v"),
        (4, "w"),
        (3, "x"),
        (2, "y"),
        (1, "z"),
    ]


@pytest.mark.parametrize("with_function", [True, False])
def test_order_by_descending(test_session, with_function):
    names = ["a.txt", "c.txt", "d.txt", "a.txt", "b.txt"]

    chain = dc.read_values(
        file=[File(path=name) for name in names], session=test_session
    )
    if with_function:
        from datachain.sql.functions.random import rand

        chain = chain.order_by("file.path", rand(), descending=True)
    else:
        chain = chain.order_by("file.path", descending=True)

    assert chain.to_values("file.path") == [
        "d.txt",
        "c.txt",
        "b.txt",
        "a.txt",
        "a.txt",
    ]


def test_union(test_session):
    chain1 = dc.read_values(value=[1, 2], session=test_session)
    chain2 = dc.read_values(value=[3, 4], session=test_session)
    chain3 = chain1 | chain2
    assert chain3.count() == 4
    assert chain3.order_by("value").to_values("value") == [1, 2, 3, 4]


def test_union_different_columns(test_session):
    chain1 = dc.read_values(value=[1, 2], name=["chain", "more"], session=test_session)
    chain2 = dc.read_values(value=[3, 4], session=test_session)
    chain3 = dc.read_values(other=["a", "different", "thing"], session=test_session)
    with pytest.raises(
        ValueError, match=r"Cannot perform union. name only present in left"
    ):
        chain1.union(chain2).show()
    with pytest.raises(
        ValueError, match=r"Cannot perform union. name only present in right"
    ):
        chain2.union(chain1).show()
    with pytest.raises(
        ValueError,
        match=r"Cannot perform union. "
        r"other only present in left. "
        r"name, value only present in right",
    ):
        chain3.union(chain1).show()


def test_union_different_column_order(test_session):
    chain1 = dc.read_values(value=[1, 2], name=["chain", "more"], session=test_session)
    chain2 = dc.read_values(
        name=["different", "order"], value=[9, 10], session=test_session
    )
    assert chain1.union(chain2).order_by("value").to_list() == [
        (1, "chain"),
        (2, "more"),
        (9, "different"),
        (10, "order"),
    ]


def test_column_math(test_session):
    fib = [1, 1, 2, 3, 5, 8]
    chain = dc.read_values(num=fib, session=test_session).order_by("num")

    ch = chain.mutate(add2=chain.column("num") + 2)
    assert ch.to_values("add2") == [x + 2 for x in fib]

    ch2 = ch.mutate(x=1 - ch.column("add2"))
    assert ch2.to_values("x") == [1 - (x + 2.0) for x in fib]


@skip_if_not_sqlite
def test_column_math_division(test_session):
    fib = [1, 1, 2, 3, 5, 8]
    chain = dc.read_values(num=fib, session=test_session)

    ch = chain.mutate(div2=chain.column("num") / 2.0)
    assert ch.to_values("div2") == [x / 2.0 for x in fib]


def test_read_values_array_of_floats(test_session):
    embeddings = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
    chain = dc.read_values(emd=embeddings, session=test_session)

    expected_embeddings = {tuple(emb) for emb in embeddings}
    actual_embeddings = {tuple(emb) for emb in chain.to_values("emd")}
    assert actual_embeddings == expected_embeddings


def test_custom_model_with_nested_lists(test_session):
    class Trace(BaseModel):
        x: float
        y: float

    class Nested(BaseModel):
        values: list[list[float]]
        traces_single: list[Trace]
        traces_double: list[list[Trace]]

    DataModel.register(Nested)

    ds = dc.read_values(
        nested=[
            Nested(
                values=[[0.5, 0.5], [0.5, 0.5]],
                traces_single=[{"x": 0.5, "y": 0.5}, {"x": 0.5, "y": 0.5}],
                traces_double=[[{"x": 0.5, "y": 0.5}], [{"x": 0.5, "y": 0.5}]],
            )
        ],
        nums=[1],
        session=test_session,
    )

    assert ds.to_values("nested") == [
        Nested(
            values=[[0.5, 0.5], [0.5, 0.5]],
            traces_single=[{"x": 0.5, "y": 0.5}, {"x": 0.5, "y": 0.5}],
            traces_double=[[{"x": 0.5, "y": 0.5}], [{"x": 0.5, "y": 0.5}]],
        )
    ]


def test_min_limit(test_session):
    chain = dc.read_values(a=[1, 2, 3, 4, 5], session=test_session)
    assert chain.count() == 5
    assert chain.limit(4).count() == 4
    assert chain.count() == 5
    assert chain.limit(1).count() == 1
    assert chain.count() == 5
    assert chain.limit(2).limit(3).count() == 2
    assert chain.count() == 5
    assert chain.limit(3).limit(2).count() == 2
    assert chain.count() == 5


def test_show_limit(test_session):
    chain = dc.read_values(a=[1, 2, 3, 4, 5], session=test_session)
    assert chain.count() == 5
    assert chain.limit(4).count() == 4
    chain.show(1)
    assert chain.count() == 5
    assert chain.limit(1).count() == 1
    chain.show(1)
    assert chain.count() == 5
    assert chain.limit(2).limit(3).count() == 2
    chain.show(1)
    assert chain.count() == 5
    assert chain.limit(3).limit(2).count() == 2
    chain.show(1)
    assert chain.count() == 5


def test_gen_limit(test_session):
    def func(key, val) -> Iterator[tuple[File, str]]:
        for i in range(val):
            yield File(path=""), f"{key}_{i}"

    keys = ["a", "b", "c", "d"]
    values = [3, 3, 3, 3]

    ds = dc.read_values(key=keys, val=values, session=test_session)

    assert ds.count() == 4
    assert ds.gen(res=func).count() == 12
    assert ds.limit(2).gen(res=func).count() == 6
    assert ds.limit(2).gen(res=func).limit(1).count() == 1
    assert ds.limit(3).gen(res=func).limit(2).count() == 2
    assert ds.limit(2).gen(res=func).limit(3).count() == 3
    assert ds.limit(3).gen(res=func).limit(10).count() == 9


def test_gen_returns_none(test_session):
    def gen_none(val: int) -> Iterator[str]:
        return None  # type: ignore[return-value]

    chain = dc.read_values(val=[1, 2, 3], session=test_session).gen(
        out=gen_none, output=str
    )
    assert chain.to_list("out") == []


def test_gen_some_inputs_return_none(test_session):
    def gen_mixed(val: int) -> Iterator[int]:
        if val % 2 == 0:
            yield val * 10
        else:
            return

    chain = dc.read_values(val=[1, 2, 3, 4], session=test_session).gen(
        out=gen_mixed, output=int
    )
    assert sorted(chain.to_values("out")) == [20, 40]


def test_agg_returns_none(test_session):
    def agg_none(val: list[int]) -> Iterator[int]:
        return None  # type: ignore[return-value]

    chain = dc.read_values(val=[1, 2, 3], session=test_session).agg(
        out=agg_none, partition_by="val", output=int
    )
    assert chain.to_list("out") == []


def test_gen_filter(test_session):
    def func(key, val) -> Iterator[tuple[File, str]]:
        for i in range(val):
            yield File(path=""), f"{key}_{i}"

    keys = ["a", "b", "c", "d"]
    values = [3, 3, 3, 3]

    ds = dc.read_values(key=keys, val=values, session=test_session)

    assert ds.count() == 4
    assert ds.gen(res=func).count() == 12
    assert ds.gen(res=func).filter(C("res_1").glob("a_*")).count() == 3


def test_rename_non_object_column_name_with_mutate(test_session):
    ds = dc.read_values(ids=[1, 2, 3], session=test_session)
    ds = ds.mutate(my_ids=Column("ids"))

    assert ds.schema == {"my_ids": int}
    assert ds.order_by("my_ids").to_values("my_ids") == [1, 2, 3]

    assert ds.signals_schema.values.get("my_ids") is int
    assert "ids" not in ds.signals_schema.values
    assert ds.order_by("my_ids").to_values("my_ids") == [1, 2, 3]


def test_rename_object_column_name_with_mutate(test_session):
    names = ["a", "b", "c"]
    sizes = [1, 2, 3]
    files = [
        File(path=name, size=size) for name, size in zip(names, sizes, strict=False)
    ]

    ds = dc.read_values(file=files, ids=[1, 2, 3], session=test_session)
    ds = ds.mutate(fname=Column("file.path"))

    assert ds.order_by("fname").to_values("fname") == ["a", "b", "c"]
    assert ds.schema == {"file": File, "ids": int, "fname": str}

    # check that persist after saving
    ds.save("mutated")

    ds = dc.read_dataset(name="mutated", session=test_session)
    assert ds.signals_schema.values.get("file") is File
    assert ds.signals_schema.values.get("ids") is int
    assert ds.signals_schema.values.get("fname") is str
    assert ds.order_by("fname").to_values("fname") == ["a", "b", "c"]


def test_count_basic(test_session):
    """Test basic count functionality with different data types."""
    # Test with simple values
    chain = dc.read_values(numbers=[1, 2, 3, 4, 5], session=test_session)
    assert chain.count() == 5

    # Test with strings
    chain = dc.read_values(names=["Alice", "Bob", "Charlie"], session=test_session)
    assert chain.count() == 3

    # Test with empty chain
    chain = dc.read_values(numbers=[], session=test_session)
    assert chain.count() == 0

    # Test with single item
    chain = dc.read_values(numbers=[42], session=test_session)
    assert chain.count() == 1


def test_count_with_complex_objects(test_session):
    """Test count with complex objects like File and custom models."""
    files = [File(path=f"file_{i}.txt", size=i * 100) for i in range(3)]
    chain = dc.read_values(files=files, session=test_session)
    assert chain.count() == 3

    # Test with nested objects
    chain = dc.read_values(features=features_nested, session=test_session)
    assert chain.count() == 3


def test_count_after_operations(test_session):
    """Test count after various chain operations."""
    chain = dc.read_values(numbers=[1, 2, 3, 4, 5], session=test_session)
    assert chain.count() == 5

    # Test after limit
    limited_chain = chain.limit(3)
    assert limited_chain.count() == 3
    assert chain.count() == 5  # Original chain unchanged

    # Test after filter
    filtered_chain = chain.filter(C("numbers") > 3)
    assert filtered_chain.count() == 2
    assert chain.count() == 5  # Original chain unchanged

    # Test after select
    selected_chain = chain.select("numbers")
    assert selected_chain.count() == 5
    assert chain.count() == 5  # Original chain unchanged

    # Test after map
    mapped_chain = chain.map(doubled=lambda numbers: numbers * 2, output=int)
    assert mapped_chain.count() == 5
    assert chain.count() == 5  # Original chain unchanged


def test_count_with_generation(test_session):
    """Test count with generation operations."""

    def generate_items(keys, counts) -> Iterator[tuple[File, str]]:
        for i in range(counts):
            yield File(path=f"{keys}_{i}.txt"), f"item_{i}"

    chain = dc.read_values(keys=["a", "b"], counts=[2, 3], session=test_session)
    assert chain.count() == 2

    # Test after gen operation
    generated_chain = chain.gen(generate_items, output={"file": File, "item": str})
    assert generated_chain.count() == 5  # 2 + 3 = 5 total generated items
    assert chain.count() == 2  # Original chain unchanged


def test_count_with_aggregation(test_session):
    """Test count with aggregation operations."""
    chain = dc.read_values(
        category=["A", "A", "B", "B", "C"], value=[1, 2, 3, 4, 5], session=test_session
    )
    assert chain.count() == 5

    # Test after group_by
    grouped_chain = chain.group_by(total=dc.func.sum("value"), partition_by="category")
    assert grouped_chain.count() == 3  # 3 categories: A, B, C
    assert chain.count() == 5  # Original chain unchanged


def test_count_with_union(test_session):
    """Test count with union operations."""
    chain1 = dc.read_values(numbers=[1, 2, 3], session=test_session)
    chain2 = dc.read_values(numbers=[4, 5], session=test_session)

    assert chain1.count() == 3
    assert chain2.count() == 2

    union_chain = chain1.union(chain2)
    assert union_chain.count() == 5
    # Original chains should remain unchanged
    assert chain1.count() == 3
    assert chain2.count() == 2


def test_count_with_subtract(test_session):
    """Test count with subtract operations."""
    chain1 = dc.read_values(numbers=[1, 2, 3, 4, 5], session=test_session)
    chain2 = dc.read_values(numbers=[2, 4], session=test_session)

    assert chain1.count() == 5
    assert chain2.count() == 2

    subtracted_chain = chain1.subtract(chain2, on="numbers")
    assert subtracted_chain.count() == 3  # 1, 3, 5 remain
    # Original chains should remain unchanged
    assert chain1.count() == 5
    assert chain2.count() == 2


def test_count_persistence(test_session):
    """Test that count persists correctly after operations."""
    chain = dc.read_values(numbers=[1, 2, 3, 4, 5], session=test_session)
    assert chain.count() == 5

    # Apply various operations
    chain1 = chain.limit(3).map(doubled=lambda numbers: numbers * 2, output=int)
    assert chain1.count() == 3

    # Test that count is consistent
    assert chain1.count() == 3
    assert chain1.count() == 3  # Should be idempotent
    assert chain.count() == 5  # Original chain unchanged


def test_count_with_empty_results(test_session):
    """Test count with operations that result in empty chains."""
    chain = dc.read_values(numbers=[1, 2, 3, 4, 5], session=test_session)

    # Filter to empty result
    empty_chain = chain.filter(C("numbers") > 10)
    assert empty_chain.count() == 0

    assert chain.limit(0).count() == 0
    assert empty_chain.limit(0).count() == 0
    assert chain.count() == 5


def test_count_in_memory(test_session):
    """Test count functionality with in-memory database."""
    chain = dc.read_values(numbers=[1, 2, 3, 4, 5], in_memory=True)
    assert chain.count() == 5

    # Test with operations
    limited_chain = chain.limit(3)
    assert limited_chain.count() == 3
    assert chain.count() == 5  # Original chain unchanged

    filtered_chain = chain.filter(C("numbers") > 3)
    assert filtered_chain.count() == 2
    assert chain.count() == 5  # Original chain unchanged


def test_distinct_basic(test_session):
    """Test basic distinct functionality with simple data types."""
    # Test with simple values - no duplicates
    chain = dc.read_values(numbers=[1, 2, 3, 4, 5], session=test_session)
    distinct_chain = chain.distinct("numbers")
    assert distinct_chain.count() == 5
    assert sorted(distinct_chain.to_values("numbers")) == [1, 2, 3, 4, 5]

    # Test with duplicates
    chain = dc.read_values(numbers=[1, 2, 2, 3, 3, 3, 4], session=test_session)
    distinct_chain = chain.distinct(C("numbers"))
    assert distinct_chain.count() == 4
    assert sorted(distinct_chain.to_values("numbers")) == [1, 2, 3, 4]

    distinct_named = chain.distinct(doubled=C("numbers") * 2)
    assert distinct_named.count() == 4
    assert sorted(distinct_named.to_values("doubled")) == [2, 4, 6, 8]

    # Test with strings
    chain = dc.read_values(
        names=["Alice", "Bob", "Alice", "Charlie", "Bob"], session=test_session
    )
    distinct_chain = chain.distinct("names")
    assert distinct_chain.count() == 3
    assert sorted(distinct_chain.to_values("names")) == ["Alice", "Bob", "Charlie"]


def test_distinct_multiple_columns(test_session):
    chain = dc.read_values(
        category=["A", "A", "B", "B", "C"], value=[1, 2, 1, 2, 2], session=test_session
    )

    # Test distinct on single column
    distinct_category = chain.distinct("category")
    assert distinct_category.count() == 3
    assert sorted(distinct_category.to_values("category")) == ["A", "B", "C"]
    distinct_value = chain.distinct("value")
    assert distinct_value.count() == 2
    assert sorted(distinct_value.to_values("value")) == [1, 2]

    # Test distinct on multiple columns
    distinct_both = chain.distinct("category", "value")
    assert distinct_both.count() == 5  # All combinations are unique
    assert sorted(distinct_both.to_list("category", "value")) == [
        ("A", 1),
        ("A", 2),
        ("B", 1),
        ("B", 2),
        ("C", 2),
    ]


def test_distinct_with_complex_objects(test_session):
    """Test distinct with complex objects like File and custom models."""
    files = [
        File(path="file1.txt", size=100),
        File(path="file2.txt", size=200),
        File(path="file1.txt", size=100),  # Duplicate
        File(path="file3.txt", size=300),
    ]

    chain = dc.read_values(files=files, session=test_session)
    distinct_chain = chain.distinct("files")
    assert distinct_chain.count() == 3  # Removes duplicate file1.txt

    # Test with nested objects
    chain = dc.read_values(features=features_nested, session=test_session)
    distinct_chain = chain.distinct("features")
    assert distinct_chain.count() == 3  # All features are unique


def test_distinct_with_nested_fields(test_session):
    """Test distinct with nested field references."""
    files = [
        File(path="dir1/file1.txt", size=100),
        File(path="dir1/file2.txt", size=200),
        File(path="dir2/file1.txt", size=100),
        File(path="dir1/file1.txt", size=150),  # Different size, same path
    ]

    chain = dc.read_values(files=files, session=test_session)

    # Test distinct on nested field
    distinct_path = chain.distinct("files.path")
    assert distinct_path.count() == 3  # 3 unique paths
    assert sorted(distinct_path.to_values("files.path")) == [
        "dir1/file1.txt",
        "dir1/file2.txt",
        "dir2/file1.txt",
    ]

    # Test distinct on multiple nested fields
    distinct_path_size = chain.distinct("files.path", "files.size")
    assert distinct_path_size.count() == 4  # All combinations are unique


def test_distinct_after_operations(test_session):
    """Test distinct after various chain operations."""
    chain = dc.read_values(
        numbers=[1, 2, 2, 3, 3, 3, 4],
        categories=["A", "A", "B", "B", "C", "C", "D"],
        session=test_session,
    )

    # Test distinct after filter
    filtered_chain = chain.filter(C("numbers") > 2)
    distinct_filtered = filtered_chain.distinct("numbers")
    assert distinct_filtered.count() == 2  # Only 3 and 4
    assert sorted(distinct_filtered.to_values("numbers")) == [3, 4]

    # Test distinct after map
    mapped_chain = chain.map(doubled=lambda numbers: numbers * 2, output=int)
    distinct_mapped = mapped_chain.distinct("doubled")
    assert distinct_mapped.count() == 4  # 2, 4, 6, 8
    assert sorted(distinct_mapped.to_values("doubled")) == [2, 4, 6, 8]

    # Test distinct after select
    selected_chain = chain.select("numbers")
    distinct_selected = selected_chain.distinct("numbers")
    assert distinct_selected.count() == 4
    assert sorted(distinct_selected.to_values("numbers")) == [1, 2, 3, 4]


def test_distinct_with_empty_chain(test_session):
    chain = dc.read_values(numbers=[], session=test_session)
    distinct_chain = chain.distinct("numbers")
    assert distinct_chain.count() == 0


def test_distinct_with_single_item(test_session):
    chain = dc.read_values(numbers=[42], session=test_session)
    distinct_chain = chain.distinct("numbers")
    assert distinct_chain.count() == 1
    assert distinct_chain.to_values("numbers") == [42]


def test_distinct_with_all_duplicates(test_session):
    """Test distinct when all values are duplicates."""
    chain = dc.read_values(
        numbers=[1, 1, 1, 1, 1],
        categories=["A", "A", "A", "A", "A"],
        session=test_session,
    )

    distinct_chain = chain.distinct("numbers")
    assert distinct_chain.count() == 1
    assert distinct_chain.to_values("numbers") == [1]

    distinct_both = chain.distinct("numbers", "categories")
    assert distinct_both.count() == 1
    assert distinct_both.to_values("numbers") == [1]
    assert distinct_both.to_values("categories") == ["A"]


def test_distinct_in_memory(test_session):
    """Test distinct functionality with in-memory database."""
    chain = dc.read_values(numbers=[1, 2, 2, 3, 3, 3], in_memory=True)
    distinct_chain = chain.distinct("numbers")
    assert distinct_chain.count() == 3
    assert sorted(distinct_chain.to_values("numbers")) == [1, 2, 3]


def test_distinct_error_handling(test_session):
    """Test distinct with invalid column names."""
    chain = dc.read_values(numbers=[1, 2, 3], session=test_session)

    # Test with non-existent column
    with pytest.raises(SignalResolvingError):
        chain.distinct("non_existent_column")

    # Test with empty string
    with pytest.raises(SignalResolvingError):
        chain.distinct("")

    # Test with invalid type
    with pytest.raises(
        SignalResolvingTypeError,
        match=r"distinct\(\) supports only `str` or `Column`",
    ):
        chain.distinct(42)

    # Test with invalid nested field
    with pytest.raises(SignalResolvingError):
        chain.distinct("numbers.invalid_field")

    with pytest.raises(SignalResolvingError, match=r"distinct\(\) error.*missing"):
        chain.distinct(missing=C("missing"))


@pytest.mark.parametrize(
    "expr_fn",
    [lambda: C("numbers") + 1, lambda: func.sum("numbers")],
    ids=["column-expr", "func"],
)
def test_distinct_expression_without_name_error(test_session, expr_fn):
    chain = dc.read_values(numbers=[1, 2, 3], session=test_session)

    with pytest.raises(
        DataChainParamsError,
        match=r"distinct\(\) cannot infer a name.*distinct\(name=expr\)",
    ):
        chain.distinct(expr_fn())


def test_filter_basic(test_session):
    """Test basic filter functionality with simple conditions."""
    chain = dc.read_values(
        numbers=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        categories=["A", "B", "A", "C", "B", "A", "C", "B", "A", "C"],
        session=test_session,
    )

    # Test basic comparison operators
    filtered_chain = chain.filter(C("numbers") > 5)
    assert filtered_chain.count() == 5
    assert sorted(filtered_chain.to_values("numbers")) == [6, 7, 8, 9, 10]

    filtered_chain = chain.filter(C("numbers") >= 5)
    assert filtered_chain.count() == 6
    assert sorted(filtered_chain.to_values("numbers")) == [5, 6, 7, 8, 9, 10]

    filtered_chain = chain.filter(C("numbers") < 5)
    assert filtered_chain.count() == 4
    assert sorted(filtered_chain.to_values("numbers")) == [1, 2, 3, 4]

    filtered_chain = chain.filter(C("numbers") <= 5)
    assert filtered_chain.count() == 5
    assert sorted(filtered_chain.to_values("numbers")) == [1, 2, 3, 4, 5]

    filtered_chain = chain.filter(C("numbers") == 5)
    assert filtered_chain.count() == 1
    assert filtered_chain.to_values("numbers") == [5]

    filtered_chain = chain.filter(C("numbers") != 5)
    assert filtered_chain.count() == 9
    assert sorted(filtered_chain.to_values("numbers")) == [1, 2, 3, 4, 6, 7, 8, 9, 10]


def test_filter_with_booleans_read_values(test_session):
    """Ensure boolean columns from read_values work with filters."""
    chain = dc.read_values(
        flags=[True, False, True],
        labels=["keep", "skip", "keep"],
        session=test_session,
    )

    # Direct column filter defaults to truthy rows
    true_rows = chain.filter(C("flags"))
    assert true_rows.count() == 2
    assert true_rows.to_values("labels") == ["keep", "keep"]

    # Equality predicate
    true_rows_eq = chain.filter(C("flags") == True)  # noqa: E712
    assert true_rows_eq.to_values("labels") == ["keep", "keep"]

    # Inclusion predicate
    true_rows_in = chain.filter(C("flags").in_([True]))
    assert true_rows_in.to_values("labels") == ["keep", "keep"]

    # False branch
    false_rows = chain.filter(C("flags") == False)  # noqa: E712
    assert false_rows.to_values("labels") == ["skip"]

    false_rows_in = chain.filter(C("flags").in_([False]))
    assert false_rows_in.to_values("labels") == ["skip"]


def test_filter_with_strings(test_session):
    """Test filter with string conditions."""
    chain = dc.read_values(
        names=["Alice", "Bob", "Charlie", "David", "Eva", "Alice"],
        ages=[25, 30, 35, 40, 45, 50],
        cities=["New York", "Los Angeles", "Chicago", "Houston", "Phoenix", "Denver"],
        session=test_session,
    )

    # Test string equality
    filtered_chain = chain.filter(C("names") == "Alice")
    assert filtered_chain.count() == 2
    assert filtered_chain.to_values("names") == ["Alice", "Alice"]

    # Test string inequality
    filtered_chain = chain.filter(C("names") != "Alice")
    assert filtered_chain.count() == 4
    assert sorted(filtered_chain.to_values("names")) == [
        "Bob",
        "Charlie",
        "David",
        "Eva",
    ]


def test_filter_with_glob_patterns(test_session):
    files = [
        File(path="image1.jpg", size=100),
        File(path="image2.png", size=200),
        File(path="document1.pdf", size=300),
        File(path="image3.jpg", size=400),
        File(path="document2.txt", size=500),
    ]

    chain = dc.read_values(files=files, session=test_session)

    # Test glob pattern for file extensions
    filtered_chain = chain.filter(C("files.path").glob("*.jpg"))
    assert filtered_chain.count() == 2
    assert sorted(filtered_chain.to_values("files.path")) == [
        "image1.jpg",
        "image3.jpg",
    ]

    # Test glob pattern for file names
    filtered_chain = chain.filter(C("files.path").glob("image*"))
    assert filtered_chain.count() == 3
    assert sorted(filtered_chain.to_values("files.path")) == [
        "image1.jpg",
        "image2.png",
        "image3.jpg",
    ]

    # Test glob pattern for document files
    filtered_chain = chain.filter(C("files.path").glob("document*"))
    assert filtered_chain.count() == 2
    assert sorted(filtered_chain.to_values("files.path")) == [
        "document1.pdf",
        "document2.txt",
    ]


def test_filter_with_like_and_ilike(test_session):
    """`like` is case-sensitive, `ilike` is case-insensitive (SQL LIKE)."""
    chain = dc.read_values(
        id=[1, 2, 3, 4, 5],
        text=[
            "empty vehicle on road",
            "Empty Vehicle parked",
            "EMPTY VEHICLE detected",
            "loaded vehicle moving",
            "no match here",
        ],
        session=test_session,
    )

    # like is case-sensitive: only the exact-cased "empty vehicle" matches
    assert sorted(chain.filter(C("text").like("%empty vehicle%")).to_values("id")) == [
        1
    ]

    # ilike is case-insensitive: matches all three casings
    assert sorted(chain.filter(C("text").ilike("%empty vehicle%")).to_values("id")) == [
        1,
        2,
        3,
    ]

    # Wildcards: `_` matches a single character
    assert sorted(chain.filter(C("text").ilike("empty_vehicle%")).to_values("id")) == [
        1,
        2,
        3,
    ]


def test_filter_with_regexp(test_session):
    """`regexp` is case-sensitive by default; `(?i)` makes it insensitive."""
    chain = dc.read_values(
        id=[1, 2, 3, 4],
        name=["IMG_001.jpg", "img_002.jpg", "Img_003.JPG", "video.mp4"],
        session=test_session,
    )

    # case-sensitive default: only lowercase "img_" with lowercase ".jpg" matches
    assert sorted(
        chain.filter(C("name").regexp(r"^img_\d+\.jpg$")).to_values("id")
    ) == [2]

    # inline (?i) flag: case-insensitive across name and extension
    assert sorted(
        chain.filter(C("name").regexp(r"(?i)^img_\d+\.jpg$")).to_values("id")
    ) == [1, 2, 3]


def test_filter_with_in_operator(test_session):
    chain = dc.read_values(
        numbers=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        categories=["A", "B", "A", "C", "B", "A", "C", "B", "A", "C"],
        session=test_session,
    )

    # Test in operator with list
    filtered_chain = chain.filter(C("numbers").in_([1, 3, 5, 7, 9]))
    assert filtered_chain.count() == 5
    assert sorted(filtered_chain.to_values("numbers")) == [1, 3, 5, 7, 9]

    # Test in operator with categories
    filtered_chain = chain.filter(C("categories").in_(["A", "C"]))
    assert filtered_chain.count() == 7
    assert sorted(filtered_chain.to_values("categories")) == [
        "A",
        "A",
        "A",
        "A",
        "C",
        "C",
        "C",
    ]


def test_filter_with_and_operator(test_session):
    """Test filter with multiple conditions using AND."""
    chain = dc.read_values(
        numbers=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        categories=["A", "B", "A", "C", "B", "A", "C", "B", "A", "C"],
        session=test_session,
    )

    # Test multiple conditions (implicit AND)
    filtered_chain = chain.filter(C("numbers") > 5, C("categories") == "A")
    assert filtered_chain.count() == 2
    assert sorted(filtered_chain.to_values("numbers")) == [6, 9]

    # Test with explicit AND operator
    filtered_chain = chain.filter((C("numbers") > 5) & (C("categories") == "A"))
    assert filtered_chain.count() == 2
    assert sorted(filtered_chain.to_values("numbers")) == [6, 9]

    # Test with func.and_
    filtered_chain = chain.filter(func.and_(C("numbers") > 5, C("categories") == "A"))
    assert filtered_chain.count() == 2
    assert sorted(filtered_chain.to_values("numbers")) == [6, 9]


def test_filter_with_or_operator(test_session):
    chain = dc.read_values(
        numbers=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        categories=["A", "B", "A", "C", "B", "A", "C", "B", "A", "C"],
        session=test_session,
    )

    # Test OR operator
    filtered_chain = chain.filter((C("numbers") < 3) | (C("numbers") > 8))
    assert filtered_chain.count() == 4
    assert sorted(filtered_chain.to_values("numbers")) == [1, 2, 9, 10]

    filtered_chain = chain.filter((C("categories") == "A") | (C("numbers") == 5))
    assert filtered_chain.count() == 5
    assert sorted(filtered_chain.to_values("numbers")) == [1, 3, 5, 6, 9]

    # Test with func.or_
    filtered_chain = chain.filter(func.or_(C("numbers") < 3, C("numbers") > 8))
    assert filtered_chain.count() == 4
    assert sorted(filtered_chain.to_values("numbers")) == [1, 2, 9, 10]


def test_filter_with_not_operator(test_session):
    chain = dc.read_values(
        numbers=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        categories=["A", "B", "A", "C", "B", "A", "C", "B", "A", "C"],
        session=test_session,
    )

    # Test NOT operator
    filtered_chain = chain.filter(~(C("numbers") > 5))
    assert filtered_chain.count() == 5
    assert sorted(filtered_chain.to_values("numbers")) == [1, 2, 3, 4, 5]

    filtered_chain = chain.filter(~(C("categories") == "A"))
    assert filtered_chain.count() == 6
    assert sorted(filtered_chain.to_values("categories")) == [
        "B",
        "B",
        "B",
        "C",
        "C",
        "C",
    ]

    # Test with func.not_
    filtered_chain = chain.filter(func.not_(C("numbers") > 5))
    assert filtered_chain.count() == 5
    assert sorted(filtered_chain.to_values("numbers")) == [1, 2, 3, 4, 5]


def test_filter_with_negated_bool_column(tmp_dir, test_session):
    path = tmp_dir / "bools.parquet"
    pq.write_table(pa.table({"a": [1, 2, 3], "b": [True, False, None]}), path)
    chains = (
        dc.read_values(a=[1, 2, 3], b=[True, False, None], session=test_session),
        dc.read_parquet(path.as_uri(), session=test_session),
    )
    for chain in chains:
        for expr in (
            ~C("b"),
            sqlalchemy.not_(C("b")),
            ~chain.c("b"),
            sqlalchemy.not_(chain.c("b")),
        ):
            assert chain.filter(expr).to_values("a") == [2]


def test_filter_with_complex_objects(test_session):
    files = [
        File(path="image1.jpg", size=100),
        File(path="image2.png", size=200),
        File(path="document1.pdf", size=300),
        File(path="image3.jpg", size=400),
        File(path="document2.txt", size=500),
    ]

    chain = dc.read_values(files=files, session=test_session)

    # Test filter on nested field
    filtered_chain = chain.filter(C("files.size") > 250)
    assert filtered_chain.count() == 3
    assert sorted(filtered_chain.to_values("files.size")) == [300, 400, 500]

    # Test filter on nested field with glob
    filtered_chain = chain.filter(C("files.path").glob("*.jpg"))
    assert filtered_chain.count() == 2
    assert sorted(filtered_chain.to_values("files.path")) == [
        "image1.jpg",
        "image3.jpg",
    ]


def test_filter_with_empty_results(test_session):
    """Test filter that results in empty chain."""
    chain = dc.read_values(
        numbers=[1, 2, 3, 4, 5],
        categories=["A", "B", "A", "C", "B"],
        session=test_session,
    )

    # Test filter that returns no results
    filtered_chain = chain.filter(C("numbers") > 10)
    assert filtered_chain.count() == 0
    assert filtered_chain.to_values("numbers") == []

    # Test filter with impossible condition
    filtered_chain = chain.filter(C("numbers") == 10)
    assert filtered_chain.count() == 0
    assert filtered_chain.to_values("numbers") == []


def test_filter_with_booleans_round_trip_dataset(test_session):
    """Boolean columns remain filterable after save/read round trip."""
    ds_name = f"bool-filter-{uuid.uuid4().hex}"
    chain = dc.read_values(
        published=[True, False, True],
        identifiers=[1, 2, 3],
        session=test_session,
    )

    chain.save(ds_name)
    reloaded = dc.read_dataset(name=ds_name, session=test_session)

    published_rows = reloaded.filter(C("published"))
    assert sorted(published_rows.to_values("identifiers")) == [1, 3]

    published_rows_eq = reloaded.filter(C("published") == True)  # noqa: E712
    assert sorted(published_rows_eq.to_values("identifiers")) == [1, 3]

    published_rows_in = reloaded.filter(C("published").in_([True]))
    assert sorted(published_rows_in.to_values("identifiers")) == [1, 3]

    draft_rows = reloaded.filter(C("published") == False)  # noqa: E712
    assert draft_rows.to_values("identifiers") == [2]

    draft_rows_in = reloaded.filter(C("published").in_([False]))
    assert draft_rows_in.to_values("identifiers") == [2]


def test_filter_chaining(test_session):
    """Test chaining multiple filter operations."""
    chain = dc.read_values(
        numbers=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        categories=["A", "B", "A", "C", "B", "A", "C", "B", "A", "C"],
        session=test_session,
    )

    # Chain multiple filters
    filtered_chain = (
        chain.filter(C("numbers") >= 3)
        .filter(C("numbers") < 8)
        .filter(C("categories") == "A")
    )
    assert filtered_chain.count() == 2
    assert sorted(filtered_chain.to_values("numbers")) == [3, 6]

    # Test that original chain is unchanged
    assert chain.count() == 10
    assert sorted(chain.to_values("numbers")) == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]


def test_filter_with_func_operations(test_session):
    """Test filter with datachain.func operations."""
    chain = dc.read_values(
        names=["Alice", "Bob", "Charlie", "David", "Eva"],
        ages=[25, 30, 35, 40, 45],
        session=test_session,
    )

    # Test string length filter
    filtered_chain = chain.filter(string.length(C("names")) > 4)
    assert filtered_chain.count() == 3
    assert sorted(filtered_chain.to_values("names")) == ["Alice", "Charlie", "David"]


def test_filter_resolves_func_with_string_column_operand(test_session):
    chain = dc.read_values(
        names=["Al", "Bob", "Charlie", "Dora"],
        session=test_session,
    )

    filtered_chain = chain.filter(string.length("names") > 3)

    assert sorted(filtered_chain.to_values("names")) == ["Charlie", "Dora"]


def test_filter_resolves_column_expr_with_embedded_func(test_session):
    chain = dc.read_values(
        path=["a/x.txt", "a/y.txt", "b/z.txt"],
        parent=["a", "wrong", "b"],
        session=test_session,
    )

    filtered_chain = chain.filter(C("parent") == func.path.parent("path"))

    assert filtered_chain.order_by("path").to_values("path") == [
        "a/x.txt",
        "b/z.txt",
    ]


def test_filter_resolves_mixed_plain_and_function_predicates(test_session):
    chain = dc.read_values(
        numbers=[1, 2, 3],
        path=["a/x.txt", "a/y.txt", "b/z.txt"],
        parent=["a", "wrong", "b"],
        session=test_session,
    )

    filtered_chain = chain.filter(
        (C("numbers") > 1) & (C("parent") == func.path.parent("path"))
    )

    assert filtered_chain.order_by("path").to_values("path") == ["b/z.txt"]
    assert filtered_chain.to_values("numbers") == [3]


def test_filter_with_boolean_nested_model(test_session):
    """Boolean fields inside nested DataModels are filterable."""

    class ReviewMeta(DataModel):
        passed: bool
        notes: str

    class Item(DataModel):
        name: str
        meta: ReviewMeta

    items = [
        Item(name="doc-1", meta=ReviewMeta(passed=True, notes="looks good")),
        Item(name="doc-2", meta=ReviewMeta(passed=False, notes="needs work")),
        Item(name="doc-3", meta=ReviewMeta(passed=True, notes="approved")),
    ]

    chain = dc.read_values(records=items, session=test_session)

    approved = chain.filter(C("records.meta.passed"))
    assert sorted(approved.to_values("records.name")) == ["doc-1", "doc-3"]  # type: ignore[arg-type]

    approved_eq = chain.filter(C("records.meta.passed") == True)  # noqa: E712
    assert sorted(approved_eq.to_values("records.name")) == ["doc-1", "doc-3"]  # type: ignore[arg-type]

    approved_in = chain.filter(C("records.meta.passed").in_([True]))
    assert sorted(approved_in.to_values("records.name")) == ["doc-1", "doc-3"]  # type: ignore[arg-type]

    rejected = chain.filter(C("records.meta.passed") == False)  # noqa: E712
    assert rejected.to_values("records.name") == ["doc-2"]

    rejected_in = chain.filter(C("records.meta.passed").in_([False]))
    assert rejected_in.to_values("records.name") == ["doc-2"]


def test_filter_in_memory(test_session):
    """Test filter functionality with in-memory database."""
    chain = dc.read_values(numbers=[1, 2, 3, 4, 5], in_memory=True)

    filtered_chain = chain.filter(C("numbers") > 3)
    assert filtered_chain.count() == 2
    assert filtered_chain.to_values("numbers") == [4, 5]

    # Test that original chain is unchanged
    assert chain.count() == 5
    assert chain.to_values("numbers") == [1, 2, 3, 4, 5]


def test_rename_column_with_mutate(test_session):
    names = ["a", "b", "c"]
    sizes = [1, 2, 3]
    files = [
        File(path=name, size=size) for name, size in zip(names, sizes, strict=False)
    ]

    ds = dc.read_values(file=files, ids=[1, 2, 3], session=test_session)
    ds = ds.mutate(my_file=Column("file"))

    assert ds.order_by("my_file.path").to_values("my_file.path") == ["a", "b", "c"]
    assert ds.schema == {"my_file": File, "ids": int}

    # check that persist after saving
    ds.save("mutated")

    ds = dc.read_dataset(name="mutated", session=test_session)
    schema = ds.schema
    assert schema.get("my_file") is File
    assert schema.get("ids") is int
    assert "file" not in schema
    assert ds.order_by("my_file.path").to_values("my_file.path") == ["a", "b", "c"]


def test_column(test_session):
    ds = dc.read_values(
        ints=[1, 2],
        floats=[0.5, 0.5],
        file=[File(path="a"), File(path="b")],
        session=test_session,
    )

    c = ds.column("ints")
    assert isinstance(c, Column)
    assert c.name == "ints"
    assert isinstance(c.type, Int64)

    c = ds.column("floats")
    assert isinstance(c, Column)
    assert c.name == "floats"
    assert isinstance(c.type, Float)

    c = ds.column("file.path")
    assert isinstance(c, Column)
    assert c.name == "file__path"
    assert isinstance(c.type, String)

    with pytest.raises(ValueError):
        c = ds.column("missing")


def test_schema_flatten(test_session):
    ds = dc.read_values(
        file=[File(path="a"), File(path="b")],
        nested=features_nested[:2],
        session=test_session,
    )

    assert ds.schema == {"file": File, "nested": MyNested}
    assert ds.schema.flatten(include_hidden=False) == {
        "file.path": str,
        "file.size": int,
        "nested.label": str,
        "nested.fr.nnn": str,
        "nested.fr.count": int,
    }
    assert ds.schema.flatten() == {
        "file.source": str,
        "file.path": str,
        "file.size": int,
        "file.version": str,
        "file.etag": str,
        "file.is_latest": bool,
        "file.last_modified": dt.datetime,
        "file.location": File.model_fields["location"].annotation,
        "file.md5": str,
        "file.is_deleted": bool,
        "nested.label": str,
        "nested.fr.nnn": str,
        "nested.fr.count": int,
    }
    expected_schema = (
        "file: File@v1\n"
        "  source: str\n"
        "  path: str\n"
        "  size: int\n"
        "  version: str\n"
        "  etag: str\n"
        "  is_latest: bool\n"
        "  last_modified: datetime\n"
        "  location: Union[dict, list[dict], NoneType]\n"
        "  md5: str\n"
        "  is_deleted: bool\n"
        "nested: MyNested\n"
        "  label: str\n"
        "  fr: MyFr\n"
        "    nnn: str\n"
        "    count: int"
    )
    expected_schema_without_hidden = (
        "file: File@v1\n"
        "  path: str\n"
        "  size: int\n"
        "nested: MyNested\n"
        "  label: str\n"
        "  fr: MyFr\n"
        "    nnn: str\n"
        "    count: int"
    )

    assert ds.schema.to_string() == expected_schema
    assert ds.schema.to_string(include_hidden=False) == expected_schema_without_hidden
    assert str(ds.schema) == ds.schema.to_string()
    assert not str(ds.schema).endswith("\n")

    ds_sys = ds.settings(sys=True)
    assert ds_sys.schema["sys"] == Sys
    assert "sys:" in str(ds_sys.schema)
    assert {"sys.id", "sys.rand"} <= ds_sys.schema.flatten().keys()

    file = io.StringIO()
    with pytest.warns(DeprecationWarning, match=r"print\(chain\.schema\)"):
        ds.print_schema(file=file)
    assert file.getvalue() == f"{ds.schema}\n"


def test_mutate_with_subtraction(test_session):
    ds = dc.read_values(id=[1, 2], session=test_session)
    assert ds.mutate(new=dc.C("id") - 1).signals_schema.values["new"] is int


def test_mutate_with_addition(test_session):
    ds = dc.read_values(id=[1, 2], session=test_session)
    assert ds.mutate(new=dc.C("id") + 1).signals_schema.values["new"] is int


def test_mutate_with_division(test_session):
    ds = dc.read_values(id=[1, 2], session=test_session)
    assert ds.mutate(new=dc.C("id") / 10).signals_schema.values["new"] is float


def test_mutate_with_multiplication(test_session):
    ds = dc.read_values(id=[1, 2], session=test_session)
    assert ds.mutate(new=dc.C("id") * 10).signals_schema.values["new"] is int


def test_mutate_with_sql_func(test_session):
    from datachain import func

    ds = dc.read_values(id=[1, 2], session=test_session)
    assert ds.mutate(new=func.avg("id")).signals_schema.values["new"] is float


def test_mutate_with_complex_expression(test_session):
    from datachain import func

    ds = dc.read_values(id=[1, 2], name=["Jim", "Jon"], session=test_session)
    assert (
        ds.mutate(new=func.sum("id") * (5 - func.min("id"))).signals_schema.values[
            "new"
        ]
        is int
    )


@skip_if_not_sqlite
def test_mutate_with_composed_func_expression(test_session):
    from datachain.lib.file import File

    files = [
        File(path="dir1/a.txt"),
        File(path="dir1/dir2/hello.txt"),
        File(path="readme.md"),
    ]
    ds = dc.read_values(file=files, session=test_session)
    result = list(
        ds.mutate(
            csv_len=func.string.length(
                func.path.file_stem(dc.C("file.path")) + func.literal(".csv")
            ),
        )
        .order_by("file.path")
        .to_values("csv_len")
    )
    # "a" + ".csv" = 5, "hello" + ".csv" = 9, "readme" + ".csv" = 10
    assert result == [5, 9, 10]


def test_mutate_expression_column_is_in_saved_schema(test_session):
    dc.read_values(id=[1, 2], session=test_session).mutate(
        half=dc.C("id") / 2, minus=dc.C("id") - 1
    ).save("mutated")

    dataset = test_session.catalog.get_dataset("mutated", versions=None)
    schema = dataset.get_version("1.0.0").schema
    assert schema["half"] == Float
    assert schema["minus"] == Int64

    ds = dc.read_dataset("mutated", session=test_session).order_by("id")
    assert ds.to_list("half", "minus") == [(0.5, 0), (1.0, 1)]


def test_mutate_composed_expression_column_is_in_saved_schema(test_session):
    dc.read_values(id=[1, 2], session=test_session).mutate(
        composed=(dc.C("id") - 1) * 2 + dc.C("id") / 2
    ).save("mutated-composed")

    dataset = test_session.catalog.get_dataset("mutated-composed", versions=None)
    assert dataset.get_version("1.0.0").schema["composed"] == Float

    ds = dc.read_dataset("mutated-composed", session=test_session).order_by("id")
    assert ds.to_values("composed") == [0.5, 3.0]


def test_mutate_expression_column_only_signal_in_saved_chain(test_session):
    dc.read_values(id=[1, 2], session=test_session).mutate(minus=dc.C("id") - 1).select(
        "minus"
    ).save("mutated-only")

    dataset = test_session.catalog.get_dataset("mutated-only", versions=None)
    schema = dataset.get_version("1.0.0").schema
    assert schema["minus"] == Int64
    assert "id" not in schema

    ds = dc.read_dataset("mutated-only", session=test_session).order_by("minus")
    assert ds.to_values("minus") == [0, 1]


@pytest.mark.parametrize("swap", [False, True])
def test_mutate_expression_column_through_union(test_session, swap):
    mutated = dc.read_values(id=[1], session=test_session).mutate(minus=dc.C("id") - 1)
    plain = dc.read_values(id=[2], minus=[1], session=test_session)
    first, second = (plain, mutated) if swap else (mutated, plain)
    first.union(second).save("mutated-union")

    dataset = test_session.catalog.get_dataset("mutated-union", versions=None)
    assert dataset.get_version("1.0.0").schema["minus"] == Int64

    ds = dc.read_dataset("mutated-union", session=test_session).order_by("id")
    assert ds.to_list("id", "minus") == [(1, 0), (2, 1)]


def test_mutate_renamed_expression_column_is_in_saved_schema(test_session):
    dc.read_values(id=[1, 2], session=test_session).mutate(minus=dc.C("id") - 1).mutate(
        renamed=dc.C("minus")
    ).save("mutated-renamed")

    dataset = test_session.catalog.get_dataset("mutated-renamed", versions=None)
    schema = dataset.get_version("1.0.0").schema
    assert schema["renamed"] == Int64
    assert "minus" not in schema

    ds = dc.read_dataset("mutated-renamed", session=test_session).order_by("id")
    assert ds.to_values("renamed") == [0, 1]


def test_read_dataset_with_expression_column_missing_from_schema(test_session):
    dc.read_values(id=[1, 2], session=test_session).mutate(minus=dc.C("id") - 1).save(
        "mutated-legacy"
    )

    metastore = test_session.catalog.metastore
    dataset = metastore.get_dataset("mutated-legacy", versions=None)
    version = dataset.get_version("1.0.0")
    legacy_schema = {
        name: typ.to_dict() if isinstance(typ, SQLType) else typ().to_dict()
        for name, typ in version.schema.items()
        if name != "minus"
    }
    metastore.update_dataset_version(dataset, "1.0.0", schema=legacy_schema)

    ds = dc.read_dataset("mutated-legacy", session=test_session).order_by("id")
    assert ds.signals_schema.values["minus"] is int
    assert ds.to_list("id", "minus") == [(1, 0), (2, 1)]


def test_mutate_expression_column_composed_with_func(test_session):
    dc.read_values(name=["ab", "abcd"], session=test_session).mutate(
        length_plus=string.length("name") + 1
    ).save("mutated-func-expr")

    dataset = test_session.catalog.get_dataset("mutated-func-expr", versions=None)
    assert dataset.get_version("1.0.0").schema["length_plus"] == Int64

    ds = dc.read_dataset("mutated-func-expr", session=test_session).order_by("name")
    assert ds.to_values("length_plus") == [3, 5]


def test_mutate_expression_column_through_filter_and_distinct(test_session):
    dc.read_values(id=[1, 2, 3, 3], session=test_session).mutate(
        minus=dc.C("id") - 1
    ).filter(dc.C("minus") > 0).distinct("minus").order_by("minus").save("mutated-ops")

    dataset = test_session.catalog.get_dataset("mutated-ops", versions=None)
    assert dataset.get_version("1.0.0").schema["minus"] == Int64

    ds = dc.read_dataset("mutated-ops", session=test_session).order_by("minus")
    assert ds.to_values("minus") == [1, 2]


def test_mutate_expression_column_through_group_by(test_session):
    dc.read_values(id=[1, 2, 3], grp=["a", "a", "b"], session=test_session).mutate(
        minus=dc.C("id") - 1
    ).group_by(total=func.sum("minus"), partition_by="grp").save("mutated-group")

    dataset = test_session.catalog.get_dataset("mutated-group", versions=None)
    assert dataset.get_version("1.0.0").schema["total"] == Int64

    ds = dc.read_dataset("mutated-group", session=test_session).order_by("grp")
    assert ds.to_list("grp", "total") == [("a", 1), ("b", 2)]


def test_mutate_expression_column_through_window(test_session):
    window = func.window(partition_by="grp", order_by="minus", desc=True)
    dc.read_values(id=[1, 2, 3], grp=["a", "a", "b"], session=test_session).mutate(
        minus=dc.C("id") - 1
    ).mutate(rank=func.row_number().over(window)).save("mutated-window")

    dataset = test_session.catalog.get_dataset("mutated-window", versions=None)
    schema = dataset.get_version("1.0.0").schema
    assert schema["minus"] == Int64
    assert schema["rank"] == Int64

    ds = dc.read_dataset("mutated-window", session=test_session).order_by("id")
    assert ds.to_list("minus", "rank") == [(0, 2), (1, 1), (2, 1)]


def test_mutate_expression_column_through_merge(test_session):
    left = dc.read_values(id=[1, 2], session=test_session).mutate(minus=dc.C("id") - 1)
    right = dc.read_values(minus=[0, 1], tag=["x", "y"], session=test_session)
    left.merge(right, on="minus").save("mutated-merge")

    dataset = test_session.catalog.get_dataset("mutated-merge", versions=None)
    assert dataset.get_version("1.0.0").schema["minus"] == Int64

    ds = dc.read_dataset("mutated-merge", session=test_session).order_by("id")
    assert ds.to_list("minus", "tag") == [(0, "x"), (1, "y")]


def test_mutate_expression_column_through_subtract(test_session):
    left = dc.read_values(id=[1, 2, 3], session=test_session).mutate(
        minus=dc.C("id") - 1
    )
    right = dc.read_values(id=[1], session=test_session).mutate(minus=dc.C("id") - 1)
    left.subtract(right, on="minus").save("mutated-subtract")

    dataset = test_session.catalog.get_dataset("mutated-subtract", versions=None)
    assert dataset.get_version("1.0.0").schema["minus"] == Int64

    ds = dc.read_dataset("mutated-subtract", session=test_session).order_by("id")
    assert ds.to_values("minus") == [1, 2]


def test_mutate_explicitly_typed_expression_keeps_type(test_session):
    dc.read_values(a=[1.5, 2.5], session=test_session).mutate(
        typed_value=sqlalchemy.type_coerce(dc.C("a"), Float32())
    ).save("mutated-typed")

    dataset = test_session.catalog.get_dataset("mutated-typed", versions=None)
    assert dataset.get_version("1.0.0").schema["typed_value"] == Float32

    ds = dc.read_dataset("mutated-typed", session=test_session).order_by("a")
    assert ds.to_values("typed_value") == [1.5, 2.5]


def test_mutate_typed_expression_keeps_nullable_array_items(test_session):
    item_type = SQLType.as_nullable(Float)
    dc.read_values(
        vals=[[1.0, None], [2.0, None]],
        session=test_session,
        output={"vals": list[float | None]},
    ).mutate(typed_vals=sqlalchemy.type_coerce(dc.C("vals"), Array(item_type))).save(
        "mutated-typed-array"
    )

    dataset = test_session.catalog.get_dataset("mutated-typed-array", versions=None)
    schema = dataset.get_version("1.0.0").schema
    assert isinstance(schema["typed_vals"], Array)
    assert schema["typed_vals"].item_type.dc_nullable

    ds = dc.read_dataset("mutated-typed-array", session=test_session).order_by("vals")
    values = ds.to_values("typed_vals")
    assert [v[0] for v in values] == [1.0, 2.0]
    # None survives as NULL; SQLite reads it back as NaN, ClickHouse as None
    assert all(v[1] is None or math.isnan(v[1]) for v in values)


def test_mutate_expression_column_carried_through_merge(test_session):
    left = dc.read_values(id=[1, 2], session=test_session).mutate(minus=dc.C("id") - 1)
    right = dc.read_values(id=[1, 2], tag=["x", "y"], session=test_session)
    left.merge(right, on="id").save("mutated-carried")

    dataset = test_session.catalog.get_dataset("mutated-carried", versions=None)
    assert dataset.get_version("1.0.0").schema["minus"] == Int64

    ds = dc.read_dataset("mutated-carried", session=test_session).order_by("id")
    assert ds.to_list("minus", "tag") == [(0, "x"), (1, "y")]


def test_mutate_expression_column_through_slot_window(test_session):
    window = func.window(partition_by=dc.C("grp"), order_by=dc.C("minus"), desc=True)
    dc.read_values(id=[1, 2, 3], grp=["a", "a", "b"], session=test_session).mutate(
        minus=dc.C("id") - 1
    ).mutate(rank=func.row_number().over(window)).save("mutated-slot-window")

    dataset = test_session.catalog.get_dataset("mutated-slot-window", versions=None)
    assert dataset.get_version("1.0.0").schema["minus"] == Int64

    ds = dc.read_dataset("mutated-slot-window", session=test_session).order_by("id")
    assert ds.to_list("minus", "rank") == [(0, 2), (1, 1), (2, 1)]


def test_mutate_labeled_expression_column(test_session):
    dc.read_values(id=[1, 2], session=test_session).mutate(
        labeled=(dc.C("id") - 1).label("labeled")
    ).save("mutated-labeled")

    dataset = test_session.catalog.get_dataset("mutated-labeled", versions=None)
    assert dataset.get_version("1.0.0").schema["labeled"] == Int64

    ds = dc.read_dataset("mutated-labeled", session=test_session).order_by("id")
    assert ds.to_values("labeled") == [0, 1]


def test_mutate_expression_column_as_udf_input(test_session):
    result = (
        dc.read_values(id=[1, 2], session=test_session)
        .mutate(minus=dc.C("id") - 1)
        .map(doubled=lambda minus: minus * 2, output=int)
        .order_by("id")
        .to_values("doubled")
    )
    assert result == [0, 2]


def test_mutate_expression_column_through_exports(test_session, tmp_path):
    chain = (
        dc.read_values(id=[1, 2], session=test_session)
        .mutate(minus=dc.C("id") - 1)
        .order_by("id")
    )

    assert [r["minus"] for r in chain.to_records()] == [0, 1]

    df = chain.to_pandas()
    assert df["minus"].tolist() == [0, 1]

    parquet = tmp_path / "out.parquet"
    chain.to_parquet(parquet)
    assert dc.read_parquet(parquet, session=test_session).order_by("id").to_values(
        "minus"
    ) == [0, 1]

    csv = tmp_path / "out.csv"
    chain.to_csv(csv)
    assert dc.read_csv(str(csv), session=test_session).order_by("id").to_values(
        "minus"
    ) == [0, 1]

    jsonl = tmp_path / "out.jsonl"
    chain.to_jsonl(jsonl)
    assert dc.read_json(str(jsonl), format="jsonl", session=test_session).order_by(
        "jsonl.id"
    ).to_values("jsonl.minus") == [0, 1]

    db_url = f"sqlite:///{tmp_path / 'out.db'}"
    chain.to_database("mutated", db_url)
    assert dc.read_database(
        "SELECT id, minus FROM mutated", db_url, session=test_session
    ).order_by("id").to_values("minus") == [0, 1]


def test_mutate_enum_typed_expression_column(test_session):
    # int-valued: clickhouse-sqlalchemy cannot compile string-valued Enum casts
    class Kind(enum.Enum):
        A = 1

    chain = dc.read_values(id=[1, 2], session=test_session).mutate(
        kind=sqlalchemy.cast(sqlalchemy.literal(1), sqlalchemy.Enum(Kind))
    )
    # rendering is backend-specific (SQLite "1", ClickHouse "A"), type is not
    assert [type(v) for v in chain.to_values("kind")] == [str, str]

    with pytest.warns(SignalSchemaWarning, match="'Kind'"):
        chain.save("mutated-enum")
        ds = dc.read_dataset("mutated-enum", session=test_session).order_by("id")
        ids = ds.to_values("id")

    dataset = test_session.catalog.get_dataset("mutated-enum", versions=None)
    # python_to_sql cannot map an enum to a column type, so the expression is
    # not coerced and stays out of the flat schema
    assert "kind" not in dataset.get_version("1.0.0").schema
    assert ids == [1, 2]

    # enum definitions are not persisted in feature_schema yet, so the
    # enum-typed signal itself is dropped on reload
    with pytest.raises(SignalResolvingError, match="kind"):
        ds.to_values("kind")


def test_mutate_expression_column_with_unmappable_type(test_session):
    class Kind(enum.Enum):
        A = 1

    dated = dc.read_values(id=[1, 2], session=test_session).mutate(
        d=sqlalchemy.cast(sqlalchemy.literal("2024-01-02"), sqlalchemy.Date)
    )
    assert len(dated.to_values("d")) == 2

    arrays = dc.read_values(id=[1], session=test_session).mutate(
        arr=sqlalchemy.cast(
            sqlalchemy.literal(1), sqlalchemy.ARRAY(sqlalchemy.Enum(Kind))
        )
    )
    assert arrays.signals_schema.values["arr"] == list[Kind]


def test_mutate_expression_column_on_empty_chain(test_session):
    dc.read_values(id=[], session=test_session, output={"id": int}).mutate(
        minus=dc.C("id") - 1
    ).save("mutated-empty")

    dataset = test_session.catalog.get_dataset("mutated-empty", versions=None)
    assert dataset.get_version("1.0.0").schema["minus"] == Int64

    ds = dc.read_dataset("mutated-empty", session=test_session)
    assert ds.to_values("minus") == []


@skip_if_not_sqlite
def test_mutate_with_saving(test_session):
    ds = dc.read_values(id=[1, 2], session=test_session)
    ds = ds.mutate(new=dc.C("id") / 2).save("mutated")

    ds = dc.read_dataset(name="mutated", session=test_session)
    assert ds.signals_schema.values["new"] is float
    assert ds.to_values("new") == [0.5, 1.0]


@pytest.mark.parametrize(
    "expr_fn, expected_type",
    [
        (lambda: dc.C("id") + dc.C("val"), float),  # int + float
        (lambda: dc.C("val") * dc.C("val"), float),  # float * float
        (lambda: dc.C("id") // 10, int),  # int // literal
    ],
)
def test_mutate_type_inference_with_untyped_columns(
    test_session, expr_fn, expected_type
):
    ds = dc.read_values(id=[1, 2], val=[1.5, 2.5], session=test_session)
    result = ds.mutate(new=expr_fn())
    assert result.signals_schema.values["new"] is expected_type


@skip_if_not_sqlite
@pytest.mark.parametrize(
    "expr_fn, expected_values",
    [
        (lambda: dc.C("id") + 1, [2, 3]),
        (lambda: dc.C("id") - 1, [0, 1]),
        (lambda: dc.C("id") * 10, [10, 20]),
        (lambda: dc.C("id") / 2, [0.5, 1.0]),
        (lambda: dc.C("id") // 2, [0, 1]),
    ],
)
def test_mutate_values_with_untyped_columns(test_session, expr_fn, expected_values):
    ds = dc.read_values(id=[1, 2], session=test_session)
    assert list(ds.mutate(new=expr_fn()).to_values("new")) == expected_values


def test_mutate_with_nonexistent_column_expression(test_session):
    with pytest.raises(DataChainColumnError):
        dc.read_values(id=[1, 2], session=test_session).mutate(new=(Column("nope") - 1))


@pytest.mark.parametrize(
    "expr_fn",
    [lambda: C("id") + 1, lambda: string.length(C("name"))],
    ids=["column-expr", "func"],
)
def test_mutate_expression_without_name_error(test_session, expr_fn):
    chain = dc.read_values(id=[1], name=["a"], session=test_session)

    with pytest.raises(
        DataChainParamsError,
        match=r"mutate\(\) cannot infer a name.*mutate\(name=expr\)",
    ):
        chain.mutate(expr_fn())


def test_mutate_error_messages_use_mutate_name(test_session):
    chain = dc.read_values(id=[1], session=test_session)

    with pytest.raises(SignalResolvingError, match=r"mutate\(\) error.*missing"):
        chain.mutate(new=Column("missing"))

    with pytest.raises(DataChainColumnError, match=r"mutate\(\) value has type"):
        chain.mutate(new=object())


def test_read_values_nan_inf(test_session):
    vals = [float("nan"), float("inf"), float("-inf")]
    chain = dc.read_values(vals=vals, session=test_session)
    res = chain.to_values("vals")
    assert len(res) == 3
    assert any(r for r in res if np.isnan(r))
    assert any(r for r in res if np.isposinf(r))
    assert any(r for r in res if np.isneginf(r))


def test_read_values_signal_named_ds_name(test_session):
    chain = dc.read_values(ds_name=[1, 2], session=test_session)

    assert sorted(chain.to_values("ds_name")) == [1, 2]


def test_read_pandas_column_named_ds_name(test_session):
    chain = dc.read_pandas(pd.DataFrame({"ds_name": [1, 2]}), session=test_session)

    assert sorted(chain.to_values("ds_name")) == [1, 2]


def test_read_pandas_nan_inf(test_session):
    vals = [float("nan"), float("inf"), float("-inf")]
    df = pd.DataFrame({"vals": vals})
    chain = dc.read_pandas(df, session=test_session)
    res = chain.to_values("vals")
    assert len(res) == 3
    assert any(r for r in res if np.isnan(r))
    assert any(r for r in res if np.isposinf(r))
    assert any(r for r in res if np.isneginf(r))


def test_read_parquet_nan_inf(tmp_dir, test_session):
    vals = [float("nan"), float("inf"), float("-inf")]
    tbl = pa.table({"vals": vals})
    path = tmp_dir / "test.parquet"
    pq.write_table(tbl, path)
    chain = dc.read_parquet(path.as_uri(), session=test_session)

    res = list(chain.to_values("vals"))
    assert len(res) == 3
    # NaN reads back as None on SQLite (stores NaN as NULL), as NaN on ClickHouse.
    assert any(r is None or (isinstance(r, float) and math.isnan(r)) for r in res)
    assert any(r == float("inf") for r in res)
    assert any(r == float("-inf") for r in res)


def test_read_csv_nan_inf(tmp_dir, test_session):
    vals = [float("nan"), float("inf"), float("-inf")]
    df = pd.DataFrame({"vals": vals})
    path = tmp_dir / "test.csv"
    df.to_csv(path, index=False)
    chain = dc.read_csv(path.as_uri(), session=test_session)

    res = chain.to_values("vals")
    assert len(res) == 3
    assert any(r is None or (isinstance(r, float) and math.isnan(r)) for r in res)
    assert any(r == float("inf") for r in res)
    assert any(r == float("-inf") for r in res)


def test_dicts_nan_inf(test_session):
    metrics_data = [
        {"accuracy": 0.95, "loss": 0.1, "precision": 0.92},
        {"accuracy": float("nan"), "loss": float("inf"), "precision": 0.88},
        {"accuracy": 0.87, "loss": float("-inf"), "precision": float("nan")},
    ]

    dc.read_values(
        id=[1, 2, 3],
        metrics=metrics_data,
        session=test_session,
    ).save("test_dicts_nan_inf")

    res = dc.read_dataset("test_dicts_nan_inf").order_by("id").to_values("metrics")
    assert len(res) == 3

    assert res[0]["accuracy"] == 0.95
    assert res[0]["loss"] == 0.1
    assert res[0]["precision"] == 0.92

    assert math.isnan(res[1]["accuracy"])
    assert math.isinf(res[1]["loss"]) and res[1]["loss"] > 0
    assert res[1]["precision"] == 0.88

    assert res[2]["accuracy"] == 0.87
    assert math.isinf(res[2]["loss"]) and res[2]["loss"] < 0
    assert math.isnan(res[2]["precision"])


def test_group_by_int(test_session):
    from datachain import func

    ds = (
        dc.read_values(
            col1=["a", "a", "b", "b", "b", "c"],
            col2=[1, 2, 3, 4, 5, 6],
            session=test_session,
        )
        .order_by("col1", "col2")
        .group_by(
            cnt=func.count(),
            cnt_col=func.count("col2"),
            sum=func.sum("col2"),
            avg=func.avg("col2"),
            min=func.min("col2"),
            max=func.max("col2"),
            value=func.any_value("col2"),
            collect=func.collect("col2"),
            partition_by="col1",
        )
    )

    assert ds.signals_schema.serialize() == {
        "col1": "str",
        "cnt": "int",
        "cnt_col": "int",
        "sum": "int",
        "avg": "float",
        "min": "int",
        "max": "int",
        "value": "int",
        "collect": "list[int]",
    }
    assert sorted_dicts(ds.to_records(), "col1") == sorted_dicts(
        [
            {
                "col1": "a",
                "cnt": 2,
                "cnt_col": 2,
                "sum": 3,
                "avg": 1.5,
                "min": 1,
                "max": 2,
                "value": ANY_VALUE(1, 2),
                "collect": [1, 2],
            },
            {
                "col1": "b",
                "cnt": 3,
                "cnt_col": 3,
                "sum": 12,
                "avg": 4.0,
                "min": 3,
                "max": 5,
                "value": ANY_VALUE(3, 4, 5),
                "collect": [3, 4, 5],
            },
            {
                "col1": "c",
                "cnt": 1,
                "cnt_col": 1,
                "sum": 6,
                "avg": 6.0,
                "min": 6,
                "max": 6,
                "value": ANY_VALUE(6),
                "collect": [6],
            },
        ],
        "col1",
    )


def test_group_by_float(test_session):
    from datachain import func

    ds = (
        dc.read_values(
            col1=["a", "a", "b", "b", "b", "c"],
            col2=[1.5, 2.5, 3.5, 4.5, 5.5, 6.5],
            session=test_session,
        )
        .order_by("col1", "col2")
        .group_by(
            cnt=func.count(),
            cnt_col=func.count("col2"),
            sum=func.sum("col2"),
            avg=func.avg("col2"),
            min=func.min("col2"),
            max=func.max("col2"),
            value=func.any_value("col2"),
            collect=func.collect("col2"),
            partition_by="col1",
        )
    )

    assert ds.signals_schema.serialize() == {
        "col1": "str",
        "cnt": "int",
        "cnt_col": "int",
        "sum": "float",
        "avg": "float",
        "min": "float",
        "max": "float",
        "value": "float",
        "collect": "list[float]",
    }
    assert sorted_dicts(ds.to_records(), "col1") == sorted_dicts(
        [
            {
                "col1": "a",
                "cnt": 2,
                "cnt_col": 2,
                "sum": 4.0,
                "avg": 2.0,
                "min": 1.5,
                "max": 2.5,
                "value": ANY_VALUE(1.5, 2.5),
                "collect": [1.5, 2.5],
            },
            {
                "col1": "b",
                "cnt": 3,
                "cnt_col": 3,
                "sum": 13.5,
                "avg": 4.5,
                "min": 3.5,
                "max": 5.5,
                "value": ANY_VALUE(3.5, 4.5, 5.5),
                "collect": [3.5, 4.5, 5.5],
            },
            {
                "col1": "c",
                "cnt": 1,
                "cnt_col": 1,
                "sum": 6.5,
                "avg": 6.5,
                "min": 6.5,
                "max": 6.5,
                "value": ANY_VALUE(6.5),
                "collect": [6.5],
            },
        ],
        "col1",
    )


def test_group_by_str(test_session):
    from datachain import func

    ds = (
        dc.read_values(
            col1=["a", "a", "b", "b", "b", "c"],
            col2=["1", "2", "3", "4", "5", "6"],
            session=test_session,
        )
        .order_by("col1", "col2")
        .group_by(
            cnt=func.count(),
            cnt_col=func.count("col2"),
            min=func.min("col2"),
            max=func.max("col2"),
            concat=func.concat("col2"),
            concat_sep=func.concat("col2", separator=","),
            value=func.any_value("col2"),
            collect=func.collect("col2"),
            partition_by="col1",
        )
    )

    assert ds.signals_schema.serialize() == {
        "col1": "str",
        "cnt": "int",
        "cnt_col": "int",
        "min": "str",
        "max": "str",
        "concat": "str",
        "concat_sep": "str",
        "value": "str",
        "collect": "list[str]",
    }
    assert sorted_dicts(ds.to_records(), "col1") == sorted_dicts(
        [
            {
                "col1": "a",
                "cnt": 2,
                "cnt_col": 2,
                "min": "1",
                "max": "2",
                "concat": "12",
                "concat_sep": "1,2",
                "value": ANY_VALUE("1", "2"),
                "collect": ["1", "2"],
            },
            {
                "col1": "b",
                "cnt": 3,
                "cnt_col": 3,
                "min": "3",
                "max": "5",
                "concat": "345",
                "concat_sep": "3,4,5",
                "value": ANY_VALUE("3", "4", "5"),
                "collect": ["3", "4", "5"],
            },
            {
                "col1": "c",
                "cnt": 1,
                "cnt_col": 1,
                "min": "6",
                "max": "6",
                "concat": "6",
                "concat_sep": "6",
                "value": ANY_VALUE("6"),
                "collect": ["6"],
            },
        ],
        "col1",
    )


def test_group_by_accepts_expression_operands_in_aggregates(test_session):
    from datachain import func

    files = [
        File(source="s3://bucket", path="ant.txt", size=10),
        File(source="s3://bucket", path="bee.txt", size=20),
        File(source="s3://bucket", path="cat.csv", size=30),
        File(source="s3://bucket", path="dog.csv", size=40),
    ]

    ds = (
        dc.read_values(
            grp=["x", "x", "y", "y"],
            file=files,
            left=[1, 2, 3, 4],
            right=[4, 5, 6, 7],
            session=test_session,
        )
        .order_by("grp", "file.path")
        .group_by(
            stem_count=func.count(func.path.file_stem("file.path")),
            sum_total=func.sum(dc.C("left") + dc.C("right")),
            avg_total=func.avg(dc.C("left") + dc.C("right")),
            min_stem=func.min(func.path.file_stem("file.path")),
            max_total=func.max(dc.C("left") + dc.C("right")),
            any_stem=func.any_value(func.path.file_stem("file.path")),
            stems=func.collect(func.path.file_stem("file.path")),
            stem_concat=func.concat(
                func.path.file_stem("file.path"),
                separator=",",
            ),
            partition_by="grp",
        )
    )

    assert ds.signals_schema.serialize() == {
        "grp": "str",
        "stem_count": "int",
        "sum_total": "int",
        "avg_total": "float",
        "min_stem": "str",
        "max_total": "int",
        "any_stem": "str",
        "stems": "list[str]",
        "stem_concat": "str",
    }
    assert sorted_dicts(ds.to_records(), "grp") == sorted_dicts(
        [
            {
                "grp": "x",
                "stem_count": 2,
                "sum_total": 12,
                "avg_total": 6.0,
                "min_stem": "ant",
                "max_total": 7,
                "any_stem": ANY_VALUE("ant", "bee"),
                "stems": ["ant", "bee"],
                "stem_concat": "ant,bee",
            },
            {
                "grp": "y",
                "stem_count": 2,
                "sum_total": 20,
                "avg_total": 10.0,
                "min_stem": "cat",
                "max_total": 11,
                "any_stem": ANY_VALUE("cat", "dog"),
                "stems": ["cat", "dog"],
                "stem_concat": "cat,dog",
            },
        ],
        "grp",
    )


def test_group_by_multiple_partition_by(test_session):
    from datachain import func

    ds = (
        dc.read_values(
            col1=["a", "a", "b", "b", "b", "c"],
            col2=[1, 2, 1, 2, 1, 2],
            col3=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            col4=["1", "2", "3", "4", "5", "6"],
            session=test_session,
        )
        .order_by("col1", "col2", "col3", "col4")
        .group_by(
            cnt=func.count(),
            cnt_col=func.count("col2"),
            sum=func.sum("col3"),
            concat=func.concat("col4"),
            value=func.any_value("col3"),
            collect=func.collect("col3"),
            partition_by=("col1", "col2"),
        )
    )

    assert ds.signals_schema.serialize() == {
        "col1": "str",
        "col2": "int",
        "cnt": "int",
        "cnt_col": "int",
        "sum": "float",
        "concat": "str",
        "value": "float",
        "collect": "list[float]",
    }
    assert sorted_dicts(ds.to_records(), "col1", "col2") == sorted_dicts(
        [
            {
                "col1": "a",
                "col2": 1,
                "cnt": 1,
                "cnt_col": 1,
                "sum": 1.0,
                "concat": "1",
                "value": ANY_VALUE(1.0),
                "collect": [1.0],
            },
            {
                "col1": "a",
                "col2": 2,
                "cnt": 1,
                "cnt_col": 1,
                "sum": 2.0,
                "concat": "2",
                "value": ANY_VALUE(2.0),
                "collect": [2.0],
            },
            {
                "col1": "b",
                "col2": 1,
                "cnt": 2,
                "cnt_col": 2,
                "sum": 8.0,
                "concat": "35",
                "value": ANY_VALUE(3.0, 5.0),
                "collect": [3.0, 5.0],
            },
            {
                "col1": "b",
                "col2": 2,
                "cnt": 1,
                "cnt_col": 1,
                "sum": 4.0,
                "concat": "4",
                "value": ANY_VALUE(4.0),
                "collect": [4.0],
            },
            {
                "col1": "c",
                "col2": 2,
                "cnt": 1,
                "cnt_col": 1,
                "sum": 6.0,
                "concat": "6",
                "value": ANY_VALUE(6.0),
                "collect": [6.0],
            },
        ],
        "col1",
        "col2",
    )


def test_group_by_no_partition_by(test_session):
    from datachain import func

    ds = (
        dc.read_values(
            col1=["a", "a", "b", "b", "b", "c"],
            col2=[1, 2, 1, 2, 1, 2],
            col3=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            col4=["1", "2", "3", "4", "5", "6"],
            session=test_session,
        )
        .order_by("col4")
        .group_by(
            cnt=func.count(),
            cnt_col=func.count("col2"),
            sum=func.sum("col3"),
            concat=func.concat("col4"),
            value=func.any_value("col3"),
            collect=func.collect("col3"),
        )
    )

    assert ds.signals_schema.serialize() == {
        "cnt": "int",
        "cnt_col": "int",
        "sum": "float",
        "concat": "str",
        "value": "float",
        "collect": "list[float]",
    }
    assert ds.to_records() == [
        {
            "cnt": 6,
            "cnt_col": 6,
            "sum": 21.0,
            "concat": "123456",
            "value": 1.0,
            "collect": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        },
    ]


def test_group_by_schema(test_session):
    from datachain import func
    from datachain.lib.model_store import ModelStore

    class Signal(DataModel):
        name: str
        value: float

    class Parent(DataModel):
        signal: Signal

    def multiplier(name: str, val: float) -> Signal:
        return Signal(name=name, value=val * 2)

    def to_parent(signal: Signal) -> Parent:
        return Parent(signal=signal)

    chain = (
        dc.read_values(
            name=["a", "a", "b", "b", "b", "c"],
            val=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        )
        .map(signal=multiplier)
        .map(parent=to_parent)
        .order_by("signal.name")
        .group_by(
            cnt=func.count(),
            sum=func.sum("signal.value"),
            partition_by=["signal.name", "parent.signal.name"],
        )
        .select("signal.name", "parent.signal.name", "cnt", "sum")
    )

    serialized = chain.signals_schema.serialize()
    assert serialized["cnt"] == "int"
    assert serialized["sum"] == "float"
    assert "signal" in serialized
    assert "parent" in serialized
    assert "_custom_types" in serialized

    assert ModelStore.is_partial(chain.schema["signal"])
    assert ModelStore.is_partial(chain.schema["parent"])

    signal_type_name = serialized["signal"]
    parent_type_name = serialized["parent"]
    assert serialized["_custom_types"][signal_type_name]["fields"] == {"name": "str"}
    assert serialized["_custom_types"][parent_type_name]["fields"] == {
        "signal": signal_type_name
    }
    assert sorted(
        chain.to_records(),
        key=lambda row: (row["signal__name"], row["parent__signal__name"]),
    ) == [
        {
            "signal__name": "a",
            "parent__signal__name": "a",
            "cnt": 2,
            "sum": 6.0,
        },
        {
            "signal__name": "b",
            "parent__signal__name": "b",
            "cnt": 3,
            "sum": 24.0,
        },
        {
            "signal__name": "c",
            "parent__signal__name": "c",
            "cnt": 1,
            "sum": 12.0,
        },
    ]


def test_group_by_error(test_session):
    from datachain import func

    chain = dc.read_values(
        col1=["a", "a", "b", "b", "b", "c"],
        col2=[1, 2, 3, 4, 5, 6],
        session=test_session,
    )

    with pytest.raises(
        ValueError, match="At least one column should be provided for group_by"
    ):
        chain.group_by(partition_by="col1")

    with pytest.raises(
        DataChainColumnError,
        match="Column foo has type <class 'str'> but expected Func object",
    ):
        chain.group_by(foo="col2", partition_by="col1")

    with pytest.raises(
        SignalResolvingError, match="cannot resolve signal name 'col3': is not found"
    ):
        chain.group_by(foo=func.sum("col3"), partition_by="col1")

    with pytest.raises(
        SignalResolvingError, match="cannot resolve signal name 'col3': is not found"
    ):
        chain.group_by(foo=func.sum("col2"), partition_by="col3")


def test_group_by_expression_without_name_error(test_session):
    chain = dc.read_values(col2=[1, 2], session=test_session)

    with pytest.raises(
        DataChainParamsError,
        match=r"group_by\(\) cannot infer a name.*group_by\(name=expr\)",
    ):
        chain.group_by(func.sum("col2"))


@pytest.mark.parametrize(
    "arg",
    ["col2", C("col2"), C("col2") + 1, object()],
    ids=["str", "column", "column-expr", "object"],
)
def test_group_by_positional_argument_error(test_session, arg):
    chain = dc.read_values(col2=[1, 2], session=test_session)

    with pytest.raises(
        DataChainParamsError,
        match=r"group_by\(\) does not accept positional arguments.*partition_by=",
    ):
        chain.group_by(arg)


def test_group_by_case(test_session):
    from datachain import func

    ds = dc.read_values(
        col1=[1.0, 0.0, 3.2, 0.1, 5.9, -1.0],
        col2=[0.0, 6.1, -0.05, 3.7, 0.1, -3.0],
        session=test_session,
    ).group_by(
        col1=func.sum(func.case((C("col1") > 0.1, 1), else_=0)),
        col2=func.sum(func.case((C("col2") < 0.0, 1), else_=0)),
    )

    assert ds.signals_schema.serialize() == {
        "col1": "int",
        "col2": "int",
    }
    assert ds.to_records() == [
        {
            "col1": 3,
            "col2": 2,
        }
    ]


def test_group_by_accepts_labeled_expression_operand(test_session):
    chain = dc.read_values(
        num=[1, 2, 3],
        session=test_session,
    )

    result = chain.group_by(total=func.sum((C("num") + 1).label("x"))).to_records()

    assert result == [{"total": 9}]


def test_group_by_infers_type_for_labeled_multi_column_expression(test_session):
    chain = dc.read_values(
        a=[1, 2],
        b=[3, 4],
        session=test_session,
    )

    grouped = chain.group_by(total=func.sum((C("a") + C("b")).label("x")))

    assert grouped.signals_schema.serialize() == {"total": "int"}
    assert grouped.to_records() == [{"total": 10}]


def test_mutate_accepts_labeled_multi_column_expression(test_session):
    chain = dc.read_values(
        a=[1, 2],
        b=[3, 4],
        session=test_session,
    )

    mutated = chain.mutate(total=(C("a") + C("b")).label("x"))

    assert mutated.schema == {"a": int, "b": int, "total": int}
    assert sorted_dicts(mutated.to_records(), "a") == [
        {"a": 1, "b": 3, "total": 4},
        {"a": 2, "b": 4, "total": 6},
    ]


@pytest.mark.parametrize("desc", [True, False])
def test_window_functions(test_session, desc):
    from datachain import func

    window = func.window(partition_by="col1", order_by="col2", desc=desc)

    ds = dc.read_values(
        col1=["a", "a", "b", "b", "b", "c"],
        col2=[1, 2, 3, 4, 5, 6],
        session=test_session,
    ).mutate(
        row_number=func.row_number().over(window),
        rank=func.rank().over(window),
        dense_rank=func.dense_rank().over(window),
        first=func.first("col2").over(window),
    )

    assert ds.schema == {
        "col1": str,
        "col2": int,
        "row_number": int,
        "rank": int,
        "dense_rank": int,
        "first": int,
    }

    assert sorted_dicts(ds.to_records(), "col1", "col2") == sorted_dicts(
        [
            {
                "col1": "a",
                "col2": 1,
                "row_number": 2 if desc else 1,
                "rank": 2 if desc else 1,
                "dense_rank": 2 if desc else 1,
                "first": 2 if desc else 1,
            },
            {
                "col1": "a",
                "col2": 2,
                "row_number": 1 if desc else 2,
                "rank": 1 if desc else 2,
                "dense_rank": 1 if desc else 2,
                "first": 2 if desc else 1,
            },
            {
                "col1": "b",
                "col2": 3,
                "row_number": 3 if desc else 1,
                "rank": 3 if desc else 1,
                "dense_rank": 3 if desc else 1,
                "first": 5 if desc else 3,
            },
            {
                "col1": "b",
                "col2": 4,
                "row_number": 2,
                "rank": 2,
                "dense_rank": 2,
                "first": 5 if desc else 3,
            },
            {
                "col1": "b",
                "col2": 5,
                "row_number": 1 if desc else 3,
                "rank": 1 if desc else 3,
                "dense_rank": 1 if desc else 3,
                "first": 5 if desc else 3,
            },
            {
                "col1": "c",
                "col2": 6,
                "row_number": 1,
                "rank": 1,
                "dense_rank": 1,
                "first": 6,
            },
        ],
        "col1",
        "col2",
    )


def test_window_first_accepts_nested_func_operand(test_session):
    from datachain import func

    files = [
        File(source="s3://bucket", path="bee.txt", size=20),
        File(source="s3://bucket", path="ant.txt", size=10),
        File(source="s3://bucket", path="dog.csv", size=40),
        File(source="s3://bucket", path="cat.csv", size=30),
    ]
    window = func.window(partition_by="grp", order_by="file.size")

    ds = dc.read_values(
        grp=["x", "x", "y", "y"],
        file=files,
        session=test_session,
    ).mutate(
        first_stem=func.first(func.path.file_stem("file.path")).over(window),
    )

    assert ds.schema == {
        "grp": str,
        "file": File,
        "first_stem": str,
    }

    assert sorted(
        (grp, file.path, first_stem)
        for grp, file, first_stem in ds.to_list("grp", "file", "first_stem")
    ) == [
        ("x", "ant.txt", "ant"),
        ("x", "bee.txt", "ant"),
        ("y", "cat.csv", "cat"),
        ("y", "dog.csv", "cat"),
    ]


def test_window_error(test_session):
    from datachain import func

    window = func.window(partition_by="col1", order_by="col2")

    chain = dc.read_values(
        col1=["a", "a", "b", "b", "b", "c"],
        col2=[1, 2, 3, 4, 5, 6],
        session=test_session,
    )

    with pytest.raises(
        DataChainParamsError,
        match=re.escape(
            "Window function first() requires over() clause with a window spec",
        ),
    ):
        chain.mutate(first=func.first("col2"))

    with pytest.raises(
        DataChainParamsError,
        match=re.escape(
            "any_value() doesn't support window (over())",
        ),
    ):
        chain.mutate(first=func.any_value("col2").over(window))


def test_window_with_column_element(test_session):
    from datachain import func

    files = [
        File(source="s3://bucket", path="a.txt", size=50),
        File(source="s3://bucket", path="b.txt", size=75),
        File(source="s3://bucket", path="c.txt", size=150),
    ]
    window = func.window(
        partition_by=dc.C("file.size") // 100,
        order_by="file.size",
    )
    ds = dc.read_values(file=files, session=test_session).mutate(
        rn=func.row_number().over(window),
    )

    assert ds.schema == {"file": File, "rn": int}

    # a.txt(50) and b.txt(75) are in bucket 0, c.txt(150) is in bucket 1
    path_to_rn = {f.path: rn for f, rn in ds.to_list("file", "rn")}
    assert path_to_rn["a.txt"] == 1
    assert path_to_rn["b.txt"] == 2
    assert path_to_rn["c.txt"] == 1


def test_delete_dataset_version(test_session):
    name = "numbers"
    dc.read_values(num=[1, 2, 3], session=test_session).save(name, version="1.0.0")
    dc.read_values(num=[1, 2, 3], session=test_session).save(name, version="2.0.0")

    dc.delete_dataset(name, version="1.0.0", session=test_session)

    ds = dc.datasets(column="dataset", session=test_session)
    datasets = [d for d in ds.to_values("dataset") if d.name == name]
    assert len(datasets) == 1
    assert datasets[0].version == "2.0.0"


def test_delete_dataset_latest_version(test_session):
    name = "numbers"
    dc.read_values(num=[1, 2, 3], session=test_session).save(name, version="1.0.0")
    dc.read_values(num=[1, 2, 3], session=test_session).save(name, version="2.0.0")

    dc.delete_dataset(name, session=test_session)

    ds = dc.datasets(column="dataset", session=test_session)
    datasets = [d for d in ds.to_values("dataset") if d.name == name]
    assert len(datasets) == 1
    assert datasets[0].version == "1.0.0"


def test_delete_dataset_only_version(test_session):
    name = "numbers"
    dc.read_values(num=[1, 2, 3], session=test_session).save(name, version="1.0.0")

    dc.delete_dataset(name, session=test_session)

    ds = dc.datasets(column="dataset", session=test_session)
    datasets = [d for d in ds.to_values("dataset") if d.name == name]
    assert len(datasets) == 0


def test_delete_dataset_missing_version(test_session):
    name = "numbers"
    dc.read_values(num=[1, 2, 3], session=test_session).save(name, version="1.0.0")
    dc.read_values(num=[1, 2, 3], session=test_session).save(name, version="2.0.0")

    with pytest.raises(DatasetInvalidVersionError):
        dc.delete_dataset(name, version="5.0.0", session=test_session)


def test_delete_dataset_versions_all(test_session):
    name = "numbers"
    dc.read_values(num=[1, 2, 3], session=test_session).save(name, version="1.0.0")
    dc.read_values(num=[1, 2, 3], session=test_session).save(name, version="2.0.0")

    dc.delete_dataset(name, force=True, session=test_session)

    ds = dc.datasets(column="dataset", session=test_session)
    datasets = [d for d in ds.to_values("dataset") if d.name == name]
    assert len(datasets) == 0


@pytest.mark.parametrize("force", (True, False))
@pytest.mark.parametrize("is_studio", (False,))
@skip_if_not_sqlite
def test_delete_dataset_from_studio(test_session, studio_token, requests_mock, force):
    requests_mock.delete(f"{STUDIO_URL}/api/datachain/datasets", json={"ok": True})
    dc.delete_dataset(
        "dev.animals.cats",
        version="1.0.0",
        force=force,
        studio=True,
        session=test_session,
    )


@pytest.mark.parametrize("is_studio", (False,))
@skip_if_not_sqlite
def test_delete_dataset_from_studio_not_found(
    test_session, studio_token, requests_mock
):
    error_message = "Dataset cats not found"
    requests_mock.delete(
        f"{STUDIO_URL}/api/datachain/datasets",
        json={"message": error_message},
        status_code=404,
    )
    with pytest.raises(Exception) as exc_info:
        dc.delete_dataset(
            "dev.animals.cats", version="1.0.0", studio=True, session=test_session
        )

    assert str(exc_info.value) == error_message


def test_delete_dataset_cached_from_studio(
    test_session, project, studio_token, requests_mock
):
    ds_full_name = f"{project.namespace.name}.{project.name}.fibonacci"
    dc.read_values(fib=[1, 1, 2, 3, 5, 8], session=test_session).save(ds_full_name)

    error_message = f"Dataset {ds_full_name} not found"
    requests_mock.get(
        f"{STUDIO_URL}/api/datachain/datasets/info",
        json={"message": error_message},
        status_code=404,
    )

    dc.delete_dataset(ds_full_name)

    with pytest.raises(DatasetNotFoundError):
        dc.read_dataset(name=ds_full_name)


@pytest.mark.parametrize(
    "update_version,versions",
    [
        ("patch", ["1.0.0", "1.0.1", "1.0.2"]),
        ("minor", ["1.0.0", "1.1.0", "1.2.0"]),
        ("major", ["1.0.0", "2.0.0", "3.0.0"]),
    ],
)
def test_update_versions(test_session, update_version, versions, ignore_checkpoints):
    ds_name = "fibonacci"
    chain = dc.read_values(fib=[1, 1, 2, 3, 5, 8], session=test_session)
    chain.save(ds_name, update_version=update_version)
    chain.save(ds_name, update_version=update_version)
    chain.save(ds_name, update_version=update_version)
    assert sorted(
        [
            ds.version
            for ds in dc.datasets(column="dataset", session=test_session).to_values(
                "dataset"
            )
        ]
    ) == sorted(versions)


def test_update_versions_mix_major_minor_patch(test_session, ignore_checkpoints):
    ds_name = "fibonacci"
    chain = dc.read_values(fib=[1, 1, 2, 3, 5, 8], session=test_session)
    chain.save(ds_name)
    chain.save(ds_name, update_version="patch")
    chain.save(ds_name, update_version="minor")
    chain.save(ds_name, update_version="major")
    chain.save(ds_name, update_version="minor")
    chain.save(ds_name, update_version="patch")
    chain.save(ds_name)
    chain.save(ds_name, version="3.0.0")
    assert sorted(
        [
            ds.version
            for ds in dc.datasets(column="dataset", session=test_session).to_values(
                "dataset"
            )
        ]
    ) == sorted(
        [
            "1.0.0",
            "1.0.1",
            "1.1.0",
            "2.0.0",
            "2.1.0",
            "2.1.1",
            "2.1.2",
            "3.0.0",
        ]
    )


def test_update_versions_wrong_value(test_session):
    ds_name = "fibonacci"
    chain = dc.read_values(fib=[1, 1, 2, 3, 5, 8], session=test_session)
    chain.save(ds_name)
    with pytest.raises(ValueError) as excinfo:
        chain.save(ds_name, update_version="wrong")

    assert str(excinfo.value) == (
        "update_version must be one of ['major', 'minor', 'patch']"
    )


def test_from_dataset_version_int_backward_compatible(test_session):
    ds_name = "numbers"
    dc.read_values(nums=[1], session=test_session).save(ds_name, version="1.0.0")
    dc.read_values(nums=[2], session=test_session).save(ds_name, version="1.0.1")
    dc.read_values(nums=[3], session=test_session).save(ds_name, version="2.0.0")
    dc.read_values(nums=[4], session=test_session).save(ds_name, version="2.1.0")
    dc.read_values(nums=[5], session=test_session).save(ds_name, version="2.1.2")
    dc.read_values(nums=[6], session=test_session).save(ds_name, version="3.0.0")

    assert dc.read_dataset(ds_name, version=1).to_values("nums") == [2]
    assert dc.read_dataset(ds_name, version=2).to_values("nums") == [5]
    assert dc.read_dataset(ds_name, version=3).to_values("nums") == [6]
    assert dc.read_dataset(ds_name, version="1.0.0").to_values("nums") == [1]
    with pytest.raises(DatasetVersionNotFoundError):
        dc.read_dataset(ds_name, version=5)


def test_wrong_semver_format(test_session):
    dc.read_values(fib=[1, 1, 2, 3, 5, 8], session=test_session).save("fibonacci")
    with pytest.raises(ValueError) as excinfo:
        dc.read_dataset("fibonacci").save("fibonacci", version="1.0")
    assert str(excinfo.value) == (
        "Invalid version. It should be in format: <major>.<minor>.<patch> where"
        " each version part is positive integer"
    )


def test_semver_preview_ok(test_session):
    ds_name = "numbers"
    dc.read_values(num=[1, 2], session=test_session).save(ds_name)
    dc.read_values(num=[3, 4], session=test_session).save(ds_name)

    dataset = test_session.catalog.get_dataset(
        ds_name,
        versions=["1.0.0", "1.0.1"],
        include_preview=True,
    )
    assert sorted([p["num"] for p in dataset.get_version("1.0.0").preview]) == [1, 2]
    assert sorted([p["num"] for p in dataset.get_version("1.0.1").preview]) == [3, 4]


@pytest.mark.parametrize("is_studio", [True, False])
def test_save_to_default_project(test_session, is_studio, studio_job):
    catalog = test_session.catalog
    ds_name = "fibonacci"
    dc.read_values(fib=[1, 1, 2, 3, 5, 8], session=test_session).save(ds_name)
    ds = dc.read_dataset(name=ds_name)
    assert ds.dataset.project == catalog.metastore.default_project


@pytest.mark.parametrize("is_studio", [True, False])
def test_save_to_default_project_with_read_storage(
    tmp_dir, test_session, is_studio, studio_job
):
    catalog = test_session.catalog
    ds_name = "parquet_ds"

    df = pd.DataFrame(DF_DATA)
    df.to_parquet(tmp_dir / "df.parquet")

    uri = tmp_dir.as_uri()
    dc.read_storage(uri, session=test_session).save(ds_name)

    ds = dc.read_dataset(name=ds_name)
    assert ds.dataset.project == catalog.metastore.default_project


@pytest.mark.parametrize("is_studio", [True])
@pytest.mark.parametrize("use_settings", (False,))
@pytest.mark.parametrize("project_created_upfront", (False,))
def test_save_to_non_default_namespace_and_project(
    test_session, is_studio, studio_job, use_settings, project_created_upfront
):
    catalog = test_session.catalog
    if project_created_upfront:
        catalog.metastore.create_project("dev", "numbers")

    ds = dc.read_values(fib=[1, 1, 2, 3, 5, 8], session=test_session)
    if use_settings:
        ds = ds.settings(namespace="dev", project="numbers").save("fibonacci")
    else:
        ds = ds.save("dev.numbers.fibonacci")

    ds = dc.read_dataset(name="dev.numbers.fibonacci")
    assert ds.dataset.project == catalog.metastore.get_project("numbers", "dev")
    assert ds.dataset.name == "fibonacci"
    assert ds.dataset.full_name == "dev.numbers.fibonacci"

    with pytest.raises(DatasetNotFoundError):
        # dataset is not in default namespace / project
        dc.read_dataset(name="fibonacci")


def test_dataset_not_found_in_default_project(test_session, no_studio_dataset):
    with pytest.raises(DatasetNotFoundError):
        dc.read_dataset("fibonacci")


@pytest.mark.parametrize("is_studio", [True])
@pytest.mark.parametrize("project_created", (True, False))
def test_dataset_not_found_in_non_default_project(
    test_session, is_studio, studio_job, project_created
):
    if project_created:
        test_session.catalog.metastore.create_project("dev", "numbers")
    with pytest.raises(DatasetNotFoundError) as excinfo:
        dc.read_dataset("dev.numbers.fibonacci")
    assert str(excinfo.value) == (
        "Dataset fibonacci not found in namespace dev and project numbers"
    )


@pytest.mark.parametrize("is_studio", [True])
@pytest.mark.parametrize("use_settings", (True, False))
@pytest.mark.parametrize("project_created_upfront", (True, False))
def test_save_specify_only_non_default_project(
    test_session, is_studio, studio_job, use_settings, project_created_upfront
):
    catalog = test_session.catalog
    default_namespace_name = catalog.metastore.default_namespace_name

    if project_created_upfront:
        catalog.metastore.create_project(
            default_namespace_name, "numbers", validate=False
        )

    ds = dc.read_values(fib=[1, 1, 2, 3, 5, 8], session=test_session)
    if use_settings:
        ds = ds.settings(project="numbers").save("fibonacci")
    else:
        ds = ds.save("numbers.fibonacci")

    ds = dc.read_dataset(name="numbers.fibonacci")
    assert ds.dataset.project == catalog.metastore.get_project(
        "numbers", default_namespace_name
    )
    assert ds.dataset.name == "fibonacci"
    assert ds.dataset.full_name == (f"{default_namespace_name}.numbers.fibonacci")

    with pytest.raises(DatasetNotFoundError):
        # dataset is not in default namespace / project
        dc.read_dataset(name="fibonacci")


@pytest.mark.parametrize("is_studio", [True])
@pytest.mark.parametrize(
    (
        "ds_name_namespace,ds_name_project,"
        "settings_namespace,settings_project,"
        "env_namespace,env_project,"
        "result_ds_namespace,result_ds_project"
    ),
    [
        ("n3", "p3", "n2", "p2", "n1", "p1", "n3", "p3"),
        ("", "", "n2", "p2", "n1", "p1", "n2", "p2"),
        ("", "", "", "", "n1", "p1", "n1", "p1"),
        ("", "", "", "", "n5", "n1.p1", "n1", "p1"),
        ("", "", "", "", "", "n1.p1", "n1", "p1"),
        ("", "", "", "", "", "n5.p5", "n5", "p5"),
        ("n3", "p3", "n2", "p2", "", "", "n3", "p3"),
        ("n3", "p3", "", "", "", "", "n3", "p3"),
        ("n3", "p3", "", "", "n1", "p1", "n3", "p3"),
        ("", "", "", "", "", "", "", ""),
    ],
)
def test_save_all_ways_to_set_project(
    test_session,
    is_studio,
    studio_job,
    monkeypatch,
    ds_name_namespace,
    ds_name_project,
    settings_namespace,
    settings_project,
    env_namespace,
    env_project,
    result_ds_namespace,
    result_ds_project,
):
    def _full_name(namespace, project, name) -> str:
        if namespace and project:
            return f"{namespace}.{project}.{name}"
        return name

    metastore = test_session.catalog.metastore
    ds_name = "numbers"

    monkeypatch.setenv("DATACHAIN_NAMESPACE", env_namespace)
    monkeypatch.setenv("DATACHAIN_PROJECT", env_project)

    if not result_ds_namespace and not result_ds_project:
        # special case when nothing is defined - we set default ones
        result_ds_namespace = metastore.default_namespace_name
        result_ds_project = metastore.default_project_name

    ds = (
        dc.read_values(num=[1, 2, 3, 4], session=test_session)
        .settings(namespace=settings_namespace, project=settings_project)
        .save(_full_name(ds_name_namespace, ds_name_project, ds_name))
    )

    assert ds.dataset.project == metastore.get_project(
        result_ds_project, result_ds_namespace
    )
    dc.read_dataset(_full_name(result_ds_namespace, result_ds_project, ds_name))


@pytest.mark.parametrize("is_studio", [True])
@pytest.mark.parametrize(
    (
        "ds_name_namespace,ds_name_project,"
        "settings_namespace,settings_project,"
        "env_namespace,env_project,"
        "error"
    ),
    [
        ("n3.n3", "p3", "n2", "p2", "n1", "p1", InvalidDatasetNameError),
        ("n3", "p3.p3", "n2", "p2", "n1", "p1", InvalidDatasetNameError),
        ("", "", "n2.n2", "p2", "n1", "p1", InvalidNamespaceNameError),
        ("", "", "n2", "p2.p2", "n1", "p1", InvalidProjectNameError),
        ("", "", "", "", "n1.n1", "p1", InvalidNamespaceNameError),
        ("", "", "", "", "n1", "p1.p1.p1", InvalidProjectNameError),
    ],
)
def test_save_all_ways_to_set_project_invalid_name(
    test_session,
    studio_job,
    monkeypatch,
    ds_name_namespace,
    ds_name_project,
    settings_namespace,
    settings_project,
    env_namespace,
    env_project,
    error,
):
    def _full_name(namespace, project, name) -> str:
        if namespace and project:
            return f"{namespace}.{project}.{name}"
        return name

    ds_name = "numbers"

    monkeypatch.setenv("DATACHAIN_NAMESPACE", env_namespace)
    monkeypatch.setenv("DATACHAIN_PROJECT", env_project)

    with pytest.raises(error):
        (
            dc.read_values(num=[1, 2, 3, 4], session=test_session)
            .settings(namespace=settings_namespace, project=settings_project)
            .save(_full_name(ds_name_namespace, ds_name_project, ds_name))
        )


@pytest.mark.parametrize("is_studio", [False])
@skip_if_not_sqlite
def test_save_create_project_not_allowed(test_session, is_studio):
    with pytest.raises(ProjectCreateNotAllowedError):
        dc.read_values(fib=[1, 1, 2, 3, 5, 8], session=test_session).save(
            "dev.numbers.fibonacci"
        )


@pytest.mark.parametrize("is_studio", [True])
def test_save_in_memory_in_studio_to_new_project_raises(is_studio):
    chain = dc.read_values(x=[1], in_memory=True)
    with pytest.raises(ProjectCreateNotAllowedError, match="not allowed in memory"):
        chain.save("team.proj.d")


@pytest.mark.parametrize("is_studio", [True])
def test_save_in_memory_in_studio_to_personal_namespace_raises(is_studio):
    chain = dc.read_values(x=[1], in_memory=True)
    with pytest.raises(ProjectCreateNotAllowedError, match="not allowed in memory"):
        chain.save("@ivan.default.d")


@pytest.mark.parametrize("is_studio", [True])
def test_move_dataset_in_memory_in_studio_to_new_project_raises(is_studio):
    dc.read_values(x=[1], in_memory=True).save("d")
    with pytest.raises(ProjectNotFoundError):
        dc.move_dataset("d", "team.proj.d", in_memory=True)


def test_save_regenerates_sys_ids_with_order_by(test_session):
    """save() regenerates sys__id when chain has order_by to preserve row order."""
    dc.read_values(num=[3, 1, 2], session=test_session).save("source")

    dc.read_dataset("source", session=test_session).order_by("num").save("sorted")

    result = dc.read_dataset("sorted", session=test_session).to_list("num")
    assert result == [(1,), (2,), (3,)]


def test_save_raises_in_ephemeral_mode(test_session):
    chain = dc.read_values(num=[1, 2, 3], session=test_session).settings(ephemeral=True)

    with pytest.raises(RuntimeError, match="Cannot save datasets in ephemeral mode"):
        chain.save("should_fail")


def test_job_property_raises_in_ephemeral_mode(test_session):
    chain = dc.read_values(num=[1, 2, 3], session=test_session).settings(ephemeral=True)

    with pytest.raises(RuntimeError, match="Cannot access job in ephemeral mode"):
        chain.job  # noqa: B018


def test_agg_partition_by_string_notation(test_session):
    """Test that agg method supports string notation for partition_by."""

    class _ImageGroup(BaseModel):
        name: str
        size: int

    def func(key, val) -> Iterator[tuple[File, _ImageGroup]]:
        n = "-".join(key)
        v = sum(val)
        yield File(path=n), _ImageGroup(name=n, size=v)

    keys = ["n1", "n2", "n1"]
    values = [1, 5, 9]

    # Test using string notation (NEW functionality)
    ds = dc.read_values(key=keys, val=values, session=test_session).agg(
        x=func,
        partition_by="key",  # String notation instead of C("key")
    )

    assert ds.order_by("x_1.name").to_values("x_1.name") == ["n1-n1", "n2"]
    assert ds.order_by("x_1.size").to_values("x_1.size") == [5, 10]


def test_agg_partition_by_string_sequence(test_session):
    """Test that agg method supports sequence of strings for partition_by."""

    class _ImageGroup(BaseModel):
        name: str
        size: int

    def func(key1, key2, val) -> Iterator[tuple[File, _ImageGroup]]:
        n = f"{key1[0]}-{key2[0]}"
        v = sum(val)
        yield File(path=n), _ImageGroup(name=n, size=v)

    key1_values = ["a", "a", "b"]
    key2_values = ["x", "y", "x"]
    values = [1, 5, 9]

    # Test using sequence of strings (NEW functionality)
    ds = dc.read_values(
        key1=key1_values, key2=key2_values, val=values, session=test_session
    ).agg(
        x=func,
        partition_by=["key1", "key2"],  # Sequence of strings
    )

    result_names = ds.order_by("x_1.name").to_values("x_1.name")
    result_sizes = ds.order_by("x_1.size").to_values("x_1.size")

    # Should have 3 partitions: (a,x), (a,y), (b,x)
    assert len(result_names) == 3
    assert len(result_sizes) == 3


def test_column_compute(test_session):
    """Test that sum, avg, min and max chain functions works correctly."""

    class Signal1(DataModel):
        i3: int
        f3: float
        s3: str

    class Signal2(DataModel):
        i2: int
        f2: float
        s2: str
        signal: Signal1

    i1 = [1, 2, 3, 4, 5]
    f1 = [0.5, 1.0, 1.5, 2.0, 2.5]
    s1 = ["a", "b", "c", "d", "e"]
    signals = [
        Signal2(
            i2=i * 2,
            f2=f * 2,
            s2=s * 2,
            signal=Signal1(
                i3=i * 3,
                f3=f * 3.0,
                s3=s * 3,
            ),
        )
        for i, f, s in zip(i1, f1, s1, strict=False)
    ]

    chain = dc.read_values(
        i1=i1,
        f1=f1,
        s1=s1,
        signals=signals,
        session=test_session,
    )

    assert chain.sum("i1") == 15
    assert chain.sum("f1") == 7.5
    assert chain.sum("signals.i2") == 30
    assert chain.sum("signals.f2") == 15.0
    assert chain.sum("signals.signal.i3") == 45
    assert chain.sum("signals.signal.f3") == 22.5

    assert chain.avg("i1") == 3
    assert chain.avg("f1") == 1.5
    assert chain.avg("signals.i2") == 6
    assert chain.avg("signals.f2") == 3.0
    assert chain.avg("signals.signal.i3") == 9
    assert chain.avg("signals.signal.f3") == 4.5

    assert chain.min("i1") == 1
    assert chain.min("f1") == 0.5
    assert chain.min("s1") == "a"
    assert chain.min("signals.i2") == 2
    assert chain.min("signals.f2") == 1.0
    assert chain.min("signals.s2") == "aa"
    assert chain.min("signals.signal.i3") == 3
    assert chain.min("signals.signal.f3") == 1.5
    assert chain.min("signals.signal.s3") == "aaa"

    assert chain.max("i1") == 5
    assert chain.max("f1") == 2.5
    assert chain.max("s1") == "e"
    assert chain.max("signals.i2") == 10
    assert chain.max("signals.f2") == 5.0
    assert chain.max("signals.s2") == "ee"
    assert chain.max("signals.signal.i3") == 15
    assert chain.max("signals.signal.f3") == 7.5
    assert chain.max("signals.signal.s3") == "eee"


def test_delete_dataset_and_create_with_same_name(test_session):
    chain = dc.read_values(num=[1, 2, 3], session=test_session)
    chain.save("nums", version="1.0.0")
    dc.delete_dataset("nums", force=True, session=test_session)
    assert "nums" not in dc.datasets(session=test_session).to_values("name")
    # Removed semver is reserved; auto-bump claims the next slot.
    new_chain = chain.save("nums")
    assert "nums" in dc.datasets(session=test_session).to_values("name")
    assert new_chain.dataset.latest_version == "1.0.1"


def test_union_does_not_break_schema_order(test_session):
    class Meta(BaseModel):
        name: str
        count: int

    def add_file(key) -> File:
        return File(path="")

    def add_meta(file) -> Meta:
        return Meta(name="meta", count=10)

    keys = ["a", "b", "c", "d"]
    values = [3, 3, 3, 3]

    (
        dc.read_values(key=keys, val=values, session=test_session)
        .map(file=add_file)
        .map(meta=add_meta)
        .save("ds1")
    )
    (
        dc.read_values(key=keys, val=values, session=test_session)
        .map(file=add_file)
        .map(meta=add_meta)
        .save("ds2")
    )

    (
        dc.read_dataset("ds1", session=test_session)
        .union(dc.read_dataset("ds2", session=test_session))
        .save("union")
    )

    dat = test_session.catalog.get_dataset("union", versions=["1.0.0"])
    assert list(dat.versions[0].schema.keys()) == [
        "key",
        "val",
        "file__source",
        "file__path",
        "file__size",
        "file__version",
        "file__etag",
        "file__is_latest",
        "file__last_modified",
        "file__location",
        "file__md5",
        "file__is_deleted",
        "meta__name",
        "meta__count",
    ]


class BoundaryCounter:
    def __init__(self):
        self.count = 0

    def assert_count(self, expected):
        assert self.count == expected


@pytest.fixture
def boundary_counter(monkeypatch):
    counter = BoundaryCounter()
    original = query_dataset.QueryState.emit_boundary

    def emit_boundary_spy(self, query_generator):
        counter.count += 1
        return original(self, query_generator)

    monkeypatch.setattr(query_dataset.QueryState, "emit_boundary", emit_boundary_spy)
    return counter


@pytest.mark.parametrize(
    "build_chain",
    [
        pytest.param(
            lambda session: dc.read_values(numbers=[1, 2, 3], session=session).filter(
                C("numbers") > 1
            ),
            id="filter",
        ),
        pytest.param(
            lambda session: dc.read_values(numbers=[1, 2, 3], session=session).order_by(
                "numbers"
            ),
            id="order-by",
        ),
        pytest.param(
            lambda session: (
                dc.read_values(numbers=[1, 2, 3], session=session)
                .order_by("numbers")
                .limit(2)
            ),
            id="limit",
        ),
        pytest.param(
            lambda session: (
                dc.read_values(numbers=[1, 2, 3], session=session)
                .order_by("numbers")
                .offset(1)
            ),
            id="offset",
        ),
        pytest.param(
            lambda session: (
                dc.read_values(numbers=[1, 1, 2], session=session)
                .filter(C("numbers") > 1)
                .distinct("numbers")
            ),
            id="distinct-after-filter",
        ),
        pytest.param(
            lambda session: (
                dc.read_values(
                    category=["A", "A", "B"],
                    value=[1, 2, 3],
                    session=session,
                )
                .filter(C("value") > 1)
                .group_by(total=func.sum("value"), partition_by="category")
            ),
            id="group-by-after-filter",
        ),
    ],
)
def test_state_boundaries_not_emitted_when_unneeded(
    test_session, boundary_counter, build_chain
):
    assert build_chain(test_session).count()
    boundary_counter.assert_count(0)


def test_filter_after_group_by(test_session, boundary_counter):
    chain = dc.read_values(
        category=["A", "A", "B", "B", "C"],
        value=[1, 2, 3, 4, 5],
        session=test_session,
    )
    grouped = chain.group_by(total=func.sum("value"), partition_by="category")
    # filter must operate on the group-by output, not the underlying rows
    result = grouped.filter(C("total") > 3).to_records()
    rows = sorted((r["category"], r["total"]) for r in result)
    assert rows == [("B", 7), ("C", 5)]
    boundary_counter.assert_count(1)


def test_filter_after_distinct_then_group_by(test_session, boundary_counter):
    chain = dc.read_values(
        path=["a", "b", "c", "d"],
        session_id=["s1", "s1", "s2", "s3"],
        position=[1, 1, 1, 1],
        session=test_session,
    )
    grouped = chain.distinct("path").group_by(
        cnt=func.count(),
        partition_by=("session_id", "position"),
    )

    rows = sorted(
        (r["session_id"], r["position"], r["cnt"])
        for r in grouped.filter(C("cnt") > 1).to_records()
    )
    assert rows == [("s1", 1, 2)]
    boundary_counter.assert_count(1)


def test_filter_after_limit(test_session, boundary_counter):
    chain = dc.read_values(numbers=[1, 2, 3, 4, 5], session=test_session).order_by(
        "numbers"
    )
    # Take first 3, then filter -- filter must apply to the limited 3 rows
    result = sorted(chain.limit(3).filter(C("numbers") > 1).to_values("numbers"))
    assert result == [2, 3]
    boundary_counter.assert_count(1)


def test_filter_after_offset(test_session, boundary_counter):
    chain = dc.read_values(numbers=[1, 2, 3, 4, 5], session=test_session).order_by(
        "numbers"
    )
    # Skip first 2 -> [3, 4, 5], then filter on the materialized rows. If the
    # filter is pushed below the offset, the offset would drop all filtered rows.
    result = chain.offset(2).filter(C("numbers") > 3).to_values("numbers")
    assert result == [4, 5]
    boundary_counter.assert_count(1)


def test_filter_after_distinct(test_session, boundary_counter):
    chain = dc.read_values(
        numbers=[1, 1, 2, 2, 3, 3, 4],
        session=test_session,
    )
    # distinct -> {1,2,3,4}; filter > 2 -> {3,4}
    result = sorted(
        chain.distinct("numbers").filter(C("numbers") > 2).to_values("numbers")
    )
    assert result == [3, 4]
    boundary_counter.assert_count(1)


def test_order_by_after_limit(test_session, boundary_counter):
    chain = dc.read_values(numbers=[5, 4, 3, 2, 1], session=test_session).order_by(
        "numbers"
    )
    # limit takes [1,2,3], reorder desc -> [3,2,1]
    result = chain.limit(3).order_by(C("numbers").desc()).to_values("numbers")
    assert list(result) == [3, 2, 1]
    boundary_counter.assert_count(1)


def test_order_by_after_offset(test_session, boundary_counter):
    chain = dc.read_values(numbers=[1, 2, 3, 4, 5], session=test_session).order_by(
        "numbers"
    )
    # skip 2 -> [3, 4, 5], reorder desc -> [5, 4, 3]
    result = chain.offset(2).order_by(C("numbers").desc()).to_values("numbers")
    assert list(result) == [5, 4, 3]
    boundary_counter.assert_count(1)


def test_shuffle_after_limit_preserves_boundary_state(test_session, boundary_counter):
    chain = dc.read_values(numbers=[1, 2, 3, 4, 5], session=test_session).order_by(
        "numbers"
    )
    # shuffle inserts RegenerateSystemColumns before order_by("sys.rand"). If
    # that no-op step resets state, the shuffle order_by misses the boundary
    # after limit and the final filter is pushed below the limit.
    result = sorted(
        chain.limit(3).shuffle().filter(C("numbers") > 1).to_values("numbers")
    )
    assert result == [2, 3]
    boundary_counter.assert_count(1)


def test_shuffle_after_group_by_resets_boundary_state(test_session, boundary_counter):
    chain = dc.read_values(
        category=["A", "A", "B", "B", "C"],
        value=[1, 2, 3, 4, 5],
        session=test_session,
    )
    grouped = chain.group_by(total=func.sum("value"), partition_by="category")

    # group_by drops system columns, so shuffle regenerates them by wrapping the
    # grouped query. That materializes the grouped state, so the later filter
    # should not need an additional emitted boundary.
    rows = sorted(
        (r["category"], r["total"])
        for r in grouped.shuffle().filter(C("total") > 3).to_records()
    )
    assert rows == [("B", 7), ("C", 5)]
    boundary_counter.assert_count(0)


def test_limit_after_limit(test_session, boundary_counter):
    chain = dc.read_values(numbers=[1, 2, 3, 4, 5], session=test_session).order_by(
        "numbers"
    )
    # Adjacent limits coalesce at the DatasetQuery level.
    result = list(chain.limit(4).limit(2).to_values("numbers"))
    assert result == [1, 2]
    boundary_counter.assert_count(0)


def test_limit_after_limit_with_intervening_offset(test_session, boundary_counter):
    chain = dc.read_values(numbers=[1, 2, 3, 4, 5], session=test_session).order_by(
        "numbers"
    )
    # The intervening offset prevents DatasetQuery.limit() from coalescing the two
    # limits, so this exercises the planner's stacked-limit boundary.
    result = list(chain.limit(4).offset(0).limit(2).to_values("numbers"))
    assert result == [1, 2]
    boundary_counter.assert_count(1)


def test_offset_after_limit(test_session, boundary_counter):
    chain = dc.read_values(numbers=[1, 2, 3, 4, 5], session=test_session).order_by(
        "numbers"
    )
    # ``.limit(N).offset(M)`` and ``.offset(M).limit(N)`` combine into a
    # single ``LIMIT N OFFSET M`` -> skip M, take next N. With [1..5],
    # limit 4 offset 2 -> skip 2, take next 4 -> [3, 4, 5].
    result = list(chain.limit(4).offset(2).to_values("numbers"))
    assert result == [3, 4, 5]
    boundary_counter.assert_count(0)


def test_limit_after_offset(test_session, boundary_counter):
    chain = dc.read_values(numbers=[1, 2, 3, 4, 5], session=test_session).order_by(
        "numbers"
    )
    # ``.offset(1).limit(2)`` combines into ``LIMIT 2 OFFSET 1`` -> [2, 3].
    result = list(chain.offset(1).limit(2).to_values("numbers"))
    assert result == [2, 3]
    boundary_counter.assert_count(0)


def test_offset_after_offset(test_session, boundary_counter):
    chain = dc.read_values(numbers=[1, 2, 3, 4, 5], session=test_session).order_by(
        "numbers"
    )
    # first offset -> [2, 3, 4, 5], second offset -> [4, 5]
    result = list(chain.offset(1).offset(2).to_values("numbers"))
    assert result == [4, 5]
    boundary_counter.assert_count(1)


def test_distinct_after_limit(test_session, boundary_counter):
    chain = dc.read_values(
        numbers=[1, 1, 2, 2, 3, 3, 4, 4],
        session=test_session,
    ).order_by("numbers")
    # limit 4 -> [1,1,2,2], distinct -> {1,2}
    result = sorted(chain.limit(4).distinct("numbers").to_values("numbers"))
    assert result == [1, 2]
    boundary_counter.assert_count(1)


def test_distinct_after_offset(test_session, boundary_counter):
    chain = dc.read_values(
        numbers=[1, 1, 2, 2, 3, 3],
        session=test_session,
    ).order_by("numbers")
    # offset 2 -> [2, 2, 3, 3], distinct -> {2, 3}
    result = sorted(chain.offset(2).distinct("numbers").to_values("numbers"))
    assert result == [2, 3]
    boundary_counter.assert_count(1)


def test_group_by_after_limit(test_session, boundary_counter):
    chain = dc.read_values(
        category=["A", "A", "B", "B", "C"],
        value=[1, 2, 3, 4, 5],
        session=test_session,
    ).order_by("value")
    # take first 4 ordered by value -> A=1, A=2, B=3, B=4 -> group: A=3, B=7
    grouped = chain.limit(4).group_by(total=func.sum("value"), partition_by="category")
    rows = sorted((r["category"], r["total"]) for r in grouped.to_records())
    assert rows == [("A", 3), ("B", 7)]
    boundary_counter.assert_count(0)


def test_group_by_after_offset(test_session, boundary_counter):
    chain = dc.read_values(
        category=["A", "A", "B", "B", "C"],
        value=[1, 2, 3, 4, 5],
        session=test_session,
    ).order_by("value")
    # skip first row ordered by value -> A=2, B=3, B=4, C=5
    grouped = chain.offset(1).group_by(total=func.sum("value"), partition_by="category")
    rows = sorted((r["category"], r["total"]) for r in grouped.to_records())
    assert rows == [("A", 2), ("B", 7), ("C", 5)]
    boundary_counter.assert_count(0)


def test_group_by_after_group_by(test_session, boundary_counter):
    chain = dc.read_values(
        category=["A", "A", "B", "B", "C"],
        value=[1, 2, 3, 4, 5],
        session=test_session,
    )
    inner = chain.group_by(total=func.sum("value"), partition_by="category")
    # second group_by aggregates over the per-category totals: 3 + 7 + 5 = 15
    outer = inner.group_by(grand=func.sum("total"))
    rows = list(outer.to_values("grand"))
    assert rows == [15]
    boundary_counter.assert_count(0)


def test_distinct_after_group_by(test_session, boundary_counter):
    chain = dc.read_values(
        category=["A", "B", "C"],
        value=[1, 1, 2],
        session=test_session,
    )
    grouped = chain.group_by(total=func.sum("value"), partition_by="category")

    result = sorted(grouped.distinct("total").to_values("total"))

    assert result == [1, 2]
    boundary_counter.assert_count(1)


def test_filter_after_group_by_then_limit(test_session, boundary_counter):
    chain = dc.read_values(
        category=["A", "A", "B", "B", "C", "C", "D"],
        value=[1, 2, 3, 4, 5, 6, 7],
        session=test_session,
    )
    # group sums: A=3, B=7, C=11, D=7
    grouped = chain.group_by(total=func.sum("value"), partition_by="category")
    # filter > 3 -> {B=7, C=11, D=7}
    filtered = grouped.filter(C("total") > 3).order_by("total", "category")
    # limit 2 -> [B=7, D=7]; then filter on the limited materialized stage
    rows = sorted(
        (r["category"], r["total"])
        for r in filtered.limit(2).filter(C("category") == "B").to_records()
    )
    assert rows == [("B", 7)]
    boundary_counter.assert_count(2)


def test_count_after_limit(test_session, boundary_counter):
    chain = dc.read_values(numbers=[1, 2, 3, 4, 5], session=test_session).order_by(
        "numbers"
    )
    # count() must reflect the limited row set, not the underlying 5 rows
    assert chain.limit(3).count() == 3
    boundary_counter.assert_count(0)


def test_count_after_distinct(test_session, boundary_counter):
    chain = dc.read_values(
        numbers=[1, 1, 2, 2, 3, 3, 4],
        session=test_session,
    )
    assert chain.distinct("numbers").count() == 4
    boundary_counter.assert_count(0)


def test_count_after_limit_then_distinct(test_session, boundary_counter):
    chain = dc.read_values(
        session_id=["s1", "s1", "s2", "s2", "s3"],
        position=[1, 1, 2, 2, 3],
        session=test_session,
    ).order_by("session_id", "position")

    assert chain.limit(4).distinct("session_id", "position").count() == 2
    boundary_counter.assert_count(1)


class NumpyFrame(BaseModel):
    name: str
    meta: dict


class NumpyFramePair(BaseModel):
    items: tuple[NumpyFrame, NumpyFrame]


def test_tuple_of_models_stores_numpy_held_in_a_field(test_session):
    def build():
        return NumpyFramePair(
            items=(
                NumpyFrame(
                    name="a", meta={"emb": np.array([5.0, 6.0]), "n": np.int64(3)}
                ),
                NumpyFrame(name="b", meta={"emb": [1.0]}),
            )
        )

    rows = (
        dc.read_values(i=[1], session=test_session)
        .map(pair=build, output=NumpyFramePair)
        .to_list("pair.items")
    )

    assert rows == [
        (
            (
                NumpyFrame(name="a", meta={"emb": [5.0, 6.0], "n": 3}),
                NumpyFrame(name="b", meta={"emb": [1.0]}),
            ),
        )
    ]


@pytest.mark.parametrize(
    "build",
    [
        lambda chain: chain.filter(C("n") % 3 == 0),
        lambda chain: chain.filter(C("n") < 30),
        # rows picked by a scrambled order are not a contiguous sys__id range
        lambda chain: chain.order_by("k").offset(5).limit(11),
    ],
    ids=["filter", "contiguous-filter", "offset-limit"],
)
def test_save_copies_exact_rows_in_batches(test_session, monkeypatch, build):
    monkeypatch.setattr(type(test_session.catalog.warehouse), "INSERT_BATCH_SIZE", 4)
    n = list(range(40))
    chain = build(dc.read_values(n=n, k=[i * 7 % 40 for i in n], session=test_session))
    expected = sorted(chain.to_values("n"))

    chain.save("batched")

    assert sorted(dc.read_dataset("batched", session=test_session).to_values("n")) == (
        expected
    )


@pytest.mark.parametrize(
    "build, size",
    [
        (lambda chain: chain.order_by("k"), 40),
        (lambda chain: chain.order_by("k").limit(30).filter(C("k") >= 0), 30),
    ],
    ids=["ordered", "ordered-subquery"],
)
def test_save_keeps_order_across_batches(test_session, monkeypatch, build, size):
    monkeypatch.setattr(type(test_session.catalog.warehouse), "INSERT_BATCH_SIZE", 4)
    k = [i * 7 % 40 for i in range(40)]

    build(dc.read_values(k=k, session=test_session)).save("ordered")

    saved = dc.read_dataset("ordered", session=test_session).order_by("sys.id")
    assert saved.to_values("k") == sorted(k)[:size]


def test_udf_outputs_are_encoded_by_the_warehouse_type_codec(test_session, mocker):
    from datachain.sql.types import DateTime

    warehouse = test_session.catalog.warehouse
    type_codec = type(warehouse).type_codec

    def normalizing(self, sql_type):
        codec = type_codec(self, sql_type)
        if not isinstance(sql_type, DateTime):
            return codec
        # every value through encode, also where a warehouse keeps datetimes as is
        encode = codec.encode
        return codec._replace(
            kept=frozenset(), encode=lambda v: encode(v.replace(hour=0))
        )

    mocker.patch.object(type(warehouse), "type_codec", normalizing)
    when = dt.datetime(2026, 1, 1, 12, tzinfo=dt.UTC)

    chain = dc.read_values(n=[1], session=test_session).map(
        x=lambda n: when, output=dt.datetime
    )

    assert chain.to_values("x") == [dt.datetime(2026, 1, 1, tzinfo=dt.UTC)]


def test_multi_signal_map_resolves_string_annotations(test_session):
    def first(value: "int") -> "int":
        return value + 1

    def second(value: "int") -> "int":
        return value * 2

    result = dc.read_values(value=[1, 2], session=test_session).map(
        first=first, second=second
    )
    assert sorted(result.to_list("first", "second")) == [(2, 2), (3, 4)]


class NullableInts(BaseModel):
    vals: list[int | None]


class NullableFloats(BaseModel):
    vals: list[float | None]


@pytest.mark.parametrize(
    "vals",
    [
        pytest.param([1, None], id="none-last"),
        pytest.param([None, 2], id="none-first"),
        pytest.param([None, None], id="all-none"),
        pytest.param([None, 2, None, 4], id="none-interleaved"),
    ],
)
def test_a_nullable_int_list_round_trips_whatever_the_order(test_session, vals):
    rows = (
        dc.read_values(i=[1], session=test_session)
        .map(h=lambda: NullableInts(vals=vals), output=NullableInts)
        .to_list("h.vals")
    )

    assert rows == [(vals,)]


@pytest.mark.parametrize(
    "vals,expected",
    [
        pytest.param([1, None], [1.0, None], id="none-last"),
        pytest.param([None, 2], [None, 2.0], id="none-first"),
        pytest.param([None, None], [None, None], id="all-none"),
    ],
)
def test_a_nullable_float_list_round_trips_whatever_the_order(
    test_session, vals, expected
):
    rows = (
        dc.read_values(i=[1], session=test_session)
        .map(h=lambda: NullableFloats(vals=vals), output=NullableFloats)
        .to_list("h.vals")
    )

    assert rows == [(expected,)]


class DictItem(BaseModel):
    n: int


class DictItemHolder(BaseModel):
    vals: list[dict[str, DictItem] | None]


@pytest.mark.parametrize(
    "vals",
    [
        pytest.param([{"a": DictItem(n=1)}, None], id="none-last"),
        pytest.param([None, {"a": DictItem(n=1)}], id="none-first"),
    ],
)
def test_models_inside_dict_items_convert_wherever_none_sits(test_session, vals):
    rows = (
        dc.read_values(i=[1], session=test_session)
        .map(h=lambda: DictItemHolder(vals=vals), output=DictItemHolder)
        .to_list("h.vals")
    )

    assert rows == [(vals,)]


class MixedUnionHolder(BaseModel):
    vals: list[dict | list[dict] | None]


def test_a_list_of_mixed_shapes_is_left_alone(test_session):
    value = [None, [{"a": 1}], {"b": 2}]

    rows = (
        dc.read_values(i=[1], session=test_session)
        .map(h=lambda: MixedUnionHolder(vals=value), output=MixedUnionHolder)
        .to_list("h.vals")
    )

    assert rows == [(value,)]


class ModelFirstMixedHolder(BaseModel):
    vals: list[DictItem | dict | None]


def test_a_mixed_list_led_by_a_model_is_left_alone(test_session):
    # The first typed element is a model but the rest are not, so no single
    # shape can be assumed; the list has to reach the warehouse as it is.
    vals = [DictItem(n=1), {"b": 2}, None]

    rows = (
        dc.read_values(i=[1], session=test_session)
        .map(h=lambda: ModelFirstMixedHolder(vals=vals), output=ModelFirstMixedHolder)
        .to_list("h.vals")
    )

    # A heterogeneous union hydrates as plain JSON rather than as models.
    assert rows == [([{"n": 1}, {"b": 2}, None],)]


@pytest.mark.parametrize("shape", ["bare", "in-a-list"])
def test_save_refuses_colliding_dict_keys_inside_a_model(test_session, shape):
    class Inner(DataModel):
        lookup: dict

    inner = Inner(lookup=dict(_CLASHING))
    annotation, value = {
        "bare": (Inner, inner),
        "in-a-list": (list[Inner], [inner]),
    }[shape]
    holder = type("Holder", (DataModel,), {"__annotations__": {"rows": annotation}})

    chain = dc.read_values(collection=[holder(rows=value)], session=test_session)

    with pytest.raises(UdfError, match="would be lost"):
        chain.save("model_keys")


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), float("-inf")], ids=["nan", "inf", "-inf"]
)
def test_save_keeps_a_model_float_json_cannot_spell(test_session, value):
    class Measure(DataModel):
        v: float

    saved = dc.read_values(m=[Measure(v=value)], session=test_session).save("finite")

    assert repr(saved.to_values("m.v")[0]) == repr(value)


def test_save_writes_no_rows_when_a_later_row_has_colliding_keys(
    test_session, monkeypatch
):
    monkeypatch.setattr(AbstractWarehouse, "INSERT_BATCH_SIZE", 4)

    class Holder(DataModel):
        rows: list[dict]

    values = [Holder(rows=[{"a": i}]) for i in range(12)]
    values[9] = Holder(rows=[dict(_CLASHING)])

    chain = dc.read_values(collection=values, session=test_session)

    with pytest.raises(UdfError, match="would be lost"):
        chain.save("late_collision")

    # read_dataset would fall back to Studio for a missing name
    with pytest.raises(DatasetNotFoundError):
        test_session.catalog.get_dataset("late_collision")


@skip_if_not_sqlite
def test_filter_matches_a_saved_list_of_dicts(test_session):
    class Holder(dc.DataModel):
        rows: list[dict[str, int]]

    saved = dc.read_values(x=[Holder(rows=[{"a": 1}])], session=test_session).save(
        "dict_rows"
    )

    assert saved.filter(C("x.rows") == [{"a": 1}]).count() == 1


_CLASHING = {"1": "first", 1: "second"}


def test_save_refuses_a_dict_whose_keys_collide_as_json(test_session):
    class Ambiguous(DataModel):
        lookup: dict

    chain = dc.read_values(
        collection=[Ambiguous(lookup={"1": "first", 1: "second"})],
        session=test_session,
    )

    # both keys become the JSON key "1", so one value would vanish with nothing
    # on the read side able to recover it
    with pytest.raises(UdfError, match="would be lost"):
        chain.save("ambiguous_keys")


def test_save_keeps_both_entries_when_dict_keys_do_not_collide(test_session):
    class Ambiguous(DataModel):
        lookup: dict

    saved = dc.read_values(
        collection=[Ambiguous(lookup={"x": "a", 2: "b"})], session=test_session
    ).save("no_clash")

    # both entries survive, but the declared int key reads back as a JSON string
    (out,) = saved.to_values("collection.lookup")
    assert out == {"x": "a", "2": "b"}
    assert [type(k) for k in out] == [str, str]


@pytest.mark.parametrize(
    "annotation,value",
    [
        (list[dict], [_CLASHING]),
        (list[list[dict]], [[_CLASHING]]),
        (tuple[dict, ...], (_CLASHING,)),
        (dict[str, dict], {"k": _CLASHING}),
    ],
    ids=["in-a-list", "in-a-nested-list", "in-a-tuple", "in-a-dict"],
)
def test_save_refuses_colliding_dict_keys_inside_a_collection(
    test_session, annotation, value
):
    holder = type("Holder", (DataModel,), {"__annotations__": {"rows": annotation}})

    chain = dc.read_values(collection=[holder(rows=value)], session=test_session)

    with pytest.raises(UdfError, match="would be lost"):
        chain.save("nested_keys")


def test_skip_execution_raises_with_its_reason():
    with pytest.raises(dc.DataChainSkipException, match="No new data"):
        dc.skip_execution("No new data")


def test_read_parquet_promoted_struct_missing_non_nullable_child(tmp_dir, test_session):
    a = pa.struct([pa.field("x", pa.int32(), nullable=False)])
    b = pa.struct(
        [
            pa.field("x", pa.int64(), nullable=False),
            pa.field("y", pa.int32(), nullable=False),
        ]
    )
    pq.write_table(
        pa.table({"v": pa.array([{"x": 1}], type=a)}),
        tmp_dir / "1.parquet",
    )
    pq.write_table(
        pa.table({"v": pa.array([{"x": 2**40, "y": 3}], type=b)}),
        tmp_dir / "2.parquet",
    )

    chain = dc.read_parquet(tmp_dir.as_uri(), source=False, session=test_session)
    assert chain.count() == 2
    vals = sorted(chain.to_values("v"), key=lambda m: m.x)
    assert [(m.x, m.y) for m in vals] == [(1, None), (2**40, 3)]


@pytest.mark.parametrize("source", [True, False])
def test_read_parquet_nullable_struct_hydration_and_count(
    tmp_dir, test_session, source
):
    pq.write_table(
        pa.table(
            {
                "v": pa.array([None], pa.struct([("x", pa.int32())])),
                "bad": [1],
            }
        ),
        tmp_dir / "1.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "v": pa.array([{"x": 2}], pa.struct([("x", pa.int64())])),
                "bad": ["oops"],
            }
        ),
        tmp_dir / "2.parquet",
    )

    chain = dc.read_parquet(tmp_dir.as_uri(), source=source, session=test_session)
    assert chain.count() == 2
    vals = chain.to_values("v")
    assert len(vals) == 2
    assert None in vals
    assert any(v is not None and v.x == 2 for v in vals)


@skip_if_not_sqlite
def test_read_parquet_uint64_widening_count_and_column_specific_overflow(
    tmp_dir, test_session
):
    pq.write_table(
        pa.table({"v": pa.array([1], pa.uint32()), "bad": [1]}),
        tmp_dir / "1.parquet",
    )
    pq.write_table(
        pa.table({"v": pa.array([2**63], pa.uint64()), "bad": ["x"]}),
        tmp_dir / "2.parquet",
    )

    chain = dc.read_parquet(tmp_dir.as_uri(), source=False, session=test_session)
    # Pure count must not touch the uint64 column.
    assert chain.count() == 2
    # Materializing the overflowing uint64 column raises a column-specific error.
    with pytest.raises(OverflowError, match=r"Column 'v'"):
        chain.to_values("v")


def test_read_parquet_decimal_overflow_and_homogeneous_decimal_deferred(
    tmp_dir, test_session
):
    from decimal import Decimal

    d_conflict = tmp_dir / "dec_conflict"
    d_conflict.mkdir()
    pq.write_table(
        pa.table(
            {
                "id": pa.array([1], pa.int64()),
                "bad": pa.array([Decimal(0)], pa.decimal256(76, 0)),
            }
        ),
        d_conflict / "1.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "id": pa.array([2], pa.int64()),
                "bad": pa.array([Decimal(0)], pa.decimal256(76, 76)),
            }
        ),
        d_conflict / "2.parquet",
    )

    chain = dc.read_parquet(d_conflict.as_uri(), source=False, session=test_session)
    assert sorted(chain.select("id").to_values("id")) == [1, 2]
    assert chain.count() == 2
    with pytest.raises(DatasetPrepareError, match="Unable to merge"):
        chain.to_values("bad")

    d_homo = tmp_dir / "dec_homo"
    d_homo.mkdir()
    pq.write_table(
        pa.table(
            {
                "id": pa.array([10], pa.int64()),
                "dec": pa.array([Decimal(0)], pa.decimal256(76, 0)),
            }
        ),
        d_homo / "1.parquet",
    )
    chain_h = dc.read_parquet(d_homo.as_uri(), source=False, session=test_session)
    assert chain_h.select("id").to_values("id") == [10]
    with pytest.raises(DatasetPrepareError, match="Unable to read field 'dec'"):
        chain_h.to_values("dec")


def test_read_parquet_mutate_overwrite_merge_and_union_eliminate_conflicts(
    tmp_dir, test_session
):
    pq.write_table(
        pa.table({"id": [1], "other": [100], "bad": [10]}), tmp_dir / "1.parquet"
    )
    pq.write_table(
        pa.table({"id": [2], "other": [200], "bad": ["oops"]}), tmp_dir / "2.parquet"
    )

    chain = dc.read_parquet(tmp_dir.as_uri(), source=False, session=test_session)

    # Overwriting a conflicting column with a constant or another column succeeds.
    assert chain.mutate(bad=0).to_values("bad") == [0, 0]
    assert sorted(chain.mutate(bad=C("id") + 1).to_values("bad")) == [2, 3]
    # Unused mutation expressions still retain their input dependencies in SQL.
    assert sorted(chain.mutate(d=C("other") + 1).select("id").to_values("id")) == [
        1,
        2,
    ]
    # Referencing the original conflicting column still raises.
    with pytest.raises(DatasetPrepareError, match="Unable to merge"):
        chain.mutate(bad=C("bad") + 1).to_values("bad")

    # Projection after merge or union eliminates the unused conflict, including
    # mixed file-backed + database-backed unions.
    right = dc.read_values(id=[1, 2], tag=["a", "b"], session=test_session)
    assert sorted(chain.merge(right, on="id").to_list("id", "tag")) == [
        (1, "a"),
        (2, "b"),
    ]
    assert sorted(chain.union(chain).to_values("id")) == [1, 1, 2, 2]
    db_side = dc.read_values(id=[3], other=[300], bad=[30], session=test_session)
    assert sorted(chain.union(db_side).to_values("id")) == [1, 2, 3]
