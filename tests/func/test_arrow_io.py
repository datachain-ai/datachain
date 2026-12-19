import contextlib
import math
from datetime import UTC, datetime, timedelta, timezone
from typing import ClassVar
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import datachain as dc
from datachain import DataModel, func
from datachain.error import DataChainError


class Inner(DataModel):
    label: str
    score: float


class Outer(DataModel):
    inner: Inner
    count: int


class HiddenModel(DataModel):
    visible: str
    secret: int = 7

    _hidden_fields: ClassVar[list[str]] = ["secret"]


def _is_nan(v) -> bool:
    return isinstance(v, float) and math.isnan(v)


def _is_clickhouse(session) -> bool:
    return (
        getattr(getattr(session.catalog.warehouse.db, "dialect", None), "name", None)
        == "clickhouse"
    )


def test_to_arrow_types_and_parity_with_fallback(test_session, monkeypatch):
    ts1 = datetime(2024, 5, 1, 12, 30, 45, 123456, tzinfo=UTC)
    ts2 = datetime(2024, 5, 2, 8, 15, 0, tzinfo=timezone(timedelta(hours=2)))
    chain = (
        dc.read_values(
            id=[1, 2, 3],
            opt_int=[10, None, 30],
            flt=[1.5, float("nan"), -2.0],
            opt_flt=[0.5, None, float("nan")],
            name=["a", None, "c"],
            flag=[True, None, False],
            blob=[b"hi", None, b"\x00\xff"],
            ts=[ts1, None, ts2],
            meta=[{"k": 1}, None, {"nested": [1, 2]}],
            nums=[[1, 2], None, [3]],
            objs=[[{"x": 1}], None, [{"y": 2}]],
            session=test_session,
        )
        .persist()
        .order_by("id")
    )

    tbl_fast = chain.to_arrow()
    assert tbl_fast.column_names == [
        "id",
        "opt_int",
        "flt",
        "opt_flt",
        "name",
        "flag",
        "blob",
        "ts",
        "meta",
        "nums",
        "objs",
    ]
    assert isinstance(tbl_fast.schema.field("meta").type, pa.JsonType)
    assert tbl_fast.schema.field("ts").type == pa.timestamp("us", tz="UTC")
    assert tbl_fast.num_rows == 3
    assert tbl_fast["id"].to_pylist() == [1, 2, 3]
    assert tbl_fast["opt_int"].to_pylist() == [10, None, 30]
    assert _is_nan(tbl_fast["flt"].to_pylist()[1])
    assert tbl_fast["opt_flt"].to_pylist()[1] is None
    assert _is_nan(tbl_fast["opt_flt"].to_pylist()[2])
    assert tbl_fast["blob"].to_pylist() == [b"hi", None, b"\x00\xff"]
    # ClickHouse does not support Nullable(Array(...)); NULL arrays read back as [].
    is_ch = _is_clickhouse(test_session)
    assert tbl_fast["nums"].to_pylist() == [[1, 2], [] if is_ch else None, [3]]

    monkeypatch.setattr(test_session.catalog.warehouse, "supports_arrow_export", False)
    tbl_slow = chain.to_arrow()
    assert tbl_slow.column_names == tbl_fast.column_names
    assert isinstance(tbl_slow.schema.field("meta").type, pa.JsonType)
    assert tbl_slow.schema.field("ts").type == pa.timestamp("us", tz="UTC")
    assert tbl_slow["id"].to_pylist() == tbl_fast["id"].to_pylist()
    assert tbl_slow["opt_int"].to_pylist() == tbl_fast["opt_int"].to_pylist()
    assert tbl_slow["name"].to_pylist() == tbl_fast["name"].to_pylist()
    assert tbl_slow["flag"].to_pylist() == tbl_fast["flag"].to_pylist()
    assert tbl_slow["blob"].to_pylist() == tbl_fast["blob"].to_pylist()
    assert tbl_slow["ts"].to_pylist() == tbl_fast["ts"].to_pylist()
    assert tbl_slow["meta"].to_pylist() == tbl_fast["meta"].to_pylist()
    assert tbl_slow["nums"].to_pylist() == tbl_fast["nums"].to_pylist()


def test_to_arrow_models_selection_hidden_sentinels_sys_empty(test_session):
    chain = (
        dc.read_values(
            id=[1, 2],
            outer=[
                Outer(inner=Inner(label="a", score=1.5), count=10),
                Outer(inner=Inner(label="b", score=2.5), count=20),
            ],
            opt_inner=[Inner(label="x", score=0.5), None],
            session=test_session,
        )
        .persist()
        .order_by("id")
    )

    tbl = chain.to_arrow()
    assert tbl.column_names == [
        "id",
        "outer.inner.label",
        "outer.inner.score",
        "outer.count",
        "opt_inner.label",
        "opt_inner.score",
    ]
    assert "_type_tag" not in " ".join(tbl.column_names)
    assert tbl["outer.inner.label"].to_pylist() == ["a", "b"]
    assert tbl["opt_inner.label"].to_pylist() == ["x", None]

    # Column selection with string and C(...)
    sub = chain.to_arrow("id", dc.C("outer.inner.score"))
    assert sub.column_names == ["id", "outer.inner.score"]
    assert sub["outer.inner.score"].to_pylist() == [1.5, 2.5]

    # Empty chain preserves schema/column names
    empty = chain.limit(0).to_arrow()
    assert empty.num_rows == 0
    assert empty.column_names == tbl.column_names

    # settings(sys=True) includes sys.id and sys.rand
    sys_tbl = chain.settings(sys=True).to_arrow()
    assert "sys.id" in sys_tbl.column_names
    assert "sys.rand" in sys_tbl.column_names

    # include_hidden
    hidden_chain = dc.read_values(
        id=[1],
        hm=[HiddenModel(visible="ok", secret=99)],
        session=test_session,
    )
    assert hidden_chain.to_arrow(include_hidden=True).column_names == [
        "id",
        "hm.visible",
        "hm.secret",
    ]
    assert hidden_chain.to_arrow(include_hidden=False).column_names == [
        "id",
        "hm.visible",
    ]


def test_to_pandas_arrow_parity(test_session, monkeypatch):
    ts = datetime(2024, 6, 15, 10, 20, 30, 654321, tzinfo=UTC)
    chain = (
        dc.read_values(
            id=[1, 2, 3],
            opt_int=[10, None, 30],
            flt=[1.5, float("nan"), 3.5],
            opt_flt=[0.25, None, float("nan")],
            name=["alpha", None, "gamma"],
            flag=[True, False, True],
            opt_flag=[True, None, False],
            blob=[b"x", None, b"z"],
            ts=[ts, None, ts],
            meta=[{"a": 1}, None, {"b": [2, 3]}],
            arr=[[1, 2], None, [3]],
            arr_meta=[[{"k": "v"}], None, []],
            outer=[
                Outer(inner=Inner(label="a", score=1.0), count=1),
                Outer(inner=Inner(label="b", score=2.0), count=2),
                Outer(inner=Inner(label="c", score=3.0), count=3),
            ],
            opt_inner=[Inner(label="ok", score=9.0), None, Inner(label="z", score=8.0)],
            session=test_session,
        )
        .persist()
        .order_by("id")
    )

    wh = test_session.catalog.warehouse
    with patch.object(
        type(wh), "dataset_rows_arrow", wraps=wh.dataset_rows_arrow
    ) as spy:
        df_fast = chain.to_pandas(flatten=True)
        df_fast_mi = chain.to_pandas(flatten=False)
        assert spy.call_count == (2 if wh.supports_arrow_export else 0)

    # Arrays must be Python lists, NOT numpy ndarrays; JSON must be Python dicts
    is_ch = _is_clickhouse(test_session)
    assert type(df_fast["arr"].iloc[0]) is list
    assert df_fast["arr"].iloc[0] == [1, 2]
    if is_ch:
        assert df_fast["arr"].iloc[1] == []
    else:
        assert df_fast["arr"].iloc[1] is None
    assert type(df_fast["meta"].iloc[0]) is dict
    assert df_fast["meta"].iloc[0] == {"a": 1}
    assert df_fast["meta"].iloc[1] is None
    assert df_fast["arr_meta"].iloc[0] == [{"k": "v"}]
    assert df_fast["opt_int"].dtype == np.float64
    assert "_type_tag" not in " ".join(map(str, df_fast.columns))

    monkeypatch.setattr(wh, "supports_arrow_export", False)
    df_slow = chain.to_pandas(flatten=True)
    df_slow_mi = chain.to_pandas(flatten=False)

    assert list(df_fast.columns) == list(df_slow.columns)
    assert list(df_fast_mi.columns) == list(df_slow_mi.columns)
    assert isinstance(df_fast_mi.columns, pd.MultiIndex)
    assert df_fast.equals(df_slow)
    assert df_fast_mi.equals(df_slow_mi)


def test_to_pandas_empty_hidden_sys_as_object(test_session):
    chain = dc.read_values(
        id=[1, None],
        hm=[HiddenModel(visible="a", secret=10), HiddenModel(visible="b", secret=20)],
        outer=[
            Outer(inner=Inner(label="a", score=1.0), count=1),
            Outer(inner=Inner(label="b", score=2.0), count=2),
        ],
        session=test_session,
    ).order_by("hm.secret")

    assert "hm.secret" in chain.to_pandas(flatten=True, include_hidden=True).columns
    assert (
        "hm.secret" not in chain.to_pandas(flatten=True, include_hidden=False).columns
    )

    sys_df = chain.settings(sys=True).to_pandas(flatten=True)
    assert "sys.id" in sys_df.columns
    assert "sys.rand" in sys_df.columns

    # Empty preserves flat and MultiIndex columns
    empty_flat = chain.limit(0).to_pandas(flatten=True)
    assert empty_flat.empty
    assert list(empty_flat.columns) == [
        "id",
        "hm.visible",
        "hm.secret",
        "outer.inner.label",
        "outer.inner.score",
        "outer.count",
    ]
    empty_mi = chain.limit(0).to_pandas(flatten=False)
    assert empty_mi.empty
    assert isinstance(empty_mi.columns, pd.MultiIndex)

    # as_object=True uses dataset_rows_arrow when supported and preserves None
    wh = test_session.catalog.warehouse
    with patch.object(
        type(wh), "dataset_rows_arrow", wraps=wh.dataset_rows_arrow
    ) as spy:
        df_obj = chain.to_pandas(flatten=True, as_object=True)
        assert spy.call_count == (1 if wh.supports_arrow_export else 0)
    assert df_obj["id"].dtype == object
    assert df_obj["id"].tolist() == [1, None]


def test_to_values_and_to_list_arrow_fast_path_and_parity(test_session, monkeypatch):
    ts = datetime(2024, 3, 10, 5, 6, 7, 890000, tzinfo=UTC)
    chain = (
        dc.read_values(
            id=[1, 2, 3],
            opt_int=[10, None, 30],
            flt=[1.5, float("nan"), 2.5],
            opt_flt=[0.5, None, float("nan")],
            ts=[ts, None, ts],
            ts_arr=[[ts], None, []],
            meta=[{"a": 1}, None, {"b": 2}],
            arr_meta=[[{"k": 1}], None, []],
            outer=[
                Outer(inner=Inner(label="a", score=1.0), count=1),
                Outer(inner=Inner(label="b", score=2.0), count=2),
                Outer(inner=Inner(label="c", score=3.0), count=3),
            ],
            session=test_session,
        )
        .persist()
        .order_by("id")
    )

    wh = test_session.catalog.warehouse
    with (
        patch.object(
            type(wh), "dataset_rows_arrow", wraps=wh.dataset_rows_arrow
        ) as arrow_spy,
        patch.object(
            type(wh), "dataset_rows_select", wraps=wh.dataset_rows_select
        ) as select_spy,
    ):
        vals_id = chain.to_values("id")
        vals_ts = chain.to_values("ts")
        vals_ts_arr = chain.to_values("ts_arr")
        vals_meta = chain.to_values("meta")
        vals_arr_meta = chain.to_values("arr_meta")
        vals_flt = chain.to_values("flt")
        vals_opt_flt = chain.to_values("opt_flt")
        list_plain = chain.to_list("id", "opt_int", "meta", "ts")
        if wh.supports_arrow_export:
            assert arrow_spy.call_count == 8
            assert select_spy.call_count == 0
        else:
            assert arrow_spy.call_count == 0

    is_ch = _is_clickhouse(test_session)
    assert vals_id == [1, 2, 3]
    assert vals_ts == [ts, None, ts]
    assert vals_ts[0].utcoffset() == timedelta(0)
    assert vals_ts_arr == [[ts], [] if is_ch else None, []]
    assert vals_ts_arr[0][0].utcoffset() == timedelta(0)
    assert vals_meta == [{"a": 1}, None, {"b": 2}]
    assert vals_arr_meta == [[{"k": 1}], [] if is_ch else None, []]
    assert _is_nan(vals_flt[1])
    assert vals_opt_flt[1] is None and _is_nan(vals_opt_flt[2])

    # Aggregate sum (DuckDB HUGEINT / decimal128 in Arrow) returns Python int
    agg = (
        dc.read_values(k=["a", "a", "b"], v=[10, 20, 5], session=test_session)
        .group_by(total=func.sum("v"), partition_by="k")
        .order_by("k")
    )
    totals = agg.to_values("total")
    assert totals == [30, 5]
    assert all(type(x) is int for x in totals)
    assert agg.to_pandas()["total"].tolist() == [30, 5]
    assert agg.to_arrow().schema.field("total").type == pa.int64()

    # Optional[Model] float leaf preserves None (does NOT turn into NaN) when selected
    opt_model = dc.read_values(
        id=[1, 2],
        m=[Inner(label="a", score=1.5), None],
        session=test_session,
    ).order_by("id")
    assert opt_model.to_values("m.score") == [1.5, None]
    assert opt_model.to_list("m.score") == [(1.5,), (None,)]
    assert opt_model.to_arrow("m.score")["m.score"].to_pylist() == [1.5, None]

    # Array(JSON) with None elements and JSON with "" match fallback in to_arrow
    j_chain = dc.read_values(
        id=[1, 2],
        arr_j=[[None, {"a": 1}], [{"b": 2}]],
        session=test_session,
    ).order_by("id")
    j_fast = j_chain.to_arrow()
    assert j_fast["arr_j"].to_pylist() == [[None, '{"a":1}'], ['{"b":2}']]

    # DataModel signal falls back to Python row reader
    outers = chain.to_values("outer")
    assert all(isinstance(o, Outer) for o in outers)
    assert [o.count for o in outers] == [1, 2, 3]

    # Parity with supports_arrow_export=False
    monkeypatch.setattr(wh, "supports_arrow_export", False)
    assert chain.to_values("id") == vals_id
    assert chain.to_values("ts") == vals_ts
    assert chain.to_values("meta") == vals_meta
    assert chain.to_values("arr_meta") == vals_arr_meta
    assert chain.to_list("id", "opt_int", "meta", "ts") == list_plain


def test_as_arrow_table_cleans_up_temp_tables_on_error(test_session, monkeypatch):
    wh = test_session.catalog.warehouse
    if not wh.supports_arrow_export:
        pytest.skip("Requires Arrow export support")
    chain = (
        dc.read_values(x=[1, 2, 3], session=test_session)
        .map(y=lambda x: x * 2, output=int)
        .order_by("x")
    )

    def _boom(_query):
        raise RuntimeError("arrow boom")

    monkeypatch.setattr(wh, "dataset_rows_arrow", _boom)
    with pytest.raises(RuntimeError, match="arrow boom"):
        chain.to_values("y")
    assert chain._query.temp_table_names == []


def test_arrow_col_to_pylist_nested_2d_array_json(test_session, monkeypatch):
    rows = [[[{"a": 1}], [{"b": 2}]], [[]], []]
    chain = dc.read_values(
        id=[1, 2, 3],
        m=rows,
        output={"id": int, "m": list[list[dict]]},
        session=test_session,
    ).order_by("id")
    fast = chain.to_values("m")
    assert fast == rows
    wh = test_session.catalog.warehouse
    monkeypatch.setattr(wh, "supports_arrow_export", False)
    assert chain.to_values("m") == fast


def test_to_pandas_all_null_optional_columns(test_session, monkeypatch):
    """All-null optional columns stay object dtype with None values (matching
    the Python row reader), rather than float64/NaN, datetime64/NaT, or str/NaN."""
    chain = dc.read_values(
        i=[None, None],
        f=[None, None],
        dt_col=[None, None],
        s=[None, None],
        output={
            "i": int | None,
            "f": float | None,
            "dt_col": datetime | None,
            "s": str | None,
        },
        session=test_session,
    )
    df_fast = chain.to_pandas()
    for col in ("i", "f", "dt_col", "s"):
        assert df_fast[col].dtype == object
        assert all(v is None for v in df_fast[col])

    wh = test_session.catalog.warehouse
    monkeypatch.setattr(wh, "supports_arrow_export", False)
    df_slow = chain.to_pandas()
    for col in ("i", "f", "dt_col", "s"):
        assert df_fast[col].dtype == df_slow[col].dtype
        assert all(v is None for v in df_slow[col])


def test_read_pandas_arrow_fast_path_all_dtypes_and_parity(test_session, monkeypatch):
    df = pd.DataFrame(
        {
            "ID": [1, 2, 3],
            "f_np": np.array([1.5, float("nan"), float("inf")], dtype=np.float64),
            "f32": np.array([0.5, float("-inf"), 2.5], dtype=np.float32),
            "f_na": pd.Series([1.25, pd.NA, 3.75], dtype="Float64"),
            "f_allna": pd.Series([pd.NA, pd.NA, pd.NA], dtype="Float64"),
            "i_na": pd.Series([10, pd.NA, 30], dtype="Int64"),
            "i_allna": pd.Series([pd.NA, pd.NA, pd.NA], dtype="Int64"),
            "b_np": [True, False, True],
            "b_na": pd.Series([True, pd.NA, False], dtype="boolean"),
            "b_allna": pd.Series([pd.NA, pd.NA, pd.NA], dtype="boolean"),
            "s": pd.Series(["a", None, "c"], dtype="str"),
            "s_pa": pd.Series(["x", pd.NA, "z"], dtype="string[pyarrow]"),
            "cat": pd.Series(["c1", np.nan, "c2"], dtype="category"),
            "cat_na": pd.Series([np.nan, np.nan, np.nan], dtype="category"),
            "ts_ns": pd.Series(
                [
                    pd.Timestamp("2024-01-01 00:00:00.123456789"),
                    pd.NaT,
                    pd.Timestamp("1969-12-31 23:59:59.999999999"),
                ],
                dtype="datetime64[ns]",
            ),
            "ts_tz": pd.Series(
                [
                    pd.Timestamp("2024-01-01 00:00:00.123456789", tz="Europe/Berlin"),
                    pd.NaT,
                    pd.Timestamp("2024-06-01 12:00:00", tz="UTC"),
                ]
            ),
            "ts_pa": pd.Series(
                [pd.NaT, pd.Timestamp("2024-01-01 00:00:00.123456789"), pd.NaT],
                dtype="timestamp[ns][pyarrow]",
            ),
            "ds_name": [100, 200, 300],
        }
    )

    wh = test_session.catalog.warehouse
    gen_guard = (
        patch.object(
            dc.DataChain, "gen", side_effect=AssertionError("UDF gen must not run")
        )
        if wh.supports_arrow_ingestion
        else contextlib.nullcontext()
    )
    with (
        gen_guard,
        patch.object(
            type(wh),
            "create_dataset_from_arrow",
            wraps=wh.create_dataset_from_arrow,
        ) as arrow_spy,
    ):
        chain_fast = dc.read_pandas(df, session=test_session).order_by("id")
        assert arrow_spy.call_count == (1 if wh.supports_arrow_ingestion else 0)

    assert chain_fast.schema["f_np"] is float
    assert chain_fast.schema["f_na"] == float | None
    assert chain_fast.schema["f_allna"] == float | None
    assert chain_fast.schema["i_na"] == int | None
    assert chain_fast.schema["i_allna"] == int | None
    assert chain_fast.schema["b_na"] == bool | None
    assert chain_fast.schema["b_allna"] == bool | None
    assert chain_fast.schema["cat"] == str | None
    assert chain_fast.schema["cat_na"] == str | None
    assert chain_fast.schema["ts_ns"] == datetime | None

    f_np = chain_fast.to_values("f_np")
    assert f_np[0] == 1.5 and _is_nan(f_np[1]) and math.isinf(f_np[2])
    assert chain_fast.to_values("f_na") == [1.25, None, 3.75]
    assert chain_fast.to_values("f_allna") == [None, None, None]
    assert chain_fast.to_values("i_na") == [10, None, 30]
    assert chain_fast.to_values("i_allna") == [None, None, None]
    assert chain_fast.to_values("b_na") == [True, None, False]
    assert chain_fast.to_values("cat") == ["c1", None, "c2"]
    assert chain_fast.to_values("cat_na") == [None, None, None]
    is_ch = _is_clickhouse(test_session)
    ts_ns_vals = chain_fast.to_values("ts_ns")
    assert ts_ns_vals[:2] == [
        datetime(2024, 1, 1, 0, 0, 0, 123456, tzinfo=UTC),
        None,
    ]
    # ClickHouse clickhouse_driver mishandles pre-1970 sub-second DateTime64 values.
    if not is_ch:
        assert ts_ns_vals[2] == datetime(1969, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)
    assert chain_fast.to_values("ts_tz") == [
        datetime(2023, 12, 31, 23, 0, 0, 123456, tzinfo=UTC),
        None,
        datetime(2024, 6, 1, 12, 0, 0, tzinfo=UTC),
    ]
    assert chain_fast.to_values("ts_pa") == [
        None,
        datetime(2024, 1, 1, 0, 0, 0, 123456, tzinfo=UTC),
        None,
    ]
    assert chain_fast.to_values("ds_name") == [100, 200, 300]

    # Compare against supports_arrow_ingestion=False fallback
    monkeypatch.setattr(wh, "supports_arrow_ingestion", False)
    chain_slow = dc.read_pandas(df, session=test_session).order_by("id")
    slow_df = chain_slow.to_pandas()
    if is_ch and arrow_spy.called:
        # clickhouse_driver stores pre-1970 sub-second values one second late.
        slow_df.loc[2, "ts_ns"] -= pd.Timedelta(seconds=1)
    assert chain_fast.to_pandas().equals(slow_df)


def test_read_pandas_arrow_multiindex_column_in_memory_settings_and_fallbacks(
    test_session,
):
    wh = test_session.catalog.warehouse
    gen_guard = (
        (
            lambda: patch.object(
                dc.DataChain, "gen", side_effect=AssertionError("UDF gen must not run")
            )
        )
        if wh.supports_arrow_ingestion
        else contextlib.nullcontext
    )
    # MultiIndex + column= + settings
    mi = pd.MultiIndex.from_tuples([("A", "x"), ("B", "y")])
    df_mi = pd.DataFrame([[1, "u"], [2, "v"]], columns=mi)
    with gen_guard():
        chain_mi = dc.read_pandas(
            df_mi,
            session=test_session,
            column="row",
            settings={"cache": True, "prefetch": 4},
        ).order_by("row.a_x")
    assert chain_mi._settings.cache is True
    assert chain_mi._settings.prefetch == 4
    assert chain_mi.to_list("row.a_x", "row.b_y") == [(1, "u"), (2, "v")]

    # in_memory=True
    with gen_guard():
        mem = dc.read_pandas(
            pd.DataFrame({"k": [1, 2], "v": ["a", "b"]}), in_memory=True
        )
    assert mem.session.catalog.in_memory is True
    assert mem.order_by("k").to_list("k", "v") == [(1, "a"), (2, "b")]

    # Fallbacks: empty df, dict object column, DataModel object column
    empty_chain = dc.read_pandas(
        pd.DataFrame({"a": pd.Series([], dtype="int64")}), session=test_session
    )
    assert empty_chain.to_values("a") == []

    dict_chain = dc.read_pandas(
        pd.DataFrame({"id": [1, 2], "m": [{"k": 1}, {"k": 2}]}), session=test_session
    ).order_by("id")
    assert dict_chain.to_values("m") == [{"k": 1}, {"k": 2}]

    model_chain = dc.read_pandas(
        pd.DataFrame({"id": [1], "item": [Inner(label="ok", score=1.0)]}),
        session=test_session,
    )
    assert model_chain.to_values("item") == [Inner(label="ok", score=1.0)]


def test_read_values_arrow_fast_path_and_fallbacks(test_session, monkeypatch):
    monkeypatch.setattr("datachain.lib.dc.values._ARROW_VALUES_MIN_ROWS", 1)
    ts_naive = datetime(2024, 4, 1, 10, 0, 0)
    ts_aware = datetime(2024, 4, 1, 12, 0, 0, tzinfo=timezone(timedelta(hours=2)))
    wh = test_session.catalog.warehouse
    gen_guard = (
        (
            lambda: patch.object(
                dc.DataChain, "gen", side_effect=AssertionError("UDF gen must not run")
            )
        )
        if wh.supports_arrow_ingestion
        else contextlib.nullcontext
    )

    with (
        gen_guard(),
        patch.object(
            type(wh),
            "create_dataset_from_arrow",
            wraps=wh.create_dataset_from_arrow,
        ) as arrow_spy,
    ):
        chain = dc.read_values(
            id=range(1, 4),
            opt_i=[10, None, 30],
            flt=[1.5, float("nan"), 2.5],
            opt_f=[0.5, None, float("nan")],
            s=["a", None, "c"],
            b=[True, None, False],
            blob=[b"x", None, b"z"],
            ts=[ts_naive, None, ts_aware],
            arr=[[1, 2], None, [3]],
            arr_ts=[[ts_naive], None, [ts_aware]],
            ds_name=[7, 8, 9],
            session=test_session,
            settings={"cache": True, "prefetch": 3},
        ).order_by("id")
        assert arrow_spy.call_count == (1 if wh.supports_arrow_ingestion else 0)

    assert chain._settings.cache is True
    assert chain._settings.prefetch == 3
    assert chain.to_values("id") == [1, 2, 3]
    assert chain.to_values("opt_i") == [10, None, 30]
    assert _is_nan(chain.to_values("flt")[1])
    opt_f = chain.to_values("opt_f")
    assert opt_f[0] == 0.5 and opt_f[1] is None and _is_nan(opt_f[2])
    assert chain.to_values("s") == ["a", None, "c"]
    assert chain.to_values("b") == [True, None, False]
    assert chain.to_values("blob") == [b"x", None, b"z"]
    assert chain.to_values("ts") == [
        datetime(2024, 4, 1, 10, 0, 0, tzinfo=UTC),
        None,
        datetime(2024, 4, 1, 10, 0, 0, tzinfo=UTC),
    ]
    is_ch = _is_clickhouse(test_session)
    # ClickHouse does not support Nullable(Array(...)); NULL arrays read back as [].
    assert chain.to_values("arr") == [[1, 2], [] if is_ch else None, [3]]
    assert chain.to_values("arr_ts") == [
        [datetime(2024, 4, 1, 10, 0, 0, tzinfo=UTC)],
        [] if is_ch else None,
        [datetime(2024, 4, 1, 10, 0, 0, tzinfo=UTC)],
    ]
    assert chain.to_values("ds_name") == [7, 8, 9]

    # Non-optional float with None fills NaN (matching codec default)
    with gen_guard():
        nan_chain = dc.read_values(
            v=[1.0, None], output={"v": float}, session=test_session
        )
    nan_vals = nan_chain.to_values("v")
    assert any(_is_nan(v) for v in nan_vals)

    # column= and in_memory=True bypass gen
    with gen_guard():
        nested = dc.read_values(
            x=[1, 2], y=["a", "b"], column="row", in_memory=True
        ).order_by("row.x")
    assert nested.to_list("row.x", "row.y") == [(1, "a"), (2, "b")]

    # Fallbacks: DataModel, dict, Union, empty, supports_arrow_ingestion=False
    dm_chain = dc.read_values(item=[Inner(label="a", score=1.0)], session=test_session)
    assert dm_chain.to_values("item") == [Inner(label="a", score=1.0)]

    dict_chain = dc.read_values(m=[{"a": 1}], session=test_session)
    assert dict_chain.to_values("m") == [{"a": 1}]

    union_chain = dc.read_values(
        u=[1, "two"], output={"u": int | str}, session=test_session
    )
    assert set(union_chain.to_values("u")) == {1, "two"}

    empty_chain = dc.read_values(x=[], output={"x": int}, session=test_session)
    assert empty_chain.to_values("x") == []

    # Type mismatch falls back cleanly and still raises error (no silent coercion)
    with pytest.raises(DataChainError):
        dc.read_values(x=[1.5], output={"x": int}, session=test_session).to_values("x")
    with pytest.raises(DataChainError):
        dc.read_values(x=[b"abc"], output={"x": str}, session=test_session).to_values(
            "x"
        )

    # Fallback when supports_arrow_ingestion=False
    monkeypatch.setattr(wh, "supports_arrow_ingestion", False)
    slow_chain = dc.read_values(x=[1, 2, 3], session=test_session).order_by("x")
    assert slow_chain.to_values("x") == [1, 2, 3]


def test_create_arrow_dataset_releases_reservation_on_error(test_session, monkeypatch):
    wh = test_session.catalog.warehouse
    if not wh.supports_arrow_ingestion:
        pytest.skip("Requires Arrow ingestion support")

    monkeypatch.setattr("datachain.lib.dc.values._ARROW_VALUES_MIN_ROWS", 1)

    def _fail(*_args, **_kwargs):
        raise RuntimeError("ingest boom")

    monkeypatch.setattr(wh, "create_dataset_from_arrow", _fail)
    with pytest.raises(RuntimeError, match="ingest boom"):
        dc.read_values(x=[1, 2, 3], session=test_session)


def test_arrow_ingest_audit_regressions(test_session, monkeypatch):
    monkeypatch.setattr("datachain.lib.dc.values._ARROW_VALUES_MIN_ROWS", 1)
    # 1. ArrowDtype float preserves NaN as value (NOT None) and pd.NA as None
    df_pa = pd.DataFrame(
        {
            "id": [1, 2],
            "f_nan": pd.Series(
                pd.arrays.ArrowExtensionArray(
                    pa.array([1.5, float("nan")], from_pandas=False)
                )
            ),
            "f_mix": pd.Series([1.5, pd.NA], dtype="float64[pyarrow]"),
        }
    )
    c_pa = dc.read_pandas(df_pa, session=test_session).order_by("id")
    assert c_pa.schema["f_nan"] is float
    assert c_pa.schema["f_mix"] == float | None
    assert _is_nan(c_pa.to_values("f_nan")[1])
    assert c_pa.to_values("f_mix") == [1.5, None]

    # 2. read_values(v=[1.0, None], output={"v": float}, column="row") preserves None
    c_col = dc.read_values(
        id=[1, 2],
        v=[1.0, None],
        output={"id": int, "v": float},
        column="row",
        session=test_session,
    ).order_by("row.id")
    assert c_col.to_values("row.v") == [1.0, None]

    is_ch = _is_clickhouse(test_session)

    # 3. Out-of-range tz-aware timestamps are clamped to Python datetime bounds
    # (ClickHouse DateTime64 only supports years 1900..2299).
    if not is_ch:
        ts_hi = datetime(9999, 12, 31, 23, 0, 0, tzinfo=timezone(timedelta(hours=-5)))
        c_hi = dc.read_values(ts=[ts_hi], session=test_session)
        assert c_hi.to_values("ts") == [
            datetime(9999, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)
        ]

    # 4. Mixed bytes/str never silently coerce in read_values
    for bad_kwargs in (
        {"x": [b"a", "b"], "output": {"x": bytes}},
        {"x": [[b"a", "b"]], "output": {"x": list[bytes]}},
        {"x": [["a", b"b"]], "output": {"x": list[str]}},
    ):
        with pytest.raises(DataChainError):
            dc.read_values(session=test_session, **bad_kwargs).to_values("x")

    # 5. list[datetime] negative ns timestamps floor accurately
    # (ClickHouse clickhouse_driver mishandles pre-1970 sub-second DateTime64).
    if not is_ch:
        c_neg = dc.read_values(
            ts=[[pd.Timestamp("1969-12-31 23:59:59.999999999")]], session=test_session
        )
        assert c_neg.to_values("ts") == [
            [datetime(1969, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)]
        ]

    # 6. Reserved built-in sys__id signal name is rejected upfront
    from datachain.error import DataChainColumnError

    with pytest.raises(DataChainColumnError, match="built-in DataChain column"):
        dc.read_values(sys__id=[1, 2], session=test_session)


def test_read_values_non_nullable_nulls_match_python_fallback(
    test_session, monkeypatch
):
    monkeypatch.setattr("datachain.lib.dc.values._ARROW_VALUES_MIN_ROWS", 1)
    wh = test_session.catalog.warehouse
    with patch.object(
        type(wh),
        "create_dataset_from_arrow",
        wraps=wh.create_dataset_from_arrow,
    ) as arrow_spy:
        c_fast = dc.read_values(
            x=[1, None, 3],
            s=["a", None, "c"],
            b=[True, None, False],
            lst=[[1], None, [3]],
            output={"x": int, "s": str, "b": bool, "lst": list[int]},
            session=test_session,
        )
        assert arrow_spy.call_count == 0
    fast_rows = (
        c_fast.to_values("x"),
        c_fast.to_values("s"),
        c_fast.to_values("b"),
        c_fast.to_values("lst"),
    )

    monkeypatch.setattr(wh, "supports_arrow_ingestion", False)
    c_slow = dc.read_values(
        x=[1, None, 3],
        s=["a", None, "c"],
        b=[True, None, False],
        lst=[[1], None, [3]],
        output={"x": int, "s": str, "b": bool, "lst": list[int]},
        session=test_session,
    )
    assert (
        c_slow.to_values("x"),
        c_slow.to_values("s"),
        c_slow.to_values("b"),
        c_slow.to_values("lst"),
    ) == fast_rows


def test_read_values_snapshots_mutable_input_with_and_without_pyarrow(
    test_session, monkeypatch
):
    """Mutating a list passed to read_values() after the call must not affect
    the chain in either the Arrow path or the SQL fallback path."""
    import sys

    xs_arrow = [1, 2, 3]
    with monkeypatch.context() as mp:
        mp.setattr("datachain.lib.dc.values._ARROW_VALUES_MIN_ROWS", 1)
        c_arrow = dc.read_values(x=xs_arrow, session=test_session)
    xs_arrow.append(4)
    xs_arrow[0] = 99
    assert c_arrow.order_by("x").to_values("x") == [1, 2, 3]

    xs_py = [1, 2, 3]
    monkeypatch.delitem(sys.modules, "pyarrow", raising=False)
    c_py = dc.read_values(x=xs_py, session=test_session)
    xs_py.append(4)
    xs_py[0] = 99
    assert c_py.order_by("x").to_values("x") == [1, 2, 3]


def test_read_values_threshold_uses_sql_for_small_and_arrow_for_large(test_session):
    from datachain.lib.dc.values import _ARROW_VALUES_MIN_ROWS

    wh = test_session.catalog.warehouse
    with patch.object(
        type(wh),
        "create_dataset_from_arrow",
        wraps=wh.create_dataset_from_arrow,
    ) as arrow_spy:
        small = dc.read_values(x=[1, 2, 3], session=test_session)
        assert arrow_spy.call_count == 0
        assert small.order_by("x").to_values("x") == [1, 2, 3]

        large = dc.read_values(x=range(_ARROW_VALUES_MIN_ROWS), session=test_session)
        assert arrow_spy.call_count == (1 if wh.supports_arrow_ingestion else 0)
        assert large.count() == _ARROW_VALUES_MIN_ROWS
