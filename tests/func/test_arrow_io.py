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
