import math
from datetime import UTC, datetime

import pytest
import sqlalchemy as sa

import datachain as dc
from datachain import func
from datachain.lib.data_model import unwrap_optional
from datachain.lib.utils import DataChainParamsError
from tests.utils import skip_if_not_sqlite


def test_aggregate_avg(test_session):
    class Data(dc.DataModel):
        i: int
        f: float

    ds = (
        dc.read_values(
            id=(1, 2, 3),
            data=(
                Data(i=10, f=1.0),
                Data(i=20, f=2.0),
                Data(i=30, f=3.0),
            ),
            ii=(20, 40, 60),
            ff=(2.0, 4.0, 6.0),
            session=test_session,
        ).group_by(
            t1=func.avg("data.i"),
            t2=func.avg(dc.C("data.f")),
            t3=func.avg(dc.C("ii")),
            t4=func.avg("ff"),
        )
    ).to_list("t1", "t2", "t3", "t4")

    assert ds == [(20.0, 2.0, 40.0, 4.0)]


def test_aggregate_count(test_session):
    class Data(dc.DataModel):
        i: int
        f: float
        s: str

    ds = list(
        dc.read_values(
            id=(1, 2, 3),
            data=(
                Data(i=10, f=1.0, s="a"),
                Data(i=20, f=2.0, s="b"),
                Data(i=30, f=3.0, s="c"),
            ),
            ii=(20, 40, 60),
            ff=(2.0, 4.0, 6.0),
            ss=("x", "y", "z"),
            session=test_session,
        )
        .group_by(
            t1=func.count("data.i"),
            t2=func.count("data.f"),
            t3=func.count(dc.C("data.s")),
            t4=func.count("ii"),
            t5=func.count(dc.C("ff")),
            t6=func.count("ss"),
        )
        .to_list("t1", "t2", "t3", "t4", "t5", "t6")
    )

    assert ds == [(3, 3, 3, 3, 3, 3)]


def test_aggregate_sum(test_session):
    class Data(dc.DataModel):
        i: int
        f: float

    ds = list(
        dc.read_values(
            id=(1, 2, 3),
            data=(
                Data(i=10, f=1.0),
                Data(i=20, f=2.0),
                Data(i=30, f=3.0),
            ),
            ii=(20, 40, 60),
            ff=(2.0, 4.0, 6.0),
            session=test_session,
        )
        .group_by(
            t1=func.sum("data.i"),
            t2=func.sum(dc.C("data.f")),
            t3=func.sum(dc.C("ii")),
            t4=func.sum("ff"),
        )
        .to_list("t1", "t2", "t3", "t4")
    )

    assert ds == [(60, 6.0, 120, 12.0)]


def test_aggregate_min_max(test_session):
    class Data(dc.DataModel):
        i: int
        f: float
        s: str

    ds = list(
        dc.read_values(
            id=(1, 2, 3),
            data=(
                Data(i=10, f=1.0, s="a"),
                Data(i=20, f=2.0, s="b"),
                Data(i=30, f=3.0, s="c"),
            ),
            ii=(20, 40, 60),
            ff=(2.0, 4.0, 6.0),
            ss=("x", "y", "z"),
            session=test_session,
        )
        .group_by(
            t1=func.min(dc.C("data.i")),
            t2=func.min("data.f"),
            t3=func.min("data.s"),
            t4=func.max("data.i"),
            t5=func.max("data.f"),
            t6=func.max(dc.C("data.s")),
            t7=func.min("ii"),
            t8=func.min(dc.C("ff")),
            t9=func.min("ss"),
            t10=func.max(dc.C("ii")),
            t11=func.max("ff"),
        )
        .to_list("t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9", "t10", "t11")
    )

    assert ds == [(10, 1.0, "a", 30, 3.0, "c", 20, 2.0, "x", 60, 6.0)]


def test_aggregate_any_value(test_session):
    class Data(dc.DataModel):
        i: int
        f: float
        s: str

    ds = list(
        dc.read_values(
            id=(1, 2, 3),
            data=(
                Data(i=10, f=1.0, s="a"),
                Data(i=20, f=2.0, s="b"),
                Data(i=30, f=3.0, s="c"),
            ),
            ii=(20, 40, 60),
            ff=(2.0, 4.0, 6.0),
            ss=("x", "y", "z"),
            session=test_session,
        )
        .group_by(
            t1=func.any_value("data.i"),
            t2=func.any_value("data.f"),
            t3=func.any_value(dc.C("data.s")),
            t4=func.any_value(dc.C("ii")),
            t5=func.any_value(dc.C("ff")),
            t6=func.any_value("ss"),
            partition_by="id",
        )
        .order_by("id")
        .to_list("t1", "t2", "t3", "t4", "t5", "t6")
    )

    # any_value can return any value from the group,
    # so we just check that it returns a value
    assert all(isinstance(x[0], int) and x[0] in (10, 20, 30) for x in ds)
    assert all(isinstance(x[1], float) and x[1] in (1.0, 2.0, 3.0) for x in ds)
    assert all(isinstance(x[2], str) and x[2] in ("a", "b", "c") for x in ds)
    assert all(isinstance(x[3], int) and x[3] in (20, 40, 60) for x in ds)
    assert all(isinstance(x[4], float) and x[4] in (2.0, 4.0, 6.0) for x in ds)
    assert all(isinstance(x[5], str) and x[5] in ("x", "y", "z") for x in ds)


def test_funcs_disallow_complex_object_collect(test_session):
    class Rec(dc.DataModel):
        i: int

    ds = dc.read_values(
        id=(1, 2),
        rec=(Rec(i=1), Rec(i=2)),
        session=test_session,
    )

    with pytest.raises(DataChainParamsError, match="doesn't support complex object"):
        ds.group_by(res=func.collect("rec"), partition_by="id")


def test_funcs_disallow_complex_object_min(test_session):
    class Rec(dc.DataModel):
        i: int

    ds = dc.read_values(
        id=(1, 2),
        rec=(Rec(i=1), Rec(i=2)),
        session=test_session,
    )

    with pytest.raises(DataChainParamsError, match="doesn't support complex object"):
        ds.group_by(res=func.min("rec"), partition_by="id")


def test_aggregate_arg_max_min_and_tie_break(test_session):
    ds = (
        dc.read_values(
            grp=["a", "a", "a", "b", "b", "b", "ntb", "ntb", "ntb"],
            val=["m1", "m2", "m3", "m4", "m5", "m6", "ntb", "small", "big"],
            score=[10.0, 10.0, 5.0, 1.0, 1.0, 9.0, 10.0, 10.0, 10.0],
            a=[1, 2, 0, 0, 0, 1, 2, 2, 2],
            tb=[1, 3, 9, 20, 10, 5, None, 1, 5],
            tag=["b_t", "c_t", "a_t", "y", "x", "z", "m", "a", "b"],
            output={
                "grp": str,
                "val": str,
                "score": float,
                "a": int,
                "tb": int | None,
                "tag": str,
            },
            session=test_session,
        )
        .group_by(
            best=func.arg_max("val", "tb"),
            worst=func.arg_min("val", "tb"),
            bscore=func.arg_max("score", "a"),
            max_tb=func.arg_max("val", "score", tie_break="tb"),
            min_tb=func.arg_min("val", "score", tie_break="tb"),
            max_e=func.arg_max("val", dc.C("score") + dc.C("a"), tie_break="tag"),
            min_e=func.arg_min("val", dc.C("score") + dc.C("a"), tie_break="tag"),
            partition_by="grp",
        )
        .order_by("grp")
    )
    assert unwrap_optional(ds.signals_schema.values["best"]) == (str, True)
    assert unwrap_optional(ds.signals_schema.values["bscore"]) == (float, True)
    cols = ("grp", "best", "worst", "bscore", "max_tb", "min_tb", "max_e", "min_e")
    assert ds.to_list(*cols) == [
        ("a", "m3", "m1", 10.0, "m2", "m3", "m2", "m3"),
        ("b", "m4", "m6", 9.0, "m6", "m5", "m6", "m5"),
        ("ntb", "big", "small", 10.0, "big", "small", "ntb", "small"),
    ]


def test_aggregate_arg_max_min_nulls_empty_and_types(test_session):
    t1, t2, t3 = (datetime(2026, 1, d, tzinfo=UTC) for d in (1, 2, 3))
    schema = {
        "grp": str,
        "name": str | None,
        "order": float | None,
        "flag": bool,
        "ts": datetime,
        "tb": int | None,
        "tags": list[int],
    }
    base = dc.read_values(
        grp=["all_null", "all_null", "partial", "partial", "val_null", "val_null"],
        name=["x", "y", "low", "high", "present", None],
        order=[None, None, 1.0, None, 1.0, 5.0],
        flag=[False, True, True, False, True, False],
        ts=[t1, t2, t1, t3, t1, t2],
        tb=[None, None, 1, None, None, 2],
        tags=[[1], [2], [3], [4], [5], [6]],
        output=schema,
        session=test_session,
    )
    ds = base.group_by(
        best=func.arg_max("name", "order"),
        worst=func.arg_min("name", "order"),
        bflag=func.arg_max("flag", "order"),
        latest=func.arg_max("name", "ts"),
        tie_n=func.arg_max("name", "flag", tie_break="tb"),
        partition_by="grp",
    ).order_by("grp")
    assert unwrap_optional(ds.signals_schema.values["bflag"]) == (bool, True)
    assert unwrap_optional(ds.signals_schema.values["latest"]) == (str, True)
    assert ds.to_list("grp", "best", "worst", "bflag", "latest", "tie_n") == [
        ("all_null", None, None, None, "y", "y"),
        ("partial", "low", "low", True, "high", "low"),
        ("val_null", None, "present", False, None, "present"),
    ]
    empty = base.filter(dc.C("order") > 100).group_by(
        b=func.arg_max("name", "order"),
        w=func.arg_min("name", "order"),
        bt=func.arg_max("tags", "order"),
    )
    assert empty.to_records() == [{"b": None, "w": None, "bt": []}]


def test_aggregate_arg_max_min_preserves_array_type(test_session):
    ds = (
        dc.read_values(
            grp=["a", "a", "all_null", "all_null"],
            tags=[[1, 2], [3, 4], [5, 6], [7, 8]],
            meta=[{"k": 1}, {"k": 2}, {"k": 3}, {"k": 4}],
            score=[1, 2, None, None],
            output={"grp": str, "tags": list[int], "meta": dict, "score": int | None},
            session=test_session,
        )
        .group_by(
            bt=func.arg_max("tags", "score"),
            wt=func.arg_min("tags", "score"),
            bm=func.arg_max("meta", "score"),
            partition_by="grp",
        )
        .order_by("grp")
    )
    assert ds.signals_schema.values["bt"] == list[int]
    assert ds.signals_schema.values["wt"] == list[int]
    assert ds.signals_schema.values["bm"] is dict
    assert ds.to_records() == [
        {"grp": "a", "bt": [3, 4], "wt": [1, 2], "bm": {"k": 2}},
        {"grp": "all_null", "bt": [], "wt": [], "bm": {}},
    ]
    wl = ds.mutate(tl=func.array.length("bt"))
    assert wl.signals_schema.values["tl"] is int
    assert dict(wl.to_list("grp", "tl")) == {"a": 2, "all_null": 0}

    def _py_len(bt: list[int]) -> int:
        return len(bt)

    assert dict(ds.map(pl=_py_len).to_list("grp", "pl")) == {"a": 2, "all_null": 0}


# SQLite dynamic typing allows mixed int/str values in one column.
@skip_if_not_sqlite
def test_aggregate_arg_max_min_mixed_type_ordering(test_session):
    ord_expr = sa.case((dc.C("id") == 1, dc.C("num")), else_=dc.C("txt"))
    ds = dc.read_values(
        id=[1, 2],
        val=["num_row", "str_row"],
        num=[100, 0],
        txt=["0", "2"],
        session=test_session,
    ).group_by(best=func.arg_max("val", ord_expr), worst=func.arg_min("val", ord_expr))
    assert ds.to_records() == [{"best": "str_row", "worst": "num_row"}]


def test_aggregate_arg_max_and_count_distinct_disallow_complex_object(test_session):
    class Rec(dc.DataModel):
        i: int

    ds = dc.read_values(
        id=(1, 2),
        rec=(Rec(i=1), Rec(i=2)),
        opt_rec=(Rec(i=1), None),
        tags=([10], [2]),
        mixed=([1, "a"], [2, "b"]),
        meta=({"a": 1}, {"a": 2}),
        output={
            "id": int,
            "rec": Rec,
            "opt_rec": Rec | None,
            "tags": list[int],
            "mixed": list[int | str],
            "meta": dict,
        },
        session=test_session,
    )
    for agg in (
        func.arg_max("rec", "id"),
        func.arg_min("id", "rec"),
        func.arg_max("id", "id", tie_break="rec"),
        func.arg_min("id", "opt_rec"),
        func.arg_max("id", "id", tie_break="opt_rec"),
        func.count_distinct("rec"),
    ):
        with pytest.raises(DataChainParamsError):
            ds.group_by(res=agg, partition_by="id")

    for bad_col in (
        "tags",
        dc.C("tags"),
        "mixed",
        "meta",
        dc.C("meta"),
        func.collect("id"),
    ):
        for agg in (
            func.arg_max("id", bad_col),
            func.arg_min("id", bad_col),
            func.arg_max("id", "id", tie_break=bad_col),
            func.arg_min("id", "id", tie_break=bad_col),
        ):
            with pytest.raises(DataChainParamsError, match="scalar"):
                ds.group_by(res=agg, partition_by="id")

    for bad_expr in (
        dc.C("id").asc(),
        dc.C("id").desc(),
        dc.C("id").nulls_first(),
        dc.C("id").nulls_last(),
        sa.desc(dc.C("id")),
    ):
        for fn in (
            lambda e=bad_expr: func.arg_max("id", e),
            lambda e=bad_expr: func.arg_min("id", e),
            lambda e=bad_expr: func.arg_max("id", "id", tie_break=e),
            lambda e=bad_expr: func.arg_min("id", "id", tie_break=e),
        ):
            with pytest.raises(DataChainParamsError, match="ordering modifiers"):
                ds.group_by(res=fn(), partition_by="id")

    subq = (
        sa.select(sa.literal(1))
        .order_by(sa.literal(1).desc())
        .limit(1)
        .scalar_subquery()
    )
    assert ds.group_by(res=func.arg_max("id", subq + dc.C("id"))).to_records() == [
        {"res": 2}
    ]


def test_aggregate_count_distinct(test_session):
    base = dc.read_values(
        grp=["a", "a", "a", "a", "b", "b"],
        tag=["x", "x", "y", None, None, None],
        num=[1, 2, 1, 3, 10, 10],
        output={"grp": str, "tag": str | None, "num": int},
        session=test_session,
    )
    ds = base.group_by(
        ut=func.count_distinct("tag"), un=func.count_distinct("num"), partition_by="grp"
    ).order_by("grp")
    assert (
        ds.signals_schema.values["ut"] is int and ds.signals_schema.values["un"] is int
    )
    assert ds.to_records() == [
        {"grp": "a", "ut": 2, "un": 3},
        {"grp": "b", "ut": 0, "un": 1},
    ]
    empty = base.filter(dc.C("num") > 100).group_by(cd=func.count_distinct("num"))
    assert empty.signals_schema.values["cd"] is int and empty.to_records() == [
        {"cd": 0}
    ]


def test_aggregate_stddev_and_welford_stability(test_session):
    off = 1e12
    pairs = [
        ("multi", 2.0),
        ("multi", 4.0),
        ("multi", None),
        ("single", 42.0),
        ("all_null", None),
        ("all_null", None),
        ("const", 5.0),
        ("const", 5.0),
        ("large_offset", off + 1.0),
        ("large_offset", off + 2.0),
        ("large_offset", off + 3.0),
        ("large_offset", off + 4.0),
        ("inf", 1.0),
        ("inf", float("inf")),
        ("both_inf", float("-inf")),
        ("both_inf", float("inf")),
    ]
    grp, val = (list(x) for x in zip(*pairs, strict=True))
    ds = dc.read_values(
        grp=grp, val=val, output={"grp": str, "val": float | None}, session=test_session
    ).group_by(
        samp=func.stddev("val"), pop=func.stddev("val", pop=True), partition_by="grp"
    )
    assert unwrap_optional(ds.signals_schema.values["samp"]) == (float, True)
    assert unwrap_optional(ds.signals_schema.values["pop"]) == (float, True)
    rows = {r["grp"]: (r["samp"], r["pop"]) for r in ds.to_records()}
    assert rows["all_null"] == (None, None)
    assert rows["single"] == (None, 0.0)
    assert rows["const"] == (0.0, 0.0)
    assert rows["multi"] == (pytest.approx(math.sqrt(2.0)), pytest.approx(1.0))
    assert rows["large_offset"] == (
        pytest.approx(math.sqrt(5.0 / 3.0)),
        pytest.approx(math.sqrt(5.0 / 4.0)),
    )
    assert rows["inf"] == (None, None) and rows["both_inf"] == (None, None)

    non_opt = dc.read_values(grp=["a"], val=[10], session=test_session).group_by(
        samp=func.stddev("val"), pop=func.stddev("val", pop=True), partition_by="grp"
    )
    assert unwrap_optional(non_opt.signals_schema.values["samp"]) == (float, True)
    assert non_opt.to_records() == [{"grp": "a", "samp": None, "pop": 0.0}]
    empty = (
        dc.read_values(val=[10], session=test_session)
        .filter(dc.C("val") > 100)
        .group_by(samp=func.stddev("val"), pop=func.stddev("val", pop=True))
    )
    assert empty.to_records() == [{"samp": None, "pop": None}]


# SQLite rescales values >1e150; ClickHouse stddevSampStable overflows (x - mean)^2.
@skip_if_not_sqlite
def test_aggregate_stddev_extreme_magnitudes_sqlite(test_session):
    pairs = [
        ("huge", 1e308),
        ("huge", -1e308),
        ("cross_big", 0.0),
        ("cross_big", 1e150),
        ("cross_big", -1e150),
        ("cross_big", 1e151),
        ("cross_small", 0.0),
        ("cross_small", 9.9e-151),
        ("cross_small", -9.9e-151),
        ("cross_small", 9.9e-151),
        ("cross_small", -9.9e-151),
        ("cross_small", 1e-150),
    ]
    grp, val = (list(x) for x in zip(*pairs, strict=True))
    ds = dc.read_values(grp=grp, val=val, session=test_session).group_by(
        samp=func.stddev("val"), pop=func.stddev("val", pop=True), partition_by="grp"
    )
    rows = {r["grp"]: (r["samp"], r["pop"]) for r in ds.to_records()}
    assert rows["huge"] == (
        pytest.approx(math.sqrt(2.0) * 1e308),
        pytest.approx(1e308),
    )
    big_mean = 1e151 / 4.0
    big_var_sum = (
        big_mean**2
        + (1e150 - big_mean) ** 2
        + (-1e150 - big_mean) ** 2
        + (1e151 - big_mean) ** 2
    )
    assert rows["cross_big"] == (
        pytest.approx(math.sqrt(big_var_sum / 3.0)),
        pytest.approx(math.sqrt(big_var_sum / 4.0)),
    )
    small_vals = [0.0, 0.99, -0.99, 0.99, -0.99, 1.0]
    small_mean = sum(small_vals) / len(small_vals)
    small_var_sum = sum((x - small_mean) ** 2 for x in small_vals)
    assert rows["cross_small"] == (
        pytest.approx(math.sqrt(small_var_sum / 5.0) * 1e-150, rel=1e-4, abs=0),
        pytest.approx(math.sqrt(small_var_sum / 6.0) * 1e-150, rel=1e-4, abs=0),
    )
