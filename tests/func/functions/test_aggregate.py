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


def test_aggregate_where_all_ten_aggregates_and_empty_groups(test_session):
    ok = dc.C("ok")
    base = dc.read_values(
        grp=["a", "a", "a", "a", "b", "b", "c"],
        val=[2.0, 4.0, 4.0, float("inf"), 10.0, 20.0, 5.0],
        ival=[10, 20, 30, 99, 5, 15, 7],
        opt_ival=[10, None, 30, 99, 5, None, 7],
        tag=["x", "y", "x", "bad", "m", "n", "solo"],
        score=[1.0, 5.0, 5.0, 99.0, 2.0, 8.0, 3.0],
        tb=[1, 2, 9, 100, 1, 2, 1],
        ok=[True, True, True, False, False, False, True],
        tags=[[1], [2, 3], [4], [99], [5], [6], [7]],
        meta=[{"k": 1}, {"k": 2}, {"k": 3}, {"k": 9}, {"k": 5}, {"k": 6}, {"k": 7}],
        session=test_session,
    )
    ds = base.group_by(
        cnt=func.count(where=ok),
        cnt_opt=func.count("opt_ival", where=ok),
        cnt_tags=func.count("tags", where=ok),
        cnt_meta=func.count("meta", where=ok),
        total=func.sum("ival", where=ok),
        mean=func.avg("ival", where=ok),
        lo=func.min("tag", where=ok),
        hi=func.max("tag", where=ok),
        av_tag=func.any_value("tag", where=ok),
        av_tags=func.any_value("tags", where=ok),
        av_meta=func.any_value("meta", where=ok),
        cd_tag=func.count_distinct("tag", where=ok),
        sd_samp=func.stddev("val", where=ok),
        sd_pop=func.stddev("val", pop=True, where=ok),
        best_tag=func.arg_max("tag", "score", tie_break="tb", where=ok),
        worst_tag=func.arg_min("tag", "score", tie_break="tb", where=ok),
        best_tags=func.arg_max("tags", "score", tie_break="tb", where=ok),
        best_meta=func.arg_max("meta", "score", tie_break="tb", where=ok),
        partition_by="grp",
    ).order_by("grp")

    schema = ds.signals_schema.values
    cnt_cols = ("cnt", "cnt_opt", "cnt_tags", "cnt_meta", "cd_tag")
    assert all(schema[k] is int for k in cnt_cols)
    assert schema["av_tags"] == list[int] and schema["best_tags"] == list[int]
    assert schema["av_meta"] is dict and schema["best_meta"] is dict
    opt_cols = {
        "total": int,
        "mean": float,
        "lo": str,
        "hi": str,
        "av_tag": str,
        "sd_samp": float,
        "sd_pop": float,
        "best_tag": str,
        "worst_tag": str,
    }
    assert all(unwrap_optional(schema[k]) == (t, True) for k, t in opt_cols.items())

    for view in (ds, ds.persist().order_by("grp")):
        rows = {r["grp"]: r for r in view.to_records()}
        a, b, c = rows["a"], rows["b"], rows["c"]
        assert [a[k] for k in cnt_cols] == [3, 2, 3, 3, 2]
        assert (a["total"], a["mean"], a["lo"], a["hi"]) == (60, 20.0, "x", "y")
        assert a["av_tag"] in {"x", "y"} and a["av_tags"] in ([1], [2, 3], [4])
        assert a["av_meta"] in ({"k": 1}, {"k": 2}, {"k": 3})
        assert a["sd_samp"] == pytest.approx(math.sqrt(4.0 / 3.0))
        assert a["sd_pop"] == pytest.approx(math.sqrt(8.0 / 9.0))
        assert (a["best_tag"], a["worst_tag"]) == ("x", "x")
        assert (a["best_tags"], a["best_meta"]) == ([4], {"k": 3})
        assert (b["cnt"], b["cnt_opt"], b["cd_tag"]) == (0, 0, 0)
        assert (b["av_tags"], b["av_meta"], b["best_tags"], b["best_meta"]) == (
            [],
            {},
            [],
            {},
        )
        assert all(b[k] is None for k in opt_cols)
        assert (c["av_tag"], c["cd_tag"], c["sd_samp"]) == ("solo", 1, None)
        assert (c["best_tag"], c["worst_tag"]) == ("solo", "solo")
        assert c["sd_pop"] == pytest.approx(0.0)

    with pytest.raises(DataChainParamsError, match="must evaluate to bool"):
        base.group_by(bad=func.count(where=dc.C("ival")), partition_by="grp")
    for fn, col in ((func.min, "tags"), (func.max, "meta")):
        with pytest.raises(DataChainParamsError, match="requires a scalar"):
            base.group_by(bad=fn(col, where=ok), partition_by="grp")


def test_aggregate_where_predicates_nulls_and_nested_binds(test_session):
    c = dc.C
    base = dc.read_values(
        grp=["g1", "g1", "g1", "g1", "g2", "g2"],
        path=["train/a", "train/bb", "eval/ccc", "train/dddd", "eval/e", "test/ff"],
        score=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        n=[1, 2, 9, 2, 2, 4],
        k=[1, 2, 3, 2, 2, 9],
        cond=[1, 0, None, 1, None, None],
        tag=["ok", None, "ok", "bad", "ok", "bad"],
        flag=[True, True, False, True, None, False],
        session=test_session,
    )
    plen = func.string.length("path")
    aggs = {
        "c_and": func.count(where=(c("score") >= 2.0) & c("tag").is_not(None)),
        "s_or": func.sum("score", where=(c("tag") == "bad") | ~c("flag")),
        "c_in": func.count(where=c("tag").in_(["ok", "bad"])),
        "c_pref": func.count(where=c("path").startswith("train/")),
        "s_len": func.sum("score", where=plen > 7),
        "c_isnone": func.count(where=func.isnone("tag")),
        "c_ifelse": func.count(where=func.ifelse(c("score") > 3.0, True, False)),
        "c_func_and": func.count(
            where=func.and_(c("flag"), func.not_(func.isnone("tag")))
        ),
        "c_bind": func.count(where=c("score") == plen - 6),
        "s_case": func.sum(
            "n", where=func.case((c("n") == plen - 6, True), else_=False)
        ),
        "c_2lvl": func.count(where=c("n") == func.ifelse(c("k") == plen - 6, 2, 1)),
        "c_null_eq": func.count(where=c("cond") == 1),
        "c_null_ne": func.count(where=c("cond") != 1),
        "c_flag": func.count(where=c("flag")),
        "c_not_flag": func.count(where=~c("flag")),
        "s_flag": func.sum("score", where=c("flag")),
    }
    ds = base.group_by(partition_by="grp", **aggs).order_by("grp")
    assert ds.to_list("grp", *aggs) == [
        ("g1", 2, 7.0, 3, 3, 9.0, 1, 1, 2, 3, 3, 1, 2, 1, 3, 1, 7.0),
        ("g2", 2, 6.0, 2, 0, None, 0, 2, 0, 0, None, 0, 0, 0, 0, 1, None),
    ]


def test_aggregate_where_datamodel_and_tagged_unions(test_session):
    c = dc.C

    class Meta(dc.DataModel):
        i: int
        f: float
        ok: bool

    class ArmA(dc.DataModel):
        x: int

    class ArmB(dc.DataModel):
        y: str

    aggs = {
        "cnt": func.count(where=c("meta.i") > 15),
        "sum_ok": func.sum("meta.i", where=c("meta.ok")),
        "avg_hi": func.avg("meta.f", where=(c("meta.i") > 15) & c("meta.ok")),
        "min_ok": func.min("meta.i", where=c("meta.ok")),
        "max_ok": func.max("meta.i", where=c("meta.ok")),
        "opt_kept": func.count("opt", where=c("meta.ok")),
        "union_kept": func.count("union", where=c("meta.ok")),
        "union_not_kept": func.count("union", where=~c("meta.ok")),
        "present_fn": func.count(where=func.not_(func.isnone("opt"))),
    }
    ds = (
        dc.read_values(
            grp=["g1", "g1", "g1", "g2", "g2"],
            meta=[
                Meta(i=10, f=1.0, ok=True),
                Meta(i=20, f=2.0, ok=True),
                Meta(i=30, f=3.0, ok=False),
                Meta(i=5, f=0.5, ok=False),
                Meta(i=15, f=1.5, ok=False),
            ],
            opt=[ArmA(x=1), None, ArmA(x=2), None, ArmA(x=3)],
            union=[ArmA(x=1), ArmB(y="hi"), ArmA(x=2), ArmB(y="yo"), None],
            output={
                "grp": str,
                "meta": Meta,
                "opt": ArmA | None,
                "union": ArmA | ArmB | None,
            },
            session=test_session,
        )
        .group_by(partition_by="grp", **aggs)
        .order_by("grp")
    )

    assert ds.signals_schema.values["opt_kept"] is int
    assert ds.signals_schema.values["union_kept"] is int
    assert ds.to_list("grp", *aggs) == [
        ("g1", 2, 30, 2.0, 10, 20, 1, 2, 1, 2),
        ("g2", 0, None, None, None, None, 0, 0, 1, 1),
    ]


def test_aggregate_where_composition_window_group_runs_and_ds_c(test_session):
    c = dc.C
    base = dc.read_values(
        grp=["a", "a", "a", "a", "b", "b"],
        ts=[1, 2, 3, 4, 1, 2],
        arm=["treat", "treat", "ctrl", "ctrl", "treat", "treat"],
        ok=[1.0, 0.0, 0.0, 0.0, 1.0, 1.0],
        x=[10, 20, 30, 40, 5, 15],
        flag=[True, False, True, False, False, True],
        session=test_session,
    )
    is_treat, is_ctrl = c("arm") == "treat", c("arm") == "ctrl"

    comp = base.group_by(
        diff=func.avg("ok", where=is_treat) - func.avg("ok", where=is_ctrl),
        share=func.count(where=is_treat) * 1.0 / func.count(),
        ratio=func.sum("x", where=is_treat) * 1.0 / func.count(where=is_treat),
        c_flag=func.count(where=base.c("flag")),
        s_flag=func.sum(base.c("x"), where=base.c("flag")),
        partition_by="grp",
    ).order_by("grp")
    assert unwrap_optional(comp.signals_schema.values["diff"]) == (float, True)
    assert comp.to_list("grp", "diff", "share", "ratio", "c_flag", "s_flag") == [
        ("a", pytest.approx(0.5), pytest.approx(0.5), pytest.approx(15.0), 2, 40),
        ("b", None, pytest.approx(1.0), pytest.approx(10.0), 1, 15),
    ]
    assert base.filter(~base.c("flag")).order_by("grp", "x").to_list("grp", "x") == [
        ("a", 20),
        ("a", 40),
        ("b", 5),
    ]

    w = func.window(partition_by="grp")
    win = base.mutate(
        treat_n=func.count(where=is_treat).over(w),
        ctrl_sum=func.sum("x", where=is_ctrl).over(w),
    ).order_by("grp", "x")
    assert win.signals_schema.values["treat_n"] is int
    assert unwrap_optional(win.signals_schema.values["ctrl_sum"]) == (int, True)
    assert (
        win.to_list("grp", "treat_n", "ctrl_sum")
        == [("a", 2, 70)] * 4 + [("b", 2, None)] * 2
    )

    runs = base.group_runs(
        is_treat,
        partition_by="grp",
        time="ts",
        hi_cnt=func.count(where=c("x") >= 20),
        hi_sum=func.sum("x", where=c("x") >= 20),
    ).order_by("grp", "start")
    assert runs.signals_schema.values["hi_cnt"] is int
    assert unwrap_optional(runs.signals_schema.values["hi_sum"]) == (int, True)
    assert runs.to_list("grp", "start", "hi_cnt", "hi_sum") == [
        ("a", 1, 1, 20),
        ("b", 1, 0, None),
    ]


def test_any_value_with_no_matching_sales(test_session):
    sales = dc.read_values(price=[2, 3], session=test_session)
    expensive = sales.filter(dc.C.price > 10)
    result = expensive.group_by(example=func.any_value("price"))
    assert result.to_values("example") == [None]
    assert result.schema["example"] == int | None


def test_mutate_keeps_each_sale_with_the_total(test_session):
    sales = dc.read_values(price=[2, 3], session=test_session)
    result = sales.mutate(total=func.sum("price")).order_by("price")
    assert result.to_list("price", "total") == [(2, 5), (3, 5)]


def test_sum_with_model_column(test_session):
    downloads = dc.read_values(
        file=[dc.File(path="a.txt"), dc.File(path="b.txt")],
        size=[20, 30],
        session=test_session,
    )
    assert downloads.sum("size") == 50
