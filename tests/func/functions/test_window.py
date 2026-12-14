from datetime import UTC, datetime, timedelta, timezone

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql, sqlite

import datachain as dc
from datachain import C, func
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.utils import DataChainParamsError
from tests.utils import clickhouse_dialect

_CH = clickhouse_dialect()


def test_window_partition_order_and_unpartitioned(test_session):
    w_m = func.window(partition_by=["ep", "s"], order_by=["ts", C("seq").desc()])
    w_d = func.window(partition_by=["ep", "s"], order_by=["ts", "seq"], desc=True)
    ds = dc.read_values(
        ep=["e1", "e1", "e1", "e1", "e2", "e2"],
        s=["cam", "cam", "cam", "imu", "cam", "cam"],
        ts=[1, 1, 2, 1, 1, 2],
        seq=[10, 20, 5, 1, 1, 2],
        session=test_session,
    ).mutate(rn=func.row_number().over(w_m), rnd=func.row_number().over(w_d))
    assert sorted(ds.to_list("ep", "s", "ts", "seq", "rn", "rnd")) == [
        ("e1", "cam", 1, 10, 2, 3),
        ("e1", "cam", 1, 20, 1, 2),
        ("e1", "cam", 2, 5, 3, 1),
        ("e1", "imu", 1, 1, 1, 1),
        ("e2", "cam", 1, 1, 1, 2),
        ("e2", "cam", 2, 2, 2, 1),
    ]
    ds2 = dc.read_values(
        g=["a", "a", "b"], ts=[30, 10, 20], v=[3, 1, 2], session=test_session
    ).mutate(
        grn=func.row_number().over(func.window(order_by="ts")),
        gs=func.sum("v").over(func.window(partition_by="g")),
        gc=func.count().over(func.window(partition_by="g")),
    )
    assert (ds2.schema["grn"], ds2.schema["gs"], ds2.schema["gc"]) == (int, int, int)
    assert sorted(ds2.to_list("ts", "grn", "gs", "gc")) == [
        (10, 1, 4, 2),
        (20, 2, 2, 1),
        (30, 3, 4, 2),
    ]


def test_lag_and_lead_defaults_offsets_and_nulls(test_session):
    w = func.window(partition_by="g", order_by="ts")
    dt0, dt1, dt2 = (datetime(y, 1, 1, tzinfo=UTC) for y in (2020, 2025, 2026))
    ds = dc.read_values(
        g=["a", "a", "a", "b"],
        ts=[1, 2, 3, 1],
        v=[10, 20, 30, 100],
        ov=[10, None, 30, None],
        s=["x", "y", "z", "p"],
        vf=[1.5, 2.5, 3.5, 4.5],
        vof=[1.5, None, 3.5, None],
        dt=[dt1, dt2, dt1, dt2],
        session=test_session,
    ).mutate(
        lv=func.lag("v").over(w),
        lv2=func.lag("v", 2).over(w),
        lv_d=func.lag("v", 1, -1).over(w),
        lv0=func.lag("v", 0).over(w),
        nv=func.lead("v", 1, 999).over(w),
        lov=func.lag("ov", 1, 0).over(w),
        lcd=func.lag("v", 1, C("ov")).over(w),
        lsd=func.lag("s", 1, "start").over(w),
        lvf=func.lag("vf", 1, 0).over(w),
        nvfl=func.lead("vf", 1, func.literal(0)).over(w),
        lvfc=func.lag("vf", 1, C("v")).over(w),
        lvof=func.lag("vof", 1, 0).over(w),
        pdt=func.lag("dt", 1).over(w),
        pdtd=func.lag("dt", 1, dt0).over(w),
    )
    assert ds.schema["lv"] == int | None and ds.schema["lov"] == int | None
    assert (ds.schema["lv_d"], ds.schema["lv0"], ds.schema["lsd"]) == (int, int, str)
    assert (ds.schema["lvf"], ds.schema["nvfl"], ds.schema["lvfc"]) == (
        float,
        float,
        float,
    )
    assert ds.schema["lvof"] == float | None and ds.schema["pdt"] == datetime | None
    rows = sorted(ds.to_records(), key=lambda r: (r["g"], r["ts"]))
    assert [r["lv"] for r in rows] == [None, 10, 20, None]
    assert [r["lv2"] for r in rows] == [None, None, 10, None]
    assert [r["lv_d"] for r in rows] == [-1, 10, 20, -1]
    assert [r["lv0"] for r in rows] == [10, 20, 30, 100]
    assert [r["nv"] for r in rows] == [20, 30, 999, 999]
    assert [r["lov"] for r in rows] == [0, 10, None, 0]
    assert [r["lcd"] for r in rows] == [10, 10, 20, None]
    assert [r["lsd"] for r in rows] == ["start", "x", "y", "start"]
    assert [r["lvf"] for r in rows] == [0.0, 1.5, 2.5, 0.0]
    assert [r["nvfl"] for r in rows] == [2.5, 3.5, 0.0, 0.0]
    assert [r["lvfc"] for r in rows] == [10.0, 1.5, 2.5, 100.0]
    assert [r["lvof"] for r in rows] == [0.0, 1.5, None, 0.0]
    assert [r["pdt"] for r in rows] == [None, dt1, dt2, None]
    assert [r["pdtd"] for r in rows] == [dt0, dt1, dt2, dt0]
    assert all(type(r["lvf"]) is float and type(r["lvfc"]) is float for r in rows)


def test_window_bytes_and_array_lag_lead_first(test_session):
    w = func.window(partition_by="g", order_by="ts")
    w_empty = func.window(partition_by="g", order_by="ts", rows=(-2, -1))
    ds = dc.read_values(
        g=["a", "a", "a"],
        ts=[1, 2, 3],
        raw=[b"aa", b"bb", b"\x00cc"],
        oraw=[None, b"ok", None],
        arr=[[1, 2], [3], []],
        session=test_session,
    ).mutate(
        lr=func.lag("raw", 1).over(w),
        nr=func.lead("raw", 1, b"end").over(w),
        lag_d=func.lag("oraw", 1, b"\x00\xff").over(w),
        fr=func.first("raw").over(w_empty),
        la=func.lag("arr", 1, []).over(w),
    )
    assert ds.schema["lr"] == bytes | None and ds.schema["nr"] is bytes
    assert ds.schema["lag_d"] == bytes | None and ds.schema["la"] == list[int]
    assert ds.order_by("ts").to_list("lr", "nr", "lag_d", "fr", "la") == [
        (None, b"bb", b"\x00\xff", None, []),
        (b"aa", b"\x00cc", None, b"aa", [1, 2]),
        (b"bb", b"end", b"ok", b"aa", [3]),
    ]
    with pytest.raises(DataChainParamsError, match="incompatible with column type"):
        ds.mutate(bad=func.lag("arr", 1, ["wrong"]).over(w))


def test_aggregate_over_rows_and_range_frames(test_session):
    wr = func.window(partition_by="g", order_by="ts", rows=(-2, 0))
    wc = func.window(partition_by="g", order_by="ts", rows=(None, 0))
    ws = func.window(partition_by="g", order_by="ts", rows=(0, None))
    wp = func.window(partition_by="g", order_by="ts", rows=(-2, -1))
    ds = dc.read_values(
        g=["a", "a", "a", "a", "b"],
        ts=[1, 2, 3, 4, 1],
        v=[10, 20, 30, 40, 5],
        session=test_session,
    ).mutate(
        rs=func.sum("v").over(wr),
        ra=func.avg("v").over(wr),
        rn=func.min("v").over(wr),
        rx=func.max("v").over(wr),
        rc=func.count("v").over(wr),
        cs=func.sum("v").over(wc),
        ss=func.sum("v").over(ws),
        ps=func.sum("v").over(wp),
        pa=func.avg("v").over(wp),
        pc=func.count("v").over(wp),
    )
    assert ds.schema["rs"] is int and ds.schema["ra"] is float
    assert ds.schema["ps"] == int | None and ds.schema["pa"] == float | None
    rows = [
        (
            r["rs"],
            r["ra"],
            r["rn"],
            r["rx"],
            r["rc"],
            r["cs"],
            r["ss"],
            r["ps"],
            r["pa"],
            r["pc"],
        )
        for r in ds.order_by("g", "ts").to_records()
    ]
    assert rows == [
        (10, 10.0, 10, 10, 1, 10, 100, None, None, 0),
        (30, 15.0, 10, 20, 2, 30, 90, 10, 10.0, 1),
        (60, 20.0, 10, 30, 3, 60, 70, 30, 15.0, 2),
        (90, 30.0, 20, 40, 3, 100, 40, 50, 25.0, 2),
        (5, 5.0, 5, 5, 1, 5, 5, None, None, 0),
    ]
    w_rng = func.window(partition_by="g", order_by="ts", range_=(-3, 0))
    ds_r = dc.read_values(
        g=["a"] * 4, ts=[1, 2, 5, 10], v=[10, 20, 30, 40], session=test_session
    ).mutate(rsum=func.sum("v").over(w_rng), rcnt=func.count().over(w_rng))
    assert ds_r.order_by("ts").to_list("ts", "rsum", "rcnt") == [
        (1, 10, 1),
        (2, 30, 2),
        (5, 50, 2),
        (10, 40, 1),
    ]


def test_window_validation_errors(test_session):
    for kw, match in (
        (
            {"partition_by": "a", "order_by": "b", "rows": (-1, 0), "range_": (-1, 0)},
            "both 'rows' and 'range_'",
        ),
        ({"order_by": "b", "rows": (1,)}, "expected a 2-tuple"),
        ({"order_by": "b", "rows": (True, 0)}, "expected int or None"),
        ({"order_by": "b", "rows": (2, 1)}, "start cannot be greater than end"),
        ({"order_by": "b", "range_": (0, -1)}, "start cannot be greater than end"),
        ({"partition_by": 123, "order_by": "b"}, "Invalid partition_by"),
        ({"partition_by": "a", "order_by": ["b", 123]}, "Invalid order_by element"),
        ({"partition_by": "a", "range_": (-1, 0)}, "requires 'order_by'"),
        (
            {"partition_by": "a", "order_by": ["a", "b"], "range_": (-1, 0)},
            "single 'order_by'",
        ),
    ):
        with pytest.raises(DataChainParamsError, match=match):
            func.window(**kw)
    with pytest.raises(TypeError, match="takes from 0 to 3 positional arguments"):
        func.window("a", "b", False, (-1, 0))  # type: ignore[misc]
    with pytest.raises(TypeError, match="takes from 0 to 3 positional arguments"):
        func.window("a", "b", False, None, (-1, 0))  # type: ignore[misc]

    for bad in (-1, 1.5, True, "1"):
        with pytest.raises(DataChainParamsError, match="non-negative integer"):
            func.lag("v", offset=bad)  # type: ignore[arg-type]
    with pytest.raises(DataChainParamsError, match="non-negative integer"):
        func.lead("v", offset=-1)

    class Rec(dc.DataModel):
        i: int

    ch = dc.read_values(
        a=["x", "y"],
        b=[1, 2],
        s=["p", "q"],
        flag=[True, False],
        rec=[Rec(i=1), Rec(i=2)],
        dt=[datetime(2025, 1, 1, tzinfo=UTC), datetime(2025, 1, 2, tzinfo=UTC)],
        session=test_session,
    )
    w = func.window(partition_by="a", order_by="b")
    calls = [
        (lambda: func.row_number().over("bad"), "requires a Window specification"),  # type: ignore[arg-type]
        (lambda: func.rand().over(w), "doesn't support window"),
        (lambda: func.any_value("b").over(w), "doesn't support window"),
        (lambda: ch.mutate(p=func.lag("b")), "requires over\\(\\) clause"),
        (lambda: ch.mutate(n=func.lead("b")), "requires over\\(\\) clause"),
        (lambda: ch.mutate(x=func.lag("b", 1, "zz").over(w)), "incompatible"),
        (lambda: ch.mutate(x=func.lag("b", 1, True).over(w)), "incompatible"),
        (lambda: ch.mutate(x=func.lead("s", 1, 0).over(w)), "incompatible"),
        (
            lambda: ch.mutate(x=func.sum("rec").over(w)),
            "Function sum doesn't support complex object",
        ),
    ]
    for col in ("a", "dt", "flag"):
        calls.append(
            (
                lambda col=col: ch.mutate(
                    x=func.sum("b").over(func.window(order_by=col, range_=(-1, 0)))
                ),
                "numeric",
            )
        )
    for call, match in calls:
        with pytest.raises(DataChainParamsError, match=match):
            call()


def test_lag_lead_ignores_window_frame_sqlite(test_session):
    chain = dc.read_values(
        g=["a", "a", "a"], ts=[1, 2, 3], v=[10, 20, 30], session=test_session
    )
    wf = func.window(partition_by="g", order_by="ts", rows=(-2, 0))
    wp = func.window(partition_by="g", order_by="ts", rows=(-2, -1))
    sql = str(
        func.lag("v", 1)
        .over(wf)
        .get_column(chain.signals_schema)
        .compile(dialect=sqlite.dialect())
    ).upper()
    assert "2 PRECEDING" not in sql and "CAST(" in sql
    assert "ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING" in sql
    ds = chain.mutate(
        pv=func.lag("v", 1).over(wf),
        nv=func.lead("v", 1).over(wf),
        pf=func.first("v").over(wp),
    )
    assert ds.schema["pf"] == int | None
    assert ds.order_by("ts").to_list("ts", "pv", "nv", "pf") == [
        (1, None, 20, None),
        (2, 10, 30, 10),
        (3, 20, None, 10),
    ]


def test_lag_lead_clickhouse_and_postgres_sql_compilation():
    schema = SignalSchema(
        {"g": str, "ts": int, "v": int, "vf": float, "opt": int | None, "raw": bytes}
    )  # type: ignore[dict-item]
    w = func.window(partition_by="g", order_by="ts")
    wf = func.window(partition_by="g", order_by="ts", rows=(-2, 0))
    wr = func.window(partition_by="g", order_by="ts", range_=(-2, 0))
    wp = func.window(partition_by="g", order_by="ts", rows=(-2, -1))
    ff = "ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING"

    def comp(e, d=_CH, lit=False):
        return (
            e.get_column(schema),
            str(
                e.get_column(schema).compile(
                    dialect=d, compile_kwargs={"literal_binds": True} if lit else {}
                )
            ),
        )

    lc, lsql = comp(func.lag("v", 1).over(w))
    assert lc.type.dc_nullable is True and "lagInFrame(CAST(v AS" in lsql and ff in lsql
    _, nsql = comp(func.lead("v", 2).over(wf))
    assert "leadInFrame(CAST(v AS" in nsql and ff in nsql and "2 PRECEDING" not in nsql
    l0c, l0sql = comp(func.lag("v", 0).over(wr))
    assert (
        l0c.type.dc_nullable is False
        and "lagInFrame(v, 0)" in l0sql
        and "RANGE" not in l0sql
    )
    _, ldef = comp(func.lead("v", 1, -1).over(w), lit=True)
    assert (
        f"leadInFrame(v, 1, -1) OVER (PARTITION BY g ORDER BY ts ASC NULLS LAST {ff})"
        in ldef
    )
    fltc, fltsql = comp(func.lag("vf", 1, 0).over(w), lit=True)
    assert fltc.type.dc_nullable is False and "lagInFrame(vf, 1, 0.0)" in fltsql
    optc, optsql = comp(func.lag("opt", 1, C("v")).over(w))
    assert (
        optc.type.dc_nullable is True
        and "lagInFrame(CAST(opt AS" in optsql
        and ", 1, CAST(v AS" in optsql
    )
    _, bsql = comp(func.lead("raw", 1, b"end").over(w), lit=True)
    assert "leadInFrame(raw, 1, unhex('656e64'))" in bsql
    for d in (_CH, postgresql.dialect()):
        assert "CASE WHEN" in comp(func.sum("v").over(wp), d=d)[1].upper()
    _, pgsql = comp(func.lag("v", 1).over(wf), d=postgresql.dialect())
    assert "lag(" in pgsql and "lagInFrame" not in pgsql and ff in pgsql.upper()


def test_group_by_rejects_windowed_functions(test_session):
    chain = dc.read_values(
        g=["a", "a", "b"], ts=[1, 2, 1], v=[10, 20, 30], session=test_session
    )
    w = func.window(partition_by="g", order_by="ts")
    for bad in (
        func.sum("v").over(w) + 1,
        func.case((C("g") == "a", func.lag("v").over(w)), else_=0),
        func.ifelse(C("g") == "a", 0, func.lag("v").over(w)),
        func.lag("v", 1, func.first("v").over(w)),
    ):
        with pytest.raises(DataChainParamsError, match="cannot be used in group_by"):
            chain.group_by(s=bad, partition_by="g")
    for bp in (func.row_number().over(w), C("v") + func.lag("v").over(w)):
        with pytest.raises(DataChainParamsError, match="cannot be used in group_by"):
            chain.group_by(n=func.count(), partition_by=bp)


def test_compound_column_expr_and_nulls_last(test_session):
    w = func.window(partition_by="g", order_by="ts")
    ds = dc.read_values(
        g=["a", "a", "a"],
        ts=[10, 20, 40],
        v=[2, 4, 8],
        s=["idle", "idle", "moving"],
        session=test_session,
    ).mutate(
        sdt=(C("ts") + 1) - func.lag("ts", 1).over(w),
        rat=C("v") / func.lag("v", 1).over(w),
        dbl=(C("v") * 2) != func.lag("v", 1).over(w),
        chg=C("s") != func.lag("s", 1, "").over(w),
    )
    assert ds.schema["sdt"] == int | None and ds.schema["rat"] == float | None
    assert ds.schema["dbl"] == bool | None and ds.schema["chg"] is bool
    assert ds.order_by("ts").to_list("ts", "sdt", "rat", "dbl", "chg") == [
        (10, None, None, None, True),
        (20, 11, 2.0, True, False),
        (40, 21, 2.0, True, True),
    ]
    dsn = dc.read_values(
        g=["a", "a", "a"], id=[1, 2, 3], k=[20, None, 10], session=test_session
    ).mutate(
        ra=func.row_number().over(
            func.window(partition_by="g", order_by="k", desc=False)
        ),
        rd=func.row_number().over(
            func.window(partition_by="g", order_by="k", desc=True)
        ),
    )
    assert dict(dsn.to_list("id", "ra")) == {3: 1, 1: 2, 2: 3} and dict(
        dsn.to_list("id", "rd")
    ) == {1: 1, 3: 2, 2: 3}


def test_window_sum_bool_and_nullable_bool(test_session):
    wc = func.window(partition_by="g", order_by="s", rows=(None, 0))
    wp = func.window(partition_by="g", order_by="s", rows=(-2, -1))
    ds = dc.read_values(
        g=["a", "a", "a", "b", "b"],
        s=[1, 2, 3, 1, 2],
        err=[True, False, True, False, False],
        opt=[True, None, True, None, None],
        session=test_session,
    ).mutate(
        ce=func.sum("err").over(wc),
        pe=func.sum("err").over(wp),
        co=func.sum("opt").over(wc),
    )
    assert (
        ds.schema["ce"] is int
        and ds.schema["pe"] == int | None
        and ds.schema["co"] == int | None
    )
    rows = sorted(ds.to_list("g", "s", "ce", "pe", "co"))
    assert rows == [
        ("a", 1, 1, None, 1),
        ("a", 2, 1, 1, 1),
        ("a", 3, 2, 1, 2),
        ("b", 1, 0, None, None),
        ("b", 2, 0, 0, None),
    ]
    assert all(type(r[2]) is int and (r[3] is None or type(r[3]) is int) for r in rows)


def test_timestamp_diff_columns_lag_lead_and_group_by(test_session):
    t0 = datetime(2026, 11, 7, 12, 0, 0, 0, tzinfo=UTC)
    t0p2 = t0.astimezone(timezone(timedelta(hours=2)))
    t1, t2, t3 = (
        t0 + timedelta(seconds=1, microseconds=234567),
        t0 + timedelta(microseconds=42),
        t0 - timedelta(seconds=5, microseconds=500000),
    )
    ds = dc.read_values(
        id=[1, 2, 3, 4],
        st=[t0] * 4,
        et=[t1, t2, t3, t0],
        oe=[t1, None, t3, t0],
        session=test_session,
    ).mutate(
        dc_=func.timestamp_diff(C("et"), C("st")),
        do_=func.timestamp_diff(C("oe"), "st"),
        dl_=func.timestamp_diff("et", t0p2),
        dsl_=func.timestamp_diff(C("et"), func.literal(t0p2)),
    )
    assert ds.schema["dc_"] is float and ds.schema["do_"] == float | None
    for (rid, dc_, do_, dl_, dsl_), exp in zip(
        ds.order_by("id").to_list("id", "dc_", "do_", "dl_", "dsl_"),
        [1.234567, 0.000042, -5.5, 0.0],
        strict=True,
    ):
        assert (
            dc_ == pytest.approx(exp, abs=1e-9)
            and dl_ == pytest.approx(exp, abs=1e-9)
            and dsl_ == pytest.approx(exp, abs=1e-9)
        )
        assert do_ is None if rid == 2 else do_ == pytest.approx(exp, abs=1e-9)

    base = datetime(2026, 11, 7, 10, 0, 0, tzinfo=UTC)
    w = func.window(partition_by="ep", order_by="ts")
    ch = dc.read_values(
        ep=["ep1", "ep1", "ep1", "ep2", "ep2"],
        ts=[
            base,
            base + timedelta(seconds=2, microseconds=500000),
            base + timedelta(seconds=2, microseconds=500123),
            base + timedelta(seconds=10),
            base + timedelta(seconds=15, microseconds=250000),
        ],
        session=test_session,
    )
    dsw = ch.mutate(
        dp=func.timestamp_diff(C("ts"), func.lag("ts", 1).over(w)),
        dn=func.timestamp_diff(func.lead("ts", 1).over(w), C("ts")),
        dpd=func.timestamp_diff(C("ts"), func.lag("ts", 1, base).over(w)),
    )
    assert dsw.schema["dp"] == float | None and dsw.schema["dpd"] is float
    expected = [
        (None, 2.5, 0.0),
        (2.5, 0.000123, 2.5),
        (0.000123, None, 0.000123),
        (None, 5.25, 10.0),
        (5.25, None, 5.25),
    ]
    for (dp, dn, dpd), (ep, en, ed) in zip(
        dsw.order_by("ep", "ts").to_list("dp", "dn", "dpd"), expected, strict=True
    ):
        assert dp == (None if ep is None else pytest.approx(ep, abs=1e-9))
        assert dn == (None if en is None else pytest.approx(en, abs=1e-9))
        assert dpd == pytest.approx(ed, abs=1e-9)
    grp = ch.group_by(
        partition_by="ep", dur=func.timestamp_diff(func.max("ts"), func.min("ts"))
    ).order_by("ep")
    assert grp.schema["dur"] is float and grp.to_values("dur") == [
        pytest.approx(2.500123, abs=1e-9),
        pytest.approx(5.25, abs=1e-9),
    ]


def test_timestamp_diff_validation_and_dialect_compilation(test_session):
    base = datetime(2026, 11, 7, 10, 0, 0, tzinfo=UTC)
    chain = dc.read_values(
        ep=["e1", "e1"],
        ts=[base, base + timedelta(seconds=1)],
        n=[1, 2],
        session=test_session,
    )
    w = func.window(partition_by="ep", order_by="ts")
    with pytest.raises(DataChainParamsError, match="requires datetime arguments"):
        chain.mutate(bad=func.timestamp_diff("n", "ts"))
    with pytest.raises(DataChainParamsError, match="expects 'start'"):
        func.timestamp_diff("ts", 123)  # type: ignore[arg-type]
    with pytest.raises(DataChainParamsError, match="cannot be used in group_by"):
        chain.group_by(
            partition_by="ep",
            dt=func.timestamp_diff(C("ts"), func.lag("ts", 1).over(w)),
        )
    expr = func.timestamp_diff(C("ts"), func.lag("ts", 1).over(w)).get_column(
        chain.signals_schema, label="dt"
    )
    sq_sql, ch_sql = (
        str(expr.compile(dialect=sqlite.dialect())),
        str(expr.compile(dialect=_CH)),
    )
    assert "timestamp_diff(" in sq_sql and " AS ts" not in sq_sql
    assert "dateDiff('microsecond'," in ch_sql and " AS ts" not in ch_sql


def test_window_column_expr_union_func_and_ordering(test_session):
    class Text(dc.DataModel):
        score: int

    class Image(dc.DataModel):
        w: int

    class Rec(dc.DataModel):
        grp: str

    u = dc.read_values(
        id=[1, 2, 3],
        a=[1, 2, 0],
        s=["aaa", "b", "cc"],
        rec=[Rec(grp="g1"), Rec(grp="g1"), Rec(grp="g2")],
        block=[Text(score=30), Text(score=10), Image(w=5)],
        output={"id": int, "a": int, "s": str, "rec": Rec, "block": Text | Image},
        session=test_session,
    )
    assert u.mutate(
        rn=func.row_number().over(
            func.window(order_by=[C("block.score").desc(), C("id")])
        )
    ).order_by("id").to_values("rn") == [1, 2, 3]
    assert u.mutate(
        rn=func.row_number().over(
            func.window(order_by=C("a") + func.string.length("s"))
        )
    ).order_by("id").to_values("rn") == [3, 2, 1]
    assert u.mutate(
        rn=func.row_number().over(func.window(partition_by="rec", order_by="id"))
    ).order_by("id").to_values("rn") == [1, 2, 1]
    with pytest.raises(DataChainParamsError, match="complex object"):
        u.mutate(rn=func.row_number().over(func.window(order_by="rec")))


def test_window_ranking_no_frame_nulls_first_and_rejects_filter(test_session):
    ds = dc.read_values(
        g=["a", "a", "a"], ts=[1, 2, 3], k=[10, None, 20], session=test_session
    )
    framed = func.window(partition_by="g", order_by="ts", rows=(-1, 0))
    nf_w = func.window(partition_by="g", order_by=C("k").nulls_first(), desc=True)
    desc_nf = func.window(partition_by="g", order_by=sa.desc(C("k").nulls_first()))
    for d in (sqlite.dialect(), _CH, postgresql.dialect()):
        for fn in (func.row_number(), func.rank(), func.dense_rank()):
            sql = str(
                fn.over(framed).get_column(ds.signals_schema).compile(dialect=d)
            ).upper()
            assert "ROWS" not in sql and "RANGE" not in sql
        for win in (nf_w, desc_nf):
            assert "DESC NULLS FIRST" in str(
                func.row_number()
                .over(win)
                .get_column(ds.signals_schema)
                .compile(dialect=d)
            )
    assert ds.mutate(rn=func.row_number().over(nf_w)).order_by("ts").to_values(
        "rn"
    ) == [3, 1, 2]
    with pytest.raises(DataChainParamsError, match="cannot be used in filter"):
        ds.filter(
            func.row_number().over(func.window(partition_by="g", order_by="ts")) == 1
        )
