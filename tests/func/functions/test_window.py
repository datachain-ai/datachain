from datetime import UTC, datetime

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql, sqlite

import datachain as dc
from datachain import C, func
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.utils import DataChainParamsError
from tests.utils import clickhouse_dialect, skip_if_not_sqlite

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
    assert "2 PRECEDING" not in sql and "CAST(" not in sql
    assert "ROWS BETWEEN" not in sql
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
    assert "CASE WHEN" in comp(func.sum("v").over(wp), d=_CH)[1].upper()
    assert (
        "CASE WHEN"
        not in comp(func.sum("v").over(wp), d=postgresql.dialect())[1].upper()
    )
    _, pgsql = comp(func.lag("v", 1).over(wf), d=postgresql.dialect())
    assert (
        "lag(" in pgsql
        and "lagInFrame" not in pgsql
        and "ROWS BETWEEN" not in pgsql.upper()
        and "CAST(" not in pgsql.upper()
    )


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


def test_window_func_composition_and_nulls_last(test_session):
    w = func.window(partition_by="g", order_by="ts")
    ds = dc.read_values(
        g=["a", "a", "a"],
        ts=[10, 20, 40],
        v=[2, 4, 8],
        s=["idle", "idle", "moving"],
        session=test_session,
    ).mutate(
        lag_plus=func.lag("ts", 1).over(w) + 1,
        rat=func.lag("v", 1).over(w) / C("v"),
        chg=func.lag("s", 1, "").over(w) != C("s"),
    )
    assert ds.schema["lag_plus"] == int | None and ds.schema["rat"] == float | None
    assert ds.schema["chg"] is bool
    assert ds.order_by("ts").to_list("ts", "lag_plus", "rat", "chg") == [
        (10, None, None, True),
        (20, 11, 0.5, False),
        (40, 21, 0.5, True),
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


def test_window_column_expr_union_and_ordering(test_session):
    class Text(dc.DataModel):
        score: int

    class Image(dc.DataModel):
        w: int

    class Rec(dc.DataModel):
        grp: str

    u = dc.read_values(
        id=[1, 2, 3],
        a=[1, 2, 0],
        rec=[Rec(grp="g1"), Rec(grp="g1"), Rec(grp="g2")],
        block=[Text(score=30), Text(score=10), Image(w=5)],
        output={"id": int, "a": int, "rec": Rec, "block": Text | Image},
        session=test_session,
    )
    assert u.mutate(
        rn=func.row_number().over(
            func.window(order_by=[C("block.score").desc(), C("id")])
        )
    ).order_by("id").to_values("rn") == [1, 2, 3]
    assert u.mutate(
        rn=func.row_number().over(func.window(order_by=C("a") + C("id")))
    ).order_by("id").to_values("rn") == [1, 3, 2]
    assert u.mutate(
        rn=func.row_number().over(func.window(partition_by="rec", order_by="id"))
    ).order_by("id").to_values("rn") == [1, 2, 1]
    assert u.mutate(
        rn=func.row_number().over(func.window(partition_by=C("rec"), order_by="id"))
    ).order_by("id").to_values("rn") == [1, 2, 1]
    for bad_order in (
        "rec",
        C("rec"),
        C("rec").desc(),
        C("rec").asc(),
        C("rec").nulls_first(),
        C("rec").nulls_last(),
        sa.desc(C("rec")),
        C("block").desc(),
    ):
        with pytest.raises(DataChainParamsError):
            u.mutate(rn=func.row_number().over(func.window(order_by=bad_order)))
    for bad_partition in (
        C("id").desc(),
        C("id").asc(),
        C("id").nulls_first(),
        C("id").nulls_last(),
        sa.desc(C("id")),
        ["a", C("id").desc()],
    ):
        with pytest.raises(
            DataChainParamsError, match="partition_by cannot use ordering modifiers"
        ):
            func.window(partition_by=bad_partition)
    assert u.mutate(
        rs=func.sum("id").over(func.window(order_by=C("a").desc(), range_=(-1, 0)))
    ).order_by("id").to_values("rs") == [3, 2, 4]
    with pytest.raises(DataChainParamsError, match="numeric"):
        u.mutate(
            rs=func.sum("id").over(
                func.window(order_by=C("rec.grp").desc(), range_=(-1, 0))
            )
        )


def test_window_ranking_no_frame_nulls_first_and_rejects_filter(test_session):
    from datachain.func.window import contains_window

    ds = dc.read_values(
        g=["a", "a", "a"], ts=[1, 2, 3], k=[10, None, 20], session=test_session
    )
    w = func.window(partition_by="g", order_by="ts")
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
        ds.filter(func.row_number().over(w) == 1)
    coalesced = sa.func.coalesce(
        func.row_number().over(w).get_column(ds.signals_schema), 0
    )
    with pytest.raises(DataChainParamsError, match="cannot be used in filter"):
        ds.filter(coalesced > 0)
    with pytest.raises(DataChainParamsError, match="cannot be used in group_by"):
        ds.group_by(n=func.count(), partition_by=coalesced)
    subq = sa.select(
        func.row_number().over(w).get_column(ds.signals_schema)
    ).scalar_subquery()
    assert contains_window(subq) is False
    assert contains_window(sa.exists(sa.select(sa.func.row_number()))) is False
    assert contains_window(func.row_number()) is True
    assert contains_window(func.sum("k").over(w)) is True
    assert contains_window(func.coalesce(func.row_number().over(w), 0)) is True
    assert contains_window(sa.func.row_number()) is True
    assert contains_window(sa.func.lag(C("k"))) is True
    assert contains_window(sa.bindparam("p", func.row_number().over(w))) is True
    assert contains_window(func.sum("k")) is False
    assert contains_window(func.coalesce("k", 0)) is False
    with pytest.raises(DataChainParamsError, match="cannot be nested"):
        func.lag("ts", 1, func.lag("ts").over(w)).over(w)
    # Typed-NULL default yields nullable schema; nested list defaults validate.
    ds_nested = dc.read_values(
        g=["a", "a"],
        ts=[1, 2],
        v=[10, 20],
        mat=[[[1]], [[2]]],
        session=test_session,
    ).mutate(
        null_def=func.lag("v", 1, sa.literal(None, type_=sa.Integer)).over(w),
        prev_mat=func.lag("mat", 1, [[0]]).over(w),
    )
    assert ds_nested.schema["null_def"] == int | None
    assert ds_nested.order_by("ts").to_list("null_def", "prev_mat") == [
        (None, [[0]]),
        (10, [[1]]),
    ]
    # Iterator partition_by in group_by must not be consumed by window validation.
    assert sorted(
        dc.read_values(g=["a", "b"], v=[1, 2], session=test_session)
        .group_by(partition_by=iter(["g"]), n=func.count())
        .to_list("g", "n")
    ) == [("a", 1), ("b", 1)]
    # Window functions in window keys, 64-bit bounds/offsets, offset=0 nullability,
    # union collection defaults, and named bindparam defaults.
    with pytest.raises(DataChainParamsError, match="cannot contain window functions"):
        func.window(order_by=sa.func.row_number().over())
    with pytest.raises(DataChainParamsError, match="64-bit"):
        func.lag("v", 2**63)
    with pytest.raises(DataChainParamsError, match="64-bit"):
        func.window(order_by="ts", rows=(-(2**63), 0))
    schema_extra = SignalSchema(
        {
            "g": str,
            "ts": int,
            "v": int,
            "vf": float,
            "u": list[int | str],
        }
    )
    assert (
        func.lag("v", 0, sa.cast(sa.null(), sa.Integer))
        .over(w)
        .is_nullable_result(schema_extra)
        is False
    )
    assert (
        func.lag("v", 1, sa.cast(sa.null(), sa.Integer))
        .over(w)
        .is_nullable_result(schema_extra)
        is True
    )
    assert func.lag("u", 1, ["hi", 4]).over(w).get_column(schema_extra) is not None
    compiled_bp = (
        func.lag("vf", 1, sa.bindparam("boundary", value=1))
        .over(w)
        .get_column(schema_extra)
        .compile(dialect=sqlite.dialect(paramstyle="named"))
    )
    assert ":boundary" in str(compiled_bp) and compiled_bp.params["boundary"] == 1


def test_lag_lead_reject_unwindowed_aggregates_and_offset0_nullable_default(
    test_session,
):
    w = func.window(order_by="n")
    ds = dc.read_values(
        n=[1, 2, 3],
        v=["a", "b", "c"],
        on=[10, None, 30],
        output={"n": int, "v": str, "on": int | None},
        session=test_session,
    )
    for bad_call in (
        lambda: func.lag(func.sum("n"), 1),
        lambda: func.lead(func.avg("n"), 1),
        lambda: func.lag(func.sum("n") + 1, 1),
        lambda: func.lag("n", 1, func.max("n")),
        lambda: func.lead("n", 1, func.min("n")),
        lambda: func.lag("n", 1, func.max("n") + 1),
        lambda: func.lag("n", 1, func.count()),
        lambda: func.lag("n", 1, func.any_value("n")),
        lambda: func.lag("n", 1, func.collect("n")),
        lambda: func.lag("v", 1, func.concat("v")),
        lambda: func.lag("n", 1, func.xor_agg("n")),
        lambda: func.lag("n", 1, func.arg_max("n", "n")),
        lambda: func.lag("n", 1, func.arg_min("n", "n")),
        lambda: func.lag("n", 1, func.count_distinct("n")),
        lambda: func.lag("n", 1, func.stddev("n")),
        lambda: func.lag(func.case((C("n") > 0, func.sum("n")), else_=0), 1),
    ):
        with pytest.raises(DataChainParamsError, match="unwindowed aggregate"):
            ds.mutate(x=bad_call().over(w))

    with pytest.raises(DataChainParamsError, match="cannot be nested"):
        func.lag("n", 1, func.sum("n").over(w)).over(w)

    with pytest.raises(DataChainParamsError, match="incompatible"):
        ds.mutate(x=func.lag("n", 0, "bad").over(w))

    res = ds.mutate(
        z_col=func.lag("n", 0, C("on")).over(w),
        z_null=func.lead("n", 0, sa.cast(sa.null(), sa.Integer)).over(w),
        sc_concat=func.lag(sa.func.concat(C("v"), "!")).over(w),
    )
    assert res.schema["z_col"] is int and res.schema["z_null"] is int
    assert res.order_by("n").to_list("n", "z_col", "z_null", "sc_concat") == [
        (1, 1, 1, None),
        (2, 2, 2, "a!"),
        (3, 3, 3, "b!"),
    ]


@skip_if_not_sqlite
def test_lag_lead_allow_sqlite_scalar_min_max(test_session):
    w = func.window(order_by="n")
    ds = dc.read_values(n=[1, 2, 3], session=test_session)
    res = ds.mutate(
        sc_max=func.lag(sa.func.max(C("n"), 0)).over(w),
        sc_min=func.lag(sa.func.min(C("n"), 3)).over(w),
        sc_def=func.lag("n", 1, sa.func.max(C("n"), 10)).over(w),
    )
    assert res.order_by("n").to_list("n", "sc_max", "sc_min", "sc_def") == [
        (1, None, None, 10),
        (2, 1, 1, 1),
        (3, 2, 2, 2),
    ]


def test_window_func_in_partition_by_and_order_by(test_session):
    from datachain.hash_utils import hash_column_elements

    ds = dc.read_values(
        id=[1, 2, 3, 4, 5],
        path=["a/one.jpg", "a/three.jpg", "b/hi.jpg", "c/z.png", "d/longname.png"],
        name=["one", "three", "hi", "z", "longname"],
        val=[10, 20, 30, 40, 50],
        opt=[None, 5, 2, None, 1],
        output={"id": int, "path": str, "name": str, "val": int, "opt": int | None},
        session=test_session,
    )

    # partition_by=Func and order_by=Func (ascending & descending)
    w_asc = func.window(
        partition_by=func.path.file_ext("path"),
        order_by=func.string.length("name"),
    )
    w_desc = func.window(
        partition_by=func.path.file_ext("path"),
        order_by=func.string.length("name"),
        desc=True,
    )
    # Mixed sequence: Func + plain column / ColumnExpr with Func embedded
    w_mixed = func.window(
        partition_by=[func.path.file_ext("path")],
        order_by=[func.coalesce("opt", 0), C("id").desc()],
    )
    w_expr_bind = func.window(
        partition_by=func.path.file_ext("path"),
        order_by=(C("val") + func.string.length("name")).desc(),
    )
    # Framed windows: rows= and range_= with numeric Func order_by
    w_rows = func.window(
        partition_by=func.path.file_ext("path"),
        order_by=func.string.length("name"),
        rows=(-1, 0),
    )
    w_range = func.window(
        partition_by=func.path.file_ext("path"),
        order_by=func.string.length("name"),
        range_=(-2, 0),
    )

    res = ds.mutate(
        rn_asc=func.row_number().over(w_asc),
        rn_desc=func.row_number().over(w_desc),
        rn_mixed=func.row_number().over(w_mixed),
        rn_expr=func.row_number().over(w_expr_bind),
        roll_rows=func.sum("val").over(w_rows),
        roll_range=func.sum("val").over(w_range),
    )
    # jpg lengths: hi(2, id=3, val=30), one(3, id=1, val=10), three(5, id=2, val=20)
    # png lengths: z(1, id=4, val=40), longname(8, id=5, val=50)
    assert res.order_by("id").to_list(
        "id", "rn_asc", "rn_desc", "rn_mixed", "rn_expr", "roll_rows", "roll_range"
    ) == [
        (1, 2, 2, 1, 3, 40, 40),
        (2, 3, 1, 3, 2, 30, 30),
        (3, 1, 3, 2, 1, 30, 30),
        (4, 1, 2, 1, 2, 40, 40),
        (5, 2, 1, 2, 1, 90, 50),
    ]

    # Non-numeric Func and SQL NULL in range_ order_by must raise DataChainParamsError
    with pytest.raises(DataChainParamsError, match=r"numeric.*got str"):
        ds.mutate(
            bad=func.sum("val").over(
                func.window(order_by=func.path.file_ext("path"), range_=(-1, 0))
            )
        )
    with pytest.raises(DataChainParamsError, match=r"numeric.*got bool"):
        ds.mutate(
            bad=func.sum("val").over(
                func.window(order_by=func.string.length("name") > 2, range_=(-1, 0))
            )
        )
    for null_order in (func.literal(None), sa.null()):
        with pytest.raises(DataChainParamsError, match=r"numeric.*got None"):
            ds.mutate(
                bad=func.sum("val").over(
                    func.window(order_by=null_order, range_=(-1, 0))
                )
            )

    # Checkpoint / hash determinism & distinctness for Func window keys
    h1 = hash_column_elements(
        [func.row_number().over(w_asc).get_column(ds.signals_schema, label="rn")]
    )
    h1_dup = hash_column_elements(
        [
            func.row_number()
            .over(
                func.window(
                    partition_by=func.path.file_ext("path"),
                    order_by=func.string.length("name"),
                )
            )
            .get_column(ds.signals_schema, label="rn")
        ]
    )
    h2 = hash_column_elements(
        [func.row_number().over(w_desc).get_column(ds.signals_schema, label="rn")]
    )
    h3 = hash_column_elements(
        [
            func.row_number()
            .over(
                func.window(
                    partition_by=func.path.file_stem("path"),
                    order_by=func.string.length("name"),
                )
            )
            .get_column(ds.signals_schema, label="rn")
        ]
    )
    assert h1 == h1_dup
    assert len({h1, h2, h3}) == 3


def test_window_func_clickhouse_compilation_and_validation():
    schema = SignalSchema({"g": str, "x": int, "y": int, "opt": int | None})  # type: ignore[dict-item]
    tbl = sa.table("t")

    # ClickHouse & Postgres SQL compilation with Func in partition_by & order_by
    w_ch = func.window(
        partition_by=func.case((C("x") > 0, "pos"), else_="neg"),
        order_by=[func.coalesce("opt", 0), (C("x") + func.coalesce("y", 0)).desc()],
    )
    w_rng = func.window(
        partition_by=func.coalesce("opt", 0),
        order_by=func.coalesce("x", 0),
        range_=(-2, 0),
    )
    for dialect in (sqlite.dialect(), _CH, postgresql.dialect()):
        sql = str(
            func.row_number()
            .over(w_ch)
            .get_column(schema, label="rn")
            .compile(dialect=dialect)
        )
        assert "PARTITION BY CASE WHEN" in sql.upper()
        assert "COALESCE(OPT" in sql.upper()
        assert "DESC NULLS LAST" in sql.upper()

        rng_sql = str(
            func.sum("y")
            .over(w_rng)
            .get_column(schema, label="rs")
            .compile(dialect=dialect, compile_kwargs={"literal_binds": True})
        )
        assert "PARTITION BY COALESCE(OPT" in rng_sql.upper()
        assert "ORDER BY COALESCE(X" in rng_sql.upper()
        assert "RANGE BETWEEN 2 PRECEDING AND CURRENT ROW" in rng_sql.upper()

    # Table binding propagates into Func and compound ColumnElement operands
    bound_sql = str(
        func.row_number()
        .over(w_ch)
        .get_column(schema, label="rn", table=tbl)
        .compile(dialect=_CH)
    )
    assert "t.x" in bound_sql and "t.opt" in bound_sql and "t.y" in bound_sql

    class Nested(dc.DataModel):
        s: str

    nested_schema = SignalSchema({"a": int, "nested": Nested})
    for win_spec, expected_tokens in (
        (
            func.window(order_by=func.string.length("nested.s") + (C("a") * 2)),
            ("t.nested__s", "t.a"),
        ),
        (
            func.window(order_by=func.cast(C("a") + 1, float)),
            ("t.a",),
        ),
        (
            func.window(order_by=func.isnone(C("a") + 1)),
            ("t.a",),
        ),
    ):
        sql_t = str(
            func.row_number()
            .over(win_spec)
            .get_column(nested_schema, label="rn", table=tbl)
            .compile(dialect=sqlite.dialect())
        )
        for tok in expected_tokens:
            assert tok in sql_t

    # Window.__eq__ structural equality (must not treat Func.__eq__ as truthy)
    w_ext = func.window(partition_by=func.path.file_ext("path"))
    w_ext_copy = func.window(partition_by=func.path.file_ext("path"))
    w_par = func.window(partition_by=func.path.parent("path"))
    assert w_ext == w_ext_copy
    assert w_ext != w_par
    assert (w_ext == "not-a-window") is False
    assert func.window(order_by=func.string.length("s") + 1) == func.window(
        order_by=func.string.length("s") + 1
    )
    assert func.window(order_by=func.string.length("s") + 1) != func.window(
        order_by=func.string.length("s") + 2
    )
    assert func.window(order_by=func.coalesce("x", 0)) == func.window(
        order_by=func.coalesce("x", 0)
    )
    assert func.window(order_by=func.coalesce("x", 0)) != func.window(
        order_by=func.coalesce("x", 1)
    )
    assert func.window(C("a") + 1) == func.window(C("a") + 1)
    assert func.window(C("a") + 1) != func.window(C("a") + 2)
    assert func.window(order_by=C("a") + func.string.length("s")) == func.window(
        order_by=C("a") + func.string.length("s")
    )
    assert func.window(order_by=C("a") + func.string.length("s")) != func.window(
        order_by=C("a") + func.string.length("t")
    )

    # Reject aggregate and window Funcs in partition_by and order_by
    w_inner = func.window(partition_by="g", order_by="x")
    for bad_agg in (
        func.sum("x"),
        func.count(),
        func.avg("x") + 1,
        func.coalesce(func.max("x"), 0),
        C("x") + func.sum("y"),
        sa.func.sum(C("x")),
    ):
        with pytest.raises(DataChainParamsError, match="cannot contain aggregate"):
            func.window(partition_by=bad_agg)
        with pytest.raises(DataChainParamsError, match="cannot contain aggregate"):
            func.window(order_by=bad_agg)

    for bad_win in (
        func.row_number(),
        func.row_number().over(w_inner),
        func.sum("x").over(w_inner),
        func.coalesce(func.lag("x").over(w_inner), 0),
        C("x") + func.row_number().over(w_inner),
    ):
        with pytest.raises(DataChainParamsError, match="cannot contain window"):
            func.window(partition_by=bad_win)
        with pytest.raises(DataChainParamsError, match="cannot contain window"):
            func.window(order_by=bad_win)
