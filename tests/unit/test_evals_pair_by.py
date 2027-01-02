import os
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql
from sqlalchemy.engine.default import DefaultDialect

import datachain as dc
from datachain import C, DataModel, ImageFile, func
from datachain.checks import Check
from datachain.evals import Score, pair_by
from datachain.func.func import Func
from datachain.lib.signal_schema import SignalResolvingError
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.pair_by import _int_margin_sql, _is_integer_score_type
from datachain.sql import types as sql_types
from datachain.sql.duckdb import duckdb_dialect
from tests.utils import is_sha256_hex


def _clickhouse_dialect() -> DefaultDialect:
    try:
        from clickhouse_sqlalchemy.drivers.base import ClickHouseDialect
    except ImportError:
        return type(
            "_ClickHouseTestDialect", (DefaultDialect,), {"name": "clickhouse"}
        )()
    return ClickHouseDialect()


BASE_COLS = ["g", "high", "low", "high_score", "low_score", "margin"]


def _sql(chain: dc.DataChain, dialect: Any) -> str:
    return str(chain._query.apply_steps().select().compile(dialect=dialect))


def _read(session: Any, **kw: Any) -> dc.DataChain:
    return dc.read_values(**kw, session=session)


class _ScoreModel(DataModel):
    value: float | None = None
    cost: float = 0.0


class _RunMeta(DataModel):
    task_id: str
    rev: str = "r1"


class _NestedInner(DataModel):
    label: str
    weight: float | None = None


class _RichModel(DataModel):
    name: str
    count: int | None = None
    flag: bool = False
    raw: bytes = b""
    ts: datetime | None = None
    tags: list[int]
    meta: dict[str, int]
    inner: _NestedInner | None = None


class _ListFieldKey(DataModel):
    tags: list[str]
    tag: str


class _UnionInner(DataModel):
    x: int
    label: str


class _UnionOuter(DataModel):
    child: _UnionInner


class _UnionOther(DataModel):
    z: float


def _by_g(chain: dc.DataChain, col: str = "g") -> dict[Any, list[tuple]]:
    has_idx = "pair_idx" in chain.schema
    cols = (
        [col, "pair_idx", "high", "low", "high_score", "low_score", "margin"]
        if has_idx
        else [col, "high", "low", "high_score", "low_score", "margin"]
    )
    ordered = (
        chain.order_by(col, "pair_idx")
        if has_idx
        else chain.order_by(col, sa.desc(C("margin")), "high", "low")
    )
    out: dict[Any, list[tuple]] = {}
    for row in ordered.to_iter(*cols):
        out.setdefault(row[0], []).append(row[1:])
    return out


def test_pair_by_exports_and_api_surface(test_session):
    from datachain.evals.pairing import pair_by as pairing_pair_by

    assert not hasattr(dc.DataChain, "pair_by")
    assert "pair_by" in dc.evals.__all__
    assert dc.evals.pair_by is pair_by
    assert dc.evals.pair_by is pairing_pair_by
    assert callable(dc.evals.pair_by)
    ch = _read(test_session, g=["g", "g"], r=[2.0, 1.0], a=["w", "l"])
    assert dc.evals.pair_by(ch, "g", score="r", value="a").to_list("high", "low") == [
        ("w", "l")
    ]
    with pytest.raises(TypeError, match="expects a DataChain"):
        dc.evals.pair_by("not_a_chain", "g", score="r", value="a")  # type: ignore[arg-type]


def test_pair_by_k_and_min_margin(test_session):
    rows = [
        *[("even4", s, f"e{int(s)}") for s in (1.0, 4.0, 2.0, 3.0)],
        *[("odd5", s, f"o{int(s)}") for s in (10.0, 2.0, 6.0, 8.0, 4.0)],
        ("single", 9.0, "s9"),
        *[("zero_var", 5.0, f"z{i}") for i in (1, 2, 3)],
        ("tie", 10.0, "t10"),
        ("tie", 5.0, "t5a"),
        ("tie", 5.0, "t5b"),
        ("tie", 1.0, "t1"),
        ("tiny", 1.001, "tw"),
        ("tiny", 1.0, "tl"),
    ]
    g, r, a = zip(*rows, strict=True)
    ch = _read(test_session, g=list(g), r=list(r), a=list(a))
    p1 = dc.evals.pair_by(ch, "g", score="r", value="a")
    assert list(p1.schema) == BASE_COLS
    assert "pair_idx" not in p1.schema
    for c, t in [("g", str), ("high", str), ("margin", float)]:
        assert p1.schema[c] is t
    assert _by_g(p1) == {
        "even4": [("e4", "e1", 4.0, 1.0, 3.0)],
        "odd5": [("o10", "o2", 10.0, 2.0, 8.0)],
        "tie": [("t10", "t1", 10.0, 1.0, 9.0)],
        "tiny": [("tw", "tl", 1.001, 1.0, pytest.approx(0.001))],
    }
    p2_no_idx = _by_g(dc.evals.pair_by(ch, "g", score="r", value="a", k=2))["even4"]
    assert p2_no_idx == [("e4", "e1", 4.0, 1.0, 3.0), ("e3", "e2", 3.0, 2.0, 1.0)]
    p2 = _by_g(dc.evals.pair_by(ch, "g", score="r", value="a", k=2, index="pair_idx"))[
        "even4"
    ]
    assert p2 == [(0, "e4", "e1", 4.0, 1.0, 3.0), (1, "e3", "e2", 3.0, 2.0, 1.0)]
    pn = _by_g(
        dc.evals.pair_by(ch, "g", score="r", value="a", k=None, index="pair_idx")
    )["odd5"]
    assert pn == [(0, "o10", "o2", 10.0, 2.0, 8.0), (1, "o8", "o4", 8.0, 4.0, 4.0)]
    pk_big = dc.evals.pair_by(ch, "g", score="r", value="a", k=2**63, index="pair_idx")
    assert _by_g(pk_big)["odd5"] == pn
    assert (
        pk_big._query.hash()
        == dc.evals.pair_by(
            ch, "g", score="r", value="a", k=None, index="pair_idx"
        )._query.hash()
    )
    with pytest.raises(DataChainParamsError):
        dc.evals.pair_by(ch, "g", score="r", value="a", min_margin=10**400)
    m3 = _by_g(dc.evals.pair_by(ch, "g", score="r", value="a", min_margin=3.0))
    assert set(m3) == {"even4", "odd5", "tie"}
    assert m3["even4"][0][4] == pytest.approx(3.0)


def test_pair_by_null_nan_inf_and_score_nullability(test_session):
    nan, inf, ninf = float("nan"), float("inf"), float("-inf")
    ch = _read(
        test_session,
        g=["g1"] * 6 + ["g_one", "g_one", None, None],
        r=[nan, inf, ninf, None, 3.0, 1.0, nan, 2.0, 9.0, 4.0],
        a=["nan", "pi", "ni", "n", "hi", "lo", "bad", "only", "nw", "nl"],
        output={"g": str | None, "r": float | None, "a": str},
    )
    res = dc.evals.pair_by(ch, "g", score="r", value="a")
    assert res.schema["g"] == (str | None) and res._query.steps[-1].score_nullable
    assert _by_g(res) == {
        "g1": [("hi", "lo", 3.0, 1.0, 2.0)],
        None: [("nw", "nl", 9.0, 4.0, 5.0)],
    }
    c2 = _read(test_session, g=["g1"] * 3, s=[0, 10, 3], a=["z", "hi", "lo"])
    f_case = sa.case((C("s") > 0, C("s") + 0.0))
    for sc in (
        sa.case((C("s") > 0, C("s"))),
        sa.case((C("s") == 0, sa.null()), else_=C("s")),
        f_case,
    ):
        rn = dc.evals.pair_by(c2, "g", score=sc, value="a")
        assert rn.to_list("high", "low", "margin") == [("hi", "lo", 7.0)]
        assert rn._query.steps[-1].score_nullable is True
    p_nonnull = dc.evals.pair_by(c2, "g", score=C("s"), value="a")
    assert p_nonnull._query.steps[-1].score_nullable is False
    p_finite = dc.evals.pair_by(c2, "g", score=f_case, value="a")
    assert "isFinite" in _sql(p_finite, _clickhouse_dialect())
    c_opt = _read(
        test_session,
        g=["g1"] * 3,
        ok=[True, True, False],
        opt_int=[None, 5, 9],
        a=["bad", "hi", "lo"],
        output={"g": str, "ok": bool, "opt_int": int | None, "a": str},
    )
    p_opt = dc.evals.pair_by(
        c_opt, "g", score=sa.case((C("ok"), C("opt_int") + 1), else_=0.5), value="a"
    )
    assert p_opt.to_list("high", "low", "high_score", "low_score") == [
        ("hi", "lo", 6.0, 0.5)
    ]
    btw = sa.case(
        (C("s").between(sa.case((C("s") > 5, 6), else_=1), 20), C("s") + 0.0),
        else_=0.5,
    )
    assert dc.evals.pair_by(c2, "g", score=btw, value="a").to_list("high", "low") == [
        ("hi", "z")
    ]


def test_pair_by_multi_col_by_and_optional_nested_model_by(test_session):
    rm = _RunMeta
    runs = [rm(task_id="t1", rev=f"r{i}") for i in (1, 2)]
    runs += [None, None, rm(task_id="t1", rev="r3"), rm(task_id="t1", rev="r4")]
    ch = _read(
        test_session,
        run=runs,
        ep=[1, 1, 1, 1, None, None],
        r=[1.0, 0.2, 0.8, 0.1, 0.9, 0.3],
        a=["a", "b", "n1", "n2", "e1", "e2"],
        output={"run": rm | None, "ep": int | None, "r": float, "a": str},
    )
    res = dc.evals.pair_by(ch, ("run.task_id", "ep"), score="r", value="a")
    got = {
        (r[0].task_id if r[0] else None, r[1]): (r[2], r[3])
        for r in res.to_iter("run", "ep", "high", "low")
    }
    assert got == {
        ("t1", 1): ("a", "b"),
        (None, 1): ("n1", "n2"),
        ("t1", None): ("e1", "e2"),
    }


def test_pair_by_tie_break(test_session):
    ch = _read(
        test_session,
        g=["g"] * 5,
        r=[1.0, 1.0, 1.0, 0.0, 0.0],
        cost=[None, 5.0, 1.0, 1.0, None],
        uid=["u_null", "u_bb", "u_a", "l_a", "l_null"],
        a=["win_null", "win_5", "win_1", "lose_1", "lose_null"],
        output={"g": str, "r": float, "cost": float | None, "uid": str, "a": str},
    )
    res = dc.evals.pair_by(
        ch, "g", score="r", value="a", k=2, tie_break=("cost", "uid"), index="pair_idx"
    )
    assert res.order_by("pair_idx").to_list("pair_idx", "high", "low") == [
        (0, "win_1", "lose_null"),
        (1, "win_5", "lose_1"),
    ]
    for tb in (
        sa.desc(C("uid")),
        (sa.nulls_first(sa.asc(C("cost"))), sa.asc(C("uid"))),
        (sa.asc(0.0 * C("r") - func.string.length("uid")), "uid"),
    ):
        assert dc.evals.pair_by(ch, "g", score="r", value="a", tie_break=tb).to_list(
            "high", "low"
        ) == [("win_null", "lose_1")]
    for tb in (
        func.string.length("uid"),
        sa.asc(sa.desc(C("uid"))),
        sa.nulls_last(C("cost").nulls_first()),
    ):
        assert dc.evals.pair_by(ch, "g", score="r", value="a", tie_break=tb).to_list(
            "high", "low"
        ) == [("win_1", "lose_null")]


def test_pair_by_after_merge_union_group_by_and_limit(test_session):
    left = _read(
        test_session, g=["g1", "g1", "g2"], uid=["u1", "u2", "u3"], r=[1.0, 0.2, 0.9]
    )
    right = _read(test_session, uid=["u1", "u2", "u3"], a=["a1", "a2", "a3"])
    merged = left.merge(right, on="uid")
    assert "sys" not in merged.signals_schema.values
    p_m = dc.evals.pair_by(merged, "g", score="r", value="a", tie_break="uid")
    assert p_m.to_list("g", "high", "low") == [("g1", "a1", "a2")]
    extra = _read(test_session, g=["g2"], uid=["u4"], r=[0.1], a=["a4"])
    unioned = merged.select("g", "uid", "r", "a").union(extra)
    assert "sys" not in unioned.signals_schema.values
    p_u = dc.evals.pair_by(unioned, "g", score="r", value="a", tie_break="uid")
    assert sorted(p_u.to_list("g", "high", "low")) == [
        ("g1", "a1", "a2"),
        ("g2", "a3", "a4"),
    ]
    grouped = _read(
        test_session,
        g=["g1"] * 4,
        uid=["u1", "u1", "u2", "u2"],
        r=[1.0, 2.0, 0.5, 0.5],
        a=["w", "w", "l", "l"],
    ).group_by(sa=func.avg("r"), a=func.any_value("a"), partition_by=("g", "uid"))
    p_g = dc.evals.pair_by(grouped, "g", score="sa", value="a", tie_break="uid")
    assert p_g.to_list("g", "high", "low", "high_score", "low_score") == [
        ("g1", "w", "l", 1.5, 0.5)
    ]
    lim = merged.order_by("uid").limit(2)
    assert (
        dc.evals.pair_by(lim, "g", score="r", value="a", tie_break="uid").count() == 1
    )


def test_pair_by_scalar_and_collection_values(test_session):
    dt1, dt2 = datetime(2025, 1, 2, tzinfo=UTC), datetime(2024, 6, 7, tzinfo=UTC)
    specs: list[tuple[str, Any, Any, Any]] = [
        ("sv", str, "win", "lose"),
        ("iv", int, 42, -7),
        ("fv", float, 3.5, -1.25),
        ("bv", bool, False, True),
        ("rv", bytes, b"\x00\xff", b"\x02\x03"),
        ("dv", datetime, dt1, dt2),
        ("av", list[int], [1, 2], [9]),
        ("mv", dict[str, int], {"a": 1}, {"c": 3}),
        ("ov", str | None, None, "ok"),
    ]
    r1 = {"g": "g1", "r": 10.0, **{c: w for c, _, w, _ in specs}}
    r2 = {"g": "g1", "r": 1.0, **{c: lo for c, _, _, lo in specs}}
    ch = dc.read_records(
        [r1, r2],
        schema={"g": str, "r": float, **{c: t for c, t, _, _ in specs}},
        session=test_session,
    )
    for col, typ, w, lo in specs:
        p = dc.evals.pair_by(ch, "g", score="r", value=col)
        gh, gl = p.to_list("high", "low")[0]
        assert (
            p.schema["high"] == typ and p.schema["low"] == typ and (gh, gl) == (w, lo)
        )
        assert type(gh) is type(w) and type(gl) is type(lo)


def test_pair_by_rich_models_image_and_downstream(test_session):
    dt = datetime(2025, 1, 2, tzinfo=UTC)
    mw = _RichModel(
        name="w", flag=True, raw=b"\x01\x02", ts=dt, tags=[10, 20], meta={"x": 1}
    )
    ml = _RichModel(
        name="l",
        count=5,
        raw=b"\xff",
        tags=[30],
        meta={"y": 2},
        inner=_NestedInner(label="s", weight=0.5),
    )
    mc = _read(test_session, g=["g1", "g1"], r=[2.0, 0.5], payload=[mw, ml])
    mp = dc.evals.pair_by(mc, "g", score="r", value="payload")
    assert mp.schema["high"] == _RichModel and mp.to_list("high", "low")[0] == (mw, ml)
    imgs = [ImageFile(source="s3://b", path=p) for p in ("w.png", "l.png")]
    ip = dc.evals.pair_by(
        _read(test_session, g=["g1", "g1"], r=[5.0, 1.0], img=imgs),
        "g",
        score="r",
        value="img",
    )
    ih, il = ip.to_list("high", "low")[0]
    assert ip.schema["high"] == ImageFile and (ih.path, il.path) == ("w.png", "l.png")
    op = dc.evals.pair_by(mc, "g", score="r", value="payload.inner")
    assert op.schema["high"] == (_NestedInner | None)
    assert op.to_list("high", "low")[0] == (None, _NestedInner(label="s", weight=0.5))
    flt = dc.evals.pair_by(
        mc.order_by("payload.name"), "g", score="r", value="g"
    ).filter(C("margin") > 1.0)
    assert flt.select("g", "high", "low").to_list() == [("g1", "g1", "g1")]
    mp.save("pair_by_saved_out")
    rel = dc.read_dataset("pair_by_saved_out", session=test_session)
    assert rel.schema["high"] == _RichModel and rel.count() == 1


def test_pair_by_score_expressions_and_int_scores(test_session):
    sc = [_ScoreModel(value=None, cost=1.0), _ScoreModel(value=0.1, cost=5.0)]
    ch = _read(
        test_session,
        g=["g1", "g1"],
        r=[1.0, 0.9],
        cost=[50.0, 1.0],
        ir=[1, 3],
        flt=[1.0, 2.5],
        opt_s=["1.5", "3.0"],
        a=["hi", "hello"],
        sc=sc,
    )

    def _p(s, **kw):
        return dc.evals.pair_by(ch, "g", score=s, value="a", **kw)

    hi, lo, hs, ls, m = _p(C("r") - 0.01 * C("cost")).to_list(
        "high", "low", "high_score", "low_score", "margin"
    )[0]
    assert (hi, lo) == ("hello", "hi")
    assert (hs, ls, m) == (pytest.approx(0.89), pytest.approx(0.5), pytest.approx(0.39))
    assert _p("sc.value").count() == 0
    assert _p(func.least("r", "sc.cost")).to_list("high", "low") == [("hi", "hello")]
    assert _p(func.greatest("r", "sc.cost")).to_list("high", "low") == [("hello", "hi")]
    ri = _p("ir")
    assert all(ri.schema[c] is float for c in ("high_score", "low_score", "margin"))
    got_i = ri.to_list("high_score", "low_score", "margin")[0]
    assert all(type(v) is float for v in got_i) and got_i == (3.0, 1.0, 2.0)
    as_bool = sa.case(
        (sa.and_(sa.cast(C("ir") > 2, sa.Boolean()), C("ir") > 0), C("ir")),
        else_=C("flt"),
    )
    for expr, mm in (
        (func.cast("opt_s", float), 1.5),
        (func.case((C("ir") > 2, C("flt")), else_=0), 2.5),
        (sa.case((C("ir") > 2, C("ir")), else_=C("flt")) + 1, 0.5),
        (as_bool, 0.5),
        (func.least(func.cast("ir", float), 2.5), 1.5),
        (func.string.length("a") * 0.1, 0.2),
    ):
        assert _p(expr, min_margin=mm).to_list("high", "low") == [("hello", "hi")]
    # ClickHouse forbids mixed Int/Float least(); check type always, run on DuckDB.
    least_mixed = _p(func.least("ir", 2.5), min_margin=1.5)
    assert not _is_integer_score_type(least_mixed._query.steps[-1].score_expr.type)
    if test_session.catalog.warehouse.db.dialect.name == "duckdb":
        assert least_mixed.to_list("high", "low") == [("hello", "hi")]
    dec = sa.case((C("ir") > 2, C("ir")), else_=sa.literal(Decimal("0.5")))
    dec_p = _p(dec)
    assert dec_p.schema["high_score"] is float
    assert dec_p.to_list("high", "low", "margin") == [("hello", "hi", 2.5)]
    num = sa.case(
        (C("ir") > 3, C("ir")), else_=sa.cast(C("ir") * 0.25, sa.Numeric(10, 2))
    )
    assert _p(num, min_margin=0.7).to_list() == []
    num_p = _p(num, min_margin=0.4)
    assert num_p.to_list("high", "low", "margin") == [("hello", "hi", 0.5)]
    fsql = "Float64" if "clickhouse" in sql_types._registry else "FLOAT"
    ch_d = _clickhouse_dialect()
    for case_p, expected_casts in (
        (_p(sa.case((C("ir") > 2, C("ir")), else_=C("flt")) + 1), 1),
        (_p(as_bool), 1),
        (dec_p, 1),
        (num_p, 2),
    ):
        case_sql = _sql(case_p, ch_d).rsplit("CASE ", 1)[1].split(" END", 1)[0]
        assert case_sql.count(f"AS {fsql}") == expected_casts

    # Func(int) * float must be classified as float so min_margin in (0, 1] applies.
    for frac_expr, keep_mm, drop_mm in (
        (func.string.length("a") * 0.1, 0.2, 0.4),
        (0.1 * func.string.length("a"), 0.2, 0.4),
        ((func.string.length("a") * 0.1) + 1, 0.2, 0.4),
        (C("ir") + func.string.length("a") * 0.1, 2.2, 2.4),
        (func.case((C("ir") > 2, func.string.length("a") * 0.1), else_=0), 0.4, 0.6),
    ):
        kept = _p(frac_expr, min_margin=keep_mm)
        assert kept.to_list("high", "low") == [("hello", "hi")]
        assert not _is_integer_score_type(kept._query.steps[-1].score_expr.type)
        assert _p(frac_expr, min_margin=drop_mm).to_list() == []
    lit_sql = str(
        _p(func.string.length("a") * 0.1)
        ._query.apply_steps()
        .select()
        .compile(dialect=duckdb_dialect, compile_kwargs={"literal_binds": True})
    )
    assert "0.1" in lit_sql

    # Pure int Func / int Cast / float-condition int CASE stay integer.
    for int_expr in (
        func.string.length("a") * 2,
        func.cast(func.string.length("a") * 0.1, int),
        sa.case((C("flt") > 0.5, C("ir")), else_=0),
    ):
        assert _is_integer_score_type(_p(int_expr)._query.steps[-1].score_expr.type)

    # Mixed numeric/non-numeric CASE expressions must be rejected, not silently flip.
    for bad_sa_case in (
        sa.case((C("ir") > 2, 1.0), else_="0.5"),
        sa.case((C("ir") > 2, 1), else_=True),
    ):
        with pytest.raises(ValueError, match="incompatible branch types"):
            _p(bad_sa_case)
    for bad_func_case in (
        func.case((C("ir") > 2, 1.0), else_=C("a")),
        func.case((C("ir") > 2, 1.0), else_=C("a")) + 1,
    ):
        with pytest.raises(
            DataChainParamsError, match="Statement values must be of the same type"
        ):
            _p(bad_func_case)

    # Nullable func.cast score end-to-end.
    c_cast = _read(
        test_session,
        g=["g1"] * 3,
        opt_s=[None, "1.5", "3.0"],
        a=["missing", "lo", "hi"],
        output={"g": str, "opt_s": str | None, "a": str},
    )
    p_cast = dc.evals.pair_by(
        c_cast, "g", score=func.cast("opt_s", float), value="a", min_margin=0.5
    )
    assert p_cast.to_list("high", "low", "high_score", "low_score", "margin") == [
        ("hi", "lo", 3.0, 1.5, 1.5)
    ]
    assert (
        dc.evals.pair_by(
            c_cast, "g", score=func.cast("opt_s", float), value="a", min_margin=2.0
        ).to_list()
        == []
    )


def test_pair_by_int_score_precision_and_overflow_safety(test_session):
    # Values > 2**53 collide when cast to float64.
    lo, hi, top = 9007199254740992, 9007199254740993, 9007199254740995
    cp = _read(
        test_session,
        g=["p2", "p2", "p3", "p3", "p3"],
        ir=[lo, hi, lo, hi, top],
        a=["lo", "hi", "lo3", "mid3", "top3"],
    )
    p0 = dc.evals.pair_by(cp, "g", score="ir", value="a")
    bg = _by_g(p0)
    assert bg["p2"][0][:2] == ("hi", "lo") and bg["p2"][0][4] == 1.0
    assert bg["p3"][0][:2] == ("top3", "lo3") and bg["p3"][0][4] == 3.0
    assert _by_g(dc.evals.pair_by(cp, "g", score="ir", value="a", min_margin=1.0))[
        "p2"
    ][0][:2] == ("hi", "lo")
    assert set(
        _by_g(dc.evals.pair_by(cp, "g", score="ir", value="a", min_margin=1.5))
    ) == {"p3"}
    assert "isFinite" not in _sql(p0, _clickhouse_dialect())
    # Int-returning Func with a float arg must stay integer and keep 2**53 precision.
    c_fn = _read(
        test_session, g=["p2", "p2"], ir=[lo, hi], arr=[[0.1], [0.2]], a=["lo", "hi"]
    )
    fn_score = func.ifelse(C("ir") >= 0, C("ir"), func.array.contains("arr", 0.2))
    p_fn = dc.evals.pair_by(c_fn, "g", score=fn_score, value="a")
    assert _is_integer_score_type(p_fn._query.steps[-1].score_expr.type)
    assert p_fn.to_list("high", "low", "margin") == [("hi", "lo", 1.0)]
    ce = _read(
        test_session,
        g=["ext", "ext"],
        ir=[(1 << 63) - 1, -(1 << 63)],
        a=["max_a", "min_a"],
    )
    assert dc.evals.pair_by(ce, "g", score="ir", value="a").to_list("high", "low") == [
        ("max_a", "min_a")
    ]
    assert (
        dc.evals.pair_by(
            ce, "g", score="ir", value="a", min_margin=float(1 << 63)
        ).count()
        == 1
    )
    assert (
        dc.evals.pair_by(ce, "g", score="ir", value="a", min_margin=1e20).count() == 0
    )


def test_pair_by_union_by_and_value_schemas(test_session):
    u1, u2 = _UnionOuter(child=_UnionInner(x=1, label="w")), _UnionOther(z=3.0)
    ch = _read(
        test_session,
        g=["g1", "g1"],
        r=[2.0, 1.0],
        v=[u1, u2],
        output={"g": str, "r": float, "v": _UnionOuter | _UnionOther},
    )
    br = dc.evals.pair_by(ch, "g", score="r", value="v.child")
    bc = dc.evals.pair_by(ch, "g", score="r", value="v._UnionOuter.child")
    assert br.schema == bc.schema and br.schema["high"] == (_UnionInner | None)
    assert br._query.hash() == bc._query.hash()
    assert (
        br.to_list("high", "low")
        == bc.to_list("high", "low")
        == [(_UnionInner(x=1, label="w"), None)]
    )
    ui = _UnionInner(x=1, label="a")
    uv = dc.evals.pair_by(
        _read(
            test_session,
            g=["g1", "g1"],
            r=[2.0, 1.0],
            v=[ui, u2],
            output={"g": str, "r": float, "v": _UnionInner | _UnionOther},
        ),
        "g",
        score="r",
        value="v",
    )
    assert uv.schema["high"] == (_UnionInner | _UnionOther) and uv.to_list(
        "high", "low"
    ) == [(ui, u2)]
    u_list_ch = _read(
        test_session,
        r=[2.0, 1.0],
        a=["a", "b"],
        u=[ui, _ListFieldKey(tags=["t"], tag="x")],
        output={"r": float, "a": str, "u": _UnionInner | _ListFieldKey},
    )
    with pytest.raises(ValueError, match="non-scalar collection"):
        dc.evals.pair_by(u_list_ch, "u", score="r", value="a")
    with pytest.raises(DataChainColumnError, match="union field"):
        dc.evals.pair_by(u_list_ch, "u.x", score="r", value="a")

    # Reject multi-arm union leaf paths in `by=` even when all arms are scalar.
    u_by = _read(
        test_session,
        g=[_RunMeta(task_id="t1", rev="r1"), _RunMeta(task_id="t1", rev="r2")],
        r=[2.0, 1.0],
        a=["hi", "lo"],
        output={"g": _RunMeta | _UnionOther, "r": float, "a": str},
    )
    for leaf in ("g.task_id", "g._RunMeta.task_id"):
        with pytest.raises(DataChainColumnError, match=r"union field.*\.mutate"):
            dc.evals.pair_by(u_by, leaf, score="r", value="a")
    with pytest.raises(DataChainColumnError, match="union field") as exc_info:
        dc.evals.pair_by(u_by, "g._RunMeta", score="r", value="a")
    assert ".mutate(" not in str(exc_info.value)
    # Whole-union grouping works when all arms are scalar, and projecting a leaf works.
    assert dc.evals.pair_by(u_by, "g", score="r", value="a").to_list() == []
    assert dc.evals.pair_by(
        u_by.mutate(key=C("g.task_id")), "key", score="r", value="a"
    ).to_list("key", "high", "low") == [("t1", "hi", "lo")]


def test_pair_by_empty_chain_and_hash_stability(test_session):
    empty = _read(
        test_session, g=[], r=[], a=[], output={"g": str, "r": float, "a": str}
    )
    p_empty = dc.evals.pair_by(empty, "g", score="r", value="a")
    assert list(p_empty.schema) == BASE_COLS and p_empty.to_records() == []
    a2 = ["g1", "g1"]
    base = _read(
        test_session, g=a2, r=[1.0, 0.0], c=[0.5, 0.1], u=["u1", "u2"], a=["a", "b"]
    )
    sc = C("r") - 0.01 * C("c")

    def _h(**kw):
        return dc.evals.pair_by(base, "g", score=sc, value="a", **kw)._query.hash()

    h1 = _h(k=1)
    assert is_sha256_hex(h1) and h1 == _h(k=1, names=("high", "low"), index=None)
    hashes = [
        _h(k=2),
        _h(min_margin=0.1),
        _h(tie_break="u"),
        _h(names=("chosen", "rejected")),
        _h(index="rank"),
        _h(index="pair_idx"),
    ]
    assert len({h1, *hashes}) == 7
    amb = _read(
        test_session,
        r=[1.0, 0.0],
        v=["w", "l"],
        **{"a,b": ["x", "x"], "a": ["x", "x"], "b": ["y", "z"]},
    )
    h_ab = dc.evals.pair_by(amb, "a,b", score="r", value="v")._query.hash()
    assert h_ab != dc.evals.pair_by(amb, ["a", "b"], score="r", value="v")._query.hash()


def test_pair_by_sql_plan_projection_and_dialects(test_session):
    src = _read(
        test_session,
        g=["g1", "g1"],
        r=[2.0, 1.0],
        u=["u1", "u2"],
        tags=[[1, 2], [3, 4]],
        unused=["a", "b"],
    )
    src.save("pair_by_proj_src")
    paired = dc.evals.pair_by(
        dc.read_dataset("pair_by_proj_src", session=test_session),
        "g",
        score="r",
        value="tags",
        tie_break="u",
        k=1,
    )
    ddb, ch = _sql(paired, duckdb_dialect), _sql(paired, _clickhouse_dialect())
    toks = (
        "ROW_NUMBER() OVER",
        "COUNT(*) OVER",
        "ASC NULLS LAST",
        "GROUP BY",
        "HAVING",
    )
    for sql in (ddb, ch):
        up = sql.upper()
        assert (
            all(t in up for t in toks)
            and " JOIN " not in up
            and not up.startswith("WITH ")
            and "unused" not in sql
        )
    assert (
        "least(" not in ddb.lower()
        and "CASE WHEN" in ddb
        and "isfinite(" in ddb
        and "any_value(CASE WHEN" in ddb
    )
    assert (
        "least(" not in ch.lower()
        and "CASE WHEN" in ch
        and "isFinite(" in ch
        and "anyIf(" in ch
    )
    pg = _sql(paired, postgresql.dialect())
    assert "any_value(CASE WHEN" in pg and "isFinite" not in pg


def test_pair_by_validation_errors(test_session):
    rm = _RichModel(name="t", tags=[1], meta={"x": 1})
    ch = _read(
        test_session,
        g=["g1", "g1"],
        r=[1.0, 0.0],
        u=["u1", "u2"],
        f=[True, False],
        tags=[["a"], ["b"]],
        rich=[rm, rm],
    )
    assert dc.evals.pair_by(ch, "rich.name", score="r", value="u").count() == 1
    bad_specs: list[tuple[type[Exception], str, list[Any]]] = [
        (ValueError, "k", [0]),
        (ValueError, "min_margin", [-0.1, float("nan")]),
        (ValueError, "by", ["", ["g", "g"], "tags", "rich"]),
        (ValueError, "score", ["u", "f", sa.desc(C("r")), "rich", C("rich")]),
        (ValueError, "value", [""]),
        (ValueError, "tie_break", ["tags", "rich", C("rich")]),
        (ValueError, "names", [(), ("", "low"), ("a.b", "low"), ("same", "same")]),
        (ValueError, "index", ["", "a.b"]),
        (TypeError, "k", [True, 1.5]),
        (TypeError, "min_margin", ["0.1"]),
        (TypeError, "by", [None, 123]),
        (TypeError, "score", [1.0]),
        (TypeError, "value", [123, func.sum("r"), func.row_number()]),
        (TypeError, "tie_break", [None]),
        (TypeError, "names", [None, (1, "low")]),
        (TypeError, "index", [True]),
    ]
    for exc, param, vals in bad_specs:
        for val in vals:
            with pytest.raises(exc):
                dc.evals.pair_by(
                    ch,
                    **{"by": "g", "score": "r", "value": "u", param: val},  # type: ignore[arg-type]
                )
    for param in ("by", "score", "value", "tie_break"):
        with pytest.raises(SignalResolvingError):
            dc.evals.pair_by(
                ch,
                **{"by": "g", "score": "r", "value": "u", param: "missing"},  # type: ignore[arg-type]
            )
    with pytest.raises(TypeError):
        dc.evals.pair_by(ch, "g", score="r")  # type: ignore[call-arg]


@pytest.mark.parametrize("param", ["score", "tie_break"])
def test_pair_by_rejects_aggregates_and_windows(test_session, param):
    class _CustomAggFunc(Func):
        is_agg = True

    ch = _read(test_session, g=["g1", "g1"], r=[1.0, 0.0], ir=[1, 2], u=["u1", "u2"])
    w = func.window(partition_by="g", order_by="u")
    agg_with_flag = Func("custom_agg", inner=lambda c: c, cols=["r"], is_agg=True)
    agg_win_flag = Func("custom_win_agg", inner=lambda c: c, cols=["r"])
    agg_win_flag.supports_window = True
    win_callable = Func("custom_win", inner=lambda c: c, cols=["r"])
    win_callable.has_window = lambda: True  # type: ignore[attr-defined]
    bad = [
        func.sum("r"),
        func.count(),
        func.count("r"),
        func.count(where=C("r") > 0),
        func.count_distinct("r"),
        func.stddev("r"),
        func.arg_max("r", "u"),
        func.avg("r"),
        func.min("r"),
        func.max("r"),
        func.any_value("r"),
        func.collect("r"),
        func.concat("u"),
        func.xor_agg("ir"),
        func.row_number(),
        func.row_number().over(w),
        func.rank(),
        func.rank().over(w),
        func.dense_rank().over(w),
        func.first("r").over(w),
        1 + func.sum("r"),
        func.cast(func.row_number().over(w), float),
        func.case((func.row_number().over(w) == 1, 1.0), else_=0.0),
        C("r") + func.sum("r"),
        sa.func.sum(C("r")),
        sa.func.row_number(),
        sa.func.row_number().over(partition_by=C("g"), order_by=C("u")),
        _CustomAggFunc("custom_sub_agg", inner=lambda c: c, cols=["r"]),
        agg_with_flag,
        agg_win_flag,
        win_callable,
    ]
    if param == "tie_break":
        bad.append(sa.desc(sa.func.sum(C("r"))))
    for expr in bad:
        kw = {"score": "r", "value": "u", param: expr}
        with pytest.raises(ValueError, match="cannot contain"):
            dc.evals.pair_by(ch, "g", **kw)  # type: ignore[arg-type]


@pytest.mark.parametrize("fn_name", ["pass_at_k", "pass_hat_k"])
def test_pair_by_allows_scalar_pass_k_and_rejects_aggregate_children(
    test_session, fn_name
):
    def _pass_fn(n_arg: Any, c_arg: Any, k_val: int) -> Func:
        return Func(
            fn_name,
            inner=lambda n, c, kv: (
                sa.cast(c, sql_types.Float()) / sa.cast(n + 0 * kv, sql_types.Float())
            ),
            cols=[n_arg, c_arg],
            args=[k_val],
            result_type=float,
        )

    ch = _read(test_session, g=["g1", "g1"], n=[4, 4], c=[3, 1], a=["hi", "lo"])
    for n_col, c_col in [("n", "c"), (C("n"), C("c"))]:
        paired = dc.evals.pair_by(ch, "g", score=_pass_fn(n_col, c_col, 2), value="a")
        assert paired.to_list("high", "low", "high_score", "low_score") == [
            ("hi", "lo", 0.75, 0.25)
        ]

    for bad_score in (
        _pass_fn("n", func.sum("c"), 2),
        _pass_fn(func.count(), func.sum("c"), 5),
        _pass_fn(C("n"), sa.func.sum(C("c")), 2),
    ):
        with pytest.raises(ValueError, match="cannot contain aggregate functions"):
            dc.evals.pair_by(ch, "g", score=bad_score, value="a")


def test_pair_by_output_collisions(test_session):
    def _chk(bc, val="v", index=None, **kw):
        with pytest.raises(DataChainParamsError, match="collides"):
            dc.evals.pair_by(
                _read(test_session, r=[1.0, 0.0], **kw),
                bc,
                score="r",
                value=val,
                index=index,
            )

    for res in ("high", "High", "MARGIN"):
        _chk(res, **{res: ["a", "a"], "v": ["x", "y"]})
    _chk("Pair_Idx", index="pair_idx", Pair_Idx=["a", "a"], v=["x", "y"])
    rm = _RunMeta
    _chk("High.task_id", High=[rm(task_id="t1"), rm(task_id="t1")], v=["x", "y"])
    _chk(
        "High__Task_ID",
        High__Task_ID=["t1", "t1"],
        v=[rm(task_id="a"), rm(task_id="b")],
    )
    u_vals = [_UnionOuter(child=_UnionInner(x=1, label="w")), _UnionOther(z=2.0)]
    with pytest.raises(DataChainParamsError, match="reserved '___type_tag'"):
        _read(
            test_session,
            r=[1.0, 0.0],
            High___Type_Tag=["t1", "t1"],
            v=u_vals,
            output={"High___Type_Tag": str, "r": float, "v": _UnionOuter | _UnionOther},
        )
    with pytest.raises(DataChainParamsError, match="same export column"):
        _read(test_session, r=[1.0, 0.0], g=["a", "a"], G=["b", "b"], v=["x", "y"])

    a2 = ["a", "a"]
    base = _read(
        test_session, g=a2, chosen=a2, pair_idx=a2, rank=a2, r=[1.0, 0.0], v=["x", "y"]
    )
    bad_kw: list[tuple[str, dict[str, Any]]] = [
        ("g", {"names": ("same", "SAME")}),
        ("g", {"names": ("margin", "low")}),
        ("g", {"names": ("foo", "Foo_Score")}),
        ("g", {"names": ("high", "low"), "index": "HIGH"}),
        ("g", {"names": ("chosen", "rejected"), "index": "Chosen_Score"}),
        ("chosen", {"names": ("chosen", "rejected")}),
        ("pair_idx", {"index": "pair_idx"}),
        ("rank", {"index": "Rank"}),
    ]
    for bc, kw in bad_kw:
        with pytest.raises(DataChainParamsError, match="collides"):
            dc.evals.pair_by(base, bc, score="r", value="v", **kw)
    p1 = dc.evals.pair_by(base, "chosen", score="r", value="v")
    assert p1.to_list("chosen", "high", "low") == [("a", "x", "y")]
    p2 = dc.evals.pair_by(base, "pair_idx", score="r", value="v")
    assert p2.to_list("pair_idx", "high", "low") == [("a", "x", "y")]
    p3 = dc.evals.pair_by(
        base, "g", score="r", value="v", names=("pair_idx", "low"), index="rank"
    )
    assert p3.to_list("g", "pair_idx", "low", "rank") == [("a", "x", "y", 0)]


def test_pair_by_deterministic_tie_breaker_sys_id_and_leaf_fallback(test_session):
    _read(
        test_session, g=["g"] * 4, r=[1.0, 1.0, 0.0, 0.0], a=["w1", "w2", "l1", "l2"]
    ).save("pair_by_det_sys_src")
    saved = dc.read_dataset("pair_by_det_sys_src", session=test_session)
    ps, ch_d = (
        dc.evals.pair_by(saved, "g", score="r", value="a", k=None, index="pair_idx"),
        _clickhouse_dialect(),
    )
    ps_sql = _sql(ps, ch_d)
    assert (
        "sys" not in ps.signals_schema.values
        and "sys__id" not in ps.schema
        and "sys__id ASC NULLS LAST" in ps_sql
        and "a ASC NULLS LAST" in ps_sql
    )
    got_ps = ps.order_by("pair_idx").to_list("pair_idx", "high", "low")
    if os.environ.get("DATACHAIN_WAREHOUSE"):
        assert [p[0] for p in got_ps] == [0, 1]
        assert {p[1] for p in got_ps} == {"w1", "w2"} and {p[2] for p in got_ps} == {
            "l1",
            "l2",
        }
    else:
        assert got_ps == [(0, "w1", "l2"), (1, "w2", "l1")]
    p_sys = dc.evals.pair_by(saved, "sys.rand", score="r", value="a", k=None)
    assert "sys" in p_sys.signals_schema.values and "sys" not in p_sys.schema

    dup_sys = _read(
        test_session, g=["g"] * 4, r=[1.0, 1.0, 0.0, 0.0], a=["wb", "wa", "lb", "la"]
    ).mutate(sys__id=sa.literal(1))
    assert dc.evals.pair_by(
        dup_sys, "g", score="r", value="a", k=None, index="pair_idx"
    ).order_by("pair_idx").to_list("pair_idx", "high", "low") == [
        (0, "wa", "lb"),
        (1, "wb", "la"),
    ]

    tied_u = _read(test_session, g=["g", "g"], r=[1.0, 0.0], a=["wb", "lb"]).union(
        _read(test_session, g=["g", "g"], r=[1.0, 0.0], a=["wa", "la"])
    )
    assert dc.evals.pair_by(
        tied_u, "g", score="r", value="a", k=None, index="pair_idx"
    ).order_by("pair_idx").to_list("pair_idx", "high", "low") == [
        (0, "wa", "lb"),
        (1, "wb", "la"),
    ]

    left = _read(
        test_session, g=["g"] * 4, ik=["k1", "k2", "k3", "k4"], r=[1.0, 1.0, 0.0, 0.0]
    )
    merged = left.merge(
        _read(test_session, ik=["k1", "k2", "k3", "k4"], a=["wz", "wa", "lz", "la"]),
        on="ik",
    )
    pns = dc.evals.pair_by(merged, "g", score="r", value="a", k=None, index="pair_idx")
    ns_sql = _sql(pns, ch_d)
    assert (
        "sys" not in merged.signals_schema.values
        and "sys__id ASC NULLS LAST" not in ns_sql
        and "a ASC NULLS LAST" in ns_sql
    )
    assert pns.order_by("pair_idx").to_list("pair_idx", "high", "low") == [
        (0, "wa", "lz"),
        (1, "wz", "la"),
    ]


def test_pair_by_uint64_clickhouse_margin_overflow_safe(test_session):
    u64, u32, d = sql_types.UInt64(), sql_types.UInt32(), _clickhouse_dialect()
    mx, mn = sa.func.max(sa.column("s", u64)), sa.func.min(sa.column("s", u64))

    def _sel(x):
        return str(
            sa.select(x).compile(dialect=d, compile_kwargs={"literal_binds": True})
        )

    h1, m1 = _int_margin_sql(mx, mn, u64, 0.0)
    fsql = "Float64" if "clickhouse" in sql_types._registry else "FLOAT"
    msql = _sel(m1)
    assert (
        h1 is None
        and f"max(s) <= {(1 << 63) - 1}" in msql
        and f"CAST(max(s) AS {fsql}) - CAST(min(s) AS {fsql})" in msql
    )
    req = 1 << 63
    hsql = _sel(_int_margin_sql(mx, mn, u64, float(req))[0])
    assert f"max(s) <= {(1 << 63) - 1}" in hsql and "CAST(max(s)" in hsql
    assert isinstance(_int_margin_sql(mx, mn, u64, 1e20)[0], sa.sql.elements.False_)
    h32, _ = _int_margin_sql(
        sa.func.max(sa.column("s", u32)), sa.func.min(sa.column("s", u32)), u32, 100.0
    )
    assert f"max(s) <= {(1 << 31) - 1}" in _sel(h32)

    rs = _read(test_session, g=["g1"] * 4, a=["a", "b", "c", "d"])
    pr = dc.evals.pair_by(rs, "g", score="sys.rand", value="a", k=2)
    rows = pr.to_list("high_score", "low_score", "margin")
    assert len(rows) <= 2 and all(hs > ls and m > 0 for hs, ls, m in rows)
    assert (
        dc.evals.pair_by(rs, "g", score="sys.rand", value="a", min_margin=10.0).count()
        <= 2
    )


def test_pair_by_value_col_alias_isolation_and_win_group_by(test_session):
    reserved = ("low", "high", "margin", "pair_idx", "chosen", "rank")
    ch = _read(
        test_session,
        g=["a", "a"],
        r=[2.0, 1.0],
        **{c: ["win", "lose"] for c in reserved},
    )
    for col in ("low", "high", "margin", "pair_idx"):
        assert dc.evals.pair_by(
            ch, "g", score="r", value=col, k=2, index="pair_idx"
        ).to_list("high", "low", "pair_idx") == [("win", "lose", 0)]
    assert dc.evals.pair_by(ch, "g", score="r", value="pair_idx").to_list(
        "high", "low"
    ) == [("win", "lose")]
    p_c = dc.evals.pair_by(
        ch,
        "g",
        score="r",
        value="chosen",
        k=2,
        names=("chosen", "rejected"),
        index="rank",
    )
    assert p_c.to_list("chosen", "rejected", "rank") == [("win", "lose", 0)]
    pg_sql = _sql(
        dc.evals.pair_by(ch, "g", score="r", value="low", k=2), postgresql.dialect()
    )
    assert (
        "least(" not in pg_sql.split("GROUP BY ", 1)[1].split("HAVING ", 1)[0].lower()
    )
    rms = [_RunMeta(task_id="t1", rev="2"), _RunMeta(task_id="t2", rev="1")]
    assert dc.evals.pair_by(
        _read(test_session, g=["a", "a"], r=[2.0, 1.0], low=rms),
        "g",
        score="r",
        value="low",
    ).to_list("high", "low") == [tuple(rms)]


def test_pair_by_no_sys_id_excludes_json_and_array_from_order_by(test_session):
    rw = _RichModel(name="w", tags=[1, 2], meta={"x": 1})
    rl = _RichModel(name="l", tags=[3, 4], meta={"x": 2})
    imgs = [ImageFile(source="s3://b", path=p) for p in ("w.png", "l.png")]
    left = _read(
        test_session, g=["a", "a"], k=[1, 2], r=[2.0, 1.0], rich=[rw, rl], img=imgs
    )
    merged = left.merge(_read(test_session, k=[1, 2], extra=[10, 20]), on="k")
    ch_d = _clickhouse_dialect()

    def _ord(chain):
        return _sql(chain, ch_d).split("ORDER BY ", 1)[1].split(")", 1)[0]

    pr = dc.evals.pair_by(merged, "g", score="r", value="rich")
    oc = _ord(pr)
    assert (
        "sys" not in merged.signals_schema.values and "rich__name ASC NULLS LAST" in oc
    )
    assert (
        "rich__tags" not in oc
        and "rich__meta" not in oc
        and pr.to_list("high.name", "low.name") == [("w", "l")]
    )
    ic = _ord(dc.evals.pair_by(merged, "g", score="r", value="img"))
    assert "img__path ASC NULLS LAST" in ic and "img__location" not in ic
    for sub, exp in (
        ("rich.tags", ([1, 2], [3, 4])),
        ("rich.meta", ({"x": 1}, {"x": 2})),
    ):
        assert dc.evals.pair_by(merged, "g", score="r", value=sub).to_list(
            "high", "low"
        ) == [exp]


def test_pair_by_custom_names_and_index(test_session):
    ch = _read(
        test_session,
        g=["g1"] * 4 + ["g2"] * 2,
        r=[10.0, 8.0, 3.0, 1.0, 5.0, 2.0],
        a=["a10", "a8", "a3", "a1", "b5", "b2"],
    )
    cols = ["g", "chosen", "rejected", "chosen_score", "rejected_score", "margin"]
    dpo = dc.evals.pair_by(
        ch, "g", score="r", value="a", k=2, names=["chosen", "rejected"]
    )
    ddb = _sql(dpo, duckdb_dialect)
    assert (
        list(dpo.schema) == cols
        and "AS pair_idx" not in ddb
        and "GROUP BY" in ddb.upper()
    )
    got = sorted(
        dpo.to_list("g", "chosen", "rejected", "chosen_score", "rejected_score")
    )
    assert got == [
        ("g1", "a10", "a1", 10.0, 1.0),
        ("g1", "a8", "a3", 8.0, 3.0),
        ("g2", "b5", "b2", 5.0, 2.0),
    ]
    dpo.save("pair_by_no_index_saved")
    rel = dc.read_dataset("pair_by_no_index_saved", session=test_session)
    assert rel.schema == dpo.schema and rel.count() == 3

    for idx_name in ("pair_idx", "rank"):
        ranked = dc.evals.pair_by(
            ch,
            "g",
            score="r",
            value="a",
            k=None,
            names=("chosen", "rejected"),
            index=idx_name,
        )
        assert list(ranked.schema) == [*cols, idx_name]
        assert ranked.schema[idx_name] is int
        rows = ranked.order_by("g", idx_name).to_list(
            "g", idx_name, "chosen", "rejected", "margin"
        )
        assert rows == [
            ("g1", 0, "a10", "a1", 9.0),
            ("g1", 1, "a8", "a3", 5.0),
            ("g2", 0, "b5", "b2", 3.0),
        ]


def test_pair_by_score_and_check_ergonomics(test_session):
    grades = [
        Score(value=0.9, status="ok", reason="great"),
        Score(value=0.2, status="ok", reason="weak"),
        Score(status="abstain", reason="insufficient context"),
        Score(status="error", reason="timeout"),
    ]
    chks = [
        Check(status="pass"),
        Check(status="fail", rules=["canary"], details=["canary@offset 0"]),
        Check(status="pass"),
        Check(status="error", error="read_error: OSError"),
    ]
    scored = _read(
        test_session,
        task_id=["t1"] * 4,
        answer=["good", "bad", "abstained", "errored"],
        grade=grades,
        grade_opt=[grades[0], grades[1], None, grades[3]],
        chk=chks,
        output={
            "task_id": str,
            "answer": str,
            "grade": Score,
            "grade_opt": Score | None,
            "chk": Check,
        },
    )
    paired = dc.evals.pair_by(scored, "task_id", score="grade.value", value="answer")
    assert paired.to_list("task_id", "high", "low", "high_score", "low_score") == [
        ("t1", "good", "bad", 0.9, 0.2)
    ]

    scored.save("pair_by_score_saved")
    reloaded = dc.read_dataset("pair_by_score_saved", session=test_session)
    assert dc.evals.pair_by(
        reloaded, "task_id", score="grade.value", value="answer"
    ).to_list("high", "low") == [("good", "bad")]
    assert dc.evals.pair_by(
        scored, "task_id", score="grade_opt.value", value="answer"
    ).to_list("high", "low") == [("good", "bad")]
    assert dc.evals.pair_by(
        scored, "task_id", score="grade.value", value="grade"
    ).to_list("high", "low") == [(grades[0], grades[1])]
    assert dc.evals.pair_by(
        scored, "task_id", score="grade.value", value="chk"
    ).to_list("high", "low") == [(chks[0], chks[1])]

    with pytest.raises(ValueError, match=r"grade\.value"):
        dc.evals.pair_by(scored, "task_id", score="grade", value="answer")
    with pytest.raises(ValueError, match=r"grade\.value"):
        dc.evals.pair_by(scored, "task_id", score=C("grade"), value="answer")
    with pytest.raises(ValueError, match=r"grade_opt\.value"):
        dc.evals.pair_by(scored, "task_id", score="grade_opt", value="answer")
    with pytest.raises(ValueError, match="Check column 'chk'"):
        dc.evals.pair_by(scored, "task_id", score="chk", value="answer")
    with pytest.raises(ValueError, match="complex object"):
        dc.evals.pair_by(
            scored, "task_id", score="grade.value", value="answer", tie_break="grade"
        )
    with pytest.raises(ValueError, match="numeric"):
        dc.evals.pair_by(scored, "task_id", score="grade.status", value="answer")


def test_pair_by_delta_disabled(test_session):
    _read(test_session, g=["g1", "g1"], r=[1.0, 0.0], a=["hi", "lo"]).save(
        "pair_by_delta_src"
    )
    delta_chain = dc.read_dataset(
        "pair_by_delta_src", session=test_session, delta=True, delta_on="a"
    )
    with pytest.raises(NotImplementedError, match="delta_unsafe=True"):
        dc.evals.pair_by(delta_chain, "g", score="r", value="a")

    unsafe_chain = dc.read_dataset(
        "pair_by_delta_src",
        session=test_session,
        delta=True,
        delta_on="a",
        delta_unsafe=True,
    )
    assert dc.evals.pair_by(unsafe_chain, "g", score="r", value="a").to_list(
        "high", "low"
    ) == [("hi", "lo")]
