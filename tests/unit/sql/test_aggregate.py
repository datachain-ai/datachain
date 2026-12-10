import math
import re
from fractions import Fraction

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import CompileError

from datachain import C, func
from datachain.hash_utils import hash_column_elements
from datachain.lib.signal_schema import SignalSchema
from datachain.sql import select
from datachain.sql.functions import aggregate as sql_agg
from datachain.sql.sqlite.base import (
    SqliteArgMax,
    SqliteArgMin,
    SqliteStddevPop,
    SqliteStddevSamp,
    _log_comb_ratio,
    sqlite_dialect,
    sqlite_pass_at_k,
    sqlite_pass_hat_k,
)
from datachain.sql.sqlite.base import setup as sqlite_setup
from tests.utils import clickhouse_dialect

_CH_DIALECT = clickhouse_dialect()
_SCHEMA = SignalSchema(
    {
        "val": str,
        "ord": float,
        "tie": int,
        "score": float,
        "opt_col": int | None,  # type: ignore[dict-item]
        "tags": list[int],
        "meta": dict,
        "n": int,
        "c": int,
        "flag": bool,
    }
)


def _ch(expr, *, literal_binds: bool = False) -> str:
    kw = {"literal_binds": True} if literal_binds else {}
    return str(select(expr).compile(dialect=_CH_DIALECT, compile_kwargs=kw))


def _sqlite(expr, *, literal_binds: bool = False) -> str:
    sqlite_setup()
    kw = {"literal_binds": True} if literal_binds else {}
    return str(select(expr).compile(dialect=sqlite_dialect, compile_kwargs=kw))


def test_clickhouse_compile_arg_max_and_min():
    ov = "isNotNull(ord) AND NOT isNaN(ord)"
    sv = "isNotNull(score) AND NOT isNaN(score)"

    def c(fn, *a, lbl="out", **kw):
        return fn(*a, **kw).get_column(_SCHEMA, label=lbl)

    assert (
        f"if(countIf({ov}) = 0, NULL, tupleElement(argMaxIf(tuple(val), ord, {ov}), 1))"
        in _ch(c(func.arg_max, "val", "ord"))
    )
    assert (
        f"argMaxIf(tuple(val), tuple(ord, if(isNotNull(tie), 1, 0), tie), {ov})"
        in _ch(c(func.arg_max, "val", "ord", tie_break="tie"))
    )
    assert (
        f"if(countIf({ov}) = 0, NULL, tupleElement(argMinIf(tuple(val), ord, {ov}), 1))"
        in _ch(c(func.arg_min, "val", "ord"))
    )
    assert (
        f"argMinIf(tuple(val), tuple(ord, if(isNotNull(tie), 0, 1), tie), {ov})"
        in _ch(c(func.arg_min, "val", "ord", tie_break="tie"))
    )

    arr = c(func.arg_max, "tags", "ord", lbl="bt")
    assert arr.type.dc_nullable is False
    assert (
        f"if(countIf({ov}) = 0, [], "
        f"tupleElement(argMaxIf(tuple(tags), ord, {ov}), 1)) AS bt" in _ch(arr)
    )
    dct = c(func.arg_min, "meta", "ord", lbl="wm")
    assert dct.type.dc_nullable is False
    assert (
        f"if(countIf({ov}) = 0, '{{}}', "
        f"tupleElement(argMinIf(tuple(meta), ord, {ov}), 1)) AS wm" in _ch(dct)
    )

    # Non-float order skips isNaN(); float tie-break and float expressions include it.
    int_ord = _ch(c(func.arg_max, "val", "tie", tie_break="score"))
    assert (
        f"argMaxIf(tuple(val), tuple(tie, if({sv}, 1, 0), score), isNotNull(tie))"
        in int_ord
    )
    assert "isNotNull(ord + 1) AND NOT isNaN(ord + 1)" in _ch(
        c(func.arg_min, "val", C("ord") + 1), literal_binds=True
    )


def test_clickhouse_compile_count_distinct_and_stddev():
    u = func.count_distinct("opt_col").get_column(_SCHEMA, label="u")
    assert u.type.dc_nullable is False and "count(DISTINCT opt_col) AS u" in _ch(u)
    assert "count(DISTINCT opt_col) AS u" in _sqlite(u)

    samp = func.stddev("score").get_column(_SCHEMA, label="sd")
    pop = func.stddev("score", pop=True).get_column(_SCHEMA, label="sd_pop")
    assert samp.type.dc_nullable is True and pop.type.dc_nullable is True
    for col, fn_s, cnt_s, lbl in (
        (samp, "stddevSampStable(score)", "count(score) < 2", "AS sd"),
        (pop, "stddevPopStable(score)", "count(score) < 1", "AS sd_pop"),
    ):
        sql = _ch(col)
        assert (
            fn_s in sql
            and cnt_s in sql
            and "isFinite(toFloat64(ifNull(score, 0)))" in sql
        )
        assert "CAST(NULL AS Nullable(Float64))" in sql and lbl in sql
    assert "dc_stddev_samp(score) AS sd" in _sqlite(samp)
    assert "dc_stddev_pop(score) AS sd_pop" in _sqlite(pop)


def _eval_ch_sql(sql: str, env: dict) -> float | None:
    py = re.sub(r"\s+AS\s+\w+$", "", sql.removeprefix("SELECT ").strip())
    py = py.replace("CAST(NULL AS Nullable(Float64))", "None")
    py = re.sub(r"\bNULL\b", "None", py)
    for op, py_op in ((r"\bOR\b", "or"), (r"\bAND\b", "and"), (r"\bNOT\b", "not")):
        py = re.sub(op, py_op, py)
    py = re.sub(r"(?<![<>!=])=(?!=)", "==", py)
    py = re.sub(r"\bif\(", "ch_if(", py)
    ns = {
        "ch_if": lambda cond, a, b: a if cond else b,
        "isNull": lambda x: x is None,
        "ifNull": lambda x, d: d if x is None else x,
        "toFloat64": float,
        "isFinite": math.isfinite,
        "floor": lambda x: math.floor(x) if math.isfinite(x) else x,
        "least": min,
        "greatest": max,
        "pow": lambda x, y: (
            0.0 if x == float("inf") and y < 0 else float(x) ** float(y)
        ),
        "lgamma": math.lgamma,
        "log1p": math.log1p,
        "log": math.log,
        "exp": math.exp,
        **env,
    }
    return eval(py, {"__builtins__": {}}, ns)  # noqa: S307


def test_compile_pass_k():
    for fn, sql_fn, sq_name, extra in (
        (func.pass_at_k, sql_agg.pass_at_k, "dc_pass_at_k", "log1p("),
        (func.pass_hat_k, sql_agg.pass_hat_k, "dc_pass_hat_k", "c < 8, 0.0"),
    ):
        col8 = fn("n", "c", 8).get_column(_SCHEMA, label="p8")
        ch8 = _ch(col8)
        assert col8.type.dc_nullable is True and "lgamma(" not in ch8 and extra in ch8
        assert "floor(toFloat64(ifNull(n, 0))) != toFloat64(ifNull(n, 0))" in ch8
        assert f"{sq_name}(n, c, 8) AS p8" in _sqlite(col8, literal_binds=True)
        ch1 = _ch(fn("n", "c", 1).get_column(_SCHEMA, label="p1"))
        assert "lgamma(" not in ch1 and "toFloat64(ifNull(c, 0)) / greatest(1.0" in ch1
        assert "CAST(NULL AS Nullable(Float64)) AS p0" in _ch(
            fn("n", "c", 0).get_column(_SCHEMA, label="p0")
        )

        for arg in (True, "flag"):
            cb = fn(arg, "c" if arg == "flag" else 1, 1).get_column(_SCHEMA, label="pb")
            assert "isNull(NULL)" in _ch(cb) and f"{sq_name}(NULL," in _sqlite(
                cb, literal_binds=True
            )

        dyn = _ch(sql_fn(sa.column("n"), sa.column("c"), sa.column("k")))
        assert (
            "isNull(k)" in dyn
            and "k < 1 OR n < k OR c < 0 OR c > n" in dyn
            and "isFinite(toFloat64(ifNull(k, 0)))" in dyn
        )

        inl = fn(
            func.count(), func.sum(func.ifelse(C("score") >= 1.0, 1, 0)), 4
        ).get_column(_SCHEMA, label="p4")
        ch_inl = _ch(inl, literal_binds=True)
        assert (
            "count(*)" in ch_inl
            and "sum(CASE WHEN (score >= 1.0) THEN 1 ELSE 0 END)" in ch_inl
            and "lgamma(" not in ch_inl
        )
        assert (
            f"{sq_name}(count(*), sum(CASE WHEN (score >= 1.0) THEN 1 ELSE 0 END), 4)"
            in _sqlite(inl, literal_binds=True)
        )


def test_clickhouse_pass_k_numerical_and_raw_int_validation():
    ch_k100 = _ch(func.pass_hat_k("n", "c", 100).get_column(_SCHEMA))
    assert "log1p(" in ch_k100 and "lgamma(" in ch_k100
    n_c, c_c, k_c = sa.column("n"), sa.column("c"), sa.column("k")
    nb = 6367044771238331910
    ex_hat = float(Fraction(math.comb(10, 5), math.comb(nb, 5)))
    ex_at = float(1 - Fraction(math.comb(nb - 7, 5), math.comb(nb, 5)))
    log_fb = sum(math.log1p(-20_000 / (10**15 - i)) for i in range(20_000))
    hat = [
        (10**15, 10**15 - 1, 2, 0.999999999999998),
        (nb, 10, 5, ex_hat),
        (10**15, 10**15 - 20_000, 20_000, math.exp(log_fb)),
        (1e308, 1e307, 10_001, 0.0),
        (2**53, 2**53 + 1, 1, None),
        (2**53 + 1, 2**53, 2**53 + 1, 0.0),
    ]
    at = [
        (10**15, 1, 2, 2e-15),
        (nb, 7, 5, ex_at),
        (10**15, 20_000, 20_000, -math.expm1(log_fb)),
        (1e308, 1e307, 10_001, 1.0),
        (2**53, 2**53 + 1, 1, None),
        (2**53 + 2, 2**53 + 1, 1, 1.0 - 1.0 / (2**53 + 2)),
        (2**53 + 2, 2**53 + 1, 2, 1.0),
    ]
    for dyn in (False, True):
        for fn, cases in ((sql_agg.pass_hat_k, hat), (sql_agg.pass_at_k, at)):
            for n, c, k, exp in cases:
                got = _eval_ch_sql(
                    _ch(fn(n_c, c_c, k_c if dyn else k), literal_binds=True),
                    {"n": n, "c": c, **({"k": k} if dyn else {})},
                )
                assert (
                    got == exp
                    if exp is None or exp in (0.0, 1.0)
                    else got == pytest.approx(exp, rel=1e-12, abs=0)
                )
    assert (
        _eval_ch_sql(
            _ch(sql_agg.pass_hat_k(n_c, c_c, k_c)),
            {"n": 2**53, "c": 2**53, "k": 2**53 + 1},
        )
        is None
    )


def test_sqlite_compile_and_dialect_errors():
    for expr, exp in (
        (
            func.arg_max("val", "ord").get_column(_SCHEMA, label="b"),
            "dc_arg_max(val, ord) AS b",
        ),
        (
            func.arg_min("val", "ord", tie_break="tie").get_column(_SCHEMA, label="w"),
            "dc_arg_min(val, ord, tie) AS w",
        ),
        (
            func.arg_max("tags", "ord").get_column(_SCHEMA, label="bt"),
            "coalesce(dc_arg_max(tags, ord), '[]') AS bt",
        ),
        (
            func.arg_min("meta", "ord").get_column(_SCHEMA, label="wm"),
            "coalesce(dc_arg_min(meta, ord), '{}') AS wm",
        ),
    ):
        assert exp in _sqlite(expr)

    a, b, n, c = sa.column("a"), sa.column("b"), sa.column("n"), sa.column("c")
    for fn, args, eid in (
        (sql_agg.arg_max, (a, b), "aggregate.arg_max"),
        (sql_agg.arg_min, (a, b), "aggregate.arg_min"),
        (sql_agg.stddev_samp, (a,), "aggregate.stddev_samp"),
        (sql_agg.stddev_pop, (a,), "aggregate.stddev_pop"),
        (sql_agg.pass_at_k, (n, c, 8), "aggregate.pass_at_k"),
        (sql_agg.pass_hat_k, (n, c, 8), "aggregate.pass_hat_k"),
    ):
        with pytest.raises(NotImplementedError, match=re.escape(eid)):
            fn(*args).compile(dialect=postgresql.dialect())

    for expr, msg in (
        (sql_agg.arg_max(a), "2 or 3 arguments"),
        (sql_agg.stddev_samp(a, b), "exactly 1 argument"),
        (sql_agg.pass_at_k(n, c), "exactly 3 arguments"),
        (sql_agg.lag(), "1 to 3 arguments"),
    ):
        with pytest.raises(CompileError, match=msg):
            _ch(expr)


def test_sql_cache_disabled_and_query_hashes():
    for cls, expr in (
        (sql_agg.pass_at_k, sql_agg.pass_at_k(sa.column("n"), sa.column("c"), 1)),
        (sql_agg.pass_hat_k, sql_agg.pass_hat_k(sa.column("n"), sa.column("c"), 1)),
        (sql_agg.lag, sql_agg.lag(sa.column("a"), 1)),
        (sql_agg.lead, sql_agg.lead(sa.column("a"), 1)),
    ):
        assert (
            cls.inherit_cache is False and sa.select(expr)._generate_cache_key() is None
        )
    sd1 = func.stddev("score").get_column(_SCHEMA, label="sd")
    sd2 = func.stddev("score", pop=True).get_column(_SCHEMA, label="sd")
    p1 = func.pass_at_k("n", "c", 1).get_column(_SCHEMA, label="p")
    p8 = func.pass_at_k("n", "c", 8).get_column(_SCHEMA, label="p")
    ph1 = func.pass_hat_k("n", "c", 1).get_column(_SCHEMA, label="p")
    ph8 = func.pass_hat_k("n", "c", 8).get_column(_SCHEMA, label="p")
    assert len({hash_column_elements([x]) for x in (sd1, sd2)}) == 2
    assert len({hash_column_elements([x]) for x in (p1, p8, ph1, ph8)}) == 4


def test_sqlite_welford_and_arg_extremum_units():
    nan, inf, ninf = float("nan"), float("inf"), float("-inf")

    def _agg(cls, *rows):
        agg = cls()
        for r in rows:
            agg.step(*r)
        return agg.finalize()

    assert _agg(SqliteArgMax, ("nan", nan, 1.0), ("none", None, 2.0)) is None
    assert _agg(SqliteArgMax, ("nan", nan, 1.0), ("ok", 2.0, 1.0)) == "ok"
    assert _agg(SqliteArgMin, ("nan", nan, 1.0), ("ok", 2.0, 1.0)) == "ok"
    assert _agg(SqliteArgMax, ("first", 10, nan), ("second", 10, 5)) == "second"
    assert (
        _agg(
            SqliteArgMin,
            ("real", 10.0, 5.0),
            ("nan_tb", 10.0, nan),
            ("other", 10.0, 7.0),
        )
        == "real"
    )
    assert (
        _agg(SqliteArgMax, ("ninf", ninf, 0.0), ("nan", nan, 0.0), ("inf", inf, 0.0))
        == "inf"
    )
    assert (
        _agg(SqliteArgMin, ("ninf", ninf, 0.0), ("nan", nan, 0.0), ("inf", inf, 0.0))
        == "ninf"
    )
    assert _agg(SqliteArgMax, ("num", 1), ("str", "2"), ("blob", b"0")) == "blob"
    assert _agg(SqliteArgMax, ("num_tb", 1, 100), ("str_tb", 1.0, "a")) == "str_tb"

    assert _agg(SqliteStddevSamp, (None,), (nan,), (1.0,)) is None
    assert _agg(SqliteStddevPop, (1.0,), (2.0,), (nan,)) is None
    s_ro = SqliteStddevSamp()
    s_ro.count, s_ro.m2 = 2, -1e-16
    assert s_ro.finalize() == 0.0
    assert _agg(SqliteStddevSamp, (1.5e308,), (-1.5e308,)) == inf


def test_sqlite_pass_k_units_and_validation():
    nb, k = 6367044771238331910, 5
    ex_at = float(1 - Fraction(math.comb(nb - 7, k), math.comb(nb, k)))
    ex_hat = float(Fraction(math.comb(10, k), math.comb(nb, k)))
    assert sqlite_pass_at_k(nb, 7, k) == pytest.approx(ex_at, rel=1e-12, abs=0)
    assert sqlite_pass_hat_k(nb, 10, k) == pytest.approx(ex_hat, rel=1e-12, abs=0)
    assert sqlite_pass_at_k(10.0, 2.0, 2) == pytest.approx(sqlite_pass_at_k(10, 2, 2))
    log_fb = sum(math.log1p(-20_000 / (10**15 - i)) for i in range(20_000))
    assert sqlite_pass_at_k(10**15, 20_000, 20_000) == pytest.approx(
        -math.expm1(log_fb), rel=1e-12, abs=0
    )
    assert sqlite_pass_hat_k(10**15, 10**15 - 20_000, 20_000) == pytest.approx(
        math.exp(log_fb), rel=1e-12, abs=0
    )
    assert sqlite_pass_hat_k(25_000, 24_999, 12_000) == pytest.approx(
        1.0 - 12_000 / 25_000, rel=1e-12, abs=0
    )
    n_h, c_h = 1e308, 1e308 - 1e304
    assert sqlite_pass_hat_k(n_h, c_h, 10_001) == pytest.approx(
        math.exp(10_001 * math.log1p(-(int(n_h) - int(c_h)) / int(n_h))),
        rel=1e-12,
        abs=0,
    )
    assert (
        sqlite_pass_at_k(1e308, 1e307, 10_001) == 1.0
        and sqlite_pass_hat_k(1e308, 1e307, 10_001) == 0.0
    )
    assert _log_comb_ratio(30_000, 15_001, 15_000) == pytest.approx(
        math.log(15_001) - math.log(math.comb(30_000, 15_000)), rel=1e-12, abs=0
    )
    assert (
        _log_comb_ratio(10**300, 1, 1) < 0.0 and _log_comb_ratio(10, 1, 2) == -math.inf
    )
    bad = (
        (None, 2, 1),
        (10.5, 2, 2),
        (True, 1, 1),
        (10, float("inf"), 1),
        (10, 2, 0),
        (5, 2, 8),
        (5, 6, 2),
        (5, -1, 2),
    )
    assert all(
        fn(*args) is None
        for fn in (sqlite_pass_at_k, sqlite_pass_hat_k)
        for args in bad
    )
