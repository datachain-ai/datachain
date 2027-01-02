"""Unit and SQL compiler tests for evals.pass_at_k and evals.pass_hat_k."""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql
from sqlalchemy.engine.default import DefaultDialect
from sqlalchemy.exc import CompileError

from datachain import C, evals, func
from datachain.evals.metrics import _PassAtK, _PassHatK
from datachain.hash_utils import hash_column_elements
from datachain.lib.signal_schema import SignalSchema
from datachain.sql import select
from datachain.sql.duckdb import duckdb_dialect
from datachain.sql.duckdb import setup as duckdb_setup


def _clickhouse_dialect():
    try:
        from clickhouse_sqlalchemy.drivers.base import ClickHouseDialect
    except ImportError:
        return type(
            "_ClickHouseTestDialect", (DefaultDialect,), {"name": "clickhouse"}
        )()
    return ClickHouseDialect()


_CH_DIALECT = _clickhouse_dialect()
_SCHEMA = SignalSchema(
    {
        "score": float,
        "n": int,
        "c": int,
        "flag": bool,
    }
)


def _ch(expr, *, literal_binds: bool = False) -> str:
    kw = {"literal_binds": True} if literal_binds else {}
    return str(select(expr).compile(dialect=_CH_DIALECT, compile_kwargs=kw))


def _duckdb(expr, *, literal_binds: bool = False) -> str:
    duckdb_setup()
    kw = {"literal_binds": True} if literal_binds else {}
    return str(select(expr).compile(dialect=duckdb_dialect, compile_kwargs=kw))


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
        "lgamma": math.lgamma,
        "exp": math.exp,
        **env,
    }
    return eval(py, {"__builtins__": {}}, ns)  # noqa: S307


def test_compile_pass_k():
    for fn, sql_fn, extra in (
        (evals.pass_at_k, _PassAtK, "1.0 - exp("),
        (evals.pass_hat_k, _PassHatK, "c < 8, 0.0"),
    ):
        col8 = fn("n", "c", 8).get_column(_SCHEMA, label="p8")
        ch8 = _ch(col8)
        ddb8 = _duckdb(col8, literal_binds=True)
        assert col8.type.dc_nullable is True and "lgamma(" in ch8 and extra in ch8
        assert "floor(toFloat64(ifNull(n, 0))) != toFloat64(ifNull(n, 0))" in ch8
        assert "lgamma(" in ddb8 and "AS p8" in ddb8
        ch1 = _ch(fn("n", "c", 1).get_column(_SCHEMA, label="p1"))
        assert "lgamma(" not in ch1 and "toFloat64(ifNull(c, 0)) / greatest(1.0" in ch1
        ch0 = _ch(fn("n", "c", 0).get_column(_SCHEMA, label="p0"))
        assert "0 < 1" in ch0 and "CAST(NULL AS Nullable(Float64))" in ch0

        # SQL stays O(1) regardless of k (no unrolling blow-up).
        ch64 = _ch(
            fn(
                func.count(),
                func.sum(func.ifelse(C("score") >= 1.0, 1, 0)),
                64,
            ).get_column(_SCHEMA, label="p64"),
            literal_binds=True,
        )
        ch1000 = _ch(
            fn(
                func.count(),
                func.sum(func.ifelse(C("score") >= 1.0, 1, 0)),
                1000,
            ).get_column(_SCHEMA, label="p1000"),
            literal_binds=True,
        )
        assert len(ch64) < 2500 and len(ch1000) < 2500

        for arg in (True, "flag"):
            cb = fn(arg, "c" if arg == "flag" else 1, 1).get_column(_SCHEMA, label="pb")
            assert "isNull(NULL)" in _ch(cb)
            assert "NULL" in _duckdb(cb, literal_binds=True)

        # func.sum() on a bool column or bool expression coerces to 0/1 integer sum
        # on both DuckDB and ClickHouse.
        for bool_sum in (func.sum("flag"), func.sum(C("score") >= 1.0)):
            cs = fn(func.count(), bool_sum, 2).get_column(_SCHEMA, label="pbs")
            ch_s = _ch(cs, literal_binds=True)
            ddb_s = _duckdb(cs, literal_binds=True)
            assert "isNull(NULL)" not in ch_s and "CASE WHEN" in ch_s
            assert "CASE WHEN" in ddb_s

        w = func.window(partition_by="n")
        cw = fn(func.count().over(w), func.sum("flag").over(w), 2).get_column(
            _SCHEMA, label="pbw"
        )
        kw = {"literal_binds": True}
        ch_w = str(cw.compile(dialect=_CH_DIALECT, compile_kwargs=kw))
        ddb_w = str(cw.compile(dialect=duckdb_dialect, compile_kwargs=kw))
        assert "isNull(NULL)" not in ch_w and "CASE WHEN" in ch_w and "OVER" in ch_w
        assert "CASE WHEN" in ddb_w and "OVER" in ddb_w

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
        ddb_inl = _duckdb(inl, literal_binds=True)
        assert (
            "count(*)" in ch_inl
            and "sum(CASE WHEN (score >= 1.0) THEN 1 ELSE 0 END)" in ch_inl
            and "lgamma(" in ch_inl
        )
        assert (
            "count(*)" in ddb_inl
            and "sum(CASE WHEN ((score >= 1.0 AND NOT isnan(score)))" in ddb_inl
            and "THEN 1 ELSE 0 END)" in ddb_inl
            and "lgamma(" in ddb_inl
        )


def test_clickhouse_pass_k_numerical_and_raw_int_validation():
    ch_k100 = _ch(evals.pass_hat_k("n", "c", 100).get_column(_SCHEMA))
    assert "lgamma(" in ch_k100 and "exp(" in ch_k100
    n_c, c_c, k_c = sa.column("n"), sa.column("c"), sa.column("k")

    # Verify compiled ClickHouse lgamma formula against exact math.comb across
    # n=1..1000, c=0..n, k=1..n to < 1e-9 (both const k and dynamic k).
    dyn_at_sql = _ch(_PassAtK(n_c, c_c, k_c), literal_binds=True)
    dyn_hat_sql = _ch(_PassHatK(n_c, c_c, k_c), literal_binds=True)

    for n in (1, 2, 5, 10, 25, 64, 100, 250, 500, 1000):
        ks = sorted({k for k in (1, 2, 5, 10, 64, n // 2, n - 1, n) if 1 <= k <= n})
        for k in ks:
            denom = math.comb(n, k)
            cs = sorted(
                {
                    c
                    for c in (
                        0,
                        1,
                        2,
                        k - 1,
                        k,
                        k + 1,
                        n // 2,
                        n - k,
                        n - k + 1,
                        n - 1,
                        n,
                    )
                    if 0 <= c <= n
                }
            )
            const_at_sql = _ch(_PassAtK(n_c, c_c, k), literal_binds=True)
            const_hat_sql = _ch(_PassHatK(n_c, c_c, k), literal_binds=True)
            for c in cs:
                exact_at = float(1 - Fraction(math.comb(n - c, k), denom))
                exact_hat = float(Fraction(math.comb(c, k), denom))
                for sql, env, expected in (
                    (const_at_sql, {"n": n, "c": c}, exact_at),
                    (dyn_at_sql, {"n": n, "c": c, "k": k}, exact_at),
                    (const_hat_sql, {"n": n, "c": c}, exact_hat),
                    (dyn_hat_sql, {"n": n, "c": c, "k": k}, exact_hat),
                ):
                    got = _eval_ch_sql(sql, env)
                    assert got is not None
                    assert 0.0 <= got <= 1.0
                    assert abs(got - expected) < 1e-9, (n, c, k, got, expected)

    # Pinned large-realistic-n accuracy envelope for the 4-term lgamma formula.
    expected_large = float(
        1 - Fraction(math.comb(1_000_000 - 1, 2), math.comb(1_000_000, 2))
    )
    got_large = _eval_ch_sql(
        _ch(_PassAtK(n_c, c_c, 2), literal_binds=True), {"n": 1_000_000, "c": 1}
    )
    assert got_large is not None and abs(got_large - expected_large) < 1e-8

    # Boundary & invalid inputs (const and dynamic k).
    boundary = [
        (5, 2, 0, None, None),
        (5, 2, -1, None, None),
        (5, 2, 6, None, None),
        (5, -1, 2, None, None),
        (5, 6, 2, None, None),
        (5.5, 2, 2, None, None),
        (5, 2.5, 2, None, None),
        (float("inf"), 2, 2, None, None),
        (float("nan"), 2, 2, None, None),
        (10, 0, 2, 0.0, 0.0),
        (10, 10, 2, 1.0, 1.0),
        (2**53, 2**53 + 1, 1, None, None),
        (2**53 + 1, 2**53, 2**53 + 1, 1.0, 0.0),
    ]
    for n, c, k, exp_at, exp_hat in boundary:
        for fn, exp in ((_PassAtK, exp_at), (_PassHatK, exp_hat)):
            for dyn in (False, True):
                got = _eval_ch_sql(
                    _ch(fn(n_c, c_c, k_c if dyn else k), literal_binds=True),
                    {"n": n, "c": c, **({"k": k} if dyn else {})},
                )
                assert got == exp

    assert (
        _eval_ch_sql(
            _ch(_PassAtK(n_c, c_c, 2), literal_binds=True),
            {"n": 2**53 + 2, "c": 2**53 + 1},
        )
        == 1.0
    )
    assert (
        _eval_ch_sql(
            _ch(_PassHatK(n_c, c_c, k_c)),
            {"n": 2**53, "c": 2**53, "k": 2**53 + 1},
        )
        is None
    )


def test_pass_k_dialect_errors_and_query_hashes():
    n, c = sa.column("n"), sa.column("c")
    pg = postgresql.dialect()
    for sql_fn, ident in (
        (_PassAtK, "evals.pass_at_k"),
        (_PassHatK, "evals.pass_hat_k"),
    ):
        with pytest.raises(NotImplementedError, match=ident):
            sa.select(sql_fn(n, c, 8)).compile(dialect=pg)

    duckdb_setup()
    for expr in (_PassAtK(n, c), _PassHatK(n, c)):
        with pytest.raises(CompileError, match="exactly 3 arguments"):
            sa.select(expr).compile(dialect=_CH_DIALECT)
        with pytest.raises(CompileError, match="exactly 3 arguments"):
            sa.select(expr).compile(dialect=duckdb_dialect)

    for fn_cls, expr in (
        (_PassAtK, _PassAtK(n, c, 1)),
        (_PassHatK, _PassHatK(n, c, 1)),
    ):
        assert fn_cls.inherit_cache is False
        assert expr._generate_cache_key() is None

    p1 = evals.pass_at_k("n", "c", 1).get_column(_SCHEMA, label="p")
    p8 = evals.pass_at_k("n", "c", 8).get_column(_SCHEMA, label="p")
    ph1 = evals.pass_hat_k("n", "c", 1).get_column(_SCHEMA, label="p")
    ph8 = evals.pass_hat_k("n", "c", 8).get_column(_SCHEMA, label="p")
    assert len({hash_column_elements([x]) for x in (p1, p8, ph1, ph8)}) == 4


def test_pass_k_works_when_session_opens_before_evals_import(tmp_path):
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    code = (
        "import sys, datachain as dc; "
        "import datachain.evals.metrics; "
        "assert 'numpy' not in sys.modules; "
        "s = dc.Session.get(in_memory=True); "
        "ds = dc.read_values(task=['t1', 't1'], passed=[1, 0], session=s); "
        "assert 'datachain.evals.comparison' not in sys.modules; "
        "res = ds.group_by("
        "p=dc.evals.pass_at_k(dc.func.count(), dc.func.sum('passed'), 1), "
        "partition_by='task').to_list('task', 'p'); "
        "assert res == [('t1', 0.5)]"
    )
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": src_dir},
    )
    assert proc.returncode == 0, proc.stderr


def test_duckdb_pass_k_numerical_stability_and_validation():
    import duckdb

    duckdb_setup()
    conn = duckdb.connect(":memory:")
    n_c, c_c, k_c = sa.column("n"), sa.column("c"), sa.column("k")

    def _eval_ddb(sql_fn, n_val, c_val, k_val, *, dynamic_k: bool = False):
        if dynamic_k:
            expr = sql_fn(sa.literal(n_val), sa.literal(c_val), sa.literal(k_val))
        else:
            expr = sql_fn(sa.literal(n_val), sa.literal(c_val), k_val)
        compiled = select(expr).compile(dialect=duckdb_dialect)
        params = [compiled.params[p] for p in (compiled.positiontup or ())]
        return conn.execute(str(compiled), params).fetchone()[0]

    # Verify compiled DuckDB lgamma formula matches exact math.comb (ClickHouse parity).
    for n_val in (1, 2, 5, 10, 25, 64, 100, 500, 1000):
        for k_val in sorted(
            {k for k in (1, 2, 5, 10, 64, n_val // 2, n_val) if 1 <= k <= n_val}
        ):
            denom = math.comb(n_val, k_val)
            for c_val in sorted(
                {
                    c
                    for c in (0, 1, k_val - 1, k_val, n_val // 2, n_val)
                    if 0 <= c <= n_val
                }
            ):
                ex_at = float(1 - Fraction(math.comb(n_val - c_val, k_val), denom))
                ex_hat = float(Fraction(math.comb(c_val, k_val), denom))
                for fn, exp in ((_PassAtK, ex_at), (_PassHatK, ex_hat)):
                    for dyn in (False, True):
                        got = _eval_ddb(fn, n_val, c_val, k_val, dynamic_k=dyn)
                        assert got is not None and 0.0 <= got <= 1.0
                        assert abs(got - exp) < 1e-9, (n_val, c_val, k_val, got, exp)

    expected_large = float(
        1 - Fraction(math.comb(1_000_000 - 1, 2), math.comb(1_000_000, 2))
    )
    for dyn in (False, True):
        got_large = _eval_ddb(_PassAtK, 1_000_000, 1, 2, dynamic_k=dyn)
        assert got_large is not None and abs(got_large - expected_large) < 1e-8
    assert _eval_ddb(_PassAtK, 10.0, 2.0, 2) == pytest.approx(
        _eval_ddb(_PassAtK, 10, 2, 2)
    )

    # Invalid & boundary inputs across both constant and dynamic k.
    bad = (
        (None, 2, 1),
        (10.5, 2, 2),
        (10, float("inf"), 1),
        (10, float("nan"), 1),
        (10, 2, 0),
        (5, 2, 8),
        (5, 6, 2),
        (5, -1, 2),
        (2**53, 2**53 + 1, 1),
    )
    for n_val, c_val, k_val in bad:
        for fn in (_PassAtK, _PassHatK):
            for dyn in (False, True):
                assert _eval_ddb(fn, n_val, c_val, k_val, dynamic_k=dyn) is None

    assert _eval_ddb(_PassAtK, 2**53 + 2, 2**53 + 1, 2) == 1.0
    assert _eval_ddb(_PassHatK, 2**53 + 1, 2**53, 2**53 + 1) == 0.0
    # Verify compiled SQL stays compact and references column args cleanly.
    dyn_sql = _duckdb(_PassAtK(n_c, c_c, k_c))
    assert "n" in dyn_sql and "c" in dyn_sql and "k" in dyn_sql
    conn.close()
