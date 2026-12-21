import math
import re
from collections.abc import Mapping

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import CompileError

from datachain import C, func
from datachain.hash_utils import hash_column_elements
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.utils import DataChainParamsError
from datachain.sql import select
from datachain.sql.duckdb import duckdb_dialect
from datachain.sql.duckdb import setup as duckdb_setup
from datachain.sql.functions import aggregate as sql_agg
from datachain.sql.types import JSON, Array, Binary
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
        "mixed": list[int | str],
        "dicts": list[dict],
        "blobs": list[bytes],
        "opt_blobs": list[bytes | None],
    }
)


def _ch(expr, *, literal_binds: bool = False) -> str:
    kw = {"literal_binds": True} if literal_binds else {}
    return str(select(expr).compile(dialect=_CH_DIALECT, compile_kwargs=kw))


def _duckdb(expr, *, literal_binds: bool = False) -> str:
    duckdb_setup()
    kw = {"literal_binds": True} if literal_binds else {}
    return str(select(expr).compile(dialect=duckdb_dialect, compile_kwargs=kw))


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
    assert "count(DISTINCT opt_col) AS u" in _duckdb(u)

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
    samp_ddb = _duckdb(samp)
    pop_ddb = _duckdb(pop)
    assert "stddev_samp(" in samp_ddb and "list(" not in samp_ddb
    assert "stddev_pop(" in pop_ddb and "list(" not in pop_ddb


def test_duckdb_compile_and_dialect_errors():
    assert "arg_max(" in _duckdb(
        func.arg_max("val", "ord").get_column(_SCHEMA, label="b")
    )
    assert "arg_min(" in _duckdb(
        func.arg_min("val", "ord", tie_break="tie").get_column(_SCHEMA, label="w")
    )

    a, b = sa.column("a"), sa.column("b")
    for fn, args, eid in (
        (sql_agg.arg_max, (a, b), "aggregate.arg_max"),
        (sql_agg.arg_min, (a, b), "aggregate.arg_min"),
        (sql_agg.stddev_samp, (a,), "aggregate.stddev_samp"),
        (sql_agg.stddev_pop, (a,), "aggregate.stddev_pop"),
    ):
        with pytest.raises(NotImplementedError, match=re.escape(eid)):
            fn(*args).compile(dialect=postgresql.dialect())

    for expr, msg in (
        (sql_agg.arg_max(a), "2 or 3 arguments"),
        (sql_agg.stddev_samp(a, b), "exactly 1 argument"),
        (sql_agg.lag(), "1 to 3 arguments"),
    ):
        with pytest.raises(CompileError, match=msg):
            _ch(expr)


def test_sql_cache_disabled_and_query_hashes():
    for cls, expr in (
        (sql_agg.lag, sql_agg.lag(sa.column("a"), 1)),
        (sql_agg.lead, sql_agg.lead(sa.column("a"), 1)),
    ):
        assert (
            cls.inherit_cache is False and sa.select(expr)._generate_cache_key() is None
        )
    sd1 = func.stddev("score").get_column(_SCHEMA, label="sd")
    sd2 = func.stddev("score", pop=True).get_column(_SCHEMA, label="sd")
    assert len({hash_column_elements([x]) for x in (sd1, sd2)}) == 2


def test_clickhouse_over_array_empty_frame_dict_default_and_sa20_tuple_frames():
    wp = func.window(partition_by="val", order_by="tie", rows=(-2, -1))
    arr_sql = str(
        func.first("tags")
        .over(wp)
        .get_column(_SCHEMA, label="ft")
        .compile(dialect=_CH_DIALECT)
    )
    assert "CASE WHEN" in arr_sql.upper() and "ELSE [] END" in arr_sql
    w = func.window(partition_by="val", order_by="tie")
    dct_sql = str(
        func.lag("meta", 1, {"x": 0})
        .over(w)
        .get_column(_SCHEMA, label="pm")
        .compile(dialect=_CH_DIALECT, compile_kwargs={"literal_binds": True})
    )
    assert "lagInFrame(meta, 1, '{\"x\":0}')" in dct_sql
    # SQLAlchemy 2.0 tuple-based frame representation compatibility.
    assert sql_agg._frame_can_be_empty((None, -1)) is True
    assert sql_agg._frame_can_be_empty((1, None)) is True
    assert sql_agg._frame_can_be_empty((-2, 0)) is False
    assert sql_agg._frame_can_be_empty(None) is False


def test_clickhouse_lag_lead_offset0_and_collection_defaults():
    w = func.window(partition_by="val", order_by="tie")

    def ch_win(expr, lbl="out", *, lit=False):
        kw = {"literal_binds": True} if lit else {}
        col = expr.get_column(_SCHEMA, label=lbl)
        return col, str(col.compile(dialect=_CH_DIALECT, compile_kwargs=kw))

    z_col, z_sql = ch_win(func.lag("tie", 0, C("opt_col")).over(w), "z")
    zn_col, zn_sql = ch_win(
        func.lead("tie", 0, sa.cast(sa.null(), sa.Integer)).over(w), "zn"
    )
    assert z_col.type.dc_nullable is False and "lagInFrame(tie, 0) OVER" in z_sql
    assert zn_col.type.dc_nullable is False and "leadInFrame(tie, 0) OVER" in zn_sql

    _, mixed_sql = ch_win(func.lag("mixed", 1, ["hi", 4]).over(w), "m", lit=True)
    assert "lagInFrame(mixed, 1, '[\"hi\",4]')" in mixed_sql

    _, utf8_dict_sql = ch_win(func.lag("meta", 1, {"s": "café"}).over(w), "d", lit=True)
    assert 'lagInFrame(meta, 1, \'{"s":"café"}\')' in utf8_dict_sql

    _, dicts_sql = ch_win(
        func.lag("dicts", 1, [{"k": 1}, {"s": "café"}]).over(w), "ds", lit=True
    )
    assert 'lagInFrame(dicts, 1, [\'{"k":1}\', \'{"s":"café"}\'])' in dicts_sql

    _, blobs_sql = ch_win(
        func.lag("blobs", 1, [b"a", b"\x00\xff"]).over(w), "bs", lit=True
    )
    assert "lagInFrame(blobs, 1, [unhex('61'), unhex('00ff')])" in blobs_sql

    _, empty_blobs_sql = ch_win(func.lag("blobs", 1, []).over(w), "eb", lit=True)
    assert "lagInFrame(blobs, 1, [])" in empty_blobs_sql

    _, opt_blobs_sql = ch_win(
        func.lag("opt_blobs", 1, [b"a", None]).over(w), "ob", lit=True
    )
    assert "lagInFrame(opt_blobs, 1, [unhex('61'), NULL])" in opt_blobs_sql

    for col_name, bp_val, bp_type in (
        ("meta", {"k": 1}, JSON()),
        ("blobs", [b"a"], Array(Binary())),
        ("dicts", [{"k": 1}], Array(JSON())),
    ):
        compiled_bp = (
            func.lag(col_name, 1, sa.bindparam("boundary", value=bp_val, type_=bp_type))
            .over(w)
            .get_column(_SCHEMA)
            .compile(dialect=_CH_DIALECT)
        )
        assert compiled_bp.params["boundary"] == bp_val and any(
            tok in str(compiled_bp) for tok in (":boundary", "%(boundary)s")
        )

    compiled_off = (
        sql_agg.lag(sa.column("val"), sa.bindparam("off", value=1))
        .over()
        .compile(dialect=_CH_DIALECT)
    )
    assert compiled_off.params["off"] == 1 and any(
        tok in str(compiled_off) for tok in (":off", "%(off)s")
    )

    mapping_schema = SignalSchema({"id": int, "m": Mapping[str, int]})  # type: ignore[dict-item]
    with pytest.raises(DataChainParamsError, match="scalar"):
        func.arg_max("id", "m").get_column(mapping_schema)


def test_duckdb_stddev_streaming_and_extreme_scales():
    import duckdb

    duckdb_setup()
    conn = duckdb.connect(":memory:")
    conn.execute("SET memory_limit='64MB'; SET threads=1; SET temp_directory='';")
    tbl = sa.table("vals", sa.column("x", sa.Float))
    int_tbl = sa.table("ivals", sa.column("x", sa.BigInteger))

    def _run_float(rows, *, pop=True):
        conn.execute("CREATE OR REPLACE TEMP TABLE vals (x DOUBLE)")
        conn.executemany("INSERT INTO vals VALUES (?)", [(r,) for r in rows])
        fn = sql_agg.stddev_pop if pop else sql_agg.stddev_samp
        sql = str(select(fn(tbl.c.x)).select_from(tbl).compile(dialect=duckdb_dialect))
        assert "list(" not in sql.lower()
        return conn.execute(sql).fetchone()[0]

    def _run_int(rows, *, pop=True):
        conn.execute("CREATE OR REPLACE TEMP TABLE ivals (x BIGINT)")
        conn.executemany("INSERT INTO ivals VALUES (?)", [(r,) for r in rows])
        fn = sql_agg.stddev_pop if pop else sql_agg.stddev_samp
        sql = str(
            select(fn(int_tbl.c.x)).select_from(int_tbl).compile(dialect=duckdb_dialect)
        )
        assert "list(" not in sql.lower()
        return conn.execute(sql).fetchone()[0]

    nan, inf = float("nan"), float("inf")
    assert _run_float([None, nan, 1.0], pop=False) is None
    assert _run_float([1.0, 2.0, nan], pop=True) is None
    assert _run_float([1.5e308, -1.5e308], pop=False) == inf

    # Integer inputs, large offsets, and extreme float scales stream in O(1) memory.
    assert _run_int([10**9, 10**9 + 1], pop=True) == pytest.approx(0.5)
    assert _run_int([10**9, 10**9 + 1], pop=False) == pytest.approx(math.sqrt(0.5))
    assert _run_float([1e12 + 1.0, 1e12 + 2.0, 1e12 + 3.0, 1e12 + 4.0], pop=True) == (
        pytest.approx(math.sqrt(5.0 / 4.0))
    )
    assert _run_float([-1e-200, 1e-200], pop=True) == pytest.approx(1e-200, abs=0)
    assert _run_float([0.0, 1e-200], pop=True) == pytest.approx(5e-201, abs=0)
    assert _run_float([1e-200, 0.0], pop=True) == pytest.approx(5e-201, abs=0)

    big_seq = [1e150, -1e150, 1e151]
    assert _run_float(big_seq, pop=True) == pytest.approx(
        _run_float(list(reversed(big_seq)), pop=True)
    )
    cross_big = [0.0, 1e150, -1e150] * 100 + [1.01e150]
    assert _run_float(cross_big, pop=True) == pytest.approx(8.172084e149, rel=1e-4)

    small_seq = [0.0, 9.9e-151, -9.9e-151, 9.9e-151, -9.9e-151, 1e-150]
    small_scaled = [x * 1e150 for x in small_seq]
    small_mean = sum(small_scaled) / len(small_scaled)
    small_exp = (
        math.sqrt(sum((x - small_mean) ** 2 for x in small_scaled) / len(small_scaled))
        * 1e-150
    )
    assert _run_float(small_seq, pop=True) == pytest.approx(small_exp, rel=1e-4, abs=0)
    assert _run_float(small_seq, pop=True) == pytest.approx(
        _run_float(list(reversed(small_seq)), pop=True), rel=1e-4, abs=0
    )

    # Large group streams cleanly under tight memory_limit without OOM.
    big_tbl = sa.table("big_vals", sa.column("x", sa.Float))
    conn.execute(
        "CREATE OR REPLACE TEMP VIEW big_vals AS "
        "SELECT CAST(i AS DOUBLE) AS x FROM range(3000000) t(i)"
    )
    big_sql = str(
        select(sql_agg.stddev_samp(big_tbl.c.x))
        .select_from(big_tbl)
        .compile(dialect=duckdb_dialect)
    )
    assert "list(" not in big_sql.lower()
    assert conn.execute(big_sql).fetchone()[0] == pytest.approx(
        math.sqrt((3_000_000**2 - 1) / 12.0), rel=1e-6
    )
    conn.close()
