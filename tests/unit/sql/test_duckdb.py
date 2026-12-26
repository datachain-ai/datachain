import math
from datetime import UTC, datetime

import duckdb
import pytest
import sqlalchemy as sa

from datachain.evals.metrics import _PassAtK, _PassHatK
from datachain.func.conditional import _BinaryLiteral, _NanToNull
from datachain.lib.listing import _PatternMatch
from datachain.query.group_runs import _datetime_diff_seconds
from datachain.query.pair_by import _IsFinite
from datachain.sql.duckdb import (
    DuckDBDBDefaults,
    DuckDBTypeConverter,
    DuckDBTypeDefaults,
    duckdb_dialect,
    setup,
)
from datachain.sql.functions import (
    aggregate,
    array,
    conditional,
    conversion,
    numeric,
    random,
    string,
)
from datachain.sql.functions import json as sql_json
from datachain.sql.functions import path as sql_path
from datachain.sql.selectable import Values
from datachain.sql.types import (
    JSON,
    Array,
    Binary,
    Boolean,
    DateTime,
    Float,
    Float32,
    Float64,
    Int,
    Int32,
    Int64,
    String,
    UInt32,
    UInt64,
)
from tests.utils import skip_if_not_sqlite

pytestmark = skip_if_not_sqlite

setup()


@pytest.fixture
def dconn():
    conn = duckdb.connect(":memory:")
    conn.execute("SET TimeZone = 'UTC'")
    yield conn
    conn.close()


def _exec_expr(conn: duckdb.DuckDBPyConnection, expr, from_clause=None):
    stmt = sa.select(expr)
    if from_clause is not None:
        stmt = stmt.select_from(from_clause)
    compiled = stmt.compile(
        dialect=duckdb_dialect, compile_kwargs={"render_postcompile": True}
    )
    if compiled.params and compiled.positiontup:
        values = [compiled.params[k] for k in compiled.positiontup]
        return conn.execute(compiled.string, values).fetchall()
    return conn.execute(compiled.string).fetchall()


def test_dialect_metadata_and_types():
    assert duckdb_dialect.name == "duckdb"
    assert isinstance(DuckDBTypeConverter(), DuckDBTypeConverter)
    assert isinstance(DuckDBTypeDefaults(), DuckDBTypeDefaults)
    assert isinstance(DuckDBDBDefaults(), DuckDBDBDefaults)

    expected = {
        String(): "VARCHAR",
        Boolean(): "BOOLEAN",
        Int(): "BIGINT",
        Int32(): "INTEGER",
        UInt32(): "UINTEGER",
        Int64(): "BIGINT",
        UInt64(): "UBIGINT",
        Float(): "DOUBLE PRECISION",
        Float32(): "REAL",
        Float64(): "DOUBLE PRECISION",
        DateTime(): "TIMESTAMPTZ",
        Binary(): "BLOB",
        JSON(): "VARCHAR",
        Array(Float64()): "DOUBLE PRECISION[]",
        Array(Array(String())): "VARCHAR[][]",
        Array(UInt64()): "UBIGINT[]",
    }
    for sql_type, expected_ddl in expected.items():
        assert sql_type.compile(dialect=duckdb_dialect) == expected_ddl


def test_db_defaults_execute_cleanly(dconn):
    defaults = DuckDBDBDefaults()
    for kind in (
        "string",
        "boolean",
        "int",
        "float",
        "array",
        "json",
        "datetime",
        "binary",
    ):
        expr = getattr(defaults, kind)()
        row = dconn.execute(f"SELECT {expr.text}").fetchone()
        assert row is not None
        if kind == "float":
            assert math.isnan(row[0])
        elif kind == "array":
            assert row[0] == []
        elif kind == "binary":
            assert row[0] == b""
        elif kind == "datetime":
            assert row[0] == datetime(1970, 1, 1, 0, 0, 0, tzinfo=UTC)


def test_silent_traps_nan_divide_random_and_utc(dconn):
    # NaN != NaN trap: _NanToNull must use isnan()
    rows = _exec_expr(
        dconn,
        _NanToNull(sa.literal_column("CAST('nan' AS DOUBLE)")),
    )
    assert rows == [(None,)]
    assert _exec_expr(dconn, _NanToNull(sa.literal(3.5))) == [(3.5,)]
    assert _exec_expr(dconn, _IsFinite(sa.literal_column("CAST('nan' AS DOUBLE)"))) == [
        (False,)
    ]
    assert _exec_expr(dconn, _IsFinite(sa.literal_column("CAST('inf' AS DOUBLE)"))) == [
        (False,)
    ]
    assert _exec_expr(dconn, _IsFinite(sa.literal(1.25))) == [(True,)]

    # True floating-point division trap: divide(5, 2) must be 2.5, not 2
    assert _exec_expr(dconn, sa.func.divide(sa.literal(5), sa.literal(2))) == [(2.5,)]

    # Integer sys__rand trap: random() returns [0, 1) float, must compile to 62-bit int
    # with uniform low bits (both even and odd values across samples)
    dconn.execute("CREATE TABLE r (i BIGINT)")
    dconn.execute("INSERT INTO r SELECT range FROM range(200)")
    r_tbl = sa.table("r", sa.column("i"))
    rand_vals = [row[0] for row in _exec_expr(dconn, random.rand(), r_tbl)]
    assert all(isinstance(v, int) and 0 <= v < (1 << 63) for v in rand_vals)
    assert any(v % 2 == 0 for v in rand_vals)
    assert any(v % 2 == 1 for v in rand_vals)

    # UTC timezone check
    dt = _exec_expr(
        dconn, sa.cast(sa.literal("2024-06-15T12:30:45+02:00"), DateTime())
    )[0][0]
    assert dt == datetime(2024, 6, 15, 10, 30, 45, tzinfo=UTC)


def test_path_functions(dconn):
    cases = [
        ("a/b/c.tar.gz", "a/b", "c.tar.gz", "c.tar", "gz"),
        ("d//e.txt", "d/", "e.txt", "e", "txt"),
        ("/a", "", "a", "a", ""),
        ("a/", "a", "", "", ""),
        ("foo...", "", "foo...", "foo", ""),
        (".bashrc", "", ".bashrc", "", "bashrc"),
        ("plain", "", "plain", "plain", ""),
        ("", "", "", "", ""),
    ]
    for p, exp_parent, exp_name, exp_stem, exp_ext in cases:
        lit = sa.literal(p)
        assert _exec_expr(dconn, sql_path.parent(lit)) == [(exp_parent,)]
        assert _exec_expr(dconn, sql_path.name(lit)) == [(exp_name,)]
        assert _exec_expr(dconn, sql_path.file_stem(lit)) == [(exp_stem,)]
        assert _exec_expr(dconn, sql_path.file_ext(lit)) == [(exp_ext,)]


def test_array_and_vector_functions(dconn):
    dconn.execute("CREATE TABLE a (i BIGINT[], f DOUBLE[], s VARCHAR[], o DOUBLE[])")
    dconn.execute(
        "INSERT INTO a VALUES "
        "([10, 20, 30, 40], [1.0, 0.0], ['a', 'b', 'c'], [0.0, 1.0]), "
        "([], [0.0, 0.0], [], [1.0, 0.0]), "
        "(NULL, [1.0, CAST('nan' AS DOUBLE)], NULL, [1.0, 0.0])"
    )
    a = sa.table(
        "a",
        sa.column("i", Array(Int64())),
        sa.column("f", Array(Float64())),
        sa.column("s", Array(String())),
        sa.column("o", Array(Float64())),
    )

    assert _exec_expr(dconn, array.length(a.c.i), a) == [(4,), (0,), (None,)]
    assert _exec_expr(dconn, array.get_element(a.c.i, 0), a) == [
        (10,),
        (None,),
        (None,),
    ]
    assert _exec_expr(dconn, array.get_element(a.c.i, -1), a) == [
        (40,),
        (None,),
        (None,),
    ]
    assert _exec_expr(dconn, array.get_element(a.c.i, 10), a) == [
        (None,),
        (None,),
        (None,),
    ]
    assert _exec_expr(dconn, array.slice(a.c.i, 1, 2), a) == [
        ([20, 30],),
        ([],),
        (None,),
    ]
    assert _exec_expr(dconn, array.slice(a.c.i, -2), a) == [
        ([30, 40],),
        ([],),
        (None,),
    ]
    assert _exec_expr(dconn, array.join(a.c.s, "-"), a) == [
        ("a-b-c",),
        ("",),
        (None,),
    ]
    assert _exec_expr(dconn, array.contains(a.c.i, 20, False), a) == [
        (True,),
        (False,),
        (None,),
    ]
    # NaN != NaN in array.contains
    assert _exec_expr(dconn, array.contains(a.c.f, float("nan"), False), a) == [
        (False,),
        (False,),
        (False,),
    ]
    # Cosine & Euclidean distance (with zero-vector & NaN guards)
    cos = _exec_expr(dconn, array.cosine_distance(a.c.f, a.c.o), a)
    assert cos[0][0] == pytest.approx(1.0)
    assert cos[1][0] is None
    assert cos[2][0] is None

    euc = _exec_expr(dconn, array.euclidean_distance(a.c.f, a.c.o), a)
    assert euc[0][0] == pytest.approx(math.sqrt(2.0))
    assert euc[1][0] == pytest.approx(1.0)
    assert euc[2][0] is None


def test_string_numeric_hash_and_conditional_functions(dconn):
    assert _exec_expr(dconn, string.length(sa.literal("hello"))) == [(5,)]
    assert _exec_expr(dconn, string.split(sa.literal("a,b,c,d"), sa.literal(","))) == [
        (["a", "b", "c", "d"],)
    ]
    assert _exec_expr(
        dconn, string.split(sa.literal("a,b,c,d"), sa.literal(","), sa.literal(2))
    ) == [(["a", "b", "c,d"],)]
    assert _exec_expr(
        dconn,
        string.regexp_replace(sa.literal("a1b2c3"), sa.literal(r"\d"), sa.literal("X")),
    ) == [("aXbXcX",)]
    assert _exec_expr(
        dconn,
        string.replace(sa.literal("foo bar foo"), sa.literal("foo"), sa.literal("baz")),
    ) == [("baz bar baz",)]
    assert _exec_expr(
        dconn, string.byte_hamming_distance(sa.literal("abc"), sa.literal("axcd"))
    ) == [(2,)]
    assert _exec_expr(
        dconn, string.byte_hamming_distance(sa.literal(""), sa.literal("abc"))
    ) == [(3,)]

    assert _exec_expr(dconn, numeric.bit_and(sa.literal(6), sa.literal(3))) == [(2,)]
    assert _exec_expr(dconn, numeric.bit_or(sa.literal(4), sa.literal(1))) == [(5,)]
    assert _exec_expr(dconn, numeric.bit_xor(sa.literal(5), sa.literal(3))) == [(6,)]
    assert _exec_expr(dconn, numeric.bit_lshift(sa.literal(1), sa.literal(4))) == [
        (16,)
    ]
    assert _exec_expr(dconn, numeric.bit_rshift(sa.literal(16), sa.literal(2))) == [
        (4,)
    ]
    assert _exec_expr(
        dconn, numeric.bit_hamming_distance(sa.literal(5), sa.literal(3))
    ) == [(2,)]
    # Exact ClickHouse IntHash64 constant for 0
    assert _exec_expr(dconn, numeric.int_hash_64(sa.literal(0))) == [
        (4761183170873013810,)
    ]
    assert _exec_expr(dconn, string.string_hash(sa.literal("a"), sa.null())) == [
        (None,)
    ]
    # NULL-propagating greatest / least
    assert _exec_expr(dconn, conditional.greatest(sa.literal(1), sa.null())) == [
        (None,)
    ]
    assert _exec_expr(dconn, conditional.least(sa.literal(1), sa.null())) == [(None,)]
    assert _exec_expr(dconn, conditional.greatest(sa.literal(1), sa.literal(5))) == [
        (5,)
    ]
    assert _exec_expr(dconn, _BinaryLiteral(b"abc")) == [(b"abc",)]
    assert _exec_expr(
        dconn,
        _PatternMatch(sa.literal("foo/bar.txt"), sa.literal(r"^foo/.*\.txt$")),
    ) == [(True,)]


def test_aggregates_json_datetime_values_and_eval_metrics(dconn):
    dconn.execute("CREATE TABLE g (v VARCHAR, o DOUBLE, tb BIGINT, x BIGINT)")
    dconn.execute(
        "INSERT INTO g VALUES "
        "(NULL, 10.0, 1, 1), "
        "('a', 5.0, 2, 2), "
        "('b', CAST('nan' AS DOUBLE), 3, 3), "
        "('c', NULL, 4, 4)"
    )
    g = sa.table(
        "g",
        sa.column("v", String()),
        sa.column("o", Float64()),
        sa.column("tb", Int64()),
        sa.column("x", Int64()),
    )
    # arg_max must skip NaN and NULL order, and preserve NULL winner v
    assert _exec_expr(dconn, aggregate.arg_max(g.c.v, g.c.o), g) == [(None,)]
    assert _exec_expr(dconn, aggregate.arg_min(g.c.v, g.c.o), g) == [("a",)]
    assert _exec_expr(dconn, aggregate.xor_agg(g.c.x), g) == [(1 ^ 2 ^ 3 ^ 4,)]
    assert _exec_expr(dconn, aggregate.stddev_pop(g.c.o), g) == [(None,)]

    # JSON extract with empty key and strict types
    doc = sa.literal('{"": 7, "a": [10, "hi"], "flag": true}')
    assert _exec_expr(
        dconn, sql_json.json_extract(doc, sql_json.parse_path('$.""'), int)
    ) == [(7,)]
    assert _exec_expr(
        dconn, sql_json.json_extract(doc, sql_json.parse_path("$.a[1]"), str)
    ) == [("hi",)]
    assert _exec_expr(
        dconn, sql_json.json_extract(doc, sql_json.parse_path("$.flag"), int)
    ) == [(None,)]

    # Datetime diff & formatting
    t0 = sa.cast(sa.literal("2024-01-02 03:04:05+00"), DateTime())
    t1 = sa.cast(sa.literal("2024-01-02 03:04:06.500000+00"), DateTime())
    assert _exec_expr(dconn, _datetime_diff_seconds(t1, t0)) == [(1.5,)]
    assert _exec_expr(dconn, conversion.datetime_to_string(t0)) == [
        ("2024-01-02 03:04:05",)
    ]
    assert _exec_expr(dconn, conversion.datetime_to_string(t1)) == [
        ("2024-01-02 03:04:06.500000",)
    ]

    # Values selectable
    vals = Values([(1, "x"), (2, "y")], columns=["id", "name"], name="v")
    assert _exec_expr(dconn, sa.column("id"), vals) == [(1,), (2,)]

    # pass@k / pass^k
    assert _exec_expr(dconn, _PassAtK(sa.literal(5), sa.literal(2), sa.literal(2)))[0][
        0
    ] == pytest.approx(0.7)
    assert _exec_expr(dconn, _PassHatK(sa.literal(5), sa.literal(2), sa.literal(2)))[0][
        0
    ] == pytest.approx(0.1)
    assert _exec_expr(dconn, _PassAtK(sa.literal(5), sa.literal(2), sa.literal(0))) == [
        (None,)
    ]


def test_r1_sql_dialect_fixes(dconn):
    from datachain.data_storage.schema import DataTable

    # 1. IEEE NaN comparisons
    dconn.execute("CREATE TABLE nf (a DOUBLE, b DOUBLE)")
    dconn.execute(
        "INSERT INTO nf VALUES "
        "(0.1, 0.5), "
        "(CAST('nan' AS DOUBLE), 0.5), "
        "(CAST('nan' AS DOUBLE), NULL), "
        "(CAST('nan' AS DOUBLE), CAST('nan' AS DOUBLE)), "
        "(0.9, 0.5), "
        "(NULL, 0.5)"
    )
    nf = sa.table("nf", sa.column("a", Float64()), sa.column("b", Float64()))
    assert _exec_expr(dconn, nf.c.a > 0.5, nf) == [
        (False,),
        (False,),
        (False,),
        (False,),
        (True,),
        (None,),
    ]
    assert _exec_expr(dconn, nf.c.a >= 0.5, nf) == [
        (False,),
        (False,),
        (False,),
        (False,),
        (True,),
        (None,),
    ]
    assert _exec_expr(dconn, nf.c.a < 0.5, nf) == [
        (True,),
        (False,),
        (False,),
        (False,),
        (False,),
        (None,),
    ]
    assert _exec_expr(dconn, nf.c.a <= 0.5, nf) == [
        (True,),
        (False,),
        (False,),
        (False,),
        (False,),
        (None,),
    ]
    assert _exec_expr(dconn, nf.c.a == nf.c.b, nf) == [
        (False,),
        (False,),
        (False,),
        (False,),
        (False,),
        (None,),
    ]
    assert _exec_expr(dconn, nf.c.a != 0.5, nf) == [
        (True,),
        (True,),
        (True,),
        (True,),
        (True,),
        (None,),
    ]
    assert _exec_expr(dconn, nf.c.a != nf.c.b, nf) == [
        (True,),
        (True,),
        (None,),
        (True,),
        (True,),
        (None,),
    ]

    # 2. Full 63-bit random() range (exceeds 0.6 * MAX_RANDOM)
    dconn.execute("CREATE TABLE r63 AS SELECT range AS i FROM range(2000)")
    r63 = sa.table("r63", sa.column("i"))
    rand_vals = [row[0] for row in _exec_expr(dconn, random.rand(), r63)]
    assert all(0 <= v <= DataTable.MAX_RANDOM for v in rand_vals)
    assert max(rand_vals) > 0.6 * DataTable.MAX_RANDOM

    # 3. DuckDB reserved words quoted properly
    reserved_names = ["qualify", "pivot", "unpivot", "summarize", "describe", "show"]
    meta = sa.MetaData()
    rtbl = sa.Table(
        "res_words",
        meta,
        *(sa.Column(name, Int64()) for name in reserved_names),
    )
    ddl = str(sa.schema.CreateTable(rtbl).compile(dialect=duckdb_dialect))
    dconn.execute(ddl)
    dconn.execute("INSERT INTO res_words VALUES (1, 2, 3, 4, 5, 6)")
    stmt = sa.select(*(rtbl.c[name] for name in reserved_names))
    compiled = stmt.compile(dialect=duckdb_dialect)
    assert dconn.execute(compiled.string).fetchall() == [(1, 2, 3, 4, 5, 6)]

    # 4. Computed GROUP BY alias uses ordinal, not input column
    dconn.execute("CREATE TABLE gb (x VARCHAR)")
    dconn.execute("INSERT INTO gb VALUES ('a'), ('b'), ('cc')")
    gb = sa.table("gb", sa.column("x", String()))
    len_x = sa.func.length(gb.c.x)
    gb_stmt = (
        sa.select(len_x.label("x"), sa.func.count().label("n"))
        .select_from(gb)
        .group_by(len_x)
        .order_by(sa.literal_column("1"))
    )
    gb_compiled = gb_stmt.compile(dialect=duckdb_dialect)
    assert "GROUP BY 1" in gb_compiled.string
    assert dconn.execute(gb_compiled.string).fetchall() == [(1, 2), (2, 1)]

    # 5. json_extract object vs array validation
    arr_doc = sa.literal('{"arr": ["oops"], "obj": {"0": "ok"}}')
    assert _exec_expr(
        dconn, sql_json.json_extract(arr_doc, sql_json.parse_path('$.arr."0"'), str)
    ) == [(None,)]
    assert _exec_expr(
        dconn, sql_json.json_extract(arr_doc, sql_json.parse_path("$.arr[0]"), str)
    ) == [("oops",)]
    assert _exec_expr(
        dconn, sql_json.json_extract(arr_doc, sql_json.parse_path("$.obj[0]"), str)
    ) == [(None,)]
    assert _exec_expr(
        dconn, sql_json.json_extract(arr_doc, sql_json.parse_path('$.obj."0"'), str)
    ) == [("ok",)]

    # 6. Negated GLOB translation matches SQLite/Python semantics
    dconn.execute("CREATE TABLE gl (p VARCHAR)")
    dconn.execute("INSERT INTO gl VALUES ('a.jpg'), ('b.jpg'), ('c.png'), (NULL)")
    gl = sa.table("gl", sa.column("p", String()))
    assert _exec_expr(dconn, gl.c.p.op("GLOB", is_comparison=True)("[^a].jpg"), gl) == [
        (False,),
        (True,),
        (False,),
        (None,),
    ]
    assert _exec_expr(dconn, gl.c.p.op("GLOB", is_comparison=True)("[abc"), gl) == [
        (False,),
        (False,),
        (False,),
        (None,),
    ]

    # 7. stddev_pop / stddev_samp streaming on ints and extreme finite floats
    dconn.execute("CREATE TABLE sd_i (x BIGINT)")
    dconn.executemany("INSERT INTO sd_i VALUES (?)", [(10**9,), (10**9 + 1,)])
    sd_i = sa.table("sd_i", sa.column("x", Int64()))
    assert (
        "list("
        not in str(
            sa.select(aggregate.stddev_pop(sd_i.c.x)).compile(dialect=duckdb_dialect)
        ).lower()
    )
    assert _exec_expr(dconn, aggregate.stddev_pop(sd_i.c.x), sd_i)[0][
        0
    ] == pytest.approx(0.5)
    assert _exec_expr(dconn, aggregate.stddev_samp(sd_i.c.x), sd_i)[0][
        0
    ] == pytest.approx(math.sqrt(0.5))

    dconn.execute("CREATE TABLE sd_small (x DOUBLE)")
    dconn.execute("INSERT INTO sd_small VALUES (1e-200), (-1e-200)")
    sd_small = sa.table("sd_small", sa.column("x", Float64()))
    assert (
        "list("
        not in str(
            sa.select(aggregate.stddev_pop(sd_small.c.x)).compile(
                dialect=duckdb_dialect
            )
        ).lower()
    )
    assert _exec_expr(dconn, aggregate.stddev_pop(sd_small.c.x), sd_small)[0][
        0
    ] == pytest.approx(1e-200, abs=0)

    dconn.execute("CREATE TABLE sd_big (x DOUBLE)")
    dconn.execute("INSERT INTO sd_big VALUES (1e308), (-1e308)")
    sd_big = sa.table("sd_big", sa.column("x", Float64()))
    assert _exec_expr(dconn, aggregate.stddev_pop(sd_big.c.x), sd_big)[0][
        0
    ] == pytest.approx(1e308)

    # 8. cast(..., int) truncation for non-integer numeric expressions
    assert _exec_expr(dconn, sa.cast(sa.literal(7) / sa.literal(2), Int64())) == [(3,)]
    assert _exec_expr(dconn, sa.cast(sa.func.sqrt(10), Int64())) == [(3,)]
    assert _exec_expr(dconn, sa.cast(sa.literal("42"), Int64())) == [(42,)]
    assert _exec_expr(dconn, sa.cast(sa.literal(True), Int64())) == [(1,)]


def test_duckdb_binary_cast_encode_decode(dconn):
    """VARCHAR <-> BLOB casts use encode()/decode() (exact UTF-8, no escape parsing)."""
    dconn.execute("CREATE TABLE bs (s VARCHAR)")
    dconn.executemany("INSERT INTO bs VALUES (?)", [(r"\x41",), ("é",), (None,)])
    bs = sa.table("bs", sa.column("s", String()))
    as_blob = sa.cast(bs.c.s, Binary())
    assert "encode(" in str(sa.select(as_blob).compile(dialect=duckdb_dialect))
    assert _exec_expr(dconn, as_blob, bs) == [
        (b"\\x41",),
        ("é".encode(),),
        (None,),
    ]
    roundtrip_str = sa.cast(as_blob, String())
    assert "decode(" in str(sa.select(roundtrip_str).compile(dialect=duckdb_dialect))
    assert _exec_expr(dconn, roundtrip_str, bs) == [(r"\x41",), ("é",), (None,)]


def test_uuid_literal_no_pg_cast(dconn):
    u = "12345678-1234-5678-1234-567812345678"
    dconn.execute("CREATE TABLE uu (q VARCHAR)")
    dconn.executemany("INSERT INTO uu VALUES (?)", [(u.replace("-", ""),), ("x",)])
    uu = sa.table("uu", sa.column("q", String()))
    u_lit = sa.literal(u, sa.Uuid(as_uuid=False), literal_execute=True)
    assert _exec_expr(dconn, uu.c.q == u_lit, uu) == [(True,), (False,)]


def test_vector_distances_extreme_scales_and_invalid(dconn):
    dconn.execute("CREATE TABLE vecs (id INT, a DOUBLE[], b DOUBLE[])")
    dconn.executemany(
        "INSERT INTO vecs VALUES (?, ?, ?)",
        [
            (1, [1.0, 0.0], [1.0, 0.0]),
            (2, [0.0, 0.0], [3.0, 4.0]),
            (3, [0.0, 0.0], [0.0, 0.0]),
            (4, [1e200, 0.0], [0.0, 0.0]),
            (5, [1e-200, 0.0], [0.0, 0.0]),
            (6, [1e-200, 0.0], [0.0, 1e-200]),
            (7, [1e-320, 0.0], [0.0, 0.0]),
            (8, [1e308, 0.0], [-1e308, 0.0]),
            (9, [float("nan"), 1.0], [1.0, 0.0]),
            (10, [float("inf"), 1.0], [1.0, 0.0]),
            (11, [1.0, None], [1.0, 2.0]),
            (12, [], []),
            (13, [1.0, 2.0], [1.0, 2.0, 3.0]),
            (14, None, [1.0, 0.0]),
        ],
    )
    vecs = sa.table(
        "vecs",
        sa.column("id", Int64()),
        sa.column("a", Array(Float64())),
        sa.column("b", Array(Float64())),
    )
    q = sa.select(vecs.c.id, array.euclidean_distance(vecs.c.a, vecs.c.b)).order_by(
        vecs.c.id
    )
    compiled = q.compile(dialect=duckdb_dialect)
    got = dict(dconn.execute(str(compiled)).fetchall())

    assert got[1] == pytest.approx(0.0, abs=1e-12)
    assert got[2] == pytest.approx(5.0, abs=1e-12)
    assert got[3] == pytest.approx(0.0, abs=1e-12)
    assert got[4] == pytest.approx(1e200, rel=1e-12)
    assert got[5] == pytest.approx(1e-200, rel=1e-12)
    assert got[6] == pytest.approx(math.sqrt(2.0) * 1e-200, rel=1e-12)
    assert got[7] == pytest.approx(1e-320, rel=1e-6)
    for bad_id in (8, 9, 10, 11, 12, 13, 14):
        assert got[bad_id] is None

    # Cosine distance extreme scales
    dconn.execute("CREATE TABLE cvecs (id INT, a DOUBLE[], b DOUBLE[])")
    dconn.executemany(
        "INSERT INTO cvecs VALUES (?, ?, ?)",
        [
            (1, [1e200, 0.0], [1e200, 0.0]),
            (2, [1e200, 0.0], [0.0, 1e200]),
            (3, [1e200, 0.0], [-1e200, 0.0]),
            (4, [1e-200, 0.0], [0.0, 1e-200]),
            (5, [0.0, 0.0], [1.0, 0.0]),
        ],
    )
    cvecs = sa.table(
        "cvecs",
        sa.column("id", Int64()),
        sa.column("a", Array(Float64())),
        sa.column("b", Array(Float64())),
    )
    cq = sa.select(cvecs.c.id, array.cosine_distance(cvecs.c.a, cvecs.c.b)).order_by(
        cvecs.c.id
    )
    cgot = dict(dconn.execute(str(cq.compile(dialect=duckdb_dialect))).fetchall())
    assert cgot[1] == pytest.approx(0.0, abs=1e-12)
    assert cgot[2] == pytest.approx(1.0, abs=1e-12)
    assert cgot[3] == pytest.approx(2.0, abs=1e-12)
    assert cgot[4] == pytest.approx(1.0, abs=1e-12)
    assert cgot[5] is None


def test_dialect_long_identifiers_not_truncated(dconn):
    assert duckdb_dialect.max_identifier_length == 65535
    assert duckdb_dialect.max_index_name_length == 65535

    col_ver = "videos__observation_images_exterior_image_1_left__video__version"
    col_tag = "videos__observation_images_exterior_image_1_left___type_tag"
    col_80 = (
        "videos__observation_images_exterior_image_1_left"
        "__video__very_long_metadata_name"
    )
    assert len(col_ver) > 63
    assert len(col_80) >= 80

    tbl_name = "ds_local_local_t17_lerobot_cluster_1_0_0"
    dconn.execute(
        f'CREATE TABLE "{tbl_name}" '
        f'("{col_ver}" VARCHAR, "{col_tag}" VARCHAR, "{col_80}" BIGINT)'
    )
    dconn.execute(
        f'INSERT INTO "{tbl_name}" VALUES (?, ?, ?)',  # noqa: S608
        ["v1", "VideoMeta", 42],
    )

    t = sa.table(
        tbl_name,
        sa.column(col_ver, String()),
        sa.column(col_tag, String()),
        sa.column(col_80, Int64()),
    )
    sub = sa.select(t.c[col_ver], t.c[col_tag], t.c[col_80]).subquery()
    q = sa.select(sub.c[col_ver], sub.c[col_tag], sub.c[col_80])
    compiled_sql = str(q.compile(dialect=duckdb_dialect))

    assert col_ver in compiled_sql
    assert col_tag in compiled_sql
    assert col_80 in compiled_sql
    cleaned = (
        compiled_sql.replace(tbl_name, "").replace("image_1", "").replace("anon_1", "")
    )
    assert "_1" not in cleaned
    assert dconn.execute(compiled_sql).fetchall() == [("v1", "VideoMeta", 42)]


def test_glob_fast_path_compilation_and_equivalence(dconn):
    from datachain.lib.listing import _glob_parts
    from datachain.sql.duckdb.base import sql_str_literal

    dconn.execute("CREATE TABLE gfast (id INT, s VARCHAR)")
    samples = [
        (1, "hello world"),
        (2, "line1\nfoo.bar+(1)^$\nline3"),
        (3, "prefix_middle\nsuffix"),
        (4, "exact"),
        (5, ""),
        (6, None),
        (7, "it's a (test) [1] ? \\ path"),
        (8, "café\nnaïve"),
    ]
    dconn.executemany("INSERT INTO gfast VALUES (?, ?)", samples)
    t = sa.table("gfast", sa.column("id", Int64()), sa.column("s", String()))

    def _compile(pat):
        expr = t.c.s.op("GLOB")(sa.literal(pat))
        return str(sa.select(expr).compile(dialect=duckdb_dialect))

    assert "contains(gfast.s, 'foo')" in _compile("*foo*")
    assert "contains(gfast.s, 'foo')" in _compile("**foo**")
    assert "contains(gfast.s, '')" in _compile("*")
    assert "starts_with(gfast.s, 'pre')" in _compile("pre*")
    assert "ends_with(gfast.s, 'suf')" in _compile("*suf")
    assert "(gfast.s = 'exact')" in _compile("exact")
    assert "(gfast.s = '')" in _compile("")
    # Metacharacters and interior wildcards stay on regexp_full_match
    for slow_pat in ("*a*b*", "ex?ct", "[a-z]*", "*\\*", "*[1]*"):
        assert "regexp_full_match(" in _compile(slow_pat)
    assert "regexp_full_match(gfast.s, NULL)" in _compile(None)

    patterns = [
        "*foo.bar+(1)^$*",
        "*line1\nfoo*",
        "prefix_*",
        "*suffix",
        "exact",
        "",
        "*",
        "**",
        "*it's*",
        "*café*",
        "*a*b*",
        "ex?ct",
        "*[1]*",
        "*\\*",
    ]
    for pat in patterns:
        expr = t.c.s.op("GLOB")(sa.literal(pat))
        got = _exec_expr(dconn, expr, t)
        parts = _glob_parts(pat)
        assert parts is not None
        ref_sql = (
            f"SELECT regexp_full_match(s, "  # noqa: S608
            f"{sql_str_literal('(?s)' + '.*'.join(parts))}) FROM gfast"
        )
        expected = dconn.execute(ref_sql).fetchall()
        assert got == expected, f"Mismatch for pattern {pat!r}: {got} != {expected}"
