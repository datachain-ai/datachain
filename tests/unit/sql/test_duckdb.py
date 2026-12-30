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
        (None,),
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


def test_vector_distances_edge_cases_and_invalid(dconn):
    dconn.execute("CREATE TABLE vecs (id INT, a DOUBLE[], b DOUBLE[])")
    dconn.executemany(
        "INSERT INTO vecs VALUES (?, ?, ?)",
        [
            (1, [1.0, 0.0], [1.0, 0.0]),
            (2, [0.0, 0.0], [3.0, 4.0]),
            (3, [0.0, 0.0], [0.0, 0.0]),
            (4, [1e308, 0.0], [-1e308, 0.0]),
            (5, [float("nan"), 1.0], [1.0, 0.0]),
            (6, [float("inf"), 1.0], [1.0, 0.0]),
            (7, [1.0, None], [1.0, 2.0]),
            (8, [], []),
            (9, [1.0, 2.0], [1.0, 2.0, 3.0]),
            (10, None, [1.0, 0.0]),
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
    for bad_id in (4, 5, 6, 7, 8, 9, 10):
        assert got[bad_id] is None

    # Cosine distance normal + edge cases
    dconn.execute("CREATE TABLE cvecs (id INT, a DOUBLE[], b DOUBLE[])")
    dconn.executemany(
        "INSERT INTO cvecs VALUES (?, ?, ?)",
        [
            (1, [1.0, 0.0], [1.0, 0.0]),
            (2, [1.0, 0.0], [0.0, 1.0]),
            (3, [1.0, 0.0], [-1.0, 0.0]),
            (4, [0.0, 0.0], [1.0, 0.0]),
            (5, [], []),
            (6, [1.0], [1.0, 2.0]),
            (7, [float("nan"), 1.0], [1.0, 0.0]),
            (8, [float("inf"), 1.0], [1.0, 0.0]),
            (9, None, [1.0, 0.0]),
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
    for bad_id in (4, 5, 6, 7, 8, 9):
        assert cgot[bad_id] is None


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
    import sqlite3

    dconn.execute("CREATE TABLE gfast (id INT, s VARCHAR)")
    samples = [
        (1, "hello world"),
        (2, "line1\nfoo.bar+(1)^$|{}\nline3"),
        (3, "prefix_middle\nsuffix"),
        (4, "exact"),
        (5, ""),
        (6, None),
        (7, "it's a (test) [1] ? \\ path"),
        (8, "café\nnaïve"),
        (9, "https://skills.sh/a+b(c)/foo"),
    ]
    dconn.executemany("INSERT INTO gfast VALUES (?, ?)", samples)
    t = sa.table(
        "gfast",
        sa.column("id", Int64()),
        sa.column("s", String()),
        sa.column("pat", String()),
    )

    sconn = sqlite3.connect(":memory:")
    sconn.execute("CREATE TABLE gfast (id INT, s TEXT)")
    sconn.executemany("INSERT INTO gfast VALUES (?, ?)", samples)

    def _compile(pat):
        expr = t.c.s.op("GLOB", is_comparison=True)(sa.literal(pat))
        return str(sa.select(expr).compile(dialect=duckdb_dialect))

    # Simple literal glob patterns compile to fast string primitives
    for pat in ("*foo*", "**foo**", "*", "**", "*skills.sh*", "*\\*"):
        sql = _compile(pat)
        assert "contains(" in sql
        assert "regexp_full_match(" not in sql
        assert " GLOB " not in sql

    for pat in ("pre*", "pre**", "https://skills.sh*"):
        sql = _compile(pat)
        assert "starts_with(" in sql
        assert "regexp_full_match(" not in sql
        assert " GLOB " not in sql

    for pat in ("*suf", "**suf", "*\\path"):
        sql = _compile(pat)
        assert "ends_with(" in sql
        assert "regexp_full_match(" not in sql
        assert " GLOB " not in sql

    for pat in ("exact", "", "a+b(c)", "a\\b"):
        sql = _compile(pat)
        assert " = " in sql
        assert "regexp_full_match(" not in sql
        assert " GLOB " not in sql

    # Internal '*', None, and non-literal patterns keep DuckDB GLOB
    for native_pat in ("*a*b*", "a*b", None):
        assert " GLOB " in _compile(native_pat)
    col_sql = str(
        sa.select(t.c.s.op("GLOB", is_comparison=True)(t.c.pat)).compile(
            dialect=duckdb_dialect
        )
    )
    assert " GLOB " in col_sql

    # Character classes, '?', and internal '*' with '\' use regexp_full_match (UTF-8)
    for regex_pat in ("[a-z]*", "*[1]*", "ex?ct", "naïv?", "*a*\\*p*"):
        assert "regexp_full_match(" in _compile(regex_pat)

    patterns = [
        "*skills.sh*",
        "*a+b(c)*",
        "*foo.bar+(1)^$|{}*",
        "*line1\nfoo*",
        "prefix_*",
        "prefix_**",
        "*suffix",
        "**suffix",
        "exact",
        "",
        "*",
        "**",
        "*it's*",
        "*café*",
        "*a*b*",
        "a*b",
        "ex?ct",
        "naïv?",
        "[a-z]*",
        "*[1]*",
        "*\\*",
        "*a*\\*p*",
        "[abc",
    ]
    for pat in patterns:
        expr = t.c.s.op("GLOB", is_comparison=True)(sa.literal(pat))
        got = _exec_expr(dconn, expr, t)
        expected = [
            (None if v is None else bool(v),)
            for (v,) in sconn.execute(
                "SELECT s GLOB ? FROM gfast ORDER BY id", (pat,)
            ).fetchall()
        ]
        assert got == expected, f"Mismatch for pattern {pat!r}: {got} != {expected}"

        neg_got = _exec_expr(dconn, ~expr, t)
        neg_expected = [(None if v is None else not v,) for (v,) in expected]
        assert neg_got == neg_expected, (
            f"Negated mismatch for pattern {pat!r}: {neg_got} != {neg_expected}"
        )

    # Non-string left columns must not hijack contains(list/...) or scalar = casts
    non_str_t = sa.table(
        "non_str",
        sa.column("tags", Array(String())),
        sa.column("n", Int64()),
    )
    arr_sql = str(
        sa.select(non_str_t.c.tags.op("GLOB")("*foo*")).compile(dialect=duckdb_dialect)
    )
    int_sql = str(
        sa.select(non_str_t.c.n.op("GLOB")("123")).compile(dialect=duckdb_dialect)
    )
    assert " GLOB " in arr_sql and "contains(" not in arr_sql
    assert " GLOB " in int_sql and " = " not in int_sql

    # TypeDecorator with process_bind_param must not bypass bind processing
    class _UpperType(sa.types.TypeDecorator):
        impl = sa.String
        cache_ok = True

        def process_bind_param(self, value, dialect):
            return value.upper() if value is not None else value

    td_sql = str(
        sa.select(t.c.s.op("GLOB")(sa.literal("*foo*", type_=_UpperType()))).compile(
            dialect=duckdb_dialect
        )
    )
    assert " GLOB " in td_sql and "contains(" not in td_sql

    # literal_execute=True bindparam (used by listing glob filters) must also
    # compile `[^...]` character classes via regexp_full_match, not DuckDB GLOB.
    lit_exec_bp = sa.bindparam(None, "[^d]*/x*", literal_execute=True)
    lit_exec_sql = str(
        sa.select(t.c.s.op("GLOB", is_comparison=True)(lit_exec_bp)).compile(
            dialect=duckdb_dialect
        )
    )
    assert "regexp_full_match(" in lit_exec_sql
    assert " GLOB " not in lit_exec_sql

    # Bound NULL on left and NULL pattern on right
    assert _exec_expr(dconn, sa.literal(None).op("GLOB")("*foo*")) == [(None,)]
    assert _exec_expr(dconn, sa.literal(None).op("GLOB")("pre*")) == [(None,)]
    assert _exec_expr(dconn, sa.literal(None).op("GLOB")("*suf")) == [(None,)]
    assert _exec_expr(dconn, sa.literal(None).op("GLOB")("exact")) == [(None,)]
    assert _exec_expr(dconn, sa.literal(None).op("GLOB")("*")) == [(None,)]
    assert _exec_expr(dconn, t.c.s.op("GLOB")(sa.literal(None)), t) == [
        (None,) for _ in samples
    ]
    sconn.close()


def test_qa_dialect_regressions(dconn):
    # 1. Dialect flags
    assert duckdb_dialect._backslash_escapes is False
    assert duckdb_dialect.supports_statement_cache is False

    # 2. _BinaryLiteral compiles to from_hex(...)
    bin_sql = str(
        sa.select(_BinaryLiteral(b"abc")).compile(
            dialect=duckdb_dialect, compile_kwargs={"literal_binds": True}
        )
    )
    assert "from_hex('616263')" in bin_sql
    assert _exec_expr(dconn, _BinaryLiteral(b"abc")) == [(b"abc",)]

    # 3. BETWEEN / NOT BETWEEN 3VL with NULL and NaN
    dconn.execute("CREATE TABLE btw (x DOUBLE, lo DOUBLE, hi DOUBLE)")
    dconn.execute(
        "INSERT INTO btw VALUES "
        "(5.0, 10.0, NULL), "
        "(5.0, 1.0, NULL), "
        "(5.0, NULL, 3.0), "
        "(5.0, NULL, 10.0), "
        "(CAST('nan' AS DOUBLE), 1.0, NULL), "
        "(5.0, CAST('nan' AS DOUBLE), NULL), "
        "(NULL, 1.0, 10.0)"
    )
    btw = sa.table(
        "btw",
        sa.column("x", Float64()),
        sa.column("lo", Float64()),
        sa.column("hi", Float64()),
    )
    assert _exec_expr(dconn, btw.c.x.between(btw.c.lo, btw.c.hi), btw) == [
        (False,),
        (None,),
        (False,),
        (None,),
        (False,),
        (False,),
        (None,),
    ]
    assert _exec_expr(dconn, sa.not_(btw.c.x.between(btw.c.lo, btw.c.hi)), btw) == [
        (True,),
        (None,),
        (True,),
        (None,),
        (True,),
        (True,),
        (None,),
    ]
    assert _exec_expr(
        dconn, sa.not_(sa.literal(5.0).between(sa.literal(10.0), sa.null()))
    ) == [(True,)]

    # 4. Integer % 0 returns NULL instead of Division by zero
    dconn.execute("CREATE TABLE mod_t (a BIGINT, b BIGINT)")
    dconn.execute("INSERT INTO mod_t VALUES (5, 0), (5, 2), (NULL, 0)")
    mt = sa.table("mod_t", sa.column("a", Int64()), sa.column("b", Int64()))
    assert _exec_expr(dconn, mt.c.a % mt.c.b, mt) == [(None,), (1,), (None,)]

    # 5. Signed left shift handles negative operands and shift bounds like SQLite
    dconn.execute("CREATE TABLE sh (x BIGINT, s BIGINT)")
    dconn.execute(
        "INSERT INTO sh VALUES (-1, 1), (-1, 0), (1, 63), (-1, 63), "
        "(1, 64), (-1, -1), (NULL, 1)"
    )
    sh = sa.table("sh", sa.column("x", Int64()), sa.column("s", Int64()))
    assert _exec_expr(dconn, numeric.bit_lshift(sh.c.x, sh.c.s), sh) == [
        (-2,),
        (-1,),
        (-9223372036854775808,),
        (-9223372036854775808,),
        (0,),
        (0,),
        (None,),
    ]

    # 6. GLOB '?' matches 1 UTF-8 character, not 1 byte
    assert _exec_expr(dconn, sa.literal("naïve").op("GLOB")(sa.literal("na?ve"))) == [
        (True,)
    ]
    assert _exec_expr(dconn, sa.literal("naïve").op("GLOB")(sa.literal("na??ve"))) == [
        (False,)
    ]

    # 7. byte_hamming_distance works on multi-byte UTF-8
    assert _exec_expr(
        dconn, string.byte_hamming_distance(sa.literal("café"), sa.literal("cafe"))
    ) == [(1,)]
    assert _exec_expr(
        dconn, string.byte_hamming_distance(sa.literal("日本語"), sa.literal("日本a"))
    ) == [(1,)]

    # 8. array.get_element with INT32/INT64 max/min index does not overflow
    dconn.execute("CREATE TABLE ai (arr BIGINT[], idx INTEGER, big_idx BIGINT)")
    dconn.execute(
        "INSERT INTO ai VALUES "
        "([10, 20], 2147483647, 9223372036854775807), "
        "([10, 20], 0, -9223372036854775808), "
        "([10, 20], 1, -1)"
    )
    ai = sa.table(
        "ai",
        sa.column("arr", Array(Int64())),
        sa.column("idx", Int32()),
        sa.column("big_idx", Int64()),
    )
    assert _exec_expr(dconn, array.get_element(ai.c.arr, ai.c.idx), ai) == [
        (None,),
        (10,),
        (20,),
    ]
    assert _exec_expr(dconn, array.get_element(ai.c.arr, ai.c.big_idx), ai) == [
        (None,),
        (None,),
        (20,),
    ]

    # 9. cosine_distance handles zero-norm/non-finite and scales extreme magnitudes
    dconn.execute("CREATE TABLE cv (a DOUBLE[], b DOUBLE[])")
    dconn.execute(
        "INSERT INTO cv VALUES "
        "([0.0, 0.0], [1.0, 0.0]), "
        "([1.0, 0.0], [0.0, 0.0]), "
        "([CAST('inf' AS DOUBLE), 1.0], [1.0, 0.0]), "
        "([1.0, 0.0], [1.0, 0.0]), "
        "([1e78, 0.0], [1e78, 0.0]), "
        "([1e-90, 0.0], [1e-90, 0.0]), "
        "([1e308, 0.0], [0.0, 1e308]), "
        "([1e-308, 0.0], [-1e-308, 0.0])"
    )
    cv = sa.table(
        "cv", sa.column("a", Array(Float64())), sa.column("b", Array(Float64()))
    )
    res = _exec_expr(dconn, array.cosine_distance(cv.c.a, cv.c.b), cv)
    assert res[:3] == [(None,), (None,), (None,)]
    assert res[3][0] == pytest.approx(0.0)
    assert res[4][0] == pytest.approx(0.0)
    assert res[5][0] == pytest.approx(0.0)
    assert res[6][0] == pytest.approx(1.0)
    assert res[7][0] == pytest.approx(2.0)

    # 10. float -> int cast returns NULL for out-of-range finite floats
    dconn.execute("CREATE TABLE fi (x DOUBLE)")
    dconn.execute("INSERT INTO fi VALUES (1e19), (-1e19), (1e10), (3.9), (-3.9)")
    fi = sa.table("fi", sa.column("x", Float64()))
    assert _exec_expr(dconn, sa.cast(fi.c.x, Int64()), fi) == [
        (None,),
        (None,),
        (10_000_000_000,),
        (3,),
        (-3,),
    ]
    assert _exec_expr(dconn, sa.cast(fi.c.x, Int32()), fi) == [
        (None,),
        (None,),
        (None,),
        (3,),
        (-3,),
    ]

    # 11. sa.tuple_ equality expands component-wise with scalar NULL/NaN 3VL semantics
    dconn.execute("CREATE TABLE tp (a BIGINT, b DOUBLE, c BIGINT, d DOUBLE)")
    dconn.execute(
        "INSERT INTO tp VALUES "
        "(1, NULL, 1, NULL), "
        "(1, NULL, 2, NULL), "
        "(1, CAST('nan' AS DOUBLE), 1, CAST('nan' AS DOUBLE)), "
        "(1, CAST('nan' AS DOUBLE), 1, NULL), "
        "(1, 2.5, 1, 2.5), "
        "(1, 2.5, 1, 3.5)"
    )
    tp = sa.table(
        "tp",
        sa.column("a", Int64()),
        sa.column("b", Float64()),
        sa.column("c", Int64()),
        sa.column("d", Float64()),
    )
    lhs = sa.tuple_(tp.c.a, tp.c.b)
    rhs = sa.tuple_(tp.c.c, tp.c.d)
    assert _exec_expr(dconn, lhs == rhs, tp) == [
        (None,),
        (False,),
        (False,),
        (None,),
        (True,),
        (False,),
    ]
    assert _exec_expr(dconn, lhs != rhs, tp) == [
        (None,),
        (True,),
        (True,),
        (None,),
        (False,),
        (True,),
    ]
    # Nested tuple equality also expands recursively
    nlhs = sa.tuple_(tp.c.a, sa.tuple_(tp.c.b))
    nrhs = sa.tuple_(tp.c.c, sa.tuple_(tp.c.d))
    assert _exec_expr(dconn, nlhs == nrhs, tp) == [
        (None,),
        (False,),
        (False,),
        (None,),
        (True,),
        (False,),
    ]


@pytest.mark.parametrize("dialect_name", ["duckdb", "sqlite"])
def test_cross_dialect_parity_expressions(dialect_name):
    """Cross-dialect parity tests comparing DuckDB and SQLite on edge cases."""
    import json
    import sqlite3

    from datachain.sql import types as dc_types
    from datachain.sql.duckdb import setup as duckdb_setup

    duckdb_setup()

    tbl = sa.table(
        "parity_t",
        sa.column("f", dc_types.Float64()),
        sa.column("i", dc_types.Int64()),
        sa.column("b", dc_types.Boolean()),
        sa.column("arr", dc_types.Array(dc_types.Int64())),
        sa.column("farr", dc_types.Array(dc_types.Float64())),
    )

    if dialect_name == "duckdb":
        conn = duckdb.connect(":memory:")
        conn.execute(
            "CREATE TABLE parity_t ("
            "f DOUBLE, i BIGINT, b BOOLEAN, arr BIGINT[], farr DOUBLE[])"
        )
        conn.executemany(
            "INSERT INTO parity_t VALUES (?, ?, ?, ?, ?)",
            [
                (1.0, 2**53 + 1, True, [1, 2, 3, 4], [1.0, float("nan"), 2.0]),
                (float("nan"), 2**53, False, [1, 2, 3, 4], [1.0, 2.0]),
                (2.0, -5, True, [10, 20, 30], [float("nan")]),
            ],
        )

        def run(stmt):
            compiled = stmt.compile(dialect=duckdb_dialect)
            params = [compiled.params[k] for k in (compiled.positiontup or ())]
            return conn.execute(str(compiled), params).fetchall()

        def norm_list(v):
            return v
    else:
        from sqlalchemy.dialects import sqlite as sa_sqlite

        conn = sqlite3.connect(":memory:")
        try:
            from datachain.sql.sqlite import setup as sqlite_setup
            from datachain.sql.sqlite.base import (
                create_user_defined_sql_functions,
                sqlite_dialect,
            )

            sqlite_setup()
            create_user_defined_sql_functions(conn)
            dialect = sqlite_dialect
        except ImportError:
            dialect = sa_sqlite.dialect()

            def _py_slice(val, offset, length=None):
                a = json.loads(val)
                return json.dumps(
                    list(
                        a[offset : offset + length]
                        if length is not None
                        else a[offset:]
                    )
                )

            def _py_contains(val, elem, _is_json=0):
                if val is None:
                    return None
                return int(elem in json.loads(val))

            conn.create_function("json_array_slice", 2, _py_slice)
            conn.create_function("json_array_slice", 3, _py_slice)
            conn.create_function("json_array_contains", 2, _py_contains)
            conn.create_function("json_array_contains", 3, _py_contains)

            from sqlalchemy.ext.compiler import compiles as _compiles

            @_compiles(array.slice, "sqlite")
            def _s(el, comp, **kw):
                return comp.process(sa.func.json_array_slice(*el.clauses.clauses), **kw)

            @_compiles(array.contains, "sqlite")
            def _c(el, comp, **kw):
                return comp.process(
                    sa.func.json_array_contains(*el.clauses.clauses), **kw
                )

        conn.execute(
            "CREATE TABLE parity_t (f REAL, i INTEGER, b INTEGER, arr TEXT, farr TEXT)"
        )
        conn.executemany(
            "INSERT INTO parity_t VALUES (?, ?, ?, ?, ?)",
            [
                (1.0, 2**53 + 1, 1, "[1, 2, 3, 4]", "[1.0, 2.0]"),
                (None, 2**53, 0, "[1, 2, 3, 4]", "[1.0, 2.0]"),
                (2.0, -5, 1, "[10, 20, 30]", "[]"),
            ],
        )

        def run(stmt):
            compiled = stmt.compile(dialect=dialect)
            params = (
                [compiled.params[k] for k in compiled.positiontup]
                if compiled.positiontup
                else compiled.params
            )
            return conn.execute(str(compiled), params).fetchall()

        def norm_list(v):
            return json.loads(v) if isinstance(v, str) else v

    try:
        # 1. max([1.0, NaN, 2.0]) -> 2.0, min -> 1.0
        assert run(sa.select(sa.func.max(tbl.c.f), sa.func.min(tbl.c.f))) == [
            (2.0, 1.0)
        ]

        # 2. ORDER BY col DESC LIMIT 1 with NaN -> largest finite number (2.0)
        assert run(sa.select(tbl.c.f).order_by(tbl.c.f.desc()).limit(1)) == [(2.0,)]

        # 3. 2**53 + 1 == float(2**53) -> False; 2**53 == float(2**53) -> True
        eq_rows = [
            bool(r[0])
            for r in run(
                sa.select(tbl.c.i == sa.literal(float(2**53))).order_by(tbl.c.i.desc())
            )
        ]
        assert eq_rows == [False, True, False]

        # 4. array.slice([1, 2, 3, 4], 0, -1) -> [1, 2, 3]
        sl_rows = [
            norm_list(r[0])
            for r in run(sa.select(array.slice(tbl.c.arr, 0, -1)).limit(1))
        ]
        assert sl_rows == [[1, 2, 3]]

        # 5. bool_col + 1 works without BinderException
        b_rows = [r[0] for r in run(sa.select(tbl.c.b + 1).order_by(tbl.c.i.desc()))]
        assert b_rows == [2, 1, 2]

        # 6. array.contains with NaN returns False (mutation test #11)
        nan_rows = [
            bool(r[0])
            for r in run(sa.select(array.contains(tbl.c.farr, float("nan"), 0)))
        ]
        assert nan_rows == [False, False, False]
    finally:
        conn.close()


def test_duckdb_int_float_exact_comparisons_and_bool_arith_and_nan(dconn):
    from datachain.sql import types as dc_types

    t = sa.table(
        "exact_t",
        sa.column("i", dc_types.Int64()),
        sa.column("f", dc_types.Float64()),
        sa.column("b", dc_types.Boolean()),
        sa.column("arr", dc_types.Array(dc_types.Int64())),
        sa.column("farr", dc_types.Array(dc_types.Float64())),
    )
    dconn.execute(
        "CREATE TABLE exact_t ("
        "i BIGINT, f DOUBLE, b BOOLEAN, arr BIGINT[], farr DOUBLE[])"
    )
    big = 2**53 + 1
    big_f = float(2**53)
    dconn.executemany(
        "INSERT INTO exact_t VALUES (?, ?, ?, ?, ?)",
        [
            (big, big_f, True, [1, 2, 3, 4], [1.0, float("nan"), 2.0]),
            (2**53, big_f, False, [1, 2, 3, 4], [float("nan")]),
            (3, 3.5, True, [1, 2, 3, 4], [1.0, 2.0]),
            (None, float("nan"), None, [1, 2], [float("nan")]),
            (2**63 - 1, float(2**63), False, [], []),
            (-(2**63), float(-(2**63)), True, [1], [1.0]),
        ],
    )

    # Exact int-vs-float =, !=, <, <=, >, >=, IS NOT DISTINCT FROM, IS DISTINCT FROM
    assert _exec_expr(dconn, t.c.i == t.c.f, t) == [
        (False,),
        (True,),
        (False,),
        (None,),
        (False,),
        (True,),
    ]
    assert _exec_expr(dconn, t.c.i != t.c.f, t) == [
        (True,),
        (False,),
        (True,),
        (None,),
        (True,),
        (False,),
    ]
    assert _exec_expr(dconn, t.c.i > t.c.f, t) == [
        (True,),
        (False,),
        (False,),
        (None,),
        (False,),
        (False,),
    ]
    assert _exec_expr(dconn, t.c.i < t.c.f, t) == [
        (False,),
        (False,),
        (True,),
        (None,),
        (True,),
        (False,),
    ]
    assert _exec_expr(dconn, t.c.f < t.c.i, t) == [
        (True,),
        (False,),
        (False,),
        (None,),
        (False,),
        (False,),
    ]
    assert _exec_expr(dconn, t.c.i.is_not_distinct_from(t.c.f), t) == [
        (False,),
        (True,),
        (False,),
        (False,),
        (False,),
        (True,),
    ]
    assert _exec_expr(dconn, t.c.i.is_distinct_from(t.c.f), t) == [
        (True,),
        (False,),
        (True,),
        (True,),
        (True,),
        (False,),
    ]

    # array.contains with NaN column expression (not just BindParameter literal)
    assert _exec_expr(dconn, array.contains(t.c.farr, t.c.f), t) == [
        (False,),
        (False,),
        (False,),
        (False,),
        (False,),
        (False,),
    ]

    # array.slice with negative lengths and edge cases
    assert _exec_expr(dconn, array.slice(t.c.arr, 0, -1), t)[:2] == [
        ([1, 2, 3],),
        ([1, 2, 3],),
    ]
    assert _exec_expr(dconn, array.slice(t.c.arr, 1, -1), t)[:1] == [([2, 3],)]
    assert _exec_expr(dconn, array.slice(t.c.arr, 0, -10), t)[:1] == [([],)]
    assert _exec_expr(dconn, array.slice(t.c.arr, 0, 0), t)[:1] == [([],)]

    # Boolean arithmetic variants
    assert _exec_expr(dconn, (t.c.b + 1) + 1, t)[:4] == [
        (3,),
        (2,),
        (3,),
        (None,),
    ]
    assert _exec_expr(dconn, -t.c.b, t)[:4] == [(-1,), (0,), (-1,), (None,)]
    assert _exec_expr(
        dconn,
        sa.sql.elements.BinaryExpression(
            t.c.i > 0, sa.literal(1), sa.sql.operators.add
        ),
        t,
    )[:4] == [
        (2,),
        (2,),
        (2,),
        (None,),
    ]
    compiled_avg = (
        sa.select(sa.func.avg(t.c.b)).select_from(t).compile(dialect=duckdb_dialect)
    )
    assert dconn.execute(
        str(compiled_avg),
        [compiled_avg.params[k] for k in (compiled_avg.positiontup or ())],
    ).fetchall() == [(0.6,)]

    # max/min on all-NaN returns None
    dconn.execute("CREATE TABLE all_nan (f DOUBLE)")
    dconn.execute("INSERT INTO all_nan VALUES ('NaN'::DOUBLE), ('NaN'::DOUBLE)")
    nt = sa.table("all_nan", sa.column("f", dc_types.Float64()))
    compiled_nan = (
        sa.select(sa.func.max(nt.c.f), sa.func.min(nt.c.f))
        .select_from(nt)
        .compile(dialect=duckdb_dialect)
    )
    assert dconn.execute(
        str(compiled_nan),
        [compiled_nan.params[k] for k in (compiled_nan.positiontup or ())],
    ).fetchall() == [(None, None)]

    # Unary negation in arithmetic, negated bool arithmetic, chained bool sum,
    # and array.contains([], None)
    assert _exec_expr(dconn, sa.literal(5) + (-sa.literal(3))) == [(2,)]
    assert _exec_expr(dconn, (t.c.b + t.c.b) + t.c.b, t)[:4] == [
        (3,),
        (0,),
        (3,),
        (None,),
    ]
    assert _exec_expr(
        dconn,
        sa.sql.elements.BinaryExpression(
            sa.not_(t.c.b), sa.literal(1), sa.sql.operators.add
        ),
        t,
    )[:4] == [(1,), (2,), (1,), (None,)]
    assert _exec_expr(
        dconn, array.contains(sa.literal([], type_=Array(Int64())), None)
    ) == [(False,)]


def test_over_window_frames_and_untyped_float_order_by(dconn):
    """Window frames (rows/range_) compile across SQLAlchemy 2.0 and 2.1, and
    untyped string/Column ORDER BY resolves float types for NaN ordering."""
    dconn.execute("CREATE TABLE ord_nan (id BIGINT, f DOUBLE)")
    dconn.execute("INSERT INTO ord_nan VALUES (1, 1.0), (2, 'NaN'::DOUBLE), (3, 0.5)")
    t = sa.table("ord_nan", sa.column("id", Int64()), sa.column("f", Float64()))

    def _run(stmt):
        compiled = stmt.compile(dialect=duckdb_dialect)
        params = [compiled.params[k] for k in (compiled.positiontup or ())]
        return dconn.execute(str(compiled), params).fetchall()

    # Window frames with rows= and range_= (crashed on SQLAlchemy 2.0 before fix).
    q_rows = (
        sa.select(
            t.c.id,
            sa.func.sum(t.c.id).over(order_by=t.c.f.desc(), rows=(None, 0)),
        )
        .select_from(t)
        .order_by(t.c.f.desc())
    )
    assert _run(q_rows) == [(1, 1), (3, 4), (2, 6)]

    q_range = (
        sa.select(
            t.c.id,
            sa.func.count(t.c.id).over(order_by=t.c.id, range_=(None, 0)),
        )
        .select_from(t)
        .order_by(t.c.id)
    )
    assert _run(q_range) == [(1, 1), (2, 2), (3, 3)]

    # Untyped string and untyped Column("f") ORDER BY (direct and via subquery
    # projecting only `id`, as in `.order_by("f", descending=True).to_values("id")`).
    sub = sa.select(t.c.id, t.c.f).select_from(t).subquery("s")
    for stmt in (
        sa.select(t.c.id).select_from(t).order_by(sa.desc("f")),
        sa.select(t.c.id).select_from(t).order_by(sa.desc(sa.column("f"))),
        sa.select(t.c.id)
        .select_from(t)
        .order_by(sa.nulls_last(sa.desc(sa.column("f")))),
        sa.select(sub.c.id).select_from(sub).order_by(sa.desc(sa.column("f"))),
        sa.select(sub.c.id).select_from(sub).order_by(sa.desc("f")),
    ):
        assert [r[0] for r in _run(stmt)] == [1, 3, 2]

    # Ascending string order_by also normalizes NaN to NULL (last in DuckDB).
    assert [r[0] for r in _run(sa.select(t.c.id).select_from(t).order_by("f"))] == [
        3,
        1,
        2,
    ]

    # Window function referencing ascending float, negated float, string, and
    # bind parameter (all must satisfy SQLAlchemy ClauseList ColumnElement role).
    for q_win, expected in (
        (
            sa.select(
                t.c.id,
                sa.func.row_number().over(order_by=t.c.f),
            )
            .select_from(t)
            .order_by(t.c.id),
            [(1, 2), (2, 3), (3, 1)],
        ),
        (
            sa.select(
                t.c.id,
                sa.func.row_number().over(order_by="f"),
            )
            .select_from(t)
            .order_by(t.c.id),
            [(1, 2), (2, 3), (3, 1)],
        ),
        (
            sa.select(
                t.c.id,
                sa.func.row_number().over(order_by=-t.c.f),
            )
            .select_from(t)
            .order_by(t.c.id),
            [(1, 1), (2, 3), (3, 2)],
        ),
        (
            sa.select(
                t.c.id,
                sa.func.row_number().over(order_by=sa.desc(sa.column("f"))),
            )
            .select_from(t)
            .order_by(t.c.id),
            [(1, 1), (2, 3), (3, 2)],
        ),
        (
            sa.select(
                t.c.id,
                sa.func.count(t.c.id).over(order_by=sa.literal(1)),
            )
            .select_from(t)
            .order_by(t.c.id),
            [(1, 3), (2, 3), (3, 3)],
        ),
    ):
        assert _run(q_win) == expected

    # _label_reference ORDER BY (e.g. ordering by a labeled float column)
    lbl_f = t.c.f.label("my_f")
    q_lbl = sa.select(t.c.id, lbl_f).select_from(t).order_by(sa.desc(lbl_f))
    assert [r[0] for r in _run(q_lbl)] == [1, 3, 2]

    # Shadowed SELECT alias: non-float SELECT alias `1 AS f` must NOT suppress
    # NaN handling for FROM column `f` in OVER (ORDER BY f DESC).
    q_shadow_over = (
        sa.select(
            t.c.id,
            sa.literal(1).label("f"),
            sa.func.row_number().over(order_by=sa.desc("f")),
        )
        .select_from(t)
        .order_by(t.c.id)
    )
    assert _run(q_shadow_over) == [(1, 1, 1), (2, 1, 3), (3, 1, 2)]

    # Shadowed SELECT alias: float SELECT alias `(id / 2) AS val` shadowing a
    # VARCHAR FROM column `val` must NOT crash with ConversionException.
    dconn.execute("CREATE TABLE ord_shadow (id BIGINT, val VARCHAR)")
    dconn.execute("INSERT INTO ord_shadow VALUES (1, 'a'), (2, 'b'), (3, 'c')")
    ts = sa.table("ord_shadow", sa.column("id", Int64()), sa.column("val", String()))
    q_shadow_str = (
        sa.select(ts.c.id, (ts.c.id / 2).label("val"))
        .select_from(ts)
        .order_by(sa.desc("val"))
    )
    assert [r[0] for r in _run(q_shadow_str)] == [3, 2, 1]

    # JOIN in FROM must not crash _select_float_context (Join has no `.c`).
    dconn.execute("CREATE TABLE ord_nan_r (rid BIGINT, tag VARCHAR)")
    dconn.execute("INSERT INTO ord_nan_r VALUES (1, 'a'), (2, 'b'), (3, 'c')")
    tr = sa.table("ord_nan_r", sa.column("rid", Int64()), sa.column("tag", String()))
    j = sa.join(t, tr, t.c.id == tr.c.rid)
    q_join = (
        sa.select(t.c.id, tr.c.tag).select_from(j).order_by(sa.desc(sa.column("f")))
    )
    assert [r[0] for r in _run(q_join)] == [1, 3, 2]

    # GROUP BY aggregate aliased to the same name as a float or integer source
    # column: ORDER BY by bare string, typed/untyped ColumnClause, or TypeCoerce
    # must substitute the aggregate expression instead of referencing the raw
    # ungrouped input column inside nullif(...).
    dconn.execute("CREATE TABLE ord_gb (id BIGINT, score DOUBLE, n BIGINT)")
    dconn.execute(
        "INSERT INTO ord_gb VALUES "
        "(1, 1.0, 1), (1, 3.0, 3), "
        "(2, 'NaN'::DOUBLE, 10), (2, 'NaN'::DOUBLE, 20), "
        "(3, 2.0, 4), (3, 'NaN'::DOUBLE, 6)"
    )
    tgb = sa.table(
        "ord_gb",
        sa.column("id", Int64()),
        sa.column("score", Float64()),
        sa.column("n", Int64()),
    )
    for order_col in (
        "score",
        sa.column("score"),
        sa.column("score", Float64()),
        sa.type_coerce(sa.column("score"), Float64()),
    ):
        q_gb_f_desc = (
            sa.select(tgb.c.id, sa.func.max(tgb.c.score).label("score"))
            .select_from(tgb)
            .group_by(tgb.c.id)
            .order_by(sa.desc(order_col))
        )
        assert [r[0] for r in _run(q_gb_f_desc)] == [1, 3, 2]

        q_gb_f_asc = (
            sa.select(tgb.c.id, sa.func.max(tgb.c.score).label("score"))
            .select_from(tgb)
            .group_by(tgb.c.id)
            .order_by(order_col)
        )
        assert [r[0] for r in _run(q_gb_f_asc)] == [3, 1, 2]

    for order_col in (
        "n",
        sa.column("n"),
        sa.column("n", Int64()),
        sa.type_coerce(sa.column("n"), Float64()),
    ):
        q_gb_i_desc = (
            sa.select(tgb.c.id, sa.func.avg(tgb.c.n).label("n"))
            .select_from(tgb)
            .group_by(tgb.c.id)
            .order_by(sa.desc(order_col))
        )
        assert [r[0] for r in _run(q_gb_i_desc)] == [2, 3, 1]

        q_gb_i_asc = (
            sa.select(tgb.c.id, sa.func.avg(tgb.c.n).label("n"))
            .select_from(tgb)
            .group_by(tgb.c.id)
            .order_by(order_col)
        )
        assert [r[0] for r in _run(q_gb_i_asc)] == [1, 3, 2]

    # Expressions referencing an aggregate alias (e.g. `ORDER BY -n` or
    # `(-C("n")).desc()`) must inline the aggregate so DuckDB does not bind
    # `n` to the ungrouped input column.
    q_gb_neg_n = (
        sa.select(tgb.c.id, sa.func.sum(tgb.c.n).label("n"))
        .select_from(tgb)
        .group_by(tgb.c.id)
        .order_by(-sa.column("n"))
    )
    sql_neg_n = str(q_gb_neg_n.compile(dialect=duckdb_dialect))
    assert "ORDER BY -sum(ord_gb.n)" in sql_neg_n
    assert [r[0] for r in _run(q_gb_neg_n)] == [2, 3, 1]

    q_gb_neg_n_desc = (
        sa.select(tgb.c.id, sa.func.sum(tgb.c.n).label("n"))
        .select_from(tgb)
        .group_by(tgb.c.id)
        .order_by((-sa.column("n")).desc())
    )
    sql_neg_n_desc = str(q_gb_neg_n_desc.compile(dialect=duckdb_dialect))
    assert "ORDER BY -sum(ord_gb.n) DESC" in sql_neg_n_desc
    assert [r[0] for r in _run(q_gb_neg_n_desc)] == [1, 3, 2]

    q_gb_neg_score = (
        sa.select(tgb.c.id, sa.func.max(tgb.c.score).label("score"))
        .select_from(tgb)
        .group_by(tgb.c.id)
        .order_by(-sa.column("score"))
    )
    assert [r[0] for r in _run(q_gb_neg_score)] == [1, 3, 2]
