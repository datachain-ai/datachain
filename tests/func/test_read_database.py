import json
import logging
import os
import sqlite3
from contextlib import closing, contextmanager

import pytest
import sqlalchemy
from sqlalchemy import Column, Integer, MetaData, String, Table, column, text
from sqlalchemy.orm import Session

from datachain import C, DataChainError, DataModel, read_database
from datachain.lib.dc import database
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.utils import DataChainColumnError
from datachain.query.pushdown import ReadRequest
from datachain.query.session import Session as DcSession
from tests.utils import reset_session_job_state, unnarrowed


@pytest.fixture
def db_path(tmp_dir):
    return tmp_dir / "main.db"


@pytest.fixture
def db_uri(db_path):
    return "sqlite:///" + os.fspath(db_path)


@pytest.fixture
def db_engine(db_uri):
    engine = sqlalchemy.create_engine(db_uri)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def db_connection(db_engine):
    with closing(db_engine.connect()) as conn:
        yield conn


@pytest.fixture
def db_session(db_engine):
    with Session(bind=db_engine) as session:
        yield session


@pytest.fixture
def sqlite3_connection(db_path):
    conn = sqlite3.connect(db_path)
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture(
    params=(
        "db_uri",
        "db_connection",
        "db_engine",
        "db_session",
        "sqlite3_connection",
    )
)
def connection(request):
    return request.getfixturevalue(request.param)


def test(sqlite3_connection, connection, test_session):
    sqlite3_connection.execute("CREATE TABLE tbl (id INTEGER PRIMARY KEY, value TEXT)")
    sqlite3_connection.executemany(
        "INSERT INTO tbl(value) VALUES(?)", [(str(i),) for i in range(1, 1000)]
    )
    sqlite3_connection.commit()

    chain = read_database(
        "select * from tbl where id > :val",
        connection,
        params={"val": 25},
        session=test_session,
    )
    assert chain.schema == {"id": int, "value": str}
    assert sorted(chain.to_records(), key=lambda r: r["id"]) == [
        {"id": i, "value": str(i)} for i in range(26, 1000)
    ]


def test_nullable(sqlite3_connection, test_session):
    """
    Verify that a column containing a sequence of NULL values is handled correctly
    when the number of leading NULLs is less than `infer_schema_length`.
    """
    sqlite3_connection.execute("CREATE TABLE tbl (id INTEGER PRIMARY KEY, value TEXT)")
    sqlite3_connection.executemany(
        "INSERT INTO tbl(value) VALUES(?)",
        [(None if i < 50 else str(i),) for i in range(1, 1000)],
    )
    sqlite3_connection.commit()

    chain = read_database("select * from tbl", sqlite3_connection, session=test_session)
    # the NULLs make `value` an inferred Optional[str], so None round-trips as NULL.
    assert chain.schema == {"id": int, "value": str | None}
    assert sorted(chain.to_records(), key=lambda r: r["id"]) == [
        {"id": i, "value": None if i < 50 else str(i)} for i in range(1, 1000)
    ]


def test_reject_ambiguous_column_names(db_uri, test_session):
    with pytest.raises(DataChainError) as exc:
        read_database(
            'SELECT 1 AS "price", 2 AS "Price"', db_uri, session=test_session
        ).to_list()
    assert "price" in str(exc.value) and "Price" in str(exc.value)


def test_all_null_values(sqlite3_connection, test_session):
    sqlite3_connection.execute("CREATE TABLE tbl (id INTEGER PRIMARY KEY, num INTEGER)")
    sqlite3_connection.executemany(
        "INSERT INTO tbl(num) VALUES(?)", [(None,) for _ in range(1, 1000)]
    )
    sqlite3_connection.commit()

    chain = read_database("select * from tbl", sqlite3_connection, session=test_session)
    # if all values are null, the column type defaults to str | None
    assert chain.schema == {"id": int, "num": str | None}
    assert sorted(chain.to_records(), key=lambda r: r["id"]) == [
        {"id": i, "num": None} for i in range(1, 1000)
    ]


def test_empty(sqlite3_connection, test_session):
    sqlite3_connection.execute("CREATE TABLE tbl (id INTEGER PRIMARY KEY, value TEXT)")

    chain = read_database("select * from tbl", sqlite3_connection, session=test_session)
    # if the table is empty, the column type defaults to str
    assert chain.schema == {"id": str, "value": str}
    assert chain.to_records() == []


def test_overriding_schema_with_output(sqlite3_connection, test_session):
    sqlite3_connection.execute(
        "CREATE TABLE tbl (id INTEGER PRIMARY KEY, value INTEGER)"
    )
    sqlite3_connection.executemany(
        "INSERT INTO tbl(value) VALUES(?)", [(i,) for i in range(1, 1000)]
    )
    sqlite3_connection.commit()

    chain = read_database(
        "select * from tbl",
        sqlite3_connection,
        output={"value": float},
        session=test_session,
    )
    assert chain.schema == {"id": int, "value": float}
    assert sorted(chain.to_records(), key=lambda r: r["id"]) == [
        {"id": i, "value": float(i)} for i in range(1, 1000)
    ]


def test_schema_is_not_inferred_when_all_types_are_provided(
    mocker, sqlite3_connection, test_session
):
    sqlite3_connection.execute(
        "CREATE TABLE tbl (id INTEGER PRIMARY KEY, value INTEGER)"
    )
    sqlite3_connection.executemany(
        "INSERT INTO tbl(value) VALUES(?)", [(i,) for i in range(1, 10)]
    )
    sqlite3_connection.commit()

    spy = mocker.spy(database, "_infer_schema")
    chain = read_database(
        "select * from tbl",
        sqlite3_connection,
        output={"id": int, "value": int},
        session=test_session,
    )
    spy.assert_called_once_with(mocker.ANY, [], 100)
    assert chain.schema == {"id": int, "value": int}


def test_json_type(sqlite3_connection, test_session):
    sqlite3_connection.execute("CREATE TABLE tbl (id INTEGER PRIMARY KEY, value TEXT)")
    sqlite3_connection.executemany(
        "INSERT INTO tbl(value) VALUES(?)",
        [(json.dumps({"i": i}),) for i in range(1, 10)],
    )
    sqlite3_connection.commit()

    chain = read_database(
        "select * from tbl",
        sqlite3_connection,
        output={"value": dict},
        session=test_session,
    )
    assert chain.schema == {"id": int, "value": dict}
    assert sorted(chain.to_records(), key=lambda r: r["id"]) == [
        {"id": i, "value": {"i": i}} for i in range(1, 10)
    ]


def _seed(con, schema_sql: str, rows=()):
    con.execute(f"CREATE TABLE tbl ({schema_sql})")
    if rows:
        q = f"INSERT INTO tbl VALUES ({', '.join('?' * len(rows[0]))})"  # noqa: S608
        con.executemany(q, rows)
    con.commit()


def _gen(chain):
    return chain._query.steps[-1].udf.inner


@contextmanager
def _spy_sql(needle: str = "tbl"):
    stmts: list[tuple[str, object]] = []

    def _log(conn, cursor, statement, parameters, context, executemany):
        if needle in statement:
            stmts.append((statement, parameters))

    sqlalchemy.event.listen(sqlalchemy.engine.Engine, "before_cursor_execute", _log)
    try:
        yield stmts
    finally:
        sqlalchemy.event.remove(sqlalchemy.engine.Engine, "before_cursor_execute", _log)


def test_pushdown_matches_unnarrowed(sqlite3_connection, db_uri, test_session):
    rows = [(1, 10, "a"), (2, 20, "b"), (3, None, None), (4, 40, "c"), (5, 20, "a")]
    _seed(sqlite3_connection, "id INTEGER PRIMARY KEY, num INTEGER, tag TEXT", rows)
    preds = [
        C("id").in_([2, 4]),
        C("num").not_in([10, 40]),
        C("id").between(2, 4),
        ~C("id").between(2, 4),
        C("num").is_not(None),
        C("tag") == "a",
        C("tag").in_(["a", "b"]),
    ]
    rd = lambda: read_database("SELECT * FROM tbl", db_uri, session=test_session)  # noqa: E731
    for p in preds:
        pushed = sorted(rd().filter(p).to_values("id"))
        with unnarrowed():
            assert pushed == sorted(rd().filter(p).to_values("id"))

    gen = database._DatabaseGenerator(
        sqlalchemy.text("SELECT flag FROM tbl"), db_uri, None, ["flag"], {"flag": bool}
    )
    gen.output, f = SignalSchema({"flag": bool}), C("flag")
    ok = (f, ~f, f == True, f != False, f.is_(False), f.is_not(True), f.in_([True]))  # noqa: E712
    assert all(gen.narrow(ReadRequest(terms=(t,))) is not None for t in ok)
    assert all(
        gen.narrow(ReadRequest(terms=(t,))) is None
        for t in (f == 1, f > sqlalchemy.literal(True))
    )


def test_projection_and_select_filter_gating(sqlite3_connection, db_uri, test_session):
    rows = [(f"v{i}", i, f"e{i}") for i in range(1, 6)]
    _seed(sqlite3_connection, "val TEXT, id INTEGER PRIMARY KEY, extra TEXT", rows)
    with _spy_sql() as stmts:
        url = sqlalchemy.make_url(db_uri)
        c = read_database("SELECT val, id, extra FROM tbl", url, session=test_session)
        assert len(stmts) == 1
        stmts.clear()
        assert sorted(c.select("val").to_values("val")) == [r[0] for r in rows]
        assert "_dc_src.extra" not in stmts[-1][0].split("FROM", 1)[0]
        stmts.clear()
        assert c.count() == 5
        outer = stmts[-1][0].split("FROM", 1)[0]
        assert "_dc_src.id" in outer and "_dc_src.val" not in outer
        stmts.clear()
        assert c.filter(C("id") == 3).select("val").to_values("val") == ["v3"]
        sql, params = stmts[-1]
        assert "_dc_src.extra" not in sql.split("FROM", 1)[0]
        assert "WHERE" in sql and 3 in params

        cols = [Column("val", String), Column("id", Integer), Column("extra", String)]
        tbl = Table("tbl", MetaData(), *cols)
        sel = read_database(sqlalchemy.select(tbl), db_uri, session=test_session)
        assert _gen(sel).narrow(ReadRequest(terms=(C("id") == 3,))) is None
        uq = sqlalchemy.union(
            sqlalchemy.select(tbl.c.id, tbl.c.extra).where(tbl.c.id == 1),
            sqlalchemy.select(tbl.c.id, tbl.c.extra).where(tbl.c.id == 2),
        )
        stmts.clear()
        u = read_database(uq, db_uri, session=test_session)
        assert u.filter(C("id") == 2).select("id").to_values("id") == [2]
        assert "_dc_src.extra" not in stmts[-1][0].split("FROM", 1)[0]


def test_unsafe_predicates_bind_caps_and_non_sqlite_dialect(
    sqlite3_connection, db_uri, test_session, monkeypatch
):
    schema = {"id": int, "other": int, "score": float, "tag": str, "overridden": int}
    q = text("SELECT id, other, score, tag, overridden FROM tbl")
    flt = {"id": int, "other": int, "tag": str}
    gen = database._DatabaseGenerator(q, db_uri, None, list(schema), flt)
    gen.output = SignalSchema(schema)
    i, t, r60 = C("id"), C("tag"), list(range(1, 61))
    unsafe = (
        C("score") > 2.0,
        t != "beta",
        t.not_in(["beta"]),
        t.like("a%"),
        t < "c",
        ~(t == "beta"),
        ~((t == "beta") | (i == 3)),
        i == C("other"),
        sqlalchemy.func.abs(i) == 2,
        i == True,  # noqa: E712
        i.in_([]),
        i.in_([1, None]),
        i < (1 << 63),
        C("overridden") == 2,
        i.in_(list(range(1, 102))),
    )
    assert all(gen.narrow(ReadRequest(terms=(p,))) is None for p in unsafe)
    assert gen.narrow(ReadRequest(terms=(i < (1 << 63) - 1,))) is not None
    n100 = gen.narrow(ReadRequest(terms=(i.in_(list(range(1, 101))),)))
    n120 = gen.narrow(ReadRequest(terms=(i.in_(r60), C("other").in_(r60))))
    assert n100 and len(n100.pushed_terms) == 1 and n120 and len(n120.pushed_terms) == 1

    _seed(sqlite3_connection, "id INTEGER, tag TEXT", [(1, "a")])
    orig = database._connect

    @contextmanager
    def _pg(conn_arg):
        with orig(conn_arg) as c:
            c.dialect.name = "postgresql"
            yield c

    monkeypatch.setattr(database, "_connect", _pg)
    pg = _gen(read_database("SELECT id, tag FROM tbl", db_uri, session=test_session))
    assert pg.filterable == {"id": int}
    assert pg.narrow(ReadRequest(terms=(t == "a",))) is None
    assert pg.narrow(ReadRequest(terms=(i == 1,))) is not None


def test_null_rows_past_inference_window(sqlite3_connection, db_uri, test_session):
    rows = [
        (i, i * 10 if i <= 5 or i % 2 else None, None if i <= 5 else f"s{i}")
        for i in range(1, 15)
    ]
    _seed(sqlite3_connection, "id INTEGER PRIMARY KEY, val INTEGER, late TEXT", rows)
    q = "SELECT id, val, late FROM tbl"
    kw = {"infer_schema_length": 5, "session": test_session}
    chain = read_database(q, db_uri, settings={"ephemeral": True}, **kw)
    assert chain.schema == {"id": int, "val": int, "late": str | None}
    preds = [C("val").is_(None), C("val") < 70]
    with _spy_sql() as stmts:
        pushed = []
        for p in preds:
            stmts.clear()
            pushed.append(sorted(chain.filter(p).to_values("id")))
            assert "IS NULL" in stmts[-1][0]
        stmts.clear()
        assert chain.filter(C("late") == "s6").to_values("id") == [6]
        assert "WHERE" not in stmts[-1][0]
    with unnarrowed():
        ref = read_database(q, db_uri, **kw)
        assert pushed == [sorted(ref.filter(p).to_values("id")) for p in preds]


def test_bind_safety_and_param_collision(sqlite3_connection, db_uri, test_session):
    payload = "x'; DROP TABLE tbl; --"
    rows = [(1, "ok"), (2, payload), (3, "fine")]
    _seed(sqlite3_connection, "id INTEGER PRIMARY KEY, tag TEXT", rows)
    with _spy_sql() as stmts:
        c = read_database("SELECT id, tag FROM tbl", db_uri, session=test_session)
        stmts.clear()
        assert c.filter(C("tag") == payload).to_values("id") == [2]
        assert "DROP TABLE" not in stmts[-1][0] and payload in stmts[-1][1]
    q = "SELECT id, tag FROM tbl WHERE id > :id_1 AND id <= :_dc_p0"
    c = read_database(q, db_uri, params={"id_1": 1, "_dc_p0": 3}, session=test_session)
    assert c.filter(C("id") == 3).to_values("tag") == ["fine"]
    bound = text("SELECT id, tag FROM tbl WHERE id >= :m").bindparams(m=2)
    c2 = read_database(bound, db_uri, session=test_session)
    assert c2.filter(C("id") == 3).to_values("tag") == ["fine"]


def test_select_execution_options_schema_translate_map(tmp_dir, test_session):
    p_main, p_tenant = tmp_dir / "main.db", tmp_dir / "tenant.db"
    for p, val in ((p_main, "from_main"), (p_tenant, "from_tenant")):
        with closing(sqlite3.connect(p)) as con:
            _seed(con, "id INTEGER, val TEXT", [(1, val)])

    def _attach(dbapi_conn, _):
        row = dbapi_conn.execute("PRAGMA database_list").fetchone()
        if row and row[2] and os.path.samefile(row[2], p_main):
            dbapi_conn.execute(f"ATTACH DATABASE {os.fspath(p_tenant)!r} AS tenant")

    sqlalchemy.event.listen(sqlalchemy.engine.Engine, "connect", _attach)
    try:
        cols = [Column("id", Integer), Column("val", String)]
        tbl = Table("tbl", MetaData(), *cols, schema="main")
        opts = {"schema_translate_map": {"main": "tenant"}}
        sel = sqlalchemy.select(tbl).execution_options(**opts)
        with _spy_sql() as stmts:
            c = read_database(sel, f"sqlite:///{p_main}", session=test_session)
            stmts.clear()
            assert c.select("val").to_values("val") == ["from_tenant"]
            assert "_dc_src" in stmts[-1][0]
    finally:
        sqlalchemy.event.remove(sqlalchemy.engine.Engine, "connect", _attach)


def test_key_name_swap_and_case_collision_decline_wrapping(
    sqlite3_connection, db_uri, test_session
):
    _seed(sqlite3_connection, "a INTEGER, b INTEGER", [(1, 2)])
    swapped = Table(
        "tbl", MetaData(), Column("a", Integer, key="b"), Column("b", Integer, key="a")
    )
    with _spy_sql() as stmts:
        c = read_database(sqlalchemy.select(swapped), db_uri, session=test_session)
        stmts.clear()
        assert c.select("a").to_values("a") == [1]
        assert c.filter(C("a") == 1).to_values("b") == [2]
        assert all("_dc_src" not in s for s, _ in stmts)
        dup = read_database("SELECT a, a FROM tbl", db_uri, session=test_session)
        stmts.clear()
        assert dup.to_values("a") == [1] and all("_dc_src" not in s for s, _ in stmts)
    with pytest.raises(DataChainColumnError, match="maps to the same export column"):
        read_database('SELECT 1 AS "a", 2 AS "A"', db_uri, session=test_session)
    case_gen = database._DatabaseGenerator(
        text('SELECT 1 AS "a", 2 AS "A"'), db_uri, None, ["a", "A"], {}
    )
    case_gen.output = SignalSchema({"a": int, "A": int})
    assert case_gen.narrow(ReadRequest(columns=frozenset({"A"}))) is None


def test_missing_column_at_execution_raises_and_extra_output_fills_none(
    sqlite3_connection, db_uri, test_session
):
    _seed(sqlite3_connection, "id INTEGER, val TEXT", [(1, "ok")])
    q = "SELECT id, val FROM tbl"
    extra = read_database(q, db_uri, output={"e": str | None}, session=test_session)
    assert extra.to_records() == [{"id": 1, "val": "ok", "e": None}]
    chain = read_database("SELECT * FROM tbl", db_uri, session=test_session)
    sqlite3_connection.execute("ALTER TABLE tbl RENAME COLUMN val TO text_val")
    sqlite3_connection.commit()
    with pytest.raises(RuntimeError, match=r"missing columns.*val"):
        chain.to_records()


def test_semicolon_comment_and_wrapped_error_fallback(
    sqlite3_connection, db_uri, test_session, monkeypatch, caplog
):
    rows = [(i, f"v{i}") for i in range(1, 5)]
    _seed(sqlite3_connection, "id INTEGER PRIMARY KEY, val TEXT", rows)
    with _spy_sql() as stmts:
        for q in ("SELECT id, val FROM tbl;  ", "SELECT id, val FROM tbl -- comment"):
            c = read_database(q, db_uri, session=test_session)
            stmts.clear()
            assert c.filter(C("id") == 2).select("val").to_values("val") == ["v2"]
            assert "_dc_src" in stmts[-1][0] and "WHERE" in stmts[-1][0]
        c = read_database("SELECT id, val FROM tbl; -- c", db_uri, session=test_session)
        stmts.clear()
        assert c.filter(C("id") == 2).select("val").to_values("val") == ["v2"]
        assert stmts == []

    chain = read_database("SELECT id, val FROM tbl", db_uri, session=test_session)
    orig_exec, seen = sqlalchemy.engine.Connection.execute, []

    def _fail_wrapped(self, stmt, *args, **kwargs):
        if "_dc_src" in str(stmt):
            seen.append(str(stmt))
            raise sqlalchemy.exc.CompileError("boom")
        return orig_exec(self, stmt, *args, **kwargs)

    monkeypatch.setattr(sqlalchemy.engine.Connection, "execute", _fail_wrapped)
    with caplog.at_level(logging.DEBUG, logger="datachain"):
        assert chain.filter(C("id") == 3).select("val").to_values("val") == ["v3"]
    assert len(seen) == 1 and any("Falling back" in r.message for r in caplog.records)


def test_can_lazy_rejects_interior_semicolon_allows_trailing(
    db_uri, test_session, monkeypatch
):
    executed: list[str] = []

    class _Row:
        def __init__(self, data):
            self._mapping = data

        def _asdict(self):
            return dict(self._mapping)

    class _Result:
        def __init__(self):
            self._rows = [_Row({"id": 1, "val": "a"}), _Row({"id": 2, "val": "b"})]
            self._iter = iter(self._rows)
            self._done = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def keys(self):
            return ["id", "val"]

        def __iter__(self):
            return self._iter

        def __next__(self):
            return next(self._iter)

        def fetchmany(self, _size):
            if self._done:
                return []
            self._done = True
            return [(r._mapping["id"], r._mapping["val"]) for r in self._rows]

    class _Conn:
        dialect = type("_Dialect", (), {"name": "sqlite"})()

        def execute(self, stmt, *_args, **_kwargs):
            executed.append(str(stmt))
            return _Result()

    @contextmanager
    def _fake_connect(_conn):
        yield _Conn()

    monkeypatch.setattr(database, "_connect", _fake_connect)

    for multi_stmt in (
        "SELECT id, val FROM tbl; DELETE FROM tbl",
        "SELECT id, val FROM tbl; SELECT 1;",
    ):
        executed.clear()
        c = read_database(multi_stmt, db_uri, session=test_session)
        assert len(executed) == 1
        assert c._query.steps == []
        assert c.to_records() == [{"id": 1, "val": "a"}, {"id": 2, "val": "b"}]
        assert len(executed) == 1

    for trailing in ("SELECT id, val FROM tbl;", "SELECT id, val FROM tbl;  \n"):
        executed.clear()
        c = read_database(trailing, db_uri, session=test_session)
        assert len(executed) == 1
        assert isinstance(_gen(c), database._DatabaseGenerator)
        assert c.to_records() == [{"id": 1, "val": "a"}, {"id": 2, "val": "b"}]
        assert len(executed) == 2


def test_wrapped_missing_columns_identifier_casing_fallback(
    sqlite3_connection, db_uri, test_session, monkeypatch, caplog
):
    rows = [(1, "v1"), (2, "v2"), (3, "v3")]
    _seed(sqlite3_connection, "Id INTEGER PRIMARY KEY, Val TEXT", rows)
    chain = read_database("SELECT * FROM tbl", db_uri, session=test_session)
    orig_exec, seen = sqlalchemy.engine.Connection.execute, []

    class _CaseFoldedResult:
        def __init__(self, res):
            self._res = res

        def __enter__(self):
            self._res.__enter__()
            return self

        def __exit__(self, *args):
            return self._res.__exit__(*args)

        def keys(self):
            return [k.lower() for k in list(self._res.keys())]

        def fetchmany(self, size):
            return self._res.fetchmany(size)

    def _fold_wrapped(self, stmt, *args, **kwargs):
        res = orig_exec(self, stmt, *args, **kwargs)
        if "_dc_src" in str(stmt):
            seen.append(str(stmt))
            return _CaseFoldedResult(res)
        return res

    monkeypatch.setattr(sqlalchemy.engine.Connection, "execute", _fold_wrapped)
    with caplog.at_level(logging.DEBUG, logger="datachain"):
        assert chain.filter(C("Id") == 3).select("Val").to_values("Val") == ["v3"]
    assert len(seen) == 1 and any("Falling back" in r.message for r in caplog.records)

    # If the fallback query also lacks the expected column, RuntimeError still raises.
    sqlite3_connection.execute("ALTER TABLE tbl RENAME COLUMN Val TO Other")
    sqlite3_connection.commit()
    with pytest.raises(RuntimeError, match=r"missing columns.*Val"):
        chain.select("Val").to_values("Val")


def test_output_schema_order_inferred_then_output(db_uri, test_session):
    q = "SELECT 1 AS a, 2 AS b"
    c = read_database(q, db_uri, output={"a": int}, session=test_session)
    assert list(c.schema) == ["b", "a"]
    assert c.to_list() == [(2, 1)] and c.filter(C("b") == 2).to_list() == [(2, 1)]


class _Pair(DataModel):
    a: int | None = None


_TEXTUAL = text("SELECT id, val FROM tbl").columns(column("id"), column("val"))


@pytest.mark.parametrize(
    ("conn_name", "query", "kw"),
    [
        ("db_engine", "SELECT id, val FROM tbl", {}),
        ("db_uri", "SELECT id, val FROM tbl", {"infer_schema_length": None}),
        ("db_uri", _TEXTUAL, {}),
        ("db_uri", "PRAGMA table_info(tbl)", {}),
        ("db_uri", "WITH cte AS (SELECT id FROM tbl) SELECT id FROM cte", {}),
        ("db_uri", "DELETE FROM tbl RETURNING id", {}),
        ("db_uri", "SELECT NULL AS p, id FROM tbl", {"output": {"p": _Pair}}),
    ],
)
def test_eager_paths(request, sqlite3_connection, test_session, conn_name, query, kw):
    _seed(sqlite3_connection, "id INTEGER PRIMARY KEY, val TEXT", [(1, "a"), (2, "b")])
    with _spy_sql() as stmts:
        conn = request.getfixturevalue(conn_name)
        c = read_database(query, conn, session=test_session, **kw)
        assert len(stmts) == 1
        stmts.clear()
        assert c.count() == 2 and stmts == []


def test_cross_job_no_checkpoint_reuse_and_persist_reuses(
    sqlite3_connection, db_uri, catalog, monkeypatch
):
    _seed(sqlite3_connection, "id INTEGER PRIMARY KEY", [(1,), (2,)])

    def _run(name, job_id):
        monkeypatch.setenv("DATACHAIN_JOB_ID", job_id)
        with DcSession(name, catalog=catalog) as s:
            c = read_database("SELECT id FROM tbl", db_uri, session=s)
            return sorted(c.map(d=lambda id: id * 2, output=int).to_values("d"))

    with _spy_sql() as stmts:
        reset_session_job_state()
        j1 = catalog.metastore.create_job("db-job", "echo 1;")
        assert _run("run1", j1) == [2, 4] and len(stmts) == 2
        assert list(catalog.metastore.list_checkpoints([j1]))
        sqlite3_connection.execute("INSERT INTO tbl VALUES (3)")
        sqlite3_connection.commit()
        reset_session_job_state()
        gid = catalog.metastore.get_job(j1).run_group_id
        j2 = catalog.metastore.create_job(
            "db-job", "echo 1;", rerun_from_job_id=j1, run_group_id=gid
        )
        assert _run("run2", j2) == [2, 4, 6] and len(stmts) == 4
        with DcSession("persist", catalog=catalog) as s3:
            stmts.clear()
            p = read_database("SELECT id FROM tbl", db_uri, session=s3).persist()
            assert len(stmts) == 2
            stmts.clear()
            assert p.filter(C("id") == 3).to_values("id") == [3] and stmts == []


def test_lazy_read_with_parallel_settings(
    sqlite3_connection, db_uri, test_session_tmpfile
):
    _seed(sqlite3_connection, "id INTEGER PRIMARY KEY", [(i,) for i in range(1, 7)])
    c = read_database(
        "SELECT id FROM tbl",
        db_uri,
        session=test_session_tmpfile,
        settings={"parallel": 2},
    )
    out = c.filter(C("id") > 2).map(d=lambda id: id * 2, output=int)
    assert sorted(out.to_values("d")) == [6, 8, 10, 12]
