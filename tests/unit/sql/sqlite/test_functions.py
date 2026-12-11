import sqlite3

import pytest
import sqlalchemy as sa

from datachain.sql import select, values
from datachain.sql.functions import array, string
from datachain.sql.functions import path as pathfunc
from datachain.sql.sqlite.base import (
    create_user_defined_sql_functions,
    sqlite_dialect,
)

ERROR = sqlite3.OperationalError
SPLIT_VALUES = [
    "",
    "a",
    "a/b/c",
    "/a",
    "a/",
    "//a//b",
    "a::b::c",
    ":a:::b",
    "xaaay",
    "aa",
    "日本/é/😀",
    "é",
    "a b/c%d_e",
    "ab\0c/d\0e/f",
    None,
]
INDEXES = [0, 1, 2, -1, -3]


@pytest.mark.parametrize(
    "path,file_stem",
    [
        (123, "123"),
        (-7, "-7"),
        (1.5, "1"),
        (-0.5, "-0"),
        (1e20, "1"),
        (b"ok.\xff", ERROR),
        (b"a/b.\xff", ERROR),
        (b"", ""),
        (b"a/b.c", "b"),
    ],
)
@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_path_functions_of_non_text_path(sqlite_db, path, file_stem):
    def result(fn):
        query = select(fn(sa.column("path"))).select_from(values([(path,)], ["path"]))
        try:
            return sqlite_db.execute(query).fetchall()[0][0]
        except ERROR:
            return ERROR

    functions = pathfunc.parent, pathfunc.name, pathfunc.file_stem, pathfunc.file_ext
    assert [result(fn) for fn in functions] == [ERROR, ERROR, file_stem, ERROR]


@pytest.mark.parametrize("path", ["X'6F6B2EFF'", "X'612F622EFF'"])
@pytest.mark.parametrize("name", ["parent", "name", "file_stem", "file_ext"])
@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_path_functions_of_invalid_utf8_text_raise(sqlite_db, path, name):
    paths = sa.select(sa.literal_column(f"CAST({path} AS TEXT)").label("p")).subquery()
    with pytest.raises(ERROR):
        sqlite_db.execute(sa.select(getattr(pathfunc, name)(paths.c.p))).fetchall()


@pytest.mark.parametrize(
    "path,name,file_stem,file_ext",
    [
        ("ab\0c.txt", "ab\0c.txt", "ab\0c", "txt"),
        ("dir/ab\0c.txt", "ab\0c.txt", "ab\0c", "txt"),
        ("a\0/b.txt", "b.txt", "b", "txt"),
        ("x.t\0t", "x.t\0t", "x", "t\0t"),
        ("dir/é\0...txt", "é\0...txt", "é\0", "txt"),
        ("\0", "\0", "\0", ""),
        ("d\0r/ab\0c.t\0t", "ab\0c.t\0t", "ab\0c", "t\0t"),
    ],
)
@pytest.mark.parametrize(
    "operand",
    [
        lambda column: column,
        lambda column: column.op("||")(sa.literal("")),
        lambda column: sa.func.coalesce(column, ""),
    ],
    ids=["column", "concat", "coalesce"],
)
def test_path_functions_treat_nul_as_ordinary_character(
    sqlite_db, operand, path, name, file_stem, file_ext
):
    arg = operand(sa.column("path"))
    query = select(
        pathfunc.name(arg), pathfunc.file_stem(arg), pathfunc.file_ext(arg)
    ).select_from(values([(path,)], ["path"]))
    assert tuple(sqlite_db.execute(query)) == ((name, file_stem, file_ext),)


@pytest.mark.parametrize(
    "operand,stems",
    [
        (lambda column: column, ["b", "z"]),
        (pathfunc.parent, ["a", "y"]),
        (pathfunc.file_stem, ["b", "z"]),
    ],
    ids=["column", "parent", "file_stem"],
)
def test_file_stem_evaluates_its_operand_once_per_text_row(sqlite_db, operand, stems):
    calls = []
    sqlite_db.db.create_function("track", 1, lambda v: calls.append(v) or v)
    arg = operand(sa.func.track(sa.column("path")))
    query = select(pathfunc.file_stem(pathfunc.file_stem(arg))).select_from(
        values([("a/b.c.d",), ("x/y/z.tar.gz",)], ["path"])
    )
    assert [r[0] for r in sqlite_db.execute(query)] == stems
    assert len(calls) == 2


def test_file_stem_evaluates_its_operand_once_per_row(sqlite_db):
    calls = []
    sqlite_db.db.create_function("track", 1, lambda v: calls.append(v) or v)
    rows = [("a/b.c",), (12,), (1.5,), (None,)]
    query = select(pathfunc.file_stem(sa.func.track(sa.column("path")))).select_from(
        values(rows, ["path"])
    )
    assert [r[0] for r in sqlite_db.execute(query)] == ["b", "12", "1", None]
    assert len(calls) == len(rows)


def test_file_stem_of_a_volatile_operand_uses_one_value(sqlite_db):
    calls = []

    def flip():
        calls.append(None)
        return None if len(calls) == 1 else "dir/a.txt"

    sqlite_db.db.create_function("flip", 0, flip)
    query = select(pathfunc.file_stem(sa.func.flip())).select_from(
        values([(i,) for i in range(4)], ["i"])
    )
    assert {r[0] for r in sqlite_db.execute(query)} <= {None, "a"}


@pytest.mark.parametrize(
    "operand,file_stem",
    [
        (sa.literal(10**17) + 1, "100000000000000001"),
        (sa.literal(10**17) * sa.literal(1.0) + 1, "1"),
        (sa.literal(-7) - 3, "-10"),
        (sa.literal(1e308) * 10, "Inf"),
        (sa.literal(-1e308) * 10, "-Inf"),
        (sa.literal(1) / 0, None),
        (sa.text("'dir/cat.jpg'"), "cat"),
        (sa.text("12.5"), "12"),
        (sa.literal_column("'a.b'") + sa.literal_column("''"), "0"),
    ],
)
def test_file_stem_of_computed_operand(sqlite_db, operand, file_stem):
    assert tuple(sqlite_db.execute(select(pathfunc.file_stem(operand)))) == (
        (file_stem,),
    )


@pytest.mark.parametrize(
    "number",
    [
        0,
        -1,
        2**63 - 1,
        -(2**63),
        0.0,
        -0.0,
        0.5,
        -0.5,
        1e20,
        1e-5,
        0.1 + 0.2,
        1 / 3,
        99999999999999.99,
        999999999999999.5,
        1234567890123456.7,
        9.999999999999995e14,
        1e15,
        1e16,
        5e-324,
        1.7976931348623157e308,
        float("inf"),
        float("-inf"),
    ],
)
def test_file_stem_of_number_is_stem_of_its_sqlite_text(sqlite_db, number):
    text = sqlite_db.execute(sa.select(sa.cast(sa.literal(number), sa.Text)))
    stem = next(iter(text))[0].partition(".")[0]
    affinity = "REAL" if isinstance(number, float) else ""
    sqlite_db.execute_str(f"CREATE TABLE nums (p {affinity})")
    sqlite_db.execute_str("INSERT INTO nums VALUES (?)", (number,))
    query = select(
        pathfunc.file_stem(sa.literal(number)), pathfunc.file_stem(sa.column("p"))
    ).select_from(sa.table("nums"))
    assert tuple(sqlite_db.execute(query)) == ((stem, stem),)


def test_file_stem_of_real_ignores_python_float_adapters(sqlite_db, monkeypatch):
    sqlite_db.execute_str("CREATE TABLE nums AS SELECT 9.999 AS p")

    def adapt(x):
        return round(x, 2)

    monkeypatch.setitem(sqlite3.adapters, (float, sqlite3.PrepareProtocol), adapt)
    sqlite3.register_adapter(float, adapt)
    assert sqlite_db.execute_str("SELECT ?", (9.999,)).fetchone() == (10.0,)
    query = select(pathfunc.file_stem(sa.column("p"))).select_from(sa.table("nums"))
    assert tuple(sqlite_db.execute(query)) == (("9",),)


def python_split_element(value, sep, maxsplit, idx):
    if value is None:
        return None
    parts = value.split(sep) if maxsplit is None else value.split(sep, maxsplit)
    try:
        return parts[idx]
    except IndexError:
        return None


@pytest.mark.parametrize("literal_args", [True, False])
@pytest.mark.parametrize("maxsplit", [None, -1, -2, 0, 1, 2])
@pytest.mark.parametrize("sep", ["/", "::", "aa", "é"])
def test_get_element_of_split_matches_python(sqlite_db, sep, maxsplit, literal_args):
    def arg(value, empty):
        return value if literal_args else sa.literal(value) + empty

    column = sa.column("value")
    split_args = [column, arg(sep, "")]
    if maxsplit is not None:
        split_args.append(arg(maxsplit, 0))
    query = select(
        column,
        *(array.get_element(string.split(*split_args), arg(idx, 0)) for idx in INDEXES),
    ).select_from(values([(v,) for v in SPLIT_VALUES], ["value"]))

    assert {row[0]: row[1:] for row in sqlite_db.execute(query)} == {
        value: tuple(python_split_element(value, sep, maxsplit, idx) for idx in INDEXES)
        for value in SPLIT_VALUES
    }


def test_get_element_of_split_uses_an_expression_index(sqlite_db):
    element = array.get_element(
        string.split(sa.column("p"), sa.column("sep")), sa.column("i")
    )
    sql = str(element.compile(dialect=sqlite_dialect))
    sqlite_db.execute_str("CREATE TABLE f (p, sep, i)")
    sqlite_db.execute_str(f"CREATE INDEX f_element ON f ({sql})")
    plan = sqlite_db.execute_str(
        f"EXPLAIN QUERY PLAN SELECT p FROM f WHERE {sql} = 'b'"  # noqa: S608
    ).fetchall()
    assert "USING INDEX f_element" in plan[0][-1]


@pytest.mark.parametrize("of_split", [False, True])
@pytest.mark.parametrize("args", [(), (0, 1)])
def test_get_element_with_wrong_arity_is_rejected_by_sqlite(sqlite_db, of_split, args):
    arr = string.split(sa.literal("a/b"), "/") if of_split else sa.literal('["a"]')
    with pytest.raises(ERROR, match="wrong number of arguments"):
        sqlite_db.execute(sa.select(array.get_element(arr, *args))).fetchall()


@pytest.fixture
def sqlalchemy_connection(sqlite_db):
    engine = sa.create_engine("sqlite://")
    sa.event.listen(
        engine, "connect", lambda conn, _: create_user_defined_sql_functions(conn)
    )
    with engine.connect() as conn:
        yield conn
    engine.dispose()


def test_get_element_of_split_keeps_arguments_bound(sqlalchemy_connection):
    def element(sep, maxsplit, idx):
        return sa.select(
            array.get_element(string.split(sa.literal("a/b:c/d"), sep, maxsplit), idx)
        )

    results = [
        sqlalchemy_connection.scalar(element(*args))
        for args in [("/", 1, 0), ("/", 1, 1), ("/", 0, 0), (":", 1, 0), ("/", -1, -1)]
    ]
    assert results == ["a", "b:c/d", "a/b:c/d", "a/b", "d"]

    query = element("/", sa.bindparam("maxsplit", 1), sa.bindparam("idx", 0))
    assert sqlalchemy_connection.scalar(query) == "a"
    assert sqlalchemy_connection.scalar(query, {"idx": 1}) == "b:c/d"
    assert sqlalchemy_connection.scalar(query, {"maxsplit": 0}) == "a/b:c/d"

    split = string.split(sa.literal("a/b:c/d"), "/")
    query = sa.select(array.get_element(split, sa.bindparam("dc_split_element_1", 1)))
    assert sqlalchemy_connection.scalar(query) == "b:c"

    split = string.split(sa.literal("a/b:c/d"), "/", 1).label("parts")
    assert (
        sqlalchemy_connection.scalar(sa.select(array.get_element(split, 1))) == "b:c/d"
    )


@pytest.mark.parametrize(
    "split_args,idx",
    [
        (("a/b", ""), None),
        (("a/b", "", 1), 0),
        ((123, "/", 1), 0),
        (("a/b/c", "/", 1, 2), 1),
        (("a/b", "/", 2**65), 0),
        ((b"a/b", b"/"), 0),
        ((b"a/b", b"/"), 5),
        ((b"a/b", b"/", 1), None),
        (("a/b", b"/"), 0),
        (("a/b", 123), 0),
        (("a/b", "/", 1.5), 0),
        (("a/b", "/", "1"), 0),
    ],
)
@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_get_element_of_split_raises_as_split_does(sqlite_db, split_args, idx):
    value, *args = split_args
    split = string.split(sa.literal(value), *args)
    with pytest.raises((sqlite3.OperationalError, OverflowError)):
        sqlite_db.execute(sa.select(split)).fetchall()
    with pytest.raises((sqlite3.OperationalError, OverflowError)):
        sqlite_db.execute(sa.select(array.get_element(split, idx))).fetchall()


@pytest.mark.parametrize(
    "split_args,idx",
    [
        ((None, "/"), 0),
        (("a/b", None), 0),
        (("a/b", "/", None), 0),
        (("a/b", "/"), None),
        (("a/b", "/", 1), None),
        ((None, ""), None),
        ((None, "/"), "bad"),
        ((None, "/"), 1.5),
    ],
)
def test_get_element_of_split_null_argument(sqlite_db, split_args, idx):
    value, *args = split_args
    expr = array.get_element(string.split(sa.literal(value), *args), idx)
    assert tuple(sqlite_db.execute(sa.select(expr))) == ((None,),)


@pytest.mark.parametrize("idx", [1.5, "0", b"0"])
@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_get_element_of_split_with_non_integer_index_raises(sqlite_db, idx):
    split = string.split(sa.literal("a/b"), "/")
    for arr in (split, sa.literal('["a", "b"]')):
        with pytest.raises(ERROR):
            sqlite_db.execute(sa.select(array.get_element(arr, idx))).fetchall()
