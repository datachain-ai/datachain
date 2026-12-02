import itertools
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

# path, parent, name, file_stem, file_ext
PATHS = [
    ("", "", "", "", ""),
    ("a", "", "a", "a", ""),
    (".hidden", "", ".hidden", "", "hidden"),
    ("dir/.hidden", "dir", ".hidden", "", "hidden"),
    ("a/b/c.tar.gz", "a/b", "c.tar.gz", "c.tar", "gz"),
    ("a/b/", "a/b", "", "", ""),
    ("/a", "", "a", "a", ""),
    ("//a//b", "//a/", "b", "b", ""),
    ("dir.with.dot/file", "dir.with.dot", "file", "file", ""),
    ("a/b/c.JPG", "a/b", "c.JPG", "c", "JPG"),
    ("a/b/c.", "a/b", "c.", "c", ""),
    ("a/b/c..d", "a/b", "c..d", "c", "d"),
    ("a/...", "a", "...", "", ""),
    ("папка/файл.txt", "папка", "файл.txt", "файл", "txt"),
    ("日本/名前.拡張子", "日本", "名前.拡張子", "名前", "拡張子"),
    ("a/😀.png", "a", "😀.png", "😀", "png"),
    (
        "my dir/50%_off file.tar.gz",
        "my dir",
        "50%_off file.tar.gz",
        "50%_off file.tar",
        "gz",
    ),
    ("a/b c/_%.x y", "a/b c", "_%.x y", "_%", "x y"),
    ("d\0r/ab\0c.t\0t", "d\0r", "ab\0c.t\0t", "ab\0c", "t\0t"),
    (None, None, None, None, None),
]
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


@pytest.mark.parametrize("path,parent,name,file_stem,file_ext", PATHS)
def test_path_functions(sqlite_db, path, parent, name, file_stem, file_ext):
    arg = sa.column("path")
    query = select(
        pathfunc.parent(arg),
        pathfunc.name(arg),
        pathfunc.file_stem(arg),
        pathfunc.file_ext(arg),
    ).select_from(values([(path,)], ["path"]))
    assert tuple(sqlite_db.execute(query)) == ((parent, name, file_stem, file_ext),)


@pytest.mark.parametrize(
    "path,file_stem",
    [(123, "123"), (1.5, "1"), (b"ok.\xff", "ok"), (b"", None), (b"a/b.c", ERROR)],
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


@pytest.mark.parametrize(
    "path,file_stem",
    [
        (sa.literal_column("CAST(X'6F6B2EFF' AS TEXT)"), "ok"),
        (sa.literal("ab\0c.txt"), "ab\0c"),
    ],
)
def test_file_stem_of_slash_free_invalid_utf8_or_nul_text(sqlite_db, path, file_stem):
    paths = sa.select(path.label("path")).subquery()
    query = sa.select(pathfunc.file_stem(paths.c.path))
    assert tuple(sqlite_db.execute(query)) == ((file_stem,),)


@pytest.mark.parametrize(
    "path,name,file_stem,file_ext",
    [
        ("ab\0c.txt", "ab\0c.txt", "ab\0c", "txt"),
        ("dir/ab\0c.txt", "ab\0c.txt", "ab\0c", "txt"),
        ("a\0/b.txt", "b.txt", "b", "txt"),
        ("x.t\0t", "x.t\0t", "x", "t\0t"),
        ("dir/é\0...txt", "é\0...txt", "é\0", "txt"),
        ("\0", "\0", "\0", ""),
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


def test_file_stem_of_operand_changing_type_between_evaluations(sqlite_db):
    operands = itertools.cycle(["9", 9])
    sqlite_db.db.create_function("volatile", 0, lambda: next(operands))
    query = sa.select(pathfunc.file_stem(sa.func.volatile()))
    assert tuple(sqlite_db.execute(query)) == (("9",),)


def test_path_parent_is_the_bare_function_call():
    sql = str(pathfunc.parent(sa.column("path")).compile(dialect=sqlite_dialect))
    assert sql == "dc_path_parent(path)"


def python_split_element(value, sep, maxsplit, idx):
    if value is None:
        return None
    parts = value.split(sep) if maxsplit is None else value.split(sep, maxsplit)
    try:
        return parts[idx]
    except IndexError:
        return None


@pytest.mark.parametrize("literal_args", [True, False])
@pytest.mark.parametrize("maxsplit", [None, -1, 0, 1, 2])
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
        *(array.get_element(string.split(*split_args), idx) for idx in INDEXES),
    ).select_from(values([(v,) for v in SPLIT_VALUES], ["value"]))

    assert {row[0]: row[1:] for row in sqlite_db.execute(query)} == {
        value: tuple(python_split_element(value, sep, maxsplit, idx) for idx in INDEXES)
        for value in SPLIT_VALUES
    }


@pytest.mark.parametrize("labeled", [False, True])
@pytest.mark.parametrize("split_args,maxsplit", [(("/",), -1), (("/", 1), 1)])
def test_get_element_of_split_is_one_call_in_argument_order(
    split_args, maxsplit, labeled
):
    split = string.split(sa.func.lower(sa.column("path")), *split_args)
    expr = array.get_element(split.label("parts") if labeled else split, 0)
    compiled = expr.compile(
        dialect=sqlite_dialect, compile_kwargs={"literal_binds": True}
    )
    assert str(compiled) == f"dc_split_element(lower(path), '/', {maxsplit}, 0)"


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


@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_get_element_of_split_with_computed_index_raises_as_split_does(sqlite_db):
    def element(value, sep, idx):
        split = string.split(sa.literal(value), sep)
        return sa.select(array.get_element(split, sa.func.abs(idx)))

    assert tuple(sqlite_db.execute(element("a/b", "/", -1))) == (("b",),)
    with pytest.raises(ERROR, match="user-defined function raised exception"):
        sqlite_db.execute(element("abc", "", -(2**63))).fetchall()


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
    ],
)
def test_get_element_of_split_null_argument(sqlite_db, split_args, idx):
    value, *args = split_args
    expr = array.get_element(string.split(sa.literal(value), *args), idx)
    assert tuple(sqlite_db.execute(sa.select(expr))) == ((None,),)
