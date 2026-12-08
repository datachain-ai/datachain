import posixpath as pp
import re

import pytest
from sqlalchemy import func as sa_func

from datachain import func
from datachain.sql import select
from datachain.sql.functions import path as pathfunc

PATHS = [
    "",
    "/",
    "name",
    "/name",
    "name/",
    "some/long/path",
    "d//",
    "d///",
    "d//e.txt",
    "d///f.txt",
]
EXT_PATHS = [
    "",
    "abc.txt",
    "abc...txt",
    "abc",
    "abc/",
    "some/path/abc.tar.gz",
    "some/pa.th/abc",
]
# path, parent, name, file_stem, file_ext
PATH_PARTS = [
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
]


def split_parent(path):
    parent, name = f"/{path}".rsplit("/", 1)
    return parent[1:], name


def file_stem(path):
    name = split_parent(path)[1]
    return pp.splitext(name)[0].rstrip(".")


def file_ext(path):
    return pp.splitext(path)[1].lstrip(".")


@pytest.mark.parametrize("func_base", [sa_func.path, pathfunc])
@pytest.mark.parametrize("func_name", ["parent", "name"])
def test_default_not_implement(func_base, func_name):
    """
    Importing datachain.sql.functions.path should register a custom compiler
    which raises an exception for these functions with the default
    SQLAlchemy dialect.
    """
    fn = getattr(func_base, func_name)
    expr = fn(func.literal("file:///some/file/path"))
    with pytest.raises(NotImplementedError, match=re.escape(f"path.{func_name}")):
        expr.compile()


@pytest.mark.parametrize("path", PATHS)
def test_parent(warehouse, path):
    query = select(func.path.parent(func.literal(path)))
    result = tuple(warehouse.db.execute(query))
    assert result == ((split_parent(path)[0],),)


@pytest.mark.parametrize("path", PATHS)
def test_name(warehouse, path):
    query = select(func.path.name(func.literal(path)))
    result = tuple(warehouse.db.execute(query))
    assert result == ((split_parent(path)[1],),)


@pytest.mark.parametrize("path", EXT_PATHS)
def test_file_stem(warehouse, path):
    query = select(func.path.file_stem(func.literal(path)))
    result = tuple(warehouse.db.execute(query))
    assert result == ((file_stem(path),),)


@pytest.mark.parametrize("path", EXT_PATHS)
def test_file_ext(warehouse, path):
    query = select(func.path.file_ext(func.literal(path)))
    result = tuple(warehouse.db.execute(query))
    assert result == ((file_ext(path),),)


@pytest.mark.parametrize("path,parent,name,file_stem,file_ext", PATH_PARTS)
def test_path_parts(warehouse, path, parent, name, file_stem, file_ext):
    arg = func.literal(path)
    query = select(
        func.path.parent(arg),
        func.path.name(arg),
        func.path.file_stem(arg),
        func.path.file_ext(arg),
    )
    assert tuple(warehouse.db.execute(query)) == ((parent, name, file_stem, file_ext),)


@pytest.mark.parametrize("name", ["parent", "name", "file_stem", "file_ext"])
def test_path_functions_propagate_null(warehouse, name):
    query = select(getattr(pathfunc, name)(None))
    assert tuple(warehouse.db.execute(query)) == ((None,),)
