from typing import Any

import pytest
from pydantic import create_model

import datachain as dc
from datachain import Column, func
from datachain.func import path as pathfunc
from datachain.lib.data_model import DataModel
from datachain.lib.file import File
from datachain.lib.signal_schema import SignalResolvingError
from datachain.query.dataset import DatasetQuery
from tests.utils import skip_if_not_sqlite, trace_sqlite_statements


def _create_test_files(names_and_sizes):
    """Helper function to create test files with given names and sizes."""
    return [File(path=name, size=size) for name, size in names_and_sizes]


def test_mutate_overwrite_twice(test_session):
    files = _create_test_files(
        [("file1.txt", 100), ("file2.txt", 200), ("file3.txt", 300)]
    )
    ds = dc.read_values(file=files, session=test_session)

    orig_sizes = ds.order_by("file.path").to_values("file.size")
    mutated_ds = ds.mutate(file__size=Column("file.size") + 1).mutate(
        file__size=Column("file.size") + 1
    )

    result_sizes = mutated_ds.order_by("file.path").to_values("file.size")
    expected = [s + 2 for s in orig_sizes]
    assert result_sizes == expected


def test_mutate_overwrite_then_order_by(test_session):
    files = _create_test_files(
        [("small.txt", 50), ("medium.txt", 100), ("large.txt", 200), ("huge.txt", 500)]
    )
    ds = dc.read_values(file=files, session=test_session)
    mutated_ds = ds.mutate(file__size=0 - Column("file.size"))
    rows = mutated_ds.order_by("file.size").to_list()

    sizes = [row[0].size for row in rows]
    assert sizes == sorted(sizes)
    assert len(rows) == 4

    expected_paths = ["huge.txt", "large.txt", "medium.txt", "small.txt"]
    actual_paths = [row[0].path for row in rows]
    assert actual_paths == expected_paths


def test_mutate_multiple_columns(test_session):
    files = _create_test_files([("dir/file1.txt", 100), ("dir/file2.txt", 200)])
    ds = dc.read_values(file=files, session=test_session)
    result = ds.mutate(
        size_doubled=Column("file.size") * 2,
        filename=pathfunc.name(Column("file.path")),
        is_large=True,
    )

    rows = result.order_by("file.path").to_list()
    assert rows[0][1] == 200
    assert rows[0][2] == "file1.txt"
    assert rows[0][3]

    assert rows[1][1] == 400
    assert rows[1][2] == "file2.txt"
    assert rows[1][3]


def test_mutate_references_new_column_in_same_call(test_session):
    ds = dc.read_values(path=["a/b", "root"], session=test_session)

    with pytest.raises(SignalResolvingError):
        ds.mutate(
            path_parts=func.string.split("path", "/"),
            path_depth=func.array.length("path_parts"),
        )


def test_mutate_chaining_with_different_operations(test_session):
    files = _create_test_files(
        [("test1.txt", 10), ("test2.txt", 20), ("test3.txt", 30)]
    )
    ds = dc.read_values(file=files, session=test_session)
    result = (
        ds.mutate(doubled=Column("file.size") * 2)
        .mutate(added=Column("doubled") + 5)
        .mutate(final=Column("added") * 10)
    )

    expected_values = [250, 450, 650]  # (size*2+5)*10

    actual_values = result.order_by("file.path").to_values("final")
    assert actual_values == expected_values


def test_mutate_existing_column(test_session):
    ds = dc.read_values(ids=[1, 2, 3], session=test_session)
    ds = ds.mutate(ids=Column("ids") + 1)
    assert ds.order_by("ids").to_list() == [(2,), (3,), (4,)]


def test_mutate_with_primitives_save_load(test_session):
    original_data = [1, 2, 3]
    ds = dc.read_values(data=original_data, session=test_session).mutate(
        str_col="test_string",
        int_col=42,
        float_col=3.14,
        bool_col=True,
    )

    schema = ds.signals_schema.values
    assert schema.get("str_col") is str
    assert schema.get("int_col") is int
    assert schema.get("float_col") is float
    assert schema.get("bool_col") is bool

    ds.save("test_mutate_primitives")
    loaded_ds = dc.read_dataset("test_mutate_primitives", session=test_session)

    loaded_schema = loaded_ds.signals_schema.values
    assert loaded_schema.get("str_col") is str
    assert loaded_schema.get("int_col") is int
    assert loaded_schema.get("float_col") is float
    assert loaded_schema.get("bool_col") is bool

    results = set(loaded_ds.to_list())
    expected_results = {
        (1, "test_string", 42, 3.14, True),
        (2, "test_string", 42, 3.14, True),
        (3, "test_string", 42, 3.14, True),
    }
    assert len(results) == 3
    assert results == expected_results


def test_persist_after_mutate(test_session):
    chain = (
        dc.read_values(fib=[1, 1, 2, 3, 5, 8, 13, 21], session=test_session)
        .map(mod3=lambda fib: fib % 3, output=int)
        .group_by(cnt=dc.func.count(), partition_by="mod3")
        .mutate(x=1)
        .persist()
    )

    assert chain.count() == 3
    assert set(chain.to_values("mod3")) == {0, 1, 2}


def test_mutate_rename_column_no_db_leakage(test_session):
    files = _create_test_files(
        [("file1.txt", 100), ("file2.txt", 200), ("file3.txt", 300)]
    )
    ds = dc.read_values(file=files, session=test_session)
    renamed_ds = ds.mutate(new_file=Column("file"))
    renamed_ds.save("test_rename_column")

    loaded_ds = dc.read_dataset("test_rename_column", session=test_session)

    # Check actual database records using DatasetQuery
    query = DatasetQuery("test_rename_column", catalog=test_session.catalog)
    db_records = query.limit(5).to_db_records()
    db_columns = set(db_records[0].keys())
    file_columns = {col for col in db_columns if col.startswith("file__")}

    assert len(file_columns) == 0, f"Found leaked old file__ columns: {file_columns}"

    assert len(loaded_ds.to_list()) == 3

    paths = loaded_ds.order_by("new_file.path").to_values("new_file.path")
    assert paths == ["file1.txt", "file2.txt", "file3.txt"]


def test_mutate_with_window_functions(test_session):
    files = _create_test_files(
        [
            ("cats/cat1", 4),
            ("cats/cat2", 4),
            ("dogs/dog1", 4),
            ("dogs/dog2", 3),
            ("dogs/dog3", 4),
            ("dogs/others/dog4", 4),
            ("description", 13),
        ]
    )

    class FileInfo(DataModel):
        path: str = ""
        name: str = ""

    def file_info(file: File) -> FileInfo:
        path_parts = file.path.split("/", 1)
        return FileInfo(
            path=path_parts[0] if len(path_parts) > 1 else "",
            name=path_parts[1] if len(path_parts) > 1 else path_parts[0],
        )

    window = func.window(
        partition_by="file_info.path", order_by="file_info.name", desc=True
    )

    ds = (
        dc.read_values(file=files, session=test_session)
        .settings(prefetch=False)
        .map(file_info, params=["file"], output={"file_info": FileInfo})
        .mutate(row_number=func.row_number().over(window))
        .filter(dc.C("row_number") < 3)
        .select_except("row_number")
        .save("test-window-mutate")
    )

    results = {}
    for r in ds.to_records():
        results.setdefault(r["file_info__path"], []).append(r["file_info__name"])

    assert results[""] == ["description"]  # Only one file in root
    assert sorted(results["cats"]) == sorted(["cat1", "cat2"])  # Both cats files

    assert len(results["dogs"]) == 2
    all_dogs = ["dog1", "dog2", "dog3", "others/dog4"]
    for dog in results["dogs"]:
        assert dog in all_dogs
        all_dogs.remove(dog)
    assert len(all_dogs) == 2


def test_mutate_keeps_nested_column_on_rename(test_session):
    files = _create_test_files([("1.flac", 0), ("2.flac", 0), ("3.flac", 0)])

    ds = (
        dc.read_values(file=files, session=test_session)
        .mutate(tmp=Column("file.path"))
        .save("test_nested_keep_schema")
    )

    results = ds.order_by("file.path").to_list()  # file still exists
    assert len(results) == 3
    assert results[0][1] == "1.flac"  # tmp column should have file path


def test_mutate_nested_column_same_type(test_session):
    files = _create_test_files([("1.flac", 0), ("2.flac", 0), ("3.flac", 0)])

    (
        dc.read_values(file=files, session=test_session)
        .mutate(file__path="aaa")
        .save("test_nested_same_type")
    )

    results = dc.read_dataset("test_nested_same_type").to_list()
    assert len(results) == 3
    for row in results:
        assert row[0].path == "aaa"


def test_mutate_nested_column_type_change(test_session):
    files = _create_test_files([("1.flac", 0), ("2.flac", 0), ("3.flac", 0)])

    expected_msg = "Altering nested column type is not allowed"
    with pytest.raises(ValueError, match=expected_msg):
        dc.read_values(file=files, session=test_session).mutate(file__path=123).save(
            "test_nested_type_change"
        )


def test_mutate_nested_column_complex_mutation(test_session):
    files = _create_test_files([("1.flac", 0), ("2.flac", 0), ("3.flac", 0)])

    ds = (
        dc.read_values(file=files, session=test_session)
        .mutate(tmp=func.string.replace(Column("file.path"), ".flac", ".mp3"))
        .mutate(file__path=Column("tmp"))
        .save("test_nested_complex")
    )

    schema = ds.signals_schema.values
    assert "file" in schema
    assert "file__path" not in schema
    assert "tmp" not in schema

    results = ds.order_by("file.path").to_list()
    assert len(results) == 3
    paths = [row[0].path for row in results]
    assert paths == ["1.mp3", "2.mp3", "3.mp3"]


def test_mutate_reject_new_nested_columns(test_session):
    files = _create_test_files([("1.flac", 0), ("2.flac", 0), ("3.flac", 0)])

    expected_msg = "Creating new nested columns directly is not allowed"
    with pytest.raises(ValueError, match=expected_msg):
        dc.read_values(file=files, session=test_session).mutate(
            something__new=Column("file.source")
        ).save("test_reject_nested")


def _read_wide_model(session):
    fields: dict[str, Any] = {f"f{i}": (int, i) for i in range(200)}
    wide = create_model("Wide", __base__=DataModel, **fields)
    return dc.read_values(wide=[wide()], session=session).persist()


def _read_sql(chain, *columns):
    with trace_sqlite_statements(chain.session) as executed:
        chain.to_list(*columns)
    return max((s for s in executed if s.startswith(("SELECT", "WITH"))), key=len)


@skip_if_not_sqlite  # reads the statements that SQLite runs
@pytest.mark.usefixtures("empty_model_store")
@pytest.mark.parametrize(
    "step, columns, max_growth",
    [
        (
            lambda chain, i: chain.mutate(**{f"m{i}": Column(f"wide.f{i}") + 1}),
            [f"m{i}" for i in range(10)],
            1.5,
        ),
        (
            lambda chain, i: chain.mutate(wide__f0=Column("wide.f0") + 1),
            ["wide.f0"],
            12,
        ),
        (
            lambda chain, i: chain.mutate(**{f"m{i}": func.greatest(f"wide.f{i}", i)}),
            [f"m{i}" for i in range(10)],
            12,
        ),
    ],
    ids=["independent", "dependent", "function"],
)
def test_mutate_ten_times_on_wide_model_keeps_sql_small(
    test_session, step, columns, max_growth
):
    chain = _read_wide_model(test_session)
    plain_read = _read_sql(chain, "wide.f0")

    for i in range(10):
        chain = step(chain, i)
    sql = _read_sql(chain, *columns)

    assert len(sql) < max_growth * len(plain_read)
    assert sql.count("FROM (SELECT") == plain_read.count("FROM (SELECT")


@skip_if_not_sqlite  # reads the statements that SQLite runs
def test_mutate_doubling_fifteen_times_keeps_sql_small(test_session):
    chain = dc.read_values(x=[1], session=test_session).persist()
    plain_read = _read_sql(chain, "x")

    for _ in range(15):
        chain = chain.mutate(x=Column("x") + Column("x"))

    assert chain.to_values("x") == [32768]
    assert len(_read_sql(chain, "x")) < 20 * len(plain_read)


@pytest.mark.usefixtures("empty_model_store")
def test_mutate_forty_times_on_wide_model_applies_each_step(test_session):
    chain = _read_wide_model(test_session)

    for i in range(40):
        chain = chain.mutate(**{f"m{i}": Column(f"wide.f{i}") + 1})

    columns = [f"m{i}" for i in range(40)]
    assert chain.to_list(*columns) == [tuple(range(1, 41))]


def test_mutate_same_column_eighty_times_applies_each_step(test_session):
    chain = dc.read_values(x=[0, 1], session=test_session)

    for _ in range(80):
        chain = chain.mutate(x=Column("x") + 1)

    assert chain.order_by("x").to_values("x") == [80, 81]


def test_filter_then_mutate_ten_times_applies_each_step(test_session):
    chain = dc.read_values(x=[-1, 0, 5], session=test_session).persist()

    for i in range(10):
        chain = chain.filter(Column("x") >= i).mutate(x=Column("x") + 1)

    assert chain.order_by("x").to_values("x") == [10, 15]


@pytest.mark.parametrize(
    "combine, expected",
    [
        (lambda left, right: left.union(right), [3, 4, 5, 5, 6, 7]),
        (lambda left, right: left.merge(right, on="x", inner=True), [5]),
        (lambda left, right: left.subtract(right, on="x"), [3, 4]),
    ],
    ids=["union", "merge", "subtract"],
)
def test_combine_after_limit_and_filter_chains_sees_both_sides(
    test_session, combine, expected
):
    left = dc.read_values(x=list(range(10)), session=test_session)
    right = dc.read_values(x=list(range(2, 12)), session=test_session)

    for i in range(3):
        left = left.order_by("x").limit(8 - 2 * i).filter(Column("x") > i)
        right = right.order_by("x").limit(8 - 2 * i).filter(Column("x") > i + 2)

    assert combine(left, right).order_by("x").to_values("x") == expected


@pytest.mark.parametrize(
    "read",
    [
        Column("x") + 1,
        1 - -Column("x"),
        func.ifelse(Column("x") == 10, 11, 21),
        func.sum("y").over(func.window(partition_by="x")),
    ],
    ids=["column", "negation", "ifelse", "window"],
)
def test_mutate_overwrite_after_column_was_read_keeps_first_result(test_session, read):
    chain = dc.read_values(x=[10, 20], y=[11, 21], session=test_session)

    chain = chain.mutate(z=read).mutate(x=99)

    assert chain.order_by("z").to_list("x", "z") == [(99, 11), (99, 21)]


def test_mutate_reading_column_after_rename_fails(test_session):
    chain = dc.read_values(x=[10, 20], session=test_session)

    chain = chain.mutate(y=Column("x")).mutate(z=Column("x") + 1)

    with pytest.raises(Exception, match=r"no such column: x|Unknown .*identifier"):
        chain.to_values("z")


def test_mutate_constant_twice_on_only_column_keeps_every_row(test_session):
    left = dc.read_values(x=[1, 2], session=test_session)
    right = dc.read_values(x=[3], session=test_session)

    chain = left.union(right).mutate(x=1).mutate(x=2)

    assert chain.to_values("x") == [2, 2, 2]


def test_mutate_overwrite_after_order_by_keeps_order(test_session):
    chain = dc.read_values(x=[2, 1, 3], session=test_session).persist()

    chain = chain.order_by("x").mutate(x=0 - Column("x"))

    assert chain.to_values("x") == [-1, -2, -3]


@pytest.mark.parametrize("second", [1, func.count()], ids=["constant", "count"])
def test_mutate_after_aggregate_mutate_sees_one_row(test_session, second):
    left = dc.read_values(x=[1, 2], session=test_session)
    right = dc.read_values(x=[3], session=test_session)

    chain = left.union(right).mutate(x=func.count()).mutate(x=second)

    assert chain.to_values("x") == [1]


def test_rand_in_two_mutates_gives_different_values(test_session):
    chain = dc.read_values(x=list(range(10)), session=test_session)

    chain = chain.mutate(a=func.rand()).mutate(b=func.rand())

    assert any(a != b for a, b in chain.to_list("a", "b"))


def test_mutate_reusing_renamed_column_after_filter_filters_old_value(test_session):
    chain = dc.read_values(x=[1, 2, 3], session=test_session).persist()

    chain = chain.filter(Column("x") > 1).mutate(y=Column("x")).mutate(x=0)

    assert chain.order_by("y").to_list("x", "y") == [(0, 2), (0, 3)]


@pytest.mark.parametrize(
    "finish, expected",
    [
        (lambda chain: chain.select("n"), [3, 3, 3]),
        (lambda chain: chain.limit(2), [3, 3]),
        (lambda chain: chain.distinct("g"), [3, 3]),
    ],
    ids=["select", "limit", "distinct"],
)
def test_step_after_window_mutate_keeps_window_result(test_session, finish, expected):
    chain = dc.read_values(g=[1, 1, 2], session=test_session).persist()

    chain = finish(chain.mutate(n=func.count().over(func.window())))

    assert chain.to_values("n") == expected


def test_window_mutate_after_limit_sees_limited_rows(test_session):
    chain = dc.read_values(x=[1, 2, 3], session=test_session).persist()

    chain = chain.limit(2).mutate(n=func.count().over(func.window()))

    assert chain.to_values("n") == [2, 2]


def test_filter_after_window_mutate_keeps_row_numbers(test_session):
    window = func.window(partition_by="g", order_by="x")
    chain = dc.read_values(g=[1, 1, 1], x=[1, 2, 3], session=test_session)

    chain = chain.mutate(n=func.row_number().over(window)).filter(Column("x") > 2)

    assert chain.to_values("n") == [3]


def test_order_by_and_limit_after_mutate_overwrite_compare_new_value(test_session):
    chain = dc.read_values(x=[2, 1, 3], session=test_session).persist()

    chain = chain.mutate(x=0 - Column("x")).order_by(Column("x") + 1).limit(1)

    assert chain.to_values("x") == [-3]


@pytest.mark.parametrize(
    "keys, expected",
    [
        (lambda chain: chain.mutate(x=func.row_number().over(func.window())), []),
        (lambda chain: chain.limit(0).persist().mutate(x=1), [1, 2, 3]),
    ],
    ids=["window", "constant-on-empty"],
)
def test_subtract_after_mutate_of_only_column_reads_key_rows(
    test_session, keys, expected
):
    chain = dc.read_values(x=[1, 2, 3], session=test_session).persist()

    assert chain.subtract(keys(chain), on="x").order_by("x").to_values("x") == expected


def test_distinct_after_mutate_overwrite_compares_new_values(test_session):
    chain = dc.read_values(x=[1, 2, 3], session=test_session)

    assert chain.mutate(x=0).distinct("x").to_values("x") == [0]


@pytest.mark.parametrize(
    "columns, expected",
    [
        ({"x": func.count()}, [(3,)]),
        (
            {"n": func.row_number().over(func.window(order_by="x", desc=True))},
            [(1, 3), (2, 2), (3, 1)],
        ),
    ],
    ids=["aggregate", "window"],
)
def test_save_after_mutate_keeps_rows(test_session, columns, expected):
    left = dc.read_values(x=[1, 2], session=test_session)
    right = dc.read_values(x=[3], session=test_session)

    saved = left.union(right).mutate(**columns).save("numbers")

    assert saved.order_by("x").to_list() == expected


def test_aggregate_mutate_after_order_by_sees_all_rows(test_session):
    left = dc.read_values(x=[1, 2], session=test_session)
    right = dc.read_values(x=[3], session=test_session)

    chain = left.union(right).limit(3).order_by("x").mutate(x=func.count())

    assert chain.to_values("x") == [3]


def test_mutate_after_filter_on_missing_column_fails(test_session):
    chain = dc.read_values(x=[1, 2], session=test_session).persist()

    chain = chain.filter(Column("y") > 1).mutate(y=Column("x") + 1)

    with pytest.raises(Exception, match=r"no such column: y|Unknown .*identifier"):
        chain.to_values("y")


@skip_if_not_sqlite  # ClickHouse rejects aggregates next to other columns
def test_pair_by_after_aggregate_mutate_sees_one_row(test_session):
    chain = dc.read_values(
        g=["g", "g"], score=[2.0, 1.0], answer=["a", "b"], session=test_session
    )

    chain = chain.mutate(n=func.count())

    pairs = dc.evals.pair_by(chain, "g", score="score", value="answer")
    assert pairs.to_list() == []
