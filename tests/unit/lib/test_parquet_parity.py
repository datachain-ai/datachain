from itertools import islice

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import datachain as dc
from datachain import func
from datachain.lib import arrow
from datachain.lib.arrow import ArrowGenerator
from datachain.lib.dc import C
from datachain.query import dataset
from tests.utils import skip_if_not_sqlite

ROWS = 16
PAIRS = [(i, i) for i in range(ROWS)]


@pytest.fixture
def parquet_dir(tmp_dir, monkeypatch):
    path = tmp_dir / "parity"
    path.mkdir()
    table = pa.table(
        {
            "id": list(range(ROWS)),
            "Length": pa.array([7, 8, 9, None] * 4, type=pa.int64()),
            "name": pa.array(
                [None if i % 5 == 0 else f"n{i % 3}" for i in range(ROWS)]
            ),
            "score": [i / 2 for i in range(ROWS)],
            "nested": [{"x": i % 4, "y": f"y{i}"} for i in range(ROWS)],
            "Stats/Max": [i * 10 for i in range(ROWS)],
            "payload": [f"p{i}" for i in range(ROWS)],
        }
    )
    pq.write_table(table, path / "rows.parquet", row_group_size=3)
    pq.write_table(table.slice(0, 0), path / "empty.parquet")
    # Filters read large row groups in two passes, in batches smaller than a group.
    monkeypatch.setattr(arrow, "SMALL_ROW_GROUP_BYTES", 0)
    monkeypatch.setattr(ArrowGenerator, "DEFAULT_BATCH_SIZE", 2)
    return path.as_uri() + "/"


def over(partition_by, order_by="id"):
    return func.window(partition_by=partition_by, order_by=order_by)


# A list result is compared as a multiset, a tuple in order.
CASES = {
    "select_nested_source_and_normalized_names": lambda c: c.to_list(
        "length", "stats_max", "nested.x", "source.file.path", "source.index"
    ),
    "select_renames_filtered_column": lambda c: (
        c.select("payload", id=C("stats_max") + 1)
        .filter(C("id") > 50)
        .to_list("payload", "id")
    ),
    "select_except_then_filter": lambda c: (
        c.select_except("payload", "source").filter(C("id") > 3).to_records()
    ),
    "select_then_persist": lambda c: c.select("id", "name").persist().to_values("name"),
    "filter_and_or_not_then_not_in_with_nulls": lambda c: (
        c.filter(((C("id") >= 2) & (C("length") == 7)) | ~(C("stats_max") > 30))
        .filter(C("length").not_in([8, 9]))
        .to_records()
    ),
    "filter_in_is_none_is_not_none_between_float_and_string": lambda c: (
        c.filter(C("length").in_([7, 9]) | C("length").is_(None))
        .filter(C("name").is_not(None), C("id").between(3, 12))
        .filter(C("score") >= 2.5, C("payload") != "p7")
        .to_list("id", "name")
    ),
    "filter_matches_nothing": lambda c: c.filter(C("id") > 100).to_values("id"),
    "select_then_filter_dropped_column": lambda c: (
        c.select("payload").filter(C("id") > 9).to_records()
    ),
    "filter_pushable_function_glob_source_arithmetic_and_column_to_column": lambda c: (
        c.filter(
            C("id") > 3,
            func.or_(func.string.length("payload") == 2, C("name").glob("n[12]")),
        )
        .filter((C("source.index") < 8) | (C("id") % 3 == C("nested.x")))
        .filter(C("length") + 1 > 8)
        .to_list("id", "nested.y")
    ),
    "select_then_order_by_dropped_column": lambda c: tuple(
        c.select("payload").order_by(C("id")).limit(5).to_values("payload")
    ),
    "order_by_nested_descending_limit_offset": lambda c: tuple(
        c.order_by("nested.x", "score", descending=True)
        .limit(7)
        .offset(3)
        .to_list("payload", "nested.x")
    ),
    "limit_then_filter": lambda c: (
        c.order_by("id").limit(6).filter(C("length") == 7).to_values("id")
    ),
    "mutate_overrides_filtered_column_and_adds_one": lambda c: (
        c.mutate(id=C("id") + 100, d=C("stats_max") + 1)
        .filter(C("id") > 105, C("d") < 122)
        .to_list("name", "id", "d")
    ),
    "filter_then_mutate_functions": lambda c: (
        c.filter(C("id") > 3)
        .mutate(
            d=C("nested.x") + C("stats_max"),
            n=func.string.length("payload") + 1,
            k=func.ifelse(C("length") == 7, "a", "b"),
        )
        .to_list("d", "n", "k")
    ),
    "filter_then_group_by_nested_then_filter": lambda c: (
        c.filter(C("id") > 3)
        .group_by(
            n=func.count(),
            total=func.sum("id"),
            top=func.max("stats_max"),
            partition_by=("length", "nested.x"),
        )
        .filter(C("top") > 120)
        .to_list("length", "nested.x", "n", "total", "top")
    ),
    "filter_then_distinct": lambda c: (
        c.filter(C("id") > 3).distinct("nested.x", "name").to_list("nested.x", "name")
    ),
    "window_over_db_name_then_filter": lambda c: (
        c.mutate(r=func.rank().over(over("nested__x", "score")))
        .filter(C("r") > 2)
        .to_list("payload", "r")
    ),
    "filter_then_window_over_nested": lambda c: (
        c.filter(C("length") == 7)
        .mutate(first=func.first("payload").over(over("nested.x")))
        .to_list("id", "first")
    ),
    "union_with_filtered": lambda c: (
        c.select("id", "name")
        .union(c.filter(C("id") < 3).select("id", "name"))
        .to_records()
    ),
    "union_filtered_first": lambda c: (
        c.filter(C("id") < 3).select("id", "name").union(c.select("id", "name"))
    ).to_records(),
    "merge_filtered_selections_outer": lambda c: (
        c.filter(C("id") > 5)
        .select("id", "payload")
        .merge(c.filter(C("length") == 7).select("id", "score"), on="id")
        .to_list("id", "payload", "score")
    ),
    "merge_on_nested_inner_then_filter": lambda c: (
        c.merge(
            c.filter(C("id") < 4).select("nested.x", "name"), on="nested.x", inner=True
        )
        .filter(C("right_name") == "n1")
        .to_list("id", "right_name")
    ),
    "merge_on_sys_id": lambda c: (
        c.filter(C("id") > 9)
        .merge(c.select("sys.id", "payload"), on="sys.id", rname="r_")
        .to_list("id", "r_payload")
    ),
    "subtract_from_filtered_selection": lambda c: (
        c.filter(C("id") > 3)
        .select("id", "payload")
        .subtract(c.select("id").filter(C("score") > 5), on="id")
        .to_records()
    ),
    "select_then_map": lambda c: (
        c.select("id", "name").map(x=lambda id: id + 1, output=int).to_records()
    ),
    "map_over_nested_then_filter": lambda c: (
        c.map(x=lambda nested: nested.y, output=str)
        .filter(C("id") > 9, C("length") == 8)
        .to_list("payload", "x")
    ),
    "filter_then_gen": lambda c: (
        c.filter(C("id") > 9)
        .gen(lambda score: [score, score + 1], params=["score"], output={"s": float})
        .to_values("s")
    ),
    "agg": lambda c: c.agg(
        lambda id: [(sum(id),)],
        params=["id"],
        partition_by="length",
        output={"total": int},
    ).to_values("total"),
    "select_then_filter_data_and_sys_id": lambda c: (
        c.select("id").filter(C("id") > 9, C("sys.id") > 12).to_records()
    ),
    "order_by_sys_id": lambda c: tuple(c.order_by("sys.id").to_values("payload")),
    "order_by_sys_rand_limit": lambda c: tuple(
        c.order_by("sys.rand").limit(5).to_values("id")
    ),
    "count": lambda c: c.count(),
    "filter_count": lambda c: c.filter(C("length") == 7).count(),
    "mixed_case_filter_in_or_is_none_and_not_nested": lambda c: c.filter(
        C("Length").in_([7, 9]) | C("NAME").is_(None), ~(C("Nested__X") == 3)
    ).to_values("id"),
    "mixed_case_select_then_filter_dropped_column": lambda c: (
        c.select("payload").filter(C("Id") > 9).to_records()
    ),
    "mixed_case_select_then_order_by_dropped_column": lambda c: tuple(
        c.select("payload").order_by(C("ID").desc()).limit(5).to_values("payload")
    ),
    "mixed_case_filter_sys_id": lambda c: c.filter(
        C("SYS__ID") > 4, C("id") > 6
    ).to_values("id"),
    "mixed_case_mutate_sys_rand": lambda c: c.mutate(r=C("SYS__RAND") + 0).to_list(
        "id", "r"
    ),
}

# Cases the planner reads in full.
FULL_READS = {
    "select_except_then_filter",
    "map_over_nested_then_filter",
    "order_by_sys_rand_limit",
    "mixed_case_mutate_sys_rand",
}


@pytest.mark.parametrize(
    "name",
    [
        # ClickHouse resolves column names case-sensitively.
        pytest.param(
            name, marks=skip_if_not_sqlite if name.startswith("mixed_case") else ()
        )
        for name in CASES
    ],
)
def test_read_parquet_projection_and_pushdown_keep_results(
    parquet_dir, test_session, mocker, monkeypatch, name
):
    def result():
        rows = CASES[name](dc.read_parquet(parquet_dir, session=test_session))
        return sorted(rows, key=repr) if isinstance(rows, list) else rows

    project = mocker.spy(ArrowGenerator, "project")
    narrowed = result()
    assert any(project.spy_return_list) == (name not in FULL_READS)

    monkeypatch.setattr(dataset, "_project_step", lambda step, *_, **__: step)
    project.reset_mock()
    assert result() == narrowed
    assert not project.call_count


@pytest.mark.parametrize(
    "join",
    [
        pytest.param(
            lambda c: c.select("id", "payload").merge(
                c.select("id", "name"), on="sys.rand", inner=True
            ),
            id="two_selections",
        ),
        pytest.param(
            lambda c: (
                (names := c.select("id", "name"))
                .save("names")
                .merge(names, on="sys.rand", inner=True)
            ),
            id="saved_selection_and_its_chain",
        ),
        pytest.param(
            lambda c: (
                (names := c.select("id", "name")).save("names"),
                c.to_list(),
            )[0].merge(names, on="sys.rand", inner=True),
            id="saved_selection_and_its_chain_after_full_read",
        ),
    ],
)
def test_read_parquet_self_join_on_sys_rand_matches_every_row(
    parquet_dir, test_session, join
):
    chain = dc.read_parquet(parquet_dir, session=test_session)
    assert sorted(join(chain).to_list("id", "right_id")) == PAIRS


def test_read_parquet_self_join_on_sys_id_matches_every_row_after_interrupted_read(
    parquet_dir, test_session, monkeypatch
):
    chain = dc.read_parquet(parquet_dir, session=test_session)
    read_batches = arrow.read_batches

    def interrupted(*args, **kwargs):
        yield from islice(read_batches(*args, **kwargs), 2)
        raise OSError("interrupted")

    def pairs():
        return (
            chain.select("id", "payload")
            .merge(chain.select("id", "name"), on="sys.id", inner=True)
            .to_list("id", "right_id")
        )

    with monkeypatch.context() as patch:
        patch.setattr(arrow, "read_batches", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            pairs()
    assert sorted(pairs()) == PAIRS
