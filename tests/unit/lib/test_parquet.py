import io
import json
import ntpath
import os
import re
import sys
from functools import partial
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from typing import Literal
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import sqlalchemy
from fsspec.spec import AbstractBufferedFile
from sqlalchemy.sql.elements import quoted_name

import datachain as dc
from datachain import DataModel, func
from datachain.client.local import FileClient
from datachain.client.publish import is_dir_target, target_ext, target_file
from datachain.client.s3 import ClientS3
from datachain.error import DatasetNotFoundError
from datachain.lib import arrow, arrow_format, arrow_write
from datachain.lib.arrow import ArrowGenerator
from datachain.lib.arrow_write import write_lance, write_parquet
from datachain.lib.dc import C
from datachain.lib.external import ExternalDatasetWrite
from datachain.lib.file import File
from datachain.lib.signal_schema import SignalResolvingError, SignalSchema
from datachain.lib.utils import DataChainParamsError
from datachain.query.dataset import DatasetQuery
from datachain.query.pushdown import ReadRequest
from datachain.sql.types import Int64
from tests.utils import nest_parquet, skip_if_not_sqlite


@pytest.fixture(params=["foreign", "datachain"])
def rows_parquet(request, tmp_dir):
    path = tmp_dir / "rows.parquet"
    columns = {"a": [3, 2, 1, 1], "b": [30, 20, 10, 10], "c": [100, 200, 300, 400]}
    if request.param == "foreign":
        pq.write_table(pa.table(columns), path)
    else:
        with open(path, "wb") as f:
            schema = SignalSchema(dict.fromkeys(columns, int))
            arrow_write.write_parquet(f, schema, [list(columns.values())])
    return path.as_uri()


def test_read_parquet_select_reads_only_selected_columns(
    tmp_dir, test_session, mocker, monkeypatch, arrow_reads
):
    path = tmp_dir / "episodes.parquet"
    pq.write_table(
        pa.table(
            {
                "unused": ["a", "b"],
                "length": pa.array([10, 20], type=pa.int64()),
                "stats/x/max": pa.array([1.5, 2.5], type=pa.float32()),
            }
        ),
        path,
    )
    monkeypatch.setattr(arrow, "PARTIAL_READ_PREFETCH_MAX_SIZE", 1)
    prefetch = mocker.spy(File, "_prefetch")
    spy = mocker.spy(arrow, "file_schemas")
    chain = dc.read_parquet(path.as_uri(), session=test_session)
    selected = chain.select("length", "stats_x_max").to_list()
    assert spy.call_count == 1
    assert prefetch.call_count == 0
    assert chain.count() == 2
    assert arrow_reads == [["length", "stats/x/max"], ["stats/x/max"]]

    full = dc.read_parquet(
        path.as_uri(),
        output={"unused": str, "length": int, "stats_x_max": float},
        session=test_session,
    )
    assert (
        selected
        == full.select("length", "stats_x_max").to_list()
        == [(10, 1.5), (20, 2.5)]
    )
    assert prefetch.call_count == 0
    assert arrow_reads[-1] == ["unused", "length", "stats/x/max"]


def test_read_parquet_filter_rejects_a_column_name_in_another_case(
    tmp_dir, test_session
):
    path = tmp_dir / "case.parquet"
    pq.write_table(pa.table({"id": [1, 2], "length": [7, 8]}), path)
    chain = dc.read_parquet(path.as_uri(), session=test_session)
    with pytest.raises(SignalResolvingError, match="did you mean 'length'"):
        chain.filter(C("LENGTH") == 7)
    with pytest.raises(SignalResolvingError, match="did you mean 'length'"):
        chain.order_by(C("LENGTH"))
    with pytest.raises(SignalResolvingError, match="did you mean 'length'"):
        chain.mutate(doubled=C("LENGTH") + 1)


def test_read_parquet_select_nested_reads_top_level_column(
    tmp_dir, test_session, arrow_reads
):
    path = tmp_dir / "nested.parquet"
    pq.write_table(pa.table({"a": [{"b": 1, "c": 2}], "d": [3]}), path)
    chain = dc.read_parquet(path.as_uri(), session=test_session)
    ((partial_a,),) = chain.select("a.b").to_list()
    assert partial_a.model_dump() == {"b": 1}
    assert chain.to_list("a.b", "a.c") == [(1, 2)]
    assert arrow_reads == [["a"]]
    ((_, full_a, full_d),) = chain.to_list()
    assert (full_a.b, full_a.c, full_d) == (1, 2, 3)


def test_read_parquet_select_keeps_source_only_when_selected(
    rows_parquet, test_session, arrow_reads
):
    chain = dc.read_parquet(rows_parquet, session=test_session)
    rows = chain.select("a", "source.file.path").to_list("a", "source.file.path")
    assert rows == [
        (3, "rows.parquet"),
        (2, "rows.parquet"),
        (1, "rows.parquet"),
        (1, "rows.parquet"),
    ]
    assert chain.to_values("source.index") == [0, 1, 2, 3]
    assert arrow_reads == [["a"]]
    full = dc.read_parquet(
        rows_parquet,
        output={"a": int, "b": int, "c": int},
        session=test_session,
    )
    assert rows == full.to_list("a", "source.file.path")


def test_read_parquet_with_source_column_pushes_down_data_or_read_source(
    tmp_dir, test_session, arrow_reads
):
    path = tmp_dir / "df.parquet"
    pq.write_table(pa.table({"source": ["s3"], "a": [1], "b": [2]}), path)
    chain = dc.read_parquet(path.as_uri(), session=test_session)
    assert chain.to_list("a", "source") == [(1, "s3")]
    assert chain.select("a", "c0_source.file.path").to_list(
        "a", "c0_source.file.path"
    ) == [(1, "df.parquet")]
    assert arrow_reads == [["source", "a"], ["a"]]


def test_read_parquet_projection_and_filter_cache(
    rows_parquet, test_session, arrow_reads
):
    chain = dc.read_parquet(rows_parquet, session=test_session)
    assert chain.to_values("a") == [3, 2, 1, 1]
    assert chain.to_values("c") == [100, 200, 300, 400]
    assert chain.filter(C("a") == 3).to_values("b") == [30]
    assert chain.filter(C("a") == 2).to_values("b") == [20]
    in_a = [-1000 - i for i in range(100)]
    in_b = in_a.copy()
    in_a[45], in_b[45] = 3, 2
    assert chain.filter(C("a").in_(in_a)).to_values("b") == [30]
    assert chain.filter(C("a").in_(in_b)).to_values("b") == [20]


def test_read_parquet_projects_deterministically_after_full_read(
    rows_parquet, test_session, arrow_reads
):
    chain = dc.read_parquet(rows_parquet, session=test_session)
    assert [(r[1], r[2], r[3]) for r in chain.to_list()] == [
        (3, 30, 100),
        (2, 20, 200),
        (1, 10, 300),
        (1, 10, 400),
    ]
    assert chain.to_values("a") == [3, 2, 1, 1]
    assert chain.to_values("a") == [3, 2, 1, 1]
    assert chain.filter(C("b") > 10).count() == 2
    assert arrow_reads == [["a", "b", "c"], ["a"], ["b"]]
    assert chain.settings(ephemeral=True).to_values("a") == [3, 2, 1, 1]
    assert arrow_reads == [["a", "b", "c"], ["a"], ["b"], ["a"]]


def test_read_parquet_full_read_does_not_invalidate_narrow_map_checkpoint(
    rows_parquet, test_session, arrow_reads
):
    calls = 0

    def slow(a: int) -> int:
        nonlocal calls
        calls += 1
        return a + 1

    chain = dc.read_parquet(rows_parquet, session=test_session)
    mapped = chain.select("a", "b").map(x=slow)
    assert mapped.to_values("x") == [4, 3, 2, 2]
    assert calls == 4
    assert len(chain.to_list()) == 4
    assert mapped.to_values("x") == [4, 3, 2, 2]
    assert calls == 4
    assert arrow_reads == [["a", "b"], ["a", "b", "c"]]


def test_read_parquet_mutate_after_select_reuses_narrow_checkpoint(
    rows_parquet, test_session, arrow_reads
):
    chain = dc.read_parquet(rows_parquet, session=test_session)
    mutated = chain.select("a").mutate(c=C("a") + 1)
    assert mutated.to_list("a", "c") == [(3, 4), (2, 3), (1, 2), (1, 2)]
    assert mutated.filter(C("c") > 2).to_list("a", "c") == [(3, 4), (2, 3)]
    assert arrow_reads == [["a"]]


def test_read_parquet_filtered_map_is_not_rerun_by_a_join_on_sys_id(
    rows_parquet, test_session, arrow_rows
):
    calls = 0

    def slow(a: int) -> int:
        nonlocal calls
        calls += 1
        return a + 1

    chain = dc.read_parquet(rows_parquet, session=test_session)
    mapped = chain.filter(C("a") >= 2).map(x=slow)
    assert mapped.to_values("x") == [4, 3]
    mapped.merge(chain.select("c"), on="sys.id").to_list()
    assert calls == 2
    assert arrow_rows[0] == 2


def test_read_parquet_map_is_not_rerun_by_a_join_on_sys_id(
    rows_parquet, test_session, arrow_reads
):
    calls = 0

    def slow(a: int) -> int:
        nonlocal calls
        calls += 1
        return a + 1

    chain = dc.read_parquet(rows_parquet, session=test_session)
    mapped = chain.select("a").map(x=slow)
    assert mapped.to_values("x") == [4, 3, 2, 2]
    mapped.merge(chain.select("c"), on="sys.id").to_list()
    assert calls == 4
    assert arrow_reads == [["a"], ["c"]]


@pytest.mark.parametrize(
    "then",
    [
        pytest.param(lambda m: m.save("mapped").to_values("c"), id="save"),
        pytest.param(lambda m: m.persist().to_values("c"), id="persist"),
        pytest.param(
            lambda m: m.filter(C("c") >= 0).to_values("c"), id="filter_on_its_output"
        ),
    ],
)
def test_read_parquet_map_is_not_rerun_after_it_ran(
    rows_parquet, test_session, arrow_reads, then
):
    calls = 0

    def slow(a: int) -> int:
        nonlocal calls
        calls += 1
        return a + 1

    # "c" is also a column of the file: a filter on the map's "c" reads no column
    chain = dc.read_parquet(rows_parquet, session=test_session)
    mapped = chain.select("a").map(c=slow, output=int)
    assert mapped.to_values("c") == [4, 3, 2, 2]
    assert then(mapped) == [4, 3, 2, 2]
    assert calls == 4
    assert arrow_reads == [["a"]]


def test_read_csv_and_json_project_selected_columns(tmp_dir, test_session, arrow_reads):
    csv_path = tmp_dir / "rows.csv"
    csv_path.write_text("a,b,c\n3,30,100\n2,20,200\n")
    assert dc.read_csv(csv_path.as_uri(), session=test_session).filter(
        C("b") > 20
    ).to_values("a") == [3]

    jsonl_path = tmp_dir / "rows.jsonl"
    jsonl_path.write_text('{"a": 3, "b": 30, "c": 100}\n{"a": 2, "b": 20, "c": 200}\n')
    assert dc.read_storage(jsonl_path.as_uri(), session=test_session).parse_tabular(
        format="json"
    ).to_values("c") == [100, 200]
    assert arrow_reads == [["a", "b"], ["c"]]


@pytest.mark.parametrize("preview_first", [True, False])
def test_read_csv_nrows_and_full_projected_do_not_share_checkpoints(
    tmp_dir, test_session, preview_first
):
    path = tmp_dir / "rows.csv"
    path.write_text("a,b\n1,10\n2,20\n3,30\n")
    uri = path.as_uri()

    preview = dc.read_csv(uri, nrows=1, session=test_session)
    full = dc.read_csv(uri, source=False, session=test_session)
    full_with_source = dc.read_csv(uri, source=True, session=test_session)

    req = ReadRequest(frozenset({"a"}))
    p_preview = preview._query.steps[-1].udf.inner.narrow(req)
    p_full = full._query.steps[-1].udf.inner.narrow(req)
    p_full_src = full_with_source._query.steps[-1].udf.inner.narrow(req)
    assert p_preview is not None
    assert p_full is not None
    assert p_full_src is not None
    for include_body in (True, False):
        assert p_preview.source.hash(include_body) != p_full.source.hash(include_body)
        assert p_full.source.hash(include_body) == p_full_src.source.hash(include_body)

    if preview_first:
        assert preview.to_values("a") == [1]
        assert full.to_values("a") == [1, 2, 3]
    else:
        assert full.to_values("a") == [1, 2, 3]
        assert preview.to_values("a") == [1]


@pytest.mark.parametrize(
    "run,expected,columns",
    [
        pytest.param(
            lambda c: c.to_list("c", "a"),
            [(100, 3), (200, 2), (300, 1), (400, 1)],
            ["a", "c"],
            id="to_list",
        ),
        pytest.param(
            lambda c: c.select("a").filter(C("b") > 10).to_values("a"),
            [3, 2],
            ["a", "b"],
            id="select_then_filter",
        ),
        pytest.param(
            lambda c: (
                c.select("a", "b").map(x=lambda a: a + 1, output=int).to_values("x")
            ),
            [4, 3, 2, 2],
            ["a", "b"],
            id="select_then_map",
        ),
        pytest.param(
            lambda c: c.select("a").save("narrow").to_values("a"),
            [3, 2, 1, 1],
            ["a"],
            id="save_of_a_selection",
        ),
        pytest.param(
            lambda c: c.select_except("c").to_values("a"),
            [3, 2, 1, 1],
            ["a", "b"],
            id="select_except",
        ),
        pytest.param(
            lambda c: sorted(
                c.group_by(b=func.count(), partition_by="a")
                .filter(C("b") > 0)
                .to_values("a")
            ),
            [1, 2, 3],
            ["a"],
            id="filter_on_group_by_output",
        ),
        pytest.param(
            lambda c: c.select("a", "sys.rand").to_values("a"),
            [3, 2, 1, 1],
            ["a"],
            id="select_with_sys_rand",
        ),
        pytest.param(
            lambda c: c.mutate(d=C("b") + 1).select("a", "d").to_list("a", "d"),
            [(3, 31), (2, 21), (1, 11), (1, 11)],
            ["a", "b"],
            id="mutate_then_select",
        ),
        pytest.param(
            lambda c: sorted(
                c.group_by(total=func.sum("b"), partition_by="a")
                .save("grouped")
                .to_list("a", "total")
            ),
            [(1, 20), (2, 20), (3, 30)],
            ["a", "b"],
            id="group_by",
        ),
        pytest.param(
            lambda c: sorted(
                c.agg(
                    lambda b: [(sum(b),)],
                    params=["b"],
                    partition_by="a",
                    output={"total": int},
                ).to_values("total")
            ),
            [20, 20, 30],
            ["a", "b"],
            id="agg_partition_by",
        ),
        pytest.param(
            lambda c: c.filter(C("b") > 10).count(),
            2,
            ["b"],
            id="filter_then_count",
        ),
        pytest.param(
            lambda c: c.select("a").order_by(C("b")).limit(2).to_values("a"),
            [1, 1],
            ["a", "b"],
            id="select_then_order_by_dropped_column",
        ),
        pytest.param(
            lambda c: (
                c.select("a").mutate(c=C("a") + 1).filter(C("c") > 2).to_list("a", "c")
            ),
            [(3, 4), (2, 3)],
            ["a"],
            id="select_then_mutate_then_filter",
        ),
        pytest.param(
            lambda c: (
                c.select("a")
                .mutate(x=sqlalchemy.literal_column("a + 1", type_=Int64()))
                .to_values("x")
            ),
            [4, 3, 2, 2],
            ["a"],
            id="select_then_mutate_literal_column",
        ),
        pytest.param(
            lambda c: (
                c.setup(b=lambda: 100)
                .gen(lambda a, b: [(a + b,)], params=["a", "b"], output={"d": int})
                .to_values("d")
            ),
            [103, 102, 101, 101],
            ["a"],
            id="gen_with_setup_matching_column",
        ),
        pytest.param(
            lambda c: sorted(c._query.group_by([func.avg("b")], ["a"])),
            [(1, 10.0), (2, 20.0), (3, 30.0)],
            ["a", "b"],
            id="query_group_by_function",
        ),
    ],
)
def test_read_parquet_projects_columns_across_steps(
    rows_parquet, test_session, arrow_reads, run, expected, columns
):
    chain = dc.read_parquet(rows_parquet, session=test_session)
    full = dc.read_parquet(
        rows_parquet,
        output={"a": int, "b": int, "c": int},
        session=test_session,
    )
    assert run(chain) == expected
    assert arrow_reads == [columns]
    assert run(full) == expected


@pytest.mark.parametrize(
    "run,expected",
    [
        pytest.param(
            lambda c: c.save("saved").to_list("a", "b", "c"),
            [(3, 30, 100), (2, 20, 200), (1, 10, 300), (1, 10, 400)],
            id="save",
        ),
        pytest.param(
            lambda c: c.merge(c, on="c").to_values("a"),
            [3, 2, 1, 1],
            id="merge",
        ),
        pytest.param(
            lambda c: c.union(c).to_values("a"),
            [3, 2, 1, 1, 3, 2, 1, 1],
            id="union",
        ),
        pytest.param(
            lambda c: c.filter(
                sqlalchemy.literal_column('"b" > 10', type_=sqlalchemy.Boolean())
            ).to_values("a"),
            [3, 2],
            id="filter_literal_column",
        ),
    ],
)
def test_read_parquet_fallback_reads_all_columns(
    rows_parquet, test_session, arrow_reads, run, expected
):
    chain = dc.read_parquet(rows_parquet, session=test_session)
    full = dc.read_parquet(
        rows_parquet,
        output={"a": int, "b": int, "c": int},
        session=test_session,
    )
    assert run(chain) == run(full) == expected
    assert arrow_reads[0] == ["a", "b", "c"]


def test_map_after_read_parquet_runs_once_for_two_selections(
    rows_parquet, test_session, arrow_reads
):
    def run(chain):
        calls = iter(range(10))
        mapped = chain.map(lambda a: next(calls), output={"tag": int})
        return mapped.to_list("a", "tag"), mapped.to_list("a", "b", "tag")

    first, second = run(dc.read_parquet(rows_parquet, session=test_session))
    full_first, full_second = run(
        dc.read_parquet(
            rows_parquet,
            output={"a": int, "b": int, "c": int},
            session=test_session,
        )
    )
    assert first == full_first == [(3, 0), (2, 1), (1, 2), (1, 3)]
    assert second == full_second == [(3, 30, 0), (2, 20, 1), (1, 10, 2), (1, 10, 3)]
    assert arrow_reads == [["a", "b", "c"], ["a", "b", "c"]]


def test_read_parquet_shuffle_reads_all_columns(
    rows_parquet, test_session, arrow_reads
):
    shuffled = dc.read_parquet(rows_parquet, session=test_session).shuffle().limit(3)
    assert [
        (a, b)
        for (a,), (b,) in zip(shuffled.to_list("a"), shuffled.to_list("b"), strict=True)
    ] == shuffled.to_list("a", "b")
    assert arrow_reads == [["a", "b", "c"]]


def test_parse_tabular_delta_reads_all_columns(rows_parquet, test_session, arrow_reads):
    dc.read_storage(rows_parquet, session=test_session).save("files")

    def read(**kwargs):
        return (
            dc.read_dataset(
                "files",
                delta=True,
                delta_on="file.path",
                delta_result_on="source.file.path",
                session=test_session,
            )
            .parse_tabular(**kwargs)
            .to_values("a")
        )

    assert read() == read(output={"a": int, "b": int, "c": int}) == [3, 2, 1, 1]
    assert arrow_reads[0] == ["a", "b", "c"]


def test_read_parquet_zero_column_count(tmp_dir, test_session):
    path = tmp_dir / "empty_cols.parquet"
    pq.write_table(pa.table({}), path)
    assert dc.read_parquet(path.as_uri(), session=test_session).count() == 0


def test_count_skips_model_columns_containing_binary(
    tmp_dir, test_session, arrow_reads
):
    class Pair(DataModel):
        name: str
        raw: bytes

    dc.read_values(pair=[Pair(name="a", raw=b"blob")], session=test_session).to_parquet(
        path := tmp_dir / "pair.parquet"
    )
    assert dc.read_parquet(path, session=test_session).count() == 1
    assert arrow_reads == [[]]


def test_filter_batches_with_empty_projection(tmp_path):
    path = tmp_path / "rows.parquet"
    pq.write_table(pa.table({"key": [1, 2, 1], "blob": [b"a", b"b", b"c"]}), path)
    [(indices, batch)] = arrow.filter_batches(
        pa.dataset.dataset(path),
        pa.compute.field("key") == 1,
        ["key"],
        columns=[],
        batch_size=3,
    )
    assert indices.to_pylist() == [0, 2]
    assert batch.num_rows == 2
    assert batch.num_columns == 0


@pytest.mark.skipif(os.sep != "/", reason="backslash is a path separator")
def test_to_parquet_keeps_trailing_backslash(tmp_path, test_session):
    chain = dc.read_values(x=[1], session=test_session)
    with pytest.raises(ValueError, match="Unsupported Parquet target extension"):
        chain.to_parquet(tmp_path / "rows.parquet\\")
    path = tmp_path / "rows\\"
    (part,) = chain.to_parquet(path)
    assert Path(part.get_fs_path()).parent == path
    assert pq.read_table(path).to_pydict() == {"x": [1]}


def test_filter_between_on_values(test_session):
    chain = dc.read_values(x=[1, 2, 3, 4], session=test_session)
    assert chain.filter(C("x").between(2, 3)).order_by("x").to_values("x") == [2, 3]
    assert chain.filter(~C("x").between(2, 3)).order_by("x").to_values("x") == [1, 4]


def test_read_parquet_filter_prunes_row_groups_and_streams_payload(
    tmp_dir, test_session, mocker, monkeypatch
):
    path = tmp_dir / "multi_rg.parquet"
    table = pa.table(
        {
            "a": [1, 2, 10, 20, 100, 200, 100, 100, 200, 100, 100, 100],
            "b": [10, 20, 10, 70, 50, 60, 50, 50, 60, 50, 50, 50],
            "payload": [f"p{i}" for i in range(12)],
        }
    )
    with pq.ParquetWriter(path, table.schema) as writer:
        writer.write_table(table.slice(0, 2))  # rg 0: pruned by stats (a < 10)
        writer.write_table(table.slice(2, 2))  # rg 1: passes stats, 0 hits for b == 60
        writer.write_table(table.slice(4, 8))  # rg 2: 8 rows, hits at pos 1 and 4

    monkeypatch.setattr(ArrowGenerator, "DEFAULT_BATCH_SIZE", 2)
    monkeypatch.setattr(arrow, "SMALL_ROW_GROUP_BYTES", 0)
    scan_rest = mocker.spy(arrow, "_scan_group_rest")
    res = (
        dc.read_parquet(
            path.as_uri(), session=test_session, settings={"native_scan": "off"}
        )
        .filter((C("a") >= 10) & (C("b") == 60))
        .select("payload", "source.index")
        .to_list("payload", "source.index")
    )
    assert sorted(res) == [("p5", 5), ("p8", 8)]
    assert scan_rest.call_count == 1


def test_read_parquet_filter_coalesces_remaining_row_groups_after_two_match(
    tmp_dir, test_session, mocker, monkeypatch
):
    path = tmp_dir / "seven_rg.parquet"
    table = pa.table(
        {
            # rg 0 and rg 1 match (1); rg 2..5 (4-group window) and rg 6 have 0s
            # alongside 2s so statistics keep all 7 groups for C("a") == 1.
            "a": [1, 0, 1, 0, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2],
            "payload": [f"p{i}" for i in range(14)],
        }
    )
    pq.write_table(table, path, row_group_size=2)
    monkeypatch.setattr(arrow, "SMALL_ROW_GROUP_BYTES", 0)
    scan_spy = mocker.spy(arrow, "_scan_groups")
    rest_spy = mocker.spy(arrow, "_scan_group_rest")

    chain = dc.read_parquet(
        path.as_uri(), session=test_session, settings={"native_scan": "off"}
    )
    res = (
        chain.filter(C("a") == 1)
        .select("payload", "source.index")
        .to_list("payload", "source.index")
    )
    assert sorted(res) == [("p0", 0), ("p2", 2)]
    # rg 0 and rg 1 use _scan_group_rest; rg 2..5 use one 4-group _scan_groups
    # window (0 hits -> resets matched=0); rg 6 probes filter column only (0 hits).
    assert rest_spy.call_count == 2
    assert scan_spy.call_count == 1

    all_res = (
        chain.filter(C("a") >= 0)
        .select("payload", "source.index")
        .to_list("payload", "source.index")
    )
    assert len(all_res) == 14
    # rg 0 and rg 1 use _scan_group_rest; rg 2..5 and rg 6 use two _scan_groups windows.
    assert rest_spy.call_count == 4
    assert scan_spy.call_count == 3


@pytest.fixture
def arrow_rows(monkeypatch):
    monkeypatch.setenv("DATACHAIN_NATIVE_SCAN", "off")
    rows = []
    for name in ("read_batches", "filter_batches"):
        fn = getattr(arrow, name)

        def record(ds, *args, _fn=fn, **kw):
            total = 0
            for idx, batch in _fn(ds, *args, **kw):
                total += batch.num_rows
                yield idx, batch
            rows.append(total)

        monkeypatch.setattr(arrow, name, record)
    return rows


def test_read_parquet_filter_without_select_preserves_source_index_and_all_columns(
    tmp_dir, test_session, arrow_rows
):
    path = tmp_dir / "rg.parquet"
    table = pa.table(
        {
            "id": [10, 20, 30, 40],
            "text": ["w0", "w1", "w2", "w3"],
        }
    )
    pq.write_table(table, path, row_group_size=2)

    chain = dc.read_parquet(path.as_uri(), session=test_session).filter(C("id") == 30)
    ((source, i, text),) = chain.to_list("source", "id", "text")
    assert arrow_rows == [1]
    assert (source.index, i, text) == (2, 30, "w2")
    assert source.read() == {"id": 30, "text": "w2"}


def test_parse_tabular_nrows_zero_with_a_filter_reads_nothing(
    rows_parquet, test_session
):
    chain = dc.read_storage(rows_parquet, session=test_session).parse_tabular(
        format="parquet", nrows=0, source=False
    )
    assert chain.filter(C("a") == 2).to_values("a") == []


def test_read_parquet_filter_with_nested_column_preserves_source_index(
    tmp_dir, test_session
):
    path = tmp_dir / "nested_filter.parquet"
    pq.write_table(
        pa.table({"a": [10, 20, 30], "nested": [{"x": 1}, {"x": 2}, {"x": 3}]}),
        path,
    )
    res = (
        dc.read_parquet(path.as_uri(), session=test_session)
        .filter(C("a") == 20)
        .to_list("source.index", "a", "nested.x")
    )
    assert res == [(1, 20, 2)]


def test_read_parquet_filter_skips_empty_file(tmp_dir, test_session):
    empty = pa.table({"id": pa.array([], pa.int64()), "x": pa.array([], pa.int64())})
    pq.write_table(empty, tmp_dir / "a.parquet")
    pq.write_table(pa.table({"id": [1, 2], "x": [7, 8]}), tmp_dir / "b.parquet")
    chain = dc.read_parquet(tmp_dir.as_uri() + "/", session=test_session)
    assert chain.filter(C("x") == 7).to_values("id") == [1]


@pytest.mark.parametrize(
    "predicate,expected_a,expected_indices",
    [
        (C("a") == 2, [2], [1]),
        (C("a") != 1, [3, 2], [0, 1]),
        (C("a") < 2, [1, 1], [2, 3]),
        (C("a") <= 2, [2, 1, 1], [1, 2, 3]),
        (C("a") > 1, [3, 2], [0, 1]),
        (C("a") >= 2, [3, 2], [0, 1]),
        ((C("a") == 1) & (C("c") == 400), [1], [3]),
        ((C("a") == 3) | (C("c") == 400), [3, 1], [0, 3]),
        (~(C("a") == 1), [3, 2], [0, 1]),
        (~((C("a") == 1) | (C("a") == 2)), [3], [0]),
        (C("a").in_([2, 3]), [3, 2], [0, 1]),
        (C("a").not_in([1, 2]), [3], [0]),
        (~C("a").in_([1, 2]), [3], [0]),
        (C("a").between(2, 3), [3, 2], [0, 1]),
        (~C("a").between(2, 3), [1, 1], [2, 3]),
    ],
)
def test_read_parquet_filter_pushdown_operators(
    rows_parquet,
    test_session,
    predicate,
    expected_a,
    expected_indices,
):
    chain = dc.read_parquet(rows_parquet, session=test_session)
    full = dc.read_parquet(
        rows_parquet,
        output={"a": int, "b": int, "c": int},
        session=test_session,
    )
    expected = list(zip(expected_a, expected_indices, strict=True))
    assert (
        chain.filter(predicate).to_list("a", "source.index")
        == full.filter(predicate).to_list("a", "source.index")
        == expected
    )


@pytest.fixture
def nulls_parquet(tmp_dir):
    path = tmp_dir / "nulls.parquet"
    pq.write_table(
        pa.table(
            {
                "id": [0, 1, 2, 3],
                "x": pa.array([10, None, 20, 30], type=pa.int64()),
                "s": pa.array(["a", None, "b", "c"], type=pa.large_string()),
                "flag": pa.array([True, None, False, True], type=pa.bool_()),
                "cat": pa.array(["k1", None, "k2", "k1"]).dictionary_encode(),
            }
        ),
        path,
    )
    return path.as_uri()


@pytest.mark.parametrize(
    "predicate,expected",
    [
        pytest.param(C("x").is_(None), [1], id="is_none"),
        pytest.param(C("x").is_not(None), [0, 2, 3], id="is_not_none"),
        pytest.param(C("x").in_([10, 30]), [0, 3], id="in"),
        pytest.param(C("x").not_in([10, 30]), [2], id="not_in"),
        pytest.param(~C("x").in_([10, 20]), [3], id="not_in_expr"),
        pytest.param(
            (C("x").not_in([10, 30])) | C("x").is_(None),
            [1, 2],
            id="not_in_or_is_none",
        ),
        pytest.param(C("s") == "b", [2], id="large_string_eq"),
        pytest.param(C("cat") == "k2", [2], id="dictionary_eq"),
        pytest.param(C("flag"), [0, 3], id="bool_col"),
    ],
)
def test_read_parquet_filter_pushdown_nulls_and_booleans(
    nulls_parquet, test_session, predicate, expected
):
    chain = dc.read_parquet(nulls_parquet, session=test_session)
    full = dc.read_parquet(
        nulls_parquet,
        output={
            "id": int,
            "x": int | None,
            "s": str | None,
            "flag": bool | None,
            "cat": str | None,
        },
        session=test_session,
    )
    assert (
        chain.filter(predicate).to_values("id")
        == full.filter(predicate).to_values("id")
        == expected
    )


@pytest.mark.parametrize(
    "predicate,expected",
    [
        pytest.param(C("cat").is_(None) | (C("id") == 0), [0, 1, 4, 5], id="some_null"),
        pytest.param(C("an").is_(None), list(range(8)), id="all_null"),
    ],
)
def test_read_parquet_filter_is_none_on_dictionary_column_keeps_null_row_groups(
    tmp_dir, test_session, predicate, expected
):
    path = tmp_dir / "dict.parquet"
    cat = ["k1", None, "k2", "k1", None, None, "k3", "k3"]
    pq.write_table(
        pa.table(
            {
                "id": list(range(8)),
                "cat": pa.array(cat).dictionary_encode(),
                "an": pa.array([None] * 8, type=pa.string()).dictionary_encode(),
            }
        ),
        path,
        row_group_size=2,
    )
    chain = dc.read_parquet(path.as_uri(), session=test_session)
    assert sorted(chain.filter(predicate).to_values("id")) == expected


@skip_if_not_sqlite
def test_read_parquet_filter_pushdown_boolean_is_true_and_false(
    nulls_parquet, test_session
):
    # ClickHouse evaluates IS NOT TRUE on nullable UInt8 without matching NULL.
    chain = dc.read_parquet(nulls_parquet, session=test_session)
    full = dc.read_parquet(
        nulls_parquet,
        output={
            "id": int,
            "x": int | None,
            "s": str | None,
            "flag": bool | None,
            "cat": str | None,
        },
        session=test_session,
    )
    for predicate, expected in (
        (C("flag").is_(False), [2]),
        (C("flag").is_not(True), [1, 2]),
        (~(C("flag").is_(True) & (C("id") < 2)), [1, 2, 3]),
    ):
        assert (
            chain.filter(predicate).to_values("id")
            == full.filter(predicate).to_values("id")
            == expected
        )


def test_read_parquet_filter_leaves_named_bind_to_sql(rows_parquet, test_session):
    chain = dc.read_parquet(rows_parquet, session=test_session)
    # every parameter of one name takes the last value at execution
    first, last = sqlalchemy.bindparam("a", 3), sqlalchemy.bindparam("a", 2)
    assert chain.filter(C("a") == first, C("a") == last).to_values("b") == [20]


def test_read_parquet_filter_across_select_and_order_by(
    rows_parquet, test_session, arrow_rows
):
    chain = dc.read_parquet(rows_parquet, session=test_session)
    assert chain.select("a", "b").filter(C("a") == 3).to_list("a", "b") == [(3, 30)]
    assert chain.order_by("b").filter(C("b") == 20).to_list("a", "b") == [(2, 20)]
    res = (
        chain.select("a", "b")
        .order_by("b")
        .filter(C("a") < 3)
        .filter(C("b") >= 20)
        .to_list("a", "b")
    )
    assert res == [(2, 20)]
    assert arrow_rows == [1, 1, 1]
    grouped = (
        chain.filter(C("a") > 1)
        .group_by(n=dc.func.count(), partition_by="a")
        .order_by("a")
        .to_list("a", "n")
    )
    assert grouped == [(2, 1), (3, 1)]


def test_read_parquet_filter_does_not_push_across_limit_or_mutate(
    rows_parquet, test_session
):
    chain = dc.read_parquet(rows_parquet, session=test_session)
    assert chain.filter((C("a") == 1) & (C("c") + 1 > 350)).select(
        "c", "source.index"
    ).to_list("c", "source.index") == [(400, 3)]
    assert chain.limit(1).filter(C("a") == 2).to_values("a") == []
    assert chain.mutate(a=C("a") + 10).filter(C("a") == 12).to_values("a") == [12]
    assert [
        r[0] for r in chain._query.select(a=C("a") + 1).select("a").filter(C("a") == 2)
    ] == [2, 2]
    assert [
        r[0] for r in chain._query.select(a=C("b")).select("a").filter(C("a") == 20)
    ] == [20]


def test_read_parquet_filter_skips_nullable_field_with_non_optional_output():
    from datachain.lib.arrow_filter import filter_fields, to_arrow_filter

    nullable_schema = pa.schema([pa.field("x", pa.int64(), nullable=True)])
    non_null_schema = pa.schema([pa.field("x", pa.int64(), nullable=False)])

    def pushed(schema, output, expr=None):
        return to_arrow_filter(
            [C("x") == 0 if expr is None else expr], filter_fields(schema, output)
        )

    assert pushed(nullable_schema, {"x": int}) is None
    assert pushed(nullable_schema, {"x": int | None}) is not None
    assert pushed(non_null_schema, {"x": int}) is not None
    assert pushed(non_null_schema, {"x": int}, C("x") < 2**64) is None
    assert pushed(non_null_schema, {"x": int}, C("x") < 2**40) is not None


_UUID = "12345678-1234-5678-1234-567812345678"


@pytest.mark.parametrize(
    "rows,bind",
    [
        ([2**53, 1], sqlalchemy.literal(2**53 + 1, sqlalchemy.Float())),
        ([2**53, 1], sqlalchemy.literal(2**53 + 1, sqlalchemy.Numeric())),
        (
            [_UUID.replace("-", ""), "x"],
            sqlalchemy.literal(
                _UUID, sqlalchemy.Uuid(as_uuid=False), literal_execute=True
            ),
        ),
        (
            [_UUID.replace("-", ""), _UUID],
            sqlalchemy.literal(
                _UUID,
                sqlalchemy.String().with_variant(
                    sqlalchemy.Uuid(as_uuid=False), "sqlite"
                ),
                literal_execute=True,
            ),
        ),
        (
            [b"a", b"b"],
            sqlalchemy.literal(b"a", sqlalchemy.LargeBinary(), literal_execute=True),
        ),
    ],
)
def test_read_parquet_filter_skips_bind_whose_type_converts_value(
    rows, bind, tmp_dir, test_session, monkeypatch
):
    pq.write_table(pa.table({"q": rows}), path := tmp_dir / "q.parquet")
    chain = dc.read_parquet(path.as_uri(), session=test_session)
    in_bind = sqlalchemy.bindparam(
        None,
        [bind.value],
        type_=bind.type,
        expanding=True,
        literal_execute=bind.literal_execute,
    )
    exprs = (
        C("q") == bind,
        C("q") != bind,
        C("q").in_(in_bind),
        C("q").not_in(in_bind),
        C("q").between(bind, bind),
    )
    pushed = [chain.filter(e).to_values("q") for e in exprs]
    monkeypatch.setattr(arrow, "to_arrow_filter", lambda *a, **k: None)
    assert pushed == [chain.filter(e).to_values("q") for e in exprs]


@skip_if_not_sqlite
def test_read_parquet_filter_unpushable_types_fall_back_to_sql(tmp_dir, test_session):
    path = tmp_dir / "floats.parquet"
    pq.write_table(
        pa.table(
            {
                "id": [0, 1, 2, 3],
                "f": [1.5, 0.5, float("nan"), None],
                "s": ["0", "5", "9", "9"],
                "n": pa.nulls(4),
                "u": pa.array([0, 1, 2, 3], type=pa.uint64()),
            }
        ),
        path,
    )
    chain = dc.read_parquet(path.as_uri(), session=test_session)
    # DuckDB preserves IEEE 754 NaN (NaN != 1.5 is True, NaN IS NULL is False).
    assert chain.filter(C("f") != 1.5).to_values("id") == [1, 2]
    assert chain.filter(~((C("id") == 0) | (C("f") == 0.5))).to_values("id") == [2]
    assert chain.filter((C("id") == 0) | (C("f") == 0.5)).to_values("id") == [0, 1]
    assert chain.filter(C("f").is_(None)).to_values("id") == [3]
    assert chain.filter(C("id").not_in([0, 1.5])).to_values("id") == [1, 2, 3]
    assert chain.filter(C("id").in_([1, "2"])).to_values("id") == [1, 2]
    assert chain.filter(C("id").between(0, 1.5)).to_values("id") == [0, 1]
    assert chain.filter(C("id").between(0, "2")).to_values("id") == [0, 1, 2]
    assert chain.filter(C("id") == True).to_values("id") == [1]  # noqa: E712
    assert chain.filter(C("id") > "5").to_values("id") == []
    assert chain.filter(C("s") == 5).to_values("id") == [1]
    assert chain.filter(C("n").in_(["foo"])).to_values("id") == []
    assert chain.filter(C("u") > -1).to_values("id") == [0, 1, 2, 3]


def test_read_parquet_filter_on_blank_column_name(tmp_dir, test_session):
    blank = tmp_dir / "blank.parquet"
    pq.write_table(pa.table({"": [0, 1, 2], "n": [10, 11, 12]}), blank)
    res = (
        dc.read_parquet(blank.as_uri(), session=test_session)
        .filter(C("c0") == 1)
        .to_list("source.index", "c0", "n")
    )
    assert res == [(1, 1, 11)]


def test_read_parquet_filter_on_column_missing_in_one_file(tmp_dir, test_session):
    drift_dir = tmp_dir / "drift"
    drift_dir.mkdir()
    pq.write_table(
        pa.table({"a": [0, 1, 2, 3]}), drift_dir / "f1.parquet", row_group_size=2
    )
    pq.write_table(
        pa.table({"a": [1, 2, 3, 4], "extra": ["w", "x", "y", "z"]}),
        drift_dir / "f2.parquet",
        row_group_size=2,
    )
    drift = dc.read_parquet(drift_dir.as_uri(), session=test_session)
    assert drift.filter(C("extra").is_(None) & (C("a") == 2)).to_list(
        "source.index", "a", "extra"
    ) == [(2, 2, None)]


def test_read_parquet_cached_hive_partitioning(tmp_dir, test_session):
    part_dir = tmp_dir / "hive" / "year=2024"
    part_dir.mkdir(parents=True)
    file_path = part_dir / "x.parquet"
    pq.write_table(pa.table({"a": [1, 2]}), file_path)
    for uri in (
        (tmp_dir / "hive").as_uri(),
        file_path.as_uri().replace("%3D", "="),
    ):
        for _ in range(2):
            chain = dc.read_parquet(uri, session=test_session, settings={"cache": True})
            rows = chain.to_list("source", "a", "year")
            assert [(a, y) for _, a, y in rows] == [(1, 2024), (2, 2024)]
            assert rows[0][0].read() == {"a": 1, "year": 2024}


@pytest.mark.parametrize(
    "uri,ext",
    [
        ("s3://bucket.v1/runs/v1.0/", ""),
        ("gs://bucket/reports/data.PARQUET", ".parquet"),
        ("az://bucket/data.PQ/", ".pq"),
        ("hf://datasets/org/repo/part.CSV", ".csv"),
        ("file:///C:/data.tsv", ".tsv"),
        ("cats.LANCE/", ".lance"),
        ("runs/data.é", ""),
    ],
)
def test_target_ext(uri, ext):
    assert target_ext(uri) == ext


@pytest.mark.parametrize(
    "name",
    [
        "out/shards",
        "runs/2026.12",
        ".hidden",
        pytest.param(
            "foo.",
            marks=pytest.mark.skipif(
                os.name == "nt",
                reason="Windows strips trailing dots from directory names",
            ),
        ),
        "runs/v1.0",
    ],
)
def test_to_parquet_directory_path(tmp_dir, test_session, name):
    path = tmp_dir / name
    chain = dc.read_values(id=[1, 2], session=test_session)
    files = chain.to_parquet(path)
    assert isinstance(files, list)
    (part,) = files
    assert isinstance(part, File) and Path(part.get_fs_path()).parent == path
    assert pq.read_table(path)["id"].to_pylist() == [1, 2]


def test_windows_export_targets(monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(sys, "platform", "win32")
        mp.setattr(os, "name", "nt")
        mp.setattr(os, "sep", "\\")
        mp.setattr(os, "path", ntpath)
        mp.setattr("datachain.fs.utils.Path", PureWindowsPath)
        mp.setattr("datachain.lib.file.Path", PureWindowsPath)
        for uri in ("C:\\out.parquet", "file:///C:/out.parquet"):
            assert FileClient.split_url(uri) == ("C:/", "out.parquet")
            assert target_file(uri).get_fs_path() == "C:/out.parquet"
        uri = r"file:///C:\a.b\runs"
        assert target_ext(uri) == ""
        assert target_file(uri, dirs=True).get_fs_path() == "C:/a.b/runs"
        assert target_file("C:\\var\\..\\out.parquet").get_fs_path() == "C:/out.parquet"
        for uri in (
            "C:\\",
            "file:///C:/",
            "file:///C:/var/../out.parquet",
            "file:///C:/var\\..\\out.parquet",
        ):
            with pytest.raises(ValueError, match="Invalid write target"):
                target_file(uri, dirs=True)
        for uri in ("C:\\", "file:///C:/"):
            assert is_dir_target(uri)
        with pytest.raises(ValueError, match="drive letter"):
            target_file("file:///tmp/out")
        assert is_dir_target("out.parquet\\")
        assert not is_dir_target("s3://bucket/shards\\")


@pytest.mark.parametrize(
    "options,groups",
    [
        ({}, [1, 1, 1]),
        ({"max_rows_per_group": 1}, [1, 2, 2]),
    ],
)
def test_partitioned_parquet_file_and_row_group_limits(
    tmp_dir, test_session, options, groups
):
    chain = dc.read_values(id=list(range(5)), grp=["a"] * 5, session=test_session)
    path = tmp_dir / "parts"
    files = chain.to_parquet(
        path,
        partition_cols=["grp"],
        max_rows_per_file=2,
        **options,
    )
    metadata = [pq.read_metadata(f.get_fs_path()) for f in files]
    assert sorted(m.num_rows for m in metadata) == [1, 2, 2]
    assert sorted(m.num_row_groups for m in metadata) == groups
    assert sorted(pq.read_table(path)["id"].to_pylist()) == list(range(5))


@pytest.mark.parametrize(
    "target,options,message",
    [
        ("out.csv", {}, "Unsupported Parquet target extension"),
        ("out.json", {}, "Unsupported Parquet target extension"),
        ("out.parquet/", {}, "Invalid write target"),
        ("out.parquet", {"partition_cols": ["grp"]}, "directory target"),
        ("out.parquet", {"max_rows_per_file": 1}, "directory target"),
        ("out.parquet", {"max_shard_bytes": 8}, "directory target"),
        (None, {"partition_cols": ["grp"]}, "directory target"),
        (None, {"mode": "create"}, "overwrite"),
        ("shards", {"max_shard_bytes": 8, "partition_cols": ["grp"]}, "partition_cols"),
        ("shards", {"mode": "create"}, "overwrite"),
        ("shards", {"max_rows_per_file": 0}, "max_rows_per_file"),
        ("shards", {"max_row_group_bytes": 0}, "max_row_group_bytes"),
        ("shards", {"max_row_group_bytes": True}, "max_row_group_bytes"),
        ("shards", {"max_shard_bytes": -1}, "max_shard_bytes"),
        ("shards", {"max_shard_bytes": 1.5}, "max_shard_bytes"),
        ("out.pq", {"mode": "invalid"}, "Unsupported write mode"),
        (
            "hf://datasets/org/repo/out.parquet",
            {"mode": "create"},
            "Unsupported storage",
        ),
    ],
)
def test_to_parquet_rejects_invalid_options(
    tmp_dir, test_session, target, options, message
):
    chain = dc.read_values(id=[1], grp=["a"], session=test_session)
    with pytest.raises(ValueError, match=message):
        chain.to_parquet(io.BytesIO() if target is None else target, **options)
    assert not (tmp_dir / "out.parquet").exists()
    assert not (tmp_dir / "shards").exists()


def test_to_parquet_directory_target_exists_as_file(tmp_dir, test_session):
    target = tmp_dir / "shards"
    target.write_bytes(b"previous")
    with pytest.raises(FileExistsError, match="Target exists and is a file") as caught:
        dc.read_values(x=[1], session=test_session).to_parquet(target)
    assert caught.value.filename == str(target)
    assert target.read_bytes() == b"previous"


def test_to_parquet_directory_shards(tmp_dir, test_session):
    class Pt(dc.DataModel):
        x: int

    chain = dc.read_values(
        id=list(range(5)),
        pt=[Pt(x=i) for i in range(5)],
        session=test_session,
    ).order_by("id")
    sharded_dir = tmp_dir / "shards"
    files = chain.to_parquet(f"{sharded_dir}/", chunk_size=2, max_rows_per_file=2)
    names = [Path(f.path).name for f in files]
    assert [n[:10] for n in names] == ["part-00000", "part-00001", "part-00002"]
    assert sorted(p.name for p in sharded_dir.iterdir()) == names
    assert [pq.read_metadata(sharded_dir / n).num_rows for n in names] == [2, 2, 1]
    read = dc.read_parquet(f"{sharded_dir}/", session=test_session).order_by("id")
    assert read.to_list("id", "pt") == [(i, Pt(x=i)) for i in range(5)]
    with pytest.raises((pa.ArrowInvalid, pa.ArrowTypeError)):
        write_parquet(
            File.at(sharded_dir, session=test_session),
            SignalSchema({"id": int}),
            [[[7, 8]], [["bad"]]],
            max_rows_per_file=1,
        )
    assert sorted(p.name for p in sharded_dir.iterdir()) == names


@pytest.mark.parametrize("limit,expected", [(26, [2, 1, 1, 2, 1]), (1024, [3, 3, 1])])
def test_parquet_row_groups_respect_byte_and_row_limits(test_session, limit, expected):
    texts = ["a", "b", "é", "x" * 200, "c", "d", "e"]
    chain = dc.read_values(
        id=list(range(7)), text=texts, session=test_session
    ).order_by("id")
    sink = io.BytesIO()
    assert chain.to_parquet(sink, chunk_size=3, max_row_group_bytes=limit) is None
    reader = pq.ParquetFile(sink)
    assert [
        reader.metadata.row_group(i).num_rows for i in range(reader.num_row_groups)
    ] == expected
    assert reader.read()["text"].to_pylist() == texts


@pytest.mark.parametrize("group_limit", [None, 1024])
def test_parquet_byte_bounded_shards_and_overwrite(tmp_dir, test_session, group_limit):
    texts = ["a", "b", "c", "d", "é" * 14, "é" * 12, "x" * 200, "e", "f", "g", "h"]
    chain = dc.read_values(
        id=list(range(len(texts))), text=texts, session=test_session
    ).order_by("id")
    target = tmp_dir / "out/shards"
    files = chain.to_parquet(
        target,
        chunk_size=2,
        max_rows_per_file=3,
        max_shard_bytes=60,
        max_row_group_bytes=group_limit,
    )
    assert isinstance(files, list) and all(isinstance(f, File) for f in files)
    for i, f in enumerate(files):
        assert re.fullmatch(rf"part-{i:05d}-[0-9a-f]{{12}}\.parquet", Path(f.path).name)
        assert f.size == Path(f.get_fs_path()).stat().st_size
    tables = [pq.read_table(f.get_fs_path()) for f in files]
    assert [t.num_rows for t in tables] == [3, 2, 1, 1, 3, 1]
    assert all(t.nbytes <= 60 for t in tables if t.num_rows > 1)
    assert pa.concat_tables(tables)["text"].to_pylist() == texts

    (empty,) = chain.limit(0).to_parquet(target, max_shard_bytes=60)
    assert list(target.iterdir()) == [Path(empty.get_fs_path())]
    assert empty.path not in {f.path for f in files}
    assert pq.read_table(empty.get_fs_path()).to_pydict() == {"id": [], "text": []}
    assert dc.read_parquet(target, session=test_session).count() == 0


def test_to_parquet_shards_cleanup_spares_siblings_and_new_parts(tmp_dir, test_session):
    chain = dc.read_values(id=[1, 2, 3], session=test_session)
    meta_dir, sibling = tmp_dir / "run[1]", tmp_dir / "run1"
    sibling.mkdir()
    (sibling / "part-00000-0123456789ab.parquet").write_bytes(b"x")
    chain.to_parquet(f"{meta_dir}/")
    (meta_dir / "part-archive.parquet").mkdir()
    (meta_dir / "part-backup.parquet").write_bytes(b"backup")
    orig = arrow_write._write_parquet_tables

    def concurrent_part(*args, **kwargs):
        (meta_dir / "part-00009-abcdef012345.parquet").write_bytes(b"x")
        return orig(*args, **kwargs)

    with patch.object(arrow_write, "_write_parquet_tables", concurrent_part):
        (new,) = chain.to_parquet(f"{meta_dir}/")
    assert sorted(p.name for p in meta_dir.iterdir()) == sorted(
        [
            Path(new.path).name,
            "part-00009-abcdef012345.parquet",
            "part-archive.parquet",
            "part-backup.parquet",
        ]
    )
    assert (meta_dir / "part-backup.parquet").read_bytes() == b"backup"
    assert pq.read_table(new.get_fs_path()).column("id").to_pylist() == [1, 2, 3]
    assert [p.name for p in sibling.iterdir()] == ["part-00000-0123456789ab.parquet"]


@pytest.mark.parametrize(
    "uri",
    [
        "/",
        "file:///",
        "file:///tmp/..",
        "file://out.parquet",
        "s3://",
        "s3://bucket",
        "s3://bucket//out.parquet",
        "s3://bucket/a/../out.parquet",
        "a\x00b.parquet",
        "",
        "..",
        "out/..",
    ],
)
def test_exports_reject_invalid_targets(test_session, uri):
    chain = dc.read_values(id=[1], session=test_session)
    for export in (
        target_ext,
        chain.to_parquet,
        chain.to_lance,
        chain.to_csv,
        chain.to_json,
    ):
        with pytest.raises(ValueError, match="Invalid write target"):
            export(uri)


def test_exports_allow_relative_dotdot_paths(tmp_dir, test_session, monkeypatch):
    sub = tmp_dir / "sub"
    sub.mkdir()
    monkeypatch.chdir(sub)
    chain = dc.read_values(id=[1, 2], session=test_session).order_by("id")
    cases = [
        (chain.to_csv, dc.read_csv, "../out.csv"),
        (chain.to_parquet, dc.read_parquet, "../out.parquet"),
        (chain.to_parquet, dc.read_parquet, "../data/out.parquet"),
    ]
    written = [(write(rel), read, rel) for write, read, rel in cases]
    for file, read, rel in written:
        expected = tmp_dir / rel.removeprefix("../")
        assert expected.is_file()
        assert Path(file.get_fs_path()).resolve() == expected.resolve()
        assert read(rel, session=test_session).order_by("id").to_values("id") == [1, 2]


def test_single_file_exports_reject_trailing_separator(tmp_dir, test_session):
    chain = dc.read_values(id=[1], session=test_session)
    report = tmp_dir / "report.csv"
    report.write_text("keep")
    exports = (chain.to_csv, chain.to_json, chain.to_jsonl)
    for export in (*exports, partial(chain.to_lance, table=False, mode="overwrite")):
        with pytest.raises(ValueError, match="Invalid write target"):
            export(f"{report}/")
    assert report.read_text() == "keep"


@pytest.mark.parametrize("layout", ["flat", "struct"])
def test_model_field_filter_prunes_row_groups(
    tmp_dir, test_session, monkeypatch, layout
):
    class Pt(dc.DataModel):
        x: int

    path = tmp_dir / "pts.parquet"
    dc.read_values(
        id=list(range(4)), pt=[Pt(x=i) for i in range(4)], session=test_session
    ).order_by("id").to_parquet(path, chunk_size=1)
    if layout == "struct":
        nest_parquet(path, row_group_size=1)
    assert pq.read_metadata(path).num_row_groups == 4
    assert ("pt" in pq.read_schema(path).names) == (layout == "struct")
    scanned = []
    orig = arrow._scan_groups

    def spy(frag, groups, *args):
        scanned.append(len(groups))
        return orig(frag, groups, *args)

    monkeypatch.setattr(arrow, "_scan_groups", spy)
    chain = dc.read_parquet(path, session=test_session).filter(C("pt.x") >= 2)
    assert sorted(chain.to_values("id")) == [2, 3]
    assert scanned == [2]


@pytest.mark.parametrize("layout", ["flat", "struct"])
def test_model_field_filter_probes_large_row_groups(
    tmp_dir, test_session, monkeypatch, mocker, layout
):
    class Pt(dc.DataModel):
        x: int
        y: str

    path = tmp_dir / "pts.parquet"
    dc.read_values(
        id=list(range(8)),
        pt=[Pt(x=i, y=f"y{i}") for i in range(8)],
        session=test_session,
    ).order_by("id").to_parquet(path, chunk_size=2)
    if layout == "struct":
        nest_parquet(path, row_group_size=2)
    monkeypatch.setattr(arrow, "SMALL_ROW_GROUP_BYTES", 0)
    probe = mocker.spy(arrow, "_probe_group")

    chain = dc.read_parquet(path, session=test_session).filter(C("pt.x") >= 5)
    assert sorted(chain.to_list("id", "pt.y")) == [(5, "y5"), (6, "y6"), (7, "y7")]
    assert probe.call_count == 2


@skip_if_not_sqlite
def test_to_parquet_writes_one_flat_column_per_leaf_for_every_target(
    tmp_dir, test_session
):
    class Pt(dc.DataModel):
        x: int
        tag: str = "t"

    chain = dc.read_values(
        id=[1, 2],
        pt=[Pt(x=1), Pt(x=2)],
        file=[File(source="s3://b", path=f"{i}.txt") for i in range(2)],
        pts=[[Pt(x=3)], []],
        meta=[{"k": 1}, {}],
        session=test_session,
    )
    written = [
        chain.to_parquet(tmp_dir / "one.parquet"),
        *chain.to_parquet(f"{tmp_dir}/shards/"),
        *chain.to_parquet(tmp_dir / "parts", partition_cols=["id"]),
    ]
    chain.save("pts", to=tmp_dir / "saved.parquet")
    assert len(written) == 4
    pts = pa.list_(pa.struct([("x", pa.int64()), ("tag", pa.string())]))
    for path in [*(f.get_fs_path() for f in written), tmp_dir / "saved.parquet"]:
        schema = pq.read_schema(path)
        types = {f.name: f.type for f in schema}
        assert schema.metadata[b"DataChain format version"] == b"2"
        assert {"pt.tag", "file.source", "file.path"} <= set(types)
        assert (types["pt.x"], types["meta"]) == (pa.int64(), pa.json_())
        assert types["pts"] == pts
        assert not any(map(pa.types.is_struct, schema.types))


def test_to_parquet_partition_by_model_field(tmp_dir, test_session):
    class Pt(dc.DataModel):
        x: int
        y: str

    out = tmp_dir / "by_x"
    chain = dc.read_values(
        id=[1, 2, 3],
        pt=[Pt(x=1, y="a"), Pt(x=2, y="b"), Pt(x=1, y="c")],
        session=test_session,
    )
    chain.to_parquet(f"{out}/", partition_cols=["pt.x"])
    assert sorted(p.name for p in out.iterdir()) == ["pt.x=1", "pt.x=2"]
    read = dc.read_parquet(f"{out}/", session=test_session)
    assert sorted(read.to_list("id", "pt.x", "pt.y")) == [
        (1, 1, "a"),
        (2, 2, "b"),
        (3, 1, "c"),
    ]

    for every in tmp_dir / "every", f"{tmp_dir}/every/":
        with pytest.raises(ValueError, match="partition_cols must leave"):
            chain.to_parquet(every, partition_cols=["id", "pt.x", "pt.y"])
    assert not (tmp_dir / "every").exists()


def test_list_of_models_that_need_json_stay_json(tmp_dir, test_session):
    from pydantic import ConfigDict

    from datachain.lib.signal_schema import SignalSchema

    b64 = ConfigDict(ser_json_bytes="base64", val_json_bytes="base64")

    class Extra(dc.DataModel):
        model_config = ConfigDict(extra="allow")
        x: int

    class B64(dc.DataModel):
        model_config = b64
        b: bytes

    schema = arrow_format.parquet_schema(
        SignalSchema({"e": list[Extra], "b": list[B64]})
    )
    assert all(isinstance(f.type, pa.JsonType) for f in schema)
    chain = dc.read_values(
        e=[[Extra(x=1, keep="k")]], b=[[B64(b=b"\xff")]], session=test_session
    )
    chain.to_parquet(pq_path := tmp_dir / "json_models.parquet")
    chain.to_lance(lance_path := tmp_dir / "json_models.lance")
    for read in (
        dc.read_parquet(pq_path, session=test_session),
        dc.read_lance(lance_path, session=test_session),
    ):
        ((e, b),) = read.to_list("e", "b")
        assert e[0].model_extra == {"keep": "k"}
        assert b[0].b == b"\xff"


def test_read_parquet_filter_on_json_column(tmp_dir, test_session):
    j = pa.array(['{"a":1}', '{"a":2}'], pa.json_())
    pq.write_table(pa.table({"id": [1, 2], "j": j}), path := tmp_dir / "j.parquet")
    chain = dc.read_parquet(path.as_uri(), session=test_session)
    assert chain.filter(C("j") == '{"a":2}').to_values("id") == [2]


class NestedItem(dc.DataModel):
    a: int
    b: str | None = None


class OuterItem(dc.DataModel):
    item: NestedItem


class LabelledFile(File):
    size: str = "10"  # type: ignore[assignment]


_OPT_CHUNKS = [[[1, 2], ["NestedItem", None], [None, None], ["x", None]]]


@pytest.mark.parametrize(
    "fmt,writer",
    [("parquet", write_parquet), ("lance", write_lance)],
)
@pytest.mark.parametrize(
    "schema_dict,chunks,field_match",
    [
        ({"id": int, "n": NestedItem}, [[[1, 2], [10, None], ["ok", None]]], r"n\.a"),
        ({"id": int, "outer": OuterItem}, [[[1], [None], ["ok"]]], r"outer\.item\.a"),
        ({"id": int, "maybe": NestedItem | None}, _OPT_CHUNKS, r"maybe\.a"),
    ],
)
def test_write_mode_create_rejects_required_nested_none_before_publish(
    tmp_dir, test_session, fmt, writer, schema_dict, chunks, field_match
):
    path = tmp_dir / f"bad.{fmt}"
    t, s = File.at(path, session=test_session), SignalSchema(schema_dict)
    with pytest.raises(ValueError, match=field_match):
        writer(t, s, chunks, mode="create", save=ExternalDatasetWrite())
    assert not path.exists()


def test_ordinary_export_non_int_file_size_and_mode_validation(tmp_dir, test_session):
    chain = dc.read_values(
        f=[LabelledFile(path="a", size="10")],
        output={"f": LabelledFile},
        session=test_session,
    )
    buf = io.BytesIO()
    assert chain.to_parquet(buf) is None
    f_pq = chain.to_parquet(tmp_dir / "l.parquet", partition_cols=[], mode="create")
    f_lance = chain.to_lance(tmp_dir / "labelled.lance", mode="create", table=False)
    assert buf.getvalue() and isinstance(f_pq, File)
    assert f_lance.size == (tmp_dir / "labelled.lance").stat().st_size

    s, t = (
        SignalSchema({"x": int}),
        File.at(tmp_dir / "m.parquet", session=test_session),
    )
    for bad_call in (
        lambda: write_parquet(t, s, [[[1]]], mode="invalid"),
        lambda: write_parquet(io.BytesIO(), s, [[[1]]], mode="create"),
        lambda: chain.to_parquet(
            tmp_dir / "parts", partition_cols=["f.path"], mode="create"
        ),
        lambda: chain.to_parquet("hf://datasets/org/repo/out.parquet", mode="create"),
    ):
        with pytest.raises(ValueError):
            bad_call()


@pytest.mark.parametrize(
    "ext,kw",
    [
        ("parquet", {}),
        ("parquet", {"mode": "create", "partition_cols": []}),
        ("lance", {"table": False, "mode": "overwrite"}),
        ("lance", {"table": False, "mode": "create"}),
        ("csv", {}),
        ("csv", {"mode": "create"}),
        ("json", {}),
        ("jsonl", {}),
    ],
)
def test_exporters_return_file_and_mode_create(tmp_dir, test_session, ext, kw):
    chain = dc.read_values(f=[LabelledFile(path="a", size="10")], session=test_session)
    dest = tmp_dir / ("out.PQ" if ext == "parquet" else f"out.{ext}")
    export = getattr(chain, f"to_{ext}")
    f = export(dest, **kw)
    assert isinstance(f, File) and f.path == dest.name
    assert Path(f.get_fs_path()) == dest
    assert f.size == dest.stat().st_size and f.etag
    if kw.get("mode") == "create":
        orig = dest.read_bytes()
        with pytest.raises(FileExistsError):
            export(dest, **kw)
        assert dest.read_bytes() == orig


def test_parquet_upload_error_closes_remote_stream(test_session):
    chain = dc.read_values(x=[1], session=test_session)
    stream = AbstractBufferedFile(None, "out.parquet", mode="wb")
    fs = SimpleNamespace(open=lambda *args: stream)
    with (
        patch.object(ClientS3, "fs", fs),
        patch.object(stream, "write", side_effect=OSError("upload failed")),
        patch.object(stream, "flush", wraps=stream.flush) as flush,
        patch.object(stream, "discard", side_effect=OSError) as discard,
        pytest.raises(OSError, match="upload failed"),
    ):
        chain.to_parquet("s3://bucket/out.parquet")
    discard.assert_called_once_with()
    flush.assert_not_called()
    assert stream.closed


def test_written_file_info_pins_upload_etag_when_head_denied():
    from types import SimpleNamespace

    from datachain.client.publish import written_file_info

    def deny(*args, **kwargs):
        raise PermissionError("HEAD denied")

    client = SimpleNamespace(uri="s3://bucket", get_file_info=deny)

    for ver_in, etag_in, exp_ver in (
        (None, '"deadbeef"', ""),
        ("v1", "deadbeef", "v1"),
    ):
        pinned = written_file_info(
            client, "a.parquet", 42, ver_in, is_save=True, expected_etag=etag_in
        )
        assert (
            pinned.source,
            pinned.path,
            pinned.size,
            pinned.etag,
            pinned.version,
        ) == ("s3://bucket", "a.parquet", 42, "deadbeef", exp_ver)

    with pytest.raises(PermissionError, match="HEAD denied"):
        written_file_info(client, "a.parquet", 42, is_save=True)


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [True], indirect=True)
def test_parquet_returns_written_file_when_head_denied(cloud_test_catalog_upload):
    ctc = cloud_test_catalog_upload
    chain = dc.read_values(x=[1, 2], session=ctc.session)
    path = "reports/export.parquet"
    uri = f"{ctc.src_uri}/{path}"
    with patch.object(ClientS3.FS_CLASS, "_info", side_effect=PermissionError):
        written = chain.to_parquet(uri, mode="create")
        with pytest.raises(FileExistsError):
            chain.to_parquet(uri, mode="create")
    payload = (ctc.src / path).read_bytes()
    assert isinstance(written, File)
    assert (written.source, written.path, written.size) == (
        ctc.src_uri,
        path,
        len(payload),
    )
    assert written.etag == ""
    assert written.version != ""
    dc.read_values(x=[3, 4], session=ctc.session).to_parquet(uri)
    assert written.read_bytes() == payload
    assert pq.read_table(io.BytesIO(payload))["x"].to_pylist() == [1, 2]


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
def test_sharded_parquet_on_write_only_s3(cloud_test_catalog_upload):
    ctc = cloud_test_catalog_upload
    chain = dc.read_values(x=[1, 2], session=ctc.session).order_by("x")
    with (
        patch.object(ClientS3.FS_CLASS, "_lsdir", side_effect=PermissionError) as ls,
        patch.object(ClientS3.FS_CLASS, "_info", side_effect=PermissionError),
    ):
        files = chain.to_parquet(f"{ctc.src_uri}/shards", max_rows_per_file=1)
    ls.assert_awaited()
    assert len(files) == 2
    for i, f in enumerate(files, 1):
        payload = f.read_bytes()
        assert f.parent == "shards" and f.size == len(payload)
        assert pq.read_table(io.BytesIO(payload))["x"].to_pylist() == [i]


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
@pytest.mark.parametrize(
    ("denial", "prefix"),
    [("head_denied", "a.b/out"), ("write_only", "fresh/out")],
)
def test_partitioned_parquet_on_restricted_s3(
    cloud_test_catalog_upload, denial, prefix
):
    ctc = cloud_test_catalog_upload
    chain = dc.read_values(x=[1, 2], p=["a", "b"], session=ctc.session)
    bucket_probes = {"head_bucket", "get_bucket_location", "create_bucket"}
    seen: list[str] = []
    if denial == "head_denied":
        deny = patch.object(ClientS3.FS_CLASS, "_info", side_effect=PermissionError)
    else:
        orig_call_s3 = ClientS3.FS_CLASS._call_s3

        async def guard(self, method, *args, **kwargs):
            seen.append(method)
            if method in bucket_probes | {"list_objects_v2", "head_object"}:
                raise PermissionError(method)
            return await orig_call_s3(self, method, *args, **kwargs)

        deny = patch.object(ClientS3.FS_CLASS, "_call_s3", guard)

    with deny:
        files = chain.to_parquet(f"{ctc.src_uri}/{prefix}", partition_cols=["p"])
    if denial == "write_only":
        assert not (bucket_probes & set(seen))
    assert {f.parent for f in files} == {f"{prefix}/p=a", f"{prefix}/p=b"}
    for f in files:
        payload = f.read_bytes()
        assert f.size == len(payload)
        if denial == "head_denied":
            assert f.version == f.etag == ""
        assert pq.read_table(io.BytesIO(payload))["x"].to_pylist() == [
            1 if f.parent.endswith("p=a") else 2
        ]


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
@pytest.mark.parametrize("error", [FileNotFoundError(), ConnectionError()])
def test_parquet_shard_head_error_preserves_previous_parts(
    cloud_test_catalog_upload, error
):
    ctc = cloud_test_catalog_upload
    chain = dc.read_values(x=[1, 2, 3], session=ctc.session)
    target = f"{ctc.src_uri}/shards"
    (old,) = chain.to_parquet(target)
    get_file_info = ClientS3.get_file_info

    def fail_second(client, path, version_id=None):
        if Path(path).name.startswith("part-00001-"):
            raise error
        return get_file_info(client, path, version_id=version_id)

    with (
        patch.object(ClientS3, "get_file_info", fail_second),
        pytest.raises(type(error)) as caught,
    ):
        chain.to_parquet(target, max_shard_bytes=8, max_row_group_bytes=1024)
    assert caught.value is error
    assert [p.name for p in (ctc.src / "shards").iterdir()] == [Path(old.path).name]
    assert pq.read_table(io.BytesIO(old.read_bytes()))["x"].to_pylist() == [1, 2, 3]


def test_partitioned_export_contracts(tmp_dir, test_session):
    def disk_files(d):
        return {p.relative_to(tmp_dir).as_posix() for p in d.rglob("*.parquet")}

    chain = dc.read_values(
        p=["a", "b", "a"], x=[1, 2, 3], session=test_session
    ).order_by("x")
    part_dir, visited, metas = tmp_dir / "parts", [], []
    with pytest.raises(ValueError, match="metadata_collector"):
        chain.to_parquet(
            part_dir,
            partition_cols=["p"],
            file_visitor=visited.append,
            metadata_collector=metas,
        )
    stale = part_dir / "p=a" / "stale.parquet"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"stale")
    parts = chain.to_parquet(
        part_dir,
        partition_cols=["p"],
        chunk_size=1,
        basename_template="part-{i}.parquet",
        existing_data_behavior="delete_matching",
        file_visitor=visited.append,
    )
    assert not stale.exists() and len(parts) == len(visited) == 3
    assert (
        {f.path for f in parts}
        == disk_files(part_dir)
        == {
            "parts/p=a/part-0.parquet",
            "parts/p=a/part-1-0.parquet",
            "parts/p=b/part-0.parquet",
        }
    )
    assert all(f.size > 0 and f.etag for f in parts)
    assert (
        chain.filter(dc.C("x") < 0).to_parquet(tmp_dir / "empty", partition_cols=["p"])
        == []
    )

    err_dir = tmp_dir / "parts_err"
    err_parts = chain.to_parquet(
        err_dir,
        partition_cols=["p"],
        chunk_size=1,
        basename_template="part-{i}.parquet",
        existing_data_behavior="error",
    )
    assert len(err_parts) == 3 and {f.path for f in err_parts} == disk_files(err_dir)
    with pytest.raises(pa.ArrowInvalid):
        chain.to_parquet(err_dir, partition_cols=["p"], existing_data_behavior="error")


@skip_if_not_sqlite
def test_save_target_validation_before_query_execution(
    tmp_dir, test_session, monkeypatch, mocker
):
    from datachain.lib.dc import save_external

    chain = dc.read_values(x=[1, 2], session=test_session)
    apply_spy = mocker.spy(DatasetQuery, "apply_steps")
    for kwargs, match in (
        ({"format": "parquet"}, "format requires 'to' to be specified"),
        ({"to": f"{tmp_dir}/trailing/", "format": "jsonl"}, "Unsupported save format"),
        ({"to": "/"}, "Invalid write target"),
        ({"to": "s3://bucket"}, "Invalid write target"),
        ({"to": "cats.lance/", "format": "csv"}, "does not match"),
        ({"to": "out.csv", "format": "tsv"}, "does not match"),
        ({"to": "out.pq", "format": "lance"}, "does not match"),
        ({"to": "out.parquet/"}, "cannot end in a slash"),
        ({"to": "out.tsv/"}, "cannot end in a slash"),
        ({"to": "out.parquet.gz"}, "Unsupported save target extension"),
        ({"to": "out.txt/", "format": "lance"}, "Unsupported save target extension"),
        ({"to": "gs://bkt/a#b.parquet"}, "GCS keys containing"),
        ({"to": "out.csv", "delimiter": "é"}, "delimiter"),
        ({"to": "out.parquet", "delimiter": ","}, "delimiter"),
        ({"to": "hf://datasets/org/repo/out.parquet"}, "Unsupported storage backend"),
        ({"to": "memory://bkt/out.parquet"}, "Unsupported storage backend"),
    ):
        with pytest.raises(DataChainParamsError, match=match):
            chain.save("bad_ds", **kwargs)
    for size in (0, -1, True, "bad"):
        with pytest.raises(
            DataChainParamsError, match="chunk_size must be a positive integer"
        ):
            chain.save("bad_ds", to="out.parquet", chunk_size=size)
    with monkeypatch.context() as m:
        resolve = mocker.Mock()
        m.setattr(save_external, "resolve_save_target", resolve)
        for to in (None, "gs://bkt/out.parquet"):
            for kw in ("overwrite", "table"):
                with pytest.raises(TypeError, match=kw):
                    chain.save("bad_ds", to=to, **{kw: True})
        resolve.assert_not_called()
    target = save_external.resolve_save_target(test_session, "s3://bucket/run:/", None)
    assert (target.file.source, target.file.path, target.format, target.kind) == (
        "s3://bucket",
        "run:",
        "parquet",
        "directory",
    )

    with monkeypatch.context() as m:
        gcs_client = test_session.catalog.get_client("gs://bkt", anon=True)

        async def _zonal(_b):
            return True

        m.setattr(gcs_client.fs, "_is_zonal_bucket", _zonal, raising=False)
        m.setattr(test_session.catalog, "get_client", lambda *a, **kw: gcs_client)
        with pytest.raises(DataChainParamsError, match="zonal buckets"):
            chain.save("bad_ds", to="gs://bkt/out.parquet")
    with monkeypatch.context() as m:
        m.setattr("datachain.lib.dc.utils.is_studio", lambda: True)
        for p in (tmp_dir / "studio_local.parquet", "studio_rel.parquet"):
            with pytest.raises(
                DataChainParamsError, match="Local storage is not supported"
            ):
                chain.save("bad_ds", to=p)
    assert apply_spy.call_count == 0
    with pytest.raises(DatasetNotFoundError):
        test_session.catalog.get_dataset(
            "bad_ds", versions=None, include_incomplete=True
        )


@skip_if_not_sqlite
def test_save_to_uppercase_file_uri(tmp_dir, test_session):
    path = tmp_dir / "out.parquet"
    uri = path.as_uri().replace("file://", "FILE://")
    dc.read_values(x=[1], session=test_session).save("ds", to=uri)
    assert pq.read_table(path)["x"].to_pylist() == [1]


@skip_if_not_sqlite
def test_save_checkpoint_reuse_warehouse_and_mixed_ancestry(
    tmp_dir, test_session, monkeypatch
):
    monkeypatch.setenv("DATACHAIN_IGNORE_CHECKPOINTS", "0")
    test_session.get_or_create_job()
    c = dc.read_values(x=[1, 2], session=test_session)
    assert (c.save("ckpt_mix").version, c.save("ckpt_mix").version) == (
        "1.0.0",
        "1.0.0",
    )
    v1_path, v2_path = tmp_dir / "v1.parquet", tmp_dir / "v2.parquet"
    ext1, ext2 = (
        c.save("ckpt_mix", to=v1_path),
        c.save("ckpt_mix", to=v2_path),
    )
    assert (ext1.version, ext2.version) == ("1.0.1", "1.0.2")
    assert (c.save("ckpt_mix").version, c.save("ckpt_mix").version) == (
        "1.0.0",
        "1.0.0",
    )
    assert c.save("ckpt_mix", to=v1_path).version == "1.0.1"
    ds = test_session.catalog.get_dataset("ckpt_mix", versions=["1.0.0", "1.0.1"])
    assert not ds.get_version("1.0.0").is_external
    assert ds.get_version("1.0.1").is_external


def _one_row(session, x, v):
    return dc.read_values(x=[x], v=[v], session=session)


def test_parquet_directory_overwrite_replaces_managed_files_only(tmp_dir, test_session):
    out = tmp_dir / "events"
    (first_file,) = _one_row(test_session, 1, 10).to_parquet(out, partition_cols=["x"])
    unrelated = [
        out / "other_table" / "x=1" / "y.parquet",
        out / "x=1" / "non_hive" / "keep.parquet",
        out / "x=1" / "notes.txt",
        out / "=bad" / "x.parquet",
        out / "manual.parquet",
        out / "part-backup.parquet",
    ]
    for path in unrelated:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"keep")
    old_shard = out / "part-00000-0123456789ab.parquet"
    old_shard.write_bytes(b"old-shard")

    # Partitioned overwrite replaces old Hive files and root shards, keeping unrelated.
    (second_file,) = _one_row(test_session, 2, 20).to_parquet(out, partition_cols=["x"])
    assert not Path(first_file.get_fs_path()).exists()
    assert not old_shard.exists()
    assert Path(second_file.get_fs_path()).exists()
    assert pq.read_table(second_file.get_fs_path()).to_pydict() == {"v": [20]}
    for path in unrelated:
        assert path.read_bytes() == b"keep"

    # Sharded overwrite cleans Hive partitions while preserving unrelated files.
    (new_shard,) = _one_row(test_session, 3, 30).to_parquet(out)
    assert not (out / "x=2").exists()
    assert not list((out / "x=1").glob("*.parquet"))
    assert pq.read_table(new_shard.get_fs_path()).to_pydict() == {"x": [3], "v": [30]}
    for path in unrelated:
        assert path.read_bytes() == b"keep"

    # End-to-end Hive overwrite, overwrite_or_ignore append, and empty overwrite.
    hive = tmp_dir / "hive"
    _one_row(test_session, 1, 10).to_parquet(hive, partition_cols=["x"])
    _one_row(test_session, 2, 20).to_parquet(hive, partition_cols=["x"])
    assert not (hive / "x=1").exists()
    assert dc.read_parquet(hive, update=True, session=test_session).to_list(
        "x", "v"
    ) == [(2, 20)]

    _one_row(test_session, 1, 10).to_parquet(
        hive, partition_cols=["x"], existing_data_behavior="overwrite_or_ignore"
    )
    assert sorted(
        dc.read_parquet(hive, update=True, session=test_session).to_list("x", "v")
    ) == [(1, 10), (2, 20)]

    assert (
        _one_row(test_session, 1, 10).limit(0).to_parquet(hive, partition_cols=["x"])
        == []
    )
    assert list(hive.rglob("*.parquet")) == []


def test_parquet_overwrite_propagates_delete_permission_error(
    tmp_dir, test_session, monkeypatch
):
    from fsspec.implementations.local import LocalFileSystem

    out = tmp_dir / "perm"
    _one_row(test_session, 1, 10).to_parquet(out, partition_cols=["x"])

    def deny_rm(self, path):
        raise PermissionError(f"delete denied: {path}")

    monkeypatch.setattr(LocalFileSystem, "rm_file", deny_rm)
    with pytest.raises(PermissionError, match="delete denied"):
        _one_row(test_session, 2, 20).to_parquet(out, partition_cols=["x"])
    with pytest.raises(PermissionError, match="delete denied"):
        _one_row(test_session, 3, 30).to_parquet(out)


@pytest.fixture
def three_columns(tmp_dir, test_session):
    path = tmp_dir / "rand_join.parquet"
    pq.write_table(
        pa.table({"id": [1, 2, 3], "payload": list("xyz"), "name": list("abc")}),
        path,
    )
    return dc.read_parquet(path.as_uri(), session=test_session)


@pytest.mark.parametrize(
    "join",
    [
        pytest.param(
            lambda c: c.merge(c.mutate(x=C("id") + 1), on="sys.rand", inner=True),
            id="chain_and_its_mutate",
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
            lambda c: c.select("id", "payload").merge(
                c.select("id", "name"), on="id", inner=True
            ),
            id="data_column",
        ),
    ],
)
def test_merge_on_sys_of_one_read(three_columns, join):
    rows = join(three_columns).to_list("id", "right_id")
    assert sorted(rows) == [(1, 1), (2, 2), (3, 3)]


def test_projected_read_has_its_own_pending_parts(rows_parquet, test_session):
    chain = dc.read_parquet(rows_parquet, session=test_session)
    reader = chain._query.steps[-1].udf.inner
    nar = reader.narrow(ReadRequest(frozenset({"a"})))
    assert nar is not None
    projected = nar.source
    assert projected._parts is not reader._parts
    assert projected._parts_lock is not reader._parts_lock


def test_row_generator_used_columns_includes_delta_key(test_session):
    dc.read_values(id=[1, 2], a=[10, 20], session=test_session).save("delta_src")
    chain = dc.read_dataset(
        "delta_src",
        delta=True,
        delta_on="id",
        delta_result_on="id",
        session=test_session,
    ).gen(lambda a: [(1, a + 1)], params=["a"], output={"id": int, "d": int})
    assert chain._query.steps[-1].used_columns() == {"a", "id"}


def test_read_parquet_filtered_read_numbers_only_the_rows_it_keeps(
    rows_parquet, test_session, arrow_rows
):
    chain = dc.read_parquet(rows_parquet, session=test_session)
    kept = chain.filter(C("a") < 3).filter(C("sys.id") <= 2)

    # sys values belong to the table a read writes, which has the rows a < 3
    assert sorted(kept.to_values("c")) == [200, 300]
    assert arrow_rows == [3]


def test_read_parquet_reads_a_file_without_the_filter_column_unfiltered(
    tmp_dir, test_session, arrow_rows
):
    schema = pa.schema([pa.field("x", pa.int64(), nullable=False), ("a", pa.int64())])
    (tmp_dir / "d").mkdir()
    pq.write_table(
        pa.table({"x": [0, 1], "a": [1, 2]}, schema=schema), tmp_dir / "d/a.parquet"
    )
    pq.write_table(pa.table({"a": [3, 4]}), tmp_dir / "d/b.parquet")
    chain = dc.read_parquet((tmp_dir / "d").as_uri(), session=test_session)

    chain.filter(C("x") == 0).to_values("a")

    # a file without `x` reads it as NULLs, which the warehouse may store as 0
    assert sorted(arrow_rows) == [1, 2]


def test_read_parquet_filters_a_hive_partition_column(
    tmp_dir, test_session, arrow_rows
):
    for year, a in ((2024, 1), (2025, 2)):
        (tmp_dir / "p" / f"year={year}").mkdir(parents=True)
        pq.write_table(
            pa.table({"a": [a]}), tmp_dir / "p" / f"year={year}" / "x.parquet"
        )
    chain = dc.read_parquet(
        (tmp_dir / "p").as_uri(), partitioning="hive", session=test_session
    )

    assert chain.filter(C("year") == 2025).to_values("a") == [2]
    assert sorted(arrow_rows) == [0, 1]  # 2024 read no rows


@pytest.mark.filterwarnings("ignore:SELECT statement has a cartesian product")
def test_read_parquet_pushes_no_filter_on_a_column_another_relation_selected(
    tmp_dir, test_session
):
    pq.write_table(pa.table({"x": [10, 20, 30]}), path := tmp_dir / "x.parquet")
    chain = dc.read_parquet(path.as_uri(), session=test_session)
    other = sqlalchemy.select(sqlalchemy.literal(20).label("x")).subquery()
    query = chain._query.select(other.c.x).select(C("x")).filter(C("x") == 20)
    assert [r["x"] for r in query.to_db_records()] == [20, 20, 20]


@skip_if_not_sqlite  # ClickHouse rejects the outer reference to `null`
def test_read_parquet_pushes_no_filter_across_an_unquoted_select(tmp_dir, test_session):
    pq.write_table(
        pa.table({"null": [10, 20], "id": [1, 2]}), path := tmp_dir / "x.parquet"
    )
    chain = dc.read_parquet(path.as_uri(), session=test_session)
    unquoted = sqlalchemy.column(quoted_name("null", False))  # SQL NULL
    query = (
        chain._query.select(unquoted, C("id"))
        .select(C("id"))
        .filter(C("null").is_(None))
    )
    assert sorted(r["id"] for r in query.to_db_records()) == [1, 2]


@pytest.mark.parametrize("negate", [False, True])
def test_read_parquet_pushes_a_between_through_filter(
    rows_parquet, test_session, arrow_rows, negate
):
    between = C("a").between(2, 3)
    chain = dc.read_parquet(rows_parquet, session=test_session)
    kept = chain.filter(~between if negate else between)
    assert sorted(kept.to_values("a")) == ([1, 1] if negate else [2, 3])
    assert arrow_rows == [2]


def test_read_parquet_filters_a_between_of_a_typed_column(rows_parquet, test_session):
    chain = dc.read_parquet(rows_parquet, session=test_session)
    assert sorted(chain.filter(C("a", Int64).between(2, 3)).to_values("a")) == [2, 3]


def test_read_parquet_pushes_no_filter_on_a_column_a_select_dropped(
    tmp_dir, test_session
):
    from datachain.query import pushdown

    pq.write_table(
        pa.table({"id": [1, 2], "select": ["a", "b"]}), path := tmp_dir / "s.parquet"
    )
    chain = dc.read_parquet(path.as_uri(), session=test_session)
    kept = (
        chain.select("id", "select")
        .select("id")
        .select("id")
        .filter(C("select").between("select", "select"))
    )
    req = pushdown.build_request(kept._query.steps, {"id", "select"})
    assert req is None or not req.terms
    with pytest.raises(Exception, match="select"):
        kept.to_values("id")


@pytest.mark.parametrize("fmt", ["parquet", "lance"])
def test_model_bytes_roundtrip_inside_and_outside_lists(tmp_path, test_session, fmt):
    class Payload(DataModel):
        raw: bytes

    class Envelope(DataModel):
        payload: Payload

    blob = Payload(raw=b"hello")
    chain = dc.read_values(
        items=[[Envelope(payload=blob)], []],
        single=[Payload(raw=b"\xff"), blob],
        output={"items": list[Envelope], "single": Payload},
        session=test_session,
    )
    path = tmp_path / f"bytes.{fmt}"
    getattr(chain, f"to_{fmt}")(path)
    read = getattr(dc, f"read_{fmt}")(path, session=test_session)
    assert read.order_by("source.index").to_list("items", "single") == [
        ([Envelope(payload=blob)], Payload(raw=b"\xff")),
        ([], blob),
    ]


def _strip_parquet_file_meta(meta, fields):
    key = arrow_format.DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY
    updated = dict(meta)
    ss = json.loads(updated[key])
    for ct in ss.get("_custom_types", {}).values():
        if isinstance(ct, dict) and "fields" in ct:
            for field in fields:
                ct["fields"].pop(field, None)
    updated[key] = json.dumps(ss).encode()
    return updated


def _strip_parquet_file_fields(path, fields, cols):
    t = pq.read_table(path)
    meta = _strip_parquet_file_meta(t.schema.metadata, fields)
    pq.write_table(t.drop_columns(list(cols)).replace_schema_metadata(meta), path)


@pytest.mark.parametrize(
    "drop_fields", [("md5",), ("is_deleted",), ("md5", "is_deleted")]
)
def test_read_parquet_legacy_file_hydration_and_scalar_projection(
    tmp_dir, test_session, drop_fields
):
    class Other(DataModel):
        name: str = ""

    path = tmp_dir / f"legacy_{'_'.join(drop_fields)}.parquet"
    dc.read_values(
        file=[
            File(source="gs://b", path="a.txt", size=5, etag="e1", md5="m1"),
            File(source="gs://b", path="b.txt", size=6, etag="e2", md5="m2"),
        ],
        opt_file=[
            File(source="gs://b", path="opt.txt", size=3, etag="eo", md5="mo"),
            None,
        ],
        item=[
            File(source="gs://b", path="u.txt", size=2, etag="eu", md5="mu"),
            Other(name="x"),
        ],
        output={"file": File, "opt_file": File | None, "item": File | Other},
        session=test_session,
    ).to_parquet(path)
    _strip_parquet_file_fields(
        path,
        drop_fields,
        [
            f"{root}.{f}"
            for root in ("file", "opt_file", "item.File")
            for f in drop_fields
        ],
    )

    uri = path.as_uri()
    if test_session.catalog._allows_local_storage():
        registered = dc.register_dataset("legacy_file", uri, session=test_session)
        rows = registered.order_by("file.path").to_list(
            "file.md5", "file.is_deleted", "opt_file.is_deleted"
        )
        md5s = ["", ""] if "md5" in drop_fields else ["m1", "m2"]
        assert rows == [(md5s[0], False, False), (md5s[1], False, None)]

    loaded = dc.read_parquet(uri, session=test_session).order_by("file.path")
    files = loaded.to_values("file")
    opts = loaded.to_values("opt_file")
    defaults = {"md5": "", "is_deleted": False}

    for field in drop_fields:
        default = defaults[field]
        assert [(f.path, getattr(f, field)) for f in files] == [
            ("a.txt", default),
            ("b.txt", default),
        ]
        assert isinstance(opts[0], File) and getattr(opts[0], field) == default
        assert opts[1] is None
        for col, expected in [
            (f"file.{field}", [default, default]),
            (f"opt_file.{field}", [default, None]),
            (f"item.File.{field}", [default, None]),
        ]:
            assert (
                dc.read_parquet(uri, session=test_session).select(col).to_values(col)
                == expected
            )


def test_read_parquet_legacy_file_md5_with_double_underscore_names(
    tmp_dir, test_session
):
    class My__File(File):  # noqa: N801
        pass

    class DoubleUnderWrapper(DataModel):
        my: File | None = None
        my__file: File

    # Case 1: union arm class name containing '__'
    p1 = tmp_dir / "dunder_union.parquet"
    dc.read_values(
        u=[My__File(source="gs://b", path="a.txt", etag="e1", md5="m1"), 5, None],
        output={"u": My__File | int | None},
        session=test_session,
    ).to_parquet(p1)
    _strip_parquet_file_fields(p1, ("md5",), ["u.My__File.md5"])
    res1 = dc.read_parquet(p1.as_uri(), session=test_session).to_values("u")
    assert isinstance(res1[0], My__File) and res1[0].md5 == ""
    assert res1[1:] == [5, None]
    assert dc.read_parquet(p1.as_uri(), session=test_session).select(
        "u.My__File.md5"
    ).to_values("u.My__File.md5") == ["", None, None]

    # Case 2: wrapper with absent 'my: File | None' and sibling 'my__file: File'
    p2 = tmp_dir / "dunder_sibling.parquet"
    dc.read_values(
        w=[DoubleUnderWrapper(my=None, my__file=File(source="gs://b", path="p"))],
        session=test_session,
    ).to_parquet(p2)
    _strip_parquet_file_fields(p2, ("md5",), ["w.my.md5", "w.my__file.md5"])
    assert dc.read_parquet(p2.as_uri(), session=test_session).select(
        "w.my__file.md5"
    ).to_values("w.my__file.md5") == [""]


@pytest.mark.parametrize(
    ("field", "file_obj"),
    [
        ("md5", File(source="gs://b", path="a.txt", size=5, etag="e1", md5="m1")),
        (
            "is_deleted",
            File(
                source="gs://b",
                path="gone.txt",
                size=0,
                version="deleted:2",
                etag="",
                is_latest=False,
                is_deleted=True,
            ),
        ),
    ],
)
def test_read_parquet_rejects_dropped_writer_advertised_file_field(
    tmp_dir, test_session, field, file_obj
):
    from datachain.lib.dc import DatasetPrepareError

    path = tmp_dir / f"modern_dropped_{field}.parquet"
    dc.read_values(file=[file_obj], session=test_session).to_parquet(path)
    t = pq.read_table(path)
    pq.write_table(
        t.drop_columns([f"file.{field}"]).replace_schema_metadata(t.schema.metadata),
        path,
    )

    with pytest.raises(DatasetPrepareError, match=rf"missing file\.{field}"):
        dc.read_parquet(path.as_uri(), session=test_session)


def test_read_parquet_nullable_multiarm_union_empty_string_tag(tmp_dir, test_session):
    from datachain.lib.utils import DataChainParamsError

    path = tmp_dir / "nullable_union_empty_tag.parquet"
    dc.read_values(
        u=[File(source="gs://b", path="a.txt", etag="e1", md5="m1"), 7, None],
        output={"u": File | int | None},
        session=test_session,
    ).to_parquet(path)
    t = pq.read_table(path)
    meta = _strip_parquet_file_meta(t.schema.metadata, ("md5",))
    tag_idx = t.schema.get_field_index("u._type_tag")
    t = t.set_column(
        tag_idx, "u._type_tag", pa.array(["File", "int", ""], type=pa.string())
    )
    pq.write_table(t.drop_columns(["u.File.md5"]).replace_schema_metadata(meta), path)

    assert dc.read_parquet(path.as_uri(), session=test_session).select(
        "u.File.md5"
    ).to_values("u.File.md5") == ["", None, None]

    # Unknown non-empty arm tags are still rejected.
    bad_path = tmp_dir / "nullable_union_bad_tag.parquet"
    t_bad = t.set_column(
        tag_idx, "u._type_tag", pa.array(["File", "int", "Bogus"], type=pa.string())
    )
    pq.write_table(
        t_bad.drop_columns(["u.File.md5"]).replace_schema_metadata(meta), bad_path
    )
    with pytest.raises(DataChainParamsError):
        dc.read_parquet(bad_path.as_uri(), session=test_session).select(
            "u.File.md5"
        ).to_values("u.File.md5")


def test_read_parquet_explicit_output_and_validated_models_run_validation(
    tmp_dir, test_session
):
    from typing import Annotated

    from pydantic import AfterValidator, ValidationError

    path = tmp_dir / "status.parquet"
    dc.read_values(status=["red"], session=test_session).to_parquet(path)

    with pytest.raises(ValidationError):
        dc.read_parquet(
            path.as_uri(),
            column="row",
            output={"status": Literal["green"]},
            session=test_session,
        ).to_values("row")

    assert dc.read_parquet(
        path.as_uri(),
        column="row",
        output={"status": Annotated[str, AfterValidator(str.upper)]},
        session=test_session,
    ).to_values("row.status") == ["RED"]

    class StrictStatus(dc.DataModel):
        status: Literal["green"]

    strict_path = tmp_dir / "strict_model.parquet"
    dc.read_values(s=[StrictStatus(status="green")], session=test_session).to_parquet(
        strict_path
    )
    t = pq.read_table(strict_path)
    tampered = t.set_column(
        t.schema.get_field_index("s.status"), "s.status", pa.array(["red"])
    )
    pq.write_table(tampered.replace_schema_metadata(t.schema.metadata), strict_path)
    with pytest.raises(ValidationError):
        dc.read_parquet(strict_path.as_uri(), session=test_session).to_values("s")


def test_hive_partitioned_nullable_and_large_int_parquet_roundtrip_and_filter(
    tmp_dir, test_session
):
    big = 2**40
    part_dir = tmp_dir / "hive_parts"
    dc.read_values(
        p=[None, big],
        v=[1, 2],
        output={"p": int | None, "v": int},
        session=test_session,
    ).to_parquet(part_dir, partition_cols=["p"])

    chain = dc.read_parquet(part_dir.as_uri(), source=False, session=test_session)
    rows = chain.to_list("p", "v")
    assert sorted(rows, key=lambda r: -1 if r[0] is None else r[0]) == [
        (None, 1),
        (big, 2),
    ]
    assert chain.filter(C("p") == big).to_list("p", "v") == [(big, 2)]
    assert chain.filter(C("p").is_(None)).to_list("p", "v") == [(None, 1)]

    # Physical-type mismatch between stored Parquet column and DataChain schema
    # must not push an incompatible predicate to PyArrow.
    mismatch_path = tmp_dir / "mismatch.parquet"
    dc.read_values(p=[big], v=[2], session=test_session).to_parquet(mismatch_path)
    t = pq.read_table(mismatch_path)
    t_str = t.set_column(
        t.schema.get_field_index("p"), "p", pa.array([str(big)], pa.string())
    )
    pq.write_table(t_str.replace_schema_metadata(t.schema.metadata), mismatch_path)
    assert dc.read_parquet(
        mismatch_path.as_uri(), source=False, session=test_session
    ).filter(C("p") == big).to_list("p", "v") == [(big, 2)]


def test_metastore_save_stores_legacy_literal_schema_and_reloads_user_model(
    test_session,
):
    import json

    from pydantic import ValidationError

    class MetastoreVote(dc.DataModel):
        label: Literal["yes", "no"]
        opt: Literal["a", "b"] | None = None

        def shout(self) -> str:
            return self.label.upper()

    saved = dc.read_values(
        v=[MetastoreVote(label="yes", opt="a")],
        session=test_session,
    ).save("metastore_literal_ds")

    ds = test_session.catalog.get_dataset("metastore_literal_ds", versions=None)
    stored_schema = ds.get_version(ds.latest_version).feature_schema
    assert "Literal[" not in json.dumps(stored_schema)
    ct_name = next(
        k for k in stored_schema["_custom_types"] if k.startswith("MetastoreVote")
    )
    assert stored_schema["_custom_types"][ct_name]["fields"] == {
        "label": "str",
        "opt": "Optional[str]",
    }

    reloaded = dc.read_dataset("metastore_literal_ds", session=test_session)
    assert reloaded.schema["v"] is MetastoreVote
    (val,) = reloaded.to_values("v")
    assert isinstance(val, MetastoreVote)
    assert val.shout() == "YES"
    with pytest.raises(ValidationError):
        MetastoreVote(label="maybe")  # type: ignore[arg-type]

    persisted = saved.persist()
    persisted_ds = test_session.catalog.get_dataset(persisted.name, versions=None)
    persisted_schema = persisted_ds.get_version(
        persisted_ds.latest_version
    ).feature_schema
    assert "Literal[" not in json.dumps(persisted_schema)

    partial_saved = saved.select("v.label").save("metastore_partial_literal_ds")
    partial_ds = test_session.catalog.get_dataset(partial_saved.name, versions=None)
    partial_schema = partial_ds.get_version(partial_ds.latest_version).feature_schema
    assert "Literal[" not in json.dumps(partial_schema)
    partial_ct = next(
        v
        for k, v in partial_schema["_custom_types"].items()
        if k.startswith("MetastoreVotePartial")
    )
    assert partial_ct["fields"] == {"label": "str"}

    rec_chain = dc.read_records(
        [{"v": MetastoreVote(label="yes", opt="a")}],
        schema={"v": MetastoreVote},
        session=test_session,
    )
    rec_ds = test_session.catalog.get_dataset(rec_chain.name, versions=None)
    rec_schema = rec_ds.get_version(rec_ds.latest_version).feature_schema
    assert "Literal[" not in json.dumps(rec_schema)
    assert rec_chain.schema["v"] is MetastoreVote

    assert SignalSchema({"label": Literal["yes", "no"]}).serialize() == {"label": "str"}


def test_read_parquet_output_dict_order_gets_its_own_checkpoint(
    tmp_dir, test_session, monkeypatch
):
    d = tmp_dir / "ab"
    d.mkdir()
    for name in ("01.parquet", "02.parquet"):
        pq.write_table(pa.table({"a": [1, 9], "b": [8, 1]}), d / name)
    uri = f"{d.as_uri()}/"

    def read(*fields):
        output = dict.fromkeys(fields, int)
        settings = {"batch_size": 1}
        return dc.read_parquet(
            uri, output=output, settings=settings, session=test_session
        )

    batches, fail = arrow.filter_batches, iter((False, True))

    def fail_second(*a, **kw):
        if next(fail, False):
            raise RuntimeError("interrupted on file 2")
        return batches(*a, **kw)

    monkeypatch.setenv("DATACHAIN_NATIVE_SCAN", "off")
    monkeypatch.setattr(arrow, "filter_batches", fail_second)
    with pytest.raises(RuntimeError, match="interrupted on file 2"):
        read("x", "y").filter(C("x") > 0).to_values("y")
    job = test_session.get_or_create_job()
    assert any(
        cp.partial for cp in test_session.catalog.metastore.list_checkpoints([job.id])
    )
    monkeypatch.setattr(arrow, "filter_batches", batches)
    assert sorted(read("y", "x").filter(C("x") > 0).to_values("y")) == [1, 1, 9, 9]

    assert read("x", "y").filter(C("x") == 1).to_values("y") == [8, 8]
    assert read("y", "x").filter(C("x") == 1).to_values("y") == [9, 9]
    assert read("x", "y").order_by("y").to_values("x") == [9, 9, 1, 1]
    assert read("y", "x").order_by("y").to_values("x") == [8, 8, 1, 1]


def test_read_output_order_gets_its_own_checkpoint_for_names_and_datachain_files(
    tmp_dir, test_session
):
    path = tmp_dir / "ab.csv"
    path.write_text("a,b\n1,8\n3,4\n")

    def names(*fields):
        output = list(fields) if fields else None
        chain = dc.read_csv(path.as_uri(), output=output, session=test_session)
        return chain.order_by("a" if not fields else fields[0]).to_values("x")

    assert names("x", "y") == [1, 3]
    assert names("y", "x") == [8, 4]

    dc.read_values(a=[1, 3], b=[8, 4], session=test_session).to_parquet(
        written := tmp_dir / "written.parquet"
    )

    def stored(*fields):
        output = dict.fromkeys(fields, int)
        chain = dc.read_parquet(written.as_uri(), output=output, session=test_session)
        return chain.to_values("x")

    assert sorted(stored("x", "y")) == [1, 3]
    assert sorted(stored("y", "x")) == [4, 8]
