"""Warehouse-agnostic functional tests for SQL queries, codecs, and dataset operations.

These tests run against whichever warehouse backend the test session configures
(local DuckDB or Studio ClickHouse).
"""

import concurrent.futures
import io
import math
import time
from datetime import UTC, datetime

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import sqlalchemy as sa

import datachain as dc
from datachain import C, func
from datachain.catalog.catalog import DatasetRowsFetcher
from datachain.error import DataChainError, DatasetNotFoundError
from datachain.evals import pass_at_k, pass_hat_k
from datachain.sql.types import Int64, String


def test_native_insert_arrow_and_streaming_paginated(warehouse):
    tbl = warehouse.create_dataset_rows_table(
        "tmp_arrow_test",
        [sa.Column("x", Int64()), sa.Column("label", String())],
    )
    try:
        batch = pa.record_batch(
            [
                pa.array(list(range(1, 51)), type=pa.int64()),
                pa.array([i * 10 for i in range(1, 51)], type=pa.int64()),
                pa.array([f"item_{i}" for i in range(1, 51)], type=pa.string()),
            ],
            names=["sys__id", "x", "label"],
        )
        warehouse.insert_arrow(tbl, batch)
        q = sa.select(tbl.c.sys__id, tbl.c.x, tbl.c.label)
        streamed = list(warehouse.dataset_select_paginated(q, page_size=7))
        assert len(streamed) == 50
        assert [r[0] for r in streamed] == list(range(1, 51))
        assert streamed[0] == (1, 10, "item_1")
        assert streamed[-1] == (50, 500, "item_50")
    finally:
        warehouse.drop_table(tbl, if_exists=True)


def test_end_to_end_analytical_pipeline(test_session):
    base = dc.read_values(
        id=[1, 2, 3, 4, 5],
        grp=["a", "a", "b", "b", "b"],
        score=[10.0, 20.0, 30.0, None, 50.0],
        tags=[["x", "y"], [], ["z"], [], ["w"]],
        doc=[
            '{"k": 1, "s": "one"}',
            '{"k": 2, "s": "two"}',
            '{"k": "bad"}',
            "not-json",
            '{"k": 5, "s": "five"}',
        ],
        ts=[
            datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC),
            datetime(2024, 1, 1, 0, 0, 5, tzinfo=UTC),
            datetime(2024, 1, 1, 0, 0, 10, tzinfo=UTC),
            datetime(2024, 1, 1, 0, 0, 40, tzinfo=UTC),
            datetime(2024, 1, 1, 0, 0, 42, tzinfo=UTC),
        ],
        passed=[True, False, True, True, False],
        output={
            "id": int,
            "grp": str,
            "score": float | None,  # type: ignore[dict-item]
            "tags": list[str],
            "doc": str,
            "ts": datetime,
            "passed": bool,
        },
        session=test_session,
    ).save("diff_base")

    agg = (
        base.group_by(
            n=func.count(),
            c=func.count(where=C("passed") == True),  # noqa: E712
            avg_s=func.avg("score"),
            top_id=func.arg_max("id", "score"),
            low_id=func.arg_min("id", "score"),
            p_at_2=pass_at_k("n", "c", 2),
            p_hat_2=pass_hat_k("n", "c", 2),
            partition_by="grp",
        )
        .order_by("grp")
        .to_list("grp", "n", "c", "avg_s", "top_id", "low_id", "p_at_2", "p_hat_2")
    )
    assert agg == [
        ("a", 2, 1, 15.0, 2, 1, 1.0, 0.0),
        ("b", 3, 2, 40.0, 5, 3, 1.0, pytest.approx(1 / 3)),
    ]

    json_fillna = (
        base.mutate(
            jk=func.json_extract("doc", "k", result_type=int),
            js=func.json_extract("doc", "s", result_type=str),
            ratio=func.safe_divide("score", "id", default=-1.0),
        )
        .fillna(score=0.0)
        .order_by("id")
        .to_list("id", "score", "jk", "js", "ratio")
    )
    assert json_fillna == [
        (1, 10.0, 1, "one", 10.0),
        (2, 20.0, 2, "two", 10.0),
        (3, 30.0, None, None, 10.0),
        (4, 0.0, None, None, -1.0),
        (5, 50.0, 5, "five", 10.0),
    ]

    unnested = (
        base.unnest("tags", output="tag", index="idx", keep_empty=True)
        .order_by("id", "idx")
        .to_list("id", "tag", "idx")
    )
    assert unnested == [
        (1, "x", 0),
        (1, "y", 1),
        (2, None, None),
        (3, "z", 0),
        (4, None, None),
        (5, "w", 0),
    ]

    runs = (
        base.group_runs(
            C("id") > 0,
            partition_by="grp",
            time="ts",
            max_gap=10.0,
        )
        .order_by("grp", "start")
        .to_list("grp", "count", "duration")
    )
    assert runs == [("a", 2, 5.0), ("b", 1, 0.0), ("b", 2, 2.0)]

    right = dc.read_values(
        id=[2, 4, 6],
        label=["r2", "r4", "r6"],
        session=test_session,
    )
    merge_left = (
        base.select("id", "grp")
        .merge(right, on="id", inner=False)
        .order_by("id")
        .to_list("id", "grp", "label")
    )
    assert merge_left == [
        (1, "a", None),
        (2, "a", "r2"),
        (3, "b", None),
        (4, "b", "r4"),
        (5, "b", None),
    ]

    merge_full = sorted(
        base.select("id", "grp")
        .merge(right, on="id", full=True)
        .to_list("id", "grp", "right_id", "label"),
        key=lambda r: (r[0] or 0, r[2] or 0),
    )
    assert merge_full == [
        (None, None, 6, "r6"),
        (1, "a", None, None),
        (2, "a", 2, "r2"),
        (3, "b", None, None),
        (4, "b", 4, "r4"),
        (5, "b", None, None),
    ]

    subtracted = (
        base.select("id")
        .subtract(right.select("id"), on="id")
        .order_by("id")
        .to_values("id")
    )
    assert subtracted == [1, 3, 5]
    assert sorted(base.distinct("grp").to_values("grp")) == ["a", "b"]


def test_nan_filter_reserved_column_and_parallel_guard(test_session_tmpfile):
    s = test_session_tmpfile
    vals = (
        dc.read_values(f=[0.1, float("nan"), 0.9], session=s)
        .filter(C("f") > 0.5)
        .to_values("f")
    )
    assert vals == [0.9]

    dc.read_values(qualify=[10, 20], session=s).save("reserved_col_ds")
    assert dc.read_dataset("reserved_col_ds", session=s).order_by("qualify").to_values(
        "qualify"
    ) == [10, 20]

    grouped = (
        dc.read_values(x=["a", "b", "cc"], session=s)
        .group_by(
            n=func.count(),
            partition_by=func.string.length("x").label("x_len"),
        )
        .order_by("x_len")
        .to_list("x_len", "n")
    )
    assert grouped == [(1, 2), (2, 1)]

    mapped = (
        dc.read_values(x=[1, 2, 3, 4], session=s)
        .settings(parallel=2)
        .map(y=lambda x: x * 10, output=int)
        .order_by("x")
        .to_values("y")
    )
    assert mapped == [10, 20, 30, 40]


def test_int_hash_64_column_named_x_and_v(test_session):
    rows = (
        dc.read_values(x=[1, 2, -3], v=[10, 20, 30], session=test_session)
        .mutate(hx=func.int_hash_64("x"), hv=func.int_hash_64("v"))
        .order_by("x")
        .to_list("x", "hx", "hv")
    )
    assert len(rows) == 3
    assert len({r[1] for r in rows}) == 3
    assert len({r[2] for r in rows}) == 3


def test_untyped_float_nan_filter_and_between(test_session):
    chain = dc.read_values(
        id=[1, 2, 3, 4],
        score=[float("nan"), 0.2, 0.9, None],
        output={"id": int, "score": float | None},
        session=test_session,
    )
    assert chain.filter(C("score") > 0.5).to_values("score") == [0.9]
    assert chain.filter(C("score") > 0).order_by("id").to_values("score") == [0.2, 0.9]
    assert chain.filter(C("score") != 0.9).order_by("id").to_values("id") == [1, 2]
    assert chain.filter((-C("score")) > -0.5).to_values("score") == [0.2]

    assert chain.filter(C("score").between(0.0, 1.0)).order_by("id").to_values(
        "id"
    ) == [2, 3]
    assert chain.filter(C("score").between(0.0, float("nan"))).count() == 0


def test_union_regenerated_sys_rand_uniform_distribution(test_session):
    a = dc.read_values(x=list(range(100)), session=test_session)
    b = dc.read_values(x=list(range(100, 200)), session=test_session)
    a.union(b).save("union_rand_ds")
    rands = (
        dc.read_dataset("union_rand_ds", session=test_session)
        .settings(sys=True)
        .to_values("sys.rand")
    )
    assert len(rands) == 200
    assert len(set(rands)) == 200
    diffs = [rands[i + 1] - rands[i] for i in range(len(rands) - 1)]
    assert any(d < 0 for d in diffs) and any(d > 0 for d in diffs)
    mid = (1 << 62) - 1
    above_mid = sum(1 for r in rands if r > mid)
    assert 50 < above_mid < 150


def test_euclidean_distance_basic_and_nan(test_session):
    rows = (
        dc.read_values(
            id=[1, 2, 3],
            a=[[1.0, 2.0], [1.0, 2.0], [float("nan"), 1.0]],
            b=[[4.0, 6.0], [1.0, 2.0], [0.0, 1.0]],
            session=test_session,
        )
        .mutate(d=func.array.euclidean_distance("a", "b"))
        .order_by("id")
        .to_list("id", "d")
    )
    by_id = dict(rows)
    assert by_id[1] == pytest.approx(5.0)
    assert by_id[2] == 0.0
    assert math.isnan(by_id[3])


class _LongVideoDetails(dc.DataModel):
    version: str
    extra_long_metadata_field: int


class _LongCameraView(dc.DataModel):
    video: _LongVideoDetails


class _LongVideosBundle(dc.DataModel):
    observation_images_exterior_image_1_left: _LongCameraView | None = None


def _score_long_model(videos: _LongVideosBundle) -> int:
    cam = videos.observation_images_exterior_image_1_left
    return cam.video.extra_long_metadata_field * 10 if cam is not None else -1


def test_long_nested_datamodel_columns_save_filter_map_parallel(test_session_tmpfile):
    s = test_session_tmpfile
    c = s.catalog
    w = c.warehouse
    bundles = [
        _LongVideosBundle(
            observation_images_exterior_image_1_left=_LongCameraView(
                video=_LongVideoDetails(version=f"v{i}", extra_long_metadata_field=i)
            )
        )
        if i % 2 == 0
        else _LongVideosBundle(observation_images_exterior_image_1_left=None)
        for i in range(6)
    ]
    dc.read_values(
        id=list(range(6)),
        videos=bundles,
        session=s,
    ).save("long_nested_lerobot_ds")

    ds = c.get_dataset("long_nested_lerobot_ds", versions=["1.0.0"])
    tbl_cols = set(w.get_table(w.dataset_table_name(ds, "1.0.0")).c.keys())
    col_ver = "videos__observation_images_exterior_image_1_left__video__version"
    col_meta = (
        "videos__observation_images_exterior_image_1_left"
        "__video__extra_long_metadata_field"
    )
    col_tag = "videos__observation_images_exterior_image_1_left___type_tag"
    assert len(col_ver) > 63
    assert len(col_meta) > 70
    assert {col_ver, col_meta, col_tag} <= tbl_cols

    filtered = (
        dc.read_dataset("long_nested_lerobot_ds", session=s)
        .filter(
            C(
                "videos.observation_images_exterior_image_1_left"
                ".video.extra_long_metadata_field"
            )
            >= 2
        )
        .order_by("id")
        .to_list(
            "id",
            "videos.observation_images_exterior_image_1_left.video.version",
        )
    )
    assert filtered == [(2, "v2"), (4, "v4")]

    mapped = (
        dc.read_dataset("long_nested_lerobot_ds", session=s)
        .settings(parallel=2)
        .map(score=_score_long_model, output=int)
        .order_by("id")
        .to_list("id", "score")
    )
    assert mapped == [(0, 0), (1, -1), (2, 20), (3, -1), (4, 40), (5, -1)]


def test_binary_cast_and_unnest_preserve_exact_utf8_bytes(test_session):
    class _BinModel(dc.DataModel):
        payload: bytes

    casted = (
        dc.read_values(s=[r"\x41", "é", "plain"], session=test_session)
        .mutate(b=func.cast("s", bytes))
        .mutate(s2=func.cast("b", str))
        .order_by("s")
    )
    assert casted.to_list("s", "b", "s2") == [
        (r"\x41", b"\\x41", r"\x41"),
        ("plain", b"plain", "plain"),
        ("é", "é".encode(), "é"),
    ]

    unnested = (
        dc.read_values(
            id=[1, 2],
            items=[
                [_BinModel(payload=b"\\x41"), _BinModel(payload="é".encode())],
                [_BinModel(payload=b"\x00\x01ok")],
            ],
            session=test_session,
        )
        .unnest("items", output="item")
        .order_by("id", "item.payload")
    )
    assert unnested.to_list("id", "item.payload") == [
        (1, b"\\x41"),
        (1, "é".encode()),
        (2, b"\x00\x01ok"),
    ]


def test_glob_pattern_semantics_null_newline_and_regex_meta(test_session):
    rows = [
        "alpha\nbeta.gamma+(1)",
        "prefix_only",
        "only_suffix",
        "exact_match",
        None,
    ]
    base = dc.read_values(
        id=[1, 2, 3, 4, 5],
        txt=rows,
        output={"id": int, "txt": str | None},  # type: ignore[dict-item]
        session=test_session,
    ).save("glob_semantics_ds")
    assert base.filter(C("txt").glob("*beta.gamma+(1)*")).to_values("id") == [1]
    assert base.filter(C("txt").glob("prefix_*")).to_values("id") == [2]
    assert base.filter(C("txt").glob("*_suffix")).to_values("id") == [3]
    assert base.filter(C("txt").glob("exact_match")).to_values("id") == [4]
    assert sorted(base.filter(C("txt").glob("*")).to_values("id")) == [1, 2, 3, 4]


def test_case_insensitive_dataset_coexistence(test_session):
    dc.read_values(x=[1, 2, 3], session=test_session).save("cats")
    dc.read_values(x=[999], session=test_session).save("Cats")

    assert dc.read_dataset("cats", session=test_session).order_by("x").to_values(
        "x"
    ) == [1, 2, 3]
    assert dc.read_dataset("Cats", session=test_session).order_by("x").to_values(
        "x"
    ) == [999]


def test_move_dataset_case_differing_names(test_session):
    dc.read_values(v=[1, 2], session=test_session).save("Alpha")
    dc.read_values(v=[3, 4], session=test_session).save("beta")

    dc.move_dataset("beta", "alpha", session=test_session)

    assert dc.read_dataset("Alpha", session=test_session).order_by("v").to_values(
        "v"
    ) == [1, 2]
    assert dc.read_dataset("alpha", session=test_session).order_by("v").to_values(
        "v"
    ) == [3, 4]
    with pytest.raises(DatasetNotFoundError):
        test_session.catalog.get_dataset("beta")


def test_concurrent_claim_writer_no(warehouse):
    parts = warehouse.create_parts_table("udf_conc_parts_general")
    try:

        def claim(_):
            with warehouse.clone() as wh:
                return wh.claim_writer_no(parts)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            claims = list(pool.map(claim, range(4)))
        assert len(set(claims)) == 4
        assert all(isinstance(c, int) and c >= 0 for c in claims)
    finally:
        warehouse.drop_table(parts, if_exists=True)


def test_streaming_to_iter_early_exit_cleanup(test_session):
    chain = dc.read_values(x=list(range(50)), session=test_session)
    it = chain.to_iter("x")
    first_three = [next(it)[0] for _ in range(3)]
    assert len(first_three) == 3
    it.close()


def test_dataset_rows_fetcher_missing_required_column(warehouse):
    tbl = warehouse.create_dataset_rows_table(
        "tmp_mismatch_general",
        [sa.Column("v", Int64()), sa.Column("other", String())],
    )
    try:
        buf = io.BytesIO()
        pq.write_table(pa.table({"sys__id": [1], "v": [123]}), buf)
        raw_bytes = buf.getvalue()

        class _MismatchFetcher(DatasetRowsFetcher):
            def __init__(self):
                self.warehouse = warehouse
                self.temp_table_name = tbl.name
                self.schema = {"sys__id": Int64, "v": Int64, "other": String}
                self.last_status_check = time.time()
                self.progress_bar = None

            def should_check_for_status(self):
                return False

            def get_parquet_content(self, url):
                return raw_bytes

            def increase_counter(self, n):
                pass

            def update_progress_bar(self, _bar):
                pass

        with pytest.raises(DataChainError, match="missing required columns: other"):
            _MismatchFetcher().do_task(["https://example.invalid/part.parquet"])
    finally:
        warehouse.drop_table(tbl, if_exists=True)


def test_order_by_distinct_order_by_limit(test_session):
    c = dc.read_values(
        k=[1, 1, 2, 2, 3, 3],
        v=[10, 5, 30, 1, 20, 2],
        session=test_session,
    )
    rows = (
        c.order_by("v", descending=True)
        .distinct("k")
        .order_by("k")
        .limit(2)
        .to_list("k", "v")
    )
    assert rows == [(1, 10), (2, 30)]


def test_nan_null_three_valued_logic(test_session):
    c = dc.read_values(
        id=[1, 2],
        x=[float("nan"), float("nan")],
        y=[None, 1.0],
        output={"id": int, "x": float | None, "y": float | None},  # type: ignore[dict-item]
        session=test_session,
    )
    assert c.mutate(eq=(C("x") == C("y")), lt=(C("x") < C("y"))).order_by("id").to_list(
        "id", "eq", "lt"
    ) == [
        (1, None, None),
        (2, False, False),
    ]


def test_subtract_mixed_int_float_and_binary_string(test_session):
    assert sorted(
        dc.read_values(k=[1, 2, 3], session=test_session)
        .subtract(dc.read_values(k=[1.0, 2.0], session=test_session), on="k")
        .to_values("k")
    ) == [3]
    assert dc.read_values(k=[b"\xff\xfe"], session=test_session).subtract(
        dc.read_values(k=["abc"], session=test_session), on="k"
    ).to_values("k") == [b"\xff\xfe"]
