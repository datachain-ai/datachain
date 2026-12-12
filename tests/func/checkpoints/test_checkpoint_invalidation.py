from collections.abc import Iterator

import pytest

import datachain as dc
from tests.utils import reset_session_job_state


@pytest.fixture(autouse=True)
def mock_is_script_run(monkeypatch):
    monkeypatch.setattr("datachain.query.session.is_script_run", lambda: True)


@pytest.fixture
def nums_dataset(test_session):
    return dc.read_values(num=[1, 2, 3, 4, 5, 6], session=test_session).save("nums")


def test_udf_code_change_triggers_rerun(test_session, monkeypatch):
    map1_calls = []
    map2_calls = []

    dc.read_values(num=[1, 2, 3, 4, 5, 6], session=test_session).save("nums")

    chain = dc.read_dataset("nums", session=test_session).settings(batch_size=2)

    # Run 1: map1 succeeds, map2 fails
    def mapper1_v1(num: int) -> int:
        map1_calls.append(num)
        return num * 2

    def mapper2_failing(doubled: int) -> int:
        if len(map2_calls) >= 3:
            raise Exception("Map2 failure")
        map2_calls.append(doubled)
        return doubled * 3

    reset_session_job_state()
    with pytest.raises(Exception, match="Map2 failure"):
        (chain.map(doubled=mapper1_v1).map(tripled=mapper2_failing).save("results"))

    assert len(map1_calls) == 6  # All processed
    assert len(map2_calls) == 3  # Processed 3 before failing

    # Run 2: Change map1 code, map2 fixed - both should rerun
    def mapper1_v2(num: int) -> int:
        map1_calls.append(num)
        return num * 2 + 1  # Different code = different hash

    def mapper2_fixed(doubled: int) -> int:
        map2_calls.append(doubled)
        return doubled * 3

    map1_calls.clear()
    map2_calls.clear()
    reset_session_job_state()
    (chain.map(doubled=mapper1_v2).map(tripled=mapper2_fixed).save("results"))

    assert len(map1_calls) == 6  # Reran due to code change
    assert len(map2_calls) == 6  # Ran all (no partial to continue from)
    result = dc.read_dataset("results", session=test_session).to_list("tripled")
    # nums [1,2,3,4,5,6] → x2+1 = [3,5,7,9,11,13] → x3 = [9,15,21,27,33,39]
    assert sorted(result) == sorted([(i,) for i in [9, 15, 21, 27, 33, 39]])

    # Run 3: Keep both unchanged - both should skip
    map1_calls.clear()
    map2_calls.clear()
    reset_session_job_state()
    (chain.map(doubled=mapper1_v2).map(tripled=mapper2_fixed).save("results"))

    assert len(map1_calls) == 0  # Skipped (checkpoint found)
    assert len(map2_calls) == 0  # Skipped (checkpoint found)
    result = dc.read_dataset("results", session=test_session).to_list("tripled")
    assert sorted(result) == sorted([(i,) for i in [9, 15, 21, 27, 33, 39]])


def test_generator_output_schema_change_triggers_rerun(test_session, monkeypatch):
    processed_nums_v1 = []
    processed_nums_v2 = []

    dc.read_values(num=[1, 2, 3, 4, 5, 6], session=test_session).save("nums")

    # -------------- FIRST RUN (INT OUTPUT, FAILS) -------------------
    def generator_v1_int(num) -> Iterator[int]:
        """Generator version 1: yields int, fails on num=4."""
        processed_nums_v1.append(num)
        if num == 4:
            raise Exception(f"Simulated failure on num={num}")
        yield num * 10
        yield num * num

    reset_session_job_state()

    chain = dc.read_dataset("nums", session=test_session).settings(batch_size=2)

    with pytest.raises(Exception, match="Simulated failure"):
        chain.gen(result=generator_v1_int, output=int).save("gen_results")

    assert len(processed_nums_v1) > 0

    # -------------- SECOND RUN (STR OUTPUT, DIFFERENT SCHEMA) -------------------
    def generator_v2_str(num) -> Iterator[str]:
        """Generator version 2: yields str instead of int (schema change!)."""
        processed_nums_v2.append(num)
        yield f"value_{num * 10}"
        yield f"square_{num * num}"

    reset_session_job_state()

    # Use generator with different output type - should run from scratch
    chain.gen(result=generator_v2_str, output=str).save("gen_results")

    # Verify ALL inputs were processed in second run (not continuing from partial)
    assert sorted(processed_nums_v2) == sorted([1, 2, 3, 4, 5, 6]), (
        "All inputs should be processed when schema changes"
    )

    result = sorted(
        dc.read_dataset("gen_results", session=test_session).to_list("result")
    )
    expected = sorted(
        [
            ("square_1",),
            ("value_10",),  # num=1
            ("square_4",),
            ("value_20",),  # num=2
            ("square_9",),
            ("value_30",),  # num=3
            ("square_16",),
            ("value_40",),  # num=4
            ("square_25",),
            ("value_50",),  # num=5
            ("square_36",),
            ("value_60",),  # num=6
        ]
    )
    assert result == expected


def test_mapper_output_schema_change_triggers_rerun(test_session, monkeypatch):
    processed_nums_v1 = []
    processed_nums_v2 = []

    dc.read_values(num=[1, 2, 3, 4, 5, 6], session=test_session).save("nums")

    # -------------- FIRST RUN (INT OUTPUT, FAILS) -------------------
    def mapper_v1_int(num) -> int:
        processed_nums_v1.append(num)
        if num == 4:
            raise Exception(f"Simulated failure on num={num}")
        return num * 10

    reset_session_job_state()

    chain = dc.read_dataset("nums", session=test_session).settings(batch_size=2)

    with pytest.raises(Exception, match="Simulated failure"):
        chain.map(result=mapper_v1_int, output=int).save("map_results")

    assert len(processed_nums_v1) > 0

    # -------------- SECOND RUN (STR OUTPUT, DIFFERENT SCHEMA) -------------------
    def mapper_v2_str(num) -> str:
        """Mapper version 2: returns str instead of int (schema change!)."""
        processed_nums_v2.append(num)
        return f"value_{num * 10}"

    reset_session_job_state()

    # Use mapper with different output type - should run from scratch
    chain.map(result=mapper_v2_str, output=str).save("map_results")

    # Verify ALL inputs were processed in second run (not continuing from partial)
    assert sorted(processed_nums_v2) == sorted([1, 2, 3, 4, 5, 6]), (
        "All inputs should be processed when schema changes"
    )

    result = sorted(
        dc.read_dataset("map_results", session=test_session).to_list("result")
    )
    expected = sorted(
        [
            ("value_10",),  # num=1
            ("value_20",),  # num=2
            ("value_30",),  # num=3
            ("value_40",),  # num=4
            ("value_50",),  # num=5
            ("value_60",),  # num=6
        ]
    )
    assert result == expected


def test_partition_by_change_triggers_rerun(test_session):
    """Changing partition_by should invalidate partial checkpoint."""
    processed_v1 = []
    processed_v2 = []

    dc.read_values(
        num=[1, 2, 3, 4, 5, 6],
        letter=["A", "A", "B", "B", "C", "C"],
        category=["x", "x", "x", "y", "y", "y"],
        session=test_session,
    ).save("data")

    # -------------- FIRST RUN (partition_by="letter", crashes) -------------------
    def agg_v1(num) -> Iterator[int]:
        processed_v1.extend(num)
        if 4 in num:
            raise Exception("Simulated failure")
        yield sum(num)

    reset_session_job_state()
    with pytest.raises(Exception, match="Simulated failure"):
        dc.read_dataset("data", session=test_session).agg(
            total=agg_v1,
            partition_by="letter",
            output=int,
        ).save("agg_results")

    assert len(processed_v1) > 0

    # -------------- SECOND RUN (partition_by="category") -------------------
    def agg_v1(num) -> Iterator[int]:
        processed_v2.extend(num)
        yield sum(num)

    reset_session_job_state()
    dc.read_dataset("data", session=test_session).agg(
        total=agg_v1,
        partition_by="category",
        output=int,
    ).save("agg_results")

    # All inputs should be processed
    assert sorted(processed_v2) == [1, 2, 3, 4, 5, 6]

    result = sorted(
        dc.read_dataset("agg_results", session=test_session).to_list("total")
    )
    assert result == [(6,), (15,)]


def test_different_function_name_no_partial_continuation(test_session):
    processed = []

    dc.read_values(num=[1, 2, 3, 4, 5, 6], session=test_session).save("nums")

    def score_v1(num) -> int:
        if len(processed) >= 3:
            raise Exception("Simulated failure")
        processed.append(num)
        return num * 10

    # -------------- FIRST RUN (crashes) -------------------
    reset_session_job_state()
    with pytest.raises(Exception, match="Simulated failure"):
        dc.read_dataset("nums", session=test_session).map(
            result=score_v1, output=int
        ).save("results")

    assert len(processed) == 3

    # -------------- SECOND RUN (different function name) -------------------
    reset_session_job_state()
    processed.clear()

    def score_v2(num) -> int:
        processed.append(num)
        return num * 10

    dc.read_dataset("nums", session=test_session).map(result=score_v2, output=int).save(
        "results"
    )

    # Different function name → no partial continuation, all 6 reprocessed
    assert len(processed) == 6


def test_lambda_literal_change_invalidates_completed_map(nums_dataset):
    first = nums_dataset.map(result=lambda num: num + 1, output=int).save("plus_one")
    second = nums_dataset.map(result=lambda num: num + 2, output=int).save("plus_two")

    assert sorted(first.to_values("result")) == [2, 3, 4, 5, 6, 7]
    assert sorted(second.to_values("result")) == [3, 4, 5, 6, 7, 8]


def test_lambda_literal_change_invalidates_partial_map(nums_dataset):
    chain = nums_dataset.settings(batch_size=1)
    processed = []

    def process(num):
        processed.append(num)
        if len(processed) == 4:
            raise RuntimeError("Simulated failure")
        return num

    with pytest.raises(RuntimeError, match="Simulated failure"):
        chain.map(result=lambda num: process(num) + 1, output=int).save("results")

    reset_session_job_state()
    result = chain.map(result=lambda num: process(num) + 2, output=int).save("results")
    assert sorted(result.to_values("result")) == [3, 4, 5, 6, 7, 8]


def test_lambda_change_no_partial_continuation(test_session):
    processed = []

    dc.read_values(num=[1, 2, 3, 4, 5, 6], session=test_session).save("nums")

    # -------------- FIRST RUN (crashes with lambda) -------------------
    reset_session_job_state()

    with pytest.raises(Exception, match="Simulated failure"):
        dc.read_dataset("nums", session=test_session).settings(batch_size=1).map(
            result=lambda num: (
                processed.append(num) or num * 2
                if len(processed) < 3
                else (_ for _ in ()).throw(Exception("Simulated failure"))
            ),
            output=int,
        ).save("results")

    assert len(processed) == 3

    # -------------- SECOND RUN (different lambda) -------------------
    reset_session_job_state()
    processed.clear()

    dc.read_dataset("nums", session=test_session).settings(batch_size=1).map(
        result=lambda num: processed.append(num) or num * 3,
        output=int,
    ).save("results")

    # Different lambda bytecode → different partial hash → all 6 reprocessed
    assert len(processed) == 6


def test_sqlite_full_merge_ignores_checkpoint_of_deduplicating_join(
    test_session, monkeypatch
):
    from datachain.data_storage.sqlite import SQLiteWarehouse

    if not isinstance(test_session.catalog.warehouse, SQLiteWarehouse):
        pytest.skip("SQLite full join semantics")

    dc.read_values(key=[1, 1], session=test_session).save("left")
    dc.read_values(key=[1], session=test_session).save("right")

    def run():
        right = dc.read_dataset("right", session=test_session)
        left = dc.read_dataset("left", session=test_session)
        return left.merge(right, "key", full=True).save("merged")

    join = SQLiteWarehouse.join
    with monkeypatch.context() as m:
        m.setattr(SQLiteWarehouse, "join", lambda *a, **kw: join(*a, **kw).distinct())
        m.setattr(SQLiteWarehouse, "FULL_JOIN_VERSION", 0, raising=False)
        reset_session_job_state()
        assert run().count() == 1

    reset_session_job_state()
    assert run().count() == 2


class Marker(dc.DataModel):
    pass


@pytest.mark.parametrize(
    "left_value,right_value",
    [("old", "new"), (Marker(), "pass"), (Marker(), Marker())],
    ids=["plain", "fieldless_left", "fieldless_both"],
)
def test_merge_ignores_checkpoint_of_sql_derived_renames(
    test_session, monkeypatch, left_value, right_value
):
    from datachain.query.dataset import DatasetQuery

    dc.read_values(id=[1], reviewed=[left_value], session=test_session).save("left")
    dc.read_values(id=[1], reviewed=[right_value], session=test_session).save("right")

    def run():
        right = dc.read_dataset("right", session=test_session)
        left = dc.read_dataset("left", session=test_session)
        return left.merge(right, "id").save("merged")

    join = DatasetQuery.join

    def join_without_renames(*args, right_renames=None, **kwargs):
        return join(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(DatasetQuery, "join", join_without_renames)
        reset_session_job_state()
        legacy = run()

    reset_session_job_state()
    updated = run()
    assert updated.version != legacy.version
    assert updated.to_values("right_reviewed") == [right_value]

    reset_session_job_state()
    assert run().version == updated.version
