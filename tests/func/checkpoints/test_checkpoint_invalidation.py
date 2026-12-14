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


@pytest.mark.parametrize("mode", ["local_rerun", "job_id_rerun", "same_job"])
def test_ignore_checkpoints_refreshes_chained_udf_inputs(
    test_session, monkeypatch, mode
):
    metastore = test_session.catalog.metastore
    factor = 10
    scale_calls = []
    twice_inputs = []

    def scale(x: int) -> int:
        val = x * factor
        scale_calls.append(val)
        return val

    def twice(y: int) -> int:
        twice_inputs.append(y)
        return y * 2

    def plus_one(z: int) -> int:
        return z + 1

    dc.read_records([{"x": 1}], schema={"x": int}, session=test_session).save("src")

    reset_session_job_state()
    if mode == "job_id_rerun":
        first_job_id = metastore.create_job("repro", "")
        monkeypatch.setenv("DATACHAIN_JOB_ID", first_job_id)

    out = (
        dc.read_dataset("src", session=test_session)
        .map(y=scale)
        .map(z=twice)
        .save("out")
    )
    first_job = test_session.get_or_create_job()
    assert scale_calls == [10]
    assert twice_inputs == [10]
    assert out.to_list("y", "z") == [(10, 20)]

    factor = 100
    scale_calls.clear()
    twice_inputs.clear()
    if mode != "same_job":
        reset_session_job_state()
    if mode == "job_id_rerun":
        second_job_id = metastore.create_job(
            "repro",
            "",
            rerun_from_job_id=first_job.id,
            run_group_id=first_job.run_group_id,
        )
        monkeypatch.setenv("DATACHAIN_JOB_ID", second_job_id)

    with monkeypatch.context() as m:
        m.setenv("DATACHAIN_IGNORE_CHECKPOINTS", "1")
        out = (
            dc.read_dataset("src", session=test_session)
            .map(y=scale)
            .map(z=twice)
            .save("out")
        )
    second_job = test_session.get_or_create_job()

    assert scale_calls == [100]
    assert twice_inputs == [100]
    assert out.to_list("y", "z") == [(100, 200)]

    scale_calls.clear()
    twice_inputs.clear()
    if mode != "same_job":
        reset_session_job_state()
    if mode == "job_id_rerun":
        third_job_id = metastore.create_job(
            "repro",
            "",
            rerun_from_job_id=second_job.id,
            run_group_id=first_job.run_group_id,
        )
        monkeypatch.setenv("DATACHAIN_JOB_ID", third_job_id)

    extended = (
        dc.read_dataset("src", session=test_session)
        .map(y=scale)
        .map(z=twice)
        .map(w=plus_one)
        .save("out_extended")
    )
    assert scale_calls == []
    assert twice_inputs == []
    assert extended.to_list("y", "z", "w") == [(100, 200, 201)]


def test_ignore_checkpoints_refreshes_partitioned_udf_inputs(test_session, monkeypatch):
    factor = 10

    def scale(x: int) -> int:
        return x * factor

    def total(y) -> Iterator[int]:
        yield sum(y)

    dc.read_values(k=["a", "a", "b"], x=[1, 2, 3], session=test_session).save("src")

    reset_session_job_state()
    out = (
        dc.read_dataset("src", session=test_session)
        .map(y=scale)
        .agg(z=total, partition_by="k", output=int)
        .save("out")
    )
    assert sorted(out.to_values("z")) == [30, 30]

    factor = 100
    reset_session_job_state()
    with monkeypatch.context() as m:
        m.setenv("DATACHAIN_IGNORE_CHECKPOINTS", "1")
        out = (
            dc.read_dataset("src", session=test_session)
            .map(y=scale)
            .agg(z=total, partition_by="k", output=int)
            .save("out")
        )

    assert sorted(out.to_values("z")) == [300, 300]


def test_ignore_checkpoints_refreshes_chained_gen_inputs(test_session, monkeypatch):
    count = 1

    def expand(x: int) -> Iterator[int]:
        for i in range(count):
            yield x * 10 + i

    def twice(y: int) -> int:
        return y * 2

    dc.read_records([{"x": 1}], schema={"x": int}, session=test_session).save("src")

    reset_session_job_state()
    out = (
        dc.read_dataset("src", session=test_session)
        .gen(y=expand)
        .map(z=twice)
        .save("out")
    )
    assert sorted(out.to_list("y", "z")) == [(10, 20)]

    count = 2
    reset_session_job_state()
    with monkeypatch.context() as m:
        m.setenv("DATACHAIN_IGNORE_CHECKPOINTS", "1")
        out = (
            dc.read_dataset("src", session=test_session)
            .gen(y=expand)
            .map(z=twice)
            .save("out")
        )

    assert sorted(out.to_list("y", "z")) == [(10, 20), (11, 22)]


@pytest.mark.parametrize("op", ["union", "merge", "subtract", "same_map_union"])
def test_ignore_checkpoints_multibranch_shared_rand_prefix(
    test_session, monkeypatch, op
):
    xs = [10, 20, 30, 40, 50, 60, 70, 80]
    dc.read_values(x=xs, session=test_session).save("src")

    reset_session_job_state()
    monkeypatch.setenv("DATACHAIN_IGNORE_CHECKPOINTS", "1")

    base = dc.read_dataset("src", session=test_session).order_by(dc.func.rand())
    left = base.map(a=lambda x: x + 1, output=int)
    right = base.map(b=lambda x: x + 2, output=int)

    if op == "union":
        rows = (
            left.select("x", "a")
            .union(right.select("x", a=dc.C("b")))
            .to_list("x", "a")
        )
        expected = sorted([(x, x + 1) for x in xs] + [(x, x + 2) for x in xs])
        assert sorted(rows) == expected
    elif op == "merge":
        rows = left.merge(right, on="x").to_list("x", "a", "b")
        assert sorted(rows) == [(x, x + 1, x + 2) for x in xs]
    elif op == "subtract":
        rows = left.subtract(right.filter(dc.C("b") > 52), on="x").to_list("x", "a")
        assert sorted(rows) == [(x, x + 1) for x in xs if x <= 50]
    else:
        call_no = 0

        def stateful_add(x: int) -> int:
            nonlocal call_no
            offset = 1 if call_no < len(xs) else 100
            call_no += 1
            return x + offset

        shared = base.map(a=stateful_add, output=int)
        rows = (
            shared.filter(dc.C("x") <= 40)
            .select("x", "a")
            .union(shared.filter(dc.C("x") > 40).select("x", "a"))
            .to_list("x", "a")
        )
        expected = [(x, x + (1 if x <= 40 else 100)) for x in xs]
        assert sorted(rows) == expected


@pytest.mark.parametrize("prefix_kind", ["gen", "map"])
@pytest.mark.parametrize("op", ["union", "merge"])
def test_ignore_checkpoints_multibranch_shared_udf_prefix(
    test_session, monkeypatch, prefix_kind, op
):
    dc.read_values(x=[1, 2, 3, 4], session=test_session).save("src")
    branch_run = 0
    scale_calls = 0

    def expand(x: int) -> Iterator[int]:
        nonlocal branch_run
        if x == 1:
            branch_run += 1
        if branch_run == 1:
            if x <= 3:
                yield x * 10
        elif x <= 2:
            yield x * (10 if op == "merge" else 100)

    def scale(x: int) -> int:
        nonlocal scale_calls
        factor = 10 if (scale_calls < 4 or op == "merge") else 100
        scale_calls += 1
        return x * factor

    reset_session_job_state()
    with monkeypatch.context() as m:
        m.setenv("DATACHAIN_IGNORE_CHECKPOINTS", "1")
        src = dc.read_dataset("src", session=test_session)
        if prefix_kind == "gen":
            base = src.order_by("x").gen(y=expand, output=int)
        else:
            base = src.order_by(dc.func.rand()).map(y=scale, output=int)

        left = base.map(a=lambda y: y + 1, output=int)
        right = base.map(b=lambda y: y + 2, output=int)

        if op == "union":
            rows = (
                left.select("y", "a")
                .union(right.select("y", a=dc.C("b")))
                .to_list("y", "a")
            )
            if prefix_kind == "gen":
                expected = [(10, 11), (20, 21), (30, 31), (100, 102), (200, 202)]
            else:
                expected = sorted(
                    [(x * 10, x * 10 + 1) for x in [1, 2, 3, 4]]
                    + [(x * 100, x * 100 + 2) for x in [1, 2, 3, 4]]
                )
            assert sorted(rows) == expected
        else:
            rows = left.merge(right, on="y", inner=True).to_list("y", "a", "b")
            if prefix_kind == "gen":
                assert sorted(rows) == [(10, 11, 12), (20, 21, 22)]
            else:
                assert sorted(rows) == [
                    (x * 10, x * 10 + 1, x * 10 + 2) for x in [1, 2, 3, 4]
                ]
        job = test_session.get_or_create_job()
        udf_tables = test_session.catalog.warehouse.db.list_tables("udf_%")
        assert all(
            t.startswith((f"udf_{job.id}_", f"udf_{job.run_group_id}_"))
            for t in udf_tables
        )

    reset_session_job_state()
    src = dc.read_dataset("src", session=test_session)
    if prefix_kind == "gen":
        resumed_base = src.order_by("x").gen(y=expand, output=int)
    else:
        resumed_base = src.order_by(dc.func.rand()).map(y=scale, output=int)
    resumed_right = resumed_base.map(b=lambda y: y + 2, output=int).to_list("y", "b")
    assert all(b == y + 2 for y, b in resumed_right)


@pytest.mark.parametrize("with_upstream_udf", [False, True])
def test_ignore_checkpoints_sequential_saves_preserve_checkpoint_consistency(
    test_session, monkeypatch, with_upstream_udf
):
    xs = [10, 20, 30, 40, 50, 60, 70, 80]
    dc.read_values(k=[1], session=test_session).save("seed")
    dc.read_values(x=xs, session=test_session).save("src")

    orders = [list(reversed(xs)), xs[4:] + xs[:4]]
    gen_call = 0
    left_calls = 0
    right_calls = 0

    def emit_shuffled(k: int) -> Iterator[int]:
        nonlocal gen_call
        order = orders[gen_call % len(orders)]
        gen_call += 1
        yield from order

    def add_one(x: int) -> int:
        nonlocal left_calls
        left_calls += 1
        return x + 1

    def add_two(x: int) -> int:
        nonlocal right_calls
        right_calls += 1
        return x + 2

    def make_base():
        if with_upstream_udf:
            return dc.read_dataset("seed", session=test_session).gen(
                x=emit_shuffled, output=int
            )
        return dc.read_dataset("src", session=test_session).order_by(dc.func.rand())

    reset_session_job_state()
    with monkeypatch.context() as m:
        m.setenv("DATACHAIN_IGNORE_CHECKPOINTS", "1")
        make_base().map(a=add_one, output=int).save("left")
        make_base().map(b=add_two, output=int).save("right")

    left_calls = 0
    right_calls = 0
    reset_session_job_state()
    resumed_left = make_base().map(a=add_one, output=int).to_list("x", "a")
    resumed_right = make_base().map(b=add_two, output=int).to_list("x", "b")

    assert sorted(resumed_left) == [(x, x + 1) for x in xs]
    assert sorted(resumed_right) == [(x, x + 2) for x in xs]
    if not with_upstream_udf:
        assert left_calls == 0
        assert right_calls == 0
    assert right_calls == 0


def test_ignore_checkpoints_ephemeral_skips_pre_create_cleanup(
    test_session, monkeypatch
):
    warehouse = test_session.catalog.warehouse
    orig_cleanup = warehouse.cleanup_tables
    cleaned: list[list[str]] = []

    def spy_cleanup(names):
        cleaned.append(list(names))
        return orig_cleanup(names)

    monkeypatch.setenv("DATACHAIN_IGNORE_CHECKPOINTS", "1")
    monkeypatch.setattr(warehouse, "cleanup_tables", spy_cleanup)

    out = (
        dc.read_values(x=[1, 2], session=test_session)
        .settings(ephemeral=True)
        .map(y=lambda x: x * 10, output=int)
        .to_values("y")
    )
    assert sorted(out) == [10, 20]
    assert cleaned == []
