from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
import sqlalchemy as sa

import datachain as dc
from datachain import C, func
from datachain.data_storage.warehouse import AbstractWarehouse
from datachain.func.func import Func
from datachain.lib.data_model import DataModel
from datachain.lib.signal_schema import SignalResolvingError
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.dataset import UDFStep
from datachain.query.group_runs import SQLGroupRuns, _datetime_diff_seconds
from tests.utils import clickhouse_dialect


@pytest.fixture
def unnest_session(test_session):
    warehouse = test_session.catalog.warehouse
    if type(warehouse).unnest_query is AbstractWarehouse.unnest_query:
        pytest.skip("unnest_query not implemented on this warehouse")
    return test_session


class Joint(DataModel):
    torque: float
    temp: float = 0.0


class Doc(DataModel):
    title: str
    tags: list[str]


class Event(DataModel):
    step: int
    name: str
    score: float


class _OptInner(DataModel):
    x: int


class _OptOuter(DataModel):
    inner: _OptInner | None = None


class _TextBlock(DataModel):
    name: str
    score: float


class _ImageBlock(DataModel):
    w: int


def test_group_runs_basic_and_downstream_ops(test_session, tmp_path):
    chain = dc.read_values(
        entity=["A", "A", "A", "A", "A", "A", "B", "B", "B"],
        t=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0, 11.0, 12.0],
        speed=[12.0, 15.0, 2.0, 11.0, 14.0, 18.0, 0.0, 20.0, 0.0],
        session=test_session,
    )
    runs = chain.group_runs(C("speed") > 10.0, time="t", partition_by="entity")
    cols = ("entity", "run_idx", "start", "end", "duration", "count")
    assert runs.schema == {
        "entity": str,
        "start": float,
        "end": float,
        "duration": float,
        "count": int,
    }
    assert runs.order_by("entity", "start").to_list() == [
        ("A", 1.0, 2.0, 1.0, 2),
        ("A", 4.0, 6.0, 2.0, 3),
        ("B", 11.0, 11.0, 0.0, 1),
    ]

    indexed = chain.group_runs(
        C("speed") > 10.0, time="t", partition_by="entity", index="run_idx"
    )
    assert list(indexed.schema) == list(cols)
    assert indexed.schema["run_idx"] is int
    assert indexed.order_by("entity", "run_idx").to_list() == [
        ("A", 0, 1.0, 2.0, 1.0, 2),
        ("A", 1, 4.0, 6.0, 2.0, 3),
        ("B", 0, 11.0, 11.0, 0.0, 1),
    ]

    # index is assigned before subsequent .filter()
    filtered = indexed.filter((C("duration") >= 1.5) & (C("count") >= 2))
    assert filtered.to_list("entity", "run_idx", "duration", "count") == [
        ("A", 1, 2.0, 3)
    ]
    summary = runs.group_by(
        num_runs=func.count(), total_rows=func.sum("count"), partition_by="entity"
    ).order_by("entity")
    assert summary.to_list("entity", "num_runs", "total_rows") == [
        ("A", 2, 5),
        ("B", 1, 1),
    ]

    pq_path = tmp_path / "runs.parquet"
    indexed.to_parquet(str(pq_path))
    reloaded = dc.read_parquet(str(pq_path), session=test_session)
    assert reloaded.order_by("entity", "run_idx").to_list(*cols) == indexed.order_by(
        "entity", "run_idx"
    ).to_list(*cols)
    assert indexed.save("group_runs_ds").count() == 3


def test_group_runs_multiple_conditions_and_null_breaks(test_session):
    chain = dc.read_values(
        e=["A"] * 6,
        t=[1, 2, 3, 4, 5, 6],
        val=[10, 20, None, 30, 40, 50],
        ok=[True, True, True, False, True, None],
        output={"e": str, "t": int, "val": int | None, "ok": bool | None},
        session=test_session,
    )
    runs = chain.group_runs(
        C("val") > 0, "ok", time="t", partition_by="e", index="run_idx"
    )
    assert runs.order_by("run_idx").to_list() == [
        ("A", 0, 1, 2, 1, 2),
        ("A", 1, 5, 5, 0, 1),
    ]


def test_group_runs_partition_by_none_multi_and_edge_cases(test_session):
    single = dc.read_values(
        t=[1, 2, 3, 4, 5],
        flag=[True, True, False, True, False],
        session=test_session,
    )
    res_none = single.group_runs("flag", time="t", index="run_idx")
    assert res_none.schema == dict.fromkeys(
        ("run_idx", "start", "end", "duration", "count"), int
    )
    assert res_none.order_by("run_idx").to_list() == [(0, 1, 2, 1, 2), (1, 4, 4, 0, 1)]
    assert single.group_runs("flag", time="t", partition_by=[]).order_by(
        "start"
    ).to_list() == [(1, 2, 1, 2), (4, 4, 0, 1)]

    multi = dc.read_values(
        run_id=[1, 1, 1, 1, 1, 1, 2, 2],
        agent=["x", "x", "x", "y", "y", "y", "x", "x"],
        t=[0, 1, 2, 0, 1, 2, 0, 1],
        active=[True, True, False, False, True, True, True, True],
        session=test_session,
    )
    assert multi.group_runs(
        "active", time="t", partition_by=("run_id", "agent"), index="run_idx"
    ).order_by("run_id", "agent", "run_idx").to_list() == [
        (1, "x", 0, 0, 1, 1, 2),
        (1, "y", 0, 1, 2, 1, 2),
        (2, "x", 0, 0, 1, 1, 2),
    ]

    c_false = dc.read_values(
        e=["a", "a", "b"], t=[1.0, 2.0, 3.0], val=[0, 0, 0], session=test_session
    )
    assert c_false.group_runs(C("val") > 0, time="t").to_list() == []
    assert (
        c_false.filter(C("val") > 100)
        .group_runs(C("val") > 0, time="t", partition_by="e")
        .to_list()
        == []
    )


def test_group_runs_time_none_with_order_by(test_session):
    chain = dc.read_values(
        start=["p1", "p1", "p1", "p2", "p2"],
        seq=[0, 1, 2, 0, 1],
        ok=[True, True, False, False, True],
        score=[10.0, 20.0, 99.0, 5.0, 15.0],
        session=test_session,
    )
    runs = chain.group_runs(
        "ok",
        partition_by="start",
        order_by="seq",
        index="run_idx",
        peak=func.max("score"),
    )
    assert runs.schema == {"start": str, "run_idx": int, "count": int, "peak": float}
    assert runs.order_by("start", "run_idx").to_list() == [
        ("p1", 0, 2, 20.0),
        ("p2", 0, 1, 15.0),
    ]

    single = chain.group_runs(
        "ok", order_by=("start", "seq"), mean_score=func.avg("score")
    )
    assert single.schema == {"count": int, "mean_score": float}
    assert single.order_by("mean_score", "count").to_list() == [(1, 15.0), (2, 15.0)]


def test_group_runs_ordering_ties_and_null_time(test_session):
    shuffled = dc.read_values(
        e=["A"] * 5,
        t=[40.0, 10.0, 30.0, 0.0, 20.0],
        ok=[True, True, True, True, False],
        session=test_session,
    )
    assert shuffled.group_runs(
        "ok", time="t", partition_by="e", index="run_idx"
    ).order_by("run_idx").to_list() == [
        ("A", 0, 0.0, 10.0, 10.0, 2),
        ("A", 1, 30.0, 40.0, 10.0, 2),
    ]

    # Tie-breaking on duplicate `t` via secondary `order_by` column
    tied = dc.read_values(
        t=[10, 10, 10, 20],
        seq=[2, 0, 1, 3],
        ok=[True, True, False, True],
        session=test_session,
    )
    assert tied.group_runs(
        "ok", time="t", order_by=("t", "seq"), index="run_idx"
    ).order_by("run_idx").to_list() == [(0, 10, 10, 0, 1), (1, 10, 20, 10, 2)]

    # Nullable time rows are excluded; nullable order_by uses NULLS LAST.
    null_c = dc.read_values(
        e=["A"] * 4,
        t=[1.0, None, 2.0, 3.0],
        seq=[None, 0, 1, 2],
        ok=[True, True, False, True],
        output={"e": str, "t": float | None, "seq": int | None, "ok": bool},
        session=test_session,
    )
    assert null_c.group_runs("ok", time="t", partition_by="e").order_by(
        "start"
    ).to_list() == [("A", 1.0, 1.0, 0.0, 1), ("A", 3.0, 3.0, 0.0, 1)]
    assert null_c.group_runs(
        "ok", time="t", partition_by="e", order_by="seq"
    ).to_list() == [("A", 1.0, 3.0, 2.0, 2)]


def test_group_runs_max_gap_numeric(test_session):
    step_chain = dc.read_values(
        id=["a"] * 7,
        step=[1, 2, 3, 5, 6, 7, 8],
        ok=[True, True, True, True, True, False, True],
        val=[10, 20, 30, 40, 50, 60, 70],
        session=test_session,
    )
    step_runs = step_chain.group_runs(
        "ok",
        time="step",
        partition_by="id",
        max_gap=1,
        index="run_idx",
        total=func.sum("val"),
    )
    assert step_runs.order_by("run_idx").to_list() == [
        ("a", 0, 1, 3, 2, 3, 60),
        ("a", 1, 5, 6, 1, 2, 90),
        ("a", 2, 8, 8, 0, 1, 70),
    ]

    # Large max_gap must NOT bridge across a False row
    bridge = dc.read_values(
        t=[1.0, 2.0, 3.0], ok=[True, False, True], session=test_session
    )
    assert bridge.group_runs("ok", time="t", max_gap=100.0, index="run_idx").order_by(
        "run_idx"
    ).to_list() == [(0, 1.0, 1.0, 0.0, 1), (1, 3.0, 3.0, 0.0, 1)]

    # max_gap=0 keeps equal timestamps together; descending order uses abs()
    dup_t = dc.read_values(
        t=[3.0, 3.0, 1.0], ok=[True, True, True], session=test_session
    )
    assert dup_t.group_runs(
        "ok", time="t", order_by=C("t").desc(), max_gap=0, index="run_idx"
    ).order_by("run_idx").to_list() == [(0, 3.0, 3.0, 0.0, 2), (1, 1.0, 1.0, 0.0, 1)]


def test_group_runs_datetime_and_max_gap(test_session):
    t0 = datetime(2025, 1, 1, 0, 0, 0, tzinfo=UTC)
    s = lambda sec: t0 + timedelta(seconds=sec)  # noqa: E731
    chain = dc.read_values(
        e=["A"] * 6,
        ts=[t0, s(2.5), s(4.0), s(10.0), s(12.0), s(20.0)],
        ok=[True, True, False, True, True, True],
        session=test_session,
    )

    runs = chain.group_runs("ok", time="ts", partition_by="e", index="run_idx")
    assert [runs.schema[k] for k in ("start", "end", "duration")] == [
        datetime,
        datetime,
        float,
    ]
    assert runs.order_by("run_idx").to_list() == [
        ("A", 0, t0, s(2.5), 2.5, 2),
        ("A", 1, s(10.0), s(20.0), 10.0, 3),
    ]

    for gap in (5.0, timedelta(seconds=5)):
        gapped = chain.group_runs(
            "ok", time="ts", partition_by="e", max_gap=gap, index="run_idx"
        )
        assert gapped.order_by("run_idx").to_list() == [
            ("A", 0, t0, s(2.5), 2.5, 2),
            ("A", 1, s(10.0), s(12.0), 2.0, 2),
            ("A", 2, s(20.0), s(20.0), 0.0, 1),
        ]

    dt_chain = dc.read_values(
        ts=[t0, t0 + timedelta(seconds=2, microseconds=50)],
        ok=[True, True],
        session=test_session,
    )
    for us, expected_cnt in ((50, 1), (49, 2)):
        assert (
            dt_chain.group_runs(
                "ok", time="ts", max_gap=timedelta(seconds=2, microseconds=us)
            ).count()
            == expected_cnt
        )


def test_group_runs_datetime_diff_portable_sql(test_session):
    from sqlalchemy.dialects import postgresql

    from datachain.sql.duckdb import duckdb_dialect

    t0 = datetime(2025, 1, 1, 0, 0, 0, tzinfo=UTC)
    chain = dc.read_values(
        e=["a", "a"],
        ts=[t0, t0 + timedelta(seconds=2.5)],
        ok=[True, True],
        session=test_session,
    ).save("sql_dt_runs_src")
    runs = chain.group_runs("ok", time="ts", partition_by="e", max_gap=5.0)
    compiled_duckdb = str(
        runs._query.apply_steps().select().compile(dialect=duckdb_dialect)
    ).lower()
    assert "unixepoch" not in compiled_duckdb
    assert "epoch_us(" in compiled_duckdb

    expr = _datetime_diff_seconds(sa.column("end_ts"), sa.column("start_ts"))
    assert "epoch_us(" in str(expr.compile(dialect=duckdb_dialect))
    assert "dateDiff('microsecond'," in str(expr.compile(dialect=clickhouse_dialect()))

    with pytest.raises(NotImplementedError):
        expr.compile(dialect=postgresql.dialect())


def test_group_runs_aggregates(test_session):
    chain = dc.read_values(
        id=["r1"] * 4,
        t=[1, 2, 3, 4],
        speed=[10.0, 20.0, 1.0, 30.0],
        joint=[Joint(torque=v) for v in (1.5, 3.5, 99.0, 2.0)],
        tag=["a", "b", "c", "d"],
        opt_val=[5, None, 100, None],
        output={
            "id": str,
            "t": int,
            "speed": float,
            "joint": Joint,
            "tag": str,
            "opt_val": int | None,
        },
        session=test_session,
    )
    runs = chain.group_runs(
        C("speed") > 5.0,
        time="t",
        partition_by="id",
        index="run_idx",
        peak_torque=func.max("joint.torque"),
        mean_speed=func.avg("speed"),
        min_speed=func.min("speed"),
        sum_t=func.sum("t"),
        valid_opts=func.count("opt_val"),
        max_opt=func.max("opt_val"),
        tags=func.collect("tag"),
        tag_str=func.concat("tag", separator=","),
        expr_sum=func.sum(C("t") + func.string.length("tag")),
        pass_at_k=Func(
            "pass_at_k",
            lambda n, s, k: n + s + k,
            cols=[func.count(), func.sum("t")],
            args=[5],
            result_type=int,
        ),
        pass_hat_k=Func(
            "pass_hat_k",
            lambda n, s, k: n * k + s,
            cols=[func.count(), func.sum("t")],
            args=[2],
            result_type=int,
        ),
    )
    assert runs.schema["peak_torque"] is float
    assert runs.schema["valid_opts"] is int
    assert runs.schema["max_opt"] == (int | None)
    assert runs.schema["tags"] == list[str]
    assert runs.schema["tag_str"] is str
    assert runs.schema["expr_sum"] is int
    assert runs.schema["pass_at_k"] is int
    assert runs.schema["pass_hat_k"] is int
    assert runs.order_by("run_idx").to_list() == [
        ("r1", 0, 1, 2, 1, 2, 3.5, 15.0, 10.0, 3, 1, 5, ["a", "b"], "a,b", 5, 10, 7),
        ("r1", 1, 4, 4, 0, 1, 2.0, 30.0, 30.0, 4, 0, None, ["d"], "d", 5, 10, 6),
    ]


def test_group_runs_unions_nested_optional_and_exprs(test_session):
    opt2 = dc.read_values(
        outer=[
            _OptOuter(inner=_OptInner(x=1)),
            _OptOuter(inner=_OptInner(x=1)),
            _OptOuter(inner=None),
        ],
        t=[0, 1, 0],
        ok=[True, True, True],
        output={"outer": _OptOuter | None, "t": int, "ok": bool},
        session=test_session,
    )
    assert sorted(
        opt2.group_runs("ok", time="t", partition_by="outer.inner.x").to_list(),
        key=lambda r: (r[1], r[4]),
    ) == [
        (_OptOuter(inner=None), 0, 0, 0, 1),
        (_OptOuter(inner=_OptInner(x=1)), 0, 1, 1, 2),
    ]
    assert "sys" in opt2.group_runs("ok", time="t", partition_by="sys.id").schema

    union_c = dc.read_values(
        block=[
            _TextBlock(name="a", score=1.5),
            _TextBlock(name="a", score=1.5),
            _TextBlock(name="a", score=2.5),
            _ImageBlock(w=3),
        ],
        t=[0, 1, 2, 0],
        s=["xx", "yy", "zz", "ww"],
        flag=[False, False, False, True],
        output={"block": _TextBlock | _ImageBlock, "t": int, "s": str, "flag": bool},
        session=test_session,
    )
    by_union = union_c.group_runs(
        func.and_(
            (C("t") + func.string.length("s")) >= 2,
            ~(C("flag") == True),  # noqa: E712
        ),
        time="t",
        partition_by="block",
    )
    assert sorted(by_union.to_list(), key=lambda r: (r[1], r[2])) == [
        (_TextBlock(name="a", score=1.5), 0, 1, 1, 2),
        (_TextBlock(name="a", score=2.5), 2, 2, 0, 1),
    ]

    by_col_and_c = union_c.group_runs(
        union_c.c("t") >= 0,
        time=C("t"),
        partition_by=C("block"),
        order_by=union_c.c("block.score"),
    )
    assert by_col_and_c.count() == 3

    for bad_part in ("block.name", C("block.name"), union_c.c("block.name")):
        with pytest.raises(DataChainColumnError, match="union field"):
            union_c.group_runs("flag", time="t", partition_by=bad_part)

    projected = union_c.mutate(block_name=C("block.name")).group_runs(
        ~(C("flag") == True),  # noqa: E712
        time="t",
        partition_by="block_name",
    )
    assert projected.to_list() == [("a", 0, 2, 2, 3)]


def test_group_runs_after_unnest(unnest_session):
    chain = dc.read_values(
        rollout_id=["r1", "r2"],
        events=[
            [
                Event(step=i, name="e", score=s)
                for i, s in enumerate((0.9, 0.8, 0.1, 0.95))
            ],
            [Event(step=i, name="e", score=s) for i, s in enumerate((0.2, 0.85, 0.9))],
        ],
        session=unnest_session,
    )
    runs = chain.unnest("events", output="ev").group_runs(
        C("ev.score") >= 0.8,
        time="ev.step",
        partition_by="rollout_id",
        index="run_idx",
        peak=func.max("ev.score"),
    )
    assert runs.order_by("rollout_id", "run_idx").to_list() == [
        ("r1", 0, 0, 1, 1, 2, 0.9),
        ("r1", 1, 3, 3, 0, 1, 0.95),
        ("r2", 0, 1, 2, 1, 2, 0.9),
    ]


def test_group_runs_after_unnest_keep_empty_nullable_index(unnest_session):
    chain = dc.read_values(
        rollout_id=["r1", "empty", "r2"],
        scores=[[0.9, 0.8, 0.1, 0.95], [], [0.2, 0.85, 0.9]],
        session=unnest_session,
    )
    unnested = chain.unnest("scores", output="score", index="idx", keep_empty=True)
    assert unnested.schema["idx"] == (int | None)

    expected = [
        ("r1", 0, 0, 1, 1, 2, 0.9),
        ("r1", 1, 3, 3, 0, 1, 0.95),
        ("r2", 0, 1, 2, 1, 2, 0.9),
    ]
    runs = unnested.group_runs(
        C("score") >= 0.8,
        time="idx",
        partition_by="rollout_id",
        index="run_idx",
        peak=func.max("score"),
    )
    assert runs.order_by("rollout_id", "run_idx").to_list() == expected

    runs_gap = unnested.group_runs(
        C("score") >= 0.8,
        time="idx",
        partition_by="rollout_id",
        max_gap=1,
        index="run_idx",
        peak=func.max("score"),
    )
    assert runs_gap.order_by("rollout_id", "run_idx").to_list() == expected


def test_group_runs_sql_paths_and_hashing(test_session):
    chain = dc.read_values(
        e=["a", "a"], t=[1.0, 2.0], val=[1, 2], session=test_session
    ).save("sql_runs_src")
    dialect = test_session.catalog.warehouse.db.dialect

    def compile_sql(r, d=dialect):
        return str(r._query.apply_steps().select().compile(dialect=d)).lower()

    r_fast = chain.group_runs(C("val") > 0, time="t", partition_by="e")
    assert any(isinstance(s, SQLGroupRuns) for s in r_fast._query.steps)
    assert not any(isinstance(s, UDFStep) for s in r_fast._query.steps)
    sql_fast = compile_sql(r_fast)
    assert "sum(case" in sql_fast
    assert "lag(" not in sql_fast
    assert "partition by" in sql_fast
    assert "sum(case" in compile_sql(r_fast, clickhouse_dialect())

    r_no_part = chain.group_runs(C("val") > 0, time="t")
    assert "partition by" not in compile_sql(r_no_part)

    r_idx = chain.group_runs(C("val") > 0, time="t", partition_by="e", index="run_idx")
    assert "lag(" not in compile_sql(r_idx)
    assert "row_number()" in compile_sql(r_idx)

    r_gap = chain.group_runs(C("val") > 0, time="t", partition_by="e", max_gap=5.0)
    assert "lag(" in compile_sql(r_gap)

    variants = [
        r_fast,
        r_no_part,
        r_idx,
        r_gap,
        chain.group_runs(C("val") > 1, time="t", partition_by="e"),
        chain.group_runs(
            C("val") > 0, time="t", partition_by="e", peak=func.max("val")
        ),
        chain.group_runs(C("val") > 0, order_by="t", partition_by="e"),
    ]
    hashes = [r._query.steps[-1].hash_inputs() for r in variants]
    dup = chain.group_runs(C("val") > 0, time="t", partition_by="e")
    assert hashes[0] == dup._query.steps[-1].hash_inputs()
    assert len(set(hashes)) == len(hashes)


_WIN = func.window(partition_by="e", order_by="t")
_P, _C, _S = DataChainParamsError, DataChainColumnError, SignalResolvingError
_GR_ERRS: list[tuple[tuple[Any, ...], dict[str, Any], type[Exception], str | None]] = [
    ((), {"time": "t"}, _P, "at least one condition"),
    (("ok",), {}, _P, "at least one of 'time' or 'order_by'"),
    (("ok",), {"order_by": "t", "max_gap": 1.0}, _P, "'max_gap' requires 'time'"),
    (("ok",), {"time": "t", "max_gap": -0.1}, _P, "max_gap"),
    (("ok",), {"time": "t", "max_gap": True}, _P, "max_gap"),
    (("ok",), {"time": "t", "max_gap": timedelta(seconds=5)}, _P, "max_gap"),
    (("ok",), {"time": "t", "max_gap": float("nan")}, _P, "max_gap"),
    (("ok",), {"time": "s"}, _C, r"numeric .* or datetime"),
    (("ok",), {"time": "missing"}, _S, None),
    (("s",), {"time": "t"}, _C, "must be boolean"),
    ((C("t") + 1,), {"time": "t"}, _P, "boolean predicate"),
    ((C("t").desc(),), {"time": "t"}, _P, "ORDER BY"),
    ((func.row_number().over(_WIN) == 1,), {"time": "t"}, _P, "window functions"),
    ((func.max("t") > 0,), {"time": "t"}, _P, "aggregate functions"),
    (("ok",), {"time": "t", "order_by": []}, _P, "must not be empty"),
    (("ok",), {"order_by": func.max("t")}, _P, "aggregate functions"),
    (("ok",), {"time": "t", "index": "a.b"}, _P, "Invalid index"),
    (("ok",), {"time": "t", "index": "sys__id"}, _C, "reserved for system"),
    (("ok",), {"time": "t", "peak": "t"}, _C, "expected Func object"),
    (("ok",), {"time": "t", "n": func.string.length("s")}, _P, "aggregate function"),
    (
        ("ok",),
        {
            "time": "t",
            "p": Func(
                "pass_at_k",
                lambda n, c, k: n + c + k,
                cols=["t", "start"],
                args=[1],
                result_type=float,
            ),
        },
        _P,
        "aggregate function",
    ),
    (
        ("ok",),
        {
            "time": "t",
            "p": Func(
                "pass_hat_k",
                lambda n, c, k: n + c + k,
                cols=["t", "start"],
                args=[1],
                result_type=float,
            ),
        },
        _P,
        "aggregate function",
    ),
    (("ok",), {"time": "t", "r": func.first("t")}, _P, "window functions"),
    (("ok",), {"time": "t", "r": func.sum(func.max("t"))}, _P, "nest aggregate"),
    (("ok",), {"time": "t", "d": func.min("doc")}, _P, "complex object"),
    (("ok",), {"time": "t", "bad": func.max("t") + C("t")}, _P, "unaggregated"),
    (("ok",), {"time": "t", "bad": func.max(sa.func.row_number())}, _P, "window"),
    (("ok",), {"partition_by": "start", "time": "t"}, _C, "conflicts with reserved"),
    (("ok",), {"time": "t", "index": "duration"}, _C, "conflicts with"),
    (("ok",), {"time": "t", "partition_by": "e", "e": func.count()}, _C, "conflicts"),
    (("ok",), {"time": "t", "end": func.count()}, _C, "conflicts with"),
]


@pytest.mark.parametrize(("args", "kwargs", "exc", "match"), _GR_ERRS)
def test_group_runs_errors(test_session, args, kwargs, exc, match):
    chain = dc.read_values(
        e=["a"],
        start=[1],
        t=[1.0],
        s=["text"],
        ok=[True],
        doc=[Doc(title="d", tags=["x"])],
        session=test_session,
    )
    with pytest.raises(exc, match=match):
        chain.group_runs(*args, **kwargs)


def test_group_runs_derived_and_sibling_columns(test_session):
    chain = dc.read_values(
        ep=["e1", "e1", "e1", "e1", "e1", "e2", "e2"],
        t=[1, 2, 3, 4, 5, 1, 2],
        active=[True, True, False, True, True, True, True],
        failed=[True, False, True, True, True, False, False],
        val=[10, 20, 99, 30, 50, 5, 15],
        session=test_session,
    )

    runs = chain.group_runs(
        "active",
        time="t",
        partition_by="ep",
        index="run_idx",
        label=func.case(
            (C("fail_rate") >= 0.75, "critical"),
            (C("fail_rate") > 0.0, "warn"),
            else_="clean",
        ),
        fail_rate=C("n_fail") / C("count"),
        density=C("count") / C("duration"),
        n_fail=func.count(where=C("failed")),
        span=C("end") - C("start"),
        ep_len=func.string.length("ep") + C("run_idx"),
    ).order_by("ep", "run_idx")

    cols = [
        "ep",
        "run_idx",
        "start",
        "end",
        "duration",
        "count",
        "label",
        "fail_rate",
        "density",
        "n_fail",
        "span",
        "ep_len",
    ]
    assert list(runs.schema) == cols
    expected = [
        ("e1", 0, 1, 2, 1, 2, "warn", 0.5, 2.0, 1, 1, 2),
        ("e1", 1, 4, 5, 1, 2, "critical", 1.0, 2.0, 2, 1, 3),
        ("e2", 0, 1, 2, 1, 2, "clean", 0.0, 2.0, 0, 1, 2),
    ]
    assert runs.to_list(*cols) == expected
    assert runs.persist().order_by("ep", "run_idx").to_list(*cols) == expected

    # Derived-only (with time= and with order_by= only)
    derived_only = chain.group_runs(
        "active", time="t", partition_by="ep", rate=C("count") / C("duration")
    ).order_by("ep", "start")
    assert derived_only.to_list("ep", "count", "rate") == [
        ("e1", 2, 2.0),
        ("e1", 2, 2.0),
        ("e2", 2, 2.0),
    ]
    order_only = chain.group_runs(
        "active", order_by="t", partition_by="ep", doubled=C("count") * 2
    ).order_by("ep", "count")
    assert order_only.to_list("ep", "doubled") == [("e1", 4), ("e1", 4), ("e2", 4)]

    w = func.window(partition_by="ep", order_by="t")
    for kw, match in [
        ({"time": "t", "a": C("b") + 1, "b": C("a") + 1}, r"Cyclic.*group_runs"),
        ({"time": "t", "bad": C("val") + C("count")}, "non-aggregated input column"),
        ({"order_by": "t", "bad": C("duration")}, "unknown column"),
        (
            {"time": "t", "s": func.sum("val"), "bad": func.count(where=C("s") > 0)},
            "sibling",
        ),
        (
            {"time": "t", "bad": C("count") + func.row_number().over(w)},
            "window functions",
        ),
    ]:
        with pytest.raises(DataChainParamsError, match=match):
            chain.group_runs("active", partition_by="ep", **kw)
