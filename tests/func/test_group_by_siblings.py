import pytest
import sqlalchemy as sa

import datachain as dc
from datachain import C, DataModel, func
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.dataset import SQLGroupBy, SQLMutate, SQLSelect


def test_group_by_derived_chains_order_and_batching(test_session):
    base = dc.read_values(
        task=["t1", "t1", "t1", "t1", "t2", "t2"],
        ok=[1, 1, 0, 1, 0, 0],
        score=[2.0, 6.0, 4.0, 4.0, 5.0, 5.0],
        session=test_session,
    )
    n0 = len(base._query.steps)

    pure = base.group_by(low=func.min("score"), partition_by="task")
    assert [type(s) for s in pure._query.steps[n0:]] == [SQLGroupBy]

    # Layer 1: pass_rate, delta, low_copy; Layer 2: status, flag -> 2 SQLMutates
    g = base.group_by(
        n_ok=func.sum("ok"),
        n_total=func.count(),
        low=func.min("score"),
        high=func.max("score"),
        pass_rate=C("n_ok") / C("n_total"),
        delta=C("high") - C("low"),
        low_copy=C("low"),
        status=func.case((C("delta") > 0, "varied"), else_="flat"),
        flag=func.ifelse(C("pass_rate") >= 0.5, True, False),
        partition_by="task",
    )
    assert [type(s) for s in g._query.steps[n0:]] == [SQLGroupBy, SQLMutate, SQLMutate]
    rows = g.order_by("task").to_list(
        "task", "pass_rate", "delta", "low_copy", "status", "flag"
    )
    assert rows == [
        ("t1", 0.75, 4.0, 2.0, "varied", True),
        ("t2", 0.0, 0.0, 5.0, "flat", False),
    ]

    # Out-of-order kwargs preserve output order via trailing SQLSelect
    reordered = base.group_by(
        status=func.case((C("delta") > 0, "varied"), else_="flat"),
        delta=C("high") - C("low"),
        low=func.min("score"),
        high=func.max("score"),
        partition_by="task",
    )
    assert [type(s) for s in reordered._query.steps[n0:]] == [
        SQLGroupBy,
        SQLMutate,
        SQLMutate,
        SQLSelect,
    ]
    assert list(reordered.signals_schema.values) == [
        "task",
        "status",
        "delta",
        "low",
        "high",
    ]
    assert reordered.order_by("task").to_list() == [
        ("t1", "varied", 4.0, 2.0, 6.0),
        ("t2", "flat", 0.0, 5.0, 5.0),
    ]


def test_group_by_partition_keys_global_and_derived_only(test_session):
    class Meta(DataModel):
        task: str
        ignored: int

    chain = dc.read_values(
        task=["t1", "t1", "t2"],
        meta=[
            Meta(task="t_1", ignored=1),
            Meta(task="t_1", ignored=2),
            Meta(task="t_2", ignored=3),
        ],
        score=[10, 20, 30],
        session=test_session,
    )
    r1 = chain.group_by(
        total=func.sum("score"),
        slug=func.string.replace("meta.task", "_", "-"),
        partition_by="meta.task",
    )
    assert r1.order_by("meta.task").to_list("meta.task", "total", "slug") == [
        ("t_1", 30, "t-1"),
        ("t_2", 30, "t-2"),
    ]
    r2 = chain.group_by(
        n=func.count(), hi=C("gr_0") * 10 + 9, partition_by=C("score") // 10
    )
    assert r2.order_by("gr_0").to_list("gr_0", "hi") == [(1, 19), (2, 29), (3, 39)]
    part = func.string.replace("meta.task", "_", "").label("norm")
    r3 = chain.group_by(
        total=func.sum("score"),
        out=func.string.length("norm") + C("total"),
        partition_by=part,
    )
    assert r3.order_by("norm").to_list("norm", "out") == [("t1", 32), ("t2", 32)]

    glob = chain.group_by(
        total=func.sum("score"), n=func.count(), avg=C("total") / C("n")
    )
    assert glob.to_records() == [{"total": 60, "n": 3, "avg": 20.0}]
    d_only = chain.group_by(
        tag=C("task") + "_x", tag2=C("tag") + "_y", partition_by="task"
    )
    assert d_only.order_by("task").to_list("task", "tag2") == [
        ("t1", "t1_x_y"),
        ("t2", "t2_x_y"),
    ]
    assert chain.group_by(tag=func.literal("ok")).to_records() == [{"tag": "ok"}]


def test_group_by_where_derived_and_having(test_session):
    tasks = dc.read_values(
        task=["t1", "t1", "t2", "t2", "t3"],
        version=["v1", "v2", "v1", "v2", "v1"],
        pass_rate=[0.8, 0.5, 0.4, 0.9, 1.0],
        session=test_session,
    )
    diff = tasks.group_by(
        v1=func.max("pass_rate", where=C("version") == "v1"),
        v2=func.max("pass_rate", where=C("version") == "v2"),
        delta=C("v2") - C("v1"),
        change=func.case(
            (C("delta") < 0, "regressed"),
            (C("delta") > 0, "improved"),
            else_="unchanged",
        ),
        n_v2=func.count(where=C("version") == "v2"),
        partition_by="task",
        having=[
            (C("n_v2") >= 1) & (C("task") != "t3"),
            func.not_(func.isnone("delta")),
        ],
    )
    rows = diff.persist().order_by("task").to_list("task", "delta", "change")
    assert rows[0][0] == "t1" and rows[0][1] == pytest.approx(-0.3)
    assert rows[1][0] == "t2" and rows[1][1] == pytest.approx(0.5)
    assert [r[2] for r in rows] == ["regressed", "improved"]
    kept = tasks.group_by(n=func.count(), partition_by="task", having=C("n") >= 2)
    assert kept.order_by("task").to_list("task", "n") == [("t1", 2), ("t2", 2)]
    assert tasks.group_by(n=func.count(), having=C("n") == 5).to_records() == [{"n": 5}]
    assert tasks.group_by(n=func.count(), having=C("n") > 100).to_records() == []


def test_group_by_siblings_and_having_errors(test_session):
    ch = dc.read_values(
        task=["t1", "t2"], score=[1.0, 2.0], raw=[10, 20], session=test_session
    )
    w = func.window(partition_by="task")
    for kw, exc, match in [
        ({"a": C("b") + 1, "b": C("a") + 1}, DataChainParamsError, r"Cyclic.*a -> b"),
        ({"bad": C("raw") + 1}, DataChainParamsError, "non-aggregated input column"),
        ({"bad": C("nope") + 1}, DataChainParamsError, "unknown column"),
        (
            {"v1": func.max("score"), "bad": func.count(where=C("v1") > 0)},
            DataChainParamsError,
            "sibling",
        ),
        (
            {"v1": func.max("score"), "bad": func.count() + C("v1")},
            DataChainParamsError,
            "cannot mix",
        ),
        ({"task": C("n") + 1}, DataChainColumnError, "partition_by name 'task'"),
        ({"a__b": func.count()}, DataChainColumnError, "cannot contain '__'"),
    ]:
        with pytest.raises(exc, match=match):
            ch.group_by(n=func.count(), partition_by="task", **kw)

    for bad_h, match in [
        ("n > 1", "'having'"),
        ([], "'having'"),
        (C("n"), "must evaluate to bool"),
        (func.string.length("task"), "must evaluate to bool"),
        (sa.null(), "must evaluate to bool"),
        (C("n").desc(), "ordering modifiers"),
        (func.count() > 1, "aggregate functions"),
        (func.row_number().over(w) == 1, "window"),
        (C("raw") > 5, "unavailable column"),
    ]:
        with pytest.raises(DataChainParamsError, match=match):
            ch.group_by(n=func.count(), partition_by="task", having=bad_h)
