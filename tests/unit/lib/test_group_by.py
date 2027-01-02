import pytest
import sqlalchemy as sa

from datachain import C, func
from datachain.func.window import inspect_expr
from datachain.lib.dc.group_by import topo_layers
from datachain.lib.utils import DataChainParamsError


def test_contains_aggregate():
    w = func.window(partition_by="task", order_by="score")
    assert all(
        inspect_expr(e)[0]
        for e in (
            func.count(),
            func.sum("x"),
            func.count_distinct("x"),
            func.arg_max("x", "y"),
            func.sum("a") / func.count(),
            func.case((func.count() > 0, func.avg("x")), else_=0.0),
            sa.func.sum(C("x")),
            sa.func.count().filter(C("x") > 0),
        )
    )
    assert not any(
        inspect_expr(e)[0]
        for e in (
            C("a") - C("b"),
            C("a") / C("b"),
            func.case((C("d") < 0, "down"), else_="up"),
            func.literal("v1"),
            func.sum("score").over(w),
            sa.select(sa.func.count()),
        )
    )


def test_extract_referenced_columns():
    assert inspect_expr(C("v2") - C("v1"))[2] == {"v1", "v2"}
    expr = func.case(
        (C("a") > 0, func.string.replace("meta.task", "_", "-")), else_=C("b")
    )
    assert inspect_expr(expr)[2] == {"a", "meta__task", "b"}
    assert inspect_expr(func.literal("x"))[2] == set()
    assert inspect_expr(sa.func.sum(C("x")).over())[2] == set()
    assert inspect_expr(func.sum("score") + C("sib"))[1] == {"sib"}
    cond = func.count(where=(C("v1") > 0) & (C("status") == "ok"))
    assert inspect_expr(cond)[2] == {"v1", "status"}
    assert inspect_expr(cond)[1] == set()


def test_topo_layers():
    deps = {"d": set(), "r": set(), "c": {"d"}, "s": {"d", "r"}, "f": {"c", "s"}}
    assert topo_layers(deps, ["d", "r", "c", "s", "f"]) == [
        ["d", "r"],
        ["c", "s"],
        ["f"],
    ]
    rev = {"c": {"b"}, "b": {"a"}, "a": set()}
    assert topo_layers(rev, ["c", "b", "a"]) == [["a"], ["b"], ["c"]]
    with pytest.raises(DataChainParamsError, match=r"Cyclic.*a -> a"):
        topo_layers({"a": {"a"}}, ["a"])
    with pytest.raises(DataChainParamsError, match=r"Cyclic.*a -> b -> a"):
        topo_layers({"d": {"a"}, "a": {"b"}, "b": {"a"}}, ["d", "a", "b"])
