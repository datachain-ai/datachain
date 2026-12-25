"""Observable shared-expression DAG execution and linear schema-build tests."""

import sys
from collections.abc import Callable
from typing import Any

import pytest

import datachain as dc
from datachain import C, DataModel, func


def test_shared_dag_end_to_end_execution(test_session):
    chain = dc.read_values(x=[1, 2], y=[1, 2], session=test_session)
    expr = C("x") + 1
    for _ in range(4):
        expr = func.greatest(expr, expr)
    if_expr = func.greatest(C("x"), 0)
    for _ in range(4):
        if_expr = func.ifelse(C("x") > 0, if_expr, if_expr)
    cast_expr = C("x")
    for _ in range(4):
        cast_expr = func.cast(cast_expr, int)
    arith_expr = C("x") / C("y")
    for _ in range(4):
        arith_expr = arith_expr + arith_expr
    sub_expr = C("x")
    for _ in range(4):
        sub_expr = sub_expr - sub_expr

    out = (
        chain.filter(sub_expr == 0)
        .mutate(
            y_g=expr + 1,
            y_if=if_expr,
            y_cast=cast_expr,
            y_arith=arith_expr,
            y_sub=sub_expr,
        )
        .save("shared_dag_exec")
    )
    assert out.order_by("x").to_list("y_g", "y_if", "y_cast", "y_arith", "y_sub") == [
        (3, 1, 1, 16.0, 0),
        (4, 2, 2, 16.0, 0),
    ]


_DAG_SPECS: dict[str, tuple[Callable[[], Any], Callable[[Any], Any]]] = {
    "greatest": (lambda: C("x") + 1, lambda e: func.greatest(e, e)),
    "ifelse": (
        lambda: func.greatest(C("x"), 0),
        lambda e: func.ifelse(C("x") > 0, e, e),
    ),
    "cast": (lambda: C("x"), lambda e: func.cast(e, int)),
    "sub": (lambda: C("x"), lambda e: e - e),
    "func_and": (lambda: C("x") > 0, lambda e: func.and_(e, e)),
    "func_or": (lambda: C("x") > 0, lambda e: func.or_(e, e)),
}


def _build_dag_family(family: str):
    init, step = _DAG_SPECS[family]
    e = init()
    for _ in range(64):
        e = step(e)
    return e + 1 if family == "greatest" else e


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="pytest-timeout cannot interrupt without killing worker on Windows",
)
@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    ("family", "mode"),
    [
        ("greatest", "mutate"),
        ("ifelse", "mutate"),
        ("cast", "mutate"),
        ("sub", "mutate"),
        ("func_and", "filter"),
        ("func_or", "filter"),
        ("greatest", "nested_write"),
        ("greatest", "nested_opt_write"),
        ("greatest", "merge_on"),
    ],
    ids=[
        "greatest",
        "ifelse",
        "cast",
        "sub",
        "func_and",
        "func_or",
        "nested_write",
        "nested_opt_write",
        "merge_on",
    ],
)
def test_shared_dag_depth_64_schema_build(test_session, family, mode):
    class _Rec(DataModel):
        a: int = 0

    chain = dc.read_values(
        x=[1, 2],
        y=[1, 2],
        m=[_Rec(a=1), _Rec(a=2)],
        m_opt=[_Rec(a=1), None],
        output={"x": int, "y": int, "m": _Rec, "m_opt": _Rec | None},
        session=test_session,
    )
    if mode == "nested_opt_write":
        opt_expr = C("m_opt.a") + 1
        for _ in range(64):
            opt_expr = func.greatest(opt_expr, opt_expr)
        out = chain.mutate(m_opt__a=opt_expr)
        assert out.schema["m_opt"] == _Rec | None
        return

    expr = _build_dag_family(family)
    if mode == "filter":
        out = chain.filter(expr)
        assert out.schema["x"] is int
    elif mode == "nested_write":
        out = chain.mutate(m__a=expr)
        assert out.schema["m"] is _Rec
    elif mode == "merge_on":
        out = chain.merge(chain, on=expr)
        assert out.schema["x"] is int
    else:
        out = chain.mutate(res=expr)
        assert out.schema["res"] is int


def test_flat_multi_operand_arithmetic_preserves_type_and_nullability(test_session):
    chain = dc.read_values(
        x=[1, 2],
        f=[0.5, 0.5],
        opt=[10, None],
        output={"x": int, "f": float, "opt": int | None},
        session=test_session,
    )
    sum_20 = C("x")
    for _ in range(19):
        sum_20 = sum_20 + C("x")

    out = chain.mutate(
        s_int=sum_20,
        s_float=sum_20 + C("f"),
        s_opt=sum_20 + C("opt"),
    ).save("flat_multi_operand_arith")

    assert out.schema["s_int"] is int
    assert out.schema["s_float"] is float
    assert out.schema["s_opt"] == int | None
    assert out.order_by("x").to_list("s_int", "s_float", "s_opt") == [
        (20, 20.5, 30),
        (40, 40.5, None),
    ]


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="pytest-timeout cannot interrupt without killing worker on Windows",
)
@pytest.mark.timeout(10)
def test_shared_dag_pair_by_and_group_runs_remain_linear(test_session):
    chain = dc.read_values(
        id=[1, 2],
        g=["a", "a"],
        x=[1, 2],
        y=[2, 3],
        session=test_session,
    )
    case_dag = func.case((C("x") > 0, C("x")), else_=C("y"))
    for _ in range(18):
        case_dag = func.case((C("x") > 0, case_dag), else_=case_dag)
    paired = dc.evals.pair_by(chain, by="g", score=case_dag, value="id")
    assert paired.schema["g"] is str

    cond_dag = C("x") - C("y")
    for _ in range(18):
        cond_dag = cond_dag - cond_dag
    runs = chain.group_runs(cond_dag == 0, order_by="id")
    assert runs.schema["count"] is int

    # Shared DAG expression inside group_by() must also stay linear in inspect_expr.
    sum_dag = func.sum("x")
    for _ in range(22):
        sum_dag = sum_dag + sum_dag
    grouped = chain.group_by(partition_by="g", total=sum_dag)
    assert grouped.schema["total"] is int
