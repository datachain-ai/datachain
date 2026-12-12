"""Observable shared-expression DAG execution and linear schema-build tests."""

import sys

import pytest

import datachain as dc
from datachain import C, DataModel, func


def test_shared_dag_end_to_end_execution(test_session):
    """Shared-subexpression DAG expressions (depth 4) evaluate and persist cleanly."""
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


_DAG_SPECS = {
    "greatest": (lambda: C("x") + 1, lambda e: func.greatest(e, e)),
    "ifelse": (
        lambda: func.greatest(C("x"), 0),
        lambda e: func.ifelse(C("x") > 0, e, e),
    ),
    "cast": (lambda: C("x"), lambda e: func.cast(e, int)),
    "div_add": (lambda: C("x") / C("y"), lambda e: e + e),
    "add": (lambda: C("x") + 1, lambda e: e + e),
    "mul": (lambda: C("x") * 2, lambda e: e * e),
    "sub": (lambda: C("x"), lambda e: e - e),
    "and": (lambda: C("x") > 0, lambda e: e & e),
    "or": (lambda: C("x") > 0, lambda e: e | e),
    "not_and": (lambda: ~(C("x") > 0), lambda e: e & e),
}


def _build_dag_family(family: str):
    """Build a depth-64 shared-subexpression DAG for one operator family."""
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
    ("family", "mode", "expected_type"),
    [
        ("greatest", "mutate", int),
        ("ifelse", "mutate", int),
        ("cast", "mutate", int),
        ("div_add", "mutate", float),
        ("add", "mutate", int),
        ("mul", "mutate", int),
        ("sub", "mutate", int),
        ("and", "filter", int),
        ("or", "filter", int),
        ("not_and", "filter", int),
        ("greatest", "nested_write", int),
        ("greatest", "nested_opt_write", int),
        ("greatest", "merge_on", int),
    ],
    ids=[
        "greatest",
        "ifelse",
        "cast",
        "div_add",
        "add",
        "mul",
        "sub",
        "and",
        "or",
        "not_and",
        "nested_write",
        "nested_opt_write",
        "merge_on",
    ],
)
def test_shared_dag_depth_64_schema_build(test_session, family, mode, expected_type):
    """Schema type inference stays linear over depth-64 shared-subexpression DAGs."""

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
    expr = _build_dag_family(family)
    if mode == "filter":
        out = chain.filter(expr)
        assert out.schema["x"] is expected_type
    elif mode == "nested_write":
        out = chain.mutate(m__a=expr)
        assert out.schema["m"] is _Rec
    elif mode == "nested_opt_write":
        opt_expr = C("m_opt.a") + 1
        for _ in range(64):
            opt_expr = func.greatest(opt_expr, opt_expr)
        out = chain.mutate(m_opt__a=opt_expr)
        assert out.schema["m_opt"] == _Rec | None
    elif mode == "merge_on":
        out = chain.merge(chain, on=expr)
        assert out.schema["x"] is expected_type
    else:
        out = chain.mutate(res=expr)
        assert out.schema["res"] is expected_type
