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


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="pytest-timeout cannot interrupt without killing worker on Windows",
)
@pytest.mark.timeout(30)
def test_shared_dag_depth_64_schema_build(test_session):
    """Schema type inference stays linear over depth-64 shared-subexpression DAGs."""

    class _Rec(DataModel):
        a: int = 0

    chain = dc.read_values(
        x=[1, 2],
        y=[1, 2],
        m=[_Rec(a=1), _Rec(a=2)],
        session=test_session,
    )
    expr = C("x") + 1
    for _ in range(64):
        expr = func.greatest(expr, expr)
    if_expr = func.greatest(C("x"), 0)
    for _ in range(64):
        if_expr = func.ifelse(C("x") > 0, if_expr, if_expr)
    cast_expr = C("x")
    for _ in range(64):
        cast_expr = func.cast(cast_expr, int)
    arith_expr = C("x") / C("y")
    for _ in range(64):
        arith_expr = arith_expr + arith_expr
    add_expr = C("x") + 1
    for _ in range(64):
        add_expr = add_expr + add_expr
    mul_expr = C("x") * 2
    for _ in range(64):
        mul_expr = mul_expr * mul_expr
    sub_expr = C("x")
    for _ in range(64):
        sub_expr = sub_expr - sub_expr
    and_expr = C("x") > 0
    for _ in range(64):
        and_expr = and_expr & and_expr
    or_expr = C("x") > 0
    for _ in range(64):
        or_expr = or_expr | or_expr

    out = (
        chain.filter(sub_expr == 0)
        .filter(and_expr)
        .filter(or_expr)
        .mutate(
            y_g=expr + 1,
            y_if=if_expr,
            y_cast=cast_expr,
            y_arith=arith_expr,
            y_sub=sub_expr,
        )
        .mutate(
            y_add=add_expr,
            y_mul=mul_expr,
            m__a=expr,
        )
    )
    assert out.schema["y_g"] is int
    assert out.schema["y_if"] is int
    assert out.schema["y_cast"] is int
    assert out.schema["y_arith"] is float
    assert out.schema["y_sub"] is int
    assert out.schema["y_add"] is int
    assert out.schema["y_mul"] is int
    assert out.schema["m"] is _Rec
