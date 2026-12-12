"""Observable wide/deep schema and SQL-growth guardrails across chain ops."""

from typing import Any

import pytest
from pydantic import create_model

import datachain as dc
from datachain import C, DataModel, func


class _Box(DataModel):
    a: int = 0


def _make_wide_model(name: str = "_WideModel200") -> type[DataModel]:
    fields: dict[str, Any] = {f"f_{i}": (int, 0) for i in range(200)}
    return create_model(name, __base__=DataModel, **fields)


def test_deep_nested_union_schema_roundtrip(test_session):
    """6-level nested union ``DataModel`` builds, persists, and reads back cleanly."""

    class _Alt(DataModel):
        y: int = 0

    curr: type[DataModel] = type(
        "_Base0", (DataModel,), {"__annotations__": {"x": int}}
    )
    for depth in range(1, 7):
        curr = create_model(
            f"_ChainNode{depth}",
            __base__=DataModel,
            next=(curr | _Alt, ...),
            leaf=(int, 0),
        )

    chain = dc.read_values(
        id=[1],
        root=[curr(next=_Alt(y=1), leaf=7)],
        output={"id": int, "root": curr},
        session=test_session,
    )
    assert chain.to_values("root.leaf") == [7]
    saved = chain.save("deep_nested_union")
    assert saved.to_values("root.leaf") == [7]


def test_wide_schema_interleaved_filter_mutate_succeeds(test_session):
    """Interleaving 10 ``filter`` and ``mutate`` calls on a 200-field model succeeds."""
    wide = _make_wide_model()
    chain = dc.read_values(id=[1, 2], w=[wide(), wide()], session=test_session)

    cur = chain
    for i in range(10):
        cur = cur.filter(C("id") > 0).mutate(**{f"m_{i}": C(f"w.f_{i}") + 1})
    assert cur.order_by("id").to_values("m_9") == [1, 1]


def test_wide_schema_forty_chained_mutates_succeeds(test_session):
    """Chaining 40 ``mutate()`` calls on a 200-field model executes under SQL limits."""
    wide = _make_wide_model()
    chain = dc.read_values(id=[1, 2], w=[wide(), wide()], session=test_session)

    forty_mutates = chain
    for i in range(40):
        forty_mutates = forty_mutates.mutate(**{f"m_{i}": C(f"w.f_{i}") + 1})
    assert forty_mutates.order_by("id").to_values("m_39") == [1, 1]


@pytest.mark.parametrize(
    ("column", "output", "write", "read", "expected"),
    [
        ({"x": [0, 1]}, {"x": int}, "x", "x", [80, 81]),
        (
            {"m": [_Box(a=0), _Box(a=1)]},
            {"m": _Box},
            "m__a",
            "m.a",
            [80, 81],
        ),
        (
            {"m": [_Box(a=0), None]},
            {"m": _Box | None},
            "m__a",
            "m.a",
            [80, None],
        ),
        (
            {"v": [0, "s"]},
            {"v": int | str},
            "v__int",
            "v.int",
            [80, None],
        ),
    ],
    ids=["scalar", "required_model", "optional_model", "union"],
)
def test_narrow_schema_eighty_chained_mutates_succeeds(
    test_session, column, output, write, read, expected
):
    """Chaining 80 ``mutate()`` calls across shapes avoids query limits."""
    chain = dc.read_values(
        id=[1, 2], **column, output={"id": int, **output}, session=test_session
    )
    for _ in range(80):
        chain = chain.mutate(**{write: C(read) + 1})
    assert chain.order_by("id").to_values(read) == expected


def test_mutate_chained_steps_isolate_previous_values(test_session):
    """Separate chained ``mutate()`` steps read values from the preceding step."""
    chain = dc.read_values(id=[1, 2], x=[10, 20], session=test_session)
    overwritten = (
        chain.mutate(y=C("x") + 1).mutate(x=99).save("chained_mutate_overwrite")
    )
    assert overwritten.order_by("id").to_list("y", "x") == [(11, 99), (21, 99)]

    dependent = (
        chain.mutate(x=C("x") + 1).mutate(y=C("x") * 2).save("chained_mutate_dep")
    )
    assert dependent.order_by("id").to_list("x", "y") == [(11, 22), (21, 42)]


def test_mutate_step_isolation_across_filter_window_and_limit(test_session):
    """Step boundaries preserve exact semantics across ``filter``, window, ``limit``."""
    base = dc.read_values(
        id=[1, 2, 3], x=[10, 20, 30], g=[1, 1, 2], session=test_session
    )
    w = func.window(partition_by="g", order_by="id")

    assert (
        base.mutate(x=C("x") + 1)
        .filter(C("x") > 11)
        .mutate(x=C("x") * 2)
        .order_by("id")
        .to_list("id", "x")
    ) == [(2, 42), (3, 62)]
    assert (
        base.mutate(rn=func.row_number().over(w))
        .filter(C("rn") == 1)
        .order_by("id")
        .to_values("id")
    ) == [1, 3]
    assert (
        base.mutate(x=C("x") + 1)
        .order_by("x", descending=True)
        .limit(1)
        .mutate(x=C("x") * 2)
        .to_list("id", "x")
    ) == [(3, 62)]


def test_wide_schema_filter_order_distinct_merge_iter(test_session):
    """Running filter, order, distinct, and outer merge on a 200-field model works."""
    wide = _make_wide_model()
    chain = dc.read_values(id=[1, 2], w=[wide(), wide()], session=test_session)
    other = dc.read_values(id=[1], extra=["ok"], session=test_session)

    hot = (
        chain.filter(C("id") > 0)
        .order_by("id")
        .distinct("id")
        .merge(other, on="id", inner=False)
    )
    rows = sorted(hot.to_iter("id", "extra"), key=lambda r: r[0])
    assert rows == [(1, "ok"), (2, None)]
