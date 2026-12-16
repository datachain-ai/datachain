"""Wide and deep schema scale guardrails across chain operations."""

from typing import Any

from pydantic import create_model

import datachain as dc
from datachain import C, DataModel


def _make_wide_model(name: str = "_WideModel200") -> type[DataModel]:
    fields: dict[str, Any] = {f"f_{i}": (int, 0) for i in range(200)}
    return create_model(name, __base__=DataModel, **fields)


def test_deep_nested_union_schema_roundtrip(test_session):
    """6-level nested union ``DataModel`` builds, persists, and reads back cleanly."""

    class _Alt(DataModel):
        y: int = 0

    base_cls: type[DataModel] = type(
        "_Base0", (DataModel,), {"__annotations__": {"x": int}}
    )
    curr = base_cls
    deep_val: Any = base_cls(x=42)
    for depth in range(1, 7):
        curr = create_model(
            f"_ChainNode{depth}",
            __base__=DataModel,
            next=(curr | _Alt, ...),
            leaf=(int, 0),
        )
        deep_val = curr(next=deep_val, leaf=depth)

    chain = dc.read_values(
        id=[1, 2],
        root=[deep_val, curr(next=_Alt(y=1), leaf=7)],
        output={"id": int, "root": curr},
        session=test_session,
    )
    assert chain.order_by("id").to_values("root") == [
        deep_val,
        curr(next=_Alt(y=1), leaf=7),
    ]
    saved = chain.save("deep_nested_union")
    assert saved.order_by("id").to_values("root") == [
        deep_val,
        curr(next=_Alt(y=1), leaf=7),
    ]


def test_wide_schema_filter_order_distinct_merge_iter(test_session):
    """Running filter, order, distinct, and outer merge on a 200-field model works."""
    wide = _make_wide_model()
    chain = dc.read_values(
        id=[1, 2],
        w=[wide(f_0=11, f_199=99), wide(f_0=22, f_199=88)],
        session=test_session,
    )
    other = dc.read_values(id=[1], extra=["ok"], session=test_session)

    hot = (
        chain.filter(C("id") > 0)
        .order_by("id")
        .distinct("id")
        .merge(other, on="id", inner=False)
    )
    rows = sorted(hot.to_iter("id", "extra", "w.f_0", "w.f_199"), key=lambda r: r[0])
    assert rows == [(1, "ok", 11, 99), (2, None, 22, 88)]
