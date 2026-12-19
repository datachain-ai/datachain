"""Wide and deep schema scale guardrails across chain operations."""

from typing import Any

import pytest
from pydantic import create_model

import datachain as dc
from datachain import C, DataModel
from datachain.lib.dc.merge import DatasetMergeError


def _make_wide_model(name: str = "_WideModel200") -> type[DataModel]:
    fields: dict[str, Any] = {f"f_{i}": (int, 0) for i in range(200)}
    return create_model(name, __base__=DataModel, **fields)


def test_deep_nested_union_schema_roundtrip(test_session):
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


def test_diff_wide_optional_model_with_optional_children_restores_deleted_row(
    test_session,
):
    class _Child(DataModel):
        v: int

    n = 40
    l_fields: dict[str, Any] = {f"r{i}": (int, 0) for i in range(n)} | {
        f"c{i}": (_Child | None, None) for i in range(n)
    }
    r_fields: dict[str, Any] = {f"r{i}": (int | None, None) for i in range(n)} | {
        f"c{i}": (_Child | None, None) for i in range(n)
    }
    left_cls = create_model("_WideDiffLeft", __base__=DataModel, **l_fields)
    right_cls = create_model("_WideDiffRight", __base__=DataModel, **r_fields)

    l_val = left_cls(c0=_Child(v=1))
    r_ok = right_cls(**{f"r{i}": 1 for i in range(n)}, c0=_Child(v=7))
    r_bad = right_cls(
        **{f"r{i}": (None if i == 0 else 1) for i in range(n)}, c0=_Child(v=9)
    )

    left = dc.read_values(
        k=[l_val], output={"k": left_cls | None}, session=test_session
    )
    right = dc.read_values(
        k=[r_ok, r_bad, None], output={"k": right_cls | None}, session=test_session
    )
    rows = left.diff(
        right, on="k", added=False, modified=False, deleted=True, status_col="st"
    ).to_list("st", "k")
    assert len(rows) == 3
    assert any(st == "D" and k is None for st, k in rows)
    assert any(
        st == "D"
        and k is not None
        and k.r0 == 1
        and k.c0 == _Child(v=7)
        and k.c1 is None
        for st, k in rows
    )
    assert any(
        st == "D"
        and k is not None
        and k.r0 is None
        and k.r1 == 1
        and k.c0 == _Child(v=9)
        and k.c1 is None
        for st, k in rows
    )


def test_diff_deep_optional_scalar_keys_executes_cleanly(test_session):
    depth = 20
    models: list[type[DataModel]] = []
    child_cls: type[DataModel] | None = None
    for i in range(depth - 1, -1, -1):
        fields: dict[str, Any] = {"v": (int | None, None)}
        if child_cls is not None:
            fields["child"] = (child_cls | None, None)
        child_cls = create_model(f"_DeepOpt{i}", __base__=DataModel, **fields)
        models.append(child_cls)
    models.reverse()

    node = models[-1](v=depth - 1)
    for i in range(depth - 2, -1, -1):
        node = models[i](v=i, child=node)

    left = dc.read_values(
        root=[node],
        output={"root": models[0] | None},
        session=test_session,
    )
    right_data = {f"v{i}": [i, i + 100] for i in range(depth)}
    right_out = {f"v{i}": int | None for i in range(depth)}
    right = dc.read_values(**right_data, output=right_out, session=test_session)

    left_on = ["root." + "child." * i + "v" for i in range(depth)]
    right_on = [f"v{i}" for i in range(depth)]
    with pytest.raises(DatasetMergeError, match="optional model 'root'"):
        left.diff(
            right,
            on=left_on,
            right_on=right_on,
            added=True,
            modified=True,
            deleted=True,
            same=True,
            status_col="st",
        )
    diff = left.diff(
        right,
        on=left_on,
        right_on=right_on,
        added=True,
        modified=True,
        deleted=False,
        same=True,
        status_col="st",
    )
    assert diff.to_values("st") == ["S"]


def test_diff_deep_nested_optional_model_key_executes_fast(test_session):
    depth = 18
    leaf_cls: type[DataModel] = create_model(
        "_DeepKeyLeaf", __base__=DataModel, v=(int | None, None)
    )
    models: list[Any] = [leaf_cls]
    for i in range(depth - 1, 0, -1):
        models.append(
            create_model(
                f"_DeepKeyOpt{i}",
                __base__=DataModel,
                child=(models[-1] | None, None),
            )
        )
    models.reverse()

    def _wrap(val: int | None) -> Any:
        node: Any = models[-1](v=val)
        for cls in reversed(models[:-1]):
            node = cls(child=node)
        return node

    left = dc.read_values(
        k=[_wrap(1)], output={"k": models[0] | None}, session=test_session
    )
    right = dc.read_values(
        k=[_wrap(2), None], output={"k": models[0] | None}, session=test_session
    )
    rows = left.diff(
        right, on="k", added=False, modified=False, deleted=True, status_col="st"
    ).to_list("st", "k")
    assert len(rows) == 2
    assert any(st == "D" and k is None for st, k in rows)
    assert any(st == "D" and k == _wrap(2) for st, k in rows)


def test_diff_wide_payload_and_branching_optional_keys(test_session):
    leaf: Any = create_model("_BranchLeaf", __base__=DataModel, x=(int | None, None))
    sib: Any = create_model("_BranchSib", __base__=DataModel, y=(int | None, None))
    levels: list[Any] = [leaf]
    for i in range(4):
        levels.append(
            create_model(
                f"_BranchLvl{i}",
                __base__=DataModel,
                child=(levels[-1] | None, None),
                sib=(sib | None, None),
            )
        )

    def _mk(val: int) -> Any:
        node: Any = leaf(x=val)
        for cls in levels[1:]:
            node = cls(child=node, sib=sib(y=val))
        return node

    payload = {f"p{i}": [i, i + 1] for i in range(40)}
    left = dc.read_values(
        k=[_mk(1), _mk(2)],
        **payload,
        output={"k": levels[-1] | None, **{f"p{i}": int for i in range(40)}},
        session=test_session,
    )
    right = dc.read_values(
        k=[_mk(2), _mk(3)],
        **payload,
        output={"k": levels[-1] | None, **{f"p{i}": int for i in range(40)}},
        session=test_session,
    )
    rows = left.diff(
        right, on="k", added=False, modified=False, deleted=True, status_col="st"
    ).to_list("st", "k")
    assert rows == [("D", _mk(3))]


def test_diff_wide_single_model_prunes_unused_right_fields(test_session):
    wide_cls: Any = create_model(
        "_WidePayloadModel",
        __base__=DataModel,
        id=(int, ...),
        **{f"m{i}": (int, 0) for i in range(60)},
    )
    left = dc.read_values(
        payload=[wide_cls(id=1), wide_cls(id=2)],
        output={"payload": wide_cls},
        session=test_session,
    ).persist()
    right = dc.read_values(
        payload=[wide_cls(id=2), wide_cls(id=3)],
        output={"payload": wide_cls},
        session=test_session,
    ).persist()
    rows = left.diff(
        right,
        on="payload.id",
        added=False,
        modified=False,
        deleted=True,
        status_col="st",
    ).to_list("st", "payload.id")
    assert rows == [("D", 3)]
