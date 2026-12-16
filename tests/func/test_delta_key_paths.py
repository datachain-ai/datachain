"""User-scenario tests for delta key path overlap across unions and nested models."""

import pytest

import datachain as dc
from datachain import C, DataModel
from datachain.lib.file import File
from datachain.lib.utils import (
    DataChainColumnError,
    DataChainError,
    DataChainParamsError,
)


class DeltaKey(DataModel):
    a: int
    b: str


class UnionHolder(DataModel):
    v: DeltaKey | int


@pytest.mark.parametrize(
    ("key", "expected_col"),
    [
        ("v", "v"),
        ("v.b", "v"),
        ("v.DeltaKey.b", "v"),
        ("outer", "outer"),
    ],
    ids=["union_root", "short_arm", "qualified_arm", "model_with_union"],
)
def test_delta_on_rejects_union_keys(test_session, key, expected_col):
    """``delta_on`` fails fast when the key is, lies inside, or contains a union."""
    dc.read_values(
        v=[DeltaKey(a=1, b="x"), 2],
        outer=[UnionHolder(v=DeltaKey(a=1, b="x")), UnionHolder(v=2)],
        output={"v": DeltaKey | int, "outer": UnionHolder},
        session=test_session,
    ).save("union_key_source")
    with pytest.raises(DataChainColumnError, match="Union") as exc:
        dc.read_dataset(
            "union_key_source", delta=True, delta_on=key, session=test_session
        )
    assert expected_col in str(exc.value)


def test_delta_result_on_rejects_union_key(test_session):
    """``delta_result_on`` mapped into a union fails fast on the first save."""
    dc.read_values(id=[1, 2], session=test_session).save("union_result_key_source")
    chain = dc.read_dataset(
        "union_result_key_source",
        delta=True,
        delta_on="id",
        delta_result_on="res",
        session=test_session,
    ).map(res=lambda id: id if id == 1 else "two", output=int | str)
    with pytest.raises(DataChainColumnError, match="Union") as exc:
        chain.save("union_result_key_dst")
    assert "res" in str(exc.value)


@pytest.fixture
def trailing_delta_key_chain(test_session):
    """Delta chain keyed on ``file_.b`` alongside an unrelated ``file`` column."""
    dc.read_values(
        id=[1, 2],
        file=[DeltaKey(a=1, b="f1"), DeltaKey(a=2, b="f2")],
        file_=[DeltaKey(a=10, b="k1"), DeltaKey(a=20, b="k2")],
        session=test_session,
    ).save("trailing_delta_key_src")
    return dc.read_dataset(
        "trailing_delta_key_src", delta=True, delta_on="file_.b", session=test_session
    )


def test_delta_trailing_underscore_protects_key_and_parent(trailing_delta_key_chain):
    """Delta key ``file_.b`` rejects mutating ``file_`` or ``file___b``."""
    with pytest.raises(DataChainParamsError, match="change delta key"):
        trailing_delta_key_chain.mutate(file_="bad")
    with pytest.raises(DataChainParamsError, match="change delta key"):
        trailing_delta_key_chain.mutate(file___b="bad")


def test_delta_trailing_underscore_key_allows_base_write(trailing_delta_key_chain):
    """Delta key ``file_.b`` allows overwriting the separate ``file`` signal."""
    assert trailing_delta_key_chain.mutate(file="ok").order_by("id").to_values(
        "file"
    ) == ["ok", "ok"]


def test_delta_trailing_underscore_prefix_copy_allows_base_write(test_session):
    """Copying ``a_`` to ``out`` satisfies ``a_.b`` delta while freeing ``a``."""
    dc.read_values(
        a=[DeltaKey(a=1, b="x")], a_=[DeltaKey(a=2, b="y")], session=test_session
    ).save("edge_trail_src")
    t_chain = dc.read_dataset(
        "edge_trail_src",
        delta=True,
        delta_on="a_.b",
        delta_result_on="out.b",
        session=test_session,
    )
    res = t_chain.mutate(out=C("a_"), a=123)
    assert res.to_list("a", "out.b") == [(123, "y")]


def test_delta_gen_rejects_mismatched_key_shape(test_session):
    """Emitting a scalar ``file`` or ``out_key`` when delta expects a model raises."""
    dc.read_values(file=[File(path="a")], session=test_session).save("edge_file_src")
    f_chain = dc.read_dataset(
        "edge_file_src", delta=True, delta_on="file", session=test_session
    )
    with pytest.raises(DataChainParamsError, match="same shape on both sides"):
        f_chain.gen(lambda file: [("evil",)], output={"file": str}).save(
            "edge_bad_shape"
        )

    dc.read_values(key=[DeltaKey(a=1, b="x")], session=test_session).save(
        "edge_key_src"
    )
    k_chain = dc.read_dataset(
        "edge_key_src",
        delta=True,
        delta_on="key",
        delta_result_on="out_key",
        session=test_session,
    )
    with pytest.raises(DataChainParamsError, match="same shape on both sides"):
        k_chain.gen(
            lambda key: [(key, "evil")], output={"key": DeltaKey, "out_key": str}
        ).save("edge_bad_dst_shape")


@pytest.mark.parametrize(
    "change",
    [
        lambda chain: chain.mutate(file=C("other")),
        lambda chain: chain.mutate(file__path="evil"),
    ],
    ids=["parent_signal", "nested_field"],
)
def test_delta_parent_model_overwrite_protects_nested_key(test_session, change):
    """Overwriting ``file`` or ``file__path`` protects nested ``delta_on`` key."""
    dc.read_values(
        file=[File(path="orig")], other=[File(path="evil")], session=test_session
    ).save("parent_key_src")
    tchain = dc.read_dataset(
        "parent_key_src",
        delta=True,
        delta_on="file.path",
        session=test_session,
    )
    with pytest.raises(DataChainParamsError, match="change delta key"):
        change(tchain)


@pytest.mark.parametrize("key", ["m__a", "nope"])
def test_delta_on_rejects_missing_or_double_underscore_key(test_session, key):
    """``delta_on`` rejects both ``m__a`` DB-name strings and missing columns."""

    class _Foo(DataModel):
        a: int = 1

    dc.read_values(m=[_Foo(a=1)], session=test_session).save("delta_dunder_src")
    with pytest.raises(DataChainError, match=r"Delta keys must be present|not found"):
        dc.read_dataset(
            "delta_dunder_src", delta=True, delta_on=key, session=test_session
        ).save("delta_dunder_dst")


def test_delta_trailing_underscore_key_removes_deleted_rows_across_versions(
    test_session,
):
    """Incremental delta with trailing-underscore key drops deleted source rows."""

    class _Item(DataModel):
        b: int

    dc.read_values(
        file_=[_Item(b=1), _Item(b=2)],
        session=test_session,
    ).save("trailing_inc_src")
    v1 = (
        dc.read_dataset(
            "trailing_inc_src",
            delta=True,
            delta_on="file_.b",
            delta_result_on="file",
            session=test_session,
        )
        .mutate(file=C("file_.b"))
        .save("trailing_inc_res")
    )
    assert v1.order_by("file").to_values("file") == [1, 2]

    dc.read_values(
        file_=[_Item(b=2), _Item(b=3)],
        session=test_session,
    ).save("trailing_inc_src")
    v2 = (
        dc.read_dataset(
            "trailing_inc_src",
            delta=True,
            delta_on="file_.b",
            delta_result_on="file",
            session=test_session,
        )
        .mutate(file=C("file_.b"))
        .save("trailing_inc_res")
    )
    assert v2.order_by("file").to_values("file") == [2, 3]
