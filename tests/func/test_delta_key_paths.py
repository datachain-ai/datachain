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
    with pytest.raises(DataChainParamsError, match="change delta key"):
        trailing_delta_key_chain.mutate(file_="bad")
    with pytest.raises(DataChainParamsError, match="change delta key"):
        trailing_delta_key_chain.mutate(file___b="bad")


def test_delta_trailing_underscore_key_allows_base_write(trailing_delta_key_chain):
    assert trailing_delta_key_chain.mutate(file="ok").order_by("id").to_values(
        "file"
    ) == ["ok", "ok"]


def test_delta_trailing_underscore_prefix_copy_allows_base_write(test_session):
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


def test_delta_result_on_rejects_duplicate_keys(test_session):
    dc.read_values(a=[1, 2], b=[10, 20], session=test_session).save("dup_res_key_src")
    with pytest.raises(DataChainParamsError, match="out"):
        dc.read_dataset(
            "dup_res_key_src",
            delta=True,
            delta_on=("a", "b"),
            delta_result_on=("out", "out"),
            session=test_session,
        )
