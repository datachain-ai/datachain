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

    dc.read_values(m=[_Foo(a=1)], session=test_session).save(
        "delta_double_underscore_src"
    )
    with pytest.raises(DataChainError, match=r"Delta keys must be present|not found"):
        dc.read_dataset(
            "delta_double_underscore_src",
            delta=True,
            delta_on=key,
            session=test_session,
        ).save("delta_double_underscore_dst")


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


def test_flat_map_with_trailing_underscore_delta_key_allows_non_colliding_output(
    test_session,
):
    class FM(DataModel):
        b: int

    dc.read_values(file_=[FM(b=1), FM(b=2)], session=test_session).save("src_fm_delta")
    chain = dc.read_dataset(
        "src_fm_delta", delta=True, delta_on="file_.b", session=test_session
    )
    res = chain.flat_map(lambda file_: [(1,)], params=["file_"], output={"file": int})
    assert res.to_values("file") == [1, 1]


def test_delta_validates_delta_on_and_delta_result_on_lengths(test_session):
    dc.read_values(a=[1], b=[2], session=test_session).save("delta_len_src")
    with pytest.raises(DataChainParamsError, match="non-empty"):
        dc.read_dataset("delta_len_src", delta=True, delta_on=[], session=test_session)
    with pytest.raises(DataChainParamsError, match="same length"):
        dc.read_dataset(
            "delta_len_src",
            delta=True,
            delta_on=("a", "b"),
            delta_result_on="a",
            session=test_session,
        )
    with pytest.raises(DataChainParamsError, match="same length"):
        dc.read_dataset(
            "delta_len_src",
            delta=True,
            delta_on="a",
            delta_result_on=[],
            session=test_session,
        )


def test_delta_optional_model_scalar_key_handles_deleted_none_row(test_session):
    class _Meta(DataModel):
        id: int

    dc.read_records(
        [{"meta": _Meta(id=1), "v": "a"}, {"meta": None, "v": "b"}],
        schema={"meta": _Meta | None, "v": str},
        session=test_session,
    ).save("src_opt_delta")

    def extract(meta: _Meta | None) -> int | None:
        return meta.id if meta is not None else None

    dc.read_dataset(
        "src_opt_delta",
        delta=True,
        delta_on="meta.id",
        delta_result_on="id",
        session=test_session,
    ).map(id=extract).select("id", "v").save("dst_opt_delta")

    dc.read_records(
        [{"meta": _Meta(id=1), "v": "a"}],
        schema={"meta": _Meta | None, "v": str},
        session=test_session,
    ).save("src_opt_delta")

    v2 = (
        dc.read_dataset(
            "src_opt_delta",
            delta=True,
            delta_on="meta.id",
            delta_result_on="id",
            session=test_session,
        )
        .map(id=extract)
        .select("id", "v")
        .save("dst_opt_delta")
    )
    assert v2.to_list("id", "v") == [(1, "a")]


def test_delta_gen_optional_model_scalar_key_allows_none_row(test_session):
    class _Meta(DataModel):
        id: int

    dc.read_records(
        [{"meta": _Meta(id=1), "v": "a"}, {"meta": None, "v": "b"}],
        schema={"meta": _Meta | None, "v": str},
        session=test_session,
    ).save("src_opt_delta_gen")

    def gen_fn(meta: _Meta | None, v: str):
        yield (meta.id if meta is not None else None), v + "!"

    res = (
        dc.read_dataset(
            "src_opt_delta_gen",
            delta=True,
            delta_on="meta.id",
            delta_result_on="id",
            session=test_session,
        )
        .gen(gen_fn, output={"id": int | None, "v": str})
        .save("dst_opt_delta_gen")
    )
    assert sorted(res.to_list("id", "v"), key=lambda r: (r[0] is None, r[0] or 0)) == [
        (1, "a!"),
        (None, "b!"),
    ]


def test_delta_overlapping_source_and_result_keys_rejects_overwriting_source(
    test_session,
):
    dc.read_values(a=[1, 2], b=[10, 20], session=test_session).save("overlap_delta_src")
    chain = dc.read_dataset(
        "overlap_delta_src",
        delta=True,
        delta_on=("a", "b"),
        delta_result_on=("b", "c"),
        session=test_session,
    )
    with pytest.raises(DataChainParamsError, match="delta key"):
        chain.mutate(b=C("a"), a=100)


def test_flat_map_allows_non_colliding_double_underscore_and_trailing_underscore_index(
    test_session,
):
    class _FM(DataModel):
        b: int

    base = dc.read_values(a=[1, 2], session=test_session)
    res = base.flat_map(lambda a: [(a * 10,)], params=["a"], output={"a__b": int})
    assert sorted(res.to_list("a", "a__b")) == [(1, 10), (2, 20)]

    dc.read_values(file_=[_FM(b=1), _FM(b=2)], session=test_session).save(
        "src_fm_idx_delta"
    )
    delta_res = dc.read_dataset(
        "src_fm_idx_delta", delta=True, delta_on="file_.b", session=test_session
    ).flat_map(
        lambda file_: [(file_.b * 10,)],
        params=["file_"],
        output={"out": int},
        index="file",
    )
    assert sorted(delta_res.to_list("file_.b", "out", "file")) == [
        (1, 10, 0),
        (2, 20, 0),
    ]


def test_delta_gen_partially_renamed_composite_key_validates_updates(test_session):
    dc.read_values(a=[1, 2], b=[10, 20], session=test_session).save(
        "delta_partial_comp_src"
    )
    with pytest.raises(DataChainParamsError, match="delta key"):
        (
            dc.read_dataset(
                "delta_partial_comp_src",
                delta=True,
                delta_on=("a", "b"),
                delta_result_on=("c", "d"),
                session=test_session,
            )
            .mutate(c=C("a"))
            .gen(
                lambda c, b: [(c + 100, b)],
                params=["c", "b"],
                output={"c": int, "d": int},
            )
            .save("delta_partial_comp_dst")
        )


def test_delta_tracks_established_keys_after_rename_and_source_reuse(test_session):
    dc.read_values(a=[1, 2], b=[10, 20], session=test_session).save("delta_est_src")

    def build_chain():
        return (
            dc.read_dataset(
                "delta_est_src",
                delta=True,
                delta_on=("a", "b"),
                delta_result_on=("c", "d"),
                session=test_session,
            )
            .mutate(c=C("a"), d=C("b"))
            .mutate(a=999)
        )

    # Corrupted source reuse must be rejected in both gen() and mutate().
    with pytest.raises(DataChainParamsError, match="delta key"):
        build_chain().mutate(c=C("a"))
    with pytest.raises(DataChainParamsError, match="delta key"):
        build_chain().gen(lambda a, d: [(a, d)], output={"c": int, "d": int}).save(
            "delta_est_bad"
        )

    # Valid established key pass-through must succeed and remove deleted rows on v2.
    v1 = (
        build_chain()
        .gen(lambda c, d: [(c, d)], output={"c": int, "d": int})
        .save("delta_est_ok")
    )
    assert v1.order_by("c").to_list("c", "d") == [(1, 10), (2, 20)]

    dc.read_values(a=[2, 3], b=[20, 30], session=test_session).save("delta_est_src")
    v2 = (
        build_chain()
        .gen(lambda c, d: [(c, d)], output={"c": int, "d": int})
        .save("delta_est_ok")
    )
    assert v2.order_by("c").to_list("c", "d") == [(2, 20), (3, 30)]


def test_delta_overlapping_sequential_rename_tracks_established_keys(test_session):
    dc.read_values(a=[1, 2], b=[10, 20], session=test_session).save("delta_seq_src")

    def build():
        return (
            dc.read_dataset(
                "delta_seq_src",
                delta=True,
                delta_on=("a", "b"),
                delta_result_on=("b", "c"),
                session=test_session,
            )
            .mutate(c=C("b"))
            .mutate(b=C("a"))
            .mutate(a=999)
        )

    v1 = build().save("delta_seq_dst")
    assert v1.order_by("b").to_list("a", "b", "c") == [(999, 1, 10), (999, 2, 20)]

    dc.read_values(a=[2, 3], b=[20, 30], session=test_session).save("delta_seq_src")
    v2 = build().save("delta_seq_dst")
    assert v2.order_by("b").to_list("a", "b", "c") == [(999, 2, 20), (999, 3, 30)]
