"""User-scenario tests for delta key path overlap across unions and nested models."""

import pytest

import datachain as dc
from datachain import C, DataChainError, DataModel, File
from datachain.lib.utils import DataChainColumnError, DataChainParamsError


class DeltaKey(DataModel):
    a: int
    b: str


class UnionHolder(DataModel):
    v: DeltaKey | int


class _Box(DataModel):
    x: int = 0


class _Meta(DataModel):
    id: int


def _save_delta_version(
    test_session, src_name, dst_name, src_kwargs, delta_kwargs, build_fn
):
    dc.read_values(**src_kwargs, session=test_session).save(src_name)
    chain = dc.read_dataset(src_name, delta=True, **delta_kwargs, session=test_session)
    return build_fn(chain).save(dst_name)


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


def test_delta_trailing_underscore_key_isolation_and_incremental_updates(test_session):
    dc.read_values(
        id=[1, 2],
        file=[DeltaKey(a=1, b="f1"), DeltaKey(a=2, b="f2")],
        file_=[DeltaKey(a=10, b="k1"), DeltaKey(a=20, b="k2")],
        session=test_session,
    ).save("trailing_delta_key_src")
    chain = dc.read_dataset(
        "trailing_delta_key_src", delta=True, delta_on="file_.b", session=test_session
    )
    with pytest.raises(DataChainParamsError, match="change delta key"):
        chain.mutate(file_="bad")
    with pytest.raises(DataChainParamsError, match="change delta key"):
        chain.mutate(file___b="bad")
    assert chain.mutate(file="ok").order_by("id").to_values("file") == ["ok", "ok"]

    renamed = dc.read_dataset(
        "trailing_delta_key_src",
        delta=True,
        delta_on="file_.b",
        delta_result_on="out.b",
        session=test_session,
    ).mutate(out=C("file_"), file=123)
    assert renamed.order_by("id").to_list("file", "out.b") == [(123, "k1"), (123, "k2")]

    # Non-colliding flat_map output and index with trailing underscore succeed.
    fm = chain.select("file_").flat_map(
        lambda file_: [(file_.a * 10,)],
        params=["file_"],
        output={"out": int},
        index="file",
    )
    assert sorted(fm.to_list("file_.b", "out", "file")) == [
        ("k1", 100, 0),
        ("k2", 200, 0),
    ]

    # Incremental v1 -> v2 removes deleted rows when delta_on has trailing underscore.
    for vals, expected in (([1, 2], [1, 2]), ([2, 3], [2, 3])):
        res = _save_delta_version(
            test_session,
            "trailing_inc_src",
            "trailing_inc_res",
            {"file_": [_Box(x=v) for v in vals]},
            {"delta_on": "file_.x", "delta_result_on": "file"},
            lambda c: c.mutate(file=C("file_.x")),
        )
        assert res.order_by("file").to_values("file") == expected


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


def test_delta_parent_model_overwrite_protects_nested_key(test_session):
    dc.read_values(
        file=[File(path="orig")], other=[File(path="evil")], session=test_session
    ).save("parent_key_src")
    tchain = dc.read_dataset(
        "parent_key_src", delta=True, delta_on="file.path", session=test_session
    )
    with pytest.raises(DataChainParamsError, match="change delta key"):
        tchain.mutate(file=C("other"))


@pytest.mark.parametrize("key", ["m__x", "nope"])
def test_delta_on_rejects_missing_or_double_underscore_key(test_session, key):
    dc.read_values(m=[_Box(x=1)], session=test_session).save("delta_dunder_src")
    with pytest.raises(DataChainError, match=r"Delta keys must be present|not found"):
        dc.read_dataset(
            "delta_dunder_src", delta=True, delta_on=key, session=test_session
        ).save("delta_dunder_dst")


def test_delta_validates_key_arity_and_duplicate_result_keys(test_session):
    dc.read_values(a=[1, 2], b=[10, 20], session=test_session).save("delta_len_src")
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
    with pytest.raises(DataChainParamsError, match="out"):
        dc.read_dataset(
            "delta_len_src",
            delta=True,
            delta_on=("a", "b"),
            delta_result_on=("out", "out"),
            session=test_session,
        )


def test_delta_keyed_by_a_model_and_its_own_field(test_session):
    keys = [DeltaKey(a=1, b="x"), DeltaKey(a=2, b="y"), DeltaKey(a=3, b="z")]
    for values in ([10, 20], [10, 25, 30]):
        res = _save_delta_version(
            test_session,
            "delta_model_and_field_src",
            "delta_model_and_field_dst",
            {"k": keys[: len(values)], "n": values},
            {"delta_on": ["k", "k.a"]},
            lambda c: c,
        )
        assert res.order_by("k.a").to_values("n") == values


def test_delta_optional_model_scalar_key_handles_none_rows(test_session):
    def extract(meta: _Meta | None) -> int | None:
        return meta.id if meta is not None else None

    def gen_fn(meta: _Meta | None, v: str):
        yield (meta.id if meta is not None else None), v + "!"

    dc.read_records(
        [{"meta": _Meta(id=1), "v": "a"}, {"meta": None, "v": "b"}],
        schema={"meta": _Meta | None, "v": str},
        session=test_session,
    ).save("src_opt_delta")

    dc.read_dataset(
        "src_opt_delta",
        delta=True,
        delta_on="meta.id",
        delta_result_on="id",
        session=test_session,
    ).map(id=extract).select("id", "v").save("dst_opt_delta")

    gen_res = (
        dc.read_dataset(
            "src_opt_delta",
            delta=True,
            delta_on="meta.id",
            delta_result_on="id",
            session=test_session,
        )
        .gen(gen_fn, output={"id": int | None, "v": str})
        .save("dst_opt_delta_gen")
    )
    assert sorted(
        gen_res.to_list("id", "v"), key=lambda r: (r[0] is None, r[0] or 0)
    ) == [(1, "a!"), (None, "b!")]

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


def test_delta_optional_model_root_replace_works_and_guarded_nested_write_rejected(
    test_session,
):
    dc.read_values(
        v=[1, 2],
        b=[_Box(x=0), None],
        output={"v": int, "b": _Box | None},
        session=test_session,
    ).save("delta_guarded_target_src")
    with pytest.raises(DataChainParamsError, match="delta key"):
        dc.read_dataset(
            "delta_guarded_target_src",
            delta=True,
            delta_on="v",
            delta_result_on="b.x",
            session=test_session,
        ).mutate(b__x=C("v"))

    for vals, expected in (
        ([1, 2], [_Box(x=1), _Box(x=2)]),
        ([2, 3], [_Box(x=2), _Box(x=3)]),
    ):
        res = _save_delta_version(
            test_session,
            "delta_root_opt_src",
            "delta_root_opt_dst",
            {
                "src": [_Box(x=v) for v in vals],
                "dst": [None for _ in vals],
                "output": {"src": _Box, "dst": _Box | None},
            },
            {"delta_on": "src", "delta_result_on": "dst"},
            lambda c: c.mutate(dst=C("src")),
        )
        assert res.order_by("dst.x").to_values("dst") == expected


def test_delta_nested_optional_model_evicts_deleted_rows_with_required_sibling(
    test_session,
):
    class _Inner(DataModel):
        x: int | None = None

    class _Outer(DataModel):
        other: int
        inner: _Inner | None = None

    versions = [
        [_Outer(other=10, inner=_Inner(x=1)), _Outer(other=11, inner=None)],
        [_Outer(other=20, inner=_Inner(x=2)), _Outer(other=21, inner=_Inner(x=None))],
        [_Outer(other=20, inner=_Inner(x=2)), _Outer(other=21, inner=_Inner(x=None))],
    ]
    for rows in versions:
        res = _save_delta_version(
            test_session,
            "delta_nested_req_sib_src",
            "delta_nested_req_sib_dst",
            {"o": rows, "output": {"o": _Outer | None}},
            {"delta_on": "o.inner"},
            lambda c: c,
        )

        def _sort_key(o: _Outer) -> tuple[bool, bool, int]:
            return (
                o.inner is None,
                o.inner is None or o.inner.x is None,
                o.inner.x if o.inner and o.inner.x is not None else -1,
            )

        assert sorted(res.to_values("o"), key=_sort_key) == sorted(rows, key=_sort_key)


def test_delta_surviving_alias_after_select_allows_reestablishing_result_key(
    test_session,
):
    class _M(DataModel):
        a: int

    for vals, expected in (
        ([1, 2], [(1, 1), (2, 2)]),
        ([2, 3], [(2, 2), (3, 3)]),
    ):
        res = _save_delta_version(
            test_session,
            "delta_alias_select_src",
            "delta_alias_select_dst",
            {"m": [_M(a=v) for v in vals]},
            {"delta_on": "m.a", "delta_result_on": "c"},
            lambda c: c.mutate(c=C("m.a")).select("m").mutate(c=C("m.a")),
        )
        assert res.order_by("c").to_list("m.a", "c") == expected


def test_delta_rejects_case_insensitive_key_mutation_and_names_flat_map(test_session):
    dc.read_values(id=[1, 2], v=[10, 20], session=test_session).save("delta_ci_src")
    chain = dc.read_dataset(
        "delta_ci_src", delta=True, delta_on="id", session=test_session
    )
    with pytest.raises(DataChainParamsError, match="delta key"):
        chain.mutate(ID=999)

    fm_src = dc.read_dataset(
        "delta_ci_src",
        delta=True,
        delta_on="id",
        delta_result_on="rid",
        session=test_session,
    )
    with pytest.raises(DataChainParamsError, match=r"flat_map\(\) can't change"):
        fm_src.flat_map(lambda id: [id + 100], output={"rid": int}).save("delta_ci_fm")
    with pytest.raises(DataChainParamsError, match="delta key"):
        fm_src.mutate(rid=C("id")).gen(lambda rid: [rid + 1], output={"rid": int}).save(
            "delta_ci_gen"
        )


def test_mutate_after_dropping_nested_delta_key_rejected(test_session):
    dc.read_values(id=[1], box=[_Box(x=1)], session=test_session).save("boxes")
    chain = dc.read_dataset("boxes", delta=True, delta_on="box.x", session=test_session)
    with pytest.raises(DataChainParamsError, match="delta key"):
        chain.select("id").mutate(box__x=C("id") + 1)


def test_parallel_delta_keeps_document_keys(test_session_tmpfile):
    def extract(key):
        yield key, key["page"]

    keys = [{"page": 1}, {"page": 2}]
    dc.read_values(key=keys, session=test_session_tmpfile).save("documents")
    documents = dc.read_dataset(
        "documents", delta=True, delta_on="key", session=test_session_tmpfile
    )
    pages = documents.settings(parallel=2).gen(
        extract, output={"key": dict, "page": int}
    )
    saved = pages.save("pages")
    assert saved.order_by("page").to_list("key", "page") == [(keys[0], 1), (keys[1], 2)]


def test_delta_rename_parent_and_child_ids(test_session):
    def links(parent_id, id):
        yield parent_id, id

    for children in ([2, 3], [3, 4]):
        dc.read_values(parent_id=[1, 1], id=children, session=test_session).save(
            "nodes"
        )
        nodes = dc.read_dataset(
            "nodes",
            delta=True,
            delta_on=["parent_id", "id"],
            delta_result_on=["id", "child_id"],
            session=test_session,
        )
        edges = nodes.gen(links, output={"parent_id": int, "id": int})
        edges.select(child_id=C.id, id=C.parent_id).save("edges")
        saved = dc.read_dataset("edges", session=test_session)
        assert sorted(saved.to_list("id", "child_id")) == [(1, c) for c in children]
