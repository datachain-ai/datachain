"""User-scenario tests for ``mutate()`` over unions, optionals, and strict types."""

import pytest
from pydantic import Field

import datachain as dc
from datachain import C, DataChainError, DataModel, func
from datachain.lib.utils import DataChainColumnError, DataChainParamsError


class _Foo(DataModel):
    a: int = 0
    b: str = ""


class _Bar(DataModel):
    x: float = 0.0


class _Holder(DataModel):
    id: int = 0
    payload: str | int = 0


class _Opt(DataModel):
    a: int = 0
    b: str = ""
    opt: int | None = None


class _Doc(DataModel):
    title: str = ""
    opt_title: str | None = None
    tags: list[str] = Field(default_factory=list)


@pytest.fixture
def optional_model_chain(test_session):
    return dc.read_values(
        id=[1, 2],
        g=[1, 1],
        foo=[None, _Opt(a=10, b="old", opt=99)],
        other=[_Foo(a=20, b="other"), None],
        req_tags=[["a"], []],
        output={
            "id": int,
            "g": int,
            "foo": _Opt | None,
            "other": _Foo | None,
            "req_tags": list[str],
        },
        session=test_session,
    )


def test_mutate_copying_union_arm_leaf_and_updating_arms(test_session):
    chain = dc.read_values(
        id=[1, 2, 3],
        v=[1, "a", None],
        output={"id": int, "v": int | str | None},
        session=test_session,
    )
    copied = chain.mutate(x=C("v.int"))
    assert copied.schema["x"] == int | None
    copied.save("u_mutate_copy_arm_leaf")
    assert dc.read_dataset("u_mutate_copy_arm_leaf", session=test_session).order_by(
        "id"
    ).to_values("x") == [1, None, None]

    updated = chain.mutate(
        v__int=C("v.int") + 4,
        v__str=func.string.replace("v.str", "a", "A"),
    )
    updated.save("u_mutate_arms")
    reloaded = dc.read_dataset("u_mutate_arms", session=test_session)
    assert reloaded.order_by("id").to_values("v") == [5, "A", None]
    assert reloaded.filter(C("v.int") == 5).count() == 1


def test_mutate_optional_model_leaves_none_rows(test_session):
    chain = dc.read_values(
        id=[1, 2],
        doc=[_Doc(title="old", tags=["x"]), None],
        new_tags=[["y"], ["z"]],
        output={"id": int, "doc": _Doc | None, "new_tags": list[str]},
        session=test_session,
    ).mutate(doc__title="new", doc__tags=C("new_tags"))
    chain.save("u_mutate_opt_model")
    reloaded = dc.read_dataset("u_mutate_opt_model", session=test_session)
    assert reloaded.order_by("id").to_values("doc") == [
        _Doc(title="new", tags=["y"]),
        None,
    ]
    assert reloaded.filter(C("doc.title") == "new").count() == 1


def test_mutate_union_field_short_path(test_session):
    chain = dc.read_values(
        id=[1, 2],
        v=[_Foo(a=1), _Bar(x=2.0)],
        output={"id": int, "v": _Foo | _Bar},
        session=test_session,
    ).mutate(v__a=5)
    assert chain.order_by("id").to_values("v.a") == [5, None]
    assert chain.order_by("id").to_values("v") == [_Foo(a=5), _Bar(x=2.0)]
    assert chain.filter(C("v.a") == 5).count() == 1


def test_mutate_same_parent_expressions_on_optional_model(
    test_session, optional_model_chain
):
    optional_model_chain.mutate(
        foo__a=C("foo.a") + 1,
        foo__b=func.string.replace("foo.b", "o", "O"),
        foo__opt=func.string.length("foo.b"),
    ).save("u_mutate_opt_expr")
    reloaded = dc.read_dataset("u_mutate_opt_expr", session=test_session)
    assert reloaded.order_by("id").to_values("foo") == [
        None,
        _Opt(a=11, b="Old", opt=3),
    ]

    lit_if = optional_model_chain.mutate(
        foo__a=func.string.length("foo.b"),
        foo__b=func.ifelse(C("id") == 2, "x", "y"),
        foo__opt=5,
    )
    assert lit_if.order_by("id").to_values("foo") == [None, _Opt(a=3, b="x", opt=5)]


@pytest.mark.parametrize(
    ("expr", "ds_name"),
    [
        (lambda w: func.first("foo.a").over(w), "u_mutate_opt_win"),
        (
            lambda w: func.first(func.cast("foo.a", int)).over(w),
            "u_mutate_opt_win_cast",
        ),
    ],
    ids=["direct", "cast"],
)
def test_mutate_optional_field_with_window_first(
    test_session, optional_model_chain, expr, ds_name
):
    w = func.window(partition_by="g", order_by="id")
    optional_model_chain.mutate(foo__opt=expr(w)).save(ds_name)
    assert dc.read_dataset(ds_name, session=test_session).order_by("id").to_values(
        "foo"
    ) == [None, _Opt(a=10, b="old", opt=None)]


@pytest.mark.parametrize(
    "bad_call",
    [
        lambda c, w: c.mutate(foo__a=C("other.a") + 1),
        lambda c, w: c.mutate(foo__a=C("other.a")),
        lambda c, w: c.mutate(foo__b=func.string.replace("other.b", "o", "O")),
        lambda c, w: c.mutate(foo__a=func.first("foo.a").over(w)),
        lambda c, w: c.mutate(foo__opt="bad"),
        lambda c, w: c.mutate(foo__b=func.array.get_element("req_tags", 0)),
        lambda c, w: c.mutate(
            foo__b=func.ifelse(C("id") == 1, "ok", func.literal(None))
        ),
    ],
    ids=[
        "other_arith",
        "other_col",
        "other_str",
        "window_first",
        "wrong_scalar_type",
        "get_element_to_req",
        "null_literal_to_req",
    ],
)
def test_mutate_optional_model_rejects_unsafe_or_incompatible_writes(
    optional_model_chain, bad_call
):
    w = func.window(partition_by="g", order_by="id")
    with pytest.raises(ValueError, match="Altering nested column type is not allowed"):
        bad_call(optional_model_chain, w)


@pytest.mark.parametrize(
    ("bad_call", "signal_name"),
    [
        (lambda c: c.mutate(item=C("other_item"), item__int=5), "item"),
        (lambda c: c.mutate(item__int=5, item=C("other_item")), "item"),
        (lambda c: c.mutate(item=10, item__int=5), "item"),
        (lambda c: c.mutate(copied=C("item"), item__int=5), "item"),
        (lambda c: c.mutate(outer=10, outer__inner__a=5), "outer"),
    ],
    ids=["parent_first", "field_first", "scalar_parent", "rename_and_field", "nested"],
)
def test_mutate_rejects_overlapping_parent_and_field(
    test_session, bad_call, signal_name
):
    class _Outer(DataModel):
        inner: _Foo | None = None

    chain = dc.read_values(
        id=[1, 2],
        item=[1, "x"],
        other_item=["y", 2],
        outer=[_Outer(inner=_Foo(a=1)), _Outer()],
        output={"id": int, "item": int | str, "other_item": int | str, "outer": _Outer},
        session=test_session,
    )
    with pytest.raises(DataChainColumnError) as exc:
        bad_call(chain)
    assert signal_name in str(exc.value)


def test_mutate_chained_parent_then_field_succeeds(test_session):
    chain = dc.read_values(
        id=[1, 2],
        v=[1, "x"],
        w=["y", 2],
        output={"id": int, "v": int | str, "w": int | str},
        session=test_session,
    )
    assert chain.mutate(v=C("w")).mutate(v__int=5).order_by("id").to_values("v") == [
        "y",
        5,
    ]


@pytest.mark.parametrize(
    ("copy_path", "expected"),
    [
        ("v._Foo", [_Foo(a=1), None]),
        ("o.inner", [_Foo(a=3), None]),
        ("h.payload", [10, None]),
        ("w.leaf", [_Foo(a=5), None]),
    ],
    ids=["union_arm", "opt_model", "opt_union_field", "opt_nested_union"],
)
def test_mutate_hoists_model_or_union_out_of_tagged_parent(
    test_session, copy_path, expected
):
    class _Outer(DataModel):
        inner: _Foo = Field(default_factory=_Foo)

    class _Wrap(DataModel):
        leaf: _Foo | None = None

    chain = dc.read_values(
        id=[1, 2],
        v=[_Foo(a=1), _Bar(x=2.0)],
        o=[_Outer(inner=_Foo(a=3)), None],
        h=[_Holder(id=1, payload=10), None],
        w=[_Wrap(leaf=_Foo(a=5)), None],
        output={
            "id": int,
            "v": _Foo | _Bar,
            "o": _Outer | None,
            "h": _Holder | None,
            "w": _Wrap | None,
        },
        session=test_session,
    )
    hoisted = chain.mutate(res=C(copy_path)).order_by("id")
    assert hoisted.to_values("res") == expected
    reloaded = hoisted.save(f"hoisted_{copy_path.replace('.', '_')}").order_by("id")
    assert reloaded.to_values("res") == expected


def test_mutate_allows_copying_nested_model_out_of_plain_parent(test_session):
    class _Outer(DataModel):
        inner: _Foo = Field(default_factory=_Foo)

    plain = dc.read_values(
        id=[1],
        o=[_Outer(inner=_Foo(a=3))],
        output={"id": int, "o": _Outer},
        session=test_session,
    )
    assert plain.mutate(f=C("o.inner")).to_values("f") == [_Foo(a=3)]


@pytest.mark.parametrize(
    "copy_fn",
    [
        lambda c: c.mutate(doc__tags=C("other.tags")),
        lambda c: c.mutate(t=C("other.tags")).mutate(doc__tags=C("t")),
    ],
    ids=["direct", "two_step"],
)
def test_mutate_rejects_incompatible_nested_container(test_session, copy_fn):
    doc_chain = dc.read_values(
        id=[1, 2],
        doc=[None, _Doc(title="hi", tags=[])],
        other=[_Doc(tags=["z"]), None],
        output={"id": int, "doc": _Doc | None, "other": _Doc | None},
        session=test_session,
    )
    with pytest.raises(ValueError, match="Altering nested column type is not allowed"):
        copy_fn(doc_chain)


def test_mutate_array_get_element_allowed_for_optional_field(test_session):
    class _OuterDoc(DataModel):
        doc: _Doc
        n: int = 0

    chain = dc.read_values(
        id=[1, 2],
        tags=[["a"], [None]],
        req_tags=[["a"], []],
        doc=[_Doc(title="x"), _Doc(title="y")],
        outer=[
            _OuterDoc(doc=_Doc(title="x"), n=1),
            _OuterDoc(doc=_Doc(title="y"), n=2),
        ],
        output={
            "id": int,
            "tags": list[str | None],
            "req_tags": list[str],
            "doc": _Doc | None,
            "outer": _OuterDoc | None,
        },
        session=test_session,
    )
    updated = chain.mutate(
        doc__opt_title=func.array.get_element("req_tags", 0),
        outer__doc__opt_title=func.array.get_element("tags", 0),
    )
    updated.save("get_element_optional_field")
    reloaded = dc.read_dataset("get_element_optional_field", session=test_session)
    assert reloaded.order_by("id").to_list("id", "doc", "outer") == [
        (
            1,
            _Doc(title="x", opt_title="a", tags=[]),
            _OuterDoc(doc=_Doc(title="x", opt_title="a", tags=[]), n=1),
        ),
        (
            2,
            _Doc(title="y", opt_title=None, tags=[]),
            _OuterDoc(doc=_Doc(title="y", opt_title=None, tags=[]), n=2),
        ),
    ]


def test_mutate_rejects_duplicate_source_rename(test_session):
    scalar_pair = dc.read_values(id=[1, 2], a=[10, 20], session=test_session)
    with pytest.raises(DataChainColumnError, match=r"rename|already"):
        scalar_pair.mutate(b=C("a"), c=C("a"))


def test_mutate_union_signal_with_trailing_underscore(test_session):
    chain = dc.read_values(
        id=[1, 2],
        file=[_Foo(a=1, b="f"), _Foo(a=2, b="f2")],
        file_=[_Foo(a=1, b="x"), _Bar(x=2.5)],
        output={"id": int, "file": _Foo, "file_": _Foo | _Bar},
        session=test_session,
    )
    assert chain.mutate(file___a=9).order_by("id").to_values("file_") == [
        _Foo(a=9, b="x"),
        _Bar(x=2.5),
    ]


def test_mutate_copying_list_from_optional_model_is_optional(test_session):
    chain = dc.read_values(
        id=[1, 2],
        doc=[_Doc(tags=["x", "y"]), None],
        output={"id": int, "doc": _Doc | None},
        session=test_session,
    )
    out = chain.mutate(tags=C("doc.tags"))
    assert out.schema["tags"] == list[str] | None
    saved = out.save("opt_doc_tags_copy")
    rows = dict(saved.order_by("id").to_list("id", "tags"))
    assert rows[1] == ["x", "y"]
    assert rows[2] in (None, [])


def test_mutate_rejects_duplicate_resolved_union_arm_targets(test_session):
    chain = dc.read_values(
        id=[1, 2],
        v=[_Foo(a=1, b="a"), _Bar(x=2.0)],
        output={"id": int, "v": _Foo | _Bar},
        session=test_session,
    )
    with pytest.raises(DataChainColumnError) as exc:
        chain.mutate(v__a=5, v___Foo__a=6)
    msg = str(exc.value)
    assert "v__a" in msg or "v.a" in msg


def test_mutate_rejects_direct_nested_model_union_and_ambiguous_targets(test_session):
    class _ArmA(DataModel):
        shared: int = 0

    class _ArmB(DataModel):
        shared: int = 0

    class _Outer(DataModel):
        inner: _Foo

    chain = dc.read_values(
        id=[1],
        outer=[_Outer(inner=_Foo(a=1))],
        h=[_Holder(id=1, payload=10)],
        u=[_ArmA(shared=1)],
        output={"id": int, "outer": _Outer, "h": _Holder, "u": _ArmA | _ArmB},
        session=test_session,
    )
    with pytest.raises(ValueError, match="nested model or union"):
        chain.mutate(outer__inner=1)
    with pytest.raises(ValueError, match="nested model or union"):
        chain.mutate(h__payload=20)
    with pytest.raises(DataChainError, match="ambiguous"):
        chain.mutate(u__shared=2)


def test_mutate_two_level_optional_model_keeps_both_absent_levels(test_session):
    class _Outer(DataModel):
        inner: _Foo | None = None

    chain = dc.read_values(
        id=[1, 2, 3],
        outer=[_Outer(inner=_Foo(a=1)), _Outer(inner=None), None],
        output={"id": int, "outer": _Outer | None},
        session=test_session,
    ).mutate(outer__inner__a=99)
    assert chain.order_by("id").to_values("outer") == [
        _Outer(inner=_Foo(a=99)),
        _Outer(inner=None),
        None,
    ]


def test_mutate_rejects_unwindowed_aggregate_and_nullable_div_mod_into_required_nested(
    test_session,
):
    class _Req(DataModel):
        x: int
        y: float = 1.0

    opt_chain = dc.read_values(
        id=[1, 2, 3],
        r=[_Req(x=1, y=2.0), _Req(x=2, y=4.0), None],
        output={"id": int, "r": _Req | None},
        session=test_session,
    )
    req_chain = dc.read_values(
        id=[1, 2],
        r=[_Req(x=1, y=2.0), _Req(x=2, y=4.0)],
        output={"id": int, "r": _Req},
        session=test_session,
    )
    for chain in (opt_chain, req_chain):
        with pytest.raises((ValueError, DataChainParamsError)):
            chain.mutate(r__x=func.sum("r.x"))
        with pytest.raises((ValueError, DataChainParamsError)):
            chain.mutate(r__x=func.greatest(func.sum("r.x"), 1))
        for bad_int_expr in (
            func.greatest("r.x", 1) % 0,
            func.greatest("r.x", 1) % func.literal(0),
            C("r.x") % 0.5,
            C("r.x") // C("r.x"),
            4 // C("r.x"),
            func.greatest("r.x", 1) // C("r.x"),
            (C("r.x") + 0) // C("r.x"),
        ):
            with pytest.raises(ValueError, match="Altering nested column type"):
                chain.mutate(r__x=bad_int_expr)
        with pytest.raises(ValueError, match="Altering nested column type"):
            chain.mutate(r__y=C("r.y") / False)

        ok = chain.mutate(
            r__x=func.greatest("r.x", 1) % func.literal(3),
            r__y=C("r.y") / 2,
        )
        assert ok.order_by("id").to_values("r.x")[0] == 1
        assert ok.order_by("id").to_values("r.y")[0] == 1.0
        assert (
            chain.mutate(r__x=(C("r.x") + 1) // 2).order_by("id").to_values("r.x")[0]
            == 1
        )


def test_mutate_nested_leaf_from_top_level_preserves_source_and_allows_reuse(
    test_session,
):
    class _Pair(DataModel):
        a: str
        b: str | None = None

    chain = dc.read_values(
        id=[1, 2],
        p=[_Pair(a="old1"), _Pair(a="old2")],
        src=["x", "y"],
        session=test_session,
    )
    updated = chain.mutate(p__a=C("src"), p__b=C("src")).order_by("id")
    assert "src" in updated.schema
    assert updated.to_list("id", "src", "p") == [
        (1, "x", _Pair(a="x", b="x")),
        (2, "y", _Pair(a="y", b="y")),
    ]
