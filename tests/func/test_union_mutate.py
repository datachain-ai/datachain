"""User-scenario tests for ``mutate()`` over unions, optionals, and strict types."""

import pytest
from pydantic import Field

import datachain as dc
from datachain import C, DataModel, func
from datachain.lib.signal_schema import AmbiguousSignalError
from datachain.lib.utils import DataChainColumnError, DataChainParamsError


class _Foo(DataModel):
    a: int = 0
    b: str = ""


class _Bar(DataModel):
    x: float = 0.0


class _Holder(DataModel):
    id: int = 0
    payload: str | int = 0


def test_mutate_copying_union_arm_leaf_is_optional(test_session):
    chain = dc.read_values(
        id=[1, 2, 3],
        v=[1, "a", None],
        output={"id": int, "v": int | str | None},
        session=test_session,
    )
    out = chain.mutate(x=C("v.int"))
    assert out.schema["x"] == int | None
    assert out.order_by("id").to_values("x") == [1, None, None]
    out.save("u_mutate_copy_arm_leaf")
    reloaded = dc.read_dataset("u_mutate_copy_arm_leaf", session=test_session)
    assert reloaded.order_by("id").to_values("x") == [1, None, None]


def test_mutate_union_arms(test_session):
    chain = dc.read_values(
        id=[1, 2, 3],
        v=[1, "a", None],
        output={"id": int, "v": int | str | None},
        session=test_session,
    )
    updated = chain.mutate(
        v__int=C("v.int") + 4,
        v__str=func.string.replace("v.str", "a", "A"),
    )
    updated.save("u_mutate_arms")
    reloaded = dc.read_dataset("u_mutate_arms", session=test_session)
    assert reloaded.order_by("id").to_values("v") == [5, "A", None]
    assert reloaded.order_by("id").to_values("v.int") == [5, None, None]
    assert reloaded.filter(C("v.int") == 5).count() == 1


def test_mutate_optional_model_leaves_none_rows(test_session):
    class _WithTags(DataModel):
        b: str = ""
        tags: list[str] = Field(default_factory=list)

    chain = dc.read_values(
        id=[1, 2],
        foo=[_WithTags(b="old", tags=["x"]), None],
        new_tags=[["y"], ["z"]],
        output={"id": int, "foo": _WithTags | None, "new_tags": list[str]},
        session=test_session,
    ).mutate(foo__b="new", foo__tags=C("new_tags"))
    chain.save("u_mutate_opt_model")
    reloaded = dc.read_dataset("u_mutate_opt_model", session=test_session)
    assert reloaded.order_by("id").to_values("foo") == [
        _WithTags(b="new", tags=["y"]),
        None,
    ]
    assert reloaded.filter(C("foo.b") == "new").count() == 1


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


class _Opt(DataModel):
    a: int = 0
    b: str = ""
    opt: int | None = None


@pytest.fixture
def optional_model_chain(test_session):
    return dc.read_values(
        id=[1, 2],
        g=[1, 1],
        foo=[None, _Opt(a=10, b="old", opt=99)],
        other=[_Foo(a=20, b="other"), None],
        output={"id": int, "g": int, "foo": _Opt | None, "other": _Foo | None},
        session=test_session,
    )


def test_mutate_required_fields_on_optional_model_same_parent(
    test_session, optional_model_chain
):
    optional_model_chain.mutate(
        foo__a=C("foo.a") + 1,
        foo__b=func.string.replace("foo.b", "o", "O"),
    ).save("u_mutate_opt_expr")
    reloaded = dc.read_dataset("u_mutate_opt_expr", session=test_session)
    assert reloaded.order_by("id").to_values("foo") == [
        None,
        _Opt(a=11, b="Old", opt=99),
    ]


def test_mutate_optional_field_from_same_parent_expressions(optional_model_chain):
    assert optional_model_chain.mutate(foo__opt=C("foo.a") + 1).order_by(
        "id"
    ).to_values("foo.opt") == [None, 11]
    assert optional_model_chain.mutate(foo__opt=func.string.length("foo.b")).order_by(
        "id"
    ).to_values("foo.opt") == [None, 3]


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


def test_mutate_optional_field_accepts_non_null_literal(
    test_session, optional_model_chain
):
    plain = dc.read_values(
        id=[1],
        foo=[_Opt(a=10, b="old", opt=1)],
        output={"id": int, "foo": _Opt},
        session=test_session,
    )
    assert optional_model_chain.mutate(foo__opt=5).order_by("id").to_values("foo") == [
        None,
        _Opt(a=10, b="old", opt=5),
    ]
    assert plain.mutate(foo__opt=5).to_values("foo") == [_Opt(a=10, b="old", opt=5)]


@pytest.mark.parametrize(
    "bad_call",
    [
        lambda c, w: c.mutate(foo__a=C("other.a") + 1),
        lambda c, w: c.mutate(foo__a=C("other.a")),
        lambda c, w: c.mutate(foo__b=func.string.replace("other.b", "o", "O")),
        lambda c, w: c.mutate(foo__a=func.first("foo.a").over(w)),
    ],
    ids=["other_arith", "other_col", "other_str", "window_first"],
)
def test_mutate_optional_model_rejects_nullable_write_to_required_field(
    test_session, bad_call
):
    chain = dc.read_values(
        id=[1, 2],
        g=[1, 1],
        foo=[None, _Opt(a=10, b="old")],
        other=[_Foo(a=20, b="other"), None],
        output={"id": int, "g": int, "foo": _Opt | None, "other": _Foo | None},
        session=test_session,
    )
    w = func.window(partition_by="g", order_by="id")
    with pytest.raises(ValueError, match="Altering nested column type is not allowed"):
        bad_call(chain, w)


def test_mutate_optional_model_rejects_incompatible_scalar_type(test_session):
    plain = dc.read_values(
        id=[1], foo=[_Opt(opt=1)], output={"id": int, "foo": _Opt}, session=test_session
    )
    with pytest.raises(ValueError, match="Altering nested column type is not allowed"):
        plain.mutate(foo__opt="bad")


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
    "copy_path",
    ["v._Foo", "o.inner", "h.payload", "w.leaf"],
    ids=["union_arm", "opt_model", "opt_union_field", "opt_nested_union"],
)
def test_mutate_rejects_copying_model_or_union_out_of_tagged_parent(
    test_session, copy_path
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
    with pytest.raises(DataChainColumnError) as exc:
        chain.mutate(res=C(copy_path))
    msg = str(exc.value)
    assert copy_path in msg or copy_path.replace(".", "__") in msg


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
    "tag_target",
    ["v___type_tag", "o___type_tag"],
    ids=["union_tag", "opt_tag"],
)
def test_mutate_rejects_type_tag_columns(test_session, tag_target):
    class _Leaf(DataModel):
        a: int
        b: str = "x"

    class _Wrap(DataModel):
        leaf: _Leaf | None = None

    chain = dc.read_values(
        id=[1, 2, 3],
        v=[_Leaf(a=10), _Bar(x=2.0), _Leaf(a=20)],
        o=[_Wrap(leaf=_Leaf(a=5)), _Wrap(leaf=None), None],
        tag_val=[None, "str", None],
        output={
            "id": int,
            "v": _Leaf | _Bar,
            "o": _Wrap | None,
            "tag_val": str | None,
        },
        session=test_session,
    )
    with pytest.raises(DataChainColumnError, match=r"type.?tag"):
        chain.mutate(**{tag_target: C("tag_val")})


def test_mutate_cross_arm_expressions_keep_nullable_types(test_session):
    class _Leaf(DataModel):
        a: int
        b: str = "x"

    class _Wrap(DataModel):
        leaf: _Leaf | None = None

    chain = dc.read_values(
        id=[1, 2, 3],
        v=[_Leaf(a=10), _Bar(x=2.0), _Leaf(a=20)],
        o=[_Wrap(leaf=_Leaf(a=5)), _Wrap(leaf=None), None],
        output={"id": int, "v": _Leaf | _Bar, "o": _Wrap | None},
        session=test_session,
    )
    out = chain.mutate(
        v_str=func.cast("v._Leaf.a", str),
        v_pick=func.ifelse(C("v._Leaf.a") > 15, "hi", "lo"),
        o_best=func.greatest("o.leaf.a", 7),
    ).order_by("id")
    assert out.schema["v_str"] == str | None
    assert out.schema["o_best"] == int | None
    assert out.to_list("v_str", "v_pick", "o_best") == [
        ("10", "lo", 7),
        (None, "lo", None),
        ("20", "hi", None),
    ]


@pytest.mark.parametrize(
    "copy_fn",
    [
        lambda c: c.mutate(doc__tags=C("other.tags")),
        lambda c: c.mutate(t=C("other.tags")).mutate(doc__tags=C("t")),
    ],
    ids=["direct", "two_step"],
)
def test_mutate_rejects_incompatible_nested_container(test_session, copy_fn):
    class _Doc(DataModel):
        title: str = ""
        tags: list[str] = Field(default_factory=list)

    class _OtherDoc(DataModel):
        tags: list[str] = Field(default_factory=list)

    doc_chain = dc.read_values(
        id=[1, 2],
        doc=[None, _Doc(title="hi", tags=[])],
        other=[_OtherDoc(tags=["z"]), None],
        output={"id": int, "doc": _Doc | None, "other": _OtherDoc | None},
        session=test_session,
    )
    with pytest.raises(ValueError, match="Altering nested column type is not allowed"):
        copy_fn(doc_chain)


@pytest.mark.parametrize(
    "bad_call",
    [
        lambda c: c.mutate(doc__title=func.array.get_element("doc.tags", 0)),
        lambda c: c.mutate(doc__title=func.array.get_element("req_tags", 0)),
    ],
    ids=["same_doc_tags", "req_top_tags"],
)
def test_mutate_array_get_element_rejected_for_required_field(test_session, bad_call):
    class _Doc(DataModel):
        title: str = ""
        tags: list[str] = Field(default_factory=list)

    chain = dc.read_values(
        id=[1, 2],
        req_tags=[["a"], []],
        doc=[_Doc(title="x"), _Doc(title="y")],
        output={"id": int, "req_tags": list[str], "doc": _Doc | None},
        session=test_session,
    )
    with pytest.raises(ValueError, match="Altering nested column type is not allowed"):
        bad_call(chain)


def test_mutate_array_get_element_allowed_for_optional_field(test_session):
    class _Doc(DataModel):
        title: str = ""
        opt_title: str | None = None
        tags: list[str] = Field(default_factory=list)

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
    class _Doc(DataModel):
        tags: list[str] = Field(default_factory=list)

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


def test_mutate_column_rename_and_copy_rules(test_session):
    chain = dc.read_values(
        id=[1, 2],
        y=[10, 20],
        tmp=["new1", "new2"],
        m=[_Foo(a=10, b="old1"), _Foo(a=20, b="old2")],
        session=test_session,
    )
    renamed_nested = chain.mutate(m__b=C("tmp"))
    assert "tmp" not in renamed_nested.schema
    assert renamed_nested.order_by("id").to_values("m.b") == ["new1", "new2"]

    overwritten_top = chain.mutate(y=C("id"))
    assert "id" not in overwritten_top.schema
    assert sorted(overwritten_top.to_values("y")) == [1, 2]

    copied_from_nested = chain.mutate(z=C("m.a"))
    assert "m" in copied_from_nested.schema
    assert copied_from_nested.order_by("id").to_values("z") == [10, 20]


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


def test_mutate_optional_model_twelve_steps_save_roundtrip(test_session):
    chain = dc.read_values(
        id=[1, 2],
        m=[_Foo(a=0, b="x"), None],
        output={"id": int, "m": _Foo | None},
        session=test_session,
    )
    for _ in range(12):
        chain = chain.mutate(m__a=C("m.a") + 1)
    saved = chain.save("opt_model_twelve_mutates")
    assert saved.schema["m"] == _Foo | None
    assert saved.order_by("id").to_list("id", "m") == [
        (1, _Foo(a=12, b="x")),
        (2, None),
    ]


def test_mutate_optional_model_length_and_literal_ifelse(test_session):
    chain = dc.read_values(
        id=[1, 2],
        m=[_Foo(a=0, b="abcd"), None],
        output={"id": int, "m": _Foo | None},
        session=test_session,
    )
    updated = chain.mutate(
        m__a=func.string.length("m.b"),
        m__b=func.ifelse(C("id") == 1, "x", "y"),
    ).save("nested_length_and_lit_else")
    assert updated.order_by("id").to_list("id", "m") == [
        (1, _Foo(a=4, b="x")),
        (2, None),
    ]


def test_mutate_rejects_null_literal_write_to_required_nested_field(test_session):
    class _Req(DataModel):
        s: str

    chain = dc.read_values(
        id=[1, 2], req_model=[_Req(s="a"), _Req(s="b")], session=test_session
    )
    with pytest.raises(ValueError, match="Altering nested column type is not allowed"):
        chain.mutate(req_model__s=func.ifelse(C("id") == 1, "ok", func.literal(None)))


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
    with pytest.raises(AmbiguousSignalError):
        chain.mutate(u__shared=2)


def test_mutate_two_level_optional_model_keeps_both_absent_levels(test_session):
    class _Inner(DataModel):
        v: int = 0

    class _Outer(DataModel):
        inner: _Inner | None = None

    chain = dc.read_values(
        id=[1, 2, 3],
        outer=[_Outer(inner=_Inner(v=1)), _Outer(inner=None), None],
        output={"id": int, "outer": _Outer | None},
        session=test_session,
    ).mutate(outer__inner__v=99)
    assert chain.order_by("id").to_values("outer") == [
        _Outer(inner=_Inner(v=99)),
        _Outer(inner=None),
        None,
    ]


def test_mutate_rejects_unwindowed_aggregate_and_func_mod_zero_into_required_nested(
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
            func.greatest("r.x", 1) % 0.5,
            func.greatest("r.x", 1) // False,
            C("r.x") % 0.5,
            C("r.x") % -0.5,
            C("r.x") % float("nan"),
            (C("r.x") + 0) // 0,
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


def test_stale_string_column_rebound_to_int_uses_numeric_addition(test_session):
    q = dc.read_values(id=[1, 2], r=["42", "10"], session=test_session)
    r = q.column("r")
    q2 = q.mutate(r=func.cast("r", int))

    out = q2.mutate(k=func.ifelse(C.r == 42, r + r, r))
    assert out.order_by("id").to_values("k") == [84, 10]
    assert q2.mutate(k=r + r + r).order_by("id").to_values("k") == [126, 30]


def test_deep_alternating_boolean_filter_avoids_recursion_error(test_session):
    q = dc.read_values(x=[1, 2, 3], session=test_session)
    cond = C("x") == 1
    for i in range(120):
        cond = (cond | (C("x") == 2)) if i % 2 == 0 else (cond & (C("x") > 0))
    assert q.filter(cond).order_by("x").to_values("x") == [1, 2]


def test_ifelse_and_greatest_least_mixed_numeric_promotion_and_nullability(
    test_session,
):
    q_null = dc.read_values(
        id=[1, 2],
        x=[1, None],
        output={"id": int, "x": int | None},
        session=test_session,
    )
    res = q_null.mutate(v=func.ifelse(C.id == 2, C.x + 1, 1.5))
    assert res.order_by("id").to_list("id", "v") == [(1, 1.5), (2, None)]
    assert res.persist().order_by("id").to_list("id", "v") == [(1, 1.5), (2, None)]

    q_mix = dc.read_values(x=[1, 2, 3], y=[2.5, 1.5, 1.5], session=test_session)
    for fn, expected in ((func.greatest, ("2.0", [2])), (func.least, ("1.0", [1]))):
        target_str, expected_ids = expected
        mutated = q_mix.mutate(k=fn("x", "y"))
        pred = func.cast("k", str) == target_str
        assert mutated.filter(pred).to_values("x") == expected_ids
        assert mutated.persist().filter(pred).to_values("x") == expected_ids
