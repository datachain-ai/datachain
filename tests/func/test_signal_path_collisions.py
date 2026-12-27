"""User-scenario tests for signal names colliding with flat ``__`` or trailing ``_``."""

import json
from typing import Any, cast

import pytest

import datachain as dc
from datachain import C, DataModel, Sys, func
from datachain.lib.utils import DataChainColumnError, DataChainParamsError


class ValueUnionOuter(DataModel):
    v: int | str | None = None


class Inner(DataModel):
    x: int = 0


class Other(DataModel):
    y: int = 0


class InnerUnionOuter(DataModel):
    v: Inner


class NullableInnerOuter(DataModel):
    inner: Inner | None = None


class RequiredInnerOuter(DataModel):
    inner: Inner


class ScalarInner(DataModel):
    inner: int = 0


class Item(DataModel):
    name: str
    val: int


class JsonSpec(DataModel):
    a: int
    a_: Inner


class AllDefaults(DataModel):
    x: int | None = None


@pytest.fixture
def double_underscore_union_rows(test_session):
    return dc.read_values(
        id=[1, 2, 3, 4],
        o=[
            ValueUnionOuter(v=10),
            ValueUnionOuter(v=None),
            ValueUnionOuter(v="hi"),
            ValueUnionOuter(v=None),
        ],
        o__v=[100, 200, None, None],
        output={"id": int, "o": ValueUnionOuter, "o__v": int | None},
        session=test_session,
    )


@pytest.fixture
def trailing_underscore_rows(test_session):
    return dc.read_values(
        id=[1, 2],
        file=[Item(name="a", val=1), Item(name="b", val=2)],
        file_=[Item(name="x", val=10), Item(name="x", val=20)],
        my=[Inner(x=1), Inner(x=2)],
        my__file=[Item(name="f1", val=5), Item(name="f1", val=6)],
        session=test_session,
    )


def test_double_underscore_and_nested_union_isnone_and_exprs(
    double_underscore_union_rows,
):
    assert (
        double_underscore_union_rows.mutate(
            v_missing=func.isnone("o.v"),
            col_missing=func.isnone("o__v"),
        )
        .order_by("id")
        .to_list("v_missing", "col_missing")
    ) == [
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ]

    expr_rows = (
        double_underscore_union_rows.mutate(
            s=func.cast("o__v", str),
            g=func.greatest("o__v", 150),
            tag=func.ifelse(func.isnone("o__v"), "none", "set"),
        )
        .order_by("id")
        .to_list("s", "g", "tag")
    )
    assert expr_rows == [
        ("100", 150, "set"),
        ("200", 200, "set"),
        (None, None, "none"),
        (None, None, "none"),
    ]


def test_double_underscore_and_nested_union_group_by(double_underscore_union_rows):
    assert (
        double_underscore_union_rows.group_by(
            n_v=func.count("o.v"),
            n_col=func.count("o__v"),
            partition_by="o__v",
        )
        .order_by("o__v")
        .to_list("o__v", "n_v", "n_col")
    ) == [
        (100, 1, 1),
        (200, 0, 1),
        (None, 1, 0),
    ]

    with pytest.raises(DataChainColumnError, match="has no single column"):
        double_underscore_union_rows.group_by(total=func.sum("o.v")).to_list()
    assert double_underscore_union_rows.group_by(total=func.sum("o__v")).to_values(
        "total"
    ) == [300]


@pytest.mark.parametrize("ref", ["o__v", C("o__v")], ids=["str", "col"])
def test_double_underscore_and_nested_union_selection(
    double_underscore_union_rows, ref
):
    assert sorted(
        v or -1 for v in double_underscore_union_rows.distinct(ref).to_values("o__v")
    ) == [-1, 100, 200]
    assert double_underscore_union_rows.select(ref).order_by("o__v").to_values(
        "o__v"
    ) == [100, 200, None, None]
    dropped = double_underscore_union_rows.select_except(ref)
    assert set(dropped.schema) == {"id", "o"}
    assert dropped.order_by("id").to_list("id", "o") == [
        (1, ValueUnionOuter(v=10)),
        (2, ValueUnionOuter(v=None)),
        (3, ValueUnionOuter(v="hi")),
        (4, ValueUnionOuter(v=None)),
    ]


def test_double_underscore_and_nested_union_diff(
    double_underscore_union_rows, test_session
):
    other = dc.read_values(
        id=[1, 2],
        o=[ValueUnionOuter(v="diff"), ValueUnionOuter(v=None)],
        o__v=[100, 999],
        output={"id": int, "o": ValueUnionOuter, "o__v": int | None},
        session=test_session,
    )
    rows = (
        double_underscore_union_rows.filter(C("o__v").isnot(None))
        .diff(other, on="o__v", same=True, status_col="diff")
        .order_by("o__v", "diff")
        .to_list("o__v", "diff")
    )
    assert rows == [(100, "M"), (200, "A"), (999, "D")]


def test_double_underscore_coexistence_with_nested_models_and_roundtrip(test_session):
    # Multi-arm union alongside model field of same db-prefix.
    union_rows = dc.read_values(
        id=[1, 2],
        o=[ScalarInner(inner=20), ScalarInner(inner=10)],
        o__inner=[1, "tag"],
        output={"id": int, "o": ScalarInner | Other, "o__inner": int | str},
        session=test_session,
    )
    assert union_rows.order_by("o.inner").to_list("id", "o.inner") == [(2, 10), (1, 20)]
    assert union_rows.order_by("id").select("o__inner").to_values("o__inner") == [
        1,
        "tag",
    ]
    assert union_rows.group_by(cnt=func.count(), partition_by="o__inner").count() == 2

    # Flat scalar alongside optional nested model subtree.
    rows = dc.read_values(
        id=[1, 2],
        o=[InnerUnionOuter(v=Inner(x=7)), None],
        o__v=["alpha", "beta"],
        output={"id": int, "o": InnerUnionOuter | None, "o__v": str},
        session=test_session,
    )
    measured = rows.mutate(n=func.string.length("o__v"))
    assert measured.schema["n"] is int
    assert measured.order_by("id").to_list("id", "n") == [(1, 5), (2, 4)]

    with pytest.raises(
        DataChainParamsError, match="doesn't support complex object columns"
    ):
        rows.mutate(n=func.string.length("o.v")).to_list()

    round_tripped = dc.read_records(
        rows.to_records(),
        schema={"id": int, "o": InnerUnionOuter | None, "o__v": str},
        session=test_session,
    )
    assert round_tripped.order_by("id").to_list("o", "o__v") == [
        (InnerUnionOuter(v=Inner(x=7)), "alpha"),
        (None, "beta"),
    ]
    rows.save("double_underscore_roundtrip")
    saved = dc.read_dataset("double_underscore_roundtrip", session=test_session)
    assert saved.schema["o__v"] is str
    assert saved.order_by("id").to_list("o", "o__v") == [
        (InnerUnionOuter(v=Inner(x=7)), "alpha"),
        (None, "beta"),
    ]

    # All-defaults optional model with colliding double-underscore sibling.
    defaults_rows = dc.read_values(
        id=[1, 2],
        o=[AllDefaults(x=1), None],
        o__v=["alpha", "beta"],
        output={"id": int, "o": AllDefaults | None, "o__v": str},
        session=test_session,
    )
    defaults_back = dc.read_records(
        defaults_rows.order_by("id").to_records(),
        schema=defaults_rows.schema,
        session=test_session,
    )
    assert defaults_back.order_by("id").to_list("id", "o", "o__v") == [
        (1, AllDefaults(x=1), "alpha"),
        (2, None, "beta"),
    ]

    # Copying nested submodel keeps colliding flat column intact.
    with_flat_col = dc.read_values(
        id=[1, 2],
        o=[InnerUnionOuter(v=Inner(x=5)), InnerUnionOuter(v=Inner(x=6))],
        o__v=[50, 60],
        output={"id": int, "o": InnerUnionOuter, "o__v": int},
        session=test_session,
    )
    assert with_flat_col.mutate(sub=C("o.v")).order_by("id").to_list(
        "sub.x", "o__v"
    ) == [(5, 50), (6, 60)]


def test_trailing_underscore_selection_grouping_order_mutate_and_merge(
    trailing_underscore_rows, tmp_path, test_session
):
    rows = trailing_underscore_rows
    assert rows.order_by("id").select(C("file_.name")).to_list("file_.name") == [
        ("x",),
        ("x",),
    ]
    assert rows.distinct(C("file_.name")).to_values("file_.name") == ["x"]
    assert rows.order_by("id").select_except(C("file_.name")).to_list("file_.val") == [
        (10,),
        (20,),
    ]
    assert rows.order_by("id").select(C("my__file")).to_list("my__file") == [
        (Item(name="f1", val=5),),
        (Item(name="f1", val=6),),
    ]
    assert rows.distinct(C("my__file.name")).to_values("my__file.name") == ["f1"]
    assert rows.distinct(C("my__file")).order_by("my__file.val").to_values(
        "my__file"
    ) == [Item(name="f1", val=5), Item(name="f1", val=6)]

    for total_expr, part_expr in (
        (func.sum("file_.val"), "file_.name"),
        (func.sum(C("file_.val")), C("file_.name")),
    ):
        assert rows.group_by(total=total_expr, partition_by=part_expr).to_list(
            "file_.name", "total"
        ) == [("x", 30)]

    assert rows.order_by("file_.val", descending=True).to_values("id") == [2, 1]
    assert rows.mutate(name_len=func.string.length("file_.name")).order_by(
        "id"
    ).to_values("name_len") == [1, 1]

    left_trail = dc.read_values(
        id=[1], file=[Item(name="a", val=1)], session=test_session
    )
    right_trail = dc.read_values(
        id=[1], file_=[Item(name="b", val=2)], session=test_session
    )
    assert left_trail.merge(right_trail, on="id").to_list(
        "file.name", "file_.name"
    ) == [("a", "b")]

    json_path = tmp_path / "data.jsonl"
    json_path.write_text(
        json.dumps({"a": 1, "a_": {"x": 42}})
        + "\n"
        + json.dumps({"a": 2, "a_": {"x": 99}})
        + "\n"
    )
    json_chain = dc.read_json(
        json_path.as_uri(), format="jsonl", spec=JsonSpec, session=test_session
    )
    assert json_chain.select("jsonl.a_.x").order_by("jsonl.a_.x").to_values(
        "jsonl.a_.x"
    ) == [42, 99]


def _read_values_with_name(s, name: str):
    kwargs: dict[str, list[int]] = {name: [1]}
    return dc.read_values(id=[1], session=s, **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_name", ["a.b", "k___type_tag"], ids=["dot", "type_tag"])
@pytest.mark.parametrize(
    "create",
    [
        _read_values_with_name,
        lambda s, name: dc.read_values(id=[1], session=s).map(
            lambda id: 1, output={name: int}
        ),
        lambda s, name: dc.read_values(id=[1], session=s).gen(
            lambda id: [(1,)], output={name: int}
        ),
        lambda s, name: dc.read_values(id=[1], session=s).agg(
            lambda id: [(1,)], output={name: int}, partition_by="id"
        ),
        lambda s, name: dc.read_records([{name: 1}], schema={name: int}, session=s),
        lambda s, name: dc.read_values(id=[1], a=[Inner(x=1)], session=s).mutate(
            **{name: 2}
        ),
        lambda s, name: dc.read_values(id=[1], session=s).select(**{name: C("id")}),
        lambda s, name: dc.read_values(id=[1], session=s).group_by(
            **{name: func.count()}
        ),
    ],
    ids=[
        "read_values",
        "map",
        "gen",
        "agg",
        "read_records",
        "mutate",
        "select",
        "group_by",
    ],
)
def test_top_level_signal_rejects_dots_and_reserved_type_tag(
    test_session, create, bad_name
):
    with pytest.raises(DataChainColumnError) as exc:
        create(test_session, bad_name)
    assert bad_name in str(exc.value)
    assert dc.read_values(id=[1], kind_type_tag=["ok"], session=test_session).to_values(
        "kind_type_tag"
    ) == ["ok"]


@pytest.mark.parametrize(
    ("op", "match_tokens"),
    [
        (
            lambda s: dc.read_values(o=[Inner(x=1)], o__x=[5], session=s),
            ("o.x", "o__x"),
        ),
        (
            lambda s: dc.read_values(k=[Inner(x=1)], k__x=[Other(y=2)], session=s),
            ("k.x", "k__x"),
        ),
        (
            lambda s: dc.read_values(k__x=[Other(y=2)], k=[Inner(x=1)], session=s),
            ("k.x", "k__x"),
        ),
        (
            lambda s: dc.read_values(
                k=[Inner(x=1)],
                k__x=[Other(y=2)],
                output=cast("dict[str, Any]", {"k": Inner, "k__x": Other | int}),
                session=s,
            ),
            ("same export column",),
        ),
        (
            lambda s: dc.read_values(
                p=[NullableInnerOuter(inner=Inner(x=3))],
                p__inner=[Other(y=4)],
                session=s,
            ),
            ("p.inner", "p__inner"),
        ),
        (
            lambda s: dc.read_values(
                id=[1], a__x=[10], src=[Inner(x=1)], session=s
            ).mutate(a=C("src")),
            ("a.x", "a__x"),
        ),
        (
            lambda s: dc.read_values(id=[1], o=[Inner(x=7)], session=s).map(
                lambda id: 5, output={"o__x": int}
            ),
            ("o.x", "o__x"),
        ),
        (
            lambda s: dc.read_values(id=[1], o=[Inner(x=7)], session=s).map(
                lambda o: Other(y=o.x), output={"o__x": Other}
            ),
            ("o.x", "o__x"),
        ),
        (
            lambda s: dc.read_values(id=[1], o=[Inner(x=7)], session=s).flat_map(
                lambda o: [(Other(y=o.x),)], output={"o__x": Other}
            ),
            ("o.x", "o__x"),
        ),
        (
            lambda s: dc.read_values(id=[1], o=[Inner(x=7)], session=s).gen(
                lambda id, o: [(o, 5)], output={"o": Inner, "o__x": int}
            ),
            ("o.x", "o__x"),
        ),
        (
            lambda s: dc.read_values(id=[1], o=[Inner(x=7)], session=s).agg(
                lambda id, o: [(o[0], 5)],
                output={"o": Inner, "o__x": int},
                partition_by="id",
            ),
            ("o.x", "o__x"),
        ),
        (
            lambda s: dc.read_values(id=[1], o=[Inner(x=7)], session=s).group_by(
                o__x=func.count(), partition_by="o"
            ),
            ("o.x", "o__x"),
        ),
    ],
    ids=[
        "read_values_scalar",
        "read_values_model",
        "read_values_model_reversed",
        "read_values_union",
        "read_values_nested_opt",
        "mutate_model",
        "map_scalar",
        "map_model",
        "flat_map_model",
        "gen",
        "agg",
        "group_by",
    ],
)
def test_colliding_double_underscore_and_nested_paths_rejected(
    test_session, op, match_tokens
):
    with pytest.raises(DataChainColumnError) as exc:
        op(test_session)
    msg = str(exc.value)
    for token in match_tokens:
        assert token in msg
    assert "_type_tag" not in msg


def test_non_colliding_double_underscore_siblings_work_across_ops(test_session):
    chain = dc.read_values(k=[Inner(x=1)], k__other=[Inner(x=30)], session=test_session)
    assert chain.to_values("k.x") == [1]
    assert chain.merge(chain, on="k.x", inner=True).to_values("k.x") == [1]
    assert chain.subtract(chain, on="k.x").count() == 0
    assert chain.group_by(n=func.count(), partition_by="k.x").to_list("k.x", "n") == [
        (1, 1)
    ]
    assert chain.diff(chain, on="k.x", same=True, status_col="diff").to_list(
        "diff", "k", "k__other"
    ) == [("S", Inner(x=1), Inner(x=30))]

    with_dunder = dc.read_values(id=[1], o__v=[10], session=test_session).map(
        o=lambda id: Inner(x=id), output={"o": Inner}
    )
    assert with_dunder.to_list("id", "o", "o__v") == [(1, Inner(x=1), 10)]

    with_model = dc.read_values(id=[1], o=[Inner(x=1)], session=test_session).map(
        o__v=lambda id: 10, output={"o__v": int}
    )
    assert with_model.to_list("id", "o", "o__v") == [(1, Inner(x=1), 10)]


def test_subtract_and_diff_with_double_underscore_sibling(test_session):
    left = dc.read_values(
        id=[1, 2],
        k=[
            RequiredInnerOuter(inner=Inner(x=1)),
            RequiredInnerOuter(inner=Inner(x=2)),
        ],
        k__inner=[10, 20],
        output={"id": int, "k": RequiredInnerOuter | None, "k__inner": int},
        session=test_session,
    )
    right_sub = dc.read_values(
        id=[1, 2],
        k=[NullableInnerOuter(inner=None), NullableInnerOuter(inner=Inner(x=2))],
        k__inner=[10, 20],
        output={"id": int, "k": NullableInnerOuter | None, "k__inner": int},
        session=test_session,
    )
    assert left.subtract(right_sub, on="k").to_values("id") == [1]

    right_diff = dc.read_values(
        id=[1, 3],
        k=[
            RequiredInnerOuter(inner=Inner(x=1)),
            RequiredInnerOuter(inner=Inner(x=3)),
        ],
        k__inner=[10, 30],
        output={"id": int, "k": RequiredInnerOuter | None, "k__inner": int},
        session=test_session,
    )
    assert left.diff(right_diff, on="k", same=True, status_col="diff").order_by(
        "diff", "k.inner.x"
    ).to_list("diff", "k.inner.x") == [("A", 2), ("D", 3), ("S", 1)]

    class _Mid(DataModel):
        x: Inner

    class _Outer(DataModel):
        z__x: int
        z: _Mid

    l_cmp = dc.read_values(
        id=[1], o=[_Outer(z__x=1, z=_Mid(x=Inner(x=10)))], session=test_session
    )
    r_cmp = dc.read_values(
        id=[1], o=[_Outer(z__x=2, z=_Mid(x=Inner(x=10)))], session=test_session
    )
    assert l_cmp.diff(
        r_cmp, on="id", compare="o", same=True, status_col="diff"
    ).to_list("diff", "id") == [("M", 1)]


def test_model_field_with_double_underscore_roundtrip(test_session):
    class _Rec(DataModel):
        user__id: int = 0

    chain = dc.read_values(
        id=[1, 2], rec=[_Rec(user__id=10), _Rec(user__id=20)], session=test_session
    )
    assert chain.order_by("id").to_values("rec.user__id") == [10, 20]
    assert chain.filter(C("rec.user__id") == 10).to_values("id") == [1]
    updated = chain.mutate(rec__user__id=9)
    updated.save("model_field_double_underscore")
    reloaded = dc.read_dataset("model_field_double_underscore", session=test_session)
    assert reloaded.order_by("id").to_values("rec.user__id") == [9, 9]


@pytest.mark.parametrize(
    ("extra", "expected_schema", "save_name"),
    [
        ({}, {"id", "o__v"}, "double_underscore_overwrite_alone"),
        (
            {"o": [InnerUnionOuter(v=Inner(x=7)), InnerUnionOuter(v=Inner(x=8))]},
            {"id", "o", "o__v"},
            "double_underscore_overwrite_with_model",
        ),
    ],
    ids=["alone", "with_competing_model"],
)
def test_mutate_overwrites_top_level_double_underscore_column(
    test_session, extra, expected_schema, save_name
):
    chain = dc.read_values(id=[1, 2], o__v=[1, 2], session=test_session, **extra)
    updated = chain.mutate(o__v=C("o__v") + 1)
    assert set(updated.schema) == expected_schema
    assert updated.order_by("id").to_values("o__v") == [2, 3]
    updated.save(save_name)
    reloaded = dc.read_dataset(save_name, session=test_session)
    assert set(reloaded.schema) == expected_schema
    assert reloaded.order_by("id").to_values("o__v") == [2, 3]


def test_group_by_partition_and_auto_name_collisions(test_session):
    chain = dc.read_values(x=[1, 1, 2], z=["a", "a", "bb"], session=test_session)
    length = func.string.length("z")
    for cols in (
        [length.label("k"), func.cast("x", int).label("k")],
        ["x", length.label("x")],
    ):
        with pytest.raises(DataChainColumnError, match="duplicate partition_by column"):
            chain.group_by(n=func.count(), partition_by=cols)
    with pytest.raises(DataChainColumnError, match="conflicts with aggregation"):
        chain.group_by(x=func.count(), partition_by="x")

    grouped = chain.group_by(
        n=func.count(),
        partition_by=[func.string.length("z").label("gr_0"), C("x") + 10],
    )
    assert set(grouped.schema) == {"gr_0", "gr_1", "n"}
    assert grouped.order_by("gr_0").to_list("gr_0", "gr_1", "n") == [
        (1, 11, 2),
        (2, 12, 1),
    ]

    ci_grouped = chain.group_by(partition_by=C("x") + 1, GR_0=func.count())
    assert sorted(ci_grouped.to_list("gr_1", "GR_0")) == [(2, 2), (3, 1)]


@pytest.mark.parametrize(
    ("op", "match_str"),
    [
        (lambda s: dc.read_values(_custom_types=[1], session=s), "_custom_types"),
        (
            lambda s: dc.read_records(
                [{"_custom_types": 1}], schema={"_custom_types": int}, session=s
            ),
            "_custom_types",
        ),
        (
            lambda s: dc.read_values(items=[[1, 2]], session=s).unnest(
                "items", output="_custom_types"
            ),
            "_custom_types",
        ),
        (
            lambda s: dc.read_values(i=[1, 2], session=s).group_runs(
                C("i") > 0, time="i", _custom_types=func.count()
            ),
            "_custom_types",
        ),
        (
            lambda s: dc.read_values(id=[1], session=s).group_by(
                _custom_types=func.count()
            ),
            "_custom_types",
        ),
        (
            lambda s: dc.read_records([{"sys": 1}], schema={"sys": int}, session=s),
            "sys",
        ),
        (
            lambda s: dc.read_records(
                [{"sys__id": 1}], schema={"sys__id": int}, session=s
            ),
            "sys",
        ),
        (
            lambda s: dc.read_values(sys__id=[Inner(x=1)], session=s),
            "sys",
        ),
        (
            lambda s: dc.read_values(sys__rand=[Inner(x=1)], session=s),
            "sys",
        ),
        (
            lambda s: dc.read_values(id=[1], session=s).gen(
                lambda id: [(Sys(id=1, rand=1),)], output={"sys": Sys}
            ),
            "sys",
        ),
        (
            lambda s: dc.read_values(id=[1], session=s).gen(
                lambda id: [(10,)], output={"sys__id": int}
            ),
            "sys",
        ),
        (
            lambda s: dc.read_values(id=[1], session=s).agg(
                lambda id: [(Sys(id=1, rand=1),)],
                output={"sys": Sys},
                partition_by="id",
            ),
            "sys",
        ),
        (
            lambda s: dc.read_values(id=[1], session=s).agg(
                lambda id: [(10,)], output={"sys__id": int}, partition_by="id"
            ),
            "sys",
        ),
        (
            lambda s: dc.read_values(id=[1], session=s).group_by(sys__id=func.count()),
            "sys",
        ),
        (lambda s: dc.read_values(a=[1], session=s).mutate(sys__id=10), "sys"),
        (lambda s: dc.read_values(a=[1], session=s).mutate(my_sys=C("sys")), "sys"),
        (
            lambda s: dc.read_values(id=[1], ys=[2], session=s).merge(
                dc.read_values(id=[1], ys=[3], session=s), on="id", rname="s"
            ),
            "sys",
        ),
        (
            lambda s: dc.read_values(id=[1], ys=[2], session=s).merge(
                dc.read_values(id=[1], ys=[3], session=s), on="id", rname="sys__"
            ),
            "sys",
        ),
        (
            lambda s: dc.read_values(id=[1], val=[10], session=s).merge(
                dc.read_values(id=[1], val=[20], session=s), on="id", rname="r."
            ),
            "r.",
        ),
    ],
    ids=[
        "read_values_custom_types",
        "read_records_custom_types",
        "unnest_custom_types",
        "group_runs_custom_types",
        "group_by_custom_types",
        "read_records_sys",
        "read_records_sys_id",
        "read_values_sys_id_model",
        "read_values_sys_rand_model",
        "gen_sys",
        "gen_sys_id",
        "agg_sys",
        "agg_sys_id",
        "group_by_sys_id",
        "mutate_sys_id",
        "mutate_rename_sys",
        "merge_rname_s_ys",
        "merge_rname_sys_dunder",
        "merge_rname_dot",
    ],
)
def test_reserved_signal_names_rejected(test_session, op, match_str):
    with pytest.raises(DataChainColumnError, match=match_str):
        op(test_session)


def test_merge_auto_renames_case_flattened_and_nonleaf_double_underscore_collisions(
    test_session,
):
    # Right rname="sys" producing valid "sysx" is allowed.
    l_sys = dc.read_values(k=[1], x=[10], session=test_session)
    r_sys = dc.read_values(k=[1], x=[20], session=test_session)
    assert l_sys.merge(r_sys, on="k", rname="sys").to_list("k", "x", "sysx") == [
        (1, 10, 20)
    ]

    # Case-insensitive & flattened collisions auto-suffix right_a -> right_a_1.
    left_ci = dc.read_values(k=[1], a=[10], RIGHT_a=[20], session=test_session)
    right_ci = dc.read_values(k=[1], a=[30], session=test_session)
    assert left_ci.merge(right_ci, on="k").to_list(
        "k", "a", "RIGHT_a", "right_a_1"
    ) == [(1, 10, 20, 30)]

    left_flat = dc.read_values(
        k=[1], a=[Inner(x=10)], right_a__x=[20], session=test_session
    )
    right_flat = dc.read_values(k=[1], a=[Inner(x=30)], session=test_session)
    assert left_flat.merge(right_flat, on="k").to_list(
        "k", "a.x", "right_a__x", "right_a_1.x"
    ) == [(1, 10, 20, 30)]

    # Outer merge: colliding flat scalar on right root gets prefixed; others stay.
    l_out = dc.read_values(
        id=[1, 2],
        o=[InnerUnionOuter(v=Inner(x=7)), InnerUnionOuter(v=Inner(x=8))],
        session=test_session,
    )
    r_out = dc.read_values(id=[1], o__v__x=["r"], session=test_session)
    m_out = l_out.merge(r_out, on="id", inner=False).order_by("id")
    assert m_out.to_list("o.v.x", "right_o__v__x") == [(7, "r"), (8, None)]

    l_keep = dc.read_values(
        id=[1, 2],
        k=[NullableInnerOuter(inner=Inner(x=1)), NullableInnerOuter(inner=None)],
        output={"id": int, "k": NullableInnerOuter},
        session=test_session,
    )
    r_keep = dc.read_values(
        id=[1],
        k=[NullableInnerOuter(inner=Inner(x=1))],
        k__inner=["tag_lookalike"],
        output={"id": int, "k": NullableInnerOuter, "k__inner": str | None},
        session=test_session,
    )
    m_keep = l_keep.merge(r_keep, on="id").order_by("id")
    assert set(m_keep.schema) == {"id", "k", "right_id", "right_k", "k__inner"}
    assert m_keep.to_list("id", "k__inner", "right_k") == [
        (1, "tag_lookalike", NullableInnerOuter(inner=Inner(x=1))),
        (2, None, None),
    ]

    # Non-leaf double-underscore collisions across left/right/renamed roots.
    m1 = dc.read_values(
        k=[1], a=[RequiredInnerOuter(inner=Inner(x=2))], session=test_session
    ).merge(dc.read_values(k=[1], a__inner=[Other(y=5)], session=test_session), on="k")
    assert m1.to_list("k", "a.inner.x", "right_a__inner.y") == [(1, 2, 5)]

    m2 = dc.read_values(k=[1], a__inner=[Other(y=5)], session=test_session).merge(
        dc.read_values(
            k=[1], a=[RequiredInnerOuter(inner=Inner(x=2))], session=test_session
        ),
        on="k",
    )
    assert m2.to_list("k", "a__inner.y", "right_a.inner.x") == [(1, 5, 2)]

    m3 = dc.read_values(k=[1], a__inner=[Inner(x=2)], session=test_session).merge(
        dc.read_values(k=[1], a=[ScalarInner(inner=3)], session=test_session), on="k"
    )
    assert m3.to_list("k", "a__inner.x", "right_a.inner") == [(1, 2, 3)]

    m4 = dc.read_values(k=[1], x=[9], session=test_session).merge(
        dc.read_values(
            k=[1],
            x=[RequiredInnerOuter(inner=Inner(x=2))],
            right_x__inner=[Other(y=5)],
            session=test_session,
        ),
        on="k",
    )
    assert m4.to_list("k", "x", "right_x__inner.y", "right_x_1.inner.x") == [
        (1, 9, 5, 2)
    ]


def test_diff_status_col_rejects_case_insensitive_collision(test_session):
    c1 = dc.read_values(a=[1, 2], v=[10, 20], session=test_session)
    c2 = dc.read_values(a=[1, 2], v=[10, 99], session=test_session)
    with pytest.raises(DataChainColumnError):
        c1.diff(c2, on="a", status_col="A", same=True)


def test_names_differing_only_by_case_are_rejected_everywhere(test_session):
    # Product choice: case-only leaf collisions are rejected on all backends so
    # schemas stay portable between DuckDB and ClickHouse.
    chain = dc.read_values(t=[1, 2], session=test_session)
    with pytest.raises(DataChainColumnError, match="same export column as 't'"):
        chain.mutate(T=C("t") * 10)


def test_model_and_scalar_differing_only_by_case_keep_their_own_values(test_session):
    chain = dc.read_values(m=[Inner(x=1)], M=[7], session=test_session)
    assert chain.mutate(k=C("M") + 1).to_list("m.x", "M", "k") == [(1, 7, 8)]


def _make_inner(id: int) -> Inner:
    return Inner(x=id * 100)


def test_fill_map_rejects_a_duplicate_nested_field(test_session):
    rows = dc.read_values(id=[1, 2], box__x=[7, 8], session=test_session)
    with pytest.raises((ValueError, DataChainColumnError), match="box__x"):
        rows.fill_map(where=C.id == 1, box=_make_inner).to_list()


def test_fill_map_keeps_a_distinct_flat_field(test_session):
    def make_box(id: int) -> Other:
        return Other(y=id * 100)

    rows = dc.read_values(id=[1, 2], box__x=[7, 8], session=test_session)
    result = rows.fill_map(where=C.id == 1, box=make_box)
    assert result.order_by("id").to_list("id", "box__x", "box") == [
        (1, 7, Other(y=100)),
        (2, 8, None),
    ]


def test_fill_map_keeps_a_similarly_named_model(test_session):
    rows = dc.read_values(id=[1, 2], a_=[Inner(x=1), Inner(x=2)], session=test_session)
    result = rows.fill_map(where=C.id == 1, a=_make_inner)
    assert result.order_by("id").to_list("id", "a_", "a") == [
        (1, Inner(x=1), Inner(x=100)),
        (2, Inner(x=2), None),
    ]


def test_fill_map_replaces_an_existing_model_on_matching_rows(test_session):
    rows = dc.read_values(id=[1, 2], box=[Inner(x=1), Inner(x=2)], session=test_session)
    result = rows.fill_map(where=C.id == 1, box=_make_inner)
    assert result.order_by("id").to_list("id", "box") == [
        (1, Inner(x=100)),
        (2, Inner(x=2)),
    ]
