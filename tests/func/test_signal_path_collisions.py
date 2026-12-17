"""User-scenario tests for signal names colliding with flat ``__`` or trailing ``_``."""

import json

import pytest

import datachain as dc
from datachain import C, DataModel, Sys, func
from datachain.lib.file import File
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
    assert rows == [
        (100, "M"),
        (200, "A"),
        (999, "D"),
    ]


def test_double_underscore_union_alongside_model_field(test_session):
    rows = dc.read_values(
        id=[1, 2],
        o=[ScalarInner(inner=20), ScalarInner(inner=10)],
        o__inner=[1, "tag"],
        output={"id": int, "o": ScalarInner | Other, "o__inner": int | str},
        session=test_session,
    )
    assert rows.order_by("o.inner").to_list("id", "o.inner") == [(2, 10), (1, 20)]
    assert rows.order_by("id").select("o__inner").to_values("o__inner") == [1, "tag"]
    assert rows.group_by(cnt=func.count(), partition_by="o__inner").count() == 2


def test_double_underscore_scalar_alongside_optional_model_subtree(test_session):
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


def test_read_records_optional_all_defaults_with_colliding_double_underscore(
    test_session,
):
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


def test_merge_with_colliding_double_underscore_column(test_session):
    left = dc.read_values(
        id=[1, 2],
        k=[NullableInnerOuter(inner=Inner(x=1)), NullableInnerOuter(inner=None)],
        output={"id": int, "k": NullableInnerOuter},
        session=test_session,
    )
    right_opt = dc.read_values(
        id=[1],
        k=[NullableInnerOuter(inner=Inner(x=1))],
        k__inner=["tag_lookalike"],
        output={"id": int, "k": NullableInnerOuter, "k__inner": str | None},
        session=test_session,
    )

    merged = left.merge(right_opt, on="id")
    assert set(merged.schema) == {
        "id",
        "k",
        "right_id",
        "right_k",
        "k__inner",
    }
    assert merged.order_by("id").to_list("id", "k__inner", "right_k") == [
        (1, "tag_lookalike", NullableInnerOuter(inner=Inner(x=1))),
        (2, None, None),
    ]


def test_trailing_underscore_selection(trailing_underscore_rows):
    assert trailing_underscore_rows.order_by("id").select(C("file_.name")).to_list(
        "file_.name"
    ) == [("x",), ("x",)]
    assert trailing_underscore_rows.distinct(C("file_.name")).to_values(
        "file_.name"
    ) == ["x"]
    assert trailing_underscore_rows.order_by("id").select_except(
        C("file_.name")
    ).to_list("file_.val") == [(10,), (20,)]
    assert trailing_underscore_rows.order_by("id").select(C("my__file")).to_list(
        "my__file"
    ) == [
        (Item(name="f1", val=5),),
        (Item(name="f1", val=6),),
    ]
    assert trailing_underscore_rows.distinct(C("my__file.name")).to_values(
        "my__file.name"
    ) == ["f1"]
    assert (
        trailing_underscore_rows.distinct(C("my__file"))
        .order_by("my__file.val")
        .to_values("my__file")
    ) == [
        Item(name="f1", val=5),
        Item(name="f1", val=6),
    ]


@pytest.mark.parametrize(
    ("total_expr", "part_expr"),
    [
        (func.sum("file_.val"), "file_.name"),
        (func.sum(C("file_.val")), C("file_.name")),
    ],
    ids=["str", "col"],
)
def test_trailing_underscore_group_by(trailing_underscore_rows, total_expr, part_expr):
    assert trailing_underscore_rows.group_by(
        total=total_expr, partition_by=part_expr
    ).to_list("file_.name", "total") == [("x", 30)]


def test_trailing_underscore_order_and_mutate(trailing_underscore_rows):
    assert trailing_underscore_rows.order_by("file_.val", descending=True).to_values(
        "id"
    ) == [2, 1]
    assert trailing_underscore_rows.order_by("id").mutate(
        name_len=func.string.length("file_.name")
    ).order_by("id").to_values("name_len") == [1, 1]


def test_trailing_underscore_merge_with_base_root(test_session):
    left_trail = dc.read_values(
        id=[1], file=[Item(name="a", val=1)], session=test_session
    )
    right_trail = dc.read_values(
        id=[1], file_=[Item(name="b", val=2)], session=test_session
    )
    merged_trail = left_trail.merge(right_trail, on="id")
    assert merged_trail.to_list("file.name", "file_.name") == [("a", "b")]


def test_trailing_underscore_json_spec_read(tmp_path, test_session):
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


def test_merge_outer_double_underscore_collision_on_right_root(test_session):
    left = dc.read_values(
        id=[1, 2],
        o=[InnerUnionOuter(v=Inner(x=7)), InnerUnionOuter(v=Inner(x=8))],
        session=test_session,
    )
    right = dc.read_values(
        id=[1],
        o__v__x=["r"],
        session=test_session,
    )
    merged = left.merge(right, on="id", inner=False).order_by("id")
    assert set(merged.schema) >= {"o", "right_o__v__x"}
    assert merged.to_list("o.v.x", "right_o__v__x") == [
        (7, "r"),
        (8, None),
    ]


def test_file_path_column_attr_access(test_session):
    files = dc.read_values(
        id=[1, 2],
        file=[File(path="a.jpg"), File(path="b.jpg")],
        session=test_session,
    )
    assert files.filter(C.file.path == "b.jpg").select(C.file.path).mutate(
        copied=C.file.path
    ).to_list("file.path", "copied") == [("b.jpg", "b.jpg")]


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


def test_double_underscore_column_alongside_nested_model_mutate_keeps_both(
    test_session,
):
    with_flat_col = dc.read_values(
        id=[1, 2],
        o=[InnerUnionOuter(v=Inner(x=5)), InnerUnionOuter(v=Inner(x=6))],
        o__v=[50, 60],
        output={"id": int, "o": InnerUnionOuter, "o__v": int},
        session=test_session,
    )
    assert with_flat_col.mutate(sub=C("o.v")).order_by("id").to_list(
        "sub.x", "o__v"
    ) == [
        (5, 50),
        (6, 60),
    ]


def test_merge_outer_nested_optional_with_double_underscore_sibling(test_session):
    """Outer merge rejects collision between ``p.q`` and widened ``p__q`` tag."""
    base_left = dc.read_values(id=[1, 2], v=[10, 20], session=test_session)

    class _NestedOpt(DataModel):
        q: Inner | None = None

    nested_right = dc.read_values(
        id=[1],
        p=[_NestedOpt(q=Inner(x=3))],
        p__q=[Other(y=4)],
        session=test_session,
    )
    with pytest.raises(DataChainColumnError) as exc_info:
        base_left.merge(nested_right, on="id", inner=False)
    msg = str(exc_info.value)
    assert "p.q" in msg and "p__q" in msg
    assert "_type_tag" not in msg


def test_subtract_optional_required_nested_key(test_session):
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
    right = dc.read_values(
        id=[1, 2],
        k=[
            NullableInnerOuter(inner=None),
            NullableInnerOuter(inner=Inner(x=2)),
        ],
        k__inner=[10, 20],
        output={"id": int, "k": NullableInnerOuter | None, "k__inner": int},
        session=test_session,
    )
    assert left.subtract(right, on="k").to_values("id") == [1]


def test_diff_required_nested_key_with_double_underscore_sibling(test_session):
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
    right = dc.read_values(
        id=[1, 3],
        k=[
            RequiredInnerOuter(inner=Inner(x=1)),
            RequiredInnerOuter(inner=Inner(x=3)),
        ],
        k__inner=[10, 30],
        output={"id": int, "k": RequiredInnerOuter | None, "k__inner": int},
        session=test_session,
    )
    assert left.diff(right, on="k", same=True, status_col="diff").order_by(
        "diff", "k.inner.x"
    ).to_list("diff", "k.inner.x") == [
        ("A", 2),
        ("D", 3),
        ("S", 1),
    ]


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


def test_top_level_double_underscore_colliding_with_nested_leaf_names_both(
    test_session,
):
    with pytest.raises(DataChainColumnError) as exc_info:
        dc.read_values(o=[Inner(x=1)], o__x=[5], session=test_session)
    msg = str(exc_info.value)
    assert "o.x" in msg and "o__x" in msg


def test_merge_rname_and_diff_status_col_reject_dots(test_session):
    left = dc.read_values(id=[1], val=[10], session=test_session)
    right = dc.read_values(id=[1], val=[20], session=test_session)
    with pytest.raises(DataChainColumnError) as exc:
        left.merge(right, on="id", rname="r.")
    assert "r." in str(exc.value)
    with pytest.raises(DataChainColumnError) as exc:
        left.diff(right, on="id", status_col="a.b")
    assert "a.b" in str(exc.value)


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


@pytest.mark.parametrize(
    "extra",
    [{}, {"o": [Inner(x=1)]}],
    ids=["without_model", "with_model"],
)
def test_mutate_rejects_creating_new_double_underscore_column(test_session, extra):
    chain = dc.read_values(id=[1], session=test_session, **extra)
    with pytest.raises(
        ValueError, match="Creating new nested columns directly is not allowed: o__v"
    ):
        chain.mutate(o__v=1)


def test_ordinary_type_tag_suffix_allowed(test_session):
    chain = dc.read_values(id=[1], kind_type_tag=["ok"], session=test_session)
    assert chain.to_values("kind_type_tag") == ["ok"]


def test_mutate_colliding_model_and_double_underscore_raises(test_session):
    chain = dc.read_values(
        id=[1, 2],
        a__x=[10, 20],
        src=[Inner(x=1), Inner(x=2)],
        session=test_session,
    )
    with pytest.raises(DataChainColumnError) as exc:
        chain.mutate(a=C("src"))
    msg = str(exc.value)
    assert "a.x" in msg and "a__x" in msg


@pytest.mark.parametrize(
    "op",
    [
        lambda c: c.map(lambda id: 5, output={"o__x": int}),
        lambda c: c.gen(lambda id, o: [(o, 5)], output={"o": Inner, "o__x": int}),
        lambda c: c.agg(
            lambda id, o: [(o[0], 5)],
            output={"o": Inner, "o__x": int},
            partition_by="id",
        ),
        lambda c: c.group_by(o__x=func.count(), partition_by="o"),
    ],
    ids=["map", "gen", "agg", "group_by"],
)
def test_signal_creation_ops_reject_colliding_double_underscore(test_session, op):
    chain = dc.read_values(id=[1, 2], o=[Inner(x=7), Inner(x=9)], session=test_session)
    with pytest.raises(DataChainColumnError) as exc:
        op(chain)
    msg = str(exc.value)
    assert "o.x" in msg and "o__x" in msg


@pytest.mark.parametrize(
    "op",
    [
        lambda s: dc.read_values(id=[1], session=s).gen(
            lambda id: [(10,)], output={"sys__id": int}
        ),
        lambda s: dc.read_values(id=[1], session=s).agg(
            lambda id: [(10,)], output={"sys__id": int}, partition_by="id"
        ),
        lambda s: dc.read_records([{"sys__id": 1}], schema={"sys__id": int}, session=s),
    ],
    ids=["gen", "agg", "read_records"],
)
def test_sys_column_collision_rejected(test_session, op):
    with pytest.raises(DataChainColumnError) as exc:
        op(test_session)
    msg = str(exc.value)
    assert "sys.id" in msg and "sys__id" in msg


def test_map_coexists_with_non_colliding_double_underscore_sibling(test_session):
    with_double_underscore = dc.read_values(
        id=[1], o__v=[10], session=test_session
    ).map(o=lambda id: Inner(x=id), output={"o": Inner})
    assert with_double_underscore.to_list("id", "o", "o__v") == [(1, Inner(x=1), 10)]

    with_model = dc.read_values(id=[1], o=[Inner(x=1)], session=test_session).map(
        o__v=lambda id: 10, output={"o__v": int}
    )
    assert with_model.to_list("id", "o", "o__v") == [(1, Inner(x=1), 10)]


def test_diff_optional_and_required_nested_model_keys(test_session):
    left = dc.read_values(
        id=[1, 2],
        k=[RequiredInnerOuter(inner=Inner(x=1)), RequiredInnerOuter(inner=Inner(x=2))],
        output={"id": int, "k": RequiredInnerOuter},
        session=test_session,
    )
    right = dc.read_values(
        id=[1, 3],
        k=[NullableInnerOuter(inner=Inner(x=1)), NullableInnerOuter(inner=None)],
        output={"id": int, "k": NullableInnerOuter},
        session=test_session,
    )
    rows = left.diff(right, on="k", same=True, status_col="diff").to_list(
        "diff", "k.inner.x"
    )
    assert sorted(rows, key=lambda r: (r[0], r[1] is None, r[1] or 0)) == [
        ("A", 2),
        ("D", None),
        ("S", 1),
    ]


@pytest.mark.parametrize(
    "op",
    [
        lambda s: dc.read_values(id=[1], session=s).gen(
            lambda id: [(Sys(id=1, rand=1),)], output={"sys": Sys}
        ),
        lambda s: dc.read_values(id=[1], session=s).agg(
            lambda id: [(Sys(id=1, rand=1),)], output={"sys": Sys}, partition_by="id"
        ),
    ],
    ids=["gen", "agg"],
)
def test_user_schema_rejects_reserved_sys_signal(test_session, op):
    with pytest.raises(DataChainColumnError) as exc:
        op(test_session)
    assert "sys" in str(exc.value)


def test_diff_rejects_nested_multiarm_union_key(test_session):
    left = dc.read_values(
        id=[1],
        k=[ValueUnionOuter(v=1)],
        output={"id": int, "k": ValueUnionOuter},
        session=test_session,
    )
    right = dc.read_values(
        id=[1],
        k=[ValueUnionOuter(v=1)],
        output={"id": int, "k": ValueUnionOuter},
        session=test_session,
    )
    with pytest.raises(DataChainColumnError) as exc:
        left.diff(right, on="k")
    assert "k" in str(exc.value)


def test_diff_preserves_deleted_key_model_when_left_is_optional_and_right_is_required(
    test_session,
):
    left = dc.read_values(
        id=[1, 2],
        k=[Inner(x=1), Inner(x=3)],
        output={"id": int, "k": Inner | None},
        session=test_session,
    )
    right = dc.read_values(
        id=[1, 2],
        k=[Inner(x=1), Inner(x=2)],
        output={"id": int, "k": Inner},
        session=test_session,
    )
    assert left.diff(right, on="k", same=True, status_col="diff").order_by(
        "diff"
    ).to_list("diff", "k") == [
        ("A", Inner(x=3)),
        ("D", Inner(x=2)),
        ("S", Inner(x=1)),
    ]


def test_nested_leaf_coexists_with_double_underscore_model_across_ops(test_session):
    chain = dc.read_values(
        k=[Inner(x=1)],
        k__x=[Inner(x=30)],
        session=test_session,
    )
    assert chain.to_values("k.x") == [1]
    assert chain.merge(chain, on="k.x", inner=True).to_values("k.x") == [1]
    assert chain.subtract(chain, on="k.x").count() == 0
    assert chain.group_by(n=func.count(), partition_by="k.x").to_list("k.x", "n") == [
        (1, 1)
    ]
    assert chain.diff(chain, on="k.x", same=True, status_col="diff").to_list(
        "diff", "k", "k__x"
    ) == [("S", Inner(x=1), Inner(x=30))]


def test_diff_preserves_deleted_nested_key_under_optional_ancestor(test_session):
    left = dc.read_values(
        id=[1, 2],
        k=[NullableInnerOuter(inner=Inner(x=1)), NullableInnerOuter(inner=Inner(x=3))],
        output={"id": int, "k": NullableInnerOuter | None},
        session=test_session,
    )
    right = dc.read_values(
        id=[1, 2],
        k=[RequiredInnerOuter(inner=Inner(x=1)), RequiredInnerOuter(inner=Inner(x=2))],
        output={"id": int, "k": RequiredInnerOuter},
        session=test_session,
    )
    diff = left.diff(right, on="k.inner", same=True, status_col="diff").order_by("diff")
    expected = [
        ("A", NullableInnerOuter(inner=Inner(x=3))),
        ("D", NullableInnerOuter(inner=Inner(x=2))),
        ("S", NullableInnerOuter(inner=Inner(x=1))),
    ]
    assert diff.to_list("diff", "k") == expected
    assert [r["k__inner__x"] for r in diff.to_records()] == [3, 2, 1]
    diff.save("diff_deleted_nested_opt_key")
    reloaded = dc.read_dataset("diff_deleted_nested_opt_key", session=test_session)
    assert reloaded.order_by("diff").to_list("diff", "k") == expected


def test_diff_compare_model_detects_double_underscore_field_with_nested_sibling(
    test_session,
):
    class _Mid(DataModel):
        x: Inner

    class _Outer(DataModel):
        z__x: int
        z: _Mid

    left = dc.read_values(
        id=[1],
        o=[_Outer(z__x=1, z=_Mid(x=Inner(x=10)))],
        session=test_session,
    )
    right = dc.read_values(
        id=[1],
        o=[_Outer(z__x=2, z=_Mid(x=Inner(x=10)))],
        session=test_session,
    )
    assert left.diff(right, on="id", compare="o", same=True, status_col="diff").to_list(
        "diff", "id"
    ) == [("M", 1)]


def test_group_by_partition_label_collisions(test_session):
    chain = dc.read_values(x=[1, 2], z=["a", "bb"], session=test_session)
    with pytest.raises(DataChainColumnError, match="k"):
        chain.group_by(
            n=func.count(),
            partition_by=[
                func.string.length("z").label("k"),
                func.cast("x", int).label("k"),
            ],
        )

    grouped = chain.group_by(
        n=func.count(),
        partition_by=[func.string.length("z").label("gr_0"), C("x") + 10],
    )
    assert set(grouped.schema) == {"gr_0", "gr_1", "n"}
    assert grouped.order_by("gr_0").to_list("gr_0", "gr_1", "n") == [
        (1, 11, 1),
        (2, 12, 1),
    ]


def test_diff_status_col_rejects_case_insensitive_collision(test_session):
    c1 = dc.read_values(a=[1, 2], v=[10, 20], session=test_session)
    c2 = dc.read_values(a=[1, 2], v=[10, 99], session=test_session)
    with pytest.raises(DataChainColumnError):
        c1.diff(c2, on="a", status_col="A", same=True)


@pytest.mark.parametrize("op", ["unnest", "group_runs"])
def test_reserved_custom_types_rejected_in_unnest_and_group_runs(test_session, op):
    if op == "unnest":
        chain = dc.read_values(items=[[1, 2]], session=test_session)
        with pytest.raises(DataChainColumnError):
            chain.unnest("items", output="_custom_types")
    else:
        chain = dc.read_values(i=[1, 2], session=test_session)
        with pytest.raises(DataChainColumnError):
            chain.group_runs(C("i") > 0, time="i", _custom_types=func.count())


def test_mutate_count_star_not_shadowed_by_star_signal(test_session):
    chain = dc.read_values(
        **{"*": [7, None]},
        output={"*": int | None},
        session=test_session,
    )
    out = chain.mutate(n=func.count().over(func.window()))
    assert out.to_values("n") == [2, 2]


def test_reserved_signal_names_and_merge_group_by_collisions(test_session):
    with pytest.raises(DataChainColumnError, match="_custom_types"):
        dc.read_values(_custom_types=[1], session=test_session)
    with pytest.raises(DataChainColumnError, match="_custom_types"):
        dc.read_records(
            [{"_custom_types": 1}], schema={"_custom_types": int}, session=test_session
        )
    with pytest.raises(DataChainColumnError, match="sys"):
        dc.read_records([{"sys": 1}], schema={"sys": int}, session=test_session)

    base = dc.read_values(id=[1], x=[10], ys=[2], session=test_session)
    with pytest.raises(DataChainColumnError, match="sys"):
        base.group_by(sys__id=func.count())
    with pytest.raises(DataChainColumnError, match="_custom_types"):
        base.group_by(_custom_types=func.count())
    with pytest.raises(DataChainColumnError, match="conflicts with aggregation"):
        base.group_by(x=func.count(), partition_by="x")

    right = dc.read_values(id=[1], ys=[3], session=test_session)
    with pytest.raises(DataChainColumnError, match="sys"):
        base.merge(right, on="id", rname="s")
    with pytest.raises(DataChainColumnError, match="sys"):
        base.merge(right, on="id", rname="sys__")


def test_subtract_optional_model_scalar_key_matches_nulls(test_session):
    class _Meta(DataModel):
        id: int | None = None

    left = dc.read_records(
        [{"meta": _Meta(id=1), "v": "a"}, {"meta": None, "v": "b"}],
        schema={"meta": _Meta | None, "v": str},
        session=test_session,
    )
    right_top = dc.read_records(
        [{"id": 1}, {"id": None}],
        schema={"id": int | None},
        session=test_session,
    )
    assert left.subtract(right_top, on="meta.id", right_on="id").to_list("v") == []

    right_nested = dc.read_records(
        [{"meta": _Meta(id=1)}, {"meta": _Meta(id=None)}],
        schema={"meta": _Meta | None},
        session=test_session,
    )
    assert left.subtract(right_nested, on="meta.id").to_list("v") == []


def test_merge_auto_suffixes_right_name_on_case_and_flattened_collisions(test_session):
    left_ci = dc.read_values(k=[1], a=[10], RIGHT_a=[20], session=test_session)
    right_ci = dc.read_values(k=[1], a=[30], session=test_session)
    merged_ci = left_ci.merge(right_ci, on="k")
    assert merged_ci.to_list("k", "a", "RIGHT_a", "right_a_1") == [(1, 10, 20, 30)]

    class _Box(DataModel):
        x: int

    left_flat = dc.read_values(
        k=[1], a=[_Box(x=10)], right_a__x=[20], session=test_session
    )
    right_flat = dc.read_values(k=[1], a=[_Box(x=30)], session=test_session)
    merged_flat = left_flat.merge(right_flat, on="k")
    assert merged_flat.to_list("k", "a.x", "right_a__x", "right_a_1.x") == [
        (1, 10, 20, 30)
    ]


def test_group_by_auto_generated_name_skips_case_insensitive_collision(test_session):
    chain = dc.read_values(x=[1, 1, 2], session=test_session)
    grouped = chain.group_by(partition_by=C("x") + 1, GR_0=func.count())
    assert sorted(grouped.to_list("gr_1", "GR_0")) == [(2, 2), (3, 1)]


def test_mutate_rejects_modifying_or_renaming_sys_columns(test_session):
    chain = dc.read_values(a=[1, 2], session=test_session)
    with pytest.raises(DataChainColumnError, match="sys"):
        chain.mutate(sys__id=10)
    with pytest.raises(DataChainColumnError, match="sys"):
        chain.mutate(my_sys=C("sys"))


def test_subtract_honors_explicit_sys_id_in_composite_key(test_session):
    left = dc.read_values(x=[1, 1, 1], session=test_session)
    right = dc.read_values(x=[1], session=test_session)
    assert left.subtract(right, on=["sys.id", "x"]).to_values("x") == [1, 1]


def test_subtract_asymmetric_optional_nested_model_matches_absent_rows(test_session):
    class _Leaf(DataModel):
        x: int

    class _ReqWrap(DataModel):
        b: _Leaf

    class _OptWrap(DataModel):
        b: _Leaf | None = None

    left_req = dc.read_values(
        id=[1, 2],
        a=[_ReqWrap(b=_Leaf(x=10)), None],
        output={"id": int, "a": _ReqWrap | None},
        session=test_session,
    )
    right_flat = dc.read_values(
        b=[_Leaf(x=10), None],
        output={"b": _Leaf | None},
        session=test_session,
    )
    assert left_req.subtract(right_flat, on="a.b", right_on="b").to_list() == []

    left_opt = dc.read_values(
        id=[1, 2, 3],
        a=[_OptWrap(b=_Leaf(x=10)), _OptWrap(b=None), None],
        output={"id": int, "a": _OptWrap | None},
        session=test_session,
    )
    assert left_opt.subtract(left_req, on="a.b").to_list() == []


def test_diff_deleted_optional_model_requires_all_fields_and_preserves_nested_absence(
    test_session,
):
    class _Pair(DataModel):
        a: int
        b: int

    class _OptSideA(DataModel):
        a: int

    class _OptSideB(DataModel):
        b: int

    left_pair = dc.read_values(
        x=[_Pair(a=1, b=2)],
        output={"x": _Pair | None},
        session=test_session,
    )
    right_split = dc.read_values(
        f=[_OptSideA(a=3)],
        g=[None],
        output={"f": _OptSideA | None, "g": _OptSideB | None},
        session=test_session,
    )
    split_diff = left_pair.diff(
        right_split,
        on=["x.a", "x.b"],
        right_on=["f.a", "g.b"],
        deleted=True,
        status_col="st",
    )
    assert split_diff.order_by("st").mutate(is_none=func.isnone("x")).to_list(
        "st", "x", "is_none"
    ) == [
        ("A", _Pair(a=1, b=2), False),
        ("D", None, True),
    ]

    right_nullable = dc.read_values(
        a=[9],
        b=[None],
        output={"a": int, "b": int | None},
        session=test_session,
    )
    nullable_diff = left_pair.diff(
        right_nullable,
        on=["x.a", "x.b"],
        right_on=["a", "b"],
        deleted=True,
        status_col="st",
    )
    assert nullable_diff.order_by("st").mutate(is_none=func.isnone("x")).to_list(
        "st", "x", "is_none"
    ) == [
        ("A", _Pair(a=1, b=2), False),
        ("D", None, True),
    ]

    class _OuterWithOther(DataModel):
        inner: Inner | None = None
        other: int

    left_nested = dc.read_values(
        k=[1],
        o=[_OuterWithOther(inner=Inner(x=10), other=100)],
        output={"k": int, "o": _OuterWithOther | None},
        session=test_session,
    )
    right_nested = dc.read_values(
        k=[1, 2],
        o=[
            _OuterWithOther(inner=Inner(x=10), other=100),
            _OuterWithOther(inner=Inner(x=20), other=200),
        ],
        output={"k": int, "o": _OuterWithOther | None},
        session=test_session,
    )
    nested_diff = left_nested.diff(
        right_nested, on="o.inner", same=True, deleted=True, status_col="st"
    )
    assert nested_diff.order_by("st").mutate(inner_none=func.isnone("o.inner")).to_list(
        "st", "o", "o.inner", "inner_none"
    ) == [
        ("D", None, None, True),
        ("S", _OuterWithOther(inner=Inner(x=10), other=100), Inner(x=10), False),
    ]
    assert nested_diff.group_by(n=func.count("o.inner")).to_values("n") == [1]

    mutated = nested_diff.mutate(o__inner__x=999)
    mutated.save("diff_deleted_nested_mutate_check")
    reloaded = dc.read_dataset("diff_deleted_nested_mutate_check", session=test_session)
    assert reloaded.order_by("st").to_list("st", "o", "o.inner", "o.inner.x") == [
        ("D", None, None, None),
        ("S", _OuterWithOther(inner=Inner(x=999), other=100), Inner(x=999), 999),
    ]


def test_merge_allows_rname_prefix_starting_with_sys_when_result_columns_valid(
    test_session,
):
    left = dc.read_values(k=[1], x=[10], session=test_session)
    right = dc.read_values(k=[1], x=[20], session=test_session)
    merged = left.merge(right, on="k", rname="sys")
    assert merged.to_list("k", "x", "sysx") == [(1, 10, 20)]


def test_diff_preserves_deleted_optional_parent_with_absent_child_and_mixed_keys(
    test_session,
):
    class _Child(DataModel):
        y: int

    class _Outer(DataModel):
        child: _Child | None = None

    for right_type in (_Outer | None, _Outer):
        left = dc.read_values(
            k=[_Outer(child=_Child(y=1))],
            output={"k": _Outer | None},
            session=test_session,
        )
        right = dc.read_values(
            k=[_Outer(child=_Child(y=1)), _Outer(child=None)],
            output={"k": right_type},
            session=test_session,
        )
        assert left.diff(right, on="k", deleted=True, status_col="st").to_list(
            "st", "k"
        ) == [("D", _Outer(child=None))]

    class _Q1(DataModel):
        a: int

    class _Q2(DataModel):
        b: int

    left_comp = dc.read_values(
        k=[Inner(x=1)],
        q=[_Q1(a=1)],
        output={"k": Inner | None, "q": _Q1},
        session=test_session,
    )
    right_comp = dc.read_values(
        k=[Inner(x=1), Inner(x=2)],
        q=[_Q2(b=1), _Q2(b=2)],
        output={"k": Inner | None, "q": _Q2},
        session=test_session,
    )
    assert left_comp.diff(
        right_comp, on=["k", "q"], deleted=True, status_col="st"
    ).to_list("st", "k", "q") == [("D", Inner(x=2), _Q1(a=2))]
