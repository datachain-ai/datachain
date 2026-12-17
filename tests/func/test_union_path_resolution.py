"""User-scenario tests for union path resolution, hidden fields, and grouping."""

import pytest
from pydantic import Field

import datachain as dc
from datachain import C, DataModel, func
from datachain.lib.dc import DatasetMergeError
from datachain.lib.file import File
from datachain.lib.signal_schema import SignalRemoveError, SignalResolvingError
from datachain.lib.utils import DataChainColumnError, DataChainError


class _Foo(DataModel):
    a: int = 0
    b: str = ""


class _Bar(DataModel):
    x: float = 0.0


class _Cat(DataModel):
    name: str = ""


class _Dog(DataModel):
    name: str = ""


class _PetHolder(DataModel):
    pet: _Cat | _Dog


def test_ambiguous_union_field_names_arms(test_session):
    chain = dc.read_values(
        pet=[_Cat(name="tom")], output={"pet": _Cat | _Dog}, session=test_session
    )
    msg = r"ambiguous.*_Cat.*_Dog"
    with pytest.raises(SignalResolvingError, match=msg):
        chain.filter(C("pet.name") == "tom")
    with pytest.raises(SignalResolvingError, match=msg):
        chain.column("pet.name")
    with pytest.raises(ValueError, match="not found"):
        chain.column("ambiguous_missing")


def test_dotted_name_reads_a_model_field_and_double_underscore_writes_it(
    test_session,
):
    chain = dc.read_values(m=[_Foo(a=1)], session=test_session)
    assert chain.to_values("m.a") == [1]
    assert chain.select("m.a").to_values("m.a") == [1]
    assert chain.select_except("m.a").to_values("m.b") == [""]
    assert chain.filter(C("m__a") == 1).count() == 1
    assert chain.mutate(m__a=2).to_values("m.a") == [2]


@pytest.mark.parametrize(
    ("op", "msg"),
    [
        (lambda c, _: c.select("m__a"), r"not found"),
        (lambda c, _: c.to_values("m__a"), r"not found"),
        (lambda c, _: c.select_except("m__a"), r"does not exist|not found"),
        (lambda c, _: c.merge(c, on="m__a"), "Could not resolve"),
        (lambda c, _: c.merge(c, on="m.a", right_on="m__a"), "Could not resolve"),
        (lambda c, _: c.group_by(total=func.sum("m__a")), r"not found"),
        (lambda c, _: c.order_by("m__a"), r"not found"),
        (
            lambda c, _: c.group_by(n=func.count(), partition_by="m__a"),
            r"not found",
        ),
        (
            lambda c, _: c.agg(
                lambda m: [(1,)], output={"n": int}, partition_by="m__a"
            ),
            r"not found",
        ),
        (lambda c, _: c.distinct("m__a"), r"not found"),
        (lambda c, _: c.subtract(c, on="m__a"), r"not found"),
        (lambda c, _: c.diff(c, on="m__a"), r"not found"),
        (
            lambda c, tmp_path: c.to_storage(tmp_path / "out", signal="m__a"),
            r"not found",
        ),
        (
            lambda c, _: c.mutate(
                rn=func.row_number().over(
                    func.window(partition_by="m__a", order_by="m.a")
                )
            ),
            r"not found",
        ),
        (
            lambda c, _: c.mutate(
                rn=func.row_number().over(
                    func.window(partition_by="m.a", order_by="m__a")
                )
            ),
            r"not found",
        ),
        (lambda c, _: c.mutate(flag=func.isnone("m__a")), r"not found"),
    ],
    ids=[
        "select",
        "to_values",
        "select_except",
        "merge_on",
        "merge_right_on",
        "func_sum",
        "order_by",
        "group_by_partition",
        "agg_partition",
        "distinct",
        "subtract",
        "diff",
        "to_storage",
        "window_partition",
        "window_order_by",
        "func_isnone",
    ],
)
def test_double_underscore_rejected_in_read_apis(test_session, tmp_path, op, msg):
    chain = dc.read_values(m=[_Foo(a=1)], session=test_session)
    with pytest.raises(DataChainError, match=msg):
        op(chain, tmp_path)


def test_column_rejects_double_underscore_nested_name(test_session):
    chain = dc.read_values(m=[_Foo(a=1)], session=test_session)
    with pytest.raises(ValueError, match="not found"):
        chain.column("m__a")


@pytest.mark.parametrize(
    "op",
    [
        lambda c: c.select("v__a"),
        lambda c: c.group_by(n=func.count(), partition_by="v__a"),
        lambda c: c.distinct("v__a"),
    ],
    ids=["select", "group_by", "distinct"],
)
def test_union_arm_double_underscore_rejected_in_select_and_group_by(test_session, op):
    chain = dc.read_values(
        id=[1, 2],
        v=[_Foo(a=1), _Bar(x=2.0)],
        output={"id": int, "v": _Foo | _Bar},
        session=test_session,
    )
    with pytest.raises(DataChainError, match="not found"):
        op(chain)


def test_isnone_nested_union_short_path(test_session):
    chain = dc.read_values(
        id=[1, 2],
        holder=[_PetHolder(pet=_Cat(name="tom")), _Foo(a=1)],
        output={"id": int, "holder": _PetHolder | _Foo},
        session=test_session,
    )
    missing = chain.mutate(missing=func.isnone("holder.pet"))
    assert missing.order_by("id").to_values("missing") == [False, True]
    with pytest.raises(DataChainColumnError, match="multi-arm Union"):
        chain.filter(C("holder.pet") == 1)
    with pytest.raises(DataChainColumnError, match=r"Error for column holder\.pet"):
        chain.column("holder.pet")

    class _OptPetHolder(DataModel):
        pet: _Cat | _Dog | None = None

    opt = dc.read_values(
        id=[1, 2, 3, 4],
        holder=[
            _OptPetHolder(pet=_Cat(name="tom")),
            _OptPetHolder(pet=None),
            _Foo(a=1),
            None,
        ],
        output={"id": int, "holder": _OptPetHolder | _Foo | None},
        session=test_session,
    )
    assert opt.mutate(missing=func.isnone("holder.pet")).order_by("id").to_values(
        "missing"
    ) == [False, True, True, True]
    assert opt.filter(func.isnone("holder.pet")).order_by("id").to_values("id") == [
        2,
        3,
        4,
    ]


def test_count_nested_union_short_path(test_session):
    chain = dc.read_values(
        id=[1, 2],
        holder=[_PetHolder(pet=_Cat(name="tom")), _Foo(a=1)],
        output={"id": int, "holder": _PetHolder | _Foo},
        session=test_session,
    )
    assert chain.group_by(n=func.count("holder.pet")).to_values("n") == [1]
    assert chain.filter(C("id") < 0).group_by(n=func.count("holder.pet")).to_values(
        "n"
    ) == [0]

    class _OptPetHolder(DataModel):
        pet: _Cat | _Dog | None = None

    opt = dc.read_values(
        id=[1, 2, 3, 4],
        holder=[
            _OptPetHolder(pet=_Cat(name="tom")),
            _OptPetHolder(pet=None),
            _Foo(a=1),
            None,
        ],
        output={"id": int, "holder": _OptPetHolder | _Foo | None},
        session=test_session,
    )
    assert opt.group_by(n=func.count("holder.pet")).to_values("n") == [1]


@pytest.fixture
def trailing_underscore_union_chain(test_session):
    return dc.read_values(
        id=[1, 2],
        file=[_Foo(a=1, b="f"), _Foo(a=2, b="f2")],
        file_=[_Foo(a=1, b="x"), _Bar(x=2.5)],
        output={"id": int, "file": _Foo, "file_": _Foo | _Bar},
        session=test_session,
    )


def test_union_signal_with_trailing_underscore_ops(trailing_underscore_union_chain):
    chain = trailing_underscore_union_chain
    assert dict(chain.select("file").schema) == {"file": _Foo}
    assert chain.group_by(n=func.count(), partition_by="file").order_by(
        "file.a"
    ).to_list("file.a", "n") == [(1, 1), (2, 1)]
    assert chain.mutate(f=C("file")).order_by("id").to_values("f") == [
        _Foo(a=1, b="f"),
        _Foo(a=2, b="f2"),
    ]


def test_union_signal_with_trailing_underscore_read_records(
    test_session, trailing_underscore_union_chain
):
    roundtrip = dc.read_records(
        trailing_underscore_union_chain.select("id", "file_")
        .order_by("id")
        .to_records(),
        schema={"id": int, "file_": _Foo | _Bar},
        session=test_session,
    )
    assert roundtrip.order_by("id").to_values("file_") == [
        _Foo(a=1, b="x"),
        _Bar(x=2.5),
    ]


def test_union_signal_with_trailing_underscore_filter(
    trailing_underscore_union_chain,
):
    assert trailing_underscore_union_chain.filter(C("file_.a") == 1).to_values(
        "id"
    ) == [1]


def test_merge_plain_model_right_key_rejected(test_session):
    left = dc.read_values(id=[1, 2], k=[1, 2], session=test_session)
    right = dc.read_values(id=[1], k=[_Foo(a=1)], session=test_session)
    with pytest.raises(DatasetMergeError, match="Cannot merge on"):
        left.merge(right, on="k")


@pytest.mark.parametrize("bad", ["file._a", "my.x"])
def test_nonexistent_dotted_paths_rejected(test_session, bad):
    trail = dc.read_values(
        id=[1],
        file=[_Foo(a=1, b="f")],
        file_=[_Foo(a=2, b="x")],
        my__x=[10],
        session=test_session,
    )
    with pytest.raises(ValueError, match="not found"):
        trail.column(bad)
    with pytest.raises(DatasetMergeError, match="Could not resolve"):
        trail.merge(trail, on=bad)


def test_group_by_optional_model_root_keeps_three_groups(test_session):
    class _Inner(DataModel):
        x: int = 0

    class _Outer(DataModel):
        inner: _Inner | None = None
        y: int = 0

    chain = dc.read_values(
        id=[1, 2, 3],
        o=[_Outer(inner=_Inner(x=1), y=10), _Outer(inner=None, y=20), None],
        output={"id": int, "o": _Outer | None},
        session=test_session,
    )
    grouped_root = chain.group_by(cnt=func.count(), partition_by="o")
    assert sorted(grouped_root.to_list("o", "cnt"), key=repr) == sorted(
        [
            (None, 1),
            (_Outer(inner=None, y=20), 1),
            (_Outer(inner=_Inner(x=1), y=10), 1),
        ],
        key=repr,
    )


@pytest.mark.parametrize("key", ["o.inner", "o.inner.x"])
def test_group_by_nested_optional_model_groups(test_session, key):
    class _Inner(DataModel):
        x: int = 0

    class _Outer(DataModel):
        inner: _Inner | None = None
        y: int = 0

    chain = dc.read_values(
        id=[1, 2, 3],
        o=[_Outer(inner=_Inner(x=1), y=10), _Outer(inner=None, y=20), None],
        output={"id": int, "o": _Outer | None},
        session=test_session,
    )
    grouped = chain.group_by(cnt=func.count(), partition_by=key)
    assert set(grouped.to_list("o.inner.x", "cnt")) == {(None, 2), (1, 1)}


def test_group_by_union_arm_field_keeps_other_arms_separate(test_session):
    grouped = dc.read_values(
        id=[1, 2, 3],
        v=[_Foo(a=1), _Bar(x=2.0), _Bar(x=3.0)],
        output={"id": int, "v": _Foo | _Bar},
        session=test_session,
    ).group_by(n=func.count(), partition_by=C("v.a"))
    assert sorted(grouped.to_list("v", "n"), key=repr) == sorted(
        [(_Foo(a=1), 1), (_Bar(x=2.0), 1), (_Bar(x=3.0), 1)], key=repr
    )


def test_order_by_optional_model_root(test_session):
    chain = dc.read_values(
        id=[1, 2],
        m=[_Foo(a=2), None],
        output={"id": int, "m": _Foo | None},
        session=test_session,
    )
    rows = chain.order_by("m").to_list("id", "m")
    assert rows == [(1, _Foo(a=2)), (2, None)]


@pytest.mark.parametrize("part", ["v.a", C("v.a")], ids=["str", "col"])
def test_window_partition_over_union_column_ref(test_session, part):
    union_chain = dc.read_values(
        id=[1, 2, 3],
        v=[_Foo(a=5), _Bar(x=1.0), _Bar(x=2.0)],
        output={"id": int, "v": _Foo | _Bar},
        session=test_session,
    )
    w = func.window(partition_by=part, order_by="id")
    assert (
        union_chain.mutate(rn=func.row_number().over(w)).order_by("id").to_values("rn")
    ) == [1, 1, 2]


def test_union_shorthand_mixed_scalar_and_model_rejected(test_session):
    class _ScalarA(DataModel):
        v: int = 0

    class _ModelA(DataModel):
        v: _Bar = Field(default_factory=_Bar)

    mixed_kind = dc.read_values(
        id=[1, 2],
        u=[_ScalarA(v=1), _ModelA(v=_Bar(x=2.0))],
        output={"id": int, "u": _ScalarA | _ModelA},
        session=test_session,
    )
    with pytest.raises(SignalResolvingError, match="ambiguous"):
        mixed_kind.column("u.v")


@pytest.mark.parametrize("inner", [False, True], ids=["outer", "inner"])
def test_merge_hides_nested_hidden_fields_in_pandas(test_session, inner):
    class _WithHiddenOpt(DataModel):
        _hidden_fields = ["priv"]  # noqa: RUF012
        visible: int = 1
        priv: _Bar | None = None

    left = dc.read_values(id=[1, 2], session=test_session)
    right = dc.read_values(
        id=[1],
        file=[File(path="a.jpg")],
        rec=[_WithHiddenOpt(visible=1, priv=_Bar(x=2.0))],
        session=test_session,
    )
    merged = left.merge(right, on="id", inner=inner)
    cols = set(merged.to_pandas(flatten=True, include_hidden=False).columns)
    expected = {"id", "right_id", "file.path", "file.size", "rec.visible"}
    assert cols == expected


@pytest.mark.parametrize(
    "op",
    [
        lambda c: c.select("u._type_tag"),
        lambda c: c.select("u___type_tag"),
        lambda c: c.select(C("u._type_tag")),
        lambda c: c.select(leaked=C("u._type_tag").label("foo")),
        lambda c: c.select(leaked=func.cast(C("u._type_tag"), str)),
        lambda c: c.select_except("u._type_tag"),
    ],
    ids=[
        "select_dot",
        "select_dunder",
        "select_col",
        "select_label",
        "select_cast",
        "select_except",
    ],
)
def test_type_tag_columns_rejected_in_select(test_session, op):
    class _ScalarA(DataModel):
        v: int = 0

    class _ModelA(DataModel):
        v: _Bar = Field(default_factory=_Bar)

    mixed_kind = dc.read_values(
        id=[1, 2],
        u=[_ScalarA(v=1), _ModelA(v=_Bar(x=2.0))],
        output={"id": int, "u": _ScalarA | _ModelA},
        session=test_session,
    )
    with pytest.raises(DataChainError, match=r"_type_tag|type tag"):
        op(mixed_kind)


def test_group_by_nested_union_under_optional_model(test_session):
    class _Outer(DataModel):
        v: int | str | None = None

    chain = dc.read_values(
        id=[1, 2, 3, 4],
        o=[_Outer(v=10), _Outer(v="hi"), _Outer(v=None), None],
        output={"id": int, "o": _Outer | None},
        session=test_session,
    )
    grouped = chain.group_by(cnt=func.count(), partition_by="o.v")
    assert sorted(
        grouped.to_list("o.v", "cnt"),
        key=lambda r: (r[0] is None, str(r[0])),
    ) == [(10, 1), ("hi", 1), (None, 2)]


def test_group_by_nested_union_under_optional_model_reads_outer(test_session):
    class _Outer(DataModel):
        v: int | str | None = None

    chain = dc.read_values(
        id=[1, 2, 3],
        o=[_Outer(v=10), _Outer(v="hi"), None],
        output={"id": int, "o": _Outer | None},
        session=test_session,
    )
    grouped = chain.group_by(cnt=func.count(), partition_by="o.v")
    assert sorted(grouped.to_list("o", "cnt"), key=repr) == sorted(
        [(_Outer(v=10), 1), (_Outer(v="hi"), 1), (None, 1)], key=repr
    )


def test_agg_partition_by_union_column_ref(test_session):
    chain = dc.read_values(
        id=[1, 2, 3, 4],
        v=[_Foo(a=1), _Foo(a=1), _Bar(x=2.0), _Bar(x=3.0)],
        output={"id": int, "v": _Foo | _Bar},
        session=test_session,
    )
    rows = chain.agg(
        lambda id: [(len(id),)],
        output={"n": int},
        partition_by=C("v.a"),
    ).to_values("n")
    assert sorted(rows) == [2, 2]


def test_window_partition_by_union_column_expr(test_session):
    chain = dc.read_values(
        id=[1, 2, 3],
        v=[_Foo(a=5), _Bar(x=1.0), _Bar(x=2.0)],
        output={"id": int, "v": _Foo | _Bar},
        session=test_session,
    )
    w_expr = func.window(partition_by=C("v.a") + 1, order_by="id")
    assert (
        chain.mutate(rn=func.row_number().over(w_expr)).order_by("id").to_values("rn")
    ) == [1, 1, 2]

    w_root = func.window(partition_by=C("v"), order_by="id")
    with pytest.raises(DataChainColumnError) as exc:
        chain.mutate(rn=func.row_number().over(w_root))
    assert "v" in str(exc.value)


def test_filter_double_underscore_col_ref_on_trailing_underscore_union(test_session):
    trailing = dc.read_values(
        id=[1, 2],
        file_=[_Foo(a=1), _Bar(x=2.0)],
        output={"id": int, "file_": _Foo | _Bar},
        session=test_session,
    )
    assert trailing.filter(C("file___a") == 1).to_values("id") == [1]


def test_filter_double_underscore_col_ref_on_dunder_model_field(test_session):
    class _Rec(DataModel):
        user__id: int = 0

    nested = dc.read_values(
        id=[1, 2],
        v=[_Rec(user__id=10), _Bar(x=2.0)],
        output={"id": int, "v": _Rec | _Bar},
        session=test_session,
    )
    assert nested.filter(C("v__user__id") == 10).to_values("id") == [1]


def test_map_params_resolves_union_arm_shorthand(test_session):
    chain = dc.read_values(
        id=[1, 2],
        u=[_Foo(a=7), 3],
        output={"id": int, "u": _Foo | int},
        session=test_session,
    )
    res = chain.map(
        out=lambda v: -1 if v is None else v,
        params=["u.a"],
        output=int,
    )
    assert res.order_by("id").to_values("out") == [7, -1]


def test_map_params_union_shorthand_does_not_read_double_underscore_sibling(
    test_session,
):
    chain = dc.read_values(
        id=[1, 2],
        u=[_Foo(a=7), 3],
        u__a=[100, 200],
        output={"id": int, "u": _Foo | int, "u__a": int},
        session=test_session,
    )
    from_union = chain.map(
        out=lambda v: -1 if v is None else v,
        params=["u.a"],
        output=int,
    )
    from_sibling = chain.map(
        out=lambda v: v,
        params=["u__a"],
        output=int,
    )
    assert from_union.order_by("id").to_values("out") == [7, -1]
    assert from_sibling.order_by("id").to_values("out") == [100, 200]


def test_double_underscore_column_ref_allowed_in_read_apis(test_session):
    chain = dc.read_values(m=[_Foo(a=2), _Foo(a=1), _Foo(a=1)], session=test_session)
    assert chain.select(C("m__a")).order_by(C("m__a")).to_values("m.a") == [1, 1, 2]
    assert sorted(chain.distinct(C("m__a")).to_values(C("m__a"))) == [1, 2]
    assert sorted(chain.distinct(C("m__a")).to_list(C("m__a"))) == [(1,), (2,)]


def test_window_range_over_nested_model_field(test_session):
    chain = dc.read_values(
        id=[1, 2, 3],
        m=[_Foo(a=1), _Foo(a=2), _Foo(a=5)],
        x=[10, 20, 30],
        session=test_session,
    )
    w = func.window(order_by="m.a", range_=(-1, 0))
    assert chain.mutate(s=func.sum("x").over(w)).order_by("id").to_values("s") == [
        10,
        30,
        30,
    ]


def test_group_runs_with_isnone_and_count_on_optional_model(test_session):
    chain = dc.read_values(
        id=[1, 2, 3, 4],
        o=[None, None, _Foo(a=1), None],
        output={"id": int, "o": _Foo | None},
        session=test_session,
    )
    missing_runs = chain.group_runs(func.isnone("o"), time="id").order_by("start")
    assert missing_runs.to_list("start", "end", "count") == [(1, 2, 2), (4, 4, 1)]

    counted = chain.group_runs(C("id") > 0, time="id", n=func.count("o"))
    assert counted.to_list("start", "end", "n") == [(1, 4, 1)]


@pytest.mark.parametrize("bad", ["file._a", "my.x"])
def test_nonexistent_dotted_col_ref_in_expr_rejected(test_session, bad):
    trail = dc.read_values(
        id=[1],
        file=[_Foo(a=1, b="f")],
        file_=[_Foo(a=2, b="x")],
        my__x=[10],
        session=test_session,
    )
    with pytest.raises(SignalResolvingError, match="not found"):
        trail.mutate(out=C(bad) + 1)


def test_select_except_ambiguous_nested_union_field_raises(test_session):
    class _ArmA(DataModel):
        v: int

    class _ArmB(DataModel):
        v: int

    class _Box(DataModel):
        field: _ArmA | _ArmB
        keep: int

    chain = dc.read_values(
        id=[1],
        box=[_Box(field=_ArmA(v=1), keep=42)],
        session=test_session,
    )
    with pytest.raises(SignalRemoveError, match=r"box\.field"):
        chain.select_except("box.field.v")


def test_trailing_dot_union_path_rejected(test_session):
    chain = dc.read_values(
        v=[_Foo(a=1), _Bar(x=2.0)],
        output={"v": _Foo | _Bar},
        session=test_session,
    )
    with pytest.raises(SignalResolvingError, match="not found"):
        chain.to_values("v.a.")
