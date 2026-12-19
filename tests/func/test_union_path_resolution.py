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
    selected_file = chain.select("file")
    assert dict(selected_file.schema) == {"file": _Foo}
    assert selected_file.order_by("file.a").to_values("file") == [
        _Foo(a=1, b="f"),
        _Foo(a=2, b="f2"),
    ]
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
    with pytest.raises(SignalResolvingError, match="not found"):
        trail.mutate(out=C(bad) + 1)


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


@pytest.mark.parametrize(
    "part", ["v.a", C("v.a"), C("v.a") + 1], ids=["str", "col", "expr"]
)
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

    w_root = func.window(partition_by=C("v"), order_by="id")
    with pytest.raises(DataChainColumnError) as exc:
        union_chain.mutate(rn=func.row_number().over(w_root))
    assert "v" in str(exc.value)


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
        "select_double_underscore",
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


def test_filter_double_underscore_col_ref_on_trailing_underscore_union(test_session):
    trailing = dc.read_values(
        id=[1, 2],
        file_=[_Foo(a=1), _Bar(x=2.0)],
        output={"id": int, "file_": _Foo | _Bar},
        session=test_session,
    )
    assert trailing.filter(C("file___a") == 1).to_values("id") == [1]


def test_filter_double_underscore_col_ref_on_double_underscore_model_field(
    test_session,
):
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


def test_union_submodel_returns_none_for_inactive_arm(test_session):
    class _OptK(DataModel):
        x: int | None = None

    class _Z(DataModel):
        k: _OptK

    chain = dc.read_values(
        id=[1, 2, 3],
        v=[_Z(k=_OptK(x=1)), 42, _Z(k=_OptK(x=None))],
        output={"id": int, "v": _Z | int},
        session=test_session,
    )
    assert chain.order_by("id").to_values("v.k") == [
        _OptK(x=1),
        None,
        _OptK(x=None),
    ]
    mapped = chain.map(
        is_none=lambda k: k is None,
        params=["v.k"],
        output=bool,
    )
    assert mapped.order_by("id").to_values("is_none") == [False, True, False]


def test_case_insensitive_nonexistent_dotted_ref_rejected(test_session):
    c_col = dc.read_values(id=[1, 2], w__A=[10, 20], session=test_session)
    with pytest.raises(SignalResolvingError):
        c_col.filter(C("w.a") > 0).to_list("id")
    with pytest.raises(SignalResolvingError):
        c_col.mutate(out=C("w.a") + 1)


def test_case_insensitive_type_tag_ref_rejected(test_session):
    c_union = dc.read_values(
        v=[_Foo(a=1), 2], output={"v": _Foo | int}, session=test_session
    )
    with pytest.raises(DataChainColumnError, match="_type_tag"):
        c_union.filter(C("v._TYPE_TAG") == "_Foo").to_list("v")
    with pytest.raises(DataChainColumnError, match="_type_tag"):
        c_union.mutate(flag=C("v._TYPE_TAG") == "_Foo")


def test_pair_by_with_isnone_expression_on_optional_model(test_session):
    chain = dc.read_values(
        grp=["a", "a"],
        id=[1, 2],
        opt=[_Foo(a=10), None],
        output={"grp": str, "id": int, "opt": _Foo | None},
        session=test_session,
    )
    paired = dc.evals.pair_by(
        chain,
        by="grp",
        value="id",
        score=C("id") + func.ifelse(func.isnone("opt"), 10, 0),
    )
    assert paired.to_list() == [("a", 2, 1, 12.0, 1.0, 11.0)]


def test_union_arm_name_wins_over_sibling_field_of_same_name(test_session):
    class Left(DataModel):
        value: int = 0

    class Right(DataModel):
        Left: str = ""

    chain = dc.read_values(
        id=[1, 2],
        v=[Left(value=7), Right(Left="rhs")],
        output={"id": int, "v": Left | Right},
        session=test_session,
    )
    assert chain.order_by("id").to_values("v.Left.value") == [7, None]


def test_column_names_bound_and_with_table_work_in_queries(test_session):
    class _Meta(DataModel):
        bound: int
        with_table: int

    chain = dc.read_values(
        id=[1, 2],
        bound=[4, 5],
        m=[_Meta(bound=4, with_table=4), _Meta(bound=9, with_table=9)],
        session=test_session,
    )
    assert chain.filter(C.bound == 4).to_values("id") == [1]
    assert chain.filter(C.m.bound == 4).to_values("id") == [1]
    assert chain.filter(C.m.with_table == 4).to_values("id") == [1]


def test_wrong_case_nested_column_ref_rejected(test_session):
    class _Box(DataModel):
        x: int

    chain = dc.read_values(
        id=[1, 2],
        m=[_Box(x=10), None],
        output={"id": int, "m": _Box | None},
        session=test_session,
    )
    with pytest.raises(SignalResolvingError):
        chain.mutate(out=C("M__X") + 1)
    with pytest.raises(SignalResolvingError):
        chain.filter(C("M__X") > 0).to_list("id")


def test_unnest_group_runs_and_pair_by_reject_double_underscore_nested_strings(
    test_session,
):
    class _Item(DataModel):
        k: int
        tags: list[str]

    chain = dc.read_values(
        id=[1, 2],
        g=[_Item(k=1, tags=["a"]), _Item(k=1, tags=["b"])],
        score=[1.0, 0.5],
        session=test_session,
    )
    with pytest.raises(SignalResolvingError, match=r"did you mean 'g\.tags'"):
        chain.unnest("g__tags", output="tag")
    with pytest.raises(SignalResolvingError, match=r"did you mean 'g\.k'"):
        chain.group_runs(C("id") > 0, order_by="g__k")
    with pytest.raises(SignalResolvingError, match=r"did you mean 'g\.k'"):
        dc.evals.pair_by(chain, by="g__k", score="score", value="id")


def test_select_with_public_flattened_union_schema_succeeds(test_session):
    chain = dc.read_values(
        id=[1, 2],
        v=[1, "a"],
        output={"id": int, "v": int | str},
        session=test_session,
    )
    flat = chain.schema.flatten(include_hidden=False)
    assert "v._type_tag" not in flat
    assert chain.select(*flat).order_by("id").to_list("id", "v.int", "v.str") == [
        (1, 1, None),
        (2, None, "a"),
    ]


def test_double_underscore_ambiguous_union_column_ref_and_merge_hint(test_session):
    class _ArmA(DataModel):
        a: int
        shared: int

    class _ArmB(DataModel):
        b: str
        shared: int

    chain = dc.read_values(
        id=[1, 2],
        u=[_ArmA(a=1, shared=10), _ArmB(b="x", shared=20)],
        output={"id": int, "u": _ArmA | _ArmB},
        session=test_session,
    )
    with pytest.raises(SignalResolvingError, match="ambiguous"):
        chain.select(C("u__shared"))

    nested = dc.read_values(m=[_ArmA(a=1, shared=10)], session=test_session)
    with pytest.raises((DatasetMergeError, SignalResolvingError), match=r"m\.a"):
        nested.merge(nested, on="m__a")


def test_model_column_ref_does_not_fall_through_to_unrelated_scalar(test_session):
    class _M(DataModel):
        n: int

    class _N(DataModel):
        x: int

    mapped = dc.read_values(id=[1, 2], m=[_M(n=3), _M(n=10)], session=test_session).map(
        lambda m: _N(x=m.n + 100), output={"m__n": _N}
    )
    flat = dc.read_values(
        id=[1, 2], m=[_M(n=3), _M(n=10)], session=test_session
    ).flat_map(lambda m: [(_N(x=m.n + 100),)], output={"m__n": _N})

    for chain in (mapped, flat):
        assert chain.order_by("id").to_values(C("m__n")) == [_N(x=103), _N(x=110)]
        with pytest.raises(DataChainColumnError):
            chain.mutate(k=C("m__n") + 1)
        with pytest.raises(DataChainColumnError):
            chain.filter(C("m__n") == 3).count()


def test_select_except_column_ref_on_ambiguous_double_underscore_union(test_session):
    class _V(DataModel):
        x: int
        y: int = 1

    class _U(DataModel):
        v: _V

    class _A(DataModel):
        x: int

    class _B(DataModel):
        x: int

    chain = dc.read_values(
        u=[_U(v=_V(x=50, y=2))],
        u__v=[_A(x=1)],
        output={"u": _U, "u__v": _A | _B},
        session=test_session,
    )
    with pytest.raises(SignalRemoveError):
        chain.select_except(C("u__v.x"))
    with pytest.raises(SignalRemoveError):
        chain.select_except("u__v.x")


def test_column_attr_chaining_after_double_underscore_and_bound_signal_name(
    test_session,
):
    class _Child(DataModel):
        x: int

    class _Parent(DataModel):
        child: _Child

    nested = dc.read_values(
        id=[1, 2],
        a=[_Parent(child=_Child(x=7)), _Parent(child=_Child(x=9))],
        session=test_session,
    )
    assert nested.order_by("id").to_values(C("a__child").x) == [7, 9]
    assert nested.filter(C("a__child").x == 7).to_values("id") == [1]

    bound_chain = dc.read_values(_bound=[10, 20], session=test_session)
    assert bound_chain.order_by(C._bound).to_values(C._bound) == [10, 20]
    assert bound_chain.filter(C._bound == 20).to_values("_bound") == [20]


def test_mixed_dunder_then_dot_resolves_prefix_structurally(test_session):
    class _ArmA(DataModel):
        x: int

    class _ArmB(DataModel):
        y: int

    class _ArmBShared(DataModel):
        x: int

    class _Outer(DataModel):
        b: _ArmA | _ArmB

    class _OuterAmb(DataModel):
        b: _ArmA | _ArmBShared

    q = dc.read_values(
        id=[1, 2],
        a=[_Outer(b=_ArmA(x=100)), _Outer(b=_ArmB(y=500))],
        a__b__x=[1, 2],
        session=test_session,
    )
    assert q.order_by("id").to_values(C("a__b").x) == [100, None]
    with pytest.raises(SignalRemoveError):
        q.select_except(C("a__b").x)

    q_amb = dc.read_values(
        id=[1, 2],
        a=[_OuterAmb(b=_ArmA(x=100)), _OuterAmb(b=_ArmBShared(x=500))],
        a__b__x=[1, 2],
        session=test_session,
    )
    with pytest.raises(SignalResolvingError, match="ambiguous"):
        q_amb.to_values(C("a__b").x)
    with pytest.raises(SignalRemoveError):
        q_amb.select_except(C("a__b").x)


def test_mixed_dunder_dot_resolution_independent_of_schema_field_order(test_session):
    class _C1(DataModel):
        d: int

    class _B1(DataModel):
        c: _C1

    class _A1(DataModel):
        b: _B1

    class _C2(DataModel):
        y: int

    class _B2(DataModel):
        c: _C2

    q_nested_first = dc.read_values(
        a=[_A1(b=_B1(c=_C1(d=10)))],
        a__b=[_B2(c=_C2(y=20))],
        session=test_session,
    )
    q_dunder_first = dc.read_values(
        a__b=[_B2(c=_C2(y=20))],
        a=[_A1(b=_B1(c=_C1(d=10)))],
        session=test_session,
    )
    for chain in (q_nested_first, q_dunder_first):
        assert chain.to_values(C("a__b__c").d) == [10]
        assert chain.to_values(C("a__b__c").y) == [20]
