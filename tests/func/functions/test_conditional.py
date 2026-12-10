import pytest

import datachain as dc
from datachain import func
from datachain.lib.utils import DataChainParamsError
from tests.utils import skip_if_not_sqlite


def test_conditional_and_or_not(test_session):
    class Data(dc.DataModel):
        i: int
        f: float

    ds = (
        dc.read_values(
            id=(1, 2, 3),
            data=(
                Data(i=10, f=1.0),
                Data(i=20, f=2.0),
                Data(i=30, f=3.0),
            ),
            session=test_session,
        )
        .mutate(
            t1=func.and_(dc.C("data.i") > 15, dc.C("data.f") > 1.5),
            t2=func.and_(dc.C("data.i") > 15, dc.C("data.f") > 2.5),
            t3=func.or_(dc.C("data.i") > 15, dc.C("data.f") > 1.5),
            t4=func.or_(dc.C("data.i") > 15, dc.C("data.f") > 2.5),
            t5=func.not_(dc.C("data.i") > 15),
        )
        .order_by("id")
    ).to_list("t1", "t2", "t3", "t4", "t5")

    assert ds == [(0, 0, 0, 0, 1), (1, 0, 1, 1, 0), (1, 1, 1, 1, 0)]


def test_conditional_case(test_session):
    class Data(dc.DataModel):
        i: int
        f: float
        s: str

    ds = list(
        dc.read_values(
            id=(1, 2, 3),
            data=(
                Data(i=10, f=1.0, s="a"),
                Data(i=20, f=2.0, s="b"),
                Data(i=30, f=3.0, s="c"),
            ),
            session=test_session,
        )
        .mutate(
            t1=func.case(
                (dc.C("data.i") < 15, "small"),
                (dc.C("data.i") < 25, "medium"),
                else_="large",
            ),
            t2=func.case(
                (dc.C("data.f") < 1.5, "low"),
                (dc.C("data.f") < 2.5, "medium"),
                else_="high",
            ),
        )
        .order_by("id")
        .to_list("t1", "t2")
    )

    assert ds == [
        ("small", "low"),
        ("medium", "medium"),
        ("large", "high"),
    ]


@pytest.mark.parametrize("nullable_branch", ["if", "else"])
def test_ifelse_preserves_nullable_values_when_materialized(
    test_session, nullable_branch
):
    source = dc.read_values(
        position=[0, 1],
        key=[1, None],
        take=[nullable_branch == "if"] * 2,
        output={"position": int, "key": int | None, "take": bool},
        session=test_session,
    )
    expression = (
        func.ifelse(dc.C("take"), dc.C("key"), 1)
        if nullable_branch == "if"
        else func.ifelse(dc.C("take"), 1, dc.C("key"))
    )
    result = source.mutate(value=expression).persist().order_by("position")
    assert result.schema["value"] == int | None
    assert result.to_values("value") == [1, None]


def test_ifelse_preserves_optional_arrays(test_session):
    source = dc.read_values(
        position=[0, 1],
        items=[[1], None],
        output={"position": int, "items": list[int] | None},
        session=test_session,
    )
    expected = source.order_by("position").to_values("items")
    result = source.mutate(
        value=func.ifelse(dc.C("position") == 0, dc.C("items"), dc.C("items"))
    ).persist()
    assert result.order_by("position").to_values("value") == expected


@pytest.mark.parametrize("nullable_field", [False, True])
def test_case_preserves_optional_model_field_types_on_save(
    test_session, nullable_field
):
    class Item(dc.DataModel):
        value: int
        label: str = "kept"

    class NullableItem(dc.DataModel):
        value: int | None
        label: str = "kept"

    model = NullableItem if nullable_field else Item
    source = dc.read_values(
        position=[0, 1],
        item=[model(value=1), None],
        output={"position": int, "item": model | None},
        session=test_session,
    )
    expression = func.case((dc.C("item.value") > 10, dc.C("item.value")))
    if nullable_field:
        source.mutate(item__value=expression).save("mutated")
        result = dc.read_dataset("mutated", session=test_session).order_by("position")
        assert result.to_values("item") == [
            NullableItem(value=None),
            None,
        ]
    else:
        with pytest.raises(ValueError, match="Altering nested column type"):
            source.mutate(item__value=expression).save("invalid")
        source.mutate(item__value=func.ifelse(dc.C("item.value") > 10, 1, 2)).save(
            "mutated"
        )
        result = dc.read_dataset("mutated", session=test_session).order_by("position")
        assert result.to_values("item") == [
            Item(value=2),
            None,
        ]


def test_conditional_ifelse(test_session):
    class Data(dc.DataModel):
        i: int
        f: float
        s: str

    ds = list(
        dc.read_values(
            id=(1, 2, 3),
            data=(
                Data(i=10, f=1.0, s="a"),
                Data(i=20, f=2.0, s="b"),
                Data(i=30, f=3.0, s="c"),
            ),
            session=test_session,
        )
        .mutate(
            t1=func.ifelse(dc.C("data.i") > 15, "large", "small"),
            t2=func.ifelse(dc.C("data.f") > 1.5, "high", "low"),
            t3=func.ifelse(dc.C("data.s") == "b", "middle", "other"),
        )
        .order_by("id")
        .to_list("t1", "t2", "t3")
    )

    assert ds == [
        ("small", "low", "other"),
        ("large", "high", "middle"),
        ("large", "high", "other"),
    ]


@skip_if_not_sqlite  # ClickHouse does not support NULL out of the box
def test_conditional_isnone(test_session):
    class Data(dc.DataModel):
        i: int
        f: float | None
        s: str | None

    ds = list(
        dc.read_values(
            id=(1, 2, 3),
            data=(
                Data(i=10, f=1.0, s="a"),
                Data(i=20, f=None, s="b"),
                Data(i=30, f=3.0, s=None),
            ),
            session=test_session,
        )
        .mutate(
            t1=func.isnone("data.i"),
            t2=func.isnone("data.f"),
            t3=func.isnone("data.s"),
        )
        .order_by("id")
        .to_list("t1", "t2", "t3")
    )

    assert ds == [
        (False, False, False),
        (False, True, False),
        (False, False, True),
    ]


def test_conditional_greatest_least(test_session):
    class Data(dc.DataModel):
        i: int
        f: float
        s: str

    ds = list(
        dc.read_values(
            id=(1, 2, 3),
            data=(
                Data(i=10, f=1.0, s="a"),
                Data(i=20, f=2.0, s="b"),
                Data(i=30, f=3.0, s="c"),
            ),
            ii=(20, 40, 60),
            ff=(2.0, 4.0, 6.0),
            session=test_session,
        )
        .mutate(
            t1=func.greatest("data.i", 15),
            t2=func.greatest(dc.C("data.f"), 1.5),
            t3=func.least(dc.C("data.i"), 25),
            t4=func.least("data.f", 2.5),
            t5=func.greatest(dc.C("ii"), 30),
            t6=func.greatest("ff", 3.5),
            t7=func.least("ii", 50),
            t8=func.least(dc.C("ff"), 3.5),
            t9=func.greatest(dc.C("data.i"), "ii", 15, 30),
            t10=func.least("data.f", dc.C("ff"), 1.5, 3.5),
        )
        .order_by("id")
        .to_list("t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9", "t10")
    )

    assert ds == [
        (15, 1.5, 10, 1.0, 30, 3.5, 20, 2.0, 30, 1.0),
        (20, 2.0, 20, 2.0, 40, 4.0, 40, 3.5, 40, 1.5),
        (30, 3.0, 25, 2.5, 60, 6.0, 50, 3.5, 60, 1.5),
    ]


def test_conditional_greatest_least_str_result_type(test_session):
    """greatest/least over string columns return str, not bytes (the result type
    follows the input columns instead of a hardcoded int)."""
    ds = list(
        dc.read_values(
            id=(1, 2),
            a=("m", "p"),
            b=("z", "q"),
            session=test_session,
        )
        .mutate(g=func.greatest("a", "b"), ls=func.least("a", "b"))
        .order_by("id")
        .to_list("g", "ls")
    )
    assert ds == [("z", "m"), ("q", "p")]


def test_conditional_funcs_disallow_complex_object_greatest(test_session):
    class Rec(dc.DataModel):
        i: int

    ds = dc.read_values(id=[1, 2], rec=[Rec(i=1), Rec(i=2)], session=test_session)

    with pytest.raises(DataChainParamsError, match="doesn't support complex object"):
        ds.mutate(t=func.greatest("rec", 1))


def test_conditional_mixed_int_and_float_promote_to_float(test_session):
    chain = dc.read_values(
        id=[1, 2],
        ir=[0, 3],
        flt=[1.5, 2.5],
        opt_i=[None, 4],
        output={"id": int, "ir": int, "flt": float, "opt_i": int | None},
        session=test_session,
    ).mutate(
        case_col_lit=func.case((dc.C("ir") > 2, dc.C("flt")), else_=0),
        case_two_cols=func.case((dc.C("ir") == 0, dc.C("ir")), else_=dc.C("flt")),
        case_opt=func.case((dc.C("ir") > 2, dc.C("opt_i")), else_=dc.C("flt")),
        least_lit=func.least("ir", 0.5),
        least_cols=func.least("ir", "flt"),
        greatest_cols=func.greatest("ir", "flt"),
    )

    assert chain.schema["case_col_lit"] is float
    assert chain.schema["case_two_cols"] is float
    assert chain.schema["case_opt"] == float | None
    assert chain.schema["least_lit"] is float
    assert chain.schema["least_cols"] is float
    assert chain.schema["greatest_cols"] is float

    rows = chain.order_by("id").to_list(
        "case_col_lit",
        "case_two_cols",
        "case_opt",
        "least_lit",
        "least_cols",
        "greatest_cols",
    )
    assert rows == [
        (0.0, 0.0, 1.5, 0.0, 0.0, 1.5),
        (2.5, 2.5, 4.0, 0.5, 2.5, 3.0),
    ]
    assert all(v is None or type(v) is float for row in rows for v in row)
