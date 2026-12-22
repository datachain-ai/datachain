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


def test_conditional_coalesce(test_session):
    from datachain.lib.data_model import unwrap_optional

    class Meta(dc.DataModel):
        v: int | None

    base = dc.read_values(
        id=[1, 2, 3, 4],
        a=[10, None, None, None],
        b=[100, 20, None, None],
        f=[1.5, None, 3.5, None],
        s=["hi", None, None, "bye"],
        s2=["x", "y", None, None],
        flag=[True, None, False, None],
        meta=[Meta(v=5), Meta(v=None), Meta(v=7), Meta(v=None)],
        output={
            "id": int,
            "a": int | None,
            "b": int | None,
            "f": float | None,
            "s": str | None,
            "s2": str | None,
            "flag": bool | None,
            "meta": Meta,
        },
        session=test_session,
    )

    res = (
        base.mutate(
            ab=func.coalesce("a", "b"),
            ab_def=func.coalesce("a", "b", 0),
            order_kept=func.coalesce("a", 99, "b"),
            promoted=func.coalesce("a", "f", 0.0),
            str_fb=func.coalesce("s", "s2", func.literal("missing")),
            bool_fb=func.coalesce("flag", False),
            expr_fb=func.coalesce("a", dc.C("b") + 1, func.coalesce("meta.v", -1)),
        )
        .persist()
        .order_by("id")
    )

    assert unwrap_optional(res.schema["ab"]) == (int, True)
    assert res.schema["ab_def"] is int
    assert res.schema["order_kept"] is int
    assert res.schema["promoted"] is float
    assert res.schema["str_fb"] is str
    assert res.schema["bool_fb"] is bool
    assert res.schema["expr_fb"] is int

    assert res.to_list(
        "ab", "ab_def", "order_kept", "promoted", "str_fb", "bool_fb", "expr_fb"
    ) == [
        (10, 10, 10, 10.0, "hi", True, 10),
        (20, 20, 99, 0.0, "y", False, 21),
        (None, 0, 99, 3.5, "missing", False, 7),
        (None, 0, 99, 0.0, "bye", False, -1),
    ]

    # Inside group_by: both wrapping aggregate and as derived sibling column
    grouped = (
        dc.read_values(
            grp=["g1", "g1", "g2"],
            val=[10, 20, 30],
            ok=[True, False, False],
            session=test_session,
        )
        .group_by(
            direct=func.coalesce(func.sum("val", where=dc.C("ok")), 0),
            raw_avg=func.avg("val", where=dc.C("ok")),
            safe_avg=func.coalesce("raw_avg", -1.0),
            partition_by="grp",
        )
        .order_by("grp")
    )
    assert grouped.schema["direct"] is int
    assert grouped.schema["safe_avg"] is float
    assert grouped.to_records() == [
        {"grp": "g1", "direct": 10, "raw_avg": 10.0, "safe_avg": 10.0},
        {"grp": "g2", "direct": 0, "raw_avg": None, "safe_avg": -1.0},
    ]

    # datetime (raw + func.literal) and bytes (raw + func.literal)
    from datetime import UTC, datetime

    t0 = datetime(2025, 1, 1, 12, 30, 0, tzinfo=UTC)
    t_fb = datetime(2026, 6, 15, 0, 0, 0, tzinfo=UTC)
    dt_bytes = (
        dc.read_values(
            id=[1, 2],
            ts=[t0, None],
            raw=[b"hi", None],
            output={"id": int, "ts": datetime | None, "raw": bytes | None},
            session=test_session,
        )
        .mutate(
            ts_raw=func.coalesce("ts", t_fb),
            ts_lit=func.coalesce("ts", func.literal(t_fb)),
            b_raw=func.coalesce("raw", b"\xde\xad"),
            b_lit=func.coalesce("raw", func.literal(b"\xbe\xef")),
        )
        .persist()
        .order_by("id")
    )
    assert dt_bytes.schema["ts_raw"] is datetime
    assert dt_bytes.schema["ts_lit"] is datetime
    assert dt_bytes.schema["b_raw"] is bytes
    assert dt_bytes.schema["b_lit"] is bytes
    assert dt_bytes.to_list("ts_raw", "ts_lit", "b_raw", "b_lit") == [
        (t0, t0, b"hi", b"hi"),
        (t_fb, t_fb, b"\xde\xad", b"\xbe\xef"),
    ]


def test_conditional_ifnone(test_session):
    ds = (
        dc.read_values(
            id=[1, 2, 3],
            label=["ok", "", None],
            alt=["a1", "a2", "a3"],
            score=[10, 0, None],
            session=test_session,
        )
        .mutate(
            label_lit=func.ifnone("label", "unknown"),
            label_col=func.ifnone("label", dc.C("alt")),
            score_f=func.ifnone("score", 0.5),
        )
        .order_by("id")
    )
    assert ds.schema["label_lit"] is str
    assert ds.schema["label_col"] is str
    assert ds.schema["score_f"] is float
    assert ds.to_list("label_lit", "label_col", "score_f") == [
        ("ok", "ok", 10.0),
        ("", "", 0.0),
        ("unknown", "a3", 0.5),
    ]

    grouped = (
        dc.read_values(
            grp=["g1", "g2"],
            val=[10, 20],
            ok=[True, False],
            session=test_session,
        )
        .group_by(
            avg_ok=func.ifnone(func.avg("val", where=dc.C("ok")), 0.0),
            partition_by="grp",
        )
        .order_by("grp")
    )
    assert grouped.schema["avg_ok"] is float
    assert grouped.to_list("grp", "avg_ok") == [("g1", 10.0), ("g2", 0.0)]


def test_conditional_case_column_expr_and_func_values(test_session):
    from datachain.lib.data_model import unwrap_optional

    ds = (
        dc.read_values(
            id=[1, 2, 3],
            a=[10, 20, 30],
            b=[15, 10, 40],
            opt_a=[1, None, 3],
            f=[1.5, 2.5, 3.5],
            s=["x", "yy", "zzz"],
            session=test_session,
        )
        .mutate(
            diff_or_none=func.case((dc.C("b") > dc.C("a"), dc.C("b") - dc.C("a"))),
            diff_or_sum=func.case(
                (dc.C("b") > dc.C("a"), dc.C("b") - dc.C("a")),
                else_=dc.C("a") + dc.C("b"),
            ),
            scaled=func.case((dc.C("id") > 1, dc.C("f") * 2.0), else_=0),
            func_branch=func.case(
                (dc.C("id") == 1, func.string.length("s") + 10),
                else_=dc.C("a") + 1,
            ),
            opt_branch=func.case(
                (dc.C("id") <= 2, dc.C("opt_a")),
                else_=dc.C("a"),
            ),
            none_branch=func.case((dc.C("id") == 2, None), else_=dc.C("a")),
            if_expr=func.ifelse(
                dc.C("b") > dc.C("a"),
                dc.C("b") - dc.C("a"),
                dc.C("a") - dc.C("b"),
            ),
        )
        .persist()
        .order_by("id")
    )

    assert unwrap_optional(ds.schema["diff_or_none"]) == (int, True)
    assert ds.schema["diff_or_sum"] is int
    assert ds.schema["scaled"] is float
    assert ds.schema["func_branch"] is int
    assert unwrap_optional(ds.schema["opt_branch"]) == (int, True)
    assert unwrap_optional(ds.schema["none_branch"]) == (int, True)
    assert ds.schema["if_expr"] is int

    assert ds.to_list(
        "diff_or_none",
        "diff_or_sum",
        "scaled",
        "func_branch",
        "opt_branch",
        "none_branch",
        "if_expr",
    ) == [
        (5, 5, 0.0, 11, 1, 10, 5),
        (None, 30, 5.0, 21, None, None, 10),
        (10, 10, 7.0, 31, 30, 30, 10),
    ]

    # Deferred incompatible else_ is rejected
    with pytest.raises(DataChainParamsError, match="same type"):
        ds.mutate(bad=func.case((dc.C("id") > 1, dc.C("a")), else_="oops"))
    with pytest.raises(DataChainParamsError, match="same type"):
        ds.mutate(bad=func.case((dc.C("id") > 1, dc.C("a")), else_=dc.C("s")))
