"""User-scenario tests for expression nullability propagation and list widening."""

from datetime import datetime
from typing import Literal

import pytest
from pydantic import Field

import datachain as dc
from datachain import C, DataModel, func
from datachain.lib.utils import DataChainParamsError


@pytest.fixture
def nullable_rows(test_session):
    return dc.read_values(
        id=[1, 2],
        text=["a b", None],
        score=[5, None],
        flt=[1.5, None],
        arr=[[1, None], [2, 3]],
        output={
            "id": int,
            "text": str | None,
            "score": int | None,
            "flt": float | None,
            "arr": list[int | None],
        },
        session=test_session,
    )


@pytest.mark.parametrize(
    ("expr", "expected_type", "expected"),
    [
        (
            lambda: func.array.get_element(func.string.split("text", " "), 0),
            str | None,
            ["a", None],
        ),
        (
            lambda: func.greatest(C("score") + 1, 0),  # type: ignore[arg-type]
            int | None,
            [6, None],
        ),
        (
            lambda: func.least(C("score") + 1, 10),  # type: ignore[arg-type]
            int | None,
            [6, None],
        ),
        (
            lambda: func.greatest(C("flt") + 0.5, 0.0),  # type: ignore[arg-type]
            float | None,
            [2.0, None],
        ),
        (lambda: func.array.get_element("arr", 1), int | None, [None, 3]),
        (lambda: func.array.get_element("arr", 1) + 1, int | None, [None, 4]),
        (
            lambda: func.cast(
                func.string.length(
                    func.array.get_element(func.string.split("text", " "), 0)
                ),
                str,
            ),
            str | None,
            ["1", None],
        ),
        (lambda: func.not_(func.isnone("text")), bool, [True, False]),
        (lambda: func.ifelse(func.isnone("text"), 0, 1), int, [1, 0]),
        (lambda: func.greatest("id", "score"), int | None, [5, None]),
        (lambda: func.least("id", "score"), int | None, [1, None]),
    ],
    ids=[
        "first_word",
        "greatest",
        "least",
        "flt_greatest",
        "get_element",
        "get_element_plus",
        "word_len_cast",
        "not_isnone",
        "ifelse_isnone",
        "greatest_req_opt",
        "least_req_opt",
    ],
)
def test_func_nullability_propagates_scalar_exprs(
    nullable_rows, expr, expected_type, expected
):
    out = nullable_rows.mutate(out=expr())
    assert out.schema["out"] == expected_type
    assert out.save("func_nullable_prop").order_by("id").to_values("out") == expected


def test_func_window_first_over_optional_model_nullability(test_session):
    class _Doc(DataModel):
        title: str = ""
        tags: list[str] = Field(default_factory=list)

    chain = dc.read_values(
        id=[1, 2],
        g=[1, 1],
        doc=[None, _Doc(title="hello", tags=["x", "y"])],
        output={"id": int, "g": int, "doc": _Doc | None},
        session=test_session,
    )
    w = func.window(partition_by="g", order_by="id")
    out = chain.mutate(
        win_len=func.string.length(func.first("doc.title").over(w)),
        tag_win_len=func.array.length(func.first("doc.tags").over(w)),
    )
    assert out.schema["win_len"] == int | None
    assert out.schema["tag_win_len"] == int | None
    assert out.order_by("id").to_values("win_len") == [None, None]
    assert out.order_by("id").to_values("tag_win_len") in ([None, None], [0, 0])


def test_func_collect_preserves_element_nullability(test_session):
    class _Doc(DataModel):
        title: str = ""

    chain = dc.read_values(
        id=[1, 2],
        g=[1, 2],
        text=["a b", None],
        doc=[_Doc(title="hello"), None],
        output={"id": int, "g": int, "text": str | None, "doc": _Doc | None},
        session=test_session,
    )
    grouped = chain.group_by(
        c_len=func.array.length(func.collect("text")),
        c_first=func.array.get_element(func.collect("text"), 0),
        c_big=func.greatest(func.count("text"), 0),
        titles=func.collect("doc.title"),
        first_title=func.array.get_element(func.collect("doc.title"), 0),
        lengths=func.collect(func.string.length("text")),
        partition_by="g",
    )
    assert grouped.schema["c_len"] is int
    assert grouped.schema["c_first"] == str | None
    assert grouped.schema["c_big"] is int
    assert grouped.schema["titles"] == list[str | None]
    assert grouped.schema["first_title"] == str | None
    assert grouped.schema["lengths"] == list[int | None]
    grouped.save("collect_nullable_elements")
    reloaded = dc.read_dataset("collect_nullable_elements", session=test_session)
    assert reloaded.order_by("g").to_list(
        "c_len", "c_first", "c_big", "titles", "first_title", "lengths"
    ) == [
        (1, "a b", 1, ["hello"], "hello", [3]),
        (1, None, 0, [None], None, [None]),
    ]


def test_func_boolean_nullability_and_is_none(test_session):
    bool_chain = dc.read_values(
        id=[1, 2, 3],
        flag=[True, False, None],
        output={"id": int, "flag": bool | None},
        session=test_session,
    ).mutate(
        inv=func.not_(C("flag") == True),  # noqa: E712
        is_n=C("flag").is_(None),
        is_not_n=C("flag").isnot(None),
    )
    assert bool_chain.schema["inv"] == bool | None
    assert bool_chain.schema["is_n"] is bool
    assert bool_chain.schema["is_not_n"] is bool
    assert bool_chain.order_by("id").to_list("inv", "is_n", "is_not_n") == [
        (False, False, True),
        (True, False, True),
        (None, True, False),
    ]


def test_group_by_nullable_arith_expr_preserves_nullability(test_session):
    chain = dc.read_values(
        id=[1, 2],
        x=[1, None],
        output={"id": int, "x": int | None},
        session=test_session,
    )
    expr_grouped = chain.group_by(
        n=func.count(), partition_by=C("id") + C("x")
    ).order_by("gr_0")
    assert expr_grouped.schema["gr_0"] == int | None
    assert sorted(
        expr_grouped.to_list("gr_0", "n"),
        key=lambda r: (r[0] is None, r[0]),
    ) == [(2, 1), (None, 1)]


def test_group_by_split_expr_preserves_list_type(test_session):
    chain = dc.read_values(
        id=[1, 2],
        text=["a b", None],
        output={"id": int, "text": str | None},
        session=test_session,
    )
    split_grouped = chain.filter(C("text").isnot(None)).group_by(
        n=func.count(), partition_by=func.string.split("text", " ")
    )
    assert split_grouped.schema["gr_0"] == list[str] | None
    assert split_grouped.to_list("gr_0", "n") == [(["a", "b"], 1)]


def test_arithmetic_three_operands_infers_type(test_session):
    chain = dc.read_values(
        id=[1, 2],
        x=[2, 3],
        y=[3, 4],
        z=[4, 5],
        opt=[10, None],
        output={"id": int, "x": int, "y": int, "z": int, "opt": int | None},
        session=test_session,
    ).mutate(
        sum3=C("x") + C("y") + C("z"),
        prod3=C("x") * C("y") * C("z"),
        opt_sum3=C("x") + C("y") + C("opt"),
        opt_prod3=C("x") * C("y") * C("opt"),
    )
    assert chain.schema["sum3"] is int
    assert chain.schema["prod3"] is int
    assert chain.schema["opt_sum3"] == int | None
    assert chain.schema["opt_prod3"] == int | None
    assert chain.order_by("id").to_list("sum3", "prod3", "opt_sum3", "opt_prod3") == [
        (9, 24, 15, 60),
        (12, 60, None, None),
    ]


@pytest.mark.parametrize(
    ("left_type", "expected_type"),
    [
        (list[int], list[int | None]),
        (list[int] | None, list[int | None] | None),
    ],
    ids=["required_and_opt_elem", "opt_list_and_opt_elem"],
)
def test_union_widens_optional_list_elements(test_session, left_type, expected_type):
    left = dc.read_values(
        id=[1], xs=[[1, 2]], output={"id": int, "xs": left_type}, session=test_session
    )
    right = dc.read_values(
        id=[2],
        xs=[[1, None]],
        output={"id": int, "xs": list[int | None]},
        session=test_session,
    )
    unioned = left.union(right)
    assert unioned.schema["xs"] == expected_type
    unioned.save("union_opt_list_elements")
    reloaded = dc.read_dataset("union_opt_list_elements", session=test_session)
    assert reloaded.order_by("id").to_list("id", "xs") == [
        (1, [1, 2]),
        (2, [1, None]),
    ]


def test_unary_expressions_preserve_type_and_nullability(test_session):
    out = (
        dc.read_values(
            id=[1, 2, 3],
            x=[5, 6, None],
            flag_req=[True, False, True],
            flag_opt=[True, False, None],
            output={
                "id": int,
                "x": int | None,
                "flag_req": bool,
                "flag_opt": bool | None,
            },
            session=test_session,
        )
        .mutate(
            neg_req=-C("id"),
            neg_opt=-C("x"),
            inv_req=~(C("id") > 1),
            inv_opt=~(C("x") > 1),
            inv_bool_req=~C("flag_req"),
            inv_bool_opt=~C("flag_opt"),
        )
        .save("unary_expr_nullability")
    )
    assert out.schema["neg_req"] is int
    assert out.schema["neg_opt"] == int | None
    assert out.schema["inv_req"] is bool
    assert out.schema["inv_opt"] == bool | None
    assert out.schema["inv_bool_req"] is bool
    assert out.schema["inv_bool_opt"] == bool | None
    assert out.order_by("id").to_list(
        "neg_req", "neg_opt", "inv_req", "inv_opt", "inv_bool_req", "inv_bool_opt"
    ) == [
        (-1, -5, True, False, False, False),
        (-2, -6, False, False, True, True),
        (-3, None, False, None, False, None),
    ]


def test_case_rejects_mixed_literal_and_column_expr(test_session):
    chain = dc.read_values(id=[1, 2], score=[10, 20], session=test_session)
    with pytest.raises(DataChainParamsError, match="same type"):
        chain.mutate(res=func.case((C("id") > 0, "ok"), else_=C("score")))


def test_ifelse_with_string_greatest_preserves_str_type(test_session):
    chain = dc.read_values(
        id=[1, 2],
        s1=["alpha", "gamma"],
        s2=["beta", "delta"],
        s3=["keep", "tail"],
        session=test_session,
    ).mutate(
        lit_branch=func.ifelse(C("id") == 1, func.greatest("s1", "s2"), "z"),
        col_branch=func.ifelse(C("id") == 1, func.greatest("s1", "s2"), C("s3")),
    )
    assert chain.schema["lit_branch"] is str
    assert chain.schema["col_branch"] is str
    saved = chain.save("ifelse_str_greatest")
    assert saved.order_by("id").to_list("lit_branch", "col_branch") == [
        ("beta", "beta"),
        ("z", "tail"),
    ]


def test_func_get_element_over_non_optional_list_is_nullable(test_session):
    out = (
        dc.read_values(
            id=[1, 2],
            words=[["hi"], []],
            nums=[[10], []],
            floats=[[1.5], []],
            text=["a b", None],
            output={
                "id": int,
                "words": list[str],
                "nums": list[int],
                "floats": list[float],
                "text": str | None,
            },
            session=test_session,
        )
        .mutate(
            w0=func.array.get_element("words", 0),
            n0=func.array.get_element("nums", 0),
            f0=func.array.get_element("floats", 0),
            parts=func.string.split("text", " "),
        )
        .mutate(p0=func.array.get_element("parts", 0))
    )
    assert out.schema["w0"] == str | None
    assert out.schema["n0"] == int | None
    assert out.schema["f0"] == float | None
    assert out.schema["p0"] == str | None
    out.save("get_element_non_optional_list")
    reloaded = dc.read_dataset("get_element_non_optional_list", session=test_session)
    assert reloaded.order_by("id").to_list("w0", "n0", "f0", "p0") == [
        ("hi", 10, 1.5, "a"),
        (None, None, None, None),
    ]


def test_func_window_first_over_optional_list_preserves_optional_type(test_session):
    chain = dc.read_values(
        id=[1, 2],
        t=[[1], None],
        output={"id": int, "t": list[int] | None},
        session=test_session,
    )
    w = func.window(order_by=C("id").desc())
    out = chain.mutate(res=func.first("t").over(w))
    assert out.schema["res"] == list[int] | None
    assert out.order_by("id").to_values("res") in ([None, None], [[], []])


def test_func_binop_with_float_literal_promotes_to_float(nullable_rows):
    out = nullable_rows.mutate(
        req_rhs=func.greatest("id", 0) + 0.5,
        req_lhs=0.5 + func.greatest("id", 0),
        opt_rhs=func.greatest("score", 0) + 0.5,
        opt_lhs=0.5 + func.greatest("score", 0),
    )
    assert out.schema["req_rhs"] is float
    assert out.schema["req_lhs"] is float
    assert out.schema["opt_rhs"] == float | None
    assert out.schema["opt_lhs"] == float | None
    saved = out.save("func_binop_float_lit")
    assert saved.order_by("id").to_list("req_rhs", "req_lhs", "opt_rhs", "opt_lhs") == [
        (1.5, 1.5, 5.5, 5.5),
        (2.5, 2.5, None, None),
    ]


def test_dc_column_preserves_optional(test_session):
    class Opt(DataModel):
        x: int

    chain = dc.read_values(
        id=[1, 2],
        opt_int=[1, None],
        opt=[Opt(x=10), None],
        output={"id": int, "opt_int": int | None, "opt": Opt | None},
        session=test_session,
    )
    out = chain.mutate(
        y_int=chain.c("opt_int") + 1,
        y_nested=chain.c("opt.x") + 1,
    )
    assert out.schema["y_int"] == (int | None)
    assert out.schema["y_nested"] == (int | None)
    assert out.order_by("id").to_list("y_int", "y_nested") == [
        (2, 11),
        (None, None),
    ]


def test_ifelse_and_case_with_none_first_branch(test_session):
    chain = dc.read_values(id=[1, 2], session=test_session)
    res_if = chain.mutate(y=func.ifelse(C("id") > 1, None, 1))
    assert res_if.schema["y"] == (int | None)
    assert res_if.order_by("id").to_values("y") == [1, None]

    res_case = chain.mutate(y=func.case((C("id") > 1, None), else_=1))
    assert res_case.schema["y"] == (int | None)
    assert res_case.order_by("id").to_values("y") == [1, None]


def test_ifelse_unifies_literal_field_with_scalar(test_session):
    class ModeModel(DataModel):
        mode: Literal["a", "b"]

    chain = dc.read_values(
        id=[1, 2],
        m=[ModeModel(mode="a"), ModeModel(mode="b")],
        session=test_session,
    )
    res = chain.mutate(y=func.ifelse(C("id") == 1, C("m.mode"), "other"))
    assert res.schema["y"] is str
    assert res.order_by("id").to_values("y") == ["a", "other"]


def test_in_with_none_infers_optional_bool(test_session):
    chain = dc.read_values(id=[1, 2], session=test_session)
    out = chain.mutate(flag=C("id").in_([1, None]))
    assert out.schema["flag"] == (bool | None)
    assert out.order_by("id").to_values("flag") == [True, None]


def test_group_runs_aggregates_preserve_optional_container_types(test_session):
    chain = dc.read_values(
        t=[1, 2],
        flag=[True, True],
        opt_list=[[1], None],
        opt_dict=[{"a": 1}, None],
        output={
            "t": int,
            "flag": bool,
            "opt_list": list[int] | None,
            "opt_dict": dict[str, int] | None,
        },
        session=test_session,
    )
    grouped = chain.group_runs(
        C("flag"),
        time="t",
        best_l=func.arg_max("opt_list", "t"),
        best_d=func.arg_max("opt_dict", "t"),
    )
    assert grouped.schema["best_l"] == (list[int] | None)
    assert grouped.schema["best_d"] == (dict[str, int] | None)
    assert grouped.to_list("best_l", "best_d") in ([([], {})], [(None, None)])


def test_null_literal_propagates_nullability(test_session):
    chain = dc.read_values(id=[1, 2], x=[10, 20], session=test_session)
    out = chain.mutate(
        a=func.ifelse(C("id") == 1, "ok", func.literal(None)),
        b=func.ifelse(C("id") == 1, "ok", None),
        c=C("x") + func.literal(None),
    )
    assert out.schema["a"] == str | None
    assert out.schema["b"] == str | None
    assert out.schema["c"] == int | None
    assert out.order_by("id").to_list("a", "b", "c") == [
        ("ok", "ok", None),
        (None, None, None),
    ]


def test_mixed_column_and_func_arithmetic_preserves_precedence(test_session):
    chain = dc.read_values(
        id=[1, 2],
        x=[2, 3],
        y=[3, 3],
        a=[7, 2],
        b=[4, 3],
        session=test_session,
    )
    out = chain.mutate(
        rhs=C("x") * C("y") * (func.greatest("a", "b") + 1),
        lhs=(func.greatest("a", "b") + 1) * C("x") * C("y"),
    )
    assert out.order_by("id").to_list("rhs", "lhs") == [
        (48, 48),
        (36, 36),
    ]


def test_window_lag_rejects_aggregate_inside_column_expression():
    with pytest.raises(DataChainParamsError, match="aggregate"):
        func.lag(C("x") + func.sum("x"))
    with pytest.raises(DataChainParamsError, match="aggregate"):
        func.lag(func.sum("x") + C("x"))
    with pytest.raises(DataChainParamsError, match="aggregate"):
        func.lag("x", default=C("x") + func.sum("x"))


def test_container_funcs_preserve_optional_type_when_nullable(test_session):
    class _Item(DataModel):
        t: int
        a: list[int]
        s: str

    chain = dc.read_values(
        id=[1, 2],
        m=[_Item(t=1, a=[42], s="a,b"), _Item(t=2, a=[99], s="c,d")],
        opt=[_Item(t=1, a=[1], s="a,b"), None],
        output={"id": int, "m": _Item, "opt": _Item | None},
        session=test_session,
    )
    out = chain.mutate(
        cased=func.case((C("m.t") == 1, C("m.a"))),
        parts=func.string.split("opt.s", ","),
    )
    assert out.schema["cased"] == list[int] | None
    assert out.schema["parts"] == list[str] | None
    rows = out.order_by("id").to_list("cased", "parts")
    assert rows[0] == ([42], ["a", "b"])
    assert rows[1][0] in (None, []) and rows[1][1] in (None, [])


def test_order_by_nullable_expression_places_none_last(test_session):
    chain = dc.read_values(
        id=[1, 2, 3],
        opt=[None, 2, 1],
        output={"id": int, "opt": int | None},
        session=test_session,
    )
    assert chain.order_by(C("opt") + 1).to_list("id", "opt") == [
        (3, 1),
        (2, 2),
        (1, None),
    ]


def test_between_expression_infers_bool_and_nullability(test_session):
    chain = dc.read_values(
        id=[1, 2, 3],
        a=[3, 10, 1],
        opt=[3, None, 10],
        output={"id": int, "a": int, "opt": int | None},
        session=test_session,
    )
    out = chain.mutate(
        in_range=C("a").between(1, 5),
        out_range=~C("a").between(1, 5),
        opt_range=C("opt").between(1, 5),
    )
    assert out.schema["in_range"] is bool
    assert out.schema["out_range"] is bool
    assert out.schema["opt_range"] == bool | None
    assert out.order_by("id").to_list("in_range", "out_range", "opt_range") == [
        (True, False, True),
        (False, True, None),
        (True, False, False),
    ]


def test_cast_optional_datetime_to_str_matches_required_format(test_session):
    dt = datetime(2025, 1, 2, 3, 4, 5)
    chain = dc.read_values(
        id=[1, 2],
        dt=[dt, dt],
        opt_dt=[dt, None],
        output={"id": int, "dt": datetime, "opt_dt": datetime | None},
        session=test_session,
    )
    out = chain.mutate(req=func.cast("dt", str), opt=func.cast("opt_dt", str))
    assert out.schema["opt"] == str | None
    assert out.order_by("id").to_list("req", "opt") == [
        ("2025-01-02 03:04:05", "2025-01-02 03:04:05"),
        ("2025-01-02 03:04:05", None),
    ]


def test_is_distinct_from_infers_non_optional_bool(test_session):
    chain = dc.read_values(
        id=[1, 2],
        opt=[1, None],
        output={"id": int, "opt": int | None},
        session=test_session,
    )
    out = chain.mutate(
        dist=C("opt").is_distinct_from(None),
        not_dist=C("opt").is_not_distinct_from(None),
    )
    assert out.schema["dist"] is bool
    assert out.schema["not_dist"] is bool
    assert out.order_by("id").to_list("dist", "not_dist") == [
        (True, False),
        (False, True),
    ]


def test_modulo_by_column_or_zero_infers_optional_while_nonzero_literal_stays_required(
    test_session,
):
    chain = dc.read_values(
        id=[1, 2],
        num=[7, 8],
        den=[0, 4],
        output={"id": int, "num": int, "den": int},
        session=test_session,
    )
    out = chain.mutate(
        mod_col=C("num") % C("den"),
        mod_zero=C("num") % 0,
        mod_lit=C("num") % 3,
    )
    assert out.schema["mod_col"] == int | None
    assert out.schema["mod_zero"] == int | None
    assert out.schema["mod_lit"] is int
    assert out.order_by("id").to_list("mod_col", "mod_zero", "mod_lit") == [
        (None, None, 1),
        (0, None, 2),
    ]


def test_window_over_rejects_unwindowed_aggregate_in_operand(test_session):
    chain = dc.read_values(
        x=[1, 2, 3],
        g=["a", "a", "b"],
        session=test_session,
    )
    w = func.window(partition_by="g", order_by="x")
    with pytest.raises(DataChainParamsError, match="aggregate"):
        chain.mutate(r=func.first(C("x") + func.avg("x")).over(w))
    with pytest.raises(DataChainParamsError, match="aggregate"):
        chain.mutate(r=func.sum(C("x") + func.avg("x")).over(w))


def test_reused_expression_across_different_schemas_does_not_leak_state(test_session):
    class _ReqM(DataModel):
        x: int

    class _OptM(DataModel):
        x: float

    arith = (C("a") + C("b")) * 2
    cond = func.ifelse(C("a") > 1, C("a") + C("b"), 0)
    in_expr = C("a").in_([1, 2])
    btw_expr = C("a").between(1, 2)
    nested = C("m.x") + 1

    int_chain = dc.read_values(
        id=[1, 2],
        a=[1, 3],
        b=[2, 4],
        m=[_ReqM(x=10), _ReqM(x=20)],
        output={"id": int, "a": int, "b": int, "m": _ReqM},
        session=test_session,
    )
    opt_chain = dc.read_values(
        id=[1, 2],
        a=[1.5, None],
        b=[2, 4],
        m=[_OptM(x=1.5), None],
        output={"id": int, "a": float | None, "b": int, "m": _OptM | None},
        session=test_session,
    )

    out1 = int_chain.mutate(
        r_arith=arith,
        r_cond=cond,
        r_in=in_expr,
        r_btw=btw_expr,
        r_nested=nested,
    )
    out2 = opt_chain.mutate(
        r_arith=arith,
        r_cond=cond,
        r_in=in_expr,
        r_btw=btw_expr,
        r_nested=nested,
    )
    out3 = int_chain.mutate(
        r_arith=arith,
        r_cond=cond,
        r_in=in_expr,
        r_btw=btw_expr,
        r_nested=nested,
    )

    for out in (out1, out3):
        assert out.schema["r_arith"] is int
        assert out.schema["r_cond"] is int
        assert out.schema["r_in"] is bool
        assert out.schema["r_btw"] is bool
        assert out.schema["r_nested"] is int
        assert out.order_by("id").to_list(
            "r_arith", "r_cond", "r_in", "r_btw", "r_nested"
        ) == [
            (6, 0, True, True, 11),
            (14, 7, False, False, 21),
        ]

    assert out2.schema["r_arith"] == float | None
    assert out2.schema["r_cond"] == float | None
    assert out2.schema["r_in"] == bool | None
    assert out2.schema["r_btw"] == bool | None
    assert out2.schema["r_nested"] == float | None
    assert out2.order_by("id").to_list(
        "r_arith", "r_cond", "r_in", "r_btw", "r_nested"
    ) == [
        (7.0, 3.5, False, True, 2.5),
        (None, 0.0, None, None, None),
    ]


def test_reusing_column_ref_after_type_change_uses_current_schema(test_session):
    q = dc.read_values(id=[1, 2], r=[42, 10], session=test_session)
    for col in (q.column("r"), q.c("r")):
        q2 = q.mutate(r=func.cast("r", str))
        out = q2.mutate(
            concat=col + col,
            hi=func.greatest(col, func.literal("2")),
        )
        assert out.schema["concat"] is str
        assert out.schema["hi"] is str
        assert out.order_by("id").to_list("concat", "hi") == [
            ("4242", "42"),
            ("1010", "2"),
        ]


def test_func_modulo_by_zero_or_variable_infers_optional_and_nonzero_stays_required(
    test_session,
):
    chain = dc.read_values(
        id=[1, 2],
        num=[7, 8],
        den=[0, 4],
        output={"id": int, "num": int, "den": int},
        session=test_session,
    )
    out = chain.mutate(
        mod_zero=func.greatest("num", 1) % 0,
        mod_col=func.greatest("num", 1) % C("den"),
        rmod_func=10 % func.greatest("den", 0),
        mod_lit=func.greatest("num", 1) % 3,
    )
    assert out.schema["mod_zero"] == int | None
    assert out.schema["mod_col"] == int | None
    assert out.schema["rmod_func"] == int | None
    assert out.schema["mod_lit"] is int
    assert out.order_by("id").to_list(
        "mod_zero", "mod_col", "rmod_func", "mod_lit"
    ) == [
        (None, None, None, 1),
        (None, 0, 2, 2),
    ]


def test_mixed_numeric_ifelse_matches_before_and_after_persist(test_session):
    chain = dc.read_values(x=[1, 2], session=test_session).mutate(
        lit=func.ifelse(C("x") == 1, 1, 2.5),
        col=func.case((C("x") == 1, C("x")), else_=2.5),
    )
    assert chain.schema["lit"] is float
    assert chain.schema["col"] is float
    assert chain.filter(func.cast("lit", str) == "1.0").to_values("x") == [1]
    assert chain.filter(func.cast("col", str) == "1.0").to_values("x") == [1]

    persisted = chain.persist()
    assert persisted.filter(func.cast("lit", str) == "1.0").to_values("x") == [1]
    assert persisted.filter(func.cast("col", str) == "1.0").to_values("x") == [1]
