"""User-scenario tests for expression nullability propagation and list widening."""

from datetime import UTC, datetime
from typing import Literal

import pytest
from pydantic import Field

import datachain as dc
from datachain import C, DataModel, func
from datachain.evals import pair_by
from datachain.lib.utils import DataChainParamsError
from tests.utils import skip_if_not_sqlite


class _Doc(DataModel):
    title: str = ""
    tags: list[str] = Field(default_factory=list)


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


def test_func_window_first_over_optional_model_and_list(test_session):
    chain = dc.read_values(
        id=[1, 2],
        g=[1, 1],
        doc=[None, _Doc(title="hello", tags=["x", "y"])],
        t=[[1], None],
        output={
            "id": int,
            "g": int,
            "doc": _Doc | None,
            "t": list[int] | None,
        },
        session=test_session,
    )
    w_asc = func.window(partition_by="g", order_by="id")
    w_desc = func.window(order_by=C("id").desc())
    out = chain.mutate(
        win_len=func.string.length(func.first("doc.title").over(w_asc)),
        tag_win_len=func.array.length(func.first("doc.tags").over(w_asc)),
        list_first=func.first("t").over(w_desc),
    )
    assert out.schema["win_len"] == int | None
    assert out.schema["tag_win_len"] == int | None
    assert out.schema["list_first"] == list[int] | None
    assert out.order_by("id").to_values("win_len") == [None, None]
    assert out.order_by("id").to_values("tag_win_len") in ([None, None], [0, 0])
    assert out.order_by("id").to_values("list_first") in ([None, None], [[], []])


def test_func_collect_preserves_element_nullability(test_session):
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


def test_group_by_nullable_arith_and_split_exprs(nullable_rows):
    expr_grouped = nullable_rows.group_by(
        n=func.count(), partition_by=C("id") + C("score")
    ).order_by("gr_0")
    assert expr_grouped.schema["gr_0"] == int | None
    assert sorted(
        expr_grouped.to_list("gr_0", "n"),
        key=lambda r: (r[0] is None, r[0]),
    ) == [(6, 1), (None, 1)]

    split_grouped = nullable_rows.filter(C("text").isnot(None)).group_by(
        n=func.count(), partition_by=func.string.split("text", " ")
    )
    assert split_grouped.schema["gr_0"] == list[str] | None
    assert split_grouped.to_list("gr_0", "n") == [(["a", "b"], 1)]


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


def test_unary_and_boolean_nullability(test_session):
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
            is_n=C("flag_opt").is_(None),
            is_not_n=C("flag_opt").isnot(None),
            dist=C("x").is_distinct_from(None),
            not_dist=C("x").is_not_distinct_from(None),
        )
        .save("unary_expr_nullability")
    )
    assert out.schema["neg_req"] is int
    assert out.schema["neg_opt"] == int | None
    assert out.schema["inv_req"] is bool
    assert out.schema["inv_opt"] == bool | None
    assert out.schema["inv_bool_req"] is bool
    assert out.schema["inv_bool_opt"] == bool | None
    assert out.schema["is_n"] is bool
    assert out.schema["is_not_n"] is bool
    assert out.schema["dist"] is bool
    assert out.schema["not_dist"] is bool
    assert out.order_by("id").to_list(
        "neg_req",
        "neg_opt",
        "inv_req",
        "inv_opt",
        "inv_bool_req",
        "inv_bool_opt",
        "is_n",
        "is_not_n",
        "dist",
        "not_dist",
    ) == [
        (-1, -5, True, False, False, False, False, True, True, False),
        (-2, -6, False, False, True, True, False, True, True, False),
        (-3, None, False, None, False, None, True, False, False, True),
    ]
    if test_session.catalog.warehouse.dialect.name != "clickhouse":
        in_out = out.mutate(in_none=C("id").in_([1, None]))
        assert in_out.schema["in_none"] == bool | None
        assert in_out.order_by("id").to_values("in_none") == [True, None, None]


def test_case_and_ifelse_branch_typing_and_null_literals(test_session):
    class _ModeModel(DataModel):
        mode: Literal["a", "b"]

    chain = dc.read_values(
        id=[1, 2],
        score=[10, 20],
        s1=["alpha", "gamma"],
        s2=["beta", "delta"],
        s3=["keep", "tail"],
        m=[_ModeModel(mode="a"), _ModeModel(mode="b")],
        session=test_session,
    )
    with pytest.raises(DataChainParamsError, match="same type"):
        chain.mutate(res=func.case((C("id") > 0, "ok"), else_=C("score")))

    out = chain.mutate(
        lit_str=func.ifelse(C("id") == 1, func.greatest("s1", "s2"), "z"),
        col_str=func.ifelse(C("id") == 1, func.greatest("s1", "s2"), C("s3")),
        mode_str=func.ifelse(C("id") == 1, C("m.mode"), "other"),
        none_first=func.ifelse(C("id") > 1, None, 1),
        case_none=func.case((C("id") > 1, None), else_=1),
        lit_none=func.ifelse(C("id") == 1, "ok", func.literal(None)),
        arith_none=C("score") + func.literal(None),
    ).save("case_ifelse_typing")
    assert out.schema["lit_str"] is str
    assert out.schema["col_str"] is str
    assert out.schema["mode_str"] is str
    assert out.schema["none_first"] == int | None
    assert out.schema["case_none"] == int | None
    assert out.schema["lit_none"] == str | None
    assert out.schema["arith_none"] == int | None
    assert out.order_by("id").to_list(
        "lit_str",
        "col_str",
        "mode_str",
        "none_first",
        "case_none",
        "lit_none",
        "arith_none",
    ) == [
        ("beta", "beta", "a", 1, 1, "ok", None),
        ("z", "tail", "other", None, None, None, None),
    ]


def test_func_get_element_over_non_optional_list_is_nullable(test_session):
    out = dc.read_values(
        id=[1, 2],
        words=[["hi"], []],
        nums=[[10], []],
        floats=[[1.5], []],
        output={
            "id": int,
            "words": list[str],
            "nums": list[int],
            "floats": list[float],
        },
        session=test_session,
    ).mutate(
        w0=func.array.get_element("words", 0),
        n0=func.array.get_element("nums", 0),
        f0=func.array.get_element("floats", 0),
    )
    assert out.schema["w0"] == str | None
    assert out.schema["n0"] == int | None
    assert out.schema["f0"] == float | None
    out.save("get_element_non_optional_list")
    reloaded = dc.read_dataset("get_element_non_optional_list", session=test_session)
    assert reloaded.order_by("id").to_list("w0", "n0", "f0") == [
        ("hi", 10, 1.5),
        (None, None, None),
    ]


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
    assert out.schema["y_int"] == int | None
    assert out.schema["y_nested"] == int | None
    assert out.order_by("id").to_list("y_int", "y_nested") == [(2, 11), (None, None)]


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
    assert grouped.schema["best_l"] == list[int] | None
    assert grouped.schema["best_d"] == dict[str, int] | None
    assert grouped.to_list("best_l", "best_d") in ([([], {})], [(None, None)])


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
    assert out.order_by("id").to_list("rhs", "lhs") == [(48, 48), (36, 36)]


def test_window_rejects_unwindowed_aggregate_in_operand(test_session):
    with pytest.raises(DataChainParamsError, match="aggregate"):
        func.lag(C("x") + func.sum("x"))
    with pytest.raises(DataChainParamsError, match="aggregate"):
        func.lag(func.sum("x") + C("x"))
    with pytest.raises(DataChainParamsError, match="aggregate"):
        func.lag("x", default=C("x") + func.sum("x"))

    chain = dc.read_values(x=[1, 2, 3], g=["a", "a", "b"], session=test_session)
    w = func.window(partition_by="g", order_by="x")
    with pytest.raises(DataChainParamsError, match="aggregate"):
        chain.mutate(r=func.first(C("x") + func.avg("x")).over(w))
    with pytest.raises(DataChainParamsError, match="aggregate"):
        chain.mutate(r=func.sum(C("x") + func.avg("x")).over(w))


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


def test_between_expression_infers_bool_and_nullability(test_session):
    chain = dc.read_values(
        id=[1, 2, 3],
        a=[3, 10, 1],
        opt=[3, None, 10],
        b=[True, False, True],
        b1=[False, True, True],
        b2=[True, True, True],
        output={
            "id": int,
            "a": int,
            "opt": int | None,
            "b": bool,
            "b1": bool,
            "b2": bool,
        },
        session=test_session,
    )
    out = chain.mutate(
        in_range=C("a").between(1, 5),
        out_range=~C("a").between(1, 5),
        opt_range=C("opt").between(1, 5),
        bool_btw=C("b").between(C("b1"), C("b2")),
        bool_nbtw=~C("b").between(C("b1"), C("b2")),
    )
    assert out.schema["in_range"] is bool
    assert out.schema["out_range"] is bool
    assert out.schema["opt_range"] == bool | None
    assert out.schema["bool_btw"] is bool
    assert out.schema["bool_nbtw"] is bool
    assert out.order_by("id").to_list(
        "in_range", "out_range", "opt_range", "bool_btw", "bool_nbtw"
    ) == [
        (True, False, True, True, False),
        (False, True, None, False, True),
        (True, False, False, True, False),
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


def test_modulo_by_zero_or_variable_infers_optional_and_nonzero_stays_required(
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
        col_mod_col=C("num") % C("den"),
        col_mod_zero=C("num") % 0,
        col_mod_lit=C("num") % 3,
        fn_mod_zero=func.greatest("num", 1) % 0,
        fn_mod_col=func.greatest("num", 1) % C("den"),
        rmod_func=10 % func.greatest("den", 0),
        fn_mod_lit=func.greatest("num", 1) % 3,
    )
    for col in (
        "col_mod_col",
        "col_mod_zero",
        "fn_mod_zero",
        "fn_mod_col",
        "rmod_func",
    ):
        assert out.schema[col] == int | None
    assert out.schema["col_mod_lit"] is int
    assert out.schema["fn_mod_lit"] is int
    assert out.order_by("id").to_list(
        "col_mod_col",
        "col_mod_zero",
        "col_mod_lit",
        "fn_mod_zero",
        "fn_mod_col",
        "rmod_func",
        "fn_mod_lit",
    ) == [
        (None, None, 1, None, None, None, 1),
        (0, None, 2, None, 0, 2, 2),
    ]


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
    exprs = {
        "r_arith": arith,
        "r_cond": cond,
        "r_in": in_expr,
        "r_btw": btw_expr,
        "r_nested": nested,
    }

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

    out1 = int_chain.mutate(**exprs)
    out2 = opt_chain.mutate(**exprs)
    out3 = int_chain.mutate(**exprs)

    for out in (out1, out3):
        assert out.schema["r_arith"] is int
        assert out.schema["r_cond"] is int
        assert out.schema["r_in"] is bool
        assert out.schema["r_btw"] is bool
        assert out.schema["r_nested"] is int
        assert out.order_by("id").to_list(*exprs) == [
            (6, 0, True, True, 11),
            (14, 7, False, False, 21),
        ]

    assert out2.schema["r_arith"] == float | None
    assert out2.schema["r_cond"] == float | None
    assert out2.schema["r_in"] == bool | None
    assert out2.schema["r_btw"] == bool | None
    assert out2.schema["r_nested"] == float | None
    assert out2.order_by("id").to_list(*exprs) == [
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

    qs = dc.read_values(id=[1, 2], r=["42", "10"], session=test_session)
    rs = qs.column("r")
    qs2 = qs.mutate(r=func.cast("r", int))
    assert qs2.mutate(k=func.ifelse(C.r == 42, rs + rs, rs)).order_by("id").to_values(
        "k"
    ) == [84, 10]
    assert qs2.mutate(k=rs + rs + rs).order_by("id").to_values("k") == [126, 30]


def test_mixed_numeric_conditionals_match_before_and_after_persist(test_session):
    chain = dc.read_values(x=[1, 2], session=test_session).mutate(
        lit=func.ifelse(C("x") == 1, 1, 2.5),
        col=func.case((C("x") == 1, C("x")), else_=2.5),
    )
    assert chain.schema["lit"] is float
    assert chain.schema["col"] is float
    persisted = chain.persist()
    assert chain.order_by("x").to_list("lit", "col") == [(1.0, 1.0), (2.5, 2.5)]
    assert persisted.order_by("x").to_list("lit", "col") == [(1.0, 1.0), (2.5, 2.5)]
    for col_name in ("lit", "col"):
        before_strs = (
            chain.mutate(s=func.cast(col_name, str)).order_by("x").to_values("s")
        )
        after_strs = (
            persisted.mutate(s=func.cast(col_name, str)).order_by("x").to_values("s")
        )
        assert before_strs == after_strs

    q_null = dc.read_values(
        id=[1, 2],
        x=[1, None],
        output={"id": int, "x": int | None},
        session=test_session,
    )
    res_null = q_null.mutate(v=func.ifelse(C.id == 2, C.x + 1, 1.5))
    assert res_null.order_by("id").to_list("id", "v") == [(1, 1.5), (2, None)]
    assert res_null.persist().order_by("id").to_list("id", "v") == [(1, 1.5), (2, None)]

    q_mix = dc.read_values(x=[1, 2, 3], y=[2.5, 1.5, 1.5], session=test_session)
    for fn, expected_vals in (
        (func.greatest, [2.5, 2.0, 3.0]),
        (func.least, [1.0, 1.5, 1.5]),
    ):
        mutated = q_mix.mutate(k=fn("x", "y"))
        mut_persisted = mutated.persist()
        assert mutated.order_by("x").to_values("k") == expected_vals
        assert mut_persisted.order_by("x").to_values("k") == expected_vals
        assert mutated.mutate(s=func.cast("k", str)).order_by("x").to_values(
            "s"
        ) == mut_persisted.mutate(s=func.cast("k", str)).order_by("x").to_values("s")


def test_lag_default_under_optional_model(test_session):
    class _OptM(DataModel):
        a: int
        b: int | None = None

    chain = dc.read_values(
        i=[1, 2, 3],
        opt_m=[_OptM(a=10), None, _OptM(a=30)],
        output={"i": int, "opt_m": _OptM | None},
        session=test_session,
    )
    out = chain.mutate(
        opt_m__b=func.lag("i", 1, C("opt_m.a")).over(func.window(order_by="i")),
    )
    assert out.order_by("i").to_values("opt_m") == [
        _OptM(a=10, b=10),
        None,
        _OptM(a=30, b=2),
    ]


@skip_if_not_sqlite
def test_duckdb_nocase_filter_and_merge(test_session):
    chain = dc.read_values(i=[1, 2, 3], s=["A", "b", "a"], session=test_session)
    out = chain.mutate(ci=C("s").collate("NOCASE") == "a")
    assert out.order_by("i").to_values("ci") == [True, False, True]
    assert sorted(chain.filter(C("s").collate("NOCASE") == "a").to_values("i")) == [
        1,
        3,
    ]
    right = dc.read_values(k=["a"], rv=[99], session=test_session)
    merged = chain.merge(
        right,
        on=chain.c("s").collate("NOCASE"),
        right_on=right.c("k").collate("NOCASE"),
        inner=True,
    )
    assert sorted(merged.to_values("i")) == [1, 3]


def test_bitwise_funcs_allowed_as_scalars_in_group_runs_and_pair_by(test_session):
    chain = dc.read_values(
        g=["a", "a", "a"],
        t=[1, 2, 3],
        flags=[1, 3, 2],
        u=["u1", "u2", "u3"],
        session=test_session,
    )
    assert chain.group_runs(func.bit_and("flags", 1) == 1, time="t").to_list() == [
        (1, 2, 1, 2)
    ]
    assert chain.group_runs((func.cast("flags", int) & 1) == 1, time="t").to_list() == [
        (1, 2, 1, 2)
    ]
    assert chain.group_runs(
        C("flags") > 0, time="t", total=func.sum(func.bit_and("flags", 1))
    ).to_list() == [(1, 3, 2, 3, 2)]
    with pytest.raises(DataChainParamsError, match="aggregate"):
        chain.group_runs(
            C("flags") > 0, time="t", bad=func.bit_and("flags", 1)
        ).to_list()

    paired = pair_by(chain, "g", score=func.bit_and("flags", 3), value="u")
    assert paired.to_list("g", "high", "low") == [("a", "u2", "u1")]


def test_pair_by_nested_conditional_and_nullable_array_element_score(test_session):
    chain = dc.read_values(
        g=["a", "a", "a"],
        i=[1, 2, 3],
        j=[10, 0, 5],
        k=[4, 5, 6],
        arr=[[1, 2], [], [3]],
        u=["u1", "u2", "u3"],
        session=test_session,
    )
    nested_score = func.ifelse(C("j") > 0, func.ifelse(C("i") > 1, 1, 1.5) + 1, C("k"))
    paired_nested = pair_by(chain, "g", score=nested_score, value="u")
    assert paired_nested.to_list("g", "high", "low") == [("a", "u2", "u3")]

    arr_score = func.ifelse(C("j") > 0, func.array.get_element("arr", 0), 1.5)
    paired_arr = pair_by(chain, "g", score=arr_score, value="u")
    assert paired_arr.to_list("g", "high", "low") == [("a", "u3", "u1")]


def test_modulo_by_zero_returns_none(test_session):
    chain = dc.read_values(
        id=[1, 2], x=[7, 8], den=[0, 3], session=test_session
    ).mutate(
        m_lit=C("x") % 0,
        m_col=C("x") % C("den"),
        m_func=func.greatest("x", 1) % C("den"),
    )
    assert chain.order_by("id").to_list("m_lit", "m_col", "m_func") == [
        (None, None, None),
        (None, 2, 2),
    ]
    reloaded = chain.save("mod_zero_null_out")
    assert reloaded.order_by("id").to_list("m_lit", "m_col", "m_func") == [
        (None, None, None),
        (None, 2, 2),
    ]


def test_between_zero_offset_window_and_optional_datetime_cast(test_session):
    from datetime import datetime

    class _Box(DataModel):
        x: int

    chain = dc.read_values(
        id=[1, 2, 3, 4],
        s=["a", "b", "c", "d"],
        b=[_Box(x=10), _Box(x=20), None, _Box(x=40)],
        dt=[datetime(2026, 1, 1, tzinfo=UTC), None, None, None],
        output={"id": int, "s": str, "b": _Box | None, "dt": datetime | None},
        session=test_session,
    )
    assert chain.filter(C("id").between(2, 3)).order_by("id").to_values("id") == [2, 3]
    assert chain.filter(C("s").between("b", "c")).order_by("id").to_values("id") == [
        2,
        3,
    ]
    with_between = chain.mutate(in_rng=C("id").between(2, 3))
    assert with_between.order_by("id").to_values("in_rng") == [
        False,
        True,
        True,
        False,
    ]

    w = func.window(order_by="id")
    win = chain.mutate(
        lag0=func.lag("id", 0).over(w),
        lead0=func.lead("id", 0).over(w),
    )
    assert win.schema["lag0"] is int
    assert win.schema["lead0"] is int
    assert win.order_by("id").to_list("lag0", "lead0") == [
        (1, 1),
        (2, 2),
        (3, 3),
        (4, 4),
    ]
    assert chain.mutate(b__x=func.lag("id", 0).over(w)).order_by("id").to_values(
        "b"
    ) == [_Box(x=1), _Box(x=2), None, _Box(x=4)]

    casted = chain.mutate(dt_str=func.cast("dt", str))
    assert casted.schema["dt_str"] == str | None
    vals = casted.order_by("id").to_values("dt_str")
    assert vals[0] is not None and "2026-01-01" in vals[0]
    assert vals[1:] == [None, None, None]


@pytest.mark.parametrize(
    "score",
    [
        func.ifelse(C.points >= 0, C.points, func.array.contains("weights", 0.2)),
        C.points + func.string.length("name") * 2,
        C.points + func.cast(func.string.length("name") * 0.1, int),
        func.case((C.points > 0.5, C.points), else_=0),
    ],
    ids=["fallback", "bonus", "rounded-bonus", "threshold"],
)
def test_pair_by_preserves_one_point_lead_for_large_scores(test_session, score):
    # Converting these adjacent scores to floats would turn the lead into a tie.
    entries = dc.read_values(
        batch=["a", "a"],
        points=[2**53, 2**53 + 1],
        weights=[[0.1], [0.2]],
        name=["lo", "hi"],
        session=test_session,
    )
    pairs = pair_by(entries, "batch", score=score, value="name")
    assert pairs.to_list("high", "low", "margin") == [("hi", "lo", 1.0)]


@pytest.mark.parametrize(
    ("score", "margin"),
    [
        (C.votes, 2),
        (func.cast("rating", float), 1.5),
        (func.case((C.votes > 2, C.rating_value), else_=0), 2.5),
        (func.least(func.cast("votes", float), 2.5), 1.5),
        (func.least("votes", 1.5), 0.5),
    ],
    ids=["column", "cast", "conditional", "capped-float", "capped-integer"],
)
def test_pair_by_keeps_exact_score_margin(test_session, score, margin):
    entries = dc.read_values(
        batch=["a", "a"],
        votes=[1, 3],
        rating=["1.5", "3.0"],
        rating_value=[2.5, 2.5],
        name=["hi", "hello"],
        session=test_session,
    )
    kept = pair_by(entries, "batch", score=score, value="name", min_margin=margin)
    assert kept.to_list("high", "low", "margin") == [("hello", "hi", margin)]
    assert pair_by(
        entries, "batch", score=score, value="name", min_margin=margin + 0.25
    ).empty


def test_save_whole_degrees_from_optional_temperatures(test_session):
    readings = dc.read_values(
        hour=[1, 2, 3], temperature=[1.8, -1.8, None], session=test_session
    )
    readings.mutate(degrees=func.cast("temperature", int)).save("weather")
    weather = dc.read_dataset("weather", session=test_session)
    assert weather.order_by("hour").to_values("degrees") == [1, -1, None]


def test_save_fractional_rates_after_missing_month(test_session):
    rates = [None, 1, 2.75]
    plans = dc.read_values(plan=["standard"], session=test_session)
    plans.mutate(
        current=func.array.get_element(rates, -1), history=func.array.slice(rates, 0)
    ).save("rates")
    saved = dc.read_dataset("rates", session=test_session)
    assert saved.to_list("current", "history") == [(2.75, [None, 1.0, 2.75])]
