from collections.abc import Callable
from typing import Any, List, Union  # noqa: UP035

import pytest
from pydantic import BaseModel

import datachain as dc
from datachain import C, DataModel, File, func, llm
from datachain.data_storage.sqlite import SQLiteWarehouse
from datachain.lib.signal_schema import SignalResolvingError
from datachain.lib.udf import BindContext, BoundSpec, Mapper
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.llm import engine as llm_engine
from datachain.query.dataset import UDFStep
from tests.llm_fakes import FakeLiteLLM


class Verdict(BaseModel):
    passed: bool
    note: str
    error: str | None = None


class Payload(BaseModel):
    text: str


class EmptyModel(DataModel):
    pass


class CountingBoundSpec(BoundSpec):
    def __init__(self, col: str, calls: list[str]) -> None:
        self._col = col
        self._calls = calls

    def input_columns(self) -> list[str]:
        return [self._col]

    @property
    def output_count(self) -> int:
        return 1

    def bind(self, ctx: BindContext) -> Callable[[str], str]:
        calls = self._calls

        def _run(val: str) -> str:
            calls.append(val)
            return f"bound:{val}"

        return _run


class MultiOutputBoundSpec(BoundSpec):
    def input_columns(self) -> list[str]:
        return ["x"]

    @property
    def output_count(self) -> int:
        return 2

    def bind(self, ctx: BindContext) -> Callable[[int], tuple[int, int]]:
        return lambda x: (x, x)


class PrefixMapper(Mapper):
    def __init__(self, calls: list[str]) -> None:
        super().__init__()
        self._calls = calls

    def process(self, x: str) -> str:
        self._calls.append(x)
        return f"m:{x}"


def _udf_step_count(chain: dc.DataChain) -> int:
    return sum(isinstance(s, UDFStep) for s in chain._query.steps)


def _scalar_fill_fn(calls: list[int], scale: int | None) -> Callable[..., Any]:
    def int_fn(x: int) -> int:
        calls.append(x)
        return x * scale  # type: ignore[operator]

    def str_fn(x: int) -> str:
        calls.append(x)
        return f"updated-{x}"

    return str_fn if scale is None else int_fn


def test_fill_map_scalar_cases(test_session):
    cases = [
        (
            {"x": [1, 2, 3, 4], "score": [100, None, 300, None]},
            None,
            "score",
            10,
            [(1, 100), (2, 20), (3, 300), (4, 40)],
            [2, 4],
        ),
        ({"x": [1, 2, 3]}, None, "doubled", 2, [(1, 2), (2, 4), (3, 6)], [1, 2, 3]),
        (
            {"x": [1, 2, 3, 4], "val": [10, 1, None, 20]},
            C("val") > 5,
            "bonus",
            100,
            [(1, 100), (2, None), (3, None), (4, 400)],
            [1, 4],
        ),
        (
            {
                "x": [1, 2, 3, 4],
                "flag": [True, False, None, True],
                "tag": ["old-1", "old-2", "old-3", None],
            },
            C("flag") == True,  # noqa: E712
            "tag",
            None,
            [(1, "updated-1"), (2, "old-2"), (3, "old-3"), (4, "updated-4")],
            [1, 4],
        ),
    ]
    for values, where, target, scale, expected, expected_calls in cases:
        calls: list[int] = []
        res = dc.read_values(**values, session=test_session).fill_map(
            where=where, **{target: _scalar_fill_fn(calls, scale)}
        )
        assert sorted(res.to_list("x", target)) == expected
        assert sorted(calls) == expected_calls


def test_fill_map_optional_datamodel_default_and_where_recompute(test_session):
    calls: list[int] = []

    def judge(id: int) -> Verdict:
        calls.append(id)
        return Verdict(passed=True, note=f"fresh-{id}", error=None)

    ok = Verdict(passed=True, note="cached-ok", error=None)
    errored = Verdict(passed=False, note="failed", error="rate_limit")
    base = dc.read_values(
        id=[1, 2, 3], verdict=[ok, None, errored], session=test_session
    )

    res_default = base.fill_map(verdict=judge)
    assert sorted(res_default.to_list("id", "verdict"), key=lambda r: r[0]) == [
        (1, ok),
        (2, Verdict(passed=True, note="fresh-2", error=None)),
        (3, errored),
    ]
    assert calls == [2]

    calls.clear()
    res_where = base.fill_map(
        where=func.or_(func.isnone("verdict"), func.not_(func.isnone("verdict.error"))),
        verdict=judge,
    )
    assert sorted(res_where.to_list("id", "verdict"), key=lambda r: r[0]) == [
        (1, ok),
        (2, Verdict(passed=True, note="fresh-2", error=None)),
        (3, Verdict(passed=True, note="fresh-3", error=None)),
    ]
    assert sorted(calls) == [2, 3]


def test_fill_map_single_pass_upstream_runs_once_per_row(test_session):
    upstream_calls: list[int] = []
    fill_calls: list[int] = []

    def upstream(x: int) -> int:
        upstream_calls.append(x)
        return x + 1

    def fill(derived: int) -> int:
        fill_calls.append(derived)
        return derived * 10

    for where, expected, expected_fill_calls in [
        (None, [(1, 2, 50), (2, 3, 30), (3, 4, 70), (4, 5, 50)], [3, 5]),
        (C("flag") == True, [(1, 2, 20), (2, 3, None), (3, 4, 70), (4, 5, None)], [2]),  # noqa: E712
    ]:
        upstream_calls.clear()
        fill_calls.clear()
        chain = (
            dc.read_values(
                x=[1, 2, 3, 4],
                flag=[True, False, None, False],
                score=[50, None, 70, None],
                session=test_session,
            )
            .map(derived=upstream)
            .fill_map(where=where, score=fill)
        )
        assert sorted(chain.to_list("x", "derived", "score")) == expected
        assert sorted(upstream_calls) == [1, 2, 3, 4]
        assert sorted(fill_calls) == expected_fill_calls


def test_fill_map_with_llm_spec(test_session, monkeypatch):
    fake = FakeLiteLLM()
    fake.text_response = "reply-for-b"
    monkeypatch.setattr(llm_engine, "_litellm", lambda: fake)

    res = dc.read_values(
        id=[1, 2, 3],
        text=["alpha", "beta", "gamma"],
        summary=["cached-alpha", None, "cached-gamma"],
        session=test_session,
    ).fill_map(summary=llm.complete("text", prompt="Summarize.", llm="test/model"))

    assert sorted(res.to_list("id", "summary")) == [
        (1, "cached-alpha"),
        (2, "reply-for-b"),
        (3, "cached-gamma"),
    ]
    assert len(fake.calls) == 1


def test_fill_map_multiple_signals_and_mapper_subclass(test_session):
    mapper_calls: list[str] = []
    seen_names: list[list[str]] = []
    fn_calls: list[int] = []

    class InspectPrefixMapper(PrefixMapper):
        def process(self, x: str) -> str:
            seen_names.append(list(self.signal_names))
            return super().process(x)

    def calc(n: int) -> int:
        fn_calls.append(n)
        return n * 3

    res = dc.read_values(
        n=[1, 2, 3],
        x=["a", "b", "c"],
        prefixed=["keep-a", None, "keep-c"],
        tripled=[None, 20, None],
        session=test_session,
    ).fill_map(prefixed=InspectPrefixMapper(mapper_calls), tripled=calc)

    assert sorted(res.to_list("n", "prefixed", "tripled")) == [
        (1, "keep-a", 3),
        (2, "m:b", 20),
        (3, "keep-c", 9),
    ]
    assert mapper_calls == ["b"]
    assert seen_names == [["prefixed"]]
    assert sorted(fn_calls) == [1, 3]


def test_fill_map_temp_columns_absent_and_collision_safe(test_session):
    res = dc.read_values(
        x=[1, 2],
        _score=[None, 20],
        _DC_FILL_0=["k1", "k2"],
        session=test_session,
    ).fill_map(where=func.isnone("_score"), _score=lambda x: x * 5)

    assert [k for k in res.signals_schema.values if k != "sys"] == [
        "x",
        "_score",
        "_DC_FILL_0",
    ]
    assert sorted(res.to_list("x", "_score", "_DC_FILL_0")) == [
        (1, 5, "k1"),
        (2, 20, "k2"),
    ]


def test_fill_map_schema_order_unannotated_empty_and_reserved_name(test_session):
    def make_empty(z: int) -> EmptyModel:
        return EmptyModel()

    def inc(z: int) -> int:
        return z + 1

    chain = dc.read_values(
        z=[1, 2], score=[None, 2.5], a=["x", "y"], session=test_session
    )
    res = chain.fill_map(score=lambda z: z * 1.5, params=inc)
    assert res.signals_schema.values["score"] == (float | None)
    assert [k for k in res.signals_schema.values if k != "sys"] == [
        "z",
        "score",
        "a",
        "params",
    ]
    assert sorted(res.to_list()) == [(1, 1.5, "x", 2), (2, 2.5, "y", 3)]

    res_empty = chain.fill_map(where=C("z") == 1, empty=make_empty)
    assert sorted(res_empty.to_list("z", "empty"), key=lambda r: r[0]) == [
        (1, EmptyModel()),
        (2, None),
    ]


def test_fill_map_preserves_optional_list_and_typing_compat(test_session):
    def make_list(x: int) -> list[int] | None:
        return [x]

    def make_typing_list(x: int) -> List[int]:  # noqa: UP006
        return [x]

    is_sqlite = isinstance(test_session.catalog.warehouse, SQLiteWarehouse)
    for fn in (make_list, make_typing_list):
        base = dc.read_values(x=[1, 2], a=[[10], None], session=test_session)
        res_where = base.fill_map(where=C("x") == 2, a=fn)
        assert res_where.signals_schema.values["a"] == (list[int] | None)
        assert sorted(res_where.to_list("x", "a")) == [(1, [10]), (2, [2])]

        res = base.fill_map(a=fn)
        assert res.signals_schema.values["a"] == (list[int] | None)
        # ClickHouse stores Array(T) without Nullable, coercing None -> [].
        expected = [(1, [10]), (2, [2])] if is_sqlite else [(1, [10]), (2, [])]
        assert sorted(res.to_list("x", "a")) == expected


def test_fill_map_setup_collision_mask_and_passthrough(test_session):
    for setup_kw in ({"_dc_fill_0": lambda: False}, {"y": lambda: 99}):
        c = (
            dc.read_values(x=[1, 2], y=[None, 2], session=test_session)
            .setup(**setup_kw)
            .fill_map(y=lambda x: x * 10)
        )
        assert sorted(c.to_list("x", "y")) == [(1, 10), (2, 2)]


def test_fill_map_skipped_row_does_not_prefetch_missing_file(test_session, tmp_path):
    missing = File(source=tmp_path.as_uri(), path="does_not_exist.txt")

    def read_file(file: File) -> int:
        return len(file.read())

    for prefetch in (None, 2):
        chain = dc.read_values(file=[missing], y=[1], session=test_session)
        if prefetch is not None:
            chain = chain.settings(prefetch=prefetch)
        assert chain.fill_map(y=read_file).to_list("y") == [(1,)]


def test_fill_map_protects_delta_keys(test_session):
    dc.read_values(id=[1, 2], val=["a", "b"], session=test_session).save("delta_src")
    ds_res = dc.read_dataset(
        "delta_src",
        delta=True,
        delta_on="id",
        delta_result_on="rid",
        session=test_session,
    )
    with pytest.raises(DataChainParamsError, match="can't change delta key"):
        ds_res.fill_map(rid=lambda id: id + 100)

    ds_key = dc.read_dataset(
        "delta_src", delta=True, delta_on="id", session=test_session
    )
    with pytest.raises(DataChainParamsError, match="can't change delta key"):
        ds_key.fill_map(where=C("id") > 0, id=lambda id: id + 100)


def test_fill_map_hash_distinguishes_swapped_outputs(test_session):
    def f(x: int) -> int:
        return x + 1

    def g(x: int) -> int:
        return x * 10

    base = dc.read_values(x=[1, 2], session=test_session)
    c1, c2 = (
        base.fill_map(where=C("x") > 0, a=f, b=g),
        base.fill_map(where=C("x") > 0, b=f, a=g),
    )
    udf1 = next(s for s in reversed(c1._query.steps) if isinstance(s, UDFStep))
    udf2 = next(s for s in reversed(c2._query.steps) if isinstance(s, UDFStep))
    assert udf1.udf.inner.hash() != udf2.udf.inner.hash()


def test_fill_map_exitstack_teardown_on_setup_failure(test_session):
    events: list[str] = []

    class TrackingMapper(Mapper):
        def __init__(self, tag: str, fail: bool = False) -> None:
            super().__init__()
            self.tag, self.fail = tag, fail

        def setup(self) -> None:
            events.append(f"{self.tag}_setup")
            if self.fail:
                raise RuntimeError("boom")

        def teardown(self) -> None:
            events.append(f"{self.tag}_teardown")

        def process(self, x: int) -> int:
            return x

    c = dc.read_values(x=[1, 2], a=[None, 10], b=[None, 20], session=test_session)
    with pytest.raises(RuntimeError, match="boom"):
        c.fill_map(
            a=TrackingMapper("first"), b=TrackingMapper("second", fail=True)
        ).to_list("a", "b")
    assert events == ["first_setup", "second_setup", "first_teardown"]


def test_fill_map_validation_errors(test_session):
    def bad_ret(x: int) -> str:
        return str(x)

    def bad_param(x: str) -> int:
        return len(x)

    chain = dc.read_values(x=[1, 2], y=[10, None], session=test_session)
    cases = [
        ({}, DataChainParamsError, "at least one named signal"),
        ({"where": True, "y": lambda x: x}, DataChainParamsError, "ColumnExpr or Func"),
        ({"y": 123}, DataChainParamsError, "is not callable"),
        ({"y": bad_ret}, DataChainParamsError, "incompatible with callable return"),
        (
            {"y": MultiOutputBoundSpec()},
            DataChainParamsError,
            "only supports one output",
        ),
        ({"where": C("x") > 0, "y": bad_param}, SignalResolvingError, "types mismatch"),
        (
            {"where": C("x") > 0, "sys": lambda x: x},
            DataChainParamsError,
            "system signal",
        ),
    ]
    for kwargs, exc, match in cases:
        with pytest.raises(exc, match=match):
            chain.fill_map(**kwargs)


def test_fill_map_bound_spec_dotted_self_and_sibling(test_session):
    class RetryVerdictSpec(BoundSpec):
        def __init__(self, col: str, seen: list[str | None]) -> None:
            self._col, self._seen = col, seen

        def input_columns(self) -> list[str]:
            return [self._col]

        @property
        def output_count(self) -> int:
            return 1

        def bind(self, ctx: BindContext) -> Callable[[str | None], Verdict]:
            def _run(note: str | None) -> Verdict:
                self._seen.append(note)
                return Verdict(passed=True, note=f"fixed:{note}")

            return _run

    self_seen: list[str | None] = []
    bound_calls: list[str] = []
    v1, v3 = Verdict(passed=False, note="bad-1"), Verdict(passed=True, note="ok-3")
    base = dc.read_values(
        id=[1, 2, 3],
        payload=[Payload(text="a"), Payload(text="b"), Payload(text="c")],
        label=["existing-a", None, "existing-c"],
        verdict=[v1, None, v3],
        session=test_session,
    )
    res_bound = base.fill_map(label=CountingBoundSpec("payload.text", bound_calls))
    assert sorted(res_bound.to_list("id", "label")) == [
        (1, "existing-a"),
        (2, "bound:b"),
        (3, "existing-c"),
    ]
    assert bound_calls == ["b"]

    res_self = base.fill_map(
        where=C("id") == 1, verdict=RetryVerdictSpec("verdict.note", self_seen)
    )
    assert sorted(res_self.to_list("id", "verdict"), key=lambda r: r[0]) == [
        (1, Verdict(passed=True, note="fixed:bad-1")),
        (2, None),
        (3, v3),
    ]
    assert self_seen == ["bad-1"]

    def make_verdict(id: int) -> Verdict:
        return Verdict(passed=True, note=f"v{id}")

    sib_calls: list[str] = []
    res_sib = base.fill_map(
        verdict=make_verdict, summary=CountingBoundSpec("verdict.note", sib_calls)
    )
    assert sorted(res_sib.to_list("id", "verdict", "summary"), key=lambda r: r[0]) == [
        (1, v1, "bound:bad-1"),
        (2, Verdict(passed=True, note="v2"), "bound:v2"),
        (3, v3, "bound:ok-3"),
    ]
    assert sorted(sib_calls) == ["bad-1", "ok-3", "v2"]

    sib_new_calls: list[str] = []
    res_new_sib = dc.read_values(id=[1, 2], session=test_session).fill_map(
        where=C("id") == 1,
        v=make_verdict,
        summary=CountingBoundSpec("v.note", sib_new_calls),
    )
    assert sorted(res_new_sib.to_list("id", "summary")) == [(1, "bound:v1"), (2, None)]
    assert sib_new_calls == ["v1"]


def test_fill_map_union_type_order_and_single_new_column_validation(test_session):
    def fix_union(id: int) -> Union[str, int]:  # noqa: UP007
        return f"u-{id}"

    def fix_nested(id: int) -> list[Union[str, int]]:  # noqa: UP007
        return [id]

    chain = dc.read_values(
        id=[1, 2],
        u=[10, "twenty"],
        items=[[1, "a"], None],
        output={"id": int, "u": int | str, "items": list[int | str] | None},
        session=test_session,
    )
    res_u = chain.fill_map(where=C("id") == 1, u=fix_union)
    assert sorted(res_u.to_list("id", "u"), key=lambda r: r[0]) == [
        (1, "u-1"),
        (2, "twenty"),
    ]
    res_items = chain.fill_map(items=fix_nested)
    assert sorted(res_items.to_list("id", "items")) == [(1, [1, "a"]), (2, [2])]

    def ret_tuple(id: int) -> tuple[int, int]:
        return id, id * 2

    with pytest.raises(DataChainParamsError, match="Use \\.map\\("):
        chain.fill_map(new_multi=MultiOutputBoundSpec())
    with pytest.raises(DataChainParamsError, match="returns a tuple of 2 values"):
        chain.fill_map(new_tuple=ret_tuple)
    for bad_name in ("", " ", " bad", "a.b", "a__b"):
        with pytest.raises(DataChainParamsError, match="Invalid target signal name"):
            chain.fill_map(**{bad_name: lambda id: id})


def test_fillna_col_defaults_scalars_filter_and_group_by_zero_udf(test_session):
    chain = dc.read_values(
        id=[1, 2, 3, 4],
        n=[10, None, 30, 40],
        score=[1.5, None, 3.5, 2.0],
        tag=["a", None, "c", None],
        ok=[True, None, False, True],
        session=test_session,
    )
    filled = chain.fillna(n=0, score=0.5, tag="unknown", ok=False)
    assert _udf_step_count(filled) == _udf_step_count(chain)
    for col, typ in (("n", int), ("score", float), ("tag", str), ("ok", bool)):
        assert filled.signals_schema.values[col] is typ
    assert sorted(filled.to_list("id", "n", "score", "tag", "ok")) == [
        (1, 10, 1.5, "a", True),
        (2, 0, 0.5, "unknown", False),
        (3, 30, 3.5, "c", False),
        (4, 40, 2.0, "unknown", True),
    ]
    assert sorted(filled.filter(C("score") >= 2.0).to_list("tag", "score")) == [
        ("c", 3.5),
        ("unknown", 2.0),
    ]
    grouped = filled.group_by(total=func.sum("score"), partition_by="tag")
    assert sorted(grouped.to_list("tag", "total")) == [
        ("a", 1.5),
        ("c", 3.5),
        ("unknown", 2.5),
    ]


def test_fillna_positional_value_and_mixed(test_session):
    chain = dc.read_values(
        a=[1, None],
        b=[None, 2],
        f=[1.5, None],
        s=["x", None],
        flag=[True, None],
        session=test_session,
    )
    res_int = chain.fillna(0)
    assert res_int.order_by("a").to_list("a", "b", "f", "s", "flag") == [
        (0, 2, None, None, None),
        (1, 0, 1.5, "x", True),
    ]
    assert res_int.signals_schema.values["a"] is int
    assert res_int.signals_schema.values["f"] == (float | None)
    assert res_int.signals_schema.values["flag"] == (bool | None)
    assert chain.fillna(0, b=-1, s="missing").order_by("a").to_list("a", "b", "s") == [
        (0, 2, "missing"),
        (1, -1, "x"),
    ]


def test_fillna_int_coerced_to_float_and_non_nullable_delta_key_noop(test_session):
    res = dc.read_values(id=[1, 2], score=[1.5, None], session=test_session).fillna(
        score=0
    )
    assert res.signals_schema.values["score"] is float
    assert sorted(res.to_list("id", "score")) == [(1, 1.5), (2, 0.0)]

    dc.read_values(id=[1, 2], val=[10, None], session=test_session).save("delta_fillna")
    ds = dc.read_dataset(
        "delta_fillna", delta=True, delta_on="id", session=test_session
    )
    assert sorted(ds.fillna(id=0, val=0).to_list("id", "val")) == [(1, 10), (2, 0)]


def test_fillna_validation_errors(test_session):
    chain = dc.read_values(
        n=[1, None],
        score=[1.0, None],
        tag=["a", None],
        ok=[True, None],
        verdict=[Verdict(passed=True, note="ok"), None],
        session=test_session,
    )
    bad_verdict = Verdict(passed=False, note="default")
    cases = [
        ((), {}, DataChainParamsError, "requires a default value"),
        ((), {"nonexistent": 0}, SignalResolvingError, "is not found"),
        ((), {"n": None}, DataChainParamsError, "must be int"),
        ((), {"n": True}, DataChainParamsError, "must be int"),
        ((), {"ok": 1}, DataChainParamsError, "must be bool"),
        ((), {"score": False}, DataChainParamsError, "must be float or int"),
        ((), {"score": float("nan")}, ValueError, "cannot be NaN"),
        ((float("nan"),), {}, ValueError, "cannot be NaN"),
        ((), {"verdict": bad_verdict}, DataChainColumnError, "only supports scalar"),
        ((), {"verdict.note": "fallback"}, DataChainColumnError, r"fill_map\(verdict="),
        (([1, 2, 3],), {}, DataChainParamsError, "must be one of bool, int"),
    ]
    for args, kwargs, exc, match in cases:
        with pytest.raises(exc, match=match):
            chain.fillna(*args, **kwargs)
