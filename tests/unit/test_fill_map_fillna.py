from collections.abc import Callable
from typing import Any, List, Union  # noqa: UP035

import pytest
import sqlalchemy as sa
from pydantic import BaseModel

import datachain as dc
from datachain import C, DataModel, File, func, llm
from datachain.lib.signal_schema import SignalResolvingError
from datachain.lib.udf import BatchMapper, BindContext, BoundSpec, Mapper
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.llm import engine as llm_engine
from datachain.query.dataset import UDFStep
from tests.llm_fakes import FakeLiteLLM
from tests.utils import skip_if_not_sqlite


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

    base = dc.read_values(
        n=[1, 2, 3],
        x=["a", "b", "c"],
        prefixed=["keep-a", None, "keep-c"],
        tripled=[None, 20, None],
        session=test_session,
    )
    # Multi-signal without where raises a helpful hint to chain calls or pass where=.
    with pytest.raises(DataChainParamsError, match="one existing signal"):
        base.fill_map(prefixed=InspectPrefixMapper(mapper_calls), tripled=calc)

    # Chained single-signal fills compute only each column's missing rows.
    res = base.fill_map(prefixed=InspectPrefixMapper(mapper_calls)).fill_map(
        tripled=calc
    )
    assert sorted(res.to_list("n", "prefixed", "tripled")) == [
        (1, "keep-a", 3),
        (2, "m:b", 20),
        (3, "keep-c", 9),
    ]
    assert mapper_calls == ["b"]
    assert seen_names == [["prefixed"]]
    assert sorted(fn_calls) == [1, 3]

    # Multi-signal with explicit where runs all callables in one pass on matching rows.
    mapper_calls.clear()
    fn_calls.clear()
    res_where = base.fill_map(
        where=C("n") == 2,
        prefixed=InspectPrefixMapper(mapper_calls),
        tripled=calc,
    )
    assert sorted(res_where.to_list("n", "prefixed", "tripled")) == [
        (1, "keep-a", None),
        (2, "m:b", 6),
        (3, "keep-c", None),
    ]
    assert mapper_calls == ["b"]
    assert fn_calls == [2]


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
    with pytest.raises(DataChainParamsError, match="cannot mix existing and new"):
        chain.fill_map(score=lambda z: z * 1.5, params=inc)

    res = chain.fill_map(score=lambda z: z * 1.5).fill_map(params=inc)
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


def test_fill_map_collections_where_and_typing_compat(test_session):
    def make_list(x: int) -> list[int]:
        return [x]

    def make_typing_list(x: int) -> List[int]:  # noqa: UP006
        return [x]

    def make_dict(x: int) -> dict[str, int]:
        return {"v": x}

    def make_union_list(x: int) -> list[int | str]:
        return [x, "ok"]

    def make_bare_dict(x: int) -> dict:
        return {"x": x}

    class Bag(DataModel):
        tags: list[int]
        mixed: list[int | str]

    def make_bag(x: int) -> Bag:
        return Bag(tags=[x], mixed=[x, "a"])

    base = dc.read_values(x=[1, 2], a=[[10], None], session=test_session)
    for fn in (make_list, make_typing_list):
        res_where = base.fill_map(where=C("x") == 2, a=fn)
        assert res_where.signals_schema.values["a"] == (list[int] | None)
        assert sorted(res_where.to_list("x", "a")) == [(1, [10]), (2, [2])]

        with pytest.raises(DataChainParamsError, match="collection column"):
            base.fill_map(a=fn)

    # New collection columns (including JSON-backed union lists, bare dicts,
    # and nested DataModel leaves) get empty defaults on unmatched rows.
    new_cols = dc.read_values(x=[1, 2], session=test_session).fill_map(
        where=C("x") == 1,
        items=make_list,
        meta=make_dict,
        mixed=make_union_list,
        raw=make_bare_dict,
        bag=make_bag,
    )
    assert new_cols.signals_schema.values["items"] == list[int]
    assert new_cols.signals_schema.values["meta"] == dict[str, int]
    assert new_cols.signals_schema.values["mixed"] == list[int | str]
    assert new_cols.signals_schema.values["raw"] is dict
    assert sorted(new_cols.to_list("x", "items", "meta", "mixed", "raw")) == [
        (1, [1], {"v": 1}, [1, "ok"], {"x": 1}),
        (2, [], {}, [], {}),
    ]
    assert sorted(new_cols.to_list("x", "bag.mixed")) == [
        (1, [1, "a"]),
        (2, []),
    ]


def test_fill_map_setup_collision_mask_and_passthrough(test_session):
    for setup_kw in ({"_dc_fill_0": lambda: False}, {"y": lambda: 99}):
        c = (
            dc.read_values(x=[1, 2], y=[None, 2], session=test_session)
            .setup(**setup_kw)
            .fill_map(y=lambda x: x * 10)
        )
        assert sorted(c.to_list("x", "y")) == [(1, 10), (2, 2)]


def test_fill_map_prefetch_runs_only_on_matched_rows(test_session, tmp_path):
    (tmp_path / "real1.txt").write_bytes(b"hello")
    (tmp_path / "real2.txt").write_bytes(b"world!!")
    missing = File(source=tmp_path.as_uri(), path="does_not_exist.txt")
    real1 = File(source=tmp_path.as_uri(), path="real1.txt")
    real2 = File(source=tmp_path.as_uri(), path="real2.txt")

    def read_file(file: File) -> int:
        return len(file.read())

    for prefetch in (None, 2):
        chain = dc.read_values(
            id=[1, 2, 3],
            file=[missing, real1, real2],
            y=[99, None, None],
            session=test_session,
        )
        if prefetch is not None:
            chain = chain.settings(prefetch=prefetch)
        filled = chain.fill_map(y=read_file)
        udf_step = next(
            s for s in reversed(filled._query.steps) if isinstance(s, UDFStep)
        )
        assert udf_step.mask_col in (udf_step.used_columns() or set())
        if prefetch is not None:
            assert udf_step.udf.prefetch == prefetch
        assert sorted(filled.to_list("id", "y")) == [(1, 99), (2, 5), (3, 7)]

    # Non-optional int column with where=None is rejected.
    with pytest.raises(DataChainParamsError, match="requires an optional"):
        dc.read_values(file=[missing], y=[1], session=test_session).fill_map(
            y=read_file
        )


def test_fill_map_one_percent_only_processes_masked_rows(test_session):
    calls: list[int] = []

    def compute(id: int) -> int:
        calls.append(id)
        return id * 10

    n = 100
    vals = [None if i == 42 else i for i in range(n)]
    chain = dc.read_values(id=list(range(n)), val=vals, session=test_session)
    res = chain.fill_map(val=compute)
    rows = dict(res.to_list("id", "val"))
    assert calls == [42]
    assert rows[42] == 420
    assert rows[0] == 0
    assert rows[99] == 99
    assert len(res.to_list("id")) == n

    # Zero matching rows skips UDF completely.
    calls.clear()
    res_none = chain.fill_map(where=C("id") < 0, val=compute)
    assert dict(res_none.to_list("id", "val"))[42] is None
    assert calls == []


def test_fill_map_self_read_and_float_nan(test_session):
    base = dc.read_values(
        id=[1, 2],
        score=[0.9, 0.2],
        label=["good", "bad"],
        session=test_session,
    )
    # Single-signal fill_map can read its own previous column value under where=.
    res = base.fill_map(where=C("score") < 0.5, label=lambda label: f"fixed:{label}")
    assert sorted(res.to_list("id", "label")) == [(1, "good"), (2, "fixed:bad")]

    # Multi-signal forbids self-read; sibling entries read freshly computed output.
    with pytest.raises(DataChainParamsError, match="same name as its own output"):
        base.fill_map(
            where=C("score") < 0.5,
            label=lambda label: f"fixed:{label}",
            tag=lambda id: f"t{id}",
        )
    sib = base.fill_map(
        where=C("score") < 0.5,
        label=lambda id: f"new:{id}",
        tag=lambda label: f"from:{label}",
    )
    assert sorted(sib.to_list("id", "label", "tag")) == [
        (1, "good", None),
        (2, "new:2", "from:new:2"),
    ]

    # Float NaN is treated as missing in both fill_map(where=None) and fillna().
    calls: list[int] = []

    def fix_score(id: int) -> float:
        calls.append(id)
        return float(id) * 10.0

    fchain = dc.read_values(
        id=[1, 2, 3],
        score=[1.5, float("nan"), 3.5],
        session=test_session,
    )
    filled_map = fchain.fill_map(score=fix_score)
    assert sorted(filled_map.to_list("id", "score")) == [(1, 1.5), (2, 20.0), (3, 3.5)]
    assert calls == [2]

    filled_na = fchain.fillna(score=0.0)
    assert sorted(filled_na.to_list("id", "score")) == [(1, 1.5), (2, 0.0), (3, 3.5)]

    filled_pos = fchain.fillna(-1.0)
    assert sorted(filled_pos.to_list("id", "score")) == [(1, 1.5), (2, -1.0), (3, 3.5)]


def test_fill_map_checkpoint_resume(test_session):
    calls: list[int] = []
    fail_once = {"armed": True}

    def flaky(id: int) -> int:
        calls.append(id)
        if id == 15 and fail_once["armed"]:
            fail_once["armed"] = False
            raise RuntimeError("transient error")
        return id * 100

    ids = list(range(20))
    vals = [None if i in (5, 15) else i for i in ids]
    dc.read_values(id=ids, val=vals, session=test_session).save("cp_fill_src")

    src = dc.read_dataset("cp_fill_src", session=test_session).settings(batch_size=1)
    with pytest.raises(RuntimeError, match="transient error"):
        src.fill_map(val=flaky).save("cp_fill_dst")

    calls.clear()
    src.fill_map(val=flaky).save("cp_fill_dst")
    # Row 5 was already checkpointed; only row 15 runs on retry; other 18 never run.
    assert calls == [15]
    out = dict(
        dc.read_dataset("cp_fill_dst", session=test_session).to_list("id", "val")
    )
    assert out[5] == 500
    assert out[15] == 1500
    assert out[0] == 0
    assert out[19] == 19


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


def test_fill_map_delta_rejects_window_where(test_session):
    dc.read_values(
        id=[1, 2, 3],
        grp=["a", "a", "b"],
        val=["x", "y", "z"],
        session=test_session,
    ).save("delta_win_src")

    win = func.window(partition_by="grp", order_by="id")
    window_exprs = [
        func.row_number().over(win) == 1,
        func.and_(C("id") > 0, func.row_number().over(win) == 1),
        func.ifelse(func.row_number().over(win) == 1, True, False),
        C("id") == func.row_number().over(win),
        sa.func.row_number().over(partition_by=C("grp"), order_by=C("id")) == 1,
    ]

    safe_delta = dc.read_dataset(
        "delta_win_src", delta=True, delta_on="id", session=test_session
    )
    for where_expr in window_exprs:
        with pytest.raises(NotImplementedError, match="delta_unsafe=True"):
            safe_delta.fill_map(where=where_expr, tag=lambda val: f"new:{val}")

    # Non-window where still works on safe delta.
    ok_delta = safe_delta.fill_map(
        where=func.and_(C("id") > 1, C("grp") == "a"),
        tag=lambda val: f"new:{val}",
    )
    assert sorted(ok_delta.to_list("id", "tag")) == [
        (1, None),
        (2, "new:y"),
        (3, None),
    ]

    # delta_unsafe=True and non-delta chains allow window where expressions.
    for delta_kwargs in (
        {"delta": True, "delta_on": "id", "delta_unsafe": True},
        {},
    ):
        res = dc.read_dataset(
            "delta_win_src", session=test_session, **delta_kwargs
        ).fill_map(
            where=func.row_number().over(win) == 1,
            tag=lambda val: f"first:{val}",
        )
        assert sorted(res.to_list("id", "tag")) == [
            (1, "first:x"),
            (2, None),
            (3, "first:z"),
        ]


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


def test_fill_map_validation_errors(test_session):
    def bad_ret(x: int) -> str:
        return str(x)

    def bad_param(x: str) -> int:
        return len(x)

    class _Batched(BatchMapper):
        def process(self, x: list[int]) -> list[int]:
            return x

    chain = dc.read_values(x=[1, 2], y=[10, None], session=test_session)
    cases = [
        ({}, DataChainParamsError, "at least one named signal"),
        ({"where": True, "y": lambda x: x}, DataChainParamsError, "ColumnExpr or Func"),
        ({"y": 123}, DataChainParamsError, "is not callable"),
        ({"y": _Batched()}, DataChainParamsError, "only Mapper subclasses"),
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


def test_fill_map_bound_spec_dotted_input(test_session):
    bound_calls: list[str] = []
    bind_count = 0

    class OnceBoundSpec(CountingBoundSpec):
        def bind(self, ctx: BindContext) -> Callable[[str], str]:
            nonlocal bind_count
            bind_count += 1
            return super().bind(ctx)

    base = dc.read_values(
        id=[1, 2, 3],
        payload=[Payload(text="a"), Payload(text="b"), Payload(text="c")],
        label=["existing-a", None, "existing-c"],
        session=test_session,
    )
    res_bound = base.fill_map(label=OnceBoundSpec("payload.text", bound_calls))
    assert sorted(res_bound.to_list("id", "label")) == [
        (1, "existing-a"),
        (2, "bound:b"),
        (3, "existing-c"),
    ]
    assert bound_calls == ["b"]
    assert bind_count == 1

    with pytest.raises(ValueError, match="cannot combine partition_by with mask_col"):
        base._query.add_signals(
            res_bound._query.steps[-1].udf,  # type: ignore[attr-defined]
            partition_by="id",
            mask_col="_dc_fill_0",
        )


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
    res_items = chain.fill_map(where=C("id") == 2, items=fix_nested)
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


def _make_sibling_specs(
    calls: list[str], seen_contexts: list[tuple[str, Any]]
) -> tuple[BoundSpec, BoundSpec]:
    class _ProducerSpec(BoundSpec):
        is_producer = True

        def __init__(self, col: str) -> None:
            self._col = col

        def input_columns(self) -> list[str]:
            return [self._col]

        def bind_columns(self, ctx: Any) -> list[str]:
            seen_contexts.append(("producer.bind_columns", ctx))
            return [self._col]

        @property
        def output_count(self) -> int:
            return 1

        def bind(self, ctx: Any) -> Callable[[str], str]:
            seen_contexts.append(("producer.bind", ctx))
            assert ctx.shared is not None
            buf = ctx.shared.setdefault("buf", {})
            out_name = ctx.output_name

            def _run(val: str) -> str:
                calls.append(val)
                res = f"out:{val}"
                buf[out_name] = f"rec:{val}"
                return res

            return _run

    class _CompanionSpec(BoundSpec):
        consumes_usage = True

        def input_columns(self) -> list[str]:
            raise AssertionError("bind_columns(ctx) should be preferred")

        def bind_columns(self, ctx: Any) -> list[str]:
            seen_contexts.append(("companion.bind_columns", ctx))
            return [
                k
                for k, v in (ctx.siblings or {}).items()
                if getattr(v, "is_producer", False)
            ]

        @property
        def output_count(self) -> int:
            return 1

        def bind(self, ctx: Any) -> Callable[[str], str]:
            seen_contexts.append(("companion.bind", ctx))
            assert ctx.shared is not None
            buf = ctx.shared.setdefault("buf", {})
            producers = self.bind_columns(ctx)

            def _read(val: str) -> str:
                return f"meta:{buf[producers[0]]}:{val}"

            return _read

    return _ProducerSpec("text"), _CompanionSpec()


def _patch_sibling_bind_context(monkeypatch):
    from collections.abc import Mapping
    from dataclasses import dataclass

    from datachain.lib.dc import fill_map as fill_map_mod
    from datachain.lib.settings import Settings

    @dataclass
    class _SiblingBindContext:
        settings: Settings
        target: Any = None
        output_name: str | None = None
        siblings: Mapping[str, Any] | None = None
        shared: dict[str, Any] | None = None

    monkeypatch.setattr(fill_map_mod, "BindContext", _SiblingBindContext)


def test_fill_map_sibling_bound_spec_and_shared_bind_context(test_session, monkeypatch):
    _patch_sibling_bind_context(monkeypatch)
    seen_contexts: list[tuple[str, Any]] = []
    calls: list[str] = []
    producer, companion = _make_sibling_specs(calls, seen_contexts)

    # 1) where=None with one existing column + a new companion spec.
    base = dc.read_values(
        id=[1, 2, 3],
        text=["a", "b", "c"],
        answer=["cached-a", None, "cached-c"],
        session=test_session,
    )
    res_new = base.fill_map(answer=producer, meta=companion)
    assert sorted(res_new.to_list("id", "answer", "meta")) == [
        (1, "cached-a", None),
        (2, "out:b", "meta:rec:b:out:b"),
        (3, "cached-c", None),
    ]
    assert calls == ["b"]
    bind_ctxs = [ctx for tag, ctx in seen_contexts if tag.endswith(".bind")]
    assert len(bind_ctxs) == 2
    assert {c.output_name for c in bind_ctxs} == {"answer", "meta"}
    assert bind_ctxs[0].shared is bind_ctxs[1].shared
    assert set(bind_ctxs[0].siblings or {}) == {"answer", "meta"}

    # 2) where=None with companion declared first and already existing.
    for meta_vals, meta_type in (
        (["keep-a", None, "keep-c"], str | None),
        (["keep-a", "stale-b", "keep-c"], str),
    ):
        calls.clear()
        existing_both = dc.read_values(
            id=[1, 2, 3],
            text=["a", "b", "c"],
            answer=["cached-a", None, "cached-c"],
            meta=meta_vals,
            output={"id": int, "text": str, "answer": str | None, "meta": meta_type},
            session=test_session,
        )
        res_existing = existing_both.fill_map(meta=companion, answer=producer)
        assert sorted(res_existing.to_list("id", "answer", "meta")) == [
            (1, "cached-a", "keep-a"),
            (2, "out:b", "meta:rec:b:out:b"),
            (3, "cached-c", "keep-c"),
        ]
        assert calls == ["b"]

    # 3) Explicit where= with producer + companion on new columns.
    calls.clear()
    fresh = dc.read_values(id=[1, 2], text=["x", "y"], session=test_session)
    res_where = fresh.fill_map(where=C("id") == 2, answer=producer, meta=companion)
    assert sorted(res_where.to_list("id", "answer", "meta")) == [
        (1, None, None),
        (2, "out:y", "meta:rec:y:out:y"),
    ]
    assert calls == ["y"]

    # 4) Non-companion BoundSpec (non-empty input_columns) rejects under where=None.
    with pytest.raises(DataChainParamsError, match="cannot mix existing and new"):
        base.fill_map(answer=producer, extra=CountingBoundSpec("text", []))


def test_fill_map_generic_sibling_spec_and_fallback_bind_context(
    test_session, monkeypatch
):
    # Generic sibling-only BoundSpec (no consumes_usage, empty input_columns)
    # works alongside an existing column when where=None.
    class _GenericSiblingSpec(BoundSpec):
        def input_columns(self) -> list[str]:
            return []

        def bind_columns(self, ctx: Any) -> list[str]:
            return [
                k
                for k, v in (ctx.siblings or {}).items()
                if getattr(v, "is_producer", False)
            ]

        @property
        def output_count(self) -> int:
            return 1

        def bind(self, ctx: Any) -> Callable[[str], str]:
            return lambda val: f"sib:{val}"

    calls: list[str] = []
    with monkeypatch.context() as mp:
        _patch_sibling_bind_context(mp)
        producer, _ = _make_sibling_specs(calls, [])
        res_generic = dc.read_values(
            id=[1, 2, 3],
            text=["a", "b", "c"],
            answer=["cached-a", None, "cached-c"],
            session=test_session,
        ).fill_map(answer=producer, sib=_GenericSiblingSpec())
        assert sorted(res_generic.to_list("id", "answer", "sib")) == [
            (1, "cached-a", None),
            (2, "out:b", "sib:out:b"),
            (3, "cached-c", None),
        ]
        assert calls == ["b"]


def test_fill_map_bind_columns_without_sibling_bind_context(test_session):
    used_bind_columns: list[bool] = []

    class _BindColsSpec(BoundSpec):
        def input_columns(self) -> list[str]:
            raise AssertionError("bind_columns(ctx) should be called")

        def bind_columns(self, ctx: BindContext) -> list[str]:
            used_bind_columns.append(isinstance(ctx, BindContext))
            return ["text"]

        @property
        def output_count(self) -> int:
            return 1

        def bind(self, ctx: BindContext) -> Callable[[str], str]:
            return lambda val: f"bc:{val}"

    res = dc.read_values(
        id=[1, 2], text=["a", "b"], out=["cached", None], session=test_session
    ).fill_map(out=_BindColsSpec())
    assert sorted(res.to_list("id", "out")) == [(1, "cached"), (2, "bc:b")]
    assert used_bind_columns == [True]


def test_fill_map_widens_non_optional_scalar_with_optional_return(
    test_session, monkeypatch
):
    def opt_int(id: int) -> int | None:
        return None if id == 2 else id * 100

    res = dc.read_values(id=[1, 2, 3], x=[10, 20, 30], session=test_session).fill_map(
        where=C("id") > 1, x=opt_int
    )
    assert res.signals_schema.values["x"] == (int | None)
    assert res.order_by("id").to_list("id", "x") == [(1, 10), (2, None), (3, 300)]

    res.save("widened_scalar_ds")
    reloaded = dc.read_dataset("widened_scalar_ds", session=test_session)
    assert reloaded.signals_schema.values["x"] == (int | None)
    assert reloaded.order_by("id").to_list("id", "x") == [
        (1, 10),
        (2, None),
        (3, 300),
    ]

    fake = FakeLiteLLM()
    monkeypatch.setattr(llm_engine, "_litellm", lambda: fake)
    scored = dc.read_values(
        id=[1, 2],
        text=["ok", "retry"],
        score=[0.9, float("nan")],
        session=test_session,
    ).fill_map(score=llm.score("text", criteria="quality", llm="test/model"))
    assert scored.signals_schema.values["score"] == (float | None)
    assert scored.order_by("id").to_list("id", "score") == [(1, 0.9), (2, 0.5)]
    assert len(fake.calls) == 1


def test_fill_map_widens_non_optional_datamodel_with_optional_return(test_session):
    v1 = Verdict(passed=True, note="keep")
    v2 = Verdict(passed=False, note="drop")
    v3 = Verdict(passed=False, note="old")
    v3_new = Verdict(passed=True, note="updated")

    def opt_verdict(id: int) -> Verdict | None:
        return None if id == 2 else v3_new

    res = dc.read_values(
        id=[1, 2, 3], verdict=[v1, v2, v3], session=test_session
    ).fill_map(where=C("id") > 1, verdict=opt_verdict)
    assert res.signals_schema.values["verdict"] == (Verdict | None)
    assert res.order_by("id").to_list("id", "verdict") == [
        (1, v1),
        (2, None),
        (3, v3_new),
    ]

    res.save("widened_model_ds")
    reloaded = dc.read_dataset("widened_model_ds", session=test_session)
    assert reloaded.signals_schema.values["verdict"] == (Verdict | None)
    assert reloaded.order_by("id").to_list("id", "verdict") == [
        (1, v1),
        (2, None),
        (3, v3_new),
    ]


def test_fill_map_repeat_on_optional_and_llm_collections(test_session, monkeypatch):
    def opt_list(id: int) -> list[int] | None:
        return [id * 10]

    def opt_dict(id: int) -> dict[str, int] | None:
        return {"v": id}

    first = dc.read_values(id=[1, 2], text=["a", "b"], session=test_session).fill_map(
        where=C("id") == 1, items=opt_list, meta=opt_dict
    )
    second = first.fill_map(where=C("id") == 2, items=opt_list, meta=opt_dict)
    assert second.signals_schema.values["items"] == list[int]
    assert second.signals_schema.values["meta"] == dict[str, int]
    assert second.order_by("id").to_list("id", "items", "meta") == [
        (1, [10], {"v": 1}),
        (2, [20], {"v": 2}),
    ]

    fake = FakeLiteLLM()
    monkeypatch.setattr(llm_engine, "_litellm", lambda: fake)
    emb1 = first.fill_map(
        where=C("id") == 1, emb=llm.embed("text", llm="test/embed")
    ).save("emb_step1")
    fake.embedding_response = [0.4, 0.5, 0.6]
    emb2 = emb1.fill_map(where=C("id") == 2, emb=llm.embed("text", llm="test/embed"))
    assert emb2.signals_schema.values["emb"] == list[float]
    assert emb2.order_by("id").to_list("id", "emb") == [
        (1, [0.1, 0.2, 0.3]),
        (2, [0.4, 0.5, 0.6]),
    ]
    assert len(fake.embedding_calls) == 2


def test_fill_map_optional_collection_returning_none_normalizes_to_empty(test_session):
    def opt_tags(id: int) -> list[str] | None:
        return None if id == 1 else ["ok"]

    def opt_meta(id: int) -> dict[str, int] | None:
        return None if id == 1 else {"v": id}

    def opt_mixed(id: int) -> list[int | str] | None:
        return None if id == 1 else [id, "ok"]

    res = dc.read_values(id=[1, 2], session=test_session).fill_map(
        where=C("id") > 0, tags=opt_tags, meta=opt_meta, mixed=opt_mixed
    )
    assert res.signals_schema.values["tags"] == list[str]
    assert res.signals_schema.values["meta"] == dict[str, int]
    assert res.signals_schema.values["mixed"] == list[int | str]
    assert res.order_by("id").to_list("id", "tags", "meta", "mixed") == [
        (1, [], {}, []),
        (2, ["ok"], {"v": 2}, [2, "ok"]),
    ]

    res.save("none_collection_new_ds")
    reloaded = dc.read_dataset("none_collection_new_ds", session=test_session)
    assert reloaded.signals_schema.values["tags"] == list[str]
    assert reloaded.order_by("id").to_list("id", "tags", "meta", "mixed") == [
        (1, [], {}, []),
        (2, ["ok"], {"v": 2}, [2, "ok"]),
    ]

    updated = dc.read_values(
        id=[1, 2],
        tags=[["old1"], ["old2"]],
        meta=[{"a": 1}, {"b": 2}],
        mixed=[[1, "x"], [2, "y"]],
        output={
            "id": int,
            "tags": list[str],
            "meta": dict[str, int],
            "mixed": list[int | str],
        },
        session=test_session,
    ).fill_map(where=C("id") == 1, tags=opt_tags, meta=opt_meta, mixed=opt_mixed)
    assert updated.order_by("id").to_list("id", "tags", "meta", "mixed") == [
        (1, [], {}, []),
        (2, ["old2"], {"b": 2}, [2, "y"]),
    ]
    updated.save("none_collection_existing_ds")
    reloaded_updated = dc.read_dataset(
        "none_collection_existing_ds", session=test_session
    )
    assert reloaded_updated.order_by("id").to_list("id", "tags", "meta", "mixed") == [
        (1, [], {}, []),
        (2, ["old2"], {"b": 2}, [2, "y"]),
    ]


def test_fill_map_rejects_flattened_column_and_root_conflicts(test_session):
    class Box(DataModel):
        x: int

    class BoxY(DataModel):
        y: int

    def make_box(id: int) -> Box:
        return Box(x=id * 100)

    def make_box_y(id: int) -> BoxY:
        return BoxY(y=id * 100)

    base_flat = dc.read_values(id=[1, 2], box__x=[7, 8], session=test_session)
    with pytest.raises(ValueError, match="Column already exists"):
        base_flat.fill_map(where=C("id") == 1, box=make_box).to_list()
    with pytest.raises(ValueError, match="Signals already exist"):
        base_flat.fill_map(where=C("id") == 1, box=make_box_y).to_list()

    base_trailing = dc.read_values(
        id=[1, 2], a_=[Box(x=1), Box(x=2)], session=test_session
    )
    with pytest.raises(ValueError, match="Signals already exist"):
        base_trailing.fill_map(where=C("id") == 1, a=make_box).to_list()

    replaced = dc.read_values(
        id=[1, 2], box=[Box(x=1), Box(x=2)], session=test_session
    ).fill_map(where=C("id") == 1, box=make_box)
    assert replaced.order_by("id").to_list("id", "box") == [
        (1, Box(x=100)),
        (2, Box(x=2)),
    ]


@skip_if_not_sqlite
def test_fillna_chained_float_evaluates_expression_once_per_row(test_session):
    from datachain.sql.types import Float

    calls = 0

    def counted(val):
        nonlocal calls
        calls += 1
        return val

    db = test_session.catalog.warehouse.db
    db._ensure_open()
    db.conn.create_function(
        "counted", counted, ["DOUBLE"], "DOUBLE", null_handling="special"
    )
    chain = dc.read_values(
        id=[1, 2, 3],
        v=[1.0, None, 3.0],
        output={"id": int, "v": float | None},
        session=test_session,
    ).mutate(v=sa.func.counted(C("v"), type_=Float()))
    for _ in range(4):
        chain = chain.fillna(0.0)

    assert chain.order_by("id").to_list("id", "v") == [
        (1, 1.0),
        (2, 0.0),
        (3, 3.0),
    ]
    assert calls == 3


def test_fillna_float_compiles_nan_check_on_clickhouse():
    from sqlalchemy.dialects import postgresql

    from datachain.func.conditional import _coalesce_literal
    from tests.utils import clickhouse_dialect

    col = _coalesce_literal("v", 0.0, float).get_column()
    compiled_ch = str(col.compile(dialect=clickhouse_dialect()))
    assert "v != v" in compiled_ch
    with pytest.raises(NotImplementedError):
        col.compile(dialect=postgresql.dialect())


def test_fill_map_protects_delta_on_source_before_result_key(test_session):
    dc.read_values(uid=[1, 2], val=["a", "b"], session=test_session).save(
        "delta_src_key"
    )
    ds = dc.read_dataset(
        "delta_src_key",
        delta=True,
        delta_on="uid",
        delta_result_on="out_uid",
        session=test_session,
    )
    with pytest.raises(DataChainParamsError, match="can't change delta key"):
        ds.fill_map(where=C("uid") > 0, uid=lambda uid: uid + 100)
    with pytest.raises(DataChainParamsError, match="can't change delta key"):
        ds.mutate(uid=C("uid") + 100)

    dc.read_values(file=[File(path="a"), File(path="b")], session=test_session).save(
        "delta_src_file"
    )
    ds_file = dc.read_dataset(
        "delta_src_file",
        delta=True,
        delta_on="file.path",
        delta_result_on="out_path",
        session=test_session,
    )
    with pytest.raises(DataChainParamsError, match="can't change delta key"):
        ds_file.fill_map(where=C("file.size") >= 0, file=lambda file: file)

    preserved = (
        ds_file.settings(prefetch=0)
        .mutate(out_path=C("file.path"))
        .fill_map(
            where=C("file.size") >= 0,
            file=lambda file: File(path=f"out/{file.path}", size=file.size),
        )
    )
    assert preserved.order_by("out_path").to_list("out_path", "file.path") == [
        ("a", "out/a"),
        ("b", "out/b"),
    ]
