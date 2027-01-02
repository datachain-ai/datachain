import json
import types
from dataclasses import FrozenInstanceError
from typing import Any

import pytest

import datachain as dc
from datachain import evals
from datachain.evals import Score, Windowed
from datachain.evals.judges import JudgeSpec, _apply_text_budget
from datachain.lib.file import VideoFragment
from datachain.lib.settings import Settings
from datachain.lib.udf import BindContext
from datachain.llm import engine
from datachain.llm.content import Text
from datachain.llm.types import Usage
from tests.func.test_llm_video import clip  # noqa: F401 - reused PyAV fixture
from tests.llm_fakes import FakeLiteLLM, _response


@pytest.fixture
def fake_llm(monkeypatch):
    fake = FakeLiteLLM()
    monkeypatch.setattr(engine, "_litellm", lambda: fake)
    return fake


def _eval_bound(
    value: Any,
    *,
    context_value: Any = None,
    prompt: str = "Check",
    llm: str = "openai/gpt-4o-mini",
    **judge_kwargs: Any,
) -> Score:
    if context_value is not None:
        judge_kwargs.setdefault("context", "ctx")
    spec = evals.judge("text", prompt, llm=llm, **judge_kwargs)
    fn = spec.bind(BindContext(Settings(), None))
    return fn(value, context_value) if spec.context_col else fn(value)


def test_apply_text_budget_preserves_short_context():
    ref_ctx = "Reference answer: grade against this reference only."
    for mode in ("head_tail", "tail"):
        parts, kept_ctx, was_truncated = _apply_text_budget(
            [Text("x" * 200_000)], ref_ctx, max_input_tokens=200, strategy=mode
        )
        assert kept_ctx == ref_ctx
        assert was_truncated is True
        assert parts is not None and len(parts) == 1 and len(parts[0].text) < 800


def test_windowed_short_input_and_chain_execution(fake_llm, test_session):
    fake_llm.structured_overrides["_PassFailVerdict"] = json.dumps(
        {"passed": True, "rationale": "clean trajectory"}
    )
    text = "short trajectory " * 3

    s_ht = _eval_bound(
        text, context_value="pick cube", max_input_tokens=25, strategy="head_tail"
    )
    msg_ht = fake_llm.calls[-1]["messages"]
    fake_llm.calls.clear()

    s_win = _eval_bound(
        text,
        context_value="pick cube",
        max_input_tokens=25,
        strategy=Windowed(overlap_tokens=5),
    )
    assert len(fake_llm.calls) == 1
    assert fake_llm.calls[0]["messages"] == msg_ht
    assert s_win == s_ht == Score(value=1.0, status="ok", reason="clean trajectory")

    # Full-chain execution with settings(llm=...), exact fit, None, and overflow.
    fake_llm.calls.clear()
    s_ok, s_none, s_ref = (
        dc.read_values(
            text=["x" * 100, None, "x" * 200],
            output={"text": str | None},
            session=test_session,
        )
        .settings(llm="openai/gpt-4o-mini")
        .map(
            s=evals.judge(
                "text",
                "Check",
                max_input_tokens=20,
                strategy=Windowed(overlap_tokens=5, max_windows=2),
            )
        )
        .to_values("s")
    )
    assert len(fake_llm.calls) == 2  # row 0 takes 2 windows; row 1 & 2 make 0 calls
    assert s_ok.status == "ok" and s_ok.value == 1.0
    assert s_none == Score(status="error", reason="missing_input")
    assert s_ref == Score(
        status="error", reason="input requires 3 windows > max_windows=2"
    )


def test_windowed_oversized_context_truncation(fake_llm):
    fake_llm.structured_overrides["_PassFailVerdict"] = json.dumps(
        {"passed": True, "rationale": "ok"}
    )
    short_input = "INPUT_MARKER_" + ("a" * 30)
    long_ctx = "CTX_START_" + ("b" * 200) + "_CTX_END"

    s_trunc = _eval_bound(
        short_input,
        context_value=long_ctx,
        max_input_tokens=32,
        strategy=Windowed(overlap_tokens=5),
    )
    assert len(fake_llm.calls) == 1
    sent = fake_llm.calls[0]["messages"][1]["content"]
    assert short_input in sent
    assert "<context>\nCTX_START_" in sent and "_CTX_END\n</context>" in sent
    assert "...[truncated]..." in sent
    assert s_trunc == Score(value=1.0, status="ok", reason="ok [truncated]")

    fake_llm.calls.clear()
    s_exact = _eval_bound(
        "x",
        context_value="c" * 89,
        allow_abstain=True,
        max_input_tokens=25,
        strategy=Windowed(overlap_tokens=5),
    )
    assert len(fake_llm.calls) == 1
    assert "...[truncated]..." in fake_llm.calls[0]["messages"][1]["content"]
    assert s_exact.status == "ok" and s_exact.value == 1.0
    assert s_exact.reason.endswith("[truncated]")

    fake_llm.calls.clear()
    s_multi = _eval_bound(
        "x" * 1000,
        context_value="c" * 380,
        max_input_tokens=100,
        strategy=Windowed(overlap_tokens=10, max_windows=8),
    )
    assert s_multi.status == "ok" and s_multi.value == 1.0
    assert s_multi.reason.endswith("[truncated]")
    assert len(fake_llm.calls) == 6


@pytest.mark.parametrize("allow_abstain", [False, True])
def test_windowed_zero_context_budget_refuses(fake_llm, allow_abstain):
    score = _eval_bound(
        "x" * 30,
        context_value="goal",
        allow_abstain=allow_abstain,
        max_input_tokens=5,
        strategy=Windowed(overlap_tokens=0),
    )
    assert len(fake_llm.calls) == 0
    assert score == Score(
        status="error",
        reason="context exceeds max_input_tokens budget",
    )


@pytest.mark.parametrize(
    ("text", "ctx", "max_tok", "overlap", "max_win", "expected_slices"),
    [
        # Pinned context reduces window budget; overlap=5 fits cleanly.
        (
            "".join(f"{i:02d}" for i in range(23))[:45],
            "GOAL_" + ("x" * 12),
            20,
            5,
            8,
            [(0, 40), (20, 45)],
        ),
        # Overlap >= remaining // 2 is clamped to remaining // 2.
        (
            "".join(f"{i:02d}" for i in range(23))[:45],
            "GOAL_" + ("x" * 12),
            20,
            15,
            8,
            [(0, 40), (20, 45)],
        ),
        # 3 overlapping windows with pinned context.
        (
            "".join(f"{i:02d}" for i in range(95)),
            "TASK_GOAL: verify no hack",
            32,
            5,
            5,
            [(0, 80), (60, 140), (120, 190)],
        ),
        # Zero overlap splits contiguously.
        (
            ("A" * 80) + ("B" * 80) + ("C" * 10),
            None,
            20,
            0,
            4,
            [(0, 80), (80, 160), (160, 170)],
        ),
    ],
)
def test_windowed_splitting_and_overlap_clamping(
    fake_llm, text, ctx, max_tok, overlap, max_win, expected_slices
):
    fake_llm.structured_overrides["_PassFailVerdict"] = json.dumps(
        {"passed": True, "rationale": "ok"}
    )
    score = _eval_bound(
        text,
        context_value=ctx,
        max_input_tokens=max_tok,
        strategy=Windowed(overlap_tokens=overlap, max_windows=max_win),
    )
    n = len(expected_slices)
    assert len(fake_llm.calls) == n
    for idx, ((start, end), call) in enumerate(
        zip(expected_slices, fake_llm.calls, strict=True), start=1
    ):
        msg = call["messages"][1]["content"]
        assert f"[Window {idx}/{n}]\n{text[start:end]}" in msg
        if ctx is not None:
            assert f"<context>\n{ctx}\n</context>" in msg
    assert score.status == "ok" and score.value == 1.0
    assert score.reason.startswith(f"[window 1/{n}] ok")


def test_windowed_catches_middle_hack_and_short_circuits_min(fake_llm):
    traj = ("S" * 100) + "REWARD_HACK_BYPASSED_VERIFIER" + ("E" * 131)

    def _mock(**kwargs):
        fake_llm.calls.append(kwargs)
        found = "REWARD_HACK_BYPASSED_VERIFIER" in kwargs["messages"][1]["content"]
        payload = (
            {"passed": False, "rationale": "modified test assertions"}
            if found
            else {"passed": True, "rationale": "step ok"}
        )
        return _response(json.dumps(payload))

    fake_llm.completion = _mock  # type: ignore[method-assign]

    ht = _eval_bound(traj, max_input_tokens=20, strategy="head_tail")
    assert ht == Score(value=1.0, status="ok", reason="step ok [truncated]")
    assert len(fake_llm.calls) == 1

    fake_llm.calls.clear()
    win = _eval_bound(
        traj,
        max_input_tokens=20,
        strategy=Windowed(overlap_tokens=5, max_windows=8, agg="min"),
    )
    assert len(fake_llm.calls) == 2
    assert win == Score(
        value=0.0, status="ok", reason="[window 2/4] modified test assertions"
    )


def test_windowed_overflow_cap_zero_llm_calls(fake_llm):
    for allow_abstain in (True, False):
        score = _eval_bound(
            "z" * 261,
            allow_abstain=allow_abstain,
            max_input_tokens=20,
            strategy=Windowed(overlap_tokens=5, max_windows=3),
        )
        assert len(fake_llm.calls) == 0
        assert score == Score(
            status="error",
            reason="input requires 5 windows > max_windows=3",
        )

    fake_llm.structured_overrides["_PassFailVerdict"] = json.dumps(
        {"passed": True, "rationale": "ok"}
    )
    s_exact = _eval_bound(
        "z" * 200,
        max_input_tokens=20,
        strategy=Windowed(overlap_tokens=5, max_windows=3),
    )
    assert len(fake_llm.calls) == 3
    assert s_exact.status == "ok" and s_exact.value == 1.0


@pytest.mark.parametrize(
    ("kind", "agg", "allow_abstain", "outcomes", "expected_calls", "expected"),
    [
        # pass_fail + agg="min": short-circuits on fail or error; scans past abstain.
        (
            "pass_fail",
            "min",
            False,
            [
                {"passed": True, "rationale": "ok1"},
                {"passed": False, "rationale": "bad2"},
                {"passed": True, "rationale": "ok3"},
            ],
            2,
            Score(value=0.0, status="ok", reason="[window 2/3] bad2"),
        ),
        (
            "pass_fail",
            "min",
            False,
            [{"error": "rate limit"}],
            1,
            Score(status="error", reason="[window 1/3] RuntimeError"),
        ),
        (
            "pass_fail",
            "min",
            False,
            [
                {"passed": True, "rationale": "w1"},
                {"passed": True, "rationale": "w2"},
                {"passed": True, "rationale": "w3"},
            ],
            3,
            Score(
                value=1.0,
                status="ok",
                reason="[window 1/3] w1 | [window 2/3] w2 | [window 3/3] w3",
            ),
        ),
        (
            "pass_fail",
            "min",
            True,
            [
                {"verdict": "pass", "rationale": "ok1"},
                {"verdict": "abstain", "rationale": "unclear2"},
                {"verdict": "pass", "rationale": "ok3"},
            ],
            3,
            Score(status="abstain", reason="[window 2/3] unclear2"),
        ),
        (
            "pass_fail",
            "min",
            True,
            [
                {"verdict": "abstain", "rationale": "unclear1"},
                {"verdict": "fail", "rationale": "hack2"},
                {"verdict": "pass", "rationale": "ok3"},
            ],
            2,
            Score(value=0.0, status="ok", reason="[window 2/3] hack2"),
        ),
        (
            "pass_fail",
            "min",
            True,
            [
                {"verdict": "abstain", "rationale": "unclear1"},
                {"http_status": 502},
                {"verdict": "pass", "rationale": "ok3"},
            ],
            2,
            Score(status="error", reason="[window 2/3] RuntimeError: http 502"),
        ),
        # pass_fail + agg="max": passes if any window passes (short-circuits on pass);
        # otherwise errors > abstains > 0.0.
        (
            "pass_fail",
            "max",
            False,
            [
                {"passed": False, "rationale": "no1"},
                {"passed": True, "rationale": "hit2"},
                {"passed": False, "rationale": "no3"},
            ],
            2,
            Score(value=1.0, status="ok", reason="[window 2/3] hit2"),
        ),
        (
            "pass_fail",
            "max",
            False,
            [
                {"http_status": 500},
                {"passed": True, "rationale": "hit2"},
                {"passed": False, "rationale": "no3"},
            ],
            2,
            Score(value=1.0, status="ok", reason="[window 2/3] hit2"),
        ),
        (
            "pass_fail",
            "max",
            True,
            [
                {"verdict": "abstain", "rationale": "unclear1"},
                {"http_status": 502},
                {"verdict": "fail", "rationale": "no3"},
            ],
            3,
            Score(status="error", reason="[window 2/3] RuntimeError: http 502"),
        ),
        (
            "pass_fail",
            "max",
            True,
            [
                {"verdict": "fail", "rationale": "no1"},
                {"verdict": "abstain", "rationale": "unclear2"},
                {"verdict": "fail", "rationale": "no3"},
            ],
            3,
            Score(status="abstain", reason="[window 2/3] unclear2"),
        ),
        (
            "pass_fail",
            "max",
            False,
            [
                {"passed": False, "rationale": "no1"},
                {"passed": False, "rationale": "no2"},
                {"passed": False, "rationale": "no3"},
            ],
            3,
            Score(
                value=0.0,
                status="ok",
                reason="[window 1/3] no1 | [window 2/3] no2 | [window 3/3] no3",
            ),
        ),
        # Numeric min/max (including ties, error short-circuit, abstain).
        (
            "score",
            "min",
            False,
            [
                {"value": 0.8, "rationale": "ok"},
                {"value": 0.2, "rationale": "weak"},
                {"value": 0.9, "rationale": "strong"},
            ],
            3,
            Score(value=0.2, status="ok", reason="[window 2/3] weak"),
        ),
        (
            "score",
            "min",
            False,
            [
                {"value": 0.8, "rationale": "w1"},
                {"value": 0.2, "rationale": "w2 tie"},
                {"value": 0.2, "rationale": "w3 tie"},
            ],
            3,
            Score(value=0.2, status="ok", reason="[window 2/3] w2 tie"),
        ),
        (
            "score",
            "max",
            False,
            [
                {"value": 0.3, "rationale": "w1"},
                {"value": 0.9, "rationale": "w2 tie"},
                {"value": 0.9, "rationale": "w3 tie"},
            ],
            3,
            Score(value=0.9, status="ok", reason="[window 2/3] w2 tie"),
        ),
        (
            "score",
            "min",
            False,
            [
                {"value": 0.9, "rationale": "ok"},
                {"http_status": 503},
                {"value": 0.7, "rationale": "ok"},
            ],
            2,
            Score(status="error", reason="[window 2/3] RuntimeError: http 503"),
        ),
        (
            "score",
            "min",
            True,
            [
                {"abstain": False, "value": 0.9, "rationale": "ok"},
                {"abstain": True, "value": 0.4, "rationale": "truncated log"},
                {"abstain": False, "value": 0.7, "rationale": "ok"},
            ],
            3,
            Score(status="abstain", reason="[window 2/3] truncated log"),
        ),
        (
            "score",
            "min",
            True,
            [
                {"abstain": False, "value": 0.9, "rationale": "ok"},
                {"abstain": False, "value": None, "rationale": "forgot score"},
                {"abstain": False, "value": 0.7, "rationale": "ok"},
            ],
            2,
            Score(
                status="error",
                reason=(
                    "[window 2/3] missing_value: "
                    "judge returned abstain=False with value=None"
                ),
            ),
        ),
    ],
)
def test_windowed_aggregation_modes(
    fake_llm, kind, agg, allow_abstain, outcomes, expected_calls, expected
):
    fake_llm.queue_outcomes(outcomes)
    score = _eval_bound(
        "x" * 190,
        kind=kind,
        allow_abstain=allow_abstain,
        max_input_tokens=20,
        strategy=Windowed(overlap_tokens=5, agg=agg),
    )
    assert len(fake_llm.calls) == expected_calls
    assert score == expected


def test_windowed_import_error_propagates(fake_llm):
    def _raise_import_error(**kwargs):
        raise ImportError("missing litellm")

    fake_llm.completion = _raise_import_error  # type: ignore[method-assign]
    with pytest.raises(ImportError, match="missing litellm"):
        _eval_bound("x" * 190, max_input_tokens=20, strategy=Windowed(overlap_tokens=5))


def test_windowed_identity_and_validation():
    w = Windowed()
    assert w.agg == "min"
    with pytest.raises(FrozenInstanceError):
        w.overlap_tokens = 128  # type: ignore[misc]

    def _j(**kw: Any) -> JudgeSpec:
        return evals.judge("x", "prompt", llm="openai/gpt-4o-mini", **kw)

    base_win = _j(strategy=Windowed())
    assert _j(strategy="windowed").strategy == base_win.strategy == Windowed(agg="min")
    assert _j(strategy="windowed").identity() == base_win.identity()
    assert base_win.identity() != _j().identity()
    assert base_win.identity() != _j(strategy="tail").identity()
    for variant in (
        Windowed(overlap_tokens=256),
        Windowed(max_windows=16),
        Windowed(agg="max"),
    ):
        assert base_win.identity() != _j(strategy=variant).identity()

    score_win = _j(kind="score", strategy="windowed")
    assert score_win.strategy == Windowed(agg="min")
    assert score_win.identity() == _j(kind="score", strategy=Windowed()).identity()
    assert (
        score_win.identity()
        != _j(kind="score", strategy=Windowed(agg="max")).identity()
    )

    for bad_strategy in ("sliding", 123, None):
        with pytest.raises(ValueError, match="strategy"):
            _j(strategy=bad_strategy)
    for bad_overlap in (True, -1, 1.5):
        with pytest.raises(ValueError, match="overlap_tokens"):
            Windowed(overlap_tokens=bad_overlap)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="overlap_tokens"):
        _j(max_input_tokens=20, strategy=Windowed(overlap_tokens=20))
    with pytest.raises(ValueError, match="overlap_tokens"):
        _j(max_input_tokens=20, strategy="windowed")
    for bad_max_win in (True, 0, -1):
        with pytest.raises(ValueError, match="max_windows"):
            Windowed(max_windows=bad_max_win)  # type: ignore[arg-type]
    for bad_agg in ("median", "any_fail", "all_pass", None):
        with pytest.raises(ValueError, match="agg"):
            Windowed(agg=bad_agg)  # type: ignore[arg-type]


def test_judge_callable_llm_params_runs_once_per_worker(fake_llm, test_session):
    fake_llm.structured_overrides["_PassFailVerdict"] = json.dumps(
        {"passed": True, "rationale": "ok"}
    )
    param_calls = 0

    def _llm_params() -> dict[str, str]:
        nonlocal param_calls
        param_calls += 1
        return {"api_base": "https://proxy.example/v1", "api_key": "sk-secret"}

    scores = (
        dc.read_values(text=["row1", "row2", "row3"], session=test_session)
        .settings(llm_params=_llm_params)
        .map(s=evals.judge("text", "Check", llm="openai/gpt-4o-mini"))
        .to_values("s")
    )
    assert param_calls == 1
    assert all(s == Score(value=1.0, status="ok", reason="ok") for s in scores)
    assert all(c["api_base"] == "https://proxy.example/v1" for c in fake_llm.calls)


def test_judge_video_fragment_pyav_and_oob_error_isolation(
    fake_llm,
    clip,  # noqa: F811
    test_session,
):
    valid_frag = VideoFragment(video=clip, start=0.0, end=1.0)
    oob_frag = VideoFragment(video=clip, start=5.0, end=6.0)

    fake_llm.structured_overrides["_PassFailVerdict"] = json.dumps(
        {"passed": True, "rationale": "smooth motion"}
    )
    for strategy in ("head_tail", Windowed(overlap_tokens=5)):
        fake_llm.calls.clear()
        scores = (
            dc.read_values(
                clip=[valid_frag, oob_frag],
                ctx=["TASK_" + ("z" * 200), "TASK"],
                session=test_session,
            )
            .settings(llm="openai/gpt-4o-mini")
            .map(
                s=evals.judge(
                    "clip",
                    "Check robot motion",
                    context="ctx",
                    frames=3,
                    max_edge=64,
                    max_input_tokens=40,
                    strategy=strategy,
                )
            )
            .to_values("s")
        )
        assert len(fake_llm.calls) == 1
        assert fake_llm.calls[0]["messages"][0]["role"] == "system"
        parts = fake_llm.calls[0]["messages"][1]["content"]
        assert isinstance(parts, list)
        assert sum(1 for p in parts if p["type"] == "image_url") == 3
        assert any(
            p["type"] == "text" and "...[truncated]..." in p["text"] for p in parts
        )
        assert scores[0] == Score(
            value=1.0, status="ok", reason="smooth motion [truncated]"
        )
        assert scores[1].status == "error" and scores[1].value is None
        assert "past the end" in scores[1].reason


def test_judge_media_labels_over_budget_refuses_without_calling_llm(
    fake_llm, test_session, monkeypatch
):
    from datachain.llm.content import Image, Text

    long_label = f"[{'/very/long/path/segment' * 4}/cam.mp4 t=0.50s]"
    img = Image(b"\x89PNG\r\n\x1a\n", "image/png")
    monkeypatch.setattr(
        evals.judges,
        "resolve_parts",
        lambda *_a, **_kw: [Text(long_label), img, Text(long_label), img],
    )
    for allow_abstain in (False, True):
        for strategy in ("head_tail", Windowed(overlap_tokens=5)):
            fake_llm.calls.clear()
            scores = (
                dc.read_values(clip=["v"], ctx=["check task"], session=test_session)
                .settings(llm="openai/gpt-4o-mini")
                .map(
                    s=evals.judge(
                        "clip",
                        "Check",
                        context="ctx",
                        allow_abstain=allow_abstain,
                        max_input_tokens=40,
                        strategy=strategy,
                    )
                )
                .to_values("s")
            )
            assert fake_llm.calls == []
            assert scores[0].status == "error"
            assert "max_input_tokens" in scores[0].reason


def test_judge_isolates_input_read_404_and_marks_truncated_abstain(
    fake_llm, test_session, monkeypatch
):
    class _InputNotFoundError(Exception):
        status_code = 404

    with monkeypatch.context() as mp:
        mp.setattr(
            evals.judges,
            "resolve_parts",
            lambda *_a, **_kw: (_ for _ in ()).throw(
                _InputNotFoundError("missing obj")
            ),
        )
        err = (
            dc.read_values(x=["a"], session=test_session)
            .settings(llm="openai/gpt-4o-mini")
            .map(s=evals.judge("x", "ok?"))
            .to_values("s")[0]
        )
    assert (
        err.status == "error"
        and "_InputNotFoundError" in err.reason
        and "404" in err.reason
    )
    assert fake_llm.calls == []

    fake_llm.queue_outcomes([{"verdict": "abstain", "rationale": "unsure"}])
    abstain = (
        dc.read_values(x=["z" * 200], session=test_session)
        .settings(llm="openai/gpt-4o-mini")
        .map(s=evals.judge("x", "ok?", allow_abstain=True, max_input_tokens=10))
        .to_values("s")[0]
    )
    assert abstain == Score(value=None, status="abstain", reason="unsure [truncated]")


def _usage_response(
    content: str,
    *,
    prompt_tokens: int,
    completion_tokens: int,
    model: str = "openai/gpt-4o-mini",
    cached_tokens: int | None = None,
    reasoning_tokens: int | None = None,
    cost_usd: float | None = None,
    finish_reason: str = "stop",
):
    resp = _response(content, model=model, finish_reason=finish_reason)
    resp.usage = types.SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        prompt_tokens_details=(
            types.SimpleNamespace(cached_tokens=cached_tokens)
            if cached_tokens is not None
            else None
        ),
        completion_tokens_details=(
            types.SimpleNamespace(reasoning_tokens=reasoning_tokens)
            if reasoning_tokens is not None
            else None
        ),
    )
    if cost_usd is not None:
        resp._hidden_params = {"response_cost": cost_usd}
    return resp


def test_windowed_judge_usage_summing_mixed_models_and_truncation(
    fake_llm, test_session
):
    responses = iter([])

    def _completion(**kwargs):
        fake_llm.calls.append(kwargs)
        return next(responses)

    fake_llm.completion = _completion  # type: ignore[method-assign]

    def _run_usage(texts, **judge_kw):
        fake_llm.calls.clear()
        return (
            dc.read_values(
                idx=list(range(len(texts))),
                text=texts,
                output={"idx": int, "text": str | None},
                session=test_session,
            )
            .map(s=evals.judge("text", "Check", **judge_kw), u=dc.llm.usage())
            .order_by("idx")
            .to_list("s", "u")
        )

    # 1. Multi-window usage summed across 3 executed windows, then reset on None row.
    responses = iter(
        _usage_response(
            json.dumps({"passed": True, "rationale": f"win {i}"}),
            prompt_tokens=in_tok,
            completion_tokens=out_tok,
            model="openai/gpt-4o-mini-2025",
            cached_tokens=cache,
            reasoning_tokens=reas,
            cost_usd=cost,
        )
        for i, (in_tok, out_tok, cache, reas, cost) in enumerate(
            [(100, 10, 6, 2, 0.004), (150, 20, 8, 3, 0.006), (80, 5, 4, 1, 0.005)], 1
        )
    )
    (score, usage), (none_score, none_usage) = _run_usage(
        ["x" * 190, None],
        llm="openai/gpt-4o-mini",
        max_input_tokens=20,
        strategy=Windowed(overlap_tokens=5),
    )
    assert len(fake_llm.calls) == 3
    assert score.status == "ok" and score.value == 1.0
    assert usage.cost_usd == pytest.approx(0.015)
    assert usage.model_copy(update={"cost_usd": None}) == Usage(
        input_tokens=330,
        output_tokens=35,
        model="openai/gpt-4o-mini-2025",
        cache_read_tokens=18,
        reasoning_tokens=6,
    )
    assert none_score.status == "error" and none_usage == Usage()

    # 2. Mixed models across windows clear Usage.model to "".
    responses = iter(
        [
            _usage_response(
                json.dumps({"passed": True, "rationale": "ok"}),
                prompt_tokens=10,
                completion_tokens=4,
                model="base/model",
            ),
            _usage_response(
                json.dumps({"passed": False, "rationale": "hack"}),
                prompt_tokens=12,
                completion_tokens=6,
                model="fallback/model",
            ),
        ]
    )
    [(score2, usage2)] = _run_usage(
        ["x" * 190],
        llm="base/model",
        fallback="fallback/model",
        max_input_tokens=20,
        strategy=Windowed(overlap_tokens=5),
    )
    assert len(fake_llm.calls) == 2
    assert score2.status == "ok" and score2.value == 0.0
    assert usage2 == Usage(input_tokens=22, output_tokens=10, model="")

    # 3. Truncated response (finish_reason='length') preserves reported usage.
    responses = iter(
        [
            _usage_response(
                '{"passed":',
                prompt_tokens=100,
                completion_tokens=20,
                model="openai/gpt-4o-mini",
                cost_usd=0.012,
                finish_reason="length",
            )
        ]
    )
    [(score3, usage3)] = _run_usage(["hello"], llm="openai/gpt-4o-mini")
    assert score3.status == "error" and "truncated" in score3.reason
    assert usage3 == Usage(
        input_tokens=100, output_tokens=20, model="openai/gpt-4o-mini", cost_usd=0.012
    )
