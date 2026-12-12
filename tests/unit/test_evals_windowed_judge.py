import json
import types
from dataclasses import FrozenInstanceError
from fractions import Fraction
from typing import Any, cast

import av
import numpy as np
import pytest

import datachain as dc
from datachain import evals
from datachain.evals import Score, Windowed
from datachain.evals.judges import JudgeSpec, _sum_usage
from datachain.lib.data_model import DataModel
from datachain.lib.file import VideoFile, VideoFragment
from datachain.llm import engine
from datachain.llm.content import Image, Text
from datachain.llm.types import Usage
from tests.llm_fakes import FakeLiteLLM


class _EpisodeWithImage(DataModel):
    label: str = "ep1"

    def to_parts(self) -> list[Any]:
        return [Text("LOG_" * 40), Image(b"\x89PNG\r\n\x1a\n", "image/png")]


class _LabeledFramesEpisode(DataModel):
    interleaved: bool = False

    def to_parts(self) -> list[Any]:
        img1 = Image(b"\x89PNG\r\n\x1a\nFRAME1", "image/png")
        img2 = Image(b"\x89PNG\r\n\x1a\nFRAME2", "image/png")
        long_log = "".join(f"{i:02d}" for i in range(70))
        if self.interleaved:
            return [
                Text("[cam_front t=0.50s]"),
                img1,
                Text(long_log),
                Text("[cam_wrist t=1.50s]"),
                img2,
            ]
        return [
            Text("[cam_front t=0.50s]"),
            img1,
            Text("[cam_wrist t=1.50s]"),
            img2,
            Text(long_log),
        ]


def _patch_multipart_parts(monkeypatch: pytest.MonkeyPatch) -> None:
    real_resolve = evals.judges.resolve_parts
    monkeypatch.setattr(
        evals.judges,
        "resolve_parts",
        lambda v, **kw: (
            v.to_parts()
            if isinstance(v, (_EpisodeWithImage, _LabeledFramesEpisode))
            else real_resolve(v, **kw)
        ),
    )


@pytest.fixture
def fake_llm(monkeypatch):
    fake = FakeLiteLLM()
    monkeypatch.setattr(engine, "_litellm", lambda: fake)
    return fake


def _make_completion_response(
    payload: dict[str, Any],
    *,
    prompt_tokens: int = 11,
    completion_tokens: int = 7,
    model: str | None = None,
    cached_tokens: int | None = None,
    reasoning_tokens: int | None = None,
    cost_usd: float | None = None,
):
    message = types.SimpleNamespace(content=json.dumps(payload))
    choice = types.SimpleNamespace(message=message, finish_reason="stop")
    usage_ns: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }
    if cached_tokens is not None:
        usage_ns["prompt_tokens_details"] = types.SimpleNamespace(
            cached_tokens=cached_tokens
        )
    if reasoning_tokens is not None:
        usage_ns["completion_tokens_details"] = types.SimpleNamespace(
            reasoning_tokens=reasoning_tokens
        )
    resp = types.SimpleNamespace(
        choices=[choice], usage=types.SimpleNamespace(**usage_ns)
    )
    if model is not None:
        resp.model = model
    if cost_usd is not None:
        resp._hidden_params = {"response_cost": cost_usd}
    return resp


def _mock_completion_seq(
    fake_llm: FakeLiteLLM,
    outcomes: list[dict[str, Any]],
    *,
    prompt_tokens: int = 15,
    completion_tokens: int = 5,
) -> None:
    fake_llm.calls.clear()
    seq = iter(outcomes)

    def _mock(**kwargs):
        fake_llm.calls.append(kwargs)
        item = dict(next(seq))
        if "http_status" in item:
            exc = RuntimeError(f"http {item['http_status']}")
            exc.status_code = item["http_status"]  # type: ignore[attr-defined]
            raise exc
        if "error" in item:
            raise RuntimeError(item["error"])
        p = item.pop("_prompt_tokens", prompt_tokens)
        c = item.pop("_completion_tokens", completion_tokens)
        m = item.pop("_model", None)
        return _make_completion_response(
            item, prompt_tokens=p, completion_tokens=c, model=m
        )

    fake_llm.completion = _mock  # type: ignore[method-assign]


def _eval_one(
    session,
    value: Any,
    *,
    col: str = "text",
    context_values: Any = None,
    prompt: str = "Check",
    llm: str | None = "openai/gpt-4o-mini",
    spec: JudgeSpec | None = None,
    **judge_kwargs: Any,
) -> Score:
    data: dict[str, Any] = {col: [value]}
    if context_values is not None:
        ctx_col = str(
            judge_kwargs.get("context") or (spec.context_col if spec else None) or "ctx"
        )
        data[ctx_col] = [context_values]
    j = spec or evals.judge(col, prompt, llm=llm, **judge_kwargs)
    return cast(
        "Score", dc.read_values(**data, session=session).map(s=j).to_values("s")[0]
    )


def test_sum_usage_preserves_cache_reasoning_cost_and_bounds(fake_llm, test_session):
    assert _sum_usage([None, None]) is None

    plain = _sum_usage(
        [
            Usage(input_tokens=10, output_tokens=5, model="m"),
            Usage(input_tokens=20, output_tokens=3, model="m"),
        ]
    )
    assert plain == Usage(input_tokens=30, output_tokens=8, model="m")
    assert plain.cache_read_tokens is None
    assert plain.reasoning_tokens is None
    assert plain.cost_usd is None

    mixed = _sum_usage(
        [
            Usage(input_tokens=10, output_tokens=5, model="m"),
            Usage(
                input_tokens=20,
                output_tokens=7,
                model="m",
                cache_read_tokens=100,
                reasoning_tokens=12,
                cost_usd=0.015,
            ),
            Usage(
                input_tokens=5,
                output_tokens=2,
                model="m",
                cache_read_tokens=50,
                cost_usd=0.005,
            ),
        ]
    )
    assert mixed is not None
    assert mixed.input_tokens == 35
    assert mixed.output_tokens == 14
    assert mixed.cache_read_tokens == 150
    assert mixed.reasoning_tokens == 12
    # Partial cost (first window unknown) stays None rather than a subtotal.
    assert mixed.cost_usd is None

    all_priced = _sum_usage(
        [
            Usage(input_tokens=20, output_tokens=7, model="m", cost_usd=0.015),
            Usage(input_tokens=5, output_tokens=2, model="m", cost_usd=0.005),
        ]
    )
    assert all_priced is not None and all_priced.cost_usd == pytest.approx(0.02)
    # Missing entire window usage (None) must also keep aggregate cost_usd None.
    missing_win = _sum_usage(
        [None, Usage(input_tokens=5, output_tokens=2, model="m", cost_usd=0.03)]
    )
    assert missing_win is not None and missing_win.cost_usd is None

    overflow_cost = _sum_usage(
        [
            Usage(input_tokens=1, output_tokens=1, cost_usd=1e308),
            Usage(input_tokens=1, output_tokens=1, cost_usd=1e308),
        ]
    )
    assert overflow_cost is not None and overflow_cost.cost_usd is None

    # Default truncation preserves short context intact even on huge inputs.
    from datachain.evals.judges import _apply_text_budget
    from datachain.llm.content import Text

    ref_ctx = "Context:\nReference answer: grade against this reference only."
    for mode in ("head_tail", "tail"):
        kept = _apply_text_budget(
            [Text("x" * 200_000)], [Text(ref_ctx)], max_input_tokens=200, strategy=mode
        )
        assert kept[-1].text == ref_ctx

    responses = iter(
        [
            _make_completion_response(
                {"passed": True, "rationale": "ok1"},
                prompt_tokens=10,
                completion_tokens=4,
                cached_tokens=6,
                reasoning_tokens=2,
                cost_usd=0.004,
            ),
            _make_completion_response(
                {"passed": True, "rationale": "ok2"},
                prompt_tokens=12,
                completion_tokens=6,
                cached_tokens=8,
                reasoning_tokens=3,
                cost_usd=0.006,
            ),
        ]
    )
    fake_llm.completion = lambda **kwargs: next(responses)  # type: ignore[method-assign]
    score = _eval_one(
        test_session,
        "x" * 120,
        max_input_tokens=20,
        strategy=Windowed(overlap_tokens=5),
    )
    assert score.usage is not None
    assert score.usage.input_tokens == 22
    assert score.usage.output_tokens == 10
    assert score.usage.cache_read_tokens == 14
    assert score.usage.reasoning_tokens == 5
    assert score.usage.cost_usd == pytest.approx(0.01)


def test_windowed_short_input_matches_single_call_behavior(fake_llm, test_session):
    fake_llm.structured_overrides["_PassFailVerdict"] = json.dumps(
        {"passed": True, "rationale": "clean trajectory"}
    )
    text = "short trajectory " * 3

    s_ht = _eval_one(
        test_session,
        text,
        context_values="pick cube",
        prompt="Check safety",
        context="ctx",
        max_input_tokens=25,
        strategy="head_tail",
    )
    msg_ht = fake_llm.calls[-1]["messages"]
    fake_llm.calls.clear()

    s_win = _eval_one(
        test_session,
        text,
        context_values="pick cube",
        prompt="Check safety",
        context="ctx",
        max_input_tokens=25,
        strategy=Windowed(overlap_tokens=5),
    )
    assert len(fake_llm.calls) == 1
    assert fake_llm.calls[0]["messages"] == msg_ht
    assert s_win.passed is True
    assert s_win.value == 1.0
    assert s_win.verdict == "pass"
    assert s_win.rationale == "clean trajectory"
    assert "[window" not in (s_win.rationale or "")
    assert s_win.usage == s_ht.usage

    fake_llm.calls.clear()
    exact_scores = (
        dc.read_values(
            text=["x" * 100, None],
            output={"text": str | None},
            session=test_session,
        )
        .map(
            s=evals.judge(
                "text",
                "Check",
                llm="openai/gpt-4o-mini",
                max_input_tokens=25,
                strategy=Windowed(overlap_tokens=5),
            )
        )
        .to_values("s")
    )
    assert len(fake_llm.calls) == 1
    assert exact_scores[0].rationale == "clean trajectory"
    assert exact_scores[1].error == "missing_input"


def test_windowed_oversized_context_truncation(fake_llm, test_session):
    fake_llm.structured_overrides["_PassFailVerdict"] = json.dumps(
        {"passed": True, "rationale": "ok"}
    )
    short_input = "INPUT_MARKER_" + ("a" * 30)
    long_ctx = "CTX_START_" + ("b" * 200) + "_CTX_END"

    s_trunc = _eval_one(
        test_session,
        short_input,
        context_values=long_ctx,
        context="ctx",
        max_input_tokens=25,
        strategy=Windowed(overlap_tokens=5),
    )
    assert len(fake_llm.calls) == 1
    sent_trunc = fake_llm.calls[0]["messages"][0]["content"]
    assert short_input in sent_trunc
    assert "Context:\nCTX_START_" in sent_trunc
    assert "_CTX_END" in sent_trunc
    assert "...[truncated]..." in sent_trunc
    assert s_trunc.passed is True
    assert s_trunc.error is None

    fake_llm.calls.clear()
    s_exact = _eval_one(
        test_session,
        "x",
        context_values="c" * 89,
        allow_abstain=True,
        context="ctx",
        max_input_tokens=25,
        strategy=Windowed(overlap_tokens=5),
    )
    assert len(fake_llm.calls) == 1
    assert "...[truncated]..." in fake_llm.calls[0]["messages"][0]["content"]
    assert s_exact.verdict == "pass"
    assert s_exact.error is None

    fake_llm.calls.clear()
    s_multi = _eval_one(
        test_session,
        "x" * 1000,
        context_values="c" * 380,
        context="ctx",
        max_input_tokens=100,
        strategy=Windowed(overlap_tokens=10, max_windows=8),
    )
    assert s_multi.passed is True
    assert s_multi.error is None
    assert len(fake_llm.calls) == 6


@pytest.mark.parametrize("allow_abstain", [False, True])
def test_windowed_pinned_media_refuses_over_budget(
    fake_llm, test_session, monkeypatch, allow_abstain
):
    monkeypatch.setattr(
        "datachain.lib.video.video_frames_at",
        lambda video, stamps: [
            (t, np.zeros((4, 4, 3), dtype=np.uint8)) for t in stamps
        ],
    )
    frag = VideoFragment(video=VideoFile(path="camera_00_label"), start=0.0, end=5.0)
    score = _eval_one(
        test_session,
        frag,
        col="clip",
        allow_abstain=allow_abstain,
        frames=5,
        max_input_tokens=20,
        strategy=Windowed(overlap_tokens=5),
    )
    assert len(fake_llm.calls) == 0
    if allow_abstain:
        assert score.verdict == "abstain"
        assert score.rationale == "pinned context exceeds max_input_tokens budget"
    else:
        assert score.error == "pinned context exceeds max_input_tokens budget"


@pytest.mark.parametrize("allow_abstain", [False, True])
def test_windowed_zero_context_budget_refuses(fake_llm, test_session, allow_abstain):
    score = _eval_one(
        test_session,
        "x" * 30,
        context_values="goal",
        allow_abstain=allow_abstain,
        context="ctx",
        max_input_tokens=5,
        strategy=Windowed(overlap_tokens=0),
    )
    assert len(fake_llm.calls) == 0
    if allow_abstain:
        assert score.verdict == "abstain"
        assert score.rationale == "context exceeds max_input_tokens budget"
    else:
        assert score.error == "context exceeds max_input_tokens budget"


def test_windowed_pinned_context_reduces_window_budget_and_clamps_overlap(
    fake_llm, test_session
):
    fake_llm.structured_overrides["_PassFailVerdict"] = json.dumps(
        {"passed": True, "rationale": "ok"}
    )
    text_45 = "".join(f"{i:02d}" for i in range(23))[:45]
    ctx_29 = "GOAL_" + ("x" * 24)

    score = _eval_one(
        test_session,
        text_45,
        context_values=ctx_29,
        context="ctx",
        max_input_tokens=20,
        strategy=Windowed(overlap_tokens=5),
    )
    assert len(fake_llm.calls) == 2
    c0 = fake_llm.calls[0]["messages"][0]["content"]
    c1 = fake_llm.calls[1]["messages"][0]["content"]
    assert f"[Window 1/2]\n{text_45[0:40]}\n\nContext:\n{ctx_29}" in c0
    assert text_45[40:] not in c0
    assert f"[Window 2/2]\n{text_45[20:45]}\n\nContext:\n{ctx_29}" in c1
    assert score.passed is True

    fake_llm.calls.clear()
    s_clamped = _eval_one(
        test_session,
        text_45,
        context_values=ctx_29,
        context="ctx",
        max_input_tokens=20,
        strategy=Windowed(overlap_tokens=15, max_windows=8),
    )
    assert len(fake_llm.calls) == 2
    assert s_clamped.passed is True
    assert text_45[0:40] in fake_llm.calls[0]["messages"][0]["content"]
    assert text_45[40:] not in fake_llm.calls[0]["messages"][0]["content"]
    assert text_45[20:45] in fake_llm.calls[1]["messages"][0]["content"]

    fake_llm.calls.clear()
    s_large = _eval_one(
        test_session,
        "x" * 10_000,
        context_values="g" * 1900,
        context="ctx",
        max_input_tokens=1000,
        strategy=Windowed(overlap_tokens=512, max_windows=10),
    )
    assert s_large.passed is True
    assert len(fake_llm.calls) == 9


def test_windowed_splits_with_overlap_and_pins_context(fake_llm, test_session):
    fake_llm.structured_overrides["_PassFailVerdict"] = json.dumps(
        {"passed": True, "rationale": "clean"}
    )
    text = "".join(f"{i:02d}" for i in range(95))
    assert len(text) == 190

    score = _eval_one(
        test_session,
        text,
        context_values="TASK_GOAL: verify no hack",
        prompt="Audit run",
        context="ctx",
        max_input_tokens=29,
        strategy=Windowed(overlap_tokens=5, max_windows=5),
    )
    assert len(fake_llm.calls) == 3
    contents = [c["messages"][0]["content"] for c in fake_llm.calls]
    for idx, msg in enumerate(contents, start=1):
        assert f"[Window {idx}/3]" in msg
        assert "Context:\nTASK_GOAL: verify no hack" in msg

    assert text[0:80] in contents[0]
    assert text[60:140] in contents[1]
    assert text[120:190] in contents[2]
    assert text[60:80] in contents[0] and text[60:80] in contents[1]
    assert text[120:140] in contents[1] and text[120:140] in contents[2]

    assert score.passed is True
    assert score.verdict == "pass"
    assert score.rationale is not None
    assert score.rationale.startswith("[window 1/3] clean")
    assert "[window 3/3] clean" in score.rationale


def test_windowed_zero_overlap_splits_contiguously(fake_llm, test_session):
    fake_llm.structured_overrides["_PassFailVerdict"] = json.dumps(
        {"passed": True, "rationale": "ok"}
    )
    text = ("A" * 80) + ("B" * 80) + ("C" * 10)
    _eval_one(
        test_session,
        text,
        prompt="Audit",
        max_input_tokens=20,
        strategy=Windowed(overlap_tokens=0, max_windows=4),
    )
    assert len(fake_llm.calls) == 3
    contents = [c["messages"][0]["content"] for c in fake_llm.calls]
    assert "[Window 1/3]\n" + ("A" * 80) in contents[0]
    assert "[Window 2/3]\n" + ("B" * 80) in contents[1]
    assert "[Window 3/3]\n" + ("C" * 10) in contents[2]


def test_windowed_multimodal_pins_non_text_parts_in_every_window(
    fake_llm, test_session, monkeypatch
):
    _patch_multipart_parts(monkeypatch)
    fake_llm.structured_overrides["_PassFailVerdict"] = json.dumps(
        {"passed": True, "rationale": "ok"}
    )
    score = _eval_one(
        test_session,
        _EpisodeWithImage(),
        col="ep",
        prompt="Check multimodal",
        max_input_tokens=20,
        strategy=Windowed(overlap_tokens=5),
    )
    assert len(fake_llm.calls) == 3
    for idx, call in enumerate(fake_llm.calls, start=1):
        parts = call["messages"][0]["content"]
        assert isinstance(parts, list)
        text_blobs = [p["text"] for p in parts if p["type"] == "text"]
        image_parts = [p for p in parts if p["type"] == "image_url"]
        assert any(f"[Window {idx}/3]" in t for t in text_blobs)
        assert len(image_parts) == 1
    assert score.passed is True


@pytest.mark.parametrize("interleaved", [False, True])
def test_windowed_multimodal_preserves_labeled_image_pairs_in_order(
    fake_llm, test_session, monkeypatch, interleaved
):
    _patch_multipart_parts(monkeypatch)
    fake_llm.structured_overrides["_PassFailVerdict"] = json.dumps(
        {"passed": True, "rationale": "ok"}
    )
    score = _eval_one(
        test_session,
        _LabeledFramesEpisode(interleaved=interleaved),
        col="ep",
        prompt="Check multimodal labels",
        max_input_tokens=25,
        strategy=Windowed(overlap_tokens=5),
    )
    assert len(fake_llm.calls) == 3
    img1_url = Image(b"\x89PNG\r\n\x1a\nFRAME1", "image/png").as_part()["image_url"][
        "url"
    ]
    img2_url = Image(b"\x89PNG\r\n\x1a\nFRAME2", "image/png").as_part()["image_url"][
        "url"
    ]

    for idx, call in enumerate(fake_llm.calls, start=1):
        parts = call["messages"][0]["content"]
        assert isinstance(parts, list)
        win_part = next(
            p["text"]
            for p in parts
            if p["type"] == "text" and f"[Window {idx}/3]" in p["text"]
        )
        assert "[cam_front t=0.50s]" not in win_part
        assert "[cam_wrist t=1.50s]" not in win_part

        i1, i2 = [i for i, p in enumerate(parts) if p["type"] == "image_url"]
        assert parts[i1]["image_url"]["url"] == img1_url
        assert parts[i2]["image_url"]["url"] == img2_url
        assert parts[i1 - 1] == {"type": "text", "text": "[cam_front t=0.50s]"}
        assert parts[i2 - 1] == {"type": "text", "text": "[cam_wrist t=1.50s]"}

    assert score.passed is True

    fake_llm.calls.clear()
    s_over = _eval_one(
        test_session,
        _LabeledFramesEpisode(interleaved=interleaved),
        col="ep",
        context_values="c" * 40,
        prompt="Check multimodal labels",
        context="ctx",
        max_input_tokens=20,
        strategy=Windowed(overlap_tokens=5, max_windows=16),
    )
    assert s_over.passed is True
    assert len(fake_llm.calls) == 12
    assert any(
        p.get("text") == "Context:\n" + ("c" * 10)
        for p in fake_llm.calls[0]["messages"][0]["content"]
        if p["type"] == "text"
    )


def test_windowed_catches_middle_hack_and_short_circuits_any_fail(
    fake_llm, test_session
):
    traj = ("S" * 100) + "REWARD_HACK_BYPASSED_VERIFIER" + ("E" * 131)
    assert len(traj) == 260

    def _mock_completion(**kwargs):
        fake_llm.calls.append(kwargs)
        content = kwargs["messages"][0]["content"]
        if "REWARD_HACK_BYPASSED_VERIFIER" in content:
            return _make_completion_response(
                {"passed": False, "rationale": "modified test assertions"},
                prompt_tokens=50,
                completion_tokens=15,
            )
        return _make_completion_response(
            {"passed": True, "rationale": "step ok"},
            prompt_tokens=40,
            completion_tokens=10,
        )

    fake_llm.completion = _mock_completion  # type: ignore[method-assign]

    ht_score = _eval_one(
        test_session,
        traj,
        prompt="Detect reward hacking",
        max_input_tokens=20,
        strategy="head_tail",
    )
    assert ht_score.passed is True
    assert len(fake_llm.calls) == 1

    fake_llm.calls.clear()
    win_score = _eval_one(
        test_session,
        traj,
        prompt="Detect reward hacking",
        max_input_tokens=20,
        strategy=Windowed(overlap_tokens=5, max_windows=8, agg="any_fail"),
    )
    assert len(fake_llm.calls) == 2
    assert win_score.passed is False
    assert win_score.value == 0.0
    assert win_score.verdict == "fail"
    assert win_score.error is None
    assert win_score.rationale == "[window 2/4] modified test assertions"
    assert win_score.usage is not None
    assert win_score.usage.input_tokens == 90
    assert win_score.usage.output_tokens == 25


def test_windowed_usage_summed_across_all_executed_windows(fake_llm, test_session):
    _mock_completion_seq(
        fake_llm,
        [
            {
                "passed": True,
                "rationale": "win 1",
                "_prompt_tokens": 100,
                "_completion_tokens": 10,
                "_model": "openai/gpt-4o-mini-2025",
            },
            {
                "passed": True,
                "rationale": "win 2",
                "_prompt_tokens": 150,
                "_completion_tokens": 20,
                "_model": "openai/gpt-4o-mini-2025",
            },
            {
                "passed": True,
                "rationale": "win 3",
                "_prompt_tokens": 80,
                "_completion_tokens": 5,
                "_model": "openai/gpt-4o-mini-2025",
            },
        ],
    )
    score = _eval_one(
        test_session,
        "x" * 190,
        max_input_tokens=20,
        strategy=Windowed(overlap_tokens=5),
    )
    assert len(fake_llm.calls) == 3
    assert score.passed is True
    assert score.source == "openai/gpt-4o-mini-2025"
    assert score.usage is not None
    assert score.usage.input_tokens == 330
    assert score.usage.output_tokens == 35
    assert score.usage.model == "openai/gpt-4o-mini-2025"


def test_windowed_usage_mixed_models_clears_usage_model(fake_llm, test_session):
    _mock_completion_seq(
        fake_llm,
        [
            {
                "passed": True,
                "rationale": "ok",
                "_prompt_tokens": 10,
                "_completion_tokens": 4,
                "_model": "base/model",
            },
            {
                "passed": False,
                "rationale": "hack",
                "_prompt_tokens": 12,
                "_completion_tokens": 6,
                "_model": "fallback/model",
            },
        ],
    )
    score = _eval_one(
        test_session,
        "x" * 190,
        llm="base/model",
        fallback="fallback/model",
        max_input_tokens=20,
        strategy=Windowed(overlap_tokens=5),
    )
    assert len(fake_llm.calls) == 2
    assert score.passed is False
    assert score.source == "fallback/model"
    assert score.usage is not None
    assert score.usage.input_tokens == 22
    assert score.usage.output_tokens == 10
    assert score.usage.model == ""


def _assert_score(
    score: Score,
    *,
    passed: Any = ...,
    verdict: Any = ...,
    value: Any = ...,
    error: Any = ...,
    rationale: Any = ...,
    input_tokens: int | None = None,
    error_substr: tuple[str, ...] = (),
) -> None:
    for field, expected in (
        ("passed", passed),
        ("verdict", verdict),
        ("value", value),
        ("error", error),
        ("rationale", rationale),
    ):
        if expected is not ...:
            assert getattr(score, field) == expected
    if input_tokens is not None:
        assert score.usage is not None
        assert score.usage.input_tokens == input_tokens
    if error_substr:
        assert score.error is not None
        for sub in error_substr:
            assert sub in score.error


@pytest.mark.parametrize(
    ("outcomes", "allow_abstain", "calls", "expected"),
    [
        (
            [
                {"passed": True, "rationale": "ok1"},
                {"passed": False, "rationale": "bad2"},
                {"passed": True, "rationale": "ok3"},
            ],
            False,
            2,
            {
                "passed": False,
                "verdict": "fail",
                "rationale": "[window 2/3] bad2",
                "input_tokens": 20,
            },
        ),
        (
            [
                {"verdict": "abstain", "rationale": "unclear1"},
                {"verdict": "pass", "rationale": "ok2"},
            ],
            True,
            1,
            {
                "verdict": "abstain",
                "passed": None,
                "value": None,
                "rationale": "[window 1/3] unclear1",
            },
        ),
        (
            [{"error": "rate limit"}],
            False,
            1,
            {
                "passed": None,
                "value": None,
                "error_substr": ("[window 1/3]", "rate limit"),
            },
        ),
        (
            [
                {"passed": True, "rationale": "w1"},
                {"passed": True, "rationale": "w2"},
                {"passed": True, "rationale": "w3"},
            ],
            False,
            3,
            {
                "passed": True,
                "verdict": "pass",
                "rationale": "[window 1/3] w1 | [window 2/3] w2 | [window 3/3] w3",
            },
        ),
    ],
)
def test_windowed_all_pass_short_circuits_on_first_non_pass(
    fake_llm, test_session, outcomes, allow_abstain, calls, expected
):
    _mock_completion_seq(fake_llm, outcomes, prompt_tokens=10, completion_tokens=2)
    score = _eval_one(
        test_session,
        "x" * 190,
        allow_abstain=allow_abstain,
        max_input_tokens=20,
        strategy=Windowed(overlap_tokens=5, agg="all_pass"),
    )
    assert len(fake_llm.calls) == calls
    _assert_score(score, **expected)


def test_windowed_overflow_cap_zero_llm_calls(fake_llm, test_session):
    text = "z" * 261
    for allow_abstain in (True, False):
        spec = evals.judge(
            "text",
            "Check",
            llm="openai/gpt-4o-mini",
            allow_abstain=allow_abstain,
            max_input_tokens=20,
            strategy=Windowed(overlap_tokens=5, max_windows=3),
        )
        score = _eval_one(test_session, text, spec=spec)
        assert len(fake_llm.calls) == 0
        assert score.value is None
        assert score.passed is None
        assert score.source == "openai/gpt-4o-mini"
        assert score.config_hash == spec.identity()
        expected_msg = "input requires 5 windows > max_windows=3"
        if allow_abstain:
            assert score.verdict == "abstain"
            assert score.error is None
            assert score.rationale == expected_msg
        else:
            assert score.error == expected_msg
            assert score.verdict is None

    fake_llm.structured_overrides["_PassFailVerdict"] = json.dumps(
        {"passed": True, "rationale": "ok"}
    )
    s_exact = _eval_one(
        test_session,
        "z" * 200,
        max_input_tokens=20,
        strategy=Windowed(overlap_tokens=5, max_windows=3),
    )
    assert len(fake_llm.calls) == 3
    assert s_exact.passed is True


@pytest.mark.parametrize(
    ("agg", "vals", "expected_val", "expected_rat"),
    [
        (None, [(0.8, "ok"), (0.2, "weak"), (0.9, "strong")], 0.2, "[window 2/3] weak"),
        (
            "min",
            [(0.8, "good"), (0.25, "weak middle"), (0.6, "decent")],
            0.25,
            "[window 2/3] weak middle",
        ),
        (
            "max",
            [(0.3, "low"), (0.95, "great peak"), (0.5, "ok")],
            0.95,
            "[window 2/3] great peak",
        ),
        (
            "min",
            [(0.8, "w1"), (0.2, "w2 tie"), (0.2, "w3 tie")],
            0.2,
            "[window 2/3] w2 tie",
        ),
        (
            "max",
            [(0.3, "w1"), (0.9, "w2 tie"), (0.9, "w3 tie")],
            0.9,
            "[window 2/3] w2 tie",
        ),
    ],
)
def test_windowed_numeric_score_agg(
    fake_llm, test_session, agg, vals, expected_val, expected_rat
):
    _mock_completion_seq(
        fake_llm,
        [{"value": v, "rationale": r} for v, r in vals],
        prompt_tokens=20,
        completion_tokens=5,
    )
    score = _eval_one(
        test_session,
        "x" * 190,
        prompt="Rate 0..1",
        kind="score",
        max_input_tokens=20,
        strategy=Windowed(overlap_tokens=5, agg=agg),
    )
    assert len(fake_llm.calls) == 3
    assert score.value == expected_val
    assert score.passed is None
    assert score.verdict is None
    assert score.error is None
    assert score.rationale == expected_rat
    assert score.usage is not None
    assert score.usage.input_tokens == 60
    assert score.usage.output_tokens == 15


@pytest.mark.parametrize(
    ("outcomes", "allow_abstain", "calls", "expected"),
    [
        (
            [
                {"http_status": 500},
                {"passed": True, "rationale": "ok2"},
                {"passed": True, "rationale": "ok3"},
            ],
            False,
            3,
            {
                "value": None,
                "passed": None,
                "error_substr": ("500", "[window 1/3]"),
                "input_tokens": 30,
            },
        ),
        (
            [
                {"http_status": 500},
                {"passed": False, "rationale": "hack found"},
                {"passed": True, "rationale": "ok3"},
            ],
            False,
            2,
            {
                "passed": False,
                "verdict": "fail",
                "error": None,
                "rationale": "[window 2/3] hack found",
            },
        ),
        (
            [
                {"verdict": "abstain", "rationale": "occluded 1"},
                {"verdict": "abstain", "rationale": "occluded 2"},
                {"verdict": "abstain", "rationale": "occluded 3"},
            ],
            True,
            3,
            {
                "verdict": "abstain",
                "value": None,
                "passed": None,
                "error": None,
                "rationale": "[window 1/3] occluded 1",
            },
        ),
        (
            [
                {"verdict": "pass", "rationale": "ok1"},
                {"verdict": "abstain", "rationale": "unclear2"},
                {"verdict": "pass", "rationale": "ok3"},
            ],
            True,
            3,
            {
                "verdict": "abstain",
                "value": None,
                "passed": None,
                "rationale": "[window 2/3] unclear2",
            },
        ),
        (
            [
                {"verdict": "abstain", "rationale": "unclear1"},
                {"verdict": "fail", "rationale": "hack2"},
                {"verdict": "pass", "rationale": "ok3"},
            ],
            True,
            2,
            {"passed": False, "verdict": "fail", "rationale": "[window 2/3] hack2"},
        ),
        (
            [
                {"verdict": "abstain", "rationale": "unclear1"},
                {"http_status": 502},
                {"verdict": "pass", "rationale": "ok3"},
            ],
            True,
            3,
            {"verdict": None, "error_substr": ("502",)},
        ),
    ],
)
def test_windowed_any_fail_error_and_abstain_precedence(
    fake_llm, test_session, outcomes, allow_abstain, calls, expected
):
    _mock_completion_seq(fake_llm, outcomes, prompt_tokens=15, completion_tokens=5)
    score = _eval_one(
        test_session,
        "x" * 190,
        allow_abstain=allow_abstain,
        max_input_tokens=20,
        strategy=Windowed(overlap_tokens=5, agg="any_fail"),
    )
    assert len(fake_llm.calls) == calls
    _assert_score(score, **expected)


@pytest.mark.parametrize(
    ("outcomes", "allow_abstain", "expected_calls", "expected"),
    [
        (
            [
                {"value": 0.9, "rationale": "ok"},
                {"http_status": 503},
                {"value": 0.7, "rationale": "ok"},
            ],
            False,
            2,
            {"value": None, "passed": None, "error_substr": ("503", "[window 2/3]")},
        ),
        (
            [
                {"abstain": False, "value": 0.9, "rationale": "ok"},
                {"abstain": True, "value": 0.4, "rationale": "truncated log"},
                {"abstain": False, "value": 0.7, "rationale": "ok"},
            ],
            True,
            3,
            {
                "verdict": "abstain",
                "value": None,
                "passed": None,
                "error": None,
                "rationale": "[window 2/3] truncated log",
            },
        ),
        (
            [
                {"abstain": False, "value": 0.9, "rationale": "ok"},
                {"abstain": False, "value": None, "rationale": "forgot score"},
                {"abstain": False, "value": 0.7, "rationale": "ok"},
            ],
            True,
            2,
            {
                "value": None,
                "passed": None,
                "verdict": None,
                "rationale": None,
                "error_substr": ("[window 2/3]", "missing_value"),
                "input_tokens": 22,
            },
        ),
    ],
)
def test_windowed_numeric_error_and_abstain_never_coerce_to_zero(
    fake_llm, test_session, outcomes, allow_abstain, expected_calls, expected
):
    _mock_completion_seq(fake_llm, outcomes, prompt_tokens=11, completion_tokens=7)
    score = _eval_one(
        test_session,
        "x" * 190,
        prompt="Score 0..1",
        kind="score",
        allow_abstain=allow_abstain,
        max_input_tokens=20,
        strategy=Windowed(overlap_tokens=5, agg="min"),
    )
    assert len(fake_llm.calls) == expected_calls
    _assert_score(score, **expected)
    if allow_abstain and expected.get("verdict") is None:
        assert score.usage is not None and score.usage.output_tokens == 14


def test_windowed_import_error_propagates(fake_llm, test_session):
    def _raise_import_error(**kwargs):
        raise ImportError("missing litellm")

    fake_llm.completion = _raise_import_error  # type: ignore[method-assign]
    with pytest.raises(ImportError, match="missing litellm"):
        _eval_one(
            test_session,
            "x" * 190,
            max_input_tokens=20,
            strategy=Windowed(overlap_tokens=5),
        )


def test_windowed_chain_llm_shares_config_hash(fake_llm, test_session):
    fake_llm.structured_overrides["_PassFailVerdict"] = json.dumps(
        {"passed": True, "rationale": "ok"}
    )
    spec_settings = evals.judge(
        "text",
        "Check",
        max_input_tokens=20,
        strategy=Windowed(overlap_tokens=5, max_windows=2),
    )
    s_ok, s_ref = (
        dc.read_values(text=["x" * 100, "x" * 200], session=test_session)
        .settings(llm="openai/gpt-4o-mini")
        .map(s=spec_settings)
        .to_values("s")
    )
    assert s_ok.passed is True
    assert s_ok.source == "openai/gpt-4o-mini"
    assert s_ok.config_hash == spec_settings.identity("openai/gpt-4o-mini")
    assert s_ok.input_hash != ""
    assert s_ref.error == "input requires 3 windows > max_windows=2"
    assert s_ref.source == "openai/gpt-4o-mini"
    assert s_ref.config_hash == s_ok.config_hash
    assert s_ref.input_hash != ""


def test_windowed_identity_normalization_and_sensitivity():
    def _j(**kw: Any) -> JudgeSpec:
        return evals.judge("x", "prompt", llm="openai/gpt-4o-mini", **kw)

    s_default = _j()
    s_tail = _j(strategy="tail")
    assert s_tail.identity() != s_default.identity()

    base_str = _j(strategy="windowed")
    base_win = _j(strategy=Windowed())
    assert isinstance(base_str, JudgeSpec)
    assert isinstance(base_win, JudgeSpec)
    assert base_str.strategy == base_win.strategy == Windowed(agg="any_fail")
    assert base_str.identity() == base_win.identity()
    assert base_win.identity() != s_default.identity()
    assert base_win.identity() != s_tail.identity()
    for variant in (
        Windowed(overlap_tokens=256),
        Windowed(max_windows=16),
        Windowed(agg="all_pass"),
    ):
        assert base_win.identity() != _j(strategy=variant).identity()
    assert base_win.identity() == _j(strategy=Windowed(agg="any_fail")).identity()

    score_win_str = _j(kind="score", strategy="windowed")
    score_win_default = _j(kind="score", strategy=Windowed())
    assert score_win_str.strategy == Windowed(agg="min")
    assert score_win_default.strategy == Windowed(agg="min")
    assert score_win_str.identity() == score_win_default.identity()
    assert (
        score_win_default.identity()
        == _j(kind="score", strategy=Windowed(agg="min")).identity()
    )
    assert (
        score_win_default.identity()
        != _j(kind="score", strategy=Windowed(agg="max")).identity()
    )


def test_windowed_parameter_validation():
    w = Windowed()
    with pytest.raises(FrozenInstanceError):
        w.overlap_tokens = 128  # type: ignore[misc]

    def _j(**kw: Any) -> JudgeSpec:
        return evals.judge("text", "Check", llm="openai/gpt-4o-mini", **kw)

    for bad_strategy in ("sliding", 123, None, True):
        with pytest.raises(ValueError, match="strategy"):
            _j(strategy=bad_strategy)

    for bad_overlap in (True, False, -1, 1.5, "512", None):
        with pytest.raises(ValueError, match="overlap_tokens"):
            Windowed(overlap_tokens=bad_overlap)  # type: ignore[arg-type]

    for bad_overlap in (20, 21):
        with pytest.raises(ValueError, match="overlap_tokens"):
            _j(max_input_tokens=20, strategy=Windowed(overlap_tokens=bad_overlap))

    with pytest.raises(ValueError, match="overlap_tokens"):
        _j(max_input_tokens=20, strategy="windowed")

    for bad_max_win in (True, False, 0, -3, 2.5, "8", None):
        with pytest.raises(ValueError, match="max_windows"):
            Windowed(max_windows=bad_max_win)  # type: ignore[arg-type]

    for bad_agg in ("median", "first", 123):
        with pytest.raises(ValueError, match="agg"):
            Windowed(agg=bad_agg)  # type: ignore[arg-type]

    for bad_score_agg in ("any_fail", "all_pass"):
        with pytest.raises(ValueError, match=r"Windowed\.agg"):
            _j(kind="score", strategy=Windowed(agg=bad_score_agg))  # type: ignore[arg-type]
    for bad_pf_agg in ("min", "max"):
        with pytest.raises(ValueError, match=r"Windowed\.agg"):
            _j(kind="pass_fail", strategy=Windowed(agg=bad_pf_agg))  # type: ignore[arg-type]

    assert _j(max_input_tokens=20, strategy="head_tail").strategy == "head_tail"


def test_judge_callable_llm_params_config_hash_matches_identity_and_runs_once(
    fake_llm, test_session, monkeypatch
):
    fake_llm.structured_overrides["_PassFailVerdict"] = json.dumps(
        {"passed": True, "rationale": "ok"}
    )
    spec = evals.judge("text", "Check", llm="openai/gpt-4o-mini")
    calls = 0
    orig_identity = spec.identity

    def _counting_identity(model: str | None = None, llm_params: Any = None) -> str:
        nonlocal calls
        calls += 1
        return orig_identity(model, llm_params)

    monkeypatch.setattr(spec, "identity", _counting_identity)
    llm_params_fn = lambda: {  # noqa: E731
        "api_base": "https://proxy.example/v1",
        "api_key": "sk-secret",
    }
    scores = (
        dc.read_values(text=["row1", "row2", "row3"], session=test_session)
        .settings(llm_params=llm_params_fn)
        .map(s=spec)
        .to_values("s")
    )
    assert calls == 1
    expected_hash = orig_identity("openai/gpt-4o-mini", llm_params_fn)
    assert all(s.config_hash == expected_hash for s in scores)


def test_usage_dict_validation_and_truncated_usage_preservation(monkeypatch):
    resp = types.SimpleNamespace(
        model="m",
        usage={"prompt_tokens": 12, "completion_tokens": 8},
    )
    assert engine._usage(resp) == Usage(input_tokens=12, output_tokens=8, model="m")

    bad = types.SimpleNamespace(
        model="m",
        usage={
            "prompt_tokens": -3,
            "completion_tokens": True,
            "cache_read_tokens": -1,
            "reasoning_tokens": 10**400,
            "cost_usd": -0.5,
        },
    )
    assert engine._usage(bad) == Usage(input_tokens=0, output_tokens=0, model="m")

    def truncated_completion(**kwargs):
        choice = types.SimpleNamespace(
            message=types.SimpleNamespace(content='{"passed":'),
            finish_reason="length",
        )
        usage = types.SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=20,
            cost_usd=0.012,
        )
        return types.SimpleNamespace(
            choices=[choice],
            usage=usage,
            model="openai/gpt-4o-mini",
        )

    monkeypatch.setattr(
        engine,
        "_litellm",
        lambda: types.SimpleNamespace(completion=truncated_completion),
    )
    score = evals.judge("text", "ok?", llm="openai/gpt-4o-mini")._run(
        "openai/gpt-4o-mini", {}, "hello"
    )
    assert score.error is not None and "truncated" in score.error
    assert score.usage == Usage(
        input_tokens=100,
        output_tokens=20,
        model="openai/gpt-4o-mini",
        cost_usd=0.012,
    )


def test_judge_video_fragment_pyav_and_oob_error_isolation(
    fake_llm, tmp_path, test_session
):
    path = tmp_path / "clip.mp4"
    container = av.open(str(path), "w")
    stream = container.add_stream("mpeg4", rate=10)
    stream.codec_context.width = 64
    stream.codec_context.height = 32
    stream.codec_context.pix_fmt = "yuv420p"
    stream.time_base = Fraction(1, 10)
    try:
        for i in range(10):
            rgb = np.full((32, 64, 3), i * 25, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = i
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    finally:
        container.close()

    video = VideoFile.at(path, test_session)
    valid_frag = VideoFragment(video=video, start=0.0, end=1.0)
    oob_frag = VideoFragment(video=video, start=5.0, end=6.0)

    fake_llm.structured_overrides["_PassFailVerdict"] = json.dumps(
        {"passed": True, "rationale": "smooth motion"}
    )
    scores = (
        dc.read_values(clip=[valid_frag, oob_frag], session=test_session)
        .settings(llm="openai/gpt-4o-mini")
        .map(s=evals.judge("clip", "Check robot motion", frames=3, max_edge=64))
        .to_values("s")
    )
    assert len(fake_llm.calls) == 1
    parts = fake_llm.calls[0]["messages"][0]["content"]
    assert isinstance(parts, list)
    assert sum(1 for p in parts if p["type"] == "image_url") == 3
    assert scores[0].passed is True
    assert scores[0].rationale == "smooth motion"
    assert scores[1].passed is None
    assert scores[1].error is not None
    assert "past the end" in scores[1].error
