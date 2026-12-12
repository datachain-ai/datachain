import hashlib
import json
import logging
import math
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any, cast

import pytest
from pydantic import create_model

import datachain as dc
from datachain import checks, evals
from datachain.checks import Check, Finding
from datachain.evals import Issue, Outcome, Score
from datachain.evals._judge import _compute_input_hash, _sanitize_error
from datachain.evals.stats import _mcnemar_exact_p
from datachain.lib.data_model import DataModel
from datachain.lib.file import File, VideoFile, VideoFragment, VideoFrame
from datachain.lib.mcap import McapSummary, McapTopic
from datachain.lib.model_store import BUILTIN_MODELS, ModelStore
from datachain.lib.udf import BindContext, RowSpec
from datachain.lib.utils import DataChainParamsError
from datachain.llm import engine
from datachain.llm.spec import LLMConfigError, _canonical
from datachain.llm.types import Usage
from tests.llm_fakes import FakeLiteLLM
from tests.utils import reset_session_job_state


@pytest.fixture
def fake_llm(monkeypatch):
    fake = FakeLiteLLM()
    monkeypatch.setattr(engine, "_litellm", lambda: fake)
    return fake


class _MockEpisodeMeta(DataModel):
    episode_seq: int
    start_log_time_ns: int
    end_log_time_ns: int
    topic_counts: dict[str, int] | None = None


class _MockLeRobotSource(DataModel):
    uri: str
    name: str
    robot_type: str | None = None
    fps: float = 30.0
    features_json: str = "{}"


class _ModelWithFileAndLabel(DataModel):
    file: File
    label: str


class _ModelWithBytes(DataModel):
    data: bytes


def _run_judge(
    session,
    values: list[Any],
    *,
    col: str = "text",
    context_values: list[Any] | None = None,
    output: dict[str, Any] | None = None,
    llm_settings: str | None = None,
    llm_params: Any = None,
    spec: evals.JudgeSpec | None = None,
    prompt: str = "Check",
    **judge_kwargs: Any,
) -> list[Score]:
    data: dict[str, Any] = {col: values}
    if context_values is not None:
        ctx_col = str(
            judge_kwargs.get("context") or (spec.context_col if spec else None) or "ctx"
        )
        data[ctx_col] = context_values
    read_kwargs: dict[str, Any] = {"session": session}
    if output is not None:
        read_kwargs["output"] = output
    chain = dc.read_values(**data, **read_kwargs)
    if llm_settings is not None or llm_params is not None:
        settings_kwargs: dict[str, Any] = {}
        if llm_settings is not None:
            settings_kwargs["llm"] = llm_settings
        if llm_params is not None:
            settings_kwargs["llm_params"] = llm_params
        chain = chain.settings(**settings_kwargs)
    j = spec or evals.judge(col, prompt, **judge_kwargs)
    return cast("list[Score]", chain.map(s=j).to_values("s"))


def _run_python_snippet(snippet: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [p for p in sys.path if p.endswith("/src")]
        + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    return subprocess.run(  # noqa: S603
        [sys.executable, "-c", snippet],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


def test_exports_and_builtin_models(test_session):
    assert hasattr(dc, "evals")
    assert hasattr(dc, "checks")
    assert sorted(evals.__all__) == [
        "Issue",
        "JudgeSpec",
        "Outcome",
        "Score",
        "Windowed",
        "compare",
        "diff",
        "judge",
        "validate_detector",
    ]
    assert not hasattr(evals, "compute_input_hash")
    assert sorted(checks.__all__) == [
        "Check",
        "CheckSpec",
        "Finding",
        "canary",
        "compatible",
        "secrets",
        "sensors",
    ]
    assert not hasattr(checks, "SensorsCheckSpec")
    assert not hasattr(checks, "CompatibleCheckSpec")

    for name in ("Score", "Outcome", "Issue", "Finding", "Check"):
        assert name in BUILTIN_MODELS
        assert ModelStore.get(name) is not None

    score = Score(
        value=1.0,
        passed=True,
        source="google/gemini-2.5-flash",
        config_hash="cfg",
        input_hash="inp",
        rationale="clean run",
        usage=Usage(input_tokens=10, output_tokens=5, model="google/gemini-2.5-flash"),
    )
    outcome = Outcome(status="failure", cause="safety.collision", detail="hit table")
    issue = Issue(kind="no_summary", detail="missing footer")
    chk = Check(
        passed=False,
        findings=[Finding(rule="missing_topic", detail="/cam/rgb missing", offset=0)],
        source="checks.sensors",
    )

    row = next(
        iter(
            dc.read_values(
                score=[score],
                outcome=[outcome],
                issues=[[issue]],
                chk=[chk],
                session=test_session,
            ).to_list("score", "outcome", "issues", "chk")
        )
    )
    assert row[0].passed is True
    assert row[0].usage is not None
    assert row[0].usage.input_tokens == 10
    assert row[1].status == "failure"
    assert row[1].cause == "safety.collision"
    assert len(row[2]) == 1
    assert row[2][0].kind == "no_summary"
    assert row[3].passed is False
    assert row[3].findings[0].rule == "missing_topic"


def test_judge_llm_resolution_and_validation(fake_llm, test_session):
    spec = evals.judge("text", "Is it good?")
    assert spec.llm is None
    assert spec.retries == 2

    for bad_llm in ("", "   "):
        with pytest.raises(ValueError, match="non-empty 'provider/model'"):
            evals.judge("text", "Is it good?", llm=bad_llm)

    with pytest.raises(ValueError, match="on_error"):
        evals.judge("text", "ok?", llm="openai/gpt-4o-mini", on_error="null")

    with pytest.raises(LLMConfigError, match="no model configured"):
        _run_judge(test_session, ["a"], spec=spec)

    with pytest.raises(LLMConfigError, match="no model configured"):
        _run_judge(test_session, ["a"], spec=spec, llm_settings="")

    fake_llm.structured_overrides["_PassFailVerdict"] = json.dumps(
        {"passed": True, "rationale": "ok"}
    )
    fake_llm.response_model = ""
    s_settings = _run_judge(
        test_session, ["hi"], spec=spec, llm_settings="openai/gpt-4o-mini"
    )[0]
    assert fake_llm.calls[-1]["model"] == "openai/gpt-4o-mini"
    assert s_settings.source == "openai/gpt-4o-mini"
    assert s_settings.config_hash == spec.identity("openai/gpt-4o-mini")
    assert (
        s_settings.config_hash
        == evals.judge("text", "Is it good?", llm="openai/gpt-4o-mini").identity()
    )

    s_override = _run_judge(
        test_session,
        ["hi"],
        llm_settings="openai/gpt-4o-mini",
        prompt="Is it good?",
        llm="anthropic/claude",
    )[0]
    assert fake_llm.calls[-1]["model"] == "anthropic/claude"
    assert s_override.source == "anthropic/claude"
    assert s_override.config_hash == spec.identity("anthropic/claude")
    assert s_override.config_hash != s_settings.config_hash


@pytest.mark.parametrize(
    ("kwarg", "val", "expected_hint"),
    [
        ("overlap_tokens", 128, "strategy=Windowed(overlap_tokens=...)"),
        ("max_windows", 4, "strategy=Windowed(max_windows=...)"),
        ("agg", "all_pass", "strategy=Windowed(agg=...)"),
        ("window_overlap_tokens", 128, "strategy=Windowed(overlap_tokens=...)"),
        ("window_agg", "min", "strategy=Windowed(agg=...)"),
        ("truncate", "tail", "strategy='head_tail' / 'tail' or strategy=Windowed(...)"),
        ("context_col", "meta", "context=..."),
    ],
)
def test_judge_rejects_misplaced_params(kwarg, val, expected_hint):
    with pytest.raises(ValueError) as exc_info:
        evals.judge("text", "Is it good?", **{kwarg: val})
    assert kwarg in str(exc_info.value)
    assert expected_hint in str(exc_info.value)

    with pytest.raises(ValueError) as spec_exc:
        evals.JudgeSpec("text", "Is it good?", params={kwarg: val})
    assert expected_hint in str(spec_exc.value)


def test_judge_identity_determinism_and_secret_stripping(fake_llm, test_session):
    def _j(**overrides: Any) -> evals.JudgeSpec:
        defaults: dict[str, Any] = {
            "col": "x",
            "prompt": "prompt",
            "llm": "openai/gpt-4o-mini",
            "temperature": 0.0,
        }
        defaults.update(overrides)
        return evals.judge(defaults.pop("col"), defaults.pop("prompt"), **defaults)

    base = _j()
    assert base.identity() == _j(api_key="sk-secret").identity()
    assert base.identity() == _j(retries=5).identity()
    for empty_fb in ("", []):
        assert base.identity() == _j(fallback=empty_fb).identity()

    fb_str = _j(fallback="openai/gpt-4o")
    fb_list = _j(fallback=["openai/gpt-4o"])
    fb_other = _j(fallback="anthropic/claude-3-5-sonnet")
    assert fb_str.identity() == fb_list.identity()
    assert fb_str.identity() != base.identity()
    assert fb_str.identity() != fb_other.identity()
    assert _j(fallback=["a", "b"]).identity() != _j(fallback=["b", "a"]).identity()

    for overrides in (
        {"col": "y"},
        {"context": "ctx"},
        {"prompt": "prompt2"},
        {"llm": "anthropic/claude"},
        {"kind": "score"},
        {"frames": 4},
        {"strategy": "tail"},
    ):
        assert base.identity() != _j(**overrides).identity()
    assert (
        evals.judge("x", "prompt").identity()
        != evals.judge("x", "prompt", llm="openai/gpt-4o-mini").identity()
    )

    fake_llm.structured_overrides["_PassFailVerdict"] = json.dumps(
        {"passed": True, "rationale": "ok"}
    )
    kw = {"col": "x", "prompt": "prompt", "llm": "openai/gpt-4o-mini"}
    s_base = _run_judge(test_session, ["hi"], **kw)[0]
    s_retry = _run_judge(test_session, ["hi"], retries=7, **kw)[0]
    s_fb_a = _run_judge(test_session, ["hi"], fallback="openai/gpt-4o", **kw)[0]
    s_fb_b = _run_judge(
        test_session, ["hi"], fallback="anthropic/claude-3-5-sonnet", **kw
    )[0]
    assert s_base.config_hash == s_retry.config_hash
    assert s_fb_a.config_hash != s_base.config_hash
    assert s_fb_a.config_hash != s_fb_b.config_hash

    plain_spec = evals.judge("text", "ok?", llm="openai/gpt-4o-mini")
    p1 = _run_judge(
        test_session,
        ["a"],
        spec=plain_spec,
        llm_params={"temperature": 0.1, "api_key": "sk-1"},
    )[0]
    p2 = _run_judge(
        test_session,
        ["a"],
        spec=plain_spec,
        llm_params={"temperature": 0.9, "api_key": "sk-2"},
    )[0]
    assert p1.config_hash != p2.config_hash


def test_judge_identity_payload_for_default_allow_abstain():
    spec = evals.judge("x", "prompt", llm="openai/gpt-4o-mini")
    expected_payload = {
        "llm": "openai/gpt-4o-mini",
        "col": "x",
        "context_col": None,
        "prompt": "prompt",
        "kind": "pass_fail",
        "allow_abstain": False,
        "frames": spec.frames,
        "max_edge": spec.max_edge,
        "max_input_tokens": 32_000,
        "strategy": "head_tail",
        "params": repr(_canonical({})),
    }
    expected_hash = hashlib.sha256(
        json.dumps(expected_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert spec.identity() == expected_hash
    assert (
        evals.judge(
            "x", "prompt", llm="openai/gpt-4o-mini", allow_abstain=False
        ).identity()
        == expected_hash
    )


def test_judge_pass_fail_none_and_bytes_handling(fake_llm, test_session):
    fake_llm.structured_overrides["_PassFailVerdict"] = json.dumps(
        {"passed": True, "rationale": "looks safe"}
    )
    fake_llm.response_model = "google/gemini-2.5-flash-fallback"

    spec = evals.judge(
        "text",
        "Did the robot succeed safely?",
        llm="google/gemini-2.5-flash",
        fallback="google/gemini-2.5-flash-fallback",
        context="task",
    )
    ok, missing = _run_judge(
        test_session,
        ["arm placed cube cleanly", None],
        context_values=["pick_cube", "pick_cube"],
        output={"text": str | None, "task": str},
        spec=spec,
    )
    assert len(fake_llm.calls) == 1

    assert ok.passed is True
    assert ok.value == 1.0
    assert ok.source == "google/gemini-2.5-flash-fallback"
    assert ok.config_hash == spec.identity()
    assert ok.input_hash == _compute_input_hash("arm placed cube cleanly", "pick_cube")
    assert ok.rationale == "looks safe"
    assert ok.error is None
    assert ok.usage is not None
    assert ok.usage.input_tokens == 11

    assert missing.error == "missing_input"
    assert missing.value is None
    assert missing.passed is None
    assert missing.config_hash == spec.identity()
    assert missing.input_hash == _compute_input_hash(None, "pick_cube")

    b_score = _run_judge(
        test_session,
        [_ModelWithBytes(data=b"\xff\xfe")],
        col="m",
        prompt="ok?",
        llm="openai/gpt-4o-mini",
    )[0]
    assert b_score.input_hash != ""


def test_judge_score_kind_and_error_isolation(fake_llm, test_session):
    fake_llm.structured_overrides["_NumericVerdict"] = json.dumps(
        {"value": 0.75, "rationale": "mostly done"}
    )
    s = _run_judge(
        test_session,
        ["trial 1"],
        prompt="Rate 0..1",
        llm="openai/gpt-4o-mini",
        kind="score",
    )[0]
    assert s.value == 0.75
    assert s.passed is None
    assert s.error is None

    fake_llm.fatal_status = 500
    err_score = _run_judge(
        test_session,
        ["trial 2"],
        prompt="Rate 0..1",
        llm="openai/gpt-4o-mini",
        kind="score",
    )[0]
    assert err_score.error is not None
    assert "500" in err_score.error
    assert err_score.value is None
    assert err_score.passed is None

    fake_llm.fatal_status = None
    fake_llm.response_model = "openai/fallback-model"
    fake_llm.invalid_json_attempts = 1
    parse_err = _run_judge(
        test_session,
        ["hello"],
        prompt="ok?",
        llm="openai/primary",
        fallback="openai/fallback-model",
    )[0]
    assert parse_err.error is not None
    assert parse_err.source == "openai/fallback-model"
    assert parse_err.usage is not None
    assert parse_err.usage.input_tokens == 11


def test_judge_truncation_and_unified_budget(fake_llm, test_session):
    long_text = "HEAD_MARKER_" + ("a" * 500) + "_TAIL_MARKER"

    _run_judge(
        test_session,
        [long_text],
        llm="openai/gpt-4o-mini",
        max_input_tokens=20,
        strategy="head_tail",
    )
    msg_ht = fake_llm.calls[-1]["messages"][0]["content"]
    assert "HEAD_MARKER" in msg_ht
    assert "TAIL_MARKER" in msg_ht
    assert "...[truncated]..." in msg_ht

    _run_judge(
        test_session,
        [long_text],
        llm="openai/gpt-4o-mini",
        max_input_tokens=20,
        strategy="tail",
    )
    msg_tail = fake_llm.calls[-1]["messages"][0]["content"]
    assert "HEAD_MARKER" not in msg_tail
    assert "TAIL_MARKER" in msg_tail
    assert "...[truncated]..." in msg_tail

    _run_judge(
        test_session,
        ["X" * 400],
        context_values=["Y" * 400],
        prompt="Q",
        llm="openai/gpt-4o-mini",
        context="ctx",
        max_input_tokens=25,
    )
    sent = fake_llm.calls[-1]["messages"][0]["content"]
    body = sent.split("\n\n", 2)[2]
    assert len(body) <= 105


def test_compute_input_hash():
    f1 = File(source="s3://b", path="a.mp4", etag="e1", version="v1", size=10)
    f2 = File(source="s3://b", path="a.mp4", etag="e2", version="v1", size=10)
    assert _compute_input_hash(f1) != _compute_input_hash(f2)

    vf1 = VideoFragment(
        video=VideoFile(source="s3://b", path="a.mp4", etag="e1"), start=0.0, end=2.0
    )
    vf2 = VideoFragment(
        video=VideoFile(source="s3://b", path="a.mp4", etag="e1"), start=0.0, end=3.0
    )
    assert _compute_input_hash(vf1, "task_a") != _compute_input_hash(vf2, "task_a")
    assert _compute_input_hash(vf1, "task_a") != _compute_input_hash(vf1, "task_b")

    f_loc1 = File(source="s3://b", path="a.bin", etag="e1", location=[{"offset": 0}])
    f_loc2 = File(source="s3://b", path="a.bin", etag="e1", location=[{"offset": 10}])
    assert _compute_input_hash(f_loc1) != _compute_input_hash(f_loc2)
    assert _compute_input_hash(
        _ModelWithFileAndLabel(file=f_loc1, label="A")
    ) != _compute_input_hash(_ModelWithFileAndLabel(file=f_loc1, label="B"))

    vf_s0 = VideoFrame(
        video=VideoFile(source="s3://b", path="v.mp4"),
        frame=0,
        timestamp=0.0,
        video_stream_index=0,
    )
    vf_s1 = VideoFrame(
        video=VideoFile(source="s3://b", path="v.mp4"),
        frame=0,
        timestamp=0.0,
        video_stream_index=1,
    )
    assert _compute_input_hash(vf_s0) != _compute_input_hash(vf_s1)


def test_judge_rejects_batch_map(test_session):
    chain = dc.read_values(text=["hi"], session=test_session)
    with pytest.raises(DataChainParamsError):
        chain.batch_map(
            s=evals.judge("text", "ok?", llm="openai/gpt-4o-mini"),
            batch=2,
        )


@pytest.mark.parametrize(
    "snippet",
    [
        (
            "import sys, datachain.evals as ev; "
            "assert 'numpy' not in sys.modules; "
            "assert 'datachain.llm.engine' not in sys.modules; "
            "assert ev.Outcome.__name__ == 'Outcome'; "
            "assert 'numpy' not in sys.modules"
        ),
        (
            "from datachain.evals._judge import JudgeSpec, Windowed; "
            "import datachain as dc; "
            "assert callable(dc.evals.judge); "
            "assert dc.evals.JudgeSpec is JudgeSpec; "
            "assert dc.evals.Windowed is Windowed"
        ),
        (
            "import datachain as dc; "
            "assert callable(dc.evals.judge); "
            "from datachain.evals._judge import JudgeSpec, Windowed; "
            "assert callable(dc.evals.judge); "
            "assert dc.evals.JudgeSpec is JudgeSpec; "
            "assert dc.evals.Windowed is Windowed"
        ),
    ],
)
def test_evals_lazy_init_and_import_order(snippet):
    proc = _run_python_snippet(snippet)
    assert proc.returncode == 0, proc.stderr


def test_evals_lazy_exports_diagnostics(monkeypatch):
    with pytest.raises(AttributeError, match="has no attribute 'no_such_export'"):
        evals.no_such_export  # type: ignore[attr-defined]  # noqa: B018

    monkeypatch.setitem(evals._LAZY, "_broken_export", "json:no_such_attr")
    with pytest.raises(ImportError, match="_broken_export") as exc_info:
        from datachain.evals import _broken_export  # type: ignore[attr-defined]  # noqa: F401
    assert isinstance(exc_info.value.__cause__, AttributeError)


def test_error_sanitization_and_llm_on_error_null_logging(
    fake_llm, test_session, caplog
):
    err_no_query = _sanitize_error(
        RuntimeError("POST https://alice:s3cr3t@api.example.com/v1/chat failed")
    )
    assert "alice" not in err_no_query
    assert "s3cr3t" not in err_no_query
    assert "https://api.example.com/v1/chat" in err_no_query

    err_quoted = _sanitize_error(
        RuntimeError(
            'provider error: {"api_key": "json_secret_123"} '
            "and 'token'='single_secret_456'"
        )
    )
    assert "json_secret_123" not in err_quoted
    assert "single_secret_456" not in err_quoted

    def _boom(**kwargs):
        raise RuntimeError(
            "failed GET https://user:pw@s3.example/obj?X-Amz-Signature=SECRET123 "
            'Bearer tok_secret_xyz {"api_key": "RAW_KEY_789"}'
        )

    fake_llm.completion = _boom  # type: ignore[method-assign]
    san = _run_judge(test_session, ["x"], prompt="ok?", llm="openai/gpt-4o-mini")[0]
    assert san.error is not None
    for secret in ("SECRET123", "tok_secret_xyz", "user:pw", "RAW_KEY_789"):
        assert secret not in san.error

    with caplog.at_level(logging.WARNING, logger="datachain"):
        vals = list(
            dc.read_values(text=["hi"], session=test_session)
            .map(
                out=dc.llm.complete(
                    "text",
                    "say hi",
                    llm="openai/gpt-4o-mini",
                    on_error="null",
                )
            )
            .to_values("out")
        )
    assert vals == [None]
    for secret in ("RAW_KEY_789", "user:pw", "SECRET123", "tok_secret_xyz"):
        assert secret not in caplog.text


def test_score_verdict_and_lossless_fields_roundtrip(test_session):
    default_score = Score(value=1.0, passed=True)
    assert default_score.verdict is None
    assert default_score.verdict_source is None
    assert default_score.metadata_json is None
    assert default_score.citations_json is None

    abstain_score = Score(
        value=None,
        passed=None,
        verdict="abstain",
        rationale="video occluded",
    )
    lossless_score = Score(
        value=1.0,
        passed=True,
        verdict="pass",
        verdict_source="llm_judge",
        metadata_json='{"rubric": "v2"}',
        citations_json='[{"step": 3}]',
    )
    rows = dc.read_values(
        score=[default_score, abstain_score, lossless_score],
        session=test_session,
    ).to_values("score")
    assert rows[0].verdict is None
    assert rows[0].passed is True
    assert rows[1].verdict == "abstain"
    assert rows[1].value is None
    assert rows[1].passed is None
    assert rows[1].error is None
    assert rows[1].rationale == "video occluded"
    assert rows[2].verdict == "pass"
    assert rows[2].verdict_source == "llm_judge"
    assert rows[2].metadata_json == '{"rubric": "v2"}'
    assert rows[2].citations_json == '[{"step": 3}]'


def test_judge_allow_abstain_validation_and_identity():
    s_no = evals.judge("text", "Check", llm="openai/gpt-4o-mini", allow_abstain=False)
    s_yes = evals.judge("text", "Check", llm="openai/gpt-4o-mini", allow_abstain=True)
    assert s_no.identity() != s_yes.identity()

    with pytest.raises(ValueError, match="allow_abstain"):
        evals.judge(
            "text",
            "Check",
            llm="openai/gpt-4o-mini",
            allow_abstain="yes",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    (
        "kind",
        "schema_name",
        "payload",
        "verdict",
        "value",
        "passed",
        "rationale",
        "err_substr",
    ),
    [
        (
            "pass_fail",
            "_PassFailAbstainVerdict",
            {"verdict": "abstain", "rationale": "camera occluded"},
            "abstain",
            None,
            None,
            "camera occluded",
            None,
        ),
        (
            "pass_fail",
            "_PassFailAbstainVerdict",
            {"verdict": "pass", "rationale": "clean grasp"},
            "pass",
            1.0,
            True,
            "clean grasp",
            None,
        ),
        (
            "score",
            "_NumericAbstainVerdict",
            {"abstain": True, "value": None, "rationale": "missing transcript"},
            "abstain",
            None,
            None,
            "missing transcript",
            None,
        ),
        (
            "score",
            "_NumericAbstainVerdict",
            {"abstain": True, "value": 0.65, "rationale": "uncertain"},
            "abstain",
            None,
            None,
            "uncertain",
            None,
        ),
        (
            "score",
            "_NumericAbstainVerdict",
            {"abstain": False, "value": 0.8, "rationale": "solid"},
            None,
            0.8,
            None,
            "solid",
            None,
        ),
        (
            "score",
            "_NumericAbstainVerdict",
            {"abstain": False, "value": None, "rationale": "forgot score"},
            None,
            None,
            None,
            None,
            "missing_value",
        ),
    ],
)
def test_judge_allow_abstain_verdicts(
    fake_llm,
    test_session,
    kind,
    schema_name,
    payload,
    verdict,
    value,
    passed,
    rationale,
    err_substr,
):
    fake_llm.structured_overrides[schema_name] = json.dumps(payload)
    score = _run_judge(
        test_session,
        ["sample"],
        llm="openai/gpt-4o-mini",
        kind=kind,
        allow_abstain=True,
    )[0]
    assert score.verdict == verdict
    assert score.value == value
    assert score.passed == passed
    assert score.rationale == rationale
    assert score.usage is not None
    if err_substr is not None:
        assert score.error is not None and err_substr in score.error
    else:
        assert score.error is None


def _mcap_topic(topic: str, messages: int, schema: str = "Image") -> McapTopic:
    return McapTopic(
        topic=topic,
        messages=messages,
        message_encoding="cdr",
        schema_name=schema,
        schema_encoding="ros2msg",
    )


def test_checks_sensors_summary_and_meta_col(test_session):
    good_summary = McapSummary(
        topics=[
            _mcap_topic("/cam/rgb", 300),
            _mcap_topic("/joint_states", 1000, "JointState"),
        ],
        messages=1300,
        start=0,
        end=10_000_000_000,
        duration=10.0,
    )
    bad_summary = McapSummary(
        topics=[_mcap_topic("/cam/rgb", 100)],
        messages=100,
        start=0,
        end=10_000_000_000,
        duration=10.0,
    )

    res = (
        dc.read_values(
            summary=[good_summary, bad_summary, None],
            output={"summary": McapSummary | None},
            session=test_session,
        )
        .map(
            s=checks.sensors(
                "summary",
                expect={"/cam/rgb": 30.0, "/joint_states": 100.0},
                tolerance=0.1,
            )
        )
        .to_values("s")
    )
    assert res[0].passed is True
    assert res[0].findings == []
    assert res[1].passed is False
    assert {f.rule for f in res[1].findings} == {
        "rate_out_of_tolerance",
        "missing_topic",
    }
    assert res[2].passed is False
    assert [f.rule for f in res[2].findings] == ["no_summary"]

    good_meta = _MockEpisodeMeta(
        episode_seq=0,
        start_log_time_ns=0,
        end_log_time_ns=5_000_000_000,
        topic_counts={"/cam/rgb": 150, "/joint_states": 500},
    )
    incomplete_meta = _MockEpisodeMeta(
        episode_seq=1,
        start_log_time_ns=5_000_000_000,
        end_log_time_ns=10_000_000_000,
        topic_counts=None,
    )
    mres = (
        dc.read_values(
            summary=[None, good_summary, good_summary],
            meta=[good_meta, incomplete_meta, None],
            output={"summary": McapSummary | None, "meta": _MockEpisodeMeta | None},
            session=test_session,
        )
        .map(
            s=checks.sensors(
                "summary",
                expect={"/cam/rgb": 30.0, "/joint_states": 100.0},
                tolerance=0.1,
                meta_col="meta",
            )
        )
        .to_values("s")
    )
    assert mres[0].passed is True
    assert mres[1].passed is False
    assert [f.rule for f in mres[1].findings] == ["insufficient_episode_metadata"]
    assert mres[2].passed is False
    assert [f.rule for f in mres[2].findings] == ["insufficient_episode_metadata"]


def _bad_summary(duration: Any, messages: Any = 30) -> dict[str, Any]:
    return {"duration": duration, "topics": [{"topic": "/cam", "messages": messages}]}


def _bad_meta(count: Any, end_ns: int = 1_000_000_000) -> dict[str, Any]:
    return {
        "topic_counts": {"/cam": count},
        "start_log_time_ns": 0,
        "end_log_time_ns": end_ns,
    }


@pytest.mark.parametrize(
    ("meta_col", "values", "expected_rule"),
    [
        (None, (_bad_summary(float("nan"), 300),), "invalid_duration"),
        (
            None,
            (McapSummary(topics=[], messages=0, start=0, end=0, duration=0.0),),
            "invalid_duration",
        ),
        (None, (_bad_summary(10**400),), "invalid_duration"),
        (None, (_bad_summary(1.0, -1),), "invalid_summary"),
        (None, (_bad_summary(1.0, float("inf")),), "invalid_summary"),
        (None, (_bad_summary(1.0, 9.9),), "invalid_summary"),
        ("meta", (None, _bad_meta("not_an_int")), "insufficient_episode_metadata"),
        ("meta", (None, _bad_meta(9.9)), "insufficient_episode_metadata"),
        ("meta", (None, _bad_meta(30, 10**400)), "insufficient_episode_metadata"),
    ],
)
def test_checks_sensors_invalid_inputs(meta_col, values, expected_rule):
    res = checks.sensors("summary", expect={"/cam": 30.0}, meta_col=meta_col).evaluate(
        *values
    )
    assert res.passed is False
    assert [f.rule for f in res.findings] == [expected_rule]


def test_checks_compatible_explicit_and_like_info_json(tmp_path, test_session):
    ref_features = {
        "action": {
            "dtype": "float32",
            "shape": [6],
            "names": ["j0", "j1", "j2", "j3", "j4", "j5"],
        },
        "observation.images.top": {"dtype": "video", "shape": [480, 640, 3]},
    }
    spec_dir = tmp_path / "ref_spec"
    (spec_dir / "meta").mkdir(parents=True)
    (spec_dir / "meta" / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "robot_type": "so101",
                "fps": 30,
                "features": ref_features,
            }
        ),
        encoding="utf-8",
    )

    good_src = _MockLeRobotSource(
        uri="s3://b/c1",
        name="c1",
        robot_type="so101",
        fps=30.0,
        features_json=json.dumps(ref_features),
    )
    bad_src = _MockLeRobotSource(
        uri="s3://b/c2",
        name="c2",
        robot_type="aloha",
        fps=15.0,
        features_json=json.dumps(
            {
                "action": {
                    "dtype": "float64",
                    "shape": [7],
                    "names": ["a", "b"],
                }
            }
        ),
    )

    res = (
        dc.read_values(
            source=[good_src, bad_src, None],
            output={"source": _MockLeRobotSource | None},
            session=test_session,
        )
        .map(compat=checks.compatible(like=str(spec_dir)))
        .to_values("compat")
    )
    assert res[0].passed is True
    assert res[0].findings == []
    assert res[1].passed is False
    assert {f.rule for f in res[1].findings} == {
        "robot_type_mismatch",
        "fps_mismatch",
        "feature_dtype_mismatch",
        "feature_shape_mismatch",
        "feature_names_mismatch",
        "missing_feature",
    }
    assert res[2].passed is False
    assert [f.rule for f in res[2].findings] == ["missing_source"]


def test_checks_compatible_validation_and_edge_cases(tmp_path):
    empty_dir = tmp_path / "empty_spec"
    (empty_dir / "meta").mkdir(parents=True)
    (empty_dir / "meta" / "info.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="at least one non-empty expectation"):
        checks.compatible(like=str(empty_dir))

    with pytest.raises(ValueError, match="feature spec dicts"):
        checks.compatible(features={"action": None})  # type: ignore[dict-item]

    for spec_kwargs, src, expected_rule in (
        ({"fps": 30.0}, {"fps": "unknown"}, "fps_mismatch"),
        ({"fps": 30.0}, {"fps": 10**400}, "fps_mismatch"),
        (
            {"features": {"action": {"dtype": "float32", "shape": 6}}},
            {"features": {"action": {"dtype": "float32", "shape": 6}}},
            None,
        ),
        (
            {"features": {"action": {"dtype": "float32", "shape": 6}}},
            {"features": {"action": {"dtype": "float32", "shape": [6]}}},
            "feature_shape_mismatch",
        ),
        (
            {"features": {"action": {"dtype": "float32", "shape": None}}},
            {"features": {"action": {"dtype": "float32", "shape": None}}},
            None,
        ),
        (
            {"features": {"action": {"dtype": "float32", "shape": None}}},
            {"features": {"action": {"dtype": "float32", "shape": [6]}}},
            "feature_shape_mismatch",
        ),
    ):
        chk = checks.compatible(**spec_kwargs).evaluate(src)
        if expected_rule is None:
            assert chk.passed is True
        else:
            assert chk.passed is False
            assert [f.rule for f in chk.findings] == [expected_rule]


def test_checks_identity_asdict_and_col_validation_stability():
    sec = checks.secrets("text", rules=["openai", "github"], allow=["a"])
    can_default = checks.canary("text")
    can_custom = checks.canary("text", strings=["foo"], include_defaults=False)
    sen = checks.sensors(
        "summary", expect={"/cam": 30.0}, tolerance=0.2, meta_col="meta"
    )
    comp = checks.compatible(
        robot_type="so101",
        fps=30.0,
        features={"a": {"dtype": "float32", "shape": [2]}},
    )

    assert list(asdict(sec)) == ["col", "rules", "allow"]
    assert list(asdict(can_default)) == ["col", "strings", "include_defaults"]
    assert list(asdict(sen)) == ["col", "expect", "tolerance", "meta_col", "spec_name"]
    assert list(asdict(comp)) == [
        "col",
        "like",
        "robot_type",
        "fps",
        "features",
        "spec_name",
    ]
    assert sec.input_columns() == ["text"]
    assert can_default.input_columns() == ["text"]
    assert sen.input_columns() == ["summary", "meta"]
    assert comp.input_columns() == ["source"]

    assert (
        can_default.identity()
        == "99e49a17c8a224442af38cbc8020b5ab4fa45d1c3c3f8d422fdbf9eaed52b1c5"
    )
    assert (
        can_custom.identity()
        == "867fe2e8f05bc8fc1fc86d59efabb2dedd34661396f86a79b437d9471238a719"
    )
    assert (
        sen.identity()
        == "301177bdb7fdbbad1c7accdd370484c208bf67ac7d1b4a14351f1bc00d1d629a"
    )
    assert (
        comp.identity()
        == "989946b6fe6b7045f1a100b30d6524972552aba7be1f4334ff42c7df35a6fe30"
    )

    for bad_col in ("", None):
        for fn in (
            checks.secrets,
            checks.canary,
            lambda c: checks.sensors(c, expect={"/cam": 30.0}),
            lambda c: checks.compatible(c, fps=30.0),
        ):
            with pytest.raises(ValueError, match="col must be a non-empty column name"):
                fn(bad_col)  # type: ignore[arg-type]


def test_judge_spec_subclass_extensibility(test_session):
    @dataclass
    class CustomJudgeSpec(evals.JudgeSpec):
        strategy: Any = "custom"
        spec_name: str = "custom.judge"

        def _validate_strategy(self) -> None:
            if self.strategy != "custom":
                super()._validate_strategy()

        def _validate_bind(self, ctx: BindContext) -> None:
            assert ctx.settings is not None

        def _run_strategy(self, model, params, value, context, common):
            if value == "refuse":
                return self._refuse("insufficient_evidence", common)
            if value == "boom":
                raise RuntimeError("boom")
            verdict_cls = create_model(
                "CitedVerdict",
                __base__=self._verdict_schema(),
                citations=(list[int] | None, None),
            )
            verdict = verdict_cls(verdict="pass", rationale="ok", citations=[1, 2])
            return self._verdict_to_score(
                verdict,
                Usage(input_tokens=3, output_tokens=2, model=model),
                common,
                citations_json="[1, 2]",
            )

    spec = CustomJudgeSpec(col="text", prompt="Check", allow_abstain=True)
    assert "text" in spec.input_columns()
    assert CustomJudgeSpec.compute_input_hash(
        "a"
    ) != CustomJudgeSpec.compute_input_hash("b")
    assert "verdict" in CustomJudgeSpec.verdict_field_desc(
        "pass_fail", allow_abstain=True
    )
    assert CustomJudgeSpec.truncate_text("hello world", 5) == "hello"

    rows = (
        dc.read_values(text=["ok", "refuse", "boom"], session=test_session)
        .settings(llm="openai/gpt-4o-mini")
        .map(res=spec)
        .to_values("res")
    )
    assert rows[0].passed is True
    assert rows[0].citations_json == "[1, 2]"
    assert rows[0].usage == Usage(
        input_tokens=3, output_tokens=2, model="openai/gpt-4o-mini"
    )
    assert rows[1].verdict == "abstain"
    assert rows[1].rationale == "insufficient_evidence"
    assert rows[2].error == "RuntimeError: boom"


def test_judge_fallback_change_avoids_checkpoint_reuse(
    fake_llm, test_session, monkeypatch
):
    monkeypatch.setattr("datachain.query.session.is_script_run", lambda: True)
    monkeypatch.delenv("DATACHAIN_IGNORE_CHECKPOINTS", raising=False)

    fake_llm.structured_overrides["_PassFailVerdict"] = json.dumps(
        {"passed": True, "rationale": "primary"}
    )
    dc.read_values(text=["sample"], session=test_session).save("judge_src")

    reset_session_job_state()
    dc.read_dataset("judge_src", session=test_session).map(
        s=evals.judge(
            "text",
            "Is it good?",
            llm="openai/gpt-4o-mini",
            fallback="openai/gpt-4o",
        )
    ).save("judge_cached")

    calls_before = len(fake_llm.calls)
    fake_llm.structured_overrides["_PassFailVerdict"] = json.dumps(
        {"passed": False, "rationale": "fallback_b"}
    )
    reset_session_job_state()
    dc.read_dataset("judge_src", session=test_session).map(
        s=evals.judge(
            "text",
            "Is it good?",
            llm="openai/gpt-4o-mini",
            fallback="anthropic/claude-3-5-sonnet",
        )
    ).save("judge_cached")

    assert len(fake_llm.calls) == calls_before + 1
    assert fake_llm.calls[-1]["fallbacks"] == ["anthropic/claude-3-5-sonnet"]
    loaded = dc.read_dataset("judge_cached", session=test_session).to_values("s")
    assert len(loaded) == 1
    assert loaded[0].passed is False
    assert loaded[0].rationale == "fallback_b"


def test_row_spec_bind_row_hashes_wrapped_fn_and_avoids_checkpoint_collision(
    test_session, monkeypatch
):
    class _AddSpec(RowSpec):
        spec_name = "custom.add"
        return_type = int

        def __init__(self, fn):
            self._fn = fn

        def input_columns(self) -> list[str]:
            return ["x"]

        def bind(self, ctx: BindContext):
            return self._bind_row(self._fn, cache_id="shared-cache-id", ctx=ctx)

    monkeypatch.setattr("datachain.query.session.is_script_run", lambda: True)
    monkeypatch.delenv("DATACHAIN_IGNORE_CHECKPOINTS", raising=False)

    dc.read_values(x=[5], session=test_session).save("rowspec_src")

    def add_one(x: int) -> int:
        return x + 1

    def add_two(x: int) -> int:
        return x + 2

    chain1 = dc.read_dataset("rowspec_src", session=test_session).map(
        y=_AddSpec(add_one)
    )
    chain2 = dc.read_dataset("rowspec_src", session=test_session).map(
        y=_AddSpec(add_two)
    )
    udf1 = chain1._query.steps[-1].udf.inner
    udf2 = chain2._query.steps[-1].udf.inner
    assert udf1.hash(include_body=True) != udf2.hash(include_body=True)
    assert udf1.hash(include_body=False) != udf2.hash(include_body=False)

    reset_session_job_state()
    chain1.save("rowspec_out")
    assert dc.read_dataset("rowspec_out", session=test_session).to_values("y") == [6]

    reset_session_job_state()
    chain2.save("rowspec_out")
    assert dc.read_dataset("rowspec_out", session=test_session).to_values("y") == [7]


# ---------------------------------------------------------------------------
# evals.compare
# ---------------------------------------------------------------------------


def test_diagnostic_only_check_failures_are_unscored(test_session):
    chain = dc.read_values(
        arm=["a", "a", "a", "a", "a"],
        chk=[
            Check(passed=True, findings=[], source="checks.sensors"),
            Check(
                passed=False,
                findings=[
                    Finding(
                        rule="insufficient_episode_metadata",
                        detail="topic_counts missing",
                    )
                ],
                source="checks.sensors",
            ),
            Check(
                passed=False,
                findings=[Finding(rule="missing_input", detail="empty input")],
                source="checks.quality",
            ),
            Check(
                passed=False,
                findings=[Finding(rule="no_summary", detail="no footer")],
                source="checks.sensors",
            ),
            Check(
                passed=False,
                findings=[
                    Finding(rule="missing_input", detail="partial"),
                    Finding(rule="missing_topic", detail="/cam/rgb missing"),
                ],
                source="checks.sensors",
            ),
        ],
        session=test_session,
    )
    cmp_rows = evals.compare(
        chain, by="arm", metric="chk", resamples=100, seed=0
    ).to_list("group", "n", "mean", "n_excluded", "n_unscored")
    assert len(cmp_rows) == 1
    assert cmp_rows[0][0] == "a"
    assert cmp_rows[0][1] == 2
    assert math.isclose(cmp_rows[0][2], 0.5)
    assert cmp_rows[0][3] == 0
    assert cmp_rows[0][4] == 3


def test_compare_errors_exclude_vs_as_failure_and_unscored(test_session):
    chain = dc.read_values(
        arm=["base", "base", "base", "base", "cand", "cand", "cand", "cand"],
        outcome=[
            Outcome(status="success"),
            Outcome(status="failure"),
            Outcome(status="error"),
            None,
            Outcome(status="success"),
            Outcome(status="success"),
            Outcome(status="error"),
            Outcome(status="failure"),
        ],
        output={"arm": str, "outcome": Outcome | None},
        session=test_session,
    )
    res_excl = evals.compare(
        chain,
        by="arm",
        metric="outcome",
        baseline="base",
        errors="exclude",
        resamples=500,
        seed=42,
    )
    rows_excl = {
        r[0]: r[1:]
        for r in res_excl.to_list(
            "group", "n", "mean", "delta", "n_excluded", "n_unscored", "n_unpaired"
        )
    }
    # base: 1 success, 1 failure, 1 error (excluded), 1 None (unscored) -> n=2, mean=0.5
    assert rows_excl["base"][0] == 2
    assert math.isclose(rows_excl["base"][1], 0.5)
    assert rows_excl["base"][2] == 0.0
    assert rows_excl["base"][3] == 1
    assert rows_excl["base"][4] == 1
    # cand: 2 success, 1 failure, 1 error (excluded) -> n=3, mean=2/3
    assert rows_excl["cand"][0] == 3
    assert math.isclose(rows_excl["cand"][1], 2.0 / 3.0)
    assert rows_excl["cand"][3] == 1

    res_fail = evals.compare(
        chain,
        by="arm",
        metric="outcome",
        baseline="base",
        errors="as_failure",
        resamples=500,
        seed=42,
    )
    rows_fail = {
        r[0]: r[1:]
        for r in res_fail.to_list("group", "n", "mean", "n_excluded", "n_unscored")
    }
    # base: error counts as 0.0 -> n=3, mean=1/3, n_excluded=0, n_unscored=1
    assert rows_fail["base"][0] == 3
    assert math.isclose(rows_fail["base"][1], 1.0 / 3.0)
    assert rows_fail["base"][2] == 0
    assert rows_fail["base"][3] == 1


def test_compare_cluster_bootstrap_is_deterministic(test_session):
    arms = ["base"] * 8 + ["cand"] * 8
    tasks = ["t1", "t1", "t2", "t2", "t3", "t3", "t4", "t4"] * 2
    vals = [
        1.0,
        1.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        0.0,
        1.0,
    ]
    chain = dc.read_values(arm=arms, task=tasks, score=vals, session=test_session)
    cols = (
        "group",
        "mean",
        "ci_low",
        "ci_high",
        "delta",
        "delta_ci_low",
        "delta_ci_high",
    )
    r1 = list(
        evals.compare(
            chain,
            by="arm",
            metric="score",
            baseline="base",
            cluster_on="task",
            resamples=1000,
            seed=7,
        ).to_list(*cols)
    )
    r2 = list(
        evals.compare(
            chain,
            by="arm",
            metric="score",
            baseline="base",
            cluster_on="task",
            resamples=1000,
            seed=7,
        ).to_list(*cols)
    )
    assert r1 == r2
    cand_row = next(r for r in r1 if r[0] == "cand")
    assert cand_row[4] > 0.0  # positive delta
    assert cand_row[5] <= cand_row[4] <= cand_row[6]


def test_compare_paired_mcnemar_and_empty_on_guard(test_session):
    # 10 paired tasks: base fails 9, cand passes 9 (b=0, c=9 -> p = 2 * 0.5^9 = 1/256).
    # Plus empty "" and None on rows that MUST be rejected into n_unpaired.
    tasks = [f"t{i}" for i in range(10)] + ["", None]
    base_scores = [Score(passed=(i == 0)) for i in range(10)] + [
        Score(passed=True),
        Score(passed=True),
    ]
    cand_scores = [Score(passed=True) for _ in range(10)] + [
        Score(passed=False),
        Score(passed=False),
    ]
    chain = dc.read_values(
        arm=["base"] * 12 + ["cand"] * 12,
        task=tasks + tasks,
        score=base_scores + cand_scores,
        output={"arm": str, "task": str | None, "score": Score},
        session=test_session,
    )
    res = evals.compare(
        chain,
        by="arm",
        metric="score",
        baseline="base",
        on="task",
        resamples=500,
        seed=0,
    )
    rows = {
        r[0]: {
            "n": r[1],
            "delta": r[2],
            "p_value": r[3],
            "n_unpaired": r[4],
        }
        for r in res.to_list("group", "n", "delta", "p_value", "n_unpaired")
    }
    assert rows["base"]["n"] == 10
    assert rows["base"]["n_unpaired"] == 2
    assert rows["cand"]["n"] == 10
    assert rows["cand"]["n_unpaired"] == 2
    assert math.isclose(rows["cand"]["delta"], 0.9)
    assert math.isclose(rows["cand"]["p_value"], 2.0 * (0.5**9), rel_tol=1e-9)


def test_compare_paired_partial_scores_sign_flip_and_threshold(test_session):
    chain = dc.read_values(
        arm=["base", "base", "cand", "cand"],
        task=["t1", "t2", "t1", "t2"],
        score=[
            Score(value=0.5),
            Score(value=0.2),
            Score(value=0.8),
            Score(value=0.6),
        ],
        session=test_session,
    )
    # Continuous paired scores with threshold=None use paired sign-flip test
    res_cont = {
        r[0]: (r[1], r[2], r[3])
        for r in evals.compare(
            chain,
            by="arm",
            metric="score",
            baseline="base",
            on="task",
            resamples=100,
        ).to_list("group", "mean", "delta", "p_value")
    }
    assert math.isclose(res_cont["base"][0], 0.35)
    assert math.isclose(res_cont["cand"][0], 0.70)
    assert math.isclose(res_cont["cand"][1], 0.35)
    assert math.isclose(res_cont["cand"][2], 0.5)

    # threshold=0.5 binarizes value >= 0.5 into pass rate (0.5 -> 1.0)
    res_thr = {
        r[0]: (r[1], r[2], r[3])
        for r in evals.compare(
            chain,
            by="arm",
            metric="score",
            baseline="base",
            on="task",
            threshold=0.5,
            resamples=100,
        ).to_list("group", "mean", "delta", "p_value")
    }
    assert math.isclose(res_thr["base"][0], 0.5)
    assert math.isclose(res_thr["cand"][0], 1.0)
    assert math.isclose(res_thr["cand"][1], 0.5)
    assert math.isclose(res_thr["cand"][2], 1.0)


def test_compare_attempts_latest_and_all(test_session):
    t1 = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 1, 1, 11, 0, tzinfo=UTC)
    chain = dc.read_values(
        arm=["base", "base", "cand", "cand"],
        task=["t1", "t1", "t1", "t1"],
        attempt=[1, 2, 1, 2],
        finished=[t1, t2, t1, t2],
        score=[
            Score(passed=False),
            Score(passed=True),  # latest for base -> True
            Score(passed=True),
            Score(passed=False),  # latest for cand -> False
        ],
        session=test_session,
    )
    # attempts="latest" picks attempt=2
    res_latest = evals.compare(
        chain,
        by="arm",
        metric="score",
        baseline="base",
        on="task",
        attempts="latest",
        resamples=100,
    )
    by_arm = dict(res_latest.to_list("group", "mean"))
    assert by_arm["base"] == 1.0
    assert by_arm["cand"] == 0.0

    # attempts="all" without attempt in on -> ValueError
    with pytest.raises(ValueError, match="attempt"):
        evals.compare(
            chain,
            by="arm",
            metric="score",
            baseline="base",
            on="task",
            attempts="all",
            resamples=100,
        )

    # attempts="all" with explicit ("task", "attempt") -> succeeds 1:1
    res_all = evals.compare(
        chain,
        by="arm",
        metric="score",
        baseline="base",
        on=("task", "attempt"),
        attempts="all",
        resamples=100,
    )
    by_arm_all = dict(res_all.to_list("group", "n"))
    assert by_arm_all["base"] == 2
    assert by_arm_all["cand"] == 2

    # Duplicate ("task", "attempt") under attempts="all" -> ValueError
    dup_chain = dc.read_values(
        arm=["base", "base", "cand"],
        task=["t1", "t1", "t1"],
        attempt=[1, 1, 1],
        score=[Score(passed=True), Score(passed=False), Score(passed=True)],
        session=test_session,
    )
    with pytest.raises(ValueError, match="1:1"):
        evals.compare(
            dup_chain,
            by="arm",
            metric="score",
            baseline="base",
            on=("task", "attempt"),
            attempts="all",
            resamples=100,
        )


def test_compare_holm_and_bonferroni_correction(test_session):
    tasks = [f"t{i}" for i in range(10)]
    base = [Score(passed=False)] * 10
    cand1 = [Score(passed=True)] * 9 + [Score(passed=False)]  # c=9, p=2/512
    cand2 = [Score(passed=True)] * 7 + [Score(passed=False)] * 3  # c=7, p=2/128
    chain = dc.read_values(
        arm=["base"] * 10 + ["c1"] * 10 + ["c2"] * 10,
        task=tasks * 3,
        score=base + cand1 + cand2,
        session=test_session,
    )
    holm = {
        r[0]: (r[1], r[2])
        for r in evals.compare(
            chain,
            by="arm",
            metric="score",
            baseline="base",
            on="task",
            correction="holm",
            resamples=100,
        ).to_list("group", "p_value", "p_adj")
    }
    p1 = 2.0 * (0.5**9)
    p2 = 2.0 * (0.5**7)
    assert math.isclose(holm["c1"][0], p1)
    assert math.isclose(holm["c1"][1], min(1.0, 2.0 * p1))
    assert math.isclose(holm["c2"][0], p2)
    assert math.isclose(holm["c2"][1], max(2.0 * p1, 1.0 * p2))

    bonf = {
        r[0]: r[1]
        for r in evals.compare(
            chain,
            by="arm",
            metric="score",
            baseline="base",
            on="task",
            correction="bonferroni",
            resamples=100,
        ).to_list("group", "p_adj")
    }
    assert math.isclose(bonf["c2"], min(1.0, 2.0 * p2))


def test_stats_regressions_pvalues_clusters_projections_and_types(test_session):
    # #2: n=1 per group returns p_value=None (never 0.0).
    c_tiny = dc.read_values(arm=["a", "b"], score=[0.0, 1.0], session=test_session)
    tiny_res = dict(
        evals.compare(
            c_tiny, by="arm", metric="score", baseline="a", resamples=100
        ).to_list("group", "p_value")
    )
    assert tiny_res["b"] is None

    # #3: paired + cluster_on with 1 cluster returns p_value=None (not McNemar 1e-30).
    n_pairs = 50
    c_one_cl = dc.read_values(
        arm=["base"] * n_pairs + ["cand"] * n_pairs,
        pair=[f"p{i}" for i in range(n_pairs)] * 2,
        task=["only_task"] * (2 * n_pairs),
        score=[Score(passed=False)] * n_pairs + [Score(passed=True)] * n_pairs,
        session=test_session,
    )
    cl_res = dict(
        evals.compare(
            c_one_cl,
            by="arm",
            metric="score",
            baseline="base",
            on="pair",
            cluster_on="task",
            resamples=100,
        ).to_list("group", "p_value")
    )
    assert cl_res["cand"] is None

    # #4: n_unpaired counts misses on BOTH sides + n_matched reported.
    c_asym = dc.read_values(
        arm=["base", "base", "cand"],
        pair=["a", "b", "a"],
        score=[Score(passed=True), Score(passed=False), Score(passed=True)],
        session=test_session,
    )
    asym = {
        r[0]: (r[1], r[2])
        for r in evals.compare(
            c_asym,
            by="arm",
            metric="score",
            baseline="base",
            on="pair",
            resamples=50,
        ).to_list("group", "n_unpaired", "n_matched")
    }
    assert asym["base"] == (1, None)
    assert asym["cand"] == (1, 1)

    # #5 & #33: duplicate column projections do not crash.
    c_dup = dc.read_values(
        arm=["a", "a", "b", "b"], v=[1.0, 0.0, 1.0, 1.0], session=test_session
    )
    assert (
        len(
            list(
                evals.compare(
                    c_dup, by="arm", metric="v", cluster_on="arm", resamples=50
                ).to_values("group")
            )
        )
        == 2
    )

    # #15: Outcome(status="incomplete") is unscored in compare().
    c_inc = dc.read_values(
        arm=["a", "a"],
        outcome=[Outcome(status="success"), Outcome(status="incomplete")],
        session=test_session,
    )
    inc_row = next(
        iter(
            evals.compare(c_inc, by="arm", metric="outcome", resamples=50).to_list(
                "n", "mean", "n_unscored"
            )
        )
    )
    assert inc_row == (1, 1.0, 1)

    # #16: datetime grouping column works without UdfError.
    dt1 = datetime(2026, 1, 1, tzinfo=UTC)
    dt2 = datetime(2026, 1, 2, tzinfo=UTC)
    c_dt = dc.read_values(ts=[dt1, dt2], v=[1.0, 0.0], session=test_session)
    dt_groups = set(
        evals.compare(c_dt, by="ts", metric="v", resamples=50).to_values("group")
    )
    assert dt_groups == {dt1, dt2}

    # #17: unpaired compare ignores unrelated attempt="training".
    c_att = dc.read_values(
        arm=["a", "a"],
        attempt=["training", "training"],
        v=[1.0, 0.0],
        session=test_session,
    )
    att_n = list(
        evals.compare(c_att, by="arm", metric="v", resamples=50).to_values("n")
    )
    assert att_n == [2]

    # #18: paired cluster_on disagreement raises ValueError.
    c_cl_bad = dc.read_values(
        arm=["base", "cand"],
        pair=["p1", "p1"],
        task=["A", "B"],
        score=[Score(passed=True), Score(passed=True)],
        session=test_session,
    )
    with pytest.raises(ValueError, match="disagree on cluster_on"):
        evals.compare(
            c_cl_bad,
            by="arm",
            metric="score",
            baseline="base",
            on="pair",
            cluster_on="task",
            resamples=50,
        )

    # #19: cluster_on=None rows do not collapse into a single fake cluster.
    c_none_cl = dc.read_values(
        arm=["a", "a"],
        task=[None, None],
        v=[0.0, 1.0],
        output={"arm": str, "task": str | None, "v": float},
        session=test_session,
    )
    ci_row = next(
        iter(
            evals.compare(
                c_none_cl, by="arm", metric="v", cluster_on="task", resamples=100
            ).to_list("ci_low", "ci_high")
        )
    )
    assert ci_row == (None, None)

    # #34: attempts="all" without attempt key raises even on empty chain.
    empty = dc.read_records(
        [], schema={"arm": str, "task": str, "v": float}, session=test_session
    )
    with pytest.raises(ValueError, match="attempt"):
        evals.compare(empty, by="arm", metric="v", on="task", attempts="all")

    # #35: exact log-space McNemar works for n > 1000 without underflow.
    p_big = _mcnemar_exact_p(500, 600)
    assert 0.0 < p_big < 0.01


def test_compare_diagnostic_sensor_failures_are_unscored(test_session):
    bad_dur = checks.sensors("summary", expect={"/cam": 30.0}).evaluate(
        McapSummary(topics=[], messages=0, start=0, end=0, duration=0.0)
    )
    bad_sum = checks.sensors("summary", expect={"/cam": 30.0}).evaluate(
        {"duration": 1.0, "topics": [{"topic": "/cam", "messages": -1}]}
    )
    diag_chain = dc.read_values(
        arm=["a", "a", "a"],
        chk=[
            Check(passed=True, findings=[], source="checks.sensors"),
            bad_dur,
            bad_sum,
        ],
        output={"arm": str, "chk": Check},
        session=test_session,
    )
    cmp_row = next(
        iter(
            evals.compare(diag_chain, by="arm", metric="chk", resamples=0).to_list(
                "n", "mean", "n_unscored"
            )
        )
    )
    assert cmp_row == (1, pytest.approx(1.0), 2)
