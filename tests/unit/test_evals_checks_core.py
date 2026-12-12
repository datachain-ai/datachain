import json
import logging
import os
import subprocess
import sys
from typing import Any, cast

import pytest
from pydantic import ConfigDict

import datachain as dc
from datachain import checks, evals
from datachain.checks import Check, Finding
from datachain.evals import Issue, Outcome, Score
from datachain.evals.judges import JudgeSpec, _compute_input_hash, _sanitize_error
from datachain.lib.data_model import DataModel
from datachain.lib.file import File, VideoFile, VideoFragment, VideoFrame
from datachain.lib.mcap import McapSummary, McapTopic
from datachain.lib.model_store import BUILTIN_MODELS, ModelStore
from datachain.lib.settings import Settings
from datachain.lib.udf import BindContext
from datachain.lib.utils import DataChainParamsError
from datachain.llm import engine
from datachain.llm.spec import LLMConfigError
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
    spec: JudgeSpec | None = None,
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
        "Outcome",
        "Score",
        "Windowed",
        "judge",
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
        JudgeSpec("text", "Is it good?", params={kwarg: val})
    assert expected_hint in str(spec_exc.value)


def test_judge_identity_determinism_and_secret_stripping(fake_llm, test_session):
    def _j(**overrides: Any) -> JudgeSpec:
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
    # Raising retries invalidates cached error scores.
    assert base.identity() != _j(retries=5).identity()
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
    assert s_base.config_hash != s_retry.config_hash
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
            "from datachain.evals.judges import Windowed; "
            "import datachain as dc; "
            "assert callable(dc.evals.judge); "
            "assert dc.evals.Windowed is Windowed"
        ),
        (
            "import sys, datachain.checks as ch; "
            "assert ch.Check.__name__ == 'Check'; "
            "assert 'datachain.checks.security' not in sys.modules"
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

    err_extra = _sanitize_error(
        RuntimeError(
            "Authorization: Basic dXNlcjpwYXNz "
            "postgres://alice:pw@db.example/app "
            "AIzaSyA123456789012345678901234567890 "
            "ghp_1234567890abcdef123456 "
            "hf_1234567890abcdef1234 "
            "AKIAIOSFODNN7REALKEY "
            "password=123456 max token: 8192"
        )
    )
    for leaked in (
        "dXNlcjpwYXNz",
        "alice:pw",
        "AIzaSyA",
        "ghp_1234567890",
        "hf_1234567890",
        "AKIAIOSFODNN7REALKEY",
        "123456",
    ):
        assert leaked not in err_extra
    assert "max token: 8192" in err_extra

    err_prefixed = _sanitize_error(
        RuntimeError(
            '{"Authorization": "Basic dXNlcjpwYXNz"} '
            'x-aws-secret-access-key: wJalrXU {\\"api_key\\": \\"esc_secret\\"} '
            "OPENAI_API_KEY=custom_key_999 client_secret=oauth_secret "
            'db_password=pg_pass_1 {"api_key": "unterminated_secret'
        )
    )
    for leaked in (
        "dXNlcjpwYXNz",
        "wJalrXU",
        "esc_secret",
        "custom_key_999",
        "oauth_secret",
        "pg_pass_1",
        "unterminated_secret",
    ):
        assert leaked not in err_prefixed

    plain_msg = "Basic auth failed; use basic authentication; bearer of bad news"
    assert plain_msg in _sanitize_error(RuntimeError(plain_msg))

    import time

    for adv in ("A" * 100_000, "https://" * 10_000):
        t0 = time.perf_counter()
        _sanitize_error(RuntimeError(adv))
        assert (time.perf_counter() - t0) < 0.2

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

    abstain_score = Score(
        value=None,
        passed=None,
        verdict="abstain",
        rationale="video occluded",
    )
    pass_score = Score(value=1.0, passed=True, verdict="pass")
    rows = dc.read_values(
        score=[default_score, abstain_score, pass_score],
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

    from datachain.lib.signal_schema import SignalSchema

    verdict_sql = SignalSchema({"score": Score}).to_udf_spec()["score__verdict"]
    assert getattr(verdict_sql, "dc_nullable", False) is True
    assert test_session.catalog.warehouse.column_default(verdict_sql) is None
    outcome_status_sql = SignalSchema({"outcome": Outcome | None}).to_udf_spec()[
        "outcome__status"
    ]
    assert getattr(outcome_status_sql, "dc_nullable", False) is True
    assert dc.read_values(
        outcome=[Outcome(status="success"), None],
        output={"outcome": Outcome | None},
        session=test_session,
    ).to_values("outcome") == [Outcome(status="success"), None]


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
    # meta_col works on chains that do NOT have a summary column at all.
    mres = (
        dc.read_values(
            meta=[good_meta, incomplete_meta, None],
            output={"meta": _MockEpisodeMeta | None},
            session=test_session,
        )
        .map(
            s=checks.sensors(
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

    # Exact float tolerance boundary (77/10 = 7.7 Hz = 7.0 + 10%) must pass.
    boundary = checks.sensors(expect={"/a": 7.0}, tolerance=0.1).evaluate(
        {"duration": 10.0, "topics": [{"topic": "/a", "messages": 77}]}
    )
    assert boundary.passed is True


def _bad_summary(duration: Any, messages: Any = 30) -> dict[str, Any]:
    return {"duration": duration, "topics": [{"topic": "/cam", "messages": messages}]}


def _bad_meta(count: Any, end_ns: int = 1_000_000_000) -> dict[str, Any]:
    return {
        "topic_counts": {"/cam": count},
        "start_log_time_ns": 0,
        "end_log_time_ns": end_ns,
    }


@pytest.mark.parametrize(
    ("meta_col", "val", "expected_rule"),
    [
        (None, _bad_summary(float("nan"), 300), "invalid_duration"),
        (
            None,
            McapSummary(topics=[], messages=0, start=0, end=0, duration=0.0),
            "invalid_duration",
        ),
        (None, _bad_summary(10**400), "invalid_duration"),
        (None, _bad_summary(1.0, -1), "invalid_summary"),
        (None, _bad_summary(1.0, float("inf")), "invalid_summary"),
        (None, _bad_summary(1.0, 9.9), "invalid_summary"),
        ("meta", _bad_meta("not_an_int"), "insufficient_episode_metadata"),
        ("meta", _bad_meta(9.9), "insufficient_episode_metadata"),
        ("meta", _bad_meta(30, 10**400), "insufficient_episode_metadata"),
    ],
)
def test_checks_sensors_invalid_inputs(meta_col, val, expected_rule):
    res = checks.sensors("summary", expect={"/cam": 30.0}, meta_col=meta_col).evaluate(
        val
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


def test_checks_input_columns_immutability_and_validation(tmp_path):
    sec = checks.secrets("text", rules=["openai", "github"], allow=["a"])
    can_default = checks.canary("text")
    sen = checks.sensors(
        "summary", expect={"/cam": 30.0}, tolerance=0.2, meta_col="meta"
    )
    feats = {"a": {"dtype": "float32", "shape": [1, 0], "names": ("x", "y")}}
    comp = checks.compatible(robot_type="so101", fps=30.0, features=feats)

    assert sec.input_columns() == ["text"]
    assert can_default.input_columns() == ["text"]
    assert sen.input_columns() == ["meta"]
    assert comp.input_columns() == ["source"]

    # Mutating caller features or spec after bind() must not affect bound check.
    feats["a"]["shape"].append(99)
    bound_sen = checks.sensors(expect={"/cam": 30.0})
    fn_sen = bound_sen.bind(BindContext(Settings(), None))
    bound_sen.expect["/cam"] = 999.0  # type: ignore[attr-defined]
    assert fn_sen(
        {"duration": 1.0, "topics": [{"topic": "/cam", "messages": 30}]}
    ).passed

    # bool must not match int inside list shapes or dict names; tuple names match list.
    assert not comp.evaluate(
        {
            "robot_type": "so101",
            "fps": 30.0,
            "features": {
                "a": {"dtype": "float32", "shape": [True, False], "names": ["x", "y"]}
            },
        }
    ).passed
    dict_comp = checks.compatible(features={"a": {"names": {"k": [1]}}})
    assert not dict_comp.evaluate({"features": {"a": {"names": {"k": [True]}}}}).passed
    assert comp.evaluate(
        {
            "robot_type": "so101",
            "fps": 30.0,
            "features": {
                "a": {"dtype": "float32", "shape": [1, 0], "names": ["x", "y"]}
            },
        }
    ).passed

    # Path objects work for like=.
    info_dir = tmp_path / "ds_path"
    (info_dir / "meta").mkdir(parents=True)
    (info_dir / "meta" / "info.json").write_text(json.dumps({"fps": 20.0}))
    assert checks.compatible(like=info_dir).evaluate({"fps": 20.0}).passed

    for bad_col in ("", None):
        for fn in (
            checks.secrets,
            checks.canary,
            lambda c: checks.sensors(c, expect={"/cam": 30.0}),
            lambda c: checks.compatible(c, fps=30.0),
        ):
            with pytest.raises(ValueError, match="col must be a non-empty column name"):
                fn(bad_col)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="meta_col"):
        checks.sensors(expect={"/cam": 30.0}, meta_col="")


def test_checks_robotics_validation_uri_and_malformed_inputs(tmp_path):
    # Sensors config validation & overflow rate.
    for bad_kwargs in (
        {"expect": {}},
        {"expect": {"": 10.0}},
        {"expect": {"/a": -1}},
        {"expect": {"/a": True}},
        {"expect": {"/a": 10.0}, "tolerance": -0.1},
        {"expect": {"/a": 10.0}, "meta_col": "summary"},
    ):
        with pytest.raises(ValueError):
            checks.sensors(**bad_kwargs)  # type: ignore[arg-type]
    ov = checks.sensors(expect={"/a": 10.0}).evaluate(
        {"duration": 1.0, "topics": [{"topic": "/a", "messages": 10**400}]}
    )
    assert [f.rule for f in ov.findings] == ["rate_out_of_tolerance"]

    # Compatible like= via file:// URI, direct info.json path, and non-dict JSON error.
    ds = tmp_path / "lerobot_uri"
    (ds / "meta").mkdir(parents=True)
    info_file = ds / "meta" / "info.json"
    info_file.write_text(json.dumps({"fps": 15.0}))
    assert checks.compatible(like=ds.as_uri()).evaluate({"fps": 15.0}).passed
    assert checks.compatible(like=info_file).evaluate({"fps": 15.0}).passed

    bad_dir = tmp_path / "bad_json"
    (bad_dir / "meta").mkdir(parents=True)
    (bad_dir / "meta" / "info.json").write_text("[1, 2, 3]")
    with pytest.raises(ValueError, match="expected JSON object"):
        checks.compatible(like=bad_dir)

    # Malformed features_json / missing features / non-dict feature entry.
    feat_chk = checks.compatible(features={"a": {"dtype": "float32"}})
    for bad_src, expected_rule in (
        ({"features_json": "{bad"}, "invalid_features_json"),
        ({"features_json": "[1, 2]"}, "invalid_features_json"),
        ({}, "invalid_features_json"),
        ({"features": {"a": "not-a-dict"}}, "invalid_feature_spec"),
    ):
        res = feat_chk.evaluate(bad_src)
        assert not res.passed
        assert [f.rule for f in res.findings] == [expected_rule]


def test_judge_bind_params_isolation_and_input_hash_edge_cases(tmp_path):
    calls = 0

    def _boom_params():
        nonlocal calls
        calls += 1
        raise RuntimeError("sts expired")

    fn = evals.judge("text", "ok?").bind(
        BindContext(Settings(llm="openai/gpt-4o-mini", llm_params=_boom_params), None)
    )
    assert fn.__name__ == "evals_judge"
    # None input must not invoke llm_params.
    missing = fn(None)
    assert missing.error == "missing_input"
    assert calls == 0
    # Callable llm_params failure is isolated in Score.error.
    failed = fn("hello")
    assert failed.error == "RuntimeError: sts expired"
    assert calls == 1

    # Invalid context rejected at construction.
    for bad_ctx in ("", 123):
        with pytest.raises(ValueError, match="context"):
            evals.judge("text", "ok?", context=bad_ctx)  # type: ignore[arg-type]

    # Extra fields, dict key types/order, sets, cycles, and local file edits.
    class _Extra(DataModel):
        model_config = ConfigDict(extra="allow")
        x: int

    assert _compute_input_hash(_Extra(x=1, a="1")) != _compute_input_hash(
        _Extra(x=1, a="2")
    )
    assert _compute_input_hash({1: "a"}) != _compute_input_hash({"1": "a"})
    assert _compute_input_hash({1: "a", "1": "b"}) == _compute_input_hash(
        {"1": "b", 1: "a"}
    )
    assert _compute_input_hash({1, 2, 3}) == _compute_input_hash({3, 1, 2})
    cyc: dict[str, Any] = {}
    cyc["self"] = cyc
    assert isinstance(_compute_input_hash(cyc), str)

    p = tmp_path / "local.txt"
    p.write_text("aaa")
    h1 = _compute_input_hash(File.at(p))
    p.write_text("bbb")
    h2 = _compute_input_hash(File.at(p))
    assert h1 != h2
    # Empty File(path="") inside context/model must not raise FileError.
    assert isinstance(
        _compute_input_hash(
            "hello", _ModelWithFileAndLabel(file=File(path=""), label="x")
        ),
        str,
    )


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
