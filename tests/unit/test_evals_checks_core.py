import json
import logging
import os
import pickle
import subprocess
import sys
from typing import Any, cast

import pytest
from pydantic import ValidationError

import datachain as dc
from datachain import checks, evals
from datachain.checks import Check
from datachain.evals import Score
from datachain.evals.judges import JudgeSpec, _sanitize_error
from datachain.lib.data_model import DataModel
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
    assert sorted(evals.__all__) == ["Score", "Windowed", "judge"]
    assert not hasattr(evals, "compute_input_hash")
    assert not hasattr(evals, "Outcome")
    assert not hasattr(evals, "Issue")
    assert sorted(checks.__all__) == ["Check", "canary", "secrets"]
    assert not hasattr(checks, "Finding")
    assert not hasattr(checks, "sensors")
    assert not hasattr(checks, "compatible")

    for name in ("Score", "Check"):
        assert name in BUILTIN_MODELS
        assert ModelStore.get(name) is not None

    score = Score(value=1.0, status="ok", reason="clean run")
    chk = Check(
        passed=False,
        rules=["openai"],
        details=["offset 7 [redacted]"],
    )
    row = next(
        iter(
            dc.read_values(
                score=[score],
                chk=[chk],
                session=test_session,
            ).to_list("score", "chk")
        )
    )
    assert row[0] == score
    assert row[1] == chk


def test_judge_llm_resolution_and_validation(fake_llm, test_session):
    spec = evals.judge("text", "Is it good?")
    assert spec.llm is None
    assert spec.retries == 2
    assert spec.include_usage is False

    for bad_llm in ("", "   "):
        with pytest.raises(ValueError, match="non-empty 'provider/model'"):
            evals.judge("text", "Is it good?", llm=bad_llm)

    with pytest.raises(ValueError, match="on_error"):
        evals.judge("text", "ok?", llm="openai/gpt-4o-mini", on_error="null")

    with pytest.raises(ValueError, match="include_usage"):
        evals.judge("text", "ok?", include_usage="yes")  # type: ignore[arg-type]

    with pytest.raises(LLMConfigError, match="no model configured"):
        _run_judge(test_session, ["a"], spec=spec)

    with pytest.raises(LLMConfigError, match="no model configured"):
        _run_judge(test_session, ["a"], spec=spec, llm_settings="")

    fake_llm.structured_overrides["_PassFailVerdict"] = json.dumps(
        {"passed": True, "rationale": "ok"}
    )
    s_settings = _run_judge(
        test_session, ["hi"], spec=spec, llm_settings="openai/gpt-4o-mini"
    )[0]
    assert fake_llm.calls[-1]["model"] == "openai/gpt-4o-mini"
    assert s_settings == Score(value=1.0, status="ok", reason="ok")
    assert (
        spec.identity("openai/gpt-4o-mini")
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
    assert s_override == Score(value=1.0, status="ok", reason="ok")
    assert spec.identity("anthropic/claude") != spec.identity("openai/gpt-4o-mini")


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


def test_judge_identity_determinism_and_secret_stripping():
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
    assert base.identity() != _j(include_usage=True).identity()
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

    plain_spec = evals.judge("text", "ok?", llm="openai/gpt-4o-mini")
    assert plain_spec.identity(
        "openai/gpt-4o-mini", {"temperature": 0.1, "api_key": "sk-1"}
    ) != plain_spec.identity(
        "openai/gpt-4o-mini", {"temperature": 0.9, "api_key": "sk-2"}
    )


def test_judge_pass_fail_none_and_include_usage(fake_llm, test_session):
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
        include_usage=True,
    )
    assert spec.output_count == 2
    rows = list(
        dc.read_values(
            text=["arm placed cube cleanly", None],
            task=["pick_cube", "pick_cube"],
            output={"text": str | None, "task": str},
            session=test_session,
        )
        .map(spec, output=["grade", "usage"])
        .to_iter("grade", "usage")
    )
    assert len(fake_llm.calls) == 1

    (ok, ok_usage), (missing, missing_usage) = rows
    assert ok == Score(value=1.0, status="ok", reason="looks safe")
    assert ok_usage.input_tokens == 11
    assert ok_usage.model == "google/gemini-2.5-flash-fallback"

    assert missing == Score(value=None, status="error", reason="missing_input")
    assert missing_usage == Usage()

    # Non-UTF-8 bytes model serialization error is isolated in Score(status="error").
    b_score = _run_judge(
        test_session,
        [_ModelWithBytes(data=b"\xff\xfe")],
        col="m",
        prompt="ok?",
        llm="openai/gpt-4o-mini",
    )[0]
    assert b_score.status == "error"
    assert b_score.value is None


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
    assert s == Score(value=0.75, status="ok", reason="mostly done")

    fake_llm.fatal_status = 500
    err_score = _run_judge(
        test_session,
        ["trial 2"],
        prompt="Rate 0..1",
        llm="openai/gpt-4o-mini",
        kind="score",
    )[0]
    assert err_score.status == "error"
    assert err_score.value is None
    assert "500" in err_score.reason

    fake_llm.fatal_status = None
    fake_llm.response_model = "openai/fallback-model"
    fake_llm.invalid_json_attempts = 1
    (parse_err, parse_usage) = next(
        iter(
            dc.read_values(text=["hello"], session=test_session)
            .map(
                evals.judge(
                    "text",
                    "ok?",
                    llm="openai/primary",
                    fallback="openai/fallback-model",
                    include_usage=True,
                ),
                output=["grade", "usage"],
            )
            .to_iter("grade", "usage")
        )
    )
    assert parse_err.status == "error"
    assert parse_err.value is None
    assert parse_usage.model == "openai/fallback-model"
    assert parse_usage.input_tokens == 11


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


def test_judge_and_checks_reject_batch_map(test_session):
    chain = dc.read_values(text=["hi"], session=test_session)
    with pytest.raises(DataChainParamsError):
        chain.batch_map(
            s=evals.judge("text", "ok?", llm="openai/gpt-4o-mini"),
            batch=2,
        )
    with pytest.raises(DataChainParamsError):
        chain.batch_map(s=checks.secrets("text"), batch=2)


@pytest.mark.parametrize(
    "snippet",
    [
        (
            "import sys, datachain.evals as ev; "
            "assert 'numpy' not in sys.modules; "
            "assert 'datachain.llm.engine' not in sys.modules; "
            "assert ev.Score.__name__ == 'Score'; "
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
    assert san.status == "error"
    for secret in ("SECRET123", "tok_secret_xyz", "user:pw", "RAW_KEY_789"):
        assert secret not in san.reason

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


def test_score_status_validation_and_roundtrip(test_session):
    ok_score = Score(value=1.0)
    assert ok_score.status == "ok"
    assert ok_score.reason == ""

    abstain_score = Score(status="abstain", reason="video occluded")
    err_score = Score(status="error", reason="provider timeout")

    for bad_kwargs in (
        {"status": "ok"},
        {"value": 1.0, "status": "abstain"},
        {"value": 0.0, "status": "error"},
        {"value": float("nan"), "status": "ok"},
    ):
        with pytest.raises(ValidationError):
            Score(**bad_kwargs)  # type: ignore[arg-type]

    rows = dc.read_values(
        score=[ok_score, abstain_score, err_score],
        session=test_session,
    ).to_values("score")
    assert rows == [ok_score, abstain_score, err_score]

    from datachain.lib.signal_schema import SignalSchema

    assert list(SignalSchema({"score": Score}).to_udf_spec()) == [
        "score__value",
        "score__status",
        "score__reason",
    ]
    status_sql = SignalSchema({"score": Score | None}).to_udf_spec()["score__status"]
    assert getattr(status_sql, "dc_nullable", False) is True
    assert dc.read_values(
        score=[ok_score, None],
        output={"score": Score | None},
        session=test_session,
    ).to_values("score") == [ok_score, None]

    # Save / read_dataset / left-merge / partial select hydration with @model_validator.
    left = dc.read_values(k=[1, 2], session=test_session)
    right = dc.read_values(k=[1], score=[ok_score], session=test_session)
    left.merge(right, on="k", inner=False).save("score_left_merge")
    reloaded = dc.read_dataset("score_left_merge", session=test_session)
    assert sorted(reloaded.to_list("k", "score"), key=lambda r: r[0]) == [
        (1, ok_score),
        (2, None),
    ]
    assert set(reloaded.select("score.status").to_values("score.status")) == {
        "ok",
        None,
    }
    assert reloaded.select_except("score.value").count() == 2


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
        "expected_status",
        "expected_value",
        "reason_sub",
    ),
    [
        (
            "pass_fail",
            "_PassFailAbstainVerdict",
            {"verdict": "abstain", "rationale": "camera occluded"},
            "abstain",
            None,
            "camera occluded",
        ),
        (
            "pass_fail",
            "_PassFailAbstainVerdict",
            {"verdict": "pass", "rationale": "clean grasp"},
            "ok",
            1.0,
            "clean grasp",
        ),
        (
            "pass_fail",
            "_PassFailAbstainVerdict",
            {"verdict": "fail", "rationale": "dropped"},
            "ok",
            0.0,
            "dropped",
        ),
        (
            "score",
            "_NumericAbstainVerdict",
            {"abstain": True, "value": None, "rationale": "missing transcript"},
            "abstain",
            None,
            "missing transcript",
        ),
        (
            "score",
            "_NumericAbstainVerdict",
            {"abstain": True, "value": 0.65, "rationale": "uncertain"},
            "abstain",
            None,
            "uncertain",
        ),
        (
            "score",
            "_NumericAbstainVerdict",
            {"abstain": False, "value": 0.8, "rationale": "solid"},
            "ok",
            0.8,
            "solid",
        ),
        (
            "score",
            "_NumericAbstainVerdict",
            {"abstain": False, "value": None, "rationale": "forgot score"},
            "error",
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
    expected_status,
    expected_value,
    reason_sub,
):
    fake_llm.structured_overrides[schema_name] = json.dumps(payload)
    score = _run_judge(
        test_session,
        ["sample"],
        llm="openai/gpt-4o-mini",
        kind=kind,
        allow_abstain=True,
    )[0]
    assert score.status == expected_status
    assert score.value == expected_value
    assert reason_sub in score.reason


def test_checks_adapter_pickle_immutability_and_validation():
    sec = checks.secrets("text", rules=["openai", "github"], allow=["a"])
    can = checks.canary("text", strings=["MARK"])

    assert sec.input_columns() == ["text"]
    assert sec.output_count == 1
    assert can.input_columns() == ["text"]
    assert pickle.loads(pickle.dumps(sec)).identity() == sec.identity()  # noqa: S301
    assert pickle.loads(pickle.dumps(can)).identity() == can.identity()  # noqa: S301

    # Canary identity ignores marker order/duplicates while keeping [] != None.
    assert (
        checks.canary("text", strings=["b", "a", "a"]).identity()
        == checks.canary("text", strings=["a", "b"]).identity()
    )
    assert (
        checks.canary("text", strings=[]).identity()
        != checks.canary("text", strings=None).identity()
    )

    # Salt is isolated on construction and config is snapshotted at bind time.
    salt_before = sec.identity()
    sec.salt.append("mutated")
    assert sec.identity() != salt_before
    from datachain.checks.spec import _RowCheck

    shared_salt = ["v1"]
    rc = _RowCheck(
        "checks.custom", "text", lambda v: Check(passed=True), {}, shared_salt
    )
    shared_salt.append("v2")
    assert rc.salt == ["v1"]

    # Bind-time snapshot isolates bound runner from post-bind config mutation.
    fn_sec = sec.bind(BindContext(Settings(), None))
    assert fn_sec.__name__ == "checks_secrets"
    sec.config["allow"] = ("sk-" + "x" * 20,)
    assert fn_sec("sk-" + "x" * 20).passed is False

    for bad_col in ("", None):
        for factory in (checks.secrets, checks.canary):
            with pytest.raises(ValueError, match="col must be a non-empty column name"):
                factory(bad_col)  # type: ignore[arg-type]


def test_judge_bind_params_isolation():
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
    assert missing == Score(value=None, status="error", reason="missing_input")
    assert calls == 0
    # Callable llm_params failure is isolated in Score(status="error").
    failed = fn("hello")
    assert failed == Score(
        value=None, status="error", reason="RuntimeError: sts expired"
    )
    assert calls == 1

    # Invalid context rejected at construction.
    for bad_ctx in ("", 123):
        with pytest.raises(ValueError, match="context"):
            evals.judge("text", "ok?", context=bad_ctx)  # type: ignore[arg-type]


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
    assert loaded == [Score(value=0.0, status="ok", reason="fallback_b")]
