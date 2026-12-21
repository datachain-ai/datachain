"""Offline showcase of `datachain.checks` and `datachain.evals`.

Runs completely locally without API keys or network access. Demonstrates:
- Automated quality/safety checks: `dc.checks.{secrets, pii, patterns, schema}`
- Preference pair mining: `dc.evals.pair_by`
- Statistical model comparison & regression diffs: `dc.evals.{compare, diff}`
- Judge calibration against human gold labels: `dc.evals.validate`
- Multi-attempt reliability metrics: `dc.evals.{pass_at_k, pass_hat_k}`
"""

from pydantic import BaseModel

import datachain as dc


class AnswerPayload(BaseModel):
    answer: str
    confidence: float


def demo_checks() -> None:
    print("=== 1. Data quality & safety checks (`dc.checks`) ===")
    rows = dc.read_values(
        row_id=["r1", "r2", "r3", "r4"],
        text=[
            "Summary: reset your password in Settings. END",
            "Contact alice@example.com for billing help. END",
            "Use token ghp_1234567890abcdef1234567890abcdef1234 to log in.",
            "TODO: finish drafting reply",
        ],
        payload=[
            '{"answer": "Settings -> Password", "confidence": 0.95}',
            '{"answer": "Email support", "confidence": 0.80}',
            '{"answer": "Use token"}',  # missing required `confidence`
            "not valid json",
        ],
    )

    checked = rows.map(
        no_secrets=dc.checks.secrets("text"),
        no_pii=dc.checks.pii("text"),
        no_todos=dc.checks.patterns("text", {"todo": r"\bTODO\b"}, mode="forbid"),
        has_end=dc.checks.patterns("text", {"end_marker": r"\bEND\b"}, mode="require"),
        valid_json=dc.checks.schema("payload", AnswerPayload),
    )
    checked.select(
        "row_id",
        "no_secrets.status",
        "no_pii.status",
        "no_todos.status",
        "has_end.status",
        "valid_json.status",
    ).order_by("row_id").show()


def demo_evals() -> None:
    # 2. Preference pair mining (`dc.evals.pair_by`)
    print("\n=== 2. Preference pairs (`dc.evals.pair_by`) ===")
    candidates = dc.read_values(
        prompt_id=["p1", "p1", "p1", "p2", "p2"],
        model=["m_small", "m_mid", "m_large", "m_small", "m_large"],
        response=[
            "Maybe check docs.",
            "Run `pytest -k foo` to test.",
            "Run `pytest -k foo -q` and inspect the traceback.",
            "Not sure.",
            "Use `dc.read_parquet(path).filter(...)`.",
        ],
        reward=[0.2, 0.7, 0.95, 0.1, 0.9],
    )
    pairs = dc.evals.pair_by(
        candidates,
        by="prompt_id",
        score="reward",
        value="response",
        k=1,
        min_margin=0.2,
        names=("chosen", "rejected"),
    )
    pairs.select("prompt_id", "chosen", "rejected").order_by("prompt_id").show()

    # 3. Statistical arm comparison (`dc.evals.compare`) and item diff (`dc.evals.diff`)
    print("\n=== 3. Model comparison (`compare`) & regressions (`diff`) ===")
    eval_runs = dc.read_values(
        prompt_id=["p1", "p2", "p3", "p4", "p5", "p1", "p2", "p3", "p4", "p5"],
        arm=["v1", "v1", "v1", "v1", "v1", "v2", "v2", "v2", "v2", "v2"],
        grade=[
            dc.evals.Score(value=1.0, status="ok"),
            dc.evals.Score(value=0.0, status="ok"),
            dc.evals.Score(value=1.0, status="ok"),
            dc.evals.Score(value=0.0, status="ok"),
            dc.evals.Score(value=0.0, status="ok"),
            dc.evals.Score(value=1.0, status="ok"),
            dc.evals.Score(value=1.0, status="ok"),
            dc.evals.Score(value=0.0, status="ok"),
            dc.evals.Score(value=1.0, status="ok"),
            dc.evals.Score(value=1.0, status="ok"),
        ],
    )
    dc.evals.compare(
        eval_runs,
        by="arm",
        metric="grade",
        baseline="v1",
        on="prompt_id",
        resamples=200,
        seed=0,
    ).select("group", "n", "mean", "delta", "ci_low", "ci_high").show()

    dc.evals.diff(
        eval_runs,
        by="arm",
        baseline="v1",
        candidate="v2",
        metric="grade",
        on="prompt_id",
    ).order_by("prompt_id").show()

    # 4. Judge calibration against human labels (`dc.evals.validate`)
    print("\n=== 4. Judge calibration (`dc.evals.validate`) ===")
    calibration = dc.read_values(
        judge_score=[
            dc.evals.Score(value=1.0, status="ok"),
            dc.evals.Score(value=1.0, status="ok"),
            dc.evals.Score(value=0.0, status="ok"),
            dc.evals.Score(value=0.0, status="ok"),
            dc.evals.Score(value=1.0, status="ok"),
        ],
        human_pass=[True, True, False, False, False],
    )
    dc.evals.validate(calibration, pred="judge_score", gold="human_pass").show()

    # 5. Multi-attempt reliability: `dc.evals.pass_at_k` & `dc.evals.pass_hat_k`
    print("\n=== 5. Reliability metrics (`pass_at_k` and `pass_hat_k`) ===")
    attempts = dc.read_values(
        task=["easy"] * 5 + ["flaky"] * 5,
        passed=[1, 1, 1, 1, 1, 1, 0, 1, 0, 0],
    )
    (
        attempts.group_by(
            n=dc.func.count(),
            c=dc.func.count(where=dc.C("passed") == 1),
            pass_rate=dc.func.safe_divide("c", "n"),
            pass_at_1=dc.evals.pass_at_k("n", "c", 1),
            pass_at_3=dc.evals.pass_at_k("n", "c", 3),
            pass_hat_3=dc.evals.pass_hat_k("n", "c", 3),
            partition_by="task",
            having=dc.C("n") >= 3,
        )
        .order_by("task")
        .show()
    )

    # Tip: for live LLM-as-judge runs with an API key, pair `dc.evals.judge()`
    # with `dc.llm.usage()` in the same `.map()`:
    #
    #   judged = (
    #       candidates.settings(llm="anthropic/claude-haiku-4-5")
    #       .map(
    #           grade=dc.evals.judge("response", "Is the answer concise and accurate?"),
    #           cost=dc.llm.usage(),
    #       )
    #   )


def main() -> None:
    with dc.Session("evalschecks", in_memory=True):
        demo_checks()
        demo_evals()


if __name__ == "__main__":
    main()
