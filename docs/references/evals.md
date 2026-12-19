# Evals

[`datachain.checks`](checks.md) catches rule-based issues like leaked keys or
benchmark canaries. Checking whether an answer followed instructions, a trace
broke policy, or a video finished its task takes judgment—that is what
`evals.judge()` is for. Once rows are scored, use `compare()`, `diff()`, and
`validate()` to compare variants, inspect regressions, and validate judges or
checks against ground-truth labels.

Pass `evals.judge()` to `.map()` to get a `Score` column (`value`, `status`,
`reason`), and `evals.pair_by()` to turn grouped scored candidates into
high/low preference pairs. Add `usage=llm.usage()` in the same `.map()` to
record per-row token counts, model, and cost (see
[`datachain.llm`](llm.md#token-usage)).

```python
import datachain as dc

scored = (
    dc.read_values(
        question=["What is 2+2?", "What color is the hidden box?"],
        answer=["4", "I cannot see the box in this frame."],
    )
    .settings(llm="openai/gpt-4o-mini")
    .map(
        grade=dc.evals.judge(
            "answer",
            "Is the answer correct?",
            context="question",
            allow_abstain=True,
        )
    )
)
# [Score(value=1.0, status="ok", reason="..."),
#  Score(value=None, status="abstain", reason="...")]
```

## Comparing runs and validating judges

Use `evals.pass_at_k()` and `evals.pass_hat_k()` inside `group_by()` (or
`mutate()` on pre-aggregated counts) to compute unbiased `pass@k` and
consistency `pass^k` estimators across multiple trials per task. Use
`evals.compare()` to compare arms with bootstrap confidence intervals and
significance tests (reporting `n_error`, `n_unscored`, `n_unpaired`, and
`n_matched`), `evals.diff()` to inspect key-by-key regressions (`pairing`,
`change`, `delta`, and per-side `baseline_status`/`candidate_status` and reasons;
no `n_error` column), and `evals.validate()` to measure precision, recall, F1,
and Cohen's kappa against ground-truth labels (reporting `n_abstain`,
`n_error` on gold-labeled rows, `n_missing_pred`, and `n_missing_gold`; pass `errors="as_failure"` to
`compare()`, `diff()`, or `validate()` to score error rows as `0.0`).

```python
import datachain as dc

scored = dc.read_values(
    arm=["v1", "v1", "v2", "v2"],
    task=["t1", "t2", "t1", "t2"],
    grade=[
        dc.evals.Score(value=1.0),
        dc.evals.Score(value=0.0),
        dc.evals.Score(value=1.0),
        dc.evals.Score(value=1.0),
    ],
    human_label=[True, False, True, True],
)

summary = dc.evals.compare(scored, by="arm", metric="grade", baseline="v1", on="task")
regs = (
    dc.evals.diff(
        scored, by="arm", baseline="v1", candidate="v2", metric="grade", on="task"
    )
    .filter(dc.C("change") == "regressed")
    .order_by("delta")
)
report = dc.evals.validate(scored, pred="grade", gold="human_label")

# Multi-trial pass@k / pass^k aggregation inside group_by()
trials = dc.read_values(
    arm=["v1", "v1", "v1", "v1"],
    task=["t1", "t1", "t2", "t2"],
    passed=[1, 0, 1, 1],
)
by_task = trials.group_by(
    n=dc.func.count(),
    c=dc.func.count(where=dc.C("passed") == 1),
    pass_at_2=dc.evals.pass_at_k("n", "c", 2),
    pass_hat_2=dc.evals.pass_hat_k("n", "c", 2),
    partition_by=("arm", "task"),
)
```

::: datachain.evals.Score

::: datachain.evals.Windowed

::: datachain.evals.JudgeSpec

::: datachain.evals.judge

::: datachain.evals.pair_by

::: datachain.evals.pass_at_k

::: datachain.evals.pass_hat_k

::: datachain.evals.compare

::: datachain.evals.diff

::: datachain.evals.validate
