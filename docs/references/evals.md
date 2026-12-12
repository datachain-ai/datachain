# Evals

[`datachain.checks`](checks.md) catches rule-based issues like leaked keys or
benchmark canaries. Checking whether an answer followed instructions, a trace
broke policy, or a video finished its task takes judgment—that is what
`evals.judge()` is for. Once rows are scored, use `compare()`, `diff()`, and
`validate()` to compare variants, inspect regressions, and validate judges or
checks against ground-truth labels.

Pass `evals.judge()` to `.map()` to get a `Score` column (`value`, `status`,
`reason`), and `evals.pair_by()` to turn grouped scored candidates into
high/low preference pairs.

```python
import datachain as dc
from datachain import C, evals

scored = (
    dc.read_values(
        arm=["v1", "v1", "v2", "v2"],
        task=["t1", "t2", "t1", "t2"],
        split=["val", "val", "test", "test"],
        question=["What is 2+2?", "What color is the hidden box?"] * 2,
        answer=["4", "I cannot see the box.", "4", "Blue"],
        human_label=[True, False, True, True],
    )
    .settings(llm="openai/gpt-4o-mini")
    .map(
        grade=evals.judge(
            "answer",
            "Is the answer correct?",
            context="question",
            allow_abstain=True,
        )
    )
    .save("eval_scores")
)
# grade: [Score(value=1.0, status="ok", reason="..."),
#         Score(value=None, status="abstain", reason="..."), ...]

# Compare variants on paired tasks with bootstrap CIs and p-values:
summary = evals.compare(scored, by="arm", metric="grade", baseline="v1", on="task")

# Inspect regressions key-by-key (worst delta first):
regs = (
    evals.diff(
        scored, by="arm", baseline="v1", candidate="v2", on="task", metric="grade"
    )
    .filter(C("change") == "regressed")
    .order_by("delta")
)

# Validate a judge or check against human labels:
report = evals.validate(scored, pred="grade", gold="human_label", by="split")
```

::: datachain.evals.Score

::: datachain.evals.Windowed

::: datachain.evals.JudgeSpec

::: datachain.evals.judge

::: datachain.evals.pair_by

::: datachain.evals.compare

::: datachain.evals.diff

::: datachain.evals.validate
