# Evals

[`datachain.checks`](checks.md) catches rule-based issues like leaked keys or
bad sensor rates. Checking whether an answer followed instructions, a trace
broke policy, or a robot video finished its task takes judgment—that is what
`evals.judge()` is for.

Compared to calling an LLM directly, `evals.judge()` keeps your eval results
trustworthy:

- Errors go into `Score.error`, never `0.0` or `False`.
- Unclear rows can return `verdict="abstain"` instead of guessing.
- Long inputs stay within limits without losing your `context=`.
- Every `Score` saves the model, hashes, rationale, and token usage.

```python
import datachain as dc
from datachain import evals

scored = (
    dc.read_values(
        question=["What is 2+2?", "What color is the hidden box?"],
        answer=["4", "I cannot see the box in this frame."],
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
)
# [Score(value=1.0, passed=True, verdict="pass", ...),
#  Score(value=None, passed=None, verdict="abstain", rationale="...", error=None, ...)]
```

::: datachain.evals.Score

::: datachain.evals.Outcome

::: datachain.evals.Issue

::: datachain.evals.Windowed

::: datachain.evals.judge
