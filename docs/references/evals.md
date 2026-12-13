# Evals

[`datachain.checks`](checks.md) catches rule-based issues like leaked keys or
benchmark canaries. Checking whether an answer followed instructions, a trace
broke policy, or a video finished its task takes judgment—that is what
`evals.judge()` is for.

Compared to calling an LLM directly, `evals.judge()` keeps your eval results
trustworthy:

- Each row gets a compact `Score` (`value`, `status`, `reason`).
- Errors set `status="error"` (`value=None`), never `0.0`.
- Unclear rows can return `status="abstain"` instead of guessing.
- Long inputs stay within limits without losing your `context=`.
- Pass `include_usage=True` to record token counts and cost alongside `Score`.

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
# [Score(value=1.0, status="ok", reason="..."),
#  Score(value=None, status="abstain", reason="...")]
```

::: datachain.evals.Score

::: datachain.evals.Windowed

::: datachain.evals.judge
