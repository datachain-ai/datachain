# Evals

[`datachain.checks`](checks.md) catches rule-based issues like leaked keys or
benchmark canaries. Checking whether an answer followed instructions, a trace
broke policy, or a video finished its task takes judgment—that is what
`evals.judge()` is for.

Pass `evals.judge()` to `.map()` to get a `Score` column (`value`, `status`,
`reason`). For long text inputs, `strategy="head_tail"` (default) and
`strategy="tail"` append `"[truncated]"` to `reason` when truncation occurs;
use `strategy="windowed"` or `Windowed(agg="min" | "max")` to scan overlapping
windows. Pass `type="image"` or `type="document"` to override modality for
untyped `File` or raw `bytes` columns (`retries=1` by default). Fatal auth,
permission, or unknown-model errors (HTTP 401/403/404) fail fast instead of
silently recording row errors.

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

::: datachain.evals.JudgeSpec

::: datachain.evals.judge
