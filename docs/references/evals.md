# Evals

`datachain.evals` grades datasets, agent traces, and robotics episodes with
LLM judges and structured evaluation types (`Score`, `Outcome`, `Issue`). Pair
it with [`datachain.checks`](checks.md) to filter deterministically before
spending tokens.

Unlike raw [`datachain.llm`](llm.md) calls, `evals.judge()` isolates errors in
`Score.error` (never `0.0` or `passed=False`), supports explicit
`verdict="abstain"` (`allow_abstain=True`), handles long inputs (`"head_tail"`,
`"tail"`, or `Windowed(...)`), and records `source`, `config_hash`,
`input_hash`, `rationale`, and `usage` on every row.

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
