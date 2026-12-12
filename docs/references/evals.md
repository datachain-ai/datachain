# Evals

Deterministic [`datachain.checks`](checks.md) catch leaks, bad sensor rates,
and schema mismatches—but verifying whether an answer followed instructions, an
agent trace broke policy, or a video episode completed its task requires
judgment. `datachain.evals` provides an LLM judge (`evals.judge()`) built for
reliable evaluation at scale, plus structured result types (`Score`, `Outcome`,
`Issue`).

Unlike wiring raw [`datachain.llm`](llm.md) calls by hand, `evals.judge()`
keeps eval metrics honest: runtime or missing-input errors go to `Score.error`
(never `0.0` or `passed=False`), ambiguous inputs can return
`verdict="abstain"` (`allow_abstain=True`), long traces are truncated or split
with `Windowed(...)` without losing `context=`, and every `Score` records
`source`, `config_hash`, `input_hash`, `rationale`, and `usage`.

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
