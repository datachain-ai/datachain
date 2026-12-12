# Evals

`datachain.evals` grades datasets, agent traces, and robotics episodes with
**LLM judges** and structured evaluation types (`Score`, `Outcome`, `Issue`).

Where [`datachain.checks`](checks.md) handles fast, deterministic validation at
zero token cost, `datachain.evals` handles rubric grading that requires model
judgment—and layers reliability guarantees on top of [`datachain.llm`](llm.md):

- **Errors never masquerade as failures:** API timeouts, parse errors, or
  missing inputs are recorded in `Score.error` instead of `0.0` or
  `passed=False`.
- **Explicit abstention:** with `allow_abstain=True`, insufficient evidence
  returns `verdict="abstain"` (`value=None`, `passed=None`), distinct from both
  a failed grade and a runtime error.
- **Long inputs handled safely:** `"head_tail"` and `"tail"` truncate long
  inputs while preserving short `context=`; `Windowed(...)` splits long traces
  into overlapping windows and aggregates verdicts and token usage.
- **Reproducible by default:** every `Score` records `source` (actual model),
  `config_hash`, `input_hash`, `rationale`, and `usage`.

## Quickstart

Set a model once with `.settings(llm=...)` (or per call with `llm=`) and pass
`evals.judge(...)` to `.map()`. DataChain adds a typed `Score` column for each
row:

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

print(scored.to_values("grade"))
# [
#     Score(value=1.0, passed=True, verdict="pass", source="openai/gpt-4o-mini", ...),
#     Score(value=None, passed=None, verdict="abstain", rationale="...", error=None, ...),
# ]
```

## API Reference

::: datachain.evals.Score

::: datachain.evals.Outcome

::: datachain.evals.Issue

::: datachain.evals.Windowed

::: datachain.evals.judge
