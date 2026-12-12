# Checks

LLM calls are slow and expensive; data quality, safety, and schema checks do
not need a model. `datachain.checks` runs deterministic Python checks in
parallel (`.settings(parallel=True)` or distributed `workers=N`) with zero
tokens—and once saved, filtering and aggregating `Check` columns runs in SQL at
database speed.

Use checks to **complement** LLMs and agents: gate bad, leaked, or incompatible
rows before calling [`datachain.evals`](evals.md) or [`datachain.llm`](llm.md),
or pair deterministic pass/fail signals with LLM verdicts in the same chain.

Pass a check to `.map(name=checks.<check>(...))` to add a typed `Check` column
with `passed: bool`, `findings: list[Finding]` (`rule`, `detail`, `offset`,
`file`), and `source: str`.

```python
import datachain as dc
from datachain import C, checks, evals

checked = (
    dc.read_values(text=["Normal reply", "Oops: sk-live1234567890abcdefghij"])
    .settings(parallel=True)
    .map(leak=checks.secrets("text"))
)
# [Check(passed=True, findings=[], ...),
#  Check(passed=False, findings=[Finding(rule="openai", detail="[redacted]", offset=6)], ...)]

# Filter in SQL, then spend LLM tokens only on clean rows:
scored = (
    checked.filter(C("leak.passed"))
    .settings(llm="openai/gpt-4o-mini")
    .map(grade=evals.judge("text", "Is the reply helpful?"))
)
```

::: datachain.checks.Finding

::: datachain.checks.Check

::: datachain.checks.sensors

::: datachain.checks.compatible

::: datachain.checks.secrets

::: datachain.checks.canary
