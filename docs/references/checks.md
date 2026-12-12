# Checks

LLM calls are slow and expensive, and many routine checks—leaked secrets,
benchmark canaries, sensor rates, dataset compatibility—don't need a model.
`datachain.checks` runs fast, deterministic checks in parallel
(`.settings(parallel=True)` or distributed `workers=N`) with zero tokens—and
once saved, filtering and aggregating results runs at database speed across
millions of records.

Use checks to **complement** LLMs and agents: run a cheap check first to filter
out bad, leaked, or incompatible rows before paying for an expensive LLM call,
or pair deterministic pass/fail signals with [`datachain.evals`](evals.md) and
[`datachain.llm`](llm.md) in the same chain.

Pass a check to `.map(name=checks.<check>(...))` to add a `Check` column with
`passed: bool` and `findings: list[Finding]`. Each `Finding` pinpoints one
issue: which `rule` triggered (e.g. `"openai"`, `"rate_out_of_tolerance"`), a
short `detail` (`"[redacted]"` for secrets), and where it occurred (`offset`
character position and `file`, when applicable).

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

# Filter at database speed, then spend LLM tokens only on clean rows:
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
