# Checks

`datachain.checks` catches everyday data issues—like leaked secrets and
benchmark canaries—fast, in parallel, and without an LLM.

Checking every row with a model is slow and expensive. Run zero-token checks
first, filter millions of saved rows at database speed, and save LLM calls
for rows that actually need judgment in [`datachain.evals`](evals.md) or
[`datachain.llm`](llm.md).

Pass a check to `.map()` to get a `Check` column (`passed`, `rules`, `details`,
`error`).

```python
import datachain as dc
from datachain import C, checks, evals, func

checked = (
    dc.read_values(text=["Normal reply", "Oops: sk-live1234567890abcdefghij"])
    .settings(parallel=True)
    .map(leak=checks.secrets("text"))
    .save("checked")
)
# [Check(passed=True, rules=[], details=[], error=None),
#  Check(passed=False, rules=["openai"], details=["offset 6 [redacted]"], error=None)]

# Filter by status or matched rule at database speed, then grade clean rows:
openai_leaks = checked.filter(func.array.contains("leak.rules", "openai"))
scored = (
    checked.filter(C("leak.passed"))
    .settings(llm="openai/gpt-4o-mini")
    .map(grade=evals.judge("text", "Is the reply helpful?"))
)
```

::: datachain.checks.Check

::: datachain.checks.secrets

::: datachain.checks.canary
