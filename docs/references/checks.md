# Checks

LLM calls are slow and pricey. Many everyday checks—leaked secrets or benchmark
canaries—don't need a model at all.

`datachain.checks` runs fast, rule-based checks in parallel with zero tokens,
and filtering saved results runs at database speed across millions of rows. Run
a cheap check first to drop bad rows before calling an LLM, or combine checks
with [`datachain.evals`](evals.md) and [`datachain.llm`](llm.md).

Pass a check to `.map()` to get a `Check` column with `passed` (`True`,
`False`, or `None` if it could not run), `rules` (names of matched rules,
directly filterable), `details` (one short note per match, redacted for
secrets), and `error`.

```python
import datachain as dc
from datachain import C, checks, evals, func

checked = (
    dc.read_values(text=["Normal reply", "Oops: sk-live1234567890abcdefghij"])
    .settings(parallel=True)
    .map(leak=checks.secrets("text"))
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
