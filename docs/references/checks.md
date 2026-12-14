# Checks

`datachain.checks` catches everyday data issues—leaked secrets, PII, benchmark
canaries, custom regex rules, JSON that fails a Pydantic schema, and broken
media files—fast, in parallel, and without an LLM.

Checking every row with a model is slow and expensive. Run zero-token checks
first, filter millions of saved rows at database speed, and save LLM calls
for rows that actually need judgment in [`datachain.evals`](evals.md) or
[`datachain.llm`](llm.md).

Pass any check to `.map()` to get a `Check` column (`status`, `rules`,
`details`, `error`).

```python
import datachain as dc
from datachain import C, checks, evals, func

checked = (
    dc.read_values(text=["Normal reply", "Oops: sk-live1234567890abcdefghij"])
    .settings(parallel=True)
    .map(leak=checks.secrets("text"))
    .save("checked")
)
# [Check(status="pass", rules=[], details=[], error=None),
#  Check(status="fail", rules=["openai"], details=["openai@offset 6"], error=None)]

# Filter by status or matched rule at database speed, then grade clean rows:
openai_leaks = checked.filter(func.array.contains("leak.rules", "openai"))
failed = checked.filter(C("leak.status") == "fail")
errors = checked.filter(C("leak.status") == "error")
flagged_or_error = checked.filter(C("leak.status") != "pass")
scored = (
    checked.filter(C("leak.status") == "pass")
    .settings(llm="openai/gpt-4o-mini")
    .map(grade=evals.judge("text", "Is the reply helpful?"))
)
```

::: datachain.checks.Check

::: datachain.checks.CheckSpec

::: datachain.checks.secrets

::: datachain.checks.canary

::: datachain.checks.pii

::: datachain.checks.patterns

::: datachain.checks.schema

::: datachain.checks.media
