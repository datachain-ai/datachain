# Checks

`datachain.checks` catches everyday data issues—leaked secrets, PII, benchmark
canaries, custom regex rules, JSON that fails a Pydantic schema, and broken
media files—fast, in parallel, and without an LLM.

Checking every row with a model is slow and expensive. Run zero-token checks
first, filter millions of saved rows at database speed, and save LLM calls
for rows that actually need judgment in [`datachain.evals`](evals.md) or
[`datachain.llm`](llm.md).

Pass any check to `.map()` to get a `Check` column (`passed`, `rules`,
`details`, `error`). Every `Check` follows a strict three-state contract:
`passed=True` (clean, empty `rules`/`details`, `error=None`), `passed=False`
(non-empty unique `rules`, capped `details` with no matched values stored), or
`passed=None` (check could not run, `error` set).

When scanning storage files, pass `.settings(prefetch=0)` so storage read
errors are isolated per row as `error="read_error: ..."` instead of aborting
prefetch. Note that `~C("leak.passed")` excludes rows where `passed` is `None`
(unread/error rows)—filter failed rows with `C("leak.passed") == False` and
errors with `C("leak.error").isnot(None)`.

```python
import datachain as dc
from datachain import C, checks, evals, func

checked = (
    dc.read_values(text=["Normal reply", "Oops: sk-live1234567890abcdefghij"])
    .settings(parallel=True)
    .map(
        leak=checks.secrets("text"),
        pii=checks.pii("text"),
    )
    .save("checked")
)
# leak: [Check(passed=True, rules=[], details=[], error=None),
#        Check(passed=False, rules=["openai"], details=["openai@offset 6"], error=None)]

# Filter by status or matched rule at database speed, then grade clean rows:
openai_leaks = checked.filter(func.array.contains("leak.rules", "openai"))
failed = checked.filter(C("leak.passed") == False)
errors = checked.filter(C("leak.error").isnot(None))
scored = (
    checked.filter(C("leak.passed") & C("pii.passed"))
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
