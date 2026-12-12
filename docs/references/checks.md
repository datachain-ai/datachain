# Checks

LLM calls are slow and pricey. Many everyday checks—leaked secrets, benchmark
canaries, sensor rates, dataset specs—don't need a model at all.

`datachain.checks` runs fast, rule-based checks in parallel with zero tokens,
and filtering saved results runs at database speed across millions of rows. Run
a cheap check first to drop bad rows before calling an LLM, or combine checks
with [`datachain.evals`](evals.md) and [`datachain.llm`](llm.md).

Pass a check to `.map()` to get a `Check` column with `passed` (`True`/`False`)
and `findings`—a list of `Finding` items showing which `rule` matched, a short
`detail` (`"[redacted]"` for secrets), and where (`offset`, `file`).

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

# Drop leaked rows at database speed, then send clean rows to an LLM judge:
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
