# Checks

LLM calls are powerful, but slow and expensive. Many data quality, safety, and
schema checks do not need a model at all—code can verify them locally,
deterministically, and at zero token cost across millions of rows.

`datachain.checks` provides fast, deterministic checks built to **complement**
LLM pipelines and agents:

- **Gate before calling an LLM:** drop leaked credentials, contaminated
  benchmark canaries, broken sensor streams, or mismatched dataset schemas
  before spending tokens on [`datachain.evals`](evals.md) or
  [`datachain.llm`](llm.md).
- **Pair with LLM verdicts:** combine cheap deterministic pass/fail signals
  with LLM judge scores in the same chain, or expose them as reliable,
  reproducible guardrails for AI agents.

## How checks work

Pass any check to `.map(name=checks.<check>(...))`. DataChain runs it on each
row—using regex rules, substring/GUID scanners, or metadata math with no model
calls—and adds a typed `Check` column:

- `passed: bool` — `True` when no issues were found, `False` otherwise.
- `findings: list[Finding]` — every violation found on that row, with `rule`,
  `detail` (always `"[redacted]"` for secrets), optional character `offset`,
  and `file`.
- `source: str` — check identifier (e.g. `"checks.secrets"`).

## Quickstart

```python
import datachain as dc
from datachain import C, checks, evals

chain = dc.read_values(
    text=[
        "Normal user reply with no secrets.",
        "Oops: sk-live1234567890abcdefghij",
    ],
)

checked = chain.map(leak=checks.secrets("text"))
print(checked.to_values("leak"))
# [
#     Check(passed=True, findings=[], source="checks.secrets"),
#     Check(
#         passed=False,
#         findings=[Finding(rule="openai", detail="[redacted]", offset=6, file=None)],
#         source="checks.secrets",
#     ),
# ]

# Only send clean rows to an LLM judge:
scored = (
    checked.filter(C("leak.passed"))
    .settings(llm="openai/gpt-4o-mini")
    .map(grade=evals.judge("text", "Is the reply helpful?"))
)
```

## API Reference

::: datachain.checks.Finding

::: datachain.checks.Check

::: datachain.checks.sensors

::: datachain.checks.compatible

::: datachain.checks.secrets

::: datachain.checks.canary
