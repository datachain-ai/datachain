# Evals, Checks, and LLM Operations

Check exact parameter lists via `help(dc.checks.<name>)`, `help(dc.llm.<name>)`, or `help(dc.evals.<name>)`.

## State & Semantics Cheat Sheet

| Type / Call | Contract & Gotchas |
|---|---|
| `dc.checks.Check` | `status: Literal["pass", "fail", "error"] = "pass"`, `rules`, `details`, `error`. **Partial read failure:** `status="fail"` can also set `error` — use `dc.C("chk.error").isnot(None)` to find all incomplete checks. |
| `dc.evals.Score` | `value: float \| None`, `status: Literal["ok", "abstain", "error"]`, `reason`. Never collapse `"abstain"` or `"error"` to `0.0`. |
| `dc.llm.Usage` | Companion column via `cost=dc.llm.usage()` (or `dc.llm.usage("sig")`) in `.map()` / `.fill_map()` only (not `.flat_map()` / `.gen()`, replaces deprecated `include_usage=True`). `cost_usd is None` with tokens means **unknown spend** — `sum("cost.cost_usd")` skips `None`, so report it as known cost and check `(dc.C("cost.input_tokens") > 0) & dc.C("cost.cost_usd").is_(None)`. |
| `dc.evals.compare` / `diff` | Keyword-only `by=`, `metric=`, `on=`. **No survivorship bias:** never filter arms by check outcomes before `compare`/`diff` — keep the full evaluation cohort, compare checks as their own metric, and report judge coverage separately. `errors="as_failure"` scores errors as `0.0` while still counting `n_error`. |
| `dc.evals.validate` | Keyword-only `pred=`, `gold=`, optional `by=`, `errors=`, `threshold=`, `positive=True`. Outputs include `n_missing_pred` and `n_missing_gold`. `positive=False` flips both sides (align `pred` and `gold` polarity first). |
| `dc.evals.pair_by` | `dc.evals.pair_by(chain, by, *, score, value, k=1, min_margin=0.0, tie_break=(), names=("high", "low"), index=None)`. Requires numeric score (e.g. `score="grade.value"`, not raw `Score`/`Check`); drops tied scores even when `min_margin=0`. |
| `dc.evals.pass_at_k` / `pass_hat_k` | Unbiased `pass@k` / `pass^k` estimators in `group_by` or `mutate` over `(n, c, k)`; return `None` when counts are invalid or `n < k`. |

## Zero-Token Checks (`dc.checks`)

Run deterministic checks before spending LLM tokens. Matched secrets/PII values are never stored in `details`. Use `.settings(prefetch=0)` only for header-only `dc.checks.media(..., mode="header")` (or live files).

- `dc.checks.secrets(col, *, rules="default", patterns=None, allow=())`
- `dc.checks.pii(col, *, rules="default", patterns=None, allow=())`
- `dc.checks.patterns(col, patterns, *, mode="forbid", allow=())` (`mode="forbid" | "require"`)
- `dc.checks.schema(col, model)` — validates JSON/bytes/File/dict/BaseModel against Pydantic `model`
- `dc.checks.media(col="file", *, mode="header", min_size=1)` (`mode="header" | "decode"`)
- `dc.checks.canary(col, *, strings=(), include_defaults=True, from_metadata=False)`

```python
import datachain as dc

screened = (
    dc.read_storage("s3://bucket/logs/")
    .settings(parallel=True)
    .map(
        leak=dc.checks.secrets("file", allow=["sk-test-placeholder"]),
        pii=dc.checks.pii("file"),
    )
    .save("screened_logs")
)
flagged = screened.filter(
    (dc.C("leak.status") == "fail") | (dc.C("pii.status") == "fail")
)
incomplete = screened.filter(
    dc.C("leak.error").isnot(None) | dc.C("pii.error").isnot(None)
)
```

## LLM Calls & Usage (`dc.llm`)

- `dc.llm.complete`, `dc.llm.classify`, `dc.llm.score`, `dc.llm.embed` work in `.map()` and `.fill_map()`; `.flat_map()` / `.gen()` work **only** with `dc.llm.complete(..., schema=list[...])` (other ops raise `LLMConfigError`). Always set `.settings(llm=...)` or per-call `llm=`.
- Inputs: single column, list of columns, or `{label: col}` (`dc.llm.embed()` takes a single column `col: str`). `dc.VideoFragment` samples `frames=` resized to `max_edge=`. Override raw `bytes`/`File` with `type="text" | "image" | "document"`.
- `on_error="null"` isolates transient/per-row failures as `None`; fatal config/auth/unknown-model errors still fail fast.

## Judging, Backfill, Comparison & Calibration (`dc.evals`)

- `dc.evals.judge(col, prompt, *, kind="pass_fail", context=None, allow_abstain=False, strategy="head_tail", ...)` supports `dc.evals.Windowed(overlap_tokens=512, max_windows=8, agg="min"|"max")` for text (exceeding `max_windows` returns `status="error"` without calling the LLM).
- `compare()` validates/projects on the query engine and runs bootstrap resampling in Python; `diff()` and `validate()` aggregate on the query engine. When retrying errors with `.fill_map()`, capture retry spend in a separate usage column (`retry_cost=dc.llm.usage()`).

```python
import datachain as dc

judged = (
    dc.read_dataset("agent_runs")
    .settings(llm="openai/gpt-4o-mini", parallel=4)
    .map(leak=dc.checks.secrets("transcript"))
    .fill_map(
        where=dc.C("leak.status") == "pass",
        grade=dc.evals.judge(
            "transcript",
            "Did the agent satisfy the task?",
            context="task",
            allow_abstain=True,
        ),
        cost=dc.llm.usage(),
    )
    .fill_map(
        where=dc.C("grade.status") == "error",
        grade=dc.evals.judge(
            "transcript",
            "Did the agent satisfy the task?",
            context="task",
            allow_abstain=True,
            llm="anthropic/claude-haiku-4-5",
        ),
        retry_cost=dc.llm.usage(),
    )
    .save("agent_judged")
)
((first_usd, retry_usd),) = judged.group_by(
    first=dc.func.sum("cost.cost_usd"), retry=dc.func.sum("retry_cost.cost_usd")
).to_list("first", "retry")
known_usd = (first_usd or 0.0) + (retry_usd or 0.0)

# Compare full cohort (checks and judge grades separately — no survivorship bias)
# n_unscored / n_unpaired expose rows skipped by the screening fill_map above
grade_summary = dc.evals.compare(
    judged, by="arm", metric="grade", baseline="v1", on="task_id"
)
leak_summary = dc.evals.compare(
    judged, by="arm", metric="leak", baseline="v1", on="task_id"
)
regressions = dc.evals.diff(
    judged, by="arm", baseline="v1", candidate="v2", metric="grade", on="task_id"
).filter(dc.C("change") == "regressed")
calibration = dc.evals.validate(judged, pred="grade", gold="human_label", by="split")
```

For preference pairs and pass@k:

```python
import datachain as dc

pairs = dc.evals.pair_by(
    judged, "task_id", score="grade.value", value="transcript", min_margin=0.2
)
# `trials` has one row per attempt with an integer 0/1 `solved` column:
task_pass = trials.group_by(
    pass_at_5=dc.evals.pass_at_k(dc.func.count(), dc.func.sum("solved"), 5),
    pass_hat_4=dc.evals.pass_hat_k(dc.func.count(), dc.func.sum("solved"), 4),
    partition_by=("arm", "task_id"),
)
```
