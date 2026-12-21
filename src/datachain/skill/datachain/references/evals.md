# Evals, Checks, and LLM Operations

## State & Semantics Cheat Sheet

| Type / Call | Contract & Gotchas |
|---|---|
| `dc.checks.Check` | `status: Literal["pass", "fail", "error"] = "pass"`, `rules`, `details`, `error`. **Partial read failure:** `status="fail"` can also set `error` — use `dc.C("chk.error").isnot(None)` to find all incomplete checks. |
| `dc.evals.Score` | `value: float \| None`, `status: Literal["ok", "abstain", "error"]`, `reason`. Never collapse `"abstain"` or `"error"` to `0.0`. |
| `dc.llm.Usage` | Companion column via `cost=dc.llm.usage()` (or `dc.llm.usage("sig")`) in `.map()` / `.fill_map()` only (not `.flat_map()` / `.gen()`, replaces deprecated `include_usage=True`). Capture retry spend in a separate column (e.g., `retry_cost=dc.llm.usage()`). `cost_usd is None` with tokens means **unknown spend** — `sum("cost.cost_usd")` skips `None`, so report it as known cost and check `(dc.C("cost.input_tokens") > 0) & dc.C("cost.cost_usd").is_(None)`. |
| `dc.evals.compare` / `diff` | Keyword-only `by=`, `metric=`, `on=`. **Screen before LLMs, no survivorship bias:** run zero-token `dc.checks.*` before LLM calls, but never filter arms by check outcomes before `compare`/`diff` — keep the full evaluation cohort, compare checks as their own metric, and report judge coverage separately. `errors="as_failure"` scores errors as `0.0`: `compare()` still reports them in `n_error`, while `diff()` exposes per-side `baseline_status`/`candidate_status` and `baseline_reason`/`candidate_reason` (no `n_error` column). |
| `dc.evals.validate` | Keyword-only `pred=`, `gold=`, optional `by=`, `errors=`, `threshold=`, `positive=True`. Outputs include `n_error` (prediction errors on gold-labeled rows), `n_abstain`, `n_missing_pred`, and `n_missing_gold`. `positive=False` flips both sides (align `pred` and `gold` polarity first). |
| `dc.evals.pair_by` | `dc.evals.pair_by(chain, by, *, score, value, k=1, min_margin=0.0, tie_break=(), names=("high", "low"), index=None)`. Requires numeric score (e.g. `score="grade.value"`, not raw `Score`/`Check`); drops tied scores even when `min_margin=0`. |
| `dc.evals.pass_at_k` / `pass_hat_k` | Unbiased `pass@k` / `pass^k` estimators in `group_by` or `mutate` over `(n, c, k)`; return `None` when counts are invalid or `n < k`. |

## Zero-Token Checks (`dc.checks`)

Matched secrets/PII values are never stored in `details`. Use `.settings(prefetch=0)` only for header-only `dc.checks.media(..., mode="header")` (or live files), not for content checks.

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

```python
import datachain as dc

prompt = "Did the agent satisfy the task?"
judged = (
    dc.read_dataset("agent_runs")
    .settings(llm="openai/gpt-4o-mini", parallel=4)
    .map(leak=dc.checks.secrets("transcript"))
    .fill_map(
        where=dc.C("leak.status") == "pass",
        grade=dc.evals.judge("transcript", prompt, context="task", allow_abstain=True),
        cost=dc.llm.usage(),
    )
    .fill_map(
        where=dc.C("grade.status") == "error",
        grade=dc.evals.judge(
            "transcript",
            prompt,
            context="task",
            allow_abstain=True,
            llm="anthropic/claude-haiku-4-5",
        ),
        retry_cost=dc.llm.usage(),
    )
    .save("agent_judged")
)
((known_usd,),) = judged.group_by(
    first=dc.func.sum("cost.cost_usd"),
    retry=dc.func.sum("retry_cost.cost_usd"),
    known_usd=dc.func.ifnone("first", 0.0) + dc.func.ifnone("retry", 0.0),
).to_list("known_usd")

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
# Single-pass pass@k / pass^k + rate using conditional count, safe_divide, and having=:
task_pass = trials.group_by(
    n=dc.func.count(),
    c=dc.func.count(where=dc.C("solved") == 1),
    pass_rate=dc.func.safe_divide("c", "n"),
    pass_at_5=dc.evals.pass_at_k("n", "c", 5),
    pass_hat_4=dc.evals.pass_hat_k("n", "c", 4),
    partition_by=("arm", "task_id"),
    having=dc.C("n") >= 5,
)
```
