---
title: LLM, Checks, and Evals
---

# LLM, Checks, and Evals

DataChain provides three built-in namespaces for AI data pipelines, accessed through `import datachain as dc`:

- **`dc.checks`** — deterministic, zero-token checks for secrets, PII, canaries, regexes, Pydantic schemas, media files, and robotics episodes.
- **`dc.llm`** — parallel, cached, typed LLM inference (`complete`, `classify`, `score`, `embed`) with structured Pydantic extraction, multimodal inputs, and token/cost tracking (`dc.llm.usage()`).
- **`dc.evals`** — LLM-as-a-judge grading (`judge`), preference pairing (`pair_by`), multi-arm comparisons (`compare`), key-by-key diffs (`diff`), judge validation (`validate`), and `pass@k` / `pass^k`.

A typical pipeline layers all three: screen rows with zero-token `dc.checks`, run `dc.llm` / `dc.evals.judge` only where needed, and save versioned results for SQL analysis.

## LLM Operations (`dc.llm`)

Configure a model once with `.settings(llm="provider/model")` (routed via [LiteLLM](https://docs.litellm.ai)) and pass `dc.llm.*` operations to `.map()` or `.fill_map()` (1:1). Output types are inferred as optional (`T | None`, since `None` inputs or `on_error="null"` failures yield `None`), and results are cached and versioned. Only `dc.llm.complete(..., schema=list[...])` supports 1:N fan-out via `.flat_map()` / `.gen()`.

```python
from pydantic import BaseModel
import datachain as dc


class Scene(BaseModel):
    objects: list[str]
    risk: float
    summary: str


chain = (
    dc.read_storage("s3://bucket/frames/", type="image")
    .settings(llm="anthropic/claude-haiku-4-5", parallel=8)
    .map(
        topic=dc.llm.classify("file", into=["accident", "normal"]),  # str | None
        risk=dc.llm.score("file", "accident risk from 0 to 1"),  # float | None
        scene=dc.llm.complete(
            "file", "Describe the scene.", schema=Scene
        ),  # Scene | None
        usage=dc.llm.usage(),
    )
    .save("annotated_frames")
)
```

- `complete(col, prompt=None, *, schema=None, ...)`: `str | None` free text, or `Model | None` with `schema=Model`; pass `schema=list[Model]` with `.flat_map()` to fan out one row per item (keeping parent columns).
- `classify(col, into=[...], ...)`: constrained label (`str | None`).
- `score(col, prompt=None, ...)`: continuous `float | None` — prefer over booleans so re-thresholding later with `.filter()` is free SQL.
- `embed(col, ...)`: text embeddings (`list[float] | None`).

### Multimodal Inputs, Retries, and Cost Tracking

Inputs encode automatically from column types (`str`/`TextFile`/models as text, `ImageFile`/`VideoFrame` as images, `VideoFragment` as sampled frames via `frames=` and `max_edge=`). Pass `type="image"` or `type="document"` for untyped `File`/`bytes` (including PDFs), or pass a list / `{label: col}` dict for multi-column prompts.

Per-call resilience options:

- `llm=`: override `.settings(llm=...)` for one column.
- `retries=`: retry budget for transient provider errors (default `1`). Structured-output parse/validation failures are not retried; they raise (or yield `None` under `on_error="null"`).
- `fallback=`: backup model(s) tried if the primary model fails.
- `on_error="null"` (default `"raise"`): logs a warning and stores `None` (or emits no rows in `.flat_map()` / `.gen()`) on unreadable inputs, parse failures, or transient errors; fatal config/auth errors still raise immediately.

### Token and Cost Tracking

Add `usage=dc.llm.usage()` (combined) or `dc.llm.usage("col")` (single call) in the same `.map()` or `.fill_map()` to store a typed `dc.llm.Usage` column (`input_tokens`, `output_tokens`, `cache_read_tokens`, `reasoning_tokens`, `cost_usd`, `model`). Aggregate in a single SQL pass, reporting both known spend and unpriced/skipped rows (`cost_usd is None`):

```python
((rows, known_usd, unknown_cost_rows, input_tokens),) = chain.group_by(
    rows=dc.func.count(),
    known_usd=dc.func.sum("usage.cost_usd"),
    unknown_cost_rows=dc.func.count(where=dc.C("usage.cost_usd").is_(None)),
    input_tokens=dc.func.sum("usage.input_tokens"),
).to_list("rows", "known_usd", "unknown_cost_rows", "input_tokens")
print(
    f"Known spend: ${known_usd or 0.0:.4f} ({input_tokens or 0:,} input tokens) "
    f"across {rows} rows ({unknown_cost_rows} unpriced/skipped)"
)
```

See the [LLM API Reference](../references/llm.md) for all input modalities, caching rules, and signatures.

## Deterministic Checks (`dc.checks`)

Run zero-token checks in parallel inside `.map()` before spending tokens on LLMs: `secrets`, `pii`, `patterns` (`mode="forbid" | "require"`), `schema` (Pydantic validation), `media` (`mode="header" | "decode"` — pair `mode="header"` with `.settings(prefetch=0)`), `canary`, and `robotics` (episode-level robotics QA). Standard checks return `dc.checks.Check(status, rules, details, error)` where `status` is `"pass"`, `"fail"`, or `"error"`, and matched sensitive values are never stored.

For robotics episodes, `dc.checks.robotics()` (inside `.map()`) and `dc.checks.check_episode()` (for a single episode) run up to 9 camera and kinematics checks—such as `frozen_camera`, `black_camera`, `blur_camera`, `idle_head`, `idle_tail`, `gripper_noop`, `timestamp_drift`, `joint_spikes`, and `action_chunk_boundary`—returning `dc.checks.RoboticsCheck` with `windows: list[TimeWindow]` evidence and explicit `abstained` coverage gaps.

```python
from pydantic import BaseModel
import datachain as dc


class Reply(BaseModel):
    answer: str
    confidence: float


checked = (
    dc.read_dataset("agent_outputs")
    .settings(parallel=True)
    .map(
        leak=dc.checks.secrets("text"),
        pii=dc.checks.pii("text"),
        valid=dc.checks.schema("json_payload", Reply),
        canary=dc.checks.canary("text"),
    )
    .save("checked_outputs")
)

clean = checked.filter(
    (dc.C("leak.status") == "pass")
    & (dc.C("pii.status") == "pass")
    & (dc.C("valid.status") == "pass")
)
openai_leaks = checked.filter(dc.func.array.contains("leak.rules", "openai"))
```

See the [Checks API Reference](../references/checks.md) for all built-in rules and options.

## Evaluations (`dc.evals`)

### LLM-as-a-Judge (`dc.evals.judge`)

`dc.evals.judge()` returns a `dc.evals.Score(value, status, reason)` with `status` in `{"ok", "abstain", "error"}`. Per-row failures stay isolated as `status="error"` (`value=None`) instead of turning into `0.0`.

```python
import datachain as dc

scored = (
    dc.read_values(
        arm=["v1", "v1", "v2", "v2"],
        task=["t1", "t2", "t1", "t2"],
        question=["What is 2+2?", "Summarize the log."] * 2,
        answer=["4", "All clear.", "4", "Service timed out at 12:04."],
        human_label=[True, False, True, True],
    )
    .settings(llm="openai/gpt-4o-mini", parallel=4)
    .map(
        grade=dc.evals.judge(
            "answer",
            "Is the answer accurate and grounded in the question?",
            context="question",
            kind="pass_fail",  # or "score" for numeric grading
            allow_abstain=True,
        ),
        usage=dc.llm.usage(),
    )
    .save("eval_scored")
)
```

For long inputs exceeding `max_input_tokens` (default `32_000`), choose `strategy="head_tail"` (default), `"tail"`, or `dc.evals.Windowed(overlap_tokens=512, max_windows=8, agg="min")` (pass `agg="max"` to take the highest window score instead of the lowest).

### Pairing, Comparing, Diffing, and Validating

```python
# Preference pairs for DPO/RLHF or error analysis (numeric score column)
pairs = dc.evals.pair_by(
    scored,
    by="task",
    score="grade.value",
    value="answer",
    k=1,
    min_margin=0.5,
    names=("chosen", "rejected"),
)

# Multi-arm summary with bootstrap CIs, Holm-adjusted p-values, and n_error / n_unscored
summary = dc.evals.compare(scored, by="arm", metric="grade", baseline="v1", on="task")
summary.show()

# Key-by-key regression inspection (pairing, change, delta, per-side status/reason)
regressions = (
    dc.evals.diff(
        scored, by="arm", baseline="v1", candidate="v2", metric="grade", on="task"
    )
    .filter(dc.C("change") == "regressed")
    .order_by("delta")
)
regressions.show()

# Judge/check calibration against ground-truth labels
report = dc.evals.validate(scored, pred="grade", gold="human_label", by="arm")
report.show()
```

Pass `errors="as_failure"` to score `status="error"` rows as `0.0` instead of excluding them, and `threshold=` for continuous metrics. Error reporting differs by operation: `compare()` exposes `n_error` per arm, `diff()` exposes per-side `baseline_status`/`candidate_status` and reasons (no `n_error` column), and `validate()` counts prediction errors in `n_error` on gold-labeled rows.

### Multi-Trial `pass@k` and `pass^k`

Compute unbiased `pass@k` and consistency `pass^k` in a single `group_by()` using conditional `count(where=...)` and sibling references:

```python
trials = dc.read_values(
    arm=["v1"] * 5 + ["v2"] * 5,
    task=["t1"] * 5 + ["t1"] * 5,
    passed=[1, 0, 1, 0, 0, 1, 1, 1, 0, 1],
)
by_task = trials.group_by(
    n=dc.func.count(),
    c=dc.func.count(where=dc.C("passed") == 1),
    pass_rate=dc.func.safe_divide("c", "n"),
    pass_at_5=dc.evals.pass_at_k("n", "c", 5),
    pass_hat_5=dc.evals.pass_hat_k("n", "c", 5),
    partition_by=("arm", "task"),
    having=dc.C("n") >= 5,
)
```

See the [Evals API Reference](../references/evals.md) for full parameter lists and return schemas.
