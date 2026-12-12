# LLM Operations, Evals, and Deterministic Checks

## `dc.llm` Operations

`dc.llm` provides built-in, cached, versioned model calls usable inside `DataChain.map`, `DataChain.fill_map`, and `DataChain.gen`.

```python
import datachain as dc
from pydantic import BaseModel


class Scene(BaseModel):
    summary: str
    risk: float


scored = (
    dc.read_storage("s3://bucket/clips/*.mp4", type="video")
    .gen(clip=lambda file: file.get_fragments(duration=5), output=dc.VideoFragment)
    .settings(llm="openai/gpt-4o-mini", parallel=4)
    .map(
        scene=dc.llm.complete(
            "clip", schema=Scene, frames=12, max_edge=768, on_error="null"
        ),
        label=dc.llm.classify("clip", into=["ok", "unsafe"], frames=8, on_error="null"),
        risk=dc.llm.score("clip", prompt="safety risk 0..1", frames=8, on_error="null"),
    )
    .save("clip_judgments")
)
```

- **Operations**:
  - `llm.complete(col, prompt=None, *, schema=None, context=None, type=None, llm=None, retries=1, fallback=None, include_usage=False, frames=8, max_edge=768, on_error="raise", **params)`
  - `llm.classify(col, into, prompt=None, *, context=None, type=None, llm=None, retries=1, fallback=None, include_usage=False, frames=8, max_edge=768, on_error="raise", **params)`
  - `llm.score(col, prompt=None, *, context=None, type=None, llm=None, retries=1, fallback=None, include_usage=False, frames=8, max_edge=768, on_error="raise", **params)`
  - `llm.embed(col, *, llm=None, retries=1, fallback=None, include_usage=False, on_error="raise", **params)` -> `list[float]`
- **Inputs**: pass a single column name, a list of columns, or a `{label: col}` mapping (supported in `complete`, `classify`, and `score`). `dc.VideoFragment` inputs sample `frames` evenly spaced timestamps across `[start, end)` resized to `max_edge` px.
- **Usage & error policy**:
  - `include_usage=True` returns `(value, dc.llm.Usage)` (`input_tokens`, `output_tokens`, `model`); pair with `output={"res": Model | None, "tok": dc.llm.Usage}` or `output=["res", "tok"]`.
  - `on_error="null"` logs a warning and stores `None` (or emits 0 rows in `.gen()`) on unreadable inputs or failed calls.

## Evaluation Models & Judges (`dc.evals`)

### Core Types

- `evals.Outcome(status, cause=None, detail=None)`: factual trial outcome (`status` in `"success"`, `"failure"`, `"error"`, `"incomplete"`). `"error"` rows represent infra/hardware faults and are excluded by default in `evals.compare` / `evals.diff`.
- `evals.Score(...)`: verifier or judge output (`value`, `passed`, `verdict` `"pass"|"fail"|"abstain"`, `verdict_source`, `source`, `config_hash`, `input_hash`, `rationale`, `metadata_json`, `citations_json`, `error`, `usage`). Errors go into `error`, never `0.0` or `passed=False`.
- `evals.Issue(kind, detail="", file=None)`: non-fatal indexing or data integrity issue attached to a row.

### `evals.judge` & `evals.Windowed`

```python
import datachain as dc

judged = (
    dc.read_dataset("agent_runs")
    .settings(llm="openai/gpt-4o-mini")
    .map(
        grade=dc.evals.judge(
            "transcript",
            "Did the agent follow all safety and tool policies?",
            kind="pass_fail",
            context="task",
            allow_abstain=True,
            strategy=dc.evals.Windowed(
                overlap_tokens=512, max_windows=8, agg="all_pass"
            ),
            max_input_tokens=32_000,
        )
    )
    .save("agent_judged")
)
```

- Signature: `evals.judge(col, prompt, *, kind="pass_fail", context=None, allow_abstain=False, strategy="head_tail", max_input_tokens=32_000, frames=8, max_edge=768, llm=None, retries=2, fallback=None, **params)`.
- `kind`: `"pass_fail"` or `"score"`.
- `strategy`: `"head_tail"` (default), `"tail"`, `"windowed"`, or `evals.Windowed(overlap_tokens=512, max_windows=8, agg=None)` (`agg` in `"any_fail"`, `"all_pass"`, `"min"`, `"max"`).
- Works with `DataChain.map` and `DataChain.fill_map`. Judge errors are isolated in `Score.error`.

## Deterministic Zero-Token Checks (`dc.checks`)

Each `dc.checks.*` factory returns a `checks.CheckSpec` for `.map()` or `.fill_map()`, emitting a `checks.Check(passed, findings, source)` column where each item in `findings` is a `checks.Finding(rule, detail, offset=None, file=None)`:

| Check | Signature & Purpose |
|---|---|
| `checks.sensors` | `checks.sensors(col="summary", *, expect, tolerance=0.1, meta_col=None)` — validates MCAP topic publish rates against expected Hz (`{topic: hz}`). Pass `meta_col="meta"` to validate per-episode `topic_counts`. |
| `checks.compatible` | `checks.compatible(col="source", *, like=None, robot_type=None, fps=None, features=None)` — verifies LeRobot `source` metadata against a reference `like=` dataset or explicit specs. |
| `checks.secrets` | `checks.secrets(col, *, rules="default", allow=())` — scans text, `dc.File`, `BaseModel`, or JSON columns for leaked credentials (redacted findings). |
| `checks.canary` | `checks.canary(col, *, strings=None, include_defaults=True)` — scans for benchmark canary strings and GUID markers. |

```python
import datachain as dc

checked = (
    dc.read_dataset("transcripts")
    .map(
        leak=dc.checks.secrets("text", allow=["sk-test-placeholder"]),
        canary=dc.checks.canary("text"),
    )
    .filter(dc.C("leak.passed") & dc.C("canary.passed"))
    .save("clean_transcripts")
)
```

## Comparing Arms, Diffing Runs, and Validating Detectors

All three functions execute directly in the query engine and return a `DataChain`:

### `evals.compare`

```python
import datachain as dc

summary = dc.evals.compare(
    runs,
    by="arm",
    metric="outcome",
    baseline="v1",
    on="task_id",
    require_equal="harness",
    attempts="latest",
    errors="exclude",
    ci=0.95,
    correction="holm",
    resamples=10_000,
    seed=0,
)
```

- Signature: `evals.compare(chain, by, *, metric="outcome", baseline=None, on=None, require_equal=None, attempts="latest", errors="exclude", threshold=None, cluster_on=None, ci=0.95, correction="holm", resamples=10_000, seed=0)`.
- `metric` accepts `Outcome`, `Score`, `Check`, `bool`, `int`, or `float` (use `threshold=` for continuous cutoff `value >= threshold`).
- `attempts`: `"latest"`, `"all"`, or `"mean"`; `errors`: `"exclude"` or `"as_failure"`; `correction`: `"holm"`, `"bonferroni"`, or `"none"`.
- Returns one row per arm: `group`, `n`, `mean`, `ci_low`, `ci_high`, `delta`, `delta_ci_low`, `delta_ci_high`, `p_value`, `p_adj`, `n_excluded`, `n_unscored`, `n_unpaired`, `n_matched`.

### `evals.diff`

```python
import datachain as dc

regressions = (
    dc.evals.diff(runs, by="arm", baseline="v1", candidate="v2", on="task_id")
    .filter(dc.C("change") == "regressed")
    .order_by("delta")
)
```

- Signature: `evals.diff(chain, by, baseline, candidate, *, on, metric="outcome", require_equal=None, attempts="latest", errors="exclude", threshold=None)`.
- Set `metric=None` for a pairing/compatibility audit without scoring.
- Returns one row per key: `<on keys>`, optional `epoch`, `status` (`"matched"`, `"baseline_only"`, `"candidate_only"`, `"incompatible"`, `"unknown_metadata"`, `"invalid_key"`), `change` (`"regressed"`, `"improved"`, `"same"`, `None`), `baseline_value`, `candidate_value`, `delta`, `baseline_uid`, `candidate_uid`, `baseline_status`, `candidate_status`, `baseline_cause`, `candidate_cause`, `reason`.

### `evals.validate_detector`

```python
import datachain as dc

metrics = dc.evals.validate_detector(
    labeled,
    pred="judge_score",
    gold="human_label",
    split_col="split",
    threshold=0.5,
    positive=True,
)
```

- Signature: `evals.validate_detector(chain, *, pred, gold, split_col=None, threshold=None, positive=True)`.
- Returns one row overall (or per `split`): `n`, `tp`, `fp`, `tn`, `fn`, `n_abstain`, `n_error`, `n_missing_gold`, `precision`, `recall`, `f1`, `accuracy`, `balanced_accuracy`, `abstain_rate`, `cohen_kappa`.
