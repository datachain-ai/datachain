---
title: Retroactive Agent Runs
---

# Retroactive Agent Runs

## Without the harness

A new model ships on Friday. You want to re-score yesterday's 500,000 documents with it and compare against the old verdicts. The script you have re-reads the files from the bucket, re-decodes them, re-runs the embedding step the new judge needs, and re-scores everything. The base work you did yesterday is paid for again. With LLM API calls at fractions of a cent per call, a single re-run can cost thousands of dollars.

## With DataChain

The expensive base work is already a saved dataset, and saved datasets are immutable. The retroactive run does not change `dialog_verdicts`; it produces a new dataset derived from it, carrying every existing column plus one new column for the new judge. The file references live in the parent dataset, so no bytes are re-downloaded; only the new judge call pays per row. Checkpoints make even the new column resumable mid-run.

```python
import datachain as dc

# Yesterday's `dialog_verdicts` dataset is already saved with file references
# and the prior `verdict` (`Score`) column from `dc.evals.judge()`. Score the
# same rows with a new judge and record per-row token usage and cost:
claude = (
    dc.read_dataset("dialog_verdicts")
    .settings(llm="anthropic/claude-opus-4-7", parallel=4, cache=True)
    .map(
        claude_verdict=dc.evals.judge("file", "Was this dialog successful?"),
        claude_cost=dc.llm.usage(),
    )
    .save("dialog_verdicts_claude")
)
print(f"Known Claude spend: ${claude.sum('claude_cost.cost_usd') or 0.0:.2f}")
```

`dialog_verdicts` is unchanged. `dialog_verdicts_claude` is a new derived dataset that carries the file references, the original `verdict` (`Score`) column, the new `claude_verdict` (`Score`) column, and `claude_cost` side by side. Lineage records that it depends on `dialog_verdicts`.

Compare the two judges statistically with `dc.evals.compare()` (bootstrap confidence intervals, significance tests, and `n_error` counts) and inspect key-by-key disagreements — including errors and abstentions where `change` is `None` — with `dc.evals.diff()`:

```python
import datachain as dc

compared = dc.read_dataset("dialog_verdicts_claude")
# Preserve full Score objects (value, status, reason) across both arms
arms = (
    compared.mutate(arm=dc.func.literal("prior"))
    .select("file.path", "arm", "verdict")
    .union(
        compared.mutate(
            arm=dc.func.literal("claude"),
            verdict=dc.C("claude_verdict"),
        ).select("file.path", "arm", "verdict")
    )
)

summary = dc.evals.compare(
    arms, by="arm", metric="verdict", baseline="prior", on="file.path"
)
summary.show()

diffs = (
    dc.evals.diff(
        arms,
        by="arm",
        baseline="prior",
        candidate="claude",
        metric="verdict",
        on="file.path",
    )
    .filter(dc.C("change").is_(None) | (dc.C("change") != "same"))
    .order_by("delta")
)
diffs.show(20)
```

For an incremental run over only files added since the last save, `delta=True` skips processed rows automatically:

```python
import datachain as dc

(
    dc.read_storage("s3://acme-robots/runs/", anon=True, type="video", delta=True)
    .map(detections=detect_obstacles)
    .save("obstacle_detections")
)
```

## What this enables

- **The model upgrade gets cheap.** A new judge, a new embedding model, or a new prompt produces a new dataset derived from the prior one; only the new column pays per-row LLM cost. File reads and prior columns come for free from the parent.
- **Prior runs stay intact.** The original dataset is immutable. The retroactive run never overwrites it, so older experiments remain reproducible against the exact rows they were run on.
- **Comparisons are first-class.** Old and new columns sit side by side on the derived dataset; the diff is a filter, not a join across two ad-hoc tables.

## See also

- [Checkpoints](../guide/checkpoints.md): mid-run resume
- [Delta processing](../guide/delta.md): incremental updates over new files
- [Dataset DB](../concepts/dataset-db.md): why prior work is recoverable instead of recomputed
