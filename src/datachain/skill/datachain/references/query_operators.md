# Query Operators, Functions, and File Types

Built-in DataChain operators (`unnest`, `group_runs`, `pair_by`, `sample`, `fillna`, `merge`, `union`) and `dc.func.*` expressions execute directly inside the query engine with no Python UDF overhead.

## 1:N Expansion (`unnest`, `flat_map`, `gen`)

| Operation | Input | Keeps parent columns | Use when |
|---|---|---|---|
| `DataChain.unnest` | List / sequence column | Yes | Expanding an existing list column natively without a Python UDF |
| `DataChain.flat_map` | Python generator (`Iterator[T]`) | Yes | Streaming 1:N items from files or Python logic while keeping parent & delta keys |
| `DataChain.gen` | Python generator | No (replaces schema) | Emitting self-contained models (`dc.VideoFrame`, `dc.VideoFragment`) or manifests before `DataChain.merge` |

### `DataChain.unnest`

```python
import datachain as dc

chain = dc.read_values(id=[1, 2, 3], tags=[["a", "b"], [], ["c"]])
expanded = chain.unnest("tags", output="tag", index="idx", keep_empty=True)
# output defaults to col for top-level columns; required for nested fields (e.g. "doc.tags")
```

- `keep_empty=True` retains rows with empty or `None` sequences using `None` (and `index=None`).
- `index` adds a 0-based element position column (`int`, or `int | None` with `keep_empty=True`).

### `DataChain.flat_map`

```python
from collections.abc import Iterator
import datachain as dc


def chunks(file: dc.TextFile) -> Iterator[str]:
    for part in file.read_text().split("\n\n"):
        if part.strip():
            yield part


docs = (
    dc.read_storage("s3://bucket/docs/*.txt", type="text", delta=True)
    .flat_map(chunk=chunks, index="chunk_idx", keep_empty=False)
    .save("doc_chunks")
)
```

- `flat_map(func=None, params=None, output=None, *, keep_empty=False, index=None, **signal_map)` keeps all existing parent columns and delta keys automatically.
- Accepts one generator per call; chain `.flat_map(...)` calls for multiple expansions.

## Contiguous Run Detection (`DataChain.group_runs`)

Collapse contiguous matching rows within each partition into one summary row per run:

```python
import datachain as dc

runs = chain.group_runs(
    dc.C("speed") > 10,
    time="t",
    partition_by="episode_id",
    max_gap=2.0,
    index="run_idx",
    peak_speed=dc.func.max("speed"),
)
```

- Signature: `DataChain.group_runs(*conditions, time=None, partition_by=None, order_by=None, max_gap=None, index=None, **aggregates)`.
- Multiple `*conditions` are AND-combined; `False` or `None` breaks runs.
- With `time=` (numeric or `datetime`, excluding `time=None` rows), returns `*partition_by`, optional `index`, `start`, `end`, `duration` (in `time` units or `float` seconds for `datetime`), `count`, and `**aggregates`.
- With `time=None`, `order_by=` is required and `start`, `end`, and `duration` are omitted.
- `max_gap` splits runs whenever consecutive matching rows exceed `max_gap` (`float` or `timedelta` for `datetime`).

## Contrastive / Preference Pairing (`DataChain.pair_by`)

Build disjoint high/low pairs per group from ranked numeric scores:

```python
import datachain as dc

pairs = chain.pair_by(
    "task_id",
    score="score",
    value="answer",
    k=2,
    min_margin=0.2,
    tie_break="attempt_id",
    names=("chosen", "rejected"),
    index="pair_idx",
)
```

- Signature: `DataChain.pair_by(by, *, score, value, k=1, min_margin=0.0, tie_break=(), names=("high", "low"), index="pair_idx")`.
- Pairs top and bottom non-`None` finite scores symmetrically (`1st` with `Nth`, `2nd` with `(N-1)th`), dropping pairs below `min_margin`.
- Set `k=None` for all `N // 2` pairs per group; set `index=None` to omit the pair index column.
- Output columns: `*by`, `<high>`, `<low>`, `<high>_score`, `<low>_score`, `margin`, and optional `<index>`.

## Deterministic & Stratified Sampling (`DataChain.sample`)

```python
import datachain as dc

# Stratified per-group deterministic sampling with inclusion probabilities
split = chain.sample(
    {"train": 100, "val": 20},
    by="episode_id",
    strata="split",
    seed=42,
    prob_col="sample_prob",
)

# Uniform deterministic fraction
subset = chain.sample(frac=0.1, seed=0)
```

- Signature: `DataChain.sample(n=None, *, frac=None, by=None, strata=None, seed=None, prob_col=None)`.
- Passing only an integer `n` draws a non-deterministic random sample; passing any of `frac`, `by`, `strata`, `seed`, `prob_col`, or a dict `n` enables deterministic hash-based sampling (`seed=0` by default).
- `n` (int or `{stratum: int}`) and `frac` (`[0.0, 1.0]` float or `{stratum: float}`) are mutually exclusive; dict targets require `strata=`.
- `by=` samples entire groups together with a shared hash (and checks at runtime that no group spans multiple `strata`).

## Missing Values & Selective Backfill (`fillna`, `fill_map`)

- `DataChain.fillna(value=None, /, **col_defaults)`: vectorized replacement of `None` (and `NaN` for `float`) across `bool`, `int`, `float`, and `str` columns:
  ```python
  chain = chain.fillna(0, label="unknown")
  ```
- `DataChain.fill_map(*, where=None, **signal_map)`: Python counterpart that evaluates UDFs or bound specs (`dc.llm`, `dc.evals.judge`, `dc.checks`) **only** on rows where the target column is missing (`where=None`, one existing column per call) or where `where=<expr>` is `True`, keeping existing values untouched:
  ```python
  import datachain as dc

  chain = chain.fill_map(label=dc.llm.classify("text", into=["ok", "bad"]))
  chain = chain.fill_map(
      where=dc.C("score") < 0.5,
      label=dc.llm.classify("text", into=["ok", "bad"], llm="openai/gpt-4o"),
  )
  ```

## Validated Joins & Schema Widening (`merge`, `union`, `delta=True`)

- `DataChain.merge(right_ds, on=..., right_on=..., inner=False, full=False, validate=...)`:
  - `validate` accepts `"1:1"`, `"1:m"`, `"m:1"`, `"m:m"` (or `"one_to_one"`, `"one_to_many"`, `"many_to_one"`, `"many_to_many"`) and raises `DatasetMergeError` if non-`None` keys are duplicated on a constrained side.
- `DataChain.union(other)` and `delta=True` (`dc.read_storage(..., delta=True)`, `dc.read_dataset(..., delta=True)`):
  - Additive schema widening automatically aligns `T` with `T | None` and backfills additive `Optional` top-level signals or nested `DataModel` fields with `None`. Incompatible type or missing non-optional column mismatches still raise `UnionSchemaMismatchError` / `SchemaDriftError`.

## Built-in Functions & Windows (`dc.func`)

- **JSON extraction**: `func.json_extract(col, path, *, result_type=str)` (alias for `func.json.extract`, supporting `str`, `int`, `float`, `bool`):
  ```python
  chain.mutate(
      model=dc.func.json_extract("meta_json", "$.model"),
      score=dc.func.json_extract("meta_json", "$.score", result_type=float),
      ok=dc.func.json_extract("meta_json", "$.ok", result_type=bool),
  )
  ```
  Returns `None` on invalid JSON, missing paths, JSON `null`, or type mismatch.
- **Timestamp deltas**: `func.timestamp_diff(end, start)` returns `(end - start)` as `float` seconds across backends (works cleanly with `func.lag` and `func.lead` on `datetime` columns).
- **Window specs & functions**: `func.window(partition_by=None, order_by=None, desc=False, rows=None, range_=None)` — all arguments optional; attach with `.over(w)` inside `DataChain.mutate` (never in `filter()` or `group_by()`):
  ```python
  import datachain as dc

  w = dc.func.window(partition_by="episode_id", order_by="ts")
  w_roll = dc.func.window(partition_by="episode_id", order_by="ts", rows=(-2, 0))
  w_all = dc.func.window()

  enriched = chain.mutate(
      prev_ts=dc.func.lag("ts", 1).over(w),
      next_state=dc.func.lead("state", 1, "end").over(w),
      dt=dc.func.timestamp_diff(dc.C("ts"), dc.func.lag("ts", 1).over(w)),
      rolling_avg=dc.func.avg("speed").over(w_roll),
      share=dc.C("count") / dc.func.sum("count").over(w_all),
  )
  ```
  Window-capable functions: `func.lag`, `func.lead`, `func.first`, `func.row_number`, `func.rank`, `func.dense_rank`, plus `func.sum`, `func.avg`, `func.min`, `func.max`, `func.count`.
- **Aggregates** (for `DataChain.group_by`):
  - `func.arg_max(val, order, *, tie_break=None)` / `func.arg_min(val, order, *, tie_break=None)`
  - `func.count_distinct(col)`
  - `func.stddev(col, *, pop=False)`
  - `func.pass_at_k(n, c, k)` / `func.pass_hat_k(n, c, k)` (can also run in `mutate()` over pre-aggregated count columns)

## Structured File Trees, ZIP Archives, and Sharded Parquet

- **`dc.TreeFile` & `placement="relpath"`**: build with `dc.File.as_tree_file(relpath, *, mode=..., digest=...)` and `dc.File.content_digest()` to represent relative export trees with optional POSIX `mode` and `"sha256:<hex>"` `digest` verification:
  ```python
  import datachain as dc


  def to_tree(file: dc.File) -> dc.TreeFile:
      relpath = file.path.removeprefix("tasks/demo/")
      mode = 0o755 if relpath.endswith(".sh") else 0o644
      return file.as_tree_file(relpath, mode=mode, digest=file.content_digest())


  dc.read_storage("s3://bucket/tasks/demo/").map(tree=to_tree).to_storage(
      "./out", signal="tree"
  )
  ```
  `DataChain.to_storage` defaults to `placement="relpath"` for `dc.TreeFile` signals (`"fullpath"` for `dc.File`).
- **`dc.ZipVFile`**: index and read ZIP archive members via byte ranges without downloading the entire archive:
  ```python
  import datachain as dc
  from datachain.lib.zip import process_zip

  members = (
      dc.read_storage("s3://bucket/archives/*.zip")
      .settings(prefetch=0)
      .gen(file=process_zip)
  )
  ```
- **Sharded Parquet exports**: `DataChain.to_parquet(path, *, partition_cols=None, chunk_size=..., max_row_group_bytes=None, max_shard_bytes=None)` splits large exports into `part-00000.parquet`, `part-00001.parquet`, ... and embeds `SignalSchema` metadata for lossless `dc.read_parquet()` round-trips.
