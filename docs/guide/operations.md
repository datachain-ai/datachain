---
title: Data Engine Operations
---

# Data Engine Operations

Data operations execute directly in the Query Engine (in-memory DuckDB locally, ClickHouse in Studio). They never spin up Python runtimes, never download files, and scale to millions or billions of records.

**The rule: if it can be expressed as a data operation, it should be.** Never materialize a chain with `to_pandas()` or `to_list()` just to run aggregation or grouping in Python; use native operations instead.

## Native vs Non-Native

**Non-native** (pulls data into Python, iterates manually):

```python
import datachain as dc

files = dc.read_storage("gs://datachain-demo/").to_list()
totals = {}
for (f,) in files:
    ext = f.path.rsplit(".", 1)[-1].lower()
    total_bytes, file_count = totals.get(ext, (0, 0))
    totals[ext] = (total_bytes + f.size, file_count + 1)
```

**Native** (runs entirely in the Query Engine):

```python
import datachain as dc

(
    dc.read_storage("gs://datachain-demo/")
    .filter(dc.C("file.size") > 0)
    .group_by(
        count=dc.func.count(),
        total=dc.func.sum(dc.C("file.size")),
        partition_by=dc.func.path.file_ext(dc.C("file.path")),
    )
    .order_by("total", descending=True)
    .show()
)
```

## Aggregate Analytics on Nested Objects

The Query Engine reaches into Pydantic models serialized in the database, including deeply nested fields. For example, aggregating per-row token counts and USD spend recorded by [`dc.llm.usage()`](llm-and-evals.md#token-and-cost-tracking):

```python
import datachain as dc

chain = dc.read_dataset("llm_responses")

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

`usage.cost_usd` and `usage.input_tokens` query fields stored directly on the `Usage` model in a single SQL pass — no Python runtime, no deserialization. Because `sum()` skips `None` (unpriced models or skipped calls) and returns `None` when no values are priced, guard with `or 0.0` and track `unknown_cost_rows` alongside known spend.

## Operations Catalog

Every operation returns a new chain. Chains are immutable and composable.

### Reading and Combining

- **merge**: join two chains on shared keys (like SQL JOIN). Pass `validate=` (`"1:1"`, `"1:m"`, `"m:1"`, or `"m:m"`) to assert key uniqueness and raise `dc.DatasetMergeError` on unexpected duplicate non-`None` keys.
- **union**: vertical concatenation (also the `|` operator). By default (`widen=True`), compatible differing schemas widen automatically — additive `Optional` fields are filled with `None`, and `T` with `T | None` widens to `T | None`. Pass `widen=False` for strict schema equality (raises `dc.UnionSchemaMismatchError` on any mismatch; incompatible schemas always raise).
- **subtract**: set difference, rows in left chain not in right
- **distinct**: deduplicate rows

```python
import datachain as dc

images = dc.read_storage("s3://bucket/images/", type="image")
labels = dc.read_json("s3://bucket/labels/*json", column="meta")

# Assert each image matches at most one label row (raises DatasetMergeError on duplicates)
annotated = images.merge(labels, on="id", right_on="meta.id", validate="1:1")

# Combine chains with compatible optional fields (auto-widened by default)
v1 = dc.read_values(id=[1, 2], score=[0.8, 0.9])
v2 = dc.read_values(id=[3, 4], score=[0.7, 0.85], note=["reviewed", None])
combined = v1.union(
    v2
)  # note is None for v1 rows; pass widen=False to require exact match
```

### Filtering, Selecting, and Sampling

- **filter**: keep rows matching a condition
- **select**: keep only named columns
- **select_except**: drop named columns
- **limit** / **offset**: pagination
- **sample**: random, repeatable, grouped, or stratified subset

```python
import datachain as dc

chain = dc.read_storage("s3://bucket/data/")
chain.filter(dc.C("score") > 0.9)
chain.filter(
    (dc.C("meta.inference.class_") == "cat") & (dc.C("meta.confidence") > 0.93)
)
chain.filter(dc.C("detection.label").contains("person"))

chain.select("file.path", "score")
chain.select("file.path", score_pct=dc.C("score") * 100)
chain.select_except("tmp_score")
chain.distinct("file.path")
chain.distinct(file_name=dc.func.path.name(dc.C("file.path")))
```

`sample()` supports fixed counts (`n=`) or fractions (`frac=`), per-stratum quotas (`strata=`), group-level sampling (`by=`) to prevent leakage across splits, deterministic seeds (`seed=`), and inclusion probabilities (`prob_col=`):

```python
import datachain as dc

# Per-label quotas with inclusion probability recorded
balanced = chain.sample(
    {"cat": 100, "dog": 20},
    strata="label",
    seed=42,
    prob_col="sample_prob",
)

# Stratified 80/20 train/test split with no episode leakage
test = chain.sample(frac=0.2, by="episode_id", strata="label", seed=42)
train = chain.subtract(test, on="episode_id")
```

### Sorting, Grouping, and Reshaping

- **order_by**: sort by columns (ascending or descending)
- **group_by**: partition rows, apply aggregate functions (with optional `where=` filters), compute derived sibling expressions referencing `partition_by` keys or other outputs, and filter aggregated groups with `having=` in the same call
- **unnest**: expand a list/sequence column 1:N into rows directly in SQL (no Python UDF)
- **group_runs**: collapse contiguous matching rows into one summary row per run directly in SQL, with aggregates and sibling derived expressions (no `having=` parameter — chain `.filter(...)` after `group_runs()`)
- **shuffle**: randomize row order

```python
import datachain as dc

chain.group_by(
    n=dc.func.count(),
    cand_avg=dc.func.avg("score", where=dc.C("arm") == "candidate"),
    base_avg=dc.func.avg("score", where=dc.C("arm") == "baseline"),
    delta=dc.C("cand_avg") - dc.C("base_avg"),
    partition_by="category",
    having=dc.C("n") >= 10,
)

chain.order_by("score", descending=True)
```

Derived expressions in `group_by()` and `group_runs()` run in dependency order after aggregation (independent of keyword order), avoiding follow-up `.mutate()` stages and self-joins. Use `dc.func.safe_divide()` for portable float ratios. `having=` (on `group_by()` only) requires boolean predicates over output or partition columns with no direct aggregate calls; see [Conditional Aggregates and Rules](functions.md#conditional-aggregates-where) for the full list of supported `where=` aggregates and constraints.

`partition_by` columns keep their signal structure and name: `"category"`, `dc.C("category")`, and `dc.C.category` all emit `category`, and nested paths like `"meta.category"` emit a partial `meta` model containing `category`. Computed `partition_by` expressions (such as `dc.func.path.file_ext("file.path")`) get generated names (`gr_0`, `gr_1`, ...) unless labeled with `.label("ext")` or created in `.mutate()` first.

**Unnesting sequence columns (`unnest`)**: expand an existing list column without leaving the Query Engine. Pass `output=` to name the unnested column (required for nested fields like `"doc.tags"`), `index=` for a 0-based element index, and `keep_empty=True` to retain rows with empty or `None` sequences:

```python
import datachain as dc

tagged = dc.read_values(id=[1, 2], tags=[["a", "b"], ["c"]])
unnested = tagged.unnest("tags", output="tag", index="idx")
# rows: (1, "a", 0), (1, "b", 1), (2, "c", 0)
```

When you need Python code to produce multiple items per row (such as splitting a PDF into chunks), use [`flat_map()`](python-engine.md#flat-mapper-flat_map), which keeps all parent columns and also supports `index=` and `keep_empty=True`:

```python
chunks = dc.read_storage("s3://docs/*.pdf").flat_map(
    chunk=split_pdf,
    index="page_idx",
    keep_empty=True,
)
```

**Collapsing contiguous runs (`group_runs`)**: detect runs of rows matching one or more boolean conditions within each `partition_by` group, optionally bounded by `time` and `max_gap`, and compute aggregates and sibling derived expressions over each run in SQL (`start`, `end`, and `duration` are emitted when `time=` is provided). `group_runs()` does not accept `having=` — filter runs with `.filter(...)`:

```python
import datachain as dc

telemetry = dc.read_values(
    id=["a", "a", "a", "a"],
    t=[1, 2, 3, 4],
    speed=[12, 15, 2, 14],
)
runs = telemetry.group_runs(
    dc.C("speed") > 10,
    time="t",
    partition_by="id",
    index="run_idx",
    peak_speed=dc.func.max("speed"),
    avg_speed=dc.func.avg("speed"),
    speed_gap=dc.C("peak_speed") - dc.C("avg_speed"),
).filter(dc.C("count") >= 2)
# columns: id, run_idx, start, end, duration, count, peak_speed, avg_speed, speed_gap
# rows: ("a", 0, 1, 2, 1, 2, 15, 13.5, 1.5)
```

### Mutate

`mutate` adds or replaces columns using native expressions that run at warehouse speed. It accepts `dc.func.*` expressions, column arithmetic, and column comparisons:

```python
import datachain as dc

chain = dc.read_storage("s3://bucket/images/").mutate(
    ext=dc.func.path.file_ext("file.path"),
    parent=dc.func.path.parent("file.path"),
)

chain.mutate(
    total=dc.C("price") * dc.C("quantity"),
    label=dc.func.ifelse(dc.C("score") >= 0.8, "pass", "fail"),
    safe_score=dc.func.ifnone("score", 0.0),
    is_large=dc.C("file.size") > 1_000_000,
)
```

Mutate does NOT accept lambdas or Python callables; use `map()` for those. See the [mutate vs map comparison](#mutate-vs-map) below.

### Fill Missing Values: fillna()

`fillna()` replaces missing values (`None`, and `NaN` for `float`) in scalar columns (`bool`, `int`, `float`, `str`) with constant defaults in SQL. Pass per-column defaults, a positional default for all matching columns, or both:

```python
import datachain as dc

chain = dc.read_values(
    count=[1, None],
    limit=[None, 2],
    label=["ok", None],
)

chain.fillna(label="unknown")  # label: ["ok", "unknown"]
chain.fillna(0)  # count: [1, 0], limit: [0, 2], label: ["ok", None]
chain.fillna(
    0, limit=-1, label="n/a"
)  # count: [1, 0], limit: [-1, 2], label: ["ok", "n/a"]
```

For computed defaults, retries on low-confidence rows, or complex types, use [`fill_map()`](python-engine.md#conditional-mapper-fill_map), which runs Python functions (or `dc.llm.*` specs) only on `None` or `where`-matching rows:

```python
chain = chain.fill_map(label=lambda count: f"fallback:{count}")
chain = chain.fill_map(where=dc.C("limit") < 0, label=lambda count: f"retry:{count}")
```

### Comparing

- **diff**: compare two chains and surface differences (A/D/M/S status). When `deleted=True`, `diff()` must be able to reconstruct each deleted row's key signals: keying on a subfield inside an optional model (`Model | None`, e.g. `on="meta.id"` where `meta: Meta | None`) is rejected because the optional model's presence cannot be restored from one subfield alone. Pass `deleted=False`, use `subtract()`, or key on a required column or whole signal instead.
- **file_diff**: compare file-level changes between chains

### Configuring

- **settings**: set `parallel`, `cache`, `namespace`, `project`, and other execution parameters
- **setup**: run initialization code on each worker before processing
- **chunk**: split chain into fixed-size chunks for batch processing

### Terminal Operations

- **Persist**: `save` (named dataset), `persist` (anonymous cache)
- **Export**: `to_pandas`, `to_parquet`, `to_lance`, `to_csv`, `to_json`, `to_jsonl`, `to_pytorch`, `to_storage`, `to_database`
- **Inspect**: `show`, `to_list`, `to_iter`, `to_values`, `count`, `sum`, `avg`, `min`, `max`

## Mutate vs Map

| Aspect      | `mutate`                                    | `map`                                        |
| ----------- | ------------------------------------------- | -------------------------------------------- |
| Runs in     | Query Engine (SQL, data operation)         | Python runtime (Python function)             |
| Speed       | Warehouse speed, vectorized                 | Per-record Python execution                  |
| Accepts     | `dc.func.*`, column arithmetic, comparisons | Any Python callable                          |
| File access | No                                          | Yes (can read file content)                  |
| Parallelism | Automatic (engine-level)                    | Requires `.settings(parallel=True)`          |
| Use when    | Deriving columns from existing data         | Processing file content, calling models/LLMs |

## Complete Examples

### Merging Files with Metadata

The most common pattern: files in storage, annotations in a sidecar format. Read both, derive a join key in SQL (avoiding `.map(lambda file: file.path...)`, which would download every file), merge, filter, and export:

```python
import datachain as dc

images = dc.read_storage("gs://bucket/images/*jpg", anon=True)
meta = dc.read_json("gs://bucket/images/*json", column="meta", anon=True)

# Derive join key in SQL ("cat.1009.jpg" -> "1009") without downloading files
images_id = images.mutate(id=dc.func.path.file_ext(dc.func.path.file_stem("file.path")))
annotated = images_id.merge(meta, on="id", right_on="meta.id")

high_conf = annotated.filter(
    (dc.C("meta.inference.confidence") > 0.93)
    & (dc.C("meta.inference.class_") == "cat")
)
high_conf.to_storage("high-confidence-cats/", signal="file")
```

### LLM Cost Tracking

Record token counts and USD spend alongside any `dc.llm.*` or `dc.evals.judge()` call using [`dc.llm.usage()`](llm-and-evals.md#token-and-cost-tracking), then aggregate directly in SQL with no deserialization:

```python
import datachain as dc

scored = (
    dc.read_storage("gs://datachain-demo/chatbot-KiT/", type="text", anon=True)
    .settings(llm="openai/gpt-4o-mini", parallel=4)
    .map(
        summary=dc.llm.complete("file", "Summarize this dialog in one sentence."),
        usage=dc.llm.usage(),
    )
    .save("llm_responses")
)

print(
    f"Known spend: ${scored.sum('usage.cost_usd') or 0.0:.4f} "
    f"({scored.sum('usage.input_tokens') or 0:,} input tokens) "
    f"across {scored.count()} rows"
)
```
