---
title: Best Practices
---

# Best Practices

Rules for writing correct, idiomatic DataChain code. Follow these to avoid the most common pitfalls.

## Import Convention

```python
# CORRECT
import datachain as dc

# CORRECT (for annotation types and custom models)
from datachain import model
from pydantic import BaseModel

# WRONG -- never import individual symbols
# from datachain import File, C, func
```

## Always Type Your Python Operations

Every function passed to `map()`, `flat_map()`, `gen()`, or `agg()` must have a return type annotation. Missing annotations default to `str` and crash at runtime.

```python
# GOOD
def classify(file: dc.File) -> str:
    return "positive"


# GOOD -- Pydantic model for multiple outputs
from pydantic import BaseModel


class Result(BaseModel):
    label: str
    confidence: float


def classify(file: dc.File) -> Result:
    return Result(label="positive", confidence=0.95)


# BAD -- no return type
def classify(file):
    return 0.95  # crashes: default is str
```

## Prefer Type Hints Over params/output

Rely on function annotations for auto-inference. Use `params=` only for nested column binding. Use `output=` only for non-str lambdas.

```python
# GOOD -- auto-inferred
def caption(file: dc.ImageFile) -> str:
    return describe(file.read())


# GOOD -- params for nested columns
chain.map(ext=lambda path: path.rsplit(".", 1)[-1], params=["file.path"])

# UNNECESSARY
chain.map(caption=caption, params=["file"], output=str)
```

## save() Before filter() on Expensive Operations

Filtering discards work that was never persisted. Save expensive Python operation output first, then filter.

```python
# GOOD
chain.map(result=expensive_llm_call).save("all_results")
dc.read_dataset("all_results").filter(dc.C("result.score") > 0.9).save("good_results")

# BAD -- discarded results are lost forever
chain.map(result=expensive_llm_call).filter(dc.C("result.score") > 0.9).save(
    "good_results"
)
```

## Materialize Before Reuse

When the same chain is consumed by multiple terminal operations, `save()` or `persist()` it first.

```python
# GOOD
base = chain.map(emb=compute_embedding).persist()
base.filter(dc.C("file.size") > 10_000).save("large")
base.filter(dc.C("file.size") <= 10_000).save("small")

# BAD -- embeddings computed twice
chain.map(emb=compute_embedding).filter(dc.C("file.size") > 10_000).save("large")
chain.map(emb=compute_embedding).filter(dc.C("file.size") <= 10_000).save("small")
```

## Choose Dataset DB vs File-Backed Datasets

- **Dataset DB (`save("name")`)**: use for intermediate stages, iterative exploration, fast repeated SQL queries (`filter`, `group_by`, `merge`, `diff`), and centralized team collaboration.
- **Your own files (`save("name", to=...)`)**: use for open-format deliverables (Parquet, Lance, CSV/TSV) consumed by external tools (PyTorch, DuckDB, Polars, LanceDB) or large outputs you want directly in your own bucket — instead of calling `save()` followed by `to_parquet()`.
- **Existing files (`dc.register_dataset(...)`)**: use to version and track existing Parquet, Lance, or CSV files without copying them.

For multi-version or `delta=True` pipelines using `to=`, pass a directory path (`to="s3://bucket/runs"`) or Lance table (`to="s3://bucket/runs.lance"`) rather than a single-file path (`to="out.parquet"`), which is write-once and raises `FileExistsError` on the next version.

```python
# GOOD -- intermediate in DB for fast re-querying, deliverable in open Parquet files
scored = chain.map(score=score_item).save("scored_items")
scored.filter(dc.C("score") >= 0.8).save("training_items", to="s3://bucket/training")

# UNNECESSARY -- duplicates rows and loses lineage on the Parquet file
training = scored.filter(dc.C("score") >= 0.8).save("training_items")
training.to_parquet("s3://bucket/training/1.0.0.parquet")
```

## Use settings(parallel=True) for Expensive Operations

Always parallelize ML inference, LLM calls, and heavy I/O. Omit for lightweight operations.

```python
# GOOD -- expensive model inference
chain.settings(parallel=8).map(emb=compute_embedding)

# UNNECESSARY -- simple metadata extraction
chain.map(ext=lambda path: path.rsplit(".", 1)[-1], params=["file.path"])
```

## Multiple Signals Per `map()`

`map()` accepts multiple keyword-function pairs; all functions run in a single pass over the rows, so it's faster than chaining separate `.map()` calls. If one function's parameter name matches another's output name, it receives that function's result (kwarg order doesn't matter).

```python
chain.map(
    stem=lambda name: name.rsplit(".", 1)[0],
    upper=lambda stem: stem.upper(),  # receives stem's output
)
```

For related fields produced together (e.g. by one LLM call), return a Pydantic model instead:

```python
from pydantic import BaseModel


class Result(BaseModel):
    label: str
    confidence: float


chain.map(result=classify)
```

## Use Native Analytics, Not Pandas

Use `group_by`, `count`, `sum`, `avg` instead of materializing to pandas.

```python
# GOOD
chain.group_by(avg_size=dc.func.avg("file.size"), partition_by="category")

# BAD
df = chain.to_pandas()
df.groupby("category")["file.size"].mean()
```

Several aggregates go in one `group_by`; without `partition_by` it is one query that returns one row. Combine conditional `where=` aggregates, sibling derived expressions (with `dc.func.safe_divide()` for portable float ratios), and `having=` in one `group_by()` instead of chaining `.filter() + .group_by() + .merge()` self-joins or follow-up `.mutate()` calls (see [Conditional Aggregates](functions.md#conditional-aggregates-where); `group_runs()` supports the same sibling derived expressions and filters with `.filter(...)`):

```python
# GOOD -- single-pass GROUP BY with where=, sibling derived expression, and having=
summary = runs.group_by(
    n=dc.func.count(),
    v1_avg=dc.func.avg("score", where=dc.C("arm") == "v1"),
    v2_avg=dc.func.avg("score", where=dc.C("arm") == "v2"),
    delta=dc.C("v2_avg") - dc.C("v1_avg"),
    partition_by="task",
    having=dc.C("n") >= 5,
)

# BAD -- multiple scans, self-joins, a follow-up mutate, and a late filter
counts = runs.group_by(n=dc.func.count(), partition_by="task")
v1 = runs.filter(dc.C("arm") == "v1").group_by(
    v1_avg=dc.func.avg("score"), partition_by="task"
)
v2 = runs.filter(dc.C("arm") == "v2").group_by(
    v2_avg=dc.func.avg("score"), partition_by="task"
)
summary = (
    counts.merge(v1, on="task")
    .merge(v2, on="task")
    .mutate(delta=dc.C("v2_avg") - dc.C("v1_avg"))
    .filter(dc.C("n") >= 5)
)
```

```python
# GOOD -- one query
((n, total),) = chain.group_by(
    n=dc.func.count(), bytes=dc.func.sum("file.size")
).to_list("n", "bytes")

# BAD -- two queries
n, total = chain.count(), chain.sum("file.size")
```

## Trailing Slash in Storage Paths

A trailing `/` is **not required** on bucket or prefix URIs — `dc.read_storage("s3://bucket/images")` and `dc.read_storage("s3://bucket/images/")` both list the directory/prefix as long as no single object exists at that exact key. Adding a trailing `/` makes prefix intent explicit, avoids ambiguity if an object and prefix share the same name, and skips the extra single-object check.

```python
# Both list the prefix
dc.read_storage("s3://bucket/images")
dc.read_storage("s3://bucket/images/")  # explicit prefix (skips single-object check)
```

## anon for Public Buckets

A public bucket is detected, so `anon` is optional. `anon=True` skips the detection.

```python
dc.read_storage("gs://datachain-demo/dogs-and-cats/")
dc.read_storage("gs://datachain-demo/dogs-and-cats/", anon=True)  # no detection
```

## Glob Patterns Inside read_storage()

Put glob patterns inside `read_storage()` so they appear in lineage, store only matching rows, and filter server-side on GCS.

```python
# GOOD
dc.read_storage("s3://bucket/images/**/*.jpg")

# BAD -- glob in Python, not tracked
import glob

for f in glob.glob("images/**/*.jpg"):
    ...
```

## Prefer setup() Over Stateful Classes

Use `.setup(x=lambda: init())` instead of class-based `Mapper` when you don't need teardown.

```python
# GOOD
chain.setup(model=lambda: load_model()).map(result=predict)


# OVERKILL for most cases
class MyMapper(Mapper):
    def setup(self):
        self.model = load_model()

    def process(self, file):
        return self.model(file.read())
```

## Avoid File Download for Metadata-Only Operations

Use `params=["file.path"]` to avoid downloading files when you only need path metadata.

```python
# GOOD -- no file download
chain.map(ext=lambda path: path.rsplit(".", 1)[-1], params=["file.path"])

# BAD -- downloads entire file just to read its path
chain.map(ext=lambda file: file.path.rsplit(".", 1)[-1])
```

## Header and Range Reads: prefetch=0

Prefetch downloads each whole file before the function runs, and so does `cache=True`. A function that reads only a header or a byte range (`get_info()`, `read_bytes(n)`, a Parquet footer, an MP4 index) runs with `prefetch=0` and no cache. A plain `file.open()` reads ahead in large blocks (50 MiB on S3), which suits reading a file in order; pass `block_size=0` to a seeking reader so it fetches only the ranges it asks for.

```python
import pyarrow.parquet as pq


def parquet_rows(file: dc.File) -> int:
    with file.open(block_size=0) as f:
        return pq.ParquetFile(f).metadata.num_rows


# GOOD -- reads each file's footer
chain.settings(parallel=True, prefetch=0).map(rows=parquet_rows)

# BAD -- downloads every whole file first
chain.settings(parallel=True).map(rows=parquet_rows)
```

## Merge, Don't Build Dicts

Read all sources as chains and merge. Never build Python dicts outside the chain.

```python
# GOOD
images = dc.read_storage("s3://bucket/images/")
labels = dc.read_csv("s3://bucket/labels.csv")
labeled = images.merge(labels, on="file.path", right_on="path")

# BAD
labels = {}
for row in csv.reader(open("labels.csv")):
    labels[row[0]] = row[1]
```

## Always Use DataChain for File Access

Never use `os.walk`, `glob.glob`, or `pathlib` for accessing data files. Always use DataChain APIs.

```python
# GOOD
dc.read_storage("s3://bucket/data/")
dc.File.at("s3://bucket/path/to/file.png")

# BAD
import os

for root, dirs, files in os.walk("/data"):
    ...
```

## select_except() After Merge

Drop duplicated columns after merge. Do all merges first, one `select_except()` at end.

```python
# GOOD
result = a.merge(b, on="id").merge(c, on="id").select_except("b.id", "c.id")

# BAD -- select_except between merges can lose columns needed for later merges
result = a.merge(b, on="id").select_except("b.id").merge(c, on="id")
```

## Single File vs Multi-File

Use `dc.File.at()` for one file, `read_storage()` for directories.

```python
# Single file
file = dc.File.at("s3://bucket/specific-file.json")

# Directory listing
chain = dc.read_storage("s3://bucket/data/")
```

## Shared Listing Prefix

Use a common parent prefix for multiple `read_storage()` calls; you get one listing and cache hits.

```python
# GOOD -- shared prefix, one cached listing
train = dc.read_storage("s3://bucket/dataset/train/")
test = dc.read_storage("s3://bucket/dataset/test/")

# BAD -- two separate listings
train = dc.read_storage("s3://bucket-a/train/")
test = dc.read_storage("s3://bucket-b/test/")
```

When reading multiple separate prefixes or buckets into one chain, pass them as a list — `dc.read_storage(["s3://bucket-a/train/", "s3://bucket-b/test/"])` lists them concurrently.

## Inline func Expressions

Pass `dc.func.*` directly to `on=`, `partition_by=`. Don't `mutate()` throwaway columns.

```python
# GOOD
chain.group_by(count=dc.func.count(), partition_by=dc.func.path.file_ext("file.path"))

# BAD -- unnecessary intermediate column
chain.mutate(ext=dc.func.path.file_ext("file.path")).group_by(
    count=dc.func.count(), partition_by="ext"
)
```
