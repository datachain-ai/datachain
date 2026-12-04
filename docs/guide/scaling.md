---
title: Scaling and Performance
---

# Scaling and Performance

DataChain has a layered optimization architecture. Each layer eliminates a source of waste.

## Parallel Execution

`settings(parallel=N)` runs N processes, each with its own model instance. `parallel=True` uses the CPUs available to the job, respecting container CPU limits. Fractional limits round up: a 1.5-CPU limit gives two processes.

```python
import datachain as dc

chain = (
    dc.read_storage("s3://bucket/images/", type="image")
    .settings(parallel=8)
    .map(emb=compute_embedding)
    .save("image_embeddings")
)
```

`settings(threads=N)` runs N UDF calls at once in each process (rows in `map()` and `gen()`, batches in `batch_map()`, partitions in `agg()`), for I/O-bound UDFs that read part of a file or call an API (`prefetch=0`). Threads share the UDF and its `setup()` state, which must be safe for concurrent use. With `threads>1`, `gen()` holds one input's outputs in memory per thread.

## Distributed Execution

`settings(workers=K)` spreads work across K machines via Studio's BYOC model (10-300 machine Kubernetes clusters). Processes and workers compose: `parallel=8, workers=50` means 8 processes on each of 50 machines.

```python
import datachain as dc

(
    dc.read_storage("s3://bucket/images/", type="image")
    .settings(parallel=8, workers=50, cache=True)
    .map(emb=compute_embedding)
    .save("image_embeddings")
)
```

### How many workers a job gets

A Studio job has two worker counts:

- **Start count**: the workers the job starts with, set by `--workers` in `datachain job run` or `workers` in the API. When it is not set, the job takes `num_workers` from the script header, or starts on one worker.
- **Max workers**: the most workers the job may use, set in the run settings in Studio or by `max_workers` in the API. When it is not set, it equals the start count.

While an operation with `settings(workers=K)` runs, the job adds workers up to K, but never more than its max workers or the free capacity of the cluster. For example, a job that starts with 10 workers and sets no max workers runs a `workers=20` operation on 10 machines; with max workers 30, it gets 20.

`workers` is the number of machines an operation asks for, not an upper limit: when the job already has more workers running, the operation uses all of them. The exception is `workers=1`, which always runs on one machine.

The script header sets the start count like this:

```python
# /// script
# [tools.datachain.workers]
# num_workers = 3
# ///
```

## Data Stays in Storage

DataChain's storage-native architecture means files live in cloud storage and are never copied. The File abstraction operates by reference: only files needed by Python operations are downloaded, and only when their content is actually accessed.

## Async Prefetch

`map()` and `gen()` download up to 16 files in parallel per process, aiming for 512 MiB ahead; at least 4 files stay ahead, however large, so the 512 MiB is a target, not a cap. Set `prefetch=N` to change the count (this drops the size target unless `prefetch_bytes` is also set), `prefetch_bytes` to change the size (a cap: a larger file downloads alone), or `prefetch=0` to turn it off. A parent file, such as a tar shard, stays in the temporary cache until the UDF ends, so disk use can exceed the size.

In `batch_map()`, `prefetch` counts batches; see [Batched Inference](batch-inference.md#prefetch).

Prefetch runs only when a UDF receives a `File` object. Attributes such as `file.path` and `file.size` come from the listing, so a UDF that receives only them through `params=` downloads nothing.

For metadata-only UDFs using `file.get_info()` or `file.read_bytes(n)` with `n > 0`, set `.settings(prefetch=0)`. These reads reuse cached files without populating the cache. The amount read depends on the format; some formats require the entire file.

## File Cache

`settings(cache=True)` stores downloaded files locally. On the next run, the same files are served from cache.

```python
import datachain as dc

chain = (
    dc.read_storage("s3://bucket/images/", type="image")
    .settings(parallel=8, cache=True)
    .map(emb=clip_embedding)
    .save("image_embeddings")
)
```

Cache identifies files by path, etag, and version. If a file is overwritten on storage, DataChain re-downloads it.

On distributed clusters in Studio, cache can be a shared volume so all machines read from the same cache directory.

## Checkpoints

Checkpoints make failure recoverable without reprocessing from scratch. DataChain tracks execution state and reuses results of previous runs.

Two levels of checkpointing operate independently:

- **Dataset checkpoints** skip entire `save()` calls when the chain hash matches
- **Python-operation checkpoints** save per-row progress inside `map()` and `gen()`; if an operation fails mid-execution, only unprocessed rows are recomputed

```bash
# Force full re-run
export DATACHAIN_IGNORE_CHECKPOINTS=1
```

Checkpoints work in script-based execution only, not in the Python REPL or Jupyter notebooks.

## Delta Updates

`delta=True` processes only new and changed files:

```python
import datachain as dc

chain = (
    dc.read_storage(
        "s3://bucket/data/",
        update=True,
        delta=True,
        delta_on="file.path",
        delta_compare="file.last_modified",
    )
    .map(result=process_file)
    .save("processed_data")
)
```

The resulting dataset is always complete, containing both previously processed and newly processed records.

### The Error Field Pattern

Standard approach for production queries that auto-retry failures:

```python
import datachain as dc


def process_file(file):
    try:
        content = file.read_text()
        result = analyze_content(content)
        return {"content": content, "result": result, "error": ""}
    except Exception as e:
        return {"content": "", "result": "", "error": str(e)}


chain = (
    dc.read_storage(
        "s3://bucket/data/",
        delta=True,
        delta_on="file.path",
        delta_retry="error",
    )
    .map(result=process_file)
    .save("processed_files")
)
```

On each run, DataChain processes newly added files (delta) and re-processes previously failed records (retry). Transient failures resolve automatically.

## Bucket Listing Cache

Storage listings are cached as datasets. Scanning a GCS bucket of 1M files takes minutes once, then queries resolve instantly.

## Vectorized Operations

Data-engine operations (filter, group_by, order_by, mutate, aggregate) run as SQL inside the Query Engine at warehouse speed. The entire [function library](functions.md) runs natively without Python.

## Dataset Reuse

The most powerful optimization: starting from previously computed results. When a query consumes `read_dataset("embeddings")` instead of recomputing from raw files, it skips all upstream work. This is why `save()` is the default terminal operation.

## Optimization Summary

| Layer | What it eliminates | How to enable |
|---|---|---|
| Data stays in storage | Unnecessary file copies | Automatic (File abstraction) |
| Bucket listing cache | Redundant storage scans | Automatic |
| Async prefetch | I/O idle time | `settings(prefetch=N)` |
| File cache | Redundant downloads | `settings(cache=True)` |
| Checkpoints | Wasted computation on failure | Automatic (scripts only) |
| Delta updates | Reprocessing unchanged data | `delta=True` on read |
| Parallel compute | Sequential bottleneck | `settings(parallel=N)` |
| Distributed compute | Single-machine ceiling | `settings(workers=K)` (Studio) |
| Vectorized ops | Python overhead for SQL-expressible work | Use data-engine operations |
| Dataset reuse | Recomputing upstream work | `save()` + `read_dataset()` |

## Complete Example: Delta Processing for Growing Datasets

Process only new and changed files on each run. The resulting dataset is always complete:

```python
import datachain as dc

chain = (
    dc.read_storage(
        "s3://bucket/incoming/",
        update=True,
        delta=True,
        delta_on="file.path",
    )
    .settings(parallel=8)
    .map(result=process_file)
    .save("processed_incoming")
)
```

Each run adds new files to the dataset while preserving all previously processed results. Combined with checkpoints, this means a query can handle both growing data and mid-run failures without any special logic.
