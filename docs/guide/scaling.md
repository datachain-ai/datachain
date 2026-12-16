---
title: Scaling and Performance
---

# Scaling and Performance

This page shows how to make a chain run faster: use more processes, use more machines in Studio, and skip downloads and computation that an earlier run already did.

## Parallel Execution

`map()`, `flat_map()`, `gen()`, `agg()` and `batch_map()` run your Python function on the rows. These Python operations, also called UDFs, run in a single process by default. To use more of the machine, set `parallel`:

```python
import datachain as dc

(
    dc.read_storage("s3://bucket/images/", type="image")
    .settings(parallel=8)
    .map(emb=compute_embedding)
    .save("image_embeddings")
)
```

`parallel=8` runs up to eight processes. `parallel=True` uses one process per available CPU. In a container, `parallel=True` follows the CPU limit, rounded up: a limit of 1.5 CPUs gives two processes.

Each process loads its own copy of your function and of any model it uses. Watch the memory: eight processes that each hold a 2 GB model need 16 GB.

In a local run, the processes take rows in small tasks, so a process that finishes early takes rows that the others have not started. Slow rows that sit next to each other, such as large files in one directory, are spread across the processes. With `partition_by`, each task holds whole partitions. `settings(min_task_size=N)` gives each process at least N consecutive rows at a time, so with fewer than N rows per process some processes stay idle.

A `settings()` call applies to every operation that follows it in the chain. A later `settings()` call changes only the values it sets, and `reset_settings()` restores the defaults.

## Distributed Execution

When one machine is not enough, Studio can run an operation on several machines at once. Each machine is called a worker. Set `workers` to ask for them:

```python
import datachain as dc

(
    dc.read_storage("s3://bucket/images/", type="image")
    .settings(parallel=8, workers=50)
    .map(emb=compute_embedding)
    .save("image_embeddings")
)
```

Every worker runs up to `parallel` processes, so 50 workers run up to 400 processes at once. Without `parallel`, each worker runs one process.

Use `workers` for Studio runs. To run the script on your own machine, remove it and use `parallel` to choose the number of processes.

### How Many Workers a Job Has

A job has two worker numbers: the **start count**, the workers it starts with, and **max workers**, the most it can grow to while it runs.

The start count is 1 by default. The usual way to change it is the `--workers` flag:

```bash
datachain job run script.py --workers 10
```

You can also pass `workers` in the API, set `DATACHAIN_JOB_WORKERS` in the job's environment variables, or put the number in the script header:

```python
# /// script
# [tools.datachain.workers]
# num_workers = 4
# ///
```

If several of these are set, the CLI flag or API value wins, then the environment variable, then the header.

By default, max workers equals the start count, so the job keeps the size it started with. To let it grow, set the "Max workers" field in the Studio run settings or `max_workers` in the API.

A job adds workers when an operation asks for more than the job has. For example, a job starts with 10 workers and runs an operation with `workers=20`. With max workers set to 30, the job grows to 20 workers, if the cluster has room. With max workers left unset, the operation runs on the 10 workers the job has.

Both numbers must fit within the worker limit of the compute cluster, or Studio rejects the job. The limit is the last number in the `Busy/Active/Max` column of `datachain job clusters`.

### How Rows Are Split Into Tasks

Studio splits the rows of an operation into tasks, up to 4 for each worker the operation asks for. With `workers=10` and 1,000,000 rows, that is 40 tasks of 25,000 rows. All workers of the job take tasks from one shared queue, one at a time, so a fast worker does more of them.

An operation gets at most 1,000 tasks, and an operation that asks for one worker runs as a single task. A `batch_map()` batch or an `agg()` partition always stays within one task.

When the job has more workers than an operation asks for, all of them take its tasks. With `workers=2` in a job of 10 workers, the operation has 8 tasks and runs on up to 8 workers. Only `workers=1` keeps an operation on one worker.

### Choosing the Task Size

The default suits most jobs. Change it when a slow or missing worker holds an operation up, or when tasks spend a long time loading a model.

Small tasks keep a slow or missing worker from holding up the operation, because the other workers take the tasks it has not started. Say an operation has 200 minutes of work and asks for 10 workers, but the cluster has room for only 9. With one task per worker, that is 10 tasks of 20 minutes: nine finish at minute 20 and the tenth runs alone until minute 40. With the default of 4 tasks per worker, that is 40 tasks of 5 minutes, and the nine workers finish everything in 25 minutes.

Large tasks save startup time. A model loaded with `.setup()` on the chain, or in the `setup()` method of a class-based operation, is loaded again for every task, in each of the task's processes. If loading takes 2 minutes, a worker that processes 4 tasks spends 8 minutes on it. With one task, it spends 2.

So when loading is slow, make the tasks larger. There are two ways:

- `settings(min_task_size=N)` gives every task at least N rows. With `workers=10`, 1,000 rows and `min_task_size=100`, the operation runs as 10 tasks of 100 rows. An operation with fewer than 2N rows runs as one task.
- Set `DATACHAIN_UDF_TASKS_PER_WORKER` in the job's environment variables to change the number of tasks per worker, 4 by default. `1` gives one task per worker.

For smaller tasks, raise `DATACHAIN_UDF_TASKS_PER_WORKER`. The limit of 1,000 tasks per operation still applies.

A large `min_task_size` can also reduce the number of workers, because an operation never uses more workers than it has tasks. With 300 rows, `min_task_size=100` and `workers=10`, there are 3 tasks, so at most 3 workers.

## Data Stays in Storage

Datasets keep references to the files in your storage, not copies of them. A file is downloaded only for a Python operation that takes the file as input. See [Async Prefetch](#async-prefetch) for when the download happens.

## Async Prefetch

Prefetch downloads files before the operation needs them. By default, `map()`, `flat_map()` and `gen()` download up to 16 files ahead in each process, up to 512 MiB in total. At least 4 files stay ahead however large they are, so with large files the total can be higher.

`prefetch=N` sets the number of files and removes the 512 MiB limit. `prefetch_bytes` sets the size limit; a file larger than it downloads alone. `prefetch=0` turns prefetch off.

```python
import datachain as dc

(
    dc.read_storage("s3://bucket/thumbnails/", type="image")
    .settings(prefetch=64)
    .map(emb=compute_embedding)
    .save("image_embeddings")
)
```

Thumbnails are small, so each one takes longer to request than to download. With 64 requests at a time, the function rarely waits for a file.

When files come from an archive, such as a tar shard, the whole archive stays on disk until the operation ends, so disk use can go above the size limit.

In `batch_map()`, `prefetch` counts batches instead of files, and the default is 2. See [Batched Inference](batch-inference.md#prefetch).

Prefetch runs only when the function receives a `File` object. Fields such as `file.path` and `file.size` come from the listing, so a function that takes only those fields through `params=` downloads nothing.

If a function reads only the start of each file, for example with `file.get_info()` or `file.read_bytes(n)`, set `prefetch=0` so that files are not downloaded in full. Such a read uses a cached file when there is one and does not add the file to the cache. How much `get_info()` reads depends on the file format, and some formats need the whole file.

## File Cache

`settings(cache=True)` keeps downloaded files on local disk. The next run reads them from the cache.

```python
import datachain as dc

(
    dc.read_storage("s3://bucket/images/", type="image")
    .settings(cache=True)
    .map(emb=compute_embedding)
    .save("image_embeddings")
)
```

A file that changed in storage is downloaded again once the listing sees the change. See [Bucket Listing Cache](#bucket-listing-cache).

In Studio, the cache can be on a shared volume, so all workers read the same files.

## Checkpoints

Checkpoints let a rerun of a script skip the work an earlier run finished. There are two kinds:

- **Dataset checkpoints** skip a `save()` when the chain that produces the dataset has not changed.
- **Operation checkpoints** save the progress of `map()`, `flat_map()`, `gen()`, `batch_map()` and `agg()` with `partition_by`. If one fails partway, the next run processes only the remaining rows.

Checkpoints work when you run a script, with `python script.py` or `datachain job run script.py`. In Studio, **Run** ignores checkpoints and **Resume** continues from the last checkpoint. To ignore checkpoints in a shell run, set `DATACHAIN_IGNORE_CHECKPOINTS`:

```bash
DATACHAIN_IGNORE_CHECKPOINTS=1 python script.py
```

See [Checkpoints](checkpoints.md) for what makes a checkpoint invalid.

## Delta Updates

`delta=True` processes only new and changed files:

```python
import datachain as dc

(
    dc.read_storage(
        "s3://bucket/data/",
        update=True,
        delta=True,
        delta_on="file.path",
        delta_compare="file.last_modified",
    )
    .map(result=analyze_file)
    .save("analyzed_files")
)
```

`delta_on` names the field that identifies a file, and `delta_compare` the field that shows it has changed. `update=True` lists the storage again, so that new files are found.

Each run processes new and changed files, keeps the results of unchanged ones, and removes the results of files deleted from storage. The saved dataset always matches the current files. See [Delta Processing](delta.md).

### Retrying Failed Rows

To retry failures automatically, return the error in a field and name that field in `delta_retry`:

```python
import datachain as dc


def process_file(file) -> tuple[str, str, str]:
    try:
        content = file.read_text()
        result = analyze_content(content)
        return content, result, ""
    except Exception as e:
        return "", "", repr(e)


(
    dc.read_storage(
        "s3://bucket/data/",
        update=True,
        delta=True,
        delta_on="file.path",
        delta_retry="error",
    )
    .map(process_file, output={"content": str, "result": str, "error": str})
    .save("processed_files")
)
```

Each run processes the new files and retries the rows whose `error` field is not empty, so a temporary failure gets another chance on the next run. `repr(e)` keeps the field non-empty even for an exception without a message. See [Retry Processing](retry.md).

## Bucket Listing Cache

DataChain saves the file listing of a storage path and reuses it for 4 hours. Listing a bucket with a million files takes minutes the first time, and later runs skip that step. To list the storage again sooner, pass `update=True` to `read_storage()`. See [Reading Data](reading-data.md).

## Vectorized Operations

Operations such as `filter()`, `mutate()`, `fillna()`, `group_by()` and `order_by()` run directly in the query engine, with no Python code per row. So do the [built-in functions](functions.md). Use them instead of a Python operation whenever they can do the job.

## Dataset Reuse

Start from a dataset you already saved instead of computing it again. A chain that starts with `dc.read_dataset("image_embeddings")` skips the listing, the downloads and the embedding step.

Within one script, call `persist()` on a chain that several later chains build on, so it is computed once.

## Settings and Environment Variables

Settings are passed to `settings()` in the chain:

| Setting | Default | What it does |
|---|---|---|
| `parallel` | 1 | Processes on each worker, or on your machine in a local run. `True` uses one per available CPU. |
| `workers` | The job's start count | Workers an operation asks for. Studio only. |
| `min_task_size` | 1 | Minimum rows per task. |
| `prefetch` | 16, or 2 in `batch_map()` | Files each process downloads ahead, or batches in `batch_map()`. `0` turns it off. See [Async Prefetch](#async-prefetch). |
| `prefetch_bytes` | 512 MiB | Total size of the files each process downloads ahead in `map()`, `flat_map()`, and `gen()`. See [Async Prefetch](#async-prefetch). |
| `batch_size` | 10,000 locally, 8,192 in Studio | Rows written to the database at once. Lower it if results are large and memory runs out. For rows per `batch_map()` call, use its `batch` argument. |
| `cache` | `False` | Keeps downloaded files for later runs. See [File Cache](#file-cache). |

Set environment variables in your shell. For a Studio job, set them in the "Environment variables" field of the run settings or with `--env` in `datachain job run`:

| Variable | Default | What it does |
|---|---|---|
| `DATACHAIN_SETTINGS_PARALLEL` | 1 | Number of processes for operations that do not set `parallel`. |
| `DATACHAIN_JOB_WORKERS` | 1 | Start count of a Studio job, from 1 to 10,000. |
| `DATACHAIN_UDF_TASKS_PER_WORKER` | 4 | Most tasks an operation is split into for each worker it asks for. Studio only. |
| `DATACHAIN_IGNORE_CHECKPOINTS` | 0 | `1` ignores saved checkpoints. See [Checkpoints](#checkpoints). |

## Summary

| Technique | What it saves | How to use it |
|---|---|---|
| Parallel execution | Time on one machine | `settings(parallel=N)` |
| Distributed execution | Time, by using many machines | `settings(workers=N)` in Studio |
| Data stays in storage | Copies of files | Automatic |
| Async prefetch | Waiting for downloads | `settings(prefetch=N)` |
| File cache | Repeated downloads | `settings(cache=True)` |
| Checkpoints | Work lost when a run fails | Automatic when you run a script |
| Delta updates | Processing unchanged files again | `read_storage(..., update=True, delta=True)` |
| Bucket listing cache | Repeated listing of a bucket | Automatic, for 4 hours |
| Vectorized operations | Running Python on every row | `filter()`, `mutate()`, `fillna()`, `group_by()` and built-in functions |
| Dataset reuse | Computing earlier steps again | `save()` and `read_dataset()`, or `persist()` |
