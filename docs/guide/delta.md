# Delta Processing

Delta processing allows you to optimize the creation of new dataset versions by calculating and processing only the differences (deltas) between dataset versions. This is especially useful when working with large datasets that change incrementally over time.

## Overview

When working with large datasets that receive regular updates, reprocessing the entire dataset each time is inefficient. The `delta=True` flag in DataChain enables incremental processing, where only new or changed records are processed.

## How Delta Processing Works

When delta processing is enabled:

1. DataChain calculates the difference between the latest version of your source dataset and the version used to create the most recent version of your result dataset
2. Only the records that are new or modified in the source dataset are processed
3. The result dataset is updated with the processed records, replacing outdated results and removing results for deleted source records

This optimization significantly reduces processing time and resource usage for incremental updates.

## Usage

Delta processing can be enabled through the `delta` parameter when using `read_storage()` or `read_dataset()`:

```python
import datachain as dc

# Process only new or changed files
chain = (
    dc.read_storage(
        "data/",
        update=True,  # Refresh the storage index
        delta=True,  # Enable delta processing
        delta_on="file.path",  # Field that uniquely identifies records
        delta_compare="file.last_modified",  # Field to check for changes
    )
    .map(result=process_function)
    .save(name="processed_data")
)
```

## Parameters

- **delta**: Boolean flag to enable delta processing
- **delta_on**: Field(s) that uniquely identify rows in the source dataset. The default is `("file.path", "file.etag", "file.version")`.
  On GCS the default skips the etag, so a metadata-only change is not reprocessed: the key is the generation (`file.version`) with versions, the content is compared by `file.md5` without.
- **delta_result_on**: Field(s) in the resulting dataset that correspond to `delta_on` fields (if they have different names).
  The chain must keep the key values: changing them through `mutate`, `select`, `flat_map`, or `gen` raises an error unless `delta_unsafe=True`. (`flat_map()` keeps parent key columns automatically.)
- **delta_compare**: Field(s) used to check if a record has been modified

## Example: Processing New Files Only

```python
import time
from pydantic import BaseModel
import datachain as dc


class ProcessedFile(BaseModel):
    content: str
    processed_at: str


def process_file(file: dc.File) -> ProcessedFile:
    """Process a file and return typed results."""
    content = file.read_text()
    # Simulate processing time
    time.sleep(0.1)
    return ProcessedFile(
        content=content,
        processed_at=time.strftime("%Y-%m-%d %H:%M:%S"),
    )


# Process only new or modified files
chain = (
    dc.read_storage(
        "data/",
        update=True,  # Update the storage index
        delta=True,  # Process new and changed files; remove deleted files' results
        delta_on="file.path",  # Files are identified by their paths
    )
    .map(result=process_file)
    .save(name="processed_files")
)

print(f"Processed {chain.count()} files")
```

## Combining with Retry Processing

Delta processing can be combined with [retry processing](./retry.md) to create a powerful workflow that both:

1. Processes only new or changed records (delta)
2. Reprocesses records with errors or that are missing (retry)

## Using Delta with Restricted Methods

By default, delta updates disallow global or multi-row operations before `.save()`:

- `merge`, `union`, `subtract`, `diff`, `file_diff`
- `distinct`, `agg`, `group_by`, `unnest`, `group_runs`, `sample`, and window functions
- `mutate`, `select`, `flat_map`, or `gen` that changes delta-key values

While a chain is in delta mode, it only holds **new or changed rows** (for example, 5 new files out of 1,005). Running `group_by` or `merge` on that partial slice produces wrong results.

### Splitting Delta and Global Stages with `save()`

Keep **per-row** work (`map`, `batch_map`, `filter`, `mutate`) inside `delta=True`, then end that stage with `.save("name")`.

`.save()` merges the new rows with the previous version into a **complete** dataset (all 1,005 rows) and returns a normal `DataChain` (`delta == False`), where `merge`, `group_by`, `sample`, and `diff` run over the full saved version:

```python
import datachain as dc

# Stage 1: incremental per-row processing (only new/changed files)
processed = (
    dc.read_storage("s3://bucket/images/", update=True, delta=True)
    .map(emb=compute_embedding)
    .save("image_embeddings")  # merges delta with prior rows; normal DataChain
)

# Stage 2: global SQL operations over the full saved dataset
summary = (
    processed.merge(dc.read_dataset("labels"), on="file.path")
    .group_by(count=dc.func.count(), partition_by="label")
    .save("embedding_summary")
)
```

!!! warning "Completeness is an application-level decision"
    `.save()` guarantees Stage 2 sees all rows saved so far — **not** that your upstream source was complete when the run started (for example, a folder still being uploaded or rows that failed in `map()`). Before running `group_by` or `merge` in Stage 2, either verify completeness in your pipeline (such as checking a completion marker or filtering out failed rows) or explicitly accept partial groups until the next run catches up.

!!! note "Use `save()`, not `persist()`, to end a delta stage"
    Calling `.persist()` before `.save("name")` materializes all rows into a temporary table and bypasses incremental delta processing.

### Advanced Override: `delta_unsafe=True`

Pass `delta_unsafe=True` only when you intentionally need a restricted method *inside* the delta stage (for example, joining new rows against a static lookup table that never changes) and accept that earlier rows will not be recomputed if that table changes. When combining multiple delta sources, set `delta_unsafe=True` on each one and use the same result key.

## Schema Evolution and `SchemaDriftError`

When a delta update merges new or modified rows with unchanged rows from the previous version, DataChain applies forward-only schema widening:

- **Compatible additions widen automatically**: adding new `Optional` (`T | None`) columns or model fields — or widening an existing `T` column to `T | None` — succeeds automatically and fills existing unchanged rows with `None`.
- **Incompatible changes raise `dc.SchemaDriftError`**: removing existing columns, adding new non-optional columns, or changing a column's type raises `SchemaDriftError` with details on the missing, added, or mismatched columns.

If you intentionally make a breaking schema change (such as dropping a column or changing a field's type), run a full non-delta build (`delta=False`) or save the updated pipeline under a new dataset name.

## Delta with File-Backed Datasets

- **Provide a unique `delta_on` for tabular datasets:** The default key (`file.path`, `file.etag`, `file.version`) only applies when the dataset has a `file` column. Do not use `sys.id` for manually written files — it is positional and changes across versions.
- **Use directories or Lance for delta outputs:** Single-file paths (`to="out.parquet"`) are write-once; use a versioned directory (`to="runs"`) or a Lance table (`to="emb.lance"`) for repeated delta saves.
- **Keep baseline files readable:** A changed-input delta reads the previous source and output versions to compute the diff. If a backing file was removed or modified, restore it or delete the broken version (`dc.delete_dataset("name", version=...)`) and rerun.
- **Keep nullability consistent across manual files:** When registering hand-written CSV files alongside Parquet or Lance versions, pass an explicit `schema=` to `register_dataset()` so column types stay consistent.
