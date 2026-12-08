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
- **delta_result_on**: Field(s) in the resulting dataset that correspond to `delta_on` fields (if they have different names).
  The chain must keep the key values: changing them through `mutate`, `select`, `map`, `batch_map` or `gen` raises an error unless `delta_unsafe=True`. Copy the source key into the result key (`mutate(result_path=C("file.path"))`) before changing the source field. `map` and `batch_map` can't write a key at all; to build a result key inside a new model (`delta_result_on="parsed.url"`), use `gen`, which checks the key of every row.
- **delta_compare**: Field(s) used to check if a record has been modified

## Example: Processing New Files Only

```python
import datachain as dc
import time


def process_file(file):
    """Process a file and return results."""
    content = file.read_text()
    # Simulate processing time
    time.sleep(0.1)
    return {"content": content, "processed_at": time.strftime("%Y-%m-%d %H:%M:%S")}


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

By default, delta updates cannot be combined with the following methods:

1. `merge`
2. `union`
3. `subtract`
4. `diff`
5. `file_diff`
6. `distinct`
7. `agg`
8. `group_by`
9. `mutate`, `select`, `map`, `batch_map` or `gen` that overwrites or drops delta keys

These methods are restricted because they may produce **unexpected results** when used with delta processing. Delta runs the chain only on a subset of rows (new and changed records), while methods like `distinct`, `agg`, or `group_by` are designed to operate on the entire dataset.

Similarly, combining delta with methods like `merge`, `union`, `subtract`, `diff`, or `file_diff` may produce inconsistent results because the operation is being applied to replayed delta inputs rather than to the full logical datasets.

If you still need to use these methods together with delta, you can override this restriction by setting the additional flag:

```python
delta_unsafe = True
```

If more than one delta-enabled source participates in the same composed query, use the same result key and set `delta_unsafe=True` on every participating delta source.

`delta_unsafe=True` is an advanced option. Use it only when you know the participating delta sources are updated in a consistent way and the result of replaying only the changed rows will still match the result of recomputing the full query.
