---
title: Datasets
---

# Working with Datasets

Datasets are the primary output and collaboration mechanism in DataChain. This guide covers creating, managing, versioning, and sharing datasets.

## Creating Datasets

DataChain separates a dataset's **registry metadata** (name, version, Pydantic schema, provenance) from **where its rows live**:

- **Dataset DB (`save("name")`)** — stores rows in DataChain's SQL warehouse (DuckDB over ZSTD-compressed Parquet files under `.datachain/datasets/` locally, ClickHouse in Studio). Best for intermediate stages, iterative exploration, fast repeated SQL queries, and centralized team collaboration.
- **Your own files (`save("name", to=...)`)** — writes versioned Parquet, Lance, or CSV/TSV files directly to your storage or project. Best for open-format deliverables, training handoffs (PyTorch, DuckDB, Polars, LanceDB), and avoiding duplicate copies in the warehouse.
- **Existing files (`dc.register_dataset(...)`)** — registers existing Parquet, Lance, or CSV files as a versioned dataset with zero copy.

### save(): Named, Versioned, Shared

`save("name")` creates an immutable, versioned dataset in the Dataset DB and records author, dependencies, and code automatically. Pass `to=...` to store the version in your own open files instead (see [Datasets in your files](#datasets-in-your-files)).

```python
import datachain as dc

# Intermediate dataset in the Dataset DB (fast repeated SQL queries & team sharing)
embeddings = (
    dc.read_storage("s3://bucket/images/", type="image")
    .map(emb=clip_embedding)
    .save("image_embeddings")
)

# Final selection saved directly as versioned Parquet in your own bucket
embeddings.filter(dc.C("file.size") > 10_000).save(
    "large_embeddings", to="s3://bucket/large_embeddings"
)
```

**`save()` is the default terminal operation**, not `show()` or `to_list()`. Any chain that runs a Python function should end in `save("name")` (or `save("name", to=...)` for open-file deliverables). This makes queries reusable instead of producing throwaway output.

### persist(): Anonymous, Script-Local

`persist()` creates a hidden dataset for caching within a script. Not in the registry, not versioned, not shared.

```python
import datachain as dc

base = (
    dc.read_storage("s3://bucket/images/", type="image")
    .map(emb=clip_embedding)
    .persist()
)

large = base.filter(dc.C("file.size") > 10_000).save("large_images")
small = base.filter(dc.C("file.size") <= 10_000).save("small_images")
```

## Datasets in your files

`save(name, to=...)` writes a dataset version to Parquet, CSV, TSV, or Lance in your storage or project instead of the warehouse. `dc.register_dataset()` records existing files (a file, a directory, or a glob) as a dataset without copying data to the warehouse. The dataset schema is auto-detected from the files or specified directly with `schema=`.

```python
chain.save("cats", to="s3://bucket/cats.parquet")  # single file
chain.save("runs", to="s3://bucket/runs")  # runs/1.0.0.parquet, ...
dc.register_dataset("logs", "s3://bucket/logs/*.parquet")  # zero-copy
dc.read_dataset("runs", version="1.0.0")
```

The final component of `to` determines how each version is stored (same rules for strings, local `Path` objects, and cloud URIs):

| Target | What each save writes |
| --- | --- |
| `archive.parquet`, `archive.pq`, `out.csv`, `out.tsv` | One file. Saving to the same path again raises `FileExistsError`. |
| `runs`, `runs/2026.12` | A directory with one Parquet file per version (`runs/1.0.0.parquet`, ...). Pass `partition_cols`, `max_rows_per_file`, or `max_shard_bytes` to write a multi-file version subfolder (`runs/1.0.0/part-*.parquet` or `runs/1.0.0/col=val/...`). |
| `runs`, `runs/2026.12` with `format="csv"` or `format="tsv"` | A directory with one CSV or TSV file per version (`runs/1.0.0.csv`, `runs/1.0.1.csv`, ...). |
| `cats.lance`, or `data/emb` with `format="lance"` | A Lance table directory (`cats.lance/` or `data/emb/`) with one table commit per dataset version. Earlier versions read their original commits. |

Extensions (`.parquet`, `.pq`, `.csv`, `.tsv`, `.lance`) are case-insensitive; numeric suffixes such as `2026.12` are treated as directory names, not extensions. If you pass `format=`, it must match the extension.

- **Register existing files by name:** `register_dataset()` (or `datachain dataset register NAME URI`) registers Parquet, CSV, or TSV files anywhere in your data lake as a named, versioned dataset (`dc.read_dataset("logs")`) without copying data.
- **Subfolder partitioning (Hive layout):** When Parquet files are organized in `key=value/` subfolders (such as `year=2025/month=01/part-0.parquet`), `register_dataset()` exposes those folder keys as columns and skips non-matching files when you filter on them.
- **Lance tables:** `register_dataset()` records a Lance table directory at its current version; pass `lance_version=` (a number or tag) to pin an older version. Standalone `.lance` files register like regular files.
- **Lazy, pinned reads:** `read_dataset()` reads backing files lazily and pins their content versions/ETags so reading fails if an unversioned file changes.
- **System IDs & extra files:** For manually written files without DataChain metadata, `sys.id` is positional (do not use it as a stable `delta_on` key). Versioned directories only read catalog-recorded files — extra files dropped into the folder are ignored.
- **Safe deletes:** Deleting a dataset version keeps your files.
- **Remote metastores:** Show only the stored preview for external versions and reject local paths.

## Versioning

Every `save()` auto-increments the version:

```python
import datachain as dc

dc.read_values(x=[1, 2, 3]).save("experiment")  # v1.0.0
dc.read_values(x=[1, 2, 3, 4]).save("experiment")  # v1.0.1
dc.read_values(x=[1, 2, 3, 4, 5]).save("experiment")  # v1.0.2
```

Read specific versions:

```python
ds = dc.read_dataset("experiment")  # latest
ds = dc.read_dataset("experiment", version="1.0.0")  # exact
ds = dc.read_dataset("experiment", version=">=1.0,<3.0")  # PEP 440 range
ds = dc.read_dataset("experiment", version=2)  # legacy int
```

Control version bumps:

```python
import datachain as dc

chain = dc.read_values(x=[1, 2, 3])
chain.save("experiment")  # 1.0.0
chain.save("experiment", update_version="patch")  # 1.0.1
chain.save("experiment", update_version="minor")  # 1.1.0
chain.save("experiment", update_version="major")  # 2.0.0
```

## Namespaces

Two-level namespace system: `team.project.name`.

```python
import datachain as dc

# Save with explicit namespace
dc.read_storage("s3://bucket/images/", type="image").map(emb=clip_embedding).save(
    "quant.prod.image_embeddings"
)

# Read with fully qualified name
ds = dc.read_dataset("quant.prod.image_embeddings")
```

Override defaults with environment variables:

```bash
export DATACHAIN_NAMESPACE="quant.prod"
```

Or per-chain:

```python
import datachain as dc

dc.read_values(scores=[1.2, 3.4, 2.5]).settings(
    namespace="dev", project="analytics"
).save("metrics")
```

Dataset URI scheme: `ds://namespace.project.name@v1.2.3`.

## Comparing Versions

`diff()` compares two chains row by row:

```python
import datachain as dc

v1 = dc.read_dataset("experiment", version="1.0.0")
v2 = dc.read_dataset("experiment", version="2.0.0")

changes = v2.diff(v1, on="id", compare=["score", "label"])
changes.show()
```

Status values: **A** (added), **D** (deleted), **M** (modified), **S** (same).

`file_diff()` compares file-level changes:

```python
import datachain as dc

old = dc.read_dataset("images", version="1.0.0")
new = dc.read_storage("s3://bucket/images/", update=True)

changes = new.file_diff(old, status_col="diff_status")
added = changes.filter(dc.C("diff_status") == "A")
```

## Management

```python
import datachain as dc

# List all datasets
for name, version in dc.datasets().to_iter("name", "version"):
    print(f"{name} v{version}")

# Inspect schema
ds = dc.read_dataset("image_embeddings")
print(ds.schema)

# Delete, move
dc.delete_dataset("old_experiment")
dc.delete_namespace("scratch")
dc.move_dataset("draft_results", "prod.validated_results")

# Add description and attributes
dc.read_storage("s3://bucket/images/", type="image").map(emb=clip_embedding).save(
    "image_embeddings",
    description="CLIP embeddings for product images",
    attrs=["NLP", "location=US"],
)
```

## Metrics and Parameters

Attach quantitative metrics to dataset versions:

```python
import datachain as dc

results = dc.read_dataset("training_data").map(prediction=run_model).save("predictions")

dc.metrics.set("accuracy", 0.95)
dc.metrics.set("f1_score", 0.91)

accuracy = dc.metrics.get("accuracy")
```

Read parameters from the environment:

```python
import datachain as dc

learning_rate = dc.param("learning_rate", 0.001)
batch_size = dc.param("batch_size", 32)
```

Parameters are captured in lineage so the exact configuration is always recoverable.

## CLI Commands

```bash
datachain dataset ls                    # list all datasets
datachain dataset describe <name>       # inspect schema, versions, lineage, script
datachain dataset register <name> <uri> # register existing Parquet/Lance/CSV files
datachain dataset rm <name>             # delete
datachain dataset edit <name>           # modify metadata
datachain dataset pull <name>           # pull remote dataset to local
datachain show <name>                   # display schema and info
datachain gc                            # garbage-collect orphans
```

CLI commands accept `--studio` or `--local` flags.

## Studio Sync

`read_dataset()` auto-falls-back to Studio when a dataset is not found locally. Use the CLI to pull datasets explicitly:

```bash
datachain dataset pull quant.prod.embeddings --studio
```
