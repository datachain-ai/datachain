---
title: Exporting Data
---

# Exporting Data

Terminal operations trigger chain execution and produce output. Export methods get data out of DataChain into formats that downstream tools consume.

## DataFrames and Files

```python
import datachain as dc

chain = dc.read_storage("s3://bucket/data/").filter(dc.C("file.size") > 0)

# To PyArrow Table or pandas DataFrame
table = chain.to_arrow()
table = chain.to_arrow("file.path", "file.size")
df = chain.to_pandas()

# To Parquet or Lance -- columnar formats, efficient for large datasets
chain.to_parquet("output/results.parquet")
chain.to_lance("output/results.lance")

# To CSV / JSON / JSONL
chain.to_csv("output/results.csv")
chain.to_json("output/results.json")

# Back to storage -- writes files to a new location
chain.to_storage("s3://bucket/output/", signal="file")
```

### Saving a named dataset

Prefer `save(name, to=...)` over `save(name)` followed by `to_parquet()`, `to_lance()`, or `to_csv()` whenever you want open files *and* DataChain versioning, schemas, and lineage. Use `save(name)` without `to=` when you want rows in the Dataset DB for faster repeated SQL queries and centralized team collaboration.

A `.parquet`, `.pq`, `.csv`, or `.tsv` target writes a single file (saving to the same path again raises `FileExistsError`). A path without an extension (such as `runs` or `runs/2026.12`) writes a directory with one file per version (Parquet by default, or CSV/TSV with `format=`). A `.lance` target — or an extensionless path with `format="lance"` — creates a Lance table directory and commits a new table version on each save.

```python
chain.save("results", to="output/results.parquet")  # single file
chain.save("metrics", to="output/metrics.csv")  # single file
chain.save("runs", to="s3://bucket/runs")  # dir: runs/1.0.0.parquet
chain.save("embeddings", to="data/emb", format="lance")  # Lance table dir
```

Single-file paths must not end with `/`; directories and Lance tables accept an optional trailing `/`. See [Datasets in your files](datasets.md#datasets-in-your-files) for all target rules.

### Parquet

`to_parquet()` preserves DataChain's column types — including Pydantic models, lists of objects, nullable fields, and dicts — so `read_parquet()` restores them automatically.

- A `.parquet` or `.pq` path writes one file and returns a `File` populated with storage metadata (`size`, `etag`, `version`, `last_modified`).
- A path without an extension (such as `logs_2026_01` or `runs/2026.12`) writes a directory of Parquet shard files and always returns a `list[File]`, even if only one file was written. Other alphabetic extensions such as `.csv` raise `ValueError`.

```python
written = chain.to_parquet("output/results.parquet")
print(written.size, written.etag)

restored = dc.read_parquet("output/results.parquet")
```

Directory exports write shards named `part-00000-<id>.parquet`, `part-00001-<id>.parquet`, and so on. Limit shard sizes with `max_rows_per_file` (default 1,048,576), `max_shard_bytes` (estimated uncompressed Arrow bytes), or `max_row_group_bytes`.

```python
shards = chain.to_parquet("s3://bucket/shards", max_shard_bytes=256 * 1024**2)
```

To organize exported files into subfolders by column value (Hive-style folders such as `year=2025/month=01/part-0.parquet`), pass `partition_cols` with a directory path (without `max_shard_bytes`). When you register the directory with `register_dataset()`, the partition values become columns:

```python
parts = chain.to_parquet("s3://bucket/events", partition_cols=["year", "month"])
```

- **Directory overwrites:** Directory exports replace previous DataChain-written Parquet files in that folder while leaving unrelated files untouched. Pass `existing_data_behavior="overwrite_or_ignore"` with `partition_cols` to keep existing files instead.
- **Single-file creation guard:** Single-file paths also accept `mode="create"` to raise `FileExistsError` if the file already exists.
- **Writable binary buffers:** Passing an open writable binary buffer (such as `io.BytesIO()`) writes one Parquet file to it and returns `None`.

### Column layout

- `to_parquet()` stores a `DataModel` signal as one column per field, named by its path, such as `file.path` or `p.x`. Older DataChain versions read this layout too, except values stored as JSON text: a non-null `dict` signal or `DataModel` field, and a `list[Model]` whose model has a `dict` field. Those need a current version; older ones raise an error.
- `to_lance()` stores `DataModel` signals as Arrow `struct` columns.
- Both store `list[Model]` as `list<struct>` and `dict` as JSON text.

!!! note "Portable Parquet exports vs. internal warehouse Parquet"
    `to_parquet()` (and `save(..., to=...)`) writes **portable Parquet** with DataChain's schema embedded in the Parquet footer (`KV_METADATA` / `ARROW:schema`), so `dc.read_parquet()` restores exact signals and `DataModel` types without type-guessing.
    Files in `.datachain/datasets/*.parquet` are **internal warehouse Parquet**: their schema lives in the `.datachain/db` SQLite metastore and they use internal warehouse column layout without DataChain footer metadata. Copying them into `dc.read_parquet()` will not restore DataChain models or schema — use `chain.to_parquet()` (or `save(..., to=...)`) for portable Parquet files.

### Native exports

Locally on DuckDB, single-file `to_parquet()`, `to_csv()`, `to_jsonl()`, and single-file Parquet `save(..., to=...)` stream directly through DuckDB `COPY TO` (staging locally before atomic local move or cloud upload) with byte/schema parity to the Python writers. Unsupported options or shapes — such as directory/sharded/partitioned Parquet, non-ZSTD Parquet `compression=`, custom CSV `quoting=`/`lineterminator=`, union or optional `DataModel` columns, or binary buffer targets — fall back transparently to Python. Control with `.settings(native_scan="auto" | "off" | "require")` or `DATACHAIN_NATIVE_SCAN` (when `"require"` is declined, `dc.NativeScanDeclined` is raised).

### Arrow and pandas exports

`to_arrow(*cols, include_hidden=True)` returns a `pyarrow.Table` with dotted leaf column names (e.g., `file.path`, `file.size`). On DuckDB, `to_arrow()` and `to_pandas()` (with default `as_object=False`) fetch columns directly through Apache Arrow without row-by-row Python materialization (complex `JSON`/`Array` columns still convert to Python objects in `to_pandas()`). Other warehouses fall back to the Python row iterator transparently.

### CSV formatting

`to_csv()` flattens nested fields into dotted columns (such as `p.x` or `user.name`), encodes lists and dicts as JSON, and bytes as base64. It accepts a single-character ASCII delimiter. The default line ending is `\n`. Custom `lineterminator` values require a PyArrow version with the CSV `eol` option.

- The default `csv.QUOTE_MINIMAL` quotes headers and every string cell. An empty string appears as `""` and `None` as an empty cell. Single-column nullable CSVs need `parse_options={"ignore_empty_lines": False}` in `read_csv()` so empty lines are read as `None` instead of skipped.
- Booleans appear as lowercase `true` and `false`.
- Datetimes use a space between the date and time, with six fractional digits and a `Z` suffix for UTC, for example `2023-01-01 00:00:00.000000Z`.
- `quoting` also accepts `csv.QUOTE_ALL` and `csv.QUOTE_NONE`. Passing `csv.QUOTE_NONNUMERIC` or any of the options `quotechar`, `escapechar`, or `dialect` raises `ValueError`.

### Lance tables

`to_lance()` requires `pip install 'datachain[lance]'`. It writes a versioned Lance table directory by default (`table=True`). Table names such as `cats.lance` and `data/emb` accept an optional trailing slash. A standalone file (`table=False`) requires a path without a trailing slash. Both forms require a name below the filesystem or bucket root. Nested fields such as `p.x` work natively as Arrow struct columns.

```python
chain.to_lance("s3://bucket/results.lance")
chain.to_lance("output/shard.lance", table=False)  # single standalone .lance file
```

- `mode="overwrite"` (default) commits a new table version or replaces a standalone file. Use `mode="create"` to raise `FileExistsError` if the target table or file already exists.
- `fs_kwargs` accepts fsspec option names; `storage_options` accepts Lance option names and overrides translated keys.

## Export Placement Strategies

When exporting to storage, the `placement` parameter controls how file paths are constructed:

- **`relpath`**: places [`TreeFile`](../references/data-types/treefile.md) rows at `relpath` (default for `TreeFile`)
- **`filename`**: retains only the original filename, discards directories
- **`filepath`**: preserves the relative directory structure
- **`fullpath`**: prefixes paths with the storage host (default for `File`)
- **`etag`**: uses the file ETag with original extension (guarantees uniqueness)

```python
chain.to_storage("./local-copy/", signal="file", placement="filepath")
```

Object keys can contain empty segments, such as `d//e.txt`. Local `to_storage` exports skip files whose destination path has an empty segment (with the `filepath` and `fullpath` placements) and log a warning; cloud storage with a flat namespace preserves them. Azure Data Lake Storage Gen2 accounts with a hierarchical namespace normalize empty segments, so use `placement="etag"` when exporting these keys there to avoid overwriting a distinct key such as `d/e.txt`.

`File.rebase()` rejects empty key segments when building a local destination, including `file://` URIs, to prevent distinct object keys from overwriting the same local file. This also protects rebased paths passed to `open()`, media writers or `File.upload()`. Choose an explicit filename or `placement="etag"` for keys that a local filesystem cannot preserve.

## PyTorch DataLoader Integration

DataChain exports directly to PyTorch datasets:

```python
from torch.utils.data import DataLoader
from transformers import CLIPProcessor
import datachain as dc

processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

ds = (
    dc.read_storage("gs://bucket/images/", type="image", anon=True)
    .map(label=lambda name: name.split(".")[0], params=["file.path"])
    .select("file", "label")
    .to_pytorch(
        transform=processor.image_processor,
        tokenizer=processor.tokenizer,
    )
)

loader = DataLoader(ds, batch_size=16)
```

## Train/Test Split and Stratified Sampling

```python
from datachain.toolkit import train_test_split

# Fast O(N) hash-bucket split
train, test = train_test_split(chain, [0.7, 0.3], seed=42)
train, test, val = train_test_split(chain, [0.7, 0.2, 0.1], seed=42)

# Named splits with dict weights
splits = train_test_split(
    chain,
    {"train": 0.7, "val": 0.15, "test": 0.15},
    seed=42,
)
splits["train"].save("dataset_train")

# Group-preserving (by=) and stratified (strata=) splits
train, test = train_test_split(
    chain,
    [0.8, 0.2],
    seed=42,
    by="patient_id",
    strata="label",
)

# Exact row counts without stratification (exact=True)
train, test = train_test_split(chain, [0.8, 0.2], seed=42, exact=True)

# Label every row in a single chain with split_col=
labeled = train_test_split(
    chain,
    {"train": 0.8, "test": 0.2},
    seed=42,
    split_col="split",
)
```

`train_test_split()` stays lazy (no eager `persist()`) and preserves Parquet/Lance column projection pushdown. Pass `by=` to keep whole groups in the same split, `strata=` for stratified splitting (implies `exact=True`), `exact=True` for exact unstratified split sizes, or `split_col=` to append an integer or string split label column instead of returning separate chains.

For reproducible stratified or group-aware sampling directly on a chain, use `sample(strata=..., seed=...)`:

```python
# Stratified 20% sample per class (pass seed= for reproducibility)
eval_subset = chain.sample(frac=0.2, strata="label", seed=42)

# Or a fixed count per stratum
balanced = chain.sample(n=100, strata="label", seed=42)
```

Each returned split or sample is a full chain that can be saved, exported, or fed to `to_pytorch()`.

## Extracting Results in Python

```python
# Single column as a flat list
scores = chain.to_values("score")  # -> [0.9, 0.7, 0.3]

# Multiple columns as tuples
rows = chain.to_list("file", "label")  # -> [(File, "cat"), (File, "dog")]
```

On DuckDB, `to_values()` and `to_list()` automatically use the Arrow-backed extraction path for plain non-model columns (scalars, lists, and dicts) when `pyarrow` is already imported (while keeping `pyarrow` lazily imported otherwise).

For processing chain results, prefer `map()`/`flat_map()` over extracting and looping; they preserve parallelism and lineage.

## Writing to Databases

`to_database()` writes chain results to any SQLAlchemy-compatible database:

```python
import datachain as dc

# Basic export
chain.to_database("results_table", "postgresql://host/db")

# Round-trip: database -> enrich -> write back
(
    dc.read_database("SELECT id, text FROM reviews", "postgresql://host/db")
    .settings(parallel=8)
    .map(sentiment=classify_sentiment)
    .to_database("review_sentiments", "postgresql://host/db")
)

# Conflict handling
chain.to_database(
    "products",
    "postgresql://host/db",
    on_conflict="update",
    conflict_columns=["id"],
)

# Column mapping
chain.to_database(
    "users",
    engine,
    column_mapping={"user.name": "name", "user.email": "email", "internal_id": None},
)
```

Rows are written in batches (default 10,000). The `on_conflict` parameter controls duplicate handling: `"ignore"` skips, `"update"` overwrites. `column_mapping` renames columns and can exclude columns by mapping them to `None`.

## Complete Example: Data Curation Pipeline

Read files, enrich with a local model, filter, and export the results:

```python
from transformers import pipeline
import datachain as dc


def load_classifier():
    return pipeline(
        "sentiment-analysis",
        device="cpu",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    )


def is_positive_dialogue_ending(file: list[dc.TextFile], classifier) -> list[bool]:
    endings = [f.read()[-512:] for f in file]
    preds = classifier(endings, truncation=True)
    return [p["label"] == "POSITIVE" for p in preds]


chain = (
    dc.read_storage("gs://datachain-demo/chatbot-KiT/", type="text", anon=True)
    .settings(prefetch=2, cache=True)
    .setup(classifier=load_classifier)
    .batch_map(is_positive=is_positive_dialogue_ending, batch=32)
    .save("file_response")
)

positive_chain = chain.filter(dc.C("is_positive") == True)
positive_chain.to_storage("./output")
print(f"{positive_chain.count()} files were exported")
```
