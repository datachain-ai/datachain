---
title: Exporting Data
---

# Exporting Data

Terminal operations trigger chain execution and produce output. Export methods get data out of DataChain into formats that downstream tools consume.

## DataFrames and Files

```python
import datachain as dc

chain = dc.read_storage("s3://bucket/data/").filter(dc.C("file.size") > 0)

# To pandas DataFrame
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

### Parquet

`to_parquet()` writes a chain to a local path or remote storage (`s3://`, `gs://`, `az://`, `hf://`), either as a single file or a partitioned dataset. It embeds the chain schema in Parquet metadata, so reading it back with `read_parquet()` preserves exact Python types (models, `File`, `dict`, `Union`, etc.) — unlike external Parquet files where types are inferred.

```python
chain.to_parquet("s3://bucket/results.parquet")
chain.to_parquet("s3://bucket/by-label/", partition_cols=["label"])
```

For large exports, you can split the output into byte-bounded shards (`part-00000.parquet`, `part-00001.parquet`, ...) with `max_shard_bytes`, or cap row-group memory with `max_row_group_bytes`:

```python
chain.to_parquet("s3://bucket/shards/", max_shard_bytes=256 * 1024 * 1024)
```

### Lance tables

`to_lance()` requires `pip install 'datachain[lance]'`. It writes a versioned Lance table directory by default (`table=True`), storing `DataModel` signals as Arrow `struct` columns so nested fields such as `p.x` work natively in Lance, LanceDB, and DuckDB:

```python
chain.to_lance("s3://bucket/results.lance", mode="overwrite")
chain.to_lance("output/shard.lance", table=False)  # single standalone .lance file
```

- `mode="create"` (default) raises `FileExistsError` if the target table or file already exists; `mode="overwrite"` commits a new table version (or replaces a standalone file).
- `fs_kwargs` accepts fsspec option names; `storage_options` accepts Lance option names and overrides translated keys.

## Export Placement Strategies

When exporting to storage, the `placement` parameter controls how file paths are constructed:

- **`filename`**: retains only the original filename, discards directories
- **`filepath`**: preserves the relative directory structure
- **`fullpath`**: prefixes paths with the storage host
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

## Train/Test Split

```python
from datachain.toolkit import train_test_split

train, test = train_test_split(chain, [0.7, 0.3])
train, test, val = train_test_split(chain, [0.7, 0.2, 0.1])
```

Each split is a full chain that can be saved, exported, or fed to `to_pytorch()`.

## Extracting Results in Python

```python
# Single column as a flat list
scores = chain.to_values("score")  # -> [0.9, 0.7, 0.3]

# Multiple columns as tuples
rows = chain.to_list("file", "label")  # -> [(File, "cat"), (File, "dog")]
```

For processing chain results, prefer `map()`/`gen()` over extracting and looping; they preserve parallelism and lineage.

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

classifier = pipeline(
    "sentiment-analysis",
    device="cpu",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
)


def is_positive_dialogue_ending(file) -> bool:
    dialogue_ending = file.read()[-512:]
    return classifier(dialogue_ending)[0]["label"] == "POSITIVE"


chain = (
    dc.read_storage("gs://datachain-demo/chatbot-KiT/", type="text", anon=True)
    .settings(parallel=8, cache=True)
    .map(is_positive=is_positive_dialogue_ending)
    .save("file_response")
)

positive_chain = chain.filter(dc.C("is_positive") == True)
positive_chain.to_storage("./output")
print(f"{positive_chain.count()} files were exported")
```
