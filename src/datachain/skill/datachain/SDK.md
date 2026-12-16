# DataChain SDK Reference

Core rules, operator cheat sheet, and canonical recipes. Check exact signatures via `help(dc.<name>)`.

## Core Rules

- **Imports:** `import datachain as dc`, `from pydantic import BaseModel` (`from datachain import model` for `BBox` [`.coords`, `from_coco`/`from_yolo`], `OBBox`, `Pose`, `Segment`). Never `from datachain import DataChain` and never shadow `dc`.
- **Save costly compute unfiltered:** end UDF pipelines with `.save("name")` (never bypass via `to_list()` + `open()`/`json.dump()`). Put cheap data-quality filters before UDFs and task thresholds after `.save()`. `.persist()` is script-local only.
- **Fine grain & provenance:** emit one row per detection/chunk/verdict (not `list[list[T]]`). Use `.flat_map()` to keep parent columns automatically; carry typed `dc.File` / `dc.VideoFile` fields when using `.gen()`.
- **Typed UDFs:** every UDF needs a return annotation (scalar or module-level `BaseModel`, no `dict`/`tuple`; lambdas only for `str`, else pass `output=`). In `.map()`, `-> list[T]` keeps one list column and generators raise; `.flat_map()` accepts `-> Iterator[T]` or `-> list[T]`; `.gen()` requires `-> Iterator[T]`.
- **UDF arg binding in `.map()`:** function parameter names match top-level column names and `.setup()` names automatically; pass `params=["file.path", ...]` for nested fields or renamed args (never pass `params=` with `dc.llm.*` / `dc.checks.*` `BoundSpec`s, which take column names directly).
- **Batched UDF shape (`batch=` required):**

| Primitive | Function receives | Function returns | Explicit `output=` (if needed) |
|---|---|---|---|
| `map` | `dc.ImageFile` | `list[float]` | `list[float]` |
| `batch_map(batch=32)` | `list[dc.ImageFile]` | `list[list[float]]` | `list[float]` (one row) |

- **Auth, prefetch, cache, Studio:** `anon=` auto-detects on `read_storage` (for UDF reads on saved public datasets, wrap in `with dc.Session("anon", client_config={"anon": True}):`). Default `prefetch=16` downloads full files; pass `prefetch=0` for header/range reads (`file.open(block_size=0)`) or live files. Leave `cache=False` unless re-reading files repeatedly. Guard Studio scaling with `if dc.is_studio(): chain = chain.settings(workers=8)`.
- **Performance guardrails:** Metadata-only UDFs must not accept `File` (triggers full downloads via default `prefetch=16`; pass `params=["file.path", ...]` or `prefetch=0`). `batch_map(batch=N)` with `prefetch=P` can hold up to `(2 * P + 1) * N` prefetched files per worker (no 512 MiB cap) — size `workers`/`batch` to RAM and disk. Stream large outputs with `to_iter()` instead of `to_list()` (avoids OOM). Use `.merge()` instead of closing over large Python dicts in UDFs (avoids cloudpickle blowup).
- **Live/volatile files:** `.settings(prefetch=0)`, catch `dc.FileChangedError` before `FileNotFoundError`, and call `file.resolve()` (or re-list for reproducible snapshots).
- **Joins & queries:** `merge()` has no `how=` (use `inner=True` or `full=True`, keyword-only `validate="1:1"|"1:m"|"m:1"|"m:m"`). `dc.func`/`dc.C` work directly in `merge(on=/right_on=)`, `group_by(partition_by=)`, and `order_by()`, whereas `dc.func.window(...)` and `group_runs(partition_by=...)` require column names/`dc.C` (use `.mutate()` first). Keep `.select_except()` after merges; `.save()` or `.persist()` UDF-bearing chains before multi-merge or downstream of `group_by()`.
- **`.filter()` & optional `BaseModel`:** always parenthesize `&`, `|`, `~` with `dc.C("col")` (never Python `and`/`or`/`not`); never test an optional `BaseModel` column with `dc.C("opt").isnot(None)` — filter on a leaf field (`dc.C("opt.status").isnot(None)`) or `dc.func.isnone("opt")` (and never `~dc.func.isnone(...)`).

## Operator Cheat Sheet

**Readers:** `read_storage`, `list_storage`, `read_csv` (`header=False` requires `output=` without `columns=`), `read_json`, `read_parquet`, `read_lance`, `read_hf`, `read_pandas`, `read_values`, `read_records`, `read_database`, `read_dataset`, `dc.describe`.

**Query & reshape (native):**
- `filter`, `mutate`, `select`, `select_except`, `order_by`, `distinct`, `limit`, `group_by`, `subtract`, `diff`, `file_diff`, `fillna`
- `merge(other, on=..., right_on=..., inner=False, full=False, *, validate=None)`
- `union(other, *, widen=True)` — auto-widens `T <-> T | None` and additive `Optional` fields (`widen=False` for strict equality)
- `unnest(col, *, output=None, index=None, keep_empty=False)` — top-level replaces source column; nested fields (e.g., `"doc.tags"`) require `output=`
- `group_runs(cond, time=..., partition_by=..., order_by=..., max_gap=..., **aggs)` — contiguous matching runs emitting `[*partition_by, start, end, duration, count, **aggs]` (`order_by=` is required when `time=` is omitted)
- `sample(n=None, *, frac=None, by=None, strata=None, seed=None, prob_col=None)` — **random when `seed=None` in all modes**; pass explicit `seed=<int>` for reproducible splits
- *Delta chains:* `unnest`, `group_runs`, `sample`, and `dc.evals.pair_by` all require `delta_unsafe=True` on delta chains.

**Compute & incremental:**
- `map`, `batch_map(batch=N)`, `flat_map(keep_empty=False, index=None)`, `gen`, `agg(partition_by=...)`, `setup(res=loader)`
- `fill_map(where=..., col=...)` — selective UDF/spec backfill (without `where=`, all-new signals run on all rows; existing targets need optional/float or `where=`)
- `read_storage(..., update=True, delta=True)` — tracks `delta_on`, `delta_compare`, `delta_retry`; when external model weights change without file/script edits, rebuild with **both** `delta=False` **and** `DATACHAIN_IGNORE_CHECKPOINTS=1`

**Export & archives:**
- `save`, `persist`, `to_values`, `to_list`, `to_iter`, `to_pandas(flatten=True)`, `to_csv`, `to_parquet`, `to_lance`, `to_jsonl`, `to_database`, `to_pytorch`
- `to_storage("./out", placement=...)` — plain `dc.File` defaults to `"fullpath"` (`"filepath"`/`"filename"`/`"etag"`); `"relpath"` requires `dc.TreeFile` (`file.as_tree_file("images/a.jpg")`, `file.content_digest()`), where `"relpath"` is the default
- `datachain.lib.zip.process_zip` (backed by `dc.ZipVFile`) — virtual ZIP member reads; pair `.gen(file=process_zip)` with `.settings(prefetch=0)` (not set automatically; may fall back to full download if Range is unsupported)

**`dc.func` highlights:** `cosine_distance`, `euclidean_distance`, `count`, `count_distinct`, `sum`, `avg`, `stddev`, `min`, `max`, `arg_max`, `arg_min`, `collect`, `json_extract(col, path, result_type=...)`, `cast`, `case`, `ifelse`, `isnone`, `path.*` (`parent`, `name`, `file_stem`, `file_ext`), `string.*`, `array.*`, and windows:
`w = dc.func.window(partition_by=..., order_by=..., *, rows=..., range_=...)` with `rank()`, `dense_rank()`, `row_number()`, `first()`, `lag()`, `lead()`, `avg()`, `sum()` via `.over(w)`.

**File types (`dc.*`):** `File`, `TreeFile`, `TextFile` (`"text"`), `ImageFile` (`"image"` -> `dc.Image`), `VideoFile` (`"video"` -> `dc.Video`, `VideoFrame`, `VideoFragment`), `AudioFile` (`"audio"` -> `dc.Audio`, `AudioFragment`), `McapFile`.

## Bucket inventory

One-off totals without saving or downloading:

```python
from collections import Counter
import datachain as dc

n, size, big = Counter(), Counter(), []
for f in dc.list_storage("s3://bucket/prefix/", versions=False):
    key = f.parent, f.get_file_ext()
    n[key] += 1
    size[key] += f.size
    if f.size > 1 << 30:
        big.append(f.path)
```

Reusable listing queried natively:

```python
import datachain as dc

files = dc.read_storage("s3://bucket/prefix/", versions=False)
by_ext = files.mutate(ext=dc.func.path.file_ext("file.path")).group_by(
    n=dc.func.count(), bytes=dc.func.sum("file.size"), partition_by="ext"
)
print(by_ext.to_list("ext", "n", "bytes"))

((n, total_bytes),) = files.group_by(
    n=dc.func.count(), bytes=dc.func.sum("file.size")
).to_list("n", "bytes")
```

## Per-file media metadata

Use `prefetch=0` (and `block_size=0` for seeking readers) so only headers/footers are fetched:

```python
import datachain as dc


def info(file: dc.VideoFile) -> dc.Video:
    return file.get_info()


meta = (
    dc.read_storage("s3://bucket/videos/", anon=True, type="video")
    .settings(parallel=True, prefetch=0)
    .map(info=info)
    .save("video_meta")
)
```

```python
import datachain as dc
import pyarrow.parquet as pq


def parquet_rows(file: dc.File) -> int:
    with file.open(block_size=0) as f:
        return pq.ParquetFile(f).metadata.num_rows
```

## Batched model inference

Load models once per worker via `.setup()` and overlap downloads with `prefetch=2`:

```python
import datachain as dc
from pydantic import BaseModel


class ImageEmb(BaseModel):
    embedding: list[float]
    width: int
    height: int


def load_encoder():
    import open_clip, torch

    torch.set_num_threads(1)
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k"
    )
    model.eval()
    return model, preprocess


def embed_images(file: list[dc.ImageFile], encoder) -> list[ImageEmb]:
    import torch

    model, preprocess = encoder
    images = [image.read().convert("RGB") for image in file]
    with torch.inference_mode():
        vectors = model.encode_image(
            torch.stack([preprocess(image) for image in images])
        )
        vectors = vectors / vectors.norm(dim=-1, keepdim=True)
    return [
        ImageEmb(embedding=vector, width=image.width, height=image.height)
        for vector, image in zip(vectors.tolist(), images, strict=True)
    ]


emb = (
    dc.read_storage("s3://bucket/images/*.jpg", anon=True, type="image")
    .settings(parallel=True, prefetch=2)
    .setup(encoder=load_encoder)
    .batch_map(img=embed_images, batch=32)
    .save("image_embeddings")
)
```

## Reshape, sample, and backfill

```python
import datachain as dc


def default_score(run_id: str) -> float:
    return 0.0 if run_id == "r1" else 0.5


events = dc.read_values(
    run_id=["r1", "r1", "r1", "r2"],
    ts=[0.0, 1.0, 2.0, 0.0],
    tags=[["ok"], ["err", "retry"], ["err"], ["ok"]],
    score=[1.0, None, None, 0.9],
)
flat = events.unnest("tags", output="tag")
runs = events.group_runs(
    dc.C("score").is_(None),
    time="ts",
    partition_by="run_id",
    max_gap=2.0,
)
split = events.sample(frac=0.5, strata="run_id", seed=42)
filled = events.fill_map(where=dc.C("score").is_(None), score=default_score)
```

## Search saved embeddings

```python
import datachain as dc

valid = dc.read_dataset("image_embeddings").filter(
    dc.func.array.length("img.embedding") > 0
)
(q,) = next(valid.limit(1).to_iter("img.embedding"))
top = valid.similarity_search("img.embedding", q, k=10, score_column="distance")
for (vec,) in valid.to_iter("img.embedding"):
    _ = len(vec)
```

## What changed since the last run

```python
import datachain as dc

names = dc.datasets(column="ds").to_values("ds.name")
prev = dc.read_dataset("bucket_index") if "bucket_index" in names else None
now = dc.read_storage("s3://bucket/prefix/", versions=False, update=True).save(
    "bucket_index"
)
if prev is not None:
    changes = now.file_diff(prev, deleted=True, status_col="status")
    print(changes.to_list("status", "file.path"))  # A added, M modified, D deleted
```

For topic guides, see `{skill_dir}/references/evals.md` and `{skill_dir}/references/robotics.md`.
