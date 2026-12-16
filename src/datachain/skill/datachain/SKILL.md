---
name: datachain
description: Process and query data files in S3, GCS, Azure or local datasets, including inventories, media metadata, robotics recordings (MCAP, LeRobot), batched inference, saved results, refresh and resume.
---

# DataChain

DataChain lists files, runs Python processing and saves typed datasets for later queries. Use it for repeated analysis, model inference or long-running jobs. For a one-off question that a simple shell command answers, use that command.

Local workflows need no service or knowledge-base setup.

## Reuse saved results

For local project data:

```bash
datachain dataset ls                  # saved datasets in this project (run from the project root)
datachain dataset describe <name>    # schema, versions, direct dependencies and saved code
datachain show <name> --limit 5       # peek at rows and columns
```

If a saved dataset answers the question, query it with `dc.read_dataset(name, version=...)` instead of recomputing. Inspect recorded dependencies and code with `describe`. `read_storage` reuses listings under 4 hours old; pass `update=True` only when the bucket changed since (e.g. this script wrote to it) or the user asks to refresh.

In Python, `dc.describe(name)` returns recorded metadata. Run named Python scripts from the project directory so saved datasets record their code.

Save what is costly to compute. End every chain that decodes media or runs a model (audits, per-file features, scores, embeddings) with `.save("name")`, even for a single question, and name it by content. Follow-up sessions find it with `datachain dataset ls` and query it in SQL: no listing, no downloads, no decoding.

```python
import datachain as dc

# A later session: rows saved by the media metadata recipe below.
long_videos = dc.read_dataset("video_meta").filter(dc.C("info.duration") > 60)
print(long_videos.to_list("file.path", "info.duration"))
```

### Shared team state with Studio (optional)

With [Studio MCP](https://www.datachain.ai/docs/studio/user-guide/agents/mcp/) connected, inspect shared datasets and relevant jobs before computing. Use knowledge descriptions for discovery, then verify versions, schemas and producing code. Knowledge search covers only enriched datasets, so also browse the dataset catalog.

For new processing, follow the server's DataChain guide, choose an available execution option and save shared results in Studio. Clusters provide distributed compute; shared datasets and job tracking do not require one. If team access would help, suggest the connection guide; otherwise state that shared results were not checked.

## Recipes

Adapt these examples to the task and use the same model/preprocessing for saved and query embeddings.
The update recipe reuses `load_encoder` and `embed_images` from the inference example.
`read_storage("s3://bucket/prefix")` lists `prefix/`, not `prefix2/`; no trailing `/` needed. In UDFs, use `parallel=True`
(one process per CPU), not a larger number, and let errors raise: `except: return 0` turns a failed read into a wrong answer.

### Bucket inventory (metadata only, nothing downloaded)

One-off totals or searches that need no saved result: stream the listing with `dc.list_storage(..., versions=False)` and compute everything in one loop. Nothing is saved or downloaded.

```python
from collections import Counter
import datachain as dc

n, size, big = Counter(), Counter(), []
# versions=False skips version ids: a faster listing of the current files.
for f in dc.list_storage("s3://bucket/prefix/", versions=False):
    key = f.parent, f.get_file_ext()
    n[key] += 1
    size[key] += f.size
    if f.size > 1 << 30:
        big.append(f.path)  # a search in the same pass
```

Rows carry `path`, `size`, `etag`, `last_modified`, `source`, and `name`, `parent`, `get_file_ext()`. A
`list_storage` listing is not saved: each loop over it lists the bucket again, so compute everything in one loop.

Several passes or follow-up questions over the same listing: use `read_storage`. It saves the listing in the
project, and every query after that runs in SQL on the saved copy, no new listing:

```python
import datachain as dc

# List once, then reuse the saved listing.
files = dc.read_storage("s3://bucket/prefix/", versions=False)
by_ext = files.mutate(ext=dc.func.path.file_ext("file.path")).group_by(
    n=dc.func.count(), bytes=dc.func.sum("file.size"), partition_by="ext"
)
print(by_ext.to_list("ext", "n", "bytes"))

# Totals: count and bytes in one query. files.count() then files.sum(...) runs two.
((n, total_bytes),) = files.group_by(
    n=dc.func.count(), bytes=dc.func.sum("file.size")
).to_list("n", "bytes")
```

`func.path`: `parent`, `name`, `file_stem`, `file_ext`. `func.string`: `split(col, sep, limit)`, `length`,
`replace`, `regexp_replace`. Aggregate in SQL or stream with `to_iter()`; don't `to_list()` millions of rows.

- To filter one prefix several ways, save its whole listing once with `dc.list_storage(uri).save()`; `read_storage` calls under `uri` with the same `versions=` reuse it.
- Several aggregates go in one `group_by`; without `partition_by` it returns one row. For no files `n` is 0 and `bytes` is `None` or 0: test `n`.
- Path parts in SQL, not a UDF (a UDF taking `file` downloads it). `file.path` has no bucket prefix, so for
  `ABI-L1b-RadC/2017/059/x.nc`: `mutate(year=dc.func.array.get_element(dc.func.string.split("file.path", "/"), 1))`.

### Per-file media metadata

Prefetch downloads each whole file before the UDF runs. Set `prefetch=0` for UDFs that read only a header or a byte range: `get_info()`, `read_bytes(n)`, or `file.open()` passed to a seeking reader (Parquet footer, JPEG header, MP4 index). `cache=True` downloads whole files too, so leave it off for these reads. UDFs that read whole files, small ones especially, keep the default prefetch; some formats can only be read whole.

```python
import datachain as dc


def info(file: dc.VideoFile) -> dc.Video:
    # Width/height in display orientation, fps, duration, frames and codec.
    return file.get_info()


meta = (
    dc.read_storage("s3://bucket/videos/", anon=True, type="video")
    .settings(parallel=True, prefetch=0)
    .map(info=info)
    .save("video_meta")
)
print(
    meta.group_by(
        n=dc.func.count(),
        seconds=dc.func.sum("info.duration"),
        partition_by="info.codec",
    ).to_pandas()
)
```

Images: `type="image"` (does not filter by extension - add a glob like `images/*.jpg`), `def info(file: dc.ImageFile) -> dc.Image: return file.get_info()` (width, height, format).
Audio: `type="audio"`, `dc.AudioFile` -> `dc.Audio` (duration, sample_rate, channels).

Other formats: pass `file.open()` to the format's own reader, with the same `.settings(parallel=True, prefetch=0)`. A plain `file.open()` reads ahead in large blocks (50 MiB on S3), which suits reading a file in order; for a seeking reader, pass `block_size=0` to fetch only the ranges it asks for.

```python
import datachain as dc
import pyarrow.parquet as pq


def parquet_rows(file: dc.File) -> int:
    # block_size=0: fetch exactly the ranges the reader asks for.
    with file.open(block_size=0) as f:
        return pq.ParquetFile(f).metadata.num_rows
```

### Model inference over files (embeddings, detectors, classifiers)

```python
import datachain as dc
from pydantic import BaseModel


class ImageEmb(BaseModel):
    embedding: list[float]
    # Cheap facts recorded in the same pass, for later filters.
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


# Filter before downloading; overlap downloads with batched inference.
emb = (
    dc.read_storage("s3://bucket/images/*.jpg", anon=True, type="image")
    .settings(parallel=True, prefetch=2)
    .setup(encoder=load_encoder)
    .batch_map(img=embed_images, batch=32)
    .save("image_embeddings")
)
```

`setup()` loads the encoder once per process and passes it unchanged to each batch. Prefetch downloads full files ahead of inference. Budget memory and temporary disk space
for the batch size and worker count; see the [batch_map reference](https://www.datachain.ai/docs/references/datachain/#datachain.lib.dc.DataChain.batch_map).

Columns: `file.*`, `img.embedding`, `img.width`, `img.height`. If decode failures should be skipped, catch them inside `embed_images` and return a sentinel row, such as an empty embedding, for each failed input. Filter empty embeddings before searching. Otherwise, fix the failure and rerun to reuse saved checkpoints.

### Video frames

`VideoFile.get_frames(step=...)` yields frames with `.timestamp` and `.get_np()` for pixel arrays.
Use `flat_map()` to emit one row per frame while automatically keeping the source video `file` (and delta keys):

```python
from collections.abc import Iterator

import datachain as dc


def timestamps(file: dc.VideoFile) -> Iterator[float]:
    for frame in file.get_frames(step=10):
        yield frame.timestamp


dc.read_storage("s3://bucket/videos/", type="video").flat_map(
    timestamp=timestamps
).save("video_frames")
```

For self-contained `VideoFrame` / `VideoFragment` outputs (which already embed `video: VideoFile`), use `.gen()` to avoid duplicating `file` columns.

### MCAP robot logs

`dc.read_mcap()` reads `*.mcap` files (ROS 2, Foxglove) under a path.

```python
import datachain as dc

# One row per file, from its summary section only: messages are not scanned.
logs = dc.read_mcap("s3://bucket/logs/", topics="/joint_states")
logs.filter(dc.C("summary.messages") > 0).save("joint_logs")


def message_count(mcap: dc.McapSlice) -> int:
    # Reads only this window's chunks of its topics, when the file has chunk indexes.
    return sum(1 for _ in mcap.messages())


# duration=10: one row per 10 seconds of log time.
windows = dc.read_mcap("s3://bucket/logs/", topics="/joint_states", duration=10)
windows.settings(parallel=True).map(n=message_count).save("joint_windows")
```

Per-file columns: `mcap.*` (the file), `summary` (`McapSummary`, or `McapSummary | None` with `missing="keep"`: `messages`, `duration` in seconds, `start`, `end`, `topics`).
Window columns: `mcap.mcap.*` (the file), `mcap.start`, `mcap.end`, `mcap.topics`. `topics` limits what the summary counts and what windows return. Use `mcap.metadata("name")` + `slice.windows(duration)` on a `dc.McapSlice` to slice custom episodes.
Messages carry `topic`, `log_time`, `publish_time` and `data` (bytes); starts, ends and message times are nanoseconds. `mcap.messages(decoder_factories=[DecoderFactory()])`, with `DecoderFactory` from `mcap_ros2.decoder` or `mcap_protobuf.decoder`, fills `msg.decoded`.
By default (`missing="raise"`), files without a complete summary raise `FileError`; pass `allow_full_scan=True` to `dc.read_mcap()`, `mcap.messages(..., allow_full_scan=True)`, and `mcap.metadata(..., allow_full_scan=True)` to scan them from the start, `missing="skip"` to drop them with a warning, or `missing="keep"` (file mode only) to keep them with `summary=None`. Windows seek only when the file has chunk indexes (MCAP writers' default); otherwise process each file in one pass with `mcap.messages(topics)` on `dc.read_mcap(path)`.

### LeRobot datasets

`dc.read_lerobot()` reads LeRobot v3 datasets as one row per episode. It lists each root and reads only `meta/`; videos and frame data are loaded lazily.

```python
import json
import datachain as dc

root = "s3://bucket/dataset"
(info,) = dc.read_storage(f"{root}/meta/info.json").to_values("file")
fps = json.loads(info.read_text())["fps"]


def brightness(cam: dc.VideoFragment) -> float:
    # Seeks to the episode's first frame in the mp4 it shares with other episodes.
    return float(cam.video.get_frame(round(cam.start * fps)).get_np().mean())


scored = (
    dc.read_lerobot(root, missing="skip")
    .settings(parallel=True)
    .map(brightness=brightness, params=["videos.observation_images_wrist"])
    .save("episode_scores")
)
```

Columns: `uid`, `source` (`dc.LeRobotSource` with `uri`, `fps`, `robot_type`, ...), `task`, `frames` (`dc.LeRobotFrames` with `.to_pandas(columns=...)` / `.to_arrow(columns=...)`), `videos` (one `dc.VideoFragment | None` per camera), `issues` (`list[str]`), plus `meta/episodes/` columns (`episode_index`, `length`, `tasks`, ...).
Names are normalized: camera `observation.images.wrist` is `videos.observation_images_wrist`, column `data/file_index` is `data_file_index`.
By default (`missing="raise"`), missing data or video files raise immediately; pass `missing="keep"` to keep those rows with `None` in the missing field and details in `issues`, or `missing="skip"` to drop them with a warning. `stats/` columns are dropped: `dc.read_parquet(f"{root}/meta/episodes/")` has every episode and its stats.
For PyTorch training, filter `dc.func.array.length("issues") == 0` (or pass `missing="skip"` to `read_lerobot()` or `to_pytorch_lerobot()`), `.order_by("uid")`, and call `.settings(cache=True).to_pytorch_lerobot(delta_timestamps=...)` for a lazy map-style `Dataset` (each sample carries `dc_uid`, plus `<key>_is_pad` masks for windowed keys).

### Search saved embeddings (follow-up questions)

```python
import datachain as dc

q = text_or_image_embedding()  # same model and normalization as the saved embeddings
top = (
    dc.read_dataset("image_embeddings")
    .filter(dc.func.array.length("img.embedding") > 0)
    .similarity_search(
        "img.embedding", q, k=10, score_column="distance"
    )  # cosine distance = 1 - similarity
)
for path, d in top.to_iter("file.path", "distance"):
    print(path, 1 - d)
```

Combine with any filter before the search: `.filter(dc.C("img.width") > 400)`, joins with metadata
(`.merge(other, on="file.path")`), etc.

Each `similarity_search` scans the saved vectors. For repeated nearest-neighbor queries over saved
rows, load the vectors once and score at most 128 query rows at a time:

```python
import datachain as dc
import numpy as np

identities, embeddings = [], []
valid = dc.read_dataset("image_embeddings").filter(
    dc.func.array.length("img.embedding") > 0
)
for source, path, embedding in valid.to_iter(
    "file.source", "file.path", "img.embedding"
):
    identities.append((source, path))
    embeddings.append(np.asarray(embedding, dtype=np.float32))
# Embeddings use the same L2 normalization, so dot products are cosine similarities.
E = np.asarray(embeddings, dtype=np.float32)
del embeddings


def nearest_rows(query_rows):
    if len(E) < 2:
        return
    for start in range(0, len(query_rows), 128):
        indices = np.asarray(query_rows[start : start + 128], dtype=np.intp)
        scores = E[indices] @ E.T
        # Exclude each query's own global row, including in later blocks.
        scores[np.arange(len(indices)), indices] = -np.inf
        matches = scores.argmax(axis=1)
        for offset, (i, j) in enumerate(zip(indices, matches, strict=True)):
            yield int(i), int(j), float(scores[offset, j])
        del scores


# Use all rows, or selected positions from this loaded snapshot.
for i, j, similarity in nearest_rows(range(len(E))):
    print(i, identities[i], j, identities[j], similarity)
```

Indices identify rows in this loaded snapshot; they are not persistent IDs across dataset versions.
Duplicate `(source, path)` values remain distinct rows, and another row for the same file can be its
nearest neighbor. Keep the row indices with results instead of looking up a filename. Fewer than two
rows yields no neighbors. The vectors stay in memory, but score blocks are discarded as results stream.

### Join files with an annotation / metadata table

Small side files (labels, manifests, `list.txt`): read them with pandas, then join in DataChain.

```python
import datachain as dc, pandas as pd

(f,) = dc.read_storage("s3://bucket/annotations/list.txt", anon=True).to_values("file")
with f.open() as fh:
    labels = pd.read_csv(
        fh,
        sep=" ",
        comment="#",
        header=None,
        names=["stem", "class_id", "species", "breed_id"],
    )
labels = dc.read_pandas(labels)

images = dc.read_storage("s3://bucket/images/*.jpg", anon=True, type="image")
# Right-side columns keep their names.
joined = images.merge(
    labels, on=dc.func.path.file_stem("file.path"), right_on="stem", inner=True
)
```

Large tabular sources: `dc.read_parquet(uri)` / `dc.read_csv(uri)` / `dc.read_json(uri, format="jsonl")`.

### What changed since the last run

The saved listing is the state. Pin the previous one, list once and save, then diff:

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

### Keep results up to date when files are added, changed or deleted

```python
emb = (
    # update=True re-lists the bucket.
    dc.read_storage("s3://bucket/images/*.jpg", type="image", update=True, delta=True)
    .settings(parallel=True, prefetch=2)
    .setup(encoder=load_encoder)
    .batch_map(img=embed_images, batch=32)
    .save("image_embeddings")
)
```

Re-run the same script after the bucket changes. Only new and changed files (path + etag/version) go through
the UDF; rows of overwritten files are replaced and rows of deleted files removed, so the new version equals a
full recompute.
Put `update=True, delta=True` in the very first build script, so later refreshes are a re-run.

File delta tracks source files, not model code, weights or preprocessing. For a model change, rebuild with `update=True, delta=False` and save a new version under the same dataset name. If only weights or external preprocessing changed and the script did not, run with `DATACHAIN_IGNORE_CHECKPOINTS=1` to avoid reusing the checkpoint. Use another name when the user asks to keep parallel model variants.

### Resume a crashed or killed run

Re-run the same script unchanged (or with the bug fixed in the UDF) to reuse checkpoints already written
to storage. Completed work still buffered in memory may repeat after a kill. Do not promise per-row
durability or a fixed checkpoint interval. Do not rewrite the pipeline into a manual checkpointing loop.

### Evaluate outputs with checks and LLM judges

Run zero-token `dc.checks.*` (`secrets`, `canary`, `pii`, `patterns`, `schema`, `media`) before spending tokens (returns `Check(status, rules, details, error)` with `status` in `("pass", "fail", "error")`; use `.settings(prefetch=0)` for per-file error isolation and filter with `dc.C("x.status") == "pass"`, `== "fail"`, `== "error"`, or `!= "pass"`). Use `dc.evals.judge()` for rubric grading (`Score(value, status, reason)` keeps `"error"` and `"abstain"` separate from `0.0`, supports `type="image"|"document"`, `Windowed(agg="min"|"max")`, and fails fast on 400-404; for token/cost tracking add `usage=dc.llm.usage()` in the same `.map()`), and use `dc.llm.*` for general extraction or generation. Always `.save()` judge outputs before filtering. Once scored, use `dc.evals.pass_at_k()` / `dc.evals.pass_hat_k()` in `group_by()` for multi-trial estimators, `dc.evals.compare()` for multi-arm CIs and significance tests (reporting `n_error`, `n_unscored`, `n_unpaired`, `n_matched`), `dc.evals.diff()` to inspect regressions key-by-key (`pairing`, `change`, `delta`), and `dc.evals.validate()` to measure precision/recall/F1/kappa against ground-truth labels.

### Export

`chain.to_parquet("out.parquet")`, `chain.to_list("col1", "col2")`, `chain.to_iter("col")`.
`chain.to_pandas(flatten=True)` gives flat `info.width` columns; the default uses a MultiIndex.

Read `{skill_dir}/SDK.md` for API details when needed: storage arguments, settings, typed UDFs,
functions, windows and file types.
