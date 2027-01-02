---
title: Reading Data
---

# Reading Data

DataChain reads data from many sources and formats through a family of `read_*` entry points. Each returns a lazy chain: nothing executes until a terminal operation triggers it.

## Storage Files

`read_storage()` connects to any supported storage provider and returns a chain of File objects. It is the primary entry point for unstructured data: images, video, audio, PDFs, text. Bucket and prefix URIs work with or without a trailing slash; include a trailing slash (e.g., `gs://bucket/clips/`) when you want to mark a directory prefix explicitly rather than a single object key.

```python
import datachain as dc

images = dc.read_storage("s3://bucket/images/**/*.jpg", type="image")
videos = dc.read_storage("gs://bucket/clips/", type="video")
all_files = dc.read_storage("az://container/data/")
```

The `type=` parameter selects the right File subclass (`ImageFile`, `VideoFile`, `AudioFile`, `TextFile`). Without it, files are plain `File` objects with binary access.

- **Cached listings:** `read_storage()` caches the storage listing for 4 hours (`update=True` refreshes; `dc.listings()` shows saved snapshots).
- **Multiple URIs:** Pass a list or brace pattern (e.g. `dc.read_storage(["s3://bucket/a/", "s3://bucket/b/"])`) to list prefixes concurrently.
- **Filtered reads:** URI globs and `file.*` filters (`path`, `size`, `etag`, `last_modified`) store only matching rows (on GCS, suffix globs like `**/*.parquet` or `*.jpg` are also filtered server-side via `matchGlob`). To apply several different filters without re-listing, call `files = dc.read_storage(uri).persist()` first.
- **Versions:** Returns current objects by default; see [Versioned Buckets](listing-storage.md#versioned-buckets).

A public bucket is detected; `anon=True` skips the detection. For explicit keys or an S3-compatible storage such as MinIO, pass `client_config`:

```python
chain = dc.read_storage("gs://datachain-demo/dogs-and-cats/", anon=True)

minio = {
    "endpoint_url": "https://minio.example.com",
    "key": "access-key",
    "secret": "secret-key",
}
chain = dc.read_storage("s3://my-bucket/data/", client_config=minio)
```

Each chain reads its files with its own `client_config`, also after `union` or `merge`. When both chains list the same bucket with different configs, the left chain's config is used. On Hugging Face, all of `hf://datasets` counts as one bucket. A saved dataset is read with the configuration of the session that reads it.

To get the objects of a storage as rows in Python, without a chain or a saved snapshot, use `dc.list_storage()`: see [Listing Storage](listing-storage.md).

## Structured Formats

DataChain reads CSV, JSON, and Parquet directly from storage. These entry points parse the format and produce chains with typed columns.

```python
import datachain as dc

# CSV -- auto-detects delimiter, headers, column types
labels = dc.read_csv("s3://bucket/labels.csv")
labels = dc.read_csv("s3://bucket/csvs/", delimiter=";")

# JSON and JSONL -- with optional JMESPath for nested structures
meta = dc.read_json("gs://bucket/annotations.json", jmespath="images")
captions = dc.read_json("gs://bucket/coco.json", jmespath="annotations")

# Parquet and Lance -- glob patterns match standalone files (Parquet also reads Hive partitioning); pass a table directory path for a Lance table
data = dc.read_parquet("s3://bucket/data/*.parquet")
data = dc.read_parquet("s3://bucket/202{1..4}/{yellow,green}-{01..12}.parquet")
data = dc.read_lance("s3://bucket/table.lance")
data = dc.read_lance("s3://bucket/shards/*.lance")
```

### Direct native ingestion (Parquet, CSV, JSONL)

When eligible, `dc.read_parquet()`, `dc.read_csv()`, and `dc.read_json(..., format="jsonl")` ingest files directly into the SQL warehouse (in-memory DuckDB locally; Parquet also on ClickHouse in Studio) without streaming rows through Python. Unsupported shapes fall back transparently to the Python reader.

- **Parquet:** Supports column projection, Hive partition pruning, `source=True`, and `delta=True`. Heterogeneous schemas or HuggingFace metadata fall back to Python.
- **CSV:** Supports `source=True`, gzip/zstd compression, typed parsing, and projection. When projecting a few columns from a wide CSV, pass `.settings(native_scan="off")` to use PyArrow's column-skipping reader.
- **JSONL (`format="jsonl"`):** Supports gzip/zstd compression and flat Pydantic models with scalar or `list[scalar]` fields; nested models, `dict` fields, `jmespath`, `nrows`, or custom validators/serializers fall back to Python.
- **Many files (`100k+`):** Pass `uniform_schema=True` to `read_parquet()` or `read_csv()` to inspect only the first file for schema discovery (avoiding multi-file schema sampling; CSV ingestion still validates file headers):
  ```python
  data = dc.read_parquet("s3://bucket/logs/*.parquet", uniform_schema=True)
  labels = dc.read_csv("s3://bucket/labels/*.csv", uniform_schema=True)
  ```
- **Control & remote DuckDB reads:** Override per chain with `.settings(native_scan="auto" | "off" | "require")` or via `DATACHAIN_NATIVE_SCAN`. Remote S3/GCS/HTTPS direct reads in DuckDB use `httpfs` (`DATACHAIN_DUCKDB_HTTPFS=auto|install|off`; see [Environment Variables](env.md#duckdb-and-parquet)).

Timestamps are read as Python `datetime`, which holds microseconds. Digits beyond microseconds are dropped, for example in the nanosecond timestamps that pandas 2 writes to Parquet by default.

JMESPath is powerful for real-world JSON formats like COCO, where images, annotations, and categories live under different top-level keys. Each `read_json()` call with a different `jmespath` extracts one array, and you merge them together on shared IDs.

For complex JSON, auto-generate a Pydantic model from a sample file:

```python
from datachain.lib.meta_formats import gen_datamodel_code

code = gen_datamodel_code("s3://bucket/data.json", jmespath="images")
```

### Selecting and naming CSV, Parquet, and Lance columns

Parquet and Lance read only the columns your chain needs. Use `.select()` (or `.select_except()`) to pick columns lazily; DataChain pushes the projection down to the reader. CSV and JSON still read the whole file, but DataChain writes only the needed columns to its database.

All columns are read when:

- you pass `output` or `column` to a CSV, Parquet or Lance read;
- a `map()` comes before `select()`, so the map runs once and every later step reuses its results;
- the read is a delta update (`delta=True`, without `delta_unsafe=True`).

Each narrowed chain reads the file again. If you work with one file in several chains, call `persist()` first.

If your chain compares an integer, string, bool or bytes column with a constant (`==`, `!=`, `<`, `<=`, `>`, `>=`, `in_`, `between`), Parquet and Lance skip the rows that don't match while reading (except for `uint64` and categorical columns; a Lance table also reads every row when Lance can't apply the filter to a column's type). This works when the filter comes right after the read, or after other `filter()`, `select()` or `order_by()` calls (including reads with a matching `output={...}` dictionary on ordinary files). It doesn't apply when you pass `column` or a list/model `output`, or to delta reads without `delta_unsafe=True`. Each different filter reads the file again, so call `persist()` if you filter one file in many ways.

`output=` defines the result's names and Python types **by position**. A dictionary uses insertion order; CSV and `parse_tabular()` also accept a Pydantic model (field order) or a list of names (types inferred). Output names do not select or match input names. Supply exactly one output field for every input column, or omit `output` to infer names and types.

With an `output` dictionary or model, the columns come from the first file by path, and every file is read by those names. Partition columns (from folders like `year=2024/`) and a pandas index saved as a column can be left out of `output` when they come last.

For an ordinary Parquet file with columns `a, b, c`:

```python
data = dc.read_parquet("s3://bucket/data.parquet").select("c")
data = dc.read_parquet("s3://bucket/data.parquet").select("c", "a")

data = dc.read_parquet(
    "s3://bucket/data.parquet", output={"c": float, "b": float, "a": float}
)  # Renames a, b, c to c, b, a by position
```

An `output={"c": float}` supplies only one field for three columns and raises an error. Use `.select("c")` to read only `c` (and `.mutate(c=dc.func.cast("c", float))` if you also need to cast it). The same rules apply to CSV files.

CSV's `column_types=` controls parsing before `output` is applied. Its keys are input names, before normalization or renaming, and it does not select columns. For example, preserve the leading zero in `02134` and keep only that column:

```python
labels = dc.read_csv(
    "s3://bucket/labels.csv",
    column_types={"ZIP Code": "string"},
).select("zip_code")
```

With `header=False`, `output` is required and supplies names for every input column:

```python
data = dc.read_csv(
    "s3://bucket/no-header.csv",
    header=False,
    output=["a", "b", "c"],
).select("c", "a")
```

If an input file contains a reserved top-level `sys` column, wrap the table under a model with `column="data"` or rename columns on read. If CSV, Parquet, or Lance columns differ only by ASCII case (such as `id` and `ID`), the reader keeps `id` and names the other one `c0_id`; pass positional `output=` for other names. For JSON keys like that, select the needed ones with `jmespath=` or a Pydantic `spec=` model.

#### Parquet and Lance written by DataChain

A Parquet or Lance file written by `to_parquet()` or `to_lance()` keeps its DataChain schema, so it reads back with the same signals and models. Values are read as stored: model validators, such as `File`'s, don't run on them. Use `.select()` to read only the signals you need:

```python
class Point(dc.DataModel):
    x: int
    y: int


dc.read_values(a=[1], p=[Point(x=2, y=3)]).to_parquet("points.parquet")

dc.read_parquet("points.parquet").select("p", "a")  # signals p and a
dc.read_parquet("points.parquet").select("p.x")  # p as a model with only x
```

As with ordinary Parquet and CSV files above, `output=` gives fields by position: one field for each top-level signal. A model field may declare only some of the stored fields:

```python
class PointX(dc.DataModel):
    x: int


dc.read_parquet("points.parquet", output={"n": int, "q": PointX})
# n = 1, q = PointX(x=2)
```

Each field must have the shape of the signal it reads: a model for a model, optional where the signal can be None, and a union of the same types for a union. A mismatch raises an error before anything is read.

A file written by a newer DataChain, in a format this version doesn't read, raises an error that asks to upgrade `datachain` instead of reading wrong values.

With `output=`, one read can't mix these files with ordinary Parquet files. With `source=True`, the default, the reader adds its own `source`, which replaces a `source` stored by an earlier read (or is named `c0_source` if a non-`ArrowRow` signal named `source` already exists).

!!! note "Internal warehouse Parquet files"
    Only files exported via `to_parquet()` (or `save(..., to=...)`) carry this embedded DataChain schema metadata. Internal warehouse files under `.datachain/datasets/*.parquet` store flat DuckDB columns whose schema lives in `.datachain/db` — read them via `dc.read_dataset()`, or export with `to_parquet()` for portable Parquet files.

#### Lance tables

`dc.read_lance()` reads either versioned Lance tables (directories with `_versions/`) or standalone `.lance` v2 files. It requires `pip install 'datachain[lance]'`.

```python
table = dc.read_lance("s3://bucket/events.lance", version=2)
tagged = dc.read_lance("s3://bucket/events.lance", version="v1_release")
```

- Pass one path per table; a glob reads every file it matches as a standalone `.lance` file, so use `*.lance`. A single `read_lance()` call cannot mix tables and standalone files — read each and `union()` them.
- Lance tables are read via range reads and are never cached. Standalone `.lance` files on S3, GCS, and Azure use range reads, or are cached with `settings(cache=True)`.
- For table rows, `source.index` is Lance's row id and `source.file` is the fragment file under `data/`.
- `client_config` takes fsspec option names; `storage_options` takes Lance option names and overrides translated keys.

## WebDataset

`dc.read_webdataset()` reads WebDataset tar shards without extracting them, a row per sample: the image member is `wds.file`, and the other members (`.txt`, `.json`, `.cls`, ...) become columns, parsed once while the shards are indexed. A `spec=` model, such as `WDSLaion` for LAION-style shards, gives the JSON member typed fields.

**Questions about captions and metadata run as SQL, without reading the images.**

```python
import datachain as dc
from datachain.lib.webdataset_laion import WDSLaion

shards = "gs://datachain-demo/datacomp-small/shards/000000[0-5]*.tar"
samples = dc.read_webdataset(shards, spec=WDSLaion, anon=True)
```

```python
# captions of 3+ words, images of at least 200 px with aspect ratio under 3
w, h = "wds.json.original_width", "wds.json.original_height"
words = dc.func.array.length(dc.func.string.split("wds.txt", " "))
short_side, long_side = dc.func.least(w, h), dc.func.greatest(w, h)
good = samples.filter((words > 2) & (short_side > 200) & (long_side < 3 * short_side))
```

```python
# join a Parquet table of CLIP scores and keep the best-matching captions
metadata = "gs://datachain-demo/datacomp-small/metadata/0020f*.parquet"
scores = dc.read_parquet(metadata, anon=True)
matched = good.merge(scores, on="wds.json.uid", right_on="uid")
best = matched.filter(dc.C("clip_l14_similarity_score") > 0.3)
```

**Questions about the pixels run your Python code on the images.** Images are read from their shards directly, without extracting them. Samples are processed in parallel, and the results become columns you can filter with SQL again:

```python
def contrast(file: dc.File) -> int:
    low, high = file.as_image_file().read().convert("L").getextrema()
    return high - low
```

```python
scored = best.settings(parallel=8).map(contrast=contrast, params=["wds.file"])
flat = scored.filter(dc.C("contrast") < 40)  # nearly blank images
```

## Archives (ZIP and TAR)

DataChain reads members inside ZIP and uncompressed TAR archives as virtual `File` objects without extracting archives to disk.

### Partial ZIP Reading (`ZipVFile`)

`process_zip` reads only the ZIP footer and central directory via byte-range requests and yields virtual `File` rows backed by [`ZipVFile`](../references/data-types/zipvfile.md). Individual members are fetched on demand using byte ranges, without downloading the entire archive:

```python
import datachain as dc
from datachain.lib.zip import process_zip

entries = (
    dc.read_storage("s3://bucket/archives/*.zip")
    .settings(prefetch=0)  # do not prefetch whole archives before indexing
    .gen(file=process_zip)
)

# Filter indexed members in SQL before reading any member bytes
jpegs = entries.filter(dc.func.path.file_ext("file.path") == "jpg")
```

Pair `process_zip` with `.settings(prefetch=0)` so the input `.zip` archives are not downloaded ahead of time. Directories, symlinks, unsafe paths, encrypted entries, and unsupported compression methods are skipped automatically. If an HTTP server does not support byte ranges, reading falls back to downloading the archive (enable `.settings(cache=True)` to avoid re-downloading it per member).

### Uncompressed TAR Archives (`TarVFile`)

For uncompressed `.tar` archives, `process_tar` similarly indexes archive members into virtual `File` rows backed by [`TarVFile`](../references/data-types/tarvfile.md):

```python
import datachain as dc
from datachain.lib.tar import process_tar

entries = dc.read_storage("s3://bucket/archives/*.tar").gen(file=process_tar)
```

## MCAP Robotics Logs

`dc.read_mcap()` reads [MCAP](https://mcap.dev) logs (ROS 2, Foxglove). It reads only the summary section at the end of each file (about 1 MB), so a row per log, an [`McapFile`](../references/data-types/mcapfile.md) with its topics, message counts and duration, is ready in seconds even for terabytes of logs.

**Questions about the summary run as SQL and never touch the files.** For example, find logs where joint states were dropped, or count hours of data per robot:

```python
import datachain as dc

# joint states are logged at 15 Hz; find logs that recorded less
joints = dc.read_mcap("s3://bucket/logs/", topics="/joint_states")
hz = dc.C("summary.messages") / dc.C("summary.duration")
dropped = (
    joints.filter(dc.C("summary.duration") > 0).mutate(hz=hz).filter(dc.C("hz") < 14)
)
```

```python
# hours of data and number of logs per robot folder
inventory = (
    dc.read_mcap("s3://bucket/logs/")
    .mutate(robot=dc.func.path.parent("mcap.path"))
    .group_by(
        logs=dc.func.count(),
        hours=dc.func.sum("summary.duration") / 3600,
        partition_by="robot",
    )
)
```

**Questions about message content run your Python code on the messages.** With `duration=`, `read_mcap` gives a row per time window, an [`McapSlice`](../references/data-types/mcapfile.md). `messages()` reads only the chunks of that window and topic without eager decoding (`decoder_factories=()`); call `to_joint_state()`, `to_imu()`, `to_image()`, `to_diagnostics()`, or `decode_ros2()` on demand (standard sensor types need no extra packages; other ROS 2 types decode with `decoder_factories=None` when `mcap-ros2-support` is installed). Pass `decoder_factories` for other encodings (e.g. `DecoderFactory` from `mcap_protobuf.decoder`, package `mcap-protobuf-support`). The windows are processed in parallel, and the results become columns you can filter with `.filter()` again:

```python
def max_joint_speed(mcap: dc.McapSlice) -> float:
    states = (m.to_joint_state() for m in mcap.messages("/joint_states"))
    return max((abs(v) for s in states for v in s.velocity), default=0.0)
```

```python
windows = dc.read_mcap("s3://bucket/logs/", topics="/joint_states", duration=10)
speeds = windows.settings(parallel=8).map(speed=max_joint_speed)
fast = speeds.filter(dc.C("speed") > 2.0)
```

Times are nanoseconds.

Messages and typed sensor readings save like any other signal: emit `dc.McapMessage` rows or typed models from `datachain.lib.mcap_ros2` via `to_joint_state()`, `to_imu()`, `to_image()`, and `to_diagnostics()`. `RosImage` stores lightweight image metadata and a pointer back to the source `McapFile` in the dataset (never raw pixel blobs), so `frame.to_rgb()` works both in memory and lazily after chained `.map()` operations or `.save()` / `dc.read_dataset()`:

```python
from datachain.lib.mcap_ros2 import RosImage


def camera_frames(mcap: dc.McapFile):
    for msg in mcap.messages("/camera/image_raw"):
        yield msg.to_image()


frames = dc.read_mcap("s3://bucket/logs/").gen(
    frame=camera_frames, output={"frame": RosImage}
)
# Lazily decodes pixels from the source MCAP on demand (pixels are not stored in the dataset):
means = frames.map(
    mean_rgb=lambda frame: float(frame.to_rgb().mean()),
    output={"mean_rgb": float},
)
```

By default (`missing="raise"`), `read_mcap()` raises `FileError` on recordings without a complete summary (e.g. crashed before finalizing or written without statistics). Pass `allow_full_scan=True` to `dc.read_mcap()` — and to `mcap.messages(allow_full_scan=True)` or `mcap.metadata(allow_full_scan=True)` — to scan those files from the start (slower, since the whole file is read), `missing="skip"` to drop them with a warning, or `missing="keep"` (when `duration` is not set) to keep them in the chain with `summary=None`.

Windows seek only in files with chunk indexes (the MCAP writers' default); for files without them, process each file in one pass with `mcap.messages(topics)` (or `mcap.messages(topics, allow_full_scan=True)` on unfinalized logs) on the rows of `dc.read_mcap(path)`.

**Custom episodes or intervals** compose cleanly from `mcap.metadata()` or a joined sidecar table using `dc.McapSlice` and `.windows(duration)`:

```python
def episode_windows(mcap: dc.McapFile):
    for rec in mcap.metadata("episode"):
        # `end` is exclusive; use int(end_ns) + 1 if your metadata end_ns is inclusive
        ep = dc.McapSlice(
            mcap=mcap,
            start=int(rec.metadata["start_ns"]),
            end=int(rec.metadata["end_ns"]),
            topics=["/joint_states"],
        )
        for win in ep.windows(10):
            yield rec.metadata.get("task"), win


windows = (
    dc.read_mcap("s3://bucket/logs/")
    .settings(prefetch=0)
    .gen(
        episode_windows,
        params=["mcap"],
        output={"task": str | None, "mcap": dc.McapSlice},
    )
)
```

## LeRobot Datasets

`dc.read_lerobot()` reads [LeRobot](https://github.com/huggingface/lerobot) v2.0+ datasets as one row per episode: episode metadata (`episode_index`, `length`, `task`, ...), campaign metadata (`source`: [`LeRobotSource`](../references/data-types/lerobot.md)), lazy per-frame data (`frames`: [`LeRobotFrames`](../references/data-types/lerobot.md)), a `VideoFragment` per camera under `videos`, and any missing-file diagnostics in `issues`. Only dataset and episode metadata are read upfront; frame data and videos load lazily on access (`.filter()` and `.select()` push down when reading Parquet episode shards). Names are normalized like `read_parquet` columns (e.g. `observation.image` → `videos.observation_image`).

**Filter episodes and combine campaigns without touching videos or frame data:**

```python
import datachain as dc

episodes = dc.read_lerobot(
    ["s3://bucket/campaign_a/", "s3://bucket/campaign_b/"],
    missing="keep",
    anon=True,
)
long_ones = episodes.filter(dc.C("length") > 20 * dc.C("source.fps")).count()
healthy = episodes.filter(dc.func.array.length("issues") == 0)
```

**Read only the frames you need per episode with `frames.to_pandas()` or `frames.to_arrow()`** (reading only intersecting row groups when uncached):

```python
def max_reward(frames: dc.LeRobotFrames | None) -> float | None:
    if frames is None:
        return None
    return float(frames.to_pandas(columns=["next.reward"])["next.reward"].max())


good = (
    episodes.settings(parallel=8)
    .map(reward=max_reward, params=["frames"])
    .filter((dc.C("reward") > 0.9) & (dc.C("length") < 150))
)
```

**Process episode video in parallel.** Each `VideoFragment` seeks to its episode's span in the shared mp4 (with `settings(cache=True)`, each mp4 downloads once and is reused across episodes). Use `video_frames_at` to sample by presentation timestamp rather than `round(t * fps)`:

```python
import numpy as np
from datachain.lib.video import video_frames_at


def motion(cam: dc.VideoFragment | None) -> float:
    if cam is None or cam.end <= cam.start:
        return 0.0
    stamps = np.linspace(cam.start, cam.end, 8, endpoint=False).tolist()
    frames = [img.astype("float32") for _, img in video_frames_at(cam.video, stamps)]
    diffs = [abs(a - b).mean() for a, b in zip(frames, frames[1:])]
    return float(sum(diffs) / len(diffs)) if diffs else 0.0


stuck = (
    good.settings(parallel=8)
    .map(motion=motion, params=["videos.observation_image"])
    .filter(dc.C("motion") < 1.0)
)
```

By default (`missing="raise"`), missing data or video files raise `FileNotFoundError` (or `ValueError` for corrupt bounds); pass `missing="keep"` to keep the row with `None` in the missing field and details in `issues`, or `missing="skip"` to drop it with a warning. Per-episode `stats/` columns are skipped—access stored statistics via `source.stats_file` or `source.episodes_stats_file` (v2.1) or `dc.read_parquet("<root>/meta/episodes/")` (v3).

**Train in PyTorch with `.to_pytorch_lerobot()`** (requires `datachain[torch]`, plus `datachain[video]` for video cameras):

```python
from torch.utils.data import DataLoader

ds = (
    healthy.order_by("uid")
    .settings(cache=True)
    .to_pytorch_lerobot(
        delta_timestamps={"action": [0.0, 0.1]},  # 10 FPS
        compute_stats=True,
    )
)
loader = DataLoader(ds, batch_size=32, shuffle=True, num_workers=4)
```

By default (`compute_stats=False`), `ds.meta.stats` reuses existing stats only when valid for the selection (otherwise `{}`); pass `compute_stats=True` to compute numeric stats lazily on first access.

## HDF5 Files (`dc.read_hdf5`)

`dc.read_hdf5()` indexes HDF5 files (`*.h5`, `*.hdf5`) into a `DataChain` with one row per HDF5 group in an `hdf5` ([`Hdf5Group`](../references/data-types/hdf5.md)) column. Requires `pip install 'datachain[hdf5]'`.

HDF5 is a hierarchical container (like a filesystem inside a single file): **groups** act like folders, and **datasets** inside them hold the actual n-dimensional arrays. `read_hdf5()` only indexes group and dataset metadata (`shape`, `dtype`, `attrs`) upfront — **the array bytes stay inside the `.h5` file** and are not loaded until you explicitly read a slice.

```python
import datachain as dc

groups = dc.read_hdf5("s3://bucket/experiments/", group="/runs")
groups.show(2)
```

```text
    hdf5.file.path          hdf5.group_path  hdf5.num_steps  hdf5.datasets                                         hdf5.attrs
0   experiments/exp_01.h5   /runs/run_0      1200            [{name: "measurements", shape: [1200, 14], ...}, ...]  {"sensor": "imu"}
1   experiments/exp_01.h5   /runs/run_1      850             [{name: "measurements", shape: [850, 14], ...}, ...]   {"sensor": "imu"}
```

Layout profiles are auto-detected per file (`profile="auto"`): `generic` (root `/` or subgroups of `group=`), plus built-in robotics layouts `aloha` (root `/`), `robomimic`, and `isaac_lab` (subgroups under `/data/<demo>`).

**Filter on metadata first, then read array slices lazily with `Hdf5Group.read_dataset()`.** Each call opens the `.h5` file read-only, reads only the requested slice along axis 0, and closes it — no `h5py.File` handle is kept on models or inherited across forked worker processes:

```python
def mean_signal_norm(group: dc.Hdf5Group) -> float:
    values = group.read_dataset("measurements", start=0, stop=64)
    return float((values**2).sum(axis=-1).mean() ** 0.5)


valid = groups.filter(
    dc.C("hdf5.num_steps") >= 100, dc.func.array.length("hdf5.issues") == 0
)
scored = valid.settings(parallel=8).map(norm=mean_signal_norm, params=["hdf5"])
```

- **Error handling:** By default (`missing="raise"`), corrupt files or missing groups raise `FileError`. Pass `missing="keep"` to retain rows with details in `hdf5.issues`, or `missing="skip"` to drop them with a warning.
- **External links:** HDF5 `ExternalLink` targets and virtual datasets referencing external files (including nested or same-file virtual datasets targeting external links) cannot be resolved when streaming from remote storage or reading a relocated cache copy; accessing them with `read_dataset()` raises `FileError`. Dataset-level external links are recorded in `hdf5.issues`, while externally linked subgroups follow the `missing` policy (`"raise"`, `"keep"`, or `"skip"`).

## RLDS / TFRecord Episodes

`dc.read_rlds()` reads RLDS / Open X-Embodiment (DROID, OXE, Bridge, TFDS) TFRecord shards as one [`RldsEpisode`](../references/data-types/rlds.md) row per episode using a pure-Python TFRecord reader (no TensorFlow required) with CRC32C verification (install `google-crc32c` for native speed). It handles uncompressed and gzip-compressed shards (`compression="auto"|"none"|"gzip"`), indexing episode metadata (`num_steps`, `language_instruction`, `has_terminal`, `step_keys`, `metadata`, `issues`) in a single pass.

**Filter episodes on metadata without decoding step payloads:**

```python
import datachain as dc

episodes = dc.read_rlds("s3://bucket/droid_100/", anon=True)
pick_eps = episodes.filter(
    (dc.C("episode.num_steps") > 50)
    & (dc.func.array.length("episode.issues") == 0)
    & dc.C("episode.language_instruction").glob("*pick*")
)
```

**Read only the step features you need lazily with `ep.read_steps(...)`.** Uncompressed shards seek directly to each episode and decode only the requested columns:

```python
def mean_reward(episode: dc.RldsEpisode) -> float:
    steps = episode.read_steps(columns=["reward", "is_reward_valid"])
    vals = [
        s["reward"] for s in steps if s["is_reward_valid"] and s["reward"] is not None
    ]
    return float(sum(vals) / len(vals)) if vals else 0.0


scored = pick_eps.settings(parallel=8).map(mean_reward=mean_reward, params=["episode"])
```

By default (`missing="raise"`), corrupt or truncated TFRecords raise `FileError`; pass `missing="keep"` to keep a row with diagnostics in `issues` (`num_steps=0`), or `missing="skip"` to drop corrupt records with a warning.

## SQL Databases

`read_database()` connects to any SQLAlchemy-compatible database:

```python
import datachain as dc

# Basic query
records = dc.read_database("SELECT * FROM experiments", "sqlite:///local.db")

# Parameterized query -- prevents SQL injection
chain = dc.read_database(
    "SELECT * FROM products WHERE category = :cat",
    "postgresql://host/db",
    params={"cat": "electronics"},
)

# Full enrichment pattern: query -> enrich with LLM -> save as dataset
(
    dc.read_database("SELECT id, name, raw_text FROM articles", "postgresql://host/db")
    .settings(parallel=8)
    .map(summary=generate_summary)
    .save("article_summaries")
)
```

Supported databases include PostgreSQL, MySQL, SQLite, DuckDB, Snowflake, and anything else SQLAlchemy supports. Schema inference is automatic.

For connection URLs with a `SELECT` query, `read_database()` reads lazily on execution (sampling up to `infer_schema_length` rows upfront to infer the schema). Downstream `.select()` column projections and simple `.filter()` predicates push down into the database query. Call `.persist()` if you plan to reuse the result across multiple queries and want to hit the database only once.

## In-Memory Sources

For data already in Python:

```python
import pandas as pd
import datachain as dc

# From pandas
df = pd.DataFrame({"path": paths, "label": labels})
chain = dc.read_pandas(df)

# From HuggingFace Hub
chain = dc.read_hf("beans", split="train")
chain = dc.read_hf("beans", split="train", streaming=True, limit=100)

# HuggingFace datasets as storage URIs
chain = dc.read_storage("hf://datasets/mozilla-foundation/common_voice_17_0/audio/en")

# From Python values
chain = dc.read_values(scores=[1.2, 3.4, 2.5])

# From explicit records with schema
records = [{"name": "Alice", "age": 30}, {"name": "Bob", "age": 25}]
chain = dc.read_records(records, schema={"name": str, "age": int})
```

`read_pandas()` and `read_values()` ingest scalar, `bytes`, and flat `list[scalar]` columns directly via Apache Arrow without launching a UDF worker, falling back to Python for unsupported shapes (such as `DataModel` or nested lists).

## Merging External Metadata

The most common real-world pattern: files live in storage, metadata lives in a sidecar format. Read both sources as chains and merge on a shared key.

### JSON Sidecars

Each image has a matching `.json` file with annotations:

```python
import datachain as dc

images = dc.read_storage("gs://bucket/dogs-and-cats/*jpg", anon=True)
meta = dc.read_json("gs://bucket/dogs-and-cats/*json", column="meta", anon=True)

# Derive join key in SQL ("cat.1009.jpg" -> "1009") without downloading files
images_id = images.mutate(id=dc.func.path.file_ext(dc.func.path.file_stem("file.path")))
annotated = images_id.merge(meta, on="id", right_on="meta.id")
```

### COCO Annotations

One JSON file contains multiple arrays, merged by ID:

```python
import datachain as dc

images = dc.read_storage("gs://bucket/coco2017/images/val/")
meta = dc.read_json(
    "gs://bucket/coco2017/annotations/captions_val2017.json", jmespath="images"
)
captions = dc.read_json(
    "gs://bucket/coco2017/annotations/captions_val2017.json", jmespath="annotations"
)

images_meta = images.merge(meta, on="file.path", right_on="images.file_name")
captioned = images_meta.merge(captions, on="images.id", right_on="annotations.image_id")
```

### CSV Labels

```python
import datachain as dc

files = dc.read_storage("gs://bucket/data/")
labels = dc.read_csv("gs://bucket/labels.csv")
labeled = files.merge(labels, on="file.path", right_on="path")
```

## Storage Providers

| Provider | URI Format |
|---|---|
| AWS S3 | `s3://bucket-name/path/` |
| Google Cloud Storage | `gs://bucket-name/path/` |
| Azure Blob Storage | `az://container-name/path/` |
| HuggingFace Hub | `hf://datasets/<org>/<name>/path/` |
| Local Filesystem | `./path/to/data` or `file://path` |

Each provider uses standard credential locations by default. For non-default configurations, use `client_config`:

```python
import datachain as dc

# S3-compatible (MinIO, Ceph, Cloudflare R2, etc.)
chain = dc.read_storage(
    "s3://my-bucket/data/",
    client_config={
        "endpoint_url": "https://minio.example.com",
        "key": "access-key",
        "secret": "secret-key",
    },
)
```

Cross-provider workflows work transparently:

```python
import datachain as dc

(
    dc.read_storage("s3://source-bucket/raw/", type="image")
    .settings(parallel=8)
    .map(embedding=compute_embedding)
    .save("processed_images")
)

dc.read_dataset("processed_images").to_storage("gs://dest-bucket/output/")
```
