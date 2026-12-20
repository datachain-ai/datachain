# Robotics Workflows (LeRobot, MCAP, HDF5 & RLDS)

## LeRobot datasets

`dc.read_lerobot(path, *, missing="raise", **kwargs)` reads one or more LeRobot v2.0, v2.1, or v3 dataset roots as one row per episode in one schema. Only `meta/info.json`, the task metadata, and the episode index (v2.0/v2.1 `meta/episodes.jsonl`; v3 `meta/episodes/*.parquet` footers) are read upfront; v3 episode shards read lazily so `.filter()` and `.select()` push down, and videos and parquet frames open lazily on access. v2.1 `meta/episodes_stats.jsonl` is picked up as `source.episodes_stats_file`.

- **Columns:** `uid` (`<uri>:<episode_index>` or `<uri>:row:<idx>`), `source` (`dc.LeRobotSource`: `uri`, `fps`, `robot_type`, `stats_file`, ...), `task`, `frames` (`dc.LeRobotFrames` with `.to_pandas(columns=...)` / `.to_arrow(columns=...)`), `videos.<cam>` (`dc.VideoFragment | None`, dots normalized to `_`), `issues` (`list[str]`), plus episode metadata columns (stats excluded; for v3, `dc.read_parquet(f"{root}/meta/episodes/")` has every episode and its stats).
- **`missing=`:** `"raise"` (default — fails on missing data/video), `"keep"` (`None` + diagnostics in `issues`), `"skip"` (drops incomplete rows with a warning).
- **No `delta=True` in `read_lerobot()`** (explicit `delta=False` is allowed): `.save("episodes")` first, then `dc.read_dataset("episodes", delta=True, delta_on="uid")`.

Episode QA: `dc.checks.robotics()` returns a `RoboticsCheck` per episode (`status`, `rules`, `windows: list[dc.TimeWindow]`, `abstained`). Video checks (`frozen_camera`, `black_camera`, `blur_camera`) decode `num_frames=16` PTS-accurate samples per camera; kinematic checks (`idle_head`, `idle_tail`, `gripper_noop`, `timestamp_drift`, `joint_spikes`, `action_chunk_boundary`) run on the frames table. A missing stream or column records the reason in `abstained`. Status is `error` unless another check found a failure, in which case it is `fail`. Pass `uid_col`/`source_col` so evidence carries the episode UID and source URI.

```python
import datachain as dc

root = "s3://bucket/dataset"

qa = (
    dc.read_lerobot(root, missing="keep")
    .settings(parallel=4, prefetch=0)
    .map(qa=dc.checks.robotics(uid_col="uid", source_col="source"))
    .save("episode_qa")
)
flagged = qa.filter(dc.C("qa.status") == "fail").to_values("qa")
windows = [w for check in flagged for w in check.windows]
dc.contact_sheet_html(windows, output_path="review.html")  # keyframes= for thumbnails
incomplete = qa.filter(dc.func.array.length("qa.abstained") > 0)  # coverage gaps
clean = qa.filter(dc.C("qa.status") == "pass")
```

Pick checks with `checks=[...]`; use `videos_col=None` for state/action-only episodes. For a custom frame metric, sample by presentation time with `from datachain.lib.video import video_frames_at` — `video_frames_at(cam.video, [cam.start + t for t in offsets])` returns `(timestamp, ndarray)` pairs; never index frames as `round(t * fps)`.

### PyTorch training (`DataChain.to_pytorch_lerobot`)

Campaigns must share compatible `fps` and feature dtype/shape/names. Normalization stats (`ds.meta.stats`) never silently reuse a stale pre-filter `meta/stats.json`: by default the retained episodes' usable per-episode summaries are merged (campaign-wide summaries only when full, nonduplicated coverage is verified), else `ds.meta.stats == {}`. `compute_stats=True` computes exact `{min, max, mean, std, count}` from the retained frames for numeric features (image/video pixels excluded). `delta_timestamps` offsets must align to the dataset's FPS grid (e.g., `[-1 / fps, 0.0]`). Pass `.settings(cache=True)` for shuffled `DataLoader` reads. Continuing from the QA recipe above, train on `qa.status == "pass"` episodes (abstentions and missing streams never pass):

```python
import datachain as dc
from torch.utils.data import DataLoader

episodes = dc.read_dataset("episode_qa").filter(dc.C("qa.status") == "pass")
(fps,) = next(episodes.limit(1).to_iter("source.fps"))
ds = (
    episodes.order_by("uid")
    .settings(cache=True)
    .to_pytorch_lerobot(
        delta_timestamps={"observation.state": [-1 / fps, 0.0]}, compute_stats=True
    )
)
loader = DataLoader(ds, batch_size=32, shuffle=True)
```

Splits: `from datachain.toolkit import train_test_split`; `train, val = train_test_split(clean, [0.8, 0.2], seed=42)` — with several roots, add `by="source.uri"` to hold out whole campaigns (one root puts every episode in one split), or `strata="task"` for stratified episode splits.

*Policy evals:* pass a single camera `dc.VideoFragment` column (e.g., `"videos.observation_images_wrist"`) directly to `dc.evals.judge(..., frames=12)`; for multi-camera prompts use `dc.llm.complete` with `{label: col}`. Compare independent campaigns **without** `on=` — never pair different campaigns by local `episode_index`.

## MCAP robot logs

`dc.read_mcap(path, topics=None, duration=None, *, allow_full_scan=False, missing="raise", **kwargs)` indexes `*.mcap` files from footer summaries without scanning messages when Range requests are supported.

- **Modes & optional `summary`:** without `duration`, emits `mcap` (`dc.McapFile`) + `summary` (`McapSummary`, or `McapSummary | None` under `missing="keep"` — filter on leaf fields like `dc.C("summary.messages") > 0`, never `dc.C("summary").isnot(None)`). With `duration`, emits `mcap` (`dc.McapSlice`) and disallows `missing="keep"`.
- **Unfinalized & unindexed files:** `missing="raise"` (default) fails on missing summaries, `"skip"` drops with a warning, and `allow_full_scan=True` scans data sections (also pass `allow_full_scan=True` to `mcap.messages()` / `mcap.metadata()`). Avoid `duration=` on unindexed/`allow_full_scan=True` files — it causes `O(W * S)` full rescans; iterate `mcap.messages(topics, allow_full_scan=True)` once per file instead.
- **ROS 2 decoding (no ROS install):** `messages()` decodes ROS 2 CDR with a bundled pure-Python decoder; `msg.to_joint_state()` / `to_imu()` / `to_image()` / `to_diagnostics()` return typed, saveable `dc.RosJointState` / `dc.RosImu` / `dc.RosImage` / `dc.RosDiagnosticArray`.
- **Evidence handoff:** `dc.TimeWindow.from_mcap_slice(part, reason=...)` builds a `TimeWindow` (`clock="log_ns"` default; pass `clock="episode"` for boot-relative logs). `window.foxglove_url(file_url="https://...")` needs an `http(s)://` URL (pass `file_url=` for local or `s3://` sources). `dc.contact_sheet_html(windows, "review.html")` renders a dependency-free review page; `dc.to_rerun(windows, "review.rrd")` needs `rerun-sdk`.
- **Delta:** `delta=True` tracks `topics`, `duration`, `allow_full_scan`, and `missing` (changing any triggers a full recompute).

```python
import datachain as dc

logs = dc.read_mcap("s3://bucket/logs/", topics="/joint_states")
logs.filter(dc.C("summary.messages") > 0).save("joint_logs")


def message_count(mcap: dc.McapSlice) -> int:
    return sum(1 for _ in mcap.messages())


windows = dc.read_mcap("s3://bucket/logs/", topics="/joint_states", duration=10)
windows.settings(parallel=True).map(n=message_count).save("joint_windows")
```

Custom episode slicing from native MCAP metadata records (use `.gen()` with `-> Iterator[dc.McapSlice]` to avoid duplicating `McapFile` + `summary.topics` on every window):

```python
from collections.abc import Iterator
import datachain as dc


def slice_episodes(mcap: dc.McapFile) -> Iterator[dc.McapSlice]:
    for rec in mcap.metadata("episode"):
        ep = dc.McapSlice(
            mcap=mcap,
            start=int(rec.metadata["start_ns"]),
            end=int(rec.metadata["end_ns"]),
            topics=["/joint_states"],
        )
        yield from ep.windows(10.0)


windows = (
    dc.read_mcap("s3://bucket/logs/")
    .settings(prefetch=0)
    .gen(mcap=slice_episodes)
    .save("mcap_episode_windows")
)
```

## HDF5 episodes

`dc.read_hdf5(path, profile="auto", episode_group=None, column="episode", missing="raise")` (`pip install 'datachain[hdf5]'`) emits one `Hdf5Episode` row per episode for ALOHA (one file per episode), robomimic and Isaac Lab (`/data/<demo>` groups), or generic containers (`episode_group=`). Only metadata is indexed; `episode.read_dataset("actions", start=0, stop=10)` (robomimic/Isaac Lab key; ALOHA uses `"action"`) opens the file read-only per call, so it is fork-safe under `parallel`.

## RLDS / TFRecord episodes

`dc.read_rlds(path, column="episode", *, compression="auto", missing="raise")` reads RLDS TFRecord shards (DROID, OXE, Bridge, TFDS) in pure Python with no TensorFlow, one `RldsEpisode` row per episode. Indexing scans each TFRecord payload once to record episode offsets; `episode.read_steps(columns=None)` decodes the requested step columns on demand and seeks to the episode by byte offset (gzip shards decompress from the start).
