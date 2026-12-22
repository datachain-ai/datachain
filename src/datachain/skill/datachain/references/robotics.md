# Robotics Workflows (LeRobot, MCAP, HDF5 & RLDS)

## LeRobot datasets

`dc.read_lerobot(path, *, missing="raise", **kwargs)` reads one or more LeRobot v2.0+ dataset roots as one row per episode in one schema. Only dataset metadata and the episode index are read upfront; v3 episode shards push down `.filter()` / `.select()`, and videos and parquet frames open lazily on access. Per-episode stats metadata (when present) is exposed as `source.episodes_stats_file`.

- **Columns:** `uid` (`<uri>:<episode_index>` or `<uri>:row:<idx>`), `source` (`dc.LeRobotSource`: `uri`, `fps`, `robot_type`, `stats_file`, ...), `task`, `frames` (`dc.LeRobotFrames` with `.to_pandas(columns=...)` / `.to_arrow(columns=...)`), `videos.<cam>` (`dc.VideoFragment | None`, dots normalized to `_`), `issues` (`list[str]`), plus episode metadata columns (stats excluded; for v3, `dc.read_parquet(f"{root}/meta/episodes/")` has every episode and its stats).
- **`missing=`:** `"raise"` (default — fails on missing data/video), `"keep"` (`None` + diagnostics in `issues`), `"skip"` (drops incomplete rows with a warning).
- **No `delta=True` in `read_lerobot()`** (explicit `delta=False` is allowed): `.save("episodes")` first, then `dc.read_dataset("episodes", delta=True, delta_on="uid")`.

**Episode QA (`dc.checks.robotics`):**

- **API:** `dc.checks.robotics()` returns a `RoboticsCheck` per episode (`status`, `rules`, `windows: list[dc.TimeWindow]`, `abstained`); call `dc.checks.check_episode(frames, videos, ...)` directly for single-episode or custom checks. `uid` is auto-bound from the schema when present (pass `uid_col=` to override, or `False` to disable), and each `TimeWindow.file` pointer is populated from the originating video or frames file.
- **Checks:** video checks (`frozen_camera`, `black_camera`, `blur_camera`) use adaptive PTS-sampled frames per camera by default (`num_frames=None`: at least 16 frames scaled to cover check thresholds, or pass explicit `num_frames=`; reported intervals are sampled evidence); kinematic checks (`idle_head`, `idle_tail`, `gripper_noop`, `timestamp_drift`, `joint_spikes`, `action_chunk_boundary`) run on `frames`.
- **Errors & coverage:** I/O or codec failures set `status="error"` (or `"fail"` if another check fired); inapplicable checks (missing optional column, short clip, or missing camera under `missing="keep"`) record the reason in `abstained` without setting `status="error"`. Filter with `status == "pass"` and `len(abstained) == 0` for strict full-coverage selection.

```python
import datachain as dc

root = "s3://bucket/dataset"

qa = (
    dc.read_lerobot(root, missing="keep")
    .settings(parallel=4, prefetch=0)
    .map(qa=dc.checks.robotics())
    .save("episode_qa")
)
windows = (
    qa.filter(dc.C("qa.status") == "fail")
    .unnest("qa.windows", output="w")
    .limit(50)
    .to_values("w")
)
# Export flagged intervals/logs to Rerun (pip install rerun-sdk):
# from datachain.lib.time_window import to_rerun; to_rerun(windows, "review.rrd")
incomplete = qa.filter(
    dc.func.or_(
        dc.C("qa.status") == "error",
        dc.func.array.length("qa.abstained") > 0,
    )
)
clean = qa.filter(
    dc.func.and_(
        dc.C("qa.status") == "pass",
        dc.func.array.length("qa.abstained") == 0,
    )
)
```

Pick checks with `checks=[...]`; use `videos_col=None` for state/action-only episodes. For a custom frame metric, sample by presentation time with `from datachain.lib.video import video_frames_at` — `video_frames_at(cam.video, [cam.start + t for t in offsets])` returns `(timestamp, ndarray)` pairs; never index frames as `round(t * fps)`.

### PyTorch training (`DataChain.to_pytorch_lerobot`)

- **Compatibility:** merged campaigns must share `fps` and feature dtype/shape/names; `delta_timestamps` offsets must align to the FPS grid (e.g., `[-1 / fps, 0.0]`). Pass `.settings(cache=True)` for shuffled `DataLoader` reads.
- **Normalization stats (`ds.meta.stats`):** never silently reuses a stale pre-filter `meta/stats.json`. By default, usable per-episode summaries are merged (campaign-wide summaries only when full, nonduplicated coverage is verified), else `ds.meta.stats == {}`.
- **`compute_stats=True`:** computes exact `{min, max, mean, std, count}` from retained frames for numeric features (image/video pixels excluded) — pass this for filtered LeRobot v3 datasets.

Continuing from the QA recipe above, train on strict `qa.status == "pass"` episodes with `len(qa.abstained) == 0`:

```python
import datachain as dc
from torch.utils.data import DataLoader

episodes = dc.read_dataset("episode_qa").filter(
    dc.func.and_(
        dc.C("qa.status") == "pass",
        dc.func.array.length("qa.abstained") == 0,
    )
)
first = next(episodes.limit(1).to_iter("source.fps"), None)
if first is None:
    raise RuntimeError("No passing episodes to train on")
(fps,) = first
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

### Export & quarantine (`DataChain.to_lerobot`)

`clean.to_lerobot(path, *, missing="raise", overwrite=False, chunks_size=1000, video_mode="auto", quarantine_chain=None, quarantine_path=None, quarantine_reason_col=None, source_revision=None)` writes selected episodes as a LeRobot v3 dataset with recomputed numeric stats and a manifest. Pass a disjoint `quarantine_chain` and `quarantine_reason_col` (e.g. `"qa"` or `"qa.rules"`) to emit a structured `quarantine.jsonl` audit log alongside the export:

```python
strict_pass = dc.func.and_(
    dc.C("qa.status") == "pass",
    dc.func.array.length("qa.abstained") == 0,
)
clean = qa.filter(strict_pass)
rejected = qa.filter(dc.func.not_(strict_pass))
clean.to_lerobot(
    "exported_lerobot",
    quarantine_chain=rejected,
    quarantine_reason_col="qa",
)
```

*Policy evals:* pass a single camera `dc.VideoFragment` column (e.g., `"videos.observation_images_wrist"`) directly to `dc.evals.judge(..., frames=12)`; for multi-camera prompts use `dc.llm.complete` with `{label: col}`. Compare independent campaigns **without** `on=` — never pair different campaigns by local `episode_index`.

## MCAP robot logs

`dc.read_mcap(path, topics=None, duration=None, *, allow_full_scan=False, missing="raise", **kwargs)` indexes `*.mcap` files from footer summaries without scanning messages when Range requests are supported.

- **Modes & optional `summary`:** without `duration`, emits `mcap` (`dc.McapFile`) + `summary` (`McapSummary`, or `McapSummary | None` under `missing="keep"` — filter on leaf fields like `dc.C("summary.messages") > 0`, never `dc.C("summary").isnot(None)`). With `duration`, emits `mcap` (`dc.McapSlice`) and disallows `missing="keep"`.
- **Unfinalized & unindexed files:** `missing="raise"` (default) fails on missing summaries, `"skip"` drops with a warning, and `allow_full_scan=True` scans data sections (also pass `allow_full_scan=True` to `mcap.messages()` / `mcap.metadata()`). Avoid `duration=` on unindexed/`allow_full_scan=True` files — it causes `O(W * S)` full rescans; iterate `mcap.messages(topics, allow_full_scan=True)` once per file instead.
- **ROS 2 decoding (no ROS install):** `messages()` returns raw `McapMessage` records by default (`decoder_factories=()`), and `msg.to_joint_state()` / `to_imu()` / `to_image()` / `to_diagnostics()` decode ROS 2 CDR on demand with a bundled pure-Python decoder into typed, saveable models from `datachain.lib.mcap_ros2` (`RosJointState`, `RosImu`, `RosImage`, `RosDiagnosticArray`; pass `decoder_factories=None` to `messages()` to also populate `msg.decoded` / `msg.decoded_json`).
- **Evidence handoff:** `dc.TimeWindow.from_mcap_slice(part, reason=...)` builds a `TimeWindow` with a persisted `File` pointer (`clock="log_ns"` default; pass `clock="episode"` for boot-relative logs). `window.foxglove_url()` presigns cloud sources (`s3://`, `gs://`, etc.) automatically — even after `.save()`; pass `file_url="https://..."` for local files or custom URLs. `from datachain.lib.time_window import to_rerun`: `to_rerun(windows, "review.rrd")` exports flagged windows to a Rerun `.rrd` recording (`rerun-sdk`).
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

## Timestamp alignment (`datachain.lib.asof`)

Align multi-rate sensor streams to a sorted target clock in the same clock domain (`from datachain.lib.asof import AsofAlignment, AsofDriftSummary, asof_align, asof_drift_summary, asof_gap_windows`):

- `aligned = asof_align(target_ts, source_ts, source_values=None, *, direction="backward", tolerance=None, fill_value=np.nan)` returns an `AsofAlignment` (`indices`, `matched_ts`, `dt`, `valid_mask`, `values`).
- `asof_drift_summary(aligned)` (or `aligned.summary()`) returns a saveable `AsofDriftSummary` (`DataModel`: `count`, `valid_count`, `missing_count`, `missing_fraction`, `max_abs_dt`, `p95_abs_dt`, `median_abs_dt`, `mean_dt`), so it can be returned from `.map()` and saved.
- `asof_gap_windows(target_ts, valid_mask, *, min_gap_duration=0.0, min_gap_samples=1, clock="episode", unit=None, streams="asof", reason="asof_alignment_gap", severity="warn", uid="", file=None)` (or `aligned.gap_windows(...)`) returns `list[dc.TimeWindow]`. Integer `log_ns` and `header_stamp` inputs default to `unit="ns"` and preserve exact nanosecond bounds (pass `unit="s"` or `"ns"` explicitly when needed; Foxglove wall-clock seeks require epoch-referenced `log_ns`).

## HDF5 groups & episodes

`dc.read_hdf5(path, *, profile="auto", group=None, column="hdf5", missing="raise")` (`pip install 'datachain[hdf5]'`) emits one `dc.Hdf5Group` row per group/episode (default column `hdf5`) for ALOHA (one file per episode), robomimic and Isaac Lab (`/data/<demo>` groups), or generic containers (`group=`). Only metadata is indexed; `hdf5.read_dataset("actions", start=0, stop=10)` (robomimic/Isaac Lab key; ALOHA uses `"action"`) opens the file read-only per call, so it is fork-safe under `parallel`. For state-only QA, pass a dict of named arrays (with `timestamp` in seconds) to `dc.checks.check_episode(cols, videos=None, checks=[...], uid=hdf5.uid, file=hdf5.file)`.

## RLDS / TFRecord episodes

`dc.read_rlds(path, column="episode", *, compression="auto", missing="raise")` reads RLDS TFRecord shards (DROID, OXE, Bridge, TFDS) in pure Python with no TensorFlow, one `dc.RldsEpisode` row per episode. Indexing scans each TFRecord payload once to record episode offsets and summary counts; `episode.read_steps(columns=None)` decodes the requested step columns on demand and seeks to the episode by byte offset (gzip shards decompress from the start). For state-only QA, transpose `episode.read_steps(...)` into a `{name: array}` dict with `timestamp` in seconds and call `dc.checks.check_episode(cols, videos=None, checks=[...], uid=episode.uid, file=episode.file)`.
