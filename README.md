# ![DataChain](https://raw.githubusercontent.com/datachain-ai/datachain/main/docs/assets/datachain.svg) Know which robot episodes belong in your next training run.

[![PyPI](https://img.shields.io/pypi/v/datachain.svg)](https://pypi.org/project/datachain/)
[![Python Version](https://img.shields.io/pypi/pyversions/datachain)](https://pypi.org/project/datachain/)
[![Tests](https://github.com/datachain-ai/datachain/actions/workflows/tests.yml/badge.svg)](https://github.com/datachain-ai/datachain/actions/workflows/tests.yml)

DataChain reads LeRobot (v2.0+), MCAP / ROS 2, HDF5 and RLDS recordings in place on S3, GCS, Azure or local storage.
`dc.checks.robotics` runs deterministic, PTS-sampled QA on LeRobot episodes, returning sampled `TimeWindow` evidence for inspection and Rerun (and Foxglove for MCAP logs); clean episodes become versioned splits loaded into PyTorch or exported to LeRobot v3 with normalization stats recomputed for what you kept.

## Quickstart — audit and split robot episodes

Install with `pip install 'datachain[video,torch]'`.

```python
import datachain as dc
from datachain.toolkit import train_test_split

# LeRobot v2.0+; missing="keep" sends missing files to QA instead of raising
episodes = dc.read_lerobot("s3://robolake/droid/droid_100/", anon=True, missing="keep")
qa = (
    episodes.settings(parallel=4, prefetch=0)
    .map(qa=dc.checks.robotics())
    .save("episode_qa")
)

windows = (
    qa.filter(dc.C("qa.status") == "fail")
    .unnest("qa.windows", output="w")
    .limit(50)
    .to_values("w")
)

clean = qa.filter(
    dc.func.and_(dc.C("qa.status") == "pass", dc.func.array.length("qa.abstained") == 0)
)
# episode-level split; for multi-campaign roots, by="source.uri" holds out campaigns
train, val = train_test_split(clean, [0.8, 0.2], seed=42)
train = train.save("train_episodes", to="manifests/train").order_by("uid")
dataset = train.settings(cache=True).to_pytorch_lerobot(compute_stats=True)
```

Each `TimeWindow` records the episode `uid`, `[start_s, end_s)` interval, affected `streams`, `reason`, and `measurements`; pass `windows` to `to_rerun(windows, "review.rrd")` from `datachain.lib.time_window` (`rerun-sdk`) to export flagged intervals, logs, and measurements (plus optional frames) to Rerun.

- **Evidence, not scores:** each episode gets a `RoboticsCheck` — frozen, black or blurred cameras, idle head/tail, gripper no-ops, timestamp drift, joint spikes and action-chunk boundaries — with up to 64 `TimeWindow` findings per episode (`qa.total_windows` records the uncapped count).
- **Nothing passes silently:** I/O and codec failures set `status="error"` (or `"fail"` if another rule fired); inapplicable checks (missing column, short clip, or missing camera under `missing="keep"`) record in `qa.abstained`. Requiring `status == "pass"` and `len(qa.abstained) == 0` enforces full coverage; audit gaps with `qa.filter(dc.func.or_(dc.C("qa.status") == "error", dc.func.array.length("qa.abstained") > 0))`.
- **Saved, versioned selections:** `episode_qa` stays queryable in the local Dataset DB; `train_episodes` is a named, versioned Parquet manifest under `manifests/train/`.
- **Stats for what you kept:** `compute_stats=True` computes `dataset.meta.stats` from the retained frames (numeric features; pixels excluded). Without it, the loader merges usable per-episode JSONL summaries (or a verified full-campaign summary) and returns `{}` rather than silently reusing a stale pre-filter `meta/stats.json` — pass `compute_stats=True` for filtered LeRobot v3 datasets.

## ROS 2 / MCAP — zero-ROS decoding and Foxglove handoff

```python
import datachain as dc


def velocity_spike(mcap: dc.McapSlice) -> dc.TimeWindow | None:
    if any(
        abs(v) > 3.0 for msg in mcap.messages() for v in msg.to_joint_state().velocity
    ):
        return dc.TimeWindow.from_mcap_slice(mcap, reason="velocity_spike")
    return None


spikes = (
    dc.read_mcap("s3://my-bucket/recordings/", topics="/joint_states", duration=10)
    .settings(parallel=True, prefetch=0)
    .map(window=velocity_spike)
    .filter(dc.C("window.reason") == "velocity_spike")
    .save("velocity_spikes")
)
for window in spikes.limit(3).to_values("window"):
    print(window.foxglove_url())
```

The bundled ROS 2 CDR decoder needs no ROS install: `to_joint_state()`, `to_imu()`, `to_image()`, `to_diagnostics()` (typed models in `datachain.lib.mcap_ros2`). `TimeWindow.from_mcap_slice()` persists the `File` pointer so `window.foxglove_url()` presigns cloud sources (such as `s3://` or `gs://`) automatically — even after `.save()`; pass `file_url="https://..."` for local files or custom URLs, and `clock="episode"` for boot-relative logs.

## Revise without redoing

```python
dc.read_lerobot("s3://my-bucket/droid/", update=True).save("droid_episodes")

(
    dc.read_dataset("droid_episodes", delta=True, delta_on="uid")
    .settings(parallel=4, prefetch=0)
    .map(qa=dc.checks.robotics())
    .save("droid_qa")
)

# new policy: also accept episodes whose only finding is idle_tail
idle_tail_only = dc.func.and_(
    dc.func.array.length("qa.rules") == 1,
    dc.func.array.contains("qa.rules", "idle_tail"),
)
dc.read_dataset("droid_qa").filter(
    dc.func.and_(
        dc.func.array.length("qa.abstained") == 0,
        dc.func.or_(dc.C("qa.status") == "pass", idle_tail_only),
    )
).save("droid_relaxed")
```

`update=True` re-lists the bucket so new uploads are seen. The first run is the baseline; after that,
`read_dataset(..., delta=True, delta_on="uid")` checks only new or changed episodes.
Changing the selection policy — tolerating a rule, excluding a campaign, or filtering per-camera windows via
`.unnest("qa.windows", output="w")` — is a SQL query over saved `droid_qa`, with no video re-decoding.
Changing detection thresholds, enabled checks, or check implementations is different: `delta=True` compares
source rows and does not invalidate previously saved QA results when check parameters change, so run a full
recomputation with `dc.read_dataset("droid_episodes", delta=False)` first, then resume `delta=True` for new
episodes.
The saved results, schema and producing code stay inspectable from a new shell or agent session:

```bash
datachain dataset describe droid_qa --json
datachain show droid_relaxed --limit 3
```

## Formats

| Format | Read with | Notes |
|---|---|---|
| **LeRobot (v2.0+)** | `dc.read_lerobot` | One row per episode; `to_pytorch_lerobot()` for training, `to_lerobot()` for v3 export |
| **ROS 2 / MCAP** | `dc.read_mcap` | Footer-indexed; typed `RosJointState` / `RosImu` / `RosImage` / `RosDiagnosticArray` |
| **HDF5** | `dc.read_hdf5` | `profile="aloha"`, `"robomimic"`, `"isaac_lab"` or generic; fork-safe lazy reads (`datachain[hdf5]`) |
| **RLDS / TFRecord** | `dc.read_rlds` | No TensorFlow needed: DROID, OXE, Bridge, TFDS shards |
| **Multimodal & tables** | `dc.read_storage`, `dc.read_parquet`, ... | Video, image, audio, WebDataset, Zarr, Parquet, Lance, CSV |

## Why DataChain: built for revision #2

- **Selective reads:** LeRobot metadata, finalized MCAP footers and HDF5 metadata are indexed first; RLDS scans each TFRecord payload once to index episode offsets and summary counts. Frames, video and requested step columns decode only on demand — no repacking terabytes of video.
- **Crash-safe resume:** checkpoints let an interrupted run continue instead of starting over.
- **Incremental revisions:** `delta_on="uid"` processes only new or changed episodes; reselection is SQL over saved results, not re-decoding video.
- **Accurate normalization:** training stats describe the episodes you kept, never a stale pre-filter `meta/stats.json`.
- **Open outputs:** `save(..., to=...)` writes Parquet, Lance or CSV you own; `save(...)` keeps a local SQLite Dataset DB; `register_dataset()` adopts existing lakes with zero copy.

[Benchmarks and limits](https://github.com/datachain-ai/datachain/blob/main/docs/benchmarks.md), including where we're slower.

## Ecosystem and coding agents

```bash
datachain skill install --target agents --local   # also: claude, codex, cursor, copilot, pi
```

In a pre-registered held-out evaluation, Claude Code with the DataChain skill reached verified results
[2.7× faster than without a skill](https://github.com/datachain-ai/datachain/blob/main/docs/benchmarks.md#coding-agents-on-heavy-media-tasks); Codex showed no overall gain.
Agents start with [SKILL.md](https://github.com/datachain-ai/datachain/blob/main/src/datachain/skill/datachain/SKILL.md)
and [llms.txt](https://github.com/datachain-ai/datachain/blob/main/llms.txt).

**Works with:** Foxglove · Rerun · LeRobot / PyTorch · DuckDB · Polars

**[DataChain Studio](https://datachain.ai)** is optional: a shared, bring-your-own-cloud catalog on a ClickHouse Dataset DB, with jobs and [MCP](https://www.datachain.ai/docs/studio/user-guide/agents/mcp/) access.
Local use needs no account or server.

---

*From the creators of [DVC](https://dvc.org). DVC versions files; DataChain versions the decisions about them: which episodes, which rule, which code.*

[Apache-2.0](https://github.com/datachain-ai/datachain/blob/main/LICENSE) ·
[Documentation](https://www.datachain.ai/docs) · [Examples](https://github.com/datachain-ai/datachain/tree/main/examples) ·
[Contributing](https://www.datachain.ai/docs/contributing) · [Issues](https://github.com/datachain-ai/datachain/issues) ·
[Discord](https://discord.com/invite/datachain)
