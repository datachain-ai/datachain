# ![DataChain](https://raw.githubusercontent.com/datachain-ai/datachain/main/docs/assets/datachain.svg) Data preparation for robotics and Physical AI

[![PyPI](https://img.shields.io/pypi/v/datachain.svg)](https://pypi.org/project/datachain/)
[![Python Version](https://img.shields.io/pypi/pyversions/datachain)](https://pypi.org/project/datachain/)
[![Tests](https://github.com/datachain-ai/datachain/actions/workflows/tests.yml/badge.svg)](https://github.com/datachain-ai/datachain/actions/workflows/tests.yml)

DataChain is a Python library for turning large robot and multimodal file collections in S3, GCS, Azure, and local storage into versioned training datasets.
Read LeRobot (v2.0+), ROS 2 / MCAP, HDF5, and RLDS recordings in place, run deterministic QA checks or your own models in parallel, inspect flagged intervals in Rerun or Foxglove, and revise training selections without decoding videos again.

Runs locally with no account or server required. Apache-2.0.

[Quickstart](#quickstart) · [Supported formats](#supported-formats) · [ROS 2 / MCAP](#ros-2--mcap--zero-ros-decoding-and-foxglove) · [Performance](#performance) · [Docs](https://www.datachain.ai/docs)

## Quickstart

Install with `pip install 'datachain[video,torch]'` (or `datachain[video]` if you don't need PyTorch yet):

```python
import datachain as dc

qa = (
    dc.read_lerobot("s3://robolake/droid/droid_100/", anon=True)
    .settings(parallel=4)
    .map(qa=dc.checks.robotics())
    .save("episode_qa")
)
qa.select("uid", "qa.status", "qa.rules").show(3)

clean = qa.filter(dc.C("qa.status") == "pass").save(
    "clean_episodes", to="manifests/clean"
)
dataset = clean.settings(cache=True).to_pytorch_lerobot(compute_stats=True)
```

```text
    uid      qa.status  qa.rules
0   ep_0001  pass       []
1   ep_0002  fail       ["frozen_camera"]
2   ep_0003  fail       ["idle_tail"]
```

- **Inspectable evidence:** `dc.checks.robotics()` checks for frozen/black/blurred cameras, idle head/tail, gripper no-ops, timestamp drift, joint spikes, and action-chunk jumps — returning exact `[start_s, end_s)` `TimeWindow`s you can export to Rerun (`to_rerun(windows, "review.rrd")`).
- **Nothing passes silently:** checks that couldn't run (missing camera or signal) are logged in `qa.abstained` rather than passing silently; add `dc.func.array.length("qa.abstained") == 0` when you require full coverage.
- **Open, versioned outputs with fresh stats:** `episode_qa` stays queryable locally, `clean_episodes` writes a versioned Parquet manifest under `manifests/clean/`, and `compute_stats=True` computes `dataset.meta.stats` over the episodes you actually kept.

## Supported formats

| Format | Python API | What you get |
|---|---|---|
| **LeRobot (v2.0+)** | `dc.read_lerobot()` | One row per episode; deterministic QA checks and `to_pytorch_lerobot()` |
| **ROS 2 / MCAP** | `dc.read_mcap()` | Footer-indexed logs; zero-ROS CDR decoding (`RosJointState`, `RosImu`, `RosImage`, `RosDiagnosticArray`) |
| **HDF5** | `dc.read_hdf5()` | Lazy fork-safe `Hdf5Group` rows for ALOHA, robomimic, Isaac Lab, or arbitrary groups (`datachain[hdf5]`) |
| **RLDS / TFRecord** | `dc.read_rlds()` | Pure-Python reader (no TensorFlow): DROID, OXE, Bridge, TFDS shards |
| **Multimodal & tables** | `dc.read_storage()`, `dc.read_parquet()`, ... | Video, image, audio, WebDataset, Zarr, Parquet, Lance, CSV |

## ROS 2 / MCAP — zero-ROS decoding and Foxglove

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

The bundled ROS 2 CDR decoder requires no ROS installation (`to_joint_state()`, `to_imu()`, `to_image()`, `to_diagnostics()`). `TimeWindow.from_mcap_slice()` keeps a pointer to the source file so `window.foxglove_url()` presigns cloud recordings (`s3://`, `gs://`, etc.) automatically — even after `.save()`.

## Revise without redoing

```python
dc.read_lerobot("s3://my-bucket/droid/", update=True).save("droid_episodes")

(
    dc.read_dataset("droid_episodes", delta=True, delta_on="uid")
    .settings(parallel=4)
    .map(qa=dc.checks.robotics())
    .save("droid_qa")
)

# New policy: also keep episodes whose only finding is idle_tail — no video re-decoding
idle_tail_only = dc.func.and_(
    dc.func.array.length("qa.rules") == 1,
    dc.func.array.contains("qa.rules", "idle_tail"),
)
dc.read_dataset("droid_qa").filter(
    dc.func.or_(dc.C("qa.status") == "pass", idle_tail_only)
).save("droid_relaxed")
```

`delta=True, delta_on="uid"` processes only newly uploaded or changed episodes, while policy changes query saved `droid_qa` directly without touching video files again. Saved results, schema, and producing code remain inspectable from any shell or agent session:

```bash
datachain dataset describe droid_qa --json
datachain show droid_relaxed --limit 3
```

## Why DataChain

- **Selective reads:** LeRobot metadata, finalized MCAP footers, and HDF5 metadata are indexed first; frames, video, and step payloads decode only on demand — no repacking terabytes of video.
- **Crash-safe resume:** checkpoints let interrupted runs continue instead of starting over.
- **Incremental revisions:** `delta_on="uid"` processes only new or changed episodes; reselection queries saved results.
- **Open outputs:** `save(..., to=...)` writes Parquet, Lance, or CSV you own; `register_dataset()` adopts existing lakes with zero copy.

## Performance

| Workload | Comparison | Speedup |
|---|---|---:|
| Listing & saving 10M S3 object versions | DataChain vs `rclone` / `s5cmd` | **~10×** |
| LeRobot: 300 DROID episodes (S3) | DataChain vs LeRobot streaming (HF Hub) | **8.1×** |
| MCAP: 207 grasp clips | DataChain vs `mcap filter` | **2.1×** |

Development runs; DROID compares S3 with HF Hub. See [benchmarks and limits](https://github.com/datachain-ai/datachain/blob/main/docs/benchmarks.md), including where we're slower.

## Coding agents

```bash
datachain skill install --target agents --local   # also: claude, codex, cursor, copilot, pi
```

Start a new agent session in the same project directory and ask it to inspect or revise saved datasets directly:

```text
Open the saved episode_qa dataset. Which checks excluded the most episodes,
and how many more episodes would we keep if we allowed idle_tail?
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
[Contributing](https://github.com/datachain-ai/datachain/blob/main/docs/contributing) · [Issues](https://github.com/datachain-ai/datachain/issues) ·
[Discord](https://discord.com/invite/datachain)
