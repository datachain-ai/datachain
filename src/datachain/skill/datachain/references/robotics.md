# Robotics Workflows (LeRobot v3 & MCAP)

## LeRobot v3 Campaigns (`dc.read_lerobot`, `DataChain.to_lerobot`)

`dc.read_lerobot` indexes one or more LeRobot v3 dataset roots as one row per episode, reading only `meta/` files (0 bytes of video or data parquet).

```python
import datachain as dc

episodes = dc.read_lerobot(
    ["s3://bucket/campaign_a/", "s3://bucket/campaign_b/"],
    missing="keep",
    delta=True,
)

# Verify compatibility against a reference LeRobot dataset and keep clean episodes
checked = (
    episodes.map(compat=dc.checks.compatible("source", like="s3://bucket/ref_ds/"))
    .filter(dc.C("compat.passed") & (dc.C("issues") == []))
    .save("clean_lerobot_episodes")
)
```

- Signature: `dc.read_lerobot(path, session=None, settings=None, *, missing="keep", delta=False, update=True, **kwargs)`.
  - `path`: single campaign root, enclosing dir, or sequence of roots.
  - `missing`: `"keep"` (default, keeps row and records `evals.Issue`), `"skip"` (drops incomplete episode and warns), or `"raise"` (`FileNotFoundError`).
  - `delta=True`: incremental indexing — unchanged shards skip storage GETs; editing `meta/info.json`, `meta/tasks.parquet`, or `meta/stats.json` replays that campaign.
- **Returned columns**:
  - `uid`, `source_uri`, `source_name`, `source` (`LeRobotSource`), `task` (`str | None`)
  - `frames` (`IndexedLeRobotFrames | None`): `.to_pandas(columns=...)` or `.to_arrow(columns=...)`
  - `videos` (`LeRobotVideos`): one `dc.VideoFragment | None` per camera (`video`, `start`, `end` in seconds)
  - `outcome` (`evals.Outcome | None`), `issues` (`list[evals.Issue]`)
  - `shard_source`, `shard_path`, plus unified episode metadata (excluding `stats/*` and `videos/*`)

### Training Export (`DataChain.to_lerobot`)

```python
import datachain as dc
from torch.utils.data import DataLoader

ds = (
    dc.read_dataset("clean_lerobot_episodes")
    .filter(dc.C("issues") == [])
    .settings(cache=True)  # cache shards locally for shuffled DataLoader reads
    .to_lerobot(
        delta_timestamps={"observation.state": [-0.1, 0.0]},
        stats="recompute",
    )
)
loader = DataLoader(ds, batch_size=32, shuffle=True)
```

- Signature: `DataChain.to_lerobot(*, delta_timestamps=None, stats="recompute", tolerance_s=1e-4, transform=None, video_backend=None)`.
- `stats`: `"recompute"` (exact stats over selected frames, no video decode), `"source"` (reuse campaign `stats.json`), or `"merge"` (pool campaign moments).
- Missing cameras yield zero tensors and `<key>_is_missing=True` (filter `C("issues") == []` before stock policy training); `delta_timestamps=` adds `<key>_is_pad` masks.
- Each sample dict includes `"dc_uid"` matching the row `uid`.

## MCAP Robotics Logs (`dc.read_mcap`)

`dc.read_mcap` indexes `*.mcap` files into files, fixed-duration windows, or episode slices from footer summaries and native `Metadata` / JSON sidecars without scanning payloads.

```python
import datachain as dc

# Index MCAP logs with sidecar episode metadata and sensor rate checks
episodes = (
    dc.read_mcap(
        "s3://bucket/robot_logs/",
        topics=["/joint_states", "/camera/rgb"],
        meta="{stem}.json",
        allow_full_scan=False,
        delta=True,
    )
    .map(
        sensors=dc.checks.sensors(
            expect={"/joint_states": 50.0, "/camera/rgb": 30.0},
            tolerance=0.1,
            meta_col="meta",
        )
    )
    .save("mcap_episodes")
)
```

- Signature: `dc.read_mcap(path, topics=None, duration=None, session=None, settings=None, *, meta=None, allow_full_scan=False, delta=False, update=True, **kwargs)`.
  - `meta`: relative sidecar pattern (e.g. `"{stem}.json"`, supporting `{path}`, `{name}`, `{stem}`, `{parent}`, `{dir}`) for `eval_sidecar_v1` JSON payloads; native MCAP `Metadata` overrides sidecars.
  - `allow_full_scan=True`: falls back to scanning valid data sections when an MCAP file has no complete footer summary. Without it, missing summaries emit `summary=None`, `evals.Issue(kind="no_summary")`, and `evals.Outcome(status="error", cause="data.no_summary")`.
  - `delta=True`: hashes file and sidecar metadata for incremental indexing.
- **Returned columns**: `uid`, `source_name`, `task`, `mcap` (`dc.McapSlice` v2), `summary` (`McapSummary | None`), `meta` (`McapEpisodeMeta | None`), `outcome` (`evals.Outcome`), `issues` (`list[evals.Issue]`).
- `McapEpisodeMeta.safety_events` is preserved independently without overwriting `Outcome(status="success")`.

## Multimodal & Policy Evals on Robotics Data

- Pass camera `dc.VideoFragment` columns directly to `dc.llm.classify` / `dc.llm.score` / `dc.evals.judge` (with `frames=` and `max_edge=`):
  ```python
  import datachain as dc

  scored = (
      dc.read_dataset("clean_lerobot_episodes")
      .settings(llm="openai/gpt-4o-mini", parallel=4)
      .map(
          grasp=dc.evals.judge(
              "videos.observation_images_wrist",
              "Did the gripper cleanly grasp the target object?",
              frames=12,
          )
      )
      .save("lerobot_judged")
  )
  summary = dc.evals.compare(scored, by="source_name", metric="grasp", on="episode_index")
  ```
- Compare policy checkpoints across campaigns using `dc.evals.compare`, `dc.evals.diff`, and `dc.checks.sensors`.
