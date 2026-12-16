# Robotics Workflows (LeRobot v3 & MCAP)

Check exact signatures via `help(dc.read_lerobot)`, `help(dc.read_mcap)`, or `help(dc.DataChain.to_pytorch_lerobot)`.

## LeRobot datasets

`dc.read_lerobot(path, *, missing="raise", **kwargs)` reads one or more LeRobot v3 dataset roots as one row per episode from `meta/` only; videos and parquet frames open lazily.

- **Columns:** `uid` (`<uri>:<episode_index>` or `<uri>:row:<idx>`), `source` (`dc.LeRobotSource`: `uri`, `fps`, `robot_type`, `stats_file`, ...), `task`, `frames` (`dc.LeRobotFrames` with `.to_pandas(columns=...)` / `.to_arrow(columns=...)`), `videos.<cam>` (`dc.VideoFragment | None`, dots normalized to `_`), `issues` (`list[str]`), plus `meta/episodes/` columns (stats excluded: `dc.read_parquet(f"{root}/meta/episodes/")` has every episode and its stats).
- **`missing=`:** `"raise"` (default — fails on missing data/video), `"keep"` (`None` + diagnostics in `issues`), `"skip"` (drops incomplete rows with a warning).
- **No `delta=True` in `read_lerobot()`** (explicit `delta=False` is allowed): `.save("episodes")` first, then `dc.read_dataset("episodes", delta=True, delta_on="uid")`.

```python
import datachain as dc

root = "s3://bucket/dataset"


def brightness(cam: dc.VideoFragment | None, fps: float) -> float | None:
    if cam is None:
        return None
    return float(cam.video.get_frame(round(cam.start * fps)).get_np().mean())


scored = (
    dc.read_lerobot(root, missing="skip")
    .settings(parallel=True)
    .map(
        brightness=brightness, params=["videos.observation_images_wrist", "source.fps"]
    )
    .save("episode_scores")
)
```

### PyTorch training (`DataChain.to_pytorch_lerobot`)

Campaigns must share compatible `fps` and feature dtype/shape/names. `delta_timestamps` offsets must align to the dataset's FPS grid (e.g., `[-1 / fps, 0.0]`). Pass `.settings(cache=True)` for shuffled `DataLoader` reads and `missing="skip"` (or filter `dc.func.array.length("issues") == 0`) to drop incomplete episodes:

```python
import datachain as dc
from torch.utils.data import DataLoader

episodes = dc.read_dataset("lerobot_episodes").filter(
    dc.func.array.length("issues") == 0
)
(fps,) = next(episodes.limit(1).to_iter("source.fps"))
ds = (
    episodes.order_by("uid")
    .settings(cache=True)
    .to_pytorch_lerobot(delta_timestamps={"observation.state": [-1 / fps, 0.0]})
)
loader = DataLoader(ds, batch_size=32, shuffle=True)
```

*Policy evals:* pass a single camera `dc.VideoFragment` column (e.g., `"videos.observation_images_wrist"`) directly to `dc.evals.judge(..., frames=12)`; for multi-camera prompts use `dc.llm.complete` with `{label: col}`. Compare independent campaigns **without** `on=` — never pair different campaigns by local `episode_index`.

## MCAP robot logs

`dc.read_mcap(path, topics=None, duration=None, *, allow_full_scan=False, missing="raise", **kwargs)` indexes `*.mcap` files from footer summaries without scanning messages when Range requests are supported.

- **Modes:** without `duration`, emits `mcap` (`dc.McapFile`) + `summary` (`McapSummary` or `McapSummary | None` under `missing="keep"`); with `duration`, emits `mcap` (`dc.McapSlice`) and disallows `missing="keep"`.
- **Unindexed MCAP warning:** `duration=` seeks only when chunk indexes exist; on unindexed/`allow_full_scan=True` files it causes `O(W * S)` full rescans — iterate `mcap.messages(topics, allow_full_scan=True)` once per file instead.
- **Filtering optional `summary`:** filter on scalar leaf fields (`dc.C("summary.duration") > 0`, `dc.C("summary.messages") > 0`) — never `dc.C("summary").isnot(None)`.
- **Unfinalized files & delta:** default `missing="raise"` fails on missing summaries (`"skip"` drops with warning, `allow_full_scan=True` scans data sections — also pass `allow_full_scan=True` to `mcap.messages()` and `mcap.metadata()` on unfinalized files). `delta=True` tracks `topics`, `duration`, `allow_full_scan`, and `missing` (changing any triggers a full recompute).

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
