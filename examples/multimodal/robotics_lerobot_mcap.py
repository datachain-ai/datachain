"""Local synthetic showcase of DataChain's robotics APIs: LeRobot v3 and MCAP.

Creates tiny synthetic LeRobot v3 and MCAP files in a temporary directory (no
cloud downloads or credentials needed) and demonstrates:
- `dc.read_lerobot()` reading episode metadata and task indices
- `to_pytorch_lerobot()` + PyTorch `DataLoader` for lazy tensor batching
- `dc.read_mcap()` reading robotics bag metadata and topic slices
- `McapSlice.windows()` slicing telemetry into fixed-duration time windows
"""

import importlib.util
import io
import json
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from mcap.writer import Writer as McapWriter
from pydantic import BaseModel

import datachain as dc

FPS = 10
T0_NS = 1_700_000_000_000_000_000
SEC_NS = 1_000_000_000


def build_mini_lerobot_v3(root: Path) -> Path:
    """Create a minimal local LeRobot v3 dataset with 2 episodes and 6 frames."""
    (root / "meta/episodes/chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "data/chunk-000").mkdir(parents=True, exist_ok=True)

    info = {
        "codebase_version": "v3.0",
        "fps": FPS,
        "robot_type": "demo_arm",
        "features": {
            "action": {"dtype": "float32", "shape": [2], "names": ["dx", "dy"]},
            "observation.state": {"dtype": "float32", "shape": [2]},
            "reward": {"dtype": "float32", "shape": [1]},
        },
        "data_path": "data/chunk-{chunk_index:03}/file-{file_index:03}.parquet",
        "video_path": (
            "videos/{video_key}/chunk-{chunk_index:03}/file-{file_index:03}.mp4"
        ),
    }
    (root / "meta/info.json").write_text(json.dumps(info))

    pq.write_table(
        pa.table(
            {"__index_level_0__": ["pick_cube", "place_cube"], "task_index": [0, 1]}
        ),
        root / "meta/tasks.parquet",
    )

    episodes = [
        {
            "episode_index": 0,
            "length": 3,
            "task_index": 0,
            "dataset_from_index": 0,
            "dataset_to_index": 3,
            "data/chunk_index": 0,
            "data/file_index": 0,
        },
        {
            "episode_index": 1,
            "length": 3,
            "task_index": 1,
            "dataset_from_index": 3,
            "dataset_to_index": 6,
            "data/chunk_index": 0,
            "data/file_index": 0,
        },
    ]
    pq.write_table(
        pa.Table.from_pylist(episodes),
        root / "meta/episodes/chunk-000/file-000.parquet",
    )

    pq.write_table(
        pa.table(
            {
                "index": [0, 1, 2, 3, 4, 5],
                "episode_index": [0, 0, 0, 1, 1, 1],
                "frame_index": [0, 1, 2, 0, 1, 2],
                "timestamp": pa.array([0.0, 0.1, 0.2, 0.0, 0.1, 0.2], pa.float32()),
                "task_index": [0, 0, 0, 1, 1, 1],
                "action": pa.array(
                    [[0.1 * i, -0.1 * i] for i in range(6)],
                    pa.list_(pa.float32()),
                ),
                "observation.state": pa.array(
                    [[float(i), 0.5 * i] for i in range(6)],
                    pa.list_(pa.float32()),
                ),
                "reward": pa.array([0.0, 0.5, 1.0, 0.0, 0.5, 1.0], pa.float32()),
            }
        ),
        root / "data/chunk-000/file-000.parquet",
    )
    return root


def build_mini_mcap(path: Path) -> Path:
    """Write a minimal MCAP recording with joint-state and gripper topics."""
    buf = io.BytesIO()
    writer = McapWriter(buf, chunk_size=128)
    writer.start()
    schema = writer.register_schema("JointState", "jsonschema", b"{}")
    ch_joints = writer.register_channel("/joint_states", "json", schema)
    ch_gripper = writer.register_channel("/gripper", "json", schema)

    events = []
    for i in range(6):
        ts = T0_NS + i * SEC_NS
        events.append((ts, ch_joints, json.dumps({"pos": [i * 0.1, i * 0.2]}).encode()))
    for i in range(3):
        ts = T0_NS + i * 2 * SEC_NS
        events.append((ts, ch_gripper, json.dumps({"closed": i >= 2}).encode()))

    for ts, ch, payload in sorted(events):
        writer.add_message(ch, log_time=ts, data=payload, publish_time=ts)
    writer.finish()
    path.write_bytes(buf.getvalue())
    return path


class WindowSummary(BaseModel):
    duration_s: float
    msg_count: int
    topics: list[str]


def summarize_windows(mcap: dc.McapSlice) -> Iterator[WindowSummary]:
    for win in mcap.windows(duration=2.0):
        msgs = list(win.messages())
        yield WindowSummary(
            duration_s=round((win.end - win.start) / SEC_NS, 2),
            msg_count=len(msgs),
            topics=sorted({m.topic for m in msgs}),
        )


def main() -> None:
    with (
        tempfile.TemporaryDirectory() as tmpdir,
        dc.Session("robotics", in_memory=True),
    ):
        root = Path(tmpdir)

        # 1. LeRobot v3: read episodes & batch frames into PyTorch tensors
        print("=== 1. LeRobot v3 (`dc.read_lerobot` + `to_pytorch_lerobot`) ===")
        lerobot_dir = build_mini_lerobot_v3(root / "lerobot_demo")
        episodes = dc.read_lerobot(lerobot_dir)
        episodes.select("uid", "episode_index", "length").order_by(
            "episode_index"
        ).show()

        if importlib.util.find_spec("torch") is not None:
            from torch.utils.data import DataLoader

            torch_ds = episodes.order_by("episode_index").to_pytorch_lerobot()
            batch = next(iter(DataLoader(torch_ds, batch_size=4)))
            print(
                f"PyTorch LeRobotDataset: {len(torch_ds)} frames, "
                f"tasks={torch_ds.meta.tasks}, "
                f"action batch shape={tuple(batch['action'].shape)}"
            )
        else:
            print("PyTorch not installed; skipping to_pytorch_lerobot() step.")

        # 2. MCAP: read recordings into slices and window with McapSlice.windows()
        print("\n=== 2. MCAP (`dc.read_mcap` + `McapSlice.windows`) ===")
        mcap_dir = root / "mcap_demo"
        mcap_dir.mkdir()
        build_mini_mcap(mcap_dir / "episode_00.mcap")

        slices = dc.read_mcap(
            mcap_dir,
            topics=["/joint_states", "/gripper"],
            duration=6.0,
        )
        windowed = slices.flat_map(window=summarize_windows, index="win_idx")
        windowed.select(
            "mcap.mcap.path",
            "win_idx",
            "window.duration_s",
            "window.msg_count",
            "window.topics",
        ).show()


if __name__ == "__main__":
    main()
