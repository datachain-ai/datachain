import inspect
import json
import logging
from typing import get_type_hints

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import datachain as dc
from tests.func.test_read_lerobot import _patch_json

torch = pytest.importorskip("torch")


_STAT_FNS = {"mean": np.mean, "std": np.std, "min": np.min, "max": np.max}


def _make_campaign(root, *, with_video=False):
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    features = {
        "action": {"dtype": "float32", "shape": [2]},
    }
    if with_video:
        features["observation.images.top"] = {
            "dtype": "video",
            "shape": [16, 16, 3],
        }
    info = {
        "codebase_version": "v3.0",
        "robot_type": "aloha",
        "fps": 10.0,
        "total_episodes": 2,
        "features": features,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": (
            "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
        ),
    }
    (root / "meta" / "info.json").write_text(json.dumps(info))
    (root / "meta" / "stats.json").write_text(
        json.dumps({"action": {"mean": [1.5, 2.5]}})
    )

    ep_rows = []
    for ep in (0, 1):
        row = {
            "episode_index": ep,
            "tasks": [["pick"]],
            "length": 2,
            "data/chunk_index": 0,
            "data/file_index": ep,
            "dataset_from_index": ep * 2,
            "dataset_to_index": ep * 2 + 2,
        }
        if with_video:
            row.update(
                {
                    "videos/observation.images.top/chunk_index": 0,
                    "videos/observation.images.top/file_index": ep,
                    "videos/observation.images.top/from_timestamp": 0.0,
                    "videos/observation.images.top/to_timestamp": 0.2,
                }
            )
            vpath = (
                root
                / "videos"
                / "observation.images.top"
                / "chunk-000"
                / f"file-{ep:03d}.mp4"
            )
            vpath.parent.mkdir(parents=True, exist_ok=True)
            vpath.write_bytes(b"video bytes")
        ep_rows.append(row)

    pq.write_table(
        pa.Table.from_pylist(ep_rows),
        root / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
    )
    for ep in (0, 1):
        dpath = root / "data" / "chunk-000" / f"file-{ep:03d}.parquet"
        dpath.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table(
                {
                    "index": [ep * 2, ep * 2 + 1],
                    "episode_index": [ep, ep],
                    "action": pa.array(
                        [[1.0, 2.0], [3.0, 4.0]], pa.list_(pa.float32())
                    ),
                }
            ),
            dpath,
        )
    return root


def test_to_pytorch_lerobot_signature_annotation_and_stats_file(tmp_dir, test_session):
    from datachain.lib.lerobot_dataset import LeRobotDataset

    assert not hasattr(dc.DataChain, "to_lerobot")
    assert hasattr(dc.DataChain, "to_pytorch_lerobot")

    sig = inspect.signature(dc.DataChain.to_pytorch_lerobot)
    assert list(sig.parameters) == [
        "self",
        "delta_timestamps",
        "tolerance_s",
        "transform",
        "missing",
        "compute_stats",
    ]
    assert sig.parameters["missing"].default == "raise"
    hints = get_type_hints(
        dc.DataChain.to_pytorch_lerobot,
        localns={"LeRobotDataset": LeRobotDataset},
    )
    assert hints["return"] is LeRobotDataset

    camp = _make_campaign(tmp_dir / "camp")
    ds = dc.read_lerobot(camp, session=test_session).to_pytorch_lerobot()
    assert isinstance(ds, LeRobotDataset)
    np.testing.assert_array_equal(ds.meta.stats["action"]["mean"], [1.5, 2.5])


@pytest.mark.parametrize("bad_policy", ["keep", "bad", "", None, 123])
def test_to_pytorch_lerobot_rejects_invalid_missing_policy(
    tmp_dir, test_session, bad_policy
):
    camp = _make_campaign(tmp_dir / "camp")
    chain = dc.read_lerobot(camp, session=test_session)
    with pytest.raises(ValueError, match="Invalid missing policy"):
        chain.to_pytorch_lerobot(missing=bad_policy)  # type: ignore[arg-type]


def test_to_pytorch_lerobot_missing_frames_and_empty_frames(
    tmp_dir, test_session, caplog
):
    camp = _make_campaign(tmp_dir / "camp_frames")
    (camp / "data" / "chunk-000" / "file-000.parquet").unlink()
    kept = dc.read_lerobot(camp, session=test_session, missing="keep")

    with pytest.raises(ValueError, match="Missing frames") as exc_info:
        kept.to_pytorch_lerobot()
    assert "missing='skip'" in str(exc_info.value)
    assert "issues" in str(exc_info.value)

    with caplog.at_level(logging.WARNING, logger="datachain"):
        ds = kept.to_pytorch_lerobot(missing="skip")
    assert [ep.index for ep in ds.episodes] == [1]
    assert "Skipped 1 incomplete episodes" in caplog.text
    assert "'missing_frames': 1" in caplog.text

    # Empty frames (end == start) and negative bounds (start < 0) also trigger missing.
    camp_empty = dc.read_lerobot(
        _make_campaign(tmp_dir / "camp_empty"), session=test_session
    )
    assert "videos" not in camp_empty.schema
    (uid, task, frames, source) = camp_empty.filter(dc.C("episode_index") == 0).to_list(
        "uid", "task", "frames", "source"
    )[0]
    empty_frames = frames.model_copy(
        update={"dataset_to_index": frames.dataset_from_index}
    )
    neg_frames = frames.model_copy(update={"start": -1, "end": 1})
    synth = dc.read_values(
        uid=[f"{uid}:empty", f"{uid}:neg", f"{uid}:ok"],
        episode_index=[0, 1, 2],
        task=[task, task, task],
        frames=[empty_frames, neg_frames, frames],
        source=[source, source, source],
        session=test_session,
    )
    with pytest.raises(ValueError, match="Empty or invalid frames"):
        synth.to_pytorch_lerobot()

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="datachain"):
        ds_ok = synth.to_pytorch_lerobot(missing="skip")
    assert [ep.index for ep in ds_ok.episodes] == [2]
    assert "Skipped 2 incomplete episodes" in caplog.text
    assert "'empty_frames': 2" in caplog.text


def test_to_pytorch_lerobot_missing_videos(tmp_dir, test_session, caplog):
    camp = _make_campaign(tmp_dir / "camp_vid", with_video=True)
    (camp / "videos" / "observation.images.top" / "chunk-000" / "file-000.mp4").unlink()
    kept = dc.read_lerobot(camp, session=test_session, missing="keep")

    with pytest.raises(ValueError, match="Missing video") as exc_info:
        kept.to_pytorch_lerobot()
    assert "missing='skip'" in str(exc_info.value)
    assert "issues" in str(exc_info.value)

    with caplog.at_level(logging.WARNING, logger="datachain"):
        ds = kept.to_pytorch_lerobot(missing="skip")
    assert [ep.index for ep in ds.episodes] == [1]
    assert "Skipped 1 incomplete episodes" in caplog.text
    assert "'missing_video': 1" in caplog.text


@pytest.mark.parametrize("shape", [(), (2,), (2, 3)])
def test_merge_stats_unequal_counts_and_empty_group(shape):
    from datachain.lib.lerobot_common import _merge_stats

    values = np.arange(7 * int(np.prod(shape))).reshape(7, *shape) + 1.0e8
    total = {}
    for group in (values[:2], values[2:], values[:0]):
        stats = {
            "count": len(group),
            **{
                key: fn(group, axis=0) if len(group) else np.zeros(shape)
                for key, fn in _STAT_FNS.items()
            },
        }
        _merge_stats(total, {"value": stats})
    for key, fn in _STAT_FNS.items():
        np.testing.assert_allclose(total["value"][key], fn(values, axis=0))
    np.testing.assert_array_equal(total["value"]["count"], [len(values)])


@pytest.mark.parametrize("field", ["mean", "std", "min", "max"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_merge_stats_rejects_nonfinite(field, bad):
    from datachain.lib.lerobot_common import _merge_stats

    entry = {key: [1] for key in ("mean", "std", "min", "max", "count")}
    entry[field] = [bad]
    with pytest.raises(ValueError, match="Non-finite"):
        _merge_stats({}, {"action": entry})


@pytest.mark.parametrize(
    ("chunks_size", "declared", "expected"),
    [
        (None, 2, 2),
        (None, None, None),
        (1000.0, 1, None),
        (None, 3, None),
        (1000.0, 2.0, None),
    ],
)
def test_v3_optional_info(tmp_dir, test_session, chunks_size, declared, expected):
    root = _make_campaign(tmp_dir / "v3")
    _patch_json(
        root / "meta/info.json",
        lambda info: info.update(
            chunks_size=chunks_size,
            data_path="data/file-{file_index:03d}.parquet",
            total_episodes=declared,
        ),
    )
    for file in (root / "data/chunk-000").iterdir():
        file.rename(root / "data" / file.name)
    chain = dc.read_lerobot(root, session=test_session)
    assert [s.total_episodes for s in chain.to_values("source")] == [expected, expected]
    ds = chain.to_pytorch_lerobot()
    assert len(ds) == 4
    assert bool(ds.meta.stats) == (expected is not None)


def test_conflicting_total_episodes(tmp_dir, test_session):
    root = _make_campaign(tmp_dir / "v3")
    first = dc.read_lerobot(root, session=test_session).save("two_episodes")
    shard = root / "meta/episodes/chunk-000/file-000.parquet"
    pq.write_table(pq.read_table(shard).slice(0, 1), shard)
    _patch_json(root / "meta/info.json", lambda info: info.update(total_episodes=1))
    second = dc.read_lerobot(root, session=test_session, update=True)
    with pytest.raises(ValueError, match="different total_episodes"):
        first.union(second).to_pytorch_lerobot()


def test_matching_snapshots_with_unknown_total(tmp_dir, test_session):
    root = _make_campaign(tmp_dir / "v3")
    first = dc.read_lerobot(root, session=test_session)
    _patch_json(root / "meta/info.json", lambda info: info.update(total_episodes=1))
    second = dc.read_lerobot(root, session=test_session, update=True)
    for left, right in ((first, second), (second, first)):
        chain = left.filter(dc.C("episode_index") == 0).union(
            right.filter(dc.C("episode_index") == 1)
        )
        stats = chain.to_pytorch_lerobot().meta.stats
        np.testing.assert_array_equal(stats["action"]["mean"], [1.5, 2.5])


def test_to_pytorch_lerobot_compute_stats_is_lazy_and_cached(
    tmp_dir, test_session, mocker
):
    import dataclasses
    import pickle
    from concurrent.futures import ThreadPoolExecutor

    from datachain.lib import lerobot_dataset
    from datachain.lib.lerobot import LeRobotFrames
    from datachain.lib.lerobot_dataset import LeRobotMetadata

    root = _make_campaign(tmp_dir / "lazy_stats")
    chain = dc.read_lerobot(root, session=test_session)

    compute_spy = mocker.spy(lerobot_dataset, "_compute_numeric_stats")
    read_spy = mocker.spy(LeRobotFrames, "_read_arrow")

    ds = chain.to_pytorch_lerobot(compute_stats=True, transform=lambda x: x)
    # Zero episode frame reads in __init__ or repr(ds.meta).
    assert compute_spy.call_count == 0
    assert read_spy.call_count == 0
    assert "<lazy>" in repr(ds.meta)
    assert compute_spy.call_count == 0

    # Pickling ds.meta before stats access does not capture ds.transform lambda
    # and does not trigger stats computation.
    unpickled_meta = pickle.loads(pickle.dumps(ds.meta))  # noqa: S301
    assert compute_spy.call_count == 0
    assert read_spy.call_count == 0

    # Concurrent first access computes stats exactly once and returns same dict.
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: ds.meta.stats, range(4)))
    assert compute_spy.call_count == 1
    assert read_spy.call_count == 2
    stats1 = results[0]
    assert all(r is stats1 for r in results)
    np.testing.assert_array_equal(stats1["action"]["mean"], [2.0, 3.0])
    np.testing.assert_array_equal(stats1["action"]["count"], [4])

    # Second access returns cached dict without recomputing.
    assert ds.meta.stats is stats1
    assert compute_spy.call_count == 1

    # Unpickled meta also lazily computes identical stats on first access.
    unpickled_stats = unpickled_meta.stats
    assert compute_spy.call_count == 2
    np.testing.assert_array_equal(unpickled_stats["action"]["mean"], [2.0, 3.0])

    # Dataclass contract (fields, replace, asdict).
    assert [f.name for f in dataclasses.fields(LeRobotMetadata)] == [
        "features",
        "fps",
        "tasks",
        "stats",
    ]
    replaced = dataclasses.replace(ds.meta, fps=20.0)
    assert replaced.fps == 20.0
    assert "stats" in dataclasses.asdict(ds.meta)

    # Explicit stats setter overrides lazy loader without computing.
    ds_override = chain.to_pytorch_lerobot(compute_stats=True)
    custom = {"action": {"mean": np.array([9.0, 9.0])}}
    ds_override.meta.stats = custom
    assert ds_override.meta.stats is custom
    assert compute_spy.call_count == 2


@pytest.mark.parametrize("compute_stats", [False, True])
def test_declared_task_feature_not_required_in_frame_parquet(
    tmp_dir, test_session, compute_stats
):
    root = _make_campaign(tmp_dir / f"declared_task_{compute_stats}")
    _patch_json(
        root / "meta" / "info.json",
        lambda info: info["features"].update(
            {"task": {"dtype": "string", "shape": [1]}}
        ),
    )
    ep_path = root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    ep_table = pq.read_table(ep_path)
    ep_table = ep_table.set_column(
        ep_table.schema.get_field_index("tasks"),
        "tasks",
        pa.array([["pick"]] * ep_table.num_rows, pa.list_(pa.string())),
    )
    pq.write_table(ep_table, ep_path)

    ds = dc.read_lerobot(root, session=test_session).to_pytorch_lerobot(
        compute_stats=compute_stats
    )
    assert "task" in ds.meta.features
    assert "task" not in ds.meta.stored_keys
    assert len(ds) == 4
    sample = ds[0]
    assert sample["task"] == "pick"
    np.testing.assert_array_equal(sample["action"].numpy(), [1.0, 2.0])
    if compute_stats:
        np.testing.assert_array_equal(ds.meta.stats["action"]["mean"], [2.0, 3.0])


def test_to_pytorch_lerobot_renumbered_episodes_use_original_stats(
    tmp_dir, test_session
):
    root = tmp_dir / "v21_renumber"
    (root / "meta").mkdir(parents=True)
    info = {
        "codebase_version": "v2.1",
        "robot_type": "aloha",
        "fps": 10.0,
        "total_episodes": 2,
        "chunks_size": 1000,
        "features": {"action": {"dtype": "float32", "shape": [2]}},
        "data_path": (
            "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
        ),
    }
    (root / "meta" / "info.json").write_text(json.dumps(info))
    (root / "meta" / "episodes.jsonl").write_text(
        "\n".join(
            json.dumps({"episode_index": ep, "tasks": ["pick"], "length": 2})
            for ep in (0, 1)
        )
        + "\n"
    )
    ep_stats = [
        {
            "episode_index": 0,
            "stats": {
                "action": {
                    "mean": [0.0, 0.0],
                    "std": [0.0, 0.0],
                    "min": [0.0, 0.0],
                    "max": [0.0, 0.0],
                    "count": [2],
                }
            },
        },
        {
            "episode_index": 1,
            "stats": {
                "action": {
                    "mean": [10.0, 10.0],
                    "std": [0.0, 0.0],
                    "min": [10.0, 10.0],
                    "max": [10.0, 10.0],
                    "count": [2],
                }
            },
        },
    ]
    (root / "meta" / "episodes_stats.jsonl").write_text(
        "\n".join(json.dumps(row) for row in ep_stats) + "\n"
    )
    for ep, val in ((0, 0.0), (1, 10.0)):
        dpath = root / "data" / "chunk-000" / f"episode_{ep:06d}.parquet"
        dpath.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table(
                {
                    "index": [ep * 2, ep * 2 + 1],
                    "episode_index": [ep, ep],
                    "action": pa.array(
                        [[val, val], [val, val]], pa.list_(pa.float32())
                    ),
                }
            ),
            dpath,
        )

    chain = dc.read_lerobot(root, session=test_session)
    subset = chain.filter(dc.C("episode_index") == 1).mutate(
        episode_index=dc.C("episode_index") - 1
    )
    ds = subset.to_pytorch_lerobot()
    assert ds[0]["episode_index"] == 0
    np.testing.assert_array_equal(ds[0]["action"].numpy(), [10.0, 10.0])
    np.testing.assert_array_equal(ds.meta.stats["action"]["mean"], [10.0, 10.0])

    # If original episode identity cannot be established, stored stats are declined.
    (uid, task, frames, source) = chain.filter(dc.C("episode_index") == 1).to_list(
        "uid", "task", "frames", "source"
    )[0]
    unknown_frames = frames.model_copy(update={"episode_index": None})
    synth = dc.read_values(
        uid=[uid],
        episode_index=[0],
        task=[task],
        frames=[unknown_frames],
        source=[source],
        session=test_session,
    )
    assert synth.to_pytorch_lerobot().meta.stats == {}


def test_lazy_stats_lock_is_fork_safe(monkeypatch):
    import os
    import signal
    import threading
    import time

    from datachain.lib.lerobot_dataset import LeRobotMetadata

    # 1. Cross-platform PID-change check: even if the old lock is held,
    # a changed PID recreates the lock and avoids deadlock.
    meta = LeRobotMetadata(
        features={"action": {"dtype": "float32", "shape": [1]}},
        fps=10.0,
        tasks={0: "pick"},
    )
    expected = {"action": {"mean": np.array([42.0])}}
    meta._set_lazy_stats(lambda: expected)
    old_lock = meta._stats_lock
    old_lock.acquire()
    try:
        real_pid = os.getpid()
        monkeypatch.setattr(os, "getpid", lambda: real_pid + 1)
        assert meta.stats is expected
        assert meta._stats_lock is not old_lock
        assert meta._stats_lock_pid == real_pid + 1
    finally:
        monkeypatch.undo()
        old_lock.release()

    # 2. Real os.fork() check while a parent thread holds the stats lock.
    if not hasattr(os, "fork"):
        return

    parent_pid = os.getpid()
    entered = threading.Event()
    release = threading.Event()
    fork_meta = LeRobotMetadata(
        features={"action": {"dtype": "float32", "shape": [1]}},
        fps=10.0,
        tasks={0: "pick"},
    )

    def _loader():
        if os.getpid() == parent_pid:
            entered.set()
            release.wait(timeout=5.0)
        return {"action": {"mean": np.array([42.0])}}

    fork_meta._set_lazy_stats(_loader)
    parent_result: list[dict] = []
    worker = threading.Thread(target=lambda: parent_result.append(fork_meta.stats))
    worker.start()
    assert entered.wait(timeout=5.0)

    child_pid = os.fork()
    if child_pid == 0:
        try:
            stats = fork_meta.stats
            ok = np.array_equal(stats["action"]["mean"], np.array([42.0]))
            os._exit(0 if ok else 2)
        except Exception:  # noqa: BLE001
            os._exit(3)

    status = None
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            pid, status = os.waitpid(child_pid, os.WNOHANG)
            if pid == child_pid:
                break
            time.sleep(0.01)
        else:
            os.kill(child_pid, signal.SIGKILL)
            os.waitpid(child_pid, 0)
            pytest.fail("Forked child deadlocked accessing lazy meta.stats")
    finally:
        release.set()
        worker.join(timeout=5.0)

    assert status is not None
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
    assert parent_result
    np.testing.assert_array_equal(parent_result[0]["action"]["mean"], [42.0])
