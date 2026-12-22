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


def test_saved_filtered_legacy_stats(tmp_dir, test_session, caplog):
    from datachain.lib.model_store import ModelStore
    from tests.unit.test_read_lerobot import _legacy_source_model

    chain = dc.read_lerobot(_make_campaign(tmp_dir / "legacy"), session=test_session)
    legacy = _legacy_source_model()
    columns = ("uid", "task", "episode_index", "frames", "source")
    values = dict(zip(columns, zip(*chain.to_list(*columns), strict=True), strict=True))
    values["source"] = [
        legacy.model_validate(source, from_attributes=True)
        for source in values["source"]
    ]
    dc.read_values(**values, session=test_session).save("legacy_episodes")
    ModelStore.store.clear()
    saved = dc.read_dataset("legacy_episodes", session=test_session)
    subset = saved.filter(dc.C("episode_index") == 1)
    [source] = subset.to_values("source")
    assert source.total_episodes is None
    for selection in (saved, subset):
        caplog.clear()
        assert selection.to_pytorch_lerobot().meta.stats == {}
        assert (
            "compute_stats=True" in caplog.text and "image/video pixels" in caplog.text
        )
    stats = subset.to_pytorch_lerobot(compute_stats=True).meta.stats["action"]
    for key, expected in {
        "mean": [2, 3],
        "std": [1, 1],
        "min": [1, 2],
        "max": [3, 4],
        "count": [2],
    }.items():
        np.testing.assert_array_equal(stats[key], expected)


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

    # Dataclass contract (fields, replace, asdict) and legacy unpickle compatibility.
    assert [f.name for f in dataclasses.fields(LeRobotMetadata)] == [
        "features",
        "fps",
        "tasks",
        "stats",
    ]
    replaced = dataclasses.replace(ds.meta, fps=20.0)
    assert replaced.fps == 20.0
    assert "stats" in dataclasses.asdict(ds.meta)
    legacy = LeRobotMetadata.__new__(LeRobotMetadata)
    legacy.__setstate__(
        {
            "features": ds.meta.features,
            "fps": ds.meta.fps,
            "tasks": ds.meta.tasks,
            "stats": stats1,
        }
    )
    assert legacy.stats is stats1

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
