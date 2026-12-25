import io
import json
import logging

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

import datachain as dc
from datachain.client.fsspec import Client
from tests.func.test_read_lerobot import (
    FPS,
    TOP,
    V2_DATA,
    _action_stats,
    _numpy_stats,
    _patch_json,
    _patch_jsonl,
    _v2_campaign,
    _write_video,
)

torch = pytest.importorskip("torch")

DATA = "data/chunk-{chunk_index:03}/file-{file_index:03}.parquet"
VIDEO = "videos/{video_key}/chunk-{chunk_index:03}/file-{file_index:03}.mp4"


def _campaign(root, tasks=("pick", "place"), base=0, cameras=(), stats=None):
    (root / "meta/episodes/chunk-000").mkdir(parents=True, exist_ok=True)
    features = {
        "action": {"dtype": "float32", "shape": [2], "names": ["x", "y"]},
        "reward": {"dtype": "int64", "shape": [1]},
        "observation.state": {"dtype": "float32", "shape": [1]},
        **{k: {"dtype": "video", "shape": [16, 16, 3]} for k in cameras},
    }
    (root / "meta/info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "fps": FPS,
                "robot_type": "arm",
                "total_episodes": 3,
                "features": features,
                "data_path": DATA,
                "video_path": VIDEO,
            }
        )
    )
    pq.write_table(
        pa.table({"__index_level_0__": tasks, "task_index": [0, 1]}),
        root / "meta/tasks.parquet",
    )
    if stats is not None:
        (root / "meta/stats.json").write_text(json.dumps(stats))

    rows = []
    for ep, shard_idx in ((0, 0), (1, 1), (2, 1)):
        row = {
            "episode_index": ep,
            "length": 2,
            "task_index": 0,
            "dataset_from_index": ep * 2,
            "dataset_to_index": ep * 2 + 2,
            "data/chunk_index": 0,
            "data/file_index": shard_idx,
        }
        for k in cameras:
            pfx = f"videos/{k}/"
            row.update(
                {
                    pfx + "chunk_index": 0,
                    pfx + "file_index": shard_idx,
                    pfx + "from_timestamp": 0.0,
                    pfx + "to_timestamp": 0.2,
                }
            )
            vpath = root / VIDEO.format(
                video_key=k, chunk_index=0, file_index=shard_idx
            )
            vpath.parent.mkdir(parents=True, exist_ok=True)
            if not vpath.exists():
                vpath.write_bytes(b"unread video payload")
        rows.append(row)
    pq.write_table(
        pa.Table.from_pylist(rows), root / "meta/episodes/chunk-000/file-000.parquet"
    )

    for shard_idx, indices in enumerate(([0, 1], [2, 3, 4, 5])):
        values = [i + base for i in indices]
        dpath = root / DATA.format(chunk_index=0, file_index=shard_idx)
        dpath.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table(
                {
                    "index": indices,
                    "frame_index": [i % 2 for i in indices],
                    "timestamp": pa.array(
                        [(i % 2) / FPS for i in indices], pa.float32()
                    ),
                    "task_index": [i % 2 for i in indices],
                    "action": pa.array(
                        [[x, -x] for x in values], pa.list_(pa.float32())
                    ),
                    "observation.state": pa.array(
                        [[2 * x] for x in values], pa.list_(pa.float32())
                    ),
                    "reward": values,
                }
            ),
            dpath,
            row_group_size=3,
        )
    return root


def _worker_actions(items):
    return [(item["dc_uid"], item["action"].tolist()) for item in items]


def test_multicampaign_lazy_init_tasks_and_dataloader(tmp_path, test_session, mocker):
    left_stats = {
        "index": {"mean": [1.0], "q01": [0.0]},
        "action": {"mean": [1.0, 2.0], "q01": [0.1, 0.2]},
    }
    right_stats = {"index": {"mean": [99.0]}, "action": left_stats["action"]}
    left = _campaign(tmp_path / "a", stats=left_stats)
    right = _campaign(tmp_path / "b", ("place", "wash"), 100, stats=right_stats)
    shard0 = right / DATA.format(chunk_index=0, file_index=0)
    pq.write_table(pq.read_table(shard0).append_column("extra", [[3, 4]]), shard0)

    chain = dc.read_lerobot([right, left], session=test_session).save("episodes")
    opened = mocker.spy(Client, "open_object")
    download = mocker.spy(Client, "_download")
    ds = chain.order_by("uid").settings(cache=True).to_pytorch_lerobot()

    # Construction is lazy: zero data parquet reads or downloads.
    assert all(not c.args[1].path.startswith("data/") for c in opened.call_args_list)
    assert all(not c.args[1].path.startswith("data/") for c in download.call_args_list)
    assert isinstance(ds, torch.utils.data.Dataset)
    assert ds.meta.fps == FPS and ds.meta.camera_keys == []
    assert ds.meta.tasks == {0: "pick", 1: "place", 2: "wash"}
    assert "index" not in ds.meta.stats
    np.testing.assert_array_equal(ds.meta.stats["action"]["q01"], [0.1, 0.2])
    assert len(ds) == 12

    for idx, item in enumerate(ds):
        root, base, task_id = (left, 0, 0) if idx < 6 else (right, 100, 1)
        local, frame = idx % 6, idx % 2
        assert item["index"] == idx
        assert "extra" not in item
        assert item["dc_uid"] == f"{root.as_uri()}:{local // 2}"
        assert (item["episode_index"], item["frame_index"]) == (local // 2, frame)
        assert item["timestamp"].dtype == torch.float32
        assert item["timestamp"] == pytest.approx(frame / FPS)
        assert item["task_index"] == task_id + frame
        assert item["task"] == ds.meta.tasks[task_id + frame]
        assert item["action"].tolist() == [base + local, -(base + local)]

    assert ds[-1]["dc_uid"] == f"{right.as_uri()}:2"
    with pytest.raises(IndexError):
        _ = ds[len(ds)]
    batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=8)))
    assert batch["action"].shape == (8, 2)
    assert ds[0]["observation.state"].shape == (1,)
    assert batch["observation.state"].shape == (8, 1)
    assert ds[0]["reward"].shape == (1,)
    assert batch["reward"].shape == (8, 1)
    assert batch["task_index"].tolist() == [0, 1, 0, 1, 0, 1, 1, 2]

    # Differing campaign stats leave meta.stats empty instead of crashing.
    diff = _campaign(tmp_path / "c", stats={"action": {"mean": [99.0, 99.0]}})
    ds_diff = dc.read_lerobot([left, diff], session=test_session).to_pytorch_lerobot()
    assert ds_diff.meta.stats == {}


def test_spawned_worker_reads_frames_and_sanitizes_catalog(
    tmp_path, test_session, monkeypatch
):
    root = _campaign(tmp_path / "robot")
    chain = dc.read_lerobot(root, session=test_session).order_by("episode_index")
    catalog = chain.session.catalog
    source = root.as_uri()
    monkeypatch.setitem(catalog.source_client_configs, source, {"auto_mkdir": True})
    monkeypatch.setitem(catalog.source_client_configs, "s3://unused", {"fn": lambda: 0})
    monkeypatch.setitem(catalog.lance_storage_options, "secret", "drop_me")

    ds = chain.to_pytorch_lerobot()
    assert ds._file_catalog.source_client_configs == {source: {"auto_mkdir": True}}
    assert ds._file_catalog.lance_storage_options == {}
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=2,
        num_workers=1,
        multiprocessing_context="spawn",
        collate_fn=_worker_actions,
    )
    assert list(loader)[-1] == [
        (f"{source}:2", [4, -4]),
        (f"{source}:2", [5, -5]),
    ]


def test_temporal_windows_and_transform(tmp_path, test_session):
    root = _campaign(tmp_path / "robot")
    chain = dc.read_lerobot(root, session=test_session).order_by("episode_index")
    ds = chain.to_pytorch_lerobot(
        delta_timestamps={"action": [0.1, -0.1, 0], "reward": [0.10001]},
        transform=lambda item: {**item, "label": item["task"].upper()},
    )
    for i, (expected, padded) in enumerate(
        [([3, 2, 2], [False, True, False]), ([3, 2, 3], [True, False, False])],
        start=2,
    ):
        item = ds[i]
        assert item["action"][:, 0].tolist() == expected
        assert item["action_is_pad"].dtype == torch.bool
        assert item["action_is_pad"].tolist() == padded
        assert item["reward"].tolist() == [[3]]
        assert item["reward_is_pad"].tolist() == [padded[0]]
        assert item["label"] == item["task"].upper()

    # 0.1 + 0.2 stays on the 10 FPS grid even at tolerance_s=0.
    assert (
        len(
            chain.to_pytorch_lerobot(
                delta_timestamps={"action": [0.1 + 0.2]}, tolerance_s=0
            )
        )
        == 6
    )
    with pytest.raises(ValueError, match="tolerance_s"):
        chain.to_pytorch_lerobot(
            delta_timestamps={"action": [0.10001]}, tolerance_s=1e-6
        )
    with pytest.raises(ValueError, match="representable range"):
        chain.to_pytorch_lerobot(delta_timestamps={"action": [1e18]})
    with pytest.raises(ValueError, match="non-empty 1D"):
        chain.to_pytorch_lerobot(delta_timestamps={"action": []})
    with pytest.raises(ValueError, match=r"delta_timestamps.*actions"):
        chain.to_pytorch_lerobot(delta_timestamps={"actions": [0]})


def test_video_windows_boundaries_and_missing_camera(tmp_path, test_session):
    root = _campaign(tmp_path / "robot", cameras=[TOP])
    _write_video(root / VIDEO.format(video_key=TOP, chunk_index=0, file_index=0), 4)
    _write_video(root / VIDEO.format(video_key=TOP, chunk_index=0, file_index=1), 4)
    shard = root / "meta/episodes/chunk-000/file-000.parquet"
    rows = pq.read_table(shard).to_pylist()
    # Episode 0: [0.0, 0.2), episode 1: single-frame [0.0, 0.0], episode 2: [0.2, 0.4).
    for row, (s, e) in zip(rows, [(0.0, 0.2), (0.0, 0.0), (0.2, 0.4)], strict=True):
        row[f"videos/{TOP}/from_timestamp"] = s
        row[f"videos/{TOP}/to_timestamp"] = e
    pq.write_table(pa.Table.from_pylist(rows), shard)

    chain = dc.read_lerobot(root, session=test_session).order_by("episode_index")
    ds = chain.filter(dc.C("episode_index") == 2).to_pytorch_lerobot(
        delta_timestamps={TOP: [-0.1, 0.0]}, tolerance_s=0
    )
    batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=2)))
    assert batch[TOP].shape == (2, 2, 3, 16, 16)
    assert batch[TOP + "_is_pad"].tolist() == [[True, False], [False, False]]
    np.testing.assert_allclose(
        batch[TOP].mean(dim=(2, 3, 4)) * 255, [[40, 40], [40, 60]], atol=4
    )

    # Single-frame fragment [0.0, 0.0] succeeds on frame 0.
    ds1 = chain.filter(dc.C("episode_index") == 1).to_pytorch_lerobot()
    assert ds1[0][TOP].shape == (3, 16, 16)

    # Timestamp 0.19995 in [0.0, 0.2) must NOT leak next episode's frame at pts=0.2.
    data0 = root / DATA.format(chunk_index=0, file_index=0)
    tbl0 = pq.read_table(data0)
    pq.write_table(
        tbl0.set_column(
            tbl0.schema.get_field_index("timestamp"),
            "timestamp",
            pa.array([0.09995, 0.19995], pa.float32()),
        ),
        data0,
    )
    ds0 = (
        dc.read_lerobot(root, session=test_session, update=True)
        .filter(dc.C("episode_index") == 0)
        .to_pytorch_lerobot()
    )
    with pytest.raises(ValueError, match=r"outside fragment|tolerance_s"):
        _ = ds0[1]

    # Missing video camera raises by default and skips on missing='skip'.
    (root / VIDEO.format(video_key=TOP, chunk_index=0, file_index=0)).unlink()
    kept = dc.read_lerobot(root, session=test_session, update=True, missing="keep")
    with pytest.raises(ValueError, match="Missing video") as exc_info:
        kept.to_pytorch_lerobot()
    assert "missing='skip'" in str(exc_info.value)
    assert "issues" in str(exc_info.value)
    ds_skip = kept.to_pytorch_lerobot(missing="skip")
    assert [ep.index for ep in ds_skip.episodes] == [1, 2]
    assert len(ds_skip) == 4
    assert ds_skip[2][TOP].shape == (3, 16, 16)


def test_inline_images_and_optional_metadata_fallback(tmp_path, test_session):
    key = "observation.images.still"
    root = _campaign(tmp_path / "robot")
    marker = root / "meta/info.json"
    info = json.loads(marker.read_text())
    info["features"].update(
        {
            key: {"dtype": "image", "shape": [2, 3, 3]},
            "timestamp": {"dtype": "float32", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
        }
    )
    marker.write_text(json.dumps(info))
    data0 = root / DATA.format(chunk_index=0, file_index=0)
    buf = io.BytesIO()
    Image.new("RGB", (3, 2), color="red").save(buf, format="PNG")
    pixels = pa.array([{"bytes": None, "path": "a.png"}, {"bytes": buf.getvalue()}])
    table = pq.read_table(data0).drop(["timestamp", "frame_index", "task_index"])
    pq.write_table(table.append_column(key, pixels), data0)

    ds = (
        dc.read_lerobot(root, session=test_session)
        .filter(dc.C("episode_index") == 0)
        .to_pytorch_lerobot()
    )
    assert ds.meta.camera_keys == [key]
    with pytest.raises(ValueError, match="embedded bytes"):
        _ = ds[0]
    frame = ds[1]
    assert (frame["task"], frame["task_index"]) == ("pick", 0)
    assert (frame["frame_index"], frame["timestamp"]) == (1, pytest.approx(1 / FPS))
    assert frame["timestamp"].dtype == torch.float32
    assert frame[key].shape == (3, 2, 3)
    assert frame[key][:, 0, 0].tolist() == [1.0, 0.0, 0.0]


def test_delta_dataset_restored_aliases_and_shifted_shard(
    tmp_path, test_session, monkeypatch
):
    from datachain.lib.model_store import ModelStore

    # Restored wider videos model with case-colliding camera names + delta=True.
    left = _campaign(tmp_path / "a", cameras=["Top"])
    right = _campaign(tmp_path / "b", cameras=["top"])
    chain = dc.read_lerobot([left, right], session=test_session)
    chain.save("wider_ep")
    monkeypatch.delitem(
        ModelStore.store, chain.schema["videos"].__name__, raising=False
    )
    restored = dc.read_dataset(
        "wider_ep", delta=True, delta_on="uid", session=test_session
    )
    for src, key in (("a", "Top"), ("b", "top")):
        ds = restored.filter(dc.C("source.name") == src).to_pytorch_lerobot()
        assert ds.meta.camera_keys == [key]
        assert all(
            ep.cameras[key].video.path.startswith(f"videos/{key}/")
            for ep in ds.episodes
        )

    # Shifted shard when an earlier metadata shard is missing.
    shifted = _campaign(tmp_path / "shifted")
    meta_shard = shifted / "meta/episodes/chunk-000/file-000.parquet"
    rows = pq.read_table(meta_shard).to_pylist()
    pq.write_table(pa.Table.from_pylist([rows[1]]), meta_shard)
    rows[1]["data/file_index"] = 0
    rows[1]["dataset_from_index"], rows[1]["dataset_to_index"] = 2, 4
    pq.write_table(pa.Table.from_pylist([rows[1]]), meta_shard)
    pq.write_table(
        pa.table(
            {
                "index": [0, 1, 2, 3],
                "episode_index": [0, 0, 1, 1],
                "frame_index": [0, 1, 0, 1],
                "timestamp": pa.array([0.0, 1 / FPS, 0.0, 1 / FPS], pa.float32()),
                "task_index": [0, 0, 1, 1],
                "action": pa.array(
                    [[0, 0], [1, -1], [2, -2], [3, -3]], pa.list_(pa.float32())
                ),
                "observation.state": pa.array(
                    [[0], [2], [4], [6]], pa.list_(pa.float32())
                ),
                "reward": [10, 11, 20, 21],
            }
        ),
        shifted / DATA.format(chunk_index=0, file_index=0),
    )
    ds_s = dc.read_lerobot(shifted, session=test_session).to_pytorch_lerobot()
    assert [ds_s[i]["action"].tolist() for i in range(2)] == [[2.0, -2.0], [3.0, -3.0]]


def test_validation_errors_and_skipped_episodes(tmp_path, test_session, caplog):
    # Missing frames raise by default; missing='skip' drops them without polluting
    # retained campaign tasks/stats.
    bad = _campaign(
        tmp_path / "bad",
        tasks=("ghost_a", "ghost_b"),
        stats={"action": {"mean": [9, 9]}},
    )
    for s in (0, 1):
        (bad / DATA.format(chunk_index=0, file_index=s)).unlink()
    good = _campaign(tmp_path / "good", stats={"action": {"mean": [1, 2]}})
    kept = dc.read_lerobot([bad, good], session=test_session, missing="keep")
    with pytest.raises(ValueError, match="Missing frames") as exc_info:
        kept.to_pytorch_lerobot()
    assert "missing='skip'" in str(exc_info.value)
    assert "issues" in str(exc_info.value)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="datachain"):
        ds = kept.to_pytorch_lerobot(missing="skip")
    assert ds.meta.tasks == {0: "pick", 1: "place"}
    np.testing.assert_array_equal(ds.meta.stats["action"]["mean"], [1, 2])
    assert "Skipped 3 incomplete episodes" in caplog.text
    assert "'missing_frames': 3" in caplog.text

    # Empty selection & incompatible campaign fps/features.
    with pytest.raises(ValueError, match="without complete episodes"):
        dc.read_lerobot(good, session=test_session).filter(
            dc.C("episode_index") < 0
        ).to_pytorch_lerobot()
    other = _campaign(tmp_path / "other")
    _patch_json(other / "meta/info.json", lambda info: info.update(fps=30))
    with pytest.raises(ValueError, match="Incompatible fps"):
        dc.read_lerobot([good, other], session=test_session).to_pytorch_lerobot()

    # Unsafe cast (uint8 range), bad timestamp, missing required col, reserved name.
    root = _campaign(tmp_path / "errors")
    marker = root / "meta/info.json"
    info = json.loads(marker.read_text())
    info["features"]["dc_uid"] = {"dtype": "int64", "shape": [1]}
    marker.write_text(json.dumps(info))
    with pytest.raises(ValueError, match=r"Reserved frame feature.*dc_uid"):
        dc.read_lerobot(root, session=test_session).to_pytorch_lerobot()

    del info["features"]["dc_uid"]
    info["features"]["reward"] = {"dtype": "uint8", "shape": [1]}
    marker.write_text(json.dumps(info))
    shard0 = root / DATA.format(chunk_index=0, file_index=0)
    tbl0 = pq.read_table(shard0)
    pq.write_table(
        tbl0.set_column(
            tbl0.schema.get_field_index("reward"), "reward", pa.array([256, -1])
        ),
        shard0,
    )
    ds_cast = (
        dc.read_lerobot(root, session=test_session, update=True)
        .filter(dc.C("episode_index") == 0)
        .to_pytorch_lerobot()
    )
    with pytest.raises(ValueError, match="Cannot cast"):
        _ = ds_cast[0]

    info["features"]["reward"] = {"dtype": "int64", "shape": [1]}
    marker.write_text(json.dumps(info))
    pq.write_table(
        tbl0.set_column(
            tbl0.schema.get_field_index("timestamp"), "timestamp", [[0.0, 0.12]]
        ),
        shard0,
    )
    ds_ts = (
        dc.read_lerobot(root, session=test_session, update=True)
        .filter(dc.C("episode_index") == 0)
        .to_pytorch_lerobot()
    )
    with pytest.raises(ValueError, match="tolerance_s"):
        _ = ds_ts[0]

    pq.write_table(tbl0.drop(["observation.state"]), shard0)
    ds_missing = (
        dc.read_lerobot(root, session=test_session, update=True)
        .filter(dc.C("episode_index") == 0)
        .to_pytorch_lerobot()
    )
    with pytest.raises(ValueError, match=r"Missing frame features.*observation\.state"):
        _ = ds_missing[0]


def test_snapshot_conflicts_and_mixed_singleton_shapes(tmp_path, test_session):
    # Conflicting snapshots of the same URI (changed stats.json / tasks.parquet) fail.
    snap = _campaign(tmp_path / "snap", stats={"action": {"mean": [1, 2]}})
    c1 = dc.read_lerobot(snap, session=test_session).save("snap_v1")
    (snap / "meta/stats.json").write_text(json.dumps({"action": {"mean": [7, 8]}}))
    c_stats = dc.read_lerobot(snap, session=test_session, update=True)
    with pytest.raises(ValueError, match=r"Conflicting snapshots.*stats_file"):
        c1.union(c_stats).to_pytorch_lerobot()

    pq.write_table(
        pa.table({"task": ["wash", "place"], "task_index": [0, 1]}),
        snap / "meta/tasks.parquet",
    )
    c2 = dc.read_lerobot(snap, session=test_session, update=True)
    with pytest.raises(ValueError, match=r"Conflicting snapshots.*tasks_file"):
        c1.union(c2).to_pytorch_lerobot()

    # Absent tasks.parquet with episode task string and multiple task_index values.
    (snap / "meta/tasks.parquet").unlink()
    ep_meta = snap / "meta/episodes/chunk-000/file-000.parquet"
    ep_tbl = pq.read_table(ep_meta)
    pq.write_table(ep_tbl.append_column("task", [["pick", "pick", "pick"]]), ep_meta)
    ds_mt = (
        dc.read_lerobot(snap, session=test_session, update=True)
        .filter(dc.C("episode_index") == 0)
        .to_pytorch_lerobot()
    )
    with pytest.raises(ValueError, match="Multiple task_index"):
        _ = ds_mt[0]

    # Malformed stats.json raises TypeError instead of AttributeError.
    (snap / "meta/stats.json").write_text(json.dumps({"action": None}))
    with pytest.raises(TypeError, match="Invalid stats entry"):
        dc.read_lerobot(snap, session=test_session, update=True).to_pytorch_lerobot()

    # Mixed scalar () and list [1] batch cleanly across shards: optional metadata
    # squeezes to (B,), while non-metadata [1] features normalize to (B, 1).
    mixed = _campaign(tmp_path / "mixed")
    s1 = mixed / DATA.format(chunk_index=0, file_index=1)
    t1 = pq.read_table(s1)
    t1 = t1.set_column(
        t1.schema.get_field_index("frame_index"),
        "frame_index",
        pa.array([[v] for v in t1["frame_index"].to_pylist()], pa.list_(pa.int64())),
    ).set_column(
        t1.schema.get_field_index("reward"),
        "reward",
        pa.array([[v] for v in t1["reward"].to_pylist()], pa.list_(pa.int64())),
    )
    pq.write_table(t1, s1)
    ds_mix = (
        dc.read_lerobot(mixed, session=test_session)
        .order_by("episode_index")
        .to_pytorch_lerobot()
    )
    batch = next(iter(torch.utils.data.DataLoader(ds_mix, batch_size=6)))
    assert batch["frame_index"].shape == (6,)
    assert batch["frame_index"].tolist() == [0, 1, 0, 1, 0, 1]
    assert batch["observation.state"].shape == (6, 1)
    assert batch["reward"].shape == (6, 1)
    assert batch["reward"].tolist() == [[i] for i in range(6)]


def test_columns_extension_array_casting_and_metadata():
    from datachain.lib.lerobot_common import _columns

    class _Array2DType(pa.ExtensionType):
        def __init__(self):
            super().__init__(pa.list_(pa.list_(pa.float32())), "test.array2d")

        def __arrow_ext_serialize__(self):
            return b""

        @classmethod
        def __arrow_ext_deserialize__(cls, storage_type, serialized):
            return cls()

    storage = pa.array(
        [[[1.0, 2.0], [3.0, 4.0]]], type=pa.list_(pa.list_(pa.float32()))
    )
    ext = pa.ExtensionArray.from_storage(_Array2DType(), storage)
    cols = _columns(
        pa.table(
            {
                "mat": ext,
                "flag": pa.array([0]),
                "dof1_list": pa.array([[1.5]], pa.list_(pa.float32())),
                "dof1_fixed": pa.array([[2.5]], pa.list_(pa.float32(), 1)),
                "timestamp": pa.array([[0.0]], pa.list_(pa.float32())),
            }
        ),
        {
            "mat": {"dtype": "float32", "shape": [2, 2]},
            "flag": {"dtype": "bool", "shape": [1]},
            "dof1_list": {"dtype": "float32", "shape": [1]},
            "dof1_fixed": {"dtype": "float32", "shape": [1]},
            "timestamp": {"dtype": "float32", "shape": [1]},
        },
    )
    assert cols["mat"].shape == (1, 2, 2)
    assert cols["flag"].dtype == np.bool_ and cols["flag"].shape == (1, 1)
    assert cols["flag"].tolist() == [[False]]
    assert cols["dof1_list"].shape == (1, 1)
    assert cols["dof1_fixed"].shape == (1, 1)
    assert cols["timestamp"].shape == (1,)

    with pytest.raises(ValueError, match="Expected boolean"):
        _columns(pa.table({"f": [2]}), {"f": {"dtype": "bool", "shape": [1]}})
    with pytest.raises(ValueError, match="without nulls"):
        _columns(
            pa.table({"f": pa.array([1.0, None], pa.float32())}),
            {"f": {"dtype": "float32", "shape": [1]}},
        )
    with pytest.raises(ValueError, match="Overflow"):
        _columns(
            pa.table({"f": pa.array([1e40], pa.float64())}),
            {"f": {"dtype": "float32", "shape": [1]}},
        )
    with pytest.raises(ValueError, match="Null or ragged"):
        _columns(
            pa.table({"f": pa.array([[1.0], [1.0, 2.0]], pa.list_(pa.float32()))}),
            {"f": {"dtype": "float32", "shape": [2]}},
        )
    with pytest.raises(ValueError, match="Unexpected shape"):
        _columns(
            pa.table({"f": pa.array([[1.0, 2.0]], pa.list_(pa.float32()))}),
            {"f": {"dtype": "float32", "shape": [3]}},
        )
    with pytest.raises(ValueError, match="Invalid metadata column"):
        _columns(pa.table({"timestamp": ["0.0", "0.1"]}), {})


def test_error_paths_and_video_fragment_guards(tmp_path, test_session):
    with pytest.raises(ValueError, match="LeRobot episode columns"):
        dc.read_values(x=[1], session=test_session).to_pytorch_lerobot()

    left = _campaign(tmp_path / "a")
    right = _campaign(tmp_path / "b")
    info_path = right / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["features"]["action"]["shape"] = [3]
    info_path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="Incompatible features"):
        dc.read_lerobot([left, right], session=test_session).to_pytorch_lerobot()

    chain = dc.read_lerobot(left, session=test_session)
    with pytest.raises(ValueError, match="tolerance_s"):
        chain.to_pytorch_lerobot(tolerance_s=-1.0)
    with pytest.raises(ValueError, match="must be finite"):
        chain.to_pytorch_lerobot(delta_timestamps={"action": [float("nan")]})

    # Unknown task_index in frame parquet raises ValueError.
    s0 = left / DATA.format(chunk_index=0, file_index=0)
    t0 = pq.read_table(s0)
    pq.write_table(
        t0.set_column(
            t0.schema.get_field_index("task_index"), "task_index", pa.array([99, 99])
        ),
        s0,
    )
    ds_ti = (
        dc.read_lerobot(left, session=test_session, update=True)
        .filter(dc.C("episode_index") == 0)
        .to_pytorch_lerobot()
    )
    with pytest.raises(ValueError, match="Unknown task_index"):
        _ = ds_ti[0]

    # Video fragment start/end boundary guards.
    vroot = _campaign(tmp_path / "v", cameras=[TOP])
    _write_video(vroot / VIDEO.format(video_key=TOP, chunk_index=0, file_index=0), 4)
    ep_path = vroot / "meta/episodes/chunk-000/file-000.parquet"
    rows = pq.read_table(ep_path).to_pylist()
    rows[0][f"videos/{TOP}/from_timestamp"] = 0.20005
    rows[0][f"videos/{TOP}/to_timestamp"] = 0.4
    pq.write_table(pa.Table.from_pylist(rows), ep_path)
    ds_start = (
        dc.read_lerobot(vroot, session=test_session)
        .filter(dc.C("episode_index") == 0)
        .to_pytorch_lerobot()
    )
    with pytest.raises(ValueError, match="outside fragment"):
        _ = ds_start[0]

    # Timestamp >= frag.end fails upfront before decoding.
    rows[0][f"videos/{TOP}/from_timestamp"] = 0.0
    rows[0][f"videos/{TOP}/to_timestamp"] = 0.05
    pq.write_table(pa.Table.from_pylist(rows), ep_path)
    ds_end = (
        dc.read_lerobot(vroot, session=test_session, update=True)
        .filter(dc.C("episode_index") == 0)
        .to_pytorch_lerobot()
    )
    with pytest.raises(ValueError, match="outside video fragment"):
        _ = ds_end[1]


def test_non_seekable_video_fallback_and_corrupt_video_error(
    tmp_path, test_session, monkeypatch
):
    class _NonSeekable(io.BytesIO):
        def seekable(self):
            return False

        def seek(self, *args, **kwargs):
            raise OSError("not seekable")

    root = _campaign(tmp_path / "robot", cameras=[TOP])
    vpath = root / VIDEO.format(video_key=TOP, chunk_index=0, file_index=0)
    _write_video(vpath, 4)
    raw_mp4 = vpath.read_bytes()

    ds = (
        dc.read_lerobot(root, session=test_session)
        .filter(dc.C("episode_index") == 0)
        .to_pytorch_lerobot(delta_timestamps={TOP: [-0.1, 0.0]}, tolerance_s=0)
    )
    seekable_frame = ds[1][TOP]

    monkeypatch.setattr(
        dc.VideoFile, "open", lambda self, *args, **kwargs: _NonSeekable(raw_mp4)
    )
    sequential_frame = ds[1][TOP]
    assert torch.equal(sequential_frame, seekable_frame)

    # Corrupt video shard passes lazy construction and raises FileError on decode.
    monkeypatch.undo()
    corrupt = _campaign(tmp_path / "corrupt", cameras=[TOP])
    ds_bad = (
        dc.read_lerobot(corrupt, session=test_session)
        .filter(dc.C("episode_index") == 0)
        .to_pytorch_lerobot()
    )
    with pytest.raises(dc.FileError):
        _ = ds_bad[0]


def test_episode_lru_eviction_metadata_compat_and_missing_task(tmp_path, test_session):
    # 10 episodes (> _EPISODE_CACHE_SIZE=8) exercise LRU touch & eviction.
    root = tmp_path / "many"
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    features = {
        "action": {"dtype": "float32", "shape": [2], "names": ["x", "y"]},
        "reward": {"dtype": "int64", "shape": [1]},
    }
    (root / "meta/info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "fps": FPS,
                "robot_type": "arm",
                "total_episodes": 3,
                "features": features,
                "data_path": DATA,
                "video_path": VIDEO,
            }
        )
    )
    pq.write_table(
        pa.table({"__index_level_0__": ["pick"], "task_index": [0]}),
        root / "meta/tasks.parquet",
    )
    ep_rows = [
        {
            "episode_index": ep,
            "length": 1,
            "task_index": 0,
            "dataset_from_index": ep,
            "dataset_to_index": ep + 1,
            "data/chunk_index": 0,
            "data/file_index": 0,
        }
        for ep in range(10)
    ]
    pq.write_table(
        pa.Table.from_pylist(ep_rows), root / "meta/episodes/chunk-000/file-000.parquet"
    )
    dpath = root / DATA.format(chunk_index=0, file_index=0)
    dpath.parent.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "index": list(range(10)),
                "episode_index": list(range(10)),
                "frame_index": [0] * 10,
                "timestamp": pa.array([0.0] * 10, pa.float32()),
                "task_index": [0] * 10,
                "action": pa.array(
                    [[i, -i] for i in range(10)], pa.list_(pa.float32())
                ),
                "reward": list(range(10)),
            }
        ),
        dpath,
    )
    ds = (
        dc.read_lerobot(root, session=test_session)
        .order_by("episode_index")
        .to_pytorch_lerobot()
    )
    for ep in range(8):
        assert ds[ep]["action"].tolist() == [ep, -ep]
    _ = ds[0]  # Touch ep 0 so ep 1 & 2 are evicted next.
    assert ds[8]["action"].tolist() == [8, -8]
    assert ds[9]["action"].tolist() == [9, -9]
    assert len(ds._cache) == 8
    assert 0 in ds._cache and 1 not in ds._cache and 2 not in ds._cache
    assert ds[1]["action"].tolist() == [1, -1]

    # Non-structural feature metadata differences (e.g. codec info) remain compatible.
    left = _campaign(tmp_path / "compat_a")
    right = _campaign(tmp_path / "compat_b")
    info_path = right / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["features"]["action"]["info"] = {"source": "rig_b"}
    info_path.write_text(json.dumps(info))
    ds_compat = dc.read_lerobot(
        [left, right], session=test_session
    ).to_pytorch_lerobot()
    assert len(ds_compat) == 12

    # Missing tasks.parquet and no episode task column raises ValueError on load.
    (left / "meta/tasks.parquet").unlink()
    ds_notask = (
        dc.read_lerobot(left, session=test_session, update=True)
        .filter(dc.C("episode_index") == 0)
        .to_pytorch_lerobot()
    )
    with pytest.raises(ValueError, match="No task for episode"):
        _ = ds_notask[0]

    # Non-dict stats.json root raises TypeError.
    (left / "meta/stats.json").write_text("[]")
    with pytest.raises(TypeError, match=r"Invalid meta/stats\.json"):
        dc.read_lerobot(left, session=test_session, update=True).to_pytorch_lerobot()


def test_episode_and_camera_metadata_validation(tmp_path, test_session):
    from types import SimpleNamespace

    from datachain.lib.lerobot_common import _resolve_video_fields

    # Camera schema validation on missing videos, column alias, or field mapping.
    root = _campaign(tmp_path / "cam", cameras=[TOP])
    _write_video(root / VIDEO.format(video_key=TOP, chunk_index=0, file_index=0), 4)
    row_videos, row_source = (
        dc.read_lerobot(root, session=test_session)
        .limit(1)
        .to_list("videos", "source")[0]
    )
    with pytest.raises(ValueError, match="Missing camera columns"):
        _resolve_video_fields(row_videos, row_source, [TOP, "observation.images.wrist"])
    with pytest.raises(ValueError, match="Missing camera field mapping"):
        _resolve_video_fields(
            SimpleNamespace(), row_source, ["observation.images.wrist"]
        )

    # Non-positive fps is rejected before building the dataset.
    bad_fps = _campaign(tmp_path / "bad_fps")
    _patch_json(bad_fps / "meta/info.json", lambda info: info.update(fps=0))
    with pytest.raises(ValueError, match="positive finite fps"):
        dc.read_lerobot(bad_fps, session=test_session).to_pytorch_lerobot()

    # Null episode_index falls back to frames.episode_index, and fails if both are null.
    ds_fallback = (
        dc.read_lerobot(root, session=test_session)
        .filter(dc.C("episode_index") == 0)
        .select_except("episode_index")
        .map(episode_index=lambda: None, output=int | None)
        .to_pytorch_lerobot()
    )
    assert ds_fallback[0]["episode_index"].item() == 0

    uid, task, frames, videos, source = (
        dc.read_lerobot(root, session=test_session)
        .filter(dc.C("episode_index") == 0)
        .to_list("uid", "task", "frames", "videos", "source")[0]
    )
    with pytest.raises(ValueError, match="Invalid episode_index"):
        dc.read_values(
            uid=[uid],
            episode_index=[None],
            task=[task],
            frames=[frames.model_copy(update={"episode_index": None})],
            videos=[videos],
            source=[source],
            session=test_session,
        ).to_pytorch_lerobot()


def test_missing_policy_unified_across_frames_and_videos(
    tmp_path, test_session, caplog
):
    # Campaign 1: missing video on ALL episodes (should not pollute meta.tasks/stats).
    bad_vid = _campaign(
        tmp_path / "bad_vid",
        tasks=("ghost_vid", "ghost_vid_2"),
        cameras=[TOP],
        stats={"action": {"mean": [99, 99]}},
    )
    for s in (0, 1):
        (bad_vid / VIDEO.format(video_key=TOP, chunk_index=0, file_index=s)).unlink()

    # Campaign 2: missing data on ep 0, empty frames on ep 1, valid ep 2.
    mixed = _campaign(
        tmp_path / "mixed",
        cameras=[TOP],
        stats={"action": {"mean": [1, 2]}},
    )
    _write_video(mixed / VIDEO.format(video_key=TOP, chunk_index=0, file_index=0), 4)
    _write_video(mixed / VIDEO.format(video_key=TOP, chunk_index=0, file_index=1), 4)
    (mixed / DATA.format(chunk_index=0, file_index=0)).unlink()
    ep_meta = mixed / "meta/episodes/chunk-000/file-000.parquet"
    rows = pq.read_table(ep_meta).to_pylist()
    rows[1]["dataset_to_index"] = rows[1]["dataset_from_index"]
    rows[1]["length"] = 0
    pq.write_table(pa.Table.from_pylist(rows), ep_meta)

    kept_vid = dc.read_lerobot(bad_vid, session=test_session, missing="keep")
    with pytest.raises(ValueError, match="Missing video") as vid_exc:
        kept_vid.to_pytorch_lerobot()
    assert "missing='skip'" in str(vid_exc.value)
    assert "issues" in str(vid_exc.value)
    with pytest.raises(ValueError, match="without complete episodes"):
        kept_vid.to_pytorch_lerobot(missing="skip")

    kept_mixed = dc.read_lerobot(mixed, session=test_session, missing="keep")
    # Ep 0 has missing frames -> raises under missing='raise'.
    with pytest.raises(ValueError, match="Missing frames") as frame_exc:
        kept_mixed.to_pytorch_lerobot(missing="raise")
    assert "missing='skip'" in str(frame_exc.value)

    # Ep 1 alone has zero-length range -> read_lerobot marks frames=None -> raises.
    with pytest.raises(ValueError, match="Missing frames") as empty_exc:
        kept_mixed.filter(dc.C("episode_index") == 1).to_pytorch_lerobot()
    assert "missing='skip'" in str(empty_exc.value)
    assert "issues" in str(empty_exc.value)

    # Invalid missing policy is rejected strictly.
    for bad_policy in ("keep", "ignore", "", None):
        with pytest.raises(ValueError, match="Invalid missing policy"):
            kept_mixed.to_pytorch_lerobot(missing=bad_policy)  # type: ignore[arg-type]

    # Combined chain under missing='skip' emits ONE warning and retains only ep 2.
    combined = dc.read_lerobot(
        [bad_vid, mixed], session=test_session, missing="keep"
    ).order_by("uid")
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="datachain"):
        ds = combined.to_pytorch_lerobot(missing="skip")

    warnings_emitted = [
        rec.message
        for rec in caplog.records
        if "Skipped" in rec.message and "incomplete episodes" in rec.message
    ]
    assert len(warnings_emitted) == 1
    assert "Skipped 5 incomplete episodes" in warnings_emitted[0]
    assert "'missing_video': 3" in warnings_emitted[0]
    assert "'missing_frames': 2" in warnings_emitted[0]

    assert ds.meta.tasks == {0: "pick", 1: "place"}
    assert ds.meta.stats == {}
    assert "compute_stats=True" in caplog.text
    assert [ep.index for ep in ds.episodes] == [2]
    assert len(ds) == 2
    assert ds[0][TOP].shape == (3, 16, 16)


def test_cold_reload_videos_none_and_dropped_videos_column(
    tmp_path, test_session, monkeypatch, caplog
):
    from datachain.lib.model_store import ModelStore

    root = _campaign(tmp_path / "cold_vid", cameras=[TOP])
    _write_video(root / VIDEO.format(video_key=TOP, chunk_index=0, file_index=0), 4)
    _write_video(root / VIDEO.format(video_key=TOP, chunk_index=0, file_index=1), 4)

    chain = dc.read_lerobot(root, session=test_session).order_by("episode_index")
    videos_type = chain.schema["videos"]

    # Dropping the videos column on a camera dataset is always a schema error.
    with pytest.raises(ValueError, match="Missing videos column"):
        chain.select_except("videos").to_pytorch_lerobot(missing="skip")

    # Save a dataset where episode 0 has videos=None, then evict the dynamic model
    # from ModelStore to simulate cold reload in a fresh process.
    rows = chain.to_list("uid", "episode_index", "task", "frames", "videos", "source")
    dc.read_values(
        uid=[r[0] for r in rows],
        episode_index=[r[1] for r in rows],
        task=[r[2] for r in rows],
        frames=[r[3] for r in rows],
        videos=[None if r[1] == 0 else r[4] for r in rows],
        source=[r[5] for r in rows],
        session=test_session,
    ).save("cold_videos_none")
    monkeypatch.delitem(ModelStore.store, videos_type.__name__, raising=False)

    reloaded = dc.read_dataset("cold_videos_none", session=test_session).order_by(
        "episode_index"
    )
    assert not hasattr(reloaded.schema["videos"], "_model_fields_by_aliases")
    with pytest.raises(ValueError, match="Missing video"):
        reloaded.to_pytorch_lerobot(missing="raise")

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="datachain"):
        ds = reloaded.to_pytorch_lerobot(missing="skip")
    assert [ep.index for ep in ds.episodes] == [1, 2]
    assert "'missing_video': 1" in caplog.text
    assert ds[0][TOP].shape == (3, 16, 16)


def test_float32_video_fragment_bounds(tmp_path, test_session):
    root = _campaign(tmp_path / "f32_vid", cameras=[TOP])
    _write_video(root / VIDEO.format(video_key=TOP, chunk_index=0, file_index=0), 4)
    _write_video(root / VIDEO.format(video_key=TOP, chunk_index=0, file_index=1), 4)

    shard = root / "meta/episodes/chunk-000/file-000.parquet"
    tbl = pq.read_table(shard)
    # float32(0.2) == 0.20000000298023224 (> 0.2 + 1e-9); frame 0 at pts=0.2 must load.
    tbl = tbl.set_column(
        tbl.schema.get_field_index(f"videos/{TOP}/from_timestamp"),
        f"videos/{TOP}/from_timestamp",
        pa.array([0.0, 0.0, 0.2], type=pa.float32()),
    ).set_column(
        tbl.schema.get_field_index(f"videos/{TOP}/to_timestamp"),
        f"videos/{TOP}/to_timestamp",
        pa.array([0.2, 0.2, 0.4], type=pa.float32()),
    )
    pq.write_table(tbl, shard)

    chain = dc.read_lerobot(root, session=test_session).order_by("episode_index")
    ds = chain.filter(dc.C("episode_index") == 2).to_pytorch_lerobot(tolerance_s=0)
    assert ds[0][TOP].shape == (3, 16, 16)
    np.testing.assert_allclose(ds[0][TOP].mean() * 255, 40, atol=4)
    np.testing.assert_allclose(ds[1][TOP].mean() * 255, 60, atol=4)

    # float32 to_timestamp=0.20000000298 must still block next-episode pts=0.2 leakage.
    data0 = root / DATA.format(chunk_index=0, file_index=0)
    tbl0 = pq.read_table(data0)
    pq.write_table(
        tbl0.set_column(
            tbl0.schema.get_field_index("timestamp"),
            "timestamp",
            pa.array([0.09995, 0.19995], pa.float32()),
        ),
        data0,
    )
    ds0 = (
        dc.read_lerobot(root, session=test_session, update=True)
        .filter(dc.C("episode_index") == 0)
        .to_pytorch_lerobot()
    )
    with pytest.raises(ValueError, match=r"outside fragment|tolerance_s"):
        _ = ds0[1]

    # Large timestamps where float32 ULP (~7.6e-6 at t=100.3) exceeds tol=1e-6:
    # float32(100.3) == 100.30000305175781 (rounds up),
    # float32(100.2) == 100.19999694824219 (rounds down).
    av = pytest.importorskip("av")
    long_root = _campaign(tmp_path / "f32_long", cameras=[TOP])
    long_vid = long_root / VIDEO.format(video_key=TOP, chunk_index=0, file_index=0)
    with av.open(str(long_vid), "w") as container:
        stream = container.add_stream("mpeg4", rate=FPS)
        stream.codec_context.width = stream.codec_context.height = 16
        stream.codec_context.pix_fmt = "yuv420p"
        for i in range(1006):
            val = (i % 10) * 20
            img = np.full((16, 16, 3), val, dtype=np.uint8)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(img, "rgb24")))
        container.mux(stream.encode())
    (long_root / VIDEO.format(video_key=TOP, chunk_index=0, file_index=1)).write_bytes(
        long_vid.read_bytes()
    )

    long_shard = long_root / "meta/episodes/chunk-000/file-000.parquet"
    ltbl = pq.read_table(long_shard)
    ltbl = ltbl.set_column(
        ltbl.schema.get_field_index(f"videos/{TOP}/from_timestamp"),
        f"videos/{TOP}/from_timestamp",
        pa.array([100.0, 100.2, 100.3], type=pa.float32()),
    ).set_column(
        ltbl.schema.get_field_index(f"videos/{TOP}/to_timestamp"),
        f"videos/{TOP}/to_timestamp",
        pa.array([100.3, 100.4, 100.5], type=pa.float32()),
    )
    pq.write_table(ltbl, long_shard)

    long_chain = dc.read_lerobot(long_root, session=test_session).order_by(
        "episode_index"
    )
    # Ep 2 starts at float32(100.3) (rounds up > 100.3): must accept pts=100.3 at tol=0.
    ds_100_3 = long_chain.filter(dc.C("episode_index") == 2).to_pytorch_lerobot(
        tolerance_s=0
    )
    np.testing.assert_allclose(ds_100_3[0][TOP].mean() * 255, 60, atol=4)
    np.testing.assert_allclose(ds_100_3[1][TOP].mean() * 255, 80, atol=4)

    # Ep 1 starts at float32(100.2) (rounds down): must accept pts=100.2 at tol=0.
    ds_100_2 = long_chain.filter(dc.C("episode_index") == 1).to_pytorch_lerobot(
        tolerance_s=0
    )
    np.testing.assert_allclose(ds_100_2[0][TOP].mean() * 255, 40, atol=4)
    np.testing.assert_allclose(ds_100_2[1][TOP].mean() * 255, 60, atol=4)

    # Ep 0 is [100.0, float32(100.3)): relative ts 0.2999995 must NOT leak pts=100.3
    # at either tolerance_s=0 or default tolerance_s=1e-4.
    long_data0 = long_root / DATA.format(chunk_index=0, file_index=0)
    ltbl0 = pq.read_table(long_data0)
    pq.write_table(
        ltbl0.set_column(
            ltbl0.schema.get_field_index("timestamp"),
            "timestamp",
            pa.array([0.1999995, 0.2999995], pa.float64()),
        ),
        long_data0,
    )
    ep0_chain = dc.read_lerobot(long_root, session=test_session, update=True).filter(
        dc.C("episode_index") == 0
    )
    for tol in (0, 1e-4):
        ds_leak = ep0_chain.to_pytorch_lerobot(tolerance_s=tol)
        with pytest.raises(ValueError, match=r"outside fragment|tolerance_s"):
            _ = ds_leak[1]


def _check_stats(summary, indices):
    expected = _action_stats(indices)
    assert summary.keys() == expected.keys()
    for key, values in expected.items():
        np.testing.assert_allclose(summary[key], values)
    assert summary["count"].dtype == np.int64


@pytest.mark.parametrize("multi", [False, True])
def test_v21_filtered_stats_without_frame_reads(tmp_path, test_session, mocker, multi):
    roots = [_v2_campaign(tmp_path / "a")]
    expected = [5, 6, 7]
    if multi:
        roots.append(_v2_campaign(tmp_path / "b", base=100))
        expected += [105, 106, 107]
    opened = mocker.spy(Client, "open_object")
    ds = (
        dc.read_lerobot(roots, session=test_session)
        .filter(dc.C("length") == 3)
        .to_pytorch_lerobot()
    )
    _check_stats(ds.meta.stats["action"], expected)
    assert all("data" not in c.args[1].path.split("/") for c in opened.call_args_list)
    assert ds[0]["task"] == "fold"


def test_v3_campaign_and_filtered_stats(tmp_path, test_session, caplog):
    roots = []
    for base in (0, 100):
        x = np.arange(6) + base
        roots.append(
            _campaign(
                tmp_path / str(base),
                base=base,
                stats={"action": _action_stats(x)},
            )
        )
    chain = dc.read_lerobot(roots, session=test_session)
    _check_stats(
        chain.to_pytorch_lerobot().meta.stats["action"], [*range(6), *range(100, 106)]
    )
    subset = chain.filter(dc.C("episode_index") == 1)
    assert subset.to_pytorch_lerobot().meta.stats == {}
    assert "compute_stats=True" in caplog.text
    stats = subset.to_pytorch_lerobot(compute_stats=True).meta.stats
    assert set(stats) == {"action", "reward", "observation.state"}
    _check_stats(stats["action"], [2, 3, 102, 103])


def test_mixed_version_filtered_training(tmp_path, test_session):
    v2 = _v2_campaign(tmp_path / "a")
    v3 = _campaign(tmp_path / "b", base=20)
    chain = (
        dc.read_lerobot([v2, v3], session=test_session)
        .filter(dc.C("episode_index") == 1)
        .order_by("uid")
    )
    assert chain.to_list("result", "dataset_from_index") == [("ok", None), (None, 2)]
    ds = chain.to_pytorch_lerobot(compute_stats=True)
    assert [sample["action"][0].item() for sample in ds] == [5, 6, 7, 22, 23]
    _check_stats(ds.meta.stats["action"], [5, 6, 7, 22, 23])


@pytest.mark.parametrize(
    "row",
    [
        [],
        {"stats": {}},
        {"episode_index": 0, "stats": []},
        {"episode_index": 0, "stats": {"action": {}}},
    ],
)
def test_malformed_episode_stats(tmp_path, test_session, row, caplog):
    root = _v2_campaign(tmp_path / "a")
    (root / "meta/episodes_stats.jsonl").write_text(json.dumps(row))
    assert (
        dc.read_lerobot(root, session=test_session).to_pytorch_lerobot().meta.stats
        == {}
    )
    assert "Invalid episode stats" in caplog.text


def test_missing_episode_stats_never_use_filtered_campaign_stats(
    tmp_path, test_session, caplog
):
    root = _v2_campaign(tmp_path / "campaign")
    path = root / "meta/episodes_stats.jsonl"
    first = path.read_text().splitlines()[0]
    path.write_text(first)
    (root / "meta/stats.json").write_text(json.dumps({"action": {"mean": [0, 0]}}))
    ds = (
        dc.read_lerobot(root, session=test_session)
        .filter(dc.C("episode_index") == 1)
        .to_pytorch_lerobot()
    )
    assert ds.meta.stats == {}
    assert "episodes_stats.jsonl is missing stats for 1 retained episode" in caplog.text
    assert "compute_stats=True" in caplog.text


@pytest.mark.parametrize(
    "episodes_stats", [None, "\n{invalid"], ids=["absent", "malformed"]
)
def test_v20_campaign_stats(tmp_path, test_session, caplog, episodes_stats):
    root = _v2_campaign(tmp_path / "campaign", version="v2.0")
    if episodes_stats is not None:
        (root / "meta/episodes_stats.jsonl").write_text(episodes_stats)
    chain = dc.read_lerobot(root, session=test_session)
    _check_stats(chain.to_pytorch_lerobot().meta.stats["action"], [0, 1, 5, 6, 7])
    if episodes_stats is not None:
        assert "episodes_stats.jsonl at line 2" in caplog.text
    assert (
        chain.filter(dc.C("episode_index") == 1).to_pytorch_lerobot().meta.stats == {}
    )


@pytest.mark.parametrize(
    ("filename", "attr"),
    [
        ("episodes_stats.jsonl", "episodes_stats_file"),
        ("modality.json", "modality_file"),
    ],
)
def test_conflicting_v21_metadata_snapshots(tmp_path, test_session, filename, attr):
    root = _v2_campaign(tmp_path / "campaign")
    first = dc.read_lerobot(root, session=test_session)
    path = root / "meta" / filename
    path.write_text(path.read_text() + "\n")
    second = dc.read_lerobot(root, session=test_session, update=True)
    with pytest.raises(ValueError, match=f"different {attr}"):
        first.union(second).to_pytorch_lerobot()


def test_mixed_campaign_metadata_stats(tmp_path, test_session, mocker):
    x = np.arange(6) + 20
    roots = [
        _v2_campaign(tmp_path / "v2"),
        _campaign(
            tmp_path / "v3",
            base=20,
            stats={"action": _action_stats(x)},
        ),
    ]
    opened = mocker.spy(Client, "open_object")
    ds = dc.read_lerobot(roots, session=test_session).to_pytorch_lerobot()
    _check_stats(ds.meta.stats["action"], [0, 1, 5, 6, 7, *x])
    assert all("data" not in c.args[1].path.split("/") for c in opened.call_args_list)


def test_identical_mergeable_campaign_stats(tmp_path, test_session, caplog):
    x = np.arange(6)
    stats = {
        "action": {
            **_action_stats(x),
            "q01": [0, -5],
            "q99": [5, 0],
        },
        "reward": {"mean": [2.5]},
    }
    roots = [_campaign(tmp_path / name, stats=stats) for name in ("a", "b")]
    ds = dc.read_lerobot(roots, session=test_session).to_pytorch_lerobot()
    assert set(ds.meta.stats) == {"action"}
    _check_stats(ds.meta.stats["action"], [*x, *x])
    assert "q01" in caplog.text and "q99" in caplog.text


def test_filtered_episode_stats_common_features(tmp_path, test_session, caplog):
    roots = [_v2_campaign(tmp_path / name) for name in ("a", "b")]
    pixels = np.arange(9).reshape(3, 3, 1, 1)

    def patch_stats(rows, i):
        rows[0]["stats"] = "unused"
        rows[1]["stats"]["camera"] = _numpy_stats(pixels + i)
        if i:
            del rows[1]["stats"]["action"]

    for i, root in enumerate(roots):
        _patch_json(
            root / "meta/info.json",
            lambda info: info["features"].update(
                camera={"dtype": "image", "shape": [16, 16, 3]}
            ),
        )
        _patch_jsonl(
            root / "meta/episodes_stats.jsonl", lambda rows, i=i: patch_stats(rows, i)
        )
    ds = (
        dc.read_lerobot(roots, session=test_session)
        .filter(dc.C("episode_index") == 1)
        .to_pytorch_lerobot()
    )
    assert set(ds.meta.stats) == {"camera"}
    for key, values in _numpy_stats(np.concatenate((pixels, pixels + 1))).items():
        np.testing.assert_allclose(ds.meta.stats["camera"][key], values)
    assert "Dropped" in caplog.text and "action" in caplog.text


def test_no_matching_episode_stats(tmp_path, test_session, caplog):
    root = _v2_campaign(tmp_path / "v2")
    path = root / "meta/episodes_stats.jsonl"
    path.write_text(path.read_text().replace('"action"', '"unavailable"'))
    assert (
        dc.read_lerobot(root, session=test_session).to_pytorch_lerobot().meta.stats
        == {}
    )
    assert "No matching feature stats" in caplog.text


def test_optional_meta_stats_with_missing_shard_columns(tmp_path, test_session):
    root = _v2_campaign(tmp_path / "v2")
    _patch_json(
        root / "meta/info.json",
        lambda info: info["features"].update(
            frame_index={"dtype": "int64", "shape": [1]},
            timestamp={"dtype": "float32", "shape": [1]},
        ),
    )
    first = root / V2_DATA.format(episode_chunk=0, episode_index=0)
    table = pq.read_table(first).drop(["frame_index", "timestamp"])
    pq.write_table(
        table.append_column("frame_index", pa.array([7, 8])).append_column(
            "timestamp", pa.array([1.0, 1.1])
        ),
        first,
    )
    second = root / V2_DATA.format(episode_chunk=1, episode_index=1)
    pq.write_table(pq.read_table(second).drop(["frame_index", "timestamp"]), second)

    ds = dc.read_lerobot(root, session=test_session).to_pytorch_lerobot(
        compute_stats=True
    )
    for summary in ds.meta.stats.values():
        np.testing.assert_array_equal(summary["count"], [5])
    expected = {
        "frame_index": np.array([7, 8, 0, 1, 2]),
        "timestamp": np.array([1.0, 1.1, 0, 1 / FPS, 2 / FPS], dtype=np.float32),
    }
    for key, values in expected.items():
        summary = ds.meta.stats[key]
        assert all(value.shape == (1,) for value in summary.values())
        for field, result in _numpy_stats(
            values.astype(np.float64).reshape(-1, 1)
        ).items():
            np.testing.assert_allclose(summary[field], result, rtol=1e-14)


def test_missing_total_episodes_skips_unverified_campaign_stats(
    tmp_path, test_session, caplog
):
    x = np.arange(6)
    root = _campaign(tmp_path / "partial", stats={"action": _action_stats(x)})
    _patch_json(root / "meta/info.json", lambda info: info.pop("total_episodes", None))
    chain = dc.read_lerobot(root, session=test_session)
    sources = chain.to_values("source")
    assert all(s.total_episodes is None for s in sources)
    ds = chain.to_pytorch_lerobot()
    assert ds.meta.stats == {}
    assert "Cannot verify full campaign coverage" in caplog.text


@pytest.mark.parametrize("compute_stats", [False, True])
def test_video_only_id_only_parquet_preserves_episode_lengths(
    tmp_path, test_session, compute_stats
):
    import av

    root = tmp_path / f"video_only_{compute_stats}"
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    video_path = root / "videos/observation.images.top/chunk-000/file-000.mp4"
    video_path.parent.mkdir(parents=True)
    with av.open(str(video_path), "w") as container:
        stream = container.add_stream("libx264", rate=FPS)
        stream.codec_context.width = stream.codec_context.height = 16
        stream.codec_context.pix_fmt = "yuv420p"
        for i in range(5):
            arr = np.full((16, 16, 3), 20 + i * 10, dtype=np.uint8)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(arr, "rgb24")))
        container.mux(stream.encode())

    features = {
        "observation.images.top": {"dtype": "video", "shape": [16, 16, 3]},
        "timestamp": {"dtype": "float32", "shape": [1]},
        "frame_index": {"dtype": "int64", "shape": [1]},
        "index": {"dtype": "int64", "shape": [1]},
        "episode_index": {"dtype": "int64", "shape": [1]},
    }
    info = {
        "codebase_version": "v3.0",
        "fps": FPS,
        "total_episodes": 2,
        "total_frames": 5,
        "data_path": DATA,
        "video_path": VIDEO,
        "features": features,
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    pq.write_table(
        pa.table({"index": [0, 1, 2, 3, 4], "episode_index": [0, 0, 1, 1, 1]}),
        root / "data/chunk-000/file-000.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "episode_index": [0, 1],
                "length": [2, 3],
                "tasks": [["t0"], ["t0"]],
                "data/chunk_index": [0, 0],
                "data/file_index": [0, 0],
                "dataset_from_index": [0, 2],
                "dataset_to_index": [2, 5],
                "videos/observation.images.top/chunk_index": [0, 0],
                "videos/observation.images.top/file_index": [0, 0],
                "videos/observation.images.top/from_timestamp": [0.0, 2 / FPS],
                "videos/observation.images.top/to_timestamp": [2 / FPS, 5 / FPS],
            }
        ),
        root / "meta/episodes/chunk-000/file-000.parquet",
    )

    chain = dc.read_lerobot(root, session=test_session)
    for reverse in (False, True):
        ds = chain.to_pytorch_lerobot(compute_stats=compute_stats)
        assert len(ds) == 5
        indices = [4, 3, 2, 1, 0] if reverse else [0, 1, 2, 3, 4]
        items = {i: ds[i] for i in indices}
        assert [int(items[i]["episode_index"]) for i in range(5)] == [0, 0, 1, 1, 1]
        assert [int(items[i]["frame_index"]) for i in range(5)] == [0, 1, 0, 1, 2]
        assert [int(items[i]["index"]) for i in range(5)] == [0, 1, 2, 3, 4]
        if compute_stats:
            np.testing.assert_array_equal(ds.meta.stats["frame_index"]["count"], [5])
            np.testing.assert_array_equal(ds.meta.stats["timestamp"]["count"], [5])
