import io
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

import datachain as dc
from datachain.client.fsspec import Client
from tests.func.test_read_lerobot import FPS, TOP, _write_video
from tests.unit.test_read_lerobot import DATA, VIDEO, _info, _shard

torch = pytest.importorskip("torch")


def _campaign(root, tasks=("pick", "place"), base=0, cameras=(), stats=None):
    _info(root, cameras)
    _shard(root, 0, [(0, 0, True), (1, 1, False), (2, 1, True)], cameras)
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["fps"] = FPS
    info["features"].update(
        {
            "action": {"dtype": "float32", "shape": [2], "names": ["x", "y"]},
            "reward": {"dtype": "int64", "shape": [1]},
            "observation.state": {"dtype": "float32", "shape": [1]},
        }
    )
    for key in cameras:
        info["features"][key]["shape"] = [16, 16, 3]
    info_path.write_text(json.dumps(info))
    pq.write_table(
        pa.table({"__index_level_0__": tasks, "task_index": [0, 1]}),
        root / "meta/tasks.parquet",
    )
    if stats is not None:
        (root / "meta/stats.json").write_text(json.dumps(stats))
    for shard, indices in enumerate(([0, 1], [2, 3, 4, 5])):
        values = [i + base for i in indices]
        table = pa.table(
            {
                "index": indices,
                "frame_index": [i % 2 for i in indices],
                "timestamp": pa.array([(i % 2) / FPS for i in indices], pa.float32()),
                "task_index": [i % 2 for i in indices],
                "action": pa.array([[x, -x] for x in values], pa.list_(pa.float32())),
                "observation.state": pa.array(
                    [[2 * x] for x in values], pa.list_(pa.float32())
                ),
                "reward": values,
            }
        )
        pq.write_table(
            table, root / DATA.format(chunk_index=0, file_index=shard), row_group_size=3
        )
    return root


def test_multicampaign_frames_tasks_dataloader(tmp_path, test_session):
    left = _campaign(tmp_path / "a")
    right = _campaign(tmp_path / "b", ("place", "wash"), 100)
    shard = right / DATA.format(chunk_index=0, file_index=0)
    pq.write_table(pq.read_table(shard).append_column("extra", [[3, 4]]), shard)
    chain = dc.read_lerobot([right, left], session=test_session).save("episodes")
    ds = chain.order_by("uid").to_lerobot()
    assert isinstance(ds, torch.utils.data.Dataset)
    assert (
        ds.meta.features
        == json.loads((left / "meta/info.json").read_text())["features"]
    )
    assert ds.meta.fps == FPS and ds.meta.camera_keys == []
    assert ds.meta.tasks == {0: "pick", 1: "place", 2: "wash"}
    assert len(ds) == 12
    assert {"index", "episode_index", "task_index", "extra"}.isdisjoint(ds.meta.stats)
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
        assert item["action"].dtype == torch.float32
        assert item["action"].tolist() == [base + local, -(base + local)]
    assert ds[-1]["dc_uid"] == f"{right.as_uri()}:2"
    with pytest.raises(IndexError):
        _ = ds[len(ds)]
    batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=8)))
    assert batch["action"].shape == (8, 2)
    assert batch["task_index"].tolist() == [0, 1, 0, 1, 0, 1, 1, 2]
    (frames,) = chain.filter(dc.C("uid") == batch["dc_uid"][0]).to_values("frames")
    assert frames.file.get_fs_path() == str(
        left / DATA.format(chunk_index=0, file_index=0)
    )


def _worker_actions(items):
    return [(item["dc_uid"], item["action"].tolist()) for item in items]


def test_spawned_worker_reads_frames(tmp_path, test_session, monkeypatch):
    root = _campaign(tmp_path / "robot")
    chain = dc.read_lerobot(root, session=test_session).order_by("episode_index")
    catalog = chain.session.catalog
    source = root.as_uri()
    monkeypatch.setitem(catalog.source_client_configs, source, {"auto_mkdir": True})
    unused = {"callback": lambda: None}
    monkeypatch.setitem(catalog.source_client_configs, "s3://unused", unused)
    ds = chain.to_lerobot()
    assert ds._file_catalog.source_client_configs == {source: {"auto_mkdir": True}}
    assert catalog.source_client_configs["s3://unused"] is unused
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=2,
        num_workers=1,
        multiprocessing_context="spawn",
        collate_fn=_worker_actions,
    )
    batches = list(loader)
    assert batches[-1] == [
        (f"{root.as_uri()}:2", [4, -4]),
        (f"{root.as_uri()}:2", [5, -5]),
    ]


def test_filtered_recompute_without_video(tmp_path, test_session, mocker):
    visual = {"mean": [[[0.5]]], "q01": [[[0.1]]]}
    root = _campaign(
        tmp_path / "robot",
        cameras=[TOP],
        stats={TOP: visual, "action": {"mean": [999]}},
    )
    opened = mocker.spy(Client, "open_object")
    download = mocker.spy(Client, "_download")
    chain = dc.read_lerobot(root, session=test_session)
    ds = chain.filter(dc.C("episode_index") == 2).to_lerobot()
    assert all(not c.args[1].path.endswith(".mp4") for c in opened.call_args_list)
    download.assert_not_called()
    assert ds.meta.camera_keys == [TOP]
    assert ds.meta.stats[TOP] == visual
    expected = {
        "mean": [4.5, -4.5],
        "std": [0.5, 0.5],
        "min": [4, -5],
        "max": [5, -4],
        "q01": [4.01, -4.99],
        "q10": [4.1, -4.9],
        "q50": [4.5, -4.5],
        "q90": [4.9, -4.1],
        "q99": [4.99, -4.01],
        "count": [2],
    }
    for field, value in expected.items():
        assert isinstance(ds.meta.stats["action"][field], np.ndarray)
        assert ds.meta.stats["action"][field] == pytest.approx(value)
    assert ds.meta.stats["observation.state"]["q01"] == pytest.approx([8.02])
    assert ds.meta.stats["reward"]["q99"] == pytest.approx([4.99])


def test_inline_images_and_episode_metadata_fallback(tmp_path, test_session, mocker):
    key = "observation.images.still"
    visual_stats = {"mean": [[[0.5]]]}
    root = _campaign(tmp_path / "robot", cameras=[TOP], stats={key: visual_stats})
    (root / VIDEO.format(video_key=TOP, chunk_index=0, file_index=0)).unlink()
    marker = root / "meta/info.json"
    info = json.loads(marker.read_text())
    info["features"][key] = {"dtype": "image", "shape": [2, 3, 3]}
    marker.write_text(json.dumps(info))
    data = root / DATA.format(chunk_index=0, file_index=0)
    buffer = io.BytesIO()
    Image.new("RGB", (3, 2), color="red").save(buffer, format="PNG")
    pixels = pa.array(
        [{"bytes": None, "path": "still.png"}, {"bytes": buffer.getvalue()}]
    )
    table = pq.read_table(data).drop(["timestamp", "frame_index", "task_index"])
    pq.write_table(table.append_column(key, pixels), data)
    read = mocker.spy(pq.ParquetFile, "read")
    ds = (
        dc.read_lerobot(root, session=test_session)
        .filter(dc.C("episode_index") == 0)
        .to_lerobot()
    )
    assert any("action" in c.kwargs.get("columns", []) for c in read.call_args_list)
    assert all(key not in c.kwargs["columns"] for c in read.call_args_list)
    assert ds.meta.camera_keys == sorted([TOP, key])
    with pytest.raises(ValueError, match="embedded bytes"):
        _ = ds[0]
    assert ds.meta.stats[key] == visual_stats
    frame = ds[1]
    assert (frame["task"], frame["task_index"]) == ("pick", 0)
    assert (frame["frame_index"], frame["timestamp"]) == (1, 1 / FPS)
    assert frame[key].shape == (3, 2, 3)
    assert frame[key][:, 0, 0].tolist() == [1.0, 0.0, 0.0]


def test_source_and_merge(tmp_path, test_session, mocker):
    left_stats = {
        "action": {
            "mean": [1, 3],
            "std": [1, 2],
            "min": [0, 1],
            "max": [2, 5],
            "count": [2],
        }
    }
    right_stats = {
        "action": {
            "mean": [4, 8],
            "std": [0, 0],
            "min": [4, 8],
            "max": [4, 8],
            "count": [1],
        }
    }
    left = _campaign(tmp_path / "a", stats=left_stats)
    right = _campaign(tmp_path / "b", stats=right_stats)
    chain = dc.read_lerobot([left, right], session=test_session)
    source = chain.filter(dc.C("source_name") == "a").to_lerobot(stats="source")
    for field, expected in left_stats["action"].items():
        assert isinstance(source.meta.stats["action"][field], np.ndarray)
        np.testing.assert_array_equal(source.meta.stats["action"][field], expected)
    with pytest.raises(ValueError, match="Incompatible source stats"):
        chain.to_lerobot(stats="source")
    read = mocker.spy(pq.ParquetFile, "read")
    groups = mocker.spy(pq.ParquetFile, "read_row_groups")
    pooled = chain.to_lerobot(stats="merge").meta.stats["action"]
    read.assert_not_called()
    groups.assert_not_called()
    raw = np.array([[0, 1], [2, 5], [4, 8]])
    assert pooled["count"] == [3]
    for key in ("mean", "std", "min", "max"):
        np.testing.assert_allclose(pooled[key], getattr(raw, key)(axis=0))


@pytest.mark.parametrize("q", ["q01", "q99"])
def test_source_quantiles(tmp_path, test_session, q):
    stats = {"action": {q: [0.1]}}
    roots = [_campaign(tmp_path / name, stats=stats) for name in ("a", "b")]
    chain = dc.read_lerobot(roots, session=test_session)
    assert chain.to_lerobot(stats="source").meta.stats == stats
    with pytest.raises(ValueError, match="quantiles"):
        chain.to_lerobot(stats="merge")


def test_missing_stats_and_empty(tmp_path, test_session):
    root = _campaign(tmp_path / "robot", stats={})
    chain = dc.read_lerobot(root, session=test_session)
    for mode in ("source", "merge"):
        with pytest.raises(ValueError, match=r"empty meta/stats\.json"):
            chain.to_lerobot(stats=mode)
    (root / "meta/stats.json").unlink()
    chain = dc.read_lerobot(root, session=test_session, update=True)
    for mode in ("source", "merge"):
        with pytest.raises(ValueError, match=r"missing meta/stats\.json"):
            chain.to_lerobot(stats=mode)
    with pytest.raises(ValueError, match="without frames"):
        chain.filter(dc.C("episode_index") < 0).to_lerobot()


@pytest.mark.parametrize(
    "field,value",
    [("fps", 30), ("dtype", "int64"), ("shape", [3]), ("names", ["y", "x"])],
)
def test_incompatible_campaigns(tmp_path, test_session, field, value):
    left, right = [_campaign(tmp_path / name) for name in ("a", "b")]
    marker = right / "meta/info.json"
    info = json.loads(marker.read_text())
    target = info if field == "fps" else info["features"]["action"]
    target[field] = value
    marker.write_text(json.dumps(info))
    with pytest.raises(
        ValueError,
        match="Incompatible fps" if field == "fps" else "Incompatible features.*action",
    ):
        dc.read_lerobot([left, right], session=test_session).to_lerobot()


def test_nested_frame_shape(tmp_path, test_session):
    root = _campaign(tmp_path / "robot")
    marker = root / "meta/info.json"
    info = json.loads(marker.read_text())
    info["features"]["action"] = {"dtype": "float32", "shape": [4]}
    marker.write_text(json.dumps(info))
    path = root / DATA.format(chunk_index=0, file_index=0)
    table = pq.read_table(path)
    values = pa.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
    pq.write_table(
        table.set_column(table.schema.get_field_index("action"), "action", values), path
    )
    chain = dc.read_lerobot(root, session=test_session).filter(
        dc.C("episode_index") == 0
    )
    with pytest.raises(ValueError, match=r"shape \[2, 2\].*action.*expected \[4\]"):
        chain.to_lerobot()


@pytest.mark.parametrize("key", ["dc_uid", "action_is_pad", f"{TOP}_is_missing"])
def test_reserved_frame_feature(tmp_path, test_session, key):
    root = _campaign(tmp_path / "robot", cameras=[TOP])
    marker = root / "meta/info.json"
    info = json.loads(marker.read_text())
    info["features"][key] = {"dtype": "int64", "shape": [1]}
    marker.write_text(json.dumps(info))
    path = root / DATA.format(chunk_index=0, file_index=0)
    pq.write_table(pq.read_table(path).append_column(key, pa.array([42, 42])), path)
    chain = dc.read_lerobot(root, session=test_session).filter(
        dc.C("episode_index") == 0
    )
    with pytest.raises(ValueError, match=f"Reserved frame feature.*{key}"):
        chain.to_lerobot(delta_timestamps={"action": [0]})


def test_temporal_windows(tmp_path, test_session):
    root = _campaign(tmp_path / "robot")
    chain = dc.read_lerobot(root, session=test_session).order_by("episode_index")
    ds = chain.to_lerobot(
        delta_timestamps={"action": [0.1, -0.1, 0], "reward": [0.10001]},
        transform=lambda item: {**item, "label": item["task"].upper()},
    )
    for i, (expected, padded) in enumerate(
        [
            ([3, 2, 2], [False, True, False]),
            ([3, 2, 3], [True, False, False]),
        ],
        start=2,
    ):
        item = ds[i]
        assert item["action"][:, 0].tolist() == expected
        assert item["action_is_pad"].dtype == torch.bool
        assert item["action_is_pad"].tolist() == padded
        assert item["reward"].tolist() == [3]
        assert item["reward_is_pad"].tolist() == [padded[0]]
        assert item["label"] == item["task"].upper()
    with pytest.raises(ValueError, match="tolerance_s"):
        chain.to_lerobot(delta_timestamps={"action": [0.10001]}, tolerance_s=1e-6)
    with pytest.raises(ValueError, match=r"delta_timestamps.*actions"):
        chain.to_lerobot(delta_timestamps={"actions": [0]})


def test_frame_timestamp_alignment(tmp_path, test_session):
    root = _campaign(tmp_path / "robot")
    path = root / DATA.format(chunk_index=0, file_index=0)
    table = pq.read_table(path)
    table = table.set_column(
        table.schema.get_field_index("timestamp"), "timestamp", [[0.0, 0.12]]
    )
    pq.write_table(table, path)
    with pytest.raises(ValueError, match=r"timestamp.*tolerance_s"):
        dc.read_lerobot(root, session=test_session).to_lerobot(
            delta_timestamps={"action": [0.1]}
        )


@pytest.mark.parametrize("channels_first", [True, False])
def test_video_fragment_window_and_missing_batch(
    tmp_path, test_session, channels_first, caplog
):
    root = _campaign(tmp_path / "robot", cameras=[TOP])
    if channels_first:
        marker = root / "meta/info.json"
        info = json.loads(marker.read_text())
        info["features"][TOP].update(
            shape=[3, 16, 16], names=["channels", "height", "width"]
        )
        marker.write_text(json.dumps(info))
    (root / VIDEO.format(video_key=TOP, chunk_index=0, file_index=0)).unlink()
    _write_video(root / VIDEO.format(video_key=TOP, chunk_index=0, file_index=1), 4)
    shard = root / "meta/episodes/chunk-000/file-000.parquet"
    rows = pq.read_table(shard).to_pylist()
    for row, start in zip(rows, (0, 0, 0.2), strict=True):
        row[f"videos/{TOP}/from_timestamp"] = float(start)
        row[f"videos/{TOP}/to_timestamp"] = start + 0.2
    pq.write_table(pa.Table.from_pylist(rows), shard)
    ds = (
        dc.read_lerobot(root, session=test_session)
        .order_by("episode_index")
        .to_lerobot(
            video_backend="pyav", delta_timestamps={TOP: [-0.1, 0.0]}, tolerance_s=0
        )
    )
    batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=6)))
    assert f"episodes missing each camera: {{'{TOP}': 1}}" in caplog.text
    assert batch[TOP].shape == (6, 2, 3, 16, 16)
    assert batch[TOP + "_is_missing"].tolist() == [
        True,
        True,
        False,
        False,
        False,
        False,
    ]
    assert batch[TOP][:2].count_nonzero() == 0
    assert batch["reward"].tolist() == list(range(6))
    assert batch[TOP + "_is_pad"][4:].tolist() == [[True, False], [False, False]]
    np.testing.assert_allclose(
        batch[TOP][4:].mean(dim=(2, 3, 4)) * 255, [[40, 40], [40, 60]], atol=4
    )


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, None])
def test_recompute_rejects_nonfinite(tmp_path, test_session, bad):
    root = _campaign(tmp_path / "robot")
    path = root / DATA.format(chunk_index=0, file_index=0)
    table = pq.read_table(path)
    values = pa.array([[1, bad], [0, 2]], type=pa.list_(pa.float32()))
    pq.write_table(
        table.set_column(table.schema.get_field_index("action"), "action", values), path
    )
    with pytest.raises(ValueError, match="action"):
        dc.read_lerobot(root, session=test_session).to_lerobot()


@pytest.mark.parametrize("saved", [True, False])
@pytest.mark.parametrize("changed_file", ["info.json", "tasks.parquet", "stats.json"])
def test_incompatible_snapshots_same_uri(tmp_path, test_session, saved, changed_file):
    root = _campaign(tmp_path / "robot")
    chain = dc.read_lerobot(root, session=test_session).save("original")
    marker = root / "meta" / changed_file
    if changed_file == "info.json":
        info = json.loads(marker.read_text())
        info["fps"] = FPS + 1
        marker.write_text(json.dumps(info))
        error = rf"Incompatible fps.*({FPS}|{FPS + 1})"
    elif changed_file == "tasks.parquet":
        pq.write_table(
            pa.table({"task": ["wash", "place"], "task_index": [0, 1]}), marker
        )
        error = "Conflicting snapshots.*tasks_file"
    else:
        marker.write_text(json.dumps({"action": {"mean": [1, 3]}}))
        error = "Conflicting snapshots.*stats"
    changed = dc.read_lerobot(root, session=test_session, update=True)
    mixed = chain.union(changed)
    with pytest.raises(ValueError, match=error):
        (mixed.save("mixed") if saved else mixed).to_lerobot()


def test_projected_shard_reads_and_episode_lru(tmp_path, test_session, mocker):
    root = _campaign(tmp_path / "robot")
    chain = dc.read_lerobot(root, session=test_session).order_by("episode_index")
    chain = chain.save("indexed_episodes")
    opened = mocker.spy(Client, "open_object")
    ds = chain.to_lerobot()

    def data_reads():
        return [
            c.args[1].path
            for c in opened.call_args_list
            if c.args[1].path.startswith("data/chunk-")
        ]

    assert len(set(data_reads())) == len(data_reads()) == 2
    assert ds.episodes[1].frames.file is ds.episodes[2].frames.file
    assert ds.episodes[0].frames.file._catalog.metastore is None
    for i in (0, 4, 2, 1, 5, 3):
        assert ds[i]["index"] == i
    assert len(data_reads()) == 5


def test_missing_declared_column(tmp_path, test_session):
    root = _campaign(
        tmp_path / "robot",
        stats={
            "action": {
                "mean": [1, 2],
                "std": [1, 1],
                "min": [0, 1],
                "max": [2, 3],
                "count": [2],
            }
        },
    )
    path = root / DATA.format(chunk_index=0, file_index=1)
    pq.write_table(pq.read_table(path).drop(["observation.state"]), path)
    chain = dc.read_lerobot(root, session=test_session)
    for mode in ("recompute", "source", "merge"):
        with pytest.raises(
            ValueError, match=r"Missing frame features.*observation\.state"
        ):
            chain.to_lerobot(stats=mode)


@pytest.mark.parametrize("restored", [False, True])
def test_video_alias_in_wider_model(tmp_path, test_session, monkeypatch, restored):
    from datachain.lib.model_store import ModelStore

    left = _campaign(tmp_path / "a", cameras=["Top"])
    right = _campaign(tmp_path / "b", cameras=["top"])
    chain = dc.read_lerobot([left, right], session=test_session)
    if restored:
        chain.save("wider")
        monkeypatch.delitem(ModelStore.store, "LeRobotVideos", raising=False)
        chain = dc.read_dataset("wider", session=test_session)
    for source_name, key in (("a", "Top"), ("b", "top")):
        ds = chain.filter(dc.C("source_name") == source_name).to_lerobot()
        assert ds.meta.camera_keys == [key]
        assert all(
            ep.cameras[key].video.path.startswith(f"videos/{key}/")
            for ep in ds.episodes
        )


def test_skipped_episode_counts(tmp_path, test_session, caplog):
    root = _campaign(tmp_path / "robot")
    (root / DATA.format(chunk_index=0, file_index=0)).unlink()
    meta = root / "meta/episodes/chunk-000/file-000.parquet"
    rows = pq.read_table(meta).to_pylist()
    rows[-1]["dataset_to_index"] = rows[-1]["dataset_from_index"]
    pq.write_table(pa.Table.from_pylist(rows), meta)
    ds = dc.read_lerobot(root, session=test_session).to_lerobot()
    assert len(ds) == 2
    assert "'frames=None': 1" in caplog.text and "'end <= start': 1" in caplog.text


def test_strict_to_arrow_missing_optional_metadata_columns(
    tmp_path, test_session, monkeypatch
):
    from datachain.lib.dc.lerobot import LeRobotFrames

    root = _campaign(tmp_path / "robot")
    shard0 = root / DATA.format(chunk_index=0, file_index=0)
    pq.write_table(
        pq.read_table(shard0).drop(["timestamp", "frame_index", "task_index"]),
        shard0,
    )

    orig_to_arrow = LeRobotFrames.to_arrow
    requested: list[list[str] | None] = []

    def strict_to_arrow(self, columns=None):
        requested.append(None if columns is None else list(columns))
        if columns is not None:
            with self.file.open(block_size=0) as stream:
                available = set(
                    pq.ParquetFile(stream, pre_buffer=True).schema_arrow.names
                )
            if missing := [c for c in columns if c not in available]:
                raise KeyError(f"Missing columns: {missing}")
        return orig_to_arrow(self, columns=columns)

    monkeypatch.setattr(LeRobotFrames, "to_arrow", strict_to_arrow)

    ds = (
        dc.read_lerobot(root, session=test_session)
        .order_by("episode_index")
        .to_lerobot()
    )

    frame0 = ds[1]
    assert (frame0["frame_index"], frame0["timestamp"]) == (1, 1 / FPS)
    assert (frame0["task"], frame0["task_index"]) == ("pick", 0)
    assert {"timestamp", "frame_index", "task_index"}.isdisjoint(requested[-1] or [])
    assert {"action", "observation.state", "reward"}.issubset(requested[-1] or [])

    frame2 = ds[3]
    assert (frame2["frame_index"], frame2["task_index"]) == (1, 1)
    assert {"timestamp", "frame_index", "task_index"}.issubset(requested[-1] or [])

    pq.write_table(pq.read_table(shard0).drop(["reward"]), shard0)
    with pytest.raises(ValueError, match=r"Missing frame features.*reward"):
        dc.read_lerobot(root, session=test_session, update=True).to_lerobot()


def test_recompute_stats_shifted_slice_identifiers(tmp_path):
    from datachain.lib.dc.lerobot import IndexedLeRobotFrames, LeRobotSource
    from datachain.lib.lerobot_dataset import _Episode
    from datachain.lib.lerobot_metadata import LeRobotMetadata

    root = _campaign(tmp_path / "robot")
    shard1 = root / DATA.format(chunk_index=0, file_index=1)
    tbl = pq.read_table(shard1).append_column("episode_index", [[1, 1, 2, 2]])
    pq.write_table(tbl, shard1)

    info = json.loads((root / "meta/info.json").read_text())
    source = LeRobotSource(
        uri=root.as_uri(),
        name="robot",
        robot_type=None,
        fps=FPS,
        codebase_version="v3.0",
        features_json=json.dumps(info["features"]),
    )
    meta = LeRobotMetadata(
        features=info["features"], fps=FPS, tasks={0: "pick", 1: "place"}
    )

    def recompute(start: int, end: int, ep_idx: int = 2) -> None:
        frames = IndexedLeRobotFrames(
            file=dc.File.at(shard1),
            start=start,
            end=end,
            dataset_from_index=4,
            episode_index=ep_idx,
        )
        ep = _Episode(
            uid=f"ep{ep_idx}",
            index=ep_idx,
            uri=source.uri,
            task="place",
            frames=frames,
            cameras={},
        )
        meta.read_stats("recompute", [source], [ep], tolerance=1e-4)

    recompute(0, 2)
    assert meta.stats["reward"]["min"].tolist() == [4]
    assert meta.stats["reward"]["max"].tolist() == [5]
    assert meta.stats["reward"]["mean"].tolist() == pytest.approx([4.5])

    with pytest.raises(ValueError, match="Expected 2 frames"):
        recompute(0, 2, ep_idx=99)

    tbl_nulls = tbl.set_column(
        tbl.schema.get_field_index("index"),
        "index",
        pa.array([2, None, 4, 5], type=pa.int64()),
    ).set_column(
        tbl.schema.get_field_index("episode_index"),
        "episode_index",
        pa.array([1, None, 2, 2], type=pa.int64()),
    )
    pq.write_table(tbl_nulls, shard1)
    recompute(3, 5)
    assert meta.stats["reward"]["min"].tolist() == [4]
    assert meta.stats["reward"]["max"].tolist() == [5]

    pq.write_table(tbl.drop(["index", "episode_index"]), shard1)
    with pytest.raises(ValueError, match="No frame identifiers to verify"):
        recompute(0, 2)


def test_to_lerobot_verifies_shifted_shard_from_read_lerobot(tmp_path, test_session):
    root = _campaign(tmp_path / "robot")
    _shard(root, 1, [(1, 0, True)], [])
    data = root / DATA.format(chunk_index=0, file_index=0)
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
        data,
        row_group_size=2,
    )
    (root / "meta/episodes/chunk-000/file-000.parquet").unlink()
    ds = dc.read_lerobot(root, session=test_session).to_lerobot()
    assert len(ds) == 2
    assert ds.meta.stats["reward"]["min"].tolist() == [20]
    assert ds.meta.stats["reward"]["max"].tolist() == [21]
    assert [ds[i]["action"].tolist() for i in range(2)] == [[2.0, -2.0], [3.0, -3.0]]
