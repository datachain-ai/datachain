import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import datachain as dc


def _make_minimal_lerobot_campaign(root):
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    info = {
        "codebase_version": "v3.0",
        "robot_type": "aloha",
        "fps": 10.0,
        "features": {
            "action": {"dtype": "float32", "shape": [2]},
        },
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
    }
    (root / "meta" / "info.json").write_text(json.dumps(info))
    (root / "meta" / "stats.json").write_text(json.dumps({"action": {"mean": [0]}}))
    pq.write_table(
        pa.table(
            {
                "episode_index": [0],
                "tasks": [["pick"]],
                "length": [2],
                "data/chunk_index": [0],
                "data/file_index": [0],
                "dataset_from_index": [0],
                "dataset_to_index": [2],
            }
        ),
        root / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
    )
    data = root / "data" / "chunk-000" / "file-000.parquet"
    data.parent.mkdir(parents=True)
    pq.write_table(
        pa.table({"index": [0, 1], "episode_index": [0, 0]}),
        data,
    )
    return root


def test_read_lerobot_delta_false_is_accepted_and_delta_options_rejected(
    tmp_dir, test_session
):
    camp = _make_minimal_lerobot_campaign(tmp_dir / "camp")

    chain = dc.read_lerobot(camp, session=test_session, delta=False)
    assert chain.count() == 1
    assert "videos" not in chain.schema
    (source,) = chain.to_values("source")
    assert isinstance(source, dc.LeRobotSource)
    assert source.video_fields_json == "{}"
    assert source.stats_file is not None
    assert source.stats_file.path == "meta/stats.json"
    assert not hasattr(source, "stats")

    for bad_kwargs in (
        {"delta": True},
        {"delta": None},
        {"delta_on": "uid"},
        {"delta_unsafe": True},
        {"delta": False, "delta_on": "uid"},
    ):
        with pytest.raises(
            ValueError,
            match=r"read_dataset\(\.\.\., delta=True, delta_on='uid'\)",
        ):
            dc.read_lerobot(camp, session=test_session, **bad_kwargs)


def test_read_lerobot_defaults_to_missing_raise(tmp_dir, test_session):
    camp = _make_minimal_lerobot_campaign(tmp_dir / "camp_missing")
    (camp / "data" / "chunk-000" / "file-000.parquet").unlink()

    with pytest.raises(FileNotFoundError, match="missing_data"):
        dc.read_lerobot(camp, session=test_session).to_list()
    with pytest.raises(FileNotFoundError, match="missing_data"):
        dc.read_lerobot(camp, session=test_session).count()

    kept = dc.read_lerobot(camp, session=test_session, missing="keep")
    assert kept.count() == 1
    assert dc.read_lerobot(camp, session=test_session, missing="skip").count() == 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("chunks_size", False),
        ("chunks_size", 0),
        ("chunks_size", -1),
        ("chunks_size", 1.5),
        ("data_path", "{chunk_index}/{file_index}"),
        ("data_path", "{episode_chunk}/{episode_index:0100d}"),
        ("video_path", "{episode_chunk}/{episode_index}/{video_key.attr}"),
        ("video_path", "{episode_chunk}/{episode_index}/{video_key:03d}"),
        ("codebase_version", "v2.2"),
    ],
)
def test_v2_rejects_invalid_info(field, value):
    from datachain.lib.dc.lerobot import _validate_info

    with pytest.raises(ValueError):
        _validate_info(
            "campaign", {"fps": 10, "codebase_version": "v2.1.3", field: value}
        )


def test_v21_cameraless_empty_video_path():
    from datachain.lib.dc.lerobot import _validate_info

    info = {
        "fps": 10,
        "codebase_version": "v2.1",
        "features": {"action": {"dtype": "float32", "shape": [2]}},
        "data_path": "data/{episode_chunk}/{episode_index}.parquet",
        "video_path": "",
    }
    assert _validate_info("campaign", info) == "v2.1"


def test_v2_deleted_episode_metadata():
    from datachain.lib.file import File, FileError
    from datachain.lib.lerobot import read_episode_jsonl

    file = File(path="meta/episodes.jsonl", is_deleted=True)
    with pytest.raises(FileError, match="object was deleted"):
        read_episode_jsonl(file)


def test_tasks_jsonl_line_numbers():
    from datachain.lib.lerobot import _load_tasks

    raw = b'\n{"task_index": 3, "task": "fold"}\n  \n'
    assert _load_tasks(raw, "meta/tasks.jsonl") == {3: "fold"}
    with pytest.raises(ValueError, match=r"meta/tasks\.jsonl at line 4"):
        _load_tasks(raw + b"bad", "meta/tasks.jsonl")


def test_read_lerobot_does_not_eagerly_materialize_data_or_video_files(
    tmp_dir, test_session, mocker
):
    from datachain.data_storage.sqlite import SQLiteWarehouse
    from datachain.lib.lerobot import LeRobotGenerator

    camp = _make_minimal_lerobot_campaign(tmp_dir / "camp_lazy")
    # Add a camera video to verify videos/ are also not eagerly materialized.
    info_path = camp / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["features"]["observation.images.top"] = {
        "dtype": "video",
        "shape": [16, 16, 3],
    }
    info["video_path"] = (
        "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    )
    info_path.write_text(json.dumps(info))
    ep_path = camp / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    pq.write_table(
        pa.table(
            {
                "episode_index": [0],
                "tasks": [["pick"]],
                "length": [2],
                "data/chunk_index": [0],
                "data/file_index": [0],
                "dataset_from_index": [0],
                "dataset_to_index": [2],
                "videos/observation.images.top/chunk_index": [0],
                "videos/observation.images.top/file_index": [0],
                "videos/observation.images.top/from_timestamp": [0.0],
                "videos/observation.images.top/to_timestamp": [0.2],
            }
        ),
        ep_path,
    )
    vid = camp / "videos" / "observation.images.top" / "chunk-000" / "file-000.mp4"
    vid.parent.mkdir(parents=True, exist_ok=True)
    vid.write_bytes(b"video bytes")

    seen_files: list[str] = []
    orig_to_values = dc.DataChain.to_values

    def spy_to_values(self, col, *args, **kwargs):
        vals = orig_to_values(self, col, *args, **kwargs)
        if col == "file":
            seen_files.extend(f.path for f in vals)
        return vals

    mocker.patch.object(dc.DataChain, "to_values", spy_to_values)
    lookup_spy = mocker.spy(LeRobotGenerator, "_lookup_listing_files")
    wh_lookup_spy = mocker.spy(test_session.catalog.warehouse, "lookup_listing_files")

    chain = dc.read_lerobot(camp, session=test_session)
    assert seen_files
    assert all("meta/" in p for p in seen_files)
    assert not any(
        p.startswith(("data/", "videos/")) or "/data/" in p or "/videos/" in p
        for p in seen_files
    )
    gen = chain._query.steps[-1].udf.inner
    for spec in gen.campaigns.values():
        assert not hasattr(spec, "files")
    assert lookup_spy.call_count == 0
    assert wh_lookup_spy.call_count == 0

    # Execution resolves data and video File handles lazily from the pinned listing.
    [(frames, videos)] = chain.to_list("frames", "videos")
    assert lookup_spy.call_count == 1
    assert wh_lookup_spy.call_count == 1
    if isinstance(test_session.catalog.warehouse, SQLiteWarehouse):
        spec = next(iter(gen.campaigns.values()))
        indexes = [
            row[1]
            for row in test_session.catalog.warehouse.db.execute_str(
                f'PRAGMA index_list("{spec.listing_table}")'
            ).fetchall()
        ]
        assert any(
            idx.startswith("ix_dc_listing_") and idx.endswith("_src_path")
            for idx in indexes
        )
    assert frames.file.path.endswith("data/chunk-000/file-000.parquet")
    assert frames.file.size > 0
    assert frames.file.etag
    top = getattr(videos, next(iter(type(videos).model_fields)))
    assert top.video.path.endswith(
        "videos/observation.images.top/chunk-000/file-000.mp4"
    )
    assert top.video.size == len(b"video bytes")

    # Column pushdown with missing='keep' skips listing lookups entirely.
    lookup_spy.reset_mock()
    kept = dc.read_lerobot(camp, session=test_session, missing="keep")
    assert kept.to_values("episode_index") == [0]
    assert lookup_spy.call_count == 0

    # Works with in_memory=True as well.
    mem_chain = dc.read_lerobot(camp, in_memory=True)
    assert mem_chain.count() == 1


def test_read_episode_jsonl_single_remote_read(mocker):
    from fsspec.spec import AbstractBufferedFile, AbstractFileSystem

    from datachain.client.fileslice import FileWrapper
    from datachain.lib.file import File
    from datachain.lib.lerobot import read_episode_jsonl

    payload = (
        "\n".join(
            json.dumps({"episode_index": i, "tasks": ["pick"], "length": i + 1})
            for i in range(50)
        )
        + "\n"
    ).encode()
    range_requests: list[tuple[int, int]] = []

    class _DummyFS(AbstractFileSystem):
        protocol = "dummy"

    class _CountingRemoteFile(AbstractBufferedFile):
        def _fetch_range(self, start: int, end: int) -> bytes:
            range_requests.append((start, end))
            return payload[start:end]

    remote = _CountingRemoteFile(
        _DummyFS(),
        "meta/episodes.jsonl",
        mode="rb",
        block_size=0,
        cache_type="none",
        size=len(payload),
    )
    wrapper = FileWrapper(remote)
    client = mocker.Mock()
    client.open_object.return_value = wrapper
    catalog = mocker.Mock()
    catalog.get_client.return_value = client

    file = File(source="s3://bucket", path="meta/episodes.jsonl", size=len(payload))
    file._set_stream(catalog, caching_enabled=False)

    table = read_episode_jsonl(file)
    assert table.num_rows == 50
    assert table["episode_index"].to_pylist() == list(range(50))
    assert len(range_requests) == 1
    assert range_requests[0] == (0, len(payload))
