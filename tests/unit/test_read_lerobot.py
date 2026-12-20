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


def _legacy_source_model():
    from pydantic import create_model

    from datachain.lib.data_model import DataModel
    from datachain.lib.lerobot import _LeRobotSourceV1

    return create_model(
        "LeRobotSource",
        __base__=DataModel,
        __module__="datachain.lib.lerobot",
        **{k: (f.annotation, f) for k, f in _LeRobotSourceV1.model_fields.items()},
    )


def test_saved_v1_source_loads_with_optional_metadata(tmp_dir, test_session):
    from datachain.lib.model_store import ModelStore

    legacy = _legacy_source_model()
    root = _make_minimal_lerobot_campaign(tmp_dir / "campaign")
    [source] = dc.read_lerobot(root, session=test_session).to_values("source")
    dc.read_values(
        source=[legacy.model_validate(source, from_attributes=True)],
        output={"source": legacy},
        session=test_session,
    ).save("legacy_source")
    ModelStore.store.clear()
    [source] = dc.read_dataset("legacy_source", session=test_session).to_values(
        "source"
    )
    assert type(source) is dc.LeRobotSource
    assert (
        source.modality_file
        is source.episodes_stats_file
        is source.total_episodes
        is None
    )
    assert json.loads(source.stats_file.read()) == {"action": {"mean": [0]}}


def test_tasks_jsonl_line_numbers():
    from datachain.lib.lerobot import _load_tasks

    raw = b'\n{"task_index": 3, "task": "fold"}\n  \n'
    assert _load_tasks(raw, "meta/tasks.jsonl") == {3: "fold"}
    with pytest.raises(ValueError, match=r"meta/tasks\.jsonl at line 4"):
        _load_tasks(raw + b"bad", "meta/tasks.jsonl")
