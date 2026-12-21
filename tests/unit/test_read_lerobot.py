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
