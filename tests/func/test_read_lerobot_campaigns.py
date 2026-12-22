import datetime as dt
import json
import logging
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import datachain as dc
from tests.func.test_read_lerobot import TOP, VIDEO_PATH, WRIST
from tests.utils import skip_if_not_sqlite

DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"


def _write_placeholder_mp4(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x00\x00\x00\x18ftypmp42")


def _make_campaign(
    root: Path,
    *,
    cameras: list[str] = (TOP, WRIST),  # type: ignore[assignment]
    lengths: list[int] = (4, 3),  # type: ignore[assignment]
    robot_type: str | None = "aloha",
    fps: float = 10.0,
    tasks_table: pa.Table | None = None,
    write_stats: bool = True,
    extra_cols: dict[str, list | pa.Array] | None = None,
    episode_tasks: list | None = None,
    task_indices: list[int] | None = None,
    shards_split: list[tuple[int, int]] | None = None,
    data_path: str = DATA_PATH,
    row_group_size: int | None = None,
) -> Path:
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    features: dict[str, dict] = {
        "action": {"dtype": "float32", "shape": [2]},
        **{cam: {"dtype": "video", "shape": [16, 16, 3]} for cam in cameras},
    }
    info = {
        "codebase_version": "v3.0",
        "robot_type": robot_type,
        "fps": fps,
        "features": features,
        "data_path": data_path,
        "video_path": VIDEO_PATH,
    }
    (root / "meta" / "info.json").write_text(json.dumps(info))
    if tasks_table is not None:
        pq.write_table(tasks_table, root / "meta" / "tasks.parquet")
    if write_stats:
        (root / "meta" / "stats.json").write_text(json.dumps({"action": {"mean": [0]}}))

    n = len(lengths)
    starts, ends, cursor = [], [], 0
    for length in lengths:
        starts.append(cursor)
        cursor += length
        ends.append(cursor)

    ep_cols: dict[str, list | pa.Array] = {
        "episode_index": list(range(n)),
        "length": list(lengths),
        "data/chunk_index": [0] * n,
        "data/file_index": [0] * n,
        "dataset_from_index": starts,
        "dataset_to_index": ends,
    }
    if episode_tasks is not None:
        ep_cols["tasks"] = episode_tasks
    elif task_indices is not None:
        ep_cols["task_index"] = task_indices
    else:
        ep_cols["tasks"] = [[f"task_{i}"] for i in range(n)]

    for cam in cameras:
        ep_cols[f"videos/{cam}/chunk_index"] = [0] * n
        ep_cols[f"videos/{cam}/file_index"] = [0] * n
        ep_cols[f"videos/{cam}/from_timestamp"] = [s / fps for s in starts]
        ep_cols[f"videos/{cam}/to_timestamp"] = [e / fps for e in ends]
        _write_placeholder_mp4(
            root / VIDEO_PATH.format(video_key=cam, chunk_index=0, file_index=0)
        )

    if extra_cols:
        ep_cols.update(extra_cols)

    table = pa.table(ep_cols)
    splits = shards_split or [(0, n)]
    for i, (lo, hi) in enumerate(splits):
        pq.write_table(
            table.slice(lo, hi - lo),
            root / "meta" / "episodes" / "chunk-000" / f"file-{i:03d}.parquet",
        )

    data_file = root / data_path.format(chunk_index=0, file_index=0)
    data_file.parent.mkdir(parents=True, exist_ok=True)
    ep_ids = [i for i, length in enumerate(lengths) for _ in range(length)]
    data_table = pa.table(
        {
            "index": list(range(cursor)),
            "episode_index": ep_ids,
            "action": [[float(i), float(i + 1)] for i in range(cursor)],
        }
    )
    pq.write_table(data_table, data_file, row_group_size=row_group_size)
    return root


def test_read_lerobot_multi_campaign_and_metadata_only_io(
    tmp_dir, test_session, mocker
):
    from datachain.client.fsspec import Client

    camp_a = _make_campaign(
        tmp_dir / "camp_a",
        cameras=[TOP],
        lengths=[4, 3],
        robot_type="aloha",
        fps=10.0,
        tasks_table=pa.table({"task_index": [0, 1], "task": ["pick", "place"]}),
        task_indices=[0, 1],
    )
    camp_b = _make_campaign(
        tmp_dir / "camp_b",
        cameras=[TOP, WRIST],
        lengths=[2, 5],
        robot_type="so100",
        fps=15.0,
        tasks_table=pa.table({"task_index": [0], "__index_level_0__": ["fold"]}),
        task_indices=[0, 0],
        write_stats=False,
    )

    spy = mocker.spy(Client, "open_object")
    chain = dc.read_lerobot([camp_a, camp_b], session=test_session)

    # Only meta files opened (never data/*.parquet or videos/*.mp4).
    opened_paths = [call.args[1].path for call in spy.call_args_list]
    assert opened_paths
    assert all("/meta/" in p or p.startswith("meta/") for p in opened_paths)

    rows = chain.order_by("uid").to_list(
        "uid",
        "source",
        "task",
        "frames",
        "videos.observation_images_top",
        "videos.observation_images_wrist",
        "issues",
    )
    assert len(rows) == 4
    assert len({r[0] for r in rows}) == 4

    a0, a1, b0, b1 = rows
    assert a0[1].name == "camp_a"
    assert a0[1].robot_type == "aloha"
    assert a0[1].fps == 10.0
    assert a0[1].codebase_version == "v3.0"
    assert a0[1].tasks_file is not None
    assert a0[1].stats_file is not None
    assert a0[1].stats_file.path == "meta/stats.json"
    assert json.loads(a0[1].features_json)["action"]["dtype"] == "float32"
    assert (a0[2], a1[2], b0[2], b1[2]) == ("pick", "place", "fold", "fold")
    assert a0[5] is None
    assert b0[5] is not None
    assert b0[1].stats_file is None
    assert all(r[6] == [] for r in rows)


def test_read_lerobot_multi_campaign_resolves_listings_concurrently(
    tmp_dir, test_session, mocker
):
    import datachain.lib.listing as listing_lib

    camp_a = _make_campaign(tmp_dir / "conc_a", cameras=[TOP], lengths=[2])
    camp_b = _make_campaign(tmp_dir / "conc_b", cameras=[TOP], lengths=[3])

    batches = mocker.spy(listing_lib, "write_listings")
    chain = dc.read_lerobot([camp_a, camp_b], session=test_session)

    batch_sizes = [len(call.args[0]) for call in batches.call_args_list if call.args[0]]
    assert batch_sizes == [2]
    assert chain.count() == 2

    # update=True resolves all campaigns in one concurrent batch without re-listing.
    batches.reset_mock()
    refreshed = dc.read_lerobot([camp_a, camp_b], session=test_session, update=True)
    batch_sizes = [len(call.args[0]) for call in batches.call_args_list if call.args[0]]
    assert batch_sizes == [2]
    assert refreshed.count() == 2


def test_read_lerobot_does_not_mutate_caller_session_client_configs(
    tmp_dir, test_session
):
    camp = _make_campaign(tmp_dir / "sess_iso", cameras=[TOP], lengths=[2])
    before = dict(test_session.catalog.source_client_configs)

    first = dc.read_lerobot(camp, session=test_session, client_config={"tag": "first"})
    second = dc.read_lerobot(
        camp, session=test_session, client_config={"tag": "second"}
    )

    assert test_session.catalog.source_client_configs == before
    assert first.session.catalog.client_config.get("tag") == "first"
    assert second.session.catalog.client_config.get("tag") == "second"


def test_read_lerobot_persists_video_fields_for_cold_reload(tmp_dir, test_session):
    from datachain.lib.model_store import ModelStore

    camp_upper = _make_campaign(tmp_dir / "cam_upper", cameras=["Top"], lengths=[2])
    camp_lower = _make_campaign(tmp_dir / "cam_lower", cameras=["top"], lengths=[2])

    dc.read_lerobot([camp_upper, camp_lower], session=test_session).save("cam_collide")
    videos_name = (
        dc.read_dataset("cam_collide", session=test_session).schema["videos"].__name__
    )
    ModelStore.store.pop(videos_name, None)

    reloaded = dc.read_dataset("cam_collide", session=test_session)
    rows = reloaded.order_by("uid").to_list("source", "videos")
    assert len(rows) == 2
    for src, vids in rows:
        video_fields = json.loads(src.video_fields_json)
        assert video_fields
        for cam_key, field_name in video_fields.items():
            assert getattr(vids, field_name) is not None, cam_key


def test_read_lerobot_missing_policies_and_malformed_spans(
    tmp_dir, test_session, caplog
):
    camp = _make_campaign(tmp_dir / "camp", cameras=[TOP], lengths=[3, 2])
    (camp / DATA_PATH.format(chunk_index=0, file_index=0)).unlink()
    (camp / VIDEO_PATH.format(video_key=TOP, chunk_index=0, file_index=0)).unlink()

    kept = dc.read_lerobot(camp, session=test_session, missing="keep")
    rows = kept.order_by("episode_index").to_list(
        "frames", "videos.observation_images_top", "issues"
    )
    assert len(rows) == 2
    for frames, top, issues in rows:
        assert frames is None
        assert top is None
        assert any(i.startswith("missing_data:") for i in issues)
        assert any(i.startswith(f"missing_video ({TOP}):") for i in issues)

    with caplog.at_level(logging.WARNING, logger="datachain"):
        skipped = dc.read_lerobot(camp, session=test_session, missing="skip")
        assert skipped.count() == 0
    assert "Skipped 2 of 2 episodes" in caplog.text

    with pytest.raises(FileNotFoundError, match="missing_data"):
        dc.read_lerobot(camp, session=test_session).to_list()
    with pytest.raises(FileNotFoundError, match="missing_data"):
        dc.read_lerobot(camp, session=test_session, missing="raise").count()

    # Reversed frame range & reversed video timestamps are flagged as issues, not valid.
    bad = _make_campaign(tmp_dir / "bad_spans", cameras=[TOP], lengths=[3])
    shard = bad / "meta/episodes/chunk-000/file-000.parquet"
    tbl = pq.read_table(shard)
    tbl = tbl.set_column(
        tbl.schema.get_field_index("dataset_to_index"),
        "dataset_to_index",
        pa.array([-1], type=pa.int64()),
    )
    tbl = tbl.set_column(
        tbl.schema.get_field_index(f"videos/{TOP}/from_timestamp"),
        f"videos/{TOP}/from_timestamp",
        pa.array([2.0], type=pa.float64()),
    )
    tbl = tbl.set_column(
        tbl.schema.get_field_index(f"videos/{TOP}/to_timestamp"),
        f"videos/{TOP}/to_timestamp",
        pa.array([1.0], type=pa.float64()),
    )
    pq.write_table(tbl, shard)

    kept_bad = dc.read_lerobot(bad, session=test_session, missing="keep")
    frames, top, issues = kept_bad.to_list(
        "frames", "videos.observation_images_top", "issues"
    )[0]
    assert frames is None
    assert top is None
    assert any("invalid frame range" in i for i in issues)
    assert any("invalid timestamp range" in i for i in issues)
    with pytest.raises(ValueError, match="invalid frame range"):
        dc.read_lerobot(bad, session=test_session).to_list()
    with pytest.raises(ValueError, match="invalid frame range"):
        dc.read_lerobot(bad, session=test_session, missing="raise").count()


def test_read_lerobot_validates_length_and_zero_frame_episodes(tmp_dir, test_session):
    truncated = _make_campaign(
        tmp_dir / "truncated",
        cameras=[TOP],
        lengths=[4],
        extra_cols={"dataset_to_index": [2]},
    )
    with pytest.raises(ValueError, match="does not match length"):
        dc.read_lerobot(truncated, session=test_session).count()

    kept_trunc = dc.read_lerobot(truncated, session=test_session, missing="keep")
    frames, ep_len, issues = kept_trunc.to_list("frames", "length", "issues")[0]
    assert frames is None
    assert ep_len == 4
    assert any("does not match length" in i for i in issues)
    assert dc.read_lerobot(truncated, session=test_session, missing="skip").count() == 0

    zero_frame = _make_campaign(tmp_dir / "zero_frame", cameras=[TOP], lengths=[0, 2])
    with pytest.raises(ValueError, match="invalid frame range"):
        dc.read_lerobot(zero_frame, session=test_session).to_list()

    kept_zero = dc.read_lerobot(zero_frame, session=test_session, missing="keep")
    zero_rows = kept_zero.order_by("episode_index").to_list(
        "episode_index", "frames", "issues"
    )
    assert zero_rows[0][0] == 0
    assert zero_rows[0][1] is None
    assert any("invalid frame range" in i for i in zero_rows[0][2])
    assert zero_rows[1][0] == 1
    assert zero_rows[1][1] is not None
    assert zero_rows[1][2] == []
    assert dc.read_lerobot(zero_frame, session=test_session, missing="skip").to_values(
        "episode_index"
    ) == [1]

    no_len = _make_campaign(tmp_dir / "no_len", cameras=[], lengths=[2])
    shard = no_len / "meta/episodes/chunk-000/file-000.parquet"
    tbl = pq.read_table(shard)
    pq.write_table(tbl.drop(["length"]), shard)
    ok_chain = dc.read_lerobot(no_len, session=test_session, update=True)
    ok_frames, ok_issues = ok_chain.to_list("frames", "issues")[0]
    assert ok_frames is not None
    assert len(ok_frames.to_arrow()) == 2
    assert ok_issues == []

    no_len_zero = _make_campaign(
        tmp_dir / "no_len_zero",
        cameras=[],
        lengths=[2],
        extra_cols={"dataset_to_index": [0]},
    )
    zshard = no_len_zero / "meta/episodes/chunk-000/file-000.parquet"
    pq.write_table(pq.read_table(zshard).drop(["length"]), zshard)
    with pytest.raises(ValueError, match="invalid frame range"):
        dc.read_lerobot(no_len_zero, session=test_session, update=True).to_list()
    kept_nlz = dc.read_lerobot(no_len_zero, session=test_session, missing="keep")
    nlz_frames, nlz_issues = kept_nlz.to_list("frames", "issues")[0]
    assert nlz_frames is None
    assert any("invalid frame range" in i for i in nlz_issues)


def test_read_lerobot_null_and_duplicate_episode_index_and_float_coords(
    tmp_dir, test_session
):
    camp = _make_campaign(tmp_dir / "null_ep", cameras=[TOP], lengths=[2, 2])
    shard = camp / "meta/episodes/chunk-000/file-000.parquet"
    tbl = pq.read_table(shard)
    tbl = tbl.set_column(
        tbl.schema.get_field_index("episode_index"),
        "episode_index",
        pa.array([None, None], type=pa.int64()),
    )
    # Float/NaN coordinates as written by pandas when any row is missing.
    tbl = tbl.set_column(
        tbl.schema.get_field_index(f"videos/{TOP}/chunk_index"),
        f"videos/{TOP}/chunk_index",
        pa.array([0.0, float("nan")], type=pa.float64()),
    )
    tbl = tbl.set_column(
        tbl.schema.get_field_index(f"videos/{TOP}/file_index"),
        f"videos/{TOP}/file_index",
        pa.array([0.0, float("nan")], type=pa.float64()),
    )
    pq.write_table(tbl, shard)

    chain = dc.read_lerobot(camp, session=test_session, missing="keep")
    rows = chain.order_by("uid").to_list(
        "uid", "frames", "videos.observation_images_top", "issues"
    )
    assert len(rows) == 2
    assert rows[0][0] != rows[1][0]
    assert rows[0][2] is not None
    assert rows[1][2] is None
    assert all("missing_data: missing episode_index" in r[3] for r in rows)
    with pytest.raises(ValueError, match="missing episode_index"):
        dc.read_lerobot(camp, session=test_session).to_list()
    with pytest.raises(ValueError, match="missing episode_index"):
        dc.read_lerobot(camp, session=test_session, missing="raise").count()

    # Duplicate episode_index within a shard is rejected.
    dup = _make_campaign(tmp_dir / "dup_ep", cameras=[TOP], lengths=[2, 2])
    dup_shard = dup / "meta/episodes/chunk-000/file-000.parquet"
    dup_tbl = pq.read_table(dup_shard)
    dup_tbl = dup_tbl.set_column(
        dup_tbl.schema.get_field_index("episode_index"),
        "episode_index",
        pa.array([0, 0], type=pa.int64()),
    )
    pq.write_table(dup_tbl, dup_shard)
    with pytest.raises(ValueError, match="Duplicate episode_index 0"):
        dc.read_lerobot(dup, session=test_session).to_list()


def test_lerobot_frames_slicing_shifted_shard_map_and_round_trip(tmp_dir, test_session):
    camp = _make_campaign(
        tmp_dir / "sliced",
        cameras=[TOP],
        lengths=[3, 4, 2],
        shards_split=[(0, 1), (1, 3)],
        row_group_size=2,
    )
    (camp / "meta/episodes/chunk-000/file-000.parquet").unlink()

    dc.read_lerobot(camp, session=test_session).save("lerobot_shifted")
    chain = dc.read_dataset("lerobot_shifted", session=test_session)

    def frame_count(frames: dc.LeRobotFrames | None) -> int:
        assert frames is not None
        return len(frames.to_arrow(columns=["index"]))

    mapped = chain.map(n=frame_count, params=["frames"])
    assert mapped.order_by("episode_index").to_list("episode_index", "n") == [
        (1, 4),
        (2, 2),
    ]

    rows = chain.order_by("episode_index").to_list("episode_index", "frames")
    df1 = rows[0][1].to_pandas(columns=["index", "action"])
    assert df1["index"].tolist() == [3, 4, 5, 6]
    assert rows[1][1].to_arrow(columns=["index"])["index"].to_pylist() == [7, 8]

    f = rows[0][1].file
    with pytest.raises(ValueError, match="Invalid frame bounds"):
        dc.LeRobotFrames(file=f, start=-1, end=1).to_arrow()
    with pytest.raises(ValueError, match="Invalid frame bounds"):
        dc.LeRobotFrames(file=f, start=3, end=2).to_arrow()
    with pytest.raises(ValueError, match="file has 9 rows"):
        dc.LeRobotFrames(file=f, start=12, end=12, episode_index=1).to_arrow(columns=[])
    with pytest.raises(KeyError, match="no_such_col"):
        rows[0][1].to_arrow(columns=["no_such_col"])
    assert (
        len(dc.LeRobotFrames(file=f, start=0, end=0).to_arrow(columns=["index"])) == 0
    )

    empty_pq = tmp_dir / "empty.parquet"
    pq.write_table(pa.table({"x": pa.array([], type=pa.int64())}), empty_pq)
    empty_file = dc.read_storage(empty_pq, session=test_session).to_values("file")[0]
    with pytest.raises(ValueError, match="file has 0 rows"):
        dc.LeRobotFrames(file=empty_file, start=0, end=2).to_arrow(columns=[])


@pytest.mark.parametrize("row_group_size", [4, 5])
def test_first_episode_local_bounds(tmp_dir, test_session, row_group_size):
    camp = _make_campaign(
        tmp_dir / "campaign", lengths=[5, 7], cameras=[], row_group_size=row_group_size
    )
    path = camp / DATA_PATH.format(chunk_index=0, file_index=0)
    [file] = dc.read_storage(path, session=test_session).to_values("file")
    frames = dc.LeRobotFrames(file=file, start=0, end=5, episode_index=0)
    assert frames.to_arrow(["index"]).to_pydict() == {"index": list(range(5))}


def test_read_lerobot_schema_unification_nested_types_and_collisions(
    tmp_dir, test_session
):
    from datachain.lib.model_store import ModelStore

    nested_type = pa.struct(
        [
            pa.field("inner", pa.struct([pa.field("x", pa.int64())])),
            pa.field("next.reward", pa.float64()),
        ]
    )
    camp_a = _make_campaign(
        tmp_dir / "schema_a",
        cameras=[TOP],
        lengths=[2],
        extra_cols={
            "score": pa.array([1], type=pa.int32()),
            "recorded_date": pa.array([dt.date(2026, 1, 2)], type=pa.date32()),
            "dates": pa.array([[dt.date(2026, 1, 2)]], type=pa.list_(pa.date32())),
            "event": pa.array(
                [{"inner": {"x": 7}, "next.reward": 0.5}], type=nested_type
            ),
            "left": pa.array([{"sub": {"x": 1}}]),
            "right": pa.array([{"sub": {"y": "hi"}}]),
            "meta_struct": pa.array(
                [{"x": 1}],
                type=pa.struct([pa.field("x", pa.int64(), nullable=False)]),
            ),
            "source": ["user_source"],
            "task": ["user_task"],
        },
        episode_tasks=[[]],
    )
    camp_b = _make_campaign(
        tmp_dir / "schema_b",
        cameras=[TOP],
        lengths=[2],
        extra_cols={
            "score": pa.array([10], type=pa.int64()),
            "recorded_date": pa.array(
                [dt.datetime(2026, 1, 3, tzinfo=dt.UTC)],
                type=pa.timestamp("us", tz="UTC"),
            ),
            "meta_struct": pa.array(
                [{"y": 2}],
                type=pa.struct([pa.field("y", pa.int64(), nullable=False)]),
            ),
            "note": ["only_in_b"],
        },
    )

    chain = dc.read_lerobot([camp_a, camp_b], session=test_session)
    assert isinstance(chain.schema["source"], type) and issubclass(
        chain.schema["source"], dc.LeRobotSource
    )
    assert "c0_source" in chain.schema
    assert "c0_task" in chain.schema

    # Cold reload verifies distinct hashed ArrowDataModel names for left & right.
    chain.save("nested_structs_roundtrip")
    for name in [k for k in list(ModelStore.store) if k.startswith("ArrowDataModel_")]:
        ModelStore.store.pop(name, None)
    reloaded = dc.read_dataset("nested_structs_roundtrip", session=test_session)

    rows = reloaded.order_by("uid").to_list(
        "score",
        "note",
        "meta_struct",
        "recorded_date",
        "dates",
        "event",
        "left",
        "right",
        "task",
        "c0_source",
        "c0_task",
    )
    assert rows[0][0] == 1
    assert rows[0][1] is None
    assert (rows[0][2].x, rows[0][2].y) == (1, None)
    assert isinstance(rows[0][3], dt.datetime)
    assert isinstance(rows[0][4][0], dt.datetime)
    assert rows[0][5].inner.x == 7
    assert rows[0][5].next_reward == 0.5
    assert rows[0][6].sub.x == 1
    assert rows[0][7].sub.y == "hi"
    assert rows[0][8] == "user_task"  # tasks=[] falls back to task
    assert rows[0][9] == "user_source"
    assert rows[0][10] == "user_task"
    assert (rows[1][0], rows[1][1], rows[1][2].x, rows[1][2].y) == (
        10,
        "only_in_b",
        None,
        2,
    )

    # Incompatible column types fail fast with a clear ValueError.
    camp_bad = _make_campaign(
        tmp_dir / "schema_bad",
        cameras=[TOP],
        lengths=[2],
        extra_cols={"score": ["not_an_int"]},
    )
    with pytest.raises(ValueError, match="Incompatible episode metadata schemas"):
        dc.read_lerobot([camp_a, camp_bad], session=test_session)

    # Lossy int64 -> float64 promotion raises instead of silently rounding.
    camp_big = _make_campaign(
        tmp_dir / "schema_big",
        cameras=[TOP],
        lengths=[2],
        extra_cols={"big": pa.array([2**53 + 1], type=pa.int64())},
    )
    camp_flt = _make_campaign(
        tmp_dir / "schema_flt",
        cameras=[TOP],
        lengths=[2],
        extra_cols={"big": pa.array([1.5], type=pa.float64())},
    )
    with pytest.raises(ValueError, match="Cannot cast episode metadata column 'big'"):
        dc.read_lerobot([camp_big, camp_flt], session=test_session).to_list()


def test_read_lerobot_intra_campaign_shard_drift_and_videos_only_shard(
    tmp_dir, test_session
):
    camp = _make_campaign(tmp_dir / "drift", cameras=[TOP], lengths=[2, 2])
    shard0 = camp / "meta/episodes/chunk-000/file-000.parquet"
    tbl = pq.read_table(shard0)
    t0 = tbl.slice(0, 1).append_column("w", pa.array([1], type=pa.int32()))
    t1 = tbl.slice(1, 1).append_column("w", pa.array([2], type=pa.int64()))
    pq.write_table(t0, shard0)
    pq.write_table(t1, camp / "meta/episodes/chunk-000/file-001.parquet")

    chain = dc.read_lerobot(camp, session=test_session)
    assert chain.order_by("episode_index").to_values("w") == [1, 2]

    # Episode shard containing only videos/* columns (empty meta_schema).
    vid_only = _make_campaign(tmp_dir / "vid_only", cameras=[TOP], lengths=[2])
    vshard = vid_only / "meta/episodes/chunk-000/file-000.parquet"
    vtbl = pq.read_table(vshard)
    vcols = [c for c in vtbl.column_names if c.startswith("videos/")]
    pq.write_table(vtbl.select(vcols), vshard)

    vchain = dc.read_lerobot(vid_only, session=test_session, missing="keep")
    assert vchain.count() == 1


def test_read_lerobot_merges_different_cameras_and_supports_zero_cameras(
    tmp_dir, test_session
):
    camp_a = _make_campaign(tmp_dir / "cam_a", cameras=[TOP], lengths=[2])
    camp_b = _make_campaign(tmp_dir / "cam_b", cameras=[WRIST], lengths=[2])
    camp_none = _make_campaign(tmp_dir / "cam_none", cameras=[], lengths=[2])
    camp_none_2 = _make_campaign(tmp_dir / "cam_none_2", cameras=[], lengths=[3])

    a = dc.read_lerobot(camp_a, session=test_session)
    b = dc.read_lerobot(camp_b, session=test_session)
    merged = a.merge(b, on="episode_index").save("merged_cams")
    assert merged.count() == 1

    no_cam = dc.read_lerobot(camp_none, session=test_session)
    assert no_cam.count() == 1
    assert "videos" not in no_cam.schema
    assert no_cam.to_values("source.video_fields_json") == ["{}"]
    assert len(no_cam.to_pandas()) == 1
    no_cam.show()
    assert "uid" not in no_cam.select_except("uid").schema

    no_cam_pq = str(tmp_dir / "no_cam.parquet")
    no_cam.to_parquet(no_cam_pq)
    reloaded_no_cam = dc.read_parquet(no_cam_pq, source=False, session=test_session)
    assert reloaded_no_cam.count() == 1
    assert "videos" not in reloaded_no_cam.schema
    assert reloaded_no_cam.to_values("source.video_fields_json") == ["{}"]
    assert reloaded_no_cam.to_values("episode_index") == [0]

    multi_no_cam = dc.read_lerobot([camp_none, camp_none_2], session=test_session)
    assert "videos" not in multi_no_cam.schema
    assert len(multi_no_cam.to_pandas()) == 2

    disjoint = dc.read_lerobot([camp_a, camp_b, camp_none], session=test_session)
    assert len(disjoint.to_pandas()) == 3
    disjoint_pq = str(tmp_dir / "disjoint.parquet")
    disjoint.to_parquet(disjoint_pq)
    reloaded = dc.read_parquet(disjoint_pq, source=False, session=test_session)
    rows = reloaded.order_by("uid").to_list("source", "videos")
    assert len(rows) == 3
    assert json.loads(rows[0][0].video_fields_json) == {TOP: "observation_images_top"}
    assert rows[0][1].observation_images_top is not None
    assert rows[0][1].observation_images_wrist is None
    assert json.loads(rows[1][0].video_fields_json) == {
        WRIST: "observation_images_wrist"
    }
    assert rows[1][1].observation_images_top is None
    assert rows[1][1].observation_images_wrist is not None
    assert json.loads(rows[2][0].video_fields_json) == {}
    assert rows[2][1].observation_images_top is None
    assert rows[2][1].observation_images_wrist is None

    from datachain.lib.dc.lerobot import _videos_model

    assert _videos_model(["a,b"]).__name__ != _videos_model(["a", "b"]).__name__


def test_read_lerobot_parent_dir_dedup_and_validation_errors(tmp_dir, test_session):
    parent = tmp_dir / "parent"
    camp = _make_campaign(parent / "campaign_1", cameras=[TOP], lengths=[2])

    chain = dc.read_lerobot([parent, camp, f"{camp}/"], session=test_session)
    assert chain.count() == 1

    # Literal braces without comma/range are accepted.
    lit = _make_campaign(tmp_dir / "camp_{literal}", cameras=[TOP], lengths=[2])
    assert dc.read_lerobot(lit, session=test_session).count() == 1

    assert dc.read_lerobot(camp, session=test_session, delta=False).count() == 1
    with pytest.raises(ValueError, match="Invalid missing policy"):
        dc.read_lerobot(camp, session=test_session, missing="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="delta is not supported"):
        dc.read_lerobot(camp, session=test_session, delta=True)
    with pytest.raises(ValueError, match="delta is not supported"):
        dc.read_lerobot(camp, session=test_session, delta=False, delta_on="uid")
    with pytest.raises(ValueError, match="delta is not supported"):
        dc.read_lerobot(camp, session=test_session, delta_unsafe=True)
    with pytest.raises(ValueError, match="versions='all'"):
        dc.read_lerobot(camp, session=test_session, versions="all")
    with pytest.raises(ValueError, match="Unsupported keyword arguments"):
        dc.read_lerobot(camp, session=test_session, bogus=1)
    with pytest.raises(ValueError, match="At least one LeRobot campaign root"):
        dc.read_lerobot([], session=test_session)
    for pattern in (
        "s3://bucket/camp_*",
        "s3://bucket/camp_{a,b}",
        "s3://bucket/camp_{1..1}",
        "s3://bucket/camp_{0..999999999}",
        "s3://bucket/c[1]",
    ):
        with pytest.raises(ValueError, match="Glob and brace patterns"):
            dc.read_lerobot(pattern, session=test_session)


def test_lerobot_frames_corrupt_and_truncated_data_files(tmp_dir, test_session):
    no_ids_pq = tmp_dir / "no_ids.parquet"
    pq.write_table(pa.table({"action": [1.0, 2.0]}), no_ids_pq)
    no_ids_file = dc.read_storage(no_ids_pq, session=test_session).to_values("file")[0]
    with pytest.raises(ValueError, match="No frame identifiers to verify"):
        dc.LeRobotFrames(
            file=no_ids_file, start=0, end=2, dataset_from_index=0, episode_index=0
        ).to_arrow()

    # Inferred bounds past EOF still recover via identifier filter fallback.
    shifted_pq = tmp_dir / "shifted.parquet"
    pq.write_table(
        pa.table({"index": [10, 11], "episode_index": [2, 2], "val": [1, 2]}),
        shifted_pq,
    )
    shifted_file = dc.read_storage(shifted_pq, session=test_session).to_values("file")[
        0
    ]
    tbl = dc.LeRobotFrames(
        file=shifted_file, start=5, end=7, dataset_from_index=10, episode_index=2
    ).to_arrow(columns=["val"])
    assert tbl["val"].to_pylist() == [1, 2]

    # Out-of-order indices within the range fail identifier verification.
    unordered_pq = tmp_dir / "unordered.parquet"
    pq.write_table(
        pa.table({"index": [1, 0], "episode_index": [0, 0]}),
        unordered_pq,
    )
    unordered_file = dc.read_storage(unordered_pq, session=test_session).to_values(
        "file"
    )[0]
    with pytest.raises(ValueError, match="Frame identifiers do not match"):
        dc.LeRobotFrames(
            file=unordered_file, start=0, end=2, dataset_from_index=0, episode_index=0
        ).to_arrow()

    # Truncated data file with fewer matching frames than expected fails cleanly.
    short_pq = tmp_dir / "short.parquet"
    pq.write_table(
        pa.table({"index": [0, 1], "episode_index": [0, 0]}),
        short_pq,
    )
    short_file = dc.read_storage(short_pq, session=test_session).to_values("file")[0]
    with pytest.raises(ValueError, match=r"Expected 3 frames.*read 2"):
        dc.LeRobotFrames(
            file=short_file, start=0, end=3, dataset_from_index=0, episode_index=0
        ).to_arrow()

    # Dataset-wide bounds (start=None, end=None) as emitted by lazy read_lerobot.
    assert dc.LeRobotFrames(
        file=shifted_file, dataset_from_index=10, dataset_to_index=12, episode_index=2
    ).to_arrow(columns=["val"])["val"].to_pylist() == [1, 2]
    assert (
        dc.LeRobotFrames(
            file=shifted_file,
            dataset_from_index=10,
            dataset_to_index=12,
            episode_index=2,
        ).length
        == 2
    )
    assert (
        len(
            dc.LeRobotFrames(
                file=shifted_file,
                dataset_from_index=10,
                dataset_to_index=10,
                episode_index=2,
            ).to_arrow(columns=["val"])
        )
        == 0
    )
    with pytest.raises(ValueError, match="Invalid frame bounds"):
        dc.LeRobotFrames(
            file=shifted_file, dataset_from_index=-1, dataset_to_index=2
        ).to_arrow()
    with pytest.raises(ValueError, match="Invalid frame bounds"):
        dc.LeRobotFrames(
            file=shifted_file, dataset_from_index=5, dataset_to_index=3
        ).to_arrow()
    with pytest.raises(ValueError, match="No frame identifiers to verify"):
        dc.LeRobotFrames(
            file=no_ids_file, dataset_from_index=0, dataset_to_index=2, episode_index=0
        ).to_arrow()
    with pytest.raises(ValueError, match="Frame identifiers do not match"):
        dc.LeRobotFrames(
            file=unordered_file,
            dataset_from_index=0,
            dataset_to_index=2,
            episode_index=0,
        ).to_arrow()
    with pytest.raises(ValueError, match=r"Expected 3 frames.*read 2"):
        dc.LeRobotFrames(
            file=short_file, dataset_from_index=0, dataset_to_index=3, episode_index=0
        ).to_arrow()


def test_read_lerobot_container_metadata_and_incomplete_info(tmp_dir, test_session):
    camp = _make_campaign(
        tmp_dir / "containers",
        cameras=[TOP],
        lengths=[2],
        extra_cols={
            "vec": pa.array([[1.0, 2.0]], type=pa.list_(pa.float32(), 2)),
            "big_list": pa.array([[10, 20]], type=pa.large_list(pa.int64())),
            "date_map": pa.array(
                [[("a", dt.date(2026, 1, 2))]],
                type=pa.map_(pa.string(), pa.date32()),
            ),
            "tags": pa.array(
                [[{"k": "v1"}, {"k": "v2"}]],
                type=pa.list_(pa.struct([pa.field("k", pa.string())])),
            ),
        },
    )
    row = dc.read_lerobot(camp, session=test_session).to_list(
        "vec", "big_list", "date_map", "tags"
    )[0]
    assert row[0] == [1.0, 2.0]
    assert row[1] == [10, 20]
    assert row[2]["a"] == "2026-01-02T00:00:00Z"
    assert [t.k for t in row[3]] == ["v1", "v2"]

    # Missing data_path / video_path in meta/info.json reported as issues under keep.
    no_paths = _make_campaign(tmp_dir / "no_paths", cameras=[TOP], lengths=[2])
    info_path = no_paths / "meta/info.json"
    info = json.loads(info_path.read_text())
    del info["data_path"]
    del info["video_path"]
    info_path.write_text(json.dumps(info))
    (issues,) = dc.read_lerobot(
        no_paths, session=test_session, missing="keep"
    ).to_values("issues")
    assert any("missing data_path" in i for i in issues)
    assert any("missing video_path" in i for i in issues)

    # Null data/chunk_index reported as missing shard coordinates.
    null_dc = _make_campaign(tmp_dir / "null_dc", cameras=[TOP], lengths=[2])
    shard = null_dc / "meta/episodes/chunk-000/file-000.parquet"
    tbl = pq.read_table(shard)
    tbl = tbl.set_column(
        tbl.schema.get_field_index("data/chunk_index"),
        "data/chunk_index",
        pa.array([None], type=pa.int64()),
    )
    pq.write_table(tbl, shard)
    (dc_issues,) = dc.read_lerobot(
        null_dc, session=test_session, missing="keep"
    ).to_values("issues")
    assert any("missing shard coordinates" in i for i in dc_issues)

    # Campaign with no meta/episodes/*.parquet files raises ValueError.
    shard.unlink()
    with pytest.raises(ValueError, match=r"No meta/episodes/ parquet files"):
        dc.read_lerobot(null_dc, session=test_session, update=True)


@skip_if_not_sqlite
def test_lerobot_frames_v1_compat_dataset(tmp_dir, test_session, empty_model_store):
    import sqlalchemy

    from datachain.lib.lerobot import _LeRobotFramesV1
    from datachain.lib.model_store import ModelStore

    camp = _make_campaign(tmp_dir / "v1_compat", cameras=[TOP], lengths=[4, 3])
    data_pq = camp / "data/chunk-000/file-000.parquet"
    data_file = dc.read_storage(data_pq, session=test_session).to_values("file")[0]

    f0 = dc.LeRobotFrames(
        file=data_file, start=0, end=4, dataset_from_index=0, episode_index=0
    )
    f1 = dc.LeRobotFrames(
        file=data_file, start=4, end=7, dataset_from_index=4, episode_index=1
    )
    dc.read_values(
        id=[0, 1, 2],
        frames=[f0, f1, None],
        req_frames=[f0, f1, f0],
        output={
            "id": int,
            "frames": dc.LeRobotFrames | None,
            "req_frames": dc.LeRobotFrames,
        },
        session=test_session,
    ).save("legacy_lerobot_v1")

    # Mutate SQLite table and dataset version metadata to match pre-PR07
    # `LeRobotFrames@v1` (no `dataset_to_index` column or field).
    ds = test_session.catalog.get_dataset("legacy_lerobot_v1", versions=None)
    ver = ds.get_version(ds.latest_version)
    wh = test_session.catalog.warehouse
    table_name = wh.dataset_table_name(ds, ver.version)
    with wh.db.transaction():
        wh.db.execute(
            sqlalchemy.text(
                f'ALTER TABLE "{table_name}" DROP COLUMN frames__dataset_to_index'
            )
        )
        wh.db.execute(
            sqlalchemy.text(
                f'ALTER TABLE "{table_name}" DROP COLUMN req_frames__dataset_to_index'
            )
        )
    if table_name in wh.db.metadata.tables:
        wh.db.metadata.remove(wh.db.metadata.tables[table_name])

    schema = dict(ver.feature_schema)
    schema["frames"] = schema["frames"].replace("LeRobotFrames@v2", "LeRobotFrames@v1")
    schema["req_frames"] = "LeRobotFrames@v1"
    cts = dict(schema["_custom_types"])
    v2_ct = dict(cts.pop("LeRobotFrames@v2"))
    v1_fields = {k: v for k, v in v2_ct["fields"].items() if k != "dataset_to_index"}
    v1_fields["start"] = "int"
    v1_fields["end"] = "int"
    v1_bases = [
        ["LeRobotFrames@v1" if x == "LeRobotFrames@v2" else x for x in b]
        for b in v2_ct.get("bases", [])
    ]
    cts["LeRobotFrames@v1"] = {
        **v2_ct,
        "name": "LeRobotFrames@v1",
        "fields": v1_fields,
        "bases": v1_bases,
    }
    schema["_custom_types"] = cts
    new_ver_schema = {
        k: (v() if isinstance(v, type) else v).to_dict()
        for k, v in ver.schema.items()
        if k not in ("frames__dataset_to_index", "req_frames__dataset_to_index")
    }
    test_session.catalog.metastore.update_dataset_version(
        ds, ds.latest_version, feature_schema=schema, schema=new_ver_schema
    )

    ModelStore.store.clear()
    reloaded = dc.read_dataset("legacy_lerobot_v1", session=test_session)
    assert reloaded.schema["req_frames"] is _LeRobotFramesV1
    assert ModelStore.get("LeRobotFrames", 1) is _LeRobotFramesV1
    assert ModelStore.get("LeRobotFrames", 2) is dc.LeRobotFrames
    assert len(reloaded.to_list()) == 3

    rows = sorted(reloaded.to_list("id", "frames", "req_frames"), key=lambda r: r[0])
    (_, opt0, req0), (_, opt1, req1), (_, opt2, req2) = rows
    assert opt2 is None
    for fr in (opt0, opt1, req0, req1, req2):
        assert type(fr) is dc.LeRobotFrames
        assert fr.dataset_to_index is None
    assert opt0.length == 4
    assert opt1.length == 3
    assert opt0.to_arrow(columns=["index"])["index"].to_pylist() == [0, 1, 2, 3]
    assert opt1.to_arrow(columns=["index"])["index"].to_pylist() == [4, 5, 6]
    assert req0.to_arrow(columns=["index"])["index"].to_pylist() == [0, 1, 2, 3]


def test_read_lerobot_cameraless_metadata_column_named_videos(tmp_dir, test_session):
    camp = _make_campaign(
        tmp_dir / "cameraless_videos",
        cameras=[],
        lengths=[2, 3],
        extra_cols={"videos": [42, 99], "after_videos": [100, 200]},
    )
    chain = dc.read_lerobot(camp, session=test_session)
    assert chain.order_by("episode_index").to_list(
        "episode_index", "videos", "after_videos"
    ) == [(0, 42, 100), (1, 99, 200)]
    # Full row materialization also aligns every column cleanly.
    full = chain.order_by("episode_index").to_list()
    assert len(full) == 2


def test_read_lerobot_nested_maps_and_lists_of_structs(tmp_dir, test_session):
    from datachain.lib.lerobot import _leaf_array

    camp = _make_campaign(
        tmp_dir / "nested_maps",
        cameras=[],
        lengths=[2, 3],
        extra_cols={
            "list_of_maps": pa.array(
                [[[("k1", 1)]], [[("k2", 2)]]],
                type=pa.list_(pa.map_(pa.string(), pa.int64())),
            ),
            "list_struct_map": pa.array(
                [[{"m": [("k1", 1)]}], [{"m": [("k2", 2)]}]],
                type=pa.list_(
                    pa.struct([pa.field("m", pa.map_(pa.string(), pa.int64()))])
                ),
            ),
            "struct_list_map": pa.array(
                [{"ms": [[("k1", 1)]]}, {"ms": [[("k2", 2)]]}],
                type=pa.struct(
                    [pa.field("ms", pa.list_(pa.map_(pa.string(), pa.int64())))]
                ),
            ),
            "nested_grid": pa.array(
                [
                    {"grid": [[{"x": 1}, {"x": 2}], [{"x": 3}]]},
                    {"grid": [[{"x": 4}]]},
                ],
                type=pa.struct(
                    [
                        pa.field(
                            "grid",
                            pa.list_(pa.list_(pa.struct([pa.field("x", pa.int64())]))),
                        )
                    ]
                ),
            ),
        },
    )
    rows = (
        dc.read_lerobot(camp, session=test_session)
        .order_by("episode_index")
        .to_list(
            "episode_index",
            "list_of_maps",
            "list_struct_map",
            "struct_list_map",
            "nested_grid",
        )
    )
    (ep0, lom0, lsm0, slm0, grid0), (ep1, lom1, lsm1, slm1, grid1) = rows
    assert (ep0, ep1) == (0, 1)

    # list<map<string, int64>> round-trips as exact dicts, not 2-element lists.
    assert lom0 == [{"k1": 1}]
    assert lom1 == [{"k2": 2}]

    # list<struct<m: map<...>>> and struct<ms: list<map<...>>> have no cross-row
    # None key pollution.
    assert [item.m for item in lsm0] == [{"k1": 1}]
    assert [item.m for item in lsm1] == [{"k2": 2}]
    assert slm0.ms == [{"k1": 1}]
    assert slm1.ms == [{"k2": 2}]

    # struct<grid: list<list<struct<x: int64>>>> round-trips cleanly.
    assert [[cell.x for cell in r] for r in grid0.grid] == [[1, 2], [3]]
    assert [[cell.x for cell in r] for r in grid1.grid] == [[4]]

    # _leaf_array handles heterogeneous value types per key via pa.json_().
    hetero = _leaf_array([[{"k": 1}], [{"k": "two"}]], is_json=True)
    assert isinstance(hetero.type, pa.JsonType)
    assert [json.loads(v) for v in hetero.storage.to_pylist()] == [
        [{"k": 1}],
        [{"k": "two"}],
    ]

    # Duplicate keys in list<map<...>> are rejected under maps_as_pydicts="strict".
    dup_camp = _make_campaign(
        tmp_dir / "dup_map_keys",
        cameras=[],
        lengths=[2],
        extra_cols={
            "list_of_maps": pa.array(
                [[[("k1", 1), ("k1", 2)]]],
                type=pa.list_(pa.map_(pa.string(), pa.int64())),
            ),
        },
    )
    with pytest.raises(KeyError, match="duplicate"):
        dc.read_lerobot(dup_camp, session=test_session).to_list()


def test_read_lerobot_duplicate_episode_index_across_shards(tmp_dir, test_session):
    camp = _make_campaign(
        tmp_dir / "dup_ep_shards",
        cameras=[],
        lengths=[2, 2],
        shards_split=[(0, 1), (1, 2)],
    )
    # Overwrite shard 1 so both shard 0 and shard 1 contain episode_index=0.
    s1 = camp / "meta/episodes/chunk-000/file-001.parquet"
    tbl = pq.read_table(s1)
    tbl = tbl.set_column(
        tbl.schema.get_field_index("episode_index"),
        "episode_index",
        pa.array([0], type=pa.int64()),
    )
    pq.write_table(tbl, s1)
    with pytest.raises(ValueError, match="Duplicate episode_index"):
        dc.read_lerobot(camp, session=test_session).to_list()

    # Independent campaigns with identical episode_index=0 do not collide.
    camp_a = _make_campaign(tmp_dir / "dup_ok_a", cameras=[], lengths=[2])
    camp_b = _make_campaign(tmp_dir / "dup_ok_b", cameras=[], lengths=[2])
    assert sorted(
        dc.read_lerobot([camp_a, camp_b], session=test_session).to_values(
            "episode_index"
        )
    ) == [0, 0]


def test_lerobot_frames_to_arrow_single_footer_read_and_pruning(
    tmp_dir, test_session, mocker
):
    from datachain.client.fsspec import Client

    camp = _make_campaign(
        tmp_dir / "single_footer",
        cameras=[],
        lengths=[2, 2, 2],
        row_group_size=2,
    )
    data_pq = camp / "data/chunk-000/file-000.parquet"
    file_size = data_pq.stat().st_size
    data_file = dc.read_storage(data_pq, session=test_session).to_values("file")[0]

    tail_reads: list[tuple[int, int]] = []
    orig_open = Client.open_object

    class _CountingStream:
        def __init__(self, inner):
            self._inner = inner

        def read(self, n=-1):
            pos = self._inner.tell()
            data = self._inner.read(n)
            if pos + len(data) == file_size:
                tail_reads.append((pos, len(data)))
            return data

        def __getattr__(self, attr):
            return getattr(self._inner, attr)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

    def _spy_open(self, file, *args, **kwargs):
        return _CountingStream(orig_open(self, file, *args, **kwargs))

    mocker.patch.object(Client, "open_object", _spy_open)
    rg_spy = mocker.spy(pq.ParquetFile, "read_row_groups")

    frames = dc.LeRobotFrames(
        file=data_file,
        dataset_from_index=2,
        dataset_to_index=4,
        episode_index=1,
    )
    tbl = frames.to_arrow(columns=["index", "action"])
    assert tbl["index"].to_pylist() == [2, 3]
    # Footer (trailing 8 bytes / metadata at EOF) is read only once.
    assert len(tail_reads) == 1
    # Row groups 0 and 2 were pruned; only row group 1 was read.
    assert rg_spy.call_count == 1
    assert rg_spy.call_args[0][1] == [1]

    # Missing stats (write_statistics=False) still reads matching rows cleanly.
    no_stats_pq = tmp_dir / "no_stats.parquet"
    pq.write_table(
        pa.table({"index": [0, 1, 2, 3], "episode_index": [0, 0, 1, 1]}),
        no_stats_pq,
        row_group_size=2,
        write_statistics=False,
    )
    no_stats_file = dc.read_storage(no_stats_pq, session=test_session).to_values(
        "file"
    )[0]
    assert dc.LeRobotFrames(
        file=no_stats_file,
        dataset_from_index=2,
        dataset_to_index=4,
        episode_index=1,
    ).to_arrow(columns=["index"])["index"].to_pylist() == [2, 3]

    # All-null row group is pruned and matching row group is read; non-matching
    # range raises expected count error.
    null_rg_pq = tmp_dir / "null_rg.parquet"
    pq.write_table(
        pa.table(
            {
                "index": pa.array([None, None, 2, 3], type=pa.int64()),
                "episode_index": pa.array([None, None, 1, 1], type=pa.int64()),
            }
        ),
        null_rg_pq,
        row_group_size=2,
    )
    null_rg_file = dc.read_storage(null_rg_pq, session=test_session).to_values("file")[
        0
    ]
    rg_spy.reset_mock()
    assert dc.LeRobotFrames(
        file=null_rg_file,
        dataset_from_index=2,
        dataset_to_index=4,
        episode_index=1,
    ).to_arrow(columns=["index"])["index"].to_pylist() == [2, 3]
    assert rg_spy.call_args[0][1] == [1]
    with pytest.raises(ValueError, match=r"Expected 2 frames.*read 0"):
        dc.LeRobotFrames(
            file=null_rg_file,
            dataset_from_index=10,
            dataset_to_index=12,
            episode_index=9,
        ).to_arrow()


def test_lerobot_open_shard_raises_on_deleted_file_cached_footer(tmp_dir, test_session):
    from datachain.lib.file import FileError
    from datachain.lib.lerobot import LeRobotGenerator, _shard_key, read_shard_schemas

    camp = _make_campaign(tmp_dir / "deleted_shard", cameras=[], lengths=[2])
    shard_path = camp / "meta/episodes/chunk-000/file-000.parquet"
    shard = dc.read_storage(shard_path, session=test_session).to_values("file")[0]
    unified, shard_meta, _, _ = read_shard_schemas([shard])
    deleted = shard.model_copy(update={"is_deleted": True})
    deleted._set_stream(test_session.catalog)
    assert _shard_key(deleted) in shard_meta

    gen = LeRobotGenerator(
        input_schema=unified,
        meta_cols={},
        all_video_keys=(),
        campaigns={},
        shard_campaigns={},
        shard_meta=shard_meta,
    )
    with pytest.raises(FileError, match="object was deleted"):
        gen._open_shard(deleted)


def test_mixed_version_episode_map_and_split(tmp_dir, test_session):
    from datachain.toolkit import train_test_split
    from tests.func.test_read_lerobot import _v2_campaign

    left = _v2_campaign(tmp_dir / "a")
    right = _make_campaign(tmp_dir / "b", cameras=[], lengths=[1, 4])
    chain = dc.read_lerobot([left, right], session=test_session)
    mapped = chain.map(n_frames=lambda frames: frames.length, output=int)
    parts = train_test_split(mapped, [0.5, 0.5], seed=0, exact=True)
    rows = [part.to_list("uid", "length", "n_frames") for part in parts]
    assert [len(part) for part in rows] == [2, 2]
    assert sorted(row for part in rows for row in part) == [
        (f"{left.as_uri()}:0", 2, 2),
        (f"{left.as_uri()}:1", 3, 3),
        (f"{right.as_uri()}:0", 1, 1),
        (f"{right.as_uri()}:1", 4, 4),
    ]
    assert "n_frames" not in chain.schema
