import json
import os
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import datachain as dc
from datachain.client.fsspec import Client
from datachain.evals import Issue, Outcome
from datachain.fs.utils import path_to_fsspec_uri
from tests.utils import e2e_subprocess_env

DATA = "data/chunk-{chunk_index:03}/file-{file_index:03}.parquet"
VIDEO = "videos/{video_key}/chunk-{chunk_index:03}/file-{file_index:03}.mp4"


def _info(root, cameras):
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    features = {k: {"dtype": "video", "shape": [8, 8, 3]} for k in cameras}
    features["action"] = {"dtype": "float32", "names": ["speed"]}
    (root / "meta/info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "fps": 20,
                "robot_type": "arm",
                "features": features,
                "data_path": DATA,
                "video_path": VIDEO,
            }
        )
    )
    (root / "meta/stats.json").write_text("{}")
    pq.write_table(
        pa.table({"__index_level_0__": [root.name], "task_index": [0]}),
        root / "meta/tasks.parquet",
    )


def _shard(root, shard, episodes, cameras):
    rows = []
    for episode, file_index, success in episodes:
        row = {
            "episode_index": episode,
            "length": 2,
            "task_index": 0,
            "dataset_from_index": episode * 2,
            "dataset_to_index": episode * 2 + 2,
            "data/chunk_index": 0,
            "data/file_index": file_index,
            "success": success,
        }
        data = root / DATA.format(chunk_index=0, file_index=file_index)
        data.parent.mkdir(parents=True, exist_ok=True)
        if not data.exists():
            pq.write_table(pa.table({"index": [episode * 2, episode * 2 + 1]}), data)
        for key in cameras:
            prefix = f"videos/{key}/"
            row.update(
                {
                    prefix + "chunk_index": 0,
                    prefix + "file_index": file_index,
                    prefix + "from_timestamp": 0.0,
                    prefix + "to_timestamp": 0.1,
                }
            )
            video = root / VIDEO.format(
                video_key=key, chunk_index=0, file_index=file_index
            )
            video.parent.mkdir(parents=True, exist_ok=True)
            video.write_bytes(b"unread video payload")
        rows.append(row)
    pq.write_table(
        pa.Table.from_pylist(rows),
        root / f"meta/episodes/chunk-000/file-{shard:03}.parquet",
    )


def test_campaigns_and_file_local_frames(tmp_path, test_session, mocker):
    left, right = tmp_path / "left", tmp_path / "right"
    _info(left, ["wrist", "top"])
    _shard(left, 0, [(0, 0, True), (1, 1, False)], ["top", "wrist"])
    _shard(left, 1, [(2, 1, None)], ["wrist", "top"])
    _info(right, ["front"])
    _shard(right, 0, [(0, 0, True)], ["front"])
    data = left / DATA.format(chunk_index=0, file_index=1)
    data.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"index": [2, 3, 4, 5], "extra": [0] * 4}), data, row_group_size=3
    )
    spy = mocker.spy(Client, "open_object")
    download = mocker.spy(Client, "_download")
    chain = dc.read_lerobot([right, left.as_uri() + "/"], session=test_session).save(
        "robots"
    )
    assert list(chain.schema["videos"].model_fields) == ["front", "top", "wrist"]
    rows = chain.order_by("uid").to_list(
        "uid", "source", "task", "frames", "videos", "outcome", "issues"
    )
    assert [row[0] for row in rows] == [f"{left.as_uri()}:{i}" for i in range(3)] + [
        f"{right.as_uri()}:0"
    ]
    _, source, task, frames, videos, outcome, issues = rows[2]
    assert isinstance(source, dc.LeRobotSource)
    assert (source.uri, source.name, source.fps, source.robot_type) == (
        left.as_uri(),
        "left",
        20,
        "arm",
    )
    assert json.loads(source.features_json)["action"]["names"] == ["speed"]
    assert source.tasks_file.path.endswith("meta/tasks.parquet")
    assert source.stats.path.endswith("meta/stats.json")
    assert task == "left" and rows[3][2] == "right"
    assert videos.front is None and videos.top is not None and issues == []
    assert rows[0][5] == Outcome(status="success")
    assert rows[1][5] == Outcome(status="failure") and outcome is None
    assert all("meta/" in call.args[1].path for call in spy.call_args_list)
    download.assert_not_called()
    assert isinstance(frames, dc.LeRobotFrames)
    assert (frames.start, frames.end) == (2, 4)
    assert frames.file.path.endswith("data/chunk-000/file-001.parquet")
    assert frames.to_pandas(["index"]).to_dict("list") == {"index": [4, 5]}
    with pytest.raises(KeyError, match="no_such_col"):
        frames.to_pandas(["no_such_col"])


@pytest.mark.parametrize("missing", ["keep", "skip", "raise"])
def test_missing(tmp_path, test_session, missing):
    _info(tmp_path, ["top"])
    _shard(tmp_path, 0, [(0, 0, True), (1, 1, False)], ["top"])
    path = VIDEO.format(video_key="top", chunk_index=0, file_index=1)
    (tmp_path / path).unlink()
    chain = dc.read_lerobot(tmp_path, session=test_session, missing=missing)
    if missing == "raise":
        with pytest.raises(FileNotFoundError, match="missing video"):
            chain.to_list()
    elif missing == "skip":
        assert chain.to_values("episode_index") == [0]
    else:
        [(top, issues)] = chain.filter(dc.C("episode_index") == 1).to_list(
            "videos.top", "issues"
        )
        assert top is None and len(issues) == 1
        assert isinstance(issues[0], Issue)
        assert issues[0].kind == "missing_video" and issues[0].file.path == path


def test_delta_append_and_widen(tmp_path, test_session, mocker):
    left, right = tmp_path / "left", tmp_path / "right"
    for root in [left, right]:
        _info(root, ["top"])
        _shard(root, 0, [(0, 0, True)], ["top"])

    def save():
        return dc.read_lerobot([left, right], delta=True, session=test_session).save(
            "eps"
        )

    assert save().count() == 2
    spy = mocker.spy(Client, "open_object")
    _shard(left, 1, [(1, 0, False)], ["top"])
    assert save().count() == 3
    assert not any(
        c.args[1].path.endswith("file-000.parquet") for c in spy.call_args_list
    )
    spy.reset_mock()
    _info(right, ["wrist", "top"])
    assert save().to_values("videos.wrist") == [None, None, None]
    _shard(right, 2, [(1, 0, True)], ["top", "wrist"])
    chain = save()
    rows = chain.order_by("uid").to_list("videos.wrist", "frames.start")
    assert [wrist is not None for wrist, _ in rows] == [False, False, False, True]
    assert [start for _, start in rows] == [0, 2, 0, 2]
    assert not any(
        c.args[1].path.endswith(("file-000.parquet", "file-001.parquet", ".mp4"))
        for c in spy.call_args_list
    )


def test_single_campaign_without_cameras(tmp_path, test_session):
    _info(tmp_path, [])
    _shard(tmp_path, 0, [(0, 0, "false")], [])
    chain = dc.read_lerobot(tmp_path, delta=True, session=test_session).save("no_video")
    [(video, issues, status)] = chain.to_list("videos", "issues", "outcome.status")
    assert status == "failure"
    assert video.model_dump() == {}
    assert issues == []


def test_metadata_name_collision_and_nested_columns(tmp_path, test_session):
    _info(tmp_path, ["top"])
    _shard(tmp_path, 0, [(0, 0, True)], ["top"])
    shard = tmp_path / "meta/episodes/chunk-000/file-000.parquet"
    table = pq.read_table(shard).append_column("task", pa.array(["pick"]))
    pq.write_table(table.append_column("custom", pa.array([{"attempt": 3}])), shard)
    chain = dc.read_lerobot(tmp_path, session=test_session)
    assert chain.to_list("task", "c0_task", "custom.attempt") == [("pick", "pick", 3)]


def test_fresh_process_delta(tmp_path, catalog_tmpfile):
    root = tmp_path / "campaign"
    _info(root, ["top"])
    _shard(root, 0, [(0, 0, True)], ["top"])
    script = """
import sys
from unittest.mock import patch
import datachain as dc
from datachain.client.fsspec import Client

root, version = sys.argv[1:]
opened = []
original = Client.open_object
def traced(client, file, **kwargs):
    opened.append(file.path)
    return original(client, file, **kwargs)

with patch.object(Client, "open_object", traced):
    ds = dc.read_lerobot(root, delta=True).save("episodes")
    rows = ds.order_by("episode_index").to_list("frames", "videos")
    assert all(isinstance(frames, dc.LeRobotFrames) for frames, _ in rows)
    if version == "2":
        assert len(rows) == 2
        assert rows[0][1].front is None and rows[1][1].front is not None
        assert list(ds.schema["videos"].model_fields) == ["front", "top"]
        assert rows[1][0].start == 2
        assert not any(p.endswith("file-000.parquet") for p in opened), opened
"""
    src = str(Path(dc.__file__).resolve().parents[1])
    env = {
        **e2e_subprocess_env(catalog_tmpfile),
        "PYTHONPATH": src,
        "DATACHAIN_DIR": str(tmp_path / "state"),
    }
    env.pop("DATACHAIN_JOB_ID", None)
    for version in ("1", "2"):
        if version == "2":
            (tmp_path / "state/cache").rename(tmp_path / "previous_cache")
            (tmp_path / "state/cache").mkdir()
            _info(root, ["top", "front"])
            _shard(root, 1, [(1, 0, True)], ["top", "front"])
        subprocess.run(  # noqa: S603
            [sys.executable, "-c", script, str(root), version],
            env=env,
            cwd=tmp_path,
            check=True,
            timeout=60,
        )


def test_delta_companions(tmp_path, test_session, mocker):
    _info(tmp_path, ["top"])
    _shard(tmp_path, 0, [(0, 0, True)], ["top"])
    _shard(tmp_path, 1, [(1, 1, True)], ["top"])
    first = tmp_path / VIDEO.format(video_key="top", chunk_index=0, file_index=0)
    second = tmp_path / VIDEO.format(video_key="top", chunk_index=0, file_index=1)
    data = tmp_path / DATA.format(chunk_index=0, file_index=0)
    second.unlink()

    indexed = []

    def track(episode_index: int) -> int:
        indexed.append(episode_index)
        return episode_index

    def save():
        return (
            dc.read_lerobot(tmp_path, session=test_session, delta=True)
            .map(seen=track)
            .save("eps")
        )

    old = (
        save().order_by("episode_index").to_list("videos.top", "frames.file", "issues")
    )
    assert old[1][0] is None and [issue.kind for issue in old[1][2]] == [
        "missing_video"
    ]
    opened = mocker.spy(Client, "open_object")
    first.write_bytes(b"modified")
    second.write_bytes(b"appeared")
    result = save()
    new = result.order_by("episode_index").to_list(
        "videos.top", "frames.file", "issues"
    )
    assert new[0][0].video.etag != old[0][0].video.etag
    assert new[0][0].video.size == first.stat().st_size != old[0][0].video.size
    assert new[1][0].video.size == second.stat().st_size and new[1][2] == []
    indexed.clear()
    times = data.stat()
    pq.write_table(pa.table({"index": list(range(100))}), data)
    os.utime(data, ns=(times.st_atime_ns, times.st_mtime_ns))
    result = save()
    assert indexed == [0]
    (updated,) = result.filter(dc.C("episode_index") == 0).to_values("frames.file")
    assert updated.etag == old[0][1].etag
    assert updated.size == data.stat().st_size != old[0][1].size
    assert save().version == result.version
    opened.assert_not_called()

    marker = tmp_path / "meta/info.json"
    info = json.loads(marker.read_text())
    info["fps"] = 30
    marker.write_text(json.dumps(info))
    assert save().to_values("source.fps") == [30, 30]
    assert [c.args[1].path for c in opened.call_args_list] == ["meta/info.json"]


def test_missing_camera_columns_and_delta_guards(tmp_path, test_session):
    left, right = tmp_path / "left", tmp_path / "right"
    for root in (left, right):
        _info(root, ["top"])
        _shard(root, 0, [(0, 0, True)], ["top"])

    def read(roots, delta, missing="raise"):
        return dc.read_lerobot(
            roots,
            delta=delta,
            session=test_session,
            settings={"prefetch": 7},
            missing=missing,
        )

    chain = read([left, right], True)
    assert chain._settings.prefetch == 7
    with pytest.raises(NotImplementedError, match="delta_unsafe"):
        chain.distinct("uid")
    chain.save("eps")
    _info(left, ["top", "new"])
    for delta in (True, False):
        with pytest.raises(FileNotFoundError, match="missing video for new"):
            read([left, right], delta).to_list()
        kept = read([left, right], delta, missing="keep")
        if delta:
            kept = kept.save("eps")
        kept_rows = kept.order_by("uid").to_list("source_name", "videos.new", "issues")
        assert [(src, vid, [i.kind for i in iss]) for src, vid, iss in kept_rows] == [
            ("left", None, ["missing_video"]),
            ("right", None, []),
        ]
        assert read([left, right], delta, missing="skip").to_values("source_name") == [
            "right"
        ]
    _info(left, ["top"])
    assert read([left], True).save("eps").to_values("uid") == [f"{left.as_uri()}:0"]
    assert read([left, right], True).save("eps").count() == 2
    assert read([left], True).save("eps").to_values("uid") == [f"{left.as_uri()}:0"]


@pytest.mark.parametrize("bads", [[float("nan"), 0.7], ["partial"]])
def test_invalid_outcome(tmp_path, test_session, bads):
    _info(tmp_path, [])
    episodes = [(i, 0, bad) for i, bad in enumerate(bads)] + [(len(bads), 0, None)]
    _shard(tmp_path, 0, episodes, [])
    shard = tmp_path / "meta/episodes/chunk-000/file-000.parquet"
    table = pq.read_table(shard).append_column(
        "episode_success", pa.array([False] * len(bads) + [True])
    )
    pq.write_table(table, shard)
    rows = (
        dc.read_lerobot(tmp_path, session=test_session)
        .order_by("episode_index")
        .to_list("outcome", "issues")
    )
    for outcome, issues in rows[:-1]:
        assert outcome is None
        assert [i.kind for i in issues] == ["invalid_outcome"]
    assert rows[-1] == (Outcome(status="success"), [])


def test_task_fallback(tmp_path, test_session):
    left, right = tmp_path / "left", tmp_path / "right"
    for root in (left, right):
        _info(root, [])
    _shard(left, 0, [(0, 0, True)], [])
    pq.write_table(
        pa.table(
            {
                "task": pa.array([None], type=pa.string()),
                "__index_level_0__": ["fallback_task"],
                "task_index": [0],
            }
        ),
        left / "meta/tasks.parquet",
    )
    _shard(right, 0, [(0, 0, True), (1, 0, True)], [])
    shard = right / "meta/episodes/chunk-000/file-000.parquet"
    table = pq.read_table(shard).append_column(
        "tasks", pa.array([None, None], type=pa.list_(pa.string()))
    )
    pq.write_table(table.append_column("task", pa.array([None, "pick"])), shard)
    pq.write_table(pa.table({"task": ["unindexed"]}), right / "meta/tasks.parquet")

    rows = (
        dc.read_lerobot([left, right], session=test_session)
        .order_by("source_name", "episode_index")
        .to_list("source_name", "task")
    )
    assert rows == [
        ("left", "fallback_task"),
        ("right", None),
        ("right", "pick"),
    ]


@pytest.mark.parametrize(
    "problem",
    ["missing", "data/chunk_index", "data/file_index", "dataset_from_index"],
)
def test_missing_data(tmp_path, test_session, problem):
    _info(tmp_path, [])
    _shard(tmp_path, 0, [(0, 0, True), (1, 1, False)], [])
    if problem == "missing":
        (tmp_path / DATA.format(chunk_index=0, file_index=1)).unlink()
    else:
        shard = tmp_path / "meta/episodes/chunk-000/file-000.parquet"
        table = pq.read_table(shard)
        pq.write_table(
            table.set_column(
                table.schema.get_field_index(problem), problem, pa.array([0, None])
            ),
            shard,
        )

    def read(missing):
        return dc.read_lerobot(tmp_path, session=test_session, missing=missing)

    rows = read("keep").order_by("episode_index").to_list("frames", "issues")
    assert rows[0][0] is not None and rows[0][1] == []
    assert rows[1][0] is None and [i.kind for i in rows[1][1]] == ["missing_data"]
    assert read("skip").to_values("episode_index") == [0]
    with pytest.raises(FileNotFoundError, match="missing data"):
        read("raise").to_list()


@pytest.mark.parametrize(
    ("data", "columns", "match"),
    [
        ({"index": [0]}, None, r"Expected 2 frames.*read 1"),
        ({"index": [0, 1], "episode_index": [0, 1]}, ["index"], "Expected 2 frames"),
    ],
)
def test_frames_validation_errors(tmp_path, test_session, data, columns, match):
    _info(tmp_path, [])
    _shard(tmp_path, 0, [(0, 0, True)], [])
    pq.write_table(pa.table(data), tmp_path / DATA.format(chunk_index=0, file_index=0))
    (frames,) = dc.read_lerobot(tmp_path, session=test_session).to_values("frames")
    with pytest.raises(ValueError, match=match):
        frames.to_pandas(columns) if columns is None else frames.to_arrow(columns)


def test_nested_root_literal_glob_and_schema_promotion(tmp_path, test_session):
    root = tmp_path / "campaign[12]?*"
    _info(root, [])
    for i, (integer, sequence) in enumerate(
        [(pa.int32(), pa.list_), (pa.int64(), pa.large_list)]
    ):
        _shard(root, i, [(i, i, True)], [])
        shard = root / f"meta/episodes/chunk-000/file-{i:03}.parquet"
        table = pq.read_table(shard).append_column("label", pa.array([i], type=integer))
        pq.write_table(
            table.append_column("labels", pa.array([[i]], type=sequence(integer))),
            shard,
        )
    for path in (tmp_path, root):
        ds = dc.read_lerobot(path, session=test_session).order_by("episode_index")
        assert ds.to_list("source_uri", "label", "labels") == [
            (path_to_fsspec_uri(os.fspath(root)), i, [i]) for i in range(2)
        ]


def test_camera_widens_when_delta_replay_has_no_episodes(tmp_path, test_session):
    left, right = tmp_path / "left", tmp_path / "right"
    for root in (left, right):
        _info(root, [])
        _shard(root, 0, [(0, 0, True)], [])
    (right / DATA.format(chunk_index=0, file_index=0)).unlink()

    def save():
        return dc.read_lerobot(
            [left, right], delta=True, session=test_session, missing="skip"
        ).save("eps")

    assert save().count() == 1
    _info(right, ["front"])
    assert save().to_list("source_name", "videos.front") == [("left", None)]


def test_delta_saves_its_planned_snapshot(tmp_path, test_session):
    _info(tmp_path, ["top"])
    _shard(tmp_path, 0, [(0, 0, True)], ["top"])
    video = tmp_path / VIDEO.format(video_key="top", chunk_index=0, file_index=0)

    def read():
        return dc.read_lerobot(tmp_path, session=test_session, delta=True)

    read().save("eps")
    video.write_bytes(b"second")
    second = read()
    video.write_bytes(b"third")
    third = read()
    assert second.save("eps").to_values("videos.top.video.size") == [6]
    assert third.save("eps").to_values("videos.top.video.size") == [5]


def test_heterogeneous_types_and_non_nullable_column(tmp_path, test_session):
    left, right = tmp_path / "left", tmp_path / "right"
    _info(left, [])
    _shard(left, 0, [(0, 0, True)], [])
    shard_l = left / "meta/episodes/chunk-000/file-000.parquet"
    tbl_l = pq.read_table(shard_l).append_column(
        pa.field("only_left", pa.int64(), nullable=False), pa.array([42])
    )
    pq.write_table(tbl_l, shard_l)

    _info(right, [])
    _shard(right, 0, [(0, 0, 0)], [])

    chain = dc.read_lerobot([left, right], session=test_session).order_by("source_name")
    assert chain.to_list("source_name", "outcome", "only_left") == [
        ("left", Outcome(status="success"), 42),
        ("right", Outcome(status="failure"), None),
    ]


def test_read_validation_errors(tmp_path, test_session):
    _info(tmp_path, [])
    _shard(tmp_path, 0, [(0, 0, True)], [])
    with pytest.raises(ValueError, match="delta_unsafe"):
        dc.read_lerobot(tmp_path, session=test_session, delta_unsafe=True)
    info_file = tmp_path / "meta/info.json"
    info = json.loads(info_file.read_text())
    info["data_path"] = "data/{chunk_index.__class__}/file-{file_index:03}.parquet"
    info_file.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="unsupported data_path"):
        dc.read_lerobot(tmp_path, session=test_session)


@pytest.mark.parametrize("identifier", ["index", "episode_index"])
def test_frames_after_first_metadata_shard_removed(
    tmp_path, test_session, mocker, identifier
):
    _info(tmp_path, [])
    for i in range(2):
        _shard(tmp_path, i, [(i, 0, True)], [])
    data = tmp_path / DATA.format(chunk_index=0, file_index=0)
    pq.write_table(
        pa.table(
            {
                identifier: [0, 1, 2, 3] if identifier == "index" else [0, 0, 1, 1],
                "action": [10, 11, 12, 13],
            }
        ),
        data,
        row_group_size=1,
    )
    opened = mocker.spy(Client, "open_object")

    def save():
        return dc.read_lerobot(tmp_path, session=test_session, delta=True).save("eps")

    assert save().count() == 2
    (tmp_path / "meta/episodes/chunk-000/file-000.parquet").unlink()
    [(episode, frames)] = save().to_list("episode_index", "frames")
    assert episode == 1
    assert all("meta/" in c.args[1].path for c in opened.call_args_list)
    assert frames.to_pandas(["action"]).to_dict("list") == {"action": [12, 13]}
    assert frames.to_arrow(["action"]).to_pydict() == {"action": [12, 13]}


def test_explicit_frame_bounds_without_identifiers(tmp_path, test_session):
    _info(tmp_path, [])
    _shard(tmp_path, 0, [(0, 0, True)], [])
    data = tmp_path / DATA.format(chunk_index=0, file_index=0)
    pq.write_table(pa.table({"action": [10, 11]}), data)
    (inferred,) = dc.read_lerobot(tmp_path, session=test_session).to_values("frames")
    with pytest.raises(ValueError, match="No frame identifiers"):
        inferred.to_pandas()

    frame_range = dc.LeRobotFrames(file=inferred.file, start=1, end=2)
    dc.read_records(
        [{"frames": frame_range}],
        schema={"frames": dc.LeRobotFrames},
        session=test_session,
    ).save("frame_ranges")
    (stored,) = dc.read_dataset("frame_ranges", session=test_session).to_values(
        "frames"
    )
    assert stored.to_pandas().to_dict("list") == {"action": [11]}


def test_delta_reuses_latest_shard_manifest(tmp_path, test_session):
    _info(tmp_path, [])
    _shard(tmp_path, 0, [(0, 0, True)], [])

    def save():
        return dc.read_lerobot(tmp_path, session=test_session, delta=True).save("eps")

    def version_count():
        store = test_session.catalog.metastore
        (manifest,) = [
            ds
            for ds in store.list_datasets(store.listing_project.id)
            if ds.name.startswith("lerobot_shards_")
        ]
        return len(manifest.versions)

    for _ in range(3):
        assert save().count() == 1
        assert version_count() == 1
    _shard(tmp_path, 1, [(1, 1, True)], [])
    assert save().count() == 2
    (tmp_path / "meta/episodes/chunk-000/file-001.parquet").unlink()
    assert save().to_values("episode_index") == [0]
    assert version_count() == 3


def test_nullable_struct_across_campaigns(tmp_path, test_session):
    left, right = tmp_path / "left", tmp_path / "right"
    for root in (left, right):
        _info(root, [])
    _shard(left, 0, [(0, 0, True), (1, 1, True), (2, 2, True)], [])
    _shard(right, 0, [(0, 0, True)], [])
    shard = left / "meta/episodes/chunk-000/file-000.parquet"
    extra = pa.array([{"x": 2}, {"x": None}, None])
    pq.write_table(pq.read_table(shard).append_column("extra", extra), shard)
    dc.read_lerobot([left, right], session=test_session).save("eps")
    chain = dc.read_dataset("eps", session=test_session).order_by(
        "source_name", "episode_index"
    )
    present, null_child, explicit_null, absent = chain.to_values("extra")
    assert present.x == 2
    assert null_child.x is None
    assert explicit_null is None
    assert absent is None


def test_literal_braces_in_campaign_root(tmp_path, test_session):
    for name in ("run{a,b}", "runa", "runb"):
        root = tmp_path / name
        _info(root, [])
        _shard(root, 0, [(0, 0, True)], [])
    chain = dc.read_lerobot(tmp_path / "run{a,b}", session=test_session)
    assert chain.to_list("source_name", "task") == [("run{a,b}", "run{a,b}")]


def test_summary_checks_unchanged_after_listing(tmp_path, test_session):
    _info(tmp_path, [])
    _shard(tmp_path, 0, [(0, 0, True)], [])
    assert dc.read_lerobot(tmp_path, session=test_session).count() == 1
    info_path = tmp_path / "meta/info.json"
    info_path.write_text(info_path.read_text() + " ")
    with pytest.raises(FileNotFoundError, match="changed on the source"):
        dc.read_lerobot(tmp_path, session=test_session, update=False).to_list()
