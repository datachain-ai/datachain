import json
import subprocess
import sys
from datetime import UTC
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import datachain as dc
from datachain.lib.lerobot import _load_tasks
from tests.func.test_read_lerobot import TOP, _frame_values, _make_dataset, _v2_campaign


def _make_v3_dataset(root):
    _make_dataset(root)
    data = root / "data/chunk-000/file-000.parquet"
    table = pq.read_table(data)
    pq.write_table(
        table.append_column("action", pa.array([[i, -i] for i in range(len(table))])),
        data,
    )
    return root


def _stats(root, values):
    stats = json.loads((root / "meta/stats.json").read_text())["action"]
    for key, fn in [
        ("mean", np.mean),
        ("std", np.std),
        ("max", np.max),
        ("min", np.min),
    ]:
        np.testing.assert_allclose(stats[key], fn(values, axis=0))
    assert stats["count"] == [len(values)]


def test_filtered_v21_round_trip(tmp_path, test_session):
    src = _v2_campaign(tmp_path / "source", video=True)
    chain = dc.read_lerobot(src, session=test_session)
    kept = chain.filter(dc.C("episode_index") == 1)
    out = kept.to_lerobot(
        tmp_path / "out",
        quarantine_chain=chain.filter(dc.C("episode_index") == 0),
        quarantine_reason_col="task",
        source_revision="rev",
    )
    manifest = json.loads((out / "_manifest.json").read_text())
    assert manifest == {
        "format": "lerobot_v3.0",
        "episodes": [
            {
                "episode_index": 0,
                "source_uid": src.as_uri() + ":1",
                "source_uri": src.as_uri(),
                "source_episode_index": 1,
            }
        ],
        "files": [
            "_manifest.json",
            "data/chunk-000/file-000.parquet",
            "meta/episodes/chunk-000/file-000.parquet",
            "meta/info.json",
            "meta/stats.json",
            "meta/tasks.parquet",
            "quarantine.jsonl",
            f"videos/{TOP}/chunk-000/file-000.mp4",
        ],
        "skipped_uids": [],
        "kept_count": 1,
        "skipped_count": 0,
        "quarantined_count": 1,
        "quarantine_file": "quarantine.jsonl",
        "source_revision": "rev",
        "source_uris": [src.as_uri()],
    }
    assert json.loads((out / "quarantine.jsonl").read_text()) == {
        "uid": src.as_uri() + ":0",
        "episode_index": 0,
        "reason": "fold",
        "source_uri": src.as_uri(),
    }
    read = dc.read_lerobot(out, session=test_session)
    [(idx, task, frames, video)] = read.to_list(
        "episode_index", "task", "frames", "videos.observation_images_top"
    )
    assert (idx, task) == (0, "fold")
    table = frames.to_arrow()
    original = kept.to_values("frames")[0].to_arrow()
    for col in ("action", "reward", "observation.state", "timestamp", "frame_index"):
        assert table[col].equals(original[col])
    assert table["index"].to_pylist() == [0, 1, 2]
    assert (
        table["episode_index"].to_pylist() == table["task_index"].to_pylist() == [0] * 3
    )
    assert _frame_values(video) == [0, 20, 40]
    assert (
        video.video.read()
        == kept.to_values("videos.observation_images_top")[0].video.read()
    )
    _stats(out, [[5, -5], [6, -6], [7, -7]])


@pytest.mark.parametrize("mode", ["auto", "copy"])
def test_v3_shared_video_round_trip(tmp_path, test_session, mode, caplog):
    pytest.importorskip("torch")
    src = tmp_path / "shared"
    _make_dataset(src)
    import av

    path = next((src / "videos" / TOP).rglob("*.mp4"))
    with av.open(str(path), "w") as video:
        stream = video.add_stream("libx264", rate=10)
        stream.codec_context.width = stream.codec_context.height = 16
        stream.codec_context.pix_fmt = "yuv420p"
        stream.codec_context.options = {
            "x264-params": "keyint=4:min-keyint=4:scenecut=0:bframes=2"
        }
        for i in range(12):
            image = np.full((16, 16, 3), i * 20, dtype=np.uint8)
            video.mux(stream.encode(av.VideoFrame.from_ndarray(image, "rgb24")))
        video.mux(stream.encode())
    with av.open(str(path)) as video:
        assert not list(video.decode(video=0))[5].key_frame
    data = src / "data/chunk-000/file-000.parquet"
    table = pq.read_table(data)
    pq.write_table(
        table.append_column("action", pa.array([[i, -i] for i in range(12)])), data
    )
    chain = dc.read_lerobot(src, session=test_session).filter(
        dc.C("episode_index") == 1
    )
    out = chain.to_lerobot(tmp_path / "out", video_mode=mode)
    assert "excluded from recomputed meta/stats.json" in caplog.text
    info = json.loads((out / "meta/info.json").read_text())
    assert info["data_files_size_in_mb"] == 100
    assert info["video_files_size_in_mb"] == 500
    assert info["data_files_size_in_mb"] > 0
    assert info["video_files_size_in_mb"] > 0
    if mode == "auto":
        with av.open(str(next((out / "videos" / TOP).rglob("*.mp4")))) as video:
            properties = info["features"][TOP]["info"]
            assert (
                properties["video.codec"] == video.streams.video[0].codec_context.name
            )
            assert properties["video.pix_fmt"] == "yuv420p"
            assert properties["has_audio"] is False
    result = dc.read_lerobot(out, session=test_session)
    [(frag,)] = result.to_list("videos.observation_images_top")
    assert frag.start == pytest.approx(0.1 if mode == "copy" else 0.0)
    assert frag.end - frag.start == pytest.approx(0.3)
    assert _frame_values(frag) == [100, 120, 140]
    ds = result.to_pytorch_lerobot()
    original = chain.to_pytorch_lerobot()
    assert len(ds) == 3
    for i, item in enumerate(ds):
        np.testing.assert_array_equal(item["action"], [i + 5, -(i + 5)])
        assert item["task"] == "place"
        if mode == "copy":
            np.testing.assert_array_equal(item[TOP], original[i][TOP])
        assert item[TOP].mean().item() * 255 == pytest.approx(100 + 20 * i, abs=5)


def test_multicampaign_camera_free(tmp_path, test_session):
    a = _v2_campaign(tmp_path / "a")
    b = _v2_campaign(tmp_path / "b", base=20)
    for filename in ("tasks.jsonl", "episodes.jsonl"):
        path = b / "meta" / filename
        path.write_text(path.read_text().replace("fold", "assemble"))
    chain = dc.read_lerobot([a, b], session=test_session).filter(
        dc.C("episode_index") == 1
    )
    out = chain.to_lerobot(tmp_path / "out", chunks_size=1)
    assert not (out / "videos").exists()
    info = json.loads((out / "meta/info.json").read_text())
    assert info["video_path"] is None
    assert info["data_files_size_in_mb"] > 0
    assert info["video_files_size_in_mb"] > 0
    assert _load_tasks((out / "meta/tasks.parquet").read_bytes(), "tasks.parquet") == {
        0: "assemble",
        1: "fold",
    }
    rows = (
        dc.read_lerobot(out, session=test_session)
        .order_by("episode_index")
        .to_list("episode_index", "data_chunk_index", "task", "frames")
    )
    assert len(rows) == 2
    for i, (idx, chunk, task, frames) in enumerate(rows):
        assert (idx, chunk) == (i, i)
        table = frames.to_arrow()
        assert table["index"].to_pylist() == list(range(3 * i, 3 * i + 3))
        assert table["task_index"].to_pylist() == [int(task == "fold")] * 3
    x = np.array([5, 6, 7, 25, 26, 27])
    _stats(out, np.stack((x, -x), axis=1))


def test_missing_and_overwrite(tmp_path, test_session):
    src = _v2_campaign(tmp_path / "source")
    next((src / "data").rglob("episode_000000.parquet")).unlink()
    chain = dc.read_lerobot(src, session=test_session, missing="keep")
    out = tmp_path / "out"
    out.mkdir()
    sentinel = out / "existing"
    sentinel.touch()
    with pytest.raises(FileExistsError):
        chain.to_lerobot(out)
    with pytest.raises(ValueError, match="Missing frames"):
        chain.to_lerobot(out, overwrite=True)
    assert sentinel.exists()
    quarantine = tmp_path / "custom.jsonl"
    chain.to_lerobot(out, overwrite=True, missing="skip", quarantine_path=quarantine)
    assert sentinel.exists()
    manifest = json.loads((out / "_manifest.json").read_text())
    assert manifest["skipped_count"] == manifest["kept_count"] == 1
    assert manifest["skipped_uids"] == [src.as_uri() + ":0"]
    assert manifest["quarantined_count"] == 0
    assert manifest["quarantine_file"] == str(quarantine)
    assert quarantine.read_bytes() == b""


def test_export_without_torch(tmp_path):
    src = _v2_campaign(tmp_path / "src", video=True)
    script = """
import sys
class BlockTorch:
    def find_spec(self, fullname, path, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockTorch())
import datachain as dc
dc.read_lerobot(sys.argv[1]).to_lerobot(sys.argv[2])
assert 'torch' not in sys.modules
"""
    subprocess.run(  # noqa: S603
        [sys.executable, "-c", script, str(src), str(tmp_path / "out")],
        cwd=tmp_path,
        check=True,
    )


def test_frame_tasks_and_quarantine_order(tmp_path, test_session):
    src = _v2_campaign(tmp_path / "src")
    with (src / "meta/tasks.jsonl").open("a") as stream:
        stream.write(
            '{"task_index":2,"task":"absent"}\n{"task_index":3,"task":"carry"}\n'
        )
    path = next(src.rglob("episode_000001.parquet"))
    table = pq.read_table(path)
    pq.write_table(
        table.set_column(
            table.schema.get_field_index("task_index"),
            "task_index",
            pa.array([1, 3, 1]),
        ),
        path,
    )
    chain = dc.read_lerobot(src, session=test_session)
    quarantine = dc.read_values(
        uid=["b", "a"],
        episode_index=[0, 1],
        issues=[["late"], ["early"]],
        session=test_session,
    )
    out = chain.filter(dc.C("episode_index") == 1).to_lerobot(
        tmp_path / "out",
        quarantine_chain=quarantine,
        quarantine_path=tmp_path / "out" / "audit.jsonl",
    )
    episode_tasks = pq.read_table(out / "meta/episodes")["tasks"]
    assert episode_tasks.type == pa.list_(pa.string())
    assert episode_tasks.to_pylist() == [["carry", "fold"]]
    path = out / "meta/tasks.parquet"
    assert _load_tasks(path.read_bytes(), path.name) == {0: "carry", 1: "fold"}
    [frames] = dc.read_lerobot(out, session=test_session).to_values("frames")
    assert frames.to_arrow()["task_index"].to_pylist() == [1, 0, 1]
    records = [
        json.loads(line) for line in (out / "audit.jsonl").read_text().splitlines()
    ]
    assert records == [
        {"uid": "a", "episode_index": 1, "reason": ["early"]},
        {"uid": "b", "episode_index": 0, "reason": ["late"]},
    ]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"chunks_size": True},
        {"chunks_size": 0},
        {"chunks_size": 1.5},
        {"video_mode": "ignore"},
        {"missing": "keep"},
    ],
)
def test_invalid_export_options(tmp_path, test_session, kwargs):
    chain = dc.read_lerobot(_v2_campaign(tmp_path / "src"), session=test_session)
    with pytest.raises(ValueError):
        chain.to_lerobot(tmp_path / "out", **kwargs)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("mode", ["auto", "copy", "reencode"])
def test_first_clip_of_shared_video(tmp_path, test_session, mode):
    av = pytest.importorskip("av")
    src = _make_v3_dataset(tmp_path / "source")
    chain = dc.read_lerobot(src, session=test_session).filter(
        dc.C("episode_index") == 0
    )
    out = chain.to_lerobot(tmp_path / "export", video_mode=mode)
    [frag] = dc.read_lerobot(out, session=test_session).to_values(
        "videos.observation_images_top"
    )
    assert frag.start == 0 and frag.end == 0.5
    with av.open(str(out / frag.video.path)) as container:
        assert len(list(container.decode(video=0))) == 5
    assert _frame_values(frag) == [0, 20, 40, 60, 80]


def test_deterministic_video_chunks(tmp_path, test_session):
    chain = dc.read_lerobot(
        _v2_campaign(tmp_path / "src", video=True), session=test_session
    )
    first = chain.to_lerobot(tmp_path / "first", chunks_size=1)
    second = chain.order_by("episode_index", descending=True).to_lerobot(
        tmp_path / "second", chunks_size=1
    )
    assert (second / "videos" / TOP / "chunk-001/file-000.mp4").is_file()
    for path in first.rglob("*"):
        if path.is_file():
            assert path.read_bytes() == (second / path.relative_to(first)).read_bytes()


def test_export_to_current_directory(tmp_path, test_session, monkeypatch):
    import os

    chain = dc.read_lerobot(_v2_campaign(tmp_path / "src"), session=test_session)
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.chdir(out)
    alias = tmp_path / "alias"
    alias.symlink_to(out.parent, target_is_directory=True)
    with monkeypatch.context() as patch:
        patch.setattr(
            os, "chdir", lambda *_a, **_kw: pytest.fail("os.chdir must not be called")
        )
        assert chain.to_lerobot(alias / out.name) == alias / out.name
    assert (Path(".") / "meta/info.json").is_file()
    assert (out / "meta/info.json").is_file()


@pytest.mark.parametrize(
    "uri",
    [
        "s3://bucket/out",
        "gs://bucket/out",
        "az://container/out",
        "http://example.com/out",
        "https://example.com/out",
    ],
)
def test_to_lerobot_rejects_remote_uris(tmp_path, test_session, monkeypatch, uri):
    work = tmp_path / "work"
    work.mkdir()
    chain = dc.read_lerobot(_v2_campaign(tmp_path / "src"), session=test_session)
    monkeypatch.chdir(work)
    with pytest.raises(ValueError, match="Remote or URI path is not supported"):
        chain.to_lerobot(uri)
    assert list(work.iterdir()) == []

    with pytest.raises(
        ValueError, match="Remote or URI quarantine_path is not supported"
    ):
        chain.to_lerobot(work / "local_out", quarantine_path=uri)
    assert list(work.iterdir()) == []


def test_quarantine_validation_precedes_export(tmp_path, test_session, monkeypatch):
    chain = dc.read_lerobot(_v2_campaign(tmp_path / "src"), session=test_session)
    out = tmp_path / "out"
    out.mkdir()
    sentinel = out / "original"
    sentinel.touch()

    def unexpected(*args):
        pytest.fail("dataset written before quarantine validation")

    monkeypatch.setattr("datachain.lib.lerobot_export._write_dataset", unexpected)
    for kwargs in [
        {"quarantine_path": tmp_path},
        {"quarantine_path": out / "meta/audit"},
        {"quarantine_reason_col": "invalid", "quarantine_chain": chain},
        {"quarantine_chain": chain.select("length")},
    ]:
        with pytest.raises(ValueError):
            chain.to_lerobot(out, overwrite=True, **kwargs)
        assert sentinel.is_file()


def test_overwrite_restores_on_interrupt(tmp_path, test_session, monkeypatch):
    chain = dc.read_lerobot(_v2_campaign(tmp_path / "src"), session=test_session)
    out = tmp_path / "out"
    out.mkdir()
    sentinel = out / "original"
    sentinel.touch()
    (out / "meta").mkdir()
    prior_info = out / "meta/info.json"
    prior_info.write_text('{"prior": true}')
    rename = Path.rename

    def interrupt(path, dest):
        if path.parent.parent.name == "dataset" and dest == prior_info:
            raise KeyboardInterrupt
        return rename(path, dest)

    monkeypatch.setattr(Path, "rename", interrupt)
    with pytest.raises(KeyboardInterrupt):
        chain.to_lerobot(out, overwrite=True)
    assert sentinel.is_file()
    assert prior_info.read_text() == '{"prior": true}'


def test_rewritten_frame_schema(tmp_path, test_session):
    src = _v2_campaign(tmp_path / "src")
    info_path = src / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["features"]["timestamp"] = {"dtype": "float32", "shape": [1]}
    info_path.write_text(json.dumps(info))
    for path in (src / "data").rglob("*.parquet"):
        table = pq.read_table(path).drop_columns("timestamp")
        table = table.append_column(
            "note", pa.array(["ok"] * len(table), type=pa.large_string())
        )
        pq.write_table(table.replace_schema_metadata({b"stale": b"value"}), path)
    out = dc.read_lerobot(src, session=test_session).to_lerobot(tmp_path / "out")
    table = pq.read_table(out / "data/chunk-000/file-001.parquet")
    assert table.schema.metadata is None
    assert table["timestamp"].type == pa.float32()
    np.testing.assert_allclose(table["timestamp"], [0, 0.1, 0.2])
    features = json.loads((out / "meta/info.json").read_text())["features"]
    assert features["note"]["dtype"] == "string"
    assert features["timestamp"]["dtype"] == "float32"


def test_quarantine_optional_source_and_datetime_reason(tmp_path, test_session):
    from datetime import datetime

    chain = dc.read_lerobot(_v2_campaign(tmp_path / "src"), session=test_session)
    source = chain.to_values("source")[0]
    date = datetime(2020, 1, 1, tzinfo=UTC)
    audit = dc.read_values(
        source=[source, None], uid=["b", "a"], reason=[date, date], session=test_session
    )
    out = chain.to_lerobot(tmp_path / "out", quarantine_chain=audit)
    a, b = [
        json.loads(line) for line in (out / "quarantine.jsonl").read_text().splitlines()
    ]
    assert b["source_uri"] == source.uri
    assert b["reason"] == str(date)
    assert a["uid"] == "a" and a["source_uri"] is None


def test_ffmpeg_failures(tmp_path, test_session, monkeypatch):
    from datachain.lib.lerobot_export import _video

    src = _v2_campaign(tmp_path / "src", video=True)
    chain = dc.read_lerobot(src, session=test_session)
    frag = chain.to_values("videos.observation_images_top")[0]
    path = frag.video.get_fs_path()
    dest = tmp_path / "out.mp4"
    with monkeypatch.context() as patch:
        patch.setattr("shutil.which", lambda name: None)
        with pytest.raises(RuntimeError, match="ffmpeg executable"):
            _video(dest, path, frag, 0.1, "auto")

    def failed_codec(args, *, timeout, **kwargs):
        assert timeout > 0
        codec = args[args.index("-c:v") + 1]
        return subprocess.CompletedProcess(args, 1, stderr=f"bad {codec}".encode())

    monkeypatch.setattr(subprocess, "run", failed_codec)
    with pytest.raises(RuntimeError, match=r"(?s)bad libx264.*bad mpeg4"):
        _video(dest, path, frag, 0.1, "auto")


@pytest.mark.parametrize("end", [0.4, 0.5, 0.6, 1.2])
def test_invalid_fragment_duration(tmp_path, test_session, end):
    src = _make_v3_dataset(tmp_path / "src")
    chain = dc.read_lerobot(src, session=test_session).filter(
        dc.C("episode_index") == 1
    )
    [row] = chain.to_list(*chain.schema)
    columns = {key: [value] for key, value in zip(chain.schema, row, strict=True)}
    columns["videos"][0].observation_images_top.end = end
    chain = dc.read_values(session=test_session, **columns)
    with pytest.raises(ValueError, match="Invalid video duration"):
        chain.to_lerobot(tmp_path / "out")


def test_shared_video_inputs_are_opened_once(tmp_path, test_session, monkeypatch):
    from datachain.lib import video

    src = _make_v3_dataset(tmp_path / "src")
    opened = []
    local_input = video._local_video_input

    def track(file):
        opened.append(file.path)
        return local_input(file)

    monkeypatch.setattr(video, "_local_video_input", track)
    dc.read_lerobot(src, session=test_session).to_lerobot(tmp_path / "out")
    assert len(opened) == len(set(opened)) == 3


def test_full_matroska_odd_dimensions_export_as_mp4(tmp_path):
    av = pytest.importorskip("av")
    from datachain.lib.file import VideoFile, VideoFragment
    from datachain.lib.lerobot_export import _video

    src = tmp_path / "source.mkv"
    with av.open(str(src), "w") as video:
        stream = video.add_stream("ffv1", rate=10)
        stream.codec_context.width, stream.codec_context.height = 17, 19
        stream.codec_context.pix_fmt = "yuv444p"
        for _ in range(3):
            frame = av.VideoFrame.from_ndarray(np.zeros((19, 17, 3), np.uint8), "rgb24")
            video.mux(stream.encode(frame))
        video.mux(stream.encode())
    dest = tmp_path / "output.mp4"
    frag = VideoFragment(video=VideoFile(path=src.name), start=0, end=0.3)
    _, info = _video(dest, str(src), frag, frag.end, "auto")
    with av.open(str(dest)) as video:
        assert "mp4" in video.format.name.split(",")
        assert len(list(video.decode(video=0))) == 3
    assert info["video.pix_fmt"] == "yuv444p"
    assert (info["video.width"], info["video.height"]) == (17, 19)


@pytest.mark.parametrize(
    ("start", "end"),
    [(0.5, 0.7), (0.4996, round(0.4996 + 0.3, 3))],
    ids=["last-frame-timestamp", "rounded-end"],
)
def test_video_timestamp_conventions(tmp_path, test_session, start, end):
    src = _make_v3_dataset(tmp_path / "src")
    path = src / "meta/episodes/chunk-000/file-000.parquet"
    columns = pq.read_table(path).to_pydict()
    columns[f"videos/{TOP}/from_timestamp"][1] = start
    columns[f"videos/{TOP}/to_timestamp"][1] = end
    pq.write_table(pa.table(columns), path)
    chain = dc.read_lerobot(src, session=test_session).filter(
        dc.C("episode_index") == 1
    )
    out = chain.to_lerobot(tmp_path / "out")
    [frag] = dc.read_lerobot(out, session=test_session).to_values(
        "videos.observation_images_top"
    )
    assert _frame_values(frag) == [100, 120, 140]


def test_external_quarantine_install_failure(tmp_path, test_session, monkeypatch):
    chain = dc.read_lerobot(_v2_campaign(tmp_path / "src"), session=test_session)
    out = tmp_path / "out"
    out.mkdir()
    inode = out.stat().st_ino
    external = tmp_path / "audit.jsonl"
    hardlink = Path.hardlink_to

    def fail_external(path, target):
        if path == external:
            raise PermissionError(path)
        return hardlink(path, target)

    monkeypatch.setattr(Path, "hardlink_to", fail_external)
    with pytest.raises(PermissionError):
        chain.to_lerobot(out, quarantine_path=external)
    assert out.stat().st_ino == inode
    assert list(out.iterdir()) == []


def test_existing_external_quarantine(tmp_path, test_session, monkeypatch):
    chain = dc.read_lerobot(_v2_campaign(tmp_path / "src"), session=test_session)
    out = tmp_path / "out"
    external = tmp_path / "audit.jsonl"
    external.write_text("original")
    with monkeypatch.context() as patch:
        patch.setattr("datachain.lib.lerobot_export._write_dataset", pytest.fail)
        with pytest.raises(FileExistsError) as error:
            chain.to_lerobot(out, quarantine_path=external)
    assert error.value.args == (external,)
    assert external.read_text() == "original"
    assert not out.exists()
    chain.to_lerobot(out, quarantine_path=external, overwrite=True)
    assert external.read_bytes() == b""


def test_quarantine_nonfinite_reason(tmp_path, test_session):
    chain = dc.read_lerobot(_v2_campaign(tmp_path / "src"), session=test_session)
    audit = dc.read_values(
        uid=["q0"],
        reason=[[1.0, float("nan"), float("inf"), float("-inf")]],
        session=test_session,
    )
    out = chain.to_lerobot(tmp_path / "out", quarantine_chain=audit)
    record = json.loads(
        (out / "quarantine.jsonl").read_text(), parse_constant=pytest.fail
    )
    assert record == {"uid": "q0", "reason": [1.0, None, None, None]}


def test_quarantine_uid_required_and_disjoint_before_write(
    tmp_path, test_session, monkeypatch
):
    src = _v2_campaign(tmp_path / "src", video=True)
    chain = dc.read_lerobot(src, session=test_session)

    # Missing uid column in quarantine_chain
    no_uid = dc.read_values(reason=["bad"], session=test_session)
    with pytest.raises(ValueError, match="must include a 'uid' column"):
        chain.to_lerobot(tmp_path / "out_no_uid", quarantine_chain=no_uid)

    # Null uid value in quarantine_chain
    null_uid = dc.read_values(
        uid=["q0", None], reason=["ok", "bad"], session=test_session
    )
    with pytest.raises(ValueError, match="null 'uid'"):
        chain.to_lerobot(tmp_path / "out_null_uid", quarantine_chain=null_uid)

    # Overlapping uid must fail before any parquet or video writing occurs
    def unexpected(*args, **kwargs):
        pytest.fail("export wrote data/videos before checking for overlapping UIDs")

    monkeypatch.setattr("datachain.lib.lerobot_export._parquet", unexpected)
    monkeypatch.setattr("datachain.lib.lerobot_export._write_videos", unexpected)
    with pytest.raises(ValueError, match="Overlapping UIDs"):
        chain.to_lerobot(
            tmp_path / "out_overlap",
            quarantine_chain=chain.filter(dc.C("episode_index") == 0),
        )


def test_tasks_parquet_uses_pandas_string_index_and_episode_meta_coords(
    tmp_path, test_session
):
    import pandas as pd

    src = _v2_campaign(tmp_path / "src")
    out = dc.read_lerobot(src, session=test_session).to_lerobot(tmp_path / "out")

    # Upstream LeRobot reads tasks.parquet via pandas and uses tasks.iloc[idx].name
    tasks_df = pd.read_parquet(out / "meta/tasks.parquet")
    assert tasks_df.iloc[0].name == "fold"
    assert int(tasks_df.iloc[0]["task_index"]) == 0
    assert _load_tasks((out / "meta/tasks.parquet").read_bytes(), "tasks.parquet") == {
        0: "fold"
    }

    # Upstream LeRobot resume path expects meta/episodes/{chunk_index,file_index}
    ep_table = pq.read_table(out / "meta/episodes/chunk-000/file-000.parquet")
    assert ep_table["meta/episodes/chunk_index"].to_pylist() == [0, 0]
    assert ep_table["meta/episodes/file_index"].to_pylist() == [0, 0]


def test_missing_declared_feature_fails_export(tmp_path, test_session):
    # _make_dataset declares "action" in info.json without writing it to parquet.
    src = tmp_path / "src"
    _make_dataset(src)
    chain = dc.read_lerobot(src, session=test_session).filter(
        dc.C("episode_index") == 0
    )
    with pytest.raises(ValueError, match=r"Missing frame features \['action'\]"):
        chain.to_lerobot(tmp_path / "out")


def test_short_video_rejected_before_publish(tmp_path, test_session):
    av = pytest.importorskip("av")
    src = _v2_campaign(tmp_path / "src", video=True)
    # Replace episode 0's 3-frame (0.3s) video with a 1-frame (0.1s) video
    vid_path = next((src / "videos").rglob("episode_000000.mp4"))
    with av.open(str(vid_path), "w") as container:
        stream = container.add_stream("libx264", rate=10)
        stream.codec_context.width = stream.codec_context.height = 16
        stream.codec_context.pix_fmt = "yuv420p"
        frame = av.VideoFrame.from_ndarray(np.zeros((16, 16, 3), np.uint8), "rgb24")
        container.mux(stream.encode(frame))
        container.mux(stream.encode())
    chain = dc.read_lerobot(src, session=test_session).filter(
        dc.C("episode_index") == 0
    )
    with pytest.raises(ValueError, match="does not cover required frame timestamp"):
        chain.to_lerobot(tmp_path / "out")


def test_quarantine_robotics_check_and_overlap_rejected(tmp_path, test_session):
    class _RoboticsCheckLike(dc.DataModel):
        status: str
        rules: list[str]
        abstained: list[str]

    src = _v2_campaign(tmp_path / "src")
    chain = dc.read_lerobot(src, session=test_session)
    kept = chain.filter(dc.C("episode_index") == 1)
    rejected = chain.filter(dc.C("episode_index") == 0).map(
        qa=lambda episode_index: _RoboticsCheckLike(
            status="fail",
            rules=["joint_spikes"],
            abstained=["cameras: missing video"],
        ),
        output={"qa": _RoboticsCheckLike},
    )
    # Default reason extraction from qa.rules + qa.abstained
    out1 = kept.to_lerobot(tmp_path / "out1", quarantine_chain=rejected)
    [rec1] = [
        json.loads(line)
        for line in (out1 / "quarantine.jsonl").read_text().splitlines()
    ]
    assert rec1["reason"] == ["joint_spikes", "cameras: missing video"]

    # Explicit quarantine_reason_col="qa" serializes Pydantic BaseModel as JSON dict
    out2 = kept.to_lerobot(
        tmp_path / "out2", quarantine_chain=rejected, quarantine_reason_col="qa"
    )
    [rec2] = [
        json.loads(line)
        for line in (out2 / "quarantine.jsonl").read_text().splitlines()
    ]
    assert isinstance(rec2["reason"], dict)
    assert rec2["reason"]["status"] == "fail"
    assert rec2["reason"]["rules"] == ["joint_spikes"]

    # Overlapping UIDs between exported and quarantine_chain are rejected
    with pytest.raises(ValueError, match="Overlapping UIDs"):
        chain.to_lerobot(tmp_path / "out3", quarantine_chain=rejected)


def test_relabelled_task_is_honored_on_export(tmp_path, test_session):
    src = _v2_campaign(tmp_path / "src")
    chain = dc.read_lerobot(src, session=test_session)
    out = chain.mutate(task=dc.func.literal("NEW LABEL")).to_lerobot(tmp_path / "out")

    info = json.loads((out / "meta/info.json").read_text())
    assert info["total_tasks"] == 1
    assert _load_tasks((out / "meta/tasks.parquet").read_bytes(), "tasks.parquet") == {
        0: "NEW LABEL"
    }
    rows = (
        dc.read_lerobot(out, session=test_session)
        .order_by("episode_index")
        .to_list("task", "frames")
    )
    assert [task for task, _ in rows] == ["NEW LABEL", "NEW LABEL"]
    for _, frames in rows:
        table = frames.to_arrow()
        assert table["task_index"].to_pylist() == [0] * len(table)


def test_trimmed_episode_shifts_timestamps_and_validates_fps_grid(
    tmp_path, test_session
):
    src = _v2_campaign(tmp_path / "src", video=True)
    chain = dc.read_lerobot(src, session=test_session).filter(
        dc.C("episode_index") == 1
    )
    [row] = chain.to_list(*chain.schema)
    columns = {key: [value] for key, value in zip(chain.schema, row, strict=True)}
    columns["frames"][0].start = 1
    columns["videos"][0].observation_images_top.start = 0.1
    trimmed = dc.read_values(session=test_session, **columns)

    out = trimmed.to_lerobot(tmp_path / "out")
    read = dc.read_lerobot(out, session=test_session)
    [(frames, frag)] = read.to_list("frames", "videos.observation_images_top")
    table = frames.to_arrow()
    assert table["frame_index"].to_pylist() == [0, 1]
    np.testing.assert_allclose(table["timestamp"].to_pylist(), [0.0, 0.1])
    assert _frame_values(frag) == [20, 40]

    # Non-uniform timestamps exceeding FPS grid tolerance must be rejected
    bad_src = _v2_campaign(tmp_path / "bad_src")
    ep_path = next((bad_src / "data").rglob("episode_000001.parquet"))
    ep_table = pq.read_table(ep_path)
    ep_table = ep_table.set_column(
        ep_table.schema.get_field_index("timestamp"),
        "timestamp",
        pa.array([0.0, 0.15, 0.2], type=pa.float64()),
    )
    pq.write_table(ep_table, ep_path)
    bad_chain = dc.read_lerobot(bad_src, session=test_session).filter(
        dc.C("episode_index") == 1
    )
    with pytest.raises(ValueError, match="FPS grid tolerance"):
        bad_chain.to_lerobot(tmp_path / "bad_out")


def test_camera_stats_written_to_stats_json(tmp_path, test_session):
    # Fallback to ImageNet stats when source has no camera stats
    src = _v2_campaign(tmp_path / "src_v2", video=True)
    out = dc.read_lerobot(src, session=test_session).to_lerobot(tmp_path / "out_v2")
    stats = json.loads((out / "meta/stats.json").read_text())
    assert TOP in stats
    cam_stats = stats[TOP]
    assert cam_stats["mean"] == [[[0.485]], [[0.456]], [[0.406]]]
    assert cam_stats["std"] == [[[0.229]], [[0.224]], [[0.225]]]
    assert cam_stats["min"] == [[[0.0]], [[0.0]], [[0.0]]]
    assert cam_stats["max"] == [[[1.0]], [[1.0]], [[1.0]]]
    assert cam_stats["count"] == [5]

    # Preserve source camera stats when present in source stats.json
    src_v3 = _make_v3_dataset(tmp_path / "src_v3")
    custom_cam = {
        "mean": [[[0.25]], [[0.5]], [[0.75]]],
        "std": [[[0.1]], [[0.2]], [[0.3]]],
        "min": [[[0.0]], [[0.0]], [[0.0]]],
        "max": [[[1.0]], [[1.0]], [[1.0]]],
        "count": [12],
    }
    (src_v3 / "meta/stats.json").write_text(json.dumps({TOP: custom_cam}))
    out_v3 = (
        dc.read_lerobot(src_v3, session=test_session)
        .filter(dc.C("episode_index") == 0)
        .to_lerobot(tmp_path / "out_v3")
    )
    stats_v3 = json.loads((out_v3 / "meta/stats.json").read_text())
    assert stats_v3[TOP] == custom_cam


def test_overwrite_preserves_unrelated_files_in_subdirs_and_quarantine(
    tmp_path, test_session
):
    src = _v2_campaign(tmp_path / "src")
    chain = dc.read_lerobot(src, session=test_session)
    out = tmp_path / "out"
    (out / "data").mkdir(parents=True)
    (out / "videos").mkdir(parents=True)
    (out / "meta").mkdir(parents=True)
    raw_csv = out / "data/raw.csv"
    vacation = out / "videos/vacation.mp4"
    notes = out / "meta/notes.txt"
    unrelated_q = out / "quarantine.jsonl"
    raw_csv.write_text("a,b\n1,2\n")
    vacation.write_bytes(b"not-a-lerobot-video")
    notes.write_text("keep me")
    unrelated_q.write_text('{"custom": true}\n')

    # Case 1: overwrite into non-empty dir WITHOUT _manifest.json
    chain.to_lerobot(out, overwrite=True)
    assert raw_csv.read_text() == "a,b\n1,2\n"
    assert vacation.read_bytes() == b"not-a-lerobot-video"
    assert notes.read_text() == "keep me"
    assert unrelated_q.read_text() == '{"custom": true}\n'
    assert (out / "data/chunk-000/file-001.parquet").exists()

    # Case 2: overwrite into dir WITH _manifest.json (unrelated quarantine.jsonl
    # not in manifest must be preserved; stale prior export file must be removed)
    chain.filter(dc.C("episode_index") == 0).to_lerobot(out, overwrite=True)
    assert raw_csv.read_text() == "a,b\n1,2\n"
    assert vacation.read_bytes() == b"not-a-lerobot-video"
    assert notes.read_text() == "keep me"
    assert unrelated_q.read_text() == '{"custom": true}\n'
    assert not (out / "data/chunk-000/file-001.parquet").exists()

    # Case 3: exporter-owned quarantine.jsonl IS removed on subsequent export without it
    out_q = tmp_path / "out_owned_q"
    chain.filter(dc.C("episode_index") == 1).to_lerobot(
        out_q, quarantine_chain=chain.filter(dc.C("episode_index") == 0)
    )
    assert (out_q / "quarantine.jsonl").exists()
    chain.filter(dc.C("episode_index") == 1).to_lerobot(out_q, overwrite=True)
    assert not (out_q / "quarantine.jsonl").exists()

    # Case 4: corrupt or missing-'files' _manifest.json refuses overwrite safely
    (out / "_manifest.json").write_text('{"format": "lerobot_v3.0"}')
    with pytest.raises(ValueError, match="missing 'files'"):
        chain.to_lerobot(out, overwrite=True)
    assert raw_csv.read_text() == "a,b\n1,2\n"
    assert vacation.read_bytes() == b"not-a-lerobot-video"
    assert unrelated_q.read_text() == '{"custom": true}\n'


def test_trimmed_multitask_episode_preserves_frame_task_labels(tmp_path, test_session):
    src = _v2_campaign(tmp_path / "src")
    with (src / "meta/tasks.jsonl").open("a") as stream:
        stream.write('{"task_index":3,"task":"carry"}\n')
    ep_path = next(src.rglob("episode_000001.parquet"))
    ep_table = pq.read_table(ep_path)
    pq.write_table(
        ep_table.set_column(
            ep_table.schema.get_field_index("task_index"),
            "task_index",
            pa.array([1, 3, 3]),
        ),
        ep_path,
    )
    chain = dc.read_lerobot(src, session=test_session).filter(
        dc.C("episode_index") == 1
    )
    [row] = chain.to_list(*chain.schema)
    columns = {key: [value] for key, value in zip(chain.schema, row, strict=True)}
    assert columns["task"][0] == "fold"
    # Trim off frame 0 ("fold"), leaving only frames 1-2 ("carry")
    columns["frames"][0].start = 1
    trimmed = dc.read_values(session=test_session, **columns)

    out = trimmed.to_lerobot(tmp_path / "out")
    assert _load_tasks((out / "meta/tasks.parquet").read_bytes(), "tasks.parquet") == {
        0: "carry"
    }
    [(task, frames)] = dc.read_lerobot(out, session=test_session).to_list(
        "task", "frames"
    )
    assert task == "carry"
    assert frames.to_arrow()["task_index"].to_pylist() == [0, 0]


def test_singleton_list_features_normalized_to_scalar_arrow(tmp_path, test_session):
    src = _v2_campaign(tmp_path / "src")
    info_path = src / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["features"]["action"] = {"dtype": "float64", "shape": [1]}
    info["features"]["scalar_fixed"] = {"dtype": "float32", "shape": [1]}
    info_path.write_text(json.dumps(info))

    for ep_path in sorted((src / "data").rglob("*.parquet")):
        table = pq.read_table(ep_path)
        n = len(table)
        table = table.set_column(
            table.schema.get_field_index("action"),
            "action",
            pa.array([[float(i)] for i in range(n)], type=pa.list_(pa.float64())),
        )
        table = table.set_column(
            table.schema.get_field_index("timestamp"),
            "timestamp",
            pa.array([[i / 10.0] for i in range(n)], type=pa.list_(pa.float64())),
        )
        table = table.append_column(
            "scalar_fixed",
            pa.array(
                [[float(i)] for i in range(n)],
                type=pa.list_(pa.float32(), 1),
            ),
        )
        pq.write_table(table, ep_path)

    out = dc.read_lerobot(src, session=test_session).to_lerobot(tmp_path / "out")
    out_table = pq.read_table(out / "data/chunk-000/file-000.parquet")
    assert pa.types.is_floating(out_table.schema.field("action").type)
    assert pa.types.is_floating(out_table.schema.field("timestamp").type)
    assert pa.types.is_floating(out_table.schema.field("scalar_fixed").type)
    out_info = json.loads((out / "meta/info.json").read_text())
    assert out_info["features"]["action"]["shape"] == [1]
    assert out_info["features"]["timestamp"]["shape"] == [1]
    assert out_info["features"]["scalar_fixed"]["shape"] == [1]


def test_four_digit_shard_indices_lexicographic_order(tmp_path, test_session):
    from datachain.lib.lerobot_export import _path_templates

    # 1001 chunks with chunks_size=1 -> chunk_index uses 4-digit width
    data_tpl, video_tpl = _path_templates(1001, 1)
    assert "{chunk_index:04d}" in data_tpl
    assert "{chunk_index:04d}" in video_tpl
    chunk_paths = [data_tpl.format(chunk_index=i, file_index=0) for i in range(1001)]
    assert chunk_paths == sorted(chunk_paths)

    # chunks_size=1001 -> file_index uses 4-digit width
    data_tpl2, video_tpl2 = _path_templates(1001, 1001)
    assert "{file_index:04d}" in data_tpl2
    assert "{file_index:04d}" in video_tpl2
    file_paths = [data_tpl2.format(chunk_index=0, file_index=i) for i in range(1001)]
    assert file_paths == sorted(file_paths)

    # End-to-end export with chunks_size=1001 writes 4-digit file names and round-trips
    src = _v2_campaign(tmp_path / "src")
    out = dc.read_lerobot(src, session=test_session).to_lerobot(
        tmp_path / "out", chunks_size=1001
    )
    info = json.loads((out / "meta/info.json").read_text())
    assert (
        info["data_path"]
        == "data/chunk-{chunk_index:03d}/file-{file_index:04d}.parquet"
    )
    assert (out / "data/chunk-000/file-0000.parquet").exists()
    assert (out / "data/chunk-000/file-0001.parquet").exists()
    assert dc.read_lerobot(out, session=test_session).count() == 2


def test_uid_validation_symmetric_non_null_string(tmp_path, test_session):
    src = _v2_campaign(tmp_path / "src")
    chain = dc.read_lerobot(src, session=test_session)

    # Non-string UIDs on quarantine_chain (int, float("inf")) must be rejected
    int_q = dc.read_values(uid=[1], reason=["bad"], session=test_session)
    with pytest.raises(ValueError, match="non-string 'uid'"):
        chain.to_lerobot(tmp_path / "out_q_int", quarantine_chain=int_q)

    inf_q = dc.read_values(uid=[float("inf")], reason=["bad"], session=test_session)
    with pytest.raises(ValueError, match="non-string 'uid'"):
        chain.to_lerobot(tmp_path / "out_q_inf", quarantine_chain=inf_q)

    # Non-string or null UIDs on exported chain must also be rejected
    int_chain = chain.mutate(uid=dc.func.literal(1))
    with pytest.raises(ValueError, match="non-string 'uid'"):
        int_chain.to_lerobot(tmp_path / "out_e_int")

    inf_chain = chain.mutate(uid=dc.func.literal(float("inf")))
    with pytest.raises(ValueError, match="non-string 'uid'"):
        inf_chain.to_lerobot(tmp_path / "out_e_inf")

    [row] = chain.filter(dc.C("episode_index") == 0).to_list(*chain.schema)
    cols = {k: [v] for k, v in zip(chain.schema, row, strict=True)}
    cols["uid"] = [None]
    null_chain = dc.read_values(session=test_session, **cols)
    with pytest.raises(ValueError, match="null 'uid'"):
        null_chain.to_lerobot(tmp_path / "out_e_null")


def test_overwrite_rejects_untracked_stale_episode_shards(tmp_path, test_session):
    # Create a 2-shard v3 dataset (no _manifest.json) with 3 episodes:
    # shard 0 holds episode 0; shard 1 holds episodes 1 & 2.
    src = _make_v3_dataset(tmp_path / "v3_two_shards")
    assert not (src / "_manifest.json").exists()
    shard0 = src / "meta/episodes/chunk-000/file-000.parquet"
    shard1 = src / "meta/episodes/chunk-000/file-001.parquet"
    t0 = pq.read_table(shard0)
    t1 = pq.read_table(shard1).select(t0.column_names)
    ep_table = pa.concat_tables([t0, t1])
    assert len(ep_table) == 3
    pq.write_table(ep_table.slice(0, 1), shard0)
    pq.write_table(ep_table.slice(1, 2), shard1)

    chain = dc.read_lerobot(src, session=test_session)
    assert chain.count() == 3

    # Filtering to episode 0 and exporting over itself with overwrite=True must
    # raise ValueError instead of silently resurrecting episodes 1 & 2.
    with pytest.raises(ValueError, match="stale episode shards"):
        chain.filter(dc.C("episode_index") == 0).to_lerobot(src, overwrite=True)

    # Original dataset must remain untouched.
    assert shard0.exists() and shard1.exists()
    assert dc.read_lerobot(src, session=test_session).count() == 3


def test_slight_negative_start_timestamp_normalized(tmp_path, test_session):
    src = _v2_campaign(tmp_path / "src")
    ep_path = next((src / "data").rglob("episode_000001.parquet"))
    ep_table = pq.read_table(ep_path)
    ts_idx = ep_table.schema.get_field_index("timestamp")
    pq.write_table(
        ep_table.set_column(
            ts_idx,
            "timestamp",
            pa.array([-5e-5, 0.1 - 5e-5, 0.2 - 5e-5], type=pa.float64()),
        ),
        ep_path,
    )
    out = (
        dc.read_lerobot(src, session=test_session)
        .filter(dc.C("episode_index") == 1)
        .to_lerobot(tmp_path / "out")
    )
    [frames] = dc.read_lerobot(out, session=test_session).to_values("frames")
    ts = frames.to_arrow()["timestamp"].to_pylist()
    assert ts[0] == 0.0
    np.testing.assert_allclose(ts, [0.0, 0.1, 0.2])

    # Larger negative start timestamp (< -1e-4) must still be rejected.
    bad_src = _v2_campaign(tmp_path / "bad_src")
    bad_path = next((bad_src / "data").rglob("episode_000001.parquet"))
    bad_table = pq.read_table(bad_path)
    pq.write_table(
        bad_table.set_column(
            bad_table.schema.get_field_index("timestamp"),
            "timestamp",
            pa.array([-1e-3, 0.1 - 1e-3, 0.2 - 1e-3], type=pa.float64()),
        ),
        bad_path,
    )
    with pytest.raises(ValueError, match="Negative starting frame timestamp"):
        dc.read_lerobot(bad_src, session=test_session).filter(
            dc.C("episode_index") == 1
        ).to_lerobot(tmp_path / "out_bad")
