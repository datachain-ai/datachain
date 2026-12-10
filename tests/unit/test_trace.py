import tarfile
from datetime import UTC, datetime

import pytest

import datachain as dc
from datachain.dataset import DatasetDependency, DatasetStatus
from datachain.error import DatasetNotFoundError, DatasetVersionNotFoundError
from datachain.lib.file import (
    ArrowRow,
    AudioFile,
    AudioFragment,
    File,
    VideoFile,
    VideoFragment,
    VideoFrame,
)
from datachain.lib.mcap import McapFile, McapSlice
from datachain.lib.tar import build_tar_member
from datachain.query import Session
from datachain.query.dataset import DatasetQuery


class Camera(dc.DataModel):
    clip: VideoFragment


def test_trace_artifacts(test_session: Session, monkeypatch) -> None:
    prefetched = []

    async def record_prefetch(file, callback):
        prefetched.append(file.path)
        return False

    monkeypatch.setattr(File, "_prefetch", record_prefetch)
    raw = File(source="s3://raw", path="run.json", version="v1", etag="abc", size=42)
    camera = Camera(
        clip=VideoFragment(
            video=VideoFile(source="s3://raw", path="run.mp4"), start=12.4, end=28.1
        )
    )
    window = McapSlice(mcap=McapFile(path="run.mcap"), start=1000, end=2000)
    chain = dc.read_values(
        session=test_session,
        uid=["a", "b", "c", "d"],
        raw=[raw, None, raw, None],
        camera=[camera, None, None, None],
        window=[None, window, None, None],
    )
    assert chain.trace("d").to_list() == [("d", "", "", "", "", 0, "", [])]
    result = chain.settings(prefetch=2).trace("a", "b")
    assert result.schema == {
        "uid": str,
        "signal": str,
        "uri": str,
        "version": str,
        "etag": str,
        "size": int,
        "span": str,
        "lineage": list[str],
    }
    assert sorted(result.to_list()) == [
        (
            "a",
            "camera.clip.video",
            "s3://raw/run.mp4",
            "",
            "",
            0,
            "12.400s..28.100s",
            [],
        ),
        ("a", "raw", "s3://raw/run.json", "v1", "abc", 42, "", []),
        ("b", "window.mcap", "run.mcap", "", "", 0, "1000..2000ns", []),
    ]
    assert prefetched == []


def test_trace_list_and_vfile(test_session: Session) -> None:
    archive = File(
        source="file:///tmp", path="runs.tar", version="v2", size=1024, etag="archive"
    )
    info = tarfile.TarInfo("frames/0.jpg")
    info.size = 12
    member = build_tar_member(archive, info)
    inner = build_tar_member(archive, tarfile.TarInfo("inner.tar"))
    nested = build_tar_member(inner, info)
    named = File(path="alias", location={"name": "original.txt"})
    chain = dc.read_values(
        session=test_session,
        episode_id=["a", "b"],
        files=[[archive, member, named, nested], []],
        output={"episode_id": str, "files": list[File]},
    )
    assert sorted(chain.trace("a", on="episode_id").to_list()) == [
        ("a", "files[0]", "file:///tmp/runs.tar", "v2", "archive", 1024, "", []),
        (
            "a",
            "files[1]",
            "file:///tmp/runs.tar",
            "v2",
            "archive",
            1024,
            "member=frames/0.jpg",
            [],
        ),
        ("a", "files[2]", "alias", "", "", 0, "member=original.txt", []),
        (
            "a",
            "files[3]",
            "file:///tmp/runs.tar",
            "v2",
            "archive",
            1024,
            "member=inner.tar!frames/0.jpg",
            [],
        ),
    ]
    assert chain.trace("b", on="episode_id").to_list() == [
        ("b", "", "", "", "", 0, "", [])
    ]


def test_trace_saved_lineage(test_session: Session) -> None:
    root = dc.read_values(session=test_session, uid=["a"]).save("raw")
    parent = root.save("episodes")
    child = parent.save("training")
    prefix = f"{root.namespace_name}.{root.project_name}."
    assert child.trace("a").to_list() == [
        (
            "a",
            "",
            "",
            "",
            "",
            0,
            "",
            [f"{prefix}episodes@{parent.version}", f"{prefix}raw@{root.version}"],
        ),
    ]


def test_trace_validation(test_session: Session) -> None:
    chain = dc.read_values(session=test_session, uid=["a"])
    with pytest.raises(ValueError, match="at least one uid"):
        chain.trace()
    with pytest.raises(ValueError, match=r"episode_id.*not found"):
        chain.trace("a", on="episode_id")
    assert chain.trace("missing").to_list() == []


class Run(dc.DataModel):
    id: int


@pytest.mark.parametrize("on", ["episode_id", "run.id"])
def test_trace_integer_key(test_session: Session, on: str) -> None:
    chain = dc.read_values(
        session=test_session, episode_id=[1, 2], run=[Run(id=1), Run(id=2)]
    )
    assert chain.trace(1, on=on).to_values("uid") == ["1"]


@pytest.mark.parametrize("uid", [["a"], {"a": 1}, {"a"}, ("a",)])
def test_trace_non_scalar_uid(test_session: Session, uid) -> None:
    chain = dc.read_values(session=test_session, uid=["a"])
    with pytest.raises(ValueError, match="scalar"):
        chain.trace(uid)


def test_trace_spans(test_session: Session) -> None:
    chain = dc.read_values(
        session=test_session,
        uid=["a"],
        clip=[AudioFragment(audio=AudioFile(path="run.wav"), start=0.125, end=2)],
        frame=[VideoFrame(video=VideoFile(path="run.mp4"), frame=12, timestamp=0.4)],
        row=[ArrowRow(file=File(path="table"), index=7, kwargs={})],
        window=[
            McapSlice(
                mcap=McapFile(path="run.mcap"), start=1, end=2, topics=["/a", "/b"]
            )
        ],
    )
    assert sorted(chain.trace("a").to_list("signal", "span")) == [
        ("clip.audio", "0.125s..2.000s"),
        ("frame.video", "frame=12"),
        ("row.file", "row=7"),
        ("window.mcap", "1..2ns topics=/a,/b"),
    ]


def test_trace_query_lineage(test_session: Session) -> None:
    root = dc.read_values(session=test_session, uid=["a", "b"]).save("raw")
    left = root.save("episodes")
    right = root.filter(dc.C("uid") == "b").save("other")
    prefix = f"{root.namespace_name}.{root.project_name}."
    left_sources = [f"{prefix}episodes@{left.version}", f"{prefix}raw@{root.version}"]
    derived = dc.read_dataset("episodes", session=test_session).filter(
        dc.C("uid") == "a"
    )
    for chain in (derived, derived.persist()):
        assert chain.trace("a").to_values("lineage") == [left_sources]
    both = sorted([*left_sources, f"{prefix}other@{right.version}"])
    for chain in (
        left.merge(right, on="uid"),
        left.union(right),
        left.subtract(right, on="uid"),
    ):
        assert chain.trace("a").to_values("lineage") == [both]


def test_trace_incomplete_and_removed_lineage(test_session: Session) -> None:
    root = dc.read_values(session=test_session, uid=["a"]).save("raw")
    child = root.save("episodes")
    catalog = test_session.catalog
    assert child.dataset and child.version and root.dataset and root.version
    catalog.metastore.update_dataset_version(
        child.dataset, child.version, status=DatasetStatus.FAILED
    )
    chain = child._evolve(
        query=DatasetQuery(
            name="episodes",
            version=child.version,
            include_incomplete=True,
            session=test_session,
        )
    )
    before = chain.trace("a")
    assert before.to_values("lineage") == [
        [f"{root.namespace_name}.{root.project_name}.raw@{root.version}"]
    ]
    assert chain.trace("a")._query.hash() == before._query.hash()
    catalog.metastore.update_dataset_version(
        root.dataset, root.version, status=DatasetStatus.REMOVING
    )
    after = chain.trace("a")
    assert before._query.hash() != after._query.hash()
    assert after.to_values("lineage") == [[]]


def test_trace_deep_lineage(test_session: Session, monkeypatch) -> None:
    chain = dc.read_values(session=test_session, uid=["a"]).save("root")
    seen = set()

    def dependencies(
        name, version, namespace_name, project_name, indirect, include_incomplete
    ):
        assert not indirect and name not in seen
        seen.add(name)
        if name == "missing":
            raise DatasetNotFoundError(name)
        if name == "missing_version":
            raise DatasetVersionNotFoundError(version)
        if name == "root":
            children = ["0", "1", "missing", "missing_version"]
        else:
            children = [str((int(name) + 1) % 103)]
        return [
            DatasetDependency(
                1,
                "dataset",
                namespace_name,
                project_name,
                child,
                version,
                datetime.now(UTC),
                [],
            )
            for child in children
        ]

    monkeypatch.setattr(test_session.catalog, "get_dataset_dependencies", dependencies)
    prefix = f"{chain.namespace_name}.{chain.project_name}."
    assert chain.trace("a").to_values("lineage") == [
        sorted(f"{prefix}{i}@{chain.version}" for i in range(103))
    ]


class LeRobotFrames(dc.DataModel):
    file: File
    start: int
    end: int


def test_trace_lerobot_frames_span(test_session: Session) -> None:
    from datachain.lib.model_store import ModelStore

    saved = dc.read_values(
        session=test_session,
        uid=["a"],
        frames=[
            LeRobotFrames(file=File(path="data/episode_0.parquet"), start=10, end=25)
        ],
    ).save("lerobot_trace")

    assert saved.trace("a").to_list("signal", "uri", "span") == [
        ("frames.file", "data/episode_0.parquet", "rows=10..25"),
    ]

    partial = saved.select("uid", "frames.file", "frames.start", "frames.end")
    assert partial.trace("a").to_list("signal", "uri", "span") == [
        ("frames.file", "data/episode_0.parquet", "rows=10..25"),
    ]

    orig = ModelStore.store.pop("LeRobotFrames", None)
    try:
        reloaded = dc.read_dataset("lerobot_trace", session=test_session)
        assert reloaded.trace("a").to_list("signal", "uri", "span") == [
            ("frames.file", "data/episode_0.parquet", "rows=10..25"),
        ]
    finally:
        if orig is not None:
            ModelStore.store["LeRobotFrames"] = orig


def test_trace_on_delimiter_and_non_scalar(test_session: Session) -> None:
    chain = dc.read_values(
        session=test_session,
        run=[Run(id=1), Run(id=2)],
        tags=[["x"], ["y"]],
        file=[File(path="a.txt"), File(path="b.txt")],
    )
    assert chain.trace(1, on="run__id").to_list("uid", "uri") == [("1", "a.txt")]
    with pytest.raises(ValueError, match="scalar"):
        chain.trace("a.txt", on="file")
    with pytest.raises(ValueError, match="scalar"):
        chain.trace("x", on="tags")


def test_trace_excludes_system_listing_manifests(test_session: Session) -> None:
    metastore = test_session.catalog.metastore
    manifest_name = (
        f"{metastore.system_namespace_name}.{metastore.listing_project_name}"
        "._mcap_index_deadbeef"
    )
    manifest = dc.read_values(session=test_session, uid=["a"]).save(manifest_name)
    episodes = dc.read_dataset(
        manifest_name, version=manifest.version, session=test_session
    ).save("episodes")
    derived = episodes.save("filtered")
    prefix = f"{episodes.namespace_name}.{episodes.project_name}."
    assert derived.trace("a").to_values("lineage") == [
        [f"{prefix}episodes@{episodes.version}"]
    ]
