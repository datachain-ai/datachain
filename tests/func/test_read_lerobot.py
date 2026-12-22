import json
import logging

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import datachain as dc

FPS = 10
TOP = "observation.images.top"
WRIST = "observation.images.wrist"
VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"


def _write_video(path, n_frames):
    av = pytest.importorskip("av")
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=FPS)
        stream.codec_context.width = stream.codec_context.height = 16
        stream.codec_context.pix_fmt = "yuv420p"
        for i in range(n_frames):
            image = np.full((16, 16, 3), i * 20, dtype=np.uint8)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(image, "rgb24")))
        container.mux(stream.encode())


def _write_info(root, version="v3.0", video_path=VIDEO_PATH):
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    info = {
        "codebase_version": version,
        "fps": FPS,
        "features": {
            TOP: {"dtype": "video", "shape": [16, 16, 3]},
            WRIST: {"dtype": "video", "shape": [16, 16, 3]},
            "action": {"dtype": "float32", "shape": [2]},
        },
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": video_path,
    }
    (root / "meta" / "info.json").write_text(json.dumps(info))


def _make_dataset(root, video_path=VIDEO_PATH):
    _write_info(root, video_path=video_path)
    # Episodes of 5, 3 and 4 frames: TOP holds all in one file, WRIST splits 0-1 | 2.
    episodes = {
        "episode_index": [0, 1, 2],
        "tasks": [["pick"], ["place"], ["pick", "place"]],
        "length": [5, 3, 4],
        "data/chunk_index": [0, 0, 0],
        "data/file_index": [0, 0, 0],
        "dataset_from_index": [0, 5, 8],
        "dataset_to_index": [5, 8, 12],
        f"videos/{TOP}/chunk_index": [0, 0, 0],
        f"videos/{TOP}/file_index": [0, 0, 0],
        f"videos/{TOP}/from_timestamp": [0.0, 0.5, 0.8],
        f"videos/{TOP}/to_timestamp": [0.5, 0.8, 1.2],
        f"videos/{WRIST}/chunk_index": [0, 0, 0],
        f"videos/{WRIST}/file_index": [0, 0, 1],
        f"videos/{WRIST}/from_timestamp": [0.0, 0.5, 0.0],
        f"videos/{WRIST}/to_timestamp": [0.5, 0.8, 0.4],
        "stats/action/mean": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
    }
    data = root / "data/chunk-000/file-000.parquet"
    data.parent.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "index": list(range(12)),
                "episode_index": [0] * 5 + [1] * 3 + [2] * 4,
            }
        ),
        data,
    )
    # Two shards, the second with its columns in reverse order.
    table = pa.table(episodes)
    shards = root / "meta" / "episodes" / "chunk-000"
    pq.write_table(table.slice(0, 2), shards / "file-000.parquet")
    pq.write_table(
        table.slice(2).select(table.column_names[::-1]), shards / "file-001.parquet"
    )
    _write_video(
        root / video_path.format(video_key=TOP, chunk_index=0, file_index=0), 12
    )
    _write_video(
        root / video_path.format(video_key=WRIST, chunk_index=0, file_index=0), 8
    )
    _write_video(
        root / video_path.format(video_key=WRIST, chunk_index=0, file_index=1), 4
    )


def _frame_values(fragment):
    start, end = round(fragment.start * FPS), round(fragment.end * FPS)
    return [
        round(frame.get_np().mean() / 20) * 20
        for frame in fragment.video.get_frames(start, end)
    ]


@pytest.fixture
def lerobot_dataset(tmp_dir):
    root = tmp_dir / "ds"
    _make_dataset(root)
    return root


def test_read_lerobot_episode_metadata(lerobot_dataset, test_session):
    chain = dc.read_lerobot(lerobot_dataset.as_uri(), session=test_session)

    assert set(chain.schema) == {
        "uid",
        "source",
        "task",
        "frames",
        "issues",
        "episode_index",
        "tasks",
        "length",
        "data_chunk_index",
        "data_file_index",
        "dataset_from_index",
        "dataset_to_index",
        "videos",
    }
    assert chain.order_by("episode_index").to_list(
        "episode_index", "length", "tasks", "data_file_index", "dataset_to_index"
    ) == [
        (0, 5, ["pick"], 0, 5),
        (1, 3, ["place"], 0, 8),
        (2, 4, ["pick", "place"], 0, 12),
    ]


def test_read_lerobot_video_fragments(lerobot_dataset, test_session):
    chain = dc.read_lerobot(lerobot_dataset.as_uri(), session=test_session)
    rows = chain.order_by("episode_index").to_list(
        "videos.observation_images_top", "videos.observation_images_wrist"
    )

    assert [(t.start, t.end, w.start, w.end) for t, w in rows] == [
        (0.0, 0.5, 0.0, 0.5),
        (0.5, 0.8, 0.5, 0.8),
        (0.8, 1.2, 0.0, 0.4),
    ]
    top, wrist = rows[2]
    assert top.video.path == "videos/observation.images.top/chunk-000/file-000.mp4"
    assert wrist.video.path == "videos/observation.images.wrist/chunk-000/file-001.mp4"
    assert isinstance(wrist.video, dc.VideoFile)
    assert wrist.video.size == (lerobot_dataset / wrist.video.path).stat().st_size
    assert wrist.video.etag


def test_read_lerobot_decodes_episode_frames(lerobot_dataset, test_session):
    chain = dc.read_lerobot(lerobot_dataset.as_uri(), session=test_session)
    top, wrist = chain.order_by("episode_index").to_list(
        "videos.observation_images_top", "videos.observation_images_wrist"
    )[1]

    assert _frame_values(top) == [100, 120, 140]
    assert _frame_values(wrist) == [100, 120, 140]


def test_read_lerobot_save_round_trip(lerobot_dataset, test_session):
    dc.read_lerobot(lerobot_dataset.as_uri(), session=test_session).save("eps")
    chain = dc.read_dataset("eps", session=test_session)

    (wrist,) = chain.filter(dc.C("episode_index") == 2).to_values(
        "videos.observation_images_wrist"
    )
    assert (wrist.start, wrist.end) == (0.0, 0.4)
    assert _frame_values(wrist) == [0, 20, 40, 60]


def test_read_lerobot_skips_episodes_with_missing_videos(
    lerobot_dataset, test_session, caplog
):
    (
        lerobot_dataset
        / VIDEO_PATH.format(video_key=WRIST, chunk_index=0, file_index=1)
    ).unlink()

    with pytest.raises(FileNotFoundError, match="missing_video"):
        dc.read_lerobot(lerobot_dataset.as_uri(), session=test_session).to_list()

    with caplog.at_level(logging.WARNING, logger="datachain"):
        chain = dc.read_lerobot(
            lerobot_dataset.as_uri(), session=test_session, missing="skip"
        )
        assert sorted(chain.to_values("episode_index")) == [0, 1]

    assert "Skipped 1 of 3 episodes" in caplog.text

    kept = dc.read_lerobot(
        lerobot_dataset.as_uri(), session=test_session, missing="keep"
    )
    assert sorted(kept.to_values("episode_index")) == [0, 1, 2]


def test_read_lerobot_rejects_unsupported_version(tmp_dir, test_session):
    _write_info(tmp_dir / "old", version="v1.0")

    with pytest.raises(ValueError, match=r"Unsupported LeRobot v1\.0"):
        dc.read_lerobot((tmp_dir / "old").as_uri(), session=test_session)


@pytest.mark.parametrize(
    "video_path",
    [
        "videos/{video_key}/chunk-{chunk_index:0999999999d}/file-{file_index:03d}.mp4",
        "videos/{video_key}/chunk-{chunk_index:0100d}/file-{file_index:03d}.mp4",
        "videos/{video_key}/chunk-{chunk_index:{file_index}d}.mp4",
        "videos/{video_key.__class__}/file-{file_index:03d}.mp4",
    ],
)
def test_read_lerobot_rejects_unsupported_video_path(tmp_dir, test_session, video_path):
    _write_info(tmp_dir / "bad", video_path=video_path)

    with pytest.raises(ValueError, match="unsupported video_path"):
        dc.read_lerobot((tmp_dir / "bad").as_uri(), session=test_session)


def test_read_lerobot_accepts_two_digit_zero_padded_width(tmp_dir, test_session):
    video_path = "videos/{video_key}/chunk-{chunk_index:010d}/file-{file_index:03d}.mp4"
    _make_dataset(tmp_dir / "ds", video_path=video_path)

    chain = dc.read_lerobot((tmp_dir / "ds").as_uri(), session=test_session)

    tops = chain.order_by("episode_index").to_values("videos.observation_images_top")
    assert [top.video.path for top in tops] == [
        "videos/observation.images.top/chunk-0000000000/file-000.mp4"
    ] * 3


def test_read_lerobot_requires_info_json(tmp_dir, test_session):
    (tmp_dir / "empty" / "data").mkdir(parents=True)
    (tmp_dir / "empty" / "data" / "x.parquet").write_bytes(b"x")

    with pytest.raises(ValueError, match=r"Expected one meta/info\.json"):
        dc.read_lerobot((tmp_dir / "empty").as_uri(), session=test_session)


def test_read_lerobot_keeps_schema_when_all_videos_missing(
    lerobot_dataset, test_session
):
    for video in (lerobot_dataset / "videos").rglob("*.mp4"):
        video.unlink()

    chain = dc.read_lerobot(
        lerobot_dataset.as_uri(), session=test_session, missing="skip"
    )

    assert chain.count() == 0
    assert chain.schema["episode_index"] == int | None
    assert chain.schema["tasks"] == list[str | None] | None
    assert chain.to_values("videos.observation_images_top.start") == []


@pytest.mark.parametrize("cache", [False, True])
def test_read_lerobot_fails_on_metadata_changed_since_listing(
    lerobot_dataset, test_session, cache
):
    dc.read_lerobot(lerobot_dataset.as_uri(), session=test_session)
    shard = lerobot_dataset / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    pq.write_table(pq.read_table(shard).slice(0, 1), shard)

    with pytest.raises(FileNotFoundError, match="changed in storage"):
        dc.read_lerobot(
            lerobot_dataset.as_uri(), session=test_session, settings={"cache": cache}
        )


def test_read_lerobot_reads_metadata_uncached_in_exact_ranges(
    lerobot_dataset, test_session, mocker
):
    from datachain.client.fsspec import Client

    spy = mocker.spy(Client, "open_object")
    dc.read_lerobot(
        lerobot_dataset.as_uri(), session=test_session, settings={"cache": True}
    )

    assert spy.call_count == 3  # info.json and two episode shards
    for call in spy.call_args_list:
        assert call.kwargs == {"use_cache": False, "block_size": 0}
    files = dc.read_storage(lerobot_dataset.as_uri(), session=test_session)
    cache = test_session.catalog.cache
    assert not any(cache.contains(f) for f in files.to_values("file"))


def test_read_lerobot_twice_keeps_the_same_schema(lerobot_dataset, test_session):
    first = dc.read_lerobot(lerobot_dataset.as_uri(), session=test_session)
    second = dc.read_lerobot(lerobot_dataset.as_uri(), session=test_session)

    assert first.schema["videos"].__name__ == second.schema["videos"].__name__
    assert first.signals_schema.serialize() == second.signals_schema.serialize()


def test_read_lerobot_names_videos_by_cameras(lerobot_dataset, test_session):
    both = dc.read_lerobot(lerobot_dataset.as_uri(), session=test_session)
    _patch_json(
        lerobot_dataset / "meta/info.json", lambda info: info["features"].pop(WRIST)
    )

    top = dc.read_lerobot(lerobot_dataset.as_uri(), session=test_session, update=True)

    assert list(top.schema["videos"].model_fields) == ["observation_images_top"]
    assert top.schema["videos"].__name__ != both.schema["videos"].__name__


def test_read_lerobot_concurrent_shards_order_and_promotion(
    lerobot_dataset, test_session
):
    shards = lerobot_dataset / "meta/episodes/chunk-000"
    for name, sc, st, sv, svt in (
        ("file-000.parquet", [None, None], pa.null(), [1, 2], pa.int64()),
        ("file-001.parquet", [3.5], pa.float64(), [3.5], pa.float64()),
    ):
        p = shards / name
        t = pq.read_table(p).drop_columns(["stats/action/mean"])
        t = t.append_column("score", pa.array(sc, st))
        pq.write_table(t.append_column("stats/action/mean", pa.array(sv, svt)), p)
    chain = dc.read_lerobot(lerobot_dataset.as_uri(), session=test_session)
    assert chain.schema["score"] == float | None
    assert "stats_action_mean" not in chain.schema
    got = chain.order_by("sys.id").to_list("episode_index", "score")
    assert got == [(0, None), (1, None), (2, 3.5)]


def test_read_lerobot_hash_tracks_narrowing_listing_and_missing(
    lerobot_dataset, test_session
):
    from datachain.query import dataset as ds
    from datachain.query import pushdown as pd

    uri = lerobot_dataset.as_uri()
    first = dc.read_lerobot(uri, session=test_session)
    second = dc.read_lerobot(uri, session=test_session)
    assert first._query.hash() == second._query.hash()

    keep_c = dc.read_lerobot(uri, session=test_session, missing="keep")
    skip_c = dc.read_lerobot(uri, session=test_session, missing="skip")
    assert len({first._query.hash(), keep_c._query.hash(), skip_c._query.hash()}) == 3
    for body in (True, False):
        assert (
            len(
                {
                    c._query.steps[-1].udf.hash(include_body=body)
                    for c in (first, keep_c, skip_c)
                }
            )
            == 3
        )

    step = first._query.steps[-1]
    n1 = pd.narrow_step(step, [ds.SQLFilter((dc.C("episode_index") <= 1,))])
    n2 = pd.narrow_step(step, [ds.SQLFilter((dc.C("episode_index") <= 2,))])
    nc = pd.narrow_step(step, [ds.SQLSelect((dc.C("episode_index"),))])
    assert len({step.udf.hash(), n1.udf.hash(), n2.udf.hash(), nc.udf.hash()}) == 4

    shard = lerobot_dataset / "meta/episodes/chunk-000/file-000.parquet"
    pq.write_table(pq.read_table(shard).slice(0, 1), shard)
    changed = dc.read_lerobot(uri, session=test_session, update=True)
    assert changed._query.hash() != first._query.hash()


def test_read_lerobot_filter_and_column_pushdown(lerobot_dataset, test_session, mocker):
    from datachain.lib import arrow

    uri = lerobot_dataset.as_uri()
    s0 = lerobot_dataset / "meta/episodes/chunk-000/file-000.parquet"
    pq.write_table(pq.read_table(s0), s0, row_group_size=1)
    scan_spy = mocker.spy(arrow, "_scan_groups")
    read_spy = mocker.spy(arrow, "read_batches")

    chain = dc.read_lerobot(uri, session=test_session)
    chain.filter(dc.C("episode_index") <= 0).save("sub")
    assert read_spy.call_count == 0
    assert scan_spy.call_count == 1 and len(scan_spy.call_args.args[1]) == 1

    saved = dc.read_dataset("sub", session=test_session)
    ((ep, ln, top, wrist),) = saved.to_list(
        "episode_index",
        "length",
        "videos.observation_images_top",
        "videos.observation_images_wrist",
    )
    assert (ep, ln, top.start, top.end) == (0, 5, 0.0, 0.5)
    assert (wrist.start, wrist.end) == (0.0, 0.5)
    assert _frame_values(top) == [0, 20, 40, 60, 80]

    chain.select("episode_index").to_list()
    assert read_spy.call_count > 0
    for call in read_spy.call_args_list:
        seen = set(call.kwargs["columns"])
        assert "episode_index" in seen and "tasks" not in seen

    read_spy.reset_mock()
    kept = dc.read_lerobot(uri, session=test_session, missing="keep")
    kept.select("episode_index").to_list()
    assert read_spy.call_count > 0
    for call in read_spy.call_args_list:
        seen = set(call.kwargs["columns"])
        assert seen == {"episode_index"}


def test_read_lerobot_sql_fallback_filters(lerobot_dataset, test_session, mocker):
    from datachain.lib import arrow

    filter_spy = mocker.spy(arrow, "filter_batches")
    chain = dc.read_lerobot(lerobot_dataset.as_uri(), session=test_session)
    top_s = "videos.observation_images_top.start"
    ep, top = dc.C("episode_index"), dc.C(top_s)

    got = chain.filter(top > 0.4).order_by("episode_index")
    assert got.to_list("episode_index", top_s) == [(1, 0.5), (2, 0.8)]
    assert filter_spy.call_count == 0
    got_or = chain.filter((ep == 0) | (top > 0.7)).order_by("episode_index")
    assert got_or.to_values("episode_index") == [0, 2]
    assert filter_spy.call_count == 0
    got_and = chain.filter((ep <= 1) & (top > 0.4)).order_by("episode_index")
    assert got_and.to_list("episode_index", top_s) == [(1, 0.5)]
    assert filter_spy.call_count > 0


def test_read_lerobot_reserved_names_maps_structs_and_missing_video_path(
    lerobot_dataset, test_session
):
    uri, shards = lerobot_dataset.as_uri(), lerobot_dataset / "meta/episodes/chunk-000"
    s0 = shards / "file-000.parquet"
    (shards / "file-001.parquet").unlink()
    t0 = pq.read_table(s0)

    def read():
        return dc.read_lerobot(uri, session=test_session, update=True)

    m = pa.array([[("x", 4), ("y", 5)], [("a", 1)]], pa.map_(pa.string(), pa.int64()))
    st = pa.struct([("A-B", pa.int64())])
    t = t0.append_column("model_config", pa.array(["c0", "c1"]))
    t = t.append_column("model_dump", pa.array(["d0", "d1"]))
    t = t.append_column("tags", m)
    t = t.append_column("meta", pa.array([{"A-B": 4}, None], st))
    pq.write_table(t, s0)
    got = (
        read()
        .order_by("episode_index")
        .to_list("model_config", "model_dump", "tags", "meta.a_b")
    )
    assert got == [
        ("c0", "d0", {"x": 4, "y": 5}, 4),
        ("c1", "d1", {"a": 1}, None),
    ]

    pq.write_table(t0, s0)
    _patch_json(lerobot_dataset / "meta/info.json", lambda info: info.pop("video_path"))
    with pytest.raises(ValueError, match="missing video_path"):
        read().to_list()

    pq.write_table(pa.table({"episode_index": pa.array([], pa.int64())}), s0)
    empty = read()
    assert empty.count() == 0
    assert empty.to_values("videos.observation_images_top.start") == []


def test_read_lerobot_skips_non_matching_shards_and_reuses_metadata(
    lerobot_dataset, test_session, mocker
):
    from datachain.client.fsspec import Client
    from datachain.lib import arrow

    uri = lerobot_dataset.as_uri()
    chain = dc.read_lerobot(uri, session=test_session)
    opened: list[str] = []
    reads: list[tuple[int, int]] = []
    orig_open = Client.open_object

    def _spy_open(self, file, *args, **kwargs):
        opened.append(file.path)
        stream = orig_open(self, file, *args, **kwargs)
        orig_read = stream.read

        def _spy_read(n=-1):
            pos = stream.tell()
            data = orig_read(n)
            reads.append((pos, len(data)))
            return data

        stream.read = _spy_read
        return stream

    mocker.patch.object(Client, "open_object", _spy_open)
    fd_spy = mocker.spy(arrow, "file_dataset")

    for expr, exp_rows, exp_shards in (
        (
            dc.C("episode_index") <= 1,
            [(0, 5), (1, 3)],
            ["meta/episodes/chunk-000/file-000.parquet"],
        ),
        (
            dc.C("episode_index") == 2,
            [(2, 4)],
            ["meta/episodes/chunk-000/file-001.parquet"],
        ),
        (dc.C("episode_index") == 99, [], []),
    ):
        opened.clear()
        reads.clear()
        got = (
            chain.filter(expr)
            .order_by("episode_index")
            .to_list("episode_index", "length")
        )
        assert got == exp_rows
        assert opened == exp_shards
        assert fd_spy.call_count == 0
        if exp_shards:
            size = (lerobot_dataset / exp_shards[0]).stat().st_size
            assert all(pos + n < size for pos, n in reads)

    s0 = lerobot_dataset / "meta/episodes/chunk-000/file-000.parquet"
    pq.write_table(pq.read_table(s0).slice(0, 1), s0)
    with pytest.raises(FileNotFoundError, match="changed in storage"):
        chain.filter(dc.C("episode_index") == 0).to_list()

    with pq.ParquetWriter(s0, pq.read_schema(s0)):
        pass
    reloaded = dc.read_lerobot(uri, session=test_session, update=True)
    assert reloaded.filter(dc.C("episode_index") == 2).to_values("episode_index") == [2]


def test_read_lerobot_multi_campaign_skips_non_matching_shards(
    tmp_dir, test_session, mocker
):
    from datachain.client.fsspec import Client

    camp_a = tmp_dir / "camp_a"
    camp_b = tmp_dir / "camp_b"
    _make_dataset(camp_a)
    _make_dataset(camp_b)
    for root, score_type, vals in (
        (camp_a, pa.int32(), ([1, 2], [3])),
        (camp_b, pa.int64(), ([10, 20], [30])),
    ):
        shards = root / "meta/episodes/chunk-000"
        for fname, sc in zip(
            ("file-000.parquet", "file-001.parquet"), vals, strict=True
        ):
            p = shards / fname
            pq.write_table(
                pq.read_table(p).append_column("score", pa.array(sc, score_type)), p
            )

    chain = dc.read_lerobot([camp_a, camp_b], session=test_session)
    opened: list[tuple[str, str]] = []
    orig_open = Client.open_object

    def _spy_open(self, file, *args, **kwargs):
        opened.append((file.source, file.path))
        return orig_open(self, file, *args, **kwargs)

    mocker.patch.object(Client, "open_object", _spy_open)

    got = (
        chain.filter(dc.C("score") == 30)
        .order_by("uid")
        .to_list("source.name", "episode_index", "score")
    )
    assert got == [("camp_b", 2, 30)]
    assert opened == [(camp_b.as_uri(), "meta/episodes/chunk-000/file-001.parquet")]

    opened.clear()
    got_ep2 = (
        chain.filter(dc.C("episode_index") == 2)
        .order_by("uid")
        .to_list("source.name", "episode_index")
    )
    assert got_ep2 == [("camp_a", 2), ("camp_b", 2)]
    assert sorted(opened) == sorted(
        [
            (camp_a.as_uri(), "meta/episodes/chunk-000/file-001.parquet"),
            (camp_b.as_uri(), "meta/episodes/chunk-000/file-001.parquet"),
        ]
    )


def test_read_lerobot_missing_required_field_in_shard(lerobot_dataset, test_session):
    from tests.utils import unnarrowed

    s0 = lerobot_dataset / "meta/episodes/chunk-000/file-000.parquet"
    field = pa.field("quality", pa.int64(), nullable=False)
    pq.write_table(pq.read_table(s0).append_column(field, pa.array([7, 7])), s0)
    chain = dc.read_lerobot(
        lerobot_dataset.as_uri(), session=test_session, settings={"ephemeral": True}
    )
    assert chain.schema["quality"] == int | None

    def run(pred):
        return (
            chain.filter(pred)
            .order_by("episode_index")
            .to_list("episode_index", "quality")
        )

    for pred, exp in (
        (dc.C("quality") == 0, []),
        (dc.C("quality").is_(None), [(2, None)]),
        (dc.C("quality") == 7, [(0, 7), (1, 7)]),
    ):
        pushed = run(pred)
        with unnarrowed():
            assert pushed == run(pred) == exp


def test_read_lerobot_pins_listing_before_discovery(
    lerobot_dataset, test_session, mocker
):
    from datachain.query.dataset import DatasetQuery

    seen: list[tuple[str, str] | None] = []
    orig_apply = DatasetQuery.apply_steps

    def spy_apply(self, *args, **kwargs):
        step = self.starting_step
        seen.append(None if step is None else (step.dataset.name, step.dataset_version))
        return orig_apply(self, *args, **kwargs)

    mocker.patch.object(DatasetQuery, "apply_steps", spy_apply)
    set_step = mocker.spy(DatasetQuery, "_set_starting_step")

    chain = dc.read_lerobot(lerobot_dataset.as_uri(), session=test_session)
    step = chain._query.starting_step
    assert step is not None
    pinned = (step.dataset.name, step.dataset_version)
    assert seen and all(s == pinned for s in seen)
    assert set_step.call_count == 1
    before_exec = len(seen)
    assert sorted(chain.to_values("episode_index")) == [0, 1, 2]
    assert len(seen) == before_exec + 1
    assert all(s == pinned for s in seen)
    assert set_step.call_count == 1


V2_DATA = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
V2_VIDEO = (
    "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
)


def _numpy_stats(values):
    return {
        "min": values.min(axis=0).tolist(),
        "max": values.max(axis=0).tolist(),
        "mean": values.mean(axis=0).tolist(),
        "std": values.std(axis=0).tolist(),
        "count": [len(values)],
    }


def _action_stats(x):
    return _numpy_stats(np.column_stack((x, -np.asarray(x))))


def _patch_json(path, fn):
    data = json.loads(path.read_text())
    fn(data)
    path.write_text(json.dumps(data))


def _patch_jsonl(path, fn):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    fn(rows)
    _write_jsonl(path, rows)


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _v2_campaign(root, *, version="v2.1", base=0, video=False):
    meta = root / "meta"
    meta.mkdir(parents=True)
    features = {
        "action": {"dtype": "float32", "shape": [2], "names": ["x", "y"]},
        "reward": {"dtype": "int64", "shape": [1]},
        "observation.state": {"dtype": "float32", "shape": [1]},
    }
    if video:
        features[TOP] = {"dtype": "video", "shape": [16, 16, 3]}
    info = {
        "codebase_version": version,
        "chunks_size": 1,
        "total_episodes": 2,
        "features": features,
        "fps": FPS,
        "data_path": V2_DATA,
        "video_path": V2_VIDEO,
    }
    (meta / "info.json").write_text(json.dumps(info))
    (meta / "modality.json").write_text("{}")
    _write_jsonl(meta / "tasks.jsonl", [{"task_index": 1, "task": "fold"}])
    episodes, stats, actions = [], [], []
    for ep, n in enumerate((2, 3)):
        episodes.append({"episode_index": ep, "tasks": ["fold"], "length": n})
        if ep:
            episodes[-1]["result"] = "ok"
        coords = {"episode_index": ep, "episode_chunk": ep}
        path = root / V2_DATA.format(**coords)
        path.parent.mkdir(parents=True)
        x = np.arange(n) + 5 * ep + base
        action = np.column_stack((x, -x))
        actions.append(x)
        stats.append({"episode_index": ep, "stats": {"action": _action_stats(x)}})
        pq.write_table(
            pa.table(
                {
                    "index": np.arange(n) + sum(e["length"] for e in episodes[:-1]),
                    "frame_index": np.arange(n),
                    "timestamp": np.arange(n) / FPS,
                    "episode_index": [ep] * n,
                    "task_index": [1] * n,
                    "action": action.tolist(),
                    "reward": x,
                    "observation.state": x,
                }
            ),
            path,
        )
        if video:
            _write_video(root / V2_VIDEO.format(**coords, video_key=TOP), n)
    _write_jsonl(meta / "episodes.jsonl", episodes)
    if version == "v2.0":
        (meta / "stats.json").write_text(
            json.dumps({"action": _action_stats(np.concatenate(actions))})
        )
    else:
        _write_jsonl(meta / "episodes_stats.jsonl", stats)
    return root


@pytest.mark.parametrize("version", ["v2.0", "v2.1"])
def test_v2_episode_assets(tmp_path, test_session, version):
    root = _v2_campaign(tmp_path / "campaign", version=version, video=True)
    chain = dc.read_lerobot(root, session=test_session)
    assert set(chain.schema) == {
        "uid",
        "source",
        "task",
        "frames",
        "videos",
        "issues",
        "episode_index",
        "tasks",
        "length",
        "result",
    }
    [(uid, source, task, frames, video, result, issues)] = chain.filter(
        dc.C("length") > 2
    ).to_list(
        "uid",
        "source",
        "task",
        "frames",
        "videos.observation_images_top",
        "result",
        "issues",
    )
    assert (uid, task, result, issues) == (f"{root.as_uri()}:1", "fold", "ok", [])
    assert source.total_episodes == 2
    assert source.modality_file.path == "meta/modality.json"
    if version == "v2.0":
        assert source.stats_file.path == "meta/stats.json"
        assert source.episodes_stats_file is None
    else:
        assert source.episodes_stats_file.path == "meta/episodes_stats.jsonl"
    assert (frames.start, frames.end, frames.episode_index) == (0, 3, 1)
    assert frames.dataset_from_index is frames.dataset_to_index is None
    table = frames.to_arrow()
    assert table["reward"].to_pylist() == [5, 6, 7]
    assert table["index"].to_pylist() == [2, 3, 4]
    assert table["frame_index"].to_pylist() == [0, 1, 2]
    assert table["timestamp"].to_pylist() == [0, 1 / FPS, 2 / FPS]
    assert (video.start, video.end) == (0, 3 / FPS)
    assert _frame_values(video) == [0, 20, 40]


@pytest.mark.parametrize("asset", ["data", "video", "length"])
def test_v2_missing_policies(tmp_path, test_session, asset):
    root = _v2_campaign(tmp_path / "campaign", video=True)
    coords = {"episode_index": 1, "episode_chunk": 1}
    if asset == "length":
        _patch_jsonl(
            root / "meta/episodes.jsonl", lambda rows: rows[1].update(length=0)
        )
    else:
        template = V2_DATA if asset == "data" else V2_VIDEO
        (root / template.format(**coords, video_key=TOP)).unlink()
    issue = "missing_video" if asset == "video" else "missing_data"
    with pytest.raises(
        ValueError if asset == "length" else FileNotFoundError, match=issue
    ):
        dc.read_lerobot(root, session=test_session).count()
    kept = dc.read_lerobot(root, session=test_session, missing="keep")
    [(frames, video, issues)] = kept.filter(dc.C("episode_index") == 1).to_list(
        "frames", "videos.observation_images_top", "issues"
    )
    assert (video if asset == "video" else frames) is None
    assert any(i.startswith(issue) for i in issues)
    assert dc.read_lerobot(root, session=test_session, missing="skip").to_values(
        "episode_index"
    ) == [0]


@pytest.mark.parametrize("empty", [True, False])
def test_v2_requires_episode_metadata(tmp_path, test_session, empty):
    root = _v2_campaign(tmp_path / "campaign")
    path = root / "meta/episodes.jsonl"
    if empty:
        path.write_text("\n")
    else:
        path.unlink()
    with pytest.raises(ValueError, match=r"meta/episodes\.jsonl"):
        dc.read_lerobot(root, session=test_session)


@pytest.mark.parametrize("length", [1, 2])
def test_v2_stale_length(tmp_path, test_session, length):
    root = _v2_campaign(tmp_path / "campaign")
    _patch_jsonl(
        root / "meta/episodes.jsonl", lambda rows: rows[1].update(length=length)
    )
    [frames] = (
        dc.read_lerobot(root, session=test_session)
        .filter(dc.C("episode_index") == 1)
        .to_values("frames")
    )
    with pytest.raises(ValueError, match=f"Expected {length} frames, file has 3 rows"):
        frames.to_arrow()


@pytest.mark.parametrize("values", [[1, "x"], [1, 2**64]])
def test_v2_invalid_episode_metadata_names_file(tmp_path, test_session, values):
    root = _v2_campaign(tmp_path / "campaign")
    _write_jsonl(
        root / "meta/episodes.jsonl",
        [{"episode_index": i, "extra": value} for i, value in enumerate(values)],
    )
    with pytest.raises(ValueError, match=r"in meta/episodes\.jsonl"):
        dc.read_lerobot(root, session=test_session)


def test_v2_duplicate_episode(tmp_path, test_session):
    root = _v2_campaign(tmp_path / "campaign")
    path = root / "meta/episodes.jsonl"
    path.write_text(path.read_text() * 2)
    with pytest.raises(ValueError, match="Duplicate episode_index"):
        dc.read_lerobot(root, session=test_session).count()


def test_v2_reads_pinned_episode_metadata_at_execution(tmp_path, test_session):
    root = _v2_campaign(tmp_path / "campaign")
    chain = dc.read_lerobot(root, session=test_session)
    path = root / "meta/episodes.jsonl"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(FileNotFoundError, match="changed in storage"):
        chain.to_values("episode_index")
