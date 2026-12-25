import io
import os

import pytest
from mcap.exceptions import McapError
from mcap.writer import CompressionType
from mcap.writer import Writer as McapWriter

import datachain as dc
from datachain.cache import Cache
from datachain.lib.file import File, FileError
from datachain.lib.mcap import McapFile, McapSlice, _read_summary
from datachain.lib.tar import process_tar
from tests.utils import make_tar, skip_if_not_sqlite

T0 = 1_700_000_000_000_000_000
SEC = 1_000_000_000
# /a: 1 s apart over 0..9 s, /b: 2.5 s apart over 0..7.5 s
A_TIMES = [T0 + i * SEC for i in range(10)]
B_TIMES = [T0 + i * 2_500_000_000 for i in range(4)]


def mcap_bytes(**writer_options) -> bytes:
    buf = io.BytesIO()
    w = McapWriter(buf, chunk_size=64, **writer_options)
    w.start()
    schema = w.register_schema("A", "jsonschema", b"{}")
    a = w.register_channel("/a", "json", schema)
    b = w.register_channel("/b", "raw", 0)
    msgs = [(t, a, b"a%d" % i) for i, t in enumerate(A_TIMES)]
    msgs += [(t, b, b"b%d" % i) for i, t in enumerate(B_TIMES)]
    for t, ch, data in sorted(msgs):
        w.add_message(ch, log_time=t, data=data, publish_time=t + 1)
    w.finish()
    return buf.getvalue()


@pytest.fixture
def mcap_dir(tmp_dir):
    (tmp_dir / "ep1.mcap").write_bytes(mcap_bytes())
    (tmp_dir / "ep2.mcap").write_bytes(mcap_bytes())
    (tmp_dir / "notes.txt").write_text("not mcap")
    return tmp_dir


@pytest.fixture
def mcap_file(mcap_dir, test_session):
    return (
        dc.read_mcap(mcap_dir.as_uri(), session=test_session)
        .order_by("mcap.path")
        .to_values("mcap")[0]
    )


def times(messages):
    return [(m.topic, m.log_time - T0) for m in messages]


def test_written_file_has_several_chunks(mcap_file):
    from mcap.reader import make_reader

    with mcap_file.open() as f:
        assert make_reader(f).get_summary().statistics.chunk_count > 3


def test_summary(mcap_file):
    summary = mcap_file.summary()
    assert [tuple(t.model_dump().values()) for t in summary.topics] == [
        ("/a", 10, "json", "A", "jsonschema"),
        ("/b", 4, "raw", "", ""),
    ]
    assert (summary.messages, summary.start, summary.end, summary.duration) == (
        14,
        T0,
        T0 + 9 * SEC,
        9.0,
    )


@pytest.mark.parametrize("topics", ["/b", ["/b"], ("/b", "/missing")])
def test_summary_of_topics(mcap_file, topics):
    summary = mcap_file.summary(topics)
    assert [t.topic for t in summary.topics] == ["/b"]
    assert summary.messages == 4
    assert (summary.start, summary.end) == (T0, T0 + 9 * SEC)


def test_summary_of_no_topics(mcap_file):
    summary = mcap_file.summary([])
    assert (summary.topics, summary.messages) == ([], 0)


def as_mcap(file):
    mcap = McapFile(**file.model_dump())
    mcap._set_stream(file._catalog)
    return mcap


@pytest.mark.parametrize(
    "options", [{"use_statistics": False}, {"repeat_channels": False}]
)
def test_summary_needs_complete_summary_section(tmp_dir, test_session, options):
    (tmp_dir / "bare.mcap").write_bytes(mcap_bytes(**options))
    (file,) = dc.read_storage(tmp_dir.as_uri(), session=test_session).to_values("file")
    with pytest.raises(FileError, match="no complete summary"):
        as_mcap(file).summary()


def test_mcap_inside_tar(tmp_dir, test_session):
    (tmp_dir / "logs.tar").write_bytes(make_tar({"ep.mcap": mcap_bytes()}))
    chain = dc.read_storage((tmp_dir / "logs.tar").as_uri(), session=test_session)
    (member,) = chain.gen(file=process_tar).to_values("file")
    mcap = as_mcap(member)
    assert mcap.summary().messages == 14
    assert [m.data for m in mcap.messages("/b")] == [b"b0", b"b1", b"b2", b"b3"]


def test_messages_in_log_time_order(mcap_file):
    msgs = list(mcap_file.messages())
    assert len(msgs) == 14
    assert [m.log_time for m in msgs] == sorted(A_TIMES + B_TIMES)
    first_a, first_b = msgs[0], msgs[1]
    assert first_a.model_dump() == {
        "topic": "/a",
        "log_time": T0,
        "publish_time": T0 + 1,
        "data": b"a0",
        "message_encoding": "json",
        "schema_name": "A",
        "schema_encoding": "jsonschema",
        "decoded_json": "",
        "header_stamp_ns": None,
        "frame_id": "",
        "mcap": mcap_file.model_dump(),
        "log_time_index": 0,
    }
    assert (first_b.topic, first_b.data, first_b.schema_name) == ("/b", b"b0", "")


def test_messages_by_topic_and_time(mcap_file):
    assert times(mcap_file.messages("/b")) == [
        ("/b", 0),
        ("/b", 2_500_000_000),
        ("/b", 5 * SEC),
        ("/b", 7_500_000_000),
    ]
    assert times(mcap_file.messages(start=T0 + 5 * SEC, end=T0 + 7 * SEC)) == [
        ("/a", 5 * SEC),
        ("/b", 5 * SEC),
        ("/a", 6 * SEC),
    ]
    assert times(mcap_file.messages(["/a"], T0 + 8 * SEC + 1)) == [("/a", 9 * SEC)]
    assert list(mcap_file.messages(end=T0)) == []
    assert list(mcap_file.messages([])) == []


def test_read_mcap_one_row_per_file(mcap_dir, test_session):
    chain = dc.read_mcap(mcap_dir.as_uri(), session=test_session)
    assert set(chain.schema) == {"mcap", "summary"}
    rows = chain.order_by("mcap.path").to_list("mcap", "summary")
    assert [type(m) for m, _ in rows] == [McapFile, McapFile]
    assert [m.path for m, _ in rows] == ["ep1.mcap", "ep2.mcap"]
    assert [(s.messages, s.duration) for _, s in rows] == [(14, 9.0), (14, 9.0)]
    assert len(list(rows[1][0].messages())) == 14


def test_read_mcap_topics_filter_summary(mcap_dir, test_session):
    chain = dc.read_mcap(mcap_dir.as_uri(), topics="/a", session=test_session)
    assert chain.to_values("summary.messages") == [10, 10]


@pytest.mark.parametrize(
    "duration,starts",
    [(4, [0, 4, 8]), (3, [0, 3, 6, 9]), (9, [0, 9]), (9.5, [0]), (100, [0])],
)
def test_read_mcap_slices(mcap_dir, test_session, duration, starts):
    chain = dc.read_mcap(
        f"{mcap_dir.as_uri()}/ep1.mcap", duration=duration, session=test_session
    )
    slices = chain.order_by("mcap.start").to_values("mcap")
    step = round(duration * SEC)
    assert [(s.start - T0, s.end - T0) for s in slices] == [
        (t * SEC, t * SEC + step) for t in starts
    ]
    assert all(type(s) is McapSlice and s.topics == [] for s in slices)
    msgs = [m for s in slices for m in s.messages()]
    assert [m.log_time for m in msgs] == sorted(A_TIMES + B_TIMES)


def test_read_mcap_slice_messages(mcap_dir, test_session):
    chain = dc.read_mcap(
        f"{mcap_dir.as_uri()}/ep1.mcap", duration=4, session=test_session
    )
    middle = chain.order_by("mcap.start").to_values("mcap")[1]
    assert times(middle.messages()) == [
        ("/a", 4 * SEC),
        ("/a", 5 * SEC),
        ("/b", 5 * SEC),
        ("/a", 6 * SEC),
        ("/a", 7 * SEC),
        ("/b", 7_500_000_000),
    ]
    assert times(middle.messages("/b")) == [("/b", 5 * SEC), ("/b", 7_500_000_000)]


def test_read_mcap_slices_of_topics(mcap_dir, test_session):
    chain = dc.read_mcap(
        mcap_dir.as_uri(), topics=["/b"], duration=4, session=test_session
    )
    slices = chain.order_by("mcap.mcap.path", "mcap.start").to_values("mcap")
    assert len(slices) == 6
    assert all(s.topics == ["/b"] for s in slices)
    assert times(slices[1].messages()) == [("/b", 5 * SEC), ("/b", 7_500_000_000)]
    assert times(slices[2].messages()) == []
    assert len(list(slices[1].messages(["/a"]))) == 4


def test_read_mcap_slices_of_missing_topic(mcap_dir, test_session):
    chain = dc.read_mcap(
        mcap_dir.as_uri(), topics="/missing", duration=4, session=test_session
    )
    assert chain.count() == 0


@pytest.mark.parametrize("duration", [0, -1, 1e-10])
def test_read_mcap_rejects_non_positive_duration(mcap_dir, duration):
    with pytest.raises(ValueError, match="duration must be positive"):
        dc.read_mcap(mcap_dir.as_uri(), duration=duration)


def test_read_mcap_slices_survive_save(mcap_dir, test_session):
    dc.read_mcap(mcap_dir.as_uri(), topics="/a", duration=5, session=test_session).save(
        "mcap_slices"
    )
    slices = (
        dc.read_dataset("mcap_slices", session=test_session)
        .order_by("mcap.mcap.path", "mcap.start")
        .to_values("mcap")
    )
    assert [(s.mcap.path, s.start - T0, s.end - T0) for s in slices] == [
        ("ep1.mcap", 0, 5 * SEC),
        ("ep1.mcap", 5 * SEC, 10 * SEC),
        ("ep2.mcap", 0, 5 * SEC),
        ("ep2.mcap", 5 * SEC, 10 * SEC),
    ]
    assert type(slices[0].mcap) is McapFile
    assert [m.data for m in slices[3].messages()] == [b"a5", b"a6", b"a7", b"a8", b"a9"]


@pytest.mark.parametrize("cloud_type", ["s3", "gs", "azure"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
def test_read_mcap_from_cloud_without_cache(cloud_test_catalog, cloud_prefix):
    ctc = cloud_test_catalog
    (ctc.src / cloud_prefix / "ep.mcap").write_bytes(mcap_bytes())
    uri = f"{ctc.src_uri}/{cloud_prefix}"

    chain = dc.read_mcap(
        uri, duration=4, session=ctc.session, settings={"cache": False, "prefetch": 0}
    )
    counts = chain.order_by("mcap.start").map(
        n=lambda mcap: len(list(mcap.messages())), output=int
    )
    assert counts.to_values("n") == [6, 6, 2]

    (summary,) = dc.read_mcap(uri, session=ctc.session).to_values("summary")
    assert summary.messages == 14


def test_summary_and_windows_read_small_blocks(mcap_file, test_session, mocker):
    from datachain.lib.file import PARTIAL_READ_BLOCK_SIZE

    client = test_session.catalog.get_client(mcap_file.source)
    spy = mocker.spy(type(client), "open_object")
    mcap_file.summary()
    list(mcap_file.messages(start=T0))
    list(mcap_file.messages())

    sizes = [call.kwargs.get("block_size") for call in spy.call_args_list]
    assert sizes == [0, PARTIAL_READ_BLOCK_SIZE, None]


@pytest.mark.parametrize(
    "first,second,column,expected",
    [
        ({"duration": 1}, {"duration": 0.5}, "mcap.start", 38),
        ({"topics": "/a"}, {"topics": "/b"}, "summary.messages", 8),
    ],
)
def test_read_mcap_after_option_change_reads_again(
    mcap_dir, test_session, first, second, column, expected
):
    uri = mcap_dir.as_uri()
    dc.read_mcap(uri, session=test_session, **first).to_values(column)

    values = dc.read_mcap(uri, session=test_session, **second).to_values(column)

    assert (len(values) if "duration" in second else sum(values)) == expected


def test_read_mcap_ignores_topics_changed_after_the_call(mcap_dir, test_session):
    topics = ["/b"]
    chain = dc.read_mcap(mcap_dir.as_uri(), topics=topics, session=test_session)

    topics[0] = "/a"

    assert chain.to_values("summary.messages") == [4, 4]


class UpperDecoder:
    def decoder_for(self, message_encoding, schema):
        return bytes.upper if message_encoding == "json" else None


def test_messages_decoded_by_factories(mcap_file):
    factories = [UpperDecoder()]
    msgs = list(mcap_file.messages("/a", end=T0 + 2 * SEC, decoder_factories=factories))
    assert [m.decoded for m in msgs] == [b"A0", b"A1"]
    assert [m.decoded for m in mcap_file.messages("/a", end=T0 + SEC)] == [None]


@pytest.mark.parametrize("cloud_type", ["s3", "gs", "azure"], indirect=True)
@pytest.mark.parametrize("cache", [False, True])
def test_read_mcap_summary_does_not_populate_cache(
    cloud_test_catalog, cloud_prefix, cache, mocker
):
    ctc = cloud_test_catalog
    (ctc.src / cloud_prefix / "ep.mcap").write_bytes(mcap_bytes())
    download_spy = mocker.spy(Cache, "download")
    chain = dc.read_mcap(
        f"{ctc.src_uri}/{cloud_prefix}",
        session=ctc.session,
        settings={"cache": cache, "prefetch": 2},
    )
    assert chain._settings.prefetch == 2

    [(mcap, summary)] = chain.to_list("mcap", "summary")

    assert summary.messages == 14
    assert download_spy.call_count == 0
    assert mcap.get_local_path() is None
    assert len(list(mcap.messages())) == 14
    assert (mcap.get_local_path() is not None) == cache


def test_mcap_summary_reads_exact_magic_footer_and_summary_ranges(
    tmp_dir, test_session, mocker
):
    from fsspec.spec import AbstractBufferedFile
    from mcap.reader import FOOTER_SIZE, MAGIC_SIZE

    buf = io.BytesIO()
    w = McapWriter(buf, chunk_size=64 * 1024, compression=CompressionType.NONE)
    w.start()
    ch = w.register_channel("/a", "raw", w.register_schema("A", "raw", b""))
    w.add_message(ch, log_time=T0, data=b"p" * 32768, publish_time=T0)
    w.finish()
    raw = buf.getvalue()

    path = tmp_dir / "payload.mcap"
    path.write_bytes(raw)
    (file,) = dc.read_storage(path.as_uri(), session=test_session).to_values("file")
    ranges: list[tuple[int, int]] = []

    class _RangeFile(AbstractBufferedFile):
        def _fetch_range(self, start: int, end: int) -> bytes:
            end = min(end, len(raw))
            ranges.append((start, end))
            return raw[start:end]

    def fake_open_read(self, *, client=None, block_size=None, cache=None):
        assert block_size == 0
        return _RangeFile(None, "ep.mcap", mode="rb", size=len(raw), cache_type="none")

    mocker.patch.object(McapFile, "_open_read", fake_open_read)
    summary = as_mcap(file).summary()

    assert summary.messages == 1
    assert len(ranges) == 3
    assert ranges[0] == (0, MAGIC_SIZE)
    assert ranges[1] == (len(raw) - (FOOTER_SIZE + MAGIC_SIZE), len(raw))
    assert 32768 < ranges[2][0] < ranges[2][1] == ranges[1][0]
    assert sum(end - start for start, end in ranges) < 2048


class _Unseekable(io.BytesIO):
    def seekable(self):
        return False


def test_read_summary_of_unseekable_stream_matches_seekable():
    data = mcap_bytes()
    seekable = _read_summary(io.BytesIO(data))
    unseekable = _read_summary(_Unseekable(data))
    assert unseekable.statistics == seekable.statistics


def test_read_summary_without_summary_section_or_footer():
    data = bytearray(mcap_bytes())
    footer = len(data) - 8 - 29
    data[footer + 9 : footer + 17] = bytes(8)
    assert _read_summary(io.BytesIO(bytes(data))) is None
    data[footer] = 0x05
    with pytest.raises(McapError):
        _read_summary(io.BytesIO(bytes(data)))


def payload_mcap_bytes(payload: bytes = b"", schema_data: bytes = b"") -> bytes:
    buf = io.BytesIO()
    w = McapWriter(buf, chunk_size=1024, compression=CompressionType.NONE)
    w.start()
    ch = w.register_channel("/a", "raw", w.register_schema("A", "raw", schema_data))
    w.add_message(ch, log_time=T0, data=payload, publish_time=T0)
    w.finish()
    return buf.getvalue()


def test_read_mcap_from_http_server_without_range_support(
    http_server_without_ranges, tmp_path, test_session
):
    data = payload_mcap_bytes(b"p" * 6 * 1024 * 1024)
    assert len(data) > 6 * 1024 * 1024
    (tmp_path / "big.mcap").write_bytes(data)

    chain = dc.read_mcap(f"{http_server_without_ranges}/big.mcap", session=test_session)
    [(mcap, summary)] = chain.to_list("mcap", "summary")

    assert summary.messages == 1
    assert mcap.summary("/a").messages == 1


def test_summary_with_large_schema_keeps_one_copy_in_memory(tmp_dir, test_session):
    import tracemalloc

    schema_size = 8 * 1024 * 1024
    (tmp_dir / "schema.mcap").write_bytes(
        payload_mcap_bytes(schema_data=bytes(schema_size))
    )
    (file,) = dc.read_storage(tmp_dir.as_uri(), session=test_session).to_values("file")
    mcap = as_mcap(file)

    tracemalloc.start()
    try:
        summary = mcap.summary()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert summary.messages == 1
    assert peak < 1.5 * schema_size


@pytest.fixture
def http_fetched_bytes(monkeypatch):
    from fsspec.implementations.http import HTTPFile

    fetched = []
    fetch_range = HTTPFile._fetch_range

    def counting_fetch_range(self, start, end):
        data = fetch_range(self, start, end)
        fetched.append(len(data))
        return data

    monkeypatch.setattr(HTTPFile, "_fetch_range", counting_fetch_range)
    return fetched


def test_summary_over_http_reads_exact_ranges(
    http_server, tmp_path, catalog, http_fetched_bytes
):
    data = payload_mcap_bytes(b"p" * 6 * 1024 * 1024)
    (tmp_path / "big.mcap").write_bytes(data)
    mcap = McapFile(source=http_server, path="big.mcap", size=len(data))
    mcap._set_stream(catalog, caching_enabled=False)

    assert mcap.summary().messages == 1
    assert len(http_fetched_bytes) == 3
    assert sum(http_fetched_bytes) < 4096


def tar_member_mcap(tmp_path, catalog, source, data: bytes | None = None) -> McapFile:
    import tarfile

    data = mcap_bytes() if data is None else data
    raw = make_tar({"pad.bin": bytes(6 * 1024 * 1024), "ep.mcap": data})
    (tmp_path / "logs.tar").write_bytes(raw)
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        info = archive.getmember("ep.mcap")
    parent = File(source=source, path="logs.tar", size=len(raw))
    mcap = McapFile(
        source=source,
        path="logs.tar/ep.mcap",
        size=info.size,
        location=[
            {
                "vtype": "tar",
                "parent": parent.model_dump(),
                "offset": info.offset_data,
                "size": info.size,
            }
        ],
    )
    mcap._set_stream(catalog, caching_enabled=False)
    return mcap


def test_summary_of_tar_member_over_http_without_range_support(
    http_server_without_ranges, tmp_path, catalog
):
    mcap = tar_member_mcap(tmp_path, catalog, http_server_without_ranges)

    assert mcap.summary().messages == 14


@pytest.mark.parametrize("in_tar", [False, True])
@pytest.mark.parametrize(
    "options", [{"use_statistics": False}, {"repeat_channels": False}]
)
def test_summary_over_http_without_range_support_needs_complete_summary_section(
    http_server_without_ranges, tmp_path, catalog, options, in_tar
):
    if in_tar:
        mcap = tar_member_mcap(
            tmp_path, catalog, http_server_without_ranges, mcap_bytes(**options)
        )
    else:
        (tmp_path / "bare.mcap").write_bytes(mcap_bytes(**options))
        mcap = McapFile(source=http_server_without_ranges, path="bare.mcap")
        mcap._set_stream(catalog, caching_enabled=False)

    with pytest.raises(FileError, match="no complete summary"):
        mcap.summary()


def test_read_mcap_missing_modes_and_full_scan(tmp_dir, test_session, caplog):
    import logging

    logs = tmp_dir / "mixed"
    logs.mkdir()
    (logs / "ok.mcap").write_bytes(mcap_bytes())
    buf = io.BytesIO()
    w = McapWriter(buf, use_chunking=False)
    w.start()
    ch = w.register_channel("/a", "raw", 0)
    w.add_message(ch, log_time=T0, data=b"x", publish_time=T0)
    (logs / "crashed.mcap").write_bytes(buf.getvalue())
    uri = logs.as_uri()

    # Default missing="raise" fails on unfinalized files in both file and window modes.
    with pytest.raises(FileError, match="no complete summary"):
        dc.read_mcap(uri, session=test_session).to_list("mcap")
    with pytest.raises(FileError, match="no complete summary"):
        dc.read_mcap(uri, duration=3, session=test_session).to_list("mcap")

    # missing="keep" preserves unfinalized files with summary=None in file mode.
    dc.read_mcap(uri, missing="keep", session=test_session).save("mcap_mixed")
    chain = dc.read_dataset("mcap_mixed", session=test_session)
    rows = dict(chain.to_list("mcap.path", "summary"))
    assert rows["ok.mcap"] is not None and rows["ok.mcap"].messages == 14
    assert rows["crashed.mcap"] is None

    # Broken files are filterable in SQL and recoverable with allow_full_scan=True.
    broken = chain.filter(dc.C("summary.messages").is_(None)).to_values("mcap.path")
    assert broken == ["crashed.mcap"]

    scanned = dict(
        dc.read_mcap(uri, allow_full_scan=True, session=test_session).to_list(
            "mcap.path", "summary.messages"
        )
    )
    assert scanned == {"ok.mcap": 14, "crashed.mcap": 1}

    # missing="skip" drops unfinalized files with a warning in both modes.
    with caplog.at_level(logging.WARNING, logger="datachain"):
        kept_files = dc.read_mcap(uri, missing="skip", session=test_session).to_values(
            "mcap.path"
        )
        kept_slices = dc.read_mcap(
            uri, duration=5, missing="skip", session=test_session
        ).to_values("mcap.mcap.path")
    assert kept_files == ["ok.mcap"]
    assert set(kept_slices) == {"ok.mcap"}
    assert caplog.text.count("crashed.mcap") == 2


def test_read_mcap_episode_composition_delta_and_validation(
    tmp_dir, test_session, mocker
):
    from datachain.lib.mcap import _MAX_INT64

    logs = tmp_dir / "ep_logs"
    logs.mkdir()

    def _ep_bytes(n_msgs: int) -> bytes:
        buf = io.BytesIO()
        w = McapWriter(buf, compression=CompressionType.NONE)
        w.start()
        ch = w.register_channel("/a", "raw", 0)
        for i in range(n_msgs):
            w.add_message(
                ch, log_time=T0 + i * SEC, data=b"x", publish_time=T0 + i * SEC
            )
        w.add_metadata(
            "episode",
            {"task": "pick", "start_ns": str(T0), "end_ns": str(T0 + 3 * SEC)},
        )
        w.add_metadata(
            "episode",
            {"start_ns": str(T0 + 3 * SEC), "end_ns": str(T0 + 6 * SEC)},
        )
        w.finish()
        return buf.getvalue()

    (logs / "run.mcap").write_bytes(_ep_bytes(6))

    def episode_windows(mcap: McapFile):
        for rec in mcap.metadata("episode"):
            ep = McapSlice(
                mcap=mcap,
                start=int(rec.metadata["start_ns"]),
                end=int(rec.metadata["end_ns"]),
                topics=["/a"],
            )
            for win in ep.windows(2):
                yield rec.metadata.get("task"), win

    windows = (
        dc.read_mcap(logs.as_uri(), session=test_session)
        .settings(prefetch=0)
        .gen(
            episode_windows,
            params=["mcap"],
            output={"task": str | None, "mcap": McapSlice},
        )
    )
    rows = windows.order_by("mcap.start").to_list("task", "mcap")
    assert [(t, s.start - T0, s.end - T0) for t, s in rows] == [
        ("pick", 0, 2 * SEC),
        ("pick", 2 * SEC, 3 * SEC),
        (None, 3 * SEC, 5 * SEC),
        (None, 5 * SEC, 6 * SEC),
    ]
    assert [len(list(s.messages())) for _, s in rows] == [2, 1, 2, 1]

    # Native delta=True skips unchanged files, replays overwrites, removes deletes.
    dc.read_mcap(logs.as_uri(), session=test_session, delta=True).save("mcap_inv_delta")
    dc.read_mcap(logs.as_uri(), duration=3, session=test_session, delta=True).save(
        "mcap_win_delta"
    )
    (logs / "run2.mcap").write_bytes(_ep_bytes(6))
    spy = mocker.spy(McapFile, "summary")
    inv2 = dc.read_mcap(
        logs.as_uri(), session=test_session, delta=True, update=True
    ).save("mcap_inv_delta")
    assert spy.call_count == 1  # only run2.mcap summarized; run.mcap skipped
    assert dict(inv2.to_list("mcap.path", "summary.messages")) == {
        "run.mcap": 6,
        "run2.mcap": 6,
    }

    # Overwrite run.mcap and delete run2.mcap in both inventory and window modes.
    (logs / "run.mcap").write_bytes(_ep_bytes(2))
    (logs / "run2.mcap").unlink()
    inv3 = dc.read_mcap(
        logs.as_uri(), session=test_session, delta=True, update=True
    ).save("mcap_inv_delta")
    win3 = dc.read_mcap(
        logs.as_uri(), duration=3, session=test_session, delta=True, update=True
    ).save("mcap_win_delta")
    assert dict(inv3.to_list("mcap.path", "summary.messages")) == {"run.mcap": 2}
    assert win3.count() == 1

    # Custom list-form delta_on, str delta_on (including whole-model "file"),
    # and explicit delta_result_on=None.
    for extra_delta in (
        {"delta_on": ["file.source", "file.path"]},
        {"delta_on": "file.path"},
        {"delta_on": "file"},
        {"delta_result_on": None},
    ):
        assert (
            dc.read_mcap(logs.as_uri(), session=test_session, delta=True, **extra_delta)
            .save("mcap_custom_delta")
            .count()
            == 1
        )
    assert (
        dc.read_mcap(
            logs.as_uri(),
            duration=3,
            session=test_session,
            delta=True,
            delta_on="file",
        )
        .save("mcap_custom_win_delta")
        .count()
        == 1
    )

    # Custom PathLike, sequence of paths, bytes rejection, INT64_MAX rejection.
    class _PathWrapper:
        def __init__(self, target: str) -> None:
            self._target = target

        def __fspath__(self) -> str:
            return self._target

    assert (
        dc.read_mcap(_PathWrapper(str(logs / "run.mcap")), session=test_session).count()
        == 1
    )
    assert dc.read_mcap((logs / "run.mcap",), session=test_session).count() == 1
    with pytest.raises(TypeError, match="path must be a string"):
        dc.read_mcap(b"logs/", session=test_session)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="At least one MCAP path"):
        dc.read_mcap([], session=test_session)
    with pytest.raises(ValueError, match="versions='all'"):
        dc.read_mcap(logs.as_uri(), versions="all", session=test_session)
    with pytest.raises(TypeError, match="duration must be a positive number"):
        dc.read_mcap(logs.as_uri(), duration=True, session=test_session)  # type: ignore[arg-type]

    # Timestamp at INT64_MAX cannot form an exclusive [start, end) slice.
    max_dir = tmp_dir / "max_ts"
    max_dir.mkdir()
    buf = io.BytesIO()
    w = McapWriter(buf, compression=CompressionType.NONE)
    w.start()
    ch = w.register_channel("/a", "raw", 0)
    w.add_message(ch, log_time=_MAX_INT64, data=b"x", publish_time=_MAX_INT64)
    w.finish()
    (max_dir / "max.mcap").write_bytes(buf.getvalue())
    with pytest.raises(ValueError, match="INT64_MAX"):
        dc.read_mcap(max_dir.as_uri(), duration=1, session=test_session).to_list("mcap")


def test_read_mcap_delta_param_changes_recompute_without_mixing(
    tmp_dir, test_session, mocker
):
    from tests.utils import reset_session_job_state

    logs = tmp_dir / "delta_params"
    logs.mkdir()
    (logs / "ep1.mcap").write_bytes(mcap_bytes())
    uri = logs.as_uri()

    # 1) Separate jobs: changing duration (10 -> 5), adding a file, switching
    #    topics ("/a" -> "/b"), and switching window <-> file mode never mix rows.
    reset_session_job_state()
    w1 = dc.read_mcap(
        uri, topics="/a", duration=10, session=test_session, delta=True, update=True
    ).save("mcap_delta_win")
    assert [(s.mcap.path, s.end - s.start, s.topics) for s in w1.to_values("mcap")] == [
        ("ep1.mcap", 10 * SEC, ["/a"])
    ]

    # Add ep2.mcap AND change duration=5: must recompute ep1 + ep2 cleanly (all 5s).
    (logs / "ep2.mcap").write_bytes(mcap_bytes())
    reset_session_job_state()
    w2 = dc.read_mcap(
        uri, topics="/a", duration=5, session=test_session, delta=True, update=True
    ).save("mcap_delta_win")
    assert [
        (s.mcap.path, s.start - T0, s.end - T0, s.topics)
        for s in w2.order_by("mcap.mcap.path", "mcap.start").to_values("mcap")
    ] == [
        ("ep1.mcap", 0, 5 * SEC, ["/a"]),
        ("ep1.mcap", 5 * SEC, 10 * SEC, ["/a"]),
        ("ep2.mcap", 0, 5 * SEC, ["/a"]),
        ("ep2.mcap", 5 * SEC, 10 * SEC, ["/a"]),
    ]

    # Same params + new ep3.mcap: incremental delta summarizes only ep3.mcap!
    (logs / "ep3.mcap").write_bytes(mcap_bytes())
    spy = mocker.spy(McapFile, "summary")
    reset_session_job_state()
    w3 = dc.read_mcap(
        uri, topics="/a", duration=5, session=test_session, delta=True, update=True
    ).save("mcap_delta_win")
    assert spy.call_count == 1
    assert w3.count() == 6

    # Change topics without storage changes: must recompute all 3 files.
    spy.reset_mock()
    reset_session_job_state()
    w4 = dc.read_mcap(
        uri, topics="/b", duration=5, session=test_session, delta=True, update=True
    ).save("mcap_delta_win")
    assert spy.call_count == 3
    assert w4.count() == 6
    assert all(s.topics == ["/b"] for s in w4.to_values("mcap"))

    # Switch window mode -> file mode -> window mode cleanly on same dataset name.
    reset_session_job_state()
    f1 = dc.read_mcap(
        uri, topics="/b", session=test_session, delta=True, update=True
    ).save("mcap_delta_win")
    assert set(f1.schema) == {"mcap", "summary"}
    assert f1.to_values("summary.messages") == [4, 4, 4]

    reset_session_job_state()
    w5 = dc.read_mcap(
        uri, topics="/a", duration=5, session=test_session, delta=True, update=True
    ).save("mcap_delta_win")
    assert set(w5.schema) == {"mcap"}
    assert w5.count() == 6

    # Within the same job (no reset_session_job_state): switching 5 -> 10 -> 5
    # must not return stale 10s version from _resolve_checkpoint!
    w_10 = dc.read_mcap(
        uri, topics="/a", duration=10, session=test_session, delta=True, update=True
    ).save("mcap_delta_same_job")
    assert w_10.count() == 3
    w_5 = dc.read_mcap(
        uri, topics="/a", duration=5, session=test_session, delta=True, update=True
    ).save("mcap_delta_same_job")
    assert w_5.count() == 6
    w_10_again = dc.read_mcap(
        uri, topics="/a", duration=10, session=test_session, delta=True, update=True
    ).save("mcap_delta_same_job")
    assert w_10_again.count() == 3
    assert all(s.end - s.start == 10 * SEC for s in w_10_again.to_values("mcap"))

    # 2) Changing missing and allow_full_scan with an unfinalized file recomputes.
    buf = io.BytesIO()
    w = McapWriter(buf, use_chunking=False)
    w.start()
    ch = w.register_channel("/a", "raw", 0)
    w.add_message(ch, log_time=T0, data=b"x", publish_time=T0)
    (logs / "crashed.mcap").write_bytes(buf.getvalue())

    reset_session_job_state()
    m_keep = dc.read_mcap(
        uri, missing="keep", session=test_session, delta=True, update=True
    ).save("mcap_delta_missing")
    assert dict(m_keep.to_list("mcap.path", "summary"))["crashed.mcap"] is None

    reset_session_job_state()
    m_scan = dc.read_mcap(
        uri,
        missing="keep",
        allow_full_scan=True,
        session=test_session,
        delta=True,
        update=True,
    ).save("mcap_delta_missing")
    assert dict(m_scan.to_list("mcap.path", "summary.messages"))["crashed.mcap"] == 1

    reset_session_job_state()
    m_skip = dc.read_mcap(
        uri, missing="skip", session=test_session, delta=True, update=True
    ).save("mcap_delta_missing")
    assert "crashed.mcap" not in m_skip.to_values("mcap.path")

    reset_session_job_state()
    with pytest.raises(FileError, match="no complete summary"):
        dc.read_mcap(
            uri, missing="raise", session=test_session, delta=True, update=True
        ).save("mcap_delta_missing")


@skip_if_not_sqlite
def test_read_mcap_delta_file_backed_output(tmp_dir, test_session, mocker):
    logs = tmp_dir / "logs"
    logs.mkdir()
    (logs / "one.mcap").write_bytes(mcap_bytes())

    def save(topic):
        return dc.read_mcap(
            logs.as_uri(), topics=topic, update=True, delta=True, session=test_session
        ).save("mcap_output", to=tmp_dir / "output")

    first = save("/a")
    assert first.to_values("summary.messages") == [10]
    summarize = mocker.spy(McapFile, "summary")
    assert save("/a").version == first.version
    summarize.assert_not_called()

    (logs / "two.mcap").write_bytes(mcap_bytes())
    second = save("/a")
    assert second.to_values("summary.messages") == [10, 10]
    assert second.version != first.version
    assert summarize.call_count == 1
    assert save("/a").version == second.version
    assert summarize.call_count == 1
    assert save("/b").to_values("summary.messages") == [4, 4]


def test_read_mcap_delta_canonical_topics_and_empty(tmp_dir, test_session, mocker):
    from tests.utils import reset_session_job_state

    logs = tmp_dir / "delta_topics"
    logs.mkdir()
    (logs / "ep1.mcap").write_bytes(mcap_bytes())
    uri = logs.as_uri()

    # Reordered/duplicated topics share params_hash and must NOT recompute under delta.
    reset_session_job_state()
    w_ab = dc.read_mcap(
        uri,
        topics=["/a", "/b"],
        duration=5,
        session=test_session,
        delta=True,
        update=True,
    ).save("mcap_delta_canon")
    assert all(s.topics == ["/a", "/b"] for s in w_ab.to_values("mcap"))

    spy = mocker.spy(McapFile, "summary")
    reset_session_job_state()
    w_ba = dc.read_mcap(
        uri,
        topics=["/b", "/a", "/a"],
        duration=5,
        session=test_session,
        delta=True,
        update=True,
    ).save("mcap_delta_canon")
    assert spy.call_count == 0
    assert w_ba.count() == 2
    assert all(s.topics == ["/a", "/b"] for s in w_ba.to_values("mcap"))

    # topics=None selects all topics; topics=[] selects 0 topics and recomputes.
    reset_session_job_state()
    w_all = dc.read_mcap(
        uri, topics=None, duration=5, session=test_session, delta=True, update=True
    ).save("mcap_delta_canon")
    assert w_all.count() == 2
    assert all(s.topics == [] for s in w_all.to_values("mcap"))

    spy.reset_mock()
    reset_session_job_state()
    w_empty = dc.read_mcap(
        uri, topics=[], duration=5, session=test_session, delta=True, update=True
    ).save("mcap_delta_canon")
    assert spy.call_count == 1
    assert w_empty.count() == 0

    # Equivalent empty sequences [] and () share params_hash (no recompute).
    spy.reset_mock()
    reset_session_job_state()
    w_empty_tuple = dc.read_mcap(
        uri, topics=(), duration=5, session=test_session, delta=True, update=True
    ).save("mcap_delta_canon")
    assert spy.call_count == 0
    assert w_empty_tuple.count() == 0

    # File mode: topics=[] yields 0 messages and 0 topics, while topics=None yields all.
    [(empty_sum,)] = dc.read_mcap(uri, topics=[], session=test_session).to_list(
        "summary"
    )
    assert empty_sum.messages == 0 and empty_sum.topics == []
    [(all_sum,)] = dc.read_mcap(uri, topics=None, session=test_session).to_list(
        "summary"
    )
    assert all_sum.messages == 14 and len(all_sum.topics) == 2


def test_read_mcap_delta_glob_and_single_file_changes(tmp_dir, test_session, mocker):
    from tests.utils import reset_session_job_state

    logs = tmp_dir / "delta_selection"
    logs.mkdir()
    sub = logs / "nested"
    sub.mkdir()
    (logs / "a1.mcap").write_bytes(mcap_bytes())
    (logs / "b1.mcap").write_bytes(mcap_bytes())
    (sub / "c1.mcap").write_bytes(mcap_bytes())
    uri = logs.as_uri()

    # 1) Glob change (a*.mcap -> b*.mcap) in separate jobs must recompute cleanly.
    reset_session_job_state()
    g1 = dc.read_mcap(
        f"{uri}/a*.mcap", session=test_session, delta=True, update=True
    ).save("mcap_delta_glob")
    assert g1.order_by("mcap.path").to_values("mcap.path") == ["a1.mcap"]

    reset_session_job_state()
    g2 = dc.read_mcap(
        f"{uri}/b*.mcap", session=test_session, delta=True, update=True
    ).save("mcap_delta_glob")
    assert g2.order_by("mcap.path").to_values("mcap.path") == ["b1.mcap"]

    # Adding b2.mcap under the same glob b*.mcap stays incremental.
    (logs / "b2.mcap").write_bytes(mcap_bytes())
    spy = mocker.spy(McapFile, "summary")
    reset_session_job_state()
    g3 = dc.read_mcap(
        f"{uri}/b*.mcap", session=test_session, delta=True, update=True
    ).save("mcap_delta_glob")
    assert spy.call_count == 1
    assert g3.order_by("mcap.path").to_values("mcap.path") == ["b1.mcap", "b2.mcap"]

    # Same-job glob switch a*.mcap -> b*.mcap -> a*.mcap must not return stale b*.
    reset_session_job_state()
    sj1 = dc.read_mcap(
        f"{uri}/a*.mcap", session=test_session, delta=True, update=True
    ).save("mcap_delta_glob_same_job")
    assert sj1.order_by("mcap.path").to_values("mcap.path") == ["a1.mcap"]
    sj2 = dc.read_mcap(
        f"{uri}/b*.mcap", session=test_session, delta=True, update=True
    ).save("mcap_delta_glob_same_job")
    assert sj2.order_by("mcap.path").to_values("mcap.path") == ["b1.mcap", "b2.mcap"]
    sj3 = dc.read_mcap(
        f"{uri}/a*.mcap", session=test_session, delta=True, update=True
    ).save("mcap_delta_glob_same_job")
    assert sj3.order_by("mcap.path").to_values("mcap.path") == ["a1.mcap"]

    # Changing recursive=True -> recursive=False must recompute cleanly.
    reset_session_job_state()
    rec_all = dc.read_mcap(
        uri, recursive=True, session=test_session, delta=True, update=True
    ).save("mcap_delta_rec")
    assert rec_all.order_by("mcap.path").to_values("mcap.path") == [
        "a1.mcap",
        "b1.mcap",
        "b2.mcap",
        "nested/c1.mcap",
    ]
    reset_session_job_state()
    rec_top = dc.read_mcap(
        uri, recursive=False, session=test_session, delta=True, update=True
    ).save("mcap_delta_rec")
    assert rec_top.order_by("mcap.path").to_values("mcap.path") == [
        "a1.mcap",
        "b1.mcap",
        "b2.mcap",
    ]

    # 2) Single-file read_mcap(delta=True): switching options, files, or dir<->file
    #    within the same job must never return stale versions.
    ep1 = (logs / "a1.mcap").as_uri()
    ep2 = (logs / "b1.mcap").as_uri()
    reset_session_job_state()
    sf1 = dc.read_mcap(
        ep1, topics="/a", duration=10, session=test_session, delta=True
    ).save("mcap_delta_single")
    assert sf1.count() == 1
    sf2 = dc.read_mcap(
        ep1, topics="/a", duration=5, session=test_session, delta=True
    ).save("mcap_delta_single")
    assert sf2.count() == 2
    sf3 = dc.read_mcap(
        ep1, topics="/a", duration=10, session=test_session, delta=True
    ).save("mcap_delta_single")
    assert sf3.count() == 1
    assert all(s.end - s.start == 10 * SEC for s in sf3.to_values("mcap"))

    # Switching single file ep1 -> ep2 -> ep1 and ep1 -> dir -> ep1 in same job.
    reset_session_job_state()
    f_ep1 = dc.read_mcap(ep1, session=test_session, delta=True).save(
        "mcap_delta_single_file"
    )
    assert f_ep1.to_values("mcap.path") == ["a1.mcap"]
    f_ep2 = dc.read_mcap(ep2, session=test_session, delta=True).save(
        "mcap_delta_single_file"
    )
    assert f_ep2.to_values("mcap.path") == ["b1.mcap"]
    f_ep1_again = dc.read_mcap(ep1, session=test_session, delta=True).save(
        "mcap_delta_single_file"
    )
    assert f_ep1_again.to_values("mcap.path") == ["a1.mcap"]

    f_dir = dc.read_mcap(uri, session=test_session, delta=True, update=True).save(
        "mcap_delta_single_file"
    )
    assert f_dir.count() == 4
    f_ep1_after_dir = dc.read_mcap(ep1, session=test_session, delta=True).save(
        "mcap_delta_single_file"
    )
    assert f_ep1_after_dir.to_values("mcap.path") == ["a1.mcap"]


def test_read_mcap_delta_single_file_aba_and_union_same_job(tmp_dir, test_session):
    from tests.utils import reset_session_job_state

    logs = tmp_dir / "delta_single_aba"
    logs.mkdir()
    ep1 = (logs / "a1.mcap").as_uri()
    ep2 = (logs / "b1.mcap").as_uri()
    (logs / "a1.mcap").write_bytes(mcap_bytes())
    (logs / "b1.mcap").write_bytes(mcap_bytes())

    # 1) Same single-file URI with contents A -> B -> A in one job must return
    #    14 -> 9 -> 14 messages (not stale B on the third save).
    def _small_mcap_bytes() -> bytes:
        buf = io.BytesIO()
        w = McapWriter(buf, chunk_size=64)
        w.start()
        schema = w.register_schema("A", "jsonschema", b"{}")
        a = w.register_channel("/a", "json", schema)
        b = w.register_channel("/b", "raw", 0)
        msgs = [(t, a, b"a%d" % i) for i, t in enumerate(A_TIMES[:5])]
        msgs += [(t, b, b"b%d" % i) for i, t in enumerate(B_TIMES)]
        for t, ch, data in sorted(msgs):
            w.add_message(ch, log_time=t, data=data, publish_time=t + 1)
        w.finish()
        return buf.getvalue()

    mut_path = logs / "mutable.mcap"
    payload_a = mcap_bytes()
    payload_b = _small_mcap_bytes()
    mut_path.write_bytes(payload_a)
    stat_a = mut_path.stat()
    mut_uri = mut_path.as_uri()

    reset_session_job_state()
    c1 = dc.read_mcap(mut_uri, session=test_session, delta=True).save(
        "mcap_delta_single_aba"
    )
    assert c1.to_values("summary.messages") == [14]

    mut_path.write_bytes(payload_b)
    c2 = dc.read_mcap(mut_uri, session=test_session, delta=True).save(
        "mcap_delta_single_aba"
    )
    assert c2.to_values("summary.messages") == [9]

    mut_path.write_bytes(payload_a)
    os.utime(mut_path, ns=(stat_a.st_atime_ns, stat_a.st_mtime_ns))
    c3 = dc.read_mcap(mut_uri, session=test_session, delta=True).save(
        "mcap_delta_single_aba"
    )
    assert c3.to_values("summary.messages") == [14]

    # 2) Union of two single-file read_mcap(..., delta=True) readers switching
    #    topics /a -> /b -> /a in one job must return /a rows on the third save.
    reset_session_job_state()
    u1 = (
        dc.read_mcap(ep1, topics="/a", session=test_session, delta=True)
        .union(dc.read_mcap(ep2, topics="/a", session=test_session, delta=True))
        .save("mcap_delta_single_union")
    )
    assert u1.order_by("mcap.path").to_values("summary.messages") == [10, 10]

    u2 = (
        dc.read_mcap(ep1, topics="/b", session=test_session, delta=True)
        .union(dc.read_mcap(ep2, topics="/b", session=test_session, delta=True))
        .save("mcap_delta_single_union")
    )
    assert u2.order_by("mcap.path").to_values("summary.messages") == [4, 4]

    u3 = (
        dc.read_mcap(ep1, topics="/a", session=test_session, delta=True)
        .union(dc.read_mcap(ep2, topics="/a", session=test_session, delta=True))
        .save("mcap_delta_single_union")
    )
    assert u3.order_by("mcap.path").to_values("summary.messages") == [10, 10]
