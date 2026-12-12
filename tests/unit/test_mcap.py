import io
import struct
from collections.abc import Sequence

import pytest
from mcap.data_stream import RecordBuilder
from mcap.opcode import Opcode
from mcap.records import (
    Channel,
    Chunk,
    DataEnd,
    Footer,
    Header,
    Message,
    Metadata,
    MetadataIndex,
    Schema,
    Statistics,
)
from mcap.writer import CompressionType, IndexType
from mcap.writer import Writer as McapWriter

import datachain as dc
from datachain.lib.file import PARTIAL_READ_BLOCK_SIZE, File, FileError
from datachain.lib.mcap import McapFile, McapMetadata, McapSlice

MCAP_MAGIC = b"\x89MCAP0\r\n"
T0 = 1_700_000_000_000_000_000
SEC = 1_000_000_000
A_TIMES = [T0 + i * SEC for i in range(6)]
B_TIMES = [T0 + i * 2 * SEC for i in range(3)]
NO_SUMMARY_OPTS: dict = {
    "index_types": IndexType.NONE,
    "repeat_channels": False,
    "repeat_schemas": False,
    "use_statistics": False,
    "use_summary_offsets": False,
}


def build_mcap(
    *,
    a_times: Sequence[int] | None = None,
    b_times: Sequence[int] | None = None,
    finish: bool = True,
    metadata: Sequence[tuple[str, dict[str, str]]] = (),
    payload_size: int = 16,
    add_empty_channel: bool = False,
    **writer_options,
) -> bytes:
    a_ts = A_TIMES if a_times is None else list(a_times)
    b_ts = B_TIMES if b_times is None else list(b_times)
    buf = io.BytesIO()
    w = McapWriter(
        buf, chunk_size=writer_options.pop("chunk_size", 64), **writer_options
    )
    w.start()
    for name, data in metadata:
        w.add_metadata(name, data)
    schema = w.register_schema("A", "jsonschema", b"{}")
    a = w.register_channel("/a", "json", schema)
    b = w.register_channel("/b", "raw", 0)
    if add_empty_channel:
        w.register_channel("/empty", "raw", 0)
    msgs = [(t, a, (b"a%d" % i).ljust(payload_size, b".")) for i, t in enumerate(a_ts)]
    msgs += [(t, b, (b"b%d" % i).ljust(payload_size, b".")) for i, t in enumerate(b_ts)]
    for t, ch, payload in sorted(msgs):
        w.add_message(ch, log_time=t, data=payload, publish_time=t + 1)
    if finish:
        w.finish()
    return buf.getvalue()


def make_mcap_file(tmp_dir, test_session, name: str, raw: bytes) -> McapFile:
    p = tmp_dir / name
    p.write_bytes(raw)
    (file,) = dc.read_storage(p.as_uri(), session=test_session).to_values("file")
    assert isinstance(file, File)
    mcap = McapFile(**file.model_dump())
    mcap._set_stream(file._catalog, caching_enabled=file._caching_enabled)
    return mcap


def _pack(record) -> bytes:
    rb = RecordBuilder()
    record.write(rb)
    return bytes(rb.end())


def _pack_raw(opcode: int, body: bytes) -> bytes:
    return struct.pack("<BQ", opcode, len(body)) + body


def _hdr() -> bytes:
    return _pack(Header(profile="", library="test"))


def _ch(cid: int = 1, topic: str = "/a", schema_id: int = 0, enc: str = "raw") -> bytes:
    rec = Channel(
        id=cid, schema_id=schema_id, topic=topic, message_encoding=enc, metadata={}
    )
    return _pack(rec)


def _msg(cid: int = 1, t: int = T0, data: bytes = b"ok", seq: int = 0) -> bytes:
    return _pack(
        Message(channel_id=cid, sequence=seq, log_time=t, publish_time=t, data=data)
    )


def _stats(**kw) -> bytes:
    fields = dict.fromkeys(
        [
            "message_count",
            "schema_count",
            "channel_count",
            "attachment_count",
            "metadata_count",
            "chunk_count",
            "message_start_time",
            "message_end_time",
        ],
        0,
    )
    return _pack(Statistics(**{**fields, "channel_message_counts": {}, **kw}))


def _with_footer(data_section: bytes, summary_body: bytes) -> bytes:
    footer = _pack(
        Footer(summary_start=len(data_section), summary_offset_start=0, summary_crc=0)
    )
    return data_section + summary_body + footer + MCAP_MAGIC


def _track_bytes_read(mocker, test_session, mcap: McapFile):
    client = test_session.catalog.get_client(mcap.source)
    orig_open = client.open_object
    totals: list[int] = []

    def counting_open(*args, **kwargs):
        f = orig_open(*args, **kwargs)
        idx = len(totals)
        totals.append(0)
        orig_read = f.read

        def read(n=-1):
            data = orig_read(n)
            totals[idx] += len(data)
            return data

        f.read = read
        return f

    spy = mocker.patch.object(client, "open_object", side_effect=counting_open)
    return spy, totals


def test_l1_summary_and_native_metadata_zero_chunk_reads(tmp_dir, test_session, mocker):
    meta_records = [
        ("episode", {"seq": "0", "task": "pick"}),
        ("episode", {"seq": "1", "task": "place"}),
        ("robot", {"model": "so101"}),
    ]
    raw = build_mcap(
        metadata=meta_records,
        payload_size=32 * 1024,
        chunk_size=64 * 1024,
        compression=CompressionType.NONE,
    )
    assert len(raw) > 100_000
    mcap = make_mcap_file(tmp_dir, test_session, "with_meta.mcap", raw)
    spy, totals = _track_bytes_read(mocker, test_session, mcap)

    s = mcap.summary()
    assert (s.messages, s.start, s.end, s.duration) == (9, T0, T0 + 5 * SEC, 5.0)
    expected = [McapMetadata(name=n, metadata=d) for n, d in meta_records]
    assert mcap.metadata() == expected
    assert mcap.metadata("episode") == expected[:2]
    assert mcap.metadata("robot") == expected[2:]
    assert mcap.metadata("missing") == []
    assert all(
        c.kwargs.get("block_size") == PARTIAL_READ_BLOCK_SIZE
        for c in spy.call_args_list
    )
    assert all(n < len(raw) // 2 for n in totals)


@pytest.mark.parametrize(
    "case,raw",
    [
        ("no_summary", build_mcap(**NO_SUMMARY_OPTS)),
        ("no_statistics", build_mcap(use_statistics=False)),
        ("no_channels", build_mcap(repeat_channels=False)),
        ("unfinalized", build_mcap(finish=False)),
        ("truncated", build_mcap(finish=False)[:-12]),
        ("empty", b""),
        ("garbage", b"not an mcap file" * 10),
    ],
)
def test_l2_missing_or_corrupt_summary_fallback(tmp_dir, test_session, case, raw):
    mcap = make_mcap_file(tmp_dir, test_session, f"{case}.mcap", raw)
    with pytest.raises(FileError, match="no complete summary"):
        mcap.summary()
    assert mcap.summary(allow_missing=True) is None and mcap.metadata() == []
    if case in ("empty", "garbage"):
        with pytest.raises(FileError, match="no complete summary"):
            mcap.summary(allow_full_scan=True)
        assert mcap.summary(allow_missing=True, allow_full_scan=True) is None


def test_l2_no_summary_does_not_read_message_payload(tmp_dir, test_session, mocker):
    raw = build_mcap(
        **NO_SUMMARY_OPTS,
        metadata=[("episode", {"seq": "0"})],
        payload_size=32 * 1024,
        chunk_size=64 * 1024,
        compression=CompressionType.NONE,
    )
    assert len(raw) > 100_000
    mcap = make_mcap_file(tmp_dir, test_session, "large_nosum.mcap", raw)
    _, totals = _track_bytes_read(mocker, test_session, mcap)

    assert mcap.summary(allow_missing=True) is None
    assert mcap.metadata() == []
    assert all(n < len(raw) // 2 for n in totals)


@pytest.mark.parametrize(
    "writer_options",
    [
        NO_SUMMARY_OPTS,
        {"use_statistics": False},
        {"use_chunking": False, "use_statistics": False},
    ],
)
def test_l3_full_scan_matches_l1_summary(tmp_dir, test_session, writer_options):
    ref = make_mcap_file(
        tmp_dir, test_session, "ref.mcap", build_mcap(add_empty_channel=True)
    )
    nosum = make_mcap_file(
        tmp_dir,
        test_session,
        "nosum.mcap",
        build_mcap(add_empty_channel=True, **writer_options),
    )
    assert nosum.summary(allow_full_scan=True) == ref.summary()
    assert nosum.summary("/b", allow_full_scan=True) == ref.summary("/b")
    assert nosum.summary([], allow_full_scan=True) == ref.summary([])


def test_l3_full_scan_unfinalized_and_truncated(tmp_dir, test_session):
    unfinalized = build_mcap(finish=False, chunk_size=64)
    for name, raw in [
        ("unfinalized.mcap", unfinalized),
        ("trunc.mcap", unfinalized[:-10]),
    ]:
        s = make_mcap_file(tmp_dir, test_session, name, raw).summary(
            allow_full_scan=True
        )
        assert (
            s.messages > 0 and s.start == T0 and s.duration == (s.end - s.start) / 1e9
        )
        assert {t.topic for t in s.topics} == {"/a", "/b"}


def test_l3_metadata_full_scan_for_unfinalized_and_unindexed(tmp_dir, test_session):
    meta_records = [("episode", {"seq": "0"}), ("robot", {"model": "so101"})]
    expected = [McapMetadata(name=n, metadata=d) for n, d in meta_records]
    for name, raw in [
        ("unfin.mcap", build_mcap(finish=False, metadata=meta_records)),
        ("unidx.mcap", build_mcap(index_types=IndexType.CHUNK, metadata=meta_records)),
    ]:
        mcap = make_mcap_file(tmp_dir, test_session, name, raw)
        assert mcap.metadata() == []
        assert mcap.metadata(allow_full_scan=True) == expected
        assert mcap.metadata("episode", allow_full_scan=True) == expected[:1]


def test_mcap_summary_and_metadata_zero_payload_readahead(
    tmp_dir, test_session, mocker
):
    from fsspec.spec import AbstractBufferedFile, AbstractFileSystem

    from datachain.lib.mcap import _read_footer_summary

    raw = build_mcap(
        metadata=[
            (
                "eval_episode_v1",
                {
                    "episode_seq": "0",
                    "start_log_time_ns": str(T0),
                    "end_log_time_ns": str(T0 + 6 * SEC),
                    "task": "pick",
                },
            )
        ],
        payload_size=4096,
        chunk_size=16384,
        a_times=[T0 + i * SEC for i in range(40)],
        b_times=[T0 + i * SEC for i in range(40)],
        compression=CompressionType.NONE,
    )
    parsed = _read_footer_summary(io.BytesIO(raw))
    assert parsed is not None and parsed.chunk_indexes and parsed.metadata_indexes
    payload_lo = min(c.chunk_start_offset for c in parsed.chunk_indexes)
    payload_hi = max(
        c.chunk_start_offset + c.chunk_length for c in parsed.chunk_indexes
    )
    assert parsed.metadata_indexes[0].offset < payload_lo

    fetched: list[tuple[int, int]] = []

    class _RangeFile(AbstractBufferedFile):
        def _fetch_range(self, start: int, end: int) -> bytes:
            fetched.append((start, end))
            return raw[start:end]

    class _RangeFS(AbstractFileSystem):
        def _open(self, path, mode="rb", block_size=None, **kwargs):
            return _RangeFile(
                self,
                path,
                mode=mode,
                block_size=block_size or 1024 * 1024,
                size=len(raw),
                **kwargs,
            )

    client = test_session.catalog.get_client(tmp_dir.as_uri())
    mocker.patch.object(client, "check_unchanged")
    mocker.patch.object(client, "_fs", _RangeFS())
    mocker.patch.object(test_session.catalog, "get_client", return_value=client)

    mcap = McapFile(source=client.uri, path="buffered.mcap", size=len(raw))
    mcap._set_stream(test_session.catalog, caching_enabled=False)

    summary, records, meta_error = mcap._read_summary_and_metadata()
    assert summary is not None and summary.messages == 80
    assert meta_error is None
    assert len(records) == 1 and records[0].metadata["task"] == "pick"
    assert fetched
    assert all(end <= payload_lo or start >= payload_hi for start, end in fetched)


def test_mcap_metadata_survives_dataset_save(tmp_dir, test_session):
    (tmp_dir / "ep.mcap").write_bytes(build_mcap(metadata=[("episode", {"task": "p"})]))
    dc.read_mcap(tmp_dir.as_uri(), session=test_session).map(
        raw_meta=lambda mcap: mcap.mcap.metadata("episode")[0],
        output=McapMetadata,
    ).save("mcap_meta_ds")

    (loaded,) = dc.read_dataset("mcap_meta_ds", session=test_session).to_values(
        "raw_meta"
    )
    assert loaded == McapMetadata(name="episode", metadata={"task": "p"})


def test_empty_channel_message_counts_falls_back_to_l3(tmp_dir, test_session):
    schema = _pack(Schema(id=1, name="A", encoding="jsonschema", data=b"{}"))
    ch = _ch(1, "/a", schema_id=1, enc="json")
    data = (
        MCAP_MAGIC
        + _hdr()
        + schema
        + ch
        + _msg(1, T0, b"x")
        + _pack(DataEnd(data_section_crc=0))
    )
    stats = _stats(
        message_count=1,
        channel_count=1,
        schema_count=1,
        message_start_time=T0,
        message_end_time=T0,
    )
    raw = _with_footer(data, schema + ch + stats)
    mcap = make_mcap_file(tmp_dir, test_session, "empty_counts.mcap", raw)
    with pytest.raises(FileError, match="no complete summary"):
        mcap.summary()
    assert mcap.summary(allow_missing=True) is None
    scanned = mcap.summary(allow_full_scan=True)
    assert [(t.topic, t.messages) for t in scanned.topics] == [("/a", 1)]


@pytest.mark.parametrize(
    "case,options",
    [
        ("unfinalized", {"finish": False}),
        ("no_repeat_channels", {"repeat_channels": False}),
    ],
)
def test_fallback_slices_readable_after_save(tmp_dir, test_session, case, options):
    p = tmp_dir / f"{case}.mcap"
    p.write_bytes(build_mcap(**options))
    ds_name = f"mcap_fallback_slices_{case}"
    dc.read_mcap(
        p.as_uri(), duration=3, session=test_session, allow_full_scan=True
    ).save(ds_name)

    slices = (
        dc.read_dataset(ds_name, session=test_session)
        .order_by("mcap.start")
        .to_values("mcap")
    )
    assert len(slices) == 2 and all(s.allow_full_scan is True for s in slices)
    msgs = [m for s in slices for m in s.messages()]
    assert msgs and [m.log_time for m in msgs] == sorted(m.log_time for m in msgs)
    b_msgs = [m for s in slices for m in s.messages("/b")]
    assert b_msgs and all(m.topic == "/b" for m in b_msgs)


def test_non_seekable_stream_skips_l1_l2_and_supports_l3(tmp_dir, test_session, mocker):
    raw = build_mcap(
        metadata=[("episode", {"seq": "0"})],
        payload_size=4096,
        compression=CompressionType.NONE,
    )
    mcap = make_mcap_file(tmp_dir, test_session, "nonseek.mcap", raw)
    reads: list[int] = []

    class _NonSeekable(io.BytesIO):
        def seekable(self) -> bool:
            return False

        def read(self, size: int | None = -1) -> bytes:
            out = super().read(size)
            reads[-1] += len(out)
            return out

    mocker.patch.object(
        mcap,
        "_open_read",
        side_effect=lambda *a, **kw: reads.append(0) or _NonSeekable(raw),
    )
    with pytest.raises(FileError, match="no complete summary"):
        mcap.summary()
    assert mcap.summary(allow_missing=True) is None and mcap.metadata() == []
    assert all(n == 0 for n in reads)
    assert mcap.summary(allow_full_scan=True).messages == 9
    assert mcap.metadata(allow_full_scan=True) == [
        McapMetadata(name="episode", metadata={"seq": "0"})
    ]


def test_transport_value_error_propagates(tmp_dir, test_session, mocker):
    raw = build_mcap()
    mcap = make_mcap_file(tmp_dir, test_session, "transport_err.mcap", raw)

    class _FailingRead(io.BytesIO):
        def read(self, size: int | None = -1) -> bytes:
            raise ValueError("HTTP server does not support Range requests")

    mocker.patch.object(
        mcap, "_open_read", side_effect=lambda *a, **kw: _FailingRead(raw)
    )
    with pytest.raises(ValueError, match="Range requests"):
        mcap.summary(allow_missing=True)
    with pytest.raises(ValueError, match="Range requests"):
        mcap.summary(allow_full_scan=True)


def test_l3_data_section_invariants(tmp_dir, test_session):
    base = MCAP_MAGIC + _hdr() + _ch(1, "/a") + _msg()
    bad_utf8_ch = _pack_raw(
        Opcode.CHANNEL, struct.pack("<HHI", 2, 0, 2) + b"\xff\xfe" + b"\x00" * 8
    )
    bad_zstd = _pack(
        Chunk(
            message_start_time=T0,
            message_end_time=T0,
            uncompressed_size=16,
            uncompressed_crc=0,
            compression="zstd",
            data=b"bad",
        )
    )
    data_end = (
        MCAP_MAGIC
        + _hdr()
        + _ch(1, "/real")
        + _msg()
        + _pack(DataEnd(data_section_crc=0))
    )
    no_hdr = (
        MCAP_MAGIC
        + _pack(Metadata(name="episode", metadata={"seq": "0"}))
        + _ch(1, "/a")
        + _msg(data=b"x")
    )
    cases = [
        ("bad_utf8_ch", base + bad_utf8_ch, [("/a", 1)]),
        ("bad_zstd", base + bad_zstd, [("/a", 1)]),
        ("unknown_ch", base + _msg(cid=99, t=T0 + 10_000 * SEC, seq=1), [("/a", 1)]),
        ("data_end", data_end + _ch(1, "/hijacked"), [("/real", 1)]),
        ("oversized", base + struct.pack("<BQ", 0x7F, 2**63 - 1), [("/a", 1)]),
        ("no_hdr", no_hdr, None),
    ]
    for case, raw, expected_topics in cases:
        mcap = make_mcap_file(tmp_dir, test_session, f"{case}.mcap", raw)
        summary = mcap.summary(allow_missing=True, allow_full_scan=True)
        if expected_topics is None:
            assert summary is None and mcap.metadata(allow_full_scan=True) == []
        else:
            assert summary is not None and (summary.start, summary.end) == (T0, T0)
            assert [(t.topic, t.messages) for t in summary.topics] == expected_topics
            if case == "oversized":
                assert [m.data for m in mcap.messages(allow_full_scan=True)] == [b"ok"]


def test_l3_metadata_preserves_prefix_before_bad_utf8(tmp_dir, test_session):
    bad_meta = _pack_raw(
        Opcode.METADATA, struct.pack("<I", 2) + b"\xff\xfe" + struct.pack("<I", 0)
    )
    raw = (
        MCAP_MAGIC
        + _hdr()
        + _pack(Metadata(name="episode", metadata={"seq": "0"}))
        + bad_meta
    )
    mcap = make_mcap_file(tmp_dir, test_session, "bad_meta_utf8.mcap", raw)
    assert mcap.metadata(allow_full_scan=True) == [
        McapMetadata(name="episode", metadata={"seq": "0"})
    ]


@pytest.mark.parametrize("mode", ["wrong_name", "duplicate_offset", "partial_no_stats"])
def test_corrupt_or_incomplete_metadata_index_falls_back(tmp_dir, test_session, mode):
    hdr = _hdr()
    m1 = _pack(Metadata(name="episode", metadata={"seq": "0"}))
    m2 = _pack(Metadata(name="robot", metadata={"model": "so101"}))
    m1_off = len(MCAP_MAGIC) + len(hdr)
    m2_off = m1_off + len(m1)
    data = MCAP_MAGIC + hdr + m1 + m2 + _pack(DataEnd(data_section_crc=0))
    idx1 = _pack(MetadataIndex(offset=m1_off, length=len(m1), name="episode"))
    if mode == "wrong_name":
        idx_bad1 = _pack(MetadataIndex(offset=m2_off, length=len(m2), name="episode"))
        idx_bad2 = _pack(MetadataIndex(offset=m1_off, length=len(m1), name="robot"))
        summary = _stats(metadata_count=2) + idx_bad1 + idx_bad2
    else:
        summary = (
            (_stats(metadata_count=2) + idx1 + idx1)
            if mode == "duplicate_offset"
            else idx1
        )
    mcap = make_mcap_file(
        tmp_dir, test_session, f"{mode}.mcap", _with_footer(data, summary)
    )
    if mode != "partial_no_stats":
        assert mcap.metadata("episode") == []
    assert mcap.metadata(allow_full_scan=True) == [
        McapMetadata(name="episode", metadata={"seq": "0"}),
        McapMetadata(name="robot", metadata={"model": "so101"}),
    ]


def test_deterministic_topic_order_l1_vs_l3(tmp_dir, test_session):
    ch1, ch2 = _ch(1, "/first"), _ch(2, "/second")
    data = (
        MCAP_MAGIC
        + _hdr()
        + ch1
        + ch2
        + _msg(1, T0, b"1")
        + _msg(2, T0 + SEC, b"2")
        + _pack(DataEnd(data_section_crc=0))
    )
    stats = _stats(
        message_count=2,
        channel_count=2,
        message_start_time=T0,
        message_end_time=T0 + SEC,
        channel_message_counts={1: 1, 2: 1},
    )
    mcap_l1 = make_mcap_file(
        tmp_dir, test_session, "order_l1.mcap", _with_footer(data, ch2 + ch1 + stats)
    )
    mcap_l3 = make_mcap_file(tmp_dir, test_session, "order_l3.mcap", data)
    assert mcap_l1.summary() == mcap_l3.summary(allow_full_scan=True)
    assert [t.topic for t in mcap_l1.summary().topics] == ["/first", "/second"]


def test_http_without_ranges_real_server_metadata_and_messages_fallback(
    http_server_without_ranges, tmp_path, test_session
):
    # > 5 MiB file ensures HTTPFile hits ValueError inside _try_get_summary when
    # reading the footer at end - 37 > blocksize (5 MiB).
    raw_big = build_mcap(
        metadata=[("episode", {"seq": "0"})],
        payload_size=1024 * 1024,
        chunk_size=2 * 1024 * 1024,
        compression=CompressionType.NONE,
    )
    assert len(raw_big) > 5 * 1024 * 1024
    (tmp_path / "big.mcap").write_bytes(raw_big)

    mcap_big = McapFile(source=http_server_without_ranges, path="big.mcap")
    mcap_big._set_stream(test_session.catalog, caching_enabled=False)
    assert mcap_big.metadata() == []

    mcap_big._set_stream(test_session.catalog, caching_enabled=True)
    assert mcap_big.metadata(allow_full_scan=True) == [
        McapMetadata(name="episode", metadata={"seq": "0"})
    ]
    big_msgs = list(mcap_big.messages("/b", allow_full_scan=True))
    assert len(big_msgs) == 3 and all(m.topic == "/b" for m in big_msgs)


def test_full_scan_caches_across_summary_and_slices(
    http_server_without_ranges, tmp_path, test_session, mocker
):
    from datachain.cache import Cache

    (tmp_path / "nosum.mcap").write_bytes(
        build_mcap(**NO_SUMMARY_OPTS, payload_size=256, chunk_size=64)
    )
    download_spy = mocker.spy(Cache, "download")
    slices = (
        dc.read_mcap(
            f"{http_server_without_ranges}/nosum.mcap",
            duration=2,
            session=test_session,
            settings={"cache": True},
            allow_full_scan=True,
        )
        .order_by("mcap.start")
        .to_values("mcap")
    )
    assert len(slices) == 3 and download_spy.call_count == 1
    for s in slices:
        s.mcap._set_stream(test_session.catalog, caching_enabled=True)
    assert (
        sum(len(list(s.messages())) for s in slices) == 9
        and download_spy.call_count == 1
    )


def test_scan_messages_lazy_decode_and_bounded_streaming(
    tmp_dir, test_session, monkeypatch
):
    import datachain.lib.mcap as mcap_mod

    decoded_calls: list[bytes] = []

    class _SpyDecoder:
        def decoder_for(self, message_encoding, schema):
            return lambda data: decoded_calls.append(data) or data.upper()

    raw_ordered = build_mcap(**NO_SUMMARY_OPTS, payload_size=32)
    mcap_ordered = make_mcap_file(tmp_dir, test_session, "ordered.mcap", raw_ordered)
    it = mcap_ordered.messages(decoder_factories=[_SpyDecoder()], allow_full_scan=True)
    first = next(it)
    assert len(decoded_calls) == 1 and first.decoded == first.data.upper()
    assert len(list(it)) == 8 and len(decoded_calls) == 9

    decoded_calls.clear()
    monkeypatch.setattr(mcap_mod, "_MAX_SCAN_BUFFER_BYTES", 64)
    it2 = mcap_ordered.messages(decoder_factories=[_SpyDecoder()], allow_full_scan=True)
    first2 = next(it2)
    assert len(decoded_calls) == 1
    all2 = [first2, *it2]
    assert [m.log_time for m in all2] == sorted(m.log_time for m in all2)
    assert len(all2) == 9 and len(decoded_calls) == 9

    times = [T0 + i * SEC for i in (1, 2, 3, 4, 0)]
    msgs_raw = b"".join(_msg(1, t, b"x" * 32, seq=i) for i, t in enumerate(times))
    ooo = make_mcap_file(
        tmp_dir, test_session, "ooo.mcap", MCAP_MAGIC + _hdr() + _ch() + msgs_raw
    )
    assert [m.log_time for m in ooo.messages(allow_full_scan=True)] == sorted(times)


def test_mcap_slice_v2_reads_saved_v1_schema_without_allow_full_scan(
    tmp_dir, test_session
):
    from pydantic import Field, create_model

    from datachain.lib.data_model import DataModel
    from datachain.lib.model_store import ModelStore
    from datachain.lib.signal_schema import SignalSchema

    assert ModelStore.get_name(McapSlice) == "McapSlice@v2"
    legacy_slice = create_model(
        "McapSlice",
        __base__=DataModel,
        __module__="datachain.lib.mcap",
        mcap=(McapFile, ...),
        start=(int, ...),
        end=(int, ...),
        topics=(list[str], Field(default_factory=list)),
    )

    def _drop_v1():
        ModelStore.store.get("McapSlice", {}).pop(1, None)
        ModelStore.store.pop("McapSlice_v1", None)

    try:
        saved_schema = SignalSchema({"clip": legacy_slice}).serialize()
        assert saved_schema["clip"] == "McapSlice@v1"
        v1_fields = saved_schema["_custom_types"]["McapSlice@v1"]["fields"]
        assert "allow_full_scan" not in v1_fields

        mcap = make_mcap_file(tmp_dir, test_session, "v1.mcap", build_mcap())
        clip = legacy_slice(mcap=mcap, start=T0, end=T0 + SEC, topics=["/a"])
        dc.read_values(clip=[clip], session=test_session).save("legacy_mcap_slice")

        _drop_v1()
        ModelStore.register(McapSlice)
        assert ModelStore.get("McapSlice", 1, module="datachain.lib.mcap") is None
        restored = SignalSchema.deserialize(saved_schema).values["clip"]
        assert list(restored.model_fields) == ["mcap", "start", "end", "topics"]

        _drop_v1()
        (loaded,) = dc.read_dataset(
            "legacy_mcap_slice", session=test_session
        ).to_values("clip")
        assert type(loaded.mcap) is McapFile
        assert (loaded.start, loaded.end, loaded.topics) == (T0, T0 + SEC, ["/a"])
    finally:
        _drop_v1()
        ModelStore.register(McapSlice)
