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
    finish: bool = True,
    metadata: Sequence[tuple[str, dict[str, str]]] = (),
    payload_size: int = 16,
    add_empty_channel: bool = False,
    **writer_options,
) -> bytes:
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
    msgs = [
        (t, a, (b"a%d" % i).ljust(payload_size, b".")) for i, t in enumerate(A_TIMES)
    ]
    msgs += [
        (t, b, (b"b%d" % i).ljust(payload_size, b".")) for i, t in enumerate(B_TIMES)
    ]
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


def test_summary_and_metadata_avoid_reading_chunks(tmp_dir, test_session, mocker):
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
def test_missing_or_corrupt_summary_behavior(tmp_dir, test_session, case, raw):
    mcap = make_mcap_file(tmp_dir, test_session, f"{case}.mcap", raw)
    with pytest.raises(FileError, match="no complete summary"):
        mcap.summary()
    assert mcap.summary(allow_missing=True) is None and mcap.metadata() == []
    if case in ("empty", "garbage"):
        with pytest.raises(FileError, match="no complete summary"):
            mcap.summary(allow_full_scan=True)
        assert mcap.summary(allow_missing=True, allow_full_scan=True) is None


def test_missing_summary_does_not_read_message_payload(tmp_dir, test_session, mocker):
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
def test_full_scan_matches_footer_summary(tmp_dir, test_session, writer_options):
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


def test_full_scan_unfinalized_and_truncated(tmp_dir, test_session):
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


def test_metadata_full_scan_for_unfinalized_and_unindexed(tmp_dir, test_session):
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


def test_read_mcap_allow_full_scan_and_metadata_save(tmp_dir, test_session):
    ep_dir, nosum_dir = tmp_dir / "ep", tmp_dir / "nosum"
    ep_dir.mkdir()
    nosum_dir.mkdir()
    (ep_dir / "ep.mcap").write_bytes(build_mcap(metadata=[("episode", {"task": "p"})]))
    dc.read_mcap(ep_dir.as_uri(), session=test_session).map(
        meta=lambda mcap: mcap.metadata("episode")[0], output=McapMetadata
    ).save("mcap_meta_ds")
    (loaded,) = dc.read_dataset("mcap_meta_ds", session=test_session).to_values("meta")
    assert loaded == McapMetadata(name="episode", metadata={"task": "p"})

    (nosum_dir / "nosum.mcap").write_bytes(build_mcap(**NO_SUMMARY_OPTS))
    uri = nosum_dir.as_uri()
    with pytest.raises(FileError, match="no complete summary"):
        dc.read_mcap(uri, session=test_session).to_list("summary")

    [(mcap, summary)] = dc.read_mcap(
        uri, session=test_session, allow_full_scan=True
    ).to_list("mcap", "summary")
    assert type(mcap) is McapFile and (
        summary.messages,
        summary.start,
        summary.end,
        summary.duration,
    ) == (9, T0, T0 + 5 * SEC, 5.0)
    assert dc.read_mcap(
        uri, topics="/b", session=test_session, allow_full_scan=True
    ).to_values("summary.messages") == [3]

    slices = (
        dc.read_mcap(uri, duration=3, session=test_session, allow_full_scan=True)
        .order_by("mcap.start")
        .to_values("mcap")
    )
    assert len(slices) == 2 and all(type(s) is McapSlice for s in slices)
    assert sum(len(list(s.messages())) for s in slices) == 9


def test_empty_channel_message_counts_falls_back_to_full_scan(tmp_dir, test_session):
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


def test_non_seekable_stream_skips_footer_and_supports_full_scan(
    tmp_dir, test_session, mocker
):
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
    assert len(list(mcap.messages(allow_full_scan=True))) == 9

    class _SeekRaisesValueError(io.BytesIO):
        def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
            raise ValueError("cannot seek on non-range HTTP stream")

    mocker.patch.object(
        mcap, "_open_read", side_effect=lambda *a, **kw: _SeekRaisesValueError(raw)
    )
    assert len(list(mcap.messages(allow_full_scan=True))) == 9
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


def test_full_scan_data_section_invariants(tmp_dir, test_session, monkeypatch):
    from mcap import stream_reader
    from mcap.exceptions import UnsupportedCompressionError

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
    unknown_schema = base + _ch(2, "/b", schema_id=99) + _msg(cid=2, t=T0 + SEC, seq=1)
    huge_chunk = _pack(
        Chunk(
            message_start_time=T0,
            message_end_time=T0,
            uncompressed_size=2**40,
            uncompressed_crc=0,
            compression="zstd",
            data=b"x",
        )
    )
    cases = [
        ("clean_eof", base, [("/a", 1)]),
        ("bad_utf8_ch", base + bad_utf8_ch, [("/a", 1)]),
        ("bad_zstd", base + bad_zstd, [("/a", 1)]),
        ("huge_chunk", base + huge_chunk, [("/a", 1)]),
        ("unknown_ch", base + _msg(cid=99, t=T0 + 10_000 * SEC, seq=1), [("/a", 1)]),
        ("unknown_schema", unknown_schema, [("/a", 1), ("/b", 0)]),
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

    unknown_codec_chunk = _pack(
        Chunk(
            message_start_time=T0,
            message_end_time=T0,
            uncompressed_size=16,
            uncompressed_crc=0,
            compression="unknown_codec",
            data=b"0" * 16,
        )
    )
    bad_codec = make_mcap_file(
        tmp_dir, test_session, "unknown_codec.mcap", base + unknown_codec_chunk
    )
    with pytest.raises(UnsupportedCompressionError):
        bad_codec.summary(allow_full_scan=True)
    with pytest.raises(UnsupportedCompressionError):
        list(bad_codec.messages(allow_full_scan=True))

    zstd_chunk = make_mcap_file(
        tmp_dir, test_session, "zstd_missing_dep.mcap", base + bad_zstd
    )
    monkeypatch.setattr(stream_reader, "zstandard", None)
    with pytest.raises(UnsupportedCompressionError):
        zstd_chunk.summary(allow_full_scan=True)
    with pytest.raises(UnsupportedCompressionError):
        list(zstd_chunk.messages(allow_full_scan=True))


def test_storage_runtime_error_propagates(tmp_dir, test_session, mocker):
    # Uninitialized McapFile (no catalog) must raise RuntimeError, not FileError
    uninit = McapFile(source="", path="x.mcap")
    with pytest.raises(RuntimeError, match="catalog is not set"):
        uninit.summary()

    # Storage RuntimeError mid-stream (e.g. FileSlice unexpected EOF) must propagate
    raw = MCAP_MAGIC + _hdr() + _ch(1, "/a") + _msg()
    mcap = make_mcap_file(tmp_dir, test_session, "storage_err.mcap", raw)

    class _ExplodingAfterPrefix(io.BytesIO):
        def read(self, size: int | None = -1) -> bytes:
            if self.tell() >= len(raw):
                raise RuntimeError("unexpected end of data")
            return super().read(size)

    mocker.patch.object(
        mcap,
        "_open_read",
        side_effect=lambda *a, **kw: _ExplodingAfterPrefix(raw),
    )
    with pytest.raises(RuntimeError, match="unexpected end of data"):
        mcap.summary(allow_full_scan=True)
    with pytest.raises(RuntimeError, match="unexpected end of data"):
        list(mcap.messages(allow_full_scan=True))


def test_metadata_full_scan_preserves_prefix_before_bad_utf8(
    tmp_dir, test_session, mocker
):
    bad_meta = _pack_raw(
        Opcode.METADATA, struct.pack("<I", 2) + b"\xff\xfe" + struct.pack("<I", 0)
    )
    ep = _pack(Metadata(name="episode", metadata={"seq": "0"}))
    raw = MCAP_MAGIC + _hdr() + ep + bad_meta
    mcap = make_mcap_file(tmp_dir, test_session, "bad_meta_utf8.mcap", raw)
    assert mcap.metadata(allow_full_scan=True) == [
        McapMetadata(name="episode", metadata={"seq": "0"})
    ]

    garbage = make_mcap_file(tmp_dir, test_session, "garbage_meta.mcap", b"not mcap")
    assert garbage.metadata(allow_full_scan=True) == []

    # Truncated metadata body, zero-length unknown record, and truncated skipped record
    trunc_meta = make_mcap_file(
        tmp_dir,
        test_session,
        "trunc_meta.mcap",
        MCAP_MAGIC + _hdr() + _pack_raw(0x7F, b"") + ep + ep[:-3],
    )
    assert trunc_meta.metadata(allow_full_scan=True) == [
        McapMetadata(name="episode", metadata={"seq": "0"})
    ]

    class _NonSeekable(io.BytesIO):
        def seekable(self) -> bool:
            return False

    trunc_skip = MCAP_MAGIC + _hdr() + ep + struct.pack("<BQ", 0x7F, 100) + b"short"
    mcap_skip = make_mcap_file(tmp_dir, test_session, "trunc_skip.mcap", trunc_skip)
    mocker.patch.object(
        mcap_skip, "_open_read", side_effect=lambda *a, **kw: _NonSeekable(trunc_skip)
    )
    assert mcap_skip.metadata(allow_full_scan=True) == [
        McapMetadata(name="episode", metadata={"seq": "0"})
    ]


@pytest.mark.parametrize(
    "mode",
    [
        "wrong_name",
        "duplicate_offset",
        "partial_no_stats",
        "corrupt_target",
        "escaped_unknown_opcode",
        "bad_body_len",
    ],
)
def test_corrupt_or_incomplete_metadata_index_falls_back(tmp_dir, test_session, mode):
    hdr = _hdr()
    unk = _pack_raw(0x7F, b"pad")
    m1 = _pack(Metadata(name="episode", metadata={"seq": "0"}))
    m2 = _pack(Metadata(name="robot", metadata={"model": "so101"}))
    unk_off = len(MCAP_MAGIC) + len(hdr)
    m1_off = unk_off + len(unk)
    m2_off = m1_off + len(m1)
    data = MCAP_MAGIC + hdr + unk + m1 + m2 + _pack(DataEnd(data_section_crc=0))
    idx1 = _pack(MetadataIndex(offset=m1_off, length=len(m1), name="episode"))
    if mode == "wrong_name":
        idx_bad1 = _pack(MetadataIndex(offset=m2_off, length=len(m2), name="episode"))
        idx_bad2 = _pack(MetadataIndex(offset=m1_off, length=len(m1), name="robot"))
        summary = _stats(metadata_count=2) + idx_bad1 + idx_bad2
    elif mode == "corrupt_target":
        bad_meta = _pack_raw(
            Opcode.METADATA, struct.pack("<I", 2) + b"\xff\xfe" + struct.pack("<I", 0)
        )
        bad_off = m2_off + len(m2)
        data = (
            MCAP_MAGIC
            + hdr
            + unk
            + m1
            + m2
            + bad_meta
            + _pack(DataEnd(data_section_crc=0))
        )
        idx_corrupt = _pack(
            MetadataIndex(offset=bad_off, length=len(bad_meta), name="episode")
        )
        summary = _stats(metadata_count=1) + idx_corrupt
    elif mode == "escaped_unknown_opcode":
        idx_escape = _pack(
            MetadataIndex(offset=unk_off, length=len(unk), name="episode")
        )
        summary = _stats(metadata_count=1) + idx_escape
    elif mode == "bad_body_len":
        idx_bad_len = _pack(
            MetadataIndex(offset=m1_off, length=len(m1) + 1, name="episode")
        )
        summary = _stats(metadata_count=1) + idx_bad_len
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


def test_partial_chunk_index_falls_back_to_full_scan(tmp_dir, test_session):
    from mcap.records import ChunkIndex

    hdr = _hdr()
    ch = _ch(1, "/a")
    c1_body = ch + _msg(1, T0, b"first", seq=0)
    c2_body = _msg(1, T0 + SEC, b"second", seq=1)
    c1 = _pack(
        Chunk(
            message_start_time=T0,
            message_end_time=T0,
            uncompressed_size=len(c1_body),
            uncompressed_crc=0,
            compression="",
            data=c1_body,
        )
    )
    c2 = _pack(
        Chunk(
            message_start_time=T0 + SEC,
            message_end_time=T0 + SEC,
            uncompressed_size=len(c2_body),
            uncompressed_crc=0,
            compression="",
            data=c2_body,
        )
    )
    c1_off = len(MCAP_MAGIC) + len(hdr)
    c2_off = c1_off + len(c1)
    data = MCAP_MAGIC + hdr + c1 + c2 + _pack(DataEnd(data_section_crc=0))
    # Only index chunk 1 even though statistics reports chunk_count=2
    ci1 = _pack(
        ChunkIndex(
            message_start_time=T0,
            message_end_time=T0,
            chunk_start_offset=c1_off,
            chunk_length=len(c1),
            message_index_offsets={},
            message_index_length=0,
            compression="",
            compressed_size=len(c1_body),
            uncompressed_size=len(c1_body),
        )
    )
    ci2 = _pack(
        ChunkIndex(
            message_start_time=T0 + SEC,
            message_end_time=T0 + SEC,
            chunk_start_offset=c2_off,
            chunk_length=len(c2),
            message_index_offsets={},
            message_index_length=0,
            compression="",
            compressed_size=len(c2_body),
            uncompressed_size=len(c2_body),
        )
    )
    stats = _stats(
        message_count=2,
        channel_count=1,
        chunk_count=2,
        message_start_time=T0,
        message_end_time=T0 + SEC,
        channel_message_counts={1: 2},
    )
    for case, summary_body in [
        ("partial_chunks", ch + stats + ci1),
        ("duplicate_chunk_index", ch + stats + ci1 + ci1),
        ("duplicate_chunk_index_no_stats", ch + ci1 + ci1),
    ]:
        bad = make_mcap_file(
            tmp_dir, test_session, f"{case}.mcap", _with_footer(data, summary_body)
        )
        if case == "partial_chunks":
            assert bad.summary().messages == 2
        with pytest.raises(FileError, match="incomplete chunk index"):
            list(bad.messages())
        assert [m.data for m in bad.messages(allow_full_scan=True)] == [
            b"first",
            b"second",
        ]

    # Statistics is optional per MCAP spec: duplicate-free chunk indexes succeed.
    valid_no_stats = make_mcap_file(
        tmp_dir,
        test_session,
        "valid_chunk_index_without_stats.mcap",
        _with_footer(data, ch + ci1 + ci2),
    )
    assert [m.data for m in valid_no_stats.messages()] == [b"first", b"second"]
    assert [m.data for m in valid_no_stats.messages(allow_full_scan=True)] == [
        b"first",
        b"second",
    ]

    no_stats_writer = make_mcap_file(
        tmp_dir,
        test_session,
        "no_stats_writer.mcap",
        build_mcap(use_statistics=False),
    )
    assert len(list(no_stats_writer.messages())) == 9
    assert len(list(no_stats_writer.messages(allow_full_scan=True))) == 9

    no_chunk_idx = make_mcap_file(
        tmp_dir,
        test_session,
        "no_chunk_idx.mcap",
        build_mcap(index_types=IndexType.NONE),
    )
    assert no_chunk_idx.summary().messages == 9
    assert len(list(no_chunk_idx.messages())) == 9


def test_deterministic_topic_order_footer_vs_full_scan(tmp_dir, test_session):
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

    class _NullDecoder:
        def decoder_for(self, message_encoding, schema):
            return None

    class _SpyDecoder:
        def decoder_for(self, message_encoding, schema):
            return lambda data: decoded_calls.append(data) or data.upper()

    raw_ordered = build_mcap(**NO_SUMMARY_OPTS, payload_size=32)
    mcap_ordered = make_mcap_file(tmp_dir, test_session, "ordered.mcap", raw_ordered)
    it = mcap_ordered.messages(
        decoder_factories=[_NullDecoder(), _SpyDecoder()], allow_full_scan=True
    )
    first = next(it)
    assert len(decoded_calls) == 1 and first.decoded == first.data.upper()
    assert len(list(it)) == 8 and len(decoded_calls) == 9

    from mcap.exceptions import DecoderNotFoundError

    with pytest.raises(DecoderNotFoundError):
        next(
            mcap_ordered.messages(
                decoder_factories=[_NullDecoder()], allow_full_scan=True
            )
        )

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
    from datachain.lib.mcap import _McapSliceV1
    from datachain.lib.model_store import ModelStore
    from datachain.lib.signal_schema import SignalResolvingError, SignalSchema

    assert ModelStore.get_name(McapSlice) == "McapSlice@v2"
    assert ModelStore.get_name(_McapSliceV1) == "McapSlice@v1"
    assert McapSlice._compat_versions == (_McapSliceV1,)
    assert _McapSliceV1._compat_target is McapSlice

    saved_schema = SignalSchema({"clip": _McapSliceV1}).serialize()
    assert saved_schema["clip"] == "McapSlice@v1"
    v1_fields = saved_schema["_custom_types"]["McapSlice@v1"]["fields"]
    assert "allow_full_scan" not in v1_fields

    mcap = make_mcap_file(tmp_dir, test_session, "v1.mcap", build_mcap())
    clip1 = _McapSliceV1(mcap=mcap, start=T0, end=T0 + SEC, topics=["/a"])
    clip2 = _McapSliceV1(mcap=mcap, start=T0 + SEC, end=T0 + 2 * SEC, topics=["/a"])
    dc.read_values(
        id=[1, 2],
        clip=[clip1, clip2],
        opt_clip=[clip1, None],
        clips=[[clip1], []],
        output={
            "id": int,
            "clip": _McapSliceV1,
            "opt_clip": _McapSliceV1 | None,
            "clips": list[_McapSliceV1],
        },
        session=test_session,
    ).save("legacy_mcap_slice")

    # Also test a stored feature_schema whose bases come from legacy BaseModel/0.62.x.
    catalog = test_session.catalog
    ds_v1 = catalog.get_dataset("legacy_mcap_slice", versions=None)
    legacy_feature_schema = dict(ds_v1.get_version(ds_v1.latest_version).feature_schema)
    legacy_custom = dict(legacy_feature_schema["_custom_types"])
    legacy_mcap_slice = dict(legacy_custom["McapSlice@v1"])
    legacy_mcap_slice["bases"] = [
        ["McapSlice", "datachain.lib.mcap", None],
        ["BaseModel", "pydantic.main", None],
        ["object", "builtins", None],
    ]
    legacy_custom["McapSlice@v1"] = legacy_mcap_slice
    legacy_feature_schema["_custom_types"] = legacy_custom
    catalog.metastore.update_dataset_version(
        ds_v1, ds_v1.latest_version, feature_schema=legacy_feature_schema
    )

    saved_store = dict(ModelStore.store.get("McapSlice", {}))
    # Simulate a fresh process where ModelStore has not registered McapSlice@v1 yet
    ModelStore.store.pop("McapSlice", None)
    ModelStore.store.pop("_McapSliceV1", None)
    try:
        restored = SignalSchema.deserialize(saved_schema).values["clip"]
        assert restored is _McapSliceV1
        assert list(restored.model_fields) == ["mcap", "start", "end", "topics"]

        ModelStore.store.pop("McapSlice", None)
        ModelStore.store.pop("_McapSliceV1", None)
        reloaded = dc.read_dataset("legacy_mcap_slice", session=test_session)
        rows = sorted(
            reloaded.to_list("id", "clip", "opt_clip", "clips"), key=lambda r: r[0]
        )
        (_, loaded, opt1, list1), (_, loaded2, opt2, list2) = rows
        for s in (loaded, loaded2, opt1, *list1):
            assert isinstance(s, McapSlice)
            assert type(s) is McapSlice
            assert s.allow_full_scan is False
            assert type(s.mcap) is McapFile
        assert (loaded.start, loaded.end, loaded.topics) == (T0, T0 + SEC, ["/a"])
        assert opt1 == McapSlice(
            mcap=loaded.mcap, start=T0, end=T0 + SEC, topics=["/a"]
        )
        assert opt2 is None
        assert list1 == [opt1]
        assert list2 == []
        msgs = list(loaded.messages())
        assert len(msgs) == 1 and msgs[0].topic == "/a" and msgs[0].log_time == T0

        def count_clip(clip: McapSlice) -> int:
            return len(list(clip.messages()))

        def count_opt(opt_clip: McapSlice | None) -> int:
            return 0 if opt_clip is None else len(list(opt_clip.messages()))

        def count_batch(clip: list[McapSlice]) -> list[int]:
            return [len(list(c.messages())) for c in clip]

        def wrong_type(clip: McapMetadata) -> int:
            return len(clip.metadata)

        assert reloaded.order_by("id").map(n=count_clip).to_values("n") == [1, 1]
        assert reloaded.order_by("id").map(n=count_opt).to_values("n") == [1, 0]
        assert reloaded.order_by("id").batch_map(n=count_batch, batch=2).to_values(
            "n"
        ) == [
            1,
            1,
        ]
        with pytest.raises(SignalResolvingError):
            reloaded.map(n=wrong_type)

        ModelStore.store.pop("McapSlice", None)
        ModelStore.register(McapSlice)
        assert ModelStore.get("McapSlice", 1, autoload=False) is _McapSliceV1
    finally:
        ModelStore.store["McapSlice"] = saved_store
        ModelStore.register(McapSlice)


def test_mcap_slice_v1_containers_compat_map(tmp_dir, test_session):
    from datachain.lib.mcap import _McapSliceV1
    from datachain.lib.model_store import ModelStore
    from datachain.lib.signal_schema import SignalResolvingError

    mcap = make_mcap_file(tmp_dir, test_session, "v1_containers.mcap", build_mcap())
    clip1 = _McapSliceV1(mcap=mcap, start=T0, end=T0 + SEC, topics=["/a"])
    clip2 = _McapSliceV1(mcap=mcap, start=T0 + SEC, end=T0 + 2 * SEC, topics=["/a"])
    dc.read_values(
        id=[1, 2],
        clips=[[clip1], [clip2, clip1]],
        opt_clips=[[clip1], None],
        output={
            "id": int,
            "clips": list[_McapSliceV1],
            "opt_clips": list[_McapSliceV1] | None,
        },
        session=test_session,
    ).save("legacy_mcap_slice_containers")

    saved_store = dict(ModelStore.store.get("McapSlice", {}))
    ModelStore.store.pop("McapSlice", None)
    ModelStore.store.pop("_McapSliceV1", None)
    try:
        reloaded = dc.read_dataset("legacy_mcap_slice_containers", session=test_session)

        def count_clips(clips: list[McapSlice]) -> int:
            return sum(len(list(c.messages())) for c in clips)

        def count_opt_clips(opt_clips: list[McapSlice] | None) -> int:
            return (
                -1
                if opt_clips is None
                else sum(len(list(c.messages())) for c in opt_clips)
            )

        def count_opt_clips_nonnull(opt_clips: list[McapSlice]) -> int:
            return (
                -1
                if opt_clips is None
                else sum(len(list(c.messages())) for c in opt_clips)
            )

        def count_clips_batch(clips: list[list[McapSlice]]) -> list[int]:
            return [sum(len(list(c.messages())) for c in row) for row in clips]

        def wrong_clips_type(clips: list[McapMetadata]) -> int:
            return len(clips)

        assert reloaded.order_by("id").map(n=count_clips).to_values("n") == [1, 2]
        assert reloaded.order_by("id").map(n=count_opt_clips).to_values("n") == [1, -1]
        assert reloaded.order_by("id").map(n=count_opt_clips_nonnull).to_values(
            "n"
        ) == [1, -1]
        assert reloaded.order_by("id").batch_map(
            n=count_clips_batch, batch=2
        ).to_values("n") == [1, 2]
        with pytest.raises(SignalResolvingError):
            reloaded.map(n=wrong_clips_type)
    finally:
        ModelStore.store["McapSlice"] = saved_store
        ModelStore.register(McapSlice)
