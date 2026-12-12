import io
import struct
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, ClassVar, Literal, overload

from pydantic import Field, PrivateAttr

from datachain.lib.data_model import DataModel
from datachain.lib.file import PARTIAL_READ_BLOCK_SIZE, File, FileError

if TYPE_CHECKING:
    from collections.abc import Callable

_MCAP_MAGIC = b"\x89MCAP0\r\n"
_MAX_RECORD_SIZE = 4 * 2**30  # 4 GiB
_SKIP_CHUNK_SIZE = 64 * 1024
_MAX_SCAN_BUFFER_BYTES = 32 * 1024 * 1024


class McapTopic(DataModel):
    """A channel of an MCAP file: its topic, message count and encodings."""

    topic: str
    messages: int
    message_encoding: str
    schema_name: str
    schema_encoding: str


class McapSummary(DataModel):
    """Totals from the summary section of an MCAP file.

    Attributes:
        topics: One entry per channel.
        messages: Message count over `topics`.
        start: Log time of the first message in the file, in nanoseconds.
        end: Log time of the last message in the file, in nanoseconds.
        duration: `end - start`, in seconds.
    """

    topics: list[McapTopic]
    messages: int
    start: int
    end: int
    duration: float


class McapMetadata(DataModel):
    """A native MCAP metadata record.

    Attributes:
        name: Record name (e.g. `"calibration"`).
        metadata: Key-value string pairs stored in the record.
    """

    name: str
    metadata: dict[str, str]


class McapEpisodeMeta(DataModel):
    """Per-episode metadata from native MCAP Metadata or `eval_sidecar_v1`.

    `topic_counts` stores per-episode message counts for `checks.sensors`.
    `safety_events` are preserved orthogonally to `Outcome` (they do not
    overwrite `Outcome(status="success")`).
    """

    episode_seq: int
    start_log_time_ns: int
    end_log_time_ns: int
    topic_counts: dict[str, int] | None = None
    task: str | None = None
    policy_checkpoint: str | None = None
    success: bool | None = None
    reward: float | None = None
    n_steps: int | None = None
    safety_events: list[str] = Field(default_factory=list)


class McapMessage(DataModel):
    """An MCAP message; times are in nanoseconds.

    `decoded` holds the decoded message when `messages()` got `decoder_factories`;
    it isn't saved with the dataset.
    """

    topic: str
    log_time: int
    publish_time: int
    data: bytes
    message_encoding: str
    schema_name: str
    schema_encoding: str
    _decoded: Any = PrivateAttr(default=None)

    @property
    def decoded(self) -> Any:
        return self._decoded


def _topic_list(topics: str | Sequence[str] | None) -> list[str] | None:
    if topics is None:
        return None
    return [topics] if isinstance(topics, str) else list(topics)


def _schema_fields(schema) -> dict[str, str]:
    if schema is None:
        return {"schema_name": "", "schema_encoding": ""}
    return {"schema_name": schema.name, "schema_encoding": schema.encoding}


def _decode_errors() -> tuple[type[BaseException], ...]:
    from mcap.exceptions import McapError

    errs: list[type[BaseException]] = [
        McapError,
        struct.error,
        UnicodeDecodeError,
        RuntimeError,
        StopIteration,
    ]
    try:
        import zstandard

        errs.append(zstandard.ZstdError)
    except ImportError:
        pass
    return tuple(errs)


def _reader(stream, decoder_factories=()):
    from mcap.reader import make_reader

    return make_reader(stream, decoder_factories=decoder_factories)


class _LargeSummaryError(Exception):
    pass


class _NoRangeSupportError(Exception):
    pass


def _read_summary(stream):
    """Summary from exact ranges: the magic, the footer, then the summary section.

    Raises `_LargeSummaryError` for a summary section over `PARTIAL_READ_BLOCK_SIZE`
    and `_NoRangeSupportError` when the stream can't read these ranges.
    """
    from mcap.data_stream import ReadDataStream
    from mcap.exceptions import McapError
    from mcap.reader import (
        FOOTER_SIZE,
        MAGIC_SIZE,
        NonSeekingReader,
        StreamReader,
        read_magic,
    )
    from mcap.records import Footer

    if not stream.seekable():
        return _reader(stream).get_summary()

    tail_size = FOOTER_SIZE + MAGIC_SIZE
    try:
        magic = stream.read(MAGIC_SIZE)
        end = stream.seek(0, io.SEEK_END)
        if end < MAGIC_SIZE + tail_size:
            read_magic(ReadDataStream(io.BytesIO(magic), calculate_crc=False))
            raise McapError("MCAP file too short for footer")
        stream.seek(end - tail_size, io.SEEK_SET)
        footer_pos = stream.tell()
        tail = stream.read(tail_size)
    except ValueError as exc:  # fsspec's HTTPFile when the server ignores ranges
        raise _NoRangeSupportError from exc
    read_magic(ReadDataStream(io.BytesIO(magic), calculate_crc=False))
    footer = next(StreamReader(io.BytesIO(tail), skip_magic=True).records, None)
    if not isinstance(footer, Footer):
        raise McapError(f"expected footer at end of MCAP file, found {type(footer)}")
    if footer.summary_start == 0:
        return None
    if footer_pos - footer.summary_start > PARTIAL_READ_BLOCK_SIZE:
        raise _LargeSummaryError

    stream.seek(footer.summary_start, io.SEEK_SET)
    summary_bytes = stream.read(footer_pos - footer.summary_start)
    return NonSeekingReader(io.BytesIO(magic + summary_bytes + tail)).get_summary()


def _read_footer_bounds(stream) -> tuple[int, int, bytes] | None:
    """Validate trailing magic/footer; return `(summary_start, footer_pos, tail)`."""
    from mcap.opcode import Opcode
    from mcap.reader import FOOTER_SIZE, MAGIC_SIZE

    if not stream.seekable():
        return None
    size = stream.seek(0, io.SEEK_END)
    tail_size = FOOTER_SIZE + MAGIC_SIZE
    if size < MAGIC_SIZE + tail_size:
        return None
    stream.seek(size - tail_size, io.SEEK_SET)
    tail = stream.read(tail_size)
    if (
        len(tail) != tail_size
        or tail[FOOTER_SIZE:] != _MCAP_MAGIC
        or tail[0] != Opcode.FOOTER
        or struct.unpack_from("<Q", tail, 1)[0] != FOOTER_SIZE - 9
    ):
        return None
    summary_start, summary_offset_start, _summary_crc = struct.unpack_from(
        "<QQI", tail, 9
    )
    footer_pos = size - tail_size
    if (
        summary_start == 0
        or not (MAGIC_SIZE <= summary_start <= footer_pos)
        or (
            summary_offset_start != 0
            and not (summary_start <= summary_offset_start <= footer_pos)
        )
    ):
        return None
    return summary_start, footer_pos, tail


def _read_footer_summary(stream):
    """Read MCAP Summary from footer/summary ranges without reading offset 0."""
    from mcap.exceptions import McapError
    from mcap.records import (
        AttachmentIndex,
        Channel,
        ChunkIndex,
        Footer,
        MetadataIndex,
        Schema,
        Statistics,
    )
    from mcap.stream_reader import StreamReader
    from mcap.summary import Summary

    try:
        bounds = _read_footer_bounds(stream)
        if bounds is None:
            return None
        summary_start, footer_pos, tail = bounds
        stream.seek(summary_start, io.SEEK_SET)
        summary_raw = stream.read(footer_pos - summary_start)
        if len(summary_raw) != footer_pos - summary_start:
            return None
        summary = Summary()
        for rec in StreamReader(
            io.BytesIO(summary_raw + tail), skip_magic=True
        ).records:
            if isinstance(rec, Statistics):
                summary.statistics = rec
            elif isinstance(rec, Schema):
                summary.schemas[rec.id] = rec
            elif isinstance(rec, Channel):
                summary.channels[rec.id] = rec
            elif isinstance(rec, ChunkIndex):
                summary.chunk_indexes.append(rec)
            elif isinstance(rec, AttachmentIndex):
                summary.attachment_indexes.append(rec)
            elif isinstance(rec, MetadataIndex):
                summary.metadata_indexes.append(rec)
            elif isinstance(rec, Footer):
                break
        return summary
    except (McapError, struct.error, UnicodeDecodeError, StopIteration):
        return None


def _try_get_summary(stream):
    from mcap.exceptions import McapError
    from mcap.reader import FOOTER_SIZE, MAGIC_SIZE

    if not stream.seekable():
        return None
    try:
        if stream.seek(0, io.SEEK_END) < MAGIC_SIZE + FOOTER_SIZE + MAGIC_SIZE:
            return None
        stream.seek(0, io.SEEK_SET)
    except ValueError:
        return None
    try:
        return _reader(stream).get_summary()
    except (McapError, struct.error, UnicodeDecodeError, StopIteration, ValueError):
        return None


def _make_summary(
    channels: Mapping[int, Any],
    schemas: Mapping[int, Any],
    counts: Mapping[int, int],
    start: int,
    end: int,
    topics: list[str] | None,
) -> McapSummary:
    selected = [
        McapTopic(
            topic=ch.topic,
            messages=counts.get(cid, 0),
            message_encoding=ch.message_encoding,
            **_schema_fields(schemas.get(ch.schema_id)),
        )
        for cid, ch in sorted(channels.items())
        if topics is None or ch.topic in topics
    ]
    return McapSummary(
        topics=selected,
        messages=sum(t.messages for t in selected),
        start=start,
        end=end,
        duration=(end - start) / 1e9,
    )


def _summary_from_footer(s, topics: list[str] | None) -> McapSummary | None:
    st = s and s.statistics
    if st is None or (st.channel_count, st.schema_count) != (
        len(s.channels),
        len(s.schemas),
    ):
        return None
    counts = st.channel_message_counts
    if not all(cid in s.channels for cid in counts) or (
        sum(counts.values()) != st.message_count
    ):
        return None
    return _make_summary(
        s.channels,
        s.schemas,
        counts,
        st.message_start_time,
        st.message_end_time,
        topics,
    )


def _skip(stream, n: int) -> None:
    if n == 0:
        return
    if stream.seekable():
        try:
            stream.seek(n, io.SEEK_CUR)
            return
        except ValueError:
            pass
    while n > 0:
        chunk = stream.read(min(n, _SKIP_CHUNK_SIZE))
        if not chunk:
            return
        n -= len(chunk)


def _iter_records(stream, *, skip_chunks: bool = False) -> Iterator[Any]:
    """Yield data-section records up to `DataEnd`; stops at first unreadable one."""
    from mcap.data_stream import ReadDataStream
    from mcap.opcode import Opcode
    from mcap.records import Channel, Chunk, Header, Message, Metadata, Schema
    from mcap.stream_reader import breakup_chunk

    parsers: dict[int, Any] = {
        Opcode.HEADER: Header.read,
        Opcode.SCHEMA: Schema.read,
        Opcode.CHANNEL: Channel.read,
        Opcode.MESSAGE: Message.read,
        Opcode.METADATA: Metadata.read,
    }
    if not skip_chunks:
        parsers[Opcode.CHUNK] = Chunk.read

    rs = ReadDataStream(stream)
    try:
        if rs.read(len(_MCAP_MAGIC)) != _MCAP_MAGIC:
            return
        first = True
        while (op := rs.read1()) != Opcode.DATA_END:
            n = rs.read8()
            if first and op != Opcode.HEADER:
                return
            first = False
            if n > _MAX_RECORD_SIZE:
                return
            if op not in parsers:
                _skip(stream, n)
                continue
            raw = rs.read(n)
            if len(raw) < n:
                return
            body = ReadDataStream(io.BytesIO(raw))
            rec = Message.read(body, n) if op == Opcode.MESSAGE else parsers[op](body)
            yield from breakup_chunk(rec) if isinstance(rec, Chunk) else (rec,)
    except _decode_errors():
        return


def _scan(
    stream,
    schemas: dict[int, Any],
    channels: dict[int, Any],
    *,
    skip_chunks: bool = False,
) -> Iterator[Any]:
    """Scan data section, populating `schemas`/`channels` and validating references."""
    from mcap.records import Channel, Header, Message, Metadata, Schema

    for rec in _iter_records(stream, skip_chunks=skip_chunks):
        if isinstance(rec, Schema):
            schemas[rec.id] = rec
        elif isinstance(rec, Channel):
            channels[rec.id] = rec
        elif isinstance(rec, Message):
            ch = channels.get(rec.channel_id)
            if ch is None:
                return
            schema = None if ch.schema_id == 0 else schemas.get(ch.schema_id)
            if ch.schema_id != 0 and schema is None:
                return
            yield (schema, ch, rec)
        elif isinstance(rec, (Header, Metadata)):
            yield rec


def _scan_summary(stream, topics: list[str] | None) -> McapSummary | None:
    schemas: dict[int, Any] = {}
    channels: dict[int, Any] = {}
    it = _scan(stream, schemas, channels)
    if next(it, None) is None:  # strict Header immediately after magic
        return None
    counts: dict[int, int] = {}
    start: int | None = None
    end: int | None = None
    for item in it:
        if isinstance(item, tuple):
            _, ch, msg = item
            counts[ch.id] = counts.get(ch.id, 0) + 1
            if start is None or msg.log_time < start:
                start = msg.log_time
            if end is None or msg.log_time > end:
                end = msg.log_time
    start_ns, end_ns = (0, 0) if start is None or end is None else (start, end)
    return _make_summary(channels, schemas, counts, start_ns, end_ns, topics)


def _scan_metadata(stream, name: str | None) -> list[McapMetadata]:
    from mcap.records import Metadata

    return [
        McapMetadata(name=rec.name, metadata=dict(rec.metadata))
        for rec in _scan(stream, {}, {}, skip_chunks=True)
        if isinstance(rec, Metadata) and (name is None or rec.name == name)
    ]


def _read_indexed_metadata(
    stream, summary, name: str | None
) -> tuple[list[McapMetadata] | None, bool]:
    """Read metadata via footer `MetadataIndex`; returns `(records, complete)`."""
    from mcap.records import Metadata
    from mcap.stream_reader import StreamReader

    indexes = summary.metadata_indexes
    if any(
        i.offset < 0 or i.length < 9 or i.length > _MAX_RECORD_SIZE for i in indexes
    ) or (len({i.offset for i in indexes}) != len(indexes)):
        return None, False

    st = summary.statistics
    complete = st is not None and len(indexes) == st.metadata_count
    decode_errs: tuple[type[BaseException], ...] = (*_decode_errors(), ValueError)
    records: list[McapMetadata] = []
    for idx in indexes:
        if name is not None and idx.name != name:
            continue
        try:
            stream.seek(idx.offset, io.SEEK_SET)
            raw = stream.read(idx.length)
            if len(raw) != idx.length:
                return None, False
            rec = next(
                StreamReader(
                    io.BytesIO(raw),
                    skip_magic=True,
                    emit_chunks=True,
                    record_size_limit=idx.length,
                ).records
            )
        except decode_errs:
            return None, False
        if not isinstance(rec, Metadata) or rec.name != idx.name:
            return None, False
        records.append(McapMetadata(name=rec.name, metadata=dict(rec.metadata)))
    return records, complete


def _decoder_for(
    decoder_factories: Sequence[Any], decoders: dict[int, Any], schema, channel
) -> Any:
    from mcap.exceptions import DecoderNotFoundError

    if channel.id in decoders:
        return decoders[channel.id]
    for factory in decoder_factories:
        if (dec := factory.decoder_for(channel.message_encoding, schema)) is not None:
            decoders[channel.id] = dec
            return dec
    raise DecoderNotFoundError(
        f"no decoder factory supplied for message encoding "
        f"{channel.message_encoding}, schema {schema}"
    )


def _decode_message_row(
    decoder_factories: Sequence[Any],
    decoders: dict[int, Any],
    schema,
    channel,
    msg,
) -> tuple[Any, Any, Any, Any]:
    decoded = (
        _decoder_for(decoder_factories, decoders, schema, channel)(msg.data)
        if decoder_factories
        else None
    )
    return (schema, channel, msg, decoded)


def _iter_matched_messages(
    stream,
    topics: list[str] | None,
    start: int | None,
    end: int | None,
) -> Iterator[tuple[Any, Any, Any]]:
    for item in _scan(stream, {}, {}):
        if not isinstance(item, tuple):
            continue
        schema, ch, msg = item
        if topics is not None and ch.topic not in topics:
            continue
        if (start is not None and msg.log_time < start) or (
            end is not None and msg.log_time >= end
        ):
            continue
        yield (schema, ch, msg)


def _scan_messages(
    stream,
    topics: list[str] | None,
    start: int | None,
    end: int | None,
    decoder_factories: Sequence[Any],
    *,
    can_rewind: bool = False,
) -> Iterator[tuple[Any, Any, Any, Any]]:
    decoders: dict[int, Any] = {}
    pending: list[tuple[Any, Any, Any]] = []
    buffered_bytes = 0
    ordered = True
    dropped_buffer = False
    prev_time: int | None = None

    for row in _iter_matched_messages(stream, topics, start, end):
        log_time = row[2].log_time
        if prev_time is not None and log_time < prev_time:
            ordered = False
        prev_time = log_time

        if dropped_buffer:
            continue
        pending.append(row)
        buffered_bytes += len(row[2].data) + 64
        if can_rewind and ordered and buffered_bytes > _MAX_SCAN_BUFFER_BYTES:
            pending.clear()
            dropped_buffer = True

    if dropped_buffer:
        stream.seek(0, io.SEEK_SET)
        if ordered:
            for schema, ch, msg in _iter_matched_messages(stream, topics, start, end):
                yield _decode_message_row(decoder_factories, decoders, schema, ch, msg)
            return
        pending = list(_iter_matched_messages(stream, topics, start, end))

    if not ordered:
        pending.sort(key=lambda r: r[2].log_time)
    pending.reverse()
    while pending:
        schema, ch, msg = pending.pop()
        yield _decode_message_row(decoder_factories, decoders, schema, ch, msg)


class McapFile(File):
    """`File` holding an MCAP robotics log (ROS 2, Foxglove)."""

    @overload
    def summary(
        self,
        topics: str | Sequence[str] | None = None,
        *,
        allow_missing: Literal[False] = False,
        allow_full_scan: bool = False,
    ) -> McapSummary: ...

    @overload
    def summary(
        self,
        topics: str | Sequence[str] | None = None,
        *,
        allow_missing: Literal[True],
        allow_full_scan: bool = False,
    ) -> McapSummary | None: ...

    def summary(
        self,
        topics: str | Sequence[str] | None = None,
        *,
        allow_missing: bool = False,
        allow_full_scan: bool = False,
    ) -> McapSummary | None:
        """Read the footer summary section, optionally counting just `topics`.

        By default, only the footer is read (fast, no message data is read).
        If the summary is missing, incomplete, or truncated:

        - `allow_full_scan=True` reads the whole file to build `McapSummary`
          (also works on unfinalized or truncated files).
        - `allow_missing=True` returns `None` without scanning message data
          (or if a full scan finds no valid MCAP header).
        - Otherwise raises `FileError`.
        """
        topic_names = _topic_list(topics)
        s = self._try_read_summary()
        summary = _summary_from_footer(s, topic_names)
        if summary is not None:
            return summary
        if allow_full_scan:
            with self._open_read(block_size=None, cache=True) as f:
                scanned = _scan_summary(f, topic_names)
            if scanned is not None:
                return scanned
        if allow_missing:
            return None
        raise FileError("MCAP file has no complete summary", self.source, self.path)

    def _try_read_summary(self):
        from mcap.exceptions import McapError

        try:
            return self._read_summary()
        except (McapError, struct.error, UnicodeDecodeError, StopIteration):
            return None

    def _read_summary(self):
        try:
            with self._open_read(block_size=0, cache=False) as f:
                if not f.seekable():
                    return None
                return _read_summary(f)
        except _LargeSummaryError:
            with self._open_read(block_size=PARTIAL_READ_BLOCK_SIZE, cache=False) as f:
                return _reader(f).get_summary()
        except _NoRangeSupportError:
            return self._read_summary_from_start()

    @contextmanager
    def _open_from_start(self):
        from datachain.client.fileslice import FileSlice

        # Read the whole file, or the whole tar archive up to a member's end
        if not self.location:
            with self._open_read(block_size=None, cache=False) as f:
                yield io.BytesIO(f.read())
            return
        loc = self.location[0]
        with self._prefetch_target()._open_read(cache=False) as f:
            archive = io.BytesIO(f.read(loc["offset"] + loc["size"]))
        yield FileSlice(archive, loc["offset"], loc["size"], self.name)

    def _read_summary_from_start(self):
        with self._open_from_start() as f:
            return _reader(f).get_summary()

    def _with_indexed(self, parse: "Callable[[Any], None]") -> None:
        try:
            with self._open_read(block_size=0, cache=False) as f:
                parse(f)
        except ValueError:
            with self._open_from_start() as f:
                parse(f)

    def _read_summary_and_metadata(
        self,
        topics: str | Sequence[str] | None = None,
        *,
        allow_full_scan: bool = False,
    ) -> tuple[McapSummary | None, list[McapMetadata], str | None]:
        """Read footer summary and native metadata in one open (0 payload bytes)."""
        topic_names = _topic_list(topics)
        summary: McapSummary | None = None
        records: list[McapMetadata] | None = None
        meta_complete = False
        meta_error: str | None = None

        def _parse(f) -> None:
            nonlocal summary, records, meta_complete, meta_error
            if (s := _read_footer_summary(f)) is not None:
                summary = _summary_from_footer(s, topic_names)
                records, meta_complete = _read_indexed_metadata(f, s, None)
                if records is None:
                    meta_error = (
                        "MCAP footer MetadataIndex is unreadable or corrupt; "
                        "pass allow_full_scan=True to scan metadata records"
                    )
                elif s.statistics is not None and not meta_complete:
                    meta_error = (
                        "MCAP footer MetadataIndex is incomplete; "
                        "pass allow_full_scan=True to scan metadata records"
                    )

        self._with_indexed(_parse)

        if not allow_full_scan:
            return summary, records or [], meta_error

        if summary is None:
            with self._open_read(block_size=None, cache=True) as f:
                summary = _scan_summary(f, topic_names)
        if records is None or not meta_complete:
            with self._open_read(block_size=None, cache=True) as f:
                records = _scan_metadata(f, None)
            meta_error = None
        return summary, records or [], meta_error

    def metadata(
        self,
        name: str | None = None,
        *,
        allow_full_scan: bool = False,
    ) -> list[McapMetadata]:
        """Read native MCAP metadata records, optionally filtered by `name`.

        Uses the footer `MetadataIndex` without reading message chunks.
        If the file has no valid metadata index, returns `[]` by default.
        With `allow_full_scan=True`, scans the whole file (skipping message
        chunks) to find metadata records.
        """
        with self._open_read(block_size=PARTIAL_READ_BLOCK_SIZE, cache=False) as f:
            if (s := _try_get_summary(f)) is not None:
                records, complete = _read_indexed_metadata(f, s, name)
                if records is not None and (complete or not allow_full_scan):
                    return records
        if not allow_full_scan:
            return []
        with self._open_read(block_size=None, cache=True) as f:
            return _scan_metadata(f, name)

    def messages(
        self,
        topics: str | Sequence[str] | None = None,
        start: int | None = None,
        end: int | None = None,
        decoder_factories: Sequence[Any] = (),
        *,
        allow_full_scan: bool = False,
    ) -> Iterator[McapMessage]:
        """Yield messages in log-time order, logged in `[start, end)` nanoseconds.

        Only the chunks that may hold matching messages are read. With
        `decoder_factories` (e.g. `mcap_protobuf.decoder.DecoderFactory()`), each
        message also carries its `decoded` object. With `allow_full_scan=True`,
        files without a complete summary fall back to reading the whole file
        from the start.
        """
        window = start is not None or end is not None
        names = _topic_list(topics)
        if names is not None and not names:
            return
        with self.open(block_size=PARTIAL_READ_BLOCK_SIZE if window else None) as f:
            use_scan = False
            seek_ok = False
            if allow_full_scan:
                s = _try_get_summary(f)
                use_scan = (
                    s is None
                    or not s.chunk_indexes
                    or _summary_from_footer(s, None) is None
                )
                if f.seekable():
                    try:
                        f.seek(0, io.SEEK_SET)
                        seek_ok = True
                    except ValueError:
                        pass

            if use_scan:
                can_rewind = seek_ok and (
                    not self.location
                    and (
                        not self.source
                        or self.source.startswith("file://")
                        or (
                            self._catalog is not None
                            and self._catalog.get_client(self.source).cache.get_path(
                                self
                            )
                            is not None
                        )
                    )
                )
                rows: Any = _scan_messages(
                    f,
                    names,
                    start,
                    end,
                    decoder_factories,
                    can_rewind=can_rewind,
                )
            else:
                reader = _reader(f, decoder_factories)
                args = {"topics": names, "starting_at": start, "ending_before": end}
                rows = (
                    reader.iter_decoded_messages(**args)
                    if decoder_factories
                    else ((*row, None) for row in reader.iter_messages(**args))
                )

            for schema, channel, msg, decoded in rows:
                message = McapMessage(
                    topic=channel.topic,
                    log_time=msg.log_time,
                    publish_time=msg.publish_time,
                    data=msg.data,
                    message_encoding=channel.message_encoding,
                    **_schema_fields(schema),
                )
                message._decoded = decoded
                yield message


class McapSlice(DataModel):
    """A `[start, end)` log-time window of an MCAP file, in nanoseconds.

    Attributes:
        mcap: The MCAP file.
        start: Window start, inclusive.
        end: Window end, exclusive.
        topics: Topics `messages()` returns by default; `None` or empty means all.
        allow_full_scan: If `True`, read the whole file when the MCAP has no
            complete summary section.
    """

    _version: ClassVar[int] = 2

    mcap: McapFile
    start: int
    end: int
    topics: list[str] | None = None
    allow_full_scan: bool = False

    def messages(
        self,
        topics: str | Sequence[str] | None = None,
        decoder_factories: Sequence[Any] = (),
    ) -> Iterator[McapMessage]:
        """Yield the window's messages, of `topics` or else of `self.topics`."""
        if topics is None:
            topics = self.topics or None
        return self.mcap.messages(
            topics,
            self.start,
            self.end,
            decoder_factories,
            allow_full_scan=self.allow_full_scan,
        )
