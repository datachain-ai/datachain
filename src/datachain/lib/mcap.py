import contextlib
import io
import json
import math
import numbers
import struct
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, TypeVar, overload

from pydantic import Field, PrivateAttr

from datachain.lib.data_model import DataModel
from datachain.lib.file import PARTIAL_READ_BLOCK_SIZE, File, FileError

if TYPE_CHECKING:
    from datachain.lib.mcap_ros2 import (
        RosDiagnosticArray,
        RosImage,
        RosImu,
        RosJointState,
    )

__all__ = [
    "McapFile",
    "McapMessage",
    "McapMetadata",
    "McapSlice",
    "McapSummary",
    "McapTopic",
]

_M = TypeVar("_M", bound=DataModel)

_MCAP_MAGIC = b"\x89MCAP0\r\n"
_MAX_RECORD_SIZE = 4 * 2**30  # 4 GiB
_MIN_INT64 = -(1 << 63)
_MAX_INT64 = (1 << 63) - 1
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


def _topic_list(topics: str | Sequence[str] | None) -> list[str] | None:
    if topics is None:
        return None
    return [topics] if isinstance(topics, str) else list(topics)


def _canonical_topics(topics: str | Sequence[str] | None) -> list[str] | None:
    """Normalize topics for `read_mcap`: `None` -> all, else sorted unique."""
    names = _topic_list(topics)
    return None if names is None else sorted(set(names))


def _duration_ns(duration: Any) -> int:
    if isinstance(duration, bool) or not isinstance(duration, numbers.Real):
        raise TypeError("duration must be a positive number")
    if isinstance(duration, numbers.Integral):
        step = int(duration) * 1_000_000_000
        if not 0 < step <= _MAX_INT64:
            raise ValueError(
                "duration must be positive and within int64 nanosecond range"
            )
        return step
    val = float(duration)
    if not math.isfinite(val):
        raise ValueError("duration must be positive and finite")
    if val <= 0:
        raise ValueError("duration must be positive")
    scaled = val * 1e9
    if scaled > _MAX_INT64:
        raise ValueError("duration must be positive and within int64 nanosecond range")
    step = round(scaled)
    if step <= 0:
        raise ValueError("duration must be positive (at least 1 nanosecond)")
    return step


def _schema_fields(schema) -> dict[str, Any]:
    if schema is None:
        return {"schema_name": "", "schema_encoding": ""}
    return {"schema_name": schema.name, "schema_encoding": schema.encoding}


def _decode_errors() -> tuple[type[BaseException], ...]:
    from mcap.exceptions import McapError

    errs: list[type[BaseException]] = [
        McapError,
        struct.error,
        UnicodeDecodeError,
    ]
    try:
        import zstandard

        errs.append(zstandard.ZstdError)
    except ImportError:  # pragma: no cover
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
    if footer.summary_start < MAGIC_SIZE or footer.summary_start > footer_pos:
        raise McapError(f"invalid MCAP summary_start offset: {footer.summary_start}")
    if footer_pos - footer.summary_start > PARTIAL_READ_BLOCK_SIZE:
        raise _LargeSummaryError

    stream.seek(footer.summary_start, io.SEEK_SET)
    summary_bytes = stream.read(footer_pos - footer.summary_start)
    return NonSeekingReader(io.BytesIO(magic + summary_bytes + tail)).get_summary()


def _try_get_summary(stream):
    if not stream.seekable():
        return None
    try:
        if stream.tell():
            stream.seek(0, io.SEEK_SET)
        try:
            return _read_summary(stream)
        except _LargeSummaryError:
            stream.seek(0, io.SEEK_SET)
            return _reader(stream).get_summary()
    except (*_decode_errors(), _NoRangeSupportError, ValueError, OverflowError):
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


def _chunk_indexes_complete(s) -> bool:
    """Whether `s.chunk_indexes` is duplicate-free and matches `s.statistics`."""
    if s is None:
        return False
    n = len(s.chunk_indexes)
    if len({ci.chunk_start_offset for ci in s.chunk_indexes}) != n:
        return False
    if s.statistics is not None:
        return n == s.statistics.chunk_count
    return n > 0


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


def _iter_data_records(stream) -> Iterator[Any]:
    """Yield data-section records via `StreamReader` up to `DataEnd` or first error."""
    from mcap.exceptions import UnsupportedCompressionError
    from mcap.records import Chunk, DataEnd, Header
    from mcap.stream_reader import StreamReader, breakup_chunk

    decode_errs = _decode_errors()
    chunk_errs: tuple[type[BaseException], ...] = (*decode_errs, RuntimeError)
    try:
        first = True
        reader = StreamReader(
            stream, emit_chunks=True, record_size_limit=_MAX_RECORD_SIZE
        )
        for rec in reader.records:
            if first:
                if not isinstance(rec, Header):
                    return
                first = False
            if isinstance(rec, DataEnd):
                return
            if isinstance(rec, Chunk):
                if rec.compression not in ("", "zstd", "lz4"):
                    raise UnsupportedCompressionError(rec.compression)
                if rec.uncompressed_size > _MAX_RECORD_SIZE:
                    return
                try:
                    yield from breakup_chunk(rec)
                except UnsupportedCompressionError:
                    raise
                except chunk_errs:
                    return
                continue
            yield rec
    except UnsupportedCompressionError:
        raise
    except decode_errs:
        return


def _scan(
    stream,
    schemas: dict[int, Any],
    channels: dict[int, Any],
) -> Iterator[Any]:
    """Scan data section, populating `schemas`/`channels` and validating references."""
    from mcap.records import Channel, Header, Message, Metadata, Schema

    for rec in _iter_data_records(stream):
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
    """Scan data-section `Metadata` records while skipping chunk payloads."""
    from mcap.data_stream import ReadDataStream
    from mcap.opcode import Opcode
    from mcap.records import Header, Metadata

    out: list[McapMetadata] = []
    rs = ReadDataStream(stream)
    try:
        if rs.read(len(_MCAP_MAGIC)) != _MCAP_MAGIC:
            return out
        first = True
        while (op := rs.read1()) != Opcode.DATA_END:
            n = rs.read8()
            if (first and op != Opcode.HEADER) or n > _MAX_RECORD_SIZE:
                return out
            first = False
            if op not in (Opcode.HEADER, Opcode.METADATA):
                _skip(stream, n)
                continue
            raw = rs.read(n)
            if len(raw) < n:
                return out
            body = ReadDataStream(io.BytesIO(raw))
            if op == Opcode.HEADER:
                Header.read(body)
            else:
                rec = Metadata.read(body)
                if name is None or rec.name == name:
                    out.append(McapMetadata(name=rec.name, metadata=dict(rec.metadata)))
    except _decode_errors():
        return out
    return out


def _read_indexed_metadata(
    stream, summary, name: str | None
) -> tuple[list[McapMetadata] | None, bool]:
    """Read metadata via footer `MetadataIndex`; returns `(records, complete)`."""
    from mcap.data_stream import ReadDataStream
    from mcap.opcode import Opcode
    from mcap.records import Metadata

    indexes = summary.metadata_indexes
    if any(
        i.offset < 0 or i.length < 9 or i.length > _MAX_RECORD_SIZE for i in indexes
    ) or (len({i.offset for i in indexes}) != len(indexes)):
        return None, False

    st = summary.statistics
    complete = st is not None and len(indexes) == st.metadata_count
    decode_errs: tuple[type[BaseException], ...] = (
        *_decode_errors(),
        ValueError,
        OverflowError,
    )
    records: list[McapMetadata] = []
    for idx in indexes:
        if name is not None and idx.name != name:
            continue
        try:
            stream.seek(idx.offset, io.SEEK_SET)
            raw = stream.read(idx.length)
            if len(raw) != idx.length or raw[0] != Opcode.METADATA:
                return None, False
            (body_len,) = struct.unpack_from("<Q", raw, 1)
            if 9 + body_len != idx.length:
                return None, False
            rec = Metadata.read(ReadDataStream(io.BytesIO(raw[9:])))
        except decode_errs:
            return None, False
        if rec.name != idx.name:
            return None, False
        records.append(McapMetadata(name=rec.name, metadata=dict(rec.metadata)))
    return records, complete


class _AutoRos2Decoder:
    """Best-effort `Ros2CdrDecoderFactory` decoding, cached per channel.

    `decode()` returns `(decoded, bundled)`, where `bundled` tells whether a
    bundled sensor decoder produced the full `decoded` dict.
    """

    def __init__(self) -> None:
        from datachain.lib.mcap_ros2 import Ros2CdrDecoderFactory

        self._factory = Ros2CdrDecoderFactory()
        self._decoders: dict[int, tuple[Callable[[bytes], Any] | None, bool]] = {}

    def _decoder(self, schema, channel) -> tuple[Callable[[bytes], Any] | None, bool]:
        try:
            return self._factory._resolve(channel.message_encoding, schema)
        except Exception:  # noqa: BLE001  # optional mcap_ros2 schema errors
            return None, False

    def decode(self, schema, channel, data: bytes) -> tuple[Any, bool]:
        if channel.message_encoding != "cdr" or schema is None:
            return None, False
        if channel.id not in self._decoders:
            self._decoders[channel.id] = self._decoder(schema, channel)
        decoder, bundled = self._decoders[channel.id]
        if decoder is None:
            return None, False
        try:
            return decoder(data), bundled
        except Exception:  # noqa: BLE001  # malformed payloads stay undecoded
            return None, False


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
    *,
    source: str = "",
    path: str = "",
) -> Iterator[tuple[Any, Any, Any]]:
    from mcap.records import Header

    it = _scan(stream, {}, {})
    if not isinstance(next(it, None), Header):
        raise FileError("MCAP file has no valid header", source, path)
    for item in it:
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
    source: str = "",
    path: str = "",
) -> Iterator[tuple[Any, Any, Any, Any]]:
    decoders: dict[int, Any] = {}
    pending: list[tuple[Any, Any, Any]] = []
    buffered_bytes = 0
    ordered = True
    dropped_buffer = False
    prev_time: int | None = None

    for row in _iter_matched_messages(
        stream, topics, start, end, source=source, path=path
    ):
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
            for schema, ch, msg in _iter_matched_messages(
                stream, topics, start, end, source=source, path=path
            ):
                yield _decode_message_row(decoder_factories, decoders, schema, ch, msg)
            return
        pending = list(
            _iter_matched_messages(stream, topics, start, end, source=source, path=path)
        )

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

        `topics=None` counts all topics; an empty sequence counts none.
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
        try:
            return self._read_summary()
        except _decode_errors():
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

    def _read_summary_from_start(self):
        from datachain.client.fileslice import FileSlice

        # Read the whole file, or the whole archive up to a member's end
        if not self.location:
            with self._open_read(cache=False) as f:
                return _reader(io.BytesIO(f.read())).get_summary()
        loc = self.location[0]
        with self._prefetch_target()._open_read(cache=False) as f:
            archive = io.BytesIO(f.read(loc["offset"] + loc["size"]))
        member = FileSlice(archive, loc["offset"], loc["size"], self.name)
        return _reader(member).get_summary()

    def metadata(
        self,
        name: str | None = None,
        *,
        allow_full_scan: bool = False,
    ) -> list[McapMetadata]:
        """Read native MCAP metadata records, optionally filtered by `name`.

        Uses the footer `MetadataIndex` without reading message chunks.
        Raises `FileError` if the file has no complete metadata index unless
        `allow_full_scan=True`, which scans the whole file (skipping message
        chunks).
        """
        with self._open_read(block_size=PARTIAL_READ_BLOCK_SIZE, cache=False) as f:
            if (s := _try_get_summary(f)) is not None:
                records, complete = _read_indexed_metadata(f, s, name)
                if records is not None and (
                    complete or (s.statistics is None and not allow_full_scan)
                ):
                    return records
        if not allow_full_scan:
            raise FileError(
                "MCAP file has no complete metadata index; "
                "pass allow_full_scan=True to scan the file for metadata",
                self.source,
                self.path,
            )
        with self._open_read(block_size=None, cache=True) as f:
            return _scan_metadata(f, name)

    def _is_local_or_cached(self) -> bool:
        return not self.location and (
            not self.source
            or self.source.startswith("file://")
            or (self._catalog is not None and self.get_local_path() is not None)
        )

    def messages(
        self,
        topics: str | Sequence[str] | None = None,
        start: int | None = None,
        end: int | None = None,
        decoder_factories: Sequence[Any] | None = (),
        *,
        allow_full_scan: bool = False,
    ) -> Iterator["McapMessage"]:
        """Yield messages in log-time order, logged in `[start, end)` nanoseconds.

        `topics=None` includes all topics; an empty sequence yields no messages.
        Only the chunks that may hold matching messages are read. With
        `allow_full_scan=True`, files without a complete summary fall back to
        reading the whole file from the start.

        `decoder_factories` sets how messages get `decoded`:

        - An empty sequence `()` (default): no eager decoding. Call
          `msg.to_joint_state()`, `msg.to_imu()`, `msg.to_image()`,
          `msg.to_diagnostics()`, or `msg.decode_ros2()` on demand.
        - `None`: ROS 2 CDR messages are decoded with `Ros2CdrDecoderFactory`,
          best effort; other messages, and messages it can't decode, have
          `decoded=None`.
        - Factories (e.g. `mcap_protobuf.decoder.DecoderFactory()`): every
          message is decoded by the first factory that handles it, raising
          `DecoderNotFoundError` if none does.
        """
        auto_decode = decoder_factories is None
        factories: Sequence[Any] = decoder_factories or ()
        window = start is not None or end is not None
        names = _topic_list(topics)
        block_size = PARTIAL_READ_BLOCK_SIZE if window else None
        with contextlib.ExitStack() as stack:
            f = stack.enter_context(self.open(block_size=block_size))
            use_scan = False
            seek_ok = False
            reader = None
            if allow_full_scan:
                s = _try_get_summary(f)
                st = s.statistics if s is not None else None
                chunk_indexes_ok = (
                    st is not None and st.chunk_count > 0 and _chunk_indexes_complete(s)
                )
                use_scan = not chunk_indexes_ok or _summary_from_footer(s, None) is None
                if f.seekable():
                    try:
                        f.seek(0, io.SEEK_SET)
                        seek_ok = True
                    except ValueError:
                        if f.tell():
                            stack.close()
                            f = stack.enter_context(self.open(block_size=block_size))
            else:
                reader = _reader(f, factories)
                if f.seekable():
                    s = reader.get_summary()
                    if (
                        s is not None
                        and s.chunk_indexes
                        and not _chunk_indexes_complete(s)
                    ):
                        raise FileError(
                            "MCAP file has incomplete chunk index",
                            self.source,
                            self.path,
                        )

            if use_scan:
                rows: Any = _scan_messages(
                    f,
                    names,
                    start,
                    end,
                    factories,
                    can_rewind=seek_ok and self._is_local_or_cached(),
                    source=self.source,
                    path=self.path,
                )
            else:
                if reader is None:
                    reader = _reader(f, factories)
                args = {"topics": names, "starting_at": start, "ending_before": end}
                rows = (
                    reader.iter_decoded_messages(**args)
                    if factories
                    else ((*row, None) for row in reader.iter_messages(**args))
                )

            auto = _AutoRos2Decoder() if auto_decode else None
            yield from self._yield_messages(rows, auto, mcap=self)

    @staticmethod
    def _yield_messages(
        rows: Iterable[tuple[Any, Any, Any, Any]],
        auto: "_AutoRos2Decoder | None",
        mcap: "McapFile | None" = None,
    ) -> Iterator["McapMessage"]:
        from datachain.lib.mcap_ros2 import extract_ros2_header, serialize_decoded_json

        last_log_time: int | None = None
        topic_counts: dict[str, int] = {}
        for schema, channel, msg, decoded in rows:
            if msg.log_time != last_log_time:
                last_log_time = msg.log_time
                topic_counts.clear()
            log_time_index = topic_counts.get(channel.topic, 0)
            topic_counts[channel.topic] = log_time_index + 1

            bundled = False
            if auto is not None:
                decoded, bundled = auto.decode(schema, channel, msg.data)
            decoded_json = ""
            header_stamp_ns: int | None = None
            frame_id = ""
            if decoded is not None:
                decoded_json = serialize_decoded_json(decoded)
                header_stamp_ns, frame_id = extract_ros2_header(decoded)
            message = McapMessage(
                topic=channel.topic,
                log_time=msg.log_time,
                publish_time=msg.publish_time,
                data=msg.data,
                message_encoding=channel.message_encoding,
                decoded_json=decoded_json,
                header_stamp_ns=header_stamp_ns,
                frame_id=frame_id,
                mcap=mcap,
                log_time_index=log_time_index,
                **_schema_fields(schema),
            )
            if bundled:
                message._ros2_decoded = decoded
            elif decoded is not None:
                message._decoded = decoded
            yield message


class McapMessage(DataModel):  # noqa: PLW1641
    """An MCAP message; times are in nanoseconds.

    By default `messages()` does not decode payloads (`decoder_factories=()`),
    so iterating/counting messages has zero decoding overhead; call
    `to_joint_state()`, `to_imu()`, `to_image()`, `to_diagnostics()`, or
    `decode_ros2()` on demand, or pass `decoder_factories=None` (best-effort
    ROS 2 CDR) / explicit `decoder_factories=[...]`. A decoded message keeps
    the saveable `decoded_json`, `header_stamp_ns` and `frame_id`; these stay
    empty (`""`, `None`, `""`) for messages that weren't decoded.

    Attributes:
        topic: Channel topic.
        log_time: Time the message was logged.
        publish_time: Time the message was published.
        data: Raw message bytes.
        message_encoding: Channel message encoding (e.g. `"cdr"`, `"json"`).
        schema_name: Schema name (e.g. `"sensor_msgs/msg/Imu"`), or `""`.
        schema_encoding: Schema encoding (e.g. `"ros2msg"`), or `""`.
        decoded_json: Decoded message as compact JSON, without byte buffers
            such as `Image.data`.
        header_stamp_ns: ROS 2 header stamp of the decoded message, or `None`
            if undecoded or missing.
        frame_id: ROS 2 header frame of the decoded message.
        mcap: Source MCAP file for lazy pixel reloading, or `None` if created
            without a backing file.
        log_time_index: Zero-based index among messages sharing
            `(topic, log_time)` within `mcap`.
    """

    topic: str
    log_time: int
    publish_time: int
    data: bytes
    message_encoding: str
    schema_name: str
    schema_encoding: str
    decoded_json: str = ""
    header_stamp_ns: int | None = None
    frame_id: str = ""
    mcap: McapFile | None = None
    log_time_index: int = 0
    _decoded: Any = PrivateAttr(default=None)
    _ros2_decoded: Any = PrivateAttr(default=None)
    _decoded_json_cache: tuple[str, Any] | None = PrivateAttr(default=None)

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other):
            return NotImplemented
        return self.__dict__ == other.__dict__

    @property
    def decoded(self) -> Any:
        """The decoded message, or `None` if it wasn't decoded.

        For non-bundled decoders (e.g. user-supplied `decoder_factories=[...]`
        or the `mcap-ros2-support` fallback), returns the decoder's live object
        as-is, preserving attribute access, byte buffers, and non-finite
        floats; after `.save()` / `read_dataset()`, falls back to the parsed
        `decoded_json` dict (without byte buffers and with non-finite floats as
        `None`).

        For the bundled ROS 2 CDR decoders (used by `decoder_factories=None`),
        returns the parsed `decoded_json` dict so results are identical before
        and after reload; call `decode_ros2()` or `to_image()` /
        `to_joint_state()` for full binary/float values.
        """
        if self._decoded is not None:
            return self._decoded
        if self.decoded_json:
            cache = self._decoded_json_cache
            if cache is None or cache[0] != self.decoded_json:
                cache = (self.decoded_json, json.loads(self.decoded_json))
                self._decoded_json_cache = cache
            return cache[1]
        return None

    def _bundled_ros2_decode(self, decoder: Callable[[bytes], Any], what: str) -> Any:
        """Decode `data` with a bundled decoder, reusing a cached full decode."""
        if self._ros2_decoded is not None:
            return self._ros2_decoded
        try:
            return decoder(self.data)
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"cannot decode {self.topic!r} message as {what}: {exc}"
            ) from exc

    def decode_ros2(self) -> Any:
        """Return the message decoded as ROS 2 CDR without mutating `self`.

        For a ROS 2 CDR message of a bundled sensor type, returns the full
        decode, including byte buffers (e.g. `Image.data`) and non-finite
        floats. Other messages return `decoded` if already decoded (e.g. from
        `decoded_json` or a custom decoder).

        Leaves `decoded`, `decoded_json`, `header_stamp_ns`, and `frame_id`
        unchanged. Raises `ValueError` if the message has no `decoded` and
        isn't a ROS 2 CDR message of a bundled sensor type, or if `data` is
        malformed.
        """
        from datachain.lib.mcap_ros2 import _bundled_ros_type

        ros_type = _bundled_ros_type(
            self.message_encoding, self.schema_encoding, self.schema_name
        )
        if ros_type is not None:
            return self._bundled_ros2_decode(ros_type.decode, "ROS 2 CDR")
        if (decoded := self.decoded) is not None:
            return decoded
        raise ValueError(
            f"cannot decode {self.topic!r} message: no ROS 2 CDR decoder for "
            f"encoding {self.message_encoding!r}, schema {self.schema_name!r} "
            f"({self.schema_encoding!r})"
        )

    def _decode_as(self, model: type[_M]) -> _M:
        from datachain.lib.mcap_ros2 import _bundled_ros_type, _typed_ros_type

        ros_type, convert = _typed_ros_type(model)
        bundled = _bundled_ros_type(
            self.message_encoding, self.schema_encoding, self.schema_name
        )
        if bundled is None or bundled.name != ros_type.name:
            raise ValueError(
                f"expected a CDR {ros_type.name} message on {self.topic!r}, got "
                f"encoding {self.message_encoding!r}, schema {self.schema_name!r} "
                f"({self.schema_encoding!r})"
            )
        decoded = self._bundled_ros2_decode(ros_type.decode, ros_type.name)
        try:
            return convert(decoded)
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"cannot decode {self.topic!r} message as {ros_type.name}: {exc}"
            ) from exc

    def to_joint_state(self) -> "RosJointState":
        """Convert a `sensor_msgs/msg/JointState` CDR message.

        Leaves the message's saved fields unchanged. Raises `ValueError`
        for other schemas or encodings, or malformed data.
        """
        from datachain.lib.mcap_ros2 import RosJointState

        return self._decode_as(RosJointState)

    def to_imu(self) -> "RosImu":
        """Convert a `sensor_msgs/msg/Imu` CDR message.

        Leaves the message's saved fields unchanged. Raises `ValueError`
        for other schemas or encodings, or malformed data.
        """
        from datachain.lib.mcap_ros2 import RosImu

        return self._decode_as(RosImu)

    def to_image(self) -> "RosImage":
        """Convert a `sensor_msgs/msg/Image` CDR message, with its pixel data.

        Populates the source MCAP pointer (`mcap`, `topic`, `log_time`,
        `message_index`) when available so `RosImage.to_rgb()` can lazily
        reload pixel bytes after `.map()`, `.gen()`, or `.save()`.
        Leaves the message's saved fields unchanged. Raises `ValueError`
        for other schemas or encodings, or malformed data.
        """
        from datachain.lib.mcap_ros2 import RosImage

        image = self._decode_as(RosImage)
        image.mcap = self.mcap
        image.topic = self.topic
        image.log_time = self.log_time
        image.message_index = self.log_time_index
        return image

    def to_diagnostics(self) -> "RosDiagnosticArray":
        """Convert a `diagnostic_msgs/msg/DiagnosticArray` CDR message.

        Leaves the message's saved fields unchanged. Raises `ValueError`
        for other schemas or encodings, or malformed data.
        """
        from datachain.lib.mcap_ros2 import RosDiagnosticArray

        return self._decode_as(RosDiagnosticArray)


class McapSlice(DataModel):
    """A `[start, end)` log-time window of an MCAP file, in nanoseconds.

    Attributes:
        mcap: The MCAP file.
        start: Window start, inclusive.
        end: Window end, exclusive.
        topics: Topics `messages()` returns by default; empty means all.
    """

    mcap: McapFile
    start: int
    end: int
    topics: list[str] = Field(default_factory=list)

    def messages(
        self,
        topics: str | Sequence[str] | None = None,
        decoder_factories: Sequence[Any] | None = (),
        *,
        allow_full_scan: bool = False,
    ) -> Iterator[McapMessage]:
        """Yield the window's messages, of `topics` or else of `self.topics`.

        `decoder_factories` works as in `McapFile.messages()`: by default `()`
        skips eager decoding (use `to_joint_state()`/`decode_ros2()` on demand
        or pass `decoder_factories=None` for best-effort ROS 2 auto-decode).
        With `allow_full_scan=True`, files without a complete summary fall back
        to reading the whole file from the start.
        """
        if topics is None:
            topics = self.topics or None
        return self.mcap.messages(
            topics,
            self.start,
            self.end,
            decoder_factories,
            allow_full_scan=allow_full_scan,
        )

    def windows(self, duration: float) -> Iterator["McapSlice"]:
        """Yield `duration`-second windows covering this `[start, end)` slice."""
        step = _duration_ns(duration)
        if not (
            _MIN_INT64 <= self.start <= _MAX_INT64
            and _MIN_INT64 <= self.end <= _MAX_INT64
        ):
            raise ValueError("slice start and end must be within signed int64 range")

        def _iter() -> Iterator["McapSlice"]:
            for start in range(self.start, self.end, step):
                yield McapSlice(
                    mcap=self.mcap,
                    start=start,
                    end=min(start + step, self.end),
                    topics=list(self.topics),
                )

        return _iter()
