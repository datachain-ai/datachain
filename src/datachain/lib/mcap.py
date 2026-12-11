import io
from collections.abc import Iterator, Sequence
from typing import Any

from pydantic import Field, PrivateAttr

from datachain.lib.data_model import DataModel
from datachain.lib.file import PARTIAL_READ_BLOCK_SIZE, File, FileError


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
        stream.seek(-tail_size, io.SEEK_END)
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


class McapFile(File):
    """`File` holding an MCAP robotics log (ROS 2, Foxglove)."""

    def summary(self, topics: str | Sequence[str] | None = None) -> McapSummary:
        """Read the summary section only, optionally counting just `topics`."""
        topics = _topic_list(topics)
        s = self._read_summary()
        st = s and s.statistics
        if st is None or (st.channel_count, st.schema_count) != (
            len(s.channels),
            len(s.schemas),
        ):
            raise FileError("MCAP file has no complete summary", self.source, self.path)
        counts = st.channel_message_counts
        channels = [
            McapTopic(
                topic=ch.topic,
                messages=counts.get(ch.id, 0),
                message_encoding=ch.message_encoding,
                **_schema_fields(s.schemas.get(ch.schema_id)),
            )
            for ch in s.channels.values()
            if topics is None or ch.topic in topics
        ]
        start, end = st.message_start_time, st.message_end_time
        return McapSummary(
            topics=channels,
            messages=sum(t.messages for t in channels),
            start=start,
            end=end,
            duration=(end - start) / 1e9,
        )

    def _read_summary(self):
        try:
            with self._open_read(block_size=0, cache=False) as f:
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

    def messages(
        self,
        topics: str | Sequence[str] | None = None,
        start: int | None = None,
        end: int | None = None,
        decoder_factories: Sequence[Any] = (),
    ) -> Iterator[McapMessage]:
        """Yield messages in log-time order, logged in `[start, end)` nanoseconds.

        Only the chunks that may hold matching messages are read. With
        `decoder_factories` (e.g. `mcap_protobuf.decoder.DecoderFactory()`), each
        message also carries its `decoded` object.
        """
        window = start is not None or end is not None
        with self.open(block_size=PARTIAL_READ_BLOCK_SIZE if window else None) as f:
            reader = _reader(f, decoder_factories)
            names = _topic_list(topics)
            args = {"topics": names, "starting_at": start, "ending_before": end}
            rows = (
                reader.iter_decoded_messages(**args)
                if decoder_factories
                else reader.iter_messages(**args)
            )
            for row in rows:
                schema, channel, msg = row[0], row[1], row[2]
                message = McapMessage(
                    topic=channel.topic,
                    log_time=msg.log_time,
                    publish_time=msg.publish_time,
                    data=msg.data,
                    message_encoding=channel.message_encoding,
                    **_schema_fields(schema),
                )
                if decoder_factories and row[3] is not None:
                    message._decoded = row[3]
                yield message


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
        decoder_factories: Sequence[Any] = (),
    ) -> Iterator[McapMessage]:
        """Yield the window's messages, of `topics` or else of `self.topics`."""
        if topics is None:
            topics = self.topics or None
        return self.mcap.messages(topics, self.start, self.end, decoder_factories)
