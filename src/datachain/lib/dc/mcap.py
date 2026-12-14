import hashlib
import os
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

import attrs

from datachain.lib.file import File
from datachain.lib.udf import Generator
from datachain.query import Session

if TYPE_CHECKING:
    from .datachain import DataChain


def _map_delta_key(key: str, prefix: str) -> str:
    if key == "file":
        return prefix.rstrip(".")
    if key.startswith("file."):
        return prefix + key.removeprefix("file.")
    return key


def _map_delta_result_on(on: str | Sequence[str], prefix: str) -> str | tuple[str, ...]:
    if isinstance(on, str):
        return _map_delta_key(on, prefix)
    return tuple(_map_delta_key(k, prefix) for k in on)


def _normalize_mcap_paths(
    path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
) -> str | list[str]:
    if isinstance(path, (bytes, bytearray)):
        raise TypeError("path must be a string, PathLike, or sequence of paths")
    if isinstance(path, (str, os.PathLike)):
        uri = os.fspath(path)
        if not isinstance(uri, str):
            raise TypeError("path must resolve to a string path")
        return uri
    uris: list[str] = []
    for p in path:
        if isinstance(p, (bytes, bytearray)):
            raise TypeError("path entries must be strings or PathLike objects")
        uri = os.fspath(p)
        if not isinstance(uri, str):
            raise TypeError("path entries must resolve to string paths")
        uris.append(uri)
    if not uris:
        raise ValueError("At least one MCAP path is required")
    return uris


def read_mcap(
    path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    topics: str | Sequence[str] | None = None,
    duration: float | None = None,
    session: Session | None = None,
    settings: dict | None = None,
    *,
    allow_full_scan: bool = False,
    **kwargs: Any,
) -> "DataChain":
    """Generate a chain from MCAP robotics logs (ROS 2, Foxglove), `*.mcap` files.

    By default it emits one row per file: `mcap` (`McapFile`) and `summary`
    (`McapSummary | None`), read from each file's footer summary only. In this
    mode, files without a complete summary (e.g. unfinalized, written without
    statistics/channels, or corrupt) stay in the chain with `summary=None`
    unless `allow_full_scan=True` finds a valid MCAP header. With `duration`, it
    emits one `mcap` (`McapSlice`) row per `duration` seconds of log time,
    starting at each file's first message; files without a usable summary yield
    no slices.

    Under `delta=True`, changing `topics`, `allow_full_scan`, or a positive
    `duration` only affects new or changed files. Switching between per-file
    mode (`duration=None`) and window mode (`duration=...`) changes the output
    schema and delta key; rebuild without `delta` or save to a new dataset name.

    Parameters:
        path: Storage path(s) or URI(s), e.g. `s3://bucket/logs/`. Supports globs.
        topics: Topics the summary counts and slice `messages()` return.
            Files with no messages on these topics give no slices.
        duration: Slice length in seconds. Slice `start` and `end` are log times
            in nanoseconds.
        session: Session to use for the chain.
        settings: Settings to use for the chain.
        allow_full_scan: If `True`, read the whole file when an MCAP has no
            complete footer summary section. Pass `allow_full_scan=True` to
            `.messages()` or `.metadata()` as well when reading unfinalized logs.
        kwargs: Parameters to pass to `read_storage` (e.g. `anon=True`,
            `update=True`, `delta=True`; `versions="all"` is not supported).

    Example:
        ```py
        import datachain as dc

        chain = dc.read_mcap("s3://bucket/logs/", topics="/joint_states", duration=10)
        for (window,) in chain.limit(1).to_iter("mcap"):
            for msg in window.messages():
                print(msg.topic, msg.log_time, len(msg.data))
        ```
    """
    from datachain.lib.mcap import (
        _MAX_INT64,
        McapFile,
        McapSlice,
        McapSummary,
        _duration_ns,
        _topic_list,
    )

    from .datachain import C
    from .storage import read_storage

    step = None if duration is None else _duration_ns(duration)
    if kwargs.get("versions") == "all":
        raise ValueError("versions='all' is not supported by read_mcap()")

    storage_uri = _normalize_mcap_paths(path)
    topics = _topic_list(topics)
    chain = read_storage(storage_uri, session=session, settings=settings, **kwargs)
    chain = chain.filter(C("file.path").glob("*.mcap"))

    if kwargs.get("delta") and kwargs.get("delta_result_on") is None:
        prefix = "mcap.mcap." if step is not None else "mcap."
        for src in chain._query.delta_sources():
            if (spec := src.delta_spec) is not None and spec.right_on is None:
                src.delta_spec = attrs.evolve(
                    spec, right_on=_map_delta_result_on(spec.on, prefix)
                )

    def rows(file: File) -> Iterator[Any]:
        mcap = McapFile(**file.model_dump())
        mcap._set_stream(file._catalog, caching_enabled=file._caching_enabled)
        summary = mcap.summary(
            topics, allow_missing=True, allow_full_scan=allow_full_scan
        )
        if step is None:
            yield mcap, summary
        elif summary is not None and summary.messages:
            if summary.end >= _MAX_INT64:
                raise ValueError(
                    f"Cannot slice MCAP {file.path!r} with timestamp at INT64_MAX "
                    "into exclusive [start, end) windows"
                )
            for start in range(summary.start, summary.end + 1, step):
                yield McapSlice(
                    mcap=mcap,
                    start=start,
                    end=min(start + step, _MAX_INT64),
                    topics=topics or [],
                )

    output: dict[str, Any] = (
        {"mcap": McapSlice}
        if step
        else {"mcap": McapFile, "summary": McapSummary | None}
    )
    return chain.gen(
        _SummaryOnly(rows, options=(topics, step, allow_full_scan)), output=output
    )


class _SummaryOnly(Generator):
    """Reads only each file's summary section, so files aren't prefetched."""

    prefetch_max_size = 0

    def __init__(self, rows, options: tuple):
        super().__init__()
        self.process = rows  # type: ignore[method-assign]
        self.options = repr(options)

    def hash(self, include_body: bool = True) -> str:
        # `rows` closes over the options, which UDF hashing doesn't see
        base = super().hash(include_body)
        return hashlib.sha256((base + self.options).encode()).hexdigest()
