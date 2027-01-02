import hashlib
import logging
import os
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any, Literal

import attrs

from datachain.lib.file import File
from datachain.lib.udf import Generator
from datachain.query import Session

if TYPE_CHECKING:
    from datachain.lib.mcap import McapSummary

    from .datachain import DataChain

logger = logging.getLogger("datachain")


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


def _configure_mcap_delta(
    chain: "DataChain",
    options: tuple,
    step: int | None,
    delta_result_on: Any,
) -> None:
    params_hash = hashlib.sha256(repr(options).encode("utf-8")).hexdigest()
    prefix = "mcap.mcap." if step is not None else "mcap."
    map_result_on = delta_result_on is None
    for src in chain._query.delta_sources():
        if (spec := src.delta_spec) is not None:
            updates: dict[str, Any] = {"params_hash": params_hash}
            if map_result_on and spec.right_on is None:
                updates["right_on"] = _map_delta_result_on(spec.on, prefix)
            src.delta_spec = attrs.evolve(spec, **updates)


def _mcap_row_generator(
    topics: list[str] | None,
    step: int | None,
    allow_full_scan: bool,
    missing: Literal["raise", "keep", "skip"],
):
    from datachain.lib.mcap import _MAX_INT64, McapFile, McapSlice

    def rows(file: File) -> Iterator[Any]:
        mcap = McapFile(**file.model_dump())
        mcap._set_stream(file._catalog, caching_enabled=file._caching_enabled)
        summary: McapSummary | None = (
            mcap.summary(topics, allow_missing=False, allow_full_scan=allow_full_scan)
            if missing == "raise"
            else mcap.summary(
                topics, allow_missing=True, allow_full_scan=allow_full_scan
            )
        )
        if summary is None:
            if missing == "skip":
                logger.warning(
                    "Skipping MCAP file '%s/%s': no complete summary",
                    file.source,
                    file.path,
                )
                return
            if step is None:
                yield mcap, None
            return
        if step is None:
            yield mcap, summary
        elif summary.messages:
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

    return rows


def read_mcap(
    path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    topics: str | Sequence[str] | None = None,
    duration: float | None = None,
    session: Session | None = None,
    settings: dict | None = None,
    *,
    allow_full_scan: bool = False,
    missing: Literal["raise", "keep", "skip"] = "raise",
    **kwargs: Any,
) -> "DataChain":
    """Generate a chain from MCAP robotics logs (ROS 2, Foxglove), `*.mcap` files.

    By default (`duration=None`), it emits one row per file: `mcap` (`McapFile`)
    and `summary` (`McapSummary`, or `McapSummary | None` when `missing="keep"`),
    read from each file's footer summary only. With `duration`, it emits one
    `mcap` (`McapSlice`) row per `duration` seconds of log time, starting at
    each file's first message.

    `missing` controls files without a complete summary (e.g. unfinalized,
    written without statistics/channels, or corrupt) unless
    `allow_full_scan=True` finds a valid MCAP header:

    - `"raise"` (default): raise `FileError`.
    - `"keep"`: keep rows with `summary=None` (file mode only; raises
      `ValueError` when `duration` is set).
    - `"skip"`: omit those files with a warning.

    Under `delta=True`, unchanged files are skipped when the input selection,
    `topics`, `duration`, `allow_full_scan`, and `missing` stay the same;
    changing any of them triggers a full recompute instead of mixing
    incompatible rows.

    Parameters:
        path: Storage path(s) or URI(s), e.g. `s3://bucket/logs/`. Supports globs.
        topics: Topics the summary counts and slice `messages()` return.
            `None` includes all topics; an empty sequence matches no topics.
            Files with no messages on these topics give no slices.
        duration: Slice length in seconds. Slice `start` and `end` are log times
            in nanoseconds.
        session: Session to use for the chain.
        settings: Settings to use for the chain.
        allow_full_scan: If `True`, read the whole file when an MCAP has no
            complete footer summary section. Pass `allow_full_scan=True` to
            `.messages()` or `.metadata()` as well when reading unfinalized logs.
        missing: How to handle MCAP files without a complete summary:
            `"raise"` (default), `"keep"` (file mode only), or `"skip"`.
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
        McapFile,
        McapSlice,
        McapSummary,
        _canonical_topics,
        _duration_ns,
    )

    from .datachain import C
    from .storage import read_storage
    from .storage_pattern import storage_sources

    if missing not in ("raise", "keep", "skip"):
        raise ValueError(f"missing must be 'raise', 'keep', or 'skip', got {missing!r}")
    step = None if duration is None else _duration_ns(duration)
    if step is not None and missing == "keep":
        raise ValueError(
            "missing='keep' is not supported when duration is set; "
            "use missing='skip' or allow_full_scan=True"
        )
    if kwargs.get("versions") == "all":
        raise ValueError("versions='all' is not supported by read_mcap()")

    storage_uri = _normalize_mcap_paths(path)
    topics = _canonical_topics(topics)
    chain = read_storage(storage_uri, session=session, settings=settings, **kwargs)
    chain = chain.filter(C("file.path").glob("*.mcap"))

    options = (topics, step, bool(allow_full_scan), missing)
    if kwargs.get("delta"):
        uris = storage_uri if isinstance(storage_uri, list) else [storage_uri]
        recursive = kwargs.get("recursive", True)
        selection = (tuple(storage_sources(uris, recursive)), bool(recursive))
        _configure_mcap_delta(
            chain, (*options, selection), step, kwargs.get("delta_result_on")
        )

    output: dict[str, Any]
    if step is not None:
        output = {"mcap": McapSlice}
    elif missing == "keep":
        output = {"mcap": McapFile, "summary": McapSummary | None}
    else:
        output = {"mcap": McapFile, "summary": McapSummary}
    rows = _mcap_row_generator(topics, step, allow_full_scan, missing)
    return chain.gen(_SummaryOnly(rows, options=options), output=output)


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
