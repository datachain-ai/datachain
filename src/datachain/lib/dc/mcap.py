import logging
import os
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any, Literal

from datachain.lib.file import File
from datachain.query import Session

from .utils import _OptionsGenerator, configure_file_delta, normalize_reader_paths

if TYPE_CHECKING:
    from datachain.lib.mcap import McapSummary

    from .datachain import DataChain

logger = logging.getLogger("datachain")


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

    storage_uri = normalize_reader_paths(path, "MCAP")
    topics = _canonical_topics(topics)
    chain = read_storage(storage_uri, session=session, settings=settings, **kwargs)
    chain = chain.filter(C("file.path").glob("*.mcap"))

    options = (topics, step, bool(allow_full_scan), missing)
    prefix = "mcap.mcap." if step is not None else "mcap."
    configure_file_delta(chain, storage_uri, options, prefix, kwargs)

    output: dict[str, Any]
    if step is not None:
        output = {"mcap": McapSlice}
    elif missing == "keep":
        output = {"mcap": McapFile, "summary": McapSummary | None}
    else:
        output = {"mcap": McapFile, "summary": McapSummary}
    rows = _mcap_row_generator(topics, step, allow_full_scan, missing)
    return chain.gen(_OptionsGenerator(rows, options=options), output=output)
