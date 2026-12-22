import glob
import os
from collections.abc import Sequence
from functools import reduce
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import unquote, urlparse

from datachain.query import Session

from .utils import configure_file_delta, normalize_reader_paths, validate_output_column

if TYPE_CHECKING:
    from .datachain import DataChain

_TFRECORD_GLOBS = (
    "*.tfrecord",
    "*.tfrecord.gz",
    "*.tfrecord-*[0-9]",
    "*.tfrecord-*.gz",
    "*.tfrecords",
    "*.tfrecords.gz",
    "*.tfrecords-*[0-9]",
    "*.tfrecords-*.gz",
)


def _local_file_path(uri: str) -> str | None:
    if "://" not in uri:
        return uri if os.path.isfile(uri) else None
    parsed = urlparse(uri)
    if parsed.scheme == "file":
        local_path = unquote(parsed.path)
        return local_path if os.path.isfile(local_path) else None
    return None


def read_rlds(
    path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    column: str = "episode",
    *,
    compression: Literal["auto", "none", "gzip"] = "auto",
    missing: Literal["raise", "keep", "skip"] = "raise",
    session: Session | None = None,
    settings: dict | None = None,
    **kwargs: Any,
) -> "DataChain":
    """Generate a chain with one `RldsEpisode` row per episode in RLDS TFRecord shards.

    Reads TensorFlow TFRecord files (DROID, OXE, Bridge, TFDS) in pure Python
    with zero TensorFlow dependency. Supports both flattened `tf.train.Example`
    (`steps/*`) and `tf.train.SequenceExample` (`feature_lists`) encodings,
    verifies masked CRC32C checksums on both length headers and payloads, and
    records byte offsets so `RldsEpisode.read_steps()` seeks directly to each
    episode on demand (note: gzip-compressed shards decompress sequentially
    from byte 0 on each seek).

    Under `delta=True`, unchanged shards are skipped when the input selection,
    `column`, `compression`, and `missing` stay the same; changing any of them
    triggers a full recompute.

    Parameters:
        path: Storage path(s) or URI(s) containing TFRecord shards (e.g.
            `"s3://bucket/droid/"` or `"data/train.tfrecord-00000-of-00032"`).
            Supports glob patterns.
        column: Output signal name for the `RldsEpisode` column. Defaults to
            `"episode"`.
        compression: TFRecord compression mode: `"auto"` (default, detects
            `.gz` suffix), `"none"`, or `"gzip"`.
        missing: How to handle corrupt or truncated TFRecords:
            `"raise"` (default) raises `FileError`; `"keep"` keeps an episode
            row with diagnostics in `issues`; `"skip"` omits the corrupt record
            with a warning.
        session: Session to use for the chain.
        settings: Settings to use for the chain.
        kwargs: Storage options forwarded to `read_storage` (e.g. `anon=True`,
            `update=True`, `delta=True`, `in_memory=True`; `versions="all"` is
            not supported).

    Example:
        ```py
        import datachain as dc

        chain = dc.read_rlds("s3://bucket/droid_100/", anon=True)
        long_eps = chain.filter(dc.C("episode.num_steps") > 50)
        for (ep,) in long_eps.limit(1).to_iter("episode"):
            steps = ep.read_steps(columns=["action", "reward", "observation/state"])
        ```
    """
    from datachain.lib.rlds import RldsEpisode, RldsGenerator

    from .datachain import C
    from .storage import read_storage

    if compression not in ("auto", "none", "gzip"):
        raise ValueError(
            f"compression must be 'auto', 'none', or 'gzip', got {compression!r}"
        )
    if missing not in ("raise", "keep", "skip"):
        raise ValueError(f"missing must be 'raise', 'keep', or 'skip', got {missing!r}")
    validate_output_column(column)
    if kwargs.get("versions") == "all":
        raise ValueError("versions='all' is not supported by read_rlds()")

    storage_uri = normalize_reader_paths(path, "RLDS TFRecord")
    chain = read_storage(storage_uri, session=session, settings=settings, **kwargs)

    uris = [storage_uri] if isinstance(storage_uri, str) else storage_uri
    local_files = [_local_file_path(u) for u in uris]
    if not all(
        glob.has_magic(u) or lp is not None
        for u, lp in zip(uris, local_files, strict=True)
    ):
        p = C("file.path")
        preds = [p.glob(pattern) for pattern in _TFRECORD_GLOBS]
        for lp in local_files:
            if lp is not None:
                fname = os.path.basename(lp)
                preds.append(p == fname)
                preds.append(p.glob(f"*/{fname}"))
        chain = chain.filter(reduce(lambda a, b: a | b, preds))

    configure_file_delta(
        chain, storage_uri, (column, compression, missing), f"{column}.file.", kwargs
    )

    gen = RldsGenerator(compression=compression, missing=missing)
    return chain.gen(gen, params="file", output={column: RldsEpisode})
