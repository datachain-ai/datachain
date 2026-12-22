import os
from collections.abc import Sequence
from functools import reduce
from typing import TYPE_CHECKING, Any, Literal

from datachain.query import Session

from .utils import configure_file_delta, normalize_reader_paths, validate_output_column

if TYPE_CHECKING:
    from datachain.dataset import StorageURI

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


def _filter_tfrecord_files(
    chain: "DataChain",
    uris: list[str],
    recursive: bool | None,
) -> "DataChain":
    from datachain.client import Client
    from datachain.lib.listing import names_object

    from .datachain import C
    from .storage_pattern import _glob, _segments, storage_sources

    catalog = chain.session.catalog
    has_directories = False
    explicit_files: list[tuple[StorageURI, str]] = []
    explicit_globs: list[tuple[StorageURI, str, tuple[str, ...]]] = []

    for base, patterns in storage_sources(uris, recursive):
        source, rel_path = Client.parse_url(base)
        if patterns:
            file_patterns = tuple(
                pat for pat in patterns if _segments(pat)[-1] not in ("*", "**")
            )
            if len(file_patterns) < len(patterns):
                has_directories = True
            if file_patterns:
                explicit_globs.append((source, rel_path, file_patterns))
            continue
        client_cfg = catalog.source_client_configs.get(source, catalog.client_config)
        client = Client.get_client(base, catalog.cache, **client_cfg)
        if names_object(client, base):
            explicit_files.append((source, rel_path))
        else:
            has_directories = True

    if not has_directories:
        return chain

    p = C("file.path")
    preds: list[Any] = [p.glob(pattern) for pattern in _TFRECORD_GLOBS]
    for source, rel_path in explicit_files:
        preds.append((C("file.source") == source) & (p == rel_path))
    for source, prefix, patterns in explicit_globs:
        prefix_head = f"{prefix.rstrip('/')}/" if prefix else ""
        for pat in patterns:
            glob_pat = prefix_head + _glob(_segments(pat))
            preds.append((C("file.source") == source) & p.glob(glob_pat))
    return chain.filter(reduce(lambda a, b: a | b, preds))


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
    (`steps/*`) and `tf.train.SequenceExample` (`feature_lists`) encodings, and
    verifies masked CRC32C checksums on both length headers and payloads.
    Indexing scans each TFRecord shard once to extract episode metadata and
    record each episode's byte offset so `RldsEpisode.read_steps()` can perform
    lazy random-access reads on demand (note: gzip-compressed shards decompress
    sequentially from byte 0 on each seek).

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
    chain = _filter_tfrecord_files(chain, uris, kwargs.get("recursive", True))

    configure_file_delta(
        chain, storage_uri, (column, compression, missing), f"{column}.file.", kwargs
    )

    gen = RldsGenerator(compression=compression, missing=missing)
    return chain.gen(gen, params="file", output={column: RldsEpisode})
