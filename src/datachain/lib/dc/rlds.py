import hashlib
import os
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import attrs

from datachain.query import Session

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
_TFRECORD_BRACE = "{" + ",".join(_TFRECORD_GLOBS) + "}"


def _validate_output_column(column: Any) -> str:
    if (
        not isinstance(column, str)
        or not column
        or not column.isidentifier()
        or column == "sys"
    ):
        raise ValueError(f"Invalid column name: {column!r}")
    return column


def _normalize_reader_paths(
    path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    what: str,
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
        if isinstance(p, (bytes, bytearray)) or not isinstance(p, (str, os.PathLike)):
            raise TypeError("path entries must be strings or PathLike objects")
        uri = os.fspath(p)
        if not isinstance(uri, str):
            raise TypeError("path entries must resolve to string paths")
        uris.append(uri)
    if not uris:
        raise ValueError(f"At least one {what} path is required")
    return uris


def _map_delta_key(key: str, prefix: str) -> str:
    if key == "file":
        return prefix.rstrip(".")
    if key.startswith("file."):
        return prefix + key.removeprefix("file.")
    return key


def _configure_file_delta(
    chain: "DataChain",
    storage_uri: str | list[str],
    options: tuple,
    prefix: str,
    kwargs: Mapping[str, Any],
) -> None:
    if not kwargs.get("delta"):
        return
    from .storage_pattern import storage_sources

    uris = storage_uri if isinstance(storage_uri, list) else [storage_uri]
    recursive = kwargs.get("recursive", True)
    selection = (tuple(storage_sources(uris, recursive)), bool(recursive))
    params_hash = hashlib.sha256(
        repr((*options, selection)).encode("utf-8")
    ).hexdigest()
    delta_result_on = kwargs.get("delta_result_on")
    for src in chain._query.delta_sources():
        if (spec := src.delta_spec) is not None:
            updates: dict[str, Any] = {"params_hash": params_hash}
            if delta_result_on is None and spec.right_on is None:
                updates["right_on"] = (
                    _map_delta_key(spec.on, prefix)
                    if isinstance(spec.on, str)
                    else tuple(_map_delta_key(k, prefix) for k in spec.on)
                )
            src.delta_spec = attrs.evolve(spec, **updates)


def _rewrite_directory_uris(
    uris: list[str],
    recursive: bool | None,
    *,
    is_object: Callable[[str], bool] | None = None,
) -> list[str]:
    """Rewrite directory URIs and directory globs to TFRecord globs.

    Preserves brace alternatives sharing a base as a single brace expression so
    ``read_storage()`` evaluates them in one listing pass instead of
    ``UNION ALL``. When ``is_object`` is provided, bare URIs (no trailing ``/``
    and no glob wildcards) that do not name a single object are rewritten to
    TFRecord directory globs before listing.
    """
    from .storage_pattern import _segments, storage_sources

    rewritten: list[str] = []
    recursive_prefix = "**/" if recursive else ""

    for base, patterns in storage_sources(uris, recursive):
        if patterns:
            rewritten_pats: list[str] = []
            for pat in patterns:
                last = _segments(pat)[-1]
                if last == "**":
                    rewritten_pats.append(f"{pat}/{_TFRECORD_BRACE}")
                elif last == "*":
                    rewritten_pats.append(f"{pat[:-1]}{_TFRECORD_BRACE}")
                else:
                    rewritten_pats.append(pat)
            if len(rewritten_pats) == 1:
                rewritten.append(f"{base}{rewritten_pats[0]}")
            else:
                rewritten.append(f"{base}{{{','.join(rewritten_pats)}}}")
        elif base.endswith("/"):
            rewritten.append(f"{base}{recursive_prefix}{_TFRECORD_BRACE}")
        elif is_object is not None and not is_object(base):
            rewritten.append(f"{base}/{recursive_prefix}{_TFRECORD_BRACE}")
        else:
            rewritten.append(base)

    return rewritten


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
    _validate_output_column(column)
    if kwargs.get("versions") == "all":
        raise ValueError("versions='all' is not supported by read_rlds()")

    storage_uri = _normalize_reader_paths(path, "RLDS TFRecord")
    uris = [storage_uri] if isinstance(storage_uri, str) else storage_uri
    recursive = kwargs.get("recursive", True)

    resolved_session: Session | None = None
    resolved_client_config: dict[str, Any] = {}

    def _is_object(uri: str) -> bool:
        nonlocal resolved_session, resolved_client_config
        if resolved_session is None:
            from datachain.lib.storage_config import client_configs, session_for

            from .storage import _normalize_versions

            versions = _normalize_versions(kwargs.get("versions", True))
            in_memory = kwargs.get("in_memory", False)
            session_config, resolved_client_config = client_configs(
                uris,
                session,
                kwargs.get("anon"),
                kwargs.get("client_config"),
                bool(versions),
                in_memory,
            )
            resolved_session = session_for(session, session_config, in_memory)

        from datachain.client import Client
        from datachain.lib.listing import names_object

        client = Client.get_client(
            uri, resolved_session.catalog.cache, **resolved_client_config
        )
        return names_object(client, uri)

    rewritten_uris = _rewrite_directory_uris(uris, recursive, is_object=_is_object)

    chain = read_storage(
        rewritten_uris if len(rewritten_uris) > 1 else rewritten_uris[0],
        session=session,
        settings=settings,
        **kwargs,
    )

    _configure_file_delta(
        chain, storage_uri, (column, compression, missing), f"{column}.file.", kwargs
    )

    gen = RldsGenerator(compression=compression, missing=missing)
    return chain.gen(gen, params="file", output={column: RldsEpisode})
