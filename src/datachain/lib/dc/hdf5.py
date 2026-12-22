import hashlib
import logging
import os
from collections.abc import Iterator, Mapping, Sequence
from functools import reduce
from typing import TYPE_CHECKING, Any, Literal

import attrs

from datachain.lib.file import File, FileError
from datachain.lib.udf import Generator
from datachain.query import Session

if TYPE_CHECKING:
    from datachain.lib.hdf5 import Hdf5Episode

    from .datachain import DataChain

logger = logging.getLogger("datachain")


def _validate_output_column(column: Any) -> str:
    if (
        not isinstance(column, str)
        or not column
        or not column.isidentifier()
        or column == "sys"
    ):
        raise ValueError(f"Invalid column name: {column!r}")
    return column


def _normalize_hdf5_paths(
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
        if isinstance(p, (bytes, bytearray)) or not isinstance(p, (str, os.PathLike)):
            raise TypeError("path entries must be strings or PathLike objects")
        uri = os.fspath(p)
        if not isinstance(uri, str):
            raise TypeError("path entries must resolve to string paths")
        uris.append(uri)
    if not uris:
        raise ValueError("At least one HDF5 path is required")
    return uris


def _map_delta_key(key: str, prefix: str) -> str:
    if key == "file":
        return prefix.rstrip(".")
    if key.startswith("file."):
        return prefix + key.removeprefix("file.")
    return key


def _configure_hdf5_delta(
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


class _OptionsGenerator(Generator):
    """Zero-prefetch Generator wrapping a row closure and hashing its options."""

    prefetch_max_size = 0

    def __init__(self, rows, options: tuple):
        super().__init__()
        self.process = rows  # type: ignore[method-assign]
        self.options = repr(options)

    def hash(self, include_body: bool = True) -> str:
        base = super().hash(include_body)
        return hashlib.sha256((base + self.options).encode()).hexdigest()


def _hdf5_row_generator(
    profile: Literal["auto", "aloha", "robomimic", "isaac_lab", "generic"],
    episode_group: str | None,
    missing: Literal["raise", "keep", "skip"],
):
    from datachain.lib.hdf5 import (
        Hdf5Episode,
        Hdf5FormatError,
        Hdf5LayoutError,
        _episode_uid,
        read_episodes,
    )

    def rows(file: File) -> Iterator["Hdf5Episode"]:
        try:
            episodes = read_episodes(file, profile, episode_group, missing=missing)
        except Hdf5FormatError as exc:
            if missing == "raise":
                raise
            resolved, issue = profile, f"corrupt_hdf5: {exc.message}"
        except Hdf5LayoutError as exc:
            if missing == "raise":
                raise FileError(str(exc), file.source, file.path) from exc
            resolved, issue = exc.profile, f"{exc.kind}: {exc}"
        else:
            yield from episodes
            return
        if missing == "skip":
            logger.warning(
                "Skipping HDF5 file '%s/%s': %s", file.source, file.path, issue
            )
            return
        yield Hdf5Episode(
            uid=_episode_uid(file), file=file, profile=resolved, issues=[issue]
        )

    return rows


def read_hdf5(
    path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    *,
    profile: Literal["auto", "aloha", "robomimic", "isaac_lab", "generic"] = "auto",
    episode_group: str | None = None,
    column: str = "episode",
    missing: Literal["raise", "keep", "skip"] = "raise",
    session: Session | None = None,
    settings: dict | None = None,
    **kwargs: Any,
) -> "DataChain":
    """Generate a chain of robotics episodes from HDF5 files (`*.h5`, `*.hdf5`).

    Requires `pip install 'datachain[hdf5]'`.

    Emits one `Hdf5Episode` row per episode. Only metadata (dataset paths,
    shapes, dtypes, attributes, and the number of steps) is stored; dataset
    values are read lazily with `Hdf5Episode.read_dataset()`, which opens the
    file read-only for each call, so episodes are safe to use from forked
    worker processes.

    Profiles describe where episodes live in a file:

    - `"aloha"`: one episode per file at `/` (`observations/*`, `action`).
    - `"robomimic"`: one episode per `/data/<demo>` group (`obs/*`, `actions`,
      `rewards`, `dones`); `/data` attributes such as `env_args` are merged
      into each episode's attributes.
    - `"isaac_lab"`: one episode per `/data/<demo>` group (`actions`, `obs/*`,
      `initial_state/*`, `states/*`), with the same attribute merging.
    - `"generic"`: one episode at `/` with every dataset, or, with
      `episode_group`, one episode per subgroup of that group (or the group
      itself when it holds datasets but no subgroups).
    - `"auto"` (default): detect the profile per file; `generic` when
      `episode_group` is set.

    Episode groups are ordered naturally (`demo_2` before `demo_10`).

    `missing` controls files that cannot be read as HDF5 (e.g. corrupt or
    truncated) and files without the expected episode group:

    - `"raise"` (default): raise `FileError`.
    - `"keep"`: keep one episode row per such file with no datasets and the
      problem recorded in `issues`.
    - `"skip"`: omit those files with a warning.

    Parameters:
        path: Storage path(s) or URI(s), e.g. `s3://bucket/episodes/`.
            Supports globs.
        profile: Episode layout: `"auto"`, `"aloha"`, `"robomimic"`,
            `"isaac_lab"`, or `"generic"`.
        episode_group: Group whose subgroups are episodes (`generic` and
            `auto` profiles only), e.g. `"/episodes"`.
        column: Created column name. Defaults to `"episode"`.
        missing: How to handle unreadable files or a missing episode group:
            `"raise"` (default), `"keep"`, or `"skip"`.
        session: Session to use for the chain.
        settings: Settings to use for the chain.
        kwargs: Parameters to pass to `read_storage` (e.g. `anon=True`,
            `update=True`, `delta=True`; `versions="all"` is not supported).

    Returns:
        DataChain: A chain with one `Hdf5Episode` column named `column`.

    Example:
        ```py
        import datachain as dc

        chain = dc.read_hdf5("s3://bucket/robomimic/", profile="robomimic")
        for (episode,) in chain.limit(1).to_iter("episode"):
            actions = episode.read_dataset("actions", start=0, stop=10)
        ```
    """
    from datachain.lib.hdf5 import (
        HDF5_PROFILES,
        HDF5_SUFFIXES,
        Hdf5Episode,
        _normalize_group,
    )

    from .datachain import C
    from .storage import read_storage

    if profile not in HDF5_PROFILES:
        raise ValueError(
            f"profile must be one of {', '.join(map(repr, HDF5_PROFILES))}, "
            f"got {profile!r}"
        )
    if missing not in ("raise", "keep", "skip"):
        raise ValueError(f"missing must be 'raise', 'keep', or 'skip', got {missing!r}")
    if episode_group is not None:
        if profile not in ("auto", "generic"):
            raise ValueError(
                "episode_group is only supported with profile='generic' or 'auto'"
            )
        episode_group = _normalize_group(episode_group)
    _validate_output_column(column)
    if kwargs.get("versions") == "all":
        raise ValueError("versions='all' is not supported by read_hdf5()")

    storage_uri = _normalize_hdf5_paths(path)
    chain = read_storage(storage_uri, session=session, settings=settings, **kwargs)
    chain = chain.filter(
        reduce(
            lambda a, b: a | b,
            (C("file.path").glob(f"*{suffix}") for suffix in HDF5_SUFFIXES),
        )
    )

    options = (profile, episode_group, missing, column)
    _configure_hdf5_delta(chain, storage_uri, options, f"{column}.file.", kwargs)

    rows = _hdf5_row_generator(profile, episode_group, missing)
    return chain.gen(
        _OptionsGenerator(rows, options=options), output={column: Hdf5Episode}
    )
