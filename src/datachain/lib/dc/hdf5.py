import logging
import os
from collections.abc import Iterator, Sequence
from functools import reduce
from typing import TYPE_CHECKING, Any, Literal

from datachain.lib.file import File, FileError
from datachain.query import Session

from .utils import (
    _OptionsGenerator,
    configure_file_delta,
    normalize_reader_paths,
    validate_output_column,
)

if TYPE_CHECKING:
    from datachain.lib.hdf5 import Hdf5Episode

    from .datachain import DataChain

logger = logging.getLogger("datachain")


def _hdf5_row_generator(
    profile: str,
    episode_group: str | None,
    missing: Literal["raise", "keep", "skip"],
):
    from datachain.lib.hdf5 import (
        Hdf5Episode,
        Hdf5LayoutError,
        _episode_uid,
        read_episodes,
    )

    def rows(file: File) -> Iterator["Hdf5Episode"]:
        try:
            episodes = read_episodes(file, profile, episode_group)
        except FileError as exc:
            if missing == "raise":
                raise
            resolved, issue = profile, f"corrupt_hdf5: {exc.message}"
        except Hdf5LayoutError as exc:
            if missing == "raise":
                raise FileError(str(exc), file.source, file.path) from exc
            resolved, issue = exc.profile, f"missing_group: {exc}"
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
    validate_output_column(column)
    if kwargs.get("versions") == "all":
        raise ValueError("versions='all' is not supported by read_hdf5()")

    storage_uri = normalize_reader_paths(path, "HDF5")
    chain = read_storage(storage_uri, session=session, settings=settings, **kwargs)
    chain = chain.filter(
        reduce(
            lambda a, b: a | b,
            (C("file.path").glob(f"*{suffix}") for suffix in HDF5_SUFFIXES),
        )
    )

    options = (profile, episode_group, missing, column)
    configure_file_delta(chain, storage_uri, options, f"{column}.file.", kwargs)

    rows = _hdf5_row_generator(profile, episode_group, missing)
    return chain.gen(
        _OptionsGenerator(rows, options=options), output={column: Hdf5Episode}
    )
