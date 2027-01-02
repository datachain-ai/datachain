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
    from datachain.lib.hdf5 import Hdf5Group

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
    group: str | None,
    missing: Literal["raise", "keep", "skip"],
):
    from datachain.lib.hdf5 import (
        Hdf5FormatError,
        Hdf5Group,
        Hdf5LayoutError,
        _group_uid,
        read_groups,
    )

    def rows(file: File) -> Iterator["Hdf5Group"]:
        try:
            groups = read_groups(file, profile, group, missing=missing)
        except Hdf5FormatError as exc:
            if missing == "raise":
                raise
            resolved, issue = profile, f"corrupt_hdf5: {exc.message}"
        except Hdf5LayoutError as exc:
            if missing == "raise":
                raise FileError(str(exc), file.source, file.path) from exc
            resolved, issue = exc.profile, f"{exc.kind}: {exc}"
        else:
            yield from groups
            return
        if missing == "skip":
            logger.warning(
                "Skipping HDF5 file '%s/%s': %s", file.source, file.path, issue
            )
            return
        yield Hdf5Group(
            uid=_group_uid(file), file=file, profile=resolved, issues=[issue]
        )

    return rows


def read_hdf5(
    path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    *,
    profile: Literal["auto", "aloha", "robomimic", "isaac_lab", "generic"] = "auto",
    group: str | None = None,
    column: str = "hdf5",
    missing: Literal["raise", "keep", "skip"] = "raise",
    session: Session | None = None,
    settings: dict | None = None,
    **kwargs: Any,
) -> "DataChain":
    """Generate a chain of HDF5 groups from HDF5 files (`*.h5`, `*.hdf5`).

    Requires `pip install 'datachain[hdf5]'`.

    A general-purpose lazy HDF5 reader for scientific, ML, simulation, and
    robotics data. Emits one `Hdf5Group` row per group (root `/` or subgroups).
    Only metadata (dataset paths, shapes, dtypes, attributes, and leading-axis
    length) is stored; dataset values are read lazily with
    `Hdf5Group.read_dataset()`, which opens the file read-only for each call,
    so groups are safe to use from forked worker processes.

    Profiles control how groups are discovered in a file:

    - `"generic"`: one group at `/` with every dataset, or, with `group`, one
      row per subgroup of that group (or the group itself when it holds
      datasets but no subgroups).
    - `"aloha"`: one group per file at `/` (`observations/*`, `action`).
    - `"robomimic"`: one group per `/data/<demo>` subgroup (`obs/*`, `actions`,
      `rewards`, `dones`); `/data` attributes such as `env_args` are merged
      into each group's attributes.
    - `"isaac_lab"`: one group per `/data/<demo>` subgroup (`actions`, `obs/*`,
      `initial_state/*`, `states/*`), with the same attribute merging.
    - `"auto"` (default): detect the profile per file; `"generic"` when
      `group` is set.

    Subgroups are ordered naturally (`run_2` before `run_10`, `demo_2` before
    `demo_10`).

    `missing` controls files that cannot be read as HDF5 (e.g. corrupt or
    truncated) and files without the expected group:

    - `"raise"` (default): raise `FileError`.
    - `"keep"`: keep one group row per such file with no datasets and the
      problem recorded in `issues`.
    - `"skip"`: omit those files with a warning.

    Parameters:
        path: Storage path(s) or URI(s), e.g. `s3://bucket/data/`.
            Supports globs.
        profile: Layout profile: `"auto"`, `"generic"`, `"aloha"`,
            `"robomimic"`, or `"isaac_lab"`.
        group: Group whose subgroups become rows (`generic` and `auto`
            profiles only), e.g. `"/runs"`.
        column: Created column name. Defaults to `"hdf5"`.
        missing: How to handle unreadable files or a missing group:
            `"raise"` (default), `"keep"`, or `"skip"`.
        session: Session to use for the chain.
        settings: Settings to use for the chain.
        kwargs: Parameters to pass to `read_storage` (e.g. `anon=True`,
            `update=True`, `delta=True`; `versions="all"` is not supported).

    Returns:
        DataChain: A chain with one `Hdf5Group` column named `column`.

    Example:
        ```py
        import datachain as dc

        chain = dc.read_hdf5("s3://bucket/experiments/", group="/runs")
        for (grp,) in chain.limit(1).to_iter("hdf5"):
            values = grp.read_dataset("measurements", start=0, stop=100)
        ```
    """
    from datachain.lib.hdf5 import (
        HDF5_PROFILES,
        HDF5_SUFFIXES,
        Hdf5Group,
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
    if group is not None:
        if profile not in ("auto", "generic"):
            raise ValueError("group is only supported with profile='generic' or 'auto'")
        group = _normalize_group(group)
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

    options = (profile, group, missing, column)
    _configure_hdf5_delta(chain, storage_uri, options, f"{column}.file.", kwargs)

    rows = _hdf5_row_generator(profile, group, missing)
    return chain.gen(
        _OptionsGenerator(rows, options=options), output={column: Hdf5Group}
    )
