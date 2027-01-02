import asyncio
import itertools
import json
import os
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from operator import call
from typing import TYPE_CHECKING

from attrs import evolve

import datachain.lib.listing as listing_lib
from datachain.client import Client
from datachain.lib.dc.storage_pattern import (
    list_scope,
    path_filter,
    storage_sources,
)
from datachain.lib.file import File, FileRow, FileType, get_file_type
from datachain.lib.listing import Versions
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.storage_config import (
    _session_client_config,
    client_configs,
    session_for,
)
from datachain.query import Session
from datachain.query.dataset import SQLUnion
from datachain.utils import safe_closing


class _DefaultDeltaOn(tuple[str, ...]):
    """Keep the documented default while distinguishing explicit field tuples."""

    __slots__ = ()


DEFAULT_DELTA_ON = _DefaultDeltaOn(("file.path", "file.etag", "file.version"))

if TYPE_CHECKING:
    import pandas as pd
    import pyarrow as pa

    from datachain.catalog import Catalog
    from datachain.lib.listing import ListScope

    from .datachain import DataChain


def _normalize_versions(versions: object) -> Versions:
    if versions is None:
        return False
    if isinstance(versions, bool):
        return versions
    if versions == "all":
        return "all"
    raise ValueError(f"versions must be True, False, None or 'all', got {versions!r}")


def read_storage(
    uri: str | os.PathLike[str] | list[str] | list[os.PathLike[str]],
    *,
    type: FileType = "binary",
    session: Session | None = None,
    settings: dict | None = None,
    in_memory: bool = False,
    recursive: bool | None = True,
    update: bool = False,
    anon: bool | None = None,
    versions: Versions | None = True,
    delta: bool | None = False,
    delta_on: str | Sequence[str] | None = DEFAULT_DELTA_ON,
    delta_result_on: str | Sequence[str] | None = None,
    delta_compare: str | Sequence[str] | None = None,
    delta_retry: bool | str | None = None,
    delta_unsafe: bool = False,
    client_config: dict | None = None,
) -> "DataChain":
    """Create a DataChain of `File` objects from cloud or local storage.

    Listings are cached for 4 hours and narrowed automatically by URI globs and
    `file.*` filters. Use `dc.list_storage()` to list without saving.

    In a Studio job, a local path is listed again on each call into a
    temporary dataset that the session drops, since the job's files live only
    in its own worker; `delta=True` raises there for a directory.

    Parameters:
        uri: Storage path(s) or URI(s). Can be a local path or start with a
            storage prefix like `s3://`, `gs://`, `az://`, `hf://` or "file:///".
            Supports glob patterns:
              - `*` : any characters in one file or folder name
              - `?` : one character in a name
              - `[abc]`, `[a-z]`, `[^a]` : one character of a set
              - `**` : any number of folders, none too: `dir/**/*.jpg`
              - `{a,b}` : alternatives
              - `{1..9}`, `{01..10}`, `{a..z}` : ranges
        type: read file as "binary", "text", "image", "audio", or "video" data.
            Default is "binary".
        recursive: search recursively for the given path.
        update: list the storage again instead of reusing a saved listing.
            Default is False.
        anon: True reads without credentials; None (default) detects a public
            bucket; False requires credentials.
        versions: If False, list only current objects, without versions.
            If True, list every version and return the latest ones. If "all",
            return retained versions and rows for deleted objects (see Notes),
            from the same saved listing as True. None is equivalent to False.
        client_config: Optional client configuration for the storage client.
            Replaces the session's.
        delta: If True, only process new or changed files instead of reprocessing
            everything. This saves time by skipping files that were already processed in
            previous versions. The optimization is working when a new version of the
            dataset is created.
            New `Optional` fields are filled with `None` on unchanged rows;
            incompatible schema changes raise `SchemaDriftError`.
            Default is False.
        delta_on: Field(s) that uniquely identify each record in the source data.
            Used to detect which records are new or changed.
            Default is ("file.path", "file.etag", "file.version"). On GCS the
            default skips the etag, so a metadata-only change is not
            reprocessed: the key is the generation (`file.version`) with
            versions, the content is compared by `file.md5` without.
        delta_result_on: Field(s) in the result dataset that match `delta_on` fields.
            Only needed if you rename the identifying fields during processing.
            Default is None.
        delta_compare: Field(s) used to detect if a record has changed.
            If not specified, all fields except `delta_on` fields are used.
            Default is None.
        delta_retry: Controls retry behavior for failed records:
            - String (field name): Reprocess records where this field is not empty
              (error mode)
            - True: Reprocess records missing from the result dataset (missing mode)
            - None: No retry processing (default)
        delta_unsafe: Allow restricted ops inside a delta chain: merge, union,
            subtract, diff, file_diff, agg, group_by, distinct, unnest,
            group_runs, sample, and window functions. To run these safely on
            the full dataset, call `.save()` first — `.save()` executes the
            delta update and returns a normal (non-delta) DataChain. When
            multiple delta sources participate in one composed query,
            `delta_unsafe=True` must be enabled on every participating delta
            source, and the caller must ensure datasets are consistent.

    Returns:
        DataChain: A DataChain object containing the file information.

    Notes:
        With ``versions="all"``:

        - A row for a deleted object has ``is_deleted`` True, ``size`` 0, an
          empty ``etag`` and ``is_latest`` False; ``version`` and
          ``last_modified`` describe the delete. Opening it raises an error.
        - Only the history the storage retains appears.
        - S3, GCS, and Azure require verified version history. Refresh an older
          or unverified cached listing with ``update=True`` before using
          ``versions="all"``.
        - GCS and Azure report one deleted row only while no current version
          remains. GCS uses the latest retained version's archive time
          (``timeDeleted``), which can precede the final deletion if versions
          were removed; noncurrent generations keep their mutable ``updated``
          timestamp as ``last_modified``, so editing metadata on a noncurrent
          generation after deletion can make its ``last_modified`` later than
          the ``deleted:<generation>`` row (affecting time-ordered cutoff
          queries). Azure uses epoch 0.
        - A URI naming a single object returns only its current version.
        - ``delta`` is not supported.

    Examples:
        Simple call from s3:
        ```python
        import datachain as dc
        dc.read_storage("s3://my-bucket/my-dir")
        ```

        Match all .json files recursively using glob pattern
        ```py
        dc.read_storage("gs://bucket/meta/**/*.json")
        ```

        Match image file extensions for directories with pattern
        ```py
        dc.read_storage("s3://bucket/202?/**/*.{jpg,jpeg,png}")
        ```

        By ranges in filenames:
        ```py
        dc.read_storage("s3://bucket/202{1..4}/**/*.{jpg,jpeg,png}")
        ```

        Multiple URIs:
        ```python
        dc.read_storage(["s3://my-bkt/dir1", "s3://bucket2/dir2/dir3"])
        ```

        Current objects only, without the history of a versioned bucket:
        ```python
        dc.read_storage("s3://my-bucket/my-dir", versions=False)
        ```

        Every version and every delete of a versioned bucket:
        ```python
        history = dc.read_storage("s3://my-bucket/my-dir", versions="all")
        deleted = history.filter(dc.C("file.is_deleted"))
        ```

        With AWS S3-compatible storage:
        ```python
        dc.read_storage(
            "s3://my-bucket/my-dir",
            client_config = {"aws_endpoint_url": "<minio-endpoint-url>"}
        )
        ```
    """
    uris = uri if isinstance(uri, (list, tuple)) else [uri]
    if not uris:
        raise ValueError("No URIs provided")
    versions = _normalize_versions(versions)
    if versions == "all" and delta:
        raise ValueError("delta is not supported with versions='all'")
    _listing_config(
        uris, _session_client_config(session, client_config, in_memory), versions
    )
    session_config, client_config = client_configs(
        uris, session, anon, client_config, bool(versions), in_memory
    )
    delta_on, delta_compare, compare_md5 = _delta_keys(
        uris, client_config, delta_on, delta_compare, delta_result_on
    )
    session = session_for(session, session_config, in_memory)
    return _read_storage(
        uris,
        session,
        client_config,
        type=type,
        settings=settings,
        in_memory=in_memory,
        recursive=recursive,
        update=update,
        versions=versions,
        delta=delta,
        delta_on=delta_on,
        delta_result_on=delta_result_on,
        delta_compare=delta_compare,
        compare_md5=compare_md5,
        delta_retry=delta_retry,
        delta_unsafe=delta_unsafe,
    )


def _gcs_bucket(uri: str) -> str:
    return uri.split("://", 1)[1].split("/", 1)[0]


def _delta_keys(uris, client_config, on, compare, right_on=None):
    """The default delta key on GCS: a generation, or MD5 without versions,
    changes with the content, not with metadata, which changes the etag.
    """
    gcs = all(os.fspath(u).startswith(("gs://", "gcs://")) for u in uris)
    default = on is DEFAULT_DELTA_ON
    if default:
        on = tuple(on)
    if gcs and default and compare is None and right_on is None:
        multi_bucket = len({_gcs_bucket(os.fspath(u)) for u in uris}) > 1
        if client_config.get("version_aware") is False:
            key: str | tuple[str, ...] = (
                ("file.source", "file.path") if multi_bucket else "file.path"
            )
            return key, ("file.size", "file.etag"), True
        key = (
            ("file.source", "file.path", "file.version")
            if multi_bucket
            else ("file.path", "file.version")
        )
        return key, "file.size", False
    return on, compare, False


def _read_storage(
    uris: Sequence,
    session: Session,
    client_config: dict,
    *,
    type: FileType = "binary",
    settings: dict | None = None,
    in_memory: bool = False,
    recursive: bool | None = True,
    update: bool = False,
    versions: Versions = True,
    delta: bool | None = False,
    delta_on: str | Sequence[str] | None = None,
    delta_result_on: str | Sequence[str] | None = None,
    delta_compare: str | Sequence[str] | None = None,
    compare_md5: bool = False,
    delta_retry: bool | str | None = None,
    delta_unsafe: bool = False,
) -> "DataChain":
    from .records import read_records

    client_config = _listing_config(uris, client_config, versions)
    file_type = get_file_type(type)
    cache = session.catalog.cache
    chains = []
    object_uris = []
    prepared_listings: dict[str, str] = {}

    for list_uri_to_use, patterns in storage_sources(uris, recursive):
        dc, list_uri, list_path = _prepare_listing(
            list_uri_to_use,
            session,
            client_config,
            prepared_listings,
            file_type=file_type,
            update=update,
            versions=versions,
            settings=settings,
            delta=delta,
            delta_on=delta_on,
            delta_result_on=delta_result_on,
            delta_compare=delta_compare,
            compare_md5=compare_md5,
            delta_retry=delta_retry,
            delta_unsafe=delta_unsafe,
        )
        # Union and merge read this chain's files with the config they were listed with.
        source = Client.parse_url(list_uri)[0]
        session.catalog.source_client_configs[source] = session.catalog.client_config
        if dc is None:
            object_uris.append(list_uri)
            continue

        chains.append(
            listing_lib.select_paths(
                dc,
                path_filter(list_path, patterns, recursive),
                latest=versions != "all",
            )
        )

    if object_uris:
        clients = listing_lib.ListingClients()
        lookups = [
            _file_lookup(clients.get(uri, cache, client_config), uri)
            for uri in object_uris
        ]
        if len(lookups) == 1:
            file_values = [lookups[0]()]
        else:
            with ThreadPoolExecutor(listing_lib.MAX_CONCURRENT_SCANS) as pool:
                file_values = list(pool.map(call, lookups))
        # Use read_records directly (not read_values) so the chain hash is
        # derived from the flattened File records (deterministic across runs) —
        # needed for checkpoint reuse on single-file read_storage /
        # read_csv / read_parquet.
        file_chain = read_records(
            [{"file": f} for f in file_values],
            schema={"file": file_type},
            session=session,
            settings=settings,
            in_memory=in_memory,
        )
        chains.append(file_chain)

    assert chains
    if len(chains) == 1:
        return chains[0]
    merged = chains[0].union(chains[1])
    step = merged._query.steps[-1]
    assert isinstance(step, SQLUnion)
    extra: list = []
    expected_schema = merged.signals_schema.values
    for chain in chains[2:]:
        if (
            chain._query.delta_spec is not None
            or chain.signals_schema.clone_without_sys_signals().values
            != expected_schema
        ):
            merged._query.steps[-1] = evolve(
                step,
                from_storage=True,
                queries=(*step.queries, *extra),
            )
            extra = []
            merged = merged.union(chain)
            step = merged._query.steps[-1]
            assert isinstance(step, SQLUnion)
            expected_schema = merged.signals_schema.values
        else:
            merged._query._check_same_database(chain._query)
            merged._query.session = merged._query._session_reading(chain._query)
            merged._query.catalog = merged._query.session.catalog
            extra.append(chain._query.clone())
    # one read's URIs: the filters after the union narrow each listing
    merged._query.steps[-1] = evolve(
        step,
        from_storage=True,
        queries=(*step.queries, *extra),
    )
    return merged


def list_storage(
    uri: str | os.PathLike[str] | list[str] | list[os.PathLike[str]],
    *,
    recursive: bool | None = True,
    versions: Versions | None = True,
    anon: bool | None = None,
    client_config: dict | None = None,
    session: Session | None = None,
    in_memory: bool = False,
) -> "Listing":
    """List the files in a storage and get them as rows in Python.

    Unlike `read_storage`, this returns no chain and saves nothing: it lists
    the storage each time you use the result. Use it to count, sum or check
    files; use `read_storage` to process them.

    Rows of several URIs come in no fixed order.

    Each row is a `dc.FileRow` with the columns of `File` (`path`, `size`,
    `etag`, `last_modified`, ...) and its path helpers (`name`, `parent`,
    `get_file_ext()`). Rows don't read files: `to_objects()` gives `File`
    objects that do.

    Parameters:
        uri: Storage URI(s), as in `read_storage`: buckets, folders or files,
            with glob patterns (`*`, `**`, `?`, `{a,b}`, `{1..9}`).
        recursive: If False, list only the files directly in the folder.
        versions: True, the default, returns current files with version ids.
            False omits version ids for a faster listing. "all" includes every
            retained version and rows for deleted objects, as in `read_storage`.
            None is equivalent to False.
        anon: If True, read the bucket as public, without credentials. If
            None, the default, a public bucket is detected.
        client_config: Client configuration, such as credentials or an
            endpoint. Replaces the session's.
        session: The session to take the client configuration from and to
            save into with `save()`.
        in_memory: If True, `save()` stores the listing in memory.

    Returns:
        Listing: The files of `uri`.

    Example:
        ```py
        import datachain as dc

        uri = "s3://my-bucket/dir/"
        total = sum(f.size for f in dc.list_storage(uri))
        jpgs = [f.path for f in dc.list_storage(f"{uri}*.jpg")]
        # ImageFile objects, which read the images
        images = dc.list_storage(uri).to_objects(type="image")
        table = dc.list_storage(uri).to_arrow()
        ```
    """
    versions = _normalize_versions(versions)
    uris = [os.fspath(u) for u in (uri if isinstance(uri, (list, tuple)) else [uri])]
    if not uris:
        raise ValueError("No URIs provided")
    _listing_config(
        uris, _session_client_config(session, client_config, in_memory), versions
    )
    session_config, config = client_configs(
        uris, session, anon, client_config, bool(versions), in_memory
    )
    return Listing(
        uris,
        recursive=recursive,
        versions=versions,
        client_config=config,
        session=session,
        session_config=session_config,
        in_memory=in_memory,
    )


@dataclass(frozen=True)
class _Object:
    uri: str
    lookup: Callable[[], File]


@dataclass(frozen=True)
class _Scan:
    """One read of the listing of ``uri``: of the part ``scope`` holds, or all
    of it if None. A row comes once per filter of ``filters`` it passes;
    ``listing_lib.PathFilter()`` passes every row.
    """

    uri: str
    filters: "tuple[listing_lib.PathFilter, ...]"
    scope: "ListScope | None" = None


def _file_lookup(client: Client, uri: str) -> Callable[[], File]:
    _ = client.fs  # Initialize on the caller before dispatch to the executor.
    return partial(client.get_file_info, Client.parse_url(uri)[1])


class Listing:
    """The objects of storage URIs, from `dc.list_storage()`: iterate over it
    for `dc.FileRow` rows, or call `to_list()`, `to_objects()`, `to_arrow()`,
    `to_pandas()` or `save()`. Each of them lists the storage again; `save()`
    stores the saved listing that `read_storage` reuses.
    """

    def __init__(
        self,
        uris: list[str],
        *,
        recursive: bool | None = True,
        versions: Versions,
        client_config: dict,
        session_config: dict,
        session: Session | None = None,
        in_memory: bool = False,
    ) -> None:
        """Use `dc.list_storage()` to create a listing."""
        self.uris = uris
        self.recursive = recursive
        self.versions = versions
        self.client_config = client_config
        self._session = session
        self._session_config = session_config
        self._save_session: Session | None = None
        self._in_memory = in_memory

    @property
    def session(self) -> Session:
        """The session `save()` writes with, created on first use."""
        if self._save_session is None:
            self._save_session = session_for(
                self._session, self._session_config, self._in_memory
            )
        return self._save_session

    def __repr__(self) -> str:  # noqa: D105
        return f"Listing({self.uris!r}, versions={self.versions!r})"

    def __iter__(self) -> Iterator[FileRow]:
        """List the storage, yielding `dc.FileRow` rows."""
        return itertools.chain.from_iterable(self._pages())

    def _pages(self, *, exclude_hidden: bool = False) -> Iterator[Sequence[FileRow]]:
        session = self._session or Session.active()
        cache = session.catalog.cache if session else None
        config = _listing_config(self.uris, self.client_config, self.versions)
        client_for = partial(
            listing_lib.ListingClients().get, cache=cache, config=config
        )
        sources = self._sources(client_for)
        if exclude_hidden:
            sources = [
                s
                for s in sources
                if not any(
                    p.startswith(".datachain-staging-")
                    for p in s.uri.replace("\\", "/").split("/")
                )
            ]
            if not sources:
                return
        roots = [
            Client.parse_url(s.uri)[1].rstrip("/") + "/"
            if exclude_hidden and isinstance(s, _Scan)
            else ""
            for s in sources
        ]

        # current objects, as read_storage's chain: a listing with versions
        # holds old ones too, listed for the version ids of current ones
        latest = self.versions is True
        matchers = [
            [f.matcher() for f in source.filters]
            if isinstance(source, _Scan)
            and (latest or source.filters != (listing_lib.PathFilter(),))
            else []
            for source in sources
        ]
        indexed: Iterator
        with ExitStack() as stack:
            if len(sources) == 1:
                source = sources[0]
                if isinstance(source, _Object):
                    info = source.lookup()
                    if not exclude_hidden or not info.name.startswith((".", "_")):
                        yield [listing_lib.file_row(info)]
                    return
                pages = listing_lib.list_pages(
                    source.uri,
                    cache,
                    config,
                    scope=source.scope,
                    client=client_for(source.uri),
                )
                stack.enter_context(safe_closing(pages))
                indexed = ((0, page) for page in pages)
            else:
                if any(isinstance(source, _Object) for source in sources):
                    pool = stack.enter_context(
                        ThreadPoolExecutor(listing_lib.MAX_CONCURRENT_SCANS)
                    )

                async def object_info(obj: _Object):
                    info = await asyncio.get_running_loop().run_in_executor(
                        pool, obj.lookup
                    )
                    if not exclude_hidden or not info.name.startswith((".", "_")):
                        yield [listing_lib.file_row(info)]

                def stream(source):
                    if isinstance(source, _Scan):
                        from datachain.client.local import FileClient

                        client = client_for(source.uri)
                        scan_kw: dict = {"queue_size": 2}
                        if (
                            isinstance(client, FileClient)
                            and client.uses_sync_scandir()
                        ):
                            scan_kw["as_rows"] = True
                        return listing_lib.scan_pages(
                            client,
                            source.uri,
                            source.scope,
                            **scan_kw,
                        )
                    return object_info(source)

                indexed = stack.enter_context(
                    safe_closing(listing_lib.list_many_pages(map(stream, sources)))
                )
            for index, page in indexed:
                page = listing_lib.listing_page(page)
                filters = matchers[index]
                root = roots[index]
                if filters or (exclude_hidden and isinstance(sources[index], _Scan)):
                    yield [
                        r
                        for r in page
                        if not latest or r[_IS_LATEST]
                        if not exclude_hidden
                        or not any(
                            part.startswith((".", "_"))
                            for part in r[_PATH].removeprefix(root).split("/")
                        )
                        for match in (filters or (lambda _: True,))
                        if match(r[_PATH])
                    ]
                else:
                    yield page

    def _sources(self, client_for) -> "list[_Object | _Scan]":
        """One scan per scope and listing, plus individual objects."""
        from datachain.client.fsspec import RangeListedClient

        scans: dict[str, dict[ListScope | None, list[listing_lib.PathFilter]]] = {}
        objects: list[_Object | _Scan] = []
        described: dict[str, tuple[str, str, str] | None] = {}
        for uri, patterns in storage_sources(self.uris, self.recursive):
            client = client_for(uri)
            if uri not in described:  # URIs and braces can share a base
                described[uri] = listing_lib.describe_listing(
                    client, uri, bool(self.versions)
                )
            if (listing := described[uri]) is None:
                objects.append(_Object(uri, _file_lookup(client, uri)))
                continue
            _, list_uri, list_path = listing
            # the listing of a prefix holds only paths under it, so a recursive
            # filter by that same prefix selects them all
            whole = list_path == Client.parse_url(list_uri)[1]
            paths = (
                listing_lib.PathFilter()
                if not patterns and self.recursive and whole
                else path_filter(list_path, patterns, self.recursive)
            )
            scope = (
                list_scope(list_path, patterns, self.recursive, client.match_glob)
                if isinstance(client, RangeListedClient)
                else None
            )
            scans.setdefault(list_uri, {}).setdefault(scope, []).append(paths)
        sources: list[_Object | _Scan] = []
        for list_uri, by_scope in scans.items():
            if None in by_scope:  # one of them needs it whole: read it once
                by_scope = {None: [f for fs in by_scope.values() for f in fs]}
            sources += [_Scan(list_uri, tuple(fs), s) for s, fs in by_scope.items()]
        return sources + objects

    def to_list(self) -> list[FileRow]:
        """List the storage into a list of `dc.FileRow` rows."""
        return list(self)

    def to_objects(self, type: FileType = "binary") -> list[File]:
        """List the storage into `File` objects that read files with this
        listing's client config.

        Parameters:
            type: "binary", "text", "image", "video" or "audio", as in
                `read_storage`, for `File`, `TextFile`, `ImageFile`, ...
        """
        file_type = get_file_type(type)
        catalog = self._file_catalog()
        return [file_type._from_row(row, catalog) for row in self]

    def _file_catalog(self) -> "Catalog":
        from datachain.catalog import Catalog

        session = self._session or Session.active()
        if session is None:
            catalog = Catalog(None, None)  # type: ignore[arg-type]
        else:
            catalog = session.catalog.copy(db=False)
        catalog.client_config = self.client_config
        catalog.source_client_configs = {}
        return catalog

    def to_arrow(self) -> "pa.Table":
        """List the storage into a `pyarrow.Table` with `File`'s columns.

        `location` holds JSON text.
        """
        import pyarrow as pa

        schema = _arrow_schema()
        batches = (_record_batch(page, schema) for page in self._pages() if page)
        return pa.Table.from_batches(batches, schema=schema)

    def to_pandas(self) -> "pd.DataFrame":
        """List the storage into a `pandas.DataFrame` with `File`'s columns."""
        return self.to_arrow().to_pandas()

    def save(self, settings: dict | None = None) -> "DataChain":
        """List the storage again and save it, as `read_storage(uri,
        update=True)` does, for later `read_storage(uri)` calls to reuse.

        Parameters:
            settings: Keyword arguments of `DataChain.settings()` for the job
                that lists and saves, such as `{"cache": True}`.

        Returns:
            DataChain: The chain `read_storage(uri)` returns.
        """
        chain = _read_storage(
            self.uris,
            self.session,
            self.client_config,
            recursive=self.recursive,
            settings=settings,
            in_memory=self._in_memory,
            update=True,
            versions=self.versions,
        )
        chain._query.resolve_all_listings()
        return chain


_VERSIONED_PREFIXES = frozenset({"s3://", "gs://", "az://"})


def _listing_config(uris: Sequence, config: dict, versions: Versions) -> dict:
    if versions != "all":
        return config
    if config.get("version_aware") is False and any(
        Client.get_implementation(uri).PREFIX in _VERSIONED_PREFIXES for uri in uris
    ):
        raise ValueError("versions='all' requires version_aware=True")
    return config | {Client._REQUIRE_VERSIONS: True}


_PATH = FileRow._fields.index("path")
_IS_LATEST = FileRow._fields.index("is_latest")


def _arrow_schema() -> "pa.Schema":
    import pyarrow as pa

    types = {
        "source": pa.string(),
        "path": pa.string(),
        "size": pa.int64(),
        "version": pa.string(),
        "etag": pa.string(),
        "is_latest": pa.bool_(),
        "last_modified": pa.timestamp("us", tz="UTC"),
        "location": pa.string(),
        "md5": pa.string(),
        "is_deleted": pa.bool_(),
    }
    return pa.schema([(name, types[name]) for name in FileRow._fields])


def _record_batch(page: Sequence[tuple], schema: "pa.Schema") -> "pa.RecordBatch":
    import pyarrow as pa

    columns = list(zip(*page, strict=True))
    loc = schema.get_field_index("location")
    columns[loc] = tuple(None if v is None else json.dumps(v) for v in columns[loc])
    return pa.RecordBatch.from_arrays(
        [pa.array(col, type=t) for col, t in zip(columns, schema.types, strict=True)],
        schema=schema,
    )


def _prepare_listing(
    uri: str | os.PathLike[str],
    session: Session,
    client_config: dict,
    prepared: dict[str, str],
    *,
    file_type: type[File] = File,
    update: bool = False,
    versions: Versions = True,
    settings: dict | None = None,
    delta: bool | None = False,
    delta_on: str | Sequence[str] | None = None,
    delta_result_on: str | Sequence[str] | None = None,
    delta_compare: str | Sequence[str] | None = None,
    compare_md5: bool = False,
    delta_retry: bool | str | None = None,
    delta_unsafe: bool = False,
) -> tuple["DataChain | None", str, str]:
    """Select a snapshot and attach its full-prefix refresh, without reading rows.

    A single file has no snapshot. Return the URI of the snapshot, or of the file,
    and the path used to filter rows.
    In Studio, a local directory gets a session-only snapshot, listed again each call.
    """
    from .datasets import read_dataset

    name, list_uri, list_path, session_only = listing_lib.select_listing(
        uri,
        session,
        client_config,
        prepared,
        update=update,
        versions=bool(versions),
        delta=bool(delta),
    )
    if name is None:
        return None, list_uri, list_path

    catalog = session.catalog
    if session_only:
        chain = read_dataset(
            name,
            namespace=catalog.metastore.system_namespace_name,
            project=catalog.metastore.listing_project_name,
            session=session,
            settings=settings,
        )
        # Detached, as after a filter: the temp dataset is not read back by name.
        chain._query.name = chain._query.version = None
        if chain.signals_schema.values.get("file") is not file_type:
            chain.signals_schema = SignalSchema(
                chain.signals_schema.values | {"file": file_type}
            )
        return chain, list_uri, list_path

    snapshot_uri = listing_lib.listing_uri_from_name(name)
    chain = read_dataset(
        name,
        namespace=catalog.metastore.system_namespace_name,
        project=catalog.metastore.listing_project_name,
        session=session,
        settings=settings,
        update=update and snapshot_uri not in prepared,
        delta=delta,
        delta_on=delta_on,
        delta_result_on=delta_result_on,
        delta_compare=delta_compare,
        delta_retry=delta_retry,
        delta_unsafe=delta_unsafe,
    )
    # A snapshot shared by several URIs is prepared once per operation.
    if compare_md5 and chain._query.delta_spec is not None:
        chain._query.delta_spec = evolve(chain._query.delta_spec, compare_md5=True)
    prepared[snapshot_uri] = name
    if chain.signals_schema.values.get("file") is not file_type:
        chain.signals_schema = SignalSchema(
            chain.signals_schema.values | {"file": file_type}
        )
    # A reused snapshot can cover a parent: always refresh its whole prefix.
    chain._query.set_listing_fn(
        listing_lib.ListingWrite(snapshot_uri, name, session, client_config)
    )
    chain._query.require_complete_listing = (
        versions == "all"
        and Client.get_implementation(list_uri).PREFIX in _VERSIONED_PREFIXES
    )
    return chain, snapshot_uri, list_path
