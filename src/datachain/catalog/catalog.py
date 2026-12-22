import io
import logging
import os
import os.path
import posixpath
import socket
import sqlite3
import sys
import time
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager, nullcontext, suppress
from copy import copy
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from fnmatch import fnmatchcase
from functools import reduce
from typing import TYPE_CHECKING, Any, Self
from uuid import uuid4

import sqlalchemy as sa
from sqlalchemy import Column

from datachain.cache import Cache
from datachain.checkpoint import Checkpoint, CheckpointStatus
from datachain.client import Client
from datachain.data_storage.schema import parts_table_name
from datachain.dataset import (
    DATASET_PREFIX,
    DATASET_PREVIEW_ROWS,
    DEFAULT_DATASET_VERSION,
    QUERY_DATASET_PREFIX,
    DatasetDependency,
    DatasetListRecord,
    DatasetRecord,
    DatasetStatus,
    StorageURI,
    create_dataset_uri,
    parse_dataset_name,
    parse_dataset_uri,
    parse_dataset_with_version,
    parse_schema,
)
from datachain.error import (
    ConcurrentDatasetModificationError,
    DataChainError,
    DatasetInvalidVersionError,
    DatasetNotFoundError,
    DatasetVersionNotFoundError,
    NamespaceNotFoundError,
    ProjectNotFoundError,
    TableMissingError,
)
from datachain.lib.external_storage import validate_storage
from datachain.lib.listing import describe_listing, get_listing, is_listing_dataset
from datachain.lib.utils import DataChainParamsError
from datachain.node import DirType, Node, NodeWithPath
from datachain.nodes_thread_pool import NodesThreadPool
from datachain.progress import tqdm
from datachain.project import Project
from datachain.sql.types import DateTime, SQLType
from datachain.utils import (
    DataChainDir,
    DatasetIdentifier,
    interprocess_file_lock,
    suffix_to_number,
)

from .datasource import DataSource
from .dependency import build_dependency_hierarchy

if TYPE_CHECKING:
    import pandas as pd

    from datachain.data_storage import AbstractMetastore, AbstractWarehouse
    from datachain.dataset import DatasetListVersion
    from datachain.job import Job
    from datachain.lib.dc.datachain import DataChain
    from datachain.lib.listing_info import ListingInfo
    from datachain.listing import SavedListing
    from datachain.remote.studio import StudioClient

logger = logging.getLogger("datachain")

DEFAULT_DATASET_DIR = "dataset"

CHECKPOINTS_TTL = 4 * 60 * 60

INDEX_INTERNAL_ERROR_MESSAGE = "Internal error on indexing"
# exit code we use if query script was canceled
QUERY_SCRIPT_CANCELED_EXIT_CODE = 11
# exit code we use if the job is already in a terminal state (failed/canceled elsewhere)
QUERY_SCRIPT_ABORTED_EXIT_CODE = 12
# exit code we use if the query script skipped its execution (see skip_execution)
QUERY_SCRIPT_SKIPPED_EXIT_CODE = 99
QUERY_SCRIPT_SIGTERM_EXIT_CODE = -15  # if query script was terminated by SIGTERM

# dataset pull
PULL_DATASET_MAX_THREADS = 5
PULL_DATASET_CHUNK_TIMEOUT = 3600
PULL_DATASET_SLEEP_INTERVAL = 0.1  # sleep time while waiting for chunk to be available
PULL_DATASET_CHECK_STATUS_INTERVAL = 20  # interval to check export status in Studio
_MAX_VERSION_CLAIM_RETRIES = 20
_ACTIVE_REMOVALS: set[str] = set()
_REMOVAL_CLAIM_TTL_SEC = 300


def _pid_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _is_active_removal_claim(claim: str | None, version_uuid: str) -> bool:
    if not claim or not claim.startswith("removing:"):
        return False
    _, host, pid_str, ts_str, _ = claim.split(":", 4)
    if time.time() - int(ts_str) > _REMOVAL_CLAIM_TTL_SEC:
        return False
    if host != socket.gethostname():
        return True
    pid = int(pid_str)
    return (
        version_uuid in _ACTIVE_REMOVALS if pid == os.getpid() else _pid_is_alive(pid)
    )


def _round_robin_batch(urls: list[str], num_workers: int) -> list[list[str]]:
    """Round-robin distribute urls across workers so each starts with low-index urls."""
    batches: list[list[str]] = [[] for _ in range(num_workers)]
    for i, url in enumerate(urls):
        batches[i % num_workers].append(url)
    return batches


def is_namespace_local(namespace_name) -> bool:
    """Checks if namespace is from local environment, i.e. is `local`"""
    return namespace_name == "local"


class DatasetRowsFetcher(NodesThreadPool):
    """
    Fetches dataset rows from Studio export and inserts them into a staging table.

    This class downloads parquet files from signed URLs and inserts the data
    into a temporary staging table.
    """

    def __init__(
        self,
        warehouse: "AbstractWarehouse",
        temp_table_name: str,
        export_id: int,
        schema: dict[str, SQLType | type[SQLType]],
        studio_client: "StudioClient",
        max_threads: int = PULL_DATASET_MAX_THREADS,
        progress_bar=None,
    ):
        super().__init__(max_threads)
        self._check_dependencies()
        self.warehouse = warehouse
        self.temp_table_name = temp_table_name
        self.export_id = export_id
        self.schema = schema
        self.studio_client = studio_client
        self.last_status_check: float | None = None
        self.progress_bar = progress_bar
        self._last_export_status: str | None = None
        self._last_export_files_done: int | None = None
        self._last_export_num_files: int | None = None

    def done_task(self, done):
        for task in done:
            task.result()

    def _check_dependencies(self) -> None:
        try:
            import numpy as np  # noqa: F401
            import pandas as pd  # noqa: F401
            import pyarrow as pa  # noqa: F401
        except ImportError as exc:
            raise Exception(
                f"Missing dependency: {exc.name}\n"
                "To install run:\n"
                "\tpip install 'datachain[remote]'"
            ) from None

    def should_check_for_status(self) -> bool:
        if not self.last_status_check:
            return True
        return time.time() - self.last_status_check > PULL_DATASET_CHECK_STATUS_INTERVAL

    def check_for_status(self) -> None:
        """
        Method that checks export status in Studio and raises Exception if export
        failed or was removed.
        Checks are done every PULL_DATASET_CHECK_STATUS_INTERVAL seconds
        """
        export_status_response = self.studio_client.dataset_export_status(
            self.export_id
        )
        if not export_status_response.ok:
            raise DataChainError(export_status_response.message)

        data = export_status_response.data
        export_status = data["status"]

        # Surface Studio-side export progress (if available) while we're pulling.
        files_done = data.get("files_done")
        num_files = data.get("num_files")

        if (
            files_done is not None
            and num_files is not None
            and (
                export_status != self._last_export_status
                or files_done != self._last_export_files_done
                or num_files != self._last_export_num_files
            )
        ):
            self._last_export_status = export_status
            self._last_export_files_done = files_done
            self._last_export_num_files = num_files

            if self.progress_bar is not None:
                # Keep the main bar semantics (rows) and just add a postfix.
                self.progress_bar.set_postfix_str(
                    f"studio_export={files_done}/{num_files} ({export_status})"
                )

        if export_status == "failed":
            raise DataChainError("Dataset export failed in Studio")
        if export_status == "removed":
            raise DataChainError("Dataset export removed in Studio")

        self.last_status_check = time.time()

    def fix_columns(self, df) -> "pd.DataFrame":
        """
        Method that does various column decoding or parsing, depending on a type
        before inserting into DB.
        """
        import pandas as pd

        # we get dataframe from parquet export files where datetimes are serialized
        # as timestamps so we need to parse it back to datetime objects.
        # A nullable type deserializes to an instance, a plain one to the class.
        def _is_datetime(t):
            return (t if isinstance(t, type) else type(t)) is DateTime

        for c in [c for c, t in self.schema.items() if _is_datetime(t)]:
            df[c] = pd.to_datetime(df[c], unit="s")

        # id will be autogenerated in DB
        return df.drop("sys__id", axis=1)

    def get_parquet_content(self, url: str):
        import requests

        while True:
            if self.should_check_for_status():
                self.check_for_status()
            r = requests.get(url, timeout=PULL_DATASET_CHUNK_TIMEOUT)
            if r.status_code == 404:
                time.sleep(PULL_DATASET_SLEEP_INTERVAL)
                continue
            r.raise_for_status()
            return r.content

    def do_task(self, urls):
        import pandas as pd
        import pyarrow as pa

        # warehouse is not thread safe, use a clone
        with self.warehouse.clone() as warehouse:
            urls = list(urls)

            for url in urls:
                if self.should_check_for_status():
                    self.check_for_status()

                content = self.get_parquet_content(url)
                try:
                    df = pd.read_parquet(io.BytesIO(content))
                except pa.ArrowInvalid as exc:
                    raise DataChainError(
                        f"Failed to read dataset file from Studio: {exc}"
                    ) from exc
                df = self.fix_columns(df)

                inserted = warehouse.insert_dataframe_to_table(self.temp_table_name, df)
                self.increase_counter(inserted)  # type: ignore [arg-type]
                # sometimes progress bar doesn't get updated so manually updating it
                self.update_progress_bar(self.progress_bar)


@dataclass
class NodeGroup:
    """Class for a group of nodes from the same source"""

    listing: "SavedListing | None"
    client: Client
    sources: list[DataSource]

    # The source path within the bucket
    # (not including the bucket name or s3:// prefix)
    source_path: str = ""
    dataset_name: str | None = None
    dataset_version: str | None = None
    instantiated_nodes: list[NodeWithPath] | None = None

    @property
    def is_dataset(self) -> bool:
        return bool(self.dataset_name)

    def iternodes(self, recursive: bool = False):
        for src in self.sources:
            if recursive and src.is_container():
                for nwp in src.find():
                    if not nwp.has_empty_segments:
                        yield nwp.n
            else:
                yield src.node

    def download(self, recursive: bool = False, pbar=None) -> None:
        """
        Download this node group to cache.
        """
        if self.sources:
            self.client.fetch_nodes(self.iternodes(recursive), shared_progress_bar=pbar)

    def close(self) -> None:
        if self.listing:
            self.listing.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def prepare_output_for_cp(
    node_groups: list[NodeGroup],
    output: str,
    force: bool = False,
    no_cp: bool = False,
) -> tuple[bool, str | None]:
    total_node_count = 0
    for node_group in node_groups:
        if not node_group.sources:
            raise FileNotFoundError(
                f"No such file or directory: {node_group.source_path}"
            )
        total_node_count += len(node_group.sources)

    always_copy_dir_contents = False
    copy_to_filename = None

    if no_cp:
        return always_copy_dir_contents, copy_to_filename

    if not os.path.isdir(output):
        if all(n.is_dataset for n in node_groups):
            os.mkdir(output)
        elif total_node_count == 1:
            first_source = node_groups[0].sources[0]
            if first_source.is_container():
                if os.path.exists(output):
                    if force:
                        os.remove(output)
                    else:
                        raise FileExistsError(f"Path already exists: {output}")
                always_copy_dir_contents = True
                os.mkdir(output)
            else:  # Is a File
                if os.path.exists(output):
                    if force:
                        os.remove(output)
                    else:
                        raise FileExistsError(f"Path already exists: {output}")
                copy_to_filename = output
        else:
            raise FileNotFoundError(f"Is not a directory: {output}")
    return always_copy_dir_contents, copy_to_filename


def collect_nodes_for_cp(
    node_groups: Iterable[NodeGroup],
    recursive: bool = False,
) -> tuple[int, int]:
    total_size: int = 0
    total_files: int = 0

    # Collect all sources to process
    for node_group in node_groups:
        listing: SavedListing | None = node_group.listing
        valid_sources: list[DataSource] = []
        for dsrc in node_group.sources:
            if dsrc.is_single_object():
                total_size += dsrc.node.size
                total_files += 1
                valid_sources.append(dsrc)
            else:
                assert listing
                node = dsrc.node
                if not recursive:
                    print(f"{node.full_path} is a directory (not copied).")
                    continue
                add_size, add_files = listing.du(node, count_files=True)
                total_size += add_size
                total_files += add_files
                valid_sources.append(dsrc)

        node_group.sources = valid_sources

    return total_size, total_files


def get_download_bar(bar_format: str, total_size: int):
    return tqdm(
        desc="Downloading files: ",
        unit="B",
        bar_format=bar_format,
        unit_scale=True,
        unit_divisor=1000,
        total=total_size,
        leave=False,
    )


def instantiate_node_groups(
    node_groups: Iterable[NodeGroup],
    output: str,
    bar_format: str,
    total_files: int,
    force: bool = False,
    recursive: bool = False,
    virtual_only: bool = False,
    always_copy_dir_contents: bool = False,
    copy_to_filename: str | None = None,
) -> None:
    instantiate_progress_bar = (
        None
        if virtual_only
        else tqdm(
            desc=f"Instantiating {output}: ",
            unit=" f",
            bar_format=bar_format,
            unit_scale=True,
            unit_divisor=1000,
            total=total_files,
            leave=False,
        )
    )

    output_dir = output
    output_file = None
    if copy_to_filename:
        output_dir = os.path.dirname(output)
        if not output_dir:
            output_dir = "."
        output_file = os.path.basename(output)

    # Instantiate these nodes
    for node_group in node_groups:
        if not node_group.sources:
            continue
        listing: SavedListing | None = node_group.listing
        source_path: str = node_group.source_path

        copy_dir_contents = always_copy_dir_contents or source_path.endswith("/")
        if not listing:
            source = node_group.sources[0]
            client = source.client
            node = NodeWithPath(source.node, [output_file or source.node.path])
            instantiated_nodes = [node]
            if not virtual_only:
                node.instantiate(
                    client, output_dir, instantiate_progress_bar, force=force
                )
        else:
            instantiated_nodes = listing.collect_nodes_to_instantiate(
                node_group.sources,
                copy_to_filename,
                recursive,
                copy_dir_contents,
                node_group.is_dataset,
            )
            if not virtual_only:
                listing.instantiate_nodes(
                    instantiated_nodes,
                    output_dir,
                    total_files,
                    force=force,
                    shared_progress_bar=instantiate_progress_bar,
                )

        node_group.instantiated_nodes = instantiated_nodes

    if instantiate_progress_bar:
        instantiate_progress_bar.close()


def matches_find_filters(node: Node, names, inames, paths, ipaths, size, typ) -> bool:
    """True if a file without a listing passes the same filters as Listing.find."""
    if size is not None:
        limit = suffix_to_number(size)
        if (limit >= 0 and node.size < limit) or (limit < 0 and node.size > -limit):
            return False
    return (
        (typ is None or typ in {"f", "file", "files"})
        and all(fnmatchcase(node.name, p) for p in names or ())
        and all(fnmatchcase(node.name.lower(), p.lower()) for p in inames or ())
        and all(fnmatchcase(node.path, p) for p in paths or ())
        and all(fnmatchcase(node.path.lower(), p.lower()) for p in ipaths or ())
    )


def find_column_to_str(  # noqa: PLR0911
    row: tuple[Any, ...], field_lookup: dict[str, int], src: DataSource, column: str
) -> str:
    if column == "du":
        if src.listing is None:
            return str(row[field_lookup["size"]])
        return str(
            src.listing.du(
                {f: row[field_lookup[f]] for f in ["dir_type", "size", "path"]}
            )[0]
        )
    if column == "name":
        return posixpath.basename(row[field_lookup["path"]]) or ""
    if column == "path":
        is_dir = row[field_lookup["dir_type"]] == DirType.DIR
        path = row[field_lookup["path"]]
        if is_dir and path:
            full_path = path + "/"
        else:
            full_path = path
        return src.get_node_uri_from_path(full_path)
    if column == "size":
        return str(row[field_lookup["size"]])
    if column == "type":
        dt = row[field_lookup["dir_type"]]
        if dt == DirType.DIR:
            return "d"
        if dt == DirType.FILE:
            return "f"
        if dt == DirType.TAR_ARCHIVE:
            return "t"
        # Unknown - this only happens if a type was added elsewhere but not here
        return "u"
    return ""


def clone_catalog_with_cache(catalog: "Catalog", cache: "Cache") -> "Catalog":
    clone = catalog.copy()
    clone.cache = cache
    return clone


class Catalog:
    def __init__(
        self,
        metastore: "AbstractMetastore",
        warehouse: "AbstractWarehouse",
        cache_dir=None,
        tmp_dir=None,
        client_config: dict[str, Any] | None = None,
        in_memory: bool = False,
        project_root: str | None = None,
        *,
        source_client_configs: dict[str, dict[str, Any]] | None = None,
        lance_storage_options: dict[tuple[str, str], dict[str, Any]] | None = None,
    ):
        datachain_dir = DataChainDir(cache=cache_dir, tmp=tmp_dir)
        datachain_dir.init()
        self.metastore = metastore
        self.warehouse = warehouse
        self.cache = Cache(datachain_dir.cache, datachain_dir.tmp)
        db = getattr(getattr(self.metastore, "db", None), "db_file", None)
        self._db_file = (
            os.path.abspath(db)
            if isinstance(db, str) and db and db != ":memory:"
            else ""
        )
        self.project_root = self._resolve_project_root(project_root)
        self.client_config = client_config if client_config is not None else {}
        # Client configs of the storage sources (File.source) its chains listed.
        self.source_client_configs = dict(source_client_configs or {})
        # Lance storage options of the tables read, by (source, path); kept out of
        # rows, as they can hold secrets.
        self.lance_storage_options = dict(lance_storage_options or {})
        self._init_params = {
            "cache_dir": cache_dir,
            "tmp_dir": tmp_dir,
        }
        self.in_memory = in_memory
        self._owns_connections = True  # False for copies, prevents double-close

    def _resolve_project_root(self, project_root: str | None) -> str | None:
        if project_root is not None:
            return os.path.abspath(project_root) if project_root else None
        if self._db_file:
            db_dir = os.path.dirname(self._db_file)
            return (
                os.path.dirname(db_dir)
                if os.path.basename(db_dir) == DataChainDir.DEFAULT
                else db_dir
            )
        return DataChainDir.project_root(None, check_db=False)

    def _allows_local_storage(self) -> bool:
        from datachain.lib.dc.utils import is_studio

        return (
            not is_studio()
            and self.metastore is not None
            and self.metastore.allows_local_storage
        )

    def _validate_storage(self, storage: Any, *, complete: bool = False) -> None:
        validate_storage(
            storage,
            complete=complete,
            allow_local=self._allows_local_storage(),
            local_error=DataChainError(
                "Local-path external dataset versions are not supported "
                "with this metastore"
            ),
        )

    @property
    def session(self):
        from datachain.query.session import Session

        return Session.get(catalog=self)._with_catalog(self)

    def get_init_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            **self._init_params,
            "client_config": self.client_config,
            "source_client_configs": self.source_client_configs,
        }
        if self._allows_local_storage() and self.project_root is not None:
            params["project_root"] = self.project_root
        if self.lance_storage_options:
            params["lance_storage_options"] = self.lance_storage_options
        return params

    def copy(self, cache=True, db=True):
        """
        Create a shallow copy of this catalog.

        The copy shares metastore and warehouse with the original but will not
        close them - only the original catalog owns the connections.
        """
        result = copy(self)
        result._owns_connections = False
        if not db:
            result.metastore = None
            result.warehouse = None
        return result

    def client_config_for(self, source: str) -> dict[str, Any]:
        """The client config to read files of `source` (a `File.source`) with."""
        return self.source_client_configs.get(source, self.client_config)

    def close(self) -> None:
        if not self._owns_connections:
            return
        if self.metastore is not None:
            with suppress(Exception):
                self.metastore.close_on_exit()
        if self.warehouse is not None:
            with suppress(Exception):
                self.warehouse.close_on_exit()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def get_client(
        self, uri: str, *, client_config: dict | None = None, **config: Any
    ) -> Client:
        """
        Return the client corresponding to the given source `uri`.
        """
        config = (
            client_config
            if client_config is not None
            else config or self.client_config_for(uri)
        )
        cls = Client.get_implementation(uri)
        return cls.from_source(StorageURI(uri), self.cache, **config)

    def enlist_source(
        self,
        source: str,
        update=False,
        client_config=None,
        skip_indexing=False,
        *,
        _prepared_listings: dict[str, str] | None = None,
    ) -> tuple["SavedListing | None", Client, str]:
        from datachain.client.local import FileClient
        from datachain.lib.dc.storage_pattern import (
            normalize_storage_uri,
            split_uri_pattern,
        )
        from datachain.lib.dc.utils import is_studio
        from datachain.lib.listing import (
            ensure_listing,
            ensure_session_listing,
            listing_uri_from_name,
            write_listing,
        )
        from datachain.lib.storage_config import client_configs, session_for
        from datachain.listing import SavedListing

        source = normalize_storage_uri(source)
        is_local = issubclass(Client.get_implementation(source), FileClient)
        client_config = self.client_config if client_config is None else client_config
        session_config, config = client_configs(
            [source], None, anon=None, client_config=client_config, versions=True
        )
        session = session_for(self.session, session_config, in_memory=False)
        source_uri, pattern = split_uri_pattern(source)
        prepared = {} if _prepared_listings is None else _prepared_listings

        session_listing_uri = None
        if is_studio() and is_local:
            client = Client.get_client(source_uri, self.cache, **config)
            described = describe_listing(client, source_uri)
            if described is None:
                list_ds_name = None
                list_uri, list_path = source_uri, Client.parse_url(source_uri)[1]
            else:
                _, list_uri, list_path = described
                list_ds_name = ensure_session_listing(
                    list_uri, session, config, prepared
                )
                session_listing_uri = list_uri
        else:
            list_ds_name, list_uri, list_path, _ = get_listing(
                source_uri, session, update=update
            )
            if list_ds_name is not None:
                ensure_listing(
                    list_ds_name,
                    session.catalog,
                    lambda: write_listing(
                        listing_uri_from_name(list_ds_name),
                        list_ds_name,
                        session,
                        config,
                    ),
                    update=update and list_ds_name not in prepared,
                )
                prepared[list_ds_name] = list_ds_name

        if pattern is not None:
            if is_local:
                list_path = posixpath.join(list_path, pattern)
            else:
                _, list_path = Client.parse_url(source)

        lst = None
        client = Client.get_client(list_uri, self.cache, **config)

        if list_ds_name:
            lst = SavedListing(
                self.metastore.clone(),
                self.warehouse.clone(),
                client,
                dataset_name=list_ds_name,
                uri=session_listing_uri,
            )

        return lst, client, list_path

    @contextmanager
    def enlist_sources(
        self,
        sources: list[str],
        update: bool,
        skip_indexing=False,
        client_config=None,
        only_index=False,
        *,
        _prepared_listings: dict[str, str] | None = None,
    ) -> Iterator[list["DataSource"] | None]:
        enlisted_sources: list[tuple[SavedListing | None, Client, str]] = []
        _prepared_listings = {} if _prepared_listings is None else _prepared_listings
        try:
            for src in sources:  # Opt: parallel
                listing, client, file_path = self.enlist_source(
                    src,
                    update,
                    client_config=client_config,
                    skip_indexing=skip_indexing,
                    _prepared_listings=_prepared_listings,
                )
                enlisted_sources.append((listing, client, file_path))

            if only_index:
                # sometimes we don't really need listing result (e.g. on indexing
                # process) so this is to improve performance
                yield None
                return

            dsrc_all: list[DataSource] = []
            for listing, client, file_path in enlisted_sources:
                if not listing:
                    nodes = [Node.from_file(client.get_file_info(file_path))]
                    dir_only = False
                else:
                    nodes = listing.expand_path(file_path)
                    dir_only = file_path.endswith("/")
                dsrc_all.extend(
                    DataSource(listing, client, node, dir_only) for node in nodes
                )
            yield dsrc_all
        finally:
            for listing, _, _ in enlisted_sources:
                if listing:
                    with suppress(Exception):
                        listing.close()

    def enlist_sources_grouped(
        self,
        sources: list[str],
        update: bool,
        no_glob: bool = False,
        client_config=None,
    ) -> list[NodeGroup]:
        from datachain.lib.storage_config import session_for
        from datachain.listing import SavedListing
        from datachain.query.dataset import DatasetQuery

        def _row_to_node(d: dict[str, Any]) -> Node:
            del d["file__source"]
            return Node.from_row(d)

        enlisted_sources: list[tuple[bool, bool, Any]] = []
        _prepared_listings: dict[str, str] = {}
        client_config = self.client_config if client_config is None else client_config
        session = session_for(self.session, client_config, in_memory=False)
        for src in sources:  # Opt: parallel
            listing: SavedListing | None
            if src.startswith("ds://"):
                (ds_namespace, ds_project, ds_name, ds_version) = parse_dataset_uri(src)
                dataset = self.get_dataset(
                    ds_name,
                    namespace_name=ds_namespace,
                    project_name=ds_project,
                    versions=[ds_version] if ds_version else None,
                    include_incomplete=False,
                )
                if not ds_version:
                    ds_version = dataset.latest_version
                if dataset.get_version(ds_version).is_external:
                    raise DataChainError(
                        "Instantiating external dataset versions "
                        "with cp is not supported"
                    )
                dataset_sources = self.warehouse.get_dataset_sources(
                    dataset,
                    ds_version,
                )
                indexed_sources = []
                for source in dataset_sources:
                    client = self.get_client(source, client_config=client_config)
                    uri = client.uri
                    dataset_name, _, _, _ = get_listing(uri, session)
                    assert dataset_name
                    listing = SavedListing(
                        self.metastore.clone(),
                        self.warehouse.clone(),
                        client,
                        dataset_name=dataset_name,
                    )
                    rows = DatasetQuery(
                        name=dataset.name,
                        namespace_name=dataset.project.namespace.name,
                        project_name=dataset.project.name,
                        version=ds_version,
                        catalog=self,
                    ).to_db_records()
                    indexed_sources.append(
                        (
                            listing,
                            client,
                            source,
                            [_row_to_node(r) for r in rows],
                            ds_name,
                            ds_version,
                        )  # type: ignore [arg-type]
                    )

                enlisted_sources.append((False, True, indexed_sources))
            else:
                listing, client, source_path = self.enlist_source(
                    src,
                    update,
                    client_config=client_config,
                    _prepared_listings=_prepared_listings,
                )
                enlisted_sources.append((False, False, (listing, client, source_path)))

        node_groups = []
        for is_datachain, is_dataset, payload in enlisted_sources:  # Opt: parallel
            if is_dataset:
                for (
                    listing,
                    client,
                    source_path,
                    nodes,
                    dataset_name,
                    dataset_version,
                ) in payload:
                    assert listing
                    dsrc = [DataSource(listing, client, node) for node in nodes]
                    node_groups.append(
                        NodeGroup(
                            listing,
                            client,
                            dsrc,
                            source_path,
                            dataset_name=dataset_name,
                            dataset_version=dataset_version,
                        )
                    )
            elif is_datachain:
                for listing, source_path, paths in payload:
                    assert listing
                    dsrc = [
                        DataSource(listing, listing.client, listing.resolve_path(p))
                        for p in paths
                    ]
                    node_groups.append(
                        NodeGroup(
                            listing,
                            listing.client,
                            dsrc,
                            source_path,
                        )
                    )
            else:
                listing, client, source_path = payload
                if not listing:
                    nodes = [Node.from_file(client.get_file_info(source_path))]
                    as_container = False
                else:
                    as_container = source_path.endswith("/")
                    nodes = listing.expand_path(source_path, use_glob=not no_glob)
                dsrc = [DataSource(listing, client, n, as_container) for n in nodes]
                node_groups.append(NodeGroup(listing, client, dsrc, source_path))

        return node_groups

    def create_dataset(
        self,
        name: str,
        project: Project | None = None,
        version: str | None = None,
        *,
        columns: Sequence[Column],
        feature_schema: dict | None = None,
        query_script: str = "",
        sources: str = "",
        validate_version: bool | None = True,
        listing: bool | None = False,
        uuid: str | None = None,
        description: str | None = None,
        attrs: list[str] | None = None,
        update_version: str | None = "patch",
        job_id: str | None = None,
        content_hash: str | None = None,
        storage: dict[str, Any] | None = None,
    ) -> "DatasetRecord":
        """
        Creates new dataset of a specific version.
        If dataset is not yet created, it will create it with version 1
        If version is None, then next unused version is created.
        If version is given, then it must be an unused version.
        """
        DatasetRecord.validate_name(name)
        assert [c.name for c in columns if c.name != "sys__id"], f"got {columns=}"
        if not listing and Client.is_data_source_uri(name):
            raise RuntimeError(
                "Cannot create dataset that starts with source prefix, e.g s3://"
            )
        try:
            dataset = self.get_dataset(
                name,
                namespace_name=project.namespace.name if project else None,
                project_name=project.name if project else None,
                versions=None,
            )

            if (description or attrs) and (
                dataset.description != description or dataset.attrs != attrs
            ):
                description = description or dataset.description
                attrs = attrs or dataset.attrs

                self.update_dataset(
                    dataset,
                    description=description,
                    attrs=attrs,
                )

        except DatasetNotFoundError:
            schema = {
                c.name: c.type.to_dict() for c in columns if isinstance(c.type, SQLType)
            }
            dataset = self.metastore.create_dataset(
                name,
                project.id if project else None,
                feature_schema=feature_schema,
                query_script=query_script,
                schema=schema,
                ignore_if_exists=True,
                description=description,
                attrs=attrs,
            )

        # Claim the version (with retry for auto-versioned saves).
        return self._try_claim_version(
            dataset=dataset,
            name=name,
            version=version,
            project=project,
            feature_schema=feature_schema,
            query_script=query_script,
            sources=sources,
            columns=columns,
            uuid=uuid,
            job_id=job_id,
            validate_version=validate_version,
            update_version=update_version,
            content_hash=content_hash,
            storage=storage,
        )

    def _recreate_dataset(
        self,
        dataset: "DatasetRecord",
        name: str,
        project: Project | None,
        columns: Sequence[Column],
        feature_schema: dict | None,
        query_script: str,
    ) -> "DatasetRecord":
        schema = {
            c.name: c.type.to_dict() for c in columns if isinstance(c.type, SQLType)
        }
        return self.metastore.create_dataset(
            name,
            project.id if project else None,
            feature_schema=feature_schema,
            query_script=query_script,
            schema=schema,
            ignore_if_exists=True,
            description=dataset.description,
            attrs=dataset.attrs,
        )

    @staticmethod
    def _next_auto_version(dataset: "DatasetRecord", update_version: str | None) -> str:
        """Compute the next version for a dataset based on the update strategy."""
        if not dataset.all_versions:
            return DEFAULT_DATASET_VERSION
        if update_version == "major":
            return dataset.next_version_major
        if update_version == "minor":
            return dataset.next_version_minor
        return dataset.next_version_patch

    def _try_claim_version(
        self,
        dataset: "DatasetRecord",
        name: str,
        version: str | None,
        project: Project | None,
        feature_schema: dict | None,
        query_script: str,
        sources: str,
        columns: Sequence[Column],
        uuid: str | None,
        job_id: str | None,
        validate_version: bool | None,
        update_version: str | None,
        content_hash: str | None = None,
        storage: dict[str, Any] | None = None,
    ) -> "DatasetRecord":
        """
        Try to claim a dataset version, retrying on conflict.

        When *version* is explicit (not None), a single attempt is made and
        a conflict raises immediately.  When *version* is None the target is
        auto-computed from the dataset and retried up to
        ``_MAX_VERSION_CLAIM_RETRIES`` times on conflict.
        """
        max_retries = _MAX_VERSION_CLAIM_RETRIES
        target_version = version or self._next_auto_version(dataset, update_version)

        for attempt in range(1 + max_retries):
            if dataset.has_version(target_version):
                if dataset.get_version(target_version).is_removed:
                    raise DatasetInvalidVersionError(
                        f"Version {target_version} of dataset {name} was "
                        "removed. Pick a different version."
                    )
                raise DatasetInvalidVersionError(
                    f"Dataset {name} already has version {target_version}"
                )

            if validate_version and not dataset.is_valid_next_version(target_version):
                raise DatasetInvalidVersionError(
                    f"Version {target_version} must be higher than"
                    f" the current latest one"
                )

            try:
                dataset, version_created = self.create_dataset_version(
                    dataset,
                    target_version,
                    feature_schema=feature_schema,
                    query_script=query_script,
                    sources=sources,
                    columns=columns,
                    uuid=uuid,
                    job_id=job_id,
                    content_hash=content_hash,
                    storage=storage,
                )
            except (
                DatasetNotFoundError,
                sa.exc.IntegrityError,
                sqlite3.IntegrityError,
            ):
                dataset = self._recreate_dataset(
                    dataset, name, project, columns, feature_schema, query_script
                )
                target_version = version or self._next_auto_version(
                    dataset, update_version
                )
                continue

            if version_created:
                assert len(dataset.versions) == 1
                assert dataset.versions[0].version == target_version
                return dataset

            # Another writer claimed this version between our check and insert.
            if version or attempt >= max_retries:
                break

            logger.debug(
                "Version %s of dataset %s was claimed by another writer "
                "(attempt %d/%d), retrying with next version",
                target_version,
                name,
                attempt + 1,
                1 + max_retries,
            )
            try:
                dataset = self.get_dataset(
                    name,
                    namespace_name=project.namespace.name if project else None,
                    project_name=project.name if project else None,
                    versions=None,
                )
            except DatasetNotFoundError:
                dataset = self._recreate_dataset(
                    dataset, name, project, columns, feature_schema, query_script
                )
            target_version = self._next_auto_version(dataset, update_version)

        if version:
            raise DatasetInvalidVersionError(
                f"Version {target_version} of dataset {name} was claimed by"
                " another writer"
            )
        raise DatasetInvalidVersionError(
            f"Failed to claim a version for dataset {name} after"
            f" {1 + max_retries} attempts due to concurrent writers"
        )

    def create_dataset_version(
        self,
        dataset: DatasetRecord,
        version: str,
        *,
        columns: Sequence[Column],
        sources="",
        feature_schema=None,
        query_script="",
        error_message="",
        error_stack="",
        script_output="",
        job_id: str | None = None,
        uuid: str | None = None,
        content_hash: str | None = None,
        storage: dict[str, Any] | None = None,
    ) -> tuple[DatasetRecord, bool]:
        """
        Creates dataset version metadata (no rows table).

        Returns:
            A tuple of (dataset_record, version_created) where version_created
            is True if this call actually created the version, False if the
            version already existed (when ignore_if_exists applies).
        """
        assert [c.name for c in columns if c.name != "sys__id"], f"got {columns=}"
        if storage is not None:
            self._validate_storage(storage)
        schema = {
            c.name: c.type.to_dict() for c in columns if isinstance(c.type, SQLType)
        }

        extra: dict[str, Any] = {"storage": storage} if storage is not None else {}
        dataset, version_created = self.metastore.create_dataset_version(
            dataset,
            version,
            status=DatasetStatus.CREATED,
            sources=sources,
            feature_schema=feature_schema,
            query_script=query_script,
            error_message=error_message,
            error_stack=error_stack,
            script_output=script_output,
            schema=schema,
            job_id=job_id,
            ignore_if_exists=True,
            uuid=uuid,
            content_hash=content_hash,
            **extra,
        )

        return dataset, version_created

    def update_dataset_version_with_warehouse_info(
        self, dataset: DatasetRecord, version: str, **kwargs
    ) -> None:
        dataset_version = dataset.get_version(version)
        if dataset_version._preview_loaded:
            raise RuntimeError(
                "update_dataset_version_with_warehouse_info expects preview to be "
                "unloaded and regenerates it from warehouse rows"
            )

        values = {**kwargs}
        stats_num_objects = None
        stats_size = None
        preview_rows = None
        if dataset_version.is_external:
            raise ValueError(
                "Cannot update warehouse info on an external dataset version"
            )
        if "storage" in values:
            raise ValueError("Cannot set storage on a warehouse dataset version")
        if not dataset_version.num_objects:
            num_objects, size = self.warehouse.dataset_stats(dataset, version)
            stats_num_objects = num_objects
            stats_size = size
            if num_objects != dataset_version.num_objects:
                values["num_objects"] = num_objects
            if size != dataset_version.size:
                values["size"] = size

        table = self.warehouse.dataset_rows(dataset, version).get_table()
        preview = [
            dict(zip(table.c.keys(), row, strict=True))
            for row in self.warehouse.dataset_rows_select(
                table.select().limit(DATASET_PREVIEW_ROWS)
            )
        ]
        preview_rows = len(preview)
        values["preview"] = preview

        # Log anomaly: dataset_stats returned 0 but preview has data
        if stats_num_objects == 0 and preview_rows and preview_rows > 0:
            logger.warning(
                "Inconsistency detected for %s@%s: "
                "Initial state: num_objects=%s, size=%s, has_preview=%s. "
                "dataset_stats returned: num_objects=%s, size=%s. "
                "Preview generated: %s rows. "
                "This may indicate ClickHouse replication delay.",
                dataset.name,
                version,
                dataset_version.num_objects,
                dataset_version.size,
                False,
                stats_num_objects,
                stats_size,
                preview_rows,
            )

        if not values:
            return

        expected_job_id = values.pop("expected_job_id", None)
        updated = self.metastore.update_dataset_version(
            dataset,
            version,
            expected_status=DatasetStatus.CREATED,
            expected_job_id=expected_job_id,
            **values,
        )
        if updated is None:
            raise ConcurrentDatasetModificationError(
                f"Could not update status of {dataset.name}@{version}: "
                f"current owner is not {expected_job_id}"
            )

    def complete_dataset_version(
        self,
        dataset: DatasetRecord,
        version: str,
        *,
        error_message: str = "",
        error_stack: str = "",
        script_output: str = "",
        expected_job_id: str | None = None,
        **kwargs,
    ) -> DatasetRecord:
        """Finalize a dataset version after its rows table has been populated.

        This refreshes warehouse-derived metadata first, then marks the version
        as COMPLETE.
        """
        dataset_version = dataset.get_version(version)
        if dataset_version.is_external:
            storage = kwargs.get("storage", dataset_version.storage)
            self._validate_storage(storage, complete=True)
            status_fields: dict[str, Any] = {
                "status": DatasetStatus.COMPLETE,
                "finished_at": datetime.now(UTC),
            }
            if script_output:
                status_fields["script_output"] = script_output
            db = getattr(self.metastore, "db", None)
            txn = db.transaction() if db is not None else nullcontext()
            with txn:
                updated = self.metastore.update_dataset_version(
                    dataset,
                    version,
                    expected_status=DatasetStatus.CREATED,
                    expected_job_id=expected_job_id,
                    **{**kwargs, "storage": storage, **status_fields},
                )
                if updated is None:
                    raise ConcurrentDatasetModificationError(
                        f"Could not save {dataset.name}@{version}: "
                        "the version was removed or modified before save completed. "
                        "This usually means it was deleted concurrently - please retry."
                    )
                if updated.storage != storage:
                    raise DataChainError(
                        f"Could not save {dataset.name}@{version}: "
                        "metastore did not persist external storage metadata"
                    )
                return self.metastore.update_dataset(dataset, **status_fields)

        # Guard against a concurrent remove_dataset_version (usually GC, but
        # also explicit `dataset rm` or session cleanup). Two narrow signals
        # reach here: TableMissingError (rows table dropped between save and
        # finalize) and ConcurrentDatasetModificationError (expected_status
        # guard lost to a concurrent state change). Anything else propagates.
        try:
            self.update_dataset_version_with_warehouse_info(
                dataset,
                version,
                expected_job_id=expected_job_id,
                **kwargs,
            )
            return self.metastore.update_dataset_status(
                dataset,
                DatasetStatus.COMPLETE,
                version=version,
                error_message=error_message,
                error_stack=error_stack,
                script_output=script_output,
                expected_status=DatasetStatus.CREATED,
                expected_job_id=expected_job_id,
            )
        except (TableMissingError, ConcurrentDatasetModificationError) as e:
            raise ConcurrentDatasetModificationError(
                f"Could not save {dataset.name}@{version}: "
                "the version was removed or modified before save completed. "
                "This usually means it was deleted concurrently - please retry."
            ) from e

    def update_dataset(self, dataset: DatasetRecord, **kwargs) -> DatasetRecord:
        """Updates dataset fields."""
        dataset_updated = self.metastore.update_dataset(dataset, **kwargs)
        # Renaming dataset tables touches (and may wake) the warehouse, so only
        # do it when a field that feeds the table name changes. See
        # AbstractWarehouse._construct_dataset_table_name for those fields.
        if kwargs.keys() & {"name", "project_id"}:
            self.warehouse.rename_dataset_tables(dataset, dataset_updated)
        return dataset_updated

    def remove_dataset_version(
        self,
        dataset: DatasetRecord,
        version: str,
        keep_metadata: bool,
    ) -> bool:
        """Remove a single dataset version.

        If ``keep_metadata`` is True, drop the warehouse rows but keep the
        version row so the version number stays reserved. Only allowed for
        user-facing datasets in COMPLETE, REMOVING, or REMOVED state.
        Raises ``DataChainError`` for internal datasets (``lst__*`` /
        ``session_*``) - callers that don't care about metadata should pass
        ``keep_metadata=False`` explicitly, or go through
        ``remove_dataset`` which downgrades transparently.

        If ``keep_metadata`` is False, drop the warehouse rows and the
        version row. If the version was previously removed with metadata
        kept, the row is also removed.

        Returns True if this call actually removed the version, False if it
        was a no-op (already removed, or another caller is handling it).
        Raises ``DatasetVersionNotFoundError`` if the version does not exist.
        """
        v = dataset.get_version(version)
        if keep_metadata:
            if dataset.is_internal:
                raise DataChainError(
                    f"Internal dataset {dataset.name} cannot be removed "
                    "while keeping metadata"
                )
            if v.status not in (
                DatasetStatus.COMPLETE,
                DatasetStatus.REMOVING,
                DatasetStatus.REMOVED,
            ):
                raise DataChainError(
                    f"Cannot remove {dataset.name}@{version} while keeping "
                    f"metadata: current status is {v.status}, expected "
                    "COMPLETE, REMOVING or REMOVED"
                )
            if v.status == DatasetStatus.REMOVING and v.pending_metadata_drop:
                raise DataChainError(
                    f"Cannot remove {dataset.name}@{version} with "
                    "keep_metadata=True: a wipe (keep_metadata=False) is "
                    "already in progress or interrupted. Wait for it to "
                    "finish, or run 'datachain gc' to resume."
                )
            if v.status == DatasetStatus.REMOVED:
                return False
        elif v.status == DatasetStatus.REMOVING and not v.pending_metadata_drop:
            raise DataChainError(
                f"Cannot remove {dataset.name}@{version} with "
                "keep_metadata=False: a removal with keep_metadata=True is "
                "already in progress or interrupted. Wait for it to finish, "
                "or run 'datachain gc' to resume."
            )

        return self._claim_and_remove(
            dataset,
            version,
            expected_status=v.status,
            expected_job_id=v.job_id if v.status == DatasetStatus.CREATED else None,
            keep_metadata=keep_metadata,
        )

    def release_reservation(
        self, dataset: DatasetRecord, version: str, job_id: str | None
    ) -> bool:
        """Remove a version that a save of ``job_id`` reserved and never
        published. One guarded UPDATE requires status CREATED and that owner,
        so a published (COMPLETE) version is never touched."""
        return self._claim_and_remove(
            dataset,
            version,
            expected_status=DatasetStatus.CREATED,
            expected_job_id=job_id,
            keep_metadata=False,
        )

    def _claim_and_remove(
        self,
        dataset: DatasetRecord,
        version: str,
        *,
        expected_status: int,
        keep_metadata: bool,
        expected_job_id: str | None = None,
    ) -> bool:
        """Flip the version status to REMOVING (guarded UPDATE) with the
        appropriate ``pending_metadata_drop`` flag, then drop the rows
        table. Dropping the rows table can be safely retried.

        With ``keep_metadata=True`` the status is then flipped to REMOVED
        so the version row stays as a tombstone, which GC leaves alone for
        as long as ``pending_metadata_drop`` stays False.

        With ``keep_metadata=False`` the version row is deleted. This
        path also works when the version is already REMOVED: the guarded
        UPDATE flips REMOVED to REMOVING and the version row is deleted,
        which lets a wipe finish removing a previous tombstone.

        Returns True if this call actually changed state, False if
        another caller had already claimed it.
        """
        v = dataset.get_version(version)
        if v.status == DatasetStatus.REMOVING and _is_active_removal_claim(
            v.content_hash, v.uuid
        ):
            logger.debug(
                "Skipped remove of %s@%s: another caller is already handling it",
                dataset.name,
                version,
            )
            return False

        claim = (
            f"removing:{socket.gethostname()}:{os.getpid()}"
            f":{int(time.time())}:{uuid4().hex[:8]}"
        )
        _ACTIVE_REMOVALS.add(v.uuid)
        try:
            claimed = self.metastore.update_dataset_version(
                dataset,
                version,
                expected_status=expected_status,
                expected_job_id=expected_job_id,
                status=DatasetStatus.REMOVING,
                removed_at=v.removed_at or datetime.now(UTC),
                pending_metadata_drop=not keep_metadata,
                content_hash=claim,
            )
            if claimed is None:
                logger.debug(
                    "Skipped remove of %s@%s: another caller is already handling it",
                    dataset.name,
                    version,
                )
                return False

            try:
                if not v.is_external:
                    self.warehouse.drop_dataset_rows_table(dataset, version)

                if keep_metadata:
                    self.metastore.update_dataset_version(
                        dataset,
                        version,
                        expected_status=DatasetStatus.REMOVING,
                        status=DatasetStatus.REMOVED,
                        content_hash=None,
                    )
                else:
                    self.metastore.remove_dataset_version(dataset, version)
            except BaseException:
                with suppress(Exception):
                    self.metastore.update_dataset_version(
                        dataset,
                        version,
                        expected_status=DatasetStatus.REMOVING,
                        content_hash=None,
                    )
                raise
            return True
        finally:
            _ACTIVE_REMOVALS.discard(v.uuid)

    def _remove_versions(
        self,
        pairs: Iterable[tuple[DatasetRecord, str]],
        *,
        keep_metadata: bool | None = None,
    ) -> int:
        """Bulk remove versions (GC, session cleanup, CLI cleanup, job cleanup,
        user-facing bulk delete).

        A tombstone carrying ``pending_metadata_drop=True`` is wiped whatever
        the caller asked for, because the flag already promised its version
        row: REMOVING is an interrupted wipe, REMOVED is a tombstone re-queued
        for one. Both retry the rows-table drop, then delete the version row.

        Otherwise, when ``keep_metadata`` is None, infers per version:
        - REMOVING: finish the interrupted keep-metadata remove (retries
          rows-table drop, flips status to REMOVED).
        - REMOVED: finalized tombstone, nothing to do.
        - Anything else: wipe (incomplete/failed/stale versions to clean).

        When given explicitly, honors the caller's intent per version, with
        a downgrade to wipe for cases that can't keep metadata (internal
        datasets, non-COMPLETE/REMOVING/REMOVED versions) - mirrors
        ``catalog.remove_dataset`` so batch callers don't have to filter.
        """
        num_removed = 0
        for dataset, version in pairs:
            try:
                v = dataset.get_version(version)
                if v.pending_metadata_drop and v.status in (
                    DatasetStatus.REMOVING,
                    DatasetStatus.REMOVED,
                ):
                    keep = False
                elif v.status == DatasetStatus.REMOVED:
                    continue
                elif v.status == DatasetStatus.REMOVING:
                    if keep_metadata is None:
                        keep = True
                    else:
                        keep = keep_metadata
                elif keep_metadata is None:
                    keep = False
                else:
                    keep = keep_metadata
                if keep and (
                    dataset.is_internal
                    or v.status
                    not in (
                        DatasetStatus.COMPLETE,
                        DatasetStatus.REMOVING,
                        DatasetStatus.REMOVED,
                    )
                ):
                    keep = False
                if self.remove_dataset_version(dataset, version, keep_metadata=keep):
                    num_removed += 1
            except Exception:
                logger.exception(
                    "Failed to remove dataset %s version %s",
                    dataset.name,
                    version,
                )
        return num_removed

    def remove_dataset_versions(
        self,
        job_id: str | None = None,
        version_ids: list[int] | None = None,
        *,
        keep_metadata: bool | None = None,
    ) -> int:
        versions_to_remove = self.metastore.get_dataset_versions(
            job_id=job_id,
            version_ids=version_ids,
        )
        return self._remove_versions(versions_to_remove, keep_metadata=keep_metadata)

    def get_temp_table_names(self) -> list[str]:
        return self.warehouse.get_temp_table_names()

    def cleanup_tables(self, names: Iterable[str]) -> None:
        """
        Drop tables passed.

        This should be implemented to ensure that the provided tables
        are cleaned up as soon as they are no longer needed.
        """
        self.warehouse.cleanup_tables(names)

    def cleanup_dataset_versions(self, job_id: str | None = None) -> int:
        """
        Clean up dataset versions that are no longer needed.

        Removes dataset versions that:
        - Have status CREATED, FAILED, or STALE and belong to a finished job
        - Have status REMOVING with ``pending_metadata_drop=True``
          (interrupted wipe: GC drops the rows table and deletes the row)
        - Have status REMOVING with ``pending_metadata_drop=False``
          (interrupted keep-metadata remove: GC drops the rows table and
          flips status to REMOVED)
        - Have status REMOVED with ``pending_metadata_drop=True``
          (re-queued tombstone: GC deletes the row)
        - Are session_* datasets from finished jobs (orphaned intermediates)

        Returns:
            Number of removed versions
        """
        versions_to_clean = self.metastore.get_dataset_versions_to_clean(job_id=job_id)
        return self._remove_versions(versions_to_clean)

    def create_dataset_from_sources(
        self,
        name: str,
        sources: list[str],
        project: Project | None = None,
        client_config=None,
        recursive=False,
    ) -> "DataChain":
        if not sources:
            raise ValueError("Sources needs to be non empty list")

        from datachain import read_dataset, read_storage
        from datachain.client.local import FileClient
        from datachain.lib.storage_config import session_for

        client_config = self.client_config if client_config is None else client_config
        session = session_for(self.session, client_config, in_memory=False)
        project = project or self.metastore.default_project

        def _storage_root(source: str) -> str | None:
            try:
                cls = Client.get_implementation(source)
                if issubclass(cls, FileClient):
                    return "file://"
                storage_name, _ = cls.split_url(source)
                return cls.storage_uri(storage_name)
            except (NotImplementedError, ValueError):
                return None

        source_batches: list[str | list[str]] = []
        storage_groups: dict[str, list[str]] = {}
        for source in sources:
            if source.startswith(DATASET_PREFIX):
                source_batches.append(source)
            else:
                root = _storage_root(source)
                if root is not None and root in storage_groups:
                    storage_groups[root].append(source)
                else:
                    group = [source]
                    if root is not None:
                        storage_groups[root] = group
                    source_batches.append(group)

        chains = [
            read_dataset(batch[len(DATASET_PREFIX) :], session=session)
            if isinstance(batch, str)
            else read_storage(
                batch,
                session=session,
                recursive=recursive,
                client_config=client_config,
            )
            for batch in source_batches
        ]

        # create union of all dataset queries created from sources
        return (
            reduce(lambda dc1, dc2: dc1.union(dc2), chains)
            .settings(project=project.name, namespace=project.namespace.name)
            .save(name, sources="\n".join(sources), query_script="")
        )

    def get_full_dataset_name(
        self,
        name: str,
        project_name: str | None = None,
        namespace_name: str | None = None,
    ) -> tuple[str, str, str]:
        """
        Returns dataset name together with separated namespace and project name.
        It takes into account all the ways namespace and project can be added.
        """
        parsed_namespace_name, parsed_project_name, name = parse_dataset_name(name)

        namespace_env = os.environ.get("DATACHAIN_NAMESPACE")
        project_env = os.environ.get("DATACHAIN_PROJECT")
        if project_env and len(project_env.split(".")) == 2:
            # we allow setting both namespace and project in DATACHAIN_PROJECT
            namespace_env, project_env = project_env.split(".")

        namespace_name = (
            parsed_namespace_name
            or namespace_name
            or namespace_env
            or self.metastore.default_namespace_name
        )
        project_name = (
            parsed_project_name
            or project_name
            or project_env
            or self.metastore.default_project_name
        )

        return namespace_name, project_name, name

    def parse_dataset_name(
        self,
        dataset_name: str,
        namespace_name: str | None = None,
        project_name: str | None = None,
        version: str | None = None,
    ) -> DatasetIdentifier:
        dataset_name, name_ver = parse_dataset_with_version(dataset_name)
        if name_ver is not None and version is not None and name_ver != version:
            raise DataChainParamsError(
                f"Conflicting dataset versions: {name_ver!r} in the name "
                f"and version={version!r}"
            )
        version = version or name_ver

        namespace, project, name = self.get_full_dataset_name(
            dataset_name,
            namespace_name=namespace_name,
            project_name=project_name,
        )

        return DatasetIdentifier(
            namespace=namespace,
            project=project,
            name=name,
            version=version,
        )

    def get_dataset(
        self,
        name: str,
        namespace_name: str | None = None,
        project_name: str | None = None,
        *,
        versions: Sequence[str] | None = (),
        include_incomplete: bool = True,
        include_removed: bool = False,
        include_preview: bool = False,
    ) -> DatasetRecord:
        namespace_name = namespace_name or self.metastore.default_namespace_name
        project_name = project_name or self.metastore.default_project_name

        if is_listing_dataset(name):
            namespace_name = self.metastore.system_namespace_name
            project_name = self.metastore.listing_project_name

        return self.metastore.get_dataset(
            name,
            namespace_name=namespace_name,
            project_name=project_name,
            versions=versions,
            include_incomplete=include_incomplete,
            include_removed=include_removed,
            include_preview=include_preview,
        )

    def get_dataset_with_remote_fallback(
        self,
        name: str,
        namespace_name: str,
        project_name: str,
        version: str | None = None,
        pull_dataset: bool = False,
        update: bool = False,
        include_incomplete: bool = True,
    ) -> DatasetRecord:
        from datachain.lib.dc.utils import is_studio

        # Intentionally ignore update flag is version is provided. Here only exact
        # version can be provided and update then doesn't make sense.
        # It corresponds to a query like this for example:
        #
        #    dc.read_dataset("some.remote.dataset", version="1.0.0", update=True)
        if version:
            update = False

        # we don't do Studio fallback is script is already ran in Studio, or if we try
        # to fetch dataset with local namespace as that one cannot
        # exist in Studio in the first place
        no_fallback = is_studio() or is_namespace_local(namespace_name)

        if no_fallback or not update:
            try:
                ds = self.get_dataset(
                    name,
                    namespace_name=namespace_name,
                    project_name=project_name,
                    versions=None,
                    include_incomplete=include_incomplete,
                )
                if not version or ds.has_version(version):
                    return ds
            except (NamespaceNotFoundError, ProjectNotFoundError, DatasetNotFoundError):
                pass

        if no_fallback:
            raise DatasetNotFoundError(
                f"Dataset {name}"
                + (f" version {version} " if version else " ")
                + f"not found in namespace {namespace_name} and project {project_name}"
            )

        if pull_dataset:
            print("Dataset not found in local catalog, trying to get from studio")
            remote_ds_uri = create_dataset_uri(
                name, namespace_name, project_name, version
            )

            self.pull_dataset(
                remote_ds_uri=remote_ds_uri,
                local_ds_name=name,
                local_ds_version=version,
            )
            return self.get_dataset(
                name,
                namespace_name=namespace_name,
                project_name=project_name,
                versions=None,
                include_incomplete=include_incomplete,
            )

        return self.get_remote_dataset(namespace_name, project_name, name)

    def get_remote_dataset(
        self, namespace: str, project: str, name: str
    ) -> DatasetRecord:
        from datachain.remote.studio import StudioClient

        studio_client = StudioClient()

        info_response = studio_client.dataset_info(namespace, project, name)
        if not info_response.ok:
            if info_response.status == 404:
                raise DatasetNotFoundError(
                    f"Dataset {namespace}.{project}.{name} not found"
                )
            raise DataChainError(info_response.message)

        dataset_info = info_response.data
        assert isinstance(dataset_info, dict)
        return DatasetRecord.from_dict(dataset_info)

    def get_dataset_dependencies_by_ids(
        self,
        dataset_id: int,
        version_id: int,
        indirect: bool = True,
    ) -> list[DatasetDependency | None]:
        dependency_nodes = self.metastore.get_dataset_dependency_nodes(
            dataset_id=dataset_id,
            version_id=version_id,
        )

        if not dependency_nodes:
            return []

        dependency_map, children_map = build_dependency_hierarchy(
            dependency_nodes, indirect=indirect
        )

        root_key = (dataset_id, version_id)
        if root_key not in children_map:
            return []

        root_dependency_ids = children_map[root_key]
        return [dependency_map[dep_id] for dep_id in root_dependency_ids]

    def get_dataset_dependencies(
        self,
        name: str,
        version: str,
        namespace_name: str | None = None,
        project_name: str | None = None,
        indirect=False,
    ) -> list[DatasetDependency | None]:
        dataset = self.get_dataset(
            name,
            namespace_name=namespace_name,
            project_name=project_name,
            versions=[version],
            include_incomplete=False,
        )
        dataset_version = dataset.get_version(version)
        dataset_id = dataset.id
        dataset_version_id = dataset_version.id

        if not indirect:
            return self.metastore.get_direct_dataset_dependencies(dataset, version)

        return self.get_dataset_dependencies_by_ids(
            dataset_id,
            dataset_version_id,
            indirect,
        )

    def ls_datasets(
        self,
        prefix: str | None = None,
        include_listing: bool = False,
        studio: bool = False,
        project: Project | None = None,
        include_removed: bool = False,
    ) -> Iterator[DatasetListRecord]:
        from datachain.query.session import Session
        from datachain.remote.studio import StudioClient

        project_id = project.id if project else None

        if studio:
            client = StudioClient()
            response = client.ls_datasets(
                prefix=prefix, include_removed=include_removed
            )
            if not response.ok:
                raise DataChainError(response.message)
            if not response.data:
                return

            datasets: Iterator[DatasetListRecord] = (
                DatasetListRecord.from_dict(d)
                for d in response.data
                if not d.get("name", "").startswith(QUERY_DATASET_PREFIX)
            )
        elif prefix:
            datasets = self.metastore.list_datasets_by_prefix(
                prefix, project_id=project_id, include_removed=include_removed
            )
        else:
            datasets = self.metastore.list_datasets(
                project_id=project_id, include_removed=include_removed
            )

        for d in datasets:
            if Session.is_temp_dataset(d.name):
                continue
            if not d.is_bucket_listing or include_listing:
                yield d

    def list_datasets_versions(
        self,
        prefix: str | None = None,
        include_listing: bool = False,
        with_job: bool = True,
        studio: bool = False,
        project: Project | None = None,
        include_removed: bool = False,
    ) -> Iterator[tuple[DatasetListRecord, "DatasetListVersion", "Job | None"]]:
        """Iterate over all dataset versions with related jobs."""
        datasets = list(
            self.ls_datasets(
                prefix=prefix,
                include_listing=include_listing,
                studio=studio,
                project=project,
                include_removed=include_removed,
            )
        )

        # preselect dataset versions jobs from db to avoid multiple queries
        jobs: dict[str, Job] = {}
        if with_job:
            jobs_ids: set[str] = {
                v.job_id for ds in datasets for v in ds.all_versions if v.job_id
            }
            if jobs_ids:
                jobs = {
                    j.id: j for j in self.metastore.list_jobs_by_ids(list(jobs_ids))
                }

        for d in datasets:
            yield from (
                (d, v, jobs.get(str(v.job_id)) if with_job and v.job_id else None)
                for v in d.all_versions
            )

    def listings(self, prefix: str | None = None) -> list["ListingInfo"]:
        """
        Returns list of ListingInfo objects which are representing specific
        storage listing datasets
        """
        from datachain.lib.listing import (
            LISTING_PREFIX,
            is_filtered_listing,
            listing_name_prefixes,
            listing_uri_from_name,
        )
        from datachain.lib.listing_info import ListingInfo

        prefixes: list[str | None] = [None]
        if prefix:
            prefixes = list(listing_name_prefixes(prefix))

        return [
            ListingInfo.from_models(d, v, j)
            for name_prefix in prefixes
            for d, v, j in self.list_datasets_versions(
                prefix=name_prefix,
                include_listing=True,
                with_job=False,
                project=self.metastore.listing_project,
            )
            if is_listing_dataset(d.name)
            and not is_filtered_listing(d.name)
            and (
                not prefix
                or prefix.startswith(LISTING_PREFIX)
                or listing_uri_from_name(d.name).startswith(prefix)
            )
        ]

    def ls_dataset_rows(
        self,
        dataset: DatasetRecord,
        version: str,
        offset=None,
        limit=None,
    ) -> list[dict]:
        from datachain.query.dataset import DatasetQuery

        q = DatasetQuery(
            name=dataset.name,
            namespace_name=dataset.project.namespace.name,
            project_name=dataset.project.name,
            version=version,
            catalog=self,
        )
        if limit:
            q = q.limit(limit)
        if offset:
            q = q.offset(offset)

        return q.to_db_records()

    def signed_url(
        self,
        source: str,
        path: str,
        version_id: str | None = None,
        client_config=None,
        content_disposition: str | None = None,
        **kwargs,
    ) -> str:
        client_config = self.client_config if client_config is None else client_config
        if client_config.get("anon"):
            content_disposition = None
        client = self.get_client(source, client_config=client_config)
        return client.url(
            path,
            version_id=version_id,
            content_disposition=content_disposition,
            **kwargs,
        )

    def export_dataset_table(
        self,
        bucket: str,
        name: str,
        version: str,
        project: Project | None = None,
        *,
        file_format: str | None = None,
        base_file_name: str,
        client_config=None,
    ) -> None:
        dataset = self.get_dataset(
            name,
            namespace_name=project.namespace.name if project else None,
            project_name=project.name if project else None,
            versions=[version],
            include_incomplete=False,
        )

        self.warehouse.export_dataset_table(
            bucket,
            dataset,
            version,
            file_format=file_format,
            base_file_name=base_file_name,
            client_config=client_config,
        )

    def remove_dataset(
        self,
        name: str,
        project: Project | None = None,
        version: str | None = None,
        force: bool | None = False,
        keep_metadata: bool = True,
    ):
        dataset = self.get_dataset(
            name,
            namespace_name=project.namespace.name if project else None,
            project_name=project.name if project else None,
            versions=None,
        )
        if not version and not force:
            raise ValueError(f"Missing dataset version from input for dataset {name}")
        if version and not dataset.has_version(version):
            raise DatasetInvalidVersionError(
                f"Dataset {name} doesn't have version {version}"
            )

        versions = [version] if version else [v.version for v in dataset.all_versions]
        for ver in versions:
            v = dataset.get_version(ver)
            # keep_metadata only has meaning for user-facing datasets whose
            # version reached COMPLETE; elsewhere there's no semver/lineage
            # to preserve, so downgrade to wipe transparently.
            effective_keep = (
                keep_metadata
                and not dataset.is_internal
                and (v.status == DatasetStatus.COMPLETE or v.is_removed)
            )
            if force:
                # Bulk sweep: one stuck version (interrupted removal by another
                # caller/GC) shouldn't abort removal of the rest.
                try:
                    self.remove_dataset_version(
                        dataset,
                        ver,
                        keep_metadata=effective_keep,
                    )
                except DataChainError as e:
                    logger.warning(
                        "Failed to remove dataset %s version %s: %s",
                        dataset.name,
                        ver,
                        e,
                    )
            else:
                self.remove_dataset_version(
                    dataset,
                    ver,
                    keep_metadata=effective_keep,
                )

    def edit_dataset(
        self,
        name: str,
        project: Project | None = None,
        new_name: str | None = None,
        description: str | None = None,
        attrs: list[str] | None = None,
    ) -> DatasetRecord:
        update_data = {}
        if new_name:
            DatasetRecord.validate_name(new_name)
            update_data["name"] = new_name
        if description is not None:
            update_data["description"] = description
        if attrs is not None:
            update_data["attrs"] = attrs  # type: ignore[assignment]

        dataset = self.get_dataset(
            name,
            namespace_name=project.namespace.name if project else None,
            project_name=project.name if project else None,
            versions=None,
        )
        return self.update_dataset(dataset, **update_data)

    def ls(
        self,
        sources: list[str],
        fields: Iterable[str],
        update=False,
        skip_indexing=False,
        *,
        client_config=None,
        _prepared_listings: dict[str, str] | None = None,
    ) -> Iterator[tuple[DataSource, Iterable[tuple]]]:
        with self.enlist_sources(
            sources,
            update,
            skip_indexing=skip_indexing,
            client_config=client_config,
            _prepared_listings=_prepared_listings,
        ) as data_sources:
            if data_sources is None:
                return

            for source in data_sources:
                yield source, source.ls(fields)

    def _instantiate_dataset(
        self,
        ds_uri: str,
        output: str,
        force: bool,
        client_config: dict | None,
    ) -> None:
        """Copy dataset files to *output* directory."""
        assert output, "output must be provided when instantiating a dataset"
        self.cp(
            [ds_uri],
            output,
            force=force,
            client_config=client_config,
        )
        print(f"Dataset {ds_uri} instantiated locally to {output}")

    def pull_dataset(  # noqa: C901, PLR0915, PLR0912
        self,
        remote_ds_uri: str,
        output: str | None = None,
        local_ds_name: str | None = None,
        local_ds_version: str | None = None,
        cp: bool = False,
        force: bool = False,
        *,
        client_config=None,
    ) -> None:
        if cp and not output:
            raise ValueError("Please provide output directory for instantiation")

        from datachain.remote.studio import StudioClient

        studio_client = StudioClient()

        try:
            (remote_namespace, remote_project, remote_ds_name, version) = (
                parse_dataset_uri(remote_ds_uri)
            )
        except ValueError as e:
            raise DataChainError("Error when parsing dataset uri") from e

        if not remote_namespace or not remote_project:
            raise DataChainError(
                f"Invalid fully qualified dataset name {remote_ds_name}, namespace"
                f" or project missing"
            )

        if local_ds_name:
            local_namespace, local_project, local_ds_name = parse_dataset_name(
                local_ds_name
            )
            if local_namespace and local_namespace != remote_namespace:
                raise DataChainError(
                    "Local namespace must be the same to remote namespace"
                )
            if local_project and local_project != remote_project:
                raise DataChainError("Local project must be the same to remote project")

        remote_ds = self.get_remote_dataset(
            remote_namespace, remote_project, remote_ds_name
        )

        try:
            # if version is not specified in uri, take the latest one
            if not version:
                version = remote_ds.latest_version
                print(f"Version not specified, pulling the latest one (v{version})")
                # updating dataset uri with latest version
                remote_ds_uri = create_dataset_uri(
                    remote_ds.name,
                    remote_ds.project.namespace.name,
                    remote_ds.project.name,
                    version,
                )
            remote_ds_version = remote_ds.get_version(version)
        except (DatasetVersionNotFoundError, StopIteration) as exc:
            raise DataChainError(
                f"Dataset {remote_ds_name} doesn't have version {version} on server"
            ) from exc

        if remote_ds_version.status != DatasetStatus.COMPLETE:
            raise DataChainError(
                f"Dataset {remote_ds_name} version {version} is not complete on server"
            )

        if remote_ds_version.is_external:
            if cp:
                raise DataChainError(
                    "Instantiating external dataset versions with cp=True "
                    "is not supported"
                )
            try:
                self._validate_storage(remote_ds_version.storage, complete=True)
            except ValueError as exc:
                raise DataChainError(str(exc)) from exc

        local_ds_name = local_ds_name or remote_ds.name
        local_ds_version = local_ds_version or remote_ds_version.version

        local_ds_uri = create_dataset_uri(
            local_ds_name,
            remote_ds.project.namespace.name,
            remote_ds.project.name,
            local_ds_version,
        )

        lock_dir = os.path.join(DataChainDir.find().tmp, "pull-locks")
        lock_path = os.path.join(lock_dir, f"{remote_ds_version.uuid}.lock")
        with interprocess_file_lock(
            lock_path,
            wait_message=(
                "Another pull for this dataset version is already in progress. "
                "Waiting for it to finish..."
            ),
        ):
            # Check for existing dataset with the same UUID and reuse or cleanup.
            # The lock ensures we don't delete an in-flight version from another
            # concurrent pull.
            def check_can_replace(ds_name: str, v: Any, u: str) -> None:
                if v.is_removed:
                    raise DataChainError(
                        f"Cannot pull into {u}: that version was "
                        "previously removed locally. Pull into a different "
                        "version. To inspect the removed version, run "
                        f"'datachain dataset ls {ds_name} --include-removed'."
                    )

            try:
                ds = self.metastore.get_dataset_by_version_uuid(
                    remote_ds_version.uuid,
                    include_incomplete=True,
                )
                ver = ds.get_version_by_uuid(remote_ds_version.uuid)
                if ver.status == DatasetStatus.COMPLETE:
                    ds_uri = create_dataset_uri(
                        ds.name,
                        ds.project.namespace.name,
                        ds.project.name,
                        ver.version,
                    )
                    print(f"Dataset already available locally as {ds_uri}")
                    if cp:
                        assert output is not None
                        self._instantiate_dataset(ds_uri, output, force, client_config)
                    return

                check_can_replace(
                    ds.name,
                    ver,
                    create_dataset_uri(
                        ds.name,
                        ds.project.namespace.name,
                        ds.project.name,
                        ver.version,
                    ),
                )
                print("Cleaning up stale existing dataset version")
                self.remove_dataset_version(ds, ver.version, keep_metadata=False)
            except DatasetNotFoundError:
                pass

            # Create namespace and project if doesn't exist
            print(
                f"Creating namespace {remote_ds.project.namespace.name} and project"
                f" {remote_ds.project.name}"
            )

            namespace = self.metastore.create_namespace(
                remote_ds.project.namespace.name,
                description=remote_ds.project.namespace.descr,
                uuid=remote_ds.project.namespace.uuid,
                validate=False,
            )
            project = self.metastore.create_project(
                namespace.name,
                remote_ds.project.name,
                description=remote_ds.project.descr,
                uuid=remote_ds.project.uuid,
                validate=False,
            )

            # Check if target name+version is already occupied by a different UUID
            try:
                local_dataset = self.get_dataset(
                    local_ds_name,
                    namespace_name=namespace.name,
                    project_name=project.name,
                    versions=None,
                    include_incomplete=True,
                )
                if local_dataset.has_version(local_ds_version):
                    local_ver = local_dataset.get_version(local_ds_version)
                    check_can_replace(local_dataset.name, local_ver, local_ds_uri)
                    if local_ver.status != DatasetStatus.COMPLETE:
                        # Stale incomplete version from a different UUID —
                        # clean it up so this pull can proceed.
                        print(
                            "Cleaning up stale incomplete version "
                            f"(uuid={local_ver.uuid})"
                        )
                        self.remove_dataset_version(
                            local_dataset, local_ds_version, keep_metadata=False
                        )
                    else:
                        raise DataChainError(
                            f"Local dataset {local_ds_uri} already exists with"
                            " different uuid, please choose different local"
                            " dataset name or version"
                        )
            except DatasetNotFoundError:
                pass

            schema = parse_schema(remote_ds_version.schema)
            columns = tuple(
                sa.Column(n, t) for n, t in schema.items() if n != "sys__id"
            )

            if remote_ds_version.is_external:
                local_ds = self.create_dataset(
                    local_ds_name,
                    project,
                    local_ds_version,
                    query_script=remote_ds_version.query_script,
                    columns=columns,
                    feature_schema=remote_ds_version.feature_schema,
                    validate_version=False,
                    uuid=remote_ds_version.uuid,
                    content_hash=remote_ds_version.content_hash,
                    storage=remote_ds_version.storage,
                )
                self.complete_dataset_version(
                    local_ds,
                    local_ds_version,
                    error_message=remote_ds_version.error_message,
                    error_stack=remote_ds_version.error_stack,
                    script_output=remote_ds_version.script_output,
                    num_objects=remote_ds_version.num_objects,
                    size=remote_ds_version.size,
                    preview=remote_ds_version.preview or [],
                    storage=remote_ds_version.storage,
                )
                print(f"Dataset {remote_ds_uri} saved locally as {local_ds_uri}")
                return

            with tqdm(
                desc=f"Saving dataset {remote_ds_uri} locally: ",
                unit=" rows",
                unit_scale=True,
                unit_divisor=1000,
                total=remote_ds_version.num_objects,  # type: ignore [union-attr]
                leave=False,
            ) as dataset_save_progress_bar:
                # Phase 1: Create temporary staging table (no metadata yet)
                # If the process is killed here, only an orphaned tmp_ table remains,
                # which will be cleaned up by 'datachain gc'
                temp_table_name = self.warehouse.temp_table_name()
                self.warehouse.create_dataset_rows_table(
                    temp_table_name, columns=columns
                )

                # asking remote to export dataset rows table to s3 and to return signed
                # urls of exported parts, which are in parquet format
                export_response = studio_client.export_dataset_table(
                    remote_ds, remote_ds_version.version
                )
                if not export_response.ok:
                    with suppress(Exception):
                        self.warehouse.cleanup_tables([temp_table_name])
                    raise DataChainError(export_response.message)

                export_data = export_response.data
                export_id = export_data["export_id"]
                signed_urls: list[str] = export_data["signed_urls"]

                # Phase 2: Download data into temporary table
                if signed_urls:
                    with self.warehouse.clone() as warehouse:
                        rows_fetcher = DatasetRowsFetcher(
                            warehouse=warehouse,
                            temp_table_name=temp_table_name,
                            export_id=export_id,
                            schema=schema,
                            studio_client=studio_client,
                            progress_bar=dataset_save_progress_bar,
                        )

                        try:
                            batches = _round_robin_batch(
                                signed_urls, PULL_DATASET_MAX_THREADS
                            )
                            rows_fetcher.run(iter(batches), dataset_save_progress_bar)
                        except Exception:
                            with suppress(Exception):
                                self.warehouse.cleanup_tables([temp_table_name])
                            raise

                # Phase 3: Commit — create metadata, rename table, mark complete.
                # Not truly atomic (multi-step), but the next pull (under the same
                # UUID lock) will clean up any partial state.
                try:
                    local_ds = self.create_dataset(
                        local_ds_name,
                        project,
                        local_ds_version,
                        query_script=remote_ds_version.query_script,
                        columns=columns,
                        feature_schema=remote_ds_version.feature_schema,
                        validate_version=False,
                        uuid=remote_ds_version.uuid,
                    )

                    final_table_name = self.warehouse.dataset_table_name(
                        local_ds, local_ds_version
                    )
                    temp_table = self.warehouse.get_table(temp_table_name)
                    self.warehouse.rename_table(temp_table, final_table_name)

                    self.complete_dataset_version(
                        local_ds,
                        local_ds_version,
                        error_message=remote_ds_version.error_message,
                        error_stack=remote_ds_version.error_stack,
                        script_output=remote_ds_version.script_output,
                    )
                except Exception:
                    with suppress(Exception):
                        self.warehouse.cleanup_tables([temp_table_name])
                    logger.debug(
                        "Failed to finalize pulled dataset %s (%s@%s)",
                        remote_ds_version.uuid,
                        local_ds_name,
                        local_ds_version,
                        exc_info=True,
                    )
                    print(
                        "Pull failed while finalizing the local dataset. "
                        "Retry the pull; if it keeps failing, run 'datachain gc' "
                        "to clean up incomplete state.",
                        file=sys.stderr,
                    )
                    raise

            print(f"Dataset {remote_ds_uri} saved locally as {local_ds_uri}")

            if cp:
                assert output is not None
                self._instantiate_dataset(local_ds_uri, output, force, client_config)

    def clone(
        self,
        sources: list[str],
        output: str,
        force: bool = False,
        update: bool = False,
        recursive: bool = False,
        no_glob: bool = False,
        no_cp: bool = False,
        *,
        client_config=None,
    ) -> None:
        """
        This command takes cloud path(s) and duplicates files and folders in
        them into the dataset folder.
        It also adds those files to a dataset in database, which is
        created if doesn't exist yet
        """
        if not no_cp:
            self.cp(
                sources,
                output,
                force=force,
                update=update,
                recursive=recursive,
                no_glob=no_glob,
                no_cp=no_cp,
                client_config=client_config,
            )
        else:
            # since we don't call cp command, which does listing implicitly,
            # it needs to be done here
            with self.enlist_sources(
                sources,
                update,
                client_config=client_config,
            ):
                pass

        self.create_dataset_from_sources(
            output,
            sources,
            self.metastore.default_project,
            client_config=client_config,
            recursive=recursive,
        )

    def cp(
        self,
        sources: list[str],
        output: str,
        force: bool = False,
        update: bool = False,
        recursive: bool = False,
        no_cp: bool = False,
        no_glob: bool = False,
        *,
        client_config: dict | None = None,
    ) -> None:
        """
        This function copies files from cloud sources to local destination directory
        If cloud source is not indexed, or has expired index, it runs indexing
        """
        node_groups = self.enlist_sources_grouped(
            sources,
            update,
            no_glob,
            client_config=client_config,
        )
        try:
            always_copy_dir_contents, copy_to_filename = prepare_output_for_cp(
                node_groups, output, force, no_cp
            )
            total_size, total_files = collect_nodes_for_cp(node_groups, recursive)
            if not total_files:
                return

            desc_max_len = max(len(output) + 16, 19)
            bar_format = (
                "{desc:<"
                f"{desc_max_len}"
                "}{percentage:3.0f}%|{bar}| {n_fmt:>5}/{total_fmt:<5} "
                "[{elapsed}<{remaining}, {rate_fmt:>8}]"
            )

            if not no_cp:
                with get_download_bar(bar_format, total_size) as pbar:
                    for node_group in node_groups:
                        node_group.download(recursive=recursive, pbar=pbar)

            instantiate_node_groups(
                node_groups,
                output,
                bar_format,
                total_files,
                force,
                recursive,
                no_cp,
                always_copy_dir_contents,
                copy_to_filename,
            )
        finally:
            for node_group in node_groups:
                with suppress(Exception):
                    node_group.close()

    def du(
        self,
        sources,
        depth=0,
        update=False,
        *,
        client_config=None,
    ) -> Iterable[tuple[str, float]]:
        with self.enlist_sources(
            sources,
            update,
            client_config=client_config,
        ) as matched_sources:
            if matched_sources is None:
                return

            def du_dirs(src, node, subdepth):
                if subdepth > 0:
                    subdirs = src.listing.get_dirs_by_parent_path(node.path)
                    for sd in subdirs:
                        yield from du_dirs(src, sd, subdepth - 1)
                yield (
                    src.get_node_uri(node),
                    src.listing.du(node)[0],
                )

            for src in matched_sources:
                if src.listing is None:
                    yield src.get_node_uri(src.node), src.node.size
                else:
                    yield from du_dirs(src, src.node, depth)

    def find(
        self,
        sources,
        update=False,
        names=None,
        inames=None,
        paths=None,
        ipaths=None,
        size=None,
        typ=None,
        columns=None,
        *,
        client_config=None,
    ) -> Iterator[str]:
        with self.enlist_sources(
            sources,
            update,
            client_config=client_config,
        ) as matched_sources:
            if matched_sources is None:
                return

            if not columns:
                columns = ["path"]
            field_set = set()
            for column in columns:
                if column == "du":
                    field_set.add("dir_type")
                    field_set.add("size")
                    field_set.add("path")
                elif column == "name":
                    field_set.add("path")
                elif column == "path":
                    field_set.add("dir_type")
                    field_set.add("path")
                elif column == "size":
                    field_set.add("size")
                elif column == "type":
                    field_set.add("dir_type")
            fields = list(field_set)
            field_lookup = {f: i for i, f in enumerate(fields)}
            for src in matched_sources:
                if src.listing is not None:
                    results = src.listing.find(
                        src.node, fields, names, inames, paths, ipaths, size, typ
                    )
                elif matches_find_filters(
                    src.node, names, inames, paths, ipaths, size, typ
                ):
                    results = [tuple(getattr(src.node, f) for f in fields)]
                else:
                    results = []
                for row in results:
                    yield "\t".join(
                        find_column_to_str(row, field_lookup, src, column)
                        for column in columns
                    )

    def index(
        self,
        sources,
        update=False,
        *,
        client_config=None,
    ) -> None:
        with self.enlist_sources(
            sources,
            update,
            client_config=client_config,
            only_index=True,
        ):
            pass

    def cleanup_checkpoints(self, ttl_seconds: int | None = None) -> int:
        """Clean up outdated checkpoints and their associated UDF tables.

        Algorithm:
        1. Atomically mark expired checkpoints as EXPIRED (single query) —
           prevents running jobs from using them via find_checkpoint.
           Then collect all EXPIRED checkpoints and determine which run
           groups have no remaining ACTIVE checkpoints.
        2. Remove output/partial tables using exact names from checkpoints
        3. For fully-inactive run groups: remove shared input tables
        4. Mark checkpoints as DELETED
        """
        if ttl_seconds is None:
            ttl_seconds = CHECKPOINTS_TTL

        ttl_threshold = datetime.now(UTC) - timedelta(seconds=ttl_seconds)

        # Expire + collect everything in one metastore call
        checkpoints, inactive_group_ids = self.metastore.expire_checkpoints(
            ttl_threshold
        )
        if not checkpoints:
            return 0

        logger.info(
            "Cleaning %d expired checkpoints across %d inactive run groups",
            len(checkpoints),
            len(inactive_group_ids),
        )

        # Remove output/partial tables using exact names from checkpoints
        output_tables = [ch.table_name for ch in checkpoints]
        for ch in checkpoints:
            if ch.partial:
                output_tables.append(parts_table_name(ch.table_name))
                output_tables.extend(
                    self.warehouse.db.list_tables(pattern=f"{ch.table_name}_%")
                )
        output_tables = list(dict.fromkeys(output_tables))
        if output_tables:
            logger.info(
                "Removing %d UDF output tables: %s", len(output_tables), output_tables
            )
            self.warehouse.cleanup_tables(output_tables)

        # Partition tables — job-scoped, filter by expired job IDs
        expired_job_ids = {ch.job_id for ch in checkpoints}
        all_partition_tables = self.warehouse.db.list_tables(
            pattern=Checkpoint.partition_table_pattern()
        )
        partition_tables = [
            t
            for t in all_partition_tables
            if any(job_id in t for job_id in expired_job_ids)
        ]
        if partition_tables:
            logger.info(
                "Removing %d partition tables: %s",
                len(partition_tables),
                partition_tables,
            )
            self.warehouse.cleanup_tables(partition_tables)

        # Shared input tables — only when entire run group is inactive
        for group_id in inactive_group_ids:
            input_tables = self.warehouse.db.list_tables(
                pattern=Checkpoint.input_table_pattern(group_id)
            )
            if input_tables:
                logger.info(
                    "Removing %d shared input tables: %s",
                    len(input_tables),
                    input_tables,
                )
                self.warehouse.cleanup_tables(input_tables)

        self.metastore.update_checkpoints(
            [ch.id for ch in checkpoints], status=CheckpointStatus.DELETED
        )

        logger.info(
            "Checkpoint cleanup complete: removed %d checkpoints",
            len(checkpoints),
        )
        return len(checkpoints)
