import asyncio
import functools
import importlib
import io
import logging
import multiprocessing
import os
import posixpath
import re
import shutil
from abc import ABC, abstractmethod
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Iterator,
    Sequence,
)
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, BinaryIO, ClassVar, Literal, NamedTuple
from urllib.parse import urlparse

from dvc_objects.fs.system import reflink
from fsspec import Callback
from fsspec.asyn import get_loop, sync
from fsspec.callbacks import DEFAULT_CALLBACK
from fsspec.config import apply_config
from fsspec.spec import AbstractBufferedFile

from datachain.cache import Cache
from datachain.client.fileslice import FileWrapper
from datachain.fs.utils import is_win_local_path
from datachain.nodes_fetcher import NodesFetcher
from datachain.nodes_thread_pool import NodeChunk
from datachain.progress import tqdm

from .ranges import LIST_WORKERS, Page, RangeListing

if TYPE_CHECKING:
    from fsspec.spec import AbstractFileSystem

    from datachain.client.writeconfig import WriteConfig
    from datachain.dataset import StorageURI
    from datachain.lib.file import File, FileChangedError


logger = logging.getLogger("datachain")

FETCH_WORKERS = 100
DELIMITER = "/"  # Path delimiter.

DATA_SOURCE_URI_PATTERN = re.compile(r"^[\w]+:\/\/.*$")
CLOUD_STORAGE_PROTOCOLS = {"s3", "gs", "az", "hf"}
_CONTENT_RANGE = re.compile(r"bytes (\d+)-(-?\d+)/(\d+|\*)", re.IGNORECASE)
# the fsspec caches that keep no bytes of a fetch that failed
_CHECKED_CACHES = {"none", "readahead", "adaptive"}

ResultQueue = asyncio.Queue[Sequence[Any] | None]


@dataclass
class ScanState:
    """Scan-local listing state, isolated across concurrent scans on one client."""

    versions_complete: bool | None = None


_SCAN_STATE: ContextVar[ScanState | None] = ContextVar("_SCAN_STATE", default=None)
_SCAN_UNVERSIONED: ContextVar[bool | None] = ContextVar(
    "_SCAN_UNVERSIONED", default=None
)


_BOOL_STRINGS = {
    "true": True,
    "1": True,
    "yes": True,
    "on": True,
    "false": False,
    "0": False,
    "no": False,
    "off": False,
}


def _parse_bool_option(value: Any, *, name: str = "boolean option") -> bool | None:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        parsed = _BOOL_STRINGS.get(value.strip().lower())
        if parsed is not None:
            return parsed
    raise ValueError(f"Invalid boolean value for {name!r}: {value!r}")


def is_cloud_uri(uri: str) -> bool:
    protocol = urlparse(uri).scheme
    return protocol in CLOUD_STORAGE_PROTOCOLS


class Bucket(NamedTuple):
    name: str
    uri: "StorageURI"
    created: datetime | None


class BucketStatus(NamedTuple):
    exists: bool
    access: Literal["anonymous", "authenticated", "denied"]
    error: str | None = None


_CLIENTS = {
    "s3": (".s3", "ClientS3"),
    "gs": (".gcs", "GCSClient"),
    "az": (".azure", "AzureClient"),
    "file": (".local", "FileClient"),
    "hf": (".hf", "HfClient"),
    "http": (".http", "HTTPClient"),
    "https": (".http", "HTTPSClient"),
}


class _CheckedFile(AbstractBufferedFile):
    """A listed file, read in ranges that ``Client._checked_fetch`` checks."""

    _checked = False  # whether a response has been checked

    def __init__(self, client: "Client", file: "File", fetch, loc: int, **kwargs):
        self._client, self._file, self._fetch = client, file, fetch
        self._listed_version = file.version
        super().__init__(client.fs, file.get_fs_path(), size=file.size, **kwargs)
        self.loc = loc

    def __reduce__(self):
        from datachain.lib.file import File

        reopen = self._client._checked_file
        cache_type = self.cache.name if self.cache else "none"
        # the file as listed, which tells how responses are checked, and the
        # version the stream reads on from
        f = self._file
        listed = File(
            source=f.source,
            path=f.path,
            size=f.size,
            etag=f.etag,
            md5=f.md5 if f._has_inherited_md5() else "",
            version=self._listed_version,
        )
        return reopen, (listed, cache_type, self.blocksize, self.loc, f.version)

    def _fetch_range(self, start: int, end: int) -> bytes:
        data = sync(self.fs.loop, self._fetch, start, end)
        self._checked = True
        return data

    def read(self, length=-1):
        data = super().read(length)
        # the listed size is the end of the file once a response agrees with it
        if not data and not self._checked:
            # a read of no bytes checks the file without reading it
            self._fetch_range(self.size if length == 0 else self.size - 1, self.size)
        return data


class Client(ABC):
    _REQUIRE_VERSIONS = "_datachain_require_versions"
    MAX_THREADS = multiprocessing.cpu_count()
    FS_CLASS: ClassVar[type["AbstractFileSystem"]]
    PREFIX: ClassVar[str]
    protocol: ClassVar[str]
    # client_config keys this backend treats as credentials.
    CREDENTIAL_KEYS: ClassVar[frozenset[str]] = frozenset()
    LIST_PAGE_SIZE: ClassVar[int] = 1000
    # True when the bytes at a version id are never replaced, only appended to.
    # Then a changed size means the file changed, and a changed etag alone doesn't.
    PINNED_VERSION_IS_IMMUTABLE: ClassVar[bool] = False
    SUPPORTS_MD5: ClassVar[bool] = False
    READS_CHECKED: ClassVar[bool] = False  # whether it has ``_checked_fetch``
    NEEDS_PREFETCH: ClassVar[bool] = True
    # Set by a listing writer: what a listing child makes of a page's rows before
    # sending them, a picklable function. The parent's own pages stay rows. One
    # for all scans of the client: a scan's row filter goes with its requests.
    encode_page: Callable[[list], Any] | None = None

    @classmethod
    def _apply_config(cls, client_config: dict[str, Any]) -> dict[str, Any]:
        return apply_config(cls.FS_CLASS, client_config)

    @classmethod
    def has_explicit_credentials(cls, client_config: dict | None) -> bool:
        """True if client_config supplies credentials for this backend."""
        if not client_config:
            return False
        return any(client_config.get(k) is not None for k in cls.CREDENTIAL_KEYS)

    def __init__(self, name: str, fs_kwargs: dict[str, Any], cache: Cache) -> None:
        self.name = name
        self.fs_kwargs = fs_kwargs
        self._fs: AbstractFileSystem | None = None
        self.cache = cache
        self.uri = self.storage_uri(self.name)

    @staticmethod
    def format_etag(etag: str) -> str:
        """Render an etag (e.g. for error messages).

        Default matches ``dc.show()`` / Studio (the stored string). Backends that
        encode extra meaning in the etag (local mtime) override this.
        """
        return str(etag)

    @staticmethod
    def get_implementation(url: str | os.PathLike[str]) -> type["Client"]:
        url = os.fspath(url)
        protocol = urlparse(url).scheme
        if not protocol or is_win_local_path(url):
            protocol = "file"
        try:
            module, name = _CLIENTS[protocol]
        except KeyError:
            raise NotImplementedError(f"Unsupported protocol: {protocol}") from None
        return getattr(importlib.import_module(module, __package__), name)

    @staticmethod
    def is_data_source_uri(name: str) -> bool:
        # Returns True if name is one of supported data sources URIs, e.g s3 bucket
        return DATA_SOURCE_URI_PATTERN.match(name) is not None

    @staticmethod
    def validate_file_path(path: str) -> None:
        """Validate a relative object path for this backend.

        Raises ``ValueError`` for paths that are empty, end with ``/``, or
        contain ``.`` / ``..`` segments.  Subclasses extend this with
        backend-specific rules (e.g. local-filesystem restrictions).
        """
        if not path:
            raise ValueError("path must not be empty")
        if path.endswith("/"):
            raise ValueError("path must not be a directory")
        parts = path.split("/")
        if any(part in (".", "..") for part in parts):
            raise ValueError("path must not contain '.' or '..'")

    @classmethod  # noqa: B027
    def validate_source(cls, source: str) -> None:
        """Validate the source URI for this backend."""

    @staticmethod
    def parse_url(source: str) -> tuple["StorageURI", str]:
        cls = Client.get_implementation(source)
        storage_name, rel_path = cls.split_url(source)
        return cls.storage_uri(storage_name), rel_path

    @staticmethod
    def get_client(source: str | os.PathLike[str], cache: Cache, **kwargs) -> "Client":
        cls = Client.get_implementation(source)
        storage_url, _ = cls.split_url(os.fspath(source))
        if os.name == "nt":
            storage_url = storage_url.removeprefix("/")
        cls.validate_source(os.fspath(source))
        return cls.from_name(storage_url, cache, kwargs)

    @classmethod
    def create_fs(cls, **kwargs) -> "AbstractFileSystem":
        kwargs.setdefault("version_aware", True)
        fs = cls.FS_CLASS(**kwargs)
        fs.invalidate_cache()
        return fs

    @classmethod
    def from_name(
        cls,
        name: str,
        cache: Cache,
        kwargs: dict[str, Any],
    ) -> "Client":
        return cls(name, kwargs, cache)

    @classmethod
    def from_source(
        cls,
        uri: "StorageURI",
        cache: Cache,
        **kwargs,
    ) -> "Client":
        return cls(cls.FS_CLASS._strip_protocol(uri), kwargs, cache)

    @classmethod
    def ls_buckets(cls, **kwargs) -> Iterator[Bucket]:
        from datachain.dataset import StorageURI

        for entry in cls.create_fs(**kwargs).ls(cls.PREFIX, detail=True):
            name = entry["name"].rstrip("/")
            yield Bucket(
                name=name,
                uri=StorageURI(f"{cls.PREFIX}{name}"),
                created=entry.get("CreationDate"),
            )

    @classmethod
    def bucket_status(cls, name: str, **kwargs) -> "BucketStatus":
        """Check bucket existence and access level without listing objects.

        Returns a BucketStatus with:
          - exists: whether the bucket/container exists
          - access: 'anonymous' | 'authenticated' | 'denied'

        Network errors propagate as exceptions.
        """
        raise NotImplementedError(f"bucket_status is not supported for {cls.__name__}")

    @classmethod
    def is_root_url(cls, url) -> bool:
        return url == cls.PREFIX

    @classmethod
    def storage_uri(cls, storage_name: str) -> "StorageURI":
        """Build a :class:`StorageURI` by prepending the protocol to *storage_name*."""
        from datachain.dataset import StorageURI

        return StorageURI(f"{cls.PREFIX}{storage_name}")

    @classmethod
    def split_url(cls, url: str) -> tuple[str, str]:
        """
        Splits the URL into two pieces:
        1. bucket name without protocol (everything up until the first /)
        2. path which is the rest of URL starting from bucket name
        e.g s3://my-bucket/animals/dogs -> (my-bucket, animals/dogs)
        """
        fill_path = url[len(cls.PREFIX) :]
        path_split = fill_path.split("/", 1)
        bucket = path_split[0]
        path = path_split[1] if len(path_split) > 1 else ""
        return bucket, path

    @property
    def fs(self) -> "AbstractFileSystem":
        if not self._fs:
            kwargs = self.fs_kwargs.copy()
            kwargs.pop(self._REQUIRE_VERSIONS, None)
            self._fs = self.create_fs(**kwargs)
        return self._fs

    async def _get_fs(self) -> "AbstractFileSystem":
        return self.fs

    def url(
        self,
        path: str,
        expires: int = 3600,
        version_id: str | None = None,
        **kwargs,
    ) -> str:
        self.validate_file_path(path)
        kwargs.update(self._version_kwargs(version_id))
        return self.fs.sign(self.get_uri(path), expiration=expires, **kwargs)

    async def _get_current_file(self, file: "File") -> "File":
        full_path = self._path_with_version(file.get_fs_path(), file.version)
        fs = await self._get_fs()
        info = await fs._info(full_path, **self._file_info_kwargs(file.version))
        return self.info_to_file(info, file.path)

    async def get_current_etag(self, file: "File") -> str:
        return (await self._get_current_file(file)).etag

    def get_file_info(self, path: str, version_id: str | None = None) -> "File":
        self.validate_file_path(path)
        full_path = self._path_with_version(self.get_uri(path), version_id)
        info = sync(
            get_loop(),
            self.fs._info,
            full_path,
            **self._file_info_kwargs(version_id),
        )
        return self.info_to_file(info, path)

    async def get_size(self, file: "File") -> int:
        full_path = self._path_with_version(file.get_fs_path(), file.version)
        fs = await self._get_fs()
        info = await fs._info(full_path, **self._version_kwargs(file.version))
        size = info.get("size")
        if size is None:
            raise FileNotFoundError(full_path)
        return int(size)

    async def get_file(
        self,
        lpath,
        rpath,
        callback,
        version_id: str | None = None,
        expected_size: int | None = None,
    ):
        fs = await self._get_fs()
        return await fs._get_file(
            self._path_with_version(lpath, version_id),
            rpath,
            callback=callback,
            **self._version_kwargs(version_id),
        )

    async def scandir(
        self,
        start_prefix: str,
        method: str = "default",
        *,
        queue_size: int = 2 * LIST_WORKERS,
        **scan: Any,
    ) -> AsyncGenerator[Sequence[Any], None]:
        """Pages of entries: ``FileRow`` rows from a range listing, ``File``
        objects otherwise. ``scan`` is a ``RangeListing``'s ``glob`` and ``keep``."""
        try:
            impl = getattr(self, f"_fetch_{method}")
        except AttributeError:
            raise ValueError(f"Unknown indexing method '{method}'") from None
        result_queue: ResultQueue = asyncio.Queue(queue_size)

        async def listing() -> None:
            try:
                await impl(start_prefix, result_queue, **scan)
            except BaseException as e:
                # the reader stops at None, unless it cancelled this task itself
                task = asyncio.current_task()
                if not (isinstance(e, asyncio.CancelledError) and task.cancelling()):  # type: ignore[union-attr]
                    await result_queue.put(None)
                raise
            await result_queue.put(None)

        main_task = get_loop().create_task(listing())
        try:
            while (page := await result_queue.get()) is not None:
                yield page
            await main_task
        finally:
            main_task.cancel()
            await asyncio.gather(main_task, return_exceptions=True)

    @functools.cached_property
    def _dir_requests(self) -> asyncio.Semaphore:
        return asyncio.Semaphore(FETCH_WORKERS)

    async def _fetch_nested(self, start_prefix: str, result_queue: ResultQueue) -> None:
        progress_bar = tqdm(desc=f"Listing {self.uri}", unit=" objects", leave=False)
        loop = get_loop()

        queue: asyncio.Queue[str] = asyncio.Queue()
        queue.put_nowait(start_prefix)

        async def process(queue) -> None:
            while True:
                prefix = await queue.get()
                try:
                    subdirs = await self._fetch_dir(prefix, progress_bar, result_queue)
                    for subdir in subdirs:
                        queue.put_nowait(subdir)
                except Exception:
                    while not queue.empty():
                        queue.get_nowait()
                        queue.task_done()
                    raise

                finally:
                    queue.task_done()

        workers: list[asyncio.Task] = []
        try:
            workers = [loop.create_task(process(queue)) for _ in range(FETCH_WORKERS)]
            await queue.join()
            for worker in workers:
                if worker.done() and (exc := worker.exception()):
                    raise exc
        finally:
            for worker in workers:
                worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            progress_bar.close()

    async def _fetch_default(
        self, start_prefix: str, result_queue: ResultQueue
    ) -> None:
        await self._fetch_nested(start_prefix, result_queue)

    async def _fetch_dir(
        self, prefix: str, pbar, result_queue: ResultQueue
    ) -> set[str]:
        path = f"{self.name}/{prefix}"
        async with self._dir_requests:
            infos = await self.ls_dir(path)
        files = []
        subdirs = set()
        for info in infos:
            full_path = info["name"]
            subprefix = self.rel_path(full_path)
            if prefix.strip(DELIMITER) == subprefix.strip(DELIMITER):
                continue
            if info["type"] == "directory":
                subdirs.add(subprefix)
            else:
                files.append(self.info_to_file(info, subprefix))
        await result_queue.put(files)
        found_count = len(subdirs) + len(files)
        pbar.update(found_count)
        return subdirs

    @staticmethod
    def _is_valid_key(key: str) -> bool:
        """
        Check if the key should be indexed.

        Folder markers (``a/``) and keys with a leading ``/`` are skipped
        (see #2040); keys with ``//`` inside (``a//b``) are kept.
        """
        return not (key.startswith("/") or key.endswith("/"))

    def _is_version_aware(self) -> bool:
        if self._fs is None and not hasattr(type(self), "FS_CLASS"):
            return False
        return getattr(self.fs, "version_aware", False)

    @staticmethod
    def _path_with_version(path: str, version_id: str | None) -> str:
        return path

    def _deleted_row(self, path: str, version: str, last_modified: datetime) -> tuple:
        """A row for a deleted object: ``path`` was deleted at ``last_modified``."""
        from datachain.lib.file import FileRow

        return FileRow(
            self.uri, path, 0, version, "", False, last_modified, is_deleted=True
        )

    def _version_kwargs(self, version_id: str | None) -> dict[str, Any]:
        if version_id:
            return {"version_id": version_id}
        return {}

    @staticmethod
    def _block_size_kwargs(block_size: int | None) -> dict[str, Any]:
        # Hugging Face opens a stream that can't seek for block_size=0.
        if block_size == 0:
            return {"cache_type": "none"}
        return {"block_size": block_size}

    def _file_info_kwargs(self, version_id: str | None = None) -> dict[str, Any]:
        return self._version_kwargs(version_id)

    def _ls_dir_kwargs(self) -> dict[str, Any]:
        if self._is_version_aware():
            return {"versions": True}
        return {}

    async def ls_dir(self, path):
        fs = await self._get_fs()
        return await fs._ls(path, detail=True, **self._ls_dir_kwargs())

    def rel_path(self, path: str) -> str:
        return self.fs.split_path(path)[1]

    def get_uri(self, rel_path: str) -> str:
        """Build a full URI for the given relative path within this client's storage."""
        return f"{self.PREFIX}{self.name}/{rel_path}"

    @abstractmethod
    def info_to_file(self, v: dict[str, Any], path: str) -> "File": ...

    def fetch_nodes(
        self,
        nodes,
        shared_progress_bar=None,
    ) -> None:
        fetcher = NodesFetcher(self, self.MAX_THREADS, self.cache)
        chunk_gen = NodeChunk(self.cache, self.uri, nodes)
        fetcher.run(chunk_gen, shared_progress_bar)

    def instantiate_object(
        self,
        file: "File",
        dst: str,
        progress_bar: tqdm,
        force: bool = False,
    ) -> None:
        file._raise_if_deleted()
        if os.path.exists(dst):
            if force:
                os.remove(dst)
            else:
                progress_bar.close()
                raise FileExistsError(f"Path {dst} already exists")
        self.do_instantiate_object(file, dst)

    def do_instantiate_object(self, file: "File", dst: str) -> None:
        src = self.cache.get_path(file)
        assert src is not None

        try:
            reflink(src, dst)
        except OSError:
            # Default to copy if reflinks are not supported
            shutil.copy2(src, dst)

    def open_object(
        self,
        file: "File",
        use_cache: bool = True,
        cb: Callback = DEFAULT_CALLBACK,
        block_size: int | None = None,
    ) -> BinaryIO:
        """Open a file, including files in tar archives.

        Each read fetches at least `block_size` bytes (by default 50 MiB on S3),
        which suits reading a file in order. With `block_size=0`, each read
        fetches only the bytes asked for, for callers like pyarrow that read a
        few ranges.
        """
        file._raise_if_deleted()
        if use_cache and (cache_path := self.cache.get_path(file)):
            return open(cache_path, mode="rb")
        assert not file.location
        return FileWrapper(self._open_remote(file, block_size), cb)  # type: ignore[return-value]

    def _open_remote(self, file: "File", block_size: int | None = None) -> BinaryIO:
        self.check_unchanged(file)
        return self.fs.open(
            self._path_with_version(file.get_fs_path(), file.version),
            **self._block_size_kwargs(block_size),
            **self._version_kwargs(file.version),
        )

    def _open_checked(self, file: "File", fs_path: str, **open_kwargs: Any) -> BinaryIO:
        file._raise_if_deleted()
        stream = self.fs.open(fs_path, **open_kwargs)
        try:
            self.check_unchanged(file, info=stream.details)
        except BaseException:
            stream.close()
            raise
        return stream

    def _checked_file(
        self,
        file: "File",
        cache_type: str,
        block_size: int | None = None,
        loc: int = 0,
        version: str = "",
    ) -> BinaryIO | None:
        """A stream of the file at ``loc`` that sends nothing until it is read, and
        checks each response as ``check_unchanged`` checks the file. ``version``
        is one to read on from that the file wasn't listed at. None for a file to
        open with ``fs.open``."""
        file._raise_if_deleted()
        file = file.model_copy()  # the caller's file can change while it is read
        if file.size <= 0 or cache_type not in _CHECKED_CACHES:
            return None
        fetch = sync(self.fs.loop, self._checked_fetch, file, True)
        if not fetch:
            return None
        stream = _CheckedFile(
            self,
            file,
            fetch,
            loc,
            block_size=block_size or self.fs.default_block_size,
            cache_type=cache_type,
        )
        file.version = version or file.version  # a fetch reads on from it
        return stream

    def read_checked(self, file: "File", length: int = -1) -> bytes | None:
        """The first ``length`` bytes of the file, or all of it, read in one
        request whose response is checked as ``check_unchanged`` checks the file.
        None for a file to read with ``open_object``. The file must not change
        during the call, nor be in the cache."""
        file._raise_if_deleted()
        checked = self.READS_CHECKED and not file.location and file.size > 0 and length
        if not checked:
            return None
        return sync(self.fs.loop, self._read_checked, file, length)

    async def _read_checked(self, file: "File", length: int) -> bytes | None:
        file._raise_if_deleted()
        fetch = await self._checked_fetch(file, self._is_pinned(file))
        return fetch and await fetch(0, length if length > 0 else None)

    async def _checked_fetch(
        self, file: "File", sized: bool
    ) -> Callable[[int, int | None], Awaitable[bytes | None]] | None:
        """What reads the bytes from ``start`` to ``end``, or to the last one, in
        one checked request. ``sized`` is whether the file must be of the size
        listed. None for a file whose requests cannot be checked. A client whose
        ``_open_remote`` returns a ``_CheckedFile`` also checks the file without
        reading it for ``start == end``."""
        raise NotImplementedError

    async def _checked_body(
        self,
        file: "File",
        sized: bool,
        start: int,
        end: int | None,
        read: Callable[[], Awaitable[bytes]],
        status: int,
        content_range: str | None = None,
        content_length: str | int | None = None,
        etag: str = "",
        version: str | None = None,
        md5: str = "",
    ) -> bytes | None:
        """What a checked fetch returns, out of the response to its request.
        ``read`` gives the body, and is awaited only for a response whose status
        and headers are those of the file as listed. None for a body of no
        known size."""
        other_version = bool(version and file.version and version != file.version)
        declared = None  # -1 for a length that is not one
        if content_length is not None:
            length = str(content_length)
            declared = int(length) if length.isdecimal() else -1
        span = _CONTENT_RANGE.fullmatch(content_range or "")
        if status == 206 and span and end is not None:
            first, last = int(span[1]), int(span[2])
            expected = last + 1 - first
            # an unknown total (-1) is known only where the range stops short
            size = -1 if last + 1 >= end else last + 1
            size = int(span[3]) if span[3] != "*" else size
            # an empty 206 of a store that sends no 416 for a range past the end
            past_the_end = first == start >= size >= 0 and expected == 0
            if past_the_end and declared in (None, 0) and not other_version:
                raise self._past_the_end(file, start)
            valid = (
                first == start <= last
                and last + 1 == (end if size < 0 else min(end, size))
                and declared in (None, expected)
            )
        else:
            # the body of a 200 is complete only against a size it doesn't set
            size = expected = (
                declared if declared is not None else file.size if sized else -1
            )
            valid = status == 200 and content_range is None and declared != -1
            if valid and size < 0 and not other_version:
                return None
        if not valid or other_version:
            asked = "all" if end is None else f"bytes {start}-{end - 1}"
            raise OSError(
                f"{file.source}/{file.path}: unexpected response to a read of "
                f"{asked} (status {status}, Content-Range {content_range!r}, "
                f"Content-Length {content_length!r}, version {version!r})"
            )
        if not self._is_pinned(file) or not version:
            if (
                not self._is_pinned(file)
                and self.SUPPORTS_MD5
                and file._has_inherited_md5()
                and md5
            ):
                if md5 != file.md5:
                    raise self._changed(file, f"md5 was {file.md5}, now {md5}")
            else:
                # a response that doesn't name the version is the file's by its etag
                self._check_etag(file, etag)
        if sized and size >= 0 and size != file.size:
            raise self._changed(file, f"size was {file.size}, now {size}")
        if sized and size < 0 and end is not None and end > file.size:
            raise self._changed(file, f"size was {file.size}, now at least {end}")
        data = await read()
        if len(data) != expected:
            raise OSError(
                f"{file.source}/{file.path}: incomplete response, {len(data)} of "
                f"{expected} bytes"
            )
        return data if status == 206 else data[start:end]

    def upload(
        self,
        data: bytes | bytearray | memoryview | BinaryIO,
        path: str,
        *,
        write_config: "WriteConfig | None" = None,
    ) -> "File":
        """Upload *data* to *path*.

        ``data`` may be:
          - a bytes-like object (``bytes``/``bytearray``/``memoryview``) —
            written in a single ``pipe_file`` call, unless the backend opts out
            of piping (``_can_pipe_upload`` is False) or overrides
            ``_write_object`` (e.g. Azure, which uploads via the SDK).
          - a binary readable stream — copied into the destination via
            ``fs.open(path, 'wb')`` using ``shutil.copyfileobj``. The
            destination handle (an ``AbstractBufferedFile`` on cloud
            backends) flushes a multipart part every ``self.blocksize``
            bytes (e.g. 5 MiB on s3fs), so peak RAM is bounded by the
            backend's part size rather than the file size.

        ``write_config`` carries normalized object metadata (content type,
        content disposition, custom metadata, …) mapped to the backend's
        native write parameters.
        """
        from datachain.client.writeconfig import WriteConfig

        cfg = write_config or WriteConfig()

        if path.startswith(self.PREFIX):
            full_path = path
            _, rel_path = self.split_url(path)
        else:
            rel_path = path
            full_path = self.get_uri(path)

        self.validate_file_path(rel_path)

        parent = posixpath.dirname(full_path)
        self.fs.makedirs(parent, exist_ok=True)

        version = self._write_object(full_path, data, cfg)
        file_info = self.fs.info(full_path, **self._file_info_kwargs(version))
        return self.info_to_file(file_info, rel_path)

    def _write_object(
        self,
        full_path: str,
        data: "bytes | bytearray | memoryview | BinaryIO",
        cfg: "WriteConfig",
    ) -> str | None:
        """Write *data* to *full_path*, applying *cfg*.

        Returns a version id when the write itself produced one, else ``None``
        (the caller then reads the latest). Backends that set metadata through a
        different API (Azure) override this.
        """
        if isinstance(data, (bytes, bytearray, memoryview)) and self._can_pipe_upload():
            self.fs.pipe_file(
                full_path, data, **self._write_kwargs(cfg, streaming=False)
            )
        else:
            src: BinaryIO = (
                io.BytesIO(data)
                if isinstance(data, (bytes, bytearray, memoryview))
                else data
            )
            with self.fs.open(
                full_path, "wb", **self._write_kwargs(cfg, streaming=True)
            ) as dst:
                # Use a larger copy buffer than shutil's 16 KiB default to
                # reduce per-chunk overhead on multi-GB uploads. The
                # destination's blocksize (when exposed by fsspec backends)
                # matches the multipart part size it will flush at, making it
                # a natural choice; fall back to 8 MiB otherwise.
                buf_size = getattr(dst, "blocksize", None) or 8 * 1024 * 1024
                shutil.copyfileobj(src, dst, length=buf_size)
        return None

    @contextmanager
    def open_for_write(
        self, full_path: str, fs_mode: str, cfg: "WriteConfig", binary_kwargs: dict
    ) -> "Iterator[Any]":
        """Yield a writable handle for a write-mode ``File.open``.

        Consumed by :meth:`datachain.lib.file.File.open` in write modes (it is
        the streaming counterpart of :meth:`_write_object`, which handles the
        whole-payload ``upload``). The handle carries the written version on
        ``version_id`` after close; backends that set metadata through a
        different API (Azure) override this.
        """
        kwargs = {**binary_kwargs, **self._write_kwargs(cfg, streaming=True)}
        with self.fs.open(full_path, fs_mode, **kwargs) as handle:
            yield handle

    def _can_pipe_upload(self) -> bool:
        return True

    @staticmethod
    def _write_kwargs(cfg: "WriteConfig", *, streaming: bool) -> dict[str, Any]:
        """Map a :class:`WriteConfig` to native ``fs.open``/``pipe_file`` kwargs.

        Backends with metadata support override this; the base maps nothing and
        rejects the raw ``write_options`` escape hatch, which only S3 forwards.
        """
        cfg.reject_write_options()
        return {}

    def download(self, file: "File", *, callback: Callback = DEFAULT_CALLBACK) -> None:
        sync(get_loop(), functools.partial(self._download, file, callback=callback))

    async def _download(self, file: "File", *, callback: "Callback" = None) -> None:
        file._raise_if_deleted()
        async with self.cache._download_lock(file):
            if self.cache.contains(file):
                # Already in cache, so there's nothing to do.
                return
            await self._put_in_cache(file, callback=callback)

    def put_in_cache(self, file: "File", *, callback: "Callback" = None) -> None:
        sync(get_loop(), functools.partial(self._put_in_cache, file, callback=callback))

    async def _put_in_cache(self, file: "File", *, callback: "Callback" = None) -> None:
        file._raise_if_deleted()
        assert not file.location
        await self._check_unchanged(file)
        await self.cache.download(file, self, callback=callback)

    def check_unchanged(
        self,
        file: "File",
        *,
        info: dict[str, Any] | None = None,
        current: "File | None" = None,
    ) -> None:
        """Fail if the file changed on the source since the catalog listed it."""
        sync(get_loop(), self._check_unchanged, file, info=info, current=current)

    @classmethod
    def is_pinned(cls, file: "File") -> bool:
        """True if *file* is pinned to an immutable version on this backend."""
        return bool(
            file.version and file.version != "null" and cls.PINNED_VERSION_IS_IMMUTABLE
        )

    async def _check_unchanged(
        self,
        file: "File",
        *,
        info: dict[str, Any] | None = None,
        current: "File | None" = None,
    ) -> None:
        # Metadata updates can change a pinned file's etag without changing its
        # bytes, so compare its size instead, which still catches appends. A negative
        # size means it's unknown, so nothing is compared.
        change = ""
        if self._is_pinned(file):
            if file.size >= 0:
                if current is not None:
                    size = current.size
                else:
                    size = (
                        int(info["size"])
                        if info is not None
                        else await self.get_size(file)
                    )
                if size != file.size:
                    change = f"size was {file.size}, now {size}"
        elif self.SUPPORTS_MD5 and file._has_inherited_md5():
            cur = (
                current
                if current is not None
                else (
                    self.info_to_file(info, file.path)
                    if info is not None
                    else await self._get_current_file(file)
                )
            )
            if cur.md5 != file.md5:
                change = f"md5 was {file.md5}, now {cur.md5}"
        elif file.etag:
            if current is not None:
                etag = current.etag
            elif info is not None:
                etag = self.info_to_file(info, file.path).etag
            else:
                etag = await self.get_current_etag(file)
            if etag != file.etag:
                change = (
                    f"etag was {self.format_etag(file.etag)}, "
                    f"now {self.format_etag(etag)}"
                )

        if change:
            raise self._changed(file, change)

    def _check_etag(self, file: "File", etag: str) -> None:
        """Fail unless ``etag``, the strong etag of a response, is the listed one."""
        if not etag or etag != file.etag:
            was = self.format_etag(file.etag)
            now = self.format_etag(etag) if etag else "unknown (no strong etag)"
            raise self._changed(file, f"etag was {was}, now {now}")

    @staticmethod
    def _strong_etag(file: "File") -> bool:
        """Whether the listed etag is one that a response can be checked by."""
        return (
            bool(file.etag) and not file.etag.startswith("W/") and '"' not in file.etag
        )

    def _is_pinned(self, file: "File") -> bool:
        return self.is_pinned(file)

    def _past_the_end(self, file: "File", start: int) -> "FileChangedError":
        """The error for a file that has no byte at ``start``."""
        now = start and f"at most {start}"
        return self._changed(file, f"size was {file.size}, now {now}")

    @staticmethod
    def _changed(file: "File", change: str) -> "FileChangedError":
        from datachain.lib.file import FileChangedError

        return FileChangedError(file.source, file.path, change)


class RangeListedClient(Client):
    """A client that lists in parallel key ranges (``RangeListing``)."""

    LISTS_LEVELS: ClassVar[bool] = False  # whether _list_page takes a delimiter
    NAMES_FOLDERS: ClassVar[bool] = False  # whether it names them (``Page.folders``)
    # lists current objects only: no versions were asked for, or the storage
    # holds or lists none; None until a listing settles it
    _unversioned: bool | None = None
    _versions_complete: bool = False
    _active_scans: int = 0

    @functools.cached_property
    def _active_ranges(self) -> set[RangeListing]:
        return set()

    def _reset_scan_cache(self) -> None:
        """Clear scan-scoped caches once no concurrent scans remain active."""

    def _open_remote(self, file: "File", block_size: int | None = None) -> BinaryIO:
        return self._open_checked(
            file,
            file.get_fs_path(),
            **self._block_size_kwargs(block_size),
            **self._version_kwargs(file.version),
        )

    @staticmethod
    def key_order(key: str) -> Any:
        """The sort key of the order the server lists keys in."""
        return key

    @staticmethod
    def match_glob(pattern: str) -> str | None:
        """A server-side filter that keeps every key the glob ``pattern`` matches,
        ``*`` and ``?`` matching any character; None when the backend has none."""
        return None

    async def _fetch_ranges(
        self, start_prefix: str, result_queue: ResultQueue, **scan: Any
    ) -> None:
        prefix = start_prefix.lstrip(DELIMITER) + DELIMITER if start_prefix else ""
        await self._fetch_prefix(prefix, result_queue, **scan)

    _fetch_default = _fetch_ranges

    async def _settle_versions(self, prefix: str) -> tuple[bool, bool]:
        """Returns ``(unversioned, versions_complete)`` for a listing under
        ``prefix``, before its pages."""
        if not self._is_version_aware():
            if self.fs_kwargs.get(self._REQUIRE_VERSIONS):
                raise ValueError("versions='all' requires version_aware=True")
            return True, False
        return False, True

    async def _settle_scan(self, prefix: str) -> tuple[bool | None, bool]:
        settled: tuple[bool, bool] | None = await self._settle_versions(prefix)
        if settled is None:
            unversioned, versions_complete = (
                self._unversioned,
                self._versions_complete,
            )
        else:
            unversioned, versions_complete = settled
        if (state := _SCAN_STATE.get()) is not None:
            state.versions_complete = versions_complete
        return unversioned, versions_complete

    async def _fetch_prefix(
        self, start_prefix: str, result_queue: ResultQueue, **scan: Any
    ) -> None:
        """Keys that start with ``start_prefix``, which needn't end a folder."""
        from .listing_worker import LIST_PROCESSES, Pool

        prefix = start_prefix.lstrip(DELIMITER)
        self._active_scans += 1
        try:
            unversioned, _ = await self._settle_scan(prefix)
            pool = next(
                (
                    scan.pool
                    for scan in self._active_ranges
                    if scan.pool and scan.unversioned == unversioned
                ),
                None,
            )
            if pool is None and LIST_PROCESSES:
                pool = Pool(self, prefix, LIST_PROCESSES, unversioned=unversioned)
            await RangeListing(
                self, prefix, result_queue, pool, unversioned=unversioned, **scan
            ).run()
        finally:
            self._active_scans -= 1
            if self._active_scans == 0:
                self._reset_scan_cache()

    async def _fetch_level(
        self, start_prefix: str, result_queue: ResultQueue, **scan: Any
    ) -> None:
        """Keys under ``start_prefix`` with no delimiter past it, in parallel key
        ranges: nothing below the level is listed. No child processes: a level
        has few rows to parse."""
        prefix = start_prefix.lstrip(DELIMITER)
        self._active_scans += 1
        try:
            unversioned, _ = await self._settle_scan(prefix)
            await RangeListing(
                self,
                prefix,
                result_queue,
                None,
                DELIMITER,
                unversioned=unversioned,
                **scan,
            ).run()
        finally:
            self._active_scans -= 1
            if self._active_scans == 0:
                self._reset_scan_cache()

    async def has_keys(self, prefix: str) -> bool:
        page = await self._list_page(prefix, "", None, page_size=1)
        return page.last is not None or page.token is not None

    def _lists_in_key_order(self) -> bool:
        return True

    async def _list_page(
        self,
        prefix: str,
        start_after: str,
        token: Any,
        hi: str | None = None,
        page_size: int | None = None,
        delimiter: str = "",
    ) -> Page:
        """One page under ``prefix``, in key order: the one after ``token``, or
        the first after ``start_after``. Keys past ``hi`` make no rows; a backend
        that can end a listing at a key ends it after ``hi``. With ``delimiter``
        (``LISTS_LEVELS``), keys with it past ``prefix`` are skipped."""
        raise NotImplementedError

    async def _probe(self, prefix: str, start_after: str, **kwargs: Any) -> str | None:
        """The first key after ``start_after``, of any kind; None at the end."""
        token = None
        while True:
            page = await self._list_page(
                prefix, start_after, token, page_size=1, **kwargs
            )
            if page.last is not None or page.token is None:
                return page.last
            if page.token == token:
                raise RuntimeError(
                    f"Listing {self.uri}: the server returned the page token it was"
                    " given, so the listing would never end."
                )
            token = page.token
