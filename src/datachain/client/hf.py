import asyncio
import functools
import posixpath
import threading
from collections.abc import Callable
from contextlib import closing
from typing import Any

from datachain.lib.file import File, FileRow
from datachain.progress import tqdm

from .fsspec import Client, ResultQueue


class classproperty:  # noqa: N801
    def __init__(self, func):
        self.fget = func

    def __get__(self, instance, owner):
        return self.fget(owner)


def _wrap_class(sync_fs_class):
    """
    Analog of `AsyncFileSystemWrapper.wrap_class` from fsspec, but sets
    asynchronous to False by default. This is similar to other Async FS
    we initialize. E.g. it means we don't break things in Jupyter where code
    run in async.

    This also fixes write operations by ensuring they are properly forwarded
    to the underlying filesystem without async buffering issues.
    """
    from fsspec.implementations.asyn_wrapper import AsyncFileSystemWrapper

    class GeneratedAsyncFileSystemWrapper(AsyncFileSystemWrapper):
        def __init__(self, *args, **kwargs):
            sync_fs = sync_fs_class(*args, **kwargs)
            super().__init__(sync_fs, asynchronous=False)

        def open(self, path, mode="rb", **kwargs):
            # Override open to ensure write operations work correctly.
            # It seems to be a bug in the fsspec wrapper. It avoids
            # wrapping open() explicitly but also doesn't redirect it to
            # sync filesystem.
            return self.sync_fs.open(path, mode, **kwargs)

    GeneratedAsyncFileSystemWrapper.__name__ = f"Async{sync_fs_class.__name__}Wrapper"
    return GeneratedAsyncFileSystemWrapper


@functools.cache
def get_hf_filesystem_cls():
    import fsspec
    from packaging.version import Version, parse

    fsspec_version = parse(fsspec.__version__)
    minver = Version("2024.12.0")

    if fsspec_version < minver:
        raise ImportError(
            f"datachain requires 'fsspec>={minver}' but version "
            f"{fsspec_version} is installed."
        )

    from .hf_file_system import PinnedHfFileSystem

    fs_cls = _wrap_class(PinnedHfFileSystem)
    # AsyncFileSystemWrapper does not set class properties, so we set them back.
    fs_cls.protocol = PinnedHfFileSystem.protocol
    return fs_cls


class HfClient(Client):
    PREFIX = "hf://"
    protocol = "hf"
    CREDENTIAL_KEYS = frozenset({"token"})

    @classproperty
    def FS_CLASS(cls):  # noqa: N802, N805
        return get_hf_filesystem_cls()

    @classmethod
    def create_fs(cls, **kwargs):
        if kwargs.pop("anon", False):
            kwargs["token"] = False
        return super().create_fs(**kwargs)

    def _version_kwargs(self, version_id: str | None) -> dict[str, Any]:
        return {"revision": version_id} if version_id else {}

    # refresh: the SDK caches trees, and a branch or a bucket changes
    def _file_info_kwargs(self, version_id: str | None = None) -> dict[str, Any]:
        return {
            **self._version_kwargs(version_id),
            "expand_info": True,
            "refresh": True,
        }

    def _ls_dir_kwargs(self) -> dict[str, Any]:
        return {"expand_info": True, "refresh": True}

    async def _fetch_default(
        self, start_prefix: str, result_queue: ResultQueue
    ) -> None:
        loop = asyncio.get_running_loop()
        stop = threading.Event()
        with tqdm(desc=f"Listing {self.uri}", unit=" objects", leave=False) as pbar:

            def emit(page: list[FileRow]) -> None:
                pbar.update(len(page))
                put = asyncio.run_coroutine_threadsafe(result_queue.put(page), loop)
                while not stop.is_set():  # a stopped reader leaves the queue full
                    try:
                        put.result(timeout=0.1)
                        return
                    except TimeoutError:
                        pass
                put.cancel()

            try:
                await asyncio.to_thread(self._list, start_prefix, emit, stop)
            finally:
                stop.set()

    def _list(
        self,
        prefix: str,
        emit: Callable[[list[FileRow]], None],
        stop: threading.Event,
    ) -> None:
        from huggingface_hub.utils import EntryNotFoundError

        from .hf_file_system import TreeListing

        prefix = prefix.strip("/")
        path = f"{self.name}/{prefix}".rstrip("/")
        fs = self.fs.sync_fs
        resolved = fs.resolve_path(path)
        path = resolved.unresolve()
        under = f"{path}/"
        base = f"{prefix}/" if prefix else ""
        page: list[FileRow] = []
        matched = False
        try:
            with closing(TreeListing(fs._api, resolved, stop).batches()) as batches:
                for batch in batches:
                    for entry in batch:
                        if stop.is_set():
                            return
                        name = f"{resolved.root}/{entry.path}"
                        if not name.startswith(under):  # a bucket lists by prefix
                            continue
                        matched = True
                        relative = base + name[len(under) :]
                        page.append(self._row(relative, vars(entry)))
                        if len(page) >= self.LIST_PAGE_SIZE:
                            emit(page)
                            page = []
        except EntryNotFoundError:  # the path is a repository file, or nothing
            pass
        if not matched:
            try:
                fs.info(path, refresh=True)  # a file lists nothing
            except FileNotFoundError:  # huggingface_hub 1.x names a missing parent
                raise FileNotFoundError(path) from None
            return
        if page:
            emit(page)

    def _row(self, path: str, info: dict[str, Any]) -> FileRow:
        size, etag, version, last_modified = self._entry_metadata(info)
        metadata: dict[str, Any] = {
            **({"version": version} if version else {}),
            **({"last_modified": last_modified} if last_modified else {}),
        }
        return FileRow(self.uri, path, size, etag=etag, **metadata)

    def _open_remote(self, file: "File", block_size: int | None = None):
        from huggingface_hub.errors import RevisionNotFoundError

        try:
            return super()._open_remote(file, block_size)
        except (FileNotFoundError, RevisionNotFoundError) as e:
            raise _unavailable(e, file.get_fs_path(), file.version) from e

    async def get_file(self, lpath, rpath, callback, version_id: str | None = None):
        from huggingface_hub.errors import RevisionNotFoundError

        try:
            return await super().get_file(lpath, rpath, callback, version_id)
        except (FileNotFoundError, RevisionNotFoundError) as e:
            raise _unavailable(e, lpath, version_id) from e

    async def _check_unchanged(
        self, file: "File", *, info: dict[str, Any] | None = None
    ) -> None:
        if file.version:
            return  # read at its revision; a bucket file has none
        await super()._check_unchanged(file, info=info)

    def _is_bucket(self) -> bool:
        return self.name.partition("/")[0] == "buckets"

    def _entry_metadata(self, info: dict[str, Any]) -> tuple[int, str, str, Any]:
        last_commit = info.get("last_commit")
        if last_commit is None and not self._is_bucket():
            raise RuntimeError(
                "huggingface_hub returned file metadata without last_commit; "
                "expected expanded HF metadata for file version tracking"
            )
        last_modified = (
            last_commit.date
            if last_commit
            else info.get("mtime") or info.get("uploaded_at")
        )
        return (
            info.get("size") or 0,
            info.get("blob_id") or info.get("xet_hash") or "",
            last_commit.oid if last_commit else "",
            last_modified,
        )

    def info_to_file(self, v: dict[str, Any], path: str) -> File:
        size, etag, version, last_modified = self._entry_metadata(v)
        return File(
            source=self.uri,
            path=path,
            size=size,
            etag=etag,
            version=version,
            **({"last_modified": last_modified} if last_modified else {}),
        )

    def rel_path(self, path):
        return posixpath.relpath(path, self.name)


def _unavailable(error: OSError, path: str, version: str | None) -> OSError:
    if not version:
        return error
    path = path.removeprefix(HfClient.PREFIX)
    return FileNotFoundError(
        f"{HfClient.PREFIX}{path} is not available at revision {version}. Re-run "
        "the original dc.read_storage(...) call with update=True to refresh "
        "the listing."
    )
