import asyncio
import functools
import posixpath
from collections import deque
from typing import Any

from datachain.lib.file import File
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
    EXPAND_REQUESTS = 8  # paths-info requests in flight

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
        from huggingface_hub.errors import (
            BucketNotFoundError,
            EntryNotFoundError,
            RepositoryNotFoundError,
            RevisionNotFoundError,
        )
        from huggingface_hub.hf_file_system import _raise_file_not_found
        from huggingface_hub.utils import parse_hf_uri

        from .hf_file_system import HubListing

        prefix = start_prefix.strip("/")
        path = f"{self.name}/{prefix}".rstrip("/")
        uri = parse_hf_uri(f"hf://{path}")
        sub = f"{uri.path_in_repo}/" if uri.path_in_repo else ""
        base = f"{prefix}/" if prefix else ""
        fs = self.fs.sync_fs
        listing = HubListing(fs._api, uri)
        batches = listing.batches()
        try:
            batch = await asyncio.to_thread(next, batches, None)
        except EntryNotFoundError:  # the path is a repository file, or nothing
            batch = None
        except (
            BucketNotFoundError,
            RepositoryNotFoundError,
            RevisionNotFoundError,
        ) as e:
            _raise_file_not_found(path, e)
        if batch is None:
            if uri.path_in_repo:
                try:
                    await asyncio.to_thread(fs.info, path, refresh=True)  # a file
                except FileNotFoundError:  # huggingface_hub 1.x names a parent
                    raise FileNotFoundError(path) from None
            return

        pending: deque[asyncio.Task] = deque()
        with tqdm(desc=f"Listing {self.uri}", unit=" objects", leave=False) as pbar:

            async def put(entries: list) -> None:
                rows = [
                    self.info_to_file(vars(e), base + e.path.removeprefix(sub))
                    for e in entries
                ]
                await result_queue.put(rows)
                pbar.update(len(rows))

            try:
                while batch:
                    expand = asyncio.to_thread(listing.expand, batch)
                    pending.append(asyncio.ensure_future(expand))
                    if len(pending) >= self.EXPAND_REQUESTS:
                        await put(await pending.popleft())
                    batch = await asyncio.to_thread(next, batches, None)
                while pending:
                    await put(await pending.popleft())
            finally:
                listing.closed = True
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)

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

    def info_to_file(self, v: dict[str, Any], path: str) -> File:
        last_commit = v.get("last_commit")
        if last_commit is None and not self._is_bucket():
            raise RuntimeError(
                "huggingface_hub returned file metadata without last_commit; "
                "expected expanded HF metadata for file version tracking"
            )
        last_modified = (
            last_commit.date if last_commit else v.get("mtime") or v.get("uploaded_at")
        )
        return File(
            source=self.uri,
            path=path,
            size=v["size"],
            etag=v.get("blob_id") or v.get("xet_hash") or "",
            version=last_commit.oid if last_commit else "",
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
