import asyncio
import functools
import posixpath
import re
import threading
from collections import deque
from threading import Event
from typing import Any

from datachain.lib.file import File
from datachain.progress import tqdm

from .fsspec import Client, ResultQueue

COMMIT = re.compile(r"[0-9a-f]{40}")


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
    EXPAND_REQUESTS = 4  # paths-info requests in flight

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
            GatedRepoError,
            RepositoryNotFoundError,
            RevisionNotFoundError,
        )
        from huggingface_hub.utils import parse_hf_uri

        from .hf_file_system import HubListing

        prefix = start_prefix.strip("/")
        name = self.name.rstrip("/")
        path = f"{name}/{prefix}".rstrip("/")
        uri = parse_hf_uri(f"hf://{path}")
        root = path.removesuffix(f"/{uri.path_in_repo}") if uri.path_in_repo else path
        scope = name
        if not uri.is_bucket and name.startswith(f"{root}/"):
            in_repo = posixpath.normpath(name.removeprefix(f"{root}/"))
            scope = root if in_repo == "." else f"{root}/{in_repo}"
        name_prefix = f"{scope}/"
        fs = self.fs.sync_fs
        stop = threading.Event()
        listing = HubListing(fs, uri, stop=stop)
        batches = listing.batches()
        pending: deque[asyncio.Task] = deque()
        try:
            try:
                batch = await asyncio.to_thread(next, batches, None)
            except GatedRepoError:
                raise
            except (
                BucketNotFoundError,
                RepositoryNotFoundError,
                RevisionNotFoundError,
            ) as e:
                raise FileNotFoundError(f"{path} ({type(e).__name__})") from e
            if batch is None:  # the path is a repository file, or nothing
                if uri.path_in_repo:
                    try:
                        await asyncio.to_thread(
                            fs.info,
                            path,
                            refresh=True,
                            **self._version_kwargs(listing.sha),
                        )
                    except FileNotFoundError:  # the SDK 1.x names the missing parent
                        raise FileNotFoundError(path) from None
                return

            with tqdm(desc=f"Listing {self.uri}", unit=" objects", leave=False) as pbar:

                async def emit_next() -> None:
                    entries = await pending[0]
                    pending.popleft()
                    rows = self._listing_rows(entries, root, name_prefix)
                    if rows:
                        await result_queue.put(rows)
                        pbar.update(len(rows))

                while batch:
                    expand = asyncio.to_thread(listing.expand, batch)
                    pending.append(asyncio.ensure_future(expand))
                    if len(pending) >= self.EXPAND_REQUESTS:
                        await emit_next()
                    batch = await asyncio.to_thread(next, batches, None)
                while pending:
                    await emit_next()
        finally:
            stop.set()
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    def _listing_rows(self, entries: list, root: str, name_prefix: str) -> list[File]:
        rows = []
        for e in entries:
            if not e.path or not self._is_valid_key(e.path):
                continue
            full = f"{root}/{e.path}"
            if not full.startswith(name_prefix):
                continue
            rows.append(self.info_to_file(vars(e), full.removeprefix(name_prefix)))
        return rows

    def _open_remote(self, file: "File", block_size: int | None = None):
        from huggingface_hub.errors import RevisionNotFoundError

        self.check_unchanged(file)
        version = file.version
        # the size holds at a commit; a branch may have moved on
        size = file.size if file.size > 0 and COMMIT.fullmatch(version) else None
        # each range at one commit, also of a branch named in the path or default;
        # a known size spares the SDK listing the file's folder, a stream takes it
        # from the response
        pin = not COMMIT.fullmatch(version)
        look_up_size = size is None and block_size != 0
        try:
            if (pin or look_up_size) and not self._is_bucket():
                fs = self.fs.sync_fs
                resolved = fs.resolve_path(file.get_fs_path(), revision=version or None)
                if getattr(resolved, "repo_id", None):
                    version = resolved.revision or ""
                    if not COMMIT.fullmatch(version):
                        version = fs.commit_of(resolved)
                    if look_up_size and (size := fs.size_at(resolved, version)) is None:
                        raise FileNotFoundError(file.get_fs_path())
            return self.fs.open(
                file.get_fs_path(),
                **self._block_size_kwargs(block_size),
                **self._version_kwargs(version),
                **({"size": size} if size is not None else {}),
            )
        except (FileNotFoundError, RevisionNotFoundError) as e:
            raise _unavailable(e, file.get_fs_path(), file.version) from e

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

    CHUNK_SIZE = 8 * 1024 * 1024

    async def get_size(self, file: "File") -> int:
        if self._is_bucket():
            return await super().get_size(file)
        from huggingface_hub.constants import DEFAULT_REVISION

        # paths-info for the one file: the SDK's info lists its whole folder
        fs = self.fs.sync_fs
        p = await asyncio.to_thread(
            fs.resolve_path, file.get_fs_path(), **self._version_kwargs(file.version)
        )
        size = await asyncio.to_thread(fs.size_at, p, p.revision or DEFAULT_REVISION)
        if size is None:
            raise FileNotFoundError(file.get_fs_path())
        return size

    async def get_file(
        self,
        lpath,
        rpath,
        callback,
        version_id: str | None = None,
        expected_size: int | None = None,
    ):
        from huggingface_hub.errors import RevisionNotFoundError

        try:
            await self._fetch_file(lpath, rpath, callback, version_id, expected_size)
        except (FileNotFoundError, RevisionNotFoundError) as e:
            raise _unavailable(e, lpath, version_id) from e

    async def _fetch_file(
        self,
        lpath,
        rpath,
        callback,
        version_id: str | None,
        expected_size: int | None,
    ) -> None:
        fs = self.fs.sync_fs
        p = await asyncio.to_thread(
            fs.resolve_path, lpath, **self._version_kwargs(version_id)
        )
        if not getattr(p, "repo_id", None):
            await super().get_file(lpath, rpath, callback, version_id)
            return
        revision = p.revision or ""
        if not COMMIT.fullmatch(revision):  # a resumed read stays on one commit
            revision = await asyncio.to_thread(fs.commit_of, p)
            if expected_size is not None:  # the branch may have moved on
                expected_size = await asyncio.to_thread(fs.size_at, p, revision)
        stop = Event()
        task = asyncio.create_task(
            asyncio.to_thread(
                self._stream,
                p.unresolve(),
                rpath,
                callback,
                stop,
                expected_size,
                revision,
            )
        )
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            stop.set()
            cleanup = asyncio.gather(task, return_exceptions=True)
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    pass
            raise

    def _stream(
        self,
        path: str,
        dst: str,
        callback,
        stop=None,
        expected_size: int | None = None,
        revision: str | None = None,
    ) -> None:
        with (
            self.fs.sync_fs.open(path, "rb", block_size=0, revision=revision) as src,
            open(dst, "wb") as out,
        ):
            written = 0
            while (stop is None or not stop.is_set()) and (
                chunk := src.read(self.CHUNK_SIZE)
            ):
                out.write(chunk)
                written += len(chunk)
                callback.relative_update(len(chunk))
            if stop is None or not stop.is_set():
                for expected in (expected_size, getattr(src, "size", None)):
                    if isinstance(expected, int) and written != expected:
                        raise OSError(
                            f"Expected {expected} bytes for {path}, got {written}"
                        )

    def rel_path(self, path):
        # Model paths omit "models/" when resolved by HfFileSystem.
        name = self.name.rstrip("/").removeprefix("models/")
        path = path.removeprefix("models/")
        return posixpath.relpath(path, "." if name == "models" else name)


def _unavailable(error: OSError, path: str, version: str | None) -> OSError:
    if not version:
        return error
    path = path.removeprefix(HfClient.PREFIX)
    return FileNotFoundError(
        f"{HfClient.PREFIX}{path} is not available at revision {version}. Re-run "
        "the original dc.read_storage(...) call with update=True to refresh "
        "the listing."
    )
