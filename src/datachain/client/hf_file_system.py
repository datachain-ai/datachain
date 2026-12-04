"""Hugging Face filesystem support, imported only for HF clients."""

import queue
import threading
from collections.abc import Callable, Generator, Iterator
from dataclasses import replace
from typing import Any

from huggingface_hub import (
    BucketFile,
    HfApi,
    HfFileSystem,
    RepoFile,
    RepoFolder,
)
from huggingface_hub.hf_file_system import (
    HfFileSystemResolvedBucketPath,
    HfFileSystemResolvedRepositoryPath,
)
from huggingface_hub.utils import EntryNotFoundError, parse_hf_uri


class PinnedHfFileSystem(HfFileSystem):
    """Use the listed commit even when a URI names a branch or tag."""

    def resolve_path(
        self, path: str, revision: str | None = None
    ) -> HfFileSystemResolvedRepositoryPath | HfFileSystemResolvedBucketPath:
        # datasets/org/repo@main/a.txt with revision <sha> resolves as
        # datasets/org/repo@<sha>/a.txt; a bucket path has no revision
        path = self._strip_protocol(path)
        if revision is None or path.startswith("buckets/"):
            return super().resolve_path(path)
        uri = replace(parse_hf_uri(f"hf://{path}"), revision=revision).to_uri()
        return super().resolve_path(uri, revision=revision)

    def get_file(self, rpath: str, *args: Any, **kwargs: Any) -> None:
        # the path carries the revision too, for fsspec's generic copy
        if (revision := kwargs.get("revision")) is not None:
            rpath = self.resolve_path(rpath, revision=revision).unresolve()
        return super().get_file(rpath, *args, **kwargs)

    def ls(
        self,
        path: str,
        detail: bool = True,
        refresh: bool = False,
        revision: str | None = None,
        **kwargs,
    ) -> list[str | dict[str, Any]]:
        if refresh:
            self._forget(path, revision)
        return super().ls(path, detail, refresh=refresh, revision=revision, **kwargs)

    def _forget(self, path: str, revision: str | None) -> None:
        """Drop the cached listings of ``path`` and its parent before a refresh,
        which ``info`` makes too: huggingface_hub 1.x appends a refreshed listing
        to the cached one."""
        try:
            path = self.resolve_path(path, revision=revision).unresolve()
        except FileNotFoundError:
            return
        for cached in (path, self._parent(path)):
            self.dircache.pop(cached, None)


_DONE = object()


class TreeListing:
    """The files below a resolved path, in batches as they are listed.

    A repository sub-tree lists recursively until a page shows it holds large
    folders, as in huggingface_hub 2.4+. Then it and those folders list their
    children in parallel, and its other folders list as sub-trees of their own.
    Files leave as they come, and pending folders are bounded, so memory stays
    bounded. A bucket lists in one pass."""

    PAGE = 50  # entries in a page of an expanded tree
    BIG = PAGE // 2  # entries that make a folder worth its own request
    HELD_PAGES = 10  # pages held while a sub-tree may still split
    WORKERS = 16

    def __init__(
        self,
        api: HfApi,
        resolved: HfFileSystemResolvedRepositoryPath | HfFileSystemResolvedBucketPath,
        cancel: threading.Event,
    ) -> None:
        self.api = api
        self.resolved = resolved
        self.cancel = cancel
        self.stop = threading.Event()
        self.out: queue.Queue = queue.Queue(maxsize=2 * self.WORKERS)
        self.tasks: queue.Queue = queue.Queue(maxsize=self.WORKERS)
        self.lock = threading.Lock()
        self.pending = 0

    def _stopped(self) -> bool:
        return self.stop.is_set() or self.cancel.is_set()

    def batches(self) -> Generator[list[RepoFile | BucketFile], None, None]:
        if isinstance(self.resolved, HfFileSystemResolvedBucketPath):
            yield from self._bucket(self.resolved)
            return
        self._submit(self._subtree, self.resolved.path_in_repo)
        workers = [threading.Thread(target=self._work) for _ in range(self.WORKERS)]
        for worker in workers:
            worker.start()
        try:
            while not self._stopped():
                try:
                    item = self.out.get(timeout=0.1)
                except queue.Empty:
                    continue
                if item is _DONE:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            self.stop.set()
            for worker in workers:
                worker.join()

    def _bucket(
        self, resolved: HfFileSystemResolvedBucketPath
    ) -> Iterator[list[RepoFile | BucketFile]]:
        # the Hub matches a bucket prefix by key: `logs/` leaves out `logs_old`
        prefix = f"{resolved.path}/" if resolved.path else None
        entries = self.api.list_bucket_tree(resolved.bucket_id, prefix, recursive=True)
        batch: list[RepoFile | BucketFile] = []
        for entry in entries:
            if self._stopped():
                return
            if isinstance(entry, BucketFile):
                batch.append(entry)
            if len(batch) >= self.PAGE:
                yield batch
                batch = []
        if batch:
            yield batch

    def _tree(self, path: str, recursive: bool) -> Iterator[RepoFile | RepoFolder]:
        assert isinstance(self.resolved, HfFileSystemResolvedRepositoryPath)
        entries = self.api.list_repo_tree(
            self.resolved.repo_id,
            path or None,
            recursive=recursive,
            expand=True,
            revision=self.resolved.revision,
            repo_type=self.resolved.repo_type,
        )
        try:
            yield from entries
        except EntryNotFoundError:
            if path == self.resolved.path_in_repo:
                raise  # a file, or nothing
            raise FileNotFoundError(
                f"{self.resolved.root}/{path} disappeared while it was listed"
            ) from None

    def _submit(self, fn: Callable[..., None], *args: Any) -> None:
        with self.lock:
            self.pending += 1
        try:
            self.tasks.put_nowait((fn, args))
        except queue.Full:  # a wide folder lists its folders itself
            self._run(fn, *args)

    def _work(self) -> None:
        while not self._stopped():
            try:
                fn, args = self.tasks.get(timeout=0.1)
            except queue.Empty:
                continue
            self._run(fn, *args)

    def _run(self, fn: Callable[..., None], *args: Any) -> None:
        try:
            if not self._stopped():
                fn(*args)
        except BaseException as exc:  # noqa: BLE001
            self._put(exc)
        finally:
            with self.lock:
                self.pending -= 1
                done = not self.pending
            if done:
                self._put(_DONE)

    def _put(self, item: Any) -> None:
        while not self._stopped():  # a stopped reader leaves the queue full
            try:
                self.out.put(item, timeout=0.1)
                return
            except queue.Full:
                pass

    def _subtree(self, path: str) -> None:
        """List a sub-tree, holding its first pages: once its folders prove
        large, it splits instead."""
        held: list[RepoFile | RepoFolder] | None = []
        batch: list[RepoFile | BucketFile] = []
        for entry in self._tree(path, recursive=True):
            if self._stopped():
                return
            if held is None:
                if isinstance(entry, RepoFile):
                    batch.append(entry)
                if len(batch) >= self.PAGE:
                    self._put(batch)
                    batch = []
                continue
            held.append(entry)
            if len(held) % self.PAGE:
                continue
            # a full page: deciding now saves fetching the next one
            if big := self._big_folders(path, held):
                self._split(path, big)
                return
            if len(held) >= self.HELD_PAGES * self.PAGE:
                self._put([e for e in held if isinstance(e, RepoFile)])
                held = None
        files = [e for e in held or () if isinstance(e, RepoFile)] + batch
        if files:
            self._put(files)

    def _big_folders(self, path: str, held: list[RepoFile | RepoFolder]) -> set[str]:
        """The folders, at any depth, holding at least ``BIG`` held entries, if
        the top ones hold that many on average, as huggingface_hub decides."""
        prefix = f"{path}/" if path else ""
        counts: dict[str, int] = {}
        for entry in held:
            parts = entry.path[len(prefix) :].split("/")[:-1]
            for i in range(1, len(parts) + 1):
                folder = "/".join(parts[:i])
                counts[folder] = counts.get(folder, 0) + 1
        top = [n for folder, n in counts.items() if "/" not in folder]
        if not top or sum(top) < self.BIG * len(top):
            return set()
        return {prefix + folder for folder, n in counts.items() if n >= self.BIG}

    def _split(self, path: str, big: set[str]) -> None:
        """List the children of ``path`` and of its large folders, at once:
        a chain of single folders isn't listed level after level."""
        claimed = {path, *big}
        for folder in big:
            self._submit(self._children, folder, claimed)
        self._children(path, claimed)

    def _children(self, path: str, claimed: set[str]) -> None:
        batch: list[RepoFile | BucketFile] = []
        for entry in self._tree(path, recursive=False):
            if self._stopped():
                return
            if isinstance(entry, RepoFolder):
                if entry.path not in claimed:
                    self._submit(self._subtree, entry.path)
            else:
                batch.append(entry)
                if len(batch) >= self.PAGE:
                    self._put(batch)
                    batch = []
        if batch:
            self._put(batch)
