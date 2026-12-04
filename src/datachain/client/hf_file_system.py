"""Hugging Face filesystem support, imported only for HF clients."""

import queue
import threading
from collections.abc import Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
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
from huggingface_hub.utils import parse_hf_uri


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


_DONE = object()


class TreeListing:
    """The files below a resolved path, in batches as they are listed. Like
    ``HfFileSystem.find``, a large repository sub-tree splits into its folders,
    listed in parallel; unlike it, files leave as they come, so memory stays
    bounded. A bucket lists in one pass."""

    PAGE = 50  # entries in a page of an expanded tree
    SPLIT_PAGES = 2  # pages a sub-tree lists before it may split
    HELD_PAGES = 10  # pages held while a sub-tree may still split
    WORKERS = 16

    def __init__(
        self,
        api: HfApi,
        resolved: HfFileSystemResolvedRepositoryPath | HfFileSystemResolvedBucketPath,
    ) -> None:
        self.api = api
        self.resolved = resolved
        self.out: queue.Queue = queue.Queue(maxsize=2 * self.WORKERS)
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.pending = 0

    def batches(self) -> Generator[list[RepoFile | BucketFile], None, None]:
        if isinstance(self.resolved, HfFileSystemResolvedBucketPath):
            entries = self.api.list_bucket_tree(
                self.resolved.bucket_id, self.resolved.path or None, recursive=True
            )
            batch: list[RepoFile | BucketFile] = []
            for entry in entries:
                if isinstance(entry, BucketFile):
                    batch.append(entry)
                if len(batch) >= self.PAGE:
                    yield batch
                    batch = []
            if batch:
                yield batch
            return
        self.pool = ThreadPoolExecutor(self.WORKERS, thread_name_prefix="hf-tree")
        self._submit(self.resolved.path_in_repo)
        try:
            while (item := self.out.get()) is not _DONE:
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            self.stop.set()
            self.pool.shutdown(wait=True, cancel_futures=True)

    def _tree(self, path: str, recursive: bool) -> Iterator[RepoFile | RepoFolder]:
        assert isinstance(self.resolved, HfFileSystemResolvedRepositoryPath)
        return iter(
            self.api.list_repo_tree(
                self.resolved.repo_id,
                path or None,
                recursive=recursive,
                expand=True,
                revision=self.resolved.revision,
                repo_type=self.resolved.repo_type,
            )
        )

    def _submit(self, path: str) -> None:
        with self.lock:
            self.pending += 1
        self.pool.submit(self._task, path)

    def _task(self, path: str) -> None:
        try:
            if not self.stop.is_set():
                self._subtree(path)
        except BaseException as exc:  # noqa: BLE001
            self._put(exc)
        finally:
            with self.lock:
                self.pending -= 1
                done = not self.pending
            if done:
                self._put(_DONE)

    def _put(self, item: Any) -> None:
        while not self.stop.is_set():  # a stopped reader leaves the queue full
            try:
                self.out.put(item, timeout=0.1)
                return
            except queue.Full:
                pass

    def _subtree(self, path: str) -> None:
        """List a sub-tree, holding its first pages: if its folders prove
        large, it lists them as sub-trees of their own instead."""
        prefix = f"{path}/" if path else ""
        held: list[RepoFile | RepoFolder] | None = []
        per_folder: dict[str, int] = {}
        batch: list[RepoFile | BucketFile] = []
        for n, entry in enumerate(self._tree(path, recursive=True)):
            if self.stop.is_set():
                return
            if held is not None and n and not n % self.PAGE:  # more pages to come
                if n >= self.SPLIT_PAGES * self.PAGE and self._worth_splitting(
                    per_folder
                ):
                    self._split(path)
                    return
                if n >= self.HELD_PAGES * self.PAGE:
                    self._put([e for e in held if isinstance(e, RepoFile)])
                    held = None
            if held is not None:
                held.append(entry)
                folder, sep, _ = entry.path[len(prefix) :].partition("/")
                if sep:
                    per_folder[folder] = per_folder.get(folder, 0) + 1
            elif isinstance(entry, RepoFile):
                batch.append(entry)
                if len(batch) >= self.PAGE:
                    self._put(batch)
                    batch = []
        files = [e for e in held or () if isinstance(e, RepoFile)] + batch
        if files:
            self._put(files)

    def _worth_splitting(self, per_folder: dict[str, int]) -> bool:
        """Folders hold at least a page each on average, as in huggingface_hub."""
        return bool(per_folder) and sum(per_folder.values()) >= self.PAGE * len(
            per_folder
        )

    def _split(self, path: str) -> None:
        batch: list[RepoFile | BucketFile] = []
        for entry in self._tree(path, recursive=False):
            if self.stop.is_set():
                return
            if isinstance(entry, RepoFolder):
                self._submit(entry.path)
            else:
                batch.append(entry)
                if len(batch) >= self.PAGE:
                    self._put(batch)
                    batch = []
        if batch:
            self._put(batch)
