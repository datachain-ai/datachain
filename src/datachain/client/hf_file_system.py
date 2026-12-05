"""Hugging Face filesystem support, imported only for HF clients."""

import queue
import re
import threading
from collections.abc import Callable, Generator, Iterator
from dataclasses import replace
from itertools import islice
from typing import Any

from huggingface_hub import (
    BucketFile,
    HfApi,
    HfFileSystem,
    RepoFile,
)
from huggingface_hub.hf_file_system import (
    HfFileSystemResolvedBucketPath,
    HfFileSystemResolvedRepositoryPath,
)
from huggingface_hub.utils import hf_raise_for_status, http_backoff, parse_hf_uri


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
_COMMIT = re.compile(r"[0-9a-f]{40}")


class TreeListing:
    """The files below a resolved path, in batches as they are listed.

    A repository sub-tree that fits in one page of an expanded tree is listed
    with it. A larger one lists its plain tree at one commit and fetches the
    files' metadata in parallel, ``PAGE`` paths a request. Files leave as they
    come, and pending batches are bounded, so memory stays bounded. A bucket
    lists in one pass."""

    PAGE = 50  # entries in a page of an expanded tree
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
        self._submit(self._repo)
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

    def _submit(self, fn: Callable[..., None], *args: Any) -> None:
        with self.lock:
            self.pending += 1
        try:
            self.tasks.put_nowait((fn, args))
        except queue.Full:  # the lister fetches the batch itself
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

    def _repo(self) -> None:
        resolved = self.resolved
        assert isinstance(resolved, HfFileSystemResolvedRepositoryPath)
        tree = self.api.list_repo_tree(
            resolved.repo_id,
            resolved.path_in_repo or None,
            recursive=True,
            expand=True,
            revision=resolved.revision,
            repo_type=resolved.repo_type,
        )
        first = list(islice(tree, self.PAGE))
        if len(first) < self.PAGE:  # one request: a consistent listing
            if files := [e for e in first if isinstance(e, RepoFile)]:
                self._put(files)
            return
        if self._stopped():
            return
        sha: str | None = resolved.revision
        if not _COMMIT.fullmatch(resolved.revision):
            sha = self.api.repo_info(
                resolved.repo_id, revision=sha, repo_type=resolved.repo_type
            ).sha
        if not sha:
            raise RuntimeError(f"No sha for {resolved.repo_id}@{resolved.revision}")
        batch: list[str] = []
        for entry in self.api.list_repo_tree(
            resolved.repo_id,
            resolved.path_in_repo or None,
            recursive=True,
            revision=sha,
            repo_type=resolved.repo_type,
        ):
            if self._stopped():
                return
            if isinstance(entry, RepoFile):
                batch.append(entry.path)
            if len(batch) >= self.PAGE:
                self._submit(self._paths_info, sha, batch)
                batch = []
        if batch:
            self._submit(self._paths_info, sha, batch)

    def _paths_info(self, sha: str, paths: list[str]) -> None:
        """Put the expanded entries of ``paths``; an incomplete reply raises."""
        resolved = self.resolved
        assert isinstance(resolved, HfFileSystemResolvedRepositoryPath)
        repo = f"{resolved.repo_type}s/{resolved.repo_id}"
        # the SDK pages trees with this backoff, but not paths-info
        response = http_backoff(
            "POST",
            f"{self.api.endpoint}/api/{repo}/paths-info/{sha}",
            data={"paths": paths, "expand": True},
            headers=self.api._build_hf_headers(),
        )
        hf_raise_for_status(response)
        entries = response.json()
        got = [e.get("path") for e in entries]
        files = [e.get("path") for e in entries if e.get("type") == "file"]
        if len(files) != len(got) or sorted(files) != sorted(paths):
            bad = (set(paths) ^ set(files)) | {p for p in got if got.count(p) > 1}
            bad_paths = sorted(map(str, bad))
            raise RuntimeError(f"Bad paths-info for {repo}@{sha}: {bad_paths}")
        self._put([RepoFile(**e) for e in entries])
