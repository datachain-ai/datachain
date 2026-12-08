"""Hugging Face filesystem support, imported only for HF clients."""

import threading
from collections.abc import Iterator
from dataclasses import replace
from typing import Any, Literal
from urllib.parse import quote

from huggingface_hub import BucketFile, HfApi, HfFileSystem, RepoFile
from huggingface_hub.constants import DEFAULT_REVISION
from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError
from huggingface_hub.hf_file_system import (
    HfFileSystemResolvedBucketPath,
    HfFileSystemResolvedRepositoryPath,
)
from huggingface_hub.utils import (
    HfUri,
    build_hf_headers,
    hf_raise_for_status,
    http_backoff,
    parse_hf_uri,
)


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


class HubListing:
    """Lists the files below an ``hf://`` URI in batches: a repository's tree at one
    commit, with last commits from ``paths-info``; a bucket's complete entries."""

    PATHS = 999  # the Hub takes up to 999 paths and 1 MiB a request

    def __init__(
        self,
        fs: HfFileSystem,
        uri: HfUri,
        stop: threading.Event | None = None,
    ) -> None:
        self.api = HfApi(endpoint=fs.endpoint, token=fs.token)
        self.uri = uri
        self.sha = ""
        self.stop = stop or threading.Event()

    def batches(self) -> Iterator[list[RepoFile | BucketFile]]:
        if self.stop.is_set():
            return
        uri = self.uri
        tree: Iterator[Any]
        if uri.is_bucket:
            # the Hub matches a bucket prefix by key: `logs/` leaves out `logs_old`
            prefix = f"{uri.path_in_repo}/" if uri.path_in_repo else None
            tree = iter(self.api.list_bucket_tree(uri.id, prefix, recursive=True))
        else:
            revision = quote(uri.revision or DEFAULT_REVISION, safe="")
            # expand=sha leaves out the repository's file list
            info = self._request(
                "GET", f"revision/{revision}", params={"expand": "sha"}
            )
            if not (sha := info.get("sha")):
                raise RuntimeError(f"No sha for {uri.to_uri()}")
            self.sha = sha
            if self.stop.is_set():
                return
            tree = iter(
                self.api.list_repo_tree(
                    uri.id,
                    uri.path_in_repo or None,
                    recursive=True,
                    revision=sha,
                    repo_type=uri.type,
                )
            )
        try:
            first = next(tree)
        except StopIteration:
            return
        except EntryNotFoundError as e:
            if uri.path_in_repo:
                return
            raise FileNotFoundError(f"{uri.to_uri()} ({type(e).__name__})") from e
        entry: Any = first
        batch: list[RepoFile | BucketFile] = []
        while not self.stop.is_set():
            if isinstance(entry, RepoFile | BucketFile):
                batch.append(entry)
                if len(batch) == self.PATHS:
                    yield batch
                    batch = []
            if self.stop.is_set():
                return
            try:
                entry = next(tree)
            except StopIteration:
                break
        if batch and not self.stop.is_set():
            yield batch

    def expand(self, files: list[RepoFile | BucketFile]) -> list[RepoFile | BucketFile]:
        """The files with their last commits."""
        if self.uri.is_bucket:
            return files
        try:
            return self._paths_info(files)
        except HfHubHTTPError as e:
            if e.response.status_code != 413 or len(files) == 1:
                raise
        half = len(files) // 2  # over 1 MiB of long paths: split the request
        return self.expand(files[:half]) + self.expand(files[half:])

    def _paths_info(
        self, files: list[RepoFile | BucketFile]
    ) -> list[RepoFile | BucketFile]:
        paths = [f.path for f in files]
        reply = self._request(
            "POST", f"paths-info/{self.sha}", data={"paths": paths, "expand": True}
        )
        expanded: list[RepoFile | BucketFile] = [
            RepoFile(**e) for e in reply if e.get("type") == "file"
        ]
        if sorted(e.path for e in expanded) != sorted(paths):
            raise RuntimeError(
                f"paths-info of {self.uri.id}@{self.sha} does not name the "
                f"{len(paths)} files asked for"
            )
        return expanded

    def _request(self, method: Literal["GET", "POST"], endpoint: str, **kwargs) -> Any:
        """A repository API reply, retried on 429 and 5xx (HfApi doesn't)."""
        response = http_backoff(
            method,
            f"{self.api.endpoint}/api/{self.uri.type}s/{self.uri.id}/{endpoint}",
            headers=build_hf_headers(token=self.api.token),
            **kwargs,
        )
        hf_raise_for_status(response)
        return response.json()
