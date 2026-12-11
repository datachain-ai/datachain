"""Hugging Face filesystem support, imported only for HF clients."""

import threading
from collections.abc import Iterator
from dataclasses import replace
from typing import Any, Literal
from urllib.parse import quote

from huggingface_hub import BucketFile, HfApi, HfFileSystem, RepoFile, hf_hub_url
from huggingface_hub.constants import DEFAULT_REVISION
from huggingface_hub.errors import (
    EntryNotFoundError,
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)
from huggingface_hub.hf_file_system import (
    HfFileSystemFile,
    HfFileSystemResolvedBucketPath,
    HfFileSystemResolvedRepositoryPath,
    HfFileSystemStreamFile,
)
from huggingface_hub.utils import (
    HfUri,
    build_hf_headers,
    hf_raise_for_status,
    http_backoff,
    parse_hf_uri,
)

from .hf import COMMIT, _unavailable


def _repo_request(
    api: HfApi, uri: HfUri, method: Literal["GET", "POST"], endpoint: str, **kwargs
) -> Any:
    response = http_backoff(
        method,
        f"{api.endpoint}/api/{uri.type}s/{uri.id}/{endpoint}",
        headers=build_hf_headers(token=api.token),
        **kwargs,
    )
    hf_raise_for_status(response)
    return response.json()


def _file_url(file_obj: HfFileSystemFile | HfFileSystemStreamFile) -> str:
    resolved = file_obj.resolved_path
    if not isinstance(resolved, HfFileSystemResolvedRepositoryPath):
        return file_obj.fs.url(file_obj.path)
    return hf_hub_url(
        resolved.repo_id,
        resolved.path_in_repo,
        repo_type=resolved.repo_type,
        revision=resolved.revision,
        endpoint=file_obj.fs.endpoint,
    )


def _gone(file_obj: HfFileSystemFile | HfFileSystemStreamFile) -> OSError:
    resolved = file_obj.resolved_path
    if isinstance(resolved, HfFileSystemResolvedRepositoryPath) and COMMIT.fullmatch(
        resolved.revision
    ):
        path = replace(
            resolved, revision=DEFAULT_REVISION, _raw_revision=None
        ).unresolve()
        return _unavailable(FileNotFoundError(path), path, resolved.revision)
    return FileNotFoundError(file_obj.path)


class _PinnedFile(HfFileSystemFile):
    def url(self) -> str:
        return _file_url(self)

    def _fetch_range(self, start: int, end: int) -> bytes:
        try:
            return super()._fetch_range(start, end)
        except GatedRepoError:
            raise
        except (
            EntryNotFoundError,
            RepositoryNotFoundError,
            RevisionNotFoundError,
        ) as e:
            raise _gone(self) from e


class _PinnedStreamFile(HfFileSystemStreamFile):
    def url(self) -> str:
        return _file_url(self)

    def _open_connection(self):
        try:
            super()._open_connection()
        except GatedRepoError:
            raise
        except (
            EntryNotFoundError,
            RepositoryNotFoundError,
            RevisionNotFoundError,
        ) as e:
            raise _gone(self) from e
        if self.loc > 0 and self.response is not None:
            if self.response.status_code != 206:
                self.response.close()
                raise OSError(
                    f"Expected 206 Partial Content resuming {self.path} at byte "
                    f"{self.loc}, got {self.response.status_code}"
                )
            content_range = self.response.headers.get("Content-Range")
            if not content_range or not content_range.startswith(f"bytes {self.loc}-"):
                self.response.close()
                raise OSError(
                    f"Unexpected Content-Range {content_range!r} resuming "
                    f"{self.path} at byte {self.loc}"
                )


class PinnedHfFileSystem(HfFileSystem):
    """Use the listed commit even when a URI names a branch or tag."""

    def _parse_path(self, path: str, revision: str | None = None) -> HfUri:
        uri = parse_hf_uri(f"hf://{self._strip_protocol(path)}")
        if revision is not None and not uri.is_bucket:
            return replace(uri, revision=revision)
        return uri

    def _commit_uri(self, path: str, revision: str | None = None) -> HfUri | None:
        stripped = self._strip_protocol(path)
        if not stripped or "/" not in stripped:
            return None
        try:
            uri = self._parse_path(stripped, revision)
        except ValueError:
            return None
        if (
            not uri.is_bucket
            and uri.path_in_repo
            and uri.revision
            and COMMIT.fullmatch(uri.revision)
        ):
            return uri
        return None

    def resolve_path(
        self, path: str, revision: str | None = None
    ) -> HfFileSystemResolvedRepositoryPath | HfFileSystemResolvedBucketPath:
        # datasets/org/repo@main/a.txt with revision <sha> resolves as
        # datasets/org/repo@<sha>/a.txt; a bucket path has no revision
        if commit := self._commit_uri(path, revision):
            # a commit can't move: skip the SDK's repo_info check
            return HfFileSystemResolvedRepositoryPath(
                commit.type, commit.id, commit.revision or "", commit.path_in_repo
            )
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

    def _open(
        self,
        path: str,
        mode: str = "rb",
        block_size: int | None = None,
        revision: str | None = None,
        **kwargs: Any,
    ) -> HfFileSystemFile | HfFileSystemStreamFile:
        if mode != "rb" or self._commit_uri(path, revision) is None:
            return super()._open(
                path, mode=mode, block_size=block_size, revision=revision, **kwargs
            )
        block_size = block_size if block_size is not None else self.block_size
        if block_size is not None:
            kwargs["block_size"] = block_size
        cls = _PinnedStreamFile if block_size == 0 else _PinnedFile
        return cls(self, path, mode=mode, revision=revision, **kwargs)

    def size_at(self, path: str, revision: str | None = None) -> int:
        uri = self._parse_path(path, revision)
        rev = quote(uri.revision or DEFAULT_REVISION, safe="")
        try:
            reply = _repo_request(
                self._api,
                uri,
                "POST",
                f"paths-info/{rev}",
                data={"paths": [uri.path_in_repo]},
            )
        except GatedRepoError:
            raise
        except (
            EntryNotFoundError,
            RepositoryNotFoundError,
            RevisionNotFoundError,
        ) as e:
            raise FileNotFoundError(path) from e
        size = next(
            (int(e["size"]) for e in reply if e.get("type") == "file" and "size" in e),
            None,
        )
        if size is None:
            raise FileNotFoundError(path)
        return size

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
            info = _repo_request(
                self.api, uri, "GET", f"revision/{revision}", params={"expand": "sha"}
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
        reply = _repo_request(
            self.api,
            self.uri,
            "POST",
            f"paths-info/{self.sha}",
            data={"paths": paths, "expand": True},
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
