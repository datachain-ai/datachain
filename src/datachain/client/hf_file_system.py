"""Hugging Face filesystem support, imported only for HF clients."""

from collections.abc import Iterator
from dataclasses import replace
from itertools import islice
from typing import Any, Literal
from urllib.parse import quote

from huggingface_hub import BucketFile, HfApi, HfFileSystem, RepoFile
from huggingface_hub.constants import DEFAULT_REVISION
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.hf_file_system import (
    HfFileSystemResolvedBucketPath,
    HfFileSystemResolvedRepositoryPath,
)
from huggingface_hub.utils import (
    HfUri,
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
    """Batches of the files below an ``hf://`` URI, then each batch with its
    metadata: a repository lists its plain tree at one commit and expands up to
    ``PATHS`` files a request; a bucket lists them complete."""

    PATHS = 500  # a paths-info request takes 1000 form fields

    def __init__(self, api: HfApi, uri: HfUri) -> None:
        self.api = api
        self.uri = uri
        self.sha = ""
        self.paths = self.PATHS
        self.closed = False  # no new requests once set

    def batches(self) -> Iterator[list[RepoFile | BucketFile]]:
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
            tree = iter(
                self.api.list_repo_tree(
                    uri.id,
                    uri.path_in_repo or None,
                    recursive=True,
                    revision=sha,
                    repo_type=uri.type,
                )
            )
        files = (e for e in tree if isinstance(e, RepoFile | BucketFile))
        while not self.closed and (batch := list(islice(files, self.paths))):
            yield batch

    def expand(self, files: list[RepoFile | BucketFile]) -> list[RepoFile | BucketFile]:
        """The files with their last commits."""
        if self.uri.is_bucket:
            return files
        expanded: list[RepoFile | BucketFile] = []
        while files and not self.closed:
            n = self.paths  # other threads lower it
            batch, rest = files[:n], files[n:]
            try:
                expanded += self._paths_info(batch)
            except HfHubHTTPError as e:
                if e.response.status_code != 413 or len(batch) == 1:
                    raise
                # the Hub takes fewer paths a request
                self.paths = min(self.paths, len(batch) // 2)
                continue
            files = rest
        return expanded

    def _paths_info(self, files: list[RepoFile | BucketFile]) -> list[RepoFile]:
        paths = [f.path for f in files]
        reply = self._request(
            "POST", f"paths-info/{self.sha}", data={"paths": paths, "expand": True}
        )
        expanded = [RepoFile(**e) for e in reply if e.get("type") == "file"]
        if sorted(e.path for e in expanded) != sorted(paths):
            raise RuntimeError(
                f"paths-info of {self.uri.id}@{self.sha} does not name the "
                f"{len(paths)} files asked for"
            )
        return expanded

    def _request(self, method: Literal["GET", "POST"], endpoint: str, **kwargs) -> Any:
        """A repository API reply; HfApi does not retry a 429 or a 5xx here."""
        response = http_backoff(
            method,
            f"{self.api.endpoint}/api/{self.uri.type}s/{self.uri.id}/{endpoint}",
            headers=self.api._build_hf_headers(),
            **kwargs,
        )
        hf_raise_for_status(response)
        return response.json()
