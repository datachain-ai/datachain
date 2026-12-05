"""Hugging Face filesystem support, imported only for HF clients."""

from collections.abc import Iterator
from dataclasses import replace
from itertools import islice
from typing import Any

from huggingface_hub import BucketFile, HfApi, HfFileSystem, RepoFile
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


class HubListing:
    """Batches of the files below a resolved path, then each batch with its
    metadata: a repository lists its plain tree at one commit and expands
    ``PATHS`` files a request; a bucket lists them complete."""

    PATHS = 500  # a paths-info request takes 1000 form fields

    def __init__(
        self,
        api: HfApi,
        resolved: HfFileSystemResolvedRepositoryPath | HfFileSystemResolvedBucketPath,
    ) -> None:
        self.api = api
        self.resolved = resolved
        self.sha = ""

    def batches(self) -> Iterator[list[RepoFile | BucketFile]]:
        resolved = self.resolved
        tree: Iterator[Any]
        if isinstance(resolved, HfFileSystemResolvedBucketPath):
            # the Hub matches a bucket prefix by key: `logs/` leaves out `logs_old`
            prefix = f"{resolved.path}/" if resolved.path else None
            tree = iter(
                self.api.list_bucket_tree(resolved.bucket_id, prefix, recursive=True)
            )
        else:
            info = self.api.repo_info(
                resolved.repo_id,
                revision=resolved.revision,
                repo_type=resolved.repo_type,
            )
            if not info.sha:
                raise RuntimeError(f"No sha for {resolved.unresolve()}")
            self.sha = info.sha
            tree = iter(
                self.api.list_repo_tree(
                    resolved.repo_id,
                    resolved.path_in_repo or None,
                    recursive=True,
                    revision=self.sha,
                    repo_type=resolved.repo_type,
                )
            )
        while batch := list(islice(tree, self.PATHS)):
            if files := [e for e in batch if isinstance(e, RepoFile | BucketFile)]:
                yield files

    def expand(self, files: list[RepoFile | BucketFile]) -> list[RepoFile | BucketFile]:
        """The files with their last commits."""
        resolved = self.resolved
        if not isinstance(resolved, HfFileSystemResolvedRepositoryPath):
            return files
        repo = f"{resolved.repo_type}s/{resolved.repo_id}"
        # HfApi.get_paths_info does not retry a 429 or a 5xx
        response = http_backoff(
            "POST",
            f"{self.api.endpoint}/api/{repo}/paths-info/{self.sha}",
            data={"paths": [f.path for f in files], "expand": True},
            headers=self.api._build_hf_headers(),
        )
        hf_raise_for_status(response)
        expanded: list[RepoFile | BucketFile] = [
            RepoFile(**e) for e in response.json() if e.get("type") == "file"
        ]
        if len(expanded) != len(files):
            raise RuntimeError(
                f"paths-info of {repo}@{self.sha} named {len(expanded)} of "
                f"{len(files)} files"
            )
        return expanded
