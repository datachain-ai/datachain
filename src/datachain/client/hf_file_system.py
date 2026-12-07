"""Hugging Face filesystem support, imported only for HF clients."""

from dataclasses import replace
from typing import Any

from huggingface_hub import HfFileSystem, hf_hub_url
from huggingface_hub.hf_file_system import (
    HfFileSystemFile,
    HfFileSystemResolvedBucketPath,
    HfFileSystemResolvedRepositoryPath,
    HfFileSystemStreamFile,
)
from huggingface_hub.utils import (
    EntryNotFoundError,
    RevisionNotFoundError,
    parse_hf_uri,
)


def _file_url(file_obj: HfFileSystemFile | HfFileSystemStreamFile) -> str:
    """The file's URL at its resolved revision."""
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


def _gone(file_obj: HfFileSystemFile) -> OSError:
    """The error when a file's path or commit is gone; with a known size, the first
    read raises it instead of open(). It names the revision only if it's a commit."""
    from .hf import COMMIT, _unavailable

    revision = getattr(file_obj.resolved_path, "revision", None) or ""
    pinned = revision if COMMIT.fullmatch(revision) else None
    return _unavailable(FileNotFoundError(file_obj.path), file_obj.path, pinned)


class _PinnedFile(HfFileSystemFile):
    def url(self) -> str:
        return _file_url(self)

    def _fetch_range(self, start: int, end: int) -> bytes:
        try:
            return super()._fetch_range(start, end)
        except (EntryNotFoundError, RevisionNotFoundError) as e:
            raise _gone(self) from e


class _PinnedStreamFile(HfFileSystemStreamFile):
    def url(self) -> str:
        return _file_url(self)

    def _take_size(self) -> None:
        """The size a full, unencoded response announces."""
        if getattr(self.response, "status_code", None) != 200:
            return
        headers = getattr(self.response, "headers", None) or {}
        if (
            headers.get("Content-Encoding", "identity").lower() == "identity"
            and (length := headers.get("Content-Length"))
            and str(length).isdigit()
        ):
            known = getattr(self, "size", None)  # from the first full response
            if known is not None and int(length) != known:
                raise OSError(f"{self.path} is {length} bytes, not {known} bytes")
            self.size = int(length)

    def _open_connection(self):
        try:
            super()._open_connection()
        except EntryNotFoundError as e:  # a known size skips the lookup
            raise FileNotFoundError(self.path) from e
        except RevisionNotFoundError as e:
            raise _gone(self) from e
        self._take_size()
        if getattr(self.response, "status_code", None) == 200 and self.loc > 0:
            # a full body on resume: skip what was read
            resume_loc, self.loc = self.loc, 0
            while self.loc < resume_loc:
                skipped = self._read_from_stream(
                    self._stream_iterator, min(resume_loc - self.loc, 1 << 23)
                )
                if not skipped:
                    raise OSError(f"{self.path} ended before byte {resume_loc}")
                self.loc += len(skipped)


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

    def _open(
        self,
        path: str,
        mode: str = "rb",
        block_size: int | None = None,
        revision: str | None = None,
        **kwargs: Any,
    ) -> HfFileSystemFile | HfFileSystemStreamFile:
        if mode != "rb":
            return super()._open(
                path, mode=mode, block_size=block_size, revision=revision, **kwargs
            )
        block_size = block_size if block_size is not None else self.block_size
        if block_size is not None:
            kwargs["block_size"] = block_size
        cls = _PinnedStreamFile if block_size == 0 else _PinnedFile
        return cls(self, path, mode=mode, revision=revision, **kwargs)

    def commit_of(self, resolved: HfFileSystemResolvedRepositoryPath) -> str:
        """The commit a branch or tag of ``resolved``'s repository points to."""
        info = self._api.repo_info(
            resolved.repo_id,
            revision=resolved.revision,
            repo_type=resolved.repo_type,
        )
        return info.sha or resolved.revision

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
