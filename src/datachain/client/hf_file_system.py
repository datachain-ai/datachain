"""Hugging Face filesystem support, imported only for HF clients."""

import re
import sys
import threading
from collections.abc import Iterator
from dataclasses import replace
from typing import Any, Literal
from urllib.parse import parse_qsl, quote, urlparse

from huggingface_hub import (
    BucketFile,
    HfApi,
    HfFileSystem,
    RepoFile,
    hf_file_system,
    hf_hub_url,
)
from huggingface_hub.constants import DEFAULT_REVISION, HF_HUB_DOWNLOAD_TIMEOUT
from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError
from huggingface_hub.hf_file_system import (
    HfFileSystemFile,
    HfFileSystemResolvedBucketPath,
    HfFileSystemResolvedRepositoryPath,
    HfFileSystemStreamFile,
)
from huggingface_hub.utils import (
    EntryNotFoundError,
    HfUri,
    RevisionNotFoundError,
    build_hf_headers,
    get_session,
    hf_raise_for_status,
    http_backoff,
    parse_hf_uri,
)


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


def _commit_sha(api: HfApi, uri: HfUri) -> str:
    revision = quote(uri.revision or DEFAULT_REVISION, safe="")
    info = _repo_request(
        api, uri, "GET", f"revision/{revision}", params={"expand": "sha"}
    )
    if not (sha := info.get("sha")):
        raise RuntimeError(f"No sha for {uri.to_uri()}")
    return sha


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


class _PinnedStreamFile(HfFileSystemStreamFile):
    def url(self) -> str:
        return _file_url(self)

    def close(self) -> None:
        # the SDK releases a response only on garbage collection
        try:
            super().close()
        finally:
            self._exit_stack.close()
            self.response = None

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
            # from the first full response; reading .size can fetch metadata
            known = vars(self).get("_size", vars(self).get("size"))
            if known is not None and int(length) != known:
                raise OSError(f"{self.path} is {length} bytes, not {known} bytes")
            self.size = int(length)

    def _open_connection(self):
        if self.closed:  # the SDK reconnects a stream without a response
            raise ValueError("I/O operation on closed file.")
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


def _http_errors() -> tuple[type[Exception], ...]:
    """Errors of the SDK's HTTP library, httpx or httpx2."""
    errors: list[type[Exception]] = [OSError]
    for name in ("httpx2", "httpx"):  # loaded by the SDK, even under a custom client
        if (module := sys.modules.get(name)) is not None:
            errors.append(module.HTTPError)
    return tuple(errors)


_CREDENTIAL_HEADERS = {"authorization", "cookie"}


def _matches_range(response: Any, start: int, end: int) -> bool:
    headers = response.headers
    media_type = headers.get("Content-Type", "").partition(";")[0].strip().lower()
    if (
        response.status_code != 206
        or headers.get("Content-Encoding", "identity").lower() != "identity"
        or media_type == "multipart/byteranges"
    ):
        return False
    match = re.fullmatch(
        r"bytes ([0-9]+)-([0-9]+)/(\*|[0-9]+)",
        headers.get("Content-Range", ""),
        re.IGNORECASE,
    )
    if not match:
        return False
    try:
        first, last = int(match[1]), int(match[2])
        size = None if match[3] == "*" else int(match[3])
    except ValueError:
        return False
    return (
        first == start
        and first <= last < end
        and (size is None or last < size)
        and len(response.content) == last - first + 1
    )


class PinnedHfFileSystemFile(HfFileSystemFile):
    """Reuse a cross-origin redirect URL across range reads on an open file."""

    _resolved_url: str | None = None
    _resolved_url_reused: bool = False
    _can_cache_url: bool = True

    def url(self) -> str:
        return _file_url(self)

    def read(self, length: int = -1) -> bytes:
        if self.closed:  # the SDK streams a whole read without this check
            raise ValueError("I/O operation on closed file.")
        return super().read(length)

    def _request_range(self, url: str, start: int, end: int, *, auth: bool = True):
        headers = {
            "range": f"bytes={start}-{end - 1}",
            **self.fs._api._build_hf_headers(),
        }
        if not auth:
            headers = {
                key: val
                for key, val in headers.items()
                if key.lower() not in _CREDENTIAL_HEADERS
            }
        return hf_file_system.http_backoff(
            "GET",
            url,
            headers=headers,
            timeout=HF_HUB_DOWNLOAD_TIMEOUT,
            max_retries=5 if auth else 0,  # a failed reuse falls back to the Hub
        )

    def _fetch_range(self, start: int, end: int) -> bytes:
        if not getattr(self.resolved_path, "repo_id", None):  # a bucket
            try:
                return super()._fetch_range(start, end)
            except EntryNotFoundError as e:
                raise _gone(self) from e
        session = get_session()
        # a session that gained credentials meanwhile must not send them to the CDN
        if (resolved_url := self._resolved_url) and not _authorizes(session):
            try:
                r = self._request_range(resolved_url, start, end, auth=False)
            except _http_errors():
                r = None
            if r is not None and _matches_range(r, start, end):
                self._resolved_url_reused = True
                return r.content
            self._resolved_url = None
            if not self._resolved_url_reused:
                self._can_cache_url = False
            self._resolved_url_reused = False
        url = self.url()
        r = self._request_range(url, start, end)
        try:
            hf_file_system.hf_raise_for_status(r)
        except (EntryNotFoundError, RevisionNotFoundError) as e:
            raise _gone(self) from e
        final = str(r.url)
        if (
            self._can_cache_url
            and r.status_code == 206
            and not _authorizes(session)
            and urlparse(final).hostname != urlparse(url).hostname
            and all(key.lower() not in _CREDENTIAL_HEADERS for key in r.request.headers)
            and not any(
                "range" in key.lower()
                for key, _ in parse_qsl(urlparse(final).query, keep_blank_values=True)
            )
        ):
            self._resolved_url = final
        if r.status_code == 200:  # the whole file: the range was ignored
            return r.content[start:end]
        return r.content


def _authorizes(session: Any) -> bool:
    return session.auth is not None or any(
        key.lower() in _CREDENTIAL_HEADERS for key in session.headers
    )


class PinnedHfFileSystem(HfFileSystem):
    """Use the listed commit even when a URI names a branch or tag."""

    def parse_path(self, path: str, revision: str | None = None) -> HfUri:
        uri = parse_hf_uri(f"hf://{self._strip_protocol(path)}")
        if revision is not None and not uri.is_bucket:
            return replace(uri, revision=revision)
        return uri

    def resolve_path(
        self, path: str, revision: str | None = None
    ) -> HfFileSystemResolvedRepositoryPath | HfFileSystemResolvedBucketPath:
        # datasets/org/repo@main/a.txt with revision <sha> resolves as
        # datasets/org/repo@<sha>/a.txt; a bucket path has no revision
        if revision is None:
            return super().resolve_path(path)
        uri = self.parse_path(path, revision)
        return super().resolve_path(uri.to_uri(), revision=uri.revision)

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
        if mode != "rb":
            return super()._open(
                path, mode=mode, block_size=block_size, revision=revision, **kwargs
            )
        block_size = block_size if block_size is not None else self.block_size
        if block_size is not None:
            kwargs["block_size"] = block_size
        cls = _PinnedStreamFile if block_size == 0 else PinnedHfFileSystemFile
        return cls(self, path, mode=mode, revision=revision, **kwargs)

    def commit_of(self, uri: HfUri) -> str:
        """Resolve the repository revision to a commit for reading."""
        try:
            sha = _commit_sha(self._api, uri)
        except (RepositoryNotFoundError, RevisionNotFoundError) as e:
            raise FileNotFoundError(uri.to_uri()) from e
        # The SDK checks this cache when opening the file at its commit.
        self._repo_and_revision_exists_cache[uri.type, uri.id, sha] = True, None
        return sha

    def size_at(self, uri: HfUri, revision: str | None) -> int | None:
        """Look up one file's size at the requested revision."""
        try:
            entries = self._api.get_paths_info(
                uri.id, [uri.path_in_repo], revision=revision, repo_type=uri.type
            )
        except (RepositoryNotFoundError, RevisionNotFoundError) as e:
            raise FileNotFoundError(uri.to_uri()) from e
        return next((e.size for e in entries if isinstance(e, RepoFile)), None)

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
            self.sha = _commit_sha(self.api, uri)
            if self.stop.is_set():
                return
            tree = iter(
                self.api.list_repo_tree(
                    uri.id,
                    uri.path_in_repo or None,
                    recursive=True,
                    revision=self.sha,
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
