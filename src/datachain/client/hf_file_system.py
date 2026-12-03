"""Hugging Face filesystem support, imported only for HF clients."""

import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from dataclasses import replace
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from itertools import repeat
from typing import Any

from huggingface_hub import HfFileSystem
from huggingface_hub.hf_api import RepoFile
from huggingface_hub.hf_file_system import (
    HfFileSystemResolvedBucketPath,
    HfFileSystemResolvedRepositoryPath,
)
from huggingface_hub.utils import EntryNotFoundError, HfHubHTTPError, parse_hf_uri

_COMMIT = re.compile(r"[0-9a-f]{40}")
_RATELIMIT_RESET = re.compile(r'"[^"]+"\s*;\s*r\s*=\s*0\s*;\s*t\s*=\s*(\d+)')
_FILE_ATTRS = ("size", "blob_id", "lfs", "last_commit", "security", "xet_hash")


def _retry_delay(response: Any, attempt: int) -> float:
    hdrs = {k.lower(): v for k, v in (getattr(response, "headers", None) or {}).items()}
    delays = []
    if (rl := hdrs.get("ratelimit")) and (m := _RATELIMIT_RESET.search(rl)):
        delays.append(float(m.group(1)))
    if (raw := hdrs.get("retry-after")) is not None:
        try:
            delays.append(max(0.0, float(raw)))
        except ValueError:
            with suppress(TypeError, ValueError, OverflowError):
                dt = parsedate_to_datetime(raw)
                dt = dt if dt.tzinfo else dt.replace(tzinfo=UTC)
                delays.append(max(0.0, (dt - datetime.now(UTC)).total_seconds()))
    return max(delays, default=float(2**attempt))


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

    def forget_tree(self, path: str) -> None:
        """Drop the cached listings of ``path`` and below: huggingface_hub 1.x
        appends a refreshed listing to the cached one."""
        under = f"{path}/"
        for cached in [p for p in self.dircache if p == path or p.startswith(under)]:
            self.dircache.pop(cached, None)

    def _fetch_paths_info(self, repo_id: str, kw: dict[str, Any], batch: list[str]):
        deadline = time.monotonic() + 60.0
        for attempt in range(4):
            try:
                return self._api.get_paths_info(repo_id, batch, expand=True, **kw)
            except HfHubHTTPError as err:
                if getattr(err.response, "status_code", None) != 429 or attempt == 3:
                    raise
                delay = _retry_delay(err.response, attempt)
                if time.monotonic() + delay > deadline:
                    raise
                time.sleep(delay)
        raise AssertionError

    def list_repo_files(self, resolved: Any) -> dict[str, dict[str, Any]]:
        prefix = f"{replace(resolved, path_in_repo='').unresolve()}/"
        path_in_repo = resolved.path_in_repo.strip("/")
        repo_id, rtype = resolved.repo_id, resolved.repo_type
        with ExitStack() as stack:
            sha = resolved.revision
            if not (sha and _COMMIT.fullmatch(sha)):
                sha = self._api.repo_info(repo_id, revision=sha, repo_type=rtype).sha
                if not sha:
                    raise RuntimeError(f"No sha for {repo_id}@{resolved.revision}")
            kw = {"revision": sha, "repo_type": rtype}
            single_file = False
            try:
                tree = self._api.list_repo_tree(
                    repo_id, path_in_repo or None, recursive=True, expand=False, **kw
                )
                paths = list(
                    dict.fromkeys(e.path for e in tree if isinstance(e, RepoFile))
                )
            except EntryNotFoundError:
                if not path_in_repo:
                    raise
                paths, single_file = [path_in_repo], True
            if not paths:
                return {}
            batches = [paths[i : i + 50] for i in range(0, len(paths), 50)]
            raw = getattr(self, "max_workers", None)
            w = self.storage_options.get("max_workers") if raw is None else raw
            workers = min(len(batches), max(1, min(16, int(16 if w is None else w))))
            mapper: Any = map
            if workers > 1:
                pool = ThreadPoolExecutor(max_workers=workers)
                stack.callback(pool.shutdown, wait=True, cancel_futures=True)
                mapper = pool.map
            expanded: dict[str, dict[str, Any]] = {}
            args = (self._fetch_paths_info, repeat(repo_id), repeat(kw), batches)
            for batch, entries in zip(batches, mapper(*args), strict=True):
                if single_file and not entries:
                    raise FileNotFoundError(resolved.unresolve())
                returned = [e.path for e in entries if isinstance(e, RepoFile)]
                if len(returned) != len(entries) or sorted(returned) != sorted(batch):
                    other = {
                        getattr(e, "path", repr(e))
                        for e in entries
                        if not isinstance(e, RepoFile) or returned.count(e.path) > 1
                    }
                    bad = sorted((set(batch) ^ set(returned)) | other)
                    raise RuntimeError(f"Bad paths-info {repo_id}@{sha}: {bad}")
                for e in entries:
                    name = f"{prefix}{e.path}"
                    info = {k: getattr(e, k) for k in _FILE_ATTRS if hasattr(e, k)}
                    expanded[name] = {**info, "name": name, "type": "file"}
        return {name: expanded[name] for name in sorted(expanded)}
