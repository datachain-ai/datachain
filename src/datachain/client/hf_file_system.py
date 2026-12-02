"""Hugging Face filesystem support, imported only for HF clients."""

import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import replace
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from itertools import repeat
from typing import Any
from urllib.parse import quote

from huggingface_hub import HfFileSystem, hf_file_system
from huggingface_hub.constants import REPO_TYPES_URL_PREFIXES
from huggingface_hub.hf_api import RepoFile
from huggingface_hub.hf_file_system import (
    SPECIAL_REFS_REVISION_REGEX,
    HfFileSystemFile,
    HfFileSystemStreamFile,
)
from huggingface_hub.utils import EntryNotFoundError, HfHubHTTPError

from .hf import COMMIT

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


class HfPermissionError(PermissionError, FileNotFoundError):
    pass


def _restore_permission_error(
    cls: type[Exception], args: tuple, state: dict
) -> Exception:
    perm_cls = _permission_error_cls(cls)
    err = perm_cls.__new__(perm_cls, *args)
    Exception.__init__(err, *args)
    err.__dict__.update(state)
    return err


_PERMISSION_ERROR_CLASSES: dict[type[Exception], Any] = {}


def _permission_error_cls(cls: type[Exception]) -> Any:
    if (perm_cls := _PERMISSION_ERROR_CLASSES.get(cls)) is None:
        perm_cls = _PERMISSION_ERROR_CLASSES[cls] = type(
            cls.__name__,
            (cls, PermissionError),
            {
                "__module__": cls.__module__,
                "__reduce_ex__": lambda self, _proto: (
                    _restore_permission_error,
                    (cls, self.args, self.__dict__.copy()),
                ),
            },
        )
    return perm_cls


def _mark_permission_error(err: BaseException | None) -> bool:
    if isinstance(err, HfHubHTTPError):
        status = getattr(getattr(err, "response", None), "status_code", None)
        if status in (401, 403):
            if not isinstance(err, PermissionError):
                err.__class__ = _permission_error_cls(type(err))
            return True
    return False


@contextmanager
def _translate_auth_error():
    try:
        yield
    except HfHubHTTPError as e:
        _mark_permission_error(e)
        raise
    except FileNotFoundError as e:
        if _mark_permission_error(e.__cause__) and not isinstance(e, PermissionError):
            raise HfPermissionError(*e.args) from e.__cause__
        raise


class _PinnedFile(HfFileSystemFile):
    def _fetch_range(self, start, end):
        with _translate_auth_error():
            return super()._fetch_range(start, end)


class _PinnedStreamFile(HfFileSystemStreamFile):
    def read(self, length=-1):
        # huggingface_hub 0.x opens the stream here, without _open_connection()
        with _translate_auth_error():
            return super().read(length)

    def close(self):
        try:
            super().close()
        finally:
            if exit_stack := getattr(self, "_exit_stack", None):
                exit_stack.close()


class PinnedHfFileSystem(HfFileSystem):
    """Use the listed commit even when a URI names a branch or tag."""

    def resolve_path(self, path, revision=None):
        path = self._strip_protocol(path)
        with _translate_auth_error():
            if revision is None or path.startswith("buckets/"):
                return super().resolve_path(path)

            if parse_uri := getattr(hf_file_system, "parse_hf_uri", None):
                parsed = parse_uri(f"hf://{path}")
                uri = replace(parsed, revision=revision).to_uri()
                return super().resolve_path(uri, revision=revision)

            path, separator, rest = path.partition("@")
            prefix = next(
                (
                    p
                    for p in REPO_TYPES_URL_PREFIXES.values()
                    if p and path.startswith(p)
                ),
                "",
            )
            root = path[len(prefix) :]
            has_uri_revision = separator and "/" in rest and root.count("/") < 2
            resolve_path = (
                f"{path}@{quote(revision, safe='')}/{rest}"
                if has_uri_revision
                else path
            )
            resolved = super().resolve_path(resolve_path, revision=revision)
        if not separator:
            return resolved
        if (resolved.path_in_repo and not has_uri_revision) or path.endswith("/"):
            path_in_repo = f"{resolved.path_in_repo}@{rest}"
        else:
            match = SPECIAL_REFS_REVISION_REGEX.match(rest)
            path_in_repo = (
                rest[match.end() :].lstrip("/") if match else rest.partition("/")[2]
            )
        return replace(
            resolved, path_in_repo=path_in_repo, _raw_revision=quote(revision, safe="")
        )

    def _open(
        self,
        path: str,
        mode: str = "rb",
        block_size: int | None = None,
        revision: str | None = None,
        **kwargs,
    ):
        with _translate_auth_error():
            effective_block_size = (
                block_size
                if block_size is not None
                else getattr(self, "block_size", None)
            )
            if effective_block_size == 0 and "a" not in mode:
                kwargs["block_size"] = 0
                return _PinnedStreamFile(
                    self, path, mode=mode, revision=revision, **kwargs
                )
            if mode == "rb":  # a gated file is denied on its first read
                if effective_block_size is not None:
                    kwargs["block_size"] = effective_block_size
                return _PinnedFile(self, path, mode=mode, revision=revision, **kwargs)
            return super()._open(
                path, mode=mode, block_size=block_size, revision=revision, **kwargs
            )

    def get_file(self, rpath, *args, **kwargs):
        revision = kwargs.get("revision")
        if revision is not None:
            rpath = self.resolve_path(rpath, revision=revision).unresolve()
        with _translate_auth_error():
            return super().get_file(rpath, *args, **kwargs)

    def forget_tree(self, path: str) -> None:
        """Drop the cached listings of ``path`` and below: huggingface_hub 0.x
        and 1.x append a refreshed listing to the cached one."""
        under = f"{path}/"
        for cached in [p for p in self.dircache if p == path or p.startswith(under)]:
            self.dircache.pop(cached, None)

    def current_etag(self, path: str, revision: str | None = None) -> str:
        """The path's blob ID, or Xet hash in a bucket, asked of the Hub, not of
        a listing the SDK cached."""
        found: list[Any]
        with _translate_auth_error():
            resolved = self.resolve_path(path, revision=revision)
            if bucket_id := getattr(resolved, "bucket_id", None):
                found = [*self._api.get_bucket_paths_info(bucket_id, [resolved.path])]
            else:
                found = self._api.get_paths_info(
                    resolved.repo_id,
                    resolved.path_in_repo,
                    revision=resolved.revision,
                    repo_type=resolved.repo_type,
                )
        if not found:
            raise FileNotFoundError(path)
        info = found[0]
        return getattr(info, "blob_id", None) or getattr(info, "xet_hash", None) or ""

    def info(self, path, *args, **kwargs):
        kwargs.setdefault("expand_info", bool(getattr(self, "expand_info", False)))
        with _translate_auth_error():
            return super().info(path, *args, **kwargs)

    def ls(self, path, *args, **kwargs):
        with _translate_auth_error():
            return super().ls(path, *args, **kwargs)

    def find(self, path, *args, **kwargs):
        with _translate_auth_error():
            return super().find(path, *args, **kwargs)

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
        with _translate_auth_error(), ExitStack() as stack:
            sha = resolved.revision
            if not (sha and COMMIT.fullmatch(sha)):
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
