import asyncio
import errno
import os
import posixpath
import stat
import threading
from collections.abc import AsyncGenerator, Generator, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fsspec.implementations.local import LocalFileSystem

from datachain.fs.utils import path_to_fsspec_uri
from datachain.lib.external_storage import blob_sha1
from datachain.lib.file import File, FileRow
from datachain.progress import tqdm

from .fsspec import Client
from .ranges import LIST_WORKERS

if TYPE_CHECKING:
    from datachain.cache import Cache
    from datachain.client.writeconfig import WriteConfig
    from datachain.dataset import StorageURI


_WIN_FORBIDDEN_CHARS = frozenset('<>:"|?*')
_WIN_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        "CONIN$",
        "CONOUT$",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
        "COM\u00b9",
        "COM\u00b2",
        "COM\u00b3",
        "LPT\u00b9",
        "LPT\u00b2",
        "LPT\u00b3",
    }
)


class FileClient(Client):
    FS_CLASS = LocalFileSystem
    PREFIX = "file://"
    protocol = "file"
    NEEDS_PREFETCH = False
    LIST_PAGE_SIZE = 10_000

    @staticmethod
    def format_etag(etag: str) -> str:
        """Show the stored etag, plus mtime when it is ``st_mtime.hex()``.

        Local listings store mtime as ``float.hex()``. Conversion is limited to
        that canonical shape so non-canonical values stay intact.
        """
        rendered = str(etag)
        try:
            mtime = float.fromhex(rendered)
            if mtime.hex() != rendered:
                return rendered
            iso = datetime.fromtimestamp(mtime, UTC).isoformat()
        except (ValueError, OverflowError, OSError):
            return rendered
        return f"{rendered} (mtime {iso})"

    def __init__(
        self,
        name: str,
        fs_kwargs: dict[str, Any],
        cache: "Cache",
        use_symlinks: bool = False,
    ) -> None:
        super().__init__(name, fs_kwargs, cache)
        self.use_symlinks = use_symlinks

    @staticmethod
    def _write_kwargs(cfg: "WriteConfig", *, streaming: bool) -> dict[str, Any]:
        # Local files carry no content type / metadata; write metadata is ignored.
        return {}

    def url(
        self,
        path: str,
        expires: int = 3600,
        version_id: str | None = None,
        **kwargs,
    ) -> str:
        raise TypeError("Signed urls are not implemented for local file system")

    @classmethod
    def storage_uri(cls, storage_name: str) -> "StorageURI":
        from datachain.dataset import StorageURI

        return StorageURI(path_to_fsspec_uri(storage_name))

    @classmethod
    def ls_buckets(cls, **kwargs) -> Iterator[Any]:
        return iter(())

    @classmethod
    def split_url(cls, url: str) -> tuple[str, str]:
        if url[:7].lower() == "file://":
            url = FileClient.PREFIX + url[7:]
        else:
            url = path_to_fsspec_uri(url)

        os_path = LocalFileSystem._strip_protocol(url)
        if os.name == "nt":
            os_path = os_path.replace("\\", "/")
            url = url.replace("\\", "/")
        is_abs = os_path.startswith("/")

        # Preserve "directory" semantics when a trailing slash is present.
        if url.endswith("/"):
            bucket = os_path.rstrip("/")
            if is_abs and not bucket:
                bucket = "/"
            path = ""
        else:
            bucket, path = os_path.rsplit("/", 1)
            if is_abs and not bucket:
                bucket = "/"

        if os.name == "nt":
            bucket = bucket.removeprefix("/")
            if len(bucket) == 2 and bucket[1] == ":":
                bucket += "/"

        return bucket, path

    @classmethod
    def from_name(cls, name: str, cache: "Cache", kwargs) -> "FileClient":
        use_symlinks = kwargs.pop("use_symlinks", False)
        return cls(name, kwargs, cache, use_symlinks=use_symlinks)

    @classmethod
    def from_source(
        cls,
        uri: str,
        cache: "Cache",
        use_symlinks: bool = False,
        **kwargs,
    ) -> "FileClient":
        return cls(
            LocalFileSystem._strip_protocol(uri),
            kwargs,
            cache,
            use_symlinks=use_symlinks,
        )

    async def _get_current_file(self, file: "File") -> "File":
        info = self.fs.info(file.get_fs_path())
        return self.info_to_file(info, file.path)

    async def get_current_etag(self, file: "File") -> str:
        current = await self._get_current_file(file)
        if not file.etag.startswith("git:"):
            return current.etag
        if current.etag == file.version and (
            file.size < 0 or current.size == file.size
        ):
            return file.etag
        return f"git:{blob_sha1(file.get_fs_path())}"

    @staticmethod
    def validate_file_path(path: str) -> None:
        """Validate a file path for the local filesystem for safe IO.

        Extends the base cloud rules with local-specific checks: rejects
        absolute paths, Windows drive-letter prefixes, and empty segments
        (``//``).  On Windows, backslashes are treated as path separators.
        """
        if not path:
            raise ValueError(f"unsafe file path {path!r}: must not be empty")
        if "\x00" in path:
            raise ValueError(f"unsafe file path {path!r}: must not contain NUL bytes")

        # On Windows, backslash is a path separator — normalize so the
        # checks below work uniformly.  On Linux/macOS, backslash is a legal
        # filename character and must not be reinterpreted as a separator.
        if os.name == "nt":
            canonical = path.replace("\\", "/")
        else:
            canonical = path

        if canonical.endswith("/"):
            raise ValueError(f"unsafe file path {path!r}: must not be a directory")

        # Check dot segments before absolute-path check: traversal via '..' is
        # always rejected, even when the path also happens to be absolute.
        raw_parts = canonical.split("/")
        if any(part in (".", "..") for part in raw_parts):
            raise ValueError(f"unsafe file path {path!r}: must not contain '.' or '..'")

        # Disallow absolute paths; local file paths are interpreted relative to
        # the source/output prefix.
        if canonical.startswith("/"):
            raise ValueError(f"unsafe file path {path!r}: must not be absolute")

        # On Windows, a drive-letter prefix like "C:/" is absolute even
        # without a leading "/".  On Unix, colons are legal in filenames,
        # so only enforce this on Windows.
        if (
            os.name == "nt"
            and len(canonical) >= 2
            and canonical[0].isalpha()
            and canonical[1] == ":"
        ):
            raise ValueError(f"unsafe file path {path!r}: must not be absolute")

        # Disallow empty segments (e.g. 'dir//file.txt') to avoid implicit
        # normalization.
        if "//" in canonical:
            raise ValueError(
                f"unsafe file path {path!r}: must not contain empty segments"
            )

        if os.name == "nt":
            for part in raw_parts:
                if any(ord(ch) < 32 or ch in _WIN_FORBIDDEN_CHARS for ch in part):
                    raise ValueError(
                        f"unsafe file path {path!r}: contains forbidden Windows "
                        "character"
                    )
                if part.endswith((" ", ".")):
                    raise ValueError(
                        f"unsafe file path {path!r}: segment must not end with "
                        "space or dot on Windows"
                    )
                stem = part.partition(".")[0].rstrip(" ").upper()
                if stem in _WIN_RESERVED_NAMES:
                    raise ValueError(
                        f"unsafe file path {path!r}: contains reserved Windows "
                        f"name {part!r}"
                    )

    @classmethod
    def validate_source(cls, source: str) -> None:
        """On Windows, reject ``file://`` URIs without an explicit drive letter.

        fsspec silently prepends the current drive to paths like
        ``file:///bucket`` (→ ``C:/bucket``), which is ambiguous.
        """
        if os.name == "nt" and source.startswith("file://"):  # noqa: SIM102
            if not cls._has_drive_letter(source):
                raise ValueError(
                    "file:// source must include a drive letter on Windows "
                    "(e.g. file:///C:/path)"
                )

    @staticmethod
    def _has_drive_letter(source: str) -> bool:
        """Check whether a ``file://`` URI contains an explicit drive letter.

        On Windows, fsspec silently prepends the current drive to paths like
        ``file:///bucket`` (→ ``C:/bucket``).  We use this helper to detect
        and reject such ambiguous URIs early.
        """
        rest = source[len("file://") :].lstrip("/")
        return len(rest) >= 2 and rest[0].isalpha() and rest[1] == ":"

    def get_file_info(self, path: str, version_id: str | None = None) -> File:
        self.validate_file_path(path)
        info = self.fs.info(self.get_uri(path))
        return self.info_to_file(info, path)

    async def get_size(self, file: File) -> int:
        full_path = file.get_fs_path()

        size = self.fs.size(full_path)
        if size is None:
            raise FileNotFoundError(full_path)
        return int(size)

    async def get_file(
        self,
        lpath,
        rpath,
        callback,
        version_id: str | None = None,
        expected_size: int | None = None,
    ):
        return self.fs.get_file(
            lpath,
            rpath,
            callback=callback,
        )

    @staticmethod
    def _classify_scandir_entry(
        entry: "os.DirEntry[str]", is_nt: bool
    ) -> tuple[bool, os.stat_result | None]:
        """Classify a local scandir entry as ``(is_real_dir, stat_or_none)``.

        Returns ``(True, None)`` for non-symlink directories to descend into,
        ``(False, stat_result)`` for files (following file symlinks so mtimes
        match ``check_unchanged``), and ``(False, None)`` for entries to skip
        (broken symlinks, directory symlinks, or entries vanished mid-scan).
        """
        try:
            if not entry.is_symlink():
                if is_nt and getattr(entry, "is_junction", lambda: False)():
                    return False, None
                if entry.is_dir(follow_symlinks=False):
                    return True, None
                return False, entry.stat(follow_symlinks=False)
            st = entry.stat(follow_symlinks=True)
            return False, None if stat.S_ISDIR(st.st_mode) else st
        except OSError as exc:
            if exc.errno in (errno.ENOENT, errno.ELOOP):
                return False, None
            if exc.errno in (errno.EACCES, errno.EPERM) and entry.is_symlink():
                return False, entry.stat(follow_symlinks=False)
            raise

    @staticmethod
    def _scandir_file_entry(
        uri: str, rel_path: str, st: os.stat_result, *, as_rows: bool
    ) -> Any:
        mtime = st.st_mtime
        cls = FileRow if as_rows else File
        return cls(
            source=uri,
            path=rel_path,
            size=st.st_size,
            etag=mtime.hex(),
            is_latest=True,
            last_modified=datetime.fromtimestamp(mtime, UTC),
        )

    def _iter_scandir_entries(
        self, start_prefix: str, *, as_rows: bool = False
    ) -> Generator[list[Any], None, None]:
        """Synchronously walk a local directory tree with ``os.scandir``.

        Bypasses ``asyncio`` task-per-directory scheduling and
        ``fsspec.LocalFileSystem.ls``, skips ``.datachain-staging-*`` entries
        without descending, and resolves symlink targets via
        ``stat(follow_symlinks=True)`` so symlink mtimes match
        ``check_unchanged()``.
        """
        stripped = start_prefix.strip("/")
        norm = posixpath.normpath(stripped) if stripped else ""
        clean_prefix = "" if norm in ("", ".") else norm
        if clean_prefix and any(
            p.startswith(".datachain-staging-") for p in clean_prefix.split("/")
        ):
            return

        os_prefix = clean_prefix.replace("/", os.sep) if os.sep != "/" else clean_prefix
        root_dir = os.path.join(self.name, os_prefix) if os_prefix else self.name
        is_nt = os.name == "nt"
        uri = self.uri
        page_size = self.LIST_PAGE_SIZE
        classify = self._classify_scandir_entry
        make_entry = self._scandir_file_entry

        stack: list[tuple[str, str, bool]] = [(root_dir, clean_prefix, True)]
        page: list[Any] = []
        dir_count = 0

        progress_bar = tqdm(desc=f"Listing {uri}", unit=" objects", leave=False)
        try:
            while stack:
                dir_path, rel_prefix, is_root = stack.pop()
                try:
                    scanner = os.scandir(dir_path)
                except NotADirectoryError:
                    if not is_root:
                        continue
                    if (
                        not stat.S_ISDIR((root_st := os.stat(dir_path)).st_mode)
                        and not clean_prefix
                    ):
                        progress_bar.update(1)
                        yield [make_entry(uri, ".", root_st, as_rows=as_rows)]
                    return
                except FileNotFoundError:
                    if is_root:
                        raise
                    continue

                with scanner as entries:
                    for entry in entries:
                        name = entry.name
                        if name.startswith(".datachain-staging-"):
                            continue
                        rel_path = f"{rel_prefix}/{name}" if rel_prefix else name
                        is_dir, st = classify(entry, is_nt)
                        if is_dir:
                            stack.append((entry.path, rel_path, False))
                            dir_count += 1
                            continue
                        if st is None:
                            continue

                        page.append(make_entry(uri, rel_path, st, as_rows=as_rows))

                        if len(page) >= page_size:
                            progress_bar.update(len(page) + dir_count)
                            dir_count = 0
                            yield page
                            page = []

            if page:
                progress_bar.update(len(page) + dir_count)
                yield page
            elif dir_count:
                progress_bar.update(dir_count)
        finally:
            progress_bar.close()

    def uses_sync_scandir(self) -> bool:
        return (
            type(self) is FileClient
            and type(self.fs) is LocalFileSystem
            and "scandir" not in self.__dict__
            and "_fetch_default" not in self.__dict__
            and "_fetch_nested" not in self.__dict__
            and FileClient.scandir is _ORIGINAL_FILE_CLIENT_SCANDIR
            and FileClient._fetch_default is Client._fetch_default
            and FileClient._fetch_nested is Client._fetch_nested
        )

    async def scandir(
        self,
        start_prefix: str,
        method: str = "default",
        *,
        queue_size: int = 2 * LIST_WORKERS,
        as_rows: bool | None = None,
        **scan: Any,
    ) -> AsyncGenerator[Sequence[Any], None]:
        if method not in ("default", "nested") or not self.uses_sync_scandir():
            async for page in super().scandir(
                start_prefix, method, queue_size=queue_size, **scan
            ):
                yield page
            return
        emit_rows = self.encode_page is not None if as_rows is None else as_rows
        it = self._iter_scandir_entries(start_prefix, as_rows=emit_rows)
        state_lock = threading.Lock()
        running = False
        close_requested = threading.Event()

        def _next_page() -> list[Any] | None:
            nonlocal running
            with state_lock:
                if close_requested.is_set():
                    return None
                running = True
            try:
                return next(it, None)
            finally:
                with state_lock:
                    running = False
                    should_close = close_requested.is_set()
                if should_close:
                    it.close()

        try:
            while (next_page := await asyncio.to_thread(_next_page)) is not None:
                yield next_page
        finally:
            with state_lock:
                close_requested.set()
                should_close = not running
            if should_close:
                it.close()

    async def ls_dir(self, path):
        return [
            i
            for i in self.fs.ls(path, detail=True)
            if not any(
                p.startswith(".datachain-staging-")
                for p in i["name"].replace("\\", "/").split("/")
            )
        ]

    def rel_path(self, path):
        return posixpath.relpath(path, self.name)

    def get_uri(self, rel_path):
        """Build a full file:// URI for *rel_path* within this client's storage."""
        joined = Path(self.name, rel_path).as_posix()
        if rel_path.endswith("/") or not rel_path:
            joined += "/"
        return path_to_fsspec_uri(joined)

    def info_to_file(self, v: dict[str, Any], path: str) -> File:
        return File(
            source=self.uri,
            path=path,
            size=v.get("size", ""),
            etag=v["mtime"].hex(),
            is_latest=True,
            last_modified=datetime.fromtimestamp(v["mtime"], UTC),
        )

    def fetch_nodes(
        self,
        nodes,
        shared_progress_bar=None,
    ) -> None:
        if not self.use_symlinks:
            super().fetch_nodes(nodes, shared_progress_bar)

    def do_instantiate_object(self, file: File, dst: str) -> None:
        if self.use_symlinks:
            os.symlink(Path(self.name, file.path), dst)
        else:
            super().do_instantiate_object(file, dst)


_ORIGINAL_FILE_CLIENT_SCANDIR = FileClient.scandir
