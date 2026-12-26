"""Local export I/O, symlink safety, relpath validation, and threaded `FileExporter`."""

import errno
import hashlib
import logging
import os
import shutil
import stat
import sys
import tempfile
import threading
import unicodedata
import uuid
from collections.abc import Callable, Iterable
from contextlib import suppress
from typing import TYPE_CHECKING, Literal

from fsspec.utils import stringify_path

from datachain.nodes_thread_pool import NodesThreadPool

if TYPE_CHECKING:
    from typing import IO, BinaryIO

    from datachain.lib.file import File

logger = logging.getLogger("datachain")

ExportPlacement = Literal[
    "filename", "etag", "fullpath", "checksum", "filepath", "relpath"
]

EXPORT_FILES_MAX_THREADS = 5
CONTENT_DIGEST_CHUNK_SIZE = 1024 * 1024


def _sha256_copy(src: "BinaryIO", sink: "IO[bytes] | None" = None) -> str:
    """Stream `src` in 1 MiB chunks, optionally writing to `sink`, returning SHA-256."""
    hasher = hashlib.sha256()
    while chunk := src.read(CONTENT_DIGEST_CHUNK_SIZE):
        hasher.update(chunk)
        if sink is not None:
            sink.write(chunk)
    return f"sha256:{hasher.hexdigest()}"


def _open_sibling_temp(parent: str, *, mode: int) -> "tuple[BinaryIO, str]":
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    for _ in range(100):
        tmp = os.path.join(parent, f".dc-{uuid.uuid4().hex[:12]}")
        try:
            fd = os.open(tmp, flags, mode)
        except FileExistsError:
            continue
        return os.fdopen(fd, "wb"), tmp
    raise FileExistsError(f"Could not create temp file in {parent!r}")


def _is_special_file(st: os.stat_result) -> bool:
    return (
        not stat.S_ISREG(st.st_mode)
        and not stat.S_ISLNK(st.st_mode)
        and not stat.S_ISDIR(st.st_mode)
    )


def _replace_staged_local(tmp: str, dst: str) -> None:
    try:
        os.replace(tmp, dst)
    except PermissionError as orig_exc:
        if os.name != "nt" or os.path.islink(dst):
            raise
        try:
            st_dst = os.lstat(dst)
        except OSError:
            raise orig_exc from None
        if not stat.S_ISREG(st_dst.st_mode):
            raise
        orig_mode = stat.S_IMODE(st_dst.st_mode)
        os.chmod(dst, stat.S_IWRITE)
        try:
            os.replace(tmp, dst)
        except BaseException:
            with suppress(OSError):
                os.chmod(dst, orig_mode)
            raise


def _atomic_write_local(
    src: "BinaryIO",
    dst: str,
    *,
    target_mode: int | None = None,
    digest_check: Callable[[str], None] | None = None,
) -> None:
    """Write `src` to a sibling temp file and atomically replace `dst`."""
    try:
        st = os.lstat(dst)
    except FileNotFoundError:
        st = None

    if st is not None:
        if os.path.isdir(dst):
            raise IsADirectoryError(errno.EISDIR, "Is a directory", dst)
        if _is_special_file(st):
            raise OSError(errno.EINVAL, f"Refusing to replace special file: {dst!r}")
        if stat.S_ISLNK(st.st_mode):
            try:
                target_st = os.stat(dst)
            except OSError:
                target_st = None
            if target_st is not None and _is_special_file(target_st):
                raise OSError(
                    errno.EINVAL, f"Refusing to replace special file: {dst!r}"
                )
        if target_mode is None and os.name != "nt" and stat.S_ISREG(st.st_mode):
            target_mode = stat.S_IMODE(st.st_mode) & 0o777

    # Private 0o600 during staging when applying an explicit/preserved mode;
    # 0o666 lets the kernel apply the live process umask for brand-new files.
    create_mode = 0o600 if target_mode is not None else 0o666
    tmp: str | None = None
    try:
        dst_f, tmp = _open_sibling_temp(os.path.dirname(dst) or ".", mode=create_mode)
        with dst_f:
            if digest_check is not None:
                actual = _sha256_copy(src, dst_f)
                dst_f.flush()
                digest_check(actual)
            else:
                shutil.copyfileobj(src, dst_f, length=8 * 1024 * 1024)
                dst_f.flush()
            if target_mode is not None and os.name != "nt" and hasattr(os, "fchmod"):
                os.fchmod(dst_f.fileno(), target_mode & 0o777)
        _replace_staged_local(tmp, dst)
    except BaseException:
        if tmp is not None:
            with suppress(OSError):
                os.unlink(tmp)
        raise


def _write_local_plain(src: "BinaryIO", dst: str) -> None:
    """Write `src` to `dst`, updating regular files in-place and replacing symlinks."""
    try:
        st = os.lstat(dst)
    except FileNotFoundError:
        _atomic_write_local(src, dst)
        return

    if stat.S_ISLNK(st.st_mode):
        try:
            target_st = os.stat(dst)
        except OSError:
            target_st = None
        if target_st is not None:
            if stat.S_ISDIR(target_st.st_mode):
                raise IsADirectoryError(errno.EISDIR, "Is a directory", dst)
            if _is_special_file(target_st):
                with open(dst, "wb") as special_f:
                    shutil.copyfileobj(src, special_f, length=8 * 1024 * 1024)
                return
        _atomic_write_local(src, dst)
        return

    with open(dst, "wb") as inplace_f:
        shutil.copyfileobj(src, inplace_f, length=8 * 1024 * 1024)


def _realpath_local(path: str) -> str:
    """Resolve symlinks and strip Windows verbatim prefixes."""
    from datachain.fs.utils import _strip_win_verbatim

    return _strip_win_verbatim(os.path.realpath(path))


def _check_parent_within_output(
    output_abs: str, dst: str, *, out_real: str | None = None
) -> str:
    """Reject local destination paths whose parent resolves outside `output_abs`."""
    from datachain.fs.utils import _strip_win_verbatim, is_subpath

    resolved_out = (
        _strip_win_verbatim(out_real)
        if out_real is not None
        else _realpath_local(output_abs)
    )
    parent_real = _realpath_local(os.path.dirname(dst))
    if os.path.normcase(parent_real) != os.path.normcase(
        resolved_out
    ) and not is_subpath(resolved_out, parent_real):
        raise ValueError(f"symlink escape detected in output directory: {dst!r}")
    return parent_real


def _record_relpath_key(
    key: str,
    relpath: str,
    seen: dict[str, str],
    dirs: set[str],
) -> None:
    if key in seen:
        raise ValueError(f"relpath collision: {seen[key]!r} vs {relpath!r}")
    if key in dirs:
        raise ValueError(f"file-vs-directory relpath conflict: {relpath!r}")
    parts = key.split("/")
    for i in range(1, len(parts)):
        prefix = "/".join(parts[:i])
        if prefix in seen:
            raise ValueError(
                f"file-vs-directory relpath conflict: {relpath!r} vs {seen[prefix]!r}"
            )
        dirs.add(prefix)
    seen[key] = relpath


def _is_case_insensitive_dir(path: str) -> bool:
    probe = os.path.abspath(path)
    while not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    if os.path.isdir(probe):
        try:
            fd, tmp_path = tempfile.mkstemp(dir=probe, prefix=".dc-Case-")
            os.close(fd)
            try:
                swapped = os.path.join(probe, os.path.basename(tmp_path).swapcase())
                return os.path.exists(swapped) and os.path.samefile(tmp_path, swapped)
            finally:
                os.unlink(tmp_path)
        except OSError:
            pass
    return os.name == "nt" or sys.platform == "darwin"


def _relpath_key(path: str, *, case_insensitive: bool) -> str:
    if case_insensitive:
        return unicodedata.normalize(
            "NFC", unicodedata.normalize("NFD", path).casefold()
        )
    return unicodedata.normalize("NFC", path)


def _check_existing_local_obstructions(
    output_abs: str, canonical: str, relpath: str
) -> None:
    if os.path.lexists(output_abs) and not os.path.isdir(output_abs):
        raise ValueError(f"existing non-directory at output path: {output_abs!r}")
    parts = canonical.split("/")
    cur = output_abs
    for part in parts[:-1]:
        cur = os.path.join(cur, part)
        if os.path.lexists(cur) and not os.path.isdir(cur):
            raise ValueError(f"existing non-directory at parent path: {relpath!r}")
    dst = os.path.join(cur, parts[-1])
    if os.path.isdir(dst):
        raise ValueError(f"existing directory at destination path: {relpath!r}")


def _symlink_depends_on(src_path: str, dst_path: str) -> bool:
    """True if resolving `src_path` traverses the symlink entry `dst_path`."""
    try:
        dst_st = os.lstat(dst_path)
    except OSError:
        return False
    cur = src_path
    seen: set[tuple[int, int]] = set()
    for _ in range(40):
        try:
            st = os.lstat(cur)
        except OSError:
            return False
        if os.path.samestat(st, dst_st):
            return True
        if not stat.S_ISLNK(st.st_mode):
            return False
        key = (st.st_dev, st.st_ino)
        if key in seen:
            return False
        seen.add(key)
        target = os.readlink(cur)
        cur = (
            target
            if os.path.isabs(target)
            else os.path.join(os.path.dirname(cur), target)
        )
    return False


def _replace_symlink_atomic(source: str, destination: str) -> None:
    parent = os.path.dirname(destination) or "."
    tmp_link = os.path.join(parent, f".dc-link-{uuid.uuid4().hex[:12]}")
    os.symlink(source, tmp_link)
    try:
        os.replace(tmp_link, destination)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp_link)
        raise


def _resolve_local_output(
    output: str | os.PathLike[str],
    *,
    case_insensitive: bool | None = None,
    is_case_insensitive_dir: Callable[[str], bool] | None = None,
) -> tuple[str, str | None, str | None, bool]:
    """Return ``(output_str, output_abs, out_real, case_insensitive)``."""
    from datachain.client.fsspec import Client
    from datachain.client.local import FileClient

    output_str = stringify_path(output)
    if Client.get_implementation(output_str) is not FileClient:
        return output_str, None, None, bool(case_insensitive)
    output_abs = os.path.abspath(FileClient.FS_CLASS._strip_protocol(output_str))
    out_real = _realpath_local(output_abs)
    if case_insensitive is None:
        check_ci = is_case_insensitive_dir or _is_case_insensitive_dir
        case_insensitive = check_ci(out_real)
    return output_str, output_abs, out_real, case_insensitive


def validate_relpaths(
    relpaths: Iterable[str],
    output: str | os.PathLike[str] | None = None,
    *,
    case_insensitive: bool | None = None,
) -> None:
    """Preflight-validate destination paths before export."""
    from datachain.client.local import FileClient

    output_abs: str | None = None
    out_real: str | None = None
    if output is not None:
        _, output_abs, out_real, case_insensitive = _resolve_local_output(
            output, case_insensitive=case_insensitive
        )
    else:
        case_insensitive = bool(case_insensitive)

    seen: dict[str, str] = {}
    dirs: set[str] = set()
    resolved_seen: dict[str, str] = {}
    resolved_dirs: set[str] = set()
    for relpath in relpaths:
        FileClient.validate_file_path(relpath)
        canonical = relpath.replace("\\", "/") if os.name == "nt" else relpath
        key = _relpath_key(canonical, case_insensitive=case_insensitive)
        _record_relpath_key(key, relpath, seen, dirs)
        if output_abs is not None:
            assert out_real is not None
            dst_rel = canonical.replace("/", os.sep) if os.name == "nt" else canonical
            dst = os.path.join(output_abs, dst_rel)
            parent_real = _check_parent_within_output(
                output_abs, dst, out_real=out_real
            )
            _check_existing_local_obstructions(output_abs, canonical, relpath)
            filename = canonical.rsplit("/", 1)[-1]
            if os.path.normcase(parent_real) == os.path.normcase(out_real):
                resolved_rel = filename
            else:
                rel_parent = os.path.relpath(parent_real, out_real)
                if os.name == "nt":
                    rel_parent = rel_parent.replace("\\", "/")
                resolved_rel = f"{rel_parent}/{filename}"
            resolved_key = _relpath_key(resolved_rel, case_insensitive=case_insensitive)
            _record_relpath_key(resolved_key, relpath, resolved_seen, resolved_dirs)


def _canonical_cloud_uri(uri: str) -> str:
    from datachain.client.fsspec import Client
    from datachain.fs.utils import path_to_fsspec_uri

    norm = path_to_fsspec_uri(uri)
    cls = Client.get_implementation(norm)
    storage, rel = cls.split_url(norm)
    base = str(cls.storage_uri(storage))
    return f"{base}{rel}" if base.endswith("/") else f"{base}/{rel}"


class FileExporter(NodesThreadPool):
    """Export files concurrently using a thread pool."""

    def __init__(
        self,
        output: str | os.PathLike[str],
        placement: ExportPlacement | None,
        use_cache: bool,
        link_type: Literal["copy", "symlink"],
        max_threads: int = EXPORT_FILES_MAX_THREADS,
        client_config: dict | None = None,
    ):
        from datachain.client.fsspec import Client
        from datachain.client.local import FileClient

        super().__init__(max_threads)
        self.output = output
        self.placement = placement
        self.use_cache = use_cache
        self.link_type = link_type
        self.client_config = client_config
        self.is_local = Client.get_implementation(output) is FileClient
        self._dest_locks = tuple(threading.Lock() for _ in range(256))

    def done_task(self, done):
        for task in done:
            task.result()

    def do_task(self, file: "File | None"):
        from datachain.lib.file import File

        # a union arm may be a non-File value (e.g. Union[File, str]); skip it
        if isinstance(file, File):
            resolved_placement = file._resolve_placement(self.placement)
            suffix = file._get_destination_suffix(resolved_placement)
            # a local disk cannot hold an empty path segment
            if self.is_local and "//" in suffix:
                logger.warning("File '%s' not exported: path has '//'", file.path)
            else:
                lock_key = (
                    unicodedata.normalize("NFC", suffix.replace("\\", "/")).casefold()
                    if self.is_local
                    else suffix
                )
                with self._dest_locks[hash(lock_key) & 255]:
                    file.export(
                        self.output,
                        resolved_placement,
                        self.use_cache,
                        link_type=self.link_type,
                        client_config=self.client_config,
                    )
        self.increase_counter(1)
