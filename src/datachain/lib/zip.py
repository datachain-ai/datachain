import functools
import io
import os
import stat
import struct
import tempfile
import zipfile
import zlib
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import PureWindowsPath
from typing import Any, BinaryIO, cast

from fsspec.asyn import get_loop, sync
from fsspec.callbacks import DEFAULT_CALLBACK

from datachain.cache import ReadonlyCache
from datachain.client.fileslice import FileSlice, FileWrapper
from datachain.lib.file import PARTIAL_READ_BLOCK_SIZE, File, VFileError, ZipVFile

__all__ = ["process_zip"]

_LOCAL_HEADER = struct.Struct("<4s5H3I2H")
_END_SIZE = 22
_ZSTD_METHODS = {20, 93}
_METHODS = {
    zipfile.ZIP_STORED,
    zipfile.ZIP_DEFLATED,
    zipfile.ZIP_BZIP2,
    zipfile.ZIP_LZMA,
    *_ZSTD_METHODS,
}


class _RangeFallbackStream(io.BufferedIOBase):
    """Wrap a remote stream to download/cache the archive if range reads fail."""

    def __init__(self, file: File, client: Any, fd: BinaryIO):
        self.file = file
        self.client = client
        self._fd = fd
        self._pos = fd.tell()
        self._fallback_fd: BinaryIO | None = None
        self._temp_path: str | None = None
        self._stack = ExitStack()

    @property
    def _active(self) -> BinaryIO:
        return self._fallback_fd if self._fallback_fd is not None else self._fd

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return self._active.seekable()

    def tell(self) -> int:
        self._checkClosed()
        return self._active.tell()

    def seek(self, position: int, whence: int = io.SEEK_SET) -> int:
        self._checkClosed()
        if whence not in (io.SEEK_SET, io.SEEK_CUR, io.SEEK_END) or (
            whence == io.SEEK_SET and position < 0
        ):
            raise ValueError("Invalid seek arguments")
        try:
            pos = self._active.seek(position, whence)
        except ValueError:
            if self._fallback_fd is not None:
                raise
            fallback = self._open_fallback()
            if whence == io.SEEK_CUR:
                fallback.seek(self._pos)
            pos = fallback.seek(position, whence)
        self._pos = pos
        return pos

    def _cleanup_temp(self) -> None:
        self._stack.close()
        self._fallback_fd = None
        if self._temp_path is not None:
            try:
                os.unlink(self._temp_path)
            except OSError:
                pass
            self._temp_path = None

    def _open_fallback(self) -> BinaryIO:
        try:
            if not isinstance(self.client.cache, ReadonlyCache):
                self.file.ensure_cached()
                cache_path = self.client.cache.get_path(self.file)
                if cache_path is None:
                    raise RuntimeError("Archive was not cached")
                self._fallback_fd = self._stack.enter_context(
                    open(cache_path, "rb")  # noqa: SIM115
                )
            else:
                self.client.check_unchanged(self.file)
                fd, tmp_path = tempfile.mkstemp(
                    dir=self.client.cache.tmp_dir or None, prefix="dc-zip-"
                )
                os.close(fd)
                self._temp_path = tmp_path
                sync(
                    get_loop(),
                    functools.partial(
                        self.client.get_file,
                        self.file.get_fs_path(),
                        tmp_path,
                        callback=self.file._download_cb or DEFAULT_CALLBACK,
                        version_id=self.file.version,
                    ),
                )
                if self.file.size > 0 and os.path.getsize(tmp_path) != self.file.size:
                    raise VFileError(
                        "Downloaded ZIP archive size changed",
                        self.file.source,
                        self.file.path,
                    )
                self._fallback_fd = self._stack.enter_context(
                    open(tmp_path, "rb")  # noqa: SIM115
                )
        except VFileError:
            self._cleanup_temp()
            raise
        except Exception as exc:
            self._cleanup_temp()
            raise VFileError(
                f"Failed to read ZIP archive without range support: {exc}",
                self.file.source,
                self.file.path,
            ) from exc
        return self._fallback_fd

    def _read_from(self, target: BinaryIO, use_read1: bool, size: int | None) -> bytes:
        count = -1 if size is None else size
        if use_read1:
            read1 = getattr(target, "read1", None)
            if read1 is not None:
                return read1(count)
        return target.read(count)

    def _read_with_fallback(self, use_read1: bool, size: int | None) -> bytes:
        self._checkClosed()
        pos = self._pos
        if self._fallback_fd is not None:
            data = self._read_from(self._fallback_fd, use_read1, size)
            self._pos += len(data)
            return data
        try:
            data = self._read_from(self._fd, use_read1, size)
            self._pos += len(data)
            return data
        except ValueError as exc:
            fallback = self._open_fallback()
            try:
                fallback.seek(pos)
                data = self._read_from(fallback, use_read1, size)
            except (OSError, ValueError) as read_exc:
                raise VFileError(
                    f"Failed to read ZIP archive after fallback: {read_exc}",
                    self.file.source,
                    self.file.path,
                ) from exc
            self._pos = pos + len(data)
            return data

    def read(self, size: int | None = -1) -> bytes:
        return self._read_with_fallback(False, size)

    def read1(self, size: int | None = -1) -> bytes:
        return self._read_with_fallback(True, size)

    def close(self) -> None:
        self._cleanup_temp()
        super().close()


@contextmanager
def _open_archive(file: File) -> Iterator[BinaryIO]:
    if file._catalog is None:
        raise RuntimeError("Cannot open file: catalog is not set")
    if file.location:
        raise VFileError("Nested ZIP archives are unsupported", file.source, file.path)
    client = file._catalog.get_client(file.source)
    with client.open_object(
        file, use_cache=True, cb=file._download_cb, block_size=0
    ) as fd:
        if isinstance(fd, FileWrapper) and file.source.startswith(
            ("http://", "https://")
        ):
            with _RangeFallbackStream(file, client, fd) as stream:
                try:
                    stream.seek(0, io.SEEK_END)
                except (OSError, ValueError) as exc:
                    raise VFileError(
                        "ZIP requires a seekable archive", file.source, file.path
                    ) from exc
                yield cast("BinaryIO", stream)
            return
        try:
            fd.seek(0, io.SEEK_END)
        except (OSError, ValueError) as exc:
            raise VFileError(
                "ZIP requires a seekable archive", file.source, file.path
            ) from exc
        yield fd


class _CommentlessZip(FileSlice):
    """Present an EOCD with a zero comment length to zipfile's fast path."""

    def __init__(self, fd: BinaryIO, offset: int, tail: bytes):
        super().__init__(fd, 0, offset + len(tail), "")
        self.tail_offset = offset
        self.tail = tail[:-2] + bytes(2)

    def read(self, size: int | None = -1) -> bytes:
        available = self.size - self.tell()
        count = available if size is None or size < 0 else min(size, available)
        prefix = super().read(min(count, max(0, self.tail_offset - self.tell())))
        count -= len(prefix)
        start = self.tell() - self.tail_offset
        self.position += count
        return prefix + self.tail[start : start + count]


def _directory_stream(fd: BinaryIO):
    end = fd.tell()
    pos = max(0, end - (65535 + _END_SIZE))
    fd.seek(pos)
    tail = fd.read(end - pos)
    index = tail.rfind(b"PK\x05\x06")
    best_end = stop_at = fallback_stop = 0
    while index >= 0:
        stop = index + _END_SIZE
        if stop <= len(tail):
            if not fallback_stop:
                fallback_stop = stop
            length = int.from_bytes(tail[stop - 2 : stop], "little")
            if best_end < stop + length <= len(tail):
                best_end, stop_at = stop + length, stop
                if best_end == len(tail):
                    break
        index = tail.rfind(b"PK\x05\x06", 0, index)
    stop_at = stop_at or fallback_stop
    if not stop_at:
        raise zipfile.BadZipFile("End of central directory not found")
    return _CommentlessZip(fd, pos, tail[:stop_at])


def process_zip(file: File) -> Iterator[File]:
    """Yield a virtual `File` for each regular member in a ZIP archive.

    Reads only the ZIP footer and central directory using byte ranges, without
    downloading the whole archive (pair with `.settings(prefetch=0)` in a
    `gen()` step so input archives are not prefetched). Skips directories,
    symlinks, unsafe paths, encrypted/patched entries, and unsupported
    compression methods.
    """
    with _open_archive(file) as fd, zipfile.ZipFile(_directory_stream(fd)) as archive:
        entries = archive.infolist()
        end = archive.start_dir  # type: ignore[attr-defined]
    ends = {}
    seen_offsets: set[int] = set()
    for info in sorted(entries, key=lambda entry: entry.header_offset, reverse=True):
        if info.header_offset in seen_offsets:
            raise zipfile.BadZipFile("Duplicate ZIP local header offset")
        seen_offsets.add(info.header_offset)
        if 0 <= info.header_offset < end:
            ends[info] = end
            end = info.header_offset
    parent_dump = file.model_dump_custom()
    for field, default in File._ADDED_COLUMNS.items():
        if not type(file)._inherits_added_field(field):
            parent_dump[field] = default
    for info in entries:
        path = PureWindowsPath(info.filename)
        normalized = info.filename.replace("\\", "/")
        if (
            info.is_dir()
            or stat.S_ISLNK(info.external_attr >> 16)
            or path.anchor
            or "\x00" in info.orig_filename
            or any(part in ("", ".", "..") for part in normalized.split("/"))
            or info.compress_type not in _METHODS
            or info.flag_bits & 0x61
            or info not in ends
        ):
            continue
        member = File(
            source=file.source,
            path=f"{file.path}/{normalized}",
            version=file.version,
            is_latest=file.is_latest,
            last_modified=file.last_modified,
            size=info.file_size,
            etag=f"{file.etag}-{info.header_offset}-{info.CRC:08x}",
            location=[
                {
                    "vtype": ZipVFile.get_vtype(),
                    "parent": dict(parent_dump),
                    "header_offset": info.header_offset,
                    "end_offset": ends[info],
                    "compress_size": info.compress_size,
                    "size": info.file_size,
                    "method": info.compress_type,
                    "flags": info.flag_bits,
                    "crc": info.CRC,
                    "name": info.orig_filename,
                }
            ],
        )
        member._set_stream(
            file._catalog,
            caching_enabled=file._caching_enabled,
            download_cb=file._download_cb,
        )
        yield member


@contextmanager
def open_zip_member(parent: File, loc: dict, block_size: int | None = None):
    """Read one indexed entry without reopening the central directory."""
    method = loc["method"]
    if method not in _METHODS:
        raise NotImplementedError(f"Unsupported ZIP compression method {method}")
    if loc["flags"] & 0x61:
        raise NotImplementedError("Encrypted or patched ZIP entries are unsupported")
    length = loc["end_offset"] - loc["header_offset"]
    if (
        loc["header_offset"] < 0
        or length < _LOCAL_HEADER.size
        or loc["compress_size"] < 0
        or loc["size"] < 0
        or (method == zipfile.ZIP_STORED and loc["compress_size"] != loc["size"])
    ):
        raise zipfile.BadZipFile("Invalid ZIP member bounds")
    if block_size is None:
        buffer_size = PARTIAL_READ_BLOCK_SIZE
    else:
        header_overhead = _LOCAL_HEADER.size + len(loc["name"].encode("utf-8")) + 256
        buffer_size = (
            max(zipfile.ZipExtFile.MIN_READ_SIZE, block_size) + header_overhead
        )
    with _open_archive(parent) as archive:
        if loc["end_offset"] > archive.tell():
            raise zipfile.BadZipFile("Invalid ZIP member bounds")
        with io.BufferedReader(
            FileSlice(archive, loc["header_offset"], length, loc["name"]),
            buffer_size=min(length, buffer_size),
        ) as fd:
            header = fd.read(_LOCAL_HEADER.size)
            fields = _LOCAL_HEADER.unpack(header)
            signature, flags, compression = fields[0], fields[2], fields[3]
            name_len, extra_len = fields[-2:]
            start = fd.tell() + name_len + extra_len
            try:
                raw_name = fd.read(name_len).decode(
                    "utf-8" if flags & 0x800 else "cp437"
                )
            except UnicodeDecodeError as exc:
                raise zipfile.BadZipFile(
                    "Local header disagrees with central directory"
                ) from exc
            if (
                signature != b"PK\x03\x04"
                or (flags ^ loc["flags"]) & 0x61
                or compression != method
                or start + loc["compress_size"] > length
                or raw_name != loc["name"]
            ):
                raise zipfile.BadZipFile(
                    "Local header disagrees with central directory"
                )

            with FileSlice(fd, start, loc["compress_size"], loc["name"]) as payload:
                if method in _ZSTD_METHODS:
                    with _open_zstd(payload, loc) as stream:
                        yield stream
                else:
                    info = zipfile.ZipInfo(loc["name"])
                    info.compress_type = method
                    info.compress_size = loc["compress_size"]
                    info.file_size = loc["size"]
                    info.CRC = loc["crc"]
                    with zipfile.ZipExtFile(payload, "r", info) as member:
                        yield member


class _CheckedZstd(io.RawIOBase):
    def __init__(self, reader, loc):
        self.reader = reader
        self.remaining = loc["size"]
        self.expected_crc = loc["crc"]
        self.crc = 0

    def readable(self):
        return True

    def readinto(self, buffer):
        count = self.reader.readinto(buffer)
        self.remaining -= count
        self.crc = zlib.crc32(memoryview(buffer)[:count], self.crc)
        if self.remaining < 0 or (not count and self.remaining):
            raise zipfile.BadZipFile("Invalid zstd member size")
        if not self.remaining and self.crc != self.expected_crc:
            raise zipfile.BadZipFile("Invalid zstd member CRC")
        return count


@contextmanager
def _open_zstd(payload: FileSlice, loc: dict):
    try:
        import zstandard
    except ImportError as exc:
        raise ImportError("ZIP method 93 requires the zstandard package") from exc

    with (
        zstandard.ZstdDecompressor().stream_reader(
            cast("BinaryIO", payload), read_across_frames=True
        ) as reader,
        io.BufferedReader(_CheckedZstd(reader, loc)) as result,
    ):
        yield result
