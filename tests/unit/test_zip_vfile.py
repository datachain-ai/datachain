import asyncio
import base64
import hashlib
import importlib
import io
import os
import random
import stat
import sys
import tarfile
import zipfile
import zlib
from collections.abc import Iterator
from unittest.mock import Mock

import pytest
from gcsfs.core import GCSFile

import datachain as dc
from datachain.client.gcs import GCSClient
from datachain.lib.file import (
    File,
    FileError,
    VFile,
    VFileError,
    VFileRegistry,
    ZipVFile,
)
from datachain.lib.tar import build_tar_member
from datachain.lib.udf import Generator, _prefetch_inputs, _row_prefetch_targets
from datachain.lib.zip import _directory_stream, process_zip


@pytest.fixture
def range_archive(catalog, monkeypatch):
    """Count bytes at gcsfs's range transport, below its buffering layer."""

    def setup(raw, *, version="123"):
        client = GCSClient(
            "bucket", {"token": "anon", "version_aware": bool(version)}, catalog.cache
        )
        etag = str(zlib.crc32(raw))
        md5_hex = hashlib.md5(raw, usedforsecurity=False).hexdigest()
        info = {
            "size": len(raw),
            "etag": etag,
            "md5Hash": base64.b64encode(bytes.fromhex(md5_hex)).decode(),
            "updated": "2024-01-02T00:00:00Z",
        }
        monkeypatch.setattr(client.fs, "info", lambda *a, **kw: dict(info))
        original = type(catalog).get_client

        def get_client(self, source, *args, **kwargs):
            if source == "gs://bucket":
                return client
            return original(self, source, *args, **kwargs)

        monkeypatch.setattr(type(catalog), "get_client", get_client)
        requests = []

        def fetch(file, start, end):
            assert file.generation == (version or None)
            data = raw[start:end]
            requests.append((start, start + len(data)))
            return data

        monkeypatch.setattr(GCSFile, "_fetch_range", fetch)
        monkeypatch.setattr(client, "_download", Mock(side_effect=AssertionError))
        parent = File(
            source="gs://bucket",
            path="logs.eval",
            version=version,
            size=len(raw),
            etag=etag,
        )
        parent._set_stream(catalog, caching_enabled=True)
        return parent, requests

    return setup


def _checksum(file: File) -> int:
    return zlib.crc32(file.read_bytes())


def _yield_checksum(file: File) -> Iterator[int]:
    yield _checksum(file)


@pytest.mark.parametrize("operation", ["open", "map", "gen"])
@pytest.mark.parametrize("zip64", [False, True])
def test_remote_ranges(
    range_archive, test_session, monkeypatch, operation, zip64, record_property
):
    if zip64:
        monkeypatch.setattr(zipfile, "ZIP64_LIMIT", 1024)
    rng = random.Random(42)  # noqa: S311
    samples = [rng.randbytes(65536), rng.randbytes(98304)]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.comment = b"an archive comment" * 10 if zip64 else b""
        archive.writestr("samples/", b"")
        archive.writestr("samples/a", samples[0], zipfile.ZIP_STORED)
        archive.writestr("padding", rng.randbytes(4 * 1024**2))
        archive.writestr("samples/b", samples[1], zipfile.ZIP_DEFLATED)
    raw = buf.getvalue()
    with zipfile.ZipFile(buf) as archive:
        start_dir = archive.start_dir  # type: ignore[attr-defined]
        a, padding, b = archive.infolist()[1:]
    if zip64:
        assert b"PK\x06\x06" in raw[start_dir:]

    parent, requests = range_archive(raw)
    first, _, second = process_zip(parent)
    assert [first.path, second.path] == ["logs.eval/samples/a", "logs.eval/samples/b"]
    assert all(start >= min(start_dir, len(raw) - 65557) for start, _ in requests)
    listed = sum(end - start for start, end in requests)
    record_property("archive_bytes", len(raw))
    record_property("listing_bytes", listed)
    assert 0 < listed <= len(raw) * 0.05
    assert len(requests) <= 2
    requests.clear()
    members = [first, second]
    if operation == "open":
        assert asyncio.run(first._prefetch()) is False
        assert asyncio.run(Generator()._prefetch_file(first)) is False
        checksums = []
        for member in members:
            with ZipVFile.open(member, member.location) as stream:
                checksums.append(zlib.crc32(stream.read()))
    else:
        chain = dc.read_values(file=members, session=test_session)
        if operation == "map":
            result = chain.map(checksum=_checksum)
        else:
            result = chain.gen(checksum=_yield_checksum)
        checksums = list(result.to_values("checksum"))

    assert sorted(checksums) == sorted(map(zlib.crc32, samples))
    assert all(
        a.header_offset <= start <= end <= padding.header_offset
        or b.header_offset <= start <= end <= start_dir
        for start, end in requests
    )
    assert len(requests) == 2
    compressed = a.compress_size + b.compress_size
    fetched = sum(end - start for start, end in requests)
    record_property("member_bytes", fetched)
    record_property("compressed_bytes", compressed)
    assert compressed <= fetched <= 2 * compressed
    assert parent.get_local_path() is None


def test_zstandard(range_archive, monkeypatch):
    zstd = pytest.importorskip("zstandard")
    data = random.Random(7).randbytes(4 * 1024**2)  # noqa: S311
    info = zipfile.ZipInfo("events")
    info.compress_type = 93
    info.extract_version = 63
    buf = io.BytesIO()
    with monkeypatch.context() as patch:
        patch.setattr(zipfile, "_check_compression", lambda method: None)
        patch.setattr(
            zipfile, "_get_compressor", lambda *a: zstd.ZstdCompressor().compressobj()
        )
        with zipfile.ZipFile(buf, "w") as archive:
            archive.writestr(info, data)

    parent, requests = range_archive(buf.getvalue())
    (member,) = process_zip(parent)
    requests.clear()
    with member.open() as stream:
        assert not stream.seekable()
        assert stream.read(16) == data[:16]
        assert sum(end - start for start, end in requests) < len(data) // 2
        assert stream.read() == data[16:]
    member.location[0]["crc"] ^= 1
    with pytest.raises(zipfile.BadZipFile, match="CRC"):
        member.read_bytes()
    monkeypatch.setitem(sys.modules, "zstandard", None)
    with pytest.raises(ImportError, match="method 93 requires"):
        member.read_bytes()


def test_tar_members_share_one_prefetched_download(test_session, monkeypatch):
    from datachain.client.s3 import ClientS3

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as archive:
        for index in range(100):
            info = tarfile.TarInfo(str(index))
            info.size = 1
            archive.addfile(info, io.BytesIO(bytes([index])))
    raw = buf.getvalue()
    parent = File(source="s3://bucket", path="archive.tar", size=len(raw))
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        members = [build_tar_member(parent, info) for info in archive]
    downloads = []

    async def download(client, file, *, callback):
        downloads.append(file.path)
        await asyncio.sleep(0)
        client.cache.store_data(file, raw)

    monkeypatch.setattr(ClientS3, "_put_in_cache", download)
    checksums = (
        dc.read_values(file=members, session=test_session)
        .settings(cache=False)
        .map(checksum=_checksum)
        .to_values("checksum")
    )
    assert sorted(checksums) == sorted(zlib.crc32(bytes([i])) for i in range(100))
    assert downloads == [parent.path]


def test_http_member_range(catalog, monkeypatch):
    from fsspec.implementations.http import HTTPFile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("sample", b"sample" * 2048)
        archive.writestr("padding", bytes(4 * 1024**2))
    raw = buf.getvalue()
    parent = File(source="https://example.test", path="a.zip")
    parent._set_stream(catalog)
    client = catalog.get_client(parent.source)
    monkeypatch.setattr(catalog, "get_client", lambda *a, **kw: client)
    monkeypatch.setattr(client.fs, "info", lambda *a, **kw: {"size": len(raw)})
    requests = []

    def fetch(file, start, end):
        requests.append((start, end))
        return raw[start:end]

    monkeypatch.setattr(HTTPFile, "_fetch_range", fetch)
    first, _ = process_zip(parent)
    assert sum(end - start for start, end in requests) <= len(raw) * 0.05
    requests.clear()
    assert first.read_bytes() == b"sample" * 2048
    assert sum(end - start for start, end in requests) <= 2 * first.size


@pytest.mark.parametrize("comment_length", [0, 1, 21, 22, 45, 46, 47, 65535])
def test_empty_zip_with_comment(tmp_path, catalog, comment_length):
    path = tmp_path / "empty.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.comment = b"x" * comment_length
    parent = File(source=tmp_path.as_uri(), path=path.name)
    parent._set_stream(catalog)
    assert list(process_zip(parent)) == []


def test_bad_crc(range_archive):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("bad", b"member content")
    raw = buf.getvalue().replace(b"member content", b"broken content")
    parent, _ = range_archive(raw)
    (corrupt,) = process_zip(parent)
    with pytest.raises(zipfile.BadZipFile, match="CRC"):
        corrupt.read_bytes()


def test_existing_parent_cache_used_and_preserved(range_archive, catalog):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("sample", b"indexed bytes")
    parent, requests = range_archive(buf.getvalue())
    catalog.cache.store_data(parent, buf.getvalue())
    (member,) = process_zip(parent)
    assert member.read_bytes() == b"indexed bytes"
    assert _row_prefetch_targets([member], None) == ([], [])
    assert list(_prefetch_inputs([[member]], prefetch=1, remove_prefetched=True)) == [
        [member]
    ]
    assert parent.get_local_path() is not None
    assert not requests


@pytest.mark.parametrize("valid", [False, True])
def test_eocd_search_bounded_reads(valid):
    buf = io.BytesIO()
    if valid:
        with zipfile.ZipFile(buf, "w") as archive:
            archive.comment = b"x" * 65000
    else:
        buf.write(bytes(100000))
    fd = Mock(wraps=buf)
    if valid:
        _directory_stream(fd)
    else:
        with pytest.raises(zipfile.BadZipFile):
            _directory_stream(fd)
    assert 1 <= fd.read.call_count <= 2


@pytest.mark.parametrize("method", [zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA])
def test_member_codecs_flags_and_trailing_bytes(range_archive, method):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("member", b"payload", method)
        archive.comment = b"comment"
    raw = bytearray(buf.getvalue())
    raw[6] ^= 8
    parent, requests = range_archive(bytes(raw) + bytes(10))
    (member,) = process_zip(parent)
    requests.clear()
    assert member.read_bytes() == b"payload"
    assert len(requests) == 1


def test_listing_skips_links_and_unsafe_names(range_archive):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        link = zipfile.ZipInfo("link")
        link.external_attr = stat.S_IFLNK << 16
        archive.writestr(link, b"target")
        for name in (
            "../evil",
            "sub/../evil",
            "/absolute",
            r"a\..\evil",
            "./dot",
            "a/./b",
            "a//b",
            "sub/ok",
        ):
            archive.writestr(name, b"data")
    parent, _ = range_archive(buf.getvalue())
    (member,) = process_zip(parent)
    assert member.path == "logs.eval/sub/ok"


@pytest.mark.parametrize(
    "field", ["etag_unpinned", "etag_pinned", "version", "size", "deleted", "unchanged"]
)
def test_resolve_checks_indexed_parent(range_archive, catalog, monkeypatch, field):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("member", b"data")
    parent, _ = range_archive(buf.getvalue())
    (member,) = process_zip(parent)
    client = catalog.get_client(parent.source)
    if field == "etag_unpinned":
        monkeypatch.setattr(client, "_is_pinned", lambda _f: False)
    lookup = Mock(return_value=parent.model_copy())
    if field == "deleted":
        lookup.side_effect = FileNotFoundError
    elif field in ("etag_unpinned", "etag_pinned"):
        lookup.return_value.etag = "changed"
    elif field != "unchanged":
        setattr(lookup.return_value, field, 0 if field == "size" else "changed")
    monkeypatch.setattr(client, "get_file_info", lookup)
    resolved = member.resolve()
    lookup.assert_called_once_with(parent.path, parent.version)
    assert resolved is not member
    if field in ("unchanged", "etag_pinned"):
        assert resolved == member
        assert resolved.read_bytes() == b"data"
    else:
        assert resolved.size == 0
        assert resolved.path == member.path
        assert not resolved.location


@pytest.mark.parametrize("method", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_buffered_member_requests(range_archive, method):
    data = random.Random(4).randbytes(4 * 1024**2)  # noqa: S311
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("large", data, method)
    parent, requests = range_archive(buf.getvalue())
    (member,) = process_zip(parent)
    requests.clear()
    with member.open(block_size=512 * 1024) as stream:
        assert b"".join(iter(lambda: stream.read(65536), b"")) == data
    assert 8 <= len(requests) <= 9


def test_offsets_from_physical_order(range_archive, monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("first", b"a")
        archive.writestr("second", b"b")

    def reverse_list(archive):
        entries = archive.filelist[::-1]
        for entry in entries:
            if hasattr(entry, "_end_offset"):
                del entry._end_offset
        return entries

    monkeypatch.setattr(zipfile.ZipFile, "infolist", reverse_list)
    parent, requests = range_archive(buf.getvalue())
    second, first = process_zip(parent)
    requests.clear()
    assert [second.read_bytes(), first.read_bytes()] == [b"b", b"a"]
    assert requests[1][1] == requests[0][0]


def test_zip_requires_seekable_source_and_http_stream_fallback(
    tmp_path, catalog, monkeypatch
):
    # Non-HTTP unseekable stream raises VFileError("seekable archive") and closes.
    archive_path = tmp_path / "unseek.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("a.txt", b"alpha")
    parent = File(source=tmp_path.as_uri(), path="unseek.zip")
    parent._set_stream(catalog)
    client = catalog.get_client(parent.source)

    class _Unseekable(io.BytesIO):
        closed_called = False

        def seek(self, pos: int, whence: int = io.SEEK_SET) -> int:
            raise ValueError("Cannot seek stream")

        def close(self) -> None:
            self.closed_called = True
            super().close()

    orig_get_client = catalog.get_client
    stream = _Unseekable()
    monkeypatch.setattr(catalog, "get_client", lambda *a: client)
    monkeypatch.setattr(client, "open_object", lambda *a, **kw: stream)
    with pytest.raises(VFileError, match="seekable archive"):
        list(process_zip(parent))
    assert stream.closed_called

    # HTTP server advertising Accept-Ranges: none (HTTPStreamFile) falls back cleanly,
    # and process_zip closes the HTTP stream before yielding the first member.
    http_parent = File(
        source="https://example.test",
        path="archive.zip",
        size=archive_path.stat().st_size,
    )
    http_parent._set_stream(catalog)
    http_client = orig_get_client(http_parent.source)
    monkeypatch.setattr(catalog, "get_client", lambda *a: http_client)
    http_stream = _Unseekable()
    cached = False

    def _cache_now(_self):
        nonlocal cached
        cached = True

    monkeypatch.setattr(http_client.fs, "open", lambda *a, **kw: http_stream)
    monkeypatch.setattr(File, "ensure_cached", _cache_now)
    monkeypatch.setattr(
        http_client.cache, "get_path", lambda _f: str(archive_path) if cached else None
    )
    gen = process_zip(http_parent)
    member = next(gen)
    assert http_stream.closed_called
    gen.close()
    assert member.read_bytes() == b"alpha"


def test_http_block_size_forwards_only_zero(catalog, monkeypatch):
    file = File(source="https://example.test", path="archive")
    client = catalog.get_client(file.source)
    open_remote = Mock(return_value=io.BytesIO())
    monkeypatch.setattr(client.fs, "open", open_remote)
    with client.open_object(file, block_size=0):
        pass
    assert open_remote.call_args.kwargs == {"cache_type": "none"}
    with client.open_object(file, block_size=512 * 1024):
        pass
    assert open_remote.call_args.kwargs == {"block_size": None}


def test_resolve_after_parent_deleted(tmp_path, catalog):
    path = tmp_path / "archive.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("member", b"contents")
    parent = catalog.get_client(tmp_path.as_uri()).get_file_info(path.name)
    parent._set_stream(catalog)
    (member,) = process_zip(parent)
    assert member.resolve().size == len(b"contents")
    path.unlink()
    assert member.resolve().size == 0


def test_eocd_signature_inside_comment(range_archive):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("member", b"value")
        archive.comment = b"PK\x05\x06" + bytes(32)
    parent, _ = range_archive(buf.getvalue() + b"trailer")
    (member,) = process_zip(parent)
    assert member.read_bytes() == b"value"


def test_directory_larger_than_tail_window(range_archive):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for i in range(1500):
            archive.writestr(f"sample/{i}", str(i))
    parent, requests = range_archive(buf.getvalue())
    members = list(process_zip(parent))
    assert len(requests) == 2
    assert len(members) == 1500
    assert members[-1].read_bytes() == b"1499"


def test_resolve_uses_supports_partial_read_for_external_vfile(
    tmp_path, catalog, monkeypatch
):
    from fsspec.callbacks import Callback

    class _ExternalSliceVFile(VFile):
        supports_partial_read = True

        @classmethod
        def get_vtype(cls) -> str:
            return "test_slice_ext"

        @classmethod
        def open(cls, file, location, block_size=None):
            parent = cls.parent(file, location)
            loc = location[0]
            with parent.open(mode="rb") as stream:
                stream.seek(loc["offset"])
                return io.BytesIO(stream.read(loc["size"]))

    monkeypatch.setitem(
        VFileRegistry._vtype_readers,
        _ExternalSliceVFile.get_vtype(),
        _ExternalSliceVFile,
    )

    p = tmp_path / "data.bin"
    p.write_bytes(b"hello slice world")
    parent = catalog.get_client(tmp_path.as_uri()).get_file_info(p.name)
    cb = Callback()
    vfile = File(
        source=parent.source,
        path=f"{parent.path}#slice=6:11",
        size=5,
        location=[
            {
                "vtype": _ExternalSliceVFile.get_vtype(),
                "parent": parent.model_dump_custom(),
                "offset": 6,
                "size": 5,
            }
        ],
    )
    vfile._set_stream(catalog, caching_enabled=True, download_cb=cb)

    resolved = vfile.resolve()
    assert resolved == vfile
    assert resolved._caching_enabled is True
    assert resolved._download_cb is cb
    assert resolved.read_bytes() == b"slice"

    p.unlink()
    missing = vfile.resolve()
    assert missing.size == 0
    assert missing.location is None
    assert missing._caching_enabled is True
    assert missing._download_cb is cb


def test_http_without_ranges_falls_back_in_process_and_open_member(
    http_server_without_ranges, tmp_path, test_session, catalog
):
    # Large archive (> 65 KiB): process_zip hits non-range ValueError in EOCD/CD read.
    big_buf = io.BytesIO()
    with zipfile.ZipFile(big_buf, "w") as archive:
        archive.writestr("a.txt", b"alpha")
        archive.writestr("pad.bin", bytes(80 * 1024))
        archive.writestr("b.txt", b"beta", zipfile.ZIP_DEFLATED)
    (tmp_path / "big.zip").write_bytes(big_buf.getvalue())

    big_parent = File(source=http_server_without_ranges, path="big.zip")
    big_parent._set_stream(catalog)
    a, _, b = process_zip(big_parent)
    assert big_parent.get_local_path() is not None
    assert a.read_bytes() == b"alpha"
    assert b.read_bytes() == b"beta"

    # Small archive (< 65 KiB): process_zip reads from offset 0, so open_zip_member
    # hits non-range ValueError on the second member when cache is cold.
    small_buf = io.BytesIO()
    with zipfile.ZipFile(small_buf, "w") as archive:
        archive.writestr("first.txt", b"one")
        archive.writestr("second.txt", b"two", zipfile.ZIP_DEFLATED)
    (tmp_path / "small.zip").write_bytes(small_buf.getvalue())

    small_parent = File(source=http_server_without_ranges, path="small.zip")
    small_parent._set_stream(catalog)
    first, second = process_zip(small_parent)
    assert small_parent.get_local_path() is None
    assert second.read_bytes() == b"two"
    assert small_parent.get_local_path() is not None
    assert first.read_bytes() == b"one"

    catalog.cache.remove(small_parent)
    assert small_parent.get_local_path() is None
    contents = (
        dc.read_values(file=[first, second], session=test_session)
        .settings(cache=False, prefetch=0)
        .map(data=lambda file: file.read_bytes(), output=bytes)
        .to_values("data")
    )
    assert contents == [b"one", b"two"]
    assert small_parent.get_local_path() is None


def test_http_range_value_error_wraps_in_vfile_error_when_unreadable(
    catalog, monkeypatch
):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("first", b"one")
        archive.writestr("second", b"two")
    raw = buf.getvalue()

    parent = File(source="https://example.test", path="archive.zip", size=len(raw))
    parent._set_stream(catalog)
    client = catalog.get_client(parent.source)
    monkeypatch.setattr(catalog, "get_client", lambda *a: client)

    class _NoRangeStream(io.BytesIO):
        def read(self, size: int | None = -1) -> bytes:
            raise ValueError("The HTTP server doesn't appear to support range requests")

    monkeypatch.setattr(client.fs, "open", lambda *a, **kw: io.BytesIO(raw))
    _, member = process_zip(parent)

    monkeypatch.setattr(client.fs, "open", lambda *a, **kw: _NoRangeStream(raw))
    monkeypatch.setattr(
        client,
        "download",
        Mock(side_effect=OSError("network unreachable")),
    )

    with pytest.raises(VFileError, match="without range support"):
        list(process_zip(parent))

    with pytest.raises(VFileError, match="without range support"):
        member.read_bytes()


def test_deleted_zip_and_member_behavior(range_archive, catalog, monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("member", b"data")
    parent, _ = range_archive(buf.getvalue())
    (member,) = process_zip(parent)

    deleted_parent = parent.model_copy(update={"is_deleted": True})
    deleted_parent._set_stream(catalog)
    with pytest.raises(FileError, match="object was deleted"):
        list(process_zip(deleted_parent))

    deleted_member = member.model_copy(update={"is_deleted": True})
    deleted_member._set_stream(catalog)
    assert _row_prefetch_targets([deleted_member], None) == ([], [])
    assert asyncio.run(deleted_member._prefetch()) is False
    assert asyncio.run(Generator()._prefetch_file(deleted_member)) is False
    for action in (
        deleted_member.read_bytes,
        deleted_member.resolve,
    ):
        with pytest.raises(FileError, match="object was deleted"):
            action()

    # If a ZipVFile carries a deleted parent snapshot, open/resolve also reject it.
    stale_member = member.model_copy(
        update={
            "location": [
                {**member.location[0], "parent": deleted_parent.model_dump_custom()}
            ]
        }
    )
    stale_member._set_stream(catalog)
    with pytest.raises(FileError, match="object was deleted"):
        stale_member.read_bytes()
    with pytest.raises(FileError, match="object was deleted"):
        stale_member.resolve()

    # If get_file_info reports a deleted parent marker, resolve returns size=0.
    deleted_info = parent.model_copy(update={"is_deleted": True})
    monkeypatch.setattr(
        catalog.get_client(parent.source),
        "get_file_info",
        Mock(return_value=deleted_info),
    )
    resolved = member.resolve()
    assert resolved.size == 0
    assert resolved.location is None


@pytest.mark.parametrize("md5_match", [True, False])
def test_resolve_checks_parent_md5(range_archive, catalog, monkeypatch, md5_match):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("member", b"data")
    raw = buf.getvalue()
    parent, _ = range_archive(raw, version="")
    parent.md5 = hashlib.md5(raw, usedforsecurity=False).hexdigest()
    (member,) = process_zip(parent)
    assert member.md5 == ""
    assert member.location[0]["parent"]["md5"] == parent.md5

    current = parent.model_copy(update={"version": "999", "etag": "acl-updated-etag"})
    if not md5_match:
        current.md5 = "098f6bcd4621d373cade4e832627b4f6"
    monkeypatch.setattr(
        catalog.get_client(parent.source), "get_file_info", Mock(return_value=current)
    )
    resolved = member.resolve()
    if md5_match:
        assert resolved == member
        assert resolved.read_bytes() == b"data"
    else:
        assert resolved.size == 0
        assert resolved.location is None


def test_process_zip_with_custom_added_fields_subclass(tmp_path, catalog):
    class CustomAddedFieldsFile(File):
        md5: int = 17  # type: ignore[assignment]
        is_deleted: str = "no"  # type: ignore[assignment]

    archive_path = tmp_path / "archive.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("member.txt", b"payload")
    info = catalog.get_client(tmp_path.as_uri()).get_file_info(archive_path.name)
    parent = CustomAddedFieldsFile(**info.model_dump(exclude={"md5", "is_deleted"}))
    parent._set_stream(catalog)

    (member,) = process_zip(parent)
    assert member.location[0]["parent"]["md5"] == ""
    assert member.location[0]["parent"]["is_deleted"] is False
    assert member.read_bytes() == b"payload"


def test_process_zip_skips_encrypted_nul_normalizes_backslash_and_rejects_dup_offsets(
    range_archive,
):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr(r"dir\win.txt", b"win")
        archive.writestr("secret.txt", b"ciphertext")
        archive.writestr("safe.txtXhidden", b"nul")
    raw = bytearray(buf.getvalue())
    # Mark second central directory entry ("secret.txt") as encrypted (flag bit 0),
    # and embed a literal NUL byte inside the third entry's filename.
    cd1 = raw.index(b"PK\x01\x02")
    cd2 = raw.index(b"PK\x01\x02", cd1 + 4)
    raw[cd2 + 8] |= 0x01
    raw = bytearray(bytes(raw).replace(b"safe.txtXhidden", b"safe.txt\x00hidden"))
    parent, _ = range_archive(bytes(raw))
    parent.is_latest = False
    (member,) = process_zip(parent)
    assert member.path == "logs.eval/dir/win.txt"
    assert member.is_latest is False
    assert member.read_bytes() == b"win"

    # Small prefix read_bytes(N) fetches local header + payload in one Range-GET,
    # and process_zip closes the archive stream before yielding the first member.
    big_buf = io.BytesIO()
    with zipfile.ZipFile(big_buf, "w") as archive:
        archive.writestr("prefix.bin", b"0123456789abcdef" + b"x" * 10_000)
    big_parent, big_reqs = range_archive(big_buf.getvalue())
    gen = process_zip(big_parent)
    first = next(gen)
    big_reqs.clear()
    assert first.read_bytes(16) == b"0123456789abcdef"
    assert len(big_reqs) == 1
    gen.close()

    # Truncated EOCD comment is accepted like CPython zipfile.
    trunc_buf = io.BytesIO()
    with zipfile.ZipFile(trunc_buf, "w") as archive:
        archive.writestr("ok.txt", b"ok")
        archive.comment = b"0123456789"
    trunc_parent, _ = range_archive(trunc_buf.getvalue()[:-4])
    (trunc_member,) = process_zip(trunc_parent)
    assert trunc_member.read_bytes() == b"ok"

    # Duplicate header_offset in central directory must be rejected.
    dup = bytearray(buf.getvalue())
    d1 = dup.index(b"PK\x01\x02")
    d2 = dup.index(b"PK\x01\x02", d1 + 4)
    dup[d2 + 42 : d2 + 46] = dup[d1 + 42 : d1 + 46]
    dup_parent, _ = range_archive(bytes(dup))
    with pytest.raises(zipfile.BadZipFile, match="Duplicate ZIP local header offset"):
        list(process_zip(dup_parent))


def test_open_archive_and_member_validation_errors(tmp_path, catalog, monkeypatch):
    from datachain.lib.zip import _CheckedZstd, open_zip_member

    # Missing catalog and nested ZIP are rejected.
    uninit = File(source=tmp_path.as_uri(), path="a.zip")
    with pytest.raises(RuntimeError, match="catalog is not set"):
        list(process_zip(uninit))

    archive_path = tmp_path / "a.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("hello.txt", b"hello")
    info = catalog.get_client(tmp_path.as_uri()).get_file_info(archive_path.name)
    parent = File(**info.model_dump())
    parent._set_stream(catalog)
    (member,) = process_zip(parent)

    with pytest.raises(VFileError, match="Nested ZIP"):
        list(process_zip(member))

    # Corrupt bounds, out-of-range end_offset, local header mismatch, invalid UTF-8.
    loc = dict(member.location[0])
    with pytest.raises(zipfile.BadZipFile, match="Invalid ZIP member bounds"):
        with open_zip_member(parent, {**loc, "header_offset": -1}):
            pass
    with pytest.raises(zipfile.BadZipFile, match="Invalid ZIP member bounds"):
        with open_zip_member(parent, {**loc, "compress_size": loc["size"] + 1}):
            pass
    with pytest.raises(zipfile.BadZipFile, match="Invalid ZIP member bounds"):
        with open_zip_member(
            parent, {**loc, "end_offset": len(archive_path.read_bytes()) + 50}
        ):
            pass
    with pytest.raises(zipfile.BadZipFile, match="disagrees with central directory"):
        with open_zip_member(parent, {**loc, "name": "wrong.txt"}):
            pass

    # Local header with UTF-8 flag (0x800) and invalid UTF-8 bytes in filename.
    raw = bytearray(archive_path.read_bytes())
    raw[7] |= 0x08  # set UTF-8 flag bit 11 in local header
    raw[30:32] = b"\xff\xfe"
    bad_utf8_path = tmp_path / "bad_utf8.zip"
    bad_utf8_path.write_bytes(raw)
    bad_info = catalog.get_client(tmp_path.as_uri()).get_file_info(bad_utf8_path.name)
    bad_parent = File(**bad_info.model_dump())
    bad_parent._set_stream(catalog)
    with pytest.raises(zipfile.BadZipFile, match="disagrees with central directory"):
        with open_zip_member(bad_parent, {**loc, "flags": loc["flags"] | 0x800}):
            pass

    # _CheckedZstd rejects mismatched decompressed length.
    class _FakeReader:
        def __init__(self, payload: bytes) -> None:
            self._buf = io.BytesIO(payload)

        def readinto(self, b):
            return self._buf.readinto(b)

    checked = _CheckedZstd(_FakeReader(b"short"), {"size": 10, "crc": 0})
    buf = bytearray(16)
    assert checked.readinto(buf) == 5
    with pytest.raises(zipfile.BadZipFile, match="Invalid zstd member size"):
        checked.readinto(buf)


def test_range_fallback_stream_seek_read1_and_errors(tmp_path, catalog, monkeypatch):
    from datachain.lib.zip import _RangeFallbackStream

    archive_path = tmp_path / "fb.zip"
    archive_path.write_bytes(b"0123456789")
    info = catalog.get_client(tmp_path.as_uri()).get_file_info(archive_path.name)
    parent = File(**info.model_dump())
    parent._set_stream(catalog)
    client = catalog.get_client(parent.source)

    class _FailSeekAndRead(io.BytesIO):
        def seek(self, pos: int, whence: int = io.SEEK_SET) -> int:
            raise ValueError("no range support on seek")

        def read1(self, size: int | None = -1) -> bytes:
            raise ValueError("no range support on read1")

    monkeypatch.setattr(File, "ensure_cached", lambda _self: None)
    monkeypatch.setattr(client.cache, "get_path", lambda _f: str(archive_path))

    # seek() ValueError falls back; read1() uses fallback; closed stream re-raises.
    stream = _RangeFallbackStream(parent, client, _FailSeekAndRead(b"0123456789"))
    assert stream.readable() is True
    with pytest.raises(ValueError, match="Invalid seek arguments"):
        stream.seek(-1, io.SEEK_SET)
    with pytest.raises(ValueError, match="Invalid seek arguments"):
        stream.seek(0, 99)
    assert stream.seek(4) == 4
    assert stream.read1(3) == b"456"
    stream.close()
    with pytest.raises(ValueError):
        stream.read(1)
    with pytest.raises(ValueError):
        stream.seek(0)

    # read1() ValueError triggers fallback directly.
    stream2 = _RangeFallbackStream(parent, client, _FailSeekAndRead(b"0123456789"))
    assert stream2.read1(4) == b"0123"
    stream2.close()

    # seek(SEEK_CUR) ValueError repositions fallback to _pos before relative seek.
    class _FailCurSeekAfterRead(io.BytesIO):
        def seek(self, pos: int, whence: int = io.SEEK_SET) -> int:
            if whence == io.SEEK_CUR:
                raise ValueError("no range support on SEEK_CUR")
            return super().seek(pos, whence)

    cur_stream = _RangeFallbackStream(
        parent, client, _FailCurSeekAfterRead(b"0123456789")
    )
    assert cur_stream.read(2) == b"01"
    assert cur_stream.seek(3, io.SEEK_CUR) == 5
    assert cur_stream.read(2) == b"56"
    cur_stream.close()

    # Cache returning None after ensure_cached wraps into VFileError.
    monkeypatch.setattr(client.cache, "get_path", lambda _f: None)
    stream3 = _RangeFallbackStream(parent, client, _FailSeekAndRead(b"0123456789"))
    with pytest.raises(VFileError, match="Archive was not cached"):
        stream3.read1(1)
    stream3.close()

    # VFileError from ensure_cached propagates directly without double-wrapping.
    monkeypatch.setattr(
        File,
        "ensure_cached",
        Mock(side_effect=VFileError("direct vfile error", parent.source, parent.path)),
    )
    stream4 = _RangeFallbackStream(parent, client, _FailSeekAndRead(b"0123456789"))
    with pytest.raises(VFileError, match="direct vfile error"):
        stream4.read1(1)
    stream4.close()

    # Fallback read failure after open wraps in VFileError.
    class _BrokenFallback(io.BytesIO):
        def seek(self, pos: int, whence: int = io.SEEK_SET) -> int:
            raise OSError("disk read failed")

    stream5 = _RangeFallbackStream(parent, client, _FailSeekAndRead(b"0123456789"))
    monkeypatch.setattr(stream5, "_open_fallback", lambda: _BrokenFallback(b""))
    with pytest.raises(VFileError, match="Failed to read ZIP archive after fallback"):
        stream5.read1(1)
    stream5.close()

    # ReadonlyCache fallback detects size mismatch after download.
    from datachain.cache import ReadonlyCache

    ro_client = Mock(
        cache=ReadonlyCache(str(tmp_path), str(tmp_path)),
        check_unchanged=Mock(),
    )

    async def _short_get_file(_src, dst, **_kw):
        import asyncio
        from pathlib import Path

        await asyncio.to_thread(Path(dst).write_bytes, b"123")

    ro_client.get_file = _short_get_file
    ro_stream = _RangeFallbackStream(parent, ro_client, _FailSeekAndRead(b"0123456789"))
    with pytest.raises(VFileError, match="size changed"):
        ro_stream.read1(1)
    ro_stream.close()


def test_zstd_multiframe_and_legacy_method_20(tmp_path, catalog):
    import struct
    import zlib

    zstandard = pytest.importorskip("zstandard")
    cctx = zstandard.ZstdCompressor()
    multi_frame = cctx.compress(b"hello ") + cctx.compress(b"world")
    z_buf = io.BytesIO()
    with zipfile.ZipFile(z_buf, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("mf.txt", multi_frame)
    z_raw = bytearray(z_buf.getvalue())
    crc = zlib.crc32(b"hello world") & 0xFFFFFFFF
    struct.pack_into("<H", z_raw, 8, 20)
    struct.pack_into("<III", z_raw, 14, crc, len(multi_frame), 11)
    cd = z_raw.index(b"PK\x01\x02")
    struct.pack_into("<H", z_raw, cd + 10, 20)
    struct.pack_into("<III", z_raw, cd + 16, crc, len(multi_frame), 11)
    z_path = tmp_path / "zstd20.zip"
    z_path.write_bytes(bytes(z_raw))
    z_info = catalog.get_client(tmp_path.as_uri()).get_file_info(z_path.name)
    z_parent = File(**z_info.model_dump())
    z_parent._set_stream(catalog)
    (z_member,) = process_zip(z_parent)
    assert z_member.read_bytes() == b"hello world"


def test_zip_module_all_and_backslash_path_normalization_regression(range_archive):
    import datachain.lib.zip as zip_mod
    from datachain.lib.zip import open_zip_member

    assert zip_mod.__all__ == ["process_zip"]
    assert callable(open_zip_member)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr(r"dir\sub\win.txt", b"nested-win")
        archive.writestr("dir\\", b"")
        archive.writestr(r"a\..\escape.txt", b"bad-dotdot")
        archive.writestr(r"\abs.txt", b"bad-root")
        archive.writestr(r"C:\drive.txt", b"bad-drive")

    parent, _ = range_archive(buf.getvalue())
    (member,) = process_zip(parent)
    assert member.path == "logs.eval/dir/sub/win.txt"
    assert member.read_bytes() == b"nested-win"


def test_malformed_vfile_location_in_parent_and_partial_read(test_session, tmp_path):
    base = File(source=tmp_path.as_uri(), path="archive.zip/member.txt", size=10)
    base._set_stream(test_session.catalog)

    for bad_loc, pattern in [
        ([], "non-empty list"),
        ({"vtype": "zip", "parent": {"path": "a.zip"}}, "non-empty list"),
        (["not-a-dict"], "'parent' is not specified"),
        ([{"vtype": "zip", "parent": "not-a-dict"}], "'parent' is not specified"),
        ([{"vtype": "zip", "parent": {"size": "bad-int"}}], "invalid 'parent'"),
    ]:
        with pytest.raises(VFileError, match=pattern):
            ZipVFile.parent(base, bad_loc)  # type: ignore[arg-type]

    for bad_loc in [
        {"vtype": "zip"},
        ["not-a-dict"],
        [{"vtype": 123}],
        [{}],
        [{"vtype": "unknown"}],
    ]:
        with pytest.raises(VFileError):
            VFileRegistry._get_reader(base, bad_loc)  # type: ignore[arg-type]

    malformed = [
        File(
            source=tmp_path.as_uri(),
            path="bad1.zip/member.txt",
            size=10,
            location={"vtype": "zip"},
        ),
        File(
            source=tmp_path.as_uri(),
            path="bad2.zip/member.txt",
            size=10,
            location=[{}],
        ),
        File(
            source=tmp_path.as_uri(),
            path="bad3.zip/member.txt",
            size=10,
            location=[{"vtype": "unknown"}],
        ),
        File(
            source=tmp_path.as_uri(),
            path="bad4.zip/member.txt",
            size=10,
            location=[{"vtype": 123}],
        ),
    ]
    for f in malformed:
        assert f._supports_partial_read() is False
        assert _row_prefetch_targets([f], None) == ([], [])

    names = (
        dc.read_values(file=malformed, session=test_session)
        .settings(prefetch=2)
        .map(name=lambda file: file.name, output=str)
        .order_by("file.path")
        .to_values("name")
    )
    assert names == ["member.txt"] * len(malformed)


@pytest.mark.parametrize(
    ("client_cls_path", "uri", "live_version"),
    [
        ("datachain.client.s3.ClientS3", "s3://bucket", "v42"),
        ("datachain.client.azure.AzureClient", "az://bucket", "2026-01-01T00:00:00Z"),
    ],
)
@pytest.mark.parametrize("etag_match", [True, False])
def test_resolve_unversioned_cloud_delegates_to_check_unchanged(
    catalog, monkeypatch, client_cls_path, uri, live_version, etag_match
):
    mod_name, cls_name = client_cls_path.rsplit(".", 1)
    client_cls = getattr(importlib.import_module(mod_name), cls_name)
    client = client_cls("bucket", {"anon": True}, catalog.cache)

    original = type(catalog).get_client
    monkeypatch.setattr(
        type(catalog),
        "get_client",
        lambda self, src, *a, **kw: (
            client if src == uri else original(self, src, *a, **kw)
        ),
    )

    parent = File(
        source=uri,
        path="logs.zip",
        version="",
        size=128,
        etag="abc123",
    )
    member = File(
        source=uri,
        path="logs.zip/member.txt",
        version="",
        size=4,
        etag="abc123-0-12345678",
        location=[
            {
                "vtype": ZipVFile.get_vtype(),
                "parent": parent.model_dump_custom(),
                "header_offset": 0,
                "end_offset": 64,
                "compress_size": 4,
                "size": 4,
                "method": zipfile.ZIP_STORED,
                "flags": 0,
                "crc": 0,
                "name": "member.txt",
            }
        ],
    )
    member._set_stream(catalog)

    current = parent.model_copy(
        update={
            "version": live_version,
            "etag": "abc123" if etag_match else "different-etag",
        }
    )
    monkeypatch.setattr(client, "get_file_info", Mock(return_value=current))

    resolved = member.resolve()
    if etag_match:
        assert resolved == member
    else:
        assert resolved.size == 0
        assert resolved.location is None


def test_resolve_local_changed_and_unlisted_parent(tmp_path, catalog):
    archive_path = tmp_path / "archive.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("member.txt", b"v1")

    parent = catalog.get_client(tmp_path.as_uri()).get_file_info(archive_path.name)
    parent._set_stream(catalog)
    (member,) = process_zip(parent)
    assert member.resolve() == member

    st = archive_path.stat()
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("member.txt", b"v2-changed")
    os.utime(archive_path, (st.st_atime, st.st_mtime + 2))
    changed = member.resolve()
    assert changed.size == 0
    assert changed.location is None

    unlisted_parent = File(source=tmp_path.as_uri(), path=archive_path.name)
    unlisted_parent._set_stream(catalog)
    (unlisted_member,) = process_zip(unlisted_parent)
    assert unlisted_member.resolve() == unlisted_member
    assert unlisted_member.resolve().read_bytes() == b"v2-changed"

    archive_path.unlink()
    missing = unlisted_member.resolve()
    assert missing.size == 0
    assert missing.location is None


def test_resolve_unpinned_no_etag_parent_size_change(catalog, monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("member.txt", b"payload")
    raw = buf.getvalue()

    parent = File(
        source="https://example.test",
        path="archive.zip",
        size=len(raw),
        etag="",
        version="",
    )
    parent._set_stream(catalog)
    client = catalog.get_client(parent.source)
    monkeypatch.setattr(catalog, "get_client", lambda *a, **kw: client)
    monkeypatch.setattr(client.fs, "open", lambda *a, **kw: io.BytesIO(raw))
    (member,) = process_zip(parent)

    monkeypatch.setattr(client, "get_file_info", Mock(return_value=parent.model_copy()))
    assert member.resolve() == member

    monkeypatch.setattr(
        client,
        "get_file_info",
        Mock(return_value=parent.model_copy(update={"size": len(raw) + 10})),
    )
    changed = member.resolve()
    assert changed.size == 0
    assert changed.location is None


def test_zip_vfile_parse_tabular_parquet_and_lance(tmp_path, test_session):
    import pyarrow as pa
    import pyarrow.parquet as pq

    import datachain as dc

    pq_store = tmp_path / "store.parquet"
    pq_deflate = tmp_path / "deflate.parquet"
    pq.write_table(pa.table({"a": [1, 2], "b": ["x", "y"]}), pq_store)
    pq.write_table(pa.table({"a": [3, 4], "b": ["z", "w"]}), pq_deflate)

    lance_src = tmp_path / "member.lance"
    dc.read_values(a=[10, 20], b=["p", "q"], session=test_session).to_lance(
        lance_src, table=False
    )

    archive_path = tmp_path / "tabular.zip"
    with zipfile.ZipFile(archive_path, "w") as zf:
        zf.write(pq_store, "store.parquet", compress_type=zipfile.ZIP_STORED)
        zf.write(pq_deflate, "deflate.parquet", compress_type=zipfile.ZIP_DEFLATED)
        zf.write(lance_src, "member.lance", compress_type=zipfile.ZIP_DEFLATED)

    members = (
        dc.read_storage(archive_path.as_uri(), session=test_session)
        .settings(prefetch=0)
        .gen(file=process_zip)
    )
    pq_members = members.filter(dc.C("file.path").glob("*.parquet"))
    parsed = pq_members.parse_tabular(format="parquet", source=False)
    assert sorted(parsed.to_list("a", "b")) == [
        (1, "x"),
        (2, "y"),
        (3, "z"),
        (4, "w"),
    ]
    assert sorted(
        pq_members.parse_tabular(
            format="parquet", columns=["a"], source=False
        ).to_values("a")
    ) == [1, 2, 3, 4]

    lance_members = members.filter(dc.C("file.path").glob("*.lance"))
    parsed_lance = lance_members.parse_tabular(format="lance", source=False)
    assert sorted(parsed_lance.to_list("a", "b")) == [(10, "p"), (20, "q")]


def test_zip_vfile_deflate_parquet_spools_without_seeking_zipextfile(
    tmp_path, test_session, monkeypatch
):
    import pyarrow as pa
    import pyarrow.parquet as pq

    import datachain as dc
    from datachain.lib import arrow as arrow_mod

    pq_path = tmp_path / "multi_rg.parquet"
    pq.write_table(
        pa.table({"a": list(range(60)), "b": [f"v{i}" for i in range(60)]}),
        pq_path,
        row_group_size=20,
    )
    archive_path = tmp_path / "deflate_pq.zip"
    with zipfile.ZipFile(archive_path, "w") as zf:
        zf.write(pq_path, "multi_rg.parquet", compress_type=zipfile.ZIP_DEFLATED)

    spool_calls = 0
    orig_spool = arrow_mod._spool_to_tempfile

    def spy_spool(*args, **kwargs):
        nonlocal spool_calls
        spool_calls += 1
        return orig_spool(*args, **kwargs)

    def forbid_seek(self, *args, **kwargs):
        raise AssertionError("ZipExtFile.seek must not be called")

    monkeypatch.setattr(arrow_mod, "_spool_to_tempfile", spy_spool)
    monkeypatch.setattr(zipfile.ZipExtFile, "seek", forbid_seek)

    parsed = (
        dc.read_storage(archive_path.as_uri(), session=test_session)
        .settings(prefetch=0)
        .gen(file=process_zip)
        .parse_tabular(format="parquet", columns=["a"], source=False)
    )
    assert sorted(parsed.to_values("a")) == list(range(60))
    assert spool_calls > 0


def test_zip_vfile_parse_tabular_parquet_source_read_with_cache(tmp_path, test_session):
    import pyarrow as pa
    import pyarrow.parquet as pq

    import datachain as dc

    pq_path = tmp_path / "cached.parquet"
    pq.write_table(pa.table({"a": [1, 2], "b": ["x", "y"]}), pq_path)
    archive_path = tmp_path / "cached_pq.zip"
    with zipfile.ZipFile(archive_path, "w") as zf:
        zf.write(pq_path, "cached.parquet", compress_type=zipfile.ZIP_DEFLATED)

    parsed = (
        dc.read_storage(archive_path.as_uri(), session=test_session)
        .settings(cache=True, prefetch=0)
        .gen(file=process_zip)
        .parse_tabular(format="parquet", source=True)
    )
    rows = [src.read() for src in parsed.to_values("source")]
    assert sorted(rows, key=lambda r: r["a"]) == [
        {"a": 1, "b": "x"},
        {"a": 2, "b": "y"},
    ]
