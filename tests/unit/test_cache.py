import asyncio
import errno
import os
import stat
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from dvc_objects.fs.utils import remove
from fsspec.asyn import get_loop, sync

from datachain.cache import Cache, get_temp_cache, temporary_cache
from datachain.client.fsspec import Client
from datachain.lib.file import File
from datachain.node import Node
from datachain.nodes_fetcher import NodesFetcher


@pytest.fixture
def cache(tmp_path):
    return Cache(str(tmp_path / "cache"), str(tmp_path / "tmp"))


def test_simple(cache):
    uid = File(source="s3://foo", path="data/bar", etag="xyz", size=3, location=None)
    data = b"foo"
    assert not cache.contains(uid)

    cache.store_data(uid, data)
    assert cache.contains(uid)
    with open(cache.get_path(uid), mode="rb") as f:
        assert f.read() == data

    cache.clear()
    assert not cache.contains(uid)


def test_get_total_size(cache):
    file_info = [
        ("file1", b"foo"),
        ("file2", b"bar"),
        ("file3", b"some file data"),
        ("file4", b"more file data " * 1024),
    ]
    expected_total = sum(len(d) for _, d in file_info)
    for name, data in file_info:
        uid = File(
            source="s3://foo", path=f"data/{name}", etag="xyz", size=3, location=None
        )
        cache.store_data(uid, data)
    total = cache.get_total_size()
    assert total == expected_total

    cache.clear()
    empty_total = cache.get_total_size()
    assert empty_total == 0


def test_remove(cache):
    uid = File(
        source="s3://bkt42", path="dir1/dir2/file84", etag="abc", size=3, location=None
    )
    cache.store_data(uid, b"some random string 679")

    assert cache.contains(uid)
    cache.remove(uid)
    assert not cache.contains(uid)


def test_destroy(cache: Cache):
    file = File(source="s3://foo", path="data/bar", etag="xyz", size=3, location=None)
    cache.store_data(file, b"foo")
    assert cache.contains(file)

    cache.destroy()
    assert not os.path.exists(cache.cache_dir)


def test_get_temp_cache(tmp_path):
    temp = get_temp_cache(tmp_path, prefix="test-")
    assert os.path.isdir(temp.cache_dir)
    assert isinstance(temp, Cache)
    head, tail = os.path.split(temp.cache_dir)
    assert head == str(tmp_path)
    assert tail.startswith("test-")


def test_temporary_cache(tmp_path):
    with temporary_cache(tmp_path, prefix="test-") as temp:
        assert os.path.isdir(temp.cache_dir)
    assert not os.path.exists(temp.cache_dir)


@pytest.mark.parametrize("method", ["remove", "store_data", "clear", "destroy"])
def test_readonly_blocks_sync_mutating_methods(cache, method):
    file = File(source="s3://foo", path="data/bar", etag="xyz", size=3, location=None)
    cache.store_data(file, b"foo")
    ro = cache.as_readonly()

    args: tuple = ()
    if method == "remove":
        args = (file,)
    elif method == "store_data":
        args = (file, b"foo")

    with pytest.raises(RuntimeError, match=f"cannot call {method}\\(\\)"):
        getattr(ro, method)(*args)


def test_readonly_blocks_download(cache):
    file = File(source="s3://foo", path="data/bar", etag="xyz", size=3, location=None)
    ro = cache.as_readonly()
    with pytest.raises(RuntimeError, match=r"cannot call download\(\)"):
        sync(get_loop(), ro.download, file, None)


def test_cache_download_reserved_chars_in_path(cloud_test_catalog_upload):
    rel_path = "dir #% percent/hello.txt"

    catalog = cloud_test_catalog_upload.catalog
    source = cloud_test_catalog_upload.src_uri
    client = catalog.get_client(source)
    client.upload(b"hi", rel_path)

    file = File(path=rel_path, source=source, size=-1)
    file._set_stream(catalog, False)

    sync(get_loop(), catalog.cache.download, file, client)

    cached_path = catalog.cache.get_path(file)
    assert cached_path is not None
    contents = Path(cached_path).read_text(encoding="utf-8")
    assert contents == "hi"


@pytest.mark.parametrize("error", [None, ConnectionResetError, asyncio.CancelledError])
def test_download_cleans_temp_and_protects_cache(cache, error, monkeypatch, mocker):
    class Client:
        async def get_file(self, src, dst, callback, version_id=None):
            Path(dst).write_bytes(b"foo")  # noqa: ASYNC240
            if error:
                raise error

    def remove_temp(path):
        # Windows cleanup clears read-only state shared by hardlinked paths.
        os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
        remove(path)

    monkeypatch.setattr("datachain.cache.remove", remove_temp)
    mocker.patch.object(
        cache.odb.fs, "reflink", side_effect=OSError(errno.ENOTSUP, "unsupported")
    )
    file = File(source="s3://foo", path="data/bar", etag="xyz", size=3)
    os.makedirs(cache.tmp_dir)
    with pytest.raises(error) if error else nullcontext():
        asyncio.run(cache.download(file, Client()))

    assert os.listdir(cache.tmp_dir) == []
    assert cache.contains(file) is (error is None)
    if error is None:
        assert cache.odb.is_protected(cache.get_path(file))


class _FakeDownloadClient(Client):
    PREFIX = "s3://"
    protocol = "s3"

    def __init__(self, cache: Cache, payloads: dict[str, bytes], delay: float = 0.05):
        super().__init__("bucket", {}, cache)
        os.makedirs(cache.tmp_dir, exist_ok=True)
        self.payloads = payloads
        self.delay = delay
        self.get_files: list[str] = []
        self.checks: list[str] = []

    def info_to_file(self, v, path):
        raise NotImplementedError

    async def _check_unchanged(self, file, *, info=None):
        self.checks.append(file.path)

    async def get_file(self, lpath, rpath, callback, version_id=None):
        self.get_files.append(lpath)
        if self.delay:
            await asyncio.sleep(self.delay)
        data = self.payloads[lpath]
        Path(rpath).write_bytes(data)  # noqa: ASYNC240
        if callback is not None:
            callback.relative_update(len(data))


def test_concurrent_mixed_put_in_cache_and_download_deduplicated(cache):
    file = File(source="s3://bucket", path="mixed.bin", etag="e1", size=7)
    client = _FakeDownloadClient(cache, {file.get_fs_path(): b"payload"})
    barrier = threading.Barrier(8)

    def worker(idx: int):
        barrier.wait(timeout=3)
        fetched = client.put_in_cache(file) if idx % 2 == 0 else client.download(file)
        return fetched, Path(cache.get_path(file)).read_bytes()

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(8)))

    assert [data for _, data in results] == [b"payload"] * 8
    assert sum(fetched is True for fetched, _ in results) <= 1
    assert client.get_files == [file.get_fs_path()]
    assert client.checks == [file.path]


def test_concurrent_download_different_oids_parallel(cache):
    files = [
        File(source="s3://bucket", path=f"f{i}.bin", etag=f"e{i}", size=4)
        for i in range(4)
    ]
    payloads = {f.get_fs_path(): f"val{i}".encode() for i, f in enumerate(files)}
    client = _FakeDownloadClient(cache, payloads, delay=0)
    orig_get = client.get_file
    in_flight = max_in_flight = 0

    async def run():
        gate = asyncio.Event()

        async def gated_get(lpath, rpath, callback, version_id=None):
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            try:
                if in_flight >= 4:
                    gate.set()
                await asyncio.wait_for(gate.wait(), timeout=3)
                await orig_get(lpath, rpath, callback, version_id)
            finally:
                in_flight -= 1

        client.get_file = gated_get
        await asyncio.gather(*(client._download(f) for f in files))

    asyncio.run(run())
    assert max_in_flight == 4
    assert len(client.get_files) == 4
    assert [Path(cache.get_path(f)).read_bytes() for f in files] == [
        f"val{i}".encode() for i in range(4)
    ]


def test_download_failure_releases_lock_and_retry_succeeds(cache):
    file = File(source="s3://bucket", path="flaky.bin", etag="e1", size=2)
    client = _FakeDownloadClient(cache, {file.get_fs_path(): b"ok"}, delay=0.02)
    orig_get = client.get_file
    failed = False

    async def flaky_get(lpath, rpath, callback, version_id=None):
        nonlocal failed
        if not failed:
            failed = True
            await asyncio.sleep(0.02)
            raise ConnectionResetError("transient failure")
        await orig_get(lpath, rpath, callback, version_id=version_id)

    client.get_file = flaky_get

    async def run():
        return await asyncio.gather(
            client._download(file), client._download(file), return_exceptions=True
        )

    results = asyncio.run(run())
    assert [type(r) for r in results if isinstance(r, BaseException)] == [
        ConnectionResetError
    ]
    assert results.count(True) == 1
    assert Path(cache.get_path(file)).read_bytes() == b"ok"


def test_nodes_fetcher_credits_skipped_bytes_for_deduplicated_waiters(cache):
    data = b"payload"
    node = Node(path="shared.bin", etag="e1", size=len(data))
    client = _FakeDownloadClient(cache, {"s3://bucket/shared.bin": data})
    updates: list[int] = []

    NodesFetcher(client, max_threads=8, cache=cache).run(
        ([node] for _ in range(8)), progress_bar=SimpleNamespace(update=updates.append)
    )

    assert client.get_files == ["s3://bucket/shared.bin"]
    assert client.checks == ["shared.bin"]
    assert sum(updates) == 8 * len(data)
    assert Path(cache.get_path(node.to_file(client.uri))).read_bytes() == data


def test_download_snapshots_identity_before_await(cache):
    file = File(source="s3://bucket", path="old.bin", version="v1", etag="e1", size=8)
    old_copy = file.model_copy()
    seen: list[tuple[str, str | None]] = []
    client = _FakeDownloadClient(cache, {old_copy.get_fs_path(): b"old-data"}, delay=0)
    orig_get = client.get_file

    async def mutating_check(f, *, info=None):
        client.checks.append(f.path)
        file.path, file.version, file.etag, file.source = (
            "new.bin",
            "v2",
            "e2",
            "s3://other",
        )

    async def tracking_get(lpath, rpath, callback, version_id=None):
        seen.append((lpath, version_id))
        await orig_get(lpath, rpath, callback, version_id=version_id)

    client._check_unchanged = mutating_check
    client.get_file = tracking_get
    asyncio.run(client._download(file))

    assert seen == [(old_copy.get_fs_path(), "v1")]
    assert client.checks == ["old.bin"]
    assert Path(cache.get_path(old_copy)).read_bytes() == b"old-data"
    assert not cache.contains(file)


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="two writers of one object can't remove a read-only hardlink on Windows",
)
def test_concurrent_download_separate_event_loops_safe(cache):
    file = File(source="s3://bucket", path="loop.bin", etag="e1", size=4)
    barrier = threading.Barrier(2)

    def worker(_: int) -> bytes:
        client = _FakeDownloadClient(cache, {file.get_fs_path(): b"loop"}, delay=0)
        orig_get = client.get_file

        async def synced_get(lpath, rpath, callback, version_id=None):
            await asyncio.to_thread(barrier.wait, 3)
            await orig_get(lpath, rpath, callback, version_id=version_id)

        client.get_file = synced_get  # type: ignore[method-assign]
        asyncio.run(client._download(file))
        return Path(cache.get_path(file)).read_bytes()

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(worker, range(2))) == [b"loop", b"loop"]


def test_download_keeps_object_published_by_another_writer(cache):
    file = File(source="s3://bucket", path="race.bin", etag="e1", size=4)
    client = _FakeDownloadClient(cache, {file.get_fs_path(): b"race"}, delay=0)
    orig_get = client.get_file
    published: list[os.stat_result] = []

    async def get_while_other_publishes(lpath, rpath, callback, version_id=None):
        await orig_get(lpath, rpath, callback, version_id=version_id)
        other = _FakeDownloadClient(cache, {file.get_fs_path(): b"race"}, delay=0)
        await cache.download(file, other)
        published.append(os.stat(cache.get_path(file)))

    client.get_file = get_while_other_publishes  # type: ignore[method-assign]
    asyncio.run(cache.download(file, client))

    path = cache.get_path(file)
    assert os.stat(path).st_ino == published[0].st_ino
    assert Path(path).read_bytes() == b"race"
    assert cache.odb.is_protected(path)
    assert os.listdir(cache.tmp_dir) == []
