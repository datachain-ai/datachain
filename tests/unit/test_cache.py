import asyncio
import errno
import os
import shutil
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
    assert sum(fetched is True for fetched, _ in results) == 1
    assert client.get_files == [file.get_fs_path()]
    # every put_in_cache() checks the source; download() only when it fetches
    fetched_by_download = any(results[i][0] for i in range(1, 8, 2))
    assert client.checks == [file.path] * (4 + fetched_by_download)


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


def _dvc_linux_reflink(src, dst):
    fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o666)
    os.close(fd)
    os.unlink(dst)
    raise OSError(errno.ENOTSUP, "FICLONE unsupported")


def _patch_links(monkeypatch, cache, mode):
    real_link = os.link

    def link(src, dst, *args, **kwargs):
        if mode == "no-hardlinks":
            raise OSError(errno.EPERM, "hardlinks unsupported")
        if mode == "cross-volume" and str(src).startswith(cache.tmp_dir):
            raise OSError(errno.EXDEV, "cross-device link")
        return real_link(src, dst, *args, **kwargs)

    monkeypatch.setattr("datachain.cache.os.link", link)


@pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX reflink and permission semantics"
)
@pytest.mark.parametrize("links", ["hardlinks", "cross-volume", "no-hardlinks"])
def test_download_keeps_object_another_writer_publishes_first(
    cache, monkeypatch, mocker, links
):
    file = File(source="s3://bucket", path="race.bin", etag="e1", size=4)
    payloads = {file.get_fs_path(): b"race"}
    mocker.patch.object(cache.odb.fs, "reflink", side_effect=_dvc_linux_reflink)
    _patch_links(monkeypatch, cache, links)
    real_makedirs = cache.odb.makedirs
    raced = threading.Event()
    winner: list[os.stat_result] = []

    def makedirs_then_other_writer_wins(path):
        real_makedirs(path)
        if raced.is_set():
            return
        raced.set()
        other = _FakeDownloadClient(cache, payloads, delay=0)
        t = threading.Thread(target=asyncio.run, args=(cache.download(file, other),))
        t.start()
        t.join()
        winner.append(os.stat(cache.odb.oid_to_path(file.get_hash())))

    monkeypatch.setattr(cache.odb, "makedirs", makedirs_then_other_writer_wins)
    asyncio.run(cache.download(file, _FakeDownloadClient(cache, payloads, delay=0)))

    path = cache.get_path(file)
    assert os.stat(path).st_ino == winner[0].st_ino
    assert Path(path).read_bytes() == b"race"
    assert cache.odb.is_protected(path)
    assert os.listdir(os.path.dirname(path)) == [os.path.basename(path)]
    assert os.listdir(cache.tmp_dir) == []


@pytest.mark.parametrize("links", ["cross-volume", "no-hardlinks"])
def test_download_without_tmp_hardlink_publishes_protected_object(
    cache, monkeypatch, links
):
    file = File(source="s3://bucket", path="vol.bin", etag="e1", size=3)
    _patch_links(monkeypatch, cache, links)
    client = _FakeDownloadClient(cache, {file.get_fs_path(): b"vol"}, delay=0)
    asyncio.run(cache.download(file, client))

    path = cache.get_path(file)
    assert Path(path).read_bytes() == b"vol"
    assert cache.odb.is_protected(path)
    assert os.listdir(os.path.dirname(path)) == [os.path.basename(path)]
    assert os.listdir(cache.tmp_dir) == []


def test_download_across_volumes_cleans_partial_copy(cache, monkeypatch):
    file = File(source="s3://bucket", path="full.bin", etag="e1", size=4)
    _patch_links(monkeypatch, cache, "cross-volume")

    def copy_until_disk_full(src, dst, *args, **kwargs):
        Path(dst).write_bytes(b"pa")
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr("datachain.cache.shutil.copyfile", copy_until_disk_full)
    client = _FakeDownloadClient(cache, {file.get_fs_path(): b"full"}, delay=0)
    with pytest.raises(OSError, match="No space left"):
        asyncio.run(cache.download(file, client))

    assert not cache.contains(file)
    shard = os.path.dirname(cache.odb.oid_to_path(file.get_hash()))
    assert os.listdir(shard) == []
    assert os.listdir(cache.tmp_dir) == []


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX directory modes")
def test_download_keeps_existing_shard_mode(cache):
    file = File(source="s3://bucket", path="mode.bin", etag="e1", size=4)
    shard = os.path.dirname(cache.odb.oid_to_path(file.get_hash()))
    os.makedirs(shard)
    os.chmod(shard, 0o2775)  # noqa: S103
    mode = os.stat(shard).st_mode  # setgid is dropped outside the dir's group
    client = _FakeDownloadClient(cache, {file.get_fs_path(): b"mode"}, delay=0)
    asyncio.run(cache.download(file, client))

    assert os.stat(shard).st_mode == mode
    assert Path(cache.get_path(file)).read_bytes() == b"mode"


def test_download_protects_object_when_temp_cleanup_fails(cache, monkeypatch):
    file = File(source="s3://bucket", path="stuck.bin", etag="e1", size=5)

    def remove_fails(path):
        raise PermissionError(errno.EACCES, "temp file is busy", path)

    monkeypatch.setattr("datachain.cache.remove", remove_fails)
    client = _FakeDownloadClient(cache, {file.get_fs_path(): b"stuck"}, delay=0)
    with pytest.raises(PermissionError, match="busy"):
        asyncio.run(cache.download(file, client))

    assert cache.contains(file)
    assert cache.odb.is_protected(cache.get_path(file))


def test_download_without_hardlinks_never_replaces_a_published_object(
    cache, monkeypatch
):
    file = File(source="s3://bucket", path="no-etag.bin", size=4)
    _patch_links(monkeypatch, cache, "no-hardlinks")
    real_replace = os.replace
    other_done = threading.Event()
    others: list[threading.Thread] = []
    seen_by_other: list[tuple[int, bytes]] = []

    def other_writer():
        client = _FakeDownloadClient(cache, {file.get_fs_path(): b"other"}, delay=0)
        asyncio.run(cache.download(file, client))
        path = cache.odb.oid_to_path(file.get_hash())
        seen_by_other.append((os.stat(path).st_ino, Path(path).read_bytes()))
        other_done.set()

    def replace_racing_other_writer(src, dst):
        if not others:
            others.append(threading.Thread(target=other_writer))
            others[0].start()
            other_done.wait(0.5)
        real_replace(src, dst)

    monkeypatch.setattr("datachain.cache.os.replace", replace_racing_other_writer)
    client = _FakeDownloadClient(cache, {file.get_fs_path(): b"ours"}, delay=0)
    asyncio.run(cache.download(file, client))
    others[0].join(3)

    path = cache.get_path(file)
    assert seen_by_other == [(os.stat(path).st_ino, Path(path).read_bytes())]
    assert cache.odb.is_protected(path)


def test_download_protects_staged_object_when_staging_cleanup_fails(cache, monkeypatch):
    file = File(source="s3://bucket", path="staged.bin", etag="e1", size=6)
    _patch_links(monkeypatch, cache, "cross-volume")
    shard = os.path.dirname(cache.odb.oid_to_path(file.get_hash()))

    def remove_except_staged(path):
        if os.path.dirname(path) == shard:
            raise PermissionError(errno.EACCES, "staged file is busy", path)
        remove(path)

    monkeypatch.setattr("datachain.cache.remove", remove_except_staged)
    client = _FakeDownloadClient(cache, {file.get_fs_path(): b"staged"}, delay=0)
    with pytest.raises(PermissionError, match="busy"):
        asyncio.run(cache.download(file, client))

    assert Path(cache.get_path(file)).read_bytes() == b"staged"
    assert cache.odb.is_protected(cache.get_path(file))


def test_download_snapshots_file_before_fetching_size(cache):
    file = File(source="s3://bucket", path="old.bin", version="v1", etag="e1", size=-1)
    old = file.model_copy()
    requested: list[tuple[str, str | None]] = []

    class Client:
        async def get_size(self, f):
            f.path, f.version, f.etag = "new.bin", "v2", "e2"
            return 3

        async def get_file(self, src, dst, callback, version_id=None):
            requested.append((src, version_id))
            Path(dst).write_bytes(b"new" if src.endswith("new.bin") else b"old")  # noqa: ASYNC240

    os.makedirs(cache.tmp_dir)
    asyncio.run(cache.download(file, Client()))

    assert requested == [(old.get_fs_path(), "v1")]
    assert Path(cache.get_path(old)).read_bytes() == b"old"
    new = File(source="s3://bucket", path="new.bin", version="v2", etag="e2")
    assert not cache.contains(new)


class _PinnedClient(_FakeDownloadClient):
    PINNED_VERSION_IS_IMMUTABLE = True
    _check_unchanged = Client._check_unchanged

    async def get_size(self, file):
        return len(self.payloads[file.get_fs_path()])


def test_put_in_cache_hit_still_checks_a_mismatched_pinned_size(cache):
    file = File(source="s3://bucket", path="p.bin", version="v1", etag="e1", size=4)
    client = _PinnedClient(cache, {file.get_fs_path(): b"data"}, delay=0)
    assert client.put_in_cache(file) is True
    assert client.put_in_cache(file.model_copy()) is False

    with pytest.raises(FileNotFoundError, match="size was 1, now 4"):
        client.put_in_cache(file.model_copy(update={"size": 1}))


class _EtagClient(_FakeDownloadClient):
    _check_unchanged = Client._check_unchanged
    source_etag = "e1"

    async def get_current_etag(self, file):
        return self.source_etag


def test_put_in_cache_hit_checks_the_source_and_download_hit_does_not(cache):
    file = File(source="s3://bucket", path="u.bin", etag="e1", size=4)
    client = _EtagClient(cache, {file.get_fs_path(): b"data"}, delay=0)
    assert client.put_in_cache(file) is True
    client.source_etag = "e2"

    assert client.download(file) is False
    with pytest.raises(FileNotFoundError, match="changed on the source"):
        client.put_in_cache(file)


def test_download_publishes_off_the_event_loop(cache, monkeypatch):
    file = File(source="s3://bucket", path="loop.bin", etag="e1", size=4)
    _patch_links(monkeypatch, cache, "cross-volume")
    real_copyfile = shutil.copyfile
    copy_threads: list[int] = []

    def copyfile(src, dst, *args, **kwargs):
        copy_threads.append(threading.get_ident())
        return real_copyfile(src, dst, *args, **kwargs)

    monkeypatch.setattr("datachain.cache.shutil.copyfile", copyfile)
    client = _FakeDownloadClient(cache, {file.get_fs_path(): b"loop"}, delay=0)

    async def download():
        await cache.download(file, client)
        return threading.get_ident()

    loop_thread = asyncio.run(download())

    assert copy_threads
    assert loop_thread not in copy_threads
    assert Path(cache.get_path(file)).read_bytes() == b"loop"


def test_download_cancelled_during_publish_still_publishes_and_cleans_up(
    cache, monkeypatch
):
    file = File(source="s3://bucket", path="cancel.bin", etag="e1", size=6)
    real_publish = cache._publish
    started, release = threading.Event(), threading.Event()
    done: list[str] = []

    def slow_publish(tmp_path, path):
        started.set()
        assert release.wait(3)
        real_publish(tmp_path, path)
        done.append(path)

    monkeypatch.setattr(cache, "_publish", slow_publish)
    client = _FakeDownloadClient(cache, {file.get_fs_path(): b"cancel"}, delay=0)

    async def cancel_while_publishing():
        task = asyncio.create_task(cache.download(file, client))
        await asyncio.to_thread(started.wait, 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()

    asyncio.run(cancel_while_publishing())

    assert done
    assert Path(cache.get_path(file)).read_bytes() == b"cancel"
    assert cache.odb.is_protected(cache.get_path(file))
    assert os.listdir(cache.tmp_dir) == []
