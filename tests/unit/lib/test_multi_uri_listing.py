import asyncio
import os
import signal
import subprocess
import sys
import threading
from collections import Counter
from contextlib import closing

import pytest

import datachain as dc
from datachain.client.local import FileClient
from datachain.client.s3 import ClientS3
from datachain.error import DatasetNotFoundError
from datachain.lib import listing


@pytest.mark.parametrize("versions", [False, True, "all"])
@pytest.mark.parametrize("saved", [False, True], ids=["stream", "snapshot"])
def test_prefixes_share_a_client_and_overlap_one_page_of_latency(
    test_session, monkeypatch, saved, versions
):
    clients = set()
    gate = asyncio.Barrier(6)

    async def scandir(self, prefix, *, queue_size):
        assert queue_size == 2
        clients.add(self)
        await asyncio.wait_for(gate.wait(), timeout=5)
        path = f"{prefix}/a"
        if self.fs_kwargs.get("version_aware", True):
            self._versions_complete = True
            yield [
                dc.FileRow(self.uri, path, version="old", is_latest=False),
                dc.FileRow(self.uri, path, version="new"),
                dc.FileRow(
                    self.uri, path, version="del", is_latest=False, is_deleted=True
                ),
            ]
        else:
            yield [dc.FileRow(self.uri, path)]

    monkeypatch.setattr(ClientS3, "scandir", scandir)
    uris = [f"s3://bucket/{i}/" for i in range(6)]
    kwargs = {"anon": True, "versions": versions, "session": test_session}
    if saved:
        files = dc.read_storage(uris, **kwargs).to_values("file")
        metastore = test_session.catalog.metastore
        name, *_ = listing.parse_listing_uri(uris[0], versions=bool(versions))
        snapshot = dc.read_dataset(
            name,
            namespace=metastore.system_namespace_name,
            project=metastore.listing_project_name,
            version="1.0.0",
            session=test_session,
        )
        assert sorted(snapshot.to_values("file.version")) == (
            ["del", "new", "old"] if versions else [""]
        )
    else:
        files = dc.list_storage(uris, **kwargs).to_list()

    if versions == "all":
        expected = [(f"{i}/a", ver) for i in range(6) for ver in ("del", "new", "old")]
    else:
        expected = [(f"{i}/a", "new" if versions else "") for i in range(6)]
    assert sorted((f.path, f.version) for f in files) == expected
    assert len(clients) == 1


def test_slow_consumer_bounds_pending_pages_and_closes_scans(monkeypatch):
    workers = 2
    monkeypatch.setattr(listing, "MAX_CONCURRENT_SCANS", workers)
    produced = 0
    started, closed = set(), set()
    full = threading.Event()

    async def stream(i):
        nonlocal produced
        started.add(i)
        try:
            while True:
                produced += 1
                if produced == 2 * workers + 1:
                    full.set()
                yield i
        finally:
            closed.add(i)

    with closing(listing.list_many_pages([stream(i) for i in range(10)])) as pages:
        next(pages)
        assert full.wait(timeout=5)
        assert produced == 2 * workers + 1
    assert started == closed == {0, 1}


@pytest.mark.parametrize("failure", ["scan", "writer", "signal"])
def test_listing_failure_discards_buffers_and_releases_reservations(
    test_session, tmp_path, monkeypatch, mocker, failure
):
    if failure == "signal" and os.name != "posix":
        pytest.skip("POSIX signals")
    uris = [f"{tmp_path}/{i}/" for i in range(4)]
    closed = set()
    gate = asyncio.Barrier(len(uris))
    insert = mocker.patch.object(
        test_session.catalog.warehouse,
        "insert_stored_rows",
        side_effect=KeyboardInterrupt,
    )
    if failure == "writer":
        monkeypatch.setattr(listing, "LISTING_BATCH_SIZE", 1)

    async def scandir(self, prefix, **kwargs):
        try:
            await asyncio.wait_for(gate.wait(), timeout=5)
            if failure != "signal":
                yield [dc.FileRow(self.uri, "a")]
            if await gate.wait() == 0:
                if failure == "scan":
                    raise FileNotFoundError("scan failed")
                if failure == "signal":
                    os.kill(os.getpid(), signal.SIGINT)
            await asyncio.sleep(60)
        finally:
            closed.add(self.name.rsplit("/", 1)[-1])

    monkeypatch.setattr(FileClient, "scandir", scandir)
    with pytest.raises(FileNotFoundError if failure == "scan" else KeyboardInterrupt):
        dc.read_storage(uris, session=test_session).count()
    assert insert.call_count == (failure == "writer")
    assert closed == {"0", "1", "2", "3"}
    for uri in uris:
        name, *_ = listing.parse_listing_uri(uri)
        with pytest.raises(DatasetNotFoundError):
            test_session.catalog.get_dataset(
                name, versions=None, include_incomplete=True
            )


@pytest.mark.parametrize("prefixes", [32, 113])
def test_snapshot_batches_run_on_the_caller_and_duplicate_uris_scan_once(
    test_session_tmpfile, tmp_path, monkeypatch, prefixes
):
    uris = [f"{tmp_path}/{i}/" for i in range(prefixes)]
    caller = threading.get_ident()
    warehouse = test_session_tmpfile.catalog.warehouse
    store, encode = warehouse.insert_stored_rows, listing.PageEncoder.__call__
    blocks, scans = [], Counter()

    def insert(table, columns, rows, size):
        assert threading.get_ident() == caller
        blocks.append(len(rows))
        return store(table, columns, rows, size)

    def encode_page(self, rows):
        assert threading.get_ident() == caller
        return encode(self, rows)

    async def scan(self, prefix, **kwargs):
        name = self.name.rsplit("/", 1)[-1]
        scans[name] += 1
        count = 20_001 if name == "0" and prefixes == 32 else 1
        for start in range(0, count, 1000):
            yield [
                dc.FileRow(self.uri, f"{name}/{i}")
                for i in range(start, min(start + 1000, count))
            ]

    monkeypatch.setattr(warehouse, "insert_stored_rows", insert)
    monkeypatch.setattr(listing.PageEncoder, "__call__", encode_page)
    monkeypatch.setattr(FileClient, "scandir", scan)
    chain = dc.read_storage(
        [*uris, uris[-1]], update=True, session=test_session_tmpfile
    )
    paths = Counter(chain.to_values("file.path"))
    assert len(paths) == prefixes + (20_000 if prefixes == 32 else 0)
    assert paths.pop(f"{prefixes - 1}/0") == 2
    assert set(paths.values()) == {1}
    assert sorted(blocks) == [1] * prefixes + (
        [10_000, 10_000] if prefixes == 32 else []
    )
    assert scans == dict.fromkeys(map(str, range(prefixes)), 1)


def test_composed_storage_queries_share_only_matching_client_configs(
    test_session, monkeypatch
):
    clients = {}

    async def scandir(self, prefix, **kwargs):
        clients[prefix] = self
        yield [dc.FileRow(self.uri, f"{prefix}/a")]

    monkeypatch.setattr(ClientS3, "scandir", scandir)

    def read(prefix, connections):
        return dc.read_storage(
            f"s3://bucket/{prefix}/",
            anon=True,
            session=test_session,
            client_config={"config_kwargs": {"max_pool_connections": connections}},
        )

    chain = read("a", 4).union(read("b", 8)).union(read("c", 4))
    assert sorted(chain.to_values("file.path")) == ["a/a", "b/a", "c/a"]
    assert clients["a"] is clients["c"]
    assert clients["a"] is not clients["b"]


def test_finished_prefix_stays_resolved_when_a_sibling_needs_a_retry(
    test_session, tmp_path, monkeypatch
):
    monkeypatch.setattr(listing, "MAX_CONCURRENT_SCANS", 2)
    uris = [f"{tmp_path}/{name}/" for name in ("slow", "fast", "third")]
    admitted = asyncio.Event()
    scans = Counter()

    async def scandir(self, prefix, **kwargs):
        name = self.name.rsplit("/", 1)[-1]
        scans[name] += 1
        if name == "slow" and scans[name] == 1:
            await asyncio.wait_for(admitted.wait(), timeout=5)
            raise PermissionError("scan interrupted")
        yield [dc.FileRow(self.uri, name)]
        if name == "third":
            admitted.set()

    monkeypatch.setattr(FileClient, "scandir", scandir)
    chain = dc.read_storage(uris, update=True, session=test_session)
    with pytest.raises(PermissionError, match="scan interrupted"):
        chain.count()
    assert sorted(chain.to_values("file.path")) == ["fast", "slow", "third"]
    assert (scans["fast"], scans["slow"]) == (1, 2)


@pytest.mark.parametrize("leaf", ["", "file"])
def test_abandoned_storage_iterator_exits(tmp_path, monkeypatch, leaf):
    for prefix in ("a", "b", "c"):
        (tmp_path / prefix).mkdir()
        (tmp_path / prefix / "file").touch()
    monkeypatch.setenv("TQDM_DISABLE", "1")
    uris = [f"{prefix}/{leaf}" for prefix in "abc"]
    script = f"import datachain as dc\nit = iter(dc.list_storage({uris!r}))\nnext(it)"
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script],
        cwd=tmp_path,
        check=True,
        timeout=10,
        capture_output=True,
        text=True,
    )
    assert result.stderr == ""


@pytest.mark.parametrize("saved", [False, True], ids=["stream", "snapshot"])
def test_object_info_leaves_loop_executor_available(
    test_session, tmp_path, monkeypatch, saved
):
    from concurrent.futures import ThreadPoolExecutor

    from fsspec.asyn import get_loop, sync

    paths = [tmp_path / f"{i}.txt" for i in range(4)]
    for path in paths:
        path.touch()
    barrier = threading.Barrier(len(paths))
    loop = get_loop()
    info = FileClient.get_file_info
    create_fs = FileClient.create_fs
    initialized = Counter()
    caller = threading.get_ident()

    def create(self, **kwargs):
        assert threading.get_ident() == caller
        initialized[self] += 1
        return create_fs(**kwargs)

    monkeypatch.setattr(FileClient, "create_fs", create)

    async def resolve():
        await asyncio.wait_for(loop.getaddrinfo("127.0.0.1", 80), timeout=2)

    def lookup(self, path):
        barrier.wait(timeout=5)
        assert initialized[self] == 1
        sync(loop, resolve)
        return info(self, path)

    with ThreadPoolExecutor(len(paths)) as pool:
        monkeypatch.setattr(loop, "_default_executor", pool)
        monkeypatch.setattr(FileClient, "get_file_info", lookup)
        if saved:
            rows = dc.read_storage(paths, session=test_session).to_values("file.path")
        else:
            rows = [f.path for f in dc.list_storage(paths, session=test_session)]
    assert (rows if saved else sorted(rows)) == [p.name for p in paths]


def test_four_storage_snapshots_hash_as_flat_ordered_union(test_session, tmp_path):
    uris = [f"{tmp_path}/{name}/" for name in "abcd"]
    for name in "abcd":
        (tmp_path / name).mkdir()
        (tmp_path / name / name).touch()
    a, b, c, d = [dc.read_storage(uri, session=test_session) for uri in uris]
    combined = dc.read_storage(uris, session=test_session)
    balanced = a.union(b).union(c.union(d))
    linear = a.union(b).union(c).union(d)
    reversed_order = dc.read_storage(list(reversed(uris)), session=test_session)
    for chain in [combined, balanced, linear, reversed_order]:
        chain._query.resolve_all_listings()
    assert combined._query.hash() == balanced._query.hash() == linear._query.hash()
    assert combined._query.hash() != reversed_order._query.hash()


def test_nested_scan_releases_request_slot_before_buffering(tmp_path, mocker):
    from fsspec.asyn import get_loop, sync

    client = FileClient(str(tmp_path), {}, None)
    client._dir_requests = asyncio.Semaphore(1)
    output = asyncio.Queue()

    async def ls(path):
        assert client._dir_requests.locked()
        return []

    async def put(rows):
        assert not client._dir_requests.locked()
        assert rows == []

    mocker.patch.object(client, "ls_dir", ls)
    mocker.patch.object(output, "put", put)
    sync(get_loop(), client._fetch_nested, "", output)


def test_closing_single_prefix_closes_its_page_iterator(tmp_path, monkeypatch):
    pages = ([dc.FileRow("s3://bucket", "a")] for _ in range(2))
    monkeypatch.setattr(listing, "list_pages", lambda *args, **kwargs: pages)
    with closing(dc.list_storage(tmp_path)._pages()) as stream:
        next(stream)
    assert list(pages) == []


def test_concurrent_s3_scans_isolate_versions_and_coalesce_bucket_versioning(
    test_session, monkeypatch
):
    from datetime import UTC, datetime
    from unittest.mock import AsyncMock, MagicMock

    from botocore.exceptions import ClientError

    from datachain.client import listing_worker

    monkeypatch.setattr(listing_worker, "LIST_PROCESSES", 0)
    monkeypatch.setenv("DATACHAIN_RANGE_LISTING", "0")

    now = datetime(2026, 1, 1, tzinfo=UTC)
    gate = asyncio.Barrier(2)
    scanned_clients: set[ClientS3] = set()

    def denied(op: str) -> ClientError:
        return ClientError({"Error": {"Code": "AccessDenied", "Message": "no"}}, op)

    async def get_bucket_versioning(**kwargs):
        await asyncio.sleep(0)
        raise denied("GetBucketVersioning")

    async def list_object_versions(**kwargs):
        prefix = kwargs["Prefix"]
        if prefix == "unversioned/":
            raise denied("ListObjectVersions")
        if kwargs.get("MaxKeys") == 1:
            return {}
        if "KeyMarker" not in kwargs:
            await asyncio.wait_for(gate.wait(), timeout=5)
            return {
                "IsTruncated": True,
                "NextKeyMarker": "versioned/a",
                "NextVersionIdMarker": "v1",
                "Versions": [
                    {
                        "Key": "versioned/a",
                        "VersionId": "v1",
                        "Size": 1,
                        "ETag": '"e1"',
                        "IsLatest": True,
                        "LastModified": now,
                    }
                ],
            }
        assert kwargs["KeyMarker"] == "versioned/a"
        assert kwargs["VersionIdMarker"] == "v1"
        return {
            "IsTruncated": False,
            "Versions": [
                {
                    "Key": "versioned/b",
                    "VersionId": "v2",
                    "Size": 2,
                    "ETag": '"e2"',
                    "IsLatest": True,
                    "LastModified": now,
                }
            ],
        }

    async def list_objects_v2(**kwargs):
        assert kwargs["Prefix"] == "unversioned/"
        continuation = kwargs.get("ContinuationToken")
        assert continuation is None or isinstance(continuation, str)
        if continuation is None:
            await asyncio.wait_for(gate.wait(), timeout=5)
            return {
                "IsTruncated": True,
                "NextContinuationToken": "page-2",
                "Contents": [
                    {
                        "Key": "unversioned/a",
                        "Size": 3,
                        "ETag": '"e3"',
                        "LastModified": now,
                    }
                ],
            }
        assert continuation == "page-2"
        return {
            "IsTruncated": False,
            "Contents": [
                {
                    "Key": "unversioned/b",
                    "Size": 4,
                    "ETag": '"e4"',
                    "LastModified": now,
                }
            ],
        }

    s3 = MagicMock(
        get_bucket_versioning=AsyncMock(side_effect=get_bucket_versioning),
        list_object_versions=AsyncMock(side_effect=list_object_versions),
        list_objects_v2=AsyncMock(side_effect=list_objects_v2),
    )
    s3.meta.endpoint_url = "https://s3.amazonaws.com"
    fs = MagicMock(
        version_aware=True,
        req_kw={},
        _s3=s3,
        set_session=AsyncMock(),
        get_s3=AsyncMock(return_value=s3),
    )
    monkeypatch.setattr(ClientS3, "create_fs", classmethod(lambda cls, **kw: fs))
    orig_fetch_prefix = ClientS3._fetch_prefix

    async def capture_client(self, start_prefix, result_queue):
        scanned_clients.add(self)
        return await orig_fetch_prefix(self, start_prefix, result_queue)

    monkeypatch.setattr(ClientS3, "_fetch_prefix", capture_client)

    uris = ["s3://bucket/versioned/", "s3://bucket/unversioned/"]
    paths = dc.read_storage(uris, anon=True, session=test_session).to_values(
        "file.path"
    )
    assert sorted(paths) == [
        "unversioned/a",
        "unversioned/b",
        "versioned/a",
        "versioned/b",
    ]
    assert len(scanned_clients) == 1
    shared_client = next(iter(scanned_clients))
    assert s3.get_bucket_versioning.call_count == 1
    assert shared_client._unversioned is None
    assert shared_client._versions_complete is False

    metastore = test_session.catalog.metastore
    for uri, expect_complete in [
        ("s3://bucket/versioned/", True),
        ("s3://bucket/unversioned/", False),
    ]:
        name, *_ = listing.parse_listing_uri(uri, versions=True)
        ds = test_session.catalog.get_dataset(
            name,
            namespace_name=metastore.system_namespace_name,
            project_name=metastore.listing_project_name,
            versions=None,
        )
        ver = ds.get_version(ds.latest_version)
        assert (ver.content_hash or "").endswith(listing.VERSIONS_COMPLETE) is (
            expect_complete
        )


@pytest.mark.parametrize("order", ["stop_before_start", "start_before_stop"])
def test_list_many_pages_early_cancel_before_start_leaks_no_tasks(monkeypatch, order):
    from fsspec.asyn import get_loop, sync

    started: set[int] = set()
    closed: set[int] = set()
    deferred: list[tuple] = []

    async def stream(i):
        started.add(i)
        try:
            await asyncio.sleep(60)
            yield i
        finally:
            closed.add(i)

    def interrupt_sync(loop, fn, *args):
        if order == "stop_before_start":
            deferred.append((loop, fn, args))
        else:
            asyncio.run_coroutine_threadsafe(fn(*args), loop)
        raise KeyboardInterrupt

    monkeypatch.setattr(listing, "sync", interrupt_sync)

    with pytest.raises(KeyboardInterrupt):
        list(listing.list_many_pages([stream(i) for i in range(4)]))

    for loop, fn, args in deferred:
        sync(loop, fn, *args)

    async def leaked_produce_tasks():
        return [
            t
            for t in asyncio.all_tasks()
            if not t.done() and "_produce_scan" in t.get_coro().__qualname__
        ]

    assert sync(get_loop(), leaked_produce_tasks) == []
    if order == "stop_before_start":
        assert started == set()
    else:
        assert started == closed


def test_listing_clients_keys_on_encode_without_mutating_shared_client(
    test_session, monkeypatch
):
    from datachain.query.session import Session

    warehouse = test_session.catalog.warehouse
    columns = warehouse.dataset_row_cls.listing_columns()
    enc1 = listing.PageEncoder(warehouse.row_codec(columns), with_etag=False)
    enc2 = listing.PageEncoder(warehouse.row_codec(columns), with_etag=False)

    clients = listing.ListingClients()
    c1 = clients.get("s3://bucket/a/", None, {"anon": True}, encode=enc1)
    c1_same = clients.get("s3://bucket/b/", None, {"anon": True}, encode=enc1)
    c2 = clients.get("s3://bucket/c/", None, {"anon": True}, encode=enc2)
    c_none = clients.get("s3://bucket/d/", None, {"anon": True})

    assert c1 is c1_same
    assert c1 is not c2
    assert c1 is not c_none
    assert c1.encode_page is enc1
    assert c2.encode_page is enc2
    assert c_none.encode_page is None

    seen: dict[str, tuple[ClientS3, object]] = {}

    async def scandir(self, prefix, **kwargs):
        seen[prefix] = (self, self.encode_page)
        yield [dc.FileRow(self.uri, f"{prefix}/a")]

    monkeypatch.setattr(ClientS3, "scandir", scandir)
    with Session("otherWarehouse", in_memory=True) as other_session:
        w1 = listing.ListingWrite(
            "s3://bucket/a/", "lst__s3://bucket/a/", test_session, {"anon": True}
        )
        w2 = listing.ListingWrite(
            "s3://bucket/b/", "lst__s3://bucket/b/", other_session, {"anon": True}
        )
        list(listing.write_listings([w1, w2]))
    assert seen["a"][0] is not seen["b"][0]
    assert seen["a"][1] is not seen["b"][1]


def test_resolve_all_listings_does_not_absorb_custom_listing_fn(test_session, tmp_path):
    prefix = tmp_path / "dir"
    prefix.mkdir()
    (prefix / "a.txt").write_text("hi")

    c1 = dc.read_storage(prefix, update=True, session=test_session)
    c2 = dc.read_storage(prefix, update=True, session=test_session)
    orig_fn = c2._query.listing_fn
    called = 0

    def custom_fn():
        nonlocal called
        called += 1
        return orig_fn()

    c2._query.set_listing_fn(custom_fn)
    combined = c1.union(c2)
    combined._query.resolve_all_listings()
    assert called == 1
    assert combined.count() == 2
