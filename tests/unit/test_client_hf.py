import asyncio
import pickle
import sys
import threading
import time
from contextlib import aclosing, contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from email.utils import formatdate
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from urllib.parse import parse_qs, unquote

import httpx
import pytest
from fsspec.asyn import sync
from huggingface_hub import HfApi, hf_file_system
from huggingface_hub.hf_api import RepoFile
from huggingface_hub.hf_file_system import HfFileSystemFile, HfFileSystemStreamFile
from huggingface_hub.utils import (
    EntryNotFoundError,
    GatedRepoError,
    HfHubHTTPError,
    HFValidationError,
)

import datachain as dc
from datachain.asyn import get_loop
from datachain.cache import Cache
from datachain.client.hf import HfClient
from datachain.client.hf_file_system import PinnedHfFileSystem
from datachain.lib.file import File


@pytest.fixture
def hf_repositories(monkeypatch):
    calls = []

    def exists(self, repo_type, repo_id, revision):
        calls.append((repo_type, repo_id, revision))
        if (
            repo_id in {"org/repo", "models/repo", "buckets/org", "gpt2"}
            and revision != "missing"
        ):
            return True, None
        return False, HFValidationError("Unknown test repository")

    monkeypatch.setattr(hf_file_system.HfFileSystem, "_repo_and_revision_exist", exists)
    return calls


@pytest.fixture(autouse=True)
def fresh_hf_filesystems():
    """HfFileSystem instances, and the listings they cache, outlive a test."""
    yield
    PinnedHfFileSystem.clear_instance_cache()


@pytest.fixture
def hub():
    """Serves the SDK's HTTP requests with the handler a test passes, and
    returns the SDK's HTTP module to build responses with. A request the handler
    returns None for, such as the SDK's own lookups, gets a 404."""
    from huggingface_hub.utils import _http, get_session, set_client_factory

    http = sys.modules[type(get_session()).__module__.partition(".")[0]]

    def serve(handler):
        def respond(request):
            return handler(request) or http.Response(404)

        set_client_factory(lambda: http.Client(transport=http.MockTransport(respond)))
        return http

    yield serve
    set_client_factory(_http.default_client_factory)


def _tree_entry(path, blob, commit="c1", size=4):
    date = "2024-10-12T00:00:00.000Z"
    return {
        "type": "file",
        "path": path,
        "size": size,
        "oid": blob,
        "lastCommit": {"id": commit, "title": "", "date": date},
    }


def _plain(entry):
    return {k: v for k, v in entry.items() if k != "lastCommit"}


def _dir_entry(path, **extra):
    return {"type": "directory", "path": path, "oid": "tree", "size": 0, **extra}


def _list_hf(client, prefix):
    return sync(get_loop(), lambda: _collect_hf_listing(client, prefix))


def _serve_pinned(hub, catalog, sha, entries, on_post):
    def serve(req):
        if req.url.path.endswith(f"/tree/{sha}"):
            return http.Response(200, json=[_plain(e) for e in entries])
        if f"/tree/{sha}/" in req.url.path:
            return http.Response(404, headers={"X-Error-Code": "EntryNotFound"})
        if req.method == "POST":
            return on_post(http, parse_qs(req.content.decode()).get("paths", []))
        return None

    http = hub(serve)
    return HfClient("datasets", {"token": False}, catalog.cache)


def test_info_to_file_uses_last_commit_metadata_when_present():
    cache = Mock(spec=Cache)
    client = HfClient("datasets/org/repo", {}, cache)
    commit_date = datetime(2024, 10, 12, 7, 28, tzinfo=UTC)

    file = client.info_to_file(
        {
            "size": 1024,
            "blob_id": "abc123",
            "last_commit": SimpleNamespace(oid="commit123", date=commit_date),
        },
        "path/to/file.parquet",
    )

    assert file.path == "path/to/file.parquet"
    assert file.size == 1024
    assert file.etag == "abc123"
    assert file.version == "commit123"
    assert file.last_modified == commit_date


def test_info_to_file_requires_last_commit_metadata():
    cache = Mock(spec=Cache)
    client = HfClient("datasets/org/repo", {}, cache)

    with pytest.raises(RuntimeError, match="without last_commit"):
        client.info_to_file(
            {
                "size": 1024,
                "blob_id": "abc123",
                "last_commit": None,
            },
            "path/to/file.parquet",
        )


def test_ls_dir_requests_expanded_info():
    cache = Mock(spec=Cache)
    client = HfClient("datasets/org/repo", {}, cache)
    client._fs = Mock()
    client._fs._ls = AsyncMock(return_value=[])

    sync(get_loop(), client.ls_dir, "datasets/org/repo/path")

    client._fs._ls.assert_awaited_once_with(
        "datasets/org/repo/path", detail=True, expand_info=True
    )


def test_recursive_listing_preserves_versions_without_walking_directories(
    catalog, monkeypatch, hf_repositories
):
    client = HfClient("datasets", {"token": False}, catalog.cache)
    fs = client.fs.sync_fs
    date = datetime(2024, 10, 12, tzinfo=UTC)
    monkeypatch.setattr(
        fs,
        "list_repo_files",
        Mock(
            return_value={
                "datasets/org/repo@main/data/a.json": {
                    "size": 3,
                    "blob_id": "blob-a",
                    "last_commit": SimpleNamespace(oid="old-commit", date=date),
                },
                "datasets/org/repo@main/data/nested/b.json": {
                    "size": 4,
                    "blob_id": "blob-b",
                    "last_commit": SimpleNamespace(oid="other-commit", date=date),
                },
            }
        ),
    )
    ls_spy = Mock(side_effect=AssertionError("recursive listing must not call ls"))
    monkeypatch.setattr(fs, "ls", ls_spy)
    rows = sync(get_loop(), lambda: _collect_hf_listing(client, "org/repo@main/data"))
    assert [(r.path, r.size, r.etag, r.version, r.last_modified) for r in rows] == [
        ("org/repo@main/data/a.json", 3, "blob-a", "old-commit", date),
        ("org/repo@main/data/nested/b.json", 4, "blob-b", "other-commit", date),
    ]
    ls_spy.assert_not_called()


async def _collect_hf_listing(client, prefix):
    return [file async for page in client.scandir(prefix) for file in page]


@pytest.mark.skipif(not hasattr(HfApi, "list_bucket_tree"), reason="no buckets")
@pytest.mark.parametrize(
    "info,error",
    [({"type": "directory"}, None), (FileNotFoundError("missing"), FileNotFoundError)],
    ids=["empty-directory", "missing"],
)
def test_recursive_listing_with_nothing_found(
    catalog, monkeypatch, hf_repositories, info, error
):
    client = HfClient("buckets", {"token": False}, catalog.cache)
    fs = client.fs.sync_fs
    monkeypatch.setattr(fs, "_bucket_exists", lambda _: (True, None), raising=False)
    monkeypatch.setattr(fs, "find", lambda *a, **kw: {})
    check = Mock(side_effect=[info])
    monkeypatch.setattr(fs, "info", check)

    def listing():
        return sync(get_loop(), lambda: _collect_hf_listing(client, "org/bucket/dir"))

    if error:
        with pytest.raises(error):
            listing()
    else:
        assert listing() == []
    check.assert_called_once_with("buckets/org/bucket/dir", refresh=True)


def test_recursive_listing_follows_the_hubs_pages(catalog, hf_repositories, hub):
    sha_a, sha_b = "1" * 40, "2" * 40
    ks = [f"d{i % 3}/f{i}" for i in range(120)]
    entries = {k: _tree_entry(k, f"b{i}", f"{i:040x}", i) for i, k in enumerate(ks)}
    plain, head, batches = [_plain(e) for e in entries.values()], [sha_a], []

    def serve(req):
        p = req.url.path
        if p.endswith("/revision/refs/pr/1"):
            return http.Response(200, json={"id": "org/repo", "sha": head[-1]})
        if req.method == "POST" and p.endswith(f"/paths-info/{sha_a}"):
            assert b"expand=true" in req.content
            paths = parse_qs(req.content.decode())["paths"]
            batches.append(paths)
            return http.Response(200, json=[entries[x] for x in reversed(paths)])
        if p.endswith(f"/tree/{sha_a}"):
            if req.url.params.get("cursor") == "p2":
                return http.Response(200, json=plain[60:])
            head.append(sha_b)
            hdrs = {"Link": f'<https://huggingface.co{p}?cursor=p2>; rel="next"'}
            page1 = [_dir_entry("d0"), *plain[:60]]
            return http.Response(200, headers=hdrs, json=page1)
        if "/tree/refs" in p and req.url.params.get("expand", "").lower() == "true":
            return http.Response(200, json=list(entries.values()))
        return None

    http = hub(serve)
    client = HfClient("datasets", {"token": False}, catalog.cache)
    ref = "org/repo@refs/pr/1"
    base = client.fs.sync_fs.find(f"datasets/{ref}", detail=True, expand_info=True)
    meta = client._entry_metadata
    want = [(k[9:], *meta(v, repository=True)) for k, v in base.items()]
    rows = _list_hf(client, ref)
    assert [(r.path, r.size, r.etag, r.version, r.last_modified) for r in rows] == want
    assert sorted(len(b) for b in batches) == [20, 50, 50]


def test_each_listing_reads_the_hubs_current_tree(catalog, hf_repositories, hub):
    sha_a, sha_b = "1" * 40, "2" * 40
    state = [("old", sha_a, False)]

    def serve(req):
        blob, sha, moved = state[-1]
        a, sub = _tree_entry("a.txt", blob, blob), _tree_entry("d/a.txt", blob, blob)
        folder = _dir_entry("d", lastCommit=sub["lastCommit"])
        p = req.url.path
        if p.endswith("/revision/main"):
            return http.Response(200, json={"id": "org/repo", "sha": sha})
        if req.method == "POST" and "/paths-info/" in p:
            by_p = {"a.txt": a, **({"d": folder, "d/a.txt": sub} if moved else {})}
            paths = parse_qs(req.content.decode()).get("paths", [])
            return http.Response(200, json=[by_p[x] for x in paths if x in by_p])
        if "/tree/" not in p:
            return None
        sub_t = p.split("/tree/", 1)[1]
        if sub_t == f"{sha_a}/empty":
            state.append(("new", sha_b, True))
            return http.Response(200, json=[])
        trees = {"main": [folder] if moved else [], sha: [_plain(a)]}
        trees[f"{sha}/d"] = [_plain(sub)]
        if sub_t in trees:
            return http.Response(200, json=trees[sub_t])
        return http.Response(404, headers={"X-Error-Code": "EntryNotFound"})

    http = hub(serve)
    client = HfClient("datasets", {"token": False}, catalog.cache)
    fs = client.fs.sync_fs

    def etags():
        rows = sync(get_loop(), lambda: _collect_hf_listing(client, "org/repo"))
        return [row.etag for row in rows]

    assert etags() == ["old"]
    assert fs.ls("datasets/org/repo@main") == []
    assert _list_hf(client, "org/repo@main/a.txt")[0].path == "org/repo@main/a.txt"
    with pytest.raises(FileNotFoundError):
        _list_hf(client, "org/repo@main/missing.txt")
    assert _list_hf(client, "org/repo@main/empty") == []
    assert etags() == ["new"]
    assert etags() == ["new"]
    file = client.get_file_info("org/repo/a.txt")
    assert (file.etag, file.version) == ("new", "new")
    assert _list_hf(client, "org/repo@main/d")[0].path == "org/repo@main/d/a.txt"
    assert fs.info("datasets/org/repo@main/d", expand_info=True)["type"] == "directory"


@pytest.mark.parametrize(
    "sub,reply,match",
    [
        ("", [_tree_entry("a.txt", "b1")], r"b\.txt"),
        ("", [_tree_entry("a.txt", "b1"), _dir_entry("b.txt")], r"b\.txt"),
        ("/f.txt", [_tree_entry("f.txt", "b1")] * 2, r"f\.txt"),
        ("/f.txt", [_tree_entry("f.txt/ghost", "b1")], r"f\.txt/ghost"),
        ("/f.txt", [_dir_entry("f.txt")], r"f\.txt"),
    ],
)
def test_paths_info_bad_reply(catalog, hf_repositories, hub, sub, reply, match):
    sha, tree = "c" * 40, [_tree_entry("a.txt", "b"), _tree_entry("b.txt", "b")]
    c = _serve_pinned(hub, catalog, sha, tree, lambda h, _: h.Response(200, json=reply))
    with pytest.raises(RuntimeError, match=rf"{sha}.*{match}"):
        _list_hf(c, f"org/repo@{sha}{sub}")


def test_listing_without_a_root_tree_or_a_commit_raises(
    catalog, monkeypatch, hf_repositories, hub
):
    def serve(req):
        if "/tree/" in req.url.path:
            return http.Response(404, headers={"X-Error-Code": "EntryNotFound"})
        return None

    http = hub(serve)
    fs = HfClient("datasets", {"token": False}, catalog.cache).fs.sync_fs
    pinned = fs.resolve_path(f"datasets/org/repo@{'d' * 40}")
    with pytest.raises(EntryNotFoundError):
        fs.list_repo_files(pinned)
    monkeypatch.setattr(
        fs._api, "repo_info", Mock(return_value=SimpleNamespace(sha=None))
    )
    with pytest.raises(RuntimeError, match="No sha"):
        fs.list_repo_files(replace(pinned, revision="main"))


@pytest.mark.parametrize(
    "hdrs,always,want",
    [
        ({"RateLimit": '"api";r=0;t=55'}, False, (2, 55.0, 55.0)),
        ("date", False, (2, 15, 32)),
        ({"Retry-After": "300"}, True, (1, 0.0, 0.0)),
        ({"RateLimit": '"api";r=0;t=5', "Retry-After": "120"}, True, (1, 0.0, 0.0)),
        ({"RateLimit": '"api";r=0;t=120', "Retry-After": "5"}, True, (1, 0.0, 0.0)),
        ({"Retry-After": "2"}, True, (4, 2.0, 2.0)),
    ],
)
def test_paths_info_429(catalog, monkeypatch, hf_repositories, hub, hdrs, always, want):
    sha, sleeps, entry = "e" * 40, [], _tree_entry("a.txt", "b1", "e" * 40)
    if hdrs == "date":
        hdrs = {"Retry-After": formatdate(time.time() + 30, usegmt=True)}
    monkeypatch.setattr(time, "sleep", sleeps.append)
    res = iter([429] * 4 if always else [429, 200, 0, 0])

    def reply(h, _):
        code = next(res)
        return h.Response(code, headers=hdrs, json=None if code == 429 else [entry])

    c = _serve_pinned(hub, catalog, sha, [entry], reply)
    if always:
        with pytest.raises(HfHubHTTPError):
            _list_hf(c, f"org/repo@{sha}")
    else:
        assert len(_list_hf(c, f"org/repo@{sha}")) == 1
    assert 4 - len(list(res)) == want[0] and len(sleeps) == want[0] - 1
    assert all(want[1] <= s <= want[2] for s in sleeps)


def test_paths_info_429_budget_counts_request_time(
    catalog, monkeypatch, hf_repositories, hub
):
    sha, clock, starts = "e" * 40, [0.0], []
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))

    def reply(h, _):
        starts.append(clock[0])
        clock[0] += 10
        return h.Response(429, headers={"Retry-After": "20"})

    entry = _tree_entry("a.txt", "b1", sha)
    c = _serve_pinned(hub, catalog, sha, [entry], reply)
    with pytest.raises(HfHubHTTPError):
        _list_hf(c, f"org/repo@{sha}")
    assert starts == [0.0, 30.0, 60.0]


def test_paths_info_workers_and_auth(catalog, monkeypatch, hf_repositories, hub):
    sha, deny, sem = "f" * 40, False, threading.Semaphore(1)
    entries = {f"f{i:02d}": _tree_entry(f"f{i:02d}", f"b{i}", sha) for i in range(60)}

    def on_post(h, paths):
        if deny:
            return h.Response(403, headers={"X-Error-Code": "GatedRepo"})
        assert sem.acquire(blocking=False)
        time.sleep(0.02)
        sem.release()
        return h.Response(200, json=[entries[p] for p in paths])

    c = _serve_pinned(hub, catalog, sha, entries.values(), on_post)
    fs = c.fs.sync_fs
    fs.storage_options["max_workers"] = 1
    monkeypatch.delattr(fs, "max_workers", raising=False)
    assert len(_list_hf(c, f"org/repo@{sha}")) == 60
    deny, fs.storage_options["max_workers"] = True, 4
    with pytest.raises(PermissionError) as exc:
        _list_hf(c, f"org/repo@{sha}")
    assert isinstance(exc.value, HfHubHTTPError)


def test_a_cancelled_listing_frees_its_thread(catalog, monkeypatch, hf_repositories):
    client = HfClient("datasets", {"token": False}, catalog.cache)
    first, done = threading.Event(), threading.Event()

    def list_pages(prefix, emit, stop):
        try:
            emit([1])
            first.set()
            emit([2])  # waits on the full queue nobody reads
        finally:
            done.set()

    monkeypatch.setattr(client, "_list", list_pages)

    async def cancel_while_the_queue_is_full():
        queue = asyncio.Queue(1)
        task = asyncio.create_task(client._fetch_default("", queue))
        await asyncio.to_thread(first.wait)
        await asyncio.sleep(0.2)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    sync(get_loop(), cancel_while_the_queue_is_full)
    assert done.wait(5)


@pytest.mark.skipif(
    not hasattr(HfApi, "list_bucket_tree"), reason="the SDK has no buckets"
)
def test_recursive_listing_bucket_preserves_xet_hash_and_mtime_and_skips_siblings(
    catalog, monkeypatch, hf_repositories
):
    client = HfClient("buckets", {"token": False}, catalog.cache)
    fs = client.fs.sync_fs
    monkeypatch.setattr(
        hf_file_system.HfFileSystem,
        "_bucket_exists",
        lambda self, bid: (True, None),
        raising=False,
    )
    bucket_file_cls = getattr(hf_file_system, "BucketFile", SimpleNamespace)

    def fake_bucket_tree(bucket_id, prefix=None, recursive=False, **kwargs):
        yield bucket_file_cls(
            type="file",
            path="logs/a.parquet",
            size=100,
            xetHash="xet-abc",
            uploadedAt="2025-02-03T00:00:00.000Z",
        )
        yield bucket_file_cls(
            type="file",
            path="logs_old/b.parquet",
            size=200,
            xetHash="xet-sibling",
            uploadedAt="2025-02-03T00:00:00.000Z",
        )

    monkeypatch.setattr(fs._api, "list_bucket_tree", fake_bucket_tree)
    rows = sync(get_loop(), lambda: _collect_hf_listing(client, "org/bucket/logs"))
    date = datetime(2025, 2, 3, tzinfo=UTC)
    assert [(r.path, r.size, r.etag, r.version, r.last_modified) for r in rows] == [
        ("org/bucket/logs/a.parquet", 100, "xet-abc", "", date)
    ]


def test_recursive_listing_streams_pages_and_stops_on_cancel(
    catalog, monkeypatch, hf_repositories
):
    client = HfClient("datasets", {"token": False}, catalog.cache)
    client.LIST_PAGE_SIZE = 1
    fs = client.fs.sync_fs
    date = datetime(2024, 10, 12, tzinfo=UTC)
    commit = SimpleNamespace(oid="c1", date=date)
    monkeypatch.setattr(
        fs,
        "list_repo_files",
        lambda *a, **kw: {
            "datasets/org/repo/a.txt": {
                "size": 1,
                "blob_id": "b1",
                "last_commit": commit,
            },
            "datasets/org/repo/b.txt": {
                "size": 2,
                "blob_id": "b2",
                "last_commit": commit,
            },
            "datasets/org/repo/c.txt": {
                "size": 3,
                "blob_id": "b3",
                "last_commit": commit,
            },
        },
    )

    async def collect_pages():
        return [[row.path for row in page] async for page in client.scandir("org/repo")]

    assert sync(get_loop(), collect_pages) == [
        ["org/repo/a.txt"],
        ["org/repo/b.txt"],
        ["org/repo/c.txt"],
    ]

    async def cancel_after_first_page():
        seen = []
        async with aclosing(client.scandir("org/repo")) as gen:
            async for page in gen:
                seen.append([row.path for row in page])
                break
        return seen

    assert sync(get_loop(), cancel_after_first_page) == [["org/repo/a.txt"]]


def test_recursive_listing_requires_last_commit(catalog, monkeypatch, hf_repositories):
    repo_client = HfClient("datasets", {"token": False}, catalog.cache)
    monkeypatch.setattr(
        repo_client.fs.sync_fs,
        "list_repo_files",
        lambda *args, **kwargs: {
            "datasets/org/repo/a.txt": {"size": 4, "last_commit": None}
        },
    )
    with pytest.raises(RuntimeError, match="without last_commit"):
        sync(get_loop(), lambda: _collect_hf_listing(repo_client, "org/repo"))


def test_get_file_info_requests_expanded_info():
    cache = Mock(spec=Cache)
    client = HfClient("datasets/org/repo", {}, cache)
    commit_date = datetime(2024, 10, 12, 7, 28, tzinfo=UTC)
    client._fs = Mock()
    client._fs._info = AsyncMock(
        return_value={
            "size": 1024,
            "blob_id": "abc123",
            "last_commit": SimpleNamespace(oid="commit123", date=commit_date),
        }
    )

    file = client.get_file_info("path/to/file.parquet")

    client._fs._info.assert_awaited_once_with(
        "hf://datasets/org/repo/path/to/file.parquet", expand_info=True
    )
    assert file.version == "commit123"
    assert file.last_modified == commit_date


def test_upload_requests_expanded_info_for_returned_file():
    cache = Mock(spec=Cache)
    client = HfClient("datasets/org/repo", {}, cache)
    commit_date = datetime(2024, 10, 12, 7, 28, tzinfo=UTC)
    client._fs = Mock()
    client._fs.info.return_value = {
        "size": 4,
        "blob_id": "abc123",
        "last_commit": SimpleNamespace(oid="commit123", date=commit_date),
    }

    file = client.upload(b"data", "path/to/file.parquet")

    client._fs.makedirs.assert_called_once_with(
        "hf://datasets/org/repo/path/to", exist_ok=True
    )
    client._fs.pipe_file.assert_called_once_with(
        "hf://datasets/org/repo/path/to/file.parquet", b"data"
    )
    client._fs.info.assert_called_once_with(
        "hf://datasets/org/repo/path/to/file.parquet", expand_info=True
    )
    assert file.version == "commit123"
    assert file.last_modified == commit_date


@pytest.fixture
def hf_archive_client(catalog, monkeypatch, small_tar_member_data):
    _, raw = small_tar_member_data
    client = HfClient("datasets/fictional/fixture", {"token": False}, catalog.cache)
    fs = client.fs.sync_fs
    resolved_path_type = getattr(
        hf_file_system,
        "HfFileSystemResolvedRepositoryPath",
        hf_file_system.HfFileSystemResolvedPath,
    )
    monkeypatch.setattr(
        fs,
        "resolve_path",
        lambda *a, **kw: resolved_path_type(
            repo_type="dataset",
            repo_id="fictional/fixture",
            revision="main",
            path_in_repo="archive.tar",
        ),
    )
    monkeypatch.setattr(fs, "info", lambda *a, **kw: {"size": len(raw), "type": "file"})
    return client


def test_tar_member_huggingface_read_ahead(
    hf_archive_client,
    small_tar_member_data,
    small_tar_member,
    tar_member_range_requests,
):
    data, _ = small_tar_member_data
    member = small_tar_member(hf_archive_client)
    requests = tar_member_range_requests(HfFileSystemFile)

    with member.open() as stream:
        assert stream.read() == data
        assert stream.read() == b""

    assert all(isinstance(file, HfFileSystemFile) for file, _, _ in requests)
    fetched = sum(end - start for _, start, end in requests)
    assert len(data) <= fetched <= 2 * len(data)


def test_open_object_huggingface_block_size_zero_reads_only_asked_bytes(
    hf_archive_client, small_tar_member_data, tar_member_range_requests
):
    _, raw = small_tar_member_data
    requests = tar_member_range_requests(HfFileSystemFile)
    file = File(source=hf_archive_client.uri, path="archive.tar", size=len(raw))

    with hf_archive_client.open_object(file, use_cache=False, block_size=0) as f:
        f.seek(len(raw) - 10)
        assert f.read(5) == raw[-10:-5]

    assert [(start, end) for _, start, end in requests] == [
        (len(raw) - 10, len(raw) - 5)
    ]


@pytest.mark.parametrize("revision", ["c1", None])
def test_cache_fill_with_branch_uri_downloads_selected_revision(
    catalog, monkeypatch, hf_repositories, revision
):
    client = HfClient("datasets", {"token": False}, catalog.cache)
    monkeypatch.setattr(client.fs, "_info", AsyncMock(return_value={"size": 4}))
    monkeypatch.setattr(
        client.fs.sync_fs, "info", lambda *a, **kw: {"size": 4, "type": "file"}
    )
    urls = []

    def download(url, temp_file, **kwargs):
        urls.append(url)
        temp_file.write(b"data")

    monkeypatch.setattr(hf_file_system, "http_get", download)
    file = File(
        source=client.uri, path="org/repo@main/a.txt", size=4, version=revision or ""
    )

    client.put_in_cache(file)

    assert [url.split("/resolve/")[1] for url in urls] == [
        f"{revision or 'main'}/a.txt"
    ]
    with client.open_object(file) as stream:
        assert stream.read() == b"data"


@pytest.fixture
def hf_revision_bytes(hub):
    """Hub file URLs serve each revision its own bytes; returns them and the
    revisions asked for."""
    data = {"main": b"branch bytes", "a" * 40: b"commit bytes"}
    asked = []

    def serve(request):
        if "/resolve/" not in request.url.path:
            return None
        revision = unquote(request.url.path.split("/resolve/")[1].split("/")[0])
        asked.append(revision)
        body = data[revision]
        if ranged := request.headers.get("range"):
            start, _, end = ranged.removeprefix("bytes=").partition("-")
            return http.Response(206, content=body[int(start) : int(end) + 1])
        return http.Response(200, content=body)

    http = hub(serve)
    return data, asked


@pytest.mark.parametrize("block_size", [None, 0])
@pytest.mark.parametrize("path", ["org/repo@main/a.txt", "org/repo/a.txt"])
def test_open_reads_the_listed_commit(
    catalog, monkeypatch, hf_repositories, hf_revision_bytes, block_size, path
):
    data, asked = hf_revision_bytes
    commit = "a" * 40
    client = HfClient("datasets", {"token": False}, catalog.cache)
    size = len(data[commit])
    info = {"size": size, "type": "file"}
    monkeypatch.setattr(client.fs, "_info", AsyncMock(return_value=info))
    monkeypatch.setattr(client.fs.sync_fs, "info", lambda *a, **kw: info)
    file = File(source=client.uri, path=path, size=size, version=commit)

    with client.open_object(file, use_cache=False, block_size=block_size) as stream:
        assert stream.read() == data[commit]
    assert set(asked) == {commit}


@pytest.mark.parametrize("prefix", ["datasets/org/", "org/"])
@pytest.mark.parametrize(
    "path",
    [
        "repo@main/a.tar",
        "repo@refs/pr/1/a.tar",
        "repo@refs%2Fpr%2F1/a.tar",
        "repo@v1/a.tar",
        "repo/a.tar",
    ],
)
def test_resolve_path_pins_any_uri_revision(catalog, hf_repositories, prefix, path):
    fs = HfClient("datasets", {"token": False}, catalog.cache).fs.sync_fs
    resolved = fs.resolve_path(f"{prefix}{path}", revision="c1")
    assert (resolved.repo_id, resolved.revision, resolved.path_in_repo) == (
        "org/repo",
        "c1",
        "a.tar",
    )


@pytest.mark.parametrize(
    "path,revision,expected",
    [
        ("datasets/org/repo@main/a@b.txt", None, ("main", "a@b.txt")),
        ("datasets/org/repo@main/a@b.txt", "c1", ("c1", "a@b.txt")),
        ("datasets/org/repo/a@b.txt", "c1", ("c1", "a@b.txt")),
        ("datasets/org/repo/@file.txt", "c1", ("c1", "@file.txt")),
    ],
)
def test_resolve_path_keeps_at_sign_in_file_name(
    catalog, hf_repositories, path, revision, expected
):
    fs = HfClient("datasets", {"token": False}, catalog.cache).fs.sync_fs
    resolved = fs.resolve_path(path, revision=revision)
    assert (resolved.revision, resolved.path_in_repo) == expected


@pytest.mark.parametrize(
    "path,expected",
    [
        ("datasets/org/repo@main/a@b.txt", "a@b.txt"),
        ("datasets/org/repo/a@b.txt", "a@b.txt"),
        ("datasets/org/repo@refs/pr/1/a.txt", "a.txt"),
        ("org/repo/a.txt", "a.txt"),
        ("datasets/org/repo/@a.txt", "@a.txt"),
    ],
)
def test_pinned_paths_without_sdk_uri_parser(
    catalog, monkeypatch, hf_repositories, path, expected
):
    orig_parse = getattr(hf_file_system, "parse_hf_uri", None)
    orig_resolve = hf_file_system.HfFileSystem.resolve_path

    def resolve_without_sdk_parser(self, path, revision=None):
        monkeypatch.setattr(hf_file_system, "parse_hf_uri", orig_parse, raising=False)
        try:
            return orig_resolve(self, path, revision=revision)
        finally:
            monkeypatch.setattr(hf_file_system, "parse_hf_uri", None, raising=False)

    monkeypatch.setattr(hf_file_system, "parse_hf_uri", None, raising=False)
    monkeypatch.setattr(
        hf_file_system.HfFileSystem, "resolve_path", resolve_without_sdk_parser
    )
    fs = HfClient("datasets", {"token": False}, catalog.cache).fs.sync_fs
    resolved = fs.resolve_path(path, revision="c1")
    assert (resolved.repo_id, resolved.revision, resolved.path_in_repo) == (
        "org/repo",
        "c1",
        expected,
    )


@pytest.mark.parametrize(
    "path,revision,expected",
    [
        ("gpt2@main/config.json", "c1", "config.json"),
        ("gpt2/config@v1.json", "c1", "config@v1.json"),
        ("gpt2@refs/pr/1/config@v1.json", "c1", "config@v1.json"),
        ("gpt2@refs%2Fpr%2F1/config.json", "c1", "config.json"),
        ("gpt2@main/config.json", "missing", None),
    ],
)
def test_resolve_short_repo_id_uses_sdk_rules(
    catalog, hf_repositories, path, revision, expected
):
    upstream = hf_file_system.HfFileSystem(token=False)
    try:
        upstream.resolve_path("gpt2@main/config.json")
    except (ValueError, FileNotFoundError):
        pytest.skip("This SDK no longer supports single-component repository IDs")
    fs = HfClient("models", {"token": False}, catalog.cache).fs.sync_fs
    if expected is None:
        with pytest.raises(FileNotFoundError):
            fs.resolve_path(path, revision=revision)
        return
    resolved = fs.resolve_path(path, revision=revision)
    assert (resolved.repo_id, resolved.revision, resolved.path_in_repo) == (
        "gpt2",
        "c1",
        expected,
    )


@pytest.mark.parametrize("revision", ["c1", "main"])
def test_cache_fill_directory_check_uses_pinned_commit(
    catalog, monkeypatch, hf_repositories, revision
):
    client = HfClient("datasets", {"token": False}, catalog.cache)
    fs = client.fs.sync_fs
    checks = []

    def info(path, **kwargs):
        resolved = fs.resolve_path(path, revision=kwargs.get("revision"))
        checks.append(resolved.revision)
        return {
            "size": 4,
            "type": "file" if resolved.revision == revision else "directory",
        }

    monkeypatch.setattr(fs, "info", info)
    monkeypatch.setattr(client.fs, "_info", AsyncMock(side_effect=info))
    monkeypatch.setattr(
        hf_file_system,
        "http_get",
        lambda url, temp_file, **kw: temp_file.write(b"data"),
    )
    file = File(
        source=client.uri,
        path="org/repo@moved-branch/a@b.txt",
        size=4,
        version=revision,
    )
    client.put_in_cache(file)
    with client.open_object(file) as stream:
        assert stream.read() == b"data"
    assert checks and set(checks) == {revision}


def test_pinned_missing_namespaced_repo_does_not_fall_back_to_short_repo(
    catalog, hf_repositories
):
    fs = HfClient("models", {"token": False}, catalog.cache).fs.sync_fs
    with pytest.raises(FileNotFoundError):
        fs.resolve_path("gpt2/missing@main/file.txt", revision="c1")


@pytest.mark.parametrize("path", ["org/repo/a.txt", "datasets/org/repo/a.txt"])
def test_unpinned_paths_use_sdk_repo_type(catalog, hf_repositories, path):
    client = HfClient("org", {"token": False}, catalog.cache)
    fs = client.fs.sync_fs
    resolved = fs.resolve_path(path)
    assert resolved.repo_id == "org/repo"
    assert resolved.path_in_repo == "a.txt"
    if not path.startswith("datasets/"):
        rel = client.rel_path(resolved.unresolve())
        client.validate_file_path(rel)
        assert rel == "repo/a.txt"


def test_special_ref_path_matches_sdk_parsing(catalog, hf_repositories):
    path = "datasets/org/repo@refs/convert/parquet-v2/a.parquet"
    expected = hf_file_system.HfFileSystem(token=False).resolve_path(path)
    fs = HfClient("datasets", {"token": False}, catalog.cache).fs.sync_fs
    resolved = fs.resolve_path(path, revision="c1")
    assert resolved.path_in_repo == expected.path_in_repo
    assert resolved.revision == "c1"


def test_pinned_commit_does_not_require_uri_branch(catalog, monkeypatch):
    calls = []

    def exists(self, repo_type, repo_id, revision):
        calls.append(revision)
        return revision == "c1", None

    monkeypatch.setattr(hf_file_system.HfFileSystem, "_repo_and_revision_exist", exists)
    fs = HfClient("datasets", {"token": False}, catalog.cache).fs.sync_fs
    resolved = fs.resolve_path("org/repo@deleted-branch/a@b.txt", revision="c1")
    assert resolved.revision == "c1"
    assert resolved.path_in_repo == "a@b.txt"
    assert calls and set(calls) == {"c1"}


def test_pinned_unchanged_check_reuses_sdk_directory_cache(
    catalog, monkeypatch, hf_repositories
):
    commit = "a" * 40
    client = HfClient("datasets", {"token": False}, catalog.cache)
    fs = client.fs.sync_fs
    fs.dircache[f"datasets/org/repo@{commit}"] = [
        {
            "name": f"datasets/org/repo@{commit}/a.txt",
            "size": 4,
            "type": "file",
            "last_commit": None,
        }
    ]
    fetch = Mock(
        side_effect=AssertionError("Cached size must not fetch expanded metadata")
    )
    monkeypatch.setattr(fs._api, "get_paths_info", fetch)
    file = File(
        source=client.uri,
        path="org/repo@main/a.txt",
        version=commit,
        etag="blob",
        size=4,
    )
    client.check_unchanged(file)
    fetch.assert_not_called()


@pytest.mark.parametrize(
    "client_name,path,version",
    [("datasets", "org/repo/a.txt", "main"), ("buckets", "org/bucket/a.txt", "")],
    ids=["branch", "bucket"],
)
def test_unchanged_check_of_a_mutable_file_asks_the_hub(
    catalog, monkeypatch, hf_repositories, client_name, path, version
):
    client = HfClient(client_name, {"token": False}, catalog.cache)
    fs = client.fs.sync_fs
    monkeypatch.setattr(
        hf_file_system.HfFileSystem,
        "_bucket_exists",
        lambda self, bid: (True, None),
        raising=False,
    )
    # a listing cached the file before it changed
    for parent in ("datasets/org/repo@main", "buckets/org/bucket"):
        fs.dircache[parent] = [
            {"name": f"{parent}/a.txt", "size": 4, "type": "file", "blob_id": "old"}
        ]
    repo = Mock(return_value=[RepoFile(path="a.txt", size=4, oid="new")])
    bucket = Mock(return_value=iter([SimpleNamespace(xet_hash="new")]))
    monkeypatch.setattr(fs._api, "get_paths_info", repo)
    monkeypatch.setattr(fs._api, "get_bucket_paths_info", bucket, raising=False)
    file = File(source=client.uri, path=path, version=version, etag="old", size=4)

    with pytest.raises(FileNotFoundError, match="etag was old, now new"):
        client.check_unchanged(file)
    if version:
        repo.assert_called_once_with(
            "org/repo", "a.txt", revision="main", repo_type="dataset"
        )
    else:
        bucket.assert_called_once_with("org/bucket", ["a.txt"])

    repo.return_value, bucket.return_value = [], iter([])  # deleted
    with pytest.raises(FileNotFoundError, match=r"a\.txt"):
        client.check_unchanged(file)


def test_a_file_at_a_commit_passes_the_unchanged_check_after_a_dataset_round_trip(
    test_session, monkeypatch, hf_repositories
):
    commit = "a" * 40
    client = HfClient("datasets", {"token": False}, test_session.catalog.cache)
    monkeypatch.setattr(client.fs, "_info", AsyncMock(return_value={"size": 4}))
    files = [
        File(source=client.uri, path="org/repo/a.txt", version=commit, **kwargs)
        for kwargs in [{}, {"etag": "blob"}, {"etag": "empty-blob", "size": 0}]
    ]
    dc.read_values(file=files, session=test_session).save("hf_files")
    # a dataset stores an omitted size as 0
    for file in [
        *files,
        *dc.read_dataset("hf_files", session=test_session).to_values("file"),
    ]:
        client.check_unchanged(file)

    # a tag can move, so its size is still checked when it was set
    client.check_unchanged(File(source=client.uri, path="org/repo/a.txt", version="v1"))
    with pytest.raises(FileNotFoundError, match="size was 0, now 4"):
        client.check_unchanged(
            File(source=client.uri, path="org/repo/a.txt", version="v1", size=0)
        )


def test_bucket_file_metadata(catalog):
    client = HfClient("buckets", {}, catalog.cache)
    date = datetime(2025, 1, 2, tzinfo=UTC)
    file = client.info_to_file(
        {"size": 12, "xet_hash": "xet-123", "uploaded_at": date},
        "org/bucket/file.bin",
    )
    assert (file.path, file.size, file.etag, file.version, file.last_modified) == (
        "org/bucket/file.bin",
        12,
        "xet-123",
        "",
        date,
    )


def test_bucket_paths_resolve_without_a_revision(catalog, monkeypatch):
    fs = HfClient("buckets", {"token": False}, catalog.cache).fs.sync_fs
    monkeypatch.setattr(
        hf_file_system.HfFileSystem,
        "_bucket_exists",
        lambda self, bid: (True, None),
        raising=False,
    )
    resolved = fs.resolve_path("buckets/org/bucket/file.bin", revision="c1")
    assert getattr(resolved, "bucket_id", getattr(resolved, "repo_id", None)) in {
        "org/bucket",
        "buckets/org",
    }


def test_anon_translates_to_token_false_and_credentials_detected():
    assert HfClient.has_explicit_credentials({"token": "hf_secret"})
    assert not HfClient.has_explicit_credentials({"anon": True})
    fs = HfClient.create_fs(anon=True)
    assert fs.sync_fs.token is False
    fs_override = HfClient.create_fs(anon=True, token="hf_secret")  # noqa: S106
    assert fs_override.sync_fs.token is False


def test_stream_file_close_releases_exit_stack(catalog, monkeypatch, hf_repositories):
    fs = HfClient("datasets", {"token": False}, catalog.cache).fs.sync_fs
    closed = Mock()

    @contextmanager
    def fake_stream(*args, **kwargs):
        try:
            yield SimpleNamespace(
                status_code=200,
                is_error=False,
                headers={"Content-Length": "4"},
                iter_bytes=lambda chunk_size=None: iter([b"data"]),
                iter_content=lambda chunk_size=None: iter([b"data"]),
                raise_for_status=lambda: None,
                close=Mock(),
            )
        finally:
            closed()

    monkeypatch.setattr(hf_file_system, "http_stream_backoff", fake_stream)
    monkeypatch.setattr(
        hf_file_system,
        "_get_file_length_from_http_response",
        lambda response: 4,
        raising=False,
    )
    with fs.open("datasets/org/repo@main/a.txt", "rb", block_size=0) as stream:
        assert stream.read() == b"data"
    closed.assert_called_once()


def _http_error(cls, status):
    request = httpx.Request("GET", "https://huggingface.co/api/datasets/org/repo")
    return cls(str(status), response=httpx.Response(status, request=request))


@pytest.mark.parametrize("status,denied", [(401, True), (403, True), (500, False)])
def test_auth_http_error_is_also_permission_error(catalog, monkeypatch, status, denied):
    fs = HfClient("datasets", {"token": False}, catalog.cache).fs.sync_fs
    error = _http_error(HfHubHTTPError, status)
    monkeypatch.setattr(
        hf_file_system.HfFileSystem, "resolve_path", Mock(side_effect=error)
    )
    with pytest.raises(HfHubHTTPError) as exc:
        fs.resolve_path("datasets/org/repo/a.txt")
    restored = pickle.loads(pickle.dumps(exc.value))  # noqa: S301
    assert isinstance(restored, HfHubHTTPError)
    assert isinstance(exc.value, PermissionError) is denied
    assert isinstance(restored, PermissionError) is denied


def test_gated_repo_the_sdk_reports_missing_is_a_permission_error(catalog, monkeypatch):
    fs = HfClient("datasets", {"token": False}, catalog.cache).fs.sync_fs
    error = _http_error(GatedRepoError, 403)
    monkeypatch.setattr(fs._api, "repo_info", Mock(side_effect=error))
    with pytest.raises(PermissionError) as exc:
        fs.resolve_path("datasets/org/gated/a.txt")
    restored = pickle.loads(pickle.dumps(exc.value))  # noqa: S301
    assert isinstance(restored, FileNotFoundError)
    assert isinstance(restored, PermissionError)


@pytest.mark.parametrize("block_size", [None, 0])
def test_reading_a_gated_file_raises_permission_error(
    catalog, monkeypatch, hf_repositories, hub, block_size
):
    def serve(request):
        if "/resolve/" in request.url.path:
            return http.Response(403, headers={"X-Error-Code": "GatedRepo"})
        return None

    http = hub(serve)
    client = HfClient("datasets", {"token": False}, catalog.cache)
    info = {"size": 4, "type": "file"}
    monkeypatch.setattr(client.fs, "_info", AsyncMock(return_value=info))
    monkeypatch.setattr(client.fs.sync_fs, "info", lambda *a, **kw: info)
    file = File(source=client.uri, path="org/repo/a.txt", size=4, version="a" * 40)

    # a ranged read: the SDK streams a whole-file read instead
    with (
        pytest.raises(PermissionError),
        client.open_object(file, use_cache=False, block_size=block_size) as stream,
    ):
        stream.read(2)


def test_a_stream_read_that_opens_the_response_raises_permission_error(
    catalog, monkeypatch, hf_repositories
):
    # huggingface_hub 0.x opens the stream in read(), without _open_connection()
    error = _http_error(HfHubHTTPError, 403)
    monkeypatch.setattr(HfFileSystemStreamFile, "read", Mock(side_effect=error))
    client = HfClient("datasets", {"token": False}, catalog.cache)
    info = {"size": 4, "type": "file"}
    monkeypatch.setattr(client.fs, "_info", AsyncMock(return_value=info))
    file = File(source=client.uri, path="org/repo/a.txt", size=4, version="a" * 40)

    with (
        pytest.raises(PermissionError),
        client.open_object(file, use_cache=False, block_size=0) as stream,
    ):
        stream.read()


def test_hf_filesystem_is_pickleable(catalog):
    fs = HfClient("datasets", {"token": False}, catalog.cache).fs.sync_fs
    restored = pickle.loads(pickle.dumps(fs))  # noqa: S301
    assert type(restored) is type(fs)
    assert restored.storage_options == fs.storage_options
