import asyncio
import base64
import gzip
import importlib
import json
import pickle
import posixpath
import re
import threading
import time
from contextlib import aclosing
from datetime import UTC, datetime
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock
from urllib.parse import parse_qs, unquote

import pytest
from fsspec.asyn import sync
from fsspec.callbacks import DEFAULT_CALLBACK, Callback
from huggingface_hub import hf_file_system
from huggingface_hub.errors import (
    EntryNotFoundError,
    GatedRepoError,
    HfHubHTTPError,
)
from huggingface_hub.hf_file_system import HfFileSystemFile
from huggingface_hub.utils import _http, get_session

from datachain.asyn import get_loop
from datachain.cache import Cache
from datachain.client.hf import HfClient
from datachain.client.hf_file_system import (
    HubListing,
    PinnedHfFileSystem,
    PinnedHfFileSystemFile,
)
from datachain.lib.file import File

if TYPE_CHECKING:
    from collections.abc import Callable

OLD, NEW = "a" * 40, "b" * 40
DATE = "2024-10-12T00:00:00.000Z"


class FakeHub:
    """The Hugging Face Hub behind the SDK's HTTP client. The repository
    org/repo, as a dataset or a model, holds files per commit, and its branches
    and tags name commits; the bucket org/bucket holds files. Other requests get
    a 404."""

    def __init__(self, http):
        self.http = http
        self.commits: dict[str, dict[str, bytes]] = {}
        self.refs: dict[str, str] = {}
        self.bucket: dict[str, bytes] = {}
        self.bucket_hashes: dict[str, str] = {}  # Xet hashes other than xet-<path>
        self.page_size: int | None = None  # of a tree listing
        self.last_commits = True  # whether expanded entries name their commit
        self._local = threading.local()  # per request, as requests run in parallel
        self.serve_file: Callable | None = None  # (request, body) -> Response
        # where the Hub redirects a file's read, formatted with its sha, path and
        # the redirect count; cdn.hf.co serves the sha's file, failing with the
        # next of cdn_errors (a status, or an exception to raise) if any
        self.redirect: str | None = None
        self.cdn_errors: list = []
        self.seen: list = []
        self.intercept: Callable | None = None  # request -> Response, or None
        self.requests: list[str] = []
        self.closed: list[str] = []

    @property
    def expand(self) -> bool:
        """Whether the current request expands entries."""
        return getattr(self._local, "expand", False)

    @expand.setter
    def expand(self, value: bool) -> None:
        self._local.expand = value

    def commit(self, sha: str, files: dict[str, bytes], *refs: str) -> None:
        self.commits[sha] = files
        self.refs.update(dict.fromkeys(refs, sha))

    def response(self, chunks, status: int = 200, headers: dict | None = None):
        """A response streaming ``chunks``, an iterable or a function returning
        one, that records its closing."""
        hub, base = self, self.http.SyncByteStream

        class Stream(base):  # type: ignore[valid-type,misc]
            def __iter__(self):
                yield from chunks() if callable(chunks) else chunks

            def close(self):
                hub.closed.append(status)

        return self.http.Response(status, headers=headers or {}, stream=Stream())

    def _sha(self, revision: str | None) -> str | None:
        revision = unquote(revision or "main")
        return revision if revision in self.commits else self.refs.get(revision)

    def _error(self, status: int, code: str = ""):
        return self.http.Response(status, headers={"X-Error-Code": code})

    def _last_commit(self, sha: str, path: str) -> str:
        last, previous = sha, None
        for commit, files in self.commits.items():
            if files.get(path) != previous:
                last, previous = commit, files.get(path)
            if commit == sha:
                break
        return last

    def _entries(self, files: dict[str, bytes], paths, sha: str = "") -> list[dict]:
        out = []
        for path in paths:
            if path in files:
                entry = {"type": "file", "path": path, "size": len(files[path])}
                if not sha:
                    xet = self.bucket_hashes.get(path, f"xet-{path}")
                    out.append(entry | {"xetHash": xet, "uploadedAt": DATE})
                    continue
                commit = self._last_commit(sha, path)
                entry["oid"] = f"blob-{commit[:4]}-{path}"
                if self.last_commits and self.expand:
                    entry["lastCommit"] = {"id": commit, "title": "", "date": DATE}
                out.append(entry)
            elif any(f.startswith(f"{path}/") for f in files):
                out.append({"type": "directory", "path": path, "oid": "tree"})
        return out

    def _tree(self, request, files: dict[str, bytes], folder: str, sha: str = ""):
        recursive = request.url.params.get("recursive") in ("true", "True")
        prefix, names = f"{folder}/" if folder else "", set[str]()
        if recursive and not sha:  # a bucket lists by key prefix, not by folder
            names = {f for f in files if f.startswith(folder)}
        for f in files:
            if f.startswith(prefix):
                parts = f[len(prefix) :].split("/")
                depth = len(parts) if recursive else 1
                names.update(prefix + "/".join(parts[: i + 1]) for i in range(depth))
        if folder and not names:  # a file, or nothing
            return self._error(404, "EntryNotFound")
        entries = self._entries(files, sorted(names), sha)
        start = int(request.url.params.get("cursor", 0))
        end = start + self.page_size if self.page_size else len(entries)
        headers = {}
        if end < len(entries):
            next_url = request.url.copy_merge_params({"cursor": end})
            headers["Link"] = f'<{next_url}>; rel="next"'
        return self.http.Response(200, json=entries[start:end], headers=headers)

    def _file(self, request, body: bytes | None, headers: dict):
        if body is None:
            return self._error(404, "EntryNotFound")
        if self.serve_file and (response := self.serve_file(request, body)):
            return response
        status = 200
        if ranged := request.headers.get("range"):
            start, _, end = ranged.removeprefix("bytes=").partition("-")
            stop = min(int(end) + 1, len(body)) if end else len(body)
            headers["Content-Range"] = f"bytes {start}-{stop - 1}/{len(body)}"
            body, status = body[int(start) : stop], 206
        headers["Content-Length"] = str(len(body))
        return self.response([body], status, headers)

    def _repo(self, request, path: str):  # noqa: PLR0911
        if m := re.fullmatch(
            r"/api/(?:datasets|models)/org/repo(?:/revision/(.+))?", path
        ):
            if (sha := self._sha(m[1])) is None:
                return self._error(404, "RevisionNotFound")
            return self.http.Response(200, json={"id": "org/repo", "sha": sha})
        if m := re.fullmatch(r"/api/(?:datasets|models)/org/repo/preupload/(.+)", path):
            files = json.loads(request.content)["files"]
            modes = [
                {"path": f["path"], "uploadMode": "regular", "shouldIgnore": False}
                for f in files
            ]
            return self.http.Response(200, json={"files": modes})
        if m := re.fullmatch(r"/api/(?:datasets|models)/org/repo/commit/(.+)", path):
            return self._commit(request, unquote(m[1]))
        api = r"/api/(?:datasets|models)/org/repo/(paths-info|tree)/([^/]+)/?(.*)"
        if m := re.fullmatch(api, path):
            if (sha := self._sha(m[2])) is None:
                return self._error(404, "RevisionNotFound")
            if m[1] == "tree":
                return self._tree(request, self.commits[sha], m[3], sha)
            paths = parse_qs(request.content.decode()).get("paths", [])
            return self.http.Response(
                200, json=self._entries(self.commits[sha], paths, sha)
            )
        if m := re.fullmatch(r"/(?:datasets/)?org/repo/resolve/([^/]+)/(.+)", path):
            if (sha := self._sha(m[1])) is None:
                return self._error(404, "RevisionNotFound")
            etag = f'"blob-{self._last_commit(sha, m[2])[:4]}-{m[2]}"'
            headers = {"X-Repo-Commit": sha, "ETag": etag}
            return self._file(request, self.commits.get(sha, {}).get(m[2]), headers)
        return None

    def _commit(self, request, branch: str):
        """A commit of regular (base64) files on top of ``branch``."""
        files = dict(self.commits.get(self._sha(branch) or "", {}))
        for line in request.content.splitlines():
            op = json.loads(line)
            if op["key"] == "file":
                files[op["value"]["path"]] = base64.b64decode(op["value"]["content"])
        sha = f"{len(self.commits):040x}"
        self.commit(sha, files, branch)
        url = f"https://huggingface.co/datasets/org/repo/commit/{sha}"
        return self.http.Response(200, json={"commitUrl": url, "commitOid": sha})

    def _bucket(self, request, path: str):
        if path == "/api/buckets/org/bucket":
            info = {"id": "org/bucket", "private": False, "createdAt": DATE}
            return self.http.Response(200, json=info | {"size": 0, "totalFiles": 0})
        if m := re.fullmatch(r"/api/buckets/org/bucket/tree/?(.*)", path):
            return self._tree(request, self.bucket, m[1])
        if path == "/api/buckets/org/bucket/paths-info":
            paths = json.loads(request.content or b"{}").get("paths", [])
            return self.http.Response(200, json=self._entries(self.bucket, paths))
        if m := re.fullmatch(r"/buckets/org/bucket/resolve/(.+)", path):
            return self._file(request, self.bucket.get(m[1]), {})
        return None

    def _cdn(self, request, path: str):
        sha, _, file = path.lstrip("/").partition("/")
        if self.cdn_errors and (error := self.cdn_errors.pop(0)) is not None:
            if isinstance(error, Exception):
                raise error
            if error != 200:
                return self.http.Response(error)
            return self.response([self.commits[sha][file]], 200)
        return self._file(request, self.commits.get(sha, {}).get(file), {})

    def __call__(self, request):
        path = unquote(request.url.path)
        # the Hub names a file's last commit only when asked to expand
        query = request.url.query + b"&" + request.content
        self.expand = "expand=true" in query.decode().lower()
        self.seen.append(request)
        if request.url.host == "cdn.hf.co":
            return self._cdn(request, path)
        self.requests.append(path)
        if self.intercept and (response := self.intercept(request)):
            return response
        resolve = re.fullmatch(r"/datasets/org/repo/resolve/([^/]+)/(.+)", path)
        if self.redirect and resolve and not request.url.query:
            self.redirects = getattr(self, "redirects", 0) + 1
            location = self.redirect.format(
                sha=self._sha(resolve[1]), path=resolve[2], n=self.redirects
            )
            return self.http.Response(302, headers={"Location": location})
        response = self._repo(request, path) or self._bucket(request, path)
        if response is None and re.match(
            r"/(api/)?(datasets|models|spaces|buckets)/", path
        ):
            return self._error(404, "RepoNotFound")
        return response


@pytest.fixture
def hub():
    """A FakeHub whose org/repo has a.txt at OLD and a newer a.txt at NEW,
    the head of main, served through the SDK's HTTP client factory."""
    http = importlib.import_module(type(get_session()).__module__.partition(".")[0])
    fake = FakeHub(http)
    fake.commit(OLD, {"a.txt": b"old!"})
    fake.commit(NEW, {"a.txt": b"newer!"}, "main")

    def respond(request):
        return fake(request) or http.Response(404)

    fake.client_options = {}
    _http.set_client_factory(
        lambda: http.Client(
            transport=http.MockTransport(respond),
            follow_redirects=True,
            **fake.client_options,
        )
    )
    yield fake
    _http.set_client_factory(_http.default_client_factory)
    PinnedHfFileSystem.clear_instance_cache()  # instances cache listings


@pytest.fixture
def client(catalog, hub):
    catalog.cache.clear()  # it outlives a test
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
        "datasets/org/repo/path", detail=True, expand_info=True, refresh=True
    )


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
        "hf://datasets/org/repo/path/to/file.parquet", expand_info=True, refresh=True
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
        "hf://datasets/org/repo/path/to/file.parquet", expand_info=True, refresh=True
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
    monkeypatch.setattr(fs, "commit_of", lambda resolved: "f" * 40)
    monkeypatch.setattr(fs, "size_at", lambda resolved, commit: len(raw))
    return client


def test_tar_member_huggingface_read_ahead(
    hf_archive_client,
    small_tar_member_data,
    small_tar_member,
    tar_member_range_requests,
):
    data, _ = small_tar_member_data
    member = small_tar_member(hf_archive_client)
    requests = tar_member_range_requests(PinnedHfFileSystemFile)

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
    requests = tar_member_range_requests(PinnedHfFileSystemFile)
    file = File(source=hf_archive_client.uri, path="archive.tar", size=len(raw))

    with hf_archive_client.open_object(file, use_cache=False, block_size=0) as f:
        f.seek(len(raw) - 10)
        assert f.read(5) == raw[-10:-5]

    assert [(start, end) for _, start, end in requests] == [
        (len(raw) - 10, len(raw) - 5)
    ]


@pytest.mark.parametrize("block_size", [None, 0])
@pytest.mark.parametrize("path", ["org/repo@main/a.txt", "org/repo/a.txt"])
@pytest.mark.parametrize("size", [4, 0])  # 0: unknown
def test_open_reads_the_listed_commit(client, hub, block_size, path, size):
    file = File(source=client.uri, path=path, size=size, version=OLD)

    with client.open_object(file, use_cache=False, block_size=block_size) as stream:
        assert stream.read() == b"old!"
    assert not [r for r in hub.requests if "main" in r]
    # a known size at a commit needs no metadata request
    metadata = [r for r in hub.requests if "/paths-info/" in r or "/tree/" in r]
    assert bool(metadata) == (not size)


@pytest.mark.parametrize("block_size", [None, 0])
def test_open_at_a_branch_reads_past_a_stale_size(client, hub, block_size):
    file = File(source=client.uri, path="org/repo/a.txt", size=1, version="main")

    with client.open_object(file, use_cache=False, block_size=block_size) as stream:
        assert stream.read(1) + stream.read() == b"newer!"


@pytest.mark.parametrize("version,data", [(OLD, b"old!"), ("", b"newer!")])
def test_cache_fill_downloads_the_file_at_one_commit(client, hub, version, data):
    file = File(source=client.uri, path="org/repo@main/a.txt", version=version)

    client.put_in_cache(file)

    with client.open_object(file) as stream:
        assert stream.read() == data
    # a branch is read at the commit it points to
    assert {r.split("/")[5] for r in hub.requests if "/resolve/" in r} == {
        version or NEW
    }


@pytest.mark.parametrize("version", [OLD, "main"])
def test_cache_fill_checks_the_path_at_its_version(client, hub, version):
    # at the URI's branch, the file's path is a directory
    hub.commit("c" * 40, {"a@b.txt/x": b"x"}, "moved")
    hub.commit(OLD, {"a@b.txt": b"data"})
    hub.commit(NEW, {"a@b.txt": b"data"}, "main")
    file = File(source=client.uri, path="org/repo@moved/a@b.txt", version=version)

    client.put_in_cache(file)

    with client.open_object(file) as stream:
        assert stream.read() == b"data"
    assert not [r for r in hub.requests if "moved" in r]


def test_a_file_whose_revision_is_gone_asks_for_a_new_listing(client, hub):
    file = File(source=client.uri, path="org/repo/a.txt", version="c" * 40, size=4)
    for read in (client.put_in_cache, partial(client.open_object, use_cache=False)):
        with pytest.raises(
            FileNotFoundError,
            match="^" + re.escape("hf://datasets/org/repo/a.txt is not"),
        ) as error:
            read(file)
        assert "hf://hf://" not in str(error.value)


def test_a_revision_gone_after_a_read_asks_for_a_new_listing(client, hub):
    file = File(source=client.uri, path="org/repo/a.txt", version=OLD, size=4)
    with client.open_object(file, use_cache=False) as stream:
        assert stream.read() == b"old!"
    del hub.commits[OLD]

    reads = [
        partial(_read_one, client, block_size=b, count=n)
        for b in (None, 0)
        for n in (1, -1)
    ]
    for read in (client.put_in_cache, *reads):
        with pytest.raises(FileNotFoundError, match="not available at revision"):
            read(file)


def _read_one(client, file, block_size=None, count=1):
    with client.open_object(file, use_cache=False, block_size=block_size) as stream:
        return stream.read(count)


@pytest.mark.parametrize("size", [0, 4])
def test_a_missing_file_without_a_version_is_just_missing(client, hub, size):
    file = File(source=client.uri, path="org/repo/missing.txt", size=size)
    for read in (client.put_in_cache, partial(_read_one, client)):
        with pytest.raises(FileNotFoundError) as error:
            read(file)
        assert "revision" not in str(error.value)


@pytest.mark.parametrize("version", ["", "main"])
def test_a_file_at_a_branch_is_read_past_its_listed_size(client, hub, version):
    file = File(source=client.uri, path="org/repo/a.txt", size=1, version=version)

    client.put_in_cache(file)

    with client.open_object(file) as stream:
        assert stream.read() == b"newer!"


def test_a_relisting_reads_the_hubs_current_tree(client, hub):
    async def versions():
        return [f.version async for page in client.scandir("org/repo") for f in page]

    assert sync(get_loop(), versions) == [NEW]
    hub.commit("c" * 40, {"a.txt": b"newest"}, "main")
    assert sync(get_loop(), versions) == ["c" * 40]
    file = client.get_file_info("org/repo/a.txt")
    assert (file.etag, file.version) == ("blob-cccc-a.txt", "c" * 40)


@pytest.mark.parametrize("version", [OLD, "main"])
def test_a_file_with_a_version_is_read_without_an_unchanged_check(client, hub, version):
    file = File(
        source=client.uri, path="org/repo/a.txt", version=version, etag="old", size=1
    )
    hub.requests.clear()

    client.check_unchanged(file)

    assert hub.requests == []


@pytest.mark.parametrize(
    "client_name,path,etag",
    [
        ("datasets", "org/repo/a.txt", "blob-bbbb-a.txt"),
        pytest.param("buckets", "org/bucket/a.txt", "xet-a.txt"),
        pytest.param("buckets/org/bucket", "a.txt", "xet-a.txt"),
    ],
    ids=["repo", "bucket", "bucket-uri"],
)
def test_a_file_without_a_version_is_checked_against_its_etag(
    catalog, hub, client_name, path, etag
):
    hub.bucket["a.txt"] = b"new!"
    client = HfClient(client_name, {"token": False}, catalog.cache)

    client.check_unchanged(File(source=client.uri, path=path, etag=etag))
    changed = File(source=client.uri, path=path, etag="old")
    for read in (client.check_unchanged, client.put_in_cache, client.open_object):
        with pytest.raises(
            FileNotFoundError, match=re.escape(f"etag was old, now {etag}")
        ):
            read(changed)


def test_a_listed_bucket_file_is_checked_against_its_current_hash(catalog, hub):
    hub.bucket["a.txt"] = b"old!"
    client = HfClient("buckets", {"token": False}, catalog.cache)

    async def files():
        return [f async for page in client.scandir("org/bucket") for f in page]

    [file] = sync(get_loop(), files)
    hub.bucket["a.txt"], hub.bucket_hashes["a.txt"] = b"new!", "xet-new"

    for read in (client.put_in_cache, client.open_object):
        with pytest.raises(FileNotFoundError, match="now xet-new"):
            read(file)


@pytest.mark.parametrize("prefix", ["datasets/org/", "org/"])
@pytest.mark.parametrize(
    "path",
    [
        "repo@main/a.tar",
        "repo@refs/pr/1/a.tar",
        "repo@refs%2Fpr%2F1/a.tar",
        "repo@v1/a.tar",
        "repo@deleted-branch/a.tar",
        "repo/a.tar",
    ],
)
def test_resolve_path_pins_any_uri_revision(client, hub, prefix, path):
    resolved = client.fs.sync_fs.resolve_path(f"{prefix}{path}", revision=OLD)

    assert (resolved.repo_id, resolved.revision, resolved.path_in_repo) == (
        "org/repo",
        OLD,
        "a.tar",
    )
    assert {r.rsplit("/", 1)[1] for r in hub.requests if "/revision/" in r} == {OLD}


@pytest.mark.parametrize(
    "path,revision,expected",
    [
        ("datasets/org/repo@main/a@b.txt", None, ("main", "a@b.txt")),
        ("datasets/org/repo@main/a@b.txt", OLD, (OLD, "a@b.txt")),
        ("datasets/org/repo/a@b.txt", OLD, (OLD, "a@b.txt")),
        ("datasets/org/repo/@file.txt", OLD, (OLD, "@file.txt")),
    ],
)
def test_resolve_path_keeps_at_sign_in_file_name(client, path, revision, expected):
    resolved = client.fs.sync_fs.resolve_path(path, revision=revision)
    assert (resolved.revision, resolved.path_in_repo) == expected


def test_pinned_missing_namespaced_repo_does_not_fall_back_to_short_repo(catalog, hub):
    fs = HfClient("models", {"token": False}, catalog.cache).fs.sync_fs
    with pytest.raises(FileNotFoundError):
        fs.resolve_path("gpt2/missing@main/file.txt", revision=OLD)
    assert not [r for r in hub.requests if r.startswith("/api/models/gpt2/revision/")]


@pytest.mark.parametrize("path", ["org/repo/a.txt", "datasets/org/repo/a.txt"])
def test_unpinned_paths_use_sdk_repo_type(catalog, hub, path):
    client = HfClient("org", {"token": False}, catalog.cache)
    resolved = client.fs.sync_fs.resolve_path(path)
    assert resolved.repo_id == "org/repo"
    assert resolved.path_in_repo == "a.txt"
    if not path.startswith("datasets/"):
        rel = client.rel_path(resolved.unresolve())
        client.validate_file_path(rel)
        assert rel == "repo/a.txt"


def test_special_ref_path_matches_sdk_parsing(client, hub):
    hub.refs["refs/convert/parquet-v2"] = hub.refs["refs/convert/parquet"] = NEW
    path = "datasets/org/repo@refs/convert/parquet-v2/a.parquet"
    expected = hf_file_system.HfFileSystem(token=False).resolve_path(path)
    resolved = client.fs.sync_fs.resolve_path(path, revision=OLD)
    assert resolved.path_in_repo == expected.path_in_repo
    assert resolved.revision == OLD


def _listing(client, prefix):
    async def pages():
        return [
            [(r.path, r.size, r.etag, r.version) for r in page]
            async for page in client.scandir(prefix)
        ]

    return sync(get_loop(), pages)


def _tree_requests(hub) -> int:
    return len([r for r in hub.requests if "/tree/" in r])


def test_recursive_listing_keeps_each_files_last_commit(client, hub):
    hub.commit(OLD, {"data/a.json": b"a", "data/deep/b.json": b"b"})
    hub.commit(NEW, {"data/a.json": b"a", "data/deep/b.json": b"new b"}, "main")

    assert _listing(client, "org/repo@main/data") == [
        [
            ("org/repo@main/data/a.json", 1, "blob-aaaa-data/a.json", OLD),
            ("org/repo@main/data/deep/b.json", 5, "blob-bbbb-data/deep/b.json", NEW),
        ]
    ]
    assert _tree_requests(hub) == 1  # one recursive request, not one per directory


@pytest.mark.parametrize("path", ["org/repo@main/a.txt", "org/repo@main/a.txt/"])
def test_listing_a_file_lists_nothing(client, hub, path):
    assert _listing(client, path) == []


@pytest.mark.parametrize("path", ["missing", "missing/sub"])
def test_recursive_listing_of_a_missing_path(client, hub, path):
    with pytest.raises(FileNotFoundError, match=f"repo@main/{path}$"):
        _listing(client, f"org/repo@main/{path}")


@pytest.mark.parametrize(
    "name,path,reason",
    [
        ("datasets", "org/nope", " (RepositoryNotFoundError)"),
        ("datasets", "org/repo@nope", " (RevisionNotFoundError)"),
        ("datasets", "org/repo@nope/sub", " (RevisionNotFoundError)"),
        ("buckets", "org/nope/logs", " (BucketNotFoundError)"),
    ],
)
def test_listing_a_missing_repo_revision_or_bucket(catalog, hub, name, path, reason):
    client = HfClient(name, {"token": False}, catalog.cache)
    with pytest.raises(FileNotFoundError, match=re.escape(f"{name}/{path}{reason}")):
        _listing(client, path)


@pytest.mark.parametrize("endpoint", ["/revision/", "/tree/", "/paths-info/"])
def test_listing_a_gated_repository_raises_gated_repo_error(client, hub, endpoint):
    hub.intercept = lambda request: (
        hub._error(401, "GatedRepo") if endpoint in request.url.path else None
    )
    with pytest.raises(GatedRepoError):
        _listing(client, "org/repo")


def test_missing_and_file_probes_use_pinned_commit(catalog, client, hub):
    hub.commit(OLD, {}, "main")

    def add_at_new(request):
        if "/tree/" in request.url.path:
            hub.commit(NEW, {"data/a.txt": b"x"}, "main")

    hub.intercept = add_at_new
    with pytest.raises(FileNotFoundError):
        _listing(client, "org/repo@main/data")
    assert f"/api/datasets/org/repo/paths-info/{OLD}" in hub.requests
    assert "/api/datasets/org/repo/paths-info/main" not in hub.requests

    hub.requests.clear()
    hub.commit(OLD, {"a.txt": b"old"}, "main")

    def delete_at_new(request):
        if "/tree/" in request.url.path:
            hub.commit(NEW, {}, "main")

    hub.intercept = delete_at_new
    assert _listing(client, "org/repo@main/a.txt") == []
    assert f"/api/datasets/org/repo/paths-info/{OLD}" in hub.requests

    hub.intercept = None
    bucket_client = HfClient("buckets", {"token": False}, catalog.cache)
    with pytest.raises(FileNotFoundError):
        _listing(bucket_client, "org/bucket/missing")


@pytest.mark.parametrize(
    "name,path", [("datasets", "org/repo"), ("buckets", "org/bucket")]
)
def test_root_tree_entry_not_found_raises_file_not_found(catalog, hub, name, path):
    client = HfClient(name, {"token": False}, catalog.cache)
    hub.intercept = lambda request: (
        hub._error(404, "EntryNotFound")
        if "/tree/" in request.url.path or request.url.path.endswith("/tree")
        else None
    )
    with pytest.raises(FileNotFoundError):
        _listing(client, path)


def test_a_listing_asks_for_the_commit_once(client, hub):
    assert _listing(client, "org/repo")
    assert len([r for r in hub.requests if _is_repo_info(r)]) == 1


def _paths_info(request) -> list[str] | None:
    if request.method == "POST" and "/paths-info/" in request.url.path:
        return parse_qs(request.content.decode())["paths"]
    return None


@pytest.mark.parametrize("revision", ["", f"@{NEW}"])
def test_a_large_tree_lists_one_commit_in_batches_of_paths(
    client, hub, monkeypatch, revision
):
    monkeypatch.setattr(HubListing, "PATHS", 50)
    files = {f"d{i % 3}/f{i:03}": bytes(i) for i in range(120)}
    first = dict(list(files.items())[:60])
    hub.commit(OLD, first)
    hub.commit(NEW, files, "main")
    hub.page_size = 60
    tree, batches = hub._tree, []

    def moving_main(request, *args):
        hub.commit("c" * 40, {}, "main")
        return tree(request, *args)

    def record(request):
        if (paths := _paths_info(request)) is not None:
            batches.append(paths)

    hub._tree = moving_main
    hub.intercept = record

    rows = [row for page in _listing(client, f"org/repo{revision}") for row in page]

    def last(path):
        return OLD if path in first else NEW

    assert sorted(rows) == [
        (f"org/repo{revision}/{p}", len(data), f"blob-{last(p)[:4]}-{p}", last(p))
        for p, data in sorted(files.items())
    ]
    assert sorted(p for batch in batches for p in batch) == sorted(files)
    assert max(map(len, batches)) <= 50
    assert _tree_requests(hub) > 1


def test_a_large_folder_is_expanded_in_few_requests(client, hub):
    hub.commit(NEW, {f"data/{i:04}.txt": b"x" for i in range(2000)}, "main")
    hub.page_size = 1000

    rows = [row for page in _listing(client, "org/repo") for row in page]

    assert len(rows) == 2000
    assert len([r for r in hub.requests if "/paths-info/" in r]) <= 5


def test_a_failed_later_tree_page_fails_the_listing(client, hub):
    hub.commit(NEW, {f"s{i:04}/data/f.bin": b"x" for i in range(600)}, "main")
    hub.page_size = 1000  # 600 files and 1,200 folders: 2 pages
    tree = hub._tree

    def second_page_missing(request, *args):
        if "cursor" in str(request.url):
            return hub._error(404, "EntryNotFound")
        return tree(request, *args)

    hub._tree = second_page_missing

    with pytest.raises(EntryNotFoundError):
        _listing(client, "org/repo")


def test_a_revision_with_slashes_is_quoted(client, hub):
    hub.commit("c" * 40, {"p.parquet": b"x"}, "refs/convert/parquet")
    raw: list[str] = []
    hub.intercept = lambda request: raw.append(request.url.raw_path.decode())

    rows = _listing(client, "org/repo@refs/convert/parquet")

    assert rows == [
        [
            (
                "org/repo@refs/convert/parquet/p.parquet",
                1,
                "blob-cccc-p.parquet",
                "c" * 40,
            )
        ]
    ]
    assert any("/revision/refs%2Fconvert%2Fparquet" in r for r in raw)


def test_an_incomplete_paths_info_reply_fails_the_listing(client, hub):
    hub.commit(OLD, {f"f{i:02}": b"x" for i in range(60)})
    edits = {
        "f00": [],
        "f01": [{"type": "directory", "path": "f01", "oid": "tree"}],
        "f02": [{"type": "file", "path": "f02", "size": 1, "oid": "x"}] * 2,
        "f03": [{"type": "file", "path": "f04", "size": 1, "oid": "x"}],
    }

    for path, edit in edits.items():

        def reply(request, path=path, edit=edit):
            if (paths := _paths_info(request)) is None:
                return None
            files = hub._entries(hub.commits[OLD], paths, OLD)
            files = [e for e in files if e["path"] != path] + edit
            return hub.http.Response(200, json=files)

        hub.intercept = reply
        with pytest.raises(RuntimeError, match=rf"{OLD} does not name the 60 files"):
            _listing(client, f"org/repo@{OLD}")


def _is_repo_info(path: str) -> bool:
    return bool(re.fullmatch(r"/api/datasets/org/repo(/revision/[^/]+)?", path))


def test_a_tree_at_a_commit_without_a_sha_fails(client, hub):
    hub.intercept = lambda request: (
        hub.http.Response(200, json={"id": "org/repo"})
        if _is_repo_info(request.url.path)
        else None
    )
    with pytest.raises(RuntimeError, match="No sha"):
        _listing(client, "org/repo")


def test_a_throttled_or_failing_paths_info_is_retried(client, hub, monkeypatch):
    hub.commit(NEW, {f"f{i:02}": b"x" for i in range(60)}, "main")
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    errors = [
        hub.http.Response(429, headers={"RateLimit": '"api";r=0;t=55'}),
        hub.http.Response(503),
    ]
    hub.intercept = lambda request: (
        errors.pop(0) if _paths_info(request) is not None and errors else None
    )

    rows = [row for page in _listing(client, "org/repo") for row in page]

    assert len(rows) == 60
    assert sleeps[0] == 56
    assert len(sleeps) == 2


def test_a_paused_listing_reads_a_bounded_number_of_pages(client, hub, monkeypatch):
    monkeypatch.setattr(HubListing, "PATHS", 50)
    hub.commit(NEW, {f"data/{i:05}.txt": b"x" for i in range(10_000)}, "main")
    hub.page_size = 50  # 200 pages
    paused = threading.Event()

    async def first_page():
        async with aclosing(client.scandir("org/repo/data")) as pages:
            async for _ in pages:
                await asyncio.sleep(0.5)  # the listing reads ahead meanwhile
                paused.set()
                return

    sync(get_loop(), first_page)

    assert paused.is_set()
    assert len([r for r in hub.requests if "/paths-info/" in r]) < 100


def test_recursive_listing_of_a_bucket_skips_siblings(catalog, hub):
    hub.bucket.update({"logs/a.parquet": b"a" * 100, "logs_old/b.parquet": b"b"})
    hub.bucket.update({f"logs_old/{i:03}": b"x" for i in range(500)})
    hub.page_size = 50
    client = HfClient("buckets", {"token": False}, catalog.cache)

    assert _listing(client, "org/bucket/logs") == [
        [("org/bucket/logs/a.parquet", 100, "xet-logs/a.parquet", "")]
    ]
    assert _tree_requests(hub) == 1


def test_recursive_listing_of_a_bucket_skips_folder_markers(catalog, hub):
    hub.bucket.update(
        {
            "logs/": b"",
            "logs/a.parquet": b"a",
            "logs/sub/": b"",
            "logs/sub/b.parquet": b"bb",
            "empty/": b"",
        }
    )
    client = HfClient("buckets", {"token": False}, catalog.cache)

    assert _listing(client, "org/bucket/logs") == [
        [
            ("org/bucket/logs/a.parquet", 1, "xet-logs/a.parquet", ""),
            ("org/bucket/logs/sub/b.parquet", 2, "xet-logs/sub/b.parquet", ""),
        ]
    ]
    assert _listing(client, "org/bucket/empty") == []


def test_recursive_listing_with_dot_segment_prefix_preserves_canonical_path(
    catalog, client, hub
):
    hub.commit(NEW, {"a/b/c.txt": b"c", "other/d.txt": b"d"}, "main")
    tree = hub._tree

    def normalized_tree(request, files, folder, sha=""):
        if sha and folder:
            norm = posixpath.normpath(folder)
            folder = "" if norm == "." else norm
        return tree(request, files, folder, sha)

    hub._tree = normalized_tree

    assert _listing(client, "org/repo/a/./b") == [
        [("org/repo/a/b/c.txt", 1, "blob-bbbb-a/b/c.txt", NEW)]
    ]
    scoped = HfClient("datasets/org/repo/a", {"token": False}, catalog.cache)
    assert _listing(scoped, "../other") == []

    dot_scoped = HfClient.from_source(
        "hf://datasets/org/repo/a/./b", catalog.cache, token=False
    )
    assert _listing(dot_scoped, "") == [[("c.txt", 1, "blob-bbbb-a/b/c.txt", NEW)]]


def test_scoped_client_at_dot_root_lists_files(catalog, hub):
    scoped = HfClient.from_source(
        "hf://datasets/org/repo/.", catalog.cache, token=False
    )
    assert _listing(scoped, "") == [[("a.txt", 6, "blob-bbbb-a.txt", NEW)]]


@pytest.mark.parametrize("hold_on", ["/revision/", "/tree/"])
def test_closing_listing_during_initial_fetch_stops_further_tree_gets(
    client, hub, monkeypatch, hold_on
):
    hub.commit(NEW, {"a/b/c/d/e/f/g/h/i.txt": b"x"}, "main")
    hub.page_size = 1
    in_flight, release, worker_done = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    closed = threading.Event()
    after_close: list[str] = []

    to_thread = asyncio.to_thread

    async def tracked_to_thread(func, *args, **kwargs):
        def run():
            try:
                return func(*args, **kwargs)
            finally:
                worker_done.set()

        return await to_thread(run)

    monkeypatch.setattr(asyncio, "to_thread", tracked_to_thread)

    def intercept(request):
        if closed.is_set():
            after_close.append(str(request.url))
        if hold_on in request.url.path and not in_flight.is_set():
            in_flight.set()
            release.wait(5)

    hub.intercept = intercept

    async def cancel_and_close():
        pages = aiter(client.scandir("org/repo"))
        task = asyncio.create_task(anext(pages))
        await to_thread(in_flight.wait, 5)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await pages.aclose()
        closed.set()
        release.set()

    sync(get_loop(), cancel_and_close)
    assert worker_done.wait(5)
    assert after_close == []
    assert _tree_requests(hub) == (0 if hold_on == "/revision/" else 1)


def test_recursive_listing_streams_pages_and_stops_on_cancel(client, hub, monkeypatch):
    monkeypatch.setattr(HubListing, "PATHS", 1)
    hub.commit(NEW, {"a.txt": b"a", "b.txt": b"b", "c.txt": b"c"}, "main")
    paths = [[row[0] for row in page] for page in _listing(client, "org/repo")]
    assert paths == [["org/repo/a.txt"], ["org/repo/b.txt"], ["org/repo/c.txt"]]

    async def cancel_after_first_page():
        async with aclosing(client.scandir("org/repo")) as pages:
            async for page in pages:
                return [row.path for row in page]

    assert sync(get_loop(), cancel_after_first_page) == ["org/repo/a.txt"]


def test_a_413_halves_the_paths_sent(client, hub):
    hub.commit(NEW, {f"f{i:03}": b"x" for i in range(200)}, "main")
    sizes: list[int] = []

    def limit(request):
        if (paths := _paths_info(request)) is None:
            return None
        sizes.append(len(paths))
        return hub.http.Response(413) if len(paths) > 100 else None

    hub.intercept = limit

    assert len([row for page in _listing(client, "org/repo") for row in page]) == 200
    assert sizes == [200, 100, 100]


@pytest.mark.parametrize("status", [403, 413])
def test_paths_info_propagates_non_413_and_single_path_413_errors(client, hub, status):
    hub.intercept = lambda request: (
        hub.http.Response(status) if _paths_info(request) is not None else None
    )

    with pytest.raises(HfHubHTTPError) as exc:
        _listing(client, "org/repo")
    assert exc.value.response.status_code == status


def test_pending_expand_tasks_are_cleaned_up_on_error(client, hub, monkeypatch):
    monkeypatch.setattr(HubListing, "PATHS", 1)
    hub.commit(NEW, {f"f{i}.txt": b"x" for i in range(6)}, "main")
    hub.intercept = lambda request: (
        hub.http.Response(403) if _paths_info(request) is not None else None
    )
    unretrieved: list[dict] = []
    loop = get_loop()
    orig_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, ctx: unretrieved.append(ctx))
    try:
        with pytest.raises(HfHubHTTPError):
            _listing(client, "org/repo")
    finally:
        loop.set_exception_handler(orig_handler)

    assert unretrieved == []


def test_model_and_repo_scoped_clients_list_and_resolve_rel_paths(catalog, hub):
    models_client = HfClient("models", {"token": False}, catalog.cache)
    assert models_client.rel_path("org/repo/a.txt") == "org/repo/a.txt"
    assert models_client.rel_path("models/org/repo/a.txt") == "org/repo/a.txt"

    async def nested_models():
        return [
            row.path
            async for page in models_client.scandir("org/repo", method="nested")
            for row in page
        ]

    assert sync(get_loop(), nested_models) == ["org/repo/a.txt"]

    scoped_models = HfClient("models/org/repo", {"token": False}, catalog.cache)
    assert scoped_models.rel_path("org/repo/a.txt") == "a.txt"

    short_model = HfClient("org", {"token": False}, catalog.cache)
    assert short_model.rel_path("models/org/repo/a.txt") == "repo/a.txt"
    assert _listing(short_model, "repo") == [
        [("repo/a.txt", 6, "blob-bbbb-a.txt", NEW)]
    ]

    scoped_dataset = HfClient("datasets/org/repo", {"token": False}, catalog.cache)
    assert _listing(scoped_dataset, "") == [[("a.txt", 6, "blob-bbbb-a.txt", NEW)]]


def test_a_nested_listing_lists_the_repository(client, hub):
    async def rows():
        return [
            row.path
            async for page in client.scandir("org/repo", method="nested")
            for row in page
        ]

    assert sync(get_loop(), rows) == ["org/repo/a.txt"]


def test_recursive_listing_rows_carry_source_and_commit_date(client, hub):
    async def rows():
        return [row async for page in client.scandir("org/repo") for row in page]

    [row] = sync(get_loop(), rows)

    assert row.source == "hf://datasets"
    assert row.last_modified == datetime(2024, 10, 12, tzinfo=UTC)


def test_listing_an_empty_repository(client, hub):
    hub.commit(NEW, {}, "main")
    assert _listing(client, "org/repo") == []


def test_listing_a_folder_with_an_at_sign_in_its_name(client, hub):
    hub.commit(NEW, {"a@b/c.txt": b"x"}, "main")
    assert _listing(client, "org/repo/a@b") == [
        [("org/repo/a@b/c.txt", 1, "blob-bbbb-a@b/c.txt", NEW)]
    ]


def test_recursive_listing_requires_last_commit(client, hub):
    hub.last_commits = False
    with pytest.raises(RuntimeError, match="without last_commit"):
        _listing(client, "org/repo")


def test_bucket_file_metadata(catalog):
    client = HfClient("buckets", {}, catalog.cache)
    date = datetime(2025, 1, 2, tzinfo=UTC)
    file = client.info_to_file(
        {"size": 12, "xet_hash": "xet-123", "mtime": date, "uploaded_at": DATE},
        "org/bucket/file.bin",
    )
    assert (file.path, file.size, file.etag, file.version, file.last_modified) == (
        "org/bucket/file.bin",
        12,
        "xet-123",
        "",
        date,
    )


def test_bucket_paths_resolve_without_a_revision(catalog, hub):
    fs = HfClient("buckets", {"token": False}, catalog.cache).fs.sync_fs
    resolved = fs.resolve_path("buckets/org/bucket/file.bin", revision=OLD)
    assert resolved.bucket_id == "org/bucket"


def test_bucket_download_uses_the_filesystem(catalog, hub, mocker):
    hub.bucket["a.txt"] = b"bucket data"
    client = HfClient("buckets", {"token": False}, catalog.cache)
    file = File(source=client.uri, path="org/bucket/a.txt", size=11)
    get_file = mocker.spy(client.fs, "_get_file")
    client.put_in_cache(file, callback=Callback())
    get_file.assert_awaited_once()
    with client.open_object(file) as stream:
        assert stream.read() == b"bucket data"


def test_anon_translates_to_token_false_and_credentials_detected():
    assert HfClient.has_explicit_credentials({"token": "hf_secret"})
    assert not HfClient.has_explicit_credentials({"anon": True})
    fs = HfClient.create_fs(anon=True)
    assert fs.sync_fs.token is False
    fs_override = HfClient.create_fs(anon=True, token="hf_secret")  # noqa: S106
    assert fs_override.sync_fs.token is False


@pytest.mark.parametrize("count,data", [(-1, b"newer!"), (1, b"n")])
def test_stream_file_close_releases_the_response(client, hub, count, data):
    with client.fs.sync_fs.open(
        "datasets/org/repo@main/a.txt", "rb", block_size=0
    ) as f:
        assert f.read(count) == data
    assert hub.closed == [200]
    with pytest.raises(ValueError, match="closed file"):
        f.read(1)


def test_a_closed_buffered_file_reads_nothing(client, hub):
    file = File(source=client.uri, path="org/repo/a.txt", size=4, version=OLD)
    f = client.open_object(file, use_cache=False)
    f.close()
    with pytest.raises(ValueError, match="closed file"):
        f.read()


@pytest.mark.parametrize(
    "path,version",
    [("org/repo/a.txt", "main"), ("org/repo@main/a.txt", ""), ("org/repo/a.txt", "")],
)
def test_a_buffered_branch_read_stays_on_one_commit(client, hub, path, version):
    hub.commit(NEW, {"a.txt": b"newer!", "s.txt": b""}, "main")
    file = File(source=client.uri, path=path, size=-1, version=version)
    with client.open_object(file, use_cache=False, block_size=2) as f:
        first = f.read(2)
        hub.commit("c" * 40, {"a.txt": b"XXXXXXXXXX"}, "main")
        assert first + f.read() == b"newer!"
    assert not [r for r in hub.requests if "/tree/" in r]  # no folder listing


@pytest.mark.parametrize("block_size", [2, 0])
def test_a_read_at_a_commit_in_the_path_resolves_no_branch(client, hub, block_size):
    file = File(source=client.uri, path=f"org/repo@{OLD}/a.txt", size=-1)
    for _ in range(2):  # the SDK checks a revision once
        hub.requests.clear()
        with client.open_object(file, use_cache=False, block_size=block_size) as f:
            assert f.read() == b"old!"
    assert not [r for r in hub.requests if "/revision/" in r or "/tree/" in r]


@pytest.mark.parametrize("size", [6, -1])
def test_a_branch_download_looks_up_only_its_file(client, hub, size):
    hub.commit(
        NEW, {"a.txt": b"newer!", **{f"s{i}.txt": b"" for i in range(5)}}, "main"
    )
    file = File(source=client.uri, path="org/repo/a.txt", size=size, version="main")
    client.put_in_cache(file)
    assert [r for r in hub.requests if _is_repo_info(r)] == [
        "/api/datasets/org/repo/revision/main"
    ]
    assert not [r for r in hub.requests if "/tree/" in r]
    assert client.cache.contains(file)


def test_writing_a_file_commits_it(client, hub):
    with client.fs.sync_fs.open("datasets/org/repo/b.txt", "wb") as f:
        f.write(b"written")

    assert hub.commits[hub.refs["main"]] == {"a.txt": b"newer!", "b.txt": b"written"}
    with pytest.raises(NotImplementedError):  # the SDK's own modes stay
        client.fs.sync_fs.open("datasets/org/repo/b.txt", "ab")


@pytest.mark.parametrize("block_size", [None, 0])
@pytest.mark.parametrize(
    "path", ["org/repo@main/a.txt", "org/repo@v1/a.txt", "org/repo/a.txt"]
)
def test_open_file_url_uses_explicit_commit_without_folder_metadata(
    client, hub, path, block_size
):
    hub.requests.clear()
    with client.fs.sync_fs.open(
        f"datasets/{path}", "rb", block_size=block_size, revision=OLD, size=4
    ) as stream:
        assert stream.url() == (
            f"https://huggingface.co/datasets/org/repo/resolve/{OLD}/a.txt"
        )
    assert not [r for r in hub.requests if "/tree/" in r or "/paths-info/" in r]


def test_bucket_stream_url_is_the_sdks(catalog, hub):
    hub.bucket["file"] = b"data"
    fs = HfClient("buckets", {"token": False}, catalog.cache).fs.sync_fs
    with fs.open("buckets/org/bucket/file", "rb", block_size=0) as stream:
        assert stream.url() == fs.url("buckets/org/bucket/file")


@pytest.mark.parametrize(
    "read",
    [
        lambda c, f: c.put_in_cache(f),
        lambda c, f: c.open_object(f, use_cache=False).read(1),  # a range
        lambda c, f: c.open_object(f, use_cache=False, block_size=0).read(),
    ],
    ids=["cache", "open", "stream"],
)
def test_download_missing_file_raises_file_not_found(client, hub, read):
    file = File(source=client.uri, path="org/repo/missing.txt", size=4, version=OLD)
    with pytest.raises(FileNotFoundError):
        read(client, file)


def test_branch_download_retries_the_sha_lookup(client, hub, monkeypatch):
    hub.refs["refs/pr/1"] = NEW
    file = File(source=client.uri, path="org/repo/a.txt", size=6, version="refs/pr/1")
    requests = []
    statuses = iter([429, 503])
    monkeypatch.setattr(time, "sleep", lambda _: None)

    def throttle(request):
        if "/revision/" in request.url.path:
            requests.append(request.url.raw_path)
            if status := next(statuses, None):
                return hub.http.Response(status)

    hub.intercept = throttle
    client.put_in_cache(file)

    assert requests == [b"/api/datasets/org/repo/revision/refs%2Fpr%2F1?expand=sha"] * 3
    with client.open_object(file) as stream:
        assert stream.read() == b"newer!"


# an unlisted size is looked up before the download
@pytest.mark.parametrize("version", [OLD, "main"])
@pytest.mark.parametrize("length,size", [("8", 8), ("8", -1), (None, 8), (None, -1)])
def test_download_truncated_stream_raises_and_does_not_cache(
    client, hub, length, size, version
):
    hub.commit(OLD, {"a.txt": b"01234567"})
    hub.commit(NEW, {"a.txt": b"01234567"}, "main")
    headers = {"Content-Length": length} if length else {}
    hub.serve_file = lambda request, body: hub.response([body[:4]], headers=headers)
    file = File(source=client.uri, path="org/repo/a.txt", size=size, version=version)

    with pytest.raises(OSError, match="Expected 8 bytes"):
        client.put_in_cache(file)
    assert not client.cache.contains(file)


def _interrupted(first: bytes):
    def chunks():
        yield first
        raise RuntimeError("stream interrupted")

    return chunks


@pytest.mark.parametrize(
    "status,retry",
    [(200, b"01234567"), (206, b"4567"), (200, b"01")],
    ids=["full", "partial", "full-but-short"],
)
def test_download_retry_handles_full_200_and_partial_206(client, hub, status, retry):
    hub.commit(OLD, {"a.txt": b"01234567"})
    client.CHUNK_SIZE = 4
    ranges = []

    def serve(request, body):
        ranges.append(request.headers.get("range"))
        if len(ranges) == 1:
            return hub.response(_interrupted(b"0123"), headers={"Content-Length": "8"})
        # a short full body without a length: the resume skip finds the end
        headers = {} if retry == b"01" else {"Content-Length": str(len(retry))}
        return hub.response([retry], status, headers)

    hub.serve_file = serve
    file = File(source=client.uri, path="org/repo/a.txt", size=8, version=OLD)
    if retry == b"01":
        with pytest.raises(OSError, match="ended before byte 4"):
            client.put_in_cache(file)
        assert not client.cache.contains(file)
        return
    client.put_in_cache(file)
    with client.open_object(file) as f:
        assert f.read() == b"01234567"
    assert ranges == [None, "bytes=4-"]


def test_download_retry_of_another_full_length_raises(client, hub):
    hub.commit(OLD, {"a.txt": b"01234567"})
    client.CHUNK_SIZE = 4
    served = []

    def serve(request, body):
        served.append(request)
        if len(served) == 1:
            return hub.response(_interrupted(b"0123"), headers={"Content-Length": "8"})
        return hub.response([b"012345"], 200, {"Content-Length": "6"})

    hub.serve_file = serve
    file = File(source=client.uri, path="org/repo/a.txt", size=-1, version=OLD)

    with pytest.raises(OSError, match="8 bytes"):
        client.put_in_cache(file)
    assert not client.cache.contains(file)


def test_download_of_a_branch_file_resumes_on_one_commit(client, hub):
    hub.commit(OLD, {"a.txt": b"old!1111"}, "main")
    client.CHUNK_SIZE = 4
    served = []

    def serve(request, body):
        served.append(request.url.path)
        if len(served) == 1:  # main moves on while the commit is read
            hub.commit(NEW, {"a.txt": b"new!2222"}, "main")
            return hub.response(_interrupted(body[:4]), headers={"Content-Length": "8"})
        return None

    hub.serve_file = serve
    file = File(source=client.uri, path="org/repo/a.txt", size=8)

    client.put_in_cache(file)

    with client.open_object(file) as f:
        assert f.read() == b"old!1111"
    assert len(served) == 2
    assert all(f"/resolve/{OLD}/" in path for path in served)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancellations", [1, 2])
async def test_cancelled_download_waits_for_stream_cleanup(
    client, hub, tmp_path, cancellations
):
    hub.commit(OLD, {"a.txt": b"chunk1chunk2"})
    client.CHUNK_SIZE = 6
    started, release = threading.Event(), threading.Event()

    def chunks():
        started.set()
        assert release.wait(2)
        yield b"chunk1"
        yield b"chunk2"

    hub.serve_file = lambda request, body: hub.response(
        chunks, headers={"Content-Length": "12"}
    )
    dst = tmp_path / "out"
    task = asyncio.create_task(
        client.get_file("hf://datasets/org/repo/a.txt", str(dst), DEFAULT_CALLBACK, OLD)
    )
    try:
        assert await asyncio.to_thread(started.wait, 1)
        for _ in range(cancellations):
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert hub.closed
    assert dst.read_bytes() == b"chunk1"


RESOLVE_URL = f"https://huggingface.co/datasets/org/repo/resolve/{OLD}/a.parquet"
CDN = "https://cdn.hf.co/{sha}/{path}?n={n}"


@pytest.fixture
def ranged(catalog, hub):
    """A 16-byte file at OLD on a Hub that redirects reads to the CDN, and a
    client with a token to read it."""
    hub.commit(OLD, {"a.parquet": b"0123456789abcdef"})
    hub.redirect = CDN
    client = HfClient("datasets", {"token": "hf_secret"}, catalog.cache)
    file = File(source=client.uri, path="org/repo@main/a.parquet", size=16, version=OLD)
    return client, file


def _reads(hub):
    """The ranged requests sent: URL, range and authorization."""
    return [
        (str(r.url), r.headers["range"], r.headers.get("authorization"))
        for r in hub.seen
        if "range" in r.headers
    ]


def _read(client, file, count):
    # block_size=0: each read fetches only its bytes
    with client.open_object(file, use_cache=False, block_size=0) as stream:
        return [stream.read(4) for _ in range(count)]


AUTH = "Bearer hf_secret"


def test_range_reads_reuse_the_cdn_url_without_credentials(ranged, hub):
    client, file = ranged
    client.fs.sync_fs._api.headers = {"Cookie": "sso=hub"}
    assert _read(client, file, 2) == [b"0123", b"4567"]
    cdn = f"https://cdn.hf.co/{OLD}/a.parquet?n=1"
    assert _reads(hub) == [
        (RESOLVE_URL, "bytes=0-3", AUTH),
        (cdn, "bytes=0-3", None),
        (cdn, "bytes=4-7", None),
    ]
    assert [r.headers.get("cookie") for r in hub.seen if "range" in r.headers] == [
        "sso=hub",
        None,
        None,
    ]


@pytest.mark.parametrize(
    "redirect",
    [
        None,
        "https://huggingface.co/datasets/org/repo/resolve/{sha}/{path}?n={n}",
        "https://cdn.hf.co/{sha}/{path}?X-Xet-Signed-Range=bytes%3D0-3",
    ],
    ids=["none", "same-origin", "signed-range"],
)
def test_range_reads_go_to_the_hub_unless_the_url_can_be_reused(ranged, hub, redirect):
    client, file = ranged
    hub.redirect = redirect
    assert _read(client, file, 2) == [b"0123", b"4567"]
    assert [s for s in _reads(hub) if s[0] == RESOLVE_URL] == [
        (RESOLVE_URL, "bytes=0-3", AUTH),
        (RESOLVE_URL, "bytes=4-7", AUTH),
    ]


@pytest.mark.parametrize(
    "options",
    [
        {"auth": ("user", "pass")},
        {"headers": {"Authorization": "Bearer custom"}},
        {"headers": {"Cookie": "sso=hub"}},
        {"cookies": {"session": "cdn"}},
    ],
    ids=["auth", "authorization-header", "cookie-header", "redirect-with-cookie"],
)
def test_range_reads_never_reuse_a_url_when_the_session_has_credentials(
    ranged, hub, options
):
    from huggingface_hub import utils

    client, file = ranged
    hub.client_options.update(options)
    utils.close_session()
    assert _read(client, file, 2) == [b"0123", b"4567"]
    assert hub.redirects == 2


@pytest.mark.parametrize(
    "header,value", [("Authorization", "Bearer later"), ("Cookie", "sso=hub")]
)
def test_a_cdn_url_is_not_reused_once_the_session_has_credentials(
    ranged, hub, header, value
):
    client, file = ranged
    session = get_session()
    with client.open_object(file, use_cache=False, block_size=0) as stream:
        assert stream.read(4) == b"0123"
        session.headers[header] = value
        assert stream.read(4) == b"4567"
    assert [r.headers.get(header) for r in hub.seen if r.url.host == "cdn.hf.co"] == [
        None,
        None,
    ]
    assert hub.redirects == 2


def test_each_open_file_asks_the_hub_for_its_own_url(ranged, hub):
    client, file = ranged
    for _ in range(2):
        assert _read(client, file, 2) == [b"0123", b"4567"]
    cdn = [url[-1] for url, _, _ in _reads(hub) if "cdn" in url]
    assert cdn == ["1", "1", "2", "2"]


@pytest.mark.parametrize(
    "error", [403, 200, 416, 429, 503, "connect", "redirects"], ids=str
)
def test_a_cdn_url_failing_on_first_reuse_is_never_cached_again(ranged, hub, error):
    client, file = ranged
    if error == "connect":
        error = hub.http.ConnectError("the CDN is unreachable")
    elif error == "redirects":
        error = hub.http.TooManyRedirects("redirect loop")
    hub.cdn_errors = [None, error]
    assert _read(client, file, 3) == [b"0123", b"4567", b"89ab"]
    assert [s for s in _reads(hub) if s[0] == RESOLVE_URL] == [
        (RESOLVE_URL, "bytes=0-3", AUTH),
        (RESOLVE_URL, "bytes=4-7", AUTH),
        (RESOLVE_URL, "bytes=8-11", AUTH),
    ]


def test_a_range_answered_with_the_whole_file_reads_only_the_range(ranged, hub):
    client, file = ranged
    hub.cdn_errors = [200, 200, 200]
    assert _read(client, file, 2) == [b"0123", b"4567"]
    assert [url for url, _, _ in _reads(hub)] == [
        RESOLVE_URL,
        CDN.format(sha=OLD, path="a.parquet", n=1),
        RESOLVE_URL,
        CDN.format(sha=OLD, path="a.parquet", n=2),
    ]


@pytest.mark.parametrize(
    "headers,content",
    [
        ({"Content-Range": "bytes 0-3/16"}, b"0123"),
        ({"Content-Range": "bytes 4-15/16"}, b"456789abcdef"),
        ({"Content-Range": "bytes 4-7/16"}, b"45"),
        ({}, b"junk"),
        (
            {
                "Content-Range": "bytes 4-7/16",
                "Content-Type": "multipart/byteranges; boundary=x",
            },
            b"junk",
        ),
        (
            {"Content-Range": "bytes 4-7/16", "Content-Encoding": "gzip"},
            gzip.compress(b"junk", mtime=0),
        ),
    ],
    ids=[
        "wrong-offset",
        "oversized",
        "truncated",
        "missing-range",
        "multipart",
        "encoded",
    ],
)
def test_invalid_cached_range_is_refetched_from_the_hub(ranged, hub, headers, content):
    client, file = ranged
    with client.open_object(file, use_cache=False, block_size=0) as stream:
        assert stream.read(4) == b"0123"
        hub.serve_file = lambda r, body: (
            hub.response([content], 206, headers)
            if r.url.params.get("n") == "1"
            else None
        )
        assert stream.read(4) == b"4567"
        assert stream.tell() == 8
    assert hub.redirects == 2


@pytest.mark.parametrize("status", [401, 403, 404, 416])
def test_cdn_fallback_propagates_the_hub_error(ranged, hub, status):
    client, file = ranged
    hub.cdn_errors = [None, 410]
    with client.open_object(file, use_cache=False, block_size=0) as stream:
        assert stream.read(4) == b"0123"
        headers = {"X-Error-Code": "EntryNotFound"} if status == 404 else {}
        hub.intercept = lambda request: hub.http.Response(status, headers=headers)
        with pytest.raises(
            FileNotFoundError if status == 404 else HfHubHTTPError
        ) as exc:
            stream.read(4)
    error = exc.value.__cause__ if status == 404 else exc.value
    assert error.response.status_code == status
    assert str(error.response.url) == RESOLVE_URL


@pytest.mark.parametrize("status", [400, 401, 403, 404, 410, 503])
def test_an_expired_cdn_url_is_refreshed_once(ranged, hub, status):
    client, file = ranged
    hub.cdn_errors = [None, None, status]
    assert _read(client, file, 4) == [b"0123", b"4567", b"89ab", b"cdef"]
    hub_reads = [s[1] for s in _reads(hub) if s[0] == RESOLVE_URL]
    assert hub_reads == ["bytes=0-3", "bytes=8-11"]
    assert _reads(hub)[-1] == (
        f"https://cdn.hf.co/{OLD}/a.parquet?n=2",
        "bytes=12-15",
        None,
    )


def test_bucket_range_reads_go_through_the_sdk(catalog, hub):
    hub.bucket["file"] = b"0123456789"
    fs = HfClient("buckets", {"token": False}, catalog.cache).fs.sync_fs
    with fs.open("buckets/org/bucket/file", "rb", block_size=4) as stream:
        assert stream.read(8) == b"01234567"


def test_a_bucket_file_gone_during_a_ranged_read_is_missing(catalog, hub):
    hub.bucket["file"] = b"0123456789"
    fs = HfClient("buckets", {"token": False}, catalog.cache).fs.sync_fs
    with fs.open("buckets/org/bucket/file", "rb", block_size=4) as stream:
        assert stream.read(4) == b"0123"
        del hub.bucket["file"]
        stream.seek(9)  # past the bytes read ahead
        with pytest.raises(FileNotFoundError):
            stream.read(1)


def test_hf_filesystem_is_pickleable(catalog):
    fs = HfClient("datasets", {"token": False}, catalog.cache).fs.sync_fs
    restored = pickle.loads(pickle.dumps(fs))  # noqa: S301
    assert type(restored) is type(fs)
    assert restored.storage_options == fs.storage_options


def test_fs_get_file_reads_the_file_at_its_revision(client, hub, tmp_path):
    hub.commit(OLD, {"x": b"old"})
    hub.commit(NEW, {"x/y": b"new"}, "main")  # x is a folder on main
    dst = tmp_path / "x"

    client.fs.sync_fs.get_file("datasets/org/repo/x", str(dst), revision=OLD)

    assert dst.read_bytes() == b"old"


def test_cdn_errors_are_caught_under_a_custom_http_client(ranged, hub):
    class CustomClient(hub.http.Client):
        pass

    _http.set_client_factory(
        lambda: CustomClient(
            transport=hub.http.MockTransport(hub), follow_redirects=True
        )
    )
    hub.cdn_errors = [None, hub.http.ReadError("connection lost")]
    client, file = ranged
    assert _read(client, file, 2) == [b"0123", b"4567"]
    assert hub.redirects == 2
