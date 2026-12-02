import asyncio
import base64
import importlib
import json
import pickle
import re
import sys
import threading
import time
from contextlib import aclosing
from datetime import UTC, datetime
from email.utils import formatdate
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock
from urllib.parse import parse_qs, unquote

import pytest
from fsspec.asyn import sync
from huggingface_hub import HfApi, hf_file_system
from huggingface_hub.hf_file_system import HfFileSystemFile
from huggingface_hub.utils import EntryNotFoundError, HfHubHTTPError

from datachain.asyn import get_loop
from datachain.cache import Cache
from datachain.client.hf import HfClient
from datachain.client.hf_file_system import PinnedHfFileSystem
from datachain.lib.file import File

if TYPE_CHECKING:
    from collections.abc import Callable

OLD, NEW = "a" * 40, "b" * 40
needs_buckets = pytest.mark.skipif(
    not hasattr(hf_file_system, "HfFileSystemResolvedBucketPath"),
    reason="huggingface_hub 0.x has no buckets",
)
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
        self.denied: dict[str, tuple[int, str]] = {}  # path prefix -> error
        self.page_size: int | None = None  # of a tree listing
        self.last_commits = True  # whether expanded entries name their commit
        self.serve_file: Callable | None = None  # (request, body) -> Response
        self.intercept: Callable | None = None  # request -> Response, or None
        self.requests: list[str] = []
        self.closed: list[str] = []

    def commit(self, sha: str, files: dict[str, bytes], *refs: str) -> None:
        self.commits[sha] = files
        self.refs.update(dict.fromkeys(refs, sha))

    def deny(self, prefix: str, status: int, code: str = "") -> None:
        self.denied[prefix] = (status, code)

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

    def _entries(
        self, files: dict[str, bytes], paths, sha: str = "", expand: bool = False
    ) -> list[dict]:
        out = []
        for path in paths:
            if path in files:
                entry = {"type": "file", "path": path, "size": len(files[path])}
                if not sha:
                    out.append(entry | {"xetHash": f"xet-{path}", "uploadedAt": DATE})
                    continue
                commit = self._last_commit(sha, path)
                entry["oid"] = f"blob-{commit[:4]}-{path}"
                if expand and self.last_commits:
                    entry["lastCommit"] = {"id": commit, "title": "", "date": DATE}
                out.append(entry)
            elif any(f.startswith(f"{path}/") for f in files):
                out.append({"type": "directory", "path": path, "oid": "tree"})
        return out

    def _tree(self, request, files: dict[str, bytes], folder: str, sha: str = ""):
        recursive = request.url.params.get("recursive") in ("true", "True")
        expand = request.url.params.get("expand") in ("true", "True")
        prefix, names = f"{folder}/" if folder else "", set[str]()
        for f in files:
            if f.startswith(prefix):
                parts = f[len(prefix) :].split("/")
                depth = len(parts) if recursive else 1
                names.update(prefix + "/".join(parts[: i + 1]) for i in range(depth))
        if folder and not names:  # a file, or nothing
            return self._error(404, "EntryNotFound")
        entries = self._entries(files, sorted(names), sha, expand)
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
            body, status = body[int(start) : int(end) + 1 if end else None], 206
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
            form = parse_qs(request.content.decode())
            expand = form.get("expand") in (["true"], ["True"])
            entries = self._entries(
                self.commits[sha], form.get("paths", []), sha, expand
            )
            return self.http.Response(200, json=entries)
        if m := re.fullmatch(r"/(?:datasets/)?org/repo/resolve/([^/]+)/(.+)", path):
            sha = self._sha(m[1]) or ""
            etag = f'"blob-{self._last_commit(sha, m[2])[:4]}-{m[2]}"' if sha else ""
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

    def __call__(self, request):
        path = unquote(request.url.path)
        self.requests.append(path)
        if self.intercept and (response := self.intercept(request)):
            return response
        for prefix, (status, code) in self.denied.items():
            if path.startswith(prefix):
                return self._error(status, code)
        response = self._repo(request, path) or self._bucket(request, path)
        if response is None and re.match(r"/(api/)?(datasets|models|spaces)/", path):
            return self._error(404, "RepoNotFound")
        return response


def _requests_session(respond, http):
    """A requests session, as huggingface_hub 0.x uses, served by ``respond``."""
    import io

    import requests
    from requests.adapters import BaseAdapter
    from requests.structures import CaseInsensitiveDict

    class Raw(io.RawIOBase):
        def __init__(self, reply):
            self.reply, self.chunks, self.rest = reply, reply.iter_bytes(), b""

        def readable(self):
            return True

        def readinto(self, buffer):
            while not self.rest:
                self.rest = next(self.chunks, None)
                if self.rest is None:
                    self.rest = b""
                    return 0
            n = min(len(buffer), len(self.rest))
            buffer[:n], self.rest = self.rest[:n], self.rest[n:]
            return n

        def close(self):
            if not self.closed:
                self.reply.close()
            super().close()

    class Adapter(BaseAdapter):
        def send(self, request, stream=False, **kwargs):
            body = request.body or b""
            reply = respond(
                http.Request(
                    request.method,
                    request.url,
                    headers=dict(request.headers),
                    content=body.encode() if isinstance(body, str) else body,
                )
            )
            response = requests.Response()
            response.status_code = reply.status_code
            response.reason = http.codes.get_reason_phrase(reply.status_code)
            response.headers = CaseInsensitiveDict(reply.headers)
            response.raw, response.url, response.request = (
                Raw(reply),
                request.url,
                request,
            )
            if not stream:
                _ = response.content
            return response

        def close(self):
            pass

    session = requests.Session()
    session.mount("http://", Adapter())
    session.mount("https://", Adapter())
    return session


@pytest.fixture
def hub():
    """A FakeHub whose org/repo has a.txt at OLD and a newer a.txt at NEW,
    the head of main. It serves huggingface_hub 1.x and later through their
    client factory, and 0.x through its requests session."""
    from huggingface_hub.utils import _http, get_session

    module = type(get_session()).__module__.partition(".")[0]
    http = importlib.import_module("httpx" if module == "requests" else module)
    fake = FakeHub(http)
    fake.commit(OLD, {"a.txt": b"old!"})
    fake.commit(NEW, {"a.txt": b"newer!"}, "main")

    def respond(request):
        return fake(request) or http.Response(404)

    if module == "requests":
        from huggingface_hub import configure_http_backend

        configure_http_backend(lambda: _requests_session(respond, http))
        yield fake
        configure_http_backend()
    else:
        _http.set_client_factory(
            lambda: http.Client(transport=http.MockTransport(respond))
        )
        yield fake
        _http.set_client_factory(_http.default_client_factory)
    PinnedHfFileSystem.clear_instance_cache()  # instances cache listings


@pytest.fixture
def client(catalog, hub):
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


@pytest.mark.parametrize("block_size", [None, 0])
@pytest.mark.parametrize("path", ["org/repo@main/a.txt", "org/repo/a.txt"])
def test_open_reads_the_listed_commit(client, hub, block_size, path):
    file = File(source=client.uri, path=path, size=4, version=OLD)

    with client.open_object(file, use_cache=False, block_size=block_size) as stream:
        assert stream.read() == b"old!"
    assert not [r for r in hub.requests if "main" in r]


@pytest.mark.parametrize("version,data", [(OLD, b"old!"), ("", b"newer!")])
def test_cache_fill_downloads_the_file_at_its_version(client, hub, version, data):
    file = File(source=client.uri, path="org/repo@main/a.txt", version=version)

    client.put_in_cache(file)

    with client.open_object(file) as stream:
        assert stream.read() == data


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
        pytest.param("buckets", "org/bucket/a.txt", "xet-a.txt", marks=needs_buckets),
    ],
    ids=["repo", "bucket"],
)
def test_a_file_without_a_version_is_checked_against_its_etag(
    catalog, hub, client_name, path, etag
):
    hub.bucket["a.txt"] = b"new!"
    client = HfClient(client_name, {"token": False}, catalog.cache)

    client.check_unchanged(File(source=client.uri, path=path, etag=etag))
    with pytest.raises(FileNotFoundError, match=re.escape(f"etag was old, now {etag}")):
        client.check_unchanged(File(source=client.uri, path=path, etag="old"))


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
    # huggingface_hub 0.x reads the ref as refs/convert/parquet
    hub.refs["refs/convert/parquet-v2"] = hub.refs["refs/convert/parquet"] = NEW
    path = "datasets/org/repo@refs/convert/parquet-v2/a.parquet"
    expected = hf_file_system.HfFileSystem(token=False).resolve_path(path)
    resolved = client.fs.sync_fs.resolve_path(path, revision=OLD)
    assert resolved.path_in_repo == expected.path_in_repo
    assert resolved.revision == OLD


def _listing(client, prefix, page_size=None):
    if page_size:
        client.LIST_PAGE_SIZE = page_size

    async def pages():
        return [
            [(r.path, r.size, r.etag, r.version) for r in page]
            async for page in client.scandir(prefix)
        ]

    return sync(get_loop(), pages)


def test_recursive_listing_keeps_each_files_last_commit(client, hub):
    hub.commit(OLD, {"data/a.json": b"a", "data/deep/b.json": b"b"})
    hub.commit(NEW, {"data/a.json": b"a", "data/deep/b.json": b"new b"}, "main")

    assert _listing(client, "org/repo@main/data") == [
        [
            ("org/repo@main/data/a.json", 1, "blob-aaaa-data/a.json", OLD),
            ("org/repo@main/data/deep/b.json", 5, "blob-bbbb-data/deep/b.json", NEW),
        ]
    ]
    # one recursive request, not one per directory
    assert len([r for r in hub.requests if "/tree/" in r]) == 1


def test_recursive_listing_of_a_single_file(client, hub):
    assert _listing(client, "org/repo@main/a.txt") == [
        [("org/repo@main/a.txt", 6, "blob-bbbb-a.txt", NEW)]
    ]


@pytest.mark.parametrize(
    "client_name,path",
    [
        ("datasets", "org/repo@main/missing"),
        pytest.param("buckets", "org/bucket/missing", marks=needs_buckets),
    ],
    ids=["repo", "bucket"],
)
def test_recursive_listing_of_a_missing_path(catalog, hub, client_name, path):
    client = HfClient(client_name, {"token": False}, catalog.cache)
    with pytest.raises(FileNotFoundError):
        _listing(client, path)


def test_recursive_listing_follows_the_hubs_pages(client, hub):
    hub.commit(NEW, {"a.txt": b"a", "d/b.txt": b"b", "d/e/c.txt": b"c"}, "main")
    hub.page_size = 2

    rows = [row[0] for page in _listing(client, "org/repo") for row in page]

    assert rows == ["org/repo/a.txt", "org/repo/d/b.txt", "org/repo/d/e/c.txt"]
    assert len([r for r in hub.requests if "/tree/" in r]) > 1


def test_each_listing_reads_the_hubs_current_tree(client, hub):
    def etags():
        return [row[2] for page in _listing(client, "org/repo") for row in page]

    assert etags() == ["blob-bbbb-a.txt"]
    hub.commit("c" * 40, {"a.txt": b"newest"}, "main")
    assert etags() == ["blob-cccc-a.txt"]
    assert etags() == ["blob-cccc-a.txt"]
    file = client.get_file_info("org/repo/a.txt")
    assert (file.etag, file.version) == ("blob-cccc-a.txt", "c" * 40)


@pytest.mark.skipif(
    not hasattr(HfApi, "list_bucket_tree"), reason="the SDK has no buckets"
)
def test_recursive_listing_of_a_bucket_skips_siblings(catalog, hub):
    hub.bucket.update({"logs/a.parquet": b"a" * 100, "logs_old/b.parquet": b"b"})
    client = HfClient("buckets", {"token": False}, catalog.cache)

    assert _listing(client, "org/bucket/logs") == [
        [("org/bucket/logs/a.parquet", 100, "xet-logs/a.parquet", "")]
    ]


def test_recursive_listing_streams_pages_and_stops_on_cancel(client, hub):
    hub.commit(NEW, {"a.txt": b"a", "b.txt": b"b", "c.txt": b"c"}, "main")
    paths = [[row[0] for row in page] for page in _listing(client, "org/repo", 1)]
    assert paths == [["org/repo/a.txt"], ["org/repo/b.txt"], ["org/repo/c.txt"]]

    async def cancel_after_first_page():
        async with aclosing(client.scandir("org/repo")) as pages:
            async for page in pages:
                return [row.path for row in page]

    assert sync(get_loop(), cancel_after_first_page) == ["org/repo/a.txt"]


def test_a_cancelled_listing_frees_its_thread(client, hub):
    hub.commit(NEW, {f"{i:02}.txt": b"x" for i in range(50)}, "main")
    client.LIST_PAGE_SIZE = 1  # more pages than the listing queue holds

    async def first_page():
        async with aclosing(client.scandir("org/repo")) as pages:
            async for page in pages:
                await asyncio.sleep(0.3)  # the listing fills the queue meanwhile
                return [row.path for row in page]

    def listing_threads():
        frames = sys._current_frames().values()
        return [f for f in frames if any(c.co_name == "_list" for c in _codes(f))]

    assert sync(get_loop(), first_page) == ["org/repo/00.txt"]
    deadline = time.monotonic() + 5
    while listing_threads() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not listing_threads()


def _codes(frame):
    while frame is not None:
        yield frame.f_code
        frame = frame.f_back


def test_listing_an_empty_repository(client, hub):
    hub.commit(NEW, {}, "main")
    assert _listing(client, "org/repo") == []


@pytest.mark.skipif(
    not hasattr(hf_file_system, "parse_hf_uri"),
    reason="huggingface_hub 0.x reads the @ as a revision",
)
def test_listing_a_file_with_an_at_sign_in_its_name(client, hub):
    hub.commit(NEW, {"a@b.txt": b"x"}, "main")
    assert _listing(client, "org/repo/a@b.txt") == [
        [("org/repo/a@b.txt", 1, "blob-bbbb-a@b.txt", NEW)]
    ]


def test_recursive_listing_requires_last_commit(client, hub):
    hub.last_commits = False
    with pytest.raises(RuntimeError, match="without last_commit"):
        _listing(client, "org/repo")


def _is_paths_info(request) -> bool:
    return request.method == "POST" and "/paths-info/" in request.url.path


def test_repository_listing_reads_one_commit_in_batches_of_paths(
    client, hub, monkeypatch
):
    files = {f"d{i % 3}/f{i:03}": bytes(i) for i in range(120)}
    first = dict(list(files.items())[:60])
    hub.commit(OLD, first)
    hub.commit(NEW, files, "main")
    hub.page_size = 60
    tree, batches, tree_expand = hub._tree, [], []

    def moving_main(*args):
        hub.commit("c" * 40, {}, "main")
        return tree(*args)

    def record(request):
        if _is_paths_info(request):
            batches.append(parse_qs(request.content.decode())["paths"])
        elif "/tree/" in request.url.path:
            tree_expand.append(request.url.params.get("expand", ""))

    monkeypatch.setattr(hub, "_tree", moving_main)
    hub.intercept = record

    rows = [row for page in _listing(client, "org/repo") for row in page]

    def last(path):
        return OLD if path in first else NEW

    assert rows == [
        (f"org/repo/{p}", len(data), f"blob-{last(p)[:4]}-{p}", last(p))
        for p, data in sorted(files.items())
    ]
    assert sorted(map(len, batches)) == [20, 50, 50]
    assert len(tree_expand) == 3
    assert all(e.lower() != "true" for e in tree_expand)


def test_listing_a_folder_refreshes_its_parents_cached_listing(client, hub):
    fs = client.fs.sync_fs
    assert fs.ls("datasets/org/repo@main", detail=False) == [
        "datasets/org/repo@main/a.txt"
    ]
    hub.commit("c" * 40, {"a.txt": b"x", "d/b.txt": b"b"}, "main")

    assert _listing(client, "org/repo@main/d") == [
        [("org/repo@main/d/b.txt", 1, "blob-cccc-d/b.txt", "c" * 40)]
    ]
    assert fs.info("datasets/org/repo@main/d")["type"] == "directory"


def _file_entry(path):
    commit = {"id": OLD, "title": "", "date": DATE}
    return {"type": "file", "path": path, "size": 1, "oid": "b", "lastCommit": commit}


def _dir_entry(path):
    return {"type": "directory", "path": path, "oid": "tree"}


@pytest.mark.parametrize(
    "sub,reply,match",
    [
        ("", [_file_entry("a.txt")], r"b\.txt"),
        ("", [_file_entry("a.txt"), _dir_entry("b.txt")], r"b\.txt"),
        ("/f.txt", [_file_entry("f.txt")] * 2, r"f\.txt"),
        ("/f.txt", [_file_entry("f.txt/ghost")], r"f\.txt/ghost"),
        ("/f.txt", [_dir_entry("f.txt")], r"f\.txt"),
    ],
)
def test_a_bad_paths_info_reply_raises(client, hub, sub, reply, match):
    hub.commit(OLD, {"a.txt": b"a", "b.txt": b"b"})
    hub.intercept = lambda r: (
        hub.http.Response(200, json=reply) if _is_paths_info(r) else None
    )

    with pytest.raises(RuntimeError, match=rf"{OLD}.*{match}"):
        _listing(client, f"org/repo@{OLD}{sub}")


def test_a_listing_without_a_root_tree_or_a_commit_sha_raises(client, hub):
    fs = client.fs.sync_fs
    hub.deny("/api/datasets/org/repo/tree/", 404, "EntryNotFound")
    with pytest.raises(EntryNotFoundError):
        fs.list_repo_files(fs.resolve_path(f"datasets/org/repo@{OLD}"))

    def no_sha(request):
        if "/revision/" in request.url.path:
            return hub.http.Response(200, json={"id": "org/repo"})
        return None

    hub.intercept = no_sha
    with pytest.raises(RuntimeError, match="No sha"):
        fs.list_repo_files(fs.resolve_path("datasets/org/repo@main"))


@pytest.mark.parametrize(
    "headers,always,want",
    [
        ({"RateLimit": '"api";r=0;t=55'}, False, (2, 55.0, 55.0)),
        ("date", False, (2, 15, 32)),
        ({"Retry-After": "300"}, True, (1, 0.0, 0.0)),
        ({"RateLimit": '"api";r=0;t=5', "Retry-After": "120"}, True, (1, 0.0, 0.0)),
        ({"RateLimit": '"api";r=0;t=120', "Retry-After": "5"}, True, (1, 0.0, 0.0)),
        ({"Retry-After": "2"}, True, (4, 2.0, 2.0)),
    ],
)
def test_a_throttled_paths_info_is_retried(
    client, hub, monkeypatch, headers, always, want
):
    if headers == "date":
        headers = {"Retry-After": formatdate(time.time() + 30, usegmt=True)}
    sleeps, asked = [], []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    codes = iter([429] * 4 if always else [429, 200])

    def throttle(request):
        if _is_paths_info(request):
            asked.append(request)
            if next(codes) == 429:
                return hub.http.Response(429, headers=headers)
        return None

    hub.intercept = throttle
    if always:
        with pytest.raises(HfHubHTTPError):
            _listing(client, "org/repo")
    else:
        assert len(_listing(client, "org/repo")) == 1
    assert (len(asked), len(sleeps)) == (want[0], want[0] - 1)
    assert all(want[1] <= s <= want[2] for s in sleeps)


def test_paths_info_retries_stop_at_a_minute_with_request_time(
    client, hub, monkeypatch
):
    clock, starts = [0.0], []
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))

    def slow_throttle(request):
        if not _is_paths_info(request):
            return None
        starts.append(clock[0])
        clock[0] += 10
        return hub.http.Response(429, headers={"Retry-After": "20"})

    hub.intercept = slow_throttle
    with pytest.raises(HfHubHTTPError):
        _listing(client, "org/repo")
    assert starts == [0.0, 30.0, 60.0]


def test_paths_info_workers_and_a_gated_batch(client, hub, monkeypatch):
    hub.commit(NEW, {f"f{i:02}": b"x" for i in range(60)}, "main")
    busy = threading.Semaphore(1)

    def one_at_a_time(request):
        if _is_paths_info(request):
            assert busy.acquire(blocking=False)
            time.sleep(0.02)
            busy.release()

    fs = client.fs.sync_fs
    fs.storage_options["max_workers"] = 1
    monkeypatch.delattr(fs, "max_workers", raising=False)
    hub.intercept = one_at_a_time
    assert len(_listing(client, "org/repo")[0]) == 60

    hub.intercept = None
    hub.deny("/api/datasets/org/repo/paths-info/", 403, "GatedRepo")
    fs.storage_options["max_workers"] = 4
    with pytest.raises(PermissionError) as exc:
        _listing(client, "org/repo")
    assert isinstance(exc.value, HfHubHTTPError)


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


@needs_buckets
def test_bucket_paths_resolve_without_a_revision(catalog, hub):
    fs = HfClient("buckets", {"token": False}, catalog.cache).fs.sync_fs
    resolved = fs.resolve_path("buckets/org/bucket/file.bin", revision=OLD)
    assert resolved.bucket_id == "org/bucket"


def test_anon_translates_to_token_false_and_credentials_detected():
    assert HfClient.has_explicit_credentials({"token": "hf_secret"})
    assert not HfClient.has_explicit_credentials({"anon": True})
    fs = HfClient.create_fs(anon=True)
    assert fs.sync_fs.token is False
    fs_override = HfClient.create_fs(anon=True, token="hf_secret")  # noqa: S106
    assert fs_override.sync_fs.token is False


def test_stream_file_close_releases_the_response(client, hub):
    with client.fs.sync_fs.open(
        "datasets/org/repo@main/a.txt", "rb", block_size=0
    ) as f:
        assert f.read() == b"newer!"
    assert hub.closed == [200]


@pytest.mark.parametrize(
    "status,code,denied",
    [(401, "", True), (403, "", True), (403, "GatedRepo", True), (500, "", False)],
)
def test_an_auth_error_is_also_a_permission_error(client, hub, status, code, denied):
    hub.deny("/api/datasets/org/repo", status, code)

    with pytest.raises(OSError) as exc:
        client.fs.sync_fs.resolve_path("datasets/org/repo/a.txt")

    restored = pickle.loads(pickle.dumps(exc.value))  # noqa: S301
    assert type(restored).__name__ == type(exc.value).__name__
    assert isinstance(exc.value, PermissionError) is denied
    assert isinstance(restored, PermissionError) is denied
    if status != 401 and not code:
        assert isinstance(restored, HfHubHTTPError)


@pytest.mark.parametrize("method", ["info", "ls", "find"])
def test_listing_a_gated_repo_raises_permission_error(client, hub, method):
    hub.deny("/api/datasets/org/repo/tree/", 403, "GatedRepo")
    hub.deny("/api/datasets/org/repo/paths-info/", 403, "GatedRepo")

    with pytest.raises(PermissionError):
        getattr(client.fs.sync_fs, method)(
            f"datasets/org/repo@{OLD}/a.txt", expand_info=True
        )


def test_writing_a_file_commits_it(client, hub):
    with client.fs.sync_fs.open("datasets/org/repo/b.txt", "wb") as f:
        f.write(b"written")

    assert hub.commits[hub.refs["main"]] == {"a.txt": b"newer!", "b.txt": b"written"}
    with pytest.raises(NotImplementedError):  # the SDK's own modes stay
        client.fs.sync_fs.open("datasets/org/repo/b.txt", "ab")


@pytest.mark.parametrize("block_size", [None, 0])
def test_reading_a_gated_file_raises_permission_error(client, hub, block_size):
    hub.deny("/datasets/org/repo/resolve/", 403, "GatedRepo")
    file = File(source=client.uri, path="org/repo/a.txt", size=4, version=OLD)

    # a ranged read: the SDK streams a whole-file read instead
    with (
        pytest.raises(PermissionError),
        client.open_object(file, use_cache=False, block_size=block_size) as stream,
    ):
        stream.read(2)


def test_hf_filesystem_is_pickleable(catalog):
    fs = HfClient("datasets", {"token": False}, catalog.cache).fs.sync_fs
    restored = pickle.loads(pickle.dumps(fs))  # noqa: S301
    assert type(restored) is type(fs)
    assert restored.storage_options == fs.storage_options
