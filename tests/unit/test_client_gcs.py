import asyncio
import functools
import gzip
import io
import random
import re
import sqlite3
import threading
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import gcsfs.core
import pytest
from aiohttp import web
from dateutil.parser import isoparse
from fsspec.asyn import sync
from fsspec.callbacks import DEFAULT_CALLBACK
from gcsfs import extended_gcsfs
from gcsfs.core import GCSFile, GCSFileSystem
from gcsfs.extended_gcsfs import ExtendedGcsFileSystem
from google.auth.credentials import AnonymousCredentials
from google.auth.exceptions import DefaultCredentialsError
from google.oauth2.credentials import Credentials

from datachain.asyn import get_loop
from datachain.cache import Cache
from datachain.client import Client
from datachain.client.gcs import GCSClient, split_range
from datachain.client.writeconfig import WriteConfig
from datachain.lib.file import File
from tests.utils import listing_pages


@pytest.mark.parametrize("block_size", [None, 256 * 1024])
def test_tar_member_versioned_gcs_read_ahead(
    catalog,
    monkeypatch,
    small_tar_member_data,
    small_tar_member,
    tar_member_range_requests,
    block_size,
):
    data, raw = small_tar_member_data
    client = GCSClient(
        "bucket",
        {"token": "anon", "default_block_size": 2 * 1024 * 1024, "version_aware": True},
        catalog.cache,
    )
    fs = client.fs
    monkeypatch.setattr(fs, "info", lambda *a, **kw: {"size": len(raw)})
    open_file = fs.open

    def open_readahead(path, **kwargs):
        kwargs.setdefault("cache_type", "readahead")
        return open_file(path, **kwargs)

    monkeypatch.setattr(fs, "open", open_readahead)
    member = small_tar_member(client, version="123")
    requests = tar_member_range_requests(GCSFile)

    with member.open(block_size=block_size) as stream:
        assert stream.read() == data
        assert stream.read() == b""

    for file, _, _ in requests:
        assert isinstance(file, GCSFile)
        assert file.path == "bucket/archive.tar#123"
        assert file.generation == "123"
    assert requests[0][1] == member.location[0]["offset"] > 0
    fetched = sum(end - start for _, start, end in requests)
    expected_block = len(data) if block_size is None else block_size
    assert len(data) <= fetched <= len(data) + expected_block + io.DEFAULT_BUFFER_SIZE
    if block_size is not None:
        assert fetched >= block_size


@pytest.mark.parametrize("streaming", [True, False])
def test_write_kwargs_maps_fields(streaming):
    # gcsfs takes content_type directly and the other content settings via
    # fixed_key_metadata; custom metadata goes to metadata.
    cfg = WriteConfig(
        content_type="application/pdf",
        content_disposition="attachment",
        cache_control="max-age=3600",
        content_encoding="gzip",
        metadata={"a": "b"},
    )
    assert GCSClient._write_kwargs(cfg, streaming=streaming) == {
        "content_type": "application/pdf",
        "metadata": {"a": "b"},
        "fixed_key_metadata": {
            "content_disposition": "attachment",
            "cache_control": "max-age=3600",
            "content_encoding": "gzip",
        },
    }


def test_write_kwargs_empty_config_maps_nothing():
    assert GCSClient._write_kwargs(WriteConfig(), streaming=False) == {}


def test_write_kwargs_rejects_write_options():
    # gcsfs has no raw write-kwargs passthrough, so the escape hatch is rejected.
    cfg = WriteConfig(write_options={"foo": "bar"})
    with pytest.raises(NotImplementedError, match="write_options"):
        GCSClient._write_kwargs(cfg, streaming=False)


_FAKE_SAS = "https://storage.googleapis.com/foo/bar?x-goog-signature=abc"
_VER = "1234567890"
_INFO = {
    "name": "gs://foo/blob.txt",
    "size": 42,
    "etag": "abc123",
    "updated": "2024-01-01T00:00:00Z",
}


def _make_client() -> GCSClient:
    client = GCSClient("foo", {}, MagicMock())
    client._fs = MagicMock()
    client._fs.storage_options = {}  # non-anon
    client._fs.sign.return_value = _FAKE_SAS
    client._fs._info = AsyncMock(return_value=_INFO)
    client._fs._get_file = AsyncMock(return_value=None)
    return client


def test_anon_url():
    client = Client.get_client("gs://foo", None, anon=True)
    assert client.url("bar") == "https://storage.googleapis.com/foo/bar"


def test_anon_versioned_url():
    client = Client.get_client("gs://foo", None, anon=True)
    assert (
        client.url("bar", version_id="1234566")
        == "https://storage.googleapis.com/foo/bar?generation=1234566"
    )


def test_anon_url_hash_in_key():
    client = Client.get_client("gs://foo", None, anon=True)
    assert client.url("dir/file#variant.txt") == (
        "https://storage.googleapis.com/foo/dir/file%23variant.txt"
    )


def test_url_versioned_sign_called_with_hash_generation():
    client = _make_client()
    client.url("blob.txt", version_id=_VER)
    assert f"#{_VER}" in client._fs.sign.call_args[0][0]


def test_url_unversioned_sign_called_with_clean_path():
    client = _make_client()
    client.url("blob.txt")
    assert "#" not in client._fs.sign.call_args[0][0]


# '#' and '?' are valid GCS object key characters, but gcsfs split_path uses
# urlsplit() to extract the generation fragment, which misparses keys that
# contain those characters.  Until that is fixed upstream we raise early with
# a clear error.  The tests below document the *desired* behavior and are
# marked xfail so they become regular passes once the upstream is fixed and our
# guard is removed.
_xfail_special_char_versioned = pytest.mark.xfail(
    reason="gcsfs split_path breaks with '#'/'?' in versioned key names",
    strict=True,
)


@_xfail_special_char_versioned
def test_url_versioned_hash_in_key():
    client = _make_client()
    client.url("dir/file#variant.txt", version_id=_VER)


@_xfail_special_char_versioned
def test_url_versioned_qmark_in_key():
    client = _make_client()
    client.url("dir/file?variant.txt", version_id=_VER)


@_xfail_special_char_versioned
def test_get_file_info_hash_in_key_with_version():
    client = _make_client()
    client.get_file_info("blob#file.txt", version_id=_VER)


@_xfail_special_char_versioned
def test_get_file_info_qmark_in_key_with_version():
    client = _make_client()
    client.get_file_info("blob?file.txt", version_id=_VER)


@_xfail_special_char_versioned
def test_get_size_hash_in_key_with_version():
    client = _make_client()
    sync(
        get_loop(),
        client.get_size,
        File(source="gs://foo", path="blob#file.txt", version=_VER),
    )


@_xfail_special_char_versioned
def test_get_size_qmark_in_key_with_version():
    client = _make_client()
    sync(
        get_loop(),
        client.get_size,
        File(source="gs://foo", path="blob?file.txt", version=_VER),
    )


@_xfail_special_char_versioned
def test_get_current_etag_hash_in_key_with_version():
    client = _make_client()
    sync(
        get_loop(),
        client.get_current_etag,
        File(source="gs://foo", path="blob#file.txt", version=_VER),
    )


@_xfail_special_char_versioned
def test_get_current_etag_qmark_in_key_with_version():
    client = _make_client()
    sync(
        get_loop(),
        client.get_current_etag,
        File(source="gs://foo", path="blob?file.txt", version=_VER),
    )


def test_get_file_with_version():
    client = _make_client()
    sync(
        get_loop(),
        client.get_file,
        "gs://foo/blob.txt",
        "/dev/null",
        DEFAULT_CALLBACK,
        version_id=_VER,
    )
    args, kwargs = client._fs._get_file.call_args
    assert args[0] == f"gs://foo/blob.txt#{_VER}"
    assert kwargs.get("generation") is None


@_xfail_special_char_versioned
def test_get_file_hash_in_key_with_version():
    client = _make_client()
    sync(
        get_loop(),
        client.get_file,
        "gs://foo/blob#file.txt",
        "/dev/null",
        DEFAULT_CALLBACK,
        version_id=_VER,
    )
    args, kwargs = client._fs._get_file.call_args
    assert args[0] == f"gs://foo/blob#file.txt#{_VER}"
    assert kwargs.get("generation") is None


@_xfail_special_char_versioned
def test_get_file_qmark_in_key_with_version():
    client = _make_client()
    sync(
        get_loop(),
        client.get_file,
        "gs://foo/blob?file.txt",
        "/dev/null",
        DEFAULT_CALLBACK,
        version_id=_VER,
    )
    args, kwargs = client._fs._get_file.call_args
    assert args[0] == f"gs://foo/blob?file.txt#{_VER}"
    assert kwargs.get("generation") is None


@pytest.fixture
def no_gcp_credentials(monkeypatch, mocker, tmp_path):
    for name in (
        "GOOGLE_APPLICATION_CREDENTIALS",
        "DATACHAIN_GCP_CREDENTIALS",
        "GCSFS_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path))
    monkeypatch.delenv("NO_GCE_CHECK", raising=False)
    mocker.patch("google.auth.compute_engine._metadata.is_on_gce", return_value=False)
    monkeypatch.setattr("gcsfs.credentials.GoogleCredentials.tokens", {})
    monkeypatch.setattr("datachain.client.gcs._ADC_FAILURES", {}, raising=False)
    mocker.patch(
        "google.auth.compute_engine.Credentials.refresh",
        side_effect=AssertionError("Repeated GCE metadata discovery"),
    )


@pytest.mark.usefixtures("no_gcp_credentials")
@pytest.mark.parametrize("fs_class", [GCSFileSystem, ExtendedGcsFileSystem])
def test_client_without_credentials_is_anonymous(mocker, fs_class):
    mocker.patch.object(GCSClient, "FS_CLASS", fs_class)
    client = GCSClient.from_name("b", MagicMock(), {"skip_instance_cache": True})

    assert client.url("a b.jpg") == "https://storage.googleapis.com/b/a%20b.jpg"
    if fs_class is ExtendedGcsFileSystem:
        assert isinstance(client.fs.credential, AnonymousCredentials)


@pytest.mark.usefixtures("no_gcp_credentials")
def test_create_fs_keeps_credentials():
    token = Credentials("t")
    fs = GCSClient.create_fs(token=token, skip_instance_cache=True)
    assert fs.credentials.credentials is token


@pytest.mark.usefixtures("no_gcp_credentials")
def test_create_fs_keeps_fsspec_credentials(monkeypatch):
    from fsspec.config import conf

    token = Credentials("configured")
    monkeypatch.setitem(conf, "gs", {"token": token})
    fs = GCSClient.create_fs(skip_instance_cache=True)
    assert fs.credentials.credentials is token


@pytest.mark.usefixtures("no_gcp_credentials")
@pytest.mark.parametrize("fs_class", [GCSFileSystem, ExtendedGcsFileSystem])
@pytest.mark.parametrize("matching", [False, True])
def test_cached_credentials_require_matching_project(monkeypatch, matching, fs_class):
    monkeypatch.setattr(GCSClient, "FS_CLASS", fs_class)
    token = Credentials("cached")
    monkeypatch.setattr(
        "gcsfs.credentials.GoogleCredentials.tokens",
        {("public-project" if matching else "another-project", "full_control"): token},
    )
    fs = GCSClient.create_fs(project="public-project", skip_instance_cache=True)
    if matching:
        assert fs.credentials.credentials is token
    else:
        assert fs.storage_options.get("token") == "anon"


@pytest.mark.usefixtures("no_gcp_credentials")
@pytest.mark.parametrize("fs_class", [GCSFileSystem, ExtendedGcsFileSystem])
def test_automatic_gcs_credentials_keep_application_defaults(mocker, fs_class):
    mocker.patch.object(GCSClient, "FS_CLASS", fs_class)
    token = Credentials("gce")
    default = mocker.patch("google.auth.default", return_value=(token, "project"))
    fs = GCSClient.create_fs(skip_instance_cache=True)
    assert fs.credentials.credentials is token
    default.assert_called_once()


@pytest.mark.usefixtures("no_gcp_credentials")
@pytest.mark.parametrize("fs_class", [GCSFileSystem, ExtendedGcsFileSystem])
def test_missing_application_credentials_are_not_retried_per_client(mocker, fs_class):
    mocker.patch.object(GCSClient, "FS_CLASS", fs_class)
    default = mocker.patch(
        "google.auth.default", side_effect=DefaultCredentialsError("Not configured")
    )
    for _ in range(2):
        fs = GCSClient.create_fs(skip_instance_cache=True)
        assert fs.credentials.token == "anon"  # noqa: S105
    default.assert_called_once()


@pytest.mark.usefixtures("no_gcp_credentials")
def test_missing_application_credentials_are_retried_after_ttl(mocker):
    token = Credentials("available")
    default = mocker.patch(
        "google.auth.default",
        side_effect=[DefaultCredentialsError("Not configured"), (token, "project")],
    )
    now = mocker.patch("datachain.client.gcs.monotonic", return_value=0.0)
    assert GCSClient.create_fs(skip_instance_cache=True).credentials.token == "anon"  # noqa: S105
    now.return_value = 59.0
    assert GCSClient.create_fs(skip_instance_cache=True).credentials.token == "anon"  # noqa: S105
    now.return_value = 60.0
    assert (
        GCSClient.create_fs(skip_instance_cache=True).credentials.credentials is token
    )
    assert default.call_count == 2


@pytest.mark.usefixtures("no_gcp_credentials")
@pytest.mark.parametrize("setting", ["CLOUDSDK_CONFIG", "GCE_METADATA_HOST"])
def test_application_credentials_rechecked_after_environment_change(
    mocker, monkeypatch, setting
):
    token = Credentials("available")
    default = mocker.patch(
        "google.auth.default",
        side_effect=[DefaultCredentialsError("Not configured"), (token, "project")],
    )
    assert GCSClient.create_fs(skip_instance_cache=True).credentials.token == "anon"  # noqa: S105
    monkeypatch.setenv(setting, "changed")
    assert (
        GCSClient.create_fs(skip_instance_cache=True).credentials.credentials is token
    )
    assert default.call_count == 2


@pytest.mark.usefixtures("no_gcp_credentials")
@pytest.mark.parametrize("explicit", [{"anon": False}, {"token": "google_default"}])
def test_explicit_application_credentials_restore_automatic_auth(mocker, explicit):
    token = Credentials("available")
    default = mocker.patch(
        "google.auth.default",
        side_effect=[
            DefaultCredentialsError("Not configured"),
            (token, "project"),
            (token, "project"),
        ],
    )
    assert GCSClient.create_fs(skip_instance_cache=True).credentials.token == "anon"  # noqa: S105
    assert (
        GCSClient.create_fs(
            skip_instance_cache=True, **explicit
        ).credentials.credentials
        is token
    )
    automatic = GCSClient.create_fs(skip_instance_cache=True)
    assert automatic.credentials.credentials is token
    assert default.call_count == 3


@pytest.mark.usefixtures("no_gcp_credentials")
def test_cached_credentials_remain_available_after_failed_defaults(mocker, monkeypatch):
    default = mocker.patch(
        "google.auth.default", side_effect=DefaultCredentialsError("Not configured")
    )
    kwargs = {"project": "project", "skip_instance_cache": True}
    assert GCSClient.create_fs(**kwargs).credentials.token == "anon"  # noqa: S105
    token = Credentials("cached")
    monkeypatch.setattr(
        "gcsfs.credentials.GoogleCredentials.tokens",
        {("project", "full_control"): token},
    )
    assert GCSClient.create_fs(**kwargs).credentials.credentials is token
    default.assert_called_once()


@pytest.mark.usefixtures("no_gcp_credentials")
@pytest.mark.parametrize("fs_class", [GCSFileSystem, ExtendedGcsFileSystem])
@pytest.mark.parametrize("explicit", [False, True])
def test_unmatched_cached_credentials_do_not_prevent_recovery(
    mocker, monkeypatch, fs_class, explicit
):
    monkeypatch.setattr(GCSClient, "FS_CLASS", fs_class)
    monkeypatch.setattr(fs_class, "_cache", {})
    tokens = {("other", "full_control"): Credentials("other")}
    monkeypatch.setattr("gcsfs.credentials.GoogleCredentials.tokens", tokens)
    mocker.patch("google.auth.default", side_effect=DefaultCredentialsError("No ADC"))
    kwargs = {"project": "project"}
    if explicit:
        kwargs |= {"anon": False, "token": "cache"}
        with pytest.raises(DefaultCredentialsError):
            GCSClient.create_fs(**kwargs)
    else:
        assert GCSClient.create_fs(**kwargs).credentials.token == "anon"  # noqa: S105

    token = Credentials("matching")
    tokens[("project", "full_control")] = token
    assert GCSClient.create_fs(**kwargs).credentials.credentials is token


@pytest.mark.usefixtures("no_gcp_credentials")
def test_empty_application_credentials_allow_anonymous(monkeypatch):
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "")
    fs = GCSClient.create_fs(skip_instance_cache=True)
    assert fs.credentials.token == "anon"  # noqa: S105


@pytest.mark.usefixtures("no_gcp_credentials")
def test_explicit_authenticated_mode_requires_credentials():
    with pytest.raises(DefaultCredentialsError):
        GCSClient.create_fs(anon=False, skip_instance_cache=True)


@pytest.mark.usefixtures("no_gcp_credentials")
def test_explicit_authenticated_mode_rejects_anonymous_token():
    with pytest.raises(ValueError, match="anon=False conflicts"):
        GCSClient.create_fs(anon=False, token="anon")  # noqa: S106


@pytest.mark.usefixtures("no_gcp_credentials")
def test_explicit_cloud_credentials_remain_supported(mocker):
    refresh = mocker.patch("google.auth.compute_engine.Credentials.refresh")
    fs = GCSClient.create_fs(token="cloud", skip_instance_cache=True)  # noqa: S106
    assert fs.credentials.method == "cloud"
    refresh.assert_called_once()


@pytest.mark.usefixtures("no_gcp_credentials")
def test_broken_explicit_credentials_keep_authentication_error(monkeypatch, tmp_path):
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(tmp_path / "missing.json"))
    with pytest.raises(DefaultCredentialsError, match=r"missing\.json"):
        GCSClient.create_fs(skip_instance_cache=True)


@pytest.mark.parametrize(
    "value",
    [
        "2026-09-30T23:00:00.123Z",
        "2026-09-30T23:00:00.12Z",
        "2026-09-30T23:00:00.123456789Z",
        "2026-09-30T23:00:00Z",
        "2026-09-30T23:00:00+02:00",
    ],
)
def test_parse_timestamp_matches_isoparse(value):
    parsed = GCSClient.parse_timestamp(value)
    assert parsed == isoparse(value)
    assert isinstance(parsed.tzinfo, timezone)


class _Recording(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.read = set()

    def __getitem__(self, key):
        self.read.add(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.read.add(key)
        return super().get(key, default)


_PLAIN = b"hello world " * 400
_GZIPPED = gzip.compress(_PLAIN)
_MEDIA_HEADERS = {"ETag": '"e1"'}
_METADATA = {"etag": "e1"}


@pytest.fixture
def gcs_stub_url():
    async def metadata(request):
        return web.json_response(
            {
                "kind": "storage#object",
                "bucket": "b",
                "name": "data.txt",
                "generation": _VER,
                "size": str(len(_GZIPPED)),
                "etag": "e1",
                "contentEncoding": "gzip",
                "updated": "2026-10-28T00:00:00Z",
            }
            | _METADATA
        )

    async def media(request):
        if "gzip" not in request.headers.get("Accept-Encoding", ""):
            return web.Response(body=_PLAIN)
        if request.query.get("generation") == "400":
            error = {"error": {"message": "invalid argument"}}
            return web.json_response(error, status=400)
        headers = {"Content-Encoding": "gzip", "x-goog-generation": _VER}
        headers.update(_MEDIA_HEADERS)
        start, end = 0, len(_GZIPPED) - 1
        rng = headers.get("Accept-Ranges") != "none" and request.headers.get("Range")
        if rng:
            first, last = rng.removeprefix("bytes=").split("-")
            start, end = int(first), int(last or end)
            headers["Content-Range"] = f"bytes {start}-{end}/{len(_GZIPPED)}"
        response_headers = [
            (k, item)
            for k, v in headers.items()
            if v is not None
            for item in (v if isinstance(v, list) else [v])
        ]
        return web.Response(
            status=206 if rng else 200,
            body=_GZIPPED[start : end + 1],
            headers=response_headers,
        )

    app = web.Application()
    app.router.add_get("/storage/v1/b/b/o/data.txt", metadata)
    app.router.add_get("/download/storage/v1/b/b/o/data.txt", media)
    runner = web.AppRunner(app)
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    run = functools.partial(asyncio.run_coroutine_threadsafe, loop=loop)
    try:
        run(runner.setup()).result()
        run(web.TCPSite(runner, "127.0.0.1", 0).start()).result()
        yield f"http://127.0.0.1:{runner.addresses[0][1]}"
    finally:
        run(runner.cleanup()).result()
        loop.call_soon_threadsafe(loop.stop)
        thread.join()
        loop.close()


@pytest.fixture
def stub_client(request, gcs_stub_url, tmp_path):
    client = GCSClient(
        "b",
        {
            "endpoint_url": gcs_stub_url,
            "token": "anon",
            "skip_instance_cache": True,
            "session_kwargs": getattr(request, "param", None),
        },
        Cache(str(tmp_path / "cache"), str(tmp_path / "tmp")),
    )
    yield client
    if client.fs._session is not None:
        sync(get_loop(), client.fs._session.close)


_LAYOUT_LOOKUP = (
    "_get_bucket_layout"
    if hasattr(ExtendedGcsFileSystem, "_get_bucket_layout")
    else "_get_bucket_type"  # gcsfs < 2026.12.0
)

_STUB_FILE = File(
    source="gs://b", path="data.txt", version=_VER, etag="e1", size=len(_GZIPPED)
)


@pytest.fixture
def stub_file(stub_client, mocker):
    def stub_file(**fields):
        file = _STUB_FILE.model_copy(update=fields)
        file._set_stream(mocker.Mock(get_client=lambda source: stub_client))
        return file

    return stub_file


def _is_media(call):
    return "/download/" in str(call.args[2])


@pytest.mark.parametrize(
    "stub_client",
    [
        None,
        {"headers": None},
        {"headers": [("X-Caller", "1")]},
        {"headers": {"accept-encoding": "identity"}},
    ],
    ids=["default", "no-headers", "header-pairs", "caller-accept-encoding"],
    indirect=True,
)
def test_cached_read_of_gzip_encoded_object_keeps_stored_bytes(stub_client):
    stub_client.put_in_cache(_STUB_FILE)

    assert Path(stub_client.cache.get_path(_STUB_FILE)).read_bytes() == _GZIPPED


@pytest.mark.parametrize("offset", [0, 10], ids=["from-start", "seek"])
def test_uncached_read_of_gzip_encoded_object_keeps_stored_bytes(stub_client, offset):
    with stub_client.open_object(_STUB_FILE, use_cache=False, block_size=16) as f:
        f.seek(offset)
        data = f.read()

    assert data == _GZIPPED[offset:]


@pytest.mark.parametrize("length", [-1, 16])
def test_checked_read_of_gzip_encoded_object_keeps_stored_bytes(stub_client, length):
    end = len(_GZIPPED) if length < 0 else length

    assert stub_client.read_checked(_STUB_FILE, length) == _GZIPPED[:end]


@pytest.mark.parametrize(
    "version,error",
    [
        ("notnumeric", None),  # no generation to gcsfs, which reads it
        ("999", (OSError, f"unexpected response .* version '{_VER}'")),
        ("400", (ValueError, "Bad Request")),
    ],
)
def test_checked_read_of_a_version_the_server_does_not_answer_for(
    stub_client, version, error
):
    file = _STUB_FILE.model_copy(update={"version": version})

    if error is None:
        assert stub_client.read_checked(file, 2) is None
        return
    with pytest.raises(error[0], match=error[1]):
        stub_client.read_checked(file, 2)


@pytest.mark.parametrize(
    "etag,changed", [('"e1"', False), ('"other"', True), (None, True), ("", True)]
)
def test_checked_read_of_a_response_of_no_generation_takes_only_the_listed_etag(
    stub_client, monkeypatch, etag, changed
):
    monkeypatch.setitem(_MEDIA_HEADERS, "x-goog-generation", None)
    monkeypatch.setitem(_MEDIA_HEADERS, "ETag", etag)

    if not changed:
        assert stub_client.read_checked(_STUB_FILE) == _GZIPPED
        return
    with pytest.raises(FileNotFoundError, match=r"changed .* \(etag was"):
        stub_client.read_checked(_STUB_FILE)


def test_checked_read_of_a_pinned_file_takes_no_weak_etag_for_its_version(
    stub_client, monkeypatch
):
    monkeypatch.setitem(_MEDIA_HEADERS, "x-goog-generation", None)
    monkeypatch.setitem(_MEDIA_HEADERS, "ETag", 'W/"e1"')
    file = _STUB_FILE.model_copy(update={"etag": 'W/"e1'})

    with pytest.raises(FileNotFoundError, match="no strong etag"):
        stub_client.read_checked(file)


@pytest.mark.parametrize(
    "etag,checked",
    [
        ('"e1"', True),
        ("e1", True),
        ('W/"e1"', False),
        (None, False),
        ("", False),
        ('""', False),
    ],
)
def test_read_of_no_generation_is_left_to_gcsfs_without_the_etag_of_the_response(
    stub_client, stub_file, monkeypatch, mocker, etag, checked
):
    monkeypatch.setitem(_MEDIA_HEADERS, "ETag", etag)
    file = stub_file(version="")
    requests = mocker.spy(aiohttp.ClientSession, "_request")

    assert file.read_bytes(2) == _GZIPPED[:2]

    sent = [_is_media(call) for call in requests.call_args_list]
    assert sent[0]
    assert sent.count(True) == (1 if checked else 2)
    assert file.read() == _GZIPPED
    assert stub_client.read_checked(file) == (_GZIPPED if checked else None)


_STORED_GZIP = {"x-goog-stored-content-encoding": "GZIP"}
_DECODED = {**_STORED_GZIP, "Content-Encoding": None, "Accept-Ranges": "none"}


@pytest.mark.parametrize(
    "headers,checked",
    [
        (_STORED_GZIP, [-1, 16]),
        ({**_STORED_GZIP, "Accept-Ranges": "none"}, [-1]),
        (_DECODED, []),
        ({**_DECODED, "Content-Encoding": "identity"}, []),
        ({"x-goog-stored-content-encoding": "identity"}, []),
    ],
    ids=["stored", "range_ignored", "decoded", "identity", "encoded"],
)
@pytest.mark.parametrize("version", [_VER, ""])
@pytest.mark.parametrize("length", [-1, 16])
def test_read_of_an_object_that_gcs_does_not_serve_as_stored_is_left_to_gcsfs(
    stub_client, stub_file, monkeypatch, mocker, headers, checked, version, length
):
    for name, value in headers.items():
        monkeypatch.setitem(_MEDIA_HEADERS, name, value)
    file = stub_file(version=version)
    with stub_client.open_object(file, use_cache=False, block_size=16) as stream:
        native = stream.read(length)
    requests = mocker.spy(aiohttp.ClientSession, "_request")

    assert file.read_bytes(length) == native

    sent = [_is_media(call) for call in requests.call_args_list]
    assert sent[:2] == ([True] if length in checked else [True, False])
    assert (stub_client.read_checked(file, length) is None) == (length not in checked)


@pytest.mark.parametrize(
    "stub_client",
    [{"headers": {"range": "bytes=0-"}}, {"headers": {"If-None-Match": '"e1"'}}],
    indirect=True,
)
def test_checked_read_leaves_a_range_of_its_caller_to_the_stream(stub_client):
    assert stub_client.read_checked(_STUB_FILE) is None


def _layout(kind):
    ext = extended_gcsfs
    if not hasattr(ext, "BucketLayout"):  # gcsfs < 2026.12.0
        if kind == "rcu":
            pytest.skip("gcsfs < 2026.12.0 reads Rapid Cache Ultra buckets over HTTP")
        names = {"zonal": "ZONAL_HIERARCHICAL", "standard": "NON_HIERARCHICAL"}
        return ext.BucketType[names.get(kind, "UNKNOWN")]
    std = replace(ext.BucketLayout.UNKNOWN, storage_class=ext.StorageClass.STANDARD)
    return {
        "zonal": replace(std, storage_class=ext.StorageClass.RAPID),
        "rcu": replace(std, caching_tier=ext.CachingTier.RAPID_CACHE_ULTRA),
        "standard": std,
    }[kind]


@pytest.mark.parametrize(
    "kind,learned,checked",
    [
        ("standard", False, True),
        ("zonal", False, False),
        ("rcu", False, False),
        ("standard", True, True),
        ("zonal", True, False),
    ],
)
def test_checked_reads_leave_grpc_buckets_to_gcsfs_and_look_the_layout_up_once(
    stub_client, monkeypatch, mocker, kind, learned, checked
):
    layout = _layout(kind)
    lookup = mocker.patch.object(
        ExtendedGcsFileSystem, _LAYOUT_LOOKUP, AsyncMock(return_value=layout)
    )
    monkeypatch.setattr(GCSClient, "FS_CLASS", ExtendedGcsFileSystem)
    if learned:
        stub_client.fs._storage_layout_cache["b"] = layout
    requests = mocker.spy(aiohttp.ClientSession, "_request")

    data = [stub_client.read_checked(_STUB_FILE) for _ in range(3)]

    assert data == [_GZIPPED if checked else None] * 3
    assert lookup.await_count == (0 if learned else 1)
    assert requests.call_count == (3 if checked else 0)


@pytest.mark.parametrize(
    "splits,concurrency,size,length,checked",
    [
        (True, 4, 20 << 20, -1, False),
        (True, 4, 10 << 20, -1, False),
        (True, 4, (10 << 20) - 1, -1, True),
        (True, 4, 20 << 20, 10 << 20, False),
        (True, 4, 20 << 20, 16, True),
        (True, 1, 20 << 20, -1, True),
        (False, 4, 5 << 20, -1, False),
        (False, 4, (5 << 20) - 1, -1, True),
        (False, 4, 20 << 20, 5 << 20, False),
        (False, 1, 20 << 20, -1, True),
    ],
)
def test_read_that_gcsfs_splits_into_parallel_ranges_is_left_to_it(
    stub_client, monkeypatch, splits, concurrency, size, length, checked
):
    if not hasattr(gcsfs.core, "DEFAULT_CONCURRENCY"):
        pytest.skip("gcsfs < 2026.4.0 reads a range in one request")
    if splits and split_range is None:
        pytest.skip("gcsfs < 2026.7.0 has no split_range")
    monkeypatch.setattr(gcsfs.core, "DEFAULT_CONCURRENCY", concurrency)
    if not splits:  # gcsfs < 2026.7.0
        monkeypatch.setattr("datachain.client.gcs.split_range", None)
    file = _STUB_FILE.model_copy(update={"size": size, "version": ""})
    expected = _GZIPPED[:length] if length > 0 else _GZIPPED

    assert stub_client.read_checked(file, length) == (expected if checked else None)


def test_read_is_checked_when_gcsfs_cannot_split(stub_client, monkeypatch):
    monkeypatch.delattr(gcsfs.core, "DEFAULT_CONCURRENCY", raising=False)
    file = _STUB_FILE.model_copy(update={"size": 20 << 20, "version": ""})

    assert stub_client.read_checked(file, -1) == _GZIPPED


def test_cached_read_does_not_create_the_filesystem(tmp_path, mocker):
    create_fs = mocker.patch.object(
        GCSClient, "create_fs", side_effect=RuntimeError("no credentials")
    )
    client = GCSClient("b", {}, Cache(str(tmp_path / "c"), str(tmp_path / "t")))
    file = _STUB_FILE.model_copy(update={"size": 4})
    client.cache.store_data(file, b"data")
    file._set_stream(mocker.Mock(get_client=lambda source: client))

    assert file.read_bytes(2) == b"da"
    create_fs.assert_not_called()


@pytest.fixture
def legacy_lookup(stub_client, monkeypatch, mocker):
    if _LAYOUT_LOOKUP != "_get_bucket_type":
        pytest.skip("gcsfs >= 2026.12.0 keeps an unknown bucket layout itself")
    monkeypatch.setattr(GCSClient, "FS_CLASS", ExtendedGcsFileSystem)
    return mocker.patch.object(
        ExtendedGcsFileSystem,
        _LAYOUT_LOOKUP,
        AsyncMock(return_value=_layout("unknown")),
    )


def test_unknown_bucket_type_is_rechecked_after_five_minutes(
    stub_client, monkeypatch, legacy_lookup
):
    now = [0]
    monkeypatch.setattr("datachain.client.gcs.monotonic", lambda: now[0])
    fs = stub_client.fs
    reads_over_grpc = functools.partial(sync, fs.loop, stub_client._reads_over_grpc)

    assert stub_client.read_checked(_STUB_FILE) == _GZIPPED
    assert not reads_over_grpc("b")
    legacy_lookup.assert_awaited_once()

    legacy_lookup.return_value = _layout("zonal")
    now[0] = 301
    assert reads_over_grpc("b")
    assert reads_over_grpc("b")
    assert legacy_lookup.await_count == 2


def test_layout_gcsfs_learns_ends_the_unknown_wait(stub_client, legacy_lookup):
    fs = stub_client.fs
    assert not sync(fs.loop, stub_client._reads_over_grpc, "b")

    legacy_lookup.return_value = _layout("zonal")
    assert sync(fs.loop, fs._is_zonal_bucket, "b")  # e.g. File.open() via gcsfs
    assert sync(fs.loop, stub_client._reads_over_grpc, "b")
    assert legacy_lookup.await_count == 2


def test_failed_bucket_type_lookup_can_be_retried(stub_client, legacy_lookup):
    legacy_lookup.side_effect = [RuntimeError("lookup failed"), _layout("unknown")]

    fs = stub_client.fs
    with pytest.raises(RuntimeError, match="lookup failed"):
        sync(fs.loop, stub_client._reads_over_grpc, "b")
    assert not sync(fs.loop, stub_client._reads_over_grpc, "b")
    assert legacy_lookup.await_count == 2


@pytest.mark.parametrize("version_aware", [False, True])
def test_listing_asks_for_every_field_it_reads(version_aware):
    client = _make_client()
    client._fs.version_aware = version_aware
    items = [
        _Recording(_gen("a", 1, 1, deleted=2)),
        _Recording(_gen("a", 2, 2)),
    ]
    client._fs._call = AsyncMock(return_value={"items": items})

    sync(get_loop(), client._list_page, "", "", None)

    fields = client._fs._call.call_args.kwargs["fields"]
    assert fields == GCSClient.LIST_FIELDS
    sent = set(fields.removeprefix("items(").split(")")[0].split(","))
    assert set().union(*(i.read for i in items)) <= sent


@pytest.mark.parametrize(
    "pattern,expected",
    [
        ("dir/*.json", "**.json"),
        ("a?b*/c", "**/c"),
        ("plain/key.txt", "**plain/key.txt"),
        ("*a{1,2}]\\", "**a\\{1,2\\}\\]\\\\"),
        ("dir/*", None),
        ("a[0-9]*.txt", None),
        ("*" + "é" * 512, None),
        ("*\ud800", None),
    ],
)
def test_match_glob_is_the_documented_form_that_ends_as_the_pattern_does(
    pattern, expected
):
    assert GCSClient.match_glob(pattern) == expected


def test_match_glob_keeps_every_key_sqlite_glob_matches():
    rng = random.Random(0)  # noqa: S311
    fill = {"*": lambda: "".join(rng.choices("ab/]", k=rng.randint(0, 3)))}
    fill["?"] = lambda: rng.choice("ab/]")
    kept = 0
    with closing(sqlite3.connect(":memory:")) as conn:
        for _ in range(2000):
            pattern = "".join(rng.choices("ab/*?{},]\\", k=rng.randint(0, 8)))
            key = "".join(fill[c]() if c in fill else c for c in pattern)
            assert conn.execute("SELECT ? GLOB ?", (key, pattern)).fetchone()[0]
            if glob := GCSClient.match_glob(pattern):
                kept += 1
                # ** and text in which a backslash escapes: the name's ending
                assert glob.startswith("**"), (key, pattern)
                assert key.endswith(re.sub(r"\\(.)", r"\1", glob[2:])), (key, pattern)
    assert kept > 1000


@pytest.mark.parametrize("glob", [None, "**.json"])
@pytest.mark.parametrize("delimiter,sent", [("", None), ("/", "/")])
def test_list_page_sends_its_glob_and_no_empty_delimiter(glob, delimiter, sent):
    client = _make_client()
    client._fs._call = AsyncMock(return_value={})

    sync(
        get_loop(), client._list_page, "dir/", "", None, delimiter=delimiter, glob=glob
    )

    kwargs = client._fs._call.call_args.kwargs
    assert (kwargs["matchGlob"], kwargs["prefix"]) == (glob, "dir/")
    assert kwargs["delimiter"] == sent


@pytest.mark.parametrize("cloud_type", ["gs"], indirect=True)
@pytest.mark.parametrize("version_aware", [True], indirect=True)
def test_gcs_small_reads_share_one_block_request(
    cloud_test_catalog_upload, fetched_bytes
):
    ctc = cloud_test_catalog_upload
    client = ctc.catalog.get_client(ctc.src_uri)
    file = client.upload(b"a" * 4096, "blocks.bin")
    with client.open_object(file, use_cache=False, block_size=1024) as stream:
        for _ in range(8):
            assert stream.read(16) == b"a" * 16
    assert fetched_bytes == [1040, 1]


@pytest.mark.usefixtures("no_gcp_credentials")
@pytest.mark.parametrize("matching", [False, True])
@pytest.mark.parametrize("fs_class", [GCSFileSystem, ExtendedGcsFileSystem])
def test_explicit_cache_token_requires_matching_credentials(
    monkeypatch, matching, fs_class
):
    monkeypatch.setattr(GCSClient, "FS_CLASS", fs_class)
    token = Credentials("cached")
    monkeypatch.setattr(
        "gcsfs.credentials.GoogleCredentials.tokens",
        {("project" if matching else "other", "full_control"): token},
    )
    kwargs = {"anon": False, "token": "cache", "project": "project"}
    if matching:
        assert (
            GCSClient.create_fs(
                **kwargs, skip_instance_cache=True
            ).credentials.credentials
            is token
        )
    else:
        with pytest.raises(DefaultCredentialsError, match="No GCS credentials found"):
            GCSClient.create_fs(**kwargs, skip_instance_cache=True)


@pytest.mark.usefixtures("no_gcp_credentials")
def test_explicit_cache_token_translates_gcsfs_value_error(monkeypatch):
    # gcsfs >= 2026.12 raises ValueError from _connect_cache when no token matches.
    monkeypatch.setattr(
        "gcsfs.credentials.GoogleCredentials._connect_cache",
        lambda self: (_ for _ in ()).throw(
            ValueError("No cached tokens for this project and access level")
        ),
    )
    with pytest.raises(DefaultCredentialsError, match="No GCS credentials found"):
        GCSClient.create_fs(
            anon=False,
            token="cache",  # noqa: S106
            project="project",
            skip_instance_cache=True,
        )


def test_read_of_a_weak_listed_etag_is_left_to_gcsfs(stub_file, monkeypatch):
    monkeypatch.setitem(_METADATA, "etag", 'W/"e1"')
    file = stub_file(version="", etag='W/"e1"')

    assert file._catalog.get_client(file.source).read_checked(file, 2) is None
    assert file.read_bytes(2) == _GZIPPED[:2]


@pytest.mark.usefixtures("no_gcp_credentials")
@pytest.mark.parametrize(
    "env_var",
    [
        "GOOGLE_APPLICATION_CREDENTIALS",
        "CLOUDSDK_CONFIG",
        "DATACHAIN_GCP_CREDENTIALS",
    ],
)
def test_gcs_instance_cache_partitions_by_credential_env(
    monkeypatch, mocker, tmp_path, env_var
):
    from datachain.client.gcs import _GCSFileSystem

    monkeypatch.setattr(_GCSFileSystem, "_cache", {})
    cred_a = Credentials("cred-a")
    cred_b = Credentials("cred-b")

    if env_var == "DATACHAIN_GCP_CREDENTIALS":
        import json

        monkeypatch.setenv(env_var, json.dumps({"client_email": "a@example.com"}))
        mocker.patch(
            "gcsfs.credentials.GoogleCredentials._dict_to_credentials",
            side_effect=lambda token: (
                cred_a if token["client_email"] == "a@example.com" else cred_b
            ),
        )
        fs_a = GCSClient.create_fs()
        monkeypatch.setenv(env_var, json.dumps({"client_email": "b@example.com"}))
        fs_b = GCSClient.create_fs()
    else:
        path_a = str(tmp_path / "a")
        path_b = str(tmp_path / "b")
        mocker.patch(
            "google.auth.default",
            side_effect=[(cred_a, "proj"), (cred_b, "proj")],
        )
        monkeypatch.setenv(env_var, path_a)
        fs_a = GCSClient.create_fs()
        monkeypatch.setenv(env_var, path_b)
        fs_b = GCSClient.create_fs()

    assert fs_a is not fs_b
    assert fs_a.credentials.credentials is cred_a
    assert fs_b.credentials.credentials is cred_b


@pytest.mark.usefixtures("no_gcp_credentials")
@pytest.mark.parametrize("succeeds", [True, False])
def test_concurrent_gcs_create_fs_serializes_adc_discovery_per_key(
    monkeypatch, mocker, succeeds
):
    from concurrent.futures import ThreadPoolExecutor

    from datachain.client.gcs import _GCSFileSystem

    monkeypatch.setattr(_GCSFileSystem, "_cache", {})
    token = Credentials("shared")
    calls = 0
    started = threading.Event()

    def fake_default(*args, **kwargs):
        nonlocal calls
        calls += 1
        started.set()
        threading.Event().wait(0.05)
        if succeeds:
            return token, "proj"
        raise DefaultCredentialsError("No ADC")

    mocker.patch("google.auth.default", side_effect=fake_default)
    barrier = threading.Barrier(6)

    def worker():
        barrier.wait()
        return GCSClient.create_fs()

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _: worker(), range(6)))

    assert calls == 1
    if succeeds:
        assert all(fs is results[0] for fs in results)
        assert results[0].credentials.credentials is token
    else:
        assert all(fs.credentials.token == "anon" for fs in results)  # noqa: S105


@pytest.mark.usefixtures("no_gcp_credentials")
def test_concurrent_gcs_create_fs_does_not_block_unrelated_projects(
    monkeypatch, mocker
):
    from concurrent.futures import ThreadPoolExecutor

    from datachain.client.gcs import _GCSFileSystem

    monkeypatch.setattr(_GCSFileSystem, "_cache", {})
    both_entered = threading.Barrier(2, timeout=5)

    def fake_default(*args, **kwargs):
        both_entered.wait()
        return Credentials("ok"), "proj"

    mocker.patch("google.auth.default", side_effect=fake_default)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(GCSClient.create_fs, project="proj-a")
        f2 = pool.submit(GCSClient.create_fs, project="proj-b")
        fs1, fs2 = f1.result(), f2.result()

    assert fs1 is not fs2
    assert fs1.project == "proj-a"
    assert fs2.project == "proj-b"


@pytest.mark.usefixtures("no_gcp_credentials")
def test_evict_fs_uses_instantiation_lock_and_evicts_only_matching_instance(
    monkeypatch,
):
    from datachain.client.gcs import _evict_fs, _GCSFileSystem

    class _TrackingLock:
        def __init__(self):
            self.entries = 0

        def __enter__(self):
            self.entries += 1
            return self

        def __exit__(self, *args):
            return False

    tracking_lock = _TrackingLock()
    monkeypatch.setattr(_GCSFileSystem, "_cache", {})
    monkeypatch.setattr(
        _GCSFileSystem, "_instantiation_lock", tracking_lock, raising=False
    )

    fs1 = _GCSFileSystem(token="anon", skip_instance_cache=True)  # noqa: S106
    fs2 = _GCSFileSystem(token="anon", skip_instance_cache=True)  # noqa: S106
    token = fs1._fs_token_
    _GCSFileSystem._cache[token] = fs2

    _evict_fs(fs1)
    assert tracking_lock.entries == 1
    assert _GCSFileSystem._cache.get(token) is fs2

    _evict_fs(fs2)
    assert tracking_lock.entries == 2
    assert token not in _GCSFileSystem._cache


def test_evict_fs_works_without_instantiation_lock_on_older_fsspec():
    from typing import ClassVar

    from datachain.client.gcs import _evict_fs

    class _LegacyFS:
        _cache: ClassVar[dict] = {}

        def __init__(self, token):
            self._fs_token_ = token

    fs1 = _LegacyFS("tok")
    fs2 = _LegacyFS("tok")
    _LegacyFS._cache["tok"] = fs2

    _evict_fs(fs1)  # type: ignore[arg-type]
    assert _LegacyFS._cache.get("tok") is fs2

    _evict_fs(fs2)  # type: ignore[arg-type]
    assert "tok" not in _LegacyFS._cache


@pytest.mark.usefixtures("no_gcp_credentials")
def test_gcs_anonymous_client_strips_authorization_header_and_auth(monkeypatch):
    from fsspec.config import conf

    monkeypatch.setitem(
        conf,
        "gs",
        {
            "session_kwargs": {
                "headers": {
                    "Authorization": "Bearer LOCAL-MARKER",
                    "authorization": "Bearer lower-marker",
                    "X-Trace": "keep-me",
                },
                "auth": object(),
                "trust_env": True,
            }
        },
    )

    for kwargs in ({"anon": True}, {"token": "anon"}):
        fs = GCSClient.create_fs(**kwargs, skip_instance_cache=True)
        headers = fs.session_kwargs["headers"]
        assert "auth" not in fs.session_kwargs
        assert fs.session_kwargs["trust_env"] is False
        assert all(k.lower() != "authorization" for k in headers)
        assert headers["Accept-Encoding"] == "gzip"
        assert headers["X-Trace"] == "keep-me"

    monkeypatch.setitem(conf, "gs", {})
    fs_http_auth = GCSClient.create_fs(
        session_kwargs={"headers": {"Authorization": "Bearer MY-TOKEN"}},
        skip_instance_cache=True,
    )
    assert fs_http_auth.session_kwargs["headers"]["Authorization"] == "Bearer MY-TOKEN"
    assert fs_http_auth.session_kwargs["headers"]["Accept-Encoding"] == "gzip"


@pytest.mark.usefixtures("no_gcp_credentials")
def test_gcs_restore_pickle_and_json_recomputes_partition(
    monkeypatch, mocker, tmp_path
):
    import os
    import pickle

    from fsspec.spec import AbstractFileSystem

    from datachain.client.gcs import _GCSFileSystem

    monkeypatch.setattr(_GCSFileSystem, "_cache", {})
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    cred_a = Credentials("identity-a")
    cred_b = Credentials("identity-b")

    def fake_default(*args, **kwargs):
        if os.environ.get("CLOUDSDK_CONFIG") == str(dir_a):
            return cred_a, "proj"
        return cred_b, "proj"

    mocker.patch("google.auth.default", side_effect=fake_default)

    monkeypatch.setenv("CLOUDSDK_CONFIG", str(dir_a))
    fs_a = GCSClient.create_fs()
    assert fs_a.credentials.credentials is cred_a
    raw_pickle = pickle.dumps(fs_a)
    raw_json = fs_a.to_json()

    # Restore via pickle under B, then verify A does not receive B's cached fs.
    _GCSFileSystem._cache.clear()
    monkeypatch.setenv("CLOUDSDK_CONFIG", str(dir_b))
    restored_pickle = pickle.loads(raw_pickle)  # noqa: S301
    assert restored_pickle.credentials.credentials is cred_b

    monkeypatch.setenv("CLOUDSDK_CONFIG", str(dir_a))
    fs_a_after_pickle = GCSClient.create_fs()
    assert fs_a_after_pickle.credentials.credentials is cred_a

    # Same check for fsspec JSON deserialization.
    _GCSFileSystem._cache.clear()
    monkeypatch.setenv("CLOUDSDK_CONFIG", str(dir_b))
    restored_json = AbstractFileSystem.from_json(raw_json)
    assert restored_json.credentials.credentials is cred_b

    monkeypatch.setenv("CLOUDSDK_CONFIG", str(dir_a))
    fs_a_after_json = GCSClient.create_fs()
    assert fs_a_after_json.credentials.credentials is cred_a


@pytest.mark.usefixtures("no_gcp_credentials")
def test_gcs_credential_file_rotation_reloads_credentials(
    monkeypatch, mocker, tmp_path
):
    import os

    from datachain.client.gcs import _GCSFileSystem

    monkeypatch.setattr(_GCSFileSystem, "_cache", {})
    cred_a = Credentials("cred-a")
    cred_b = Credentials("cred-b")

    # 1) Well-known $CLOUDSDK_CONFIG/application_default_credentials.json rotation
    adc_file = tmp_path / "application_default_credentials.json"
    adc_file.write_text('{"id": "a"}')
    mocker.patch(
        "google.auth.default",
        side_effect=lambda *a, **kw: (
            (cred_a, "proj") if '"a"' in adc_file.read_text() else (cred_b, "proj")
        ),
    )
    fs1 = GCSClient.create_fs(anon=False)
    assert fs1.credentials.credentials is cred_a

    adc_file.write_text('{"id": "b", "rotated": true}')
    os.utime(adc_file, (adc_file.stat().st_atime + 10, adc_file.stat().st_mtime + 10))
    fs2 = GCSClient.create_fs(anon=False)
    assert fs2 is not fs1
    assert fs2.credentials.credentials is cred_b

    # 2) Explicit file-path token rotation
    key_file = tmp_path / "credentials.json"
    key_file.write_text('{"id": "a"}')
    mocker.patch(
        "gcsfs.credentials.GoogleCredentials._connect_service",
        side_effect=lambda self, path: setattr(
            self,
            "credentials",
            cred_a if '"a"' in Path(path).read_text() else cred_b,
        ),
        autospec=True,
    )
    fs3 = GCSClient.create_fs(token=str(key_file))
    assert fs3.credentials.credentials is cred_a

    key_file.write_text('{"id": "b", "rotated": true}')
    os.utime(key_file, (key_file.stat().st_atime + 10, key_file.stat().st_mtime + 10))
    fs4 = GCSClient.create_fs(token=str(key_file))
    assert fs4 is not fs3
    assert fs4.credentials.credentials is cred_b


@pytest.mark.usefixtures("no_gcp_credentials")
def test_gcs_conf_defaults_do_not_override_explicit_auth(monkeypatch, mocker):
    from fsspec.config import conf

    explicit = Credentials("explicit")
    monkeypatch.setitem(conf, "gs", {"anon": True})
    fs = GCSClient.create_fs(token=explicit, skip_instance_cache=True)
    assert fs.credentials.credentials is explicit

    adc = Credentials("adc")
    mocker.patch("google.auth.default", return_value=(adc, "proj"))
    monkeypatch.setitem(conf, "gs", {"token": "anon"})
    fs_auth = GCSClient.create_fs(anon=False, skip_instance_cache=True)
    assert fs_auth.credentials.credentials is adc

    with pytest.raises(ValueError, match="anon=False conflicts with token='anon'"):
        GCSClient.create_fs(anon=False, token="anon", skip_instance_cache=True)  # noqa: S106


def test_gcs_reset_adc_state_after_fork_replaces_held_locks():
    from datachain.client import gcs as gcs_mod

    held_state = gcs_mod._ADC_STATE_LOCK
    held_key = gcs_mod._adc_key_lock("fork-key")
    held_state.acquire()
    held_key.acquire()
    try:
        gcs_mod._ADC_FAILURES["fork-key"] = 999999.0
        gcs_mod._reset_adc_state_after_fork()

        assert gcs_mod._ADC_STATE_LOCK is not held_state
        assert gcs_mod._ADC_FAILURES == {}
        new_key_lock = gcs_mod._adc_key_lock("fork-key")
        assert new_key_lock is not held_key
        assert new_key_lock.acquire(blocking=False)
        new_key_lock.release()
    finally:
        held_key.release()
        held_state.release()


@pytest.mark.usefixtures("no_gcp_credentials")
def test_gcs_rejects_anonymous_credentials_and_explicit_cache_miss(monkeypatch):
    with pytest.raises(DefaultCredentialsError, match="No GCS credentials found"):
        GCSClient.create_fs(
            anon=False, token=AnonymousCredentials(), skip_instance_cache=True
        )

    monkeypatch.setattr(
        "gcsfs.credentials.GoogleCredentials.tokens",
        {("other-project", "full_control"): Credentials("other")},
    )
    with pytest.raises(DefaultCredentialsError, match="No GCS credentials found"):
        GCSClient.create_fs(
            token="cache",  # noqa: S106
            project="my-project",
            skip_instance_cache=True,
        )


@pytest.mark.usefixtures("no_gcp_credentials")
def test_gcs_google_default_value_error_is_cached_in_adc_failures(mocker):
    default = mocker.patch(
        "google.auth.default", side_effect=ValueError("project mismatch")
    )
    for _ in range(3):
        fs = GCSClient.create_fs(skip_instance_cache=True)
        assert fs.credentials.token == "anon"  # noqa: S105
    default.assert_called_once()


@pytest.mark.usefixtures("no_gcp_credentials")
def test_gcs_bucket_status_reraises_transport_error(monkeypatch, mocker):
    from google.auth.exceptions import TransportError

    anon_fs = MagicMock()
    anon_fs._call = AsyncMock(side_effect=PermissionError("denied"))
    real_create_fs = GCSClient.create_fs

    def create_fs(**kwargs):
        if kwargs.get("anon") is True:
            return anon_fs
        return real_create_fs(**kwargs)

    monkeypatch.setattr(GCSClient, "create_fs", staticmethod(create_fs))
    mocker.patch(
        "google.auth.default", side_effect=TransportError("mocked DNS failure")
    )

    with pytest.raises(TransportError, match="mocked DNS failure"):
        GCSClient.bucket_status("private")


@pytest.mark.usefixtures("no_gcp_credentials")
@pytest.mark.parametrize(
    "env_var",
    ["DATACHAIN_GCP_CREDENTIALS", "GOOGLE_APPLICATION_CREDENTIALS"],
)
def test_gcs_env_credentials_skip_auto_anon(monkeypatch, tmp_path, env_var):
    from datachain.lib.storage_config import client_configs

    value = (
        '{"client_email": "sa@proj.iam.gserviceaccount.com"}'
        if env_var == "DATACHAIN_GCP_CREDENTIALS"
        else str(tmp_path / "sa.json")
    )
    monkeypatch.setenv(env_var, value)
    probe = MagicMock(side_effect=AssertionError("Should not probe bucket_status"))
    monkeypatch.setattr(GCSClient, "bucket_status", probe)

    session_cfg, list_cfg = client_configs(
        ["gs://public/a.txt"],
        session=None,
        anon=None,
        client_config=None,
        versions=False,
    )
    assert session_cfg.get("anon") is None
    assert list_cfg.get("anon") is None
    probe.assert_not_called()


@pytest.mark.usefixtures("no_gcp_credentials")
@pytest.mark.parametrize("raw_false", ["false", "FALSE", "0", "no"])
def test_gcs_ini_string_boolean_anon_false_consults_adc(monkeypatch, mocker, raw_false):
    from fsspec.config import conf

    cred = Credentials("adc-cred")
    default = mocker.patch("google.auth.default", return_value=(cred, "proj"))
    monkeypatch.setitem(conf, "gs", {"anon": raw_false})
    fs = GCSClient.create_fs(skip_instance_cache=True)
    assert fs.credentials.credentials is cred
    default.assert_called_once()

    monkeypatch.setitem(conf, "gs", {"anon": "true"})
    fs_anon = GCSClient.create_fs(skip_instance_cache=True)
    assert fs_anon.credentials.token == "anon"  # noqa: S105


@pytest.mark.usefixtures("no_gcp_credentials")
def test_gcs_explicit_token_anon_overrides_conf_anon_false_and_env(monkeypatch):
    from fsspec.config import conf

    monkeypatch.setitem(conf, "gs", {"anon": False})
    fs = GCSClient.create_fs(token="anon", skip_instance_cache=True)  # noqa: S106
    assert fs.credentials.token == "anon"  # noqa: S105

    monkeypatch.setitem(conf, "gs", {})
    monkeypatch.setenv(
        "DATACHAIN_GCP_CREDENTIALS", '{"client_email": "sa@example.com"}'
    )
    fs_env = GCSClient.create_fs(token="anon", skip_instance_cache=True)  # noqa: S106
    assert fs_env.credentials.token == "anon"  # noqa: S105


@pytest.mark.usefixtures("no_gcp_credentials")
def test_gcs_restore_token_cache_validates_exact_project_match(monkeypatch):
    import pickle

    from fsspec.spec import AbstractFileSystem

    from datachain.client.gcs import _GCSFileSystem

    monkeypatch.setattr(_GCSFileSystem, "_cache", {})
    tokens = {("proj-a", "full_control"): Credentials("cred-a")}
    monkeypatch.setattr("gcsfs.credentials.GoogleCredentials.tokens", tokens)

    fs = GCSClient.create_fs(token="cache", project="proj-a")  # noqa: S106
    raw_pickle = pickle.dumps(fs)
    raw_json = fs.to_json()

    # Replace cache with only another project's token: restore must fail cleanly.
    _GCSFileSystem._cache.clear()
    tokens.clear()
    tokens[("proj-b", "full_control")] = Credentials("cred-b")

    with pytest.raises(DefaultCredentialsError, match="No GCS credentials found"):
        pickle.loads(raw_pickle)  # noqa: S301
    assert _GCSFileSystem._cache == {}

    with pytest.raises(DefaultCredentialsError, match="No GCS credentials found"):
        AbstractFileSystem.from_json(raw_json)
    assert _GCSFileSystem._cache == {}

    # Also simulate gcsfs >= 2026.12 raising ValueError on cache miss during restore.
    monkeypatch.setattr(
        "gcsfs.credentials.GoogleCredentials._connect_cache",
        lambda self: (_ for _ in ()).throw(ValueError("No cached tokens")),
    )
    with pytest.raises(DefaultCredentialsError, match="No GCS credentials found"):
        AbstractFileSystem.from_json(raw_json)
    assert _GCSFileSystem._cache == {}


@pytest.mark.usefixtures("no_gcp_credentials")
def test_gcs_unrelated_constructor_error_does_not_poison_adc_failures(
    monkeypatch, mocker
):
    from datachain.client.gcs import _ADC_FAILURES, _GCSFileSystem

    class _ExtendedGCS(_GCSFileSystem, ExtendedGcsFileSystem):
        pass

    monkeypatch.setattr(GCSClient, "FS_CLASS", _ExtendedGCS)
    monkeypatch.setattr(_ExtendedGCS, "_cache", {})
    cred = Credentials("adc-ok")
    mocker.patch("google.auth.default", return_value=(cred, "proj"))

    with pytest.raises(ValueError, match="max_workers"):
        GCSClient.create_fs(memmove_max_workers=0, skip_instance_cache=True)
    assert _ADC_FAILURES == {}

    with pytest.raises(ValueError, match="access must be one of"):
        GCSClient.create_fs(access="invalid_scope", skip_instance_cache=True)
    assert _ADC_FAILURES == {}

    fs = GCSClient.create_fs(skip_instance_cache=True)
    assert fs.credentials.credentials is cred


@pytest.mark.usefixtures("no_gcp_credentials")
def test_gcs_anonymous_credentials_object_normalizes_for_url():
    client = GCSClient.from_name(
        "b",
        MagicMock(),
        {"token": AnonymousCredentials(), "skip_instance_cache": True},
    )
    assert client.url("a b.jpg") == "https://storage.googleapis.com/b/a%20b.jpg"


@pytest.mark.usefixtures("no_gcp_credentials")
def test_gcs_bucket_status_propagates_connection_reset_and_500(monkeypatch):
    from gcsfs.retry import HttpError

    anon_fs, auth_fs = MagicMock(), MagicMock()
    anon_fs._call = AsyncMock(side_effect=PermissionError("denied"))

    for err in (
        ConnectionResetError("reset by peer"),
        HttpError({"code": 500, "message": "internal"}),
    ):
        auth_fs._info = AsyncMock(side_effect=err)
        monkeypatch.setattr(
            GCSClient, "create_fs", MagicMock(side_effect=[anon_fs, auth_fs])
        )
        with pytest.raises(type(err)):
            GCSClient.bucket_status("b")


@pytest.mark.usefixtures("no_gcp_credentials")
def test_gcs_anonymous_client_preserves_https_proxy_when_trust_env_enabled(
    monkeypatch,
):
    monkeypatch.setenv("HTTPS_PROXY", "http://corp-proxy.invalid:3128")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)

    fs = GCSClient.create_fs(
        anon=True,
        session_kwargs={"trust_env": True},
        skip_instance_cache=True,
    )
    assert fs.session_kwargs["trust_env"] is False
    assert fs.session_kwargs["proxy"] == "http://corp-proxy.invalid:3128"
    assert fs.session_kwargs["headers"]["Accept-Encoding"] == "gzip"

    monkeypatch.setenv("NO_PROXY", "storage.googleapis.com")
    fs_bypass = GCSClient.create_fs(
        anon=True,
        session_kwargs={"trust_env": True},
        skip_instance_cache=True,
    )
    assert fs_bypass.session_kwargs["trust_env"] is False
    assert "proxy" not in fs_bypass.session_kwargs


@pytest.mark.usefixtures("no_gcp_credentials")
def test_gcs_asynchronous_bool_and_adc_value_error_subclass(monkeypatch):
    from fsspec.config import conf

    from datachain.client.gcs import _ADCValueError

    assert issubclass(_ADCValueError, ValueError)

    monkeypatch.setitem(conf, "gs", {"asynchronous": "false"})
    fs = GCSClient.create_fs(anon=True, skip_instance_cache=True)
    assert fs.asynchronous is False

    monkeypatch.setitem(conf, "gs", {"anon": "invalid-bool"})
    with pytest.raises(ValueError, match="Invalid boolean value"):
        GCSClient.create_fs(skip_instance_cache=True)


@pytest.mark.usefixtures("no_gcp_credentials")
def test_gcs_bucket_status_handles_forbidden_oserror_and_step1_reset(monkeypatch):
    anon_fs, auth_fs = MagicMock(), MagicMock()
    anon_fs._call = AsyncMock(side_effect=OSError("Forbidden: b\nAccess denied"))
    auth_fs._info = AsyncMock(side_effect=OSError("Forbidden: b\nAccess denied"))
    monkeypatch.setattr(
        GCSClient, "create_fs", MagicMock(side_effect=[anon_fs, auth_fs])
    )
    status = GCSClient.bucket_status("b")
    assert status.exists is True
    assert status.access == "denied"

    anon_reset = MagicMock()
    anon_reset._call = AsyncMock(side_effect=ConnectionResetError("reset"))
    monkeypatch.setattr(GCSClient, "create_fs", MagicMock(return_value=anon_reset))
    with pytest.raises(ConnectionResetError):
        GCSClient.bucket_status("b")


def test_gcs_md5_decoded_to_hex_and_absent_fallback():
    import base64

    md5_hex = "d41d8cd98f00b204e9800998ecf8427e"
    md5_b64 = base64.b64encode(bytes.fromhex(md5_hex)).decode()
    client = _make_client()

    with_md5 = {
        "name": "a.txt",
        "size": "5",
        "generation": "7",
        "etag": "e1",
        "md5Hash": md5_b64,
        "updated": "2026-10-01T00:00:00Z",
    }
    assert client._file_row(with_md5).md5 == md5_hex
    assert client.info_to_file(with_md5, "a.txt").md5 == md5_hex

    composite = {k: v for k, v in with_md5.items() if k != "md5Hash"}
    assert client._file_row(composite).md5 == ""
    assert client.info_to_file(composite, "a.txt").md5 == ""


def test_gcs_unpinned_check_unchanged_uses_md5_when_present():
    import base64

    md5_1 = "d41d8cd98f00b204e9800998ecf8427e"
    md5_2 = "098f6bcd4621d373cade4e832627b4f6"
    b64_1 = base64.b64encode(bytes.fromhex(md5_1)).decode()
    b64_2 = base64.b64encode(bytes.fromhex(md5_2)).decode()

    client = _make_client()
    remote_info = {
        "name": "gs://foo/blob.txt",
        "size": 42,
        "etag": "etag-after-acl-change",
        "md5Hash": b64_1,
        "updated": "2024-01-02T00:00:00Z",
    }
    client._fs._info = AsyncMock(return_value=remote_info)

    file = File(source="gs://foo", path="blob.txt", etag="old-etag", md5=md5_1)
    client.check_unchanged(file)
    client.check_unchanged(file, info=remote_info)

    changed_info = {**remote_info, "md5Hash": b64_2}
    client._fs._info = AsyncMock(return_value=changed_info)
    with pytest.raises(FileNotFoundError, match=f"md5 was {md5_1}, now {md5_2}"):
        client.check_unchanged(file)
    with pytest.raises(FileNotFoundError, match=f"md5 was {md5_1}, now {md5_2}"):
        client.check_unchanged(file, info=changed_info)

    composite = File(source="gs://foo", path="blob.txt", etag="old-etag", md5="")
    with pytest.raises(
        FileNotFoundError, match="etag was old-etag, now etag-after-acl-change"
    ):
        client.check_unchanged(composite, info=remote_info)


def test_file_get_hash_uses_md5_when_present():
    g1 = File(source="gs://b", path="a.txt", etag="e1", md5="abc123")
    g2 = File(source="gs://b", path="a.txt", etag="e2", md5="abc123")
    g3 = File(source="gs://b", path="a.txt", etag="e2", md5="def456")
    assert g1.get_hash() == g2.get_hash()
    assert g1.get_hash() != g3.get_hash()

    s1 = File(source="s3://b", path="a.txt", etag="e1")
    s2 = File(source="s3://b", path="a.txt", etag="e2")
    assert s1.get_hash() != s2.get_hash()


def _gen(name, generation, created, deleted=None, updated=None):
    item = {
        "name": name,
        "generation": str(generation),
        "etag": f"e{generation}",
        "size": "1",
        "timeCreated": f"2026-10-01T00:00:0{created}Z",
        "updated": f"2026-10-01T00:00:0{created if updated is None else updated}Z",
    }
    if deleted is not None:
        item["timeDeleted"] = f"2026-10-01T00:00:0{deleted}Z"
    return item


def test_file_row_preserves_noncurrent_metadata_update_time():
    client = _make_client()
    client._fs.version_aware = True

    live = client._file_row(_gen("a", 2, 2, updated=9))
    noncurrent = client._file_row(_gen("a", 1, 1, deleted=2, updated=9))

    assert (live.last_modified.second, noncurrent.last_modified.second) == (9, 9)


def test_rows_for_deleted_objects_from_generations_across_pages():
    client = _make_client()
    client._fs.version_aware = True
    client._fs._call = AsyncMock(
        side_effect=[
            # overwritten at 2, deleted at 3, recreated at 4, deleted at 5
            {"items": [_gen("a", 1, 1, 2)], "nextPageToken": "t"},
            {
                "items": [
                    _gen("a", 2, 2, 3, updated=9),
                    _gen("a", 3, 4, 5),
                    _gen("b", 9, 1),
                ]
            },
        ]
    )

    pages = sync(get_loop(), listing_pages, client)
    rows = [
        (r.path, r.version, r.is_deleted, r.last_modified.second)
        for page in pages
        for r in page.rows
    ]

    assert [page.last for page in pages] == ["a", "b"]
    assert [len(page.rows) for page in pages] == [1, 4]
    assert rows == [
        ("a", "1", False, 1),
        ("a", "2", False, 9),
        ("a", "3", False, 4),
        ("a", "deleted:3", True, 5),
        ("b", "9", False, 1),
    ]


def test_live_generation_prevents_deleted_row_across_pages():
    client = _make_client()
    client._fs.version_aware = True
    client._fs._call = AsyncMock(
        side_effect=[
            # fake-gcs-server lists the current generation first
            {"items": [_gen("a", 2, 2), _gen("a", 1, 1, 2)], "nextPageToken": "t"},
            {"items": [_gen("b", 3, 1)]},
        ]
    )

    pages = sync(get_loop(), listing_pages, client)

    rows = [(r.path, r.version, r.is_deleted) for page in pages for r in page.rows]
    assert sorted(rows) == [("a", "1", False), ("a", "2", False), ("b", "3", False)]


@pytest.mark.parametrize(
    "items,expected",
    [
        ([_gen("a", 1, 1, 2), _gen("a", 3, 3)], []),
        ([_gen("a", 10, 2, 3), _gen("a", 20, 3), _gen("a", 30, 1, 2)], []),
        ([_gen("a", 10, 4, 5), _gen("a", 30, 1, 2)], [("deleted:10", 5)]),
        ([_gen("a", 9, 1, 5), _gen("a", 10, 2, 5)], [("deleted:10", 5)]),
        ([_gen("a", 10, 2, 5), _gen("a", 9, 1, 5)], [("deleted:10", 5)]),
    ],
)
def test_deleted_fact_does_not_assume_complete_or_chronological_generations(
    items, expected
):
    client = _make_client()
    client._fs.version_aware = True
    client._fs._call = AsyncMock(return_value={"items": items})
    pages = sync(get_loop(), listing_pages, client)
    assert [
        (row.version, row.last_modified.second)
        for page in pages
        for row in page.rows
        if row.is_deleted
    ] == expected


def test_live_generation_after_empty_page_prevents_deleted_row():
    client = _make_client()
    client._fs.version_aware = True
    client._fs._call = AsyncMock(
        side_effect=[
            {"items": [_gen("a", 1, 1, 2)], "nextPageToken": "one"},
            {"items": [], "nextPageToken": "two"},
            {"items": [_gen("a", 3, 3)]},
        ]
    )
    pages = sync(get_loop(), listing_pages, client)
    assert not any(row.is_deleted for page in pages for row in page.rows)


def test_page_past_hi_holds_no_generation():
    client = _make_client()
    client._fs.version_aware = True
    client._fs._call = AsyncMock(
        return_value={
            "items": [_gen("a", 1, 1, 2)],
            "prefixes": ["z/"],
            "nextPageToken": "t",
        }
    )

    page = sync(get_loop(), client._list_page, "", "", None, "b")

    assert [(r.path, r.version, r.is_deleted) for r in page.rows] == [
        ("a", "1", False),
        ("a", "deleted:1", True),
    ]


def _random_generations(rng):
    """Generations of random names: each is overwritten or deleted after a
    while, or stays live; and the rows for deleted objects they make."""
    t0, items, deletes, generation = (
        datetime(2026, 10, 1, tzinfo=UTC),
        [],
        [],
        0,
    )
    for name in sorted(
        {"".join(rng.choices("ab0123", k=rng.randint(1, 5))) for _ in range(150)}
    ):
        t = 0
        count = rng.choice([1, 1, 2, 4, 9])
        for i in range(count):
            generation += 1
            item = {
                "name": name,
                "generation": str(generation),
                "etag": "e",
                "size": "1",
            }
            item["timeCreated"] = item["updated"] = (
                t0 + timedelta(seconds=t)
            ).isoformat()
            t += 1
            if i < count - 1 or rng.random() < 0.5:
                deleted = rng.random() < 0.5 or i == count - 1
                item["timeDeleted"] = (t0 + timedelta(seconds=t)).isoformat()
                if deleted:
                    t += 1  # the next generation comes later
            items.append(item)
        if items[-1].get("timeDeleted"):
            deletes.append((name, f"deleted:{generation}"))
    return items, deletes


@pytest.mark.parametrize("seed", range(20))
def test_rows_for_deleted_objects_survive_ranges_that_split_in_flight(seed, mocker):
    mocker.patch("datachain.client.ranges.LIST_WORKERS", 8)
    mocker.patch("datachain.client.ranges.YOUNG_PAGES", 1)
    rng = random.Random(seed)  # noqa: S311
    items, deletes = _random_generations(rng)

    async def call(*_, **query):
        await asyncio.sleep(rng.random() / 200)
        start, end = query["startOffset"], query["endOffset"]
        chosen = [
            d
            for d in items
            if (start is None or d["name"] >= start)
            and (end is None or d["name"] < end)
        ]
        at, size = int(query["pageToken"] or 0), query["maxResults"]
        page = {"items": chosen[at : at + size]}
        if at + size < len(chosen):
            page["nextPageToken"] = str(at + size)
        return page

    client = _make_client()
    client._fs.version_aware = True
    client._fs._call = call
    client.LIST_PAGE_SIZE = 4

    async def listed():
        return [r async for page in client.scandir("") for r in page]

    rows = sync(get_loop(), listed)

    assert sorted((r.path, r.version) for r in rows if not r.is_deleted) == sorted(
        (d["name"], d["generation"]) for d in items
    )
    assert sorted((r.path, r.version) for r in rows if r.is_deleted) == sorted(deletes)


def test_checked_file_reduce_preserves_md5():
    from datachain.client.fsspec import _CheckedFile

    client = _make_client()
    file = File(
        source="gs://foo",
        path="blob.txt",
        size=42,
        etag="e1",
        md5="d41d8cd98f00b204e9800998ecf8427e",
        version="",
    )
    stream = _CheckedFile(client, file, AsyncMock(), loc=4, cache_type="none")
    reopen, args = stream.__reduce__()
    assert reopen == client._checked_file
    assert args[0].md5 == file.md5
    assert args[0].etag == file.etag

    class IntMd5File(File):
        md5: int = 17  # type: ignore[assignment]

    custom = IntMd5File(
        source="gs://foo", path="blob.txt", size=42, etag="e1", md5=17, version=""
    )
    custom_stream = _CheckedFile(client, custom, AsyncMock(), loc=0, cache_type="none")
    _, custom_args = custom_stream.__reduce__()
    assert custom_args[0].md5 == ""
    assert custom_args[0].etag == "e1"


@pytest.mark.parametrize(
    "goog_hash",
    [
        "crc32c=AAAAAA==, md5=1B2M2Y8AsgTpgAmY7PhCfg==",
        ["crc32c=AAAAAA==", "md5=1B2M2Y8AsgTpgAmY7PhCfg=="],
    ],
    ids=["single-header", "multiple-headers"],
)
def test_checked_read_unpinned_gcs_uses_x_goog_hash_md5_on_etag_change(
    stub_client, stub_file, monkeypatch, mocker, goog_hash
):
    md5_hex = "d41d8cd98f00b204e9800998ecf8427e"
    monkeypatch.setitem(_MEDIA_HEADERS, "ETag", '"etag-after-metadata-edit"')
    monkeypatch.setitem(_MEDIA_HEADERS, "x-goog-hash", goog_hash)
    file = stub_file(version="", etag="e1", md5=md5_hex)
    requests = mocker.spy(aiohttp.ClientSession, "_request")

    assert stub_client.read_checked(file) == _GZIPPED
    assert stub_client.read_checked(file, 16) == _GZIPPED[:16]
    assert file.read_bytes() == _GZIPPED
    assert all(_is_media(call) for call in requests.call_args_list)


def test_checked_read_unpinned_gcs_fails_when_x_goog_hash_md5_differs(
    stub_client, stub_file, monkeypatch
):
    import base64

    md5_old = "d41d8cd98f00b204e9800998ecf8427e"
    md5_new = "098f6bcd4621d373cade4e832627b4f6"
    b64_new = base64.b64encode(bytes.fromhex(md5_new)).decode()
    monkeypatch.setitem(_MEDIA_HEADERS, "ETag", '"e1"')
    monkeypatch.setitem(
        _MEDIA_HEADERS, "x-goog-hash", f"crc32c=AAAAAA==, md5={b64_new}"
    )
    file = stub_file(version="", etag="e1", md5=md5_old)

    with pytest.raises(FileNotFoundError, match=f"md5 was {md5_old}, now {md5_new}"):
        stub_client.read_checked(file)


def test_checked_read_unpinned_gcs_falls_back_when_x_goog_hash_lacks_md5(
    stub_client, stub_file, monkeypatch
):
    import base64

    md5_hex = "d41d8cd98f00b204e9800998ecf8427e"
    md5_b64 = base64.b64encode(bytes.fromhex(md5_hex)).decode()
    monkeypatch.setitem(_MEDIA_HEADERS, "x-goog-hash", "crc32c=AAAAAA==")

    # Composite object (md5=""): strong etag validates directly.
    composite = stub_file(version="", etag="e1", md5="")
    monkeypatch.setitem(_MEDIA_HEADERS, "ETag", '"e1"')
    assert stub_client.read_checked(composite) == _GZIPPED
    monkeypatch.setitem(_MEDIA_HEADERS, "ETag", '"e2"')
    with pytest.raises(FileNotFoundError, match="etag was e1, now e2"):
        stub_client.read_checked(composite)

    # Non-composite object whose response lacks md5=: matching strong etag succeeds,
    # while a changed etag returns None so gcsfs verifies md5Hash via JSON metadata.
    file = stub_file(version="", etag="e1", md5=md5_hex)
    monkeypatch.setitem(_MEDIA_HEADERS, "ETag", '"e1"')
    assert stub_client.read_checked(file) == _GZIPPED

    monkeypatch.setitem(_MEDIA_HEADERS, "ETag", '"etag-after-metadata-edit"')
    monkeypatch.setitem(_METADATA, "etag", "etag-after-metadata-edit")
    monkeypatch.setitem(_METADATA, "md5Hash", md5_b64)
    assert stub_client.read_checked(file) is None
    assert file.read_bytes() == _GZIPPED

    # Overwritten with a composite object (no md5Hash in metadata): gcsfs fails.
    monkeypatch.setitem(_METADATA, "md5Hash", None)
    assert stub_client.read_checked(file) is None
    with pytest.raises(FileNotFoundError, match=f"md5 was {md5_hex}, now "):
        file.read_bytes()


def test_file_subclass_overriding_md5_keeps_etag_hash():
    class IntMd5File(File):
        md5: int = 17  # type: ignore[assignment]

    class TaggedFile(File):
        md5: str = "n/a"

    a1 = IntMd5File(source="gs://b", path="a.txt", etag="e1", md5=17)
    a2 = IntMd5File(source="gs://b", path="a.txt", etag="e2", md5=17)
    assert a1.get_hash() != a2.get_hash()

    t1 = TaggedFile(source="gs://b", path="a.txt", etag="e1", md5="same")
    t2 = TaggedFile(source="gs://b", path="a.txt", etag="e2", md5="same")
    assert t1.get_hash() != t2.get_hash()
