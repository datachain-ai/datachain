import asyncio
import os
import pickle
import threading
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from xml.etree.ElementTree import fromstring

import pytest
from adlfs import AzureBlobFileSystem
from azure.core import MatchConditions
from azure.core.exceptions import (
    ClientAuthenticationError,
    HttpResponseError,
    IncompleteReadError,
    ResourceNotFoundError,
    ServiceRequestError,
    ServiceResponseError,
)
from fsspec.asyn import sync
from fsspec.callbacks import DEFAULT_CALLBACK

from datachain.asyn import get_loop
from datachain.cache import Cache
from datachain.client.azure import AzureClient, _close_response
from datachain.lib.file import File, FileRow

_FAKE_SAS = "https://account.blob.core.windows.net/mycontainer/blob.txt?sv=x&sig=y"
_VER = "ver-abc-123"
_INFO = {
    "name": "az://mycontainer/blob.txt",
    "size": 42,
    "etag": '"abc123"',
    "last_modified": datetime(2024, 1, 1, tzinfo=UTC),
}


@pytest.fixture(autouse=True)
def _one_process(mocker):
    mocker.patch("datachain.client.listing_worker.LIST_PROCESSES", 0)  # mocks stay here


def _make_client() -> AzureClient:
    client = AzureClient("mycontainer", {}, MagicMock())
    client._fs = MagicMock()
    client._fs.sign.return_value = _FAKE_SAS
    client._fs._info = AsyncMock(return_value=_INFO)
    client._fs._get_file = AsyncMock(return_value=None)
    return client


def test_url_versioned_versionid_exactly_once():
    result = _make_client().url("blob.txt", version_id=_VER)
    assert result.count("versionid=") == 1
    assert result.endswith(f"&versionid={_VER}")


def test_url_versioned_sign_called_with_embedded_versionid():
    client = _make_client()
    client.url("blob.txt", version_id=_VER)
    assert f"?versionid={_VER}" in client._fs.sign.call_args[0][0]


def test_url_unversioned_no_versionid_in_result():
    assert "versionid" not in _make_client().url("blob.txt")


def test_url_unversioned_sign_called_with_clean_path():
    client = _make_client()
    client.url("blob.txt")
    assert "?" not in client._fs.sign.call_args[0][0]


@pytest.mark.parametrize("char", ["?", "#", "?versionid="])
def test_url_key_forwarded_to_sign(char):
    client = _make_client()
    client.url(f"blob{char}file.txt", version_id=_VER)
    path_arg = client._fs.sign.call_args[0][0]
    assert f"blob{char}file.txt" in path_arg
    assert f"?versionid={_VER}" in path_arg


# Runs real adlfs._url; only generate_blob_sas is mocked.
@pytest.mark.parametrize(
    "char",
    [
        "?",
        "#",
        pytest.param(
            "?versionid=",
            marks=pytest.mark.xfail(
                reason="adlfs.split_path truncates key at '?versionid=' (FOLLOW-UP §4)",
                strict=True,
            ),
        ),
    ],
)
def test_url_blob_name_and_version_reach_sdk(char):
    client, _service_client, bc = _make_client_sdk()
    encoded = char.replace("#", "%23").replace("?", "%3F").replace("=", "%3D")
    bc.url = f"https://account.blob.core.windows.net/mycontainer/blob{encoded}file.txt"

    def _real_sign(path, expiration=3600, **kwargs):
        return sync(
            get_loop(), AzureBlobFileSystem._url, client._fs, path, expiration, **kwargs
        )

    client._fs.sign = _real_sign

    with patch("adlfs.spec.generate_blob_sas", return_value="sv=x&sig=y") as mock_sas:
        client.url(f"blob{char}file.txt", version_id=_VER)
        assert mock_sas.call_args[1]["blob_name"] == f"blob{char}file.txt"
        assert mock_sas.call_args[1].get("version_id") == _VER


_xfail_versionid_in_key = pytest.mark.xfail(
    reason="adlfs.split_path misparses '?versionid=' in key name",
    strict=False,
)

_DETAILS_MOCK = [
    {
        "name": "mycontainer/blob.txt",
        "size": 42,
        "type": "file",
        "etag": '"abc123"',
        "last_modified": datetime(2024, 1, 1, tzinfo=UTC),
    }
]


def _make_client_sdk():
    """AzureClient whose _info/_get_file run real adlfs code with
    service_client mocked at the Azure SDK boundary."""
    bc = AsyncMock()
    bc.__aenter__ = AsyncMock(return_value=bc)
    bc.__aexit__ = AsyncMock(return_value=False)
    blob_props = MagicMock()
    blob_props.has_key.side_effect = lambda k: (
        k in {"container", "name", "size", "etag", "last_modified"}
    )
    blob_props.container = "mycontainer"
    blob_props.name = "blob.txt"
    blob_props.size = 42
    blob_props.etag = '"abc123"'
    blob_props.last_modified = datetime(2024, 1, 1, tzinfo=UTC)
    blob_props.metadata = None
    bc.get_blob_properties = AsyncMock(return_value=blob_props)
    stream = AsyncMock()
    stream.readinto = AsyncMock()
    bc.download_blob = AsyncMock(return_value=stream)

    service_client = MagicMock()
    service_client.get_blob_client.return_value = bc

    mock_fs = MagicMock()
    mock_fs.version_aware = True
    mock_fs.dircache = {}
    mock_fs._ls_from_cache = MagicMock(return_value=None)
    mock_fs._strip_protocol.side_effect = AzureBlobFileSystem._strip_protocol
    mock_fs.service_client = service_client
    mock_fs._details = AsyncMock(return_value=_DETAILS_MOCK)
    mock_fs.split_path = lambda path, **kw: AzureBlobFileSystem.split_path(
        mock_fs, path, **kw
    )
    mock_fs.connection_string = None
    mock_fs.account_name = "testaccount"
    mock_fs.account_key = "dGVzdA=="
    mock_fs._timeout_kwargs = {}

    async def _real_info(path, refresh=False, **kwargs):
        return await AzureBlobFileSystem._info(mock_fs, path, refresh=refresh, **kwargs)

    async def _real_get_file(
        rpath,
        lpath,
        recursive=False,
        delimiter="/",
        callback=None,
        max_concurrency=None,
        **kwargs,
    ):
        return await AzureBlobFileSystem._get_file(
            mock_fs,
            rpath,
            lpath,
            recursive=recursive,
            delimiter=delimiter,
            callback=callback,
            max_concurrency=max_concurrency,
            **kwargs,
        )

    mock_fs._info = _real_info
    mock_fs._get_file = _real_get_file

    client = AzureClient("mycontainer", {}, MagicMock())
    client._fs = mock_fs
    return client, service_client, bc


@pytest.mark.parametrize(
    "char",
    [
        "?",
        "#",
        pytest.param("?versionid=", marks=_xfail_versionid_in_key),
    ],
)
def test_get_file_info_key_and_version(char):
    client, service_client, bc = _make_client_sdk()
    client.get_file_info(f"blob{char}file.txt", version_id=_VER)
    container, path = service_client.get_blob_client.call_args[0]
    assert container == "mycontainer"
    assert path == f"blob{char}file.txt"
    assert bc.get_blob_properties.call_args[1].get("version_id") == _VER


@pytest.mark.parametrize(
    "char",
    [
        "?",
        "#",
        pytest.param("?versionid=", marks=_xfail_versionid_in_key),
    ],
)
def test_get_size_key_and_version(char):
    client, service_client, bc = _make_client_sdk()
    sync(
        get_loop(),
        client.get_size,
        File(source="az://mycontainer", path=f"blob{char}file.txt", version=_VER),
    )
    container, path = service_client.get_blob_client.call_args[0]
    assert container == "mycontainer"
    assert path == f"blob{char}file.txt"
    assert bc.get_blob_properties.call_args[1].get("version_id") == _VER


@pytest.mark.parametrize(
    "char",
    [
        "?",
        "#",
        pytest.param("?versionid=", marks=_xfail_versionid_in_key),
    ],
)
def test_get_current_etag_key_and_version(char):
    client, service_client, bc = _make_client_sdk()
    sync(
        get_loop(),
        client.get_current_etag,
        File(source="az://mycontainer", path=f"blob{char}file.txt", version=_VER),
    )
    container, path = service_client.get_blob_client.call_args[0]
    assert container == "mycontainer"
    assert path == f"blob{char}file.txt"
    assert bc.get_blob_properties.call_args[1].get("version_id") == _VER


@pytest.mark.parametrize(
    "char",
    [
        "?",
        "#",
        pytest.param("?versionid=", marks=_xfail_versionid_in_key),
    ],
)
def test_get_file_key_and_version(char):
    client, service_client, bc = _make_client_sdk()
    sync(
        get_loop(),
        client.get_file,
        f"az://mycontainer/blob{char}file.txt",
        os.devnull,
        DEFAULT_CALLBACK,
        version_id=_VER,
    )
    container, path = service_client.get_blob_client.call_args[0]
    assert container == "mycontainer"
    assert path == f"blob{char}file.txt"
    assert bc.download_blob.call_args[1].get("version_id") == _VER


def test_put_in_cache_pinned_version_still_checks_etag():
    client, _, bc = _make_client_sdk()
    file = File(
        source="az://mycontainer", path="blob.txt", version=_VER, etag="stale-etag"
    )

    with pytest.raises(FileNotFoundError, match="changed on the source"):
        client.put_in_cache(file)
    bc.download_blob.assert_not_called()


def test_blob_name_is_decoded():
    client = AzureClient("container", {}, None)
    client._fs = MagicMock(version_aware=True)
    blob = fromstring(  # noqa: S314
        "<Blob><Name Encoded='true'>a%01b</Name><VersionId>v1</VersionId>"
        "<IsCurrentVersion>true</IsCurrentVersion><Properties>"
        "<Last-Modified>Wed, 30 Sep 2026 23:00:00 GMT</Last-Modified>"
        "<Etag>0x8DC</Etag><Content-Length>7</Content-Length></Properties></Blob>"
    )
    assert client._blob_name(blob) == "a\x01b"
    assert client._file_row(blob, "a\x01b") == FileRow(
        source="az://container",
        path="a\x01b",
        etag="0x8DC",
        version="v1",
        last_modified=datetime(2026, 9, 30, 23, tzinfo=UTC),
        size=7,
    )


@pytest.mark.parametrize(
    "version_aware,include",
    [(True, ["metadata", "versions"]), (False, ["metadata"])],
)
def test_listing_asks_for_versions_only_when_version_aware(version_aware, include):
    _, container, _ = _listed("", version_aware)

    assert container.list_blob_names.call_args.kwargs["include"] == include


def _blob(name: str, resource_type: str = "", metadata: str = "") -> str:
    return (
        f"<Blob><Name>{name}</Name><Properties>"
        "<Last-Modified>Wed, 30 Sep 2026 23:00:00 GMT</Last-Modified>"
        f"<Etag>0x8DC</Etag><Content-Length>1</Content-Length>{resource_type}"
        f"</Properties><Metadata>{metadata}</Metadata></Blob>"
    )


def _listed(blobs: str, version_aware: bool = False) -> tuple[AzureClient, Any, list]:
    page = fromstring(  # noqa: S314
        f"<EnumerationResults><Blobs>{blobs}</Blobs></EnumerationResults>"
    )

    class Pages:
        _response = page
        continuation_token = None
        done = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self.done:
                raise StopAsyncIteration
            self.done = True
            return page

    container = MagicMock()
    container.__aenter__ = AsyncMock(return_value=container)
    container.__aexit__ = AsyncMock(return_value=False)
    container.list_blob_names.return_value.by_page.return_value = Pages()
    client = AzureClient("mycontainer", {}, MagicMock())
    client._fs = MagicMock(version_aware=version_aware)
    client._fs.service_client.get_container_client.return_value = container

    async def list_all():
        return [f.path async for page in client.scandir("") for f in page]

    return client, container, sync(get_loop(), list_all)


@pytest.mark.parametrize("resource_type", ["", "<ResourceType>file</ResourceType>"])
def test_hierarchical_namespace_lists_out_of_key_order(resource_type):
    client, _, _ = _listed(_blob("a", resource_type))

    assert client._lists_in_key_order() is (not resource_type)


def test_hierarchical_namespace_directories_are_not_files():
    directory = "<ResourceType>directory</ResourceType>"
    file = "<ResourceType>file</ResourceType>"
    blobs = [
        _blob("dir", directory),
        _blob("dir/f1", file),
        _blob("dir/sub", directory),
        _blob("dir/sub/f2", file),
    ]

    _, _, paths = _listed("".join(blobs))

    assert paths == ["dir/f1", "dir/sub/f2"]


def test_hadoop_folder_markers_are_not_files():
    marker = "<hdi_isfolder>true</hdi_isfolder>"
    blobs = [
        _blob("year=2008", metadata=marker),
        _blob("year=2008/month=1", metadata=marker),
        _blob("year=2008/month=1/part-0.parquet"),
    ]

    _, _, paths = _listed("".join(blobs))

    assert paths == ["year=2008/month=1/part-0.parquet"]


class _FakeResponse:
    def __init__(self, status_code: int, headers: dict[str, Any]):
        self.status_code = status_code
        self.headers = headers
        self.closed = False

    async def close(self) -> None:
        self.closed = True


class _FakeStream:
    def __init__(self, body: bytes):
        self._body = body
        self.read_count = 0

    def __aiter__(self):
        self._done = False
        return self

    async def __anext__(self) -> bytes:
        if self._done:
            raise StopAsyncIteration
        self._done = True
        self.read_count += 1
        return self._body


def _make_checked_client(
    *,
    version_aware: bool = True,
    timeout_kwargs: dict[str, Any] | None = None,
    blocksize: int = 50 * 2**20,
    download_fn=None,
    head_fn=None,
):
    bc = AsyncMock()
    bc.__aenter__ = AsyncMock(return_value=bc)
    bc.__aexit__ = AsyncMock(return_value=False)
    bc._client = MagicMock()
    bc._client.blob = MagicMock()
    bc._client.blob.download = AsyncMock(side_effect=download_fn)
    bc.get_blob_properties = AsyncMock(side_effect=head_fn)

    service_client = MagicMock()
    service_client.require_encryption = False
    service_client.key_encryption_key = None
    service_client.key_resolver_function = None
    service_client.get_blob_client.return_value = bc

    mock_fs = MagicMock()
    mock_fs.loop = get_loop()
    mock_fs.version_aware = version_aware
    mock_fs.default_block_size = None
    mock_fs.blocksize = blocksize
    mock_fs._timeout_kwargs = timeout_kwargs or {}
    mock_fs._strip_protocol.side_effect = AzureBlobFileSystem._strip_protocol
    mock_fs.split_path = lambda path, **kw: AzureBlobFileSystem.split_path(
        mock_fs, path, **kw
    )
    mock_fs.service_client = service_client

    cache = MagicMock()
    cache.get_path.return_value = None
    client = AzureClient("mycontainer", {}, cache)
    client._fs = mock_fs
    return client, service_client, bc


def _download_answer(
    body: bytes,
    *,
    status: int = 200,
    headers: dict[str, Any] | None = None,
    responses: list[_FakeResponse] | None = None,
    streams: list[_FakeStream] | None = None,
):
    async def download(**kwargs):
        hdrs = {"ETag": '"abc123"', "Content-Length": str(len(body))}
        if headers is not None:
            hdrs.update(headers)
        resp = _FakeResponse(status, hdrs)
        stream = _FakeStream(body)
        if responses is not None:
            responses.append(resp)
        if streams is not None:
            streams.append(stream)
        pipeline_resp = MagicMock(http_response=resp)
        cls = kwargs.get("cls")
        return cls(pipeline_resp, stream, hdrs) if cls else stream

    return download


def test_checked_read_versioned_sends_version_if_match_and_no_decompress():
    responses: list[_FakeResponse] = []
    client, service_client, bc = _make_checked_client(
        timeout_kwargs={"timeout": 30, "read_timeout": 10},
        download_fn=_download_answer(
            b"meow",
            headers={"x-ms-version-id": _VER},
            responses=responses,
        ),
    )
    file = File(
        source="az://mycontainer",
        path="blob.txt",
        size=4,
        etag="abc123",
        version=_VER,
    )

    assert client.read_checked(file) == b"meow"
    service_client.get_blob_client.assert_called_once_with("mycontainer", "blob.txt")
    kwargs = bc._client.blob.download.call_args.kwargs
    assert kwargs["version_id"] == _VER
    assert kwargs["range"] is None
    assert kwargs["headers"] == {"If-Match": '"abc123"'}
    assert kwargs["decompress"] is False
    assert kwargs["timeout"] == 30
    assert kwargs["read_timeout"] == 10
    assert responses[0].closed


@pytest.mark.parametrize("blob_name", ["?", "dir/a ?#b.txt"])
def test_checked_read_preserves_question_mark_in_blob_name(blob_name):
    client, service_client, _ = _make_checked_client(
        download_fn=_download_answer(b"meow", headers={"x-ms-version-id": _VER}),
    )
    file = File(
        source="az://mycontainer",
        path=blob_name,
        size=4,
        etag="abc123",
        version=_VER,
    )

    assert client.read_checked(file) == b"meow"
    service_client.get_blob_client.assert_called_once_with("mycontainer", blob_name)


@pytest.mark.parametrize(
    "failure,match",
    [
        ("412", r"changed .* \(etag was abc123, now another\)"),
        ("different_etag", r"changed .* \(etag was abc123, now other\)"),
    ],
)
def test_checked_read_versioned_stale_etag_fails(failure, match):
    responses: list[_FakeResponse] = []
    streams: list[_FakeStream] = []
    if failure == "412":
        err = HttpResponseError(message="ConditionNotMet")
        err.status_code = 412
        download_fn = AsyncMock(side_effect=err)
    else:
        download_fn = _download_answer(
            b"MEOW",
            headers={"ETag": '"other"', "x-ms-version-id": _VER},
            responses=responses,
            streams=streams,
        )
    client, _, _ = _make_checked_client(download_fn=download_fn)
    file = File(
        source="az://mycontainer",
        path="blob.txt",
        size=4,
        etag="abc123",
        version=_VER,
    )

    with pytest.raises(FileNotFoundError, match=match):
        client.read_checked(file)
    if responses:
        assert responses[0].closed
        assert streams[0].read_count == 0


def test_checked_read_mismatched_version_id_raises_oserror_without_reading_body():
    responses: list[_FakeResponse] = []
    streams: list[_FakeStream] = []
    client, _, _ = _make_checked_client(
        download_fn=_download_answer(
            b"meow",
            headers={"x-ms-version-id": "v2"},
            responses=responses,
            streams=streams,
        )
    )
    file = File(
        source="az://mycontainer",
        path="blob.txt",
        size=4,
        etag="abc123",
        version=_VER,
    )

    with pytest.raises(OSError, match=r"unexpected response.*version 'v2'") as error:
        client.read_checked(file)
    assert not isinstance(error.value, FileNotFoundError)
    assert responses[0].closed
    assert streams[0].read_count == 0


def test_checked_head_mismatched_version_id_raises_oserror():
    props = MagicMock(version_id="v2", etag='"abc123"', size=4)
    client, _, bc = _make_checked_client(head_fn=AsyncMock(return_value=props))
    file = File(
        source="az://mycontainer",
        path="blob.txt",
        size=4,
        etag="abc123",
        version=_VER,
    )

    with (
        client._open_remote(file) as stream,
        pytest.raises(OSError, match=r"unexpected response to a HEAD.*'v2'") as error,
    ):
        stream.read(0)
    assert not isinstance(error.value, FileNotFoundError)
    kwargs = bc.get_blob_properties.call_args.kwargs
    assert kwargs["version_id"] == _VER
    assert kwargs["etag"] == '"abc123"'
    assert kwargs["match_condition"] == MatchConditions.IfNotModified


@pytest.mark.parametrize("etag_header", [None, "", '""', 'W/"abc123"'])
def test_checked_read_no_strong_etag_checks_with_head(etag_header):
    responses: list[_FakeResponse] = []
    head_props = MagicMock(version_id=_VER, etag='"abc123"', size=4)

    async def download(**kwargs):
        hdrs: dict[str, Any] = {"Content-Length": "4", "x-ms-version-id": _VER}
        if etag_header is not None:
            hdrs["ETag"] = etag_header
        resp = _FakeResponse(200, hdrs)
        responses.append(resp)
        return kwargs["cls"](MagicMock(http_response=resp), _FakeStream(b"meow"), hdrs)

    client, _, bc = _make_checked_client(
        download_fn=download,
        head_fn=AsyncMock(return_value=head_props),
    )
    file = File(source="az://mycontainer", path="blob.txt", size=4, etag="abc123")

    assert client.read_checked(file) == b"meow"
    assert bc.get_blob_properties.await_count == 1
    assert bc.get_blob_properties.call_args.kwargs["version_id"] == _VER
    assert responses[0].closed

    head_props.etag = '"changed"'
    with pytest.raises(FileNotFoundError, match=r"etag was abc123, now changed"):
        client.read_checked(file)


def test_checked_read_versioned_with_no_version_and_no_etag_fails_without_reading():
    responses: list[_FakeResponse] = []
    streams: list[_FakeStream] = []

    async def download(**kwargs):
        hdrs = {"Content-Length": "4"}
        resp = _FakeResponse(200, hdrs)
        stream = _FakeStream(b"MEOW")
        responses.append(resp)
        streams.append(stream)
        return kwargs["cls"](MagicMock(http_response=resp), stream, hdrs)

    client, _, bc = _make_checked_client(download_fn=download)
    file = File(
        source="az://mycontainer",
        path="blob.txt",
        size=4,
        etag="abc123",
        version=_VER,
    )

    with pytest.raises(FileNotFoundError, match=r"etag was abc123, now unknown"):
        client.read_checked(file)
    assert responses[0].closed
    assert streams[0].read_count == 0
    bc.get_blob_properties.assert_not_awaited()


def test_checked_read_no_etag_and_no_length_reads_no_body():
    responses: list[_FakeResponse] = []
    streams: list[_FakeStream] = []

    async def download(**kwargs):
        hdrs: dict[str, Any] = {}
        resp = _FakeResponse(200, hdrs)
        stream = _FakeStream(b"meow")
        responses.append(resp)
        streams.append(stream)
        return kwargs["cls"](MagicMock(http_response=resp), stream, hdrs)

    client, _, bc = _make_checked_client(download_fn=download)
    file = File(source="az://mycontainer", path="blob.txt", size=4, etag="abc123")

    assert client.read_checked(file) is None
    assert responses[0].closed
    assert streams[0].read_count == 0
    bc.get_blob_properties.assert_not_awaited()


def test_checked_stream_pins_version_from_first_get_and_across_pickle(monkeypatch):
    calls: list[dict[str, Any]] = []
    data = b"0123456789"

    async def download(**kwargs):
        calls.append(dict(kwargs))
        rng = kwargs["range"].removeprefix("bytes=")
        start, end = map(int, rng.split("-"))
        chunk = data[start : end + 1]
        hdrs = {
            "ETag": '"abc123"',
            "Content-Range": f"bytes {start}-{start + len(chunk) - 1}/{len(data)}",
            "Content-Length": str(len(chunk)),
            "x-ms-version-id": _VER,
        }
        resp = _FakeResponse(206, hdrs)
        return kwargs["cls"](MagicMock(http_response=resp), _FakeStream(chunk), hdrs)

    client, _, _ = _make_checked_client(download_fn=download)
    file = File(source="az://mycontainer", path="blob.txt", size=10, etag="abc123")

    with client._open_remote(file, block_size=2) as stream:
        assert stream.read(2) == b"01"
        assert calls[0]["version_id"] is None
        assert calls[0]["headers"] == {"If-Match": '"abc123"'}
        stream.seek(4)
        assert stream.read(2) == b"45"
        assert calls[1]["version_id"] == _VER
        assert calls[1]["headers"] == {"If-Match": '"abc123"'}

        monkeypatch.setattr(
            AzureClient, "__reduce__", lambda self: (_return_client, ())
        )
        _PICKLE_CLIENT.append(client)
        try:
            copy = pickle.loads(pickle.dumps(stream))  # noqa: S301
        finally:
            _PICKLE_CLIENT.clear()

    with copy:
        assert copy.tell() == 6
        assert copy.read() == b"6789"
    assert calls[2]["version_id"] == _VER
    assert calls[2]["headers"] == {"If-Match": '"abc123"'}


_PICKLE_CLIENT: list[AzureClient] = []


def _return_client() -> AzureClient:
    return _PICKLE_CLIENT[0]


def test_checked_stream_pins_version_from_read_zero_head():
    calls: list[dict[str, Any]] = []
    head_props = MagicMock(version_id=_VER, etag='"abc123"', size=4)

    async def download(**kwargs):
        calls.append(dict(kwargs))
        hdrs = {
            "ETag": '"abc123"',
            "Content-Range": "bytes 0-3/4",
            "Content-Length": "4",
            "x-ms-version-id": _VER,
        }
        resp = _FakeResponse(206, hdrs)
        return kwargs["cls"](MagicMock(http_response=resp), _FakeStream(b"meow"), hdrs)

    client, _, bc = _make_checked_client(
        download_fn=download, head_fn=AsyncMock(return_value=head_props)
    )
    file = File(source="az://mycontainer", path="blob.txt", size=4, etag="abc123")

    with client._open_remote(file) as stream:
        assert stream.read(0) == b""
        assert bc.get_blob_properties.call_args.kwargs["version_id"] is None
        assert stream.read() == b"meow"
    assert calls[0]["version_id"] == _VER
    assert calls[0]["headers"] == {"If-Match": '"abc123"'}


@pytest.mark.parametrize(
    "status,exc_cls,expected_cls,match",
    [
        (404, ResourceNotFoundError, FileNotFoundError, "blob.txt"),
        (412, HttpResponseError, FileNotFoundError, r"etag was abc123, now another"),
        (416, HttpResponseError, FileNotFoundError, r"size was 4, now 0"),
        (403, HttpResponseError, HttpResponseError, "Forbidden"),
        (500, HttpResponseError, HttpResponseError, "ServerError"),
    ],
)
def test_checked_read_error_mapping(status, exc_cls, expected_cls, match):
    err = exc_cls(message="Forbidden" if status == 403 else "ServerError")
    err.status_code = status
    client, _, _ = _make_checked_client(download_fn=AsyncMock(side_effect=err))
    file = File(source="az://mycontainer", path="blob.txt", size=4, etag="abc123")

    with pytest.raises(expected_cls, match=match) as raised:
        client.read_checked(file)
    if expected_cls is HttpResponseError:
        assert not isinstance(raised.value, FileNotFoundError)


@pytest.mark.parametrize(
    "file_kwargs,fs_attrs,sc_attrs",
    [
        ({"etag": ""}, {}, {}),
        ({"etag": 'W/"e'}, {}, {}),
        ({"etag": "W/e"}, {}, {}),
        ({"path": "?versionid=v1"}, {}, {}),
        ({"version": _VER}, {"version_aware": False}, {}),
        ({"path": "blob?versionid=other", "version": _VER}, {}, {}),
        ({"size": 0}, {}, {}),
        ({"size": -1}, {}, {}),
        ({}, {"service_client": None}, {}),
        ({}, {}, {"require_encryption": True}),
        ({}, {}, {"key_encryption_key": object()}),
        ({}, {}, {"key_resolver_function": object()}),
    ],
)
def test_checked_read_falls_back_when_unsupported(file_kwargs, fs_attrs, sc_attrs):
    client, service_client, bc = _make_checked_client(
        version_aware=fs_attrs.get("version_aware", True)
    )
    if "service_client" in fs_attrs:
        client._fs.service_client = fs_attrs["service_client"]
    for k, v in sc_attrs.items():
        setattr(service_client, k, v)
    defaults = {
        "source": "az://mycontainer",
        "path": "blob.txt",
        "size": 4,
        "etag": "abc123",
    }
    file = File(**{**defaults, **file_kwargs})

    assert client.read_checked(file) is None
    bc._client.blob.download.assert_not_awaited()


def test_close_response_handles_sync_internal_and_noop():
    closed = []

    class _SyncClose:
        def close(self):
            closed.append("sync")

    class _SyncInternal:
        def __init__(self):
            self.internal_response = _SyncClose()

    class _AsyncInternal:
        def __init__(self):
            self.internal_response = MagicMock()

            async def _aclose():
                closed.append("async_internal")

            self.internal_response.close = _aclose

    for resp in (_SyncClose(), _SyncInternal(), _AsyncInternal(), object()):
        sync(get_loop(), _close_response, resp)

    assert closed == ["sync", "sync", "async_internal"]


@pytest.mark.parametrize("etag_header", ['"abc123"', None])
def test_checked_read_url_version_mismatch_rejects_without_reading_or_pinning(
    etag_header,
):
    responses: list[_FakeResponse] = []
    streams: list[_FakeStream] = []

    async def download(**kwargs):
        hdrs: dict[str, Any] = {"Content-Length": "4", "x-ms-version-id": "v2"}
        if etag_header is not None:
            hdrs["ETag"] = etag_header
        resp = _FakeResponse(200, hdrs)
        stream = _FakeStream(b"meow")
        responses.append(resp)
        streams.append(stream)
        return kwargs["cls"](MagicMock(http_response=resp), stream, hdrs)

    client, _, bc = _make_checked_client(download_fn=download)
    file = File(
        source="az://mycontainer",
        path="blob.txt?versionid=v1",
        size=4,
        etag="abc123",
    )

    with (
        client._open_remote(file) as stream,
        pytest.raises(OSError, match=r"unexpected response.*version 'v2'") as error,
    ):
        stream.read()
    assert not isinstance(error.value, FileNotFoundError)
    assert stream._file.version == ""
    assert responses[0].closed
    assert streams[0].read_count == 0
    bc.get_blob_properties.assert_not_awaited()


@pytest.mark.parametrize(
    "source,path,version_aware,expected_blob,expected_version",
    [
        (
            "az://mycontainer",
            "blob.txt?versionid=2026-01-01T00%3A00%3A00.0000000Z",
            True,
            "blob.txt",
            "2026-01-01T00:00:00.0000000Z",
        ),
        ("az://mycontainer", "foo?versionid=bar", False, "foo?versionid=bar", None),
        ("az://mycontainer", "foo?versionid=", True, "foo?versionid=", None),
        ("az://mycontainer/prefix", "dir/blob.txt", True, "prefix/dir/blob.txt", None),
    ],
)
def test_checked_read_path_parsing_and_versionid_handling(
    source, path, version_aware, expected_blob, expected_version
):
    headers = {"x-ms-version-id": expected_version} if expected_version else {}
    client, service_client, bc = _make_checked_client(
        version_aware=version_aware,
        download_fn=_download_answer(b"meow", headers=headers),
    )
    file = File(source=source, path=path, size=4, etag="abc123")

    assert client.read_checked(file) == b"meow"
    service_client.get_blob_client.assert_called_once_with("mycontainer", expected_blob)
    assert bc._client.blob.download.call_args.kwargs["version_id"] == expected_version


@pytest.mark.parametrize("etag_header", ['W/"abc123"', "W/abc123"])
def test_checked_read_versioned_no_version_and_weak_etag_fails_without_reading(
    etag_header,
):
    responses: list[_FakeResponse] = []
    streams: list[_FakeStream] = []

    async def download(**kwargs):
        hdrs = {"Content-Length": "4", "ETag": etag_header}
        resp = _FakeResponse(200, hdrs)
        stream = _FakeStream(b"MEOW")
        responses.append(resp)
        streams.append(stream)
        return kwargs["cls"](MagicMock(http_response=resp), stream, hdrs)

    client, _, bc = _make_checked_client(download_fn=download)
    file = File(
        source="az://mycontainer",
        path="blob.txt",
        size=4,
        etag="abc123",
        version=_VER,
    )

    with pytest.raises(
        FileNotFoundError, match=r"etag was abc123, now unknown \(no strong etag\)"
    ):
        client.read_checked(file)
    assert responses[0].closed
    assert streams[0].read_count == 0
    bc.get_blob_properties.assert_not_awaited()


def test_checked_read_versioned_confirmed_no_etag_closes_get_before_head():
    events: list[str] = []

    class _TrackingResponse(_FakeResponse):
        async def close(self) -> None:
            if not self.closed:
                events.append("close")
            await super().close()

    async def download(**kwargs):
        hdrs = {"Content-Length": "4", "x-ms-version-id": _VER}
        resp = _TrackingResponse(200, hdrs)
        return kwargs["cls"](MagicMock(http_response=resp), _FakeStream(b"meow"), hdrs)

    async def head(**kwargs):
        events.append(f"head:{kwargs['version_id']}")
        return MagicMock(version_id=_VER, etag='"abc123"', size=4)

    client, _, _ = _make_checked_client(download_fn=download, head_fn=head)
    file = File(
        source="az://mycontainer",
        path="blob.txt",
        size=4,
        etag="abc123",
        version=_VER,
    )

    assert client.read_checked(file) == b"meow"
    assert events == ["close", f"head:{_VER}"]


@pytest.mark.parametrize(
    "etag,size,match",
    [
        ('"abc123"', 9, r"size was 4, now 9"),
        ('W/"abc123"', 4, r"etag was abc123, now unknown \(no strong etag\)"),
    ],
)
def test_checked_head_rejects_size_mismatch_and_weak_etag(etag, size, match):
    props = MagicMock(version_id=_VER, etag=etag, size=size)
    client, _, _ = _make_checked_client(head_fn=AsyncMock(return_value=props))
    file = File(
        source="az://mycontainer",
        path="blob.txt",
        size=4,
        etag="abc123",
        version=_VER,
    )

    with (
        client._open_remote(file) as stream,
        pytest.raises(FileNotFoundError, match=match),
    ):
        stream.read(0)


def test_checked_read_403_auth_error_uses_process_storage_error():
    xml = (
        b'<?xml version="1.0" encoding="utf-8"?>'
        b"<Error><Code>AuthenticationFailed</Code>"
        b"<Message>Server failed to authenticate the request.</Message></Error>"
    )
    resp = MagicMock()
    resp.status_code = 403
    resp.reason = "Server failed to authenticate the request."
    resp.headers = {
        "x-ms-error-code": "AuthenticationFailed",
        "content-type": "application/xml",
    }
    resp.content_type = "application/xml"
    resp.content = xml
    resp.body.return_value = xml
    resp.text.return_value = xml.decode()
    err = HttpResponseError(message="Forbidden", response=resp)
    client, _, _ = _make_checked_client(download_fn=AsyncMock(side_effect=err))
    file = File(source="az://mycontainer", path="blob.txt", size=4, etag="abc123")

    with pytest.raises(ClientAuthenticationError, match="AuthenticationFailed"):
        client.read_checked(file)


def test_checked_read_retries_transient_stream_errors(monkeypatch):
    monkeypatch.setattr("datachain.client.azure._STREAM_RETRY_DELAY", 0)
    responses: list[_FakeResponse] = []
    attempts = 0

    class _FlakyStream:
        def __aiter__(self):
            return self

        async def __anext__(self) -> bytes:
            raise IncompleteReadError("connection reset")

    async def download(**kwargs):
        nonlocal attempts
        attempts += 1
        hdrs = {"ETag": '"abc123"', "Content-Length": "4"}
        resp = _FakeResponse(200, hdrs)
        responses.append(resp)
        stream: Any = _FlakyStream() if attempts == 1 else _FakeStream(b"meow")
        return kwargs["cls"](MagicMock(http_response=resp), stream, hdrs)

    client, _, _ = _make_checked_client(download_fn=download)
    file = File(source="az://mycontainer", path="blob.txt", size=4, etag="abc123")

    assert client.read_checked(file) == b"meow"
    assert attempts == 2
    assert all(r.closed for r in responses)

    class _AlwaysFailingStream:
        def __aiter__(self):
            return self

        async def __anext__(self) -> bytes:
            raise ServiceResponseError("broken pipe")

    async def always_fail(**kwargs):
        hdrs = {"ETag": '"abc123"', "Content-Length": "4"}
        resp = _FakeResponse(200, hdrs)
        return kwargs["cls"](
            MagicMock(http_response=resp), _AlwaysFailingStream(), hdrs
        )

    client2, _, bc2 = _make_checked_client(download_fn=always_fail)
    with pytest.raises(ServiceResponseError, match="broken pipe"):
        client2.read_checked(file)
    assert bc2._client.blob.download.await_count == 3


def test_checked_file_uses_blocksize_when_default_block_size_is_none():
    client, _, _ = _make_checked_client(blocksize=12345)
    file = File(source="az://mycontainer", path="blob.txt", size=4, etag="abc123")

    stream = client._checked_file(file, cache_type="readahead")
    assert stream is not None
    assert stream.blocksize == 12345


@pytest.mark.parametrize("exc_cls", [ServiceRequestError, ServiceResponseError])
def test_checked_read_does_not_amplify_download_pipeline_retries(exc_cls):
    client, _, bc = _make_checked_client(
        download_fn=AsyncMock(side_effect=exc_cls("network error"))
    )
    file = File(source="az://mycontainer", path="blob.txt", size=4, etag="abc123")

    with pytest.raises(exc_cls, match="network error"):
        client.read_checked(file)
    assert bc._client.blob.download.await_count == 1


def test_checked_read_does_not_retry_fallback_head_pipeline_errors():
    async def download(**kwargs):
        hdrs = {"Content-Length": "4"}
        resp = _FakeResponse(200, hdrs)
        return kwargs["cls"](MagicMock(http_response=resp), _FakeStream(b"meow"), hdrs)

    client, _, bc = _make_checked_client(
        download_fn=download,
        head_fn=AsyncMock(side_effect=ServiceResponseError("head timeout")),
    )
    file = File(source="az://mycontainer", path="blob.txt", size=4, etag="abc123")

    with pytest.raises(ServiceResponseError, match="head timeout"):
        client.read_checked(file)
    assert bc._client.blob.download.await_count == 1
    assert bc.get_blob_properties.await_count == 1


def test_checked_head_403_is_not_double_processed():
    xml = (
        b'<?xml version="1.0" encoding="utf-8"?>'
        b"<Error><Code>AuthorizationPermissionMismatch</Code>"
        b"<Message>Not authorized.</Message></Error>"
    )
    resp = MagicMock()
    resp.status_code = 403
    resp.reason = "Forbidden"
    resp.headers = {
        "x-ms-error-code": "AuthorizationPermissionMismatch",
        "content-type": "application/xml",
    }
    resp.content_type = "application/xml"
    resp.content = xml
    resp.body.return_value = xml
    resp.text.return_value = xml.decode()
    err = HttpResponseError(
        message="Forbidden\nErrorCode:AuthorizationPermissionMismatch",
        response=resp,
    )
    client, _, _ = _make_checked_client(head_fn=AsyncMock(side_effect=err))
    file = File(source="az://mycontainer", path="blob.txt", size=4, etag="abc123")

    with (
        client._open_remote(file) as stream,
        pytest.raises(HttpResponseError) as raised,
    ):
        stream.read(0)
    assert raised.value is err
    assert str(raised.value).count("ErrorCode:") == 1


def test_checked_read_exhausted_incomplete_read_propagates(monkeypatch):
    monkeypatch.setattr("datachain.client.azure._STREAM_RETRY_DELAY", 0)

    class _IncompleteStream:
        def __aiter__(self):
            return self

        async def __anext__(self) -> bytes:
            raise IncompleteReadError("truncated")

    async def download(**kwargs):
        hdrs = {"ETag": '"abc123"', "Content-Length": "4"}
        resp = _FakeResponse(200, hdrs)
        return kwargs["cls"](MagicMock(http_response=resp), _IncompleteStream(), hdrs)

    client, _, bc = _make_checked_client(download_fn=download)
    file = File(source="az://mycontainer", path="blob.txt", size=4, etag="abc123")

    with pytest.raises(IncompleteReadError, match="truncated"):
        client.read_checked(file)
    assert bc._client.blob.download.await_count == 3


def test_checked_read_fallback_head_omits_version_when_not_version_aware():
    async def download(**kwargs):
        hdrs = {"Content-Length": "4", "x-ms-version-id": _VER}
        resp = _FakeResponse(200, hdrs)
        return kwargs["cls"](MagicMock(http_response=resp), _FakeStream(b"meow"), hdrs)

    head_props = MagicMock(version_id=_VER, etag='"abc123"', size=4)
    client, _, bc = _make_checked_client(
        version_aware=False,
        download_fn=download,
        head_fn=AsyncMock(return_value=head_props),
    )
    file = File(source="az://mycontainer", path="blob.txt", size=4, etag="abc123")

    assert client.read_checked(file) == b"meow"
    assert bc.get_blob_properties.call_args.kwargs["version_id"] is None


def test_checked_read_runs_on_the_filesystems_loop(tmp_path, monkeypatch):
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    ran_on = []

    async def read(self, file, length):
        ran_on.append(asyncio.get_running_loop())
        return b"meow"

    monkeypatch.setattr(AzureClient, "_read_checked", read)
    cache = Cache(str(tmp_path / "cache"), str(tmp_path / "tmp"))
    client = AzureClient("mycontainer", {}, cache)
    client._fs = MagicMock(loop=loop)
    file = File(source="az://mycontainer", path="cat", size=4, etag="e")
    try:
        assert client.read_checked(file) == b"meow"
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join()
        loop.close()

    assert ran_on == [loop]
