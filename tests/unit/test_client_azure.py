import asyncio
import os
import random
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from xml.etree.ElementTree import fromstring

import pytest
from adlfs import AzureBlobFileSystem
from fsspec.asyn import sync
from fsspec.callbacks import DEFAULT_CALLBACK

from datachain.asyn import get_loop
from datachain.client.azure import AzureClient
from datachain.lib.file import File, FileRow
from datachain.utils import TIME_ZERO
from tests.utils import listing_pages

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


def _version_blob(name, second, current):
    flag = "<IsCurrentVersion>true</IsCurrentVersion>" if current else ""
    return (
        f"<Blob><Name>{name}</Name>"
        f"<VersionId>2026-10-01T00:00:0{second}.0000000Z</VersionId>{flag}"
        "<Properties><Last-Modified>Thu, 01 Oct 2026 00:00:00 GMT</Last-Modified>"
        "<Etag>0x8DC</Etag><Content-Length>1</Content-Length></Properties></Blob>"
    )


def _listed_versions(pages):
    class Pages:
        def __init__(self, at):
            self.at = at
            self.continuation_token = str(at + 1) if at + 1 < len(pages) else None

        def __aiter__(self):
            return self

        async def __anext__(self):
            blobs = "".join(pages[self.at])
            self._response = fromstring(  # noqa: S314
                f"<EnumerationResults><Blobs>{blobs}</Blobs></EnumerationResults>"
            )
            return self._response

    container = MagicMock()
    container.__aenter__ = AsyncMock(return_value=container)
    container.__aexit__ = AsyncMock(return_value=False)
    container.list_blob_names.return_value.by_page.side_effect = (
        lambda continuation_token=None: Pages(int(continuation_token or 0))
    )
    client = AzureClient("mycontainer", {}, MagicMock())
    client._fs = MagicMock(version_aware=True)
    client._fs.service_client.get_container_client.return_value = container

    return [r for page in sync(get_loop(), listing_pages, client) for r in page.rows]


def test_rows_for_deleted_objects_for_keys_without_a_current_version():
    pages = [
        [_version_blob("a", 1, False), _version_blob("a", 2, False)],
        [_version_blob("a", 3, False), _version_blob("b", 1, True)],
        [
            _version_blob("c", 1, False),
            _version_blob("c", 2, True),
            _version_blob("d", 1, False),
        ],
    ]

    rows = _listed_versions(pages)
    deleted = [(r.path, r.version, r.last_modified) for r in rows if r.is_deleted]

    assert sorted(r.path for r in rows if not r.is_deleted) == list("aaabccd")
    assert deleted == [
        ("a", "deleted:2026-10-01T00:00:03.0000000Z", TIME_ZERO),
        ("d", "deleted:2026-10-01T00:00:01.0000000Z", TIME_ZERO),
    ]
    assert all(
        (r.size, r.etag, r.is_latest) == (0, "", False) for r in rows if r.is_deleted
    )


def test_an_empty_page_keeps_a_key_open():
    pages = [[_version_blob("a", 1, False)], [], [_version_blob("a", 2, True)]]

    rows = _listed_versions(pages)

    assert [(r.path, r.is_deleted) for r in rows] == [("a", False), ("a", False)]


@pytest.mark.parametrize("seed", range(20))
def test_rows_for_deleted_objects_survive_ranges_that_split_in_flight(seed, mocker):
    mocker.patch("datachain.client.ranges.LIST_WORKERS", 8)
    mocker.patch("datachain.client.ranges.YOUNG_PAGES", 1)
    rng = random.Random(seed)  # noqa: S311
    names = sorted(
        {"".join(rng.choices("ab0123", k=rng.randint(1, 5))) for _ in range(150)}
    )
    blobs, versions, deletes, at = [], [], [], 0
    for name in names:
        live = rng.random() < 0.6
        count = rng.choice([1, 1, 2, 4, 9])
        for i in range(count):
            at += 1
            version = f"2026-10-01T00:00:00.{at:07}Z"
            current = live and i == count - 1
            flag = "<IsCurrentVersion>true</IsCurrentVersion>" if current else ""
            blobs.append(
                (
                    name,
                    (
                        f"<Blob><Name>{name}</Name><VersionId>{version}</VersionId>"
                        f"{flag}<Properties><Last-Modified>Thu, 01 Oct 2026"
                        " 00:00:00 GMT</Last-Modified><Content-Length>1"
                        "</Content-Length></Properties></Blob>"
                    ),
                )
            )
            versions.append((name, version))
        if not live:
            deletes.append((name, f"deleted:{version}"))

    class Pages:
        """Tokens are positions in the container, as on Azure."""

        def __init__(self, start_from, page_size, token):
            self.page_size = page_size
            self.at = int(token) if token else sum(n < start_from for n, _ in blobs)

        def __aiter__(self):
            return self

        async def __anext__(self):
            await asyncio.sleep(rng.random() / 200)
            end = self.at + self.page_size
            self.continuation_token = str(end) if end < len(blobs) else None
            self._response = fromstring(  # noqa: S314
                "<EnumerationResults><Blobs>"
                f"{''.join(b for _, b in blobs[self.at : end])}"
                "</Blobs></EnumerationResults>"
            )
            return self._response

    def list_blob_names(*, results_per_page, start_from="", **_):
        lister = MagicMock()
        lister.by_page.side_effect = lambda continuation_token=None: Pages(
            start_from, results_per_page, continuation_token
        )
        return lister

    container = MagicMock()
    container.__aenter__ = AsyncMock(return_value=container)
    container.__aexit__ = AsyncMock(return_value=False)
    container.list_blob_names.side_effect = list_blob_names
    client = AzureClient("mycontainer", {}, MagicMock())
    client._fs = MagicMock(version_aware=True)
    client._fs.service_client.get_container_client.return_value = container
    client.LIST_PAGE_SIZE = 4

    async def listed():
        return [r async for page in client.scandir("") for r in page]

    rows = sync(get_loop(), listed)

    assert sorted((r.path, r.version) for r in rows if not r.is_deleted) == versions
    assert sorted((r.path, r.version) for r in rows if r.is_deleted) == deletes


def test_azure_deleted_rows_via_list_and_read_storage(test_session, monkeypatch):
    import datachain as dc
    from datachain.lib.file import FileError

    pages = [
        [
            _version_blob("dir/live.txt", 1, False),
            _version_blob("dir/live.txt", 2, True),
            _version_blob("dir/gone.txt", 1, False),
            _version_blob("dir/gone.txt", 2, False),
        ]
    ]

    class Pages:
        def __init__(self, at):
            self.at = at
            self.continuation_token = None

        def __aiter__(self):
            return self

        async def __anext__(self):
            blobs = "".join(pages[self.at])
            self._response = fromstring(  # noqa: S314
                f"<EnumerationResults><Blobs>{blobs}</Blobs></EnumerationResults>"
            )
            return self._response

    container = MagicMock()
    container.__aenter__ = AsyncMock(return_value=container)
    container.__aexit__ = AsyncMock(return_value=False)
    container.list_blob_names.return_value.by_page.side_effect = (
        lambda continuation_token=None: Pages(0)
    )
    fake_fs = MagicMock(version_aware=True)
    fake_fs.service_client.get_container_client.return_value = container
    monkeypatch.setattr(
        AzureClient, "create_fs", classmethod(lambda cls, **kw: fake_fs)
    )

    listing = dc.list_storage(
        "az://mycontainer/dir/",
        versions="all",
        anon=True,
        session=test_session,
        client_config={"account_name": "acct"},
    )
    rows = listing.to_list()
    assert sorted((r.path, r.version, r.is_deleted, r.last_modified) for r in rows) == [
        (
            "dir/gone.txt",
            "2026-10-01T00:00:01.0000000Z",
            False,
            datetime(2026, 10, 1, 0, 0, tzinfo=UTC),
        ),
        (
            "dir/gone.txt",
            "2026-10-01T00:00:02.0000000Z",
            False,
            datetime(2026, 10, 1, 0, 0, tzinfo=UTC),
        ),
        (
            "dir/gone.txt",
            "deleted:2026-10-01T00:00:02.0000000Z",
            True,
            TIME_ZERO,
        ),
        (
            "dir/live.txt",
            "2026-10-01T00:00:01.0000000Z",
            False,
            datetime(2026, 10, 1, 0, 0, tzinfo=UTC),
        ),
        (
            "dir/live.txt",
            "2026-10-01T00:00:02.0000000Z",
            False,
            datetime(2026, 10, 1, 0, 0, tzinfo=UTC),
        ),
    ]

    chain = dc.read_storage(
        "az://mycontainer/dir/",
        versions="all",
        anon=True,
        session=test_session,
        client_config={"account_name": "acct"},
    )
    (deleted_file,) = chain.filter(dc.C("file.is_deleted")).to_values("file")
    assert deleted_file.path == "dir/gone.txt"
    assert deleted_file.version == "deleted:2026-10-01T00:00:02.0000000Z"
    assert deleted_file.last_modified == TIME_ZERO
    assert deleted_file.size == 0
    with pytest.raises(FileError, match="object was deleted"):
        deleted_file.read_bytes()
