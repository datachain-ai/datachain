import asyncio
import json
import logging
import os
import pickle
import random
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from xml.etree.ElementTree import fromstring

import pytest
from adlfs import AzureBlobFileSystem
from azure.core.exceptions import (
    ClientAuthenticationError,
    ServiceRequestError,
    ServiceResponseError,
)
from azure.identity import (
    AzureCliCredential,
    ChainedTokenCredential,
    CredentialUnavailableError,
    DefaultAzureCredential,
)
from fsspec import AbstractFileSystem
from fsspec.asyn import sync
from fsspec.callbacks import DEFAULT_CALLBACK
from fsspec.config import conf

from datachain.asyn import get_loop
from datachain.client.azure import (
    AzureClient,
    _cannot_authenticate,
    _reset_credential_state_after_fork,
)
from datachain.lib.file import File, FileRow
from datachain.lib.storage_config import client_configs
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


@pytest.fixture
def no_azure_env(monkeypatch):
    for var in list(os.environ):
        if var.startswith(("AZURE_", "IDENTITY_", "MSI_", "IMDS_")):
            monkeypatch.delenv(var)
    monkeypatch.setattr("datachain.client.azure._CREDENTIAL_CHECKS", {})
    monkeypatch.setattr("datachain.client.azure._IN_FLIGHT_PROBES", {})
    AzureClient.FS_CLASS.clear_instance_cache()
    yield
    AzureClient.FS_CLASS.clear_instance_cache()


class _Credential:
    def __init__(self, error=None):
        self.error = error

    def get_token(self, *scopes, **kwargs):
        if self.error:
            raise self.error
        return "token"


def _chain(*credentials):
    return ChainedTokenCredential(*credentials)


@pytest.mark.parametrize(
    "credentials, unavailable",
    [
        (
            [
                CredentialUnavailableError("no env"),
                CredentialUnavailableError("no cli"),
            ],
            True,
        ),
        ([CredentialUnavailableError("no env"), None], False),
    ],
    ids=["nothing-configured", "identity"],
)
def test_default_credentials_availability(credentials, unavailable):
    chain = _chain(*map(_Credential, credentials))
    assert _cannot_authenticate(chain) is unavailable


@pytest.mark.parametrize(
    "error",
    [
        ClientAuthenticationError("bad secret"),
        ServiceRequestError("token endpoint timeout"),
        ServiceResponseError("token endpoint timeout"),
        subprocess.TimeoutExpired("az", 1),
    ],
    ids=["auth-error", "request", "response", "cli-timeout"],
)
def test_cannot_authenticate_fails_fast_on_real_and_transient_errors(error, caplog):
    chain = _chain(_Credential(error), _Credential(None))
    with (
        caplog.at_level(logging.WARNING, logger="datachain"),
        pytest.raises(type(error)),
    ):
        _cannot_authenticate(chain)
    assert "Azure authentication failed" in caplog.text


@pytest.mark.parametrize(
    "error",
    [
        ClientAuthenticationError("AADSTS700082: expired"),
        ServiceRequestError("token endpoint timeout"),
        ServiceResponseError("IMDS 503"),
        subprocess.TimeoutExpired("az", 1),
    ],
    ids=["auth-error", "request", "response", "cli-timeout"],
)
def test_create_fs_fails_fast_and_does_not_cache_transient_or_auth_errors(
    no_azure_env, mocker, error
):
    from datachain.client import azure as azure_mod

    existing = AzureClient.create_fs(account_name="existing", account_key="a2V5")
    probe = mocker.patch(
        "datachain.client.azure._cannot_authenticate", side_effect=[error, False]
    )
    with pytest.raises(type(error)):
        AzureClient.create_fs(account_name="private")

    assert azure_mod._CREDENTIAL_CHECKS == {}
    assert existing._fs_token_ in AzureClient.FS_CLASS._cache

    fs = AzureClient.create_fs(account_name="private")
    assert not fs.anon
    assert probe.call_count == 2


def test_cli_timeout_fails_fast_and_does_not_downgrade_to_anonymous(
    no_azure_env, mocker, caplog
):
    from datachain.client import azure as azure_mod

    mocker.patch("shutil.which", return_value="az")
    process = mocker.patch(
        "subprocess.check_output",
        side_effect=subprocess.TimeoutExpired("az", 1),
    )
    with (
        caplog.at_level(logging.WARNING, logger="datachain"),
        pytest.raises(subprocess.TimeoutExpired),
    ):
        _cannot_authenticate(AzureCliCredential())
    process.assert_called_once()
    assert "timed out" in caplog.text
    assert azure_mod._CREDENTIAL_CHECKS == {}


def test_concurrent_first_reads_share_identity_probe(no_azure_env, mocker):
    start = threading.Barrier(4)

    def probe_fn(_credential):
        time.sleep(0.1)
        return True

    def create(_):
        start.wait(timeout=5)
        return AzureClient.create_fs(account_name="parallel")

    probe = mocker.patch(
        "datachain.client.azure._cannot_authenticate", side_effect=probe_fn
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(fs.anon for fs in pool.map(create, range(4)))
    probe.assert_called_once()


def test_credential_lock_is_not_held_across_blocking_probe(no_azure_env, mocker):
    started, release = threading.Event(), threading.Event()
    calls = 0

    def probe_fn(_credential):
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            assert release.wait(5)
            return True
        return True

    mocker.patch("datachain.client.azure._cannot_authenticate", side_effect=probe_fn)

    with ThreadPoolExecutor(max_workers=2) as pool:
        slow = pool.submit(
            AzureClient.create_fs,
            account_name="slow",
            exclude_cli_credential=True,
        )
        assert started.wait(5)
        fast = pool.submit(
            AzureClient.create_fs,
            account_name="fast",
            exclude_powershell_credential=True,
        )
        assert fast.result(timeout=2).anon
        release.set()
        assert slow.result(timeout=2).anon


@pytest.mark.parametrize(
    "env_vars",
    [
        {
            "AZURE_CLIENT_ID": "client",
            "AZURE_TENANT_ID": "tenant",
            "AZURE_CLIENT_SECRET": "bad-secret",
        },
        {
            "AZURE_CLIENT_CERTIFICATE_PATH": "/nonexistent/cert.pem",
            "AZURE_CLIENT_CERTIFICATE_PASSWORD": "pw",
        },
        {"AZURE_FEDERATED_TOKEN_FILE": "/nonexistent/token"},
        {"IDENTITY_ENDPOINT": "http://localhost:1234/token"},
        {"MSI_ENDPOINT": "http://localhost:1234/token"},
        {
            "AZURE_CLIENT_ID": "client",
            "AZURE_USERNAME": "user@example.com",
            "AZURE_PASSWORD": "bad-password",
        },
    ],
    ids=[
        "client-secret",
        "certificate",
        "federated-token",
        "identity-endpoint",
        "msi-endpoint",
        "username-password",
    ],
)
@pytest.mark.filterwarnings(
    "ignore:Environment is configured to use username and password:DeprecationWarning"
)
def test_explicit_azure_sdk_env_credentials_never_downgrade_to_anonymous(
    no_azure_env, monkeypatch, mocker, env_vars
):
    for name, value in env_vars.items():
        monkeypatch.setenv(name, value)
    probe = mocker.patch(
        "datachain.client.azure._cannot_authenticate",
        side_effect=AssertionError("Explicit SDK env credentials must not probe"),
    )
    fs = AzureClient.create_fs(account_name="private")
    assert not fs.anon
    probe.assert_not_called()

    anon_fs = AzureClient.create_fs(account_name="public", anon=True)
    assert anon_fs.anon


def test_missing_certificate_env_credential_fails_fast(
    no_azure_env, monkeypatch, mocker, tmp_path
):
    for name, value in {
        "AZURE_CLIENT_ID": "client",
        "AZURE_TENANT_ID": "tenant",
        "AZURE_CLIENT_CERTIFICATE_PATH": str(tmp_path / "nonexistent-cert.pem"),
    }.items():
        monkeypatch.setenv(name, value)
    probe = mocker.patch(
        "datachain.client.azure._cannot_authenticate",
        side_effect=AssertionError("Explicit SDK env credentials must not probe"),
    )
    with pytest.raises(FileNotFoundError):
        AzureClient.create_fs(account_name="private")
    probe.assert_not_called()


def test_failed_environment_secret_preserves_auth_error_and_logs(
    no_azure_env, monkeypatch, mocker, caplog
):
    for name, value in {
        "AZURE_CLIENT_ID": "client",
        "AZURE_TENANT_ID": "tenant",
        "AZURE_CLIENT_SECRET": "bad-secret",
    }.items():
        monkeypatch.setenv(name, value)
    mocker.patch(
        "azure.identity.ClientSecretCredential.get_token",
        side_effect=ClientAuthenticationError("bad secret"),
    )
    fs = AzureClient.create_fs(account_name="failed")
    assert not fs.anon
    with (
        caplog.at_level(logging.WARNING),
        pytest.raises(ClientAuthenticationError, match="bad secret"),
    ):
        fs.sync_credential.get_token("https://storage.azure.com/.default")
    assert "failed to retrieve a token" in caplog.text


@pytest.mark.parametrize("found", [True, False])
def test_create_fs_anon_when_credentials_unavailable(no_azure_env, found):
    with patch(
        "datachain.client.azure._cannot_authenticate", return_value=not found
    ) as probe:
        fs = AzureClient.create_fs(account_name=f"acc{found}")
        AzureClient.create_fs(account_name=f"acc{found}")
    assert fs.anon is not found
    probe.assert_called_once()


def test_create_fs_asks_again_after_credentials_unavailable(no_azure_env, mocker):
    probe = mocker.patch(
        "datachain.client.azure._cannot_authenticate", side_effect=[True, False]
    )
    now = mocker.patch("datachain.client.azure.time.monotonic", return_value=0.0)
    assert AzureClient.create_fs(account_name="later").anon

    now.return_value = 61.0  # then az login
    assert not AzureClient.create_fs(account_name="later").anon
    assert probe.call_count == 2


def test_positive_credential_probe_does_not_expire_every_60s(no_azure_env, mocker):
    probe = mocker.patch(
        "datachain.client.azure._cannot_authenticate", return_value=False
    )
    now = mocker.patch("datachain.client.azure.time.monotonic", return_value=0.0)
    assert not AzureClient.create_fs(account_name="first").anon
    now.return_value = 61.0
    assert not AzureClient.create_fs(account_name="second").anon
    now.return_value = 3600.0
    assert not AzureClient.create_fs(account_name="third").anon
    probe.assert_called_once()


def test_pinned_provider_logout_falls_back_to_valid_chain_provider(no_azure_env):
    from azure.core.credentials import AccessToken

    cli_available = True
    cli_access = AccessToken("cli", 9999999999)
    azd_access = AccessToken("azd", 9999999999)

    def cli_token(*args, **kwargs):
        if not cli_available:
            raise CredentialUnavailableError("az logout")
        return cli_access

    credential = DefaultAzureCredential()
    credential.credentials = (
        MagicMock(get_token=MagicMock(side_effect=cli_token)),
        MagicMock(get_token=MagicMock(return_value=azd_access)),
    )
    # Pin cli as the successful credential in the chain.
    assert credential.get_token("https://storage.azure.com/.default") == cli_access
    assert credential._successful_credential is credential.credentials[0]

    # Logging out of cli must still find azd instead of treating chain as unavailable.
    cli_available = False
    assert _cannot_authenticate(credential) is False


def test_negative_cache_does_not_clear_unrelated_fs_or_cache_unused_auth_fs(
    no_azure_env, mocker
):
    existing = AzureClient.create_fs(account_name="private", account_key="a2V5")
    probe = mocker.patch(
        "datachain.client.azure._cannot_authenticate", return_value=True
    )

    pub1 = AzureClient.create_fs(account_name="pub1")
    pub2 = AzureClient.create_fs(account_name="pub2")

    assert pub1.anon and pub2.anon
    probe.assert_called_once()
    assert existing._fs_token_ in AzureClient.FS_CLASS._cache
    cached_by_account = {
        (fs.account_name, fs.anon) for fs in AzureClient.FS_CLASS._cache.values()
    }
    assert cached_by_account == {("private", False), ("pub1", True), ("pub2", True)}


def test_probe_closes_temporary_default_credential(no_azure_env, mocker):
    cred = MagicMock()
    cred.__enter__.return_value = cred
    mocker.patch("azure.identity.DefaultAzureCredential", return_value=cred)
    mocker.patch("datachain.client.azure._cannot_authenticate", return_value=True)

    assert AzureClient.create_fs(account_name="pub").anon
    cred.__exit__.assert_called_once()


def test_async_metadata_keeps_loop_live_during_identity_probe(no_azure_env, mocker):
    started, release = threading.Event(), threading.Event()

    def probe_fn(_credential):
        started.set()
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise AssertionError("Identity discovery is blocking the event loop")
        assert release.wait(5), "The event loop must release the pending probe"
        return True

    probe = mocker.patch(
        "datachain.client.azure._cannot_authenticate", side_effect=probe_fn
    )
    mocker.patch.object(
        AzureClient.FS_CLASS, "_info", new=AsyncMock(return_value=_INFO)
    )
    client = AzureClient("mycontainer", {"account_name": "pending"}, MagicMock())
    file = File(source="az://mycontainer", path="blob.txt")

    async def read():
        tasks = [asyncio.create_task(client.get_size(file)) for _ in range(2)]
        try:
            assert await asyncio.to_thread(started.wait, 5)
            # This coroutine runs while the synchronous provider is still waiting.
            await asyncio.sleep(0)
        finally:
            release.set()
        return await asyncio.gather(*tasks)

    assert sync(get_loop(), read) == [42, 42]
    assert client.fs.anon
    probe.assert_called_once()


def test_identity_probe_does_not_share_different_credential_selections(
    no_azure_env, mocker
):
    probe = mocker.patch(
        "datachain.client.azure._cannot_authenticate", side_effect=[True, False]
    )
    assert AzureClient.create_fs(
        account_name="first", exclude_environment_credential=True
    ).anon
    assert not AzureClient.create_fs(account_name="second").anon
    assert AzureClient.create_fs(
        account_name="first", exclude_environment_credential=True
    ).anon
    assert not AzureClient.create_fs(account_name="second").anon
    assert probe.call_count == 2


@pytest.mark.parametrize("absent", [False, True])
def test_identity_probe_is_shared_across_accounts_and_listing_modes(
    no_azure_env, mocker, absent
):
    probe = mocker.patch(
        "datachain.client.azure._cannot_authenticate", return_value=absent
    )
    for account, version_aware in [
        ("first", False),
        ("first", True),
        ("second", False),
    ]:
        assert (
            AzureClient.create_fs(
                account_name=account, version_aware=version_aware
            ).anon
            is absent
        )
    probe.assert_called_once()


def test_identity_probe_rechecks_after_configuration_changes(
    no_azure_env, mocker, monkeypatch, tmp_path
):
    probe = mocker.patch(
        "datachain.client.azure._cannot_authenticate", side_effect=[True, False]
    )
    assert AzureClient.create_fs(account_name="first").anon
    monkeypatch.setenv("AZURE_CONFIG_DIR", str(tmp_path / "new-az-config"))
    assert not AzureClient.create_fs(account_name="second").anon
    assert probe.call_count == 2


@pytest.mark.parametrize("env", [{}, {"AZURE_STORAGE_ANON": "false"}])
def test_create_fs_keeps_explicit_authenticated_mode(no_azure_env, monkeypatch, env):
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    kwargs = {} if env else {"anon": False}
    with patch(
        "datachain.client.azure._cannot_authenticate", return_value=True
    ) as probe:
        fs = AzureClient.create_fs(account_name=f"explicit{len(env)}", **kwargs)
    probe.assert_not_called()
    assert not fs.anon


@pytest.mark.parametrize("anon", [False, True])
def test_create_fs_keeps_fsspec_anonymous_setting(no_azure_env, monkeypatch, anon):
    monkeypatch.setitem(conf, "abfs", {"anon": anon})
    with patch(
        "datachain.client.azure._cannot_authenticate", return_value=True
    ) as probe:
        fs = AzureClient.create_fs(account_name="configured")
    assert fs.anon is anon
    probe.assert_not_called()


def test_create_fs_reloads_environment_credentials_for_same_account(
    no_azure_env, monkeypatch, mocker, caplog
):
    from azure.core.credentials import AccessToken

    options = {
        "account_name": "same",
        "exclude_managed_identity_credential": True,
        "exclude_workload_identity_credential": True,
        "exclude_shared_token_cache_credential": True,
        "exclude_visual_studio_code_credential": True,
        "exclude_cli_credential": True,
        "exclude_powershell_credential": True,
        "exclude_developer_cli_credential": True,
        "exclude_interactive_browser_credential": True,
        "exclude_broker_credential": True,
    }
    mocker.patch(
        "azure.identity.ClientSecretCredential.get_token",
        return_value=AccessToken("token", 2**31),
    )
    with caplog.at_level(logging.WARNING):
        assert AzureClient.create_fs(**options).anon
    assert "failed to retrieve a token" not in caplog.text

    authenticated = AzureClient.create_fs(**options, anon=False)
    with caplog.at_level(logging.WARNING), pytest.raises(ClientAuthenticationError):
        authenticated.sync_credential.get_token("https://storage.azure.com/.default")
    assert "failed to retrieve a token" in caplog.text
    for name, value in {
        "AZURE_CLIENT_ID": "client",
        "AZURE_TENANT_ID": "tenant",
        "AZURE_CLIENT_SECRET": "secret",
    }.items():
        monkeypatch.setenv(name, value)

    first = AzureClient.create_fs(**options)
    assert not first.anon
    assert first.sync_credential.credentials[0]._credential is not None
    assert AzureClient.create_fs(**options) is first

    monkeypatch.setenv("AZURE_CLIENT_SECRET", "new-secret")
    second = AzureClient.create_fs(**options)
    assert not second.anon
    assert second is not first

    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_KEY", "a2V5")
    keyed = AzureClient.create_fs(**options)
    assert not keyed.anon
    assert keyed.account_key == "a2V5"
    assert keyed is not second


@pytest.mark.parametrize("anonymous_default", [False, True])
def test_bucket_status_refreshes_authenticated_environment(
    no_azure_env, monkeypatch, mocker, anonymous_default
):
    if anonymous_default:
        monkeypatch.setenv("AZURE_STORAGE_ANON", "true")
    service = mocker.patch("datachain.client.azure.BlobServiceClient")
    container = service.return_value.get_container_client.return_value
    container.get_container_properties.side_effect = ClientAuthenticationError(
        "private container"
    )
    filesystems = []

    async def info(fs, name):
        assert not fs.anon
        filesystems.append(fs)
        if not fs.account_key:
            raise ClientAuthenticationError("no credentials")
        return {}

    mocker.patch.object(AzureClient.FS_CLASS, "_info", new=info)
    mocker.patch(
        "datachain.client.azure._cannot_authenticate",
        side_effect=AssertionError("Authenticated probes must not fall back"),
    )
    assert AzureClient.bucket_status("private", account_name="same").access == "denied"
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_KEY", "a2V5")
    assert (
        AzureClient.bucket_status("private", account_name="same").access
        == "authenticated"
    )
    assert filesystems[0] is not filesystems[1]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"credential": "c"},
        {"client_id": "cid", "client_secret": "sec", "tenant_id": "tid"},
        {"account_key": "k"},
        {"sas_token": "s"},
        {
            "connection_string": "DefaultEndpointsProtocol=https;AccountName=acc;"
            "AccountKey=a2V5;EndpointSuffix=core.windows.net"
        },
    ],
    ids=["credential", "service-principal", "account-key", "sas-token", "conn-str"],
)
def test_create_fs_explicit_config_skips_credential_check(no_azure_env, kwargs):
    with patch("datachain.client.azure._cannot_authenticate") as probe:
        fs = AzureClient.create_fs(account_name="acc", **kwargs)
    probe.assert_not_called()
    assert not fs.anon


@pytest.mark.parametrize(
    "env_vars, expected_anon",
    [
        ({"AZURE_STORAGE_ACCOUNT_KEY": "a2V5"}, False),
        ({"AZURE_STORAGE_SAS_TOKEN": "sv=x&sig=y"}, False),
        (
            {
                "AZURE_STORAGE_CONNECTION_STRING": "DefaultEndpointsProtocol=https;"
                "AccountName=acc;AccountKey=a2V5;EndpointSuffix=core.windows.net"
            },
            False,
        ),
        (
            {
                "AZURE_STORAGE_CLIENT_ID": "cid",
                "AZURE_STORAGE_CLIENT_SECRET": "sec",
                "AZURE_STORAGE_TENANT_ID": "tid",
            },
            False,
        ),
        ({"AZURE_STORAGE_ANON": "1"}, True),
    ],
    ids=["account-key", "sas-token", "conn-str", "service-principal", "anon"],
)
def test_create_fs_env_config_skips_credential_check(
    no_azure_env, monkeypatch, env_vars, expected_anon
):
    for var, value in env_vars.items():
        monkeypatch.setenv(var, value)
    with patch("datachain.client.azure._cannot_authenticate") as probe:
        fs = AzureClient.create_fs(account_name="acc")
    probe.assert_not_called()
    assert fs.anon is expected_anon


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


def test_identity_probe_cache_evicts_old_configurations(no_azure_env, mocker):
    probe = mocker.patch(
        "datachain.client.azure._cannot_authenticate", return_value=True
    )
    for timeout in range(1, 18):
        assert AzureClient.create_fs(
            account_name="account", process_timeout=timeout
        ).anon
    assert probe.call_count == 17

    assert AzureClient.create_fs(account_name="account", process_timeout=1).anon
    assert probe.call_count == 18
    assert AzureClient.create_fs(account_name="account", process_timeout=17).anon
    assert probe.call_count == 18


@pytest.mark.parametrize(
    "az_failure",
    [
        subprocess.CalledProcessError(
            1,
            ["az", "account", "get-access-token"],
            stderr="AADSTS700082: refresh token expired. Please run 'az login'.",
        ),
        subprocess.TimeoutExpired("az", 10),
    ],
    ids=["expired-az-aadsts", "slow-az-timeout"],
)
def test_real_dac_expired_or_slow_az_falls_through_to_healthy_azd(
    no_azure_env, mocker, az_failure
):
    azd_payload = json.dumps(
        {"token": "azd-token", "expiresOn": "2099-01-01T00:00:00Z"}
    )

    def fake_which(name):
        if name in ("az", "azd"):
            return f"/usr/bin/{name}"
        return None

    def fake_check_output(args, **kwargs):
        if os.path.basename(args[0]) == "az":
            raise az_failure
        if os.path.basename(args[0]) == "azd":
            return azd_payload
        raise AssertionError(f"unexpected command: {args}")

    mocker.patch("shutil.which", side_effect=fake_which)
    mocker.patch("subprocess.check_output", side_effect=fake_check_output)

    fs = AzureClient.create_fs(
        account_name="private",
        exclude_environment_credential=True,
        exclude_workload_identity_credential=True,
        exclude_managed_identity_credential=True,
        exclude_shared_token_cache_credential=True,
        exclude_visual_studio_code_credential=True,
        exclude_powershell_credential=True,
        exclude_broker_credential=True,
    )
    assert not fs.anon


def _make_imds_response(
    status: int, body: bytes = b"{}", content_type: str = "text/plain"
):
    resp = MagicMock()
    resp.status_code = status
    resp.headers = {"Content-Type": content_type}
    resp.body.return_value = body
    resp.text.return_value = body.decode()
    resp.content_type = content_type
    resp.reason = "error"
    return resp


_ONLY_MI_KWARGS = {
    "exclude_environment_credential": True,
    "exclude_workload_identity_credential": True,
    "exclude_shared_token_cache_credential": True,
    "exclude_visual_studio_code_credential": True,
    "exclude_cli_credential": True,
    "exclude_powershell_credential": True,
    "exclude_developer_cli_credential": True,
    "exclude_interactive_browser_credential": True,
    "exclude_broker_credential": True,
    "retry_total": 0,
}


@pytest.mark.parametrize(
    "side_effect",
    [
        [ServiceRequestError("IMDS connect timeout")],
        [ServiceResponseError("TCP reset during probe")],
        [
            _make_imds_response(
                400,
                b'{"error":"invalid_request","error_description":"Identity not found"}',
                "application/json",
            )
        ]
        * 4,
        [_make_imds_response(401, b"Unauthorized")] * 4,
        [_make_imds_response(404, b"Not Found")] * 4,
        [_make_imds_response(403, b"Forbidden")] * 4,
        [_make_imds_response(407, b"Proxy Authentication Required")] * 4,
        [_make_imds_response(502, b"Bad Gateway")] * 4,
    ],
    ids=[
        "connect-timeout",
        "tcp-reset-during-probe",
        "azure-vm-no-mi-400",
        "aws-imds-401",
        "aws-imds-404",
        "gcp-metadata-403",
        "proxy-407",
        "proxy-502",
    ],
)
def test_real_imds_unavailable_or_non_azure_host_falls_back_to_anonymous(
    no_azure_env, mocker, caplog, side_effect
):
    from azure.core.pipeline.transport import RequestsTransport

    mocker.patch.object(RequestsTransport, "send", side_effect=side_effect)
    with caplog.at_level(logging.WARNING, logger="datachain"):
        fs = AzureClient.create_fs(account_name="pubacct", **_ONLY_MI_KWARGS)
    assert fs.anon
    assert "No Azure credentials found for account pubacct" in caplog.text
    assert "anon=False" in caplog.text


@pytest.mark.parametrize(
    "token_error",
    [
        ServiceResponseError("IMDS truncated response"),
        ServiceRequestError("IMDS transient request error"),
    ],
    ids=["response-error", "reachable-request-error"],
)
def test_real_imds_reachable_transient_error_fails_fast_without_caching(
    no_azure_env, mocker, token_error
):
    from azure.core.pipeline.transport import RequestsTransport

    from datachain.client import azure as azure_mod

    probe_reply = _make_imds_response(
        400, b'{"error":"invalid_request"}', "application/json"
    )
    mocker.patch.object(
        RequestsTransport,
        "send",
        side_effect=[probe_reply, token_error, probe_reply, token_error],
    )
    with pytest.raises(type(token_error)):
        AzureClient.create_fs(account_name="first", **_ONLY_MI_KWARGS)
    assert azure_mod._CREDENTIAL_CHECKS == {}

    with pytest.raises(type(token_error)):
        AzureClient.create_fs(account_name="second", **_ONLY_MI_KWARGS)
    assert azure_mod._CREDENTIAL_CHECKS == {}


def test_real_dac_exhausted_conditional_access_denial_fails_fast(no_azure_env, mocker):
    from datachain.client import azure as azure_mod

    def fake_which(name):
        return "/usr/bin/az" if name == "az" else None

    mocker.patch("shutil.which", side_effect=fake_which)
    mocker.patch(
        "subprocess.check_output",
        side_effect=subprocess.CalledProcessError(
            1,
            ["az", "account", "get-access-token"],
            stderr="ERROR: AADSTS53003: Access has been blocked by Conditional Access.",
        ),
    )
    only_cli = {
        "exclude_environment_credential": True,
        "exclude_workload_identity_credential": True,
        "exclude_managed_identity_credential": True,
        "exclude_shared_token_cache_credential": True,
        "exclude_visual_studio_code_credential": True,
        "exclude_powershell_credential": True,
        "exclude_broker_credential": True,
    }
    with pytest.raises(ClientAuthenticationError, match="AADSTS53003"):
        AzureClient.create_fs(account_name="private", **only_cli)
    assert azure_mod._CREDENTIAL_CHECKS == {}


def test_real_dac_not_logged_in_cli_falls_back_to_anonymous(no_azure_env, mocker):
    def fake_which(name):
        return "/usr/bin/az" if name == "az" else None

    mocker.patch("shutil.which", side_effect=fake_which)
    mocker.patch(
        "subprocess.check_output",
        side_effect=subprocess.CalledProcessError(
            1,
            ["az", "account", "get-access-token"],
            stderr="ERROR: Please run 'az login' to setup account.",
        ),
    )
    only_cli = {
        "exclude_environment_credential": True,
        "exclude_workload_identity_credential": True,
        "exclude_managed_identity_credential": True,
        "exclude_shared_token_cache_credential": True,
        "exclude_visual_studio_code_credential": True,
        "exclude_powershell_credential": True,
        "exclude_broker_credential": True,
    }
    assert AzureClient.create_fs(account_name="pub", **only_cli).anon


def test_anonymous_fallback_warning_logged_once_per_probe_key(
    no_azure_env, mocker, caplog
):
    mocker.patch("datachain.client.azure._cannot_authenticate", return_value=True)
    with caplog.at_level(logging.WARNING, logger="datachain"):
        for idx in range(50):
            assert AzureClient.create_fs(account_name=f"pub{idx}").anon
    warnings = [
        r for r in caplog.records if "No Azure credentials found" in r.getMessage()
    ]
    assert len(warnings) == 1


@pytest.mark.parametrize(
    "env_vars, cfg, conf_proto, conf_val",
    [
        (
            {
                "AZURE_STORAGE_ACCOUNT_NAME": "acct",
                "AZURE_CLIENT_ID": "cid",
                "AZURE_TENANT_ID": "tid",
                "AZURE_CLIENT_SECRET": "bad-secret",
            },
            {},
            None,
            None,
        ),
        (
            {"AZURE_STORAGE_ACCOUNT_NAME": "acct"},
            {"anon": False},
            None,
            None,
        ),
        (
            {"AZURE_STORAGE_ACCOUNT_NAME": "acct"},
            {},
            "abfs",
            {"anon": False},
        ),
        (
            {"AZURE_STORAGE_ACCOUNT_NAME": "acct"},
            {},
            "az",
            {"anon": "false"},
        ),
        (
            {
                "AZURE_STORAGE_ACCOUNT_NAME": "acct",
                "AZURE_STORAGE_ANON": "false",
            },
            {},
            None,
            None,
        ),
        (
            {
                "AZURE_STORAGE_ACCOUNT_NAME": "acct",
                "AZURE_STORAGE_ACCOUNT_KEY": "a2V5",
            },
            {},
            None,
            None,
        ),
    ],
    ids=[
        "env-service-principal",
        "client-config-anon-false",
        "fsspec-conf-anon-false",
        "fsspec-ini-string-anon-false",
        "env-anon-false",
        "env-account-key",
    ],
)
def test_client_configs_never_overrides_explicit_azure_auth(
    no_azure_env, monkeypatch, mocker, env_vars, cfg, conf_proto, conf_val
):
    for name, value in env_vars.items():
        monkeypatch.setenv(name, value)
    if conf_proto is not None:
        monkeypatch.setitem(conf, conf_proto, conf_val)
    probe = mocker.patch(
        "datachain.client.azure.BlobServiceClient",
        side_effect=AssertionError("Anonymous bucket probe must not run"),
    )
    session_cfg, read_cfg = client_configs(["az://public"], None, None, cfg, True)
    probe.assert_not_called()
    assert session_cfg.get("anon") is not True
    assert read_cfg.get("anon") is not True


def test_client_configs_preserves_transport_auth_and_explicit_per_call_anon(
    no_azure_env, mocker
):
    from azure.core.pipeline.transport import AioHttpTransport

    transport = AioHttpTransport()
    probe = mocker.patch(
        "datachain.client.azure.BlobServiceClient",
        side_effect=AssertionError("Anonymous bucket probe must not run"),
    )
    session_cfg, read_cfg = client_configs(
        ["az://public"],
        None,
        None,
        {"account_name": "acct", "transport": transport},
        True,
    )
    probe.assert_not_called()
    assert session_cfg.get("anon") is not True
    assert read_cfg.get("anon") is not True

    # Explicit per-call anon=True still takes precedence.
    session_anon, read_anon = client_configs(
        ["az://public"],
        None,
        True,
        {"account_name": "acct", "transport": transport},
        True,
    )
    assert session_anon["anon"] is True
    assert read_anon["anon"] is True


def test_ini_string_anon_false_and_env_anon_false_pass_explicit_bool(
    no_azure_env, monkeypatch
):
    monkeypatch.setitem(conf, "az", {"anon": "false"})
    fs_ini = AzureClient.create_fs(account_name="acct-ini")
    assert fs_ini.anon is False
    assert fs_ini.storage_options["anon"] is False

    monkeypatch.delitem(conf, "az")
    monkeypatch.setenv("AZURE_STORAGE_ANON", "false")
    fs_env = AzureClient.create_fs(account_name="acct-env")
    assert fs_env.anon is False
    assert fs_env.storage_options["anon"] is False


def test_account_host_rejected_when_adlfs_does_not_support_it(no_azure_env, mocker):
    mocker.patch("datachain.client.azure._ADLFS_SUPPORTS_ACCOUNT_HOST", False)
    with pytest.raises(ValueError, match="account_host"):
        AzureClient.create_fs(account_name="acct", account_host="custom.example.test")


@pytest.mark.parametrize(
    "env_vars, extra_kwargs",
    [
        ({"AZURE_TOKEN_CREDENTIALS": "AzureCliCredential"}, {}),
        (
            {},
            {"identity_config": {"object_id": "11111111-1111-1111-1111-111111111111"}},
        ),
    ],
    ids=["token-credentials-env", "managed-identity-config"],
)
def test_explicit_provider_selection_does_not_downgrade_to_anonymous(
    no_azure_env, monkeypatch, mocker, env_vars, extra_kwargs
):
    for name, value in env_vars.items():
        monkeypatch.setenv(name, value)
    probe = mocker.patch(
        "datachain.client.azure._cannot_authenticate",
        side_effect=AssertionError("Explicit provider selection must not probe"),
    )
    fs = AzureClient.create_fs(account_name="acct", **extra_kwargs)
    probe.assert_not_called()
    assert not fs.anon


def test_fsspec_version_aware_false_does_not_strip_default_versions(
    no_azure_env, monkeypatch, mocker
):
    monkeypatch.setitem(conf, "abfs", {"version_aware": False})
    mocker.patch("datachain.client.azure._cannot_authenticate", return_value=True)
    assert AzureClient.create_fs(account_name="acct").version_aware is True
    assert (
        AzureClient.create_fs(account_name="acct", version_aware=False).version_aware
        is False
    )


def test_caller_supplied_transport_bypasses_sync_probe_and_stays_open(
    no_azure_env, mocker
):
    from azure.core.pipeline.transport import AioHttpTransport, RequestsTransport

    probe = mocker.patch(
        "datachain.client.azure._cannot_authenticate",
        side_effect=AssertionError("Caller-supplied transport must not run sync probe"),
    )
    aio_transport = AioHttpTransport()
    fs_aio = AzureClient.create_fs(account_name="acct", transport=aio_transport)
    assert not fs_aio.anon

    req_transport = RequestsTransport()
    close_spy = mocker.spy(req_transport, "close")
    fs_req = AzureClient.create_fs(
        account_name="acct2",
        transport=req_transport,
        exclude_managed_identity_credential=True,
    )
    assert not fs_req.anon
    close_spy.assert_not_called()
    probe.assert_not_called()


def test_probe_supports_legacy_credential_without_context_manager(no_azure_env, mocker):
    class LegacyCredential:
        def __init__(self, **kwargs):
            self.closed = False

        def get_token(self, *scopes, **kwargs):
            raise CredentialUnavailableError("unavailable")

        def close(self):
            self.closed = True

    created: list[LegacyCredential] = []

    def factory(**kwargs):
        cred = LegacyCredential(**kwargs)
        created.append(cred)
        return cred

    mocker.patch("azure.identity.DefaultAzureCredential", side_effect=factory)
    assert AzureClient.create_fs(account_name="legacy").anon
    assert len(created) == 1
    assert created[0].closed


def test_successful_probe_passes_explicit_anon_false(no_azure_env, mocker):
    mocker.patch("datachain.client.azure._cannot_authenticate", return_value=False)
    fs = AzureClient.create_fs(account_name="explicit-auth")
    assert not fs.anon
    assert fs.storage_options["anon"] is False


def test_expired_negative_cache_refresh_timeout_preserves_anonymous_mode(
    no_azure_env, mocker
):
    now = mocker.patch("datachain.client.azure.time.monotonic", return_value=0.0)
    probe = mocker.patch(
        "datachain.client.azure._cannot_authenticate",
        side_effect=[True, subprocess.TimeoutExpired("az", 10)],
    )
    assert AzureClient.create_fs(account_name="pub").anon
    now.return_value = 61.0
    assert AzureClient.create_fs(account_name="pub2").anon
    assert probe.call_count == 2
    # Entry was re-stamped, so immediate follow-up does not re-probe.
    now.return_value = 70.0
    assert AzureClient.create_fs(account_name="pub3").anon
    assert probe.call_count == 2


def test_base_exception_in_probe_owner_does_not_crash_waiter(no_azure_env, mocker):
    started, release = threading.Event(), threading.Event()
    calls = 0

    def probe_fn(_credential):
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            assert release.wait(5)
            raise KeyboardInterrupt("owner interrupted")
        return True

    mocker.patch("datachain.client.azure._cannot_authenticate", side_effect=probe_fn)

    with ThreadPoolExecutor(max_workers=2) as pool:
        owner = pool.submit(AzureClient.create_fs, account_name="a")
        assert started.wait(5)
        waiter = pool.submit(AzureClient.create_fs, account_name="b")
        time.sleep(0.05)
        release.set()
        with pytest.raises(KeyboardInterrupt):
            owner.result(timeout=5)
        assert waiter.result(timeout=5).anon
    assert calls == 2


def test_reset_credential_state_after_fork_clears_inflight_and_cache(no_azure_env):
    from datachain.client import azure as azure_mod

    key = (frozenset(), frozenset())
    azure_mod._CREDENTIAL_CHECKS[key] = (0.0, True)
    azure_mod._IN_FLIGHT_PROBES[key] = (threading.Event(), [])

    _reset_credential_state_after_fork()

    assert azure_mod._CREDENTIAL_CHECKS == {}
    assert azure_mod._IN_FLIGHT_PROBES == {}


def test_pickle_and_json_restore_respect_rotated_account_key(no_azure_env, monkeypatch):
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_KEY", "b2xk")
    first = AzureClient.create_fs(account_name="rotacct")
    assert first.account_key == "b2xk"
    pickled = pickle.dumps(first)
    as_json = first.to_json()

    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_KEY", "bmV3")
    from_pickle = pickle.loads(pickled)  # noqa: S301
    from_json = AbstractFileSystem.from_json(as_json)

    assert from_pickle is not first
    assert from_pickle.account_key == "bmV3"
    assert from_json is not first
    assert from_json.account_key == "bmV3"


def test_get_fs_concurrent_across_multiple_event_loops(no_azure_env, mocker):
    started, release = threading.Event(), threading.Event()
    calls = 0

    def slow_create_fs(**kwargs):
        nonlocal calls
        calls += 1
        started.set()
        assert release.wait(5)
        return MagicMock(anon=True)

    mocker.patch.object(AzureClient, "create_fs", side_effect=slow_create_fs)
    client = AzureClient("mycontainer", {"account_name": "crossloop"}, MagicMock())

    def run_in_own_loop():
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(client._get_fs())
        finally:
            loop.close()

    with ThreadPoolExecutor(max_workers=3) as pool:
        f1 = pool.submit(run_in_own_loop)
        assert started.wait(5)
        f2 = pool.submit(run_in_own_loop)
        f3 = pool.submit(run_in_own_loop)
        time.sleep(0.05)
        release.set()
        results = [f1.result(timeout=5), f2.result(timeout=5), f3.result(timeout=5)]

    assert calls == 1
    assert results[0] is results[1] is results[2]


def test_get_fs_single_loop_waiter_cancellation_does_not_livelock(no_azure_env, mocker):
    started, release = threading.Event(), threading.Event()
    expected = MagicMock(anon=True)

    def slow_create_fs(**kwargs):
        started.set()
        assert release.wait(5)
        return expected

    mocker.patch.object(AzureClient, "create_fs", side_effect=slow_create_fs)
    client = AzureClient("mycontainer", {"account_name": "cancel1"}, MagicMock())

    async def run():
        owner = asyncio.create_task(client._get_fs())
        assert await asyncio.to_thread(started.wait, 5)
        waiter = asyncio.create_task(client._get_fs())
        await asyncio.sleep(0)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(waiter, timeout=2)
        release.set()
        return await asyncio.wait_for(owner, timeout=2)

    assert asyncio.run(run()) is expected
    assert client._fs is expected


def test_get_fs_multi_loop_waiter_cancellation_preserves_owner(no_azure_env, mocker):
    started, release = threading.Event(), threading.Event()
    expected = MagicMock(anon=True)

    def slow_create_fs(**kwargs):
        started.set()
        assert release.wait(5)
        return expected

    mocker.patch.object(AzureClient, "create_fs", side_effect=slow_create_fs)
    client = AzureClient("mycontainer", {"account_name": "cancel2"}, MagicMock())

    def run_owner():
        return asyncio.run(client._get_fs())

    def run_cancelled_waiter():
        async def _wait():
            task = asyncio.create_task(client._get_fs())
            await asyncio.sleep(0.02)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=2)
            return "cancelled"

        return asyncio.run(_wait())

    with ThreadPoolExecutor(max_workers=2) as pool:
        owner_fut = pool.submit(run_owner)
        assert started.wait(5)
        waiter_fut = pool.submit(run_cancelled_waiter)
        assert waiter_fut.result(timeout=5) == "cancelled"
        release.set()
        assert owner_fut.result(timeout=5) is expected


@pytest.mark.parametrize("cancel_owner_first", [False, True])
def test_get_fs_cancel_all_pattern_does_not_hang_or_restart(
    no_azure_env, mocker, cancel_owner_first
):
    started, release = threading.Event(), threading.Event()
    calls = 0

    def slow_create_fs(**kwargs):
        nonlocal calls
        calls += 1
        started.set()
        release.wait(5)
        return MagicMock(anon=True)

    mocker.patch.object(AzureClient, "create_fs", side_effect=slow_create_fs)
    client = AzureClient("mycontainer", {"account_name": "cancelall"}, MagicMock())

    async def run():
        owner = asyncio.create_task(client._get_fs())
        assert await asyncio.to_thread(started.wait, 5)
        waiters = [asyncio.create_task(client._get_fs()) for _ in range(3)]
        await asyncio.sleep(0)
        tasks = [owner, *waiters] if cancel_owner_first else [*waiters, owner]
        for t in tasks:
            t.cancel()
        results = await asyncio.wait_for(
            asyncio.gather(*tasks, return_exceptions=True), timeout=2
        )
        release.set()
        return results

    results = asyncio.run(run())
    assert all(isinstance(r, asyncio.CancelledError) for r in results)
    assert calls == 1


def test_get_fs_owner_cancellation_allows_live_waiter_to_finish(no_azure_env, mocker):
    started, release = threading.Event(), threading.Event()
    calls = 0
    expected = MagicMock(anon=True)

    def create_fs(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            release.wait(5)
            return MagicMock(anon=True)
        return expected

    mocker.patch.object(AzureClient, "create_fs", side_effect=create_fs)
    client = AzureClient("mycontainer", {"account_name": "takeover"}, MagicMock())

    async def run():
        owner = asyncio.create_task(client._get_fs())
        assert await asyncio.to_thread(started.wait, 5)
        waiter = asyncio.create_task(client._get_fs())
        await asyncio.sleep(0)
        owner.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(owner, timeout=2)
        res = await asyncio.wait_for(waiter, timeout=2)
        release.set()
        return res

    assert asyncio.run(run()) is expected
    assert calls == 2


def test_azure_client_is_picklable_after_get_fs(no_azure_env, mocker):
    mocker.patch("datachain.client.azure._cannot_authenticate", return_value=True)
    client = AzureClient("mycontainer", {"account_name": "picklable"}, None)
    fs = asyncio.run(client._get_fs())
    assert fs.anon

    restored = pickle.loads(pickle.dumps(client))  # noqa: S301
    assert restored.name == "mycontainer"
    assert restored.fs.anon


def test_azure_client_resets_state_after_pid_change_during_init(no_azure_env, mocker):
    from concurrent.futures import Future

    mocker.patch("datachain.client.azure._cannot_authenticate", return_value=True)
    client = AzureClient("mycontainer", {"account_name": "forkclient"}, None)
    # Simulate an inherited pending future and locked lock from a parent process.
    pending: Future = Future()
    pending.set_running_or_notify_cancel()
    client._fs_init_future = pending
    client._fs_init_lock.acquire()
    client._fs_init_pid = os.getpid() + 999999

    fs = asyncio.run(asyncio.wait_for(client._get_fs(), timeout=2))
    assert fs.anon
    assert client._fs_init_pid == os.getpid()


@pytest.mark.parametrize("use_async", [False, True], ids=["sync-fs", "async-get-fs"])
def test_retained_auto_anon_client_reevaluates_after_negative_ttl(
    no_azure_env, mocker, use_async
):
    now = mocker.patch("datachain.client.azure.time.monotonic", return_value=0.0)
    probe = mocker.patch(
        "datachain.client.azure._cannot_authenticate", side_effect=[True, False]
    )
    client = AzureClient("mycontainer", {"account_name": "retained"}, None)

    first = asyncio.run(client._get_fs()) if use_async else client.fs
    assert first.anon

    now.return_value = 30.0
    still_anon = asyncio.run(client._get_fs()) if use_async else client.fs
    assert still_anon is first
    assert probe.call_count == 1

    now.return_value = 61.0
    upgraded = asyncio.run(client._get_fs()) if use_async else client.fs
    assert not upgraded.anon
    assert upgraded is not first
    assert probe.call_count == 2


def test_retained_explicit_anon_client_never_reevaluates(no_azure_env, mocker):
    now = mocker.patch("datachain.client.azure.time.monotonic", return_value=0.0)
    probe = mocker.patch(
        "datachain.client.azure._cannot_authenticate",
        side_effect=AssertionError("Explicit anon=True must never probe"),
    )
    client = AzureClient(
        "mycontainer", {"account_name": "explicit", "anon": True}, None
    )
    first = asyncio.run(client._get_fs())
    assert first.anon
    now.return_value = 120.0
    assert asyncio.run(client._get_fs()) is first
    assert client.fs is first
    probe.assert_not_called()


@pytest.mark.parametrize(
    "status, body",
    [
        (500, b'{"error":"server_error","error_description":"IMDS internal error"}'),
        (429, b'{"error":"too_many_requests","error_description":"throttled"}'),
    ],
    ids=["imds-500", "imds-429"],
)
def test_real_imds_reachable_500_or_429_fails_fast_without_caching(
    no_azure_env, mocker, status, body
):
    from azure.core.pipeline.transport import RequestsTransport

    from datachain.client import azure as azure_mod

    probe_reply = _make_imds_response(
        400, b'{"error":"invalid_request"}', "application/json"
    )
    err_reply = _make_imds_response(status, body, "application/json")
    mocker.patch.object(RequestsTransport, "send", side_effect=[probe_reply, err_reply])
    with pytest.raises(ClientAuthenticationError, match="Token request error"):
        AzureClient.create_fs(account_name="private", **_ONLY_MI_KWARGS)
    assert azure_mod._CREDENTIAL_CHECKS == {}


def test_real_dac_auth_denial_takes_precedence_over_earlier_cli_timeout(
    no_azure_env, mocker
):
    from datachain.client import azure as azure_mod

    now = mocker.patch("datachain.client.azure.time.monotonic", return_value=0.0)

    def fake_which(name):
        return f"/usr/bin/{name}" if name in ("az", "azd") else None

    mode = "absent"

    def fake_check_output(args, **kwargs):
        exe = os.path.basename(args[0])
        if mode == "absent":
            if exe == "az":
                raise subprocess.CalledProcessError(
                    1, args, stderr="ERROR: Please run 'az login' to setup account."
                )
            raise subprocess.CalledProcessError(
                1, args, stderr="not logged in, run `azd auth login` to login"
            )
        if exe == "az":
            raise subprocess.TimeoutExpired("az", 10)
        raise subprocess.CalledProcessError(
            1, args, stderr="ERROR: AADSTS53003: Blocked by Conditional Access."
        )

    mocker.patch("shutil.which", side_effect=fake_which)
    mocker.patch("subprocess.check_output", side_effect=fake_check_output)
    opts = {
        "exclude_environment_credential": True,
        "exclude_workload_identity_credential": True,
        "exclude_managed_identity_credential": True,
        "exclude_shared_token_cache_credential": True,
        "exclude_visual_studio_code_credential": True,
        "exclude_powershell_credential": True,
        "exclude_broker_credential": True,
    }

    # Fresh probe: az timeout + azd AADSTS53003 raises ClientAuthenticationError.
    mode = "timeout_then_denial"
    with pytest.raises(ClientAuthenticationError, match="AADSTS53003"):
        AzureClient.create_fs(account_name="priv", **opts)
    assert azure_mod._CREDENTIAL_CHECKS == {}

    # Expired negative-cache refresh: must NOT renew negative cache on azd denial.
    mode = "absent"
    assert AzureClient.create_fs(account_name="pub", **opts).anon
    mode = "timeout_then_denial"
    now.return_value = 61.0
    with pytest.raises(ClientAuthenticationError, match="AADSTS53003"):
        AzureClient.create_fs(account_name="pub2", **opts)


@pytest.mark.parametrize("use_async", [False, True], ids=["sync-fs", "async-get-fs"])
def test_retained_auto_anon_client_preserves_fs_on_reeval_failure(
    no_azure_env, mocker, caplog, use_async
):
    now = mocker.patch("datachain.client.azure.time.monotonic", return_value=0.0)
    probe = mocker.patch(
        "datachain.client.azure._cannot_authenticate",
        side_effect=[True, ClientAuthenticationError("transient denial")],
    )
    client = AzureClient("mycontainer", {"account_name": "keepanon"}, None)
    first = asyncio.run(client._get_fs()) if use_async else client.fs
    assert first.anon

    # Expired deadline: sync metadata helpers must not trigger re-evaluation.
    now.return_value = 61.0
    assert client._is_version_aware() is True
    assert client.rel_path("mycontainer/a.txt") == "a.txt"
    assert probe.call_count == 1

    # Re-evaluation via fs / _get_fs keeps existing anon fs and advances deadline.
    with caplog.at_level(logging.WARNING, logger="datachain"):
        kept = asyncio.run(client._get_fs()) if use_async else client.fs
    assert kept is first
    assert probe.call_count == 2
    assert "keeping anonymous mode" in caplog.text

    now.return_value = 70.0
    assert (asyncio.run(client._get_fs()) if use_async else client.fs) is first
    assert probe.call_count == 2


def test_pickled_auto_anon_client_drops_host_clock_deadline(no_azure_env, mocker):
    now = mocker.patch("datachain.client.azure.time.monotonic", return_value=1000000.0)
    probe = mocker.patch(
        "datachain.client.azure._cannot_authenticate", side_effect=[True, False]
    )
    client = AzureClient("mycontainer", {"account_name": "clockshift"}, None)
    assert client.fs.anon
    raw = pickle.dumps(client)

    # Restored on another host whose monotonic clock is much smaller, with fresh cache.
    from datachain.client import azure as azure_mod

    azure_mod._CREDENTIAL_CHECKS.clear()
    now.return_value = 1000.0
    restored = pickle.loads(raw)  # noqa: S301
    assert restored._fs is None
    assert restored._fs_auto_anon_retry_at is None
    assert not restored.fs.anon
    assert probe.call_count == 2


def test_failing_warning_log_handler_does_not_strand_waiters(no_azure_env, mocker):
    started, release = threading.Event(), threading.Event()

    def slow_probe(_credential):
        started.set()
        assert release.wait(5)
        return True

    mocker.patch("datachain.client.azure._cannot_authenticate", side_effect=slow_probe)
    mocker.patch(
        "datachain.client.azure.logger.warning",
        side_effect=RuntimeError("log handler boom"),
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        owner = pool.submit(AzureClient.create_fs, account_name="a")
        assert started.wait(5)
        waiter = pool.submit(AzureClient.create_fs, account_name="b")
        time.sleep(0.05)
        release.set()
        with pytest.raises(RuntimeError, match="log handler boom"):
            owner.result(timeout=5)
        assert waiter.result(timeout=5).anon


def test_parse_connection_string_fallback_on_import_error(mocker):
    import builtins

    from datachain.client.azure import _parse_connection_string

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "azure.storage.blob._shared.base_client":
            raise ImportError("moved")
        return real_import(name, *args, **kwargs)

    mocker.patch("builtins.__import__", side_effect=fake_import)
    url, has_creds = _parse_connection_string(
        "DefaultEndpointsProtocol=http;AccountName=acct;AccountKey=a2V5"
    )
    assert url == "https://acct.blob.core.windows.net"
    assert has_creds is True
    url2, has_creds2 = _parse_connection_string(
        "BlobEndpoint=https://acct.blob.core.windows.net?foo=bar"
    )
    assert url2 == "https://acct.blob.core.windows.net"
    assert has_creds2 is False


def test_account_host_allowed_when_connection_string_overrides_on_old_adlfs(
    no_azure_env, mocker
):
    mocker.patch("datachain.client.azure._ADLFS_SUPPORTS_ACCOUNT_HOST", False)
    conn_str = "BlobEndpoint=https://acct.blob.core.windows.net;AccountKey=a2V5;"
    fs = AzureClient.create_fs(
        account_name="acct",
        account_host="ignored.example.test",
        connection_string=conn_str,
    )
    assert not fs.anon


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
