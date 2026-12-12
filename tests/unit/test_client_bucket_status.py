import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from azure.core.exceptions import (
    ClientAuthenticationError,
    HttpResponseError,
    ResourceNotFoundError,
)
from fsspec.config import conf
from gcsfs.retry import HttpError
from google.api_core import exceptions as google_exceptions
from google.auth.exceptions import DefaultCredentialsError

from datachain.cli import handle_bucket_command, handle_command
from datachain.client import bucket_status
from datachain.client.azure import AzureClient
from datachain.client.fsspec import BucketStatus
from datachain.client.gcs import GCSClient
from datachain.client.s3 import ClientS3

AZ_DENIED = "Access denied to Azure container 'c' — check credentials/configuration"
GCS_DENIED = "Access denied to GCS bucket 'b' — check credentials/permissions"


def _azure_http_error(status_code):
    resp = MagicMock(status_code=status_code)
    return HttpResponseError(message="test", response=resp)


@pytest.mark.parametrize(
    "uri",
    [
        "s3://my-bucket/some/path",
        "gs://my-bucket/dir",
        "az://my-container/blob",
    ],
)
def test_bucket_status_rejects_path_component(uri):
    with pytest.raises(ValueError, match="path in a bucket is not allowed"):
        bucket_status(uri)


@pytest.mark.parametrize(
    "anon_effect, auth_effect, expected",
    [
        (None, None, BucketStatus(True, "anonymous")),
        (
            FileNotFoundError,
            None,
            BucketStatus(False, "denied", "GCS bucket 'b' not found"),
        ),
        (
            HttpError({"code": 404, "message": ""}),
            None,
            BucketStatus(False, "denied", "GCS bucket 'b' not found"),
        ),
        (PermissionError, None, BucketStatus(True, "authenticated")),
        (
            PermissionError,
            FileNotFoundError,
            BucketStatus(False, "denied", "GCS bucket 'b' not found"),
        ),
        (
            PermissionError,
            google_exceptions.Forbidden("no access"),
            BucketStatus(True, "denied", "403 no access"),
        ),
        (
            PermissionError,
            google_exceptions.PermissionDenied("denied"),
            BucketStatus(True, "denied", "403 denied"),
        ),
        (
            PermissionError,
            HttpError({"code": 404, "message": ""}),
            BucketStatus(False, "denied", "GCS bucket 'b' not found"),
        ),
        (
            PermissionError,
            HttpError({"code": 403, "message": ""}),
            BucketStatus(True, "denied", GCS_DENIED),
        ),
        (
            PermissionError,
            PermissionError("denied"),
            BucketStatus(True, "denied", GCS_DENIED),
        ),
    ],
    ids=[
        "anon-ok",
        "anon-404",
        "anon-http-404",
        "auth-ok",
        "auth-404",
        "auth-forbidden",
        "auth-perm-denied",
        "auth-http-404",
        "auth-http-403",
        "auth-permission-error",
    ],
)
@patch.object(GCSClient, "create_fs")
def test_gcs_bucket_status(mock_create_fs, anon_effect, auth_effect, expected):
    anon_fs, auth_fs = MagicMock(), MagicMock()
    mock_create_fs.side_effect = [anon_fs, auth_fs]
    anon_fs._call = AsyncMock(side_effect=anon_effect)
    auth_fs._info = AsyncMock(side_effect=auth_effect)
    assert GCSClient.bucket_status("b") == expected
    anon_fs._call.assert_awaited_once_with(
        "GET", "b/{}/o", "b", maxResults=1, json_out=True
    )


@patch.object(GCSClient, "create_fs")
def test_gcs_bucket_status_propagates_connection_error(mock_create_fs):
    anon_fs, auth_fs = MagicMock(), MagicMock()
    mock_create_fs.side_effect = [anon_fs, auth_fs]
    anon_fs._call = AsyncMock(side_effect=PermissionError)
    auth_fs._info = AsyncMock(side_effect=ConnectionResetError("reset"))
    with pytest.raises(ConnectionResetError):
        GCSClient.bucket_status("b")


def test_gcs_bucket_status_reports_failed_credential_construction():
    anon_fs = MagicMock()
    anon_fs._call = AsyncMock(side_effect=PermissionError)
    with patch.object(
        GCSClient,
        "create_fs",
        side_effect=[anon_fs, DefaultCredentialsError("bad ADC")],
    ) as create:
        assert GCSClient.bucket_status("private") == BucketStatus(
            True, "denied", "bad ADC"
        )
    assert create.call_args.kwargs["anon"] is False


@pytest.mark.parametrize("client", [ClientS3, GCSClient, AzureClient])
def test_null_credentials_do_not_count_as_explicit(client):
    assert not client.has_explicit_credentials(dict.fromkeys(client.CREDENTIAL_KEYS))


@pytest.mark.parametrize("alias,name", ClientS3._KEY_ALIASES)
def test_null_s3_alias_does_not_inject_credentials(alias, name):
    assert ClientS3._normalize_s3_kwargs({alias: None}) == {}


def _clear_azure_env(monkeypatch):
    for var in list(os.environ):
        if var.startswith(("AZURE_", "IDENTITY_", "MSI_", "IMDS_")):
            monkeypatch.delenv(var, raising=False)


@pytest.mark.parametrize(
    "anon_effect, auth_effect, kwargs, expected",
    [
        (None, None, {"account_name": "a"}, BucketStatus(True, "anonymous")),
        (
            ClientAuthenticationError,
            None,
            {"account_name": "a"},
            BucketStatus(True, "authenticated"),
        ),
        (
            ResourceNotFoundError,
            None,
            {"account_name": "a"},
            BucketStatus(True, "authenticated"),
        ),
        (
            ResourceNotFoundError,
            FileNotFoundError,
            {"account_name": "a"},
            BucketStatus(False, "denied", "Azure container 'c' not found"),
        ),
        (
            _azure_http_error(401),
            None,
            {"account_name": "a"},
            BucketStatus(True, "authenticated"),
        ),
        (None, None, {}, BucketStatus(True, "authenticated")),
        (
            ClientAuthenticationError,
            PermissionError,
            {"account_name": "a"},
            BucketStatus(True, "denied", AZ_DENIED),
        ),
        (
            ClientAuthenticationError,
            ClientAuthenticationError,
            {"account_name": "a"},
            BucketStatus(True, "denied", AZ_DENIED),
        ),
        (
            ClientAuthenticationError,
            _azure_http_error(401),
            {"account_name": "a"},
            BucketStatus(True, "denied", AZ_DENIED),
        ),
        (
            ClientAuthenticationError,
            _azure_http_error(403),
            {"account_name": "a"},
            BucketStatus(True, "denied", AZ_DENIED),
        ),
        (
            ClientAuthenticationError,
            FileNotFoundError,
            {"account_name": "a"},
            BucketStatus(False, "denied", "Azure container 'c' not found"),
        ),
        (
            ClientAuthenticationError,
            ValueError("bad"),
            {"account_name": "a"},
            BucketStatus(False, "denied", "bad"),
        ),
    ],
    ids=[
        "anon-ok",
        "anon-auth-err",
        "anon-404-private-auth-ok",
        "anon-404-real-404",
        "anon-http-401",
        "no-account",
        "auth-perm",
        "auth-client-auth",
        "auth-http-401",
        "auth-http-403",
        "auth-404",
        "auth-value-err",
    ],
)
@patch("datachain.client.azure.BlobServiceClient")
@patch.object(AzureClient, "FS_CLASS")
def test_azure_bucket_status(
    mock_fs_cls, mock_blob_svc, monkeypatch, anon_effect, auth_effect, kwargs, expected
):
    _clear_azure_env(monkeypatch)
    container = MagicMock()
    mock_blob_svc.return_value.get_container_client.return_value = container
    if anon_effect is not None:
        exc = anon_effect if isinstance(anon_effect, BaseException) else anon_effect()
        container.get_container_properties.side_effect = exc

    auth_fs = MagicMock()
    mock_fs_cls.return_value = auth_fs
    auth_fs._info = AsyncMock(side_effect=auth_effect)

    assert AzureClient.bucket_status("c", **kwargs) == expected


@pytest.mark.parametrize("protocol", ["abfs", "az"])
@patch("datachain.client.azure.BlobServiceClient")
def test_azure_bucket_status_step1_uses_fsspec_config_account_name(
    mock_blob_svc, monkeypatch, protocol
):
    _clear_azure_env(monkeypatch)
    monkeypatch.setitem(conf, protocol, {"account_name": "pubacct"})
    with patch.object(
        AzureClient,
        "create_fs",
        side_effect=AssertionError("Step 2 must not run for anonymous container"),
    ):
        assert AzureClient.bucket_status("c") == BucketStatus(True, "anonymous")
    mock_blob_svc.assert_called_once_with(
        account_url="https://pubacct.blob.core.windows.net"
    )


@patch("datachain.client.azure.BlobServiceClient")
def test_azure_bucket_status_step1_uses_env_account_name(mock_blob_svc, monkeypatch):
    _clear_azure_env(monkeypatch)
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_NAME", "envacct")
    with patch.object(
        AzureClient,
        "create_fs",
        side_effect=AssertionError("Step 2 must not run for anonymous container"),
    ):
        assert AzureClient.bucket_status("c") == BucketStatus(True, "anonymous")
    mock_blob_svc.assert_called_once_with(
        account_url="https://envacct.blob.core.windows.net"
    )


@patch("datachain.client.azure.BlobServiceClient")
def test_azure_bucket_status_step1_uses_fsspec_config_account_host(
    mock_blob_svc, monkeypatch
):
    _clear_azure_env(monkeypatch)
    monkeypatch.setitem(
        conf,
        "abfs",
        {"account_name": "pubacct", "account_host": "custom.blob.example.com"},
    )
    with patch.object(
        AzureClient,
        "create_fs",
        side_effect=AssertionError("Step 2 must not run for anonymous container"),
    ):
        assert AzureClient.bucket_status("c") == BucketStatus(True, "anonymous")
    mock_blob_svc.assert_called_once_with(account_url="https://custom.blob.example.com")


@patch("datachain.client.azure.BlobServiceClient")
@patch.object(AzureClient, "FS_CLASS")
def test_azure_bucket_status_connection_string_overrides_env_account_name(
    mock_fs_cls, mock_blob_svc, monkeypatch
):
    _clear_azure_env(monkeypatch)
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_NAME", "accounta")
    conn_str = (
        "DefaultEndpointsProtocol=https;AccountName=accountb;"
        "AccountKey=a2V5;EndpointSuffix=core.windows.net"
    )
    auth_fs = MagicMock()
    auth_fs._info = AsyncMock(return_value={})
    mock_fs_cls.return_value = auth_fs

    assert AzureClient.bucket_status("c", connection_string=conn_str) == BucketStatus(
        True, "authenticated"
    )
    mock_blob_svc.assert_not_called()


@pytest.mark.parametrize(
    "conn_str, expected_url",
    [
        (
            (
                "DefaultEndpointsProtocol=https;AccountName=accountb;"
                "AccountKey=a2V5;EndpointSuffix=core.usgovcloudapi.net"
            ),
            "https://accountb.blob.core.usgovcloudapi.net",
        ),
        (
            "DefaultEndpointsProtocol=http;AccountName=accountb;AccountKey=a2V5;",
            "https://accountb.blob.core.windows.net",
        ),
        (
            "BlobEndpoint=http://localhost:10000/accountb;AccountKey=a2V5;",
            "http://localhost:10000/accountb",
        ),
        (
            "BlobEndpoint=https://accountb.blob.core.windows.net?sv=1&sig=secret;",
            "https://accountb.blob.core.windows.net",
        ),
    ],
    ids=["custom-suffix", "http-without-suffix", "blob-endpoint", "sas-stripped"],
)
@patch("datachain.client.azure.BlobServiceClient")
def test_azure_bucket_status_anon_true_resolves_connection_string_endpoint(
    mock_blob_svc, monkeypatch, conn_str, expected_url
):
    _clear_azure_env(monkeypatch)
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_NAME", "accounta")
    assert AzureClient.bucket_status(
        "c", connection_string=conn_str, anon=True
    ) == BucketStatus(True, "anonymous")
    mock_blob_svc.assert_called_once_with(account_url=expected_url)


@pytest.mark.parametrize(
    "kwargs, conf_val, env_val",
    [
        ({"account_name": "a", "anon": False}, None, None),
        ({"account_name": "a"}, {"anon": "false"}, None),
        ({"account_name": "a"}, None, "false"),
    ],
    ids=["kwarg-anon-false", "ini-anon-false", "env-anon-false"],
)
@patch("datachain.client.azure.BlobServiceClient")
def test_azure_bucket_status_explicit_anon_false_skips_step1(
    mock_blob_svc, monkeypatch, kwargs, conf_val, env_val
):
    _clear_azure_env(monkeypatch)
    if conf_val is not None:
        monkeypatch.setitem(conf, "az", conf_val)
    if env_val is not None:
        monkeypatch.setenv("AZURE_STORAGE_ANON", env_val)
    auth_fs = MagicMock()
    auth_fs._info = AsyncMock(return_value={})
    with patch.object(AzureClient, "create_fs", return_value=auth_fs):
        assert AzureClient.bucket_status("c", **kwargs) == BucketStatus(
            True, "authenticated"
        )
    mock_blob_svc.assert_not_called()


@patch("datachain.client.azure.BlobServiceClient")
def test_azure_bucket_status_endpoint_only_connection_string_classifies_anonymous(
    mock_blob_svc, monkeypatch
):
    _clear_azure_env(monkeypatch)
    conn_str = "BlobEndpoint=https://acct.blob.core.windows.net"

    # Without explicit anon=False, Step 1 probes the endpoint anonymously.
    assert AzureClient.bucket_status("c", connection_string=conn_str) == BucketStatus(
        True, "anonymous"
    )
    mock_blob_svc.assert_called_once_with(
        account_url="https://acct.blob.core.windows.net"
    )

    # Even if Step 2 runs (e.g., explicit anon=False), an unsigned service_client
    # is classified according to actual auth used ("anonymous"), not "authenticated".
    unsigned_fs = MagicMock(
        credential=None,
        account_key=None,
        sas_token=None,
        connection_string=conn_str,
    )
    unsigned_fs.service_client.credential = None
    unsigned_fs._info = AsyncMock(return_value={})
    with patch.object(AzureClient, "create_fs", return_value=unsigned_fs):
        assert AzureClient.bucket_status(
            "c", connection_string=conn_str, anon=False
        ) == BucketStatus(True, "anonymous")


@patch("datachain.client.azure.BlobServiceClient")
@patch.object(AzureClient, "FS_CLASS")
def test_azure_bucket_status_step2_http_500_reraises(
    mock_fs_cls, mock_blob_svc, monkeypatch
):
    _clear_azure_env(monkeypatch)
    auth_fs = MagicMock()
    auth_fs._info = AsyncMock(side_effect=_azure_http_error(500))
    mock_fs_cls.return_value = auth_fs
    with pytest.raises(HttpResponseError):
        AzureClient.bucket_status("c", account_name="a", anon=False)
    mock_blob_svc.assert_not_called()


@patch("datachain.client.azure.BlobServiceClient")
def test_azure_bucket_status_strips_query_from_account_host(mock_blob_svc, monkeypatch):
    _clear_azure_env(monkeypatch)
    assert AzureClient.bucket_status(
        "c",
        account_name="pubacct",
        account_host="pubacct.blob.core.windows.net?sv=1&sig=secret",
    ) == BucketStatus(True, "anonymous")
    mock_blob_svc.assert_called_once_with(
        account_url="https://pubacct.blob.core.windows.net"
    )


@pytest.mark.parametrize(
    "conn_str",
    [
        "BlobEndpoint=https://acct.blob.core.windows.net",
        "BlobEndpoint=https://acct.blob.core.windows.net?foo=bar",
    ],
    ids=["bare-endpoint", "non-sas-query"],
)
@patch("datachain.client.azure.BlobServiceClient")
def test_azure_bucket_status_endpoint_only_ignores_unused_env_key(
    mock_blob_svc, monkeypatch, conn_str
):
    _clear_azure_env(monkeypatch)
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_KEY", "a2V5")

    unsigned_fs = MagicMock(
        credential=None,
        account_key="a2V5",
        sas_token=None,
        connection_string=conn_str,
    )
    unsigned_fs.service_client.credential = None
    unsigned_fs.service_client.url = "https://acct.blob.core.windows.net"
    unsigned_fs._info = AsyncMock(return_value={})
    with patch.object(AzureClient, "create_fs", return_value=unsigned_fs):
        assert AzureClient.bucket_status(
            "c", connection_string=conn_str, anon=False
        ) == BucketStatus(True, "anonymous")
    mock_blob_svc.assert_not_called()


@patch("datachain.client.azure.BlobServiceClient")
@patch.object(AzureClient, "FS_CLASS")
def test_azure_bucket_status_public_access_not_permitted_falls_through(
    mock_fs_cls, mock_blob_svc, monkeypatch
):
    _clear_azure_env(monkeypatch)
    err = _azure_http_error(409)
    err.error_code = "PublicAccessNotPermitted"
    container = MagicMock()
    container.get_container_properties.side_effect = err
    mock_blob_svc.return_value.get_container_client.return_value = container

    auth_fs = MagicMock()
    auth_fs._info = AsyncMock(return_value={})
    mock_fs_cls.return_value = auth_fs

    assert AzureClient.bucket_status("c", account_name="priv") == BucketStatus(
        True, "authenticated"
    )


@patch("datachain.client.azure.BlobServiceClient")
@patch.object(AzureClient, "FS_CLASS")
def test_azure_bucket_status_http_500_reraises(_mock_fs_cls, mock_blob_svc):
    container = MagicMock()
    mock_blob_svc.return_value.get_container_client.return_value = container
    container.get_container_properties.side_effect = _azure_http_error(500)
    with pytest.raises(HttpResponseError):
        AzureClient.bucket_status("c", account_name="a")


def test_handle_command_invalid():
    args = MagicMock(command="nonexistent-cmd")
    assert handle_command(args, MagicMock(), {}) == 1


@patch("datachain.cli.bucket_status_cmd", return_value=0)
def test_handle_bucket_command_status(mock_cmd):
    args = MagicMock(bucket_cmd="status", uri="s3://b", account_name=None)
    assert handle_bucket_command(args, {"anon": True}) == 0
    mock_cmd.assert_called_once_with("s3://b", client_config={"anon": True})


@patch("datachain.cli.bucket_status_cmd", return_value=0)
def test_handle_bucket_command_status_with_account_name(mock_cmd):
    args = MagicMock(bucket_cmd="status", uri="az://c", account_name="acct")
    assert handle_bucket_command(args, {}) == 0
    mock_cmd.assert_called_once_with("az://c", client_config={"account_name": "acct"})


def test_handle_bucket_command_unexpected_subcommand():
    args = MagicMock(bucket_cmd="foobar")
    with pytest.raises(NotImplementedError, match="Unexpected bucket subcommand"):
        handle_bucket_command(args, {})
