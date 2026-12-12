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

from datachain.cli import handle_bucket_command, handle_command
from datachain.client import bucket_status
from datachain.client.azure import AzureClient
from datachain.client.fsspec import BucketStatus
from datachain.client.gcs import GCSClient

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
        (PermissionError, OSError("boom"), BucketStatus(True, "denied", GCS_DENIED)),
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
        "auth-oserror",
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
        "anon-404",
        "anon-http-401",
        "no-account",
        "auth-perm",
        "auth-client-auth",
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
            "BlobEndpoint=http://localhost:10000/accountb;AccountKey=a2V5;",
            "http://localhost:10000/accountb",
        ),
    ],
    ids=["custom-suffix", "blob-endpoint"],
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
