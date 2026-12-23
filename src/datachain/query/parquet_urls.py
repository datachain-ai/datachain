"""Unified HTTPS URL + Bearer header transport for native Parquet ingestion.

Shared by DuckDB (CLI) and ClickHouse (Studio). Storage clients remain the sole
owner of cloud credentials: S3/MinIO/R2 use presigned/public HTTPS URLs; GCS
uses signed/public URLs or OAuth2 Bearer headers (``gcloud login`` / WIF);
Azure uses SAS/public URLs or Entra ID Bearer headers (``az login``).
"""

import inspect
import os
import re
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

from datachain.lib.file import File

DEFAULT_URL_EXPIRES_SEC = 3600
_MIN_TOKEN_TTL_SEC = 1800.0
_SECRET_QUERY_RE = re.compile(r"(\?)[^\s'\"#]+")
_BEARER_RE = re.compile(r"(Bearer\s+)[^\s'\"\\,;]+", re.IGNORECASE)
_USERINFO_RE = re.compile(r"(://)[^/@\s]+@")
_AMBIGUOUS_KEY_CHARS = frozenset("?#*")


@dataclass(frozen=True)
class HttpAccess:
    """Resolved HTTPS URL and optional HTTP headers for one Parquet file."""

    url: str = field(repr=False)
    origin: str
    headers: tuple[tuple[str, str], ...] = field(default=(), repr=False)


def redact_url_secrets(text: str) -> str:
    """Strip URL query strings (signatures/SAS/STS), Bearer tokens, and userinfo."""
    out = _SECRET_QUERY_RE.sub(r"\1<REDACTED>", text)
    out = _BEARER_RE.sub(r"\1<REDACTED>", out)
    return _USERINFO_RE.sub(r"\1<REDACTED>@", out)


def _make_access(
    url: str, headers: tuple[tuple[str, str], ...] = ()
) -> tuple[HttpAccess | None, str | None]:
    p = urlsplit(url)
    if p.username is not None or p.password is not None or not p.netloc:
        return None, "URL with embedded userinfo or missing host is not native"
    if any(ch in p.path for ch in _AMBIGUOUS_KEY_CHARS):
        return None, "ambiguous glob/control characters in resolved URL path"
    scheme, netloc = p.scheme.lower(), p.netloc.lower()
    norm = urlunsplit((scheme, netloc, p.path, p.query, p.fragment))
    return HttpAccess(url=norm, origin=f"{scheme}://{netloc}", headers=headers), None


def _gcs_bearer_token(client: Any) -> str | None:
    creds_wrap = getattr(client.fs, "credentials", None)
    creds = getattr(creds_wrap, "credentials", creds_wrap)
    if creds is None:
        return None
    expiry = getattr(creds, "expiry", None)
    exp_soon = (
        isinstance(expiry, datetime)
        and (
            (expiry if expiry.tzinfo else expiry.replace(tzinfo=UTC))
            - datetime.now(UTC)
        ).total_seconds()
        < _MIN_TOKEN_TTL_SEC
    )
    if (
        not getattr(creds, "token", None)
        or getattr(creds, "expired", False)
        or exp_soon
    ):
        try:
            from google.auth.transport.requests import Request

            creds.refresh(Request())
        except Exception:  # noqa: BLE001
            return None
        if getattr(creds, "expired", False):
            return None
    token = getattr(creds, "token", None)
    return str(token) if token else None


def _resolve_gcs(
    client: Any, file: File, ver: str | None, expires: int
) -> tuple[HttpAccess | None, str | None]:
    fs = client.fs
    if getattr(fs, "requester_pays", False):
        return None, "GCS requester_pays is not supported natively"
    if ver and not getattr(fs, "version_aware", True):
        return None, "GCS versioned object with version_aware=False not native"
    ep = (
        getattr(fs, "_location", None)
        or getattr(fs, "endpoint_url", None)
        or (getattr(fs, "storage_options", None) or {}).get("endpoint_url")
        or os.environ.get("STORAGE_EMULATOR_HOST")
    )
    endpoint = str(ep).rstrip("/") if ep else "https://storage.googleapis.com"
    if endpoint == "https://storage.googleapis.com":
        with suppress(Exception):
            return _make_access(client.url(file.path, expires=expires, version_id=ver))

    token = _gcs_bearer_token(client)
    bucket = getattr(client, "name", "") or ""
    if not token or not bucket:
        return None, "GCS neither signed URL nor Bearer token available"
    enc = quote(file.path, safe="/")
    q = f"?generation={quote(ver, safe='')}" if ver else ""
    return _make_access(
        f"{endpoint}/{bucket}/{enc}{q}",
        headers=(("Authorization", f"Bearer {token}"),),
    )


def _azure_blob_url(client: Any, path: str) -> str | None:
    fs = client.fs
    container = getattr(client, "name", "") or ""
    svc = getattr(fs, "service_client", None)
    if svc is not None and container:
        if hasattr(svc, "get_blob_client"):
            with suppress(Exception):
                return str(svc.get_blob_client(container, path).url)
        if getattr(svc, "url", None):
            base = str(svc.url).rstrip("/")
            return f"{base}/{container}/{quote(path, safe='/')}"
    if (account := getattr(fs, "account_name", None)) and container:
        host = getattr(fs, "account_host", None) or f"{account}.blob.core.windows.net"
        return f"https://{host}/{container}/{quote(path, safe='/')}"
    return None


def _azure_bearer_token(client: Any) -> str | None:
    scope = "https://storage.azure.com/.default"
    for attr in ("sync_credential", "credential"):
        cred = getattr(client.fs, attr, None)
        if cred is None or not hasattr(cred, "get_token"):
            continue
        with suppress(Exception):
            tok = cred.get_token(scope)
            if inspect.iscoroutine(tok):
                tok.close()
                continue
            if inspect.isawaitable(tok):
                continue
            if tok and getattr(tok, "token", None):
                return str(tok.token)
    return None


def _resolve_azure(
    client: Any, file: File, ver: str | None, expires: int
) -> tuple[HttpAccess | None, str | None]:
    fs = client.fs
    blob_url = _azure_blob_url(client, file.path)
    ver_q = f"versionid={quote(ver, safe='')}" if ver else ""

    if blob_url:
        if getattr(fs, "anon", False):
            return _make_access(f"{blob_url}?{ver_q}" if ver_q else blob_url)
        if sas := getattr(fs, "sas_token", None):
            sas_clean = str(sas).lstrip("?")
            suffix = f"{sas_clean}&{ver_q}" if ver_q else sas_clean
            return _make_access(f"{blob_url}?{suffix}")

    with suppress(Exception):
        return _make_access(client.url(file.path, expires=expires, version_id=ver))

    token = _azure_bearer_token(client)
    if not token or not blob_url:
        return None, "Azure neither SAS URL nor Bearer token available"
    return _make_access(
        f"{blob_url}?{ver_q}" if ver_q else blob_url,
        headers=(
            ("Authorization", f"Bearer {token}"),
            ("x-ms-version", "2020-10-02"),
        ),
    )


def resolve_http_access(  # noqa: PLR0911
    file: File, *, expires: int = DEFAULT_URL_EXPIRES_SEC
) -> tuple[HttpAccess | None, str | None]:
    """Resolve a remote ``File`` to an ``HttpAccess(url, origin, headers)``."""
    client = file._catalog.get_client(file.source) if file._catalog else None
    if client is None:
        return None, "missing storage client"
    if any(ch in file.path for ch in _AMBIGUOUS_KEY_CHARS):
        return None, f"ambiguous key characters in {file.path!r}"

    ver = file.version if file.version and file.version != "null" else None
    prefix = getattr(client, "PREFIX", "")
    if prefix == "s3://":
        fs = client.fs
        if getattr(fs, "requester_pays", False) or getattr(
            fs, "s3_additional_kwargs", None
        ):
            return None, "S3 requester_pays or s3_additional_kwargs not native"
        try:
            return _make_access(client.url(file.path, expires=expires, version_id=ver))
        except Exception as exc:  # noqa: BLE001
            return None, f"S3 URL signing failed: {redact_url_secrets(str(exc))}"
    if prefix == "gs://":
        return _resolve_gcs(client, file, ver, expires)
    if prefix in ("az://", "abfs://", "abfss://"):
        return _resolve_azure(client, file, ver, expires)
    if prefix in ("http://", "https://"):
        if (
            getattr(client, "client_config", None)
            or getattr(client.fs, "client_kwargs", None)
            or getattr(client.fs, "kwargs", None)
        ):
            return None, "HTTP client with custom kwargs/headers not native"
        return _make_access(client.url(file.path))
    return None, f"unsupported remote storage scheme {prefix!r}"
