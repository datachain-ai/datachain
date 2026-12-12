import asyncio
import inspect
import logging
import os
import shutil
import threading
import time
from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from email.utils import parsedate_to_datetime
from functools import cached_property
from subprocess import TimeoutExpired
from tempfile import SpooledTemporaryFile
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import unquote
from xml.etree.ElementTree import Element

from adlfs import AzureBlobFileSystem
from azure.core.exceptions import (
    ClientAuthenticationError,
    HttpResponseError,
    ResourceExistsError,
    ResourceNotFoundError,
    ServiceRequestError,
    ServiceResponseError,
)
from azure.storage.blob import BlobServiceClient
from fsspec.asyn import get_loop, sync
from fsspec.config import apply_config
from fsspec.utils import tokenize

from datachain.lib.file import File, FileRow

from .fsspec import BucketStatus, RangeListedClient
from .ranges import Keep, Page, utf16_units

if TYPE_CHECKING:
    from datachain.client.writeconfig import WriteConfig

logger = logging.getLogger("datachain")

# Streams larger than this spill to disk while being buffered for upload_blob;
# smaller ones stay in memory.
_SPOOL_MAX_SIZE = 128 * 1024 * 1024
# Copy chunk size when spooling a source stream, matching the fsspec upload path.
_COPY_BUFFER_SIZE = 8 * 1024 * 1024


_SCOPE = "https://storage.azure.com/.default"
_AUTH_RETRY_TTL = 60.0  # seconds: an az login or an identity may come later
_CREDENTIAL_CHECKS: dict[tuple, tuple[float, bool]] = {}
_IN_FLIGHT_PROBES: dict[tuple, tuple[threading.Event, list[tuple[bool, Any]]]] = {}
_CREDENTIAL_LOCK = threading.Lock()


def _reset_credential_state_after_fork() -> None:
    global _CREDENTIAL_LOCK  # noqa: PLW0603
    _CREDENTIAL_LOCK = threading.Lock()
    _CREDENTIAL_CHECKS.clear()
    _IN_FLIGHT_PROBES.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_credential_state_after_fork)

_ADLFS_INIT_KEYS = (
    frozenset(inspect.signature(AzureBlobFileSystem.__init__).parameters)
    - {"self", "kwargs"}
) | frozenset(
    {
        "use_listings_cache",
        "listings_expiry_time",
        "max_paths",
        "skip_instance_cache",
    }
)
_STORAGE_CREDENTIAL_ENV_VARS = (
    "AZURE_STORAGE_ACCOUNT_KEY",
    "AZURE_STORAGE_CONNECTION_STRING",
    "AZURE_STORAGE_SAS_TOKEN",
    "AZURE_STORAGE_CLIENT_ID",
    "AZURE_STORAGE_CLIENT_SECRET",
    "AZURE_STORAGE_TENANT_ID",
)
_ENVIRONMENT_CREDENTIAL_ENV_VARS = (
    "AZURE_CLIENT_ID",
    "AZURE_TENANT_ID",
    "AZURE_CLIENT_SECRET",
    "AZURE_CLIENT_CERTIFICATE_PATH",
    "AZURE_CLIENT_CERTIFICATE_PASSWORD",
    "AZURE_USERNAME",
    "AZURE_PASSWORD",
)
_WORKLOAD_IDENTITY_ENV_VARS = ("AZURE_FEDERATED_TOKEN_FILE",)
_MANAGED_IDENTITY_ENV_VARS = (
    "IDENTITY_ENDPOINT",
    "IDENTITY_HEADER",
    "IDENTITY_SERVER_THUMBPRINT",
    "IMDS_ENDPOINT",
    "MSI_ENDPOINT",
    "MSI_SECRET",
    "AZURE_POD_IDENTITY_AUTHORITY_HOST",
)


def _identity_environment(
    *, include_account_name: bool = True
) -> frozenset[tuple[str, str]]:
    return frozenset(
        (name, value)
        for name, value in os.environ.items()
        if (include_account_name or name != "AZURE_STORAGE_ACCOUNT_NAME")
        and (
            name.startswith(("AZURE_", "IDENTITY_", "MSI_", "IMDS_"))
            or name
            in (
                "PATH",
                "HOME",
                "AZD_CONFIG_DIR",
                "USERPROFILE",
                "SYSTEMROOT",
                "PROGRAMDATA",
            )
        )
    )


def _azure_env_anon() -> bool:
    return os.getenv("AZURE_STORAGE_ANON", "false").lower() not in (
        "false",
        "0",
        "f",
        "",
    )


def _dac_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in kwargs.items() if k not in _ADLFS_INIT_KEYS}


def _has_explicit_credentials(kwargs: dict[str, Any]) -> bool:
    if kwargs.get("credential") is not None or any(
        kwargs.get(key) for key in AzureClient.CREDENTIAL_KEYS - {"credential"}
    ):
        return True
    if any(os.environ.get(var) for var in _STORAGE_CREDENTIAL_ENV_VARS):
        return True
    if os.environ.get("AZURE_TOKEN_CREDENTIALS", "").strip():
        return True
    if not kwargs.get("exclude_environment_credential") and any(
        os.environ.get(var) for var in _ENVIRONMENT_CREDENTIAL_ENV_VARS
    ):
        return True
    if not kwargs.get("exclude_workload_identity_credential") and (
        any(os.environ.get(var) for var in _WORKLOAD_IDENTITY_ENV_VARS)
        or kwargs.get("workload_identity_client_id")
        or kwargs.get("workload_identity_tenant_id")
    ):
        return True
    return bool(
        not kwargs.get("exclude_managed_identity_credential")
        and (
            any(os.environ.get(var) for var in _MANAGED_IDENTITY_ENV_VARS)
            or kwargs.get("managed_identity_client_id")
            or kwargs.get("identity_config")
            or os.environ.get("AZURE_CLIENT_ID")
        )
    )


def _connection_string_account_url(connection_string: str) -> str | None:
    parts = [p for p in connection_string.rstrip(";").split(";") if p]
    if not parts or any("=" not in p for p in parts):
        return None
    settings = {
        k.strip().upper(): v.strip() for k, v in (p.split("=", 1) for p in parts)
    }
    if settings.get("USEDEVELOPMENTSTORAGE", "").lower() == "true":
        return "http://127.0.0.1:10000/devstoreaccount1"
    if blob_endpoint := settings.get("BLOBENDPOINT"):
        return blob_endpoint.rstrip("/")
    if account_name := settings.get("ACCOUNTNAME"):
        protocol = settings.get("DEFAULTENDPOINTSPROTOCOL") or "https"
        suffix = settings.get("ENDPOINTSUFFIX") or "core.windows.net"
        return f"{protocol}://{account_name}.blob.{suffix}"
    return None


def _resolve_account_url(config: dict[str, Any]) -> str | None:
    if connection_string := (
        config.get("connection_string")
        or os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
    ):
        return _connection_string_account_url(connection_string)
    account_name = config.get("account_name") or os.environ.get(
        "AZURE_STORAGE_ACCOUNT_NAME"
    )
    if not account_name:
        return None
    if account_host := config.get("account_host"):
        return f"https://{account_host}"
    return f"https://{account_name}.blob.core.windows.net"


_BASE_PROTOCOLS = (
    AzureBlobFileSystem.protocol
    if isinstance(AzureBlobFileSystem.protocol, tuple)
    else (AzureBlobFileSystem.protocol,)
)


class _AzureCached(type(AzureBlobFileSystem)):  # type: ignore[misc]
    @property
    def _credential_env_token(cls) -> str:
        return tokenize(_identity_environment())


# Partition fsspec's instance cache dynamically when environment credentials change.
class _AzureFileSystem(AzureBlobFileSystem, metaclass=_AzureCached):
    _extra_tokenize_attributes = (
        *AzureBlobFileSystem._extra_tokenize_attributes,
        "_credential_env_token",
    )
    protocol = _BASE_PROTOCOLS if "az" in _BASE_PROTOCOLS else (*_BASE_PROTOCOLS, "az")


def _find_cause(
    exc: BaseException,
    exc_types: type[BaseException] | tuple[type[BaseException], ...],
) -> BaseException | None:
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, exc_types):
            return current
        if current.__cause__ is not None:
            stack.append(current.__cause__)
        if current.__context__ is not None:
            stack.append(current.__context__)
        for arg in getattr(current, "args", ()):
            if isinstance(arg, BaseException):
                stack.append(arg)
    return None


def _wrapped_transient_error(
    member: Any, exc: BaseException
) -> tuple[BaseException, BaseException] | None:
    if found := _find_cause(exc, (TimeoutExpired, ServiceResponseError)):
        return found, exc
    imds_reachable = bool(
        getattr(member, "_endpoint_available", False)
        or getattr(getattr(member, "_credential", None), "_endpoint_available", False)
    )
    if imds_reachable:
        if found := _find_cause(exc, ServiceRequestError):
            return found, exc
        found_http = _find_cause(exc, HttpResponseError)
        if found_http is not None and getattr(found_http, "status_code", None) not in (
            400,
            404,
        ):
            return found_http, exc
    return None


def _cannot_authenticate(credential: Any) -> bool:
    from azure.identity import (
        ChainedTokenCredential,
        CredentialUnavailableError,
        DefaultAzureCredential,
    )

    context_vars: list[Any] = []
    try:
        from azure.identity._internal import within_credential_chain

        context_vars.append(within_credential_chain)
    except ImportError:
        pass
    if isinstance(DefaultAzureCredential, type) and isinstance(
        credential, DefaultAzureCredential
    ):
        try:
            from azure.identity._internal import within_dac

            context_vars.append(within_dac)
        except ImportError:
            pass

    members = (
        credential.credentials
        if isinstance(credential, ChainedTokenCredential)
        else (credential,)
    )
    tokens = [(var, var.set(True)) for var in context_vars]
    deferred: tuple[str, BaseException, BaseException] | None = None
    try:
        for member in members:
            try:
                if hasattr(member, "get_token"):
                    member.get_token(_SCOPE)
                else:
                    member.get_token_info(_SCOPE)
                return False
            except CredentialUnavailableError as exc:
                if deferred is None and (
                    transient := _wrapped_transient_error(member, exc)
                ):
                    deferred = (type(member).__name__, transient[0], transient[1])
            except Exception as exc:
                logger.warning(
                    "Azure authentication failed in %s: %s",
                    type(member).__name__,
                    exc,
                )
                raise
    finally:
        for var, token in reversed(tokens):
            var.reset(token)
    if deferred is not None:
        member_name, err, cause = deferred
        if isinstance(err, TimeoutExpired):
            logger.warning(
                "Azure credential probe timed out in %s: %s", member_name, err
            )
        else:
            logger.warning("Azure authentication failed in %s: %s", member_name, err)
        raise err from cause
    return True


def _probe_default_credential(dac_kwargs: dict[str, Any]) -> bool:
    from azure.identity import DefaultAzureCredential

    with ExitStack() as stack:
        credential: Any = DefaultAzureCredential(**dac_kwargs)
        if hasattr(credential, "__enter__") and hasattr(credential, "__exit__"):
            credential = stack.enter_context(credential)
        elif hasattr(credential, "close"):
            stack.callback(credential.close)
        return _cannot_authenticate(credential)


def _credentials_unavailable(dac_kwargs: dict[str, Any]) -> bool:
    key = (
        _identity_environment(include_account_name=False),
        frozenset((name, repr(value)) for name, value in dac_kwargs.items()),
    )
    while True:
        had_expired_negative = False
        with _CREDENTIAL_LOCK:
            if cached := _CREDENTIAL_CHECKS.get(key):
                checked, unavailable = cached
                if not unavailable or time.monotonic() - checked < _AUTH_RETRY_TTL:
                    return unavailable
                had_expired_negative = True
            in_flight = _IN_FLIGHT_PROBES.get(key)
            if in_flight is None:
                done = threading.Event()
                result: list[tuple[bool, Any]] = []
                _IN_FLIGHT_PROBES[key] = (done, result)
                owner = True
            else:
                done, result = in_flight
                owner = False

        if not owner:
            done.wait()
            if result:
                ok, value = result[0]
                if ok:
                    return value
                raise value
            continue

        try:
            unavailable = _probe_default_credential(dac_kwargs)
        except TimeoutExpired as exc:
            if had_expired_negative:
                logger.debug(
                    "Azure credential refresh timed out; keeping anonymous mode: %s",
                    exc,
                )
                with _CREDENTIAL_LOCK:
                    _CREDENTIAL_CHECKS[key] = time.monotonic(), True
                    result.append((True, True))
                    _IN_FLIGHT_PROBES.pop(key, None)
                    done.set()
                return True
            with _CREDENTIAL_LOCK:
                result.append((False, exc))
                _IN_FLIGHT_PROBES.pop(key, None)
                done.set()
            raise
        except Exception as exc:
            with _CREDENTIAL_LOCK:
                result.append((False, exc))
                _IN_FLIGHT_PROBES.pop(key, None)
                done.set()
            raise
        except BaseException:
            with _CREDENTIAL_LOCK:
                _IN_FLIGHT_PROBES.pop(key, None)
                done.set()
            raise
        else:
            with _CREDENTIAL_LOCK:
                if key not in _CREDENTIAL_CHECKS and len(_CREDENTIAL_CHECKS) >= 16:
                    _CREDENTIAL_CHECKS.pop(next(iter(_CREDENTIAL_CHECKS), ()), None)
                _CREDENTIAL_CHECKS[key] = time.monotonic(), unavailable
                result.append((True, unavailable))
                _IN_FLIGHT_PROBES.pop(key, None)
                done.set()
            return unavailable


class _AzureWriteBuffer(SpooledTemporaryFile):
    """Spooled buffer for a metadata-carrying ``File.open`` write to Azure.

    ``upload_blob`` needs the payload up front, so a ``open("wb", content_type=…)``
    write is buffered and uploaded on close. It spills to disk beyond
    ``_SPOOL_MAX_SIZE`` so large writes don't sit in memory; the resulting version
    is exposed on ``version_id``.
    """

    version_id: str | None = None


class AzureClient(RangeListedClient):
    FS_CLASS = _AzureFileSystem
    PREFIX = "az://"
    protocol = "az"
    LIST_PAGE_SIZE = 5000
    # Page and append blobs can be changed without a new version id, so the same
    # version id can name different bytes.
    PINNED_VERSION_IS_IMMUTABLE = False
    CREDENTIAL_KEYS = frozenset(
        {
            "account_key",
            "sas_token",
            "connection_string",
            "credential",
            "client_id",
            "client_secret",
            "tenant_id",
        }
    )

    _fs_init_future: Future[AzureBlobFileSystem] | None = None

    @classmethod
    def has_explicit_credentials(cls, client_config: dict | None) -> bool:
        config = apply_config(cls.FS_CLASS, dict(client_config or {}))
        if config.get("anon") is False:
            return True
        if (
            config.get("anon") is None
            and "AZURE_STORAGE_ANON" in os.environ
            and not _azure_env_anon()
        ):
            return True
        return _has_explicit_credentials(config)

    @cached_property
    def _fs_init_lock(self) -> threading.Lock:
        return threading.Lock()

    async def _get_fs(self) -> AzureBlobFileSystem:
        while True:
            if (existing := self._fs) is not None:
                return cast("AzureBlobFileSystem", existing)
            with self._fs_init_lock:
                if (existing := self._fs) is not None:
                    return cast("AzureBlobFileSystem", existing)
                fut = self._fs_init_future
                if fut is None:
                    fut = Future()
                    self._fs_init_future = fut
                    owner = True
                else:
                    owner = False
            if not owner:
                try:
                    return await asyncio.wrap_future(fut)
                except asyncio.CancelledError:
                    if not fut.cancelled():
                        raise
                    continue
            try:
                # Identity discovery may block on a CLI or metadata server.
                fs = await asyncio.to_thread(self.create_fs, **self.fs_kwargs)
            except BaseException as exc:
                with self._fs_init_lock:
                    self._fs_init_future = None
                if isinstance(exc, Exception):
                    fut.set_exception(exc)
                else:
                    fut.cancel()
                raise
            with self._fs_init_lock:
                self._fs = fs
                self._fs_init_future = None
            fut.set_result(fs)
            return fs

    @classmethod
    def create_fs(cls, **kwargs) -> AzureBlobFileSystem:
        kwargs.setdefault("version_aware", True)
        kwargs = apply_config(cls.FS_CLASS, kwargs)
        if (
            kwargs.get("anon") is None
            and "AZURE_STORAGE_ANON" not in os.environ
            and (
                kwargs.get("account_name")
                or os.environ.get("AZURE_STORAGE_ACCOUNT_NAME")
                or kwargs.get("connection_string")
                or os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
            )
        ):
            if _has_explicit_credentials(kwargs) or kwargs.get("transport") is not None:
                kwargs = kwargs | {"anon": False}
            elif _credentials_unavailable(_dac_kwargs(kwargs)):
                account = kwargs.get("account_name") or os.environ.get(
                    "AZURE_STORAGE_ACCOUNT_NAME"
                )
                logger.warning(
                    "No Azure credentials found for account %s; using anonymous access "
                    "(pass anon=False to require authentication)",
                    account,
                )
                kwargs = kwargs | {"anon": True}
            else:
                kwargs = kwargs | {"anon": False}
        return cast("AzureBlobFileSystem", super().create_fs(**kwargs))

    @classmethod
    def bucket_status(cls, name: str, **kwargs) -> BucketStatus:
        # Step 1: Anonymous probe — uses BlobServiceClient directly (not adlfs)
        # to avoid picking up credentials from environment variables like
        # AZURE_STORAGE_CONNECTION_STRING.
        config = apply_config(cls.FS_CLASS, kwargs)
        account_url = _resolve_account_url(config)
        skip_anon = config.get("anon") is not True and _has_explicit_credentials(config)
        if account_url and not skip_anon:
            try:
                anon_client = BlobServiceClient(account_url=account_url)
                try:
                    anon_client.get_container_client(name).get_container_properties()
                finally:
                    anon_client.close()
                return BucketStatus(exists=True, access="anonymous")
            except ClientAuthenticationError:
                pass
            except ResourceNotFoundError:
                return BucketStatus(
                    exists=False,
                    access="denied",
                    error=f"Azure container '{name}' not found",
                )
            except HttpResponseError as e:
                if e.status_code not in (401, 403) and not (
                    e.status_code == 409
                    and getattr(e, "error_code", None) == "PublicAccessNotPermitted"
                ):
                    raise

        # Step 2: Require authentication, including in anonymous default configurations.
        try:
            auth_fs = cls.create_fs(**kwargs | {"anon": False})
            sync(get_loop(), auth_fs._info, name)
            return BucketStatus(exists=True, access="authenticated")
        except (PermissionError, ClientAuthenticationError):
            return BucketStatus(
                exists=True,
                access="denied",
                error=f"Access denied to Azure container '{name}'"
                " — check credentials/configuration",
            )
        except FileNotFoundError:
            return BucketStatus(
                exists=False,
                access="denied",
                error=f"Azure container '{name}' not found",
            )
        except ValueError as e:
            return BucketStatus(exists=False, access="denied", error=str(e))

    def info_to_file(self, v: dict[str, Any], path: str) -> File:
        version_id = v.get("version_id") if self._is_version_aware() else None
        return File(
            source=self.uri,
            path=path,
            etag=v.get("etag", "").strip('"'),
            version=version_id or "",
            is_latest=version_id is None or bool(v.get("is_current_version")),
            last_modified=v["last_modified"],
            size=v.get("size", ""),
        )

    def _write_object(
        self,
        full_path: str,
        data: "bytes | bytearray | memoryview | Any",
        cfg: "WriteConfig",
        *,
        overwrite: bool = True,
    ) -> str | None:
        if isinstance(data, (bytes, bytearray, memoryview)):
            return self._upload_payload(full_path, data, cfg, overwrite=overwrite)
        # upload_blob runs on the fsspec event loop; reading a loop-backed source
        # stream there would re-enter sync(). Buffer it to a plain file (main
        # thread, spilling to disk) first so the loop reads a non-fsspec object.
        with SpooledTemporaryFile(max_size=_SPOOL_MAX_SIZE) as spool:
            shutil.copyfileobj(data, spool, length=_COPY_BUFFER_SIZE)
            spool.seek(0)
            return self._upload_payload(full_path, spool, cfg, overwrite=overwrite)

    def _upload_payload(
        self, full_path: str, payload: Any, cfg: "WriteConfig", *, overwrite: bool
    ) -> str | None:
        # adlfs does not forward content settings on write, so write via the
        # azure-storage-blob SDK, which sets content settings and metadata inline
        # in a single atomic upload (payload is bytes or a plain file object).
        # TODO: once adlfs forwards content settings on write in a released
        # version (https://github.com/fsspec/adlfs/pull/554), this can go through
        # fs.open()/pipe_file() with a _write_kwargs mapping like the other
        # backends, dropping this SDK path.
        cfg.reject_write_options("Azure")
        container, blob, _ = self.fs.split_path(full_path)
        content_settings = None
        if cfg.has_content_settings():
            from azure.storage.blob import ContentSettings

            content_settings = ContentSettings(
                content_type=cfg.content_type,
                content_disposition=cfg.content_disposition,
                cache_control=cfg.cache_control,
                content_encoding=cfg.content_encoding,
            )
        # Match adlfs: custom metadata replaces the default directory marker.
        metadata = dict(cfg.metadata) if cfg.metadata else {"is_directory": "false"}
        version_id = sync(
            get_loop(),
            self._upload_blob,
            container,
            blob,
            payload,
            content_settings,
            metadata,
            overwrite,
        )
        self.fs.invalidate_cache(full_path)
        return version_id

    async def _upload_blob(
        self, container, blob, data, content_settings, metadata, overwrite
    ) -> str | None:
        async with self.fs.service_client.get_blob_client(container, blob) as bc:
            try:
                resp = await bc.upload_blob(
                    data,
                    overwrite=overwrite,
                    content_settings=content_settings,
                    metadata=metadata,
                    max_concurrency=self.fs.max_concurrency,
                )
            except ResourceExistsError as e:  # exclusive ("x") write to existing blob
                raise FileExistsError(blob) from e
        return resp.get("version_id")

    @contextmanager
    def open_for_write(
        self, full_path: str, fs_mode: str, cfg: "WriteConfig", binary_kwargs: dict
    ) -> Iterator[Any]:
        if cfg.is_empty():
            # No write metadata: use adlfs's native streaming, which bounds
            # memory and handles append/exclusive/update modes correctly.
            with self.fs.open(full_path, fs_mode, **binary_kwargs) as handle:
                yield handle
            return
        # Content settings/metadata: adlfs can't set them on the streaming handle,
        # so buffer (spilling to disk) and write the whole object via upload_blob.
        # Only whole-object writes are supported this way.
        if "a" in fs_mode or "+" in fs_mode:
            raise NotImplementedError(
                "write metadata is not supported for Azure append/update writes"
            )
        with _AzureWriteBuffer(max_size=_SPOOL_MAX_SIZE) as buf:
            yield buf
            buf.seek(0)
            buf.version_id = self._upload_payload(
                full_path, buf, cfg, overwrite="x" not in fs_mode
            )

    def url(
        self,
        path: str,
        expires: int = 3600,
        version_id: str | None = None,
        **kwargs,
    ) -> str:
        """
        Generate a signed URL for the given path.
        """
        content_disposition = kwargs.pop("content_disposition", None)
        full_path = self.get_uri(path)
        if version_id:
            # adlfs.split_path() reads version_id from the urlpath.
            full_path = f"{full_path}?versionid={version_id}"

        result = self.fs.sign(
            full_path,
            expiration=expires,
            content_disposition=content_disposition,
            **kwargs,
        )

        if version_id:
            # The Azure SDK does not embed versionid in the SAS token, so we
            # append it explicitly to route the request to the correct version.
            result += f"&versionid={version_id}"
        return result

    async def get_file(
        self,
        lpath: str,
        rpath: str,
        callback,
        version_id: str | None = None,
        expected_size: int | None = None,
    ) -> None:
        if version_id:
            # adlfs._get_file() only reads version_id from split_path(rpath);
            # it does not accept version_id as a kwarg.  Embed it in the path
            # so split_path can recover it on the adlfs side.
            lpath = f"{lpath}?versionid={version_id}"
        fs = await self._get_fs()
        await fs._get_file(lpath, rpath, callback=callback)

    _hns = False

    @staticmethod
    def key_order(key: str) -> Any:
        return utf16_units(key)

    def _lists_in_key_order(self) -> bool:
        # a hierarchical namespace lists "/" before every other character
        return not self._hns

    async def _list_page(
        self,
        prefix: str,
        start_after: str,
        token: Any,
        hi: str | None = None,
        page_size: int | None = None,
        delimiter: str = "",
    ) -> Page:
        assert not delimiter, "Azure lists with no delimiter"
        fs = await self._get_fs()
        kwargs = {"start_from": start_after} if start_after and token is None else {}
        include = ["metadata", "versions"] if self._is_version_aware() else ["metadata"]
        async with fs.service_client.get_container_client(
            container=self.name
        ) as container:
            # raw page XML: the SDK's deserializer is most of the listing's CPU
            pages = container.list_blob_names(
                include=include,
                name_starts_with=prefix,
                results_per_page=page_size or self.LIST_PAGE_SIZE,
                **kwargs,
            ).by_page(continuation_token=token)
            await anext(pages)
            blobs = pages._response.find("Blobs").findall("Blob")
            next_token = pages.continuation_token or None
            pages._response = None  # the pager is in a cycle: free the page now
        # only a hierarchical namespace reports a resource type
        if blobs and blobs[0].find("Properties/ResourceType") is not None:
            self._hns = True
        names = [self._blob_name(b) for b in blobs]
        keep = Keep(self, start_after, hi)
        return Page(
            [
                self._file_row(b, n)
                for b, n in zip(blobs, names, strict=True)
                if keep(n) and not self._is_directory(b)
            ],
            names[0] if names else None,
            names[-1] if names else None,
            next_token,
            keep.past_lo,
            keep.past_hi,
            keep.in_order,
        )

    @staticmethod
    def _is_directory(blob: Element) -> bool:
        """A folder listed as a blob: on a hierarchical namespace, or as the empty
        marker Hadoop tools leave in a flat container."""
        return (
            blob.findtext("Properties/ResourceType") == "directory"
            or blob.findtext("Metadata/hdi_isfolder") == "true"
        )

    @staticmethod
    def _blob_name(blob: Element) -> str:
        name = blob.find("Name")
        assert name is not None
        text = name.text or ""
        return unquote(text) if name.get("Encoded") == "true" else text

    def _file_row(self, blob: Element, name: str) -> tuple:
        props = blob.find("Properties")
        assert props is not None
        version = blob.findtext("VersionId") if self._is_version_aware() else None
        return FileRow(
            self.uri,
            name,
            int(props.findtext("Content-Length", "0")),
            version or "",
            props.findtext("Etag", "").strip('"'),
            version is None or blob.findtext("IsCurrentVersion") == "true",
            parsedate_to_datetime(props.findtext("Last-Modified", "")),
        )
