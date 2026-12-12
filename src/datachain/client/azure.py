import asyncio
import inspect
import logging
import os
import shutil
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from email.utils import parsedate_to_datetime
from subprocess import TimeoutExpired
from tempfile import SpooledTemporaryFile
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import unquote, urlsplit, urlunsplit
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
from datachain.utils import TIME_ZERO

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
_AUTO_ANON_RETRY_AT: ContextVar[float | None] = ContextVar(
    "azure_auto_anon_retry_at", default=None
)


class _InitAbortedError(Exception):
    pass


def _reset_credential_state_after_fork() -> None:
    global _CREDENTIAL_LOCK  # noqa: PLW0603
    _CREDENTIAL_LOCK = threading.Lock()
    _CREDENTIAL_CHECKS.clear()
    _IN_FLIGHT_PROBES.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_credential_state_after_fork)

_ADLFS_INIT_PARAMS = frozenset(
    inspect.signature(AzureBlobFileSystem.__init__).parameters
)
_ADLFS_SUPPORTS_ACCOUNT_HOST = "account_host" in _ADLFS_INIT_PARAMS
_ADLFS_INIT_KEYS = (_ADLFS_INIT_PARAMS - {"self", "kwargs"}) | frozenset(
    {
        "use_listings_cache",
        "listings_expiry_time",
        "max_paths",
        "skip_instance_cache",
    }
)
_STORAGE_CREDENTIAL_ENV_VARS = (
    "AZURE_STORAGE_ACCOUNT_KEY",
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
_CONTINUABLE_CREDENTIAL_NAMES = frozenset(
    {
        "AzureCliCredential",
        "AzureDeveloperCliCredential",
        "AzurePowerShellCredential",
        "VisualStudioCodeCredential",
        "SharedTokenCacheCredential",
        "InteractiveBrowserCredential",
    }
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


def _parse_bool_option(value: Any) -> bool | None:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes", "y", "t", "on"):
            return True
        if lowered in ("false", "0", "no", "n", "f", "off", ""):
            return False
    return bool(value)


def _resolve_explicit_anon(config: dict[str, Any]) -> bool | None:
    if config.get("anon") is not None:
        return _parse_bool_option(config["anon"])
    if "AZURE_STORAGE_ANON" in os.environ:
        return _parse_bool_option(os.environ["AZURE_STORAGE_ANON"])
    return None


def _dac_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in kwargs.items() if k not in _ADLFS_INIT_KEYS}


def _strip_url_query(url: str) -> str:
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", "")).rstrip("/")


def _url_has_sas_query(url: Any) -> bool:
    if not isinstance(url, str):
        return False
    query = urlsplit(url).query
    if not query:
        return False
    return any(
        param.split("=", 1)[0].lower() == "sig" for param in query.split("&") if param
    )


def _fallback_parse_connection_string(
    connection_string: str,
) -> tuple[str | None, bool]:
    parts = [p for p in connection_string.rstrip(";").split(";") if p]
    if not parts or any("=" not in p for p in parts):
        return None, False
    settings = {
        k.strip().upper(): v.strip() for k, v in (p.split("=", 1) for p in parts)
    }
    if settings.get("USEDEVELOPMENTSTORAGE", "").lower() == "true":
        return "http://127.0.0.1:10000/devstoreaccount1", True
    has_creds = bool(
        (settings.get("ACCOUNTNAME") and settings.get("ACCOUNTKEY"))
        or settings.get("SHAREDACCESSSIGNATURE")
    )
    if blob_endpoint := settings.get("BLOBENDPOINT"):
        return (
            _strip_url_query(blob_endpoint) or None,
            has_creds or _url_has_sas_query(blob_endpoint),
        )
    if account_name := settings.get("ACCOUNTNAME"):
        if suffix := settings.get("ENDPOINTSUFFIX"):
            protocol = settings.get("DEFAULTENDPOINTSPROTOCOL") or "https"
            return f"{protocol}://{account_name}.blob.{suffix}", has_creds
        return f"https://{account_name}.blob.core.windows.net", has_creds
    return None, False


def _parse_connection_string(connection_string: str) -> tuple[str | None, bool]:
    try:
        from azure.storage.blob._shared.base_client import parse_connection_str

        primary, _, credential = parse_connection_str(connection_string, None, "blob")
    except ImportError:
        return _fallback_parse_connection_string(connection_string)
    except ValueError:
        return None, False
    has_creds = credential is not None or _url_has_sas_query(primary)
    return _strip_url_query(primary) or None, has_creds


def _connection_string_has_credentials(connection_string: str | None) -> bool:
    if not connection_string:
        return False
    return _parse_connection_string(connection_string)[1]


def _has_explicit_credentials(kwargs: dict[str, Any]) -> bool:
    if connection_string := (
        kwargs.get("connection_string")
        or os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
    ):
        return _connection_string_has_credentials(connection_string)
    if (
        kwargs.get("credential") is not None
        or any(
            kwargs.get(key)
            for key in AzureClient.CREDENTIAL_KEYS - {"credential", "connection_string"}
        )
        or any(os.environ.get(var) for var in _STORAGE_CREDENTIAL_ENV_VARS)
        or os.environ.get("AZURE_TOKEN_CREDENTIALS", "").strip()
    ):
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


def _check_account_host_support(config: dict[str, Any]) -> None:
    if config.get("account_host") and not _ADLFS_SUPPORTS_ACCOUNT_HOST:
        raise ValueError(
            "account_host is not supported by the installed version of adlfs"
        )


def _resolve_account_url(config: dict[str, Any]) -> str | None:
    if connection_string := (
        config.get("connection_string")
        or os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
    ):
        return _parse_connection_string(connection_string)[0]
    account_name = config.get("account_name") or os.environ.get(
        "AZURE_STORAGE_ACCOUNT_NAME"
    )
    if not account_name:
        return None
    _check_account_host_support(config)
    if account_host := config.get("account_host"):
        return _strip_url_query(f"https://{account_host}") or None
    return f"https://{account_name}.blob.core.windows.net"


def _fs_uses_authentication(fs: Any, config: dict[str, Any]) -> bool:
    conn_str = (
        getattr(fs, "connection_string", None)
        or config.get("connection_string")
        or os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
    )
    service_client = getattr(fs, "service_client", None)
    if isinstance(conn_str, str) and conn_str:
        return (
            _connection_string_has_credentials(conn_str)
            or getattr(service_client, "credential", None) is not None
            or _url_has_sas_query(getattr(service_client, "url", None))
        )
    if (
        getattr(fs, "credential", None) is not None
        or getattr(fs, "account_key", None)
        or getattr(fs, "sas_token", None)
    ):
        return True
    return getattr(
        service_client, "credential", None
    ) is not None or _url_has_sas_query(getattr(service_client, "url", None))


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
    predicate: Callable[[BaseException], bool],
) -> BaseException | None:
    seen: set[int] = {id(exc)}
    stack: list[BaseException] = []
    if exc.__cause__ is not None:
        stack.append(exc.__cause__)
    if exc.__context__ is not None:
        stack.append(exc.__context__)
    for arg in getattr(exc, "args", ()):
        if isinstance(arg, BaseException):
            stack.append(arg)
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if predicate(current):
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
    if found := _find_cause(exc, lambda e: isinstance(e, TimeoutExpired)):
        return found, exc
    imds_reachable = bool(
        getattr(member, "_endpoint_available", False)
        or getattr(getattr(member, "_credential", None), "_endpoint_available", False)
    )
    if imds_reachable:
        if found := _find_cause(
            exc, lambda e: isinstance(e, (ServiceResponseError, ServiceRequestError))
        ):
            return found, exc
        if found := _find_cause(
            exc,
            lambda e: (
                isinstance(e, HttpResponseError)
                and not isinstance(e, ClientAuthenticationError)
                and getattr(e, "status_code", None) not in (None, 400, 404)
            ),
        ):
            return found, exc
        msg = str(exc)
        if (
            "Token request error:" in msg
            and "Identity not found" not in msg
            and "No identity has been assigned" not in msg
        ):
            return ClientAuthenticationError(msg), exc
    return None


def _raise_deferred_probe_error(
    chosen: tuple[str, BaseException, BaseException | None],
) -> None:
    member_name, err, cause = chosen
    if isinstance(err, TimeoutExpired):
        logger.warning("Azure credential probe timed out in %s: %s", member_name, err)
    else:
        logger.warning("Azure authentication failed in %s: %s", member_name, err)
    if cause is not None:
        raise err from cause
    raise err


def _cannot_authenticate(credential: Any) -> bool:
    from azure.identity import (
        ChainedTokenCredential,
        CredentialUnavailableError,
        DefaultAzureCredential,
    )

    chain_var: Any = None
    try:
        from azure.identity._internal import within_credential_chain

        chain_var = within_credential_chain
    except ImportError:
        pass

    is_dac = isinstance(DefaultAzureCredential, type) and isinstance(
        credential, DefaultAzureCredential
    )
    members = (
        credential.credentials
        if isinstance(credential, ChainedTokenCredential)
        else (credential,)
    )
    chain_token = chain_var.set(True) if chain_var is not None else None
    deferred_timeout: tuple[str, BaseException, BaseException | None] | None = None
    deferred_error: tuple[str, BaseException, BaseException | None] | None = None
    try:
        for member in members:
            member_name = type(member).__name__
            try:
                if hasattr(member, "get_token"):
                    member.get_token(_SCOPE)
                else:
                    member.get_token_info(_SCOPE)
                return False
            except CredentialUnavailableError as exc:
                if transient := _wrapped_transient_error(member, exc):
                    err, cause = transient
                    if isinstance(err, TimeoutExpired):
                        deferred_timeout = deferred_timeout or (member_name, err, cause)
                    else:
                        deferred_error = deferred_error or (member_name, err, cause)
            except Exception as exc:
                if is_dac and member_name in _CONTINUABLE_CREDENTIAL_NAMES:
                    if isinstance(exc, TimeoutExpired):
                        deferred_timeout = deferred_timeout or (member_name, exc, None)
                    else:
                        deferred_error = deferred_error or (member_name, exc, None)
                    continue
                logger.warning(
                    "Azure authentication failed in %s: %s", member_name, exc
                )
                raise
    finally:
        if chain_var is not None and chain_token is not None:
            chain_var.reset(chain_token)
    if chosen := (deferred_error or deferred_timeout):
        _raise_deferred_probe_error(chosen)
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


def _finish_probe(
    key: tuple,
    done: threading.Event,
    result: list[tuple[bool, Any]],
    *,
    entry: tuple[bool, Any] | None = None,
    cache_value: tuple[float, bool] | None = None,
) -> None:
    with _CREDENTIAL_LOCK:
        if cache_value is not None:
            if key not in _CREDENTIAL_CHECKS and len(_CREDENTIAL_CHECKS) >= 16:
                _CREDENTIAL_CHECKS.pop(next(iter(_CREDENTIAL_CHECKS), ()), None)
            _CREDENTIAL_CHECKS[key] = cache_value
        if entry is not None:
            result.append(entry)
        _IN_FLIGHT_PROBES.pop(key, None)
        done.set()


def _credentials_unavailable(
    dac_kwargs: dict[str, Any], *, account: str | None = None
) -> tuple[bool, float | None]:
    key = (
        _identity_environment(include_account_name=False),
        frozenset((name, repr(value)) for name, value in dac_kwargs.items()),
    )
    while True:
        had_expired_negative = False
        with _CREDENTIAL_LOCK:
            if cached := _CREDENTIAL_CHECKS.get(key):
                checked, unavailable = cached
                if not unavailable:
                    return False, None
                if time.monotonic() - checked < _AUTH_RETRY_TTL:
                    return True, checked + _AUTH_RETRY_TTL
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
                now = time.monotonic()
                outcome: tuple[bool, float | None] = (True, now + _AUTH_RETRY_TTL)
                _finish_probe(
                    key, done, result, entry=(True, outcome), cache_value=(now, True)
                )
                return outcome
            _finish_probe(key, done, result, entry=(False, exc))
            raise
        except Exception as exc:
            _finish_probe(key, done, result, entry=(False, exc))
            raise
        except BaseException:
            _finish_probe(key, done, result)
            raise
        else:
            now = time.monotonic()
            retry_at = now + _AUTH_RETRY_TTL if unavailable else None
            outcome = (unavailable, retry_at)
            _finish_probe(
                key,
                done,
                result,
                entry=(True, outcome),
                cache_value=(now, unavailable),
            )
            if unavailable:
                logger.warning(
                    "No Azure credentials found for account %s; using anonymous access "
                    "(pass anon=False to require authentication)",
                    account or "<unknown>",
                )
            return outcome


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

    def __init__(self, name: str, fs_kwargs: dict[str, Any], cache: Any) -> None:
        super().__init__(name, fs_kwargs, cache)
        self._fs_init_pid: int = os.getpid()
        self._fs_init_lock: threading.Lock = threading.Lock()
        self._fs_init_future: Future[AzureBlobFileSystem] | None = None
        self._fs_auto_anon_retry_at: float | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_fs_init_lock", None)
        state.pop("_fs_init_future", None)
        state.pop("_fs_init_pid", None)
        if state.get("_fs_auto_anon_retry_at") is not None:
            state["_fs"] = None
            state["_fs_auto_anon_retry_at"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._fs_init_pid = os.getpid()
        self._fs_init_lock = threading.Lock()
        self._fs_init_future = None
        self.__dict__.setdefault("_fs_auto_anon_retry_at", None)

    def _ensure_process_local_state(self) -> None:
        pid = os.getpid()
        if getattr(self, "_fs_init_pid", None) != pid:
            self._fs_init_pid = pid
            self._fs = None
            self._fs_auto_anon_retry_at = None
            self._fs_init_future = None
            self._fs_init_lock = threading.Lock()

    def _auto_anon_expired(self) -> bool:
        return (
            self._fs_auto_anon_retry_at is not None
            and time.monotonic() >= self._fs_auto_anon_retry_at
        )

    def _create_fs_for_client(self) -> tuple[AzureBlobFileSystem, float | None]:
        token = _AUTO_ANON_RETRY_AT.set(None)
        try:
            fs = self.create_fs(**self.fs_kwargs)
            return fs, _AUTO_ANON_RETRY_AT.get()
        finally:
            _AUTO_ANON_RETRY_AT.reset(token)

    def _is_version_aware(self) -> bool:
        self._ensure_process_local_state()
        fs = self._fs if self._fs is not None else self.fs
        return getattr(fs, "version_aware", False)

    def rel_path(self, path: str) -> str:
        self._ensure_process_local_state()
        fs = self._fs if self._fs is not None else self.fs
        return fs.split_path(path)[1]

    @property
    def fs(self) -> AzureBlobFileSystem:
        self._ensure_process_local_state()
        if self._fs is None:
            self._fs, self._fs_auto_anon_retry_at = self._create_fs_for_client()
        elif self._auto_anon_expired():
            try:
                self._fs, self._fs_auto_anon_retry_at = self._create_fs_for_client()
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Azure credential re-evaluation failed; keeping anonymous mode: %s",
                    exc,
                )
                self._fs_auto_anon_retry_at = time.monotonic() + _AUTH_RETRY_TTL
        return cast("AzureBlobFileSystem", self._fs)

    @classmethod
    def has_explicit_credentials(cls, client_config: dict | None) -> bool:
        config = apply_config(cls.FS_CLASS, dict(client_config or {}))
        if _resolve_explicit_anon(config) is False:
            return True
        return _has_explicit_credentials(config) or config.get("transport") is not None

    async def _get_fs(self) -> AzureBlobFileSystem:
        self._ensure_process_local_state()
        while True:
            if (existing := self._fs) is not None and not self._auto_anon_expired():
                return cast("AzureBlobFileSystem", existing)
            with self._fs_init_lock:
                if (existing := self._fs) is not None and not self._auto_anon_expired():
                    return cast("AzureBlobFileSystem", existing)
                fut = self._fs_init_future
                if fut is None:
                    fut = Future()
                    fut.set_running_or_notify_cancel()
                    self._fs_init_future = fut
                    owner = True
                    fallback_fs = self._fs
                else:
                    owner = False
                    fallback_fs = None
            if not owner:
                wrapped = asyncio.wrap_future(fut)
                wrapped.add_done_callback(
                    lambda f: f.exception() if not f.cancelled() else None
                )
                try:
                    return await asyncio.shield(wrapped)
                except _InitAbortedError:
                    await asyncio.sleep(0)
                    continue
            try:
                # Identity discovery may block on a CLI or metadata server.
                fs, retry_at = await asyncio.to_thread(self._create_fs_for_client)
            except Exception as exc:
                if fallback_fs is not None:
                    logger.warning(
                        "Azure credential re-evaluation failed; "
                        "keeping anonymous mode: %s",
                        exc,
                    )
                    fs = cast("AzureBlobFileSystem", fallback_fs)
                    retry_at = time.monotonic() + _AUTH_RETRY_TTL
                else:
                    with self._fs_init_lock:
                        if self._fs_init_future is fut:
                            self._fs_init_future = None
                    fut.set_exception(exc)
                    raise
            except BaseException:
                with self._fs_init_lock:
                    if self._fs_init_future is fut:
                        self._fs_init_future = None
                fut.set_exception(_InitAbortedError())
                raise
            with self._fs_init_lock:
                self._fs = fs
                self._fs_auto_anon_retry_at = retry_at
                if self._fs_init_future is fut:
                    self._fs_init_future = None
            fut.set_result(fs)
            return fs

    @classmethod
    def create_fs(cls, **kwargs) -> AzureBlobFileSystem:
        kwargs.setdefault("version_aware", True)
        kwargs = apply_config(cls.FS_CLASS, kwargs)
        has_conn_str = bool(
            kwargs.get("connection_string")
            or os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
        )
        if not has_conn_str:
            _check_account_host_support(kwargs)
        explicit_anon = _resolve_explicit_anon(kwargs)
        if explicit_anon is not None:
            kwargs = kwargs | {"anon": explicit_anon}
        elif has_conn_str:
            kwargs = kwargs | {"anon": False}
        elif kwargs.get("account_name") or os.environ.get("AZURE_STORAGE_ACCOUNT_NAME"):
            if _has_explicit_credentials(kwargs) or kwargs.get("transport") is not None:
                kwargs = kwargs | {"anon": False}
            else:
                account = kwargs.get("account_name") or os.environ.get(
                    "AZURE_STORAGE_ACCOUNT_NAME"
                )
                unavailable, retry_at = _credentials_unavailable(
                    _dac_kwargs(kwargs), account=account
                )
                if unavailable:
                    _AUTO_ANON_RETRY_AT.set(retry_at)
                    kwargs = kwargs | {"anon": True}
                else:
                    kwargs = kwargs | {"anon": False}
        return cast("AzureBlobFileSystem", super().create_fs(**kwargs))

    @staticmethod
    def _probe_anonymous_container(
        name: str, config: dict[str, Any]
    ) -> BucketStatus | None:
        try:
            account_url = _resolve_account_url(config)
        except ValueError as e:
            return BucketStatus(exists=False, access="denied", error=str(e))
        if not account_url:
            return None
        try:
            anon_client = BlobServiceClient(account_url=account_url)
            try:
                anon_client.get_container_client(name).get_container_properties()
            finally:
                anon_client.close()
            return BucketStatus(exists=True, access="anonymous")
        except (ClientAuthenticationError, ResourceNotFoundError):
            return None
        except HttpResponseError as e:
            if e.status_code not in (401, 403, 404) and not (
                e.status_code == 409
                and getattr(e, "error_code", None) == "PublicAccessNotPermitted"
            ):
                raise
            return None

    @classmethod
    def bucket_status(cls, name: str, **kwargs) -> BucketStatus:
        # Step 1: Anonymous probe — uses BlobServiceClient directly (not adlfs)
        # to avoid picking up credentials from environment variables like
        # AZURE_STORAGE_CONNECTION_STRING.
        config = apply_config(cls.FS_CLASS, kwargs)
        explicit_anon = _resolve_explicit_anon(config)
        skip_anon = explicit_anon is False or (
            explicit_anon is not True
            and (
                _has_explicit_credentials(config) or config.get("transport") is not None
            )
        )
        if not skip_anon and (
            anon_status := cls._probe_anonymous_container(name, config)
        ):
            return anon_status

        # Step 2: Require authentication, including in anonymous default configurations.
        denied = BucketStatus(
            exists=True,
            access="denied",
            error=f"Access denied to Azure container '{name}'"
            " — check credentials/configuration",
        )
        not_found = BucketStatus(
            exists=False,
            access="denied",
            error=f"Azure container '{name}' not found",
        )
        try:
            auth_fs = cls.create_fs(**kwargs | {"anon": False})
            sync(get_loop(), auth_fs._info, name)
            return BucketStatus(
                exists=True,
                access=(
                    "authenticated"
                    if _fs_uses_authentication(auth_fs, config)
                    else "anonymous"
                ),
            )
        except (PermissionError, ClientAuthenticationError):
            return denied
        except FileNotFoundError:
            return not_found
        except HttpResponseError as e:
            if e.status_code in (401, 403, 404):
                return not_found if e.status_code == 404 else denied
            raise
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
        versions = getattr(fs, "version_aware", False)
        continuation, key = token if versions and token is not None else (token, None)
        kwargs = {"start_from": start_after} if start_after and token is None else {}
        include = ["metadata", "versions"] if versions else ["metadata"]
        async with fs.service_client.get_container_client(
            container=self.name
        ) as container:
            # raw page XML: the SDK's deserializer is most of the listing's CPU
            pages = container.list_blob_names(
                include=include,
                name_starts_with=prefix,
                results_per_page=page_size or self.LIST_PAGE_SIZE,
                **kwargs,
            ).by_page(continuation_token=continuation)
            await anext(pages)
            blobs = pages._response.find("Blobs").findall("Blob")
            next_token = pages.continuation_token or None
            pages._response = None  # the pager is in a cycle: free the page now
        # only a hierarchical namespace reports a resource type
        if blobs and blobs[0].find("Properties/ResourceType") is not None:
            self._hns = True
        names = [self._blob_name(b) for b in blobs]
        keep = Keep(self, start_after, hi)
        rows = [
            self._file_row(b, n)
            for b, n in zip(blobs, names, strict=True)
            if keep(n) and not self._is_directory(b)
        ]
        if versions:
            if next_token is None:
                last = None
            elif names:
                last = names[-1]
            else:  # an empty page leaves the key open
                last = key[0] if key else None
            rows, key = self._with_deleted(rows, key, last)
            next_token = None if next_token is None else (next_token, key)
        return Page(
            rows,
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

    def _with_deleted(
        self, rows: list[Any], key: tuple | None, last: str | None
    ) -> tuple[list[Any], tuple | None]:
        """``rows`` plus a row for a deleted object after each key that has no
        current version, and the key the next page may go on with, ``(path, any
        current, newest version)``: the page's ``last`` name, if a page follows.
        Azure keeps no delete time: it is epoch 0."""
        out = []
        for row in rows:
            if key is not None and key[0] != row.path:
                out += self._deleted_row_of(key)
                key = None
            path, current, newest = key or (row.path, False, row.version)
            key = (path, current or row.is_latest, max(newest, row.version))
            out.append(row)
        if key is not None and key[0] != last:
            out += self._deleted_row_of(key)
            key = None
        return out, key

    def _deleted_row_of(self, key: tuple) -> list[Any]:
        path, current, newest = key
        return (
            [] if current else [self._deleted_row(path, f"deleted:{newest}", TIME_ZERO)]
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
