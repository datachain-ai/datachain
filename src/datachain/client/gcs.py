import base64
import binascii
import contextlib
import json
import os
import re
import threading
import weakref
from datetime import datetime
from time import monotonic
from typing import TYPE_CHECKING, Any, BinaryIO, cast
from urllib.parse import quote

import gcsfs.core
from fsspec.asyn import get_loop, sync
from fsspec.config import apply_config
from fsspec.spec import _Cached
from fsspec.utils import tokenize
from gcsfs import GCSFileSystem
from gcsfs.retry import HttpError, retry_request, validate_response
from google.auth.credentials import AnonymousCredentials
from google.auth.exceptions import (
    DefaultCredentialsError,
    GoogleAuthError,
    TransportError,
)

from datachain.lib.file import File, FileRow
from datachain.utils import TIME_ZERO

from .fsspec import BucketStatus, RangeListedClient, _parse_bool_option
from .ranges import Keep, Page

try:
    from gcsfs.concurrency import split_range
except ImportError:  # gcsfs < 2026.7.0
    split_range = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from datachain.client.writeconfig import WriteConfig

# Patch gcsfs for consistency with s3fs
GCSFileSystem.set_session = GCSFileSystem._set_session
MATCH_GLOB_MAX_BYTES = 1024  # GCS rejects a longer matchGlob

_ADC_FAILURES: dict[str, float] = {}
_ADC_STATE_LOCK = threading.Lock()
_ADC_KEY_LOCKS: weakref.WeakValueDictionary[str, threading.Lock] = (
    weakref.WeakValueDictionary()
)
_GCS_TOKEN_MODES = frozenset({"anon", "google_default", "cache", "cloud", "browser"})


def _reset_adc_state_after_fork() -> None:
    global _ADC_STATE_LOCK, _ADC_KEY_LOCKS, _ADC_FAILURES  # noqa: PLW0603
    _ADC_STATE_LOCK = threading.Lock()
    _ADC_KEY_LOCKS = weakref.WeakValueDictionary()
    _ADC_FAILURES = {}


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_adc_state_after_fork)


class _GCSCached(_Cached):
    """Recompute credential cache partition from current process env on every call."""

    def __call__(self, *args, **kwargs):
        kwargs = dict(kwargs)
        kwargs.pop("credential_token", None)
        token_arg = kwargs.get("token")
        if token_arg is None or (
            isinstance(token_arg, str) and token_arg != "anon"  # noqa: S105
        ):
            kwargs["credential_token"] = _credential_key(kwargs)
        return super().__call__(*args, **kwargs)


class _ADCValueError(ValueError):
    def __init__(self, original: ValueError) -> None:
        super().__init__(str(original))
        self.original = original


# Partition fsspec's instance cache when credential environment changes.
class _GCSFileSystem(GCSFileSystem, metaclass=_GCSCached):
    def __init__(self, *args, credential_token=None, **kwargs):
        token = kwargs.get("token", args[2] if len(args) > 2 else None)
        access = kwargs.get("access", args[1] if len(args) > 1 else "full_control")
        try:
            super().__init__(*args, **kwargs)
        except ValueError as exc:
            if not hasattr(self, "credentials") and access in self.scopes:
                if token == "cache":  # noqa: S105
                    raise DefaultCredentialsError("No GCS credentials found") from exc
                if token == "google_default":  # noqa: S105
                    raise _ADCValueError(exc) from exc
            raise
        if token == "cache" and not _has_real_credentials(self):  # noqa: S105
            raise DefaultCredentialsError("No GCS credentials found")


def _adc_key_lock(key: str) -> threading.Lock:
    with _ADC_STATE_LOCK:
        lock = _ADC_KEY_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _ADC_KEY_LOCKS[key] = lock
        return lock


def _adc_failed_recently(key: str) -> bool:
    with _ADC_STATE_LOCK:
        return monotonic() < _ADC_FAILURES.get(key, 0)


def _record_adc_failure(key: str) -> None:
    with _ADC_STATE_LOCK:
        if key not in _ADC_FAILURES and len(_ADC_FAILURES) >= 16:
            _ADC_FAILURES.pop(next(iter(_ADC_FAILURES)), None)
        _ADC_FAILURES[key] = monotonic() + 60


def _clear_adc_failure(key: str) -> None:
    with _ADC_STATE_LOCK:
        _ADC_FAILURES.pop(key, None)


def _cloud_sdk_adc_path() -> str:
    if config_dir := os.environ.get("CLOUDSDK_CONFIG"):
        base = config_dir
    elif os.name == "nt":
        base = os.path.join(
            os.environ.get("APPDATA", os.environ.get("SYSTEMDRIVE", "C:") + "\\"),
            "gcloud",
        )
    else:
        base = os.path.join(os.path.expanduser("~"), ".config", "gcloud")
    return os.path.join(base, "application_default_credentials.json")


def _file_stamp(
    path: str | None,
) -> tuple[str, tuple[int, int, int, int] | None] | None:
    if not path:
        return None
    resolved = os.path.abspath(os.path.expanduser(os.path.expandvars(path)))
    try:
        st = os.stat(resolved)
    except OSError:
        return resolved, None
    return resolved, (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino)


def _credential_key(kwargs: dict[str, Any]) -> str:
    env = {
        name: value
        for name, value in os.environ.items()
        if name.startswith(("GOOGLE_", "GCE_", "CLOUDSDK_"))
        or name in {"HOME", "APPDATA", "NO_GCE_CHECK", "DATACHAIN_GCP_CREDENTIALS"}
    }
    token = kwargs.get("token")
    if isinstance(token, str) and token not in _GCS_TOKEN_MODES:
        file_stamps: tuple[Any, ...] = (_file_stamp(token),)
    else:
        gac = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
        file_stamps = (_file_stamp(gac or _cloud_sdk_adc_path()),)
    return tokenize(kwargs.get("project"), kwargs.get("access"), env, file_stamps)


def _has_real_credentials(fs: GCSFileSystem) -> bool:
    creds = fs.credentials.credentials
    return creds is not None and not isinstance(creds, AnonymousCredentials)


def _has_explicit_session_auth(session_kwargs: dict[str, Any] | None) -> bool:
    if not isinstance(session_kwargs, dict):
        return False
    if session_kwargs.get("auth") is not None:
        return True
    headers = dict(session_kwargs.get("headers") or ())
    return any(
        k.lower() == "authorization" and v not in (None, "") for k, v in headers.items()
    )


def _is_gcs_forbidden(exc: BaseException) -> bool:
    return type(exc) is OSError and str(exc).startswith("Forbidden:")


def _gcs_probe_error_status(name: str, exc: Exception) -> BucketStatus | None:
    if isinstance(exc, FileNotFoundError) or (
        isinstance(exc, HttpError) and exc.code == 404
    ):
        return BucketStatus(
            exists=False, access="denied", error=f"GCS bucket '{name}' not found"
        )
    if (
        isinstance(exc, PermissionError)
        or (isinstance(exc, HttpError) and exc.code in (401, 403))
        or _is_gcs_forbidden(exc)
    ):
        return BucketStatus(
            exists=True,
            access="denied",
            error=f"Access denied to GCS bucket '{name}'"
            " — check credentials/permissions",
        )
    return None


def _prepare_session_kwargs(
    session_kwargs: dict[str, Any] | None,
    *,
    anonymous: bool,
    endpoint_url: str | None = None,
) -> dict[str, Any]:
    # Read gzip-encoded objects without decompressing them, so the bytes match
    # File.size and range reads work. GCS decompresses unless the request accepts
    # gzip, and aiohttp decompresses unless told not to.
    # https://github.com/fsspec/gcsfs/issues/233#issuecomment-4465900826
    base = dict(session_kwargs or {})
    drop = {"accept-encoding", "authorization"} if anonymous else {"accept-encoding"}
    headers = {
        name: value
        for name, value in dict(base.get("headers") or ()).items()
        if name.lower() not in drop
    }
    headers["Accept-Encoding"] = "gzip"
    if anonymous:
        base.pop("auth", None)
        if base.get("trust_env") and base.get("proxy") is None:
            from aiohttp.helpers import get_env_proxy_for_url
            from yarl import URL

            try:
                proxy, proxy_auth = get_env_proxy_for_url(
                    URL(endpoint_url or "https://storage.googleapis.com")
                )
            except LookupError:
                pass
            else:
                base["proxy"] = str(proxy)
                if proxy_auth is not None and base.get("proxy_auth") is None:
                    base["proxy_auth"] = proxy_auth
        base["trust_env"] = False
    return {
        **base,
        "auto_decompress": False,
        "headers": headers,
    }


def _evict_fs(fs: GCSFileSystem) -> None:
    cls = type(fs)
    lock = getattr(cls, "_instantiation_lock", contextlib.nullcontext())
    with lock:
        if cls._cache.get(fs._fs_token_) is fs:
            cls._cache.pop(fs._fs_token_, None)


def _gcsfs_splits(fs: GCSFileSystem, size: int) -> bool:
    """Whether gcsfs reads ``size`` bytes in parallel ranged requests."""
    chunk = getattr(fs, "MIN_CHUNK_SIZE_FOR_CONCURRENCY", 0)
    concurrency = getattr(gcsfs.core, "DEFAULT_CONCURRENCY", 1)
    if not chunk or concurrency <= 1:
        return False
    if split_range is None:  # gcsfs < 2026.7.0 splits a range of one chunk
        return size >= chunk
    return len(split_range(size, concurrency, chunk)) > 1


_CONDITIONS = {
    "if-match",
    "if-modified-since",
    "if-none-match",
    "if-unmodified-since",
    "range",
}


class GCSClient(RangeListedClient):
    FS_CLASS = _GCSFileSystem
    PREFIX = "gs://"
    LISTS_LEVELS = True
    protocol = "gs"
    CREDENTIAL_KEYS = frozenset({"token"})
    LIST_PAGE_SIZE = 5000
    # The version id is the object's generation. Metadata updates, such as a storage
    # class change, change the etag but keep the generation. Appends to an object in
    # a zonal bucket also keep the generation, but they change the size.
    PINNED_VERSION_IS_IMMUTABLE = True
    SUPPORTS_MD5 = True
    READS_CHECKED = True
    # the fields a listing asks for: GCS sends every field otherwise
    LIST_FIELDS = (
        "items(name,size,generation,etag,md5Hash,timeDeleted,updated),"
        "nextPageToken,prefixes"
    )

    @staticmethod
    def _normalize_gcs_kwargs(
        kwargs: dict[str, Any], *, explicit_token: bool = False
    ) -> bool | None:
        if "asynchronous" in kwargs:
            kwargs["asynchronous"] = _parse_bool_option(
                kwargs["asynchronous"], name="asynchronous"
            )
        anon = _parse_bool_option(kwargs.pop("anon", None), name="anon")
        if isinstance(kwargs.get("token"), AnonymousCredentials):
            if anon is False:
                raise DefaultCredentialsError("No GCS credentials found")
            kwargs["token"] = "anon"  # noqa: S105
        if not explicit_token and (
            creds := os.environ.get("DATACHAIN_GCP_CREDENTIALS")
        ):
            kwargs["token"] = json.loads(creds)
        if kwargs.get("token") is None and os.environ.get(
            "GOOGLE_APPLICATION_CREDENTIALS"
        ):
            kwargs["token"] = "google_default"  # noqa: S105
        if anon is True:
            kwargs["token"] = "anon"  # noqa: S105
        elif anon is False and kwargs.get("token") == "anon":
            raise ValueError("anon=False conflicts with token='anon'")
        return anon

    @classmethod
    def _apply_gcs_config(
        cls, kwargs: dict[str, Any]
    ) -> tuple[dict[str, Any], bool | None]:
        defaults = dict(apply_config(cls.FS_CLASS, {}))
        explicit = dict(kwargs)
        for bool_key in ("anon", "asynchronous"):
            if bool_key in defaults:
                defaults[bool_key] = _parse_bool_option(
                    defaults[bool_key], name=bool_key
                )
            if bool_key in explicit:
                explicit[bool_key] = _parse_bool_option(
                    explicit[bool_key], name=bool_key
                )

        if isinstance(defaults.get("session_kwargs"), dict) and isinstance(
            explicit.get("session_kwargs"), dict
        ):
            merged_sk = dict(defaults["session_kwargs"]) | dict(
                explicit["session_kwargs"]
            )
            if isinstance(
                defaults["session_kwargs"].get("headers"), dict
            ) and isinstance(explicit["session_kwargs"].get("headers"), dict):
                merged_sk["headers"] = dict(defaults["session_kwargs"]["headers"]) | (
                    dict(explicit["session_kwargs"]["headers"])
                )
            explicit["session_kwargs"] = merged_sk

        explicit_token = explicit.get("token") is not None
        if explicit_token and "anon" not in explicit:
            defaults.pop("anon", None)
        if (
            explicit.get("anon") is False
            and "token" not in explicit
            and (
                defaults.get("token") == "anon"
                or isinstance(defaults.get("token"), AnonymousCredentials)
            )
        ):
            defaults.pop("token", None)
        if explicit.get("anon") is True and "token" not in explicit:
            defaults.pop("token", None)

        merged = defaults | explicit
        anon = cls._normalize_gcs_kwargs(merged, explicit_token=explicit_token)
        return merged, anon

    @classmethod
    def _apply_config(cls, client_config: dict[str, Any]) -> dict[str, Any]:
        merged, anon = cls._apply_gcs_config(client_config)
        if anon is not None:
            merged["anon"] = anon
        return merged

    @classmethod
    def create_fs(cls, **kwargs) -> GCSFileSystem:
        kwargs, anon = cls._apply_gcs_config(kwargs)
        raw_session_kwargs = kwargs.get("session_kwargs")
        credential = kwargs.get("token")
        endpoint_url = kwargs.get("endpoint_url")
        explicit_session_auth = _has_explicit_session_auth(raw_session_kwargs)
        kwargs["session_kwargs"] = _prepare_session_kwargs(
            raw_session_kwargs,
            anonymous=(credential == "anon"),
            endpoint_url=endpoint_url,
        )

        key = _credential_key(kwargs)
        if credential is None:
            fs = cls._discover_fs(kwargs, key, anon=anon)
            if fs is not None:
                return fs
            kwargs["token"] = "anon"  # noqa: S105
            kwargs["session_kwargs"] = _prepare_session_kwargs(
                raw_session_kwargs,
                anonymous=not explicit_session_auth,
                endpoint_url=endpoint_url,
            )
        elif isinstance(credential, str) and credential != "anon":
            kwargs["credential_token"] = key

        if credential == "google_default":
            with _adc_key_lock(key):
                try:
                    fs = super().create_fs(**kwargs)
                except _ADCValueError as exc:
                    raise exc.original from exc.__cause__
                if anon is False and not _has_real_credentials(fs):
                    _evict_fs(fs)
                    raise DefaultCredentialsError("No GCS credentials found")
                _clear_adc_failure(key)
                return cast("GCSFileSystem", fs)

        try:
            fs = super().create_fs(**kwargs)
        except ValueError as exc:
            if credential == "cache":
                raise DefaultCredentialsError("No GCS credentials found") from exc
            raise
        if (anon is False or credential == "cache") and not _has_real_credentials(fs):
            _evict_fs(fs)
            raise DefaultCredentialsError("No GCS credentials found")
        return cast("GCSFileSystem", fs)

    @classmethod
    def _discover_fs(
        cls, kwargs: dict[str, Any], key: str, *, anon: bool | None
    ) -> GCSFileSystem | None:
        adc_errors: tuple[type[Exception], ...] = (
            (GoogleAuthError, _ADCValueError)
            if issubclass(cls.FS_CLASS, _GCSFileSystem)
            else (GoogleAuthError, ValueError)
        )
        with _adc_key_lock(key):
            error: Exception | None = None
            # ADC already discovers GCE credentials; gcsfs's cloud fallback
            # repeats it.
            for method in ("google_default", "cache"):
                if (
                    method == "google_default"
                    and anon is not False
                    and _adc_failed_recently(key)
                ):
                    continue
                try:
                    fs = super().create_fs(
                        **kwargs | {"token": method, "credential_token": key}
                    )
                except adc_errors as exc:
                    actual = exc.original if isinstance(exc, _ADCValueError) else exc
                    if method == "google_default" and not isinstance(
                        actual, TransportError
                    ):
                        _record_adc_failure(key)
                    error = error or actual
                    continue
                if _has_real_credentials(fs):
                    if method == "google_default":
                        _clear_adc_failure(key)
                    return cast("GCSFileSystem", fs)
                _evict_fs(fs)
            if anon is False:
                raise error or DefaultCredentialsError("No GCS credentials found")
        return None

    @classmethod
    def bucket_status(cls, name: str, **kwargs) -> BucketStatus:  # noqa: PLR0911
        from google.api_core import exceptions as google_exceptions

        # Step 1: Anonymous probe.
        # Use _call with maxResults=1 (objects.list API) not _info (buckets.get API)
        # or _ls: GCS does not grant storage.buckets.get anonymously even for public
        # buckets, and _ls lists the whole bucket root and triggers unnecessary
        # gRPC calls.
        anon_kwargs = {k: v for k, v in kwargs.items() if k != "anon"}
        anon_kwargs["anon"] = True
        anon_fs = cls.create_fs(**anon_kwargs)
        try:
            sync(
                get_loop(),
                anon_fs._call,
                "GET",
                "b/{}/o",
                name,
                maxResults=1,
                json_out=True,
            )
            return BucketStatus(exists=True, access="anonymous")
        except (FileNotFoundError, PermissionError, HttpError, OSError) as e:
            status = _gcs_probe_error_status(name, e)
            if status is None:
                raise
            if not status.exists:
                return status

        # Step 2: Authenticated probe — create_fs resolves credentials from
        # kwargs, environment, or application-default credentials.
        try:
            auth_fs = cls.create_fs(**kwargs | {"anon": False})
        except TransportError:
            raise
        except (GoogleAuthError, ValueError) as e:
            return BucketStatus(exists=True, access="denied", error=str(e))
        try:
            sync(get_loop(), auth_fs._info, name)
            return BucketStatus(exists=True, access="authenticated")
        except TransportError:
            raise
        except (google_exceptions.Forbidden, google_exceptions.PermissionDenied) as e:
            return BucketStatus(exists=True, access="denied", error=str(e))
        except GoogleAuthError as e:
            return BucketStatus(exists=True, access="denied", error=str(e))
        except (FileNotFoundError, PermissionError, HttpError, OSError) as e:
            status = _gcs_probe_error_status(name, e)
            if status is None:
                raise
            return status

    @staticmethod
    def _write_kwargs(cfg: "WriteConfig", *, streaming: bool) -> dict[str, Any]:
        cfg.reject_write_options("GCS")
        kw: dict[str, Any] = {}
        if cfg.content_type:
            kw["content_type"] = cfg.content_type
        if cfg.metadata:
            kw["metadata"] = dict(cfg.metadata)
        fixed: dict[str, Any] = {}
        if cfg.content_disposition:
            fixed["content_disposition"] = cfg.content_disposition
        if cfg.cache_control:
            fixed["cache_control"] = cfg.cache_control
        if cfg.content_encoding:
            fixed["content_encoding"] = cfg.content_encoding
        if fixed:
            kw["fixed_key_metadata"] = fixed
        return kw

    def url(
        self,
        path: str,
        expires: int = 3600,
        version_id: str | None = None,
        **kwargs,
    ) -> str:
        """
        Generate a signed URL for the given path.
        If the client is anonymous, a public URL is returned instead
        (see https://cloud.google.com/storage/docs/access-public-data#api-link).
        """
        content_disposition = kwargs.pop("content_disposition", None)
        if self.fs.storage_options.get("token") == "anon" or isinstance(
            getattr(getattr(self.fs, "credentials", None), "credentials", None),
            AnonymousCredentials,
        ):
            query = f"?generation={version_id}" if version_id else ""
            # Public URL must be URI-encoded. Preserve '/' so object keys that
            # use it as a delimiter stay readable.
            encoded_path = quote(path, safe="/")
            return f"https://storage.googleapis.com/{self.name}/{encoded_path}{query}"
        full_path = self.get_uri(path)
        full_path = self._path_with_generation(full_path, version_id)
        return self.fs.sign(
            full_path,
            expiration=expires,
            response_disposition=content_disposition,
            **kwargs,
        )

    def _version_kwargs(self, version_id: str | None) -> dict[str, Any]:
        if version_id:
            return {"generation": version_id}
        return {}

    @staticmethod
    def _path_with_generation(path: str, generation: str | None) -> str:
        if generation:
            for char in ("#", "?"):
                if char in path:
                    raise ValueError(
                        f"Versioned access is not supported for GCS keys "
                        f"containing {char!r}: {path!r}"
                    )
            return f"{path}#{generation}"
        return path

    async def get_file(
        self,
        lpath: str,
        rpath: str,
        callback,
        version_id: str | None = None,
        expected_size: int | None = None,
    ) -> None:
        # Workaround: gcsfs._get_file() silently ignores the generation= kwarg.
        # Embed it in the path as `path#generation` instead.
        # Remove the whole override once gcsfs supports generation in _get_file()
        path = self._path_with_generation(lpath, version_id)
        await self.fs._get_file(path, rpath, callback=callback)

    async def _get_current_file(self, file: File) -> File:
        path = self._path_with_generation(file.get_fs_path(), file.version)
        info = await self.fs._info(path)
        return self.info_to_file(info, file.path)

    def get_file_info(self, path: str, version_id: str | None = None) -> File:
        self.validate_file_path(path)
        fs_path = self._path_with_generation(self.get_uri(path), version_id)
        info = sync(get_loop(), self.fs._info, fs_path)
        return self.info_to_file(info, path)

    async def get_size(self, file: File) -> int:
        path = self._path_with_generation(file.get_fs_path(), file.version)
        info = await self.fs._info(path)
        size = info.get("size")
        if size is None:
            raise FileNotFoundError(file.get_fs_path())
        return int(size)

    async def _reads_over_grpc(self, bucket: str) -> bool:
        fs = self.fs
        if hasattr(fs, "_uses_grpc_data_path"):  # gcsfs >= 2026.12.0
            return await fs._uses_grpc_data_path(bucket)
        if not hasattr(fs, "_is_zonal_bucket"):
            return False
        # gcsfs < 2026.12.0 looks an unknown bucket type up on every call; keep 5 min
        unknown = vars(fs).setdefault("_datachain_unknown_buckets", {})
        learned = bucket in fs._storage_layout_cache
        if not learned and monotonic() < unknown.get(bucket, 0):
            return False
        zonal = await fs._is_zonal_bucket(bucket)
        if bucket not in fs._storage_layout_cache:
            unknown[bucket] = monotonic() + 300
        return zonal

    async def _read_checked(self, file: File, length: int) -> bytes | None:
        file._raise_if_deleted()
        size = length if 0 < length < file.size else file.size
        if _gcsfs_splits(self.fs, size):
            return None  # a read for the parallel requests of gcsfs
        return await super()._read_checked(file, length)

    async def _checked_fetch(self, file: File, sized: bool):
        fs = self.fs
        pinned = self._is_pinned(file)
        has_md5 = file._has_inherited_md5()
        # the answer for a file of no generation is taken only with the listed md5/etag
        if not pinned and (file.version or not (has_md5 or self._strong_etag(file))):
            return None
        caller_headers = fs.session_kwargs.get("headers") or ()
        if _CONDITIONS & {h.lower() for h in caller_headers}:
            return None  # a condition or range of the caller's is for gcsfs
        path = self._path_with_generation(file.get_fs_path(), file.version)
        url = fs.url(path)
        if pinned and not url.endswith(f"&generation={file.version}"):
            return None  # gcsfs takes it for a part of the name
        if await self._reads_over_grpc(fs.split_path(path)[0]):
            return None  # for the gRPC reads of gcsfs (zonal, Rapid Cache Ultra)

        async def fetch(start: int, end: int | None) -> bytes | None:
            headers = {} if end is None else {"Range": f"bytes={start}-{end - 1}"}

            @retry_request(retries=fs.retries)
            async def get() -> bytes | None:
                await fs._set_session()
                async with fs.session.request(
                    "GET",
                    url,
                    params=fs._get_params({}),
                    headers=fs._get_headers(headers),
                    timeout=fs.requests_timeout,
                ) as resp:
                    if resp.status == 416:
                        raise self._past_the_end(file, start)
                    if resp.status >= 400:
                        validate_response(resp.status, await resp.read(), url)
                    raw = resp.headers.get("ETag", "")
                    etag = "" if raw.startswith("W/") else raw.strip('"')
                    md5 = (
                        self._response_md5(resp.headers)
                        if not pinned and has_md5
                        else ""
                    )
                    if not pinned:
                        if has_md5 and not md5:
                            if not (self._strong_etag(file) and etag == file.etag):
                                return None  # no md5 to compare; leave check to gcsfs
                        elif not has_md5 and not etag:
                            return None  # no etag to compare with the listed one
                    stored = resp.headers.get("x-goog-stored-content-encoding", "")
                    served = resp.headers.get("Content-Encoding", "identity")
                    decoded = stored.lower() not in ("", served.lower())
                    unranged = headers and resp.status == 200
                    if decoded or (stored.lower() == "gzip" and unranged):
                        return None  # GCS decoded the object, or ignored the range
                    return await self._checked_body(
                        file,
                        sized,
                        start,
                        end,
                        resp.read,
                        resp.status,
                        resp.headers.get("Content-Range"),
                        resp.headers.get("Content-Length"),
                        etag,
                        resp.headers.get("x-goog-generation"),
                        md5,
                    )

            return await get()

        return fetch

    def _open_remote(self, file: File, block_size: int | None = None) -> BinaryIO:
        full_path = self._path_with_generation(file.get_fs_path(), file.version)
        open_kwargs = self._block_size_kwargs(block_size)
        if block_size:
            # gcsfs ignores block_size unless cache_type is set.
            open_kwargs["cache_type"] = "readahead"
        return self._open_checked(file, full_path, **open_kwargs)

    @staticmethod
    def parse_timestamp(timestamp: str) -> datetime:
        """
        Parse timestamp string returned by GCSFileSystem.

        This ensures that the passed timestamp is timezone aware.
        """
        dt = datetime.fromisoformat(timestamp)
        assert dt.tzinfo is not None
        return dt

    @staticmethod
    def match_glob(pattern: str) -> str | None:
        """``**`` and the text after the pattern's last wildcard, which GCS
        matches across ``/``; None for no such text or a character class."""
        tail = re.split(r"[*?]", pattern)[-1]
        if not tail or "[" in pattern:
            return None
        glob = "**" + re.sub(r"[\\\]{}]", r"\\\g<0>", tail)
        try:
            return glob if len(glob.encode()) <= MATCH_GLOB_MAX_BYTES else None
        except UnicodeEncodeError:
            return None

    async def _list_page(
        self,
        prefix: str,
        start_after: str,
        token: Any,
        hi: str | None = None,
        page_size: int | None = None,
        delimiter: str = "",
        glob: str | None = None,
    ) -> Page:
        versions = self._is_version_aware()
        page_token, key = token if versions and token is not None else (token, None)
        page = await self.fs._call(
            "GET",
            "b/{}/o",
            self.name,
            delimiter=delimiter or None,  # with a matchGlob: "/" or absent
            prefix=prefix,
            matchGlob=glob,
            startOffset=start_after or None,
            endOffset=None if hi is None else f"{hi}\0",  # exclusive
            maxResults=page_size or self.LIST_PAGE_SIZE,
            pageToken=page_token,
            fields=self.LIST_FIELDS,
            json_out=True,
            versions="true" if versions else "false",
        )
        items = page.get("items", [])
        keep = Keep(self, start_after, hi)
        first = items[0]["name"] if items else None
        # folders past a delimiter: listed past, though they make no rows
        keys = [d["name"] for d in items] + page.get("prefixes", [])
        last = max(keys, default=None)
        next_token = page.get("nextPageToken") or None
        kept = [d for d in items if keep(d["name"])]
        if versions:
            open_key = (last or (key[0] if key else None)) if next_token else None
            rows, key = self._with_deleted(kept, key, open_key)
            next_token = None if next_token is None else (next_token, key)
        else:
            rows = [self._file_row(d) for d in kept]
        return Page(
            rows,
            first,
            last,
            next_token,
            keep.past_lo,
            keep.past_hi,
            keep.in_order,
        )

    @staticmethod
    def _generation_key(version: str) -> tuple[int, int, str]:
        return (1, int(version), version) if version.isdigit() else (0, 0, version)

    def _with_deleted(
        self, items: list[dict[str, Any]], key: tuple | None, last: str | None
    ) -> tuple[list[Any], tuple | None]:
        """Carry live-version presence and the latest retained archive time
        across pages. Emit one deleted row only if no live version remains."""
        rows = []
        for item in items:
            if key is not None and key[0] != item["name"]:
                rows.extend(self._deleted_row_of(key))
                key = None
            row = self._file_row(item)
            archived = (
                self.parse_timestamp(item["timeDeleted"])
                if item.get("timeDeleted")
                else TIME_ZERO
            )
            path, current, newest = key or (
                row.path,
                False,
                (TIME_ZERO, (0, 0, "")),
            )
            candidate = (archived, self._generation_key(row.version))
            key = (path, current or row.is_latest, max(newest, candidate))
            rows.append(row)
        if key is not None and key[0] != last:
            rows.extend(self._deleted_row_of(key))
            key = None
        return rows, key

    def _deleted_row_of(self, key: tuple) -> list[Any]:
        path, current, (archived, (_, _, version)) = key
        return (
            [] if current else [self._deleted_row(path, f"deleted:{version}", archived)]
        )

    @staticmethod
    def _decode_md5(md5_hash: str | None) -> str:
        return base64.b64decode(md5_hash).hex() if md5_hash else ""

    @staticmethod
    def _response_md5(headers: Any) -> str:
        """Hex-encoded MD5 from GCS ``x-goog-hash`` response header(s), or ''."""
        raw_values = (
            headers.getall("x-goog-hash", ())
            if hasattr(headers, "getall")
            else (headers.get("x-goog-hash", ""),)
        )
        for raw in raw_values:
            for part in raw.split(","):
                key, sep, val = part.strip().partition("=")
                if sep and key.lower() == "md5" and val:
                    try:
                        return GCSClient._decode_md5(val.strip())
                    except (ValueError, binascii.Error):
                        return ""
        return ""

    def _file_row(self, d: dict[str, Any]) -> FileRow:
        return FileRow(
            self.uri,
            d["name"],
            int(d.get("size", 0)),
            d.get("generation", "") if self._is_version_aware() else "",
            d.get("etag", ""),
            not d.get("timeDeleted"),
            self.parse_timestamp(d["updated"]),
            md5=self._decode_md5(d.get("md5Hash")),
        )

    def info_to_file(self, v: dict[str, Any], path: str) -> File:
        return File(
            source=self.uri,
            path=path,
            etag=v.get("etag", ""),
            md5=self._decode_md5(v.get("md5Hash")),
            version=v.get("generation", "") if self._is_version_aware() else "",
            is_latest=not v.get("timeDeleted"),
            last_modified=self.parse_timestamp(v["updated"]),
            size=v.get("size", ""),
        )
