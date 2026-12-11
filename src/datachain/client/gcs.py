import json
import os
import threading
import weakref
from datetime import datetime
from time import monotonic
from typing import TYPE_CHECKING, Any, BinaryIO, cast
from urllib.parse import quote

import gcsfs.core
from fsspec.asyn import get_loop, sync
from fsspec.config import apply_config
from fsspec.utils import tokenize
from gcsfs import GCSFileSystem
from gcsfs.retry import HttpError, retry_request, validate_response
from google.auth.exceptions import DefaultCredentialsError, GoogleAuthError

from datachain.lib.file import File, FileRow

from .fsspec import BucketStatus, RangeListedClient
from .ranges import Keep, Page

try:
    from gcsfs.concurrency import split_range
except ImportError:  # gcsfs < 2026.7.0
    split_range = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from datachain.client.writeconfig import WriteConfig

# Patch gcsfs for consistency with s3fs
GCSFileSystem.set_session = GCSFileSystem._set_session

_ADC_FAILURES: dict[str, float] = {}
_ADC_STATE_LOCK = threading.Lock()
_ADC_KEY_LOCKS: weakref.WeakValueDictionary[str, threading.Lock] = (
    weakref.WeakValueDictionary()
)


# Partition fsspec's instance cache when credential environment changes.
class _GCSFileSystem(GCSFileSystem):
    def __init__(self, *args, credential_token=None, **kwargs):
        super().__init__(*args, **kwargs)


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


def _credential_key(kwargs: dict[str, Any]) -> str:
    env = {
        name: value
        for name, value in os.environ.items()
        if name.startswith(("GOOGLE_", "GCE_", "CLOUDSDK_"))
        or name in {"HOME", "APPDATA", "NO_GCE_CHECK", "DATACHAIN_GCP_CREDENTIALS"}
    }
    gac = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    stamp = None
    if gac:
        try:
            st = os.stat(gac)
        except OSError:
            stamp = None
        else:
            stamp = (st.st_mtime_ns, st.st_ctime_ns, st.st_size)
    return tokenize(kwargs.get("project"), kwargs.get("access"), env, stamp)


def _evict_fs(fs: GCSFileSystem) -> None:
    cls = type(fs)
    with cls._instantiation_lock:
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
    READS_CHECKED = True
    # the fields a listing asks for: GCS sends every field otherwise
    LIST_FIELDS = (
        "items(name,size,generation,etag,timeDeleted,updated),nextPageToken,prefixes"
    )

    @staticmethod
    def _normalize_gcs_kwargs(kwargs: dict[str, Any]) -> bool | None:
        anon = kwargs.pop("anon", None)
        if creds := os.environ.get("DATACHAIN_GCP_CREDENTIALS"):
            kwargs["token"] = json.loads(creds)
        if kwargs.get("token") is None and os.environ.get(
            "GOOGLE_APPLICATION_CREDENTIALS"
        ):
            kwargs["token"] = "google_default"  # noqa: S105
        if anon:
            kwargs["token"] = "anon"  # noqa: S105
        elif anon is False and kwargs.get("token") == "anon":
            raise ValueError("anon=False conflicts with token='anon'")
        return anon

    @classmethod
    def create_fs(cls, **kwargs) -> GCSFileSystem:
        kwargs = apply_config(cls.FS_CLASS, kwargs)
        anon = cls._normalize_gcs_kwargs(kwargs)
        # Read gzip-encoded objects without decompressing them, so the bytes match
        # File.size and range reads work. GCS decompresses unless the request accepts
        # gzip, and aiohttp decompresses unless told not to.
        # https://github.com/fsspec/gcsfs/issues/233#issuecomment-4465900826
        session_kwargs = kwargs.get("session_kwargs") or {}
        headers = {
            name: value
            for name, value in dict(session_kwargs.get("headers") or ()).items()
            if name.lower() != "accept-encoding"
        }
        headers["Accept-Encoding"] = "gzip"
        kwargs["session_kwargs"] = {
            **session_kwargs,
            "auto_decompress": False,
            "headers": headers,
        }

        credential = kwargs.get("token")
        key = _credential_key(kwargs)
        if credential is None:
            with _adc_key_lock(key):
                error: GoogleAuthError | ValueError | None = None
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
                    except (GoogleAuthError, ValueError) as exc:
                        if method == "google_default" and isinstance(
                            exc, DefaultCredentialsError
                        ):
                            _record_adc_failure(key)
                        error = error or exc
                        continue
                    if fs.credentials.credentials is not None:
                        if method == "google_default":
                            _clear_adc_failure(key)
                        return cast("GCSFileSystem", fs)
                    _evict_fs(fs)
                if anon is False:
                    raise error or DefaultCredentialsError("No GCS credentials found")
            kwargs["token"] = "anon"  # noqa: S105
        elif credential in ("google_default", "cache", "cloud"):
            kwargs["credential_token"] = key

        if credential == "google_default":
            with _adc_key_lock(key):
                fs = super().create_fs(**kwargs)
                if anon is False and fs.credentials.credentials is None:
                    _evict_fs(fs)
                    raise DefaultCredentialsError("No GCS credentials found")
                _clear_adc_failure(key)
                return cast("GCSFileSystem", fs)

        try:
            fs = super().create_fs(**kwargs)
        except ValueError as exc:
            if anon is False and credential == "cache":
                raise DefaultCredentialsError("No GCS credentials found") from exc
            raise
        if anon is False and fs.credentials.credentials is None:
            _evict_fs(fs)
            raise DefaultCredentialsError("No GCS credentials found")
        return cast("GCSFileSystem", fs)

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
        except FileNotFoundError:
            return BucketStatus(
                exists=False, access="denied", error=f"GCS bucket '{name}' not found"
            )
        except (PermissionError, HttpError, OSError) as e:
            if isinstance(e, HttpError) and e.code == 404:
                return BucketStatus(
                    exists=False,
                    access="denied",
                    error=f"GCS bucket '{name}' not found",
                )

        # Step 2: Authenticated probe — create_fs resolves credentials from
        # kwargs, environment, or application-default credentials.
        try:
            auth_fs = cls.create_fs(**kwargs | {"anon": False})
            sync(get_loop(), auth_fs._info, name)
            return BucketStatus(exists=True, access="authenticated")
        except FileNotFoundError:
            return BucketStatus(
                exists=False, access="denied", error=f"GCS bucket '{name}' not found"
            )
        except (google_exceptions.Forbidden, google_exceptions.PermissionDenied) as e:
            return BucketStatus(exists=True, access="denied", error=str(e))
        except (GoogleAuthError, ValueError) as e:
            return BucketStatus(exists=True, access="denied", error=str(e))
        except (PermissionError, HttpError, OSError) as e:
            if isinstance(e, HttpError) and e.code == 404:
                return BucketStatus(
                    exists=False,
                    access="denied",
                    error=f"GCS bucket '{name}' not found",
                )
            return BucketStatus(
                exists=True,
                access="denied",
                error=f"Access denied to GCS bucket '{name}'"
                " — check credentials/permissions",
            )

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
        if self.fs.storage_options.get("token") == "anon":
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

    async def get_current_etag(self, file: File) -> str:
        path = self._path_with_generation(file.get_fs_path(), file.version)
        info = await self.fs._info(path)
        return self.info_to_file(info, file.path).etag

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
        size = length if 0 < length < file.size else file.size
        if _gcsfs_splits(self.fs, size):
            return None  # a read for the parallel requests of gcsfs
        return await super()._read_checked(file, length)

    async def _checked_fetch(self, file: File, sized: bool):
        fs = self.fs
        pinned = self._is_pinned(file)
        # the answer for a file of no generation is taken only with the listed etag
        if not pinned and (file.version or not self._strong_etag(file)):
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
                    if not pinned and not etag:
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

    async def _list_page(
        self,
        prefix: str,
        start_after: str,
        token: Any,
        hi: str | None = None,
        page_size: int | None = None,
        delimiter: str = "",
    ) -> Page:
        page = await self.fs._call(
            "GET",
            "b/{}/o",
            self.name,
            delimiter=delimiter,
            prefix=prefix,
            startOffset=start_after or None,
            endOffset=None if hi is None else f"{hi}\0",  # exclusive
            maxResults=page_size or self.LIST_PAGE_SIZE,
            pageToken=token,
            fields=self.LIST_FIELDS,
            json_out=True,
            versions="true" if self._is_version_aware() else "false",
        )
        items = page.get("items", [])
        keep = Keep(self, start_after, hi)
        # folders past a delimiter: listed past, though they make no rows
        keys = [d["name"] for d in items] + page.get("prefixes", [])
        return Page(
            [self._file_row(d) for d in items if keep(d["name"])],
            items[0]["name"] if items else None,
            max(keys, default=None),
            page.get("nextPageToken"),
            keep.past_lo,
            keep.past_hi,
            keep.in_order,
        )

    def _file_row(self, d: dict[str, Any]) -> tuple:
        return FileRow(
            self.uri,
            d["name"],
            int(d.get("size", 0)),
            d.get("generation", "") if self._is_version_aware() else "",
            d.get("etag", ""),
            not d.get("timeDeleted"),
            self.parse_timestamp(d["updated"]),
        )

    def info_to_file(self, v: dict[str, Any], path: str) -> File:
        return File(
            source=self.uri,
            path=path,
            etag=v.get("etag", ""),
            version=v.get("generation", "") if self._is_version_aware() else "",
            is_latest=not v.get("timeDeleted"),
            last_modified=self.parse_timestamp(v["updated"]),
            size=v.get("size", ""),
        )
