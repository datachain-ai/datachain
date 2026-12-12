import base64
import binascii
import json
import os
from datetime import datetime
from time import monotonic
from typing import TYPE_CHECKING, Any, BinaryIO, cast
from urllib.parse import quote

import gcsfs.core
from fsspec.asyn import get_loop, sync
from gcsfs import GCSFileSystem
from gcsfs.retry import HttpError, retry_request, validate_response

from datachain.lib.file import File, FileRow
from datachain.utils import TIME_ZERO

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
# Skip the GCE metadata check — it adds latency and hangs outside GCE.
os.environ.setdefault("NO_GCE_CHECK", "true")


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
    FS_CLASS = GCSFileSystem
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
    def _normalize_gcs_kwargs(kwargs: dict[str, Any]) -> None:
        if creds := os.environ.get("DATACHAIN_GCP_CREDENTIALS"):
            kwargs["token"] = json.loads(creds)
        if kwargs.pop("anon", False):
            kwargs["token"] = "anon"  # noqa: S105

    @classmethod
    def create_fs(cls, **kwargs) -> GCSFileSystem:
        cls._normalize_gcs_kwargs(kwargs)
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

        return cast("GCSFileSystem", super().create_fs(**kwargs))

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
        auth_fs = cls.create_fs(**kwargs)
        try:
            sync(get_loop(), auth_fs._info, name)
            return BucketStatus(exists=True, access="authenticated")
        except FileNotFoundError:
            return BucketStatus(
                exists=False, access="denied", error=f"GCS bucket '{name}' not found"
            )
        except (google_exceptions.Forbidden, google_exceptions.PermissionDenied) as e:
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

    async def _list_page(
        self,
        prefix: str,
        start_after: str,
        token: Any,
        hi: str | None = None,
        page_size: int | None = None,
        delimiter: str = "",
    ) -> Page:
        versions = self._is_version_aware()
        page_token, key = token if versions and token is not None else (token, None)
        page = await self.fs._call(
            "GET",
            "b/{}/o",
            self.name,
            delimiter=delimiter,
            prefix=prefix,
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
