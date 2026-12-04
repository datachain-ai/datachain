import json
import os
from datetime import datetime
from time import monotonic
from typing import TYPE_CHECKING, Any, BinaryIO, cast
from urllib.parse import quote

from fsspec.asyn import get_loop, sync
from fsspec.config import apply_config
from fsspec.utils import tokenize
from gcsfs import GCSFileSystem
from gcsfs.retry import HttpError
from google.auth.exceptions import DefaultCredentialsError, GoogleAuthError

from datachain.lib.file import File, FileRow

from .fsspec import BucketStatus, RangeListedClient
from .ranges import Keep, Page

if TYPE_CHECKING:
    from datachain.client.writeconfig import WriteConfig

# Patch gcsfs for consistency with s3fs
GCSFileSystem.set_session = GCSFileSystem._set_session

_ADC_FAILURES: dict[str, float] = {}


def _evict_fs(fs: GCSFileSystem) -> None:
    if fs._cache.get(fs._fs_token_) is fs:
        fs._cache.pop(fs._fs_token_, None)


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
    # the fields a listing asks for: GCS sends every field otherwise
    LIST_FIELDS = (
        "items(name,size,generation,etag,timeDeleted,updated),nextPageToken,prefixes"
    )

    @classmethod
    def create_fs(cls, **kwargs) -> GCSFileSystem:
        kwargs = apply_config(cls.FS_CLASS, kwargs)
        anon = kwargs.pop("anon", None)
        if os.environ.get("DATACHAIN_GCP_CREDENTIALS"):
            kwargs["token"] = json.loads(os.environ["DATACHAIN_GCP_CREDENTIALS"])
        if kwargs.get("token") is None and os.environ.get(
            "GOOGLE_APPLICATION_CREDENTIALS"
        ):
            kwargs["token"] = "google_default"  # noqa: S105
        kwargs["token"] = "anon" if anon else kwargs.get("token")
        if anon is False and kwargs.get("token") == "anon":
            raise ValueError("anon=False conflicts with token='anon'")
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
        key = tokenize(
            kwargs.get("project"),
            kwargs.get("access"),
            {
                name: value
                for name, value in os.environ.items()
                if name.startswith(("GOOGLE_", "GCE_", "CLOUDSDK_"))
                or name in {"HOME", "APPDATA", "NO_GCE_CHECK"}
            },
        )
        if credential is None:
            error: GoogleAuthError | ValueError | None = None
            # ADC already discovers GCE credentials; gcsfs's cloud fallback repeats it.
            for method in ("google_default", "cache"):
                if (
                    method == "google_default"
                    and anon is not False
                    and monotonic() < _ADC_FAILURES.get(key, 0)
                ):
                    continue
                try:
                    fs = super().create_fs(**kwargs | {"token": method})
                except (GoogleAuthError, ValueError) as exc:
                    if method == "google_default" and isinstance(
                        exc, DefaultCredentialsError
                    ):
                        if len(_ADC_FAILURES) >= 16:
                            _ADC_FAILURES.pop(next(iter(_ADC_FAILURES)), None)
                        _ADC_FAILURES[key] = monotonic() + 60
                    error = error or exc
                    continue
                if fs.credentials.credentials is not None:
                    if method == "google_default":
                        _ADC_FAILURES.pop(key, None)
                    return cast("GCSFileSystem", fs)
                _evict_fs(fs)
            if anon is False:
                raise error or DefaultCredentialsError("No GCS credentials found")
            kwargs["token"] = "anon"  # noqa: S105
        fs = super().create_fs(**kwargs)
        if anon is False and fs.credentials.credentials is None:
            _evict_fs(fs)
            raise DefaultCredentialsError("No GCS credentials found")
        if credential == "google_default":
            _ADC_FAILURES.pop(key, None)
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
