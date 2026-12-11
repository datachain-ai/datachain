import asyncio
import logging
import os
import shutil
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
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

# Streams larger than this spill to disk while being buffered for upload_blob;
# smaller ones stay in memory.
_SPOOL_MAX_SIZE = 128 * 1024 * 1024
# Copy chunk size when spooling a source stream, matching the fsspec upload path.
_COPY_BUFFER_SIZE = 8 * 1024 * 1024


_SCOPE = "https://storage.azure.com/.default"
_AUTH_RETRY_TTL = 60.0  # seconds: an az login or an identity may come later
_CREDENTIAL_CHECKS: dict[tuple, tuple[float, bool]] = {}
_CREDENTIAL_LOCK = threading.Lock()
_IDENTITY_PROBE: ContextVar[bool] = ContextVar("azure_identity_probe", default=False)
# A failed automatic probe is expected; explicit authentication keeps SDK warnings.
logging.getLogger("azure.identity._credentials.chained").addFilter(
    lambda _: not _IDENTITY_PROBE.get()
)


def _identity_environment() -> frozenset[tuple[str, str]]:
    return frozenset(
        (name, value)
        for name, value in os.environ.items()
        if name.startswith(("AZURE_", "IDENTITY_", "MSI_", "IMDS_"))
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


# Partition fsspec's instance cache when environment credentials change.
class _AzureFileSystem(AzureBlobFileSystem):
    def __init__(self, *args, credential_token=None, **kwargs):
        super().__init__(*args, **kwargs)


def _cannot_authenticate(credential: Any) -> bool:
    probe = _IDENTITY_PROBE.set(True)
    try:
        credential.get_token(_SCOPE)
    except (
        ClientAuthenticationError,
        ServiceRequestError,
        ServiceResponseError,
        TimeoutExpired,
    ):
        # A cached SDK credential can raise transport errors without wrapping them.
        return True
    finally:
        _IDENTITY_PROBE.reset(probe)
    return False


def _credentials_unavailable(fs: AzureBlobFileSystem) -> bool:
    # adlfs forwards its extra kwargs to DefaultAzureCredential. Filesystem
    # options such as account_name and version_aware do not change that chain.
    key = (
        _identity_environment(),
        frozenset((name, repr(value)) for name, value in fs.kwargs.items()),
    )
    with _CREDENTIAL_LOCK:
        if cached := _CREDENTIAL_CHECKS.get(key):
            checked, unavailable = cached
            if time.monotonic() - checked < _AUTH_RETRY_TTL:
                return unavailable
        unavailable = _cannot_authenticate(fs.sync_credential)
        if unavailable and (not cached or not cached[1]):
            # SDKs pin providers even after their successful probe has been evicted.
            # Rebuild their chains after identity loss without extending negative TTLs.
            type(fs).clear_instance_cache()
        if key not in _CREDENTIAL_CHECKS and len(_CREDENTIAL_CHECKS) >= 16:
            _CREDENTIAL_CHECKS.pop(next(iter(_CREDENTIAL_CHECKS), ()), None)
        _CREDENTIAL_CHECKS[key] = time.monotonic(), unavailable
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

    @cached_property
    def _fs_lock(self) -> asyncio.Lock:
        return asyncio.Lock()

    async def _get_fs(self) -> AzureBlobFileSystem:
        if self._fs is None:
            async with self._fs_lock:
                if self._fs is None:
                    # Identity discovery may block on a CLI or metadata server.
                    self._fs = await asyncio.to_thread(self.create_fs, **self.fs_kwargs)
        return cast("AzureBlobFileSystem", self._fs)

    @classmethod
    def create_fs(cls, **kwargs) -> AzureBlobFileSystem:
        from azure.identity import DefaultAzureCredential

        kwargs = apply_config(cls.FS_CLASS, kwargs)
        kwargs["credential_token"] = tokenize(_identity_environment())
        fs = cast("AzureBlobFileSystem", super().create_fs(**kwargs))
        # Failed default credentials cannot authenticate even public-container reads.
        if (
            kwargs.get("anon") is None
            and "AZURE_STORAGE_ANON" not in os.environ
            and isinstance(getattr(fs, "sync_credential", None), DefaultAzureCredential)
            and _credentials_unavailable(fs)
        ):
            fs = cast(
                "AzureBlobFileSystem", super().create_fs(**kwargs | {"anon": True})
            )
        return fs

    @classmethod
    def bucket_status(cls, name: str, **kwargs) -> BucketStatus:
        # Step 1: Anonymous probe — uses BlobServiceClient directly (not adlfs)
        # to avoid picking up credentials from environment variables like
        # AZURE_STORAGE_CONNECTION_STRING.
        account_name = kwargs.get("account_name")
        if account_name:
            try:
                url = f"https://{account_name}.blob.core.windows.net"
                anon_client = BlobServiceClient(account_url=url)
                anon_client.get_container_client(name).get_container_properties()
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
                if e.status_code not in (401, 403):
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
