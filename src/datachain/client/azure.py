import asyncio
import errno
import inspect
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from email.utils import parsedate_to_datetime
from tempfile import SpooledTemporaryFile
from typing import TYPE_CHECKING, Any, BinaryIO
from urllib.parse import unquote
from xml.etree.ElementTree import Element

from adlfs import AzureBlobFileSystem
from azure.core import MatchConditions
from azure.core.exceptions import (
    ClientAuthenticationError,
    HttpResponseError,
    IncompleteReadError,
    ResourceExistsError,
    ResourceNotFoundError,
    ServiceRequestError,
    ServiceResponseError,
)
from azure.storage.blob import BlobServiceClient
from azure.storage.blob._shared.response_handlers import process_storage_error
from fsspec.asyn import get_loop, sync

from datachain.lib.file import File, FileRow

from .fsspec import BucketStatus, RangeListedClient
from .ranges import Keep, Page, utf16_units

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from datachain.client.writeconfig import WriteConfig

# Streams larger than this spill to disk while being buffered for upload_blob;
# smaller ones stay in memory.
_SPOOL_MAX_SIZE = 128 * 1024 * 1024
# Copy chunk size when spooling a source stream, matching the fsspec upload path.
_COPY_BUFFER_SIZE = 8 * 1024 * 1024
_STREAM_READ_RETRIES = 3
_STREAM_RETRY_DELAY = 0.5
_STREAM_RETRY_ERRORS = (IncompleteReadError, ServiceResponseError, ServiceRequestError)


class _StreamReadError(Exception):
    pass


class _AzureWriteBuffer(SpooledTemporaryFile):
    """Spooled buffer for a metadata-carrying ``File.open`` write to Azure.

    ``upload_blob`` needs the payload up front, so a ``open("wb", content_type=…)``
    write is buffered and uploaded on close. It spills to disk beyond
    ``_SPOOL_MAX_SIZE`` so large writes don't sit in memory; the resulting version
    is exposed on ``version_id``.
    """

    version_id: str | None = None


async def _close_response(response: Any) -> None:
    close = getattr(response, "close", None)
    if close is None:
        internal = getattr(response, "internal_response", None)
        close = getattr(internal, "close", None) if internal is not None else None
    if close is not None:
        result = close()
        if inspect.isawaitable(result):
            await result


class AzureClient(RangeListedClient):
    FS_CLASS = AzureBlobFileSystem
    PREFIX = "az://"
    protocol = "az"
    LIST_PAGE_SIZE = 5000
    # Page and append blobs can be changed without a new version id, so the same
    # version id can name different bytes.
    PINNED_VERSION_IS_IMMUTABLE = False
    READS_CHECKED = True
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

        # Step 2: Authenticated probe.
        try:
            auth_fs = cls.create_fs(**kwargs)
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
    ) -> None:
        if version_id:
            # adlfs._get_file() only reads version_id from split_path(rpath);
            # it does not accept version_id as a kwarg.  Embed it in the path
            # so split_path can recover it on the adlfs side.
            lpath = f"{lpath}?versionid={version_id}"
        await self.fs._get_file(lpath, rpath, callback=callback)

    def _open_remote(self, file: File, block_size: int | None = None) -> BinaryIO:
        kwargs = self._block_size_kwargs(block_size)
        # adlfs._open ignores default_cache_type and uses blocksize + readahead.
        if kwargs.get("block_size") is None:
            kwargs["block_size"] = self.fs.blocksize
        kwargs.setdefault("cache_type", "readahead")
        return self._checked_file(file, **kwargs) or super()._open_remote(
            file, block_size
        )

    async def _checked_fetch(self, file: File, sized: bool):
        fs = self.fs
        # Every Azure read checks the etag (PINNED_VERSION_IS_IMMUTABLE is False).
        if not self._strong_etag(file):
            return None
        sc = fs.service_client
        if (
            sc is None
            or getattr(sc, "require_encryption", False)
            or getattr(sc, "key_encryption_key", None) is not None
            or getattr(sc, "key_resolver_function", None) is not None
        ):
            return None
        container, blob = self.split_url(file.get_fs_path())
        base, sep, raw_version = blob.partition("?versionid=")
        if sep and fs.version_aware and raw_version:
            blob, path_version = base, unquote(raw_version)
        else:
            path_version = None
        if not container or not blob:
            return None
        if path_version and file.version and path_version != file.version:
            return None
        version = file.version or path_version or None
        if version and not fs.version_aware:
            return None
        if_match = f'"{file.etag}"'
        timeout_kwargs = dict(getattr(fs, "_timeout_kwargs", None) or {})

        async def fetch(start: int, end: int | None) -> bytes | None:
            asked = file.version or version or None
            try:
                async with sc.get_blob_client(container, blob) as bc:
                    if start == end:
                        found = await self._head_unchanged(
                            bc, file, sized, asked, if_match, timeout_kwargs
                        )
                        self._read_on_from(file, sized, found)
                        return b""
                    return await self._checked_get(
                        bc, file, sized, start, end, asked, if_match, timeout_kwargs
                    )
            except ResourceNotFoundError as e:
                raise FileNotFoundError(
                    errno.ENOENT, os.strerror(errno.ENOENT), file.get_fs_path()
                ) from e
            except HttpResponseError as e:
                if e.status_code == 412:
                    etag = self.format_etag(file.etag)
                    raise self._changed(file, f"etag was {etag}, now another") from e
                if e.status_code == 416:
                    raise self._past_the_end(file, start) from e
                raise

        return fetch

    async def _checked_get(
        self,
        bc: Any,
        file: File,
        sized: bool,
        start: int,
        end: int | None,
        asked: str | None,
        if_match: str,
        timeout_kwargs: dict[str, Any],
    ) -> bytes | None:
        for attempt in range(1, _STREAM_READ_RETRIES + 1):
            try:
                return await self._checked_get_once(
                    bc, file, sized, start, end, asked, if_match, timeout_kwargs
                )
            except _StreamReadError as exc:
                if attempt == _STREAM_READ_RETRIES:
                    assert exc.__cause__ is not None
                    raise exc.__cause__ from None
                await asyncio.sleep(_STREAM_RETRY_DELAY * attempt)
        return None  # pragma: no cover

    async def _checked_get_once(
        self,
        bc: Any,
        file: File,
        sized: bool,
        start: int,
        end: int | None,
        asked: str | None,
        if_match: str,
        timeout_kwargs: dict[str, Any],
    ) -> bytes | None:
        byte_range = None if end is None else f"bytes={start}-{end - 1}"
        try:
            response, stream = await bc._client.blob.download(
                version_id=asked,
                range=byte_range,
                headers={"If-Match": if_match},
                # Read raw stored bytes so they match File.size and ranges work.
                decompress=False,
                cls=lambda pipeline_response, body, _: (
                    pipeline_response.http_response,
                    body,
                ),
                **timeout_kwargs,
            )
        except HttpResponseError as e:
            process_storage_error(e)
        try:
            headers = response.headers
            found = headers.get("x-ms-version-id")
            if found and asked and found != asked:
                span = "all" if end is None else f"bytes {start}-{end - 1}"
                raise OSError(
                    f"{file.source}/{file.path}: unexpected response to a read of "
                    f"{span} (status {response.status_code}, "
                    f"Content-Range {headers.get('Content-Range')!r}, "
                    f"Content-Length {headers.get('Content-Length')!r}, "
                    f"version {found!r})"
                )
            raw = headers.get("ETag") or ""
            strong = bool(raw.strip('"')) and not raw.startswith("W/")
            etag = raw.strip('"') if strong else ""

            async def read_body() -> bytes:
                try:
                    return b"".join([chunk async for chunk in stream])
                except _STREAM_RETRY_ERRORS as e:
                    raise _StreamReadError from e

            read: Callable[[], Awaitable[bytes]] = read_body
            # A HEAD checks a no-ETag GET only when the version isn't unconfirmed.
            if not strong and (not asked or found):

                async def read_then_head() -> bytes:
                    body = await read_body()
                    await _close_response(response)
                    head_version = asked or (found if self.fs.version_aware else None)
                    await self._head_unchanged(
                        bc,
                        file,
                        sized,
                        head_version,
                        if_match,
                        timeout_kwargs,
                    )
                    return body

                read, etag = read_then_head, file.etag
            data = await self._checked_body(
                file,
                sized,
                start,
                end,
                read,
                response.status_code,
                headers.get("Content-Range"),
                headers.get("Content-Length"),
                etag,
                found,
            )
        finally:
            await _close_response(response)
        if data is not None:
            self._read_on_from(file, sized, found)
        return data

    def _read_on_from(self, file: File, sized: bool, found: str | None) -> None:
        if sized and found and self.fs.version_aware and not file.version:
            file.version = found

    async def _head_unchanged(
        self,
        bc: Any,
        file: File,
        sized: bool,
        asked: str | None,
        if_match: str,
        timeout_kwargs: dict[str, Any],
    ) -> str | None:
        props = await bc.get_blob_properties(
            version_id=asked,
            etag=if_match,
            match_condition=MatchConditions.IfNotModified,
            **timeout_kwargs,
        )
        found = getattr(props, "version_id", None)
        if found and asked and found != asked:
            raise OSError(
                f"{file.source}/{file.path}: unexpected response to a HEAD "
                f"(version {found!r})"
            )
        raw = getattr(props, "etag", None) or ""
        self._check_etag(file, "" if raw.startswith("W/") else raw.strip('"'))
        if sized and (size := getattr(props, "size", None)) != file.size:
            raise self._changed(file, f"size was {file.size}, now {size}")
        return found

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
        kwargs = {"start_from": start_after} if start_after and token is None else {}
        include = ["metadata", "versions"] if self._is_version_aware() else ["metadata"]
        async with self.fs.service_client.get_container_client(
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
