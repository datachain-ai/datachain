import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, BinaryIO, ClassVar, cast
from urllib.parse import quote, urlparse

from fsspec.implementations.http import HTTPFileSystem

from datachain.dataset import StorageURI
from datachain.lib.file import File

from .fsspec import Client

if TYPE_CHECKING:
    from datachain.cache import Cache


class HTTPClient(Client):
    FS_CLASS = HTTPFileSystem
    PREFIX: ClassVar[str] = "http://"
    protocol: ClassVar[str] = "http"

    @classmethod
    def create_fs(cls, **kwargs) -> HTTPFileSystem:
        # Configure HTTPFileSystem options
        kwargs.setdefault("simple_links", True)
        kwargs.setdefault("same_scheme", True)
        kwargs.setdefault("cache_type", "bytes")

        kwargs.pop("version_aware", None)

        fs = cls.FS_CLASS(**kwargs)
        fs.invalidate_cache()
        return cast("HTTPFileSystem", fs)

    def __init__(self, name: str, fs_kwargs: dict[str, Any], cache: "Cache") -> None:
        # The name is the URL without its scheme, empty when paths start with the host.
        super().__init__(name.removeprefix(self.PREFIX), fs_kwargs, cache)

    @classmethod
    def split_url(cls, url: str) -> tuple[str, str]:
        """Split HTTP/HTTPS URL into domain (bucket equivalent) and path."""
        parsed = urlparse(url)
        domain = parsed.netloc
        path = parsed.path.lstrip("/")

        if parsed.query:
            path += f"?{parsed.query}"
        if parsed.fragment:
            path += f"#{parsed.fragment}"

        return domain, path

    @classmethod
    def storage_uri(cls, storage_name: str) -> "StorageURI":
        if not storage_name.startswith(("http://", "https://")):
            return StorageURI(f"{cls.PREFIX}{storage_name}")
        return StorageURI(storage_name)

    @classmethod
    def is_root_url(cls, url: str) -> bool:
        parsed = urlparse(url)
        return parsed.path in ("", "/") and not parsed.query and not parsed.fragment

    def get_uri(self, rel_path: str) -> str:
        base_url: str = self.uri
        if not self.name:
            host = re.split(r"[/?#]", rel_path, maxsplit=1)[0]
            base_url += host
            rel_path = rel_path[len(host) :]

        if rel_path:
            # `rel_path` may include query/fragment (see split_url). Only
            # percent-encode the path portion; keep query/fragment intact.
            path_part = rel_path
            query_part = ""
            fragment_part = ""
            if "#" in path_part:
                path_part, fragment_part = path_part.split("#", 1)
                fragment_part = f"#{fragment_part}"
            if "?" in path_part:
                path_part, query_part = path_part.split("?", 1)
                query_part = f"?{query_part}"

            # Keep valid path characters as File.read() sends them; encode the rest.
            path_part = quote(path_part, safe="/%:@!$&'()*+,;=")
            rel_path = f"{path_part}{query_part}{fragment_part}"

            if (
                self.name
                and not base_url.endswith("/")
                and not rel_path.startswith("/")
            ):
                base_url += "/"
            full_url = base_url + rel_path
        else:
            full_url = base_url

        return full_url

    def url(
        self,
        path: str,
        expires: int = 3600,
        version_id: str | None = None,
        **kwargs,
    ) -> str:
        """
        Generate URL for the given path.
        Note: HTTP URLs don't support signed/expiring URLs.
        """
        return self.get_uri(path)

    def info_to_file(self, v: dict[str, Any], path: str) -> File:
        etag = v.get("ETag", "").strip('"')
        last_modified = v.get("last_modified")
        if last_modified:
            if isinstance(last_modified, str):
                try:
                    from email.utils import parsedate_to_datetime

                    last_modified = parsedate_to_datetime(last_modified)
                except (ValueError, TypeError):
                    last_modified = datetime.now(UTC)
            elif isinstance(last_modified, (int, float)):
                last_modified = datetime.fromtimestamp(last_modified, UTC)
        else:
            last_modified = datetime.now(UTC)

        return File(
            source=self.uri,
            path=path,
            size=v.get("size", 0),
            etag=etag,
            version="",
            is_latest=True,
            last_modified=last_modified,
        )

    def upload(
        self,
        data: bytes | bytearray | memoryview | BinaryIO,
        path: str,
        *,
        write_config=None,
    ) -> "File":
        raise NotImplementedError(
            "HTTP/HTTPS client is read-only. Upload operations are not supported."
        )

    def get_file_info(self, path: str, version_id: str | None = None) -> "File":
        self.validate_file_path(path)
        info = self.fs.info(self.get_uri(path))
        return self.info_to_file(info, path)

    def _open_remote(self, file: File, block_size: int | None = None) -> BinaryIO:
        # block_size is ignored: servers without range support fail on small
        # blocks
        return super()._open_remote(file)

    async def get_file(self, lpath, rpath, callback, version_id: str | None = None):
        return await self.fs._get_file(lpath, rpath, callback=callback)

    async def _fetch_dir(self, prefix: str, pbar, result_queue) -> set[str]:
        full_url = self.get_uri(prefix)
        raise NotImplementedError(f"Cannot download file from {full_url}")


class HTTPSClient(HTTPClient):
    protocol = "https"
    PREFIX = "https://"
