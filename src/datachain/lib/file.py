import errno
import hashlib
import io
import logging
import os
import posixpath
import re
import stat
import weakref
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping, MutableMapping, Sequence
from contextlib import contextmanager
from datetime import datetime
from functools import partial
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, ClassVar, Literal, NamedTuple
from urllib.parse import urlparse

from fsspec import Callback
from fsspec.callbacks import DEFAULT_CALLBACK
from fsspec.utils import stringify_path
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

import datachain.sql  # noqa: F401
from datachain import json
from datachain.client import fileslice
from datachain.client.writeconfig import WriteConfig
from datachain.fs.utils import path_to_fsspec_uri
from datachain.lib.data_model import (
    DataModel,
    annotation_contains_type,
    inherited_added_fields,
)
from datachain.lib.file_export import (
    CONTENT_DIGEST_CHUNK_SIZE,  # noqa: F401
    EXPORT_FILES_MAX_THREADS,  # noqa: F401
    ExportPlacement,
    FileExporter,  # noqa: F401
    _check_existing_local_obstructions,
    _check_parent_within_output,
    _replace_symlink_atomic,
    _sha256_copy,
    _symlink_depends_on,
    _write_local_plain,
)
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.utils import DataChainError, rebase_path
from datachain.sql.types import JSON, Boolean, DateTime, Int, String
from datachain.utils import TIME_ZERO, parent_path

if TYPE_CHECKING:
    from typing import BinaryIO, Self

    from numpy import ndarray

    from datachain.catalog import Catalog
    from datachain.client.fsspec import Client
    from datachain.lib.tree_file import TreeFile
    from datachain.query.session import Session

sha256 = partial(hashlib.sha256, usedforsecurity=False)

logger = logging.getLogger("datachain")

_SOURCE_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


_FILE_STATE = {
    "_catalog": None,
    "_caching_enabled": False,
    "_download_cb": DEFAULT_CALLBACK,
    "_fs_path_cache": None,
}


FileType = Literal["binary", "text", "image", "video", "audio"]
PARTIAL_READ_BLOCK_SIZE = 1024 * 1024
TAR_READ_BLOCK_SIZE = 5 * 1024 * 1024


class _UnsetType:
    """Sentinel type for omitted optional arguments."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "<UNSET>"


_UNSET = _UnsetType()


class VFileError(DataChainError):
    def __init__(self, message: str, source: str, path: str, vtype: str = ""):
        self.message = message
        self.source = source
        self.path = path
        self.vtype = vtype

        type_ = f" of vtype '{vtype}'" if vtype else ""
        super().__init__(f"Error in v-file '{source}/{path}'{type_}: {message}")

    def __reduce__(self):
        return self.__class__, (self.message, self.source, self.path, self.vtype)


class FileError(DataChainError):
    def __init__(self, message: str, source: str, path: str):
        self.message = message
        self.source = source
        self.path = path
        super().__init__(f"Error in file '{source}/{path}': {message}")

    def __reduce__(self):
        return self.__class__, (self.message, self.source, self.path)


class FileChangedError(FileError, FileNotFoundError):
    """Raised when a file in storage changed since the dataset recorded it."""

    _DEFAULT_HINT = (
        "Re-run the original dc.read_storage(...) call "
        "with update=True to refresh the listing."
    )

    def __init__(
        self,
        source: str,
        path: str,
        change: str,
        hint: str | None = None,
    ):
        self.change = change
        self.hint = self._DEFAULT_HINT if hint is None else hint
        msg = f"{source}/{path} changed in storage since it was recorded ({change})."
        if self.hint:
            msg = f"{msg} {self.hint}"
        self.message = msg
        self.source = source
        self.path = path
        FileNotFoundError.__init__(self, msg)

    def __reduce__(self):
        return self.__class__, (self.source, self.path, self.change, self.hint)


class VFile(ABC):
    supports_partial_read: ClassVar[bool] = False

    @classmethod
    @abstractmethod
    def get_vtype(cls) -> str:
        pass

    @classmethod
    @abstractmethod
    def open(cls, file: "File", location: list[dict], block_size: int | None = None):
        pass

    @classmethod
    def parent(cls, file: "File", location: list[dict]) -> "File":
        if not isinstance(location, list) or not location:
            raise VFileError(
                "'location' must be a non-empty list of JSONs",
                file.source,
                file.path,
            )
        if len(location) > 1:
            raise VFileError(
                "multiple 'location's are not supported yet", file.source, file.path
            )

        loc = location[0]

        if not isinstance(loc, dict) or not isinstance(
            parent := loc.get("parent"), dict
        ):
            raise VFileError("'parent' is not specified", file.source, file.path)

        try:
            parent_file = File(**parent)
        except (TypeError, ValidationError) as exc:
            raise VFileError(
                "invalid 'parent' metadata", file.source, file.path
            ) from exc
        parent_file._set_stream(
            file._catalog,
            caching_enabled=file._caching_enabled,
            download_cb=file._download_cb,
        )

        return parent_file


class TarVFile(VFile):
    """Virtual file model for files extracted from tar archives."""

    @classmethod
    def get_vtype(cls) -> str:
        return "tar"

    @classmethod
    def open(cls, file: "File", location: list[dict], block_size: int | None = None):
        """Stream file from tar archive based on location in archive.

        Reads always consult the cache (hit → local, miss → remote stream);
        ``_caching_enabled`` only governs whether a miss is also persisted.
        Read-ahead defaults to 5 MiB, capped at the member size.
        Explicit ``block_size`` values are forwarded unchanged.
        HTTP(S) clients ignore it, except for exact reads (``block_size=0``).
        """
        tar_file = cls.parent(file, location)

        loc = location[0]

        if (offset := loc.get("offset", None)) is None:
            raise VFileError("'offset' is not specified", file.source, file.path)

        if (size := loc.get("size", None)) is None:
            raise VFileError("'size' is not specified", file.source, file.path)

        client = file._catalog.get_client(tar_file.source)
        if block_size is None:
            block_size = min(size, TAR_READ_BLOCK_SIZE)
        fd = client.open_object(tar_file, use_cache=True, block_size=block_size)
        return fileslice.FileSlice(fd, offset, size, file.name)


class ZipVFile(VFile):
    """Virtual file reader for members inside a ZIP archive.

    Reads each member using byte ranges without downloading the whole archive
    (skips full-archive prefetch). Supports STORE, DEFLATE, BZIP2, LZMA, and
    ZSTD (requires `zstandard`). Encrypted, patched, and nested ZIP archives
    are not supported.

    Use `datachain.lib.zip.process_zip` with `.settings(prefetch=0)` in a
    `gen()` step to create virtual `File` rows for members of a ZIP archive.
    """

    supports_partial_read: ClassVar[bool] = True

    @classmethod
    def get_vtype(cls) -> str:
        return "zip"

    @classmethod
    def open(cls, file: "File", location: list[dict], block_size: int | None = None):
        """Open a ZIP member by byte range without re-reading the central directory."""
        from datachain.lib.zip import open_zip_member

        return open_zip_member(cls.parent(file, location), location[0], block_size)


class VFileRegistry:
    _vtype_readers: ClassVar[dict[str, type["VFile"]]] = {
        "tar": TarVFile,
        "zip": ZipVFile,
    }

    @classmethod
    def register(cls, reader: type["VFile"]):
        cls._vtype_readers[reader.get_vtype()] = reader

    @classmethod
    def _get_reader(cls, file: "File", location: list[dict]):
        if (
            not isinstance(location, list)
            or len(location) == 0
            or not isinstance(location[0], dict)
        ):
            raise VFileError(
                "'location' must be a non-empty list of JSONs",
                file.source,
                file.path,
            )

        vtype = location[0].get("vtype", "")
        if not isinstance(vtype, str) or not vtype:
            raise VFileError("vtype is not specified", file.source, file.path)

        reader = cls._vtype_readers.get(vtype, None)
        if not reader:
            raise VFileError(
                "reader not registered", file.source, file.path, vtype=vtype
            )

        return reader

    @classmethod
    def open(cls, file: "File", location: list[dict], block_size: int | None = None):
        reader = cls._get_reader(file, location)
        return reader.open(file, location, block_size=block_size)

    @classmethod
    def parent(cls, file: "File", location: list[dict]) -> "File":
        reader = cls._get_reader(file, location)
        return reader.parent(file, location)


class File(DataModel):
    """
    `DataModel` for reading binary files.

    Attributes:
        source (str): The source of the file (e.g., 's3://bucket-name/').
        path (str): The path to the file (e.g., 'path/to/file.txt').
        size (int): The size of the file in bytes. Defaults to 0.
        version (str): The version of the file. Defaults to an empty string.
        etag (str): The ETag of the file. Defaults to an empty string.
        is_latest (bool): Whether the file is the latest version. Defaults to `True`.
        last_modified (datetime): The last modified timestamp of the file.
            Defaults to Unix epoch (`1970-01-01T00:00:00`).
        location (dict | list[dict], optional): The location of the file.
            Defaults to `None`.
        md5 (str): Hex-encoded MD5 of the file content, when provided by the
            storage backend (GCS). Defaults to an empty string.
        is_deleted (bool): True for a row for a deleted object of
            ``read_storage(versions="all")``. Defaults to `False`.
    """

    source: str = Field(default="")
    path: str
    size: int = Field(default=0)
    version: str = Field(default="")
    etag: str = Field(default="")
    is_latest: bool = Field(default=True)
    last_modified: datetime = Field(default=TIME_ZERO)
    location: dict | list[dict] | None = Field(default=None)
    md5: str = Field(default="")
    is_deleted: bool = Field(default=False)

    # fields added after the first eight, with what older datasets read as
    _ADDED_COLUMNS: ClassVar[dict[str, Any]] = {"md5": "", "is_deleted": False}
    _LEGACY_SERIALIZED_FIELDS: ClassVar[frozenset[str]] = frozenset({"vtype"})
    _is_file_model: ClassVar[bool] = True

    def _has_inherited_md5(self) -> bool:
        return (
            type(self)._inherits_added_field("md5")
            and isinstance(self.md5, str)
            and bool(self.md5)
        )

    def _is_deleted_object(self) -> bool:
        return (
            type(self)._inherits_added_field("is_deleted") and self.is_deleted is True
        )

    def __setstate__(self, state: dict[Any, Any]) -> None:
        super().__setstate__(state)
        for field, default in File._ADDED_COLUMNS.items():
            if field not in self.__dict__ and type(self)._inherits_added_field(field):
                self.__dict__[field] = default

    _datachain_column_types: ClassVar[dict[str, Any]] = {
        "source": String,
        "path": String,
        "size": Int,
        "version": String,
        "etag": String,
        "is_latest": Boolean,
        "last_modified": DateTime,
        "location": JSON,
        "md5": String,
        "is_deleted": Boolean,
    }
    _hidden_fields: ClassVar[list[str]] = [
        "source",
        "version",
        "etag",
        "is_latest",
        "last_modified",
        "location",
        "md5",
        "is_deleted",
    ]

    _unique_id_keys: ClassVar[list[str]] = [
        "source",
        "path",
        "size",
        "etag",
        "version",
        "is_latest",
        "location",
        "last_modified",
    ]

    # Allowed kwargs we forward to TextIOWrapper
    _TEXT_WRAPPER_ALLOWED: ClassVar[tuple[str, ...]] = (
        "encoding",
        "errors",
        "newline",
        "line_buffering",
        "write_through",
    )

    @staticmethod
    def _validate_dict(
        v: str | dict | list[dict] | None,
    ) -> str | dict | list[dict] | None:
        if v is None or v == "":
            return None
        if isinstance(v, str):
            try:
                return json.loads(v)
            except Exception as e:  # noqa: BLE001
                raise ValueError(
                    f"Unable to convert string '{v}' to dict for File feature: {e}"
                ) from None
        return v

    # Workaround for empty JSONs converted to empty strings in some DBs.
    @field_validator("location", mode="before")
    @classmethod
    def validate_location(cls, v):
        return File._validate_dict(v)

    @model_validator(mode="after")
    def _normalize_path(self) -> "File":
        # On Windows, local paths may contain backslash separators from
        # os.path.join / Path objects. Normalize them to forward slashes so
        # PurePosixPath-based helpers (.name, .parent, …) work correctly.
        # Cloud object keys are left untouched - a literal backslash is a
        # valid character in S3/GCS keys and must not be silently replaced.
        if (
            os.name == "nt"
            and "\\" in self.path
            and (not self.source or self.source.startswith("file://"))
        ):
            self.path = self.path.replace("\\", "/")
        return self

    @field_validator("source")
    @classmethod
    def validate_source(cls, source: str) -> str:
        # Allow empty source for intermediate/placeholder objects, but when set
        # require an explicit scheme to avoid ambiguous handling.
        if source and not _SOURCE_SCHEME_RE.match(source):
            raise ValueError(
                "File.source must start with a URI scheme (e.g. file://, s3://), "
                f"got: {source!r}"
            )
        return source

    def model_dump_custom(self):
        res = self.model_dump()
        res["last_modified"] = str(res["last_modified"])
        return res

    @classmethod
    def _from_row(cls, row: "FileRow", catalog: "Catalog") -> "Self":
        """Construct a File directly from a validated FileRow without Pydantic."""
        path = row.path
        if (
            os.name == "nt"
            and "\\" in path
            and (not row.source or row.source.startswith("file://"))
        ):
            path = path.replace("\\", "/")
        if (
            cls in (File, TextFile, ImageFile, VideoFile, AudioFile)
            and not isinstance(row.location, str)
            and (not row.source or _SOURCE_SCHEME_RE.match(row.source))
        ):
            obj = cls.model_construct(
                _fields_set=set(_FILE_ROW_FIELDS_SET),
                source=row.source,
                path=path,
                size=row.size,
                version=row.version,
                etag=row.etag,
                is_latest=row.is_latest,
                last_modified=row.last_modified,
                location=row.location,
                md5=row.md5,
                is_deleted=row.is_deleted,
            )
            obj.__dict__.update(_FILE_STATE)
            obj.__dict__["_catalog"] = catalog
            return obj
        file = cls(**row._asdict())
        file._set_stream(catalog)
        return file

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Annotations only: in the class body the pydantic mypy plugin would take
        # them for fields.
        self._caching_enabled: bool
        self._download_cb: Callback
        self._fs_path_cache: tuple[str, str, str] | None
        # The runtime state, set in one __dict__ update: pydantic's __setattr__ per
        # attribute is slow when millions of Files are built. A subclass that
        # declares them as private attributes needs pydantic's setattr instead.
        if _FILE_STATE.keys() & self.__private_attributes__.keys():
            for name, value in _FILE_STATE.items():
                setattr(self, name, value)
        else:
            self.__dict__.update(_FILE_STATE)

    def __getstate__(self):
        state = super().__getstate__()
        # Exclude _catalog from pickling - it contains SQLAlchemy engine and other
        # non-picklable objects. The catalog will be re-set by _set_stream() on the
        # worker side when needed.
        state["__dict__"] = state["__dict__"].copy()
        state["__dict__"]["_catalog"] = None
        return state

    def as_text_file(self) -> "TextFile":
        """Convert the file to a `TextFile` object."""
        if isinstance(self, TextFile):
            return self
        file = TextFile(**self.model_dump())
        file._set_stream(self._catalog, caching_enabled=self._caching_enabled)
        return file

    def as_image_file(self) -> "ImageFile":
        """Convert the file to a `ImageFile` object."""
        if isinstance(self, ImageFile):
            return self
        file = ImageFile(**self.model_dump())
        file._set_stream(self._catalog, caching_enabled=self._caching_enabled)
        return file

    def as_video_file(self) -> "VideoFile":
        """Convert the file to a `VideoFile` object."""
        if isinstance(self, VideoFile):
            return self
        file = VideoFile(**self.model_dump())
        file._set_stream(self._catalog, caching_enabled=self._caching_enabled)
        return file

    def as_audio_file(self) -> "AudioFile":
        """Convert the file to a `AudioFile` object."""
        if isinstance(self, AudioFile):
            return self
        file = AudioFile(**self.model_dump())
        file._set_stream(self._catalog, caching_enabled=self._caching_enabled)
        return file

    def as_tree_file(
        self,
        relpath: str,
        *,
        mode: int | _UnsetType | None = _UNSET,
        digest: str | _UnsetType | None = _UNSET,
    ) -> "TreeFile":
        """Convert this file to a `TreeFile`.

        When called on an existing `TreeFile`, omitting `mode` or `digest`
        preserves its current value; pass `None` explicitly to clear it.

        Args:
            relpath: Relative path inside an exported directory tree.
            mode: Optional POSIX file mode (e.g. `0o755`, `0o644`).
            digest: Optional `"sha256:<64 hex chars>"` content digest.
        """
        from datachain.lib.tree_file import TreeFile

        data = {
            k: (
                File._ADDED_COLUMNS[k]
                if k in File._ADDED_COLUMNS and not type(self)._inherits_added_field(k)
                else getattr(self, k)
            )
            for k in File.model_fields
        }
        file = TreeFile(
            **data,
            relpath=relpath,
            mode=None if isinstance(mode, _UnsetType) else mode,
            digest=None if isinstance(digest, _UnsetType) else digest,
        )
        file._set_stream(
            self._catalog,
            caching_enabled=self._caching_enabled,
            download_cb=self._download_cb,
        )
        return file

    @classmethod
    def upload(
        cls,
        data: bytes,
        path: str | os.PathLike[str],
        catalog: "Catalog | None" = None,
        *,
        content_type: str | None = None,
        content_disposition: str | None = None,
        cache_control: str | None = None,
        content_encoding: str | None = None,
        metadata: dict[str, str] | None = None,
        write_options: dict[str, Any] | None = None,
    ) -> "Self":
        """Upload bytes to a storage path and return a File pointing to it.

        Args:
            data: The raw bytes to upload.
            path: Destination path (local or remote, e.g. ``s3://bucket/file.txt``).
            catalog: Optional catalog instance. If None, the current session
                catalog is used.
            content_type: ``Content-Type`` to set on the object.
            content_disposition: ``Content-Disposition`` to set on the object.
            cache_control: ``Cache-Control`` to set on the object.
            content_encoding: ``Content-Encoding`` to set on the object.
            metadata: Custom key/value metadata to attach to the object.
            write_options: Raw, backend-native write kwargs merged after the
                normalized fields; forwarded on S3 only (e.g.
                ``{"ACL": "public-read"}``) and rejected on GCS/Azure.

        The normalized metadata fields are mapped to each backend's native
        parameters and ignored by the local filesystem.

        Returns:
            File: A new File object with metadata populated from the upload.

        Example:
            ```py
            file = File.upload(b"hello world", "s3://bucket/hello.txt")
            file = File.upload(
                pdf_bytes,
                "s3://bucket/report.pdf",
                content_type="application/pdf",
                content_disposition='attachment; filename="report.pdf"',
            )
            ```

        Note:
            To write data as a stream, use `File.at` with `open` instead:
            ```py
            file = File.at("s3://bucket/output.txt")
            with file.open("wb") as f:
                f.write(b"hello world")
            ```
        """
        if catalog is None:
            from datachain.query.session import Session

            catalog = Session.get().catalog
        from datachain.client.fsspec import Client

        path_str = stringify_path(path)

        client_cls = Client.get_implementation(path_str)
        source, rel_path = client_cls.split_url(path_str)

        client = catalog.get_client(client_cls.storage_uri(source))
        file = client.upload(
            data,
            rel_path,
            write_config=WriteConfig(
                content_type=content_type,
                content_disposition=content_disposition,
                cache_control=cache_control,
                content_encoding=content_encoding,
                metadata=metadata,
                write_options=write_options,
            ),
        )
        if not isinstance(file, cls):
            file = cls(**file.model_dump())
        file._set_stream(catalog)
        return file

    @classmethod
    def at(
        cls, uri: str | os.PathLike[str], session: "Session | None" = None
    ) -> "Self":
        """Construct a File from a full URI in one call.

        Args:
            uri: Full URI or path to the file
                (e.g. ``s3://bucket/path/to/file.png`` or ``/local/path``).
            session: Optional session instance. If None, the current session is used.

        Returns:
            File: A new File object pointing to the given URI.

        Example:
            ```py
            file = File.at("s3://bucket/path/to/output.png")
            with file.open("wb") as f: ...
            ```
        """
        from datachain.client.fsspec import Client
        from datachain.query.session import Session

        if session is None:
            session = Session.get()
        catalog = session.catalog
        uri_str = stringify_path(uri)
        if uri_str.endswith(("/", os.sep)):
            raise ValueError(
                f"File.at directory URL/path given (trailing slash), got: {uri_str}"
            )
        client_cls = Client.get_implementation(uri_str)
        source, rel_path = client_cls.split_url(uri_str)
        source_uri = client_cls.storage_uri(source)
        file = cls(source=source_uri, path=rel_path)
        file._set_stream(catalog)
        return file

    @property
    def name(self) -> str:
        """The file name extracted from the path.

        Example:
            ```py
            file = File(source="s3://bucket", path="data/subdir/image.jpg")
            file.name  # 'image.jpg'
            ```
        """
        return PurePosixPath(self.path).name

    @property
    def parent(self) -> str:
        """The parent directory of the file, extracted from the path.

        Example:
            ```py
            file = File(source="s3://bucket", path="data/subdir/image.jpg")
            file.parent  # 'data/subdir'
            ```
        """
        return parent_path(self.path) if "/" in self.path else "."

    def _raise_if_deleted(self) -> None:
        if self._is_deleted_object():
            raise FileError("object was deleted", self.source, self.path)

    @contextmanager
    def open(
        self,
        mode: str = "rb",
        *,
        client_config: dict[str, Any] | None = None,
        content_type: str | None = None,
        content_disposition: str | None = None,
        cache_control: str | None = None,
        content_encoding: str | None = None,
        metadata: dict[str, str] | None = None,
        write_options: dict[str, Any] | None = None,
        block_size: int | None = None,
        **open_kwargs,
    ) -> Iterator[Any]:
        """Open the file and return a file-like object.

        Supports both read ("rb", "r") and write modes (e.g. "wb", "w", "ab").
        When opened in a write mode, metadata is refreshed after closing.

        Reads always consult the cache (hit → local, miss → remote stream);
        ``_caching_enabled`` only governs whether a miss is also persisted.

        In write modes, ``content_type``, ``content_disposition``,
        ``cache_control``, ``content_encoding``, ``metadata`` and the raw
        ``write_options`` escape hatch set object metadata on the written
        object (mapped per backend, ignored on the local filesystem).

        ``block_size`` sets the read-ahead block for uncached remote reads (0
        turns read-ahead off), and the upload part size for writes. HTTP(S)
        reads honor zero for exact ranges and otherwise use backend defaults.
        """
        writing = any(ch in mode for ch in "wax+")

        write_cfg = WriteConfig(
            content_type=content_type,
            content_disposition=content_disposition,
            cache_control=cache_control,
            content_encoding=content_encoding,
            metadata=metadata,
            write_options=write_options,
        )
        if not writing and not write_cfg.is_empty():
            raise ValueError("write metadata options are only valid in write modes")

        self._raise_if_deleted()
        if self.location and writing:
            raise VFileError(
                "Writing to virtual file is not supported",
                self.source,
                self.path,
            )

        if self._catalog is None:
            raise RuntimeError("Cannot open file: catalog is not set")

        base_cfg = self._catalog.client_config_for(self.source)
        merged_cfg = {**base_cfg, **(client_config or {})}
        client: Client = self._catalog.get_client(self.source, client_config=merged_cfg)

        if not writing:
            with self._open_read(client=client, block_size=block_size) as f:
                with self._wrap_text(f, mode, open_kwargs=open_kwargs) as wrapped:
                    yield wrapped
            return

        # write path
        full_path = self.get_fs_path()
        fs_mode = mode if "b" in mode else mode.replace("t", "", 1) + "b"
        binary_kwargs = {
            k: v for k, v in open_kwargs.items() if k not in self._TEXT_WRAPPER_ALLOWED
        }
        if block_size is not None:
            binary_kwargs["block_size"] = block_size
        with client.open_for_write(
            full_path, fs_mode, write_cfg, binary_kwargs
        ) as raw_handle:
            self._on_write_open()
            with self._wrap_text(
                raw_handle,
                mode,
                open_kwargs=open_kwargs,
            ) as wrapped:
                yield wrapped

        version_hint = self._extract_write_version(raw_handle)

        # refresh metadata pinned to the version that was just written
        refreshed = client.get_file_info(self.path, version_id=version_hint)
        for k, v in refreshed.model_dump().items():
            setattr(self, k, v)

    @contextmanager
    def _open_read(
        self,
        *,
        block_size: int | None = None,
        cache: bool = True,
        client: "Client | None" = None,
    ) -> Iterator["BinaryIO"]:
        self._raise_if_deleted()
        if self._catalog is None:
            raise RuntimeError("Cannot open file: catalog is not set")
        if self.location:
            with VFileRegistry.open(
                self,
                self.location,  # type: ignore[arg-type]
                block_size=block_size,
            ) as stream:
                yield stream
            return
        if cache and self._caching_enabled:
            self.ensure_cached()
        client = client or self._catalog.get_client(self.source)
        with client.open_object(
            self, use_cache=True, cb=self._download_cb, block_size=block_size
        ) as stream:
            yield stream

    @contextmanager
    def _wrap_text(
        self,
        f: Any,
        mode: str,
        *,
        open_kwargs: dict[str, Any] | None = None,
    ) -> Iterator[Any]:
        """Yield a stream, optionally wrapped for text, with correct close ordering."""
        if "b" in mode or isinstance(f, io.TextIOBase):
            yield f
            return

        text_kwargs = {
            k: v
            for k, v in (open_kwargs or {}).items()
            if k in self._TEXT_WRAPPER_ALLOWED
        }
        wrapper = io.TextIOWrapper(f, **text_kwargs)
        try:
            yield wrapper
        finally:
            wrapper.flush()
            wrapper.detach()

    def _extract_write_version(self, handle: Any) -> str | None:
        """Best-effort extraction of object version after a write.

        S3 (s3fs) and Azure (adlfs) populate version_id on the handle.
        GCS (gcsfs>=2026.2.0) populates generation. Azure and GCS require
        upstream fixes to be released.
        """
        for attr in ("version_id", "generation"):
            if value := getattr(handle, attr, None):
                return value
        return None

    @contextmanager
    def _open_checked_read(self, length: int = -1) -> Iterator["BinaryIO"]:
        """A stream to read the first ``length`` bytes from, or all: the bytes of
        the client's one checked request, or the stream of ``_open_read``."""
        self._raise_if_deleted()
        block_size = min(length, PARTIAL_READ_BLOCK_SIZE) if length > 0 else None
        if type(self)._open_read is not File._open_read:
            with self._open_read(block_size=block_size, cache=length < 0) as stream:
                yield stream
            return
        file, client = self, None
        if self._catalog is not None and not self.location:
            client = self._catalog.get_client(self.source)
            if client.READS_CHECKED:
                file = self.model_copy()  # the caller's file can change during the read
            if not (length < 0 and file._caching_enabled):
                checked = client.READS_CHECKED
                if checked and (cached := client.cache.get_path(file)):
                    with open(cached, "rb") as stream:
                        yield stream
                    return
                data = client.read_checked(file, length)
                if data is not None:
                    file._download_cb.relative_update(len(data))
                    yield io.BytesIO(data)
                    return
        with file._open_read(
            block_size=block_size, cache=length < 0, client=client
        ) as stream:
            yield stream

    def _read_text_checked(self, open_kwargs: dict[str, Any]) -> str | None:
        """``read_text`` over ``_open_checked_read``, or None for a read to leave to
        ``open``: a subclass's, one with an option of it, or one of no catalog."""
        cls = type(self)
        own = cls._open_read is File._open_read and cls.open in (
            File.open,
            TextFile.open,
        )
        options = open_kwargs.keys() - set(self._TEXT_WRAPPER_ALLOWED)
        if self._catalog is None or not own or options:
            return None
        io.TextIOWrapper(io.BytesIO(), **open_kwargs)  # its errors before a download
        with (
            self._open_checked_read() as f,
            self._wrap_text(f, "r", open_kwargs=open_kwargs) as stream,
        ):
            return stream.read()

    def read_bytes(self, length: int = -1):
        """Returns file contents as bytes."""
        with self._open_checked_read(length) as stream:
            return stream.read(length)

    def read_text(self, **open_kwargs):
        """Return file contents decoded as text.

        **open_kwargs : Any
            Extra keyword arguments forwarded to ``open(mode="r", ...)``
            (e.g. ``encoding="utf-8"``, ``errors="ignore"``)
        """
        if (text := self._read_text_checked(open_kwargs)) is not None:
            return text
        with self.open(mode="r", **open_kwargs) as stream:
            return stream.read()

    def read(self, length: int = -1):
        """Returns file contents."""
        return self.read_bytes(length)

    def save(
        self,
        destination: str,
        client_config: dict | None = None,
        *,
        content_type: str | None = None,
        content_disposition: str | None = None,
        cache_control: str | None = None,
        content_encoding: str | None = None,
        metadata: dict[str, str] | None = None,
        write_options: dict[str, Any] | None = None,
    ) -> "File":
        """Write file contents to *destination*.

        Args:
            destination: Target path or URI.  Accepts a local OS path, a
                cloud URI (``s3://…``, ``gs://…``, ``az://…``), or an
                unencoded ``file://`` URI as produced by
                :func:`~datachain.fs.utils.path_to_fsspec_uri`.
                Do **not** pass ``Path.as_uri()`` output — that produces
                RFC percent-encoded URIs (e.g. ``file:///my%20dir``) which
                fsspec does not decode, causing ``FileNotFoundError`` for
                paths containing spaces, ``#``, or ``%``.
            client_config: Optional extra kwargs forwarded to the storage
                client (e.g. credentials, endpoint URL).
            content_type: ``Content-Type`` to set on the written object.
            content_disposition: ``Content-Disposition`` to set on the object.
            cache_control: ``Cache-Control`` to set on the object.
            content_encoding: ``Content-Encoding`` to set on the object.
            metadata: Custom key/value metadata to attach to the object.
            write_options: Raw, backend-native write kwargs merged after the
                normalized fields; forwarded on S3 only (e.g.
                ``{"ACL": "public-read"}``) and rejected on GCS/Azure.

        The normalized metadata fields are mapped to each backend's native
        parameters and ignored by the local filesystem.

        Returns:
            A ``File`` representing the newly written destination, with
            ``version`` populated on versioned backends.

        Example:
            ```py
            file.save("/local/output/result.bin")
            file.save("s3://my-bucket/output/result.bin")
            file.save("~/output/result.bin")
            file.save(
                "s3://my-bucket/report.pdf",
                content_type="application/pdf",
                content_disposition='attachment; filename="report.pdf"',
            )
            ```
        """
        if self._catalog is None:
            raise RuntimeError("Cannot save file: catalog is not set")
        self._raise_if_deleted()

        destination = stringify_path(destination)
        client, rel_path = self._resolve_destination(destination, client_config)
        if client.PREFIX != "file://":
            self._check_cloud_virtual_backing(destination)
        write_config = WriteConfig(
            content_type=content_type,
            content_disposition=content_disposition,
            cache_control=cache_control,
            content_encoding=content_encoding,
            metadata=metadata,
            write_options=write_options,
        )
        with self.open(mode="rb") as src:
            local_destination = (
                client.fs._strip_protocol(client.get_uri(rel_path))
                if client.PREFIX == "file://"
                else None
            )
            if local_destination is not None:
                if self._local_target_is_source(local_destination):
                    if (
                        os.path.islink(local_destination)
                        and self.get_local_path() is not None
                    ):
                        with open(local_destination, "rb") as dst_fh:
                            if _sha256_copy(src) != _sha256_copy(dst_fh):
                                raise FileError(
                                    "Cannot overwrite source symlink with "
                                    "different cached bytes",
                                    self.source,
                                    self.path,
                                )
                else:
                    client.validate_file_path(rel_path)
                    os.makedirs(os.path.dirname(local_destination), exist_ok=True)
                    _write_local_plain(src, local_destination)
                result = client.get_file_info(rel_path)
            else:
                result = client.upload(src, rel_path, write_config=write_config)
        result._set_stream(self._catalog)
        return result

    def _check_cloud_virtual_backing(self, dst: str) -> None:
        if not self.location:
            return
        from datachain.lib.file_export import _canonical_cloud_uri

        backing = VFileRegistry.parent(self, self.location)  # type: ignore[arg-type]
        if (
            backing.source
            and not backing.source.startswith("file://")
            and _canonical_cloud_uri(dst) == _canonical_cloud_uri(backing.get_fs_path())
        ):
            raise FileError(
                "Cannot overwrite a virtual file's backing file",
                self.source,
                self.path,
            )

    def _local_target_is_source(self, local_dst: str) -> bool:
        backing = (
            VFileRegistry.parent(self, self.location)  # type: ignore[arg-type]
            if self.location
            else self
        )
        source = backing.get_local_path()
        is_local_src = not self.source or self.source.startswith("file://")
        if not self.location and os.path.islink(local_dst):
            return (source is not None and self._same_lstat(source, local_dst)) or (
                is_local_src and self._same_lstat(self.get_fs_path(), local_dst)
            )
        same = (source is not None and self._same_file(source, local_dst)) or (
            (source is None or self.location) and backing._is_local_file(local_dst)
        )
        if same and self.location:
            raise FileError(
                "Cannot overwrite a virtual file's backing file",
                self.source,
                self.path,
            )
        return bool(same)

    def _resolve_destination(
        self, destination: str, client_config: dict | None = None
    ) -> "tuple[Client, str]":
        """Return (client rooted at the storage, rel_path) for *destination*."""
        from datachain.client.fsspec import Client as FSClient

        uri = path_to_fsspec_uri(destination)
        client_cls = FSClient.get_implementation(uri)
        storage, rel_path = client_cls.split_url(uri)
        client = self._catalog.get_client(  # type: ignore[union-attr]
            client_cls.storage_uri(storage), **(client_config or {})
        )
        return client, rel_path

    def _is_non_symlink_source(self, destination: str) -> bool:
        if (self.source and not self.source.startswith("file://")) or self.location:
            return False
        try:
            dst_st = os.lstat(destination)
            if stat.S_ISLNK(dst_st.st_mode):
                return False
            src_st = os.stat(self.get_fs_path())
        except OSError:
            return False
        return os.path.samestat(src_st, dst_st)

    def _is_local_file(self, destination: str) -> bool:
        if (self.source and not self.source.startswith("file://")) or self.location:
            return False
        return self._same_file(self.get_fs_path(), destination)

    @staticmethod
    def _same_file(source: str, destination: str) -> bool:
        try:
            return os.path.samefile(source, destination)
        except OSError:
            return False

    def _on_write_open(self) -> None:
        pass

    def _on_resolve_updates(self, updates: dict[str, Any]) -> None:
        pass

    def _verify_file_digest(self, path: str) -> None:
        pass

    def _get_export_suffix(self, output_str: str, placement: ExportPlacement) -> str:
        return self._get_destination_suffix(placement)

    def _export_copy(
        self,
        client: "Client",
        dst: str,
        client_config: dict | None,
        write_kwargs: dict[str, Any],
    ) -> None:
        # copy as stored; subclass save() overrides may re-encode
        File.save(self, dst, client_config=client_config, **write_kwargs)

    @staticmethod
    def _same_lstat(source: str, destination: str) -> bool:
        try:
            return os.path.samestat(os.lstat(source), os.lstat(destination))
        except OSError:
            return False

    def _symlink_to(self, destination: str) -> None:
        if self.location:
            raise OSError(errno.ENOTSUP, "Symlinking virtual file is not supported")

        is_local_src = not self.source or self.source.startswith("file://")
        if self._caching_enabled:
            self.ensure_cached()
            source = self.get_local_path()
            assert source, "File was not cached"
        elif is_local_src:
            raw_src = self.get_fs_path()
            source = raw_src if self.source else os.path.abspath(raw_src)
        else:
            raise OSError(errno.EXDEV, "can't link across filesystems")

        self._verify_file_digest(source)
        is_self_or_cycle = (
            self._same_lstat(source, destination)
            or (is_local_src and self._same_lstat(self.get_fs_path(), destination))
            or _symlink_depends_on(source, destination)
        )
        if is_self_or_cycle:
            self._verify_file_digest(destination)
            if (
                self._caching_enabled
                and os.path.islink(destination)
                and not self._same_file(source, destination)
            ):
                with open(source, "rb") as src_fh, open(destination, "rb") as dst_fh:
                    if _sha256_copy(src_fh) != _sha256_copy(dst_fh):
                        raise FileError(
                            "Cannot overwrite source symlink with different "
                            "cached bytes",
                            self.source,
                            self.path,
                        )
            return
        if os.path.isdir(destination):
            raise IsADirectoryError(errno.EISDIR, "Is a directory", destination)
        if os.path.islink(destination):
            _replace_symlink_atomic(source, destination)
            return
        try:
            os.symlink(source, destination)
        except FileExistsError:
            if os.path.isdir(destination):
                raise IsADirectoryError(
                    errno.EISDIR, "Is a directory", destination
                ) from None
            if not os.path.islink(destination):
                raise
            _replace_symlink_atomic(source, destination)

    def export(
        self,
        output: str | os.PathLike[str],
        placement: ExportPlacement | None = None,
        use_cache: bool = True,
        link_type: Literal["copy", "symlink"] = "copy",
        client_config: dict | None = None,
        *,
        content_type: str | None = None,
        content_disposition: str | None = None,
        cache_control: str | None = None,
        content_encoding: str | None = None,
        metadata: dict[str, str] | None = None,
        write_options: dict[str, Any] | None = None,
    ) -> None:
        """Copy or link this file into an output directory.

        Args:
            output: Destination directory.  Accepts a local OS path, a cloud
                prefix fsspec URI (``s3://…``, ``gs://…``, ``az://…``).
            placement: How to build the path under *output*:

                - `None` (default) — `"relpath"` for `TreeFile`,
                  `"fullpath"` for base `File`
                - `"relpath"` — `output/<TreeFile.relpath>` (requires `TreeFile`)
                - `"fullpath"` — `output/bucket/dir/file.txt`
                - ``"filepath"`` — ``output/dir/file.txt``
                - ``"filename"`` — ``output/file.txt``
                - ``"etag"`` — ``output/<etag>.txt``
            use_cache: If True, download to local cache first.  Also
                required for symlinking remote files.
            link_type: ``"copy"`` (default) or ``"symlink"``.
                Symlink falls back to copy for virtual files and for
                remote files when *use_cache* is False.
            client_config: Extra kwargs forwarded to the storage client.
            content_type: ``Content-Type`` to set on the exported object.
            content_disposition: ``Content-Disposition`` to set on the object.
            cache_control: ``Cache-Control`` to set on the object.
            content_encoding: ``Content-Encoding`` to set on the object.
            metadata: Custom key/value metadata to attach to the object.
            write_options: Raw, backend-native write kwargs merged after the
                normalized fields above. Object metadata is applied only to
                copied (not symlinked) files and is ignored on the local
                filesystem.

        Example:
            ```py
            # flat export by filename
            f.export("./export", placement="filename")

            # export to a cloud prefix
            f.export("s3://output-bucket/results", placement="filepath")

            # pass storage credentials via client_config
            f.export("s3://bucket/out", client_config={"aws_access_key_id": "…"})

            # symlink from local cache (avoids re-downloading)
            f.export("./local_out", use_cache=True, link_type="symlink")
            ```
        """
        if self._catalog is None:
            raise RuntimeError("Cannot export file: catalog is not set")
        self._raise_if_deleted()

        self._caching_enabled = use_cache

        resolved_placement = self._resolve_placement(placement)
        output_str = stringify_path(output)
        suffix = self._get_export_suffix(output_str, resolved_placement)
        client, _ = self._resolve_destination(output_str, client_config)

        # Normalization and traversal safety: for local exports, resolve to absolute
        # and validate the suffix. Cloud exports skip this — the cloud client already
        # rejects path-traversal characters in object keys and preserves literal '\'.
        if client.PREFIX == "file://":
            from datachain.fs.utils import is_subpath

            output_os = client.fs._strip_protocol(output_str)
            # On Windows, normalize backslash separators to forward slashes
            # so posixpath.join produces consistent paths. On Linux/macOS
            # backslash is a legal filename character and must not be replaced.
            output_abs_os = os.path.abspath(output_os)
            output_abs = (
                output_abs_os.replace("\\", "/") if os.name == "nt" else output_abs_os
            )
            dst_suffix = suffix.replace("\\", "/") if os.name == "nt" else suffix
            dst = posixpath.join(output_abs, dst_suffix)

            try:
                client.validate_file_path(suffix)
                if resolved_placement == "relpath":
                    dst_os = (
                        dst_suffix.replace("/", os.sep)
                        if os.name == "nt"
                        else dst_suffix
                    )
                    _check_parent_within_output(
                        output_abs_os,
                        os.path.join(output_abs_os, dst_os),
                    )
                    _check_existing_local_obstructions(
                        output_abs_os, dst_suffix, suffix
                    )
            except ValueError as exc:
                raise FileError(str(exc), stringify_path(output), suffix) from None

            if not is_subpath(output_abs, dst):
                raise FileError(
                    "destination is not within output directory",
                    stringify_path(output),
                    dst,
                )
            if link_type == "symlink" and self._is_non_symlink_source(dst):
                link_type = "copy"
        else:
            # Canonicalize the cloud scheme (e.g. S3:// -> s3://) before joining.
            parsed_out = urlparse(output_str)
            canonical_out = (
                f"{parsed_out.scheme}{output_str[len(parsed_out.scheme) :]}"
                if parsed_out.scheme
                else output_str
            )
            dst = posixpath.join(canonical_out, suffix)

        client.fs.makedirs(posixpath.dirname(dst), exist_ok=True)

        if link_type == "symlink" and client.PREFIX == "file://":
            try:
                return self._symlink_to(dst)
            except OSError as exc:
                if exc.errno not in (errno.ENOTSUP, errno.EXDEV, errno.ENOSYS):
                    raise

        write_kwargs: dict[str, Any] = {
            "content_type": content_type,
            "content_disposition": content_disposition,
            "cache_control": cache_control,
            "content_encoding": content_encoding,
            "metadata": metadata,
            "write_options": write_options,
        }
        self._export_copy(client, dst, client_config, write_kwargs)

    def _set_stream(
        self,
        catalog: "Catalog",
        caching_enabled: bool = False,
        download_cb: Callback = DEFAULT_CALLBACK,
    ) -> None:
        if type(self) is File:
            # pydantic's __setattr__ costs more than the read of a plain File
            self.__dict__.update(
                _catalog=catalog,
                _caching_enabled=caching_enabled,
                _download_cb=download_cb,
            )
        else:
            self._catalog = catalog
            self._caching_enabled = caching_enabled
            self._download_cb = download_cb

    def ensure_cached(self) -> None:
        """Download the file to the local cache.

        `get_local_path` can be used to return the path to the cached copy on disk.
        This is useful when you need to pass the file to code that expects a local
        filesystem path (e.g. ``ffmpeg``, ``opencv``, ``pandas``, etc).

        Example:
            ```py
            file.ensure_cached()
            local_path = file.get_local_path()
            df = pandas.read_csv(local_path)
            ```
        """
        if self._catalog is None:
            raise RuntimeError(
                "cannot download file to cache because catalog is not setup"
            )
        client = self._catalog.get_client(self.source)
        client.download(self, callback=self._download_cb)

    def _supports_partial_read(self) -> bool:
        if not isinstance(self.location, list) or not self.location:
            return False
        try:
            return VFileRegistry._get_reader(self, self.location).supports_partial_read
        except VFileError:
            return False

    def _prefetch_target(self) -> "File":
        if self.location:
            return VFileRegistry.parent(self, self.location)  # type: ignore[arg-type]
        return self

    async def _prefetch(self, download_cb: "Callback | None" = None) -> bool:
        if self._catalog is None:
            raise RuntimeError("cannot prefetch file because catalog is not setup")
        if self._is_deleted_object():
            return False

        if self._supports_partial_read():
            return False
        file = self._prefetch_target()
        if file._is_deleted_object():
            return False
        client = self._catalog.get_client(file.source)
        if not client.NEEDS_PREFETCH and not self._caching_enabled:
            return False
        await client._download(file, callback=download_cb or self._download_cb)
        file._set_stream(
            self._catalog, caching_enabled=True, download_cb=DEFAULT_CALLBACK
        )
        return True

    def get_local_path(self) -> str | None:
        """Return path to a file in a local cache.

        Returns None if file is not cached.
        Raises an exception if cache is not setup.
        """
        if self._catalog is None:
            raise RuntimeError(
                "cannot resolve local file path because catalog is not setup"
            )
        return self._catalog.cache.get_path(self)

    def get_file_suffix(self):
        return PurePosixPath(self.path).suffix

    def get_file_ext(self):
        return PurePosixPath(self.path).suffix.lstrip(".")

    def get_file_stem(self):
        return PurePosixPath(self.path).stem

    def get_fs_path(self) -> str:
        """Combine ``source`` and ``path`` into the full location string.

        For cloud backends the result is a full URI-like (``s3://…``, ``gs://…``).
        For local files the result is a **bare OS path** (no ``file://``
        prefix).

        Examples:
            ```py
            # Cloud (S3, GCS, Azure, …)
            f = File(source="s3://my-bucket", path="data/image.jpg")
            f.get_fs_path()  # 's3://my-bucket/data/image.jpg'

            # Local files
            f = File(source="file:///home/user/project", path="out/result.csv")
            f.get_fs_path()  # '/home/user/project/out/result.csv'

            # No source — returns the relative path as-is
            f = File(source="", path="dir/file.txt")
            f.get_fs_path()  # 'dir/file.txt'
            ```

        Raises:
            FileError: If ``path`` is empty, ends with ``/``, or contains
                ``.`` / ``..`` segments.  For local files, also rejects
                absolute paths, drive letters, and empty segments.
        """
        # Fast path: return cached result when source and path are unchanged.
        cache = self._fs_path_cache
        if cache is not None and cache[0] == self.source and cache[1] == self.path:
            return cache[2]

        from datachain.client.fsspec import Client

        client_cls = Client.get_implementation(self.source or "")
        try:
            client_cls.validate_file_path(self.path)
            client_cls.validate_source(self.source)
        except ValueError as exc:
            raise FileError(str(exc), self.source, self.path) from exc
        path = self.path

        if not self.source:
            result = path
        elif self.source.startswith("file://"):
            base_path = client_cls.FS_CLASS._strip_protocol(self.source)
            result = Path(base_path, *PurePosixPath(path).parts).as_posix()
        else:
            # Cloud: build a full URI with canonical lowercase scheme.
            parsed_src = urlparse(self.source)
            canonical_src = (
                f"{parsed_src.scheme}{self.source[len(parsed_src.scheme) :]}"
                if parsed_src.scheme
                else self.source
            )
            name = client_cls.FS_CLASS._strip_protocol(canonical_src)
            base = str(client_cls.storage_uri(name))
            if base.endswith("/"):
                result = f"{base}{path}"
            else:
                result = f"{base}/{path}"

        self._fs_path_cache = (self.source, self.path, result)
        return result

    def _resolve_placement(self, placement: ExportPlacement | None) -> ExportPlacement:
        return "fullpath" if placement is None else placement

    def _get_destination_suffix(self, placement: ExportPlacement | None = None) -> str:
        """Return the relative suffix used when exporting to an output prefix."""
        resolved = self._resolve_placement(placement)
        if resolved == "filename":
            path = self.name
        elif resolved == "etag":
            path = f"{self.etag}{self.get_file_suffix()}"
        elif resolved == "fullpath":
            path = self.path
            source = urlparse(self.source)
            if source.scheme and source.scheme != "file":
                path = posixpath.join(source.netloc, path.lstrip("/"))
        elif resolved == "filepath":
            path = self.path
        elif resolved == "relpath":
            raise ValueError("placement='relpath' requires TreeFile")
        elif resolved == "checksum":
            raise NotImplementedError("Checksum placement not implemented yet")
        else:
            raise ValueError(f"Unsupported file export placement: {resolved}")

        # Always treat the computed suffix as relative for joining.
        # This prevents `posixpath.join()` from dropping the output prefix when
        # `path` starts with '/'.
        return path.lstrip("/")

    def get_fs(self):
        return self._catalog.get_client(self.source).fs

    def get_hash(self) -> str:
        digest = self.md5 if self._has_inherited_md5() else self.etag
        fingerprint = f"{self.source}/{self.path}/{self.version}/{digest}"
        if self.location:
            fingerprint += f"/{self.location}"
        return sha256(fingerprint.encode()).hexdigest()

    def content_digest(self) -> str:
        """Return the file's SHA-256 content digest as `"sha256:<hex>"`.

        Hashes file bytes rather than metadata (unlike `get_hash()`).
        """
        with File.open(self, mode="rb") as stream:
            return _sha256_copy(stream)

    def resolve(self) -> "Self":
        """
        Resolve a File object by checking its existence and updating its metadata.

        Returns:
            File: The resolved File object with updated metadata.
        """
        if self._catalog is None:
            raise RuntimeError("Cannot resolve file: catalog is not set")

        self._raise_if_deleted()
        parent = None
        if self._supports_partial_read():
            parent = VFileRegistry.parent(self, self.location)  # type: ignore[arg-type]
        if self.location and parent is None:
            raise VFileError(
                "Resolving a virtual file is not supported",
                self.source,
                self.path,
            )

        try:
            client = self._catalog.get_client(parent.source if parent else self.source)
        except NotImplementedError as e:
            raise RuntimeError(
                "Unsupported protocol for file source: "
                f"{parent.source if parent else self.source}"
            ) from e

        res: Self | None = None
        updates: dict[str, Any] | None = None
        try:
            if parent is not None:
                parent._raise_if_deleted()
                current = client.get_file_info(parent.path, parent.version)
                if not current._is_deleted_object():
                    client.check_unchanged(parent, current=current)
                    size_ok = parent.size <= 0 or current.size == parent.size
                    version_ok = (
                        not parent.version
                        or not current.version
                        or current.version == parent.version
                    )
                    if size_ok and version_ok:
                        res = self.model_copy()
            else:
                updates = client.get_file_info(self.path).model_dump()
        except (FileNotFoundError, PermissionError, OSError) as e:
            logger.warning(
                "Error when resolving %s/%s: %s",
                self.source,
                self.path,
                str(e),
            )

        if res is None:
            if updates is None:
                updates = {
                    "path": self.path,
                    "source": self.source,
                    "size": 0,
                    "etag": "",
                    "version": "",
                    "is_latest": True,
                    "last_modified": TIME_ZERO,
                    "location": None,
                    "md5": "",
                    "is_deleted": False,
                }
            for added_field in File._ADDED_COLUMNS:
                if not type(self)._inherits_added_field(added_field):
                    updates.pop(added_field, None)

            self._on_resolve_updates(updates)

            res = self.model_copy(update=updates)
        res._set_stream(
            self._catalog,
            caching_enabled=self._caching_enabled,
            download_cb=self._download_cb,
        )
        return res

    def rebase(
        self,
        old_base: str,
        new_base: str,
        suffix: str = "",
        extension: str = "",
    ) -> str:
        """
        Rebase the file's URI from one base directory to another.

        Args:
            old_base: Base directory to remove from the file's URI
            new_base: New base directory to prepend
            suffix: Optional suffix to add before file extension
            extension: Optional new file extension (without dot)

        Returns:
            str: Rebased URI with new base directory

        Raises:
            ValueError: If old_base is not found in the file's URI

        Examples:
            ```py
            file = File(source="s3://bucket", path="data/2025-05-27/file.wav")
            file.rebase("s3://bucket/data", "s3://output-bucket/processed",
                        extension="mp3")
            # 's3://output-bucket/processed/2025-05-27/file.mp3'

            file.rebase("data/audio", "/local/output", suffix="_ch1",
                        extension="npy")
            # '/local/output/file_ch1.npy'
            ```
        """
        return rebase_path(self.get_fs_path(), old_base, new_base, suffix, extension)


class FileRow(NamedTuple):
    """A ``File`` as its flat columns, in DB order. Range listings yield these and
    they go to the DB as they are, so ``File``'s validators don't run on them: the
    listing clients make valid rows (a scheme in ``source``, no ``location``)."""

    source: str
    path: str
    size: int = 0
    version: str = ""
    etag: str = ""
    is_latest: bool = True
    last_modified: datetime = TIME_ZERO
    location: dict | list[dict] | None = None
    md5: str = ""
    is_deleted: bool = False

    # File's path helpers, which read only ``path``: no File is built
    @property
    def name(self) -> str:
        return PurePosixPath(self.path).name

    @property
    def parent(self) -> str:
        return parent_path(self.path) if "/" in self.path else "."

    def get_file_suffix(self) -> str:
        return PurePosixPath(self.path).suffix

    def get_file_ext(self) -> str:
        return PurePosixPath(self.path).suffix.lstrip(".")

    def get_file_stem(self) -> str:
        return PurePosixPath(self.path).stem

    # File's helpers that need a File: one is built from the row
    def get_fs_path(self) -> str:
        return File(**self._asdict()).get_fs_path()

    def get_hash(self) -> str:
        return File(**self._asdict()).get_hash()

    def rebase(self, *args, **kwargs) -> str:
        return File(**self._asdict()).rebase(*args, **kwargs)


as_file_row = partial(tuple.__new__, FileRow)  # skips FileRow's argument handling
_FILE_ROW_FIELDS_SET = frozenset(FileRow._fields)


class TextFile(File):
    """`DataModel` for reading text files."""

    @contextmanager
    def open(
        self,
        mode: str = "r",
        *,
        client_config: dict[str, Any] | None = None,
        **open_kwargs,
    ) -> Iterator[Any]:
        """Open the file and return a file-like object.
        Default to text mode"""
        with super().open(
            mode=mode, client_config=client_config, **open_kwargs
        ) as stream:
            yield stream

    def read(self, **open_kwargs):
        """Return file contents as text (default mode for TextFile)."""
        return self.read_text(**open_kwargs)

    def read_text(self, **open_kwargs):
        """Return file contents as text.

        **open_kwargs : Any
            Extra keyword arguments forwarded to ``open()`` (e.g. encoding).
        """
        if (text := self._read_text_checked(open_kwargs)) is not None:
            return text
        with self.open(**open_kwargs) as stream:
            return stream.read()

    def save(
        self,
        destination: str,
        client_config: dict | None = None,
        *,
        content_type: str | None = None,
        content_disposition: str | None = None,
        cache_control: str | None = None,
        content_encoding: str | None = None,
        metadata: dict[str, str] | None = None,
        write_options: dict[str, Any] | None = None,
    ) -> "TextFile":
        """Writes its content to destination"""
        result = super().save(
            destination,
            client_config=client_config,
            content_type=content_type,
            content_disposition=content_disposition,
            cache_control=cache_control,
            content_encoding=content_encoding,
            metadata=metadata,
            write_options=write_options,
        )
        tf = TextFile(**result.model_dump())
        tf._set_stream(self._catalog)
        return tf


class ImageFile(File):
    """`DataModel` for reading image files."""

    def get_info(self) -> "Image":
        """
        Retrieves metadata and information about the image file.

        Reuses cached content when available without populating the cache.
        Use `.settings(prefetch=0)` for metadata-only chains to avoid downloading
        files in advance.

        Returns:
            Image: A Model containing image metadata such as width, height and format.
        """
        from .image import image_info

        return image_info(self)

    def read(self):
        """Returns `PIL.Image.Image` object."""
        from PIL import Image as PilImage

        fobj = super().read()
        return PilImage.open(BytesIO(fobj))

    def save(  # type: ignore[override]
        self,
        destination: str,
        format: str | None = None,
        client_config: dict | None = None,
        *,
        content_type: str | None = None,
        content_disposition: str | None = None,
        cache_control: str | None = None,
        content_encoding: str | None = None,
        metadata: dict[str, str] | None = None,
        write_options: dict[str, Any] | None = None,
    ) -> "ImageFile":
        """Save the image to *destination*, optionally re-encoding to *format*.

        If ``destination`` is a remote path, the image will be uploaded to
        remote storage.  See :meth:`File.save` for full destination semantics
        and the object-metadata keyword arguments.
        """
        if self._catalog is None:
            raise RuntimeError("Cannot save file: catalog is not set")
        destination = stringify_path(destination)

        # If format is not provided, determine it from the file extension
        if format is None:
            from pathlib import PurePosixPath

            from PIL import Image as PilImage

            ext = PurePosixPath(destination).suffix.lower()
            format = PilImage.registered_extensions().get(ext)

        if not format:
            raise FileError(
                f"Can't determine format for destination '{destination}'",
                self.source,
                self.path,
            )

        buf = BytesIO()
        self.read().save(buf, format=format)
        client, rel_path = self._resolve_destination(destination, client_config)
        result = client.upload(
            buf.getvalue(),
            rel_path,
            write_config=WriteConfig(
                content_type=content_type,
                content_disposition=content_disposition,
                cache_control=cache_control,
                content_encoding=content_encoding,
                metadata=metadata,
                write_options=write_options,
            ),
        )
        img = ImageFile(**result.model_dump())
        img._set_stream(self._catalog)
        return img


class Image(DataModel):
    """
    A data model representing metadata for an image file.

    Attributes:
        width (int): The width of the image in pixels. Defaults to -1 if unknown.
        height (int): The height of the image in pixels. Defaults to -1 if unknown.
        format (str): The format of the image file (e.g., 'jpg', 'png').
                      Defaults to an empty string.
    """

    width: int = Field(default=-1)
    height: int = Field(default=-1)
    format: str = Field(default="")


class VideoFile(File):
    """
    A data model for handling video files.

    This model inherits from the `File` model and provides additional functionality
    for reading video files, extracting video frames, and splitting videos into
    fragments.

    The ``video_stream_index`` argument used by video methods is the zero-based
    index among video streams, matching FFmpeg ``v:N`` and PyAV
    ``container.streams.video[N]`` selectors.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # (file identity, {(stream index, with rotation): Video})
        self._video_info_cache: tuple[Any, dict[tuple[int, bool], Video]] | None = None

    def _stream_info_cache(self) -> dict[tuple[int, bool], "Video"]:
        identity = (
            self.get_hash()
            if self.location
            else (self.source, self.path, self.version, self.etag)
        )
        cache = self.__dict__.get("_video_info_cache")
        if not isinstance(cache, tuple) or cache[0] != identity:
            cache = self._video_info_cache = (identity, {})
        return cache[1]

    def _cached_stream_info(
        self,
        video_stream_index: int = 0,
        *,
        rotation: bool = False,
        cache: dict[tuple[int, bool], "Video"] | None = None,
    ) -> "Video | None":
        if cache is None:
            cache = self._stream_info_cache()
        info = cache.get((video_stream_index, True))
        if info is None and not rotation:
            info = cache.get((video_stream_index, False))
        return info

    def _get_stream_info(
        self, video_stream_index: int = 0, *, rotation: bool = False
    ) -> "Video":
        cache = self._stream_info_cache()
        info = self._cached_stream_info(
            video_stream_index, rotation=rotation, cache=cache
        )
        if info is None:
            from .video import _video_info

            info = _video_info(
                self, video_stream_index=video_stream_index, include_rotation=rotation
            )
            cache[(video_stream_index, rotation)] = info
        return info

    def get_info(self, video_stream_index: int = 0) -> "Video":
        """
        Retrieves metadata and information about the video file.

        Reuses cached content when available without populating the cache.
        Use `.settings(prefetch=0)` for metadata-only chains to avoid downloading
        files in advance.

        Args:
            video_stream_index: Zero-based index among video streams to inspect.
                Defaults to 0.

        Returns:
            Video: A Model containing video metadata such as duration,
                   resolution, frame rate, and codec details.
        """
        return self._get_stream_info(video_stream_index, rotation=True)

    def get_frame(self, frame: int, video_stream_index: int = 0) -> "VideoFrame":
        """
        Returns a specific video frame by its frame number.

        This returns a frame reference without decoding or validating that the
        frame exists. The returned timestamp is estimated from FPS metadata.
        Pixel access methods decode the requested frame; use ``get_frames()``
        for sequential access and decoded frame timestamps when available.

        Args:
            frame (int): The frame number to read.
            video_stream_index: Zero-based index among video streams to read.
                Defaults to 0.

        Returns:
            VideoFrame: Video frame model.
        """
        if frame < 0:
            raise ValueError("frame must be a non-negative integer")

        from .video import video_frame

        return video_frame(self, frame, video_stream_index=video_stream_index)

    def get_frames(
        self,
        start: int = 0,
        end: int | None = None,
        step: int = 1,
        video_stream_index: int = 0,
    ) -> "Iterator[VideoFrame]":
        """
        Returns video frames from the specified range in the video.

        Args:
            start (int): The starting frame number (default: 0).
            end (int, optional): The ending frame number (exclusive). If None,
                                 frames are read until the end of the video
                                 (default: None).
            step (int): The interval between frames to read (default: 1).
            video_stream_index: Zero-based index among video streams to read.
                Defaults to 0.

        Returns:
            Iterator[VideoFrame]: An iterator yielding video frames.

        Note:
            If end is not specified, number of frames will be taken from the video file,
            this means video metadata needs to be read.
        """
        from .video import video_frames

        yield from video_frames(
            self, start, end, step, video_stream_index=video_stream_index
        )

    def get_fragment(self, start: float, end: float) -> "VideoFragment":
        """
        Returns a video fragment from the specified time range.

        Args:
            start (float): The start time of the fragment in seconds.
            end (float): The end time of the fragment in seconds.

        Returns:
            VideoFragment: A Model representing the video fragment.
        """
        if start < 0 or end < 0 or start >= end:
            raise ValueError(
                f"Can't get video fragment for '{self.path}', "
                f"invalid time range: ({start:.3f}, {end:.3f})"
            )

        return VideoFragment(video=self, start=start, end=end)

    def get_fragments(
        self,
        duration: float,
        start: float = 0,
        end: float | None = None,
    ) -> "Iterator[VideoFragment]":
        """
        Splits the video into multiple fragments of a specified duration.

        Args:
            duration (float): The duration of each video fragment in seconds.
            start (float): The starting time in seconds (default: 0).
            end (float, optional): The ending time in seconds. If None, the entire
                                   remaining video is processed (default: None).

        Returns:
            Iterator[VideoFragment]: An iterator yielding video fragments.

        Note:
            If end is not specified, duration will be taken from the video file,
            which means video metadata needs to be read.
        """
        if duration <= 0:
            raise ValueError("duration must be a positive float")
        if start < 0:
            raise ValueError("start must be a non-negative float")

        if end is None:
            end = self._get_stream_info().duration

        if end < 0:
            raise ValueError("end must be a non-negative float")
        if start >= end:
            raise ValueError("start must be less than end")

        while start < end:
            yield self.get_fragment(start, min(start + duration, end))
            start += duration

    def save(  # type: ignore[override]
        self,
        destination: str,
        client_config: dict | None = None,
        *,
        content_type: str | None = None,
        content_disposition: str | None = None,
        cache_control: str | None = None,
        content_encoding: str | None = None,
        metadata: dict[str, str] | None = None,
        write_options: dict[str, Any] | None = None,
    ) -> "VideoFile":
        """Writes its content to destination"""
        result = super().save(
            destination,
            client_config=client_config,
            content_type=content_type,
            content_disposition=content_disposition,
            cache_control=cache_control,
            content_encoding=content_encoding,
            metadata=metadata,
            write_options=write_options,
        )
        vf = VideoFile(**result.model_dump())
        vf._set_stream(self._catalog)
        return vf


class AudioFile(File):
    """
    A data model for handling audio files.

    This model inherits from the `File` model and provides additional functionality
    for reading audio files, extracting audio fragments, and splitting audio into
    fragments.
    """

    def get_info(self) -> "Audio":
        """
        Retrieves metadata and information about the audio file.

        Reuses cached content when available without populating the cache.
        Use `.settings(prefetch=0)` for metadata-only chains to avoid downloading
        files in advance.

        Returns:
            Audio: A Model containing audio metadata such as duration,
                   sample rate, channels, and codec details.
        """
        from .audio import audio_info

        return audio_info(self)

    def get_fragment(self, start: float, end: float) -> "AudioFragment":
        """
        Returns an audio fragment from the specified time range. It does not
        download the file, neither it actually extracts the fragment. It returns
        a Model representing the audio fragment, which can be used to read or save
        it later.

        Args:
            start (float): The start time of the fragment in seconds.
            end (float): The end time of the fragment in seconds.

        Returns:
            AudioFragment: A Model representing the audio fragment.
        """
        if start < 0 or end < 0 or start >= end:
            raise ValueError(
                f"Can't get audio fragment for '{self.path}', "
                f"invalid time range: ({start:.3f}, {end:.3f})"
            )

        return AudioFragment(audio=self, start=start, end=end)

    def get_fragments(
        self,
        duration: float,
        start: float = 0,
        end: float | None = None,
    ) -> "Iterator[AudioFragment]":
        """
        Splits the audio into multiple fragments of a specified duration.

        Args:
            duration (float): The duration of each audio fragment in seconds.
            start (float): The starting time in seconds (default: 0).
            end (float, optional): The ending time in seconds. If None, the entire
                                   remaining audio is processed (default: None).

        Returns:
            Iterator[AudioFragment]: An iterator yielding audio fragments.

        Note:
            If end is not specified, number of samples will be taken from the
            audio file, this means audio metadata needs to be read.
        """
        if duration <= 0:
            raise ValueError("duration must be a positive float")
        if start < 0:
            raise ValueError("start must be a non-negative float")

        if end is None:
            end = self.get_info().duration

        if end < 0:
            raise ValueError("end must be a non-negative float")
        if start >= end:
            raise ValueError("start must be less than end")

        while start < end:
            yield self.get_fragment(start, min(start + duration, end))
            start += duration

    def save(  # type: ignore[override]
        self,
        destination: str,
        format: str | None = None,
        start: float = 0,
        end: float | None = None,
        client_config: dict | None = None,
        *,
        content_type: str | None = None,
        content_disposition: str | None = None,
        cache_control: str | None = None,
        content_encoding: str | None = None,
        metadata: dict[str, str] | None = None,
        write_options: dict[str, Any] | None = None,
    ) -> "AudioFile":
        """Save audio file or extract fragment to specified format.

        If ``destination`` is a remote path, the audio file will be uploaded
        to remote storage.

        Args:
            destination: Output directory path or URI (e.g. ``s3://…``, ``gs://…``).
            format: Output format ('wav', 'mp3', etc). Defaults to source format.
            start: Start time in seconds (>= 0). Defaults to 0.
            end: End time in seconds. If None, extracts to end of file.
            client_config: Optional client configuration.
            content_type: ``Content-Type`` to set on the written object.
            content_disposition: ``Content-Disposition`` to set on the object.
            cache_control: ``Cache-Control`` to set on the object.
            content_encoding: ``Content-Encoding`` to set on the object.
            metadata: Custom key/value metadata to attach to the object.
            write_options: Raw, backend-native write kwargs merged after the
                normalized fields above.

        Returns:
            AudioFile: New audio file with format conversion/extraction applied.

        Examples:
            audio.save("/path", "mp3")                        # Entire file to MP3
            audio.save("s3://bucket/path", "wav", start=2.5)  # From 2.5s to end as WAV
            audio.save("/path", "flac", start=1, end=3)       # 1-3s fragment as FLAC
        """
        if self._catalog is None:
            raise RuntimeError("Cannot save file: catalog is not set")

        from .audio import save_audio

        return save_audio(
            self,
            destination,
            format,
            start,
            end,
            client_config,
            write_config=WriteConfig(
                content_type=content_type,
                content_disposition=content_disposition,
                cache_control=cache_control,
                content_encoding=content_encoding,
                metadata=metadata,
                write_options=write_options,
            ),
        )


class AudioFragment(DataModel):
    """
    A data model for representing an audio fragment.

    This model represents a specific fragment within an audio file with defined
    start and end times. It allows access to individual fragments and provides
    functionality for reading and saving audio fragments as separate audio files.

    Attributes:
        audio (AudioFile): The audio file containing the audio fragment.
        start (float): The starting time of the audio fragment in seconds.
        end (float): The ending time of the audio fragment in seconds.
    """

    audio: AudioFile
    start: float
    end: float

    def get_np(self) -> tuple["ndarray", int]:
        """
        Returns the audio fragment as a NumPy array with sample rate.

        Returns:
            tuple[ndarray, int]: A tuple containing the audio data as a NumPy array
                               and the sample rate.
        """
        from .audio import audio_to_np

        duration = self.end - self.start
        return audio_to_np(self.audio, self.start, duration)

    def read_bytes(self, format: str = "wav") -> bytes:
        """
        Returns the audio fragment as audio bytes.

        Args:
            format (str): The desired audio format (e.g., 'wav', 'mp3').
                         Defaults to 'wav'.

        Returns:
            bytes: The encoded audio fragment as bytes.
        """
        from .audio import audio_to_bytes

        duration = self.end - self.start
        return audio_to_bytes(self.audio, format, self.start, duration)

    def save(
        self,
        destination: str,
        format: str | None = None,
        client_config: dict | None = None,
        *,
        content_type: str | None = None,
        content_disposition: str | None = None,
        cache_control: str | None = None,
        content_encoding: str | None = None,
        metadata: dict[str, str] | None = None,
        write_options: dict[str, Any] | None = None,
    ) -> "AudioFile":
        """
        Saves the audio fragment as a new audio file.

        If ``destination`` is a remote path, the audio file will be uploaded
        to remote storage.

        Args:
            destination: Output directory path or URI (e.g. ``s3://…``, ``gs://…``).
            format: Output audio format (e.g., 'wav', 'mp3').
                    If None, inferred from the file extension.
            client_config: Optional client configuration (e.g. credentials).
            content_type: ``Content-Type`` to set on the written object.
            content_disposition: ``Content-Disposition`` to set on the object.
            cache_control: ``Cache-Control`` to set on the object.
            content_encoding: ``Content-Encoding`` to set on the object.
            metadata: Custom key/value metadata to attach to the object.
            write_options: Raw, backend-native write kwargs merged after the
                normalized fields above.

        Returns:
            AudioFile: A Model representing the saved audio file.
        """
        from .audio import save_audio

        return save_audio(
            self.audio,
            destination,
            format,
            self.start,
            self.end,
            client_config=client_config,
            write_config=WriteConfig(
                content_type=content_type,
                content_disposition=content_disposition,
                cache_control=cache_control,
                content_encoding=content_encoding,
                metadata=metadata,
                write_options=write_options,
            ),
        )


class VideoFrame(DataModel):
    """
    A data model for representing a video frame.

    This model inherits from the `VideoFile` model and adds a `frame` attribute,
    which represents a specific frame within a video file. It allows access
    to individual frames and provides functionality for reading and saving
    video frames as image files.

    Attributes:
        video (VideoFile): The video file containing the video frame.
        frame (int): The frame number referencing a specific frame in the video file.
        video_stream_index (int): Zero-based index among video streams containing
            the frame.
        timestamp (float): Frame timestamp in seconds. Frames returned by
            ``VideoFile.get_frame()`` use FPS metadata. Frames yielded by
            ``VideoFile.get_frames()`` use decoded frame timestamps when
            available.

    Note:
        The decoded ``av.VideoFrame`` is cached in the ``_decoded`` instance
        attribute the first time any of ``get_np()``, ``read_bytes()``, or
        ``save()`` is called.  Frames yielded by ``VideoFile.get_frames()``
        are pre-populated with the decoded frame, so the first call to any of
        those methods requires no I/O.  The cache is held for the lifetime of
        the ``VideoFrame`` object; when many frames are kept in memory at once
        (e.g. ``list(video.get_frames())``) the cached pixel buffers can
        create significant memory pressure (~3 MB each for 1080p video).  The
        cache is excluded from pickling so cross-process serialisation (e.g.
        DataChain ``.gen()`` workers) is unaffected.
    """

    video: VideoFile
    frame: int
    video_stream_index: int = 0
    timestamp: float

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._decoded = None

    def __getstate__(self):
        state = super().__getstate__()
        state["__dict__"] = state["__dict__"].copy()
        state["__dict__"]["_decoded"] = None
        return state

    def get_np(self) -> "ndarray":
        """
        Returns a video frame from the video file as a NumPy array.

        The decoded ``av.VideoFrame`` is cached in ``_decoded`` on the first
        call, so repeated calls to ``get_np()`` return the cached pixels
        without a second decode pass regardless of whether the frame came
        from ``VideoFile.get_frames()`` or ``VideoFile.get_frame()``.

        Display rotation is applied (matching FFmpeg/OpenCV), so a 90/270
        rotation swaps width and height. Channels are RGB; consumers expecting
        BGR (e.g. OpenCV, Ultralytics) must convert.

        Returns:
            ndarray: A NumPy array representing the video frame,
                     in the shape (height, width, channels).
        """
        from .video import _decode_video_frame, _frame_to_ndarray

        if self._decoded is None:
            self._decoded, _ = _decode_video_frame(
                self.video,
                self.frame,
                self.video_stream_index,
            )
        return _frame_to_ndarray(self._decoded)

    def read_bytes(self, format: str = "jpg") -> bytes:
        """
        Returns a video frame from the video file as image bytes.

        Uses the cached decoded frame when available (e.g. after ``get_np()``
        or for frames yielded by ``VideoFile.get_frames()``), avoiding a second
        decode pass.

        Args:
            format (str): The desired image format (e.g., 'jpg', 'png').
                          Defaults to 'jpg'.

        Returns:
            bytes: The encoded video frame as image bytes.
        """
        from PIL import Image as PilImage

        from .video import _image_format

        buf = BytesIO()
        PilImage.fromarray(self.get_np()).save(buf, format=_image_format(format))
        return buf.getvalue()

    def save(
        self,
        destination: str | os.PathLike[str],
        format: str = "jpg",
        client_config: dict | None = None,
        *,
        content_type: str | None = None,
        content_disposition: str | None = None,
        cache_control: str | None = None,
        content_encoding: str | None = None,
        metadata: dict[str, str] | None = None,
        write_options: dict[str, Any] | None = None,
    ) -> "ImageFile":
        """
        Saves the current video frame as an image file.

        Uses the cached decoded frame when available (e.g. after ``get_np()``
        or for frames yielded by ``VideoFile.get_frames()``), avoiding a second
        decode pass.

        If ``destination`` is a remote path, the image file will be uploaded
        to remote storage.

        Args:
            destination: Output directory path or URI (e.g. ``s3://…``, ``gs://…``).
            format: Image format (e.g., 'jpg', 'png'). Defaults to 'jpg'.
            client_config: Optional client configuration (e.g. credentials).
            content_type: ``Content-Type`` to set on the written object.
            content_disposition: ``Content-Disposition`` to set on the object.
            cache_control: ``Cache-Control`` to set on the object.
            content_encoding: ``Content-Encoding`` to set on the object.
            metadata: Custom key/value metadata to attach to the object.
            write_options: Raw, backend-native write kwargs merged after the
                normalized fields above.

        Returns:
            ImageFile: A Model representing the saved image file.
        """
        catalog = self.video._catalog
        if catalog is None:
            raise RuntimeError("Cannot save video frame: catalog is not set")

        destination = stringify_path(destination)
        image_bytes = self.read_bytes(format)
        extension = format.removeprefix(".")
        output_file = posixpath.join(
            destination, f"{self.video.get_file_stem()}_{self.frame:04d}.{extension}"
        )
        client, rel_path = self.video._resolve_destination(output_file, client_config)
        result = client.upload(
            image_bytes,
            rel_path,
            write_config=WriteConfig(
                content_type=content_type,
                content_disposition=content_disposition,
                cache_control=cache_control,
                content_encoding=content_encoding,
                metadata=metadata,
                write_options=write_options,
            ),
        )
        image = ImageFile(**result.model_dump())
        image._set_stream(catalog)
        return image


class VideoFragment(DataModel):
    """
    A data model for representing a video fragment.

    This model inherits from the `VideoFile` model and adds `start`
    and `end` attributes, which represent a specific fragment within a video file.
    It allows access to individual fragments and provides functionality for reading
    and saving video fragments as separate video files.

    Attributes:
        video (VideoFile): The video file containing the video fragment.
        start (float): The starting time of the video fragment in seconds.
        end (float): The ending time of the video fragment in seconds.
    """

    video: VideoFile
    start: float
    end: float

    def save(
        self,
        destination: str,
        format: str | None = None,
        client_config: dict | None = None,
        timeout: float | None = None,
        *,
        content_type: str | None = None,
        content_disposition: str | None = None,
        cache_control: str | None = None,
        content_encoding: str | None = None,
        metadata: dict[str, str] | None = None,
        write_options: dict[str, Any] | None = None,
    ) -> "VideoFile":
        """
        Saves the video fragment as a new video file.

        If ``destination`` is a remote path, the video file will be uploaded
        to remote storage.

        The output is named ``{stem}_{hash}_{start_ms}_{end_ms}.{format}``, where
        ``hash`` is derived from the source video's ``source`` and ``path``, so
        videos with the same name in different directories don't overwrite each
        other.

        Args:
            destination: Output directory path or URI (e.g. ``s3://…``, ``gs://…``).
            format: Output video format (e.g., 'mp4', 'avi').
                    If None, inferred from the file extension.
            client_config: Optional client configuration (e.g. credentials).
            timeout: FFmpeg subprocess timeout in seconds. If None, a timeout is
                computed from the fragment duration. Set to 0 to disable.
            content_type: ``Content-Type`` to set on the written object.
            content_disposition: ``Content-Disposition`` to set on the object.
            cache_control: ``Cache-Control`` to set on the object.
            content_encoding: ``Content-Encoding`` to set on the object.
            metadata: Custom key/value metadata to attach to the object.
            write_options: Raw, backend-native write kwargs merged after the
                normalized fields above.

        Returns:
            VideoFile: A Model representing the saved video file.
        """
        from .video import save_video_fragment

        return save_video_fragment(
            self.video,
            self.start,
            self.end,
            destination,
            format,
            client_config=client_config,
            timeout=timeout,
            write_config=WriteConfig(
                content_type=content_type,
                content_disposition=content_disposition,
                cache_control=cache_control,
                content_encoding=content_encoding,
                metadata=metadata,
                write_options=write_options,
            ),
        )


class Video(DataModel):
    """
    A data model representing metadata for a video file.

    Attributes:
        width (int): Display width in pixels (after stream rotation).
                     Defaults to -1 if unknown.
        height (int): Display height in pixels (after stream rotation).
                      Defaults to -1 if unknown.
        fps (float): The frame rate of the video (frames per second).
                     Defaults to -1.0 if unknown.
        duration (float): The total duration of the video in seconds.
                          Defaults to -1.0 if unknown.
        frames (int): The total number of frames in the video.
                      Defaults to -1 if unknown.
        format (str): The format of the video file (e.g., 'mp4', 'avi').
                      Defaults to an empty string.
        codec (str): The codec used for encoding the video. Defaults to an empty string.
    """

    width: int = Field(default=-1)
    height: int = Field(default=-1)
    fps: float = Field(default=-1.0)
    duration: float = Field(default=-1.0)
    frames: int = Field(default=-1)
    format: str = Field(default="")
    codec: str = Field(default="")


class Audio(DataModel):
    """
    A data model representing metadata for an audio file.

    Attributes:
        sample_rate (int): The sample rate of the audio (samples per second).
                          Defaults to -1 if unknown.
        channels (int): The number of audio channels. Defaults to -1 if unknown.
        duration (float): The total duration of the audio in seconds.
                         Defaults to -1.0 if unknown.
        samples (int): The total number of samples in the audio.
                      Defaults to -1 if unknown.
        format (str): The format of the audio file (e.g., 'wav', 'mp3').
                     Defaults to an empty string.
        codec (str): The codec used for encoding the audio. Defaults to an empty string.
        bit_rate (int): The bit rate of the audio in bits per second.
                       Defaults to -1 if unknown.
    """

    sample_rate: int = Field(default=-1)
    channels: int = Field(default=-1)
    duration: float = Field(default=-1.0)
    samples: int = Field(default=-1)
    format: str = Field(default="")
    codec: str = Field(default="")
    bit_rate: int = Field(default=-1)

    @staticmethod
    def get_channel_name(num_channels: int, channel_idx: int) -> str:
        """Map channel index to meaningful name based on common audio formats"""
        channel_mappings = {
            1: ["Mono"],
            2: ["Left", "Right"],
            4: ["W", "X", "Y", "Z"],  # First-order Ambisonics
            6: ["FL", "FR", "FC", "LFE", "BL", "BR"],  # 5.1 surround
            8: ["FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR"],  # 7.1 surround
        }

        if num_channels in channel_mappings:
            channels = channel_mappings[num_channels]
            if 0 <= channel_idx < len(channels):
                return channels[channel_idx]

        return f"Ch{channel_idx + 1}"


class ArrowRow(DataModel):
    """`DataModel` for reading row from Arrow-supported file."""

    file: File
    index: int
    kwargs: dict

    @contextmanager
    def open(self):
        """Stream row contents from indexed file."""
        self.file._raise_if_deleted()
        from pyarrow.csv import ParseOptions, ReadOptions
        from pyarrow.dataset import CsvFileFormat

        from datachain.lib.arrow import file_dataset, fix_pyarrow_format
        from datachain.lib.lance_io import LanceTableDataset, open_lance_dataset
        from datachain.utils import safe_closing

        kwargs = dict(self.kwargs)
        if tbl := kwargs.pop("lance_table", None):
            ds: Any = LanceTableDataset(open_lance_dataset(self.file, tbl))
            yield next(ds.take([self.index]).to_reader())
            return
        if csv := kwargs.pop("csv", None):
            parse = ParseOptions(**csv["parse_options"])
            if csv.get("skip_invalid_rows"):
                parse.invalid_row_handler = lambda _row: "skip"
            kwargs["format"] = fix_pyarrow_format(
                CsvFileFormat(
                    read_options=ReadOptions(**csv["read_options"]),
                    parse_options=parse,
                ),
                parse,
            )

        if self.file._caching_enabled and not self.file.location:
            self.file.ensure_cached()
        with safe_closing(file_dataset(self.file, kwargs)) as ds:
            yield next(ds.take([self.index]).to_reader())

    def read(self):
        """Returns row contents as dict.

        Best effort, with no guarantee to match the stored row: it parses the
        file again from the start up to this row, and not every reader option is
        kept, e.g. column types.
        """
        from datachain.lib.arrow import column_values, json_columns

        with self.open() as record_batch:
            names = json_columns(record_batch.schema)
            return {
                name: column_values(column, name in names)[0]
                for name, column in zip(
                    record_batch.schema.names, record_batch.columns, strict=True
                )
            }


def get_file_type(type_: FileType = "binary") -> type[File]:
    file: type[File] = File
    if type_ == "text":
        file = TextFile
    elif type_ == "image":
        file = ImageFile  # type: ignore[assignment]
    elif type_ == "video":
        file = VideoFile
    elif type_ == "audio":
        file = AudioFile

    return file


_FILE_BEARING_FIELDS: MutableMapping[type[BaseModel], tuple[str, ...]] = (
    weakref.WeakKeyDictionary()
)


def _file_bearing_fields(model: type[BaseModel]) -> tuple[str, ...]:
    if (cached := _FILE_BEARING_FIELDS.get(model)) is not None:
        return cached
    fields = tuple(
        name
        for name, finfo in model.model_fields.items()
        if finfo.annotation is not None
        and annotation_contains_type(finfo.annotation, File)
    )
    if getattr(model, "__pydantic_complete__", True):
        _FILE_BEARING_FIELDS[model] = fields
    return fields


def _set_file_stream(
    obj: Any,
    catalog: "Catalog",
    cache: bool = False,
    download_cb: Callback = DEFAULT_CALLBACK,
    _seen: set[int] | None = None,
) -> None:
    seen = _seen if _seen is not None else set()
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, File):
        obj._set_stream(catalog, caching_enabled=cache, download_cb=download_cb)
    if isinstance(obj, BaseModel):
        for field in _file_bearing_fields(type(obj)):
            _set_file_stream(getattr(obj, field), catalog, cache, download_cb, seen)
    elif isinstance(obj, Mapping):
        for key, value in obj.items():
            _set_file_stream(key, catalog, cache, download_cb, seen)
            _set_file_stream(value, catalog, cache, download_cb, seen)
    elif isinstance(obj, (set, Sequence)) and not isinstance(obj, (str, bytes)):
        for value in obj:
            _set_file_stream(value, catalog, cache, download_cb, seen)


def _noop_file_stream_setter(
    objs: Sequence[Any],
    catalog: "Catalog",
    cache: bool = False,
    download_cb: Callback = DEFAULT_CALLBACK,
) -> None:
    return


def make_file_stream_setter(
    schema: SignalSchema,
) -> Callable[..., None]:
    """Compile a per-row setter attaching catalog streams to ``File``s in ``schema``."""
    targets = tuple(
        (i, name in schema.setup_func)
        for i, (name, anno) in enumerate(schema.values.items())
        if name in schema.setup_func or annotation_contains_type(anno, File)
    )
    if not targets:
        return _noop_file_stream_setter

    def _apply(
        objs: Sequence[Any],
        catalog: "Catalog",
        cache: bool = False,
        download_cb: Callback = DEFAULT_CALLBACK,
    ) -> None:
        for i, is_setup in targets:
            obj = objs[i]
            if not is_setup or isinstance(obj, BaseModel):
                _set_file_stream(obj, catalog, cache, download_cb)

    return _apply


def get_file_signal(schema: SignalSchema) -> str | None:
    """Return the first top-level ``File`` signal name in ``schema``, if any."""
    return next(
        (
            name
            for name, node in schema.graph.roots.items()
            if node.kind == "model"
            and node.model_cls is not None
            and issubclass(node.model_cls, File)
        ),
        None,
    )


def clone_without_file_signals(schema: SignalSchema) -> SignalSchema:
    """Return a copy of ``schema`` dropping legacy top-level flat ``File`` fields."""
    base = File._datachain_column_types.keys() - inherited_added_fields(File)
    drop = File._datachain_column_types.keys() if base <= schema.values.keys() else base
    return SignalSchema({k: v for k, v in schema.values.items() if k not in drop})
