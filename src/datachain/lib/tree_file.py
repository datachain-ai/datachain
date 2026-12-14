"""Structured directory-tree `File` subclass with relative path, mode, and digest."""

import os
import re
import tempfile
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import Field, field_validator

from datachain.client.writeconfig import WriteConfig
from datachain.lib.file import _UNSET, File, FileError, _UnsetType
from datachain.lib.file_export import ExportPlacement, _atomic_write_local, _sha256_copy

if TYPE_CHECKING:
    from datachain.client.fsspec import Client

_SHA256_DIGEST_RE = re.compile(r"\Asha256:[0-9a-f]{64}\Z")


class TreeFile(File):
    """`File` subclass for files in a structured directory tree.

    `DataChain.to_storage` defaults to `placement="relpath"`, writing each
    file to `<output>/<relpath>`. If `digest` is set, export verifies the
    SHA-256 checksum and raises `FileError` on mismatch.

    Attributes:
        relpath (str): Relative destination path inside an exported tree.
        mode (int | None): Optional POSIX mode (e.g. `0o755`), applied when
            writing a local POSIX copy.
        digest (str | None): Optional `"sha256:<hex>"` digest. Cleared when
            `resolve()` sees changed metadata (`etag`/`version`/`md5`/`size`)
            or on write open.
    """

    relpath: str = Field(default="")
    mode: int | None = Field(default=None)
    digest: str | None = Field(default=None)

    _hidden_fields: ClassVar[list[str]] = [*File._hidden_fields, "mode"]

    @field_validator("mode", mode="before")
    @classmethod
    def validate_mode_type(cls, v: Any) -> Any:
        if v is not None and (isinstance(v, bool) or not isinstance(v, int)):
            raise ValueError(
                f"TreeFile.mode must be an integer, got {type(v).__name__}: {v!r}"
            )
        return v

    @field_validator("mode")
    @classmethod
    def validate_mode(cls, v: int | None) -> int | None:
        if v is not None and v < 0:
            raise ValueError(f"TreeFile.mode must be non-negative, got: {v!r}")
        return v

    @field_validator("digest")
    @classmethod
    def validate_digest(cls, v: str | None) -> str | None:
        if v is not None and not _SHA256_DIGEST_RE.fullmatch(v):
            raise ValueError(
                "TreeFile.digest must match 'sha256:<64 lowercase hex chars>', "
                f"got: {v!r}"
            )
        return v

    def as_tree_file(
        self,
        relpath: str,
        *,
        mode: int | _UnsetType | None = _UNSET,
        digest: str | _UnsetType | None = _UNSET,
    ) -> "TreeFile":
        return super().as_tree_file(
            relpath,
            mode=self.mode if isinstance(mode, _UnsetType) else mode,
            digest=self.digest if isinstance(digest, _UnsetType) else digest,
        )

    def _on_write_open(self) -> None:
        self.digest = None

    def _on_resolve_updates(self, updates: dict[str, Any]) -> None:
        if (
            updates["etag"] != self.etag
            or updates["version"] != self.version
            or ("md5" in updates and updates["md5"] != self.md5)
            or updates["size"] != self.size
        ):
            updates["digest"] = None

    def _resolve_placement(self, placement: ExportPlacement | None) -> ExportPlacement:
        return "relpath" if placement is None else placement

    def _get_destination_suffix(self, placement: ExportPlacement | None = None) -> str:
        resolved = self._resolve_placement(placement)
        if resolved == "relpath":
            from datachain.client.local import FileClient

            FileClient.validate_file_path(self.relpath)
            return self.relpath.replace("\\", "/") if os.name == "nt" else self.relpath
        if resolved == "etag" and not self.etag:
            raise ValueError("placement='etag' requires non-empty file etag")
        return super()._get_destination_suffix(resolved)

    def _get_export_suffix(self, output_str: str, placement: ExportPlacement) -> str:
        try:
            return self._get_destination_suffix(placement)
        except ValueError as exc:
            if placement == "relpath":
                raise FileError(str(exc), output_str, self.relpath) from None
            raise

    def _verify_file_digest(self, path: str) -> None:
        if self.digest is not None:
            with open(path, "rb") as fh:
                self._check_digest(_sha256_copy(fh))

    def content_digest(self) -> str:
        """Return the `"sha256:<hex>"` content digest.

        Reuses `self.digest` only when the file is pinned to an immutable
        storage version; otherwise streams and hashes the file bytes.
        """
        self._raise_if_deleted()
        if (
            self.digest is not None
            and _SHA256_DIGEST_RE.fullmatch(self.digest)
            and self.source
        ):
            from datachain.client.fsspec import Client

            if Client.get_implementation(self.source).is_pinned(self):
                return self.digest
        return super().content_digest()

    def _check_digest(self, actual: str) -> None:
        if self.digest is not None and actual != self.digest:
            raise FileError(
                f"Digest mismatch: expected {self.digest}, got {actual}",
                self.source,
                self.path,
            )

    def _export_copy(
        self,
        client: "Client",
        dst: str,
        client_config: dict | None,
        write_kwargs: dict[str, Any],
    ) -> None:
        if client.PREFIX != "file://":
            self._check_cloud_virtual_backing(dst)
            if self.digest is None:
                File.save(self, dst, client_config=client_config, **write_kwargs)
                return
            with tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024) as buf:
                with File.open(self, mode="rb") as src:
                    self._check_digest(_sha256_copy(src, buf))
                buf.seek(0)
                dst_client, rel_path = self._resolve_destination(dst, client_config)
                dst_client.upload(
                    buf,  # type: ignore[arg-type]
                    rel_path,
                    write_config=WriteConfig(**write_kwargs),
                )
            return

        if self.mode is not None and (
            isinstance(self.mode, bool)
            or not isinstance(self.mode, int)
            or self.mode < 0
        ):
            raise ValueError(
                f"TreeFile.mode must be a non-negative integer, got: {self.mode!r}"
            )

        with File.open(self, mode="rb") as src:
            if self._local_target_is_source(dst):
                if os.path.islink(dst) and self.get_local_path() is not None:
                    src_hash = _sha256_copy(src)
                    with open(dst, "rb") as dst_fh:
                        dst_hash = _sha256_copy(dst_fh)
                    if src_hash != dst_hash:
                        raise FileError(
                            "Cannot overwrite source symlink with different "
                            "cached bytes",
                            self.source,
                            self.path,
                        )
                    if self.digest is not None:
                        self._check_digest(dst_hash)
                elif self.digest is not None:
                    self._check_digest(_sha256_copy(src))
                return
            _atomic_write_local(
                src,
                dst,
                target_mode=self.mode & 0o777 if self.mode is not None else None,
                digest_check=self._check_digest if self.digest is not None else None,
            )
