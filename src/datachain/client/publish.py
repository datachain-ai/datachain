"""Publish a staged file to its target, in full or not at all."""

import errno
import hashlib
import os
import posixpath
import re
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, Any, BinaryIO

from fsspec.implementations.local import LocalFileSystem

from datachain.client import Client
from datachain.client.azure import AzureClient
from datachain.client.gcs import GCSClient
from datachain.client.local import FileClient
from datachain.client.s3 import ClientS3
from datachain.error import DataChainError
from datachain.lib.external_storage import blob_sha1
from datachain.lib.file import File

if TYPE_CHECKING:
    from datachain.dataset import StorageURI
    from datachain.lib.external import ExternalDatasetWrite
    from datachain.query import Session


def target_client(target: File, fs_kwargs: dict[str, Any] | None) -> "Client":
    catalog = target._catalog
    assert catalog is not None
    if fs_kwargs:
        merged = {**catalog.client_config_for(target.source), **fs_kwargs}
        catalog = catalog.copy()
        catalog.client_config = merged
        catalog.source_client_configs = {
            **catalog.source_client_configs,
            target.source: merged,
        }
        target._set_stream(catalog)
    return catalog.get_client(target.source)


def is_dir_target(uri: str) -> bool:
    return uri.endswith("/") or (
        uri.endswith(os.sep) and Client.get_implementation(uri) is FileClient
    )


def _split_target(uri: str) -> tuple["StorageURI", str]:
    if not uri or "\x00" in uri:
        raise ValueError(f"Invalid write target: {uri!r}")
    client_cls = Client.get_implementation(uri)
    if client_cls is FileClient:
        scheme, sep, path = uri.partition("://")
        if sep and scheme.lower() == "file":
            if not path.startswith("/"):
                raise ValueError(f"Invalid write target: {uri!r}")
            uri = FileClient.PREFIX + path
        stripped = uri.removeprefix("file://").rstrip("/" + os.sep)
        _, rest = os.path.splitdrive(stripped)
        raw_parts = (rest.replace("\\", "/") if os.name == "nt" else rest).split("/")
        if os.path.basename(stripped) in ("", ".", "..") or (sep and ".." in raw_parts):
            raise ValueError(f"Invalid write target: {uri!r}")
        if not sep and ".." in raw_parts:
            parent, base = os.path.split(os.path.expanduser(stripped))
            uri = os.path.join(os.path.realpath(parent), base)
        else:
            uri = uri.rstrip("/" + os.sep)
    client_cls.validate_source(uri)
    name, key = client_cls.split_url(uri)
    key = key.rstrip("/")
    if (
        not name
        or not key
        or key.startswith("/")
        or any(part in (".", "..") for part in key.split("/"))
    ):
        raise ValueError(f"Invalid write target: {uri!r}")
    return client_cls.storage_uri(name), key


def target_ext(target: File | str) -> str:
    """Return the lowercase suffix when it starts with an ASCII letter."""
    key = target.path if isinstance(target, File) else _split_target(target)[1]
    ext = posixpath.splitext(key)[1]
    return ext.lower() if len(ext) > 1 and ext[1].isascii() and ext[1].isalpha() else ""


def target_file(uri: str, *, dirs: bool = False) -> File:
    if not dirs and is_dir_target(uri):
        raise ValueError(f"Invalid write target: {uri!r}")
    source, key = _split_target(uri)
    return File(source=source, path=key)


def write_target(
    path: str | os.PathLike[str], session: "Session", *, dirs: bool = False
) -> File:
    target = target_file(os.fspath(path), dirs=dirs)
    target._set_stream(session.catalog)
    return target


def check_create_target(target: File, client: "Client") -> None:
    if not isinstance(client, (FileClient, ClientS3, GCSClient, AzureClient)):
        raise ValueError(f"Unsupported storage backend: {client.PREFIX!r}")  # noqa: TRY004
    if isinstance(client, GCSClient):
        from fsspec.asyn import get_loop, sync

        uri = client.get_uri(target.path)
        if "?" in target.path or "#" in target.path:
            raise ValueError(
                f"GCS keys containing '?' or '#' are not supported: {uri!r}"
            )
        is_zonal = getattr(client.fs, "_is_zonal_bucket", None)
        if is_zonal and sync(get_loop(), is_zonal, client.name):
            raise ValueError(f"GCS zonal buckets are not supported: {uri!r}")


def _is_create_conflict(exc: BaseException) -> bool:
    cause = exc.__cause__
    resp = getattr(cause, "response", None)
    status = getattr(cause, "status_code", None) or (
        resp.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if isinstance(resp, dict)
        else None
    )
    return (
        isinstance(exc, FileExistsError)
        or status in (409, 412)
        or any(
            tok in f"{exc} {cause}"
            for tok in ("PreconditionFailed", "ConditionNotMet", "BlobAlreadyExists")
        )
    )


_HEX_MD5_RE = re.compile(r"^[0-9a-f]{32}\Z", re.IGNORECASE)


def _extract_upload_etag(stream: Any, captured_etag: str | None = None) -> str | None:
    for raw in (captured_etag, getattr(stream, "etag", None)):
        if isinstance(raw, str) and (etag := raw.strip('"')):
            return etag
    parts = getattr(stream, "parts", None)
    if isinstance(parts, list) and parts:
        etags = [
            p["ETag"].strip('"')
            for p in parts
            if isinstance(p, dict) and isinstance(p.get("ETag"), str)
        ]
        if len(etags) == len(parts) and all(_HEX_MD5_RE.fullmatch(e) for e in etags):
            digest = hashlib.md5(
                b"".join(bytes.fromhex(e) for e in etags), usedforsecurity=False
            ).hexdigest()
            return f"{digest}-{len(parts)}"
    return None


def _s3_uses_non_md5_sse(client: "Client") -> bool:
    extra = getattr(getattr(client, "fs", None), "s3_additional_kwargs", None)
    if not isinstance(extra, dict):
        return False
    return extra.get("ServerSideEncryption") == "aws:kms" or bool(
        extra.get("SSECustomerAlgorithm")
    )


def _verify_saved_pin(
    client: "Client",
    path: str,
    info: File,
    size: int,
    *,
    expected_etag: str | None = None,
    expected_md5: str | None = None,
) -> None:
    mismatch: tuple[str, Any, Any] | None = None
    actual_etag = info.etag.strip('"') if info.etag else ""
    if info.size != size:
        mismatch = ("size", size, info.size)
    elif expected_etag:
        if actual_etag != expected_etag:
            mismatch = ("ETag", expected_etag, actual_etag)
    elif expected_md5:
        if info.md5:
            if info.md5.lower() != expected_md5.lower():
                mismatch = ("MD5", expected_md5, info.md5)
        elif (
            isinstance(client, ClientS3)
            and actual_etag
            and not _s3_uses_non_md5_sse(client)
            and actual_etag.lower() != expected_md5.lower()
        ):
            mismatch = ("ETag", expected_md5, actual_etag)
    if mismatch is not None:
        label, expected, actual = mismatch
        raise DataChainError(
            f"Saved file {client.get_uri(path)!r} changed during publish "
            f"(expected {label} {expected!r}, got {actual!r})"
        )


def written_file_info(
    client: "Client",
    path: str,
    size: int,
    version_id: str | None = None,
    *,
    is_save: bool = False,
    expected_etag: str | None = None,
    expected_md5: str | None = None,
) -> File:
    try:
        info = client.get_file_info(path, version_id=version_id)
    except PermissionError:
        etag = (expected_etag or "").strip('"')
        # A saved dataset needs a content pin even with write-only credentials.
        if is_save and not version_id and not etag:
            raise
        return File(
            source=client.uri,
            path=path,
            size=size,
            etag=etag,
            version=version_id or "",
        )
    if is_save and not version_id:
        _verify_saved_pin(
            client,
            path,
            info,
            size,
            expected_etag=expected_etag,
            expected_md5=expected_md5,
        )
    if version_id and not info.version:
        return info.model_copy(update={"version": version_id})
    return info


def _abort_upload(stream: Any) -> None:
    if discard := getattr(stream, "discard", None):
        with suppress(Exception):
            discard()
    # Closing an fsspec upload would flush and commit its final block.
    stream.closed = True


def _link_or_copy(staged: str, path: str, uri: str) -> None:
    try:
        try:
            os.link(staged, path)
        except OSError as exc:
            if exc.errno not in (
                errno.EPERM,
                errno.ENOTSUP,
                errno.EOPNOTSUPP,
                errno.EXDEV,
            ):
                raise
            _copy_new(staged, path)
    except FileExistsError as exc:
        raise FileExistsError(errno.EEXIST, "File already exists", uri) from exc


def _copy_new(src_path: str, dst: str) -> None:
    with open(src_path, "rb") as src:
        out = open(dst, "xb")  # noqa: SIM115
        stat = os.fstat(out.fileno())
        try:
            with out:
                shutil.copyfileobj(src, out)
        except BaseException:
            with suppress(OSError):
                if os.path.samestat(stat, os.stat(dst)):
                    os.remove(dst)
            raise


@contextmanager
def staged_stream(target: BinaryIO) -> Iterator[BinaryIO]:
    with tempfile.TemporaryFile() as staged:
        yield staged
        staged.seek(0)
        shutil.copyfileobj(staged, target)


def _publish_remote(
    target: File,
    client: "Client",
    path: str,
    uri: str,
    staged: str,
    mode: str,
    save: "ExternalDatasetWrite | None",
) -> File:
    fs = client.fs
    staged_md5 = hashlib.md5(usedforsecurity=False) if save is not None else None
    captured_etag: str | None = None
    with open(staged, "rb") as src:
        dst = None
        try:
            dst = fs.open(path, "xb" if mode == "create" else "wb")
            if save is not None and callable(call_s3 := getattr(dst, "_call_s3", None)):

                def _capture_s3(
                    method: str, *args: Any, _orig: Any = call_s3, **kw: Any
                ) -> Any:
                    nonlocal captured_etag
                    res = _orig(method, *args, **kw)
                    if (
                        method in ("put_object", "complete_multipart_upload")
                        and isinstance(res, dict)
                        and isinstance(etag := res.get("ETag"), str)
                        and (clean := etag.strip('"'))
                    ):
                        captured_etag = clean
                    return res

                dst._call_s3 = _capture_s3
            bs = getattr(dst, "blocksize", None)
            step = bs if isinstance(bs, int) and bs > 0 else 8 << 20
            if staged_md5 is not None:
                while buf := src.read(step):
                    staged_md5.update(buf)
                    dst.write(buf)
            else:
                shutil.copyfileobj(src, dst, step)
            dst.close()
        except BaseException as exc:
            if dst is not None:
                _abort_upload(dst)
            if mode == "create" and _is_create_conflict(exc):
                raise FileExistsError(errno.EEXIST, "File already exists", uri) from exc
            raise
    if save is not None:
        save.published_uri = uri
    ver = ClientS3.clean_s3_version(target._extract_write_version(dst))
    upload_etag = _extract_upload_etag(dst, captured_etag) if save is not None else None
    with suppress(Exception):
        fs.invalidate_cache(path)
    info_ver = ver if ver and client._is_version_aware() else None
    return written_file_info(
        client,
        target.path,
        os.path.getsize(staged),
        info_ver,
        is_save=save is not None,
        expected_etag=upload_etag,
        expected_md5=staged_md5.hexdigest() if staged_md5 is not None else None,
    )


@contextmanager
def staged_file(
    target: File,
    fs_kwargs: dict[str, Any] | None,
    *,
    mode: str = "overwrite",
    save: "ExternalDatasetWrite | None" = None,
    committed: list[File],
) -> Iterator[str]:
    """Yield a local path to write the file to. Once written in full, it replaces
    a local target in one step, or is uploaded, which object stores show only
    once complete."""
    if mode not in ("overwrite", "create"):
        raise ValueError(f"Unsupported write mode: {mode!r}")
    client = target_client(target, fs_kwargs)
    if mode == "create" and save is None:
        check_create_target(target, client)
    fs, path, uri = client.fs, target.get_fs_path(), client.get_uri(target.path)
    local = isinstance(fs, LocalFileSystem)
    if local:
        path = os.path.realpath(path) if mode == "overwrite" else os.path.abspath(path)
        staging = os.path.dirname(path)
        try:
            os.makedirs(staging, exist_ok=True)
        except FileExistsError as exc:
            if os.path.isfile(staging):
                raise FileExistsError(
                    errno.EEXIST, "Target exists and is a file", staging
                ) from exc
            raise
    else:
        staging = client.cache.tmp_dir
    with tempfile.TemporaryDirectory(
        prefix=".datachain-staging-", dir=staging
    ) as tmp_dir:
        staged = os.path.join(tmp_dir, "data")
        yield staged
        if local:
            pin_stat = os.stat(staged) if save is not None else None
            sha = blob_sha1(staged) if save is not None else ""
            if mode == "overwrite":
                with suppress(OSError):
                    os.chmod(staged, os.stat(path).st_mode & 0o777)
                os.replace(staged, path)
            else:
                _link_or_copy(staged, path, uri)
            if save is not None:
                save.published_uri = uri
            st = pin_stat or os.stat(path)
            info = client.info_to_file(
                {"size": st.st_size, "mtime": st.st_mtime}, target.path
            )
            if sha:
                info = info.model_copy(
                    update={"etag": f"git:{sha}", "version": info.etag}
                )
        else:
            info = _publish_remote(target, client, path, uri, staged, mode, save)
        info._set_stream(target._catalog)  # type: ignore[arg-type]
        committed.append(info)
