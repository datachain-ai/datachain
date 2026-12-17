"""Publish a staged file to its target, in full or not at all."""

import errno
import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, Any

from fsspec.implementations.local import LocalFileSystem

from datachain.client.azure import AzureClient
from datachain.client.gcs import GCSClient
from datachain.client.local import FileClient
from datachain.client.s3 import ClientS3
from datachain.lib.file import File

if TYPE_CHECKING:
    from datachain.client import Client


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
def staged_file(
    target: File,
    fs_kwargs: dict[str, Any] | None,
    *,
    mode: str = "overwrite",
) -> Iterator[str]:
    """Yield a local path to write the file to. Once written in full, it replaces
    a local target in one step, or is uploaded, which object stores show only
    once complete."""
    client = target_client(target, fs_kwargs)
    if mode == "create":
        check_create_target(target, client)
    fs, path, uri = client.fs, target.get_fs_path(), client.get_uri(target.path)
    local = isinstance(fs, LocalFileSystem)
    if local:
        path = os.path.realpath(path) if mode == "overwrite" else os.path.abspath(path)
        staging = os.path.dirname(path)
        os.makedirs(staging, exist_ok=True)
    else:
        staging = client.cache.tmp_dir
    with tempfile.TemporaryDirectory(
        prefix=".datachain-staging-", dir=staging
    ) as tmp_dir:
        staged = os.path.join(tmp_dir, "data")
        yield staged
        if local:
            if mode == "overwrite":
                with suppress(OSError):
                    os.chmod(staged, os.stat(path).st_mode & 0o777)
                os.replace(staged, path)
            else:
                _link_or_copy(staged, path, uri)
        else:
            with open(staged, "rb") as src:
                dst = None
                try:
                    dst = fs.open(path, "xb" if mode == "create" else "wb")
                    bs = getattr(dst, "blocksize", None)
                    step = bs if isinstance(bs, int) and bs > 0 else 8 << 20
                    while chunk := src.read(step):
                        dst.write(chunk)
                    dst.close()
                except BaseException as exc:
                    if dst is not None:
                        dst.closed = True
                    if abort := getattr(dst, "_abort_mpu", None):
                        with suppress(Exception):
                            abort()
                    if mode == "create" and _is_create_conflict(exc):
                        raise FileExistsError(
                            errno.EEXIST, "File already exists", uri
                        ) from exc
                    raise
            with suppress(Exception):
                fs.invalidate_cache(path)
