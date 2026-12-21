import errno
import hashlib
import os
import re
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote, unquote_to_bytes

from datachain.fs.utils import (
    _URI_SCHEME_RE,
    is_subpath,
    is_win_local_path,
    path_to_fsspec_uri,
)

_GIT_HEX_RE = re.compile(r"^[0-9a-f]{40}\Z")
_FILES_STORAGE_KEYS = frozenset({"format", "files", "partitioning", "options"})
_REMOTE_FILE_SCHEMES = ("s3://", "gs://", "az://", "hf://")
# A Hive directory's value for null, as Hive, Spark and pyarrow write it.
HIVE_NULL = "__HIVE_DEFAULT_PARTITION__"


def is_relative_storage_uri(uri: str) -> bool:
    return not _URI_SCHEME_RE.match(uri) or is_win_local_path(uri)


def is_local_storage_uri(uri: str) -> bool:
    return uri.lower().startswith(("file://", "local://")) or is_relative_storage_uri(
        uri
    )


def hive_dirs(uri: str) -> dict[str, bytes | None]:
    """The URL-decoded `key=value` directories directly above a file, below the
    URI's authority, outermost first; None for the null value."""
    m = _URI_SCHEME_RE.match(uri)
    out: dict[str, bytes | None] = {}
    for seg in reversed((uri[m.end() :].split("/")[1:] if m else uri.split("/"))[:-1]):
        key, eq, value = seg.partition("=")
        if not (eq and key) or (key := unquote(key)) in out:
            break
        out[key] = None if (v := unquote_to_bytes(value)) == HIVE_NULL.encode() else v
    return dict(reversed(out.items()))


def is_portable_relpath(rel_path: str) -> bool:
    return (
        isinstance(rel_path, str)
        and "\\" not in rel_path
        and all(
            p not in ("", ".", "..")
            and (len(p) < 2 or not p[0].isalpha() or p[1] != ":")
            for p in rel_path.split("/")
        )
    )


def _in_project(path: str, root: str) -> bool:
    p, r = os.path.abspath(path), os.path.abspath(root)
    real_r = os.path.realpath(r)
    return (is_subpath(r, p) or is_subpath(real_r, p)) and is_subpath(
        real_r, os.path.realpath(p)
    )


def local_storage_uri(abs_path: str, project_root: str | None) -> str:
    norm_path = os.path.abspath(abs_path)
    if project_root and _in_project(norm_path, project_root):
        root_abs = os.path.abspath(project_root)
        base = (
            root_abs if is_subpath(root_abs, norm_path) else os.path.realpath(root_abs)
        )
        rel = Path(os.path.relpath(norm_path, base)).as_posix()
        if is_portable_relpath(rel):
            return rel
    return path_to_fsspec_uri(os.path.realpath(norm_path))


def resolve_storage_uri(uri: str, project_root: str | None) -> str:
    if not is_relative_storage_uri(uri):
        if uri.lower().startswith("local://"):
            return "file://" + uri[len("local://") :]
        return uri
    if not is_portable_relpath(uri):
        raise ValueError(f"Invalid portable relative storage path: {uri!r}")
    p = os.path.abspath(os.path.join(project_root or "", *PurePosixPath(uri).parts))
    if not (project_root and _in_project(p, project_root)):
        raise ValueError(f"Relative storage path {uri!r} resolves outside project root")
    return path_to_fsspec_uri(p)


def stat_and_blob_sha1(path: str) -> tuple[int, float, str]:
    """Return ``(size, mtime, git_blob_sha1)`` from one open file descriptor.

    Re-checks ``os.fstat`` after hashing and raises ``OSError`` if size or mtime
    changed mid-hash.
    """
    with open(path, "rb") as f:
        st_before = os.fstat(f.fileno())
        hdr = f"blob {st_before.st_size}\0".encode()
        h = hashlib.sha1(hdr, usedforsecurity=False)
        read_bytes = 0
        while chunk := f.read(1 << 20):
            read_bytes += len(chunk)
            h.update(chunk)
        st_after = os.fstat(f.fileno())
        if (
            st_after.st_size != st_before.st_size
            or st_after.st_mtime != st_before.st_mtime
            or st_after.st_mtime_ns != st_before.st_mtime_ns
            or read_bytes != st_before.st_size
        ):
            raise OSError(
                errno.EAGAIN,
                f"File changed while hashing: {path!r}",
                path,
            )
        return st_before.st_size, st_before.st_mtime, h.hexdigest()


def blob_sha1(path: str) -> str:
    return stat_and_blob_sha1(path)[2]


def _check_local_uri(
    uri: str, allow_local: bool, local_error: Exception | None
) -> bool:
    if not allow_local:
        raise local_error or ValueError("Invalid dataset version storage descriptor")
    lower = uri.lower()
    if lower.startswith("file://"):
        return bool(uri[7:].strip("/"))
    if lower.startswith("local://"):
        return bool(uri[8:].strip("/"))
    return is_portable_relpath(uri)


def _validate_lance_table(
    storage: dict[str, Any],
    fmt: str,
    *,
    complete: bool,
    allow_local: bool,
    local_error: Exception | None,
) -> None:
    tbl = storage["table"]
    if (
        fmt != "lance"
        or set(storage) != {"format", "table"}
        or not isinstance(tbl, dict)
        or (not tbl and complete)
    ):
        raise ValueError("Invalid dataset version storage descriptor")
    if not tbl:
        return
    uri, ver, ts = tbl.get("uri"), tbl.get("version"), tbl.get("timestamp")
    if (
        set(tbl) != {"uri", "version", "timestamp"}
        or not isinstance(uri, str)
        or not uri
        or type(ver) is not int
        or ver < 1
        or not isinstance(ts, str)
        or "T" not in ts.upper()
    ):
        raise ValueError("Invalid dataset version storage descriptor")
    try:
        datetime.fromisoformat(ts)
    except ValueError as exc:
        raise ValueError("Invalid dataset version storage descriptor") from exc
    ok = (
        _check_local_uri(uri, allow_local, local_error)
        if is_local_storage_uri(uri)
        else uri.lower().startswith(("s3://", "gs://", "az://"))
        and bool(uri.split("://", 1)[1].strip("/"))
    )
    if not ok:
        raise ValueError("Invalid dataset version storage descriptor")


def validate_storage(
    storage: Any,
    *,
    complete: bool = False,
    allow_local: bool = True,
    local_error: Exception | None = None,
) -> None:
    if (
        not isinstance(storage, dict)
        or not isinstance(fmt := storage.get("format"), str)
        or not fmt
    ):
        raise ValueError("Invalid dataset version storage descriptor")
    if "table" in storage:
        _validate_lance_table(
            storage, fmt, complete=complete, allow_local=allow_local,
            local_error=local_error,
        )  # fmt: skip
        return
    if (
        not set(storage) <= _FILES_STORAGE_KEYS
        or not isinstance(storage.get("files"), list)
        or (complete and not storage["files"])
    ):
        raise ValueError("Invalid dataset version storage descriptor")
    opts = storage.get("options")
    if opts is not None and not (fmt in ("csv", "tsv") and isinstance(opts, dict)):
        raise ValueError("Invalid dataset version storage descriptor")
    part = storage.get("partitioning")
    fields = part.get("fields") if isinstance(part, dict) else None
    if part is not None and not (
        fmt == "parquet"
        and part == {"flavor": "hive", "fields": fields}
        and isinstance(fields, list)
        and all(isinstance(f, str) and f for f in fields)
        and 0 < len(set(fields)) == len(fields)
    ):
        raise ValueError("Invalid dataset version storage descriptor")
    seen: set[str] = set()
    for entry in storage["files"]:
        uri = entry.get("uri") if isinstance(entry, dict) else None
        if (
            not isinstance(uri, str)
            or not uri
            or uri in seen
            or type(entry.get("size")) is not int
            or entry["size"] < 0
            or not set(entry) <= {"uri", "size", "etag", "version", "mtime"}
            or not all(
                entry.get(k) is None or isinstance(entry[k], str)
                for k in ("etag", "version", "mtime")
            )
        ):
            raise ValueError("Invalid dataset version storage descriptor")
        seen.add(uri)
        etag, ver = entry.get("etag") or "", entry.get("version") or ""
        if is_local_storage_uri(uri):
            path_ok = _check_local_uri(uri, allow_local, local_error)
            pin_ok = (
                bool(etag)
                and not ver
                and (
                    not etag.startswith("git:") or bool(_GIT_HEX_RE.fullmatch(etag[4:]))
                )
            )
        else:
            path_ok = uri.lower().startswith(_REMOTE_FILE_SCHEMES) and bool(
                uri.split("://", 1)[1].strip("/")
            )
            pin_ok = bool(etag or (ver and ver != "null")) and not (
                uri.lower().startswith("hf://")
                and ver
                and not _GIT_HEX_RE.fullmatch(ver)
            )
        if not (path_ok and pin_ok and set(fields or ()) <= hive_dirs(uri).keys()):
            raise ValueError("Invalid dataset version storage descriptor")
