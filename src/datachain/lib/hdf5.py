"""General-purpose lazy HDF5 reader with auto-detected layouts.

An `Hdf5Group` points at one group inside an HDF5 file (root `/` or a subgroup)
and carries only its metadata. Dataset values are read on demand: every read
opens the file read-only, slices the requested rows, and closes it again, so no
`h5py.File` handle is ever kept on a model, shared between calls, or inherited
by forked worker processes.
"""

import errno
import io
import json
import logging
import math
import os
import posixpath
import re
import ssl
from collections import OrderedDict, deque
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field

from datachain.lib.data_model import DataModel
from datachain.lib.file import File, FileChangedError, FileError

if TYPE_CHECKING:
    import numpy as np

Hdf5Profile = Literal["auto", "aloha", "robomimic", "isaac_lab", "generic"]
HDF5_PROFILES: tuple[Hdf5Profile, ...] = (
    "auto",
    "aloha",
    "robomimic",
    "isaac_lab",
    "generic",
)
HDF5_SUFFIXES = (".h5", ".hdf5", ".H5", ".HDF5")

_CONTAINER_GROUP = "/data"
_ISAAC_KEYS = ("initial_state", "states/articulation", "states/rigid_object")
_STEP_KEYS: dict[str, tuple[str, ...]] = {
    "aloha": ("action", "observations/qpos"),
    "robomimic": ("actions", "obs/"),
    "isaac_lab": ("actions", "obs/"),
    "generic": (
        "action",
        "actions",
        "observations/qpos",
        "qpos",
        "obs/",
        "observations/",
    ),
}
# Datasets (exact keys, or prefixes ending in "/") indexed by time step.
_TIME_INDEXED: dict[str, tuple[str, ...]] = {
    "aloha": ("action", "observations/"),
    "robomimic": ("actions", "rewards", "dones", "states", "obs/", "next_obs/"),
    "isaac_lab": ("actions", "rewards", "dones", "obs/", "states/"),
}


logger = logging.getLogger("datachain")

_READ_PAGE_SIZE = 64 * 1024
_READ_MAX_PAGES = 128
_MAX_LINK_DEPTH = 40

_PROPAGATE_ERRORS = (
    FileChangedError,
    PermissionError,
    TimeoutError,
    ConnectionError,
    ssl.SSLError,
)
_NETWORK_ERRNOS = frozenset(
    e
    for name in (
        "EACCES",
        "EPERM",
        "EBUSY",
        "EIO",
        "EREMOTEIO",
        "ETIMEDOUT",
        "ECONNRESET",
        "ECONNREFUSED",
        "ECONNABORTED",
        "EHOSTUNREACH",
        "ENETUNREACH",
        "ENETDOWN",
        "EHOSTDOWN",
        "EPIPE",
    )
    if (e := getattr(errno, name, None)) is not None
)

_CURRENT_READER: ContextVar["_BlockCachedReader | None"] = ContextVar(
    "_CURRENT_READER", default=None
)


class Hdf5FormatError(FileError):
    """An HDF5 file is corrupt, truncated, or otherwise unreadable as HDF5."""


class _ExternalLinkError(Exception):
    """An ExternalLink cannot be resolved without the original local file."""

    def __init__(self, filename: str, path: str):
        self.filename = filename
        self.path = path
        super().__init__(f"{filename}:{path}")


def _should_propagate_os_error(exc: OSError) -> bool:
    if isinstance(exc, _PROPAGATE_ERRORS) or exc.errno in _NETWORK_ERRNOS:
        return True
    cause = exc.__cause__ or exc.__context__
    if isinstance(cause, _PROPAGATE_ERRORS):
        return True
    return isinstance(cause, OSError) and cause.errno in _NETWORK_ERRNOS


def _raise_if_stream_error() -> None:
    reader = _CURRENT_READER.get()
    if reader is not None and reader.last_error is not None:
        raise reader.last_error


class _BlockCachedReader(io.RawIOBase):
    """Multi-block LRU cache over a seekable binary stream.

    Avoids both single-block thrashing during HDF5 B-tree/metadata traversal
    and large default read-ahead blocks (e.g. 50 MiB on S3). Large contiguous
    reads (> `page_size`) bypass the page cache to fetch exact ranges in a
    single request.
    """

    def __init__(
        self,
        fh: Any,
        page_size: int = _READ_PAGE_SIZE,
        max_pages: int = _READ_MAX_PAGES,
    ) -> None:
        self._fh = fh
        self._page_size = page_size
        self._max_pages = max_pages
        self._pos = 0
        self._size: int | None = None
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self.last_error: BaseException | None = None

    def _fh_seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        try:
            return int(self._fh.seek(offset, whence))
        except Exception as exc:
            self.last_error = exc
            raise

    def _fh_read(self, size: int = -1) -> bytes:
        try:
            data: bytes = self._fh.read() if size < 0 else self._fh.read(size)
            return data
        except Exception as exc:
            self.last_error = exc
            raise

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_SET:
            new_pos = offset
        elif whence == os.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == os.SEEK_END:
            if self._size is None:
                self._size = self._fh_seek(0, os.SEEK_END)
            new_pos = self._size + offset
        else:
            raise ValueError(f"invalid whence: {whence}")
        if new_pos < 0:
            raise ValueError(f"negative seek position: {new_pos}")
        self._pos = new_pos
        return self._pos

    def _get_page(self, page_idx: int) -> bytes:
        page = self._cache.get(page_idx)
        if page is not None:
            self._cache.move_to_end(page_idx)
            return page
        self._fh_seek(page_idx * self._page_size)
        page = self._fh_read(self._page_size)
        self._cache[page_idx] = page
        if len(self._cache) > self._max_pages:
            self._cache.popitem(last=False)
        return page

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            self._fh_seek(self._pos)
            data = self._fh_read()
            self._pos += len(data)
            return data
        if size == 0:
            return b""
        if size > self._page_size:
            self._fh_seek(self._pos)
            data = self._fh_read(size)
            self._pos += len(data)
            return data
        page_idx, offset = divmod(self._pos, self._page_size)
        page = self._get_page(page_idx)
        first = page[offset : offset + size]
        if len(first) == size or len(page) < self._page_size:
            self._pos += len(first)
            return first
        rem = size - len(first)
        next_page = self._get_page(page_idx + 1)
        out = first + next_page[:rem]
        self._pos += len(out)
        return out

    def readinto(self, b: Any) -> int:
        mv = memoryview(b).cast("B")
        data = self.read(len(mv))
        n = len(data)
        mv[:n] = data
        return n

    def close(self) -> None:
        self._cache.clear()
        self.last_error = None
        super().close()


def _require_h5py() -> Any:
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "Missing dependencies for HDF5 support. To install, run:\n\n"
            "  pip install 'datachain[hdf5]'\n"
        ) from exc
    return h5py


def _local_path(file: File) -> tuple[str | None, bool]:
    # Returns (path, is_original). A cached copy (the indexed version) wins;
    # a live local file must be unchanged since listing, so old metadata is
    # never paired with new data.
    if file.location:
        return None, False
    if file._catalog is not None:
        try:
            cached = file.get_local_path()
        except Exception:  # noqa: BLE001
            cached = None
        if cached:
            return cached, False
    if file.source.startswith("file://"):
        if file._catalog is not None:
            file._catalog.get_client(file.source).check_unchanged(file)
        return file.get_fs_path(), True
    return None, False


@contextmanager
def _open_hdf5(file: File) -> Iterator[tuple[Any, bool]]:
    # Also yields whether the file was opened at its original local path: only
    # then do relative external links resolve against its directory.
    h5py = _require_h5py()
    stream_err: BaseException | None = None
    try:
        local_path, at_source = _local_path(file)
        if local_path is not None:
            with h5py.File(local_path, "r") as h5f:
                yield h5f, at_source
        else:
            with (
                file.open(mode="rb", block_size=0) as fh,
                _BlockCachedReader(fh) as reader,
            ):
                token = _CURRENT_READER.set(reader)
                try:
                    with h5py.File(reader, "r") as h5f:
                        yield h5f, False
                finally:
                    stream_err = reader.last_error
                    reader.last_error = None
                    _CURRENT_READER.reset(token)
            if stream_err is not None:
                raise stream_err
    except BaseException as exc:
        if stream_err is not None:
            if exc is stream_err:
                raise
            raise stream_err from exc
        if isinstance(exc, (_PROPAGATE_ERRORS, FileError)):
            raise
        if isinstance(exc, OSError):
            if _should_propagate_os_error(exc):
                raise
            raise Hdf5FormatError(
                f"cannot read HDF5 file: {exc}", file.source, file.path
            ) from exc
        raise


def _normalize_group(group: str) -> str:
    if not isinstance(group, str):
        raise TypeError(f"HDF5 group path must be a string, got {type(group)}")
    # Whitespace is significant in HDF5 names: only separators are normalized.
    parts = [p for p in group.split("/") if p]
    if "\x00" in group or any(p in (".", "..") for p in parts):
        raise ValueError(f"Invalid HDF5 group path: {group!r}")
    return "/" + "/".join(parts)


def _normalize_key(key: str) -> str:
    if not isinstance(key, str):
        raise TypeError(f"HDF5 dataset key must be a string, got {type(key)}")
    parts = key.lstrip("/").split("/")
    if "\x00" in key or any(p in (".", "..") for p in parts):
        raise ValueError(f"Invalid HDF5 dataset key: {key!r}")
    if any(not p for p in parts):
        raise KeyError(key)
    return "/".join(parts)


def _slice_arg(name: str, value: Any) -> int | None:
    import numpy as np

    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an int or None, got {type(value).__name__}")
    return int(value)


def _raw_get(group: Any, name: str, *, getlink: bool = False) -> Any:
    try:
        result = group.get(name, getlink=True) if getlink else group.get(name)
    except _PROPAGATE_ERRORS:
        raise
    except OSError as exc:
        _raise_if_stream_error()
        if _should_propagate_os_error(exc):
            raise
        return None
    except (KeyError, RuntimeError):
        _raise_if_stream_error()
        return None
    _raise_if_stream_error()
    return result


def _resolve_without_external(group: Any, name: str, h5py: Any) -> Any:
    cur = group.file if name.startswith("/") else group
    remaining: deque[str] = deque(p for p in name.split("/") if p and p != ".")
    seen: set[tuple[str, str, tuple[str, ...]]] = set()
    steps = 0
    while remaining:
        part = remaining.popleft()
        link = _raw_get(cur, part, getlink=True)
        if link is None:
            return None
        if isinstance(link, h5py.ExternalLink):
            raise _ExternalLinkError(link.filename, link.path)
        if isinstance(link, h5py.SoftLink):
            state = (cur.name, part, tuple(remaining))
            if not link.path or state in seen or steps >= _MAX_LINK_DEPTH:
                return None
            seen.add(state)
            steps += 1
            if link.path.startswith("/"):
                cur = cur.file
            for tp in reversed([p for p in link.path.split("/") if p and p != "."]):
                remaining.appendleft(tp)
            continue
        obj = _raw_get(cur, part)
        if obj is None or (remaining and not isinstance(obj, h5py.Group)):
            return None
        cur = obj
    return cur


def _safe_get(
    group: Any, name: str, h5py: Any | None = None, *, at_source: bool = True
) -> Any:
    if at_source:
        return _raw_get(group, name)
    return _resolve_without_external(
        group, name, h5py if h5py is not None else _require_h5py()
    )


def _safe_get_skip_external(
    group: Any, name: str, h5py: Any, *, at_source: bool = True
) -> Any:
    try:
        return _safe_get(group, name, h5py, at_source=at_source)
    except _ExternalLinkError:
        return None


def _natural_key(name: str) -> tuple:
    return tuple(int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name))


def _sanitize_str(value: str) -> str:
    try:
        value.encode("utf-8")
        return value
    except UnicodeEncodeError:
        try:
            return value.encode("utf-8", errors="surrogateescape").decode(
                "utf-8", errors="replace"
            )
        except UnicodeEncodeError:
            return value.encode("utf-8", errors="replace").decode("utf-8")


def _jsonable(value: Any) -> Any:  # noqa: PLR0911
    import numpy as np

    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        item = value.item()
        # Extended precision (e.g. ``np.longdouble``) has no Python equivalent.
        if isinstance(item, np.generic):
            return _sanitize_str(str(value))
        return _jsonable(item)
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, str):
        return _sanitize_str(value)
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, dict):
        return {_sanitize_str(str(k)): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return _sanitize_str(str(value))


def _attrs_dict(node: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in node.attrs:
        try:
            value = node.attrs[key]
        except _PROPAGATE_ERRORS:
            raise
        except OSError as exc:
            _raise_if_stream_error()
            if _should_propagate_os_error(exc):
                raise
            value = f"<unreadable attribute: {exc}>"
        except (TypeError, ValueError) as exc:
            _raise_if_stream_error()
            value = f"<unreadable attribute: {exc}>"
        out[_sanitize_str(str(key))] = _jsonable(value)
    return out


class Hdf5DatasetMeta(DataModel):
    """Shape and type metadata for one dataset inside an `Hdf5Group`.

    Attributes:
        path: Dataset path relative to the group (e.g. `"obs/agentview_image"`).
        shape: Dataset dimensions as a list of integers (empty for scalars).
        dtype: NumPy dtype string (or `"unknown"` if unsupported).
        chunks: Chunk dimensions if the dataset is chunked, else `None`.
    """

    path: str
    shape: list[int] = Field(default_factory=list)
    dtype: str = ""
    chunks: list[int] | None = None


class Hdf5Group(DataModel):
    """One group inside an HDF5 file.

    `group_path` is `"/"` for root-level files (e.g. generic or ALOHA) and the
    subgroup path (e.g. `"/runs/run_0"` or `"/data/demo_0"`) for multi-group
    containers. Dataset values are not stored; use `read_dataset()` to read a
    bounded slice on demand.

    Attributes:
        uid: Stable group identifier combining file URI and group path.
        file: Underlying HDF5 `File` reference.
        group_path: HDF5 group path (e.g. `"/"` or `"/data/demo_0"`).
        profile: Resolved layout profile (`"generic"`, `"aloha"`, `"robomimic"`,
            `"isaac_lab"`, or `"auto"` when an unreadable file is kept with
            `missing="keep"`).
        num_steps: Leading-axis length of the primary array dataset (or
            `num_samples` attribute when present), or `None` if undetermined.
        datasets: Metadata entries for all datasets in the group.
        attrs: Group attributes dictionary (with parent container attributes
            merged).
        issues: Diagnostics recorded during indexing (e.g. length mismatches,
            unsupported dtypes, or unresolved external links).
    """

    uid: str
    file: File
    group_path: str = "/"
    profile: Hdf5Profile = "generic"
    num_steps: int | None = None
    datasets: list[Hdf5DatasetMeta] = Field(default_factory=list)
    attrs: dict = Field(default_factory=dict)
    issues: list[str] = Field(default_factory=list)

    def read_dataset(
        self,
        key: str,
        start: int | None = None,
        stop: int | None = None,
        step: int | None = None,
    ) -> "np.ndarray":
        """Read dataset `key` (relative to the group) as a NumPy array.

        With `start`/`stop`/`step`, only that hyperslab slice along the first
        axis is read from the file. Opens the file read-only for the duration
        of the call and closes it immediately.

        Parameters:
            key: Dataset path relative to the group (e.g. `"measurements"` or
                `"actions"`).
            start: Optional inclusive start index along axis 0.
            stop: Optional exclusive stop index along axis 0.
            step: Optional positive stride along axis 0.

        Returns:
            NumPy array containing the full dataset or requested slice.

        Raises:
            KeyError: If the group or dataset `key` does not exist.
            ValueError: If `step <= 0`, or slicing a scalar or empty dataset.
            FileError: If the file cannot be read as HDF5, or if `key` resolves
                through a streamed `ExternalLink` or virtual dataset mapping
                external files without the original local file.
        """
        import numpy as np

        start = _slice_arg("start", start)
        stop = _slice_arg("stop", stop)
        step = _slice_arg("step", step)
        if step is not None and step <= 0:
            raise ValueError(f"step must be a positive integer, got {step}")
        rel = _normalize_key(key)
        group_path = _normalize_group(self.group_path)
        h5py = _require_h5py()
        with _open_hdf5(self.file) as (h5f, at_source):
            try:
                group = _safe_get(h5f, group_path, h5py, at_source=at_source)
                if not isinstance(group, h5py.Group):
                    raise KeyError(f"HDF5 group {group_path!r} not found")
                ds = _safe_get(group, rel, h5py, at_source=at_source)
            except _ExternalLinkError as exc:
                raise FileError(
                    f"external HDF5 link {key!r} targets {exc.filename!r}, which "
                    "cannot be resolved through a stream or relocated cache copy",
                    self.file.source,
                    self.file.path,
                ) from exc
            if not isinstance(ds, h5py.Dataset):
                raise KeyError(key)
            if not at_source and _has_external_sources(ds, h5py):
                raise FileError(
                    f"virtual HDF5 dataset {key!r} maps external files, which "
                    "cannot be resolved through a stream or relocated cache copy",
                    self.file.source,
                    self.file.path,
                )
            sliced = not (start is None and stop is None and step is None)
            if ds.shape is None:
                if sliced:
                    raise ValueError(f"Cannot slice empty HDF5 dataset {key!r}")
                return np.empty(0, dtype=ds.dtype)
            if not sliced:
                return np.asarray(ds[()])
            if not ds.shape:
                raise ValueError(f"Cannot slice scalar HDF5 dataset {key!r}")
            return np.asarray(ds[slice(start, stop, step)])

    def dataset_keys(self) -> list[str]:
        """Return the paths of all datasets in the group."""
        return [d.path for d in self.datasets]

    def get_dataset_meta(self, key: str) -> Hdf5DatasetMeta | None:
        """Return metadata for dataset `key`, or `None` if it is absent."""
        rel = key.lstrip("/")
        return next((d for d in self.datasets if d.path == rel), None)


class Hdf5LayoutError(Exception):
    """An expected HDF5 group is missing from an HDF5 file."""

    def __init__(
        self,
        message: str,
        profile: Hdf5Profile,
        *,
        kind: str = "missing_group",
    ):
        super().__init__(message)
        self.profile = profile
        self.kind = kind


def _has_external_sources(ds: Any, h5py: Any, _visited: set[Any] | None = None) -> bool:
    if not ds.is_virtual:
        return False
    if _visited is None:
        _visited = set()
    if ds.id in _visited:
        return False
    _visited.add(ds.id)
    for src in ds.virtual_sources():
        if src.file_name != ".":
            return True
        try:
            target = _resolve_without_external(ds.file, src.dset_name, h5py)
        except _ExternalLinkError:
            return True
        if not isinstance(target, h5py.Dataset) or _has_external_sources(
            target, h5py, _visited
        ):
            return True
    return False


def _dataset_meta(path: str, obj: Any, issues: list[str]) -> Hdf5DatasetMeta:
    try:
        dtype = str(obj.dtype)
    except _PROPAGATE_ERRORS:
        raise
    except OSError as exc:
        _raise_if_stream_error()
        if _should_propagate_os_error(exc):
            raise
        # e.g. H5T_UNIX_D32LE has no NumPy equivalent.
        dtype = "unknown"
        issues.append(f"unsupported_dtype: {path}: {exc}")
    except TypeError as exc:
        _raise_if_stream_error()
        # e.g. H5T_UNIX_D32LE has no NumPy equivalent.
        dtype = "unknown"
        issues.append(f"unsupported_dtype: {path}: {exc}")
    return Hdf5DatasetMeta(
        path=path,
        shape=list(obj.shape) if obj.shape is not None else [],
        dtype=dtype,
        chunks=list(obj.chunks) if obj.chunks is not None else None,
    )


def _dataset_metas(
    group: Any, h5py: Any, *, at_source: bool = True
) -> tuple[list[Hdf5DatasetMeta], list[str]]:
    # Linked datasets are listed under every path ``read_dataset`` resolves;
    # dangling links and group cycles are skipped.
    metas: list[Hdf5DatasetMeta] = []
    issues: list[str] = []

    def walk(node: Any, prefix: str, ancestors: frozenset) -> None:
        ancestors = ancestors | {node.id}
        for name in node:
            path = f"{prefix}{name}"
            try:
                obj = _safe_get(node, name, h5py, at_source=at_source)
            except _ExternalLinkError as exc:
                issues.append(
                    f"external_link: {path}: cannot resolve external link to "
                    f"{exc.filename!r} without original local file"
                )
                continue
            if isinstance(obj, h5py.Dataset):
                metas.append(_dataset_meta(path, obj, issues))
            elif isinstance(obj, h5py.Group) and obj.id not in ancestors:
                walk(obj, f"{path}/", ancestors)

    walk(group, "", frozenset())
    return sorted(metas, key=lambda m: m.path), issues


def _matches(path: str, patterns: tuple[str, ...]) -> bool:
    return any(path.startswith(p) if p.endswith("/") else path == p for p in patterns)


def _num_steps(
    profile: str, metas: list[Hdf5DatasetMeta], attrs: dict[str, Any]
) -> tuple[int | None, list[str]]:
    issues: list[str] = []
    series = [m for m in metas if m.shape]
    num_steps: int | None = None
    samples = attrs.get("num_samples")
    if isinstance(samples, int) and not isinstance(samples, bool) and samples >= 0:
        num_steps = samples
    if num_steps is None:
        for pattern in _STEP_KEYS.get(profile, ()):
            match = next((m for m in series if _matches(m.path, (pattern,))), None)
            if match is not None:
                num_steps = match.shape[0]
                break
    if num_steps is None and series:
        num_steps = series[0].shape[0]
    if num_steps is not None and profile in _TIME_INDEXED:
        issues.extend(
            f"length_mismatch: {m.path} has {m.shape[0]} steps, expected {num_steps}"
            for m in series
            if _matches(m.path, _TIME_INDEXED[profile]) and m.shape[0] != num_steps
        )
    return num_steps, issues


def _subgroups_and_external(
    group: Any, h5py: Any, *, at_source: bool = True
) -> tuple[list[str], list[tuple[str, _ExternalLinkError]]]:
    names: list[str] = []
    external: list[tuple[str, _ExternalLinkError]] = []
    for n in group:
        try:
            obj = _safe_get(group, n, h5py, at_source=at_source)
        except _ExternalLinkError as exc:
            external.append((n, exc))
            continue
        if isinstance(obj, h5py.Group):
            names.append(n)
    names.sort(key=_natural_key)
    external.sort(key=lambda item: _natural_key(item[0]))
    return names, external


def _has_datasets(group: Any, h5py: Any, *, at_source: bool = True) -> bool:
    return any(
        isinstance(
            _safe_get_skip_external(group, n, h5py, at_source=at_source), h5py.Dataset
        )
        for n in group
    )


def _mentions_isaac(attrs: dict[str, Any]) -> bool:
    for key in ("env_args", "sim_args"):
        if key in attrs and "isaac" in json.dumps(attrs[key]).lower():
            return True
    return "isaac_lab" in json.dumps(attrs).lower()


def _detect_profile(h5f: Any, h5py: Any, *, at_source: bool = True) -> Hdf5Profile:
    data = _safe_get_skip_external(h5f, "data", h5py, at_source=at_source)
    if isinstance(data, h5py.Group):
        demos, external_demos = _subgroups_and_external(data, h5py, at_source=at_source)
        external_names = [name for name, _ in external_demos]
        data_attrs = _attrs_dict(data)
        mentions_isaac = _mentions_isaac(_attrs_dict(h5f)) or _mentions_isaac(
            data_attrs
        )
        if demos or external_names:
            # Check every episode (short-circuiting on the first decisive one):
            # a layout indicator may appear only in a later episode.
            if mentions_isaac or any(
                _safe_get_skip_external(data[n], k, h5py, at_source=at_source)
                is not None
                for n in demos
                for k in _ISAAC_KEYS
            ):
                return "isaac_lab"
            if (
                any(n.startswith("demo_") for n in demos)
                or any(n.startswith("demo_") for n in external_names)
                or "env_args" in data_attrs
                or "total" in data_attrs
                or any(
                    _safe_get_skip_external(
                        data[n], "actions", h5py, at_source=at_source
                    )
                    is not None
                    or _safe_get_skip_external(
                        data[n], "obs", h5py, at_source=at_source
                    )
                    is not None
                    for n in demos
                )
            ):
                return "robomimic"
        elif not _has_datasets(data, h5py, at_source=at_source):
            # A container exported with zero demos yields no episodes.
            if mentions_isaac:
                return "isaac_lab"
            if "env_args" in data_attrs or "total" in data_attrs:
                return "robomimic"
    if isinstance(
        _safe_get_skip_external(h5f, "observations", h5py, at_source=at_source),
        h5py.Group,
    ) or isinstance(
        _safe_get_skip_external(h5f, "action", h5py, at_source=at_source),
        h5py.Dataset,
    ):
        return "aloha"
    return "generic"


def _group_uid(file: File, group_path: str = "/") -> str:
    base = f"{file.source.removesuffix('/')}/{file.path}" if file.source else file.path
    return base if group_path == "/" else f"{base}::{group_path.lstrip('/')}"


def _group(
    file: File,
    group: Any,
    group_path: str,
    profile: Hdf5Profile,
    parent_attrs: dict[str, Any],
    h5py: Any,
    *,
    at_source: bool = True,
) -> Hdf5Group:
    group_attrs = _attrs_dict(group)
    attrs = {**parent_attrs, **group_attrs}
    metas, issues = _dataset_metas(group, h5py, at_source=at_source)
    # Only the group's own attributes describe its length: a container's
    # ``num_samples`` (e.g. a total across subgroups) must not leak into it.
    num_steps, step_issues = _num_steps(profile, metas, group_attrs)
    return Hdf5Group(
        uid=_group_uid(file, group_path),
        file=file,
        group_path=group_path,
        profile=profile,
        num_steps=num_steps,
        datasets=metas,
        attrs=attrs,
        issues=issues + step_issues,
    )


def _container_groups(
    file: File,
    h5f: Any,
    container: str,
    profile: Hdf5Profile,
    h5py: Any,
    *,
    at_source: bool = True,
    missing: Literal["raise", "keep", "skip"] = "raise",
) -> list[Hdf5Group]:
    if container != "/":
        try:
            group = _safe_get(h5f, container, h5py, at_source=at_source)
        except _ExternalLinkError as exc:
            raise Hdf5LayoutError(
                f"external HDF5 link {container!r} targets {exc.filename!r}, which "
                "cannot be resolved through a stream or relocated cache copy",
                profile,
                kind="external_link",
            ) from exc
    else:
        group = h5f
    if not isinstance(group, h5py.Group):
        raise Hdf5LayoutError(f"missing HDF5 group {container!r}", profile)
    root_attrs = _attrs_dict(h5f)
    attrs = root_attrs if container == "/" else {**root_attrs, **_attrs_dict(group)}
    names, external = _subgroups_and_external(group, h5py, at_source=at_source)
    if (
        not names
        and not external
        and profile == "generic"
        and _has_datasets(group, h5py, at_source=at_source)
    ):
        return [
            _group(
                file, group, container, profile, root_attrs, h5py, at_source=at_source
            )
        ]
    if external and missing == "raise":
        name, ext_err = external[0]
        group_path = posixpath.join(container, name)
        raise FileError(
            f"external HDF5 link {group_path!r} targets {ext_err.filename!r}, which "
            "cannot be resolved through a stream or relocated cache copy",
            file.source,
            file.path,
        ) from ext_err
    entries: list[tuple[str, Hdf5Group]] = [
        (
            name,
            _group(
                file,
                group[name],
                posixpath.join(container, name),
                profile,
                attrs,
                h5py,
                at_source=at_source,
            ),
        )
        for name in names
    ]
    for name, ext_err in external:
        group_path = posixpath.join(container, name)
        issue = (
            f"external_link: {group_path}: cannot resolve external link to "
            f"{ext_err.filename!r} without original local file"
        )
        if missing == "skip":
            logger.warning(
                "Skipping HDF5 group '%s/%s::%s': %s",
                file.source,
                file.path,
                group_path.lstrip("/"),
                issue,
            )
            continue
        entries.append(
            (
                name,
                Hdf5Group(
                    uid=_group_uid(file, group_path),
                    file=file,
                    group_path=group_path,
                    profile=profile,
                    attrs=attrs,
                    issues=[issue],
                ),
            )
        )
    entries.sort(key=lambda item: _natural_key(item[0]))
    return [grp for _, grp in entries]


def read_groups(
    file: File,
    profile: Hdf5Profile = "auto",
    group: str | None = None,
    *,
    missing: Literal["raise", "keep", "skip"] = "raise",
) -> list[Hdf5Group]:
    """Read group metadata from an HDF5 file.

    The file is opened and closed within this call; the returned groups hold
    no open handles.

    Raises:
        FileError: If the file cannot be read as HDF5, or if an externally
            linked group cannot be resolved when `missing="raise"`.
        Hdf5LayoutError: If the expected group is missing.
    """
    h5py = _require_h5py()
    norm_group = _normalize_group(group) if group is not None else None
    with _open_hdf5(file) as (h5f, at_source):
        try:
            resolved = profile
            if profile == "auto":
                resolved = (
                    "generic"
                    if norm_group is not None
                    else _detect_profile(h5f, h5py, at_source=at_source)
                )
            container = (
                _CONTAINER_GROUP
                if resolved in ("robomimic", "isaac_lab")
                else norm_group
                if resolved == "generic"
                else None
            )
            if container is not None:
                return _container_groups(
                    file,
                    h5f,
                    container,
                    resolved,
                    h5py,
                    at_source=at_source,
                    missing=missing,
                )
            return [_group(file, h5f, "/", resolved, {}, h5py, at_source=at_source)]
        except (RuntimeError, KeyError) as exc:
            _raise_if_stream_error()
            raise Hdf5FormatError(
                f"cannot read HDF5 file: {exc}", file.source, file.path
            ) from exc
