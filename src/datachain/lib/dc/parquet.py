import itertools
import logging
import numbers
import os
import posixpath
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from types import UnionType
from typing import (
    TYPE_CHECKING,
    Any,
    BinaryIO,
    Literal,
    Union,
    get_args,
    get_origin,
)

from pydantic import BaseModel

from datachain import json
from datachain.lib.convert.flatten import iter_field_column_types
from datachain.lib.data_model import (
    DataType,
    field_annotation,
    is_bare_dict_json_shape,
    is_opaque_json_type,
    unwrap_optional,
)
from datachain.query import Session

if TYPE_CHECKING:
    from typing import Self

    from typing_extensions import ParamSpec

    from .datachain import DataChain

    P = ParamSpec("P")

logger = logging.getLogger("datachain")

DEFAULT_PARQUET_CHUNK_SIZE = 100_000
DEFAULT_PARQUET_SHARD_ROW_GROUP_BYTES = 32 * 1024 * 1024


def _union_type_to_arrow(args: tuple[Any, ...], pa: Any, *, in_json: bool) -> Any:
    arms = [a for a in args if a is not type(None)]
    arm_arrows = [_py_type_to_arrow(a, pa, in_json=in_json) for a in arms]
    if not arm_arrows or any(t is None for t in arm_arrows):
        return None
    if all(t == arm_arrows[0] for t in arm_arrows):
        return arm_arrows[0]
    if all(pa.types.is_struct(t) for t in arm_arrows):
        merged: dict[str, Any] = {}
        for arm_arrow in arm_arrows:
            for field in arm_arrow:
                if (prev := merged.get(field.name)) is not None and prev != field.type:
                    return None
                merged[field.name] = field.type
        return pa.struct(list(merged.items())) if merged else None
    return None


def _py_type_to_arrow(py_type: Any, pa: Any, *, in_json: bool = False) -> Any:
    """Arrow type for a signal's Python type, or `None` if not fully resolvable."""
    if is_opaque_json_type(py_type) or is_bare_dict_json_shape(py_type):
        return pa.string()
    base, _ = unwrap_optional(py_type)
    origin, args = get_origin(base), get_args(base)
    if origin is Literal:
        kinds = {type(a) for a in args if a is not None}
        base = kinds.pop() if len(kinds) == 1 else None
    scalars = {
        bool: pa.bool_(),
        int: pa.int64(),
        float: pa.float64(),
        str: pa.string(),
        bytes: pa.string() if in_json else pa.binary(),
        datetime: pa.string() if in_json else pa.timestamp("us", tz="UTC"),
    }
    result: Any = scalars.get(base)
    if result is not None:
        return result
    if origin in (Union, UnionType):
        result = _union_type_to_arrow(args, pa, in_json=in_json)
    elif origin is list and args:
        inner = _py_type_to_arrow(args[0], pa, in_json=in_json)
        result = None if inner is None else pa.list_(inner)
    elif origin is dict and len(args) == 2:
        val = _py_type_to_arrow(args[1], pa, in_json=True)
        result = None if val is None else pa.map_(pa.string(), val)
    elif (
        isinstance(base, type)
        and issubclass(base, BaseModel)
        and base.model_config.get("extra") != "allow"
    ):
        fields = [
            (name, _py_type_to_arrow(field_annotation(f), pa, in_json=True))
            for name, f in base.model_fields.items()
        ]
        if fields and all(t is not None for _, t in fields):
            result = pa.struct(fields)
    return result


def _arrow_has(arrow_type: Any, pred: Callable[[Any], bool]) -> bool:
    return pred(arrow_type) or any(
        _arrow_has(arrow_type.field(i).type, pred) for i in range(arrow_type.num_fields)
    )


def _resolve_null_parquet_columns(
    table: Any, chunk_dict: Mapping[str, Sequence[Any]], leaf_types: dict[str, Any]
) -> Any:
    """Re-type columns pyarrow inferred as null (or dicts/unions it under-typed)."""
    import pyarrow as pa

    for i, f in enumerate(table.schema):
        target = _py_type_to_arrow(leaf_types.get(f.name), pa)
        if (
            target is not None
            and target != f.type
            and (
                _arrow_has(f.type, pa.types.is_null)
                or _arrow_has(target, pa.types.is_map)
                or _arrow_has(target, pa.types.is_struct)
            )
        ):
            try:
                arr = pa.array(chunk_dict[f.name], type=target)
            except (pa.ArrowInvalid, pa.ArrowTypeError):
                continue
            table = table.set_column(i, f.name, arr)
    return table


def _build_parquet_chunk_table(
    column_names: Sequence[str],
    chunk: Sequence[Sequence[Any]],
    leaf_types: dict[str, Any],
    opaque_json_cols: dict[str, Any],
    signal_schema_metadata: bytes,
    parquet_schema: Any,
) -> Any:
    """Convert one columnar chunk to an Arrow Table, encoding opaque JSON fields."""
    import pyarrow as pa

    from datachain.lib.arrow import (
        DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY,
        transform_opaque_json,
    )

    chunk_dict = dict(zip(column_names, chunk, strict=False))
    for col_name, col_type in opaque_json_cols.items():
        if col_name in chunk_dict:
            chunk_dict[col_name] = [
                transform_opaque_json(v, col_type) for v in chunk_dict[col_name]
            ]
    table = pa.Table.from_pydict(chunk_dict, schema=parquet_schema)
    if parquet_schema is None:
        table = _resolve_null_parquet_columns(table, chunk_dict, leaf_types)
        table = table.replace_schema_metadata(
            {
                **(table.schema.metadata or {}),
                DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY: signal_schema_metadata,
            }
        )
    return table


def _estimate_value_bytes(val: Any, seen: set[int] | None = None) -> int:
    """Return an approximate Arrow-column byte size for a leaf cell value."""
    if val is None or isinstance(val, (int, float, datetime)):
        return 1 if isinstance(val, bool) else 8
    if isinstance(val, str):
        return 4 + (len(val) if val.isascii() else len(val.encode("utf-8")))
    if isinstance(val, (bytes, bytearray)):
        return 4 + len(val)

    obj_id = id(val)
    if seen is None:
        seen = set()
    elif obj_id in seen:
        return 8
    seen.add(obj_id)
    try:
        if isinstance(val, (list, tuple)):
            size = 4 + sum(_estimate_value_bytes(x, seen) for x in val)
        elif isinstance(val, dict):
            size = 4 + sum(
                _estimate_value_bytes(k, seen) + _estimate_value_bytes(v, seen)
                for k, v in val.items()
            )
        elif isinstance(val, BaseModel):
            vals = (*val.__dict__.values(), *(val.model_extra or {}).values())
            size = sum(_estimate_value_bytes(v, seen) for v in vals) or 8
        else:
            nbytes = getattr(val, "nbytes", None)
            if isinstance(nbytes, int) and not isinstance(nbytes, bool) and nbytes >= 0:
                size = nbytes or 1
            else:
                size = sys.getsizeof(val)
        return size
    finally:
        seen.discard(obj_id)


def _validate_positive_int(name: str, value: Any) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Integral)
        or int(value) <= 0
    ):
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _prepare_shard_dir(dir_path: str | os.PathLike[str], fsspec_fs: Any) -> bool:
    """Ensure shard directory exists and has no existing part-*.parquet files.

    Return whether the directory was newly created.
    """
    dir_str = os.fspath(dir_path)
    if fsspec_fs is not None:
        try:
            entries = fsspec_fs.ls(dir_str, detail=True)
            created = False
        except FileNotFoundError:
            entries = []
            created = True
        strip = getattr(fsspec_fs, "_strip_protocol", None)
        stripped = (strip(dir_str) if strip else dir_str).rstrip("/")
        if any(
            e["name"].rstrip("/") == stripped and e.get("type") != "directory"
            for e in entries
        ):
            raise FileExistsError(f"{dir_str!r} is a file, expected a directory")
        names = [
            posixpath.basename(e["name"].rstrip("/"))
            for e in entries
            if e["name"].rstrip("/") != stripped
        ]
    else:
        try:
            os.makedirs(dir_path)
            created = True
        except FileExistsError:
            if not os.path.isdir(dir_path):
                raise
            created = False
        names = os.listdir(dir_path)

    for name in names:
        if name.startswith("part-") and name.endswith(".parquet"):
            raise FileExistsError(f"{dir_str!r} already contains shard file {name!r}")
    if fsspec_fs is not None:
        fsspec_fs.makedirs(dir_str, exist_ok=True)
    return created


class _ParquetSink:
    """Single-file or byte-bounded sharded Parquet writer with cleanup on error."""

    def __init__(
        self,
        path: str | os.PathLike[str] | BinaryIO,
        fsspec_fs: Any,
        max_shard_bytes: int | None,
        is_remote_uri: bool,
        pq_kwargs: dict[str, Any],
        created_dir: bool = False,
    ) -> None:
        self._path = path
        self._fs = fsspec_fs
        self._max_shard_bytes = max_shard_bytes
        self._join = posixpath.join if is_remote_uri else os.path.join
        self._kwargs = pq_kwargs
        self._created_dir = created_dir
        self._writer: Any = None
        self._stream: Any = None
        self._shard_bytes: int | None = None
        self._created: list[str] = []

    def _close_writer(self) -> None:
        try:
            if self._writer is not None:
                writer = self._writer
                self._writer = None
                writer.close()
        finally:
            if self._stream is not None:
                stream = self._stream
                self._stream = None
                stream.close()

    def write(self, table: Any) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        rem: Any = table
        while rem is not None:
            if self._max_shard_bytes is None or rem.num_rows == 0:
                piece, rem = rem, None
            else:
                budget = (
                    self._max_shard_bytes
                    if self._shard_bytes is None
                    else self._max_shard_bytes - self._shard_bytes
                )
                if rem.nbytes <= budget:
                    fit = rem.num_rows
                else:
                    lo, hi = 0, rem.num_rows - 1
                    while lo < hi:
                        mid = (lo + hi + 1) // 2
                        if rem.slice(0, mid).nbytes <= budget:
                            lo = mid
                        else:
                            hi = mid - 1
                    fit = lo

                if fit == 0 and self._shard_bytes is not None:
                    self._close_writer()
                    self._shard_bytes = None
                    continue

                n = fit or 1
                piece = rem if n == rem.num_rows else rem.slice(0, n)
                rem = None if n == rem.num_rows else rem.slice(n)

            if self._writer is None:
                if self._max_shard_bytes is not None:
                    assert isinstance(self._path, (str, os.PathLike))
                    target: Any = self._join(
                        os.fspath(self._path), f"part-{len(self._created):05d}.parquet"
                    )
                else:
                    target = self._path

                if isinstance(target, (str, os.PathLike)):
                    path_str = os.fspath(target)
                    # Own the output stream so _close_writer() closes it before
                    # cleanup unlinks the file if ParquetWriter.__init__ raises.
                    self._stream = (
                        self._fs.open(path_str, "wb")
                        if self._fs is not None
                        else pa.OSFile(path_str, "wb")
                    )
                    self._created.append(path_str)
                    writer_target: Any = self._stream
                else:
                    writer_target = target
                self._writer = pq.ParquetWriter(
                    writer_target, piece.schema, **self._kwargs
                )
            self._writer.write_table(piece)
            if self._max_shard_bytes is not None and piece.num_rows > 0:
                self._shard_bytes = (self._shard_bytes or 0) + piece.nbytes

    def __enter__(self) -> "Self":
        return self

    def __exit__(self, exc_type: type[BaseException] | None, *_: object) -> None:
        completed = False
        try:
            try:
                self._close_writer()
            except Exception:
                if exc_type is None:
                    raise
                logger.debug(
                    "Failed to close ParquetWriter during cleanup", exc_info=True
                )
            completed = exc_type is None
        finally:
            if not completed:
                targets: list[tuple[Callable[[str], Any], str, str]] = []
                if self._created:
                    rm = self._fs.rm if self._fs is not None else os.unlink
                    targets.extend(
                        (rm, p, "partial parquet file") for p in self._created
                    )
                if self._created_dir:
                    assert isinstance(self._path, (str, os.PathLike))
                    rmdir = self._fs.rmdir if self._fs is not None else os.rmdir
                    targets.append((rmdir, os.fspath(self._path), "shard directory"))
                for fn, target, label in targets:
                    try:
                        fn(target)
                    except FileNotFoundError:
                        pass
                    except Exception:
                        logger.debug(
                            "Failed to clean up %s %s",
                            label,
                            target,
                            exc_info=True,
                        )


def to_parquet_chain(
    chain: "DataChain",
    path: str | os.PathLike[str] | BinaryIO,
    partition_cols: Sequence[str] | None = None,
    chunk_size: int = DEFAULT_PARQUET_CHUNK_SIZE,
    fs_kwargs: dict[str, Any] | None = None,
    *,
    max_row_group_bytes: int | None = None,
    max_shard_bytes: int | None = None,
    **kwargs: Any,
) -> None:
    """Save a chain to a parquet file or sharded parquet directory.

    For user-facing documentation, see ``DataChain.to_parquet()``.
    """
    import pyarrow.parquet as pq

    from datachain.lib.arrow import has_opaque_json

    chunk_size = _validate_positive_int("chunk_size", chunk_size)
    if max_row_group_bytes is not None:
        max_row_group_bytes = _validate_positive_int(
            "max_row_group_bytes", max_row_group_bytes
        )
    if max_shard_bytes is not None:
        max_shard_bytes = _validate_positive_int("max_shard_bytes", max_shard_bytes)
        if partition_cols:
            raise ValueError("max_shard_bytes cannot be combined with partition_cols")
        if not isinstance(path, (str, os.PathLike)):
            raise ValueError(
                "max_shard_bytes requires a directory path, not a file-like object"
            )
        if max_row_group_bytes is None:
            max_row_group_bytes = min(
                DEFAULT_PARQUET_SHARD_ROW_GROUP_BYTES, max_shard_bytes
            )

    fsspec_fs = None
    is_remote_uri = False

    if isinstance(path, str) and "://" in path:
        from datachain.client.fsspec import Client

        client = Client.get_implementation(path)
        storage = client.storage_uri(client.split_url(path)[0])
        fs_kwargs = {
            **chain._query.catalog.client_config_for(storage),
            **(fs_kwargs or {}),
        }

        if path.startswith("file://"):
            # pyarrow does not handle file:// uris, and needs a direct path instead.
            from urllib.parse import urlparse

            path = urlparse(path).path
            if sys.platform == "win32":
                path = os.path.normpath(path.lstrip("/"))
        else:
            is_remote_uri = True

        fsspec_fs = client.create_fs(**fs_kwargs)

    created_shard_dir = False
    if max_shard_bytes is not None:
        assert isinstance(path, (str, os.PathLike))
        created_shard_dir = _prepare_shard_dir(path, fsspec_fs)

    with _ParquetSink(
        path,
        fsspec_fs,
        max_shard_bytes,
        is_remote_uri,
        kwargs,
        created_dir=created_shard_dir,
    ) as sink:
        _partition_cols = list(partition_cols) if partition_cols else None
        signal_schema_metadata = json.dumps(
            chain._effective_signals_schema.serialize(), ensure_ascii=False
        ).encode("utf-8")

        column_names, column_chunks = chain.to_columnar_data_with_names(
            chunk_size,
            include_sentinels=True,
            max_row_group_bytes=max_row_group_bytes,
        )

        leaf_types = {
            ".".join(column): anno
            for name, sig_type in chain._effective_signals_schema.values.items()
            for column, anno in iter_field_column_types(
                sig_type, tuple(name.split("."))
            )
        }

        opaque_json_cols = {
            name: col_type
            for name, col_type in leaf_types.items()
            if has_opaque_json(col_type)
        }

        parquet_schema = None

        if (first := next(column_chunks, None)) is None:
            if _partition_cols:
                return
            first = [[] for _ in column_names]
        for chunk in itertools.chain([first], column_chunks):
            table = _build_parquet_chunk_table(
                column_names,
                chunk,
                leaf_types,
                opaque_json_cols,
                signal_schema_metadata,
                parquet_schema,
            )
            if parquet_schema is None:
                parquet_schema = table.schema

            if _partition_cols:
                pq.write_to_dataset(
                    table,
                    root_path=path,
                    partition_cols=_partition_cols,
                    filesystem=fsspec_fs,
                    **kwargs,
                )
            else:
                sink.write(table)


def read_parquet(
    path: str | os.PathLike[str] | list[str] | list[os.PathLike[str]],
    partitioning: Any = "hive",
    output: dict[str, DataType] | None = None,
    column: str = "",
    model_name: str = "",
    source: bool = True,
    session: Session | None = None,
    settings: dict | None = None,
    columns: Sequence[str] | None = None,
    **kwargs: Any,
) -> "DataChain":
    """Generate chain from Parquet files.

    Parameters:
        path: Local path or storage URI, e.g. `s3://`, `gs://`, `az://`, `hf://`.
            Supports `*`, `**`, `?`, `{a,b}`, and `{1..9}` glob patterns.
        partitioning: Any pyarrow partitioning schema.
        output: Result names and Python types as a dictionary, assigned by
            insertion order with exactly one field per column read. Use `columns`
            to select inputs by name. Omit to infer names and types. For Parquet
            written by DataChain, each field takes one signal picked by `columns`,
            or one top-level signal.
        column: Created column name.
        model_name: Generated model name.
        source: Whether to include info about the source file. It is named
            "source", or the first free "cN_source" if that name is taken.
        session: Session to use for the chain.
        settings: Settings to use for the chain.
        columns: Input columns to read, in order. Accepts original or normalized
            names, e.g. "ZIP Code" or "zip_code". For Parquet exported by DataChain,
            it picks signals as `select()` does, e.g. "p.x". Omit to read only the
            columns the chain uses; all are read with `output` or `column`, or for
            Parquet exported by DataChain.
        kwargs: Parameters to pass to `read_storage`. A directory or glob is
            listed once and the listing is reused for 4 hours, so files added or
            changed since are missed or fail to read. Pass `update=True` to list
            it again.

    Example:
        Read a file or files matching a pattern:
        ```py
        import datachain as dc

        chain = dc.read_parquet("s3://mybucket/file.parquet")
        chain = dc.read_parquet("s3://mybucket/dir/**/*.parquet")
        ```

        Select and rename columns from an ordinary Parquet file with `a, b, c`:
        ```py
        chain = dc.read_parquet(
            "s3://mybucket/file.parquet",
            columns=["c", "a"],
            output={"x": float, "y": float},
        )  # x receives c; y receives a
        ```
        `output={"c": float}` alone supplies one field for three columns and raises
        an error. Use `columns=["c"]` to select c.
    """
    from .storage import read_storage

    chain = read_storage(path, session=session, settings=settings, **kwargs)
    return chain.parse_tabular(
        output=output,
        column=column,
        model_name=model_name,
        source=source,
        columns=columns,
        format="parquet",
        partitioning=partitioning,
    )
