import errno
import os
import posixpath
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, suppress
from dataclasses import dataclass, field
from functools import partial
from itertools import islice
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from datachain import json
from datachain.dataset import DATASET_PREVIEW_ROWS, DatasetDependency
from datachain.error import DatasetNotFoundError
from datachain.lib.file import File
from datachain.lib.schema.graph import resolve_node
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.utils import DataChainParamsError
from datachain.project import Project
from datachain.query import Session
from datachain.query.dataset import DatasetQuery, ResultIter
from datachain.query.schema_sql import schema_columns
from datachain.sql.types import SQLType
from datachain.utils import _validate_positive_int, batched, safe_closing

from .datachain import DEFAULT_PARQUET_CHUNK_SIZE
from .utils import Sys

if TYPE_CHECKING:
    from .datachain import DataChain


def _column_chunks(rows: Iterator[Any], chunk_size: int) -> Iterator[list[list[Any]]]:
    with safe_closing(rows):
        for chunk in batched(rows, chunk_size):
            yield [list(col) for col in zip(*chunk, strict=True)]


@dataclass
class _SaveRows:
    count: int = 0
    size: int = 0
    preview: list[dict[str, Any]] = field(default_factory=list)

    def chunks(
        self, rows: "ResultIter", schema: SignalSchema, chunk_size: int
    ) -> Iterator[list[list[Any]]]:
        from datachain.lib.arrow import derive_sys_rand
        from datachain.lib.arrow_format import file_size_columns, parquet_schema

        names: list[Any] = schema.db_signals()
        pos = {col: i for i, col in enumerate(rows.columns)}
        user_cols = [pos[col] for col in names[2:]]
        rand_col = pos.get("sys__rand")
        arrow_schema = parquet_schema(schema)
        size_cols = [
            pos[resolve_node(schema.graph, col).db_name]
            for col in file_size_columns(schema, arrow_schema)
        ]
        for batch in _column_chunks(iter(rows), chunk_size):
            ids = list(range(self.count + 1, self.count + len(batch[0]) + 1))
            rands = batch[rand_col] if rand_col is not None else None
            if rands is None:
                rands = derive_sys_rand(ids).to_pylist()
            elif None in rands:
                derived = derive_sys_rand(ids).to_pylist()
                rands = [derived[i] if v is None else v for i, v in enumerate(rands)]
            columns = [ids, rands, *(batch[i] for i in user_cols)]
            self.count += len(ids)
            self.size += sum(v for i in size_cols for v in batch[i] if v is not None)
            take = DATASET_PREVIEW_ROWS - len(self.preview)
            if take:
                self.preview.extend(
                    dict(zip(names, row, strict=True))
                    for row in islice(zip(*columns, strict=True), take)
                )
            yield columns


EXTERNAL_ONLY_SAVE_KWARGS = frozenset(
    {
        "delimiter",
        "chunk_size",
        "overwrite",
        "table",
        "partition_cols",
        "max_rows_per_file",
        "max_shard_bytes",
    }
)
_EXTERNAL_ALLOWED_KWARGS = frozenset(
    {
        "chunk_size",
        "delimiter",
        "query_script",
        "partition_cols",
        "max_rows_per_file",
        "max_shard_bytes",
    }
)


def _optional_positive_int(name: str, value: Any) -> int | None:
    if value is None:
        return None
    try:
        return _validate_positive_int(name, value)
    except ValueError as exc:
        raise DataChainParamsError(str(exc)) from exc


class _SaveTarget(NamedTuple):
    file: File
    format: str
    kind: Literal["file", "directory", "table"]
    partition_cols: tuple[str, ...] = ()
    max_rows_per_file: int | None = None
    max_shard_bytes: int | None = None

    @property
    def multi_file(self) -> bool:
        return bool(
            self.partition_cols
            or self.max_rows_per_file is not None
            or self.max_shard_bytes is not None
        )

    def for_version(self, ver: str) -> File:
        if self.kind != "directory":
            return self.file
        leaf = (
            posixpath.join(self.file.path, ver)
            if self.multi_file
            else posixpath.join(self.file.path, f"{ver}.{self.format}")
        )
        return self.file.model_copy(update={"path": leaf})

    def exists_hint(self, *, bound: bool) -> str:
        if self.kind == "file":
            return 'use to="runs" to keep one file per version'
        if self.kind == "directory":
            return "pass version= to save under another version"
        if bound:
            return "check for a concurrent write or table replacement before retrying"
        return "use a new path. A Lance table takes versions of its own dataset only"


def _parse_parquet_layout_options(
    target: _SaveTarget,
    user_schema: SignalSchema,
    kwargs: dict[str, Any],
) -> _SaveTarget:
    raw_part = kwargs.pop("partition_cols", None)
    raw_rows = kwargs.pop("max_rows_per_file", None)
    raw_bytes = kwargs.pop("max_shard_bytes", None)
    if raw_part is None and raw_rows is None and raw_bytes is None:
        return target
    if target.kind != "directory" or target.format != "parquet":
        raise DataChainParamsError(
            "partition_cols, max_rows_per_file, and max_shard_bytes require "
            "a Parquet directory target without an extension"
        )
    part_cols: tuple[str, ...] = ()
    if raw_part is not None:
        if isinstance(raw_part, str):
            part_cols = (raw_part,)
        elif isinstance(raw_part, Sequence) and not isinstance(
            raw_part, (bytes, bytearray)
        ):
            part_cols = tuple(raw_part)
        else:
            raise DataChainParamsError("partition_cols must be a sequence of names")
        if not part_cols or not all(isinstance(c, str) and c for c in part_cols):
            raise DataChainParamsError("partition_cols must be non-empty column names")
        if len(set(part_cols)) != len(part_cols):
            raise DataChainParamsError("partition_cols cannot contain duplicates")
    max_rows = _optional_positive_int("max_rows_per_file", raw_rows)
    max_bytes = _optional_positive_int("max_shard_bytes", raw_bytes)
    if max_bytes is not None and part_cols:
        raise DataChainParamsError(
            "max_shard_bytes cannot be combined with partition_cols"
        )
    if part_cols:
        import pyarrow as pa

        from datachain.lib.arrow import _is_hive_scalar_type
        from datachain.lib.arrow_format import parquet_schema

        pq_schema = parquet_schema(user_schema)
        user_names = set(
            user_schema.user_signals(
                include_hidden=True, include_sys=True, include_sentinels=False
            )
        )
        names = set(pq_schema.names) & user_names
        for col in part_cols:
            if col not in names:
                raise DataChainParamsError(
                    f"partition_cols column {col!r} is not a scalar column in the chain"
                )
            col_type = pq_schema.field(col).type
            if not _is_hive_scalar_type(col_type) or pa.types.is_binary(col_type):
                raise DataChainParamsError(
                    f"partition_cols column {col!r} has unsupported Hive type "
                    f"{col_type}"
                )
        if names <= set(part_cols):
            raise DataChainParamsError(
                "partition_cols must leave at least one column in the files"
            )
    return target._replace(
        partition_cols=part_cols,
        max_rows_per_file=max_rows,
        max_shard_bytes=max_bytes,
    )


@dataclass(frozen=True)
class PreparedExternalSave:
    """Validated external save target and its checkpoint/delta hooks."""

    write: Callable[..., "DataChain"]
    checkpoint_salt: str
    matches_version: Callable[[Any], bool]


def prepare_external_save(
    chain: "DataChain",
    to: str | os.PathLike[str],
    format: str | None,
    kwargs: dict[str, Any],
) -> PreparedExternalSave:
    """Validate the destination and bind the writer for this save."""
    from datachain.lib.csv_io import parse_csv_options

    if bad := kwargs.keys() - _EXTERNAL_ALLOWED_KWARGS:
        raise TypeError(f"save() got an unexpected keyword argument {min(bad)!r}")
    target = resolve_save_target(chain.session, to, format)
    target = _parse_parquet_layout_options(
        target, chain.signals_schema.clone_without_sys_signals(), kwargs
    )
    chunk_size = _optional_positive_int(
        "chunk_size", kwargs.pop("chunk_size", DEFAULT_PARQUET_CHUNK_SIZE)
    )
    assert chunk_size is not None
    csv_opts = {"delimiter": kwargs.pop("delimiter")} if "delimiter" in kwargs else {}
    delim, _, _, storage_opts = parse_csv_options(
        target.format, csv_opts, False, True, DataChainParamsError, chain.signals_schema
    )
    client = chain.session.catalog.get_client(target.file.source)
    salt_data: dict[str, Any] = {
        "kind": target.kind,
        "uri": client.get_uri(target.file.path),
        "format": target.format,
        "chunk_size": chunk_size,
        "delimiter": delim,
    }
    if target.multi_file:
        salt_data.update(
            {
                "partition_cols": list(target.partition_cols),
                "max_rows_per_file": target.max_rows_per_file,
                "max_shard_bytes": target.max_shard_bytes,
            }
        )
    return PreparedExternalSave(
        write=partial(_save_to_file, chain, target, chunk_size, delim, storage_opts),
        checkpoint_salt=json.dumps(salt_data, sort_keys=True),
        matches_version=partial(
            _matches_saved_version, chain.session.catalog, target, delim
        ),
    )


def _matches_saved_version(
    catalog: Any,
    destination: _SaveTarget,
    delim: str,
    version: Any,
) -> bool:
    """Whether ``version`` already holds the same external target and format."""
    from datachain.lib.csv_io import CSV_DELIMITERS

    from .register import stored_uri

    st = version.storage if version.is_external else None
    raw_opts = st.get("options") if isinstance(st, dict) else None
    opts: dict[str, Any] = raw_opts if isinstance(raw_opts, dict) else {}
    if (
        not isinstance(st, dict)
        or st.get("format") != destination.format
        or (
            destination.format in CSV_DELIMITERS
            and (opts.get("delimiter") or CSV_DELIMITERS[destination.format]) != delim
        )
    ):
        return False
    target_uri = stored_uri(catalog, destination.file)
    if destination.kind == "table":
        table = st.get("table")
        if not isinstance(table, dict) or not isinstance(table.get("uri"), str):
            return False
        from datachain.lib.external import _canonical_lance_uri

        return _canonical_lance_uri(
            table["uri"], catalog.project_root
        ) == _canonical_lance_uri(target_uri, catalog.project_root)
    return _matches_saved_files(destination, target_uri, st, version)


def _matches_saved_files(
    destination: _SaveTarget,
    target_uri: str,
    st: dict[str, Any],
    version: Any,
) -> bool:
    files = st.get("files")
    if not isinstance(files, list) or not files:
        return False
    saved_part = (st.get("partitioning") or {}).get("fields") or []
    if destination.kind == "directory" and destination.multi_file:
        ver_prefix = f"{target_uri.rstrip('/')}/{version.version}/"
        files_match = all(
            isinstance(e, dict)
            and isinstance(u := e.get("uri"), str)
            and u.startswith(ver_prefix)
            for e in files
        )
        part_match = (
            saved_part == list(destination.partition_cols)
            or (version.num_objects == 0 and not saved_part)
            if destination.partition_cols
            else not saved_part
        )
        rows_ok = (
            destination.max_rows_per_file is None
            or version.num_objects is None
            or version.num_objects <= len(files) * destination.max_rows_per_file
        )
        return files_match and part_match and rows_ok
    if (
        saved_part
        or len(files) != 1
        or not isinstance(file_uri := files[0].get("uri"), str)
    ):
        return False
    if destination.kind == "file":
        return file_uri.rstrip("/") == target_uri.rstrip("/")
    return posixpath.dirname(file_uri.rstrip("/")) == target_uri.rstrip("/")


def _load_lance_history(
    catalog: Any, name: str, project: Project, stored: str, owner_id: str
):
    from datachain.lib.external import lance_commit_history

    versions = catalog.get_dataset(
        name,
        project.namespace.name,
        project.name,
        versions=None,
        include_removed=True,
    ).all_versions
    return lance_commit_history(
        versions, stored, catalog.project_root, exclude_uuid=owner_id
    )


def resolve_save_target(
    session: Session,
    to: str | os.PathLike[str],
    format: str | None,
) -> _SaveTarget:
    """Resolve a destination to a single file, version directory or Lance table."""
    to_str = os.fspath(to)
    if not isinstance(to_str, str) or not to_str:
        raise DataChainParamsError(f"Invalid save target: {to_str!r}")
    from datachain.client.publish import (
        check_create_target,
        is_dir_target,
        target_ext,
        write_target,
    )
    from datachain.lib.arrow_format import DATASET_FORMAT_BY_EXT, DATASET_FORMATS
    from datachain.lib.lance_io import lance_storage_options, require_lance

    from .register import stored_uri

    try:
        target = write_target(to_str, session, dirs=True)
        ext = target_ext(target)
        ext_fmt = DATASET_FORMAT_BY_EXT.get(ext)
        if ext and ext_fmt is None:
            raise DataChainParamsError(
                f"Unsupported save target extension {ext!r}. Use .parquet, .pq, "
                ".csv, or .tsv for a single file, .lance for a Lance table, "
                "or an extensionless directory for versioned files."
            )
        if format is None:
            fmt = ext_fmt or "parquet"
        elif isinstance(format, str) and format.lower() in DATASET_FORMATS:
            fmt = format.lower()
        else:
            raise DataChainParamsError(f"Unsupported save format: {format!r}")
        if ext_fmt and fmt != ext_fmt:
            raise DataChainParamsError(
                f"format {fmt!r} does not match the target extension: {to_str!r}"
            )
        if ext and ext != ".lance" and is_dir_target(to_str):
            raise DataChainParamsError(
                f"Single-file target {to_str!r} cannot end in a slash"
            )
        client = session.catalog.get_client(target.source)
        check_create_target(target, client)
        stored_uri(session.catalog, target)
        if fmt == "lance":
            require_lance()
            lance_storage_options(
                target.source, session.catalog.client_config_for(target.source)
            )
            return _SaveTarget(target, fmt, "table")
        return _SaveTarget(target, fmt, "file" if ext else "directory")
    except (NotImplementedError, ValueError) as exc:
        err = (
            f"Unsupported storage backend: {to_str!r}"
            if isinstance(exc, NotImplementedError)
            else str(exc)
        )
        raise DataChainParamsError(err) from exc


def _predict_next_version(
    catalog: Any,
    name: str,
    project: Project,
    version: str | None,
    update_version: str | None,
) -> str:
    if version is not None:
        return version
    try:
        ds = catalog.get_dataset(
            name,
            project.namespace.name,
            project.name,
            versions=None,
            include_removed=True,
        )
    except DatasetNotFoundError:
        return "1.0.0"
    return ds.next_version(update_version)


def _check_lance_available(
    catalog: Any,
    destination: _SaveTarget,
    name: str,
    project: Project,
) -> None:
    from datachain.lib.arrow_write import (
        _COMPLETE_LANCE_STATUSES,
        _can_rebase_orphan_lance,
        _lance_owner,
    )
    from datachain.lib.lance_io import (
        has_lance_versions,
        holds_non_lance,
        lance_commit_time,
        lance_storage_options,
        require_lance,
    )

    from .register import stored_uri

    target = destination.file
    client = catalog.get_client(target.source)
    dst_path = target.get_fs_path()
    uri = client.get_uri(target.path)
    client.fs.invalidate_cache(dst_path)
    try:
        has_table = has_lance_versions(target, client)
    except Exception:  # noqa: BLE001
        return
    if not has_table:
        has_file = False
        with suppress(Exception):
            has_file = holds_non_lance(client, dst_path)
        if has_file:
            hint = destination.exists_hint(bound=False)
            raise FileExistsError(
                errno.EEXIST, f"Not a Lance table, already exists ({hint})", uri
            )
        return
    try:
        head, owners = _load_lance_history(
            catalog, name, project, stored_uri(catalog, target), ""
        )
    except DatasetNotFoundError:
        head, owners = None, {}
    try:
        opts = lance_storage_options(
            target.source, catalog.client_config_for(target.source)
        )
        head_ds = require_lance().dataset(dst_path, storage_options=opts)
        if head is None:
            ok = _can_rebase_orphan_lance(target, None, head_ds, None, owners)
        else:
            head_owner = _lance_owner(head_ds)
            ok = (
                head_owner is not None
                and owners.get(head_owner) in _COMPLETE_LANCE_STATUSES
            ) or _can_rebase_orphan_lance(target, None, head_ds, head, owners)
    except Exception:  # noqa: BLE001
        return
    if not ok:
        is_registered = (
            head is not None
            and int(head_ds.version) == int(head["version"])
            and lance_commit_time(head_ds) == head.get("timestamp")
        )
        msg = (
            "Lance table is not owned by this dataset"
            if is_registered
            else "Lance table already exists"
        )
        hint = destination.exists_hint(bound=head is not None and not is_registered)
        raise FileExistsError(errno.EEXIST, f"{msg} ({hint})", uri)


def _check_destination_available(
    catalog: Any,
    destination: _SaveTarget,
    name: str,
    project: Project,
    version: str | None,
    update_version: str | None,
) -> File:
    """Fail fast before running upstream UDFs when the destination already exists."""
    target, kind = destination.file, destination.kind
    if kind == "table":
        _check_lance_available(catalog, destination, name, project)
        return target
    client = catalog.get_client(target.source)
    check_target = target
    if kind == "directory":
        base_path = target.get_fs_path()
        client.fs.invalidate_cache(base_path)
        try:
            is_file = client.fs.isfile(base_path)
        except Exception:  # noqa: BLE001
            is_file = False
        if is_file:
            hint = destination.exists_hint(bound=False)
            raise FileExistsError(
                errno.EEXIST,
                f"Target exists and is a file ({hint})",
                client.get_uri(target.path),
            )
        next_ver = _predict_next_version(
            catalog, name, project, version, update_version
        )
        check_target = destination.for_version(next_ver)
        if destination.multi_file:
            from datachain.lib.arrow_write import is_dir_occupied

            if is_dir_occupied(client, check_target):
                hint = destination.exists_hint(bound=False)
                raise FileExistsError(
                    errno.EEXIST,
                    f"Directory already exists ({hint})",
                    client.get_uri(check_target.path),
                )
            return check_target
    fs_path = check_target.get_fs_path()
    client.fs.invalidate_cache(fs_path)
    try:
        exists = client.fs.exists(fs_path)
    except Exception:  # noqa: BLE001
        return check_target
    if exists:
        raise FileExistsError(
            errno.EEXIST,
            f"File already exists ({destination.exists_hint(bound=False)})",
            client.get_uri(check_target.path),
        )
    return check_target


def _encode_saved_storage(
    catalog: Any,
    destination: _SaveTarget,
    stored: str,
    storage_opts: dict[str, Any],
    table_meta: dict[str, Any] | None,
    files: list[File],
    row_count: int,
) -> dict[str, Any]:
    from datachain.lib.external import encode_storage_file

    from .register import stored_uri

    fmt = destination.format
    if table_meta is not None:
        return {"format": fmt, "table": {"uri": stored, **table_meta}}
    entries = sorted(
        (encode_storage_file(stored_uri(catalog, f), f) for f in files),
        key=lambda e: e["uri"],
    )
    storage: dict[str, Any] = {"format": fmt, "files": entries, **storage_opts}
    if destination.partition_cols and row_count > 0:
        storage["partitioning"] = {
            "flavor": "hive",
            "fields": list(destination.partition_cols),
        }
    return storage


def _write_external_rows(
    warehouse: Any,
    select_query: Any,
    selected_columns: list[str],
    destination: _SaveTarget,
    dst: File,
    export_schema: SignalSchema,
    chunk_size: int,
    delim: str,
    save: Any,
    stats: _SaveRows,
    *,
    head: dict[str, Any] | None,
    owner_id: str,
    history_fn: Callable[[], dict[str, int]],
) -> list[File]:
    from datachain.lib.arrow_write import (
        write_lance,
        write_parquet_directory,
        write_single_file,
    )
    from datachain.lib.csv_io import CSV_DELIMITERS, write_csv

    with closing(
        ResultIter(warehouse.dataset_rows_select(select_query), selected_columns)
    ) as rows:
        chunks = stats.chunks(rows, export_schema, chunk_size)
        if destination.kind == "table":
            write_lance(
                dst,
                export_schema,
                chunks,
                mode="overwrite" if head else "create",
                save=save,
                expected_head=head,
                owner=owner_id,
                history=history_fn,
            )
            return []
        if destination.format in CSV_DELIMITERS:
            return [
                write_csv(
                    dst,
                    export_schema,
                    chunks,
                    mode="create",
                    save=save,
                    delimiter=delim,
                )
            ]
        if destination.multi_file:
            return write_parquet_directory(
                dst,
                export_schema,
                chunks,
                partition_cols=destination.partition_cols,
                max_rows_per_file=destination.max_rows_per_file,
                max_shard_bytes=destination.max_shard_bytes,
                save=save,
            )
        written = write_single_file(
            dst, export_schema, chunks, mode="create", save=save
        )
        assert written is not None
        return [written]


def _save_to_file(
    owner: "DataChain",
    destination: _SaveTarget,
    chunk_size: int,
    delim: str,
    storage_opts: dict[str, Any],
    chain: "DataChain",
    *,
    name: str,
    version: str | None,
    project: Project,
    description: str | None = None,
    attrs: list[str] | None = None,
    update_version: str | None = None,
    dependencies: list[DatasetDependency] | None = None,
    **kwargs,
) -> "DataChain":
    from datachain.lib.external import (
        complete_external_dataset,
        external_dataset_write,
    )
    from datachain.lib.native_export import (
        plan_native_save_parquet,
        write_native_save_parquet,
    )
    from datachain.query.parquet import (
        NativeScanDeclined,
        _SinglePassFallbackError,
        resolve_native_scan_mode,
        run_with_single_pass,
    )

    from .register import create_external_version, stored_uri

    catalog = owner.session.catalog
    if version is not None:
        chain._query._check_explicit_version(name, version, project)

    all_cols: list[Any] = schema_columns(chain.signals_schema)
    if all(c.name == "sys__id" for c in all_cols):
        raise RuntimeError("No columns to save in the query.")
    user_schema = chain.signals_schema.clone_without_sys_signals()
    export_schema = SignalSchema({"sys": Sys}) | user_schema
    fmt, kind = destination.format, destination.kind
    exec_query = chain._query.clone(new_table=False)
    init_storage: dict[str, Any] = (
        {"format": fmt, "table": {}}
        if kind == "table"
        else {"format": fmt, "files": []}
    )

    def _claim_and_complete(
        select_query: Any,
        copy_runner: Callable[[Callable[[], Any], str | None], Any] | None = None,
    ) -> tuple[str, SignalSchema]:
        client = catalog.get_client(destination.file.source)
        selected_columns = [c.name for c in select_query.selected_columns]
        use_native = native_plan is not None and all(
            c in selected_columns for c in native_plan.db_signals[2:]
        )
        if native_plan is not None and not use_native:
            if resolve_native_scan_mode(exec_query.ext_settings) == "require":
                raise NativeScanDeclined(
                    ("missing projected column for native external save",)
                )
            if copy_runner is not None:
                raise _SinglePassFallbackError
        dataset, ver, job_id = create_external_version(
            owner.session, name, project, user_schema, init_storage,
            version=version, update_version=update_version, **kwargs,
        )  # fmt: skip
        head = None
        stats = _SaveRows()
        files: list[File] = []
        with external_dataset_write(catalog, dataset, ver, job_id) as save:
            dst = destination.for_version(ver)
            dst_uri = client.get_uri(dst.path)
            stored = stored_uri(catalog, dst)
            owner_id = dataset.get_version(ver).uuid
            if kind == "table":
                head, _ = _load_lance_history(catalog, name, project, stored, owner_id)
            try:
                if use_native and native_plan is not None:
                    res = write_native_save_parquet(
                        exec_query.catalog.warehouse,
                        native_plan,
                        select_query,
                        dst,
                        save,
                        copy_runner=copy_runner,
                    )
                    files = [res.file]
                    stats.count, stats.size, stats.preview = (
                        res.num_objects,
                        res.size,
                        res.preview,
                    )
                else:
                    files = _write_external_rows(
                        exec_query.catalog.warehouse,
                        select_query,
                        selected_columns,
                        destination,
                        dst,
                        export_schema,
                        chunk_size,
                        delim,
                        save,
                        stats,
                        head=head,
                        owner_id=owner_id,
                        history_fn=lambda: _load_lance_history(
                            catalog, name, project, stored, owner_id
                        )[1],
                    )
            except FileExistsError as exc:
                if exc.filename != dst_uri:
                    raise
                is_owner_mismatch = (
                    exc.strerror == "Lance table is not owned by this dataset"
                )
                hint = destination.exists_hint(
                    bound=head is not None and not is_owner_mismatch
                )
                raise FileExistsError(
                    errno.EEXIST, f"{exc.strerror} ({hint})", dst_uri
                ) from exc

            assert save.signal_schema is not None
            final_u = save.signal_schema.clone_without_sys_signals()
            storage = _encode_saved_storage(
                catalog,
                destination,
                stored,
                storage_opts,
                save.table,
                files,
                stats.count,
            )
            final_cols: list[Any] = schema_columns(final_u)
            schema = {
                c.name: c.type.to_dict()
                for c in final_cols
                if isinstance(c.type, SQLType)
            }
            complete_external_dataset(
                catalog,
                dataset,
                ver,
                expected_job_id=job_id,
                dependencies=exec_query._dependency_records(dependencies),
                description=description,
                attrs=attrs,
                feature_schema=final_u.serialize(),
                **({"schema": schema} if schema else {}),
                num_objects=stats.count,
                size=stats.size,
                preview=stats.preview,
                storage=storage,
            )
        return ver, final_u

    try:
        check_target = _check_destination_available(
            catalog, destination, name, project, version, update_version
        )
        native_plan = (
            plan_native_save_parquet(
                chain,
                export_schema,
                check_target,
                multi_file=destination.multi_file,
                chunk_size=chunk_size,
            )
            if fmt == "parquet"
            else None
        )
        # When single-pass copy applies (pure native scan with no UDFs), the
        # fused COPY runs inside _claim_and_complete; otherwise upstream
        # steps/UDFs are materialized before claiming CREATED so UDF
        # crashes/OOMs never leave stuck CREATED versions and Lance history is fresh.
        claimed_version, final_user = run_with_single_pass(
            exec_query,
            lambda qg, rc: _claim_and_complete(qg.select(), rc),
            enabled=native_plan is not None,
        )
    finally:
        exec_query.cleanup()
    final_schema = (
        SignalSchema({"sys": Sys}) | final_user
        if final_user.values
        else chain.signals_schema
    )
    q = DatasetQuery(
        name=name, project_name=project.name, namespace_name=project.namespace.name,
        version=claimed_version, session=owner.session,
    )  # fmt: skip
    return owner._evolve(query=q, signal_schema=final_schema)
