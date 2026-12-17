import errno
import os
import posixpath
from collections.abc import Callable, Iterator
from contextlib import closing, suppress
from dataclasses import dataclass, field
from functools import partial
from itertools import islice
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from datachain import json
from datachain.dataset import DATASET_PREVIEW_ROWS, DatasetDependency
from datachain.error import DatasetNotFoundError
from datachain.lib.file import File
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.utils import DataChainParamsError
from datachain.project import Project
from datachain.query import Session
from datachain.query.dataset import DatasetQuery, ResultIter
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
        import pyarrow as pa

        from datachain.lib.arrow import derive_sys_rand
        from datachain.lib.arrow_format import parquet_schema

        names: list[Any] = schema.db_signals()
        pos = {col: i for i, col in enumerate(rows.columns)}
        user_cols = [pos[col] for col in names[2:]]
        rand_col = pos.get("sys__rand")
        arrow_schema = parquet_schema(schema)
        size_cols = [
            pos[schema.to_db_col(col)]
            for signal in schema.get_signals(File)
            if (col := f"{signal}.size") in arrow_schema.names
            and pa.types.is_integer(arrow_schema.field(col).type)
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


class _SaveTarget(NamedTuple):
    file: File
    format: str
    kind: Literal["file", "directory", "table"]

    def exists_hint(self, *, bound: bool) -> str:
        if self.kind == "file":
            return 'use to="runs" to keep one file per version'
        if self.kind == "directory":
            return "pass version= to save under another version"
        if bound:
            return "check for a concurrent write or table replacement before retrying"
        return "use a new path. A Lance table takes versions of its own dataset only"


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

    if bad := kwargs.keys() - {"chunk_size", "delimiter", "query_script"}:
        raise TypeError(f"save() got an unexpected keyword argument {min(bad)!r}")
    target = resolve_save_target(chain.session, to, format)
    try:
        chunk_size = _validate_positive_int(
            "chunk_size", kwargs.pop("chunk_size", DEFAULT_PARQUET_CHUNK_SIZE)
        )
    except ValueError as exc:
        raise DataChainParamsError(str(exc)) from exc
    csv_opts = {"delimiter": kwargs.pop("delimiter")} if "delimiter" in kwargs else {}
    delim, _, _, storage_opts = parse_csv_options(
        target.format, csv_opts, False, True, DataChainParamsError, chain.signals_schema
    )
    client = chain.session.catalog.get_client(target.file.source)
    return PreparedExternalSave(
        write=partial(_save_to_file, chain, target, chunk_size, delim, storage_opts),
        checkpoint_salt=json.dumps(
            {
                "kind": target.kind,
                "uri": client.get_uri(target.file.path),
                "format": target.format,
                "chunk_size": chunk_size,
                "delimiter": delim,
            },
            sort_keys=True,
        ),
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
    files = st.get("files")
    file_uri = (
        files[0].get("uri") if isinstance(files, list) and len(files) == 1 else None
    )
    if not isinstance(file_uri, str):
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
    return catalog._next_auto_version(ds, update_version)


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
) -> None:
    """Fail fast before running upstream UDFs when the destination already exists."""
    target, fmt, kind = destination
    if kind == "table":
        _check_lance_available(catalog, destination, name, project)
        return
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
        check_target = target.model_copy(
            update={"path": posixpath.join(target.path, f"{next_ver}.{fmt}")}
        )
    fs_path = check_target.get_fs_path()
    client.fs.invalidate_cache(fs_path)
    try:
        exists = client.fs.exists(fs_path)
    except Exception:  # noqa: BLE001
        return
    if exists:
        raise FileExistsError(
            errno.EEXIST,
            f"File already exists ({destination.exists_hint(bound=False)})",
            client.get_uri(check_target.path),
        )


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
    from datachain.lib.arrow_write import write_lance, write_single_file
    from datachain.lib.csv_io import CSV_DELIMITERS, write_csv
    from datachain.lib.external import (
        complete_external_dataset,
        encode_storage_file,
        external_dataset_write,
    )

    from .register import create_external_version, stored_uri

    catalog = owner.session.catalog
    if version is not None:
        chain._query._check_explicit_version(name, version, project)

    all_cols: list[Any] = chain.signals_schema.db_signals(as_columns=True)
    if all(c.name == "sys__id" for c in all_cols):
        raise RuntimeError("No columns to save in the query.")
    user_schema = chain.signals_schema.clone_without_sys_signals()
    target, fmt, kind = destination
    client = catalog.get_client(target.source)
    exec_query = chain._query.clone(new_table=False)

    init_storage: dict[str, Any] = (
        {"format": fmt, "table": {}}
        if kind == "table"
        else {"format": fmt, "files": []}
    )
    try:
        _check_destination_available(
            catalog, destination, name, project, version, update_version
        )
        # Materialize upstream steps/UDFs before claiming CREATED so UDF crashes/OOMs
        # never leave stuck CREATED versions and Lance history is snapshotted fresh.
        select_query = exec_query.apply_steps().select()
        selected_columns = [c.name for c in select_query.selected_columns]
        dataset, claimed_version, job_id = create_external_version(
            owner.session, name, project, user_schema, init_storage,
            version=version, update_version=update_version, **kwargs,
        )  # fmt: skip
        head = None
        stats = _SaveRows()
        file: File | None = None
        with external_dataset_write(catalog, dataset, claimed_version, job_id) as save:
            if kind == "directory":
                leaf = posixpath.join(target.path, f"{claimed_version}.{fmt}")
                target = target.model_copy(update={"path": leaf})
            target_uri = client.get_uri(target.path)
            stored = stored_uri(catalog, target)
            owner_id = dataset.get_version(claimed_version).uuid
            if kind == "table":
                head, _ = _load_lance_history(catalog, name, project, stored, owner_id)
            try:
                with closing(
                    ResultIter(
                        exec_query.catalog.warehouse.dataset_rows_select(select_query),
                        selected_columns,
                    )
                ) as rows:
                    export_schema = SignalSchema({"sys": Sys}) | user_schema
                    chunks = stats.chunks(rows, export_schema, chunk_size)
                    if kind == "table":
                        write_lance(
                            target,
                            export_schema,
                            chunks,
                            mode="overwrite" if head else "create",
                            save=save,
                            expected_head=head,
                            owner=owner_id,
                            history=lambda: _load_lance_history(
                                catalog, name, project, stored, owner_id
                            )[1],
                        )
                    elif fmt in CSV_DELIMITERS:
                        file = write_csv(
                            target,
                            export_schema,
                            chunks,
                            mode="create",
                            save=save,
                            delimiter=delim,
                        )
                    else:
                        file = write_single_file(
                            target, export_schema, chunks, mode="create", save=save
                        )
            except FileExistsError as exc:
                if exc.filename != target_uri:
                    raise
                is_owner_mismatch = (
                    exc.strerror == "Lance table is not owned by this dataset"
                )
                hint = destination.exists_hint(
                    bound=head is not None and not is_owner_mismatch
                )
                raise FileExistsError(
                    errno.EEXIST, f"{exc.strerror} ({hint})", target_uri
                ) from exc

            assert save.signal_schema is not None
            final_user = save.signal_schema.clone_without_sys_signals()
            if save.table is not None:
                storage: dict[str, Any] = {
                    "format": fmt,
                    "table": {"uri": stored, **save.table},
                }
            else:
                assert file is not None
                storage = {
                    "format": fmt,
                    "files": [encode_storage_file(stored, file)],
                    **storage_opts,
                }
            exec_query._link_saved_version(
                dataset, claimed_version, job_id, dependencies
            )
            final_cols: list[Any] = final_user.db_signals(as_columns=True)
            schema = {
                c.name: c.type.to_dict()
                for c in final_cols
                if isinstance(c.type, SQLType)
            }
            complete_external_dataset(
                catalog,
                dataset,
                claimed_version,
                expected_job_id=job_id,
                description=description,
                attrs=attrs,
                feature_schema=final_user.serialize(),
                **({"schema": schema} if schema else {}),
                num_objects=stats.count,
                size=stats.size,
                preview=stats.preview,
                storage=storage,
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
