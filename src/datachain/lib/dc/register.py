import os
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from datachain import semver
from datachain.catalog.catalog import is_namespace_local
from datachain.client.hf import HfClient, _hf_path
from datachain.client.local import FileClient
from datachain.error import (
    ProjectCreateNotAllowedError,
    ProjectNotFoundError,
)
from datachain.lib.external import (
    complete_external_dataset,
    decode_storage_file,
    encode_storage_file,
    external_dataset_write,
)
from datachain.lib.external_storage import (
    is_local_storage_uri,
    local_storage_uri,
    stat_and_blob_sha1,
)
from datachain.lib.file import File
from datachain.lib.settings import Settings
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.utils import DataChainParamsError
from datachain.query import Session
from datachain.query.dataset import DatasetQuery
from datachain.query.schema_sql import schema_columns

from .storage import Listing, list_storage
from .utils import DatasetPrepareError, OutputType, is_studio

if TYPE_CHECKING:
    import pyarrow as pa

    from datachain.catalog import Catalog
    from datachain.dataset import DatasetRecord
    from datachain.project import Project

    from .datachain import DataChain


_REGISTER_ALLOWED_OPTIONS = frozenset(
    {"recursive", "anon", "client_config", "delimiter", "header", "lance_version"}
)
_EXTERNAL_PREFIXES = frozenset({"file://", "s3://", "gs://", "az://", "hf://"})


def stored_uri(catalog: "Catalog", file: File) -> str:
    """Return the storage URI to record for this file."""
    client = catalog.get_client(file.source)
    if not isinstance(client, FileClient):
        return client.get_uri(file.path)
    if not catalog._allows_local_storage():
        raise DataChainParamsError("Local storage is not supported with this metastore")
    return local_storage_uri(file.get_fs_path(), catalog.project_root)


def create_external_version(
    session: Session,
    name: str,
    project: "Project",
    schema: SignalSchema,
    storage: dict[str, Any],
    *,
    query_script: str | None = None,
    **kwargs: Any,
) -> tuple["DatasetRecord", str, str | None]:
    """Create an external dataset version; returns it, its version and job id."""
    from datachain.lib.dc.utils import SysRand

    job = session.get_or_create_job()
    job_id = job.id if job else None
    cols: Any = schema_columns(schema) or schema_columns(SignalSchema({"sys": SysRand}))
    dataset = session.catalog.create_dataset(
        name, project, columns=cols, feature_schema=schema.serialize(),
        job_id=job_id, query_script=query_script or (job.query if job else ""),
        storage=storage, **kwargs,
    )  # fmt: skip
    return dataset, dataset.versions[0].version, job_id


@dataclass
class _Registration:
    schema: SignalSchema
    storage: dict[str, Any]
    num_objects: int | None
    input_schema: "pa.Schema | None" = None


def _inspect_lance_table(
    catalog: "Catalog",
    name: str,
    table_target: File,
    lance_version: int | str | None,
    schema: OutputType,
    csv_in: dict[str, Any],
) -> _Registration:
    import pyarrow as pa

    from datachain.lib import arrow, csv_io, lance_io

    fmt = "lance"
    csv_io.parse_csv_options(fmt, csv_in, allow_ver=False, err_cls=DataChainParamsError)
    declared, col_names = arrow.parse_schema_arg(schema, header=True)
    u = stored_uri(catalog, table_target)
    try:
        ds = lance_io.open_lance_dataset(
            table_target,
            {
                "source": table_target.source,
                "path": table_target.path,
                "version": lance_version,
            },
        )
        tds = lance_io.LanceTableDataset(ds)
        null_free = arrow.null_free_columns(tds)
        arrow.check_file_schema(table_target, tds.schema)
        if declared is not None:
            null_free = arrow.validate_lance_null_free(
                tds, [tds.schema], null_free, declared
            )
        total_rows = ds.count_rows()
    except (OSError, ValueError, pa.ArrowException) as exc:
        raise DatasetPrepareError(name, exc) from exc
    user_schema = arrow.resolve_registered_schema(
        name, [tds.schema], null_free, declared, col_names
    )
    ts = lance_io.lance_commit_time(ds)
    storage: dict[str, Any] = {
        "format": fmt,
        "table": {"uri": u, "version": int(ds.version), "timestamp": ts},
    }
    return _Registration(user_schema, storage, total_rows)


def _pin_files(
    catalog: "Catalog", raw_files: list[File]
) -> dict[str, tuple[dict[str, Any], File]]:
    records: dict[str, tuple[dict[str, Any], File]] = {}
    for f in raw_files:
        f._set_stream(catalog, caching_enabled=False)
        client = catalog.get_client(f.source)
        if client.PREFIX not in _EXTERNAL_PREFIXES:
            raise DataChainParamsError(
                f"Unsupported storage backend: {client.PREFIX!r}"
            )
        u = stored_uri(catalog, f)
        if isinstance(client, HfClient):
            u = _hf_path(u)
        if isinstance(client, FileClient):
            size, mtime, sha1 = stat_and_blob_sha1(f.get_fs_path())
            f = f.model_copy(
                update={
                    "size": size,
                    "etag": f"git:{sha1}",
                    "version": mtime.hex(),
                    "last_modified": datetime.fromtimestamp(mtime, UTC),
                }
            )
        entry = encode_storage_file(u, f)
        if u in records:
            pins = [
                f"{e['version'] or ''}:{e['etag'] or ''}"
                for e in (records[u][0], entry)
            ]
            if pins[0] != pins[1]:
                a, b = sorted(pins)
                raise DataChainParamsError(f"Conflicting pins of {u!r}: {a} and {b}")
            continue
        records[u] = (entry, decode_storage_file(entry, f))

    return records


def _inspect_files(
    listing: Listing,
    uri: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    name: str,
    fmt: str | None,
    schema: OutputType,
    csv_in: dict[str, Any],
) -> _Registration:
    import pyarrow as pa

    from datachain.lib import arrow, csv_io, lance_io
    from datachain.lib.arrow_format import infer_dataset_format

    catalog = listing.session.catalog
    hf_refs: dict[tuple[str, str, str], str] = {}
    listing.uris = [_hf_path(u, catalog=catalog, refs=hf_refs) for u in listing.uris]
    raw_files = [
        File(**row._asdict())
        for page in listing._pages(exclude_hidden=True)
        for row in page
    ]
    if not raw_files:
        raise FileNotFoundError(f"No files found matching {uri!r}")

    if fmt is None:
        fmts = {infer_dataset_format(f.path) for f in raw_files}
        if len(fmts) == 1:
            fmt = fmts.pop()
        if fmt is None:
            raise DataChainParamsError(
                f"Cannot infer a single dataset format from {uri!r}; specify format="
            )

    _, header, _, storage_opts = csv_io.parse_csv_options(
        fmt, csv_in, allow_ver=False, err_cls=DataChainParamsError
    )
    declared, col_names = arrow.parse_schema_arg(schema, header=header)
    if fmt == "lance":
        lance_io.lance_file_reader()

    records = _pin_files(catalog, raw_files)
    uris = sorted(records)
    entries = [records[u][0] for u in uris]
    files = [records[u][1] for u in uris]
    ds_kwargs = csv_io.csv_dataset_kwargs(
        fmt,
        storage_opts.get("options"),
        signal_schema=declared,
        column_names=col_names,
    )

    try:
        schemas, null_free, total_rows = arrow.schemas_from_files(
            files, count_rows=True, **ds_kwargs
        )
        input_schema = schemas[0]
        hive = fmt == "parquet" and arrow.hive_partitioning(uris, input_schema)
        if hive:
            for u in records:
                arrow.hive_expression(u, hive[0])
            schemas = [arrow.with_fields(s, hive[0]) for s in schemas]
            null_free = null_free - set(hive[0].names) | hive[1]
        for file, file_schema in zip(files, schemas, strict=True):
            arrow.check_file_schema(file, file_schema)
        if fmt == "lance" and declared is not None:
            null_free = arrow.validate_lance_null_free(
                files, schemas, null_free, declared
            )
    except (ValueError, pa.ArrowException) as exc:
        raise DatasetPrepareError(name, exc) from exc
    user_schema = arrow.resolve_registered_schema(
        name, schemas, null_free, declared, col_names
    )
    storage = {"format": fmt, "files": entries, **storage_opts}
    if hive:
        storage["partitioning"] = {"flavor": "hive", "fields": hive[0].names}
    return _Registration(user_schema, storage, total_rows, input_schema)


def _find_lance_table(listing: Listing, name: str) -> File | None:
    from datachain.lib.arrow_format import infer_dataset_format
    from datachain.lib.dc.storage_pattern import storage_sources
    from datachain.lib.lance_io import has_lance_versions

    routes = storage_sources(listing.uris, listing.recursive)
    session = listing.session
    catalog = session.catalog
    tables: list[File] = []
    non_tables = 0
    for route_uri, pattern in routes:
        if pattern:
            non_tables += 1
            continue
        stripped = route_uri.rstrip("/\\")
        if not route_uri.endswith(("/", "\\")) and infer_dataset_format(stripped) in (
            "parquet",
            "csv",
            "tsv",
        ):
            non_tables += 1
            continue
        target = File.at(stripped, session=session)
        catalog.source_client_configs[target.source] = listing.client_config
        client = catalog.get_client(target.source)
        if target.path and has_lance_versions(target, client):
            tables.append(target)
        else:
            non_tables += 1
    if not tables:
        return None
    if len(tables) == 1 and non_tables == 0:
        return tables[0]
    raise DatasetPrepareError(
        name,
        "Cannot combine a Lance table with other URIs in register_dataset(); "
        "register each Lance table separately",
    )


def _validate_options(
    format: str | None, settings: dict | None, update_version: str, read_options: dict
) -> tuple[str | None, int | str | None]:
    if "output" in read_options:
        raise DataChainParamsError("Use 'schema=' instead of 'output='")
    from datachain.lib.arrow_format import DATASET_FORMATS

    if unknown := set(read_options) - _REGISTER_ALLOWED_OPTIONS:
        bad = ", ".join(sorted(unknown))
        raise DataChainParamsError(f"Unsupported option(s) in register_dataset: {bad}")
    lance_version = read_options.get("lance_version")
    if isinstance(lance_version, bool) or not isinstance(
        lance_version, int | str | None
    ):
        raise DataChainParamsError("lance_version must be an int or string")
    if settings:
        Settings(**settings)
    if update_version not in ("major", "minor", "patch"):
        raise DataChainParamsError("update_version must be one of major, minor, patch")
    fmt_arg = None
    if format is not None:
        fmt_arg = format.lower() if isinstance(format, str) else ""
        if fmt_arg not in DATASET_FORMATS:
            raise DataChainParamsError(f"Unsupported dataset format: {format!r}")
    return fmt_arg, lance_version


def register_dataset(
    name: str,
    uri: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    *,
    version: str | None = None,
    format: str | None = None,
    schema: OutputType = None,
    description: str | None = None,
    attrs: list[str] | None = None,
    update_version: str = "patch",
    session: Session | None = None,
    settings: dict | None = None,
    in_memory: bool = False,
    **read_options: Any,
) -> "DataChain":
    """Register existing file(s), a directory, or a glob as an external dataset
    version without copying data into the warehouse. The version stores a
    preview of the first 20 rows.

    Parameters:
        name: Dataset name, optionally qualified (`namespace.project.name`) or
            suffixed with `@version` (e.g. `"logs@1.0.0"`).
        uri: File path, directory, glob pattern, or list of URIs. A Lance
            table directory is registered at its current table version.
            Parquet files in Hive `key=value/` directories get the partition
            columns: with the types a DataChain footer declares, else `int` when
            every value is a plain int64 integer and `str` otherwise.
        version: Optional explicit semantic version string.
        format: File format (`"parquet"`, `"lance"`, `"csv"`, or `"tsv"`).
            Inferred from file extensions when omitted.
        schema: Optional schema as a `dict[str, type]`, `DataModel` subclass,
            or list of column names. Inferred from file footers or CSV sample
            rows when omitted (required when `header=False`). Registered
            CSV/TSV versions record `num_objects=None` (unknown row count).
        description: Optional dataset description.
        attrs: Optional dataset attributes.
        update_version: Version increment strategy (`"major"`, `"minor"`, or
            `"patch"`). Defaults to `"patch"`.
        session: Optional session instance.
        settings: Optional settings dictionary for the returned chain.
        in_memory: If True, creates an in-memory session when `session` is None.
        **read_options: Discovery options (`recursive`, `anon`, `client_config`),
            CSV/TSV options (`delimiter`, defaulting to `","` for CSV and
            tab for TSV, and `header`), and `lance_version`, a Lance table
            version number or tag to pin instead of the current one.

    Example:
        ```py
        import datachain as dc
        dc.register_dataset("logs", "s3://bucket/logs/*.parquet")
        dc.register_dataset("cats", "data/cats.csv", schema={"id": int, "name": str})
        ```
    """
    from datachain.lib import arrow

    from .datasets import read_dataset

    fmt_arg, lance_version = _validate_options(
        format, settings, update_version, read_options
    )
    uri_arg: Any = (
        list(uri)
        if isinstance(uri, Sequence) and not isinstance(uri, (str, bytes, os.PathLike))
        else uri
    )
    if not uri_arg:
        raise DataChainParamsError("No URIs provided")

    listing = list_storage(
        uri_arg, session=session, in_memory=in_memory, versions=True,
        recursive=read_options.get("recursive", True), anon=read_options.get("anon"),
        client_config=read_options.get("client_config"),
    )  # fmt: skip
    active_session = listing.session
    listing._session, catalog = active_session, active_session.catalog
    if not catalog._allows_local_storage() and any(
        is_local_storage_uri(u) for u in listing.uris
    ):
        raise DataChainParamsError("Local storage is not supported with this metastore")
    csv_in: dict[str, Any] = {
        k: read_options[k] for k in ("delimiter", "header") if k in read_options
    }
    table_target = _find_lance_table(listing, name)
    if table_target is None and lance_version is not None:
        raise DatasetPrepareError(name, f"'{uri}' is not a Lance table")
    identifier = catalog.parse_dataset_name(
        name,
        version=version,
    )
    try:
        create_proj = is_studio() or is_namespace_local(identifier.namespace)
        project = catalog.metastore.get_project(
            identifier.project, identifier.namespace, create=create_proj
        )
    except ProjectNotFoundError as exc:
        raise ProjectCreateNotAllowedError("Creating project is not allowed") from exc
    if identifier.version is not None:
        semver.validate(identifier.version)
        DatasetQuery(session=active_session)._check_explicit_version(
            identifier.name, identifier.version, project
        )

    if table_target is not None:
        if fmt_arg is not None and fmt_arg != "lance":
            raise DataChainParamsError(f"Unsupported dataset format: {format!r}")
        registration = _inspect_lance_table(
            catalog, identifier.name, table_target, lance_version, schema, csv_in
        )
    else:
        registration = _inspect_files(
            listing, uri, identifier.name, fmt_arg, schema, csv_in
        )

    dataset, ver, job_id = create_external_version(
        active_session,
        identifier.name,
        project,
        registration.schema,
        registration.storage,
        version=identifier.version,
        update_version=update_version,
    )
    with external_dataset_write(catalog, dataset, ver, job_id):
        preview = arrow._external_preview(
            dataset.get_version(ver), active_session, registration.input_schema
        )
        if job_id:
            catalog.metastore.link_dataset_version_to_job(
                dataset.versions[0].id, job_id, is_creator=True
            )
        complete_external_dataset(
            catalog,
            dataset,
            ver,
            num_objects=registration.num_objects,
            size=0 if not list(registration.schema.get_signals(File)) else None,
            preview=preview,
            description=description,
            attrs=attrs,
            expected_job_id=job_id,
            storage=registration.storage,
        )
    return read_dataset(
        identifier.name, namespace=project.namespace.name, project=project.name,
        version=ver, session=active_session, settings=settings,
    )  # fmt: skip
