import logging
import os
import traceback
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

import sqlalchemy
from fsspec.implementations.local import LocalFileSystem

from datachain.client.s3 import ClientS3
from datachain.dataset import DatasetRecord, DatasetStatus
from datachain.error import ConcurrentDatasetModificationError, DataChainError
from datachain.fs.utils import path_to_fsspec_uri
from datachain.lib.external_storage import is_local_storage_uri, resolve_storage_uri
from datachain.lib.file import File
from datachain.lib.signal_schema import SignalSchema, make_row_flattener
from datachain.query.schema_sql import schema_columns

if TYPE_CHECKING:
    from datachain.catalog import Catalog
    from datachain.dataset import DatasetVersion
    from datachain.query.dataset import QueryStep, RowGenerator, StepResult
    from datachain.query.session import Session

logger = logging.getLogger("datachain")


@dataclass
class ExternalDatasetWrite:
    published_uri: str | None = None
    signal_schema: "SignalSchema | None" = None
    table: dict[str, Any] | None = None


@contextmanager
def external_dataset_write(
    catalog: "Catalog", dataset: DatasetRecord, version: str, job_id: str | None
) -> Iterator[ExternalDatasetWrite]:
    save = ExternalDatasetWrite()
    try:
        yield save
    except BaseException as exc:
        if save.published_uri is None:
            with suppress(Exception):
                catalog.release_reservation(dataset, version, job_id)
            raise
        with suppress(Exception):
            dataset.get_version(version).status = DatasetStatus.CREATED
            catalog.metastore.update_dataset_status(
                dataset,
                DatasetStatus.FAILED,
                version=version,
                error_message=str(exc),
                error_stack=traceback.format_exc(),
                expected_status=DatasetStatus.CREATED,
                expected_job_id=job_id,
            )
        if not isinstance(exc, Exception):
            raise
        err_cls = (
            type(exc)
            if isinstance(exc, ConcurrentDatasetModificationError)
            else DataChainError
        )
        raise err_cls(
            f"Failed to finalize {dataset.name}@{version} after writing "
            f"'{save.published_uri}' (file was kept): {exc}"
        ) from exc


def complete_external_dataset(
    catalog: "Catalog",
    dataset: DatasetRecord,
    version: str,
    *,
    description: str | None,
    attrs: list[str] | None,
    **kwargs: Any,
) -> None:
    completed = catalog.complete_dataset_version(dataset, version, **kwargs)
    updates = {
        k: v
        for k, v in (("description", description), ("attrs", attrs))
        if v is not None
    }
    if updates:
        try:
            catalog.update_dataset(completed, **updates)
        except Exception as exc:  # noqa: BLE001
            logger.warning("version saved, description/attrs not updated: %s", exc)


def apply_external_query_step(
    step: "QueryStep",
    temp_tables: list[str],
    session: "Session",
    settings: dict[str, Any],
) -> "tuple[StepResult, RowGenerator]":
    from datachain.lib.arrow import external_arrow_generator
    from datachain.query.dataset import RowGenerator, step_result

    def q(*columns):
        return sqlalchemy.select(*columns)

    step._record_access()
    current = step._resolve_complete_external()

    files, gen = external_arrow_generator(current, session, settings)
    adapter = gen.to_udf_wrapper(settings.get("batch_size"))
    warehouse, file_schema = step.catalog.warehouse, SignalSchema({"file": File})
    columns = [
        sqlalchemy.Column(c.name, c.type)  # type: ignore[union-attr]
        for c in schema_columns(file_schema)
    ]
    temp_name = warehouse.temp_table_name()
    temp_tables.append(temp_name)
    table = warehouse.create_dataset_rows_table(temp_name, columns=columns)
    enc = warehouse.row_codec(columns).encode
    flat = make_row_flattener(file_schema.graph)
    rows = (enc(flat(f)) for f in files)
    warehouse.insert_stored_rows(table, [c.name for c in columns], rows)
    res = step_result(
        q, table.columns, dependencies=[(step.dataset, step.dataset_version)]
    )
    keys = ("cache", "parallel", "min_task_size", "batch_size")
    opts = {k: settings[k] for k in keys if k in settings}
    return res, RowGenerator(adapter, session, **opts)


def encode_storage_file(uri: str, file: File) -> dict[str, Any]:
    local = is_local_storage_uri(uri)
    return {
        "uri": uri,
        "etag": file.etag or None,
        "size": file.size,
        "version": None if local else ClientS3.clean_s3_version(file.version) or None,
        **({"mtime": file.version} if local and file.version else {}),
    }


def decode_storage_file(entry: dict[str, Any], file: File) -> File:
    local = is_local_storage_uri(entry["uri"])
    etag = entry.get("etag") or ""
    version = (
        entry.get("mtime") if local else ClientS3.clean_s3_version(entry.get("version"))
    )
    if not (etag or (not local and version)):
        raise DataChainError(f"Unpinned external file entry: {entry['uri']!r}")
    return file.model_copy(
        update={"etag": etag, "version": version or "", "size": entry["size"]}
    )


def _canonical_lance_uri(uri: str, project_root: str | None) -> str:
    resolved = resolve_storage_uri(uri, project_root)
    if is_local_storage_uri(resolved):
        return path_to_fsspec_uri(
            os.path.realpath(LocalFileSystem._strip_protocol(resolved))
        )
    return resolved


def _table_head_key(table: dict[str, Any]) -> tuple[datetime, int]:
    ts = table["timestamp"]
    dt = datetime.fromisoformat(ts) if isinstance(ts, str) else ts
    return dt, int(table["version"])


def lance_commit_history(
    versions: Iterable["DatasetVersion"],
    uri: str,
    project_root: str | None,
    *,
    exclude_uuid: str | None = None,
) -> tuple[dict[str, Any] | None, dict[str, int]]:
    """Return ``(latest_head, {owner_uuid: status})`` for a Lance target."""
    resolved = _canonical_lance_uri(uri, project_root)
    head: dict[str, Any] | None = None
    head_key: tuple[datetime, int] | None = None
    owners: dict[str, int] = {}
    for version in versions:
        if version.status in (DatasetStatus.COMPLETE, DatasetStatus.REMOVED):
            st = version.storage
            if (
                isinstance(st, dict)
                and st.get("format") == "lance"
                and (table := st.get("table"))
            ):
                # A relative URI from another project may no longer resolve here.
                with suppress(ValueError):
                    if _canonical_lance_uri(table["uri"], project_root) == resolved:
                        key = _table_head_key(table)
                        if head_key is None or key >= head_key:
                            head = table
                            head_key = key
        if version.uuid and version.uuid != exclude_uuid:
            owners[version.uuid] = version.status
    return head, owners
