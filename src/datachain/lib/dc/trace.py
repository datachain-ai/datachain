import hashlib
from collections.abc import Iterator, Mapping, Sequence
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal, get_args, get_origin

from pydantic import BaseModel

from datachain.dataset import create_dataset_full_name
from datachain.error import DatasetNotFoundError, DatasetVersionNotFoundError
from datachain.lib.data_model import NULLABLE_SCALARS, unwrap_optional
from datachain.lib.file import ArrowRow, AudioFragment, File, VideoFragment, VideoFrame
from datachain.lib.listing import is_listing_dataset
from datachain.lib.mcap import McapSlice
from datachain.lib.model_store import ModelStore
from datachain.lib.signal_schema import SignalResolvingError, SignalSchema
from datachain.lib.udf import Generator
from datachain.query.schema import DEFAULT_DELIMITER

if TYPE_CHECKING:
    from datachain.lib.settings import Settings

    from .datachain import DataChain


def _archive_files(
    file: File, members: tuple[str, ...] = ()
) -> Iterator[tuple[File, str]]:
    if not file.location:
        yield file, "!".join(members)
        return
    locations = [file.location] if isinstance(file.location, dict) else file.location
    for location in locations:
        parent = File(**location["parent"]) if location.get("parent") else None
        member = (
            location.get("member")
            or location.get("name")
            or (file.path.removeprefix(f"{parent.path}/") if parent else file.path)
        )
        if parent:
            yield from _archive_files(parent, (member, *members))
        else:
            yield file, "!".join((member, *members))


def _files(value: Any, path: str, span: str = "") -> Iterator[tuple[str, File, str]]:
    if isinstance(value, File):
        for archive, member in _archive_files(value):
            member_span = f"member={member}" if member else ""
            yield path, archive, " ".join(filter(None, (span, member_span)))

    if isinstance(value, BaseModel):
        for name in SignalSchema._file_bearing_fields(type(value)):
            field_span = ""
            if (isinstance(value, VideoFragment) and name == "video") or (
                isinstance(value, AudioFragment) and name == "audio"
            ):
                field_span = f"{value.start:.3f}s..{value.end:.3f}s"
            elif isinstance(value, VideoFrame) and name == "video":
                field_span = f"frame={value.frame}"
            elif isinstance(value, ArrowRow) and name == "file":
                field_span = f"row={value.index}"
            elif (
                (
                    (base_name := ModelStore._base_name(type(value))) == "LeRobotFrames"
                    or base_name.startswith("LeRobotFramesPartial_")
                )
                and name == "file"
                and hasattr(value, "start")
                and hasattr(value, "end")
            ):
                field_span = f"rows={value.start}..{value.end}"
            elif isinstance(value, McapSlice) and name == "mcap":
                field_span = f"{value.start}..{value.end}ns"
                if value.topics:
                    field_span += f" topics={','.join(value.topics)}"
            yield from _files(getattr(value, name), f"{path}.{name}", field_span)
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _files(key, f"{path}.keys[{key!r}]")
            yield from _files(item, f"{path}[{key!r}]")
    elif isinstance(value, (Sequence, set)) and not isinstance(value, (bytes, str)):
        for i, item in enumerate(value):
            yield from _files(item, f"{path}[{i}]")


def _lineage(chain: "DataChain") -> list[str]:
    queries = [chain._query]
    pending = []
    while queries:
        query = queries.pop()
        queries.extend(sub for step in query.steps for sub in step.sub_queries)
        if start := query.starting_step:
            dataset = start.dataset
            project = dataset.project
            pending.append(
                (
                    project.namespace.name,
                    project.name,
                    dataset.name,
                    start.dataset_version,
                )
            )

    roots = set(pending) if not chain._query.steps else set()
    visited = set()
    ancestors = []
    while pending:
        key = pending.pop()
        if key in visited:
            continue
        visited.add(key)
        namespace, project_name, name, version = key
        if is_listing_dataset(
            name
        ) or chain.session.catalog.metastore.is_listing_project(
            project_name, namespace
        ):
            continue
        try:
            deps = chain.session.catalog.get_dataset_dependencies(
                name,
                version,
                namespace_name=namespace,
                project_name=project_name,
                indirect=False,
                include_incomplete=True,
            )
        except (DatasetVersionNotFoundError, DatasetNotFoundError):
            continue
        if key not in roots and not chain.session.is_temp_dataset(name):
            ancestors.append(create_dataset_full_name(*key))
        pending.extend(
            (dep.namespace, dep.project, dep.name, dep.version)
            for dep in deps
            if dep and dep.is_dataset and not dep.removed
        )
    return sorted(ancestors)


class _TraceGenerator(Generator):
    """Generator for ``trace()`` that skips file prefetch and keys on lineage."""

    _prefetch: int = 0
    _prefetch_bytes: int | None = None

    def __init__(self, fn: Any, lineage: tuple[str, ...]) -> None:
        super().__init__()
        self.process = fn  # type: ignore[method-assign]
        self._lineage = lineage

    def _configure_prefetch(self, settings: "Settings") -> None:
        pass

    def hash(self, include_body: bool = True) -> str:
        base = super().hash(include_body)
        return hashlib.sha256((base + repr(self._lineage)).encode("utf-8")).hexdigest()


def _resolve_trace_on(chain: "DataChain", on: str) -> str:
    on_col = (
        on.replace(DEFAULT_DELIMITER, ".")
        if on not in chain.signals_schema.values and DEFAULT_DELIMITER in on
        else on
    )
    if (resolved := chain.signals_schema.resolve_arm_path(on_col)) is not None:
        on_col = resolved
    try:
        on_type = chain.signals_schema.get_column_type(on_col)
    except SignalResolvingError as err:
        try:
            subtree_type = chain.signals_schema.get_column_type(
                on_col, with_subtree=True
            )
        except SignalResolvingError:
            raise ValueError(f"Column with name {on} not found in the schema") from err
        raise ValueError(
            f"trace() 'on' column {on!r} must be a scalar column, got {subtree_type}"
        ) from err
    if not _is_scalar_type(on_type):
        raise ValueError(
            f"trace() 'on' column {on!r} must be a scalar column, got {on_type}"
        )
    return on_col


def _is_scalar_type(annotation: Any) -> bool:
    inner, _ = unwrap_optional(annotation)
    if inner in NULLABLE_SCALARS:
        return True
    if get_origin(inner) is Literal:
        return all(type(a) in NULLABLE_SCALARS for a in get_args(inner))
    return isinstance(inner, type) and issubclass(inner, Enum)


def trace_rows(chain: "DataChain", on: str, uids: tuple[object, ...]) -> "DataChain":
    """Filter the chain and expand its file-bearing signals into metadata rows."""
    on_col = _resolve_trace_on(chain, on)
    matched = chain.filter(chain.column(on_col).in_(uids))
    signals = [
        name
        for name, annotation in chain.signals_schema.values.items()
        if SignalSchema._annotation_contains_type(annotation, File)
    ]
    lineage = tuple(_lineage(chain))

    def emit(
        uid: Any, *values: Any
    ) -> Iterator[tuple[str, str, str, str, str, int, str, list[str]]]:
        uid = str(uid)
        ancestors = list(lineage)
        found = False
        for signal, value in zip(signals, values, strict=True):
            for path, file, span in _files(value, signal):
                found = True
                base = (
                    file.source.removesuffix("/")
                    if not file.source.endswith("://")
                    else file.source
                )
                uri = f"{base}/{file.path}" if file.source else file.path
                yield (
                    uid,
                    path,
                    uri,
                    file.version,
                    file.etag,
                    file.size,
                    span,
                    ancestors,
                )
        if not found:
            yield uid, "", "", "", "", 0, "", ancestors

    return (
        matched.settings(prefetch=0)
        .gen(
            _TraceGenerator(emit, lineage),
            params=[on_col, *signals],
            output={
                "uid": str,
                "signal": str,
                "uri": str,
                "version": str,
                "etag": str,
                "size": int,
                "span": str,
                "lineage": list[str],
            },
        )
        .reset_settings(chain._settings)
    )
