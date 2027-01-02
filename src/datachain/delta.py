import hashlib
import logging
from collections.abc import Sequence
from copy import copy
from functools import wraps
from typing import TYPE_CHECKING, TypeVar

from datachain.checkpoint_event import CheckpointEvent, CheckpointEventType
from datachain.dataset import (
    DatasetDependency,
    DatasetRecord,
    create_dataset_full_name,
)
from datachain.error import (
    DatasetNotFoundError,
    DatasetVersionNotFoundError,
    SchemaDriftError,
    UnionSchemaMismatchError,
)
from datachain.lib.schema.graph import lookup_node

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Concatenate

    from typing_extensions import ParamSpec

    from datachain.lib.dc import DataChain
    from datachain.lib.schema.graph import SchemaGraph
    from datachain.lib.signal_schema import SignalSchema
    from datachain.query.dataset import DatasetQuery, DeltaSpec

    P = ParamSpec("P")


T = TypeVar("T", bound="DataChain")

logger = logging.getLogger("datachain")


def _dataset_identity(dataset: DatasetRecord) -> tuple[str, str, str]:
    return (
        dataset.project.namespace.name,
        dataset.project.name,
        dataset.name,
    )


def delta_disabled(
    method: "Callable[Concatenate[T, P], T]",
) -> "Callable[Concatenate[T, P], T]":
    """
    Decorator for disabling DataChain methods (e.g `.agg()` or `.union()`) to
    work with delta updates. It throws `NotImplementedError` if any
    participating chain is delta-enabled without `delta_unsafe=True`.
    """

    @wraps(method)
    def _inner(self: T, *args: "P.args", **kwargs: "P.kwargs") -> T:
        from datachain.lib.dc import DataChain

        if not isinstance(self, DataChain):
            raise TypeError(
                f"delta_disabled can only wrap DataChain methods, got {type(self)!r}"
            )

        operands = [
            value
            for value in (self, *args, *kwargs.values())
            if isinstance(value, DataChain)
        ]
        if not operands:
            raise RuntimeError(
                "delta_disabled expected at least one DataChain operand "
                f"for {method.__name__}"
            )

        if any(operand.delta and not operand.delta_unsafe for operand in operands):
            raise NotImplementedError(
                f"Cannot use {method.__name__} with delta datasets - may cause"
                " inconsistency. Set delta_unsafe=True on every participating"
                " delta source to allow this operation."
            )
        return method(self, *args, **kwargs)

    return _inner


def delta_key_changed_error(key: str, method: str) -> Exception:
    from datachain.lib.utils import DataChainParamsError

    return DataChainParamsError(
        f"{method} can't change delta key {key!r}: write the new value to another"
        " column, or set delta_unsafe=True"
    )


def _format_schema_drift_message(
    context: str,
    existing_schema: "SignalSchema",
    updated_schema: "SignalSchema",
) -> tuple[str, bool]:
    missing_cols, new_cols = existing_schema.compare_signals(updated_schema)

    if not new_cols and not missing_cols:
        return "", False

    parts: list[str] = []
    if new_cols:
        parts.append("new columns detected: " + ", ".join(sorted(new_cols)))
    if missing_cols:
        parts.append(
            "columns missing in updated data: " + ", ".join(sorted(missing_cols))
        )

    details = "; ".join(parts)
    message = f"Delta update failed: schema drift detected while {context}: {details}."

    return message, True


def _safe_union(
    left: "DataChain",
    right: "DataChain",
    context: str,
) -> "DataChain":
    from datachain.lib.dc.schema_widening import union_chains
    from datachain.lib.utils import DataChainColumnError

    try:
        return union_chains(left, right, forward_only=True)
    except (UnionSchemaMismatchError, DataChainColumnError) as exc:
        message, has_drift = _format_schema_drift_message(
            context,
            left.signals_schema,
            right.signals_schema,
        )
        if has_drift:
            raise SchemaDriftError(f"{message[:-1]}; {exc}.") from exc
        raise SchemaDriftError(
            f"Delta update failed: schema drift detected while {context}: {exc}."
        ) from exc


def _read_source(
    source: DatasetRecord, version: str, current_only: bool, session
) -> "DataChain":
    from datachain.lib.dc import C
    from datachain.lib.dc.datasets import read_dataset_record
    from datachain.lib.file import get_file_signal

    chain = read_dataset_record(source, version, session)
    if current_only:
        column = get_file_signal(chain.signals_schema)
        assert column is not None
        chain = chain.filter(C(f"{column}.is_latest"))
    return chain


def _persisted_empty(chain: "DataChain") -> bool:
    """Whether a chain returned by `persist()` has no rows, using the row count
    its save stored instead of a count query."""
    step = chain._query.starting_step
    assert step is not None
    num_objects = step.dataset.get_version(step.dataset_version).num_objects
    return chain.empty if num_objects is None else num_objects == 0


def _build_source_retry_chain(
    result_dataset: "DataChain",
    source: "DataChain",
    spec: "DeltaSpec",
    changes: "DataChain | None",
) -> "DataChain | None":
    """Retry failed or missing records that the source diff does not replay."""
    from datachain.lib.dc import C

    on, right_on = spec.on, spec.right_on
    if isinstance(spec.delta_retry, str):
        errors = result_dataset.filter(C(spec.delta_retry) != "")
        # A semi-join via subtract preserves NULL-key matching.
        without_errors = source.subtract(errors, on=on, right_on=right_on)
        retry = source.subtract(without_errors, on=on)
    elif spec.delta_retry is True:
        retry = source.subtract(result_dataset, on=on, right_on=right_on)
    else:
        return None
    if changes is not None:
        retry = retry.subtract(changes, on=on)
    return retry


def _get_source_info(
    source_ds: DatasetRecord,
    result_dependencies: list[DatasetDependency | None],
    catalog,
) -> tuple[DatasetRecord, str] | None:
    """Get source dataset information using already-fetched result dependencies.

    Returns:
        Tuple of (refreshed source dataset, source version the result used).
        Returns None if source dataset was removed.
    """
    source_ds_dep = next(
        (
            result_dependency
            for result_dependency in result_dependencies
            if result_dependency
            and result_dependency.name == source_ds.name
            and result_dependency.project == source_ds.project.name
            and result_dependency.namespace == source_ds.project.namespace.name
        ),
        None,
    )
    if not source_ds_dep:
        # Starting dataset was removed, back off to normal dataset creation
        return None

    # Refresh starting dataset to have new versions if they are created
    source_ds = catalog.get_dataset(
        source_ds.name,
        namespace_name=source_ds.project.namespace.name,
        project_name=source_ds.project.name,
        versions=None,
        include_incomplete=False,
    )

    return source_ds, source_ds_dep.version


def _normalize_dependencies(
    dependencies: list[DatasetDependency | None],
    updated_versions: dict[tuple[str, str, str], str],
) -> list[DatasetDependency]:
    normalized = [d for d in copy(dependencies) if d is not None]
    for dep in normalized:
        key = (dep.namespace, dep.project, dep.name)
        if key in updated_versions:
            dep.version = updated_versions[key]
    return normalized


def _get_shared_result_key(
    delta_sources: Sequence["DatasetQuery"],
) -> tuple[str, ...]:
    result_keys = {
        (fields,)
        if isinstance(fields := source.delta_spec.right_on or source.delta_spec.on, str)
        else tuple(fields)
        for source in delta_sources
        if source.delta_spec is not None
    }
    if len(result_keys) != 1:
        raise NotImplementedError(
            "Delta sources in the same query must use the same result key"
        )

    return next(iter(result_keys))


def _validate_result_keys(dc: "DataChain", sources: Sequence["DatasetQuery"]) -> None:
    from datachain.lib.schema.graph import SignalResolvingError, pair_keys
    from datachain.lib.signal_schema import SignalSchema
    from datachain.lib.utils import DataChainParamsError
    from datachain.query.schema_sql import schema_from_column_types

    for source in sources:
        spec = source.delta_spec
        assert spec is not None
        on, right_on = spec.on, spec.right_on or spec.on
        source_schema = (
            SignalSchema.deserialize(source.feature_schema)
            if source.feature_schema
            else schema_from_column_types(source.column_types or {})
        )
        try:
            pair_keys(
                source_schema.graph,
                [on] if isinstance(on, str) else on,
                dc.signals_schema.graph,
                [right_on] if isinstance(right_on, str) else right_on,
            )
        except SignalResolvingError as exc:
            raise DataChainParamsError(
                f"Delta keys must be present in the source (delta_on={on!r}) and "
                f"result (delta_result_on={right_on!r}). Pass delta_on=... with a "
                "unique key column and keep it in the result."
            ) from exc


def _has_optional_key(graph: "SchemaGraph", keys: str | Sequence[str]) -> bool:
    return any(
        (n := lookup_node(graph, k)) is not None
        and (bool(n.guards) or any(s.kind == "optional_tag" for s in n.iter_subtree()))
        for k in ((keys,) if isinstance(keys, str) else keys)
    )


def _build_source_replay_input(
    source_query: "DatasetQuery",
    spec: "DeltaSpec",
    result_dataset: "DataChain",
    result_dependencies: list[DatasetDependency | None],
    retry_salt: str = "",
) -> tuple["DataChain", list["DataChain"], str] | None:
    """Return replay rows, persisted changes and the latest source version.

    Return None if the source was removed from the result's dependencies.
    """
    assert source_query.starting_step is not None
    source_info = _get_source_info(
        source_query.starting_step.dataset, result_dependencies, source_query.catalog
    )
    if source_info is None:
        return None
    source_ds, version = source_info
    target_version = (
        source_query.starting_step.dataset_version
        if source_query._explicit_version
        else source_ds.latest_version
    )

    from datachain.diff import CompareStatus, _compare
    from datachain.lib.dc import C

    current_only = source_query.listing_fn is not None
    source = _read_source(source_ds, target_version, current_only, source_query.session)
    changes = replay = None
    changed: list[DataChain] = []
    if version != target_version:
        previous = _read_source(source_ds, version, current_only, source_query.session)
        md5 = ("file.md5", "file.md5") if spec.compare_md5 else None
        if _has_optional_key(source.signals_schema.graph, spec.on) or (
            _has_optional_key(previous.signals_schema.graph, spec.on)
        ):
            replay = _compare(
                source,
                previous,
                on=spec.on,
                compare=spec.compare,
                deleted=False,
                same=False,
                md5=md5,
            )._persist(preserve_hash=True)
            if not _persisted_empty(replay):
                changed.append(replay)
            deleted = previous.subtract(source, on=spec.on)._persist(preserve_hash=True)
            if not _persisted_empty(deleted):
                changed.append(deleted)
            changes = replay
        else:
            status_col = "dc_delta_status"
            names = {name.casefold() for name in source.signals_schema.values}
            while status_col.casefold() in names:
                status_col = "_" + status_col
            changes = _compare(
                source,
                previous,
                on=spec.on,
                compare=spec.compare,
                same=False,
                status_col=status_col,
                md5=md5,
            )._persist(preserve_hash=True)
            if not _persisted_empty(changes):
                changed.append(changes)
            replay = changes.filter(
                C(status_col) != CompareStatus.DELETED
            ).select_except(status_col)
    retry = _build_source_retry_chain(result_dataset, source, spec, changes)
    if retry is not None:
        retry = retry._persist(preserve_hash=True, hash_salt=retry_salt)
        if not _persisted_empty(retry):
            changed.append(retry)
            replay = retry if replay is None else replay.union(retry)

    return (
        replay if replay is not None else source.limit(0),
        changed,
        target_version,
    )


def delta_params_hash(delta_sources: Sequence["DatasetQuery"]) -> str | None:
    """Return a combined reader-options hash across delta sources, if any."""
    hashes = [
        source.delta_spec.params_hash or ""
        for source in delta_sources
        if source.delta_spec is not None
    ]
    if not any(hashes):
        return None
    if len(hashes) == 1:
        return hashes[0]
    return hashlib.sha256("|".join(hashes).encode("utf-8")).hexdigest()


def find_save_event(
    metastore,
    job_id: str | None,
    namespace_name: str,
    project_name: str,
    name: str,
    *,
    version: str | None = None,
    chain_hash: str | None = None,
    include_skipped: bool = False,
    events_cache: dict[str, list[CheckpointEvent] | None] | None = None,
) -> tuple[CheckpointEvent | None, bool]:
    """Return ``(event, events_supported)`` for the latest matching save event."""
    if not job_id:
        return None, True
    if events_cache is not None and job_id in events_cache:
        events = events_cache[job_id]
    elif (get_events := getattr(metastore, "get_checkpoint_events", None)) is None:
        events = None
    else:
        try:
            events = list(get_events(job_id=job_id))
        except NotImplementedError:
            events = None
        if events_cache is not None:
            events_cache[job_id] = events
    if events is None:
        return None, False
    allowed = (
        CheckpointEventType.DATASET_SAVE_COMPLETED,
        *((CheckpointEventType.DATASET_SAVE_SKIPPED,) if include_skipped else ()),
    )
    prefix = create_dataset_full_name(namespace_name, project_name, name, version or "")
    for event in reversed(events):
        if (
            event.event_type in allowed
            and event.dataset_name
            and (
                event.dataset_name == prefix
                if version is not None
                else event.dataset_name.startswith(prefix)
            )
            and (chain_hash is None or event.checkpoint_hash == chain_hash)
        ):
            return event, True
    return None, True


def saved_delta_params_hash(
    metastore,
    job_id: str | None,
    namespace_name: str,
    project_name: str,
    name: str,
    version: str,
) -> str | None:
    """Return the recorded `delta_params_hash` for a saved dataset version, if any."""
    event, _ = find_save_event(
        metastore, job_id, namespace_name, project_name, name, version=version
    )
    val = (event.details or {}).get("delta_params_hash") if event else None
    return val if isinstance(val, str) else None


def _sources_match_dependencies(
    delta_sources: Sequence["DatasetQuery"],
    dependencies: Sequence[DatasetDependency | None],
) -> bool:
    """Whether every delta source maps unambiguously to one dependency version
    and one requested pin."""
    dep_versions: dict[tuple[str, str, str], set[str]] = {}
    for dep in dependencies:
        if dep is not None:
            dep_versions.setdefault((dep.namespace, dep.project, dep.name), set()).add(
                dep.version
            )
    seen_pins: dict[tuple[str, str, str], set[str | None]] = {}
    for source in delta_sources:
        assert source.starting_step is not None
        ident = _dataset_identity(source.starting_step.dataset)
        if len(dep_versions.get(ident, ())) != 1:
            return False
        pin = source.starting_step.dataset_version if source._explicit_version else None
        if len(seen_pins.setdefault(ident, set()) | {pin}) > 1:
            return False
        seen_pins[ident].add(pin)
    return True


def _widened_empty_result(
    existing: "DataChain",
    candidate: "DataChain",
    dependencies: list[DatasetDependency | None],
    updated_versions: dict[tuple[str, str, str], str],
    context: str,
) -> tuple["DataChain | None", list[DatasetDependency] | None, bool]:
    widened = _safe_union(existing, candidate, context=context)
    if (
        widened.signals_schema.clone_without_sys_signals().serialize()
        != existing.signals_schema.clone_without_sys_signals().serialize()
    ):
        return widened, _normalize_dependencies(dependencies, updated_versions), True
    return None, None, False


def delta_retry_update(  # noqa: PLR0911
    dc: "DataChain",
    namespace_name: str,
    project_name: str,
    name: str,
    *,
    retry_salt: str = "",
) -> tuple["DataChain | None", list[DatasetDependency] | None, bool]:
    """
    Creates new chain that consists of the last version of current delta dataset
    plus diff from the source with all needed modifications.
    This way we don't need to re-calculate the whole chain from the source again
    (apply all the DataChain methods like filters, mappers, generators etc.)
    but just the diff part which is very important for performance.

    Returns a tuple containing:
        (filtered chain for delta/retry processing, dependencies, found records flag)
    """
    from datachain.lib.dc.datasets import read_dataset_record

    catalog = dc.session.catalog
    dc._query.resolve_all_listings()
    delta_sources = dc._query.delta_sources()
    if not delta_sources:
        return None, None, True

    # Check if dataset exists
    try:
        dataset = catalog.get_dataset(
            name,
            namespace_name=namespace_name,
            project_name=project_name,
            versions=None,
            include_incomplete=False,
        )
        latest_version = dataset.latest_version
    except (DatasetNotFoundError, DatasetVersionNotFoundError):
        # First creation of result dataset (dataset missing, or only tombstones left)
        _validate_result_keys(dc, delta_sources)
        return None, None, True

    dependencies: list[DatasetDependency | None] = [
        d
        for d in catalog.metastore.get_direct_dataset_dependencies(
            dataset, latest_version
        )
        if d is None or not d.removed
    ]
    latest_dataset = read_dataset_record(dataset, latest_version, dc.session)
    if not _sources_match_dependencies(delta_sources, dependencies):
        _validate_result_keys(dc, delta_sources)
        return None, None, True
    if (current_params_hash := delta_params_hash(delta_sources)) is not None:
        latest_ver = dataset.get_version(latest_version)
        if (
            saved_delta_params_hash(
                catalog.metastore,
                latest_ver.job_id,
                namespace_name,
                project_name,
                name,
                latest_version,
            )
            != current_params_hash
        ):
            _validate_result_keys(dc, delta_sources)
            return None, None, True
    _validate_result_keys(latest_dataset, delta_sources)
    _validate_result_keys(dc, delta_sources)
    updated_versions: dict[tuple[str, str, str], str] = {}
    result_key = _get_shared_result_key(delta_sources)

    replacements: dict[int, DatasetQuery] = {}
    prepared: dict[
        tuple[tuple[str, str, str], str, bool],
        tuple[DataChain, list[DataChain], str],
    ] = {}
    changed_rows: list[tuple[DeltaSpec, DataChain]] = []
    for source in delta_sources:
        spec = source.delta_spec
        assert spec is not None
        assert source.starting_step is not None
        identity = _dataset_identity(source.starting_step.dataset)
        key = (
            identity,
            spec.hash(),
            source.listing_fn is not None,
        )
        if key not in prepared:
            replay_input = _build_source_replay_input(
                source, spec, latest_dataset, dependencies, retry_salt
            )
            if replay_input is None:
                return None, None, True
            prepared[key] = replay_input
            changed_rows.extend((spec, rows) for rows in replay_input[1])
        replay_rows, _, target_source_version = prepared[key]
        updated_versions[identity] = target_source_version
        replacements[id(source)] = replay_rows._query

    merge_context = "merging the delta output with the existing dataset version"
    replayed = dc._evolve(query=dc._query.replace_sources(replacements))
    if not changed_rows:
        return _widened_empty_result(
            latest_dataset,
            replayed.limit(0),
            dependencies,
            updated_versions,
            merge_context,
        )

    retained_chain = latest_dataset
    for spec, rows in changed_rows:
        retained_chain = retained_chain.subtract(rows, on=result_key, right_on=spec.on)

    replayed_delta_chain = replayed.persist()
    if (
        _persisted_empty(replayed_delta_chain)
        and retained_chain.count() == latest_dataset.count()
    ):
        return _widened_empty_result(
            retained_chain,
            replayed_delta_chain,
            dependencies,
            updated_versions,
            merge_context,
        )
    normalized_dependencies = _normalize_dependencies(dependencies, updated_versions)

    retained_chain = retained_chain.subtract(replayed_delta_chain, on=result_key)
    result_chain = _safe_union(
        retained_chain,
        replayed_delta_chain,
        context=merge_context,
    )
    return result_chain, normalized_dependencies, True
