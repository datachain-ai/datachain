import hashlib
import logging
from collections.abc import Mapping, Sequence
from copy import copy
from functools import wraps
from typing import TYPE_CHECKING, Any, Literal, TypeVar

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
)
from datachain.query.dataset import UnionSchemaMismatchError

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Concatenate

    from typing_extensions import ParamSpec

    from datachain.lib.dc import DataChain
    from datachain.lib.schema.graph import KeyPresence, SchemaGraph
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


DeltaKeyHolders = Mapping[tuple[str, str], frozenset[str]]


def _resolve_key_path(
    graph: "SchemaGraph",
    ref: Any,
    *,
    allow_dunder: bool | None = None,
) -> tuple[str, ...]:
    """Resolve a delta key name or Column to its structural logical path tuple."""
    from datachain.lib.schema.resolver import extract_col_ref, lookup_node

    node = lookup_node(graph, ref, allow_dunder=allow_dunder)
    if node is not None:
        return node.path
    return tuple(extract_col_ref(ref)[0].split("."))


def _iter_key_states(
    specs: Sequence[tuple[Sequence[str], Sequence[str]]],
    state: DeltaKeyHolders,
) -> list[tuple[str, str, frozenset[str]]]:
    return [
        (on_i, res_i, state.get((on_i, res_i), frozenset((on_i,))))
        for on, result_on in specs
        for on_i, res_i in zip(on, result_on, strict=True)
    ]


def _output_touches_key(
    source_graph: "SchemaGraph",
    output_graph: "SchemaGraph",
    key: str,
) -> bool:
    from datachain.lib.schema.graph import paths_overlap
    from datachain.lib.schema.resolver import lookup_node
    from datachain.query.schema import DEFAULT_DELIMITER

    node = lookup_node(output_graph, key, allow_dunder=True)
    target = node.path if node is not None else _resolve_key_path(source_graph, key)
    db_key = DEFAULT_DELIMITER.join(target)
    return ((hit := output_graph.by_db.get(db_key)) is not None and hit.is_leaf) or any(
        paths_overlap(root.path, target) for root in output_graph.roots.values()
    )


def transition_delta_select(
    specs: Sequence[tuple[Sequence[str], Sequence[str]]],
    new_graph: "SchemaGraph",
    state: DeltaKeyHolders | None = None,
) -> dict[tuple[str, str], frozenset[str]]:
    """Update live delta key holders after ``select()`` / ``select_except()``."""
    if not specs:
        return {}
    from datachain.lib.schema.resolver import lookup_node

    holders_map: DeltaKeyHolders = state if state is not None else {}
    return {
        (on_i, res_i): frozenset(
            k for k in holders if lookup_node(new_graph, k) is not None
        )
        for on_i, res_i, holders in _iter_key_states(specs, holders_map)
    }


def _mutate_preserves_key(
    key_path: tuple[str, ...],
    target: tuple[str, ...],
    val_path: tuple[str, ...] | None,
    allowed_sources: set[tuple[str, ...]],
) -> bool:
    if val_path is None:
        return False
    if len(target) <= len(key_path):
        return val_path + key_path[len(target) :] in allowed_sources
    suffix = target[len(key_path) :]
    return any(val_path == src + suffix for src in allowed_sources)


def transition_delta_mutate(
    graph: "SchemaGraph",
    specs: Sequence[tuple[Sequence[str], Sequence[str]]],
    method: str,
    kwargs: Mapping[str, Any],
    state: DeltaKeyHolders,
) -> dict[tuple[str, str], frozenset[str]]:
    """Validate ``mutate()``/``select()``/``fill_map()`` against delta keys and
    return the updated live holder map."""
    if not specs:
        return dict(state)
    from datachain.lib.schema.graph import paths_overlap
    from datachain.lib.schema.resolver import lookup_node
    from datachain.query.schema import DEFAULT_DELIMITER, Column

    next_state: dict[tuple[str, str], frozenset[str]] = dict(state)
    writes = [
        (
            name,
            _resolve_key_path(graph, name, allow_dunder=True),
            _resolve_key_path(graph, value) if isinstance(value, Column) else None,
        )
        for name, value in kwargs.items()
    ]
    for on_i, res_i, holders in _iter_key_states(specs, state):
        res_est = res_i in holders
        rp = _resolve_key_path(graph, res_i)
        rp_db = DEFAULT_DELIMITER.join(rp)
        rp_missing = lookup_node(graph, res_i) is None
        holder_paths = {k: _resolve_key_path(graph, k) for k in holders}
        allowed_res = set(holder_paths.values())
        next_h = set(holders)
        for name, target, val_path in writes:
            if paths_overlap(rp, target) or (rp_missing and target == (rp_db,)):
                if not _mutate_preserves_key(rp, target, val_path, allowed_res):
                    raise delta_key_changed_error(name, method)
                if len(target) <= len(rp):
                    next_h.add(res_i)
            if on_i != res_i and on_i in holders:
                sp = holder_paths[on_i]
                sp_db = DEFAULT_DELIMITER.join(sp)
                sp_missing = lookup_node(graph, on_i) is None
                if (
                    paths_overlap(sp, target) or (sp_missing and target == (sp_db,))
                ) and (not _mutate_preserves_key(sp, target, val_path, {sp})):
                    if not res_est:
                        raise delta_key_changed_error(name, method)
                    next_h.discard(on_i)
        next_state[(on_i, res_i)] = frozenset(next_h)
    return next_state


def _match_delta_holder(
    source_graph: "SchemaGraph",
    output_graph: "SchemaGraph",
    candidates: Sequence[str],
    dst_key: str,
) -> tuple[
    tuple[list[tuple[str, str]], list[tuple["KeyPresence", "KeyPresence"]]] | None,
    Exception | None,
]:
    from datachain.lib.schema.errors import SignalResolvingError
    from datachain.lib.schema.resolver import pair_keys
    from datachain.lib.utils import DataChainParamsError

    shape_err: Exception | None = None
    for src_key in candidates:
        try:
            return pair_keys(source_graph, (src_key,), output_graph, (dst_key,)), None
        except SignalResolvingError:
            continue
        except DataChainParamsError as err:
            shape_err = err
    return None, shape_err


def _transition_flat_map_key(
    source_graph: "SchemaGraph",
    output_graph: "SchemaGraph",
    on_i: str,
    res_i: str,
    holders: frozenset[str],
    *,
    keep_empty: bool,
) -> tuple[
    list[tuple[str, str]], list[tuple["KeyPresence", "KeyPresence"]], frozenset[str]
]:
    res_est = res_i in holders
    if not res_est and _output_touches_key(source_graph, output_graph, on_i):
        raise delta_key_changed_error(on_i, "flat_map()")
    touches_res = _output_touches_key(source_graph, output_graph, res_i)
    next_h = set(holders)
    pairs: list[tuple[str, str]] = []
    presence: list[tuple[KeyPresence, KeyPresence]] = []
    if keep_empty:
        if touches_res:
            raise delta_key_changed_error(res_i, "flat_map()")
    elif touches_res:
        candidates = [h for h in (on_i, res_i) if h in holders]
        matched, shape_err = _match_delta_holder(
            source_graph, output_graph, candidates, res_i
        )
        if matched is None:
            if shape_err is not None:
                raise shape_err
            raise delta_key_changed_error(res_i, "flat_map()")
        pairs, presence = matched
        next_h.add(res_i)
    if on_i != res_i and _output_touches_key(source_graph, output_graph, on_i):
        next_h.discard(on_i)
    return pairs, presence, frozenset(next_h)


def _transition_gen_key(
    source_graph: "SchemaGraph",
    output_graph: "SchemaGraph",
    on_i: str,
    res_i: str,
    holders: frozenset[str],
) -> tuple[
    list[tuple[str, str]], list[tuple["KeyPresence", "KeyPresence"]], frozenset[str]
]:
    candidates = [h for h in (on_i, res_i) if h in holders]
    matched, shape_err = _match_delta_holder(
        source_graph, output_graph, candidates, res_i
    )
    if matched is not None:
        return matched[0], matched[1], frozenset((res_i,))
    if shape_err is not None:
        raise shape_err
    if _output_touches_key(source_graph, output_graph, res_i):
        raise delta_key_changed_error(res_i, "gen()")
    if on_i != res_i and on_i in holders:
        src_match, src_err = _match_delta_holder(
            source_graph, output_graph, (on_i,), on_i
        )
        if src_match is not None:
            return src_match[0], src_match[1], frozenset((on_i,))
        if src_err is not None:
            raise src_err
        if _output_touches_key(source_graph, output_graph, on_i):
            raise delta_key_changed_error(on_i, "gen()")
    return [], [], frozenset()


def transition_delta_udf(
    source_graph: "SchemaGraph",
    output_graph: "SchemaGraph",
    specs: Sequence[tuple[Sequence[str], Sequence[str]]],
    state: DeltaKeyHolders,
    *,
    kind: Literal["map", "gen", "flat_map"],
    index: str | None = None,
    keep_empty: bool = False,
) -> tuple[
    list[tuple[str, str]],
    list[tuple["KeyPresence", "KeyPresence"]],
    dict[tuple[str, str], frozenset[str]],
]:
    """Validate ``map()``/``gen()``/``flat_map()`` against delta keys, returning
    ``(runtime_key_pairs, runtime_presence, next_holders)``."""
    if not specs:
        return [], [], dict(state)
    from datachain.lib.schema.resolver import lookup_node
    from datachain.lib.signal_schema import SignalSchema

    next_state: dict[tuple[str, str], frozenset[str]] = dict(state)
    if kind == "map":
        for on_i, res_i, holders in _iter_key_states(specs, state):
            next_h = set(holders)
            if on_i != res_i and lookup_node(output_graph, res_i) is not None:
                next_h.add(res_i)
            if on_i != res_i and _output_touches_key(source_graph, output_graph, on_i):
                next_h.discard(on_i)
            next_state[(on_i, res_i)] = frozenset(next_h)
        return [], [], next_state

    idx_graph = None
    if kind == "flat_map" and index is not None:
        idx_graph = SignalSchema({index: int}).graph
        for on_i, res_i, holders in _iter_key_states(specs, state):
            if _output_touches_key(source_graph, idx_graph, res_i) or (
                res_i not in holders
                and _output_touches_key(source_graph, idx_graph, on_i)
            ):
                raise delta_key_changed_error(index, "flat_map()")

    pairs: list[tuple[str, str]] = []
    presence: list[tuple[KeyPresence, KeyPresence]] = []
    for on_i, res_i, holders in _iter_key_states(specs, state):
        if kind == "flat_map":
            p, pr, nxt = _transition_flat_map_key(
                source_graph, output_graph, on_i, res_i, holders, keep_empty=keep_empty
            )
            if (
                idx_graph is not None
                and on_i != res_i
                and _output_touches_key(source_graph, idx_graph, on_i)
            ):
                nxt = nxt - {on_i}
        else:
            p, pr, nxt = _transition_gen_key(
                source_graph, output_graph, on_i, res_i, holders
            )
        pairs.extend(p)
        presence.extend(pr)
        next_state[(on_i, res_i)] = nxt
    return list(dict.fromkeys(pairs)), list(dict.fromkeys(presence)), next_state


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

    chain = read_dataset_record(source, version, session)
    if current_only:
        column = chain.signals_schema.get_file_signal()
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
        source.delta_spec.result_on_keys
        for source in delta_sources
        if source.delta_spec is not None
    }
    if len(result_keys) != 1:
        raise NotImplementedError(
            "Delta sources in the same query must use the same result key"
        )

    return next(iter(result_keys))


def _validate_result_keys(dc: "DataChain", sources: Sequence["DatasetQuery"]) -> None:
    from datachain.lib.schema.errors import SignalResolvingError
    from datachain.lib.schema.resolver import pair_keys, reject_union_keys
    from datachain.lib.signal_schema import SignalSchema
    from datachain.lib.utils import DataChainParamsError

    for source in sources:
        spec = source.delta_spec
        assert spec is not None
        on, right_on = spec.on_keys, spec.result_on_keys
        source_schema = (
            SignalSchema.deserialize(source.feature_schema)
            if source.feature_schema
            else SignalSchema.from_column_types(source.column_types or {})
        )
        reject_union_keys(source_schema.graph, on, "delta", allow_missing=True)
        reject_union_keys(
            dc.signals_schema.graph, right_on, "delta", allow_missing=True
        )
        try:
            pairs, _ = pair_keys(
                source_schema.graph,
                on,
                dc.signals_schema.graph,
                right_on,
            )
        except SignalResolvingError as exc:
            raise DataChainParamsError(
                "Delta keys must be present in the source (delta_on) and result "
                "(delta_result_on). Keep the source key when processing records."
            ) from exc
        seen_right: set[str] = set()
        for _, rn in pairs:
            if rn in seen_right:
                raise DataChainParamsError(
                    f"Overlapping 'delta_result_on' keys map to the same column {rn!r}"
                )
            seen_right.add(rn)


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
    latest_version = source_ds.latest_version

    from datachain.diff import CompareStatus, _compare
    from datachain.lib.dc import C

    current_only = source_query.listing_fn is not None
    source = _read_source(source_ds, latest_version, current_only, source_query.session)
    changes = replay = None
    if version != latest_version:
        previous = _read_source(source_ds, version, current_only, source_query.session)
        status_col = "dc_delta_status"
        names = {name.casefold() for name in source.signals_schema.values}
        while status_col.casefold() in names:
            status_col = "_" + status_col
        md5 = ("file.md5", "file.md5") if spec.compare_md5 else None
        changes = _compare(
            source,
            previous,
            on=spec.on,
            compare=spec.compare,
            same=False,
            status_col=status_col,
            md5=md5,
        )._persist(preserve_hash=True)
        replay = changes.filter(C(status_col) != CompareStatus.DELETED).select_except(
            status_col
        )
    changed = [changes] if changes is not None and not _persisted_empty(changes) else []
    retry = _build_source_retry_chain(result_dataset, source, spec, changes)
    if retry is not None:
        retry = retry._persist(preserve_hash=True, hash_salt=retry_salt)
        if not _persisted_empty(retry):
            changed.append(retry)
            replay = retry if replay is None else replay.union(retry)

    return (
        replay if replay is not None else source.limit(0),
        changed,
        latest_version,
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


def saved_dataset_event(
    metastore,
    job_id: str | None,
    namespace_name: str,
    project_name: str,
    name: str,
    version: str,
) -> CheckpointEvent | None:
    """Return the recorded `DATASET_SAVE_COMPLETED` event for a version, if any."""
    if not job_id:
        return None
    full_name = create_dataset_full_name(namespace_name, project_name, name, version)
    try:
        events = list(metastore.get_checkpoint_events(job_id=job_id))
    except NotImplementedError:
        logger.debug(
            "Metastore does not support get_checkpoint_events(); "
            "skipping saved checkpoint metadata lookup for %s",
            full_name,
        )
        return None
    for event in reversed(events):
        if (
            event.event_type == CheckpointEventType.DATASET_SAVE_COMPLETED
            and event.dataset_name == full_name
        ):
            return event
    return None


def saved_delta_params_hash(
    metastore,
    job_id: str | None,
    namespace_name: str,
    project_name: str,
    name: str,
    version: str,
) -> str | None:
    """Return the recorded `delta_params_hash` for a saved dataset version, if any."""
    event = saved_dataset_event(
        metastore, job_id, namespace_name, project_name, name, version
    )
    if event is None:
        return None
    val = (event.details or {}).get("delta_params_hash")
    return val if isinstance(val, str) else None


def checkpoint_version_matches(
    metastore,
    job_id: str | None,
    namespace_name: str,
    project_name: str,
    name: str,
    version: str,
    chain_hash: str,
    params_hash: str | None,
) -> bool:
    """Return False if a candidate checkpoint version disagrees with the request."""
    event = saved_dataset_event(
        metastore, job_id, namespace_name, project_name, name, version
    )
    if (
        event is not None
        and event.checkpoint_hash is not None
        and event.checkpoint_hash != chain_hash
    ):
        return False
    if params_hash is not None:
        saved_params = (
            (event.details or {}).get("delta_params_hash")
            if event is not None
            else None
        )
        return saved_params == params_hash
    return True


def _all_sources_in_dependencies(
    delta_sources: Sequence["DatasetQuery"],
    dependencies: list[DatasetDependency | None],
) -> bool:
    for source in delta_sources:
        assert source.starting_step is not None
        ds = source.starting_step.dataset
        if not any(
            d
            and d.name == ds.name
            and d.project == ds.project.name
            and d.namespace == ds.project.namespace.name
            for d in dependencies
        ):
            return False
    return True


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
    if not _all_sources_in_dependencies(delta_sources, dependencies):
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
        replay_rows, _, latest_source_version = prepared[key]
        updated_versions[identity] = latest_source_version
        replacements[id(source)] = replay_rows._query

    merge_context = "merging the delta output with the existing dataset version"
    if not changed_rows:
        _safe_union(latest_dataset, dc, context=merge_context)
        return None, None, False

    retained_chain = latest_dataset
    for spec, rows in changed_rows:
        retained_chain = retained_chain.subtract(rows, on=result_key, right_on=spec.on)

    replayed_delta_chain = dc._evolve(
        query=dc._query.replace_sources(replacements)
    ).persist()
    if (
        _persisted_empty(replayed_delta_chain)
        and retained_chain.count() == latest_dataset.count()
    ):
        _safe_union(retained_chain, replayed_delta_chain, context=merge_context)
        return None, None, False
    normalized_dependencies = _normalize_dependencies(dependencies, updated_versions)

    retained_chain = retained_chain.subtract(replayed_delta_chain, on=result_key)
    result_chain = _safe_union(
        retained_chain,
        replayed_delta_chain,
        context=merge_context,
    )
    return result_chain, normalized_dependencies, True
