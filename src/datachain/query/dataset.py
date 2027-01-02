import contextlib
import hashlib
import logging
import os
import secrets
import string
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from copy import copy
from functools import wraps
from types import GeneratorType
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, TypeVar, cast
from uuid import uuid4

import attrs
import sqlalchemy
import sqlalchemy as sa
from attrs import frozen
from fsspec import Callback
from fsspec.callbacks import DEFAULT_CALLBACK, TqdmCallback
from sqlalchemy import Column
from sqlalchemy.sql import func as f
from sqlalchemy.sql.elements import ColumnClause, ColumnElement, Label, TextClause
from sqlalchemy.sql.expression import label
from sqlalchemy.sql.functions import count as sa_count
from sqlalchemy.sql.selectable import (
    GenerativeSelect,
    Select,
    TableClause,
)

# Resolve parent packages before their children to keep import-lock ordering consistent.
from datachain import json
from datachain.catalog import catalog as _catalog
from datachain.checkpoint import Checkpoint, CheckpointStatus
from datachain.checkpoint_event import (
    CheckpointEventType,
    CheckpointStepType,
)
from datachain.data_storage.schema import (
    PARTITION_COLUMN_ID,
    coerce_table_types,
    committed_part_keys,
    partition_col_names,
    partition_columns,
    parts_table_name,
)
from datachain.dataset import DatasetDependency, DatasetStatus
from datachain.error import (
    DataChainError,
    DataChainParamsError,
    DatasetInvalidVersionError,
    DatasetNotFoundError,
    DatasetVersionNotFoundError,
    QueryScriptAbortError,
    QueryScriptCancelError,
    TableMissingError,
    UnionSchemaMismatchError,
)
from datachain.func import base
from datachain.hash_utils import hash_column_elements
from datachain.job import Job
from datachain.lib.data_model import (
    NULLABLE_SCALARS,
    is_sequence_annotation,
    unwrap_optional,
)
from datachain.lib.file import File
from datachain.lib.listing import (
    VERSIONS_COMPLETE,
    is_listing_dataset,
)
from datachain.lib.listing_filter import resolve_query_listings
from datachain.lib.schema.graph import Presence, ascii_lower
from datachain.lib.schema.transform import merge_root_mapping
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.udf import _get_cache, _Progress
from datachain.lib.utils import unique_name
from datachain.progress import (
    CombinedDownloadCallback,
    TqdmCombinedDownloadCallback,
    tqdm,
)
from datachain.project import Project
from datachain.query.merge_validate import MergeValidation
from datachain.query.pushdown import _SYS, _names_sys, narrow_step
from datachain.query.schema import (
    DEFAULT_DELIMITER,
    C,
    ColumnExpr,
    bind_to_subquery,
    iter_expr_nodes,
    map_sa_expr,
)
from datachain.query.schema_sql import added_field_expr, presence_predicate
from datachain.query.session import Session
from datachain.sql.functions.random import rand
from datachain.sql.types import JSON, Array, SQLType, String
from datachain.utils import (
    determine_processes,
    determine_workers,
    ensure_sequence,
    env2bool,
    filtered_cloudpickle_dumps,
    safe_closing,
)

if TYPE_CHECKING:
    from typing import Concatenate, Self

    import pyarrow as pa
    from sqlalchemy.sql.schema import Table
    from sqlalchemy.sql.selectable import SelectBase
    from typing_extensions import ParamSpec

    from datachain.catalog import Catalog
    from datachain.data_storage import AbstractWarehouse
    from datachain.data_storage.warehouse import UnnestColumnSpec
    from datachain.dataset import DatasetRecord, DatasetVersion
    from datachain.lib.listing_filter import RowFilter
    from datachain.lib.udf import UDFAdapter, UDFPart, UDFResult
    from datachain.query.pair_by import SQLPairBy

    P = ParamSpec("P")


Function = base.Function
PartitionByType = str | Function | ColumnExpr | Sequence[str | Function | ColumnExpr]
JoinPredicateType = str | ColumnExpr
DatasetDependencyType = tuple["DatasetRecord", str]


def _apply_child_query(dq: "DatasetQuery", temp_tables: list[str]) -> sa.Select:
    return dq.apply_steps(
        temp_tables=temp_tables, _use_env_chunk=False, resolved=True
    ).select()


logger = logging.getLogger("datachain")


T = TypeVar("T", bound="DatasetQuery")


def detach(
    method: "Callable[Concatenate[T, P], T]",
) -> "Callable[Concatenate[T, P], T]":
    """
    Decorator that needs to be put on a method that modifies existing DatasetQuery
    which was 100% representing one particular dataset and had name and version of
    that dataset set, and which returns new instance of it.
    This kind of DatasetQuery, which represent one whole dataset, we return from
    .save() method.
    Example of modifying method is .filter() as that one filters out part
    of a dataset which means DatasetQuery no longer 100% represents it (in this case
    it can represents only a part of it)
    """

    @wraps(method)
    def _inner(self: T, *args: "P.args", **kwargs: "P.kwargs") -> T:
        cloned = method(self, *args, **kwargs)
        cloned.name = None
        cloned.version = None
        return cloned

    return _inner


class QueryGeneratorFunc(Protocol):
    def __call__(self, *columns: ColumnElement) -> Select: ...


@frozen
class QueryGenerator:
    func: QueryGeneratorFunc
    columns: tuple[ColumnElement, ...]

    def only(self, column_names: Sequence[str]) -> Select:
        return self.func(*(c for c in self.columns if c.name in column_names))

    def exclude(self, column_names: Sequence[str]) -> Select:
        return self.func(*(c for c in self.columns if c.name not in column_names))

    def select(self, column_names=None) -> Select:
        if column_names is None:
            return self.func(*self.columns)
        return self.func(*(c for c in self.columns if c.name in column_names))


@frozen
class StepResult:
    query_generator: QueryGenerator
    dependencies: tuple[DatasetDependencyType, ...]


def step_result(
    func: QueryGeneratorFunc,
    columns: Iterable[ColumnElement],
    dependencies: Iterable[DatasetDependencyType] = (),
) -> "StepResult":
    return StepResult(
        query_generator=QueryGenerator(func=func, columns=tuple(columns)),
        dependencies=tuple(dependencies),
    )


def _bind_shared_names(cols: Iterable[Any], query: Select) -> tuple[Any, ...]:
    """Bind bare names that several of the query's sources have, like both
    sides of a join, to the columns the query selects under those names, and
    attach column types from the query to untyped bare ``C(...)`` references."""
    seen: set[str] = set()
    shared: set[str] = set()
    for source in query.columns_clause_froms:
        shared |= seen & set(source.c.keys())
        seen |= set(source.c.keys())
    selected = {
        name: c.element if isinstance(c, Label) else c
        for name, c in query.selected_columns.items()
    }
    names = {name: c for name, c in selected.items() if name in shared}
    types = {
        name: c.type
        for name, c in selected.items()
        if name not in names and not isinstance(c.type, sa.types.NullType)
    }
    if not names and not types:
        return tuple(cols)

    def bind(element):
        if isinstance(element, C) and element.table is None:
            if (bound := names.get(element.name)) is not None:
                return bound
            if (
                isinstance(element.type, sa.types.NullType)
                and (col_type := types.get(element.name)) is not None
            ):
                return sqlalchemy.type_coerce(element, col_type)
        return None

    return tuple(
        names.get(C(c).name, c) if isinstance(c, str) else map_sa_expr(c, bind)
        for c in cols
    )


class QueryState:
    """Tracks which terminal SQL clauses have been applied to the in-flight
    query during ``DatasetQuery.apply_steps``.

    A subsequent clause inspects these flags to decide whether the prior
    output must be wrapped in a subquery (a *state boundary*) before the
    new clause is applied — otherwise constructs like ``WHERE`` after
    ``GROUP BY`` or ``ORDER BY`` after ``LIMIT`` would affect the
    underlying rows instead of the materialized state output.
    """

    def __init__(self, warehouse: "AbstractWarehouse") -> None:
        self.warehouse = warehouse
        self.reset()

    def reset(self) -> None:
        self.grouped = False
        self.limited = False
        self.offset_applied = False
        self.distinct = False

    @property
    def has_finalizing_clause(self) -> bool:
        """True if a prior clause finalized the current row set."""
        return self.grouped or self.limited or self.offset_applied or self.distinct

    def emit_boundary(self, query_generator: "QueryGenerator") -> "QueryGenerator":
        """Materialize the in-flight query as a subquery and reset flags.

        After this call, the returned generator represents a fresh state:
        any prior ``LIMIT``/``OFFSET``/``GROUP BY``/``DISTINCT`` is folded
        into the inner subquery, so the caller can apply its clause to the
        outer level without affecting underlying rows.
        """
        query: GenerativeSelect = query_generator.select()
        # Some warehouses need dialect-specific LIMIT/OFFSET normalization
        # before the query is wrapped.
        query = self.warehouse.normalize_limit_offset(query)
        sub = query.subquery()
        new_query = sqlalchemy.select(*sub.c).select_from(sub)

        def q(*columns):
            return new_query.with_only_columns(*columns)

        self.reset()
        return QueryGenerator(func=q, columns=tuple(new_query.selected_columns))


@frozen
class Step(ABC):
    """A query processing step (filtering, mutation, etc.)"""

    resets_query_state_after_apply: ClassVar[bool] = True
    bounds_columns: ClassVar[bool] = False

    def used_columns(self) -> set[str] | None:
        """Names of the input columns this step reads, or None if unknown."""
        return None

    def try_native_apply(
        self,
        result: "StepResult",
        later_steps: Sequence["Step"],
        *,
        query: "DatasetQuery",
        temp_tables: list[str],
        sys_observable: bool = False,
    ) -> "StepResult | None":
        """Optional polymorphic fast-path for warehouse-native step execution."""
        return None

    @staticmethod
    def _to_sql_type(t: Any) -> SQLType | None:
        if isinstance(t, SQLType):
            return t
        if isinstance(t, type) and issubclass(t, SQLType):
            return t()
        return None

    def _infer_sql_types(self, cols: dict[str, SQLType]) -> dict[str, SQLType]:
        """Infer physical ``SQLType``s produced by this step without executing."""
        return cols

    @abstractmethod
    def apply(
        self,
        query_generator: QueryGenerator,
        temp_tables: list[str],
        state: "QueryState",
        **kwargs,
    ) -> "StepResult":
        """Apply the processing step.

        ``state`` carries the in-flight query-state flags. SQL clauses
        that finalize output (``filter`` after ``GROUP BY``/``LIMIT``, etc.)
        inspect and update it via ``state.emit_boundary`` to materialize
        a subquery boundary when needed. Steps that don't care may
        ignore it.
        """

    @abstractmethod
    def hash_inputs(self) -> str:
        """Calculates hash of step inputs"""

    def hash(self) -> str:
        """
        Calculates hash for step which includes step name and hash of it's inputs
        """
        return hashlib.sha256(
            f"{self.__class__.__name__}|{self.hash_inputs()}".encode()
        ).hexdigest()

    def collect_delta_sources(
        self,
    ) -> list["DatasetQuery"]:
        return []

    @property
    def sub_queries(self) -> list["DatasetQuery"]:
        """Immediate sub-queries contained in this step."""
        return []

    @property
    def reads_sub_query_sys(self) -> bool:
        """Whether the step reads sys.id or sys.rand of its sub-queries' rows."""
        return False

    def replace_sources(
        self,
        replacements: dict[int, "DatasetQuery"],
    ) -> "Step":
        return self

    def with_chunk(self, index: int, total: int) -> "Step | None":
        """Return a chunked copy of this step if it partitions rows after itself."""
        return None


def _freeze_keys(value: str | Sequence[str] | None) -> str | tuple[str, ...] | None:
    return value if value is None or isinstance(value, str) else tuple(value)


@frozen
class DeltaSpec:
    on: str | tuple[str, ...] = attrs.field(converter=_freeze_keys)
    right_on: str | tuple[str, ...] | None = attrs.field(
        default=None, converter=_freeze_keys
    )
    compare: str | tuple[str, ...] | None = attrs.field(
        default=None, converter=_freeze_keys
    )
    delta_retry: bool | str | None = None
    delta_unsafe: bool = False
    compare_md5: bool = False
    params_hash: str | None = None

    @property
    def on_keys(self) -> tuple[str, ...]:
        return (self.on,) if isinstance(self.on, str) else self.on

    @property
    def result_on_keys(self) -> tuple[str, ...]:
        raw = self.right_on if self.right_on is not None else self.on
        return (raw,) if isinstance(raw, str) else raw

    def __attrs_post_init__(self) -> None:
        if not self.on_keys:
            raise DataChainParamsError("'delta_on' must be non-empty")
        if self.right_on is not None:
            right_keys = self.result_on_keys
            if len(right_keys) != len(self.on_keys):
                raise DataChainParamsError(
                    "'delta_on' and 'delta_result_on' must have the same length"
                )
            if len(set(right_keys)) != len(right_keys):
                dup = next(k for k in right_keys if right_keys.count(k) > 1)
                raise DataChainParamsError(
                    f"Duplicate key {dup!r} in 'delta_result_on'"
                )

    def hash(self) -> str:
        normalized = (
            self.on,
            self.right_on,
            self.compare,
            self.delta_retry,
            self.delta_unsafe,
        )
        signature: tuple[Any, ...] = (
            (normalized, "md5") if self.compare_md5 else normalized
        )
        if self.params_hash is not None:
            signature = (signature, self.params_hash)
        return hashlib.sha256(repr(signature).encode("utf-8")).hexdigest()


def _added_file_columns(table: "Table", signals: SignalSchema) -> list:
    """Defaults for new DataModel added fields, preserving optional/union presence."""
    return [
        added_field_expr(
            node.added_file_owner, node.raw_name, node.presence, table.c
        ).label(node.db_name)
        for node in signals.graph.missing_file_fields(table.c.keys())
        if node.added_file_owner is not None
    ]


@frozen
class QueryStep:
    """A query that returns all rows from specific dataset version"""

    catalog: "Catalog"
    dataset: "DatasetRecord"
    dataset_version: str
    _schema_cache: list[SignalSchema] = attrs.field(
        init=False, factory=list, repr=False, eq=False, hash=False
    )

    @property
    def version_obj(self) -> "DatasetVersion":
        return self.dataset.get_version(self.dataset_version)

    @property
    def is_external(self) -> bool:
        return self.version_obj.is_external

    def _record_access(self) -> None:
        self.catalog.metastore.record_dataset_version_access(
            self.dataset,
            self.dataset_version,
        )

    def signal_schema(self) -> SignalSchema:
        if not self._schema_cache:
            if schema := self.version_obj.feature_schema:
                res = SignalSchema.deserialize(schema)
            elif is_listing_dataset(self.dataset.name):
                res = SignalSchema({"file": File})
            else:
                res = SignalSchema({})
            self._schema_cache.append(res)
        return self._schema_cache[0]

    def _added_file_columns(self, table: "Table") -> list:
        """Defaults of the ``File`` columns the stored table lacks, for the
        signals of this version's schema: NULL under a NULL ``Optional[File]``."""
        return _added_file_columns(table, self.signal_schema())

    def _step_result(
        self, table: "Table", alias_name: str | None = None
    ) -> "StepResult":
        if not (added := self._added_file_columns(table)):
            source: sa.FromClause = table.alias(alias_name) if alias_name else table

            def q(*columns):
                return sqlalchemy.select(*columns)
        else:
            source = (
                sa.select(*table.c, *added)
                .select_from(table)
                .subquery(alias_name or table.name)
            )
            base_query = sqlalchemy.select(*source.c).select_from(source)

            def q(*columns):
                return base_query.with_only_columns(*columns)

        return step_result(
            q,
            source.columns,
            dependencies=[(self.dataset, self.dataset_version)],
        )

    def apply(self) -> "StepResult":
        self._record_access()
        dr = self.catalog.warehouse.dataset_rows(self.dataset, self.dataset_version)
        # Use a short alias with dataset ID suffix for uniqueness and SQL brevity
        ds_id = dr.table.name.rsplit("_", 1)[-1]
        return self._step_result(dr.table, f"__ds_t_{ds_id}")

    def _resolve_complete_external(self) -> "DatasetVersion":
        version = self.version_obj
        proj = self.dataset.project
        try:
            ds = self.catalog.metastore.get_dataset(
                self.dataset.name,
                namespace_name=proj.namespace.name,
                project_name=proj.name,
                versions=[self.dataset_version],
                include_incomplete=False,
            )
            current = ds.get_version(self.dataset_version)
            if current.uuid != version.uuid or current.status != DatasetStatus.COMPLETE:
                raise DatasetVersionNotFoundError
        except (DatasetNotFoundError, DatasetVersionNotFoundError) as exc:
            tbl = self.catalog.warehouse.dataset_table_name(
                self.dataset, self.dataset_version
            )
            raise TableMissingError(f"Table {tbl} not found") from exc
        return current

    def external_count(self, session: Session) -> int | None:
        """Return the verified row count of an external version without
        materializing its rows, or None when row count is unknown."""
        from datachain.lib.arrow import verify_external_storage

        self._record_access()
        current = self._resolve_complete_external()
        verify_external_storage(current, session)
        return current.num_objects

    def apply_external(
        self,
        temp_tables: list[str],
        session: Session,
        settings: dict[str, Any],
    ) -> "tuple[StepResult, RowGenerator]":
        from datachain.lib.external import apply_external_query_step

        return apply_external_query_step(self, temp_tables, session, settings)

    def hash(self) -> str:
        v = self.version_obj
        if v.storage is not None:
            sql_schema = {
                k: t.to_dict() if isinstance(t, SQLType) else str(t)
                for k, t in (v.schema or {}).items()
            }
            items = [
                v.uuid,
                v.content_hash,
                v.storage,
                v.feature_schema or {},
                sql_schema,
            ]
            anchor = json.dumps(items, sort_keys=True)
        elif v.content_hash is not None and not (
            is_listing_dataset(self.dataset.name)
            or self.catalog.metastore.is_listing_project(
                self.dataset.project.name, self.dataset.project.namespace.name
            )
        ):
            anchor = v.content_hash
        else:
            anchor = v.uuid
        return hashlib.sha256(anchor.encode()).hexdigest()


@frozen
class Subtract(Step):
    """Rows of the query whose keys ``on`` are not in ``dq``."""

    dq: "DatasetQuery"
    catalog: "Catalog"
    on: Sequence[str | tuple[str, str]]
    # Key nodes compared by whether they hold a value on each side.
    presence: Sequence[tuple[Presence, Presence]] = ()

    def clone(self) -> "Self":
        return attrs.evolve(self)

    def collect_delta_sources(self) -> list["DatasetQuery"]:
        return self.dq.delta_sources()

    @property
    def sub_queries(self) -> list["DatasetQuery"]:
        return [self.dq]

    def replace_sources(self, replacements: dict[int, "DatasetQuery"]) -> "Step":
        return attrs.evolve(self, dq=self.dq.replace_sources(replacements))

    def apply(
        self, query_generator, temp_tables: list[str], state: "QueryState", **kwargs
    ) -> "StepResult":
        source_query = query_generator.select()
        target_full = _apply_child_query(self.dq, temp_tables)
        right_keys = {right for _, right in self._normalize_on()}
        # Exclude unused sys columns from target; only key columns are matched.
        target_query = target_full.with_only_columns(
            *(
                c
                for c in target_full.selected_columns
                if not c.name.startswith("sys__") or c.name in right_keys
            )
        )

        diff_q = cast("SelectBase", self.query(source_query, target_query)).subquery()

        def q(*columns):
            return sqlalchemy.select(*columns).select_from(diff_q)

        columns = [diff_q.c[c.name] for c in source_query.selected_columns]
        return step_result(q, columns, dependencies=self.dq.dependencies)

    def _normalize_on(self) -> list[tuple[str, str]]:
        return [(col, col) if isinstance(col, str) else col for col in self.on]

    def hash_inputs(self) -> str:
        normalized = self._normalize_on()
        on_bytes = b"".join(
            f"{a}:{b}".encode()
            for a, b in sorted(normalized, key=lambda t: (t[0], t[1]))
        )
        on_bytes += "".join(sorted(f"{a}:{b}" for a, b in self.presence)).encode()

        return hashlib.sha256(bytes.fromhex(self.dq.hash()) + on_bytes).hexdigest()

    def query(self, source_query: Select, target_query: Select) -> sa.Selectable:
        on = self._normalize_on()
        if not self.presence:
            return self.catalog.warehouse.subtract_query(source_query, target_query, on)
        # Compare presence as extra key columns, dropped again from the result.
        used = {
            ascii_lower(c.name)
            for query in (source_query, target_query)
            for c in query.selected_columns
        }
        names = []
        for i in range(len(self.presence)):
            name = f"__dc_present_{i}"
            while ascii_lower(name) in used:
                name = "_" + name
            names.append(name)
            used.add(ascii_lower(name))

        def with_presence(query: Select, side: int) -> Select:
            columns = query.selected_columns
            return query.add_columns(
                *(
                    sa.case(
                        (presence_predicate(pair[side], columns), 1), else_=0
                    ).label(name)
                    for name, pair in zip(names, self.presence, strict=True)
                ),
            )

        return self.catalog.warehouse.subtract_query(
            with_presence(source_query, 0),
            with_presence(target_query, 1),
            [*on, *zip(names, names, strict=True)],
        )


# Layout of UDF output tables and their ledgers, part of every UDF checkpoint
# hash: a change makes checkpoints of the old layout recompute once.
UDF_OUTPUT_FORMAT = b"writer-ledger-1"


def process_udf_outputs(
    warehouse: "AbstractWarehouse",
    udf_table: "Table",
    udf_results: "Iterator[Iterable[UDFResult] | UDFPart]",
    udf: "UDFAdapter",
    cb: Callback = DEFAULT_CALLBACK,
    batch_size: int | None = None,
    writer_no: int | None = None,
    parts: "Table | None" = None,
) -> None:
    """Write UDF results into udf_table through one Writer.

    A map result is a batch of rows keyed by their input ``sys__id``. A gen or
    agg result is ``(part_key, rows)``: the writer assigns the ids under
    ``writer_no`` and records the finished part in the ``parts`` ledger. With a
    ledger and no writer_no given, the writer_no is claimed from the ledger.
    """
    if writer_no is None:
        writer_no = 0 if parts is None else warehouse.claim_writer_no(parts)
    # The UDF yields its outputs already in stored form; a map row then its sys__id.
    is_map = udf.inner.udf_kind == "map"
    columns = [*udf.output, "sys__id"] if is_map else list(udf.output)

    def _rows(udf_output, progress):
        for row in udf_output:
            progress.add(1 if type(row) is tuple else row.num_rows)
            yield row

    with (
        _Progress(cb) as progress,
        warehouse.writer(udf_table, columns, writer_no, parts, batch_size) as writer,
    ):
        for result in udf_results:
            part_key, udf_output = (None, result) if is_map else result
            # an error mid-part closes the UDF's outputs now, not at GC
            with (
                safe_closing(udf_output),
                contextlib.closing(_rows(udf_output, progress)) as rows,
            ):
                writer.extend(rows)
            if not is_map:
                writer.commit(part_key)


def get_download_callback(suffix: str = "", **kwargs) -> CombinedDownloadCallback:
    return TqdmCombinedDownloadCallback(
        tqdm_kwargs={
            "desc": "Download" + suffix,
            "unit": "B",
            "unit_scale": True,
            "unit_divisor": 1024,
            "leave": False,
            **kwargs,
        },
        tqdm_cls=tqdm,
    )


def get_processed_callback() -> Callback:
    return TqdmCallback(
        {"desc": "Processed", "unit": " rows", "leave": False}, tqdm_cls=tqdm
    )


def get_generated_callback(is_generator: bool = False) -> Callback:
    if is_generator:
        return TqdmCallback(
            {"desc": "Generated", "unit": " rows", "leave": False}, tqdm_cls=tqdm
        )
    return DEFAULT_CALLBACK


@contextlib.contextmanager
def udf_callbacks(
    is_generator: bool = False,
) -> Iterator[tuple[CombinedDownloadCallback, Callback, Callback]]:
    download_cb = get_download_callback()
    processed_cb = get_processed_callback()
    generated_cb = get_generated_callback(is_generator)
    try:
        yield download_cb, processed_cb, generated_cb
    finally:
        download_cb.close()
        processed_cb.close()
        generated_cb.close()


def run_local_udf(
    catalog: "Catalog",
    udf: "UDFAdapter",
    table: "Table",
    query: Select,
    udf_fields: Sequence[str],
    batching: Any,
    *,
    cache: bool = False,
    batch_size: int | None = None,
    parts: "Table | None" = None,
    download_cb: Callback = DEFAULT_CALLBACK,
    processed_cb: Callback = DEFAULT_CALLBACK,
    generated_cb: Callback = DEFAULT_CALLBACK,
) -> None:
    warehouse = catalog.warehouse
    with contextlib.closing(
        batching(warehouse.dataset_select_paginated, query)
    ) as udf_inputs:
        udf_results = udf.run(
            udf_fields, udf_inputs, catalog, cache, download_cb, processed_cb
        )
        with safe_closing(udf_results):
            process_udf_outputs(
                warehouse,
                table,
                udf_results,
                udf,
                cb=generated_cb,
                batch_size=batch_size,
                parts=parts,
            )


@frozen
class UDFStep(Step, ABC):
    udf: "UDFAdapter"
    session: "Session"
    partition_by: PartitionByType | None = None
    is_generator = False
    is_aggregator = False
    # Parameters from Settings
    cache: bool = False
    parallel: int | None = None
    workers: bool | int = False
    min_task_size: int | None = None
    batch_size: int | None = None
    input_schema: SignalSchema | None = attrs.field(default=None, kw_only=True)
    mask_col: str | None = attrs.field(default=None, kw_only=True)

    @property
    def is_single_partition_aggregator(self) -> bool:
        """Aggregator without partition_by — processes all rows as a single batch."""
        return self.is_aggregator and self.partition_by is None

    def hash_inputs(self) -> str:
        partition_by = ensure_sequence(self.partition_by or [])
        parts = [
            bytes.fromhex(self.udf.hash()),
            bytes.fromhex(hash_column_elements(partition_by)),
            str(self.is_generator).encode(),
            UDF_OUTPUT_FORMAT,
        ]
        if self.mask_col is not None:
            parts.append(b"\x00mask:")
            parts.append(self.mask_col.encode())

        return hashlib.sha256(b"".join(parts)).hexdigest()

    def used_columns(self) -> set[str] | None:
        cols: list[Any] = [
            *self.udf.inner.read_columns(),
            *ensure_sequence(self.partition_by or ()),
        ]
        if self.mask_col is not None:
            cols.append(self.mask_col)
        return _expr_columns(cols)

    @abstractmethod
    def create_output_table(self, name: str) -> "Table":
        """Method that creates a table where temp udf results will be saved"""

    def get_input_query(
        self,
        input_table: "Table",
        original_query: Select,
        *,
        apply_mask: bool = False,
    ) -> Select:
        """Get a select query for UDF input preserving SQLTypes via type_coerce."""
        orig_col_types = {col.name: col.type for col in original_query.selected_columns}
        col_types = {
            col.name: col.type for col in self.warehouse.dataset_row_cls.sys_columns()
        }
        col_types.update(orig_col_types)

        select_columns = []
        for table_col in input_table.c:
            if table_col.name not in col_types:
                raise RuntimeError(
                    f"Unexpected column '{table_col.name}' in input table"
                )
            select_columns.append(
                sqlalchemy.type_coerce(table_col, col_types[table_col.name]).label(
                    table_col.name
                )
            )

        added = (
            [
                col
                for col in _added_file_columns(input_table, self.input_schema)
                if col.name in orig_col_types
            ]
            if self.input_schema is not None
            and any(name not in input_table.c for name in orig_col_types)
            else []
        )
        res = sa.select(*select_columns, *added).select_from(input_table)
        if apply_mask and self.mask_col is not None:
            res = res.where(input_table.c[self.mask_col] == True)  # noqa: E712
        return sqlalchemy.select(*res.subquery().c) if added else res

    def _count_input_rows(self, input_table: "Table", query: Select) -> int:
        if self.mask_col is not None:
            return self.warehouse.query_count(
                self.get_input_query(input_table, query, apply_mask=True)
            )
        return self.warehouse.table_rows_count(input_table)

    @abstractmethod
    def create_result_query(
        self, udf_table: "Table", query: Select
    ) -> tuple[QueryGeneratorFunc, list["sqlalchemy.Column"]]:
        """
        Method that should return query to fetch results from udf and columns
        to select
        """

    def _workers_and_processes(
        self, catalog: "Catalog", rows_total: int
    ) -> tuple[bool | int, bool | int]:
        workers = determine_workers(self.workers, rows_total=rows_total)
        processes = determine_processes(self.parallel, rows_total=rows_total)
        if catalog.in_memory:
            # Defaults from the environment don't apply in memory.
            workers = workers if self.workers else False
            processes = processes if self.parallel is not None else False
        return workers, processes

    def populate_udf_output_table(
        self,
        udf_table: "Table",
        query: Select,
        continued: bool = False,
        rows_reused: int = 0,
        output_rows_reused: int = 0,
        rows_total: int | None = None,
        parts: "Table | None" = None,
    ) -> None:
        catalog = self.session.catalog
        # read only the columns the UDF reads: a wide input costs nothing extra
        read = {"sys__id", PARTITION_COLUMN_ID, *self.udf.inner.read_columns()}
        query = query.with_only_columns(
            *(c for c in query.selected_columns if c.name in read)
        )
        rows_to_process = catalog.warehouse.query_count(query)
        if rows_to_process == 0:
            logger.debug(
                "UDF(%s): No rows to process, skipping",
                self._udf_name,
            )
            return

        from datachain.catalog import (
            QUERY_SCRIPT_ABORTED_EXIT_CODE,
            QUERY_SCRIPT_CANCELED_EXIT_CODE,
        )
        from datachain.catalog.loader import (
            DISTRIBUTED_IMPORT_PATH,
            get_udf_distributor_class,
        )

        is_external = self.udf.inner.is_external
        workers, processes = self._workers_and_processes(catalog, rows_to_process)
        workers = False if is_external else workers
        logger.debug(
            "UDF(%s): Processing %d rows (workers=%s, processes=%s, batch_size=%s)",
            self._udf_name,
            rows_to_process,
            workers,
            processes,
            self.batch_size,
        )

        use_partitioning = self.partition_by is not None
        batching = self.udf.get_batching(use_partitioning)
        udf_fields = [str(c.name) for c in query.selected_columns]
        udf_distributor_class = None if is_external else get_udf_distributor_class()

        prefetch = self.udf.prefetch
        with _get_cache(catalog.cache, prefetch, use_cache=self.cache) as _cache:
            catalog = _catalog.clone_catalog_with_cache(catalog, _cache)

            try:
                if udf_distributor_class and not catalog.in_memory:
                    # Use the UDF distributor if available (running in SaaS)
                    udf_distributor = udf_distributor_class(
                        catalog=catalog,
                        table=udf_table,
                        query=query,
                        udf_data=filtered_cloudpickle_dumps(self.udf),
                        batching=batching,
                        workers=workers,
                        processes=processes,
                        udf_fields=udf_fields,
                        rows_to_process=rows_to_process,
                        rows_total=rows_total,
                        use_cache=self.cache,
                        is_generator=self.is_generator,
                        min_task_size=self.min_task_size,
                        batch_size=self.batch_size,
                        continued=continued,
                        rows_reused=rows_reused,
                        output_rows_reused=output_rows_reused,
                        # only with a ledger: a distributor without it still runs
                        **({"parts": parts} if parts is not None else {}),
                    )
                    udf_distributor()
                    return

                if workers:
                    if catalog.in_memory:
                        raise RuntimeError(
                            "In-memory databases cannot be used with "
                            "distributed processing."
                        )

                    raise RuntimeError(
                        f"{DISTRIBUTED_IMPORT_PATH} import path is required "
                        "for distributed UDF processing."
                    )
                with udf_callbacks(self.is_generator) as (
                    download_cb,
                    processed_cb,
                    generated_cb,
                ):
                    run_kwargs: dict[str, Any] = {
                        "cache": self.cache,
                        "batch_size": self.batch_size,
                        "parts": parts,
                        "download_cb": download_cb,
                        "processed_cb": processed_cb,
                        "generated_cb": generated_cb,
                    }
                    if processes:
                        from datachain.query.dispatch import run_coordinator_udf

                        try:
                            run_coordinator_udf(
                                catalog,
                                self.udf,
                                udf_table,
                                query,
                                udf_fields,
                                batching,
                                processes,
                                rows_total=rows_to_process,
                                min_task_size=self.min_task_size,
                                **run_kwargs,
                            )
                        except KeyboardInterrupt:
                            raise QueryScriptCancelError(
                                "UDF execution was canceled by the user."
                            ) from None
                    else:
                        run_local_udf(
                            catalog,
                            self.udf,
                            udf_table,
                            query,
                            udf_fields,
                            batching,
                            **run_kwargs,
                        )

            except QueryScriptAbortError:
                catalog.warehouse.close()
                sys.exit(QUERY_SCRIPT_ABORTED_EXIT_CODE)
            except QueryScriptCancelError:
                catalog.warehouse.close()
                sys.exit(QUERY_SCRIPT_CANCELED_EXIT_CODE)
            except (Exception, KeyboardInterrupt):
                # Close any open database connections if an error is encountered
                catalog.warehouse.close()
                raise

    def create_partitions_table(
        self, query: Select, table_name: str | None = None
    ) -> "Table":
        """
        Create table with partition mappings (sys__id -> partition_id).

        Args:
            query: Input query with sys__id column
            table_name: Name for the partition table. If None, auto-generated.
        """
        catalog = self.session.catalog

        if self.partition_by is None:
            raise RuntimeError("Query must have partition_by set to use partitioning")
        if (id_col := query.selected_columns.get("sys__id")) is None:
            raise RuntimeError("Query must have sys__id column to use partitioning")

        if isinstance(self.partition_by, (list, tuple, GeneratorType)):
            list_partition_by = list(self.partition_by)
        else:
            list_partition_by = [self.partition_by]

        partition_by = [
            p.get_column() if isinstance(p, Function) else p for p in list_partition_by
        ]

        # Drop stale partition table from earlier chain with same hash in this job
        if table_name:
            catalog.warehouse.drop_table(table_name, if_exists=True)

        # create table with partitions
        tbl = catalog.warehouse.create_udf_table(partition_columns(), name=table_name)

        # fill table with partitions
        cols = [
            id_col,
            f.dense_rank().over(order_by=partition_by).label(PARTITION_COLUMN_ID),
        ]
        catalog.warehouse.execute(
            tbl.insert().from_select(
                cols,
                query.offset(None).limit(None).with_only_columns(*cols),
            )
        )

        return tbl

    @property
    def _udf_name(self) -> str:
        """Get UDF name for logging."""
        return self.udf.inner.verbose_name

    @staticmethod
    def _job_id_short(job: "Job | None") -> str:
        """Get short job_id for logging."""
        return job.id[:8] if job and job.id else "none"

    @staticmethod
    def _run_group_id_short(job: "Job | None") -> str:
        """Get short run_group_id for logging."""
        return job.run_group_id[:8] if job and job.run_group_id else "none"

    @property
    @abstractmethod
    def _step_type(self) -> CheckpointStepType:
        """Get the step type for checkpoint events."""

    def _log_event(
        self,
        job: Job,
        event_type: CheckpointEventType,
        checkpoint_hash: str | None = None,
        hash_partial: str | None = None,
        hash_input: str | None = None,
        hash_output: str | None = None,
        rows_input: int | None = None,
        rows_processed: int | None = None,
        rows_output: int | None = None,
        rows_input_reused: int | None = None,
        rows_output_reused: int | None = None,
        rerun_from_job_id: str | None = None,
        details: dict | None = None,
    ) -> None:
        """Log a checkpoint event and emit a log message."""
        self.metastore.log_checkpoint_event(
            job_id=job.id,
            event_type=event_type,
            step_type=self._step_type,
            run_group_id=job.run_group_id,
            udf_name=self._udf_name,
            checkpoint_hash=checkpoint_hash,
            hash_partial=hash_partial,
            hash_input=hash_input,
            hash_output=hash_output,
            rows_input=rows_input,
            rows_processed=rows_processed,
            rows_output=rows_output,
            rows_input_reused=rows_input_reused,
            rows_output_reused=rows_output_reused,
            rerun_from_job_id=rerun_from_job_id,
            details=details,
        )
        logger.debug(
            "UDF(%s) [job=%s run_group=%s]: %s - "
            "input=%s, processed=%s, output=%s, input_reused=%s, output_reused=%s",
            self._udf_name,
            self._job_id_short(job),
            self._run_group_id_short(job),
            event_type.value,
            rows_input,
            rows_processed,
            rows_output,
            rows_input_reused,
            rows_output_reused,
        )

    def _find_udf_checkpoint(self, job: "Job", _hash: str) -> Checkpoint | None:
        """
        Find a reusable UDF checkpoint for the given hash.
        Searches current job first, then previous job.
        Returns the Checkpoint object if found, None otherwise.
        """
        ignore_checkpoints = env2bool("DATACHAIN_IGNORE_CHECKPOINTS", undefined=False)
        if ignore_checkpoints:
            return None

        # Search current job first, then previous job
        for job_id in [job.id, job.rerun_from_job_id]:
            if job_id and (checkpoint := self.metastore.find_checkpoint(job_id, _hash)):
                logger.debug(
                    "UDF(%s) [job=%s run_group=%s]: Found %scheckpoint "
                    "hash=%s from job_id=%s",
                    self._udf_name,
                    self._job_id_short(job),
                    self._run_group_id_short(job),
                    "partial " if checkpoint.partial else "",
                    _hash[:8],
                    checkpoint.job_id,
                )
                return checkpoint

        return None

    @property
    def metastore(self):
        return self.session.catalog.metastore

    @property
    def warehouse(self):
        return self.session.catalog.warehouse

    def get_or_create_input_table(
        self,
        query: Select,
        _hash: str,
        job: "Job | None",
        temp_tables: list[str] | None = None,
    ) -> "Table":
        """
        Get or create input table for the given hash.

        Uses run_group_id for table naming so all jobs in the same run group
        share the same input table.

        Returns the input table.
        """
        group_id = (job.run_group_id or job.id) if job else str(uuid4())
        input_table_name = Checkpoint.input_table_name(group_id, _hash)

        # Check if input table already exists (created by ancestor job)
        if self.warehouse.has_table(input_table_name):
            return self.warehouse.get_table(input_table_name)

        if temp_tables is not None and input_table_name not in temp_tables:
            temp_tables.append(input_table_name)
        # Create input table from original query
        return self.warehouse.create_pre_udf_table(query, input_table_name)

    def _get_partition_table_for_continue(
        self, checkpoint: Checkpoint, _hash: str, job: Job
    ) -> "Table":
        """
        Get partition table for continue flow.
        Same job: reuses existing partition table directly.
        Different job: copies partition table to current job.
        Raises TableMissingError if source partition table not found.
        """
        source_table = self.warehouse.get_table(
            Checkpoint.partition_table_name(checkpoint.job_id, _hash)
        )

        if checkpoint.job_id == job.id:
            return source_table

        # Different job: copy to current job
        return self.warehouse.create_table_from_query(
            Checkpoint.partition_table_name(job.id, _hash),
            sa.select(source_table),
            create_fn=lambda name: self.warehouse.create_udf_table(
                partition_columns(), name=name
            ),
            preserve_sys_ids=True,
        )

    def _prepare_partition_query(
        self,
        query: Select,
        hash_input: str,
        temp_tables: list[str],
        job: "Job | None" = None,
        ch_partial: "Checkpoint | None" = None,
        _continue: bool = False,
    ) -> tuple[Select, bool]:
        """Create input and partition tables for partition_by.

        Returns (updated_query, continue_flag). The continue flag may be set
        to False if the parent partition table is missing and we fall back
        to creating a fresh one.
        """
        input_table = self.get_or_create_input_table(query, hash_input, job)
        if not job:
            temp_tables.append(input_table.name)
        query = self.get_input_query(input_table, query)

        if _continue:
            assert ch_partial
            assert job
            try:
                partition_tbl = self._get_partition_table_for_continue(
                    ch_partial, hash_input, job
                )
            except TableMissingError:
                logger.warning(
                    "UDF(%s) [job=%s run_group=%s]: Parent partition table "
                    "not found. Running from scratch.",
                    self._udf_name,
                    self._job_id_short(job),
                    self._run_group_id_short(job),
                )
                _continue = False
                partition_tbl = self.create_partitions_table(
                    query, Checkpoint.partition_table_name(job.id, hash_input)
                )
        elif job:
            partition_tbl = self.create_partitions_table(
                query, Checkpoint.partition_table_name(job.id, hash_input)
            )
        else:
            partition_tbl = self.create_partitions_table(query)
            temp_tables.append(partition_tbl.name)

        # On SQLite, the partition table's index on (sys__partition_id, rowid)
        # lets each input page seek to its first row instead of sorting. The
        # alias is required on ClickHouse when continuing from a reflected
        # partition table (test_aggregator_continue_from_partial_same_job).
        part = partition_tbl.alias()
        result_query = query.join(
            part,
            part.c.sys__id == query.selected_columns.sys__id,
        ).with_only_columns(
            *(
                part.c.sys__id.label("sys__id") if c.name == "sys__id" else c
                for c in query.selected_columns
            ),
            part.c[PARTITION_COLUMN_ID],
        )
        return result_query, _continue

    def apply(
        self,
        query_generator: QueryGenerator,
        temp_tables: list[str],
        state: "QueryState",
        *,
        hash_input: str = "",
        hash_output: str = "",
        checkpoints_enabled: bool = True,
        **kwargs,
    ) -> "StepResult":
        query = query_generator.select()
        if PARTITION_COLUMN_ID in query.selected_columns:
            raise DataChainError(
                f"Column '{PARTITION_COLUMN_ID}' is reserved for internal partitioning"
            )

        # Calculate partial hash using UDF identity (name + params + output schema)
        # and partition_by columns. This allows continuing from partial when only
        # code changes (bug fix), but distinguishes different UDFs and forces
        # re-run when schema or partitioning changes.
        partition_by = ensure_sequence(self.partition_by or [])
        partial_hash = hashlib.sha256(
            (
                hash_input
                + self.udf.hash(include_body=False)
                + hash_column_elements(partition_by)
                + (PARTITION_COLUMN_ID if partition_by else "")
                + (f"\x00mask:{self.mask_col}" if self.mask_col else "")
            ).encode()
            + UDF_OUTPUT_FORMAT
        ).hexdigest()

        if not checkpoints_enabled:
            if self.partition_by is not None:
                query, _ = self._prepare_partition_query(
                    query,
                    hash_input,
                    temp_tables,
                )
            output_table, input_table = self._run_from_scratch(
                partial_hash,
                hash_output,
                hash_input,
                query,
                None,
                checkpoints_enabled=False,
                temp_tables=temp_tables,
            )
        else:
            job = self.session.get_or_create_job()

            ch = self._find_udf_checkpoint(job, hash_output)
            ch_partial = (
                self._find_udf_checkpoint(job, partial_hash) if not ch else None
            )

            _skip = bool(ch)
            _continue = bool(
                not _skip and ch_partial and not self.is_single_partition_aggregator
            )

            if self.partition_by is not None and not _skip:
                query, _continue = self._prepare_partition_query(
                    query,
                    hash_input,
                    temp_tables,
                    job=job,
                    ch_partial=ch_partial,
                    _continue=_continue,
                )

            if _skip:
                assert ch
                try:
                    output_table, input_table = self._skip_udf(
                        ch, hash_input, query, job
                    )
                except TableMissingError:
                    logger.warning(
                        "UDF(%s) [job=%s run_group=%s]: Output table not found for "
                        "checkpoint %s. Running UDF from scratch.",
                        self._udf_name,
                        self._job_id_short(job),
                        self._run_group_id_short(job),
                        ch,
                    )
                    if self.partition_by is not None:
                        query, _ = self._prepare_partition_query(
                            query,
                            hash_input,
                            temp_tables,
                            job=job,
                            _continue=False,
                        )
                    output_table, input_table = self._run_from_scratch(
                        partial_hash, ch.hash, hash_input, query, job
                    )
            elif _continue:
                assert ch_partial
                output_table, input_table = self._continue_udf(
                    ch_partial, hash_output, hash_input, query, job
                )
            else:
                output_table, input_table = self._run_from_scratch(
                    partial_hash, hash_output, hash_input, query, job
                )

        # Create result query from output table
        input_query = self.get_input_query(input_table, query)
        q, cols = self.create_result_query(output_table, input_query)
        return step_result(q, cols)

    def _skip_udf(
        self, checkpoint: Checkpoint, hash_input: str, query, job: Job
    ) -> tuple["Table", "Table"]:
        """
        Skip UDF by reusing existing output table from checkpoint.
        The checkpoint's table is used directly — no copy, no new checkpoint
        record. "Done" checkpoints act as a cache keyed by hash.
        Returns (output_table, input_table).
        """
        logger.debug(
            "UDF(%s) [job=%s run_group=%s]: Skipping execution, "
            "reusing output from job_id=%s",
            self._udf_name,
            self._job_id_short(job),
            self._run_group_id_short(job),
            checkpoint.job_id,
        )
        output_table = self._output_table(
            Checkpoint.output_table_name(checkpoint.job_id, checkpoint.hash)
        )

        input_table = self.get_or_create_input_table(query, hash_input, job)

        # Log checkpoint event with row counts
        rows_input = self._count_input_rows(input_table, query)
        output_rows_reused = self.warehouse.table_rows_count(output_table)
        self._log_event(
            job,
            CheckpointEventType.UDF_SKIPPED,
            checkpoint_hash=checkpoint.hash,
            hash_input=hash_input,
            hash_output=checkpoint.hash,
            rerun_from_job_id=checkpoint.job_id,
            rows_input=rows_input,
            rows_processed=0,
            rows_output=0,
            rows_input_reused=rows_input,
            rows_output_reused=output_rows_reused,
        )

        # Register skipped UDF in the registry (no-op for local metastores)
        self.metastore.add_udf(
            udf_id=str(uuid4()),
            name=self._udf_name,
            status="DONE",
            rows_total=rows_input,
            job_id=job.id,
            tasks_created=0,
            skipped=True,
            rows_reused=rows_input,
            output_rows_reused=output_rows_reused,
        )

        return output_table, input_table

    def _output_table(self, name: str) -> "Table":
        """An existing output table with our SQLTypes over the reflected ones."""
        # Reflection returns generic backend types (e.g. ClickHouse String gives
        # bytes instead of str, DateTime defaults break CREATE TABLE downstream).
        # Restore SQLTypes from our known schema so downstream query generation
        # decodes values correctly.
        known_types = {
            **dict(self.udf.output.items()),
            **{c.name: c.type for c in self.warehouse.dataset_row_cls.sys_columns()},
        }
        return coerce_table_types(self.warehouse.get_table(name), known_types)

    def _resumable_in_parts(self) -> bool:
        """Whether the output gets a ledger: gen or agg with partition_by.
        A map output row is keyed by its input row, so the table is its own
        record; an agg without partition_by is one part and reruns whole."""
        return self.is_generator and not self.is_single_partition_aggregator

    def _promote_partial(
        self, partial_table: "Table", parts: "Table | None", final_name: str
    ) -> "Table":
        if parts is not None:
            self.warehouse.trim_to_ledger(partial_table, parts)
        # Same hash may already have a final table from earlier in this job
        self.warehouse.drop_table(final_name, if_exists=True)
        output_table = self.warehouse.rename_table(partial_table, final_name)
        if parts is not None:
            self.warehouse.drop_table(parts, if_exists=True)
        return output_table

    def _run_from_scratch(
        self,
        partial_hash: str,
        hash_output: str,
        hash_input: str,
        query,
        job: "Job | None",
        checkpoints_enabled: bool = True,
        temp_tables: list[str] | None = None,
    ) -> tuple["Table", "Table"]:
        """Execute UDF from scratch. Returns (output_table, input_table)."""
        run_id = job.id if job else str(uuid4())  # unique ID for table naming

        logger.debug(
            "UDF(%s) [job=%s run_group=%s]: Running from scratch",
            self._udf_name,
            self._job_id_short(job),
            self._run_group_id_short(job),
        )

        partial_checkpoint = None
        if checkpoints_enabled and job:
            partial_checkpoint = self.metastore.get_or_create_checkpoint(
                job.id, partial_hash, partial=True
            )
            logger.debug(
                "UDF(%s) [job=%s run_group=%s]: Created partial checkpoint hash=%s",
                self._udf_name,
                self._job_id_short(job),
                self._run_group_id_short(job),
                partial_hash[:8],
            )

        input_table = self.get_or_create_input_table(
            query,
            hash_input,
            job,
            temp_tables=temp_tables if not checkpoints_enabled else None,
        )

        partial_table_name = Checkpoint.partial_output_table_name(run_id, partial_hash)
        output_table_name = Checkpoint.output_table_name(run_id, hash_output)
        if not checkpoints_enabled and temp_tables is not None:
            temp_tables.extend((partial_table_name, output_table_name))
        parts_name = parts_table_name(partial_table_name)
        # Drop stale partial tables from earlier chain with same hash in this job
        for name in (partial_table_name, parts_name):
            self.warehouse.drop_table(name, if_exists=True)
        partial_output_table = self.create_output_table(partial_table_name)
        parts = None
        if partial_checkpoint and self._resumable_in_parts():
            parts = self.warehouse.create_parts_table(parts_name)

        if self.partition_by is not None:
            input_query = query
        else:
            input_query = self.get_input_query(input_table, query, apply_mask=True)

        self.populate_udf_output_table(partial_output_table, input_query, parts=parts)

        output_table = self._promote_partial(
            partial_output_table,
            parts,
            output_table_name,
        )

        if checkpoints_enabled and job:
            rows_input = (
                self.warehouse.query_count(input_query)
                if self.mask_col is not None
                else self.warehouse.table_rows_count(input_table)
            )
            self._finish_checkpoint(
                job,
                partial_checkpoint,
                output_table,
                CheckpointEventType.UDF_FROM_SCRATCH,
                hash_input=hash_input,
                hash_output=hash_output,
                rows_input=rows_input,
                rows_processed=rows_input,
                rows_input_reused=0,
                rows_output_reused=0,
            )

        return output_table, input_table

    def _continue_udf(
        self, checkpoint: Checkpoint, hash_output: str, hash_input: str, query, job: Job
    ) -> tuple["Table", "Table"]:
        """
        Continue UDF from partial checkpoint. The checkpoint may be from the
        current job (e.g. try/except retry) or a previous job (rerun).

        Same job: appends directly to existing partial table, no copy.
        Different job: copies partial table to current job first.

        gen and partitioned agg resume from the ledger: rows outside its
        committed ranges are deleted, inputs whose part is committed are
        skipped, and the rest are written under a fresh writer_no.

        Returns (output_table, input_table).
        """
        is_same_job = checkpoint.job_id == job.id

        logger.debug(
            "UDF(%s) [job=%s run_group=%s]: Continuing from partial checkpoint, "
            "source_job_id=%s%s",
            self._udf_name,
            self._job_id_short(job),
            self._run_group_id_short(job),
            checkpoint.job_id,
            " (same job)" if is_same_job else "",
        )

        if is_same_job:
            # Partial checkpoint already exists for this job — reuse it
            partial_checkpoint = checkpoint
        else:
            partial_checkpoint = self.metastore.get_or_create_checkpoint(
                job.id, checkpoint.hash, partial=True
            )

        input_table = self.get_or_create_input_table(query, hash_input, job)

        # Locate the source partial table using the checkpoint's job_id
        source_name = Checkpoint.partial_output_table_name(
            checkpoint.job_id, checkpoint.hash
        )
        partial_name = (
            f"{source_name}_{uuid4().hex[:8]}"
            if is_same_job
            else Checkpoint.partial_output_table_name(job.id, checkpoint.hash)
        )
        parts = None
        try:
            source_table = self._output_table(source_name)
            # a gen/agg partial table without its ledger is never trusted:
            # TableMissingError makes it run again from scratch
            source_parts = (
                self.warehouse.get_table(parts_table_name(source_name))
                if self.is_generator
                else None
            )
            # Copy to a fresh table even in the same job so any leftover worker
            # from the failed attempt writes only into the old table.
            # The source may still be running: copy its ledger first. Rows of
            # every part in that copy are already durable, so the data copy taken
            # after it holds them; anything newer is trimmed as uncommitted.
            if source_parts is not None:
                parts = self.warehouse.create_table_from_query(
                    parts_table_name(partial_name),
                    sa.select(source_parts),
                    create_fn=self.warehouse.create_parts_table,
                    preserve_sys_ids=True,
                )
            partial_table = self.warehouse.create_table_from_query(
                partial_name,
                sa.select(source_table),
                create_fn=self.create_output_table,
                preserve_sys_ids=True,
            )
        except Exception:
            if parts is not None:
                self.warehouse.drop_table(parts, if_exists=True)
            if self.warehouse.has_table(source_name) and (
                not self.is_generator
                or self.warehouse.has_table(parts_table_name(source_name))
            ):
                raise
            if ch := self._find_udf_checkpoint(job, hash_output):
                try:
                    return self._skip_udf(ch, hash_input, query, job)
                except TableMissingError:
                    pass
            logger.warning(
                "UDF(%s) [job=%s run_group=%s]: Partial table not found for "
                "checkpoint %s, falling back to run from scratch",
                self._udf_name,
                self._job_id_short(job),
                self._run_group_id_short(job),
                checkpoint,
            )
            return self._run_from_scratch(
                checkpoint.hash, hash_output, hash_input, query, job
            )

        if parts is not None:
            # Drop any ledger commit whose rows were removed by source duplicate
            # arbitration between the ledger copy and the data copy.
            ids = sa.select(partial_table.c.sys__id)
            self.warehouse.execute(
                parts.delete().where(
                    parts.c.part_key.is_not(None),
                    parts.c.lo <= parts.c.hi,
                    ~(parts.c.lo.in_(ids) & parts.c.hi.in_(ids)),
                )
            )
            self.warehouse.trim_to_ledger(partial_table, parts)
            processed = committed_part_keys(parts)
        else:
            processed = sa.select(partial_table.c.sys__id)

        input_query = self.get_input_query(input_table, query, apply_mask=True)

        # For aggregators with partition_by, use `query` which already has
        # partition columns joined (from _prepare_partition_query).
        # `input_query` is rebuilt from the input table and lacks partition_id.
        unprocessed_input = query if self.partition_by is not None else input_query

        try:
            # The anti-join must stay fixed while resumed outputs are appended.
            with self._snapshot_processed_input_ids(processed) as processed_ids:
                unprocessed_query = self.calculate_unprocessed_rows(
                    unprocessed_input, processed_ids
                )

                # Count rows before populating with new rows
                output_rows_reused = self.warehouse.table_rows_count(partial_table)
                rows_input = (
                    self.warehouse.query_count(unprocessed_input)
                    if self.mask_col is not None
                    else self.warehouse.table_rows_count(input_table)
                )
                rows_to_process = self.warehouse.query_count(unprocessed_query)
                rows_reused = rows_input - rows_to_process  # input rows reused

                self.populate_udf_output_table(
                    partial_table,
                    unprocessed_query,
                    continued=True,
                    rows_reused=rows_reused,
                    output_rows_reused=output_rows_reused,
                    rows_total=rows_input,
                    parts=parts,
                )
        except BaseException:
            if is_same_job:
                self.warehouse.drop_table(source_table, if_exists=True)
                self.warehouse.rename_table(partial_table, source_name)
                if parts is not None and source_parts is not None:
                    self.warehouse.drop_table(source_parts, if_exists=True)
                    self.warehouse.rename_table(parts, parts_table_name(source_name))
            raise

        if is_same_job:
            self.warehouse.drop_table(source_table, if_exists=True)
            if source_parts is not None:
                self.warehouse.drop_table(source_parts, if_exists=True)

        output_table = self._promote_partial(
            partial_table, parts, Checkpoint.output_table_name(job.id, hash_output)
        )

        self._finish_checkpoint(
            job,
            partial_checkpoint,
            output_table,
            CheckpointEventType.UDF_CONTINUED,
            hash_partial=checkpoint.hash,
            hash_input=hash_input,
            hash_output=hash_output,
            rerun_from_job_id=checkpoint.job_id,
            rows_input=rows_input,
            rows_processed=rows_to_process,
            rows_input_reused=rows_reused,
            rows_output_reused=output_rows_reused,
        )

        return output_table, input_table

    def _finish_checkpoint(
        self,
        job: Job,
        partial_checkpoint: Checkpoint | None,
        output_table: "Table",
        event_type: CheckpointEventType,
        *,
        hash_output: str,
        rows_output_reused: int,
        **event,
    ) -> None:
        """Promote the step's partial checkpoint to final and log its event."""
        if partial_checkpoint:
            self.metastore.update_checkpoints(
                [partial_checkpoint.id], status=CheckpointStatus.DELETED
            )
        self.metastore.get_or_create_checkpoint(job.id, hash_output)
        logger.debug(
            "UDF(%s) [job=%s run_group=%s]: Promoted partial to final, hash=%s",
            self._udf_name,
            self._job_id_short(job),
            self._run_group_id_short(job),
            hash_output[:8],
        )
        rows_output = self.warehouse.table_rows_count(output_table)
        self._log_event(
            job,
            event_type,
            checkpoint_hash=hash_output,
            hash_output=hash_output,
            rows_output=rows_output - rows_output_reused,
            rows_output_reused=rows_output_reused,
            **event,
        )

    @contextlib.contextmanager
    def _snapshot_processed_input_ids(self, processed: Select):
        snapshot = self.warehouse.create_pre_udf_table(
            processed.with_only_columns(
                processed.selected_columns[0].label("sys__processed_id")
            ),
            self.warehouse.temp_table_name(),
        )
        try:
            yield snapshot
        finally:
            self.warehouse.drop_table(snapshot, if_exists=True)

    def calculate_unprocessed_rows(
        self, input_query: Select, processed_ids: "Table"
    ) -> Select:
        """The input rows, or for partition_by the partitions, not processed yet."""
        key = "sys__id" if self.partition_by is None else PARTITION_COLUMN_ID
        return input_query.where(
            input_query.selected_columns[key].notin_(
                sa.select(processed_ids.c.sys__processed_id)
            )
        )

    def _infer_udf_sql_types(
        self, cols: dict[str, SQLType], *, reset: bool
    ) -> dict[str, SQLType]:
        out: dict[str, SQLType] = {} if reset else dict(cols)
        for k, v in self.udf.output.items():
            if k.startswith("sys__"):
                continue
            if (st := self._to_sql_type(v)) is not None:
                out[k] = st
            else:
                out.pop(k, None)
        return out


@frozen
class UDFSignal(UDFStep):
    udf: "UDFAdapter"
    session: "Session"
    partition_by: PartitionByType | None = None
    is_generator = False
    # Parameters from Settings
    cache: bool = False
    parallel: int | None = None
    workers: bool | int = False
    min_task_size: int | None = None
    batch_size: int | None = None
    mask_col: str | None = attrs.field(default=None, kw_only=True)

    @property
    def _step_type(self) -> CheckpointStepType:
        return CheckpointStepType.UDF_MAP

    def _infer_sql_types(self, cols: dict[str, SQLType]) -> dict[str, SQLType]:
        return self._infer_udf_sql_types(cols, reset=False)

    def create_output_table(self, name: str) -> "Table":
        columns: list[sqlalchemy.Column[Any]] = [
            sqlalchemy.Column(col_name, col_type)
            for (col_name, col_type) in self.udf.output.items()
        ]
        return self.warehouse.create_udf_table(columns, name=name)

    def create_result_query(
        self, udf_table, query
    ) -> tuple[QueryGeneratorFunc, list["sqlalchemy.Column"]]:
        subq = query.subquery()
        original_cols = [c for c in subq.c if c.name not in partition_col_names]

        # new signal columns that are added to udf_table
        signal_cols = [c for c in udf_table.c if not c.name.startswith("sys__")]
        signal_name_cols = {c.name: c for c in signal_cols}
        cols = signal_cols

        original_names = {c.name for c in original_cols}
        new_names = {c.name for c in cols}

        allowed_overlap: set[str] = set()
        allowed_new: set[str] = set()
        if (
            self.mask_col is not None
            and self.input_schema is not None
            and self.udf.inner.output is not None
        ):
            targets = set(self.input_schema.values) & set(self.udf.inner.output.values)
            if targets:
                allowed_orig = {
                    n.db_name
                    for k in targets
                    for n in self.input_schema.graph.roots[k].iter_leaves()
                }
                allowed_new = {
                    n.db_name
                    for k in targets
                    for n in self.udf.inner.output.graph.roots[k].iter_leaves()
                }
                allowed_overlap = allowed_orig & allowed_new

        overlap = (original_names & new_names) - allowed_overlap
        if overlap:
            raise ValueError(
                "Column already exists or added in the previous steps: "
                + ", ".join(sorted(overlap))
            )

        if self.mask_col is not None:
            return self._create_masked_result_query(
                subq,
                udf_table,
                original_cols,
                original_names,
                signal_cols,
                signal_name_cols,
            )

        def q(*columns):
            cols1 = []
            cols2 = []
            for c in columns:
                if c.name in partition_col_names:
                    continue
                cols.append(signal_name_cols.get(c.name, c))
                if c.name in signal_name_cols:
                    cols2.append(c)
                else:
                    cols1.append(c)

            if cols2:
                res = (
                    sqlalchemy.select(*cols1)
                    .select_from(subq)
                    .outerjoin(udf_table, udf_table.c.sys__id == subq.c.sys__id)
                    .add_columns(*cols2)
                )
            else:
                res = sqlalchemy.select(*cols1).select_from(subq)

            if self.partition_by is not None:
                subquery = res.subquery()
                res = sqlalchemy.select(*subquery.c).select_from(subquery)

            return res

        return q, [*original_cols, *cols]

    @staticmethod
    def _collection_mask_info(
        col: Any, leaf_types: dict[str, Any], dialect: Any
    ) -> tuple[bool, Any] | None:
        if not isinstance(col.type, (Array, JSON)) or getattr(
            col.type, "dc_nullable", False
        ):
            return None
        py_type = leaf_types.get(col.name)
        py_inner, py_opt = (
            unwrap_optional(py_type) if py_type is not None else (None, False)
        )
        if isinstance(col.type, JSON) and (
            py_inner is list or is_sequence_annotation(py_inner)
        ):
            default_expr = sa.text("'[]'")
        else:
            default_expr = col.type.db_default_value(dialect)
        return py_opt, default_expr

    def _widened_model_tags(
        self, signal_name_cols: dict[str, Any], original_names: set[str]
    ) -> dict[str, str]:
        if self.input_schema is None or self.udf.inner.output is None:
            return {}
        return {
            tcol: tag
            for _, tcol, tag in self.input_schema.graph.promoted_model_tags(
                self.udf.inner.output.graph.roots
            )
            if tcol in signal_name_cols and tcol not in original_names
        }

    @staticmethod
    def _normalize_masked_collection(col: Any, default_expr: Any) -> Any:
        # ClickHouse stores None in non-nullable JSON (String) columns as '',
        # whereas SQLite stores SQL NULL; coerce both to the empty collection.
        if isinstance(col.type, JSON):
            return sqlalchemy.case(
                (sqlalchemy.or_(col.is_(None), col == sa.text("''")), default_expr),
                else_=col,
            )
        return sa.func.coalesce(col, default_expr)

    def _create_masked_result_query(
        self,
        subq,
        udf_table,
        original_cols,
        original_names: set[str],
        signal_cols,
        signal_name_cols: dict[str, Any],
    ) -> tuple[QueryGeneratorFunc, list["sqlalchemy.Column"]]:
        assert self.mask_col is not None
        mask_cond = subq.c[self.mask_col] == True  # noqa: E712
        dialect = self.warehouse.dialect
        col_exprs: dict[str, Any] = {}
        result_cols: list[Any] = []

        output = self.udf.inner.output
        leaf_types = (
            {n.db_name: n.typ for n in output.graph.all_leaves}
            if output is not None
            else {}
        )

        for c in original_cols:
            if c.name == self.mask_col:
                continue
            if c.name in signal_name_cols:
                out_col = signal_name_cols[c.name]
                res_type = (
                    SQLType.as_nullable(c.type)
                    if isinstance(c.type, SQLType)
                    and not getattr(c.type, "dc_nullable", False)
                    and getattr(out_col.type, "dc_nullable", False)
                    else c.type
                )
                coll = self._collection_mask_info(out_col, leaf_types, dialect)
                matched = (
                    self._normalize_masked_collection(out_col, coll[1])
                    if coll is not None and not coll[0]
                    else out_col
                )
                expr = sqlalchemy.type_coerce(
                    sqlalchemy.case((mask_cond, matched), else_=c),
                    res_type,
                ).label(c.name)
                col_exprs[c.name] = expr
                result_cols.append(expr)
            else:
                result_cols.append(c)

        widened_tags = self._widened_model_tags(signal_name_cols, original_names)
        for c in signal_cols:
            if c.name in original_names:
                continue
            if (coll := self._collection_mask_info(c, leaf_types, dialect)) is not None:
                py_opt, default_expr = coll
                matched = (
                    c if py_opt else self._normalize_masked_collection(c, default_expr)
                )
                expr = sqlalchemy.type_coerce(
                    sqlalchemy.case((mask_cond, matched), else_=default_expr),
                    c.type,
                ).label(c.name)
            elif c.name in widened_tags:
                present_tag = sqlalchemy.type_coerce(
                    sa.literal(widened_tags[c.name]),
                    SQLType.as_nullable(String()),
                )
                expr = sqlalchemy.type_coerce(
                    sqlalchemy.case((mask_cond, c), else_=present_tag),
                    c.type,
                ).label(c.name)
            else:
                expr = _as_nullable_scalar(c)
            col_exprs[c.name] = expr
            result_cols.append(expr)

        def q_masked(*columns):
            selected = [
                col_exprs.get(c.name, c)
                for c in columns
                if c.name not in partition_col_names
            ]
            needs_join = any(c.name in signal_name_cols for c in columns)
            res = sqlalchemy.select(*selected).select_from(
                subq.outerjoin(udf_table, udf_table.c.sys__id == subq.c.sys__id)
                if needs_join
                else subq
            )
            if needs_join:
                subquery = res.subquery()
                res = sqlalchemy.select(*subquery.c).select_from(subquery)
            return res

        return q_masked, result_cols


@frozen
class RowGenerator(UDFStep):
    """Extend dataset with new rows."""

    bounds_columns: ClassVar[bool] = True
    udf: "UDFAdapter"
    session: "Session"
    partition_by: PartitionByType | None = None
    is_generator = True
    is_aggregator: bool = False
    # Parameters from Settings
    cache: bool = False
    parallel: int | None = None
    workers: bool | int = False
    min_task_size: int | None = None
    batch_size: int | None = None

    @property
    def _step_type(self) -> CheckpointStepType:
        return CheckpointStepType.UDF_GEN

    def try_native_apply(
        self,
        result: "StepResult",
        later_steps: Sequence["Step"],
        *,
        query: "DatasetQuery",
        temp_tables: list[str],
        sys_observable: bool = False,
    ) -> "StepResult | None":
        if getattr(self.udf.inner, "native_scan_spec", None) is not None:
            from datachain.query.parquet import try_native_file_scan_apply

            return try_native_file_scan_apply(
                self.udf.inner,
                self,
                result,
                later_steps,
                query=query,
                temp_tables=temp_tables,
                sys_observable=sys_observable,
            )
        return self.udf.inner.try_native_apply(
            self,
            result,
            later_steps,
            query=query,
            temp_tables=temp_tables,
            sys_observable=sys_observable,
        )

    def _infer_sql_types(self, cols: dict[str, SQLType]) -> dict[str, SQLType]:
        return self._infer_udf_sql_types(cols, reset=True)

    def create_output_table(self, name: str) -> "Table":
        columns: list[Column] = [
            Column(name, typ) for name, typ in self.udf.output.items()
        ]
        return self.warehouse.create_dataset_rows_table(
            name,
            columns=tuple(columns),
            if_not_exists=True,
        )

    def create_result_query(
        self, udf_table, query: Select
    ) -> tuple[QueryGeneratorFunc, list["sqlalchemy.Column"]]:
        udf_table_query = udf_table.select().subquery()
        udf_table_cols: list[sqlalchemy.Label[Any]] = [
            label(c.name, c) for c in udf_table_query.columns
        ]

        def q(*columns):
            names = {c.name for c in columns}
            # Columns for the generated table.
            cols = [c for c in udf_table_cols if c.name in names]
            return sqlalchemy.select(*cols).select_from(udf_table_query)

        return q, list(udf_table_query.columns)


def _keep_or_select_result(new_query: Any) -> StepResult:
    selected = tuple(new_query.selected_columns)

    def q(*columns):
        if len(columns) == len(selected) and all(
            a is b for a, b in zip(columns, selected, strict=True)
        ):
            return new_query
        return new_query.with_only_columns(*columns)

    return step_result(q, selected)


@frozen
class SQLClause(Step, ABC):
    resets_query_state_after_apply: ClassVar[bool] = False

    def apply(
        self,
        query_generator: QueryGenerator,
        temp_tables: list[str],
        state: "QueryState",
        **kwargs,
    ) -> StepResult:
        if self.requires_boundary(state):
            query_generator = state.emit_boundary(query_generator)

        query = query_generator.select()
        new_query = self.apply_sql_clause(query)
        new_query = state.warehouse.normalize_limit_offset(new_query)
        self.update_query_state(state)

        return _keep_or_select_result(new_query)

    def parse_cols(
        self,
        cols: Sequence[Function | ColumnElement],
    ) -> tuple[ColumnElement, ...]:
        return tuple(c.get_column() if isinstance(c, Function) else c for c in cols)

    @abstractmethod
    def apply_sql_clause(self, query: Any) -> Any:
        pass

    def requires_boundary(self, state: "QueryState") -> bool:
        return False

    def update_query_state(self, state: "QueryState") -> None:
        # SELECT / MUTATE / SELECT_EXCEPT / COUNT etc. all wrap the prior
        # result in a fresh subquery, so any prior state flags no longer apply.
        state.reset()


@frozen
class RegenerateSystemColumns(Step):
    # This step resets state conditionally inside apply(): preserve pending flags
    # for true no-ops, but reset when system-column regeneration wraps the query.
    resets_query_state_after_apply: ClassVar[bool] = False

    catalog: "Catalog"

    def hash_inputs(self) -> str:
        return hashlib.sha256(b"regenerate_system_columns").hexdigest()

    def apply(
        self,
        query_generator: QueryGenerator,
        temp_tables: list[str],
        state: "QueryState",
        **kwargs,
    ) -> StepResult:
        query = query_generator.select()
        new_query = self.catalog.warehouse._regenerate_system_columns(
            query, keep_existing_columns=True
        )
        if new_query is not query:
            state.reset()

        return _keep_or_select_result(new_query)


@frozen
class SQLSelect(SQLClause):
    bounds_columns: ClassVar[bool] = True
    args: tuple[Function | ColumnElement, ...]
    implicit_sys: bool = False

    def hash_inputs(self) -> str:
        return hash_column_elements(self.args)

    def used_columns(self) -> set[str] | None:
        if not self.args:
            return None
        cols = _expr_columns(self.args)
        return cols - _SYS if cols is not None and self.implicit_sys else cols

    def _infer_sql_types(self, cols: dict[str, SQLType]) -> dict[str, SQLType]:
        return (
            _project_sql_cols(self.parse_cols(self.args), cols) if self.args else cols
        )

    def apply_sql_clause(self, query) -> Select:
        subquery = query.subquery()
        args = [
            subquery.c[str(c)]
            if isinstance(c, (str, C))
            else bind_to_subquery(c, subquery, preserve_type=True)
            for c in self.parse_cols(self.args)
        ]
        if not args:
            args = subquery.c

        return sqlalchemy.select(*args).select_from(subquery)


@frozen
class SQLSelectExcept(SQLClause):
    args: tuple[Function | ColumnElement, ...]

    def hash_inputs(self) -> str:
        return hash_column_elements(self.args)

    def used_columns(self) -> set[str] | None:
        excluded = _expr_columns(self.args)
        if excluded is None or any(c.lower().startswith("sys__") for c in excluded):
            return None
        return set()

    def _infer_sql_types(self, cols: dict[str, SQLType]) -> dict[str, SQLType]:
        excluded = {
            col.name if isinstance(col, C) else col
            for col in self.parse_cols(self.args)
            if isinstance(col, (str, C))
        }
        return {k: v for k, v in cols.items() if k not in excluded}

    def apply_sql_clause(self, query: Select) -> Select:
        subquery = query.subquery()
        args = [c for c in subquery.c if c.name not in set(self.parse_cols(self.args))]
        return sqlalchemy.select(*args).select_from(subquery)


@frozen
class SQLMutate(SQLClause):
    args: tuple[Label, ...]
    new_schema: SignalSchema

    def hash_inputs(self) -> str:
        return hash_column_elements(self.args)

    def used_columns(self) -> set[str] | None:
        return _expr_columns(self.args)

    def _infer_sql_types(self, cols: dict[str, SQLType]) -> dict[str, SQLType]:
        schema_cols = set(self.new_schema.db_signals())
        out = {k: v for k, v in cols.items() if k in schema_cols}
        for arg in self.args:
            if (st := _step_label_sql_type(arg, cols)) is not None:
                out[arg.name] = st
            else:
                out.pop(arg.name, None)
        return out

    def apply_sql_clause(self, query: Select) -> Select:
        original_subquery = query.subquery()
        to_mutate = {c.name for c in self.args}

        # Drop the original versions to avoid name collisions, exclude renamed
        # columns. Always keep system columns (sys__*) if they exist in original query
        by_db = self.new_schema.graph.by_db
        base_cols = [
            c
            for c in original_subquery.c
            if c.name not in to_mutate
            and (
                ((n := by_db.get(c.name)) is not None and n.is_leaf)
                or c.name.startswith("sys__")
            )
        ]

        mutated_cols = [
            bind_to_subquery(arg, original_subquery, preserve_type=True)
            for arg in self.args
        ]

        # Create intermediate subquery to properly handle window functions
        intermediate_query = sqlalchemy.select(*base_cols, *mutated_cols).select_from(
            original_subquery
        )
        intermediate_subquery = intermediate_query.subquery()

        return sqlalchemy.select(*intermediate_subquery.c).select_from(
            intermediate_subquery
        )


@frozen
class SQLFilter(SQLClause):
    expressions: tuple[Function | ColumnElement, ...]

    def hash_inputs(self) -> str:
        return hash_column_elements(self.expressions)

    def used_columns(self) -> set[str] | None:
        return _expr_columns(self.expressions)

    def __and__(self, other):
        expressions = self.parse_cols(self.expressions)
        return self.__class__(expressions + other)

    def apply_sql_clause(self, query: Select) -> Select:
        expressions = self.parse_cols(self.expressions)
        return query.filter(*_bind_shared_names(expressions, query))

    def requires_boundary(self, state: "QueryState") -> bool:
        # WHERE applied after GROUP BY / LIMIT / OFFSET / DISTINCT would filter
        # the underlying rows, not the materialized state output.
        return state.has_finalizing_clause

    def update_query_state(self, state: "QueryState") -> None:
        # filter does not finalize the output; state flags carry over unless a
        # boundary was emitted first, in which case QueryState is already reset.
        pass


@frozen
class SQLOrderBy(SQLClause):
    args: tuple[Function | ColumnElement, ...]
    replace: bool = False

    def hash_inputs(self) -> str:
        base = hash_column_elements(self.args)
        if self.replace:
            return hashlib.sha256(f"{base}:replace".encode()).hexdigest()
        return base

    def used_columns(self) -> set[str] | None:
        return _expr_columns(self.args)

    def apply_sql_clause(self, query: Select) -> Select:
        args = self.parse_cols(self.args)
        if self.replace:
            query = query.order_by(None)
        return query.order_by(*_bind_shared_names(args, query))

    def requires_boundary(self, state: "QueryState") -> bool:
        # Re-ordering after LIMIT/OFFSET/DISTINCT would change which rows are
        # kept (in DuckDB, ORDER BY inside SELECT DISTINCT ON picks the row).
        return state.limited or state.offset_applied or state.distinct

    def update_query_state(self, state: "QueryState") -> None:
        # order_by does not finalize the output; state flags carry over unless
        # a boundary was emitted first.
        pass


@frozen
class SQLLimit(SQLClause):
    n: int

    def hash_inputs(self) -> str:
        return hashlib.sha256(str(self.n).encode()).hexdigest()

    def used_columns(self) -> set[str]:
        return set()

    def apply_sql_clause(self, query: Select) -> Select:
        return query.limit(self.n)

    def requires_boundary(self, state: "QueryState") -> bool:
        # Stacked LIMITs must materialize first. (LIMIT after OFFSET combines
        # into a single ``LIMIT N OFFSET M`` clause, so no boundary needed.)
        return state.limited

    def update_query_state(self, state: "QueryState") -> None:
        state.limited = True


@frozen
class SQLOffset(SQLClause):
    offset: int

    def hash_inputs(self) -> str:
        return hashlib.sha256(str(self.offset).encode()).hexdigest()

    def used_columns(self) -> set[str]:
        return set()

    def apply_sql_clause(self, query: GenerativeSelect) -> GenerativeSelect:
        return query.offset(self.offset)

    def requires_boundary(self, state: "QueryState") -> bool:
        # Re-applying OFFSET requires materializing the previous offset.
        # (OFFSET after LIMIT combines into ``LIMIT N OFFSET M``, no boundary.)
        return state.offset_applied

    def update_query_state(self, state: "QueryState") -> None:
        state.offset_applied = True


@frozen
class SQLCount(SQLClause):
    bounds_columns: ClassVar[bool] = True

    def hash_inputs(self) -> str:
        return ""

    def used_columns(self) -> set[str]:
        return set()

    def apply_sql_clause(self, query):
        return sqlalchemy.select(f.count()).select_from(query.subquery())


@frozen
class SQLDistinct(SQLClause):
    args: tuple[ColumnElement, ...]
    dialect: str

    def hash_inputs(self) -> str:
        return hash_column_elements(self.args)

    def used_columns(self) -> set[str] | None:
        return _expr_columns(self.args) if self.args else None

    def apply_sql_clause(self, query):
        args = _bind_shared_names(self.args, query)
        if self.dialect == "clickhouse":
            return query.distinct(*args)
        if self.dialect == "duckdb":
            if not args:
                return query.distinct()
            cloned = query._clone()
            cloned._distinct_on = (
                *cloned._distinct_on,
                *(sqlalchemy.column(a) if isinstance(a, str) else a for a in args),
            )
            return cloned
        raise NotImplementedError(
            f"distinct() is not implemented for dialect {self.dialect!r}"
        )

    def requires_boundary(self, state: "QueryState") -> bool:
        # DISTINCT after GROUP BY / LIMIT / OFFSET should de-duplicate the
        # materialized rows, not the underlying ones. Re-distinct also needs
        # a boundary.
        return state.grouped or state.limited or state.offset_applied or state.distinct

    def update_query_state(self, state: "QueryState") -> None:
        state.distinct = True


@frozen
class SQLUnion(Step):
    queries: tuple["DatasetQuery", ...]
    from_storage: bool = False

    @property
    def query1(self) -> "DatasetQuery":
        return self.queries[0]

    @property
    def query2(self) -> "DatasetQuery":
        return self.queries[1]

    def hash_inputs(self) -> str:
        return hashlib.sha256(
            b"".join(bytes.fromhex(q.hash()) for q in self.queries)
        ).hexdigest()

    def _infer_sql_types(self, cols: dict[str, SQLType]) -> dict[str, SQLType]:
        return self.query1.infer_sql_types()

    def collect_delta_sources(
        self,
    ) -> list["DatasetQuery"]:
        return [src for q in self.queries for src in q.delta_sources()]

    @property
    def sub_queries(self) -> list["DatasetQuery"]:
        return list(self.queries)

    def replace_sources(
        self,
        replacements: dict[int, "DatasetQuery"],
    ) -> "Step":
        return attrs.evolve(
            self,
            queries=tuple(q.replace_sources(replacements) for q in self.queries),
        )

    def apply(
        self,
        query_generator: QueryGenerator,
        temp_tables: list[str],
        state: "QueryState",
        **kwargs,
    ) -> StepResult:
        subqueries = [
            _apply_child_query(dq, temp_tables).subquery() for dq in self.queries
        ]
        col_lists = [_drop_system_columns(sq.columns) for sq in subqueries]
        base_cols = col_lists[0]
        aligned = [base_cols]
        for branch_cols in col_lists[1:]:
            base_cols, ordered_branch = _order_columns(base_cols, branch_cols)
            aligned.append(ordered_branch)
        aligned[0] = base_cols

        def q(*columns):
            selected_names = [c.name for c in columns]
            selected_set = set(selected_names)
            branch_selects = [
                sqlalchemy.select(*(c for c in cols if c.name in selected_set))
                for cols in aligned
            ]
            # Chunk large unions into groups of <= 250 branches so SQLite's
            # SQLITE_MAX_COMPOUND_SELECT (500) is never exceeded at O(1) depth.
            max_terms = 250
            if len(branch_selects) <= max_terms:
                union_query = sqlalchemy.union_all(*branch_selects)
            else:
                chunks = [
                    sqlalchemy.union_all(*branch_selects[i : i + max_terms]).cte()
                    for i in range(0, len(branch_selects), max_terms)
                ]
                union_query = sqlalchemy.union_all(
                    *(
                        sqlalchemy.select(*(cte.c[name] for name in selected_names))
                        for cte in chunks
                    )
                )

            union_cte = union_query.cte()
            select_cols = [union_cte.c[name] for name in selected_names]
            return sqlalchemy.select(*select_cols)

        deps: set[DatasetDependencyType] = set()
        for dq in self.queries:
            deps.update(dq.dependencies)
        return step_result(
            q,
            aligned[0],
            dependencies=deps,
        )


def _has_nondeterministic_query(query: Select) -> bool:
    for elem in iter_expr_nodes(query):
        if isinstance(elem, Select) and (
            elem._limit_clause is not None or elem._offset_clause is not None
        ):
            return True
        if isinstance(elem, sa.sql.functions.FunctionElement):
            name = (getattr(elem, "name", None) or "").lower()
            if name.startswith("rand") or name in {
                "any_value",
                "current_timestamp",
                "generateuuidv4",
                "now",
                "uuid",
            }:
                return True
        if isinstance(elem, TextClause):
            return True
    return False


def _as_nullable_scalar(column: Any) -> Any:
    """Re-type a join column nullable so an outer-join NULL survives instead of
    coercing to the type default. This applies to a model's leaves too: an
    unmatched row's leaves then read back NULL, so the model hydrates as None
    (via the all-values-None fallback) rather than a default-filled instance."""
    col_type = getattr(column, "type", None)
    if not isinstance(col_type, SQLType) or getattr(col_type, "dc_nullable", False):
        return column
    try:
        py_type = col_type.python_type
    except NotImplementedError:
        return column
    if py_type not in NULLABLE_SCALARS:
        return column
    nullable_type = SQLType.as_nullable(col_type)
    return sqlalchemy.type_coerce(column, nullable_type).label(column.name)


@frozen
class SQLJoin(Step):
    catalog: "Catalog"
    query1: "DatasetQuery"
    query2: "DatasetQuery"
    predicates: JoinPredicateType | tuple[JoinPredicateType, ...]
    inner: bool
    full: bool
    rname: str
    left_tags: tuple[tuple[str, str], ...] = ()
    right_tags: tuple[tuple[str, str], ...] = ()
    # None selects the SQL naming convention for joins without a schema plan.
    right_renames: tuple[tuple[str, str], ...] | None = None
    validation: MergeValidation | None = None

    def hash_inputs(self) -> str:
        predicates = (
            ensure_sequence(self.predicates) if self.predicates is not None else []
        )

        parts = [
            bytes.fromhex(self.query1.hash()),
            bytes.fromhex(self.query2.hash()),
            bytes.fromhex(hash_column_elements(predicates)),
            str(self.inner).encode(),
            str(self.full).encode(),
            self.rname.encode("utf-8"),
            repr(self.left_tags).encode("utf-8"),
            repr(self.right_tags).encode("utf-8"),
        ]
        if self.right_renames is not None:
            parts.append(repr(self.right_renames).encode())
        if self.full and (version := self.catalog.warehouse.FULL_JOIN_VERSION):
            parts.append(f"full_join_v{version}".encode())
        if self.validation is not None:
            parts.append(self.validation.mode.encode("utf-8"))

        return hashlib.sha256(b"".join(parts)).hexdigest()

    def collect_delta_sources(
        self,
    ) -> list["DatasetQuery"]:
        return [*self.query1.delta_sources(), *self.query2.delta_sources()]

    @property
    def sub_queries(self) -> list["DatasetQuery"]:
        return [self.query1, self.query2]

    def replace_sources(
        self,
        replacements: dict[int, "DatasetQuery"],
    ) -> "Step":
        return attrs.evolve(
            self,
            query1=self.query1.replace_sources(replacements),
            query2=self.query2.replace_sources(replacements),
        )

    @property
    def reads_sub_query_sys(self) -> bool:
        predicates = ensure_sequence(self.predicates)
        on = [p for p in predicates if isinstance(p, (str, ColumnElement))]
        return _names_sys(_expr_columns(on))

    def _infer_sql_types(self, cols: dict[str, SQLType]) -> dict[str, SQLType]:
        if self.right_renames is None:
            return {}
        joined = self.query1.infer_sql_types()
        right_cols = self.query2.infer_sql_types()
        renames = dict(self.right_renames)
        for k, v in right_cols.items():
            if (target := renames.get(k)) is not None:
                joined[target] = v
        for tc, _ in (*self.left_tags, *self.right_tags):
            joined[tc] = SQLType.as_nullable(String())
        return joined

    def get_query(
        self,
        dq: "DatasetQuery",
        temp_tables: list[str],
        tags: tuple[tuple[str, str], ...] = (),
        materialize: bool = False,
    ) -> sa.Subquery:
        query = _apply_child_query(dq, temp_tables)
        if tags:
            tag_type = SQLType.as_nullable(String())
            query = query.add_columns(
                *(
                    sqlalchemy.type_coerce(sa.literal(tag), tag_type).label(col)
                    for col, tag in tags
                )
            )

        if not (
            (materialize and _has_nondeterministic_query(query))
            or any(isinstance(step, (SQLJoin, SQLUnion)) for step in dq.steps)
        ):
            return query.subquery(dq.table.name)

        warehouse = self.catalog.warehouse
        subq_cols = list(query.subquery().columns)
        sys_cols = (
            {c.name for c in warehouse.dataset_row_cls.sys_columns()}
            if materialize
            else set()
        )
        columns = [
            c if isinstance(c, Column) else Column(c.name, c.type)
            for c in subq_cols
            if c.name not in sys_cols
        ]
        orig_sys_id_col: str | None = None
        sys_id_col = (
            next((c for c in subq_cols if c.name == "sys__id"), None)
            if materialize
            else None
        )
        if sys_id_col is not None:
            orig_sys_id_col = unique_name(
                "__dc_sys_id", {c.name.lower() for c in subq_cols}
            )
            columns.append(Column(orig_sys_id_col, sys_id_col.type))
            query = query.add_columns(
                query.selected_columns["sys__id"].label(orig_sys_id_col)
            )
        temp_name = warehouse.temp_table_name()
        temp_tables.append(temp_name)
        table = warehouse.create_dataset_rows_table(temp_name, columns=columns)
        warehouse.insert_into(table, query)
        if orig_sys_id_col is not None:
            projected = [
                table.c[orig_sys_id_col].label("sys__id") if c.name == "sys__id" else c
                for c in table.c
                if c.name != orig_sys_id_col
            ]
            return sa.select(*projected).select_from(table).subquery(dq.table.name)
        return table.select().subquery(dq.table.name)

    def bind_and_validate_expression(
        self,
        exp: ColumnElement,
        q1: sa.Subquery | None,
        q2: sa.Subquery | None,
    ) -> ColumnElement:
        left_name = self.query1.table.name
        right_name = self.query2.table.name

        def replace(element):
            if not isinstance(element, ColumnClause):
                return None

            table = element.table
            if not isinstance(table, TableClause):
                raise TypeError(
                    "Join predicate contains a column without a supported table "
                    f"binding: {element.name}"
                )

            table_name = table.name

            if q1 is not None and table_name == left_name:
                bound_col = q1.c.get(element.name)
                if bound_col is None:
                    raise ValueError(
                        f"Column {element.name} was not found in left part of the join"
                    )
                return bound_col

            if q2 is not None and table_name == right_name:
                bound_col = q2.c.get(element.name)
                if bound_col is None:
                    raise ValueError(
                        f"Column {element.name} was not found in right part of the join"
                    )
                return bound_col

            raise ValueError(
                f"Column {element.name} was not found in left or right part of the join"
            )

        bound = map_sa_expr(exp, replace)
        assert isinstance(bound, ColumnElement)
        return bound

    def _map_right_columns(
        self, left_columns: list[ColumnElement], right_columns: list[ColumnElement]
    ) -> list[ColumnElement]:
        if self.right_renames is None:
            paths = [c.name.partition(DEFAULT_DELIMITER) for c in right_columns]
            roots = merge_root_mapping(
                (c.name.partition(DEFAULT_DELIMITER)[0] for c in left_columns),
                (root for root, _, _ in paths),
                self.rname,
            )
            renames = {
                root + sep + tail: roots[root] + sep + tail for root, sep, tail in paths
            }
        else:
            renames = dict(self.right_renames)

        mapped = []
        for col in right_columns:
            # A column outside the plan is not a right signal (e.g. one left
            # in SQL by a projection), so the merged schema can't read it.
            if (target := renames.get(col.name)) is None:
                continue
            if not self.inner:
                col = _as_nullable_scalar(col)
            mapped.append(col if target == col.name else col.label(target))
        return mapped

    def apply(
        self,
        query_generator: QueryGenerator,
        temp_tables: list[str],
        state: "QueryState",
        **kwargs,
    ) -> StepResult:
        if self.validation is not None:
            q1, q2 = self.validation.prepare_sides(self, temp_tables)
        else:
            q1 = self.get_query(self.query1, temp_tables, self.left_tags)
            q2 = self.get_query(self.query2, temp_tables, self.right_tags)

        q1_columns = _drop_system_columns(q1.c)
        right_columns = _drop_system_columns(q2.c)
        q2_columns = self._map_right_columns(q1_columns, right_columns)
        if self.full:
            q1_columns = [_as_nullable_scalar(c) for c in q1_columns]

        res_columns = q1_columns + q2_columns
        predicates = (
            (self.predicates,)
            if not isinstance(self.predicates, tuple)
            else self.predicates
        )

        def bind_same_name_predicate(column_name: str) -> ColumnElement:
            left_col = q1.c.get(column_name)
            right_col = q2.c.get(column_name)

            if left_col is None and right_col is None:
                raise ValueError(
                    f"Column {column_name} was not found in left or right part "
                    "of the join"
                )
            if left_col is None:
                raise ValueError(
                    f"Column {column_name} was not found in left part of the join"
                )
            if right_col is None:
                raise ValueError(
                    f"Column {column_name} was not found in right part of the join"
                )

            return left_col == right_col

        expressions = []
        for p in predicates:
            if isinstance(p, ColumnClause):
                expressions.append(bind_same_name_predicate(p.name))
            elif isinstance(p, str):
                expressions.append(bind_same_name_predicate(p))
            elif isinstance(p, ColumnElement):
                expressions.append(self.bind_and_validate_expression(p, q1, q2))
            else:
                raise TypeError(f"Unsupported predicate {p} for join expression")

        if not expressions:
            raise ValueError("Missing predicates")

        join_expression = sqlalchemy.and_(*expressions)

        def q(*columns):
            return self.catalog.warehouse.join(
                q1,
                q2,
                join_expression,
                inner=self.inner,
                full=self.full,
                columns=columns,
            )

        return step_result(
            q,
            res_columns,
            dependencies=self.query1.dependencies | self.query2.dependencies,
        )


@frozen
class SQLGroupBy(SQLClause):
    bounds_columns: ClassVar[bool] = True
    cols: Sequence[str | Function | ColumnElement]
    group_by: Sequence[str | Function | ColumnElement]

    def hash_inputs(self) -> str:
        return hashlib.sha256(
            bytes.fromhex(
                hash_column_elements(self.cols) + hash_column_elements(self.group_by)
            )
        ).hexdigest()

    def used_columns(self) -> set[str] | None:
        return _expr_columns((*self.cols, *self.group_by))

    def _infer_sql_types(self, cols: dict[str, SQLType]) -> dict[str, SQLType]:
        return _project_sql_cols((*self.group_by, *self.cols), cols)

    def apply_sql_clause(self, query) -> Select:
        if not self.cols:
            raise ValueError("No columns to select")

        subquery = query.subquery()

        group_by = [
            subquery.c[c]
            if isinstance(c, str)
            else bind_to_subquery(
                c.get_column() if isinstance(c, Function) else c, subquery
            )
            for c in self.group_by
        ]

        # DuckDB needs a key to be the same object in SELECT and GROUP BY.
        cols_dict: dict[str, Any] = {c.name: c for c in group_by}
        for c in self.cols:
            if isinstance(c, Function):
                key = c.name
                value = c.get_column()
            elif isinstance(c, (str, C)):
                key = c.name if isinstance(c, C) else str(c)  # str() quotes names
                value = subquery.c[key]
            else:
                key = c.name
                value = bind_to_subquery(c, subquery)
            cols_dict.setdefault(key, value)

        unique_cols = cols_dict.values()

        return sqlalchemy.select(*unique_cols).select_from(subquery).group_by(*group_by)

    def update_query_state(self, state: "QueryState") -> None:
        # SQLGroupBy.apply_sql_clause() selects from query.subquery(), so any
        # prior finalized output is already folded into that inner selectable.
        state.reset()
        state.grouped = True


def _order_columns(
    left_columns: Iterable[ColumnElement], right_columns: Iterable[ColumnElement]
) -> list[list[ColumnElement]]:
    left_names = [c.name for c in left_columns]
    right_names = [c.name for c in right_columns]

    # validate
    if sorted(left_names) != sorted(right_names):
        left_names_set = set(left_names)
        right_names_set = set(right_names)
        raise UnionSchemaMismatchError.from_column_sets(
            left_names_set - right_names_set,
            right_names_set - left_names_set,
        )

    # Order columns to match left_names order
    column_dicts = [
        {c.name: c for c in columns} for columns in [left_columns, right_columns]
    ]

    return [[d[n] for n in left_names] for d in column_dicts]


def _drop_system_columns(columns: Iterable[ColumnElement]) -> list[ColumnElement]:
    return [c for c in columns if not c.name.startswith("sys__")]


@attrs.define
class ResultIter:
    _row_iter: Iterable[Any]
    columns: list[str]

    def __iter__(self):
        yield from self._row_iter

    def close(self) -> None:
        if hasattr(self._row_iter, "close"):
            self._row_iter.close()  # type: ignore[attr-defined]


def _expr_columns(exprs: Iterable[Any]) -> set[str] | None:
    names: set[str] = set()
    for expr in exprs:
        if isinstance(expr, str):
            names.add(expr)
            continue
        if isinstance(expr, Function):
            expr = expr.get_column()
        count_star: set[int] = set()
        for elem in iter_expr_nodes(expr):
            if isinstance(elem, sa_count):
                # count(*) names no column.
                count_star.update(
                    id(c)
                    for c in elem.clauses
                    if isinstance(c, ColumnClause) and c.is_literal and c.name == "*"
                )
            # Safety guard: raw SQL text or literal clauses may reference any column.
            if isinstance(elem, TextClause):
                return None
            if isinstance(elem, ColumnClause):
                if id(elem) in count_star:
                    continue
                if elem.is_literal:
                    return None
                names.add(elem.name)
            elif isinstance(name := getattr(elem, "element", None), str):
                # Window partition_by / order_by specs wrap the column name in .element.
                names.add(name)
    return names


def _step_label_sql_type(expr: Any, cols: Mapping[str, SQLType]) -> SQLType | None:
    if (st := Step._to_sql_type(getattr(expr, "type", None))) is not None:
        return st
    if isinstance(elem := getattr(expr, "element", None), C) and elem.name in cols:
        return cols[elem.name]
    return None


def _project_sql_cols(exprs: Any, cols: Mapping[str, SQLType]) -> dict[str, SQLType]:
    out: dict[str, SQLType] = {}
    for col in exprs:
        if isinstance(col, (str, C)):
            name = col.name if isinstance(col, C) else col
            if name in cols:
                out[name] = cols[name]
        elif isinstance(col_name := getattr(col, "name", None), str):
            inner = col.get_column() if hasattr(col, "get_column") else col
            if (st := _step_label_sql_type(inner, cols)) is not None:
                out[col_name] = st
    return out


class DatasetQuery:
    def __init__(
        self,
        name: str | None = None,
        version: str | None = None,
        project_name: str | None = None,
        namespace_name: str | None = None,
        catalog: "Catalog | None" = None,
        session: Session | None = None,
        in_memory: bool = False,
        update: bool = False,
        include_incomplete: bool = False,
        steps: Sequence[Step] = (),
        checkpoints_enabled: bool = True,
        dataset: "DatasetRecord | None" = None,
    ) -> None:
        self.session = Session.get(session, catalog=catalog, in_memory=in_memory)
        if catalog is not None and catalog is not self.session.catalog:
            self.session = self.session._with_catalog(catalog)
        self.catalog = self.session.catalog
        self.steps: list[Step] = list(steps)
        self._chunk_index: int | None = None
        self._chunk_total: int | None = None
        self.temp_table_names: list[str] = []
        self.dependencies: set[DatasetDependencyType] = set()
        self.table = self.get_table()
        self.starting_step: QueryStep | None = None
        self.delta_spec: DeltaSpec | None = None
        self.name: str | None = None
        self.version: str | None = None
        self._explicit_version: bool = bool(version)
        self.feature_schema: dict | None = None
        self.column_types: dict[str, Any] | None = None
        self.before_steps: list[Callable] = []
        self.listing_fn: Callable | None = None
        self.require_complete_listing = False
        self.update = update
        self.checkpoints_enabled = checkpoints_enabled
        self.ext_settings: dict[str, Any] = {}  # chain settings for external reads

        self.list_ds_name: str | None = None
        self.listing_ds: dict[str, DatasetRecord] = {}  # by name, shared with clones
        self.listing_keep: RowFilter | None = None  # of the filtered listing read
        self.dialect = self.catalog.warehouse.dialect

        if name is None:
            if dataset is not None:
                raise ValueError("Cannot pass 'dataset' without 'name'")
            return

        self._init_rooted_query(
            name,
            version=version,
            project_name=project_name,
            namespace_name=namespace_name,
            update=update,
            include_incomplete=include_incomplete,
            dataset=dataset,
        )

    def _init_rooted_query(
        self,
        name: str,
        version: str | None = None,
        project_name: str | None = None,
        namespace_name: str | None = None,
        update: bool = False,
        include_incomplete: bool = False,
        dataset: "DatasetRecord | None" = None,
    ) -> None:
        self.name = name
        if version:
            self.version = version

        if namespace_name is None:
            namespace_name = self.catalog.metastore.default_namespace_name
        if project_name is None:
            project_name = self.catalog.metastore.default_project_name

        if dataset is not None:
            self._set_starting_step(dataset)
        elif is_listing_dataset(name) and not version:
            # not setting query step yet as listing dataset might not exist at
            # this point
            self.list_ds_name = name
        else:
            self._set_starting_step(
                self.catalog.get_dataset_with_remote_fallback(
                    name,
                    namespace_name=namespace_name,
                    project_name=project_name,
                    version=version,
                    pull_dataset=True,
                    update=update,
                    include_incomplete=include_incomplete,
                )
            )

    def _set_starting_step(self, ds: "DatasetRecord") -> None:
        if not self.version:
            self.version = ds.latest_version

        self.starting_step = QueryStep(self.catalog, ds, self.version)

        # at this point we know our starting dataset so setting up schemas
        version = ds.get_version(self.version)
        self.feature_schema = version.feature_schema
        self.column_types = copy(version.schema or ds.schema)
        self.column_types.pop("sys__id", None)
        if version.is_external:
            self.column_types.pop("sys__rand", None)
        self.project = ds.project

    @property
    def _starting_step_hash(self) -> str:
        if self.starting_step:
            return self.starting_step.hash()
        if self.list_ds_name:
            raise RuntimeError(
                "Cannot compute hash: listing not resolved. "
                "Call resolve_listing() first."
            )
        return ""

    def __iter__(self):
        return iter(self.db_results())

    def __or__(self, other):
        return self.union(other)

    def hash(self) -> str:
        """
        Calculates hash of this class taking into account hash of starting step
        and hashes of each following steps. Ordering is important.
        """
        hasher = hashlib.sha256()

        hasher.update(self._starting_step_hash.encode("utf-8"))
        if self.delta_spec is not None:
            pin = ":pinned" if self._explicit_version else ""
            hasher.update(f"{self.delta_spec.hash()}{pin}".encode())

        for step in self.steps:
            hasher.update(step.hash().encode("utf-8"))

        return hasher.hexdigest()

    @staticmethod
    def get_table() -> "TableClause":
        table_name = "".join(secrets.choice(string.ascii_letters) for _ in range(16))
        return sqlalchemy.table(table_name)

    @property
    def attached(self) -> bool:
        """
        DatasetQuery is considered "attached" to underlying dataset if it represents
        it completely. If this is the case, name and version of underlying dataset
        will be defined.
        DatasetQuery instance can become attached in two scenarios:
            1. ds = DatasetQuery(name="dogs", version="1.0.0") -> ds is attached to dogs
            2. ds = ds.save("dogs", version="1.0.0") -> ds is attached to dogs dataset
        It can move to detached state if filter or similar methods are called on it,
        as then it no longer 100% represents underlying datasets.
        """
        return self.name is not None and self.version is not None

    def c(self, column: C | str) -> "ColumnClause[Any]":
        col: sqlalchemy.ColumnClause = (
            sqlalchemy.column(column)
            if isinstance(column, str)
            else sqlalchemy.column(column.name, column.type)
        )
        col.table = self.table
        return col

    def set_listing_fn(self, fn: Callable) -> None:
        """Setting listing function to be run if needed"""
        self.listing_fn = fn

    def resolve_listing(self) -> None:
        """Runs listing pre-step if needed"""
        resolve_query_listings(self, recursive=False)

    def resolve_all_listings(self, narrow: bool = False) -> None:
        """Resolve query leaves once per snapshot before compiling their SQL."""
        resolve_query_listings(self, narrow=narrow)

    def _check_complete_listing(self) -> None:
        if self.require_complete_listing and self.starting_step is not None:
            version = self.starting_step.dataset.get_version(
                self.starting_step.dataset_version
            )
            if not (version.content_hash or "").endswith(VERSIONS_COMPLETE):
                raise ValueError(
                    "Saved listing has no verified version history; use update=True "
                    "with versions='all' to refresh it"
                )

    def _read_listing(self, dataset: "DatasetRecord", keep: "RowFilter | None") -> None:
        self.listing_ds[dataset.name] = dataset
        self.listing_keep = keep
        self.version = None  # a listing is read at its latest version
        self._set_starting_step(dataset)
        self._check_complete_listing()

    def _apply_chunk_steps(
        self, query: "DatasetQuery", *, _use_env_chunk: bool
    ) -> None:
        index = (
            os.getenv("DATACHAIN_QUERY_CHUNK_INDEX", self._chunk_index)
            if _use_env_chunk
            else self._chunk_index
        )
        total = (
            os.getenv("DATACHAIN_QUERY_CHUNK_TOTAL", self._chunk_total)
            if _use_env_chunk
            else self._chunk_total
        )
        if index is None or total is None:
            return
        index, total = int(index), int(total)  # os.getenv returns str
        if not (0 <= index < total):
            raise ValueError("chunk index must be between 0 and total")

        for i in range(len(query.steps) - 1, -1, -1):
            chunked = query.steps[i].with_chunk(index, total)
            if chunked is not None:
                suffix = query.steps[i + 1 :]
                rand_idx = self._first_random_order_idx(suffix)
                last_lim = max(
                    (
                        j
                        for j, s in enumerate(suffix[:rand_idx])
                        if isinstance(s, (SQLLimit, SQLOffset))
                    ),
                    default=-1,
                )
                if last_lim >= 0:
                    from .sample import SQLChunk

                    split = i + 2 + last_lim
                    tail = self._chunk_limit(query.steps[split:], index, total)
                    query.steps = [
                        *query.steps[:split],
                        SQLChunk(index, total),
                        *tail,
                    ]
                else:
                    suffix = self._chunk_limit(suffix, index, total)
                    query.steps = [*query.steps[:i], chunked, *suffix]
                return

        rand_idx = self._first_random_order_idx(query.steps)
        prior_lim = max(
            (
                j
                for j, s in enumerate(
                    query.steps[: min(rand_idx, len(query.steps) - 1)]
                )
                if isinstance(s, (SQLLimit, SQLOffset))
            ),
            default=-1,
        )
        if prior_lim >= 0:
            from .sample import SQLChunk

            split = prior_lim + 1
            if split < len(query.steps) and isinstance(query.steps[split], SQLOffset):
                split += 1
            suffix = self._chunk_limit(query.steps[split:], index, total)
            query.steps = [*query.steps[:split], SQLChunk(index, total), *suffix]
        else:
            # Respect limit in chunks
            query.steps = self._chunk_limit(query.steps, index, total)
            # Prepend the chunk filter to the step chain without merging into
            # a trailing SQLFilter (which may reference post-sample/map cols).
            query.steps.insert(0, SQLFilter((C.sys__rand % total == index,)))

    def apply_steps(
        self,
        temp_tables: list[str] | None = None,
        *,
        uses_sys: bool = False,
        _use_env_chunk: bool = True,
        resolved: bool = False,
    ) -> QueryGenerator:
        """
        Apply the steps in the query and return the resulting
        sqlalchemy.SelectBase. ``resolved`` is for a sub-query: the query that
        reads it resolves its listings, which the steps above it can narrow.
        """
        if temp_tables is None:
            temp_tables = self.temp_table_names
        if not resolved:
            self.resolve_all_listings(narrow=not uses_sys)
        self.dependencies = set()  # of this run: the sources read can change

        hasher = hashlib.sha256()
        hasher.update(self._starting_step_hash.encode("utf-8"))
        if self.delta_spec is not None:
            pin = ":pinned" if self._explicit_version else ""
            hasher.update(f"{self.delta_spec.hash()}{pin}".encode())

        query = self.clone()
        self._apply_chunk_steps(query, _use_env_chunk=_use_env_chunk)

        external_reader: RowGenerator | None = None
        if query.starting_step is not None:
            if query.starting_step.is_external:
                result, external_reader = query.starting_step.apply_external(
                    temp_tables, self.session, self.ext_settings
                )
                query.steps.insert(0, external_reader)
            else:
                result = query.starting_step.apply()
            self.dependencies.update(result.dependencies)
        elif query.steps:

            def q(*columns):
                return sqlalchemy.select(*columns)

            result = step_result(q, ())
        else:
            raise RuntimeError("DatasetQuery has no starting dataset or steps")

        _hash = hasher.hexdigest()
        # Stage flags reset at the start of every apply_steps run; they only
        # describe the in-flight query under construction here.
        state = QueryState(self.catalog.warehouse)
        try:
            for i, step in enumerate(query.steps):
                is_external_reader = step is external_reader
                step_checkpoints = self.checkpoints_enabled and not is_external_reader
                hash_input = _hash
                later_steps = query.steps[i + 1 :]
                step = narrow_step(step, later_steps, table=self.table)
                if is_external_reader:
                    assert isinstance(step, RowGenerator)
                    scan_hash: str = cast("Any", step.udf.inner).external_scan_hash()
                    hasher.update(scan_hash.encode("utf-8"))
                else:
                    hasher.update(step.hash().encode("utf-8"))
                _hash = hasher.hexdigest()
                hash_output = _hash

                native_res = (
                    None
                    if is_external_reader
                    else step.try_native_apply(
                        result,
                        later_steps,
                        query=self,
                        temp_tables=temp_tables,
                        sys_observable=uses_sys or resolved,
                    )
                )

                result = native_res or step.apply(
                    result.query_generator,
                    temp_tables,
                    state,
                    hash_input=hash_input,
                    hash_output=hash_output,
                    checkpoints_enabled=step_checkpoints,
                )
                self.dependencies.update(result.dependencies)
                if native_res is not None or step.resets_query_state_after_apply:
                    state.reset()
        finally:
            if temp_tables:
                self.session._temp_table_names.update(temp_tables)

        return result.query_generator

    @staticmethod
    def _first_random_order_idx(steps: Sequence["Step"]) -> int:
        for idx, step in enumerate(steps):
            if isinstance(step, SQLOrderBy) and any(
                isinstance(arg, rand) for arg in step.args
            ):
                return idx
        return len(steps)

    @classmethod
    def _chunk_limit(cls, steps: list["Step"], index: int, total: int) -> list["Step"]:
        if not steps:
            return steps
        if isinstance(steps[-1], SQLLimit):
            lim_idx = len(steps) - 1
        else:
            rand_idx = cls._first_random_order_idx(steps)
            lim_idx = max(
                (
                    j
                    for j in range(rand_idx + 1, len(steps))
                    if isinstance(steps[j], SQLLimit)
                ),
                default=-1,
            )
        if lim_idx >= 0:
            step = steps[lim_idx]
            if isinstance(step, SQLLimit) and step.n > 0:
                chunk_n = step.n // total + (1 if index < step.n % total else 0)
                return [*steps[:lim_idx], SQLLimit(chunk_n), *steps[lim_idx + 1 :]]
        return steps

    def cleanup(self) -> None:
        """Cleanup any temporary tables."""
        if not self.temp_table_names:
            # Nothing to clean up.
            return
        # This is needed to always use a new connection with all metastore and warehouse
        # implementations, as errors may close or render unusable the existing
        # connections.
        assert len(self.temp_table_names) == len(set(self.temp_table_names))
        with self.catalog.metastore.clone(use_new_connection=True) as metastore:
            metastore.cleanup_tables(self.temp_table_names)
        with self.catalog.warehouse.clone(use_new_connection=True) as warehouse:
            warehouse.cleanup_tables(self.temp_table_names)
        self.session._temp_table_names.difference_update(self.temp_table_names)
        self.temp_table_names = []

    def db_results(self, row_factory=None, **kwargs):
        kwargs.setdefault("uses_sys", True)
        with self.as_iterable(**kwargs) as result:
            if row_factory:
                cols = result.columns
                return [row_factory(cols, r) for r in result]
            return list(result)

    def to_db_records(self) -> list[dict[str, Any]]:
        return self.db_results(lambda cols, row: dict(zip(cols, row, strict=False)))

    @contextlib.contextmanager
    def as_iterable(self, *, uses_sys: bool = False, **kwargs) -> Iterator[ResultIter]:
        result: ResultIter | None = None
        try:
            query = self.apply_steps(uses_sys=uses_sys).select()
            selected_columns = [c.name for c in query.selected_columns]
            result = ResultIter(
                self.catalog.warehouse.dataset_rows_select(query, **kwargs),
                selected_columns,
            )
            yield result
        finally:
            if result is not None:
                result.close()
            self.cleanup()

    def _exec_single_pass(
        self, reader: Callable[[Select], Any], *, uses_sys: bool = False
    ) -> Any:
        from datachain.query.parquet import run_with_single_pass

        def _exec(qg: QueryGenerator, run_copy: Any) -> Any:
            query = qg.select()
            return (
                run_copy(lambda: reader(query))
                if run_copy is not None
                else reader(query)
            )

        try:
            return run_with_single_pass(self, _exec, save=False, uses_sys=uses_sys)
        finally:
            self.cleanup()

    def as_arrow_table(self, *, uses_sys: bool = False) -> "pa.Table | None":
        if not self.catalog.warehouse.supports_arrow_export:
            return None
        return self._exec_single_pass(
            self.catalog.warehouse.dataset_rows_arrow, uses_sys=uses_sys
        )

    def sample(self, n) -> "Self":
        """
        Return a random sample from the dataset.

        Args:
            n (int): Number of samples to draw.

        NOTE: Sampled are not deterministic, and streamed/paginated queries or
        multiple workers will draw samples with replacement.
        """
        query = self.clone(new_table=False)
        replace = any(isinstance(s, SQLOrderBy) for s in query.steps)
        query.steps.append(SQLOrderBy((rand(),), replace=replace))

        return query.limit(n)

    @detach
    def deterministic_sample(
        self,
        *,
        seed: int,
        is_frac: bool,
        target: float | tuple[tuple[tuple[Any, ...], float], ...],
        by_cols: tuple[str, ...] = (),
        strata_cols: tuple[str, ...] = (),
        prob_col: str | None = None,
    ) -> "Self":
        from .sample import SQLSample

        query = self.clone()
        materialize = bool(by_cols and set(strata_cols) - set(by_cols) and self.steps)
        query.steps.append(
            SQLSample(
                seed=seed,
                is_frac=is_frac,
                target=target,
                by_cols=by_cols,
                strata_cols=strata_cols,
                prob_col=prob_col,
                materialize=materialize,
            )
        )
        return query

    @detach
    def split(
        self,
        *,
        seed: int,
        cum_weights: tuple[float, ...],
        by_cols: tuple[str, ...] = (),
        strata_cols: tuple[str, ...] = (),
        exact: bool = False,
        split_index: int | None = None,
        split_col: str | None = None,
        labels: tuple[int, ...] | tuple[str, ...] | None = None,
    ) -> "Self":
        from .sample import SQLSplit

        query = self.clone()
        materialize = bool(by_cols and set(strata_cols) - set(by_cols) and self.steps)
        query.steps.append(
            SQLSplit(
                seed=seed,
                cum_weights=cum_weights,
                by_cols=by_cols,
                strata_cols=strata_cols,
                exact=exact,
                split_index=split_index,
                split_col=split_col,
                labels=labels,
                materialize=materialize,
            )
        )
        return query

    def clone(self, new_table=True) -> "Self":
        obj = copy(self)
        obj.steps = self.steps.copy()
        if new_table:
            obj.table = self.get_table()
        obj.dependencies = set()
        obj.temp_table_names = []
        return obj

    def delta_sources(self) -> list["DatasetQuery"]:
        sources: list[DatasetQuery] = []
        for step in self.steps:
            sources.extend(step.collect_delta_sources())

        if self.delta_spec is not None:
            sources.append(self)

        return list({id(source): source for source in sources}.values())

    def replace_sources(self, replacements: dict[int, "DatasetQuery"]) -> "Self":
        replacement = replacements.get(id(self))
        rewritten = (replacement if replacement is not None else self).clone(
            new_table=False
        )
        rewritten.table = self.table
        steps = rewritten.steps.copy() if replacement is not None else []
        steps.extend(step.replace_sources(replacements) for step in self.steps)
        rewritten.steps = steps
        return cast("Self", rewritten)

    def infer_sql_types(
        self, allowed_cols: AbstractSet[str] | None = None
    ) -> dict[str, SQLType]:
        """Collect known physical ``SQLType``s produced without executing."""
        cols: dict[str, SQLType] = {}
        if (start := self.starting_step) is not None:
            version = start.dataset.get_version(start.dataset_version)
            for k, v in (version.schema or {}).items():
                if (st := Step._to_sql_type(v)) is not None:
                    cols[k] = st
        for step in self.steps:
            cols = step._infer_sql_types(cols)
        if allowed_cols is not None:
            return {k: v for k, v in cols.items() if k in allowed_cols}
        return cols

    @detach
    def select(self, *args, implicit_sys: bool = False, **kwargs) -> "Self":
        """
        Select the given columns or expressions using a subquery.

        If used with no arguments, this simply creates a subquery and
        select all columns from it.

        Note that the `save` function expects default dataset columns to
        be present. This function is meant to be followed by a call to
        `results` if used to exclude any default columns.

        Example:
            >>> ds.select(C.name, C.size * 10).results()
            >>> ds.select(C.name, size10x=C.size * 10).order_by(C.size10x).results()
        """
        named_args = [v.label(k) for k, v in kwargs.items()]
        query = self.clone()
        query.steps.append(SQLSelect((*args, *named_args), implicit_sys=implicit_sys))
        return query

    @detach
    def ordered_select(self, *args, **kwargs) -> "Self":
        """
        Select the given columns or expressions using a subquery whilst
        maintaining query ordering (only applicable if last step was order_by).

        If used with no arguments, this simply creates a subquery and
        select all columns from it.

        Example:
            >>> ds.ordered_select(C.name, C.size * 10)
            >>> ds.ordered_select(C.name, size10x=C.size * 10)
        """
        named_args = [v.label(k) for k, v in kwargs.items()]
        query = self.clone()
        order_by = query.last_step if query.is_ordered else None
        query.steps.append(SQLSelect((*args, *named_args)))
        if order_by:
            query.steps.append(order_by)
        return query

    @detach
    def select_except(self, *args) -> "Self":
        """
        Exclude certain columns from this query using a subquery.

        Note that the `save` function expects default dataset columns to
        be present. This function is meant to be followed by a call to
        `results` if used to exclude any default columns.

        Example:
            >>> (
            ...     ds.mutate(size10x=C.size * 10)
            ...     .order_by(C.size10x)
            ...     .select_except(C.size10x)
            ...     .results()
            ... )
        """

        if not args:
            raise TypeError("select_except expected at least 1 argument, got 0")
        query_args = [c if isinstance(c, str) else c.name for c in args]
        query = self.clone()
        query.steps.append(SQLSelectExcept(query_args))  # type: ignore [arg-type]
        return query

    @detach
    def mutate(self, *args, new_schema, **kwargs) -> "Self":
        """
        Add new columns to this query.

        This function selects all existing columns from this query and
        adds in the new columns specified.

        Example:
            >>> ds.mutate(size10x=C.size * 10).order_by(C.size10x).results()
        """
        query_args = [v.label(k) for k, v in dict(args, **kwargs).items()]
        query = self.clone()
        query.steps.append(SQLMutate((*query_args,), new_schema))
        return query

    @detach
    def filter(self, *args) -> "Self":
        query = self.clone(new_table=False)
        steps = query.steps
        if steps and isinstance(steps[-1], SQLFilter):
            steps[-1] = steps[-1] & args
        else:
            steps.append(SQLFilter(args))
        return query

    @detach
    def order_by(self, *args) -> "Self":
        query = self.clone(new_table=False)
        query.steps.append(SQLOrderBy(args))
        return query

    @detach
    def limit(self, n: int) -> "Self":
        query = self.clone(new_table=False)
        if (
            query.steps
            and (last_step := query.last_step)
            and isinstance(last_step, SQLLimit)
        ):
            query.steps[-1] = SQLLimit(min(n, last_step.n))
        else:
            query.steps.append(SQLLimit(n))
        return query

    @detach
    def offset(self, offset: int) -> "Self":
        query = self.clone(new_table=False)
        query.steps.append(SQLOffset(offset))
        return query

    @detach
    def distinct(self, *args) -> "Self":
        query = self.clone()
        query.steps.append(
            SQLDistinct(args, dialect=self.catalog.warehouse.dialect.name)
        )
        return query

    def as_scalar(self) -> Any:
        def _read(query: Select) -> Any:
            with safe_closing(
                self.catalog.warehouse.dataset_rows_select(query)
            ) as rows:
                return next(iter(rows))[0]

        return self._exec_single_pass(_read)

    def count(self) -> int:
        if (
            self.starting_step is not None
            and self.starting_step.is_external
            and not self.steps
            and self.delta_spec is None
            and self._chunk_index is None
            and self._chunk_total is None
            and os.getenv("DATACHAIN_QUERY_CHUNK_INDEX") is None
            and os.getenv("DATACHAIN_QUERY_CHUNK_TOTAL") is None
            and (n := self.starting_step.external_count(self.session)) is not None
        ):
            self.dependencies.add(
                (self.starting_step.dataset, self.starting_step.dataset_version)
            )
            return n
        query = self.clone()
        query.steps.append(SQLCount())
        return query.as_scalar()

    def sum(self, col: ColumnElement) -> int:
        query = self.clone()
        query.steps.append(SQLSelect((f.sum(col),)))
        return query.as_scalar()

    def avg(self, col: ColumnElement) -> int:
        query = self.clone()
        query.steps.append(SQLSelect((f.avg(col),)))
        return query.as_scalar()

    def min(self, col: ColumnElement) -> int:
        query = self.clone()
        query.steps.append(SQLSelect((f.min(col),)))
        return query.as_scalar()

    def max(self, col: ColumnElement) -> int:
        query = self.clone()
        query.steps.append(SQLSelect((f.max(col),)))
        return query.as_scalar()

    @detach
    def group_by(
        self,
        cols: Sequence[ColumnElement],
        group_by: Sequence[ColumnElement],
    ) -> "Self":
        query = self.clone()
        query.steps.append(SQLGroupBy(cols, group_by))
        return query

    @detach
    def unnest(
        self,
        source_col: str,
        output_columns: "Sequence[UnnestColumnSpec]",
        *,
        drop_source: bool = True,
        index_col: tuple[str, Any] | None = None,
        keep_empty: bool = False,
    ) -> "Self":
        from .unnest import SQLUnnest

        query = self.clone()
        query.steps.append(
            SQLUnnest(
                source_col=source_col,
                output_columns=tuple(output_columns),
                drop_source=drop_source,
                index_col=index_col,
                keep_empty=keep_empty,
            )
        )
        return query

    @detach
    def group_runs(
        self,
        *,
        where: ColumnElement,
        partition_cols: Sequence[str],
        order_by: Sequence[ColumnElement],
        time_col: str | None = None,
        time_sql_type: Any = None,
        duration_sql_type: Any = None,
        is_datetime_time: bool = False,
        max_gap: float | None = None,
        index_col: str | None = None,
        aggregates: Sequence[Label] = (),
        agg_input_cols: Sequence[str] = (),
    ) -> "Self":
        from .group_runs import SQLGroupRuns

        query = self.clone()
        query.steps.append(
            SQLGroupRuns(
                where=where,
                partition_cols=tuple(partition_cols),
                order_by=tuple(order_by),
                time_col=time_col,
                time_sql_type=time_sql_type,
                duration_sql_type=duration_sql_type,
                is_datetime_time=is_datetime_time,
                max_gap=max_gap,
                index_col=index_col,
                aggregates=tuple(aggregates),
                agg_input_cols=tuple(agg_input_cols),
            )
        )
        return query

    def _synthesized_added_file_columns(self) -> set[str]:
        """DB column names synthesized from ``DataModel._ADDED_COLUMNS`` for a legacy
        stored table that physically lacked them."""
        cols: set[str] = set()
        if (step := self.starting_step) is not None and not step.is_external:
            signals = step.signal_schema()
            if signals.graph.added_file_nodes:
                dr = step.catalog.warehouse.dataset_rows(
                    step.dataset, step.dataset_version
                )
                cols.update(
                    node.db_name
                    for node in signals.graph.missing_file_fields(dr.table.c.keys())
                )
        for s in self.steps:
            for sub in s.sub_queries:
                cols |= sub._synthesized_added_file_columns()
        return cols

    def _check_same_database(self, other: "DatasetQuery") -> None:
        """An in-memory chain and a persistent one live in different databases."""
        if self.catalog.in_memory != other.catalog.in_memory:
            raise ValueError(
                "Cannot combine an in-memory chain with a persistent one; "
                "read both with the same in_memory"
            )

    def _session_reading(self, other: "DatasetQuery") -> Session:
        """This query's session, reading files of `other`'s storage sources
        with the client configs they were listed with, and its Lance tables with
        their storage options."""
        ours, theirs = self.catalog, other.catalog
        if (
            theirs.source_client_configs.keys() <= ours.source_client_configs.keys()
            and theirs.lance_storage_options.keys() <= ours.lance_storage_options.keys()
        ):
            return self.session
        catalog = self.catalog.copy()
        catalog.source_client_configs = (
            theirs.source_client_configs | ours.source_client_configs
        )
        catalog.lance_storage_options = (
            theirs.lance_storage_options | ours.lance_storage_options
        )
        return self.session._with_catalog(catalog)

    @detach
    def pair_by(self, step: "SQLPairBy") -> "Self":
        query = self.clone()
        query.steps.append(step)
        return query

    def union(self, dataset_query: "DatasetQuery") -> "DatasetQuery":
        self._check_same_database(dataset_query)
        left = self.clone()
        right = dataset_query.clone()
        branches: list[DatasetQuery] = []
        for side in (left, right):
            if (
                side.starting_step is None
                and len(side.steps) == 1
                and isinstance(side.steps[0], SQLUnion)
                and not side.steps[0].from_storage
                and side.delta_spec is None
            ):
                branches.extend(side.steps[0].queries)
            else:
                branches.append(side)
        return DatasetQuery(
            session=self._session_reading(dataset_query),
            steps=[SQLUnion(tuple(branches))],
            checkpoints_enabled=self.checkpoints_enabled,
        )

    def join(
        self,
        dataset_query: "DatasetQuery",
        predicates: JoinPredicateType | Sequence[JoinPredicateType],
        inner=False,
        full=False,
        rname="right_",
        left_tags: tuple[tuple[str, str], ...] = (),
        right_tags: tuple[tuple[str, str], ...] = (),
        right_renames: tuple[tuple[str, str], ...] | None = None,
        validation: MergeValidation | None = None,
    ) -> "DatasetQuery":
        self._check_same_database(dataset_query)
        left = self.clone(new_table=False)
        if self.table.name == dataset_query.table.name:
            # for use case where we join with itself, e.g dogs.join(dogs, "name")
            right = dataset_query.clone(new_table=True)
        else:
            right = dataset_query.clone(new_table=False)

        predicates = (
            predicates
            if isinstance(predicates, (str, ColumnClause, ColumnElement))
            else tuple(predicates)
        )
        return DatasetQuery(
            session=self._session_reading(dataset_query),
            steps=[
                SQLJoin(
                    self.catalog,
                    left,
                    right,
                    predicates,
                    inner,
                    full,
                    rname,
                    left_tags,
                    right_tags,
                    right_renames,
                    validation=validation,
                )
            ],
            checkpoints_enabled=self.checkpoints_enabled,
        )

    @detach
    def chunk(self, index: int, total: int) -> "Self":
        """Split a query into smaller chunks for e.g. parallelization.
        Example:
            >>> query = DatasetQuery(...)
            >>> chunk_1 = query._chunk(0, 2)
            >>> chunk_2 = query._chunk(1, 2)
        Note:
            Bear in mind that `index` is 0-indexed but `total` isn't.
            Use 0/3, 1/3 and 2/3, not 1/3, 2/3 and 3/3.
        """
        query = self.clone()
        query._chunk_index, query._chunk_total = index, total
        return query

    @detach
    def add_signals(
        self,
        udf: "UDFAdapter",
        partition_by: PartitionByType | None = None,
        # Parameters from Settings
        cache: bool = False,
        parallel: int | None = None,
        workers: bool | int = False,
        min_task_size: int | None = None,
        batch_size: int | None = None,
        # Parameters are unused, kept only to match the signature of Settings.to_dict
        ephemeral: bool = False,
        prefetch: int | None = None,
        namespace: str | None = None,
        project: str | None = None,
        input_schema: SignalSchema | None = None,
        *,
        mask_col: str | None = None,
    ) -> "Self":
        """
        Adds one or more signals based on the results from the provided UDF.

        Parallel can optionally be specified as >= 1 for parallel processing with a
        specific number of processes, or set to -1 for the default of
        the CPUs available to the process, respecting affinity and container quotas.

        For distributed processing with the appropriate distributed module installed,
        workers can optionally be specified as >= 1 for a specific number of workers,
        or set to True for the default of all nodes in the cluster.
        As well, a custom minimum task size (min_task_size) can be provided to send
        at least that minimum number of rows in each task to distributed workers
        and to parallel processes, mostly useful if there are a very large number
        of small tasks to process.
        """
        if partition_by is not None and mask_col is not None:
            raise ValueError("add_signals() cannot combine partition_by with mask_col")
        query = self.clone()
        query.steps.append(
            UDFSignal(
                udf,
                self.session,
                partition_by=partition_by,
                mask_col=mask_col,
                parallel=parallel,
                workers=workers,
                min_task_size=min_task_size,
                cache=cache,
                batch_size=batch_size,
                input_schema=input_schema,
            )
        )
        return query

    @detach
    def subtract(
        self,
        dq: "DatasetQuery",
        on: Sequence[tuple[str, str]],
        presence: Sequence[tuple[Presence, Presence]] = (),
    ) -> "Self":
        self._check_same_database(dq)
        query = self.clone()
        query.steps.append(Subtract(dq, self.catalog, on=on, presence=presence))
        return query

    @detach
    def generate(
        self,
        udf: "UDFAdapter",
        partition_by: PartitionByType | None = None,
        is_aggregator: bool = False,
        # Parameters from Settings
        cache: bool = False,
        parallel: int | None = None,
        workers: bool | int = False,
        min_task_size: int | None = None,
        batch_size: int | None = None,
        # Parameters are unused, kept only to match the signature of Settings.to_dict:
        ephemeral: bool = False,
        prefetch: int | None = None,
        namespace: str | None = None,
        project: str | None = None,
        input_schema: SignalSchema | None = None,
        step_cls: type[RowGenerator] = RowGenerator,
    ) -> "Self":
        query = self.clone()
        steps = query.steps
        steps.append(
            step_cls(
                udf,
                self.session,
                partition_by=partition_by,
                is_aggregator=is_aggregator,
                parallel=parallel,
                workers=workers,
                min_task_size=min_task_size,
                cache=cache,
                batch_size=batch_size,
                input_schema=input_schema,
            )
        )
        return query

    def _dependency_records(
        self, dependencies: list[DatasetDependency] | None
    ) -> list[DatasetDependencyType]:
        """Dependencies to record for a saved version: the given ones, or the
        versions the query reads."""
        if not dependencies:
            return list(self.dependencies)
        return [
            (
                self.catalog.get_dataset(
                    dep.name,
                    namespace_name=dep.namespace,
                    project_name=dep.project,
                    versions=[dep.version],
                    include_incomplete=False,
                ),
                dep.version,
            )
            for dep in dependencies
        ]

    def exec(self) -> "Self":
        """Execute the query."""
        query = self.clone()
        try:
            query.apply_steps()
        finally:
            query.cleanup()
        return query

    def _try_stage_unmodified_parquet(self) -> tuple[Any, list[Column]] | None:
        """Fast-path `.save()` on an unmodified managed Parquet dataset via hardlink."""
        warehouse = self.catalog.warehouse
        if (
            self.steps
            or self.starting_step is None
            or self.starting_step.is_external
            or self.delta_spec is not None
            or self._is_chunked()
        ):
            return None
        ds = self.starting_step.dataset
        ver = self.starting_step.dataset_version
        dv = ds.get_version(ver)
        if dv.is_external or dv.status != DatasetStatus.COMPLETE:
            return None
        tbl_name = warehouse.dataset_table_name(ds, ver)
        src_pq = warehouse.dataset_parquet_path(tbl_name)
        if not src_pq or not os.path.isfile(src_pq):
            return None
        dr = warehouse.dataset_rows(ds, ver)
        cols = [
            c if isinstance(c, Column) else Column(c.name, c.type)
            for c in dr.table.columns
        ]
        if (
            self.starting_step._added_file_columns(dr.table)
            or all(c.name == "sys__id" for c in cols)
            or (staged := warehouse.stage_dataset_from_parquet(src_pq)) is None
        ):
            return None
        self.starting_step._record_access()
        self.dependencies = {(ds, ver)}
        return staged, cols

    def _stage_for_save(self) -> tuple[Any, list[Column]]:
        if (staged := self._try_stage_unmodified_parquet()) is not None:
            return staged
        warehouse = self.catalog.warehouse

        def _stage_query(
            query_gen: QueryGenerator,
            run_copy: Callable[[Callable[[], Any], str | None], Any] | None = None,
        ) -> tuple[Any, list[Column]]:
            cols = [
                c if isinstance(c, Column) else Column(c.name, c.type)
                for c in query_gen.columns
            ]
            if all(c.name == "sys__id" for c in cols):
                raise RuntimeError(
                    "No columns to save in the query. "
                    "Ensure at least one column (other than 'id') is selected."
                )
            kw: dict[str, Any] = {"_copy_runner": run_copy} if run_copy else {}
            return warehouse.stage_dataset_from_query(
                query_gen.select(), cols, **kw
            ), cols

        if warehouse.can_single_pass_copy(save=True):
            from datachain.query.parquet import run_with_single_pass

            return run_with_single_pass(self, _stage_query, save=True)
        return _stage_query(self.apply_steps())

    def save(
        self,
        name: str | None = None,
        version: str | None = None,
        project: Project | None = None,
        feature_schema: dict | None = None,
        dependencies: list[DatasetDependency] | None = None,
        description: str | None = None,
        attrs: list[str] | None = None,
        update_version: str | None = "patch",
        query_script: str | None = None,
        **kwargs,
    ) -> "Self":
        """Save the query as a dataset.

        A taken explicit version fails before any work, without writing. The
        steps and final table materialization run into a temporary table first,
        then the version is created, the table is renamed into place, and the
        version is completed.
        """
        if "storage" in kwargs:
            raise ValueError("DatasetQuery.save() does not accept 'storage'")
        job = self.session.get_or_create_job()
        job_id = job.id if job else None
        if query_script is None:
            query_script = job.query if job else ""

        project = project or self.catalog.metastore.default_project
        if not name and version:
            raise RuntimeError("Cannot set version for temporary datasets")
        if name and version:
            self._check_explicit_version(name, version, project)
        if not name:
            name = self.session.generate_temp_dataset_name()

        try:
            warehouse = self.catalog.warehouse
            staged, columns = self._stage_for_save()
            published = False
            try:
                dataset = self.catalog.create_dataset(
                    name,
                    project,
                    version=version,
                    feature_schema=feature_schema,
                    columns=columns,
                    description=description,
                    attrs=attrs,
                    update_version=update_version,
                    job_id=job_id,
                    query_script=query_script,
                    **kwargs,
                )
                version = dataset.versions[0].version
                try:
                    warehouse.publish_staged_dataset(staged, dataset, version)
                    published = True
                    completed = self.catalog.complete_dataset_version(
                        dataset,
                        version,
                        expected_job_id=job_id,
                        dependencies=self._dependency_records(dependencies),
                    )
                except BaseException:
                    # Give back the reservation, as if it was never made. It is
                    # removed only while still CREATED and ours: an interrupt right
                    # after completion must not remove a published version.
                    with contextlib.suppress(Exception):
                        self.catalog.release_reservation(dataset, version, job_id)
                    raise
            finally:
                if not published:
                    with contextlib.suppress(Exception):
                        warehouse.cleanup_staged_dataset(staged)
        finally:
            self.cleanup()
        return self.__class__(
            name=name,
            namespace_name=project.namespace.name,
            project_name=project.name,
            version=version,
            session=self.session,
            dataset=completed,
        )

    def _check_explicit_version(
        self, name: str, version: str, project: Project
    ) -> None:
        """Fail before any work if an explicit version is taken or removed."""
        try:
            existing = self.catalog.get_dataset(
                name,
                namespace_name=project.namespace.name,
                project_name=project.name,
                versions=[version],
                include_incomplete=True,
            )
        except DatasetNotFoundError:
            return
        if not existing.has_version(version):
            return
        if existing.get_version(version).is_removed:
            raise DatasetInvalidVersionError(
                f"Version {version} of dataset {name} was "
                "removed. Pick a different version."
            )
        raise DatasetInvalidVersionError(
            f"Dataset {name} already has version {version}"
        )

    def _is_chunked(self) -> bool:
        return (
            self._chunk_index is not None
            or self._chunk_total is not None
            or os.getenv("DATACHAIN_QUERY_CHUNK_INDEX") is not None
            or os.getenv("DATACHAIN_QUERY_CHUNK_TOTAL") is not None
        )

    @property
    def is_ordered(self) -> bool:
        return isinstance(self.last_step, SQLOrderBy)

    @property
    def last_step(self) -> Step | None:
        return self.steps[-1] if self.steps else None
