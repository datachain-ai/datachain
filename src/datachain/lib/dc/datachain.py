import copy
import hashlib
import inspect
import io
import logging
import os
import os.path
import sys
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from collections.abc import Generator as IteratorGenerator
from contextlib import closing
from datetime import timedelta
from typing import (
    IO,
    TYPE_CHECKING,
    Any,
    BinaryIO,
    Literal,
    TypeVar,
    cast,
    get_args,
    get_origin,
    overload,
)

import sqlalchemy
from pydantic import BaseModel

from datachain import json, semver
from datachain.checkpoint import CheckpointStatus
from datachain.checkpoint_event import CheckpointEventType, CheckpointStepType
from datachain.dataset import DatasetRecord, create_dataset_full_name
from datachain.delta import (
    checkpoint_version_matches,
    delta_disabled,
    delta_key_changed_error,
    delta_params_hash,
)
from datachain.error import (
    JobAncestryDepthExceededError,
    ProjectCreateNotAllowedError,
    ProjectNotFoundError,
)
from datachain.func import literal
from datachain.func.array import cosine_distance, euclidean_distance
from datachain.func.base import Function
from datachain.func.func import Func
from datachain.func.window import contains_window, validate_window_placement
from datachain.job import Job
from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.convert.sql_to_python import sql_to_python
from datachain.lib.data_model import (
    TYPE_TAG_FIELD,
    DataModel,
    DataType,
    DataValue,
    StandardType,
    arm_selector,
    dict_to_data_model,
)
from datachain.lib.file import EXPORT_FILES_MAX_THREADS, File, FileError, FileExporter
from datachain.lib.file import ExportPlacement as FileExportPlacement
from datachain.lib.model_store import ModelStore
from datachain.lib.settings import Settings
from datachain.lib.signal_schema import (
    KeyPresence,
    SignalResolvingError,
    SignalResolvingTypeError,
    SignalSchema,
)
from datachain.lib.udf import (
    Aggregator,
    BatchMapper,
    BindContext,
    BoundSpec,
    Generator,
    Mapper,
    UDFBase,
    _MultiSignalMapper,
)
from datachain.lib.udf_signature import (
    UdfSignature,
    _param_column_types,
    _resolve_annotation,
)
from datachain.lib.utils import (
    DataChainColumnError,
    DataChainParamsError,
    assert_unique_export_columns,
)
from datachain.progress import tqdm
from datachain.project import Project
from datachain.query import Session
from datachain.query.dataset import (
    DatasetQuery,
    PartitionByType,
    RegenerateSystemColumns,
)
from datachain.query.schema import DEFAULT_DELIMITER, Column, ColumnExpr, ColumnMeta
from datachain.sql.functions import path as pathfunc
from datachain.sql.types import SQLType
from datachain.utils import (
    batched,
    checkpoints_enabled,
    env2bool,
    inside_notebook,
    internal,
    safe_closing,
)

from .database import DEFAULT_DATABASE_BATCH_SIZE
from .merge import MergeColType, MergeValidateType, _prepare_merge_keys
from .utils import (
    DatasetPrepareError,
    OutputType,
    Sys,
    is_studio,
    resolve_columns,
)

logger = logging.getLogger("datachain")

C = Column

_T = TypeVar("_T")
UDFObjT = TypeVar("UDFObjT", bound=UDFBase)

DEFAULT_PARQUET_CHUNK_SIZE = 100_000

# Frozen name for the temp similarity-score column (must be deterministic
# across runs so chain hashes stay stable for checkpoint reuse).
SIMILARITY_SCORE_COL_NAME = "sim_a4f74e9a"


if TYPE_CHECKING:
    import sqlite3
    from typing import Self

    import pandas as pd
    from sqlalchemy.orm import Session as OrmSession
    from typing_extensions import ParamSpec

    from datachain.checkpoint import Checkpoint
    from datachain.lib.lerobot_dataset import LeRobotDataset
    from datachain.lib.settings import LLMParams

    P = ParamSpec("P")

    ConnectionType = (
        str
        | sqlalchemy.engine.URL
        | sqlalchemy.engine.interfaces.Connectable
        | sqlalchemy.engine.Engine
        | sqlalchemy.engine.Connection
        | OrmSession
        | sqlite3.Connection
    )


T = TypeVar("T", bound="DataChain")


def _is_coercible_sql_type(sql_type: Any) -> bool:
    if inspect.isclass(sql_type):
        return issubclass(sql_type, SQLType)
    if not isinstance(sql_type, SQLType):
        return False

    item_type = getattr(sql_type, "item_type", None)
    return item_type is None or _is_coercible_sql_type(item_type)


class DataChainSchema(dict[str, DataType]):
    """Dict-like public view of a DataChain schema.

    Top-level schema fields are available through the standard ``dict`` API.
    Use :meth:`flatten` for leaf columns and :meth:`to_string` for the printable
    tree format.
    """

    def __init__(self, signal_schema: SignalSchema) -> None:
        """Build the view from a ``SignalSchema``."""
        self._signal_schema = signal_schema
        super().__init__(signal_schema.values)

    def __str__(self) -> str:
        """Return the printable schema tree."""
        return self.to_string()

    def flatten(self, include_hidden: bool = True) -> dict[str, DataType]:
        """Return flattened leaf column names and their types.

        Parameters:
            include_hidden: Whether to include hidden fields from complex signals.
        """
        return {
            ".".join(path): type_
            for path, type_, has_subtree, _ in self._signal_schema.get_flat_tree(
                include_hidden=include_hidden
            )
            if not has_subtree
        }

    def to_string(self, include_hidden: bool = True, indent: int = 2) -> str:
        """Return the schema as an indented tree.

        Parameters:
            include_hidden: Whether to include hidden fields from complex signals.
            indent: Number of spaces to indent nested fields.
        """
        file = io.StringIO()
        self._signal_schema.print_tree(
            indent=indent,
            include_hidden=include_hidden,
            file=file,
        )
        return file.getvalue().removesuffix("\n")


def _paired_key(
    left: SignalSchema, left_key: str, right: SignalSchema, right_key: str
) -> tuple[list[tuple[str, str]], list[tuple[KeyPresence, KeyPresence]]] | None:
    """Pair a key's fields by name and its Optional-model presence.

    Presence distinguishes None from a model with all-null fields. Return None
    when the key fields differ.
    """
    left_columns, left_nodes = left.key_columns(left_key)
    right_columns, right_nodes = right.key_columns(right_key)
    if left_columns.keys() != right_columns.keys():
        return None
    pairs = [(column, right_columns[path]) for path, column in left_columns.items()]
    presence = [
        (left.key_presence(left_key, path), right.key_presence(right_key, path))
        for path in sorted(left_nodes | right_nodes)
    ]
    return pairs, presence


def _paired_key_columns(
    left: SignalSchema,
    on: Sequence[str],
    right: SignalSchema,
    right_on: Sequence[str],
) -> tuple[list[tuple[str, str]], list[tuple[KeyPresence, KeyPresence]]]:
    """Pair the key columns of both sides by their path below each key, so model
    fields match by name rather than by position, and pair the presence of each
    ``Optional`` model node either side has, so None differs from a model whose
    fields are all None.
    """
    pairs: list[tuple[str, str]] = []
    presence: list[tuple[KeyPresence, KeyPresence]] = []
    for left_key, right_key in zip(on, right_on, strict=True):
        paired = _paired_key(left, left_key, right, right_key)
        if paired is None:
            raise DataChainParamsError(
                f"'on' key {left_key!r} and 'right_on' key {right_key!r} have different"
                " fields; the key must have the same shape on both sides"
            )
        pairs.extend(paired[0])
        presence.extend(paired[1])
    return pairs, presence


def _common_key_columns(
    left_schema: SignalSchema, right_schema: SignalSchema
) -> tuple[list[tuple[str, str]], list[tuple[KeyPresence, KeyPresence]]]:
    presence: list[tuple[KeyPresence, KeyPresence]] = []
    other_columns = set(cast("list[str]", right_schema.db_signals()))
    common_signals = [
        c for c in cast("list[str]", left_schema.db_signals()) if c in other_columns
    ]
    if not common_signals:
        raise DataChainParamsError("subtract(): no common columns")
    signals = list(zip(common_signals, common_signals, strict=False))
    for name in sorted(left_schema.values.keys() & right_schema.values.keys()):
        paired = _paired_key(left_schema, name, right_schema, name)
        if paired is None or not paired[1]:
            continue
        columns = {
            *left_schema.resolve(name).db_signals(),
            *right_schema.resolve(name).db_signals(),
        }
        signals = [(a, b) for a, b in signals if a not in columns] + paired[0]
        presence.extend(paired[1])
    return signals, presence


class DataChain:
    """DataChain - a data structure for batch data processing and evaluation.

    It represents a sequence of data manipulation steps such as reading data from
    storages, running AI or LLM models or calling external services API to validate or
    enrich data.

    Data in DataChain is presented as Python classes with arbitrary set of fields,
    including nested classes. The data classes have to inherit from `DataModel` class.
    The supported set of field types include: majority of the type supported by the
    underlyind library `Pydantic`.

    See Also:
        `read_storage("s3://my-bucket/my-dir/")` - reading unstructured
            data files from storages such as S3, gs or Azure ADLS.

        `DataChain.save("name")` - saving to a dataset.

        `read_dataset("name")` - reading from a dataset.

        `read_values(fib=[1, 2, 3, 5, 8])` - generating from values.

        `read_pandas(pd.DataFrame(...))` - generating from pandas.

        `read_json("file.json")` - generating from json.

        `read_csv("file.csv")` - generating from csv.

        `read_parquet("file.parquet")` - generating from parquet.

    Example:
        ```py
        import os

        from mistralai.client import MistralClient
        from mistralai.models.chat_completion import ChatMessage
        import datachain as dc

        PROMPT = (
            "Was this bot dialog successful? "
            "Describe the 'result' as 'Yes' or 'No' in a short JSON"
        )

        model = "mistral-large-latest"
        api_key = os.environ["MISTRAL_API_KEY"]

        chain = (
            dc.read_storage("gs://datachain-demo/chatbot-KiT/")
            .limit(5)
            .settings(cache=True, parallel=5)
            .map(
                mistral_response=lambda file: MistralClient(api_key=api_key)
                .chat(
                    model=model,
                    response_format={"type": "json_object"},
                    messages=[
                        ChatMessage(role="user", content=f"{PROMPT}: {file.read()}")
                    ],
                )
                .choices[0]
                .message.content,
            )
            .persist()
        )

        try:
            print(chain.to_values("mistral_response"))
        except Exception as e:
            print(f"do you have the right Mistral API key? {e}")
        ```
    """

    def __init__(
        self,
        query: DatasetQuery,
        settings: Settings,
        signal_schema: SignalSchema,
        setup: dict | None = None,
        _sys: bool = False,
    ) -> None:
        """Don't instantiate this directly, use one of the from_XXX constructors."""
        self._settings = settings
        self._query = query
        self._query.checkpoints_enabled = self._checkpoints_enabled
        self.signals_schema = signal_schema
        self._setup: dict = setup or {}
        self._sys = _sys

    def __repr__(self) -> str:
        """Return a string representation of the chain."""
        classname = self.__class__.__name__
        if not self._effective_signals_schema.values:
            return f"Empty {classname}"

        return f"{self.schema}\n"

    @property
    def empty(self) -> bool:
        """Return True if the chain has zero rows."""
        return not bool(self.count())

    @property
    @internal
    def delta(self) -> bool:
        """Return True if this chain is running in "delta" update mode."""
        return self._query.delta_spec is not None or bool(self._query.delta_sources())

    @property
    @internal
    def delta_unsafe(self) -> bool:
        """Returns True if the chain runs in unsafe "delta" update mode."""
        if self._query.delta_spec is not None:
            return self._query.delta_spec.delta_unsafe
        delta_sources = self._query.delta_sources()
        return bool(delta_sources) and all(
            source.delta_spec is not None and source.delta_spec.delta_unsafe
            for source in delta_sources
        )

    @property
    def schema(self) -> DataChainSchema:
        """Get a dict-like schema view of the chain.

        The returned object maps top-level signal names to Python types and can
        also produce leaf-column views:

        ```py
        ds.schema                 # {"file": File, "score": float}
        ds.schema.flatten()       # {"file.path": str, "file.size": int, ...}
        print(ds.schema)          # printable nested schema tree
        ```
        """
        return DataChainSchema(self._effective_signals_schema)

    def column(self, name: str) -> Column:
        """Returns Column instance with a type if name is found in current schema,
        otherwise raises an exception.
        """
        if "." in name:
            name_path = name.split(".")
        elif DEFAULT_DELIMITER in name:
            name_path = name.split(DEFAULT_DELIMITER)
        else:
            name_path = [name]
        for path, type_, _, _ in self.signals_schema.get_flat_tree():
            if path == name_path:
                if (err := self.signals_schema.multiarm_root_error(name)) is not None:
                    raise err
                return Column(name, python_to_sql(type_))

        if (resolved := self.signals_schema.resolve_arm_path(name)) is not None:
            return self.column(resolved)

        raise ValueError(f"Column with name {name} not found in the schema")

    def c(self, column: str | Column) -> Column:
        """Returns Column instance attached to the current chain."""
        c = self.column(column) if isinstance(column, str) else self.column(column.name)
        c.table = self._query.table
        return c

    @staticmethod
    def _named_expression_error(method: str, expr: object) -> DataChainParamsError:
        example = method.replace("()", "(name=expr)")
        return DataChainParamsError(
            f"{method} cannot infer a name for positional expression "
            f"of type {type(expr).__name__}; pass it as a keyword argument, "
            f"e.g. `{example}`"
        )

    @staticmethod
    def _signal_names(
        names: Sequence[object], method: str, *, named_expressions: bool = False
    ) -> tuple[str, ...]:
        signal_names: list[str] = []
        for name in names:
            if isinstance(name, Column):
                signal_names.append(name.name.replace(DEFAULT_DELIMITER, "."))
            elif isinstance(name, str):
                signal_names.append(name)
            elif named_expressions and isinstance(name, (Func, ColumnExpr)):
                raise DataChain._named_expression_error(method, name)
            else:
                raise SignalResolvingTypeError(method, name, "`str` or `Column` type")
        return tuple(signal_names)

    @property
    def session(self) -> Session:
        """Session of the chain."""
        return self._query.session

    @property
    def _checkpoints_enabled(self) -> bool:
        return checkpoints_enabled(ephemeral=self._settings.ephemeral)

    @property
    def job(self) -> Job:
        """Get the job for this chain.

        Returns the existing job if running in Studio, or creates a new one if
        running locally. In the rare case of an in-memory chain, it is a job of
        the in-memory catalog instead.
        """
        if self._settings.ephemeral:
            raise RuntimeError(
                "Cannot access job in ephemeral mode. "
                "Jobs are not created when running with .settings(ephemeral=True)."
            )
        return self.session.get_or_create_job()

    @property
    def name(self) -> str | None:
        """Name of the underlying dataset, if there is one."""
        return self._query.name

    @property
    def version(self) -> str | None:
        """Version of the underlying dataset, if there is one."""
        return self._query.version

    @property
    def dataset(self) -> DatasetRecord | None:
        """Underlying dataset, if there is one."""
        if not self.name:
            return None
        return self.session.catalog.get_dataset(
            self.name,
            namespace_name=self._query.project.namespace.name,
            project_name=self._query.project.name,
            versions=[self.version] if self.version else None,
            include_incomplete=False,
        )

    def __or__(self, other: "Self") -> "Self":
        """Return `self.union(other)`."""
        return self.union(other)

    def print_schema(self, file: IO | None = None) -> None:
        """Deprecated. Use ``print(chain.schema)``."""
        warnings.warn(
            "DataChain.print_schema() is deprecated; use print(chain.schema) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        print(self.schema, file=file)

    @internal
    def clone(self) -> "Self":
        """Make a copy of the chain in a new table."""
        return self._evolve(query=self._query.clone(new_table=True))

    def _evolve(
        self,
        *,
        query: DatasetQuery | None = None,
        settings: Settings | None = None,
        signal_schema=None,
        _sys=None,
    ) -> "Self":
        if query is None:
            query = self._query.clone(new_table=False)
        if settings is None:
            settings = self._settings
        if signal_schema is None:
            signal_schema = copy.deepcopy(self.signals_schema)
        if _sys is None:
            _sys = self._sys
        return type(self)(
            query,
            settings,
            signal_schema=signal_schema,
            setup=self._setup,
            _sys=_sys,
        )

    def settings(
        self,
        cache: bool | None = None,
        prefetch: bool | int | None = None,
        parallel: bool | int | None = None,
        workers: int | None = None,
        namespace: str | None = None,
        project: str | None = None,
        min_task_size: int | None = None,
        batch_size: int | None = None,
        sys: bool | None = None,
        ephemeral: bool | None = None,
        llm: str | None = None,
        llm_params: "LLMParams | None" = None,
        prefetch_bytes: int | None = None,
    ) -> "Self":
        """Set chain execution parameters. Returns the chain itself, allowing method
        chaining for subsequent operations. To restore all settings to their default
        values, use `reset_settings()`.

        Parameters:
            cache: Enable files caching to speed up subsequent accesses to the same
                files from the same or different chains. Defaults to False.
            prefetch: Number of files downloaded in parallel ahead of the UDF, per
                process; in `batch_map()`, the number of batches. Defaults to 16
                files, or 2 batches. Set to 0 for UDFs that read only part of a
                file, such as `get_info()`.
            prefetch_bytes: Total size of files downloaded ahead of `map()` and
                `gen()`, per process. Defaults to 512 MiB unless `prefetch` is set,
                while still keeping 4 files ahead, however large. Parent files,
                such as tar shards, stay downloaded until the UDF ends.
            parallel: Number of processes to use for processing user-defined functions
                (UDFs) in parallel. Each process has its own UDF and setup resources.
                If an integer is provided, it specifies the number of CPUs to use.
                If True, all available CPUs are used. Defaults to 1.
            workers: Number of workers (machines) a UDF asks for in a Studio job.
                Defaults to the number of workers the job starts with.
            namespace: Namespace to use for the chain by default.
            project: Project to use for the chain by default.
            min_task_size: Minimum number of rows per task. Studio splits a UDF
                across `workers` in tasks of at least this many rows. In a local
                run, each `parallel` process takes at least this many consecutive
                rows at a time. Defaults to 1.
            batch_size: Number of rows per insert by UDF to fine tune and balance speed
                and memory usage. This might be useful when processing large rows
                or when running into memory issues. Defaults to 10,000 (8,192 in
                Studio). It does not set the number of rows per `batch_map()` call.
            ephemeral: If True, no persistent objects are created in the metastore
                (no jobs, checkpoints, or datasets). UDF execution still uses
                temporary tables. Calling .save() in ephemeral mode will raise
                an error.
            llm: Provider-prefixed model string (e.g. `"anthropic/claude-haiku-4-5"`)
                used by `datachain.llm` operations downstream in the chain. Inherited
                by every `llm.*` call unless overridden by a per-call `llm=`.
            llm_params: Extra parameters passed to the underlying model call (e.g.
                credentials, `api_base`). Either a dict, or a no-argument callable
                returning a dict that is resolved per-worker (so secrets are never
                serialized into the task).

        Example:
            ```py
            chain = (
                chain
                .settings(cache=True, parallel=8, batch_size=300)
                .map(laion=process_webdataset(spec=WDSLaion), params="file")
            )
            ```
        """
        if sys is None:
            sys = self._sys
        settings = copy.copy(self._settings)
        settings.add(
            Settings(
                cache=cache,
                prefetch=prefetch,
                prefetch_bytes=prefetch_bytes,
                parallel=parallel,
                workers=workers,
                namespace=namespace,
                project=project,
                min_task_size=min_task_size,
                batch_size=batch_size,
                ephemeral=ephemeral,
                llm=llm,
                llm_params=llm_params,
            )
        )
        return self._evolve(settings=settings, _sys=sys)

    def reset_settings(self, settings: Settings | None = None) -> "Self":
        """Reset all chain settings to default values."""
        self._settings = settings or Settings()
        return self

    def explode(
        self,
        col: str,
        model_name: str | None = None,
        column: str | None = None,
        schema_sample_size: int = 1,
    ) -> "DataChain":
        """Explodes a column containing JSON objects (dict or str DataChain type) into
           individual columns based on the schema of the JSON. Schema is inferred from
           the first row of the column.

        Args:
            col: the name of the column containing JSON to be exploded.
            model_name: optional generated model name.  By default generates the name
                automatically.
            column: optional generated column name. By default generates the
                name automatically.
            schema_sample_size: the number of rows to use for inferring the schema of
                the JSON (in case some fields are optional and it's not enough to
                analyze a single row).

        Returns:
            DataChain: A new DataChain instance with the new set of columns.
        """
        import pyarrow as pa

        from datachain.lib.arrow import schema_to_output

        json_values = self.limit(schema_sample_size).to_list(col)
        json_dicts = [
            json.loads(json_value) if isinstance(json_value, str) else json_value
            for (json_value,) in json_values
        ]

        if any(not isinstance(json_dict, dict) for json_dict in json_dicts):
            raise TypeError(f"Column {col} should be a string or dict type with JSON")

        schema = pa.Table.from_pylist(json_dicts).schema
        output, original_names = schema_to_output(schema, None)

        if not model_name:
            model_name = f"{col.title()}ExplodedModel"

        model = dict_to_data_model(model_name, output, original_names)

        def json_to_model(json_value: str | dict):
            json_dict = (
                json.loads(json_value) if isinstance(json_value, str) else json_value
            )
            return model.model_validate(json_dict)

        if not column:
            column = f"{col}_expl"

        return self.map(json_to_model, params=col, output={column: model})

    @delta_disabled  # type: ignore[arg-type]
    def unnest(
        self,
        col: str,
        *,
        output: str | None = None,
        index: str | None = None,
        keep_empty: bool = False,
    ) -> "Self":
        """Expand a list or sequence column into one row per element.

        Unlike :meth:`explode` (which expands a JSON object ``dict`` or ``str``
        column 1:1 into structured model columns using a Python UDF),
        ``unnest`` expands a sequence column 1:N into rows directly in the query
        engine with no Python UDF overhead.

        Args:
            col: Name of the list or sequence column to unnest (e.g.
                ``"tags"`` or ``"doc.tags"``).
            output: Optional name for the unnested output column. Defaults to
                ``col`` for top-level columns (replacing the sequence column).
                Required when ``col`` is a nested field (e.g. ``"doc.tags"``).
            index: Optional column name for the 0-based element index
                (``int``, or ``int | None`` when ``keep_empty=True``).
            keep_empty: If ``True``, rows with empty sequences or ``None`` are
                preserved with ``None`` for the unnested column (and ``index``).
                On backends without nullable array columns (such as ClickHouse),
                unnesting a nested sequence (e.g. ``list[list[T]]``) preserves
                empty rows with ``[]`` instead of ``None`` for the unnested
                value while ``index`` is still ``None``. Defaults to ``False``.

        Returns:
            DataChain: A new DataChain with one row per sequence element.

        Example:
            ```py
            import datachain as dc

            chain = dc.read_values(id=[1, 2], tags=[["a", "b"], ["c"]])
            unnested = chain.unnest("tags", output="tag", index="idx")
            unnested.order_by("id", "idx").to_list()
            # [(1, "a", 0), (1, "b", 1), (2, "c", 0)]
            ```
        """
        from .unnest import unnest_chain

        return unnest_chain(
            self, col, output=output, index=index, keep_empty=keep_empty
        )

    @delta_disabled  # type: ignore[arg-type]
    def group_runs(
        self,
        *conditions: str | ColumnExpr | Func | Function,
        time: str | Column | None = None,
        partition_by: str | Column | Sequence[str | Column] | None = None,
        order_by: (
            str | ColumnExpr | Function | Sequence[str | ColumnExpr | Function] | None
        ) = None,
        max_gap: float | timedelta | None = None,
        index: str | None = None,
        **aggregates: Func,
    ) -> "Self":
        """Collapse contiguous matching rows into one summary row per run.

        Runs are detected directly in the query engine with no Python UDF
        overhead within each ``partition_by`` group (or across the whole chain
        when ``partition_by=None``). Multiple ``*conditions`` are combined
        with logical AND, and rows where any condition evaluates to ``False``
        or ``None`` break runs.

        When ``time`` is provided, rows with ``time=None`` are excluded before
        run detection, and each run reports the closed interval
        ``[start, end]`` (a single-row run has ``duration == 0`` and
        ``count == 1``). ``duration`` is expressed in ``time`` units for
        numeric columns, or ``float`` seconds for ``datetime`` columns.
        When ``time`` is ``None``, ``order_by`` is required and ``start``,
        ``end``, and ``duration`` are omitted from the output.

        Args:
            *conditions: One or more boolean predicates (``ColumnExpr``,
                scalar ``Func``, or ``bool`` column name). Multiple predicates
                are AND-combined, and ``None`` breaks runs.
            time: Optional numeric (``int``, ``float``) or ``datetime`` column
                used to compute ``start``, ``end``, and ``duration``. Rows
                where ``time`` is ``None`` are excluded before run detection.
            partition_by: Optional partition key column name(s) or ``Column``
                reference(s). If ``None`` or empty, the entire chain is treated
                as a single partition.
            order_by: Ordering column(s) or expression(s) within each
                partition. Defaults to ``time`` ascending when ``time`` is
                provided; required when ``time`` is ``None``. Include a
                deterministic tie-breaker column if ``order_by`` can have ties.
            max_gap: Optional non-negative threshold along ``time``. Splits a
                matching run whenever the gap between consecutive matching rows
                exceeds ``max_gap`` (it does not bridge ``False`` rows).
                ``timedelta`` is supported when ``time`` is a ``datetime``
                column.
            index: Optional column name for a 0-based run index per partition
                (assigned before any subsequent ``.filter()``). Omitted by
                default.
            **aggregates: Named aggregate ``Func`` expressions (such as
                ``func.max("speed")`` or ``func.avg("score")``) evaluated on
                the matching rows in each run.

        Returns:
            DataChain: A new DataChain with columns
            ``*partition_by, [index,] [start, end, duration,] count, **aggregates``.

        Example:
            ```py
            import datachain as dc
            from datachain import C, func

            chain = dc.read_values(
                id=["a"] * 4,
                t=[1, 2, 3, 4],
                speed=[12, 15, 2, 14],
            )
            runs = chain.group_runs(
                C("speed") > 10,
                time="t",
                partition_by="id",
                index="run_idx",
                peak_speed=func.max("speed"),
            )
            runs.order_by("run_idx").to_list()
            # [("a", 0, 1, 2, 1, 2, 15), ("a", 1, 4, 4, 0, 1, 14)]
            ```
        """
        from .group_runs import group_runs_chain

        return group_runs_chain(
            self,
            *conditions,
            time=time,
            partition_by=partition_by,
            order_by=order_by,
            max_gap=max_gap,
            index=index,
            **aggregates,
        )

    @property
    def namespace_name(self) -> str:
        """Current namespace name in which the chain is running."""
        return (
            self._settings.namespace
            or self.session.catalog.metastore.default_namespace_name
        )

    @property
    def project_name(self) -> str:
        """Current project name in which the chain is running."""
        return (
            self._settings.project
            or self.session.catalog.metastore.default_project_name
        )

    def persist(self) -> "Self":
        """Saves temporary chain that will be removed after the process ends.
        Temporary datasets are useful for optimization, for example when we have
        multiple chains starting with identical sub-chain. We can then persist that
        common chain and use it to calculate other chains, to avoid re-calculation
        every time.
        It returns the chain itself.
        """
        return self._persist()

    def _persist(self, *, preserve_hash: bool = False, hash_salt: str = "") -> "Self":
        content_hash = self._query.hash() if preserve_hash else None
        if content_hash is not None and hash_salt:
            content_hash = hashlib.sha256(
                (content_hash + hash_salt).encode()
            ).hexdigest()
        schema = self.signals_schema.clone_without_sys_signals().serialize()
        metastore = self.session.catalog.metastore
        if metastore.is_default_project(self.project_name, self.namespace_name):
            project = metastore.default_project
        else:
            project = metastore.get_project(
                self.project_name, self.namespace_name, create=True
            )
        return self._evolve(
            query=self._query.save(
                project=project,
                feature_schema=schema,
                content_hash=content_hash,
            ),
            signal_schema=self.signals_schema | SignalSchema({"sys": Sys}),
        )

    def save(  # type: ignore[override]
        self,
        name: str,
        version: str | None = None,
        description: str | None = None,
        attrs: list[str] | None = None,
        update_version: str | None = "patch",
        **kwargs,
    ) -> "DataChain":
        """Save to a Dataset. It returns the chain itself.

        Parameters:
            name: dataset name. This can be either a fully qualified name, including
                the namespace and project, or just a regular dataset name. In the latter
                case, the namespace and project will be taken from the settings
                (if specified) or from the default values otherwise.
            version: version of a dataset. If version is not specified and dataset
                already exists, version patch increment will happen e.g 1.2.1 -> 1.2.2.
            description: description of a dataset.
            attrs: attributes of a dataset. They can be without value, e.g "NLP",
                or with a value, e.g "location=US".
            update_version: which part of the dataset version to automatically increase.
                Available values: `major`, `minor` or `patch`. Default is `patch`.
        """
        if self._settings.ephemeral:
            raise RuntimeError(
                "Cannot save datasets in ephemeral mode. "
                "Remove .settings(ephemeral=True) to save datasets."
            )

        catalog = self.session.catalog

        result = None  # result chain that will be returned at the end

        # Version validation
        self._validate_version(version)
        self._validate_update_version(update_version)

        namespace_name, project_name, name = catalog.get_full_dataset_name(
            name,
            namespace_name=self._settings.namespace,
            project_name=self._settings.project,
        )
        project = self._get_or_create_project(namespace_name, project_name)

        # Resolve all listings (including sub-queries in union/join) before hashing
        self._query.resolve_all_listings()

        # Calculate hash including dataset name and job context to avoid conflicts

        base_hash = self._query.hash()
        name_salt = f"{namespace_name}/{project_name}/{name}"
        if version is not None:
            name_salt += f"/{version}"
        _hash = hashlib.sha256((base_hash + name_salt).encode("utf-8")).hexdigest()

        retry_attempt = None
        result = self._resolve_checkpoint(name, project, _hash, kwargs)
        if result:
            print(
                f"Reusing dataset '{result.name}@{result.version}' "
                "(skipping recompute)",
                file=sys.stderr,
            )

        params_hash = delta_params_hash(self._query.delta_sources())

        # Handle retry and delta functionality
        if not result:
            retry_attempt = self._start_delta_retry_attempt(
                f"{namespace_name}/{project_name}/{name}"
            )
            result = self._handle_delta(
                name=name,
                version=version,
                project=project,
                description=description,
                attrs=attrs,
                update_version=update_version,
                kwargs=kwargs,
                retry_salt=retry_attempt.created_at.isoformat()
                if retry_attempt
                else "",
                chain_hash=_hash,
                params_hash=params_hash,
            )

        if not result:
            # calculate chain if we already don't have result from checkpoint or delta
            schema = self.signals_schema.clone_without_sys_signals().serialize()
            result = self._evolve(
                query=self._query.save(
                    name=name,
                    version=version,
                    project=project,
                    description=description,
                    attrs=attrs,
                    feature_schema=schema,
                    update_version=update_version,
                    **kwargs,
                )
            )

            # Log checkpoint event for new dataset save
            assert result.version is not None
            full_dataset_name = create_dataset_full_name(
                namespace_name, project_name, name, result.version
            )
            details = (
                {"delta_params_hash": params_hash} if params_hash is not None else None
            )
            catalog.metastore.log_checkpoint_event(
                job_id=self.job.id,
                event_type=CheckpointEventType.DATASET_SAVE_COMPLETED,
                step_type=CheckpointStepType.DATASET_SAVE,
                run_group_id=self.job.run_group_id,
                dataset_name=full_dataset_name,
                checkpoint_hash=_hash,
                details=details,
            )

        if self._checkpoints_enabled:
            catalog.metastore.get_or_create_checkpoint(self.job.id, _hash)
        if retry_attempt is not None:
            catalog.metastore.update_checkpoints(
                [retry_attempt.id], status=CheckpointStatus.DELETED
            )
        return result

    def _validate_version(self, version: str | None) -> None:
        """Validate dataset version if provided."""
        if version is not None:
            semver.validate(version)

    def _validate_update_version(self, update_version: str | None) -> None:
        """Ensure update_version is one of: major, minor, patch."""
        allowed = ["major", "minor", "patch"]
        if update_version not in allowed:
            raise ValueError(f"update_version must be one of {allowed}")

    def _get_or_create_project(self, namespace: str, project_name: str) -> Project:
        """Get project or raise if creation not allowed."""
        catalog = self.session.catalog
        metastore = catalog.metastore
        if metastore.is_default_project(project_name, namespace):
            return metastore.default_project
        try:
            return metastore.get_project(
                project_name,
                namespace,
                create=is_studio() and not catalog.in_memory,
            )
        except ProjectNotFoundError as e:
            where = " in memory" if catalog.in_memory else ""
            raise ProjectCreateNotAllowedError(
                f"Creating project is not allowed{where}"
            ) from e

    def _record_checkpoint_reuse_access(
        self, dataset: DatasetRecord, version: str
    ) -> None:
        """Record access to a reused dataset version and the dataset versions
        it depends on.
        """
        catalog = self.session.catalog
        metastore = catalog.metastore
        metastore.record_dataset_version_access(dataset, version)

        for dependency in catalog.get_dataset_dependencies(
            dataset.name,
            version,
            namespace_name=dataset.project.namespace.name,
            project_name=dataset.project.name,
        ):
            if dependency is None or dependency.removed:
                continue
            source_dataset = catalog.get_dataset(
                dependency.name,
                namespace_name=dependency.namespace,
                project_name=dependency.project,
                versions=[dependency.version],
                include_incomplete=False,
            )
            metastore.record_dataset_version_access(source_dataset, dependency.version)

    def _resolve_checkpoint(
        self,
        name: str,
        project: Project,
        chain_hash: str,
        kwargs: dict,
    ) -> "DataChain | None":
        """Check if checkpoint exists and return cached dataset if possible."""
        from .datasets import read_dataset

        metastore = self.session.catalog.metastore
        ignore_checkpoints = env2bool("DATACHAIN_IGNORE_CHECKPOINTS", undefined=False)

        if not self._checkpoints_enabled or ignore_checkpoints:
            return None

        # delta_retry reads the output's current state (error rows, missing rows)
        # and reprocesses based on it. Cache would return stale output and skip
        # the retry work, so chains with delta_retry must always execute.
        if any(
            s.delta_spec is not None and s.delta_spec.delta_retry
            for s in self._query.delta_sources()
        ) or (
            self._query.delta_spec is not None and self._query.delta_spec.delta_retry
        ):
            return None

        # Search current job first, then previous job — "done" save checkpoints
        # act as a cache keyed by hash.
        found = any(
            metastore.find_checkpoint(j, chain_hash)
            for j in (self.job.id, self.job.rerun_from_job_id)
            if j
        )

        if found:
            # checkpoint found → find which dataset version to reuse

            # Find dataset version that was created by any ancestor job
            try:
                dataset_version = metastore.get_dataset_version_for_job_ancestry(
                    name,
                    project.namespace.name,
                    project.name,
                    self.job.id,
                )
            except JobAncestryDepthExceededError:
                raise JobAncestryDepthExceededError(
                    "Job continuation chain is too deep. "
                    "Please run the job from scratch without continuing from a "
                    "parent job."
                ) from None

            if not dataset_version:
                logger.debug(
                    "Checkpoint found but no dataset version for '%s' "
                    "in job ancestry (job_id=%s). Creating new version.",
                    name,
                    self.job.id,
                )
                # Dataset version not found (e.g deleted by user) - skip
                # checkpoint and recreate
                return None

            if not checkpoint_version_matches(
                metastore,
                dataset_version.job_id,
                project.namespace.name,
                project.name,
                name,
                dataset_version.version,
                chain_hash,
                delta_params_hash(self._query.delta_sources()),
            ):
                return None

            logger.debug(
                "Reusing dataset version '%s' v%s from job ancestry "
                "(job_id=%s, dataset_version_id=%s)",
                name,
                dataset_version.version,
                self.job.id,
                dataset_version.id,
            )

            # Read the specific version from ancestry
            chain = read_dataset(
                name,
                namespace=project.namespace.name,
                project=project.name,
                version=dataset_version.version,
                **{"session": self.session, **kwargs},
            )

            # Reusing a completed save checkpoint skips QueryStep.apply(), so mark
            # the reused output and its direct input versions as accessed here.
            starting_step = chain._query.starting_step
            if starting_step is not None:
                self._record_checkpoint_reuse_access(
                    starting_step.dataset,
                    starting_step.dataset_version,
                )

            # Link current job to this dataset version (not creator).
            metastore.link_dataset_version_to_job(
                dataset_version.id,
                self.job.id,
                is_creator=False,
            )

            # Log checkpoint event
            full_dataset_name = create_dataset_full_name(
                project.namespace.name, project.name, name, dataset_version.version
            )
            metastore.log_checkpoint_event(
                job_id=self.job.id,
                event_type=CheckpointEventType.DATASET_SAVE_SKIPPED,
                step_type=CheckpointStepType.DATASET_SAVE,
                run_group_id=self.job.run_group_id,
                dataset_name=full_dataset_name,
                checkpoint_hash=chain_hash,
                rerun_from_job_id=self.job.rerun_from_job_id,
            )

            return chain

        return None

    def _start_delta_retry_attempt(self, name: str) -> "Checkpoint | None":
        if not self._checkpoints_enabled or not any(
            source.delta_spec is not None and source.delta_spec.delta_retry
            for source in self._query.delta_sources()
        ):
            return None
        # Failed attempts keep this marker across reruns. Successful saves
        # retire it, even when an empty retry reuses the result version.
        attempt_hash = hashlib.sha256(f"delta_retry:{name}".encode()).hexdigest()
        metastore = self.session.catalog.metastore
        job_id = self.job.run_group_id or self.job.id
        return metastore.find_checkpoint(
            job_id, attempt_hash
        ) or metastore.get_or_create_checkpoint(job_id, attempt_hash)

    def _handle_delta(
        self,
        name: str,
        version: str | None,
        project: Project,
        description: str | None,
        attrs: list[str] | None,
        update_version: str | None,
        kwargs: dict,
        retry_salt: str = "",
        chain_hash: str | None = None,
        params_hash: str | None = None,
    ) -> "DataChain | None":
        """Try to save as a delta dataset.

        Returns:
            A DataChain if delta logic could handle it, otherwise None to fall back
            to the regular save path (e.g., on first dataset creation).
        """
        from datachain.delta import delta_retry_update

        from .datasets import read_dataset

        if not self.delta or not name:
            return None

        result_ds, dependencies, has_changes = delta_retry_update(
            self,
            project.namespace.name,
            project.name,
            name,
            retry_salt=retry_salt,
        )

        # Case 1: delta produced a new dataset
        if result_ds:
            result_schema = result_ds.signals_schema.clone_without_sys_signals()
            saved_schema = (
                SignalSchema(
                    {"sys": self.signals_schema.values["sys"]} | result_schema.values
                )
                if "sys" in self.signals_schema.values
                else result_schema
            )
            saved = self._evolve(
                query=result_ds._query.save(
                    name=name,
                    version=version,
                    project=project,
                    feature_schema=result_schema.serialize(),
                    dependencies=dependencies,
                    description=description,
                    attrs=attrs,
                    update_version=update_version,
                    **kwargs,
                ),
                signal_schema=saved_schema,
            )
            if params_hash is not None:
                assert saved.version is not None
                full_dataset_name = create_dataset_full_name(
                    project.namespace.name, project.name, name, saved.version
                )
                self.session.catalog.metastore.log_checkpoint_event(
                    job_id=self.job.id,
                    event_type=CheckpointEventType.DATASET_SAVE_COMPLETED,
                    step_type=CheckpointStepType.DATASET_SAVE,
                    run_group_id=self.job.run_group_id,
                    dataset_name=full_dataset_name,
                    checkpoint_hash=chain_hash,
                    details={"delta_params_hash": params_hash},
                )
            return saved

        # Case 2: no changes → reuse last version
        if not has_changes:
            # sources have not been changed so new version of resulting dataset
            # would be the same as previous one. To avoid duplicating exact
            # datasets, we won't create new version of it and we will return
            # current latest version instead.
            result = read_dataset(
                name,
                namespace=project.namespace.name,
                project=project.name,
                **{"session": self.session, **kwargs},
            )
            starting_step = result._query.starting_step
            if starting_step is not None:
                metastore = self.session.catalog.metastore
                metastore.record_dataset_version_access(
                    starting_step.dataset,
                    starting_step.dataset_version,
                )
                metastore.link_dataset_version_to_job(
                    starting_step.dataset.get_version(starting_step.dataset_version).id,
                    self.job.id,
                    is_creator=False,
                )
            return result

        # Case 3: first creation of dataset
        return None

    def apply(self, func, *args, **kwargs):
        """Apply any function to the chain.

        Useful for reusing in a chain of operations.

        Example:
            ```py
            import datachain as dc
            def parse_stem(chain):
                return chain.map(
                    lambda file: file.get_file_stem()
                    output={"stem": str}
                )

            chain = (
                dc.read_storage("s3://my-bucket")
                .apply(parse_stem)
                .filter(C("stem").glob("*cat*"))
            )
            ```
        """
        return func(self, *args, **kwargs)

    def map(
        self,
        func: Callable | BoundSpec | None = None,
        params: str | Sequence[str] | None = None,
        output: OutputType = None,
        **signal_map: Any,
    ) -> "Self":
        """Apply a function to each row to create new signals. The function should
        return a new object for each row. It returns a chain itself with new signals.

        Input-output relationship: 1:1. For lists of rows per call, use
        `batch_map()`.

        Parameters:
            func: Function applied to each row.
            params: List of column names used as input for the function. Default
                    is taken from function signature.
            output: Dictionary defining new signals and their corresponding types.
                    Default type is taken from function signature. Default can be also
                    taken from kwargs - **signal_map (see below).
                    If signal name is defined using signal_map (see below) only a single
                    type value can be used.
            **signal_map: kwargs can be used to define `func` together with its return
                    signal name in format of `map(my_sign=my_func)`. This helps define
                    signal names and functions in a nicer way.

        Example:
            Using signal_map and single type in output:
            ```py
            chain = chain.map(value=lambda name: name[:-4] + ".json", output=str)
            chain.save("new_dataset")
            ```

            Using func and output as a map:
            ```py
            chain = chain.map(
                lambda name: name.split("."), output={"stem": str, "ext": str}
            )
            chain.save("new_dataset")
            ```

            Defining multiple signals in one call (single UDF stage, both
            functions run per row, no intermediate column materialized):
            ```py
            chain = chain.map(stem=lambda name: name[:-4], ext=lambda name: name[-3:])
            chain.save("new_dataset")
            ```
        """
        return self._map(func, params, output, signal_map)

    def batch_map(
        self,
        func: Callable | None = None,
        params: str | Sequence[str] | None = None,
        output: OutputType = None,
        *,
        batch: int,
        **signal_map: Any,
    ) -> "Self":
        """Apply a function to batches of rows to create new signals, with one
        result per input row. Use it for vectorized calls, such as model inference
        on many inputs at once. Existing columns are kept, as in `map()`.

        Input-output relationship: N:N

        Each column parameter receives a list of up to `batch` values, even with
        `batch=1`; the last batch can be shorter. Resources from `setup()` are
        passed unchanged. The function returns `list[T]` or `Iterator[T]` with one
        result per input row, in input order; any other number of results raises
        `UdfError`.

        Delta updates and checkpoint recovery can group rows differently, so each
        row's result must not depend on the other rows in its batch. Under this
        rule, a rerun with a different `batch` reuses completed results.

        With `settings(prefetch=N)`, up to N batches download at a time, the files
        of each batch one after another, and up to 2N+1 batches can be on local
        disk per process. `settings(batch_size=...)` sets database insert
        buffering, not the call size.

        Parameters:
            func: Function or `BatchMapper` applied to each batch.
            params: Input column names. Default is taken from function signature.
            output: Output types of one row. Default is `T` from a `list[T]` or
                    `Iterator[T]` return annotation, so an embedding function
                    returning `list[list[float]]` creates a `list[float]` column.
            batch: Maximum number of rows per call. Required.
            **signal_map: Functions keyed by output signal name, as in `map()`.

        Example:
            ```py
            def double(value: list[int]) -> list[int]:
                return [v * 2 for v in value]

            chain = chain.batch_map(doubled=double, batch=32)
            ```
        """
        if isinstance(batch, bool) or not isinstance(batch, int) or batch < 1:
            raise DataChainParamsError("batch_map() batch must be a positive integer")
        return self._map(func, params, output, signal_map, batch=batch)

    def _add_udf(
        self,
        udf_obj: Mapper,
        batch: int | None = None,
        mask_col: str | None = None,
        base_schema: SignalSchema | None = None,
    ) -> "Self":
        sys_schema = SignalSchema({"sys": Sys})
        input_schema = (
            SignalSchema(
                {k: v for k, v in self.signals_schema.values.items() if k != mask_col}
            )
            if mask_col is not None
            else self.signals_schema
        )
        return self._evolve(
            query=self._query.add_signals(
                udf_obj.to_udf_wrapper(
                    self._settings.batch_size, batch=batch, settings=self._settings
                ),
                input_schema=input_schema,
                mask_col=mask_col,
                **self._settings.to_dict(),
            ),
            signal_schema=sys_schema
            | (base_schema if base_schema is not None else input_schema)
            | udf_obj.output,
        )

    def fill_map(
        self,
        *,
        where: ColumnExpr | Func | None = None,
        **signal_map: Any,
    ) -> "Self":
        """Python counterpart to `fillna()` — compute signals only where needed.

        Runs functions only on matching rows and keeps existing values untouched,
        avoiding redundant compute/LLM calls. For constant scalar defaults, use
        the vectorized `fillna()` instead.

        - `where=None`: fills `None` (and `NaN` for `float`) in one existing
          column, or runs on all rows for new columns.
        - `where=<expr>`: runs where `True`; else keeps value (or `None` / empty
          collection if new). In multi-signal calls, functions can read earlier
          outputs from the same call, but cannot read their own target column.

        Example:
            ```py
            chain = dc.read_values(
                query=["hi",     "hello", "hey"],
                label=["cached", None,    "old"],
                score=[0.9,      None,    0.2],
            )
            chain = chain.fill_map(label=lambda query: f"new:{query}")
            # label: ["cached", "new:hello", "old"]

            chain = chain.fill_map(
                where=C("score") < 0.5, label=lambda query: f"retry:{query}"
            )
            # label: ["cached", "new:hello", "retry:hey"]
            ```
        """
        from .fill_map import fill_map_chain

        return fill_map_chain(self, where=where, **signal_map)

    def _map(
        self,
        func: Callable | BoundSpec | None,
        params: str | Sequence[str] | None,
        output: OutputType,
        signal_map: dict[str, Any],
        batch: int | None = None,
    ) -> "Self":
        target_class = BatchMapper if batch is not None else Mapper
        method = "batch_map" if batch is not None else "map"
        for name, fn in signal_map.items():
            if callable(fn) or isinstance(fn, (UDFBase, BoundSpec)):
                continue
            if name == "batch" and batch is None:
                hint = "Use batch_map(..., batch=N) for batched calls."
            elif name == "batch_size":
                hint = (
                    "Use batch_map(..., batch=N) for UDF batching; "
                    "settings(batch_size=N) controls database insert buffering."
                )
            elif name in {"parallel", "prefetch", "prefetch_bytes", "cache", "workers"}:
                hint = f"Use settings({name}=...) before {method}()."
            else:
                hint = "Named outputs must be functions or UDF instances."
            raise DataChainParamsError(
                f"{method}() entry {name!r} is not callable. {hint}"
            )
        for fn in (func, *signal_map.values()):
            if (
                isinstance(fn, Mapper) and fn.is_input_batched != (batch is not None)
            ) or (
                batch is not None
                and isinstance(fn, UDFBase)
                and not isinstance(fn, BatchMapper)
            ):
                raise DataChainParamsError(
                    f"{method}() requires a {target_class.__name__} instance; "
                    "use map() with Mapper or batch_map() with BatchMapper"
                )
            if (
                batch is None
                and (not isinstance(fn, UDFBase) or isinstance(fn, Mapper))
                and inspect.isgeneratorfunction(
                    fn.process if isinstance(fn, Mapper) else fn
                )
            ):
                raise DataChainParamsError(
                    "map() expects one result per input row (1:1), not a generator "
                    "function. Use .flat_map() to emit multiple rows while keeping "
                    "parent columns, or .gen() to replace columns."
                )
        if len(signal_map) > 1:
            udf_obj = self._build_multi_signal_mapper(
                func, params, output, signal_map, batch=batch
            )
        else:
            udf_obj = self._udf_to_obj(target_class, func, params, output, signal_map)
        return self._add_udf(udf_obj, batch=batch)

    def _build_multi_signal_mapper(
        self,
        func: Callable | BoundSpec | None,
        params: str | Sequence[str] | None,
        output: OutputType,
        signal_map: dict[str, Callable | BoundSpec | UDFBase],
        batch: int | None = None,
    ) -> "Mapper":
        """Build a single Mapper that runs all functions in `signal_map` per row."""
        method = "batch_map" if batch is not None else "map"
        if func is not None:
            raise DataChainParamsError(
                f"{method}() can't combine 'func' with multiple signal kwargs"
            )
        if output is not None:
            raise DataChainParamsError(
                f"{method}() can't combine 'output' with multiple signal kwargs; "
                "use function return-type annotations instead"
            )
        if params is not None:
            raise DataChainParamsError(
                f"{method}() can't combine 'params' with multiple signal kwargs; "
                "each function's parameter names are matched to chain columns "
                "individually. For nested columns (e.g. 'file.path'), extract "
                "to a top-level column with a single .map() first."
            )

        for k, v in signal_map.items():
            if isinstance(v, BoundSpec) and v.output_count != 1:
                raise DataChainParamsError(
                    f"{method}() entry {k!r} produces {v.output_count} outputs; "
                    f"multi-signal .{method}() only supports one output per entry. "
                    f"Use a single .{method}(...) with output={{...}} to name all "
                    "columns"
                )
            if not isinstance(v, BoundSpec):
                sig_target = v.process if isinstance(v, UDFBase) else v
                anno = _resolve_annotation(
                    inspect.signature(sig_target).return_annotation, sig_target
                )
                if anno is not inspect.Signature.empty and get_origin(anno) is tuple:
                    raise DataChainParamsError(
                        f"{method}() entry {k!r} returns a tuple of "
                        f"{len(get_args(anno))} values; multi-signal .{method}() only "
                        f"supports one output per entry. Use a single .{method}(...) "
                        "with output={...} to name all columns"
                    )

        bound_columns: dict[str, list[str]] = {}
        for k, v in signal_map.items():
            if isinstance(v, BoundSpec):
                bound_columns[k] = v.input_columns()
        bound_signal_map: dict[str, Callable | UDFBase] = {
            k: self._bind_udf_settings(v, BatchMapper if batch is not None else Mapper)
            for k, v in signal_map.items()
        }
        multi_mapper = _MultiSignalMapper(
            bound_signal_map, bound_columns=bound_columns, batched=batch is not None
        )
        output_dict: dict[str, Any] = {}
        batch_params: dict[str, dict[str, Any]] = {}
        for name, fn in bound_signal_map.items():
            sig_target = fn.process if isinstance(fn, UDFBase) else fn
            anno = _resolve_annotation(
                inspect.signature(sig_target).return_annotation, sig_target
            )
            if batch is not None:
                input_types, types, _, annotated = UdfSignature._func_signature(
                    self.name or "", fn, is_batch_map=True
                )
                batch_params[name] = (
                    _param_column_types(bound_columns[name], input_types, True)
                    if name in bound_columns
                    else input_types
                )
                if isinstance(types, tuple):
                    raise DataChainParamsError(
                        f"{method}() entry {name!r} must produce one output per row"
                    )
                anno = types[0] if annotated else inspect.Signature.empty
            output_dict[name] = (
                anno
                if anno is not inspect.Signature.empty
                else UdfSignature.DEFAULT_RETURN_TYPE
            )
        if batch is not None:
            self._validate_batch_map_params(output_dict, batch_params)
        return self._udf_to_obj(
            Mapper,
            multi_mapper,
            params=multi_mapper.combined_params,
            output=output_dict,
            signal_map={},
        )

    def _validate_batch_map_params(self, output, params):
        input_schema = self.signals_schema | SignalSchema(output)
        for input_types in params.values():
            input_schema.slice(
                {
                    param: Any if anno is inspect.Parameter.empty else anno
                    for param, anno in input_types.items()
                },
                self._setup,
                is_batch=True,
            )

    def flat_map(
        self,
        func: Callable | Generator | BoundSpec | None = None,
        params: str | Sequence[str] | None = None,
        output: OutputType = None,
        *,
        keep_empty: bool = False,
        index: str | None = None,
        **signal_map,
    ) -> "Self":
        """Expand each row into 0 or more rows while keeping all parent columns.

        Input-output relationship: 1:N. The function may yield items or return a
        `list[T]`. Use `keep_empty=True` to retain parent rows that produce 0
        items (output columns become `None`, or `[]`/`{}` for collections), and
        `index="col"` to add a 0-based per-parent item index. For schema-replacing
        1:N expansion, use `gen()`.

        Example:
            ```py
            def tokenize(text: str) -> list[str]:
                return text.split()

            chain = chain.flat_map(token=tokenize, index="pos")
            ```
        """
        from .flat_map import apply_flat_map

        return apply_flat_map(
            self,
            func=func,
            params=params,
            output=output,
            keep_empty=keep_empty,
            index=index,
            signal_map=signal_map,
        )

    def gen(
        self,
        func: Callable | Generator | None = None,
        params: str | Sequence[str] | None = None,
        output: OutputType = None,
        **signal_map,
    ) -> "Self":
        r"""Apply a function to each row to create new rows (with potentially new
        signals). The function needs to return a new objects for each of the new rows.
        It returns a chain itself with new signals.

        Input-output relationship: 1:N

        This method is similar to `map()`, uses the same list of parameters, but with
        one key differences: It produces a sequence of rows for each input row (like
        extracting multiple file records from a single tar file or bounding boxes from a
        single image file).

        Example:
            ```py
            chain = chain.gen(
                line=lambda file: [l for l in file.read().split("\n")],
                output=str,
            )
            chain.save("new_dataset")
            ```
        """
        udf_obj = self._udf_to_obj(Generator, func, params, output, signal_map)
        udf_obj.delta_key, udf_obj.delta_key_presence = self._delta_key_columns(
            udf_obj.output
        )
        return self._evolve(
            query=self._query.generate(
                udf_obj.to_udf_wrapper(
                    self._settings.batch_size, settings=self._settings
                ),
                input_schema=self.signals_schema,
                **self._settings.to_dict(),
            ),
            signal_schema=SignalSchema({"sys": Sys}) | udf_obj.output,
        )

    def _delta_key_specs(self) -> list[tuple[list[str], list[str]]]:
        """Source and result key fields of each delta source, unless unsafe."""
        if self.delta_unsafe:
            return []
        specs = []
        for source in self._query.delta_sources():
            spec = source.delta_spec
            assert spec is not None
            on = [spec.on] if isinstance(spec.on, str) else list(spec.on)
            result_on = spec.right_on or spec.on
            specs.append(
                (on, [result_on] if isinstance(result_on, str) else list(result_on))
            )
        return specs

    def _delta_key_columns(
        self, output: SignalSchema
    ) -> tuple[list[tuple[str, str]], list[tuple[KeyPresence, KeyPresence]]]:
        """Input/output key columns and optional-model presence a `gen` must keep."""
        pairs: list[tuple[str, str]] = []
        presence: list[tuple[KeyPresence, KeyPresence]] = []
        for on, result_on in self._delta_key_specs():
            for key in (on, result_on):  # the key may already be renamed
                try:
                    columns, present = _paired_key_columns(
                        self.signals_schema, key, output, result_on
                    )
                    pairs.extend(columns)
                    presence.extend(present)
                    break
                except (SignalResolvingError, DataChainParamsError):
                    continue
        return list(dict.fromkeys(pairs)), list(dict.fromkeys(presence))

    @delta_disabled
    def agg(
        self,
        /,
        func: Callable | None = None,
        partition_by: PartitionByType | None = None,
        params: str | Sequence[str] | None = None,
        output: OutputType = None,
        **signal_map: Callable,
    ) -> "Self":
        """Aggregate rows using `partition_by` statement and apply a function to the
        groups of aggregated rows. The function needs to return new objects for each
        group of the new rows. It returns a chain itself with new signals.

        Input-output relationship: N:M

        For fixed-size inference batches preserving input rows and columns,
        use batch_map() instead.

        This method bears similarity to `gen()` and `map()`, employing a comparable set
        of parameters, yet differs in two crucial aspects:

        1. The `partition_by` parameter: This specifies the column name or a list of
           column names that determine the grouping criteria for aggregation.
        2. Group-based UDF function input: Instead of individual rows, the function
           receives a list of all rows within each group defined by `partition_by`.

        If `partition_by` is not set or is an empty list, all rows will be placed
        into a single group.

        Parameters:
            func: Function applied to each group of rows.
            partition_by: Column name(s) to group by. If None, all rows go
                into one group.
            params: List of column names used as input for the function. Default is
                taken from function signature.
            output: Dictionary defining new signals and their corresponding types.
                Default type is taken from function signature.
            **signal_map: kwargs can be used to define `func` together with its return
                signal name in format of `agg(result_column=my_func)`.

        Examples:
            Basic aggregation with lambda function:
            ```py
            chain = chain.agg(
                total=lambda category, amount: [sum(amount)],
                output=float,
                partition_by="category",
            )
            chain.save("new_dataset")
            ```

            An alternative syntax, when you need to specify a more complex function:
            ```py
            # It automatically resolves which columns to pass to the function
            # by looking at the function signature.
            def agg_sum(
                file: list[File], amount: list[float]
            ) -> Iterator[tuple[File, float]]:
                yield file[0], sum(amount)

            chain = chain.agg(
                agg_sum,
                output={"file": File, "total": float},
                # Alternative syntax is to use `C` (short for Column) to specify
                # a column name or a nested column, e.g. C("file.path").
                partition_by=C("category"),
            )
            chain.save("new_dataset")
            ```

            Using complex signals for partitioning (`File` or any Pydantic `BaseModel`):
            ```py
            def my_agg(files: list[File]) -> Iterator[tuple[File, int]]:
                yield files[0], sum(f.size for f in files)

            chain = chain.agg(
                my_agg,
                params=("file",),
                output={"file": File, "total": int},
                partition_by="file",  # Column referring to all sub-columns of File
            )
            chain.save("new_dataset")
            ```

            Aggregating all rows into a single group (when `partition_by` is not set):
            ```py
            chain = chain.agg(
                total_size=lambda file, size: [sum(size)],
                output=int,
                # No partition_by specified - all rows go into one group
            )
            chain.save("new_dataset")
            ```

            Multiple partition columns:
            ```py
            chain = chain.agg(
                total=lambda category, subcategory, amount: [sum(amount)],
                output=float,
                partition_by=["category", "subcategory"],
            )
            chain.save("new_dataset")
            ```
        """
        if partition_by is not None:
            # Convert string partition_by parameters to Column objects
            if isinstance(partition_by, (str, Function, ColumnExpr)):
                list_partition_by = [partition_by]
            else:
                list_partition_by = list(partition_by)

            processed_partition_columns: list[ColumnExpr] = []
            for col in list_partition_by:
                if isinstance(col, str):
                    columns = self.signals_schema.db_signals(name=col, as_columns=True)
                    if not columns:
                        raise SignalResolvingError([col], "is not found")
                    processed_partition_columns.extend(cast("list[Column]", columns))
                elif isinstance(col, Function):
                    column = col.get_column(self.signals_schema)
                    processed_partition_columns.append(column)
                else:
                    # Assume it's already a ColumnExpr
                    processed_partition_columns.append(col)

            processed_partition_by = processed_partition_columns
        else:
            processed_partition_by = []

        udf_obj = self._udf_to_obj(Aggregator, func, params, output, signal_map)
        return self._evolve(
            query=self._query.generate(
                udf_obj.to_udf_wrapper(self._settings.batch_size),
                partition_by=processed_partition_by,
                is_aggregator=True,
                input_schema=self.signals_schema,
                **self._settings.to_dict(),
            ),
            signal_schema=SignalSchema({"sys": Sys}) | udf_obj.output,
        )

    def _udf_to_obj(
        self,
        target_class: type[UDFObjT],
        func: Callable | BoundSpec | UDFObjT | None,
        params: str | Sequence[str] | None,
        output: OutputType,
        signal_map: Mapping[str, Callable | BoundSpec | UDFBase],
        *,
        allow_list_return: bool = False,
    ) -> UDFObjT:
        is_batch = target_class.is_input_batched
        is_generator = target_class.is_output_batched
        name = self.name or ""

        bound_specs: list[BoundSpec] = [
            s for s in (func, *signal_map.values()) if isinstance(s, BoundSpec)
        ]
        if bound_specs:
            if params is not None:
                raise DataChainParamsError(
                    "params= cannot be used with a BoundSpec (e.g. datachain.llm); "
                    "pass input columns to the spec directly"
                )
            params = self._bound_udf_params(func, signal_map)
        bound_func = self._bind_udf_settings(func, target_class)
        bound_signal_map = {
            k: self._bind_udf_settings(v, target_class) for k, v in signal_map.items()
        }

        sign = UdfSignature.parse(
            name,
            bound_signal_map,
            bound_func,
            params,
            output,
            is_generator,
            is_batch_map=issubclass(target_class, BatchMapper),
            allow_list_return=allow_list_return,
        )
        for spec in bound_specs:
            spec.validate_output(sign.output_schema, is_generator=is_generator)
        DataModel.register(list(sign.output_schema.values.values()))

        params_schema = self.signals_schema.slice(
            sign.params, self._setup, is_batch=is_batch
        )

        return target_class._create(sign, params_schema)

    def _bind_udf_settings(self, func, target_class):
        """Resolve a `BoundSpec` (e.g. a `datachain.llm` operation) into a concrete
        callable, handing it the chain settings and target verb via a `BindContext`
        so it can pick up `settings(llm=...)` and choose its shape from the verb.
        A UDF instance is copied, so each chain configures its own instance.
        """
        if isinstance(func, BoundSpec):
            return func.bind(BindContext(settings=self._settings, target=target_class))
        if isinstance(func, UDFBase):
            return copy.copy(func)
        return func

    @staticmethod
    def _bound_udf_params(func, signal_map) -> "Sequence[str] | None":
        """Input columns declared by a BoundSpec (e.g. `datachain.llm`), used when
        the verb is called without an explicit ``params=``. Lets a spec consume
        nested/dotted columns that can't be expressed as signature names.
        """
        for spec in (func, *signal_map.values()):
            if isinstance(spec, BoundSpec):
                return spec.input_columns()
        return None

    def _extend_to_data_model(self, method_name, *args, **kwargs):
        query_func = getattr(self._query, method_name)

        new_schema = self.signals_schema.resolve(*args)
        columns = new_schema.db_signals(as_columns=True)
        return query_func(*columns, **kwargs)

    @resolve_columns
    def order_by(self, *args, descending: bool = False) -> "Self":
        """Orders by specified set of columns.

        Parameters:
            descending (bool): Whether to sort in descending order or not.

        Example:
            ```py
            dc.order_by("similarity_score", descending=True).limit(10)
            ```

        Note:
            Order is not guaranteed when steps are added after an `order_by` statement.
            I.e. when using `read_dataset` an `order_by` statement should be used if
            the order of the records in the chain is important.
            Using `order_by` directly before `limit`, `to_list` and similar methods
            will give expected results.
            See https://github.com/datachain-ai/datachain/issues/477
            for further details.
        """
        resolved: list[Any] = []
        for arg in args:
            if isinstance(arg, str):
                name = arg
            elif isinstance(arg, Column):
                name = arg.name
            else:
                name = None
            wrapped = (
                self.signals_schema.order_by_column(name, descending=descending)
                if name is not None
                else None
            )
            if wrapped is not None:
                resolved.append(wrapped)
            elif descending:
                resolved.append(
                    sqlalchemy.desc(Column(arg) if isinstance(arg, str) else arg)
                )
            else:
                resolved.append(arg)

        return self._evolve(query=self._query.order_by(*resolved))

    @delta_disabled
    def distinct(  # type: ignore[override]
        self, *args: str | Column, **kwargs
    ) -> "Self":
        """Removes duplicate rows based on uniqueness of some input column(s)
        i.e if rows are found with the same value of input column(s), only one
        row is left in the result set.

        Example:
            ```py
            dc.distinct("file.path")
            dc.distinct(file_name=func.path.name(C("file.path")))
            ```
        """
        args = self._signal_names(args, "distinct()", named_expressions=True)
        if kwargs:
            return self._mutate("distinct()", **kwargs).distinct(*args, *kwargs)
        if not args:
            raise TypeError("distinct() expected at least 1 argument, got 0")

        # a union is atomic: dedup on the whole union, not a single arm slot
        roots = [self.signals_schema.multiarm_union_root(a) or a for a in args]
        return self._evolve(
            query=self._query.distinct(
                *self.signals_schema.resolve(*roots).db_signals()
            )
        )

    def select(self, *args: str | Column, **kwargs) -> "Self":
        """Select only a specified set of signals.

        Nested selections (e.g. ``"file.path"``) preserve the parent object by
        generating partial models rather than flattening into standalone fields.

        Example:
            ```py
            dc.select("file.path", "score")
            dc.select("file.path", file_name=func.path.name(C("file.path")))
            ```
        """
        args = self._signal_names(args, "select()", named_expressions=True)
        if kwargs:
            return self._mutate("select()", **kwargs).select(*args, *kwargs)
        if not args:
            return self
        new_schema = self.signals_schema.to_partial(*args)

        if "sys" in self.signals_schema.values and "sys" not in new_schema.values:
            new_schema = SignalSchema({"sys": self.signals_schema.values["sys"]}) | (
                new_schema
            )

        columns = new_schema.db_signals()
        return self._evolve(
            query=self._query.select(*columns),
            signal_schema=new_schema,
        )

    def select_except(self, *args: str | Column) -> "Self":
        """Select all signals except the specified ones.

        Supports excluding nested fields (e.g. ``"file.path"``), in which case a
        partial model is generated for the parent signal.

        Example:
            ```py
            dc.select_except("tmp_score")
            ```
        """
        if not args:
            return self

        args = self._signal_names(args, "select_except()")
        new_schema = self.signals_schema.select_except_signals(*args)

        columns = new_schema.db_signals()
        return self._evolve(
            query=self._query.select(*columns),
            signal_schema=new_schema,
        )

    @delta_disabled  # type: ignore[arg-type]
    def group_by(  # noqa: C901, PLR0912, PLR0915
        self,
        *args: Any,
        partition_by: (
            str | Func | ColumnExpr | Sequence[str | Func | ColumnExpr] | None
        ) = None,
        **kwargs: Func,
    ) -> "Self":
        """Group rows by specified set of signals and return new signals
        with aggregated values.

        The supported functions:
           count(), count_distinct(), sum(), avg(), min(), max(),
           arg_max(), arg_min(), stddev(), any_value(), collect(), concat(),
           xor_agg()

        Example:
            ```py
            chain = chain.group_by(
                cnt=func.count(),
                partition_by=("file_source", "file_ext"),
            )
            ```

            Using complex signals:
            ```py
            chain = chain.group_by(
                total_size=func.sum("file.size"),
                count=func.count(),
                partition_by="file",  # Uses column name, expands to File's unique keys
            )
            ```
        """
        if args:
            if isinstance(args[0], Func):
                raise self._named_expression_error("group_by()", args[0])
            raise DataChainParamsError(
                "group_by() does not accept positional arguments "
                f"of type {type(args[0]).__name__}; pass grouping columns with "
                "`partition_by=` and aggregate expressions as keyword arguments"
            )

        if partition_by is None:
            partition_by = []
        elif isinstance(partition_by, (str, Func, ColumnExpr)):
            partition_by = [partition_by]
        else:
            partition_by = list(partition_by)

        validate_window_placement("group_by", *partition_by, *kwargs.values())

        partition_by_columns: list[Column] = []
        seen_partition_cols: set[str] = set()

        def add_partition_col(column: Column) -> None:
            # a union's leaves share one enclosing _type_tag; add each column once
            if column.name not in seen_partition_cols:
                seen_partition_cols.add(column.name)
                partition_by_columns.append(column)

        signal_columns: list[Column] = []
        schema_fields: dict[str, DataType] = {}
        keep_columns: list[str] = []
        partial_fields: list[str] = []  # Track specific fields for partial creation
        schema_partition_by: list[str] = []
        # Start counter past any existing gr_N columns and kwargs to avoid collisions
        partition_counter = 0
        for name in (*self.signals_schema.values, *kwargs):
            if name.startswith("gr_"):
                try:
                    partition_counter = max(partition_counter, int(name[3:]) + 1)
                except ValueError:
                    pass

        # a union is atomic, and C('v.int') means the same as 'v.int' here
        partition_by = [
            root
            if isinstance(col, Column)
            and (root := self.signals_schema.multiarm_union_root(col.name)) is not None
            else col
            for col in partition_by
        ]

        for col in partition_by:
            if isinstance(col, str):
                # a union is atomic: partition by the whole union, not one arm
                union_root = self.signals_schema.multiarm_union_root(col)
                if union_root is not None:
                    col = union_root
                columns = self.signals_schema.db_signals(name=col, as_columns=True)
                if not columns:
                    raise SignalResolvingError([col], "is not found")
                for leaf in cast("list[Column]", columns):
                    add_partition_col(leaf)
                    # GROUP BY the ancestor sentinel so the result keeps _type_tag.
                    sentinel = self.signals_schema.enclosing_type_tag(leaf.name)
                    if sentinel:
                        add_partition_col(Column(sentinel))

                # For nested field references (e.g., "nested.level1.name"),
                # we need to distinguish between:
                # 1. References to fields within a complex signal (create partials)
                # 2. Deep nested references that should be flattened
                if "." in col:
                    # Split the column reference to analyze it
                    parts = col.split(".")
                    parent_signal = parts[0]
                    parent_type = self.signals_schema.values.get(parent_signal)

                    if ModelStore.is_partial(parent_type):
                        if parent_signal not in keep_columns:
                            keep_columns.append(parent_signal)
                        partial_fields.append(col)
                        schema_partition_by.append(col)
                    else:
                        # BaseModel or other - add flattened columns directly
                        for column in cast("list[Column]", columns):
                            col_type = self.signals_schema.get_column_type(column.name)
                            schema_fields[column.name] = col_type
                        schema_partition_by.append(col)
                else:
                    # simple signal - but we need to check if it's a complex signal
                    # complex signal - only include the columns used for partitioning
                    col_type = self.signals_schema.get_column_type(
                        col, with_subtree=True
                    )
                    if isinstance(col_type, type) and issubclass(col_type, BaseModel):
                        # Complex signal - add only the partitioning columns
                        for column in cast("list[Column]", columns):
                            col_type = self.signals_schema.get_column_type(column.name)
                            schema_fields[column.name] = col_type
                        schema_partition_by.append(col)
                    # Simple signal - keep the entire signal
                    else:
                        if col not in keep_columns:
                            keep_columns.append(col)
                        schema_partition_by.append(col)
            elif isinstance(col, Function):
                label = col.col_label
                if not label:
                    label = f"gr_{partition_counter}"
                    partition_counter += 1
                column = col.get_column(self.signals_schema, label=label)
                add_partition_col(column)
                signal_columns.append(column)
                schema_fields[column.name] = column.type.python_type
            elif isinstance(col, ColumnExpr):
                col_label = f"gr_{partition_counter}"
                partition_counter += 1
                enriched = self.signals_schema.enrich_expr_types(col)
                labeled = cast("Column", enriched.label(col_label))
                inferred = sql_to_python(enriched)
                add_partition_col(labeled)
                signal_columns.append(labeled)
                schema_fields[col_label] = inferred
            else:
                raise DataChainColumnError(
                    col,
                    (
                        f"partition_by column {col} has type {type(col)}"
                        " but expected str, Function, or ColumnExpr"
                    ),
                )

        if not kwargs:
            raise ValueError("At least one column should be provided for group_by")

        partition_output_names = {c.name for c in signal_columns}
        overlap = partition_output_names & set(kwargs.keys())
        if overlap:
            name = next(iter(overlap))
            raise DataChainColumnError(
                name,
                f"partition_by name '{name}' conflicts with aggregation column name",
            )

        for col_name, func in kwargs.items():
            if not isinstance(func, Func):
                raise DataChainColumnError(
                    col_name,
                    f"Column {col_name} has type {type(func)} but expected Func object",
                )
            column = func.get_column(self.signals_schema, label=col_name)
            signal_columns.append(column)
            schema_fields[col_name] = func.get_result_type(self.signals_schema)

        signal_schema = self.signals_schema.group_by(
            schema_partition_by, signal_columns
        )

        return self._evolve(
            query=self._query.group_by(signal_columns, partition_by_columns),
            signal_schema=signal_schema,
        )

    def mutate(self, *args, **kwargs) -> "Self":
        """Create or modify signals based on existing signals.

        This method is vectorized and more efficient compared to map(), and it does not
        extract or download any data from the internal database. However, it can only
        utilize predefined built-in functions and their combinations.

        Supported functions:
           Numerical:   +, -, *, /, rand(), avg(), count(), func(),
                        greatest(), least(), max(), min(), sum()
           String:      length(), split(), replace(), regexp_replace()
           Filename:    name(), parent(), file_stem(), file_ext()
           Array:       length(), sip_hash_64(), euclidean_distance(),
                        cosine_distance()
           Window:      row_number(), rank(), dense_rank(), first()

        Example:
        ```py
         dc.mutate(
            area=Column("image.height") * Column("image.width"),
            extension=file_ext(Column("file.path")),
            dist=cosine_distance(embedding_text, embedding_image)
        )
        ```

        Window function example:
        ```py
        window = func.window(partition_by="file.parent", order_by="file.size")
        dc.mutate(
            row_number=func.row_number().over(window),
        )
        ```

        This method can be also used to rename signals. If the Column("name") provided
        as value for the new signal - the old signal will be dropped. Otherwise a new
        signal is created. Exception, if the old signal is nested one (e.g.
        `C("file.path")`), it will be kept to keep the object intact.

        Example:
        ```py
         dc.mutate(
            newkey=Column("oldkey") # drops oldkey
        )
        ```

        ```py
         dc.mutate(
            size=Column("file.size") # keeps `file.size`
        )
        ```
        """
        if args:
            raise self._named_expression_error("mutate()", args[0])
        return self._mutate("mutate()", **kwargs)

    def fillna(self, value: Any = None, /, **col_defaults: Any) -> "Self":
        """Replace missing values (`None`, or `NaN` for `float`) with constant defaults.

        Vectorized over `bool`, `int`, `float`, and `str` columns. Pass
        per-column defaults, a positional default for all matching columns, or
        both. For computed defaults or complex types, use `fill_map()`.

        Example:
            ```py
            chain = dc.read_values(
                count=[1,    None],
                limit=[None, 2],
                label=["ok", None],
            )
            chain.fillna(label="unknown")
            # label: ["ok", "unknown"]

            chain.fillna(0)
            # count: [1, 0], limit: [0, 2], label: ["ok", None]

            chain.fillna(0, limit=-1, label="n/a")
            # count: [1, 0], limit: [-1, 2], label: ["ok", "n/a"]
            ```
        """
        from .fill_map import fillna_chain

        return fillna_chain(self, value, **col_defaults)

    def _resolve_arm_columns(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """``kwargs`` with readable arm columns (``C("block.name")``) arm-qualified."""
        resolved_kwargs = dict(kwargs)
        for col_name, expr in kwargs.items():
            if (
                isinstance(expr, Column)
                and (resolved := self.signals_schema.resolve_arm_path(expr.name))
                is not None
            ):
                resolved_kwargs[col_name] = Column(ColumnMeta.to_db_name(resolved))
        return resolved_kwargs

    def _has_delta_key(self, key: str) -> bool:
        try:
            self.signals_schema.get_column_type(key, with_subtree=True)
        except SignalResolvingError:
            return False
        return True

    def _check_delta_key_mutation(self, method: str, kwargs: dict[str, Any]) -> None:
        db_kwargs = [
            (name, ColumnMeta.to_db_name(name), value) for name, value in kwargs.items()
        ]
        protected: list[tuple[str, set[str]]] = []
        for on, result_on in self._delta_key_specs():
            for key, result_key in zip(on, result_on, strict=True):
                path = ColumnMeta.to_db_name(result_key)
                source_path = ColumnMeta.to_db_name(key)
                protected.append((path, {path, source_path}))
                if source_path != path and not self._has_delta_key(result_key):
                    protected.append((source_path, {source_path}))
        for name, target, value in db_kwargs:
            for key, sources in protected:
                if key == target or key.startswith(target + DEFAULT_DELIMITER):
                    suffix = key[len(target) :]
                    unchanged = (
                        isinstance(value, Column) and value.name + suffix in sources
                    )
                elif target.startswith(key + DEFAULT_DELIMITER):
                    suffix = target[len(key) :]
                    unchanged = isinstance(value, Column) and any(
                        value.name == source + suffix for source in sources
                    )
                else:
                    continue
                if not unchanged:
                    raise delta_key_changed_error(name, method)

    def _check_delta_window_mutation(self, method: str, kwargs: dict[str, Any]) -> None:
        if (
            self.delta
            and not self.delta_unsafe
            and any(contains_window(expr) for expr in kwargs.values())
        ):
            raise NotImplementedError(
                f"Cannot use window functions in {method} with delta datasets - may"
                " cause inconsistency. Compute after save(), or set delta_unsafe=True"
                " on every participating delta source to allow this operation."
            )

    def _mutate(self, method: str, **kwargs) -> "Self":
        from sqlalchemy.sql.sqltypes import NullType

        self._check_delta_key_mutation(method, kwargs)
        self._check_delta_window_mutation(method, kwargs)

        primitives = (bool, str, int, float)

        try:
            kwargs = self._resolve_arm_columns(kwargs)

            for col_name, expr in kwargs.items():
                if not isinstance(expr, (*primitives, Column, Func)):
                    if not isinstance(expr, ColumnExpr):
                        raise DataChainColumnError(
                            col_name,
                            f"{method} value has type {type(expr)} but expected "
                            "bool, str, int, float, Column, Func, or ColumnExpr",
                        )
                    expr = self.signals_schema.enrich_expr_types(expr)
                    if isinstance(expr.type, NullType):
                        raise DataChainColumnError(
                            col_name,
                            f"{method} cannot infer type for expression {expr}",
                        )
                    kwargs[col_name] = expr

            mutated = {}
            schema = self.signals_schema
            for name, value in kwargs.items():
                if isinstance(value, Column):
                    # renaming existing column
                    signals = cast(
                        "list[Column]",
                        schema.db_signals(name=value.name, as_columns=True),
                    )
                    for signal in signals:
                        mutated_name = signal.name.replace(value.name, name, 1)
                        mutated[mutated_name] = signal
                elif isinstance(value, Func):
                    # adding new signal
                    mutated[name] = value.get_column(schema)
                elif isinstance(value, primitives):
                    val = literal(value)
                    val.type = python_to_sql(type(value))()
                    mutated[name] = val  # type: ignore[assignment]
                else:
                    sql_type: Any = value.type
                    if not isinstance(sql_type, SQLType):
                        try:
                            sql_type = python_to_sql(sql_to_python(value))
                        except TypeError:
                            sql_type = None

                    # python_to_sql has no mapping for some expression types
                    # (e.g. enums resolve to a plain python type, dates raise);
                    # such expressions keep their raw type uncoerced
                    if _is_coercible_sql_type(sql_type):
                        # nullable physical type so ClickHouse keeps the NULL
                        if schema._expr_references_nullable(value):
                            sql_type = SQLType.as_nullable(sql_type)
                        value = sqlalchemy.type_coerce(value, sql_type)
                    mutated[name] = value  # type: ignore[assignment]

            new_schema = schema.mutate(kwargs)
        except SignalResolvingError as err:
            raise SignalResolvingError(None, f"{method} error - {err}") from err

        return self._evolve(
            query=self._query.mutate(new_schema=new_schema, **mutated),
            signal_schema=new_schema,
        )

    @property
    def _effective_signals_schema(self) -> "SignalSchema":
        """Effective schema used for user-facing API like to_list, to_pandas, etc."""
        signals_schema = self.signals_schema
        if not self._sys:
            return signals_schema.clone_without_sys_signals()
        return signals_schema

    def _leaf_values(
        self, *, include_hidden: bool = True, include_sentinels: bool = False
    ) -> Iterator[tuple[Any, ...]]:
        """Yields flattened rows of values as a tuple.

        Args:
            include_hidden: Whether to include hidden signals from the schema.
            include_sentinels: Whether to select the `_type_tag` discriminator
                column. Off by default; read reconstructs it from the leaf values.
        """
        db_signals = self._effective_signals_schema.db_signals(
            include_hidden=include_hidden, include_sentinels=include_sentinels
        )
        with self._query.ordered_select(*db_signals).as_iterable() as rows:
            yield from rows

    @internal
    def to_columnar_data_with_names(
        self,
        chunk_size: int = DEFAULT_PARQUET_CHUNK_SIZE,
        include_sentinels: bool = False,
    ) -> tuple[list[str], Iterator[list[list[Any]]]]:
        """Returns column names and the results as an iterator that provides chunks,
        with each chunk containing a list of columns, where each column contains a
        list of the row values for that column in that chunk. Useful for columnar data
        formats, such as parquet or other OLAP databases.

        ``include_sentinels`` keeps the ``_type_tag`` discriminator, which round-trip
        formats (parquet) need to reconstruct a multi-arm union.
        """
        headers, _ = self._effective_signals_schema.get_headers_with_length(
            include_sentinels=include_sentinels
        )
        column_names = [".".join(filter(None, header)) for header in headers]

        def column_chunks() -> Iterator[list[list[Any]]]:
            with safe_closing(
                self._leaf_values(include_sentinels=include_sentinels)
            ) as results_iter:
                for chunk in batched(results_iter, chunk_size):
                    yield (
                        [list(col) for col in zip(*chunk, strict=True)]
                        if column_names
                        else []
                    )

        return column_names, column_chunks()

    @overload
    def results(self) -> list[tuple[Any, ...]]: ...

    @overload
    def results(
        self, *, row_factory: Callable[[list[str], tuple[Any, ...]], _T]
    ) -> list[_T]: ...

    @overload
    def results(
        self,
        *,
        row_factory: Callable[[list[str], tuple[Any, ...]], _T],
        include_hidden: bool,
    ) -> list[_T]: ...

    @overload
    def results(self, *, include_hidden: bool) -> list[tuple[Any, ...]]: ...

    @internal
    def results(self, *, row_factory=None, include_hidden=True):
        """Return all rows, optionally built via ``row_factory``."""
        rows = self._leaf_values(include_hidden=include_hidden)
        if row_factory is None:
            return list(rows)
        names = self._effective_signals_schema.db_signals(
            include_hidden=include_hidden, include_sentinels=False
        )
        return [row_factory(names, row) for row in rows]

    def to_records(self) -> list[dict[str, Any]]:
        """Convert every row to a dictionary."""
        headers, _ = self._effective_signals_schema.get_headers_with_length()
        assert_unique_export_columns(headers, DEFAULT_DELIMITER)
        column_names = [DEFAULT_DELIMITER.join(filter(None, h)) for h in headers]
        return [dict(zip(column_names, row, strict=False)) for row in self.results()]

    def to_iter(
        self, *cols: str | Column
    ) -> IteratorGenerator[tuple[DataValue, ...], None, None]:
        """Yields rows of values, optionally limited to the specified columns.

        Args:
            *cols: Limit to the specified columns. String names and plain
                ``C("...")`` column references are supported. By default, all
                columns are selected.

        Yields:
            (tuple[DataType, ...]): Yields a tuple of items for each row.

        Example:
            Iterating over all rows:
            ```py
            for row in ds.to_iter():
                print(row)
            ```

            DataChain is iterable and can be used in a for loop directly which is
            equivalent to `ds.to_iter()`:
            ```py
            for row in ds:
                print(row)
            ```

            Iterating over all rows with selected columns:
            ```py
            for name, size in ds.to_iter("file.path", "file.size"):
                print(name, size)
            ```

            Iterating over a single column:
            ```py
            for (file,) in ds.to_iter("file.path"):
                print(file)
            ```
        """
        cols = self._signal_names(cols, "to_iter()")
        signals_schema = (
            self.signals_schema.resolve(*cols)
            if cols
            else self._effective_signals_schema
        )
        db_signals = signals_schema.db_signals()
        with self._query.ordered_select(*db_signals).as_iterable() as rows:
            if signals_schema.plain_columns() is not None:
                # plain scalars only: the db row already is the result
                yield from map(tuple, rows)
                return
            catalog, cache = self.session.catalog, self._settings.cache
            read = signals_schema.row_reader(cast("list[str]", db_signals))
            for row in rows:
                objs = read(row)
                signals_schema.set_file_streams(objs, catalog, cache)
                yield tuple(objs)

    def to_pytorch_lerobot(
        self,
        *,
        delta_timestamps: dict[str, list[float]] | None = None,
        tolerance_s: float = 1e-4,
        transform: Callable | None = None,
        missing: Literal["raise", "skip"] = "raise",
    ) -> "LeRobotDataset":
        """Return a lazy map-style PyTorch `LeRobotDataset` for LeRobot episodes.

        Raises `ValueError` if campaigns have mismatched `fps`/features or (when
        `missing="raise"`) if any selected episode has missing/empty `frames` or
        is missing a declared camera video (filter with
        `dc.func.array.length("issues") == 0`, or pass `missing="skip"` here or
        to `read_lerobot()`). Each sample includes `dc_uid`
        matching the source episode's `uid`; call `.order_by(...)` first for
        deterministic global frame `index` ordering. Enable `.settings(cache=True)`
        for shuffled remote `DataLoader` workloads.

        Parameters:
            delta_timestamps: Per-feature offsets in seconds. Clamps to episode
                bounds and adds `<key>_is_pad` masks.
            tolerance_s: Max timestamp alignment error in seconds.
            transform: Callable applied to each sample dict.
            missing: How to handle incomplete episodes (missing/empty `frames` or
                missing `videos.<cam>`): `"raise"` (default) raises `ValueError`;
                `"skip"` drops them with a warning.
        """
        from datachain.lib.lerobot_dataset import LeRobotDataset

        return LeRobotDataset(
            self,
            delta_timestamps,
            tolerance_s,
            transform,
            missing=missing,
        )

    def to_pytorch(
        self,
        transform=None,
        tokenizer=None,
        tokenizer_kwargs=None,
        num_samples=0,
        remove_prefetched: bool = False,
    ):
        """Convert to pytorch dataset format.

        Args:
            transform (Transform): Torchvision transforms to apply to the dataset.
            tokenizer (Callable): Tokenizer to use to tokenize text values.
            tokenizer_kwargs (dict): Additional kwargs to pass when calling tokenizer.
            num_samples (int): Number of random samples to draw for each epoch.
                This argument is ignored if `num_samples=0` (the default).
            remove_prefetched (bool): Whether to remove prefetched files after reading.

        Example:
            ```py
            from torch.utils.data import DataLoader
            loader = DataLoader(
                chain.select("file", "label").to_pytorch(),
                batch_size=16
            )
            ```
        """
        from datachain.torch import PytorchDataset

        if self._query.attached:
            chain = self
        else:
            chain = self.persist()
        assert chain.name is not None  # for mypy
        return PytorchDataset(
            chain.name,
            chain.version,
            catalog=self.session.catalog,
            transform=transform,
            tokenizer=tokenizer,
            tokenizer_kwargs=tokenizer_kwargs,
            num_samples=num_samples,
            dc_settings=chain._settings,
            remove_prefetched=remove_prefetched,
        )

    @delta_disabled
    def merge(
        self,
        right_ds: "DataChain",
        on: MergeColType | Sequence[MergeColType],
        right_on: MergeColType | Sequence[MergeColType] | None = None,
        inner=False,
        full=False,
        rname="right_",
        *,
        validate: MergeValidateType | None = None,
    ) -> "Self":
        """Merge two chains based on the specified criteria.

        Parameters:
            right_ds: Chain to join with.
            on: Predicate ("column.name", C("column.name"), or Func) or list of
                Predicates to join on. If both chains have the same predicates then
                this predicate is enough for the join. Otherwise, `right_on` parameter
                has to specify the predicates for the other chain.
            right_on: Optional predicate or list of Predicates for the `right_ds`
                to join.
            inner (bool): Whether to run inner join or outer join.
            full (bool): Whether to run full outer join.
            rname (str): Name prefix for conflicting signal names.
            validate: Optional key-uniqueness check: `"1:1"` / `"one_to_one"`
                (both sides), `"1:m"` / `"one_to_many"` (left), `"m:1"` /
                `"many_to_one"` (right), or `"m:m"` / `"many_to_many"` (no-op).
                Raises `DatasetMergeError` on duplicate non-`None` keys.

        Examples:
            ```py
            meta = meta_emd.merge(meta_pq, on=(C.name, C.emd__index),
                                  right_on=(C.name, C.pq__index))
            ```

            ```py
            imgs.merge(captions,
                       on=func.path.file_stem(imgs.c("file.path")),
                       right_on=func.path.file_stem(captions.c("file.path"))
            ```
        )
        """
        merged, _ = self._merge_with_renames(
            right_ds, on, right_on, inner, full, rname, validate
        )
        return merged

    def _merge_with_renames(
        self,
        right_ds: "DataChain",
        on: MergeColType | Sequence[MergeColType],
        right_on: MergeColType | Sequence[MergeColType] | None,
        inner: bool,
        full: bool,
        rname: str = "right_",
        validate: MergeValidateType | None = None,
    ) -> "tuple[Self, dict[str, str]]":
        right_ds, ops, validation = _prepare_merge_keys(
            self, right_ds, on, right_on, validate
        )

        # Note: merge drops sys signals from both sides, make sure to not include it
        # in the resulting schema
        signals_schema = self.signals_schema.clone_without_sys_signals()
        right_signals_schema = right_ds.signals_schema.clone_without_sys_signals()

        def _model_tags(schema: "SignalSchema") -> tuple[tuple[str, str], ...]:
            return tuple(
                (
                    ColumnMeta.to_db_name(k) + DEFAULT_DELIMITER + TYPE_TAG_FIELD,
                    arm_selector(v),
                )
                for k, v in schema.values.items()
                if ModelStore.is_pydantic(v)
            )

        merged, renames = signals_schema.merge_with_renames(
            right_signals_schema, rname, left_nullable=full, right_nullable=not inner
        )
        left_tags = _model_tags(signals_schema) if full else ()
        right_tags = _model_tags(right_signals_schema) if not inner else ()
        query = self._query.join(
            right_ds._query,
            sqlalchemy.and_(*ops),
            inner,
            full,
            rname,
            left_tags=left_tags,
            right_tags=right_tags,
            right_renames=tuple(renames.items()),
            validation=validation,
        )
        return self._evolve(query=query, signal_schema=merged), renames

    @delta_disabled
    def union(self, other: "Self", *, widen: bool = True) -> "Self":
        """Return the set union of the two datasets.

        Parameters:
            other: chain whose rows will be added to `self`.
            widen: Whether to widen compatible differing schemas automatically
                (additive `Optional` fields are filled with `None`, and `T` with
                `T | None` widens to `T | None`). When `False`, enforce strict
                schema equality and raise `UnionSchemaMismatchError` on any
                schema mismatch.

        Note:
            Incompatible schemas raise `UnionSchemaMismatchError`.
        """
        from .schema_widening import union_chains

        return union_chains(self, other, widen=widen)

    @delta_disabled
    def subtract(  # type: ignore[override]
        self,
        other: "DataChain",
        on: str | Sequence[str] | None = None,
        right_on: str | Sequence[str] | None = None,
    ) -> "Self":
        """Remove rows that appear in another chain.

        Parameters:
            other: chain whose rows will be removed from `self`
            on: columns to consider for determining row equality in `self`.
                If unspecified, defaults to all common columns
                between `self` and `other`.
            right_on: columns to consider for determining row equality in `other`.
                If unspecified, defaults to the same values as `on`.
        """
        if isinstance(on, str):
            if not on:
                raise DataChainParamsError("'on' cannot be an empty string")
            on = [on]
        elif isinstance(on, Sequence) and (not on or any(not col for col in on)):
            raise DataChainParamsError("'on' cannot contain empty strings")

        if isinstance(right_on, str):
            if not right_on:
                raise DataChainParamsError("'right_on' cannot be an empty string")
            right_on = [right_on]
        elif isinstance(right_on, Sequence) and (
            not right_on or any(not col for col in right_on)
        ):
            raise DataChainParamsError("'right_on' cannot contain empty strings")

        presence: list[tuple[KeyPresence, KeyPresence]] = []
        if on is None and right_on is None:
            signals, presence = _common_key_columns(
                self._effective_signals_schema, other._effective_signals_schema
            )
        elif on is not None and right_on is None:
            signals, presence = _paired_key_columns(
                self.signals_schema, on, other.signals_schema, on
            )
        elif on is None and right_on is not None:
            raise DataChainParamsError(
                "'on' must be specified when 'right_on' is provided"
            )
        else:
            if not isinstance(on, Sequence) or not isinstance(right_on, Sequence):
                raise TypeError(
                    "'on' and 'right_on' must be 'str' or 'Sequence' object"
                )
            if len(on) != len(right_on):
                raise DataChainParamsError(
                    "'on' and 'right_on' must have the same length"
                )
            signals, presence = _paired_key_columns(
                self.signals_schema, on, other.signals_schema, right_on
            )
        return self._evolve(
            query=self._query.subtract(other._query, signals, presence)  # type: ignore[arg-type]
        )

    @delta_disabled
    def diff(
        self,
        other: "DataChain",
        on: str | Sequence[str],
        right_on: str | Sequence[str] | None = None,
        compare: str | Sequence[str] | None = None,
        right_compare: str | Sequence[str] | None = None,
        added: bool = True,
        deleted: bool = True,
        modified: bool = True,
        same: bool = False,
        status_col: str | None = None,
    ) -> "DataChain":
        """Calculate differences between two chains.

        This method identifies records that are added, deleted, modified, or unchanged
        between two chains. It adds a status column with values: A=added, D=deleted,
        M=modified, S=same.

        Parameters:
            other: Chain to compare against.
            on: Column(s) to match records between chains.
            right_on: Column(s) in the other chain to match against. Defaults to `on`.
            compare: Column(s) to check for changes.
                     If not specified,all columns are used.
            right_compare: Column(s) in the other chain to compare against.
                     Defaults to values of `compare`.
            added (bool): Include records that exist in this chain but not in the other.
            deleted (bool): Include records that exist only in the other chain.
            modified (bool): Include records that exist in both
                     but have different values.
            same (bool): Include records that are identical in both chains.
            status_col (str): Name for the status column showing differences.

        Default behavior: By default, shows added, deleted, and modified records,
        but excludes unchanged records (same=False). Status column is not created.

        Example:
            ```py
            res = persons.diff(
                new_persons,
                on=["id"],
                right_on=["other_id"],
                compare=["name"],
                added=True,
                deleted=True,
                modified=True,
                same=True,
                status_col="diff"
            )
            ```
        """
        from datachain.diff import _compare

        return _compare(
            self,
            other,
            on,
            right_on=right_on,
            compare=compare,
            right_compare=right_compare,
            added=added,
            deleted=deleted,
            modified=modified,
            same=same,
            status_col=status_col,
        )

    @delta_disabled
    def file_diff(
        self,
        other: "DataChain",
        on: str = "file",
        right_on: str | None = None,
        added: bool = True,
        modified: bool = True,
        deleted: bool = False,
        same: bool = False,
        status_col: str | None = None,
    ) -> "DataChain":
        """Calculate differences between two chains containing files.

        This method is specifically designed for file chains. It uses file `source`
        and `path` to match files, and file `version`, `is_deleted` (when present on
        both sides), and `etag` to detect changes; where both files have `md5`, it
        replaces `etag`.

        Intended for current-file snapshots with unique `(source, path)` keys. To
        compare multi-version `versions="all"` histories, use
        `diff(on=["file.source", "file.path", "file.version"])` or filter to unique
        paths first.

        Parameters:
            other: Chain to compare against.
            on: File column name in this chain. Default is "file".
            right_on: File column name in the other chain. Defaults to `on`.
            added (bool): Include files that exist in this chain but not in the other.
            deleted (bool): Include files that exist only in the other chain.
            modified (bool): Include files that exist in both but have different
                             versions/etags.
            same (bool): Include files that are identical in both chains.
            status_col (str): Name for the status column showing differences
                              (A=added, D=deleted, M=modified, S=same).

        Default behavior: By default, includes only new files (added=True and
        modified=True). This is useful for incremental processing.

        Example:
            ```py
            diff = images.file_diff(
                new_images,
                on="file",
                right_on="other_file",
                added=True,
                deleted=True,
                modified=True,
                same=True,
                status_col="diff"
            )
            ```
        """
        on_file_signals = ["source", "path"]
        right_on = right_on or on

        def _has_file_is_deleted(chain: "DataChain", signal: str) -> bool:
            try:
                db_col = chain.signals_schema.to_db_col(f"{signal}.is_deleted")
            except SignalResolvingError:
                return False
            return any(
                info.field == "is_deleted"
                and DEFAULT_DELIMITER.join(info.path) == db_col
                for info in chain.signals_schema.added_file_columns()
            )

        # Keep "etag" last so `_by_md5` replaces it when both files carry MD5.
        compare_file_signals = (
            ["version", "is_deleted", "etag"]
            if _has_file_is_deleted(self, on) and _has_file_is_deleted(other, right_on)
            else ["version", "etag"]
        )

        def get_file_signals(file: str, signals):
            return [f"{file}.{c}" for c in signals]

        on_cols = get_file_signals(on, on_file_signals)
        right_on_cols = get_file_signals(right_on, on_file_signals)
        compare_cols = get_file_signals(on, compare_file_signals)
        right_compare_cols = get_file_signals(right_on, compare_file_signals)

        from datachain.diff import _compare

        return _compare(
            self,
            other,
            on_cols,
            right_on=right_on_cols,
            compare=compare_cols,
            right_compare=right_compare_cols,
            added=added,
            deleted=deleted,
            modified=modified,
            same=same,
            status_col=status_col,
            md5=(f"{on}.md5", f"{right_on}.md5"),
        )

    def to_pandas(
        self,
        flatten: bool = False,
        include_hidden: bool = True,
        as_object: bool = False,
    ) -> "pd.DataFrame":
        """Return a pandas DataFrame from the chain.

        Parameters:
            flatten: Whether to use a multiindex or flatten column names.
            include_hidden: Whether to include hidden columns.
            as_object: Whether to emit a dataframe backed by Python objects
                rather than pandas-inferred dtypes.

        Returns:
            pd.DataFrame: A pandas DataFrame representation of the chain.
        """
        import pandas as pd

        headers, max_length = self._effective_signals_schema.get_headers_with_length(
            include_hidden=include_hidden
        )

        columns: list[str] | pd.MultiIndex
        if flatten or max_length < 2:
            columns = [".".join(filter(None, header)) for header in headers]
        else:
            columns = pd.MultiIndex.from_tuples(map(tuple, headers))

        results = self.results(include_hidden=include_hidden)
        if as_object:
            df = pd.DataFrame(results, columns=columns, dtype=object)
            df.where(pd.notna(df), None, inplace=True)
            return df
        return pd.DataFrame.from_records(results, columns=columns)

    def show(
        self,
        limit: int = 20,
        flatten: bool = False,
        transpose: bool = False,
        truncate: bool = True,
        include_hidden: bool = False,
    ) -> None:
        """Show a preview of the chain results.

        Parameters:
            limit: How many rows to show.
            flatten: Whether to use a multiindex or flatten column names.
            transpose: Whether to transpose rows and columns.
            truncate: Whether or not to truncate the contents of columns.
            include_hidden: Whether to include hidden columns.
        """
        import pandas as pd

        dc = self.limit(limit) if limit > 0 else self  # type: ignore[misc]
        df = dc.to_pandas(
            flatten,
            include_hidden=include_hidden,
            as_object=True,
        )

        if df.empty:
            print("Empty result")
            print(f"Columns: {list(df.columns)}")
            return

        if transpose:
            df = df.T

        options: list = [
            "display.max_columns",
            None,
            "display.multi_sparse",
            False,
        ]

        try:
            if columns := os.get_terminal_size().columns:
                options.extend(["display.width", columns])
        except OSError:
            pass

        if not truncate:
            options.extend(["display.max_colwidth", None])

        with pd.option_context(*options):
            if inside_notebook():
                from IPython.display import display

                display(df)
            else:
                print(df)

        if len(df) == limit:
            print(f"\n[Limited by {len(df)} rows]")

    def parse_tabular(
        self,
        output: OutputType = None,
        column: str = "",
        model_name: str = "",
        source: bool = True,
        nrows: int | None = None,
        columns: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> "Self":
        """Generate chain from a list of tabular files.

        Parameters:
            output: Result names and Python types as a dictionary or Pydantic model.
                A list of names infers types. Fields map by position, with exactly one
                field per column read. Use `columns` to select inputs by name.
                Omit to infer names and types or restore a saved DataChain schema.
                For Parquet or Lance written by DataChain, each field takes one
                signal picked by `columns`, or one top-level signal.
            column: Generated column name.
            model_name: Generated model name.
            source: Whether to include info about the source file. It is named
                "source", or the first free "cN_source" if that name is taken.
            nrows: Optional row limit per file.
            columns: Input columns to read, in order. Accepts original or normalized
                names, e.g. "ZIP Code" or "zip_code". For Parquet or Lance exported by
                DataChain, it picks signals as `select()` does, e.g. "p.x". Omit to read
                only the columns the chain uses; all are read with `output` or `column`,
                or for Parquet or Lance exported by DataChain.
            kwargs: Parameters to pass to pyarrow.dataset.dataset.

        Example:
            Parse a filtered list of JSONL files:
            ```py
            import datachain as dc

            chain = dc.read_storage("s3://mybucket/")
            chain = chain.filter(dc.C("file.path").glob("*.jsonl"))
            chain = chain.parse_tabular(format="json")
            ```

            Select and rename columns from ordinary Parquet files with `a, b, c`:
            ```py
            chain = dc.read_storage("s3://mybucket/*.parquet").parse_tabular(
                format="parquet", columns=["c", "a"], output={"x": float, "y": float}
            )  # x receives c; y receives a
            ```
        """
        from pyarrow.dataset import CsvFileFormat, JsonFileFormat

        from datachain.lib.arrow import _tabular_generator, fix_pyarrow_format

        # pyarrow reads Parquet when no format is given.
        format = kwargs["format"] = fix_pyarrow_format(
            kwargs.get("format") or "parquet", kwargs.get("parse_options")
        )

        if (
            nrows
            and format not in ["csv", "json"]
            and not isinstance(format, (CsvFileFormat, JsonFileFormat))
        ):
            raise DatasetPrepareError(
                self.name,
                "error in `parse_tabular` - "
                "`nrows` only supported for csv and json formats.",
            )

        if "file" not in self.schema or not self.count():
            raise DatasetPrepareError(self.name, "no files to parse.")

        gen, out = _tabular_generator(
            self, output, column, model_name, source, columns, nrows, **kwargs
        )
        return self.gen(gen, params="file", output=out)  # type: ignore[arg-type]

    def to_parquet(
        self,
        path: str | os.PathLike[str] | BinaryIO,
        partition_cols: Sequence[str] | None = None,
        chunk_size: int = DEFAULT_PARQUET_CHUNK_SIZE,
        fs_kwargs: dict[str, Any] | None = None,
        **kwargs,
    ) -> None:
        """Save chain to parquet file with SignalSchema metadata.

        Parameters:
            path: Path or a file-like binary object to save the file. This supports
                local paths as well as remote paths, such as s3:// or hf:// with fsspec.
            partition_cols: Column names by which to partition the dataset.
            chunk_size: The chunk size of results to read and convert to columnar
                data, to avoid running out of memory.
            fs_kwargs: Optional kwargs forwarded to the underlying fsspec filesystem
                when writing (e.g., s3://, gs://, hf://), fsspec-specific options
                are supported.

        A `Union` signal is written with its `_type_tag` column, which names the arm
        each value holds. Dropping that column loses the arm types on read-back.
        """
        import pyarrow as pa
        import pyarrow.parquet as pq

        from datachain.lib.arrow import DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY

        fsspec_fs = None

        if isinstance(path, str) and "://" in path:
            from datachain.client.fsspec import Client

            client = Client.get_implementation(path)
            storage = client.storage_uri(client.split_url(path)[0])
            fs_kwargs = {
                **self._query.catalog.client_config_for(storage),
                **(fs_kwargs or {}),
            }

            if path.startswith("file://"):
                # pyarrow does not handle file:// uris, and needs a direct path instead.
                from urllib.parse import urlparse

                path = urlparse(path).path
                if sys.platform == "win32":
                    path = os.path.normpath(path.lstrip("/"))

            fsspec_fs = client.create_fs(**fs_kwargs)

        _partition_cols = list(partition_cols) if partition_cols else None
        signal_schema_metadata = json.dumps(
            self._effective_signals_schema.serialize(), ensure_ascii=False
        ).encode("utf-8")

        column_names, column_chunks = self.to_columnar_data_with_names(
            chunk_size, include_sentinels=True
        )

        parquet_schema = None
        parquet_writer = None
        first_chunk = True

        for chunk in column_chunks:
            # pyarrow infers the best parquet schema from the python types of
            # the input data.
            table = pa.Table.from_pydict(
                dict(zip(column_names, chunk, strict=False)),
                schema=parquet_schema,
            )

            # Preserve any existing metadata, and add the DataChain SignalSchema.
            existing_metadata = table.schema.metadata or {}
            merged_metadata = {
                **existing_metadata,
                DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY: signal_schema_metadata,
            }
            table = table.replace_schema_metadata(merged_metadata)
            parquet_schema = table.schema

            if _partition_cols:
                # Write to a partitioned parquet dataset.
                pq.write_to_dataset(
                    table,
                    root_path=path,
                    partition_cols=_partition_cols,
                    filesystem=fsspec_fs,
                    **kwargs,
                )
            else:
                if first_chunk:
                    # Write to a single parquet file.
                    parquet_writer = pq.ParquetWriter(
                        path, parquet_schema, filesystem=fsspec_fs, **kwargs
                    )
                    first_chunk = False

                assert parquet_writer
                parquet_writer.write_table(table)

        if parquet_writer:
            parquet_writer.close()

    def to_lance(
        self,
        path: str | os.PathLike[str],
        *,
        chunk_size: int = DEFAULT_PARQUET_CHUNK_SIZE,
        fs_kwargs: dict[str, Any] | None = None,
        mode: Literal["create", "overwrite"] = "create",
        table: bool = True,
        storage_options: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Save chain to a Lance table or standalone `.lance` data file.

        `DataModel` signals are stored as Arrow `struct` columns so field paths
        such as `p.x` work natively in Lance, LanceDB, and DuckDB.

        Parameters:
            path: Target path or storage URI (`s3://`, `gs://`, `az://`, or `hf://`
                with `table=False`).
            chunk_size: Rows per chunk to bound memory while reading the chain.
            fs_kwargs: Storage configuration (fsspec key names) forwarded to
                fsspec or translated for Lance.
            mode: `"create"` (default, fails with `FileExistsError` if target
                exists) or `"overwrite"` (commits a new table version or replaces
                the standalone file).
            table: If `True` (default), write a versioned Lance table directory;
                if `False`, write a single standalone `.lance` v2 file via fsspec.
            storage_options: Lance storage options for tables (Lance key names),
                merged over translated `fs_kwargs`.
            kwargs: Forwarded to `write_fragments` or `LanceFileWriter`.
        """
        from datachain.lib.arrow import write_lance

        # a backslash ends a name on POSIX
        target = File.at(os.fspath(path).rstrip("/" + os.sep), session=self.session)
        _, column_chunks = self.to_columnar_data_with_names(
            chunk_size, include_sentinels=True
        )
        write_lance(
            target,
            self._effective_signals_schema,
            column_chunks,
            mode=mode,
            table=table,
            fs_kwargs=fs_kwargs,
            storage_options=storage_options,
            **kwargs,
        )

    def to_csv(
        self,
        path: str | os.PathLike[str],
        delimiter: str = ",",
        fs_kwargs: dict[str, Any] | None = None,
        **kwargs,
    ) -> File:
        """Save chain to a csv (comma-separated values) file and return the stored
        `File`.

        Parameters:
            path: Path to save the file. This supports local paths as well as
                remote paths, such as s3:// or hf:// with fsspec.
            delimiter: Delimiter to use for the resulting file.
            fs_kwargs: Optional kwargs forwarded to the underlying fsspec filesystem
                when writing (e.g., s3://, gs://, hf://), fsspec-specific options
                are supported.

        Returns:
            File: The stored file with refreshed metadata (version, etag, size).
        """
        import csv

        target = File.at(path, session=self.session)

        headers, _ = self._effective_signals_schema.get_headers_with_length()
        column_names = [".".join(filter(None, header)) for header in headers]

        with target.open("w", newline="", client_config=fs_kwargs) as f:
            writer = csv.writer(f, delimiter=delimiter, **kwargs)
            writer.writerow(column_names)
            writer.writerows(self._leaf_values())

        return target

    def to_json(
        self,
        path: str | os.PathLike[str],
        fs_kwargs: dict[str, Any] | None = None,
        include_outer_list: bool = True,
    ) -> File:
        """Save chain to a JSON file and return the stored `File`.

        Parameters:
            path: Path to save the file. This supports local paths as well as
                remote paths, such as s3:// or hf:// with fsspec.
            fs_kwargs: Optional kwargs forwarded to the underlying fsspec filesystem
                when writing (e.g., s3://, gs://, hf://), fsspec-specific options
                are supported.
            include_outer_list: Sets whether to include an outer list for all rows.
                Setting this to True makes the file valid JSON, while False instead
                writes in the JSON lines format.

        Returns:
            File: The stored file with refreshed metadata (version, etag, size).
        """
        target = File.at(path, session=self.session)
        with target.open("wb", client_config=fs_kwargs) as f:
            self._write_json_stream(f, include_outer_list)
        return target

    def _write_json_stream(self, f: IO[bytes], include_outer_list: bool) -> None:
        names = list(self._effective_signals_schema.values)
        is_first = True
        if include_outer_list:
            f.write(b"[\n")
        for row in self.to_iter():
            nested = {
                name: obj.model_dump(mode="json") if isinstance(obj, BaseModel) else obj
                for name, obj in zip(names, row, strict=False)
            }
            if not is_first:
                f.write(b",\n" if include_outer_list else b"\n")
            else:
                is_first = False
            f.write(json.dumps(nested, ensure_ascii=False).encode("utf-8"))
        if include_outer_list:
            f.write(b"\n]\n")

    def to_jsonl(
        self,
        path: str | os.PathLike[str],
        fs_kwargs: dict[str, Any] | None = None,
    ) -> File:
        """Save chain to a JSON lines file.

        Parameters:
            path: Path to save the file. This supports local paths as well as
                remote paths, such as s3:// or hf:// with fsspec.
            fs_kwargs: Optional kwargs forwarded to the underlying fsspec filesystem
                when writing (e.g., s3://, gs://, hf://), fsspec-specific options
                are supported.

        Returns:
            File: The stored file with refreshed metadata (version, etag, size).
        """
        return self.to_json(path, fs_kwargs, include_outer_list=False)

    def to_database(
        self,
        table_name: str,
        connection: "ConnectionType",
        *,
        batch_size: int = DEFAULT_DATABASE_BATCH_SIZE,
        on_conflict: str | None = None,
        conflict_columns: list[str] | None = None,
        column_mapping: dict[str, str | None] | None = None,
    ) -> int:
        """Save chain to a database table using a given database connection.

        This method exports all DataChain records to a database table, creating the
        table if it doesn't exist and appending data if it does. The table schema
        is automatically inferred from the DataChain's signal schema.

        For PostgreSQL, tables are created in the schema specified by the connection's
        search_path (defaults to 'public'). Use URL parameters to target specific
        schemas.

        Parameters:
            table_name: Name of the database table to create/write to.
            connection: SQLAlchemy connectable, str, or a sqlite3 connection
                Using SQLAlchemy makes it possible to use any DB supported by that
                library. If a DBAPI2 object, only sqlite3 is supported. The user is
                responsible for engine disposal and connection closure for the
                SQLAlchemy connectable; str connections are closed automatically.
            batch_size: Number of rows to insert per batch for optimal performance.
                Larger batches are faster but use more memory. Default: 10,000.
            on_conflict: Strategy for handling duplicate rows (requires table
                constraints):
                - None: Raise error (`sqlalchemy.exc.IntegrityError`) on conflict
                  (default)
                - "ignore": Skip duplicate rows silently
                - "update": Update existing rows with new values
            conflict_columns: List of column names that form a unique constraint
                for conflict resolution. Required when on_conflict='update' and
                using PostgreSQL.
            column_mapping: Optional mapping to rename or skip columns:
                - Dict mapping DataChain column names to database column names
                - Set values to None to skip columns entirely, or use `defaultdict` to
                  skip all columns except those specified.

        Returns:
            int: Number of rows affected (inserted/updated). -1 if DB driver doesn't
                 support telemetry.

        Examples:
            Basic usage with PostgreSQL:
            ```py
            import datachain as dc

            rows_affected = (dc
              .read_storage("s3://my-bucket/")
              .to_database("files_table", "postgresql://user:pass@localhost/mydb")
            )
            print(f"Inserted/updated {rows_affected} rows")
            ```

            Using SQLite with connection string:
            ```py
            rows_affected = chain.to_database("my_table", "sqlite:///data.db")
            print(f"Affected {rows_affected} rows")
            ```

            Column mapping and renaming:
            ```py
            mapping = {
                "user.id": "id",
                "user.name": "name",
                "user.password": None  # Skip this column
            }
            chain.to_database("users", engine, column_mapping=mapping)
            ```

            Handling conflicts (requires PRIMARY KEY or UNIQUE constraints):
            ```py
            # Skip duplicates
            chain.to_database("my_table", engine, on_conflict="ignore")

            # Update existing records
            chain.to_database(
               "my_table", engine, on_conflict="update", conflict_columns=["id"]
            )
            ```

            Working with different databases:
            ```py
            # MySQL
            mysql_engine = sa.create_engine("mysql+pymysql://user:pass@host/db")
            chain.to_database("mysql_table", mysql_engine)

            # SQLite in-memory
            chain.to_database("temp_table", "sqlite:///:memory:")
            ```

            PostgreSQL with schema support:
            ```py
            pg_url = "postgresql://user:pass@host/db?options=-c search_path=analytics"
            chain.to_database("processed_data", pg_url)
            ```
        """
        from .database import to_database

        return to_database(
            self,
            table_name,
            connection,
            batch_size=batch_size,
            on_conflict=on_conflict,
            conflict_columns=conflict_columns,
            column_mapping=column_mapping,
        )

    def sum(self, col: str) -> StandardType:  # type: ignore[override]
        """Compute the sum of a column.

        Parameters:
            col: The column to compute the sum for.

        Returns:
            The sum of the column values.

        Example:
            ```py
            total_size = chain.sum("file.size")
            print(f"Total size: {total_size}")
            ```
        """
        return self._extend_to_data_model("sum", col)

    def avg(self, col: str) -> StandardType:  # type: ignore[override]
        """Compute the average of a column.

        Parameters:
            col: The column to compute the average for.

        Returns:
            The average of the column values.

        Example:
            ```py
            average_size = chain.avg("file.size")
            print(f"Average size: {average_size}")
            ```
        """
        return self._extend_to_data_model("avg", col)

    def min(self, col: str) -> StandardType:  # type: ignore[override]
        """Compute the minimum of a column.

        Parameters:
            col: The column to compute the minimum for.

        Returns:
            The minimum value in the column.

        Example:
            ```py
            min_size = chain.min("file.size")
            print(f"Minimum size: {min_size}")
            ```
        """
        return self._extend_to_data_model("min", col)

    def max(self, col: str) -> StandardType:  # type: ignore[override]
        """Compute the maximum of a column.

        Parameters:
            col: The column to compute the maximum for.

        Returns:
            The maximum value in the column.

        Example:
            ```py
            max_size = chain.max("file.size")
            print(f"Maximum size: {max_size}")
            ```
        """
        return self._extend_to_data_model("max", col)

    def setup(self, **kwargs) -> "Self":
        """Setup variables to pass to UDF functions.

        Use before running map/batch_map/gen/agg to save an object and pass it as an
        argument to the UDF.

        The value must be a callable (a `lambda: <value>` syntax can be used to quickly
        create one) that returns the object to be passed to the UDF. It is evaluated
        lazily when UDF is running, in case of multiple machines the callable is run on
        a worker machine.

        Example:
            ```py
            import anthropic
            from anthropic.types import Message
            import datachain as dc

            (
                dc.read_storage(DATA, type="text")
                .settings(parallel=4, cache=True)

                # Setup Anthropic client and pass it to the UDF below automatically
                # The value is callable (see the note above)
                .setup(client=lambda: anthropic.Anthropic(api_key=API_KEY))

                .map(
                    claude=lambda client, file: client.messages.create(
                        model=MODEL,
                        system=PROMPT,
                        messages=[{"role": "user", "content": file.get_value()}],
                    ),
                    output=Message,
                )
            )
            ```
        """
        intersection = set(self._setup.keys()) & set(kwargs.keys())
        if intersection:
            keys = ", ".join(intersection)
            raise DatasetPrepareError(self.name, f"this value(s) already setup: {keys}")

        self._setup = self._setup | kwargs
        return self

    def to_storage(
        self,
        output: str | os.PathLike[str],
        signal: str = "file",
        placement: FileExportPlacement = "fullpath",
        link_type: Literal["copy", "symlink"] = "copy",
        num_threads: int | None = EXPORT_FILES_MAX_THREADS,
        anon: bool | None = None,
        client_config: dict | None = None,
    ) -> None:
        """Export files from a specified signal to a directory. Files can be
        exported to a local or cloud directory.

        Args:
            output: Path to the target directory for exporting files.
            signal: Name of the signal to export files from.
            placement: The method to use for naming exported files.
                The possible values are: "filename", "etag", "fullpath",
                "filepath", and "checksum".
                Example path translations for an object located at
                ``s3://bucket/data/img.jpg`` and exported to ``./out``:

                - "filename" -> ``./out/img.jpg`` (no directories)
                - "filepath" -> ``./out/data/img.jpg`` (relative path kept)
                - "fullpath" -> ``./out/bucket/data/img.jpg`` (remote host kept)
                - "etag" -> ``./out/<etag>.jpg`` (unique name via object digest)

                Local sources behave like "filepath" for "fullpath" placement.
                Relative destinations such as "." or ".." and absolute paths
                are supported for every strategy.
            link_type: Method to use for exporting files.
                Falls back to `'copy'` if symlinking fails.
            num_threads: number of threads to use for exporting files.
                By default, it uses 5 threads.
            anon: True writes without credentials; False requires credentials;
                None (default) leaves the client config as is.
            client_config: Optional configuration for the destination storage client

        Example:
            Cross cloud transfer
            ```py
            import datachain as dc

            ds = dc.read_storage("s3://mybucket")
            ds.to_storage("gs://mybucket", placement="filename")
            ```
        """
        chain = self.persist()
        count = chain.count()

        _preflight_to_storage(chain, signal, output, placement)

        if anon is not None:
            client_config = (client_config or {}) | {"anon": anon}

        progress_bar = tqdm(
            desc=f"Exporting files to {output}: ",
            unit=" files",
            unit_scale=True,
            unit_divisor=10,
            total=count,
            leave=False,
        )
        file_exporter = FileExporter(
            output,
            placement,
            self._settings.cache if self._settings else False,
            link_type,
            max_threads=num_threads or 1,
            client_config=client_config,
        )
        with closing(chain.to_iter(signal)) as rows_iter:
            file_exporter.run(
                (rows[0] for rows in rows_iter),
                progress_bar,
            )

    def shuffle(self) -> "Self":
        """Shuffle rows with a best-effort deterministic ordering.

        This produces repeatable shuffles. Merge and union operations can
        lead to non-deterministic results. Use order by or save a dataset
        afterward to guarantee the same result.
        """
        query = self._query.clone(new_table=False)
        query.steps.append(RegenerateSystemColumns(self._query.catalog))

        chain = self._evolve(
            query=query,
            signal_schema=SignalSchema({"sys": Sys}) | self.signals_schema,
        )
        return chain.order_by("sys.rand")

    @delta_disabled  # type: ignore[arg-type]
    def sample(
        self,
        n: int | dict[Any, int] | None = None,
        *,
        frac: float | dict[Any, float] | None = None,
        by: str | Sequence[str] | None = None,
        strata: str | Sequence[str] | None = None,
        seed: int | None = None,
        prob_col: str | None = None,
    ) -> "Self":
        """Return a sample of rows (or whole groups) from the chain.

        Pass `seed` for deterministic, repeatable sampling.

        Parameters:
            n: Number of rows (or groups with `by`) to keep. With `strata`,
                pass an `int` to take that many per stratum, or a `dict` of
                per-stratum counts (unlisted strata get `0`). Mutually
                exclusive with `frac`.
            frac: Fraction in `[0.0, 1.0]` to keep (`float`, or a per-stratum
                `dict` when `strata` is set). Mutually exclusive with `n`.
            by: Column(s) identifying groups kept or dropped as a whole.
            strata: Column(s) to sample within independently.
            seed: Integer seed for repeatable sampling (`None` draws randomly).
            prob_col: Optional output `float` column recording each row's
                inclusion probability.

        Examples:
            ```py
            chain.sample(100)                                # 100 random rows
            chain.sample(frac=0.1, seed=42)                  # repeatable 10% sample
            chain.sample(50, strata="label", seed=42)        # up to 50 rows per label
            chain.sample(
                {"cat": 100, "dog": 20},                     # per-label quotas
                strata="label",
                seed=42,
                prob_col="sample_prob",
            )

            # Stratified 80/20 train/test split with no episode leakage:
            test = chain.sample(frac=0.2, by="episode_id", strata="label", seed=42)
            train = chain.subtract(test, on="episode_id")
            ```

        Note:
            With `seed`, sampling is deterministic within the same environment;
            pass `by=<stable_id>` for stability across runs and environments.
        """
        from .sample import sample_chain

        return sample_chain(
            self,
            n=n,
            frac=frac,
            by=by,
            strata=strata,
            seed=seed,
            prob_col=prob_col,
        )

    @resolve_columns
    def filter(self, *args: Any) -> "Self":
        r"""Filter the chain according to conditions.

        Example:
            Basic usage with built-in operators
            ```py
            dc.filter(C("width") < 200)
            ```

            Using glob to match patterns (case-sensitive, shell-style wildcards)
            ```py
            dc.filter(C("file.path").glob("*.jpg"))
            ```

            Using `like` / `ilike` for SQL pattern matching with `%` and `_`
            wildcards. `like` is case-sensitive; `ilike` is case-insensitive:
            ```py
            dc.filter(C("text").like("%empty vehicle%"))
            dc.filter(C("text").ilike("%empty vehicle%"))
            ```

            Using `regexp` for regular-expression matching. Case-sensitive by
            default; prepend the `(?i)` inline flag for case-insensitive:
            ```py
            dc.filter(C("file.name").regexp(r"^IMG_\d+\.jpg$"))
            dc.filter(C("file.name").regexp(r"(?i)^img_\d+\.jpg$"))
            ```

            Using in to match lists
            ```py
            ids = [1,2,3]
            dc.filter(C("experiment_id").in_(ids))
            ```

            Using `datachain.func`
            ```py
            from datachain.func import string
            dc.filter(string.length(C("file.path")) > 5)
            ```

            Combining filters with "or"
            ```py
            dc.filter(
                C("file.path").glob("cat*") |
                C("file.path").glob("dog*")
            )
            ```

            ```py
            dc.filter(dc.func.or_(
                C("file.path").glob("cat*"),
                C("file.path").glob("dog*")
            ))
            ```

            Combining filters with "and"
            ```py
            dc.filter(
                C("file.path").glob("*.jpg"),
                string.length(C("file.path")) > 5
            )
            ```

            ```py
            dc.filter(
                C("file.path").glob("*.jpg") &
                (string.length(C("file.path")) > 5)
            )
            ```

            ```py
            dc.filter(dc.func.and_(
                C("file.path").glob("*.jpg"),
                string.length(C("file.path")) > 5
            ))
            ```

            Combining filters with "not"
            ```py
            dc.filter(~(C("file.path").glob("*.jpg")))
            ```

            Quick reference for column-level filter operators:

            | Operator          | Wildcards / syntax     | Case sensitive?  |
            |-------------------|------------------------|------------------|
            | `glob(pattern)`   | shell: `*`, `?`, `[…]` | yes              |
            | `like(pattern)`   | SQL: `%`, `_`          | yes              |
            | `ilike(pattern)`  | SQL: `%`, `_`          | **no**           |
            | `regexp(pattern)` | regular expression     | yes (use `(?i)`) |
            | `in_(values)`     | exact values           | yes              |
        """
        validate_window_placement("filter", *args)
        return self._evolve(query=self._query.filter(*args))

    def limit(self, n: int) -> "Self":
        """Return the first `n` rows of the chain.

        If the chain is unordered, which rows are returned is undefined.
        If the chain has less than `n` rows, the whole chain is returned.

        Parameters:
            n (int): Number of rows to return.
        """
        return self._evolve(query=self._query.limit(n))

    def similarity_search(
        self,
        column: str,
        query: Sequence[float],
        *,
        k: int | None = 10,
        metric: str = "cosine",
        score_column: str | None = None,
    ) -> "Self":
        """Return rows whose ``column`` embedding is closest to ``query``.

        Shortcut for ``.mutate(...).order_by(...).limit(k)``.

        Parameters:
            column: name of the embedding column on each row.
            query: reference embedding (the vector to compare against).
            k: how many closest rows to return. ``None`` skips the limit and
                annotates/sorts every row.
            metric: ``"cosine"``, ``"euclidean"`` or ``"l2"``
                (``"l2"`` is an alias for ``"euclidean"``).
            score_column: name to store the distance under. If ``None``
                (default) the score is not included in the result.

        Example:
            ```py
            query = [0.1, 0.2, 0.3]
            top5 = chain.similarity_search("emb", query, k=5)

            with_score = chain.similarity_search(
                "emb", query, k=5, score_column="dist"
            )
            ```
        """
        metric_funcs = {
            "cosine": cosine_distance,
            "euclidean": euclidean_distance,
            "l2": euclidean_distance,
        }
        if metric not in metric_funcs:
            raise ValueError(
                f"Unsupported metric '{metric}'. Choose one of: {sorted(metric_funcs)}"
            )

        col_name: str = score_column or SIMILARITY_SCORE_COL_NAME

        chain = self.mutate(
            **{col_name: metric_funcs[metric](column, list(query))}
        ).order_by(col_name)
        if k is not None:
            chain = chain.limit(k)
        if score_column is None:
            chain = chain.select_except(col_name)
        return chain

    def offset(self, offset: int) -> "Self":
        """Return the results starting with the offset row.

        If the chain is unordered, which rows are skipped in undefined.
        If the chain has less than `offset` rows, the result is an empty chain.

        Parameters:
            offset (int): Number of rows to skip.
        """
        return self._evolve(query=self._query.offset(offset))

    def count(self) -> int:
        """Return the number of rows in the chain."""
        return self._query.count()

    def exec(self) -> "Self":
        """Execute the chain."""
        return self._evolve(query=self._query.exec())

    @internal
    def chunk(self, index: int, total: int) -> "Self":
        """Split a chain into smaller chunks for e.g. parallelization.

        Parameters:
            index: The index of the chunk (0-indexed).
            total: The total number of chunks.

        Example:
            ```py
            import datachain as dc

            chain = dc.read_storage(...)
            chunk_1 = query._chunk(0, 2)
            chunk_2 = query._chunk(1, 2)
            ```

        Note:
            Bear in mind that `index` is 0-indexed but `total` isn't.
            Use 0/3, 1/3 and 2/3, not 1/3, 2/3 and 3/3.
        """
        return self._evolve(query=self._query.chunk(index, total))

    def to_list(self, *cols: str | Column) -> list[tuple[DataValue, ...]]:
        """Returns a list of rows of values, optionally limited to the specified
        columns.

        Parameters:
            *cols: Limit to the specified columns. String names and plain
                ``C("...")`` column references are supported. By default, all
                columns are selected.

        Returns:
            list[tuple[DataType, ...]]: Returns a list of tuples of items for each row.

        Example:
            Getting all rows as a list:
            ```py
            rows = dc.to_list()
            print(rows)
            ```

            Getting all rows with selected columns as a list:
            ```py
            name_size_pairs = dc.to_list("file.path", "file.size")
            print(name_size_pairs)
            ```

            Getting a single column as a list:
            ```py
            files = dc.to_list("file.path")
            print(files)  # Returns list of 1-tuples
            ```
        """
        return list(self.to_iter(*self._signal_names(cols, "to_list()")))

    def to_values(self, col: str | Column) -> list[DataValue]:
        """Returns a flat list of values from a single column.

        Parameters:
            col: The column to extract values from. String names and plain
                ``C("...")`` column references are supported.

        Returns:
            list[DataValue]: Returns a flat list of values from the specified column.

        Example:
            Getting all values from a single column:
            ```py
            file_paths = dc.to_values("file.path")
            print(file_paths)  # Returns list of strings
            ```

            Getting all file sizes:
            ```py
            sizes = dc.to_values("file.size")
            print(sizes)  # Returns list of integers
            ```
        """
        return [
            row[0] for row in self.to_list(*self._signal_names((col,), "to_values()"))
        ]

    def __iter__(self) -> Iterator[tuple[DataValue, ...]]:
        """Make DataChain objects iterable.

        Yields:
            (tuple[DataValue, ...]): Yields tuples of all column values for each row.

        Example:
            ```py
            for row in chain:
                print(row)
            ```
        """
        return self.to_iter()


def _resolve_file_db_col(schema: SignalSchema, signal: str, field: str) -> str | None:
    try:
        return schema.to_db_col(f"{signal}.{field}")
    except SignalResolvingError:
        return None


def _preflight_to_storage(
    chain: DataChain,
    signal: str,
    output: str | os.PathLike[str],
    placement: FileExportPlacement,
) -> None:
    if placement == "filename":
        filename_path_col = chain.signals_schema.to_db_col(f"{signal}.path")
        named = chain._query.filter(C(filename_path_col).isnot(None))
        if named.distinct(pathfunc.name(C(filename_path_col))).count() != named.count():
            raise ValueError("Files with the same name found")

    schema = chain.signals_schema
    source_col = _resolve_file_db_col(schema, signal, "source")
    path_col = _resolve_file_db_col(schema, signal, "path")
    deleted_col = _resolve_file_db_col(schema, signal, "is_deleted")
    has_inherited_deleted = bool(
        deleted_col
        and any(
            info.field == "is_deleted"
            and DEFAULT_DELIMITER.join(info.path) == deleted_col
            for info in schema.added_file_columns()
        )
    )
    check_collision = placement in ("filepath", "fullpath")
    if not has_inherited_deleted and not check_collision:
        return

    db = chain._query.catalog.warehouse.db
    subq = chain._query.apply_steps().select().subquery()

    if has_inherited_deleted and deleted_col and deleted_col in subq.c:
        src_expr = (
            subq.c[source_col]
            if source_col and source_col in subq.c
            else sqlalchemy.literal("")
        )
        pth_expr = (
            subq.c[path_col]
            if path_col and path_col in subq.c
            else sqlalchemy.literal("")
        )
        stmt = (
            sqlalchemy.select(src_expr, pth_expr)
            .where(subq.c[deleted_col] == sqlalchemy.true())
            .limit(1)
        )
        if (deleted_row := next(iter(db.execute(stmt)), None)) is not None:
            raise FileError(
                "object was deleted",
                deleted_row[0] or "",
                deleted_row[1] or "",
            )

    if check_collision:
        _check_to_storage_collisions(
            db, subq, schema, signal, output, placement, source_col, path_col
        )


def _check_to_storage_collisions(
    db: Any,
    subq: Any,
    schema: SignalSchema,
    signal: str,
    output: str | os.PathLike[str],
    placement: FileExportPlacement,
    source_col: str | None,
    path_col: str | None,
) -> None:
    version_col = _resolve_file_db_col(schema, signal, "version")
    etag_col = _resolve_file_db_col(schema, signal, "etag")
    cols = (source_col, path_col, version_col, etag_col)
    if not all(cols) or not set(cols) <= set(subq.c.keys()):
        return

    from datachain.client.fsspec import Client
    from datachain.client.local import FileClient

    assert source_col and path_col and version_col and etag_col
    is_local = Client.get_implementation(output) is FileClient
    src = sqlalchemy.func.coalesce(subq.c[source_col], "")
    pth = subq.c[path_col]
    ver = sqlalchemy.func.coalesce(subq.c[version_col], "")
    etg = sqlalchemy.func.coalesce(subq.c[etag_col], "")

    where = [pth.isnot(None), pth != ""]
    if is_local:
        where.append(~pth.contains("//"))

    diff_obj = (
        (sqlalchemy.func.min(src) != sqlalchemy.func.max(src))
        | (sqlalchemy.func.min(ver) != sqlalchemy.func.max(ver))
        | (sqlalchemy.func.min(etg) != sqlalchemy.func.max(etg))
    )
    if placement == "fullpath":
        dest_src = sqlalchemy.case((src.like("file://%"), ""), else_=src)
        collision_stmt = (
            sqlalchemy.select(sqlalchemy.func.min(src), pth)
            .where(*where)
            .group_by(dest_src, pth)
            .having(diff_obj)
            .limit(1)
        )
        if (row := next(iter(db.execute(collision_stmt)), None)) is not None:
            dest = File(source=row[0] or "", path=row[1])._get_destination_suffix(
                placement
            )
            raise ValueError(
                f"Multiple files map to the same destination path: '{dest}'"
            )
    else:
        collision_stmt = (
            sqlalchemy.select(pth).where(*where).group_by(pth).having(diff_obj).limit(1)
        )
        if (row := next(iter(db.execute(collision_stmt)), None)) is not None:
            dest = str(row[0]).lstrip("/")
            raise ValueError(
                f"Multiple files map to the same destination path: '{dest}'"
            )
