import contextlib
import glob
import itertools
import logging
import secrets
import string
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Any, Self, cast

import attrs
import sqlalchemy as sa
from sqlalchemy.sql.expression import true
from sqlalchemy.sql.selectable import GenerativeSelect

from datachain.client import Client
from datachain.data_storage.codec import RowCodec, TypeCodec, value_codec
from datachain.data_storage.schema import PARTITION_COLUMN_ID
from datachain.data_storage.serializer import Serializable
from datachain.data_storage.warehouse.writer import (
    ID_BITS,
    MAX_ID,
    Writer,
    parts_columns,
)
from datachain.dataset import DatasetRecord, StorageURI
from datachain.error import TableRenameError
from datachain.lib.file import File
from datachain.lib.signal_schema import SignalSchema
from datachain.node import DirType, DirTypeGroup, Node, NodeWithPath, get_path
from datachain.query.batch import DEFAULT_BATCH_SIZE, RowsOutput
from datachain.sql.functions import path as pathfunc
from datachain.sql.types import SQLType
from datachain.utils import LIKE_ESCAPE_CHAR, batched, safe_closing, sql_escape_like

if TYPE_CHECKING:
    import pyarrow as pa
    from sqlalchemy.engine.interfaces import Dialect
    from sqlalchemy.sql._typing import (
        _ColumnsClauseArgument,
        _FromClauseArgument,
        _OnClauseArgument,
    )
    from sqlalchemy.sql.selectable import FromClause

    from datachain.checkpoint import Checkpoint
    from datachain.data_storage import schema
    from datachain.data_storage.db_engine import DatabaseEngine
    from datachain.data_storage.metastore import AbstractMetastore
    from datachain.data_storage.schema import DataTable


logger = logging.getLogger("datachain")

SELECT_BATCH_SIZE = 100_000  # number of rows to fetch at a time


@attrs.frozen
class UnnestColumnSpec:
    """Specification for one SQL output column produced by ``unnest()``.

    Attributes:
        name: Output SQL column name.
        sql_type: Target DataChain ``SQLType`` for the output column.
        field_path: Backend-agnostic nested field path inside a structured
            element (empty tuple for the element itself).
        type_tag: Optional sentinel tag value for ``Optional[DataModel]``
            presence columns.
    """

    name: str
    sql_type: Any
    field_path: tuple[str, ...] = ()
    type_tag: str | None = None


class AbstractWarehouse(ABC, Serializable):
    """
    Abstract Warehouse class, to be implemented by any Database Adapters
    for a specific database system. This manages the storing, searching, and
    retrieval of datasets data, and has shared logic for all database
    systems currently in use.
    """

    #
    # Constants, Initialization, and Tables
    #

    DATASET_TABLE_PREFIX = "ds_"
    DATASET_SOURCE_TABLE_PREFIX = "src_"
    UDF_TABLE_NAME_PREFIX = "udf_"
    TMP_TABLE_NAME_PREFIX = "tmp_"
    INSERT_BATCH_SIZE: int = 10_000
    INSERT_FLUSH_INTERVAL: float = 2.0
    INSERT_MAX_BYTES: int | None = None
    # Bumped when full join results change, so checkpoints of the old ones miss.
    FULL_JOIN_VERSION: int = 0
    # Reading any row reads this many neighboring rows, e.g. a ClickHouse granule.
    READ_GRANULE_SIZE: int = 1

    schema: "schema.Schema"
    db: "DatabaseEngine"

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Default behavior is to do nothing, as connections may be shared."""

    @classmethod
    def normalize_init_args(cls, args: dict[str, Any]) -> dict[str, Any]:
        """Normalize warehouse init kwargs (e.g. legacy env-var aliases)."""
        return args

    def initialize_storage(self, metastore: "AbstractMetastore") -> None:
        """Run any backend-specific one-time local storage initialization."""

    def migrate_legacy_storage(
        self,
        metastore: "AbstractMetastore",
        *,
        prune: bool = False,
        on_migrated: Callable[[str, str], None] | None = None,
    ) -> Any | None:
        """Migrate backend-specific legacy local storage; None if not applicable."""
        return None

    def prepare_rename_dataset_tables(self, dataset: DatasetRecord) -> None:
        """Run any backend-specific work required before a dataset rename commits."""

    def normalize_limit_offset(self, query: GenerativeSelect) -> GenerativeSelect:
        """Return query adjusted for warehouse-specific LIMIT/OFFSET semantics."""
        return query

    def type_codec(self, sql_type: Any) -> TypeCodec:
        """How this warehouse stores and reads back values of `sql_type`.

        The default stores Python values as they are, checked and normalized. A
        warehouse whose stored form differs overrides this."""
        return value_codec(sql_type, self.column_default(sql_type))

    def column_default(self, sql_type: Any) -> Any:
        """The value stored for None, and read back for NULL."""
        if not isinstance(sql_type, SQLType) or sql_type.dc_nullable:
            return None
        return sql_type.default_value(self.dialect)

    def row_codec(self, columns: Iterable[Any]) -> RowCodec:
        """The codec of rows of `columns`, given as columns or SQL types."""
        types = (getattr(c, "type", c) for c in columns)
        return RowCodec(
            [self.type_codec(t() if isinstance(t, type) else t) for t in types]
        )

    @abstractmethod
    def clone(self, use_new_connection: bool = False) -> "AbstractWarehouse":
        """Clones Warehouse implementation for some Storage input.
        Setting use_new_connection will always use a new database connection.
        New connections should only be used if needed due to errors with
        closed connections."""

    def close(self) -> None:
        """Closes any active database connections."""
        self.db.close()

    def close_on_exit(self) -> None:
        """Closes any active database or HTTP connections, called on Session exit or
        for test cleanup only, as some Warehouse implementations may handle this
        differently."""
        self.close()

    @property
    def dialect(self) -> "Dialect":
        return self.db.dialect

    def execute(self, query) -> Iterator[tuple[Any, ...]]:
        return self.db.execute(query)

    def has_table(self, name: str) -> bool:
        return self.db.has_table(name)

    def list_tables(self, pattern: str = "") -> list[str]:
        return self.db.list_tables(pattern=pattern)

    def drop_table(self, table: sa.Table | str, if_exists: bool = False) -> None:
        if isinstance(table, str):
            cached = self.db.metadata.tables.get(table)
            table = cached if cached is not None else sa.Table(table, sa.MetaData())
        self.db.drop_table(table, if_exists=if_exists)
        if (cached := self.db.metadata.tables.get(table.name)) is not None:
            self.db.metadata.remove(cached)

    #
    # Query Tables
    #

    def dataset_rows(
        self,
        dataset: DatasetRecord,
        version: str | None = None,
        column: str = "file",
    ):
        version = version or dataset.latest_version

        table_name = self.dataset_table_name(dataset, version)
        return self.schema.dataset_row_cls(
            table_name,
            self.db,
            dataset.get_schema(version),
            column=column,
        )

    def dataset_table_selectable(
        self,
        dataset: DatasetRecord,
        version: str,
        columns: Sequence["sa.Column"],
    ) -> "FromClause":
        """Build a read-only selectable for ``dataset@version`` from known columns."""
        return self.schema.dataset_row_cls.new_table(
            self.dataset_table_name(dataset, version),
            columns=columns,
        )

    @property
    def dataset_row_cls(self) -> type["DataTable"]:
        return self.schema.dataset_row_cls

    #
    # Query Execution
    #

    def query_count(self, query: sa.Select) -> int:
        """Count the number of rows in a query."""
        count_query = sa.select(sa.func.count()).select_from(query.subquery())
        return next(self.db.execute(count_query))[0]

    def table_rows_count(self, table) -> int:
        count_query = sa.select(sa.func.count()).select_from(table)
        return next(self.db.execute(count_query))[0]

    def dataset_select_paginated(
        self,
        query,
        page_size: int | None = None,
    ) -> Generator[Sequence, None, None]:
        """
        Rows of `query` in pages, as UDF inputs are read: ordered by sys__id,
        after the partition id when the query selects one. Each page starts
        after the previous page's last key, so no page re-reads the rows before it.
        """
        if page_size is None:
            page_size = SELECT_BATCH_SIZE
        columns = query.selected_columns
        names = [n for n in (PARTITION_COLUMN_ID, "sys__id") if n in columns]
        keys = [columns[n] for n in names]
        key_at = [list(columns.keys()).index(n) for n in names]
        limit = query._limit
        query = query.order_by(None).order_by(*keys)

        # Ensure we're using a thread-local connection
        with self.clone() as wh:
            page = query
            while limit is None or limit > 0:
                size = page_size if limit is None else min(page_size, limit)
                # Cursor results are not thread-safe, so we convert them to a list
                rows = list(wh.dataset_rows_select(page.limit(size)))
                yield from rows
                if len(rows) < size:
                    break
                if limit is not None:
                    limit -= size
                last = (
                    sa.literal(rows[-1][i], k.type)
                    for i, k in zip(key_at, keys, strict=True)
                )
                page = query.where(sa.tuple_(*keys) > sa.tuple_(*last))

    def _regenerate_system_columns(
        self,
        selectable: sa.Select,
        keep_existing_columns: bool = False,
        regenerate_columns: Iterable[str] | None = None,
    ) -> sa.Select:
        """
        Return a SELECT that regenerates system columns deterministically.

        If keep_existing_columns is True, existing system columns will be kept as-is
        even when they are listed in ``regenerate_columns``.

        Args:
            selectable: Base SELECT
            keep_existing_columns: When True, reuse existing system columns even if
                they are part of the regeneration set.
            regenerate_columns: Names of system columns to regenerate. Defaults to
                {"sys__id", "sys__rand"}. Columns not listed are left untouched.
        """
        system_columns = {
            sys_col.name: sys_col.type
            for sys_col in self.schema.dataset_row_cls.sys_columns()
        }
        regenerate = set(regenerate_columns or system_columns)
        generators = {
            "sys__id": self._system_row_number_expr,
            "sys__rand": self._system_random_expr,
        }

        base = cast("FromClause", selectable.subquery())

        def build(name: str) -> sa.ColumnElement:
            expr = generators[name]()
            return sa.cast(expr, system_columns[name]).label(name)

        columns: list[sa.ColumnElement] = []
        present: set[str] = set()
        changed = False

        for col in base.c:
            present.add(col.name)
            regen = col.name in regenerate and not keep_existing_columns
            columns.append(build(col.name) if regen else col)
            changed |= regen

        for name in regenerate - present:
            columns.append(build(name))
            changed = True

        if not changed:
            return selectable

        inner = sa.select(*columns).select_from(base).subquery()
        return sa.select(*inner.c).select_from(inner)

    def _system_row_number_expr(self):
        """Return an expression that produces deterministic row numbers."""

        raise NotImplementedError

    def _system_random_expr(self):
        """Return an expression that produces deterministic random values."""

        raise NotImplementedError

    #
    # Table Name Internal Functions
    #

    def dataset_table_name(self, dataset: DatasetRecord, version: str) -> str:
        return self._construct_dataset_table_name(
            dataset.project.namespace.name,
            dataset.project.name,
            dataset.name,
            version,
        )

    @classmethod
    def _construct_dataset_table_name(
        cls, namespace: str, project: str, dataset_name: str, version: str
    ) -> str:
        prefix = cls.DATASET_TABLE_PREFIX
        if Client.is_data_source_uri(dataset_name):
            # for datasets that are created for bucket listing we use different prefix
            prefix = cls.DATASET_SOURCE_TABLE_PREFIX
        return (
            f"{prefix}{namespace}_{project}_{dataset_name}_{version.replace('.', '_')}"
        )

    def fits_dataset_name(self, name: str) -> bool:
        """Whether a dataset name fits the backend's limits on its length."""
        return True

    def temp_table_name(self) -> str:
        return self.TMP_TABLE_NAME_PREFIX + _random_string(6)

    def udf_table_name(self) -> str:
        return self.UDF_TABLE_NAME_PREFIX + _random_string(6)

    #
    # Datasets
    #

    @abstractmethod
    def create_dataset_rows_table(
        self,
        name: str,
        columns: Sequence["sa.Column"] = (),
        if_not_exists: bool = True,
    ) -> sa.Table:
        """Creates a dataset rows table for the given dataset name and columns"""

    def insert_dataframe_to_table(self, table_name: str, df) -> int:
        """
        Insert dataframe into any table by name.

        This is used for inserting data into temporary staging tables.
        """
        return self.db.insert_dataframe(table_name, df)

    def drop_dataset_rows_table(
        self,
        dataset: DatasetRecord,
        version: str,
        if_exists: bool = True,
    ) -> None:
        """Drops a dataset rows table for the given dataset name."""
        table_name = self.dataset_table_name(dataset, version)
        self.drop_table(table_name, if_exists=if_exists)
        if dataset.has_version(version):
            staging_name = f"{table_name}__{dataset.get_version(version).uuid[:8]}"
            self.drop_table(staging_name, if_exists=True)

    def dataset_rows_select(
        self,
        query: sa.Select,
        **kwargs,
    ) -> Iterator[Sequence[Any]]:
        """
        Fetch dataset rows from database.
        """
        codec = self.row_codec(query.selected_columns)
        with safe_closing(self.db.execute(query, **kwargs)) as rows:
            yield from codec.decode_rows(rows)

    def dataset_rows_select_from_ids(
        self,
        query: sa.Select,
        ids: Iterable[RowsOutput],
        is_batched: bool,
    ) -> Iterator[RowsOutput]:
        """
        Fetch dataset rows from database using a list of IDs.
        """
        if (id_col := query.selected_columns.get("sys__id")) is None:
            raise RuntimeError("sys__id column not found in query")

        query = query._clone().offset(None).limit(None).order_by(None)

        if is_batched:
            id_index = next(
                i for i, column in enumerate(query.selected_columns) if column is id_col
            )

            def fetch(batches):
                rows_by_id = defaultdict(list)
                row_ids = itertools.chain.from_iterable(batches)
                for row in self.dataset_rows_select(query.where(id_col.in_(row_ids))):
                    rows_by_id[row[id_index]].append(row)
                for batch in batches:
                    yield [
                        row
                        for row_id in dict.fromkeys(batch)
                        for row in rows_by_id[row_id]
                    ]

            batches: list[RowsOutput] = []
            count = 0
            for batch in ids:
                if batches and count + len(batch) > DEFAULT_BATCH_SIZE:
                    yield from fetch(batches)
                    batches = []
                    count = 0
                batches.append(batch)
                count += len(batch)
            if batches:
                yield from fetch(batches)
        else:
            yield from self.dataset_rows_select(query.where(id_col.in_(ids)))

    @abstractmethod
    def get_dataset_sources(
        self, dataset: DatasetRecord, version: str
    ) -> list[StorageURI]: ...

    def rename_dataset_tables(
        self, dataset: DatasetRecord, dataset_updated: DatasetRecord
    ) -> None:
        """
        Renames all dataset version tables when parts of the dataset that
        are used in constructing table name are updated.
        If nothing important is changed, nothing will be renamed (no DB calls
        will be made at all).
        """
        for v in dataset_updated.all_versions:
            if v.is_removed or v.is_external or not dataset.has_version(v.version):
                continue
            src = self.dataset_table_name(dataset, v.version)
            dest = self.dataset_table_name(dataset_updated, v.version)
            if src == dest:
                continue
            self.db.rename_table(src, dest)

    def dataset_rows_count(self, dataset: DatasetRecord, version=None) -> int | None:
        """Returns total number of rows in a dataset"""
        v = dataset.get_version(version or dataset.latest_version)
        if v.is_external:
            return v.num_objects
        dr = self.dataset_rows(dataset, version)
        table = dr.get_table()
        query = sa.select(sa.func.count(table.c.sys__id))
        (res,) = self.db.execute(query)
        return res[0]

    def _dataset_stats_for_table(
        self, dataset: DatasetRecord, table: "FromClause"
    ) -> tuple[int | None, int | None]:
        schema = SignalSchema.deserialize(dataset.feature_schema)
        size_column_names = {
            c.db_name
            for node in schema.graph.all_nodes
            if node.model_cls is not None
            and issubclass(node.model_cls, File)
            and (c := node.children_by_name.get("size")) is not None
        }
        expressions: tuple[_ColumnsClauseArgument[Any], ...] = (
            sa.func.count(table.c.sys__id),
        )
        size_columns = [c for c in table.c if c.name in size_column_names]

        if size_columns:
            expressions = (*expressions, sa.func.sum(sum(size_columns)))
        query = sa.select(*expressions)
        ((nrows, *rest),) = self.db.execute(query)
        return nrows, rest[0] if rest else 0

    def dataset_table_for_version(
        self, dataset: DatasetRecord, version: str
    ) -> "FromClause":
        if schema := dataset.get_schema(version):
            sys_cols = self.dataset_row_cls.sys_columns()
            sys_names = {c.name for c in sys_cols}
            known_cols = [
                *sys_cols,
                *(
                    sa.Column(name, typ() if isinstance(typ, type) else typ)
                    for name, typ in schema.items()
                    if name not in sys_names
                ),
            ]
            return self.dataset_table_selectable(dataset, version, known_cols)
        return self.dataset_rows(dataset, version).get_table()

    def dataset_table_preview(
        self, table: "FromClause", limit: int
    ) -> list[dict[str, Any]]:
        col_keys = list(table.c.keys())
        return [
            dict(zip(col_keys, row, strict=True))
            for row in self.dataset_rows_select(sa.select(table).limit(limit))
        ]

    def dataset_version_info(
        self,
        dataset: DatasetRecord,
        version: str,
        *,
        include_stats: bool,
        preview_limit: int,
    ) -> tuple[int | None, int | None, list[dict[str, Any]]]:
        num_objects = size = None
        if include_stats:
            num_objects, size = self.dataset_stats(dataset, version)
        table = self.dataset_rows(dataset, version).get_table()
        return num_objects, size, self.dataset_table_preview(table, preview_limit)

    def dataset_stats(
        self, dataset: DatasetRecord, version: str
    ) -> tuple[int | None, int | None]:
        """
        Returns tuple with dataset stats: total number of rows and total dataset size.
        """
        if not self.has_table(self.dataset_table_name(dataset, version)):
            return None, None
        return self._dataset_stats_for_table(
            dataset, self.dataset_table_for_version(dataset, version)
        )

    def insert_stored_rows(
        self,
        table: sa.Table,
        columns: Sequence[str],
        rows: Iterable[tuple],
        batch_size: int | None = None,
    ) -> None:
        """Insert rows already in stored form (``RowCodec.encode``), in the order
        of ``columns``, in blocks of ``batch_size``."""
        if "sys__id" not in columns and "sys__id" in table.c:
            with self.writer(table, columns, batch_size=batch_size) as w:
                w.extend(rows)
            return
        for block in batched(rows, batch_size or self.INSERT_BATCH_SIZE):
            self.insert_block(table, columns, list(block))

    def writer(
        self,
        table: sa.Table,
        columns: Sequence[str],
        writer_no: int = 0,
        parts: sa.Table | None = None,
        batch_size: int | None = None,
    ) -> Writer:
        """A writer of rows into table, with ids and a ledger: see ``Writer``."""
        return Writer(self, table, columns, writer_no, parts, batch_size)

    def create_parts_table(self, name: str) -> sa.Table:
        """Create an empty ledger: see ``Writer``."""
        return self.create_udf_table(parts_columns(), name=name)

    def insert_arrow(
        self,
        table: sa.Table,
        batch: "pa.RecordBatch",
    ) -> None:
        """Insert a batch of stored values, including explicit sys__id."""
        self.insert_block(
            table,
            batch.schema.names,
            list(zip(*(c.to_pylist() for c in batch.columns), strict=True)),
        )

    @abstractmethod
    def insert_block(
        self,
        table: sa.Table,
        columns: Sequence[str],
        rows: Sequence[tuple],
        parts: sa.Table | None = None,
        ledger: Sequence[tuple] = (),
    ) -> None:
        """Insert rows, which carry their sys__id, then the ledger rows of the
        parts they finish. A ledger row must not become visible before the rows
        it covers: insert both in one transaction, or the rows first. Both are
        lists, so an insert retried after a lock error sees every row again."""

    @abstractmethod
    def claim_writer_no(self, parts: sa.Table) -> int:
        """Claim the next writer_no of the table whose ledger is parts, atomically
        and durably: a claim row ``(NULL, writer_no, lo, hi)`` with the empty
        range ``lo = writer_no << ID_BITS | 1``, ``hi = lo - 1``. Numbers are
        never reused, so a restart cannot collide with an earlier attempt."""

    def delete_id_ranges(
        self, table: sa.Table, ranges: Sequence[tuple[int, int]]
    ) -> None:
        """Delete the rows whose sys__id lies in any inclusive (lo, hi) range,
        a hundred ranges per statement: an OR of thousands is too deep for SQL
        parsers (SQLite stops at a depth of 1000)."""
        id_col = table.c.sys__id
        for batch in batched(ranges, 100):
            terms = (id_col.between(lo, hi) for lo, hi in batch)
            self.db.execute(table.delete().where(sa.or_(*terms)))

    def trim_to_ledger(self, table: sa.Table, parts: sa.Table) -> None:
        """Delete the rows outside the ledger's committed ranges: one range per
        writer, from the end of its committed prefix to the next writer's first id."""
        committed = self.db.execute(
            sa.select(parts.c.writer_no, sa.func.max(parts.c.hi))
            .group_by(parts.c.writer_no)
            .order_by(parts.c.writer_no)
        )
        gaps, lo = [], 0
        for writer_no, hi in committed:
            if (first := (writer_no << ID_BITS) + 1) > lo:
                gaps.append((lo, first - 1))
            lo = max(lo, hi + 1)
        gaps.append((lo, MAX_ID))
        self.delete_id_ranges(table, gaps)

    @abstractmethod
    def instr(self, source, target) -> sa.ColumnElement:
        """
        Return SQLAlchemy Boolean determining if a target substring is present in
        source string column
        """

    def prefix_match(self, col: sa.ColumnElement, prefix: str) -> sa.ColumnElement:
        """
        Return SQLAlchemy Boolean matching rows whose `col` starts with `prefix`,
        with `prefix` taken literally.

        `%` and `_` are LIKE wildcards, so the prefix is escaped and the escape
        character declared alongside it -- the standard spelling, and the one
        SQLite needs, since it has no default escape character of its own.

        Backends whose LIKE cannot take an ESCAPE clause should override this and
        rely on their own default escape character instead.
        """
        return col.startswith(sql_escape_like(prefix), escape=LIKE_ESCAPE_CHAR)

    @abstractmethod
    def get_table(self, name: str) -> sa.Table:
        """
        Returns a SQLAlchemy Table object by name. If table doesn't exist, it should
        create it
        """

    def rename_table(self, old_table: sa.Table, new_name: str) -> sa.Table:
        """Rename table and return new Table object with same schema."""
        self.db.rename_table(old_table.name, new_name)

        return sa.Table(
            new_name,
            self.db.metadata,
            *[sa.Column(c.name, c.type) for c in old_table.columns],
        )

    def dataset_parquet_path(self, table_name: str) -> str | None:
        """Return the managed Parquet file path for ``table_name``, or ``None``."""
        return None

    def stage_dataset_from_parquet(self, src_pq: str) -> Any | None:
        """Stage an immutable managed Parquet file directly, or return ``None``."""
        return None

    def stage_dataset_from_query(
        self,
        query: sa.Select,
        columns: Sequence["sa.Column"],
        *,
        preserve_sys_ids: bool = False,
    ) -> Any:
        """Materialize ``query`` into a backend-owned staged artifact prior to
        dataset version publication."""
        temp_table = self.create_dataset_rows_table(
            self.temp_table_name(), columns=columns
        )
        try:
            self.insert_into(temp_table, query, preserve_sys_ids=preserve_sys_ids)
        except BaseException:
            with contextlib.suppress(Exception):
                with self.clone(use_new_connection=True) as cleanup_wh:
                    cleanup_wh.drop_table(temp_table, if_exists=True)
            raise
        return temp_table

    def publish_staged_dataset(
        self,
        staged: Any,
        dataset: DatasetRecord,
        version: str,
    ) -> None:
        """Atomically publish a staged artifact to the final dataset version."""
        self.rename_table(staged, self.dataset_table_name(dataset, version))

    def cleanup_staged_dataset(self, staged: Any) -> None:
        """Best-effort cleanup of an unpublished staged artifact."""
        if staged is not None:
            self.drop_table(staged, if_exists=True)

    @abstractmethod
    def export_dataset_table(
        self,
        bucket: str,
        dataset: DatasetRecord,
        version: str,
        *,
        file_format: str | None = None,
        base_file_name: str,
        client_config=None,
    ) -> None:
        """Exports dataset table to the cloud, e.g to some s3 bucket"""

    def add_node_type_where(
        self,
        query: sa.Select,
        type: str,
        dataset_rows: "DataTable",
        include_subobjects: bool = True,
    ) -> sa.Select:
        dr = dataset_rows

        def col(name: str):
            return getattr(query.selected_columns, dr.col_name(name))

        file_group: Sequence[int]
        if type in {"f", "file", "files"}:
            if include_subobjects:
                file_group = DirTypeGroup.SUBOBJ_FILE
            else:
                file_group = DirTypeGroup.FILE
        elif type in {"d", "dir", "directory", "directories"}:
            if include_subobjects:
                file_group = DirTypeGroup.SUBOBJ_DIR
            else:
                file_group = DirTypeGroup.DIR
        else:
            raise ValueError(f"invalid file type: {type!r}")

        q = query.where(col("dir_type").in_(file_group))
        if not include_subobjects:
            q = q.where((col("location") == "") | (col("location").is_(None)))
        return q

    def get_nodes(self, query, dataset_rows: "DataTable") -> Iterator[Node]:
        """
        This gets nodes based on the provided query, and should be used sparingly,
        as it will be slow on any OLAP database systems.
        """
        dr = dataset_rows
        columns = [c.name for c in query.selected_columns]
        for row in self.dataset_rows_select(query):
            d = dict(zip(columns, row, strict=False))
            yield Node.from_row(d, file_prefix=dr.column)

    def get_dirs_by_parent_path(
        self,
        dataset_rows: "DataTable",
        parent_path: str,
    ) -> Iterator[Node]:
        """Gets nodes from database by parent path, with optional filtering"""
        dr = dataset_rows
        query = self._find_query(
            dr,
            parent_path,
            type="dir",
            conds=[pathfunc.parent(sa.Column(dr.col_name("path"))) == parent_path],
            order_by=[dr.col_name("source"), dr.col_name("path")],
        )
        return self.get_nodes(query, dr)

    def _get_nodes_by_glob_path_pattern(
        self,
        dataset_rows: "DataTable",
        path_list: list[str],
        glob_name: str,
        column="file",
    ) -> Iterator[Node]:
        """Finds all Nodes that correspond to GLOB like path pattern."""
        dr = dataset_rows
        de = dr.dir_expansion()
        q = de.query(
            dr.select().where(dr.c("is_latest") == true()).subquery()
        ).subquery()
        path_glob = "/".join([*path_list, glob_name])
        dirpath = path_glob[: -len(glob_name)]
        relpath = sa.func.substr(de.c(q, "path"), len(dirpath) + 1)

        return self.get_nodes(
            self.expand_query(de, q, dr)
            .where(
                (de.c(q, "path").op("GLOB", is_comparison=True)(path_glob))
                & ~self.instr(relpath, "/")
                & (de.c(q, "path") != dirpath)
            )
            .order_by(de.c(q, "source"), de.c(q, "path"), de.c(q, "version")),
            dr,
        )

    def _get_node_by_path_list(
        self, dataset_rows: "DataTable", path_list: list[str], name: str
    ) -> "Node":
        """
        Gets node that correspond some path list, e.g ["data-lakes", "dogs-and-cats"]
        """
        parent = "/".join(path_list)
        dr = dataset_rows
        de = dr.dir_expansion()
        q = de.query(
            dr.select().where(dr.c("is_latest") == true()).subquery()
        ).subquery()
        q = self.expand_query(de, q, dr)

        columns = q.selected_columns
        q = q.where(columns[dr.col_name("path")] == get_path(parent, name)).order_by(
            *(columns[dr.col_name(field)] for field in ("source", "path", "version"))
        )
        node = next(self.get_nodes(q, dr), None)
        if node is None:
            path = f"{parent}/{name}"
            raise FileNotFoundError(f"Unable to resolve path {path!r}")
        return node

    def _populate_nodes_by_path(
        self, dataset_rows: "DataTable", path_list: list[str]
    ) -> list[Node]:
        """
        Puts all nodes found by path_list into the res input variable.
        Note that path can have GLOB like pattern matching which means that
        res can have multiple nodes as result.
        If there is no GLOB pattern, res should have one node as result that
        match exact path by path_list
        """
        if not path_list:
            return [self._get_node_by_path_list(dataset_rows, [], "")]
        matched_paths: list[list[str]] = [[]]
        for curr_name in path_list[:-1]:
            if glob.has_magic(curr_name):
                new_paths: list[list[str]] = []
                for path in matched_paths:
                    nodes = self._get_nodes_by_glob_path_pattern(
                        dataset_rows, path, curr_name
                    )
                    new_paths.extend([*path, n.name] for n in nodes if n.is_container)
                matched_paths = new_paths
            else:
                for path in matched_paths:
                    path.append(curr_name)
        curr_name = path_list[-1]
        if glob.has_magic(curr_name):
            result: list[Node] = []
            for path in matched_paths:
                nodes = self._get_nodes_by_glob_path_pattern(
                    dataset_rows, path, curr_name
                )
                result.extend(nodes)
        else:
            result = []
            for path in matched_paths:
                try:
                    node = self._get_node_by_path_list(dataset_rows, path, curr_name)
                except FileNotFoundError:
                    continue
                result.append(node)
            if not result and matched_paths:
                pattern = "/".join(path_list)
                raise FileNotFoundError(f"Unable to resolve path {pattern!r}")
        return result

    @staticmethod
    def expand_query(dir_expansion, dir_expanded_query, dataset_rows: "DataTable"):
        dr = dataset_rows
        de = dir_expansion
        q = dir_expanded_query

        def with_default(column):
            default = getattr(
                attrs.fields(Node), dr.without_object(column.name)
            ).default
            return sa.func.coalesce(column, default).label(column.name)

        return sa.select(
            q.c.sys__id,
            sa.case(
                (de.c(q, "is_dir") == true(), DirType.DIR), else_=DirType.FILE
            ).label(dr.col_name("dir_type")),
            de.c(q, "path"),
            with_default(dr.c("etag")),
            de.c(q, "version"),
            with_default(dr.c("is_latest")),
            dr.c("last_modified"),
            with_default(dr.c("size")),
            with_default(dr.c("rand", column="sys")),
            dr.c("location"),
            de.c(q, "source"),
            *([with_default(dr.c("md5"))] if dr.col_name("md5") in dr.columns else []),
        ).select_from(q.outerjoin(dr.table, q.c.sys__id == dr.c("id", column="sys")))

    def get_node_by_path(self, dataset_rows: "DataTable", path: str) -> Node:
        """Gets node that corresponds to some path"""
        if path == "":
            return Node.root()
        dr = dataset_rows
        if not path.endswith("/"):
            query = dr.select().where(
                dr.c("path") == path,
                dr.c("is_latest") == true(),
            )
            node = next(self.get_nodes(query, dr), None)
            if node:
                return node
            path += "/"
        query = sa.select(1).where(
            dr.select()
            .where(
                dr.c("is_latest") == true(),
                self.prefix_match(dr.c("path"), path),
            )
            .exists()
        )
        row = next(self.db.execute(query), None)
        if not row:
            raise FileNotFoundError(f"Unable to resolve path {path}")
        path = path.removesuffix("/")
        return Node.from_dir(path)

    def expand_path(self, dataset_rows: "DataTable", path: str) -> list[Node]:
        """Simulates Unix-like shell expansion"""
        clean_path = path.lstrip("/").removesuffix("/")
        path_list = clean_path.split("/") if clean_path != "" else []
        res = self._populate_nodes_by_path(dataset_rows, path_list)
        if path.endswith("/"):
            res = [node for node in res if node.dir_type in DirTypeGroup.SUBOBJ_DIR]
        return res

    def select_node_fields_by_parent_path(
        self,
        dataset_rows: "DataTable",
        parent_path: str,
        fields: Iterable[str],
    ) -> Iterator[tuple[Any, ...]]:
        """
        Gets latest-version file nodes from the provided parent path
        """
        dr = dataset_rows
        de = dr.dir_expansion()
        q = de.query(
            dr.select().where(dr.c("is_latest") == true()).subquery()
        ).subquery()
        where_cond = pathfunc.parent(de.c(q, "path")) == parent_path
        if parent_path == "":
            # Exclude the root dir
            where_cond = where_cond & (de.c(q, "path") != "")
        inner_query = self.expand_query(de, q, dr).where(where_cond).subquery()

        def field_to_expr(f):
            if f == "name":
                return pathfunc.name(de.c(inner_query, "path"))
            return de.c(inner_query, f)

        return self.db.execute(
            sa.select(*(field_to_expr(f) for f in fields)).order_by(
                de.c(inner_query, "source"),
                de.c(inner_query, "path"),
                de.c(inner_query, "version"),
            )
        )

    def select_node_fields_by_parent_path_tar(
        self, dataset_rows: "DataTable", parent_path: str, fields: Iterable[str]
    ) -> Iterator[tuple[Any, ...]]:
        """
        Gets latest-version file nodes from the provided parent path
        """
        dr = dataset_rows
        dirpath = f"{parent_path}/"

        def field_to_expr(f):
            if f == "name":
                return pathfunc.name(dr.c("path"))
            return dr.c(f)

        q = (
            sa.select(*(field_to_expr(f) for f in fields))
            .where(
                self.prefix_match(dr.c("path"), dirpath),
                ~self.instr(pathfunc.name(dr.c("path")), "/"),
                dr.c("is_latest") == true(),
            )
            .order_by(dr.c("source"), dr.c("path"), dr.c("version"), dr.c("etag"))
        )
        return self.db.execute(q)

    def size(
        self,
        dataset_rows: "DataTable",
        node: Node | dict[str, Any],
        count_files: bool = False,
    ) -> tuple[int, int]:
        """
        Calculates size of some node (and subtree below node).
        Returns size in bytes as int and total files as int
        """
        if isinstance(node, dict):
            is_dir = node.get("is_dir", node["dir_type"] in DirTypeGroup.SUBOBJ_DIR)
            node_size = node["size"]
            path = node["path"]
        else:
            is_dir = node.is_container
            node_size = node.size
            path = node.path
        if not is_dir:
            # Return node size if this is not a directory
            return node_size, 1

        # "d/" is the folder named "" in "d": its files match "d//*"
        sub_glob = f"{path}/*" if path else "*"
        dr = dataset_rows
        selections: list[sa.ColumnElement] = [
            sa.func.sum(dr.c("size")),
        ]
        if count_files:
            selections.append(sa.func.count())
        results = next(
            self.db.execute(
                dr.select(*selections).where(
                    (dr.c("path").op("GLOB", is_comparison=True)(sub_glob))
                    & (dr.c("is_latest") == true())
                )
            ),
            (0, 0),
        )
        if count_files:
            return results[0] or 0, results[1] or 0
        return results[0] or 0, 0

    def _find_query(
        self,
        dataset_rows: "DataTable",
        parent_path: str,
        fields: Sequence[str] | None = None,
        type: str | None = None,
        conds=None,
        order_by: str | list[str] | None = None,
        include_subobjects: bool = True,
    ) -> sa.Select:
        if not conds:
            conds = []

        dr = dataset_rows
        de = dr.dir_expansion()
        q = de.query(
            dr.select().where(dr.c("is_latest") == true()).subquery()
        ).subquery()
        q = self.expand_query(de, q, dr).subquery()
        path = de.c(q, "path")

        if parent_path:
            sub_glob = f"{parent_path}/*"
            conds.append(path.op("GLOB", is_comparison=True)(sub_glob))
        else:
            conds.append(path != "")

        columns = q.c
        if fields:
            columns = [getattr(columns, f) for f in fields]

        query = sa.select(*columns)
        query = query.where(*conds)
        if type is not None:
            query = self.add_node_type_where(query, type, dr, include_subobjects)
        if order_by is not None:
            if isinstance(order_by, str):
                order_by = [order_by]
            query = query.order_by(*order_by)
        return query

    def get_subtree_files(
        self,
        dataset_rows: "DataTable",
        node: Node,
        sort: list[str] | str | None = None,
        include_subobjects: bool = True,
    ) -> Iterator[NodeWithPath]:
        """
        Returns all file nodes that are "below" some node.
        Nodes can be sorted as well.
        """
        dr = dataset_rows
        query = self._find_query(
            dr,
            node.path,
            type="f",
            include_subobjects=include_subobjects,
        )
        if sort is not None:
            if not isinstance(sort, list):
                sort = [sort]
            query = query.order_by(*(sa.text(dr.col_name(s)) for s in sort))  # type: ignore [attr-defined]

        prefix_len = len(node.path)

        def make_node_with_path(node: Node) -> NodeWithPath:
            return NodeWithPath(
                node, node.path[prefix_len:].removeprefix("/").split("/")
            )

        return map(make_node_with_path, self.get_nodes(query, dr))

    def find(
        self,
        dataset_rows: "DataTable",
        node: Node,
        fields: Sequence[str],
        type=None,
        conds=None,
        order_by=None,
    ) -> Iterator[tuple[Any, ...]]:
        """
        Finds nodes that match certain criteria and only looks for latest nodes
        under the passed node.
        """
        dr = dataset_rows
        fields = [dr.col_name(f) for f in fields]
        query = self._find_query(
            dr,
            node.path,
            fields=fields,
            type=type,
            conds=conds,
            order_by=order_by,
        )
        return self.db.execute(query)

    def create_udf_table(
        self,
        columns: Sequence["sa.Column"] = (),
        name: str | None = None,
    ) -> sa.Table:
        """
        Create a temporary table for storing custom signals generated by a UDF.
        SQLite TEMPORARY tables cannot be directly used as they are process-specific,
        and UDFs are run in other processes when run in parallel.

        Returns:
            table: The created SQLAlchemy Table object
        """
        columns = [
            c
            for c in columns
            if c.name not in [col.name for col in self.dataset_row_cls.sys_columns()]
        ]
        tbl = sa.Table(
            name or self.udf_table_name(),
            sa.MetaData(),
            *self.dataset_row_cls.sys_columns(),
            *columns,
        )
        self.db.create_table(tbl, if_not_exists=True, kind="udf")
        return tbl

    @abstractmethod
    def insert_into(
        self,
        table: sa.Table,
        query: sa.Select,
        progress_cb: Callable[[int], None] | None = None,
        preserve_sys_ids: bool = False,
    ) -> None:
        """
        Insert the results of a query into an existing table.

        By default, sys__id is stripped and fresh sequential IDs are generated.
        When preserve_sys_ids=True, existing sys__id values from the query
        are kept (used for checkpoint continuation).
        """

    def create_table_from_query(
        self,
        name: str,
        query: sa.Select,
        create_fn: Callable[[str], sa.Table],
        progress_cb: Callable[[int], None] | None = None,
        preserve_sys_ids: bool = False,
    ) -> sa.Table:
        """
        Atomically create and populate a table from a query.

        Uses a staging pattern to ensure the final table only exists when fully
        populated. This prevents race conditions and ensures data consistency
        if the operation fails mid-way.

        Leftover staging tables (tmp_*) are cleaned by system maintenance.

        Args:
            name: Final table name
            query: Query to populate the table from
            create_fn: Function that creates an empty table given a name
            progress_cb: Optional callback for progress updates

        Returns:
            The created and populated table
        """
        staging_name = self.temp_table_name()
        staging_table = create_fn(staging_name)

        try:
            self.insert_into(
                staging_table,
                query,
                progress_cb=progress_cb,
                preserve_sys_ids=preserve_sys_ids,
            )
        except BaseException:
            self.drop_table(staging_table, if_exists=True)
            raise

        try:
            return self.rename_table(staging_table, name)
        except TableRenameError:
            # Another process won the race - clean up our staging table
            self.drop_table(staging_table, if_exists=True)
            if self.has_table(name):
                return self.get_table(name)
            raise

    @abstractmethod
    def join(
        self,
        left: "_FromClauseArgument",
        right: "_FromClauseArgument",
        onclause: "_OnClauseArgument",
        inner: bool = True,
        full: bool = False,
        columns=None,
    ) -> sa.Select:
        """
        Join two tables together.
        """

    def subtract_query(
        self,
        source_query: sa.Select,
        target_query: sa.Select,
        key_pairs: Sequence[tuple[str, str]],
    ) -> sa.Selectable:
        """
        Build an anti-join query for subtract semantics.

        Default implementation uses LEFT JOIN with NULL-safe key comparison.
        Warehouses can override this for backend-specific behavior.
        """
        assert key_pairs, "key_pairs must not be empty"
        suffix = _next_subtract_id()
        sq = source_query.cte(f"__dc_src_cte_{suffix}")
        tq = target_query.cte(f"__dc_tgt_cte_{suffix}")

        target_key_cols = [
            tq.c[right] if left == right else tq.c[right].label(left)
            for left, right in key_pairs
        ]
        target_keys = (
            sa.select(
                *target_key_cols,
                sa.literal(1).label("__dc_match"),
            )
            .distinct()
            .subquery(f"__dc_tgt_keys_{suffix}")
        )

        def _key_eq(left_col, right_col):  # noqa: PLR0911
            from datachain.sql.types import (
                Binary,
                DateTime,
                Float,
                Float64,
                Int,
                String,
            )

            lt, rt = left_col.type, right_col.type
            if type(lt) is type(rt):
                return left_col.is_not_distinct_from(right_col)
            num_types = (Int, Float, sa.Integer, sa.Float, sa.Numeric)
            str_types = (String, sa.String)
            dt_types = (DateTime, sa.DateTime)
            if isinstance(lt, num_types) and isinstance(rt, num_types):
                if isinstance(lt, (Float, sa.Float)) and isinstance(
                    rt, (Float, sa.Float)
                ):
                    return sa.cast(left_col, Float64()).is_not_distinct_from(
                        sa.cast(right_col, Float64())
                    )
                return left_col.is_not_distinct_from(right_col)
            if isinstance(lt, str_types) and isinstance(rt, str_types):
                return left_col.is_not_distinct_from(right_col)
            if isinstance(lt, dt_types) and isinstance(rt, dt_types):
                return left_col.is_not_distinct_from(right_col)
            if isinstance(lt, (Binary, sa.LargeBinary)) or isinstance(
                rt, (Binary, sa.LargeBinary)
            ):
                return sa.and_(left_col.is_(None), right_col.is_(None))
            return sa.cast(left_col, sa.String()).is_not_distinct_from(
                sa.cast(right_col, sa.String())
            )

        on_clause = sa.and_(
            *[_key_eq(sq.c[left], target_keys.c[left]) for left, _ in key_pairs]
        )

        return (
            sa.select(sq)
            .select_from(sq.outerjoin(target_keys, on_clause))
            .where(target_keys.c["__dc_match"].is_(None))
        )

    def unnest_query(
        self,
        query: sa.Select,
        source_col: str,
        output_columns: Sequence[UnnestColumnSpec],
        *,
        drop_source: bool = True,
        index_col: tuple[str, Any] | None = None,
        keep_empty: bool = False,
    ) -> sa.Select:
        """Explode a SQL array/list column into one row per element."""
        raise NotImplementedError(
            f"unnest() is not implemented for dialect {self.dialect.name!r}"
        )

    @abstractmethod
    def create_pre_udf_table(self, query: sa.Select, name: str) -> sa.Table:
        """
        Create a temporary table from a query for use in a UDF.
        """

    def is_temp_table_name(self, name: str) -> bool:
        """Returns if the given table name refers to a temporary
        or no longer needed table."""
        return name.startswith(self.TMP_TABLE_NAME_PREFIX)

    def get_temp_table_names(self) -> list[str]:
        return [t for t in self.list_tables() if self.is_temp_table_name(t)]

    def cleanup_tables(self, names: Iterable[str]) -> None:
        """
        Drop tables passed.

        This should be implemented to ensure that the provided tables
        are cleaned up as soon as they are no longer needed.
        """
        for name in set(names):
            self.drop_table(name, if_exists=True)

    def cleanup_orphan_files(
        self,
        *,
        known_version_ids: set[int] | Callable[[], set[int] | None] | None = None,
        staging_dirs: Sequence[str] | None = None,
        min_age_seconds: float = 3600.0,
    ) -> int:
        """Remove dead-process temporary files, spill directories, stale staging
        directories, and unreferenced dataset files if any.

        Callers should pass a callable (rather than a pre-fetched set) for
        ``known_version_ids`` whenever ``min_age_seconds`` is small or concurrent
        writers may exist, so metastore IDs are queried after scanning disk.

        Returns the number of removed files/directories.
        """
        return 0

    def has_checkpoint_storage(self, run_group_id: str) -> bool:
        """Return whether warehouse checkpoint storage exists for ``run_group_id``."""
        return False

    def cleanup_run_group_checkpoints(
        self,
        run_group_id: str,
        checkpoints: Sequence["Checkpoint"],
        *,
        check_active: Callable[[], bool],
        before_drop: Callable[[list["Checkpoint"]], None] | None = None,
    ) -> list["Checkpoint"]:
        """Clean up UDF checkpoint tables for a finished run group under locking."""
        return []

    def cleanup_checkpoint_tables(
        self,
        checkpoints: Sequence["Checkpoint"],
        inactive_group_ids: Sequence[str],
        *,
        job_to_group: dict[str, str] | None = None,
    ) -> list["Checkpoint"]:
        """Drop warehouse tables for expired checkpoints and inactive run groups.

        Returns the subset of `checkpoints` whose warehouse state was cleaned up
        and may be marked DELETED in the metastore.
        """
        from datachain.checkpoint import Checkpoint
        from datachain.data_storage.schema import parts_table_name

        output_tables = [ch.table_name for ch in checkpoints]
        for ch in checkpoints:
            if ch.partial:
                output_tables.append(parts_table_name(ch.table_name))
                output_tables.extend(self.list_tables(pattern=f"{ch.table_name}_%"))
        output_tables = list(dict.fromkeys(output_tables))
        if output_tables:
            logger.info(
                "Removing %d UDF output tables: %s", len(output_tables), output_tables
            )
            self.cleanup_tables(output_tables)

        expired_job_ids = {ch.job_id for ch in checkpoints}
        all_partition_tables = self.list_tables(
            pattern=Checkpoint.partition_table_pattern()
        )
        partition_tables = [
            t
            for t in all_partition_tables
            if any(job_id in t for job_id in expired_job_ids)
        ]
        if partition_tables:
            logger.info(
                "Removing %d partition tables: %s",
                len(partition_tables),
                partition_tables,
            )
            self.cleanup_tables(partition_tables)

        for group_id in inactive_group_ids:
            input_tables = self.list_tables(
                pattern=Checkpoint.input_table_pattern(group_id)
            )
            if input_tables:
                logger.info(
                    "Removing %d shared input tables: %s",
                    len(input_tables),
                    input_tables,
                )
                self.cleanup_tables(input_tables)

        return list(checkpoints)

    supports_native_scan: bool = False
    supports_local_native_scan: bool = False
    supports_native_file_row_number: bool = False
    supports_generic_http_native_scan: bool = False
    supported_native_formats: frozenset[str] = frozenset()
    supported_native_compressions: frozenset[str] = frozenset({"uncompressed"})
    remote_native_scan_hint: str = ""
    supports_local_native_export: bool = False
    supports_single_pass_native_copy: bool = False
    supports_arrow_export: bool = False
    supports_arrow_ingestion: bool = False

    def dataset_rows_arrow(self, query: "sa.Select") -> "pa.Table":
        """Fetch dataset rows from database as a PyArrow Table."""
        raise NotImplementedError

    def create_dataset_from_arrow(
        self,
        table_name: str,
        columns: Sequence["sa.Column"],
        arrow_table: "pa.Table",
    ) -> None:
        """Create and populate a dataset table directly from a PyArrow Table."""
        raise NotImplementedError

    def can_single_pass_copy(self, *, save: bool = False) -> bool:
        return bool(self.supports_single_pass_native_copy)

    def copy_query_to_file(
        self,
        query: "sa.Select",
        projections_sql: str,
        path: str,
        fmt: str,
        options_sql: str = "",
    ) -> None:
        """Export ``query`` directly to a local file via native SQL COPY."""
        raise NotImplementedError

    def rewrite_parquet_kv_metadata(
        self,
        path: str,
        columns: Sequence[str],
        options_sql: str,
    ) -> None:
        """Rewrite a local Parquet file in-place with updated COPY options."""
        raise NotImplementedError

    def read_parquet_stats_and_preview(
        self,
        path: str,
        columns: Sequence[str],
        size_columns: Sequence[str],
        preview_limit: int,
    ) -> tuple[int, list[tuple[Any, ...]]]:
        """Return ``(total_size, raw_preview_rows)`` from a local Parquet file."""
        raise NotImplementedError

    def build_native_scan_select(
        self,
        plan: Any,
        batch: Any,
        *,
        first_id: int = 1,
        validate_stored_rand: bool = False,
        skip_null_guards: bool = False,
        row_offsets: Sequence[int] | None = None,
    ) -> "sa.Select":
        """Build a SELECT reading one native file batch without materializing."""
        raise NotImplementedError

    def inspect_parquet_batch_footers(
        self,
        batch: Any,
        plan: Any,
        *,
        check_null_free: bool = False,
        compute_row_offsets: bool = False,
    ) -> tuple[bool, list[int] | None]:
        """Inspect Parquet footers for null-free stats and/or row offsets."""
        return (not check_null_free), None

    def native_scan_context(self, batch: Any, *, plan: Any = None) -> Any:
        """Context manager wrapping native scan execution (HTTP headers, errors)."""
        raise NotImplementedError

    def supports_remote_native_scan(self) -> bool:
        """Return True if this warehouse can read HTTPS scan URLs right now."""
        return False

    def insert_native_files(
        self,
        table: "sa.Table",
        plan: Any,
        batch: Any,
        *,
        first_id: int = 1,
    ) -> int:
        """Insert one bounded native file batch into ``table`` and return row count."""
        raise NotImplementedError


def _random_string(length: int) -> str:
    alphabet = string.ascii_letters + string.digits
    return "".join(secrets.choice(alphabet) for _ in range(length))


_subtract_counter = itertools.count()


def _next_subtract_id() -> int:
    """Return a unique suffix for subtract CTE naming."""
    return next(_subtract_counter)
