import logging
import math
import os
import sqlite3
import threading
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from datetime import date, datetime, time
from functools import cached_property, partial, wraps
from time import monotonic, sleep
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import sqlalchemy
from sqlalchemy import (
    Column,
    Integer,
    MetaData,
    Table,
    UniqueConstraint,
    select,
    text,
    update,
)
from sqlalchemy.dialects import sqlite
from sqlalchemy.schema import CreateIndex, CreateTable, DropTable
from sqlalchemy.sql import func
from sqlalchemy.sql.expression import cast
from sqlalchemy.sql.selectable import Select
from sqlalchemy.sql.visitors import iterate, replacement_traverse

import datachain.sql.sqlite
from datachain import json
from datachain.data_storage import AbstractDBMetastore, AbstractWarehouse
from datachain.data_storage.codec import (
    TypeCodec,
    base_decode,
    cast_arrow_column,
    compose,
    decode_datetime,
    decode_float,
    value_codec,
)
from datachain.data_storage.db_engine import DatabaseEngine
from datachain.data_storage.schema import DefaultSchema
from datachain.data_storage.warehouse import UnnestColumnSpec
from datachain.data_storage.writer import ID_BITS, LEDGER_COLUMNS
from datachain.dataset import DatasetRecord, StorageURI
from datachain.error import (
    DataChainError,
    OutdatedDatabaseSchemaError,
    TableMissingError,
)
from datachain.lib.utils import unique_name
from datachain.namespace import Namespace
from datachain.progress import tqdm
from datachain.project import Project
from datachain.sql.sqlite import create_user_defined_sql_functions, sqlite_dialect
from datachain.sql.sqlite.base import (
    _normalize_datetime_for_read,
    adapt_datetime,
    load_usearch_extension,
)
from datachain.sql.sqlite.types import adapt_array
from datachain.sql.types import (
    JSON,
    Array,
    Binary,
    Boolean,
    DateTime,
    Float,
    Int,
    String,
)
from datachain.utils import DataChainDir

if TYPE_CHECKING:
    from sqlalchemy import CTE, Subquery
    from sqlalchemy.dialects.sqlite import Insert
    from sqlalchemy.engine.base import Engine
    from sqlalchemy.schema import SchemaItem
    from sqlalchemy.sql._typing import _FromClauseArgument, _OnClauseArgument
    from sqlalchemy.sql.elements import ClauseElement, ColumnElement


logger = logging.getLogger("datachain")

_SQLITE_ADAPTER_LOCK = threading.Lock()
_PANDAS_SQLITE_ADAPTER_KEYS = (
    (date, sqlite3.PrepareProtocol),
    (datetime, sqlite3.PrepareProtocol),
    (time, sqlite3.PrepareProtocol),
)

RETRY_START_SEC = 0.01
RETRY_MAX_TIMES = 10
RETRY_FACTOR = 2
RECLAIM_BATCH_PAGES = 1024
RECLAIM_BUDGET_SEC = 0.5

DETECT_TYPES = sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES

datachain.sql.sqlite.setup()

quote_schema = sqlite_dialect.identifier_preparer.quote_schema
quote = sqlite_dialect.identifier_preparer.quote

# NOTE! This should be manually increased when we change our DB schema in codebase
SCHEMA_VERSION = 1

OUTDATED_SCHEMA_ERROR_MESSAGE = (
    "You have an old version of the database schema. Please refer to the documentation"
    " for more information."
)


def _get_in_memory_uri():
    return "file::memory:?cache=shared"


def _insert_sql(quote: Callable[[str], str], table: str, columns: Sequence[str]):
    if not columns:
        return f"INSERT INTO {quote(table)} DEFAULT VALUES"
    names = ", ".join(map(quote, columns))
    marks = ", ".join("?" * len(columns))
    return f"INSERT INTO {quote(table)} ({names}) VALUES ({marks})"  # noqa: S608


def get_retry_sleep_sec(retry_count: int) -> int:
    return RETRY_START_SEC * (RETRY_FACTOR**retry_count)


SQLITE_BUSY = 5
SQLITE_LOCKED = 6


def _is_sqlite_lock_error(exc: sqlite3.OperationalError) -> bool:
    """Return True if the OperationalError is a transient lock/busy error."""
    return getattr(exc, "sqlite_errorcode", None) in (SQLITE_BUSY, SQLITE_LOCKED)


def retry_sqlite_locks(func):
    # This retries the database modification in case of concurrent access
    @wraps(func)
    def wrapper(*args, **kwargs):
        exc = None
        for retry_count in range(RETRY_MAX_TIMES):
            try:
                return func(*args, **kwargs)
            except sqlite3.OperationalError as operror:
                if not _is_sqlite_lock_error(operror):
                    raise
                exc = operror
                sleep(get_retry_sleep_sec(retry_count))
        raise exc

    return wrapper


def get_db_file_in_memory(
    db_file: str | None = None, in_memory: bool = False
) -> str | None:
    """Get in-memory db_file and check that conflicting arguments are not provided."""
    if in_memory:
        if db_file and db_file != ":memory:":
            raise RuntimeError("A db_file cannot be specified if in_memory is True")
        db_file = ":memory:"
    return db_file


class SQLiteDatabaseEngine(DatabaseEngine):
    dialect = sqlite_dialect

    db: sqlite3.Connection
    db_file: str | None
    is_closed: bool

    def __init__(
        self,
        engine: "Engine",
        metadata: "MetaData",
        db: sqlite3.Connection,
        db_file: str | None = None,
        max_variable_number: int | None = 999,
    ):
        self.engine = engine
        self.metadata = metadata
        self.db = db
        self.db_file = db_file
        self.is_closed = False
        self.max_variable_number = max_variable_number

    @classmethod
    def from_db_file(cls, db_file: str | None = None) -> "SQLiteDatabaseEngine":
        return cls(*cls._connect(db_file=db_file))

    @staticmethod
    def _connect(
        db_file: str | None = None,
    ) -> tuple["Engine", "MetaData", sqlite3.Connection, str, int]:
        try:
            if db_file == ":memory:":
                # Enable multithreaded usage of the same in-memory db
                db = sqlite3.connect(
                    _get_in_memory_uri(), uri=True, detect_types=DETECT_TYPES
                )
            else:
                db_file = db_file or DataChainDir.find().db
                db = sqlite3.connect(db_file, detect_types=DETECT_TYPES)
            create_user_defined_sql_functions(db)
            engine = sqlalchemy.create_engine(
                "sqlite+pysqlite:///", creator=lambda: db, future=True
            )
            # ensure we run SA on_connect init (e.g it registers regexp function),
            # also makes sure that it's consistent. Otherwise in some cases it
            # seems we are getting different results if engine object is used in a
            # different thread first and engine is not used in the Main thread.
            engine.connect().close()

            db.isolation_level = None  # Use autocommit mode
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("PRAGMA page_size = 16384")  # takes effect on a new database
            db.execute("PRAGMA cache_size = -102400")  # 100 MiB
            # Switching to WAL requires an exclusive lock, so retry briefly
            # in case another process is initializing the same DB file.
            for attempt in range(6):
                try:
                    if (
                        db_file != ":memory:"
                        and db.execute("PRAGMA page_count").fetchone()[0] == 0
                    ):
                        db.execute("PRAGMA auto_vacuum = INCREMENTAL")
                    db.execute("PRAGMA journal_mode = WAL")
                    break
                except sqlite3.OperationalError as e:
                    if attempt == 5 or not _is_sqlite_lock_error(e):
                        raise
                    sleep(1)
            db.execute("PRAGMA synchronous = NORMAL")
            db.execute("PRAGMA case_sensitive_like = ON")

            max_variable_number = 999  # minimum in old SQLite versions
            for row in db.execute("PRAGMA compile_options;").fetchall():
                option = row[0]
                if option.startswith("MAX_VARIABLE_NUMBER="):
                    max_variable_number = int(option.split("=")[1])

            if os.environ.get("DEBUG_SHOW_SQL_QUERIES"):
                import sys

                db.set_trace_callback(lambda stmt: print(stmt, file=sys.stderr))

            load_usearch_extension(db)

            return engine, MetaData(), db, db_file, max_variable_number
        except RuntimeError:
            raise DataChainError("Can't connect to SQLite DB") from None

    def clone(self) -> "SQLiteDatabaseEngine":
        """Clones DatabaseEngine implementation."""
        return SQLiteDatabaseEngine.from_db_file(self.db_file)

    def clone_params(self) -> tuple[Callable[..., Any], list[Any], dict[str, Any]]:
        """
        Returns the function, args, and kwargs needed to instantiate a cloned copy
        of this DatabaseEngine implementation, for use in separate processes
        or machines.
        """
        return (
            SQLiteDatabaseEngine.from_db_file,
            [str(self.db_file)],
            {},
        )

    @classmethod
    def serialize_callable_name(cls) -> str:
        return "sqlite.from_db_file"

    def _reconnect(self) -> None:
        if not self.is_closed:
            raise RuntimeError("Cannot reconnect on still-open DB!")
        engine, metadata, db, db_file, max_variable_number = self._connect(
            db_file=self.db_file
        )
        self.engine = engine
        self.metadata = metadata
        self.db = db
        self.db_file = db_file
        self.max_variable_number = max_variable_number
        self.is_closed = False

    def get_table(self, name: str) -> Table:
        if not self.is_closed and (table := self.metadata.tables.get(name)) is not None:
            return table
        return self.reflect_table(name)

    @retry_sqlite_locks
    def reflect_table(self, name: str) -> Table:
        if self.is_closed:
            self._reconnect()
        cached = self.metadata.tables.get(name)
        try:
            columns = sqlalchemy.inspect(self.engine).get_columns(name)
        except sqlalchemy.exc.NoSuchTableError as exc:
            if cached is not None:
                self.metadata.remove(cached)
            raise TableMissingError(f"Table '{name}' not found") from exc
        if cached is not None and (
            [c.name for c in cached.columns] != [col["name"] for col in columns]
            or [c.name for c in cached.primary_key.columns]
            != [col["name"] for col in columns if col.get("primary_key")]
        ):
            self.metadata.remove(cached)
        return Table(
            name,
            self.metadata,
            *(
                Column(
                    col["name"],
                    col["type"],
                    *(
                        (
                            sqlalchemy.Computed(
                                computed["sqltext"],
                                persisted=computed.get("persisted"),
                            ),
                        )
                        if (computed := col.get("computed")) is not None
                        else ()
                    ),
                    nullable=col["nullable"],
                    server_default=(
                        text(str(col["default"]))
                        if col["default"] is not None
                        else None
                    ),
                    primary_key=bool(col.get("primary_key")),
                )
                for col in columns
            ),
            extend_existing=True,
        )

    @classmethod
    def compile_to_args(
        cls, statement: "ClauseElement", **kwargs
    ) -> tuple[str] | tuple[str, dict[str, Any]]:
        args = super().compile_to_args(statement, **kwargs)
        if len(args) == 2:
            sql, params = args
            if any(isinstance(v, datetime) for v in params.values()):
                params = {
                    k: adapt_datetime(v) if isinstance(v, datetime) else v
                    for k, v in params.items()
                }
            return sql, params
        return args

    @retry_sqlite_locks
    def execute(self, query) -> sqlite3.Cursor:
        if self.is_closed:
            # Reconnect in case of being closed previously.
            self._reconnect()
        return self.db.execute(*self.compile_to_args(query))

    @retry_sqlite_locks
    def executemany(self, sql: str, params) -> None:
        self.db.executemany(sql, params)

    @retry_sqlite_locks
    def execute_str(self, sql: str, parameters=None) -> sqlite3.Cursor:
        if parameters is None:
            return self.db.execute(sql)
        return self.db.execute(sql, parameters)

    def list_tables(self, pattern: str = "") -> list[str]:
        """List all table names, optionally filtered by a SQL LIKE pattern."""
        sqlite_master = sqlalchemy.table(
            "sqlite_master",
            sqlalchemy.column("type"),
            sqlalchemy.column("name"),
        )
        query = sqlalchemy.select(sqlite_master.c.name).where(
            sqlite_master.c.type == "table"
        )
        if pattern:
            query = query.where(sqlite_master.c.name.like(pattern))
        result = self.execute(query)
        return [row[0] for row in result.fetchall()]

    def add_column(self, table_name: str, column: Column) -> None:
        """
        Add a column to an existing table.
        Uses SQLAlchemy's type compilation to ensure proper type conversion.
        """
        compiled_type = column.type.compile(dialect=self.dialect)

        parts = [column.name, str(compiled_type)]

        default_clause: str | None = None
        callable_default: bool = False
        if column.default is not None and hasattr(column.default, "arg"):
            default_val = column.default.arg
            if callable(default_val):
                default_clause = None
                callable_default = True
            elif isinstance(default_val, bool):
                default_clause = f"DEFAULT {int(default_val)}"
            elif isinstance(default_val, int | float):
                default_clause = f"DEFAULT {default_val}"
            elif isinstance(default_val, str):
                escaped = default_val.replace("'", "''")
                default_clause = f"DEFAULT '{escaped}'"
            else:
                raise RuntimeError(
                    f"unsupported default for {table_name}.{column.name}: "
                    f"{type(default_val).__name__}"
                )

        if not column.nullable and not callable_default:
            parts.append("NOT NULL")

        if default_clause is not None:
            parts.append(default_clause)

        column_def = " ".join(parts)
        alter_query = f"ALTER TABLE {table_name} ADD COLUMN {column_def}"

        try:
            self.execute_str(alter_query)
            logger.debug("Added column %s to table %s", column.name, table_name)
        except sqlite3.OperationalError as e:
            # Column likely already exists
            if "duplicate column name" not in str(e).lower():
                logger.debug(
                    "Could not add column %s to %s: %s", column.name, table_name, e
                )

    def insert_dataframe(self, table_name: str, df) -> int:
        # Dynamically calculates chunksize by dividing max variable limit in a
        # single SQL insert with number of columns in dataframe.
        # This way we avoid error: sqlite3.OperationalError: too many SQL variables,
        num_columns = df.shape[1]
        if num_columns == 0:
            num_columns = 1

        if self.max_variable_number < num_columns:
            raise RuntimeError(
                "Number of columns exceeds DB maximum variables when inserting data"
            )

        chunksize = self.max_variable_number // num_columns

        # pandas.io.sql.SQLiteTable._register_date_adapters() overwrites the
        # global sqlite3 datetime adapter with val.isoformat(" "), which keeps
        # timezone offsets and breaks comparisons against DataChain's naive UTC
        # strings. Restore sqlite3's adapter table after to_sql completes.
        with _SQLITE_ADAPTER_LOCK:
            prev_adapters = {
                k: sqlite3.adapters[k]
                for k in _PANDAS_SQLITE_ADAPTER_KEYS
                if k in sqlite3.adapters
            }
            try:
                return df.to_sql(
                    table_name,
                    self.db,
                    if_exists="append",
                    index=False,
                    method="multi",
                    chunksize=chunksize,
                )
            finally:
                for k in _PANDAS_SQLITE_ADAPTER_KEYS:
                    if k in prev_adapters:
                        sqlite3.adapters[k] = prev_adapters[k]
                    else:
                        sqlite3.adapters.pop(k, None)

    def cursor(self, factory=None):
        if factory is None:
            return self.db.cursor()
        return self.db.cursor(factory)

    def close(self) -> None:
        if self.is_closed:
            return
        self.db.close()
        self.is_closed = True

    @contextmanager
    def transaction(self):
        # IMMEDIATE waits for the write lock here: a read lock taken first
        # cannot be upgraded once another connection has written.
        if self.db.in_transaction:
            raise sqlite3.OperationalError(
                "cannot start a transaction within a transaction"
            )
        with self.db as db:
            self.execute_str("BEGIN IMMEDIATE")
            yield db

    def has_table(self, name: str) -> bool:
        """Whether table `name` exists, from sqlite_master: the inspector the
        parent uses misses a table created in a pending transaction."""
        sql = "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = :name"
        return self.execute(text(sql).bindparams(name=name)).fetchone() is not None

    @property
    def table_names(self) -> list[str]:
        query = "SELECT name FROM sqlite_master WHERE type='table';"
        return [r[0] for r in self.execute_str(query).fetchall()]

    def create_table(
        self,
        table: "Table",
        if_not_exists: bool = True,
        *,
        kind: str | None = None,
    ) -> None:
        """
        Create table. Does nothing if table already exists when if_not_exists=True.
        """
        self.execute(CreateTable(table, if_not_exists=if_not_exists))
        if kind == "udf":
            for index in table.indexes:
                self.execute(CreateIndex(index, if_not_exists=if_not_exists))

    def drop_table(self, table: "Table", if_exists: bool = False) -> None:
        self.execute(DropTable(table, if_exists=if_exists))
        # Remove the table from metadata to avoid stale references
        if table.name in self.metadata.tables:
            self.metadata.remove(table)

    def rename_table(self, old_name: str, new_name: str):
        from datachain.error import TableRenameError

        comp_old_name = quote_schema(old_name)
        comp_new_name = quote_schema(new_name)
        try:
            self.execute_str(f"ALTER TABLE {comp_old_name} RENAME TO {comp_new_name}")
        except Exception as e:
            raise TableRenameError(
                f"Failed to rename table from '{old_name}' to '{new_name}': {e}"
            ) from e
        # Remove old table from metadata to avoid stale references
        if old_name in self.metadata.tables:
            self.metadata.remove(self.metadata.tables[old_name])


class SQLiteMetastore(AbstractDBMetastore):
    """
    SQLite Metastore uses SQLite3 for storing indexed data locally.
    This is currently used for the local cli.
    """

    META_TABLE = "meta"
    allows_local_storage: bool = True

    db: SQLiteDatabaseEngine

    def __init__(
        self,
        db: SQLiteDatabaseEngine | None = None,
        db_file: str | None = None,
        in_memory: bool = False,
        *,
        _initialize: bool = True,
    ):
        self.schema: DefaultSchema = DefaultSchema()

        # needed for dropping tables in correct order for tests because of
        # foreign keys
        self.default_table_names: list[str] = []

        db_file = get_db_file_in_memory(db_file, in_memory)

        self.db = db or SQLiteDatabaseEngine.from_db_file(db_file)

        if not _initialize:
            self.default_table_names = [table.name for table in self._metastore_tables]
            return

        with self._init_guard():
            self._init_meta_table()
            self._init_meta_schema_value()
            self._check_schema_version()
            self._init_tables()
            self._init_namespaces_projects()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Close connection upon exit from context manager."""
        self.close()

    def clone(self, use_new_connection: bool = False) -> "SQLiteMetastore":
        # This database was initialized by the original; a new connection does
        # not need to rerun migrations, backfills, and namespace creation.
        return SQLiteMetastore(db=self.db.clone(), _initialize=False)

    def clone_params(self) -> tuple[Callable[..., Any], list[Any], dict[str, Any]]:
        """
        Returns the class, args, and kwargs needed to instantiate a cloned copy of this
        SQLiteDataStorage implementation, for use in separate processes or machines.
        """
        return (
            SQLiteMetastore.init_after_clone,
            [],
            {
                "db_clone_params": self.db.clone_params(),
            },
        )

    @classmethod
    def serialize_callable_name(cls) -> str:
        return "sqlite.metastore.init_after_clone"

    @classmethod
    def init_after_clone(
        cls,
        *,
        db_clone_params: tuple[Callable, list, dict[str, Any]],
    ) -> "SQLiteMetastore":
        (db_class, db_args, db_kwargs) = db_clone_params
        return cls(db=db_class(*db_args, **db_kwargs))

    @cached_property
    def _meta(self) -> Table:
        return Table(self.META_TABLE, self.db.metadata, *self._meta_columns())

    def _meta_select(self, *columns) -> "Select":
        if not columns:
            return self._meta.select()
        return select(*columns)

    def _meta_insert(self) -> "Insert":
        return sqlite.insert(self._meta)

    def _init_meta_table(self) -> None:
        """Initializes meta table"""
        # NOTE! needs to be called before _init_tables()
        table_names = self.db.table_names
        if table_names and self.META_TABLE not in table_names:
            # this will happen on first run
            raise OutdatedDatabaseSchemaError(OUTDATED_SCHEMA_ERROR_MESSAGE)

        self.db.create_table(self._meta, if_not_exists=True)
        self.default_table_names.append(self._meta.name)

    def _init_meta_schema_value(self) -> None:
        """Inserts current schema version value if not present in meta table yet"""
        stmt = (
            self._meta_insert()
            .values(id=1, schema_version=SCHEMA_VERSION)
            .on_conflict_do_nothing(index_elements=["id"])
        )
        self.db.execute(stmt)

    @property
    def _metastore_tables(self) -> list[Table]:
        """List of all metastore tables that require initialization and migration."""
        return [
            self._namespaces,
            self._projects,
            self._datasets,
            self._datasets_versions,
            self._datasets_dependencies,
            self._jobs,
            self._checkpoints,
            self._checkpoint_events,
            self._dataset_version_jobs,
        ]

    def _init_tables(self) -> None:
        """Initialize tables with automatic schema migration."""
        for table in self._metastore_tables:
            self.db.create_table(table, if_not_exists=True)
            self.default_table_names.append(table.name)

        # Auto-migrate: add missing columns based on schema definitions
        for table in self._metastore_tables:
            self._migrate_table_schema(table)

        self._backfill_dataset_uuids()

    def _backfill_dataset_uuids(self) -> None:
        d = self._datasets
        duplicate_uuids = (
            select(d.c.uuid)
            .group_by(d.c.uuid)
            .having(func.count() > 1)
            .scalar_subquery()
        )
        bad_rows_query = select(d.c.id).where(
            d.c.uuid.is_(None) | (d.c.uuid == "") | d.c.uuid.in_(duplicate_uuids)
        )
        for (dataset_id,) in self.db.execute(bad_rows_query).fetchall():
            self.db.execute(
                update(d).where(d.c.id == dataset_id).values(uuid=str(uuid4()))
            )

    def _migrate_table_schema(self, table: Table) -> None:
        """
        Automatically add missing columns to match the SQLAlchemy schema definition.
        This enables lazy schema evolution without manual migrations.
        """
        # Get actual columns in database
        columns_query = f"PRAGMA table_info({table.name})"
        existing_columns = self.db.execute_str(columns_query).fetchall()
        existing_column_names = {col[1] for col in existing_columns}

        # Get expected columns from SQLAlchemy Table definition and add missing ones
        for column in table.columns:
            if column.name not in existing_column_names:
                self.db.add_column(table.name, column)

        self._create_table_indexes(table)

    def _create_table_indexes(self, table: Table) -> None:
        """Create all indexes for a table, skipping if they fail."""
        for index in table.indexes:
            try:
                self.db.execute(CreateIndex(index, if_not_exists=True))
            except (sqlite3.OperationalError, sqlalchemy.exc.OperationalError) as e:
                logger.debug("Could not create index %s: %s", index.name, e)

    def _init_namespaces_projects(self) -> None:
        """
        Creates local namespace and local project connected to it.
        In local environment user cannot explicitly create other namespaces and
        projects and all datasets user creates will be stored in those.
        When pulling dataset from Studio, then other namespaces and projects will
        be created implicitly though, to keep the same fully qualified name with
        Studio dataset.
        """
        system_namespace = self.create_namespace(
            Namespace.system(), "System namespace", validate=False
        )
        self.create_project(
            system_namespace.name, Project.listing(), "Listing project", validate=False
        )

    def _check_schema_version(self) -> None:
        """
        Checks if current DB schema is up to date with latest DB model and schema
        version. If not, OutdatedDatabaseSchemaError is raised.
        """
        schema_version = next(self.db.execute(self._meta_select()))[1]
        if schema_version < SCHEMA_VERSION:
            raise OutdatedDatabaseSchemaError(OUTDATED_SCHEMA_ERROR_MESSAGE)

    @classmethod
    def _meta_columns(cls) -> list["SchemaItem"]:
        return [
            Column("id", Integer, primary_key=True),
            Column("schema_version", Integer, default=SCHEMA_VERSION),
        ]

    @classmethod
    def _datasets_columns(cls) -> list["SchemaItem"]:
        """Datasets table columns."""
        return [*super()._datasets_columns(), UniqueConstraint("project_id", "name")]

    @classmethod
    def _namespaces_columns(cls) -> list["SchemaItem"]:
        """Datasets table columns."""
        return [*super()._namespaces_columns(), UniqueConstraint("name")]

    def _namespaces_insert(self) -> "Insert":
        return sqlite.insert(self._namespaces)

    def _projects_insert(self) -> "Insert":
        return sqlite.insert(self._projects)

    def _datasets_insert(self) -> "Insert":
        return sqlite.insert(self._datasets)

    def _datasets_versions_insert(self) -> "Insert":
        return sqlite.insert(self._datasets_versions)

    def _datasets_dependencies_insert(self) -> "Insert":
        return sqlite.insert(self._datasets_dependencies)

    def _dataset_dependencies_select_columns(self) -> list["SchemaItem"]:
        return [
            self._namespaces.c.name,
            self._projects.c.name,
            self._datasets_dependencies.c.id,
            self._datasets_dependencies.c.dataset_id,
            self._datasets_dependencies.c.dataset_version_id,
            self._datasets.c.name,
            self._datasets_versions.c.version,
            self._datasets_versions.c.created_at,
            self._datasets_versions.c.status,
        ]

    def _dataset_dependency_nodes_select_columns(
        self,
        namespaces_subquery: "Subquery",
        dependency_tree_cte: "CTE",
        datasets_subquery: "Subquery",
    ) -> list["ColumnElement"]:
        return [
            namespaces_subquery.c.name,
            self._projects.c.name,
            dependency_tree_cte.c.id,
            dependency_tree_cte.c.dataset_id,
            dependency_tree_cte.c.dataset_version_id,
            datasets_subquery.c.name,
            self._datasets_versions.c.version,
            self._datasets_versions.c.created_at,
            dependency_tree_cte.c.source_dataset_id,
            dependency_tree_cte.c.source_dataset_version_id,
            dependency_tree_cte.c.depth,
            self._datasets_versions.c.status,
        ]

    def _jobs_insert(self) -> "Insert":
        return sqlite.insert(self._jobs)

    def _checkpoints_insert(self) -> "Insert":
        return sqlite.insert(self._checkpoints)

    def _checkpoint_events_insert(self) -> "Insert":
        return sqlite.insert(self._checkpoint_events)

    def _dataset_version_jobs_insert(self) -> "Insert":
        return sqlite.insert(self._dataset_version_jobs)

    @property
    def default_namespace_name(self):
        return Namespace.default()

    @property
    def default_project_name(self):
        return Project.default()


def decode_sqlite_datetime(value: Any) -> Any:
    value = decode_datetime(value)
    return None if value is None else _normalize_datetime_for_read(value)


def _decode_nullable_float(value: Any) -> Any:
    # sqlite3 binds a floating-point NaN as SQL NULL.
    return (
        None if isinstance(value, float) and math.isnan(value) else decode_float(value)
    )


def _decode_array(item: Callable[[Any], Any], value: Any) -> Any:
    return item(json.loads(value) if isinstance(value, str) else value)


def decode_sqlite(sql_type: Any) -> Callable[[Any], Any] | None:
    """How SQLite reads `sql_type`: datetimes as UTC, arrays from JSON text."""
    if isinstance(sql_type, DateTime):
        return decode_sqlite_datetime
    decode = base_decode(sql_type, decode_sqlite)
    if isinstance(sql_type, Array):
        assert decode is not None  # base_decode always reads an array
        return partial(_decode_array, decode)
    return decode


_MIN_DATETIME_US = -62_135_596_800_000_000  # 0001-01-01 00:00:00
_MAX_DATETIME_US = 253_402_300_799_999_999  # 9999-12-31 23:59:59.999999


def _encode_datetime_column(column: Any) -> Any:
    """An Arrow timestamp column as the text `adapt_datetime` stores; None for
    any other column."""
    import pyarrow as pa
    import pyarrow.compute as pc

    if pa.types.is_null(column.type):
        return column.cast(pa.string())
    if not pa.types.is_timestamp(column.type):
        return None
    # Arrow holds aware timestamps as UTC instants: without the timezone they give
    # the naive UTC text adapt_datetime stores.
    usts = column.cast(pa.timestamp("us"))
    i64 = usts.view("int64")
    bounds = pc.min_max(i64).as_py()
    if (bounds["min"] is not None and bounds["min"] < _MIN_DATETIME_US) or (
        bounds["max"] is not None and bounds["max"] > _MAX_DATETIME_US
    ):
        if not column.type.tz:
            return None
        i64 = pc.max_element_wise(
            pc.min_element_wise(i64, _MAX_DATETIME_US, skip_nulls=False),
            _MIN_DATETIME_US,
            skip_nulls=False,
        )
        usts = i64.view(pa.timestamp("us"))
    text = usts.cast(pa.string())
    return pc.replace_substring_regex(text, pattern=r"\.000000$", replacement="")


def _encode_scalar_column(python_type: type, column: Any) -> Any:
    """Only accept Arrow types whose Python values this scalar codec accepts."""
    import pyarrow as pa

    target = {str: pa.string(), bytes: pa.binary(), float: pa.float64()}.get(
        python_type, pa.int64()
    )
    return cast_arrow_column(python_type, target, column)


class SQLiteWarehouse(AbstractWarehouse):
    """
    SQLite Warehouse uses SQLite3 for storing indexed data locally.
    This is currently used for the local cli.
    """

    FULL_JOIN_VERSION = 1  # keeps duplicate rows

    db: SQLiteDatabaseEngine

    def __init__(
        self,
        db: SQLiteDatabaseEngine | None = None,
        db_file: str | None = None,
        in_memory: bool = False,
    ):
        self.schema: DefaultSchema = DefaultSchema()
        super().__init__()

        db_file = get_db_file_in_memory(db_file, in_memory)

        self.db = db or SQLiteDatabaseEngine.from_db_file(db_file)

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Close connection upon exit from context manager."""
        self.close()

    def clone(self, use_new_connection: bool = False) -> "SQLiteWarehouse":
        return SQLiteWarehouse(db=self.db.clone())

    def clone_params(self) -> tuple[Callable[..., Any], list[Any], dict[str, Any]]:
        """
        Returns the class, args, and kwargs needed to instantiate a cloned copy of this
        SQLiteDataStorage implementation, for use in separate processes or machines.
        """
        return (
            SQLiteWarehouse.init_after_clone,
            [],
            {"db_clone_params": self.db.clone_params()},
        )

    @classmethod
    def serialize_callable_name(cls) -> str:
        return "sqlite.warehouse.init_after_clone"

    @classmethod
    def init_after_clone(
        cls,
        *,
        db_clone_params: tuple[Callable, list, dict[str, Any]],
    ) -> "SQLiteWarehouse":
        (db_class, db_args, db_kwargs) = db_clone_params
        return cls(db=db_class(*db_args, **db_kwargs))

    def create_dataset_rows_table(
        self,
        name: str,
        columns: Sequence["sqlalchemy.Column"] = (),
        if_not_exists: bool = True,
    ) -> Table:
        # Return existing table if it exists (and caller allows it)
        if if_not_exists and self.db.has_table(name):
            return self.db.get_table(name)

        table = self.schema.dataset_row_cls.new_table(
            name,
            columns=columns,
            metadata=self.db.metadata,
        )
        self.db.create_table(table, if_not_exists=if_not_exists)
        return table

    def get_dataset_sources(
        self, dataset: DatasetRecord, version: str
    ) -> list[StorageURI]:
        dr = self.dataset_rows(dataset, version)
        query = dr.select(dr.c("source", column="file")).distinct()
        return [StorageURI(row[0]) for row in self.db.execute(query)]

    @staticmethod
    def _find_int64_overflow(
        columns: Sequence[str], rows: Sequence[tuple]
    ) -> tuple[str, int] | None:
        min_i64, max_i64 = -(1 << 63), (1 << 63) - 1
        for row in rows:
            for col, val in zip(columns, row, strict=False):
                if isinstance(val, int) and (val < min_i64 or val > max_i64):
                    return col, val
        return None

    def insert_block(
        self,
        table: Table,
        columns: Sequence[str],
        rows: Sequence[tuple],
        parts: Table | None = None,
        ledger: Sequence[tuple] = (),
    ) -> None:
        quote = self.db.dialect.identifier_preparer.quote
        with self.db.transaction():
            if rows:  # an empty block is a ledger-only flush
                try:
                    self.db.executemany(_insert_sql(quote, table.name, columns), rows)
                except OverflowError as err:
                    if (offender := self._find_int64_overflow(columns, rows)) is not (
                        None
                    ):
                        col, val = offender
                        raise OverflowError(
                            f"Column {col!r} value {val} exceeds SQLite "
                            "signed 64-bit integer range [-2^63, 2^63 - 1]"
                        ) from err
                    raise
            if ledger:
                assert parts is not None
                sql = _insert_sql(quote, parts.name, LEDGER_COLUMNS)
                self.db.executemany(sql, ledger)

    def claim_writer_no(self, parts: Table) -> int:
        # one transaction: SQLite's write lock makes the read of max() atomic
        q = quote(parts.name)
        sql = (
            f"INSERT INTO {q} (part_key, writer_no, lo, hi) "  # noqa: S608
            f"SELECT NULL, w, (w << {ID_BITS}) + 1, w << {ID_BITS} FROM "
            f"(SELECT coalesce(max(writer_no), -1) + 1 AS w FROM {q})"
        )
        with self.db.transaction() as db:
            self.db.execute_str(sql)
            (writer_no,) = db.execute(
                f"SELECT max(writer_no) FROM {q}"  # noqa: S608
            ).fetchone()
        return writer_no

    def instr(self, source, target) -> "ColumnElement":
        return cast(func.instr(source, target), sqlalchemy.Boolean)

    def get_table(self, name: str) -> sqlalchemy.Table:
        return self.db.reflect_table(name)

    def type_codec(self, sql_type: Any) -> TypeCodec:
        """Datetimes are stored as UTC text, arrays as JSON text."""
        codec = value_codec(sql_type, self.column_default(sql_type), decode_sqlite)
        if isinstance(sql_type, DateTime):
            return codec._replace(
                kept=frozenset(),
                encode=partial(compose, adapt_datetime, codec.encode),
                encode_column=_encode_datetime_column,
            )
        if isinstance(sql_type, Array):
            return codec._replace(encode=partial(compose, adapt_array, codec.encode))
        if codec.kept and (kept := next(iter(codec.kept))) in (
            str,
            bytes,
            bool,
            int,
            float,
        ):
            return codec._replace(
                encode_column=partial(_encode_scalar_column, kept),
                decode=_decode_nullable_float
                if kept is float and sql_type.dc_nullable
                else codec.decode,
            )
        return codec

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
        raise NotImplementedError("Exporting dataset table not implemented for SQLite")

    def insert_into(
        self,
        table: Table,
        query: Select,
        progress_cb: Callable[[int], None] | None = None,
        preserve_sys_ids: bool = False,
    ) -> None:
        if not preserve_sys_ids:
            query = query.with_only_columns(
                *[c for c in query.selected_columns if c.name != "sys__id"]
            )
        q = table.insert().from_select(list(query.selected_columns), query)
        self.db.execute(q)
        if progress_cb:
            progress_cb(self.db.execute_str("SELECT changes()").fetchone()[0])

    def join(
        self,
        left: "_FromClauseArgument",
        right: "_FromClauseArgument",
        onclause: "_OnClauseArgument",
        inner: bool = True,
        full: bool = False,
        columns=None,
    ) -> "Select":
        """
        Join two tables together.
        """
        joined = sqlalchemy.join(left, right, onclause, isouter=full or not inner)
        left_rows = sqlalchemy.select(*columns).select_from(joined)
        if not full:
            return left_rows

        # SQLite can build an automatic lookup index for each LEFT JOIN.
        marker = unique_name("__dc_present", {c.name.lower() for c in joined.left.c})
        on_ids = {id(e) for e in iterate(joined.onclause)}
        keys = [c for c in joined.left.c if id(c) in on_ids]
        marked_left = (
            sqlalchemy.select(*keys, sqlalchemy.literal(1).label(marker))
            .select_from(joined.left)
            .subquery()
        )
        # Right-only rows match no left row, so other left columns are NULL.
        replacements = {
            c: marked_left.c[c.name]
            if id(c) in on_ids
            else sqlalchemy.type_coerce(sqlalchemy.null(), c.type)
            for c in joined.left.c
        }

        def rebind(expr):
            return replacement_traverse(expr, {}, replacements.get)

        right_only = (
            sqlalchemy.select(*(rebind(c) for c in columns))
            .select_from(
                sqlalchemy.join(
                    joined.right, marked_left, rebind(joined.onclause), isouter=True
                )
            )
            .where(marked_left.c[marker].is_(None))
        )
        rows = left_rows.union_all(right_only).cte()
        return sqlalchemy.select(*rows.c).select_from(rows)

    def _system_row_number_expr(self):
        return func.row_number().over()

    def _system_random_expr(self):
        return self._system_row_number_expr() * 1103515245 + 12345

    @staticmethod
    def _decode_json_array_elem(je: Any, spec_sql_type: Any) -> Any:
        is_json_text = sqlalchemy.and_(
            je.c.type == "text", func.json_valid(je.c.value) == 1
        )
        if isinstance(spec_sql_type, (Int, Float, Boolean, DateTime)):
            return sqlalchemy.case(
                (is_json_text, func.json_extract(je.c.value, "$")),
                else_=je.c.value,
            )
        if isinstance(spec_sql_type, String):
            inner_cases: list[tuple[Any, Any]] = [
                (
                    func.json_type(je.c.value) == "text",
                    func.json_extract(je.c.value, "$"),
                ),
            ]
            if getattr(spec_sql_type, "dc_nullable", False):
                inner_cases.append(
                    (func.json_type(je.c.value) == "null", sqlalchemy.null())
                )
            return sqlalchemy.case(
                (is_json_text, sqlalchemy.case(*inner_cases, else_=je.c.value)),
                else_=je.c.value,
            )
        if isinstance(spec_sql_type, (Array, JSON)):
            return sqlalchemy.case(
                (
                    sqlalchemy.and_(je.c.type == "text", je.c.value == "null"),
                    sqlalchemy.null(),
                ),
                else_=je.c.value,
            )
        return je.c.value

    def unnest_query(
        self,
        query: "Select",
        source_col: str,
        output_columns: Sequence[UnnestColumnSpec],
        *,
        drop_source: bool = True,
        index_col: tuple[str, Any] | None = None,
        keep_empty: bool = False,
    ) -> "Select":
        src = query.subquery()
        src_col = src.c[source_col]
        is_json_array_elem = isinstance(getattr(src_col.type, "item_type", None), JSON)
        je = (
            func.json_each(src_col)
            .table_valued("key", "value", "type")
            .alias("__dc_unnest")
        )
        joined = src.join(je, sqlalchemy.true(), isouter=keep_empty)

        drop_names = {c.name for c in output_columns}
        if drop_source:
            drop_names.add(source_col)
        if index_col is not None:
            drop_names.add(index_col[0])

        select_cols: list[Any] = [
            c
            for c in src.c
            if c.name not in drop_names and not c.name.startswith("sys__")
        ]

        for spec in output_columns:
            spec_sql_type = String() if spec.sql_type is str else spec.sql_type
            if isinstance(spec_sql_type, type):
                spec_sql_type = spec_sql_type()

            json_path = "$." + ".".join(spec.field_path) if spec.field_path else None
            if spec.type_tag is not None:
                check_expr = (
                    je.c.value
                    if json_path is None
                    else func.json_extract(je.c.value, json_path)
                )
                raw_expr: Any = sqlalchemy.case(
                    (check_expr.is_not(None), sqlalchemy.literal(spec.type_tag)),
                    else_=sqlalchemy.null(),
                )
            elif json_path is not None:
                raw_expr = func.json_extract(je.c.value, json_path)
            elif is_json_array_elem:
                raw_expr = self._decode_json_array_elem(je, spec_sql_type)
            else:
                raw_expr = je.c.value

            # Normalize JSON ISO-8601 datetime strings (e.g. "...T...Z" or "+02:00")
            # to SQLite's native storage format ("YYYY-MM-DD HH:MM:SS[.ffffff]")
            # so SQL comparisons, ORDER BY, and group_runs() match native columns.
            if spec.type_tag is None:
                if isinstance(spec_sql_type, DateTime):
                    raw_expr = func.dt_cast(raw_expr)
                elif isinstance(spec_sql_type, Binary):
                    # json_extract returns UTF-8 TEXT for Pydantic-dumped bytes;
                    # cast to LargeBinary (SQLite BLOB) so SQL ops match native columns.
                    raw_expr = sqlalchemy.cast(raw_expr, sqlalchemy.LargeBinary)

            select_cols.append(
                sqlalchemy.type_coerce(raw_expr, spec_sql_type).label(spec.name)
            )

        if index_col is not None:
            idx_name, idx_sql_type = index_col
            select_cols.append(
                sqlalchemy.type_coerce(je.c.key, idx_sql_type).label(idx_name)
            )

        inner = sqlalchemy.select(*select_cols).select_from(joined).subquery()
        return sqlalchemy.select(*inner.c).select_from(inner)

    def create_pre_udf_table(self, query: "Select", name: str) -> "Table":
        """
        Create a temporary table from a query for use in a UDF.
        Populates the table from the query, using a staging pattern for atomicity.

        This ensures that if the process crashes during population, the next run
        won't find a partially-populated table and incorrectly reuse it.
        """
        columns = [sqlalchemy.Column(c.name, c.type) for c in query.selected_columns]

        with tqdm(desc="Preparing", unit=" rows", leave=False) as pbar:
            return self.create_table_from_query(
                name,
                query,
                create_fn=lambda n: self.create_udf_table(columns, name=n),
                progress_cb=pbar.update,
            )

    def reclaim_space(self) -> None:
        if self.db.is_closed or self.db.db_file == ":memory:":
            return
        conn = self.db.db
        if conn.in_transaction:
            return  # executescript() would commit it
        try:
            if conn.execute("PRAGMA auto_vacuum").fetchone()[0] != 2:
                return
            free = conn.execute("PRAGMA freelist_count").fetchone()[0]
            deadline = monotonic() + RECLAIM_BUDGET_SEC
            # One write transaction per batch lets other writers in between.
            for _ in range(0, free, RECLAIM_BATCH_PAGES):
                # execute() frees only one page per call on Python 3.11
                conn.executescript(f"PRAGMA incremental_vacuum({RECLAIM_BATCH_PAGES})")
                if monotonic() >= deadline:
                    break  # later writes reuse the remaining free pages
        except sqlite3.OperationalError as e:
            logger.debug("Skipping space reclaim: %s", e)
