import logging
import os
import sqlite3
import sys
import threading
from collections.abc import Callable
from contextlib import contextmanager
from datetime import datetime
from functools import cached_property, wraps
from time import sleep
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

from datachain import json
from datachain.data_storage import AbstractDBMetastore
from datachain.data_storage.codec import normalize_utc_datetime
from datachain.data_storage.db_engine import DatabaseEngine
from datachain.data_storage.schema import DefaultSchema
from datachain.error import (
    DataChainError,
    OutdatedDatabaseSchemaError,
    TableMissingError,
)
from datachain.namespace import Namespace
from datachain.project import Project
from datachain.utils import DataChainDir, get_all_subclasses

if TYPE_CHECKING:
    from sqlalchemy import CTE, Subquery
    from sqlalchemy.dialects.sqlite import Insert
    from sqlalchemy.engine.base import Engine
    from sqlalchemy.schema import SchemaItem
    from sqlalchemy.sql.elements import ClauseElement, ColumnElement
    from sqlalchemy.sql.selectable import Select


logger = logging.getLogger("datachain")

sqlite_dialect = sqlite.dialect(paramstyle="named")
quote_schema = sqlite_dialect.identifier_preparer.quote_schema
quote = sqlite_dialect.identifier_preparer.quote

RETRY_START_SEC = 0.01
RETRY_MAX_TIMES = 10
RETRY_FACTOR = 2

DETECT_TYPES = sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES

# NOTE! This should be manually increased when we change our DB schema in codebase
SCHEMA_VERSION = 1

OUTDATED_SCHEMA_ERROR_MESSAGE = (
    "You have an old version of the database schema. Please refer to the documentation"
    " for more information."
)


def adapt_datetime(val: datetime) -> str:
    return normalize_utc_datetime(val).replace(tzinfo=None).isoformat(" ")


def convert_datetime(val: bytes) -> datetime:
    return normalize_utc_datetime(datetime.fromisoformat(val.decode()))


def _adapt_json(val: Any) -> str:
    return json.dumps(val, ensure_ascii=False, serialize_numpy=True)


def _adapt_np_generic(val: Any) -> Any:
    return val.tolist()


_NUMPY_ADAPTERS_LOCK = threading.Lock()
_NUMPY_ADAPTERS_REGISTERED = False


def _register_numpy_adapters() -> None:
    global _NUMPY_ADAPTERS_REGISTERED  # noqa: PLW0603
    if (np := sys.modules.get("numpy")) is None:
        return
    with _NUMPY_ADAPTERS_LOCK:
        if _NUMPY_ADAPTERS_REGISTERED:
            return
        if not (hasattr(np, "ndarray") and hasattr(np, "generic")):
            return
        sqlite3.register_adapter(np.ndarray, _adapt_json)
        for sub in set(get_all_subclasses(np.generic)):
            sqlite3.register_adapter(sub, _adapt_np_generic)
        _NUMPY_ADAPTERS_REGISTERED = True


def _setup_sqlite() -> None:
    if sqlite3.sqlite_version_info < (3, 31, 1):
        logger.warning(
            "Possible sqlite incompatibility. The earliest tested version of "
            "sqlite is 3.31.1 but you have %s",
            sqlite3.sqlite_version,
        )

    sqlite3.enable_callback_tracebacks(True)
    sqlite3.register_adapter(datetime, adapt_datetime)
    sqlite3.register_converter("datetime", convert_datetime)
    sqlite3.register_adapter(list, _adapt_json)
    sqlite3.register_adapter(dict, _adapt_json)
    sqlite3.register_converter("ARRAY", json.loads)
    _register_numpy_adapters()


_setup_sqlite()


def _get_in_memory_uri():
    return "file::memory:?cache=shared"


def get_retry_sleep_sec(retry_count: int) -> float:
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
        *,
        read_only: bool = False,
        _in_memory_uri: str | None = None,
    ):
        self.engine = engine
        self.metadata = metadata
        self.db = db
        self.db_file = db_file
        self.is_closed = False
        self._read_only = read_only
        self._in_memory_uri = _in_memory_uri

    @classmethod
    def from_db_file(
        cls,
        db_file: str | None = None,
        *,
        read_only: bool = False,
        _in_memory_uri: str | None = None,
    ) -> "SQLiteDatabaseEngine":
        return cls(
            *cls._connect(
                db_file=db_file,
                read_only=read_only,
                _in_memory_uri=_in_memory_uri,
            ),
            read_only=read_only,
            _in_memory_uri=_in_memory_uri,
        )

    @staticmethod
    def _connect(
        db_file: str | None = None,
        *,
        read_only: bool = False,
        _in_memory_uri: str | None = None,
    ) -> tuple["Engine", "MetaData", sqlite3.Connection, str]:
        try:
            if db_file == ":memory:":
                # Enable multithreaded usage of the same in-memory db
                db = sqlite3.connect(
                    _in_memory_uri or _get_in_memory_uri(),
                    uri=True,
                    detect_types=DETECT_TYPES,
                )
            else:
                db_file = db_file or DataChainDir.find().db
                db = sqlite3.connect(db_file, detect_types=DETECT_TYPES)
            engine = sqlalchemy.create_engine(
                "sqlite+pysqlite:///", creator=lambda: db, future=True
            )
            engine.connect().close()

            db.isolation_level = None  # Use autocommit mode
            db.execute("PRAGMA foreign_keys = ON")
            if read_only:
                db.execute("PRAGMA query_only = ON")
            else:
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

            if os.environ.get("DEBUG_SHOW_SQL_QUERIES"):
                db.set_trace_callback(lambda stmt: print(stmt, file=sys.stderr))

            return engine, MetaData(), db, db_file
        except RuntimeError:
            raise DataChainError("Can't connect to SQLite DB") from None

    def clone(self) -> "SQLiteDatabaseEngine":
        """Clones DatabaseEngine implementation."""
        return SQLiteDatabaseEngine.from_db_file(
            self.db_file,
            read_only=self._read_only,
            _in_memory_uri=self._in_memory_uri,
        )

    def clone_params(self) -> tuple[Callable[..., Any], list[Any], dict[str, Any]]:
        """
        Returns the function, args, and kwargs needed to instantiate a cloned copy
        of this DatabaseEngine implementation, for use in separate processes
        or machines.
        """
        kwargs: dict[str, Any] = {}
        if self._read_only:
            kwargs["read_only"] = True
        if self._in_memory_uri is not None:
            kwargs["_in_memory_uri"] = self._in_memory_uri
        return (
            SQLiteDatabaseEngine.from_db_file,
            [str(self.db_file)],
            kwargs,
        )

    @classmethod
    def serialize_callable_name(cls) -> str:
        return "sqlite.from_db_file"

    def _reconnect(self) -> None:
        if not self.is_closed:
            raise RuntimeError("Cannot reconnect on still-open DB!")
        engine, metadata, db, db_file = self._connect(
            db_file=self.db_file,
            read_only=self._read_only,
            _in_memory_uri=self._in_memory_uri,
        )
        self.engine = engine
        self.metadata = metadata
        self.db = db
        self.db_file = db_file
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
        if not _NUMPY_ADAPTERS_REGISTERED:
            _register_numpy_adapters()
        if self.is_closed:
            self._reconnect()
        return self.db.execute(*self.compile_to_args(query))

    @retry_sqlite_locks
    def executemany(self, sql: str, params) -> None:
        if not _NUMPY_ADAPTERS_REGISTERED:
            _register_numpy_adapters()
        self.db.executemany(sql, params)

    @retry_sqlite_locks
    def execute_str(self, sql: str, parameters=None) -> sqlite3.Cursor:
        if not _NUMPY_ADAPTERS_REGISTERED:
            _register_numpy_adapters()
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
            if "duplicate column name" not in str(e).lower():
                logger.debug(
                    "Could not add column %s to %s: %s", column.name, table_name, e
                )

    def insert_dataframe(self, table_name: str, df) -> int:
        raise NotImplementedError("SQLiteDatabaseEngine is metastore-only")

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
        columns_query = f"PRAGMA table_info({table.name})"
        existing_columns = self.db.execute_str(columns_query).fetchall()
        existing_column_names = {col[1] for col in existing_columns}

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
