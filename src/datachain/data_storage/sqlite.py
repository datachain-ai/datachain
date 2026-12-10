import itertools
import logging
import os
import re
import sqlite3
import string
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from decimal import Decimal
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
from sqlalchemy.sql import func, operators
from sqlalchemy.sql.elements import (
    BinaryExpression,
    BooleanClauseList,
    Cast,
    CollationClause,
    ColumnClause,
    ColumnElement,
    Label,
    TextClause,
    TypeCoerce,
)
from sqlalchemy.sql.expression import cast
from sqlalchemy.sql.functions import FunctionElement
from sqlalchemy.sql.selectable import (
    Join,
    ScalarSelect,
    Select,
    SelectBase,
    TableClause,
)
from sqlalchemy.sql.sqltypes import TupleType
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
    value_codec,
)
from datachain.data_storage.db_engine import DatabaseEngine
from datachain.data_storage.schema import DefaultSchema
from datachain.data_storage.writer import ID_BITS, LEDGER_COLUMNS
from datachain.dataset import DatasetRecord, StorageURI
from datachain.error import (
    DataChainError,
    OutdatedDatabaseSchemaError,
    TableMissingError,
)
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
from datachain.sql.types import Array, DateTime
from datachain.utils import DataChainDir

if TYPE_CHECKING:
    from sqlalchemy import CTE, Subquery
    from sqlalchemy.dialects.sqlite import Insert
    from sqlalchemy.engine.base import Engine
    from sqlalchemy.schema import SchemaItem
    from sqlalchemy.sql._typing import _FromClauseArgument, _OnClauseArgument
    from sqlalchemy.sql.elements import ClauseElement
    from sqlalchemy.sql.selectable import FromClause
    from sqlalchemy.types import TypeEngine


logger = logging.getLogger("datachain")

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


def _replace(element, replacements):
    return replacement_traverse(element, {}, lambda e, **_kwargs: replacements.get(e))


_EQUALITY = (operators.eq, operators.is_not_distinct_from)


def _is_computed(expression: "ColumnElement") -> bool:
    return any(not isinstance(p, (ColumnClause, Label)) for p in expression.proxy_set)


# Above this many ON terms, the added index terms could exceed SQLite's
# expression depth limit (1000).
_MAX_JOIN_TERMS = 200


def _is_opaque(element: object) -> bool:
    # Nested SELECTs, raw SQL and unbound names resolve against the original FROM.
    return isinstance(element, (SelectBase, ScalarSelect, TextClause)) or (
        isinstance(element, ColumnClause)
        and (element.table is None or element.is_literal)
    )


def _tables(expression: "ClauseElement") -> set["FromClause"]:
    return {
        c.table
        for c in iterate(expression)
        if isinstance(c, ColumnClause) and c.table is not None
    }


# Quoted names, string literals and comments, then the COLLATE keyword.
_DDL_COLLATE = re.compile(
    r"""'[^']*'|"[^"]*"|`[^`]*`|\[[^\]]*\]|--[^\n]*|/\*.*?\*/|\b(COLLATE)\b""",
    re.IGNORECASE | re.DOTALL,
)


def _declares_collation(ddl: str | None) -> bool:
    return any(match.group(1) for match in _DDL_COLLATE.finditer(ddl or ""))


_ASCII_LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)


def _ascii_lower(name: str) -> str:
    return name.translate(_ASCII_LOWER)


def _collation_free(db: "SQLiteDatabaseEngine", onclause: "ClauseElement") -> bool:
    # Reflection loses a column's collation, so check the stored DDL too.
    names: set[str] = set()
    seen: set[int] = set()
    pending: list = list(iterate(onclause))
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, CollationClause) or (
            isinstance(node, (ColumnClause, Label, BinaryExpression, Cast))
            and getattr(node.type.dialect_impl(db.dialect), "collation", None)
        ):
            return False
        # Labels expose their bound expression as a child. Their proxies can be stale.
        if not isinstance(node, ColumnClause):
            continue
        if isinstance(node.table, TableClause):
            if node.table.schema:
                return False
            names.add(_ascii_lower(node.table.name))
        for proxy in node.proxy_set:
            pending.extend(iterate(proxy))
    if not names:
        return True
    placeholders = ", ".join("?" * len(names))
    rows = db.execute_str(
        f"SELECT name, type, sql FROM ("  # noqa: S608
        f" SELECT name, type, sql FROM sqlite_master UNION ALL"
        f" SELECT name, type, sql FROM sqlite_temp_master"
        f") WHERE type IN ('table', 'view') AND lower(name) IN ({placeholders})",
        list(names),
    ).fetchall()
    # Views can inherit collations, and unresolved names can refer to attached DBs.
    return names == {_ascii_lower(name) for name, _, _ in rows} and all(
        kind == "table" and not _declares_collation(sql) for _, kind, sql in rows
    )


def _scalar_keys(
    db: "SQLiteDatabaseEngine", side: "FromClause", keys: "Sequence[ColumnElement]"
) -> bool:
    # SQLite rejects aggregate and window functions in WHERE, as it does in ON.
    query = (
        select(sqlalchemy.literal(1))
        .select_from(side)
        .where(*(key.is_(None) for key in keys))
    )
    sql, *params = db.compile_to_args(query)
    try:
        db.execute_str(f"EXPLAIN {sql}", *params).close()
    except sqlite3.Error:
        return False
    return True


def _has_affinity(expression: "ColumnElement") -> bool:
    return all(isinstance(p, (ColumnClause, Label, Cast)) for p in expression.proxy_set)


def _python_types(expression: "ColumnElement") -> set[type]:
    # Compound select columns proxy every arm, and each arm keeps its own affinity.
    types = set()
    for proxy in expression.proxy_set:
        try:
            types.add(proxy.type.python_type)
        except NotImplementedError:
            pass
    return types


def _key_affinity(key: "ColumnElement", other: "ColumnElement") -> "TypeEngine | None":
    if not _has_affinity(other):
        return None
    other_types = _python_types(other)
    if other_types and other_types <= {int, float, bool, Decimal}:
        return sqlalchemy.Numeric()
    if (
        other_types == {str}
        and _python_types(key) == {str}
        and not any(isinstance(proxy, TypeCoerce) for proxy in key.proxy_set)
    ):
        return sqlalchemy.String()
    return None


def _numeric_affinity(value: "ColumnElement") -> "ColumnElement":
    # Unlike CAST, NUMERIC affinity keeps non-numeric text as it is.
    number = cast(value, sqlalchemy.Numeric())
    return sqlalchemy.case((number == value, number), else_=value)


def _affinity_cast(value: "ColumnElement", affinity: "TypeEngine") -> "ColumnElement":
    if isinstance(affinity, sqlalchemy.Numeric):
        return _numeric_affinity(value)
    return cast(value, affinity)


def _probe_side(
    side: "FromClause",
    side_keys: dict["ColumnElement", list[tuple[BinaryExpression, "ColumnElement"]]],
    needed: set[ColumnClause],
    next_name: Callable[[], str],
) -> tuple[
    "FromClause",
    dict["ClauseElement", "ClauseElement"],
    dict["ClauseElement", "ClauseElement"],
    list["ColumnElement"],
]:
    selected = [column for column in side.c if column in needed]
    raw_columns: list[ColumnElement] = list(selected)
    raw_keys: list[tuple[ColumnElement, int]] = []
    cast_specs: list = []

    # Columns are addressed by position: a column's key may differ from its name.
    for key, pairs in side_keys.items():
        if isinstance(key, ColumnClause):
            position = next(i for i, column in enumerate(selected) if column is key)
        else:
            position = len(raw_columns)
            raw_columns.append(key.label(next_name()))
            raw_keys.append((key, position))
        for term, other in pairs:
            affinity = _key_affinity(key, other)
            if affinity is not None:
                cast_specs.append((position, term, key, other, affinity))

    query = select(*raw_columns).offset(0)
    if cast_specs:
        raw = list(query.subquery().c)
        query = select(
            *raw,
            *(
                _affinity_cast(raw[position], affinity).label(next_name())
                for position, _, _, _, affinity in cast_specs
            ),
        ).offset(0)
    values = query.cte()
    columns = list(values.c)

    replacements: dict[ClauseElement, ClauseElement] = dict(
        zip(selected, columns, strict=False)
    )
    key_replacements: dict[ClauseElement, ClauseElement] = {
        key: columns[position] for key, position in raw_keys
    }
    index_terms: list[ColumnElement] = []
    for i, (_, term, key, other, affinity) in enumerate(cast_specs):
        column = columns[len(raw_columns) + i]
        cast_other = (
            other
            if isinstance(other, Cast) and isinstance(affinity, sqlalchemy.String)
            else _affinity_cast(other, affinity)
        )
        operands = (column, cast_other) if key is term.left else (cast_other, column)
        index_terms.append(term.operator(*operands))
    return values, replacements, key_replacements, index_terms


# SQLite's built-in functions whose value may change from one call to the next
_VOLATILE = {
    "rand",  # DataChain's, compiled to random()
    "random",
    "randomblob",
    "changes",
    "total_changes",
    "last_insert_rowid",
}
_SQLITE_DETERMINISTIC = 0x800


def _volatile_functions(db: "SQLiteDatabaseEngine") -> set[str]:
    """Names of functions that may return another value on each call."""
    try:
        rows = db.execute_str(
            "SELECT name FROM pragma_function_list WHERE type = 's' AND flags & ? = 0",
            [_SQLITE_DETERMINISTIC],
        ).fetchall()
    except sqlite3.Error:  # SQLite without the flags column
        return _VOLATILE
    return _VOLATILE | {name.lower() for (name,) in rows}


def _calls(expression: "ClauseElement", functions: set[str]) -> bool:
    """Whether the expression, or a subquery column it reads, calls one of them."""
    seen: set[int] = set()
    pending: list = list(iterate(expression))
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if (
            isinstance(node, FunctionElement)
            and getattr(node, "name", "").lower() in functions
        ):
            return True
        for proxy in getattr(node, "proxy_set", ()):
            pending.extend(iterate(proxy))
    return False


def _terms(onclause: "ClauseElement") -> list["ClauseElement"]:
    if isinstance(onclause, BooleanClauseList) and onclause.operator is operators.and_:
        return list(onclause.clauses)
    return [onclause]


def _join_keys(
    join: Join,
) -> tuple[dict["FromClause", dict], set["FromClause"], set["FromClause"]] | None:
    assert join.onclause is not None
    keys: dict[FromClause, dict] = {join.left: {}, join.right: {}}
    # Sides with a stored key column that SQLite could index itself, and those
    # whose stored column equals a stored column of the other side.
    indexable: set[FromClause] = set()
    paired: set[FromClause] = set()
    terms = _terms(join.onclause)
    if len(terms) > _MAX_JOIN_TERMS:
        return None
    for term in terms:
        if (
            not isinstance(term, BinaryExpression)
            or term.operator not in _EQUALITY
            or isinstance(term.left.type, TupleType)
            or isinstance(term.right.type, TupleType)
        ):
            continue
        for key, other in ((term.left, term.right), (term.right, term.left)):
            tables = _tables(key)
            for side, side_keys in keys.items():
                if tables != {side}:
                    continue
                if _is_computed(key):
                    if len(_python_types(key)) <= 1:
                        side_keys.setdefault(key, []).append((term, other))
                elif (
                    isinstance(key, ColumnClause)
                    and _tables(other) == set(keys) - {side}
                    and _keeps_affinity(key, other)
                ):
                    indexable.add(side)
                    if isinstance(other, ColumnClause) and not _is_computed(other):
                        paired.add(side)
    return keys, indexable, paired


def _affinity_kind(expression: "ColumnElement") -> str:
    types = _python_types(expression)
    if types and types <= {int, float, bool, Decimal}:
        return "numeric"
    return "text" if types == {str} else "other"


def _keeps_affinity(stored: "ColumnElement", other: "ColumnElement") -> bool:
    # An index on the stored column serves the comparison unless SQLite must
    # convert the stored values to the other operand's affinity.
    return (
        not _has_affinity(other)
        or _affinity_kind(stored) == "numeric"
        or _affinity_kind(stored) == _affinity_kind(other)
    )


def _probed_sides(
    join: Join,
    keys: dict["FromClause", dict],
    indexable: set["FromClause"],
    paired: set["FromClause"],
    full: bool,
) -> list["FromClause"]:
    # Only a side SQLite must scan per outer row needs its keys materialized.
    # A side whose keys are all stored columns gets SQLite's own index lookup,
    # and a stored column pair narrows candidates before computed terms run.
    lookup = {side for side in indexable if not keys[side]} | paired
    if full:
        return [
            side
            for side in (join.left, join.right)
            if keys[side] and side not in lookup
        ]
    if join.isouter:
        return [join.right] if keys[join.right] and join.right not in lookup else []
    # An inner join can still loop the wrong way if both sides offer a lookup.
    if paired or any(side in lookup and not indexable - {side} for side in keys):
        return []
    if keys[join.right]:
        return [join.right]
    return [join.left] if keys[join.left] else []


def _name_generator(
    join: Join, required: "Sequence[ClauseElement]"
) -> Callable[[], str]:
    # SQLite resolves names case-insensitively, across both sides and output aliases.
    used_names = {
        column.name.lower() for side in (join.left, join.right) for column in side.c
    } | {
        name.lower()
        for column in required
        if isinstance(name := getattr(column, "name", None), str)
    }
    counter = itertools.count()

    def next_name() -> str:
        name = f"__dc_join_key_{next(counter)}"
        while name in used_names:
            name += "_"
        used_names.add(name)
        return name

    return next_name


def _probe_computed_keys(
    db: "SQLiteDatabaseEngine",
    join: Join,
    required: "Sequence[ClauseElement]",
    full: bool = False,
) -> tuple[Join, dict["ClauseElement", "ClauseElement"]]:
    # Fence only probed computed keys. Affinity-cast copies make them indexable;
    # the original comparisons preserve SQLite's runtime comparison semantics.
    assert join.onclause is not None
    if not all(isinstance(element, ColumnElement) for element in required) or any(
        _is_opaque(node)
        for expression in (*required, join.onclause)
        for node in iterate(expression)
    ):
        return join, {}
    join_keys = _join_keys(join)
    if join_keys is None:
        return join, {}
    keys, indexable, paired = join_keys
    terms = _terms(join.onclause)

    def guarded(side: "FromClause") -> bool:
        # a term on this side other than its keys may guard which rows a key can
        # be computed for
        joins = {
            term
            for pairs in keys[side].values()
            for term, other in pairs
            if _tables(other) - {side}
        }
        return any(term not in joins and side in _tables(term) for term in terms)

    probed = [
        side
        for side in _probed_sides(join, keys, indexable, paired, full)
        if not guarded(side)
    ]
    if not probed:
        return join, {}
    if db.is_closed:
        db._reconnect()
    needed = {
        element
        for expression in (*required, join.onclause)
        for element in iterate(expression)
        if isinstance(element, ColumnClause)
    }
    max_columns = db.db.getlimit(sqlite3.SQLITE_LIMIT_COLUMN)
    if (
        any(
            sum(column in needed for column in side.c)
            + len(keys[side])
            + sum(map(len, keys[side].values()))
            > max_columns
            for side in probed
        )
        or _calls(join.onclause, _volatile_functions(db))
        or not _collation_free(db, join.onclause)
        or not all(_scalar_keys(db, side, list(keys[side])) for side in probed)
    ):
        return join, {}
    next_name = _name_generator(join, required)
    sides: dict[FromClause, FromClause] = {}
    replacements: dict[ClauseElement, ClauseElement] = {}
    on_replacements: dict[ClauseElement, ClauseElement] = {}
    index_terms: list[ColumnElement] = []
    for side in probed:
        values, side_replacements, key_replacements, side_terms = _probe_side(
            side, keys[side], needed, next_name
        )
        sides[side] = values
        replacements |= side_replacements
        on_replacements |= side_replacements | key_replacements
        index_terms.extend(side_terms)
    left, right = (sides.get(side, side) for side in (join.left, join.right))
    onclause = _replace(sqlalchemy.and_(join.onclause, *index_terms), on_replacements)
    return sqlalchemy.join(left, right, onclause, isouter=join.isouter), replacements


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

        return df.to_sql(
            table_name,
            self.db,
            if_exists="append",
            index=False,
            method="multi",
            chunksize=chunksize,
        )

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
        db = self.db
        with db:
            db.execute("begin")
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
                self.db.executemany(_insert_sql(quote, table.name, columns), rows)
            if ledger:
                assert parts is not None
                sql = _insert_sql(quote, parts.name, LEDGER_COLUMNS)
                self.db.executemany(sql, ledger)

    @retry_sqlite_locks
    def claim_writer_no(self, parts: Table) -> int:
        # one transaction: SQLite's write lock makes the read of max() atomic
        q = quote(parts.name)
        sql = (
            f"INSERT INTO {q} (part_key, writer_no, lo, hi) "  # noqa: S608
            f"SELECT NULL, w, (w << {ID_BITS}) + 1, w << {ID_BITS} FROM "
            f"(SELECT coalesce(max(writer_no), -1) + 1 AS w FROM {q})"
        )
        with self.db.transaction() as db:
            db.execute(sql)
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
            return codec._replace(encode_column=partial(_encode_scalar_column, kept))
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
        join_query, replacements = _probe_computed_keys(
            self.db,
            sqlalchemy.join(left, right, onclause, isouter=not inner),
            columns,
            full,
        )
        if replacements:
            columns = [_replace(column, replacements) for column in columns]
        if not full:
            return sqlalchemy.select(*columns).select_from(join_query)

        assert join_query.onclause is not None
        left, right, onclause = join_query.left, join_query.right, join_query.onclause
        left_right_join = sqlalchemy.select(*columns).select_from(
            sqlalchemy.join(left, right, onclause, isouter=True)
        )
        right_left_join = sqlalchemy.select(*columns).select_from(
            sqlalchemy.join(right, left, onclause, isouter=True)
        )

        def add_left_rows_filter(exp: BinaryExpression):
            """
            Adds filter to right_left_join to remove unmatched left table rows by
            getting column names that need to be NULL from BinaryExpressions in onclause
            """
            for operand in (exp.left, exp.right):
                if isinstance(operand, ColumnClause) and operand.table is left:
                    return right_left_join.where(operand.is_(None))
            return right_left_join

        if isinstance(onclause, BinaryExpression):
            right_left_join = add_left_rows_filter(onclause)

        if isinstance(onclause, BooleanClauseList):
            for c in onclause.get_children():
                if isinstance(c, BinaryExpression):
                    right_left_join = add_left_rows_filter(c)

        union_cte = sqlalchemy.union(left_right_join, right_left_join).cte()
        return sqlalchemy.select(*union_cte.c).select_from(union_cte)

    def subtract_query(
        self,
        source_query: Select,
        target_query: Select,
        key_pairs: Sequence[tuple[str, str]],
    ) -> Select:
        query = super().subtract_query(source_query, target_query, key_pairs)
        assert isinstance(query, Select)
        (join,) = (child for child in query.get_children() if isinstance(child, Join))
        assert isinstance(join, Join)
        assert query.whereclause is not None
        materialized_join, replacements = _probe_computed_keys(
            self.db, join, [*query.selected_columns, query.whereclause]
        )
        if not replacements:
            return query
        query = query.with_only_columns(*query.selected_columns)
        query_replacements: dict[ClauseElement, ClauseElement] = {
            join: materialized_join,
            join.left: materialized_join.left,
            join.right: materialized_join.right,
            **replacements,
        }
        result = _replace(query, query_replacements)
        assert isinstance(result, Select)
        return result

    def _system_row_number_expr(self):
        return func.row_number().over()

    def _system_random_expr(self):
        return self._system_row_number_expr() * 1103515245 + 12345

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
