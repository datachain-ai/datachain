import contextlib
import copy
import importlib
import itertools
import logging
import os
import re
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from operator import eq, ne
from typing import TYPE_CHECKING, Any

import sqlalchemy
from sqlalchemy import BigInteger, Boolean, String, bindparam, select
from sqlalchemy.sql import elements as sa_el
from sqlalchemy.sql import operators as sa_op
from sqlalchemy.sql.visitors import iterate

from datachain import json as datachain_json
from datachain.lib.data_model import unwrap_optional
from datachain.lib.schema.graph import SchemaGraph, lookup_node
from datachain.lib.settings import Settings
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.udf import Generator
from datachain.query import sql_filter as sf
from datachain.query.pushdown import Narrowed, ReadRequest, kept_signals
from datachain.query.schema import ColumnMeta
from datachain.query.schema_sql import schema_columns
from datachain.sql.types import Array
from datachain.utils import batched

logger = logging.getLogger("datachain")
DEFAULT_DATABASE_BATCH_SIZE = 10_000
_SELECT_RE = re.compile(r"\s*select\b", re.IGNORECASE)
_MAX_PUSHED_BINDS = 100
_BIND_TYPES: dict[type, Any] = {int: BigInteger, bool: Boolean, str: String}


class _SQLiteArrayDDL(sqlalchemy.types.UserDefinedType):
    cache_ok = True

    def get_col_spec(self, **kw: Any) -> str:
        return "ARRAY"


class _SQLiteArrayType(sqlalchemy.types.TypeDecorator):
    impl = _SQLiteArrayDDL
    cache_ok = True

    def process_bind_param(self, value: Any, dialect: Any) -> Any:
        if value is None:
            return None
        return datachain_json.dumps(value, ensure_ascii=False, serialize_numpy=True)


if TYPE_CHECKING:
    import sqlalchemy.orm  # noqa: TC004

    from datachain.lib.data_model import DataType
    from datachain.query import Session

    from .datachain import DataChain

    ConnectionType = (
        str
        | sqlalchemy.engine.URL
        | sqlalchemy.engine.interfaces.Connectable
        | sqlalchemy.engine.Engine
        | sqlalchemy.engine.Connection
        | sqlalchemy.orm.Session
        | sqlite3.Connection
    )


@contextlib.contextmanager
def _connect(
    connection: "ConnectionType",
) -> Iterator[sqlalchemy.engine.Connection]:
    import sqlalchemy.orm

    with contextlib.ExitStack() as stack:
        engine_kwargs = {"echo": bool(os.environ.get("DEBUG_SHOW_SQL_QUERIES"))}
        if isinstance(connection, (str, sqlalchemy.URL)):
            engine = sqlalchemy.create_engine(
                _default_driver(connection), **engine_kwargs
            )
            stack.callback(engine.dispose)
            yield stack.enter_context(engine.connect())
        elif isinstance(connection, sqlite3.Connection):
            engine = sqlalchemy.create_engine(
                "sqlite://",
                creator=lambda: connection,
                poolclass=sqlalchemy.pool.StaticPool,
                **engine_kwargs,
            )
            # Close only the SQLAlchemy connection wrapper; the underlying
            # sqlite3 connection remains managed by the caller via StaticPool.
            yield stack.enter_context(engine.connect())
        elif isinstance(connection, sqlalchemy.Engine):
            yield stack.enter_context(connection.connect())
        elif isinstance(connection, sqlalchemy.Connection):
            # do not close the connection, as it is managed by the caller
            yield connection
        elif isinstance(connection, sqlalchemy.orm.Session):
            # For Session objects, get the underlying bind (Engine or Connection)
            # Sessions don't support DDL operations directly
            bind = connection.get_bind()
            if isinstance(bind, sqlalchemy.Engine):
                yield stack.enter_context(bind.connect())
            else:
                # bind is already a Connection
                yield bind
        else:
            raise TypeError(f"Unsupported connection type: {type(connection).__name__}")


def _default_driver(connection: "str | sqlalchemy.URL") -> sqlalchemy.URL:
    url = sqlalchemy.make_url(connection)
    if url.drivername != "postgresql":
        return url
    # SQLAlchemy 2.0 resolves a bare postgresql:// to psycopg2 and 2.1 to psycopg 3, but
    # the `postgres` extra ships psycopg2; use psycopg 3 only if it actually imports.
    try:
        importlib.import_module("psycopg")
    except ImportError:
        return url.set(drivername="postgresql+psycopg2")
    return url.set(drivername="postgresql+psycopg")


def to_database(
    chain: "DataChain",
    table_name: str,
    connection: "ConnectionType",
    *,
    batch_size: int = DEFAULT_DATABASE_BATCH_SIZE,
    on_conflict: str | None = None,
    conflict_columns: list[str] | None = None,
    column_mapping: dict[str, str | None] | None = None,
) -> int:
    """Implementation function for exporting DataChain to database tables.

    This is the core implementation that handles the actual database operations.
    For user-facing documentation, see DataChain.to_database() method.

    Returns:
        int: Number of rows affected (inserted/updated).
    """
    if on_conflict and on_conflict not in ("ignore", "update"):
        raise ValueError(
            f"on_conflict must be 'ignore' or 'update', got: {on_conflict}"
        )

    signals_schema = chain.signals_schema.clone_without_sys_signals()
    signals_schema.graph.validate_collisions()
    all_columns = [
        sqlalchemy.Column(c.name, c.type)
        for c in schema_columns(signals_schema, include_sentinels=False)
    ]

    column_mapping = column_mapping or {}
    normalized_column_mapping = _normalize_column_mapping(
        column_mapping, signals_schema.graph
    )
    column_indices_and_names, columns = _prepare_columns(
        all_columns, normalized_column_mapping
    )

    normalized_conflict_columns = _normalize_conflict_columns(
        conflict_columns, normalized_column_mapping, signals_schema.graph
    )

    with _connect(connection) as conn:
        table_columns = (
            [
                sqlalchemy.Column(
                    c.name,
                    _SQLiteArrayType() if isinstance(c.type, Array) else c.type,
                )
                for c in columns
            ]
            if conn.engine.name == "sqlite"
            else columns
        )
        metadata = sqlalchemy.MetaData()
        table = sqlalchemy.Table(table_name, metadata, *table_columns)

        table_existed_before = False
        total_rows_affected = 0
        try:
            with conn.begin():
                # Check if table exists to determine if we should clean up on error.
                inspector = sqlalchemy.inspect(conn)
                assert inspector  # to satisfy mypy
                table_existed_before = table_name in inspector.get_table_names()

                table.create(conn, checkfirst=True)

                rows_iter = chain._leaf_values(include_sentinels=False)
                for batch in batched(rows_iter, batch_size):
                    rows_affected = _process_batch(
                        conn,
                        table,
                        batch,
                        on_conflict,
                        normalized_conflict_columns,
                        column_indices_and_names,
                    )
                    if rows_affected < 0 or total_rows_affected < 0:
                        total_rows_affected = -1
                    else:
                        total_rows_affected += rows_affected
        except Exception:
            if not table_existed_before:
                try:
                    table.drop(conn, checkfirst=True)
                    conn.commit()
                except sqlalchemy.exc.SQLAlchemyError:
                    pass
            raise

    return total_rows_affected


def _to_db_col_name(key: str, graph: SchemaGraph | None) -> str:
    if graph is not None:
        node = lookup_node(graph, key, allow_dunder=True)
        if node is not None and node.is_leaf:
            return node.db_name
    return ColumnMeta.to_db_name(key)


def _normalize_column_mapping(
    column_mapping: dict[str, str | None],
    graph: SchemaGraph | None = None,
) -> dict[str, str | None]:
    """Convert column mapping keys from DataChain format (dots) to database format
    (double underscores).

    This allows users to specify column mappings using the intuitive DataChain
    format like: {"nested_data.value": "data_value"} instead of
    {"nested_data__value": "data_value"}
    """
    if not column_mapping:
        return {}

    normalized_mapping: dict[str, str | None] = {}
    original_keys: dict[str, str] = {}
    for key, value in column_mapping.items():
        db_key = _to_db_col_name(key, graph)
        if db_key in normalized_mapping:
            prev = original_keys[db_key]
            raise ValueError(
                "Column mapping collision: multiple keys map to the same "
                f"database column name '{db_key}': '{prev}' and '{key}'. "
            )
        normalized_mapping[db_key] = value
        original_keys[db_key] = key

    # If it's a defaultdict, preserve the default factory
    if hasattr(column_mapping, "default_factory"):
        from collections import defaultdict

        default_factory = column_mapping.default_factory
        result: dict[str, str | None] = defaultdict(default_factory)
        result.update(normalized_mapping)
        return result

    return normalized_mapping


def _normalize_conflict_columns(
    conflict_columns: list[str] | None,
    column_mapping: dict[str, str | None],
    graph: SchemaGraph | None = None,
) -> list[str] | None:
    """Normalize conflict_columns by converting DataChain format to database format
    and applying column mapping.
    """
    if not conflict_columns:
        return None

    normalized_columns = []
    for col in conflict_columns:
        db_col = _to_db_col_name(col, graph)

        if db_col in column_mapping or hasattr(column_mapping, "default_factory"):
            mapped_name = column_mapping[db_col]
            if mapped_name:
                normalized_columns.append(mapped_name)
        else:
            normalized_columns.append(db_col)

    return normalized_columns


def _prepare_columns(all_columns, column_mapping):
    """Prepare column mapping and column definitions."""
    column_indices_and_names = []  # List of (index, target_name) tuples
    columns = []
    for idx, col in enumerate(all_columns):
        if col.name in column_mapping or hasattr(column_mapping, "default_factory"):
            mapped_name = column_mapping[col.name]
            if mapped_name:
                columns.append(sqlalchemy.Column(mapped_name, col.type))
                column_indices_and_names.append((idx, mapped_name))
        else:
            columns.append(col)
            column_indices_and_names.append((idx, col.name))
    return column_indices_and_names, columns


def _process_batch(
    conn, table, batch, on_conflict, conflict_columns, column_indices_and_names
) -> int:
    """Process a batch of rows with conflict resolution.

    Returns:
        int: Number of rows affected by the insert operation.
    """

    def prepare_row(row_values):
        """Convert a row tuple to a dictionary with proper DB column names."""
        return {
            target_name: row_values[idx]
            for idx, target_name in column_indices_and_names
        }

    rows_to_insert = [prepare_row(row) for row in batch]

    supports_conflict = on_conflict and conn.engine.name in ("postgresql", "sqlite")

    insert_stmt: Any  # Can be PostgreSQL, SQLite, or regular insert statement
    if supports_conflict:
        # Use dialect-specific insert for conflict resolution
        if conn.engine.name == "postgresql":
            from sqlalchemy.dialects.postgresql import insert as pg_insert

            insert_stmt = pg_insert(table)
        elif conn.engine.name == "sqlite":
            from sqlalchemy.dialects.sqlite import insert as sqlite_insert

            insert_stmt = sqlite_insert(table)
    else:
        insert_stmt = table.insert()

    if supports_conflict:
        if on_conflict == "ignore":
            insert_stmt = insert_stmt.on_conflict_do_nothing()
        elif on_conflict == "update":
            update_values = {
                col.name: insert_stmt.excluded[col.name] for col in table.columns
            }
            if conn.engine.name == "postgresql":
                if not conflict_columns:
                    raise ValueError(
                        "conflict_columns parameter is required when "
                        "on_conflict='update' with PostgreSQL. Specify the column "
                        "names that form a unique constraint."
                    )

                insert_stmt = insert_stmt.on_conflict_do_update(
                    index_elements=conflict_columns, set_=update_values
                )
            else:
                insert_stmt = insert_stmt.on_conflict_do_update(set_=update_values)
    elif on_conflict:
        import warnings

        warnings.warn(
            f"Database does not support conflict resolution. "
            f"Ignoring on_conflict='{on_conflict}' parameter.",
            UserWarning,
            stacklevel=2,
        )

    if conn.dialect.driver == "psycopg":
        # psycopg 3 reports -1 for executemany unless SQLAlchemy keeps the count; with
        # psycopg2, SQLAlchemy 2.0.28-2.0.46 would count rows skipped by ON CONFLICT
        insert_stmt = insert_stmt.execution_options(preserve_rowcount=True)

    result = conn.execute(insert_stmt, rows_to_insert)
    return result.rowcount


def _sql_binop(col: Any, op: Any, right: Any, kind: type, bind: Any, neg: bool) -> Any:
    def ok(v: Any) -> bool:
        return type(v) is kind and (not isinstance(v, int) or -(1 << 63) <= v < 1 << 63)

    val = sf.literal(right)
    if op in (sa_op.is_, sa_op.is_not):
        if isinstance(right, sa_el.Null):
            return op(col, None)
        if kind is bool and type(val) is bool:
            return (col == bind(val)) if op is sa_op.is_ else (col != bind(val))
    elif op in sf.COMPARISONS and ok(val):
        if (
            kind is int
            or (kind is bool and op in (eq, ne))
            or (kind is str and op is eq and not neg)
        ):
            return op(col, bind(val))
    elif op in (sa_op.in_op, sa_op.not_in_op) and (
        kind is not str or (op is sa_op.in_op and not neg)
    ):
        if isinstance(val, (list, tuple)) and val and all(ok(v) for v in val):
            return op(col, [bind(v) for v in val])
    elif (
        op in (sa_op.between_op, sa_op.not_between_op)
        and kind is int
        and (bs := sf.between_bounds(right)) is not None
        and all(ok(v) for v in bs)
    ):
        b = col.between(bind(bs[0]), bind(bs[1]))
        return b if op is sa_op.between_op else ~b
    return None


def _push_filters(terms, sub, filterable, params) -> tuple[list[Any], tuple[Any, ...]]:
    if not (terms and filterable):
        return [], ()
    used = set(params or ())
    used |= {n.key for n in iterate(sub) if isinstance(n, sa_el.BindParameter)}
    counter, where, pushed, keys, n_binds = itertools.count(), [], [], set(), 0

    def bind(val: Any) -> Any:
        while (k := f"_dc_p{next(counter)}") in used:
            pass
        keys.add(k)
        return bindparam(k, val, _BIND_TYPES[type(val)]())

    def leaf(expr: Any, neg: bool) -> Any:
        if isinstance(expr, sa_el.ColumnClause) and filterable.get(expr.name) is bool:
            return sub.c[expr.name] == bind(True)
        if (
            isinstance(expr, sa_el.BinaryExpression)
            and isinstance(expr.left, sa_el.ColumnClause)
            and (kind := filterable.get(expr.left.name))
        ):
            col = sub.c[expr.left.name]
            return _sql_binop(col, expr.operator, expr.right, kind, bind, neg)
        return None

    for clause in sf.conjuncts(terms):
        keys.clear()
        expr = sf.translate(clause, leaf)
        if expr is None or n_binds + len(keys) > _MAX_PUSHED_BINDS:
            continue
        used.update(keys)
        n_binds += len(keys)
        cols = dict.fromkeys(
            c.name for c in iterate(clause) if isinstance(c, sa_el.ColumnClause)
        )
        # Keep NULL rows so warehouses storing NULL as a default still see them.
        where.append(sqlalchemy.or_(expr, *(sub.c[c].is_(None) for c in cols)))
        pushed.append(clause)
    return where, tuple(pushed)


class _DatabaseGenerator(Generator):
    def __init__(self, query, connection, query_params, columns, filterable):
        super().__init__()
        self.query, self.fallback_query = query, None
        self.connection, self.query_params = connection, query_params
        self.columns, self.filterable = columns, filterable

    def narrow(self, request: ReadRequest) -> Narrowed["_DatabaseGenerator"] | None:
        assert self.output is not None
        out, cols, q = self.output.values, self.columns, self.query
        if len({c.lower() for c in cols}) != len(cols) or set(out) != set(cols):
            return None
        if isinstance(q, sqlalchemy.TextClause):
            cleaned = q.text.rstrip().rstrip(";").rstrip()
            if ";" in cleaned:
                return None
            w = sqlalchemy.text(cleaned + "\n").bindparams(*q._bindparams.values())
            sub = w.columns(*(sqlalchemy.column(c) for c in cols)).subquery("_dc_src")
        else:
            sub = q.subquery("_dc_src")
            if list(sub.c.keys()) != cols:
                return None
        kept = kept_signals(out, request.columns)
        if not kept:
            first = next(iter(self.filterable or out))
            col = next((k for k, t in self.filterable.items() if t is not str), first)
            kept = {col: out[col]}
        where, pushed = _push_filters(
            request.terms, sub, self.filterable, self.query_params
        )
        if len(kept) == len(out) and not pushed:
            return None
        stmt = select(*(sub.c[c] for c in kept)).where(*where)
        if opts := q.get_execution_options():
            stmt = stmt.execution_options(**opts)
        narrowed = copy.copy(self)
        narrowed.fallback_query, narrowed.query = q, stmt
        narrowed.columns, narrowed.output = list(kept), SignalSchema(kept)
        return Narrowed(narrowed, pushed)

    def process(self):
        assert self.output is not None
        target = list(self.output.values)
        kw = {"execution_options": {"stream_results": True}}
        for q in (self.query, self.fallback_query):
            yielded = False
            try:
                with (
                    _connect(self.connection) as conn,
                    conn.execute(q, self.query_params, **kw) as res,
                ):
                    keys = list(res.keys())
                    pos = {k: i for i, k in enumerate(keys)}
                    if missing := [c for c in self.columns if c not in pos]:
                        if (
                            q is not self.fallback_query
                            and self.fallback_query is not None
                        ):
                            logger.debug(
                                "Falling back to original database query: "
                                "missing columns %s",
                                missing,
                            )
                            continue
                        raise RuntimeError(f"Query result missing columns: {missing}")
                    idxs = [pos.get(k) for k in target]
                    while batch := res.fetchmany(DEFAULT_DATABASE_BATCH_SIZE):
                        yielded = True
                        if keys == target:
                            yield from map(tuple, batch)
                        else:
                            for r in batch:
                                yield tuple(None if i is None else r[i] for i in idxs)
                return
            except sqlalchemy.exc.SQLAlchemyError as exc:
                if yielded or q is self.fallback_query or self.fallback_query is None:
                    raise
                logger.debug("Falling back to original database query: %s", exc)


def read_database(
    query: "str | sqlalchemy.sql.expression.Executable",
    connection: "ConnectionType",
    params: Sequence[Mapping[str, Any]] | Mapping[str, Any] | None = None,
    *,
    output: dict[str, "DataType"] | None = None,
    session: "Session | None" = None,
    settings: dict | None = None,
    in_memory: bool = False,
    infer_schema_length: int | None = 100,
) -> "DataChain":
    """Read the results of a SQL query into a DataChain.

    With a connection URL and a `SELECT` query, data is
    read when the chain runs: the query runs now to infer the schema (at most
    `infer_schema_length` rows) and again on each execution, reading only the columns
    later steps use and, for SQL text, pre-filtering rows on `int`/`bool` columns (and
    `str` equality on SQLite). These reads are not reused from checkpoints across runs;
    call `.persist()` to read once. Other connections and statements,
    `infer_schema_length=None`, and `output=` with models read everything now.

    Args:
        query:
            The SQL query to execute. Can be a raw SQL string or a SQLAlchemy
            `Executable` object.
        connection: SQLAlchemy connectable, str, or a sqlite3 connection
            Using SQLAlchemy makes it possible to use any DB supported by that
            library. If a DBAPI2 object, only sqlite3 is supported. The user is
            responsible for engine disposal and connection closure for the
            SQLAlchemy connectable; str connections are closed automatically.
        params: Parameters to pass to execute method.
        output: A dictionary mapping column names to types, used to override the
            schema inferred from the query results.
        session: Session to use for the chain.
        settings: Settings to use for the chain.
        in_memory: If True, the chain uses the in-memory session, so what it
            saves is gone when the process exits. Defaults to False.
        infer_schema_length:
            The maximum number of rows to scan for inferring schema.
            If set to `None`, the full data may be scanned.
            The rows used for schema inference are stored in memory,
            so large values can lead to high memory usage.
            Only applies if the `output` parameter is not set for the given column.

    Examples:
        Reading from a SQL query against a user-supplied connection:
        ```python
        query = "SELECT key, value FROM tbl"
        chain = dc.read_database(query, connection, output={"value": float})
        ```

        Load data from a SQLAlchemy driver/engine:
        ```python
        from sqlalchemy import create_engine
        engine = create_engine("postgresql+psycopg://myuser:mypassword@localhost:5432/mydb")
        chain = dc.read_database("select * from tbl", engine)
        ```

        Load data from a parameterized SQLAlchemy query:
        ```python
        query = "SELECT key, value FROM tbl WHERE value > :value"
        dc.read_database(query, engine, params={"value": 50})
        ```

    Notes:
        - This function works with a variety of databases — including,
        but not limited to, SQLite, DuckDB, PostgreSQL, and Snowflake,
        provided the appropriate driver is installed.
        - The query may run several times, so avoid side effects.
        - Without `ORDER BY`, rows have no defined order.
        - Non-deterministic expressions may differ between the pushed filter and output.
    """
    from datachain.lib.dc.records import create_records_dataset, read_records

    output = output or {}
    if isinstance(query, str):
        query = sqlalchemy.text(query)
    can_lazy = (
        infer_schema_length is not None
        and isinstance(connection, (str, sqlalchemy.URL))
        and (params is None or isinstance(params, Mapping))
        and (
            bool(_SELECT_RE.match(query.text))
            and ";" not in query.text.rstrip().rstrip(";")
            if isinstance(query, sqlalchemy.TextClause)
            else isinstance(query, (sqlalchemy.Select, sqlalchemy.CompoundSelect))
        )
    )
    kw = {"execution_options": {"stream_results": True}}  # use server-side cursors
    with _connect(connection) as conn, conn.execute(query, params, **kw) as result:
        dialect, cols = conn.dialect.name, list(result.keys())
        to_infer = [k for k in cols if k not in output]  # preserve the order
        rows, inferred_schema = _infer_schema(result, to_infer, infer_schema_length)
        schema = inferred_schema | output
        flat = bool(cols) and SignalSchema(schema).db_signals() == list(schema)
        if not (can_lazy and flat):
            records = (row._asdict() for row in itertools.chain(rows, result))
            return read_records(
                records,
                session=session,
                settings=settings,
                in_memory=in_memory,
                schema=schema,
            )

    allowed = _BIND_TYPES if dialect == "sqlite" else (int, bool)
    filterable = {
        col: base
        for col in (to_infer if isinstance(query, sqlalchemy.TextClause) else ())
        if (base := unwrap_optional(inferred_schema[col])[0]) in allowed
        and {type(v) for r in rows if (v := r._mapping[col]) is not None} == {base}
    }
    root = create_records_dataset(
        [{"seed": 0}], {"seed": int}, None, session, settings, in_memory
    )
    saved_params = dict(params) if isinstance(params, Mapping) else None
    gen = _DatabaseGenerator(query, connection, saved_params, cols, filterable)
    return (
        root._evolve(settings=Settings())
        .gen(gen, output=schema)
        ._evolve(settings=root._settings)
    )


def _infer_schema(
    result: "sqlalchemy.engine.Result",
    to_infer: list[str],
    infer_schema_length: int | None = 100,
) -> tuple[list["sqlalchemy.Row"], dict[str, "DataType"]]:
    from datachain.lib.convert.values_to_tuples import values_to_tuples

    if not to_infer:
        return [], {}

    rows = list(itertools.islice(result, infer_schema_length))
    values = {col: [row._mapping[col] for row in rows] for col in to_infer}
    _, output_schema, _ = values_to_tuples(**values)
    return rows, output_schema
