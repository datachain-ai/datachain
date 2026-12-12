import hashlib
import importlib.util
import logging
import math
import os
import re
import sqlite3
import subprocess
import sys
from collections.abc import Callable, Iterable
from contextlib import closing
from datetime import UTC, date, datetime
from types import MappingProxyType
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects import sqlite
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql.elements import Label
from sqlalchemy.sql.expression import case
from sqlalchemy.sql.functions import FunctionElement, func
from sqlalchemy.sql.visitors import iterate

from datachain import json
from datachain.sql.functions import (
    aggregate,
    array,
    conditional,
    numeric,
    random,
    string,
)
from datachain.sql.functions import datetime as sql_datetime
from datachain.sql.functions import json as sql_json
from datachain.sql.functions import path as sql_path
from datachain.sql.selectable import Values, base_values_compiler
from datachain.sql.sqlite.types import (
    SQLiteTypeConverter,
    register_type_converters,
)
from datachain.sql.types import (
    JSON,
    Array,
    DBDefaults,
    TypeDefaults,
    datetime_cast_input_error_message,
    register_backend_types,
    register_db_defaults,
    register_type_defaults,
    validate_datetime_cast_input_type,
)
from datachain.sql.types import DateTime as DCDateTime
from datachain.utils import parent_path

logger = logging.getLogger("datachain")

_registered_function_creators: dict[str, Callable[[sqlite3.Connection], None]] = {}
registered_function_creators = MappingProxyType(_registered_function_creators)

_compiler_hooks: dict[str, Callable] = {}

sqlite_dialect = sqlite.dialect(paramstyle="named")

setup_is_complete: bool = False

MAX_INT64 = 2**64 - 1


def setup():
    global setup_is_complete  # noqa: PLW0603
    if setup_is_complete:
        return

    # sqlite 3.31.1 is the earliest version tested in CI
    if sqlite3.sqlite_version_info < (3, 31, 1):
        logger.warning(
            "Possible sqlite incompatibility. The earliest tested version of "
            "sqlite is 3.31.1 but you have %s",
            sqlite3.sqlite_version,
        )

    # We want to show tracebacks for user-defined functions
    sqlite3.enable_callback_tracebacks(True)
    sqlite3.register_adapter(datetime, adapt_datetime)
    sqlite3.register_converter("datetime", convert_datetime)

    register_type_converters()
    register_backend_types("sqlite", SQLiteTypeConverter())
    register_type_defaults("sqlite", TypeDefaults())
    register_db_defaults("sqlite", DBDefaults())

    for cls in _SQLITE_FORWARDERS:
        compiles(cls, "sqlite")(_compile_forwarded)
    compiles(sql_json.json_extract, "sqlite")(compile_json_extract)
    compiles(array.get_element, "sqlite")(compile_array_get_element)
    compiles(conditional.greatest, "sqlite")(compile_greatest)
    compiles(conditional.least, "sqlite")(compile_least)
    compiles(Values, "sqlite")(compile_values)
    compiles(aggregate.any_value, "sqlite")(compile_any_value)
    compiles(sa.Cast, "sqlite")(compile_cast)
    for agg_cls in (
        aggregate.arg_max,
        aggregate.arg_min,
        aggregate.stddev_samp,
        aggregate.stddev_pop,
        aggregate.pass_at_k,
        aggregate.pass_hat_k,
    ):
        compiles(agg_cls, "sqlite")(compile_dc_aggregate)

    with closing(sqlite3.connect(":memory:")) as _usearch_conn:
        usearch_available = load_usearch_extension(_usearch_conn)

    if usearch_available:
        compiles(array.cosine_distance, "sqlite")(compile_cosine_distance_ext)
        compiles(array.euclidean_distance, "sqlite")(compile_euclidean_distance_ext)
    else:
        compiles(array.cosine_distance, "sqlite")(compile_cosine_distance)
        compiles(array.euclidean_distance, "sqlite")(compile_euclidean_distance)

    register_user_defined_sql_functions()
    setup_is_complete = True


def run_compiler_hook(name):
    try:
        hook = _compiler_hooks[name]
    except KeyError:
        return
    hook()


def functions_exist(
    names: Iterable[str], connection: sqlite3.Connection | None = None
) -> bool:
    """
    Returns True if all function names are defined for the given connection.
    """

    names = list(names)
    for n in names:
        if not isinstance(n, str):
            raise TypeError(
                "functions_exist(): names argument must contain str values. "
                f"Found value of type {type(n).__name__}: {n!r}"
            )

    close_connection = False
    if connection is None:
        connection = sqlite3.connect(":memory:")
        close_connection = True

    try:
        if not names:
            return True
        column1 = sa.column("column1", sa.String)
        func_name_query = column1.not_in(
            sa.select(sa.column("name", sa.String)).select_from(
                func.pragma_function_list()
            )
        )
        query = (
            sa.select(func.count() == 0)
            .select_from(sa.values(column1).data([(n,) for n in names]))
            .where(func_name_query)
        )
        comp = query.compile(dialect=sqlite_dialect)
        if comp.params:
            result = connection.execute(comp.string, comp.params)
        else:
            result = connection.execute(comp.string)
        return bool(result.fetchone()[0])
    finally:
        if close_connection:
            connection.close()


def _null_safe(fn):
    # NULL in -> NULL out, so a None from an Optional column can't crash the UDF.
    def wrapper(*args):
        if None in args:
            return None
        return fn(*args)

    return wrapper


def _create_function(conn, name, narg, fn, **kwargs):
    conn.create_function(name, narg, _null_safe(fn), **kwargs)


def create_user_defined_sql_functions(connection):
    for function_creator in registered_function_creators.values():
        function_creator(connection)


def missing_vector_function(name, exc):
    def unavailable_func(*args):
        raise ImportError(
            f"Missing dependencies for SQL vector function, {name}\n"
            "To install run:\n\n"
            "  pip install 'datachain[vector]'\n"
        ) from exc

    return unavailable_func


def sqlite_string_split(string: str, sep: str, maxsplit: int = -1) -> str:
    return json.dumps(string.split(sep, maxsplit), ensure_ascii=False)


def sqlite_split_element(string, sep, maxsplit, idx):
    """`json_array_get_element(split(string, sep, maxsplit), idx)` in one call."""
    if string is None or sep is None or maxsplit is None:
        return None
    parts = str.split(string, sep, maxsplit)
    try:
        return None if idx is None else parts[idx]
    except IndexError:
        return None


def sqlite_path_name(path: str) -> str:
    return path.rpartition("/")[2]


def sqlite_path_file_stem(path: str) -> str:
    name = path.rpartition("/")[2]
    stem, sep, _ = name.rpartition(".")
    return (stem if sep else name).rstrip(".")


def sqlite_path_file_ext(path: str) -> str:
    _, sep, ext = path.rpartition("/")[2].rpartition(".")
    return ext if sep else ""


def sqlite_int_hash_64(x: int) -> int:
    """IntHash64 implementation from ClickHouse."""
    x ^= 0x4CF2D2BAAE6DA887
    x ^= x >> 33
    x = (x * 0xFF51AFD7ED558CCD) & MAX_INT64
    x ^= x >> 33
    x = (x * 0xC4CEB9FE1A85EC53) & MAX_INT64
    x ^= x >> 33
    # SQLite does not support unsigned 64-bit integers,
    # so we need to convert to signed 64-bit
    return x if x < 1 << 63 else (x & MAX_INT64) - (1 << 64)


def sqlite_string_hash(*args) -> int | None:
    """Hash one or more values into a signed 64-bit integer; NULL in -> NULL out
    (matches ClickHouse)."""
    if any(a is None for a in args):
        return None
    s = "|".join(str(a) for a in args)
    h = int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "big")
    return h if h < 1 << 63 else h - (1 << 64)


class SqliteXorAggregate:
    """SQLite custom aggregate that XORs all values."""

    def __init__(self):
        self.result = 0

    def step(self, value):
        if value is not None:
            self.result ^= value

    def finalize(self):
        return self.result


def _sqlite_order_key(val: Any) -> tuple[int, Any]:
    """Map a non-NULL Python value to SQLite's storage-class sort order."""
    if isinstance(val, (int, float)):
        return (1, val)
    if isinstance(val, str):
        return (2, val)
    if isinstance(val, (bytes, bytearray, memoryview)):
        return (3, bytes(val))
    return (4, str(val))


class _SqliteArgExtremum:
    """SQLite custom aggregate returning val at the extreme non-NULL order."""

    _is_max: bool

    def __init__(self) -> None:
        self.best_key: Any = None
        self.best_val: Any = None

    def step(self, val: Any, order: Any, *extra: Any) -> None:
        if order is None or (isinstance(order, float) and math.isnan(order)):
            return
        key: Any = _sqlite_order_key(order)
        if extra:
            tb = extra[0]
            missing = tb is None or (isinstance(tb, float) and math.isnan(tb))
            tb_key: tuple[Any, ...] = (
                (0 if self._is_max else 1,)
                if missing
                else (1 if self._is_max else 0, _sqlite_order_key(tb))
            )
            key = (key, tb_key)
        if self.best_key is None or (
            key > self.best_key if self._is_max else key < self.best_key
        ):
            self.best_key, self.best_val = key, val

    def finalize(self) -> Any:
        return self.best_val


class SqliteArgMax(_SqliteArgExtremum):
    _is_max = True


class SqliteArgMin(_SqliteArgExtremum):
    _is_max = False


_STDDEV_SCALE_THRESHOLD = 1e150
_STDDEV_SCALE_FACTOR = 2.0**768


class _SqliteStddev:
    """Single-pass O(1)-memory Welford standard deviation aggregate."""

    _ddof: int

    def __init__(self) -> None:
        self.count = 0
        self.mean = self.m2 = 0.0
        self.scale = 1.0
        self.has_non_finite = False

    def step(self, value: Any) -> None:
        if value is None or self.has_non_finite:
            return
        x = float(value)
        if not math.isfinite(x):
            self.has_non_finite = True
            return
        if self.scale == 1.0 and abs(x) > _STDDEV_SCALE_THRESHOLD:
            self.scale = _STDDEV_SCALE_FACTOR
            self.mean /= _STDDEV_SCALE_FACTOR
            self.m2 = (self.m2 / _STDDEV_SCALE_FACTOR) / _STDDEV_SCALE_FACTOR
        xs = x if self.scale == 1.0 else x / self.scale
        self.count += 1
        delta = xs - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (xs - self.mean)

    def finalize(self) -> float | None:
        if self.has_non_finite or self.count <= self._ddof:
            return None
        if not math.isfinite(self.m2):
            return float("inf") if self.m2 > 0 else None
        return self.scale * math.sqrt(max(self.m2, 0.0) / (self.count - self._ddof))


class SqliteStddevSamp(_SqliteStddev):
    _ddof = 1


class SqliteStddevPop(_SqliteStddev):
    _ddof = 0


def _as_integral_count(val: Any) -> int | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    if isinstance(val, float):
        return int(val) if math.isfinite(val) and val.is_integer() else None
    return val


def _stirling_log_comb_ratio(n_i: int, m_i: int, k_i: int, d_i: int) -> float:
    """Cancellation-free Stirling log-ratio for ``min(k_i, n_i - m_i) > 10_000``."""
    nk, r_i = n_i - k_i, m_i - k_i
    log_mn = math.log1p(-d_i / n_i) if d_i <= m_i else math.log(m_i / n_i)
    log_nkn = math.log1p(-k_i / n_i) if k_i <= nk else math.log(nk / n_i)
    if r_i <= 10_000:
        return min(
            0.0,
            math.fsum(
                (
                    (m_i + 0.5) * log_mn,
                    (nk + 0.5) * log_nkn,
                    (r_i + 0.5) * math.log(n_i) - r_i + 0.5 * math.log(2.0 * math.pi),
                    -math.lgamma(r_i + 1),
                    1 / (12 * m_i) + 1 / (12 * nk) - 1 / (12 * n_i),
                )
            ),
        )
    term1 = (
        ((2 * r_i + 1) * k_i * d_i) / (2 * n_i * r_i)
        if k_i * d_i * 10**20 < n_i * r_i
        else (r_i + 0.5) * math.log1p((k_i * d_i) / (n_i * r_i))
    )
    s12 = -((k_i * d_i * (n_i + r_i)) / (12 * m_i * r_i * n_i * nk))
    return min(0.0, math.fsum([term1, k_i * log_mn, d_i * log_nkn, s12]))


def _log_comb_ratio(n_i: int, m_i: int, k_i: int) -> float:
    """Compute ``log(C(m_i, k_i) / C(n_i, k_i)) <= 0`` for ``1 <= k_i <= m_i < n_i``."""
    f = n_i - m_i
    steps, num = (k_i, f) if k_i <= f else (f, k_i)
    if steps > 10_000:
        return _stirling_log_comb_ratio(n_i, m_i, k_i, f)
    log_ratio = 0.0
    for i in range(steps):
        den = n_i - i
        ratio = num / den
        if ratio <= 0.5:
            log_ratio += math.log1p(-ratio)
        elif (frac := (den - num) / den) <= 0.0:
            return -math.inf
        else:
            log_ratio += math.log(frac)
    return min(0.0, log_ratio)


def _sqlite_pass_k(n: Any, c: Any, k: Any, *, is_hat: bool) -> float | None:
    n_i, c_i, k_i = _as_integral_count(n), _as_integral_count(c), _as_integral_count(k)
    if (
        n_i is None
        or c_i is None
        or k_i is None
        or k_i < 1
        or n_i < k_i
        or not 0 <= c_i <= n_i
    ):
        return None
    m_i = c_i if is_hat else n_i - c_i
    if m_i < k_i:
        return 0.0 if is_hat else 1.0
    if m_i == n_i:
        return 1.0 if is_hat else 0.0
    if k_i == 1:
        return c_i / n_i
    lr = _log_comb_ratio(n_i, m_i, k_i)
    return math.exp(lr) if is_hat else 0.0 - math.expm1(lr)


def sqlite_pass_at_k(n: Any, c: Any, k: Any) -> float | None:
    """Unbiased Chen et al. pass@k estimator."""
    return _sqlite_pass_k(n, c, k, is_hat=False)


def sqlite_pass_hat_k(n: Any, c: Any, k: Any) -> float | None:
    """Unbiased pass^k consistency estimator: C(c, k) / C(n, k)."""
    return _sqlite_pass_k(n, c, k, is_hat=True)


def sqlite_bit_hamming_distance(a: int, b: int) -> int:
    """Calculate the Hamming distance between two integers."""
    diff = (a & MAX_INT64) ^ (b & MAX_INT64)
    return diff.bit_count()


def sqlite_byte_hamming_distance(a: str, b: str) -> int:
    """Calculate the Hamming distance between two strings."""
    diff = 0
    if len(a) < len(b):
        diff = len(b) - len(a)
        b = b[: len(a)]
    elif len(b) < len(a):
        diff = len(a) - len(b)
        a = a[: len(b)]
    return diff + sum(c1 != c2 for c1, c2 in zip(a, b, strict=False))


def sqlite_datetime_cast(value):
    if value is None:
        return None

    if isinstance(value, bytes):
        value = value.decode()

    if isinstance(value, datetime):
        return _serialize_datetime(value)
    if isinstance(value, date):
        return _serialize_datetime(datetime.combine(value, datetime.min.time()))
    if not isinstance(value, str):
        raise TypeError(datetime_cast_input_error_message(type(value).__name__))

    parsed = datetime.fromisoformat(value)
    return _serialize_datetime(parsed)


def sqlite_timestamp_diff(end: str, start: str) -> float:
    def _parse(val: str) -> datetime:
        if not isinstance(val, str):
            raise TypeError(
                "timestamp_diff() requires datetime arguments, "
                f"got {type(val).__name__}"
            )
        try:
            return _normalize_datetime_for_read(datetime.fromisoformat(val))
        except ValueError as err:
            raise ValueError(
                f"timestamp_diff() received invalid ISO datetime value: {val!r}"
            ) from err

    return (_parse(end) - _parse(start)).total_seconds()


def _normalize_datetime_for_read(value: datetime) -> datetime:
    return sql_datetime.normalize_datetime_utc(value).replace(tzinfo=UTC)


def _serialize_datetime(value: datetime) -> str:
    return sql_datetime.normalize_datetime_utc(value).isoformat(" ")


def register_user_defined_sql_functions() -> None:
    # Register optional functions if we have the necessary dependencies
    # and otherwise register functions that will raise an exception with
    # installation instructions
    try:
        from .vector import cosine_distance, euclidean_distance
    except ImportError as exc:
        # We want to throw an exception when trying to compile these
        # functions and also if the functions are called using raw SQL.
        cosine_distance = missing_vector_function("cosine_distance", exc)
        euclidean_distance = missing_vector_function("euclidean_distance", exc)
        _compiler_hooks["cosine_distance"] = cosine_distance
        _compiler_hooks["euclidean_distance"] = euclidean_distance

    def create_vector_functions(conn):
        _create_function(
            conn, "cosine_distance", 2, cosine_distance, deterministic=True
        )
        _create_function(
            conn, "euclidean_distance", 2, euclidean_distance, deterministic=True
        )

    _registered_function_creators["vector_functions"] = create_vector_functions

    def create_numeric_functions(conn):
        _create_function(conn, "divide", 2, lambda a, b: a / b, deterministic=True)
        _create_function(conn, "bitwise_and", 2, lambda a, b: a & b, deterministic=True)
        _create_function(conn, "bitwise_or", 2, lambda a, b: a | b, deterministic=True)
        _create_function(conn, "bitwise_xor", 2, lambda a, b: a ^ b, deterministic=True)
        _create_function(
            conn, "bitwise_rshift", 2, lambda a, b: a >> b, deterministic=True
        )
        _create_function(
            conn, "bitwise_lshift", 2, lambda a, b: a << b, deterministic=True
        )
        _create_function(conn, "int_hash_64", 1, sqlite_int_hash_64, deterministic=True)
        _create_function(
            conn,
            "bit_hamming_distance",
            2,
            sqlite_bit_hamming_distance,
            deterministic=True,
        )

    _registered_function_creators["numeric_functions"] = create_numeric_functions

    def sqlite_regexp_replace(string: str, pattern: str, replacement: str) -> str:
        return re.sub(pattern, replacement, string)

    def create_string_functions(conn):
        _create_function(conn, "split", 2, sqlite_string_split, deterministic=True)
        _create_function(conn, "split", 3, sqlite_string_split, deterministic=True)
        # not null-safe-wrapped: an invalid split raises even when the index is NULL
        conn.create_function(
            "dc_split_element", 4, sqlite_split_element, deterministic=True
        )
        _create_function(conn, "dc_path_parent", 1, parent_path, deterministic=True)
        _create_function(conn, "dc_path_name", 1, sqlite_path_name, deterministic=True)
        _create_function(
            conn, "dc_path_file_stem", 1, sqlite_path_file_stem, deterministic=True
        )
        _create_function(
            conn, "dc_path_file_ext", 1, sqlite_path_file_ext, deterministic=True
        )
        _create_function(
            conn, "regexp_replace", 3, sqlite_regexp_replace, deterministic=True
        )
        _create_function(
            conn,
            "byte_hamming_distance",
            2,
            sqlite_byte_hamming_distance,
            deterministic=True,
        )
        _create_function(conn, "dt_cast", 1, sqlite_datetime_cast, deterministic=True)

    _registered_function_creators["string_functions"] = create_string_functions

    def create_datetime_functions(conn):
        _create_function(
            conn, "timestamp_diff", 2, sqlite_timestamp_diff, deterministic=True
        )

    _registered_function_creators["datetime_functions"] = create_datetime_functions

    def create_hash_functions(conn):
        conn.create_function("string_hash", -1, sqlite_string_hash, deterministic=True)
        conn.create_aggregate("xor_agg", 1, SqliteXorAggregate)

    _registered_function_creators["hash_functions"] = create_hash_functions

    def create_aggregate_functions(conn):
        for name, cls in (("dc_arg_max", SqliteArgMax), ("dc_arg_min", SqliteArgMin)):
            conn.create_aggregate(name, 2, cls)
            conn.create_aggregate(name, 3, cls)
        conn.create_aggregate("dc_stddev_samp", 1, SqliteStddevSamp)
        conn.create_aggregate("dc_stddev_pop", 1, SqliteStddevPop)
        _create_function(conn, "dc_pass_at_k", 3, sqlite_pass_at_k, deterministic=True)
        _create_function(
            conn, "dc_pass_hat_k", 3, sqlite_pass_hat_k, deterministic=True
        )

    _registered_function_creators["aggregate_functions"] = create_aggregate_functions

    def create_array_functions(conn):
        _create_function(
            conn,
            "json_array_get_element",
            2,
            py_json_array_get_element,
            deterministic=True,
        )
        _create_function(
            conn, "json_array_slice", 2, py_json_array_slice, deterministic=True
        )
        _create_function(
            conn, "json_array_slice", 3, py_json_array_slice, deterministic=True
        )
        _create_function(
            conn, "json_array_join", 2, py_json_array_join, deterministic=True
        )

    _registered_function_creators["array_functions"] = create_array_functions

    has_json_extension = functions_exist(["json_array_length", "json_array_contains"])
    if not has_json_extension:

        def create_json_functions(conn):
            _create_function(
                conn, "json_array_length", 1, py_json_array_length, deterministic=True
            )
            # not null-safe-wrapped: None is a valid search value / array element
            conn.create_function(
                "json_array_contains",
                3,
                py_json_array_contains,
                deterministic=True,
            )

        _registered_function_creators["json_functions"] = create_json_functions


def adapt_datetime(val: datetime) -> str:
    return _serialize_datetime(val)


def convert_datetime(val: bytes) -> datetime:
    parsed = datetime.fromisoformat(val.decode())
    return _normalize_datetime_for_read(parsed)


def path_parent(path):
    return func.dc_path_parent(path)


def path_name(path):
    return func.dc_path_name(path)


def path_file_stem(path):
    # CAST gives a number SQLite's own text form and reads a BLOB as UTF-8 text.
    return func.dc_path_file_stem(sa.cast(path, sa.Text))


def path_file_ext(path):
    return func.dc_path_file_ext(path)


_SQLITE_FORWARDERS: dict[type, Callable[..., Any]] = {
    sql_path.parent: path_parent,
    sql_path.name: path_name,
    sql_path.file_stem: path_file_stem,
    sql_path.file_ext: path_file_ext,
    array.length: func.json_array_length,
    array.contains: func.json_array_contains,
    array.slice: func.json_array_slice,
    array.join: func.json_array_join,
    string.length: func.length,
    string.split: func.split,
    string.regexp_replace: func.regexp_replace,
    string.replace: func.replace,
    string.byte_hamming_distance: func.byte_hamming_distance,
    string.string_hash: func.string_hash,
    random.rand: func.random,
    aggregate.avg: func.avg,
    aggregate.group_concat: func.aggregate_strings,
    aggregate.collect: func.json_group_array,
    aggregate.xor_agg: func.xor_agg,
    numeric.bit_and: func.bitwise_and,
    numeric.bit_or: func.bitwise_or,
    numeric.bit_xor: func.bitwise_xor,
    numeric.bit_rshift: func.bitwise_rshift,
    numeric.bit_lshift: func.bitwise_lshift,
    numeric.int_hash_64: func.int_hash_64,
    numeric.bit_hamming_distance: func.bit_hamming_distance,
    sql_datetime.timestamp_diff: func.timestamp_diff,
}


def _compile_forwarded(element, compiler, **kwargs):
    target = _SQLITE_FORWARDERS[type(element)]
    return compiler.process(target(*element.clauses.clauses), **kwargs)


def compile_cast(element, compiler, **kwargs):
    if isinstance(element.type, DCDateTime):
        validate_datetime_cast_input_type(element.clause.type)
        return compiler.process(
            func.dt_cast(element.clause, type_=element.type),
            **kwargs,
        )
    if isinstance(element.type, sa.BINARY):
        return compiler.process(sa.cast(element.clause, sa.BLOB()), **kwargs)

    return compiler.visit_cast(element, **kwargs)


def compile_cosine_distance_ext(element, compiler, **kwargs):
    run_compiler_hook("cosine_distance")
    return f"distance_cosine_f32({compiler.process(element.clauses, **kwargs)})"


def compile_cosine_distance(element, compiler, **kwargs):
    run_compiler_hook("cosine_distance")
    return f"cosine_distance({compiler.process(element.clauses, **kwargs)})"


def compile_euclidean_distance_ext(element, compiler, **kwargs):
    run_compiler_hook("euclidean_distance")
    return (
        f"sqrt(distance_sqeuclidean_f32({compiler.process(element.clauses, **kwargs)}))"
    )


def compile_euclidean_distance(element, compiler, **kwargs):
    run_compiler_hook("euclidean_distance")
    return f"euclidean_distance({compiler.process(element.clauses, **kwargs)})"


def compile_dc_aggregate(element, compiler, **kwargs):
    clauses = element.clauses.clauses
    expr = getattr(func, f"dc_{element.name}")(*clauses)
    if isinstance(element, (aggregate.arg_max, aggregate.arg_min)) and clauses:
        val_type = getattr(clauses[0], "type", None)
        if isinstance(val_type, (Array, JSON)):
            fallback = "'[]'" if isinstance(val_type, Array) else "'{}'"
            expr = func.coalesce(expr, sa.literal_column(fallback))
    return compiler.process(expr, **kwargs)


def py_json_array_length(arr):
    return len(json.loads(arr))


def py_json_array_contains(arr, value, is_json):
    # a NULL array contains nothing; the search value itself may legitimately be None
    if arr is None:
        return None
    if is_json:
        value = json.loads(value)
    return value in json.loads(arr)


def py_json_array_get_element(val, idx):
    arr = json.loads(val)
    try:
        return arr[idx]
    except IndexError:
        return None


def py_json_array_slice(val, offset: int, length: int | None = None):
    arr = json.loads(val)
    try:
        return json.dumps(
            list(arr[offset : offset + length] if length is not None else arr[offset:]),
            ensure_ascii=False,
        )
    except IndexError:
        return None


def py_json_array_join(val, sep: str):
    return sep.join(json.loads(val))


_SQL_AGGREGATE_FUNCS = (
    aggregate.avg,
    aggregate.group_concat,
    aggregate.any_value,
    aggregate.collect,
    aggregate.xor_agg,
    aggregate.arg_max,
    aggregate.arg_min,
    aggregate.stddev_samp,
    aggregate.stddev_pop,
    aggregate.pass_at_k,
    aggregate.pass_hat_k,
    sa.sql.functions.count,
    sa.sql.functions.sum,
)
_SQL_AGGREGATE_NAMES = frozenset(
    {
        "aggregate_strings",
        "any_value",
        "arg_max",
        "arg_min",
        "avg",
        "collect",
        "count",
        "dc_arg_max",
        "dc_arg_min",
        "dc_pass_at_k",
        "dc_pass_hat_k",
        "dc_stddev_pop",
        "dc_stddev_samp",
        "group_concat",
        "json_group_array",
        "json_group_object",
        "pass_at_k",
        "pass_hat_k",
        "stddev_pop",
        "stddev_samp",
        "sum",
        "total",
        "xor_agg",
    }
)


def _has_sql_window(expr: Any) -> bool:
    return any(isinstance(node, sa.Over) for node in iterate(expr))


def _has_sql_aggregate(expr: Any) -> bool:
    for node in iterate(expr):
        if isinstance(node, _SQL_AGGREGATE_FUNCS):
            return True
        if isinstance(node, FunctionElement):
            name = (node.name or "").lower()
            if name in _SQL_AGGREGATE_NAMES or (
                name in {"min", "max"} and len(node.clauses.clauses) == 1
            ):
                return True
    return False


def compile_json_extract(element, compiler, **kwargs):
    col, path = element.clauses
    inline_col = _has_sql_window(col) or _has_sql_aggregate(col)
    if inline_col:
        # Evaluating windows or aggregates inside a 1-row correlated subquery
        # collapses partitions/groups (or binds aggregates to the inner SELECT);
        # inline the expression so SQLite evaluates it in the outer query.
        doc = col
    else:
        # A one-row correlated SELECT evaluates even a volatile input just once.
        source = sa.select(col.label("doc")).correlate_except().subquery()
        doc = source.c.doc
    kind = func.json_type(doc, path)
    value = func.json_extract(doc, path)
    if element.result_type is str:
        extracted = case((kind == "text", value))
    elif element.result_type is int:
        extracted = case(
            ((kind == "integer") & (func.typeof(value) == "integer"), value)
        )
    elif element.result_type is float:
        extracted = case((kind.in_(("integer", "real")), sa.cast(value, sa.Float)))
    else:
        extracted = case((kind.in_(("true", "false")), value))

    # SQLite evaluates CASE lazily, so invalid documents never reach JSON1.
    valid_expr = case((func.json_valid(doc), extracted))
    query = valid_expr if inline_col else sa.select(valid_expr).scalar_subquery()
    return compiler.process(query, **kwargs)


def compile_array_get_element(element, compiler, **kwargs):
    clauses = element.clauses.clauses
    if len(clauses) == 2:
        arr, idx = clauses
        split = arr.element if isinstance(arr, Label) else arr
        if isinstance(split, string.split) and len(split.clauses.clauses) in (2, 3):
            source, sep, *maxsplit = split.clauses.clauses
            fused = func.dc_split_element(
                source, sep, *maxsplit or [sa.literal_column("-1")], idx
            )
            return compiler.process(fused, **kwargs)
    return compiler.process(func.json_array_get_element(*clauses), **kwargs)


def compile_greatest(element, compiler, **kwargs):
    """
    Compiles a sql function for `greatest(*args)` taking 1 or more args

    Compiles to:
      - `max(arg1, arg2...)` for 2 or more args
      - `arg1` for 1 arg

    sqlite's max() is a simple function when it has 2 or more
    arguments but operates as an aggregate function if given only a
    single argument
    See https://www.sqlite.org/lang_corefunc.html#max_scalar
    """
    args = element.clauses.clauses
    nargs = len(args)
    if nargs < 1:
        raise TypeError(
            f"conditional.greatest requires at least 1 argument ({nargs} found)"
        )
    if nargs == 1:
        expr = args[0]
    else:
        expr = func.max(*args)
    return compiler.process(expr, **kwargs)


def compile_least(element, compiler, **kwargs):
    """
    Compiles a sql function for `least(*args)` taking 1 or more args

    Compiles to:
      - `min(arg1, arg2...)` for 2 or more args
      - `arg1` for 1 arg

    sqlite's min() is a simple function when it has 2 or more
    arguments but operates as an aggregate function if given only a
    single argument
    See https://www.sqlite.org/lang_corefunc.html#min_scalar
    """
    args = element.clauses.clauses
    nargs = len(args)
    if nargs < 1:
        raise TypeError(
            f"conditional.least requires at least 1 argument ({nargs} found)"
        )
    if nargs == 1:
        expr = args[0]
    else:
        expr = func.min(*args)
    return compiler.process(expr, **kwargs)


def compile_values(element, compiler, **kwargs):
    return base_values_compiler(lambda i: f"column{i}", element, compiler, **kwargs)


def compile_any_value(element, compiler, **kwargs):
    # use bare column to return any value from the group,
    # this is documented behavior for sqlite,
    # see https://www.sqlite.org/lang_select.html#bare_columns_in_an_aggregate_query
    return compiler.process(*element.clauses.clauses, **kwargs)


USEARCH_SQLITE_ENV = "DATACHAIN_USEARCH_SQLITE"
_USEARCH_SQLITE_PATH_CODE = """
import sys, warnings
sys.path[:] = {path!r}
warnings.simplefilter("ignore")
import usearch
print(usearch.sqlite_path())
"""


def usearch_sqlite_path() -> str | None:
    """Path of usearch's SQLite extension, or None if it is not available.

    Resolved in a subprocess to keep NumKong's RTLD_GLOBAL symbols out of the
    process running user model libraries. The result is passed to child
    processes in an env variable.
    """
    if (path := os.environ.get(USEARCH_SQLITE_ENV)) is None:
        path = os.environ[USEARCH_SQLITE_ENV] = _resolve_usearch_sqlite_path() or ""
    return path or None


def _resolve_usearch_sqlite_path() -> str | None:
    if (
        not sys.executable
        or getattr(sys, "frozen", False)
        or importlib.util.find_spec("usearch") is None
    ):
        return None
    try:
        result = subprocess.run(  # noqa: S603
            [
                sys.executable,
                "-c",
                _USEARCH_SQLITE_PATH_CODE.format(
                    path=[p for p in sys.path if isinstance(p, str)]
                ),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        logger.debug("Failed to locate usearch SQLite extension", exc_info=True)
        return None
    lines = result.stdout.strip().splitlines()
    return lines[-1].strip() if lines else None


def load_usearch_extension(conn: sqlite3.Connection) -> bool:
    # usearch is part of the vector optional dependencies
    # we use the extension's cosine and euclidean distance functions
    ext_path = usearch_sqlite_path()
    if ext_path is None:
        return False

    try:
        conn.enable_load_extension(True)
    except AttributeError:
        # sqlite3 module is not built with loadable extension support by default.
        return False

    try:
        conn.load_extension(ext_path)
    except sqlite3.OperationalError as exc:
        logger.debug("Failed to load usearch SQLite extension %s: %s", ext_path, exc)
        return False
    else:
        return True
    finally:
        conn.enable_load_extension(False)
