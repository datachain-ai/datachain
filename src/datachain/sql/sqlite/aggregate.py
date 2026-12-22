import functools
import json
import math
from typing import Any

import sqlalchemy as sa
from sqlalchemy import func
from sqlalchemy.exc import CompileError
from sqlalchemy.ext.compiler import compiles

from datachain.sql.functions import aggregate
from datachain.sql.functions import json as sql_json
from datachain.sql.types import JSON, Array

_MIN_INT64 = -(1 << 63)
_MAX_INT64 = (1 << 63) - 1
_STDDEV_BIG_THRESHOLD = 1e150
_STDDEV_SMALL_THRESHOLD = 1e-150
_STDDEV_BIG_SCALE = 2.0**768
_STDDEV_SMALL_SCALE = 2.0**-768

_JSON_RESULT_KINDS = {
    str: "str",
    int: "int",
    float: "float",
    bool: "bool",
}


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


class _SqliteStddev:
    """Single-pass O(1)-memory Welford standard deviation aggregate."""

    _ddof: int

    def __init__(self) -> None:
        self.count = 0
        self.mean = self.m2 = 0.0
        self.scale = 1.0
        self.shift: int | float | None = None
        self.has_non_finite = False

    def _rescale(self, new_scale: float) -> None:
        ratio = self.scale / new_scale
        self.mean *= ratio
        self.m2 = (self.m2 * ratio) * ratio
        self.scale = new_scale

    def _drop_shift(self) -> None:
        if self.shift is not None:
            self.mean += float(self.shift) / self.scale
            self.shift = None

    def _shifted_value(self, value: Any, fval: float, is_int: bool) -> float:
        if abs(fval) > _STDDEV_BIG_THRESHOLD:
            if self.scale != _STDDEV_BIG_SCALE:
                self._rescale(_STDDEV_BIG_SCALE)
            self._drop_shift()
            return fval
        if self.count == 0:
            self.shift = value if is_int else fval
        if self.shift is not None:
            x = (
                float(value - self.shift)
                if is_int and isinstance(self.shift, int)
                else fval - float(self.shift)
            )
            if math.isfinite(x):
                return x
            self._rescale(_STDDEV_BIG_SCALE)
            self._drop_shift()
        return fval

    def step(self, value: Any) -> None:
        if value is None or self.has_non_finite:
            return
        is_int = isinstance(value, int) and not isinstance(value, bool)
        fval = float(value)
        if not math.isfinite(fval):
            self.has_non_finite = True
            return
        x = self._shifted_value(value, fval, is_int)
        ax = abs(x)
        if (
            self.scale == 1.0
            and self.mean == 0.0
            and self.m2 == 0.0
            and 0.0 < ax < _STDDEV_SMALL_THRESHOLD
        ):
            self.scale = _STDDEV_SMALL_SCALE
        elif self.scale == _STDDEV_SMALL_SCALE and ax >= _STDDEV_SMALL_THRESHOLD:
            self._rescale(1.0)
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


def _reject_json_constant(_value: str) -> Any:
    raise ValueError("Non-standard JSON constant")


@functools.lru_cache(maxsize=512)
def _cached_path_parts(path: str) -> tuple[str | int, ...]:
    return sql_json.parse_path(path)[1]


def _first_key_dict(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Keep the first duplicate JSON object key (matches SQLite/ClickHouse)."""
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k not in out:
            out[k] = v
    return out


def _valid_utf8_str(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    try:
        val.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return val


class _OversizedJsonInt:
    """Placeholder for JSON integers wider than int64 to avoid int_max_str_digits."""

    __slots__ = ("raw",)

    def __init__(self, raw: str) -> None:
        self.raw = raw


def _parse_json_int(s: str) -> int | _OversizedJsonInt:
    # Signed int64 fits in at most 20 characters (19 digits + optional '-').
    return _OversizedJsonInt(s) if len(s) > 20 else int(s)


def _coerce_json_float(cur: Any) -> float | None:
    if isinstance(cur, _OversizedJsonInt):
        try:
            val = float(cur.raw)
        except ValueError:
            return None
        return val if math.isfinite(val) else None
    if isinstance(cur, bool) or not isinstance(cur, (int, float)):
        return None
    try:
        val = float(cur)
    except OverflowError:
        return None
    return val if math.isfinite(val) else None


def _coerce_json_scalar(cur: Any, kind: str) -> Any:
    if kind == "str":
        return _valid_utf8_str(cur)
    if kind == "bool":
        return cur if isinstance(cur, bool) else None
    if kind == "int":
        return (
            cur
            if isinstance(cur, int)
            and not isinstance(cur, bool)
            and _MIN_INT64 <= cur <= _MAX_INT64
            else None
        )
    if kind == "float":
        return _coerce_json_float(cur)
    return None


def sqlite_json_extract(doc: Any, path: str, kind: str) -> Any:
    """Extract a strictly typed scalar from a JSON text document."""
    if not isinstance(doc, str):
        return None
    try:
        cur = json.loads(
            doc,
            parse_constant=_reject_json_constant,
            parse_int=_parse_json_int,
            object_pairs_hook=_first_key_dict,
        )
    except (ValueError, RecursionError):
        return None
    for part in _cached_path_parts(path):
        if isinstance(part, int):
            if not isinstance(cur, list) or not (0 <= part < len(cur)):
                return None
            cur = cur[part]
        else:
            if not isinstance(cur, dict) or part not in cur:
                return None
            cur = cur[part]
    return _coerce_json_scalar(cur, kind)


def _compile_dc_aggregate(element: Any, compiler: Any, **kwargs: Any) -> str:
    clauses = element.clauses.clauses
    expr = getattr(func, f"dc_{element.name}")(*clauses)
    if isinstance(element, (aggregate.arg_max, aggregate.arg_min)) and clauses:
        val_type = getattr(clauses[0], "type", None)
        if isinstance(val_type, (Array, JSON)):
            fallback = "'[]'" if isinstance(val_type, Array) else "'{}'"
            expr = func.coalesce(expr, sa.literal_column(fallback))
    return compiler.process(expr, **kwargs)


def _compile_json_extract(
    element: sql_json.json_extract, compiler: Any, **kwargs: Any
) -> str:
    kind = _JSON_RESULT_KINDS.get(element.result_type)
    if kind is None:
        raise CompileError(
            f"Unsupported json_extract result_type: {element.result_type!r}"
        )
    col, path = element.clauses.clauses
    return compiler.process(
        func.dc_json_extract(col, path, sa.literal(kind)),
        **kwargs,
    )


def register_sqlite_aggregates_and_json(conn: Any) -> None:
    conn.create_aggregate("dc_arg_max", 2, SqliteArgMax)
    conn.create_aggregate("dc_arg_max", 3, SqliteArgMax)
    conn.create_aggregate("dc_arg_min", 2, SqliteArgMin)
    conn.create_aggregate("dc_arg_min", 3, SqliteArgMin)
    conn.create_aggregate("dc_stddev_samp", 1, SqliteStddevSamp)
    conn.create_aggregate("dc_stddev_pop", 1, SqliteStddevPop)
    conn.create_function("dc_json_extract", 3, sqlite_json_extract, deterministic=True)


def _compile_any_value_if_sqlite(element: Any, compiler: Any, **kwargs: Any) -> str:
    val, cond = element.clauses.clauses
    expr: Any = func.max(sa.case((cond, val), else_=sa.null()))
    val_type = getattr(val, "type", None)
    if isinstance(val_type, (Array, JSON)):
        fallback = "'[]'" if isinstance(val_type, Array) else "'{}'"
        expr = func.coalesce(expr, sa.literal_column(fallback))
    return compiler.process(expr, **kwargs)


def register_sqlite_compilers() -> None:
    for agg in (
        aggregate.arg_max,
        aggregate.arg_min,
        aggregate.stddev_samp,
        aggregate.stddev_pop,
    ):
        compiles(agg, "sqlite")(_compile_dc_aggregate)
    compiles(aggregate.any_value_if, "sqlite")(_compile_any_value_if_sqlite)
    compiles(sql_json.json_extract, "sqlite")(_compile_json_extract)
