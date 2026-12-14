import re
from typing import Any

import sqlalchemy as sa
from sqlalchemy.exc import CompileError
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql.functions import FunctionElement

from datachain.sql.types import Boolean, Float, Int64, SQLType, String
from datachain.sql.utils import compiler_not_implemented

_PATH_STEP = re.compile(
    r'\.(?:([A-Za-z_][A-Za-z_0-9]*)|"([^"\\\x00-\x1f]*)")|\[(0|[1-9][0-9]*)\]'
)

# Largest 0-based index whose 1-based ClickHouse index fits in signed Int64.
_CH_MAX_ARRAY_INDEX = 2**63 - 2
_CH_NULL_TYPES = {
    str: "Nullable(String)",
    int: "Nullable(Int64)",
    float: "Nullable(Float64)",
    bool: "Nullable(Bool)",
}
_SQL_TYPES: dict[type, type[SQLType]] = {
    str: String,
    int: Int64,
    float: Float,
    bool: Boolean,
}


ParsedPath = tuple[str, tuple[str | int, ...]]


def parse_path(path: str) -> ParsedPath:
    """Return the SQLite path and its key / zero-based index components."""
    if not isinstance(path, str) or not path:
        raise ValueError(f"Invalid JSON path: {path!r}")
    normalized = path if path.startswith("$") else f"$.{path}"
    parts: list[str | int] = []
    pos = 1
    while pos < len(normalized):
        match = _PATH_STEP.match(normalized, pos)
        if match is None:
            raise ValueError(f"Invalid JSON path: {path!r}")
        key, quoted, index = match.groups()
        parts.append(int(index) if index is not None else (key or quoted))
        pos = match.end()
    return normalized, tuple(parts)


class json_extract(FunctionElement):  # noqa: N801
    """Typed extraction with path components available to dialect compilers."""

    name = "json_extract"
    # The path components and result type both affect dialect-specific SQL.
    inherit_cache = False

    def __init__(self, col, path: ParsedPath, result_type: type):
        normalized, self.path_parts = path
        super().__init__(col, normalized)
        self.result_type = result_type
        if (sql_type := _SQL_TYPES.get(result_type)) is not None:
            self.type = sql_type()


compiler_not_implemented(json_extract)


def _compile_ch_path_args(
    parts: tuple[str | int, ...], compiler: Any, **kw: Any
) -> str:
    if not parts:
        return ""
    rendered = [
        str(part + 1)
        if isinstance(part, int)
        else compiler.process(sa.literal(part), **kw)
        for part in parts
    ]
    return ", " + ", ".join(rendered)


@compiles(json_extract, "clickhouse")
def compile_json_extract_clickhouse(
    element: json_extract, compiler: Any, **kwargs: Any
) -> str:
    ch_null_type = _CH_NULL_TYPES.get(element.result_type)
    if ch_null_type is None:
        raise CompileError(
            f"Unsupported json_extract result_type: {element.result_type!r}"
        )
    null_sql = f"CAST(NULL AS {ch_null_type})"
    col = element.clauses.clauses[0]
    kw = {**kwargs, "within_columns_clause": False}
    col_sql = compiler.process(col, **kw)
    doc = "_dc_json"
    if any(
        isinstance(part, int) and part > _CH_MAX_ARRAY_INDEX
        for part in element.path_parts
    ):
        # Preserve col_sql so aggregate cardinality (e.g. json_extract(max(doc), ...))
        # is not lost when an out-of-range array index always yields NULL.
        return f"arrayMap({doc} -> {null_sql}, [ifNull({col_sql}, '')])[1]"

    def path_sql(parts: tuple[str | int, ...] = element.path_parts) -> str:
        return _compile_ch_path_args(parts, compiler, **kw)

    # ClickHouse JSON* treats integer indices on Objects as field positions;
    # guard every array step by asserting its parent container is an Array.
    guards = [f"isValidJSON({doc})"]
    for i, part in enumerate(element.path_parts):
        if isinstance(part, int):
            prefix = path_sql(element.path_parts[:i])
            guards.append(f"JSONType({doc}{prefix}) = 'Array'")

    if element.result_type is str:
        guards.append(f"JSONType({doc}{path_sql()}) = 'String'")
        body = f"JSONExtractString({doc}{path_sql()})"
    elif element.result_type is int:
        guards.append(f"JSONType({doc}{path_sql()}) = 'Int64'")
        body = f"JSONExtractInt({doc}{path_sql()})"
    elif element.result_type is float:
        guards.append(f"JSONType({doc}{path_sql()}) IN ('Int64', 'UInt64', 'Double')")
        body = f"JSONExtractFloat({doc}{path_sql()})"
    else:
        guards.append(f"JSONType({doc}{path_sql()}) = 'Bool'")
        body = f"CAST(JSONExtractBool({doc}{path_sql()}) AS Bool)"

    cond = " AND ".join(guards)
    # Evaluate col once via arrayMap, collapsing NULL to '' (already invalid JSON).
    return (
        f"arrayMap({doc} -> if({cond}, {body}, {null_sql}), [ifNull({col_sql}, '')])[1]"
    )
