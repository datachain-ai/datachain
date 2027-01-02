from sqlalchemy import case as sql_case
from sqlalchemy import null as sql_null
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql.expression import FunctionElement
from sqlalchemy.sql.functions import ReturnTypeFromArgs

from datachain.sql.types import Binary, Float


class greatest(ReturnTypeFromArgs):  # noqa: N801
    inherit_cache = True


class least(ReturnTypeFromArgs):  # noqa: N801
    inherit_cache = True


class BinaryLiteral(FunctionElement):
    """Dialect-portable binary literal (``X'...'`` default, ``unhex`` on ClickHouse)."""

    name = "binary_literal"
    type = Binary()
    inherit_cache = False

    def __init__(self, value: bytes) -> None:
        self.hex_value = bytes(value).hex()
        super().__init__()


@compiles(BinaryLiteral)
def _compile_binary_literal_default(element, compiler, **kwargs):
    return f"X'{element.hex_value}'"


@compiles(BinaryLiteral, "clickhouse")
def _compile_binary_literal_clickhouse(element, compiler, **kwargs):
    return f"unhex('{element.hex_value}')"


@compiles(BinaryLiteral, "duckdb")
def _compile_binary_literal_duckdb(element, compiler, **kwargs):
    return f"from_hex('{element.hex_value}')"


class NanToNull(FunctionElement):
    """Dialect-portable NaN-to-NULL helper."""

    name = "nan_to_null"
    type = Float()
    inherit_cache = True


@compiles(NanToNull)
def _compile_nan_to_null(element, compiler, **kwargs):
    (col,) = element.clauses
    dialect_name = getattr(compiler.dialect, "name", "unknown")
    if dialect_name in ("clickhouse", "default"):
        return compiler.process(
            sql_case((col != col, sql_null()), else_=col),  # noqa: PLR0124
            **kwargs,
        )
    raise NotImplementedError(
        f"Compiler not implemented for {element.name} with dialect {dialect_name!r}"
    )


@compiles(NanToNull, "duckdb")
def _compile_nan_to_null_duckdb(element, compiler, **kwargs):
    (col,) = element.clauses
    col_sql = compiler.process(col, **{**kwargs, "within_columns_clause": False})
    return f"CASE WHEN isnan({col_sql}) THEN NULL ELSE {col_sql} END"
