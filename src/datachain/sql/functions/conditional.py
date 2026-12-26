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


class NanToNull(FunctionElement):
    """Dialect-portable NaN-to-NULL helper (identity on SQLite)."""

    name = "nan_to_null"
    type = Float()
    inherit_cache = True


@compiles(NanToNull)
def _compile_nan_to_null(element, compiler, **kwargs):
    (col,) = element.clauses
    return compiler.process(
        sql_case((col != col, sql_null()), else_=col),  # noqa: PLR0124
        **kwargs,
    )


@compiles(NanToNull, "sqlite")
def _compile_nan_to_null_sqlite(element, compiler, **kwargs):
    (col,) = element.clauses
    return compiler.process(col, **kwargs)
