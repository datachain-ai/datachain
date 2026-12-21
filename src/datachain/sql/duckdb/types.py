from datetime import datetime
from typing import Any

import sqlalchemy as sa
from sqlalchemy import types
from sqlalchemy.ext.compiler import compiles

from datachain.sql.types import DBDefaults, TypeConverter, TypeDefaults


def _udt(name: str, spec: str, py_type: type) -> type[types.UserDefinedType]:
    return type(
        name,
        (types.UserDefinedType,),
        {
            "cache_ok": True,
            "python_type": property(lambda self: py_type),
            "get_col_spec": lambda self, **kw: spec,
        },
    )


_UInt32 = _udt("_UInt32", "UINTEGER", int)
_UInt64 = _udt("_UInt64", "UBIGINT", int)
_DuckDBDateTime = _udt("_DuckDBDateTime", "TIMESTAMPTZ", datetime)
_DuckDBBinary = _udt("_DuckDBBinary", "BLOB", bytes)
_DuckDBJSON = _udt("_DuckDBJSON", "VARCHAR", dict)


class _DuckDBArray(types.UserDefinedType):
    cache_ok = True
    python_type = property(lambda self: list)

    def __init__(self, item_type: Any) -> None:
        self.item_type = item_type() if isinstance(item_type, type) else item_type

    def get_col_spec(self, **kw: Any) -> str:
        return "VARCHAR[]"


@compiles(_DuckDBArray, "duckdb")
def _compile_duckdb_array(type_: _DuckDBArray, compiler: Any, **kw: Any) -> str:
    return f"{compiler.process(type_.item_type, **kw)}[]"


class DuckDBTypeConverter(TypeConverter):
    string: Any = staticmethod(types.VARCHAR)
    boolean: Any = staticmethod(types.BOOLEAN)
    int: Any = staticmethod(types.BIGINT)
    int32: Any = staticmethod(types.INTEGER)
    uint32: Any = staticmethod(_UInt32)
    int64: Any = int
    uint64: Any = staticmethod(_UInt64)
    float: Any = staticmethod(types.DOUBLE_PRECISION)
    float32: Any = staticmethod(types.REAL)
    float64: Any = float
    array: Any = staticmethod(_DuckDBArray)
    json: Any = staticmethod(_DuckDBJSON)
    datetime: Any = staticmethod(_DuckDBDateTime)
    binary: Any = staticmethod(_DuckDBBinary)


class DuckDBTypeDefaults(TypeDefaults):
    pass


class DuckDBDBDefaults(DBDefaults):
    boolean: Any = staticmethod(lambda: sa.text("FALSE"))
    float: Any = staticmethod(lambda: sa.text("CAST('nan' AS DOUBLE)"))
    array: Any = staticmethod(lambda: sa.text("[]"))
    json: Any = staticmethod(lambda: sa.text("'{}'"))
    datetime: Any = staticmethod(
        lambda: sa.text("TIMESTAMPTZ '1970-01-01 00:00:00+00'")
    )
    binary: Any = staticmethod(lambda: sa.text("from_hex('')"))
