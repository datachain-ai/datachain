import inspect
from datetime import datetime
from enum import Enum
from types import UnionType
from typing import Annotated, Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel
from typing_extensions import Literal as LiteralEx

import datachain.sql  # noqa: F401
from datachain.lib.data_model import (
    NULLABLE_SCALARS,
    is_mapping_annotation,
    is_sequence_annotation,
    unwrap_optional,
)
from datachain.lib.model_store import ModelStore
from datachain.sql.types import (
    JSON,
    Array,
    Binary,
    Boolean,
    DateTime,
    Float,
    Int64,
    SQLType,
    String,
)

PYTHON_TO_SQL = {
    int: Int64,
    str: String,
    Literal: String,
    LiteralEx: String,
    Enum: String,
    float: Float,
    bool: Boolean,
    datetime: DateTime,  # Note, list of datetime is not supported yet
    bytes: Binary,  # Note, list of bytes is not supported yet
    list: Array,
    dict: JSON,
}


_LITERAL_VALUE_TYPES: dict[type, type[SQLType]] = {
    bool: Boolean,
    int: Int64,
    str: String,
    bytes: Binary,
}


def _strip_annotated(anno: Any) -> Any:
    while get_origin(anno) is Annotated:
        anno = get_args(anno)[0]
    return anno


def _literal_to_sql(args: tuple[Any, ...]) -> type[SQLType]:
    non_none = [arg for arg in args if arg is not None]
    if not non_none:
        return String
    types = {type(arg) for arg in non_none}
    if len(types) != 1:
        return String
    lit_type = next(iter(types))
    if lit_type in _LITERAL_VALUE_TYPES:
        return _LITERAL_VALUE_TYPES[lit_type]
    if issubclass(lit_type, Enum):
        val_types = {type(arg.value) for arg in non_none}
        if len(val_types) == 1:
            return _LITERAL_VALUE_TYPES.get(next(iter(val_types)), String)
        return String
    return String


def _scalar_or_literal_sql(arg: Any) -> type[SQLType] | None:
    arg = _strip_annotated(arg)
    if arg in _LITERAL_VALUE_TYPES:
        return _LITERAL_VALUE_TYPES[arg]
    if get_origin(arg) in (Literal, LiteralEx):
        return _literal_to_sql(get_args(arg))
    return None


def _contains_literal_none(anno: Any) -> bool:
    anno = _strip_annotated(anno)
    orig = get_origin(anno)
    if orig in (Literal, LiteralEx):
        return None in get_args(anno)
    if orig in (Union, UnionType):
        return any(_contains_literal_none(a) for a in get_args(anno))
    return False


def unwrap_nullable_annotation(anno: Any) -> tuple[Any, bool]:
    """Unwrap ``Optional[...]`` / ``Annotated[Optional[...], ...]`` and detect
    ``None`` inside ``Literal[..., None]`` without altering ``Literal`` args."""
    inner, is_optional = unwrap_optional(_strip_annotated(anno))
    inner = _strip_annotated(inner)
    if not is_optional:
        is_optional = _contains_literal_none(inner)
    return inner, is_optional


def is_nullable_scalar_sql_type(sql_type: Any) -> bool:
    """Whether ``sql_type`` is a scalar ``SQLType`` whose Python base is in
    ``NULLABLE_SCALARS``."""
    py_type: Any
    if isinstance(sql_type, SQLType):
        py_type = sql_type.python_type
    elif inspect.isclass(sql_type) and issubclass(sql_type, SQLType):
        py_type = getattr(sql_type, "_python", None)
    else:
        return False
    return py_type in NULLABLE_SCALARS


def is_scalar_sql_annotation(anno: Any) -> bool:
    """Whether ``anno`` (unwrapping Optional/Annotated) maps to a nullable scalar
    ``SQLType`` (``int``, ``float``, ``str``, ``bool``, ``bytes``, ``datetime``)."""
    inner, _ = unwrap_nullable_annotation(anno)
    if inner in NULLABLE_SCALARS:
        return True
    try:
        sql_type = python_to_sql(inner)
    except TypeError:
        return False
    return is_nullable_scalar_sql_type(sql_type)


def python_to_sql(typ):  # noqa: PLR0911
    if inspect.isclass(typ):
        if issubclass(typ, SQLType):
            return typ
        if issubclass(typ, Enum):
            return str

    res = PYTHON_TO_SQL.get(typ)
    if res:
        return res

    orig = get_origin(typ)

    if orig in (Literal, LiteralEx):
        return _literal_to_sql(get_args(typ))

    args = get_args(typ)
    if is_sequence_annotation(typ):
        return _list_to_array(typ, args)

    if orig is Annotated:
        # Ignoring annotations
        return python_to_sql(args[0])

    if is_mapping_annotation(typ):
        return JSON

    if orig in (Union, UnionType):
        non_none_arg, is_opt = unwrap_optional(typ)
        if is_opt:
            return python_to_sql(non_none_arg)

        arm_sql = [_scalar_or_literal_sql(arg) for arg in args]
        if arm_sql and arm_sql[0] is not None and len(set(arm_sql)) == 1:
            return arm_sql[0]

        if _is_json_inside_union(orig, args):
            return JSON

    raise TypeError(f"Cannot recognize type {typ}")


def _list_to_array(typ, args):
    if args is None:
        raise TypeError(f"Cannot resolve type '{typ}' for flattening features")
    args0 = args[0]
    if ModelStore.is_pydantic(args0):
        return Array(JSON())

    # a multi-arm Union element without a uniform scalar SQL type -> store as JSON
    # (Optional[scalar] or homogeneous Literal unions stay an Array)
    if get_origin(args0) in (Union, UnionType):
        non_none = [a for a in get_args(args0) if a is not type(None)]
        if len(non_none) > 1:
            arm_sql = [_scalar_or_literal_sql(a) for a in non_none]
            if not (arm_sql[0] is not None and len(set(arm_sql)) == 1):
                return JSON()

    list_type = list_of_args_to_type(args)
    # Optional[scalar] elements map to a nullable Array element so None survives
    # (ClickHouse: Array(Nullable(T))).
    _, is_optional = unwrap_nullable_annotation(args0)
    if is_optional and is_nullable_scalar_sql_type(list_type):
        list_type = SQLType.as_nullable(list_type)
    return Array(list_type)


def list_of_args_to_type(args) -> SQLType:
    first_type = python_to_sql(args[0])
    for next_arg in args[1:]:
        try:
            next_type = python_to_sql(next_arg)
            if next_type != first_type:
                return JSON()
        except TypeError:
            return JSON()
    return first_type


def _is_json_inside_union(orig, args) -> bool:
    if orig in (Union, UnionType) and len(args) >= 2:
        # List in JSON: Union[dict, list[dict]]
        args_no_nones = [arg for arg in args if arg != type(None)]  # noqa: E721
        if len(args_no_nones) == 2:
            args_no_dicts = [arg for arg in args_no_nones if arg is not dict]
            if len(args_no_dicts) == 1 and get_origin(args_no_dicts[0]) is list:
                arg = get_args(args_no_dicts[0])
                if len(arg) == 1 and arg[0] is dict:
                    return True

        # List of objects: Union[MyClass, OtherClass]
        if any(inspect.isclass(arg) and issubclass(arg, BaseModel) for arg in args):
            return True
    return False
