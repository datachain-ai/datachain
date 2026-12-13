from collections.abc import Mapping
from typing import Annotated, Dict, Literal  # noqa: UP035

import pytest

from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.sql.types import (
    JSON,
    Array,
    Binary,
    Boolean,
    Float,
    Int64,
    SQLType,
    String,
)
from tests.unit.lib.test_utils import MyModel


@pytest.mark.parametrize(
    "typ,expected",
    (
        (str, String),
        (String, String),
        (Literal["text"], String),
        (Literal[1, 2], Int64),
        (Literal[True], Boolean),
        (Literal[b"x"], Binary),
        (Literal["a", None], String),  # noqa: PYI061
        (str | Literal["a"], String),  # noqa: PYI051
        (str | Literal["a"] | None, String),  # noqa: PYI051
        (Annotated[Literal["a"], "doc"] | None, String),
        (dict[str, int], JSON),
        (Mapping[str, int], JSON),
        # a zero-argument mapping alias still needs a column
        (Dict, JSON),  # noqa: UP006
        (str | None, String),
        (dict | list[dict], JSON),
    ),
    ids=[
        "str",
        "String",
        "Literal",
        "Literal-int",
        "Literal-bool",
        "Literal-bytes",
        "Literal-with-None",
        "str-or-Literal",
        "str-or-Literal-or-None",
        "Annotated-Literal-or-None",
        "dict",
        "Mapping",
        "bare-typing-Dict",
        "optional-str",
        "dict-or-list-of-dict",
    ],
)
def test_python_to_sql_conversions(typ, expected):
    assert python_to_sql(typ) == expected


def test_list_of_tuples_matching_types():
    assert (
        python_to_sql(list[tuple[float, float]]).to_dict()
        == Array(Array(Float)).to_dict()
    )


def test_list_of_tuples_not_matching_types():
    assert (
        python_to_sql(list[tuple[float, String]]).to_dict()
        == Array(Array(JSON)).to_dict()
    )


def test_list_of_tuples_object():
    assert (
        python_to_sql(list[tuple[float, MyModel]]).to_dict()
        == Array(Array(JSON)).to_dict()
    )


def test_pep_604_union_syntax():
    from datachain.sql.types import Int64

    str_or_none = str | None
    int_or_none = int | None
    dict_or_list_dict = dict | list[dict]

    assert python_to_sql(str_or_none) == String
    assert python_to_sql(int_or_none) == Int64
    assert python_to_sql(dict_or_list_dict) == JSON

    str_literal_union = Literal["a", "b"]
    assert python_to_sql(str_literal_union) == String


def test_list_of_optional_literal_is_nullable_element():
    from datachain.lib.signal_schema import SignalSchema

    sql_type = python_to_sql(list[Literal["a", "b"] | None])
    assert sql_type.to_dict() == Array(SQLType.as_nullable(String)).to_dict()
    lit_none_list = python_to_sql(list[Literal["a", None]])  # noqa: PYI061
    assert lit_none_list.to_dict() == Array(SQLType.as_nullable(String)).to_dict()

    # Numeric literal unions, list[Literal union], bare list, nested Literal[None].
    assert python_to_sql(Literal[1] | Literal[2]) == Int64  # noqa: PYI030
    assert (
        python_to_sql(list[Literal[1] | Literal[2]]).to_dict()  # noqa: PYI030
        == Array(Int64).to_dict()
    )
    assert SignalSchema({"items": list}).is_nullable_column("items", list) is False
    lit_union = str | Literal["pending", None]  # noqa: PYI051, PYI061
    assert SignalSchema({"s": lit_union}).is_nullable_column("s", lit_union) is True
    assert (
        SignalSchema({"x": Literal[1]}).hash()
        != SignalSchema({"x": Literal["1"]}).hash()
    )
    assert (
        SignalSchema({"x": Literal[1, None] | None}).serialize()["x"]  # noqa: PYI061
        == "Optional[int]"
    )


def test_literal_enum_mixed_and_scalar_annotation_edges():
    from enum import Enum

    from datachain.lib.convert.python_to_sql import (
        is_nullable_scalar_sql_type,
        is_scalar_sql_annotation,
    )
    from datachain.lib.signal_schema import SignalSchema

    class _IntEnum(Enum):
        A = 1
        B = 2

    class _MixedEnum(Enum):
        A = 1
        B = "two"

    assert python_to_sql(Literal[_IntEnum.A, _IntEnum.B]) == Int64
    assert python_to_sql(Literal[_MixedEnum.A, _MixedEnum.B]) == String
    assert python_to_sql(Literal[None]) == String  # noqa: PYI061
    assert python_to_sql(Literal[1, "a"]) == String

    serialized = SignalSchema(
        {
            "e_int": Literal[_IntEnum.A],
            "e_mix": Literal[_MixedEnum.A, _MixedEnum.B],
            "b": Literal[True],
            "raw": Literal[b"x"],
        }
    ).serialize()
    assert serialized == {
        "e_int": "int",
        "e_mix": "Literal",
        "b": "bool",
        "raw": "bytes",
    }
    assert is_nullable_scalar_sql_type("not-a-sql-type") is False
    assert is_scalar_sql_annotation(object) is False
