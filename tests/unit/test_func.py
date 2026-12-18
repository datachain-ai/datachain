from datetime import datetime
from enum import Enum

import pytest
from sqlalchemy import Label

import datachain as dc
from datachain import func
from datachain.func import (
    and_,
    bit_hamming_distance,
    byte_hamming_distance,
    case,
    ifelse,
    int_hash_64,
    isnone,
    literal,
    not_,
    or_,
)
from datachain.func.array import contains
from datachain.func.random import rand
from datachain.func.string import length as strlen
from datachain.lib.signal_schema import SignalResolvingError, SignalSchema
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.sql.sqlite.base import (
    sqlite_bit_hamming_distance,
    sqlite_byte_hamming_distance,
    sqlite_int_hash_64,
)
from datachain.sql.types import Float, SQLType
from tests.utils import skip_if_not_sqlite


@pytest.fixture()
def chain():
    return dc.read_values(
        num=list(range(1, 6)),
        val=["x" * i for i in range(1, 6)],
    )


def test_db_cols():
    rnd = rand()
    assert rnd._db_cols == []
    assert rnd._result_type_from_db_cols(SignalSchema({})) is None


def test_label():
    rnd = rand()
    assert rnd.col_label is None
    assert rnd.label("test2") == "test2"

    f = rnd.label("test")
    assert f.col_label == "test"
    assert f.label("test2") == "test2"


def test_col_name():
    rnd = rand()
    assert rnd.get_col_name() == "rand"
    assert rnd.label("test").get_col_name() == "test"
    assert rnd.get_col_name("test2") == "test2"


def test_result_type():
    rnd = rand()
    assert rnd.get_result_type() is int
    assert rnd.get_result_type(SignalSchema({})) is int


@pytest.mark.parametrize(
    "target_type",
    [int, float, str, bool, bytes, datetime],
)
def test_cast_result_type(target_type):
    result = func.cast("num", target_type)
    assert result.get_result_type(SignalSchema({"num": str})) == target_type


def test_cast_invalid_target_type():
    class Unsupported:
        pass

    with pytest.raises(TypeError, match="supports target types"):
        func.cast("num", Unsupported)


def test_cast_invalid_target_enum_type():
    class UnsupportedEnum(Enum):
        ONE = "one"

    with pytest.raises(TypeError, match="supports target types"):
        func.cast("num", UnsupportedEnum)


@pytest.mark.parametrize("target_type", [list, dict, list[int], dict[str, int]])
def test_cast_invalid_container_target_type(target_type):
    with pytest.raises(TypeError, match="supports target types"):
        func.cast("num", target_type)


def test_cast_invalid_source_value():
    with pytest.raises(
        DataChainParamsError,
        match="expects its first argument to be a dataset column or expression",
    ):
        func.cast({"num": 1}, str)  # type: ignore[arg-type]


def test_get_column():
    rnd = rand()
    col = rnd.get_column(SignalSchema({}))
    assert isinstance(col, Label)
    assert col.name == "rand"


def test_get_column_preserves_label_for_window_function():
    window = func.window(partition_by=dc.Column("grp"), order_by=dc.Column("num"))

    col = (
        func.row_number()
        .over(window)
        .label("row_num")
        .get_column(SignalSchema({"grp": int, "num": int}))
    )

    assert isinstance(col, Label)
    assert col.name == "row_num"


def test_cast_get_column_raises_without_schema_for_string_source():
    with pytest.raises(
        DataChainColumnError,
        match="Error for column ts: A dataset context is required to infer column type",
    ):
        func.cast("ts", str).get_column()


def test_get_result_type_raises_without_schema_for_column_func():
    with pytest.raises(
        DataChainColumnError,
        match=(
            r"Error for column sum\(\): "
            r"A dataset context is required to infer result type"
        ),
    ):
        func.sum("num").get_result_type()


def test_get_result_type_raises_with_empty_schema_for_column_func():
    with pytest.raises(SignalResolvingError, match=r"'num'.*is not found"):
        func.sum("num").get_result_type(SignalSchema({}))


def test_get_column_disallow_complex_object_in_sql_funcs():
    class Rec(dc.DataModel):
        i: int

    schema = SignalSchema({"rec": Rec})

    with pytest.raises(DataChainParamsError, match="doesn't support complex object"):
        func.min("rec").get_column(schema)

    with pytest.raises(DataChainParamsError, match="doesn't support complex object"):
        func.collect("rec").get_column(schema)


def test_add():
    rnd1, rnd2 = rand(), rand()

    f = rnd1 + 1
    assert str(f) == "add()"
    assert f.cols == [rnd1]
    assert f.args == []

    f = 1 + rnd2
    assert str(f) == "add()"
    assert f.cols == [rnd2]
    assert f.args == []

    f = rnd1 + rnd2
    assert str(f) == "add()"
    assert f.cols == [rnd1, rnd2]
    assert f.args == []


def test_add_mutate(chain):
    res = chain.mutate(test=strlen("val") + 1).order_by("num").to_values("test")
    assert res == [2, 3, 4, 5, 6]

    res = chain.mutate(test=1 + strlen("val")).order_by("num").to_values("test")
    assert res == [2, 3, 4, 5, 6]

    res = (
        chain.mutate(test=strlen("val") + strlen("val"))
        .order_by("num")
        .to_values("test")
    )
    assert res == [2, 4, 6, 8, 10]


def test_sub():
    rnd1, rnd2 = rand(), rand()

    f = rnd1 - 1
    assert str(f) == "sub()"
    assert f.cols == [rnd1]
    assert f.args == []

    f = 1 - rnd2
    assert str(f) == "sub()"
    assert f.cols == [rnd2]
    assert f.args == []

    f = rnd1 - rnd2
    assert str(f) == "sub()"
    assert f.cols == [rnd1, rnd2]
    assert f.args == []


def test_sub_mutate(chain):
    res = chain.mutate(test=strlen("val") - 1).order_by("num").to_values("test")
    assert res == [0, 1, 2, 3, 4]

    res = chain.mutate(test=5 - strlen("val")).order_by("num").to_values("test")
    assert res == [4, 3, 2, 1, 0]

    res = (
        chain.mutate(test=strlen("val") - strlen("val"))
        .order_by("num")
        .to_values("test")
    )
    assert res == [0, 0, 0, 0, 0]


def test_mul():
    rnd1, rnd2 = rand(), rand()

    f = rnd1 * 2
    assert str(f) == "mul()"
    assert f.cols == [rnd1]
    assert f.args == []

    f = 2 * rnd2
    assert str(f) == "mul()"
    assert f.cols == [rnd2]
    assert f.args == []

    f = rnd1 * rnd2
    assert str(f) == "mul()"
    assert f.cols == [rnd1, rnd2]
    assert f.args == []


def test_mul_mutate(chain):
    res = chain.mutate(test=strlen("val") * 2).order_by("num").to_values("test")
    assert res == [2, 4, 6, 8, 10]

    res = chain.mutate(test=3 * strlen("val")).order_by("num").to_values("test")
    assert res == [3, 6, 9, 12, 15]

    res = (
        chain.mutate(test=strlen("val") * strlen("val"))
        .order_by("num")
        .to_values("test")
    )
    assert res == [1, 4, 9, 16, 25]


def test_truediv():
    rnd1, rnd2 = rand(), rand()

    f = rnd1 / 2
    assert str(f) == "div()"
    assert f.cols == [rnd1]
    assert f.args == []

    f = 1 / rnd2
    assert str(f) == "div()"
    assert f.cols == [rnd2]
    assert f.args == []

    f = rnd1 / rnd2
    assert str(f) == "div()"
    assert f.cols == [rnd1, rnd2]
    assert f.args == []


def test_truediv_mutate(chain):
    res = chain.mutate(test=strlen("val") / 2).order_by("num").to_values("test")
    assert res == [0.5, 1.0, 1.5, 2.0, 2.5]

    res = chain.mutate(test=10 / strlen("val")).order_by("num").to_values("test")
    assert res == [10.0, 5.0, 10 / 3, 2.5, 2.0]

    res = (
        chain.mutate(test=strlen("val") / strlen("val"))
        .order_by("num")
        .to_values("test")
    )
    assert res == [1.0, 1.0, 1.0, 1.0, 1.0]


def test_floordiv():
    rnd1, rnd2 = rand(), rand()

    f = rnd1 // 2
    assert str(f) == "floordiv()"
    assert f.cols == [rnd1]
    assert f.args == []

    f = 1 // rnd2
    assert str(f) == "floordiv()"
    assert f.cols == [rnd2]
    assert f.args == []

    f = rnd1 // rnd2
    assert str(f) == "floordiv()"
    assert f.cols == [rnd1, rnd2]
    assert f.args == []


def test_floordiv_mutate(chain):
    res = chain.mutate(test=strlen("val") // 2).order_by("num").to_values("test")
    assert res == [0, 1, 1, 2, 2]

    res = chain.mutate(test=10 // strlen("val")).order_by("num").to_values("test")
    assert res == [10, 5, 3, 2, 2]

    res = (
        chain.mutate(test=strlen("val") // strlen("val"))
        .order_by("num")
        .to_values("test")
    )
    assert res == [1, 1, 1, 1, 1]


def test_column_truediv_uses_divide():
    col = dc.C("x")
    sql = str((col / 100).compile(compile_kwargs={"literal_binds": True}))
    assert "divide" in sql

    sql = str((100 / col).compile(compile_kwargs={"literal_binds": True}))
    assert "divide" in sql


def test_column_floordiv_uses_divide():
    col = dc.C("x")
    sql = str((col // 100).compile(compile_kwargs={"literal_binds": True}))
    assert "divide" in sql
    assert "CAST" in sql

    sql = str((100 // col).compile(compile_kwargs={"literal_binds": True}))
    assert "divide" in sql
    assert "CAST" in sql


def test_column_floordiv_mutate(test_session):
    res = (
        dc.read_values(num=[50, 75, 150], session=test_session)
        .mutate(bucket=dc.C("num") // 100)
        .order_by("num")
        .to_values("bucket")
    )
    assert res == [0, 0, 1]


def test_column_truediv_mutate(test_session):
    res = (
        dc.read_values(num=[10, 20, 30], session=test_session)
        .mutate(half=dc.C("num") / 2)
        .order_by("num")
        .to_values("half")
    )
    assert res == [5.0, 10.0, 15.0]


def test_mod():
    rnd1, rnd2 = rand(), rand()

    f = rnd1 % 2
    assert str(f) == "mod()"
    assert f.cols == [rnd1]
    assert f.args == []

    f = 10 % rnd2
    assert str(f) == "mod()"
    assert f.cols == [rnd2]
    assert f.args == []

    f = rnd1 % rnd2
    assert str(f) == "mod()"
    assert f.cols == [rnd1, rnd2]
    assert f.args == []


def test_mod_mutate(chain):
    res = chain.mutate(test=strlen("val") % 2).order_by("num").to_values("test")
    assert res == [1, 0, 1, 0, 1]

    res = chain.mutate(test=10 % strlen("val")).order_by("num").to_values("test")
    assert res == [0, 0, 1, 2, 0]

    res = (
        chain.mutate(test=strlen("val") % strlen("val"))
        .order_by("num")
        .to_values("test")
    )
    assert res == [0, 0, 0, 0, 0]


def test_and():
    rnd1, rnd2 = rand(), rand()

    f = rnd1 & 2
    assert str(f) == "and()"
    assert f.cols == [rnd1]
    assert f.args == []

    f = 2 & rnd2
    assert str(f) == "and()"
    assert f.cols == [rnd2]
    assert f.args == []

    f = rnd1 & rnd2
    assert str(f) == "and()"
    assert f.cols == [rnd1, rnd2]
    assert f.args == []


def test_and_mutate(chain):
    res = chain.mutate(test=strlen("val") & 2).order_by("num").to_values("test")
    assert res == [0, 2, 2, 0, 0]

    res = chain.mutate(test=2 & strlen("val")).order_by("num").to_values("test")
    assert res == [0, 2, 2, 0, 0]

    res = (
        chain.mutate(test=strlen("val") & strlen("val"))
        .order_by("num")
        .to_values("test")
    )
    assert res == [1, 2, 3, 4, 5]


def test_or():
    rnd1, rnd2 = rand(), rand()

    f = rnd1 | 2
    assert str(f) == "or()"
    assert f.cols == [rnd1]
    assert f.args == []

    f = 2 | rnd2
    assert str(f) == "or()"
    assert f.cols == [rnd2]
    assert f.args == []

    f = rnd1 | rnd2
    assert str(f) == "or()"
    assert f.cols == [rnd1, rnd2]
    assert f.args == []


def test_or_mutate(chain):
    res = chain.mutate(test=strlen("val") | 2).order_by("num").to_values("test")
    assert res == [3, 2, 3, 6, 7]

    res = chain.mutate(test=2 | strlen("val")).order_by("num").to_values("test")
    assert res == [3, 2, 3, 6, 7]

    res = (
        chain.mutate(test=strlen("val") | strlen("val"))
        .order_by("num")
        .to_values("test")
    )
    assert res == [1, 2, 3, 4, 5]


@skip_if_not_sqlite
def test_or_func_mutate(chain):
    res = chain.mutate(
        test=ifelse(or_(dc.C("num") < 3, dc.C("num") > 4), "Match", "Not Match")
    )
    assert list(res.order_by("num").to_values("test")) == [
        "Match",
        "Match",
        "Not Match",
        "Not Match",
        "Match",
    ]


@skip_if_not_sqlite
def test_and_func_mutate(chain):
    res = chain.mutate(
        test=ifelse(and_(dc.C("num") > 1, dc.C("num") < 4), "Match", "Not Match")
    )
    assert list(res.order_by("num").to_values("test")) == [
        "Not Match",
        "Match",
        "Match",
        "Not Match",
        "Not Match",
    ]


@skip_if_not_sqlite
def test_not_func_mutate(chain):
    res = chain.mutate(test=ifelse(not_(dc.C("num") > 3), "Match", "Not Match"))
    assert list(res.order_by("num").to_values("test")) == [
        "Match",
        "Match",
        "Match",
        "Not Match",
        "Not Match",
    ]


def test_xor():
    rnd1, rnd2 = rand(), rand()

    f = rnd1 ^ 2
    assert str(f) == "xor()"
    assert f.cols == [rnd1]
    assert f.args == []

    f = 2 ^ rnd2
    assert str(f) == "xor()"
    assert f.cols == [rnd2]
    assert f.args == []

    f = rnd1 ^ rnd2
    assert str(f) == "xor()"
    assert f.cols == [rnd1, rnd2]
    assert f.args == []


def test_xor_mutate(chain):
    res = chain.mutate(test=strlen("val") ^ 2).order_by("num").to_values("test")
    assert res == [3, 0, 1, 6, 7]

    res = chain.mutate(test=2 ^ strlen("val")).order_by("num").to_values("test")
    assert res == [3, 0, 1, 6, 7]

    res = (
        chain.mutate(test=strlen("val") ^ strlen("val"))
        .order_by("num")
        .to_values("test")
    )
    assert res == [0, 0, 0, 0, 0]


def test_rshift():
    rnd1, rnd2 = rand(), rand()

    f = rnd1 >> 2
    assert str(f) == "rshift()"
    assert f.cols == [rnd1]
    assert f.args == []

    f = 2 >> rnd2
    assert str(f) == "rshift()"
    assert f.cols == [rnd2]
    assert f.args == []

    f = rnd1 >> rnd2
    assert str(f) == "rshift()"
    assert f.cols == [rnd1, rnd2]
    assert f.args == []


def test_rshift_mutate(chain):
    res = chain.mutate(test=strlen("val") >> 2).order_by("num").to_values("test")
    assert res == [0, 0, 0, 1, 1]

    res = chain.mutate(test=2 >> strlen("val")).order_by("num").to_values("test")
    assert res == [1, 0, 0, 0, 0]

    res = (
        chain.mutate(test=strlen("val") >> strlen("val"))
        .order_by("num")
        .to_values("test")
    )
    assert res == [0, 0, 0, 0, 0]


def test_lshift():
    rnd1, rnd2 = rand(), rand()

    f = rnd1 << 2
    assert str(f) == "lshift()"
    assert f.cols == [rnd1]
    assert f.args == []

    f = 2 << rnd2
    assert str(f) == "lshift()"
    assert f.cols == [rnd2]
    assert f.args == []

    f = rnd1 << rnd2
    assert str(f) == "lshift()"
    assert f.cols == [rnd1, rnd2]
    assert f.args == []


def test_lshift_mutate(chain):
    res = chain.mutate(test=strlen("val") << 2).order_by("num").to_values("test")
    assert res == [4, 8, 12, 16, 20]

    res = chain.mutate(test=2 << strlen("val")).order_by("num").to_values("test")
    assert res == [4, 8, 16, 32, 64]

    res = (
        chain.mutate(test=strlen("val") << strlen("val"))
        .order_by("num")
        .to_values("test")
    )
    assert res == [2, 8, 24, 64, 160]


def test_lt():
    rnd1, rnd2 = rand(), rand()

    f = rnd1 < 1
    assert str(f) == "lt()"
    assert f.cols == [rnd1]
    assert f.args == []

    f = rnd2 > 1
    assert str(f) == "gt()"
    assert f.cols == [rnd2]
    assert f.args == []

    f = rnd1 < rnd2
    assert str(f) == "lt()"
    assert f.cols == [rnd1, rnd2]
    assert f.args == []


def test_lt_mutate(chain):
    res = chain.mutate(test=strlen("val") < 3).order_by("num").to_values("test")
    assert res == [1, 1, 0, 0, 0]

    res = chain.mutate(test=strlen("val") > 3).order_by("num").to_values("test")
    assert res == [0, 0, 0, 1, 1]

    res = (
        chain.mutate(test=strlen("val") < strlen("val"))
        .order_by("num")
        .to_values("test")
    )
    assert res == [0, 0, 0, 0, 0]


@pytest.mark.parametrize("value", [1, 0.5, "a", True])
def test_mutate_with_literal(chain, value):
    res = chain.mutate(test=value).to_values("test")
    assert res == [value] * 5


def test_le():
    rnd1, rnd2 = rand(), rand()

    f = rnd1 <= 1
    assert str(f) == "le()"
    assert f.cols == [rnd1]
    assert f.args == []

    f = rnd2 >= 1
    assert str(f) == "ge()"
    assert f.cols == [rnd2]
    assert f.args == []

    f = rnd1 <= rnd2
    assert str(f) == "le()"
    assert f.cols == [rnd1, rnd2]
    assert f.args == []


def test_le_mutate(chain):
    res = chain.mutate(test=strlen("val") <= 3).order_by("num").to_values("test")
    assert res == [1, 1, 1, 0, 0]

    res = chain.mutate(test=strlen("val") >= 3).order_by("num").to_values("test")
    assert res == [0, 0, 1, 1, 1]

    res = (
        chain.mutate(test=strlen("val") <= strlen("val"))
        .order_by("num")
        .to_values("test")
    )
    assert res == [1, 1, 1, 1, 1]


def test_eq():
    rnd1, rnd2 = rand(), rand()

    f = rnd1 == 1
    assert str(f) == "eq()"
    assert f.cols == [rnd1]
    assert f.args == []

    f = rnd2 == 1
    assert str(f) == "eq()"
    assert f.cols == [rnd2]
    assert f.args == []

    f = rnd1 == rnd2
    assert str(f) == "eq()"
    assert f.cols == [rnd1, rnd2]
    assert f.args == []


def test_eq_mutate(chain):
    res = chain.mutate(test=strlen("val") == 2).order_by("num").to_values("test")
    assert res == [0, 1, 0, 0, 0]

    res = chain.mutate(test=strlen("val") == 4).order_by("num").to_values("test")
    assert res == [0, 0, 0, 1, 0]

    res = (
        chain.mutate(test=strlen("val") == strlen("val"))
        .order_by("num")
        .to_values("test")
    )
    assert res == [1, 1, 1, 1, 1]


def test_ne():
    rnd1, rnd2 = rand(), rand()

    f = rnd1 != 1
    assert str(f) == "ne()"
    assert f.cols == [rnd1]
    assert f.args == []

    f = rnd2 != 1
    assert str(f) == "ne()"
    assert f.cols == [rnd2]
    assert f.args == []

    f = rnd1 != rnd2
    assert str(f) == "ne()"
    assert f.cols == [rnd1, rnd2]
    assert f.args == []


def test_ne_mutate(chain):
    res = chain.mutate(test=strlen("val") != 2).order_by("num").to_values("test")
    assert res == [1, 0, 1, 1, 1]

    res = chain.mutate(test=strlen("val") != 4).order_by("num").to_values("test")
    assert res == [1, 1, 1, 0, 1]

    res = (
        chain.mutate(test=strlen("val") != strlen("val"))
        .order_by("num")
        .to_values("test")
    )
    assert res == [0, 0, 0, 0, 0]


def test_gt():
    rnd1, rnd2 = rand(), rand()

    f = rnd1 > 1
    assert str(f) == "gt()"
    assert f.cols == [rnd1]
    assert f.args == []

    f = rnd2 < 1
    assert str(f) == "lt()"
    assert f.cols == [rnd2]
    assert f.args == []

    f = rnd1 > rnd2
    assert str(f) == "gt()"
    assert f.cols == [rnd1, rnd2]
    assert f.args == []


def test_gt_mutate(chain):
    res = chain.mutate(test=strlen("val") > 2).order_by("num").to_values("test")
    assert res == [0, 0, 1, 1, 1]

    res = chain.mutate(test=strlen("val") < 4).order_by("num").to_values("test")
    assert res == [1, 1, 1, 0, 0]

    res = (
        chain.mutate(test=strlen("val") > strlen("val"))
        .order_by("num")
        .to_values("test")
    )
    assert res == [0, 0, 0, 0, 0]


def test_ge():
    rnd1, rnd2 = rand(), rand()

    f = rnd1 >= 1
    assert str(f) == "ge()"
    assert f.cols == [rnd1]
    assert f.args == []

    f = rnd2 <= 1
    assert str(f) == "le()"
    assert f.cols == [rnd2]
    assert f.args == []

    f = rnd1 >= rnd2
    assert str(f) == "ge()"
    assert f.cols == [rnd1, rnd2]
    assert f.args == []


def test_ge_mutate(chain):
    res = chain.mutate(test=strlen("val") >= 2).order_by("num").to_values("test")
    assert res == [0, 1, 1, 1, 1]

    res = chain.mutate(test=strlen("val") <= 4).order_by("num").to_values("test")
    assert res == [1, 1, 1, 1, 0]

    res = (
        chain.mutate(test=strlen("val") >= strlen("val"))
        .order_by("num")
        .to_values("test")
    )
    assert res == [1, 1, 1, 1, 1]


def test_compare_with_str_literal_mutate(chain):
    size = case((dc.C("num") > 2, "big"), else_="small")

    res = chain.mutate(test=size == "big").order_by("num").to_values("test")
    assert res == [0, 0, 1, 1, 1]

    res = chain.mutate(test=size != "big").order_by("num").to_values("test")
    assert res == [1, 1, 0, 0, 0]

    res = chain.mutate(test=size > "m").order_by("num").to_values("test")
    assert res == [1, 1, 0, 0, 0]

    res = chain.filter(size == "small").order_by("num").to_values("num")
    assert res == [1, 2]

    res = (
        chain.mutate(test=ifelse(dc.C("num") > 2, "xxx", "y") == dc.C("val"))
        .order_by("num")
        .to_values("test")
    )
    assert res == [0, 0, 1, 0, 0]


@pytest.mark.parametrize(
    "value,inthash",
    [
        [0, 4761183170873013810],
        [1, 10577349846663553072 - (1 << 64)],
        [5, 15228578409069794350 - (1 << 64)],
        [123456, 13379111408315310133 - (1 << 64)],
    ],
)
def test_sqlite_int_hash_64(value, inthash):
    assert sqlite_int_hash_64(value) == inthash


def test_int_hash_64_mutate(chain):
    res = (
        chain.mutate(test=int_hash_64(strlen("val"))).order_by("num").to_values("test")
    )
    assert [x & (2**64 - 1) for x in res] == [
        10577349846663553072,
        18198135717204167749,
        9624464864560415994,
        7766709361750702608,
        15228578409069794350,
    ]


@pytest.mark.parametrize(
    "value1,value2,distance",
    [
        [0, 0, 0],
        [0, 1, 1],
        [2, 3, 1],
        [2, 4, 2],
        [0, 2**64 - 1, 64],
        [-(2**63), 2**63 - 1, 64],
        [-(2**63), 2**63, 0],
    ],
)
def test_sqlite_bit_hamming_distance(value1, value2, distance):
    assert sqlite_bit_hamming_distance(value1, value2) == distance


def test_bit_hamming_distance_mutate(chain):
    res = (
        chain.mutate(test=bit_hamming_distance(strlen("val"), 5))
        .order_by("num")
        .to_values("test")
    )
    assert res == [1, 3, 2, 1, 0]


@pytest.mark.parametrize(
    "value1,value2,distance",
    [
        ["", "", 0],
        ["", "a", 1],
        ["foo", "foo", 0],
        ["foo", "bar", 3],
        ["foo", "foobar", 3],
        ["karolin", "kathrin", 3],
    ],
)
def test_sqlite_byte_hamming_distance(value1, value2, distance):
    assert sqlite_byte_hamming_distance(value1, value2) == distance


def test_byte_hamming_distance_mutate(chain):
    res = (
        chain.mutate(test=byte_hamming_distance("val", literal("xxx")))
        .order_by("num")
        .to_values("test")
    )
    assert res == [2, 1, 0, 1, 2]


@pytest.mark.parametrize(
    "val,else_,type_",
    [
        ["A", "D", str],
        [1, 2, int],
        [1.5, 2.5, float],
        [True, False, bool],
    ],
)
def test_case_mutate(chain, val, else_, type_):
    res = chain.mutate(test=case((dc.C("num") < 2, val), else_=else_))
    assert list(res.order_by("test").to_values("test")) == sorted(
        [val, else_, else_, else_, else_]
    )
    assert res.schema["test"] == type_


def test_case_mutate_column_as_value(chain):
    res = chain.mutate(test=case((dc.C("num") < 3, dc.C("val")), else_="cc"))
    assert list(res.order_by("num").to_values("test")) == ["x", "xx", "cc", "cc", "cc"]


def test_case_mutate_column_as_value_in_else(chain):
    res = chain.mutate(test=case((dc.C("num") < 3, dc.C("val")), else_=dc.C("val")))
    assert list(res.order_by("num").to_values("test")) == [
        "x",
        "xx",
        "xxx",
        "xxxx",
        "xxxxx",
    ]
    assert res.schema["test"] is str


@pytest.mark.parametrize(
    "val,else_,type_",
    [
        ["A", "D", str],
        [1, 2, int],
        [1.5, 2.5, float],
        [True, False, bool],
    ],
)
def test_nested_case_on_condition_mutate(chain, val, else_, type_):
    res = chain.mutate(
        test=case((case((dc.C("num") < 2, True), else_=False), val), else_=else_)
    )
    assert list(res.order_by("test").to_values("test")) == sorted(
        [val, else_, else_, else_, else_]
    )
    assert res.schema["test"] == type_


@pytest.mark.parametrize(
    "v1,v2,v3,type_",
    [
        ["A", "B", "C", str],
        [1, 2, 3, int],
        [1.5, 2.5, 3.5, float],
        [False, True, True, bool],
    ],
)
def test_nested_case_on_value_mutate(chain, v1, v2, v3, type_):
    res = chain.mutate(
        test=case((dc.C("num") < 4, case((dc.C("num") < 2, v1), else_=v2)), else_=v3)
    )
    assert list(res.order_by("num").to_values("test")) == sorted([v1, v2, v2, v3, v3])
    assert res.schema["test"] == type_


@pytest.mark.parametrize(
    "v1,v2,v3,type_",
    [
        ["A", "B", "C", str],
        [1, 2, 3, int],
        [1.5, 2.5, 3.5, float],
        [False, True, True, bool],
    ],
)
def test_nested_case_on_else_mutate(chain, v1, v2, v3, type_):
    res = chain.mutate(
        test=case((dc.C("num") < 3, v1), else_=case((dc.C("num") < 4, v2), else_=v3))
    )
    assert list(res.order_by("num").to_values("test")) == sorted([v1, v1, v2, v3, v3])
    assert res.schema["test"] == type_


@pytest.mark.parametrize(
    "if_val,else_val,type_",
    [
        ["A", "D", str],
        [1, 2, int],
        [1.5, 2.5, float],
        [True, False, bool],
    ],
)
def test_ifelse_mutate(chain, if_val, else_val, type_):
    res = chain.mutate(test=ifelse(dc.C("num") < 2, if_val, else_val))
    assert list(res.order_by("test").to_values("test")) == sorted(
        [if_val, else_val, else_val, else_val, else_val]
    )
    assert res.schema["test"] == type_


@pytest.mark.parametrize(
    "if_val,else_val,type_,result",
    [
        [dc.C("num"), 0, int, [0, 0, 0, 1, 2]],
        ["a", dc.C("val"), str, ["a", "a", "xxx", "xxxx", "xxxxx"]],
    ],
)
def test_ifelse_mutate_with_columns_as_values(chain, if_val, else_val, type_, result):
    res = chain.mutate(test=ifelse(dc.C("num") < 3, if_val, else_val))
    assert list(res.order_by("test").to_values("test")) == result
    assert res.schema["test"] == type_


@pytest.mark.parametrize("col", ["val", dc.C("val")])
@skip_if_not_sqlite
def test_isnone_mutate(col):
    chain = dc.read_values(
        num=list(range(1, 6)),
        val=[None if i > 3 else "A" for i in range(1, 6)],
    )

    res = chain.mutate(test=isnone(col))
    assert list(res.order_by("test").to_values("test")) == sorted(
        [False, False, False, True, True]
    )
    assert res.schema["test"] is bool


@pytest.mark.parametrize("col", [dc.C("val"), "val"])
@skip_if_not_sqlite
def test_isnone_with_ifelse_mutate(col):
    chain = dc.read_values(
        num=list(range(1, 6)),
        val=[None if i > 3 else "A" for i in range(1, 6)],
    )

    res = chain.mutate(test=ifelse(isnone(col), "NONE", "NOT_NONE"))
    assert (
        list(res.order_by("num").to_values("test")) == ["NOT_NONE"] * 3 + ["NONE"] * 2
    )
    assert res.schema["test"] is str


def test_array_contains():
    chain = dc.read_values(
        arr=[list(range(1, i)) * i for i in range(2, 7)],
        val=list(range(2, 7)),
    )

    assert list(
        chain.mutate(res=contains("arr", 3)).order_by("val").to_values("res")
    ) == [
        0,
        0,
        1,
        1,
        1,
    ]
    assert list(
        chain.mutate(res=contains(dc.C("arr"), 3)).order_by("val").to_values("res")
    ) == [0, 0, 1, 1, 1]
    assert list(
        chain.mutate(res=contains(dc.C("arr"), 10)).order_by("val").to_values("res")
    ) == [0, 0, 0, 0, 0]
    assert list(
        chain.mutate(res=contains(dc.C("arr"), None)).order_by("val").to_values("res")
    ) == [0, 0, 0, 0, 0]


@pytest.mark.parametrize(
    "path,expected",
    [
        ("file.txt", ""),  # no directory component
        ("dir/file.txt", "dir"),
        ("a/b/c/file.txt", "a/b/c"),
        ("a/b/c/", "a/b/c"),  # trailing slash stripped, not a true parent
    ],
)
def test_path_parent(path, expected):
    chain = dc.read_values(p=[path])
    result = chain.mutate(out=func.path.parent("p")).to_values("out")
    assert result == [expected]


@pytest.mark.parametrize(
    "path,expected",
    [
        ("file.txt", "file.txt"),
        ("dir/file.txt", "file.txt"),
        ("a/b/c/file.txt", "file.txt"),
    ],
)
def test_path_name(path, expected):
    chain = dc.read_values(p=[path])
    result = chain.mutate(out=func.path.name("p")).to_values("out")
    assert result == [expected]


@pytest.mark.parametrize(
    "path,expected",
    [
        ("file.txt", "file"),
        ("dir/file.txt", "file"),
        ("dir/file", "file"),  # no extension
        ("dir/file.tar.gz", "file.tar"),  # only last extension stripped
    ],
)
def test_path_file_stem(path, expected):
    chain = dc.read_values(p=[path])
    result = chain.mutate(out=func.path.file_stem("p")).to_values("out")
    assert result == [expected]


@pytest.mark.parametrize(
    "path,expected",
    [
        ("file.txt", "txt"),
        ("dir/file.txt", "txt"),
        ("dir/file", ""),  # no extension
        ("dir/file.tar.gz", "gz"),  # only last extension
    ],
)
def test_path_file_ext(path, expected):
    chain = dc.read_values(p=[path])
    result = chain.mutate(out=func.path.file_ext("p")).to_values("out")
    assert result == [expected]


def test_path_funcs_work_on_locally_listed_paths(tmp_dir, test_session):
    (tmp_dir / "subdir").mkdir()
    (tmp_dir / "subdir" / "file.txt").write_text("x")

    chain = dc.read_storage(tmp_dir.as_uri(), session=test_session)
    parents = chain.mutate(out=func.path.parent("file.path")).to_values("out")
    names = chain.mutate(out=func.path.name("file.path")).to_values("out")
    exts = chain.mutate(out=func.path.file_ext("file.path")).to_values("out")

    assert parents == ["subdir"]
    assert names == ["file.txt"]
    assert exts == ["txt"]


def test_get_result_type_with_expression_operand():
    from datachain import Column
    from datachain.lib.signal_schema import SignalSchema

    schema = SignalSchema({"a": int})
    expr_func = func.sum(Column("a") + 1)

    assert expr_func.get_result_type(schema) is int


def test_get_result_type_with_mixed_type_expression_operand():
    from datachain import Column
    from datachain.lib.signal_schema import SignalSchema

    schema = SignalSchema({"a": int, "b": float})
    expr_func = func.sum(Column("a") + Column("b"))

    assert expr_func.get_result_type(schema) is float


def test_get_result_type_with_labeled_expression_operand():
    from datachain import Column
    from datachain.lib.signal_schema import SignalSchema

    schema = SignalSchema({"a": int})
    expr_func = func.sum((Column("a") + 1).label("x"))

    assert expr_func.get_result_type(schema) is int


def test_get_result_type_with_labeled_multi_column_expression_operand():
    from datachain import Column
    from datachain.lib.signal_schema import SignalSchema

    schema = SignalSchema({"a": int, "b": float})
    expr_func = func.sum((Column("a") + Column("b")).label("x"))

    assert expr_func.get_result_type(schema) is float


def test_get_result_type_with_same_type_func_operands():
    schema = SignalSchema({"a": int, "b": int})
    expr = func.min("a") + func.min("b")

    assert expr.get_result_type(schema) is int


def test_get_result_type_raises_for_mixed_type_func_operands():
    schema = SignalSchema({"a": int, "b": str})
    expr = func.min("a") + func.min("b")

    with pytest.raises(
        DataChainColumnError,
        match=(
            r"Error for column add\(\): "
            r"Columns must have the same type to infer result type"
        ),
    ):
        expr.get_result_type(schema)


def test_get_result_type_from_literal_array_args_without_schema():
    assert func.array.get_element([1, 2, 3], 0).get_result_type() is int
    assert func.array.slice([1, 2, 3], 1).get_result_type() == list[int]


def test_get_result_type_from_empty_literal_array_args_uses_defaults():
    assert func.array.get_element([], 0).get_result_type() is str
    assert func.array.slice([], 0).get_result_type() == list[str]


def test_get_result_type_raises_for_unsupported_operand_value():
    from typing import Any

    schema = SignalSchema({"a": int})
    bad_operand: Any = ["bad"]
    expr = func.min("a") + bad_operand

    with pytest.raises(
        DataChainColumnError,
        match=r"Unsupported value type to infer column type",
    ):
        expr.get_result_type(schema)


def test_func_positional_init_compatibility():
    from datachain.func.func import Func

    w = func.window(partition_by="grp", order_by="ts")
    fn = Func(
        "row_number",
        lambda: None,
        None,
        None,
        None,
        int,
        None,
        False,
        False,
        True,
        w,
        "rn",
    )
    assert fn.is_window is True
    assert fn.window is w
    assert fn.col_label == "rn"
    assert fn.supports_window is False
    assert fn.is_agg is False


def test_has_window_recurses_nested_operands():
    from datachain.func.func import Func

    w = func.window(partition_by="grp", order_by="ts")
    win = func.lag("v").over(w)

    assert func.case((dc.C("grp") == "a", win), else_=0).has_window() is True
    assert func.ifelse(dc.C("grp") == "a", 0, win).has_window() is True
    assert func.case((dc.C("v") == win, 1), else_=0).has_window() is True
    assert func.lag("v", 1, win).has_window() is True
    assert Func("f", lambda x: x, cols=[[win]]).has_window() is True
    assert Func("f", lambda x: x, kwargs={"nested": [win]}).has_window() is True

    assert func.case((dc.C("grp") == "a", 1), else_=0).has_window() is False
    assert func.ifelse(dc.C("grp") == "a", 1, 0).has_window() is False
    assert func.lag("v", 1, 0).has_window() is False


def test_sqltype_as_nullable_uses_type_copy():
    t = Float()
    nullable = SQLType.as_nullable(t)
    assert repr(nullable.impl_instance) == "FLOAT()"
    assert t.dc_nullable is False
    assert nullable.dc_nullable is True


def _compile_sql(col, dialect) -> str:
    return str(
        col.element.compile(dialect=dialect, compile_kwargs={"literal_binds": True})
    )


def test_aggregate_where_validation():
    import sqlalchemy as sa

    c, f = dc.C, func

    class Rec(dc.DataModel):
        i: int

    schema = SignalSchema(
        {
            "a": int,
            "opt_a": int | None,
            "f": float,
            "s": str,
            "flag": bool,
            "opt_flag": bool | None,
            "arr": list[int],
            "d": dict,
            "rec": Rec,
        }
    )
    w = f.window(partition_by="a", order_by="f")

    for bad_col in (
        lambda: f.avg(None, where=c("flag")),  # type: ignore[arg-type]
        lambda: f.count(123, where=c("flag")),  # type: ignore[arg-type]
        lambda: f.sum(None),  # type: ignore[arg-type]
    ):
        with pytest.raises(DataChainParamsError, match="column must be"):
            bad_col()

    for bad in ("a == 1", 123, 1.5, True, False, [c("a") == 1], {"a": 1}, object()):
        with pytest.raises(DataChainParamsError, match="must be a column expression"):
            f.count(where=bad)

    # All 10 aggregates enforce type, modifier, window, aggregate, and bool checks
    factories = (
        lambda wh: f.count(where=wh),
        lambda wh: f.count("a", where=wh),
        lambda wh: f.sum("a", where=wh),
        lambda wh: f.avg("a", where=wh),
        lambda wh: f.min("s", where=wh),
        lambda wh: f.max("s", where=wh),
        lambda wh: f.any_value("s", where=wh),
        lambda wh: f.count_distinct("s", where=wh),
        lambda wh: f.stddev("f", where=wh),
        lambda wh: f.stddev("f", pop=True, where=wh),
        lambda wh: f.arg_max("s", "f", where=wh),
        lambda wh: f.arg_min("s", "f", tie_break="a", where=wh),
    )
    for idx, mk in enumerate(factories):
        for bad_wh, pat in (
            ("flag", "must be a column expression"),
            (c("a").desc(), "ordering modifiers"),
            (f.row_number().over(w) == 1, "window functions"),
            (f.count() > 1, "aggregate functions"),
        ):
            with pytest.raises(DataChainParamsError, match=pat):
                mk(bad_wh)
        with pytest.raises(DataChainParamsError, match="must evaluate to bool"):
            mk(c("a")).get_column(schema)
        if idx >= 6:
            with pytest.raises(DataChainParamsError, match="doesn't support window"):
                mk(c("flag")).over(w)

    # Extra modifiers, SQL aggregates (multi-arg scalar max allowed), and windows
    for pat, exprs in (
        (
            "ordering modifiers",
            (
                c("a").asc(),
                c("a").nulls_first(),
                c("a").nulls_last(),
                sa.bindparam("x", value=c("a").desc()) == 1,
                c("a") == f.case((c("a").desc(), 1), else_=0),
            ),
        ),
        (
            "aggregate functions",
            (
                c("a") == f.max("a"),
                sa.func.sum(c("a")) > 0,
                sa.func.sum(c("a")).filter(c("flag")) > 0,
                sa.func.percentile_cont(0.5).within_group(c("a")) > 0,
            ),
        ),
        (
            "window functions",
            (
                f.sum("a").over(w) > 0,
                f.row_number() == 1,
                c("a") == f.row_number(),
                f.lag("a") > 0,
                sa.func.row_number() == 1,
            ),
        ),
    ):
        for expr in exprs:
            with pytest.raises(DataChainParamsError, match=pat):
                f.sum("a", where=expr)
    assert f.count(where=sa.func.max(c("a"), 0) > 0).where is not None

    # Missing cols, complex DataModel, non-bool preds, and valid bool preds
    for m in (c("missing") == 1, f.not_(c("missing") == 1), sa.column("missing") == 1):
        with pytest.raises(SignalResolvingError, match=r"'missing'.*is not found"):
            f.count(where=m).get_column(schema)
    with pytest.raises(DataChainParamsError, match="doesn't support complex object"):
        f.count(where=c("rec") == 1).get_column(schema)

    for pred in (
        c("s"),
        c("arr"),
        sa.column("a"),
        sa.literal(1),
        sa.null(),
        f.literal(None),
        f.string.length("s"),
        f.ifelse(c("flag"), 1, 0),
    ):
        with pytest.raises(DataChainParamsError, match="must evaluate to bool"):
            f.count(where=pred).get_column(schema)

    for pred in (
        c("flag"),
        c("opt_flag"),
        sa.column("flag"),
        sa.true(),
        f.literal(True),
        c("a").in_([1, 2]),
        c("s").like("a%"),
        c("s").glob("a*"),
        c("s").regexp("a.*"),
        f.isnone("opt_a"),
        f.and_(c("flag"), c("a") == 1),
        f.or_(c("flag"), ~c("opt_flag")),
        f.not_(c("flag")),
        sa.func.custom_pred(c("a")),
    ):
        assert f.count(where=pred).get_column(schema, label="n").name == "n"


def _where_test_schema():
    class Item(dc.DataModel):
        v: int

    return SignalSchema(
        {
            "a": int,
            "b": int,
            "f": float,
            "s": str,
            "t": str,
            "flag": bool,
            "opt_flag": bool | None,
            "arr": list[int],
            "d": dict,
            "item": Item | None,
        }
    )


def test_aggregate_where_nullability_and_table_binding():
    import sqlalchemy as sa
    from sqlalchemy.dialects import sqlite

    from tests.utils import clickhouse_dialect

    c, f = dc.C, func
    schema = _where_test_schema()
    flag = c("flag")
    tbl, other = sa.table("my_tbl"), sa.table("other_tbl")
    sq, ch = sqlite.dialect(), clickhouse_dialect()

    def _sql(fn, d, t=None):
        return _compile_sql(fn.get_column(schema, label="x", table=t), d)

    non_null = (
        f.count(where=flag),
        f.count("a", where=flag),
        f.count("arr", where=flag),
        f.sum("a"),
        f.min("s"),
        f.any_value("s"),
        f.any_value("arr", where=flag),
        f.any_value("d", where=flag),
        f.count_distinct("s", where=flag),
        f.arg_max("arr", "f", where=flag),
        f.arg_min("d", "f", where=flag),
    )
    nullable = (
        f.sum("a", where=flag),
        f.avg("a", where=flag),
        f.min("s", where=flag),
        f.max("s", where=flag),
        f.any_value("s", where=flag),
        f.stddev("f", where=flag),
        f.stddev("f", pop=True, where=flag),
        f.arg_max("s", "f", where=flag),
        f.arg_min("s", "f", where=flag),
    )
    assert all(not fn.is_nullable_result(schema) for fn in non_null)
    assert all(fn.is_nullable_result(schema) for fn in nullable)

    for col in ("arr", "d"):
        for d in (sq, ch):
            out = _sql(f.count(col, where=flag), d)
            assert f"{col} IS NOT NULL" in out and "THEN 1 ELSE NULL END" in out
            assert f"THEN {col}" not in out
        for fn in (f.sum, f.avg, f.min, f.max, f.count_distinct, f.stddev):
            with pytest.raises(DataChainParamsError, match="requires a scalar"):
                fn(col, where=flag).get_column(schema)

    c_other = c("a")
    c_other.table = other
    assert "my_tbl.a > 0" in _sql(f.count(where=(c("a") > 0) & flag), sq, tbl)
    assert "my_tbl.a = 1" in _sql(f.count(where=sa.column("a") == 1), sq, tbl)
    for fn in (f.count(where=(c_other > 0) & flag), f.sum(c_other + 1, where=flag)):
        out = _sql(fn, sq, tbl)
        assert "other_tbl.a" in out and "my_tbl.flag" in out and "my_tbl.a" not in out
    assert "my_tbl.flag" in _sql(f.sum(c("a") + 1, where=f.not_(flag)), sq, tbl)
    and_pred = f.and_(flag, c("a") == f.string.length("s"))
    assert "my_tbl.a = length(my_tbl.s)" in _sql(f.count(where=and_pred), sq, tbl)
    lvl2 = c("a") == f.ifelse(c("b") == f.string.length("s"), 1, 2)
    assert "my_tbl.b = length(my_tbl.s)" in _sql(f.count(where=lvl2), sq, tbl)
    ex_out = _sql(f.count(where=sa.exists(sa.select(c("a"))) & flag), sq, tbl)
    assert "EXISTS (SELECT a)" in ex_out and "my_tbl.flag" in ex_out
    assert "my_tbl.a" not in ex_out


def test_aggregate_where_compilation_and_hashing():
    import sqlalchemy as sa
    from sqlalchemy.dialects import postgresql, sqlite

    from datachain.func.base import Function
    from datachain.func.func import expand_func_binds
    from datachain.lib.dc.group_runs import _validate_aggregate_node
    from datachain.query.dataset import SQLGroupBy
    from tests.utils import clickhouse_dialect

    c, f = dc.C, func
    schema = _where_test_schema()
    flag, opt, eq1 = c("flag"), c("opt_flag"), c("a") == 1
    tbl = sa.table("my_tbl")
    sq, ch, pg = sqlite.dialect(), clickhouse_dialect(), postgresql.dialect()

    def _sql(fn, d, t=None):
        return _compile_sql(fn.get_column(schema, label="x", table=t), d)

    for expr, name in (
        (f.count(where=eq1), "count"),
        (f.count("a", where=eq1), "count"),
        (f.count("item", where=eq1), "count"),
        (f.sum("a", where=eq1), "sum"),
        (f.min("s", where=eq1), "min"),
        (f.max("s", where=eq1), "max"),
    ):
        for d in (sq, ch):
            out = _sql(expr, d)
            assert out.lower().startswith(f"{name}(case when ")
            assert "ELSE NULL END)" in out

    avg_c = f.avg("a", where=eq1).get_column(schema, label="x")
    assert _compile_sql(avg_c, sq).lower().startswith("avg(case when ")
    avg_ch = str(avg_c.element.clauses.clauses[0].compile(dialect=ch))
    assert avg_ch.startswith("CASE WHEN ") and avg_ch.endswith("ELSE NULL END")

    c_opt = "CASE WHEN my_tbl.opt_flag THEN my_tbl.s ELSE NULL END"
    assert _sql(f.any_value("s", where=opt), sq, tbl) == f"max({c_opt})"
    assert _sql(f.any_value("s", where=opt), ch, tbl) == f"any({c_opt})"
    assert _sql(f.any_value("s", where=opt), pg, tbl) == f"any_value({c_opt})"
    assert _sql(f.any_value("arr", where=opt), ch) == "anyIf(arr, ifNull(opt_flag, 0))"
    assert "coalesce(max(CASE WHEN opt_flag THEN arr" in _sql(
        f.any_value("arr", where=opt), sq
    )
    assert "coalesce(max(CASE WHEN opt_flag THEN d" in _sql(
        f.any_value("d", where=opt), sq
    )
    assert _sql(f.any_value("d", where=opt), ch) == (
        "if(countIf(ifNull(opt_flag, 0)) = 0, '{}', anyIf(d, ifNull(opt_flag, 0)))"
    )
    cd_sql = "count(DISTINCT CASE WHEN (my_tbl.a > 0) THEN my_tbl.s ELSE NULL END)"
    for d in (sq, ch):
        assert _sql(f.count_distinct("s", where=c("a") > 0), d, tbl) == cd_sql

    c_f = "CASE WHEN my_tbl.flag THEN my_tbl.f ELSE NULL END"
    for pop, sq_fn, ch_fn in (
        (False, "dc_stddev_samp", "stddevSampStable"),
        (True, "dc_stddev_pop", "stddevPopStable"),
    ):
        sd = f.stddev("f", pop=pop, where=flag)
        assert _sql(sd, sq, tbl) == f"{sq_fn}({c_f})"
        assert f"{ch_fn}({c_f})" in _sql(sd, ch, tbl)

    am = f.arg_max("arr", "f", tie_break="a", where=flag)
    assert f"dc_arg_max(my_tbl.arr, {c_f}, my_tbl.a)" in _sql(am, sq, tbl)
    am_ch = _sql(am, ch, tbl)
    assert "argMaxIf(tuple(my_tbl.arr)," in am_ch and f"isNaN({c_f})" in am_ch

    distinct = (
        f.count(),
        f.count(where=eq1),
        f.count(where=c("a") == 2),
        f.count(where=f.string.length("s") > 3),
        f.count(where=f.case((c("a") > 1, flag), else_=False)),
        f.sum(c("a") + 1, where=flag),
        f.count(where=c("a") == f.string.length("s")),
        f.count(where=c("a") == f.string.length("t")),
        f.any_value("s"),
        f.any_value("s", where=eq1),
        f.count_distinct("s", where=eq1),
        f.stddev("f", where=eq1),
        f.arg_max("s", "f", where=eq1),
        f.arg_min("s", "f", where=eq1),
    )
    hashes = [
        SQLGroupBy([fn.get_column(schema, label="n")], [c("a")]).hash()
        for fn in distinct
    ]
    assert len(set(hashes)) == len(distinct)
    assert (
        hashes[1]
        == SQLGroupBy(
            [f.count(where=eq1).get_column(schema, label="n")], [c("a")]
        ).hash()
    )

    w = f.window(partition_by="a", order_by=c("b").desc())
    assert "where" in distinct[1].kwargs and distinct[0].kwargs == {}
    assert not distinct[1].has_window() and distinct[1].over(w).has_window()
    assert _validate_aggregate_node(distinct[1], "n", in_agg=False) is True
    assert _validate_aggregate_node(distinct[6], "n", in_agg=False) is True

    class _SelfRefFunc(Function):
        def get_column(self, signals_schema=None, label=None, table=None):
            return sa.bindparam("loop", value=self)

    assert (
        expand_func_binds(c("a") == sa.bindparam("p", value=_SelfRefFunc()), None)
        is not None
    )


def test_coalesce_unit_types_nullability_and_compilation():
    from datetime import UTC, datetime

    import sqlalchemy as sa
    from sqlalchemy.dialects import sqlite

    from tests.utils import clickhouse_dialect

    schema = SignalSchema(
        {
            "i": int,
            "opt_i": int | None,
            "opt_i2": int | None,
            "f": float,
            "opt_f": float | None,
            "s": str,
            "opt_s": str | None,
            "opt_b": bool | None,
            "opt_dt": datetime | None,
            "opt_raw": bytes | None,
            "arr": list[int],
            "d": dict,
        }
    )
    sq = sqlite.dialect()
    ch = clickhouse_dialect()
    tbl = sa.table("t")

    # Argument validation & non-scalar rejection
    with pytest.raises(DataChainParamsError, match="at least 2"):
        func.coalesce()
    with pytest.raises(DataChainParamsError, match="at least 2"):
        func.coalesce("opt_i")
    with pytest.raises(DataChainParamsError, match="unsupported argument type"):
        func.coalesce("opt_i", [1, 2])
    with pytest.raises(DataChainParamsError, match="compatible types"):
        func.coalesce(1, func.literal("x"))
    with pytest.raises(DataChainParamsError, match="compatible types"):
        func.coalesce(True, 1)
    with pytest.raises(DataChainParamsError, match="compatible types"):
        func.coalesce("opt_i", "opt_s").get_result_type(schema)
    with pytest.raises(DataChainParamsError, match="non-None"):
        func.coalesce(None, sa.null()).get_result_type(schema)
    for bad_ns in (
        func.coalesce("arr", None),
        func.coalesce("d", None),
    ):
        with pytest.raises(DataChainParamsError, match="scalar"):
            bad_ns.get_result_type(schema)
    with pytest.raises(DataChainParamsError, match="scalar"):
        func.coalesce(func.collect("i"), None)

    # Type & nullability inference (including signals_schema=None safety)
    assert func.coalesce("opt_i", 0).is_nullable_result(None) is False
    assert func.coalesce("opt_i", "opt_i2").is_nullable_result(None) is True

    for expr, expected_t, expected_null in (
        (func.coalesce("opt_i", "opt_i2"), int, True),
        (func.coalesce("opt_i", 0), int, False),
        (func.coalesce("opt_i", "i"), int, False),
        (func.coalesce("opt_i", 0.5), float, False),
        (func.coalesce("opt_i", "opt_f"), float, True),
        (func.coalesce("opt_s", func.literal("n/a")), str, False),
        (func.coalesce("opt_i", None), int, True),
    ):
        assert expr.get_result_type(schema) is expected_t
        assert expr.is_nullable_result(schema) is expected_null

    # Exact positional order, table binding, and ClickHouse float promotion
    ordered = func.coalesce("opt_i", 0, "opt_i2").get_column(
        schema, label="out", table=tbl
    )
    for dialect in (sq, ch):
        assert _compile_sql(ordered, dialect) == "coalesce(t.opt_i, 0, t.opt_i2)"

    for expr, expected_sql in (
        (func.coalesce("opt_i", 0.5), "coalesce(opt_i * 1.0, 0.5)"),
        (func.coalesce("opt_i", "opt_f"), "coalesce(opt_i * 1.0, opt_f)"),
        (func.coalesce("opt_f", func.literal(0)), "coalesce(opt_f, 0.0)"),
    ):
        col = expr.get_column(schema, label="out")
        assert _compile_sql(col, ch) == expected_sql
        assert _compile_sql(col, sq) == expected_sql

    # datetime (raw + func.literal) and bytes (raw + func.literal) ClickHouse safety
    dt = datetime(2025, 1, 1, 0, 0, 0, tzinfo=UTC)
    for dt_arg in (dt, func.literal(dt)):
        dt_col = func.coalesce("opt_dt", dt_arg).get_column(schema, label="out")
        assert "dt_cast('2025-01-01 00:00:00.000000')" in _compile_sql(dt_col, sq)
        ch_dt_sql = _compile_sql(dt_col, ch).lower()
        assert any(
            pat in ch_dt_sql
            for pat in (
                "cast('2025-01-01 00:00:00.000000' as datetime",
                "parsedatetime64besteffort('2025-01-01 00:00:00.000000'",
            )
        )

    b1 = func.coalesce("opt_raw", b"ab").get_column(schema, label="out")
    b2 = func.coalesce("opt_raw", func.literal(b"cd")).get_column(schema, label="out")
    assert _compile_sql(b1, sq) == "coalesce(opt_raw, X'6162')"
    assert _compile_sql(b2, sq) == "coalesce(opt_raw, X'6364')"
    assert _compile_sql(b1, ch) == "coalesce(opt_raw, unhex('6162'))"
    assert _compile_sql(b2, ch) == "coalesce(opt_raw, unhex('6364'))"

    # ifnone(): two-arg companion with bare string default as literal
    with pytest.raises(
        DataChainParamsError, match="ifnone\\(\\) default must not be None"
    ):
        func.ifnone("opt_s", None)
    with pytest.raises(
        DataChainParamsError, match="ifnone\\(\\) default must not be None"
    ):
        func.ifnone("opt_s", func.literal(None))
    with pytest.raises(
        DataChainParamsError, match="ifnone\\(\\) arguments must have compatible"
    ):
        func.ifnone("opt_i", "bad").get_result_type(schema)

    s_lit = func.ifnone("opt_s", "unknown")
    assert s_lit.get_result_type(schema) is str
    assert s_lit.is_nullable_result(schema) is False
    s_col = func.ifnone("opt_s", dc.C("s"))
    assert s_col.get_result_type(schema) is str
    assert s_col.is_nullable_result(schema) is False
    for dialect in (sq, ch):
        assert (
            _compile_sql(s_lit.get_column(schema, label="out", table=tbl), dialect)
            == "coalesce(t.opt_s, 'unknown')"
        )
        assert (
            _compile_sql(s_col.get_column(schema, label="out", table=tbl), dialect)
            == "coalesce(t.opt_s, t.s)"
        )


def test_safe_divide_unit_validation_nullability_and_compilation():
    import sqlalchemy as sa
    from sqlalchemy.dialects import sqlite

    from tests.utils import clickhouse_dialect

    schema = SignalSchema(
        {
            "a": int,
            "b": int,
            "opt_a": int | None,
            "f": float,
            "opt_f": float | None,
            "s": str,
            "flag": bool,
        }
    )
    sq = sqlite.dialect()
    ch = clickhouse_dialect()
    tbl = sa.table("t")

    # Construction & schema validation
    for bad_call in (
        lambda: func.safe_divide(True, 2),
        lambda: func.safe_divide(1, False),
        lambda: func.safe_divide(1, 2, default=True),
        lambda: func.safe_divide(1, [2]),
        lambda: func.safe_divide("s", "b").get_column(schema),
        lambda: func.safe_divide("a", "flag").get_column(schema),
        lambda: func.safe_divide("a", "b", default="s").get_column(schema),
    ):
        with pytest.raises(DataChainParamsError, match="numeric"):
            bad_call()

    # Type & nullability (including default=sa.null() / func.literal(None))
    for expr, expected_null in (
        (func.safe_divide("a", "b"), True),
        (func.safe_divide("a", "b", default=sa.null()), True),
        (func.safe_divide("a", "b", default=func.literal(None)), True),
        (func.safe_divide("a", "b", default=0), False),
        (func.safe_divide("a", "b", default="opt_f"), True),
        (func.safe_divide("opt_a", "b", default="f"), False),
    ):
        assert expr.get_result_type(schema) is float
        assert expr.is_nullable_result(schema) is expected_null

    # Portable SQL compilation on SQLite & ClickHouse
    cases = [
        (func.safe_divide("a", "b"), "divide(t.a, nullif(t.b, 0))"),
        (func.safe_divide("a", "b", default=sa.null()), "divide(t.a, nullif(t.b, 0))"),
        (
            func.safe_divide("a", "b", default=func.literal(None)),
            "divide(t.a, nullif(t.b, 0))",
        ),
        (
            func.safe_divide("a", "b", default=0),
            "coalesce(divide(t.a, nullif(t.b, 0)), 0.0)",
        ),
        (
            func.safe_divide("a", "b", default="a"),
            "coalesce(divide(t.a, nullif(t.b, 0)), t.a * 1.0)",
        ),
    ]
    for expr, expected_sql in cases:
        col = expr.get_column(schema, label="r", table=tbl)
        for dialect in (sq, ch):
            assert _compile_sql(col, dialect) == expected_sql


def test_case_unit_column_expr_and_func_branches():
    import sqlalchemy as sa
    from sqlalchemy.dialects import sqlite

    from datachain.func.func import Func
    from tests.utils import clickhouse_dialect

    schema = SignalSchema(
        {
            "a": int,
            "b": int,
            "opt_a": int | None,
            "f": float,
            "s": str,
            "flag": bool,
            "arr": list[int],
            "d": dict,
        }
    )
    sq = sqlite.dialect()
    ch = clickhouse_dialect()
    tbl = sa.table("t")

    # ColumnExpr, Func, None branch, Optional[T] Func, and nullable Func-in-ColumnExpr
    opt_func = Func("opt_i", lambda x: x, cols=["a"], result_type=int | None)
    for expr, expected_t, expected_null in (
        (func.case((dc.C("flag"), dc.C("b") - dc.C("a"))), int, True),
        (func.case((dc.C("flag"), dc.C("f") - dc.C("a")), else_=0), float, False),
        (func.case((dc.C("flag"), None), else_=1), int, True),
        (func.case((dc.C("flag"), opt_func), else_=1), int, False),
        (
            func.case(
                (dc.C("flag"), dc.C("opt_a")), (dc.C("a") > 0, dc.C("a")), else_=0
            ),
            int,
            True,
        ),
        (func.case((dc.C("flag"), 1), else_=2.5), float, False),
        # Nullable Func embedded inside ColumnExpr (BindParameter(Func))
        (
            func.case(
                (dc.C("flag"), dc.C("a") + func.sum("b", where=dc.C("flag"))),
                else_=0,
            ),
            int,
            True,
        ),
    ):
        assert expr.get_result_type(schema) is expected_t
        assert expr.is_nullable_result(schema) is expected_null

    # ClickHouse float promotion + table binding
    c3 = func.case(
        (dc.C("flag"), dc.C("b") - dc.C("a")),
        else_=func.coalesce("opt_a", 0) + 1,
    ).get_column(schema, label="out", table=tbl)
    from datachain.sql.types import Int64, SQLType

    for dialect in (sq, ch):
        int_t = SQLType.as_nullable(Int64()).compile(dialect=dialect)
        assert _compile_sql(c3, dialect) == (
            f"CASE WHEN t.flag THEN CAST(t.b - t.a AS {int_t}) "
            f"ELSE CAST(coalesce(t.opt_a, 0) + 1 AS {int_t}) END"
        )

    for expr, expected_sql in (
        (
            func.case((dc.C("flag"), dc.C("a")), else_=0.5),
            "CASE WHEN flag THEN a * 1.0 ELSE 0.5 END",
        ),
        (
            func.case((dc.C("flag"), dc.C("f")), else_=dc.C("a")),
            "CASE WHEN flag THEN f ELSE a * 1.0 END",
        ),
    ):
        col = expr.get_column(schema, label="out")
        assert _compile_sql(col, ch) == expected_sql
        assert _compile_sql(col, sq) == expected_sql

    c3_len = func.case(
        (dc.C("flag"), dc.C("b") - dc.C("a")),
        else_=func.string.length("s") + 1,
    ).get_column(schema, label="out", table=tbl)
    assert _compile_sql(c3_len, sq) == (
        "CASE WHEN t.flag THEN CAST(t.b - t.a AS INTEGER) "
        "ELSE CAST(length(t.s) + 1 AS INTEGER) END"
    )

    # Deferred incompatible else_ and non-scalar Array/JSON with None rejected
    for bad_else in (
        func.case((dc.C("flag"), dc.C("a")), else_="oops"),
        func.case((dc.C("flag"), dc.C("a")), else_=dc.C("s")),
    ):
        with pytest.raises(DataChainParamsError, match="same type"):
            bad_else.get_result_type(schema)

    for bad_ns in (
        func.case((dc.C("flag"), dc.C("arr"))),
        func.case((dc.C("flag"), None), else_=dc.C("arr")),
        func.case((dc.C("flag"), dc.C("d"))),
    ):
        with pytest.raises(DataChainParamsError, match="non-scalar"):
            bad_ns.get_result_type(schema)
