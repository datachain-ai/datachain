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


def test_nullable_dialect_cast_and_numeric_promotion_emission(
    test_session, monkeypatch
):
    import sqlalchemy as sa

    from datachain import C, DataModel
    from datachain.sql import types as sql_types

    class _NullableDialect(sa.engine.default.DefaultDialect):
        name = "_test_nullable_promote"

    class _NamedType(sa.types.UserDefinedType):
        def __init__(self, spec: str) -> None:
            self.spec = spec

        def get_col_spec(self, **kw) -> str:
            return self.spec

    class _NullableConverter(sql_types.TypeConverter):
        def float(self):
            return _NamedType("Float64")

        def nullable(self, inner):
            spec = (
                inner.get_col_spec() if hasattr(inner, "get_col_spec") else repr(inner)
            )
            return _NamedType(f"Nullable({spec})")

    monkeypatch.setitem(
        sql_types._registry, "_test_nullable_promote", _NullableConverter()
    )
    dialect = _NullableDialect()

    q_null = dc.read_values(
        id=[1, 2],
        x=[1, None],
        output={"id": int, "x": int | None},
        session=test_session,
    )
    q_req = dc.read_values(
        id=[1, 2],
        x=[1, 2],
        output={"id": int, "x": int},
        session=test_session,
    )
    for expr in (
        func.ifelse(C.id == 2, C.x + 1, 1.5),
        func.greatest(C.x + 1, 1.5),
        func.least(C.x + 1, 1.5),
    ):
        null_sql = str(expr.get_column(q_null.signals_schema).compile(dialect=dialect))
        req_sql = str(expr.get_column(q_req.signals_schema).compile(dialect=dialect))
        assert "CAST(" in null_sql and "Nullable(Float64)" in null_sql, null_sql
        assert "CAST(" in req_sql and "Nullable(Float64)" not in req_sql, req_sql

    class _Pair(DataModel):
        req_i: int
        req_f: float

    q_opt_m = dc.read_values(
        id=[1, 2],
        m=[_Pair(req_i=1, req_f=1.0), None],
        output={"id": int, "m": _Pair | None},
        session=test_session,
    )
    q_req_m = dc.read_values(
        id=[1, 2],
        m=[_Pair(req_i=1, req_f=1.0), _Pair(req_i=2, req_f=2.0)],
        output={"id": int, "m": _Pair},
        session=test_session,
    )
    for expr in (
        func.cast("m.req_i", float),
        func.ifelse(C("id") == 1, C("m.req_i") + 1, 1.5),
        func.greatest(C("m.req_i") + 1, 1.5),
        func.least(C("m.req_i") + 1, 1.5),
    ):
        opt_mut = q_opt_m.mutate(m__req_f=expr)
        req_mut = q_req_m.mutate(m__req_f=expr)
        opt_sql = str(opt_mut._query.apply_steps().select().compile(dialect=dialect))
        req_sql = str(req_mut._query.apply_steps().select().compile(dialect=dialect))
        assert "CAST(" in opt_sql and "Nullable(Float64)" in opt_sql, opt_sql
        assert "CAST(" in req_sql and "Nullable(Float64)" not in req_sql, req_sql
        assert opt_mut.schema["m"] == _Pair | None


def test_foreign_table_column_keeps_owner_binding_in_cast_and_isnone(test_session):
    import sqlalchemy as sa

    from datachain import DataModel

    class _Box(DataModel):
        v: int

    left_dt = dc.read_values(
        k=[datetime(2025, 1, 1)],
        b=[_Box(v=1)],
        output={"k": datetime, "b": _Box | None},
        session=test_session,
    )
    right_int = dc.read_values(
        k=[42],
        b=[7],
        only_right=[9],
        session=test_session,
    )
    cast_col = func.cast(right_int.c("k"), str).get_column(
        left_dt.signals_schema, table=left_dt._query.table
    )
    assert isinstance(cast_col.element, sa.Cast)
    assert any(
        isinstance(el, sa.ColumnClause) and el.table is right_int._query.table
        for el in sa.sql.visitors.iterate(cast_col)
    )
    for col_name in ("b", "only_right"):
        isnone_col = func.isnone(right_int.c(col_name)).get_column(
            left_dt.signals_schema, table=left_dt._query.table
        )
        assert any(
            isinstance(el, sa.ColumnClause) and el.table is right_int._query.table
            for el in sa.sql.visitors.iterate(isnone_col)
        )
