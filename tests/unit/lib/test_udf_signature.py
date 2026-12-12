import typing as t
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import pytest
from pydantic import BaseModel

from datachain.lib.data_model import DataType
from datachain.lib.file import File
from datachain.lib.udf import Mapper
from datachain.lib.udf_signature import (
    UdfSignature,
    UdfSignatureError,
    _resolve_annotation,
)


def get_sign(
    func: Callable | None = None,
    params: str | Sequence[str] | None = None,
    output: DataType | Sequence[str] | dict[str, DataType] | None = None,
    **signal_map,
):
    return UdfSignature.parse("test", signal_map, func, params, output, False)


def func_str(p1) -> str:
    return "qwe"


def func_tuple(p1) -> tuple[BaseModel, str, int]:
    return File(name="n1"), "qwe", 33


def func_args(*args):
    return 12345


def func_typed(p1: int) -> int:
    return p1 * 2


def test_basic():
    sign = get_sign(s1=func_str)

    assert sign.func == func_str
    assert sign.params == {"p1": Any}
    assert sign.output_schema.values == {"s1": str}


def test_basic_func():
    sign1 = get_sign(s1=func_str)
    sign2 = get_sign(func_str, output="s1")
    sign3 = get_sign(func_str, output=["s1"])
    sign4 = get_sign(s1=func_str, params="p1")
    sign5 = get_sign(s1=func_str, params=["p1"])

    assert sign1 == sign2
    assert sign1 == sign3
    assert sign1 == sign4
    assert sign1 == sign5


def test_signature_overwrite():
    sign = get_sign(s1=func_str, output={"my_sign": int}, params="some_prm")

    assert sign.func == func_str
    assert sign.params == {"some_prm": Any}
    assert sign.output_schema.values == {"my_sign": int}


def test_output_feature():
    sign = get_sign(s1=func_str, output={"my_sign": File})

    assert sign.output_schema.values == {"my_sign": File}


def test_output_as_value():
    sign = get_sign(s1=func_str, output="my_sign")

    assert sign.func == func_str
    assert sign.params == {"p1": Any}
    assert sign.output_schema.values == {"my_sign": str}


def test_output_as_list():
    sign = get_sign(s1=func_str, output=["my_sign"])

    assert sign.func == func_str
    assert sign.params == {"p1": Any}
    assert sign.output_schema.values == {"my_sign": str}


def test_multi_outputs_not_supported_yet():
    sign = get_sign(s1=func_tuple, output=["o1", "o2", "o3"])

    assert sign.output_schema.values == {"o1": BaseModel, "o2": str, "o3": int}


def test_multiple_signals_error():
    with pytest.raises(UdfSignatureError):
        get_sign(my_out=func_tuple, my_out2=func_str)

    with pytest.raises(UdfSignatureError):
        get_sign(func_tuple, my_out=func_str)


def test_no_outputs():
    with pytest.raises(UdfSignatureError):
        get_sign(func_tuple)

    with pytest.raises(UdfSignatureError):
        get_sign()


def test_tuple_output_number_mismatch():
    with pytest.raises(UdfSignatureError):
        get_sign(func_tuple, output=["a1", "a2", "a3", "a4", "a5"])


def test_no_params():
    with pytest.raises(UdfSignatureError):
        get_sign(lambda: 4)


def test_func_with_args():
    sign = get_sign(func_args, params=["prm1", "prm2"], output={"res": int})
    assert sign.params == {"prm1": Any, "prm2": Any}


def test_output_type_error():
    with pytest.raises(UdfSignatureError):
        get_sign(func_str, output={"res": complex})

    with pytest.raises(UdfSignatureError):

        class TestCls:
            pass

        get_sign(func_str, output={"res": TestCls})


def test_feature_to_tuple_string_as_default_type():
    sign = get_sign(val1=lambda file: "asd")
    assert sign.output_schema.values == {"val1": str}


def test_callable_class():
    class MyTest:
        def __call__(self, file, p2) -> float:
            return 2.72

    sign = get_sign(s1=MyTest())
    assert sign.output_schema.values == {"s1": float}


def test_not_callable():
    class MyTest:
        def my_func(self, file, p2) -> float:
            return 2.72

    with pytest.raises(UdfSignatureError):
        get_sign(s1=MyTest())

    with pytest.raises(UdfSignatureError):
        get_sign(s1=123)


def test_udf_class():
    class MyTest(Mapper):
        def process(self, file, p2) -> int:
            return 42

    sign = get_sign(s1=MyTest())

    assert sign.output_schema.values == {"s1": int}
    assert sign.params == {"file": Any, "p2": Any}


def test_udf_flatten_value():
    class MyTest(Mapper):
        def process(self, file, pp) -> int:
            return 42

    sign = get_sign(MyTest(), output={"res1": int})

    assert sign.output_schema.values == {"res1": int}


def test_udf_flatten_feature():
    class MyData(BaseModel):
        text: str
        count: int

    class MyTest(Mapper):
        def process(self, file, pp) -> MyData:
            return MyData(text="asdf", count=135)

    sign = get_sign(r1=MyTest())

    assert sign.output_schema.values == {"r1": MyData}


def test_udf_typed_param():
    sign = get_sign(s1=func_typed)
    assert sign.params == {"p1": int}
    assert sign.output_schema.values == {"s1": int}


@pytest.mark.parametrize(
    ("ret_type", "is_generator"),
    [(t.Iterator, False), (Iterator, True)],
)
def test_unparameterized_iterator_defaults_to_str(ret_type, is_generator):
    def iter_func(p1):
        yield "never"

    iter_func.__annotations__["return"] = ret_type
    sign = UdfSignature.parse("test", {"s1": iter_func}, is_generator=is_generator)
    assert sign.output_schema.values == {"s1": str}


def test_generator_requires_iterator_return_annotation_even_with_output_override():
    def not_iter(p1) -> tuple[int, int]:
        return (1, 2)

    with pytest.raises(
        UdfSignatureError, match="cannot be used in generator/aggregator"
    ):
        UdfSignature.parse(
            "test",
            {},
            not_iter,
            None,
            {"a": int, "b": int},
            True,
        )


@pytest.mark.parametrize(
    "anno",
    [t.Union[str, list[str]], str | list[str]],  # noqa: UP007  # both spellings
)
def test_unsupported_output_type_rejected_for_both_union_spellings(anno):
    def func(p1) -> str:
        return "x"

    with pytest.raises(UdfSignatureError, match="is not supported"):
        get_sign(func, output={"value": anno})


@pytest.mark.parametrize(
    "annotation,expected",
    [
        (list[int], int),
        (list[list[float]], list[float]),
        (t.Iterator[int], int),
        (t.Iterator[list[float]], list[float]),
    ],
)
def test_batch_map_output_signature(annotation, expected):
    def fn(value: list[int]):
        return value

    fn.__annotations__["return"] = annotation
    sign = UdfSignature.parse("", {"result": fn}, is_generator=False, is_batch_map=True)
    assert sign.output_schema.values == {"result": expected}


@pytest.mark.parametrize("annotation", [int, tuple[int, int], list])
def test_batch_map_rejects_scalar_output(annotation):
    def fn(value: list[int]):
        return value

    fn.__annotations__["return"] = annotation
    with pytest.raises(UdfSignatureError, match=r"list\[T\] or Iterator\[T\]"):
        UdfSignature.parse("", {"result": fn}, is_generator=False, is_batch_map=True)


SelfAlias = "SelfAlias"


def test_resolve_annotation_keeps_self_referencing_string():
    assert _resolve_annotation("SelfAlias", func_str) == "SelfAlias"
