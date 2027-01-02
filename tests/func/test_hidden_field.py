from typing import ClassVar

import pytest

import datachain as dc
from datachain.lib.signal_schema import SignalSchema


class InnerClass(dc.DataModel):
    inner_value: float
    hide_inner: float

    _hidden_fields: ClassVar[list[str]] = ["hide_inner"]


class OuterClass(dc.DataModel):
    outer_value: float
    hide_outer: float

    inner_object: InnerClass
    _hidden_fields: ClassVar[list[str]] = ["hide_outer"]


def test_datachain_show(capsys, test_session):
    inner = InnerClass(inner_value=1.1, hide_inner=1.2)
    outer = OuterClass(outer_value=1.3, hide_outer=1.4, inner_object=inner)

    expected = """
       outer        outer nums
  outer_value inner_object
               inner_value
0         1.3          1.1    1
"""
    dc.read_values(outer=[outer], nums=[1]).show()

    captured = capsys.readouterr()
    output_lines = [line.strip() for line in captured.out.strip().split("\n")]
    expected_lines = [line.strip() for line in expected.strip().split("\n")]

    assert output_lines == expected_lines


def test_datachain_show_include_hidden(capsys, test_session):
    inner = InnerClass(inner_value=1.1, hide_inner=1.2)
    outer = OuterClass(outer_value=1.3, hide_outer=1.4, inner_object=inner)

    expected = """
        outer      outer        outer        outer nums
  outer_value hide_outer inner_object inner_object
                          inner_value   hide_inner
0         1.3        1.4          1.1          1.2    1
"""
    dc.read_values(outer=[outer], nums=[1]).show(include_hidden=True)

    captured = capsys.readouterr()
    output_lines = [line.strip() for line in captured.out.strip().split("\n")]
    expected_lines = [line.strip() for line in expected.strip().split("\n")]

    assert output_lines == expected_lines


def test_datachain_save(test_session):
    inner = InnerClass(inner_value=1.1, hide_inner=1.2)
    outer = OuterClass(outer_value=1.3, hide_outer=1.4, inner_object=inner)

    ds = dc.read_values(outer=[outer], nums=[1], session=test_session).persist()

    version = test_session.catalog.get_dataset(ds.name, versions=["1.0.0"]).get_version(
        "1.0.0"
    )
    feature_schema = version.feature_schema

    hidden_fields = SignalSchema.get_flatten_hidden_fields(feature_schema)
    assert hidden_fields == ["outer__hide_outer", "outer__inner_object__hide_inner"]


@pytest.mark.parametrize("file_type", [dc.File, dc.File | None])
@pytest.mark.parametrize("include_hidden", [False, True])
@pytest.mark.parametrize("include_type_tag", [False, True])
def test_to_records_hidden_fields_and_type_tags(
    test_session, file_type, include_hidden, include_type_tag
):
    file = dc.File(path="image.jpg", size=42, source="s3://bucket", etag="abc")
    chain = dc.read_values(
        file=[file],
        value=["cat"],
        id=[7],
        output={"file": file_type, "value": int | str, "id": int},
        session=test_session,
    ).persist()

    [record] = chain.to_records(
        include_hidden=include_hidden, include_type_tag=include_type_tag
    )
    assert record["file__path"] == "image.jpg"
    assert record["file__size"] == 42
    assert record["value__str"] == "cat"
    assert record["id"] == 7
    if include_hidden:
        assert record["file__source"] == "s3://bucket"
        assert record["file__etag"] == "abc"
    else:
        assert all(f"file__{field}" not in record for field in dc.File._hidden_fields)
    if include_type_tag:
        assert record["value___type_tag"] == "str"
        if file_type != dc.File:
            assert record["file___type_tag"] == "File"
    else:
        assert not any(key.endswith("___type_tag") for key in record)


def test_to_records_all_fields_hidden(test_session):
    class Hidden(dc.DataModel):
        value: int
        _hidden_fields: ClassVar[list[str]] = ["value"]

    chain = dc.read_values(
        item=[Hidden(value=1), Hidden(value=2)], session=test_session
    )
    assert chain.to_records(include_hidden=False) == [{}, {}]
