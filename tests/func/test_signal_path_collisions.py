"""User-scenario tests for signal names colliding with flat ``__`` or trailing ``_``."""

import json

import pytest

import datachain as dc
from datachain import C, DataModel, func
from datachain.lib.utils import DataChainColumnError, DataChainParamsError


class ValueUnionOuter(DataModel):
    v: int | str | None = None


class Inner(DataModel):
    x: int = 0


class Other(DataModel):
    y: int = 0


class InnerUnionOuter(DataModel):
    v: Inner


class NullableInnerOuter(DataModel):
    inner: Inner | None = None


class RequiredInnerOuter(DataModel):
    inner: Inner


class Item(DataModel):
    name: str
    val: int


class JsonSpec(DataModel):
    a: int
    a_: Inner


def test_top_level_dunder_alongside_nested_union(test_session):
    rows = dc.read_values(
        id=[1, 2, 3, 4],
        o=[
            ValueUnionOuter(v=10),
            ValueUnionOuter(v=None),
            ValueUnionOuter(v="hi"),
            ValueUnionOuter(v=None),
        ],
        o__v=[100, 200, None, None],
        output={"id": int, "o": ValueUnionOuter, "o__v": int | None},
        session=test_session,
    )

    assert (
        rows.mutate(
            v_missing=func.isnone("o.v"),
            col_missing=func.isnone("o__v"),
        )
        .order_by("id")
        .to_list("v_missing", "col_missing")
    ) == [
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ]

    assert (
        rows.group_by(
            n_v=func.count("o.v"),
            n_col=func.count("o__v"),
            partition_by="o__v",
        )
        .order_by("o__v")
        .to_list("o__v", "n_v", "n_col")
    ) == [
        (100, 1, 1),
        (200, 0, 1),
        (None, 1, 0),
    ]

    assert sorted(v or -1 for v in rows.distinct("o__v").to_values("o__v")) == [
        -1,
        100,
        200,
    ]
    assert sorted(v or -1 for v in rows.distinct(C("o__v")).to_values("o__v")) == [
        -1,
        100,
        200,
    ]

    assert rows.select("o__v").order_by("o__v").to_values("o__v") == [
        100,
        200,
        None,
        None,
    ]
    assert rows.select(C("o__v")).order_by("o__v").to_values("o__v") == [
        100,
        200,
        None,
        None,
    ]
    assert set(rows.select_except("o__v").signals_schema.values) - {"sys"} == {
        "id",
        "o",
    }
    assert set(rows.select_except(C("o__v")).signals_schema.values) - {"sys"} == {
        "id",
        "o",
    }

    other = dc.read_values(
        id=[1, 2],
        o=[ValueUnionOuter(v="diff"), ValueUnionOuter(v=None)],
        o__v=[100, 999],
        output={"id": int, "o": ValueUnionOuter, "o__v": int | None},
        session=test_session,
    )
    assert sorted(
        rows.diff(other, on="o__v", same=True, status_col="diff").to_list(
            "o__v", "diff"
        ),
        key=lambda r: (r[0] is None, r[0], r[1]),
    ) == [
        (100, "M"),
        (200, "A"),
        (999, "D"),
        (None, "A"),
        (None, "A"),
    ]

    with pytest.raises(DataChainColumnError):
        rows.group_by(total=func.sum("o.v")).to_list()
    assert rows.group_by(total=func.sum("o__v")).to_values("total") == [300]


def test_top_level_dunder_scalar_alongside_optional_model_subtree(test_session):
    rows = dc.read_values(
        id=[1, 2],
        o=[InnerUnionOuter(v=Inner(x=7)), None],
        o__v=["alpha", "beta"],
        output={"id": int, "o": InnerUnionOuter | None, "o__v": str},
        session=test_session,
    )

    measured = rows.mutate(n=func.string.length("o__v"))
    assert measured.signals_schema.values["n"] is int
    assert measured.order_by("id").to_list("id", "n") == [(1, 5), (2, 4)]

    with pytest.raises(DataChainParamsError):
        rows.mutate(n=func.string.length("o.v")).to_list()

    round_tripped = dc.read_records(
        rows.to_records(),
        schema={"id": int, "o": InnerUnionOuter | None, "o__v": str},
        session=test_session,
    )
    assert round_tripped.order_by("id").to_list("o", "o__v") == [
        (InnerUnionOuter(v=Inner(x=7)), "alpha"),
        (None, "beta"),
    ]

    rows.save("dunder_roundtrip")
    saved = dc.read_dataset("dunder_roundtrip", session=test_session)
    assert saved.signals_schema.values["o__v"] is str
    assert saved.order_by("id").to_list("o", "o__v") == [
        (InnerUnionOuter(v=Inner(x=7)), "alpha"),
        (None, "beta"),
    ]


def test_key_presence_with_colliding_dunder_column(test_session):
    left = dc.read_values(
        id=[1, 2],
        k=[NullableInnerOuter(inner=Inner(x=1)), NullableInnerOuter(inner=None)],
        output={"id": int, "k": NullableInnerOuter},
        session=test_session,
    )
    right_req = dc.read_values(
        id=[10],
        k=[RequiredInnerOuter(inner=Inner(x=1))],
        k__inner=[None],
        output={"id": int, "k": RequiredInnerOuter, "k__inner": Other | None},
        session=test_session,
    )
    assert left.subtract(right_req, on="k").to_list("id", "k") == [
        (2, NullableInnerOuter(inner=None))
    ]

    right_opt = dc.read_values(
        id=[1],
        k=[NullableInnerOuter(inner=Inner(x=1))],
        k__inner=["tag_lookalike"],
        output={"id": int, "k": NullableInnerOuter, "k__inner": str | None},
        session=test_session,
    )
    assert (
        left.diff(right_opt, on="k", compare="id", same=True, status_col="diff")
        .order_by("id", "diff")
        .to_list("diff", "id")
    ) == [
        ("S", 1),
        ("A", 2),
    ]

    merged = left.merge(right_opt, on="id")
    assert set(merged.signals_schema.values) == {
        "id",
        "k",
        "right_id",
        "right_k",
        "k__inner",
    }
    assert merged.order_by("id").to_list("id", "k__inner", "right_k") == [
        (1, "tag_lookalike", NullableInnerOuter(inner=Inner(x=1))),
        (2, None, None),
    ]


def test_trailing_underscore_signal_paths_and_delta_keys(tmp_path, test_session):
    chain = dc.read_values(
        id=[1, 2],
        file=[Item(name="a", val=1), Item(name="b", val=2)],
        file_=[Item(name="x", val=10), Item(name="x", val=20)],
        session=test_session,
    )

    assert chain.select(C("file_.name")).to_list("file_.name") == [("x",), ("x",)]
    assert chain.distinct(C("file_.name")).to_values("file_.name") == ["x"]
    assert chain.select_except(C("file_.name")).to_list("file_.val") == [(10,), (20,)]

    left_trail = dc.read_values(
        id=[1], file=[Item(name="a", val=1)], session=test_session
    )
    right_trail = dc.read_values(
        id=[1], file_=[Item(name="b", val=2)], session=test_session
    )
    merged_trail = left_trail.merge(right_trail, on="id")
    assert merged_trail.to_list("file.name", "file_.name") == [("a", "b")]

    chain.save("trailing_source")
    delta_chain = dc.read_dataset(
        "trailing_source", delta=True, delta_on="file_.name", session=test_session
    )
    assert delta_chain.mutate(file="retagged").order_by("id").to_values("file") == [
        "retagged",
        "retagged",
    ]
    with pytest.raises(DataChainParamsError):
        delta_chain.mutate(file_="changed")
    with pytest.raises(DataChainParamsError):
        delta_chain.mutate(file___name="changed")

    json_path = tmp_path / "data.jsonl"
    json_path.write_text(
        json.dumps({"a": 1, "a_": {"x": 42}})
        + "\n"
        + json.dumps({"a": 2, "a_": {"x": 99}})
        + "\n"
    )
    json_chain = dc.read_json(
        json_path.as_uri(), format="jsonl", spec=JsonSpec, session=test_session
    )
    projected = json_chain._query.steps[-1].udf.inner.project({"jsonl__a___x"})
    assert projected is not None
    assert set(projected.output.values["jsonl"].model_fields) == {"a_"}
    assert json_chain.select("jsonl.a_.x").order_by("jsonl.a_.x").to_values(
        "jsonl.a_.x"
    ) == [42, 99]
