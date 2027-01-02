import numpy as np
import pytest
from pydantic import BaseModel

import datachain as dc
from datachain import File, func
from datachain.lib.model_store import ModelStore
from datachain.lib.signal_schema import (
    SignalRemoveError,
    SignalResolvingError,
    SignalResolvingTypeError,
)
from datachain.lib.utils import DataChainParamsError


class MyFr(BaseModel):
    nnn: str
    count: int


class MyNested(BaseModel):
    label: str
    fr: MyFr


_features = sorted(
    [MyFr(nnn="n1", count=3), MyFr(nnn="n2", count=5), MyFr(nnn="n1", count=1)],
    key=lambda f: (f.nnn, f.count),
)
_features_nested = [
    MyNested(fr=fr, label=f"label_{num}") for num, fr in enumerate(_features)
]


def test_select_read_values_without_sys_columns(test_session):
    chain = (
        dc.read_values(
            name=["a", "a", "b", "b", "b", "c"],
            val=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            session=test_session,
        )
        .group_by(cnt=func.count(), partition_by="name")
        .order_by("name")
        .select("name", "cnt")
    )

    assert chain.to_records() == [
        {"name": "a", "cnt": 2},
        {"name": "b", "cnt": 3},
        {"name": "c", "cnt": 1},
    ]


def test_select_feature(test_session):
    chain = dc.read_values(my_n=_features_nested, session=test_session)
    ordered = chain.order_by("my_n.fr.nnn", "my_n.fr.count")

    samples = ordered.select("my_n").to_list()
    for idx, sample in enumerate(samples):
        assert sample[0] == _features_nested[idx]

    samples = ordered.select("my_n.fr").to_list()
    for idx, sample in enumerate(samples):
        assert sample[0].fr == _features[idx]

    samples = ordered.select("my_n.label", "my_n.fr.count").to_list()
    for idx, sample in enumerate(samples):
        my_n = sample[0]
        assert my_n.label == _features_nested[idx].label
        assert my_n.fr.count == _features_nested[idx].fr.count


def test_select_columns_intersection(test_session):
    chain = dc.read_values(my_n=_features_nested, session=test_session)

    samples = (
        chain.order_by("my_n.fr.nnn", "my_n.fr.count")
        .select("my_n.fr", "my_n.fr.count")
        .to_list()
    )
    for idx, sample in enumerate(samples):
        my_n = sample[0]
        assert my_n.fr == _features_nested[idx].fr
        assert my_n.fr.count == _features_nested[idx].fr.count


def test_select_except(test_session):
    chain = dc.read_values(fr1=_features_nested, fr2=_features, session=test_session)

    samples = (
        chain.order_by("fr1.fr.nnn", "fr1.fr.count").select_except("fr2").to_list()
    )
    for idx, sample in enumerate(samples):
        (fr,) = sample
        assert fr.label == _features_nested[idx].label
        assert fr.fr == _features_nested[idx].fr


def test_select_except_after_gen(test_session):
    # https://github.com/datachain-ai/datachain/issues/1359
    chain = dc.read_values(id=range(10), session=test_session)

    chain = chain.gen(lambda id: [(id, 0)], output={"id": int, "x": int})
    chain = chain.select_except("x")
    chain = chain.merge(chain, on="id")
    chain = chain.select_except("right_id")

    assert set(chain.to_values("id")) == set(range(10))


def test_select_wrong_type(test_session):
    chain = dc.read_values(fr1=_features_nested, fr2=_features, session=test_session)

    with pytest.raises(
        SignalResolvingTypeError, match=r"select\(\) supports only `str` or `Column`"
    ):
        chain.select(4).to_list()

    with pytest.raises(
        SignalResolvingTypeError,
        match=r"select_except\(\) supports only `str` or `Column`",
    ):
        chain.select_except(_features[0]).to_list()

    with pytest.raises(
        SignalResolvingTypeError,
        match=r"to_values\(\) supports only `str` or `Column`",
    ):
        chain.to_values(4)


def test_select_accepts_named_expression(test_session):
    chain = dc.read_values(name=["a", "b"], val=[1, 2], session=test_session)

    selected = chain.select(dc.C("name"), doubled=dc.C("val") * 2).order_by("name")

    assert selected.schema == {"name": str, "doubled": int}
    assert selected.to_records() == [
        {"name": "a", "doubled": 2},
        {"name": "b", "doubled": 4},
    ]


def test_select_expression_without_name_error(test_session):
    chain = dc.read_values(name=["a"], val=[1], session=test_session)

    with pytest.raises(
        DataChainParamsError,
        match=r"select\(\) cannot infer a name.*select\(name=expr\)",
    ):
        chain.select(dc.C("val") + 1)

    with pytest.raises(
        DataChainParamsError,
        match=r"select\(\) cannot infer a name.*select\(name=expr\)",
    ):
        chain.select(func.string.length(dc.C("name")))


@pytest.mark.parametrize(
    "expr_fn",
    [lambda: dc.C("val") + 1, lambda: func.string.length(dc.C("name"))],
    ids=["column-expr", "func"],
)
@pytest.mark.parametrize(
    ("method", "call"),
    [
        ("select_except", lambda chain, expr: chain.select_except(expr)),
        ("to_values", lambda chain, expr: chain.to_values(expr)),
        ("to_list", lambda chain, expr: chain.to_list(expr)),
        ("to_iter", lambda chain, expr: next(chain.to_iter(expr))),
    ],
)
def test_name_only_operations_reject_expressions(test_session, method, call, expr_fn):
    chain = dc.read_values(name=["a"], val=[1], session=test_session)

    with pytest.raises(
        SignalResolvingTypeError,
        match=rf"{method}\(\) supports only `str` or `Column`",
    ):
        call(chain, expr_fn())


def test_select_named_expression_error_uses_select_name(test_session):
    chain = dc.read_values(name=["a"], session=test_session)

    with pytest.raises(SignalResolvingError, match=r"select\(\) error.*missing"):
        chain.select(missing=dc.C("missing"))


def test_select_except_accepts_column(test_session):
    chain = dc.read_values(name=["a", "b"], val=[1, 2], session=test_session)

    selected = chain.select_except(dc.C("val"))

    assert selected.schema == {"name": str}
    assert selected.order_by("name").to_records() == [{"name": "a"}, {"name": "b"}]


def test_select_except_error(test_session):
    chain = dc.read_values(fr1=_features_nested, fr2=_features, session=test_session)

    with pytest.raises(SignalRemoveError):
        chain.select_except("not_exist", "file").to_list()

    with pytest.raises(SignalRemoveError):
        chain.select_except("fr1.label", "file").to_list()


def test_select_restore_from_saving(test_session):
    chain = dc.read_values(my_n=_features_nested, session=test_session)

    name = "test_select_restore_from_saving"
    chain.select("my_n.fr").save(name)

    restored = dc.read_dataset(name)
    restored_sorted = sorted(restored.to_list(), key=lambda x: x[0].fr.count)
    features_sorted = sorted(_features, key=lambda x: x.count)

    for idx, sample in enumerate(restored_sorted):
        assert sample[0].fr == features_sorted[idx]


def test_select_distinct(test_session):
    class Embedding(BaseModel):
        id: int
        filename: str
        values: list[float]

    expected = [
        [0.1, 0.3],
        [0.1, 0.4],
        [0.1, 0.5],
        [0.1, 0.6],
    ]

    actual = (
        dc.read_values(
            embedding=[
                Embedding(id=1, filename="a.jpg", values=expected[0]),
                Embedding(id=2, filename="b.jpg", values=expected[2]),
                Embedding(id=3, filename="c.jpg", values=expected[1]),
                Embedding(id=4, filename="d.jpg", values=expected[1]),
                Embedding(id=5, filename="e.jpg", values=expected[3]),
            ],
            session=test_session,
        )
        .select("embedding.values", "embedding.filename")
        .distinct("embedding.values")
        .order_by("embedding.values")
        .to_list()
    )

    values = [row[0].values for row in actual]
    assert len(values) == 4

    values_sorted = sorted(values)
    expected_sorted = sorted(expected)
    for got, exp in zip(values_sorted, expected_sorted, strict=True):
        assert np.allclose(got, exp)


def test_select_nested_creates_partial_model(test_session):
    chain = dc.read_values(
        file=[File(path="a.txt", source="file://")],
        session=test_session,
    )

    selected = chain.select("file.path")

    assert set(selected.schema.keys()) == {"file"}
    file_type = selected.schema["file"]
    assert ModelStore.is_partial(file_type)

    (file_obj,) = selected.to_list()[0]
    assert file_obj.path == "a.txt"


@pytest.mark.parametrize("fields", [("label", "score"), ("score", "label")])
def test_select_preserves_nested_field_order_across_cached_partials(
    test_session, empty_model_store, fields
):
    class Prediction(BaseModel):
        label: str
        score: float
        rank: int

    class Sample(BaseModel):
        prediction: Prediction
        text: str

    prediction = Prediction(label="cat", score=0.75, rank=1)
    chain = dc.read_values(
        sample=[Sample(prediction=prediction, text="meow")], session=test_session
    )
    columns = [f"sample.prediction.{field}" for field in fields]
    first = chain.select(*reversed(columns))
    selected = chain.select(*columns)
    assert chain.select(*columns).schema["sample"] is selected.schema["sample"]

    selected.save("predictions")
    ModelStore.store = {}
    restored = dc.read_dataset("predictions", session=test_session)
    for result, order in [
        (first, fields[::-1]),
        (selected, fields),
        (restored, fields),
    ]:
        (sample,) = result.to_list()[0]
        assert list(sample.prediction.model_dump().items()) == [
            (field, getattr(prediction, field)) for field in order
        ]

    label = "sample.prediction.label"
    for widen in (False, True):
        combined = first.union(restored, widen=widen)
        assert combined.to_list(label, "sample.prediction.score") == [("cat", 0.75)] * 2
        labels = first.select(label).union(restored.select(label), widen=widen)
        assert labels.to_values(label) == ["cat", "cat"]


def test_select_preserves_sys_columns(test_session):
    chain = dc.read_values(name=["a"], session=test_session)

    selected = chain.select("name")

    # sys columns are hidden by default, but should remain available.
    selected_with_sys = selected.settings(sys=True)
    sys_ids = selected_with_sys.to_values("sys.id")
    assert len(sys_ids) == 1
    assert isinstance(sys_ids[0], int)


def test_select_no_args_returns_self(test_session):
    chain = dc.read_values(name=["a", "b"], session=test_session)
    before_hash = chain._query.hash()

    selected = chain.select()

    assert selected is chain
    assert selected._query.hash() == before_hash


def test_select_except_no_args_returns_self(test_session):
    chain = dc.read_values(name=["a", "b"], session=test_session)
    before_hash = chain._query.hash()

    selected = chain.select_except()

    assert selected is chain
    assert selected._query.hash() == before_hash


def test_to_values_and_to_iter_keep_flattening(test_session):
    chain = dc.read_values(
        file=[File(path="a.txt", source="file://")],
        session=test_session,
    )

    assert chain.to_values(dc.C("file.path")) == ["a.txt"]
    assert chain.to_list(dc.C("file.path")) == [("a.txt",)]
    assert list(chain.to_iter(dc.C("file.path"))) == [("a.txt",)]


def test_select_except_nested_excludes_field_via_partial(test_session):
    chain = dc.read_values(
        file=[File(path="a.txt", source="file://", location={})],
        session=test_session,
    )

    selected = chain.select_except("file.path")

    assert set(selected.schema.keys()) == {"file"}
    file_type = selected.schema["file"]
    assert ModelStore.is_partial(file_type)

    (file_obj,) = selected.to_list()[0]
    assert not hasattr(file_obj, "path")
