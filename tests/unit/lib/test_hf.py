import copy
import importlib.metadata
import sys

import pytest
from datasets import (
    Array2D,
    ClassLabel,
    Dataset,
    DatasetDict,
    Features,
    List,
    Sequence,
    Value,
)

import datachain as dc
from datachain.lib.data_model import DataModel, dict_to_data_model
from datachain.lib.hf import (
    HFClassLabel,
    HFGenerator,
    get_output_schema,
    stream_splits,
)
from datachain.lib.model_store import ModelStore


def test_hf():
    ds = Dataset.from_dict({"pokemon": ["bulbasaur", "squirtle"]})
    schema, norm_names = get_output_schema(ds.features)
    assert schema["pokemon"] is str

    gen = HFGenerator(ds, dict_to_data_model("", schema, list(norm_names.values())))
    gen.setup()
    row = next(iter(gen.process()))
    assert row.pokemon == "bulbasaur"


def test_read_hf_in_memory_runs_in_memory():
    ds = Dataset.from_dict({"pokemon": ["bulbasaur", "squirtle"]})

    chain = dc.read_hf(ds, in_memory=True)

    assert chain.session.catalog.in_memory
    assert sorted(chain.to_values("pokemon")) == ["bulbasaur", "squirtle"]


def test_hf_split():
    # Space in the column name should be normalized
    ds_train = Dataset.from_dict({"pok emon": ["bulbasaur", "squirtle"]})
    ds_test = Dataset.from_dict({"pok emon": ["charizard", "pikachu"]})
    ds_dict = DatasetDict({"train": ds_train, "test": ds_test})
    ds_dict = stream_splits(ds_dict)
    hf_schema, norm_names = get_output_schema(ds_dict["train"].features)
    schema = {"split": str} | hf_schema
    model = dict_to_data_model("", schema, ["split", *norm_names.values()])

    gen = HFGenerator(ds_dict, model, split_name="split")
    gen.setup()
    row = next(iter(gen.process("train")))

    assert row.split == "train"
    assert row.pok_emon == "bulbasaur"


def test_hf_class_label():
    ds = Dataset.from_dict({"pokemon": ["bulbasaur", "squirtle"]})
    ds = ds.class_encode_column("pokemon")
    schema, norm_names = get_output_schema(ds.features)
    assert schema["pokemon"] is HFClassLabel

    gen = HFGenerator(ds, dict_to_data_model("", schema, list(norm_names.values())))
    gen.setup()
    row = next(iter(gen.process()))
    assert row.pokemon.string == "bulbasaur"
    assert row.pokemon.integer == 0


def test_hf_sequence_list():
    ds = Dataset.from_dict({"seq": [[0, 1], [2, 3]]})
    schema, norm_names = get_output_schema(ds.features)
    assert schema["seq"] == list[int]

    gen = HFGenerator(ds, dict_to_data_model("", schema, list(norm_names.values())))
    gen.setup()
    row = next(iter(gen.process()))
    assert row.seq == [0, 1]


def test_hf_sequence_dict():
    # ? in the column name should be normalized
    # Check if even nested names are not normalized we handle it correctly
    ds = Dataset.from_dict(
        {"pokemon": [{"name?": ["bulbasaur"]}, {"name?": ["squirtle"]}]}
    )
    new_features = ds.features.copy()
    new_features["pokemon"] = Sequence(feature={"name?": Value(dtype="string")})
    ds = ds.cast(new_features)
    schema, norm_names = get_output_schema(ds.features)
    assert schema["pokemon"].model_fields["name"].annotation == list[str] | None

    gen = HFGenerator(ds, dict_to_data_model("", schema, list(norm_names.values())))
    gen.setup()
    row = next(iter(gen.process()))
    assert row.pokemon.name == ["bulbasaur"]


def _first_row(ds):
    schema, norm_names = get_output_schema(ds.features)
    gen = HFGenerator(ds, dict_to_data_model("", schema, list(norm_names.values())))
    gen.setup()
    return next(iter(gen.process()))


def test_hf_list_of_class_labels():
    features = Features({"labels": List(ClassLabel(names=["cat", "dog"]))})
    ds = Dataset.from_dict({"labels": [[0, 1]]}, features=features)
    row = _first_row(ds)
    assert [(c.string, c.integer) for c in row.labels] == [("cat", 0), ("dog", 1)]


def test_read_hf_list_of_class_labels(test_session):
    labels = List(ClassLabel(names=["cat", "dog"]))
    features = Features({"id": Value("int64"), "labels": labels})
    ds = Dataset.from_dict({"id": [1], "labels": [[0, 1]]}, features=features)
    (labels,) = dc.read_hf(ds, session=test_session).to_values("labels")
    assert [c.string for c in labels] == ["cat", "dog"]


@pytest.mark.parametrize("column", ["", "data"])
def test_read_hf_splits_with_split_column_names_split_signal_c0_split(
    test_session, column
):
    ds = DatasetDict(
        {
            "train": Dataset.from_dict({"split": ["a"], "n": [1]}),
            "test": Dataset.from_dict({"split": ["b"], "n": [2]}),
        }
    )

    chain = dc.read_hf(ds, column=column, session=test_session)
    prefix = f"{column}." if column else ""
    signals = [f"{prefix}{name}" for name in ("c0_split", "split", "n")]
    assert sorted(chain.to_list(*signals)) == [("test", "b", 2), ("train", "a", 1)]


class Tag(DataModel):
    name: str


TAGS = ({"tags": List({"name": Value("string")})}, {"tags": [[{"name": "x"}]]})
LABELS = ({"labels": List(ClassLabel(names=["a", "b"]))}, {"labels": [[0, 1]]})
LABEL = ({"label": ClassLabel(names=["a", "b"])}, {"label": [1]})
META = ({"meta": {"name": Value("string")}}, {"meta": [{"name": "x"}]})


@pytest.mark.parametrize(
    "features,data,output,expected",
    [
        (*TAGS, list[dict], [{"name": "x"}]),
        (*TAGS, list[dict[str, str]], [{"name": "x"}]),
        (*TAGS, list[Tag], [Tag(name="x")]),
        (*LABELS, list[int], [0, 1]),
        (*LABELS, list[int] | None, [0, 1]),
        (*LABEL, int, 1),
        (*META, dict, {"name": "x"}),
    ],
)
def test_read_parquet_hf_explicit_output(
    tmp_path, test_session, features, data, output, expected
):
    (name,) = features
    path = tmp_path / "hf.parquet"
    Dataset.from_dict(data, features=Features(features)).to_parquet(path)
    chain = dc.read_parquet(path.as_uri(), output={name: output}, session=test_session)
    assert chain.to_values(name) == [expected]


def test_hf_list_of_class_labels_missing():
    features = Features({"labels": List(ClassLabel(names=["cat", "dog"]))})
    ds = Dataset.from_dict({"labels": [None]}, features=features)
    assert _first_row(ds).labels is None


def test_hf_list_of_dicts_with_class_label():
    tag = {"name": Value("string"), "kind": ClassLabel(names=["a", "b"])}
    features = Features({"tags": List(tag)})
    ds = Dataset.from_dict({"tags": [[{"name": "x", "kind": 1}]]}, features=features)
    row = _first_row(ds)
    assert [(t.name, t.kind.string) for t in row.tags] == [("x", "b")]


def test_hf_sequence_dict_with_class_label():
    tag = {"kind": ClassLabel(names=["a", "b"])}
    features = Features({"tags": Sequence(tag)})
    ds = Dataset.from_dict({"tags": [{"kind": [1, 0]}]}, features=features)
    row = _first_row(ds)
    assert [k.string for k in row.tags.kind] == ["b", "a"]


def test_read_parquet_hf_list_of_class_labels(tmp_path, test_session):
    features = Features({"labels": List(ClassLabel(names=["cat", "dog"]))})
    path = tmp_path / "labels.parquet"
    Dataset.from_dict({"labels": [[1, 0]]}, features=features).to_parquet(path)
    (labels,) = dc.read_parquet(path.as_uri(), session=test_session).to_values("labels")
    assert [c.string for c in labels] == ["dog", "cat"]


def test_hf_array():
    ds = Dataset.from_dict({"arr": [[[0, 1], [2, 3]]]})
    new_features = ds.features.copy()
    new_features["arr"] = Array2D(shape=(2, 2), dtype="int32")
    ds = ds.cast(new_features)
    schema, norm_names = get_output_schema(ds.features)
    assert schema["arr"] == list[list[int]]

    gen = HFGenerator(ds, dict_to_data_model("", schema, list(norm_names.values())))
    gen.setup()
    row = next(iter(gen.process()))
    assert row.arr == [[0, 1], [2, 3]]


@pytest.fixture
def unloaded_hf(monkeypatch):
    monkeypatch.delitem(sys.modules, "datachain.lib.hf")
    monkeypatch.delattr("datachain.lib.hf")
    monkeypatch.setattr(ModelStore, "store", copy.deepcopy(ModelStore.store))


def _datasets_not_installed(name):
    raise importlib.metadata.PackageNotFoundError(name)


@pytest.mark.parametrize(
    "fake_version,reason",
    [
        (
            lambda name: "2.2.1",
            "datachain requires 'datasets>=4.0.0' but version 2.2.1 is installed.",
        ),
        (_datasets_not_installed, "No package metadata was found for datasets"),
    ],
    ids=["outdated", "missing"],
)
def test_import_rejects_unusable_datasets(
    unloaded_hf, monkeypatch, fake_version, reason
):
    monkeypatch.setitem(sys.modules, "datasets", None)
    monkeypatch.setattr(importlib.metadata, "version", fake_version)

    with pytest.raises(ImportError) as exc_info:
        importlib.import_module("datachain.lib.hf")

    assert str(exc_info.value) == (
        f"Missing dependencies for huggingface datasets: {reason}\n"
        "To install run:\n\n"
        "  pip install 'datachain[hf]'\n"
    )


def test_import_accepts_datasets_4(unloaded_hf, monkeypatch):
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "4.0.0")

    assert importlib.import_module("datachain.lib.hf").HFClassLabel


def test_hf_generator_narrow_checkpoint_identity_and_pickle(test_session):
    import cloudpickle

    from datachain import C
    from datachain.query import dataset as ds
    from datachain.query import pushdown as pd

    dataset = Dataset.from_dict(
        {
            "label": [0, 1, 2, 3],
            "age": [10, 20, 30, 40],
            "pok emon": ["bulbasaur", "squirtle", "charmander", "pikachu"],
        }
    )

    for col in ("", "hf"):
        chain = dc.read_hf(dataset, column=col, session=test_session)
        step = chain._query.steps[-1]
        assert isinstance(step, ds.RowGenerator)
        assert isinstance(step.udf.inner, HFGenerator)
        assert step.udf.inner.is_external is False
        assert step.udf.inner.supports_limit_pushdown is True

        p = f"{col}__" if col else ""
        specs = (
            [ds.SQLSelect((C(f"{p}label"),))],
            [ds.SQLSelect((C(f"{p}age"),))],
            [ds.SQLSelect((C(f"{p}pok_emon"),))],
            [ds.SQLLimit(2)],
            [ds.SQLLimit(0)],
            [ds.SQLSelect((C(f"{p}label"),)), ds.SQLLimit(2)],
        )
        narrowed = [pd.narrow_step(step, sp) for sp in specs]
        all_steps = [step, *narrowed]

        # Every distinct narrowed variant differs from full read and from each other.
        for include_body in (True, False):
            hashes = [s.udf.hash(include_body) for s in all_steps]  # type: ignore[attr-defined]
            assert len(set(hashes)) == len(all_steps)

        # Repeated narrowing produces deterministic identical hashes.
        assert pd.narrow_step(step, specs[0]).udf.hash() == narrowed[0].udf.hash()  # type: ignore[attr-defined]
        assert pd.narrow_step(step, specs[5]).udf.hash() == narrowed[5].udf.hash()  # type: ignore[attr-defined]

        # Normalized column name maps back to original HF column name.
        pok_gen = narrowed[2].udf.inner  # type: ignore[attr-defined]
        assert isinstance(pok_gen, HFGenerator)
        assert pok_gen._selected_columns == ("pok emon",)

        # Narrowed generators round-trip through cloudpickle cleanly.
        for s in narrowed:
            rt = cloudpickle.loads(cloudpickle.dumps(s.udf.inner))  # type: ignore[attr-defined]
            assert rt.hash() == s.udf.inner.hash()  # type: ignore[attr-defined]

        # Selecting all columns without limit returns the step unchanged.
        all_cols = tuple(C(f"{p}{c}") for c in ("label", "age", "pok_emon"))
        assert pd.narrow_step(step, [ds.SQLSelect(all_cols)]) is step


def test_hf_generator_narrow_count_picks_cheapest_column(test_session):
    from datasets import Image as HFImageFeature

    from datachain.query import dataset as ds
    from datachain.query import pushdown as pd

    features = Features(
        {
            "img": HFImageFeature(),
            "note": Value("string"),
            "label": ClassLabel(names=["cat", "dog"]),
        }
    )
    dataset = Dataset.from_dict(
        {
            "img": [{"bytes": b"corrupt", "path": None}] * 2,
            "note": ["a", "b"],
            "label": [0, 1],
        },
        features=features,
    )
    step = dc.read_hf(dataset, session=test_session)._query.steps[-1]
    assert isinstance(step, ds.RowGenerator)
    narrowed = pd.narrow_step(step, [ds.SQLCount()])
    gen = narrowed.udf.inner  # type: ignore[attr-defined]
    assert isinstance(gen, HFGenerator)
    assert gen._selected_columns == ("label",)


def test_hf_generator_narrow_multisplit_only_split_reads_no_hf_cols(test_session):
    from datasets import Image as HFImageFeature

    from datachain import C
    from datachain.query import dataset as ds
    from datachain.query import pushdown as pd

    features = Features({"img": HFImageFeature()})
    ds_dict = DatasetDict(
        {
            "train": Dataset.from_dict(
                {"img": [{"bytes": b"corrupt", "path": None}] * 2}, features=features
            ),
            "test": Dataset.from_dict(
                {"img": [{"bytes": b"corrupt", "path": None}] * 3}, features=features
            ),
        }
    )
    step = dc.read_hf(ds_dict, session=test_session)._query.steps[-1]
    assert isinstance(step, ds.RowGenerator)

    for later in ([ds.SQLSelect((C("split"),))], [ds.SQLCount()]):
        narrowed = pd.narrow_step(step, later)
        gen = narrowed.udf.inner  # type: ignore[attr-defined]
        assert isinstance(gen, HFGenerator)
        assert gen._selected_columns == ()
        assert gen._include_split is True


def test_hf_generator_hash_includes_dataset_identity_and_args(tmp_path):
    from datachain.lib.signal_schema import SignalSchema

    d1 = Dataset.from_dict({"a": [1, 2]})
    d2 = Dataset.from_dict({"a": [3, 4]})
    schema, norm_names = get_output_schema(d1.features)
    model = dict_to_data_model("M", schema, list(norm_names.values()))
    out = SignalSchema(schema)

    def _make(src, *args, **kwargs):
        gen = HFGenerator(src, model, 0, *args, **kwargs)
        gen.output = out
        return gen

    gens = [
        _make("ds_a"),
        _make("ds_b"),
        _make("ds_a", "cfg1"),
        _make("ds_a", split="train"),
        _make("ds_a", split="test"),
        _make("ds_a", revision="r1"),
        _make("ds_a", data_dir=tmp_path),
        _make(d1),
        _make(d2),
        _make(d1.to_iterable_dataset()),
        _make(d2.to_iterable_dataset()),
    ]
    hashes = [g.hash() for g in gens]
    assert len(set(hashes)) == len(gens)
    # Identical dataset/args/kwargs produce the same hash.
    assert _make(Dataset.from_dict({"a": [1, 2]})).hash() == _make(d1).hash()
    assert _make("ds_a", split="train").hash() == _make("ds_a", split="train").hash()


def test_hf_generator_field_cost_recurses_into_nested_models(test_session):
    from datasets import Image as HFImageFeature

    from datachain.lib.hf import HFAudio, HFImage, _field_cost
    from datachain.query import dataset as ds
    from datachain.query import pushdown as pd

    struct_img = dict_to_data_model("HFDataModel_s_img", {"pic": HFImage, "x": int})
    struct_aud = dict_to_data_model("HFDataModel_s_aud", {"snd": HFAudio})
    struct_plain = dict_to_data_model("HFDataModel_s_plain", {"name": str, "x": int})
    assert _field_cost(struct_img) == 3
    assert _field_cost(struct_aud) == 3
    assert _field_cost(list[struct_img]) == 3  # type: ignore[valid-type]
    assert _field_cost(struct_plain) == 2

    features = Features(
        {
            "media_box": {"pic": HFImageFeature(), "tag": Value("string")},
            "meta": {"name": Value("string")},
        }
    )
    dataset = Dataset.from_dict(
        {
            "media_box": [{"pic": {"bytes": b"corrupt", "path": None}, "tag": "a"}],
            "meta": [{"name": "ok"}],
        },
        features=features,
    )
    step = dc.read_hf(dataset, session=test_session)._query.steps[-1]
    assert isinstance(step, ds.RowGenerator)
    narrowed = pd.narrow_step(step, [ds.SQLCount()])
    gen = narrowed.udf.inner  # type: ignore[attr-defined]
    assert isinstance(gen, HFGenerator)
    assert gen._selected_columns == ("meta",)
