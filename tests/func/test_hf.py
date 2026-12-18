import importlib

import numpy as np
import pandas as pd
import pytest
from datasets import Dataset, load_dataset
from datasets.features.image import image_to_bytes
from PIL import Image
from scipy.io.wavfile import write

import datachain as dc
from datachain.lib.data_model import dict_to_data_model
from datachain.lib.hf import HFGenerator, HFImage, get_output_schema
from tests.utils import df_equal

DF_DATA = {
    "first_name": ["Alice", "Bob", "Charlie", "David", "Eva"],
    "age": [25, 30, 35, 40, 45],
    "city": ["New York", "Los Angeles", "Chicago", "Houston", "Phoenix"],
}


def require_torchcodec(test_case):
    """
    Decorator marking a test that requires torchcodec (not available on Windows).
    These tests are skipped when torchcodec isn't installed.
    """
    if not importlib.util.find_spec("torchcodec"):
        test_case = pytest.mark.skip(
            "test requires torchcodec, not available on Windows yet"
        )(test_case)
    return test_case


def test_read_hf(test_session):
    ds = Dataset.from_dict(DF_DATA)
    df = dc.read_hf(ds, session=test_session).to_pandas()
    assert df_equal(df, pd.DataFrame(DF_DATA))


def test_read_hf_column(test_session):
    ds = Dataset.from_dict(DF_DATA)
    df = dc.read_hf(ds, session=test_session, column="obj").to_pandas()
    assert df_equal(df["obj"], pd.DataFrame(DF_DATA))


@pytest.mark.parametrize("kwargs,signal", [({}, "age"), ({"column": "obj"}, "obj.age")])
def test_read_hf_one_column(test_session, kwargs, signal):
    ds = Dataset.from_dict({"age": DF_DATA["age"]})
    chain = dc.read_hf(ds, session=test_session, **kwargs)
    assert sorted(chain.to_values(signal)) == DF_DATA["age"]


def test_read_hf_invalid(test_session):
    with pytest.raises(FileNotFoundError):
        dc.read_hf("invalid_dataset", session=test_session)


def test_read_hf_limit(test_session):
    ds = Dataset.from_dict(DF_DATA)
    df = dc.read_hf(ds, session=test_session, limit=1).to_pandas()
    assert len(df) == 1


def test_read_hf_nested_data(test_session):
    ds = Dataset.from_dict(
        {
            "user": [
                {
                    "name": "Alice",
                    "middle name": "Aurora",
                    "age": None,
                    "location": {"city": "New York", "state": "NY"},
                },
                {
                    "name": "Bob",
                    "middle name": None,
                    "age": 30,
                    "location": {"city": "Los Angeles", "state": "CA"},
                },
            ]
        }
    )
    schema = dc.read_hf(ds, session=test_session).schema
    anno = schema["user"]
    fields = anno.model_fields
    assert len(fields) == 4
    assert fields["name"].annotation == str | None
    assert fields["middle_name"].annotation == str | None
    assert fields["age"].annotation == int | None

    # Middle name fields is normalized and has an alias
    assert len(anno._model_fields_by_aliases()) == 5

    location_fields = fields["location"].annotation.model_fields
    assert len(location_fields) == 2
    assert location_fields["city"].annotation == str | None
    assert location_fields["state"].annotation == str | None


def test_read_hf_streaming(test_session):
    ds = Dataset.from_dict(DF_DATA)
    df = dc.read_hf(ds, session=test_session, streaming=True).to_pandas()
    assert df_equal(df, pd.DataFrame(DF_DATA))


def test_hf_image(tmp_path):
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    img = Image.new(mode="RGB", size=(64, 64))
    img.save(train_dir / "img1.png")

    ds = load_dataset("imagefolder", data_dir=tmp_path)
    hf_schema, norm_names = get_output_schema(ds["train"].features)
    schema = {"split": str} | hf_schema
    assert schema["image"] is HFImage

    model = dict_to_data_model("", schema, ["split", *norm_names.values()])
    gen = HFGenerator(ds, model, split_name="split")
    gen.setup()
    row = next(iter(gen.process("train")))
    assert row.image.img == image_to_bytes(img)


@require_torchcodec
def test_hf_audio(tmp_path):
    # See https://stackoverflow.com/questions/66191480/how-to-convert-a-numpy-array-to-a-mp3-file
    samplerate = 44100
    fs = 100
    t = np.linspace(0.0, 1.0, samplerate)
    amplitude = np.iinfo(np.int16).max
    data = amplitude * np.sin(2.0 * np.pi * fs * t)
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    write(train_dir / "example.wav", samplerate, data.astype(np.int16))

    ds = load_dataset("audiofolder", data_dir=tmp_path)
    hf_schema, norm_names = get_output_schema(ds["train"].features)
    schema = {"split": str} | hf_schema

    model = dict_to_data_model("", schema, ["split", *norm_names.values()])
    gen = HFGenerator(ds, model, split_name="split")
    gen.setup()
    row = next(iter(gen.process("train")))
    assert np.allclose(row.audio.array, data / amplitude, atol=1e-4)
    assert row.audio.sampling_rate == samplerate


def _corrupt_image_dataset(*, iterable: bool = False):
    from datasets import ClassLabel, Features, Value
    from datasets import Image as HFImageFeature

    features = Features(
        {
            "id": Value("int64"),
            "label": ClassLabel(names=["cat", "dog"]),
            "pok emon": Value("string"),
            "img": HFImageFeature(),
        }
    )
    ds = Dataset.from_dict(
        {
            "id": [1, 2, 3, 4],
            "label": [0, 1, 0, 1],
            "pok emon": ["bulbasaur", "squirtle", "charmander", "pikachu"],
            "img": [{"bytes": b"not_a_real_image", "path": None}] * 4,
        },
        features=features,
    )
    return ds.to_iterable_dataset() if iterable else ds


@pytest.mark.parametrize("iterable", [False, True], ids=["map", "iterable"])
@pytest.mark.parametrize("column", ["", "hf"])
def test_read_hf_pushdown_select_and_count_skip_dropped_columns(
    test_session, monkeypatch, iterable, column
):
    from datasets import IterableDataset

    cls = IterableDataset if iterable else Dataset
    selected_calls: list[list[str]] = []
    orig_select = cls.select_columns

    def spy_select(self, column_names):
        selected_calls.append(list(column_names))
        return orig_select(self, column_names)

    monkeypatch.setattr(cls, "select_columns", spy_select)

    ds = _corrupt_image_dataset(iterable=iterable)
    prefix = f"{column}." if column else ""

    # Selecting only label pushes select_columns(["label"]) and never decodes img.
    labels = (
        dc.read_hf(ds, column=column, session=test_session)
        .select(f"{prefix}label")
        .order_by(f"{prefix}label.integer")
        .to_values(f"{prefix}label.string")
    )
    assert labels == ["cat", "cat", "dog", "dog"]
    assert selected_calls == [["label"]]
    selected_calls.clear()

    # Selecting a normalized column name pushes the original HF column name.
    names = sorted(
        dc.read_hf(ds, column=column, session=test_session)
        .select(f"{prefix}pok_emon")
        .to_values(f"{prefix}pok_emon")
    )
    assert names == ["bulbasaur", "charmander", "pikachu", "squirtle"]
    assert selected_calls == [["pok emon"]]
    selected_calls.clear()

    # count() picks a cheap non-image column and never decodes img.
    assert dc.read_hf(ds, column=column, session=test_session).count() == 4
    assert len(selected_calls) == 1 and "img" not in selected_calls[0]


@pytest.mark.parametrize("iterable", [False, True], ids=["map", "iterable"])
@pytest.mark.parametrize("column", ["", "hf"])
def test_read_hf_pushdown_multisplit(test_session, iterable, column):
    from datasets import DatasetDict, Features, IterableDatasetDict, Value
    from datasets import Image as HFImageFeature

    features = Features(
        {
            "split": Value("string"),
            "n": Value("int64"),
            "img": HFImageFeature(),
        }
    )
    train = Dataset.from_dict(
        {
            "split": ["a", "b"],
            "n": [1, 2],
            "img": [{"bytes": b"bad", "path": None}] * 2,
        },
        features=features,
    )
    test = Dataset.from_dict(
        {
            "split": ["c"],
            "n": [3],
            "img": [{"bytes": b"bad", "path": None}],
        },
        features=features,
    )
    ds_dict = (
        IterableDatasetDict(
            {"train": train.to_iterable_dataset(), "test": test.to_iterable_dataset()}
        )
        if iterable
        else DatasetDict({"train": train, "test": test})
    )
    prefix = f"{column}." if column else ""

    # Selecting only the synthetic split column reads no HF columns (no img decode).
    splits = sorted(
        dc.read_hf(ds_dict, column=column, session=test_session)
        .select(f"{prefix}c0_split")
        .to_values(f"{prefix}c0_split")
    )
    assert splits == ["test", "train", "train"]

    # Selecting data column "split" (not synthetic c0_split) reads only "split".
    data_splits = sorted(
        dc.read_hf(ds_dict, column=column, session=test_session)
        .select(f"{prefix}split")
        .to_values(f"{prefix}split")
    )
    assert data_splits == ["a", "b", "c"]

    # Selecting n drops both synthetic split and corrupt img.
    nums = sorted(
        dc.read_hf(ds_dict, column=column, session=test_session)
        .select(f"{prefix}n")
        .to_values(f"{prefix}n")
    )
    assert nums == [1, 2, 3]

    # count() on multi-split reads no HF columns and skips corrupt img.
    assert dc.read_hf(ds_dict, column=column, session=test_session).count() == 3


@pytest.mark.parametrize("iterable", [False, True], ids=["map", "iterable"])
def test_read_hf_pushdown_limit(catalog, monkeypatch, iterable):
    from datasets import DatasetDict, IterableDataset, IterableDatasetDict

    from datachain.query.session import Session
    from tests.utils import unnarrowed

    cls = IterableDataset if iterable else Dataset
    take_calls: list[int] = []
    orig_take = cls.take

    def spy_take(self, n):
        take_calls.append(n)
        return orig_take(self, n)

    monkeypatch.setattr(cls, "take", spy_take)

    base = Dataset.from_dict(DF_DATA)
    ds = base.to_iterable_dataset() if iterable else base

    # Single-split limit pushdown matches unnarrowed and invokes ds.take(2).
    with Session("limpushed", catalog=catalog) as s:
        pushed = (
            dc.read_hf(ds, session=s, settings={"ephemeral": True})
            .limit(2)
            .to_list("first_name", "age")
        )
    assert take_calls == [2]
    take_calls.clear()
    with Session("limref", catalog=catalog) as s, unnarrowed():
        ref = (
            dc.read_hf(ds, session=s, settings={"ephemeral": True})
            .limit(2)
            .to_list("first_name", "age")
        )
    assert take_calls == []
    assert sorted(pushed) == [("Alice", 25), ("Bob", 30)]
    if catalog.warehouse.db.dialect.name == "sqlite":
        assert pushed == ref
    else:
        assert len(ref) == 2

    # limit(0) returns 0 rows via take(0).
    with Session("lim0", catalog=catalog) as s:
        assert (
            dc.read_hf(ds, session=s, settings={"ephemeral": True})
            .limit(0)
            .to_list("first_name")
            == []
        )
    assert take_calls == [0]
    take_calls.clear()

    # order_by before limit does NOT push limit.
    with Session("limord", catalog=catalog) as s:
        ordered = (
            dc.read_hf(ds, session=s, settings={"ephemeral": True})
            .order_by("age", descending=True)
            .limit(2)
            .to_values("age")
        )
    assert take_calls == []
    assert ordered == [45, 40]

    # limit + offset does NOT push limit.
    with Session("limoff", catalog=catalog) as s:
        offset_rows = (
            dc.read_hf(ds, session=s, settings={"ephemeral": True})
            .limit(2)
            .offset(1)
            .to_list("first_name", "age")
        )
    assert take_calls == []
    assert len(offset_rows) == 2

    # Multi-split limit spanning across splits matches unnarrowed.
    train_ds = Dataset.from_dict({"id": [1, 2]})
    test_ds = Dataset.from_dict({"id": [3, 4, 5, 6]})
    ds_dict = (
        IterableDatasetDict(
            {
                "train": train_ds.to_iterable_dataset(),
                "test": test_ds.to_iterable_dataset(),
            }
        )
        if iterable
        else DatasetDict({"train": train_ds, "test": test_ds})
    )
    with Session("mslimpushed", catalog=catalog) as s:
        ms_pushed = (
            dc.read_hf(ds_dict, session=s, settings={"ephemeral": True})
            .limit(3)
            .to_list("split", "id")
        )
    assert take_calls == [3, 3]
    take_calls.clear()
    with Session("mslimref", catalog=catalog) as s, unnarrowed():
        ms_ref = (
            dc.read_hf(ds_dict, session=s, settings={"ephemeral": True})
            .limit(3)
            .to_list("split", "id")
        )
    assert len(ms_pushed) == len(ms_ref) == 3
    assert set(ms_pushed) <= {
        ("train", 1),
        ("train", 2),
        ("test", 3),
        ("test", 4),
        ("test", 5),
    }
    if catalog.warehouse.db.dialect.name == "sqlite":
        assert ms_pushed == ms_ref

    # Combined select + limit pushes both and skips corrupt image column.
    corrupt_ds = _corrupt_image_dataset(iterable=iterable)
    with Session("comb", catalog=catalog) as s:
        comb = (
            dc.read_hf(corrupt_ds, session=s, settings={"ephemeral": True})
            .select("id")
            .limit(2)
            .to_values("id")
        )
    assert take_calls == [2]
    assert sorted(comb) == [1, 2]


def test_read_hf_pushdown_filter_and_group_by(test_session):
    ds = _corrupt_image_dataset(iterable=False)
    res = (
        dc.read_hf(ds, session=test_session)
        .filter(dc.C("id") >= 2)
        .group_by(cnt=dc.func.count(), partition_by="label.string")
        .order_by("label.string")
        .to_list("label.string", "cnt")
    )
    assert res == [("cat", 1), ("dog", 2)]


def test_read_hf_column_wrapped_repeated_nested_dict_and_list_dict(test_session):
    from datasets import Features, List, Sequence, Value

    features = Features(
        {
            "meta": {"name": Value("string"), "score": Value("int64")},
            "tags": List({"key": Value("string")}),
            "seq": Sequence({"val": Value("int64")}),
            "extra": Value("string"),
        }
    )
    ds = Dataset.from_dict(
        {
            "meta": [{"name": "a", "score": 1}, {"name": "b", "score": 2}],
            "tags": [[{"key": "k1"}], [{"key": "k2"}]],
            "seq": [{"val": [10, 20]}, {"val": [30]}],
            "extra": ["drop1", "drop2"],
        },
        features=features,
    )

    # Running two narrowed read_hf(..., column="hf") calls in the same process
    # must not fail with stale ModelStore partial classes.
    for _ in range(2):
        rows = (
            dc.read_hf(ds, column="hf", session=test_session)
            .select("hf.meta", "hf.tags", "hf.seq")
            .order_by("hf.meta.score")
            .to_list("hf.meta.name", "hf.tags", "hf.seq.val")
        )
        assert [
            (name, [t.key for t in tags], seq_val) for name, tags, seq_val in rows
        ] == [("a", ["k1"], [10, 20]), ("b", ["k2"], [30])]
