import os
import uuid
from typing import Any, Self

import pytest
import regex as re
import sqlalchemy as sa
from PIL import Image
from pydantic import model_validator

import datachain as dc
from datachain import DataModel, func
from datachain.error import DatasetNotFoundError, SchemaDriftError
from datachain.lib.dc import C
from datachain.lib.dc.storage import DEFAULT_DELTA_ON, _delta_keys
from datachain.lib.file import File, FileRow, ImageFile
from datachain.lib.utils import DataChainParamsError
from datachain.toolkit import train_test_split
from tests.utils import reset_session_job_state, skip_if_not_sqlite


class DeltaKey(DataModel):
    a: int
    b: str


class ReorderedDeltaKey(DataModel):
    b: str
    a: int


class IncompatibleDeltaKey(DataModel):
    a: int
    c: str


class NullableDeltaKey(DataModel):
    a: int | None = None


def test_delta_replay_preserves_duplicate_added_rows(test_session):
    def replay():
        return dc.read_dataset(
            "source", delta=True, delta_on="key", session=test_session
        ).save("derived")

    dc.read_values(key=[0], session=test_session).save("source")
    replay()
    dc.read_values(key=[0, 1, 1], session=test_session).save("source")
    assert replay().order_by("key").to_values("key") == [0, 1, 1]


def test_delta_update_with_missing_and_empty_model_keys_matches_full_recompute(
    test_session,
):
    def source(keys, values):
        dc.read_values(
            key=keys,
            value=values,
            output={"key": NullableDeltaKey | None, "value": int},
            session=test_session,
        ).save("nullable_model_source")

    def build(delta):
        return dc.read_dataset(
            "nullable_model_source", delta=delta, delta_on="key", session=test_session
        ).map(score=lambda value: value * 2, output=int)

    source([None, NullableDeltaKey(), NullableDeltaKey(a=1)], [10, 20, 30])
    first = build(True).save("nullable_model_result")
    source([None, NullableDeltaKey()], [100, 20])
    result = build(True).save("nullable_model_result")
    assert sorted(result.to_list("key", "score"), key=repr) == sorted(
        build(False).to_list("key", "score"), key=repr
    )
    assert sorted(result.to_list("key", "score"), key=repr) == sorted(
        [(None, 200), (NullableDeltaKey(), 40)], key=repr
    )
    assert first.count() == 3


def test_delta_update_with_source_column_named_like_status_column_keeps_its_values(
    test_session,
):
    def build():
        return dc.read_dataset(
            "status_source", delta=True, delta_on="id", session=test_session
        ).map(value=lambda id: id * 10, output=int)

    dc.read_values(id=[1, 2], DC_DELTA_STATUS=["a", "b"], session=test_session).save(
        "status_source"
    )
    build().save("status_result")
    dc.read_values(
        id=[1, 2, 3], DC_DELTA_STATUS=["a", "x", "c"], session=test_session
    ).save("status_source")
    result = build().save("status_result")
    assert sorted(result.to_list("id", "DC_DELTA_STATUS", "value")) == [
        (1, "a", 10),
        (2, "x", 20),
        (3, "c", 30),
    ]


def _delta_unsafe_required_message(method_name: str) -> str:
    return (
        f"Cannot use {method_name} with delta datasets - may cause inconsistency."
        " Set delta_unsafe=True on every participating delta source"
        " to allow this operation."
    )


def _get_short_ds_name(catalog, name, project_name, namespace_name) -> str:
    if project_name == catalog.metastore.default_project.name:
        return name
    if namespace_name == catalog.metastore.default_project.namespace.name:
        return f"{project_name}.{name}"
    return f"{namespace_name}.{project_name}.{name}"


def _get_dependencies(catalog, name, version) -> list[tuple[str, str]]:
    namespace_name, project_name, name = catalog.get_full_dataset_name(name)
    return sorted(
        [
            (_get_short_ds_name(catalog, d.name, d.project, d.namespace), d.version)
            for d in catalog.get_dataset_dependencies(
                name,
                version,
                project_name=project_name,
                namespace_name=namespace_name,
                indirect=False,
            )
        ]
    )


def test_delta_update_from_dataset(test_session, tmp_dir, tmp_path):
    catalog = test_session.catalog
    starting_ds_name = "starting_ds"
    ds_name = "delta_ds"

    images = [
        {"name": "img1.jpg", "data": Image.new(mode="RGB", size=(64, 64))},
        {"name": "img2.jpg", "data": Image.new(mode="RGB", size=(128, 128))},
        {"name": "img3.jpg", "data": Image.new(mode="RGB", size=(64, 64))},
        {"name": "img4.jpg", "data": Image.new(mode="RGB", size=(128, 128))},
    ]

    def create_image_dataset(ds_name, images):
        dc.read_values(
            file=[
                ImageFile(path=img["name"], source=f"file://{tmp_path}")
                for img in images
            ],
            session=test_session,
        ).save(ds_name)

    def create_delta_dataset(ds_name):
        dc.read_dataset(
            starting_ds_name,
            session=test_session,
            delta=True,
            delta_on=["file.source", "file.path"],
            delta_result_on=["file.source", "file.path"],
            delta_compare=["file.version", "file.etag"],
        ).save(ds_name)

    # first version of starting dataset
    create_image_dataset(starting_ds_name, images[:2])
    # first version of delta dataset
    create_delta_dataset(ds_name)
    assert _get_dependencies(catalog, ds_name, "1.0.0") == [(starting_ds_name, "1.0.0")]
    # second version of starting dataset
    create_image_dataset(starting_ds_name, images[2:])
    # second version of delta dataset
    create_delta_dataset(ds_name)
    assert _get_dependencies(catalog, ds_name, "1.0.1") == [(starting_ds_name, "1.0.1")]

    assert (dc.read_dataset(ds_name, version="1.0.0").order_by("file.path")).to_values(
        "file.path"
    ) == [
        "img1.jpg",
        "img2.jpg",
    ]

    assert (dc.read_dataset(ds_name, version="1.0.1").order_by("file.path")).to_values(
        "file.path"
    ) == [
        "img3.jpg",
        "img4.jpg",
    ]

    create_delta_dataset(ds_name)


def test_delta_update_respects_update_version(test_session):
    source_name = f"delta_uv_source_{uuid.uuid4().hex[:8]}"
    result_name = f"delta_uv_result_{uuid.uuid4().hex[:8]}"

    dc.read_values(id=[1, 2, 3], session=test_session).save(source_name)
    dc.read_dataset(source_name, session=test_session, delta=True, delta_on="id").save(
        result_name
    )

    dc.read_values(id=[1, 2, 3, 4], session=test_session).save(source_name)
    res = dc.read_dataset(
        source_name, session=test_session, delta=True, delta_on="id"
    ).save(result_name, update_version="major", description="new desc", attrs=["NLP"])

    assert res.version == "2.0.0"
    dataset = test_session.catalog.get_dataset(result_name)
    assert dataset.description == "new desc"
    assert dataset.attrs == ["NLP"]


def test_delta_falls_back_when_dependency_missing(test_session, no_studio_dataset):
    catalog = test_session.catalog

    source_ds = "delta_removed_dep_source"
    delta_ds = "delta_removed_dep_result"
    process_log: list[int] = []

    def record_processing(id: int) -> int:
        process_log.append(id)
        return id

    # Create first source dataset and initial delta version that depends on it
    dc.read_values(id=[1, 2], session=test_session).save(source_ds)
    dc.read_dataset(
        source_ds,
        session=test_session,
        delta=True,
        delta_on="id",
    ).map(processed_id=record_processing).save(delta_ds)

    assert _get_dependencies(catalog, delta_ds, "1.0.0") == [(source_ds, "1.0.0")]
    assert set(
        dc.read_dataset(delta_ds, version="1.0.0", session=test_session).to_values("id")
    ) == {1, 2}
    assert sorted(process_log[:2]) == [1, 2]

    dc.read_values(id=[1, 2, 10, 20, 30], session=test_session).save(source_ds)

    # Drop the previous version so it is clear the dependency targets 1.0.1
    dc.delete_dataset(source_ds, version="1.0.0", session=test_session)

    with pytest.raises(DatasetNotFoundError):
        dc.read_dataset(source_ds, session=test_session, version="1.0.0")

    # The dep row still points at the now-REMOVED v1.0.0 of the source
    # so the dependent's lineage view still resolves.
    assert _get_dependencies(catalog, delta_ds, "1.0.0") == [(source_ds, "1.0.0")]

    dc.read_dataset(
        source_ds,
        session=test_session,
        delta=True,
        delta_on="id",
    ).map(processed_id=record_processing).save(delta_ds)

    # Delta logic should fall back to rebuilding from scratch with the new dependency
    assert _get_dependencies(catalog, delta_ds, "1.0.1") == [(source_ds, "1.0.1")]
    assert set(
        dc.read_dataset(delta_ds, version="1.0.1", session=test_session).to_values("id")
    ) == {1, 2, 10, 20, 30}
    # Previous version remains intact and still reflects the original source dataset
    assert set(
        dc.read_dataset(delta_ds, version="1.0.0", session=test_session).to_values("id")
    ) == {1, 2}
    # Fallback rebuilds the dataset, so ids 1 and 2 appear twice across both runs.
    assert sorted(process_log[:2]) == [1, 2]
    assert sorted(process_log[2:]) == [1, 2, 10, 20, 30]


def test_delta_falls_back_when_all_result_versions_tombstoned(
    test_session, no_studio_dataset
):
    source_ds = "delta_tombstoned_result_source"
    delta_ds = "delta_tombstoned_result_target"

    dc.read_values(id=[1, 2], session=test_session).save(source_ds)
    dc.read_dataset(
        source_ds,
        session=test_session,
        delta=True,
        delta_on="id",
    ).save(delta_ds)

    # Tombstone every version of the delta result. The dataset record
    # stays in the metastore but has no live versions.
    dc.delete_dataset(delta_ds, force=True, session=test_session)

    # Extend the source and re-run delta. Without the fallback catching
    # DatasetVersionNotFoundError, dataset.latest_version would raise
    # because every result version is a tombstone.
    dc.read_values(id=[1, 2, 3, 4], session=test_session).save(source_ds)
    dc.read_dataset(
        source_ds,
        session=test_session,
        delta=True,
        delta_on="id",
    ).save(delta_ds)

    # Fresh version reserved past the tombstoned semver.
    assert set(dc.read_dataset(delta_ds, session=test_session).to_values("id")) == {
        1,
        2,
        3,
        4,
    }


@pytest.mark.parametrize("is_studio", [True])
def test_delta_returns_correct_dataset_on_no_changes(
    test_session, is_studio, studio_job
):
    catalog = test_session.catalog

    default_project_name = catalog.metastore.default_project.name
    default_namespace_name = catalog.metastore.default_project.namespace.name

    base_short = "same_name_base"
    delta_short = "same_name_delta"

    cases = [
        {"ns": default_namespace_name, "proj": default_project_name, "ids": [1, 2]},
        {"ns": default_namespace_name, "proj": "project_other", "ids": [10, 20, 30]},
        {"ns": "namespace_other", "proj": "project_other", "ids": [100, 200]},
    ]

    # First pass: create starting and delta datasets (v1)
    for case in cases:
        ns = case["ns"]
        proj = case["proj"]
        ids = case["ids"]

        starting_ds_name = _get_short_ds_name(catalog, base_short, proj, ns)
        delta_ds_name = _get_short_ds_name(catalog, delta_short, proj, ns)

        dc.read_values(id=ids, session=test_session).save(starting_ds_name)

        dc.read_dataset(
            starting_ds_name,
            session=test_session,
            delta=True,
            delta_on="id",
            delta_compare="id",
        ).save(delta_ds_name)

        assert _get_dependencies(catalog, delta_ds_name, "1.0.0") == [
            (starting_ds_name, "1.0.0")
        ]
        assert set(
            dc.read_dataset(delta_ds_name, version="1.0.0").to_values("id")
        ) == set(ids)

    # Second pass: re-save with no changes, ensure it returns the existing version
    for case in cases:
        ns = case["ns"]
        proj = case["proj"]
        ids = case["ids"]

        starting_ds_name = _get_short_ds_name(catalog, base_short, proj, ns)
        delta_ds_name = _get_short_ds_name(catalog, delta_short, proj, ns)

        res = dc.read_dataset(
            starting_ds_name,
            session=test_session,
            delta=True,
            delta_on="id",
            delta_compare="id",
        ).save(delta_ds_name)

        # Should return the dataset with the same contents (no changes)
        assert res.dataset is not None
        assert set(dc.read_dataset(delta_ds_name).to_values("id")) == set(ids)

        # Still no newer version available
        with pytest.raises(DatasetNotFoundError):
            dc.read_dataset(delta_ds_name, version="1.0.1")


def test_delta_no_change_records_reused_output_access(test_session, monkeypatch):
    catalog = test_session.catalog
    metastore = catalog.metastore
    source_name = "delta_access_source"
    output_name = "delta_access_output"

    dc.read_values(id=[1, 2], session=test_session).save(source_name)
    dc.read_dataset(
        source_name,
        session=test_session,
        delta=True,
        delta_on="id",
        delta_compare="id",
    ).save(output_name)

    accessed = []
    monkeypatch.setattr(
        metastore,
        "record_dataset_version_access",
        lambda dataset, version: accessed.append((dataset.name, version)),
    )

    result = dc.read_dataset(
        source_name,
        session=test_session,
        delta=True,
        delta_on="id",
        delta_compare="id",
    ).save(output_name)

    assert result.dataset is not None
    assert result.dataset.latest_version == "1.0.0"
    assert (source_name, "1.0.0") in accessed
    assert (output_name, "1.0.0") in accessed


def test_delta_update_metastore_calls(test_session, mocker):
    catalog = test_session.catalog

    def delta_update():
        return (
            dc.read_dataset(
                "calls_source", session=test_session, delta=True, delta_on="id"
            )
            .map(double=lambda id: id * 2, output=int)
            .save("calls_output")
        )

    dc.read_values(id=list(range(10)), session=test_session).save("calls_source")
    delta_update()
    dc.read_values(id=list(range(15)), session=test_session).save("calls_source")

    get_dataset = mocker.spy(catalog, "get_dataset")
    get_project = mocker.spy(catalog.metastore, "get_project")
    record_access = mocker.spy(catalog.metastore, "record_dataset_version_access")

    result = delta_update()

    assert get_dataset.call_count == 10
    assert get_project.call_count == 0
    assert record_access.call_count == 7
    assert result.version == "1.0.1"
    assert sorted(result.to_values("double")) == [i * 2 for i in range(15)]


def test_delta_replay_regenerates_system_columns(test_session):
    source_name = f"regen_source_{uuid.uuid4().hex[:8]}"
    result_name = f"regen_result_{uuid.uuid4().hex[:8]}"

    dc.read_values(
        measurement_id=[1, 2],
        err=["", ""],
        num=[1, 2],
        session=test_session,
    ).save(source_name)

    def build_chain(delta: bool):
        read_kwargs = {"session": test_session}
        if delta:
            read_kwargs.update({"delta": True, "delta_on": "measurement_id"})
        return (
            dc.read_dataset(source_name, **read_kwargs)
            .filter(C.err == "")
            .select_except("err")
            .map(double=lambda num: num * 2, output=int)
            .select_except("num")
        )

    build_chain(delta=False).save(result_name)

    build_chain(delta=True).save(result_name)

    assert set(
        dc.read_dataset(result_name, session=test_session).to_values("measurement_id")
    ) == {1, 2}


@pytest.mark.parametrize(
    (
        "initial_has_confidence",
        "updated_has_confidence",
        "scenario",
        "expected_detail",
    ),
    [
        pytest.param(
            False,
            True,
            "added",
            "new columns detected: item.confidence",
            id="column_added",
        ),
        pytest.param(
            True,
            False,
            "removed",
            "columns missing in updated data: item.confidence",
            id="column_removed",
        ),
    ],
)
def test_delta_update_fails_on_schema_change(
    test_session,
    initial_has_confidence: bool,
    updated_has_confidence: bool,
    scenario: str,
    expected_detail: str,
):
    source_name = f"delta_schema_change_source_{scenario}_{uuid.uuid4().hex[:8]}"
    result_name = f"delta_schema_change_result_{scenario}_{uuid.uuid4().hex[:8]}"

    dc.read_values(id=[1, 2], session=test_session).save(source_name)

    def build_chain(include_confidence: bool):
        class ItemBase(dc.DataModel):
            label: str
            score: int
            error: str

        class ItemWithConfidence(ItemBase):
            confidence: float

        item_model = ItemWithConfidence if include_confidence else ItemBase

        def mark_error(id: int) -> str:
            return "retry" if id == 2 else ""

        def build_item(id: int) -> ItemBase:
            data: dict[str, Any] = {
                "label": f"item-{id}",
                "score": id * 10,
                "error": mark_error(id),
            }
            if include_confidence:
                data["confidence"] = float(id)
            return item_model(**data)

        return dc.read_dataset(
            source_name,
            session=test_session,
            delta=True,
            delta_on="id",
            delta_retry="item.error",
        ).map(item=build_item, output=item_model)

    build_chain(include_confidence=initial_has_confidence).save(result_name)

    dc.read_values(id=[1, 2, 3], session=test_session).save(source_name)

    with pytest.raises(SchemaDriftError) as excinfo:
        build_chain(include_confidence=updated_has_confidence).save(result_name)

    msg = str(excinfo.value)
    assert "schema drift" in msg.lower()
    assert "item.confidence" in msg
    assert expected_detail in msg


def test_delta_retry_update_after_source_schema_change_raises_schema_drift(
    test_session,
):
    source_name = f"delta_retry_drift_source_{uuid.uuid4().hex[:8]}"
    result_name = f"delta_retry_drift_result_{uuid.uuid4().hex[:8]}"

    dc.read_values(
        id=[1, 2],
        err=["retry", ""],
        session=test_session,
    ).save(source_name)

    dc.read_dataset(
        source_name,
        session=test_session,
        delta=True,
        delta_on="id",
        delta_retry="err",
    ).save(result_name)

    dc.read_values(
        id=[1, 2, 3],
        err=["retry", "", ""],
        extra=["a", "b", "c"],
        session=test_session,
    ).save(source_name)

    with pytest.raises(SchemaDriftError) as excinfo:
        dc.read_dataset(
            source_name,
            session=test_session,
            delta=True,
            delta_on="id",
            delta_retry="err",
        ).save(result_name)

    msg = str(excinfo.value)
    assert "merging the delta output with the existing dataset version" in msg
    assert "new columns detected: extra" in msg


def test_storage_delta_replay_regenerates_system_columns(test_session, tmp_dir):
    data_dir = tmp_dir / f"regen_storage_{uuid.uuid4().hex[:8]}"
    data_dir.mkdir()
    storage_uri = data_dir.as_uri()
    result_name = f"regen_storage_result_{uuid.uuid4().hex[:8]}"

    def write_payload(index: int) -> None:
        (data_dir / f"item{index}.txt").write_text(f"payload-{index}")

    write_payload(1)
    write_payload(2)

    def build_chain(delta: bool):
        read_kwargs = {"session": test_session, "update": True}
        if delta:
            read_kwargs |= {
                "delta": True,
                "delta_on": ["file.path"],
                "delta_result_on": ["file.path"],
            }

        def get_measurement_id(file: File) -> int:
            match = re.search(r"item(\d+)\.txt$", file.path)
            assert match
            return int(match.group(1))

        def get_num(file: File) -> int:
            return get_measurement_id(file)

        chain = dc.read_storage(storage_uri, **read_kwargs)
        return (
            chain.mutate(num=1)
            .select_except("num")
            .map(measurement_id=get_measurement_id)
            .map(err=lambda file: "")
            .map(num=get_num)
            .filter(C.err == "")
            .select_except("err")
            .map(double=lambda num: num * 2, output=int)
            .select_except("num")
        )

    build_chain(delta=False).save(result_name)

    write_payload(3)

    build_chain(delta=True).save(result_name)

    assert set(
        dc.read_dataset(result_name, session=test_session).to_values("measurement_id")
    ) == {1, 2, 3}


def test_delta_update_from_storage(test_session, tmp_dir, tmp_path):
    ds_name = "delta_ds"
    path = tmp_dir.as_uri()
    tmp_dir = tmp_dir / "images"
    os.mkdir(tmp_dir)

    images = [
        {
            "name": f"img{i}.{'jpg' if i % 2 == 0 else 'png'}",
            "data": Image.new(mode="RGB", size=((i + 1) * 10, (i + 1) * 10)),
        }
        for i in range(20)
    ]

    # save only half of the images for now
    for img in images[:10]:
        img["data"].save(tmp_dir / img["name"])

    def create_delta_dataset():
        def my_embedding(file: File) -> list[float]:
            return [0.5, 0.5]

        def get_index(file: File) -> int:
            r = r".+\/img(\d+)\.jpg"
            return int(re.search(r, file.path).group(1))  # type: ignore[union-attr]

        (
            dc.read_storage(
                path,
                update=True,
                session=test_session,
                delta=True,
                delta_on=["file.source", "file.path"],
                delta_result_on=["file.source", "file.path"],
                delta_compare=["file.version", "file.etag"],
            )
            .filter(C("file.path").glob("*.jpg"))
            .map(emb=my_embedding)
            .mutate(dist=func.cosine_distance("emb", (0.1, 0.2)))
            .map(index=get_index)
            .filter(C("index") > 3)
            .save(ds_name)
        )

    # first version of delta dataset
    create_delta_dataset()

    # remember old etags for later comparison to prove modified images are also taken
    # into consideration on delta update
    etags = {
        r[0]: r[1].etag
        for r in dc.read_dataset(ds_name, version="1.0.0").to_iter("index", "file")
    }

    # remove last couple of images to simulate modification since we will re-create it
    for img in images[5:10]:
        os.remove(tmp_dir / img["name"])

    # save other half of images and the ones that are removed above
    for img in images[5:]:
        img["data"].save(tmp_dir / img["name"])

    # Remove files whose result rows must disappear on refresh.
    for img in images[0:5]:
        os.remove(tmp_dir / img["name"])

    # second version of delta dataset
    create_delta_dataset()

    assert (dc.read_dataset(ds_name, version="1.0.0").order_by("file.path")).to_values(
        "file.path"
    ) == [
        "images/img4.jpg",
        "images/img6.jpg",
        "images/img8.jpg",
    ]

    assert (dc.read_dataset(ds_name, version="1.0.1").order_by("file.path")).to_values(
        "file.path"
    ) == [
        "images/img10.jpg",
        "images/img12.jpg",
        "images/img14.jpg",
        "images/img16.jpg",
        "images/img18.jpg",
        "images/img6.jpg",
        "images/img8.jpg",
    ]

    # check that we have newest versions for modified rows since etags are mtime
    # and modified rows etags should be bigger than the old ones
    assert (
        dc.read_dataset(ds_name, version="1.0.1")
        .filter(C("index") == 6)
        .order_by("file.path", "file.etag")
    ).to_values("file.etag")[0] > etags[6]


@pytest.mark.parametrize("explicit_key", [False, True])
def test_delta_update_from_storage_after_overwrite_delete_and_add(
    test_session, tmp_path, explicit_key
):
    data_dir = tmp_path / "refresh"
    data_dir.mkdir()
    for index in range(1, 5):
        (data_dir / f"f{index}.txt").write_text(str(index))
    processed = []

    def read(file: File) -> int:
        processed.append(file.path)
        return int(file.read_text())

    def generate(file: File):
        value = read(file)
        for index in range(value):
            yield file, index

    def build(delta):
        kwargs = (
            {"delta_on": "file.path", "delta_compare": ["file.etag", "file.version"]}
            if explicit_key
            else {}
        )
        chain = dc.read_storage(
            data_dir.as_uri(),
            update=True,
            delta=delta,
            session=test_session,
            **kwargs,
        )
        return chain.gen(generate, output={"file": File, "value": int}).filter(
            C.value < 4
        )

    def rows(chain):
        return sorted(
            [
                (file.model_dump(), value)
                for file, value in chain.to_iter("file", "value")
            ],
            key=lambda row: (row[0]["path"], row[1]),
        )

    initial = build(True).save("refresh_result")
    initial_rows = rows(initial)
    old_mtime = (data_dir / "f2.txt").stat().st_mtime
    (data_dir / "f2.txt").write_text("9")
    os.utime(data_dir / "f2.txt", (old_mtime + 10, old_mtime + 10))
    (data_dir / "f3.txt").unlink()
    old_mtime = (data_dir / "f4.txt").stat().st_mtime
    (data_dir / "f4.txt").write_text("00")
    os.utime(data_dir / "f4.txt", (old_mtime + 10, old_mtime + 10))
    (data_dir / "f5.txt").write_text("5")
    processed.clear()

    refreshed = build(True).save("refresh_result")
    assert sorted(processed) == ["f2.txt", "f4.txt", "f5.txt"]
    assert rows(refreshed) == rows(build(False))
    assert rows(initial) == initial_rows
    processed.clear()
    assert build(True).save("refresh_result").version == refreshed.version
    assert processed == []


@pytest.mark.parametrize("cloud_type", ["s3", "gs"], indirect=True)
@pytest.mark.parametrize("version_aware", [True], indirect=True)
def test_delta_update_from_versioned_storage_matches_full_recompute(
    cloud_test_catalog_upload,
):
    ctc = cloud_test_catalog_upload
    prefix = "delta-" + uuid.uuid4().hex[:8]
    uri = f"{ctc.src_uri}/{prefix}/"
    File.upload(b"2", uri + "a.txt", ctc.catalog)
    File.upload(b"3", uri + "b.txt", ctc.catalog)
    processed = []

    def read_number(file: File) -> int:
        processed.append(file.path)
        return int(file.read_text())

    def generate(file: File):
        value = read_number(file)
        for index in range(value):
            yield file, value, index

    def build(delta, retry=False):
        return (
            dc.read_storage(
                uri,
                update=True,
                delta=delta,
                delta_retry=retry,
                delta_on="file.path",
                delta_compare=["file.etag", "file.version"],
                versions=True,
                session=ctc.session,
            )
            .gen(generate, output={"file": File, "value": int, "index": int})
            .filter(C.value < 5)
        )

    def rows(chain):
        return sorted(chain.to_iter("file.path", "value", "index"))

    first = build(True).save("versioned_result")
    initial = rows(first)
    File.upload(b"9", uri + "a.txt", ctc.catalog)
    (ctc.src / prefix / "b.txt").unlink()
    File.upload(b"4", uri + "c.txt", ctc.catalog)
    processed.clear()
    result = build(True).save("versioned_result")
    assert sorted(processed) == [prefix + "/a.txt", prefix + "/c.txt"]
    assert (
        rows(result)
        == rows(build(False))
        == [(prefix + "/c.txt", 4, index) for index in range(4)]
    )
    assert rows(first) == initial
    processed.clear()
    assert build(True).save("versioned_result").version == result.version
    assert processed == []
    # Only the current filtered-out a.txt is eligible for retry, never its old
    # version or deleted b.txt. Retrying it must not restore outdated results.
    assert build(True, retry=True).save("versioned_result").version == result.version
    assert processed == [prefix + "/a.txt"]
    for value in (3, 1):
        File.upload(str(value).encode(), uri + "c.txt", ctc.catalog)
        processed.clear()
        updated = build(True).save("versioned_result")
        assert processed == [prefix + "/c.txt"]
        assert (
            rows(updated)
            == rows(build(False))
            == [(prefix + "/c.txt", value, index) for index in range(value)]
        )
    processed.clear()
    (ctc.src / prefix / "c.txt").unlink()
    emptied = build(True).save("versioned_result")
    assert emptied.count() == 0
    assert processed == []
    assert build(True).save("versioned_result").version == emptied.version


def test_delta_update_check_num_calls(
    test_session, tmp_dir, tmp_path, capsys, monkeypatch
):
    ds_name = "delta_ds"
    path = tmp_dir.as_uri()
    tmp_dir = tmp_dir / "images"
    os.mkdir(tmp_dir)
    map_print = "In map"

    images = [
        {
            "name": f"img{i}.jpg",
            "data": Image.new(mode="RGB", size=((i + 1) * 10, (i + 1) * 10)),
        }
        for i in range(20)
    ]

    # save only half of the images for now
    for img in images[:10]:
        img["data"].save(tmp_dir / img["name"])

    def create_delta_dataset():
        def get_index(file: File) -> int:
            print(map_print)  # needed to count number of map calls
            r = r".+\/img(\d+)\.jpg"
            return int(re.search(r, file.path).group(1))  # type: ignore[union-attr]

        (
            dc.read_storage(
                path,
                update=True,
                session=test_session,
                delta=True,
                delta_on=["file.source", "file.path"],
                delta_result_on=["file.source", "file.path"],
                delta_compare=["file.version", "file.etag"],
            )
            .map(index=get_index)
            .save(ds_name)
        )

    # first version of delta dataset
    create_delta_dataset()
    # save other half of images
    for img in images[10:]:
        img["data"].save(tmp_dir / img["name"])
    # second version of delta dataset
    create_delta_dataset()

    captured = capsys.readouterr()
    assert captured.out == "\n".join([map_print] * 20) + "\n"


def test_delta_update_no_diff(test_session, tmp_dir, tmp_path, no_studio_dataset):
    ds_name = "delta_ds"
    path = tmp_dir.as_uri()
    tmp_dir = tmp_dir / "images"
    os.mkdir(tmp_dir)

    images = [
        {"name": f"img{i}.jpg", "data": Image.new(mode="RGB", size=(64, 128))}
        for i in range(10)
    ]

    for img in images:
        img["data"].save(tmp_dir / img["name"])

    def create_delta_dataset():
        def get_index(file: File) -> int:
            r = r".+\/img(\d+)\.jpg"
            return int(re.search(r, file.path).group(1))  # type: ignore[union-attr]

        (
            dc.read_storage(
                path,
                update=True,
                session=test_session,
                delta=True,
                delta_on=["file.source", "file.path"],
                delta_compare=["file.version", "file.etag"],
            )
            .filter(C("file.path").glob("*.jpg"))
            .map(index=get_index)
            .filter(C("index") > 5)
            .save(ds_name)
        )

    create_delta_dataset()
    create_delta_dataset()

    assert (dc.read_dataset(ds_name, version="1.0.0").order_by("file.path")).to_values(
        "file.path"
    ) == [
        "images/img6.jpg",
        "images/img7.jpg",
        "images/img8.jpg",
        "images/img9.jpg",
    ]

    with pytest.raises(DatasetNotFoundError):
        dc.read_dataset(ds_name, version="1.0.1")


def test_delta_update_after_file_added_outside_glob_reuses_version(
    test_session, tmp_path
):
    (tmp_path / "a.txt").write_text("1")
    processed = []

    def record(file: File) -> int:
        processed.append(file.path)
        return int(file.read_text())

    def build():
        return dc.read_storage(
            str(tmp_path / "*.txt"),
            update=True,
            delta=True,
            session=test_session,
        ).map(value=record)

    first = build().save("glob_result")
    processed.clear()
    (tmp_path / "ignored.log").write_text("2")
    result = build().save("glob_result")
    assert result.version == first.version
    assert result.to_values("value") == [1]
    assert processed == []


@pytest.fixture
def file_dataset(test_session):
    return dc.read_values(
        file=[
            File(path="a.jpg", source="s3://bucket"),
            File(path="b.jpg", source="s3://bucket"),
        ],
        session=test_session,
    ).save("file_ds")


def test_delta_update_union(test_session, file_dataset):
    dc.read_values(num=[10, 20], session=test_session).save("numbers")

    with pytest.raises(NotImplementedError) as excinfo:
        (
            dc.read_dataset(
                file_dataset.name,
                session=test_session,
                delta=True,
            ).union(dc.read_dataset("numbers"), session=test_session)
        )

    assert str(excinfo.value) == _delta_unsafe_required_message("union")


def test_delta_update_merge(test_session, file_dataset):
    dc.read_values(num=[10, 20], session=test_session).save("numbers")

    with pytest.raises(NotImplementedError) as excinfo:
        (
            dc.read_dataset(
                file_dataset.name,
                session=test_session,
                delta=True,
            ).merge(dc.read_dataset("numbers"), on="id", session=test_session)
        )

    assert str(excinfo.value) == _delta_unsafe_required_message("merge")


def test_delta_update_distinct(test_session, file_dataset):
    with pytest.raises(NotImplementedError) as excinfo:
        (
            dc.read_dataset(
                file_dataset.name,
                session=test_session,
                delta=True,
            ).distinct("file.path")
        )

    assert str(excinfo.value) == _delta_unsafe_required_message("distinct")


def test_delta_update_group_by(test_session, file_dataset):
    with pytest.raises(NotImplementedError) as excinfo:
        (
            dc.read_dataset(
                file_dataset.name,
                session=test_session,
                delta=True,
            ).group_by(cnt=func.count(), partition_by="file.path")
        )

    assert str(excinfo.value) == _delta_unsafe_required_message("group_by")


def test_delta_update_agg(test_session, file_dataset):
    with pytest.raises(NotImplementedError) as excinfo:
        (
            dc.read_dataset(
                file_dataset.name,
                session=test_session,
                delta=True,
            ).agg(cnt=func.count(), partition_by="file.path")
        )

    assert str(excinfo.value) == _delta_unsafe_required_message("agg")


@pytest.mark.parametrize("change", ["delete", "filter", "zero"])
def test_delta_update_after_record_loses_its_output_removes_old_rows(
    test_session, change
):
    processed = []

    def generate(id, value):
        processed.append(id)
        for index in range(value):
            yield id, index

    def build():
        return (
            dc.read_dataset(
                "empty_source", delta=True, delta_on="id", session=test_session
            )
            .filter(C.value >= 0)
            .gen(generate, output={"id": int, "index": int})
        )

    dc.read_values(id=[1, 2], value=[2, 2], session=test_session).save("empty_source")
    build().save("empty_result")
    dc.read_values(
        id=[2] if change == "delete" else [1, 2],
        value=[2] if change == "delete" else [-1 if change == "filter" else 0, 2],
        session=test_session,
    ).save("empty_source")
    processed.clear()
    result = build().save("empty_result")
    assert processed == ([1] if change == "zero" else [])
    assert sorted(result.to_iter("id", "index")) == [(2, 0), (2, 1)]
    assert build().save("empty_result").version == result.version


def test_train_test_split_after_delta_update_is_disjoint_and_complete(test_session):
    def split():
        chain = dc.read_dataset(
            "split_source", delta=True, delta_on="id", session=test_session
        ).map(value=lambda id: id * 2, output=int)
        train, test = train_test_split(chain, [0.7, 0.3], seed=0)
        return (
            set(train.save("train").to_values("id")),
            set(test.save("test").to_values("id")),
        )

    dc.read_values(id=list(range(10)), session=test_session).save("split_source")
    split()
    dc.read_values(id=list(range(200)), session=test_session).save("split_source")
    train, test = split()
    assert not train & test
    assert train | test == set(range(200))


def test_train_test_split_delta_ignore_checkpoints_zero_leakage(
    test_session, monkeypatch
):
    monkeypatch.setenv("DATACHAIN_IGNORE_CHECKPOINTS", "1")

    def split():
        chain = dc.read_dataset(
            "split_delta_no_ckpt", delta=True, delta_on="id", session=test_session
        ).map(value=lambda v: v * 2, params=["v"], output=int)
        train, test = train_test_split(chain, [0.7, 0.3], seed=42)
        return (
            set(train.save("train_no_ckpt").to_values("id")),
            set(test.save("test_no_ckpt").to_values("id")),
        )

    # Version 1: ids 0..49
    dc.read_values(id=list(range(50)), v=list(range(50)), session=test_session).save(
        "split_delta_no_ckpt"
    )
    train1, test1 = split()
    assert not (train1 & test1)
    assert train1 | test1 == set(range(50))

    # Version 2: modify existing rows (0..9) + add new rows (50..199)
    dc.read_values(
        id=list(range(200)),
        v=[i + (1000 if i < 10 else 0) for i in range(200)],
        session=test_session,
    ).save("split_delta_no_ckpt")
    train2, test2 = split()
    assert not (train2 & test2)
    assert train2 | test2 == set(range(200))
    # Existing rows stay in the exact same split (zero leakage even when modified)
    assert train1 <= train2
    assert test1 <= test2
    assert not (train1 & test2)
    assert not (test1 & train2)


@pytest.mark.parametrize(
    "source_key,result_key,rename",
    [
        (DeltaKey, DeltaKey, False),
        (DeltaKey | None, DeltaKey | None, False),
        (DeltaKey | None, ReorderedDeltaKey, True),
    ],
)
def test_delta_update_with_model_key_matches_fields_by_name(
    test_session, source_key, result_key, rename
):
    result_field = "result_key" if rename else "key"

    def source(keys, values):
        dc.read_values(
            key=keys,
            value=values,
            output={"key": source_key, "value": int},
            session=test_session,
        ).save("model_source")

    def generate(key, value):
        model = ReorderedDeltaKey if result_key is ReorderedDeltaKey else DeltaKey
        yield model(a=key.a, b=key.b), value

    def build(delta):
        return dc.read_dataset(
            "model_source",
            delta=delta,
            delta_on="key",
            delta_result_on=result_field,
            session=test_session,
        ).gen(generate, output={result_field: result_key, "value": int})

    keys = [DeltaKey(a=1, b="x"), DeltaKey(a=2, b="y"), DeltaKey(a=3, b="z")]
    source(keys, [10, 20, 30])
    build(True).save("model_result")
    source(keys[:2], [10, 50])
    result = build(True).save("model_result")

    def rows(chain):
        return sorted(
            (key.a, key.b, value) for key, value in chain.to_iter(result_field, "value")
        )

    assert rows(result) == rows(build(False)) == [(1, "x", 10), (2, "y", 50)]


def test_delta_update_with_model_key_of_different_fields_raises(test_session):
    def generate(key, value):
        yield IncompatibleDeltaKey(a=key.a, c=key.b), value

    def save():
        return (
            dc.read_dataset(
                "incompatible_source", delta=True, delta_on="key", session=test_session
            )
            .gen(generate, output={"key": IncompatibleDeltaKey, "value": int})
            .save("incompatible_result")
        )

    dc.read_values(key=[DeltaKey(a=1, b="x")], value=[10], session=test_session).save(
        "incompatible_source"
    )
    with pytest.raises(DataChainParamsError, match="same shape on both sides"):
        save()
    with pytest.raises(DatasetNotFoundError):
        test_session.catalog.get_dataset("incompatible_result")


def test_delta_save_without_result_key_explains_required_fields(test_session):
    dc.read_values(id=[1], session=test_session).save("missing_key_source")
    chain = (
        dc.read_dataset(
            "missing_key_source", delta=True, delta_on="id", session=test_session
        )
        .map(score=lambda id: id * 2, output=int)
        .select("score")
    )
    with pytest.raises(DataChainParamsError, match=r"delta_on.*delta_result_on"):
        chain.save("missing_key_result")


@pytest.mark.parametrize("operation", ["mutate", "select", "gen"])
def test_delta_rejects_chain_that_changes_the_key(test_session, operation):
    def generate(id, value):
        yield id * 10, value

    def build(delta_unsafe):
        chain = dc.read_dataset(
            "rewrite_source",
            delta=True,
            delta_on="id",
            delta_unsafe=delta_unsafe,
            session=test_session,
        )
        if operation == "mutate":
            return chain.mutate(id=C.id + 10)
        if operation == "select":
            return chain.select("value", id=C.id + 10)
        return chain.gen(generate, output={"id": int, "value": int})

    dc.read_values(id=[1, 2], value=[10, 20], session=test_session).save(
        "rewrite_source"
    )
    with pytest.raises(DataChainParamsError, match="change delta key 'id'"):
        build(delta_unsafe=False).save("rewrite_result")
    result = build(delta_unsafe=True).save("rewrite_result")
    assert sorted(result.to_values("id")) == (
        [10, 20] if operation == "gen" else [11, 12]
    )


def test_delta_gen_reports_the_key_column_that_changed(test_session):
    def generate(id, ts):
        yield id, ts + 1

    dc.read_values(id=[1], ts=[10], session=test_session).save("composite_key_source")
    chain = dc.read_dataset(
        "composite_key_source",
        delta=True,
        delta_on=["id", "ts"],
        session=test_session,
    ).gen(generate, output={"id": int, "ts": int})

    with pytest.raises(DataChainParamsError, match="change delta key 'ts'"):
        chain.save("composite_key_result")


@pytest.mark.parametrize("operation", ["mutate", "select"])
@pytest.mark.parametrize("name", ["file.path", "file__path"])
def test_delta_rejects_changing_a_nested_key(test_session, operation, name):
    dc.read_values(file=[File(path="a")], session=test_session).save("nested_source")
    chain = dc.read_dataset(
        "nested_source", delta=True, delta_on="file.path", session=test_session
    )

    with pytest.raises(DataChainParamsError, match="change delta key"):
        getattr(chain, operation)(**{name: "changed"})


@pytest.mark.parametrize("rename", [False, True])
def test_delta_preserves_nested_keys_when_copying_columns(test_session, rename):
    dc.read_values(file=[File(path="a", size=1)], session=test_session).save(
        "nested_source"
    )
    chain = dc.read_dataset(
        "nested_source",
        delta=True,
        delta_on="file.path",
        delta_result_on="result_path" if rename else None,
        session=test_session,
    )
    if rename:
        chain = chain.mutate(result_path=C("file.path"))
    else:
        chain = chain.mutate(file__size=C("file.size") + 1)

    result = chain.save("nested_result")

    assert result.to_values("result_path" if rename else "file.path") == ["a"]
    if not rename:
        assert result.to_values("file.size") == [2]


@pytest.mark.parametrize("source_missing", [False, True])
def test_delta_gen_rejects_changing_model_key_presence(test_session, source_missing):
    source = None if source_missing else NullableDeltaKey()

    def generate(key):
        yield NullableDeltaKey() if key is None else None

    dc.read_values(
        key=[source], output={"key": NullableDeltaKey | None}, session=test_session
    ).save("presence_source")
    chain = dc.read_dataset(
        "presence_source", delta=True, delta_on="key", session=test_session
    ).gen(generate, output={"key": NullableDeltaKey | None})

    with pytest.raises(DataChainParamsError, match="change delta key 'key'"):
        chain.save("presence_result")


def test_delta_gen_preserves_presence_when_renaming_model_types(test_session):
    class ResultKey(DataModel):
        a: int | None = None

    def generate(key):
        yield None if key is None else ResultKey(a=key.a)

    dc.read_values(
        key=[None, NullableDeltaKey()],
        output={"key": NullableDeltaKey | None},
        session=test_session,
    ).save("presence_source")
    result = (
        dc.read_dataset(
            "presence_source",
            delta=True,
            delta_on="key",
            delta_result_on="result_key",
            session=test_session,
        )
        .gen(generate, output={"result_key": ResultKey | None})
        .save("presence_result")
    )

    keys = result.to_values("result_key")
    assert len(keys) == 2
    assert sum(key is None for key in keys) == 1
    assert sum(isinstance(key, ResultKey) and key.a is None for key in keys) == 1


def test_delta_allows_changing_a_source_field_after_preserving_its_key(test_session):
    dc.read_values(file=[File(path="a")], session=test_session).save("renamed_source")
    result = (
        dc.read_dataset(
            "renamed_source",
            delta=True,
            delta_on="file.path",
            delta_result_on="source_path",
            session=test_session,
        )
        .mutate(source_path=C("file.path"))
        .mutate(file__path="out/a")
        .save("renamed_result")
    )

    assert result.to_list("source_path", "file.path") == [("a", "out/a")]


def test_delta_rejects_simultaneous_preserve_and_overwrite_in_mutate(test_session):
    dc.read_values(file=[File(path="a"), File(path="b")], session=test_session).save(
        "sim_source"
    )
    raw = dc.read_dataset(
        "sim_source",
        delta=True,
        delta_on="file.path",
        delta_result_on="out_path",
        session=test_session,
    )
    with pytest.raises(DataChainParamsError, match="can't change delta key"):
        raw.mutate(out_path=C("file.path"), file__path="out/a")


def test_delta_rejects_changing_source_key_before_preserving_result_key(test_session):
    dc.read_values(uid=[1, 2], val=["a", "b"], session=test_session).save("uid_source")
    raw_uid = dc.read_dataset(
        "uid_source",
        delta=True,
        delta_on="uid",
        delta_result_on="out_uid",
        session=test_session,
    )
    with pytest.raises(DataChainParamsError, match="can't change delta key"):
        raw_uid.mutate(uid=C("uid") + 100)
    with pytest.raises(DataChainParamsError, match="can't change delta key"):
        raw_uid.fill_map(where=C("uid") > 0, uid=lambda uid: uid + 100)

    def build():
        return (
            dc.read_dataset(
                "file_key_source",
                delta=True,
                delta_on="file.path",
                delta_result_on="out_path",
                session=test_session,
            )
            .settings(prefetch=0)
            .mutate(out_path=C("file.path"))
            .fill_map(
                where=C("file.size") >= 0,
                file=lambda file: File(path=f"out/{file.path}", size=file.size),
            )
            .save("file_key_result")
        )

    dc.read_values(
        file=[File(path="a", size=1), File(path="b", size=2)], session=test_session
    ).save("file_key_source")
    raw = dc.read_dataset(
        "file_key_source",
        delta=True,
        delta_on="file.path",
        delta_result_on="out_path",
        session=test_session,
    )
    with pytest.raises(DataChainParamsError, match="can't change delta key"):
        raw.mutate(file__path="out/changed")
    with pytest.raises(DataChainParamsError, match="can't change delta key"):
        raw.fill_map(
            where=C("file.size") >= 0,
            file=lambda file: File(path=f"out/{file.path}", size=file.size),
        )

    first = build()
    assert first.order_by("out_path").to_list("out_path", "file.path") == [
        ("a", "out/a"),
        ("b", "out/b"),
    ]

    dc.read_values(file=[File(path="a", size=1)], session=test_session).save(
        "file_key_source"
    )
    second = build()
    assert second.order_by("out_path").to_list("out_path", "file.path") == [
        ("a", "out/a")
    ]


@pytest.mark.parametrize("changed", [False, True])
def test_delta_gen_keeps_keys_in_file_rows(test_session, changed):
    def generate(file):
        yield FileRow(source=file.source, path="changed" if changed else file.path)

    dc.read_values(
        file=[File(source="s3://bucket", path="a")], session=test_session
    ).save("file_row_source")
    chain = (
        dc.read_dataset(
            "file_row_source", delta=True, delta_on="file.path", session=test_session
        )
        .settings(prefetch=0)
        .gen(generate, output={"file": File})
    )

    if changed:
        with pytest.raises(DataChainParamsError, match="change delta key"):
            chain.save("file_row_result")
    else:
        assert chain.save("file_row_result").to_values("file.path") == ["a"]


@pytest.mark.parametrize(
    "uris,client_config,on,compare,expected",
    [
        (["gs://b/d/"], {}, DEFAULT_DELTA_ON, None, "gcs"),
        (["gs://b/d/"], {"version_aware": True}, DEFAULT_DELTA_ON, None, "gcs"),
        (
            ["gs://b/d/"],
            {"version_aware": False},
            DEFAULT_DELTA_ON,
            None,
            "gcs_unversioned",
        ),
        (
            ["gs://b1/d/", "gs://b2/d/"],
            {},
            DEFAULT_DELTA_ON,
            None,
            "gcs_multi",
        ),
        (
            ["gs://b1/d/", "gs://b2/d/"],
            {"version_aware": False},
            DEFAULT_DELTA_ON,
            None,
            "gcs_multi_unversioned",
        ),
        (["gs://b/d/", "s3://b/d/"], {}, DEFAULT_DELTA_ON, None, "default"),
        (["s3://b/d/"], {}, DEFAULT_DELTA_ON, None, "default"),
        (["gs://b/d/"], {}, "file.path", None, "default"),
        (["gs://b/d/"], {}, DEFAULT_DELTA_ON, "file.etag", "default"),
    ],
)
def test_delta_keys_on_gcs_follow_generation(
    uris, client_config, on, compare, expected
):
    keys = {
        "gcs": (("file.path", "file.version"), "file.size", False),
        "gcs_unversioned": ("file.path", ("file.size", "file.etag"), True),
        "gcs_multi": (
            ("file.source", "file.path", "file.version"),
            "file.size",
            False,
        ),
        "gcs_multi_unversioned": (
            ("file.source", "file.path"),
            ("file.size", "file.etag"),
            True,
        ),
        "default": (on, compare, False),
    }
    assert _delta_keys(uris, client_config, on, compare) == keys[expected]


def test_explicit_gcs_delta_key_is_not_rewritten():
    explicit = tuple(DEFAULT_DELTA_ON)
    assert _delta_keys(["gs://b/"], {}, explicit, None)[0] == explicit


def test_gcs_delta_result_mapping_preserves_default_key():
    right_on = ("renamed.path", "renamed.etag", "renamed.version")
    assert _delta_keys(["gs://b/"], {}, DEFAULT_DELTA_ON, None, right_on) == (
        tuple(DEFAULT_DELTA_ON),
        None,
        False,
    )


def test_explicit_gcs_delta_comparison_does_not_enable_md5():
    assert _delta_keys(
        ["gs://b/"], {"version_aware": False}, "file.path", ("file.size", "file.etag")
    ) == ("file.path", ("file.size", "file.etag"), False)


@pytest.mark.parametrize("cloud_type", ["gs"], indirect=True)
@pytest.mark.parametrize("version_aware", [True], indirect=True)
def test_delta_from_gcs_reprocesses_new_generations(cloud_test_catalog_upload):
    ctc = cloud_test_catalog_upload
    uri = f"{ctc.src_uri}/delta-{uuid.uuid4().hex[:8]}/"
    File.upload(b"1", uri + "a.txt", ctc.catalog)
    File.upload(b"2", uri + "b.txt", ctc.catalog)
    processed = []

    def size(file: File) -> int:
        processed.append(file.name)
        return file.size

    def run():
        chain = dc.read_storage(uri, update=True, delta=True, session=ctc.session)
        return chain.map(n=size).save("gcs_delta")

    run()
    assert sorted(processed) == ["a.txt", "b.txt"]
    processed.clear()
    run()
    assert processed == []
    File.upload(b"22", uri + "b.txt", ctc.catalog)
    processed.clear()
    assert sorted(run().to_values("n")) == [1, 2]
    assert processed == ["b.txt"]


@pytest.mark.parametrize("cloud_type", ["gs"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
@pytest.mark.parametrize("explicit_client_config", [False, True])
def test_delta_from_gcs_without_versions_uses_md5(
    cloud_test_catalog_upload, explicit_client_config
):
    ctc = cloud_test_catalog_upload
    uri = f"{ctc.src_uri}/delta-unver-{uuid.uuid4().hex[:8]}/"
    File.upload(b"1", uri + "a.txt", ctc.catalog)
    File.upload(b"2", uri + "b.txt", ctc.catalog)
    processed = []
    read_kwargs: dict[str, Any] = (
        {"client_config": {**ctc.catalog.client_config, "version_aware": False}}
        if explicit_client_config
        else {"versions": False}
    )

    def text(file: File) -> str:
        processed.append(file.name)
        return file.read_text()

    def run():
        chain = dc.read_storage(
            uri, update=True, delta=True, session=ctc.session, **read_kwargs
        )
        return chain.map(t=text).save("gcs_delta_unver")

    run()
    assert sorted(processed) == ["a.txt", "b.txt"]
    processed.clear()
    # Re-uploading a.txt preserves its MD5; same-size overwrite of b.txt changes it.
    File.upload(b"1", uri + "a.txt", ctc.catalog)
    File.upload(b"3", uri + "b.txt", ctc.catalog)
    assert sorted(run().to_values("t")) == ["1", "3"]
    assert processed == ["b.txt"]


@pytest.mark.parametrize("cloud_type", ["gs"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
def test_gcs_metadata_mutation_skips_delta_and_allows_unpinned_reads(
    cloud_test_catalog_upload,
):
    from urllib.parse import quote

    import requests

    ctc = cloud_test_catalog_upload
    uri = f"{ctc.src_uri}/delta-meta-{uuid.uuid4().hex[:8]}/"
    File.upload(b"hello", uri + "a.txt", ctc.catalog)
    File.upload(b"world", uri + "b.txt", ctc.catalog)

    processed: list[str] = []

    def text(file: File) -> str:
        processed.append(file.name)
        return file.read_text()

    def run():
        return (
            dc.read_storage(
                uri, update=True, delta=True, versions=False, session=ctc.session
            )
            .settings(cache=False, prefetch=0)
            .map(t=text)
            .save("gcs_meta_delta")
        )

    first = run()
    assert sorted(processed) == ["a.txt", "b.txt"]
    (a_file,) = first.filter(C("file.path").glob("*a.txt")).to_values("file")
    assert a_file.version == ""
    assert a_file.md5 != ""

    # Mutate custom metadata on a.txt via the GCS JSON API.
    endpoint = ctc.client_config["endpoint_url"].rstrip("/")
    bucket = a_file.source.removeprefix("gs://")
    obj_url = f"{endpoint}/storage/v1/b/{bucket}/o/{quote(a_file.path, safe='')}"
    before = requests.get(obj_url, timeout=10).json()
    patched = requests.patch(
        obj_url, json={"metadata": {"custom": "edited"}}, timeout=10
    )
    patched.raise_for_status()
    after = patched.json()
    assert after["metadata"]["custom"] == "edited"
    assert after["md5Hash"] == before["md5Hash"]

    # Unpinned reads on the previously listed File (and even with a stale etag, as real
    # GCS changes etag on metadata edits) still succeed via MD5.
    assert a_file.read_bytes() == b"hello"
    with a_file.open("rb") as f:
        assert f.read() == b"hello"

    stale_etag_file = a_file.model_copy(update={"etag": "stale-etag-before-meta-edit"})
    stale_etag_file._set_stream(ctc.catalog)
    assert stale_etag_file.read_bytes() == b"hello"
    with stale_etag_file.open("rb") as f:
        assert f.read() == b"hello"

    # delta=True skips reprocessing after a metadata-only edit.
    processed.clear()
    run()
    assert processed == []

    # Same-size overwrite changes MD5: unpinned reads fail and delta reprocesses.
    File.upload(b"HELLO", uri + "a.txt", ctc.catalog)
    with pytest.raises(FileNotFoundError, match="md5 was"):
        a_file.read_bytes()
    with pytest.raises(FileNotFoundError, match="md5 was"):
        with a_file.open("rb") as f:
            f.read()

    processed.clear()
    assert sorted(run().to_values("t")) == ["HELLO", "world"]
    assert processed == ["a.txt"]


@pytest.mark.parametrize("versions", [False, True])
def test_multi_bucket_gcs_delta_retains_unchanged_same_path(
    test_session, monkeypatch, versions
):
    from datachain.client.gcs import GCSClient
    from datachain.lib.listing import file_row

    bucket_files = {
        "gs://bucket-aa": [
            File(
                source="gs://bucket-aa",
                path="p",
                size=1,
                version="1" if versions else "",
                etag="ea1",
                md5="ma1",
            )
        ],
        "gs://bucket-bb": [
            File(
                source="gs://bucket-bb",
                path="p",
                size=1,
                version="1" if versions else "",
                etag="eb1",
                md5="mb1",
            )
        ],
    }

    async def scan(self, *args, **kwargs):
        yield [file_row(f) for f in bucket_files[self.uri]]

    monkeypatch.setattr(GCSClient, "scandir", scan)
    processed: list[tuple[str, str]] = []

    def tag(file: File) -> str:
        processed.append((file.source, file.path))
        return f"{file.source}:{file.etag}"

    ds_name = f"multi_gcs_delta_{int(versions)}"

    def run():
        return (
            dc.read_storage(
                ["gs://bucket-aa/", "gs://bucket-bb/"],
                versions=versions,
                update=True,
                anon=True,
                delta=True,
                delta_unsafe=True,
                session=test_session,
            )
            .settings(prefetch=0)
            .map(label=tag)
            .save(ds_name)
        )

    first = run()
    assert sorted(first.to_list("file.source", "file.path", "label")) == [
        ("gs://bucket-aa", "p", "gs://bucket-aa:ea1"),
        ("gs://bucket-bb", "p", "gs://bucket-bb:eb1"),
    ]
    assert sorted(processed) == [("gs://bucket-aa", "p"), ("gs://bucket-bb", "p")]

    # Change only bucket-aa's 'p'; bucket-bb's 'p' must be retained untouched.
    bucket_files["gs://bucket-aa"] = [
        File(
            source="gs://bucket-aa",
            path="p",
            size=2,
            version="2" if versions else "",
            etag="ea2",
            md5="ma2",
        )
    ]
    processed.clear()
    second = run()
    assert processed == [("gs://bucket-aa", "p")]
    assert sorted(second.to_list("file.source", "file.path", "label")) == [
        ("gs://bucket-aa", "p", "gs://bucket-aa:ea2"),
        ("gs://bucket-bb", "p", "gs://bucket-bb:eb1"),
    ]

    # An existing projected result lacking file.source fails validation cleanly.
    dc.read_storage(
        ["gs://bucket-aa/", "gs://bucket-bb/"],
        versions=versions,
        anon=True,
        session=test_session,
    ).select("file.path", "file.etag", "file.version").save(f"{ds_name}_no_src")
    with pytest.raises(DataChainParamsError, match="Delta keys must be present"):
        (
            dc.read_storage(
                ["gs://bucket-aa/", "gs://bucket-bb/"],
                versions=versions,
                update=True,
                anon=True,
                delta=True,
                delta_unsafe=True,
                session=test_session,
            )
            .select("file.path", "file.etag", "file.version")
            .save(f"{ds_name}_no_src")
        )


def _make_stored_legacy_file_partial(session, ds_name: str) -> None:
    """Rewrite a saved dataset's FilePartial_* metadata to match a pre-upgrade
    writer (no excluded_added_fields, distinct legacy partial name)."""
    from datachain.lib.model_store import ModelStore

    ds = session.catalog.get_dataset(ds_name, versions=None)
    ver = ds.get_version(ds.latest_version)
    schema = dict(ver.feature_schema)
    raw_ct = dict(schema.get("_custom_types", {}))
    renamed: dict[str, str] = {}
    new_ct: dict[str, Any] = {}
    for type_name, entry in raw_ct.items():
        if isinstance(entry, dict) and entry.get("excluded_added_fields"):
            clean = {k: v for k, v in entry.items() if k != "excluded_added_fields"}
            base_name, ver_num = ModelStore.parse_name_version(type_name)
            legacy_name = f"FilePartial_legacy{len(new_ct)}@v{ver_num}"
            clean["name"] = legacy_name
            clean["partial_fingerprint"] = f"legacy{len(new_ct)}"
            renamed[type_name] = legacy_name
            new_ct[legacy_name] = clean
            if (existing := ModelStore.get(base_name, ver_num)) is not None:
                ModelStore.remove(existing)
        else:
            new_ct[type_name] = entry
    for sig, val in list(schema.items()):
        if isinstance(val, str):
            for old_name, legacy_name in renamed.items():
                val = val.replace(old_name, legacy_name)
            schema[sig] = val
    schema["_custom_types"] = new_ct
    session.catalog.metastore.update_dataset_version(
        ds, ds.latest_version, feature_schema=schema
    )


def test_union_and_delta_with_legacy_file_partial_select_except(test_session):
    from datachain.query.dataset import UnionSchemaMismatchError

    (
        dc.read_values(
            file=[File(source="gs://b", path="a.txt", size=5, etag="e1", md5="drop")],
            opt_file=[None],
            val=[1],
            output={"file": File, "opt_file": File | None, "val": int},
            session=test_session,
        )
        .select_except(
            "file.location",
            "file.md5",
            "file.is_deleted",
            "opt_file.location",
            "opt_file.md5",
            "opt_file.is_deleted",
        )
        .save("old_partial_ds")
    )
    _make_stored_legacy_file_partial(test_session, "old_partial_ds")
    old_partial = dc.read_dataset("old_partial_ds", session=test_session)

    new_partial = dc.read_values(
        file=[
            File(
                source="gs://b",
                path="b.txt",
                size=6,
                etag="e2",
                md5="m2",
                is_deleted=True,
            )
        ],
        opt_file=[File(source="gs://b", path="o.txt", size=3, etag="eo", md5="mo")],
        val=[2],
        output={"file": File, "opt_file": File | None, "val": int},
        session=test_session,
    ).select_except("file.location", "opt_file.location")

    for merged in (old_partial.union(new_partial), new_partial.union(old_partial)):
        rows = merged.order_by("val").to_list(
            "val",
            "file.md5",
            "file.is_deleted",
            "opt_file.md5",
            "opt_file.is_deleted",
        )
        assert rows == [(1, "", False, None, None), (2, "m2", True, "mo", False)]

    # Explicit modern select_except("file.md5") or ("file.is_deleted") must NOT
    # silently widen in union().
    modern_full = dc.read_values(
        file=[
            File(
                source="gs://b",
                path="m.txt",
                size=0,
                version="deleted:2",
                etag="em",
                md5="mm",
                is_latest=False,
                is_deleted=True,
            )
        ],
        session=test_session,
    )
    for dropped in ("file.md5", "file.is_deleted"):
        modern_dropped = modern_full.select_except(dropped)
        with pytest.raises(UnionSchemaMismatchError):
            modern_dropped.union(modern_full)
        with pytest.raises(UnionSchemaMismatchError):
            modern_full.union(modern_dropped)
        saved_dropped = modern_dropped.save(f"modern_no_{dropped.split('.')[1]}_ds")
        with pytest.raises(UnionSchemaMismatchError):
            dc.read_dataset(saved_dropped.name, session=test_session).union(modern_full)

    # Missing a non-added File column still fails union().
    missing_size = dc.read_values(
        file=[File(source="gs://b", path="c.txt", size=1, etag="e3", md5="m3")],
        opt_file=[None],
        val=[3],
        output={"file": File, "opt_file": File | None, "val": int},
        session=test_session,
    ).select_except("file.location", "file.size", "opt_file.location")
    with pytest.raises(UnionSchemaMismatchError):
        old_partial.union(missing_size)

    # Delta pipeline with pre-upgrade select_except("file.location") upgrades smoothly.
    src_name = "partial_delta_src"
    res_name = "partial_delta_res"
    dc.read_values(
        file=[File(source="gs://b", path="a.txt", size=5, etag="e1", md5="drop")],
        session=test_session,
    ).save(src_name)
    _strip_file_md5_from_stored_dataset(test_session, src_name)
    (
        dc.read_dataset(
            src_name, delta=True, delta_on="file.path", session=test_session
        )
        .select_except("file.location", "file.md5", "file.is_deleted")
        .save(res_name)
    )
    _make_stored_legacy_file_partial(test_session, res_name)

    dc.read_values(
        file=[
            File(source="gs://b", path="a.txt", size=5, etag="e1", md5="m1"),
            File(source="gs://b", path="b.txt", size=6, etag="e2", md5="m2"),
        ],
        session=test_session,
    ).save(src_name)
    processed: list[str] = []

    def mark(file: File) -> str:
        processed.append(file.path)
        return file.path

    updated = (
        dc.read_dataset(
            src_name, delta=True, delta_on="file.path", session=test_session
        )
        .settings(prefetch=0)
        .map(tag=mark)
        .select_except("file.location", "tag")
        .save(res_name)
    )
    # Legacy src lacked file__md5: default compare skips reprocessing unchanged a.txt!
    assert processed == ["b.txt"]
    assert updated.order_by("file.path").to_list(
        "file.path", "file.md5", "file.is_deleted"
    ) == [
        ("a.txt", "", False),
        ("b.txt", "m2", False),
    ]


def test_delta_modern_empty_to_populated_md5_replays_filtered_rows(test_session):
    dc.read_values(
        file=[File(source="gs://b", path="p", size=5, etag="e1", md5="")],
        session=test_session,
    ).save("modern_delta_md5_src")
    (
        dc.read_dataset(
            "modern_delta_md5_src",
            delta=True,
            delta_on="file.path",
            session=test_session,
        )
        .filter(C("file.md5") != "")
        .save("modern_delta_md5_out")
    )
    dc.read_values(
        file=[File(source="gs://b", path="p", size=5, etag="e1", md5="abc")],
        session=test_session,
    ).save("modern_delta_md5_src")
    res = (
        dc.read_dataset(
            "modern_delta_md5_src",
            delta=True,
            delta_on="file.path",
            session=test_session,
        )
        .filter(C("file.md5") != "")
        .save("modern_delta_md5_out")
    )
    assert res.to_list("file.path", "file.md5") == [("p", "abc")]


def test_delta_rebuilds_unrelated_existing_result_dataset(test_session):
    dc.read_values(legacy=[1], session=test_session).save("unrelated_target")
    dc.read_values(id=[7], session=test_session).save("unrelated_src")
    rebuilt = dc.read_dataset(
        "unrelated_src", delta=True, delta_on="id", session=test_session
    ).save("unrelated_target")
    assert rebuilt.to_values("id") == [7]


def test_single_bucket_gcs_delta_allows_legacy_result_without_file_source(
    test_session, monkeypatch
):
    from datachain.client.gcs import GCSClient
    from datachain.lib.listing import file_row

    files = [
        File(source="gs://single-bkt", path="a.txt", size=1, version="1", etag="e1")
    ]

    async def scan(self, *args, **kwargs):
        yield [file_row(f) for f in files]

    monkeypatch.setattr(GCSClient, "scandir", scan)

    def run():
        return (
            dc.read_storage(
                "gs://single-bkt/",
                update=True,
                anon=True,
                delta=True,
                session=test_session,
            )
            .select("file.path", "file.etag", "file.version")
            .save("single_bkt_no_src")
        )

    first = run()
    assert first.to_values("file.path") == ["a.txt"]

    files.append(
        File(source="gs://single-bkt", path="b.txt", size=2, version="2", etag="e2")
    )
    second = run()
    assert sorted(second.to_values("file.path")) == ["a.txt", "b.txt"]


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"delta_on": "file.path", "delta_compare": ("file.size", "file.etag")},
        {"delta_on": ("file.path", "file.etag", "file.version")},
        {"delta_result_on": ("renamed.path", "renamed.etag", "renamed.version")},
    ],
)
@pytest.mark.parametrize("content_changed", [False, True])
def test_gcs_delta_preserves_explicit_etag_options(
    test_session, monkeypatch, options, content_changed
):
    from datachain.client.gcs import GCSClient
    from datachain.lib.listing import file_row

    files = [
        File(source="gs://delta-options", path=name, size=1, etag="old", md5="same")
        for name in ["a.txt", "b.txt"]
    ]

    async def scan(self, *args, **kwargs):
        yield [file_row(file) for file in files]

    monkeypatch.setattr(GCSClient, "scandir", scan)
    processed = []

    def measure(file: File) -> int:
        processed.append(file.path)
        return file.size

    def run():
        chain = dc.read_storage(
            "gs://delta-options/",
            versions=False,
            anon=True,
            delta=True,
            update=True,
            session=test_session,
            **options,
        ).settings(prefetch=0)
        signal = "renamed" if "delta_result_on" in options else "file"
        if signal == "renamed":
            chain = chain.mutate(renamed=C.file)
        return chain.map(n=measure, params=signal).save("etag_options")

    run()
    processed.clear()
    files[0] = files[0].model_copy(update={"etag": "metadata-update"})
    if content_changed:
        files[1] = files[1].model_copy(update={"etag": "new", "md5": "new-content"})
    assert run().count() == 2
    expected = (["a.txt"] if options else []) + (["b.txt"] if content_changed else [])
    assert sorted(processed) == expected


def _strip_file_md5_from_stored_dataset(
    session,
    name: str,
    *,
    namespace: str | None = None,
    project: str | None = None,
    legacy_schema_v1: bool = False,
) -> None:
    """Simulate a dataset saved before File.md5 existed by dropping *__md5 columns
    from the warehouse table and removing them from metastore schema metadata."""
    import json

    import sqlalchemy as sa

    catalog = session.catalog
    ds = catalog.get_dataset(
        name,
        namespace_name=namespace,
        project_name=project,
        versions=None,
        include_incomplete=False,
    )
    ver = ds.get_version(ds.latest_version)
    table_name = catalog.warehouse.dataset_table_name(ds, ds.latest_version)
    db = catalog.warehouse.db

    added_cols = set(File._ADDED_COLUMNS)
    added_suffixes = tuple(f"__{c}" for c in added_cols)
    all_cols = [c.name for c in db.get_table(table_name).columns]
    drop_cols = [c for c in all_cols if c.endswith(added_suffixes)]
    if drop_cols:
        if db.dialect.name == "duckdb":
            keep = ", ".join(f'"{c}"' for c in all_cols if c not in drop_cols)
            pq_path = db.parquet_path_for_table(table_name)
            if pq_path:
                tmp_pq = f"{pq_path}.strip.tmp"
                db.execute_str(
                    f"COPY (SELECT {keep} FROM read_parquet("  # noqa: S608
                    f"'{pq_path}', hive_partitioning=false)) "
                    f"TO '{tmp_pq}' (FORMAT PARQUET)"
                )
                os.replace(tmp_pq, pq_path)
            else:
                for col in drop_cols:
                    db.execute_str(f'ALTER TABLE "{table_name}" DROP COLUMN "{col}"')
        else:
            for col in drop_cols:
                db.execute_str(f'ALTER TABLE "{table_name}" DROP COLUMN "{col}"')

    if table_name in db.metadata.tables:
        db.metadata.remove(db.metadata.tables[table_name])

    mt_db = catalog.metastore.db
    dv_t = catalog.metastore._datasets_versions
    d_t = catalog.metastore._datasets
    (raw_schema,) = mt_db.execute(
        sa.select(dv_t.c.schema).where(dv_t.c.id == ver.id)
    ).fetchone()
    new_schema = {
        k: v
        for k, v in json.loads(raw_schema).items()
        if not k.endswith(added_suffixes)
    }
    new_feature_schema = dict(ver.feature_schema)
    if "_custom_types" in new_feature_schema:
        cts = dict(new_feature_schema["_custom_types"])
        for ct_name, ct_val in list(cts.items()):
            if ct_name.startswith("File@"):
                ct_copy = dict(ct_val)
                ct_copy["fields"] = {
                    k: v
                    for k, v in ct_copy.get("fields", {}).items()
                    if k not in added_cols
                }
                if "hidden_fields" in ct_copy:
                    ct_copy["hidden_fields"] = [
                        f for f in ct_copy["hidden_fields"] if f not in added_cols
                    ]
                if legacy_schema_v1:
                    cts[ct_name] = ct_copy["fields"]
                else:
                    cts[ct_name] = ct_copy
        new_feature_schema["_custom_types"] = cts

    mt_db.execute(
        sa.update(dv_t)
        .where(dv_t.c.id == ver.id)
        .values(
            schema=json.dumps(new_schema),
            feature_schema=json.dumps(new_feature_schema),
        )
    )
    mt_db.execute(
        sa.update(d_t)
        .where(d_t.c.id == ds.id)
        .values(
            schema=json.dumps(new_schema),
            feature_schema=json.dumps(new_feature_schema),
        )
    )


class NullableEtagFile(File):
    etag: str | None = None  # type: ignore[assignment]


class NullablePathFile(File):
    path: str | None = None  # type: ignore[assignment]

    @model_validator(mode="after")
    def _normalize_path(self) -> Self:
        return self if self.path is None else super()._normalize_path()  # type: ignore[operator]


class LegacyFileHolder(DataModel):
    file: NullablePathFile | None


class Md5Info(DataModel):
    hex: str


class NestedMd5Document(DataModel):
    path: str
    md5: Md5Info


class CollidingFileHolder(DataModel):
    my: Md5Info | None = None
    my__file: NullablePathFile


class My__File(NullablePathFile):  # noqa: N801
    pass


def test_old_file_defaults_preserve_literal_names_and_nested_models(test_session):
    dc.read_values(
        holder=[CollidingFileHolder(my__file=NullablePathFile(path=None))],
        variant=[My__File(path=None)],
        doc=[NestedMd5Document(path="a", md5=Md5Info(hex="abc"))],
        output={
            "holder": CollidingFileHolder,
            "variant": My__File | int | None,
            "doc": NestedMd5Document,
        },
        session=test_session,
    ).save("literal_names")
    _strip_file_md5_from_stored_dataset(test_session, "literal_names")
    chain = dc.read_dataset("literal_names", session=test_session)
    assert chain.to_values("holder")[0].my__file.md5 == ""
    assert chain.to_values("variant")[0].md5 == ""
    result = chain.save("literal_names_copy")
    warehouse = test_session.catalog.warehouse
    name = warehouse.dataset_table_name(result.dataset, result.version)
    assert "doc__md5" not in warehouse.db.get_table(name).c


def test_old_nested_and_union_files_use_discriminators_for_defaults(test_session):
    present = NullablePathFile(path=None)
    dc.read_values(
        holder=[LegacyFileHolder(file=present), LegacyFileHolder(file=None), None],
        variant=[present, 7, None],
        output={
            "holder": LegacyFileHolder | None,
            "variant": NullablePathFile | int | None,
        },
        session=test_session,
    ).save("nullable_nested")
    _strip_file_md5_from_stored_dataset(test_session, "nullable_nested")
    chain = dc.read_dataset("nullable_nested", session=test_session)
    holders = chain.to_values("holder")
    assert holders[0].file.md5 == ""
    assert holders[1].file is None and holders[2] is None
    variants = chain.to_values("variant")
    assert variants[0].md5 == ""
    assert variants[1:] == [7, None]
    assert chain.to_values("holder.file.md5") == ["", None, None]


@pytest.mark.parametrize("optional", [False, True])
def test_old_file_with_nullable_path_keeps_md5_default(test_session, optional):
    dc.read_values(
        file=[NullablePathFile(source="s3://b", path=None), None]
        if optional
        else [NullablePathFile(source="s3://b", path=None)],
        output={"file": NullablePathFile | None if optional else NullablePathFile},
        session=test_session,
    ).save("nullable_path")
    _strip_file_md5_from_stored_dataset(test_session, "nullable_path")
    rows = dc.read_dataset("nullable_path", session=test_session).to_values("file")
    assert rows[0].path is None
    assert rows[0].md5 == ""
    if optional:
        assert rows[1] is None


def test_old_file_subclass_with_nullable_etag_reads_md5_default(test_session):
    dc.read_values(
        file=[NullableEtagFile(source="s3://b", path="a")], session=test_session
    ).save("nullable_etag")
    _strip_file_md5_from_stored_dataset(test_session, "nullable_etag")

    chain = dc.read_dataset("nullable_etag", session=test_session)
    assert [(f.md5, f.is_deleted) for f in chain.to_values("file")] == [("", False)]


@pytest.mark.parametrize("field", ["md5", "is_deleted"])
def test_union_with_saved_partial_file(test_session, field):
    chain = dc.read_values(
        file=[File(source="s3://b", path="a")], session=test_session
    ).select_except(f"file.{field}")
    assert chain.union(chain.save("partial")).count() == 2


def _assert_legacy_file_md5_exports(old, tmp_path, test_session, suffix: str) -> None:
    import pandas as pd

    df = old.to_pandas()
    assert df["file"]["md5"].tolist() == ["", ""]
    assert df["opt_file"]["md5"].iloc[0] == ""
    assert pd.isna(df["opt_file"]["md5"].iloc[1])

    pq_out = tmp_path / f"exp_{suffix}.parquet"
    old.to_parquet(pq_out)
    assert dc.read_parquet(pq_out, session=test_session).order_by("file.path").to_list(
        "file.md5", "opt_file.md5"
    ) == [("", ""), ("", None)]

    csv_out = tmp_path / f"exp_{suffix}.csv"
    old.to_csv(csv_out)
    assert csv_out.is_file() and len(csv_out.read_text().splitlines()) == 3

    json_out = tmp_path / f"exp_{suffix}.json"
    old.to_json(json_out)
    assert json_out.is_file()

    records = old.to_records()
    assert [(r["file__md5"], r["opt_file__md5"]) for r in records] == [
        ("", ""),
        ("", None),
    ]

    db_uri = f"sqlite:///{tmp_path / f'exp_{suffix}.db'}"
    old.to_database("legacy_export", db_uri)
    engine = sa.create_engine(db_uri)
    try:
        with engine.connect() as conn:
            db_rows = conn.execute(
                sa.text(
                    "SELECT file__md5, opt_file__md5 FROM legacy_export"
                    " ORDER BY file__path"
                )
            ).fetchall()
        assert db_rows == [("", ""), ("", None)]
    finally:
        engine.dispose()

    storage_out = tmp_path / f"out_storage_{suffix}"
    old.filter(C("file.path") == "hello.txt").to_storage(
        storage_out, placement="filename"
    )
    assert (storage_out / "hello.txt").read_text() == "hello world"


@pytest.mark.parametrize("legacy_schema_v1", [False, True])
def test_backward_compat_dataset_without_file_md5(
    test_session, tmp_path, legacy_schema_v1
):
    from datachain.diff import CompareStatus
    from datachain.lib.dc.listings import read_listing_dataset

    local_file = tmp_path / "hello.txt"
    local_file.write_text("hello world")
    local_etag = local_file.stat().st_mtime.hex()
    source_uri = f"file://{tmp_path}"

    ds_name = f"old_ds_{int(legacy_schema_v1)}"
    dc.read_values(
        file=[
            File(
                source="gs://b",
                path="a.txt",
                size=5,
                version="1",
                etag="e1",
                md5="should_be_dropped",
            ),
            File(
                source=source_uri,
                path="hello.txt",
                size=11,
                version="",
                etag=local_etag,
            ),
        ],
        opt_file=[
            File(source="gs://b", path="opt.txt", etag="eo"),
            None,
        ],
        output={"file": File, "opt_file": File | None},
        session=test_session,
    ).save(ds_name)

    _strip_file_md5_from_stored_dataset(
        test_session, ds_name, legacy_schema_v1=legacy_schema_v1
    )

    old = dc.read_dataset(ds_name, session=test_session).order_by("file.path")
    assert old.to_values("file.md5") == ["", ""]
    assert old.to_values("file.is_deleted") == [False, False]
    assert [f.md5 for f in old.to_values("file")] == ["", ""]
    assert [f.is_deleted for f in old.to_values("file")] == [False, False]
    opts = old.to_values("opt_file")
    assert opts[0] is not None and opts[0].md5 == "" and opts[0].is_deleted is False
    assert opts[1] is None
    assert old.to_values("opt_file.is_deleted") == [False, None]
    assert old.filter(C("file.md5") == "").count() == 2
    assert old.filter(C("file.is_deleted") == False).count() == 2  # noqa: E712
    assert old.order_by("file.md5", "file.path").to_values("file.path") == [
        "a.txt",
        "hello.txt",
    ]
    assert old.distinct("file.md5").count() == 1

    # Mutate, window (readable and db-name), and group_by over nullable opt_file.md5
    assert old.mutate(m=C("opt_file.md5")).order_by("file.path").to_values("m") == [
        "",
        None,
    ]
    for col_name in ("opt_file.md5", "opt_file__md5"):
        w = func.window(partition_by=col_name, order_by="file.path")
        assert old.mutate(rn=func.row_number().over(w)).order_by("file.path").to_values(
            "rn"
        ) == [1, 1]
    grouped = old.group_by(cnt=func.count(), partition_by="opt_file.md5").to_list(
        "opt_file.md5", "cnt"
    )
    assert set(grouped) == {("", 1), (None, 1)}

    _assert_legacy_file_md5_exports(
        old, tmp_path, test_session, str(int(legacy_schema_v1))
    )

    # Opening a file from the old dataset
    (hello_obj,) = old.filter(C("file.path") == "hello.txt").to_values("file")
    assert hello_obj.read_text() == "hello world"

    # Union (both arm orders), merge, subtract, file_diff with a new dataset
    new = dc.read_values(
        file=[
            File(
                source="gs://b",
                path="a.txt",
                size=5,
                version="1",
                etag="e1",
                md5="d41d8cd98f00b204e9800998ecf8427e",
            ),
            File(
                source=source_uri,
                path="hello.txt",
                size=11,
                version="",
                etag="e_local_changed",
            ),
        ],
        opt_file=[None, None],
        output={"file": File, "opt_file": File | None},
        session=test_session,
    ).save(f"new_ds_{int(legacy_schema_v1)}")

    assert old.union(new).count() == 4
    assert new.union(old).count() == 4
    assert old.merge(new, on="file.path").count() == 2
    assert old.subtract(new, on="file.path").count() == 0

    fdiff = new.file_diff(
        old, added=True, deleted=True, modified=True, same=True, status_col="diff"
    )
    assert dict(fdiff.to_list("file.path", "diff")) == {
        "a.txt": CompareStatus.SAME,
        "hello.txt": CompareStatus.MODIFIED,
    }

    # A delta pipeline saved before File.md5 does not reprocess unchanged files.
    src_name = f"old_delta_src_{int(legacy_schema_v1)}"
    out_name = f"old_delta_out_{int(legacy_schema_v1)}"
    processed: list[str] = []

    def record(file: File) -> str:
        processed.append(file.path)
        return file.path

    dc.read_values(
        file=[
            File(source="s3://b", path="a.txt", version="1", etag="e1"),
            File(source="s3://b", path="b.txt", version="1", etag="e2"),
        ],
        session=test_session,
    ).save(src_name)
    _strip_file_md5_from_stored_dataset(
        test_session, src_name, legacy_schema_v1=legacy_schema_v1
    )

    dc.read_dataset(src_name, delta=True, session=test_session).settings(
        prefetch=0
    ).map(res=record).save(out_name)
    _strip_file_md5_from_stored_dataset(
        test_session, out_name, legacy_schema_v1=legacy_schema_v1
    )
    assert sorted(processed) == ["a.txt", "b.txt"]

    # a.txt is unchanged, b.txt has a new etag: only b.txt is reprocessed.
    dc.read_values(
        file=[
            File(source="s3://b", path="a.txt", version="1", etag="e1"),
            File(source="s3://b", path="b.txt", version="1", etag="e2_mod"),
        ],
        session=test_session,
    ).save(src_name)
    processed.clear()
    updated = (
        dc.read_dataset(src_name, delta=True, session=test_session)
        .settings(prefetch=0)
        .map(res=record)
        .save(out_name)
    )
    assert processed == ["b.txt"]
    assert sorted(updated.to_values("file.path")) == ["a.txt", "b.txt"]

    # Cached listing without file__md5
    lst_name = "lst__gs://old_bucket/"
    ns = test_session.catalog.metastore.system_namespace_name
    proj = test_session.catalog.metastore.listing_project_name
    dc.read_values(
        file=[File(source="gs://old_bucket", path="x.txt", size=3, etag="ex")],
        session=test_session,
    ).settings(namespace=ns, project=proj).save(lst_name, listing=True)
    _strip_file_md5_from_stored_dataset(
        test_session, lst_name, namespace=ns, project=proj
    )
    lst_chain, _ = read_listing_dataset(lst_name, session=test_session)
    assert lst_chain.to_values("file.md5") == [""]
    assert lst_chain.to_values("file.is_deleted") == [False]

    dataset = test_session.catalog.get_dataset(
        lst_name, namespace_name=ns, project_name=proj, versions=None
    )
    test_session.catalog.metastore.update_dataset_version(
        dataset, dataset.latest_version, feature_schema={}
    )
    lst_chain, _ = read_listing_dataset(lst_name, session=test_session)
    assert lst_chain.to_values("file.md5") == [""]


def test_delta_gen_without_delta_on_column_in_udf_params(test_session):
    dc.read_values(
        a=[1, 2],
        key=[NullableDeltaKey(a=1), None],
        output={"a": int, "key": NullableDeltaKey | None},
        session=test_session,
    ).save("delta_gen_key_src")
    chain = (
        dc.read_dataset(
            "delta_gen_key_src",
            delta=True,
            delta_on="key",
            session=test_session,
        )
        .gen(
            lambda a: [(NullableDeltaKey(a=a) if a == 1 else None, a * 10)],
            output={"key": NullableDeltaKey | None, "b": int},
        )
        .save("delta_gen_key_out")
    )
    assert sorted(chain.to_values("b")) == [10, 20]


def test_delta_no_change_links_the_job_to_the_reused_version(test_session, monkeypatch):
    monkeypatch.setattr("datachain.query.session.is_script_run", lambda: False)
    metastore = test_session.catalog.metastore
    dc.read_values(id=[1, 2], session=test_session).save("delta_link_source")

    def run():
        reset_session_job_state()
        result = dc.read_dataset(
            "delta_link_source",
            session=test_session,
            delta=True,
            delta_on="id",
            delta_compare="id",
        ).save("delta_link_output")
        return result, test_session.get_or_create_job().id

    _, creator_id = run()
    result, job_id = run()

    assert job_id != creator_id
    assert result.version == "1.0.0"
    links = metastore._dataset_version_jobs
    rows = metastore.db.execute(
        sa.select(links.c.job_id, links.c.is_creator).where(
            links.c.dataset_version_id == result.dataset.get_version("1.0.0").id
        )
    )
    assert sorted((str(job), bool(creator)) for job, creator in rows) == sorted(
        [(creator_id, True), (job_id, False)]
    )
    assert result.dataset.get_version("1.0.0").job_id == creator_id


def test_delta_type_drift_replays_all_matched_rows(test_session):
    dc.read_values(k=[1, 2], v=[10, 20], session=test_session).save("delta_td_src")
    first = (
        dc.read_dataset("delta_td_src", delta=True, delta_on="k", session=test_session)
        .map(tag=lambda v: type(v).__name__, output=str)
        .select("k", "tag")
        .save("delta_td_out")
    )
    assert sorted(first.to_list("k", "tag")) == [(1, "int"), (2, "int")]

    dc.read_values(k=[1, 2], v=["10", "xx"], session=test_session).save("delta_td_src")
    second = (
        dc.read_dataset("delta_td_src", delta=True, delta_on="k", session=test_session)
        .map(tag=lambda v: type(v).__name__, output=str)
        .select("k", "tag")
        .save("delta_td_out")
    )
    assert sorted(second.to_list("k", "tag")) == [(1, "str"), (2, "str")]


def test_delta_respects_pinned_source_version(test_session):
    for val in (1, 2, 3):
        dc.read_values(k=[1], v=[val], session=test_session).save("delta_pin_src")

    first = dc.read_dataset(
        "delta_pin_src@1.0.0", delta=True, delta_on="k", session=test_session
    ).save("delta_pin_out")
    second = dc.read_dataset(
        "delta_pin_src@1.0.0", delta=True, delta_on="k", session=test_session
    ).save("delta_pin_out")
    assert first.to_list("k", "v") == [(1, 1)]
    assert second.to_list("k", "v") == [(1, 1)]
    assert second.version == "1.0.0"

    third = dc.read_dataset(
        "delta_pin_src@1.0.1", delta=True, delta_on="k", session=test_session
    ).save("delta_pin_out")
    assert third.to_list("k", "v") == [(1, 2)]
    assert third.version == "1.0.1"


def test_delta_empty_change_preserves_widened_nullable_column(test_session):
    dc.read_values(k=[1], v=[10], session=test_session).save("delta_widen_src")
    first = dc.read_dataset(
        "delta_widen_src",
        delta=True,
        delta_on="k",
        delta_compare="v",
        session=test_session,
    ).save("delta_widen_out")
    assert first.to_list("k", "v") == [(1, 10)]

    # Same row value for compared column, plus a new nullable column.
    dc.read_values(
        k=[1],
        v=[10],
        extra=[None],
        output={"k": int, "v": int, "extra": int | None},
        session=test_session,
    ).save("delta_widen_src")
    second = dc.read_dataset(
        "delta_widen_src",
        delta=True,
        delta_on="k",
        delta_compare="v",
        session=test_session,
    ).save("delta_widen_out")
    assert second.version == "1.0.1"
    assert second.to_list("k", "v", "extra") == [(1, 10, None)]


def test_delta_widened_empty_change_with_static_union_does_not_duplicate(test_session):
    dc.read_values(k=[1], v=[10], session=test_session).save("delta_wu_src")
    static = dc.read_values(k=[9], v=[90], session=test_session).save("delta_wu_static")
    first = (
        dc.read_dataset(
            "delta_wu_src",
            delta=True,
            delta_on="k",
            delta_compare="v",
            delta_unsafe=True,
            session=test_session,
        )
        .union(static)
        .save("delta_wu_out")
    )
    assert sorted(first.to_list("k", "v")) == [(1, 10), (9, 90)]

    dc.read_values(
        k=[1],
        v=[10],
        extra=[None],
        output={"k": int, "v": int, "extra": int | None},
        session=test_session,
    ).save("delta_wu_src")
    static2 = dc.read_values(
        k=[9],
        v=[90],
        extra=[None],
        output={"k": int, "v": int, "extra": int | None},
        session=test_session,
    ).save("delta_wu_static")
    second = (
        dc.read_dataset(
            "delta_wu_src",
            delta=True,
            delta_on="k",
            delta_compare="v",
            delta_unsafe=True,
            session=test_session,
        )
        .union(static2)
        .save("delta_wu_out")
    )
    assert sorted(second.to_list("k", "v", "extra")) == [
        (1, 10, None),
        (9, 90, None),
    ]


def test_delta_unpinned_reused_chain_refreshes_to_latest(test_session):
    dc.read_values(k=[1], v=[10], session=test_session).save("delta_unpin_src")
    unpinned = dc.read_dataset(
        "delta_unpin_src", delta=True, delta_on="k", session=test_session
    )
    unpinned.save("delta_unpin_out")

    dc.read_values(k=[1, 2], v=[10, 20], session=test_session).save("delta_unpin_src")
    dc.read_dataset(
        "delta_unpin_src", delta=True, delta_on="k", session=test_session
    ).save("delta_unpin_out")

    # Re-saving the earlier unpinned chain must not roll back v2.
    reused = unpinned.save("delta_unpin_out")
    assert sorted(reused.to_list("k", "v")) == [(1, 10), (2, 20)]


def test_delta_multiple_pins_same_source_falls_back_cleanly(test_session):
    dc.read_values(k=[1], v=[10], session=test_session).save("delta_mpin_src")
    dc.read_values(k=[2], v=[20], session=test_session).save("delta_mpin_src")

    def run():
        a = dc.read_dataset(
            "delta_mpin_src@1.0.0",
            delta=True,
            delta_on="k",
            delta_unsafe=True,
            session=test_session,
        )
        b = dc.read_dataset(
            "delta_mpin_src@1.0.1",
            delta=True,
            delta_on="k",
            delta_unsafe=True,
            session=test_session,
        )
        return a.union(b).save("delta_mpin_out")

    r1 = run()
    r2 = run()
    assert sorted(r1.to_list("k", "v")) == [(1, 10), (2, 20)]
    assert sorted(r2.to_list("k", "v")) == [(1, 10), (2, 20)]


def test_delta_missing_default_key_names_delta_on_in_error(test_session):
    dc.read_values(k=[1], v=[10], session=test_session).save("delta_nofile_src")
    with pytest.raises(
        DataChainParamsError,
        match=r"delta_on=\('file\.path', 'file\.etag', 'file\.version'\)",
    ):
        dc.read_dataset("delta_nofile_src", delta=True, session=test_session).save(
            "delta_nofile_out"
        )


@skip_if_not_sqlite
def test_delta_no_change_recomputes_when_external_output_deleted(
    tmp_dir, test_session, monkeypatch
):
    monkeypatch.setattr("datachain.query.session.is_script_run", lambda: False)
    dc.read_values(id=[1, 2], val=["a", "b"], session=test_session).save(
        "delta_ext_del_src"
    )
    out_dir = tmp_dir / "delta_runs"

    def run_delta():
        reset_session_job_state()
        return dc.read_dataset(
            "delta_ext_del_src",
            session=test_session,
            delta=True,
            delta_on="id",
            delta_compare="val",
        ).save("delta_ext_del_out", to=out_dir)

    first = run_delta()
    assert first.version == "1.0.0"
    backing = out_dir / "1.0.0.parquet"
    assert backing.exists()

    # Delete the backing external file while leaving the source dataset unchanged.
    backing.unlink()

    second = run_delta()
    assert second.version == "1.0.1"
    assert (out_dir / "1.0.1.parquet").exists()
    assert sorted(
        dc.read_dataset("delta_ext_del_out", session=test_session).to_list("id", "val")
    ) == [(1, "a"), (2, "b")]
