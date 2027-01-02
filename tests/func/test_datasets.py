import copy
import posixpath
import uuid
from collections import Counter
from unittest.mock import ANY

import pytest
import sqlalchemy as sa
from pydantic import create_model

import datachain as dc
from datachain.data_storage import JobQueryType, JobStatus
from datachain.data_storage.schema import DataTable
from datachain.dataset import DatasetDependencyType, DatasetStatus
from datachain.error import (
    ConcurrentDatasetModificationError,
    DatasetInvalidVersionError,
    DatasetNotFoundError,
)
from datachain.lib.data_model import DataModel
from datachain.lib.dataset_info import DatasetInfo
from datachain.lib.file import File
from datachain.lib.listing import parse_listing_uri
from datachain.lib.listing_info import ListingInfo
from datachain.lib.model_store import ModelStore
from datachain.query.dataset import DatasetQuery
from datachain.sql.types import Float32, Int, Int64
from tests.utils import assert_row_names, dataset_dependency_asdict, table_row_count


@pytest.mark.parametrize("model", [DatasetInfo, ListingInfo])
@pytest.mark.parametrize("legacy_version", [1, 2])
def test_saved_dataset_info_older_versions_are_readable(
    test_session, model, legacy_version
):
    excluded = {"dataset_uuid"} | ({"job_id"} if legacy_version == 1 else set())
    legacy = create_model(
        model.__name__,
        __base__=DataModel,
        **{
            name: (field.annotation, field)
            for name, field in model.model_fields.items()
            if name not in excluded
        },
    )
    ModelStore.remove(legacy)
    legacy._version = legacy_version
    ModelStore.register(legacy)
    value = legacy(
        name="inventory",
        namespace="local",
        project="local",
        **({"job_id": "recorded-job"} if legacy_version == 2 else {}),
    )
    dc.read_values(dataset=[value], session=test_session).save("legacy_info")
    ModelStore.remove(legacy)
    ModelStore.register(model)

    row = dc.read_dataset("legacy_info", session=test_session).to_values("dataset")[0]

    assert row.name == "inventory"
    assert set(type(row).model_fields) == set(legacy.model_fields)
    if legacy_version == 2:
        assert row.job_id == "recorded-job"


@pytest.fixture
def old_new_projects(test_session):
    metastore = test_session.catalog.metastore
    metastore.create_project("old", "old")
    metastore.create_project("new", "new")


FILE_SCHEMA = {
    f"file__{name}": _type if _type != Int else Int64
    for name, _type in File._datachain_column_types.items()
}


def add_column(engine, table_name, column, catalog):
    # Simple method that adds new column to a table, with default value if specified
    column_name = column.compile(dialect=engine.dialect)
    column_type = column.type.compile(engine.dialect)
    query_str = f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_type}"
    if column.default:
        query_str += f" DEFAULT {column.default.arg}"
    catalog.warehouse.db.execute_str(query_str)


@pytest.fixture
def saved_dataset(test_session):
    name = uuid.uuid4().hex
    chain = dc.read_values(val=[1, 2, 3, 4], session=test_session).save(name)
    catalog = test_session.catalog
    return catalog.update_dataset(
        chain.dataset,
        description="test dataset",
        attrs=["test", "dataset"],
    )


@pytest.fixture
def warehouse_access_forbidden(test_session):
    catalog = test_session.catalog
    original = catalog.warehouse

    class ForbiddenWarehouse:
        def __getattr__(self, name):
            raise AssertionError(f"warehouse accessed via {name!r}")

    catalog.warehouse = ForbiddenWarehouse()
    yield
    catalog.warehouse = original


def test_create_dataset_no_version_specified(test_session, project):
    catalog = test_session.catalog

    name = uuid.uuid4().hex
    dataset = catalog.create_dataset(
        name,
        project,
        query_script="script",
        columns=[sa.Column("similarity", Float32)],
    )

    assert [v.version for v in dataset.versions] == ["1.0.0"]

    dataset_version = dataset.get_version("1.0.0")

    assert dataset.name == name
    assert dataset.project == project
    assert dataset_version.query_script == "script"
    assert dataset.schema["similarity"] == Float32
    assert dataset_version.schema["similarity"] == Float32
    assert dataset_version.status == DatasetStatus.CREATED
    assert dataset_version.uuid
    assert dataset.status == DatasetStatus.CREATED  # dataset status is deprecated
    assert dataset_version.num_objects is None


def test_create_dataset_with_explicit_version(test_session, project):
    catalog = test_session.catalog

    name = uuid.uuid4().hex
    dataset = catalog.create_dataset(
        name,
        project,
        version="1.0.0",
        query_script="script",
        columns=[sa.Column("similarity", Float32)],
    )

    assert [v.version for v in dataset.versions] == ["1.0.0"]

    dataset_version = dataset.get_version("1.0.0")

    assert dataset.name == name
    assert dataset.project == project
    assert dataset_version.query_script == "script"
    assert dataset.schema["similarity"] == Float32
    assert dataset_version.schema["similarity"] == Float32
    assert dataset_version.status == DatasetStatus.CREATED
    assert dataset_version.uuid
    assert dataset.status == DatasetStatus.CREATED
    assert dataset_version.num_objects is None


def test_create_dataset_does_not_create_rows_table(test_session, project):
    catalog = test_session.catalog

    name = uuid.uuid4().hex
    dataset = catalog.create_dataset(
        name,
        project,
        columns=[sa.Column("similarity", Float32)],
    )

    table_name = catalog.warehouse.dataset_table_name(dataset, "1.0.0")
    assert table_row_count(catalog.warehouse.db, table_name) is None


def test_create_dataset_already_exist_but_in_different_project(
    test_session, saved_dataset, project
):
    catalog = test_session.catalog
    dataset = catalog.create_dataset(
        saved_dataset.name,
        project,
        query_script="script",
        columns=[sa.Column("similarity", Float32)],
    )

    assert dataset.id != saved_dataset.id
    assert dataset.name == saved_dataset.name
    assert dataset.project == project
    assert dataset.project != saved_dataset.project


def test_create_dataset_already_exist(test_session, saved_dataset):
    catalog = test_session.catalog

    dataset = catalog.create_dataset(
        saved_dataset.name,
        saved_dataset.project,
        query_script="script",
        columns=[sa.Column("similarity", Float32)],
    )

    assert [v.version for v in dataset.versions] == ["1.0.1"]

    full_dataset = catalog.get_dataset(saved_dataset.name, versions=None)
    assert sorted(v.version for v in full_dataset.versions) == ["1.0.0", "1.0.1"]

    dataset_version = dataset.get_version("1.0.1")

    assert dataset.name == saved_dataset.name
    assert dataset.project == saved_dataset.project
    assert dataset_version.query_script == "script"
    assert dataset_version.schema["similarity"] == Float32
    assert dataset_version.status == DatasetStatus.CREATED
    assert dataset.status == DatasetStatus.COMPLETE
    assert dataset_version.num_objects is None


@pytest.mark.parametrize(
    "version,error",
    [
        ("1.0.0", "Dataset {name} already has version 1.0.0"),
        ("0.0.1", "Version 0.0.1 must be higher than the current latest one"),
    ],
    ids=["taken", "lower_than_latest"],
)
def test_create_dataset_already_exist_wrong_version(
    test_session, saved_dataset, version, error
):
    catalog = test_session.catalog

    with pytest.raises(DatasetInvalidVersionError) as exc_info:
        catalog.create_dataset(
            saved_dataset.name,
            saved_dataset.project,
            version=version,
            columns=[
                sa.Column(name, typ) for name, typ in saved_dataset.schema.items()
            ],
        )
    assert str(exc_info.value) == error.format(name=saved_dataset.name)


def _claimed_by_other_writer(monkeypatch, metastore, times):
    create = metastore.create_dataset_version
    claimed = []

    def create_after_other_writer(dataset, version, **kwargs):
        if len(claimed) < times:
            claimed.append(version)
            create(dataset, version, status=DatasetStatus.CREATED)
        return create(dataset, version, **kwargs)

    monkeypatch.setattr(metastore, "create_dataset_version", create_after_other_writer)
    return claimed


def test_create_dataset_retries_version_claimed_by_other_writer(
    test_session, saved_dataset, monkeypatch
):
    catalog = test_session.catalog
    claimed = _claimed_by_other_writer(monkeypatch, catalog.metastore, times=1)

    dataset = catalog.create_dataset(
        saved_dataset.name, saved_dataset.project, columns=[sa.Column("val", Int)]
    )

    assert claimed == ["1.0.1"]
    assert [v.version for v in dataset.versions] == ["1.0.2"]


@pytest.mark.parametrize(
    "version,times,error",
    [
        ("2.0.0", 1, "Version 2.0.0 of dataset .* was claimed by another writer"),
        (None, 100, "Failed to claim a version .* due to concurrent writers"),
    ],
    ids=["explicit_version", "retries_run_out"],
)
def test_create_dataset_version_claimed_by_other_writer(
    test_session, saved_dataset, monkeypatch, version, times, error
):
    catalog = test_session.catalog
    _claimed_by_other_writer(monkeypatch, catalog.metastore, times=times)

    with pytest.raises(DatasetInvalidVersionError, match=error):
        catalog.create_dataset(
            saved_dataset.name,
            saved_dataset.project,
            version=version,
            columns=[sa.Column("val", Int)],
        )


def test_get_dataset(test_session, saved_dataset):
    catalog = test_session.catalog

    dataset = catalog.get_dataset(saved_dataset.name)
    assert dataset.name == saved_dataset.name

    with pytest.raises(DatasetNotFoundError):
        catalog.get_dataset("wrong name")


def test_create_dataset_from_sources(listed_bucket, cloud_test_catalog, project):
    dataset_name = uuid.uuid4().hex
    src_uri = cloud_test_catalog.src_uri
    catalog = cloud_test_catalog.catalog

    chain = catalog.create_dataset_from_sources(
        dataset_name, [f"{src_uri}/dogs/"], project, recursive=True
    )
    dataset = catalog.get_dataset(
        chain.name,
        namespace_name=project.namespace.name,
        project_name=project.name,
        versions=None,
        include_preview=True,
    )

    dataset_version = dataset.get_version(dataset.latest_version)

    assert dataset.name == dataset_name
    assert dataset.description is None
    assert [v.version for v in dataset.versions] == ["1.0.0"]
    assert dataset.attrs == []
    assert dataset.status == DatasetStatus.COMPLETE
    assert dataset.project == project

    assert dataset_version.status == DatasetStatus.COMPLETE
    assert dataset_version.created_at
    assert dataset_version.finished_at
    assert dataset_version.error_message == ""
    assert dataset_version.error_stack == ""
    assert dataset_version.script_output == ""
    assert dataset_version.sources == f"{src_uri}/dogs/"
    assert dataset_version.uuid

    dr = catalog.warehouse.schema.dataset_row_cls
    sys_schema = {c.name: type(c.type) for c in dr.sys_columns()}
    default_dataset_schema = FILE_SCHEMA | sys_schema
    assert dataset.schema == default_dataset_schema
    assert dataset.query_script == ""

    assert dataset_version.schema == default_dataset_schema
    assert dataset_version.query_script == ""
    assert dataset_version.num_objects
    assert dataset_version.preview


def test_create_dataset_from_sources_dataset(cloud_test_catalog, dogs_dataset, project):
    dataset_name = uuid.uuid4().hex
    catalog = cloud_test_catalog.catalog
    ds_uri = f"ds://{dogs_dataset.full_name}"

    chain = catalog.create_dataset_from_sources(
        dataset_name, [ds_uri], project, recursive=True
    )
    dataset = catalog.get_dataset(
        chain.name,
        namespace_name=project.namespace.name,
        project_name=project.name,
        versions=None,
        include_preview=True,
    )

    dataset_version = dataset.get_version(dataset.latest_version)

    assert dataset.name == dataset_name
    assert dataset.description is None
    assert [v.version for v in dataset.versions] == ["1.0.0"]
    assert dataset.attrs == []
    assert dataset.status == DatasetStatus.COMPLETE

    assert dataset_version.status == DatasetStatus.COMPLETE
    assert dataset_version.created_at
    assert dataset_version.finished_at
    assert dataset_version.error_message == ""
    assert dataset_version.error_stack == ""
    assert dataset_version.script_output == ""
    assert dataset_version.sources == ds_uri
    assert dataset_version.uuid

    dr = catalog.warehouse.schema.dataset_row_cls
    sys_schema = {c.name: type(c.type) for c in dr.sys_columns()}
    default_dataset_schema = FILE_SCHEMA | sys_schema
    assert dataset.schema == default_dataset_schema
    assert dataset.query_script == ""

    assert dataset_version.schema == default_dataset_schema
    assert dataset_version.query_script == ""
    assert dataset_version.num_objects
    assert dataset_version.preview


@pytest.mark.parametrize("cloud_type", ["file"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
@pytest.mark.parametrize(
    "config", [None, {}, {"use_symlinks": False}], ids=["inherit", "empty", "replace"]
)
def test_create_dataset_from_dataset_client_config(
    cloud_test_catalog, dogs_dataset, config
):
    catalog = cloud_test_catalog.catalog
    original = {"use_symlinks": True}
    catalog.client_config = original.copy()
    chain = catalog.create_dataset_from_sources(
        "configured_copy", [f"ds://{dogs_dataset.full_name}"], client_config=config
    )
    expected = original if config is None else config
    assert chain.session.catalog.client_config == expected
    files = chain.to_values("file")
    assert files
    for file in files:
        assert file._catalog.client_config == expected
        assert file.read_text() == (cloud_test_catalog.src / file.path).read_text()
    assert catalog.client_config == original


def test_create_dataset_from_sources_empty_sources(test_session, project):
    dataset_name = uuid.uuid4().hex
    catalog = test_session.catalog

    with pytest.raises(ValueError) as exc_info:
        catalog.create_dataset_from_sources(dataset_name, [], project, recursive=True)

    assert str(exc_info.value) == "Sources needs to be non empty list"


def test_create_dataset_from_sources_failed(
    listed_bucket, cloud_test_catalog, project, mocker
):
    dataset_name = uuid.uuid4().hex
    src_uri = cloud_test_catalog.src_uri
    catalog = cloud_test_catalog.catalog
    # Mocks are automatically undone at the end of a test.
    mocker.patch.object(
        catalog.__class__,
        "listings",
        side_effect=RuntimeError("Error"),
    )
    with pytest.raises(RuntimeError):
        catalog.create_dataset_from_sources(
            dataset_name, [f"{src_uri}/dogs/"], project, recursive=True
        )

    with pytest.raises(DatasetNotFoundError):
        catalog.get_dataset(dataset_name)


def test_create_dataset_from_sources_batches_storage_uris(
    listed_bucket, cloud_test_catalog, dogs_dataset, project, mocker
):
    dataset_name = uuid.uuid4().hex
    src_uri = cloud_test_catalog.src_uri
    catalog = cloud_test_catalog.catalog
    spy = mocker.spy(dc, "read_storage")

    sources = [
        f"{src_uri}/cats/",
        f"ds://{dogs_dataset.full_name}",
        f"{src_uri}/description",
    ]
    chain = catalog.create_dataset_from_sources(
        dataset_name, sources, project, recursive=True
    )

    assert spy.call_count == 1
    assert spy.call_args.args[0] == [f"{src_uri}/cats/", f"{src_uri}/description"]

    dataset = catalog.get_dataset(
        chain.name,
        namespace_name=project.namespace.name,
        project_name=project.name,
        versions=None,
    )
    assert dataset.get_version(dataset.latest_version).sources == "\n".join(sources)
    paths = set(chain.to_values("file.path"))
    assert "cats/cat1" in paths
    assert "dogs/dog1" in paths
    assert "description" in paths


def test_create_dataset_from_sources_isolates_heterogeneous_roots(
    test_session, project, mocker
):
    calls: list[tuple[str, object]] = []

    def _stub(kind):
        def _fn(arg, **kwargs):
            calls.append((kind, arg))
            val = f"{kind}:{','.join(arg) if isinstance(arg, list) else arg}"
            return dc.read_values(
                v=[val], session=kwargs.get("session") or test_session
            )

        return _fn

    mocker.patch("datachain.read_storage", side_effect=_stub("storage"))
    mocker.patch("datachain.read_dataset", side_effect=_stub("dataset"))

    sources = [
        "ds://first_ds",
        "s3://public-bucket/a/",
        "s3://private-bucket/b/",
        "/local/dir1/",
        "s3://public-bucket/c/",
        "file:///local/dir2/",
    ]
    chain = test_session.catalog.create_dataset_from_sources(
        uuid.uuid4().hex, sources, project, recursive=True
    )
    assert calls == [
        ("dataset", "first_ds"),
        ("storage", ["s3://public-bucket/a/", "s3://public-bucket/c/"]),
        ("storage", ["s3://private-bucket/b/"]),
        ("storage", ["/local/dir1/", "file:///local/dir2/"]),
    ]
    assert len(chain.to_values("v")) == 4


def test_create_dataset_whole_bucket(listed_bucket, cloud_test_catalog, project):
    ctc = cloud_test_catalog
    src_uri = ctc.src_uri
    catalog = ctc.catalog

    dataset_name_1 = uuid.uuid4().hex
    dataset_name_2 = uuid.uuid4().hex

    ds1 = dc.read_storage(
        f"{src_uri}",
        session=ctc.session,
    ).save(dataset_name_1)
    ds2 = dc.read_storage(
        f"{src_uri}/",
        session=ctc.session,
    ).save(dataset_name_2)

    expected_rows = {
        "description",
        "cat1",
        "cat2",
        "dog1",
        "dog2",
        "dog3",
        "dog4",
    }

    ds1_dataset = catalog.get_dataset(
        ds1.dataset.name,
        namespace_name=ds1.dataset.project.namespace.name,
        project_name=ds1.dataset.project.name,
        versions=[ds1.dataset.latest_version],
        include_preview=True,
    )
    ds2_dataset = catalog.get_dataset(
        ds2.dataset.name,
        namespace_name=ds2.dataset.project.namespace.name,
        project_name=ds2.dataset.project.name,
        versions=[ds2.dataset.latest_version],
        include_preview=True,
    )

    assert_row_names(catalog, ds1_dataset, ds1_dataset.latest_version, expected_rows)
    assert_row_names(catalog, ds2_dataset, ds2_dataset.latest_version, expected_rows)


def test_remove_dataset(test_session, saved_dataset):
    catalog = test_session.catalog
    warehouse = catalog.warehouse

    dataset_version = saved_dataset.get_version("1.0.0")
    assert dataset_version.num_objects

    rows_table = warehouse.dataset_table_name(saved_dataset, "1.0.0")
    assert table_row_count(warehouse.db, rows_table) is not None

    catalog.remove_dataset(saved_dataset.name, saved_dataset.project, force=True)

    # Dataset row stays with REMOVED versions; rows table gone.
    ds = catalog.get_dataset(saved_dataset.name, versions=None, include_incomplete=True)
    assert not ds.versions
    assert all(v.status == DatasetStatus.REMOVED for v in ds.all_versions)
    assert table_row_count(warehouse.db, rows_table) is None


def test_remove_dataset_with_multiple_versions(test_session, saved_dataset):
    catalog = test_session.catalog

    catalog.metastore.create_dataset_version(
        saved_dataset, "2.0.0", status=DatasetStatus.COMPLETE
    )
    updated_dataset = catalog.get_dataset(saved_dataset.name, versions=None)
    assert updated_dataset.has_version("2.0.0")
    assert updated_dataset.has_version("1.0.0")

    catalog.remove_dataset(updated_dataset.name, saved_dataset.project, force=True)

    # Both COMPLETE versions become REMOVED tombstones; dataset row stays.
    ds = catalog.get_dataset(
        updated_dataset.name, versions=None, include_incomplete=True
    )
    assert not ds.versions
    removed = sorted(
        (v for v in ds.all_versions if v.status == DatasetStatus.REMOVED),
        key=lambda v: v.version,
    )
    assert [v.version for v in removed] == ["1.0.0", "2.0.0"]


def test_remove_dataset_dataset_not_found(test_session, project):
    catalog = test_session.catalog

    with pytest.raises(DatasetNotFoundError):
        catalog.remove_dataset("wrong_name", project, force=True)


def test_remove_dataset_wrong_version(test_session, saved_dataset):
    catalog = test_session.catalog

    with pytest.raises(DatasetInvalidVersionError):
        catalog.remove_dataset(
            saved_dataset.name, saved_dataset.project, version="100.0.0"
        )


def test_edit_dataset(test_session, saved_dataset):
    dataset_new_name = uuid.uuid4().hex
    catalog = test_session.catalog

    catalog.edit_dataset(
        saved_dataset.name,
        saved_dataset.project,
        new_name=dataset_new_name,
        description="new description",
        attrs=["cats", "birds"],
    )

    dataset = catalog.get_dataset(dataset_new_name, versions=["1.0.0"])
    assert dataset.name == dataset_new_name
    assert dataset.description == "new description"
    assert dataset.attrs == ["cats", "birds"]

    # check if dataset tables are renamed correctly (or immutable by version ID)
    old_dataset_table_name = catalog.warehouse.dataset_table_name(
        saved_dataset, "1.0.0"
    )
    new_dataset_table_name = catalog.warehouse.dataset_table_name(dataset, "1.0.0")

    if old_dataset_table_name != new_dataset_table_name:
        assert table_row_count(catalog.warehouse.db, old_dataset_table_name) is None
    expected_table_row_count = table_row_count(
        catalog.warehouse.db, new_dataset_table_name
    )
    assert expected_table_row_count
    assert dataset.get_version("1.0.0").num_objects == expected_table_row_count


def test_edit_dataset_metadata_only_does_not_touch_warehouse(
    test_session, saved_dataset, warehouse_access_forbidden
):
    catalog = test_session.catalog
    catalog.edit_dataset(
        saved_dataset.name,
        saved_dataset.project,
        description="new description",
        attrs=["cats", "birds"],
    )

    dataset = catalog.get_dataset(saved_dataset.name, versions=["1.0.0"])
    assert dataset.description == "new description"
    assert dataset.attrs == ["cats", "birds"]


@pytest.mark.parametrize("is_studio", [True])
@pytest.mark.parametrize(
    "old_name,new_name",
    [
        ("old.old.numbers", "new.new.numbers"),
        ("old.old.numbers", "new.new.numbers_new"),
        ("old.old.numbers", "old.new.numbers"),
        ("old.old.numbers", "old.old.numbers"),
        ("numbers", "numbers2"),
        ("numbers", "numbers"),
    ],
)
def test_move_dataset(
    test_session,
    is_studio,
    studio_job,
    old_name,
    new_name,
):
    catalog = test_session.catalog

    # create 2 versions of dataset in old project
    for _ in range(2):
        (dc.read_values(num=[1, 2, 3], session=test_session).save(old_name))

    dataset = dc.read_dataset(old_name).dataset

    dc.move_dataset(old_name, new_name, session=test_session)

    if old_name != new_name:
        # check that old dataset doesn't exist any more
        with pytest.raises(DatasetNotFoundError):
            dc.read_dataset(old_name).save("wrong")

    dataset_updated = dc.read_dataset(new_name).dataset

    # check if dataset tables are renamed correctly (or immutable by version ID)
    for version in [v.version for v in dataset.versions]:
        old_table_name = catalog.warehouse.dataset_table_name(dataset, version)
        new_table_name = catalog.warehouse.dataset_table_name(dataset_updated, version)
        if old_name == new_name:
            assert old_table_name == new_table_name
        elif old_table_name != new_table_name:
            assert table_row_count(catalog.warehouse.db, old_table_name) is None

        assert table_row_count(catalog.warehouse.db, new_table_name) == 3


def test_datasets_include_removed(test_session, no_studio_dataset):
    live_ds = "dc_datasets_live"
    tombstoned_ds = "dc_datasets_tombstoned"

    dc.read_values(num=[1, 2, 3], session=test_session).save(live_ds)
    dc.read_values(num=[1, 2, 3], session=test_session).save(tombstoned_ds)
    dc.delete_dataset(tombstoned_ds, force=True, session=test_session)

    default_names = {
        d.name
        for d in dc.datasets(column="dataset", session=test_session).to_values(
            "dataset"
        )
    }
    assert live_ds in default_names
    assert tombstoned_ds not in default_names

    with_removed_names = {
        d.name
        for d in dc.datasets(
            column="dataset", session=test_session, include_removed=True
        ).to_values("dataset")
    }
    assert live_ds in with_removed_names
    assert tombstoned_ds in with_removed_names


def test_move_dataset_then_save_into(test_session, old_new_projects):
    old_name = "old.old.numbers"
    new_name = "new.new.numbers"

    # create 2 versions of dataset in old project
    for _ in range(2):
        dc.read_values(num=[1, 2, 3], session=test_session).save(old_name)

    dc.move_dataset(old_name, new_name, session=test_session)
    dc.read_values(num=[1, 2, 3], session=test_session).save(new_name)

    ds = dc.datasets(column="dataset", session=test_session)
    datasets = [
        d
        for d in ds.to_values("dataset")
        if d.name == "numbers" and d.project == "new" and d.namespace == "new"
    ]

    assert len(datasets) == 3


def test_move_dataset_wrong_old_project(test_session, old_new_projects):
    dc.read_values(num=[1, 2, 3], session=test_session).save("old.old.numbers")

    with pytest.raises(DatasetNotFoundError):
        dc.move_dataset("wrong.wrong.numbers", "new.new.numbers", session=test_session)


@pytest.mark.parametrize("is_studio", [True])
def test_move_dataset_error_in_session_moved_dataset_persisted(
    test_session, is_studio, studio_job, old_new_projects
):
    from datachain.query.session import Session

    catalog = test_session.catalog
    old_name = "old.old.numbers"
    new_name = "new.new.numbers"

    with pytest.raises(DatasetNotFoundError):
        with Session("new", catalog=catalog) as session:
            dc.read_values(num=[1, 2, 3], session=session).save(old_name)
            dc.move_dataset(old_name, new_name, session=session)

            # throws DatasetNotFoundError
            dc.read_dataset("wrong", session=session)

    ds = dc.datasets(column="dataset", session=Session.get(catalog=catalog))
    datasets = [d for d in ds.to_values("dataset")]  # noqa: C416
    assert len(datasets) == 1
    assert datasets[0].name == "numbers"
    assert datasets[0].project == "new"
    assert datasets[0].namespace == "new"


def test_edit_dataset_same_name(test_session, saved_dataset):
    dataset_new_name = saved_dataset.name
    catalog = test_session.catalog

    catalog.edit_dataset(
        saved_dataset.name, saved_dataset.project, new_name=dataset_new_name
    )

    dataset = catalog.get_dataset(dataset_new_name, versions=None)
    assert dataset.name == dataset_new_name

    # check if dataset tables are renamed correctly
    old_dataset_table_name = catalog.warehouse.dataset_table_name(
        saved_dataset, "1.0.0"
    )
    new_dataset_table_name = catalog.warehouse.dataset_table_name(dataset, "1.0.0")

    expected_table_row_count = table_row_count(
        catalog.warehouse.db, old_dataset_table_name
    )
    assert expected_table_row_count
    assert dataset.get_version("1.0.0").num_objects == expected_table_row_count
    assert expected_table_row_count == table_row_count(
        catalog.warehouse.db, new_dataset_table_name
    )


def test_edit_dataset_remove_attrs_and_description(test_session, saved_dataset):
    dataset_new_name = uuid.uuid4().hex
    catalog = test_session.catalog

    catalog.edit_dataset(
        saved_dataset.name,
        saved_dataset.project,
        new_name=dataset_new_name,
        description="",
        attrs=[],
    )

    dataset = catalog.get_dataset(dataset_new_name, versions=None)
    assert [v.version for v in dataset.versions] == ["1.0.0"]
    assert dataset.name == dataset_new_name
    assert dataset.description == ""
    assert dataset.attrs == []


def test_ls_dataset_rows(cloud_test_catalog, dogs_dataset):
    catalog = cloud_test_catalog.catalog

    assert {
        posixpath.basename(r["file__path"])
        for r in catalog.ls_dataset_rows(dogs_dataset, "1.0.0")
    } == {
        "dog1",
        "dog2",
        "dog3",
        "dog4",
    }


def test_ls_dataset_rows_with_limit_offset(cloud_test_catalog, dogs_dataset):
    catalog = cloud_test_catalog.catalog

    # these should be sorted by id already
    all_rows = list(catalog.ls_dataset_rows(dogs_dataset, "1.0.0"))

    assert {
        r["file__path"]
        for r in catalog.ls_dataset_rows(dogs_dataset, "1.0.0", offset=2, limit=1)
    } == {
        all_rows[2]["file__path"],
    }


def test_ls_dataset_rows_with_custom_columns(cloud_test_catalog):
    catalog = cloud_test_catalog.catalog
    int_example = 25

    def test_types():
        return (
            5,
            5,
            5,
            0.5,
            0.5,
            0.5,
            [0.5],
            [[0.5], [0.5]],
            [0.5],
            [0.5],
            "s",
            True,
            {"a": 1},
            int_example.to_bytes(2, "big"),
        )

    chain = (
        dc.read_storage(cloud_test_catalog.src_uri, session=cloud_test_catalog.session)
        .map(
            test_types,
            params=[],
            output={
                "int_col": int,
                "int_col_32": int,
                "int_col_64": int,
                "float_col": float,
                "float_col_32": float,
                "float_col_64": float,
                "array_col": list[float],
                "array_col_nested": list[list[float]],
                "array_col_32": list[float],
                "array_col_64": list[float],
                "string_col": str,
                "bool_col": bool,
                "json_col": dict,
                "binary_col": bytes,
            },
        )
        .save("dogs_custom_columns")
    )

    for r in catalog.ls_dataset_rows(chain.dataset, "1.0.0"):
        assert r["int_col"] == 5
        assert r["int_col_32"] == 5
        assert r["int_col_64"] == 5
        assert r["float_col"] == 0.5
        assert r["float_col_32"] == 0.5
        assert r["float_col_64"] == 0.5
        assert r["array_col"] == [0.5]
        assert r["array_col_nested"] == [[0.5], [0.5]]
        assert r["array_col_32"] == [0.5]
        assert r["array_col_64"] == [0.5]
        assert r["string_col"] == "s"
        assert r["bool_col"]
        assert r["json_col"] == {"a": 1}
        assert r["binary_col"] == int_example.to_bytes(2, "big")


def test_dataset_preview_custom_columns(cloud_test_catalog, dogs_dataset):
    catalog = cloud_test_catalog.catalog
    int_example = 25

    def test_types():
        return (
            5,
            5,
            5,
            0.5,
            0.5,
            0.5,
            [0.5],
            [[0.5], [0.5]],
            [0.5],
            [0.5],
            "s",
            True,
            {"a": 1},
            int_example.to_bytes(2, "big"),
        )

    (
        dc.read_storage(cloud_test_catalog.src_uri, session=cloud_test_catalog.session)
        .map(
            test_types,
            params=[],
            output={
                "int_col": int,
                "int_col_32": int,
                "int_col_64": int,
                "float_col": float,
                "float_col_32": float,
                "float_col_64": float,
                "array_col": list[float],
                "array_col_nested": list[list[float]],
                "array_col_32": list[float],
                "array_col_64": list[float],
                "string_col": str,
                "bool_col": bool,
                "json_col": dict,
                "binary_col": bytes,
            },
        )
        .save("dogs_custom_columns")
    )

    for r in (
        catalog.get_dataset(
            "dogs_custom_columns",
            versions=["1.0.0"],
            include_preview=True,
        )
        .get_version("1.0.0")
        .preview
    ):
        assert r["int_col"] == 5
        assert r["int_col_32"] == 5
        assert r["int_col_64"] == 5
        assert r["float_col"] == 0.5
        assert r["float_col_32"] == 0.5
        assert r["float_col_64"] == 0.5
        assert r["array_col"] == [0.5]
        assert r["array_col_nested"] == [[0.5], [0.5]]
        assert r["array_col_32"] == [0.5]
        assert r["array_col_64"] == [0.5]
        assert r["string_col"] == "s"
        assert r["bool_col"]
        assert r["json_col"] == {"a": 1}
        assert r["binary_col"] == [0, 25]


def test_dataset_preview_order(test_session):
    ids = list(range(10000))
    order = ids[::-1]
    catalog = test_session.catalog
    dataset_name = "test"

    dc.read_values(id=ids, order=order, session=test_session).order_by("order").save(
        dataset_name
    )

    preview_values = []

    for r in (
        catalog.get_dataset(
            dataset_name,
            versions=["1.0.0"],
            include_preview=True,
        )
        .get_version("1.0.0")
        .preview
    ):
        id = ids.pop()
        o = order.pop()
        entry = (id, o)
        preview_values.append((id, o))
        assert (r["id"], r["order"]) == entry

    dc.read_dataset(dataset_name, session=test_session).save(dataset_name)

    for r in (
        catalog.get_dataset(
            dataset_name,
            versions=["1.0.1"],
            include_preview=True,
        )
        .get_version("1.0.1")
        .preview
    ):
        assert (r["id"], r["order"]) == preview_values.pop(0)

    dc.read_dataset(dataset_name, version="1.0.1", session=test_session).order_by(
        "id"
    ).save(dataset_name)

    for r in (
        catalog.get_dataset(
            dataset_name,
            versions=["1.0.2"],
            include_preview=True,
        )
        .get_version("1.0.2")
        .preview
    ):
        assert r["id"] == ids.pop(0)
        assert r["order"] == order.pop(0)


def test_dataset_preview_last_modified(cloud_test_catalog, dogs_dataset):
    catalog = cloud_test_catalog.catalog
    project = dogs_dataset.project

    DatasetQuery(
        name=dogs_dataset.name,
        namespace_name=project.namespace.name,
        project_name=project.name,
        catalog=catalog,
    ).save("dogs_custom_columns", project=project)

    for r in (
        catalog.get_dataset(
            "dogs_custom_columns",
            versions=["1.0.0"],
            include_preview=True,
        )
        .get_version("1.0.0")
        .preview
    ):
        assert isinstance(r.get("file__last_modified"), str)


@pytest.mark.parametrize("tree", [{str(i): str(i) for i in range(50)}], indirect=True)
def test_row_random(cloud_test_catalog):
    # Note: this is technically a probabilistic test, but the probability
    # of accidental failure is < 1e-10
    ctc = cloud_test_catalog
    catalog = ctc.catalog
    chain = dc.read_storage(ctc.src_uri, session=ctc.session).save("test")
    random_values = [
        row["sys__rand"] for row in catalog.ls_dataset_rows(chain.dataset, "1.0.0")
    ]

    # Random values are unique
    assert len(set(random_values)) == len(random_values)

    RAND_MAX = DataTable.MAX_RANDOM  # noqa: N806

    # Values are drawn uniformly from range(2**63)
    assert 0 <= min(random_values) < 0.4 * RAND_MAX
    assert 0.6 * RAND_MAX < max(random_values) < RAND_MAX

    # Creating a new dataset preserves random values
    chain = dc.read_storage(ctc.src_uri, session=ctc.session).save("test2")
    random_values2 = {
        row["sys__rand"] for row in catalog.ls_dataset_rows(chain.dataset, "1.0.0")
    }
    assert random_values2 == set(random_values)


def test_dataset_stats_registered_ds(cloud_test_catalog, dogs_dataset):
    catalog = cloud_test_catalog.catalog
    dataset = catalog.get_dataset(dogs_dataset.name, versions=["1.0.0"]).get_version(
        "1.0.0"
    )
    assert dataset.num_objects == 4
    assert dataset.size == 15
    rows_count = catalog.warehouse.dataset_rows_count(dogs_dataset, "1.0.0")
    assert rows_count == 4


@pytest.mark.parametrize("indirect", [True, False])
def test_dataset_storage_dependencies(cloud_test_catalog, cloud_type, indirect):
    ctc = cloud_test_catalog
    session = ctc.session
    catalog = session.catalog
    uri = cloud_test_catalog.src_uri
    dep_name, _, _ = parse_listing_uri(ctc.src_uri)

    ds_name = "some_ds"
    dc.read_storage(uri, session=ctc.session).save(ds_name)

    lst_ds_name, _, _ = parse_listing_uri(uri)
    lst_dataset = catalog.get_dataset(lst_ds_name, versions=["1.0.0"])

    assert [
        dataset_dependency_asdict(d)
        for d in catalog.get_dataset_dependencies(ds_name, "1.0.0", indirect=indirect)
    ] == [
        {
            "id": ANY,
            "type": DatasetDependencyType.STORAGE,
            "name": dep_name,
            "namespace": catalog.metastore.system_namespace_name,
            "project": catalog.metastore.listing_project_name,
            "version": "1.0.0",
            "created_at": lst_dataset.get_version("1.0.0").created_at,
            "dependencies": [],
            "removed": False,
        }
    ]


@pytest.mark.parametrize("column", [None, "dataset"])
def test_datasets_job_id_matches_description(test_session, column):
    dc.read_values(value=[1, 2], session=test_session).save("with_job")
    description = dc.describe("with_job", session=test_session)
    assert description.job is not None
    chain = dc.datasets(column=column, session=test_session)
    job_column = f"{column}.job_id" if column else "job_id"
    assert chain.to_list(job_column) == [(description.job.id,)]


def test_saved_dataset_catalog_keeps_dataset_and_version_uuids(test_session):
    source = dc.read_values(value=[1], session=test_session).save("inventory")
    record = test_session.catalog.get_dataset("inventory", versions=None)
    dc.datasets(column="dataset", session=test_session).filter(
        dc.C("dataset.name") == "inventory"
    ).save("catalog_snapshot")

    (info,) = dc.read_dataset("catalog_snapshot", session=test_session).to_values(
        "dataset"
    )

    assert info.dataset_uuid == record.uuid
    assert info.uuid == record.get_version(source.version).uuid


SAVE_CALLS = (
    "get_dataset",
    "get_project",
    "record_dataset_version_access",
    "create_dataset",
    "create_dataset_version",
    "link_dataset_version_to_job",
    "add_dataset_dependency",
    "update_dataset_version",
    "update_dataset_status",
    "reserve_dataset_version",
    "publish_dataset_version",
)


def _outer_metastore_calls(monkeypatch, metastore) -> Counter:
    calls: Counter = Counter()
    depth = [0]

    def counted(name, method):
        def wrapper(*args, **kwargs):
            if not depth[0]:
                calls[name] += 1
            depth[0] += 1
            try:
                return method(*args, **kwargs)
            finally:
                depth[0] -= 1

        return wrapper

    for name in SAVE_CALLS:
        monkeypatch.setattr(metastore, name, counted(name, getattr(metastore, name)))
    return calls


@pytest.mark.parametrize("delta", [False, True], ids=["plain_save", "delta_update"])
def test_save_metastore_calls(test_session, monkeypatch, delta):
    def save():
        return (
            dc.read_dataset(
                "calls_source", session=test_session, delta=delta, delta_on="id"
            )
            .map(double=lambda id: id * 2, output=int)
            .save("calls_output")
        )

    dc.read_values(id=list(range(10)), session=test_session).save("calls_source")
    save()
    dc.read_values(id=list(range(15)), session=test_session).save("calls_source")
    calls = _outer_metastore_calls(monkeypatch, test_session.catalog.metastore)

    result = save()

    saves = 3 if delta else 1
    assert dict(calls) == {
        "get_dataset": 4 if delta else 1,
        "record_dataset_version_access": 7 if delta else 1,
        "reserve_dataset_version": saves,
        "publish_dataset_version": saves,
    }
    assert result.version == "1.0.1"
    assert sorted(result.to_values("double")) == [i * 2 for i in range(15)]


def test_save_does_not_take_back_version_owned_by_another_job(
    test_session, monkeypatch
):
    catalog = test_session.catalog
    metastore = catalog.metastore
    other_job = metastore.create_job(
        "other", "print(1)", query_type=JobQueryType.PYTHON, status=JobStatus.RUNNING
    )
    publish = metastore.publish_dataset_version

    def take_over_then_publish(dataset, version, **kwargs):
        if dataset.name == "taken":
            metastore.update_dataset_version(
                copy.deepcopy(dataset), version, job_id=other_job
            )
        return publish(dataset, version, **kwargs)

    monkeypatch.setattr(metastore, "publish_dataset_version", take_over_then_publish)

    with pytest.raises(ConcurrentDatasetModificationError):
        dc.read_values(x=[1, 2], session=test_session).save("taken", version="1.0.0")
    taken = catalog.get_dataset("taken", versions=["1.0.0"], include_incomplete=True)
    assert taken.get_version("1.0.0").job_id == other_job


def test_save_records_dependencies_of_session_dataset_once(test_session):
    source = dc.read_values(id=[1, 2, 3], session=test_session).save("deps_source")
    persisted = source.filter(dc.C("id") > 1).persist()

    persisted.union(source).save("deps_output")

    assert [
        (d.name, d.version)
        for d in test_session.catalog.get_dataset_dependencies("deps_output", "1.0.0")
    ] == [("deps_source", "1.0.0")]


@pytest.mark.parametrize(
    "replace_source", [False, True], ids=["moved", "moved_and_replaced"]
)
def test_save_dependencies_of_source_moved_during_save(test_session, replace_source):
    dc.read_values(id=[1, 2, 3], session=test_session).save("moved_source")
    moved = []

    def double(id: int) -> int:
        if not moved:
            moved.append(True)
            dc.move_dataset("moved_source", "moved_archive", session=test_session)
            if replace_source:
                dc.read_values(id=[100], session=test_session).save("moved_source")
        return id * 2

    result = (
        dc.read_dataset("moved_source", session=test_session)
        .map(double=double)
        .save("moved_output")
    )

    assert sorted(result.to_values("double")) == [2, 4, 6]
    assert [
        (d.name, d.version)
        for d in test_session.catalog.get_dataset_dependencies("moved_output", "1.0.0")
    ] == [("moved_archive", "1.0.0")]
