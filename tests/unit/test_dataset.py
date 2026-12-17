import json
from dataclasses import replace
from datetime import UTC, datetime

import pytest
from sqlalchemy import Column, DateTime
from sqlalchemy.dialects.sqlite import dialect as sqlite_dialect
from sqlalchemy.schema import CreateTable

from datachain.data_storage.schema import DataTable
from datachain.dataset import (
    DatasetDependency,
    DatasetDependencyType,
    DatasetListRecord,
    DatasetRecord,
    DatasetStatus,
    DatasetVersion,
    parse_dataset_name,
    parse_dataset_uri,
    parse_schema,
)
from datachain.error import (
    DatasetStateNotLoadedError,
    DatasetVersionNotFoundError,
    InvalidDatasetNameError,
)
from datachain.sql.types import (
    JSON,
    Array,
    Boolean,
    Float,
    Float32,
    Int,
    Int64,
    String,
)
from datachain.utils import DatasetIdentifier


def test_dataset_table_compilation():
    table = DataTable.new_table(
        "ds-1",
        columns=[
            Column("dir_type", Int, index=True),
            Column("path", String, nullable=False, index=True),
            Column("etag", String),
            Column("version", String),
            Column("is_latest", Boolean),
            Column("last_modified", DateTime(timezone=True)),
            Column("size", Int64, nullable=False, index=True),
            Column("location", JSON),
            Column("source", String, nullable=False),
            Column("score", Float, nullable=False),
            Column("meta_info", JSON),
        ],
    )
    result = CreateTable(table, if_not_exists=True).compile(dialect=sqlite_dialect())

    assert result.string == (
        "\n"
        'CREATE TABLE IF NOT EXISTS "ds-1" (\n'
        "\tsys__id INTEGER NOT NULL, \n"
        "\tsys__rand INTEGER DEFAULT (abs(random())) NOT NULL, \n"
        "\tdir_type INTEGER, \n"
        "\tpath VARCHAR NOT NULL, \n"
        "\tetag VARCHAR, \n"
        "\tversion VARCHAR, \n"
        "\tis_latest BOOLEAN, \n"
        "\tlast_modified DATETIME, \n"
        "\tsize INTEGER NOT NULL, \n"
        "\tlocation JSON, \n"
        "\tsource VARCHAR NOT NULL, \n"
        "\tscore FLOAT NOT NULL, \n"
        "\tmeta_info JSON, \n"
        "\tPRIMARY KEY (sys__id)\n"
        ")\n"
        "\n"
    )


@pytest.mark.parametrize(
    "dep_name,dep_type,expected",
    [
        ("dogs_dataset", DatasetDependencyType.DATASET, "dogs_dataset"),
        (
            "s3://dogs_dataset/dogs",
            DatasetDependencyType.STORAGE,
            "lst__s3://dogs_dataset/dogs/",
        ),
    ],
)
def test_dataset_dependency_dataset_name(dep_name, dep_type, expected):
    dep = DatasetDependency(
        id=1,
        name=dep_name,
        version="1.0.0",
        type=dep_type,
        created_at=datetime.now(UTC),
        namespace="dev",
        project="animals",
        dependencies=[],
    )

    assert dep.dataset_name == expected


@pytest.mark.parametrize(
    "use_string",
    [True, False],
)
def test_dataset_version_from_dict(use_string):
    # use_string=True covers the double-encoded JSON string from the metastore
    preview = [{"id": 1, "thing": "a"}, {"id": 2, "thing": "b"}]

    preview_data = json.dumps(preview) if use_string else preview

    data = {
        "id": 1,
        "uuid": "98928be4-b6e8-4b7b-a7c5-2ce3b33130d8",
        "dataset_id": 40,
        "version": "2.0.0",
        "status": 1,
        "feature_schema": {},
        "created_at": datetime.fromisoformat("2023-10-01T12:00:00"),
        "finished_at": None,
        "error_message": "",
        "error_stack": "",
        "script_output": "",
        "schema": {},
        "num_objects": 100,
        "size": 1000000,
        "preview": preview_data,
        "_preview_loaded": True,
    }

    dataset_version = DatasetVersion.from_dict(data)
    assert dataset_version.preview == preview


@pytest.mark.parametrize(
    "name,ok",
    [
        ("dogs", True),
        ("test.parquet", False),
        ("simple.test.parquet", False),
    ],
)
def test_validate_name(name, ok):
    if ok:
        DatasetRecord.validate_name(name)
    else:
        with pytest.raises(InvalidDatasetNameError):
            DatasetRecord.validate_name(name)


@pytest.mark.parametrize(
    "full_name,namespace,project,name",
    [
        ("dogs", None, None, "dogs"),
        ("animals.dogs", None, "animals", "dogs"),
        ("dev.animals.dogs", "dev", "animals", "dogs"),
    ],
)
def test_parse_dataset_name(full_name, namespace, project, name):
    assert parse_dataset_name(full_name) == (namespace, project, name)


def test_parse_dataset_name_empty_name():
    with pytest.raises(InvalidDatasetNameError):
        assert parse_dataset_name(None)


@pytest.mark.parametrize(
    "uri,namespace,project,name,version",
    [
        ("ds://result", None, None, "result", None),
        ("ds://result@v1.0.5", None, None, "result", "1.0.5"),
        ("ds://dev.result", None, "dev", "result", None),
        ("ds://dev.result@v1.0.5", None, "dev", "result", "1.0.5"),
        ("ds://global.dev.result", "global", "dev", "result", None),
        ("ds://global.dev.result@v1.0.5", "global", "dev", "result", "1.0.5"),
        ("ds://@ilongin.dev.result", "@ilongin", "dev", "result", None),
        ("ds://@ilongin.dev.result@v1.0.4", "@ilongin", "dev", "result", "1.0.4"),
        ("ds://@vlad.dev.result", "@vlad", "dev", "result", None),
        ("ds://@vlad.dev.result@v1.0.5", "@vlad", "dev", "result", "1.0.5"),
        ("ds://@vlad.@vlad.result@v1.0.5", "@vlad", "@vlad", "result", "1.0.5"),
        ("ds://@vlad.@vlad.@vlad@v1.0.5", "@vlad", "@vlad", "@vlad", "1.0.5"),
    ],
)
def test_parse_dataset_uri(uri, namespace, project, name, version):
    assert parse_dataset_uri(uri) == (namespace, project, name, version)


@pytest.mark.parametrize(
    "uri",
    [
        "http://result",
        "s3://result",
        "",
        "result",
        "ds://",
    ],
)
def test_parse_dataset_uri_invalid(uri):
    with pytest.raises(ValueError):
        parse_dataset_uri(uri)


@pytest.mark.parametrize(
    "dataset_name,expected_namespace,expected_project,expected_name,expected_version",
    [
        ("@namespace.project.dataset", "@namespace", "project", "dataset", None),
        (
            "@namespace.project.dataset@1.0.0",
            "@namespace",
            "project",
            "dataset",
            "1.0.0",
        ),
        ("dataset@1.0.0", None, None, "dataset", "1.0.0"),
        ("dataset", None, None, "dataset", None),
    ],
)
def test_catalog_parse_dataset_name(
    catalog,
    dataset_name,
    expected_namespace,
    expected_project,
    expected_name,
    expected_version,
):
    result = catalog.parse_dataset_name(dataset_name)

    # Get default namespace and project from catalog if not specified
    if expected_namespace is None:
        expected_namespace = catalog.metastore.default_namespace_name
    if expected_project is None:
        expected_project = catalog.metastore.default_project_name

    assert isinstance(result, DatasetIdentifier)
    assert result.namespace == expected_namespace
    assert result.project == expected_project
    assert result.name == expected_name
    assert result.version == expected_version


def test_parse_dataset_schema():
    schema_dict = {
        "id": {"type": "Int"},
        "name": {"type": "String"},
        "scores": {"type": "Array", "item_type": {"type": "Float32"}},
    }

    parsed_schema = parse_schema(schema_dict)
    assert list(parsed_schema.keys()) == ["id", "name", "scores"]
    assert parsed_schema["id"] == Int
    assert parsed_schema["name"] == String
    assert isinstance(parsed_schema["scores"], Array)
    assert isinstance(parsed_schema["scores"].item_type, Float32)


def test_parse_empty_dataset_schema():
    parsed_schema = parse_schema({})
    assert parsed_schema == {}


@pytest.mark.parametrize(
    "schema_dict,exc,match_error",
    [
        (
            "String",
            TypeError,
            "Schema definition must be a dictionary",
        ),
        ({"id": "Int64"}, TypeError, "Schema column 'id' type must be a dictionary"),
        ({"id": {}}, ValueError, "Schema column 'id' type is not defined"),
        (
            {"id": {"type": "UnknownType"}},
            ValueError,
            "Schema column 'id' type 'UnknownType' is not supported",
        ),
        (
            {"values": {"type": "Array"}},
            ValueError,
            (
                "Schema column 'values' type 'Array' parsing error:"
                " Array type must have 'item_type' field"
            ),
        ),
        (
            {"values": {"type": "Array", "item_type": "Foo"}},
            ValueError,
            (
                "Schema column 'values' type 'Array' parsing error:"
                " Array 'item_type' field must be a dictionary"
            ),
        ),
        (
            {"values": {"type": "Array", "item_type": {"foo": "Bar"}}},
            ValueError,
            (
                "Schema column 'values' type 'Array' parsing error:"
                " Array 'item_type' must have 'type' field"
            ),
        ),
        (
            {"values": {"type": "Array", "item_type": {"type": "UnknownType"}}},
            ValueError,
            (
                "Schema column 'values' type 'Array' parsing error:"
                " Array item type 'UnknownType' is not supported"
            ),
        ),
        (
            {"data": {"type": "Array", "item_type": {"type": "Array"}}},
            ValueError,
            (
                "Schema column 'data' type 'Array' parsing error:"
                " Array type must have 'item_type' field"
            ),
        ),
    ],
)
def test_parse_invalid_dataset_schema(schema_dict, exc, match_error):
    with pytest.raises(exc, match=match_error):
        parse_schema(schema_dict)


def test_dataset_record_roundtrip_versions_loaded_true(dataset_record):
    d = dataset_record.to_dict()
    assert d["_versions_loaded"] is True and d["versions"][0]["storage"] is None
    restored = DatasetRecord.from_dict(d)
    assert restored._versions_loaded is True
    assert restored.versions[0].version == "1.0.0"
    assert restored.versions[0].storage is None and not restored.versions[0].is_external


def test_dataset_record_roundtrip_versions_loaded_false(dataset_record):
    record = replace(dataset_record, _versions=[], _versions_loaded=False)
    d = record.to_dict()
    assert d["_versions_loaded"] is False
    restored = DatasetRecord.from_dict(d)
    assert restored._versions_loaded is False


def test_dataset_version_roundtrip_preview_loaded_true(dataset_record):
    storage = {"format": "parquet", "files": [{"uri": "s3://b/c.parquet", "size": 10}]}
    version = replace(
        dataset_record.versions[0],
        _preview_data=[{"a": 1}],
        _preview_loaded=True,
        storage=storage,
    )
    d = version.to_dict()
    assert d["_preview_loaded"] is True and d["storage"] == storage
    restored = DatasetVersion.from_dict(d)
    assert restored._preview_loaded is True
    assert restored.preview == [{"a": 1}]
    assert restored.storage == storage and restored.is_external is True


def test_dataset_version_roundtrip_preview_loaded_false(dataset_record):
    version = replace(dataset_record.versions[0], _preview_loaded=False)
    d = version.to_dict()
    assert d["_preview_loaded"] is False
    restored = DatasetVersion.from_dict(d)
    assert restored._preview_loaded is False


def test_dataset_version_from_dict_requires_preview_loaded(dataset_record):
    version = replace(
        dataset_record.versions[0], _preview_data=[{"a": 1}], _preview_loaded=True
    )
    d = version.to_dict()
    d.pop("_preview_loaded")

    with pytest.raises(TypeError, match="_preview_loaded"):
        DatasetVersion.from_dict(d)


def test_dataset_record_from_dict_requires_versions_loaded(dataset_record):
    d = dataset_record.to_dict()
    d.pop("_versions_loaded")

    with pytest.raises(TypeError, match="_versions_loaded"):
        DatasetRecord.from_dict(d)


def test_dataset_version_from_dict_rejects_internal_preview_key(dataset_record):
    version = replace(dataset_record.versions[0], _preview_data=[{"a": 1}])
    d = version.to_dict()
    d["_preview_data"] = d.pop("preview")

    with pytest.raises(ValueError, match="'preview'"):
        DatasetVersion.from_dict(d)


def test_dataset_record_from_dict_rejects_internal_versions_key(dataset_record):
    d = dataset_record.to_dict()
    d["_versions"] = d.pop("versions")

    with pytest.raises(ValueError, match="'versions'"):
        DatasetRecord.from_dict(d)


def test_versions_raises_when_not_loaded(dataset_record):
    record = replace(dataset_record, _versions_loaded=False)
    with pytest.raises(DatasetStateNotLoadedError):
        _ = record.versions


def test_preview_raises_when_not_loaded(dataset_record):
    version = replace(dataset_record.versions[0], _preview_loaded=False)
    with pytest.raises(DatasetStateNotLoadedError):
        _ = version.preview


def test_latest_version_empty_raises(dataset_record):
    record = replace(dataset_record, _versions=[], _versions_loaded=True)
    with pytest.raises(DatasetVersionNotFoundError, match="has no versions"):
        _ = record.latest_version


def _versions_with_statuses(dataset_record, statuses):
    return [
        replace(
            dataset_record.versions[0],
            id=i + 1,
            version=f"{i + 1}.0.0",
            status=status,
        )
        for i, status in enumerate(statuses)
    ]


def test_latest_version_returns_max_live(dataset_record):
    versions = _versions_with_statuses(
        dataset_record,
        [DatasetStatus.COMPLETE, DatasetStatus.COMPLETE, DatasetStatus.CREATED],
    )
    record = replace(dataset_record, _versions=versions, _versions_loaded=True)
    assert record.latest_version == "3.0.0"


def test_latest_version_skips_removed(dataset_record):
    versions = _versions_with_statuses(
        dataset_record,
        [DatasetStatus.COMPLETE, DatasetStatus.COMPLETE, DatasetStatus.REMOVED],
    )
    record = replace(dataset_record, _versions=versions, _versions_loaded=True)
    assert record.latest_version == "2.0.0"


def test_latest_version_all_removed_raises(dataset_record):
    versions = _versions_with_statuses(
        dataset_record, [DatasetStatus.REMOVED, DatasetStatus.REMOVED]
    )
    record = replace(dataset_record, _versions=versions, _versions_loaded=True)
    with pytest.raises(DatasetVersionNotFoundError, match="has only removed versions"):
        _ = record.latest_version


@pytest.mark.parametrize(
    "name,expected",
    [
        ("lst__s3://bucket/", True),
        ("session_abc_123", True),
        ("my_dataset", False),
        ("ds_session_lookalike", False),
        ("lst_no_double_underscore", False),
    ],
)
def test_is_internal(dataset_record, name, expected):
    record = replace(dataset_record, name=name)
    assert record.is_internal is expected


@pytest.mark.parametrize(
    "status,expected",
    [
        (DatasetStatus.REMOVED, True),
        (DatasetStatus.COMPLETE, False),
        (DatasetStatus.CREATED, False),
        (DatasetStatus.FAILED, False),
        (DatasetStatus.STALE, False),
        (DatasetStatus.PENDING, False),
    ],
)
def test_is_removed(dataset_record, status, expected):
    version = replace(dataset_record.versions[0], status=status)
    assert version.is_removed is expected


def _versions_from_pairs(dataset_record, pairs):
    return [
        replace(
            dataset_record.versions[0],
            id=i + 1,
            version=version,
            status=status,
        )
        for i, (version, status) in enumerate(pairs)
    ]


def test_latest_major_version_returns_max_within_major(dataset_record):
    versions = _versions_from_pairs(
        dataset_record,
        [
            ("1.4.1", DatasetStatus.COMPLETE),
            ("2.0.1", DatasetStatus.COMPLETE),
            ("2.1.1", DatasetStatus.COMPLETE),
            ("2.4.0", DatasetStatus.COMPLETE),
        ],
    )
    record = replace(dataset_record, _versions=versions, _versions_loaded=True)
    assert record.latest_major_version(2) == "2.4.0"
    assert record.latest_major_version(1) == "1.4.1"


def test_latest_major_version_missing_returns_none(dataset_record):
    versions = _versions_from_pairs(
        dataset_record,
        [("1.0.0", DatasetStatus.COMPLETE), ("2.0.0", DatasetStatus.COMPLETE)],
    )
    record = replace(dataset_record, _versions=versions, _versions_loaded=True)
    assert record.latest_major_version(3) is None


def test_latest_major_version_skips_removed(dataset_record):
    versions = _versions_from_pairs(
        dataset_record,
        [
            ("2.0.0", DatasetStatus.COMPLETE),
            ("2.1.0", DatasetStatus.COMPLETE),
            ("2.4.0", DatasetStatus.REMOVED),
        ],
    )
    record = replace(dataset_record, _versions=versions, _versions_loaded=True)
    assert record.latest_major_version(2) == "2.1.0"


def test_latest_compatible_version_returns_max_matching(dataset_record):
    versions = _versions_from_pairs(
        dataset_record,
        [
            ("1.0.0", DatasetStatus.COMPLETE),
            ("1.5.2", DatasetStatus.COMPLETE),
            ("2.0.0", DatasetStatus.COMPLETE),
            ("2.5.0", DatasetStatus.COMPLETE),
        ],
    )
    record = replace(dataset_record, _versions=versions, _versions_loaded=True)
    assert record.latest_compatible_version(">=1.0.0,<2.0.0") == "1.5.2"
    assert record.latest_compatible_version(">=2.0.0") == "2.5.0"


def test_latest_compatible_version_no_match_returns_none(dataset_record):
    versions = _versions_from_pairs(
        dataset_record,
        [("1.0.0", DatasetStatus.COMPLETE), ("2.0.0", DatasetStatus.COMPLETE)],
    )
    record = replace(dataset_record, _versions=versions, _versions_loaded=True)
    assert record.latest_compatible_version(">=3.0.0") is None


def test_latest_compatible_version_skips_removed(dataset_record):
    versions = _versions_from_pairs(
        dataset_record,
        [
            ("1.0.0", DatasetStatus.COMPLETE),
            ("1.5.0", DatasetStatus.REMOVED),
        ],
    )
    record = replace(dataset_record, _versions=versions, _versions_loaded=True)
    assert record.latest_compatible_version(">=1.0.0,<2.0.0") == "1.0.0"


def test_dataset_list_record_latest_version_returns_max_live(dataset_list_record):
    assert dataset_list_record.latest_version().version == "2.0.0"


def test_dataset_list_record_latest_version_skips_removed(dataset_list_record):
    v3 = replace(
        dataset_list_record.versions[0],
        id=3,
        version="3.0.0",
        status=DatasetStatus.REMOVED,
    )
    record = replace(
        dataset_list_record,
        _versions=[*dataset_list_record.all_versions, v3],
    )
    assert record.latest_version().version == "2.0.0"


def test_dataset_list_record_latest_version_all_removed_raises(dataset_list_record):
    versions = [
        replace(v, status=DatasetStatus.REMOVED)
        for v in dataset_list_record.all_versions
    ]
    record = replace(dataset_list_record, _versions=versions)
    with pytest.raises(DatasetVersionNotFoundError, match="has only removed versions"):
        record.latest_version()


def test_dataset_list_record_latest_version_empty_raises(dataset_list_record):
    record = replace(dataset_list_record, _versions=[])
    with pytest.raises(DatasetVersionNotFoundError, match="has no versions"):
        record.latest_version()


@pytest.mark.parametrize(
    "prop,expected",
    [
        ("next_version_major", "1.0.0"),
        ("next_version_minor", "1.0.0"),
        ("next_version_patch", "1.0.0"),
    ],
)
def test_next_version_empty(dataset_record, prop, expected):
    record = replace(dataset_record, _versions=[], _versions_loaded=True)
    assert getattr(record, prop) == expected


def test_next_version_skips_removed(dataset_record):
    # Existing semvers: 1.0.0 (COMPLETE), 2.0.0 (REMOVED). The REMOVED slot is
    # the highest one - bumps must skip it. Counter-example mutation that
    # ignores REMOVED would compute bumps off the live max (1.0.0) and return
    # 2.0.0 / 1.1.0 / 1.0.1; the assertions below force the real reservation.
    versions = _versions_with_statuses(
        dataset_record, [DatasetStatus.COMPLETE, DatasetStatus.REMOVED]
    )
    record = replace(dataset_record, _versions=versions, _versions_loaded=True)
    assert record.next_version_major == "3.0.0"
    assert record.next_version_minor == "2.1.0"
    assert record.next_version_patch == "2.0.1"


@pytest.mark.parametrize(
    "statuses,expected",
    [
        # No versions
        ([], None),
        # Single COMPLETE version
        ([DatasetStatus.COMPLETE], "1.0.0"),
        # Only CREATED — no complete
        ([DatasetStatus.CREATED], None),
        # COMPLETE then CREATED — returns the COMPLETE one
        ([DatasetStatus.COMPLETE, DatasetStatus.CREATED], "1.0.0"),
        # Two COMPLETE — returns the latest
        ([DatasetStatus.COMPLETE, DatasetStatus.COMPLETE], "2.0.0"),
        # FAILED, COMPLETE, CREATED — returns the COMPLETE one
        (
            [DatasetStatus.FAILED, DatasetStatus.COMPLETE, DatasetStatus.CREATED],
            "2.0.0",
        ),
    ],
)
def test_latest_complete_version(dataset_record, statuses, expected):
    versions = [
        replace(
            dataset_record.versions[0],
            id=i + 1,
            version=f"{i + 1}.0.0",
            status=status,
        )
        for i, status in enumerate(statuses)
    ]
    record = replace(dataset_record, _versions=versions, _versions_loaded=True)
    assert record.latest_complete_version == expected


def test_dataset_list_record_to_dict(dataset_list_record):
    d = dataset_list_record.to_dict()

    assert d["id"] == dataset_list_record.id
    assert d["name"] == dataset_list_record.name
    assert d["project"]["name"] == dataset_list_record.project.name
    assert (
        d["project"]["namespace"]["name"] == dataset_list_record.project.namespace.name
    )
    assert len(d["versions"]) == 2
    assert d["versions"][0]["version"] == "1.0.0"
    assert d["versions"][1]["version"] == "2.0.0"


def test_dataset_list_record_roundtrip(dataset_list_record):
    d = dataset_list_record.to_dict()
    restored = DatasetListRecord.from_dict(d)

    assert restored.id == dataset_list_record.id
    assert restored.name == dataset_list_record.name
    assert restored.description == dataset_list_record.description
    assert restored.attrs == dataset_list_record.attrs
    assert restored.project.name == dataset_list_record.project.name
    assert restored.project.namespace.name == dataset_list_record.project.namespace.name
    assert len(restored.versions) == len(dataset_list_record.versions)
    for orig, rest in zip(dataset_list_record.versions, restored.versions, strict=True):
        assert rest.id == orig.id
        assert rest.version == orig.version
        assert rest.uuid == orig.uuid
        assert rest.status == orig.status


def test_dataset_list_record_has_version_with_uuid(dataset_list_record):
    assert (
        dataset_list_record.has_version_with_uuid(dataset_list_record.versions[0].uuid)
        is True
    )
    assert dataset_list_record.has_version_with_uuid("nonexistent") is False

    record = replace(dataset_list_record, _versions=[])
    assert record.has_version_with_uuid("anything") is False


def test_dataset_version_parse_storage_and_validate():
    from datachain.lib.external_storage import is_local_storage_uri, validate_storage
    from datachain.lib.external_storage import (
        validate_storage as external_validate_storage,
    )

    assert validate_storage is external_validate_storage
    for local_u in (
        "file:///cats.pq",
        "FILE:///cats.pq",
        "local:///cats.pq",
        "LOCAL:///cats.pq",
        "data/cats.pq",
    ):
        assert is_local_storage_uri(local_u) is True
    for remote_u in (
        "s3://b/a.pq",
        "gs://b/a.pq",
        "az://b/a.pq",
        "hf://datasets/org/repo/a.pq",
        "localfile://host/a.pq",
    ):
        assert is_local_storage_uri(remote_u) is False

    now = datetime.now(UTC)
    f_ok = {"uri": "file:///cats.lance", "etag": "e1", "size": 8}
    f_local = {"uri": "local:///cats.parquet", "etag": "e1", "size": 8}
    f_rel = {
        "uri": "data/cats.parquet",
        "etag": "0x1.5p+30",
        "version": None,
        "size": 8,
    }
    f_s3 = {"uri": "s3://b/#a.pq", "etag": "e1", "version": "v1", "size": 8}
    storage = {"format": "lance", "files": [f_ok]}
    args = (1, "u1", 10, "1.0.0", DatasetStatus.COMPLETE, "{}", now, now, "", "", "")
    v = DatasetVersion.parse(*args, 5, 120, "[]", "{}", storage=json.dumps(storage))
    assert v.storage == storage and v.is_external is True
    validate_storage({"format": "pq", "files": []})
    validate_storage({"format": "lance", "table": {}})
    for valid_entry in (
        f_ok,
        f_local,
        f_rel,
        {**f_rel, "etag": f"git:{'4' * 40}"},
        f_s3,
    ):
        validate_storage({"format": "parquet", "files": [valid_entry]}, complete=True)
    hive = {"flavor": "hive", "fields": ["a", "item.name"]}
    f_hive = {**f_rel, "uri": "data/t/item%2Ename=#%/a=1/f.pq"}
    st_hive = {"format": "parquet", "files": [f_hive], "partitioning": hive}
    validate_storage(st_hive, complete=True)
    t_ok = {"uri": "data/cats.lance", "version": 1, "timestamp": "2026-11-25T00:00:00"}
    for u in (
        "data/cats.lance",
        "file:///cats.lance",
        "local:///cats.lance",
        "LOCAL:///cats.lance",
        "s3://b/c.lance",
        "gs://b/c.lance",
        "az://b/c.lance",
    ):
        validate_storage(
            {"format": "lance", "table": {**t_ok, "uri": u}}, complete=True
        )
    for local_st in (
        {"format": "parquet", "files": [f_ok]},
        {"format": "parquet", "files": [f_local]},
        {"format": "parquet", "files": [{**f_local, "uri": "LOCAL:///cats.parquet"}]},
        {"format": "parquet", "files": [f_rel]},
        {"format": "lance", "table": {**t_ok, "uri": "file:///cats.lance"}},
        {"format": "lance", "table": {**t_ok, "uri": "local:///cats.lance"}},
        {"format": "lance", "table": {**t_ok, "uri": "data/cats.lance"}},
    ):
        with pytest.raises(ValueError, match="Invalid dataset version storage"):
            validate_storage(local_st, complete=True, allow_local=False)
    for empty_st in ({"format": "pq", "files": []}, {"format": "lance", "table": {}}):
        with pytest.raises(ValueError, match="Invalid dataset version storage"):
            validate_storage(empty_st, complete=True)
    for bad in (
        None,
        {},
        "pq",
        {"format": "", "files": [f_ok]},
        {"format": "parquet", "table": t_ok},
        {"format": "lance", "table": t_ok, "files": []},
        {"format": "lance", "table": {**t_ok, "uri": "hf://datasets/org/repo/t.lance"}},
        {"format": "lance", "table": {**t_ok, "uri": "http://host/t.lance"}},
        {"format": "lance", "table": {**t_ok, "uri": "../cats.lance"}},
        {"format": "lance", "table": {**t_ok, "uri": "file:///"}},
        {"format": "lance", "table": {**t_ok, "uri": "local:///"}},
        {"format": "lance", "table": {**t_ok, "uri": "s3:///"}},
        {"format": "lance", "table": {**t_ok, "version": 0}},
        {"format": "lance", "table": {**t_ok, "version": True}},
        {"format": "lance", "table": {**t_ok, "version": "1"}},
        {"format": "lance", "table": {**t_ok, "timestamp": "not-iso"}},
        {"format": "lance", "table": {**t_ok, "timestamp": "2026-11-25"}},
        {"format": "lance", "table": {**t_ok, "etag": "e1"}},
        {"format": "pq", "files": [f_ok], "unknown_key": True},
        {"format": "parquet", "files": [f_ok], "options": {"delimiter": ","}},
        {"format": "csv", "files": [f_ok], "options": "bad"},
        {"format": "pq", "files": [{**f_s3, "uri": "http://host/a.pq"}]},
        {"format": "pq", "files": [{**f_s3, "uri": "https://host/a.pq"}]},
        {"format": "pq", "files": [{**f_s3, "uri": "s3:///"}]},
        {"format": "pq", "files": [{**f_ok, "uri": "file:///"}]},
        {"format": "pq", "files": [{**f_local, "uri": "local:///"}]},
        {
            "format": "pq",
            "files": [{"uri": "local:///a.pq", "version": "v1", "size": 8}],
        },
        {"format": "pq", "files": [{**f_rel, "uri": "../a.pq"}]},
        {"format": "pq", "files": [{"uri": "s3://b/a.pq", "etag": "e1"}]},
        {"format": "pq", "files": [f_ok, f_ok]},
        {"format": "pq", "files": [{"uri": "s3://b/a.pq", "size": 8}]},
        {
            "format": "pq",
            "files": [{"uri": "s3://b/a.pq", "version": "null", "size": 8}],
        },
        {"format": "pq", "files": [{"uri": "data/a.pq", "size": 8}]},
        {
            "format": "pq",
            "files": [
                {
                    "uri": "hf://datasets/org/repo/a.pq",
                    "etag": "e1",
                    "version": "main",
                    "size": 8,
                }
            ],
        },
        {"format": "pq", "files": [{**f_ok, "size": True}]},
        {"format": "pq", "files": [{**f_ok, "size": -1}]},
        {"format": "pq", "files": [{**f_ok, "md5": ""}]},
        {"format": "pq", "files": [{**f_ok, "version": 0}]},
        {**st_hive, "format": "csv"},
        {**st_hive, "files": [f_rel]},
        {**st_hive, "files": [{**f_s3, "uri": "s3://a=1/item.name=x/f.pq"}]},
        *(
            {**st_hive, "partitioning": p}
            for p in (
                "hive",
                {**hive, "x": 1},
                {**hive, "flavor": "dir"},
                *({**hive, "fields": f} for f in ([], "a", ["a", "a"], [["a"]], [""])),
            )
        ),
    ):
        with pytest.raises(ValueError, match="Invalid dataset version storage"):
            validate_storage(bad)


def test_local_and_portable_storage_uri_helpers(tmp_path):
    import os

    from datachain.fs.utils import path_to_fsspec_uri
    from datachain.lib.external_storage import (
        is_local_storage_uri,
        local_storage_uri,
        resolve_storage_uri,
    )

    proj, outside = tmp_path / "proj", tmp_path / "outside"
    (proj / "data" / "sub").mkdir(parents=True)
    outside.mkdir()
    inside_f = proj / "data" / "sub" / "cats.parquet"
    outside_f = outside / "dogs.parquet"
    for p in (inside_f, outside_f):
        p.write_bytes(b"ok")
    (internal_link := proj / "data" / "internal.parquet").symlink_to(inside_f)
    (escaped_link := proj / "data" / "escaped.parquet").symlink_to(outside_f)
    (escaped_dir := proj / "data" / "link_dir").symlink_to(
        outside, target_is_directory=True
    )

    in_uri = path_to_fsspec_uri(str(inside_f))
    out_uri = path_to_fsspec_uri(str(outside_f))
    int_uri = path_to_fsspec_uri(str(internal_link))
    p_str = str(proj)
    cases = [
        (inside_f, p_str, "data/sub/cats.parquet", in_uri),
        (internal_link, p_str, "data/internal.parquet", int_uri),
        (outside_f, p_str, out_uri, out_uri),
        (escaped_link, p_str, out_uri, None),
        (escaped_dir / "dogs.parquet", p_str, out_uri, None),
        (inside_f, None, in_uri, None),
    ]
    if os.name != "nt":
        non_portable_f = proj / "data" / "C:cats.parquet"
        non_portable_f.write_bytes(b"ok")
        cases.append(
            (non_portable_f, p_str, path_to_fsspec_uri(str(non_portable_f)), None)
        )
    for path, root, exp_stored, exp_resolved in cases:
        assert local_storage_uri(str(path), root) == exp_stored
        if exp_resolved is not None:
            assert resolve_storage_uri(exp_stored, root) == exp_resolved

    assert resolve_storage_uri("s3://bkt/c.pq", p_str) == "s3://bkt/c.pq"
    assert resolve_storage_uri("local:///tmp/c.pq", p_str) == "file:///tmp/c.pq"
    assert resolve_storage_uri("LOCAL:///tmp/c.pq", p_str) == "file:///tmp/c.pq"

    # Symlinked project_root normalizes both link-relative and realpath-resolved paths.
    link_proj = tmp_path / "link_proj"
    link_proj.symlink_to(proj, target_is_directory=True)
    assert local_storage_uri(
        str(link_proj / "data" / "sub" / "cats.parquet"), str(link_proj)
    ) == ("data/sub/cats.parquet")
    assert local_storage_uri(str(inside_f.resolve()), str(link_proj)) == (
        "data/sub/cats.parquet"
    )
    assert (
        local_storage_uri(str(link_proj / "data" / "escaped.parquet"), str(link_proj))
        == out_uri
    )

    for esc_rel, root in (
        ("data/escaped.parquet", p_str),
        ("data/link_dir/dogs.parquet", p_str),
        ("data/escaped.parquet", str(link_proj)),
        ("data/sub/cats.parquet", None),
    ):
        with pytest.raises(ValueError, match="resolves outside project root"):
            resolve_storage_uri(esc_rel, root)

    for u in ("data/c.pq", "file:///tmp/c.pq", "FILE:///tmp/c.pq", "local:///tmp/c.pq"):
        assert is_local_storage_uri(u) is True
    for u in ("s3://bkt/c.pq", "gs://bkt/c.pq"):
        assert is_local_storage_uri(u) is False

    bad_rels = ". .. ../x a/../b a/./b /abs dir/ a//b a\\b C:/x C:x data/C:x"
    for bad_rel in ("", *bad_rels.split()):
        with pytest.raises(ValueError, match="Invalid portable relative storage path"):
            resolve_storage_uri(bad_rel, p_str)


def test_stat_and_blob_sha1_atomic_and_rejects_mid_hash_change(tmp_path, monkeypatch):
    import os
    from types import SimpleNamespace

    from datachain.lib.external_storage import blob_sha1, stat_and_blob_sha1

    f = tmp_path / "data.bin"
    f.write_bytes(b"hello world")
    st = os.stat(f)
    size, mtime, sha1 = stat_and_blob_sha1(str(f))
    assert (size, mtime, sha1) == (st.st_size, st.st_mtime, blob_sha1(str(f)))

    # Mutating size or mtime between pre-hash and post-hash fstat must raise OSError.
    orig_fstat = os.fstat
    calls = 0

    def mutated_fstat(fd):
        nonlocal calls
        calls += 1
        real = orig_fstat(fd)
        if calls == 2:
            return SimpleNamespace(
                st_size=real.st_size + 1,
                st_mtime=real.st_mtime,
                st_mtime_ns=real.st_mtime_ns,
            )
        return real

    monkeypatch.setattr(os, "fstat", mutated_fstat)
    with pytest.raises(OSError, match="File changed while hashing"):
        stat_and_blob_sha1(str(f))


def test_added_file_columns_restricts_to_file_models_and_compatible_annotations():
    import sqlalchemy as sa

    from datachain.lib.data_model import DataModel
    from datachain.lib.file import File, ImageFile, TextFile
    from datachain.lib.signal_schema import SignalSchema
    from datachain.query.dataset import _added_file_columns

    class NonFileIntMd5(DataModel):
        path: str = ""
        md5: int = 0
        is_deleted: int = 0

    class NonFileStrMd5(DataModel):
        path: str = ""
        md5: str = "unset"
        is_deleted: bool = False

    class NullableMd5File(File):
        md5: str | None = None  # type: ignore[assignment]
        is_deleted: bool | None = None  # type: ignore[assignment]

    class IntMd5File(File):
        md5: int = 0  # type: ignore[assignment]
        is_deleted: int = 0  # type: ignore[assignment]

    class Wrapper(DataModel):
        f: File
        other: NonFileStrMd5

    file_partial = SignalSchema({"file": File}).to_partial(
        "file.path", "file.md5", "file.is_deleted"
    )
    img_partial = SignalSchema({"img": ImageFile}).to_partial(
        "img.path", "img.md5", "img.is_deleted"
    )
    nonfile_partial = SignalSchema({"nf": NonFileStrMd5}).to_partial(
        "nf.path", "nf.md5", "nf.is_deleted"
    )

    schema = SignalSchema(
        {
            "file": File,
            "img": ImageFile,
            "txt": TextFile,
            "opt_file": File | None,
            "union_item": File | NonFileStrMd5,
            "opt_union": ImageFile | NonFileIntMd5 | None,
            "wrap": Wrapper | None,
            "nf_int": NonFileIntMd5,
            "nf_str": NonFileStrMd5,
            "null_md5_file": NullableMd5File,
            "int_md5_file": IntMd5File,
            "partial_file": file_partial.values["file"],
            "partial_img": img_partial.values["img"],
            "partial_nf": nonfile_partial.values["nf"],
        }
    )

    md = sa.MetaData()
    table = sa.Table(
        "legacy",
        md,
        sa.Column("file__path", sa.String),
        sa.Column("img__path", sa.String),
        sa.Column("txt__path", sa.String),
        sa.Column("opt_file___type_tag", sa.String),
        sa.Column("opt_file__path", sa.String),
        sa.Column("union_item___type_tag", sa.String),
        sa.Column("union_item__File__path", sa.String),
        sa.Column("union_item__NonFileStrMd5__path", sa.String),
        sa.Column("opt_union___type_tag", sa.String),
        sa.Column("opt_union__ImageFile__path", sa.String),
        sa.Column("opt_union__NonFileIntMd5__path", sa.String),
        sa.Column("wrap___type_tag", sa.String),
        sa.Column("wrap__f__path", sa.String),
        sa.Column("wrap__other__path", sa.String),
        sa.Column("nf_int__path", sa.String),
        sa.Column("nf_str__path", sa.String),
        sa.Column("null_md5_file__path", sa.String),
        sa.Column("int_md5_file__path", sa.String),
        sa.Column("partial_file__path", sa.String),
        sa.Column("partial_img__path", sa.String),
        sa.Column("partial_nf__path", sa.String),
    )

    added = {col.name: col for col in _added_file_columns(table, schema)}

    non_nullable_roots = (
        "file",
        "img",
        "txt",
        "partial_file",
        "partial_img",
    )
    nullable_roots = (
        "opt_file",
        "union_item__File",
        "opt_union__ImageFile",
        "wrap__f",
    )
    expected = {
        f"{root}__{field}"
        for root in (*non_nullable_roots, *nullable_roots)
        for field in ("md5", "is_deleted")
    }
    assert set(added) == expected

    for root in non_nullable_roots:
        for field in ("md5", "is_deleted"):
            assert not getattr(added[f"{root}__{field}"].type, "dc_nullable", False)

    for root in nullable_roots:
        for field in ("md5", "is_deleted"):
            assert getattr(added[f"{root}__{field}"].type, "dc_nullable", False)


def test_added_file_columns_rejects_sibling_physical_name_collision(test_session):
    import sqlalchemy as sa

    import datachain as dc
    from datachain.lib.data_model import DataModel
    from datachain.lib.file import File
    from datachain.lib.signal_schema import SignalSchema, SignalSchemaError
    from datachain.query.dataset import _added_file_columns

    class Wrapper(DataModel):
        file: File
        file__md5: str = "labels"

    class UpperCaseWrapper(DataModel):
        file: File
        file__MD5: str = "labels"  # noqa: N815

    md = sa.MetaData()
    table = sa.Table(
        "legacy_collision",
        md,
        sa.Column("w__file__path", sa.String),
        sa.Column("w__file__md5", sa.String),
    )
    with pytest.raises(SignalSchemaError, match=r"w\.file\.md5.*w\.file__md5"):
        _added_file_columns(table, SignalSchema({"w": Wrapper}))

    case_table = sa.Table(
        "legacy_case_collision",
        md,
        sa.Column("w__file__path", sa.String),
        sa.Column("w__file__MD5", sa.String),
    )
    with pytest.raises(SignalSchemaError, match=r"w\.file\.md5.*w\.file__MD5"):
        _added_file_columns(case_table, SignalSchema({"w": UpperCaseWrapper}))

    top_table = sa.Table(
        "legacy_top_collision",
        md,
        sa.Column("file__path", sa.String),
        sa.Column("file__md5", sa.String),
    )
    with pytest.raises(SignalSchemaError, match=r"file\.md5.*file__md5"):
        _added_file_columns(top_table, SignalSchema({"file": File, "file__md5": str}))

    # Simulate a stored dataset with w.file (8 fields) and sibling w.file__md5.
    class LegacyFile(DataModel):
        source: str = ""
        path: str = ""
        size: int = 0
        version: str = ""
        etag: str = ""
        is_latest: bool = True
        last_modified: datetime = datetime(1970, 1, 1, tzinfo=UTC)
        location: dict | list[dict] | None = None

    class LegacyWrapper(DataModel):
        file: LegacyFile
        file__md5: str = "labels"

    ds = dc.read_values(
        w=[LegacyWrapper(file=LegacyFile(path="p"), file__md5="labels")],
        session=test_session,
    ).save("colliding_wrapper")
    metastore = test_session.catalog.metastore
    raw_schema = SignalSchema({"w": Wrapper}).serialize()
    for ct in raw_schema.get("_custom_types", {}).values():
        if isinstance(ct, dict) and ct.get("name", "").startswith("File@"):
            ct["fields"].pop("md5", None)
            ct["fields"].pop("is_deleted", None)
    metastore.update_dataset_version(
        ds.dataset, ds.dataset.latest_version, feature_schema=raw_schema
    )
    with pytest.raises(SignalSchemaError, match=r"w\.file\.md5.*w\.file__md5"):
        dc.read_dataset("colliding_wrapper", session=test_session).to_values("w")

    class DeletedWrapper(DataModel):
        file: File
        file__is_deleted: bool = True

    class LegacyDeletedWrapper(DataModel):
        file: LegacyFile
        file__is_deleted: bool = True

    ds_del = dc.read_values(
        w=[LegacyDeletedWrapper(file=LegacyFile(path="p"), file__is_deleted=True)],
        session=test_session,
    ).save("colliding_deleted_wrapper")
    raw_del_schema = SignalSchema({"w": DeletedWrapper}).serialize()
    for ct in raw_del_schema.get("_custom_types", {}).values():
        if isinstance(ct, dict) and ct.get("name", "").startswith("File@"):
            ct["fields"].pop("md5", None)
            ct["fields"].pop("is_deleted", None)
    metastore.update_dataset_version(
        ds_del.dataset, ds_del.dataset.latest_version, feature_schema=raw_del_schema
    )
    with pytest.raises(
        SignalSchemaError, match=r"w\.file\.is_deleted.*w\.file__is_deleted"
    ):
        dc.read_dataset("colliding_deleted_wrapper", session=test_session).to_values(
            "w"
        )

    class UpperDeletedWrapper(DataModel):
        file: File
        file__IS_DELETED: bool = True  # noqa: N815

    upper_del_table = sa.Table(
        "legacy_upper_deleted_collision",
        md,
        sa.Column("w__file__path", sa.String),
        sa.Column("w__file__IS_DELETED", sa.Boolean),
    )
    with pytest.raises(
        SignalSchemaError, match=r"w\.file\.is_deleted.*w\.file__IS_DELETED"
    ):
        _added_file_columns(upper_del_table, SignalSchema({"w": UpperDeletedWrapper}))


def test_key_present_treats_empty_string_tag_as_absent():
    import sqlalchemy as sa

    from datachain.lib.file import File
    from datachain.lib.signal_schema import SignalSchema
    from datachain.query.dataset import _added_file_columns

    engine = sa.create_engine("sqlite:///:memory:")
    md = sa.MetaData()
    table = sa.Table(
        "legacy_tags",
        md,
        sa.Column("id", sa.Integer),
        sa.Column("opt___type_tag", sa.String),
        sa.Column("opt__path", sa.String),
    )
    md.create_all(engine)
    added = _added_file_columns(table, SignalSchema({"opt": File | None}))
    assert [c.name for c in added] == ["opt__md5", "opt__is_deleted"]

    with engine.begin() as conn:
        conn.execute(
            table.insert(),
            [
                {"id": 1, "opt___type_tag": "File", "opt__path": "a"},
                {"id": 2, "opt___type_tag": None, "opt__path": None},
                {"id": 3, "opt___type_tag": "", "opt__path": ""},
            ],
        )
        rows = conn.execute(
            sa.select(table.c.id, *added).select_from(table).order_by(table.c.id)
        ).fetchall()
    engine.dispose()
    assert rows == [(1, "", False), (2, None, None), (3, None, None)]
