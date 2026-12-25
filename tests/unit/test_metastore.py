import base64
import json
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import pytest
import sqlalchemy as sa

import datachain as dc
from datachain.checkpoint import Checkpoint, CheckpointStatus
from datachain.checkpoint_event import CheckpointEvent
from datachain.data_storage.job import JobQueryType, JobStatus
from datachain.data_storage.serializer import deserialize
from datachain.data_storage.sqlite import SCHEMA_VERSION, SQLiteMetastore
from datachain.dataset import DatasetListVersion, DatasetStatus, DatasetVersion
from datachain.error import (
    ConcurrentDatasetModificationError,
    DatasetStateNotLoadedError,
    OutdatedDatabaseSchemaError,
)
from datachain.lib.dc.listings import read_listing_dataset
from datachain.lib.listing import parse_listing_uri
from tests.conftest import cleanup_sqlite_db

STORAGE_UPDATE_ERROR = (
    r"Cannot update storage outside CREATED|Invalid dataset version storage"
)


def test_sqlite_metastore(sqlite_db):
    obj = SQLiteMetastore(db=sqlite_db)
    assert obj.db == sqlite_db

    # Test clone
    obj2 = obj.clone()
    try:
        assert isinstance(obj2, SQLiteMetastore)
        assert obj2.db.db_file == sqlite_db.db_file
        assert obj2.clone_params() == obj.clone_params()

        # Test serialization JSON format
        serialized = obj.serialize()
        assert serialized
        raw = base64.b64decode(serialized.encode())
        data = json.loads(raw.decode())
        assert data["callable"] == "sqlite.metastore.init_after_clone"
        assert data["args"] == []
        nested = data["kwargs"]["db_clone_params"]
        assert nested["callable"] == "sqlite.from_db_file"
        assert nested["args"] == [":memory:"]
        assert nested["kwargs"] == {}

        obj3 = deserialize(serialized)
        try:
            assert isinstance(obj3, SQLiteMetastore)
            assert obj3.db.db_file == sqlite_db.db_file
            assert obj3.clone_params() == obj.clone_params()
        finally:
            obj3.close_on_exit()
    finally:
        obj2.close_on_exit()


def test_record_dataset_version_access_is_noop(sqlite_db):
    metastore = SQLiteMetastore(db=sqlite_db)
    dataset = metastore.create_dataset("accessed")

    assert metastore.record_dataset_version_access(dataset, "1.0.0") is None


def test_query_records_each_dataset_version_access(test_session, mocker):
    first = dc.read_values(value=[1], session=test_session).save("first")
    second = dc.read_values(value=[2], session=test_session).save("second")
    recorder = mocker.spy(
        test_session.catalog.metastore,
        "record_dataset_version_access",
    )

    first.union(second).to_records()

    assert recorder.call_count == 2
    assert {(call.args[0].name, call.args[1]) for call in recorder.call_args_list} == {
        ("first", first.version),
        ("second", second.version),
    }


def test_read_listing_dataset_records_listing_version_access(
    test_session, tmp_dir, mocker
):
    (tmp_dir / "a.txt").write_text("a")
    uri = tmp_dir.as_uri()
    dc.read_storage(uri, session=test_session).exec()
    ds_name, _, _ = parse_listing_uri(uri)
    recorder = mocker.spy(
        test_session.catalog.metastore,
        "record_dataset_version_access",
    )

    chain, listing_version = read_listing_dataset(ds_name, session=test_session)
    chain.to_values("file")

    assert recorder.call_count == 1
    dataset, version = recorder.call_args.args
    assert dataset.name == ds_name
    assert version == listing_version.version


def test_outdated_schema_meta_not_present():
    metastore = SQLiteMetastore(db_file=":memory:")
    try:
        metastore.db.drop_table(metastore._meta)

        with pytest.raises(OutdatedDatabaseSchemaError):
            SQLiteMetastore(db_file=":memory:")

        cleanup_sqlite_db(metastore.db.clone(), metastore.default_table_names)
    finally:
        metastore.close_on_exit()


def test_outdated_schema():
    metastore = SQLiteMetastore(db_file=":memory:")
    try:
        # update schema version to be lower than current one
        stmt = (
            metastore._meta.update()
            .where(metastore._meta.c.id == 1)
            .values(schema_version=SCHEMA_VERSION - 1)
        )
        metastore.db.execute(stmt)

        with pytest.raises(OutdatedDatabaseSchemaError):
            SQLiteMetastore(db_file=":memory:")

        cleanup_sqlite_db(metastore.db.clone(), metastore.default_table_names)
    finally:
        metastore.close_on_exit()


def test_expire_checkpoints():
    metastore = SQLiteMetastore(db_file=":memory:")
    try:
        now = datetime.now(UTC)
        old = now - timedelta(hours=2)
        ttl_threshold = now - timedelta(hours=1)

        job1_id = metastore.create_job(
            "job1", "q", query_type=JobQueryType.PYTHON, status=JobStatus.COMPLETE
        )
        job2_id = metastore.create_job(
            "job2", "q", query_type=JobQueryType.PYTHON, status=JobStatus.COMPLETE
        )

        # Job1: all checkpoints older than TTL
        metastore.get_or_create_checkpoint(job1_id, "hash_a")
        metastore.get_or_create_checkpoint(job1_id, "hash_b")

        # Job2: has one active (recent) checkpoint
        metastore.get_or_create_checkpoint(job2_id, "hash_c")
        metastore.get_or_create_checkpoint(job2_id, "hash_d")

        # Backdate job1 checkpoints and one of job2's checkpoints
        ch = metastore._checkpoints
        metastore.db.execute(
            ch.update().where(ch.c.job_id == job1_id).values(created_at=old)
        )
        metastore.db.execute(
            ch.update()
            .where(ch.c.job_id == job2_id)
            .where(ch.c.hash == "hash_c")
            .values(created_at=old)
        )

        assert list(metastore.list_checkpoints(status=CheckpointStatus.EXPIRED)) == []

        # Expire checkpoints — only job1's should be marked EXPIRED
        checkpoints, inactive_group_ids = metastore.expire_checkpoints(ttl_threshold)

        assert len(checkpoints) == 2
        assert all(cp.job_id == job1_id for cp in checkpoints)
        assert inactive_group_ids == [job1_id]

        # Job2's checkpoints are untouched (has one recent checkpoint)
        job2_checkpoints = list(metastore.list_checkpoints(job_ids=[job2_id]))
        assert len(job2_checkpoints) == 2
        assert all(cp.status == CheckpointStatus.ACTIVE for cp in job2_checkpoints)
    finally:
        metastore.close_on_exit()


def test_get_dataset_can_skip_preview_loading(test_session):
    ds = dc.read_values(value=["a", "b"], session=test_session).save("preview-ds")
    metastore = test_session.catalog.metastore

    with_preview = metastore.get_dataset(
        ds.name,
        versions=None,
        include_preview=True,
    )
    without_preview = metastore.get_dataset(
        ds.name,
        versions=None,
        include_preview=False,
    )

    assert with_preview.get_version("1.0.0").preview is not None
    with pytest.raises(DatasetStateNotLoadedError):
        _ = without_preview.get_version("1.0.0").preview


def test_update_dataset_version_marks_preview_loaded_after_explicit_preview_update(
    test_session,
):
    ds = dc.read_values(value=["a", "b"], session=test_session).save(
        "preview-update-ds"
    )
    metastore = test_session.catalog.metastore

    without_preview = metastore.get_dataset(
        ds.name,
        versions=None,
        include_preview=False,
    )
    version = without_preview.get_version("1.0.0")

    with pytest.raises(DatasetStateNotLoadedError):
        _ = version.preview

    updated = metastore.update_dataset_version(
        without_preview,
        "1.0.0",
        preview=[{"sys__id": 1, "value": "updated"}],
    )

    assert updated._preview_loaded is True
    assert updated.preview == [{"sys__id": 1, "value": "updated"}]
    assert updated.to_dict()["_preview_loaded"] is True


def test_dataset_record_versions_setter_marks_loaded(test_session):
    ds = dc.read_values(value=["a", "b"], session=test_session).save("setter-ds")
    metastore = test_session.catalog.metastore

    record = metastore.get_dataset(ds.name, versions=())
    with pytest.raises(DatasetStateNotLoadedError):
        _ = record.versions

    loaded = metastore.get_dataset(ds.name, versions=None)
    record.versions = loaded.versions

    assert record.versions == loaded.versions


def test_list_datasets_single_version(metastore):
    ds = metastore.create_dataset("list-single")
    metastore.create_dataset_version(ds, "1.0.0", DatasetStatus.COMPLETE)

    results = {d.name: d for d in metastore.list_datasets()}
    assert "list-single" in results
    assert len(results["list-single"].versions) == 1
    assert results["list-single"].versions[0].version == "1.0.0"


def test_list_datasets_multiple_versions_sorted(metastore):
    ds = metastore.create_dataset("list-multi")
    for v in ("2.0.0", "1.0.0", "3.0.0"):
        metastore.create_dataset_version(ds, v, DatasetStatus.COMPLETE)

    results = {d.name: d for d in metastore.list_datasets()}
    assert [v.version for v in results["list-multi"].versions] == [
        "1.0.0",
        "2.0.0",
        "3.0.0",
    ]


def test_list_datasets_empty(metastore):
    assert list(metastore.list_datasets()) == []


def test_list_datasets_hides_removed_by_default(metastore):
    ds = metastore.create_dataset("list-removed")
    metastore.create_dataset_version(ds, "1.0.0", DatasetStatus.COMPLETE)
    metastore.create_dataset_version(ds, "1.0.1", DatasetStatus.REMOVED)

    results = {d.name: d for d in metastore.list_datasets()}
    assert [v.version for v in results["list-removed"].versions] == ["1.0.0"]


def test_list_datasets_include_removed(metastore):
    ds = metastore.create_dataset("list-with-removed")
    metastore.create_dataset_version(ds, "1.0.0", DatasetStatus.COMPLETE)
    metastore.create_dataset_version(ds, "1.0.1", DatasetStatus.REMOVED)

    results = {d.name: d for d in metastore.list_datasets(include_removed=True)}
    versions = results["list-with-removed"].all_versions
    assert [v.version for v in versions] == ["1.0.0", "1.0.1"]
    assert versions[1].is_removed


def test_list_datasets_include_removed_includes_removing_excludes_failed(metastore):
    ds = metastore.create_dataset("list-with-removing")
    metastore.create_dataset_version(ds, "1.0.0", DatasetStatus.COMPLETE)
    metastore.create_dataset_version(ds, "1.0.1", DatasetStatus.REMOVING)
    metastore.create_dataset_version(ds, "1.0.2", DatasetStatus.FAILED)

    default = {d.name: d for d in metastore.list_datasets()}
    assert [v.version for v in default["list-with-removing"].versions] == ["1.0.0"]

    results = {d.name: d for d in metastore.list_datasets(include_removed=True)}
    versions = results["list-with-removing"].all_versions
    assert [v.version for v in versions] == ["1.0.0", "1.0.1"]
    assert versions[1].status == DatasetStatus.REMOVING
    assert versions[1].is_removed


def test_get_dataset_include_removed_includes_removing(metastore):
    ds = metastore.create_dataset("get-with-removing")
    metastore.create_dataset_version(ds, "1.0.0", DatasetStatus.COMPLETE)
    metastore.create_dataset_version(ds, "1.0.1", DatasetStatus.REMOVING)

    default = metastore.get_dataset(
        "get-with-removing", versions=None, include_incomplete=False
    )
    assert [v.version for v in default.versions] == ["1.0.0"]

    with_tombstones = metastore.get_dataset(
        "get-with-removing",
        versions=None,
        include_incomplete=False,
        include_removed=True,
    )
    versions = with_tombstones.all_versions
    assert [v.version for v in versions] == ["1.0.0", "1.0.1"]
    assert versions[1].status == DatasetStatus.REMOVING


def test_list_datasets_include_removed_lists_dataset_with_only_removed_versions(
    metastore,
):
    ds = metastore.create_dataset("tombstoned-only")
    metastore.create_dataset_version(ds, "1.0.0", DatasetStatus.REMOVED)

    assert "tombstoned-only" not in {d.name for d in metastore.list_datasets()}
    assert "tombstoned-only" in {
        d.name for d in metastore.list_datasets(include_removed=True)
    }


def test_list_datasets_include_removed_lists_dataset_with_only_removing_versions(
    metastore,
):
    ds = metastore.create_dataset("removing-only")
    metastore.create_dataset_version(ds, "1.0.0", DatasetStatus.REMOVING)

    assert "removing-only" not in {d.name for d in metastore.list_datasets()}
    assert "removing-only" in {
        d.name for d in metastore.list_datasets(include_removed=True)
    }


def test_dataset_version_storage_roundtrip(metastore):
    assert metastore._datasets_versions.c.storage.type.none_as_null is True
    reserved = {"format": "parquet", "files": []}
    storage_v2 = {
        "format": "parquet",
        "files": [{"uri": "s3://bucket/y=1/cats.parquet", "etag": "e1", "size": 1024}],
        "partitioning": {"flavor": "hive", "fields": ["y"]},
    }
    ds = metastore.create_dataset("external-roundtrip")
    ds, created_v1 = metastore.create_dataset_version(
        ds, "1.0.0", DatasetStatus.COMPLETE
    )
    assert created_v1 and ds.get_version("1.0.0").storage is None
    assert not ds.get_version("1.0.0").is_external

    import sqlalchemy as sa

    dv = metastore._datasets_versions
    q = sa.select(dv.c.version).where(dv.c.dataset_id == ds.id, dv.c.storage.is_(None))
    assert [r[0] for r in metastore.db.execute(q)] == ["1.0.0"]

    with pytest.raises(ValueError, match="Invalid dataset version storage"):
        metastore.create_dataset_version(
            ds, "2.0.0", DatasetStatus.COMPLETE, storage=storage_v2
        )
    with pytest.raises(
        ValueError,
        match=STORAGE_UPDATE_ERROR,
    ):
        metastore.update_dataset_version(ds, "1.0.0", storage=storage_v2)
    job_id = metastore.create_job(
        "ext-job", "q", query_type=JobQueryType.PYTHON, status=JobStatus.COMPLETE
    )
    ds, created_v2 = metastore.create_dataset_version(
        ds, "2.0.0", DatasetStatus.CREATED, storage=reserved, job_id=job_id
    )
    assert created_v2 and ds.get_version("2.0.0").storage == reserved
    ds_stale = metastore.get_dataset("external-roundtrip", versions=None)
    for bad_kw in (
        {"status": DatasetStatus.COMPLETE, "storage": reserved},
        {"status": DatasetStatus.COMPLETE},
    ):
        with pytest.raises(
            ValueError,
            match=r"Invalid dataset version storage|Cannot complete external dataset",
        ):
            metastore.update_dataset_version(ds, "2.0.0", **bad_kw)
    with pytest.raises(ValueError, match=STORAGE_UPDATE_ERROR):
        metastore.update_dataset_version(ds, "2.0.0", storage=storage_v2)

    updated = metastore.update_dataset_version(
        ds, "2.0.0", status=DatasetStatus.COMPLETE, storage=storage_v2
    )
    assert updated is not None and updated.storage == storage_v2 and updated.is_external
    rewritten_storage = {
        "format": "lance",
        "files": [{"uri": "s3://bucket/other.lance", "etag": "e2", "size": 10}],
    }
    assert (
        metastore.update_dataset_version(
            ds_stale,
            "2.0.0",
            status=DatasetStatus.COMPLETE,
            storage=rewritten_storage,
        )
        is None
    )
    assert (
        metastore.update_dataset_version(
            ds_stale, "2.0.0", status=DatasetStatus.CREATED
        )
        is None
    )
    for post_kw in (
        {"storage": rewritten_storage},
        {"storage": None},
        {"status": DatasetStatus.COMPLETE, "storage": storage_v2},
    ):
        with pytest.raises(
            ValueError,
            match=STORAGE_UPDATE_ERROR,
        ):
            metastore.update_dataset_version(ds, "2.0.0", **post_kw)

    reloaded = metastore.get_dataset("external-roundtrip", versions=None)
    assert reloaded.get_version("1.0.0").storage is None
    assert reloaded.get_version("2.0.0").status == DatasetStatus.COMPLETE
    assert reloaded.get_version("2.0.0").storage == storage_v2

    metastore.link_dataset_version_to_job(
        reloaded.get_version("2.0.0").id, job_id, is_creator=True
    )
    ancestry = metastore.get_dataset_version_for_job_ancestry(
        "external-roundtrip",
        reloaded.project.namespace.name,
        reloaded.project.name,
        job_id,
    )
    assert ancestry is not None and ancestry.storage == storage_v2


@pytest.mark.parametrize(
    "terminal_status",
    [DatasetStatus.COMPLETE, DatasetStatus.FAILED, DatasetStatus.REMOVED],
)
def test_external_version_cannot_be_reopened_to_created(metastore, terminal_status):
    reserved = {"format": "parquet", "files": []}
    storage = {
        "format": "parquet",
        "files": [{"uri": "s3://bucket/v1.parquet", "etag": "e1", "size": 100}],
    }
    ds = metastore.create_dataset(f"ext-reopen-{terminal_status}")
    ds, _ = metastore.create_dataset_version(
        ds, "1.0.0", DatasetStatus.CREATED, storage=reserved
    )
    ds_stale = metastore.get_dataset(ds.name, versions=None)

    if terminal_status == DatasetStatus.COMPLETE:
        updated = metastore.update_dataset_version(
            ds, "1.0.0", status=DatasetStatus.COMPLETE, storage=storage
        )
    else:
        updated = metastore.update_dataset_version(ds, "1.0.0", status=terminal_status)
    assert updated is not None and updated.status == terminal_status

    with pytest.raises(ValueError, match="Cannot reopen external dataset version"):
        metastore.update_dataset_version(ds, "1.0.0", status=DatasetStatus.CREATED)
    with pytest.raises(ValueError, match="Cannot reopen external dataset version"):
        metastore.update_dataset_version(
            ds_stale,
            "1.0.0",
            status=DatasetStatus.CREATED,
            expected_status=terminal_status,
        )

    assert (
        metastore.update_dataset_version(
            ds_stale, "1.0.0", status=DatasetStatus.CREATED
        )
        is None
    )
    assert (
        metastore.update_dataset_version(
            ds_stale, "1.0.0", status=DatasetStatus.COMPLETE, storage=storage
        )
        is None
    )

    reloaded = metastore.get_dataset(ds.name, versions=None, include_removed=True)
    assert reloaded.get_version("1.0.0").status == terminal_status
    expected_storage = (
        storage if terminal_status == DatasetStatus.COMPLETE else reserved
    )
    assert reloaded.get_version("1.0.0").storage == expected_storage


def test_external_version_cas_miss_and_idempotent_retry(metastore):
    reserved = {"format": "parquet", "files": []}
    storage_a = {
        "format": "parquet",
        "files": [{"uri": "s3://bucket/a.parquet", "etag": "ea", "size": 100}],
    }
    storage_b = {
        "format": "parquet",
        "files": [{"uri": "s3://bucket/b.parquet", "etag": "eb", "size": 200}],
    }
    job_1 = metastore.create_job("ext-cas-1", "")
    job_2 = metastore.create_job("ext-cas-2", "")

    ds = metastore.create_dataset("ext-cas-retry")
    ds, _ = metastore.create_dataset_version(
        ds, "1.0.0", DatasetStatus.CREATED, job_id=job_1, storage=reserved
    )
    completed = metastore.update_dataset_version(
        ds,
        "1.0.0",
        expected_status=DatasetStatus.CREATED,
        expected_job_id=job_1,
        status=DatasetStatus.COMPLETE,
        storage=storage_a,
    )
    assert completed is not None and completed.status == DatasetStatus.COMPLETE

    live = metastore.get_dataset("ext-cas-retry", versions=None)
    # Idempotent retry with same job_id and storage returns the committed version.
    retried = metastore.update_dataset_version(
        live,
        "1.0.0",
        expected_status=DatasetStatus.CREATED,
        expected_job_id=job_1,
        status=DatasetStatus.COMPLETE,
        storage=storage_a,
    )
    assert retried is not None and retried.storage == storage_a
    # Mismatched storage or job_id returns None (CAS miss), not ValueError.
    assert (
        metastore.update_dataset_version(
            live,
            "1.0.0",
            expected_status=DatasetStatus.CREATED,
            expected_job_id=job_1,
            status=DatasetStatus.COMPLETE,
            storage=storage_b,
        )
        is None
    )
    assert (
        metastore.update_dataset_version(
            live,
            "1.0.0",
            expected_status=DatasetStatus.CREATED,
            expected_job_id=job_2,
            status=DatasetStatus.COMPLETE,
            storage=storage_a,
        )
        is None
    )
    # Already-FAILED version with expected_status=CREATED returns None (CAS miss).
    ds_fail = metastore.create_dataset("ext-cas-failed")
    ds_fail, _ = metastore.create_dataset_version(
        ds_fail, "1.0.0", DatasetStatus.CREATED, job_id=job_1, storage=reserved
    )
    metastore.update_dataset_version(ds_fail, "1.0.0", status=DatasetStatus.FAILED)
    live_fail = metastore.get_dataset("ext-cas-failed", versions=None)
    assert (
        metastore.update_dataset_version(
            live_fail,
            "1.0.0",
            expected_status=DatasetStatus.CREATED,
            expected_job_id=job_1,
            status=DatasetStatus.COMPLETE,
            storage=storage_a,
        )
        is None
    )


def test_external_version_complete_requires_storage(metastore):
    reserved = {"format": "parquet", "files": []}
    storage = {
        "format": "parquet",
        "files": [{"uri": "s3://bucket/v1.parquet", "etag": "e1", "size": 100}],
    }
    ds = metastore.create_dataset("ext-requires-storage")
    ds, _ = metastore.create_dataset_version(
        ds, "1.0.0", DatasetStatus.CREATED, storage=reserved
    )
    with pytest.raises(
        ValueError, match="Cannot complete external dataset version without storage"
    ):
        metastore.update_dataset_version(ds, "1.0.0", status=DatasetStatus.COMPLETE)
    with pytest.raises(
        ValueError, match="Cannot complete external dataset version without storage"
    ):
        metastore.update_dataset_status(ds, DatasetStatus.COMPLETE, version="1.0.0")

    reloaded = metastore.get_dataset("ext-requires-storage", versions=None)
    assert reloaded.get_version("1.0.0").status == DatasetStatus.CREATED
    assert reloaded.get_version("1.0.0").storage == reserved

    completed = metastore.update_dataset_version(
        ds, "1.0.0", status=DatasetStatus.COMPLETE, storage=storage
    )
    assert completed is not None and completed.status == DatasetStatus.COMPLETE
    assert completed.storage == storage


def test_non_sqlite_metastore_rejects_local_storage_on_create_and_update(
    metastore, monkeypatch
):
    from datachain.data_storage.metastore import AbstractMetastore

    assert AbstractMetastore.allows_local_storage is False
    assert SQLiteMetastore.allows_local_storage is True

    monkeypatch.setattr(metastore, "allows_local_storage", False)
    ds = metastore.create_dataset("ext-remote-only")
    reserved = {"format": "parquet", "files": []}
    ds, _ = metastore.create_dataset_version(
        ds, "1.0.0", DatasetStatus.CREATED, storage=reserved
    )
    for local_storage in (
        {
            "format": "parquet",
            "files": [{"uri": "file:///cats.parquet", "etag": "e1", "size": 10}],
        },
        {
            "format": "parquet",
            "files": [{"uri": "local:///cats.parquet", "etag": "e1", "size": 10}],
        },
        {
            "format": "parquet",
            "files": [{"uri": "LOCAL:///cats.parquet", "etag": "e1", "size": 10}],
        },
        {
            "format": "parquet",
            "files": [{"uri": "data/cats.parquet", "etag": "e1", "size": 10}],
        },
        {
            "format": "lance",
            "table": {
                "uri": "local:///cats.lance",
                "version": 1,
                "timestamp": "2026-11-25T00:00:00",
            },
        },
    ):
        with pytest.raises(ValueError, match="Invalid dataset version storage"):
            metastore.create_dataset_version(
                ds, "2.0.0", DatasetStatus.CREATED, storage=local_storage
            )
        with pytest.raises(ValueError, match="Invalid dataset version storage"):
            metastore.update_dataset_version(
                ds, "1.0.0", status=DatasetStatus.COMPLETE, storage=local_storage
            )

    remote_storage = {
        "format": "parquet",
        "files": [{"uri": "s3://bucket/cats.parquet", "etag": "e1", "size": 10}],
    }
    updated = metastore.update_dataset_version(
        ds, "1.0.0", status=DatasetStatus.COMPLETE, storage=remote_storage
    )
    assert updated is not None and updated.storage == remote_storage


def test_sqlite_migrate_table_schema_adds_storage_and_tolerates_duplicate_column(
    tmp_path, monkeypatch
):
    import sqlalchemy as sa
    from sqlalchemy.schema import CreateTable

    from datachain.data_storage.sqlite import SQLiteDatabaseEngine

    db_path = str(tmp_path / "legacy.db")
    legacy_db = SQLiteDatabaseEngine.from_db_file(db_path)
    try:
        meta = sa.MetaData()
        sa.Table("datasets", meta, sa.Column("id", sa.Integer, primary_key=True))
        meta_tbl = sa.Table("meta", meta, *SQLiteMetastore._meta_columns())
        legacy_db.execute(CreateTable(meta_tbl))
        legacy_db.execute(meta_tbl.insert().values(id=1, schema_version=SCHEMA_VERSION))
        cols = [
            c
            for c in SQLiteMetastore._datasets_versions_columns()
            if getattr(c, "name", None) != "storage"
        ]
        legacy_db.execute(CreateTable(sa.Table("datasets_versions", meta, *cols)))
        stale = legacy_db.execute_str("PRAGMA table_info(datasets_versions)").fetchall()
    finally:
        legacy_db.close()

    metastore = SQLiteMetastore(db_file=db_path)
    try:
        info = metastore.db.execute_str(
            "PRAGMA table_info(datasets_versions)"
        ).fetchall()
        assert "storage" in {r[1] for r in info}
        orig_exec = metastore.db.execute_str
        monkeypatch.setattr(
            metastore.db,
            "execute_str",
            lambda sql, *a, **kw: (
                type("C", (), {"fetchall": lambda self: stale})()
                if sql.startswith("PRAGMA table_info")
                else orig_exec(sql, *a, **kw)
            ),
        )
        metastore._migrate_table_schema(metastore._datasets_versions)
    finally:
        metastore.close_on_exit()


NOW = datetime(2024, 1, 1, tzinfo=UTC)
VERSION_ROW: dict[str, Any] = {
    "id": 1,
    "uuid": "uuid",
    "dataset_id": 1,
    "version": "1.0.0",
    "status": 1,
    "created_at": NOW,
    "finished_at": None,
    "error_message": "",
    "error_stack": "",
    "num_objects": 0,
    "size": 0,
}


@pytest.mark.parametrize(
    "parse",
    [
        lambda job_id: Checkpoint.parse(uuid4(), job_id, "hash", False, NOW),
        lambda job_id: CheckpointEvent.parse(
            uuid4(), job_id, None, NOW, "UDF_SKIPPED", "UDF_MAP", *[None] * 13
        ),
        lambda job_id: DatasetVersion.parse(
            **VERSION_ROW,
            feature_schema="{}",
            script_output="",
            preview=None,
            schema="{}",
            job_id=job_id,
        ),
        lambda job_id: DatasetListVersion.parse(**VERSION_ROW, job_id=job_id),
    ],
    ids=["checkpoint", "checkpoint_event", "dataset_version", "dataset_list_version"],
)
def test_parse_returns_a_uuid_job_id_as_a_string(parse):
    job_id = uuid4()

    assert parse(job_id).job_id == str(job_id)


PUBLISH_STORAGE = {
    "format": "parquet",
    "files": [{"uri": "s3://bucket/a.parquet", "etag": "e1", "size": 10}],
}


@pytest.fixture
def reserved_with_source(metastore, request):
    job_id = metastore.create_job(
        "owner", "q", query_type=JobQueryType.PYTHON, status=JobStatus.RUNNING
    )
    source = metastore.create_dataset("publish-source")
    source, _ = metastore.create_dataset_version(
        source, "1.0.0", DatasetStatus.COMPLETE
    )
    ds = metastore.create_dataset("publish-output")
    ds, _ = metastore.create_dataset_version(
        ds,
        "1.0.0",
        DatasetStatus.CREATED,
        job_id=job_id,
        **({"storage": {"format": "parquet", "files": []}} if request.param else {}),
    )
    values = {"storage": PUBLISH_STORAGE} if request.param else {}
    return ds, source, job_id, values


def _linked_jobs(metastore, version_id):
    links = metastore._dataset_version_jobs
    return [
        str(job_id)
        for (job_id,) in metastore.db.execute(
            sa.select(links.c.job_id).where(links.c.dataset_version_id == version_id)
        )
    ]


def _assert_not_published(metastore, name):
    ds = metastore.get_dataset(
        name, versions=["1.0.0"], include_incomplete=True, include_removed=True
    )
    version = ds.get_version("1.0.0")
    assert version.status != DatasetStatus.COMPLETE
    assert _linked_jobs(metastore, version.id) == []
    assert metastore.get_direct_dataset_dependencies(ds, "1.0.0") == []


@pytest.mark.parametrize(
    "reserved_with_source", [False, True], ids=["warehouse", "external"], indirect=True
)
@pytest.mark.parametrize("change", ["removal", "owner"])
def test_publish_after_concurrent_change_writes_nothing(
    metastore, reserved_with_source, change
):
    ds, source, job_id, values = reserved_with_source
    other_job = metastore.create_job(
        "other", "q", query_type=JobQueryType.PYTHON, status=JobStatus.RUNNING
    )
    changes = {
        "removal": {"status": DatasetStatus.REMOVING},
        "owner": {"job_id": other_job},
    }
    current = metastore.get_dataset(ds.name, versions=["1.0.0"])
    metastore.update_dataset_version(current, "1.0.0", **changes[change])

    with pytest.raises(ConcurrentDatasetModificationError):
        metastore.publish_dataset_version(
            ds, "1.0.0", job_id=job_id, dependencies=[(source, "1.0.0")], **values
        )

    _assert_not_published(metastore, ds.name)


@pytest.mark.parametrize(
    "reserved_with_source", [False, True], ids=["warehouse", "external"], indirect=True
)
def test_publish_rolls_back_when_its_last_write_fails(
    metastore, monkeypatch, reserved_with_source
):
    ds, source, job_id, values = reserved_with_source
    monkeypatch.setattr(
        metastore, "update_dataset", Mock(side_effect=RuntimeError("boom"))
    )

    with pytest.raises(RuntimeError, match="boom"):
        metastore.publish_dataset_version(
            ds, "1.0.0", job_id=job_id, dependencies=[(source, "1.0.0")], **values
        )

    _assert_not_published(metastore, ds.name)


@pytest.mark.parametrize(
    "reserved_with_source", [True], ids=["external"], indirect=True
)
def test_repeated_publish_records_dependencies_once(metastore, reserved_with_source):
    ds, source, job_id, values = reserved_with_source

    values["preview"] = [{"id": 1}]

    for _ in range(2):
        published = metastore.publish_dataset_version(
            ds, "1.0.0", job_id=job_id, dependencies=[(source, "1.0.0")], **values
        )

    assert published.get_version("1.0.0").preview == [{"id": 1}]

    dependencies = metastore.get_direct_dataset_dependencies(ds, "1.0.0")
    assert [(d.name, d.version) for d in dependencies] == [("publish-source", "1.0.0")]
    assert _linked_jobs(metastore, ds.get_version("1.0.0").id) == [job_id]


@pytest.mark.parametrize(
    "reserved_with_source", [False, True], ids=["warehouse", "external"], indirect=True
)
def test_publish_of_deleted_version_raises_concurrent_modification(
    metastore, reserved_with_source
):
    ds, source, job_id, values = reserved_with_source
    metastore.remove_dataset_version(
        metastore.get_dataset(ds.name, versions=["1.0.0"]), "1.0.0"
    )

    with pytest.raises(ConcurrentDatasetModificationError):
        metastore.publish_dataset_version(
            ds, "1.0.0", job_id=job_id, dependencies=[(source, "1.0.0")], **values
        )


@pytest.mark.parametrize(
    "reserved_with_source", [True], ids=["external"], indirect=True
)
def test_repeated_publish_of_removed_version_fails(metastore, reserved_with_source):
    ds, _, job_id, values = reserved_with_source
    published = metastore.publish_dataset_version(ds, "1.0.0", job_id=job_id, **values)
    metastore.update_dataset_version(
        metastore.get_dataset(ds.name, versions=["1.0.0"]),
        "1.0.0",
        status=DatasetStatus.REMOVING,
    )

    with pytest.raises(ConcurrentDatasetModificationError):
        metastore.publish_dataset_version(published, "1.0.0", job_id=job_id, **values)
