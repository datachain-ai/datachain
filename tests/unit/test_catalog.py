import pytest

from datachain.catalog.catalog import DatasetRowsFetcher, _round_robin_batch


@pytest.mark.parametrize(
    "urls, num_workers, expected",
    [
        ([], 3, [[], [], []]),
        (["a"], 3, [["a"], [], []]),
        (["a", "b", "c"], 3, [["a"], ["b"], ["c"]]),
        (
            ["a", "b", "c", "d", "e"],
            3,
            [["a", "d"], ["b", "e"], ["c"]],
        ),
        (
            ["u0", "u1", "u2", "u3", "u4", "u5", "u6", "u7"],
            5,
            [["u0", "u5"], ["u1", "u6"], ["u2", "u7"], ["u3"], ["u4"]],
        ),
        (["a", "b"], 1, [["a", "b"]]),
    ],
)
def test_round_robin_batch(urls, num_workers, expected):
    assert _round_robin_batch(urls, num_workers) == expected


def test_fix_arrow_table_converts_optional_datetime():
    """pull_dataset must convert epoch timestamps back to datetimes for both plain
    and Optional[datetime] columns. A nullable type deserializes to an instance, a
    plain one to the class, so the column-selection must accept both."""
    import pyarrow as pa

    from datachain.dataset import parse_schema
    from datachain.sql.types import DateTime, Int

    opt_dt = DateTime()
    opt_dt.dc_nullable = True
    # serialize + parse to mirror what pull_dataset receives from the remote schema
    schema = parse_schema({"ts": DateTime().to_dict(), "ts_opt": opt_dt.to_dict()})
    fetcher = object.__new__(DatasetRowsFetcher)
    fetcher.schema = {"sys__id": Int, **schema}

    table = pa.table(
        {
            "sys__id": [1, 2],
            "ts": [1700000000, 1700000001],
            "ts_opt": [1700000000, None],
        }
    )
    out = fetcher._fix_arrow_table(table)
    assert "sys__id" not in out.column_names
    assert pa.types.is_timestamp(out.schema.field("ts").type)
    assert pa.types.is_timestamp(out.schema.field("ts_opt").type)

    # User column named "id" is NOT exempted from required-column validation
    from datachain.error import DataChainError

    fetcher.schema = {"sys__id": Int, "sys__rand": Int, "id": Int}
    with pytest.raises(DataChainError, match="missing required columns: id"):
        fetcher._fix_arrow_table(pa.table({"sys__id": [1]}))

    # Legacy Studio schema with "id" (no "sys__id") and export "sys__id" still works
    fetcher.schema = {"id": Int, "sys__rand": Int, "v": Int}
    legacy_out = fetcher._fix_arrow_table(pa.table({"sys__id": [1], "v": [42]}))
    assert legacy_out.column_names == ["v"]

    # User column named "id" is NOT exempted from required-column validation
    from datachain.error import DataChainError

    fetcher.schema = {"sys__id": Int, "sys__rand": Int, "id": Int}
    with pytest.raises(DataChainError, match="missing required columns: id"):
        fetcher._fix_arrow_table(pa.table({"sys__id": [1]}))

    # Legacy Studio schema with "id" (no "sys__id") and export "sys__id" still works
    fetcher.schema = {"id": Int, "sys__rand": Int, "v": Int}
    legacy_out = fetcher._fix_arrow_table(pa.table({"sys__id": [1], "v": [42]}))
    assert legacy_out.column_names == ["v"]


def test_mixed_warehouse_and_external_versions_complete_move_and_remove(
    test_session, mocker
):
    import sqlalchemy as sa

    import datachain as dc
    from datachain.sql.types import Int64

    catalog = test_session.catalog
    warehouse = catalog.warehouse
    cols = [sa.Column("val", Int64())]
    storage = {
        "format": "parquet",
        "files": [{"uri": "s3://bucket/v2.parquet", "etag": "e2", "size": 512}],
    }

    with pytest.raises(ValueError, match="does not accept 'storage'"):
        dc.read_values(val=[1], session=test_session)._query.save(
            "bad", storage=storage
        )
    with pytest.raises(ValueError, match="Invalid dataset version storage"):
        catalog.create_dataset("bad_ext", columns=cols, storage={})

    create_ver_spy = mocker.spy(catalog.metastore, "create_dataset_version")
    dc.read_values(val=[1, 2], session=test_session).save(
        "mixed_ds", version="1.0.0", description="wh", attrs=["w"]
    )
    assert "storage" not in create_ver_spy.call_args.kwargs
    v1_table = warehouse.dataset_table_name(
        catalog.get_dataset("mixed_ds", versions=["1.0.0"]), "1.0.0"
    )
    assert warehouse.db.has_table(v1_table)

    ds_wh = catalog.create_dataset("wh_only", version="1.0.0", columns=cols)
    with pytest.raises(ValueError, match="Cannot set storage on a warehouse"):
        catalog.complete_dataset_version(ds_wh, "1.0.0", storage=storage)
    catalog.release_reservation(ds_wh, "1.0.0", None)

    ds_v2 = catalog.create_dataset(
        "mixed_ds",
        version="2.0.0",
        columns=cols,
        feature_schema={"val": "int"},
        storage={"format": "parquet", "files": []},
    )
    catalog.complete_dataset_version(
        ds_v2,
        "2.0.0",
        num_objects=5,
        size=100,
        preview=[{"sys__id": 1, "val": 100}],
        storage=storage,
    )

    ds = catalog.get_dataset("mixed_ds", versions=None, include_preview=True)
    v2 = ds.get_version("2.0.0")
    assert not ds.get_version("1.0.0").is_external
    assert (v2.is_external, v2.storage, v2.num_objects, v2.size, v2.preview) == (
        True,
        storage,
        5,
        100,
        [{"sys__id": 1, "val": 100}],
    )
    assert not warehouse.db.has_table(warehouse.dataset_table_name(ds, "2.0.0"))
    assert warehouse.dataset_rows_count(ds, "2.0.0") == 5
    from datachain.error import DataChainError

    with pytest.raises(DataChainError, match="cp is not supported"):
        catalog.cp(["ds://mixed_ds@v2.0.0"], "out")

    dc.move_dataset("mixed_ds", "moved_ds", session=test_session)
    moved = catalog.get_dataset("moved_ds", versions=None)
    moved_v1_table = warehouse.dataset_table_name(moved, "1.0.0")
    if moved_v1_table != v1_table:
        assert not warehouse.db.has_table(v1_table)
    assert warehouse.db.has_table(moved_v1_table)
    assert not warehouse.db.has_table(warehouse.dataset_table_name(moved, "2.0.0"))

    catalog.remove_dataset_version(moved, "2.0.0", keep_metadata=True)
    after_rm = catalog.get_dataset("moved_ds", versions=None, include_removed=True)
    assert after_rm.get_version("2.0.0").is_removed and warehouse.db.has_table(
        moved_v1_table
    )

    dc.delete_dataset("moved_ds", force=True, session=test_session)
    assert not warehouse.db.has_table(moved_v1_table)
    with_removed = catalog.get_dataset("moved_ds", versions=None, include_removed=True)
    assert catalog.remove_dataset_version(with_removed, "2.0.0", keep_metadata=False)
    assert catalog.remove_dataset_version(with_removed, "1.0.0", keep_metadata=False)


def test_complete_external_dataset_version_is_atomic_and_prevents_overwrite(
    test_session, mocker
):
    import sqlalchemy as sa

    from datachain.dataset import DatasetStatus
    from datachain.error import ConcurrentDatasetModificationError
    from datachain.sql.types import Int64

    catalog = test_session.catalog
    cols = [sa.Column("val", Int64())]
    job_1 = catalog.metastore.create_job("job-1", "")
    wrong_job = catalog.metastore.create_job("wrong-job", "")
    storage_a = {
        "format": "parquet",
        "files": [{"uri": "s3://bucket/a.parquet", "etag": "ea", "size": 100}],
    }
    storage_b = {
        "format": "parquet",
        "files": [{"uri": "s3://bucket/b.parquet", "etag": "eb", "size": 200}],
    }

    ds_a = catalog.create_dataset(
        "atomic_ext",
        version="1.0.0",
        columns=cols,
        job_id=job_1,
        storage={"format": "parquet", "files": []},
    )
    ds_b = catalog.get_dataset("atomic_ext", versions=["1.0.0"])

    with pytest.raises(ConcurrentDatasetModificationError):
        catalog.complete_dataset_version(
            ds_a,
            "1.0.0",
            expected_job_id=wrong_job,
            storage=storage_a,
        )

    update_spy = mocker.spy(catalog.metastore, "update_dataset_version")
    completed = catalog.complete_dataset_version(
        ds_a,
        "1.0.0",
        expected_job_id=job_1,
        num_objects=3,
        size=100,
        preview=[{"sys__id": 1, "val": 42}],
        script_output="ok",
        storage=storage_a,
    )
    assert update_spy.call_count == 1
    assert update_spy.call_args.kwargs["status"] == DatasetStatus.COMPLETE
    assert update_spy.call_args.kwargs["expected_status"] == DatasetStatus.CREATED
    assert update_spy.call_args.kwargs["expected_job_id"] == job_1
    assert update_spy.call_args.kwargs["storage"] == storage_a
    assert completed.status == DatasetStatus.COMPLETE
    assert completed.get_version("1.0.0").storage == storage_a

    job_2 = catalog.metastore.create_job("job-2", "")
    ds_cols = catalog.create_dataset(
        "atomic_ext_cols",
        version="1.0.0",
        columns=cols,
        job_id=job_2,
        storage={"format": "parquet", "files": []},
    )
    from datachain.sql.types import String

    updated_schema = {"val": Int64().to_dict(), "label": String().to_dict()}
    catalog.complete_dataset_version(
        ds_cols,
        "1.0.0",
        expected_job_id=job_2,
        schema=updated_schema,
        storage=storage_a,
    )
    reloaded_cols = catalog.get_dataset("atomic_ext_cols", versions=["1.0.0"])
    assert set(reloaded_cols.get_version("1.0.0").schema) == {"val", "label"}

    with pytest.raises(ConcurrentDatasetModificationError):
        catalog.complete_dataset_version(
            ds_b,
            "1.0.0",
            expected_job_id=job_1,
            num_objects=9,
            size=200,
            storage=storage_b,
        )

    reloaded = catalog.get_dataset(
        "atomic_ext", versions=["1.0.0"], include_preview=True
    )
    v1 = reloaded.get_version("1.0.0")
    assert v1.status == DatasetStatus.COMPLETE
    assert v1.storage == storage_a
    assert (v1.num_objects, v1.size, v1.preview) == (
        3,
        100,
        [{"sys__id": 1, "val": 42}],
    )


def test_catalog_rejects_local_uris_when_local_storage_disallowed(
    test_session, monkeypatch
):
    import sqlalchemy as sa

    from datachain.error import DataChainError
    from datachain.sql.types import Int64

    catalog = test_session.catalog
    cols = [sa.Column("val", Int64())]
    monkeypatch.setattr(catalog.metastore, "allows_local_storage", False)

    ds = catalog.create_dataset(
        "remote_catalog_ext",
        version="1.0.0",
        columns=cols,
        storage={"format": "parquet", "files": []},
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
    ):
        with pytest.raises(DataChainError, match="Local-path external dataset"):
            catalog.create_dataset(
                "remote_catalog_ext_bad",
                version="1.0.0",
                columns=cols,
                storage=local_storage,
            )
        with pytest.raises(DataChainError, match="Local-path external dataset"):
            catalog.complete_dataset_version(ds, "1.0.0", storage=local_storage)
