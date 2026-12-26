import os
import pathlib
from unittest.mock import patch

import pytest

from datachain.catalog.loader import (
    get_catalog,
    get_metastore,
    get_udf_distributor_class,
    get_warehouse,
)
from datachain.data_storage.duckdb import DuckDBWarehouse
from datachain.data_storage.sqlite import SQLiteMetastore


class DistributedClass:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def test_get_metastore(sqlite_db):
    metastore = SQLiteMetastore(db=sqlite_db.clone())
    try:
        assert metastore.db.db_file == sqlite_db.db_file

        with patch.dict(os.environ, {"DATACHAIN__METASTORE": metastore.serialize()}):
            metastore2 = get_metastore()
            try:
                assert metastore2
                assert isinstance(metastore2, SQLiteMetastore)
                assert metastore2.db.db_file == sqlite_db.db_file
                assert metastore2.clone_params() == metastore.clone_params()
            finally:
                metastore2.close_on_exit()

        with patch.dict(os.environ, {"DATACHAIN__METASTORE": "dummy"}):
            with patch(
                "datachain.data_storage.serializer.deserialize",
                return_value=object(),
            ):
                with pytest.raises(RuntimeError, match="instance of AbstractMetastore"):
                    get_metastore()
    finally:
        metastore.close_on_exit()


def test_get_warehouse(tmp_path):
    warehouse = DuckDBWarehouse(
        datasets_dir=str(tmp_path / "datasets"),
        checkpoints_dir=str(tmp_path / "checkpoints"),
        temp_dir=str(tmp_path / "tmp"),
    )
    try:
        with patch.dict(os.environ, {"DATACHAIN__WAREHOUSE": warehouse.serialize()}):
            warehouse2 = get_warehouse()
            try:
                assert warehouse2
                assert isinstance(warehouse2, DuckDBWarehouse)
                assert warehouse2.clone_params() == warehouse.clone_params()
            finally:
                warehouse2.close_on_exit()
        with patch.dict(os.environ, {"DATACHAIN__WAREHOUSE": "dummy"}):
            with patch(
                "datachain.data_storage.serializer.deserialize",
                return_value=object(),
            ):
                with pytest.raises(RuntimeError, match="instance of AbstractWarehouse"):
                    get_warehouse()
    finally:
        warehouse.close_on_exit()


def test_get_catalog_in_memory_with_env_config_uses_in_memory_local(
    tmp_path, monkeypatch
):
    db_file = str(tmp_path / "studio.db")
    with (
        SQLiteMetastore(db_file=db_file) as ms,
        DuckDBWarehouse(
            datasets_dir=str(tmp_path / "datasets"),
            checkpoints_dir=str(tmp_path / "checkpoints"),
            temp_dir=str(tmp_path / "tmp"),
        ) as wh,
    ):
        for kind, store in (("METASTORE", ms), ("WAREHOUSE", wh)):
            monkeypatch.setenv(f"DATACHAIN__{kind}", store.serialize())
            monkeypatch.setenv(f"DATACHAIN_{kind}", "not.an.importable.Store")
            monkeypatch.setenv(f"DATACHAIN_{kind}_ARG_DB_FILE", str(tmp_path / "x.db"))

        with get_catalog(in_memory=True) as catalog:
            assert isinstance(catalog.metastore, SQLiteMetastore)
            assert catalog.metastore.db.db_file == ":memory:"
            assert isinstance(catalog.warehouse, DuckDBWarehouse)
            assert catalog.warehouse.db._root.in_memory is True


def test_get_distributed_class(monkeypatch):
    monkeypatch.delenv("DATACHAIN_DISTRIBUTED_DISABLED", raising=False)

    with patch.dict(os.environ, {"DATACHAIN_DISTRIBUTED": ""}):
        assert get_udf_distributor_class() is None

    with patch.dict(
        os.environ,
        {"DATACHAIN_DISTRIBUTED": "tests.unit.test_catalog_loader.DistributedClass"},
    ):
        distributed_class = get_udf_distributor_class()
        assert distributed_class == DistributedClass
        assert distributed_class is not None
        assert distributed_class.__name__ == "DistributedClass"
        assert distributed_class.__module__ == "tests.unit.test_catalog_loader"

    with patch.dict(
        os.environ,
        {
            "DATACHAIN_DISTRIBUTED_PYTHONPATH": str(pathlib.Path(__file__).parent),
            "DATACHAIN_DISTRIBUTED": "test_catalog_loader.DistributedClass",
        },
    ):
        distributed_class = get_udf_distributor_class()
        assert distributed_class is not None
        assert distributed_class.__name__ == "DistributedClass"
        assert distributed_class.__module__ == "test_catalog_loader"

    with patch.dict(
        os.environ,
        {"DATACHAIN_DISTRIBUTED": "tests.unit.test_catalog_loader.NonExistent"},
    ):
        with pytest.raises(AttributeError, match="has no attribute 'NonExistent'"):
            get_udf_distributor_class()

    with patch.dict(os.environ, {"DATACHAIN_DISTRIBUTED": "DistributionClass"}):
        with pytest.raises(
            RuntimeError, match="Invalid DATACHAIN_DISTRIBUTED import path"
        ):
            get_udf_distributor_class()


def test_get_catalog(sqlite_db, tmp_path):
    metastore = SQLiteMetastore(db=sqlite_db.clone())
    warehouse = DuckDBWarehouse(
        datasets_dir=str(tmp_path / "datasets"),
        checkpoints_dir=str(tmp_path / "checkpoints"),
        temp_dir=str(tmp_path / "tmp"),
    )
    env = {
        "DATACHAIN__METASTORE": metastore.serialize(),
        "DATACHAIN__WAREHOUSE": warehouse.serialize(),
    }

    with patch.dict(os.environ, env):
        catalog = get_catalog()
        try:
            assert catalog

            assert catalog.metastore
            assert isinstance(catalog.metastore, SQLiteMetastore)
            assert catalog.metastore.db.db_file == sqlite_db.db_file
            assert catalog.metastore.clone_params() == metastore.clone_params()

            assert catalog.warehouse
            assert isinstance(catalog.warehouse, DuckDBWarehouse)
            assert catalog.warehouse.clone_params() == warehouse.clone_params()
        finally:
            catalog.metastore.close_on_exit()
            catalog.warehouse.close_on_exit()

    metastore.close_on_exit()
    warehouse.close_on_exit()


def test_get_catalog_in_memory_blocked_in_udf_worker():
    from datachain.catalog.loader import set_in_udf_worker

    set_in_udf_worker(True)
    try:
        with pytest.raises(RuntimeError, match="Cannot open catalog"):
            get_catalog(in_memory=True)
    finally:
        set_in_udf_worker(False)


def test_in_memory_sessions_share_refcounted_duckdb_root():
    import datachain as dc
    from datachain.query.session import Session

    s1 = Session("mem1", in_memory=True)
    s2 = Session("mem2", in_memory=True)
    try:
        dc.read_values(x=[10, 20, 30], session=s1).save("shared_mem_ds")
        assert dc.read_dataset("shared_mem_ds", session=s2).order_by("x").to_values(
            "x"
        ) == [10, 20, 30]

        # Closing s1 must leave s2 fully usable.
        s1._close()
        s1.catalog.close()
        assert dc.read_dataset("shared_mem_ds", session=s2).order_by("x").to_values(
            "x"
        ) == [10, 20, 30]
    finally:
        s1._close()
        s1.catalog.close()
        s2._close()
        s2.catalog.close()


def test_get_warehouse_legacy_sqlite_env_compat(tmp_path, monkeypatch):
    legacy_db = str(tmp_path / "legacy.db")
    monkeypatch.delenv("DATACHAIN__WAREHOUSE", raising=False)
    monkeypatch.setenv(
        "DATACHAIN_WAREHOUSE", "datachain.data_storage.sqlite.SQLiteWarehouse"
    )
    monkeypatch.setenv("DATACHAIN_WAREHOUSE_ARG_DB_FILE", legacy_db)
    monkeypatch.setenv("DATACHAIN_WAREHOUSE_ARG_DATASETS_DIR", str(tmp_path / "ds"))
    monkeypatch.setenv("DATACHAIN_WAREHOUSE_ARG_CHECKPOINTS_DIR", str(tmp_path / "cp"))
    monkeypatch.setenv("DATACHAIN_WAREHOUSE_ARG_TEMP_DIR", str(tmp_path / "tmp"))

    with pytest.warns(DeprecationWarning) as record:
        wh = get_warehouse()
    try:
        assert isinstance(wh, DuckDBWarehouse)
        assert wh.db._root.legacy_sqlite_db == legacy_db
        messages = [str(w.message) for w in record]
        assert any("SQLiteWarehouse" in m for m in messages)
        assert any("DB_FILE" in m for m in messages)
    finally:
        wh.close_on_exit()


def test_get_warehouse_custom_db_file_isolates_roots(tmp_path, monkeypatch):
    monkeypatch.delenv("DATACHAIN__WAREHOUSE", raising=False)
    monkeypatch.delenv("DATACHAIN_WAREHOUSE", raising=False)
    for var in (
        "DATACHAIN_WAREHOUSE_ARG_DATASETS_DIR",
        "DATACHAIN_WAREHOUSE_ARG_CHECKPOINTS_DIR",
        "DATACHAIN_WAREHOUSE_ARG_TEMP_DIR",
    ):
        monkeypatch.delenv(var, raising=False)

    db_a = str(tmp_path / "a.db")
    db_b = str(tmp_path / "b.db")

    monkeypatch.setenv("DATACHAIN_WAREHOUSE_ARG_DB_FILE", db_a)
    with pytest.warns(DeprecationWarning):
        wh_a = get_warehouse()

    monkeypatch.setenv("DATACHAIN_WAREHOUSE_ARG_DB_FILE", db_b)
    with pytest.warns(DeprecationWarning):
        wh_b = get_warehouse()

    try:
        assert wh_a.db._root.datasets_dir != wh_b.db._root.datasets_dir
        assert wh_a.db._root.checkpoints_dir != wh_b.db._root.checkpoints_dir
        assert wh_a.db._root.legacy_sqlite_db == db_a
        assert wh_b.db._root.legacy_sqlite_db == db_b
    finally:
        wh_a.close_on_exit()
        wh_b.close_on_exit()


def test_in_memory_direct_clone_holds_shared_root_lease():
    import datachain as dc
    from datachain.query.session import Session

    s1 = Session("memCloneOrig", in_memory=True)
    saved = dc.read_values(x=[1, 2, 3], session=s1).save("mem_clone_ds")
    table_name = s1.catalog.warehouse.dataset_table_name(saved.dataset, "1.0.0")
    clone_wh = s1.catalog.warehouse.clone()
    try:
        # Closing the original session/catalog must leave the direct clone usable.
        s1._close()
        s1.catalog.close()
        assert clone_wh.has_table(table_name)
        rows = list(
            clone_wh.db.execute_str(f'SELECT x FROM "{table_name}" ORDER BY x')  # noqa: S608
        )
        assert rows == [(1,), (2,), (3,)]
    finally:
        clone_wh.close()
