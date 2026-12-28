import hashlib
import os
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

import datachain as dc
from datachain import json
from datachain.catalog import Catalog
from datachain.checkpoint import Checkpoint, CheckpointStatus
from datachain.data_storage.duckdb import DuckDBWarehouse
from datachain.data_storage.legacy_sqlite_migration import (
    migrate_legacy_sqlite_datasets,
)
from datachain.data_storage.sqlite import SQLiteMetastore
from datachain.dataset import DatasetStatus
from datachain.error import DataChainError
from datachain.lib.signal_schema import SignalSchema
from datachain.query.session import Session
from datachain.sql.types import (
    JSON,
    Array,
    Binary,
    Boolean,
    DateTime,
    Float64,
    Int64,
    SQLType,
    String,
)
from tests.utils import reset_session_job_state


def _create_legacy_dataset(
    metastore_db: Path,
    name: str,
    version: str,
    columns_ddl: str,
    rows: list[tuple],
    schema_types: dict[str, SQLType],
    feature_schema: dict,
    *,
    warehouse_db: Path | None = None,
    status: int = DatasetStatus.COMPLETE,
    version_uuid: str = "11111111-2222-3333-4444-555555555555",
) -> tuple[str, int]:
    serialized_schema = {k: v.to_dict() for k, v in schema_types.items()}
    with SQLiteMetastore(db_file=str(metastore_db)) as ms:
        project = ms.default_project
        ds = ms.create_dataset(
            name,
            project_id=project.id,
            status=status,
            feature_schema=feature_schema,
        )
        ds, _ = ms.create_dataset_version(
            ds,
            version,
            status=status,
            schema=serialized_schema,
            feature_schema=feature_schema,
            num_objects=len(rows),
            uuid=version_uuid,
        )
        version_id = ds.get_version(version).id
        prefix = "src_" if name.startswith("file://") else "ds_"
        table_name = (
            f"{prefix}{project.namespace.name}_{project.name}_{name}"
            f"_{version.replace('.', '_')}"
        )

    target_db = warehouse_db or metastore_db
    conn = sqlite3.connect(str(target_db))
    try:
        conn.execute(f'CREATE TABLE "{table_name}" ({columns_ddl})')
        if rows:
            placeholders = ", ".join("?" * len(rows[0]))
            conn.executemany(
                f'INSERT INTO "{table_name}" VALUES ({placeholders})',  # noqa: S608
                rows,
            )
        conn.commit()
    finally:
        conn.close()
    return table_name, version_id


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_one_time_migration_all_types_numeric_arrays_idempotent_and_move(tmp_path):
    dc_root = tmp_path / ".datachain"
    dc_root.mkdir()
    db_file = dc_root / "db"
    datasets_dir = dc_root / "datasets"
    checkpoints_dir = dc_root / "checkpoints"
    temp_dir = dc_root / "tmp"

    signal_schema = SignalSchema(
        {
            "id": int,
            "name": str | None,
            "score": float | None,
            "flag": bool | None,
            "created": datetime | None,
            "payload": bytes | None,
            "meta": dict | None,
            "nums": list[int] | None,
            "floats": list[float] | None,
            "nested": list[list[int]],
            "times": list[datetime],
            "objs": list[dict],
        }
    )
    schema_types: dict[str, SQLType] = {
        "sys__id": Int64(),
        "sys__rand": Int64(),
        "id": Int64(),
        "name": SQLType.as_nullable(String()),
        "score": SQLType.as_nullable(Float64()),
        "flag": SQLType.as_nullable(Boolean()),
        "created": SQLType.as_nullable(DateTime()),
        "payload": SQLType.as_nullable(Binary()),
        "meta": SQLType.as_nullable(JSON()),
        "nums": SQLType.as_nullable(Array(Int64())),
        "floats": SQLType.as_nullable(Array(Float64())),
        "nested": Array(Array(Int64())),
        "times": Array(DateTime()),
        "objs": Array(JSON()),
    }
    columns_ddl = (
        "sys__id INTEGER PRIMARY KEY, "
        "sys__rand BIGINT NOT NULL, "
        "id BIGINT NOT NULL, "
        "name VARCHAR, "
        "score FLOAT, "
        "flag BOOLEAN, "
        "created DATETIME, "
        "payload BLOB, "
        "meta JSON, "
        "nums ARRAY, "
        "floats ARRAY, "
        "nested ARRAY NOT NULL, "
        "times ARRAY NOT NULL, "
        "objs ARRAY NOT NULL"
    )
    rows = [
        (
            10,
            -987654321012345,
            1,
            "alpha",
            1.5,
            1,
            "2024-05-01 12:34:56.789012",
            b"\x00\x01\xffhello",
            json.dumps({"k": [1, 2], "ok": True}),
            json.dumps([1, 2, 3]),
            json.dumps([1.5, 2.25]),
            json.dumps([[1, 2], [], [3]]),
            json.dumps(["2024-01-01 00:00:00", "2024-06-15T10:30:00+02:00"]),
            json.dumps([{"a": 1}, {"b": "x"}]),
        ),
        (
            42,
            123456789012345,
            2,
            None,
            None,
            None,
            None,
            None,
            None,
            "null",
            "",
            json.dumps([]),
            json.dumps([]),
            json.dumps([]),
        ),
    ]
    _, version_id = _create_legacy_dataset(
        db_file,
        "legacy_all_types",
        "1.0.0",
        columns_ddl,
        rows,
        schema_types,
        signal_schema.serialize(),
    )

    # Catalog startup automatically runs one-time migration on legacy `.datachain/db`.
    with (
        SQLiteMetastore(db_file=str(db_file)) as ms,
        DuckDBWarehouse(
            datasets_dir=str(datasets_dir),
            checkpoints_dir=str(checkpoints_dir),
            temp_dir=str(temp_dir),
            legacy_sqlite_db=str(db_file),
        ) as wh,
        Catalog(ms, wh) as cat,
        Session("mig", catalog=cat) as session,
    ):
        ds_rec = ms.get_dataset("legacy_all_types", versions=None)
        pq_path = Path(
            wh.db.parquet_path_for_table(wh.dataset_table_name(ds_rec, "1.0.0"))
        )
        assert pq_path.is_file()
        assert (datasets_dir / ".legacy_sqlite_migrated").is_file()

        chain = dc.read_dataset("legacy_all_types", version="1.0.0", session=session)
        got = chain.order_by("id").to_list(
            "sys.id",
            "sys.rand",
            "id",
            "name",
            "score",
            "flag",
            "created",
            "payload",
            "meta",
            "nums",
            "floats",
            "nested",
            "times",
            "objs",
        )
        assert got == [
            (
                10,
                -987654321012345,
                1,
                "alpha",
                1.5,
                True,
                datetime(2024, 5, 1, 12, 34, 56, 789012, tzinfo=UTC),
                b"\x00\x01\xffhello",
                {"k": [1, 2], "ok": True},
                [1, 2, 3],
                [1.5, 2.25],
                [[1, 2], [], [3]],
                [
                    datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC),
                    datetime(2024, 6, 15, 8, 30, 0, tzinfo=UTC),
                ],
                [{"a": 1}, {"b": "x"}],
            ),
            (
                42,
                123456789012345,
                2,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                [],
                [],
                [],
            ),
        ]

        # Idempotent explicit re-run migrates 0 tables
        assert migrate_legacy_sqlite_datasets(ms, wh, str(db_file)) == 0

        # move_dataset works cleanly afterward (metadata-only, same v_<id>.parquet)
        dc.move_dataset("legacy_all_types", "moved_legacy", session=session)
        assert pq_path.is_file()
        assert dc.read_dataset("moved_legacy", session=session).order_by("id").to_list(
            "id", "floats"
        ) == [(1, [1.5, 2.25]), (2, None)]

    # Subsequent startup hits O(1) marker even if legacy_sqlite_db is absent
    with (
        SQLiteMetastore(db_file=str(db_file)) as ms2,
        DuckDBWarehouse(
            datasets_dir=str(datasets_dir),
            checkpoints_dir=str(checkpoints_dir),
            temp_dir=str(temp_dir),
            legacy_sqlite_db=str(tmp_path / "nonexistent.db"),
        ) as wh2,
        Catalog(ms2, wh2) as cat2,
        Session("mig2", catalog=cat2) as session2,
    ):
        assert dc.read_dataset("moved_legacy", session=session2).order_by(
            "id"
        ).to_values("floats") == [[1.5, 2.25], None]


def test_separate_metastore_preserves_array_float_and_readonly_legacy_db(tmp_path):
    """Even when legacy SQLite warehouse DB is separate from the metastore DB
    (and chmod read-only), authoritative metastore schema preserves Array(Float)."""
    ms_db = tmp_path / "metastore.db"
    wh_db = tmp_path / "legacy_wh.db"
    datasets_dir = tmp_path / "datasets"

    _, ver_id = _create_legacy_dataset(
        ms_db,
        "sep_floats",
        "1.0.0",
        "sys__id INTEGER PRIMARY KEY, sys__rand BIGINT NOT NULL, vec ARRAY",
        [(1, 11, json.dumps([1.5, 2.25])), (2, 22, json.dumps([-3.5]))],
        {
            "sys__id": Int64(),
            "sys__rand": Int64(),
            "vec": Array(Float64()),
        },
        SignalSchema({"vec": list[float]}).serialize(),
        warehouse_db=wh_db,
    )
    before_hash = _sha256(wh_db)
    if sys.platform != "win32":
        os.chmod(wh_db, 0o444)

    try:
        with (
            SQLiteMetastore(db_file=str(ms_db)) as ms,
            DuckDBWarehouse(
                datasets_dir=str(datasets_dir),
                checkpoints_dir=str(tmp_path / "cp"),
                temp_dir=str(tmp_path / "tmp"),
                legacy_sqlite_db=str(wh_db),
            ) as wh,
            Catalog(ms, wh) as cat,
            Session("sep", catalog=cat) as session,
        ):
            ds_rec = ms.get_dataset("sep_floats", versions=None)
            assert Path(
                wh.db.parquet_path_for_table(wh.dataset_table_name(ds_rec, "1.0.0"))
            ).is_file()
            got = (
                dc.read_dataset("sep_floats", session=session)
                .order_by("sys.id")
                .to_values("vec")
            )
            assert got == [[1.5, 2.25], [-3.5]]
            assert all(isinstance(v, float) for row in got for v in row)
    finally:
        if sys.platform != "win32":
            os.chmod(wh_db, 0o644)
    assert _sha256(wh_db) == before_hash


def test_one_time_migration_empty_source_skips_incomplete_external_orphans(tmp_path):
    db_file = tmp_path / "db"
    datasets_dir = tmp_path / "datasets"
    schema_types: dict[str, SQLType] = {
        "sys__id": Int64(),
        "sys__rand": Int64(),
        "x": Int64(),
    }
    _, empty_vid = _create_legacy_dataset(
        db_file,
        "empty_legacy",
        "1.0.0",
        "sys__id INTEGER PRIMARY KEY, sys__rand BIGINT NOT NULL, x BIGINT",
        [],
        schema_types,
        SignalSchema({"x": int}).serialize(),
    )
    _, src_vid = _create_legacy_dataset(
        db_file,
        "file:///legacy_src",
        "1.0.0",
        "sys__id INTEGER PRIMARY KEY, sys__rand BIGINT NOT NULL, x BIGINT",
        [(1, 10, 77)],
        schema_types,
        SignalSchema({"x": int}).serialize(),
    )
    _, inc_vid = _create_legacy_dataset(
        db_file,
        "incomplete_ds",
        "1.0.0",
        "sys__id INTEGER PRIMARY KEY, sys__rand BIGINT NOT NULL, x BIGINT",
        [(1, 10, 5)],
        schema_types,
        SignalSchema({"x": int}).serialize(),
        status=DatasetStatus.CREATED,
    )
    _, ext_vid = _create_legacy_dataset(
        db_file,
        "external_ds",
        "1.0.0",
        "sys__id INTEGER PRIMARY KEY, sys__rand BIGINT NOT NULL, x BIGINT",
        [(1, 10, 5)],
        schema_types,
        SignalSchema({"x": int}).serialize(),
    )
    conn = sqlite3.connect(str(db_file))
    try:
        conn.execute(
            "UPDATE datasets_versions SET storage = ? "
            "WHERE dataset_id = (SELECT id FROM datasets WHERE name = 'external_ds')",
            (json.dumps({"format": "parquet", "files": []}),),
        )
        conn.execute(
            'CREATE TABLE "ds_local_local_orphan_1_0_0" '
            "(sys__id INTEGER PRIMARY KEY, sys__rand BIGINT, x BIGINT)"
        )
        conn.commit()
    finally:
        conn.close()

    with (
        SQLiteMetastore(db_file=str(db_file)) as ms,
        DuckDBWarehouse(
            datasets_dir=str(datasets_dir),
            checkpoints_dir=str(tmp_path / "cp"),
            temp_dir=str(tmp_path / "tmp"),
            legacy_sqlite_db=str(db_file),
        ) as wh,
        Catalog(ms, wh) as cat,
        Session("skip", catalog=cat) as session,
    ):
        assert Path(
            wh.db.parquet_path_for_table(
                wh.dataset_table_name(
                    ms.get_dataset("empty_legacy", versions=None), "1.0.0"
                )
            )
        ).is_file()
        assert Path(
            wh.db.parquet_path_for_table(
                wh.dataset_table_name(
                    ms.get_dataset("file:///legacy_src", versions=None), "1.0.0"
                )
            )
        ).is_file()
        assert not any(fn.startswith(f"v_{inc_vid}") for fn in os.listdir(datasets_dir))
        assert not any(fn.startswith(f"v_{ext_vid}") for fn in os.listdir(datasets_dir))
        assert dc.read_dataset("empty_legacy", session=session).to_values("x") == []
        assert dc.read_dataset("file:///legacy_src", session=session).to_values(
            "x"
        ) == [77]


@pytest.mark.parametrize(
    "case,ddl,rows,schema,match",
    [
        (
            "corrupt_json",
            "sys__id INTEGER PRIMARY KEY, sys__rand BIGINT NOT NULL, nums ARRAY",
            [(1, 11, "{not-json")],
            {"sys__id": Int64(), "sys__rand": Int64(), "nums": Array(Int64())},
            "Corrupt legacy SQLite JSON array",
        ),
        (
            "bad_int",
            "sys__id INTEGER PRIMARY KEY, sys__rand BIGINT NOT NULL, bad_count TEXT",
            [(1, 11, "not-an-int")],
            {"sys__id": Int64(), "sys__rand": Int64(), "bad_count": Int64()},
            "bad_count",
        ),
        (
            "missing_sys_rand",
            "sys__id INTEGER PRIMARY KEY, x BIGINT",
            [(1, 5)],
            {"sys__id": Int64(), "sys__rand": Int64(), "x": Int64()},
            "sys__rand",
        ),
        (
            "dup_sys_id",
            "sys__id BIGINT, sys__rand BIGINT NOT NULL, x BIGINT",
            [(1, 10, 5), (1, 20, 6)],
            {"sys__id": Int64(), "sys__rand": Int64(), "x": Int64()},
            "sys__id",
        ),
        (
            "schemaless_array",
            "sys__id INTEGER PRIMARY KEY, sys__rand BIGINT NOT NULL, extra ARRAY",
            [(1, 10, "[1.5]")],
            {"sys__id": Int64(), "sys__rand": Int64()},
            "ARRAY column 'extra'",
        ),
    ],
)
def test_one_time_migration_corrupt_edges_leave_no_partial_parquet(
    tmp_path, case, ddl, rows, schema, match
):
    db_file = tmp_path / "db"
    datasets_dir = tmp_path / "datasets"
    _, vid = _create_legacy_dataset(
        db_file,
        f"bad_{case}",
        "1.0.0",
        ddl,
        rows,
        schema,
        SignalSchema({"x": int}).serialize(),
    )
    with (
        SQLiteMetastore(db_file=str(db_file)) as ms,
        DuckDBWarehouse(
            datasets_dir=str(datasets_dir),
            checkpoints_dir=str(tmp_path / "cp"),
            temp_dir=str(tmp_path / "tmp"),
            legacy_sqlite_db=str(db_file),
        ) as wh,
    ):
        with pytest.raises(DataChainError, match=match):
            migrate_legacy_sqlite_datasets(ms, wh, str(db_file))
        assert not (
            datasets_dir.is_dir()
            and any(fn.startswith(f"v_{vid}") for fn in os.listdir(datasets_dir))
        )
        assert not (datasets_dir / ".legacy_sqlite_migrated").exists()
        if datasets_dir.is_dir():
            assert not any(
                fn.endswith(".tmp.parquet") for fn in os.listdir(datasets_dir)
            )


@pytest.mark.parametrize("partial", [False, True])
def test_legacy_sqlite_udf_checkpoint_expired_on_one_time_migration(
    tmp_path, monkeypatch, partial
):
    dc_root = tmp_path / ".datachain"
    dc_root.mkdir()
    db_file = dc_root / "db"
    datasets_dir = dc_root / "datasets"
    checkpoints_dir = dc_root / "checkpoints"
    temp_dir = dc_root / "tmp"

    monkeypatch.setattr("datachain.query.session.is_script_run", lambda: True)

    calls: list[int] = []
    should_fail = [partial]

    def double_val(x: int) -> int:
        calls.append(x)
        if should_fail[0] and x == 3:
            raise RuntimeError("simulated mid-UDF failure")
        return x * 2

    with (
        SQLiteMetastore(db_file=str(db_file)) as ms,
        DuckDBWarehouse(
            datasets_dir=str(datasets_dir),
            checkpoints_dir=str(checkpoints_dir),
            temp_dir=str(temp_dir),
            legacy_sqlite_db=str(db_file),
        ) as wh,
        Catalog(ms, wh) as cat,
    ):
        with Session("setup", catalog=cat) as s0:
            dc.read_values(x=[1, 2, 3], session=s0).save("nums")
        reset_session_job_state()

        job1_id = ms.create_job("legacy-job", "")
        monkeypatch.setenv("DATACHAIN_JOB_ID", job1_id)
        with Session("s1", catalog=cat) as s1:
            chain = (
                dc.read_dataset("nums", session=s1)
                .map(y=double_val, output=int)
                .order_by("x")
            )
            if partial:
                with pytest.raises(RuntimeError, match="simulated mid-UDF failure"):
                    chain.to_values("y")
            else:
                assert chain.to_values("y") == [2, 4, 6]

        should_fail[0] = False
        udf_cp = next(
            cp
            for cp in ms.list_checkpoints(job_ids=[job1_id])
            if cp.partial == partial
            and cp.status == CheckpointStatus.ACTIVE
            and wh.has_table(cp.table_name)
        )
        target_hash = udf_cp.hash
        wh.drop_table(udf_cp.table_name, if_exists=True)
        wh.db._drop_empty_checkpoint_db(job1_id)
        ms.update_checkpoints([udf_cp.id], status=CheckpointStatus.DELETED)
        reset_session_job_state()

        legacy_job_id = ms.create_job("old-sqlite-job", "")
        legacy_cp = ms.get_or_create_checkpoint(
            legacy_job_id, target_hash, partial=partial
        )
        legacy_tbl_name = (
            Checkpoint.partial_output_table_name(legacy_job_id, target_hash)
            if partial
            else Checkpoint.output_table_name(legacy_job_id, target_hash)
        )
        conn = sqlite3.connect(str(db_file))
        try:
            conn.execute(
                f'CREATE TABLE "{legacy_tbl_name}" '
                "(sys__id INTEGER PRIMARY KEY, sys__rand BIGINT, y BIGINT)"
            )
            conn.execute(
                f'INSERT INTO "{legacy_tbl_name}" VALUES (1, 1, 999)'  # noqa: S608
            )
            conn.commit()
        finally:
            conn.close()

        # One-time migration expires the legacy SQLite checkpoint cleanly
        migrate_legacy_sqlite_datasets(ms, wh, str(db_file))
        assert ms.find_checkpoint(legacy_job_id, target_hash) is None
        assert ms.get_checkpoint_by_id(legacy_cp.id).status == CheckpointStatus.EXPIRED

        # Rerun from legacy_job_id recomputes cleanly on DuckDB
        calls.clear()
        job2_id = ms.create_job(
            "duckdb-rerun",
            "",
            rerun_from_job_id=legacy_job_id,
            run_group_id=legacy_job_id,
        )
        monkeypatch.setenv("DATACHAIN_JOB_ID", job2_id)
        with Session("s2", catalog=cat) as s2:
            assert dc.read_dataset("nums", session=s2).map(
                y=double_val, output=int
            ).order_by("x").to_values("y") == [2, 4, 6]
        assert sorted(calls) == [1, 2, 3]
