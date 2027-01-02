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
from datachain.data_storage.warehouse.legacy_sqlite_migration import (
    legacy_migration_marker_path,
)
from datachain.dataset import DatasetStatus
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

    # Catalog startup does NOT eagerly migrate; first read migrates on demand.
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
        assert not list(datasets_dir.glob(f"v_{version_id}*.parquet"))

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
        pq_matches = list(datasets_dir.glob(f"v_{version_id}*.parquet"))
        assert len(pq_matches) == 1
        pq_path = pq_matches[0]
        assert pq_path.is_file()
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

        # Idempotent explicit re-run migrates 0 tables and writes marker
        res = migrate_legacy_sqlite_datasets(ms, wh, str(db_file))
        assert res.migrated == 0
        assert res.failed == 0
        assert Path(
            legacy_migration_marker_path(str(datasets_dir), str(db_file), ms)
        ).is_file()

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
            assert not list(datasets_dir.glob(f"v_{ver_id}*.parquet"))
            got = (
                dc.read_dataset("sep_floats", session=session)
                .order_by("sys.id")
                .to_values("vec")
            )
            assert len(list(datasets_dir.glob(f"v_{ver_id}*.parquet"))) == 1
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
        res = migrate_legacy_sqlite_datasets(ms, wh, str(db_file))
        assert res.migrated == 2
        assert res.failed == 0
        assert len(list(datasets_dir.glob(f"v_{empty_vid}*.parquet"))) == 1
        assert len(list(datasets_dir.glob(f"v_{src_vid}*.parquet"))) == 1
        assert not list(datasets_dir.glob(f"v_{inc_vid}*.parquet"))
        assert not list(datasets_dir.glob(f"v_{ext_vid}*.parquet"))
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
    tmp_path, caplog, case, ddl, rows, schema, match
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
        with caplog.at_level("WARNING", logger="datachain"):
            res = migrate_legacy_sqlite_datasets(ms, wh, str(db_file))
            assert res.migrated == 0
            assert res.failed == 1
        assert match in caplog.text
        assert not list(datasets_dir.glob(f"v_{vid}*.parquet"))
        assert not Path(
            legacy_migration_marker_path(str(datasets_dir), str(db_file), ms)
        ).exists()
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


def test_on_demand_migration_warning_selective_rename_clone_and_auto_marker(
    tmp_path, caplog
):
    from datachain.data_storage.warehouse.legacy_sqlite_migration import (
        _WARNED_LEGACY_DBS,
    )

    db_file = tmp_path / "custom.db"
    datasets_dir = tmp_path / "datasets"
    schema_types: dict[str, SQLType] = {
        "sys__id": Int64(),
        "sys__rand": Int64(),
        "x": Int64(),
    }
    _, vid_a = _create_legacy_dataset(
        db_file,
        "ds_a",
        "1.0.0",
        "sys__id INTEGER PRIMARY KEY, sys__rand BIGINT NOT NULL, x BIGINT",
        [(1, 10, 100)],
        schema_types,
        SignalSchema({"x": int}).serialize(),
    )
    _, vid_b = _create_legacy_dataset(
        db_file,
        "ds_b",
        "1.0.0",
        "sys__id INTEGER PRIMARY KEY, sys__rand BIGINT NOT NULL, x BIGINT",
        [(1, 20, 200)],
        schema_types,
        SignalSchema({"x": int}).serialize(),
    )
    _WARNED_LEGACY_DBS.clear()

    # Custom metastore DB without explicit legacy_sqlite_db falls back to metastore db
    with (
        caplog.at_level("WARNING", logger="datachain"),
        SQLiteMetastore(db_file=str(db_file)) as ms,
        DuckDBWarehouse(
            datasets_dir=str(datasets_dir),
            checkpoints_dir=str(tmp_path / "cp"),
            temp_dir=str(tmp_path / "tmp"),
        ) as wh,
        Catalog(ms, wh) as cat,
        Session("od", catalog=cat) as session,
    ):
        assert "Found 2 unmigrated legacy SQLite dataset version(s)" in caplog.text
        assert "datachain migrate" in caplog.text
        assert not list(datasets_dir.glob("v_*.parquet"))

        # Reading ds_a via a cloned warehouse migrates ONLY ds_a, leaving ds_b untouched
        cloned_ms = ms.clone()
        cloned_wh = wh.clone()
        try:
            with (
                Catalog(cloned_ms, cloned_wh) as cloned_cat,
                Session("odclone", catalog=cloned_cat) as s_clone,
            ):
                assert dc.read_dataset("ds_a", session=s_clone).to_values("x") == [100]
        finally:
            cloned_wh.close()
            cloned_ms.close()
        assert len(list(datasets_dir.glob(f"v_{vid_a}*.parquet"))) == 1
        assert not list(datasets_dir.glob(f"v_{vid_b}*.parquet"))

        # Moving unmigrated ds_b pre-migrates under the old name before metastore rename
        dc.move_dataset("ds_b", "ds_b_moved", session=session)
        assert len(list(datasets_dir.glob(f"v_{vid_b}*.parquet"))) == 1
        assert dc.read_dataset("ds_b_moved", session=session).to_values("x") == [200]

    # Next startup sees 0 pending -> writes marker automatically, emits no warning
    caplog.clear()
    _WARNED_LEGACY_DBS.clear()
    with (
        caplog.at_level("WARNING", logger="datachain"),
        SQLiteMetastore(db_file=str(db_file)) as ms2,
        DuckDBWarehouse(
            datasets_dir=str(datasets_dir),
            checkpoints_dir=str(tmp_path / "cp"),
            temp_dir=str(tmp_path / "tmp"),
            legacy_sqlite_db=str(db_file),
        ) as wh2,
        Catalog(ms2, wh2),
    ):
        assert "unmigrated legacy SQLite" not in caplog.text
        assert Path(
            legacy_migration_marker_path(str(datasets_dir), str(db_file), ms2)
        ).is_file()


def test_rename_failure_during_pre_migration_keeps_old_name(tmp_path):
    from datachain.error import DataChainError

    db_file = tmp_path / "db"
    datasets_dir = tmp_path / "datasets"
    _create_legacy_dataset(
        db_file,
        "corrupt_rename",
        "1.0.0",
        "sys__id INTEGER PRIMARY KEY, sys__rand BIGINT NOT NULL, bad_int TEXT",
        [(1, 10, "not-an-int")],
        {"sys__id": Int64(), "sys__rand": Int64(), "bad_int": Int64()},
        SignalSchema({"bad_int": int}).serialize(),
    )
    with (
        SQLiteMetastore(db_file=str(db_file)) as ms,
        DuckDBWarehouse(
            datasets_dir=str(datasets_dir),
            checkpoints_dir=str(tmp_path / "cp"),
            temp_dir=str(tmp_path / "tmp"),
            legacy_sqlite_db=str(db_file),
        ) as wh,
        Catalog(ms, wh) as cat,
        Session("ren", catalog=cat) as session,
    ):
        with pytest.raises(DataChainError):
            dc.move_dataset("corrupt_rename", "renamed_target", session=session)
        # Metastore must still hold the original name, not renamed_target
        assert ms.get_dataset("corrupt_rename").name == "corrupt_rename"


def test_cli_migrate_and_prune_reclaims_wal_space_and_protects_incomplete(
    tmp_path, capsys, caplog
):
    from datachain.cli.commands.migrate import migrate as cli_migrate
    from datachain.data_storage.warehouse.legacy_sqlite_migration import (
        prune_legacy_sqlite_tables,
    )
    from datachain.error import DataChainError

    db_file = tmp_path / "db"
    datasets_dir = tmp_path / "datasets"
    schema_types: dict[str, SQLType] = {
        "sys__id": Int64(),
        "sys__rand": Int64(),
        "payload": String(),
    }
    big_rows = [(i, i * 17, "x" * 2048) for i in range(1, 401)]
    _create_legacy_dataset(
        db_file,
        "big_legacy",
        "1.0.0",
        "sys__id INTEGER PRIMARY KEY, sys__rand BIGINT NOT NULL, payload TEXT",
        big_rows,
        schema_types,
        SignalSchema({"payload": str}).serialize(),
    )
    _create_legacy_dataset(
        db_file,
        "in_progress_ds",
        "1.0.0",
        "sys__id INTEGER PRIMARY KEY, sys__rand BIGINT NOT NULL, payload TEXT",
        [(1, 1, "keep-me")],
        schema_types,
        SignalSchema({"payload": str}).serialize(),
        status=DatasetStatus.CREATED,
    )
    size_before = os.path.getsize(db_file)

    with (
        caplog.at_level("WARNING", logger="datachain"),
        SQLiteMetastore(db_file=str(db_file)) as ms,
        DuckDBWarehouse(
            datasets_dir=str(datasets_dir),
            checkpoints_dir=str(tmp_path / "cp"),
            temp_dir=str(tmp_path / "tmp"),
            legacy_sqlite_db=str(db_file),
        ) as wh,
    ):
        # 1. Refuses to prune before migration
        with pytest.raises(DataChainError, match="have not been migrated"):
            prune_legacy_sqlite_tables(ms, wh, str(db_file))

        # 2. Refuses to prune mismatched metastore DB
        other_ms = SQLiteMetastore(db_file=str(tmp_path / "other.db"))
        try:
            with pytest.raises(DataChainError, match="does not match"):
                prune_legacy_sqlite_tables(other_ms, wh, str(db_file))
        finally:
            other_ms.close()

        # 3. `datachain migrate --prune` migrates big_legacy, prunes it, VACUUMs WAL,
        #    and protects CREATED in_progress_ds + all metastore tables
        class _MiniCatalog:
            def __init__(self, m, w):
                self.metastore = m
                self.warehouse = w

        cli_migrate(_MiniCatalog(ms, wh), prune=True)  # type: ignore[arg-type]
        out = capsys.readouterr().out
        assert "Migrated big_legacy@1.0.0" in out
        assert "Pruned 1 legacy SQLite table(s)" in out
        assert "reclaimed" in out
        assert "unmigrated legacy SQLite" not in caplog.text

        # Verify SQLite DB actually shrank (WAL checkpointed + vacuumed)
        size_after = os.path.getsize(db_file)
        assert size_after < size_before * 0.5

        # Verify in_progress_ds table and metastore tables are still intact
        from contextlib import closing

        with closing(sqlite3.connect(str(db_file))) as conn:
            tbls = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
        assert "ds_local_local_big_legacy_1_0_0" not in tbls
        assert "ds_local_local_in_progress_ds_1_0_0" in tbls
        assert {"datasets", "datasets_versions", "projects", "namespaces"} <= tbls

        # Migrated dataset reads cleanly from Parquet
        with Catalog(ms, wh) as cat, Session("afterprune", catalog=cat) as s:
            assert dc.read_dataset("big_legacy", session=s).count() == 400


def test_strict_boolean_and_bytes_string_decoders(tmp_path):
    from datachain.data_storage.warehouse.legacy_sqlite_migration import (
        _decode_bool_strict,
        _decode_str,
    )
    from datachain.error import DataChainError

    assert _decode_bool_strict(1) is True
    assert _decode_bool_strict(0) is False
    assert _decode_bool_strict("true") is True
    with pytest.raises(DataChainError, match="Invalid boolean"):
        _decode_bool_strict("not-a-bool")
    assert _decode_str(b"hello") == "hello"
    assert _decode_str(42) == "42"


def test_startup_nonblocking_under_lock_and_prune_renamed_and_tmp(tmp_path, capsys):
    from contextlib import closing

    from datachain.cli.commands.migrate import migrate as cli_migrate
    from datachain.data_storage.warehouse.legacy_sqlite_migration import (
        _migration_lock,
    )

    db_file = tmp_path / "db"
    datasets_dir = tmp_path / "datasets"
    schema_types: dict[str, SQLType] = {
        "sys__id": Int64(),
        "sys__rand": Int64(),
        "x": Int64(),
    }
    _create_legacy_dataset(
        db_file,
        "orig_name",
        "1.0.0",
        "sys__id INTEGER PRIMARY KEY, sys__rand BIGINT NOT NULL, x BIGINT",
        [(1, 10, 42)],
        schema_types,
        SignalSchema({"x": int}).serialize(),
    )
    # Add a stale legacy tmp_* table and a legacy udf_* table
    with closing(sqlite3.connect(str(db_file))) as conn:
        conn.execute("CREATE TABLE tmp_stale_legacy (sys__id INTEGER, v TEXT)")
        conn.execute("CREATE TABLE udf_legacy_block (sys__id INTEGER)")
        conn.commit()

    # 1. While another process holds _migration_lock, Catalog startup must NOT block!
    with (
        _migration_lock(str(datasets_dir)),
        SQLiteMetastore(db_file=str(db_file)) as ms,
        DuckDBWarehouse(
            datasets_dir=str(datasets_dir),
            checkpoints_dir=str(tmp_path / "cp"),
            temp_dir=str(tmp_path / "tmp"),
            legacy_sqlite_db=str(db_file),
        ) as wh,
        Catalog(ms, wh) as cat,
    ):
        assert cat.get_dataset("orig_name", versions=["1.0.0"]) is not None

    # 2. Rename dataset (migrates on-demand), then migrate --prune drops renamed + tmp_*
    with (
        SQLiteMetastore(db_file=str(db_file)) as ms,
        DuckDBWarehouse(
            datasets_dir=str(datasets_dir),
            checkpoints_dir=str(tmp_path / "cp"),
            temp_dir=str(tmp_path / "tmp"),
            legacy_sqlite_db=str(db_file),
        ) as wh,
        Catalog(ms, wh) as cat,
        Session("prunerenamed", catalog=cat) as s,
    ):
        dc.move_dataset("orig_name", "renamed_ds", session=s)
        cli_migrate(catalog=cat, prune=True)
        out = capsys.readouterr().out
        assert "Pruned" in out

        # Second --prune must NOT tell user to run 'datachain migrate --prune'
        cli_migrate(catalog=cat, prune=True)
        out2 = capsys.readouterr().out
        assert "Run 'datachain migrate --prune'" not in out2

    with closing(sqlite3.connect(str(db_file))) as conn:
        tbls = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    assert "ds_local_local_orig_name_1_0_0" not in tbls
    assert "tmp_stale_legacy" not in tbls
    assert "udf_legacy_block" not in tbls


def test_legacy_migration_prune_safety_and_partial_rename(
    tmp_path,
):
    from contextlib import closing

    from datachain.data_storage.warehouse.legacy_sqlite_migration import (
        migrate_legacy_sqlite_dataset_version,
        prune_legacy_sqlite_tables,
    )
    from datachain.error import DataChainError

    db_file = tmp_path / "db"
    datasets_dir = tmp_path / "datasets"
    schema_types: dict[str, SQLType] = {
        "sys__id": Int64(),
        "sys__rand": Int64(),
        "x": Int64(),
    }
    _, vid_ok = _create_legacy_dataset(
        db_file,
        "keep_ok",
        "1.0.0",
        "sys__id INTEGER PRIMARY KEY, sys__rand BIGINT NOT NULL, x BIGINT",
        [(1, 10, 1)],
        schema_types,
        SignalSchema({"x": int}).serialize(),
    )
    _create_legacy_dataset(
        db_file,
        "removing_ds",
        "1.0.0",
        "sys__id INTEGER PRIMARY KEY, sys__rand BIGINT NOT NULL, x BIGINT",
        [(1, 10, 2)],
        schema_types,
        SignalSchema({"x": int}).serialize(),
        status=DatasetStatus.REMOVING,
    )
    _, vid_del = _create_legacy_dataset(
        db_file,
        "deleted_ds",
        "1.0.0",
        "sys__id INTEGER PRIMARY KEY, sys__rand BIGINT NOT NULL, x BIGINT",
        [(1, 10, 3)],
        schema_types,
        SignalSchema({"x": int}).serialize(),
    )
    # Multi-version legacy dataset for partial-DatasetRecord rename test
    _, vid_mv1 = _create_legacy_dataset(
        db_file,
        "multi_ver",
        "1.0.0",
        "sys__id INTEGER PRIMARY KEY, sys__rand BIGINT NOT NULL, x BIGINT",
        [(1, 10, 10)],
        schema_types,
        SignalSchema({"x": int}).serialize(),
        version_uuid="11111111-1111-1111-1111-111111111111",
    )
    with SQLiteMetastore(db_file=str(db_file)) as ms_setup:
        mv_ds = ms_setup.get_dataset("multi_ver")
        mv_ds, _ = ms_setup.create_dataset_version(
            mv_ds,
            "2.0.0",
            status=DatasetStatus.COMPLETE,
            schema={k: v.to_dict() for k, v in schema_types.items()},
            feature_schema=SignalSchema({"x": int}).serialize(),
            num_objects=1,
            uuid="22222222-2222-2222-2222-222222222222",
        )
        vid_mv2 = mv_ds.get_version("2.0.0").id
    with closing(sqlite3.connect(str(db_file))) as conn:
        conn.execute(
            'CREATE TABLE "ds_local_local_multi_ver_2_0_0" '
            "(sys__id INTEGER PRIMARY KEY, sys__rand BIGINT NOT NULL, x BIGINT)"
        )
        conn.execute('INSERT INTO "ds_local_local_multi_ver_2_0_0" VALUES (1, 20, 20)')
        # Non-lowercase user tables AND lowercase user tables lacking system columns
        for tbl in (
            "DS_Backup",
            "SRC_Archive",
            "UDF_Custom",
            "TMP_Notes",
            "ds_user_backup",
            "src_user_archive",
            "udf_user_custom",
            "tmp_user_notes",
        ):
            conn.execute(f'CREATE TABLE "{tbl}" (id INTEGER)')
        conn.execute('CREATE TABLE "ds_only_sys_id" (sys__id INTEGER)')
        conn.commit()

    with (
        SQLiteMetastore(db_file=str(db_file)) as ms,
        DuckDBWarehouse(
            datasets_dir=str(datasets_dir),
            checkpoints_dir=str(tmp_path / "cp"),
            temp_dir=str(tmp_path / "tmp"),
            legacy_sqlite_db=str(db_file),
        ) as wh,
        Catalog(ms, wh) as cat,
        Session("qamig", catalog=cat) as session,
    ):
        # 1. Stale DatasetRecord cannot resurrect a deleted legacy dataset
        stale_del = ms.get_dataset("deleted_ds", versions=["1.0.0"])
        ms.remove_dataset(stale_del)
        assert (
            migrate_legacy_sqlite_dataset_version(
                wh, str(db_file), stale_del, "1.0.0", metastore=ms
            )
            is False
        )
        assert not list(datasets_dir.glob(f"v_{vid_del}*.parquet"))

        # 2. Partial DatasetRecord (only v1 loaded) passed to
        #    prepare_rename_dataset_tables must still migrate BOTH v1 and v2.
        partial_mv = ms.get_dataset("multi_ver", versions=["1.0.0"])
        wh.prepare_rename_dataset_tables(partial_mv)
        assert len(list(datasets_dir.glob(f"v_{vid_mv1}*.parquet"))) == 1
        assert len(list(datasets_dir.glob(f"v_{vid_mv2}*.parquet"))) == 1

        # 3. Migrate remaining keep_ok, then corrupt its Parquet footer -> prune refuses
        res = migrate_legacy_sqlite_datasets(ms, wh, str(db_file))
        assert res.failed == 0
        ok_pq = next(datasets_dir.glob(f"v_{vid_ok}*.parquet"))
        good_bytes = ok_pq.read_bytes()
        ok_pq.write_bytes(b"not-a-valid-parquet-file")
        with pytest.raises(DataChainError, match="failed footer verification"):
            prune_legacy_sqlite_tables(ms, wh, str(db_file))
        # Restore valid Parquet bytes
        ok_pq.write_bytes(good_bytes)

        # 4. Prune succeeds, protects REMOVING table AND all unrelated user tables
        dropped, _ = prune_legacy_sqlite_tables(ms, wh, str(db_file))
        assert dropped >= 1
        with closing(sqlite3.connect(str(db_file))) as conn:
            tbls = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
        assert "ds_local_local_keep_ok_1_0_0" not in tbls
        assert "ds_local_local_removing_ds_1_0_0" in tbls
        for user_tbl in (
            "DS_Backup",
            "SRC_Archive",
            "UDF_Custom",
            "TMP_Notes",
            "ds_user_backup",
            "src_user_archive",
            "udf_user_custom",
            "tmp_user_notes",
            "ds_only_sys_id",
        ):
            assert user_tbl in tbls
        assert dc.read_dataset("keep_ok", session=session).to_values("x") == [1]


def test_version_uuid_mismatch_blocks_stale_migration_on_reused_version_id(tmp_path):
    """If a dataset is wiped and recreated reusing SQLite version ID 1 with a
    new UUID, a stale DatasetRecord must NOT be treated as the old version
    (both via live metastore and via direct SQLite fallback)."""
    from contextlib import closing

    from datachain.data_storage.warehouse.legacy_sqlite_migration import (
        migrate_legacy_sqlite_dataset_version,
    )

    db_file = tmp_path / "db"
    datasets_dir = tmp_path / "datasets"
    schema_types: dict[str, SQLType] = {
        "sys__id": Int64(),
        "sys__rand": Int64(),
        "x": Int64(),
    }
    _, vid = _create_legacy_dataset(
        db_file,
        "reused_ds",
        "1.0.0",
        "sys__id INTEGER PRIMARY KEY, sys__rand BIGINT NOT NULL, x BIGINT",
        [(1, 10, 99)],
        schema_types,
        SignalSchema({"x": int}).serialize(),
        version_uuid="aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
    )
    with SQLiteMetastore(db_file=str(db_file)) as ms:
        stale_ds = ms.get_dataset("reused_ds", versions=["1.0.0"])

    # Simulate wipe + recreate reusing the exact same version ID with a new UUID
    with closing(sqlite3.connect(str(db_file))) as conn:
        conn.execute(
            "UPDATE datasets_versions SET uuid = ? WHERE id = ?",
            ("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb", vid),
        )
        conn.commit()

    with (
        SQLiteMetastore(db_file=str(db_file)) as ms,
        DuckDBWarehouse(
            datasets_dir=str(datasets_dir),
            checkpoints_dir=str(tmp_path / "cp"),
            temp_dir=str(tmp_path / "tmp"),
            legacy_sqlite_db=str(db_file),
        ) as wh,
    ):
        assert (
            migrate_legacy_sqlite_dataset_version(
                wh, str(db_file), stale_ds, "1.0.0", metastore=ms
            )
            is False
        )
        assert (
            migrate_legacy_sqlite_dataset_version(
                wh, str(db_file), stale_ds, "1.0.0", metastore=None
            )
            is False
        )
        assert not list(datasets_dir.glob(f"v_{vid}*.parquet"))


def test_parallel_udf_reads_unmigrated_legacy_sqlite_dataset(tmp_path):
    """A parallel=2 UDF reading an unmigrated legacy SQLite dataset triggers
    on-demand migration via the coordinator and succeeds on first read."""
    db_file = tmp_path / "db"
    datasets_dir = tmp_path / "datasets"
    schema_types: dict[str, SQLType] = {
        "sys__id": Int64(),
        "sys__rand": Int64(),
        "val": Int64(),
    }
    _, vid = _create_legacy_dataset(
        db_file,
        "legacy_lookup",
        "1.0.0",
        "sys__id INTEGER PRIMARY KEY, sys__rand BIGINT NOT NULL, val BIGINT",
        [(1, 10, 100), (2, 20, 200), (3, 30, 300)],
        schema_types,
        SignalSchema({"val": int}).serialize(),
    )

    def sum_lookup(x: int) -> int:
        total = x
        for v in dc.read_dataset("legacy_lookup").to_values("val"):
            assert isinstance(v, int)
            total += v
        return total

    with (
        SQLiteMetastore(db_file=str(db_file)) as ms,
        DuckDBWarehouse(
            datasets_dir=str(datasets_dir),
            checkpoints_dir=str(tmp_path / "cp"),
            temp_dir=str(tmp_path / "tmp"),
            legacy_sqlite_db=str(db_file),
        ) as wh,
        Catalog(ms, wh) as cat,
        Session("parallellegacy", catalog=cat) as session,
    ):
        # Dataset must still be unmigrated before the parallel UDF runs.
        assert not list(datasets_dir.glob(f"v_{vid}*.parquet"))

        res = (
            dc.read_values(x=[1, 2, 3, 4], session=session)
            .settings(parallel=2)
            .map(total=sum_lookup, output=int)
            .order_by("x")
            .to_values("total")
        )
        assert res == [601, 602, 603, 604]
        assert list(datasets_dir.glob(f"v_{vid}*.parquet"))

        # Subsequent parallel run reads the migrated Parquet directly.
        res2 = (
            dc.read_values(x=[5, 6], session=session)
            .settings(parallel=2)
            .map(total=sum_lookup, output=int)
            .order_by("x")
            .to_values("total")
        )
        assert res2 == [605, 606]
