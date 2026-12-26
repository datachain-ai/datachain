"""Tests for native incremental Parquet ingestion with delta=True."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import datachain as dc


@pytest.fixture(autouse=True)
def _require_native_parquet(test_session):
    if not test_session.catalog.warehouse.supports_native_parquet:
        pytest.skip("Warehouse does not support native Parquet ingestion")


def _write_pq(path: Path, rows: list[tuple[int, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "id": pa.array([r[0] for r in rows], type=pa.int64()),
                "v": [r[1] for r in rows],
            }
        ),
        path,
    )


def test_native_parquet_delta_incremental_add_modify_delete(
    test_session, tmp_path, monkeypatch
):
    if not test_session.catalog.warehouse.supports_native_parquet:
        pytest.skip("warehouse does not support native Parquet")
    _write_pq(tmp_path / "f1.parquet", [(1, "a"), (2, "b")])
    _write_pq(tmp_path / "f2.parquet", [(3, "c")])

    wh = test_session.catalog.warehouse
    inserted_batches: list[list[str]] = []
    orig_insert = wh.insert_parquet

    def spy_insert(table, plan, batch, *, first_id=1):
        inserted_batches.append([f.uri for f in batch.files])
        return orig_insert(table, plan, batch, first_id=first_id)

    monkeypatch.setattr(wh, "insert_parquet", spy_insert)

    def _run():
        return (
            dc.read_parquet(
                tmp_path.as_uri(),
                delta=True,
                delta_on="file.path",
                delta_result_on="source.file.path",
                uniform_schema=True,
                update=True,
                session=test_session,
                settings={"native_scan": "require"},
            )
            .select("id", "v", "source.file.path")
            .save("delta_pq_ds")
        )

    # 1. Initial save: ingests both f1 and f2 natively
    ds1 = _run()
    assert sum(len(b) for b in inserted_batches) == 2
    assert sorted(ds1.to_list("id", "v")) == [(1, "a"), (2, "b"), (3, "c")]

    # 2. Repeat with no changes: 0 native reads!
    inserted_batches.clear()
    ds2 = _run()
    assert inserted_batches == []
    assert sorted(ds2.to_list("id", "v")) == [(1, "a"), (2, "b"), (3, "c")]

    # 3. Add 2 new files: ingests ONLY the 2 new files natively!
    _write_pq(tmp_path / "f3.parquet", [(4, "d")])
    _write_pq(tmp_path / "f4.parquet", [(5, "e")])
    inserted_batches.clear()
    ds3 = _run()
    assert sum(len(b) for b in inserted_batches) == 2
    assert sorted(ds3.to_list("id", "v")) == [
        (1, "a"),
        (2, "b"),
        (3, "c"),
        (4, "d"),
        (5, "e"),
    ]

    # 4. Modify f2 and delete f1: ingests ONLY modified f2, removes f1!
    _write_pq(tmp_path / "f2.parquet", [(3, "c_mod"), (30, "c_new")])
    (tmp_path / "f1.parquet").unlink()
    inserted_batches.clear()
    ds4 = _run()
    assert sum(len(b) for b in inserted_batches) == 1
    assert sorted(ds4.to_list("id", "v")) == [
        (3, "c_mod"),
        (4, "d"),
        (5, "e"),
        (30, "c_new"),
    ]


def test_native_parquet_source_file_meta_without_index(test_session, tmp_path):
    if not test_session.catalog.warehouse.supports_native_parquet:
        pytest.skip("warehouse does not support native Parquet")
    _write_pq(tmp_path / "a.parquet", [(1, "x")])
    _write_pq(tmp_path / "b.parquet", [(2, "y")])

    native = sorted(
        dc.read_parquet(
            tmp_path.as_uri(),
            uniform_schema=True,
            session=test_session,
            settings={"native_scan": "require"},
        )
        .select("id", "source.file.path", "source.file.size")
        .to_list("id", "source.file.path", "source.file.size")
    )
    py = sorted(
        dc.read_parquet(
            tmp_path.as_uri(),
            uniform_schema=True,
            session=test_session,
            settings={"native_scan": "off"},
        )
        .select("id", "source.file.path", "source.file.size")
        .to_list("id", "source.file.path", "source.file.size")
    )
    assert native == py


def test_native_parquet_delta_delete_only_and_hive_with_source_meta(
    test_session, tmp_path
):
    if not test_session.catalog.warehouse.supports_native_parquet:
        pytest.skip("warehouse does not support native Parquet")
    _write_pq(tmp_path / "p=1" / "a.parquet", [(1, "x")])
    _write_pq(tmp_path / "p=2" / "b.parquet", [(2, "y")])

    def _run():
        return (
            dc.read_parquet(
                tmp_path.as_uri(),
                delta=True,
                delta_on="file.path",
                delta_result_on="source.file.path",
                uniform_schema=True,
                update=True,
                session=test_session,
                settings={"native_scan": "require"},
            )
            .select("id", "p", "source.file.path")
            .save("delta_hive_meta_ds")
        )

    ds1 = _run()
    assert sorted(ds1.to_list("id", "p")) == [(1, 1), (2, 2)]

    # Delete-only replay: 0 new files, removes p=2 rows cleanly
    (tmp_path / "p=2" / "b.parquet").unlink()
    ds2 = _run()
    assert sorted(ds2.to_list("id", "p")) == [(1, 1)]


def test_physical_dc_fn_column_with_source_meta(test_session, tmp_path):
    if not test_session.catalog.warehouse.supports_native_parquet:
        pytest.skip("warehouse does not support native Parquet")
    for name, val in (("a.parquet", 1), ("b.parquet", 2)):
        pq.write_table(
            pa.table({"id": pa.array([val], type=pa.int64()), "__dc_fn": ["x"]}),
            tmp_path / name,
        )
    rows = sorted(
        dc.read_parquet(
            tmp_path.as_uri(),
            uniform_schema=True,
            session=test_session,
            settings={"native_scan": "require"},
        )
        .select("id", "source.file.path")
        .to_list("id", "source.file.path")
    )
    assert [(r[0], Path(r[1]).name) for r in rows] == [
        (1, "a.parquet"),
        (2, "b.parquet"),
    ]
