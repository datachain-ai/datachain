"""Tests for O(1) footer discovery and paginated manifest streaming."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import datachain as dc
from datachain.lib import arrow as dc_arrow
from datachain.query import parquet as dc_pq


@pytest.fixture(autouse=True)
def _require_native_parquet(test_session):
    if not test_session.catalog.warehouse.supports_native_parquet:
        pytest.skip("Warehouse does not support native Parquet ingestion")


def _write_many_parquets(root: Path, n: int) -> None:
    for i in range(n):
        part = "a" if i % 2 == 0 else "b"
        d = root / f"part={part}"
        d.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table(
                {
                    "id": pa.array([i, i + 1000], type=pa.int64()),
                    "v": [f"x{i}", f"y{i}"],
                }
            ),
            d / f"f_{i:04d}.parquet",
        )


def test_uniform_schema_o1_footer_discovery_and_paginated_streaming(
    test_session, tmp_path, monkeypatch
):
    _write_many_parquets(tmp_path, 12)

    footer_calls = 0
    orig_schemas = dc_arrow.schemas_from_files

    def spy_schemas(files, *args, **kwargs):
        nonlocal footer_calls
        footer_calls += len(files)
        return orig_schemas(files, *args, **kwargs)

    monkeypatch.setattr(dc_arrow, "schemas_from_files", spy_schemas)
    # Force small manifest page size (3) and batch size (4) to test cross-page streaming
    monkeypatch.setattr(dc_pq, "DEFAULT_MANIFEST_PAGE_SIZE", 3)
    monkeypatch.setattr(dc_pq, "DEFAULT_BATCH_MAX_FILES", 4)

    insert_batches: list[int] = []
    wh = test_session.catalog.warehouse
    orig_insert = wh.insert_parquet

    def spy_insert(table, plan, batch, *, first_id=1):
        insert_batches.append(len(batch.files))
        return orig_insert(table, plan, batch, first_id=first_id)

    monkeypatch.setattr(wh, "insert_parquet", spy_insert)

    rows = sorted(
        dc.read_parquet(
            tmp_path.as_uri(),
            source=False,
            uniform_schema=True,
            session=test_session,
            settings={"native_scan": "require"},
        )
        .filter(dc.C("part") == "a")
        .to_list("id", "part", "v")
    )
    # O(1) footer discovery: inspected ONLY 1 file out of 12!
    assert footer_calls == 1
    # 6 surviving files (part='a') across 4 manifest pages -> batches [4, 2]
    assert insert_batches == [4, 2]
    assert len(rows) == 12
    assert all(p == "a" for _, p, _ in rows)


def test_uniform_schema_explicit_output_enables_multi_file_native(
    test_session, tmp_path
):
    _write_many_parquets(tmp_path, 4)
    rows = sorted(
        dc.read_parquet(
            tmp_path.as_uri(),
            output={"id": int, "v": str, "part": str},
            source=False,
            uniform_schema=True,
            session=test_session,
            settings={"native_scan": "require"},
        ).to_list("id", "v", "part")
    )
    assert len(rows) == 8


def test_paginated_manifest_clean_fallback_on_late_decline(
    test_session, tmp_path, monkeypatch
):
    _write_many_parquets(tmp_path, 4)
    # Add a 5th file whose path has an invalid glob char in filename on page 3
    bad_dir = tmp_path / "part=z"
    bad_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"id": pa.array([99], type=pa.int64()), "v": ["bad"]}),
        bad_dir / "z_[1].parquet",
    )
    monkeypatch.setattr(dc_pq, "DEFAULT_MANIFEST_PAGE_SIZE", 2)
    monkeypatch.setattr(dc_pq, "DEFAULT_BATCH_MAX_FILES", 2)

    wh = test_session.catalog.warehouse
    inserted_tables: list[str] = []
    orig_insert = wh.insert_parquet

    def spy_insert(table, plan, batch, *, first_id=1):
        inserted_tables.append(table.name)
        return orig_insert(table, plan, batch, first_id=first_id)

    monkeypatch.setattr(wh, "insert_parquet", spy_insert)

    rows = (
        dc.read_storage(tmp_path.as_uri(), session=test_session)
        .order_by("file.path")
        .parse_tabular(format="parquet", source=False, uniform_schema=True)
        .to_list("id")
    )
    assert len(inserted_tables) >= 1
    # Partial native temp table was dropped on late decline
    assert inserted_tables[0] not in wh.list_tables()
    assert len(rows) == 9


def test_parse_hive_value_overflow_declines():
    from datachain.sql import types as dc_types

    ok, _ = dc_pq.parse_hive_value("9999999999999999999999999999", dc_types.Int64())
    assert ok is False
    ok32, _ = dc_pq.parse_hive_value("2147483648", dc_types.Int32())
    assert ok32 is False
    ok_good, val = dc_pq.parse_hive_value("42", dc_types.Int32())
    assert ok_good is True and val == 42


def test_order_by_descending_preserved_in_paginated_native(test_session, tmp_path):
    _write_many_parquets(tmp_path, 4)
    native = (
        dc.read_storage(
            tmp_path.as_uri(),
            session=test_session,
            settings={"native_scan": "require"},
        )
        .order_by("file.path", descending=True)
        .parse_tabular(format="parquet", source=False, uniform_schema=True)
        .to_list("id")
    )
    py = (
        dc.read_storage(
            tmp_path.as_uri(),
            session=test_session,
            settings={"native_scan": "off"},
        )
        .order_by("file.path", descending=True)
        .parse_tabular(format="parquet", source=False, uniform_schema=True)
        .to_list("id")
    )
    assert native == py
