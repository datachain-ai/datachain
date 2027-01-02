import os

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import datachain as dc
from datachain import C, func
from datachain.data_storage.warehouse import duckdb_parquet
from datachain.error import NativeScanDeclined
from datachain.lib import listing as listing_lib
from datachain.lib.arrow_native import FileScanColumn, FileScanPlan
from datachain.lib.file import File
from datachain.query import parquet as parquet_mod
from datachain.query.parquet import FileScanBatch, FileScanFile
from datachain.sql import types as dc_types


def _write_shards(tmp_path, *, num_shards: int = 20, rows_per_shard: int = 25):
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    for i in range(num_shards):
        start = i * rows_per_shard
        ids = list(range(start, start + rows_per_shard))
        tbl = pa.table(
            {
                "id": pa.array(ids, type=pa.int64()),
                "grp": pa.array([x % 4 for x in ids], type=pa.int64()),
                "val": pa.array([f"v{x}" for x in ids], type=pa.string()),
            }
        )
        pq.write_table(tbl, shard_dir / f"part_{i:04d}.parquet")
    return shard_dir


def test_batched_limit_short_circuits_and_matches_full_scan(
    tmp_path, test_session, monkeypatch, mocker
):
    """Batched native scan stops early for leading LIMIT/OFFSET chains and
    produces the exact same rows as a full scan, while never short-circuiting
    when ORDER BY / FILTER / GROUP BY precede LIMIT."""
    if not test_session.catalog.warehouse.supports_local_native_scan:
        pytest.skip("local native Parquet scan required")
    shard_dir = _write_shards(tmp_path, num_shards=20, rows_per_shard=25)
    uri = shard_dir.as_uri()
    monkeypatch.setattr(parquet_mod, "DEFAULT_BATCH_MAX_FILES", 5)

    full = (
        dc.read_parquet(uri, session=test_session)
        .select("id", "val")
        .to_list("id", "val")
    )
    assert len(full) == 500

    wh = test_session.catalog.warehouse
    spy = mocker.spy(wh, "insert_native_files")

    # 1. .select().limit(20): batch 1 has 1 file (25 rows >= 20) -> 1 call.
    got_limit = (
        dc.read_parquet(uri, session=test_session)
        .select("id", "val")
        .limit(20)
        .to_list("id", "val")
    )
    assert got_limit == full[:20]
    assert spy.call_count == 1
    spy.reset_mock()

    # 2. .offset(30).limit(15): needs 45 rows -> batch 1 (1=25) + batch 2 (4=100).
    got_offset_limit = (
        dc.read_parquet(uri, session=test_session)
        .select("id", "val")
        .offset(30)
        .limit(15)
        .to_list("id", "val")
    )
    assert got_offset_limit == full[30:45]
    assert spy.call_count == 2
    spy.reset_mock()

    # 3. .limit(15).offset(30): offset after limit falls back to full scan (4 batches).
    got_limit_offset = (
        dc.read_parquet(uri, session=test_session)
        .select("id", "val")
        .limit(15)
        .offset(30)
        .to_list("id", "val")
    )
    assert got_limit_offset == full[30:45]
    assert spy.call_count == 4
    spy.reset_mock()

    # 4. .limit(0): 0 batches materialized.
    got_zero = (
        dc.read_parquet(uri, session=test_session)
        .select("id", "val")
        .limit(0)
        .to_list("id", "val")
    )
    assert got_zero == []
    assert spy.call_count == 0
    spy.reset_mock()

    # 5. .order_by() before .limit(): must NOT short-circuit (20 files / 5 = 4 batches).
    got_ordered = (
        dc.read_parquet(uri, session=test_session)
        .order_by("id", descending=True)
        .limit(10)
        .to_list("id")
    )
    assert got_ordered == [(x,) for x in range(499, 489, -1)]
    assert spy.call_count == 4
    spy.reset_mock()

    # 6. .filter() before .limit(): must NOT short-circuit.
    got_filtered = (
        dc.read_parquet(uri, session=test_session)
        .filter(C("id") >= 490)
        .limit(10)
        .to_list("id")
    )
    assert sorted(got_filtered) == [(x,) for x in range(490, 500)]
    assert spy.call_count == 4
    spy.reset_mock()

    # 7. .group_by() before .limit(): must NOT short-circuit.
    got_grouped = (
        dc.read_parquet(uri, session=test_session)
        .group_by(cnt=func.count(), partition_by="grp")
        .limit(2)
        .to_list("grp", "cnt")
    )
    assert len(got_grouped) == 2
    assert all(cnt == 125 for _, cnt in got_grouped)
    assert spy.call_count == 4


def test_multi_file_limit_short_circuits_without_lowering_batch_cap(
    tmp_path, test_session, mocker
):
    """Multi-file leading LIMIT queries within DEFAULT_BATCH_MAX_FILES (20 <= 1000)
    must bypass single-pass fusion and short-circuit after file 1 instead of
    scanning/verifying all 20 files."""
    if not test_session.catalog.warehouse.supports_local_native_scan:
        pytest.skip("local native Parquet scan required")
    shard_dir = _write_shards(tmp_path, num_shards=20, rows_per_shard=25)
    uri = shard_dir.as_uri()
    assert parquet_mod.DEFAULT_BATCH_MAX_FILES >= 20

    full = (
        dc.read_parquet(uri, session=test_session)
        .select("id", "val")
        .to_list("id", "val")
    )
    assert len(full) == 500

    wh = test_session.catalog.warehouse
    spy = mocker.spy(wh, "insert_native_files")

    got = (
        dc.read_parquet(uri, session=test_session)
        .select("id", "val")
        .limit(20)
        .to_list("id", "val")
    )
    assert got == full[:20]
    assert spy.call_count == 1
    batch = spy.call_args.args[2]
    assert len(batch.files) == 1


def test_offset_after_limit_matches_python_scan(tmp_path, test_session):
    """offset() following limit() in a chain must not under-materialize batches."""
    if not test_session.catalog.warehouse.supports_local_native_scan:
        pytest.skip("local native Parquet scan required")
    p_dir = tmp_path / "p"
    p_dir.mkdir()
    for i in range(6):
        start = i * 15
        tbl = pa.table({"x": pa.array(list(range(start, start + 15)), type=pa.int64())})
        pq.write_table(tbl, p_dir / f"part_{i:02d}.parquet")
    uri = p_dir.as_uri()

    got_native = (
        dc.read_parquet(uri, session=test_session)
        .offset(10)
        .select("x")
        .limit(5)
        .offset(2)
        .to_values("x")
    )
    got_off = (
        dc.read_parquet(uri, session=test_session, settings={"native_scan": "off"})
        .offset(10)
        .select("x")
        .limit(5)
        .offset(2)
        .to_values("x")
    )
    assert len(got_native) == 5
    assert got_native == got_off


def test_parquet_footer_schema_cache_hits_and_invalidates(
    tmp_path, test_session, mocker
):
    """uniform_schema=True caches verified Parquet footer schemas across queries
    and invalidates when a local file changes."""
    if not test_session.catalog.warehouse.supports_local_native_scan:
        pytest.skip("local native Parquet scan required")
    duckdb_parquet._PARQUET_SCHEMA_CACHE.clear()

    shard_dir = tmp_path / "uniform"
    shard_dir.mkdir()
    f1 = shard_dir / "a.parquet"
    f2 = shard_dir / "b.parquet"
    pq.write_table(
        pa.table({"x": pa.array([1, 2], type=pa.int64()), "y": ["a", "b"]}), f1
    )
    pq.write_table(
        pa.table({"x": pa.array([3, 4], type=pa.int64()), "y": ["c", "d"]}), f2
    )
    uri = shard_dir.as_uri()

    spy = mocker.spy(duckdb_parquet, "_parquet_tvf_rows")

    def schema_calls() -> int:
        return sum(
            1
            for c in spy.call_args_list
            if len(c.args) >= 2 and c.args[1] == "parquet_schema"
        )

    # Query 1: verifies footers once.
    r1 = (
        dc.read_parquet(uri, uniform_schema=True, session=test_session)
        .select("x")
        .order_by("x")
        .to_list("x")
    )
    assert r1 == [(1,), (2,), (3,), (4,)]
    assert schema_calls() == 1

    # Query 2 (same columns): 0 parquet_schema calls.
    r2 = (
        dc.read_parquet(uri, uniform_schema=True, session=test_session)
        .select("x")
        .order_by("x")
        .to_list("x")
    )
    assert r2 == r1
    assert schema_calls() == 1

    # Query 3 (different projected column): still 0 parquet_schema calls.
    r3 = (
        dc.read_parquet(uri, uniform_schema=True, session=test_session)
        .select("y")
        .order_by("y")
        .to_list("y")
    )
    assert r3 == [("a",), ("b",), ("c",), ("d",)]
    assert schema_calls() == 1

    # Modify f2 on disk (new schema + updated mtime/size): cache invalidates and
    # _verify_parquet_batch_schemas detects mismatch without caching it.
    old_st = os.stat(f2)
    pq.write_table(
        pa.table({"x": pa.array([3.5, 4.5], type=pa.float64()), "y": ["c", "d"]}), f2
    )
    new_st = os.stat(f2)
    if new_st.st_mtime_ns == old_st.st_mtime_ns and new_st.st_size == old_st.st_size:
        os.utime(f2, ns=(new_st.st_atime_ns, new_st.st_mtime_ns + 1_000_000))

    plan = FileScanPlan(
        columns=(
            FileScanColumn(
                name="x",
                physical_name="x",
                sql_type=dc_types.Int64(),
                expected_type="int64",
            ),
        ),
        hive=(),
        all_schemas_verified=False,
        physical_names=frozenset({"x", "y"}),
    )
    batch = FileScanBatch(files=(FileScanFile(uri=str(f1)), FileScanFile(uri=str(f2))))
    with pytest.raises(NativeScanDeclined, match="schema mismatch"):
        duckdb_parquet._verify_parquet_batch_schemas(
            test_session.catalog.warehouse, batch.files, plan
        )
    assert schema_calls() == 2

    # Repeated check on the mismatched file must STILL decline (never cached).
    with pytest.raises(NativeScanDeclined, match="schema mismatch"):
        duckdb_parquet._verify_parquet_batch_schemas(
            test_session.catalog.warehouse, batch.files, plan
        )
    assert schema_calls() == 3


def test_parquet_schema_cache_key_remote_identity():
    """Remote cache keys include (scheme, netloc) and immutable
    (source, path, etag, version, size), and reject weak/null ETags."""
    f_tagged = File(
        source="s3://bkt", path="dir/p.parquet", etag="abc", version="", size=42
    )
    k1 = duckdb_parquet._parquet_schema_cache_key(
        FileScanFile(
            uri="https://s3.example.com/bkt/dir/p.parquet?sig=1",
            file=f_tagged,
            is_remote=True,
        )
    )
    k2 = duckdb_parquet._parquet_schema_cache_key(
        FileScanFile(
            uri="https://s3.example.com/bkt/dir/p.parquet?sig=2",
            file=f_tagged,
            is_remote=True,
        )
    )
    assert k1 == k2
    assert k1 == (
        "remote",
        "https",
        "s3.example.com",
        "s3://bkt",
        "dir/p.parquet",
        "abc",
        "",
        42,
    )

    # Differing netloc (e.g., different S3 endpoint) must produce a distinct key.
    k_other_host = duckdb_parquet._parquet_schema_cache_key(
        FileScanFile(
            uri="https://minio.local:9000/bkt/dir/p.parquet?sig=1",
            file=f_tagged,
            is_remote=True,
        )
    )
    assert k_other_host is not None
    assert k_other_host != k1

    for bad_etag in ("", "null", 'W/"abc"', '"quoted"'):
        f_bad = File(
            source="s3://bkt",
            path="dir/p.parquet",
            etag=bad_etag,
            version="",
            size=42,
        )
        assert (
            duckdb_parquet._parquet_schema_cache_key(
                FileScanFile(
                    uri="https://s3.example.com/bkt/dir/p.parquet",
                    file=f_bad,
                    is_remote=True,
                )
            )
            is None
        )

    f_null_ver = File(
        source="s3://bkt", path="dir/p.parquet", etag="", version="null", size=42
    )
    assert (
        duckdb_parquet._parquet_schema_cache_key(
            FileScanFile(
                uri="https://s3.example.com/bkt/dir/p.parquet",
                file=f_null_ver,
                is_remote=True,
            )
        )
        is None
    )


def _make_fake_remote_fs(files: set[str]):
    class FakeRemoteFS:
        version_aware = True

        def info(self, path: str) -> dict:
            key = path.removeprefix("s3://")
            if key in files:
                return {"type": "file", "name": key, "size": 10}
            if any(f.startswith(f"{key}/") for f in files):
                return {"type": "directory", "name": key}
            raise FileNotFoundError(path)

    return FakeRemoteFS()


def test_warm_remote_bucket_root_and_coexisting_single_object(test_session, mocker):
    """Bucket roots without trailing '/' warm-hit immediately (0 info() calls),
    while a single object coexisting with a same-named cached directory listing
    is never hijacked, and empty listings, versions=False, and update=True still
    call info()."""
    from types import SimpleNamespace

    from datachain.client import Client

    fake_fs = _make_fake_remote_fs({"bkt/data", "bkt/data/part.parquet"})
    fake_client = SimpleNamespace(PREFIX="s3://", fs=fake_fs)
    mocker.patch.object(Client, "get_client", return_value=fake_client)
    info_spy = mocker.spy(fake_fs, "info")

    catalog = test_session.catalog
    ns = catalog.metastore.system_namespace_name
    proj = catalog.metastore.listing_project_name

    # Coexisting single object 's3://bkt/data' AND cached 'lst__s3://bkt/data/':
    # get_listing('s3://bkt/data') must return the single object (None, ...).
    data_ds, _, _ = listing_lib.parse_listing_uri("s3://bkt/data/", versions=True)
    (
        dc.read_values(
            file=[File(source="s3://bkt", path="data/part.parquet", size=10)],
            session=test_session,
        )
        .settings(namespace=ns, project=proj)
        .save(data_ds, listing=True)
    )
    obj_ds, obj_uri, obj_path, obj_reused = listing_lib.get_listing(
        "s3://bkt/data", test_session, update=False
    )
    assert obj_ds is None
    assert obj_uri == "s3://bkt/data"
    assert obj_path == "data"
    assert obj_reused is False
    assert info_spy.call_count == 1

    # Empty bucket-root listing (num_objects=0) must NOT skip info().
    info_spy.reset_mock()
    bucket_ds, _, _ = listing_lib.parse_listing_uri("s3://bkt", versions=True)
    (
        dc.read_values(file=[], output={"file": File}, session=test_session)
        .settings(namespace=ns, project=proj)
        .save(bucket_ds, listing=True)
    )
    listing_lib.get_listing("s3://bkt", test_session, update=False)
    assert info_spy.call_count == 1

    # Populated bucket root without trailing '/' warm-hits with 0 info() calls.
    info_spy.reset_mock()
    (
        dc.read_values(
            file=[File(source="s3://bkt", path="data/part.parquet", size=10)],
            session=test_session,
        )
        .settings(namespace=ns, project=proj)
        .save(bucket_ds, listing=True)
    )
    b_ds, b_uri, b_path, b_reused = listing_lib.get_listing(
        "s3://bkt", test_session, update=False
    )
    assert b_ds == bucket_ds
    assert b_uri == "s3://bkt/"
    assert b_path == ""
    assert b_reused is True
    assert info_spy.call_count == 0

    # versions=False uses a separate current__ listing and still calls info().
    cur_ds, _, _, cur_reused = listing_lib.get_listing(
        "s3://bkt", test_session, update=False, versions=False
    )
    assert cur_ds != bucket_ds
    assert cur_reused is False
    assert info_spy.call_count == 1

    # update=True still calls info().
    info_spy.reset_mock()
    u_ds, _, _, u_reused = listing_lib.get_listing(
        "s3://bkt", test_session, update=True
    )
    assert u_ds == bucket_ds
    assert u_reused is False
    assert info_spy.call_count == 1

    # Sub-prefix without trailing '/' warm-hits parent bucket listing with 0 info()
    # calls when the parent listing has children under prefix/ and no exact object.
    info_spy.reset_mock()
    p_ds, p_uri, p_path, p_reused = listing_lib.get_listing(
        "s3://bkt/data", test_session, update=False
    )
    assert p_ds == bucket_ds
    assert p_uri == "s3://bkt/data/"
    assert p_path == "data/"
    assert p_reused is True
    assert info_spy.call_count == 0

    # If the parent listing ALSO contains an exact single-object entry at 'data',
    # get_listing('s3://bkt/data') must still call info() and return the single object.
    (
        dc.read_values(
            file=[
                File(source="s3://bkt", path="data", size=10),
                File(source="s3://bkt", path="data/part.parquet", size=10),
            ],
            session=test_session,
        )
        .settings(namespace=ns, project=proj)
        .save(bucket_ds, listing=True)
    )
    info_spy.reset_mock()
    co_ds, co_uri, co_path, co_reused = listing_lib.get_listing(
        "s3://bkt/data", test_session, update=False
    )
    assert co_ds is None
    assert co_uri == "s3://bkt/data"
    assert co_path == "data"
    assert co_reused is False
    assert info_spy.call_count == 1
