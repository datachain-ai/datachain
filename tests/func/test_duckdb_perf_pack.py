"""Focused tests for the DuckDB & local I/O performance optimization pack:
1. Synchronous os.scandir fast-path for local FileClient (+ symlink parity).
2. DuckDB parquet_selectable() LRU cache.
3. ArrowGenerator.narrow() re-evaluating native Parquet eligibility.
4. Flat N-ary SQLUnion and read_storage([250 paths]) without RecursionError.
"""

import os
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import datachain as dc
from datachain.client.local import FileClient
from datachain.query.dataset import SQLUnion


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink semantics")
def test_local_scandir_symlinks_staging_and_check_unchanged(tmp_path, test_session):
    """Local os.scandir fast-path skips .datachain-staging-*, handles symlinks
    with target mtime/size (preventing FileChangedError), skips broken and
    directory symlinks (including cycles)."""
    root = tmp_path / "tree"
    root.mkdir()
    sub = root / "sub"
    sub.mkdir()
    target = tmp_path / "external_target.txt"
    target.write_text("hello symlink", encoding="utf-8")
    # Set target mtime far in the past so symlink lstat mtime != target stat mtime.
    os.utime(target, (1_500_000_000, 1_500_000_000))

    (sub / "regular.txt").write_text("regular", encoding="utf-8")
    (sub / "linked.txt").symlink_to(target)
    (sub / "broken.txt").symlink_to(tmp_path / "does_not_exist.txt")
    # Directory symlink cycle pointing back to root must not recurse infinitely
    # or be emitted as a file.
    (sub / "loop_dir").symlink_to(root, target_is_directory=True)

    # Staging dirs and files must be skipped without descending.
    staging = root / ".datachain-staging-abc123"
    staging.mkdir()
    (staging / "secret.txt").write_text("hidden", encoding="utf-8")
    (sub / ".datachain-staging-file").write_text("hidden", encoding="utf-8")

    chain = dc.read_storage(root.as_uri(), session=test_session)
    files = {f.path: f for f in chain.to_values("file")}
    assert sorted(files) == ["sub/linked.txt", "sub/regular.txt"]

    # Reading the symlinked file calls check_unchanged() -> no FileChangedError!
    linked = files["sub/linked.txt"]
    assert linked.size == len(b"hello symlink")
    assert linked.read_text() == "hello symlink"

    # Direct FileClient.scandir respects method validation & missing prefix errors.
    client = FileClient.from_source(root.as_uri(), test_session.catalog.cache)
    with pytest.raises(ValueError, match="Unknown indexing method"):
        from fsspec.asyn import get_loop, sync

        async def _bad_method():
            async for _ in client.scandir("", method="invalid"):
                pass

        sync(get_loop(), _bad_method)


@pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="POSIX non-root permission semantics",
)
def test_local_scandir_permission_error_not_swallowed(tmp_path, test_session):
    """A directory without execute permission (0o444) allows os.scandir() to
    yield entries but fails stat() with PermissionError; it must raise instead
    of silently dropping files."""
    root = tmp_path / "perm_root"
    sub = root / "noexec"
    sub.mkdir(parents=True)
    (sub / "secret.txt").write_text("secret", encoding="utf-8")
    os.chmod(sub, 0o444)
    try:
        with pytest.raises(PermissionError):
            dc.read_storage(root.as_uri(), session=test_session).to_list("file.path")
    finally:
        os.chmod(sub, 0o700)


@pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="POSIX non-root permission semantics",
)
def test_local_scandir_unreadable_symlink_target_falls_back_to_lstat(
    tmp_path, test_session
):
    """A symlink pointing into a chmod 0o000 directory raises EACCES on
    stat(follow_symlinks=True); scandir falls back to lstat and lists it
    without failing the whole listing."""
    secret_dir = tmp_path / "secret_dir"
    secret_dir.mkdir()
    secret_file = secret_dir / "hidden.txt"
    secret_file.write_text("hidden", encoding="utf-8")

    root = tmp_path / "d"
    root.mkdir()
    (root / "ok.txt").write_text("ok", encoding="utf-8")
    (root / "link").symlink_to(secret_file)

    os.chmod(secret_dir, 0o000)
    try:
        paths = sorted(
            dc.read_storage(root.as_uri(), session=test_session).to_values("file.path")
        )
        assert paths == ["link", "ok.txt"]
    finally:
        os.chmod(secret_dir, 0o700)


def test_local_scandir_cancel_while_reading_no_value_error(
    tmp_path, test_session, monkeypatch
):
    """Cancelling FileClient.scandir while the worker thread is inside next(it)
    propagates CancelledError and deterministically closes the generator once
    the worker returns."""
    import asyncio
    import threading

    client = FileClient.from_source(tmp_path.as_uri(), test_session.catalog.cache)
    entered = threading.Event()
    release = threading.Event()
    closed = threading.Event()

    def _blocking_iter(_start_prefix, *, as_rows=False):
        try:
            entered.set()
            release.wait(timeout=5)
            yield []
        finally:
            closed.set()

    monkeypatch.setattr(client, "_iter_scandir_entries", _blocking_iter)

    async def _run():
        gen = client.scandir("")
        task = asyncio.create_task(gen.__anext__())
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        try:
            with pytest.raises(asyncio.CancelledError):
                await task
            await gen.aclose()
        finally:
            release.set()
        assert await asyncio.to_thread(closed.wait, 5)

    asyncio.run(_run())


def test_duckdb_parquet_selectable_cache_and_invalidation(
    test_session_tmpfile, monkeypatch
):
    """Managed v_<id>_<uuid>.parquet selectables are cached across queries and
    invalidated on drop_table / close."""
    session = test_session_tmpfile
    dc.read_values(
        id=list(range(20)),
        val=[f"v{i}" for i in range(20)],
        session=session,
    ).save("pq_sel_cache_ds")

    wh = session.catalog.warehouse
    db = wh.db
    if not hasattr(db, "_root") or not hasattr(db._root, "parquet_selectables"):
        pytest.skip("DuckDB warehouse only")
    describe_calls = 0
    db._root.parquet_selectables.clear()

    # Spy on DuckDB cursor DESCRIBE queries via _ensure_open + parquet_selectable.
    class _DescribeCounter:
        def __init__(self, real_conn):
            self._real = real_conn

        def execute(self, sql, *args, **kwargs):
            nonlocal describe_calls
            if isinstance(sql, str) and sql.startswith("DESCRIBE SELECT * FROM"):
                describe_calls += 1
            return self._real.execute(sql, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._real, name)

    db._ensure_open()
    monkeypatch.setattr(db, "conn", _DescribeCounter(db.conn))

    # 1st query populates cache; 2nd and 3rd queries must reuse cached selectable.
    for _ in range(3):
        vals = (
            dc.read_dataset("pq_sel_cache_ds", session=session)
            .filter(dc.C("id") < 5)
            .order_by("id")
            .to_values("id")
        )
        assert vals == [0, 1, 2, 3, 4]

    assert describe_calls == 1
    assert len(db._root.parquet_selectables) >= 1

    # Dropping the dataset table invalidates its cached selectable entry.
    ds = session.catalog.get_dataset("pq_sel_cache_ds", versions=None)
    tbl_name = wh.dataset_table_name(ds, ds.latest_version)
    db._drop_cached(tbl_name)
    assert all(k.name != tbl_name for k in db._root.parquet_selectables)


def test_arrow_generator_narrow_unblocks_native_parquet_scan(
    tmp_path, test_session, monkeypatch
):
    """Dropping unsupported 2D list columns via .select() re-evaluates native
    Parquet eligibility so scalar projections run natively via single-pass."""
    if not test_session.catalog.warehouse.supports_local_native_scan:
        pytest.skip("Warehouse does not support native Parquet ingestion")
    from datachain.data_storage.warehouse.duckdb import DuckDBWarehouse

    pq_file = tmp_path / "nested_2d.parquet"
    tbl = pa.table(
        {
            "prompt_index": pa.array([10, 20, 30], type=pa.int64()),
            "response_index": pa.array([1, 2, 3], type=pa.int64()),
            "logprobs_2d": pa.array(
                [[[0.1, 0.2]], [[0.3]], [[0.4, 0.5, 0.6]]],
                type=pa.large_list(pa.large_list(pa.float32())),
            ),
        }
    )
    pq.write_table(tbl, pq_file)

    # Full scan must decline native Parquet (2D large_list is unsupported)
    # and still work via Python fallback.
    full_chain = dc.read_parquet(pq_file.as_uri(), source=False, session=test_session)
    full_rows = full_chain.order_by("prompt_index").to_list(
        "prompt_index", "response_index"
    )
    assert full_rows == [(10, 1), (20, 2), (30, 3)]

    # Narrowing to scalar columns unblocks native single-pass Parquet scan!
    insert_calls = 0
    orig_insert = DuckDBWarehouse.insert_native_files

    def _spy_insert(self, *args, **kwargs):
        nonlocal insert_calls
        insert_calls += 1
        return orig_insert(self, *args, **kwargs)

    monkeypatch.setattr(DuckDBWarehouse, "insert_native_files", _spy_insert)
    narrowed_rows = (
        dc.read_parquet(
            pq_file.as_uri(),
            source=False,
            session=test_session,
            settings={"native_scan": "require"},
        )
        .select("prompt_index", "response_index")
        .order_by("prompt_index")
        .to_list("prompt_index", "response_index")
    )
    assert narrowed_rows == [(10, 1), (20, 2), (30, 3)]
    if test_session.catalog.warehouse.supports_arrow_export:
        assert insert_calls == 0


def test_read_storage_250_paths_and_flat_union_no_recursion_error(
    tmp_path, test_session
):
    """Passing 250+ explicit file paths, 250+ directories, or chaining 250+
    .union() calls stays flat with zero RecursionError."""
    # 1. 250 explicit file paths
    fdir = tmp_path / "files"
    fdir.mkdir()
    file_paths = []
    for i in range(250):
        p = fdir / f"f_{i:04d}.txt"
        p.write_text(f"{i}", encoding="utf-8")
        file_paths.append(str(p))

    file_chain = dc.read_storage(file_paths, session=test_session)
    assert file_chain.count() == 250

    # ClickHouse's default max_query_size is 256 KB, which a 250-branch UNION ALL
    # SQL query exceeds; keep the flat SQLUnion AST check on all warehouses.
    is_clickhouse = (
        getattr(
            getattr(test_session.catalog.warehouse.db, "dialect", None), "name", None
        )
        == "clickhouse"
    )
    n_dirs = 60 if is_clickhouse else 250
    n_unions = 60 if is_clickhouse else 250

    # 2. Explicit directories -> ONE flat SQLUnion (1 UNION ALL CTE, not N-1!)
    dir_paths = []
    for i in range(n_dirs):
        d = tmp_path / f"d_{i:04d}"
        d.mkdir()
        (d / "item.txt").write_text("x", encoding="utf-8")
        dir_paths.append(str(d))

    dir_chain = dc.read_storage(dir_paths, session=test_session)
    assert len(dir_chain._query.steps) == 1
    union_step = dir_chain._query.steps[0]
    assert isinstance(union_step, SQLUnion)
    assert union_step.from_storage is True
    assert len(union_step.queries) == n_dirs
    assert dir_chain.count() == n_dirs

    # 3. Chained .union() calls flatten into ONE SQLUnion without RecursionError
    chained = dc.read_values(x=[0], session=test_session)
    for i in range(1, n_unions):
        chained = chained.union(dc.read_values(x=[i], session=test_session))
    assert len(chained._query.steps) == 1
    assert isinstance(chained._query.steps[0], SQLUnion)
    assert len(chained._query.steps[0].queries) == n_unions
    assert chained.count() == n_unions


def test_as_scalar_empty_native_parquet_raises_stop_iteration(tmp_path, test_session):
    """0-row as_scalar() under native_scan='require' raises StopIteration,
    not NativeScanDeclined."""
    if not test_session.catalog.warehouse.supports_local_native_scan:
        pytest.skip("Warehouse does not support native Parquet ingestion")
    pq_file = tmp_path / "scalar_empty.parquet"
    pq.write_table(pa.table({"x": pa.array([1, 2, 3], type=pa.int64())}), pq_file)

    with pytest.raises(StopIteration):
        (
            dc.read_parquet(
                pq_file.as_uri(),
                source=False,
                session=test_session,
                settings={"native_scan": "require"},
            )
            .filter(dc.C("x") > 999999)
            .select("x")
            ._query.as_scalar()
        )


def test_local_scandir_not_a_directory_and_subclass_overrides(tmp_path, test_session):
    """FileClient scandir re-raises NotADirectoryError when traversing through a
    regular file, and falls back to super().scandir() on class-level overrides."""
    from fsspec.asyn import get_loop, sync

    regular = tmp_path / "not_a_dir"
    regular.write_text("hello", encoding="utf-8")
    cache = test_session.catalog.cache

    # Traversing through a regular file as root path raises (NotADirectoryError on
    # POSIX, FileNotFoundError on Windows).
    bad_root_client = FileClient.from_source((regular / "child").as_uri(), cache)
    with pytest.raises((NotADirectoryError, FileNotFoundError)):
        list(bad_root_client._iter_scandir_entries(""))

    # Traversing through a regular file via start_prefix also raises.
    parent_client = FileClient.from_source(tmp_path.as_uri(), cache)
    with pytest.raises((NotADirectoryError, FileNotFoundError)):
        list(parent_client._iter_scandir_entries("not_a_dir/child"))

    # Class-level overrides disable sync scandir and delegate to super().scandir().
    called: list[str] = []

    class CustomLsClient(FileClient):
        async def ls_dir(self, path):
            called.append("ls_dir")
            return await super().ls_dir(path)

    class CustomInfoClient(FileClient):
        def info_to_file(self, v, path):
            called.append("info_to_file")
            return super().info_to_file(v, path)

    class CustomFetchDefaultClient(FileClient):
        async def _fetch_default(self, start_prefix, result_queue):
            called.append("_fetch_default")
            await super()._fetch_default(start_prefix, result_queue)

    class CustomFetchNestedClient(FileClient):
        async def _fetch_nested(self, start_prefix, result_queue):
            called.append("_fetch_nested")
            await super()._fetch_nested(start_prefix, result_queue)

    assert parent_client.uses_sync_scandir() is True
    for cls in (
        CustomLsClient,
        CustomInfoClient,
        CustomFetchDefaultClient,
        CustomFetchNestedClient,
    ):
        sub_client = cls.from_source(tmp_path.as_uri(), cache)
        assert sub_client.uses_sync_scandir() is False

    ls_client = CustomLsClient.from_source(tmp_path.as_uri(), cache)

    async def _collect():
        return [page async for page in ls_client.scandir("")]

    pages = sync(get_loop(), _collect)
    assert any(f.path == "not_a_dir" for page in pages for f in page)
    assert "ls_dir" in called


def test_single_pass_ineligible_parquet_no_noisy_decline_log(
    tmp_path, test_session, caplog
):
    """When narrow_step() still leaves spec.plan is None in auto mode,
    single-pass falls back cleanly without logging a noisy single-pass decline."""
    if not test_session.catalog.warehouse.supports_local_native_scan:
        pytest.skip("Warehouse does not support native Parquet ingestion")
    pq_file = tmp_path / "ineligible_2d.parquet"
    tbl = pa.table(
        {
            "x": pa.array([1, 2], type=pa.int64()),
            "nested": pa.array(
                [[[0.1]], [[0.2]]],
                type=pa.large_list(pa.large_list(pa.float32())),
            ),
        }
    )
    pq.write_table(tbl, pq_file)

    with caplog.at_level("INFO", logger="datachain.query.parquet"):
        out = (
            dc.read_parquet(pq_file.as_uri(), source=False, session=test_session)
            .order_by("x")
            .to_values("x")
        )
    assert out == [1, 2]
    assert not any(
        "Single-pass native copy declined" in r.message for r in caplog.records
    )
