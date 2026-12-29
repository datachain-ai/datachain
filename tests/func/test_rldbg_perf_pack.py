"""Focused tests for the rldbg performance optimization pack:
1. Synchronous os.scandir fast-path for local FileClient (+ symlink parity).
2. SignalSchema.deserialize() LRU cache & DuckDB parquet_selectable() cache.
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
from datachain.lib.model_store import ModelStore
from datachain.lib.signal_schema import SignalSchema, SignalSchemaWarning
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


def test_signal_schema_deserialize_cache_and_invalidation(monkeypatch):
    """SignalSchema.deserialize caches cleanly, isolates returned instances,
    invalidates on ModelStore mutations, and preserves SignalSchemaWarning."""

    class PerfModelA(dc.DataModel):
        x: int

    class PerfModelB(dc.DataModel):
        x: int
        y: str = "b"

    raw = SignalSchema({"a": PerfModelA, "n": int}).serialize()

    # Warm cache and verify repeated deserialization skips _resolve_type.
    s1 = SignalSchema.deserialize(raw)
    assert s1.values["a"] is PerfModelA

    resolve_calls = 0
    orig_resolve = SignalSchema._resolve_type

    def _spy_resolve(*args, **kwargs):
        nonlocal resolve_calls
        resolve_calls += 1
        return orig_resolve(*args, **kwargs)

    monkeypatch.setattr(SignalSchema, "_resolve_type", staticmethod(_spy_resolve))
    s2 = SignalSchema.deserialize(raw)
    assert resolve_calls == 0
    assert s2.values["a"] is PerfModelA

    # Mutating returned schema.values must not corrupt the cached entry.
    s2.values["extra"] = str
    s3 = SignalSchema.deserialize(raw)
    assert "extra" not in s3.values
    assert resolve_calls == 0

    # Replacing or clearing ModelStore invalidates the cached entry immediately.
    PerfModelB.__name__ = "PerfModelA"
    ModelStore.register(PerfModelB)
    try:
        s4 = SignalSchema.deserialize(raw)
        assert resolve_calls > 0
        # Schema stored fields {x: int}; PerfModelB has {x, y}, so a synthetic
        # matching model is generated instead of returning stale PerfModelA.
        assert s4.values["a"] is not PerfModelA
        assert set(s4.values["a"].model_fields) == {"x"}
    finally:
        ModelStore.remove(PerfModelB)
        ModelStore.register(PerfModelA)

    # Unresolved types (top-level AND nested) must never be cached silently.
    unknown_schema = {"u": "NonExistentPerfType999"}
    with pytest.warns(SignalSchemaWarning, match="NonExistentPerfType999"):
        SignalSchema.deserialize(unknown_schema)
    with pytest.warns(SignalSchemaWarning, match="NonExistentPerfType999"):
        SignalSchema.deserialize(unknown_schema)

    nested_unknown = {"items": "list[NestedMissingPerfType999]"}
    with pytest.warns(SignalSchemaWarning, match="NestedMissingPerfType999"):
        SignalSchema.deserialize(nested_unknown)
    with pytest.warns(SignalSchemaWarning, match="NestedMissingPerfType999"):
        SignalSchema.deserialize(nested_unknown)

    # Signal insertion order must be preserved across cached entries.
    s_za = SignalSchema.deserialize({"z": "int", "a": "str"})
    s_az = SignalSchema.deserialize({"a": "str", "z": "int"})
    assert list(s_za.values) == ["z", "a"]
    assert list(s_az.values) == ["a", "z"]

    # Non-string keys must not collide with string keys.
    s_str_key = SignalSchema.deserialize({"1": "int"})
    s_int_key = SignalSchema.deserialize({1: "int"})  # type: ignore[dict-item]
    assert list(s_str_key.values) == ["1"]
    assert list(s_int_key.values) == [1]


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
    assert all(k[1] != tbl_name for k in db._root.parquet_selectables)


def test_arrow_generator_narrow_unblocks_native_parquet_scan(
    tmp_path, test_session, monkeypatch
):
    """Dropping unsupported 2D list columns via .select() re-evaluates native
    Parquet eligibility so scalar projections run natively via single-pass."""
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

    # 2. 250 explicit directories -> ONE flat SQLUnion (1 UNION ALL CTE, not 249!)
    dir_paths = []
    for i in range(250):
        d = tmp_path / f"d_{i:04d}"
        d.mkdir()
        (d / "item.txt").write_text("x", encoding="utf-8")
        dir_paths.append(str(d))

    dir_chain = dc.read_storage(dir_paths, session=test_session)
    assert len(dir_chain._query.steps) == 1
    union_step = dir_chain._query.steps[0]
    assert isinstance(union_step, SQLUnion)
    assert union_step.from_storage is True
    assert len(union_step.queries) == 250
    assert dir_chain.count() == 250

    # 3. 250 chained .union() calls flatten into ONE SQLUnion without RecursionError
    chained = dc.read_values(x=[0], session=test_session)
    for i in range(1, 250):
        chained = chained.union(dc.read_values(x=[i], session=test_session))
    assert len(chained._query.steps) == 1
    assert isinstance(chained._query.steps[0], SQLUnion)
    assert len(chained._query.steps[0].queries) == 250
    assert chained.count() == 250
