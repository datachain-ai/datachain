import pyarrow as pa
import pytest
import sqlalchemy as sa

from datachain.data_storage.writer import (
    ID_BITS,
    MAX_WRITER_NO,
    committed_part_keys,
)
from datachain.sql.types import Int
from tests.utils import skip_if_not_sqlite


@pytest.fixture
def tables(warehouse):
    table = warehouse.create_dataset_rows_table(
        "out", columns=[sa.Column("x", Int)], if_not_exists=False
    )
    parts = warehouse.create_parts_table("out_parts")
    yield table, parts
    warehouse.db.drop_table(table, if_exists=True)
    warehouse.db.drop_table(parts, if_exists=True)


def rows(warehouse, table):
    query = sa.select(table.c.sys__id, table.c.x).order_by(table.c.sys__id)
    return list(warehouse.db.execute(query))


def ledger(warehouse, parts):
    columns = [parts.c[c] for c in ("part_key", "writer_no", "lo", "hi")]
    query = sa.select(*columns).order_by(parts.c.lo, parts.c.hi)
    return list(warehouse.db.execute(query))


def test_writer_zero_writes_ids_from_one(warehouse, tables):
    table, parts = tables
    with warehouse.writer(table, ["x"], parts=parts, batch_size=2) as w:
        w.extend([(10,), (11,), (12,)])
        w.commit(7)
        w.commit(8)  # a part with no rows
        w.extend([(13,)])
        w.commit(9)
    assert rows(warehouse, table) == [(1, 10), (2, 11), (3, 12), (4, 13)]
    assert ledger(warehouse, parts) == [(7, 0, 1, 3), (8, 0, 4, 3), (9, 0, 4, 4)]


def test_writer_number_is_the_high_bits(warehouse, tables):
    table, parts = tables
    with warehouse.writer(table, ["x"], writer_no=3, parts=parts) as w:
        w.extend([(1,), (2,)])
        w.commit(1)
    base = 3 << ID_BITS
    assert [i for i, _ in rows(warehouse, table)] == [base + 1, base + 2]


def test_rows_with_ids_are_their_own_record(warehouse, tables):
    table, _ = tables
    with warehouse.writer(table, ["sys__id", "x"]) as w:
        w.extend([(5, 50), (9, 90)])
    assert rows(warehouse, table) == [(5, 50), (9, 90)]


def test_claims_are_unique_and_durable(warehouse, tables):
    _, parts = tables
    assert [warehouse.claim_writer_no(parts) for _ in range(3)] == [0, 1, 2]
    assert ledger(warehouse, parts) == [
        (None, w, (w << ID_BITS) + 1, w << ID_BITS) for w in range(3)
    ]
    assert list(warehouse.db.execute(committed_part_keys(parts))) == []


def test_writer_number_range(warehouse, tables):
    table, _ = tables
    warehouse.writer(table, ["x"], writer_no=MAX_WRITER_NO)
    with pytest.raises(ValueError, match="out of range"):
        warehouse.writer(table, ["x"], writer_no=MAX_WRITER_NO + 1)


def test_trim_after_a_crash(warehouse, tables):
    table, parts = tables
    # writer 0 commits part 1, then crashes after flushing half of part 2
    w = warehouse.writer(
        table, ["x"], warehouse.claim_writer_no(parts), parts, batch_size=2
    )
    w.extend([(1,), (2,), (3,)])
    w.commit(1)
    w.extend([(4,)])  # the block (3, 4) is flushed with part 1's ledger row
    # writer 1 flushes rows but commits nothing before the crash
    w1 = warehouse.writer(
        table, ["x"], warehouse.claim_writer_no(parts), parts, batch_size=1
    )
    w1.extend([(100,)])
    # writer 2 commits one part
    with warehouse.writer(table, ["x"], warehouse.claim_writer_no(parts), parts) as w2:
        w2.extend([(200,)])
        w2.commit(5)

    warehouse.trim_to_ledger(table, parts)
    assert rows(warehouse, table) == [
        (1, 1),
        (2, 2),
        (3, 3),
        ((2 << ID_BITS) + 1, 200),
    ]
    # the next attempt never reuses a number, committed or not
    assert warehouse.claim_writer_no(parts) == 3


def test_trim_after_many_claims(warehouse, tables):
    table, parts = tables
    warehouse.insert_block(
        table,
        [],
        [],
        parts=parts,
        ledger=[(None, w, (w << ID_BITS) + 1, w << ID_BITS) for w in range(999)],
    )
    last = warehouse.claim_writer_no(parts)
    with warehouse.writer(table, ["x"], last, parts) as w:
        w.extend([(1,), (2,)])
        w.commit(7)
        w.extend([(3,)])  # unfinished part
    warehouse.trim_to_ledger(table, parts)
    base = last << ID_BITS
    assert rows(warehouse, table) == [(base + 1, 1), (base + 2, 2)]


def test_trim_after_arrow_batches_keeps_committed_parts(warehouse):
    wh = warehouse
    table = wh.create_dataset_rows_table("arrow_out", columns=[sa.Column("x", Int)])
    parts = wh.create_parts_table("arrow_out_parts")
    values = list(range(10, 2059))
    try:
        with wh.writer(table, ["x"], writer_no=3, parts=parts) as w:
            w.extend([(10,)])
            w.append_arrow(pa.record_batch([values[1:]], names=["x"]))
            w.commit(1)
            w.commit(2)
            w.append_arrow(pa.record_batch([[9999]], names=["x"]))
        base = 3 << ID_BITS
        expected = [(base + i, v) for i, v in enumerate(values, 1)]
        assert rows(wh, table) == [*expected, (base + len(values) + 1, 9999)]
        assert ledger(wh, parts) == [
            (1, 3, base + 1, base + len(values)),
            (2, 3, base + len(values) + 1, base + len(values)),
        ]
        wh.trim_to_ledger(table, parts)
        assert rows(wh, table) == expected
    finally:
        wh.db.drop_table(table)
        wh.db.drop_table(parts)


@skip_if_not_sqlite  # DuckDB atomic statement rollback on Arrow conversion error
def test_arrow_failure_rolls_back_rows_and_leaves_part_uncommitted(warehouse_tmpfile):
    import duckdb

    wh = warehouse_tmpfile
    table = wh.create_dataset_rows_table("arrow_fail", columns=[sa.Column("x", Int)])
    parts = wh.create_parts_table("arrow_fail_parts")
    try:
        with wh.writer(table, ["sys__id", "x"], parts=parts) as w:
            w.append_arrow(pa.record_batch([[1], [10]], names=["sys__id", "x"]))
            w.commit(1)
            with pytest.raises(duckdb.ConversionException):
                # Early rows convert cleanly, then the last row fails conversion.
                w.append_arrow(
                    pa.record_batch(
                        [[*range(2, 2049), 2049], [*map(str, range(2047)), "bad"]],
                        names=["sys__id", "x"],
                    )
                )
                w.flush()
        assert rows(wh, table) == [(1, 10)]
        assert [r[0] for r in ledger(wh, parts)] == [1]
    finally:
        wh.db.drop_table(table)
        wh.db.drop_table(parts)


def test_writer_flushes_on_max_bytes_budget(warehouse, tables, monkeypatch):
    table, parts = tables
    calls = []
    orig = warehouse.insert_block

    def record(t, cols, block, p=None, lg=()):
        calls.append(len(block))
        orig(t, cols, block, p, lg)

    monkeypatch.setattr(warehouse, "insert_block", record)
    monkeypatch.setattr(warehouse, "INSERT_MAX_BYTES", 200)
    with warehouse.writer(table, ["x"], parts=parts, batch_size=10_000) as w:
        w.extend([(i,) for i in range(10)])
        w.commit(1)
    assert len(calls) >= 3
    assert rows(warehouse, table) == [(i + 1, i) for i in range(10)]


def test_estimate_value_bytes_heterogeneous_lists_and_arrays():
    import numpy as np

    from datachain.data_storage.writer import estimate_value_bytes

    big = "a" * 1_000_000
    assert estimate_value_bytes([0, big]) > 1_000_000
    assert estimate_value_bytes((1.5, [2, big])) > 1_000_000
    assert estimate_value_bytes(np.zeros(1000, dtype=np.float64)) >= 8000
    assert estimate_value_bytes(np.array([0, big], dtype=object)) > 1_000_000


def test_writer_append_arrow_single_call_on_default_mode(warehouse, monkeypatch):
    from datachain.sql.types import String

    table = warehouse.create_dataset_rows_table(
        "arrow_single_call", columns=[sa.Column("s", String)], if_not_exists=False
    )
    parts = warehouse.create_parts_table("arrow_single_call_parts")
    chunk_lengths: list[int] = []
    orig = warehouse.insert_arrow

    def record(t, batch):
        chunk_lengths.append(batch.num_rows)
        orig(t, batch)

    monkeypatch.setattr(warehouse, "insert_arrow", record)
    try:
        vals = ["a", "b", "c", "d", "e"]
        with warehouse.writer(
            table, ["s"], writer_no=1, parts=parts, batch_size=1
        ) as w:
            w.append_arrow(pa.record_batch([vals], names=["s"]))
            w.commit(42)

        assert chunk_lengths == [len(vals)]
        base = 1 << ID_BITS
        stored = list(
            warehouse.db.execute(
                sa.select(table.c.sys__id, table.c.s).order_by(table.c.sys__id)
            )
        )
        assert stored == [(base + i, v) for i, v in enumerate(vals, 1)]
        assert ledger(warehouse, parts) == [(42, 1, base + 1, base + len(vals))]
    finally:
        warehouse.db.drop_table(table, if_exists=True)
        warehouse.db.drop_table(parts, if_exists=True)


def test_writer_append_arrow_coalesces_small_batches(warehouse, tables, monkeypatch):
    """Many small Arrow RecordBatches coalesce into far fewer insert_arrow calls
    while preserving exact sys__id assignment, part ledger ranges, schema-change
    flushes, byte-budget flushes, and tuple interleaving."""
    table, parts = tables
    calls: list[int] = []
    orig = warehouse.insert_arrow

    def record(t, batch):
        calls.append(batch.num_rows)
        orig(t, batch)

    monkeypatch.setattr(warehouse, "insert_arrow", record)

    # 50 tiny 10-row batches with batch_size=1000 coalesce into 1 insert_arrow call!
    with warehouse.writer(table, ["x"], writer_no=2, parts=parts, batch_size=1000) as w:
        for p in range(50):
            vals = list(range(p * 10, (p + 1) * 10))
            w.append_arrow(pa.record_batch([vals], names=["x"]))
            w.commit(p)

    assert calls == [500]
    base = 2 << ID_BITS
    assert rows(warehouse, table) == [(base + i + 1, i) for i in range(500)]
    assert ledger(warehouse, parts) == [
        (p, 2, base + p * 10 + 1, base + (p + 1) * 10) for p in range(50)
    ]


def test_writer_append_arrow_flushes_on_schema_change_and_tuple_interleave(
    warehouse, tables, monkeypatch
):
    table, parts = tables
    calls: list[int] = []
    orig = warehouse.insert_arrow

    def record(t, batch):
        calls.append(batch.num_rows)
        orig(t, batch)

    monkeypatch.setattr(warehouse, "insert_arrow", record)

    with warehouse.writer(table, ["x"], writer_no=0, parts=parts, batch_size=1000) as w:
        w.append_arrow(
            pa.record_batch([pa.array([1, 2], type=pa.int32())], names=["x"])
        )
        # Schema changes int32 -> int64: must flush int32 batch first.
        w.append_arrow(
            pa.record_batch([pa.array([3, 4], type=pa.int64())], names=["x"])
        )
        # Interleaved tuple row: must flush int64 Arrow batch first.
        w.extend([(5,)])
        w.append_arrow(pa.record_batch([pa.array([6], type=pa.int64())], names=["x"]))
        w.commit(1)

    assert calls == [2, 2, 1]
    assert rows(warehouse, table) == [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6)]
    assert ledger(warehouse, parts) == [(1, 0, 1, 6)]


def test_writer_flush_arrow_mid_flush_error_persists_prefix_ledger(
    warehouse, tables, monkeypatch
):
    table, parts = tables
    orig_insert = warehouse.insert_arrow
    call_count = 0

    def fail_on_second(t, batch):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise RuntimeError("mid-flush boom")
        orig_insert(t, batch)

    # Force combine_chunks().to_batches() to yield >1 batch so _flush_arrow
    # falls back to per-original-batch inserts (never splitting a part).
    class _SplitTable:
        @staticmethod
        def from_batches(_batches):
            return _SplitTable()

        def combine_chunks(self):
            return self

        def to_batches(self):
            # Simulate a split that would cut across original batches
            return [
                pa.record_batch([[1]], names=["x"]),
                pa.record_batch([[2, 3, 4]], names=["x"]),
            ]

    monkeypatch.setattr(pa, "Table", _SplitTable)
    monkeypatch.setattr(warehouse, "insert_arrow", fail_on_second)

    w = warehouse.writer(table, ["x"], writer_no=0, parts=parts, batch_size=1000)
    w.append_arrow(pa.record_batch([[10, 20]], names=["x"]))
    w.commit(1)
    w.append_arrow(pa.record_batch([[30, 40]], names=["x"]))
    w.commit(2)

    with pytest.raises(RuntimeError, match="mid-flush boom"):
        w.flush()

    # Part 1's rows and ledger entry were persisted atomically; part 2 was not.
    assert rows(warehouse, table) == [(1, 10), (2, 20)]
    assert ledger(warehouse, parts) == [(1, 0, 1, 2)]
    assert w.ledger == []
