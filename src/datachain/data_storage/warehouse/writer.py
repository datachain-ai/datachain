"""Writer: the only way UDF output rows enter a table.

Ids are ``writer_no << ID_BITS | seq`` from 1; rows that carry their sys__id (map)
keep it. A gen/agg table's ledger ``<table>_parts`` holds a claim row per writer and
``(part_key, writer_no, lo, hi)`` per finished part, written with or after the
part's rows, so a writer's committed rows are its ids up to ``max(hi)``.
"""

import logging
import time
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, Self

import sqlalchemy as sa

from datachain.data_storage.schema import committed_part_keys, parts_table_name
from datachain.sql.types import Int64
from datachain.utils import estimate_row_bytes, estimate_value_bytes

if TYPE_CHECKING:
    import pyarrow as pa

    from datachain.data_storage.warehouse import AbstractWarehouse

logger = logging.getLogger("datachain")

ID_BITS = 40
MAX_SEQ = (1 << ID_BITS) - 1
# SQLite ids are signed 64-bit; the top writer_no is reserved for Studio
MAX_WRITER_NO = (1 << 23) - 2
MAX_ID = (1 << 63) - 1
LEDGER_COLUMNS = ("part_key", "writer_no", "lo", "hi")
_ARROW_MAX_BYTES = 32 * 1024 * 1024


def parts_columns() -> list[sa.Column]:
    return [sa.Column(name, Int64) for name in LEDGER_COLUMNS]


class Writer:
    def __init__(
        self,
        warehouse: "AbstractWarehouse",
        table: sa.Table,
        columns: Iterable[str],
        writer_no: int = 0,
        parts: sa.Table | None = None,
        batch_size: int | None = None,
    ) -> None:
        if not 0 <= writer_no <= MAX_WRITER_NO:
            raise ValueError(f"writer_no {writer_no} is out of range")
        self.warehouse = warehouse
        self.table = table
        self.columns = list(columns)
        self.assign_ids = "sys__id" not in self.columns
        if self.assign_ids:
            self.columns.append("sys__id")
        self.writer_no = writer_no
        self.parts = parts
        self.batch_size = batch_size or warehouse.INSERT_BATCH_SIZE
        self.flush_interval = warehouse.INSERT_FLUSH_INTERVAL
        self.max_bytes = warehouse.INSERT_MAX_BYTES
        self.rows: list[tuple] = []
        self.ledger: list[tuple] = []
        self._buf_bytes = 0
        self._arrow_batches: list[pa.RecordBatch] = []
        self._arrow_rows = 0
        self._arrow_bytes = 0
        self.next_id = (writer_no << ID_BITS) + 1  # id of self.rows[0]
        self.part_lo = self.next_id
        self.flush_at = time.monotonic() + self.flush_interval

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        try:
            self.flush()
        except Exception:
            if exc_type is None:
                raise
            # the error in flight says more than this one
            logger.exception("Could not flush rows into %s", self.table)

    def _reserve_ids(self, count: int) -> int:
        hi = self.next_id + count
        if self.assign_ids and hi - 1 - (self.writer_no << ID_BITS) > MAX_SEQ:
            raise RuntimeError(f"Writer {self.writer_no} ran out of ids")
        return hi

    def extend(self, rows: "Iterable[tuple | pa.RecordBatch]") -> None:
        buf, size, max_bytes = self.rows, self.batch_size, self.max_bytes
        for row in rows:
            if type(row) is not tuple:
                self.append_arrow(row)
                continue
            if self._arrow_batches:
                self._flush_arrow()
            buf.append(row)
            if max_bytes is not None:
                self._buf_bytes += estimate_row_bytes(row)
            if (
                len(buf) >= size
                or (max_bytes is not None and self._buf_bytes >= max_bytes)
                or time.monotonic() >= self.flush_at
            ):
                self.flush()

    def _insert_arrow_batch(self, batch: "pa.RecordBatch") -> None:
        import numpy as np
        import pyarrow as pa

        hi = self._reserve_ids(batch.num_rows)
        columns = list(batch.columns)
        if self.assign_ids:
            columns.append(pa.array(np.arange(self.next_id, hi, dtype=np.int64)))
        out = pa.RecordBatch.from_arrays(columns, names=self.columns)
        self.warehouse.insert_arrow(self.table, out)
        self.next_id = hi

    def _flush_arrow(self) -> None:
        if not self._arrow_batches:
            return
        import pyarrow as pa

        batches = self._arrow_batches
        self._arrow_batches = []
        self._arrow_rows = 0
        self._arrow_bytes = 0
        try:
            if len(batches) == 1:
                to_insert = batches
            else:
                try:
                    combined = (
                        pa.Table.from_batches(batches).combine_chunks().to_batches()
                    )
                    to_insert = combined if len(combined) == 1 else batches
                except (pa.ArrowCapacityError, pa.ArrowInvalid):
                    to_insert = batches
            for b in to_insert:
                self._insert_arrow_batch(b)
        except BaseException:
            # Persist ledger entries for already-inserted prefix parts and drop
            # entries whose rows were in the failed batch so committed rows are
            # never orphaned without a ledger entry and failed rows are never
            # marked committed.
            if self.ledger:
                committed = [r for r in self.ledger if r[3] < self.next_id]
                self.ledger = []
                if committed and self.parts is not None:
                    try:
                        self.warehouse.insert_block(
                            self.table, self.columns, [], self.parts, committed
                        )
                    except Exception:
                        logger.exception(
                            "Could not persist committed ledger rows into %s",
                            self.parts,
                        )
            self.part_lo = self.next_id
            raise
        self.flush_at = time.monotonic() + self.flush_interval

    def append_arrow(self, batch: "pa.RecordBatch") -> None:
        """Append stored Arrow columns, assigning ids without Python row objects.
        Source constants, when present, are already columns in the batch.

        Small batches with matching schemas are coalesced up to ``batch_size``
        rows or ``max_bytes`` to amortize per-insert warehouse overhead.
        """
        if self.rows:
            self.flush()
        if not batch.num_rows:
            return
        if self._arrow_batches and batch.schema != self._arrow_batches[0].schema:
            self._flush_arrow()
        self._reserve_ids(self._arrow_rows + batch.num_rows)
        self._arrow_batches.append(batch)
        self._arrow_rows += batch.num_rows
        self._arrow_bytes += batch.nbytes
        arrow_max_bytes = (
            min(self.max_bytes, _ARROW_MAX_BYTES)
            if self.max_bytes is not None
            else _ARROW_MAX_BYTES
        )
        if (
            self._arrow_rows >= self.batch_size
            or self._arrow_bytes >= arrow_max_bytes
            or time.monotonic() >= self.flush_at
        ):
            self._flush_arrow()

    def commit(self, part_key: Any) -> None:
        """The part's input is exhausted: its rows, possibly none, are final."""
        hi = self.next_id + len(self.rows) + self._arrow_rows - 1
        if self.parts is not None:
            self.ledger.append((part_key, self.writer_no, self.part_lo, hi))
        self.part_lo = hi + 1
        if len(self.ledger) >= self.batch_size or time.monotonic() >= self.flush_at:
            self.flush()

    def flush(self) -> None:
        self._flush_arrow()
        rows = self.rows
        block: list[tuple] = rows
        if rows and self.assign_ids:
            hi = self._reserve_ids(len(rows))
            # a list, not an iterator: a retry after a lock error re-reads it
            block = list(
                map(tuple.__add__, rows, zip(range(self.next_id, hi), strict=True))
            )
        if rows or self.ledger:
            self.warehouse.insert_block(
                self.table, self.columns, block, self.parts, self.ledger
            )
        self.next_id += len(rows)
        rows.clear()
        self.ledger = []
        self._buf_bytes = 0
        self.flush_at = time.monotonic() + self.flush_interval


__all__ = [
    "ID_BITS",
    "LEDGER_COLUMNS",
    "MAX_ID",
    "MAX_SEQ",
    "MAX_WRITER_NO",
    "Writer",
    "committed_part_keys",
    "estimate_row_bytes",
    "estimate_value_bytes",
    "parts_columns",
    "parts_table_name",
]
