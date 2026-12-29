import os
import queue as queue_mod
import sys
from queue import Empty, Full
from typing import Any
from unittest.mock import MagicMock

import pytest

import datachain as dc
from datachain.lib.file import File
from datachain.query.batch import Batch, NoBatching, Partition
from datachain.query.dispatch import (
    FINISHED_STATUS,
    STOP_SIGNAL,
    UDF_TASKS_PER_PROCESS,
    DownloadCallback,
    ProcessedCallback,
    UDFDispatcher,
    UDFWorker,
    WorkerStats,
    get_from_queue,
    get_n_workers_from_arg,
    put_into_queue,
    round_robin_batched,
)

UDF_INFO: dict[str, Any] = {
    "udf_data": b"",
    "catalog_init": {},
    "metastore_clone_params": None,
    "warehouse_clone_params": None,
    "query": None,
    "table": None,
    "udf_fields": [],
    "cache": False,
    "is_generator": False,
    "batching": NoBatching(),
    "processes": 2,
    "rows_total": 0,
    "batch_size": None,
    "parts": None,
    "read_granule_size": 1,
    "min_task_size": 1,
}


class MockQueue:
    def __init__(self) -> None:
        self.return_empty_once = True
        self.return_full_once = True
        self.put_signal: str | None = None
        self.put_count: int = 0

    def put_nowait(self, task: str) -> None:
        if self.return_full_once:
            self.return_full_once = False
            raise Full
        assert task == STOP_SIGNAL
        self.put_signal = task
        self.put_count += 1

    def get_nowait(self) -> str:
        if self.return_empty_once:
            self.return_empty_once = False
            raise Empty
        return STOP_SIGNAL


def test_get_from_queue():
    mock_queue = MockQueue()

    assert get_from_queue(mock_queue) == STOP_SIGNAL


def test_put_into_queue():
    mock_queue = MockQueue()

    assert put_into_queue(mock_queue, STOP_SIGNAL) is None
    assert mock_queue.put_signal == STOP_SIGNAL


@pytest.mark.parametrize(
    "items,batch_size,batch_count,run_size,expected",
    [
        pytest.param(
            range(12),
            3,
            4,
            1,
            [(0, 4, 8), (1, 5, 9), (2, 6, 10), (3, 7, 11)],
            id="one-window",
        ),
        pytest.param(
            range(16),
            2,
            3,
            1,
            [(0, 3), (1, 4), (2, 5), (6, 9), (7, 10), (8, 11), (12, 15), (13,), (14,)],
            id="each-window-separately",
        ),
        pytest.param(
            range(14),
            3,
            4,
            1,
            [(0, 4, 8), (1, 5, 9), (2, 6, 10), (3, 7, 11), (12,), (13,)],
            id="short-last-window",
        ),
        pytest.param(
            [[1, 2], [3], [4, 5]],
            2,
            2,
            1,
            [([1, 2], [4, 5]), ([3],)],
            id="items-stay-whole",
        ),
        pytest.param(
            range(12),
            4,
            3,
            2,
            [(0, 1, 6, 7), (2, 3, 8, 9), (4, 5, 10, 11)],
            id="runs",
        ),
        pytest.param(
            range(10),
            4,
            2,
            2,
            [(0, 1, 4, 5), (2, 3, 6, 7), (8, 9)],
            id="runs-short-last-window",
        ),
        pytest.param(
            range(6), 2, 3, 2, [(0, 1), (2, 3), (4, 5)], id="run-fills-a-batch"
        ),
    ],
)
def test_round_robin_batched(items, batch_size, batch_count, run_size, expected):
    assert (
        list(round_robin_batched(items, batch_size, batch_count, run_size)) == expected
    )


def test_round_robin_batched_reads_one_batch_at_a_time_when_runs_fill_batches():
    consumed = []

    def items():
        for i in range(100):
            consumed.append(i)
            yield i

    batches = round_robin_batched(items(), 5, 4, 5)

    assert next(batches) == (0, 1, 2, 3, 4)
    assert len(consumed) < 10


@pytest.mark.parametrize(
    "batching,rows_total,read_granule_size,min_task_size,expected",
    [
        pytest.param(NoBatching(), 10, 1, 1, (1, 1), id="fewer-rows-than-tasks"),
        pytest.param(NoBatching(), 1_000_000, 1, 1, (1953, 1), id="rows"),
        pytest.param(
            NoBatching(), 20_000, 8192, 1, (625, 625), id="granule-over-min-tasks"
        ),
        pytest.param(NoBatching(), 400_000, 8192, 1, (8192, 8192), id="one-granule"),
        pytest.param(NoBatching(), 8_000_000, 8192, 1, (8192, 8192), id="capped"),
        pytest.param(Batch(1000), 400_000, 8192, 1, (8, 8), id="batches"),
        pytest.param(
            NoBatching(), 1_000_000, 1, 100, (1900, 100), id="min-task-size-runs"
        ),
        pytest.param(
            NoBatching(),
            1_000_000,
            1,
            10_000,
            (10_000, 10_000),
            id="min-task-size-contiguous",
        ),
        pytest.param(
            NoBatching(),
            1_000_000,
            1,
            50_000,
            (50_000, 50_000),
            id="min-task-size-over-cap",
        ),
        pytest.param(
            NoBatching(), 400_000, 8192, 10_000, (10_000, 10_000), id="min-over-granule"
        ),
        pytest.param(
            Batch(1000), 400_000, 1, 10_000, (10, 10), id="min-task-size-batches"
        ),
        pytest.param(
            Batch(1000), 400_000, 1, 1500, (2, 2), id="min-task-size-rounds-up"
        ),
    ],
)
def test_task_and_run_size(
    batching, rows_total, read_granule_size, min_task_size, expected
):
    dispatcher = UDFDispatcher(
        UDF_INFO
        | {
            "batching": batching,
            "rows_total": rows_total,
            "read_granule_size": read_granule_size,
            "min_task_size": min_task_size,
        }
    )

    assert dispatcher.task_and_run_size(8) == expected


def test_udf_info_without_read_granule_size_deals_contiguous_tasks():
    info = {k: v for k, v in UDF_INFO.items() if k != "read_granule_size"}
    dispatcher = UDFDispatcher(info | {"rows_total": 1_000_000})

    assert dispatcher.task_and_run_size(8) == (10_000, 10_000)


@pytest.mark.parametrize(
    "rows_total,read_granule_size,min_task_size,task_rows",
    [
        pytest.param(1_000_000, 1, 1, 1953, id="default"),
        pytest.param(1_000_000, 1, 1000, 1953, id="min-below-default"),
        pytest.param(1_000_000, 1, 10_000, 10_000, id="min-above-default"),
        pytest.param(20_000, 8192, 1, 625, id="granule-over-min-tasks"),
        pytest.param(1_000_000, 8192, 1, 8192, id="granule"),
    ],
)
def test_partition_task_size(rows_total, read_granule_size, min_task_size, task_rows):
    dispatcher = UDFDispatcher(
        UDF_INFO
        | {
            "batching": Partition(),
            "rows_total": rows_total,
            "read_granule_size": read_granule_size,
            "min_task_size": min_task_size,
        }
    )

    assert dispatcher.task_size(8) == task_rows


def test_udf_info_without_min_task_size_has_no_floor():
    info = {k: v for k, v in UDF_INFO.items() if k != "min_task_size"}
    dispatcher = UDFDispatcher(info | {"rows_total": 1_000_000})

    assert dispatcher.task_and_run_size(8) == (1953, 1)


@pytest.fixture
def dispatch_on_two_processes(monkeypatch):
    def run(udf_info, input_rows):
        tasks = []
        monkeypatch.setattr(
            "datachain.query.dispatch.put_into_queue",
            lambda _queue, task: tasks.append(task),
        )
        done_queue = MagicMock()
        done_queue.get_nowait.side_effect = [{"status": FINISHED_STATUS}] * 2 + [Empty]
        dispatcher = UDFDispatcher(UDF_INFO | udf_info)
        dispatcher.ctx = MagicMock()
        task_queue = MagicMock()
        task_queue.get_nowait.side_effect = Empty
        dispatcher.ctx.Queue.side_effect = [task_queue, done_queue]

        dispatcher.run_udf_parallel(2, input_rows)

        assert tasks[-2:] == [STOP_SIGNAL] * 2
        return tasks[:-2]

    return run


@pytest.mark.parametrize(
    "read_granule_size,rows_per_task,first_tasks",
    [
        pytest.param(1, 2, [(0, 2), (1, 3), (4, 6), (5, 7)], id="rows"),
        pytest.param(4, 4, [(0, 1, 2, 3), (4, 5, 6, 7)], id="granules"),
    ],
)
def test_parallel_dispatch_deals_rows_in_warehouse_granules(
    dispatch_on_two_processes, read_granule_size, rows_per_task, first_tasks
):
    rows_total = 4 * UDF_TASKS_PER_PROCESS

    tasks = dispatch_on_two_processes(
        {"rows_total": rows_total, "read_granule_size": read_granule_size},
        [list(range(rows_total))],
    )

    assert tasks[: len(first_tasks)] == first_tasks
    assert len(tasks) == rows_total // rows_per_task
    assert sorted(i for task in tasks for i in task) == list(range(rows_total))


@pytest.mark.parametrize(
    "partition_sizes,min_task_size,task_rows",
    [
        pytest.param([320] * 4, 1, [320] * 4, id="big-partitions-get-a-task-each"),
        pytest.param(
            [1] * 1285, 1, [10] * 128 + [5], id="small-partitions-share-tasks"
        ),
        pytest.param([1] * 1285, 100, [100] * 12 + [85], id="min-task-size"),
    ],
)
def test_parallel_dispatch_sizes_partition_tasks_by_rows(
    dispatch_on_two_processes, partition_sizes, min_task_size, task_rows
):
    ids = iter(range(sum(partition_sizes)))
    partitions = [[next(ids) for _ in range(size)] for size in partition_sizes]

    tasks = dispatch_on_two_processes(
        {
            "batching": Partition(),
            "rows_total": sum(partition_sizes),
            "min_task_size": min_task_size,
        },
        partitions,
    )

    assert [sum(map(len, task)) for task in tasks] == task_rows
    assert [p for task in tasks for p in task] == partitions


def test_worker_aggregates_progress_until_flushed():
    queue = queue_mod.Queue()
    stats = WorkerStats(queue)
    processed = ProcessedCallback("processed", stats)
    download = DownloadCallback(stats)
    for _ in range(300):
        processed.relative_update(1)
        download.increment_file_count(1)
        download.relative_update(10)
    stats.send(FINISHED_STATUS)
    assert queue.get_nowait() == {
        "status": FINISHED_STATUS,
        "processed": 300,
        "downloaded": 300,
        "bytes_downloaded": 3000,
    }
    assert queue.empty()


def test_worker_reports_pending_progress_without_another_update(monkeypatch):
    monkeypatch.setattr("datachain.query.dispatch.STATS_INTERVAL_SEC", 0.01)
    queue = queue_mod.Queue()
    stats = WorkerStats(queue)
    with stats.track():
        stats.add("processed", 1)
        assert queue.get(timeout=1) == {"status": "NOTIFY", "processed": 1}
    assert queue.empty()


def test_worker_acknowledges_tasks_before_fetching_rows():
    tasks = queue_mod.Queue()
    done = queue_mod.Queue()
    tasks.put([[1], [2]])
    tasks.put(STOP_SIGNAL)
    catalog = MagicMock()
    fetch = catalog.warehouse.clone().dataset_rows_select_from_ids
    fetch.return_value = iter(["first", "second"])
    worker = UDFWorker(
        catalog,
        MagicMock(),
        tasks,
        done,
        MagicMock(),
        MagicMock(),
        cache=False,
        is_batching=False,
        batch_size=None,
        udf_fields=[],
    )
    rows = iter(worker.get_inputs())
    assert next(rows) == "first"
    assert done.get_nowait() == {"status": "OK"}
    assert list(rows) == ["second"]
    assert done.empty()
    fetch.assert_called_once()


def test_worker_flushes_progress_when_processing_fails(monkeypatch):
    catalog = MagicMock()
    done = queue_mod.Queue()
    udf = MagicMock(prefetch=0)
    worker = UDFWorker(
        catalog,
        udf,
        queue_mod.Queue(),
        done,
        MagicMock(),
        MagicMock(),
        cache=False,
        is_batching=False,
        batch_size=None,
        udf_fields=[],
    )

    def fail(*args, **kwargs):
        worker.processed_cb.relative_update(3)
        worker.download_cb.relative_update(1024)
        raise RuntimeError("processing failed")

    monkeypatch.setattr("datachain.query.dispatch.process_udf_outputs", fail)
    with pytest.raises(RuntimeError, match="processing failed"):
        worker.run()
    assert done.get_nowait() == {
        "status": "NOTIFY",
        "processed": 3,
        "bytes_downloaded": 1024,
    }


@pytest.mark.parametrize(
    "cpus,requested,expected", [(8, None, 8), (1, None, 1), (8, 12, 12)]
)
def test_worker_count_respects_cpu_quota_and_explicit_override(
    monkeypatch, cpus, requested, expected
):
    monkeypatch.setattr("datachain.query.dispatch.usable_cpu_count", lambda: cpus)

    assert get_n_workers_from_arg(requested) == expected


@pytest.mark.xdist_group(name="tmpfile")
@pytest.mark.parametrize(
    "parallel",
    [
        None,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                sys.version_info < (3, 13), reason="PYTHON_CPU_COUNT needs 3.13"
            ),
        ),
    ],
    ids=["in-process", "dispatcher-single"],
)
def test_prefetch_downloads_to_a_temporary_cache(
    test_session_tmpfile, tmp_path, http_server, monkeypatch, parallel
):
    # One usable CPU sends parallel=True to UDFDispatcher.run_udf_single().
    monkeypatch.setenv("PYTHON_CPU_COUNT", "1")
    files = []
    for name in ("a", "b"):  # one row would run in process
        (tmp_path / name).write_bytes(b"data")
        files.append(File(source=http_server, path=name, size=4))
    cache = test_session_tmpfile.catalog.cache

    paths = (
        dc.read_values(file=files, session=test_session_tmpfile)
        .settings(prefetch=1, cache=False, parallel=parallel)
        .map(path=lambda file: file.get_local_path() or "", output=str)
        .to_values("path")
    )

    for path, file in zip(paths, files, strict=True):
        assert path
        assert not path.startswith(cache.cache_dir)
        assert not os.path.exists(path)
        assert not cache.contains(file)


def test_batch_input_items_respects_row_and_byte_budgets():
    from datachain.query.dispatch import batch_input_items

    small_rows = [(i, i * 2) for i in range(10)]
    assert list(
        batch_input_items(small_rows, max_rows=4, max_bytes=10_000, is_batching=False)
    ) == [small_rows[:4], small_rows[4:8], small_rows[8:]]

    wide_rows = [(i, [float(i)] * 100) for i in range(5)]
    batches = list(
        batch_input_items(wide_rows, max_rows=100, max_bytes=4000, is_batching=False)
    )
    assert len(batches) >= 3
    assert [r for b in batches for r in b] == wide_rows

    oversized = [(0, [1.0] * 1000)]
    assert list(
        batch_input_items(oversized, max_rows=10, max_bytes=100, is_batching=False)
    ) == [oversized]

    partitions = [[(1, "a"), (2, "a")], [(3, "b")], [(4, "c"), (5, "c")]]
    assert list(
        batch_input_items(partitions, max_rows=3, max_bytes=100_000, is_batching=True)
    ) == [partitions[:2], partitions[2:]]


def test_output_sink_uses_prebuilt_db_free_codec_and_chunks_arrow(warehouse):
    import pickle

    import pyarrow as pa

    from datachain.data_storage.writer import ID_BITS
    from datachain.query.dispatch import OutputSink, _sql_type_key
    from datachain.sql.types import Array, DateTime, Float, Int, String

    cols = [Int(), Array(Float()), DateTime()]
    codec = warehouse.row_codec(cols).for_encode()
    raw = pickle.dumps(codec)
    assert b"datachain.data_storage.sqlite" not in raw
    assert b"datachain.data_storage.metastore.sqlite" not in raw
    assert b"datachain.data_storage.warehouse.duckdb" not in raw

    blocks = []
    arrow_chunks = []
    sink = OutputSink(
        send_block=lambda c, rows, ledger: blocks.append((c, rows, ledger)),
        send_arrow=arrow_chunks.append,
        row_codecs={
            tuple(_sql_type_key(c) for c in cols): codec,
            (_sql_type_key(String()),): warehouse.row_codec([String()]).for_encode(),
        },
        insert_max_bytes=50_000,
    )
    encoded = sink.row_codec(cols).encode((7, [1.5, 2.5], None))
    assert encoded[:2] in ((7, [1.5, 2.5]), (7, "[1.5,2.5]"))

    with sink.writer("tbl", ["x"], writer_no=2, parts=True, batch_size=2) as w:
        w.extend([(10,), (20,), (30,)])
        w.commit(99)
    assert len(blocks) == 2
    assert blocks[0][2] == []
    assert blocks[1][2][0][0] == 99
    assert blocks[1][2][0][1] == 2

    vals = ["a", "b" * 40_000, "c" * 40_000, "d" * 40_000, "e", "f", "g"]
    with sink.writer("tbl", ["s"], writer_no=1, parts=True, batch_size=1) as w:
        w.append_arrow(pa.record_batch([vals], names=["s"]))
        w.commit(42)
    assert len(arrow_chunks) == 1
    all_rows = [
        (sid, val)
        for chunk in arrow_chunks
        for sid, val in zip(
            chunk.column("sys__id").to_pylist(),
            chunk.column("s").to_pylist(),
            strict=True,
        )
    ]
    base = 1 << ID_BITS
    assert all_rows == [(base + i, v) for i, v in enumerate(vals, 1)]


def test_frame_io_strict_framing():
    import io
    import struct

    from datachain.query import coordinator

    # Clean EOF at frame boundary returns None
    assert coordinator._read_frame(io.BytesIO(b"")) is None

    # Truncated header raises EOFError
    with pytest.raises(EOFError, match="Truncated frame"):
        coordinator._read_frame(io.BytesIO(b"\x01\x02"))

    # Truncated body raises EOFError
    with pytest.raises(EOFError, match="Truncated frame"):
        coordinator._read_frame(io.BytesIO(struct.pack("<Q", 10) + b"abc"))


def test_stdin_reader_distinguishes_stop_from_errors(monkeypatch, capsys):
    import io
    import pickle
    import threading

    from datachain.query import coordinator

    exits: list[int] = []
    exited = threading.Event()

    def fake_exit(code: int) -> None:
        exits.append(code)
        exited.set()

    monkeypatch.setattr(os, "_exit", fake_exit)

    # Explicit STOP_SIGNAL + done set -> clean exit, no os._exit
    buf = io.BytesIO()
    coordinator._write_frame(buf, pickle.dumps((coordinator._TASK_MSG, [1, 2])))
    coordinator._write_frame(buf, pickle.dumps((coordinator._ACK_MSG,)))
    coordinator._write_frame(buf, pickle.dumps((STOP_SIGNAL,)))
    buf.seek(0)
    tq: queue_mod.Queue[Any] = queue_mod.Queue()
    cond = threading.Condition()
    ack_count = [0]
    done = threading.Event()
    done.set()
    coordinator._start_stdin_reader(buf, tq, cond, ack_count, done)
    assert tq.get(timeout=5.0) == [1, 2]
    assert tq.get(timeout=5.0) is coordinator._STOP_SENTINEL
    assert ack_count[0] == 1
    assert exits == []

    # Unexpected EOF while worker is still running -> logs & calls os._exit(1)
    exits.clear()
    exited.clear()
    buf = io.BytesIO()
    coordinator._write_frame(buf, pickle.dumps((coordinator._TASK_MSG, [1])))
    buf.seek(0)
    tq2: queue_mod.Queue[Any] = queue_mod.Queue()
    coordinator._start_stdin_reader(
        buf, tq2, threading.Condition(), [0], threading.Event()
    )
    assert exited.wait(timeout=5.0)
    assert exits == [1]
    assert "Unexpected EOF" in capsys.readouterr().err

    # Corrupt pickle payload -> logs & calls os._exit(1)
    exits.clear()
    exited.clear()
    buf = io.BytesIO()
    coordinator._write_frame(buf, b"not-a-valid-pickle")
    buf.seek(0)
    coordinator._start_stdin_reader(
        buf, queue_mod.Queue(), threading.Condition(), [0], threading.Event()
    )
    assert exited.wait(timeout=5.0)
    assert exits == [1]
    assert "stdin reader failed" in capsys.readouterr().err


def test_worker_command_and_env_win32_venv_and_no_env_leak(monkeypatch):
    from datachain.query import dispatch

    monkeypatch.setattr(sys, "platform", "linux")
    cmd, env = dispatch._worker_command_and_env()
    assert env is None
    assert cmd[0] == sys.executable

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "executable", r"C:\venv\Scripts\python.exe")
    monkeypatch.setattr(
        sys, "_base_executable", r"C:\Python312\python.exe", raising=False
    )
    cmd_win, env_win = dispatch._worker_command_and_env()
    assert cmd_win[0] == r"C:\Python312\python.exe"
    assert env_win is not None
    assert env_win["__PYVENV_LAUNCHER__"] == r"C:\venv\Scripts\python.exe"
    assert "DATACHAIN_UDF_WORKER" not in env_win


def test_serialize_worker_msg_preserves_str_and_int_enums():
    import enum
    import pickle

    from datachain.query.dispatch import _serialize_worker_msg

    class Status(enum.IntEnum):
        OK = 7

    class Color(enum.StrEnum):
        RED = "red"

    raw = _serialize_worker_msg(
        ("BLOCK", ["s", "c", "b"], [(Status.OK, Color.RED, True)], [])
    )
    msg = pickle.loads(raw)  # noqa: S301
    row = msg[2][0]
    assert row[0] == 7
    assert row[1] == "red"
    assert row[1].value == "red"
    assert row[2] is True


def test_worker_metastore_raises_clear_datachain_error():
    from datachain.error import DataChainError
    from datachain.query.dispatch import _WorkerMetastore

    ms = _WorkerMetastore(allows_local_storage=True)
    assert ms.allows_local_storage is True
    ms.close_on_exit()
    assert getattr(ms, "__deepcopy__", None) is None

    with pytest.raises(
        DataChainError,
        match="Metastore/dataset operations are not available inside parallel UDF",
    ):
        _ = ms.get_dataset


def test_read_only_worker_warehouse_allows_add_node_type_where_blocks_writes():
    from datachain.error import DataChainError
    from datachain.query.coordinator import _ReadOnlyWorkerWarehouse

    class _FakeROWarehouse:
        def add_node_type_where(self, query, _dr, _type):
            return ("filtered", query)

        def create_table(self):
            raise AssertionError("should be blocked")

    ro_wh = _ReadOnlyWorkerWarehouse()
    ro_wh._real = _FakeROWarehouse()

    assert ro_wh.add_node_type_where("q", None, None) == ("filtered", "q")
    for write_attr in ("add_column", "create_table", "drop_table", "insert_into"):
        with pytest.raises(
            DataChainError,
            match="Write warehouse operations are not available inside parallel UDF",
        ):
            getattr(ro_wh, write_attr)


def test_read_only_worker_warehouse_supports_multi_connection_clone_params():
    from types import SimpleNamespace

    from cloudpickle import loads

    from datachain.error import DataChainError
    from datachain.query.coordinator import (
        _describe_ro_warehouse,
        _ReadOnlyWorkerWarehouse,
    )
    from datachain.utils import filtered_cloudpickle_dumps

    class _FakeMultiConnWarehouse:
        def __init__(self, endpoint: str, *, team_id: str = "") -> None:
            self.endpoint = endpoint
            self.team_id = team_id
            self.db = SimpleNamespace(in_memory=False)
            self.closed = False

        @classmethod
        def init_after_clone(cls, endpoint: str, *, team_id: str = ""):
            return cls(endpoint, team_id=team_id)

        def clone_params(self):
            return (
                type(self).init_after_clone,
                [self.endpoint],
                {"team_id": self.team_id},
            )

        def dataset_rows(self, name: str):
            return (self.endpoint, self.team_id, name)

        def insert_block(self, *_a, **_kw):
            raise AssertionError("writes must stay blocked")

        def close_on_exit(self) -> None:
            self.closed = True

    src_wh = _FakeMultiConnWarehouse("clickhouse://host:8123", team_id="t1")
    spec = _describe_ro_warehouse(src_wh)
    assert spec is not None
    assert spec[0] == "clone_params"

    # In-memory / :memory: warehouses must still return None.
    assert (
        _describe_ro_warehouse(SimpleNamespace(db=SimpleNamespace(in_memory=True)))
        is None
    )
    assert (
        _describe_ro_warehouse(SimpleNamespace(db=SimpleNamespace(db_file=":memory:")))
        is None
    )
    assert (
        _describe_ro_warehouse(
            SimpleNamespace(
                db=SimpleNamespace(in_memory=False, datasets_dir=None),
                clone_params=lambda: (object, [], {}),
            )
        )
        is None
    )

    # Round-trip through the same serializer used for worker base_spec.
    roundtripped = loads(filtered_cloudpickle_dumps(spec))
    ro_wh = _ReadOnlyWorkerWarehouse(roundtripped)
    assert ro_wh._real is None  # Lazy: no connection opened until a read occurs.

    assert ro_wh.dataset_rows("lookup") == ("clickhouse://host:8123", "t1", "lookup")
    real_wh = ro_wh._real
    assert real_wh is not None
    assert real_wh.closed is False

    with pytest.raises(
        DataChainError,
        match="Write warehouse operations are not available inside parallel UDF",
    ):
        ro_wh.insert_block()

    ro_wh.close_on_exit()
    assert real_wh.closed is True
    assert ro_wh._real is None


def test_coordinator_worker_acks_after_yield_and_rejects_early_stop(warehouse):
    from datachain.query import coordinator
    from datachain.query.session import Session
    from datachain.sql.types import Int
    from datachain.utils import filtered_cloudpickle_dumps

    prev_global = Session.GLOBAL_SESSION_CTX
    prev_contexts = list(Session.SESSION_CONTEXTS)

    statuses: list[str] = []

    class FakeOutput:
        @staticmethod
        def to_udf_spec():
            return {"x": Int()}

    class FakeInner:
        udf_kind = "map"
        output = FakeOutput()

    class EarlyStopUDF:
        def __init__(self) -> None:
            self.inner = FakeInner()
            self.output = {"x": Int()}
            self.prefetch = 0

        def run(self, _fields, inputs, *_args, **_kwargs):
            # Take only the first item and stop without exhausting inputs
            next(iter(inputs))
            return iter([])

    tq: queue_mod.Queue[Any] = queue_mod.Queue()
    tq.put([(1, 10), (2, 20)])
    tq.put(coordinator._STOP_SENTINEL)

    stats = WorkerStats(send_fn=lambda status, _counts: statuses.append(status))
    spec = {
        "udf_data": filtered_cloudpickle_dumps(EarlyStopUDF()),
        "catalog_init": {},
        "allows_local_storage": True,
        "row_codecs": {
            (coordinator._sql_type_key(Int()),): warehouse.row_codec(
                [Int()]
            ).for_encode()
        },
        "udf_fields": ["x"],
        "cache": False,
        "batch_size": None,
        "table_name": "tbl",
        "has_parts": False,
    }
    try:
        with pytest.raises(RuntimeError, match="before input stream reached STOP"):
            coordinator._run_coordinator_worker_body(
                spec, 0, tq, stats, lambda _m: None
            )
    finally:
        Session.GLOBAL_SESSION_CTX = prev_global
        Session.SESSION_CONTEXTS[:] = prev_contexts
    assert statuses == []
