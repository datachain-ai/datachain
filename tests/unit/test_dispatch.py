import contextlib
import functools
import http.server
import os
import queue as queue_mod
import sys
import threading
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
    udf_entrypoint,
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


@pytest.mark.parametrize("injected", [False, True])
def test_udf_entrypoint_restores_only_injected_safe_path(monkeypatch, mocker, injected):
    monkeypatch.setenv("PYTHONSAFEPATH", "1")
    if injected:
        monkeypatch.setenv("_DATACHAIN_UDF_SAFE_PATH", "1")
    else:
        monkeypatch.delenv("_DATACHAIN_UDF_SAFE_PATH", raising=False)
    mocker.patch("datachain.query.dispatch.load", side_effect=RuntimeError("stop"))
    with pytest.raises(RuntimeError, match="stop"):
        udf_entrypoint()
    assert ("PYTHONSAFEPATH" in os.environ) is not injected
    assert "_DATACHAIN_UDF_SAFE_PATH" not in os.environ


@contextlib.contextmanager
def _serve_dir(directory):
    class _QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

    handler = functools.partial(_QuietHandler, directory=str(directory))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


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
    test_session_tmpfile, tmp_path, monkeypatch, parallel
):
    # One usable CPU sends parallel=True to UDFDispatcher.run_udf_single().
    monkeypatch.setenv("PYTHON_CPU_COUNT", "1")
    for name in ("a", "b"):  # one row would run in process
        (tmp_path / name).write_bytes(b"data")
    cache = test_session_tmpfile.catalog.cache
    assert cache.tmp_dir is not None
    before_tmp = set(os.listdir(cache.tmp_dir))

    with _serve_dir(tmp_path) as base_url:
        files = [File(source=base_url, path=name, size=4) for name in ("a", "b")]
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
    assert set(os.listdir(cache.tmp_dir)) == before_tmp


@pytest.mark.xdist_group(name="tmpfile")
@pytest.mark.parametrize("parallel", [None, 2], ids=["in-process", "parallel"])
def test_local_files_skip_temporary_prefetch_cache_in_dispatch(
    test_session_tmpfile, tmp_path, parallel
):
    files = []
    for name in ("a", "b", "c", "d"):
        (tmp_path / name).write_bytes(b"data")
        files.append(File(source=tmp_path.as_uri(), path=name, size=4))
    cache = test_session_tmpfile.catalog.cache
    assert cache.tmp_dir is not None
    before_tmp = set(os.listdir(cache.tmp_dir))

    paths = (
        dc.read_values(file=files, session=test_session_tmpfile)
        .settings(prefetch=1, cache=False, parallel=parallel)
        .map(path=lambda file: file.get_local_path() or "", output=str)
        .to_values("path")
    )

    assert paths == [""] * len(files)
    assert set(os.listdir(cache.tmp_dir)) == before_tmp


@pytest.mark.xdist_group(name="tmpfile")
def test_parallel_worker_crash_cleans_up_temp_prefetch_dir(
    test_session_tmpfile, tmp_path
):
    for i in range(4):
        (tmp_path / f"f{i}").write_bytes(b"payload" * 100)
    cache = test_session_tmpfile.catalog.cache
    assert cache.tmp_dir is not None
    before_tmp = set(os.listdir(cache.tmp_dir))

    def crash_after_prefetch(file: File) -> str:
        local_path = file.get_local_path()
        assert local_path and os.path.exists(local_path)
        (tmp_path / f"prefetched.{os.getpid()}.marker").write_text(local_path)
        # Abruptly terminate the worker so its `finally` cleanup cannot run.
        os._exit(1)

    with _serve_dir(tmp_path) as base_url:
        files = [File(source=base_url, path=f"f{i}", size=700) for i in range(4)]
        with pytest.raises(RuntimeError, match="UDF Execution Failed! Exit code: 1"):
            (
                dc.read_values(file=files, session=test_session_tmpfile)
                .settings(prefetch=1, cache=False, parallel=2)
                .map(out=crash_after_prefetch, output=str)
                .to_values("out")
            )

    markers = list(tmp_path.glob("prefetched.*.marker"))
    assert markers
    for marker in markers:
        prefetched_path = marker.read_text()
        assert prefetched_path
        assert not os.path.exists(prefetched_path)
    assert set(os.listdir(cache.tmp_dir)) == before_tmp
