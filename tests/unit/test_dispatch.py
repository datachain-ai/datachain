import os
import queue as queue_mod
import sys
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Full
from threading import Barrier
from unittest.mock import MagicMock

import pytest
import sqlalchemy as sa

import datachain as dc
from datachain.lib.file import File
from datachain.query.batch import DEFAULT_BATCH_SIZE, NoBatching
from datachain.query.dispatch import (
    FINISHED_STATUS,
    STOP_SIGNAL,
    DownloadCallback,
    ProcessedCallback,
    UDFDispatcher,
    UDFWorker,
    WorkerStats,
    get_from_queue,
    get_n_workers_from_arg,
    guided_tasks,
    put_into_queue,
    udf_entrypoint,
    udf_worker_entrypoint,
)
from datachain.query.udf import UdfInfo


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
    "items,workers,max_size",
    [
        (255, 8, 31),
        (1, 4, 1),
        (16, 8, 2),
        (100_000, 4, 10_000),
        (7, 16, 1),
    ],
)
def test_guided_tasks_cover_items_once_and_end_with_single_items(
    items, workers, max_size
):
    tasks = list(guided_tasks(range(items), items, workers, max_size))
    sizes = [len(t) for t in tasks]

    assert [i for t in tasks for i in t] == list(range(items))
    assert max(sizes) <= max_size
    assert sizes == sorted(sizes, reverse=True)
    assert sizes[-min(workers, len(sizes)) :] == [1] * min(workers, len(sizes))


@pytest.mark.parametrize("workers,max_size", [(0, 1), (-1, 1), (1, 0)])
def test_guided_tasks_require_positive_limits(workers, max_size):
    with pytest.raises(ValueError, match="must be positive"):
        list(guided_tasks(range(3), 3, workers, max_size))


@pytest.fixture
def dispatcher(mocker):
    return UDFDispatcher(
        UdfInfo(
            udf_data=b"",
            catalog_init={},
            metastore_clone_params=(object, [], {}),
            warehouse_clone_params=(object, [], {}),
            query=mocker.sentinel.query,
            table=mocker.sentinel.table,
            udf_fields=[],
            batching=NoBatching(),
            processes=True,
            is_generator=False,
            cache=False,
            rows_total=8,
            batch_size=None,
        )
    )


@pytest.mark.parametrize(
    "requested,rows,workers",
    [
        (True, 8, 8),
        (True, 2, 2),
        (8, 2, 2),
        (8, 1, 1),
        (8, 0, 1),
        (False, 8, 1),
        (16, 32, 16),
    ],
)
@pytest.mark.parametrize("fail", [False, True])
def test_dispatch_preserves_parent_environment(
    dispatcher, monkeypatch, mocker, requested, rows, workers, fail
):
    dispatcher.processes = requested
    dispatcher.rows_total = rows
    monkeypatch.setattr("datachain.query.dispatch.usable_cpu_count", lambda: 8)
    monkeypatch.setattr("datachain.utils.usable_cpu_count", lambda: 8)
    monkeypatch.setenv("OMP_NUM_THREADS", "1000")
    monkeypatch.delenv("DATACHAIN_WORKER_THREADS", raising=False)
    before = dict(os.environ)

    def run(*args):
        assert dict(os.environ) == before
        if workers > 1:
            assert args[0] == workers
        if fail:
            raise RuntimeError("UDF failed")

    selected = "run_udf_single" if workers == 1 else "run_udf_parallel"
    other = "run_udf_parallel" if workers == 1 else "run_udf_single"
    execution = mocker.patch.object(dispatcher, selected, side_effect=run)
    mocker.patch.object(dispatcher, other, side_effect=AssertionError)

    if fail:
        with pytest.raises(RuntimeError, match="UDF failed"):
            dispatcher.run_udf([])
    else:
        dispatcher.run_udf([])

    execution.assert_called_once()
    assert dict(os.environ) == before


@pytest.mark.parametrize("fail", [False, True])
def test_worker_sets_cpu_share_before_loading_udf(
    dispatcher, monkeypatch, mocker, fail
):
    monkeypatch.setattr("datachain.utils.usable_cpu_count", lambda: 8)
    monkeypatch.setenv("OMP_NUM_THREADS", "1000")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    monkeypatch.delenv("DATACHAIN_WORKER_THREADS", raising=False)
    before = dict(os.environ)
    worker = mocker.Mock()

    seen_indices: list[int] = []

    def create(worker_index: int = 0):
        seen_indices.append(worker_index)
        assert os.environ["DATACHAIN_WORKER_THREADS"] == "2"
        assert os.environ["OMP_NUM_THREADS"] == "2"
        assert os.environ["MKL_NUM_THREADS"] == "1"
        if fail:
            raise RuntimeError("UDF failed to load")
        return worker

    mocker.patch.object(dispatcher, "_create_worker", side_effect=create)
    if fail:
        with pytest.raises(RuntimeError, match="UDF failed to load"):
            dispatcher._run_worker(3, 4)
    else:
        dispatcher._run_worker(4)
        dispatcher._run_worker(3, 4)
        assert worker.run.call_count == 2
        assert seen_indices == [0, 3]
    assert dict(os.environ) == before


def test_overlapping_in_process_dispatch_does_not_change_thread_limits(
    dispatcher, monkeypatch, mocker
):
    dispatcher.processes = False
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    monkeypatch.delenv("DATACHAIN_WORKER_THREADS", raising=False)
    barrier = Barrier(2)

    def run(*_args):
        barrier.wait(timeout=2)
        assert os.environ["OMP_NUM_THREADS"] == "7"
        assert "DATACHAIN_WORKER_THREADS" not in os.environ

    mocker.patch.object(dispatcher, "run_udf_single", side_effect=run)
    mocker.patch(
        "datachain.query.dispatch.worker_thread_limits", side_effect=AssertionError
    )
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(dispatcher.run_udf, []) for _ in range(2)]
        for future in futures:
            future.result(timeout=3)


def test_studio_entrypoint_budgets_single_worker(dispatcher, monkeypatch, mocker):
    dispatcher.processes = False
    monkeypatch.setattr("datachain.utils.usable_cpu_count", lambda: 8)
    monkeypatch.setenv("OMP_NUM_THREADS", "1000")
    monkeypatch.delenv("DATACHAIN_WORKER_THREADS", raising=False)
    before = dict(os.environ)

    def run(*_args):
        assert os.environ["OMP_NUM_THREADS"] == "8"
        assert os.environ["DATACHAIN_WORKER_THREADS"] == "8"

    execute = mocker.patch.object(dispatcher, "run_udf_single", side_effect=run)
    distributor = mocker.Mock()
    distributor.run_udf.side_effect = lambda: dispatcher.run_udf([]) or 0
    mocker.patch(
        "datachain.query.dispatch.get_udf_distributor_class", return_value=distributor
    )
    assert udf_worker_entrypoint() == 0
    execute.assert_called_once()
    assert dict(os.environ) == before


def test_worker_start_failure_cleans_up_and_restores_environment(
    dispatcher, mocker, monkeypatch
):
    monkeypatch.setattr("datachain.query.dispatch.usable_cpu_count", lambda: 2)
    monkeypatch.setattr("datachain.utils.usable_cpu_count", lambda: 2)
    monkeypatch.setenv("OMP_NUM_THREADS", "1000")
    before = dict(os.environ)
    first, second = mocker.Mock(), mocker.Mock()
    first.is_alive.side_effect = [True, False]
    second.is_alive.return_value = False

    def start():
        assert os.environ["OMP_NUM_THREADS"] == "1"
        assert os.environ["DATACHAIN_WORKER_THREADS"] == "1"

    first.start.side_effect = start
    second.start.side_effect = OSError("worker could not start")
    mocker.patch.object(dispatcher.ctx, "Process", side_effect=[first, second])

    with pytest.raises(OSError, match="worker could not start"):
        dispatcher.run_udf([])

    first.terminate.assert_called_once()
    for queue in (dispatcher.task_queue, dispatcher.done_queue):
        with pytest.raises(ValueError, match="closed"):
            queue.put_nowait(1)
    assert dict(os.environ) == before


@pytest.mark.parametrize("units", [0, 1, 2, 12])
def test_batched_workers_share_cpus_between_actual_work_units(
    dispatcher, mocker, monkeypatch, units
):
    dispatcher.is_batching = True
    dispatcher.rows_total = 2000
    monkeypatch.setattr("datachain.query.dispatch.usable_cpu_count", lambda: 8)
    monkeypatch.setattr("datachain.utils.usable_cpu_count", lambda: 8)
    monkeypatch.delenv("DATACHAIN_WORKER_THREADS", raising=False)
    batches = [list(range(i * 100, (i + 1) * 100)) for i in range(units)]
    workers = max(1, min(units, 8))

    def run(*args):
        if workers > 1:
            assert args[0] == workers
        inputs = args[1] if workers > 1 else args[0]
        assert list(inputs) == batches
        assert "DATACHAIN_WORKER_THREADS" not in os.environ

    selected = "run_udf_single" if workers == 1 else "run_udf_parallel"
    other = "run_udf_parallel" if workers == 1 else "run_udf_single"
    execution = mocker.patch.object(dispatcher, selected, side_effect=run)
    mocker.patch.object(dispatcher, other, side_effect=AssertionError)
    dispatcher.run_udf(iter(batches))
    execution.assert_called_once()


@pytest.mark.parametrize(
    "cpus,requested,expected", [(8, None, 8), (1, None, 1), (8, 12, 12)]
)
def test_worker_count_respects_cpu_quota_and_explicit_override(
    monkeypatch, cpus, requested, expected
):
    monkeypatch.setattr("datachain.query.dispatch.usable_cpu_count", lambda: cpus)

    assert get_n_workers_from_arg(requested) == expected


@pytest.mark.parametrize("sizes", [[100] * 100, [1, 1, 1, 1000]])
def test_batched_udf_groups_tasks_without_splitting_work_units(
    dispatcher, mocker, sizes
):
    dispatcher.is_batching = True
    dispatcher.rows_total = sum(sizes)
    batches = [list(range(i * 1000, i * 1000 + size)) for i, size in enumerate(sizes)]
    task_queue, done_queue = mocker.Mock(), mocker.Mock()
    done_queue.get_nowait.side_effect = [{"status": FINISHED_STATUS}] * 4
    mocker.patch.object(dispatcher.ctx, "Queue", side_effect=[task_queue, done_queue])
    mocker.patch.object(dispatcher.ctx, "Process")
    mocker.patch.object(dispatcher, "_shutdown_workers")

    dispatcher.run_udf_parallel(4, batches, None, None, None)

    queued = [
        call.args[0]
        for call in task_queue.put_nowait.call_args_list
        if call.args[0] != STOP_SIGNAL
    ]
    assert [batch for task in queued for batch in task] == batches
    assert queued[:4] == [(batch,) for batch in batches[:4]]
    if len(batches) > 4:
        assert 4 < len(queued) <= 4 * 4
    else:
        assert len(queued) == 4


@pytest.mark.parametrize(
    "rows,estimate,workers,max_size",
    [(100_000, 0, 8, 10_000), (100_000, 1000, 8, 10_000), (10, 3, 2, 5)],
)
def test_guided_tasks_keep_query_count_bounded_with_an_underestimate(
    rows, estimate, workers, max_size
):
    tasks = list(guided_tasks(range(rows), estimate, workers, max_size))
    assert [item for task in tasks for item in task] == list(range(rows))
    assert len(tasks) <= 4 * workers + -(-rows // max_size)
    assert max(map(len, tasks)) <= max_size


@pytest.mark.parametrize("workers", [16, 50])
def test_guided_tasks_bound_warehouse_selects(warehouse, mocker, workers):
    table = sa.select(sa.literal(7).label("sys__id")).subquery()
    query = sa.select(table.c.sys__id)
    execute = mocker.spy(warehouse.db, "execute")
    tasks = guided_tasks(range(25_000), 25_000, workers, DEFAULT_BATCH_SIZE)

    rows = [
        row
        for ids in tasks
        for row in warehouse.dataset_rows_select_from_ids(query, ids, False)
    ]

    assert rows == [(7,)]
    assert workers <= execute.call_count <= 4 * workers


def test_guided_tasks_group_uniform_batches_from_the_start():
    batches = [range(i, i + 32) for i in range(0, 16_000, 32)]
    tasks = list(
        guided_tasks(iter(batches), 16_000, 16, DEFAULT_BATCH_SIZE, weight=len)
    )

    assert len(tasks[0]) > 1
    assert len(tasks) <= 4 * 16
    assert [batch for task in tasks for batch in task] == batches


@pytest.mark.parametrize("estimate", [0, 20_000])
def test_small_partitions_do_not_require_a_query_per_partition(estimate):
    partitions = [list(range(i, i + 2)) for i in range(0, 20_000, 2)]
    tasks = list(guided_tasks(partitions, estimate, 4, 10_000, weight=len))
    assert [partition for task in tasks for partition in task] == partitions
    assert 4 < len(tasks) < 200
    assert max(sum(map(len, task)) for task in tasks) <= 10_000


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


def test_skewed_partitions_do_not_pack_all_small_partitions_with_huge_tail():
    partitions = [[i] * 10 for i in range(20)] + [list(range(10_000))]
    tasks = list(guided_tasks(partitions[4:], 10_160, 4, 10_000, weight=len))
    assert [p for task in tasks for p in task] == partitions[4:]
    # The trailing 10,000-row partition stays in its own task, and the 16 small
    # partitions are spread across multiple tasks rather than lumped into one.
    assert tasks[-1] == (partitions[-1],)
    assert len(tasks) >= 8


def test_parallel_dispatch_buffers_without_draining_entire_input_iterator(
    dispatcher, mocker
):
    dispatcher.rows_total = 100_000
    pulled = 0

    def pages():
        nonlocal pulled
        for i in range(10):
            pulled += 1
            yield list(range(i * 10_000, (i + 1) * 10_000))

    task_queue, done_queue = mocker.Mock(), mocker.Mock()
    done_queue.get_nowait.side_effect = [{"status": FINISHED_STATUS}] * 4
    mocker.patch.object(dispatcher.ctx, "Queue", side_effect=[task_queue, done_queue])
    mocker.patch.object(dispatcher.ctx, "Process")
    mocker.patch.object(dispatcher, "_shutdown_workers")

    dispatcher.run_udf_parallel(4, pages(), None, None, None)

    assert pulled < 10


def test_run_udf_batched_sequence_caps_workers_and_computes_rows_total(
    dispatcher, mocker
):
    dispatcher.is_batching = True
    dispatcher.processes = 4
    run_parallel = mocker.patch.object(dispatcher, "run_udf_parallel")
    batches = [[1, 2, 3], [4, 5]]
    dispatcher.run_udf(batches)
    assert dispatcher.rows_total == 5
    run_parallel.assert_called_once()
    assert run_parallel.call_args.args[0] == 2


@pytest.mark.parametrize(
    "streaming,estimate,remaining",
    [(False, 20, 80), (True, 20, 0), (True, 3999, 0)],
    ids=["batch-count", "streamed-batch-count", "row-underestimate"],
)
def test_run_udf_parallel_uses_remaining_rows(
    dispatcher, mocker, streaming, estimate, remaining
):
    dispatcher.is_batching = True
    batches = [range(1000)] * 4 + [range(5)] * 16
    dispatcher.rows_total = estimate
    schedule = mocker.patch("datachain.query.dispatch.guided_tasks", wraps=guided_tasks)
    task_queue, done_queue = mocker.Mock(), mocker.Mock()
    done_queue.get_nowait.side_effect = [{"status": FINISHED_STATUS}] * 4
    mocker.patch.object(dispatcher.ctx, "Queue", side_effect=[task_queue, done_queue])
    mocker.patch.object(dispatcher.ctx, "Process")
    mocker.patch.object(dispatcher, "_shutdown_workers")
    dispatcher.run_udf_parallel(4, iter(batches) if streaming else batches)
    queued = [
        call.args[0]
        for call in task_queue.put_nowait.call_args_list
        if call.args[0] != STOP_SIGNAL
    ]
    assert [batch for task in queued for batch in task] == batches
    assert schedule.call_args.args[1] == remaining
    assert [len(task) for task in queued[-4:]] == [1] * 4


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
    files = []
    for name in ("a", "b"):  # one row would run in process
        (tmp_path / name).write_bytes(b"data")
        files.append(File(source=tmp_path.as_uri(), path=name, size=4))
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
