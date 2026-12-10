import contextlib
import os
import threading
import traceback
from collections.abc import Callable, Iterable, Iterator, Sequence
from itertools import chain, islice
from queue import Empty
from sys import stdin
from time import monotonic, sleep
from typing import TYPE_CHECKING, Any, Literal

import multiprocess
from cloudpickle import load, loads
from fsspec import Callback
from fsspec.callbacks import DEFAULT_CALLBACK
from multiprocess.context import Process
from multiprocess.queues import Queue as MultiprocessQueue

from datachain.catalog import Catalog
from datachain.catalog.catalog import clone_catalog_with_cache
from datachain.catalog.loader import DISTRIBUTED_IMPORT_PATH, get_udf_distributor_class
from datachain.lib.model_store import ModelStore
from datachain.lib.udf import UdfRunError, _get_cache
from datachain.query.batch import DEFAULT_BATCH_SIZE, Batch
from datachain.query.dataset import (
    get_download_callback,
    get_generated_callback,
    get_processed_callback,
    process_udf_outputs,
)
from datachain.query.queue import get_from_queue, put_into_queue
from datachain.query.udf import UdfInfo
from datachain.utils import (
    batched,
    flatten,
    safe_closing,
    usable_cpu_count,
    worker_thread_env,
    worker_thread_limits,
)

if TYPE_CHECKING:
    from sqlalchemy import Select, Table

    from datachain.data_storage import AbstractMetastore, AbstractWarehouse
    from datachain.lib.udf import UDFAdapter
    from datachain.query.batch import RowsOutput

STOP_SIGNAL = "STOP"
OK_STATUS = "OK"
FINISHED_STATUS = "FINISHED"
FAILED_STATUS = "FAILED"
NOTIFY_STATUS = "NOTIFY"
STATS_INTERVAL_SEC = 3.0


def get_n_workers_from_arg(n_workers: int | None = None) -> int:
    if not n_workers:
        return usable_cpu_count()
    if n_workers < 1:
        raise RuntimeError("Must use at least one worker for parallel UDF execution!")
    return n_workers


def _guided_chunks(
    items: Iterable[Any], total: int, n_workers: int, max_size: int
) -> Iterator[tuple[Any, ...]]:
    it = iter(items)
    remaining = max(0, total - n_workers)
    # Two bulk tasks per worker suffice unless the warehouse row limit binds.
    minimum = -(-remaining // (2 * n_workers))
    while remaining:
        size = min(remaining, max_size, max(minimum, -(-remaining // n_workers)))
        task = tuple(islice(it, size))
        if not task:
            return
        yield task
        remaining -= len(task)
    for item in islice(it, n_workers):
        yield (item,)
    yield from batched(it, max_size)


def _weighted_windows(
    items: Iterable[Any], weight: Callable[[Any], int], max_size: int
) -> Iterator[tuple[list[Any], int]]:
    window: list[Any] = []
    rows = 0
    for item in items:
        count = max(1, weight(item))
        if window and rows + count > max_size:
            yield window, rows
            window, rows = [], 0
        window.append(item)
        rows += count
    if window:
        yield window, rows


def guided_tasks(
    items: Iterable[Any],
    total: int,
    n_workers: int,
    max_size: int,
    weight: Callable[[Any], int] | None = None,
) -> Iterator[tuple[Any, ...]]:
    """Group early work to amortize queries and leave small tasks at the tail.

    Weighted items stay intact, even when one exceeds max_size.
    """
    if n_workers < 1 or max_size < 1:
        raise ValueError("n_workers and max_size must be positive")
    if weight is None:
        yield from _guided_chunks(items, total, n_workers, max_size)
        return

    # Divide workers among query-sized windows, then balance the batches in each.
    workers_left = n_workers
    workers_per_window = -(-(max_size * n_workers) // max(1, total))
    for window, rows in _weighted_windows(items, weight, max_size):
        workers = min(workers_left, workers_per_window, len(window))
        workers_left -= workers
        if workers <= 1:
            yield tuple(window)
            continue
        row_limit = max(1, -(-rows // workers))
        for task in _guided_chunks(window, len(window), workers, max_size):
            for chunk, _ in _weighted_windows(task, weight, row_limit):
                yield tuple(chunk)


@worker_thread_limits(1)
def udf_entrypoint() -> int:
    """Run a UDF in its own process, which sets native thread limits even for one
    worker."""
    if os.environ.pop("_DATACHAIN_UDF_SAFE_PATH", None):
        os.environ.pop("PYTHONSAFEPATH", None)
    # Load UDF info from stdin
    udf_info: UdfInfo = load(stdin.buffer)

    query = udf_info["query"]
    if "sys__id" not in query.selected_columns:
        raise RuntimeError("sys__id column is required in UDF query")

    batching = udf_info["batching"]
    is_generator = udf_info["is_generator"]

    download_cb = get_download_callback()
    processed_cb = get_processed_callback()
    generated_cb = get_generated_callback(is_generator)

    wh_cls, wh_args, wh_kwargs = udf_info["warehouse_clone_params"]
    warehouse: AbstractWarehouse = wh_cls(*wh_args, **wh_kwargs)

    with contextlib.closing(
        batching(
            warehouse.dataset_select_paginated,
            query,
            id_col=query.selected_columns.sys__id,
        )
    ) as udf_inputs:
        try:
            UDFDispatcher(udf_info).run_udf(
                udf_inputs,
                download_cb=download_cb,
                processed_cb=processed_cb,
                generated_cb=generated_cb,
            )
        finally:
            download_cb.close()
            processed_cb.close()
            generated_cb.close()

    return 0


@worker_thread_limits(1)
def udf_worker_entrypoint() -> int:
    if not (udf_distributor_class := get_udf_distributor_class()):
        raise RuntimeError(
            f"{DISTRIBUTED_IMPORT_PATH} import path is required "
            "for distributed UDF processing."
        )

    return udf_distributor_class.run_udf()


class UDFDispatcher:
    _catalog: Catalog | None = None
    task_queue: MultiprocessQueue | None = None
    done_queue: MultiprocessQueue | None = None

    def __init__(self, udf_info: UdfInfo, buffer_size: int = DEFAULT_BATCH_SIZE):
        self.udf_data = udf_info["udf_data"]
        self.catalog_init_params = udf_info["catalog_init"]
        self.metastore_clone_params = udf_info["metastore_clone_params"]
        self.warehouse_clone_params = udf_info["warehouse_clone_params"]
        self.query = udf_info["query"]
        self.table = udf_info["table"]
        self.udf_fields = udf_info["udf_fields"]
        self.cache = udf_info["cache"]
        self.is_generator = udf_info["is_generator"]
        self.batching = udf_info["batching"]
        self.is_batching = self.batching.is_batching
        self.processes = udf_info["processes"]
        self.rows_total = udf_info["rows_total"]
        self.batch_size = udf_info["batch_size"]
        self.parts = udf_info.get("parts")
        self.buffer_size = buffer_size
        self.task_queue = None
        self.done_queue = None
        self.ctx = multiprocess.get_context("spawn")

    @property
    def catalog(self) -> "Catalog":
        if not self._catalog:
            ms_cls, ms_args, ms_kwargs = self.metastore_clone_params
            metastore: AbstractMetastore = ms_cls(*ms_args, **ms_kwargs)
            ws_cls, ws_args, ws_kwargs = self.warehouse_clone_params
            warehouse: AbstractWarehouse = ws_cls(*ws_args, **ws_kwargs)
            self._catalog = Catalog(metastore, warehouse, **self.catalog_init_params)
        return self._catalog

    def _create_worker(self, worker_index: int = 0) -> "UDFWorker":
        udf: UDFAdapter = loads(self.udf_data)
        # Ensure all registered DataModels have rebuilt schemas in worker processes.
        ModelStore.rebuild_all()
        return UDFWorker(
            self.catalog,
            udf,
            self.task_queue,
            self.done_queue,
            self.query,
            self.table,
            self.cache,
            self.is_batching,
            self.batch_size,
            self.udf_fields,
            self._writer_no(worker_index),
            self.parts,
        )

    def _run_worker(
        self, worker_index_or_n_workers: int, n_workers: int | None = None
    ) -> None:
        if n_workers is None:
            worker_index, n_workers = 0, worker_index_or_n_workers
        else:
            worker_index = worker_index_or_n_workers
        try:
            # This process owns its native pools. Set limits before loading the UDF;
            # the dispatcher must not change the calling process's global state.
            with worker_thread_limits(n_workers):
                worker = self._create_worker(worker_index)
                worker.run()
        except (Exception, KeyboardInterrupt) as e:
            if self.done_queue:
                # We put the exception into the done queue so the main process
                # can handle it appropriately. We include the stacktrace to propagate
                # it to the main process and show it to the user.
                put_into_queue(
                    self.done_queue,
                    {
                        "status": FAILED_STATUS,
                        "exception": e,
                        "stacktrace": traceback.format_exc(),
                    },
                )
            if isinstance(e, KeyboardInterrupt):
                return
            raise

    def run_udf(
        self,
        input_rows: Iterable["RowsOutput"],
        download_cb: Callback = DEFAULT_CALLBACK,
        processed_cb: Callback = DEFAULT_CALLBACK,
        generated_cb: Callback = DEFAULT_CALLBACK,
    ) -> None:
        n_workers = self.processes
        if n_workers is True:
            n_workers = None  # Use default number of CPUs (cores)
        elif not n_workers or n_workers < 1:
            n_workers = 1  # Single-threaded (on this worker)
        n_workers = get_n_workers_from_arg(n_workers)
        if self.is_batching:
            if isinstance(input_rows, Sequence):
                self.rows_total = sum(map(len, input_rows))
                n_workers = max(1, min(n_workers, len(input_rows)))
            else:
                input_rows = iter(input_rows)
                first = tuple(islice(input_rows, n_workers))
                n_workers = max(1, len(first))
                input_rows = chain(first, input_rows)
                del first
        else:
            n_workers = max(1, min(n_workers, self.rows_total))

        if n_workers == 1:
            self.run_udf_single(input_rows, download_cb, processed_cb, generated_cb)
        else:
            if self.buffer_size < n_workers:
                raise RuntimeError(
                    "Parallel run error: buffer size is smaller than "
                    f"number of workers: {self.buffer_size} < {n_workers}"
                )

            self.run_udf_parallel(
                n_workers, input_rows, download_cb, processed_cb, generated_cb
            )

    def run_udf_single(
        self,
        input_rows: Iterable["RowsOutput"],
        download_cb: Callback = DEFAULT_CALLBACK,
        processed_cb: Callback = DEFAULT_CALLBACK,
        generated_cb: Callback = DEFAULT_CALLBACK,
    ) -> None:
        udf: UDFAdapter = loads(self.udf_data)
        # Rebuild schemas in single process too for consistency (cheap, idempotent).
        ModelStore.rebuild_all()

        if not self.is_batching:
            input_rows = flatten(input_rows)

        def get_inputs() -> Iterable["RowsOutput"]:
            warehouse = self.catalog.warehouse.clone()
            for ids in batched(input_rows, self.input_batch_size(1)):
                yield from warehouse.dataset_rows_select_from_ids(
                    self.query, ids, self.is_batching
                )

        prefetch = udf.prefetch
        with _get_cache(self.catalog.cache, prefetch, use_cache=self.cache) as _cache:
            catalog = clone_catalog_with_cache(self.catalog, _cache)
            udf_results = udf.run(
                self.udf_fields,
                get_inputs(),
                catalog,
                self.cache,
                download_cb=download_cb,
                processed_cb=processed_cb,
            )
            with safe_closing(udf_results):
                process_udf_outputs(
                    self.catalog.warehouse.clone(),
                    self.table,
                    udf_results,
                    udf,
                    cb=generated_cb,
                    batch_size=self.batch_size,
                    writer_no=self._writer_no(0),
                    parts=self.parts,
                )

    def _writer_no(self, worker_index: int) -> int | None:
        """A table with a ledger is written under writer numbers claimed from
        it (None); a table without one is written once, by these workers."""
        return None if self.parts is not None else worker_index

    def input_batch_size(self, n_workers: int) -> int:
        rows_per_task = min(self.rows_total // n_workers, DEFAULT_BATCH_SIZE)
        batch_size = self.batching.count if isinstance(self.batching, Batch) else 1
        return max(1, rows_per_task // batch_size)

    def run_udf_parallel(  # noqa: C901, PLR0912, PLR0915
        self,
        n_workers: int,
        input_rows: Iterable["RowsOutput"],
        download_cb: Callback = DEFAULT_CALLBACK,
        processed_cb: Callback = DEFAULT_CALLBACK,
        generated_cb: Callback = DEFAULT_CALLBACK,
    ) -> None:
        self.task_queue = self.ctx.Queue()
        self.done_queue = self.ctx.Queue()

        pool = [
            self.ctx.Process(
                name=f"Worker-UDF-{i}", target=self._run_worker, args=(i, n_workers)
            )
            for i in range(n_workers)
        ]
        try:
            env = worker_thread_env(n_workers)
            saved = {name: os.environ.get(name) for name in env}
            try:
                os.environ.update(env)
                for p in pool:
                    p.start()
            finally:
                for name, value in saved.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value

            # Will be set to True when the input is exhausted
            input_finished = False

            if self.is_batching:
                total = (
                    sum(map(len, input_rows))
                    if isinstance(input_rows, Sequence)
                    else self.rows_total
                )
                input_rows = iter(input_rows)
                first = tuple(islice(input_rows, n_workers))
                first_rows = sum(map(len, first))
                remaining = max(0, total - first_rows)
            else:
                input_rows = flatten(input_rows)
                first = ()
                remaining = self.rows_total
            input_tasks = chain(
                ((batch,) for batch in first),
                guided_tasks(
                    input_rows,
                    remaining,
                    n_workers,
                    DEFAULT_BATCH_SIZE,
                    weight=len if self.is_batching else None,
                ),
            )
            del first

            # Stop all workers after the input rows have finished processing
            input_data = chain(input_tasks, [STOP_SIGNAL] * n_workers)

            # Add initial buffer of tasks (up to buffer_size rows)
            buffered_rows = 0
            for i in range(self.buffer_size):
                if i >= n_workers and buffered_rows >= self.buffer_size:
                    break
                try:
                    task = next(input_data)
                except StopIteration:
                    input_finished = True
                    break
                put_into_queue(self.task_queue, task)
                if task is not STOP_SIGNAL:
                    buffered_rows += (
                        sum(map(len, task)) if self.is_batching else len(task)
                    )

            # Process all tasks
            while n_workers > 0:
                while True:
                    try:
                        result = self.done_queue.get_nowait()
                        break
                    except Empty:
                        for p in pool:
                            exitcode = p.exitcode
                            if exitcode not in (None, 0):
                                message = (
                                    f"Worker {p.name} exited unexpectedly with "
                                    f"code {exitcode}"
                                )
                                raise RuntimeError(message) from None
                        sleep(0.01)

                if bytes_downloaded := result.get("bytes_downloaded"):
                    download_cb.relative_update(bytes_downloaded)
                if downloaded := result.get("downloaded"):
                    download_cb.increment_file_count(downloaded)
                if processed := result.get("processed"):
                    processed_cb.relative_update(processed)
                if generated := result.get("generated"):
                    generated_cb.relative_update(generated)

                status = result["status"]
                if status in (OK_STATUS, NOTIFY_STATUS):
                    pass  # Do nothing here
                elif status == FINISHED_STATUS:
                    n_workers -= 1  # Worker finished
                else:  # Failed / error
                    n_workers -= 1
                    if exc := result.get("exception"):
                        if isinstance(exc, KeyboardInterrupt):
                            raise exc
                        raise UdfRunError(exc, stacktrace=result.get("stacktrace"))
                    raise RuntimeError("Internal error: Parallel UDF execution failed")

                if status == OK_STATUS and not input_finished:
                    try:
                        put_into_queue(self.task_queue, next(input_data))
                    except StopIteration:
                        input_finished = True
        finally:
            self._shutdown_workers(pool)

    def _shutdown_workers(self, pool: list[Process]) -> None:
        self._terminate_pool(pool)
        self._drain_queue(self.done_queue)
        self._drain_queue(self.task_queue)
        self._close_queue(self.done_queue)
        self._close_queue(self.task_queue)

    def _terminate_pool(self, pool: list[Process]) -> None:
        for proc in pool:
            if proc.is_alive():
                proc.terminate()

        deadline = monotonic() + 1.0
        for proc in pool:
            if not proc.is_alive():
                continue
            remaining = deadline - monotonic()
            if remaining > 0:
                proc.join(remaining)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=0.2)

    def _drain_queue(self, queue: MultiprocessQueue) -> None:
        while True:
            try:
                queue.get_nowait()
            except Empty:
                return
            except (OSError, ValueError):
                return

    def _close_queue(self, queue: MultiprocessQueue) -> None:
        with contextlib.suppress(OSError, ValueError):
            queue.close()
        with contextlib.suppress(RuntimeError, AssertionError, ValueError):
            queue.join_thread()


class WorkerStats:
    def __init__(self, queue: MultiprocessQueue) -> None:
        self.queue = queue
        self.lock = threading.Lock()
        self.counts: dict[str, int] = {}

    def add(self, name: str, inc: int = 1) -> None:
        with self.lock:
            self.counts[name] = self.counts.get(name, 0) + inc

    def send(self, status: str) -> None:
        with self.lock:
            if status != NOTIFY_STATUS or self.counts:
                put_into_queue(self.queue, {"status": status, **self.counts})
                self.counts = {}

    @contextlib.contextmanager
    def track(self):
        stopped = threading.Event()

        def send_updates():
            while not stopped.wait(STATS_INTERVAL_SEC):
                self.send(NOTIFY_STATUS)

        thread = threading.Thread(target=send_updates, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stopped.set()
            thread.join()
            self.send(NOTIFY_STATUS)


class DownloadCallback(Callback):
    def __init__(self, stats: WorkerStats) -> None:
        self.stats = stats
        super().__init__()

    def relative_update(self, inc: int = 1) -> None:
        self.stats.add("bytes_downloaded", inc)

    def increment_file_count(self, inc: int = 1) -> None:
        self.stats.add("downloaded", inc)


class ProcessedCallback(Callback):
    def __init__(
        self,
        name: Literal["processed", "generated"],
        stats: WorkerStats,
    ) -> None:
        self.name = name
        self.stats = stats
        super().__init__()

    def relative_update(self, inc: int = 1) -> None:
        self.stats.add(self.name, inc)


class UDFWorker:
    def __init__(
        self,
        catalog: "Catalog",
        udf: "UDFAdapter",
        task_queue: MultiprocessQueue,
        done_queue: MultiprocessQueue,
        query: "Select",
        table: "Table",
        cache: bool,
        is_batching: bool,
        batch_size: int | None,
        udf_fields: Sequence[str],
        writer_no: int | None = None,
        parts: "Table | None" = None,
    ) -> None:
        self.catalog = catalog
        self.udf = udf
        self.task_queue = task_queue
        self.done_queue = done_queue
        self.query = query
        self.table = table
        self.cache = cache
        self.is_batching = is_batching
        self.batch_size = batch_size
        self.udf_fields = udf_fields
        self.writer_no = writer_no
        self.parts = parts

        self.stats = WorkerStats(self.done_queue)
        self.download_cb = DownloadCallback(self.stats)
        self.processed_cb = ProcessedCallback("processed", self.stats)
        self.generated_cb = ProcessedCallback("generated", self.stats)

    def run(self) -> None:
        prefetch = self.udf.prefetch
        with (
            self.stats.track(),
            _get_cache(self.catalog.cache, prefetch, use_cache=self.cache) as _cache,
        ):
            catalog = clone_catalog_with_cache(self.catalog, _cache)
            udf_results = self.udf.run(
                self.udf_fields,
                self.get_inputs(),
                catalog,
                self.cache,
                download_cb=self.download_cb,
                processed_cb=self.processed_cb,
            )
            with safe_closing(udf_results):
                process_udf_outputs(
                    catalog.warehouse,
                    self.table,
                    udf_results,
                    self.udf,
                    cb=self.generated_cb,
                    batch_size=self.batch_size,
                    writer_no=self.writer_no,
                    parts=self.parts,
                )
        self.stats.send(FINISHED_STATUS)

    def get_inputs(self) -> Iterable["RowsOutput"]:
        warehouse = self.catalog.warehouse.clone()
        while (batch := get_from_queue(self.task_queue)) != STOP_SIGNAL:
            # OK makes the dispatcher queue the next task
            self.stats.send(OK_STATUS)
            for ids in batched(batch, DEFAULT_BATCH_SIZE):
                yield from warehouse.dataset_rows_select_from_ids(
                    self.query, ids, self.is_batching
                )
