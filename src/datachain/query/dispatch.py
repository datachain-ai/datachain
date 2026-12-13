import contextlib
import logging
import os
import threading
import traceback
from collections.abc import Iterable, Iterator, Sequence
from itertools import chain
from queue import Empty
from sys import stdin
from tempfile import mkdtemp
from time import monotonic, sleep
from typing import TYPE_CHECKING, Literal, TypeVar

import multiprocess
from cloudpickle import load, loads
from dvc_objects.fs.utils import remove
from fsspec import Callback
from fsspec.callbacks import DEFAULT_CALLBACK
from multiprocess.context import Process
from multiprocess.queues import Queue as MultiprocessQueue

from datachain.catalog import Catalog
from datachain.catalog.catalog import DataChainDir, clone_catalog_with_cache
from datachain.catalog.loader import DISTRIBUTED_IMPORT_PATH, get_udf_distributor_class
from datachain.lib.model_store import ModelStore
from datachain.lib.udf import UdfRunError, _get_cache
from datachain.query.batch import DEFAULT_BATCH_SIZE, Batch, Partition
from datachain.query.dataset import (
    get_download_callback,
    get_generated_callback,
    get_processed_callback,
    process_udf_outputs,
)
from datachain.query.queue import get_from_queue, put_into_queue
from datachain.query.udf import UdfInfo
from datachain.utils import batched, flatten, safe_closing, usable_cpu_count

if TYPE_CHECKING:
    from sqlalchemy import Select, Table

    from datachain.data_storage import AbstractMetastore, AbstractWarehouse
    from datachain.lib.udf import UDFAdapter
    from datachain.query.batch import RowsOutput

STOP_SIGNAL = "STOP"
OK_STATUS = "OK"
logger = logging.getLogger("datachain")
FINISHED_STATUS = "FINISHED"
FAILED_STATUS = "FAILED"
NOTIFY_STATUS = "NOTIFY"
STATS_INTERVAL_SEC = 3.0
UDF_TASKS_PER_PROCESS = 64
UDF_MIN_TASKS_PER_PROCESS = 4

_T = TypeVar("_T")


def get_n_workers_from_arg(n_workers: int | None = None) -> int:
    if not n_workers:
        return usable_cpu_count()
    if n_workers < 1:
        raise RuntimeError("Must use at least one worker for parallel UDF execution!")
    return n_workers


def udf_entrypoint() -> int:
    """Parallel processing (faster for more CPU-heavy UDFs)."""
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
        self.read_granule_size = udf_info.get("read_granule_size", DEFAULT_BATCH_SIZE)
        self.min_task_size = udf_info.get("min_task_size", 1)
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

    def _create_worker(
        self, worker_index: int = 0, tmp_dir: str | None = None
    ) -> "UDFWorker":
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
            tmp_dir=tmp_dir,
        )

    def _run_worker(self, worker_index: int, tmp_dir: str | None = None) -> None:
        try:
            worker = self._create_worker(worker_index, tmp_dir=tmp_dir)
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

        if n_workers == 1:
            # no need to spawn worker processes if we are running in a single process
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

    @property
    def rows_per_item(self) -> int:
        return self.batching.count if isinstance(self.batching, Batch) else 1

    def input_batch_size(self, n_tasks: int) -> int:
        rows_per_task = min(self.rows_total // n_tasks, DEFAULT_BATCH_SIZE)
        return max(1, rows_per_task // self.rows_per_item)

    @property
    def granule_items(self) -> int:
        return max(1, self.read_granule_size // self.rows_per_item)

    @property
    def min_items(self) -> int:
        return max(1, -(-self.min_task_size // self.rows_per_item))

    def task_size(self, n_workers: int) -> int:
        return max(
            self.input_batch_size(n_workers * UDF_TASKS_PER_PROCESS),
            min(
                self.granule_items,
                self.input_batch_size(n_workers * UDF_MIN_TASKS_PER_PROCESS),
            ),
            self.min_items,
        )

    def task_and_run_size(self, n_workers: int) -> tuple[int, int]:
        task_size = self.task_size(n_workers)
        run_size = min(max(self.granule_items, self.min_items), task_size)
        return task_size - task_size % run_size, run_size

    @contextlib.contextmanager
    def _run_tmp_dir(self) -> Iterator[str | None]:
        base_tmp = DataChainDir(
            cache=self.catalog_init_params.get("cache_dir"),
            tmp=self.catalog_init_params.get("tmp_dir"),
        ).tmp
        if not base_tmp:
            yield None
            return
        os.makedirs(base_tmp, exist_ok=True)
        run_tmp_dir = mkdtemp(prefix="run-", dir=base_tmp)
        try:
            yield run_tmp_dir
        finally:
            if os.path.exists(run_tmp_dir):
                attempts = 5 if os.name == "nt" else 1
                for attempt in range(attempts):
                    try:
                        remove(run_tmp_dir)
                        break
                    except PermissionError as e:
                        if attempt + 1 < attempts:
                            sleep(0.05)
                            continue
                        logger.warning(
                            "Failed to remove temporary prefetch directory %r: %s",
                            run_tmp_dir,
                            e,
                        )
                    except OSError as e:
                        logger.warning(
                            "Failed to remove temporary prefetch directory %r: %s",
                            run_tmp_dir,
                            e,
                        )
                        break

    def run_udf_parallel(  # noqa: C901, PLR0912
        self,
        n_workers: int,
        input_rows: Iterable["RowsOutput"],
        download_cb: Callback = DEFAULT_CALLBACK,
        processed_cb: Callback = DEFAULT_CALLBACK,
        generated_cb: Callback = DEFAULT_CALLBACK,
    ) -> None:
        self.task_queue = self.ctx.Queue()
        self.done_queue = self.ctx.Queue()

        with self._run_tmp_dir() as run_tmp_dir:
            pool: list[Process] = []
            try:
                pool = [
                    self.ctx.Process(
                        name=f"Worker-UDF-{i}",
                        target=self._run_worker,
                        args=(i, run_tmp_dir),
                    )
                    for i in range(n_workers)
                ]
                for p in pool:
                    p.start()

                # Will be set to True when the input is exhausted
                input_finished = False

                if isinstance(self.batching, Partition):
                    input_rows = batched_by_rows(input_rows, self.task_size(n_workers))
                else:
                    task_size, run_size = self.task_and_run_size(n_workers)
                    input_rows = round_robin_batched(
                        input_rows if self.is_batching else flatten(input_rows),
                        task_size,
                        n_workers,
                        run_size,
                    )

                # Stop all workers after the input rows have finished processing
                input_data = chain(input_rows, [STOP_SIGNAL] * n_workers)

                # Add initial buffer of tasks
                for _ in range(self.buffer_size):
                    try:
                        put_into_queue(self.task_queue, next(input_data))
                    except StopIteration:
                        input_finished = True
                        break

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
                        raise RuntimeError(
                            "Internal error: Parallel UDF execution failed"
                        )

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


def round_robin_batched(
    iterable: Iterable[_T], batch_size: int, batch_count: int, run_size: int
) -> Iterator[tuple[_T, ...]]:
    """
    Batch data into tuples of about batch_size, dealing each window of
    batch_size * batch_count items round-robin across up to batch_count batches
    in runs of run_size consecutive items.
    """
    if run_size >= batch_size:
        yield from batched(iterable, batch_size)
        return

    for window in batched(iterable, batch_size * batch_count):
        runs = list(batched(window, run_size))
        n_batches = min(batch_count, len(runs))
        for i in range(n_batches):
            yield tuple(chain.from_iterable(runs[i::n_batches]))


def batched_by_rows(
    partitions: Iterable[Sequence[_T]], min_rows: int
) -> Iterator[tuple[Sequence[_T], ...]]:
    batch: list[Sequence[_T]] = []
    rows = 0
    for partition in partitions:
        batch.append(partition)
        rows += len(partition)
        if rows >= min_rows:
            yield tuple(batch)
            batch, rows = [], 0

    if batch:
        yield tuple(batch)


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
        tmp_dir: str | None = None,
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
        self.tmp_dir = tmp_dir

        self.stats = WorkerStats(self.done_queue)
        self.download_cb = DownloadCallback(self.stats)
        self.processed_cb = ProcessedCallback("processed", self.stats)
        self.generated_cb = ProcessedCallback("generated", self.stats)

    def run(self) -> None:
        prefetch = self.udf.prefetch
        with (
            self.stats.track(),
            _get_cache(
                self.catalog.cache,
                prefetch,
                use_cache=self.cache,
                tmp_dir=self.tmp_dir,
            ) as _cache,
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
