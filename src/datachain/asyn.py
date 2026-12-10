import asyncio
import threading
from collections.abc import (
    AsyncIterable,
    Awaitable,
    Callable,
    Coroutine,
    Generator,
    Iterable,
    Iterator,
)
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import suppress
from typing import Generic, TypeVar

from fsspec.asyn import get_loop

from datachain.utils import safe_closing

ASYNC_WORKERS = 20

InputT = TypeVar("InputT", contravariant=True)  # noqa: PLC0105
ResultT = TypeVar("ResultT", covariant=True)  # noqa: PLC0105
T = TypeVar("T")


class AsyncMapper(Generic[InputT, ResultT]):
    """
    Asynchronous unordered mapping iterable compatible with fsspec.

    `AsyncMapper(func, it)` is roughly equivalent to `map(func, it)`, except
    that `func` is an async function, which is executed concurrently by up to
    `workers` asyncio coroutines, and the results are yielded in arbitrary
    order.

    If `func` needs to call synchronous functions that may themselves run coroutines
    on the same loop, it must use `mapper.to_thread()`.

    Note that `loop`, which defaults to the fsspec loop, must be running on a different
    thread than the one calling `mapper.iterate()`.
    """

    work_queue: "asyncio.Queue[InputT]"
    loop: asyncio.AbstractEventLoop

    def __init__(
        self,
        func: Callable[[InputT], Awaitable[ResultT]],
        iterable: Iterable[InputT],
        *,
        workers: int = ASYNC_WORKERS,
        loop: asyncio.AbstractEventLoop | None = None,
        on_shutdown: Callable[[], None] | None = None,
    ):
        self.func = func
        self.iterable = iterable
        self.workers = workers
        self.loop = get_loop() if loop is None else loop
        self.pool = ThreadPoolExecutor(workers)
        self._tasks: set[asyncio.Task] = set()
        self._shutdown_producer = threading.Event()
        self._producer: Future[None] | None = None
        self._on_shutdown = on_shutdown

    def start_task(self, coro: Coroutine) -> asyncio.Task:
        task = self.loop.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def _put_work(self, item: InputT) -> None:
        if self._shutdown_producer.is_set():
            return
        await self.work_queue.put(item)
        if self._shutdown_producer.is_set():
            self._drain_work_queue()

    def _produce(self) -> None:
        with safe_closing(self.iterable):
            for item in self.iterable:
                if self._shutdown_producer.is_set():
                    return
                coro = self._put_work(item)
                fut = asyncio.run_coroutine_threadsafe(coro, self.loop)
                fut.result()  # wait until the item is in the queue

    async def produce(self) -> None:
        self._producer = self.pool.submit(self._produce)
        await asyncio.wrap_future(self._producer)

    def _drain_work_queue(self) -> None:
        q = self.work_queue
        while not q.empty():
            with suppress(asyncio.QueueEmpty):
                q.get_nowait()
                q.task_done()

    def shutdown_producer(self) -> None:
        """
        Signal the producer to stop and drain any remaining items from the work_queue.

        This method sets an internal event, `_shutdown_producer`, which tells the
        producer that it should stop adding items to the queue. To ensure that the
        producer notices this signal promptly, we also drain the items currently in
        the queue, so that a blocked put returns and the event is checked without
        delay. The drain runs on the loop thread: asyncio.Queue is not thread-safe.
        """
        self._shutdown_producer.set()
        if self._on_shutdown is not None:
            self._on_shutdown()
        self.loop.call_soon_threadsafe(self._drain_work_queue)

    async def worker(self) -> None:
        while (item := await self.work_queue.get()) is not None:
            try:
                result = await self.func(item)
                await self.result_queue.put(result)
            finally:
                self.work_queue.task_done()

    async def init(self) -> None:
        self.work_queue = asyncio.Queue(2 * self.workers)
        self.result_queue: asyncio.Queue[ResultT | None] = asyncio.Queue(self.workers)

    async def run(self) -> None:
        producer = self.start_task(self.produce())
        for _i in range(self.workers):
            self.start_task(self.worker())
        try:
            done, _pending = await asyncio.wait(
                self._tasks, return_when=asyncio.FIRST_COMPLETED
            )
            self.gather_exceptions(done)
            assert producer.done()
            join = self.start_task(self.work_queue.join())
            done, _pending = await asyncio.wait(
                self._tasks, return_when=asyncio.FIRST_COMPLETED
            )
            self.gather_exceptions(done)
            assert join.done()
        except:
            self.shutdown_producer()
            await self.cancel_all()
            await self._break_iteration()
            raise
        else:
            await self.cancel_all()
            await self._end_iteration()

    async def cancel_all(self) -> None:
        if self._tasks:
            for task in self._tasks:
                task.cancel()
            await asyncio.wait(self._tasks)

    def gather_exceptions(self, done_tasks):
        # Check all exceptions to avoid "Task exception was never retrieved" warning
        exceptions = [task.exception() for task in done_tasks]
        # Raise the first exception found, if any. Additional ones are ignored.
        for exc in exceptions:
            if exc:
                raise exc

    async def _pop_result(self) -> ResultT | None:
        return await self.result_queue.get()

    def next_result(self, timeout=None) -> ResultT | None:
        """
        Return the next available result.

        Blocks as long as the result queue is empty.
        """
        future = asyncio.run_coroutine_threadsafe(self._pop_result(), self.loop)
        try:
            return future.result(timeout=timeout)
        except BaseException:
            future.cancel()
            raise

    async def _end_iteration(self) -> None:
        """Signal successful end of iteration."""
        await self.result_queue.put(None)

    async def _break_iteration(self) -> None:
        """Signal that iteration must stop ASAP."""
        while not self.result_queue.empty():
            with suppress(asyncio.QueueEmpty):
                self.result_queue.get_nowait()
        await self.result_queue.put(None)

    def iterate(self, timeout=None) -> Generator[ResultT, None, None]:
        run_error: Future[BaseException | None] = Future()

        def done(task):
            self._drain_work_queue()
            run_error.set_result(
                CancelledError() if task.cancelled() else task.exception()
            )

        async def start():
            await self.init()
            task = self.loop.create_task(self.run())
            task.add_done_callback(done)
            return task

        startup = asyncio.run_coroutine_threadsafe(start(), self.loop)
        try:
            startup.result()
            while (result := self.next_result(timeout)) is not None:
                yield result
            if exc := run_error.result():
                raise exc
        finally:
            task = startup.result()
            self.shutdown_producer()
            self.loop.call_soon_threadsafe(task.cancel)
            run_error.result()
            if self._producer is not None and not self._producer.cancel():
                self._producer.exception()

    def __iter__(self):
        return self.iterate()

    async def to_thread(self, func, *args):
        return await self.loop.run_in_executor(self.pool, func, *args)


def iter_over_async(ait: AsyncIterable[T], loop) -> Iterator[T]:
    """Wrap an asynchronous iterator into a synchronous one"""
    ait = ait.__aiter__()

    # helper async fn that just gets the next element from the async iterator
    async def get_next():
        try:
            obj = await ait.__anext__()
            return False, obj
        except StopAsyncIteration:
            return True, None

    # actual sync iterator
    fetch = None
    try:
        while True:
            fetch = asyncio.run_coroutine_threadsafe(get_next(), loop)
            done, obj = fetch.result()
            if done:
                break
            yield obj
    finally:
        if fetch is not None:
            fetch.cancel()
        if (aclose := getattr(ait, "aclose", None)) and loop.is_running():
            # not awaited: at shutdown, or on the loop's own thread, it never ends
            asyncio.run_coroutine_threadsafe(aclose(), loop)
