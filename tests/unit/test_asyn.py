import asyncio
import functools
import itertools
import os
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import CancelledError
from contextlib import contextmanager
from queue import Queue

import pytest
from fsspec.asyn import sync
from hypothesis import assume, given, settings
from hypothesis import strategies as st

import datachain
from datachain.asyn import AsyncMapper, get_loop, iter_over_async


async def fake_io(i):
    # print(f"task {i}")
    await asyncio.sleep(i)
    return i


def join_all_tasks(loop, timeout=4):
    tasks = asyncio.all_tasks(loop)
    if tasks:
        coro = asyncio.wait(tasks, timeout=timeout)
        future = asyncio.run_coroutine_threadsafe(coro, loop=loop)
        try:
            # Time out if any tasks are still running
            future.result(timeout=timeout)
        finally:
            # Avoid annoying warning after a timeout
            for t in asyncio.all_tasks(loop):
                t.cancel()


@contextmanager
def mock_time(loop):
    from aiotools import VirtualClock

    clock = VirtualClock()
    cm = clock.patch_loop()

    async def patch():
        cm.__enter__()

    async def unpatch():
        cm.__exit__(None, None, None)

    asyncio.run_coroutine_threadsafe(patch(), loop).result()
    try:
        yield
    finally:
        asyncio.run_coroutine_threadsafe(unpatch(), loop).result()


@pytest.fixture
def loop():
    loop = get_loop()
    with mock_time(loop):
        try:
            yield loop
        finally:
            join_all_tasks(loop)


def test_mapper_fsspec(loop):
    n_rows = 50

    async def process(row):
        await mapper.to_thread(functools.partial(sync, loop, fake_io, row))
        return row

    mapper = AsyncMapper(process, range(n_rows), workers=10, loop=loop)
    result = [sync(loop, fake_io, i + n_rows) for i in mapper.iterate(timeout=4)]
    assert set(result) == set(range(n_rows, 2 * n_rows))


def test_mapper_generator_shutdown(loop):
    """
    Check that throwing an exception into AsyncMapper.iterate() terminates it cleanly.
    Note that finalising a generator involves throwing StopIteration into it.
    """

    async def process(row):
        await mapper.to_thread(functools.partial(sync, loop, fake_io, row))
        return row

    class MyError(Exception):
        pass

    mapper = AsyncMapper(process, range(50), workers=10, loop=loop)
    iterator = mapper.iterate(timeout=4)
    next(iterator)
    with pytest.raises(MyError):
        iterator.throw(MyError)


def test_mapper_exception_while_processing(loop):
    async def process(row):
        await mapper.to_thread(functools.partial(sync, loop, fake_io, row))
        if row == 12:
            raise RuntimeError
        return row

    mapper = AsyncMapper(process, range(50), workers=10, loop=loop)
    with pytest.raises(RuntimeError):
        list(mapper.iterate(timeout=4))


@pytest.mark.parametrize("cancel_before_start", ["run", "produce"])
def test_mapper_shutdown_before_task_starts(monkeypatch, cancel_before_start):
    loop = get_loop()
    create_task = loop.create_task
    cancelled = threading.Event()

    def create(coro, **kwargs):
        task = create_task(coro, **kwargs)
        if coro.__name__ == cancel_before_start:
            task.cancel()
            cancelled.set()
        return task

    monkeypatch.setattr(loop, "create_task", create)
    mapper = AsyncMapper(fake_io, [0], workers=1, loop=loop)
    errors = []

    def consume():
        try:
            list(mapper.iterate(timeout=0.1))
        except (TimeoutError, CancelledError) as exc:
            errors.append(exc)

    consumer = threading.Thread(target=consume, daemon=True)
    consumer.start()
    consumer.join(5)
    assert cancelled.is_set()
    assert not consumer.is_alive()
    assert errors


def test_mapper_deadlock():
    queue = Queue()
    inputs = range(50)

    def as_iter(queue):
        while (item := queue.get()) is not None:
            yield item

    async def process(x):
        return x

    mapper = AsyncMapper(process, as_iter(queue), workers=10, loop=get_loop())
    it = mapper.iterate(timeout=4)
    for i in inputs:
        queue.put(i)

    # Check that we can get as many objects out as we put in, without deadlock
    result = []
    for _ in range(len(inputs)):
        result.append(next(it))
    assert set(result) == set(inputs)

    # Check that iteration terminates cleanly
    queue.put(None)
    assert list(it) == []


@pytest.mark.parametrize("stop_at", [10, None])
def test_mapper_closes_iterable(stop_at):
    """Test that the iterable is closed when the `.iterate()` is closed or exhausted."""

    async def process(x):
        return x

    iterable_closed = False
    start_thread = None
    close_thread = None

    def gen():
        nonlocal iterable_closed, start_thread, close_thread
        start_thread = threading.get_ident()
        try:
            yield from range(50)
        finally:
            iterable_closed = True
            close_thread = threading.get_ident()

    mapper = AsyncMapper(process, gen(), workers=10, loop=get_loop())
    it = mapper.iterate()
    list(itertools.islice(it, stop_at))
    if stop_at is not None:
        it.close()
    assert iterable_closed
    assert start_thread == close_thread
    assert start_thread != threading.get_ident()


@settings(deadline=None)
@given(
    inputs=st.lists(st.integers(min_value=0, max_value=100), max_size=20),
    workers=st.integers(min_value=1, max_value=5),
)
def test_mapper_hypothesis(inputs, workers):
    async def process(input):
        await asyncio.sleep(input)
        return input

    loop = get_loop()
    mapper = AsyncMapper(process, inputs, workers=workers, loop=loop)
    with mock_time(loop):
        try:
            result = list(mapper.iterate(timeout=4))
        finally:
            join_all_tasks(loop)
    assert Counter(result) == Counter(inputs)


@settings(deadline=None)
@given(
    inputs=st.lists(
        st.tuples(st.booleans(), st.integers(min_value=0, max_value=100)), max_size=20
    ),
    workers=st.integers(min_value=1, max_value=5),
)
def test_mapper_exception_hypothesis(inputs, workers):
    assume(any(n[0] for n in inputs))

    async def process(input):
        raising, n = input
        await asyncio.sleep(n)
        if raising:
            raise RuntimeError
        return input

    loop = get_loop()
    mapper = AsyncMapper(process, inputs, workers=workers, loop=loop)
    with mock_time(loop):
        try:
            with pytest.raises(RuntimeError):
                list(mapper.iterate(timeout=4))
        finally:
            join_all_tasks(loop)


def test_iter_over_async():
    async def gen():
        yield 1
        yield 2

    res = iter_over_async(gen(), get_loop())
    assert list(res) == [1, 2]


def test_iter_over_async_exception():
    async def gen():
        yield 1
        raise Exception("Some error")

    with pytest.raises(Exception) as excinfo:
        list(iter_over_async(gen(), get_loop()))
    assert str(excinfo.value) == "Some error"


def test_iter_over_async_empty():
    async def gen():
        for i in []:
            yield i

    res = iter_over_async(gen(), get_loop())
    assert list(res) == []


def test_iter_over_async_closes_the_iterator_it_stops_early():
    closed = []

    async def numbers():
        try:
            for i in range(10):
                yield i
        finally:
            closed.append(True)

    it = iter_over_async(numbers(), get_loop())
    assert next(it) == 0
    it.close()

    for _ in range(100):
        if closed:
            break
        time.sleep(0.01)
    assert closed == [True]


EXIT_ON_ERROR = """
import asyncio
from fsspec.asyn import get_loop
from datachain.asyn import iter_over_async

async def pages():
    try:
        while True:
            await asyncio.sleep(0.01)
            yield [1]
    finally:
        await asyncio.sleep(0.01)

class Holder:
    pass

holder = Holder()
holder.pages = iter_over_async(pages(), get_loop())
holder.cycle = holder  # finalized by the garbage collector at shutdown
next(holder.pages)
del holder
raise OSError(28, "No space left on device")
"""


def test_iter_over_async_exits_after_an_error():
    root = os.path.dirname(os.path.dirname(datachain.__file__))
    out = subprocess.run(  # noqa: S603
        [sys.executable, "-c", EXIT_ON_ERROR],
        capture_output=True,
        timeout=30,
        check=False,
        env={**os.environ, "PYTHONPATH": root},
    )
    assert out.returncode == 1
    assert b"No space left on device" in out.stderr


def test_mapper_shutdown_drains_work_queue_on_loop_thread_safely():
    loop = get_loop()
    was_debug = loop.get_debug()
    asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop).result()
    loop.call_soon_threadsafe(loop.set_debug, True)
    gate = asyncio.Event()

    async def slow_worker(x):
        if x == 0:
            return x
        await gate.wait()
        return x

    try:
        for _ in range(10):
            mapper = AsyncMapper(slow_worker, range(100), workers=4, loop=loop)
            it = mapper.iterate(timeout=4)
            assert next(it) == 0
            time.sleep(0.01)
            it.close()
    finally:
        loop.call_soon_threadsafe(loop.set_debug, was_debug)
        join_all_tasks(loop)
