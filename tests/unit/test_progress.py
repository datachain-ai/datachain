from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from threading import Barrier
from unittest.mock import Mock

from datachain.progress import TqdmCombinedDownloadCallback, tqdm


def test_concurrent_downloads_share_one_progress_bar():
    # The second worker reaches either the contended lock or the bar constructor.
    competing = Barrier(2)

    def make_bar(**kwargs):
        competing.wait(timeout=5)
        return tqdm(file=StringIO(), **kwargs)

    factory = Mock(side_effect=make_bar)
    with TqdmCombinedDownloadCallback(tqdm_cls=factory) as callback:
        lock = callback._lock

        class ObservedLock:
            def __enter__(self):
                if not lock.acquire(blocking=False):
                    competing.wait(timeout=5)
                    lock.acquire()

            def __exit__(self, *args):
                lock.release()

        callback._lock = ObservedLock()
        with ThreadPoolExecutor(2) as workers:
            list(workers.map(callback.relative_update, [3, 5]))

        factory.assert_called_once()
        assert callback.value == callback.tqdm.n == 8
