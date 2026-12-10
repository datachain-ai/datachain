import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from datachain.progress import TqdmCombinedDownloadCallback, tqdm


def test_download_callback_shared_by_threads_keeps_one_bar_and_exact_total():
    bars = []

    class SlowTqdm(tqdm):
        def __init__(self, *args, **kwargs):
            time.sleep(0.05)
            super().__init__(*args, file=io.StringIO(), **kwargs)
            bars.append(self)

    cb = TqdmCombinedDownloadCallback(tqdm_cls=SlowTqdm)
    threads = 16
    barrier = threading.Barrier(threads)

    def download(_):
        barrier.wait(timeout=3)
        for _ in range(100):
            cb.relative_update(1)
            cb.increment_file_count()

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(download, range(threads)))

    assert len(bars) == 1
    assert cb.value == bars[0].n == threads * 100
    assert cb.files_count == threads * 100
    cb.close()
