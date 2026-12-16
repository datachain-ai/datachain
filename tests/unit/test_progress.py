import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from threading import Barrier
from unittest.mock import Mock

from datachain.lib.file import File
from datachain.progress import TqdmCombinedDownloadCallback, tqdm


def test_concurrent_downloads_share_one_progress_bar():
    workers = 4
    ready = Barrier(workers)

    def make_bar(**kwargs):
        time.sleep(0.02)
        return tqdm(file=StringIO(), **kwargs)

    factory = Mock(side_effect=make_bar)
    with TqdmCombinedDownloadCallback(tqdm_cls=factory) as callback:

        def update(inc: int) -> None:
            ready.wait(timeout=5)
            callback.relative_update(inc)

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(update, [1, 2, 3, 4]))

        factory.assert_called_once()
        assert callback.value == callback.tqdm.n == 10


def test_file_with_download_callback_is_picklable():
    file = File(source="hf://datasets", path="org/repo/a.txt", size=4)
    file._download_cb = TqdmCombinedDownloadCallback(tqdm_kwargs={"file": StringIO()})

    restored = pickle.loads(pickle.dumps(file))  # noqa: S301

    assert isinstance(restored._download_cb, TqdmCombinedDownloadCallback)
    with restored._download_cb as cb:
        cb.relative_update(2)
        cb.absolute_update(4)
        cb.increment_file_count()
        assert cb.value == 4
        assert cb.files_count == 1
