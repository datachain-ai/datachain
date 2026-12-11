from threading import Lock

from fsspec import Callback
from fsspec.callbacks import TqdmCallback
from tqdm.auto import tqdm as _tqdm


class Tqdm(_tqdm):
    """tqdm subclass that erases residual characters on close.

    When tqdm clears a bar (leave=False), it writes \\r + spaces + \\r.
    The space characters remain on the terminal line and corrupt subsequent
    output such as the Python REPL prompt or DataFrame text (#1581).
    Writing the ANSI "Erase in Line" sequence after close removes them.
    """

    def close(self):
        was_enabled = not self.disable
        super().close()
        if was_enabled:
            self.fp.write("\r\033[K")
            self.fp.flush()


# Alias for drop-in replacement of tqdm imports
tqdm = Tqdm


class CombinedDownloadCallback(Callback):
    def set_size(self, size):
        # This is a no-op to prevent fsspec's .get_file() from setting the combined
        # download size to the size of the current file.
        pass

    def increment_file_count(self, n: int = 1) -> None:
        pass


class TqdmCombinedDownloadCallback(CombinedDownloadCallback, TqdmCallback):
    def __init__(self, tqdm_kwargs=None, *args, **kwargs):
        self._lock = Lock()
        self.files_count = 0
        super().__init__(tqdm_kwargs, *args, **kwargs)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_lock", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = Lock()

    def relative_update(self, inc: int = 1) -> None:
        with self._lock:
            super().relative_update(inc)

    def absolute_update(self, value: int) -> None:
        with self._lock:
            super().absolute_update(value)

    def increment_file_count(self, n: int = 1) -> None:
        with self._lock:
            self.files_count += n
            if self.tqdm is not None:
                self.tqdm.postfix = f"{self.files_count} files"
