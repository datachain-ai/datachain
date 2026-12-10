import io
from typing import IO

from fsspec import Callback
from fsspec.callbacks import DEFAULT_CALLBACK


class FileWrapper(io.BufferedIOBase):
    """Buffered wrapper that reports bytes read through a callback.

    It assumes exclusive access to the underlying file object and closes it when it
    gets closed itself.
    """

    def __init__(self, fileobj, callback: Callback = DEFAULT_CALLBACK):
        self.fileobj = fileobj
        self.callback = callback

    def readable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    def seekable(self) -> bool:
        return self.fileobj.seekable()

    def tell(self):
        """Return the current file position."""
        return self.fileobj.tell()

    def seek(self, position, whence=io.SEEK_SET):
        """Seek to a position in the file."""
        return self.fileobj.seek(position, whence)

    def read(self, size: int | None = -1) -> bytes:
        if size is None or size < 0:
            data = self.fileobj.read(-1)
        else:
            parts = [self.fileobj.read(size)]
            received = len(parts[0])
            # Streams without range support may return less; buffered reads don't.
            while 0 < received < size and (more := self.fileobj.read(size - received)):
                parts.append(more)
                received += len(more)
            data = b"".join(parts)
        self.callback.relative_update(len(data))
        return data

    def read1(self, size: int | None = -1) -> bytes:
        size = io.DEFAULT_BUFFER_SIZE if size is None or size < 0 else size
        read = getattr(self.fileobj, "read1", self.fileobj.read)
        data = read(size)
        self.callback.relative_update(len(data))
        return data

    def close(self):
        self.fileobj.close()
        super().close()


class FileSlice(io.BufferedIOBase):
    """A buffered view of a part of an existing file object, as an individual file.

    It assumes exclusive access to the underlying file object and closes it when it
    gets closed itself.
    """

    def __init__(self, fileobj: IO[bytes], offset: int, size: int, name: str):
        self.fileobj = fileobj
        self.offset = offset
        self.size = size
        self.position = 0
        self.name = name
        self._read_from = False  # whether a read reached the file object

    def _no_bytes(self) -> bytes:
        if not self._read_from:
            self.fileobj.read(0)  # for a file object that checks its file on reads
            self._read_from = True
        return b""

    def readable(self):
        return True

    def writable(self):
        return False

    def seekable(self):
        return self.fileobj.seekable()

    def tell(self):
        """Return the current file position."""
        return self.position

    def seek(self, position, whence=io.SEEK_SET):
        """Seek to a position in the file."""
        if whence == io.SEEK_SET:
            self.position = min(max(position, 0), self.size)
        elif whence == io.SEEK_CUR:
            if position < 0:
                self.position = max(self.position + position, 0)
            else:
                self.position = min(self.position + position, self.size)
        elif whence == io.SEEK_END:
            self.position = max(min(self.size + position, self.size), 0)
        else:
            raise ValueError("Invalid argument")
        return self.position

    def read(self, size: int | None = -1) -> bytes:
        left = self.size - self.position
        n = left if size is None or size < 0 else min(size, left)
        if n <= 0:
            return self._no_bytes()
        self.fileobj.seek(self.offset + self.position)
        data = self.fileobj.read(n)
        self._read_from = True
        if len(data) != n:
            raise RuntimeError("unexpected end of data")
        self.position += n
        return data

    def read1(self, size: int | None = -1) -> bytes:
        size = io.DEFAULT_BUFFER_SIZE if size is None or size < 0 else size
        n = min(size, self.size - self.position)
        if n <= 0:
            return self._no_bytes()
        self.fileobj.seek(self.offset + self.position)
        read = getattr(self.fileobj, "read1", self.fileobj.read)
        data = read(n)
        self._read_from = True
        if not data:
            raise RuntimeError("unexpected end of data")
        self.position += len(data)
        return data

    def close(self):
        self.fileobj.close()
        super().close()
