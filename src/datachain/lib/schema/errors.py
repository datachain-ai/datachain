r"""Schema and signal-resolution exceptions (leaf module).

Every exception defines ``__reduce__`` so errors survive pickling across
UDF / multiprocessing workers.
"""

from typing import Any

from datachain.lib.utils import DataChainParamsError


class SignalSchemaError(DataChainParamsError):
    pass


class SignalSchemaWarning(RuntimeWarning):
    pass


class SignalResolvingError(SignalSchemaError):
    def __init__(self, path: list[str] | None, msg: str):
        self._path = path
        self._msg = msg
        if path:
            name = " '" + ".".join(path) + "'"
            msg = f"cannot resolve signal name{name}: {msg}"
        super().__init__(msg)

    def __reduce__(self):
        return self.__class__, (self._path, self._msg)


class AmbiguousSignalError(SignalResolvingError):
    def __init__(
        self,
        path: list[str] | None,
        msg: str,
        owner: str | None = None,
        candidates: tuple[str, ...] = (),
    ):
        self.owner = owner
        self.candidates = candidates
        super().__init__(path, msg)

    def __reduce__(self):
        return self.__class__, (self._path, self._msg, self.owner, self.candidates)


class SetupError(SignalSchemaError):
    def __init__(self, name: str, msg: str):
        self._name = name
        self._msg = msg
        super().__init__(f"cannot setup value '{name}': {msg}")

    def __reduce__(self):
        return self.__class__, (self._name, self._msg)


class SignalResolvingTypeError(SignalResolvingError):
    def __init__(self, method: str, field: Any, supported_types: str = "`str` type"):
        self._method = method
        if isinstance(field, str):
            # Restoring from pickle; field is the pre-computed message
            msg = field
        else:
            msg = (
                f"{method} supports only {supported_types}"
                f" while '{field!r}' has type '{type(field).__name__}'"
            )
        super().__init__(None, msg)

    def __reduce__(self) -> tuple[type, tuple]:
        return self.__class__, (self._method, self._msg)


class SignalRemoveError(SignalSchemaError):
    def __init__(self, path: list[str] | None, msg: str):
        self._path = path
        self._msg = msg
        name = " '" + ".".join(path) + "'" if path else ""
        super().__init__(f"cannot remove signal name{name}: {msg}")

    def __reduce__(self):
        return self.__class__, (self._path, self._msg)
