from collections.abc import Sequence


class DataChainError(RuntimeError):
    pass


class NativeScanDeclined(DataChainError):  # noqa: N818
    """Raised when ``native_scan='require'`` and a native scan or export is declined."""

    def __init__(
        self, reasons: Sequence[str], *, runtime_failure: bool = False
    ) -> None:
        self.reasons = tuple(reasons) or ("not eligible for native file scan",)
        self.runtime_failure = runtime_failure
        super().__init__(
            "Native scan required but declined: " + "; ".join(self.reasons)
        )


class SchemaDriftError(DataChainError):
    pass


class InvalidDatasetNameError(RuntimeError):
    pass


class InvalidNamespaceNameError(RuntimeError):
    pass


class InvalidProjectNameError(RuntimeError):
    pass


class NotFoundError(Exception):
    pass


class NamespaceNotFoundError(NotFoundError):
    pass


class NotAllowedError(Exception):
    pass


class NamespaceCreateNotAllowedError(NotAllowedError):
    pass


class ProjectCreateNotAllowedError(NotAllowedError):
    pass


class ProjectDeleteNotAllowedError(NotAllowedError):
    pass


class NamespaceDeleteNotAllowedError(NotAllowedError):
    pass


class ProjectNotFoundError(NotFoundError):
    pass


class DatasetNotFoundError(NotFoundError):
    pass


class DatasetVersionNotFoundError(NotFoundError):
    pass


class DatasetStateNotLoadedError(DataChainError):
    pass


class DatasetInvalidVersionError(DataChainError):
    pass


class PendingIndexingError(Exception):
    """An indexing operation is already in progress."""


class QueryScriptCompileError(Exception):
    pass


class QueryScriptRunError(Exception):
    """Error raised by `subprocess.run`.

    Attributes:
        message      Explanation of the error
        return_code  Code returned by the subprocess
    """

    def __init__(self, message: str, return_code: int = 0):
        self.message = message
        self.return_code = return_code
        super().__init__(message)


class QueryScriptCancelError(QueryScriptRunError):
    """Raised when a running script is canceled by the user."""


class QueryScriptAbortError(QueryScriptRunError):
    """Raised when execution should stop because the job is already in a terminal state.

    Unlike QueryScriptCancelError (user-initiated cancellation), this signals that
    the job has already finished (e.g., failed elsewhere) and continuing execution
    would be wasteful. The distinction allows handlers to differentiate between
    "user clicked Cancel" and "job already dead, stop working".
    """


class DataChainSkipException(Exception):  # noqa: N818
    """Raised by `skip_execution` to end a Studio job early as complete."""


class ClientError(RuntimeError):
    def __init__(self, message, error_code=None):
        super().__init__(message)
        # error code from the cloud itself
        self.error_code = error_code


class TableMissingError(DataChainError):
    pass


class ConcurrentDatasetModificationError(DataChainError):
    """Raised when a guarded dataset-state write fails because another
    caller changed the row first (typically a concurrent remove)."""


class TableRenameError(DataChainError):
    pass


class OutdatedDatabaseSchemaError(DataChainError):
    pass


class OutdatedDatasetFormatError(DataChainError):
    pass


class CheckpointNotFoundError(NotFoundError):
    pass


class JobNotFoundError(NotFoundError):
    pass


class JobAncestryDepthExceededError(DataChainError):
    pass


class RowEncodeError(ValueError):
    """A value its column cannot take; `column` is the column's index."""

    def __init__(self, column: int, value: object) -> None:
        self.column = column
        self.value = value
        super().__init__(f"invalid value {value!r} for column {column}")

    def __reduce__(self):
        return RowEncodeError, (self.column, self.value)
