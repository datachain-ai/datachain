from collections.abc import Sequence
from typing import Any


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


class DataChainParamsError(DataChainError):
    pass


class DataChainColumnError(DataChainParamsError):
    def __init__(self, col_name: str, msg: str):
        self.col_name = col_name
        self.msg = msg
        super().__init__(f"Error for column {col_name}: {msg}")

    def __reduce__(self):
        return (type(self), (self.col_name, self.msg))


class UdfError(DataChainParamsError):
    """Exception raised for UDF-related errors."""

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)

    def __str__(self) -> str:
        return f"{self.__class__.__name__!s}: {self.message!s}"

    def __reduce__(self) -> tuple[type, tuple]:
        return self.__class__, (self.message,)


class JsonSerializationError(UdfError):
    def __init__(self, message: str, column_name: str, value_repr: str) -> None:
        self.column_name = column_name
        self.value_repr = value_repr
        super().__init__(message)

    def __reduce__(self) -> tuple[type, tuple]:
        return self.__class__, (self.message, self.column_name, self.value_repr)


class UnionSchemaMismatchError(DataChainParamsError, ValueError):
    """Union input columns mismatch."""

    @classmethod
    def from_column_sets(
        cls,
        missing_left: set[str],
        missing_right: set[str],
    ) -> "UnionSchemaMismatchError":
        def _describe(cols: set[str], side: str) -> str:
            return f"{', '.join(sorted(cols))} only present in {side}"

        parts = []
        if missing_left:
            parts.append(_describe(missing_left, "left"))
        if missing_right:
            parts.append(_describe(missing_right, "right"))

        return cls(f"Cannot perform union. {'. '.join(parts)}")


def format_merge_col(col: Any) -> str:
    """Format a merge key reference for error messages without SQLAlchemy imports."""
    if isinstance(col, str):
        return col
    if callable(getattr(col, "get_column", None)) and isinstance(
        getattr(col, "name", None), str
    ):
        return f"{col.name}()"
    if isinstance(sig := getattr(col, "__dict__", {}).get("_signal_name"), str):
        return sig
    if type(col).__name__ == "Column" and isinstance(getattr(col, "name", None), str):
        return col.name.replace("__", ".")
    if isinstance(getattr(col, "name", None), str) and hasattr(col, "_from_objects"):
        return f"{col.name} expression"
    return str(col)


class DatasetMergeError(DataChainParamsError):
    """Raised when merging two chains fails."""

    def __init__(
        self,
        on: Any,
        right_on: Any,
        msg: str,
    ):
        """Build the error from the merge keys and the failure reason."""

        def _get_str(val: Any) -> str:
            if (
                isinstance(val, str)
                or callable(getattr(val, "get_column", None))
                or hasattr(val, "_from_objects")
                or not isinstance(val, Sequence)
            ):
                return format_merge_col(val)
            return ", ".join(format_merge_col(col) for col in val)

        on_str = _get_str(on)
        right_on_str = (
            ", right_on='" + _get_str(right_on) + "'" if right_on is not None else ""
        )
        super().__init__(f"Merge error on='{on_str}'{right_on_str}: {msg}")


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
