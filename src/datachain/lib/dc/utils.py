import secrets
from collections.abc import Sequence
from functools import partial
from typing import NoReturn

from pydantic import Field

from datachain.error import DataChainSkipException
from datachain.lib.data_model import DataModel, DataType
from datachain.lib.utils import DataChainParamsError
from datachain.utils import getenv_bool

from .merge import DatasetMergeError, MergeColType  # noqa: F401 - re-export


def is_studio() -> bool:
    """Check if the runtime environment is Studio (not local)."""
    return getenv_bool("DATACHAIN_IS_STUDIO", default=False)


def is_local() -> bool:
    """Check if the runtime environment is local (not Studio)."""
    return not is_studio()


def skip_execution(reason: str) -> NoReturn:
    """End a Studio job early as complete and skip the pipeline jobs that depend on it.

    Args:
        reason: Why the job has nothing to do, shown on the job and its run.
    """
    raise DataChainSkipException(reason)


class DatasetPrepareError(DataChainParamsError):
    """Raised when preparing a dataset for processing fails."""

    def __init__(self, name, msg, output=None):
        """Build the error from the dataset name, message, and optional output."""
        name = f" '{name}'" if name else ""
        output = f" output '{output}'" if output else ""
        super().__init__(f"Dataset{name}{output} processing prepare error: {msg}")


class DatasetFromValuesError(DataChainParamsError):
    """Raised when building a dataset from in-memory values fails."""

    def __init__(self, name, msg):
        """Build the error from the dataset name and message."""
        name = f" '{name}'" if name else ""
        super().__init__(f"Dataset{name} from values error: {msg}")


OutputType = DataType | Sequence[str] | dict[str, DataType] | None


class Sys(DataModel):
    """Model for internal DataChain signals `id` and `rand`."""

    id: int
    rand: int


class SysRand(DataModel):
    """`sys` as a read of files written by DataChain outputs it: their stored
    `rand`, random for a file without one. `id` is assigned on write.
    """

    rand: int = Field(default_factory=partial(secrets.randbits, 63))
