"""OLAP analytical warehouse package (DuckDB, Parquet, row writers)."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datachain.data_storage.warehouse.base import *  # noqa: F403
    from datachain.data_storage.warehouse.base import (
        _next_subtract_id as _next_subtract_id,
    )
    from datachain.data_storage.warehouse.base import (
        _random_string as _random_string,
    )


def __getattr__(name: str):
    mod = import_module("datachain.data_storage.warehouse.base")
    if name == "__all__":
        return [k for k in dir(mod) if not k.startswith("_")]
    return getattr(mod, name)
