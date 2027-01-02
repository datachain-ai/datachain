"""OLTP metastore package (state, jobs, datasets metadata, checkpoints)."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datachain.data_storage.metastore.base import *  # noqa: F403


def __getattr__(name: str):
    mod = import_module("datachain.data_storage.metastore.base")
    if name == "__all__":
        return [k for k in dir(mod) if not k.startswith("_")]
    return getattr(mod, name)
