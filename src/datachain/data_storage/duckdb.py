"""Shim for `datachain.data_storage.warehouse.duckdb`."""

import sys

import datachain.data_storage.warehouse.duckdb as _impl
from datachain.data_storage.warehouse.duckdb import *  # noqa: F403

sys.modules[__name__] = _impl
