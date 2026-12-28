"""Shim for `datachain.data_storage.warehouse.legacy_sqlite_migration`."""

import sys

import datachain.data_storage.warehouse.legacy_sqlite_migration as _impl
from datachain.data_storage.warehouse.legacy_sqlite_migration import *  # noqa: F403

sys.modules[__name__] = _impl
