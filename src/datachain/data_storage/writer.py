"""Shim for `datachain.data_storage.warehouse.writer`."""

import sys

import datachain.data_storage.warehouse.writer as _impl
from datachain.data_storage.warehouse.writer import *  # noqa: F403

sys.modules[__name__] = _impl
