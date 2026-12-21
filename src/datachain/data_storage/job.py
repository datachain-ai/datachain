"""Shim for `datachain.data_storage.metastore.job`."""

import sys

import datachain.data_storage.metastore.job as _impl
from datachain.data_storage.metastore.job import *  # noqa: F403

sys.modules[__name__] = _impl
