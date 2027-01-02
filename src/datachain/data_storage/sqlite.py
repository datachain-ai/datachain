"""Shim for `datachain.data_storage.metastore.sqlite`."""

import sys

import datachain.data_storage.metastore.sqlite as _impl
from datachain.data_storage.metastore.sqlite import *  # noqa: F403

sys.modules[__name__] = _impl
