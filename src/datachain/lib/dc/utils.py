import hashlib
import os
import secrets
from collections.abc import Mapping, Sequence
from functools import partial, wraps
from typing import TYPE_CHECKING, Any, NoReturn, TypeVar, cast

import attrs
from pydantic import Field
from sqlalchemy import BindParameter
from sqlalchemy.sql.visitors import iterate, replacement_traverse

from datachain.error import DataChainSkipException

# Resolve the parent package before func.base to keep import-lock ordering consistent.
from datachain.func import base
from datachain.lib.data_model import DataModel, DataType
from datachain.lib.udf import Generator
from datachain.lib.utils import DataChainParamsError
from datachain.query.schema import ColumnExpr
from datachain.utils import getenv_bool

from .merge import DatasetMergeError, MergeColType  # noqa: F401 - re-export

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Concatenate

    from typing_extensions import ParamSpec

    from .datachain import DataChain

    P = ParamSpec("P")

Function = base.Function
D = TypeVar("D", bound="DataChain")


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


def resolve_columns(
    method: "Callable[Concatenate[D, P], D]",
) -> "Callable[Concatenate[D, P], D]":
    """Normalize positional column inputs against the current schema.

    This is mainly used by APIs like filter() and order_by() that accept a mix of
    string column names, DataChain Function objects, and already-built SQLAlchemy
    expressions.

    In particular:
    - string names are resolved to DB column names, including nested signals like
      file.path -> file__path
    - DataChain Function objects are converted to SQL expressions with the current
      schema
    - existing SQL expressions are type-enriched, and are only traversed when they
      still contain Function-valued bind parameters that must be converted to SQL
    """

    @wraps(method)
    def _inner(self: D, *args: "P.args", **kwargs: "P.kwargs") -> D:
        resolved_args: list[object] = []

        def resolve_expr(expr: ColumnExpr) -> ColumnExpr:
            plain_bind_params: list[BindParameter] = []
            func_bind_replacements: dict[int, ColumnExpr] = {}

            for element in iterate(expr):
                if not isinstance(element, BindParameter):
                    continue
                if isinstance(element.value, Function):
                    func_bind_replacements[id(element)] = element.value.get_column(
                        self.signals_schema
                    )
                else:
                    plain_bind_params.append(element)

            if func_bind_replacements:
                # replacement_traverse clones visited bind params by default.
                # Preserve ordinary binds and only replace the Function-valued ones
                # we collected from the original expression tree.
                expr = replacement_traverse(
                    expr,
                    {"stop_on": plain_bind_params},
                    lambda element, **_kwargs: func_bind_replacements.get(id(element)),
                )

            return self.signals_schema.enrich_expr_types(expr)

        for arg in args:
            if isinstance(arg, Function):
                resolved_args.append(arg.get_column(self.signals_schema))
            elif isinstance(arg, ColumnExpr):
                resolved_args.append(resolve_expr(arg))
            else:
                resolved_args.extend(
                    cast(
                        "list[str]",
                        self.signals_schema.resolve(cast("str", arg)).db_signals(),
                    )
                )

        return method(self, *resolved_args, **kwargs)  # type: ignore[arg-type,misc]

    return _inner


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


def validate_output_column(column: Any) -> str:
    """Validate an output column name for file-backed readers."""
    if (
        not isinstance(column, str)
        or not column
        or not column.isidentifier()
        or column == "sys"
    ):
        raise ValueError(f"Invalid column name: {column!r}")
    return column


def normalize_reader_paths(
    path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    what: str,
) -> str | list[str]:
    """Normalize a single path or sequence of paths to str / list[str]."""
    if isinstance(path, (bytes, bytearray)):
        raise TypeError("path must be a string, PathLike, or sequence of paths")
    if isinstance(path, (str, os.PathLike)):
        uri = os.fspath(path)
        if not isinstance(uri, str):
            raise TypeError("path must resolve to a string path")
        return uri
    uris: list[str] = []
    for p in path:
        if isinstance(p, (bytes, bytearray)) or not isinstance(p, (str, os.PathLike)):
            raise TypeError("path entries must be strings or PathLike objects")
        uri = os.fspath(p)
        if not isinstance(uri, str):
            raise TypeError("path entries must resolve to string paths")
        uris.append(uri)
    if not uris:
        raise ValueError(f"At least one {what} path is required")
    return uris


def _map_delta_key(key: str, prefix: str) -> str:
    if key == "file":
        return prefix.rstrip(".")
    if key.startswith("file."):
        return prefix + key.removeprefix("file.")
    return key


def configure_file_delta(
    chain: "DataChain",
    storage_uri: str | list[str],
    options: tuple,
    prefix: str,
    kwargs: Mapping[str, Any],
) -> None:
    """Attach option hash and rewritten `file.*` right_on keys to delta sources."""
    if not kwargs.get("delta"):
        return
    from .storage_pattern import storage_sources

    uris = storage_uri if isinstance(storage_uri, list) else [storage_uri]
    recursive = kwargs.get("recursive", True)
    selection = (tuple(storage_sources(uris, recursive)), bool(recursive))
    params_hash = hashlib.sha256(
        repr((*options, selection)).encode("utf-8")
    ).hexdigest()
    delta_result_on = kwargs.get("delta_result_on")
    for src in chain._query.delta_sources():
        if (spec := src.delta_spec) is not None:
            updates: dict[str, Any] = {"params_hash": params_hash}
            if delta_result_on is None and spec.right_on is None:
                updates["right_on"] = (
                    _map_delta_key(spec.on, prefix)
                    if isinstance(spec.on, str)
                    else tuple(_map_delta_key(k, prefix) for k in spec.on)
                )
            src.delta_spec = attrs.evolve(spec, **updates)


class _OptionsGenerator(Generator):
    """Zero-prefetch Generator wrapping a row closure and hashing its options."""

    prefetch_max_size = 0

    def __init__(self, rows, options: tuple):
        super().__init__()
        self.process = rows  # type: ignore[method-assign]
        self.options = repr(options)

    def hash(self, include_body: bool = True) -> str:
        base = super().hash(include_body)
        return hashlib.sha256((base + self.options).encode()).hexdigest()
