from collections.abc import Sequence
from functools import wraps
from typing import TYPE_CHECKING, Any, Literal, NoReturn, TypeVar, cast

import sqlalchemy
from sqlalchemy.sql.elements import BindParameter, ColumnClause
from sqlalchemy.sql.visitors import iterate, replacement_traverse

from datachain.error import DataChainSkipException

# Resolve the parent package before func.base to keep import-lock ordering consistent.
from datachain.func import base
from datachain.lib.data_model import DataModel, DataType
from datachain.lib.utils import DataChainParamsError
from datachain.query.schema import DEFAULT_DELIMITER, Column, ColumnExpr
from datachain.utils import getenv_bool

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Concatenate

    from typing_extensions import ParamSpec

    from datachain.query.dataset import MergeValidation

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


MergeColType = str | Function | ColumnExpr


MergeValidateType = Literal[
    "one_to_one",
    "one_to_many",
    "many_to_one",
    "many_to_many",
    "1:1",
    "1:m",
    "m:1",
    "m:m",
]

_MERGE_VALIDATE_MODES: dict[str, str | None] = {
    "one_to_one": "one_to_one",
    "1:1": "one_to_one",
    "one_to_many": "one_to_many",
    "1:m": "one_to_many",
    "many_to_one": "many_to_one",
    "m:1": "many_to_one",
    "many_to_many": None,
    "m:m": None,
}


def _normalize_merge_validate(
    validate: MergeValidateType | None,
) -> str | None:
    if validate is None:
        return None
    if not isinstance(validate, str) or validate not in _MERGE_VALIDATE_MODES:
        allowed = ", ".join(repr(k) for k in _MERGE_VALIDATE_MODES)
        raise ValueError(
            f"Invalid validate argument {validate!r}. "
            f"Expected one of: {allowed}, or None."
        )
    return _MERGE_VALIDATE_MODES[validate]


def _rebind_merge_keys(
    keys: Sequence[MergeColType],
    old_table: Any,
    new_ds: "DataChain",
) -> list[MergeColType]:
    new_table = new_ds._query.table

    def rebind(element, **_kwargs):
        if isinstance(element, ColumnClause) and element.table is old_table:
            try:
                return new_ds.c(element.name)
            except ValueError:
                column = Column(element.name, element.type)
                column.table = new_table
                return column
        return None

    return [
        replacement_traverse(key, {}, rebind) if isinstance(key, ColumnExpr) else key
        for key in keys
    ]


def _prepare_merge_keys(
    left_ds: "DataChain",
    right_ds: "DataChain",
    on: MergeColType | Sequence[MergeColType],
    right_on: MergeColType | Sequence[MergeColType] | None,
    validate: MergeValidateType | None = None,
) -> "tuple[DataChain, list[Any], MergeValidation | None]":
    normalized_validate = _normalize_merge_validate(validate)

    if on is None:
        raise DatasetMergeError(["None"], None, "'on' must be specified")

    orig_on = on
    orig_right_on = right_on

    on_keys = _validate_merge_on(on, left_ds)
    if not on_keys:
        raise DatasetMergeError(
            on_keys,
            right_on,
            (
                "'on' must be 'str', 'Func' or 'Sequence' object "
                f"but got type '{type(on_keys)}'"
            ),
        )

    right_table = right_ds._query.table
    cloned_right = left_ds._query.table.name == right_table.name
    if cloned_right:
        right_ds = right_ds.clone()

    if right_on is not None:
        right_keys = _validate_merge_on(right_on, right_ds)
        if not right_keys:
            raise DatasetMergeError(
                on_keys,
                right_on,
                "'right_on' must be 'str', 'Func' or 'Sequence' object"
                f" but got type '{type(right_on)}'",
            )
        if len(right_keys) != len(on_keys):
            raise DatasetMergeError(
                on_keys, right_on, "'on' and 'right_on' must have the same length'"
            )
        if cloned_right:
            right_keys = _rebind_merge_keys(right_keys, right_table, right_ds)
    else:
        right_keys = _validate_merge_on(orig_on, right_ds)
        right_keys = _rebind_merge_keys(right_keys, left_ds._query.table, right_ds)

    errors: list[str] = []

    def _resolve(
        ds: "DataChain",
        col: str | Function | ColumnExpr,
        side: str,
    ):
        try:
            if isinstance(col, Function):
                return ds.c(col.get_column())
            return ds.c(col) if isinstance(col, (str, Column)) else col
        except ValueError:
            errors.append(f"{_get_merge_error_str(col)} in {side}")
            return None

    left_resolved = [_resolve(left_ds, left, "left") for left in on_keys]
    right_resolved = [_resolve(right_ds, right, "right") for right in right_keys]

    if errors:
        raise DatasetMergeError(
            on_keys, right_on, f"Could not resolve {', '.join(errors)}"
        )

    if normalized_validate is not None and any(
        isinstance(k, sqlalchemy.sql.elements.Null)
        for k in (*left_resolved, *right_resolved)
    ):
        raise DatasetMergeError(
            orig_on,
            orig_right_on,
            "Cannot validate merge with a literal NULL join key",
        )

    ops = [
        left == right
        for left, right in zip(left_resolved, right_resolved, strict=False)
    ]

    if normalized_validate is None:
        return right_ds, ops, None

    from datachain.query.dataset import MergeValidation

    return (
        right_ds,
        ops,
        MergeValidation(
            normalized_validate,
            tuple(left_resolved),
            tuple(right_resolved),
            orig_on,
            orig_right_on,
        ),
    )


def _validate_merge_on(
    on: MergeColType | Sequence[MergeColType],
    ds: "DataChain",
) -> Sequence[MergeColType]:
    if isinstance(on, (str, ColumnExpr)):
        return [on]
    if isinstance(on, Function):
        return [on.get_column(ds.signals_schema, table=ds._query.table)]
    if isinstance(on, Sequence):
        return [
            c.get_column(ds.signals_schema, table=ds._query.table)
            if isinstance(c, Function)
            else c
            for c in on
        ]


def _get_merge_error_str(col: MergeColType) -> str:
    if isinstance(col, str):
        return col
    if isinstance(col, Function):
        return f"{col.name}()"
    if isinstance(col, sqlalchemy.Column):
        return col.name.replace(DEFAULT_DELIMITER, ".")
    if isinstance(col, ColumnExpr) and hasattr(col, "name"):
        return f"{col.name} expression"
    return str(col)


class DatasetMergeError(DataChainParamsError):
    """Raised when merging two chains fails."""

    def __init__(
        self,
        on: MergeColType | Sequence[MergeColType],
        right_on: MergeColType | Sequence[MergeColType] | None,
        msg: str,
    ):
        """Build the error from the merge keys and the failure reason."""

        def _get_str(
            on: MergeColType | Sequence[MergeColType],
        ) -> str:
            if isinstance(on, (str, Function, ColumnExpr)) or not isinstance(
                on, Sequence
            ):
                return _get_merge_error_str(on)
            return ", ".join([_get_merge_error_str(col) for col in on])

        on_str = _get_str(on)
        right_on_str = (
            ", right_on='" + _get_str(right_on) + "'" if right_on is not None else ""
        )
        super().__init__(f"Merge error on='{on_str}'{right_on_str}: {msg}")


OutputType = DataType | Sequence[str] | dict[str, DataType] | None


class Sys(DataModel):
    """Model for internal DataChain signals `id` and `rand`."""

    id: int
    rand: int
