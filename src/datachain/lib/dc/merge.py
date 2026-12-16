from collections.abc import Sequence
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Literal

import sqlalchemy
from sqlalchemy.sql.elements import ColumnClause
from sqlalchemy.sql.visitors import replacement_traverse

from datachain.func import base
from datachain.lib.schema.errors import SignalResolvingError
from datachain.lib.schema.resolver import extract_col_ref, resolve_node
from datachain.lib.utils import DataChainParamsError
from datachain.query.merge_validate import MergeValidation, flatten_keys
from datachain.query.schema import DEFAULT_DELIMITER, Column, ColumnExpr

if TYPE_CHECKING:
    from .datachain import DataChain

Function = base.Function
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


def _normalize_merge_validate(validate: MergeValidateType | None) -> str | None:
    if validate is None:
        return None
    if not isinstance(validate, str) or validate not in _MERGE_VALIDATE_MODES:
        allowed = ", ".join(repr(k) for k in _MERGE_VALIDATE_MODES)
        raise ValueError(
            f"Invalid validate argument {validate!r}. "
            f"Expected one of: {allowed}, or None."
        )
    return _MERGE_VALIDATE_MODES[validate]


def _validate_merge_on(
    on: Any,
    ds: "DataChain",
    param_name: str,
    orig_on: Any,
    orig_right_on: Any,
) -> list[Any]:
    if isinstance(on, (str, ColumnExpr)):
        return [on]
    if isinstance(on, Function):
        return [on.get_column(ds.signals_schema, table=ds._query.table)]
    if isinstance(on, Sequence) and not isinstance(on, (bytes, bytearray)):
        if not on:
            raise DatasetMergeError(
                orig_on, orig_right_on, f"'{param_name}' must not be empty"
            )
        keys: list[Any] = []
        for col in on:
            if isinstance(col, (str, ColumnExpr)):
                keys.append(col)
            elif isinstance(col, Function):
                keys.append(col.get_column(ds.signals_schema, table=ds._query.table))
            else:
                raise DatasetMergeError(
                    orig_on,
                    orig_right_on,
                    f"'{param_name}' elements must be 'str', 'Func' or "
                    f"'ColumnExpr' objects, got type '{type(col)}'",
                )
        return keys
    raise DatasetMergeError(
        orig_on,
        orig_right_on,
        f"'{param_name}' must be 'str', 'Func' or 'Sequence' object "
        f"but got type '{type(on)}'",
    )


def _is_null_literal(expr: Any) -> bool:
    if expr is None or isinstance(expr, sqlalchemy.sql.elements.Null):
        return True
    if isinstance(expr, sqlalchemy.sql.elements.BindParameter) and expr.value is None:
        return True
    if isinstance(expr, (sqlalchemy.Cast, sqlalchemy.TypeCoerce)):
        return _is_null_literal(expr.clause)
    if isinstance(
        expr,
        (sqlalchemy.sql.elements.Label, sqlalchemy.sql.elements.Grouping),
    ):
        return _is_null_literal(expr.element)
    if isinstance(expr, sqlalchemy.sql.elements.Tuple):
        return any(_is_null_literal(c) for c in expr.clauses)
    return False


def _normalized_collation(expr: ColumnExpr) -> str | None:
    """Normalize SQLite's default BINARY collation to None."""
    coll = getattr(getattr(expr, "type", None), "collation", None)
    if isinstance(coll, str) and coll.upper() == "BINARY":
        return None
    return coll


def _key_type_kind(expr: ColumnExpr) -> str | None:
    col_type = getattr(expr, "type", None)
    if col_type is None or isinstance(col_type, sqlalchemy.types.NullType):
        return None
    try:
        py_type = col_type.python_type
    except NotImplementedError:
        return None
    if py_type is bool:
        return "bool"
    if py_type in (int, float, Decimal):
        return "numeric"
    return py_type.__name__


def _validate_validated_keys(
    left_resolved: Sequence[ColumnExpr],
    right_resolved: Sequence[ColumnExpr],
    on: Any,
    right_on: Any,
) -> None:
    if any(_is_null_literal(k) for k in (*left_resolved, *right_resolved)):
        raise DatasetMergeError(
            on, right_on, "Cannot validate merge with a literal NULL join key"
        )
    left_scalars = flatten_keys(left_resolved)
    right_scalars = flatten_keys(right_resolved)
    if not left_scalars or len(left_scalars) != len(right_scalars):
        raise DatasetMergeError(
            on, right_on, "Validated merge keys must have matching arity"
        )
    for lk, rk in zip(left_scalars, right_scalars, strict=True):
        l_kind, r_kind = _key_type_kind(lk), _key_type_kind(rk)
        if l_kind is not None and r_kind is not None and l_kind != r_kind:
            raise DatasetMergeError(
                on,
                right_on,
                f"Incompatible key types for validated merge: {l_kind} vs {r_kind}",
            )
        l_coll = _normalized_collation(lk)
        r_coll = _normalized_collation(rk)
        if l_coll != r_coll:
            raise DatasetMergeError(
                on,
                right_on,
                f"Incompatible key collations for validated merge: "
                f"{l_coll!r} vs {r_coll!r}",
            )


def _get_merge_error_str(col: MergeColType) -> str:
    if isinstance(col, str):
        return col
    if isinstance(col, Function):
        return f"{col.name}()"
    if isinstance(col, Column):
        return extract_col_ref(col)[0]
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


def _rebind_merge_keys(
    keys: Sequence[MergeColType],
    old_table: Any,
    new_ds: "DataChain",
    errors: list[str] | None = None,
) -> list[MergeColType]:
    new_table = new_ds._query.table

    def rebind(element, **_kwargs):
        if isinstance(element, ColumnClause) and element.table is old_table:
            try:
                return new_ds.c(
                    element if isinstance(element, Column) else Column(element.name)
                )
            except ValueError:
                if errors is not None:
                    errors.append(f"{_get_merge_error_str(element)} in right")
                column = sqlalchemy.column(element.name, element.type)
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

    on_keys = _validate_merge_on(on, left_ds, "on", orig_on, right_on)

    right_table = right_ds._query.table
    cloned_right = left_ds._query.table.name == right_table.name
    if cloned_right:
        right_ds = right_ds.clone()

    errors: list[str] = []

    if right_on is not None:
        right_keys = _validate_merge_on(
            right_on, right_ds, "right_on", on_keys, right_on
        )
        if len(right_keys) != len(on_keys):
            raise DatasetMergeError(
                on_keys, right_on, "'on' and 'right_on' must have the same length'"
            )
        if cloned_right:
            right_keys = _rebind_merge_keys(right_keys, right_table, right_ds, errors)
    else:
        right_keys = _validate_merge_on(orig_on, right_ds, "on", orig_on, right_on)
        right_keys = _rebind_merge_keys(
            right_keys, left_ds._query.table, right_ds, errors
        )

    def _resolve(
        ds: "DataChain",
        col: str | Function | ColumnExpr,
        side: str,
    ):
        try:
            if isinstance(col, (str, Column)):
                raw = extract_col_ref(col)[0]
                node = resolve_node(
                    ds.signals_schema.graph, col, allow_tagged_root=False
                )
                if not node.is_leaf:
                    raise DatasetMergeError(
                        on_keys, right_on, f"Cannot merge on complex object '{raw}'"
                    )
                return node.column(table=ds._query.table)
            return col
        except SignalResolvingError as err:
            errors.append(f"{_get_merge_error_str(col)} in {side} ({err})")
            return None
        except ValueError:
            errors.append(f"{_get_merge_error_str(col)} in {side}")
            return None

    left_resolved = [_resolve(left_ds, left, "left") for left in on_keys]
    right_resolved = [_resolve(right_ds, right, "right") for right in right_keys]

    if errors:
        raise DatasetMergeError(
            on_keys, right_on, f"Could not resolve {', '.join(errors)}"
        )

    if normalized_validate is not None:
        _validate_validated_keys(left_resolved, right_resolved, orig_on, orig_right_on)

    ops = [
        left == right
        for left, right in zip(left_resolved, right_resolved, strict=False)
    ]

    if normalized_validate is None:
        return right_ds, ops, None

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
