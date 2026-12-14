from typing import TYPE_CHECKING, get_origin

from sqlalchemy.sql.elements import BindParameter

from datachain.lib.data_model import unwrap_optional
from datachain.lib.utils import DataChainParamsError
from datachain.sql.functions.json import json_extract, parse_path

from .func import ColT, Func, infer_col_type

if TYPE_CHECKING:
    from datachain.lib.signal_schema import SignalSchema


class _JsonExtract(Func):
    _nullable = True

    def _validate_sql_func_columns(self, signals_schema: "SignalSchema | None") -> None:
        super()._validate_sql_func_columns(signals_schema)
        if signals_schema is None or not self._db_cols:
            return
        col = self._db_cols[0]
        if isinstance(col, BindParameter) and col.value is None:
            return
        col_type = infer_col_type(signals_schema, col)
        inner, _ = unwrap_optional(col_type)
        if inner not in (str, dict, list) and get_origin(inner) not in (dict, list):
            type_name = getattr(inner, "__name__", str(inner))
            raise DataChainParamsError(
                "json_extract() requires a JSON string or collection column, "
                f"got {type_name}"
            )


def extract(col: ColT, path: str, *, result_type: type = str) -> Func:
    """Extract a value from a JSON string column as `str`, `int`, `float`, or `bool`.

    Also exported at the top level as `func.json_extract`.

    Use `$` for the root, `$.items[0].name` or `items[0].name` for nested keys,
    and `$[0]` for a root array. Array indices must be non-negative integers
    without leading zeros. Double-quote keys with special characters (e.g.
    `"my-key"`, `"0"`, `"$schema"`). Wildcards, slices, and backslash escapes
    are not supported.

    Returns `None` on invalid JSON, missing paths, JSON `null`, or
    type mismatches:

    - `bool`: strict — only JSON `true`/`false` match (not `0`/`1` or strings).
    - `int`: signed 64-bit JSON integers only.
    - `float`: JSON integers and floats.
    - `str`: strict — JSON strings only (not numbers, booleans, objects, or arrays).

    Example:
        ```py
        dc.mutate(
            name=func.json_extract("meta", "$.user.name"),
            score=func.json_extract("meta", "$.score", result_type=float),
            ok=func.json_extract("meta", "$.ok", result_type=bool),
        )
        ```

    Note:
        In Studio, JSON documents containing integer literals outside 64-bit
        bounds (`[-2**63, 2**64 - 1]`) are rejected as invalid JSON and return
        `None`.
    """
    if result_type not in (str, int, float, bool):
        raise ValueError("result_type must be str, int, float, or bool")
    return _JsonExtract(
        "json_extract",
        inner=json_extract,
        cols=[col],
        args=[parse_path(path), result_type],
        result_type=result_type,
    )
