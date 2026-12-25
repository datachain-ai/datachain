import math
import numbers
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import TYPE_CHECKING, Any, TypeVar, get_origin

import sqlalchemy

from datachain.func.array import cosine_distance, euclidean_distance
from datachain.func.array import length as array_length
from datachain.func.conditional import and_, case, ifelse
from datachain.func.func import Func
from datachain.lib.data_model import unwrap_optional
from datachain.lib.signal_schema import SignalResolvingError, SignalSchema
from datachain.query.schema import C

if TYPE_CHECKING:
    from .datachain import DataChain

    DataChainT = TypeVar("DataChainT", bound=DataChain)

# Frozen name for the temp similarity-score column (must be deterministic
# across runs so chain hashes stay stable for checkpoint reuse).
SIMILARITY_SCORE_COL_NAME = "sim_a4f74e9a"

_METRIC_FUNCS = {
    "cosine": cosine_distance,
    "euclidean": euclidean_distance,
    "l2": euclidean_distance,
}


def _validate_column(column: Any, signals_schema: SignalSchema) -> None:
    if not isinstance(column, str):
        raise TypeError("column must be a column name string")
    if not column.strip():
        raise ValueError("column must be a non-empty string")
    resolved = signals_schema.resolve(column)
    col_type = next(iter(resolved.values.values()))
    unwrapped, _ = unwrap_optional(col_type)
    if unwrapped is Any:
        return
    target = get_origin(unwrapped) or unwrapped
    is_array = target in (list, tuple) or (
        isinstance(target, type)
        and issubclass(target, Sequence)
        and not issubclass(target, (str, bytes, bytearray))
    )
    if not is_array:
        raise TypeError(
            f"similarity_search() column '{column}' must be a sequence/list of "
            f"numbers, got {col_type}"
        )


def _validate_score_column(score_column: Any) -> str | None:
    if score_column is None:
        return None
    if not isinstance(score_column, str):
        raise TypeError("score_column must be a string or None")
    if not score_column.strip():
        raise ValueError("score_column must be a non-empty string")
    if "." in score_column:
        raise ValueError(
            "score_column must be a top-level column name (cannot contain '.')"
        )
    return score_column


def _temp_score_col(existing: Mapping[str, Any]) -> str:
    if SIMILARITY_SCORE_COL_NAME not in existing:
        return SIMILARITY_SCORE_COL_NAME
    idx = 1
    while (candidate := f"{SIMILARITY_SCORE_COL_NAME}_{idx}") in existing:
        idx += 1
    return candidate


def _validate_query(query: Any, metric: str) -> list[float]:
    if isinstance(query, (str, bytes, bytearray, Mapping, set, frozenset)):
        raise TypeError("query must be a 1D sequence of finite numbers")
    try:
        raw_query = list(query)
    except TypeError as exc:
        raise TypeError("query must be a 1D sequence of finite numbers") from exc
    if not raw_query:
        raise ValueError("query must be non-empty")

    query_list: list[float] = []
    for x in raw_query:
        if isinstance(x, bool) or not isinstance(x, (numbers.Real, Decimal)):
            raise TypeError("query elements must be finite real numbers")
        try:
            val = float(x)
        except OverflowError as exc:
            raise ValueError("query must contain only finite numbers") from exc
        if not math.isfinite(val):
            raise ValueError("query must contain only finite numbers")
        query_list.append(val)

    if metric == "cosine" and all(x == 0.0 for x in query_list):
        raise ValueError("query vector must have non-zero norm for cosine metric")
    return query_list


def _resolve_tie_break(
    tie_break: Any,
    signals_schema: SignalSchema,
    exclude_cols: set[str],
) -> list[str]:
    if tie_break is None:
        try:
            signals_schema.resolve("sys.id")
        except SignalResolvingError:
            raw: list[str] = []
        else:
            raw = ["sys.id"]
    elif isinstance(tie_break, str):
        if not tie_break:
            raise ValueError("tie_break column name must be non-empty")
        raw = [tie_break]
    elif isinstance(tie_break, (bytes, bytearray)) or not isinstance(
        tie_break, Sequence
    ):
        raise TypeError(
            "tie_break must be a column name, a sequence of column names, or None"
        )
    else:
        raw = []
        for item in tie_break:
            if not isinstance(item, str):
                raise TypeError("tie_break entries must be column name strings")
            if not item:
                raise ValueError("tie_break entries must be non-empty strings")
            raw.append(item)

    seen = set(exclude_cols)
    deduped: list[str] = []
    for col in raw:
        if col not in seen:
            seen.add(col)
            deduped.append(col)
    return deduped


def similarity_search(
    chain: "DataChainT",
    column: str,
    query: Sequence[float],
    *,
    k: int | None = 10,
    metric: str = "cosine",
    score_column: str | None = None,
    tie_break: str | Sequence[str] | None = None,
) -> "DataChainT":
    """Return rows whose ``column`` embedding is closest to ``query``."""
    if metric not in _METRIC_FUNCS:
        raise ValueError(
            f"Unsupported metric '{metric}'. Choose one of: {sorted(_METRIC_FUNCS)}"
        )
    if k is not None and (isinstance(k, bool) or not isinstance(k, int) or k < 0):
        raise ValueError(f"k must be a non-negative integer or None, got {k!r}")

    _validate_column(column, chain.signals_schema)
    validated_score_col = _validate_score_column(score_column)
    query_list = _validate_query(query, metric)

    replace_embedding_col = (
        validated_score_col is not None and validated_score_col == column
    )
    col_name: str = (
        _temp_score_col(chain.signals_schema.values)
        if validated_score_col is None or replace_embedding_col
        else validated_score_col
    )
    order_score_col: str = column if replace_embedding_col else col_name
    tie_break_cols = _resolve_tie_break(
        tie_break, chain.signals_schema, {col_name, order_score_col}
    )

    # Pre-filter NULL, empty, and wrong-dimension rows, and ALSO guard both
    # the vector operand and distance output with length(col) == N.
    # ClickHouse's QueryAnalyzer unnests subqueries and can evaluate
    # cosineDistance / L2Distance in PREWHERE on full MergeTree granules
    # before WHERE length(col) == N runs; substituting a same-length dummy
    # vector guarantees equal array lengths on every row while the outer
    # CASE yields NULL for wrong-length rows.
    valid_len = array_length(column) == len(query_list)
    qlen = len(query_list)

    def _guard_vec(c: Any, cond: Any) -> Any:
        item_type = getattr(c.type, "item_type", None)
        fill: int | float = 0 if getattr(item_type, "_python", None) is int else 0.0
        return sqlalchemy.case(
            (cond, c),
            else_=sqlalchemy.literal([fill] * qlen, type_=c.type),
        )

    safe_vec = Func(
        "safe_vec",
        inner=_guard_vec,
        cols=[column, valid_len],
        result_type=list[float],
    )
    chain = chain.filter(
        C(column).is_not(None),
        valid_len,
    ).mutate(
        **{
            col_name: case(
                (valid_len, _METRIC_FUNCS[metric](safe_vec, query_list)),
            )
        }
    )

    # (d - d) == 0.0 excludes NULL, NaN, +Inf, and -Inf portably across
    # SQLite Python, SQLite usearch, and ClickHouse while preserving valid
    # floating-point rounding near 0.0 / 2.0 (e.g. -1.19e-7 or 2.0000002).
    post_filters: list[Any] = [(C(col_name) - C(col_name)) == 0.0]
    if metric == "cosine":
        # usearch's distance_cosine_f32 returns 1.0 for zero vectors instead
        # of NULL/NaN; only invoke euclidean_distance when distance == 1.0
        # and length matches (using safe_vec so ClickHouse PREWHERE never
        # sees wrong-length arrays).
        post_filters.append(
            ifelse(
                and_(C(col_name) == 1.0, valid_len),
                euclidean_distance(safe_vec, [0.0] * qlen) > 0.0,
                True,
            )
        )

    chain = chain.filter(*post_filters)
    if replace_embedding_col:
        assert validated_score_col is not None
        # Rename before ORDER BY / LIMIT so ORDER BY ... LIMIT stays outermost.
        chain = chain.mutate(**{validated_score_col: C(col_name)})
    chain = chain.order_by(order_score_col, *tie_break_cols)
    if k is not None:
        chain = chain.limit(k)
    if validated_score_col is None:
        chain = chain.select_except(col_name)
    return chain
