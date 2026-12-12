from collections.abc import Callable
from typing import TYPE_CHECKING, Any, get_args, get_origin

from sqlalchemy import Boolean as sa_Boolean
from sqlalchemy import Float as sa_Float
from sqlalchemy import Integer
from sqlalchemy import cast as sa_cast
from sqlalchemy import distinct as sa_distinct
from sqlalchemy import func as sa_func
from sqlalchemy import literal as sa_literal
from sqlalchemy import null as sa_null
from sqlalchemy.sql.elements import ColumnElement

from datachain.lib.data_model import NULLABLE_SCALARS, unwrap_optional
from datachain.lib.utils import DataChainParamsError
from datachain.query.schema import Column, ColumnExpr
from datachain.sql.functions import aggregate
from datachain.sql.types import Boolean
from datachain.sql.types import Float as DCFloat

from .func import (
    ColT,
    Func,
    _cast_nullable_scalar,
    _literal_or_expr,
    _source_is_nullable,
    _TagAwareFunc,
    infer_col_type,
)

if TYPE_CHECKING:
    from sqlalchemy import TableClause

    from datachain import DataType
    from datachain.lib.signal_schema import SignalSchema


AggColT = str | Column | ColumnExpr | Func


class _CountFunc(_TagAwareFunc):
    """``count`` of a tagged union counts present rows (``_type_tag`` not NULL)."""

    _nullable = False

    def _tag_column(
        self,
        tag_path: str,
        label: str | None,
        table: "TableClause | None",
        signals_schema: "SignalSchema | None" = None,
    ) -> Column:
        tag = Column(tag_path)
        tag.table = table
        return self._finalize_column(sa_func.count(tag), Integer, label, signals_schema)


def count(col: AggColT | None = None) -> Func:
    """
    Returns a COUNT aggregate SQL function for the specified column.

    The COUNT function returns the number of rows. If a column or expression is
    provided, it counts the rows where that input evaluates to a non-NULL value.

    For a tagged-union column (``Optional[DataModel]`` or a multi-arm ``Union``),
    counts rows whose value is present (the ``_type_tag`` is not NULL).

    Args:
        col (str | Column | ColumnExpr | Func, optional): The column,
            column expression, or DataChain expression to count.
            If omitted, counts all rows.

    Returns:
        Func: A `Func` object representing the COUNT aggregate function.

    Example:
        ```py
        dc.group_by(
            total_signals=func.count(),
            signals_with_id=func.count("signal.id"),
            rows_with_both_scores=func.count(
                dc.C("signal.left") + dc.C("signal.right")
            ),
            partition_by="signal.category",
        )
        ```

    Notes:
        - The result column will always have an integer type.
    """
    return _CountFunc(
        "count",
        inner=sa_func.count,
        cols=[col] if col is not None else None,
        result_type=int,
        supports_window=True,
    )


class _SumFunc(Func):
    """``sum`` widens ``bool`` inputs to ``int``."""

    def get_result_type(
        self, signals_schema: "SignalSchema | None" = None
    ) -> "DataType":
        result_type = super().get_result_type(signals_schema)
        inner, is_optional = unwrap_optional(result_type)
        if inner is bool:
            return int | None if is_optional else int  # type: ignore[return-value]
        return result_type


def sum(col: AggColT) -> Func:
    """
    Returns the sum aggregate function for the specified column.

    The SUM function returns the total sum of a numeric or boolean column or
    expression in a table. It sums up all the values for the specified input.

    Args:
        col (str | Column | ColumnExpr | Func): The numeric or boolean column,
            column expression, or DataChain expression for which to calculate
            the sum.

    Returns:
        Func: A `Func` object that represents the SUM aggregate function.

    Example:
        ```py
        dc.group_by(
            files_size=func.sum("file.size"),
            total_size=func.sum(dc.C("size")),
            adjusted_size=func.sum(dc.C("size") + 1),
            partition_by="signal.category",
        )
        ```

        Compute each group's share of the total with a window sum:
        ```py
        w = func.window()
        dc.group_by(n=func.count(), partition_by="status").mutate(
            share=dc.C("n") / func.sum("n").over(w),
        )
        ```

    Notes:
        - The `sum` function should be used on numeric or boolean columns or
          expressions.
        - Boolean inputs widen to `int` (or `int | None` when nullable).
        - Otherwise, the result column type is inferred from the input expression.
        - Rows where the value is `None` are skipped.
    """
    return _SumFunc("sum", inner=aggregate._sum, cols=[col], supports_window=True)


def avg(col: AggColT) -> Func:
    """
    Returns the AVG aggregate SQL function for the specified column.

    The AVG function returns the average of a numeric column or expression in a
    table. It calculates the mean of all values in the specified input.

    Args:
        col (str | Column | ColumnExpr | Func): The numeric column, column
            expression, or DataChain expression for which to calculate the average.

    Returns:
        Func: A Func object that represents the AVG aggregate function.

    Example:
        ```py
        dc.group_by(
            avg_file_size=func.avg("file.size"),
            avg_signal_value=func.avg(dc.C("signal.value")),
            avg_adjusted_value=func.avg(
                (dc.C("signal.left") + dc.C("signal.right")) / 2
            ),
            partition_by="signal.category",
        )
        ```

    Notes:
        - The `avg` function should be used on numeric columns or expressions.
        - The result column will always be of type float.
        - Rows where the value is NULL are skipped (standard SQL aggregate behavior).
    """
    return Func(
        "avg", inner=aggregate.avg, cols=[col], result_type=float, supports_window=True
    )


def min(col: AggColT) -> Func:
    """
    Returns the MIN aggregate SQL function for the specified column.

    The MIN function returns the smallest value in the specified column or
    expression. It can be used on both numeric and non-numeric inputs.

    Args:
        col (str | Column | ColumnExpr | Func): The column, column expression,
            or DataChain expression for which to find the minimum value.

    Returns:
        Func: A Func object that represents the MIN aggregate function.

    Example:
        ```py
        dc.group_by(
            smallest_file=func.min("file.size"),
            min_signal=func.min(dc.C("signal")),
            smallest_stem=func.min(func.path.file_stem("file.path")),
            partition_by="signal.category",
        )
        ```

    Notes:
        - The `min` function can be used with numeric, date, and string inputs.
        - The result column will have the same type as the input expression.
        - Rows where the value is NULL are skipped (standard SQL aggregate behavior).
    """
    return Func("min", inner=sa_func.min, cols=[col], supports_window=True)


def max(col: AggColT) -> Func:
    """
    Returns the MAX aggregate SQL function for the given column or expression.

    The MAX function returns the largest value in the specified column or
    expression. It can be used on both numeric and non-numeric inputs.

    Args:
        col (str | Column | ColumnExpr | Func): The column, column expression,
            or DataChain expression for which to find the maximum value.

    Returns:
        Func: A Func object that represents the MAX aggregate function.

    Example:
        ```py
        dc.group_by(
            largest_file=func.max("file.size"),
            max_signal=func.max(dc.C("signal")),
            max_total=func.max(dc.C("signal.left") + dc.C("signal.right")),
            partition_by="signal.category",
        )
        ```

    Notes:
        - The `max` function can be used with numeric, date, and string inputs.
        - The result column will have the same type as the input expression.
        - Rows where the value is NULL are skipped (standard SQL aggregate behavior).
    """
    return Func("max", inner=sa_func.max, cols=[col], supports_window=True)


def any_value(col: AggColT) -> Func:
    """
    Returns the ANY_VALUE aggregate SQL function for the given column or
    expression.

    The ANY_VALUE function returns an arbitrary value from the specified column
    or expression. It is useful when you do not care which particular value is
    returned, as long as it comes from one of the rows in the group.

    Args:
        col (str | Column | ColumnExpr | Func): The column, column expression,
            or DataChain expression from which to return an arbitrary value.

    Returns:
        Func: A Func object that represents the ANY_VALUE aggregate function.

    Example:
        ```py
        dc.group_by(
            file_example=func.any_value("file.path"),
            signal_example=func.any_value(dc.C("signal.value")),
            stem_example=func.any_value(func.path.file_stem("file.path")),
            partition_by="signal.category",
        )
        ```

    Notes:
        - The `any_value` function can be used with any type of input.
        - The result column will have the same type as the input expression.
        - The result of `any_value` is non-deterministic,
          meaning it may return different values for different executions.
        - Rows where the value is NULL are skipped (standard SQL aggregate behavior).
    """
    return Func("any_value", inner=aggregate.any_value, cols=[col])


def collect(col: AggColT) -> Func:
    """
    Returns the COLLECT aggregate SQL function for the given column or expression.

    The COLLECT function gathers all values from the specified column or
    expression into an array or similar structure. It is useful for combining
    values into a collection, often for further processing or aggregation.

    Args:
        col (str | Column | ColumnExpr | Func): The column, column expression,
            or DataChain expression from which to collect values.

    Returns:
        Func: A Func object that represents the COLLECT aggregate function.

    Example:
        ```py
        dc.group_by(
            signals=func.collect("signal"),
            file_paths=func.collect(dc.C("file.path")),
            stems=func.collect(func.path.file_stem("file.path")),
            partition_by="signal.category",
        )
        ```

    Notes:
        - The `collect` function can be used with any input whose values can be
          collected.
        - The result column will have an array type derived from the input
          expression type.
    """
    return Func("collect", inner=aggregate.collect, cols=[col], is_array=True)


def concat(col: AggColT, separator="") -> Func:
    """
    Returns the CONCAT aggregate SQL function for the given column or expression.

    The CONCAT function concatenates values from the specified column or
    expression into a single string. It is useful for merging text values from
    multiple rows into a single combined value.

    Args:
        col (str | Column | ColumnExpr | Func): The string-valued column,
            column expression, or DataChain expression from which to concatenate
            values.
        separator (str, optional): The separator to use between concatenated values.
            Defaults to an empty string.

    Returns:
        Func: A Func object that represents the CONCAT aggregate function.

    Example:
        ```py
        dc.group_by(
            files=func.concat("file.path", separator=", "),
            For example, `func.count(dc.C("signal.left") + dc.C("signal.right"))`
            counts rows where both values are present.
            partition_by="signal.category",
        )
        ```

    Notes:
        - The `concat` function should be used with string-valued inputs.
        - The result column will have a string type.
        - Rows where the value is NULL are skipped (standard SQL aggregate behavior).
    """

    def inner(arg):
        return aggregate.group_concat(arg, separator)

    return Func("concat", inner=inner, cols=[col], result_type=str)


def xor_agg(col: str | Column | ColT) -> Func:
    """
    Returns the XOR aggregate SQL function for the specified column.

    Computes the bitwise XOR of all values. Order-independent, so the
    result is the same regardless of row ordering. Useful for computing
    content fingerprints when combined with ``func.string.string_hash``.

    Args:
        col: The column (typically an integer hash) to XOR-aggregate.

    Returns:
        Func: A ``Func`` object that represents the XOR aggregate function.

    Example:
        ```py
        dc.group_by(
            fingerprint=func.xor_agg(func.string.string_hash("file.path", "file.etag")),
        )
        ```

    Notes:
        - Rows where the value is NULL are skipped (standard SQL aggregate behavior).
    """
    return Func("xor_agg", inner=aggregate.xor_agg, cols=[col], result_type=int)


class _AggFunc(Func):
    """Aggregate ``Func`` with first-column typing and explicit nullability."""

    _nullable = True

    def _result_type_from_db_cols(
        self, signals_schema: "SignalSchema"
    ) -> "DataType | None":
        return (
            infer_col_type(signals_schema, self._db_cols[0]) if self._db_cols else None
        )


def arg_max(
    val: AggColT,
    order: AggColT,
    *,
    tie_break: AggColT | None = None,
) -> Func:
    """Return ``val`` for the row with the maximum non-``None`` ``order`` in the group.

    Ignores ``None`` ``order`` values; returns ``None`` (or ``[]``/``{}`` for
    arrays/dicts) if none exist. Breaks ties by maximizing ``tie_break``.

    Example:
        ```py
        dc.group_by(
            best_answer=func.arg_max("answer", "score", tie_break="id"),
            partition_by="task_id",
        )
        ```
    """
    cols = [val, order] if tie_break is None else [val, order, tie_break]
    return _AggFunc("arg_max", inner=aggregate.arg_max, cols=cols)


def arg_min(
    val: AggColT,
    order: AggColT,
    *,
    tie_break: AggColT | None = None,
) -> Func:
    """Return ``val`` for the row with the minimum non-``None`` ``order`` in the group.

    Ignores ``None`` ``order`` values; returns ``None`` (or ``[]``/``{}`` for
    arrays/dicts) if none exist. Breaks ties by minimizing ``tie_break``.

    Example:
        ```py
        dc.group_by(
            fastest_run=func.arg_min("run_id", "latency_ms", tie_break="run_id"),
            partition_by="task_id",
        )
        ```
    """
    cols = [val, order] if tie_break is None else [val, order, tie_break]
    return _AggFunc("arg_min", inner=aggregate.arg_min, cols=cols)


def count_distinct(col: AggColT) -> Func:
    """Return the count of distinct non-``None`` values in ``col``.

    Always returns a non-nullable ``int`` (``0`` when empty).
    """
    return _AggFunc(
        "count_distinct",
        inner=lambda c: sa_func.count(sa_distinct(c)),
        cols=[col],
        result_type=int,
        nullable=False,
    )


def stddev(col: AggColT, *, pop: bool = False) -> Func:
    """Return sample (``pop=False``) or population (``pop=True``) standard deviation.

    Ignores ``None`` values; returns ``None`` when fewer than 2 (sample) or 1
    (population) non-``None`` values exist, or if any non-``None`` value in the
    group is non-finite.

    Note:
        In local execution, IEEE ``NaN`` inputs are ignored (while ``±inf`` yields
        ``None``); in Studio/distributed execution, ``NaN`` propagates and yields
        ``None`` for the group.
    """
    return _AggFunc(
        "stddev",
        inner=aggregate.stddev_pop if pop else aggregate.stddev_samp,
        cols=[col],
        result_type=float,
    )


def pass_at_k(
    n: AggColT | float | None,
    c: AggColT | float | None,
    k: int,
) -> Func:
    """Return the unbiased ``pass@k`` estimator, ``1 - C(n - c, k) / C(n, k)``.

    Pass aggregate expressions (like ``func.count()`` and ``func.sum(...)``)
    inside ``group_by()``, or pre-aggregated count columns inside ``mutate()``.
    Returns ``None`` if ``n`` or ``c`` is ``None``, bool, non-finite, or
    non-integral, or when ``k < 1``, ``n < k``, ``c < 0``, or ``c > n``; returns
    ``1.0`` when ``n - c < k``.

    Example:
        ```py
        dc.group_by(
            pass_at_5=func.pass_at_k(func.count(), func.sum("passed"), 5),
            partition_by="task_id",
        )
        ```
    """
    return _pass_k("pass_at_k", aggregate.pass_at_k, n, c, k)


def _pass_k(
    name: str,
    inner_fn: Any,
    n: AggColT | float | None,
    c: AggColT | float | None,
    k: int,
) -> Func:
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError(f"{name}() requires an integer k")
    cols: list[ColT] = [
        sa_null()
        if v is None or isinstance(v, bool)
        else sa_literal(v)
        if isinstance(v, (int, float))
        else v
        for v in (n, c)
    ]

    def _inner(n_expr: Any, c_expr: Any, k_arg: Any) -> Any:
        return inner_fn(
            *(
                sa_null()
                if isinstance(getattr(a, "type", None), (Boolean, sa_Boolean))
                else a
                for a in (n_expr, c_expr)
            ),
            k_arg,
        )

    return _AggFunc(name, inner=_inner, cols=cols, args=[k], result_type=float)


def pass_hat_k(
    n: AggColT | float | None,
    c: AggColT | float | None,
    k: int,
) -> Func:
    """Return the unbiased ``pass^k`` consistency estimator, ``C(c, k) / C(n, k)``.

    Pass aggregate expressions (like ``func.count()`` and ``func.sum(...)``)
    inside ``group_by()``, or pre-aggregated count columns inside ``mutate()``.
    Returns ``None`` if ``n`` or ``c`` is ``None``, bool, non-finite, or
    non-integral, or when ``k < 1``, ``n < k``, ``c < 0``, or ``c > n``; returns
    ``0.0`` when ``c < k``.

    Example:
        ```py
        dc.group_by(
            pass_hat_4=func.pass_hat_k(func.count(), func.sum("passed"), 4),
            partition_by="task_id",
        )
        ```
    """
    return _pass_k("pass_hat_k", aggregate.pass_hat_k, n, c, k)


class _RankingFunc(Func):
    """Ranking window functions (row_number/rank/dense_rank) have no frame."""

    _uses_window_frame = False


def row_number() -> Func:
    """
    Returns the ROW_NUMBER window function for SQL queries.

    The ROW_NUMBER function assigns a unique sequential integer to rows
    within a partition of a result set, starting from 1 for the first row
    in each partition. It is commonly used to generate row numbers within
    partitions or ordered results.

    Returns:
        Func: A Func object that represents the ROW_NUMBER window function.

    Example:
        ```py
        window = func.window(partition_by="signal.category", order_by="created_at")
        dc.mutate(
            row_number=func.row_number().over(window),
        )
        ```

    Note:
        - The result column will always be of type int.
    """
    return _RankingFunc(
        "row_number", inner=sa_func.row_number, result_type=int, is_window=True
    )


def rank() -> Func:
    """
    Returns the RANK window function for SQL queries.

    The RANK function assigns a rank to each row within a partition of a result set,
    with gaps in the ranking for ties. Rows with equal values receive the same rank,
    and the next rank is skipped (i.e., if two rows are ranked 1,
    the next row is ranked 3).

    Returns:
        Func: A Func object that represents the RANK window function.

    Example:
        ```py
        window = func.window(partition_by="signal.category", order_by="created_at")
        dc.mutate(
            rank=func.rank().over(window),
        )
        ```

    Notes:
        - The result column will always be of type int.
        - The RANK function differs from ROW_NUMBER in that rows with the same value
          in the ordering column(s) receive the same rank.
    """
    return _RankingFunc("rank", inner=sa_func.rank, result_type=int, is_window=True)


def dense_rank() -> Func:
    """
    Returns the DENSE_RANK window function for SQL queries.

    The DENSE_RANK function assigns a rank to each row within a partition
    of a result set, without gaps in the ranking for ties. Rows with equal values
    receive the same rank, but the next rank is assigned consecutively
    (i.e., if two rows are ranked 1, the next row will be ranked 2).

    Returns:
        Func: A Func object that represents the DENSE_RANK window function.

    Example:
        ```py
        window = func.window(partition_by="signal.category", order_by="created_at")
        dc.mutate(
            dense_rank=func.dense_rank().over(window),
        )
        ```

    Notes:
        - The result column will always be of type int.
        - The DENSE_RANK function differs from RANK in that it does not leave gaps
          in the ranking for tied values.
    """
    return _RankingFunc(
        "dense_rank", inner=sa_func.dense_rank, result_type=int, is_window=True
    )


def first(col: AggColT) -> Func:
    """
    Returns the FIRST_VALUE window function for SQL queries.

    The FIRST_VALUE function returns the first value in an ordered set of values
    within a partition. The first value is determined by the specified order and
    can be useful for retrieving the leading value of a column or expression in a
    group of rows.

    Args:
        col (str | Column | ColumnExpr | Func): The column, column expression,
            or DataChain expression from which to retrieve the first value.

    Returns:
        Func: A Func object that represents the FIRST_VALUE window function.

    Example:
        ```py
        window = func.window(partition_by="signal.category", order_by="created_at")
        dc.mutate(
            first_file=func.first("file.path").over(window),
            first_signal=func.first(dc.C("signal.value")).over(window),
            first_stem=func.first(func.path.file_stem("file.path")).over(window),
        )
        ```

    Note:
        - The result of `first_value` will always reflect the value of the first row
          in the specified order.
        - The result column will have the same type as the input expression.
    """
    return Func("first", inner=sa_func.first_value, cols=[col], is_window=True)


class _LagLeadFunc(Func):
    """Window ``lag``/``lead`` function with nullability and default validation.

    Returns a nullable type when no ``default`` is provided (since boundary
    rows evaluate to NULL), or when the source column or default expression is
    itself nullable. Ignores user-supplied ``rows``/``range_`` frame clauses and
    emits a full-partition ``ROWS`` frame so ClickHouse ``*InFrame`` functions
    read across the entire partition.
    """

    _uses_window_frame = False
    _default_window_rows = (None, None)

    def __init__(
        self,
        name: str,
        inner: Callable,
        col: AggColT,
        offset: int = 1,
        default: Any = None,
    ) -> None:
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise DataChainParamsError(
                f"{name}() offset must be a non-negative integer, got {offset!r}"
            )
        args: list[Any] = [offset] if default is None else [offset, default]
        super().__init__(
            name,
            inner=inner,
            cols=[col],
            args=args,
            is_window=True,
        )

    @property
    def _offset(self) -> int:
        return self.args[0]

    @property
    def _default(self) -> Any:
        return self.args[1] if len(self.args) > 1 else None

    def _validate_default(
        self,
        signals_schema: "SignalSchema | None",
        col_type: "DataType",
    ) -> None:
        default = self._default
        if default is None:
            return
        inner, _ = unwrap_optional(col_type)
        inner_origin = get_origin(inner)
        if isinstance(default, (ColumnElement, Func)):
            default_type = infer_col_type(signals_schema, default)
            default_inner, _ = unwrap_optional(default_type)
            compatible = default_inner == inner or (
                inner is float and default_inner is int
            )
            default_repr: Any = default_inner
        elif inner_origin is list and isinstance(default, list):
            elem_type = get_args(inner)[0] if get_args(inner) else Any
            elem_inner, elem_opt = unwrap_optional(elem_type)
            compatible = elem_type is Any or all(
                (v is None and elem_opt)
                or type(v) is elem_inner
                or (
                    elem_inner is float
                    and isinstance(v, int)
                    and not isinstance(v, bool)
                )
                for v in default
            )
            default_repr = list
        elif inner_origin is dict and isinstance(default, dict):
            key_type, val_type = (
                get_args(inner) if len(get_args(inner)) == 2 else (Any, Any)
            )
            compatible = all(
                (key_type is Any or type(k) is key_type)
                and (val_type is Any or type(v) is val_type)
                for k, v in default.items()
            )
            default_repr = dict
        else:
            default_inner = type(default)
            compatible = default_inner is inner or (
                inner is float and default_inner is int
            )
            default_repr = default_inner
        if not compatible:
            col_name = getattr(inner, "__name__", str(inner))
            def_name = getattr(default_repr, "__name__", str(default_repr))
            raise DataChainParamsError(
                f"{self.name}() default value of type {def_name} is incompatible "
                f"with column type {col_name}"
            )

    def is_nullable_result(
        self,
        signals_schema: "SignalSchema | None",
        col_type: "DataType | None" = None,
    ) -> bool:
        if signals_schema is None:
            return False
        if col_type is None:
            col_type = self.get_result_type(signals_schema)
        self._validate_default(signals_schema, col_type)
        default = self._default
        inner, _ = unwrap_optional(col_type)
        if inner not in NULLABLE_SCALARS:
            return False
        if default is None:
            return self._offset > 0 or super().is_nullable_result(
                signals_schema, col_type
            )
        if isinstance(default, (ColumnElement, Func)) and _source_is_nullable(
            default, signals_schema
        ):
            return True
        return super().is_nullable_result(signals_schema, col_type)

    def _build_func_col(
        self,
        cols: list[Any],
        args: list[Any],
        kwargs: dict[str, Any],
        col_type: "DataType",
        sql_type: Any,
    ) -> Any:
        is_nullable = getattr(sql_type, "dc_nullable", False)
        col_expr = (
            _cast_nullable_scalar(cols[0], col_type, sql_type)
            if is_nullable
            else cols[0]
        )
        sql_args: list[Any] = [args[0]]
        if len(args) > 1:
            def_expr = _literal_or_expr(args[1], sql_type=sql_type)
            if isinstance(sql_type, DCFloat) and not isinstance(
                getattr(def_expr, "type", None), (DCFloat, sa_Float)
            ):
                def_expr = sa_cast(def_expr, sql_type)
            elif is_nullable:
                def_expr = _cast_nullable_scalar(def_expr, col_type, sql_type)
            sql_args.append(def_expr)
        return self.inner(col_expr, *sql_args)


def lag(col: AggColT, offset: int = 1, default: Any = None) -> Func:
    """
    Returns the LAG window function.

    The LAG function accesses data from a previous row in the same partition
    at the given row offset before the current row.

    Args:
        col (str | Column | ColumnExpr | Func): The column, column expression,
            or DataChain expression to retrieve from a preceding row.
        offset (int, optional): Number of rows before the current row.
            Must be a non-negative integer. Defaults to 1.
        default (Any, optional): Value returned when the offset falls outside
            the partition bounds. Must match the column's type. Defaults to
            `None`.

    Returns:
        Func: A Func object representing the LAG window function.

    Example:
        ```py
        w = func.window(partition_by="episode_id", order_by="ts")
        dc.mutate(
            prev_ts=func.lag("ts", 1).over(w),
            # For numeric timestamps (e.g. int/float epoch seconds):
            dt=dc.C("ts") - func.lag("ts", 1).over(w),
        )
        ```

    Notes:
        - Any `rows` or `range_` frame on the window is ignored for `lag`.
        - For computing time deltas (`dt`) on `datetime` columns, use
          `func.timestamp_diff(C("ts"), func.lag("ts", 1).over(w))` rather than
          `-`, since `-` subtraction on `datetime` columns varies across
          execution environments.
        - Collection (`list`) columns are not wrapped in `Optional`; boundary
          rows yield `None` locally and `[]` in Studio/distributed execution.
    """
    return _LagLeadFunc(
        "lag", inner=aggregate.lag, col=col, offset=offset, default=default
    )


def lead(col: AggColT, offset: int = 1, default: Any = None) -> Func:
    """
    Returns the LEAD window function.

    The LEAD function accesses data from a subsequent row in the same partition
    at the given row offset after the current row.

    Args:
        col (str | Column | ColumnExpr | Func): The column, column expression,
            or DataChain expression to retrieve from a following row.
        offset (int, optional): Number of rows after the current row.
            Must be a non-negative integer. Defaults to 1.
        default (Any, optional): Value returned when the offset falls outside
            the partition bounds. Must match the column's type. Defaults to
            `None`.

    Returns:
        Func: A Func object representing the LEAD window function.

    Example:
        ```py
        w = func.window(partition_by="episode_id", order_by="ts")
        dc.mutate(
            next_state=func.lead("state", 1, "end").over(w),
        )
        ```

    Notes:
        - Any `rows` or `range_` frame on the window is ignored for `lead`.
        - Collection (`list`) columns are not wrapped in `Optional`; boundary
          rows yield `None` locally and `[]` in Studio/distributed execution.
    """
    return _LagLeadFunc(
        "lead", inner=aggregate.lead, col=col, offset=offset, default=default
    )
