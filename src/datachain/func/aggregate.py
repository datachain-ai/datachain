from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from types import UnionType
from typing import TYPE_CHECKING, Annotated, Any, Union, get_args, get_origin

from sqlalchemy import Float as sa_Float
from sqlalchemy import Integer
from sqlalchemy import and_ as sa_and
from sqlalchemy import case as sa_case
from sqlalchemy import cast as sa_cast
from sqlalchemy import distinct as sa_distinct
from sqlalchemy import func as sa_func
from sqlalchemy import literal as sa_literal
from sqlalchemy import null as sa_null
from sqlalchemy.sql.elements import (
    BindParameter,
    ClauseElement,
    ColumnClause,
    ColumnElement,
    FunctionFilter,
    Label,
    Null,
    Over,
    UnaryExpression,
    WithinGroup,
)
from sqlalchemy.sql.functions import FunctionElement
from sqlalchemy.sql.sqltypes import NullType as sa_NullType
from sqlalchemy.sql.visitors import iterate

from datachain.lib.convert.sql_to_python import sql_to_python
from datachain.lib.data_model import (
    NULLABLE_SCALARS,
    is_mapping_annotation,
    is_sequence_annotation,
    unwrap_optional,
)
from datachain.lib.model_store import ModelStore
from datachain.lib.schema.graph import lookup_node, multiarm_root_error
from datachain.lib.utils import DataChainParamsError
from datachain.query.schema import Column, ColumnExpr
from datachain.sql.functions import aggregate
from datachain.sql.types import DateTime as DCDateTime
from datachain.sql.types import Float as DCFloat
from datachain.sql.types import String as DCString

from .func import (
    _SUBQUERY_TYPES,
    ColT,
    Func,
    _enrich_and_bind,
    _is_null_literal,
    _source_is_nullable,
    _TagAwareFunc,
    expand_func_binds,
    infer_col_type,
)
from .window import _ORDER_MODIFIERS, contains_window

if TYPE_CHECKING:
    from sqlalchemy.sql.selectable import TableClause

    from datachain import DataType
    from datachain.lib.signal_schema import SignalSchema


AggColT = str | Column | ColumnExpr | Func
WhereT = ColumnExpr | Func


_SQL_AGG_NAMES = frozenset(
    str.split(
        "count sum avg min max any_value collect xor_agg group_concat "
        "aggregate_strings json_group_array json_agg json_object_agg "
        "count_distinct stddev stddev_samp stddev_pop var_samp var_pop "
        "variance arg_max arg_min argmax argmin array_agg string_agg "
        "bool_and bool_or every bit_and bit_or bit_xor median mode "
        "percentile_cont percentile_disc total avgif countif sumif "
        "grouparray uniq uniqexact"
    )
)


def _any_in_expr(
    obj: Any,
    predicate: Callable[[Any], bool],
    *,
    skip_windowed: bool = False,
) -> bool:
    if isinstance(obj, _SUBQUERY_TYPES) or (
        skip_windowed
        and (
            isinstance(obj, Over) or (isinstance(obj, Func) and obj.window is not None)
        )
    ):
        return False
    if predicate(obj):
        return True
    if isinstance(obj, Func):
        children: Any = (*obj.cols, *obj.args, *obj.kwargs.values())
    elif isinstance(obj, BindParameter):
        children = (obj.value,)
    elif isinstance(obj, dict):
        children = obj.values()
    elif isinstance(obj, (tuple, list)):
        children = obj
    elif isinstance(obj, ClauseElement):
        children = obj.get_children()
    else:
        return False
    return any(
        _any_in_expr(c, predicate, skip_windowed=skip_windowed) for c in children
    )


class _ConditionalAggFunc(Func):
    """SQL aggregate function supporting an optional ``where`` predicate."""

    is_agg = True
    _allow_non_scalar_with_where: bool = False

    def __init__(
        self,
        name: str,
        inner: Callable,
        cols: Sequence[ColT] | None = None,
        *,
        where: WhereT | None = None,
        result_type: "DataType | None" = None,
        supports_window: bool = True,
        nullable: bool | None = None,
    ) -> None:
        for col in cols or ():
            if not isinstance(col, (str, ColumnElement, Func)):
                raise DataChainParamsError(
                    f"{name}() column must be a str, ColumnExpr, or Func, "
                    f"got {type(col).__name__}"
                )
        if where is not None:
            if not isinstance(where, (ColumnElement, Func)):
                raise DataChainParamsError(
                    f"{name}() 'where' must be a column expression or Func, "
                    f"got {type(where).__name__}"
                )
            if _has_order_modifier(where):
                raise DataChainParamsError(
                    f"{name}() 'where' cannot use ordering modifiers "
                    "(.asc()/.desc()/nulls_first()/nulls_last())"
                )
            if contains_window(where):
                raise DataChainParamsError(
                    f"{name}() 'where' cannot contain window functions"
                )
            if _contains_unwindowed_aggregate(where):
                raise DataChainParamsError(
                    f"{name}() 'where' cannot contain aggregate functions"
                )
            # Filtered aggregates (except count/count_distinct) can match zero rows
            # in a group and return SQL NULL even for non-nullable inputs.
            if nullable is None and self._nullable is None:
                nullable = True
        super().__init__(
            name,
            inner=inner,
            cols=cols,
            kwargs={"where": where} if where is not None else None,
            result_type=result_type,
            supports_window=supports_window,
            nullable=nullable,
            is_agg=True,
        )

    @property
    def where(self) -> WhereT | None:
        return self.kwargs.get("where")

    def _validate_sql_func_columns(
        self,
        signals_schema: "SignalSchema | None",
    ) -> None:
        super()._validate_sql_func_columns(signals_schema)
        if (
            signals_schema is None
            or self.where is None
            or self._allow_non_scalar_with_where
            or not self.cols
        ):
            return
        col_type = infer_col_type(signals_schema, self.cols[0])
        if _is_non_scalar_type(col_type):
            type_name = getattr(col_type, "__name__", str(col_type))
            raise DataChainParamsError(
                f"{self.name}() with 'where' requires a scalar column or "
                f"expression, got {type_name}"
            )

    def _resolve_where(
        self,
        signals_schema: "SignalSchema | None",
        table: "TableClause | None",
    ) -> ColumnElement[Any]:
        where = self.where
        assert where is not None
        if isinstance(where, Func):
            if signals_schema is not None:
                res_type = where.get_result_type(signals_schema)
                if unwrap_optional(res_type)[0] is not bool:
                    raise DataChainParamsError(
                        f"{self.name}() 'where' must evaluate to bool, "
                        f"got {getattr(res_type, '__name__', str(res_type))}"
                    )
            cond: ColumnElement[Any] = where.get_column(signals_schema, table=table)
        else:
            cond = where

        cond = expand_func_binds(cond, signals_schema, table=table)
        while isinstance(cond, Label):
            cond = cond.element
        cond = _enrich_and_bind(cond, signals_schema, table, normalize_sa_cols=True)
        if signals_schema is None:
            return cond

        stack: list[ClauseElement] = [cond]
        while stack:
            node = stack.pop()
            if isinstance(node, _SUBQUERY_TYPES):
                continue
            if isinstance(node, ColumnClause) and not node.is_literal:
                if node.table is not None and node.table is not table:
                    continue
                col_node = lookup_node(
                    signals_schema.graph, node.name, allow_dunder=True
                )
                if col_node is None or col_node.is_type_tag:
                    continue
                if (err := multiarm_root_error(col_node.dotted, col_node)) is not None:
                    raise err
                if ModelStore.is_pydantic(unwrap_optional(col_node.typ)[0]):
                    raise DataChainParamsError(
                        f"Function {self.name} doesn't support complex object "
                        f"columns like '{col_node.dotted}'. Use a leaf field (e.g., "
                        f"'{col_node.dotted}.path') or use UDFs to operate on complex "
                        "objects."
                    )
                continue
            stack.extend(c for c in node.get_children() if isinstance(c, ClauseElement))

        if not isinstance(where, Func):
            got: Any = (
                None
                if _is_null_literal(cond)
                else bool
                if isinstance(cond.type, sa_NullType)
                else sql_to_python(cond)
            )
            if got is not bool:
                raise DataChainParamsError(
                    f"{self.name}() 'where' must evaluate to bool, "
                    f"got {getattr(got, '__name__', str(got))}"
                )
        return cond

    def _resolve_kwargs(
        self,
        sql_type: Any,
        signals_schema: "SignalSchema | None",
        table: "TableClause | None",
    ) -> dict[str, Any]:
        if self.where is None:
            return super()._resolve_kwargs(sql_type, signals_schema, table)
        return {"where": self._resolve_where(signals_schema, table)}

    def _apply_where(
        self,
        val: ColumnElement[Any] | None,
        cond: ColumnElement[Any],
    ) -> ColumnElement[Any]:
        while isinstance(val, Label):
            val = val.element
        return sa_case((cond, sa_literal(1) if val is None else val), else_=sa_null())

    def _build_func_col(
        self,
        cols: list[Any],
        args: list[Any],
        kwargs: dict[str, Any],
        col_type: "DataType",
        sql_type: Any,
    ) -> Any:
        if "where" not in kwargs:
            return super()._build_func_col(cols, args, kwargs, col_type, sql_type)
        return self.inner(self._apply_where(cols[0] if cols else None, kwargs["where"]))


class _CountFunc(_TagAwareFunc, _ConditionalAggFunc):
    """``count`` of a tagged union counts present rows."""

    _nullable = False
    _allow_non_scalar_with_where = True

    def _apply_where(
        self,
        val: ColumnElement[Any] | None,
        cond: ColumnElement[Any],
    ) -> ColumnElement[Any]:
        while isinstance(val, Label):
            val = val.element
        pred = cond if val is None else sa_and(cond, val.is_not(None))
        return sa_case((pred, sa_literal(1)), else_=sa_null())

    def _tag_column(
        self,
        tag: Column,
        label: str | None,
        signals_schema: "SignalSchema",
        table: Any = None,
    ) -> Column:
        arg: ColumnElement[Any] = (
            self._apply_where(tag, self._resolve_where(signals_schema, table))
            if self.where is not None
            else tag
        )
        return self._finalize_column(sa_func.count(arg), Integer, label, signals_schema)


def count(col: AggColT | None = None, *, where: WhereT | None = None) -> Func:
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
        where (ColumnExpr | Func, optional): Optional boolean predicate;
            only matching rows are counted.

    Returns:
        Func: A `Func` object representing the COUNT aggregate function.

    Example:
        ```py
        dc.group_by(
            total_signals=func.count(),
            passed=func.count(where=dc.C("score") >= 0.8),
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
        where=where,
        result_type=int,
        supports_window=True,
    )


def sum(col: AggColT, *, where: WhereT | None = None) -> Func:
    """
    Returns the sum aggregate function for the specified column.

    The SUM function returns the total sum of a numeric column or expression
    in a table. It sums up all the values for the specified input.

    Args:
        col (str | Column | ColumnExpr | Func): The numeric column, column
            expression, or DataChain expression for which to calculate the sum.
        where (ColumnExpr | Func, optional): Optional boolean predicate;
            only matching rows are included (returns `None` when none match).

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

        Compute the total across all groups with a window sum:
        ```py
        w = func.window()
        dc.group_by(n=func.count(), partition_by="status").mutate(
            total=func.sum("n").over(w),
        )
        ```

    Notes:
        - The `sum` function should be used on numeric columns or expressions.
        - The result column type is inferred from the input expression.
        - Rows where the value is `None` are skipped.
    """
    return _ConditionalAggFunc("sum", inner=sa_func.sum, cols=[col], where=where)


def avg(col: AggColT, *, where: WhereT | None = None) -> Func:
    """
    Returns the AVG aggregate SQL function for the specified column.

    The AVG function returns the average of a numeric column or expression in a
    table. It calculates the mean of all values in the specified input.

    Args:
        col (str | Column | ColumnExpr | Func): The numeric column, column
            expression, or DataChain expression for which to calculate the average.
        where (ColumnExpr | Func, optional): Optional boolean predicate;
            only matching rows are included (returns `None` when none match).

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
    return _ConditionalAggFunc(
        "avg",
        inner=aggregate.avg,
        cols=[col],
        where=where,
        result_type=float,
        supports_window=True,
    )


def min(col: AggColT, *, where: WhereT | None = None) -> Func:
    """
    Returns the MIN aggregate SQL function for the specified column.

    The MIN function returns the smallest value in the specified column or
    expression. It can be used on both numeric and non-numeric inputs.

    Args:
        col (str | Column | ColumnExpr | Func): The column, column expression,
            or DataChain expression for which to find the minimum value.
        where (ColumnExpr | Func, optional): Optional boolean predicate;
            only matching rows are included (returns `None` when none match).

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
    return _ConditionalAggFunc("min", inner=sa_func.min, cols=[col], where=where)


def max(col: AggColT, *, where: WhereT | None = None) -> Func:
    """
    Returns the MAX aggregate SQL function for the given column or expression.

    The MAX function returns the largest value in the specified column or
    expression. It can be used on both numeric and non-numeric inputs.

    Args:
        col (str | Column | ColumnExpr | Func): The column, column expression,
            or DataChain expression for which to find the maximum value.
        where (ColumnExpr | Func, optional): Optional boolean predicate;
            only matching rows are included (returns `None` when none match).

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
    return _ConditionalAggFunc("max", inner=sa_func.max, cols=[col], where=where)


class _AnyValueFunc(_ConditionalAggFunc):
    """``any_value`` aggregate supporting an optional ``where`` predicate."""

    _allow_non_scalar_with_where = True

    def _build_func_col(
        self,
        cols: list[Any],
        args: list[Any],
        kwargs: dict[str, Any],
        col_type: "DataType",
        sql_type: Any,
    ) -> Any:
        if "where" not in kwargs:
            return self.inner(*cols)
        val = cols[0]
        while isinstance(val, Label):
            val = val.element
        return aggregate.any_value_if(val, kwargs["where"])


def any_value(col: AggColT, *, where: WhereT | None = None) -> Func:
    """
    Returns the ANY_VALUE aggregate SQL function for the given column or
    expression.

    The ANY_VALUE function returns an arbitrary value from the specified column
    or expression. It is useful when you do not care which particular value is
    returned, as long as it comes from one of the rows in the group.

    Args:
        col (str | Column | ColumnExpr | Func): The column, column expression,
            or DataChain expression from which to return an arbitrary value.
        where (ColumnExpr | Func, optional): Optional boolean predicate;
            only matching rows are considered (returns `None`, or `[]`/`{}` for
            arrays/dicts, when none match).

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
    return _AnyValueFunc(
        "any_value",
        inner=aggregate.any_value,
        cols=[col],
        where=where,
        supports_window=False,
    )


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
    return Func(
        "collect", inner=aggregate.collect, cols=[col], is_array=True, is_agg=True
    )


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

    return Func("concat", inner=inner, cols=[col], result_type=str, is_agg=True)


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
    return Func(
        "xor_agg", inner=aggregate.xor_agg, cols=[col], result_type=int, is_agg=True
    )


class _AggFunc(Func):
    """Aggregate ``Func`` with first-column typing and explicit nullability."""

    _nullable = True
    is_agg = True

    def _result_type_from_db_cols(
        self, signals_schema: "SignalSchema"
    ) -> "DataType | None":
        return infer_col_type(signals_schema, self.cols[0]) if self.cols else None


def _has_order_modifier(expr: Any) -> bool:
    return _any_in_expr(
        expr,
        lambda n: isinstance(n, UnaryExpression) and n.modifier in _ORDER_MODIFIERS,
    )


def _is_non_scalar_type(typ: Any) -> bool:
    inner, _ = unwrap_optional(typ)
    if get_origin(inner) is Annotated:
        inner, _ = unwrap_optional(get_args(inner)[0])
    if (
        inner in (list, dict)
        or is_sequence_annotation(inner)
        or is_mapping_annotation(inner)
        or ModelStore.is_pydantic(inner)
    ):
        return True
    if get_origin(inner) in (Union, UnionType):
        return any(
            _is_non_scalar_type(arm) for arm in get_args(inner) if arm is not type(None)
        )
    return False


class _ArgExtremumFunc(_ConditionalAggFunc):
    """``arg_max``/``arg_min`` validating scalar ordering, tie-break, and ``where``."""

    _nullable = True
    _allow_non_scalar_with_where = True

    def __init__(
        self,
        name: str,
        inner: Callable,
        cols: list[AggColT],
        *,
        where: WhereT | None = None,
    ) -> None:
        for role, col in zip(("order", "tie_break"), cols[1:], strict=False):
            if _has_order_modifier(col):
                raise DataChainParamsError(
                    f"{name}() '{role}' cannot use ordering modifiers "
                    "(.asc()/.desc()/nulls_first()/nulls_last())"
                )
        super().__init__(
            name,
            inner=inner,
            cols=cols,
            where=where,
            supports_window=False,
        )

    def _result_type_from_db_cols(
        self, signals_schema: "SignalSchema"
    ) -> "DataType | None":
        return infer_col_type(signals_schema, self.cols[0]) if self.cols else None

    def _validate_sql_func_columns(
        self,
        signals_schema: "SignalSchema | None",
    ) -> None:
        super()._validate_sql_func_columns(signals_schema)
        if not signals_schema:
            return
        for role, arg in zip(("order", "tie_break"), self.cols[1:], strict=False):
            col_type = infer_col_type(signals_schema, arg)
            if _is_non_scalar_type(col_type):
                type_name = getattr(col_type, "__name__", str(col_type))
                raise DataChainParamsError(
                    f"{self.name}() '{role}' requires a scalar column or "
                    f"expression, got {type_name}"
                )

    def _build_func_col(
        self,
        cols: list[Any],
        args: list[Any],
        kwargs: dict[str, Any],
        col_type: "DataType",
        sql_type: Any,
    ) -> Any:
        if "where" not in kwargs:
            return self.inner(*cols)
        val, order, *rest = cols
        return self.inner(val, self._apply_where(order, kwargs["where"]), *rest)


def arg_max(
    val: AggColT,
    order: AggColT,
    *,
    tie_break: AggColT | None = None,
    where: WhereT | None = None,
) -> Func:
    """Return ``val`` for the row with the maximum non-``None`` ``order`` in the group.

    Ignores ``None`` ``order`` values (and rows where ``where`` is false or
    ``None``); returns ``None`` (or ``[]``/``{}`` for arrays/dicts) if none
    exist. Breaks ties by maximizing ``tie_break``.

    Example:
        ```py
        dc.group_by(
            best_answer=func.arg_max("answer", "score", tie_break="id"),
            best_valid=func.arg_max("answer", "score", where=dc.C("is_valid")),
            partition_by="task_id",
        )
        ```
    """
    cols = [val, order] if tie_break is None else [val, order, tie_break]
    return _ArgExtremumFunc("arg_max", inner=aggregate.arg_max, cols=cols, where=where)


def arg_min(
    val: AggColT,
    order: AggColT,
    *,
    tie_break: AggColT | None = None,
    where: WhereT | None = None,
) -> Func:
    """Return ``val`` for the row with the minimum non-``None`` ``order`` in the group.

    Ignores ``None`` ``order`` values (and rows where ``where`` is false or
    ``None``); returns ``None`` (or ``[]``/``{}`` for arrays/dicts) if none
    exist. Breaks ties by minimizing ``tie_break``.

    Example:
        ```py
        dc.group_by(
            fastest_run=func.arg_min("run_id", "latency_ms", tie_break="run_id"),
            fastest_ok=func.arg_min("run_id", "latency_ms", where=dc.C("passed")),
            partition_by="task_id",
        )
        ```
    """
    cols = [val, order] if tie_break is None else [val, order, tie_break]
    return _ArgExtremumFunc("arg_min", inner=aggregate.arg_min, cols=cols, where=where)


def count_distinct(col: AggColT, *, where: WhereT | None = None) -> Func:
    """Return the count of distinct non-``None`` values in ``col``.

    When ``where`` is provided, only rows where it evaluates to true are
    included. Always returns a non-nullable ``int`` (``0`` when empty).
    """
    return _ConditionalAggFunc(
        "count_distinct",
        inner=lambda c: sa_func.count(sa_distinct(c)),
        cols=[col],
        where=where,
        result_type=int,
        supports_window=False,
        nullable=False,
    )


def stddev(
    col: AggColT,
    *,
    pop: bool = False,
    where: WhereT | None = None,
) -> Func:
    """Return sample (``pop=False``) or population (``pop=True``) standard deviation.

    Ignores ``None`` values (and rows where ``where`` is false or ``None``);
    returns ``None`` when fewer than 2 (sample) or 1 (population) non-``None``
    values exist, or if any included non-``None`` value in the group is
    non-finite.

    Note:
        In local execution, IEEE ``NaN`` inputs are ignored (while ``±inf`` yields
        ``None``); in Studio/distributed execution, ``NaN`` propagates and yields
        ``None`` for the group.
    """
    return _ConditionalAggFunc(
        "stddev",
        inner=aggregate.stddev_pop if pop else aggregate.stddev_samp,
        cols=[col],
        where=where,
        result_type=float,
        supports_window=False,
        nullable=True,
    )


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


_MAX_INT64 = (1 << 63) - 1


def _datetime_literal_expr(value: datetime, *, sql_type: Any) -> ColumnElement[Any]:
    utc_val = (
        value.astimezone(UTC).replace(tzinfo=None)
        if value.tzinfo is not None
        else value
    )
    iso_str = utc_val.isoformat(" ", timespec="microseconds")
    target = sql_type if sql_type is not None else DCDateTime()
    return sa_cast(sa_literal(iso_str, type_=DCString()), target)


def _lag_lead_default_expr(value: Any, *, sql_type: Any) -> ColumnElement[Any]:
    """Convert a lag/lead default literal or expression into a typed SQL expression."""
    if isinstance(value, ColumnElement):
        if isinstance(value, BindParameter) and isinstance(value.value, datetime):
            return _datetime_literal_expr(value.value, sql_type=sql_type)
        if isinstance(sql_type, DCFloat) and not isinstance(
            getattr(value, "type", None), (DCFloat, sa_Float)
        ):
            return sa_cast(value, sql_type)
        return value
    if isinstance(value, datetime):
        return _datetime_literal_expr(value, sql_type=sql_type)
    if (
        isinstance(sql_type, DCFloat)
        and isinstance(value, int)
        and not isinstance(value, bool)
    ):
        return sa_literal(float(value), type_=sql_type)
    return sa_literal(value, type_=sql_type)


def _is_compatible_literal(value: Any, expected_type: Any) -> bool:
    """Recursively validate a Python literal default against an expected DataType."""
    if expected_type is Any:
        return True
    inner, is_opt = unwrap_optional(expected_type)
    if value is None:
        return is_opt
    origin = get_origin(inner)
    if origin in (Union, UnionType):
        return any(_is_compatible_literal(value, arm) for arm in get_args(inner))
    if origin is list:
        elem_type = get_args(inner)[0] if get_args(inner) else Any
        return isinstance(value, list) and all(
            _is_compatible_literal(v, elem_type) for v in value
        )
    if origin is dict:
        type_args = get_args(inner)
        key_type, val_type = type_args if len(type_args) == 2 else (Any, Any)
        return isinstance(value, dict) and all(
            _is_compatible_literal(k, key_type) and _is_compatible_literal(v, val_type)
            for k, v in value.items()
        )
    return type(value) is inner or (
        inner is float and isinstance(value, int) and not isinstance(value, bool)
    )


def _expr_contains_null(expr: ColumnElement[Any]) -> bool:
    return any(
        isinstance(el, Null) or (isinstance(el, BindParameter) and el.value is None)
        for el in iterate(expr)
    )


def _is_sql_aggregate(obj: Any) -> bool:
    if isinstance(obj, (FunctionFilter, WithinGroup)):
        return True
    if not isinstance(obj, FunctionElement):
        return False
    name = (getattr(obj, "name", None) or "").lower()
    if name in ("min", "max"):
        # Multi-argument min(a, b) / max(a, b) is scalar in SQLite.
        return len(obj.clauses) <= 1
    return name in _SQL_AGG_NAMES


def _contains_unwindowed_aggregate(obj: Any) -> bool:
    return _any_in_expr(
        obj,
        lambda n: _is_sql_aggregate(n) or (isinstance(n, Func) and n.is_agg),
        skip_windowed=True,
    )


class _LagLeadFunc(Func):
    """Window ``lag``/``lead`` function with nullability and default validation.

    Returns a nullable type when no ``default`` is provided (since boundary
    rows evaluate to NULL), or when the source column or default expression is
    itself nullable. Ignores user-supplied ``rows``/``range_`` frame clauses.
    """

    _uses_window_frame = False

    def __init__(
        self,
        name: str,
        inner: Callable,
        col: AggColT,
        offset: int = 1,
        default: Any = None,
    ) -> None:
        if (
            isinstance(offset, bool)
            or not isinstance(offset, int)
            or offset < 0
            or offset > _MAX_INT64
        ):
            raise DataChainParamsError(
                f"{name}() offset must be a non-negative integer within 64-bit range, "
                f"got {offset!r}"
            )
        if _contains_unwindowed_aggregate(col) or (
            default is not None and _contains_unwindowed_aggregate(default)
        ):
            raise DataChainParamsError(
                f"{name}() cannot contain unwindowed aggregate functions; "
                "compute the aggregate in a separate step first."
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
        if isinstance(default, (ColumnElement, Func)):
            if (
                isinstance(default, BindParameter)
                and default.value is None
                and isinstance(default.type, sa_NullType)
            ):
                return
            default_type = infer_col_type(signals_schema, default)
            default_inner, _ = unwrap_optional(default_type)
            compatible = default_inner == inner or (
                inner is float and default_inner is int
            )
            default_repr: Any = default_inner
        else:
            compatible = _is_compatible_literal(default, col_type)
            default_repr = type(default)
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
        if self._offset == 0:
            return super().is_nullable_result(signals_schema, col_type)
        if (
            default is None
            or (isinstance(default, ColumnElement) and _expr_contains_null(default))
            or (
                isinstance(default, (ColumnElement, Func))
                and _source_is_nullable(default, signals_schema)
            )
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
        sql_args: list[Any] = [args[0]]
        if len(args) > 1 and self._offset != 0:
            sql_args.append(_lag_lead_default_expr(args[1], sql_type=sql_type))
        return self.inner(cols[0], *sql_args, type_=sql_type)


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
            prev_val=func.lag("value", 1, 0).over(w),
        )
        ```

    Notes:
        - Any `rows` or `range_` frame on the window is ignored for `lag`.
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
