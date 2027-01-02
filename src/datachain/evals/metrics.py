"""Trial-level evaluation metrics (`pass_at_k`, `pass_hat_k`)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeGuard

import sqlalchemy as sa
from sqlalchemy import Boolean as sa_Boolean
from sqlalchemy import func as sa_func
from sqlalchemy import literal as sa_literal
from sqlalchemy import null as sa_null
from sqlalchemy.exc import CompileError
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql.elements import BindParameter, Label, Over
from sqlalchemy.sql.functions import FunctionElement, GenericFunction

from datachain.func.func import Func
from datachain.sql.types import Boolean, Float
from datachain.sql.utils import compiler_not_implemented

if TYPE_CHECKING:
    from datachain import DataType
    from datachain.func.aggregate import AggColT
    from datachain.func.func import ColT
    from datachain.lib.signal_schema import SignalSchema

_CH_NULL_F64 = "CAST(NULL AS Nullable(Float64))"


class _PassAtK(GenericFunction):
    """Unbiased Chen et al. pass@k estimator."""

    type = Float()
    name = "pass_at_k"
    identifier = "pass_at_k"
    package = "evals"
    # Constant k values are inlined into dialect-specific SQL.
    inherit_cache = False


class _PassHatK(GenericFunction):
    """Unbiased pass^k consistency estimator."""

    type = Float()
    name = "pass_hat_k"
    identifier = "pass_hat_k"
    package = "evals"
    # Constant k values are inlined into dialect-specific SQL.
    inherit_cache = False


for _agg in (_PassAtK, _PassHatK):
    compiler_not_implemented(_agg)


# ---------------------------------------------------------------------------
# ClickHouse & DuckDB SQL compilers
# ---------------------------------------------------------------------------


@compiles(_PassAtK, "clickhouse")
@compiles(_PassHatK, "clickhouse")
@compiles(_PassAtK, "duckdb")
@compiles(_PassHatK, "duckdb")
def compile_pass_k(element, compiler, **kwargs) -> str:
    clauses = element.clauses.clauses
    if len(clauses) != 3:
        raise CompileError(
            f"{element.name} requires exactly 3 arguments ({len(clauses)} found)"
        )
    n, c, k = clauses
    is_ch = compiler.dialect.name == "clickhouse"
    null_f64 = _CH_NULL_F64 if is_ch else "CAST(NULL AS DOUBLE)"
    is_const_k = (
        isinstance(k, BindParameter)
        and isinstance(k.value, int)
        and not isinstance(k.value, bool)
    )

    kw = kwargs if is_ch else {**kwargs, "within_columns_clause": False}
    n_raw, c_raw = compiler.process(n, **kw), compiler.process(c, **kw)
    k_raw = str(k.value) if is_const_k else compiler.process(k, **kw)
    is_hat = isinstance(element, _PassHatK)

    def _if(cond: str, t: str, f: str) -> str:
        return (
            f"if({cond}, {t}, {f})"
            if is_ch
            else f"(CASE WHEN {cond} THEN {t} ELSE {f} END)"
        )

    def _ifnull(raw: str) -> str:
        return f"ifNull({raw}, 0)" if is_ch else f"coalesce({raw}, 0)"

    def _f64(expr: str) -> str:
        return f"toFloat64({expr})" if is_ch else f"CAST({expr} AS DOUBLE)"

    def bad_int(raw: str, flt: str) -> str:
        if is_ch:
            return f"isNull({raw}) OR NOT isFinite({flt}) OR floor({flt}) != {flt}"
        return f"({raw}) IS NULL OR NOT isfinite({flt}) OR floor({flt}) != {flt}"

    n_s, c_s = _ifnull(n_raw), _ifnull(c_raw)
    k_s = str(k.value) if is_const_k else _ifnull(k_raw)
    n_f, c_f = _f64(n_s), _f64(c_s)
    k_f = f"{k.value}.0" if is_const_k else _f64(k_s)
    invalid = " OR ".join(
        [
            bad_int(n_raw, n_f),
            bad_int(c_raw, c_f),
            *(
                ()
                if is_const_k and k.value >= 1
                else (f"{k_raw} < 1",)
                if is_const_k
                else (bad_int(k_raw, k_f), f"{k_raw} < 1")
            ),
            f"{n_raw} < {k_raw}",
            f"{c_raw} < 0",
            f"{c_raw} > {n_raw}",
        ]
    )
    cond1, val1, cond2, val2 = (
        (f"{c_raw} < {k_raw}", "0.0", f"{c_raw} = {n_raw}", "1.0")
        if is_hat
        else (
            _if(
                f"{n_s} >= {c_s}", f"({n_s} - {c_s}) < {k_s}", f"{n_f} - {c_f} < {k_f}"
            ),
            "1.0",
            f"{c_raw} = 0",
            "0.0",
        )
    )

    m_f = c_f if is_hat else f"({n_f} - {c_f})"
    k1_expr = f"{c_f} / greatest(1.0, {n_f})"
    if is_const_k and k.value == 1:
        body = k1_expr
    else:
        lr = (
            f"((lgamma(greatest(1.0, {m_f} + 1.0))"
            f" - lgamma(greatest(1.0, {n_f} + 1.0)))"
            f" + (lgamma(greatest(1.0, {n_f} - {k_f} + 1.0))"
            f" - lgamma(greatest(1.0, {m_f} - {k_f} + 1.0))))"
        )
        ratio = f"exp(least(0.0, {lr}))"
        general = (
            f"least(1.0, greatest(0.0, {ratio}))"
            if is_hat
            else f"least(1.0, greatest(0.0, 1.0 - {ratio}))"
        )
        body = general if is_const_k else _if(f"{k_raw} = 1", k1_expr, general)

    return _if(invalid, null_f64, _if(cond1, val1, _if(cond2, val2, body)))


# ---------------------------------------------------------------------------
# Public DataChain Func wrappers
# ---------------------------------------------------------------------------


class _PassKFunc(Func):
    """``pass_at_k`` / ``pass_hat_k`` always emit nullable float columns."""

    def is_nullable_result(
        self,
        signals_schema: SignalSchema | None,
        col_type: DataType | None = None,
    ) -> bool:
        return True


def _unwrap_label(expr: Any) -> Any:
    while isinstance(expr, Label):
        expr = expr.element
    return expr


def _is_bool_expr(expr: Any) -> bool:
    return isinstance(getattr(expr, "type", None), (Boolean, sa_Boolean))


def _is_bool_sum(expr: Any) -> TypeGuard[FunctionElement[Any]]:
    return (
        isinstance(expr, FunctionElement)
        and expr.name.lower() == "sum"
        and len(expr.clauses.clauses) == 1
        and (_is_bool_expr(expr) or _is_bool_expr(expr.clauses.clauses[0]))
    )


def _bool_sum_to_int(expr: FunctionElement[Any]) -> Any:
    arg = _unwrap_label(expr.clauses.clauses[0])
    return sa_func.sum(sa.case((arg, 1), (arg.is_not(None), 0)))


def _coerce_pass_k_arg(expr: Any) -> Any:
    unwrapped = _unwrap_label(expr)
    if isinstance(unwrapped, Over) and _is_bool_sum(unwrapped.element):
        cloned = unwrapped._clone()
        cloned.element = _bool_sum_to_int(unwrapped.element)
        cloned.type = cloned.element.type
        return cloned
    if _is_bool_sum(unwrapped):
        return _bool_sum_to_int(unwrapped)
    if _is_bool_expr(unwrapped):
        return sa_null()
    return expr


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
            _coerce_pass_k_arg(n_expr),
            _coerce_pass_k_arg(c_expr),
            k_arg,
        )

    return _PassKFunc(name, inner=_inner, cols=cols, args=[k], result_type=float)


def pass_at_k(
    n: AggColT | float | None,
    c: AggColT | float | None,
    k: int,
) -> Func:
    """Return the unbiased ``pass@k`` estimator, ``1 - C(n - c, k) / C(n, k)``.

    Pass aggregate expressions (like ``func.count()`` and
    ``func.count(where=...)``) or sibling count columns defined in the same
    ``group_by()``, or pre-aggregated count columns inside ``mutate()``.
    Returns ``None`` if ``n`` or ``c`` is ``None``, bool, non-finite, or
    non-integral, or when ``k < 1``, ``n < k``, ``c < 0``, or ``c > n``; returns
    ``1.0`` when ``n - c < k``.

    Example:
        ```py
        import datachain as dc

        trials.group_by(
            n=dc.func.count(),
            c=dc.func.count(where=dc.C("passed") == True),
            pass_at_5=dc.evals.pass_at_k("n", "c", 5),
            partition_by="task_id",
        )
        ```
    """
    return _pass_k("pass_at_k", _PassAtK, n, c, k)


def pass_hat_k(
    n: AggColT | float | None,
    c: AggColT | float | None,
    k: int,
) -> Func:
    """Return the unbiased ``pass^k`` consistency estimator, ``C(c, k) / C(n, k)``.

    Pass aggregate expressions (like ``func.count()`` and
    ``func.count(where=...)``) or sibling count columns defined in the same
    ``group_by()``, or pre-aggregated count columns inside ``mutate()``.
    Returns ``None`` if ``n`` or ``c`` is ``None``, bool, non-finite, or
    non-integral, or when ``k < 1``, ``n < k``, ``c < 0``, or ``c > n``; returns
    ``0.0`` when ``c < k``.

    Example:
        ```py
        import datachain as dc

        trials.group_by(
            n=dc.func.count(),
            c=dc.func.count(where=dc.C("passed") == True),
            pass_hat_4=dc.evals.pass_hat_k("n", "c", 4),
            partition_by="task_id",
        )
        ```
    """
    return _pass_k("pass_hat_k", _PassHatK, n, c, k)
