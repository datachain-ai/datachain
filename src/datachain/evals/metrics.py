"""Trial-level evaluation metrics (`pass_at_k`, `pass_hat_k`)."""

from __future__ import annotations

import math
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
# ClickHouse SQL compiler
# ---------------------------------------------------------------------------


@compiles(_PassAtK, "clickhouse")
@compiles(_PassHatK, "clickhouse")
def compile_pass_k_clickhouse(element, compiler, **kwargs) -> str:
    clauses = element.clauses.clauses
    if len(clauses) != 3:
        raise CompileError(
            f"{element.name} requires exactly 3 arguments ({len(clauses)} found)"
        )
    n, c, k = clauses
    is_const_k = (
        isinstance(k, BindParameter)
        and isinstance(k.value, int)
        and not isinstance(k.value, bool)
    )
    if is_const_k and k.value < 1:
        return _CH_NULL_F64

    n_raw, c_raw = compiler.process(n, **kwargs), compiler.process(c, **kwargs)
    k_raw = str(k.value) if is_const_k else compiler.process(k, **kwargs)
    n_s, c_s = f"ifNull({n_raw}, 0)", f"ifNull({c_raw}, 0)"
    k_s = str(k.value) if is_const_k else f"ifNull({k_raw}, 0)"
    n_f, c_f = f"toFloat64({n_s})", f"toFloat64({c_s})"
    k_f = f"{k.value}.0" if is_const_k else f"toFloat64({k_s})"

    def bad_int(raw: str, flt: str) -> str:
        return f"isNull({raw}) OR NOT isFinite({flt}) OR floor({flt}) != {flt}"

    invalid = " OR ".join(
        [
            bad_int(n_raw, n_f),
            bad_int(c_raw, c_f),
            *(() if is_const_k else (bad_int(k_raw, k_f), f"{k_raw} < 1")),
            f"{n_raw} < {k_raw}",
            f"{c_raw} < 0",
            f"{c_raw} > {n_raw}",
        ]
    )

    is_hat = isinstance(element, _PassHatK)
    nc_diff = f"({n_s} - {c_s})"
    m_f = c_f if is_hat else f"({n_f} - {c_f})"

    if is_const_k and k.value == 1:
        body = f"{c_f} / greatest(1.0, {n_f})"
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
        body = (
            general
            if is_const_k
            else f"if({k_raw} = 1, {c_f} / greatest(1.0, {n_f}), {general})"
        )

    cond1, val1, cond2, val2 = (
        (f"{c_raw} < {k_raw}", "0.0", f"{c_raw} = {n_raw}", "1.0")
        if is_hat
        else (
            f"if({n_s} >= {c_s}, {nc_diff} < {k_s}, {n_f} - {c_f} < {k_f})",
            "1.0",
            f"{c_raw} = 0",
            "0.0",
        )
    )

    return (
        f"if({invalid}, {_CH_NULL_F64}, "
        f"if({cond1}, {val1}, if({cond2}, {val2}, {body})))"
    )


# ---------------------------------------------------------------------------
# SQLite compiler & UDF helpers
# ---------------------------------------------------------------------------


@compiles(_PassAtK, "sqlite")
@compiles(_PassHatK, "sqlite")
def compile_pass_k_sqlite(element, compiler, **kwargs) -> str:
    clauses = element.clauses.clauses
    if len(clauses) != 3:
        raise CompileError(
            f"{element.name} requires exactly 3 arguments ({len(clauses)} found)"
        )
    expr = getattr(sa_func, f"dc_{element.name}")(*clauses)
    return compiler.process(expr, **kwargs)


def _as_integral_count(val: Any) -> int | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    if isinstance(val, float):
        return int(val) if math.isfinite(val) and val.is_integer() else None
    return val


def _stirling_log_comb_ratio(n_i: int, m_i: int, k_i: int, d_i: int) -> float:
    """Cancellation-free Stirling log-ratio for ``min(k_i, n_i - m_i) > 10_000``."""
    nk, r_i = n_i - k_i, m_i - k_i
    log_mn = math.log1p(-d_i / n_i) if d_i <= m_i else math.log(m_i / n_i)
    log_nkn = math.log1p(-k_i / n_i) if k_i <= nk else math.log(nk / n_i)
    if r_i <= 10_000:
        return min(
            0.0,
            math.fsum(
                (
                    (m_i + 0.5) * log_mn,
                    (nk + 0.5) * log_nkn,
                    (r_i + 0.5) * math.log(n_i) - r_i + 0.5 * math.log(2.0 * math.pi),
                    -math.lgamma(r_i + 1),
                    1 / (12 * m_i) + 1 / (12 * nk) - 1 / (12 * n_i),
                )
            ),
        )
    term1 = (
        ((2 * r_i + 1) * k_i * d_i) / (2 * n_i * r_i)
        if k_i * d_i * 10**20 < n_i * r_i
        else (r_i + 0.5) * math.log1p((k_i * d_i) / (n_i * r_i))
    )
    s12 = -((k_i * d_i * (n_i + r_i)) / (12 * m_i * r_i * n_i * nk))
    return min(0.0, math.fsum([term1, k_i * log_mn, d_i * log_nkn, s12]))


def _log_comb_ratio(n_i: int, m_i: int, k_i: int) -> float:
    """Compute ``log(C(m_i, k_i) / C(n_i, k_i)) <= 0`` for ``1 <= k_i <= m_i < n_i``."""
    f = n_i - m_i
    steps, num = (k_i, f) if k_i <= f else (f, k_i)
    if steps > 10_000:
        return _stirling_log_comb_ratio(n_i, m_i, k_i, f)
    log_ratio = 0.0
    for i in range(steps):
        den = n_i - i
        ratio = num / den
        if ratio <= 0.5:
            log_ratio += math.log1p(-ratio)
        elif (frac := (den - num) / den) <= 0.0:
            return -math.inf
        else:
            log_ratio += math.log(frac)
    return min(0.0, log_ratio)


def _sqlite_pass_k(n: Any, c: Any, k: Any, *, is_hat: bool) -> float | None:
    n_i, c_i, k_i = _as_integral_count(n), _as_integral_count(c), _as_integral_count(k)
    if (
        n_i is None
        or c_i is None
        or k_i is None
        or k_i < 1
        or n_i < k_i
        or not 0 <= c_i <= n_i
    ):
        return None
    m_i = c_i if is_hat else n_i - c_i
    if m_i < k_i:
        return 0.0 if is_hat else 1.0
    if m_i == n_i:
        return 1.0 if is_hat else 0.0
    if k_i == 1:
        return c_i / n_i
    lr = _log_comb_ratio(n_i, m_i, k_i)
    return math.exp(lr) if is_hat else 0.0 - math.expm1(lr)


def sqlite_pass_at_k(n: Any, c: Any, k: Any) -> float | None:
    """Unbiased Chen et al. pass@k estimator."""
    return _sqlite_pass_k(n, c, k, is_hat=False)


def sqlite_pass_hat_k(n: Any, c: Any, k: Any) -> float | None:
    """Unbiased pass^k consistency estimator: C(c, k) / C(n, k)."""
    return _sqlite_pass_k(n, c, k, is_hat=True)


def register_sqlite_functions(conn: Any, create_fn: Any) -> None:
    """Register ``dc_pass_at_k`` and ``dc_pass_hat_k`` UDFs on a SQLite connection."""
    create_fn(conn, "dc_pass_at_k", 3, sqlite_pass_at_k, deterministic=True)
    create_fn(conn, "dc_pass_hat_k", 3, sqlite_pass_hat_k, deterministic=True)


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
