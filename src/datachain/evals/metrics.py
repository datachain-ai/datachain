"""Trial-level evaluation metrics (`pass_at_k`, `pass_hat_k`)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from sqlalchemy import Boolean as sa_Boolean
from sqlalchemy import func as sa_func
from sqlalchemy import literal as sa_literal
from sqlalchemy import null as sa_null
from sqlalchemy.exc import CompileError
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql.elements import BindParameter
from sqlalchemy.sql.functions import GenericFunction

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
    # Constant k values are inlined and unrolled into dialect-specific SQL.
    inherit_cache = False


class _PassHatK(GenericFunction):
    """Unbiased pass^k consistency estimator."""

    type = Float()
    name = "pass_hat_k"
    identifier = "pass_hat_k"
    package = "evals"
    # Constant k values are inlined and unrolled into dialect-specific SQL.
    inherit_cache = False


for _agg in (_PassAtK, _PassHatK):
    compiler_not_implemented(_agg)


# ---------------------------------------------------------------------------
# ClickHouse SQL compiler
# ---------------------------------------------------------------------------


def _ch_stirling(v: str) -> str:
    return (
        f"((1.0 / 12.0 - (1.0 / 360.0 - pow({v}, -2) / 1260.0) * pow({v}, -2)) / {v})"
    )


def _ch_neg_expm1(u: str) -> str:
    return f"-({u}) * (1.0 + ({u}) * (0.5 + ({u}) * (1.0 / 6.0 + ({u}) / 24.0)))"


def _ch_stirling_log_comb_ratio(
    n_f: str, m_f: str, k_f: str, d_f: str, r_f: str, *, is_hat: bool
) -> str:
    n_1, m_1, k_1, d_1 = (f"greatest(1.0, {v})" for v in (n_f, m_f, k_f, d_f))
    nk_1, r_1 = f"greatest(1.0, {n_f} - {k_f})", f"greatest(1.0, {r_f})"
    r_c = f"least(64.0, greatest(0.0, {r_f}))"
    x = f"(({k_1} / {n_1}) * ({d_1} / {r_1}))"
    term1 = (
        f"if({x} < 1e-8, "
        f"({k_1} / {n_1}) * {d_1} * (1.0 + 0.5 / {r_1}) * (1.0 - 0.5 * {x}), "
        f"({r_f} + 0.5) * log1p({x}))"
    )

    def _log_frac(num: str, diff: str) -> str:
        return (
            f"if({diff} <= {num}, log1p(-least(0.5, {diff} / {n_1})), "
            f"log(greatest(1e-300, {num} / {n_1})))"
        )

    log_mn, log_nkn = _log_frac(m_1, d_1), _log_frac(nk_1, k_1)
    s_base = f"{_ch_stirling(m_1)} + {_ch_stirling(nk_1)} - {_ch_stirling(n_1)}"
    b_r_gt_64 = (
        f"{term1} + {k_1} * {log_mn} + {d_1} * {log_nkn} "
        f"+ {s_base} - {_ch_stirling(r_1)}"
    )
    b_r_small = (
        f"({m_1} + 0.5) * {log_mn} + ({nk_1} + 0.5) * {log_nkn} "
        f"+ ({r_c} + 0.5) * log({n_1}) - {r_c} + 0.9189385332046727 "
        f"- lgamma({r_c} + 1.0) + {s_base}"
    )
    s_v = f"least({k_1}, {d_1})"
    nk_v = f"greatest(1.0, {n_1} - {s_v})"
    log_den = (
        f"if({n_1} <= 256.0, "
        f"lgamma(least(256.0, {n_1}) + 1.0) - lgamma(least(256.0, {nk_v}) + 1.0), "
        f"{s_v} * log({n_1}) - (({nk_v} + 0.5) * log1p(-least(0.5, {s_v} / {n_1})) "
        f"+ {s_v}) + {_ch_stirling(n_1)} - {_ch_stirling(nk_v)})"
    )
    b_s_small = (
        f"lgamma(least(128.0, {r_c} + {s_v}) + 1.0) - lgamma({r_c} + 1.0) - ({log_den})"
    )
    lr = (
        f"least(0.0, if({r_f} > 64.0, {b_r_gt_64}, "
        f"if(least({k_1}, {d_1}) > 64.0, {b_r_small}, {b_s_small})))"
    )
    if is_hat:
        return f"greatest(0.0, exp({lr}))"
    u_tiny = f"greatest(-1.0, least(0.0, {b_r_gt_64}))"
    return (
        f"greatest(0.0, if(({k_1} / {n_1}) * {d_1} <= 1e-3, "
        f"{_ch_neg_expm1(u_tiny)}, 1.0 - exp({lr})))"
    )


def _ch_small_k_body(n_f: str, c_f: str, m_f: str, k_val: int, *, is_hat: bool) -> str:
    prod = " * ".join(
        f"(greatest(0.0, {m_f} - {i}.0) / greatest(1.0, {n_f} - {i}.0))"
        for i in range(k_val)
    )
    if is_hat:
        return prod
    log_fail = " + ".join(
        f"log1p(-least(0.5, {c_f} / greatest(1.0, {n_f} - {i}.0)))"
        for i in range(k_val)
    )
    return (
        f"if(({c_f} / greatest(1.0, {n_f})) * {k_val}.0 > 1e-3, "
        f"1.0 - ({prod}), {_ch_neg_expm1(f'({log_fail})')})"
    )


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
    nc_diff_f = (
        f"if({nc_diff} >= 0, toFloat64({nc_diff}), greatest(0.0, {n_f} - {c_f}))"
    )
    m_s, m_f, d_f = (c_s, c_f, nc_diff_f) if is_hat else (nc_diff, nc_diff_f, c_f)

    if is_const_k and k.value == 1:
        body = f"{c_f} / greatest(1.0, {n_f})"
    elif is_const_k and k.value <= 64:
        body = _ch_small_k_body(n_f, c_f, m_f, k.value, is_hat=is_hat)
    else:
        r_f = (
            f"if({m_s} - {k_s} >= 0, toFloat64({m_s} - {k_s}), "
            f"greatest(0.0, {m_f} - {k_f}))"
        )
        general = _ch_stirling_log_comb_ratio(n_f, m_f, k_f, d_f, r_f, is_hat=is_hat)
        body = (
            general
            if is_const_k
            else f"if({k_raw} = 1, {c_f} / greatest(1.0, {n_f}), {general})"
        )

    cond1, val1, cond2, val2 = (
        (f"{c_raw} < {k_raw}", "0.0", f"{c_raw} = {n_raw}", "1.0")
        if is_hat
        else (
            f"if({nc_diff} >= 0, {nc_diff} < {k_s}, {n_f} - {c_f} < {k_f})",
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

    return _PassKFunc(name, inner=_inner, cols=cols, args=[k], result_type=float)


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
        from datachain import evals, func

        dc.group_by(
            pass_at_5=evals.pass_at_k(func.count(), func.sum("passed"), 5),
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

    Pass aggregate expressions (like ``func.count()`` and ``func.sum(...)``)
    inside ``group_by()``, or pre-aggregated count columns inside ``mutate()``.
    Returns ``None`` if ``n`` or ``c`` is ``None``, bool, non-finite, or
    non-integral, or when ``k < 1``, ``n < k``, ``c < 0``, or ``c > n``; returns
    ``0.0`` when ``c < k``.

    Example:
        ```py
        from datachain import evals, func

        dc.group_by(
            pass_hat_4=evals.pass_hat_k(func.count(), func.sum("passed"), 4),
            partition_by="task_id",
        )
        ```
    """
    return _pass_k("pass_hat_k", _PassHatK, n, c, k)
