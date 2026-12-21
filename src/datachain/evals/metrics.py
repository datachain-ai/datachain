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
_HALF_LN_2PI = repr(0.5 * math.log(2.0 * math.pi))


def _duckdb_log1p_sql(u: str) -> str:
    return (
        f"(CASE WHEN (1.0 + ({u})) = 1.0 THEN ({u}) "
        f"WHEN ({u}) <= -1.0 THEN CAST('-inf' AS DOUBLE) "
        f"ELSE ln(1.0 + ({u})) * (({u}) / ((1.0 + ({u})) - 1.0)) END)"
    )


def _duckdb_neg_expm1_sql(x: str) -> str:
    return (
        f"(CASE WHEN ({x}) <= -0.5 THEN 1.0 - exp({x}) "
        f"WHEN exp({x}) = 1.0 THEN -({x}) "
        f"ELSE ({x}) * (1.0 - exp({x})) / ln(exp({x})) END)"
    )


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


@compiles(_PassAtK, "duckdb")
@compiles(_PassHatK, "duckdb")
def compile_pass_k_duckdb(element, compiler, **kwargs) -> str:
    clauses = element.clauses.clauses
    if len(clauses) != 3:
        raise CompileError(
            f"{element.name} requires exactly 3 arguments ({len(clauses)} found)"
        )
    n, c, k = clauses
    null_sql = "CAST(NULL AS DOUBLE)"
    is_const_k = (
        isinstance(k, BindParameter)
        and isinstance(k.value, int)
        and not isinstance(k.value, bool)
    )
    if is_const_k and k.value < 1:
        return null_sql

    kw = {**kwargs, "within_columns_clause": False}
    n_raw, c_raw = compiler.process(n, **kw), compiler.process(c, **kw)
    k_raw = str(k.value) if is_const_k else compiler.process(k, **kw)
    is_hat = isinstance(element, _PassHatK)

    use_h = "(__a.nh IS NOT NULL AND __a.ch IS NOT NULL AND __a.kh IS NOT NULL)"
    invalid = (
        "(__a.n IS NULL OR NOT isfinite(__a.nf) OR floor(__a.nf) != __a.nf "
        "OR __a.c IS NULL OR NOT isfinite(__a.cf) OR floor(__a.cf) != __a.cf "
        "OR __a.k IS NULL OR NOT isfinite(__a.kf) OR floor(__a.kf) != __a.kf "
        f"OR CASE WHEN {use_h} THEN "
        "(__a.kh < 1 OR __a.nh < __a.kh OR __a.ch < 0 OR __a.ch > __a.nh) "
        "ELSE (__a.kf < 1.0 OR __a.nf < __a.kf OR __a.cf < 0.0 OR __a.cf > __a.nf) "
        "END)"
    )
    if is_hat:
        cond1 = f"(CASE WHEN {use_h} THEN __a.ch < __a.kh ELSE __a.cf < __a.kf END)"
        val1 = "0.0"
        cond2 = f"(CASE WHEN {use_h} THEN __a.ch = __a.nh ELSE __a.cf = __a.nf END)"
        val2 = "1.0"
        m_h, d_h = "__a.ch", "(__a.nh - __a.ch)"
        m_f, d_f = "__a.cf", "(__a.nf - __a.cf)"
    else:
        cond1 = (
            f"(CASE WHEN {use_h} THEN (__a.nh - __a.ch) < __a.kh "
            "ELSE (__a.nf - __a.cf) < __a.kf END)"
        )
        val1 = "1.0"
        cond2 = f"(CASE WHEN {use_h} THEN __a.ch = 0 ELSE __a.cf = 0.0 END)"
        val2 = "0.0"
        m_h, d_h = "(__a.nh - __a.ch)", "__a.ch"
        m_f, d_f = "(__a.nf - __a.cf)", "__a.cf"

    k1_expr = "__a.cf / greatest(1.0, __a.nf)"
    if is_const_k and k.value == 1:
        else_expr = k1_expr
    else:
        den_i = (
            "(CASE WHEN __b.uh THEN CAST(__b.nh - __i AS DOUBLE) "
            "ELSE (__b.nf - CAST(__i AS DOUBLE)) END)"
        )
        rem_i = (
            "(CASE WHEN __b.uh THEN CAST((__b.nh - __i) - __b.num_h AS DOUBLE) "
            "ELSE ((__b.nf - CAST(__i AS DOUBLE)) - __b.num_v) END)"
        )
        loop_term = (
            "list_aggregate("
            "list_transform(range(CAST(least(10000.0, __b.steps) AS BIGINT)), "
            f"lambda __i: CASE WHEN __b.num_v <= 0.5 * {den_i} "
            f"THEN {_duckdb_log1p_sql(f'-(__b.num_v) / {den_i}')} "
            f"ELSE ln(greatest(0.0, {rem_i} / {den_i})) END), 'fsum')"
        )
        log_mn = (
            "(CASE WHEN __b.dv <= __b.mv "
            f"THEN {_duckdb_log1p_sql('-__b.dv / __b.nf')} "
            "ELSE ln(__b.mv / __b.nf) END)"
        )
        log_nkn = (
            "(CASE WHEN __b.kf <= __b.nkv "
            f"THEN {_duckdb_log1p_sql('-__b.kf / __b.nf')} "
            "ELSE ln(__b.nkv / __b.nf) END)"
        )
        stirling_small_r = (
            f"((__b.mv + 0.5) * {log_mn} + (__b.nkv + 0.5) * {log_nkn} "
            f"+ (__b.rv + 0.5) * ln(__b.nf) - __b.rv + {_HALF_LN_2PI} "
            "- lgamma(__b.rv + 1.0) + 1.0 / (12.0 * __b.mv) "
            "+ 1.0 / (12.0 * __b.nkv) - 1.0 / (12.0 * __b.nf))"
        )
        u_st = "((__b.kf / __b.nf) * (__b.dv / __b.rv))"
        term1 = (
            f"(CASE WHEN {u_st} < 1e-20 "
            "THEN (1.0 + 0.5 / __b.rv) * (__b.kf * (__b.dv / __b.nf)) "
            f"ELSE (__b.rv + 0.5) * {_duckdb_log1p_sql(u_st)} END)"
        )
        s12 = (
            "(-((__b.kf / __b.nf) * (__b.dv / __b.mv) "
            "* ((__b.nf / __b.nkv) / __b.rv + 1.0 / __b.nkv) / 12.0))"
        )
        stirling_large_r = f"({term1} + __b.kf * {log_mn} + __b.dv * {log_nkn} + {s12})"
        stirling_lr = (
            f"(CASE WHEN __b.rv <= 10000.0 "
            f"THEN {stirling_small_r} ELSE {stirling_large_r} END)"
        )
        lr_expr = (
            f"least(0.0, CASE WHEN __b.steps <= 10000.0 "
            f"THEN {loop_term} ELSE {stirling_lr} END)"
        )
        out_expr = (
            "least(1.0, greatest(0.0, exp(__lr)))"
            if is_hat
            else f"least(1.0, greatest(0.0, {_duckdb_neg_expm1_sql('__lr')}))"
        )
        lr_wrap = f"list_transform([{lr_expr}], lambda __lr: {out_expr})[1]"
        b_struct = (
            f"{{uh: {use_h}, nf: __a.nf, cf: __a.cf, kf: __a.kf, nh: __a.nh, "
            f"mv: CASE WHEN {use_h} THEN CAST({m_h} AS DOUBLE) ELSE {m_f} END, "
            f"dv: CASE WHEN {use_h} THEN CAST({d_h} AS DOUBLE) ELSE {d_f} END, "
            f"nkv: CASE WHEN {use_h} THEN CAST(__a.nh - __a.kh AS DOUBLE) "
            "ELSE (__a.nf - __a.kf) END, "
            f"rv: CASE WHEN {use_h} THEN CAST({m_h} - __a.kh AS DOUBLE) "
            f"ELSE ({m_f} - __a.kf) END, "
            f"steps: CASE WHEN {use_h} THEN CAST(least(__a.kh, {d_h}) AS DOUBLE) "
            f"ELSE least(__a.kf, {d_f}) END, "
            f"num_h: CASE WHEN {use_h} THEN greatest(__a.kh, {d_h}) "
            "ELSE CAST(0 AS HUGEINT) END, "
            f"num_v: CASE WHEN {use_h} THEN CAST(greatest(__a.kh, {d_h}) AS DOUBLE) "
            f"ELSE greatest(__a.kf, {d_f}) END}}"
        )
        general = f"list_transform([{b_struct}], lambda __b: {lr_wrap})[1]"
        else_expr = (
            general
            if is_const_k
            else f"(CASE WHEN __a.kf = 1.0 THEN {k1_expr} ELSE {general} END)"
        )

    body_a = (
        f"CASE WHEN {invalid} THEN {null_sql} "
        f"WHEN {cond1} THEN {val1} "
        f"WHEN {cond2} THEN {val2} "
        f"ELSE {else_expr} END"
    )
    a_struct = (
        "{n: __r.n, c: __r.c, k: __r.k, "
        "nf: CAST(__r.n AS DOUBLE), cf: CAST(__r.c AS DOUBLE), "
        "kf: CAST(__r.k AS DOUBLE), "
        "nh: TRY_CAST(__r.n AS HUGEINT), ch: TRY_CAST(__r.c AS HUGEINT), "
        "kh: TRY_CAST(__r.k AS HUGEINT)}"
    )
    return (
        f"list_transform([{{n: ({n_raw}), c: ({c_raw}), k: ({k_raw})}}], "
        f"lambda __r: list_transform([{a_struct}], lambda __a: {body_a})[1])[1]"
    )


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
