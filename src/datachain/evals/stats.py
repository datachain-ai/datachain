from __future__ import annotations

import math
import sys
import types
import warnings
from collections import defaultdict
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    NamedTuple,
    Union,
    get_args,
    get_origin,
)

import sqlalchemy as sa
from pydantic import BaseModel

from datachain.evals._sql import (
    _NULL_BOOL,
    _NULL_F64,
    _NULL_I64,
    _NULL_STR,
    _SQL_TRUE,
    arm_eq_ne_exprs,
    arm_filter_expr,
    build_orig_key_mapping,
    can_have_invalid_key,
    canonical_key_cols,
    check_dup_keys_sql,
    check_meta_compat_sql,
    col_disagrees_agg_cond,
    col_presence,
    db_leaves,
    dedup_arm_sql,
    diff_delta_change_sql,
    discover_retry_cols,
    distinct_arms_sql,
    extract_meta_leaves,
    filter_max_attempt_sql,
    find_col,
    finished_sql_exprs,
    flatten_arm_values,
    hydrate_rows,
    is_plain_scalar_type,
    is_true,
    meta_disagrees_agg_expr,
    metric_sql_spec,
    metric_val_expr,
    null_safe_ne,
    parse_int_col_sql,
    project_and_persist_if_udf,
    resolve_col,
    resolve_col_layout,
    run_limit1,
    safe_div_f64,
    sql_group_project,
    sql_null,
    sql_project,
    sql_select,
    sum_bool_i64,
    sum_i64,
    tcol_specs,
    typed_col,
    valid_key_sql,
    validate_metric_runtime,
)
from datachain.lib.data_model import unwrap_optional
from datachain.lib.signal_schema import SignalSchema
from datachain.sql.types import Float, SQLType, String
from datachain.utils import safe_closing

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    import numpy as np
    from sqlalchemy.sql.elements import ColumnElement

    from datachain.evals._sql import (
        ColLayout,
        MetaGroupSpec,
        MetaLeafSpec,
        OrigKeyMapping,
        RetryCols,
    )
    from datachain.lib.dc import DataChain

AttemptPolicy = Literal["latest", "all", "mean"]
ErrorPolicy = Literal["exclude", "as_failure"]
CorrectionMethod = Literal["holm", "bonferroni", "none"]
DiffStatus = Literal[
    "matched",
    "baseline_only",
    "candidate_only",
    "incompatible",
    "unknown_metadata",
    "invalid_key",
]
DiffChange = Literal["regressed", "improved", "same"]

_BOOT_MAX_ELEMS = 500_000
_COMPARE_SCHEMA: dict[str, Any] = {
    "n": int,
    "mean": float | None,
    "ci_low": float | None,
    "ci_high": float | None,
    "delta": float | None,
    "delta_ci_low": float | None,
    "delta_ci_high": float | None,
    "p_value": float | None,
    "p_adj": float | None,
    "n_excluded": int,
    "n_unscored": int,
    "n_unpaired": int,
    "n_matched": int | None,
}
_DIFF_OUT_COLS = (
    "status",
    "change",
    "baseline_value",
    "candidate_value",
    "delta",
    "baseline_uid",
    "candidate_uid",
    "baseline_status",
    "candidate_status",
    "baseline_cause",
    "candidate_cause",
    "reason",
)


def _col(name: str) -> ColumnElement[Any]:
    return sa.column(name)


def _arm_sort_key(x: Any) -> tuple[bool, str, str]:
    return (x is None, str(x), repr(x))


def _resolve_arm(arm: Any, avail: Sequence[Any], *, label: str, by: str) -> Any:
    """Canonicalize ``arm`` against ``avail``, preferring an exact key match."""
    ak = _hashable_key(arm)
    for a in avail:
        if _hashable_key(a) == ak:
            return a
    for a in avail:
        if a == arm:
            return a
    avail_s = sorted(avail, key=_arm_sort_key)
    raise ValueError(f"{label} {arm!r} not found in {by!r}; available: {avail_s}")


def _order_nulls_last(
    out_schema: SignalSchema,
    cols: Sequence[str],
    *,
    force_cols: frozenset[str] = frozenset(),
) -> list[ColumnElement[Any]]:
    """Return SQL ORDER BY expressions sorting NULLs last across all backends."""
    exprs: list[ColumnElement[Any]] = []
    for col in cols:
        force = col in force_cols
        for lf in resolve_col_layout(out_schema, col).leaves:
            if (
                force
                or lf.is_nullable
                or unwrap_optional(lf.py_type)[0] is float
                or col_presence(out_schema, lf.db_col) is not _SQL_TRUE
            ):
                exprs.append(sa.case((lf.expr.is_(None), 1), else_=0))
            exprs.append(lf.expr)
    return exprs


def _resolve(chain: DataChain, col: str) -> tuple[str, Any]:
    lay = resolve_col_layout(chain.signals_schema, col)
    return lay.canon, lay.out_type


def _validate_threshold(threshold: float | None) -> None:
    if threshold is not None and (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
    ):
        raise ValueError(f"threshold must be a finite number, got {threshold!r}")


def _normalize_key_cols(
    chain: DataChain, cols: str | Sequence[str], *, param_name: str
) -> list[str]:
    col_list = [cols] if isinstance(cols, str) else list(cols)
    if not col_list or any(not isinstance(c, str) or not c for c in col_list):
        raise ValueError(f"{param_name} must be a non-empty column name or sequence")
    for c in col_list:
        _, t = _resolve(chain, c)
        args = get_args(t) if get_origin(t) in (Union, types.UnionType) else (t,)
        if any((get_origin(a) or a) in (list, dict, set) for a in args):
            raise TypeError(
                f"key column {c!r} has unhashable type {t!r}; "
                "only hashable scalar/model keys are supported"
            )
    return col_list


def _validate_require_equal(
    chain: DataChain,
    require_equal: str | Sequence[str] | None,
    *,
    has_on: bool = True,
    has_baseline: bool = True,
) -> list[str]:
    if require_equal is None:
        return []
    req_raw = [require_equal] if isinstance(require_equal, str) else list(require_equal)
    if any(not isinstance(c, str) or not c for c in req_raw):
        raise ValueError("require_equal entries must be non-empty column names")
    req_cols = list(dict.fromkeys(req_raw))
    if req_cols and not has_on:
        raise ValueError("require_equal= requires on= to be provided")
    if req_cols and not has_baseline:
        raise ValueError("require_equal= requires baseline= to be provided")
    for c in req_cols:
        _resolve(chain, c)
    return req_cols


def _validate_attempt_args(
    chain: DataChain,
    on: str | Sequence[str] | None,
    *,
    attempts: AttemptPolicy,
    errors: ErrorPolicy,
    threshold: float | None = None,
    required: bool = False,
) -> list[str]:
    for name, val, allowed in (
        ("attempts", attempts, get_args(AttemptPolicy)),
        ("errors", errors, get_args(ErrorPolicy)),
    ):
        if val not in allowed:
            raise ValueError(f"{name} must be one of {allowed}, got {val!r}")
    _validate_threshold(threshold)
    if on is None:
        if attempts == "mean":
            raise ValueError("attempts='mean' requires on= to be provided")
        if required:
            raise ValueError("on must be a non-empty column name or sequence")
        return []
    on_cols = _normalize_key_cols(chain, on, param_name="on")
    if attempts == "all":
        att = find_col(chain, "run.attempt", "attempt")
        ok = (
            _resolve(chain, att)[0] in {_resolve(chain, c)[0] for c in on_cols}
            if att is not None
            else any(c.split(".")[-1] == "attempt" for c in on_cols)
        )
        if not ok:
            need = f"{att!r}" if att is not None else "'attempt' or 'run.attempt'"
            raise ValueError(f"attempts='all' requires attempt key {need} in on")
    return on_cols


def _validate_retry_or_dup_keys(
    work: DataChain,
    *,
    by: str,
    key_cols: Sequence[str],
    attempts: Literal["latest", "all"],
    arms: Sequence[Any],
    rcols: RetryCols,
) -> None:
    if attempts == "latest":
        parse_int_col_sql(work, rcols.epoch, validate=True)
        parse_int_col_sql(work, rcols.attempt, validate=True)
        return
    for arm in arms:
        arm_v = work.filter(
            sa.and_(
                arm_filter_expr(work.signals_schema, by, arm),
                valid_key_sql(work, key_cols),
            )
        )
        dup = check_dup_keys_sql(arm_v, canonical_key_cols(arm_v, key_cols, "_dup_k"))
        if dup is not None:
            raise ValueError(
                f"attempts='all' requires 1:1 keys, "
                f"found duplicate on key {dup!r} in arm {arm!r}"
            )


# ---------------------------------------------------------------------------
# evals.validate_detector() — 100% SQL
# ---------------------------------------------------------------------------


def _detector_metric_exprs(
    tp: ColumnElement[Any],
    fp: ColumnElement[Any],
    tn: ColumnElement[Any],
    fn: ColumnElement[Any],
    ab: ColumnElement[Any],
    er: ColumnElement[Any],
    mg: ColumnElement[Any],
) -> list[tuple[str, ColumnElement[Any], Any]]:
    n_dec, pos, neg = tp + fp + tn + fn, tp + fn, tn + fp
    n_tot = n_dec + ab + er
    tpr = sa.cast(tp, Float()) / sa.cast(sa.case((pos > 0, pos), else_=1), Float())
    tnr = sa.cast(tn, Float()) / sa.cast(sa.case((neg > 0, neg), else_=1), Float())
    bal = sa.case((sa.and_(pos > 0, neg > 0), (tpr + tnr) / 2.0), else_=_NULL_F64)
    snd = sa.cast(sa.case((n_dec > 0, n_dec), else_=1), Float())
    p_o = sa.cast(tp + tn, Float()) / snd
    p_e = (sa.cast(tp + fp, Float()) / snd) * (sa.cast(pos, Float()) / snd) + (
        sa.cast(tn + fn, Float()) / snd
    ) * (sa.cast(neg, Float()) / snd)
    denom = 1.0 - p_e
    vk = sa.and_(n_dec > 0, sa.func.abs(denom) > 1e-12)
    kappa = sa.case(
        (vk, (p_o - p_e) / sa.case((vk, denom), else_=1.0)), else_=_NULL_F64
    )
    return [
        ("n", n_tot, int),
        ("tp", tp, int),
        ("fp", fp, int),
        ("tn", tn, int),
        ("fn", fn, int),
        ("n_abstain", ab, int),
        ("n_error", er, int),
        ("n_missing_gold", mg, int),
        ("precision", safe_div_f64(tp, tp + fp), float | None),
        ("recall", safe_div_f64(tp, pos), float | None),
        ("f1", safe_div_f64(2 * tp, 2 * tp + fp + fn), float | None),
        ("accuracy", safe_div_f64(tp + tn, n_dec), float | None),
        ("balanced_accuracy", bal, float | None),
        ("abstain_rate", safe_div_f64(ab, n_tot), float | None),
        ("cohen_kappa", kappa, float | None),
    ]


def validate_detector(
    chain: DataChain,
    *,
    pred: str,
    gold: str,
    split_col: str | None = None,
    threshold: float | None = None,
    positive: bool = True,
) -> DataChain:
    """Validate a detector, judge, or check column against ground-truth labels.

    Args:
        chain: Input chain.
        pred: Predicted column (`Score`, `Outcome`, `Check`, `bool`, `int`, or
            `float` with `threshold=`).
        gold: Ground-truth binary column (`bool`, `0`/`1`, `Score`, `Outcome`,
            or `Check`).
        split_col: Optional column to group metrics per split (emitted as `split`).
        threshold: Cutoff (`value >= threshold`) required when `pred` is
            continuous numeric.
        positive: Polarity (`True` treats pass/success as positive; `False`
            flips `pred`).

    Returns:
        DataChain: One row overall (or per `split`) with `n`, `tp`, `fp`, `tn`,
        `fn`, `n_abstain`, `n_error`, `n_missing_gold`, `precision`, `recall`,
        `f1`, `accuracy`, `balanced_accuracy`, `abstain_rate`, and `cohen_kappa`.

    Example:
        ```py
        from datachain import evals

        report = evals.validate_detector(
            chain, pred="judge_score", gold="human_label", split_col="split"
        )
        ```
    """
    if not isinstance(positive, bool):
        raise ValueError(f"positive must be a bool, got {positive!r}")  # noqa: TRY004
    _validate_threshold(threshold)
    req_cols = [pred, gold, *(c for c in (split_col,) if c is not None)]
    for col in req_cols:
        _resolve(chain, col)

    g_spec = metric_sql_spec(chain, gold, errors="exclude", threshold=None)
    p_spec = metric_sql_spec(chain, pred, errors="exclude", threshold=threshold)
    work = chain
    if (
        g_spec.invalid_type_cond is not None
        or p_spec.invalid_type_cond is not None
        or g_spec.can_be_continuous
        or (p_spec.can_be_continuous and threshold is None)
    ):
        work = project_and_persist_if_udf(chain, req_cols)
        g_spec = metric_sql_spec(work, gold, errors="exclude", threshold=None)
        p_spec = metric_sql_spec(work, pred, errors="exclude", threshold=threshold)
        validate_metric_runtime(
            work, g_spec, err_prefix=f"unsupported value in gold column {gold!r}: "
        )
        if g_spec.can_be_continuous and (
            bad := run_limit1(
                work, sa.and_(g_spec.status == 1, g_spec.passed.is_(None)), gold
            )
        ):
            raise ValueError(
                f"gold column {gold!r} must contain binary labels "
                f"(bool, 0/1, Score, or Outcome), got {bad[0]!r}"
            )
        g_bin = sa.and_(g_spec.status == 1, g_spec.passed.is_not(None))
        validate_metric_runtime(
            work,
            p_spec,
            extra_cond=g_bin,
            err_prefix=f"unsupported value in pred column {pred!r}: ",
        )
        if (
            p_spec.can_be_continuous
            and threshold is None
            and (
                bad := run_limit1(
                    work,
                    sa.and_(g_bin, p_spec.status == 1, p_spec.passed.is_(None)),
                    pred,
                )
            )
        ):
            raise ValueError(
                f"pred column {pred!r} has continuous numeric value {bad[0]!r}; "
                "pass threshold= to binarize"
            )

    g_ok, g_pos = (
        sa.and_(g_spec.status == 1, g_spec.passed.is_not(None)),
        sa.func.coalesce(g_spec.passed, False),
    )
    p_ok, p_pas = p_spec.status == 1, sa.func.coalesce(p_spec.passed, False)
    p_pos = p_pas if positive else sa.not_(p_pas)
    c_names = ("_vd_tp", "_vd_fp", "_vd_tn", "_vd_fn", "_vd_abs", "_vd_err", "_vd_mg")
    counts = [
        (n, sum_bool_i64(c), int)
        for n, c in zip(
            c_names,
            (
                sa.and_(g_ok, p_ok, p_pos, g_pos),
                sa.and_(g_ok, p_ok, p_pos, sa.not_(g_pos)),
                sa.and_(g_ok, p_ok, sa.not_(p_pos), sa.not_(g_pos)),
                sa.and_(g_ok, p_ok, sa.not_(p_pos), g_pos),
                sa.and_(g_ok, p_spec.status == 3),
                sa.and_(g_ok, p_spec.status == 2),
                sa.not_(g_ok),
            ),
            strict=True,
        )
    ]
    s_lay = (
        resolve_col_layout(work.signals_schema, split_col)
        if split_col is not None
        else None
    )
    s_out = s_lay.out_leaves("split") if s_lay is not None else ()
    agg = sql_group_project(
        work, [s_lay.group_spec("split")] if s_lay is not None else [], counts
    )
    res = sql_group_project(
        agg,
        [s_lay.group_spec("split", s_out)] if s_lay is not None else [],
        _detector_metric_exprs(*(_col(n) for n in c_names)),
        group_by=False,
    )
    if s_lay is None or not s_out:
        return res
    s_force = (
        frozenset({"split"})
        if col_presence(work.signals_schema, s_lay.db_col) is not _SQL_TRUE
        else frozenset()
    )
    return res.order_by(
        *_order_nulls_last(res.signals_schema, ["split"], force_cols=s_force)
    )


# ---------------------------------------------------------------------------
# evals.diff() — 100% SQL
# ---------------------------------------------------------------------------


class _PairingSpec(NamedTuple):
    jk: list[tuple[str, ColumnElement[Any], Any]]
    join_on: list[str]
    grouped_meta: list[MetaGroupSpec]
    flat_meta: list[MetaLeafSpec]
    ep_expr: ColumnElement[Any]


class _TwoArmSetup(NamedTuple):
    on_cols: list[str]
    key_names: list[str]
    force_key_names: frozenset[str]
    rcols: RetryCols
    epoch_out: str | None
    base_schema: dict[str, Any]
    two_arms: DataChain
    base_raw: DataChain
    cand_raw: DataChain
    joined: DataChain
    key_map: OrigKeyMapping
    compat_expr: ColumnElement[Any]
    reason_expr: ColumnElement[Any] | None


def _prepare_pairing(
    chain: DataChain,
    key_cols: Sequence[str],
    req_cols: Sequence[str],
    ep_c: str | None,
    *,
    use_epoch: bool,
) -> _PairingSpec:
    jk = canonical_key_cols(chain, key_cols, "_jk")
    grouped_meta, flat_meta = extract_meta_leaves(chain, req_cols, "m")
    ep_expr = parse_int_col_sql(chain, ep_c if use_epoch else None, validate=False)
    join_on = [n for n, _, _ in jk] + (["_p_ep"] if use_epoch else [])
    return _PairingSpec(jk, join_on, grouped_meta, flat_meta, ep_expr)


def _join_prepared_arms(
    left: DataChain,
    right: DataChain,
    pairing: _PairingSpec,
    *,
    full_join: bool = False,
    prefixes: tuple[str, str] | None = None,
    exclude_cols: set[str] | frozenset[str] = frozenset(),
) -> tuple[DataChain, ColumnElement[Any], ColumnElement[Any] | None]:
    if prefixes is not None:
        left, right = (
            sql_project(
                ch,
                [
                    *tcol_specs(s := ch.signals_schema, pairing.join_on),
                    *[
                        (
                            f"{pfx}{c.removeprefix('_p_')}",
                            typed_col(s, c),
                            s.get_column_type(c),
                        )
                        for c in db_leaves(s)
                        if c not in pairing.join_on and c not in exclude_cols
                    ],
                ],
            )
            for ch, pfx in zip((left, right), prefixes, strict=True)
        )
    joined = left.merge(
        right, on=pairing.join_on, full=full_join, inner=not full_join, rname="right_"
    )
    compat_e, reason_e = check_meta_compat_sql(
        pairing.grouped_meta, with_reason=full_join
    )
    return joined, compat_e, reason_e


def _unanimous_col_expr(col: ColumnElement[Any]) -> ColumnElement[Any]:
    cnt_all = sa.func.count()
    return sa.case(
        (
            sa.and_(
                sa.func.count(col) == cnt_all, sa.func.min(col) == sa.func.max(col)
            ),
            sa.func.min(col),
        ),
        else_=_NULL_STR,
    )


def _agg_diff_mean_arm_sql(
    arm_valid: DataChain,
    *,
    pairing: _PairingSpec,
    key_map: OrigKeyMapping,
    rcols: RetryCols,
    metric: str | None,
    errors: ErrorPolicy,
    threshold: float | None,
    side_prefix: str,
) -> DataChain:
    p, ip, vs = side_prefix, f"_in{side_prefix}", arm_valid.signals_schema
    # Distinct input prefix avoids shadowing output aliases under ClickHouse's
    # legacy analyzer (ILLEGAL_AGGREGATION).
    payload: list[tuple[str, ColumnElement[Any], Any]] = [
        *[
            (f"{ip}{lf.alias}", typed_col(vs, lf.source_db), lf.py_type)
            for lf in key_map.unique_leaves
        ],
        *[(f"{ip}{m.alias}", m.expr, m.py_type) for m in pairing.flat_meta],
    ]
    if metric is not None:
        ms = metric_sql_spec(arm_valid, metric, errors=errors, threshold=threshold)
        payload.extend(
            [
                (f"{ip}st", ms.status, int),
                (f"{ip}val", ms.value, float | None),
                (f"{ip}pas", ms.passed, bool | None),
                (f"{ip}mst", ms.m_status, str | None),
                (f"{ip}mcs", ms.m_cause, str | None),
            ]
        )
    kept = filter_max_attempt_sql(
        arm_valid,
        pairing.jk,
        parse_int_col_sql(arm_valid, rcols.epoch, validate=False),
        rcols.attempt,
        payload,
    )
    ks = kept.signals_schema
    jk_names = [n for n, _, _ in pairing.jk]
    agg_specs: list[tuple[str, ColumnElement[Any], Any]] = [
        *tcol_specs(ks, jk_names),
        (f"{p}in", sa.literal(1), int),
        *[
            (
                f"{p}{lf.alias}",
                sa.func.max(typed_col(ks, f"{ip}{lf.alias}")),
                lf.py_type,
            )
            for lf in key_map.unique_leaves
        ],
        *[
            (f"{p}{m.alias}", sa.func.max(typed_col(ks, f"{ip}{m.alias}")), m.py_type)
            for m in pairing.flat_meta
        ],
        (
            f"{p}amb",
            meta_disagrees_agg_expr(
                [
                    (typed_col(ks, f"{ip}{m.alias}"), m.py_type)
                    for m in pairing.flat_meta
                ]
            ),
            int,
        ),
    ]
    if metric is not None:
        st_c, val_c = typed_col(ks, f"{ip}st"), typed_col(ks, f"{ip}val")
        pas_c = typed_col(ks, f"{ip}pas")
        is_v = sa.and_(st_c == 1, val_c.is_not(None))
        is_vp = sa.and_(is_v, pas_c.is_not(None))
        n_v = sum_bool_i64(is_v)
        all_have_pas = sa.and_(n_v > 0, sum_bool_i64(is_vp) == n_v)
        n_pass = sum_bool_i64(sa.and_(is_vp, is_true(pas_c)))
        agg_specs.extend(
            [
                (
                    f"{p}st",
                    sa.case(
                        (n_v > 0, 1),
                        (sum_bool_i64(st_c == 2) > 0, 2),
                        else_=3,
                    ),
                    int,
                ),
                (
                    f"{p}val",
                    sa.func.avg(sa.case((is_v, val_c), else_=_NULL_F64)),
                    float | None,
                ),
                (f"{p}pas", _NULL_BOOL, bool | None),
                (f"{p}ei", _NULL_I64, int | None),
                (
                    f"{p}prn",
                    sa.case((all_have_pas, n_pass), else_=_NULL_I64),
                    int | None,
                ),
                (
                    f"{p}prd",
                    sa.case((all_have_pas, n_v), else_=_NULL_I64),
                    int | None,
                ),
                (f"{p}mst", _unanimous_col_expr(typed_col(ks, f"{ip}mst")), str | None),
                (f"{p}mcs", _unanimous_col_expr(typed_col(ks, f"{ip}mcs")), str | None),
            ]
        )
    return sql_project(kept, agg_specs, group_by=[typed_col(ks, n) for n in jk_names])


def _setup_two_arm(
    chain: DataChain,
    *,
    by: str,
    baseline: Any,
    candidate: Any,
    on: str | Sequence[str],
    require_equal: str | Sequence[str] | None,
    attempts: AttemptPolicy,
    metric: str | None = None,
    errors: ErrorPolicy = "exclude",
    threshold: float | None = None,
) -> _TwoArmSetup:
    on_cols = _validate_attempt_args(
        chain, on, attempts=attempts, errors=errors, threshold=threshold, required=True
    )
    req_cols = _validate_require_equal(chain, require_equal, has_on=True)
    key_names = [c.replace(".", "_") for c in on_cols]
    force_key_names = frozenset(
        kn
        for on_c, kn in zip(on_cols, key_names, strict=True)
        if col_presence(
            chain.signals_schema, resolve_col(chain.signals_schema, on_c)[2]
        )
        is not _SQL_TRUE
    )
    is_mean = attempts == "mean"
    val_policy: Literal["latest", "all"] = "all" if attempts == "all" else "latest"
    rcols = discover_retry_cols(
        chain, need_retry=(attempts in ("latest", "mean")), need_uid=True
    ).excluding(chain, by)
    epoch_out: str | None = None
    if (
        attempts == "latest"
        and rcols.epoch is not None
        and _resolve(chain, rcols.epoch)[0]
        not in {_resolve(chain, c)[0] for c in on_cols}
    ):
        epoch_out = (
            "epoch"
            if "epoch" not in {n.casefold() for n in key_names}
            else rcols.epoch.replace(".", "_")
        )

    out_names = [*key_names, *([epoch_out] if epoch_out else []), *_DIFF_OUT_COLS]
    if len({n.casefold() for n in out_names}) != len(out_names):
        raise ValueError(f"diff() output columns collide: {out_names!r}")

    work = project_and_persist_if_udf(
        chain,
        [by, *on_cols, *req_cols, *(c for c in (metric, *rcols.cols()) if c)],
    )
    avail = distinct_arms_sql(work, by)
    if avail:
        baseline = _resolve_arm(baseline, avail, label="baseline", by=by)
        candidate = _resolve_arm(candidate, avail, label="candidate", by=by)
        if _hashable_key(baseline) == _hashable_key(candidate):
            raise ValueError(
                f"baseline and candidate must be different arms, got {baseline!r}"
            )
    two_arms = work.filter(
        sa.or_(
            arm_filter_expr(work.signals_schema, by, baseline),
            arm_filter_expr(work.signals_schema, by, candidate),
        )
    )
    _validate_retry_or_dup_keys(
        two_arms,
        by=by,
        key_cols=on_cols,
        attempts=val_policy,
        arms=(baseline, candidate),
        rcols=rcols,
    )
    if metric is not None:
        validate_metric_runtime(
            two_arms,
            metric_sql_spec(two_arms, metric, errors=errors, threshold=threshold),
        )

    ts = two_arms.signals_schema
    base_raw = two_arms.filter(arm_filter_expr(ts, by, baseline))
    cand_raw = two_arms.filter(arm_filter_expr(ts, by, candidate))
    key_map = build_orig_key_mapping(two_arms, on_cols, key_names, "ok")
    pairing = _prepare_pairing(
        two_arms, on_cols, req_cols, rcols.epoch, use_epoch=(attempts == "latest")
    )
    if is_mean:
        base_d, cand_d = (
            _agg_diff_mean_arm_sql(
                raw.filter(valid_key_sql(raw, on_cols)),
                pairing=pairing,
                key_map=key_map,
                rcols=rcols,
                metric=metric,
                errors=errors,
                threshold=threshold,
                side_prefix=side,
            )
            for raw, side in ((base_raw, "_b_"), (cand_raw, "_c_"))
        )
    else:
        assert attempts in ("latest", "all")
        if attempts == "latest":
            two_valid = two_arms.filter(valid_key_sql(two_arms, on_cols))
            arm_k = canonical_key_cols(two_valid, [by], "_ak", allow_null_keys=True)
            _warn_same_attempt_dups_sql(
                two_valid, [*arm_k, *pairing.jk], pairing.ep_expr, rcols
            )
        base_d, cand_d = (
            dedup_arm_sql(
                raw.filter(valid_key_sql(raw, on_cols)),
                jk_cols=pairing.jk,
                orig_leaves=key_map.unique_leaves,
                meta_flat=pairing.flat_meta,
                ep_expr=pairing.ep_expr,
                rcols=rcols,
                metric=metric,
                errors=errors,
                threshold=threshold,
                attempts=attempts,
                side_prefix=side,
            )[0]
            for raw, side in ((base_raw, "_b_"), (cand_raw, "_c_"))
        )
    joined, compat_e, reason_e = _join_prepared_arms(
        base_d, cand_d, pairing, full_join=True
    )
    base_schema: dict[str, Any] = {
        **{n: _resolve(chain, c)[1] for n, c in zip(key_names, on_cols, strict=True)},
        **({epoch_out: int} if epoch_out else {}),
    }
    return _TwoArmSetup(
        on_cols,
        key_names,
        force_key_names,
        rcols,
        epoch_out,
        base_schema,
        two_arms,
        base_raw,
        cand_raw,
        joined,
        key_map,
        compat_e,
        reason_e,
    )


def _diff_invalid_rows(
    st: _TwoArmSetup,
    *,
    uid_col: str | None,
    uid_t: Any,
    metric: str | None,
    attempts: AttemptPolicy,
    errors: ErrorPolicy,
    threshold: float | None,
    out_schema: SignalSchema,
) -> list[DataChain]:
    ts = st.two_arms.signals_schema
    uid_ref = typed_col(ts, resolve_col(ts, uid_col)[2]) if uid_col else None
    a2db = {lf.alias: lf.source_db for lf in st.key_map.unique_leaves}
    branches: list[DataChain] = []
    for label, arm_raw in (("baseline", st.base_raw), ("candidate", st.cand_raw)):
        inv = arm_raw.filter(sa.not_(valid_key_sql(arm_raw, st.on_cols)))
        inv_ms = (
            metric_sql_spec(inv, metric, errors=errors, threshold=threshold)
            if metric is not None
            else None
        )
        inv_val = inv_ms.value if inv_ms is not None else _NULL_F64
        inv_mst = inv_ms.m_status if inv_ms is not None else _NULL_STR
        inv_mcs = inv_ms.m_cause if inv_ms is not None else _NULL_STR
        u_val = (
            sa.type_coerce(uid_ref, sql_null(uid_t).type)
            if uid_ref is not None
            else sql_null(uid_t)
        )
        inv_proj: list[ColumnElement[Any]] = [
            *[typed_col(ts, a2db[a]).label(o) for o, a, _ in st.key_map.out_leaf_refs],
            *(
                [
                    parse_int_col_sql(
                        inv,
                        st.rcols.epoch if attempts == "latest" else None,
                        validate=False,
                    ).label(st.epoch_out)
                ]
                if st.epoch_out
                else []
            ),
            sa.cast(sa.literal("invalid_key"), String()).label("status"),
            _NULL_STR.label("change"),
            (inv_val if label == "baseline" else _NULL_F64).label("baseline_value"),
            (inv_val if label == "candidate" else _NULL_F64).label("candidate_value"),
            _NULL_F64.label("delta"),
            (u_val if label == "baseline" else sql_null(uid_t)).label("baseline_uid"),
            (u_val if label == "candidate" else sql_null(uid_t)).label("candidate_uid"),
            (inv_mst if label == "baseline" else _NULL_STR).label("baseline_status"),
            (inv_mst if label == "candidate" else _NULL_STR).label("candidate_status"),
            (inv_mcs if label == "baseline" else _NULL_STR).label("baseline_cause"),
            (inv_mcs if label == "candidate" else _NULL_STR).label("candidate_cause"),
            sa.cast(
                sa.literal(f"{label}: null or empty key in {st.on_cols!r}"),
                SQLType.as_nullable(String()),
            ).label("reason"),
        ]
        branches.append(sql_select(inv, inv_proj, out_schema))
    return branches


def diff(
    chain: DataChain,
    by: str,
    baseline: Any,
    candidate: Any,
    *,
    on: str | Sequence[str],
    metric: str | None = "outcome",
    require_equal: str | Sequence[str] | None = None,
    attempts: AttemptPolicy = "latest",
    errors: ErrorPolicy = "exclude",
    threshold: float | None = None,
) -> DataChain:
    """Diff two arms key-by-key for pairing audits and regressions.

    Args:
        chain: Input chain.
        by: Arm/variant column name.
        baseline: Baseline arm value.
        candidate: Candidate arm value.
        on: Pairing key column(s). With `attempts="all"`, must include the
            attempt column (`"attempt"` or `"run.attempt"`).
        metric: Metric column (`Outcome`, `Score`, `Check`, `bool`, `int`, or
            `float`), or `None` for a pairing-only audit.
        require_equal: Column(s) that must match on paired rows (else marked
            `"incompatible"` or `"unknown_metadata"`).
        attempts: `"latest"` (max epoch/attempt per key), `"all"` (1:1 per key),
            or `"mean"` (average valid attempts per key).
        errors: `"exclude"` (default) or `"as_failure"` (score errors as `0.0`).
        threshold: Cutoff (`value >= threshold` -> pass) for continuous metrics.

    Returns:
        DataChain: One row per key with `<on keys>`, optional `epoch`, `status`
        (`"matched"`, `"baseline_only"`, `"candidate_only"`, `"incompatible"`,
        `"unknown_metadata"`, `"invalid_key"`), `change` (`"regressed"`,
        `"improved"`, `"same"`, or `None`), `baseline_value`, `candidate_value`,
        `delta`, `baseline_uid`, `candidate_uid`, `baseline_status`,
        `candidate_status`, `baseline_cause`, `candidate_cause`, and `reason`.

    Example:
        ```py
        from datachain import C, evals

        # Regressions (worst delta first)
        regs = evals.diff(
            chain, by="arm", baseline="v1", candidate="v2", on="task"
        ).filter(C("change") == "regressed").order_by("delta")

        # Pairing and metadata audit without scoring
        audit = evals.diff(
            chain,
            by="arm",
            baseline="v1",
            candidate="v2",
            on="task",
            metric=None,
            require_equal="harness",
        )
        ```
    """
    if _hashable_key(baseline) == _hashable_key(candidate):
        raise ValueError(
            f"baseline and candidate must be different arms, got {baseline!r}"
        )
    st = _setup_two_arm(
        chain,
        by=by,
        baseline=baseline,
        candidate=candidate,
        on=on,
        require_equal=require_equal,
        attempts=attempts,
        metric=metric,
        errors=errors,
        threshold=threshold,
    )
    uid_col = st.rcols.uid
    if uid_col is not None:
        raw_ut = _resolve(chain, uid_col)[1]
        uid_t: Any = raw_ut if unwrap_optional(raw_ut)[1] else (raw_ut | None)
    else:
        uid_t = str | None
    out_cols: dict[str, Any] = {
        **st.base_schema,
        "status": str,
        "change": str | None,
        "baseline_value": float | None,
        "candidate_value": float | None,
        "delta": float | None,
        "baseline_uid": uid_t,
        "candidate_uid": uid_t,
        "baseline_status": str | None,
        "candidate_status": str | None,
        "baseline_cause": str | None,
        "candidate_cause": str | None,
        "reason": str | None,
    }
    out_schema = SignalSchema(out_cols)

    b_in, c_in = _col("_b_in").is_not(None), _col("_c_in").is_not(None)
    b_only, c_only = sa.and_(b_in, sa.not_(c_in)), sa.and_(sa.not_(b_in), c_in)
    proj: list[ColumnElement[Any]] = []
    for out_lf, alias, lt in st.key_map.out_leaf_refs:
        ve: ColumnElement[Any] = sa.case(
            (b_in, _col(f"_b_{alias}")), else_=_col(f"_c_{alias}")
        )
        inner_l, opt_l = unwrap_optional(lt)
        if not opt_l and inner_l in (bool, int, float, str):
            ve = sa.func.coalesce(
                ve, {bool: False, int: 0, float: 0.0, str: ""}[inner_l]
            )
        proj.append(ve.label(out_lf))
    if st.epoch_out:
        proj.append(
            sa.func.coalesce(
                sa.case((b_in, _col("_p_ep")), else_=_col("right__p_ep")), 1
            ).label(st.epoch_out)
        )

    status_e = sa.case(
        (b_only, "baseline_only"),
        (c_only, "candidate_only"),
        else_=st.compat_expr,
    )
    change_e: ColumnElement[Any]
    delta_e: ColumnElement[Any]
    b_val_e: ColumnElement[Any]
    c_val_e: ColumnElement[Any]
    b_mst_e: ColumnElement[Any]
    c_mst_e: ColumnElement[Any]
    b_mcs_e: ColumnElement[Any]
    c_mcs_e: ColumnElement[Any]
    if metric is not None:
        b_val, c_val = _col("_b_val"), _col("_c_val")
        is_mean = attempts == "mean"
        raw_delta, raw_change = diff_delta_change_sql(
            b_val,
            c_val,
            _col("_b_ei"),
            _col("_c_ei"),
            _col("_b_pas"),
            _col("_c_pas"),
            _col("_b_prn") if is_mean else None,
            _col("_b_prd") if is_mean else None,
            _col("_c_prn") if is_mean else None,
            _col("_c_prd") if is_mean else None,
        )
        both_ok = sa.and_(
            b_in,
            c_in,
            status_e == "matched",
            _col("_b_st") == 1,
            _col("_c_st") == 1,
            b_val.is_not(None),
            c_val.is_not(None),
        )
        change_e = sa.case((both_ok, raw_change), else_=_NULL_STR)
        delta_e = sa.case((both_ok, raw_delta), else_=_NULL_F64)
        b_val_e, c_val_e = b_val, c_val
        b_mst_e, c_mst_e = _col("_b_mst"), _col("_c_mst")
        b_mcs_e, c_mcs_e = _col("_b_mcs"), _col("_c_mcs")
    else:
        change_e = _NULL_STR
        b_val_e = c_val_e = delta_e = _NULL_F64
        b_mst_e = c_mst_e = b_mcs_e = c_mcs_e = _NULL_STR

    has_uid = uid_col is not None and attempts != "mean"
    proj.extend(
        [
            status_e.label("status"),
            change_e.label("change"),
            b_val_e.label("baseline_value"),
            c_val_e.label("candidate_value"),
            delta_e.label("delta"),
            (_col("_b_uid_0") if has_uid else sql_null(uid_t)).label("baseline_uid"),
            (_col("_c_uid_0") if has_uid else sql_null(uid_t)).label("candidate_uid"),
            b_mst_e.label("baseline_status"),
            c_mst_e.label("candidate_status"),
            b_mcs_e.label("baseline_cause"),
            c_mcs_e.label("candidate_cause"),
            sa.case((sa.or_(b_only, c_only), _NULL_STR), else_=st.reason_expr).label(
                "reason"
            ),
        ]
    )

    result = sql_select(st.joined, proj, out_schema)
    if can_have_invalid_key(st.two_arms, st.on_cols):
        for branch in _diff_invalid_rows(
            st,
            uid_col=uid_col,
            uid_t=uid_t,
            metric=metric,
            attempts=attempts,
            errors=errors,
            threshold=threshold,
            out_schema=out_schema,
        ):
            result = result.union(branch)
    return result.order_by(
        *_order_nulls_last(
            result.signals_schema, st.key_names, force_cols=st.force_key_names
        ),
        *([st.epoch_out] if st.epoch_out else []),
    )


# ---------------------------------------------------------------------------
# evals.compare() statistical helpers & SQL-first hybrid implementation
# ---------------------------------------------------------------------------


def _mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value computed in log-space for all ``n = b + c``."""
    n = b + c
    if n == 0:
        return 1.0
    k, lh, lg = min(b, c), -n * math.log(2.0), math.lgamma(n + 1)
    lt = [lg - math.lgamma(i + 1) - math.lgamma(n - i + 1) + lh for i in range(k + 1)]
    m = max(lt)
    return min(1.0, 2.0 * math.exp(m) * sum(math.exp(x - m) for x in lt))


def _idx_chunks(
    n: int, resamples: int, rng: np.random.Generator
) -> Iterator[np.ndarray]:
    chunk = max(1, min(resamples, _BOOT_MAX_ELEMS // max(n, 1)))
    for start in range(0, resamples, chunk):
        yield rng.integers(0, n, size=(min(start + chunk, resamples) - start, n))


def _resample(
    sums: np.ndarray, counts: np.ndarray, resamples: int, rng: np.random.Generator
) -> np.ndarray:
    import numpy as np

    out, pos = np.empty(resamples, dtype=np.float64), 0
    for idx in _idx_chunks(len(sums), resamples, rng):
        end = pos + len(idx)
        out[pos:end] = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
        pos = end
    return out


class _ArmSamples(NamedTuple):
    sums: np.ndarray
    counts: np.ndarray
    clusters: dict[Any, tuple[float, int]] | None = None


def _samples_from_clusters(cmap: dict[Any, tuple[float, int]]) -> _ArmSamples:
    import numpy as np

    items = sorted(cmap.items(), key=lambda kv: repr(kv[0]))
    return _ArmSamples(
        sums=np.asarray([sv for _, (sv, _) in items], dtype=np.float64),
        counts=np.asarray([cv for _, (_, cv) in items], dtype=np.float64),
        clusters=cmap,
    )


def _bootstrap_ci(
    samples: _ArmSamples, cfg: _CompareCfg
) -> tuple[float | None, float | None]:
    import numpy as np

    if cfg.resamples == 0 or len(samples.sums) < 2:
        return (None, None)
    alpha = (1.0 - cfg.ci) / 2.0
    lo, hi = np.quantile(
        _resample(samples.sums, samples.counts, cfg.resamples, cfg.rng),
        [alpha, 1.0 - alpha],
    )
    return (float(lo), float(hi))


def _perm_threshold(obs: float) -> float:
    return obs - max(1e-12, abs(obs) * 1e-12)


def _sign_flip_p(
    cluster_diffs: np.ndarray, resamples: int, rng: np.random.Generator
) -> float | None:
    import numpy as np

    if len(cluster_diffs) < 2:
        return None
    nz = cluster_diffs[cluster_diffs != 0.0]
    n_nz = len(nz)
    if n_nz == 0:
        return 1.0
    obs = abs(float(nz.sum()))
    thresh = _perm_threshold(obs)
    if n_nz <= 14:
        signs = 1 - 2 * ((np.arange(1 << n_nz)[:, None] >> np.arange(n_nz)) & 1)
        return min(
            1.0,
            int(np.sum(np.abs((signs * nz).sum(axis=1)) >= thresh)) / (1 << n_nz),
        )
    if resamples == 0:
        return None
    exceed, chunk = 0, max(1, min(resamples, _BOOT_MAX_ELEMS // max(n_nz, 1)))
    for start in range(0, resamples, chunk):
        signs = rng.choice(
            (-1.0, 1.0), size=(min(start + chunk, resamples) - start, n_nz)
        )
        exceed += int(np.sum(np.abs((signs * nz).sum(axis=1)) >= thresh))
    return float((exceed + 1) / (resamples + 1))


def _unpaired_perm_p(
    base_arr: np.ndarray,
    cand_arr: np.ndarray,
    resamples: int,
    rng: np.random.Generator,
    base_counts: np.ndarray | None = None,
    cand_counts: np.ndarray | None = None,
) -> float | None:
    import numpy as np

    nb, nc = len(base_arr), len(cand_arr)
    if nb < 2 or nc < 2 or resamples == 0:
        return None
    b_cnt = np.ones(nb, dtype=np.float64) if base_counts is None else base_counts
    c_cnt = np.ones(nc, dtype=np.float64) if cand_counts is None else cand_counts
    b_ct, c_ct = float(b_cnt.sum()), float(c_cnt.sum())
    if b_ct <= 0 or c_ct <= 0:
        return None
    obs = abs(float(cand_arr.sum()) / c_ct - float(base_arr.sum()) / b_ct)
    thresh = _perm_threshold(obs)
    pooled_s = np.concatenate([base_arr, cand_arr])
    pooled_c = np.concatenate([b_cnt, c_cnt])
    n_tot = len(pooled_s)
    tot_s, tot_c = float(pooled_s.sum()), float(pooled_c.sum())
    exceed = 0
    for _ in range(resamples):
        idx = rng.choice(n_tot, size=nc, replace=False)
        cs = float(pooled_s[idx].sum())
        cc = float(pooled_c[idx].sum())
        bc = tot_c - cc
        if cc > 0 and bc > 0 and abs(cs / cc - (tot_s - cs) / bc) >= thresh:
            exceed += 1
    return float((exceed + 1) / (resamples + 1))


def _shared_cluster_swap_p(
    b_s: np.ndarray,
    b_c: np.ndarray,
    c_s: np.ndarray,
    c_c: np.ndarray,
    resamples: int,
    rng: np.random.Generator,
) -> float | None:
    import numpy as np

    if len(b_s) < 2:
        return None
    active = (b_s != c_s) | (b_c != c_c)
    n_act = int(np.sum(active))
    if n_act == 0:
        return 1.0
    b_ct, c_ct = float(b_c.sum()), float(c_c.sum())
    if b_ct <= 0 or c_ct <= 0:
        return None
    obs_cs, tot_s, tot_c = (
        float(c_s.sum()),
        float((b_s + c_s).sum()),
        float((b_c + c_c).sum()),
    )
    thresh = _perm_threshold(abs(obs_cs / c_ct - float(b_s.sum()) / b_ct))
    ds_arr = b_s[active] - c_s[active]
    dc_arr = b_c[active] - c_c[active]

    def _count_exceed(swaps: np.ndarray) -> int:
        cs = obs_cs + swaps @ ds_arr
        cc = c_ct + swaps @ dc_arr
        bc = tot_c - cc
        valid = (cc > 0) & (bc > 0)
        diffs = np.zeros(len(swaps), dtype=np.float64)
        diffs[valid] = np.abs(cs[valid] / cc[valid] - (tot_s - cs[valid]) / bc[valid])
        return int(np.sum(valid & (diffs >= thresh)))

    if n_act <= 14:
        swaps = ((np.arange(1 << n_act)[:, None] >> np.arange(n_act)) & 1).astype(
            np.float64
        )
        return min(1.0, _count_exceed(swaps) / (1 << n_act))
    if resamples == 0:
        return None
    exceed, chunk = 0, max(1, min(resamples, _BOOT_MAX_ELEMS // max(n_act, 1)))
    for start in range(0, resamples, chunk):
        swaps = rng.integers(
            0, 2, size=(min(start + chunk, resamples) - start, n_act)
        ).astype(np.float64)
        exceed += _count_exceed(swaps)
    return float((exceed + 1) / (resamples + 1))


def _bootstrap_unpaired_delta(
    b: _ArmSamples,
    c: _ArmSamples,
    *,
    ci: float,
    resamples: int,
    rng: np.random.Generator,
) -> tuple[float | None, float | None, float | None]:
    import numpy as np

    if resamples == 0 or len(b.sums) < 2 or len(c.sums) < 2:
        return (None, None, None)

    if (
        b.clusters is not None
        and c.clusters is not None
        and (shared := sorted(set(b.clusters) & set(c.clusters), key=repr))
    ):
        bm, cm = b.clusters, c.clusters
        keys = sorted(set(bm) | set(cm), key=repr)
        b_s = np.asarray([bm.get(k, (0.0, 0))[0] for k in keys], dtype=np.float64)
        b_c = np.asarray([bm.get(k, (0.0, 0))[1] for k in keys], dtype=np.float64)
        c_s = np.asarray([cm.get(k, (0.0, 0))[0] for k in keys], dtype=np.float64)
        c_c = np.asarray([cm.get(k, (0.0, 0))[1] for k in keys], dtype=np.float64)
        chunks = [
            cs[v] / cc[v] - bs[v] / bc[v]
            for idx in _idx_chunks(len(keys), resamples, rng)
            if np.any(
                v := ((bc := b_c[idx].sum(axis=1)) > 0)
                & ((cc := c_c[idx].sum(axis=1)) > 0)
            )
            for bs, cs in [(b_s[idx].sum(axis=1), c_s[idx].sum(axis=1))]
        ]
        if not chunks:
            return (None, None, None)
        deltas = np.concatenate(chunks)
        if len(shared) < len(keys):
            p_val = None
        elif np.array_equal(b_c, c_c):
            p_val = _sign_flip_p(c_s - b_s, resamples, rng)
        else:
            p_val = _shared_cluster_swap_p(b_s, b_c, c_s, c_c, resamples, rng)
    else:
        deltas = _resample(c.sums, c.counts, resamples, rng) - _resample(
            b.sums, b.counts, resamples, rng
        )
        p_val = _unpaired_perm_p(
            b.sums,
            c.sums,
            min(resamples, 2000),
            rng,
            b.counts if b.clusters is not None or c.clusters is not None else None,
            c.counts if b.clusters is not None or c.clusters is not None else None,
        )

    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(deltas, [alpha, 1.0 - alpha])
    return (float(lo), float(hi), p_val)


def _bootstrap_unpaired_delta_clusters(
    b_map: dict[Any, tuple[float, int]],
    c_map: dict[Any, tuple[float, int]],
    *,
    ci: float,
    resamples: int,
    rng: np.random.Generator,
) -> tuple[float | None, float | None, float | None]:
    return _bootstrap_unpaired_delta(
        _samples_from_clusters(b_map),
        _samples_from_clusters(c_map),
        ci=ci,
        resamples=resamples,
        rng=rng,
    )


def _adjust_pvalues(
    pvalues: list[float | None], method: CorrectionMethod
) -> list[float | None]:
    indexed = [(i, p) for i, p in enumerate(pvalues) if p is not None]
    m = len(indexed)
    out: list[float | None] = [None] * len(pvalues)
    if method == "none":
        for i, p in indexed:
            out[i] = p
    elif method == "bonferroni":
        for i, p in indexed:
            out[i] = min(1.0, p * m)
    else:
        running = 0.0
        for rank, (i, p) in enumerate(sorted(indexed, key=lambda ip: ip[1])):
            running = max(running, min(1.0, (m - rank) * p))
            out[i] = running
    return out


def _hashable_key(val: Any) -> Any:
    res: Any = val
    if isinstance(val, BaseModel):
        res = (
            type(val),
            tuple((k, _hashable_key(getattr(val, k))) for k in type(val).model_fields),
        )
    elif isinstance(val, (bool, int)):
        res = (type(val), val)
    elif isinstance(val, float) and math.isnan(val):
        res = (float, "nan")
    elif (np := sys.modules.get("numpy")) is not None and isinstance(val, np.generic):
        res = (type(val), val)
    elif isinstance(val, tuple):
        res = tuple(_hashable_key(x) for x in val)
    elif isinstance(val, list):
        res = (list, tuple(_hashable_key(x) for x in val))
    elif isinstance(val, dict):
        res = (dict, tuple(sorted((k, _hashable_key(v)) for k, v in val.items())))
    return res


class _ClSpec(NamedTuple):
    leaves: tuple[tuple[str, ColumnElement[Any], Any], ...]
    layouts: tuple[ColLayout, ...]

    @property
    def val_leaves(self) -> tuple[tuple[str, ColumnElement[Any], Any], ...]:
        return self.leaves[:-1] if self.layouts else ()


class _CompareCfg(NamedTuple):
    by: str
    metric: str
    cluster_on: str | Sequence[str] | None
    cluster_cols: tuple[str, ...]
    errors: ErrorPolicy
    threshold: float | None
    ordered: list[Any]
    baseline: Any | None
    ci: float
    resamples: int
    rng: np.random.Generator


def _cl_pres_cond(chain: DataChain, cluster_cols: Sequence[str]) -> ColumnElement[Any]:
    if not cluster_cols:
        return _SQL_TRUE
    vs = chain.signals_schema
    pres_conds: list[ColumnElement[Any]] = []
    seen: set[str] = set()
    for col in cluster_cols:
        lay = resolve_col_layout(vs, col)
        if lay.canon in seen:
            continue
        seen.add(lay.canon)
        presence = col_presence(vs, lay.db_col)
        if is_plain_scalar_type(lay.source_type):
            presence = sa.and_(presence, lay.leaves[0].expr.is_not(None))
        if presence is not _SQL_TRUE:
            pres_conds.append(presence)
    return sa.and_(*pres_conds) if pres_conds else _SQL_TRUE


def _cl_leaf_specs(chain: DataChain, cluster_cols: Sequence[str]) -> _ClSpec:
    if not cluster_cols:
        return _ClSpec((), ())
    vs = chain.signals_schema
    leaves: list[tuple[str, ColumnElement[Any], Any]] = []
    layouts: list[ColLayout] = []
    seen: set[str] = set()
    for col in cluster_cols:
        lay = resolve_col_layout(vs, col)
        if lay.canon in seen:
            continue
        seen.add(lay.canon)
        k = len(layouts)
        layouts.append(lay)
        for i, lf in enumerate(lay.leaves):
            leaves.append((f"cl_{k}_{i}", lf.expr, lf.py_type))
    pres_all = _cl_pres_cond(chain, cluster_cols)
    leaves.append(("cl_pres", sa.case((pres_all, 1), else_=0), int))
    return _ClSpec(tuple(leaves), tuple(layouts))


def _agg_arm_stats(
    chain: DataChain,
    grp_in: Sequence[str],
    arm_layout: ColLayout,
    st_expr: ColumnElement[Any],
    val_expr: ColumnElement[Any],
    ordered: Sequence[Any],
) -> dict[Any, tuple[int, float | None, int, int]]:
    ok = sa.and_(st_expr == 1, val_expr.is_not(None))
    agg = sql_group_project(
        chain,
        [arm_layout.group_spec("group", grp_in)],
        [
            ("n", sum_bool_i64(ok), int),
            (
                "mean",
                sa.func.avg(sa.case((ok, val_expr), else_=_NULL_F64)),
                float | None,
            ),
            ("n_excluded", sum_bool_i64(st_expr == 2), int),
            ("n_unscored", sum_bool_i64(st_expr == 3), int),
        ],
    )
    out: dict[Any, tuple[int, float | None, int, int]] = dict.fromkeys(
        (_hashable_key(a) for a in ordered), (0, None, 0, 0)
    )
    for g, n, m, ex, un in hydrate_rows(
        agg, ("group", "n", "mean", "n_excluded", "n_unscored")
    ):
        out[_hashable_key(g)] = (
            int(n),
            None if m is None else float(m),
            int(ex),
            int(un),
        )
    return out


def _fetch_boot_core(
    chain: DataChain,
    grp_in: Sequence[str],
    arm_layout: ColLayout,
    cl_spec: _ClSpec,
    cl_prefix: str,
    val_expr_fn: Any,
) -> dict[Any, _ArmSamples]:
    import numpy as np

    s = chain.signals_schema
    if not cl_spec.layouts:
        vals_by_arm: dict[Any, list[float]] = defaultdict(list)
        vp = sql_group_project(
            chain,
            [arm_layout.group_spec("group", grp_in)],
            [("_v", val_expr_fn(s), float)],
            group_by=False,
        )
        for grp, v in hydrate_rows(vp, ("group", "_v")):
            vals_by_arm[_hashable_key(grp)].append(float(v))
        return {
            ak: _ArmSamples(
                sums=(arr := np.sort(np.asarray(vals, dtype=np.float64))),
                counts=np.ones(len(arr), dtype=np.float64),
            )
            for ak, vals in vals_by_arm.items()
        }

    cl_by_arm: dict[Any, dict[Any, tuple[float, int]]] = defaultdict(dict)
    filt = chain.filter(typed_col(s, f"{cl_prefix}cl_pres") == 1)
    fs = filt.signals_schema
    cl_groups = [
        lay.group_spec(
            f"_cl_{k}",
            [f"{cl_prefix}cl_{k}_{i}" for i in range(len(lay.leaves))],
        )
        for k, lay in enumerate(cl_spec.layouts)
    ]
    agg = sql_group_project(
        filt,
        [arm_layout.group_spec("group", grp_in), *cl_groups],
        [("_cs", sa.func.sum(val_expr_fn(fs)), float), ("_cc", sa.func.count(), int)],
    )
    cl_names = [f"_cl_{k}" for k in range(len(cl_spec.layouts))]
    for row in hydrate_rows(agg, ("group", *cl_names, "_cs", "_cc")):
        grp, cl_vals, sv, cv = row[0], row[1:-2], row[-2], row[-1]
        cl_key = cl_vals[0] if len(cl_vals) == 1 else tuple(cl_vals)
        cl_by_arm[_hashable_key(grp)][_hashable_key(cl_key)] = (float(sv), int(cv))
    return {ak: _samples_from_clusters(cmap) for ak, cmap in cl_by_arm.items()}


def _fetch_arm_boot_vectors(
    valid_chain: DataChain,
    grp_in: Sequence[str],
    arm_layout: ColLayout,
    cl_spec: _ClSpec,
    prefix: str,
) -> dict[Any, _ArmSamples]:
    return _fetch_boot_core(
        valid_chain,
        grp_in,
        arm_layout,
        cl_spec,
        prefix,
        lambda s: sa.func.coalesce(typed_col(s, f"{prefix}val"), 0.0),
    )


def _fetch_paired_diffs(
    compat_rows: DataChain,
    cand_grp: Sequence[str],
    arm_layout: ColLayout,
    cl_spec: _ClSpec,
) -> dict[Any, _ArmSamples]:
    return _fetch_boot_core(
        compat_rows,
        cand_grp,
        arm_layout,
        cl_spec,
        "_c_",
        lambda s: (
            sa.cast(typed_col(s, "_c_val"), Float())
            - sa.cast(typed_col(s, "_b_val"), Float())
        ),
    )


def _finalize_compare_records(
    cfg: _CompareCfg,
    stats_by_arm: dict[Any, tuple[int, float | None, int, int]],
    arm_samples: dict[Any, _ArmSamples],
    *,
    n_invalid: dict[Any, int] | None = None,
    paired_stats: dict[Any, dict[str, Any]] | None = None,
    paired_samples: dict[Any, _ArmSamples] | None = None,
    base_unmatched: int = 0,
    use_mcnemar: bool = False,
) -> list[dict[str, Any]]:
    import numpy as np

    empty = _ArmSamples(
        np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), None
    )
    base_key = _hashable_key(cfg.baseline) if cfg.baseline is not None else None
    base_mean = stats_by_arm[base_key][1] if base_key is not None else None
    records: list[dict[str, Any]] = []
    for arm in cfg.ordered:
        ak = _hashable_key(arm)
        n, mean, nex, nun = stats_by_arm[ak]
        ci_lo, ci_hi = _bootstrap_ci(arm_samples.get(ak, empty), cfg)
        rec: dict[str, Any] = {
            **dict.fromkeys(_COMPARE_SCHEMA),
            "group": arm,
            "n": n,
            "mean": mean,
            "ci_low": ci_lo,
            "ci_high": ci_hi,
            "n_excluded": nex,
            "n_unscored": nun,
            "n_unpaired": n_invalid[ak] if n_invalid is not None else 0,
        }
        if cfg.baseline is not None:
            if ak == base_key:
                rec["delta"] = 0.0
                rec["n_unpaired"] += base_unmatched
            elif paired_stats is None:
                if mean is not None and base_mean is not None:
                    assert base_key is not None
                    lo, hi, pv = _bootstrap_unpaired_delta(
                        arm_samples.get(base_key, empty),
                        arm_samples.get(ak, empty),
                        ci=cfg.ci,
                        resamples=cfg.resamples,
                        rng=cfg.rng,
                    )
                    rec.update(
                        delta=mean - base_mean,
                        delta_ci_low=lo,
                        delta_ci_high=hi,
                        p_value=pv,
                    )
            else:
                ps = paired_stats[ak]
                rec["n_unpaired"] += ps["n_unpaired_extra"]
                rec["n_matched"] = ps["n_matched"]
                if ps["n_matched"] > 0:
                    ds = (paired_samples or {}).get(ak, empty)
                    d_lo, d_hi = _bootstrap_ci(ds, cfg)
                    p_val = (
                        _mcnemar_exact_p(ps["b_disc"], ps["c_disc"])
                        if use_mcnemar
                        and not cfg.cluster_cols
                        and not ps.get("has_null_pas", False)
                        else _sign_flip_p(ds.sums, cfg.resamples, cfg.rng)
                    )
                    rec.update(
                        delta=ps["delta"],
                        delta_ci_low=d_lo,
                        delta_ci_high=d_hi,
                        p_value=p_val,
                    )
        records.append(rec)
    return records


def _compare_unpaired_sql(
    work: DataChain, cfg: _CompareCfg, arm_layout: ColLayout
) -> list[dict[str, Any]]:
    if (
        cfg.cluster_cols
        and (cl_pres := _cl_pres_cond(work, cfg.cluster_cols)) is not _SQL_TRUE
    ):
        work = work.filter(sa.case((cl_pres, 1), else_=0) == 1)
    m_spec = metric_sql_spec(
        work, cfg.metric, errors=cfg.errors, threshold=cfg.threshold
    )
    m_val = metric_val_expr(m_spec, cfg.threshold)
    stats_by_arm = _agg_arm_stats(
        work,
        arm_layout.leaf_names,
        arm_layout,
        m_spec.status,
        m_val,
        cfg.ordered,
    )
    arm_samples: dict[Any, _ArmSamples] = {}
    if cfg.resamples > 0:
        valid = work.filter(sa.and_(m_spec.status == 1, m_val.is_not(None)))
        vs = valid.signals_schema
        v_spec = metric_sql_spec(
            valid, cfg.metric, errors=cfg.errors, threshold=cfg.threshold
        )
        v_val = metric_val_expr(v_spec, cfg.threshold)
        cl_spec = _cl_leaf_specs(valid, cfg.cluster_cols)
        val_prep = sql_project(
            valid,
            [
                *[
                    (f"_u_grp_{i}", typed_col(vs, lf), vs.get_column_type(lf))
                    for i, lf in enumerate(arm_layout.leaf_names)
                ],
                *[(f"_u_{cn}", ce, ct) for cn, ce, ct in cl_spec.leaves],
                ("_u_val", sa.func.coalesce(v_val, 0.0), float),
            ],
        )
        arm_samples = _fetch_arm_boot_vectors(
            val_prep,
            [f"_u_grp_{i}" for i in range(len(arm_layout.leaf_names))],
            arm_layout,
            cl_spec,
            "_u_",
        )
    return _finalize_compare_records(cfg, stats_by_arm, arm_samples)


def _warn_same_attempt_dups_sql(
    valid_only: DataChain,
    key_defs: Sequence[tuple[str, ColumnElement[Any], Any]],
    ep_expr: ColumnElement[Any],
    rcols: RetryCols,
) -> None:
    if rcols.attempt is None and rcols.finished is not None:
        fp, fv, fv_t = finished_sql_exprs(valid_only, rcols.finished)
        s1 = sql_project(
            valid_only,
            [*key_defs, ("_ep", ep_expr, int), ("_fp", fp, int), ("_fv", fv, fv_t)],
        )
        s1s = s1.signals_schema
        k_cols = [typed_col(s1s, n) for n, _, _ in key_defs] + [typed_col(s1s, "_ep")]
        sat_top = sql_project(
            s1,
            [
                *tcol_specs(s1s, [*(n for n, _, _ in key_defs), "_ep"]),
                (
                    "_trk",
                    sa.func.dense_rank().over(
                        partition_by=k_cols,
                        order_by=[
                            typed_col(s1s, "_fp").desc(),
                            typed_col(s1s, "_fv").desc(),
                        ],
                    ),
                    int,
                ),
            ],
        ).filter(sa.column("_trk") == 1)
    else:
        sat_top = filter_max_attempt_sql(valid_only, key_defs, ep_expr, rcols.attempt)
    sts = sat_top.signals_schema
    k_names = [*(n for n, _, _ in key_defs), "_ep"]
    sat_grp = sql_project(
        sat_top,
        [("_cnt", sa.func.count(), int)],
        group_by=[typed_col(sts, n) for n in k_names],
    )
    sat_tot = sql_project(
        sat_grp.filter(_col("_cnt") > 1),
        [("_dups", sum_i64(_col("_cnt") - 1), int), ("_keys", sa.func.count(), int)],
    )
    with sat_tot._query.select("_dups", "_keys").as_iterable() as rows:
        dups, keys = next(iter(rows))
    if int(dups) > 0:
        warnings.warn(
            f"attempts='latest' collapsed {int(dups)} duplicate "
            f"row(s) sharing the same (attempt, epoch) across {int(keys)} key(s) "
            "(e.g. pass@k repeated attempts). Use attempts='mean' to aggregate "
            "attempts per key, or add an explicit attempt/seed column to on.",
            UserWarning,
            stacklevel=4,
        )


def _paired_stats_vs_baseline(
    per_key_valid: DataChain,
    ws: Any,
    cfg: _CompareCfg,
    arm_layout: ColLayout,
    cl_spec: _ClSpec,
    pairing: _PairingSpec,
    arm_k: Sequence[tuple[str, ColumnElement[Any], Any]],
    *,
    use_mcnemar: bool,
    n_by_arm: dict[Any, int],
) -> tuple[
    dict[Any, dict[str, Any]],
    dict[Any, _ArmSamples],
    int,
]:
    pvs, n_b, excl = (
        per_key_valid.signals_schema,
        len(arm_layout.leaf_names),
        {n for n, _, _ in arm_k},
    )
    b_eq, b_ne = arm_eq_ne_exprs(
        pvs,
        [f"_p_grp_{i}" for i in range(n_b)],
        flatten_arm_values(ws, arm_layout.canon, cfg.baseline),
    )
    joined, is_compat, _ = _join_prepared_arms(
        per_key_valid.filter(b_ne),
        per_key_valid.filter(b_eq),
        pairing,
        full_join=False,
        prefixes=("_c_", "_b_"),
        exclude_cols=excl,
    )

    if cl_spec.layouts:
        val_leaves = cl_spec.val_leaves
        cl_dis = sa.or_(
            *(
                null_safe_ne(_col(f"_b_{ln}"), _col(f"_c_{ln}"))
                for ln, _, _ in val_leaves
            ),
            _col("_b_cl_pres") != _col("_c_cl_pres"),
        )
        bad_cl = joined.filter(sa.and_(is_compat, cl_dis))
        sel = [
            *[n for n, _, _ in pairing.jk],
            *[f"_b_{ln}" for ln, _, _ in val_leaves],
            *[f"_c_{ln}" for ln, _, _ in val_leaves],
        ]
        with bad_cl._query.select(*sel).limit(1).as_iterable() as rows:
            err_r = next(iter(rows), None)
        if err_r is not None:
            nk, nc = len(pairing.jk), len(val_leaves)
            bv = err_r[nk] if nc == 1 else tuple(err_r[nk : nk + nc])
            cv = err_r[nk + nc] if nc == 1 else tuple(err_r[nk + nc :])
            raise ValueError(
                f"paired rows for key {tuple(err_r[:nk])!r} disagree on "
                f"cluster_on={cfg.cluster_on!r}: baseline={bv!r} vs candidate={cv!r}"
            )
        joined = joined.filter(
            sa.and_(_col("_b_cl_pres") == 1, _col("_c_cl_pres") == 1)
        )

    c_grp = [f"_c_grp_{i}" for i in range(n_b)]
    diff_e = sa.cast(_col("_c_val"), Float()) - sa.cast(_col("_b_val"), Float())
    agg_specs: list[tuple[str, ColumnElement[Any], Any]] = [
        ("n_matched", sum_bool_i64(is_compat), int),
        ("n_incompat", sum_bool_i64(sa.not_(is_compat)), int),
        (
            "delta",
            sa.func.avg(sa.case((is_compat, diff_e), else_=_NULL_F64)),
            float | None,
        ),
    ]
    if use_mcnemar:
        b_pt, c_pt = is_true(_col("_b_pas")), is_true(_col("_c_pas"))
        agg_specs.extend(
            [
                ("b_disc", sum_bool_i64(sa.and_(is_compat, b_pt, sa.not_(c_pt))), int),
                ("c_disc", sum_bool_i64(sa.and_(is_compat, sa.not_(b_pt), c_pt)), int),
                (
                    "n_null_pas",
                    sum_bool_i64(
                        sa.and_(
                            is_compat,
                            sa.or_(
                                _col("_b_pas").is_(None),
                                _col("_c_pas").is_(None),
                                sa.cast(_col("_b_val"), Float())
                                != sa.case((b_pt, 1.0), else_=0.0),
                                sa.cast(_col("_c_val"), Float())
                                != sa.case((c_pt, 1.0), else_=0.0),
                            ),
                        )
                    ),
                    int,
                ),
            ]
        )
    pair_agg = sql_group_project(
        joined, [arm_layout.group_spec("group", c_grp)], agg_specs
    )
    h_names = (
        "group",
        "n_matched",
        "n_incompat",
        "delta",
        *(("b_disc", "c_disc", "n_null_pas") if use_mcnemar else ()),
    )
    raw = {_hashable_key(r[0]): r[1:] for r in hydrate_rows(pair_agg, h_names)}

    base_key = _hashable_key(cfg.baseline)
    cands = [a for a in cfg.ordered if _hashable_key(a) != base_key]
    n_bk = n_by_arm[base_key]
    paired_stats: dict[Any, dict[str, Any]] = {}
    for cand in cands:
        ck = _hashable_key(cand)
        row = raw.get(ck)
        nm, ni = (int(row[0]), int(row[1])) if row is not None else (0, 0)
        ps: dict[str, Any] = {
            "n_matched": nm,
            "n_unpaired_extra": n_by_arm[ck] + n_bk - 2 * nm - ni,
            "delta": None if (row is None or row[2] is None) else float(row[2]),
        }
        if use_mcnemar:
            ps["b_disc"], ps["c_disc"], ps["has_null_pas"] = (
                (int(row[3]), int(row[4]), int(row[5]) > 0)
                if row is not None
                else (0, 0, False)
            )
        paired_stats[ck] = ps

    compat_rows = joined.filter(is_compat)
    if not cands:
        base_unmatched = 0
    elif len(cands) == 1:
        base_unmatched = n_bk - paired_stats[_hashable_key(cands[0])]["n_matched"]
    else:
        crs = compat_rows.signals_schema
        s1 = sql_project(
            compat_rows,
            tcol_specs(crs, pairing.join_on),
            group_by=[typed_col(crs, c) for c in (*pairing.join_on, *c_grp)],
        )
        s2 = sql_project(
            s1,
            [("_dc", sa.func.count(), int)],
            group_by=[typed_col(s1.signals_schema, j) for j in pairing.join_on],
        )
        base_unmatched = n_bk - int(s2.filter(_col("_dc") == len(cands)).count())

    any_null_pas = any(ps.get("has_null_pas", False) for ps in paired_stats.values())
    p_samples: dict[Any, _ArmSamples] = {}
    if not use_mcnemar or any_null_pas or cfg.resamples > 0 or bool(cfg.cluster_cols):
        p_samples = _fetch_paired_diffs(compat_rows, c_grp, arm_layout, cl_spec)
    return paired_stats, p_samples, base_unmatched


def _build_mean_per_key(
    valid_only: DataChain,
    cfg: _CompareCfg,
    arm_layout: ColLayout,
    cl_spec: _ClSpec,
    arm_k: list[tuple[str, ColumnElement[Any], Any]],
    pairing: _PairingSpec,
    rcols: RetryCols,
) -> tuple[DataChain, dict[Any, tuple[int, float | None, int, int]]]:
    vs, n_b = valid_only.signals_schema, len(arm_layout.leaf_names)
    m_spec = metric_sql_spec(
        valid_only, cfg.metric, errors=cfg.errors, threshold=cfg.threshold
    )
    val_e = metric_val_expr(m_spec, cfg.threshold)
    payload_cols: list[tuple[str, ColumnElement[Any], Any]] = [
        *[
            (f"_g_{i}", typed_col(vs, lf), vs.get_column_type(lf))
            for i, lf in enumerate(arm_layout.leaf_names)
        ],
        *[(f"_c_{n}", e, t) for n, e, t in cl_spec.leaves],
        *[(f"_{m.alias}", m.expr, m.py_type) for m in pairing.flat_meta],
        ("_st", m_spec.status, int),
        ("_val", val_e, float | None),
    ]
    kept = filter_max_attempt_sql(
        valid_only,
        [*arm_k, *pairing.jk],
        parse_int_col_sql(valid_only, rcols.epoch, validate=False),
        rcols.attempt,
        payload_cols,
    )
    ks = kept.signals_schema
    g_in = [f"_g_{i}" for i in range(n_b)]
    kept_cl = kept.filter(_col("_c_cl_pres") == 1) if cl_spec.layouts else kept
    roll_agg = sql_group_project(
        kept_cl,
        [arm_layout.group_spec("group", g_in)],
        [
            ("nex", sum_bool_i64(typed_col(ks, "_st") == 2), int),
            ("nun", sum_bool_i64(typed_col(ks, "_st") == 3), int),
        ],
    )
    roll_counts = dict.fromkeys((_hashable_key(a) for a in cfg.ordered), (0, 0))
    for grp, nex, nun in hydrate_rows(roll_agg, ("group", "nex", "nun")):
        roll_counts[_hashable_key(grp)] = (int(nex), int(nun))

    kept_valid = kept.filter(sa.and_(_col("_st") == 1, _col("_val").is_not(None)))
    if cl_spec.layouts:
        q_kv = kept_valid._query.apply_steps().select().subquery()
        tp_cols = [q_kv.c[n] for n, _, _ in [*arm_k, *pairing.jk]]
        grp_q = [q_kv.c[f"_g_{i}"] for i in range(n_b)]
        bad_q = (
            sa.select(*grp_q, *[q_kv.c[n] for n, _, _ in pairing.jk])
            .select_from(q_kv)
            .group_by(*tp_cols, *grp_q)
            .having(
                col_disagrees_agg_cond(
                    [(q_kv.c[f"_c_{cn}"], ct) for cn, _, ct in cl_spec.leaves]
                )
            )
            .limit(1)
        )
        with safe_closing(
            kept_valid.session.catalog.warehouse.db.execute(bad_q)
        ) as rows:
            bad_r = next(iter(rows), None)
        if bad_r is not None:
            arm_v = bad_r[0] if n_b == 1 else tuple(bad_r[:n_b])
            raise ValueError(
                f"rows for key {tuple(bad_r[n_b:])!r} in arm {arm_v!r} "
                f"disagree on cluster_on={cfg.cluster_on!r}"
            )

    kvs = kept_valid.signals_schema
    key_names_all = [n for n, _, _ in [*arm_k, *pairing.jk]]
    max_map: list[tuple[str, str]] = [
        *((f"_g_{i}", f"_p_grp_{i}") for i in range(n_b)),
        *((f"_c_{n}", f"_p_{n}") for n, _, _ in cl_spec.leaves),
        *((f"_{m.alias}", f"_p_{m.alias}") for m in pairing.flat_meta),
    ]
    amb_e = meta_disagrees_agg_expr(
        [(typed_col(kvs, f"_{m.alias}"), m.py_type) for m in pairing.flat_meta]
    )
    task_agg = sql_project(
        kept_valid,
        [
            *tcol_specs(kvs, key_names_all),
            *[
                (dst, sa.func.max(typed_col(kvs, src)), kvs.get_column_type(src))
                for src, dst in max_map
            ],
            ("_p_val", sa.func.avg(typed_col(kvs, "_val")), float),
            ("_p_amb", amb_e, int),
        ],
        group_by=[typed_col(kvs, n) for n in key_names_all],
    )
    tas = task_agg.signals_schema
    p_grp = [f"_p_grp_{i}" for i in range(n_b)]
    task_agg_cl = (
        task_agg.filter(_col("_p_cl_pres") == 1) if cl_spec.layouts else task_agg
    )
    arm_sum = sql_group_project(
        task_agg_cl,
        [arm_layout.group_spec("group", p_grp)],
        [
            ("n", sa.func.count(), int),
            ("mean", sa.func.avg(typed_col(tas, "_p_val")), float | None),
        ],
    )
    stats: dict[Any, tuple[int, float | None, int, int]] = {
        _hashable_key(a): (0, None, *roll_counts[_hashable_key(a)]) for a in cfg.ordered
    }
    for grp, n, mean in hydrate_rows(arm_sum, ("group", "n", "mean")):
        ak = _hashable_key(grp)
        stats[ak] = (int(n), None if mean is None else float(mean), *roll_counts[ak])
    return task_agg, stats


def _compare_paired_or_mean_sql(
    work: DataChain,
    cfg: _CompareCfg,
    arm_layout: ColLayout,
    on_cols: list[str],
    req_cols: list[str],
    attempts: AttemptPolicy,
    rcols: RetryCols,
) -> list[dict[str, Any]]:
    is_mean = attempts == "mean"
    val_policy: Literal["latest", "all"] = "all" if attempts == "all" else "latest"
    _validate_retry_or_dup_keys(
        work,
        by=cfg.by,
        key_cols=on_cols,
        attempts=val_policy,
        arms=cfg.ordered,
        rcols=rcols,
    )

    ws, n_b = work.signals_schema, len(arm_layout.leaf_names)
    inv = work.filter(sa.not_(valid_key_sql(work, on_cols)))
    inv_agg = sql_group_project(
        inv, [arm_layout.group_spec("group")], [("_cinv", sa.func.count(), int)]
    )
    n_invalid = dict.fromkeys((_hashable_key(a) for a in cfg.ordered), 0)
    for grp, cnt in hydrate_rows(inv_agg, ("group", "_cinv")):
        n_invalid[_hashable_key(grp)] = int(cnt)

    valid_only = work.filter(valid_key_sql(work, on_cols))
    vs = valid_only.signals_schema
    arm_k = canonical_key_cols(valid_only, [cfg.by], "_ak", allow_null_keys=True)
    cl_spec = _cl_leaf_specs(valid_only, cfg.cluster_cols)
    p_grp = [f"_p_grp_{i}" for i in range(n_b)]
    pairing = _prepare_pairing(
        valid_only,
        on_cols,
        req_cols,
        rcols.epoch,
        use_epoch=(not is_mean and val_policy == "latest"),
    )

    if is_mean:
        per_key_valid, stats_by_arm = _build_mean_per_key(
            valid_only, cfg, arm_layout, cl_spec, arm_k, pairing, rcols
        )
    else:
        if val_policy == "latest":
            _warn_same_attempt_dups_sql(
                valid_only, [*arm_k, *pairing.jk], pairing.ep_expr, rcols
            )
        deduped, _ = dedup_arm_sql(
            valid_only,
            jk_cols=pairing.jk,
            orig_leaves=(),
            meta_flat=pairing.flat_meta,
            ep_expr=pairing.ep_expr,
            rcols=rcols,
            metric=cfg.metric,
            errors=cfg.errors,
            threshold=cfg.threshold,
            attempts=val_policy,
            side_prefix="_p_",
            arm_prefix_cols=arm_k,
            extra_cols=[
                *[
                    (f"grp_{i}", typed_col(vs, lf), vs.get_column_type(lf))
                    for i, lf in enumerate(arm_layout.leaf_names)
                ],
                *cl_spec.leaves,
            ],
            binarize_threshold=True,
        )
        ds = deduped.signals_schema
        deduped_cl = (
            deduped.filter(_col("_p_cl_pres") == 1) if cl_spec.layouts else deduped
        )
        stats_by_arm = _agg_arm_stats(
            deduped_cl,
            p_grp,
            arm_layout,
            typed_col(ds, "_p_st"),
            typed_col(ds, "_p_val"),
            cfg.ordered,
        )
        per_key_valid = deduped.filter(
            sa.and_(_col("_p_st") == 1, _col("_p_val").is_not(None))
        )

    arm_samples: dict[Any, _ArmSamples] = {}
    if cfg.resamples > 0:
        boot_valid = (
            per_key_valid.filter(_col("_p_cl_pres") == 1)
            if cl_spec.layouts
            else per_key_valid
        )
        arm_samples = _fetch_arm_boot_vectors(
            boot_valid, p_grp, arm_layout, cl_spec, "_p_"
        )

    paired_stats: dict[Any, dict[str, Any]] | None = None
    paired_samples: dict[Any, _ArmSamples] | None = None
    base_unmatched = 0
    if cfg.baseline is not None:
        paired_stats, paired_samples, base_unmatched = _paired_stats_vs_baseline(
            per_key_valid,
            ws,
            cfg,
            arm_layout,
            cl_spec,
            pairing,
            arm_k,
            use_mcnemar=not is_mean,
            n_by_arm={ak: s[0] for ak, s in stats_by_arm.items()},
        )

    return _finalize_compare_records(
        cfg,
        stats_by_arm,
        arm_samples,
        n_invalid=n_invalid,
        paired_stats=paired_stats,
        paired_samples=paired_samples,
        base_unmatched=base_unmatched,
        use_mcnemar=not is_mean,
    )


def compare(
    chain: DataChain,
    by: str,
    *,
    metric: str = "outcome",
    baseline: Any | None = None,
    on: str | Sequence[str] | None = None,
    require_equal: str | Sequence[str] | None = None,
    attempts: AttemptPolicy = "latest",
    errors: ErrorPolicy = "exclude",
    threshold: float | None = None,
    cluster_on: str | Sequence[str] | None = None,
    ci: float = 0.95,
    correction: CorrectionMethod = "holm",
    resamples: int = 10_000,
    seed: int = 0,
) -> DataChain:
    """Compare arms on a metric with bootstrap CIs and significance tests.

    Args:
        chain: Input chain.
        by: Arm/variant column name.
        metric: Metric column (`Outcome`, `Score`, `Check`, `bool`, `int`, or
            `float`).
        baseline: Reference arm for `delta`, `delta_ci_*`, `p_value`, and `p_adj`.
        on: Pairing key column(s). Omit for unpaired comparison; pass key(s)
            for paired McNemar/sign-flip tests.
        require_equal: Column(s) that must match on paired rows (requires
            `on=` and `baseline=`).
        attempts: `"latest"`, `"all"`, or `"mean"` per key (used with `on=`).
        errors: `"exclude"` (default) or `"as_failure"` (score errors as `0.0`).
        threshold: Cutoff (`value >= threshold` -> pass) for continuous metrics.
        cluster_on: Column(s) for cluster bootstrap and cluster-level tests.
        ci: Confidence interval level in `(0, 1)` (default `0.95`).
        correction: Multiple-testing adjustment: `"holm"`, `"bonferroni"`, or
            `"none"`.
        resamples: Bootstrap resamples (`0` skips CIs).
        seed: Random seed for resampling.

    Returns:
        DataChain: One row per arm with `group`, `n`, `mean`, `ci_low`, `ci_high`,
        `delta`, `delta_ci_low`, `delta_ci_high`, `p_value`, `p_adj`,
        `n_excluded`, `n_unscored`, `n_unpaired`, and `n_matched`.

    Example:
        ```py
        from datachain import C, evals, func

        summary = evals.compare(
            chain, by="arm", metric="outcome", baseline="v1", on="task"
        )

        # Breakdown by cause with share per arm
        w = func.window(partition_by="arm")
        causes = (
            chain.group_by(
                count=func.count(), partition_by=("arm", "outcome.cause")
            )
            .mutate(share=C("count") / func.sum("count").over(w))
            .order_by("arm", C("count").desc())
        )

        # Coverage: scored counts via agg() and missing keys via subtract()
        cov = chain.agg(
            lambda score: [(
                len(score),
                sum(s.error is None and s.verdict != "abstain" for s in score),
            )],
            output={"total": int, "scored": int},
        )
        missing = expected.subtract(chain, on="task")
        ```
    """
    import numpy as np

    from datachain.lib.dc.records import read_records

    on_cols = _validate_attempt_args(
        chain, on, attempts=attempts, errors=errors, threshold=threshold
    )
    req_cols = _validate_require_equal(
        chain,
        require_equal,
        has_on=bool(on_cols),
        has_baseline=baseline is not None,
    )
    cluster_cols = (
        tuple(_normalize_key_cols(chain, cluster_on, param_name="cluster_on"))
        if cluster_on is not None
        else ()
    )
    if correction not in (allowed_corr := get_args(CorrectionMethod)):
        raise ValueError(
            f"correction must be one of {allowed_corr}, got {correction!r}"
        )
    if not (0.0 < ci < 1.0):
        raise ValueError(f"ci must be between 0 and 1, got {ci!r}")
    if not isinstance(resamples, int) or isinstance(resamples, bool) or resamples < 0:
        raise ValueError(f"resamples must be a non-negative int, got {resamples!r}")

    _resolve(chain, by)
    rcols = discover_retry_cols(
        chain,
        need_retry=bool(on_cols and attempts in ("latest", "mean")),
        need_uid=bool(on_cols and attempts == "latest"),
    ).excluding(chain, by)
    needed = [
        by,
        metric,
        *on_cols,
        *req_cols,
        *cluster_cols,
        *rcols.cols(),
    ]
    work = project_and_persist_if_udf(chain, needed)
    validate_metric_runtime(
        work,
        metric_sql_spec(work, metric, errors=errors, threshold=threshold),
    )

    avail = distinct_arms_sql(work, by)
    schema: dict[str, Any] = {"group": _resolve(chain, by)[1], **_COMPARE_SCHEMA}
    if not avail:
        return read_records([], schema=schema, session=chain.session)
    ordered = sorted(avail, key=_arm_sort_key)
    if baseline is not None:
        baseline = _resolve_arm(baseline, avail, label="baseline", by=by)
        base_key = _hashable_key(baseline)
        ordered = [baseline, *[a for a in ordered if _hashable_key(a) != base_key]]

    cfg = _CompareCfg(
        by,
        metric,
        cluster_on,
        cluster_cols,
        errors,
        threshold,
        ordered,
        baseline,
        ci,
        resamples,
        np.random.default_rng(seed),
    )
    arm_layout = resolve_col_layout(work.signals_schema, by)
    records = (
        _compare_unpaired_sql(work, cfg, arm_layout)
        if not on_cols
        else _compare_paired_or_mean_sql(
            work, cfg, arm_layout, on_cols, req_cols, attempts, rcols
        )
    )
    for rec, p_adj in zip(
        records,
        _adjust_pvalues([r["p_value"] for r in records], correction),
        strict=True,
    ):
        rec["p_adj"] = p_adj
    return read_records(records, schema=schema, session=chain.session)
