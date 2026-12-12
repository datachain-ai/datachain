"""Confusion counts and agreement metrics for judges and checks (`evals.validate()`)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import sqlalchemy as sa

from datachain.evals.sql import (
    arm_sort_key,
    metric_sql_spec,
    project_typed,
    records_like,
    resolve_scalar_col,
    snapshot_cols,
    sum_bool,
    validate_errors_and_threshold,
)

if TYPE_CHECKING:
    from sqlalchemy.sql.elements import ColumnElement

    from datachain.lib.dc import DataChain


def _sdiv(num: float, den: float) -> float | None:
    return num / den if den > 0 else None


def _compute_metrics(
    tp: int, fp: int, tn: int, fn: int, n_abs: int, n_err: int
) -> dict[str, float | None]:
    n = tp + fp + tn + fn
    prec = _sdiv(tp, tp + fp)
    rec = _sdiv(tp, tp + fn)
    f1 = _sdiv(2.0 * tp, 2 * tp + fp + fn)
    acc = _sdiv(tp + tn, n)
    spec = _sdiv(tn, tn + fp)
    bal_acc = (rec + spec) / 2.0 if rec is not None and spec is not None else None
    abs_rate = _sdiv(n_abs, n + n_abs + n_err)
    num_k = 2.0 * (tp * tn - fp * fn)
    den_k = (tp + fp) * (fp + tn) + (tp + fn) * (fn + tn)
    kappa = num_k / den_k if n > 0 and den_k > 0 else None
    return {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "abstain_rate": abs_rate,
        "cohen_kappa": kappa,
    }


def validate(
    chain: DataChain,
    *,
    pred: str,
    gold: str,
    by: str | None = None,
    threshold: float | None = None,
    positive: bool = True,
) -> DataChain:
    """Validate a judge, check, or classifier column against ground-truth labels.

    Args:
        chain: Input chain.
        pred: Predicted column (`Score`, `Check`, `bool`, `int`, or `float`
            with `threshold=`).
        gold: Ground-truth binary column (`bool`, `0`/`1`, `Score`, or `Check`).
        by: Optional scalar column to compute metrics per group (emitted as
            `group`).
        threshold: Cutoff (`value >= threshold`) required when `pred` is
            continuous numeric.
        positive: Polarity (`True` treats pass as positive; pass `False` when
            failures represent detections, e.g. `checks.secrets()` against a
            `has_secret` label). When `gold` is also a `Score` or `Check`,
            `positive=False` treats failures as positive for both columns.

    Returns:
        DataChain: One row overall (or per `group`) with confusion counts
        (`n`, `tp`, `fp`, `tn`, `fn`, `n_abstain`, `n_error`, `n_missing_gold`)
        and metrics (`precision`, `recall`, `f1`, `accuracy`,
        `balanced_accuracy`, `abstain_rate`, `cohen_kappa`).

    Example:
        ```py
        import datachain as dc
        from datachain import evals

        scored = dc.read_values(
            split=["val", "val"],
            grade=[evals.Score(value=1.0), evals.Score(value=0.0)],
            human_label=[True, False],
        )
        report = evals.validate(
            scored, pred="grade", gold="human_label", by="split"
        )
        ```
    """
    if not isinstance(positive, bool):
        raise TypeError(f"positive must be a bool, got {positive!r}")
    validate_errors_and_threshold(threshold=threshold)

    by_col = (
        resolve_scalar_col(chain.signals_schema, by, param="by")
        if by is not None
        else None
    )
    g_spec = metric_sql_spec(
        chain, gold, errors="exclude", threshold=None, param="gold"
    )
    p_spec = metric_sql_spec(
        chain, pred, errors="exclude", threshold=threshold, param="pred"
    )

    work = snapshot_cols(
        chain, [pred, gold, *(c for c in (by,) if c is not None)], persist=False
    )
    # Inner projection isolates internal names from output aliases (ClickHouse-safe)
    # and avoids repeating metric CASE expressions across all confusion counts.
    inner_specs: list[tuple[str, ColumnElement[Any], Any]] = [
        ("_ev_g", g_spec.val_expr, float | None),
        ("_ev_p", p_spec.val_expr, float | None),
        ("_ev_st", p_spec.status_expr, str | None),
    ]
    if by_col is not None:
        inner_specs.append(("_ev_by", by_col.expr, by_col.py_type))
    inner = project_typed(work, inner_specs)

    gv: ColumnElement[Any] = sa.column("_ev_g")
    pv: ColumnElement[Any] = sa.column("_ev_p")
    pst: ColumnElement[Any] = sa.column("_ev_st")
    has_g, has_p = gv.is_not(None), pv.is_not(None)
    is_err = pst == "error"
    is_abs = sa.and_(sa.not_(has_p), sa.not_(is_err))
    bad_g = sa.and_(has_g, gv != 0.0, gv != 1.0)
    bad_p = sa.and_(has_p, pv != 0.0, pv != 1.0)

    p_pos, p_neg = (1.0, 0.0) if positive else (0.0, 1.0)
    g_pos, g_neg = (
        (0.0, 1.0) if (not positive and g_spec.is_pass_fail_model) else (1.0, 0.0)
    )

    agg_specs: list[tuple[str, ColumnElement[Any], Any]] = []
    group_by: list[ColumnElement[Any]] = []
    if by_col is not None:
        by_e: ColumnElement[Any] = sa.column("_ev_by")
        agg_specs.append(("group", by_e, by_col.py_type))
        group_by.append(by_e)
    agg_specs.extend(
        [
            ("tp", sum_bool(sa.and_(has_g, has_p, gv == g_pos, pv == p_pos)), int),
            ("fp", sum_bool(sa.and_(has_g, has_p, gv == g_neg, pv == p_pos)), int),
            ("tn", sum_bool(sa.and_(has_g, has_p, gv == g_neg, pv == p_neg)), int),
            ("fn", sum_bool(sa.and_(has_g, has_p, gv == g_pos, pv == p_neg)), int),
            ("n_abstain", sum_bool(sa.and_(has_g, is_abs)), int),
            ("n_error", sum_bool(sa.and_(has_g, is_err)), int),
            ("n_missing_gold", sum_bool(sa.not_(has_g)), int),
            (
                "n_bad_g",
                sum_bool(bad_g) if g_spec.is_continuous else sa.literal(0),
                int,
            ),
            (
                "n_bad_p",
                sum_bool(bad_p)
                if (p_spec.is_continuous and threshold is None)
                else sa.literal(0),
                int,
            ),
        ]
    )
    counts = project_typed(inner, agg_specs, group_by=group_by)
    col_names = [name for name, _, _ in agg_specs]

    records: list[dict[str, Any]] = []
    for row in counts.to_iter(*col_names):
        offset = 1 if by_col is not None else 0
        counts_vals: tuple[Any, ...] = row[offset:]
        tp, fp, tn, fn, n_abs, n_err, n_mg, n_bg, n_bp = (
            int(v or 0) for v in counts_vals
        )
        if n_bg > 0:
            raise ValueError(f"gold column {gold!r} must contain binary (0/1) values")
        if n_bp > 0:
            raise ValueError(
                f"threshold= is required for continuous pred column {pred!r}"
            )
        rec: dict[str, Any] = {}
        if by_col is not None:
            rec["group"] = row[0]
        rec.update(
            n=tp + fp + tn + fn,
            tp=tp,
            fp=fp,
            tn=tn,
            fn=fn,
            n_abstain=n_abs,
            n_error=n_err,
            n_missing_gold=n_mg,
            **_compute_metrics(tp, fp, tn, fn, n_abs, n_err),
        )
        records.append(rec)

    if by_col is not None:
        records.sort(key=lambda r: arm_sort_key(r["group"]))

    out_schema: dict[str, Any] = {
        **({"group": by_col.py_type} if by_col is not None else {}),
        "n": int,
        "tp": int,
        "fp": int,
        "tn": int,
        "fn": int,
        "n_abstain": int,
        "n_error": int,
        "n_missing_gold": int,
        "precision": float | None,
        "recall": float | None,
        "f1": float | None,
        "accuracy": float | None,
        "balanced_accuracy": float | None,
        "abstain_rate": float | None,
        "cohen_kappa": float | None,
    }
    return records_like(chain, records, out_schema)
