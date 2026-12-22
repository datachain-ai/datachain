"""Multi-arm comparison (`evals.compare()`) and key-by-key diff (`evals.diff()`)."""

from __future__ import annotations

import hashlib
import math
import operator
from datetime import datetime
from typing import TYPE_CHECKING, Any

import sqlalchemy as sa

from datachain import C, func
from datachain.evals.resampling import (
    adjust_pvalues,
    bootstrap_ci,
    mcnemar_exact_p,
    sign_flip_pvalue,
    unpaired_bootstrap_ci,
    unpaired_perm_pvalue,
)
from datachain.evals.sql import (
    arm_sort_key,
    datetime_sql_literal,
    metric_sql_spec,
    normalize_col_list,
    project_typed,
    records_like,
    resolve_scalar_col,
    same_arm,
    snapshot_cols,
    valid_key_cond,
    validate_arm_value,
    validate_errors_and_threshold,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    import numpy as np
    from sqlalchemy.sql.elements import ColumnElement

    from datachain.evals.resampling import CorrectionMethod
    from datachain.evals.sql import ErrorPolicy, ScalarCol
    from datachain.func.func import Func
    from datachain.lib.dc import DataChain

_COMPARE_FIELDS: dict[str, Any] = {
    "n": int,
    "mean": float | None,
    "ci_low": float | None,
    "ci_high": float | None,
    "delta": float | None,
    "delta_ci_low": float | None,
    "delta_ci_high": float | None,
    "p_value": float | None,
    "p_adj": float | None,
    "n_error": int,
    "n_unscored": int,
    "n_unpaired": int,
    "n_matched": int | None,
}

_DIFF_OUT_COLS = (
    "pairing",
    "change",
    "baseline_value",
    "candidate_value",
    "delta",
    "baseline_status",
    "candidate_status",
    "baseline_reason",
    "candidate_reason",
)


def _resolve_unique_on(
    chain: DataChain,
    by_col: ScalarCol,
    on: str | Sequence[str] | None,
    *,
    required: bool = False,
) -> list[ScalarCol]:
    on_names = normalize_col_list(on, param="on", required=required)
    on_cols: list[ScalarCol] = []
    seen_db: set[str] = set()
    for name in on_names:
        sc = resolve_scalar_col(chain.signals_schema, name, param="on")
        if sc.db_col == by_col.db_col:
            raise ValueError(
                f"on= column {name!r} cannot be the same as by={by_col.name!r}"
            )
        if sc.db_col not in seen_db:
            seen_db.add(sc.db_col)
            on_cols.append(sc)
    return on_cols


def _arm_key(val: Any) -> tuple[type, Any]:
    if isinstance(val, float) and math.isnan(val):
        return (type(None), None)
    return (bool, val) if isinstance(val, bool) else (object, val)


def _is_valid_key(key: tuple[Any, ...]) -> bool:
    for v in key:
        if v is None or v == "":
            return False
        if isinstance(v, float) and math.isnan(v):
            return False
    return True


def _arm_rng(seed: int, arm: Any, tag: str) -> np.random.Generator:
    """Derive an independent deterministic RNG per arm so arm order/set never leaks."""
    import numpy as np

    digest = hashlib.sha256(f"{tag}:{type(arm).__name__}:{arm!r}".encode()).digest()
    arm_int = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(np.random.SeedSequence([seed, arm_int]))


def _safe_mean(vec: np.ndarray) -> float | None:
    if len(vec) == 0:
        return None
    scale = max(abs(float(vec.min())), abs(float(vec.max())))
    m = float((vec / scale).mean()) * scale if scale > 1e150 else float(vec.mean())
    return m if math.isfinite(m) else None


def _collect_arms(
    rows: Iterable[tuple[Any, ...]], n_keys: int
) -> dict[tuple[type, Any], dict[str, Any]]:
    """Stream projected rows into arm buckets, enforcing unique keys if ``n_keys``."""
    buckets: dict[tuple[type, Any], dict[str, Any]] = {}
    for row in rows:
        raw_arm = row[0]
        arm = None if (isinstance(raw_arm, float) and math.isnan(raw_arm)) else raw_arm
        ak = _arm_key(arm)
        bucket = buckets.get(ak)
        if bucket is None:
            bucket = {
                "arm": arm,
                "vals": [],
                "by_key": {},
                "n_error": 0,
                "n_unscored": 0,
                "n_invalid": 0,
            }
            buckets[ak] = bucket
        val, st = row[1 + n_keys], row[2 + n_keys]
        if st == "error":
            bucket["n_error"] += 1
        if n_keys > 0:
            key = row[1 : 1 + n_keys]
            if not _is_valid_key(key):
                bucket["n_invalid"] += 1
                continue
            if key in bucket["by_key"]:
                k_repr = key[0] if n_keys == 1 else key
                raise ValueError(
                    f"duplicate key {k_repr!r} in arm {arm!r}; "
                    "deduplicate or aggregate upstream (e.g. with .group_by())"
                )
            bucket["by_key"][key] = val
        if val is not None:
            bucket["vals"].append(float(val))
        elif st != "error":
            bucket["n_unscored"] += 1
    return buckets


def _paired_vs_base(
    base: dict[str, Any],
    cand: dict[str, Any],
    *,
    is_binary: bool,
    ci: float,
    resamples: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    import numpy as np

    b_map, c_map = base["by_key"], cand["by_key"]
    shared = sorted(
        b_map.keys() & c_map.keys(),
        key=lambda k: tuple(arm_sort_key(x) for x in k),
    )
    diffs_list: list[float] = []
    all_binary = True
    n10 = n01 = 0
    n_half_scored = 0
    for k in shared:
        bv, cv = b_map[k], c_map[k]
        if bv is not None and cv is not None:
            bf, cf = float(bv), float(cv)
            diffs_list.append(cf - bf)
            if bf not in (0.0, 1.0) or cf not in (0.0, 1.0):
                all_binary = False
            elif bf == 1.0 and cf == 0.0:
                n10 += 1
            elif bf == 0.0 and cf == 1.0:
                n01 += 1
        elif (bv is not None) != (cv is not None):
            n_half_scored += 1
    n_unpaired = (
        (len(b_map) - len(shared))
        + (len(c_map) - len(shared))
        + n_half_scored
        + base["n_invalid"]
        + cand["n_invalid"]
    )
    out: dict[str, Any] = {"n_matched": len(diffs_list), "n_unpaired": n_unpaired}
    if not diffs_list:
        return out
    diffs = np.array(diffs_list, dtype=np.float64)
    delta = _safe_mean(diffs)
    d_lo, d_hi = bootstrap_ci(diffs, ci=ci, resamples=resamples, rng=rng)
    use_mcnemar = is_binary or all_binary
    p_val: float | None = (
        mcnemar_exact_p(n10, n01)
        if use_mcnemar
        else sign_flip_pvalue(diffs, resamples=resamples, rng=rng)
    )
    out.update(delta=delta, delta_ci_low=d_lo, delta_ci_high=d_hi, p_value=p_val)
    return out


def _validate_int_arg(val: Any, *, name: str) -> int:
    if isinstance(val, bool):
        raise TypeError(f"{name} must be an int, got {val!r}")
    try:
        iv = operator.index(val)
    except TypeError as exc:
        raise TypeError(f"{name} must be an int, got {val!r}") from exc
    if iv < 0:
        raise ValueError(f"{name} must be a non-negative int, got {val!r}")
    return iv


def _unique_name(base: str, used: set[str]) -> str:
    name = base
    i = 0
    while name.casefold() in used:
        i += 1
        name = f"{base}_{i}"
    used.add(name.casefold())
    return name


def compare(
    chain: DataChain,
    *,
    by: str,
    metric: str,
    baseline: Any | None = None,
    on: str | Sequence[str] | None = None,
    errors: ErrorPolicy = "exclude",
    threshold: float | None = None,
    ci: float = 0.95,
    correction: CorrectionMethod = "holm",
    resamples: int = 10_000,
    seed: int = 0,
) -> DataChain:
    """Compare arms on a metric with bootstrap CIs and significance tests.

    When `on=` is given, requires at most one row per `(arm, on)` key
    (deduplicate or aggregate upstream if there are multiple attempts per key),
    and excludes rows with null/empty/NaN keys from `n`/`mean` (counting them
    in `n_unpaired`, along with unmatched and half-scored shared keys; errors on
    those rows are still counted in `n_error`). Each arm's `mean`, `ci_low`,
    and `ci_high` are computed over all scored rows in that arm, while `delta`,
    `delta_ci_*`, and `p_value` are computed over matched keys (`n_matched`)
    scored in both arms.

    `n_error` always counts rows with `status == "error"` regardless of the
    `errors=` policy; under `errors="as_failure"`, error rows are scored as
    `0.0` and counted in both `n` and `n_error`. Confidence intervals are
    unadjusted marginal intervals; `p_adj` applies multiple-testing correction
    across non-baseline arms.

    Args:
        chain: Input chain.
        by: Scalar arm/variant column name.
        metric: Metric column (`Score`, `Check`, `bool`, `int`, or `float`).
        baseline: Reference arm for `delta`, `delta_ci_*`, `p_value`, and `p_adj`.
        on: Scalar pairing key column(s). Omit for unpaired comparison; pass
            key(s) for paired comparison on matching items.
        errors: `"exclude"` (default) or `"as_failure"` (score errors as `0.0`;
            error rows are still counted in `n_error` as well as `n`).
        threshold: Cutoff (`value >= threshold` -> `1.0`) for continuous metrics.
        ci: Confidence interval level in `(0, 1)` (default `0.95`).
        correction: Multiple-testing adjustment: `"holm"`, `"bonferroni"`, or
            `"none"`.
        resamples: Bootstrap resamples (`0` skips CIs and resampling tests;
            exact small-sample and binary paired tests still run).
        seed: Non-negative random seed for reproducible per-arm resampling.

    Returns:
        DataChain: One row per arm with `group`, `n`, `mean`, `ci_low`, `ci_high`,
        `delta`, `delta_ci_low`, `delta_ci_high`, `p_value`, `p_adj`,
        `n_error`, `n_unscored`, `n_unpaired`, and `n_matched`.

    Example:
        ```py
        import datachain as dc
        from datachain import evals

        scored = dc.read_values(
            arm=["v1", "v1", "v2", "v2"],
            task=["t1", "t2", "t1", "t2"],
            grade=[evals.Score(value=1.0), evals.Score(value=0.0)] * 2,
        )
        summary = evals.compare(
            scored, by="arm", metric="grade", baseline="v1", on="task"
        )
        summary.show()
        ```
    """
    import numpy as np

    validate_errors_and_threshold(errors=errors, threshold=threshold)
    if baseline is not None:
        validate_arm_value(baseline, param="baseline")
    if isinstance(ci, bool) or not isinstance(ci, (int, float)) or not (0.0 < ci < 1.0):
        raise ValueError(f"ci must be in (0, 1), got {ci!r}")
    if correction not in ("holm", "bonferroni", "none"):
        raise ValueError(
            f"correction must be 'holm', 'bonferroni', or 'none', got {correction!r}"
        )
    resamples = _validate_int_arg(resamples, name="resamples")
    seed = _validate_int_arg(seed, name="seed")

    by_col = resolve_scalar_col(chain.signals_schema, by, param="by")
    on_cols = _resolve_unique_on(chain, by_col, on, required=False)
    m_spec = metric_sql_spec(chain, metric, errors=errors, threshold=threshold)

    out_schema: dict[str, Any] = {"group": by_col.py_type, **_COMPARE_FIELDS}
    work = snapshot_cols(chain, [by, metric, *(c.name for c in on_cols)])
    key_aliases = [f"_ev_k_{i}" for i in range(len(on_cols))]
    proj = project_typed(
        work,
        [
            ("_ev_arm", by_col.expr, by_col.py_type),
            *[
                (ka, c.expr, c.py_type)
                for ka, c in zip(key_aliases, on_cols, strict=True)
            ],
            ("_ev_val", m_spec.val_expr, float | None),
            ("_ev_st", m_spec.status_expr, str | None),
        ],
    )
    buckets = _collect_arms(
        proj.to_iter("_ev_arm", *key_aliases, "_ev_val", "_ev_st"),
        len(on_cols),
    )
    if not buckets:
        return records_like(chain, [], out_schema)

    ordered_keys = sorted(buckets, key=lambda ak: arm_sort_key(buckets[ak]["arm"]))
    if baseline is not None:
        match = next(
            (ak for ak in ordered_keys if same_arm(buckets[ak]["arm"], baseline)),
            None,
        )
        if match is None:
            avail_s = [buckets[ak]["arm"] for ak in ordered_keys]
            raise ValueError(
                f"baseline {baseline!r} not found in {by!r}; available: {avail_s}"
            )
        ordered_keys = [match, *(ak for ak in ordered_keys if ak != match)]

    # Sort each arm's values so resampling is reproducible regardless of DB row order.
    arm_vecs = {
        ak: np.sort(np.array(buckets[ak]["vals"], dtype=np.float64))
        for ak in ordered_keys
    }
    base_ak = ordered_keys[0] if baseline is not None else None
    base_mean = _safe_mean(arm_vecs[base_ak]) if base_ak is not None else None
    records: list[dict[str, Any]] = []

    for ak in ordered_keys:
        b = buckets[ak]
        vec = arm_vecs[ak]
        mean = _safe_mean(vec)
        ci_lo, ci_hi = bootstrap_ci(
            vec, ci=ci, resamples=resamples, rng=_arm_rng(seed, b["arm"], "ci")
        )
        rec: dict[str, Any] = {
            **dict.fromkeys(_COMPARE_FIELDS),
            "group": b["arm"],
            "n": len(vec),
            "mean": mean,
            "ci_low": ci_lo,
            "ci_high": ci_hi,
            "n_error": b["n_error"],
            "n_unscored": b["n_unscored"],
            "n_unpaired": b["n_invalid"],
        }
        if base_ak is not None:
            if ak == base_ak:
                rec["delta"] = 0.0 if mean is not None else None
            elif on_cols:
                rec.update(
                    _paired_vs_base(
                        buckets[base_ak],
                        b,
                        is_binary=m_spec.is_binary,
                        ci=ci,
                        resamples=resamples,
                        rng=_arm_rng(seed, b["arm"], "paired"),
                    )
                )
            elif mean is not None and base_mean is not None:
                b_vec = arm_vecs[base_ak]
                rng_u = _arm_rng(seed, b["arm"], "unpaired")
                d_lo, d_hi = unpaired_bootstrap_ci(
                    b_vec, vec, ci=ci, resamples=resamples, rng=rng_u
                )
                p_val = unpaired_perm_pvalue(b_vec, vec, resamples=resamples, rng=rng_u)
                delta_u = mean - base_mean
                rec.update(
                    delta=delta_u if math.isfinite(delta_u) else None,
                    delta_ci_low=d_lo,
                    delta_ci_high=d_hi,
                    p_value=p_val,
                )
        records.append(rec)

    adj = adjust_pvalues([r["p_value"] for r in records], correction)
    for rec, p_adj in zip(records, adj, strict=True):
        rec["p_adj"] = p_adj

    return records_like(chain, records, out_schema)


# ---------------------------------------------------------------------------
# evals.diff()
# ---------------------------------------------------------------------------


def _arm_filter(col: ScalarCol, value: Any) -> ColumnElement[Any]:
    if value is None:
        return col.expr.is_(None)
    if col.prim is bool:
        return col.expr == (sa.true() if value else sa.false())
    if col.prim is datetime:
        return col.expr == datetime_sql_literal(value)
    return col.expr == sa.literal(float(value) if col.prim is float else value)


def diff(
    chain: DataChain,
    *,
    by: str,
    baseline: Any,
    candidate: Any,
    metric: str,
    on: str | Sequence[str],
    errors: ErrorPolicy = "exclude",
    threshold: float | None = None,
) -> DataChain:
    """Compare two arms key-by-key to inspect regressions and pairing issues.

    Requires at most one row per `(arm, on)` key (deduplicate or aggregate
    upstream if there are multiple attempts per key). Rows with null, empty,
    or NaN keys are ignored. Dotted `on` paths (e.g. `"meta.task"`) are
    emitted with underscores (`"meta_task"`).

    Args:
        chain: Input chain.
        by: Scalar arm/variant column name.
        baseline: Baseline arm value.
        candidate: Candidate arm value.
        metric: Metric column (`Score`, `Check`, `bool`, `int`, or `float`).
        on: Scalar pairing key column(s) identifying the same item across arms.
        errors: `"exclude"` (default) or `"as_failure"` (score errors as `0.0`).
        threshold: Cutoff (`value >= threshold` -> `1.0`) for continuous metrics.

    Returns:
        DataChain: One row per paired key with `<on keys>`, `pairing`
        (`"matched"`, `"baseline_only"`, or `"candidate_only"`), `change`
        (`"regressed"`, `"improved"`, `"same"`, or `None`), `baseline_value`,
        `candidate_value`, `delta`, `baseline_status` and `candidate_status`
        (`"ok"`, `"abstain"`, `"error"`, or `None`), and `baseline_reason` and
        `candidate_reason` (`str | None`). Chain `.order_by("delta")` to view
        worst regressions first.

    Example:
        ```py
        import datachain as dc
        from datachain import C, evals

        scored = dc.read_values(
            arm=["v1", "v2"],
            task=["t1", "t1"],
            grade=[evals.Score(value=1.0), evals.Score(value=0.0)],
        )
        regs = (
            evals.diff(
                scored,
                by="arm",
                baseline="v1",
                candidate="v2",
                metric="grade",
                on="task",
            )
            .filter(C("change") == "regressed")
            .order_by("delta")
        )
        ```
    """
    validate_arm_value(baseline, param="baseline")
    validate_arm_value(candidate, param="candidate")
    if same_arm(baseline, candidate):
        raise ValueError(
            f"baseline and candidate must be different arms, got {baseline!r}"
        )
    validate_errors_and_threshold(errors=errors, threshold=threshold)

    by_col = resolve_scalar_col(chain.signals_schema, by, param="by")
    on_cols = _resolve_unique_on(chain, by_col, on, required=True)
    key_names = [c.db_col.replace("__", "_") for c in on_cols]
    out_names = [*key_names, *_DIFF_OUT_COLS]
    if len({n.casefold() for n in out_names}) != len(out_names):
        raise ValueError(f"diff() output columns collide: {out_names!r}")
    m_spec = metric_sql_spec(chain, metric, errors=errors, threshold=threshold)

    out_schema: dict[str, Any] = {
        **{kn: c.prim for kn, c in zip(key_names, on_cols, strict=True)},
        "pairing": str,
        "change": str | None,
        "baseline_value": float | None,
        "candidate_value": float | None,
        "delta": float | None,
        "baseline_status": str | None,
        "candidate_status": str | None,
        "baseline_reason": str | None,
        "candidate_reason": str | None,
    }
    work = snapshot_cols(chain, [by, metric, *(c.name for c in on_cols)], persist=True)
    avail = list(
        project_typed(work, [("_ev_a", by_col.expr, by_col.py_type)])
        .distinct("_ev_a")
        .to_values("_ev_a")
    )
    if not avail:
        return records_like(chain, [], out_schema)
    for val, label in ((baseline, "baseline"), (candidate, "candidate")):
        if not any(same_arm(a, val) for a in avail):
            avail_s = sorted(avail, key=arm_sort_key)
            raise ValueError(
                f"{label} {val!r} not found in {by!r}; available: {avail_s}"
            )

    is_b_expr = _arm_filter(by_col, baseline)
    is_c_expr = _arm_filter(by_col, candidate)
    both = work.filter(sa.and_(valid_key_cond(on_cols), sa.or_(is_b_expr, is_c_expr)))

    used_names = {n.casefold() for n in (*out_names, *both.signals_schema.values)}
    key_aliases = [_unique_name(f"_ev_k_{i}", used_names) for i in range(len(on_cols))]
    is_b_col, val_col, st_col, rsn_col, b_cnt_col, c_cnt_col, b_in_col, c_in_col = (
        _unique_name(base, used_names)
        for base in (
            "_ev_is_b",
            "_ev_val",
            "_ev_st",
            "_ev_rsn",
            "_ev_b_cnt",
            "_ev_c_cnt",
            "_ev_b_in",
            "_ev_c_in",
        )
    )

    inner = project_typed(
        both,
        [
            *[(ka, c.expr, c.prim) for ka, c in zip(key_aliases, on_cols, strict=True)],
            (is_b_col, sa.case((is_b_expr, 1), else_=0), int),
            (val_col, m_spec.val_expr, float | None),
            (st_col, m_spec.status_expr, str | None),
            (rsn_col, m_spec.reason_expr, str | None),
        ],
    )
    is_b = C(is_b_col) == 1
    is_c = C(is_b_col) == 0

    dup = inner.group_by(
        partition_by=key_aliases,
        **{
            b_cnt_col: func.count(where=is_b),
            c_cnt_col: func.count(where=is_c),
        },
        having=(C(b_cnt_col) > 1) | (C(c_cnt_col) > 1),
    ).limit(1)
    dup_rows: list[tuple[Any, ...]] = dup.to_list(*key_aliases, b_cnt_col, c_cnt_col)
    if dup_rows:
        first = dup_rows[0]
        key_vals = first[: len(key_aliases)]
        b_cnt = int(first[len(key_aliases)] or 0)
        arm_label = baseline if b_cnt > 1 else candidate
        key_repr = key_vals[0] if len(key_vals) == 1 else key_vals
        raise ValueError(
            f"duplicate key {key_repr!r} in arm {arm_label!r}; "
            "deduplicate or aggregate upstream (e.g. with .group_by())"
        )

    diff_exprs: dict[str, Func | ColumnElement[Any]] = {
        b_in_col: func.count(where=is_b),
        c_in_col: func.count(where=is_c),
        "baseline_value": func.any_value(val_col, where=is_b),
        "candidate_value": func.any_value(val_col, where=is_c),
        "baseline_status": func.any_value(st_col, where=is_b),
        "candidate_status": func.any_value(st_col, where=is_c),
        "baseline_reason": func.any_value(rsn_col, where=is_b),
        "candidate_reason": func.any_value(rsn_col, where=is_c),
        "pairing": func.case(
            ((C(b_in_col) > 0) & (C(c_in_col) == 0), "baseline_only"),
            ((C(b_in_col) == 0) & (C(c_in_col) > 0), "candidate_only"),
            else_="matched",
        ),
        "delta": C("candidate_value") - C("baseline_value"),
        "change": func.case(
            (C("candidate_value") > C("baseline_value"), "improved"),
            (C("candidate_value") < C("baseline_value"), "regressed"),
            (C("candidate_value") == C("baseline_value"), "same"),
        ),
    }
    grouped = inner.group_by(partition_by=key_aliases, **diff_exprs)
    return project_typed(
        grouped,
        [
            *[
                (kn, sa.column(ka), c.prim)
                for kn, ka, c in zip(key_names, key_aliases, on_cols, strict=True)
            ],
            *[(col, sa.column(col), out_schema[col]) for col in _DIFF_OUT_COLS],
        ],
    )
