"""Bootstrap confidence intervals, significance tests, and p-value adjustments."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np

CorrectionMethod = Literal["holm", "bonferroni", "none"]

_BOOT_MAX_ELEMS = 4_000_000
_EXACT_SIGN_FLIP_MAX = 12


def _boot_means(
    values: np.ndarray, resamples: int, rng: np.random.Generator
) -> np.ndarray:
    import numpy as np

    n = len(values)
    # Shift by midpoint/scale so sums of huge finite floats (e.g. 1e308) never overflow
    lo_v, hi_v = float(values.min()), float(values.max())
    scale = max(abs(lo_v), abs(hi_v))
    if scale > 1e150:
        scaled = values / scale
    else:
        scale, scaled = 1.0, values

    out = np.empty(resamples, dtype=np.float64)
    chunk = max(1, min(resamples, _BOOT_MAX_ELEMS // max(n, 1)))
    for start in range(0, resamples, chunk):
        end = min(start + chunk, resamples)
        idx = rng.integers(0, n, size=(end - start, n))
        out[start:end] = scaled[idx].mean(axis=1)
    return out * scale if scale != 1.0 else out


def _quantile_ci(samples: np.ndarray, ci: float) -> tuple[float, float]:
    import numpy as np

    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(samples, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def bootstrap_ci(
    values: np.ndarray,
    *,
    ci: float,
    resamples: int,
    rng: np.random.Generator,
) -> tuple[float | None, float | None]:
    """Percentile bootstrap confidence interval for the mean."""
    import numpy as np

    if len(values) < 2 or resamples <= 0 or not np.all(np.isfinite(values)):
        return None, None
    if float(values.min()) == float(values.max()):
        v = float(values[0])
        return v, v
    return _quantile_ci(_boot_means(values, resamples, rng), ci)


def unpaired_bootstrap_ci(
    base_vals: np.ndarray,
    cand_vals: np.ndarray,
    *,
    ci: float,
    resamples: int,
    rng: np.random.Generator,
) -> tuple[float | None, float | None]:
    """Two-sample percentile bootstrap CI for ``mean(cand) - mean(base)``."""
    import numpy as np

    if (
        len(base_vals) < 2
        or len(cand_vals) < 2
        or resamples <= 0
        or not np.all(np.isfinite(base_vals))
        or not np.all(np.isfinite(cand_vals))
    ):
        return None, None
    if float(base_vals.min()) == float(base_vals.max()) and float(
        cand_vals.min()
    ) == float(cand_vals.max()):
        d = float(cand_vals[0]) - float(base_vals[0])
        return (d, d) if math.isfinite(d) else (None, None)
    b_means = _boot_means(base_vals, resamples, rng)
    c_means = _boot_means(cand_vals, resamples, rng)
    diffs = c_means - b_means
    if not np.all(np.isfinite(diffs)):
        return None, None
    return _quantile_ci(diffs, ci)


def mcnemar_exact_p(n10: int, n01: int) -> float:
    """Exact two-sided McNemar binomial p-value in O(sqrt(n)) time."""
    n = n10 + n01
    if n == 0 or n10 == n01:
        return 1.0
    k = min(n10, n01)
    # Start at P(X = k) in log-space and step downwards via exact ratio recurrence.
    log_pk = (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        - n * math.log(2.0)
    )
    term = math.exp(log_pk)
    total = term
    for i in range(k, 0, -1):
        term *= i / (n - i + 1)
        total += term
        if term <= total * 1e-16:
            break
    return min(1.0, 2.0 * total)


def sign_flip_pvalue(
    diffs: np.ndarray, *, resamples: int, rng: np.random.Generator
) -> float | None:
    """Two-sided paired sign-flip randomization test."""
    import numpy as np

    if len(diffs) < 2 or not np.all(np.isfinite(diffs)):
        return None
    nz = diffs[diffs != 0.0]
    n_nz = len(nz)
    if n_nz == 0:
        return 1.0
    # Scale to [-1, 1] so extreme finite magnitudes (e.g. 1e308) cannot overflow.
    nz_s = nz / float(np.max(np.abs(nz)))
    obs = abs(float(nz_s.sum()))
    thresh = obs - max(obs, float(np.abs(nz_s).sum())) * 1e-12

    if n_nz <= _EXACT_SIGN_FLIP_MAX:
        signs = 1.0 - 2.0 * ((np.arange(1 << n_nz)[:, None] >> np.arange(n_nz)) & 1)
        exceed = int(np.sum(np.abs((signs * nz_s).sum(axis=1)) >= thresh))
        return min(1.0, exceed / (1 << n_nz))

    if resamples <= 0:
        return None
    exceed = 0
    chunk = max(1, min(resamples, _BOOT_MAX_ELEMS // max(n_nz, 1)))
    for start in range(0, resamples, chunk):
        end = min(start + chunk, resamples)
        signs = rng.choice((-1.0, 1.0), size=(end - start, n_nz))
        exceed += int(np.sum(np.abs((signs * nz_s).sum(axis=1)) >= thresh))
    return float((exceed + 1) / (resamples + 1))


def unpaired_perm_pvalue(
    base_vals: np.ndarray,
    cand_vals: np.ndarray,
    *,
    resamples: int,
    rng: np.random.Generator,
) -> float | None:
    """Two-sided permutation test for ``mean(cand) - mean(base)``."""
    import numpy as np

    nb, nc = len(base_vals), len(cand_vals)
    if (
        nb < 2
        or nc < 2
        or resamples <= 0
        or not np.all(np.isfinite(base_vals))
        or not np.all(np.isfinite(cand_vals))
    ):
        return None
    pooled = np.concatenate([base_vals, cand_vals])
    lo_v, hi_v = float(pooled.min()), float(pooled.max())
    if lo_v == hi_v:
        return 1.0
    # Scale first if near float max so centering cannot overflow to inf.
    scale = max(abs(lo_v), abs(hi_v))
    work = pooled / scale if scale > 1e150 else pooled
    centered = work - float(work.mean())
    b_c, c_c = centered[:nb], centered[nb:]
    obs = abs(float(c_c.mean()) - float(b_c.mean()))
    if obs == 0.0:
        return 1.0
    thresh = obs - max(obs, float(np.abs(centered).mean())) * 1e-12

    total_sum = float(centered.sum())
    n_all = nb + nc
    exceed = 0
    chunk = max(1, min(resamples, _BOOT_MAX_ELEMS // max(n_all, 1)))
    for start in range(0, resamples, chunk):
        k = min(start + chunk, resamples) - start
        b_idx = rng.random((k, n_all)).argpartition(nb, axis=1)[:, :nb]
        b_sum = centered[b_idx].sum(axis=1)
        diffs = np.abs((total_sum - b_sum) / nc - b_sum / nb)
        exceed += int(np.sum(diffs >= thresh))
    return float((exceed + 1) / (resamples + 1))


def adjust_pvalues(
    pvalues: Sequence[float | None], method: CorrectionMethod
) -> list[float | None]:
    """Adjust p-values for multiple testing (Holm-Bonferroni, Bonferroni, or none)."""
    if method not in ("holm", "bonferroni", "none"):
        raise ValueError(
            f"correction must be 'holm', 'bonferroni', or 'none', got {method!r}"
        )
    if method == "none":
        return list(pvalues)
    out: list[float | None] = [None] * len(pvalues)
    valid = [(i, p) for i, p in enumerate(pvalues) if p is not None]
    m = len(valid)
    if m == 0:
        return out
    if method == "bonferroni":
        for i, p in valid:
            out[i] = min(1.0, p * m)
        return out
    valid.sort(key=lambda kv: kv[1])
    running_max = 0.0
    for rank, (i, p) in enumerate(valid):
        running_max = max(running_max, min(1.0, p * (m - rank)))
        out[i] = running_max
    return out
