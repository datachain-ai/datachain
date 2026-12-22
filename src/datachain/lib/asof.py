"""In-memory per-episode timestamp alignment for multi-rate sensor streams.

This module is a temporary Python/NumPy workaround for aligning multi-rate
sensor streams inside `.map()` or UDFs while DataChain's SQLite backend lacks
native `ASOF JOIN`. Prefer native DB-level `ASOF JOIN` once supported.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from math import floor, isfinite, isnan
from numbers import Integral, Real
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from datachain.lib.data_model import DataModel
from datachain.lib.time_window import NON_NEGATIVE_CLOCKS, TimeWindow


class AsofDriftSummary(DataModel):
    """Coverage and signed/absolute timestamp residuals in clock units.

    Residuals follow the sign convention `dt = target_ts - matched_ts`.

    Attributes:
        count: Total number of target timestamps.
        valid_count: Number of target timestamps with a valid match.
        missing_count: Number of unmatched target timestamps.
        missing_fraction: Fraction of unmatched targets (`missing_count / count`,
            or `0.0` when `count == 0`).
        max_abs_dt: Maximum `|dt|` across matched targets, or `None` if none matched.
        p95_abs_dt: 95th percentile of `|dt|` across matched targets, or `None`.
        median_abs_dt: Median of `|dt|` across matched targets, or `None`.
        mean_dt: Mean signed residual `dt` across matched targets, or `None`.
    """

    count: int = 0
    valid_count: int = 0
    missing_count: int = 0
    missing_fraction: float = 0.0
    max_abs_dt: float | None = None
    p95_abs_dt: float | None = None
    median_abs_dt: float | None = None
    mean_dt: float | None = None


@dataclass(frozen=True)
class AsofAlignment:
    """Source indices, timestamps, and values aligned to the target clock.

    Residuals follow the sign convention `dt = target_ts - matched_ts`.
    Unmatched positions have `indices == -1`, `valid_mask == False`, and
    sentinel values of `0` in `matched_ts`/`dt` for integer timestamps or
    `NaN` for floating-point timestamps.

    Attributes:
        target_ts: Copy of the sorted target timestamps.
        indices: Matched source index per target, or `-1` where unmatched.
        matched_ts: Matched source timestamp per target (`0` for integer
            timestamps or `NaN` for float timestamps where unmatched).
        dt: Signed residual `target_ts - matched_ts` per target (`0` for integer
            timestamps or `NaN` for float timestamps where unmatched).
        valid_mask: Boolean mask indicating whether each target matched within
            tolerance.
        values: Aligned `source_values` array with unmatched rows filled by
            `fill_value`, or `None` when `source_values` was omitted.
    """

    target_ts: np.ndarray
    indices: np.ndarray
    matched_ts: np.ndarray
    dt: np.ndarray
    valid_mask: np.ndarray
    values: np.ndarray | None

    def summary(self) -> AsofDriftSummary:
        """Summarize coverage and residuals."""
        return asof_drift_summary(self)

    def gap_windows(
        self,
        *,
        min_gap_duration: float = 0.0,
        min_gap_samples: int = 1,
        clock: str = "episode",
        unit: Literal["s", "ns"] | None = None,
        streams: str | Sequence[str] = "asof",
        reason: str = "asof_alignment_gap",
        severity: str = "warn",
        uid: str = "",
        source: str = "",
    ) -> list[TimeWindow]:
        """Return contiguous missing intervals on the target clock."""
        return asof_gap_windows(
            self.target_ts,
            self.valid_mask,
            min_gap_duration=min_gap_duration,
            min_gap_samples=min_gap_samples,
            clock=clock,
            unit=unit,
            streams=streams,
            reason=reason,
            severity=severity,
            uid=uid,
            source=source,
        )


def _timestamps(values: ArrayLike) -> np.ndarray:
    ts = np.asarray(values)
    if ts.ndim != 1 or ts.dtype.kind not in "iuf":
        raise ValueError("Expected one-dimensional real timestamps")
    if not np.isfinite(ts).all() or np.any(ts[1:] < ts[:-1]):
        raise ValueError("Timestamps must be finite and non-decreasing")
    return ts


def _nonnegative(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, Real)
        and isfinite(value)
        and float(value) >= 0
    )


def _fill(values: np.ndarray, fill: Any) -> tuple[np.dtype, Any]:
    dtype = values.dtype
    if dtype.kind in "biuf" and np.asarray(fill).dtype.kind in "SU":
        raise ValueError(f"Incompatible fill_value {fill!r} for {dtype}")
    if dtype.kind in "biu":
        if isinstance(fill, (np.integer, np.floating)):
            fill = fill.item()
        bounds = (
            (0, 1) if dtype.kind == "b" else (np.iinfo(dtype).min, np.iinfo(dtype).max)
        )
        integral_fill = (
            isinstance(fill, Real) and isfinite(fill) and fill == floor(fill)
        )
        if integral_fill and bounds[0] <= int(fill) <= bounds[1]:
            return dtype, fill
    if dtype.kind in "SU" and np.asarray(fill).dtype.kind != dtype.kind:
        return np.dtype(object), fill
    if dtype.kind in "Mm" and isinstance(fill, Real) and isnan(float(fill)):
        return dtype, "NaT"
    try:
        promoted = (
            np.dtype(np.float64)
            if dtype.kind in "biu" and isinstance(fill, (float, np.floating))
            else np.result_type(dtype, np.min_scalar_type(fill))
        )
    except TypeError as exc:
        raise ValueError(f"Incompatible fill_value {fill!r} for {dtype}") from exc
    if promoted.kind == "f" and dtype.kind in "iu":
        if isinstance(fill, Integral):
            return np.dtype(object), fill
        if _large_integers(values):
            raise ValueError(
                "Use an explicit integer fill_value within the source dtype range"
            )
    return promoted, fill


def _large_integers(values: np.ndarray) -> bool:
    return (
        values.dtype.kind in "iu"
        and values.size > 0
        and (int(values.min()) < -(2**53) or int(values.max()) > 2**53)
    )


def _prepare_timestamp_pair(
    target: np.ndarray,
    source: np.ndarray,
    tolerance: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int | float | None]:
    integer_ts = target.dtype.kind in "iu" and source.dtype.kind in "iu"
    if target.size == 0 or source.size == 0:
        if integer_ts:
            limit = np.iinfo(np.int64).max
            out_dtype = np.dtype(
                object if target.size > 0 and int(target[-1]) > limit else np.int64
            )
            return (
                target,
                source,
                np.zeros(target.shape, dtype=out_dtype),
                np.zeros(target.shape, dtype=out_dtype),
                tolerance,
            )
        return (
            target,
            source,
            np.full(target.shape, np.nan, dtype=np.float64),
            np.full(target.shape, np.nan, dtype=np.float64),
            tolerance,
        )
    if integer_ts:
        low = min(int(target[0]), int(source[0]))
        high = max(int(target[-1]), int(source[-1]))
        # Use Python integers when a timestamp or difference could overflow int64.
        limit = np.iinfo(np.int64).max
        dtype = np.dtype(np.int64 if max(high, high - low) <= limit else object)
        target = target.astype(dtype, copy=False)
        source = source.astype(dtype, copy=False)
        int_tol: int | None = None
        if tolerance is not None:
            int_tol = int(tolerance)  # Distances are integral clock ticks.
            if dtype == np.int64:
                int_tol = min(int_tol, limit)
        return (
            target,
            source,
            np.zeros(target.shape, dtype=dtype),
            np.zeros(target.shape, dtype=dtype),
            int_tol,
        )
    if _large_integers(target) or _large_integers(source):
        raise ValueError("Mixed integer/float timestamps exceed float64 precision")
    if (
        target.dtype.kind == "f"
        and source.dtype.kind == "f"
        and target.dtype != source.dtype
    ):
        cmp_dtype = (
            target.dtype
            if target.dtype.itemsize < source.dtype.itemsize
            else source.dtype
        )
        t_cmp = target.astype(cmp_dtype)
        s_cmp = source.astype(cmp_dtype)
        if not (np.isfinite(t_cmp).all() and np.isfinite(s_cmp).all()):
            raise ValueError(f"Mixed float timestamps exceed {cmp_dtype} finite range")
        return (
            t_cmp,
            s_cmp,
            np.full(target.shape, np.nan, dtype=np.float64),
            np.full(target.shape, np.nan, dtype=np.float64),
            tolerance,
        )
    dtype = np.result_type(source.dtype, target.dtype, np.float64)
    return (
        target.astype(dtype),
        source.astype(dtype),
        np.full(target.shape, np.nan, dtype=np.float64),
        np.full(target.shape, np.nan, dtype=np.float64),
        tolerance,
    )


def asof_align(
    target_ts: ArrayLike,
    source_ts: ArrayLike,
    source_values: ArrayLike | None = None,
    *,
    direction: Literal["backward", "forward", "nearest"] = "backward",
    tolerance: float | None = None,
    fill_value: Any = np.nan,
) -> AsofAlignment:
    """Align source samples to sorted target timestamps in the same clock domain.

    In-memory Python/NumPy per-episode alignment workaround for multi-rate
    sensor streams while DataChain's SQLite backend lacks native `ASOF JOIN`;
    intended for use inside `.map()` or UDFs.

    Backward alignment selects the last source sample at or before each target.
    Forward alignment selects the first at or after it. Nearest alignment favors
    the backward candidate on ties, including exact matches at duplicate times.

    Residuals follow `dt = target_ts - matched_ts`. Floating-point tolerances
    are compared to the computed residual, subject to floating-point rounding.
    A match beyond tolerance has index `-1` and `valid_mask` set to `False`.
    When both `target_ts` and `source_ts` are integer arrays, `matched_ts` and
    `dt` preserve exact integer precision (`int64`, or `object` if values or
    differences exceed `int64` range) with `0` at unmatched positions. For
    floating-point timestamps, `matched_ts` and `dt` are `float64` with `NaN`
    at unmatched positions.

    Parameters:
        target_ts: Sorted 1-D finite real target timestamps.
        source_ts: Sorted 1-D finite real source timestamps in the same clock
            domain as `target_ts`.
        source_values: Optional array whose leading axis indexes `source_ts`.
            Unmatched rows receive `fill_value`.
        direction: Match direction: `"backward"` (default), `"forward"`, or
            `"nearest"`.
        tolerance: Optional maximum allowed `|target_ts - matched_ts|` in clock
            units (must be finite and non-negative).
        fill_value: Fill value placed at unmatched positions in `values`.

    Returns:
        An `AsofAlignment` containing matched indices, timestamps, signed
        residuals `dt`, `valid_mask`, and optional aligned `values`.

    Example:
        ```python
        import numpy as np
        from datachain.lib.asof import asof_align

        aligned = asof_align(
            target_ts=np.array([0.0, 0.1, 0.2]),
            source_ts=np.array([0.0, 0.09, 0.25]),
            source_values=np.array([10.0, 20.0, 30.0]),
            direction="backward",
            tolerance=0.05,
        )
        summary = aligned.summary()
        gaps = aligned.gap_windows(min_gap_duration=0.05)
        ```
    """
    target, source = _timestamps(target_ts), _timestamps(source_ts)
    if direction not in ("backward", "forward", "nearest"):
        raise ValueError(f"Unknown direction {direction!r}")
    if tolerance is not None and not _nonnegative(tolerance):
        raise ValueError("tolerance must be finite and non-negative")
    target_ts_array = target.copy()
    indices = np.full(target.size, -1, dtype=np.int64)
    target, source, matched, dt, effective_tol = _prepare_timestamp_pair(
        target, source, tolerance
    )
    if target.size == 0 or source.size == 0:
        valid = np.zeros(target.shape, dtype=bool)
    else:
        if direction != "forward":
            indices = source.searchsorted(target, side="right") - 1
        if direction != "backward":
            forward = source.searchsorted(target)
            if direction == "forward":
                indices = forward
            else:
                closer = (
                    source[forward.clip(max=source.size - 1)] - target
                    < target - source[indices]
                )
                indices = np.where(
                    (indices < 0) | ((forward < source.size) & closer),
                    forward,
                    indices,
                )
        valid = (indices >= 0) & (indices < source.size)
        residual = target[valid] - source[indices[valid]]
        if effective_tol is not None:
            within = np.abs(residual) <= effective_tol
            residual = residual[within]
            valid[valid] = within
        matched[valid] = source[indices[valid]]
        dt[valid] = residual
        indices[~valid] = -1

    aligned = None
    if source_values is not None:
        values = np.asarray(source_values)
        if not values.ndim or len(values) != len(source):
            raise ValueError("source_values must have one entry per source timestamp")
        dtype, fill_value = _fill(values, fill_value)
        aligned = np.full((len(target), *values.shape[1:]), fill_value, dtype=dtype)
        aligned[valid] = values[indices[valid]]
    return AsofAlignment(target_ts_array, indices, matched, dt, valid, aligned)


def asof_drift_summary(alignment: AsofAlignment) -> AsofDriftSummary:
    """Compute residual statistics over matched samples."""
    dt = alignment.dt[alignment.valid_mask]
    count = len(alignment.dt)
    missing = count - len(dt)
    absolute = np.abs(dt)
    return AsofDriftSummary(
        count=count,
        valid_count=len(dt),
        missing_count=missing,
        missing_fraction=missing / count if count else 0.0,
        max_abs_dt=float(absolute.max()) if dt.size else None,
        p95_abs_dt=float(np.percentile(absolute, 95)) if dt.size else None,
        median_abs_dt=float(np.median(absolute)) if dt.size else None,
        mean_dt=float(dt.mean()) if dt.size else None,
    )


def asof_gap_windows(
    target_ts: ArrayLike,
    valid_mask: ArrayLike,
    *,
    min_gap_duration: float = 0.0,
    min_gap_samples: int = 1,
    clock: str = "episode",
    unit: Literal["s", "ns"] | None = None,
    streams: str | Sequence[str] = "asof",
    reason: str = "asof_alignment_gap",
    severity: str = "warn",
    uid: str = "",
    source: str = "",
) -> list[TimeWindow]:
    """Return half-open missing intervals with durations in seconds.

    A trailing gap extends by the median target spacing. On integer nanosecond
    clocks, a half-tick median rounds up to the next nanosecond. A single
    target has zero spacing.

    Parameters:
        target_ts: Sorted target timestamps in the given unit.
        valid_mask: One boolean per target. False marks a missing sample.
        min_gap_duration: Minimum interval duration in seconds, inclusive.
        min_gap_samples: Minimum number of consecutive missing samples, inclusive.
        clock: TimeWindow clock. With `"log_ns"`, or integer inputs on
            `"header_stamp"`, timestamps default to nanoseconds and retain exact
            nanosecond bounds. Other clocks default to seconds unless
            `unit="ns"` is passed.
        unit: Explicit timestamp unit (`"s"` or `"ns"`). Defaults to `"ns"` for
            `clock="log_ns"` and for integer inputs on `clock="header_stamp"`,
            and `"s"` otherwise.
        streams: Stream name or sequence of stream names attached to each window.
        reason: Reason recorded for each gap.
        severity: Severity assigned to each gap.
        uid: Source identifier stored in each window's `uid`.
        source: Source URI stored in each window's `source`.
    """
    if unit not in (None, "s", "ns"):
        raise ValueError(f"Unknown unit {unit!r}; expected 's', 'ns', or None")
    ts = _timestamps(target_ts)
    if clock in NON_NEGATIVE_CLOCKS and ts.size and ts[0] < 0:
        raise ValueError(f"Timestamps must be non-negative for clock={clock!r}")
    valid = np.asarray(valid_mask)
    if valid.shape != ts.shape or (valid.size and valid.dtype.kind != "b"):
        raise ValueError("valid_mask must contain one boolean per target timestamp")
    if (
        not _nonnegative(min_gap_duration)
        or not isinstance(min_gap_samples, (int, np.integer))
        or isinstance(min_gap_samples, bool)
        or min_gap_samples < 1
    ):
        raise ValueError("Invalid gap duration or sample threshold")
    stream_list = [streams] if isinstance(streams, str) else list(streams)
    edges = np.flatnonzero(np.diff(np.r_[True, valid.astype(bool), True]))
    if unit is None:
        is_ns = clock == "log_ns" or (clock == "header_stamp" and ts.dtype.kind in "iu")
    else:
        is_ns = unit == "ns"
    scale = 10**9 if is_ns else 1
    exact_ns = is_ns and ts.dtype.kind in "iu"
    tail_step: int | float = 0
    if ts.size > 1 and not valid[-1]:
        if ts.dtype.kind in "iu":
            steps = np.sort(np.diff(ts.astype(object)))
            pair_sum = steps[len(steps) // 2] + steps[(len(steps) - 1) // 2]
            tail_step = (pair_sum + 1) // 2 if exact_ns else pair_sum / 2
        else:
            tail_step = float(np.median(np.diff(ts)))
    windows = []
    for start, stop in edges.reshape(-1, 2):
        begin = ts[start].item()
        finish = ts[stop].item() if stop < ts.size else ts[-1].item() + tail_step
        duration = (finish - begin) / scale
        count = int(stop - start)
        if count >= min_gap_samples and duration >= min_gap_duration:
            windows.append(
                TimeWindow(
                    uid=uid,
                    source=source,
                    start_s=begin / scale,
                    end_s=finish / scale,
                    start_ns=begin if exact_ns else None,
                    end_ns=finish if exact_ns else None,
                    clock=clock,
                    streams=stream_list,
                    severity=severity,
                    reason=reason,
                    measurements_json=json.dumps(
                        {
                            "missing_samples": count,
                            "start_index": int(start),
                            "end_index": int(stop - 1),
                            "duration_s": duration,
                        }
                    ),
                )
            )
    return windows
