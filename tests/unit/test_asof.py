import numpy as np
import pytest

import datachain as dc
from datachain.lib.asof import (
    AsofAlignment,
    AsofDriftSummary,
    asof_align,
    asof_drift_summary,
    asof_gap_windows,
)


def test_asof_symbols_not_in_top_level_datachain():
    for name in (
        "asof_align",
        "asof_drift_summary",
        "asof_gap_windows",
        "AsofAlignment",
        "AsofDriftSummary",
    ):
        assert name not in dc.__all__
        assert not hasattr(dc, name)
    assert callable(asof_drift_summary)
    assert isinstance(asof_align([0.0], [0.0]), AsofAlignment)


def test_multirate_causal_alignment_and_drift():
    camera = np.arange(300) / 30
    joints = np.arange(2000) / 200 * 1.0001
    values = np.arange(len(joints) * 7, dtype=np.float32).reshape(-1, 7)
    result = asof_align(camera, joints, values)
    expected = np.array([np.flatnonzero(joints <= t)[-1] for t in camera])
    np.testing.assert_array_equal(result.indices, expected)
    np.testing.assert_array_equal(result.values, values[expected])
    assert result.values.dtype == values.dtype
    residual = camera - joints[expected]
    assert (result.dt >= 0).all()
    np.testing.assert_array_equal(result.dt, residual)
    summary = result.summary()
    assert summary.count == summary.valid_count == len(camera)
    assert summary.missing_fraction == summary.missing_count == 0
    assert summary.max_abs_dt == residual.max()
    assert summary.p95_abs_dt == np.percentile(residual, 95)
    assert summary.median_abs_dt == np.median(residual)
    assert summary.mean_dt == residual.mean()


@pytest.mark.parametrize(
    ("direction", "expected"),
    [
        ("backward", [-1, 1, 1, 2, 2]),
        ("forward", [0, 0, 2, 2, -1]),
        ("nearest", [0, 1, 1, 2, 2]),
    ],
)
def test_duplicates_and_ties(direction, expected):
    result = asof_align([-1, 0, 1, 2, 3], [0, 0, 2], direction=direction)
    np.testing.assert_array_equal(result.indices, expected)
    assert result.values is None
    if direction == "forward":
        assert (result.dt[result.valid_mask] <= 0).all()


@pytest.mark.parametrize(("fill", "dtype"), [(np.nan, np.float64), (-1, np.int64)])
def test_gap_windows_and_fill(fill, dtype):
    times = np.arange(9)
    result = asof_align(
        times, [1, 7], np.ones((2, 3), dtype=np.int64), tolerance=1, fill_value=fill
    )
    np.testing.assert_array_equal(result.indices, [-1, 0, 0, -1, -1, -1, -1, 1, 1])
    missing = result.indices == -1
    np.testing.assert_array_equal(result.valid_mask, ~missing)
    assert result.dt.dtype == np.int64 and result.matched_ts.dtype == np.int64
    assert (result.dt[missing] == 0).all() and (result.matched_ts[missing] == 0).all()
    float_result = asof_align(times.astype(float), [1.0, 7.0], tolerance=1.0)
    assert (
        np.isnan(float_result.dt[missing]).all()
        and np.isnan(float_result.matched_ts[missing]).all()
    )
    np.testing.assert_equal(result.values[missing], fill)
    assert result.values.dtype == dtype
    assert result.summary().missing_fraction == 5 / 9
    ep_file = dc.File(path="episode.mcap")
    [gap] = result.gap_windows(
        min_gap_duration=3, min_gap_samples=4, uid="u", file=ep_file
    )
    assert (gap.uid, gap.file, gap.start_s, gap.end_s) == ("u", ep_file, 3, 7)
    assert gap.measurements == {
        "missing_samples": 4,
        "start_index": 3,
        "end_index": 6,
        "duration_s": 4,
    }
    assert not result.gap_windows(min_gap_duration=5)
    assert not result.gap_windows(min_gap_samples=5)


@pytest.mark.parametrize("target", [[], [1, 2]])
def test_empty(target):
    result = asof_align(target, [], np.empty((0, 3), dtype=bool))
    assert result.values.shape == (len(target), 3)
    assert result.values.dtype == np.float64
    assert not result.valid_mask.any()
    assert result.summary() == AsofDriftSummary(
        count=len(target),
        valid_count=0,
        missing_count=len(target),
        missing_fraction=float(bool(target)),
        max_abs_dt=None,
        p95_abs_dt=None,
        median_abs_dt=None,
        mean_dt=None,
    )


@pytest.mark.parametrize(
    "bad",
    [
        [np.nan],
        [np.inf],
        [0, -1],
        [[1]],
        [False],
        ["1"],
        [np.datetime64("today")],
        [np.timedelta64(1, "s")],
    ],
)
@pytest.mark.parametrize("key", ["target_ts", "source_ts"])
def test_invalid_timestamps(bad, key):
    args = {"target_ts": [1], "source_ts": [1], key: bad}
    with pytest.raises(ValueError):
        asof_align(**args)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"direction": "last"},
        {"source_values": 0},
        {"source_values": []},
        *[{"tolerance": t} for t in (-1, np.nan, np.inf, True)],
    ],
)
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        asof_align([1], [1], **kwargs)


@pytest.mark.parametrize(
    ("values", "fill", "dtype"),
    [
        (np.array([True]), False, bool),
        (np.array([True]), np.nan, np.float64),
        (np.array([1], dtype=np.float32), np.nan, np.float32),
        (np.array([1], dtype=np.uint8), 0.0, np.uint8),
    ],
)
def test_fill_dtype(values, fill, dtype):
    result = asof_align([0, 1], [1], values, fill_value=fill)
    assert result.values.dtype == dtype
    np.testing.assert_equal(result.values[0], fill)
    assert result.values[1] == values[0]
    assert asof_align([1], [1], values, fill_value=fill).values.dtype == dtype


@pytest.mark.parametrize(
    ("direction", "expected"),
    [("backward", [-1, 0]), ("forward", [0, -1]), ("nearest", [0, 0])],
)
def test_epoch_nanosecond_precision(direction, expected):
    base = 1_700_000_000_000_000_000
    source = np.array([base + 100], dtype=np.uint64)
    target = [base + 1, base + 199]
    result = asof_align(target, source, direction=direction, tolerance=99)
    np.testing.assert_array_equal(result.indices, expected)
    np.testing.assert_array_equal(
        result.dt[result.valid_mask], np.array([-99, 99])[result.valid_mask]
    )
    assert result.dt.dtype == np.int64
    assert result.matched_ts.dtype == np.int64
    assert (result.matched_ts[result.valid_mask] == base + 100).all()
    assert not asof_align(
        target, source, direction=direction, tolerance=98
    ).valid_mask.any()
    with pytest.raises(ValueError, match="non-decreasing"):
        asof_align(target[::-1], source)
    with pytest.raises(ValueError, match="precision"):
        asof_align(target, [float(base)])


def test_int64_epoch_ns_exact_1ns_precision():
    t0 = 1_700_000_000_000_000_000
    t1 = 1_700_000_000_000_000_001
    result = asof_align(
        np.array([t1], dtype=np.int64),
        np.array([t0], dtype=np.int64),
    )
    assert result.dt.dtype == np.int64
    assert result.matched_ts.dtype == np.int64
    assert result.indices.tolist() == [0]
    assert result.valid_mask.tolist() == [True]
    assert int(result.dt[0]) == 1
    assert int(result.matched_ts[0]) == t0
    assert int(result.matched_ts[0] + result.dt[0]) == t1

    exact = asof_align(
        np.array([t1], dtype=np.int64),
        np.array([t0, t1], dtype=np.int64),
    )
    assert exact.indices.tolist() == [1]
    assert int(exact.matched_ts[0]) == t1
    assert int(exact.dt[0]) == 0


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_large_value_fill(dtype):
    values = np.array([2**62 + 1], dtype=dtype)
    with pytest.raises(ValueError, match="integer fill_value"):
        asof_align([0], [0], values)
    aligned = asof_align([-1, 0], [0], values, fill_value=0).values
    assert aligned.dtype == dtype
    assert aligned.tolist() == [0, 2**62 + 1]


@pytest.mark.parametrize("dtype", ["datetime64[ns]", "timedelta64[s]"])
def test_nat_fill(dtype):
    values = np.array([1], dtype=dtype)
    result = asof_align([0, 1], [1], values)
    assert result.values.dtype == values.dtype
    assert np.isnat(result.values[0])
    assert result.values[1] == values[0]


def test_structured_fill():
    with pytest.raises(ValueError, match="Incompatible fill"):
        asof_align([0], [1], np.array([(1,)], dtype=[("a", int)]))


def test_exact_nanosecond_gap_windows():
    base = 1_700_000_000_000_000_001
    times = np.arange(base, base + 40, 10)
    result = asof_align(times, times[[0, 2]], tolerance=0)
    gaps = result.gap_windows(clock="log_ns", min_gap_duration=1e-8)
    assert [(g.start_ns, g.end_ns) for g in gaps] == [
        (base + 10, base + 20),
        (base + 30, base + 40),
    ]
    for gap in gaps:
        assert gap.start_s == gap.start_ns / 1e9
        assert gap.end_s == gap.end_ns / 1e9
    with pytest.raises(ValueError, match="non-negative"):
        asof_gap_windows([-1], [True])


def test_signed_unsigned_extreme_nearest_and_tolerance():
    target = np.array([0, 2**64 - 1], dtype=np.uint64)
    source = np.array([-(2**63), 2**63 - 1], dtype=np.int64)
    result = asof_align(target, source, direction="nearest", tolerance=2**63 - 1)
    assert result.indices.tolist() == [1, -1]
    assert result.dt[0] == -(2**63 - 1)
    assert result.matched_ts[0] == 2**63 - 1


def test_unsigned_values_with_negative_integer_fill():
    values = np.array([2**64 - 1], dtype=np.uint64)
    result = asof_align([0, 1], [1], values, fill_value=-1)
    assert result.values.tolist() == [-1, 2**64 - 1]
    assert result.values.dtype == object


@pytest.mark.parametrize("dtype", [np.bool_, np.int64, np.uint8, np.float32])
@pytest.mark.parametrize("fill", ["bad", b"bad"])
def test_numeric_values_reject_text_fill(dtype, fill):
    with pytest.raises(ValueError, match="Incompatible fill_value"):
        asof_align([0], [0], np.array([1], dtype=dtype), fill_value=fill)


def test_nearest_uint64_above_int64_range():
    base = 2**63 + 1
    target = np.array([base + 2, base + 3], dtype=np.uint64)
    source = np.array([base, base + 4], dtype=np.uint64)
    aligned = asof_align(target, source, direction="nearest")
    np.testing.assert_array_equal(aligned.indices, [0, 1])
    np.testing.assert_array_equal(aligned.dt, [2, -1])


def test_empty_source_with_epoch_ns_target():
    base = 1_700_000_000_000_000_001
    aligned = asof_align([base, base + 1_000_000_000], [])
    assert aligned.target_ts.dtype == np.int64
    assert aligned.valid_mask.tolist() == [False, False]
    assert aligned.indices.tolist() == [-1, -1]
    ep_file = dc.File(path="bag.mcap")
    [gap] = aligned.gap_windows(clock="log_ns", uid="u", file=ep_file, streams=["/cam"])
    assert gap.uid == "u"
    assert gap.file == ep_file
    assert gap.streams == ["/cam"]
    assert gap.start_ns == base
    assert gap.end_ns == base + 2_000_000_000
    assert gap.duration_s == pytest.approx(2.0)


def test_header_stamp_ns_and_explicit_unit():
    base = 1_700_000_000_000_000_000
    header_ns = np.array([base, base + 1_000_000_000, base + 2_000_000_000])
    [gap] = asof_gap_windows(header_ns, [True, False, True], clock="header_stamp")
    assert gap.start_ns == base + 1_000_000_000
    assert gap.end_ns == base + 2_000_000_000
    assert gap.duration_s == pytest.approx(1.0)
    assert gap.start_s == pytest.approx((base + 1_000_000_000) / 1e9)

    [ep_gap] = asof_gap_windows(
        header_ns, [True, False, True], clock="episode", unit="ns"
    )
    assert ep_gap.duration_s == pytest.approx(1.0)
    assert ep_gap.start_ns == base + 1_000_000_000

    [sec_gap] = asof_gap_windows(
        [10, 11, 12], [True, False, True], clock="header_stamp", unit="s"
    )
    assert sec_gap.duration_s == pytest.approx(1.0)
    assert sec_gap.start_ns is None

    with pytest.raises(ValueError, match="Unknown unit"):
        asof_gap_windows([1, 2], [True, False], unit="ms")


def test_asof_drift_summary_is_datamodel(test_session):
    assert issubclass(AsofDriftSummary, dc.DataModel)
    chain = dc.read_values(x=[1], session=test_session).map(
        drift=lambda x: asof_align([0.0, 0.1], [0.0, 0.09]).summary(),
        output={"drift": AsofDriftSummary},
    )
    [summary] = chain.to_values("drift")
    assert isinstance(summary, AsofDriftSummary)
    assert summary.count == 2
    assert summary.valid_count == 2
    assert summary.missing_count == 0


def test_mixed_float32_float64_causality_preserved():
    res = asof_align(
        np.array([1700000000], dtype=np.float32),
        np.array([1700000030], dtype=np.float64),
        direction="backward",
        tolerance=0,
    )
    assert res.valid_mask.tolist() == [False]
    assert res.indices.tolist() == [-1]


@pytest.mark.parametrize("direction", ["backward", "forward", "nearest"])
def test_mixed_float32_float64_30hz_grid(direction):
    t64 = np.arange(300, dtype=np.float64) / 30.0
    t32 = t64.astype(np.float32)
    expected = np.arange(300, dtype=np.int64)

    for target, source in [(t32, t64), (t64, t32)]:
        res = asof_align(target, source, direction=direction, tolerance=1e-5)
        if direction == "nearest":
            np.testing.assert_array_equal(res.indices, expected)
            assert res.valid_mask.all()
            assert (np.abs(res.dt) <= 1e-5).all()
        elif direction == "backward":
            assert (res.dt[res.valid_mask] >= 0).all()
            assert (np.abs(res.dt[res.valid_mask]) <= 1e-5).all()
        else:
            assert (res.dt[res.valid_mask] <= 0).all()
            assert (np.abs(res.dt[res.valid_mask]) <= 1e-5).all()


def test_mixed_python_sequence_with_large_int_rejected_before_coercion():
    t = 1_700_000_000_000_000_000
    with pytest.raises(ValueError, match="float64 precision"):
        asof_align([0.0, t], [0.0, t + 1], tolerance=0)
    with pytest.raises(ValueError, match="float64 precision"):
        asof_align((0.0, t), [0.0, 1.0], tolerance=0)
    with pytest.raises(ValueError, match="float64 precision"):
        asof_align([0.0, 1.0], [0.0, np.uint64(2**53 + 1)], tolerance=0)
    with pytest.raises(ValueError, match="float64 precision"):
        asof_align([-(2**53 + 1), 0.0], [0.0], tolerance=0)
    with pytest.raises(ValueError, match="float64 precision"):
        asof_gap_windows([0.0, t], [True, False])

    # Homogeneous int64 arrays still preserve exact nanosecond causality
    res = asof_align(
        np.array([0, t], dtype=np.int64),
        np.array([0, t + 1], dtype=np.int64),
        tolerance=0,
    )
    assert res.indices.tolist() == [0, -1]
