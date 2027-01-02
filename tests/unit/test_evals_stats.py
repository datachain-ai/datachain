"""Unit tests for evals.compare(), evals.diff(), and evals.validate()."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pytest
from pydantic import Field
from sqlalchemy.dialects import sqlite as sa_sqlite

import datachain as dc
from datachain import C, DataModel, evals, func
from datachain.checks import Check
from datachain.evals import Score
from datachain.evals.resampling import adjust_pvalues, mcnemar_exact_p
from datachain.evals.sql import arm_sort_key
from datachain.lib.model_store import ModelStore


class Meta(DataModel):
    task: str


class Box(DataModel):
    cfg: dict[str, int]


def _cmp(chain, *cols, **kw):
    return {r[0]: r[1:] for r in evals.compare(chain, **kw).to_list("group", *cols)}


# ---------------------------------------------------------------------------
# Lazy import & exports
# ---------------------------------------------------------------------------


def test_lazy_numpy_import():
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    code = (
        "import sys, datachain.evals as e; "
        "assert 'numpy' not in sys.modules; "
        "assert hasattr(e, 'compare') and hasattr(e, 'diff'); "
        "assert hasattr(e, 'validate') and hasattr(e, 'pass_at_k'); "
        "assert hasattr(e, 'pass_hat_k')"
    )
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": src_dir},
    )
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# evals.compare()
# ---------------------------------------------------------------------------


def test_compare_unpaired_score_errors_and_abstains(test_session):
    chain = dc.read_values(
        arm=["v1", "v1", "v1", "v1", "v2", "v2", "v2", "v2"],
        grade=[
            Score(value=1.0, status="ok"),
            Score(value=0.0, status="ok"),
            Score(status="abstain", reason="unclear"),
            Score(status="error", reason="timeout"),
            Score(value=1.0, status="ok"),
            Score(value=1.0, status="ok"),
            Score(value=1.0, status="ok"),
            Score(value=0.0, status="ok"),
        ],
        session=test_session,
    )
    rows = _cmp(
        chain,
        "n",
        "mean",
        "delta",
        "n_error",
        "n_unscored",
        "n_unpaired",
        "n_matched",
        by="arm",
        metric="grade",
        baseline="v1",
        resamples=200,
        seed=0,
    )
    assert rows["v1"] == (2, pytest.approx(0.5), 0.0, 1, 1, 0, None)
    assert rows["v2"] == (4, pytest.approx(0.75), pytest.approx(0.25), 0, 0, 0, None)

    rows_fail = _cmp(
        chain,
        "n",
        "mean",
        "n_error",
        "n_unscored",
        by="arm",
        metric="grade",
        errors="as_failure",
        resamples=0,
    )
    assert rows_fail["v1"] == (3, pytest.approx(1.0 / 3.0), 1, 1)
    assert rows_fail["v2"] == (4, pytest.approx(0.75), 0, 0)

    # A 100%-broken-judge arm still reports n_error=N under errors="as_failure"
    broken = dc.read_values(
        arm=["good", "good", "good", "broken", "broken", "broken"],
        grade=[
            Score(value=1.0, status="ok"),
            Score(value=1.0, status="ok"),
            Score(value=0.0, status="ok"),
            Score(status="error", reason="api_down"),
            Score(status="error", reason="api_down"),
            Score(status="error", reason="api_down"),
        ],
        session=test_session,
    )
    rows_broken = _cmp(
        broken,
        "n",
        "mean",
        "n_error",
        "n_unscored",
        by="arm",
        metric="grade",
        errors="as_failure",
        resamples=0,
    )
    assert rows_broken["good"] == (3, pytest.approx(2.0 / 3.0), 0, 0)
    assert rows_broken["broken"] == (3, pytest.approx(0.0), 3, 0)


def test_compare_paired_half_scored_shared_keys(test_session):
    # t1: both scored; t2: baseline ok / cand error (half-scored);
    # t3: baseline abstain / cand ok (half-scored);
    # t4: both abstain; t5: baseline-only.
    chain = dc.read_values(
        arm=["v1"] * 5 + ["v2"] * 4,
        task=["t1", "t2", "t3", "t4", "t5", "t1", "t2", "t3", "t4"],
        grade=[
            Score(value=1.0),
            Score(value=1.0),
            Score(status="abstain", reason="blurry"),
            Score(status="abstain", reason="blurry"),
            Score(value=1.0),
            Score(value=0.0),
            Score(status="error", reason="timeout"),
            Score(value=1.0),
            Score(status="abstain", reason="blurry"),
        ],
        session=test_session,
    )
    rows = _cmp(
        chain,
        "n",
        "n_error",
        "n_unscored",
        "n_matched",
        "n_unpaired",
        "delta",
        by="arm",
        metric="grade",
        baseline="v1",
        on="task",
        resamples=0,
    )
    assert rows["v1"] == (3, 0, 2, None, 0, 0.0)
    # Half-scored t2 and t3 + baseline-only t5 => n_unpaired == 3
    assert rows["v2"] == (2, 1, 1, 1, 3, pytest.approx(-1.0))

    rows_fail = _cmp(
        chain,
        "n",
        "n_error",
        "n_unscored",
        "n_matched",
        "n_unpaired",
        "delta",
        by="arm",
        metric="grade",
        baseline="v1",
        on="task",
        errors="as_failure",
        resamples=0,
    )
    # With errors="as_failure", t2 scores 0.0 and pairs with baseline (n_matched=2)
    # while still reporting n_error=1 so judge failures remain visible.
    assert rows_fail["v2"] == (3, 1, 1, 2, 2, pytest.approx(-1.0))


def test_compare_paired_binary_mcnemar_and_corrections(test_session):
    tasks = [f"t{i}" for i in range(12)]
    chain = dc.read_values(
        arm=["v1"] * 12 + ["v2"] * 12 + ["v3"] * 12,
        task=tasks * 3,
        ok=([True] * 2 + [False] * 10)
        + ([True] * 10 + [False] * 2)
        + ([True] * 3 + [False] * 9),
        session=test_session,
    )
    res = evals.compare(
        chain,
        by="arm",
        metric="ok",
        baseline="v1",
        on="task",
        correction="holm",
        resamples=200,
        seed=42,
    ).to_records()
    assert [r["group"] for r in res] == ["v1", "v2", "v3"]
    by_g = {r["group"]: r for r in res}
    assert by_g["v1"]["delta"] == 0.0
    assert by_g["v1"]["p_value"] is None and by_g["v1"]["p_adj"] is None
    assert by_g["v2"]["delta"] == pytest.approx(8.0 / 12.0)
    # 8 discordant pairs all favoring v2 -> exact two-sided McNemar p = 2 / 256
    assert by_g["v2"]["p_value"] == pytest.approx(2.0 / 256.0)
    assert by_g["v2"]["p_adj"] == pytest.approx(4.0 / 256.0)
    assert by_g["v2"]["n_matched"] == 12 and by_g["v2"]["n_unpaired"] == 0
    assert (
        by_g["v2"]["delta_ci_low"] <= by_g["v2"]["delta"] <= by_g["v2"]["delta_ci_high"]
    )
    assert by_g["v3"]["p_adj"] >= by_g["v3"]["p_value"]

    for method, factor in (("bonferroni", 2.0), ("none", 1.0)):
        adj = _cmp(
            chain,
            "p_value",
            "p_adj",
            by="arm",
            metric="ok",
            baseline="v1",
            on="task",
            correction=method,
            resamples=0,
        )
        assert adj["v2"][1] == pytest.approx(min(1.0, adj["v2"][0] * factor))


def test_compare_paired_continuous_sign_flip_and_threshold(test_session):
    # n_nz = 6 (<= 12) -> exact sign-flip even with resamples=0
    chain_s = dc.read_values(
        arm=["a"] * 6 + ["b"] * 6,
        task=[f"t{i}" for i in range(6)] * 2,
        score=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        session=test_session,
    )
    rows_s = _cmp(
        chain_s,
        "delta",
        "p_value",
        "ci_low",
        by="arm",
        metric="score",
        baseline="a",
        on="task",
        resamples=0,
    )
    assert rows_s["b"] == (pytest.approx(1.0), pytest.approx(2.0 / 64.0), None)

    # n_nz = 16 (> 12) -> Monte Carlo sign-flip + threshold
    chain_l = dc.read_values(
        arm=["a"] * 16 + ["b"] * 16,
        task=[f"t{i}" for i in range(16)] * 2,
        score=[0.2] * 16 + [0.8] * 16,
        session=test_session,
    )
    rows_l = _cmp(
        chain_l,
        "delta",
        "p_value",
        by="arm",
        metric="score",
        baseline="a",
        on="task",
        resamples=500,
        seed=7,
    )
    assert rows_l["b"][0] == pytest.approx(0.6)
    assert rows_l["b"][1] < 0.01

    rows_thr = _cmp(
        chain_l,
        "mean",
        "delta",
        by="arm",
        metric="score",
        baseline="a",
        on="task",
        threshold=0.5,
        resamples=0,
    )
    assert rows_thr["a"][0] == pytest.approx(0.0)
    assert rows_thr["b"] == (pytest.approx(1.0), pytest.approx(1.0))


def test_compare_seed_reproducibility_shift_invariance_and_numeric_sort(test_session):
    # Reversed row order produces identical bootstrap CIs and permutation p-values
    arms = ["a"] * 6 + ["b"] * 6
    vals = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
    c1 = dc.read_values(arm=arms, val=vals, session=test_session)
    c2 = dc.read_values(
        arm=list(reversed(arms)), val=list(reversed(vals)), session=test_session
    )
    r1 = _cmp(
        c1,
        "ci_low",
        "ci_high",
        "delta_ci_low",
        "delta_ci_high",
        "p_value",
        by="arm",
        metric="val",
        baseline="a",
        resamples=500,
        seed=123,
    )
    r2 = _cmp(
        c2,
        "ci_low",
        "ci_high",
        "delta_ci_low",
        "delta_ci_high",
        "p_value",
        by="arm",
        metric="val",
        baseline="a",
        resamples=500,
        seed=123,
    )
    assert r1 == r2

    # Shift-invariance of unpaired permutation p-value (+1e12 must not collapse to 1.0)
    c_base = dc.read_values(
        arm=["a"] * 4 + ["b"] * 4, val=[0.0] * 4 + [1.0] * 4, session=test_session
    )
    c_shift = dc.read_values(
        arm=["a"] * 4 + ["b"] * 4,
        val=[1e12] * 4 + [1e12 + 1.0] * 4,
        session=test_session,
    )
    p_base = _cmp(
        c_base, "p_value", by="arm", metric="val", baseline="a", resamples=500, seed=0
    )["b"][0]
    p_shift = _cmp(
        c_shift, "p_value", by="arm", metric="val", baseline="a", resamples=500, seed=0
    )["b"][0]
    assert p_base < 0.05
    assert p_shift == pytest.approx(p_base)

    # Numeric arms sort numerically (1, 2, 10), not lexicographically (1, 10, 2)
    c_num = dc.read_values(
        arm=[10, 1, 2, None], val=[1.0, 2.0, 3.0, 4.0], session=test_session
    )
    groups = evals.compare(c_num, by="arm", metric="val", resamples=0).to_values(
        "group"
    )
    assert list(groups) == [1, 2, 10, None]


def test_compare_edge_cases_types_duplicates_and_udf(test_session):
    # Empty chain preserves schema
    empty = dc.read_values(arm=["a"], score=[1.0], session=test_session).filter(
        C("arm") == "nope"
    )
    assert (
        evals.compare(empty, by="arm", metric="score", baseline="a").to_list(
            "group", "n"
        )
        == []
    )

    # Invalid keys (None, "") counted in n_unpaired + unmatched keys
    chain_inv = dc.read_values(
        arm=["a", "a", "a", "b", "b"],
        task=["t1", None, "t_only_a", "t1", ""],
        score=[1.0, 1.0, 0.0, 0.0, 1.0],
        session=test_session,
    )
    inv_rows = _cmp(
        chain_inv,
        "n",
        "n_matched",
        "n_unpaired",
        "delta",
        by="arm",
        metric="score",
        baseline="a",
        on="task",
        resamples=0,
    )
    assert inv_rows["a"] == (2, None, 1, 0.0)
    assert inv_rows["b"] == (1, 1, 3, pytest.approx(-1.0))

    # Duplicate key raises ValueError
    dup = dc.read_values(
        arm=["a", "a"], task=["t1", "t1"], score=[0.0, 1.0], session=test_session
    )
    with pytest.raises(ValueError, match="duplicate key"):
        evals.compare(dup, by="arm", metric="score", on="task", resamples=0)

    # Datetime arms + dot-path key + Check metric + non-finite float scores
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    t1 = datetime(2026, 1, 2, tzinfo=UTC)
    chain_dt = dc.read_values(
        ts=[t0, t0, t1, t1],
        meta=[Meta(task="a"), Meta(task="b"), Meta(task="a"), Meta(task="b")],
        chk=[
            Check(status="pass"),
            Check(status="fail", rules=["aws"]),
            Check(status="pass"),
            Check(status="pass"),
        ],
        session=test_session,
    )
    dt_rows = _cmp(
        chain_dt,
        "n",
        "mean",
        "delta",
        by="ts",
        metric="chk",
        baseline=t0,
        on="meta.task",
        resamples=0,
    )
    assert dt_rows[t0] == (2, pytest.approx(0.5), 0.0)
    assert dt_rows[t1] == (2, pytest.approx(1.0), pytest.approx(0.5))

    chain_nan = dc.read_values(
        arm=["a", "a", "b", "b"],
        val=[1.0, float("nan"), float("inf"), 2.0],
        session=test_session,
    )
    assert _cmp(
        chain_nan, "n", "mean", "n_unscored", by="arm", metric="val", resamples=0
    ) == {"a": (1, pytest.approx(1.0), 1), "b": (1, pytest.approx(2.0), 1)}

    # UDF runs once via snapshot_cols + random filter produces consistent snapshot
    calls = 0

    def score_fn(x: int) -> float:
        nonlocal calls
        calls += 1
        return float(x)

    chain_udf = (
        dc.read_values(arm=["a", "a", "b", "b"], x=[1, 2, 3, 4], session=test_session)
        .filter(func.random.rand() != 0)
        .map(s=score_fn)
    )
    udf_rows = _cmp(chain_udf, "mean", by="arm", metric="s", baseline="a", resamples=0)
    assert udf_rows == {"a": (pytest.approx(1.5),), "b": (pytest.approx(3.5),)}
    assert calls == 4


@pytest.mark.parametrize(
    ("kwargs", "exc", "match"),
    [
        ({"ci": 1.0}, ValueError, "ci must be"),
        ({"correction": "bogus"}, ValueError, "correction"),
        ({"resamples": -1}, ValueError, "resamples"),
        ({"seed": True}, TypeError, "seed"),
        ({"errors": "bad"}, ValueError, "errors"),
        ({"threshold": float("nan")}, ValueError, "threshold"),
        ({"baseline": float("nan")}, ValueError, "baseline must be finite"),
        ({"baseline": float("inf")}, ValueError, "baseline must be finite"),
        ({"baseline": "missing"}, ValueError, "not found"),
        ({"metric": "text"}, TypeError, "metric column"),
        ({"metric": "ok", "threshold": 0.5}, ValueError, "threshold="),
        ({"metric": "chk", "threshold": 0.5}, ValueError, "threshold="),
        ({"on": "meta"}, TypeError, "must be a scalar"),
        ({"on": "box.cfg"}, TypeError, "must be a scalar"),
        ({"on": "sys.id"}, TypeError, "system column"),
    ],
)
def test_compare_validation_errors(test_session, kwargs, exc, match):
    chain = dc.read_values(
        arm=["a", "b"],
        task=["t1", "t1"],
        score=[1.0, 0.5],
        ok=[True, False],
        chk=[Check(status="pass"), Check(status="fail", rules=["aws"])],
        text=["hi", "yo"],
        meta=[Meta(task="t1"), Meta(task="t1")],
        box=[Box(cfg={"a": 1}), Box(cfg={"a": 1})],
        session=test_session,
    )
    call_kw = {"by": "arm", "metric": "score", **kwargs}
    with pytest.raises(exc, match=match):
        evals.compare(chain, **call_kw)


# ---------------------------------------------------------------------------
# evals.diff()
# ---------------------------------------------------------------------------


def test_diff_statuses_changes_reasons_and_dot_paths(test_session):
    chain = dc.read_values(
        arm=["v1", "v1", "v1", "v1", "v1", "v2", "v2", "v2", "v2", "v2"],
        task=["t1", "t2", "t3", "t_base", None, "t1", "t2", "t3", "t_cand", ""],
        grade=[
            Score(value=1.0, status="ok", reason="good"),
            Score(value=0.0, status="ok", reason="wrong"),
            Score(value=0.5, status="ok", reason="ok"),
            Score(value=1.0, status="ok", reason="only_b"),
            Score(value=1.0, status="ok", reason="null_k"),
            Score(value=0.0, status="ok", reason="broke"),
            Score(value=1.0, status="ok", reason="fixed"),
            Score(value=0.5, status="ok", reason="same"),
            Score(status="error", reason="rate_limit"),
            Score(value=0.0, status="ok", reason="empty_k"),
        ],
        session=test_session,
    )
    recs = evals.diff(
        chain, by="arm", baseline="v1", candidate="v2", metric="grade", on="task"
    ).to_records()
    by_t = {r["task"]: r for r in recs}
    # Invalid keys (None, "") are filtered out cleanly
    assert set(by_t) == {"t1", "t2", "t3", "t_base", "t_cand"}
    assert by_t["t1"] == {
        "task": "t1",
        "pairing": "matched",
        "change": "regressed",
        "baseline_value": 1.0,
        "candidate_value": 0.0,
        "delta": -1.0,
        "baseline_status": "ok",
        "candidate_status": "ok",
        "baseline_reason": "good",
        "candidate_reason": "broke",
    }
    assert by_t["t2"]["change"] == "improved" and by_t["t2"]["delta"] == 1.0
    assert by_t["t3"]["change"] == "same" and by_t["t3"]["delta"] == 0.0
    assert by_t["t_base"]["pairing"] == "baseline_only"
    assert by_t["t_cand"]["pairing"] == "candidate_only"
    assert by_t["t_cand"]["candidate_status"] == "error"
    assert by_t["t_cand"]["candidate_reason"] == "rate_limit"

    # Documented workflow: .filter(...).order_by("delta").limit(1) returns worst delta
    worst_chain = dc.read_values(
        arm=["v1", "v1", "v2", "v2"],
        task=["a", "b", "a", "b"],
        val=[10.0, 10.0, 9.0, 6.0],
        session=test_session,
    )
    top1 = (
        evals.diff(
            worst_chain,
            by="arm",
            baseline="v1",
            candidate="v2",
            metric="val",
            on="task",
        )
        .filter(C("change") == "regressed")
        .order_by("delta")
        .limit(1)
        .to_list("task", "delta")
    )
    assert top1 == [("b", -4.0)]


def test_diff_check_partial_error_optional_model_and_errors(test_session, monkeypatch):
    monkeypatch.setattr(
        ModelStore, "store", {k: dict(v) for k, v in ModelStore.store.items()}
    )

    class OptWrap(DataModel):
        tag: Literal["a", "b"]

    chain = dc.read_values(
        arm=["v1", "v1", "v2", "v2"],
        wrap=[OptWrap(tag="a"), None, OptWrap(tag="a"), OptWrap(tag="b")],
        chk=[
            Check(status="pass"),
            Check(status="pass"),
            # Confirmed failure + partial read error stays finite 0.0 with rules
            Check(status="fail", rules=["aws", "gh"], error="read_error: OSError"),
            Check(status="error", error="read_failed"),
        ],
        session=test_session,
    )
    rows = (
        evals.diff(
            chain, by="arm", baseline="v1", candidate="v2", metric="chk", on="wrap.tag"
        )
        .order_by("wrap_tag")
        .to_records()
    )
    assert rows == [
        {
            "wrap_tag": "a",
            "pairing": "matched",
            "change": "regressed",
            "baseline_value": 1.0,
            "candidate_value": 0.0,
            "delta": -1.0,
            "baseline_status": "ok",
            "candidate_status": "ok",
            "baseline_reason": None,
            "candidate_reason": "aws, gh",
        },
        {
            "wrap_tag": "b",
            "pairing": "candidate_only",
            "change": None,
            "baseline_value": None,
            "candidate_value": None,
            "delta": None,
            "baseline_status": None,
            "candidate_status": "error",
            "baseline_reason": None,
            "candidate_reason": "read_failed",
        },
    ]

    # Duplicate key, same arms, non-finite arms, and colliding output column raise
    dup = dc.read_values(
        arm=["a", "a", "b"],
        task=["t1", "t1", "t1"],
        sub=[1, 1, 1],
        s=[1.0, 0.0, 1.0],
        session=test_session,
    )
    with pytest.raises(ValueError, match="duplicate key 't1' in arm 'a'"):
        evals.diff(dup, by="arm", baseline="a", candidate="b", metric="s", on="task")
    with pytest.raises(ValueError, match=r"duplicate key \('t1', 1\) in arm 'a'"):
        evals.diff(
            dup, by="arm", baseline="a", candidate="b", metric="s", on=["task", "sub"]
        )
    with pytest.raises(ValueError, match="different arms"):
        evals.diff(dup, by="arm", baseline="a", candidate="a", metric="s", on="task")
    with pytest.raises(ValueError, match="baseline must be finite"):
        evals.diff(
            dup, by="arm", baseline=float("nan"), candidate="b", metric="s", on="task"
        )
    with pytest.raises(ValueError, match="candidate must be finite"):
        evals.diff(
            dup, by="arm", baseline="a", candidate=float("-inf"), metric="s", on="task"
        )
    colliding = dc.read_values(
        arm=["a", "b"],
        pairing=["x", "x"],
        status=["y", "y"],
        s=[1.0, 1.0],
        session=test_session,
    )
    with pytest.raises(ValueError, match="collide"):
        evals.diff(
            colliding, by="arm", baseline="a", candidate="b", metric="s", on="pairing"
        )
    # on="status" no longer collides and C.pairing avoids ColumnOperators.match
    diff_status = evals.diff(
        colliding, by="arm", baseline="a", candidate="b", metric="s", on="status"
    )
    assert diff_status.filter(C.pairing == "matched").to_list("status", "pairing") == [
        ("y", "matched")
    ]

    # Versioned reconstructed Check with empty error string resolves status="error"
    class RebuiltCheck(DataModel):
        status: str = "pass"
        rules: list[str] = Field(default_factory=list)
        details: list[str] = Field(default_factory=list)
        error: str | None = None

    RebuiltCheck._modelstore_base_name = "Check"  # type: ignore[attr-defined]
    RebuiltCheck._modelstore_module = Check.__module__  # type: ignore[attr-defined]

    empty_err = dc.read_values(
        arm=["a", "b"],
        task=["t1", "t1"],
        chk=[
            RebuiltCheck(status="pass"),
            RebuiltCheck(status="error", error=""),
        ],
        session=test_session,
    )
    empty_err_row = evals.diff(
        empty_err, by="arm", baseline="a", candidate="b", metric="chk", on="task"
    ).to_records()[0]
    assert empty_err_row["candidate_status"] == "error"
    assert empty_err_row["candidate_reason"] is None
    # Empty diff preserves output schema without error
    empty_d = dup.filter(C("arm") == "nope")
    assert (
        evals.diff(
            empty_d, by="arm", baseline="a", candidate="b", metric="s", on="task"
        ).to_records()
        == []
    )
    # Missing arm raises ValueError
    with pytest.raises(ValueError, match="not found"):
        evals.diff(
            dup, by="arm", baseline="a", candidate="missing", metric="s", on="task"
        )


def test_diff_unified_status_vocabulary(test_session):
    # Status is strictly "ok" | "abstain" | "error" | None across all metric types.
    c_bool = dc.read_values(
        arm=["a", "a", "b", "b"],
        task=["t1", "t2", "t1", "t2"],
        ok=[True, None, False, True],
        session=test_session,
    )
    b_rows = (
        evals.diff(
            c_bool, by="arm", baseline="a", candidate="b", metric="ok", on="task"
        )
        .order_by("task")
        .to_list(
            "task",
            "baseline_value",
            "candidate_value",
            "baseline_status",
            "candidate_status",
        )
    )
    assert b_rows == [
        ("t1", 1.0, 0.0, "ok", "ok"),
        ("t2", None, 1.0, None, "ok"),
    ]

    # Float with threshold / non-finite / None emits "ok" or None (no "pass"/"fail")
    c_num = dc.read_values(
        arm=["a", "a", "a", "b", "b", "b"],
        task=["t1", "t2", "t3", "t1", "t2", "t3"],
        val=[0.9, float("nan"), None, 0.1, float("inf"), 0.8],
        session=test_session,
    )
    n_rows = (
        evals.diff(
            c_num,
            by="arm",
            baseline="a",
            candidate="b",
            metric="val",
            on="task",
            threshold=0.5,
        )
        .order_by("task")
        .to_list(
            "task",
            "baseline_value",
            "candidate_value",
            "baseline_status",
            "candidate_status",
        )
    )
    assert n_rows == [
        ("t1", 1.0, 0.0, "ok", "ok"),
        ("t2", None, None, None, None),
        ("t3", None, 1.0, None, "ok"),
    ]

    # Optional[Score] / Optional[Check] (e.g. left join) emit None on missing rows
    base = dc.read_values(
        arm=["a", "a", "b", "b"],
        task=["t1", "t2", "t1", "t2"],
        row_id=[1, 2, 3, 4],
        session=test_session,
    )
    scores = dc.read_values(
        row_id=[1, 3, 4],
        grade=[
            Score(value=0.9),
            Score(status="abstain", reason="unsure"),
            Score(status="error", reason="boom"),
        ],
        chk=[
            Check(status="pass"),
            Check(status="fail", rules=["r1"]),
            Check(status="error", error="io"),
        ],
        session=test_session,
    )
    joined = base.merge(scores, on="row_id")
    s_rows = (
        evals.diff(
            joined,
            by="arm",
            baseline="a",
            candidate="b",
            metric="grade",
            on="task",
            threshold=0.5,
        )
        .order_by("task")
        .to_list(
            "task",
            "baseline_value",
            "candidate_value",
            "baseline_status",
            "candidate_status",
        )
    )
    assert s_rows == [
        ("t1", 1.0, None, "ok", "abstain"),
        ("t2", None, None, None, "error"),
    ]
    k_rows = (
        evals.diff(
            joined, by="arm", baseline="a", candidate="b", metric="chk", on="task"
        )
        .order_by("task")
        .to_list(
            "task",
            "baseline_value",
            "candidate_value",
            "baseline_status",
            "candidate_status",
            "baseline_reason",
            "candidate_reason",
        )
    )
    assert k_rows == [
        ("t1", 1.0, 0.0, "ok", "ok", None, "r1"),
        ("t2", None, None, None, "error", None, "io"),
    ]


def test_diff_delta_dataset_without_steps(test_session):
    # Direct dc.read_dataset(..., delta=True) has zero upstream steps, so
    # snapshot_cols(..., persist=True) must still persist to clear the delta flag
    # before distinct()/merge() in evals.diff().
    dc.read_values(
        arm=["v1", "v1", "v2", "v2"],
        task=["t1", "t2", "t1", "t2"],
        grade=[Score(value=1.0), Score(value=0.0), Score(value=0.0), Score(value=1.0)],
        session=test_session,
    ).save("eval_delta_exact")
    ds_exact = dc.read_dataset(
        "eval_delta_exact", delta=True, delta_on="task", session=test_session
    )
    assert ds_exact.delta
    assert not ds_exact._query.steps
    diff_exact = evals.diff(
        ds_exact, by="arm", baseline="v1", candidate="v2", metric="grade", on="task"
    )
    assert not diff_exact.delta
    assert [
        (r["task"], r["change"], r["delta"])
        for r in diff_exact.order_by("task").to_records()
    ] == [("t1", "regressed", -1.0), ("t2", "improved", 1.0)]

    # Same when extra columns exist so snapshot_cols() prunes via .select(*roots).
    dc.read_values(
        arm=["v1", "v2"],
        task=["t1", "t1"],
        grade=[1.0, 0.5],
        extra=["unused_a", "unused_b"],
        session=test_session,
    ).save("eval_delta_pruned")
    ds_pruned = dc.read_dataset(
        "eval_delta_pruned", delta=True, delta_on="task", session=test_session
    )
    assert ds_pruned.delta
    assert not ds_pruned._query.steps
    diff_pruned = evals.diff(
        ds_pruned, by="arm", baseline="v1", candidate="v2", metric="grade", on="task"
    )
    assert not diff_pruned.delta
    assert diff_pruned.to_list("task", "change", "delta") == [("t1", "regressed", -0.5)]

    # Empty delta=True dataset also clears delta and returns empty diff
    dc.read_values(
        arm=["v1"],
        task=["t1"],
        grade=[1.0],
        session=test_session,
    ).filter(C("arm") == "nope").save("eval_delta_empty")
    ds_empty = dc.read_dataset(
        "eval_delta_empty", delta=True, delta_on="task", session=test_session
    )
    assert ds_empty.delta
    diff_empty = evals.diff(
        ds_empty, by="arm", baseline="v1", candidate="v2", metric="grade", on="task"
    )
    assert not diff_empty.delta
    assert diff_empty.to_records() == []


# ---------------------------------------------------------------------------
# evals.validate()
# ---------------------------------------------------------------------------


def test_validate_overall_grouped_and_partial_check_error(test_session):
    chain = dc.read_values(
        split=["val", "val", "val", "val", "test", "test", None],
        pred=[
            Score(value=1.0, status="ok"),
            Score(value=1.0, status="ok"),
            Score(value=0.0, status="ok"),
            Score(status="abstain", reason="blurry"),
            Score(value=0.0, status="ok"),
            Score(status="error", reason="timeout"),
            Score(value=1.0, status="ok"),
        ],
        gold=[True, False, False, True, True, True, None],
        session=test_session,
    )
    rec = evals.validate(chain, pred="pred", gold="gold").to_records()[0]
    assert (rec["n"], rec["tp"], rec["fp"], rec["tn"], rec["fn"]) == (4, 1, 1, 1, 1)
    assert (
        rec["n_abstain"],
        rec["n_error"],
        rec["n_missing_pred"],
        rec["n_missing_gold"],
    ) == (1, 1, 0, 1)
    assert (
        rec["tp"]
        + rec["fp"]
        + rec["tn"]
        + rec["fn"]
        + rec["n_abstain"]
        + rec["n_error"]
        + rec["n_missing_pred"]
        + rec["n_missing_gold"]
        == 7
    )
    assert rec["precision"] == pytest.approx(0.5)
    assert rec["recall"] == pytest.approx(0.5)
    assert rec["f1"] == pytest.approx(0.5)
    assert rec["accuracy"] == pytest.approx(0.5)
    assert rec["balanced_accuracy"] == pytest.approx(0.5)
    assert rec["abstain_rate"] == pytest.approx(1.0 / 6.0)
    assert rec["cohen_kappa"] == pytest.approx(0.0)

    grouped = evals.validate(chain, pred="pred", gold="gold", by="split").to_list(
        "group",
        "n",
        "tp",
        "fp",
        "tn",
        "fn",
        "n_abstain",
        "n_error",
        "n_missing_pred",
        "n_missing_gold",
    )
    assert grouped == [
        ("test", 1, 0, 0, 0, 1, 0, 1, 0, 0),
        ("val", 3, 1, 1, 1, 0, 1, 0, 0, 0),
        (None, 0, 0, 0, 0, 0, 0, 0, 0, 1),
    ]

    # Confirmed Check failure + partial read error counts as tp under positive=False
    # (positive=False treats False/0.0 as the positive class for both pred and gold).
    sec = dc.read_values(
        chk=[
            Check(status="fail", rules=["aws"], error="read_error: OSError"),
            Check(status="pass"),
            Check(status="fail", rules=["generic"]),
            Check(status="pass"),
        ],
        is_clean=[False, True, True, False],
        session=test_session,
    )
    assert evals.validate(sec, pred="chk", gold="is_clean", positive=False).to_list(
        "tp", "fp", "tn", "fn", "n_error"
    ) == [(1, 1, 1, 1, 0)]


def test_validate_threshold_empty_and_errors(test_session):
    chain = dc.read_values(
        pred=[0.9, 0.2, 0.8, 0.1],
        gold=[1, 0, 0, 1],
        split=["a", "a", "b", "b"],
        session=test_session,
    )
    with pytest.raises(ValueError, match="threshold="):
        evals.validate(chain, pred="pred", gold="gold")

    assert evals.validate(chain, pred="pred", gold="gold", threshold=0.5).to_list(
        "tp", "fp", "tn", "fn"
    ) == [(1, 1, 1, 1)]

    bad_gold = dc.read_values(pred=[True, False], gold=[0.5, 1.0], session=test_session)
    with pytest.raises(ValueError, match="gold column"):
        evals.validate(bad_gold, pred="pred", gold="gold")

    with pytest.raises(TypeError, match="positive must be a bool"):
        evals.validate(chain, pred="pred", gold="gold", threshold=0.5, positive=1)  # type: ignore[arg-type]

    empty = chain.filter(C("split") == "none")
    assert evals.validate(empty, pred="pred", gold="gold", threshold=0.5).to_list(
        "n", "precision"
    ) == [(0, None)]
    assert (
        evals.validate(
            empty, pred="pred", gold="gold", by="split", threshold=0.5
        ).to_list("group", "n")
        == []
    )


def test_validate_positive_false_uniform_polarity_and_null_preds(test_session):
    # positive=False treats False/0.0 as positive uniformly for both pred and gold
    # across bool, int, Score, and Check columns.
    c_int = dc.read_values(
        pred=[0, 1, 0, 1], gold=[False, False, True, True], session=test_session
    )
    assert evals.validate(c_int, pred="pred", gold="gold", positive=False).to_list(
        "tp", "fp", "tn", "fn"
    ) == [(1, 1, 1, 1)]
    c_score = dc.read_values(
        pred=[Score(value=0.0), Score(value=1.0)],
        gold=[Score(value=0.0), Score(value=0.0)],
        session=test_session,
    )
    assert evals.validate(c_score, pred="pred", gold="gold", positive=False).to_list(
        "tp", "fp", "tn", "fn"
    ) == [(1, 0, 0, 1)]
    c_chk = dc.read_values(
        pred=[Check(status="fail", rules=["a"]), Check(status="pass")],
        gold=[Check(status="fail", rules=["a"]), Check(status="pass")],
        session=test_session,
    )
    assert evals.validate(c_chk, pred="pred", gold="gold", positive=False).to_list(
        "tp", "fp", "tn", "fn"
    ) == [(1, 0, 1, 0)]

    # Plain nullable/non-finite pred has status=None and counts in n_missing_pred
    c_null_bool = dc.read_values(
        pred=[True, False, None], gold=[True, False, True], session=test_session
    )
    assert evals.validate(c_null_bool, pred="pred", gold="gold").to_list(
        "n",
        "tp",
        "tn",
        "n_abstain",
        "n_error",
        "n_missing_pred",
        "n_missing_gold",
        "abstain_rate",
    ) == [(2, 1, 1, 0, 0, 1, 0, 0.0)]

    c_null_float = dc.read_values(
        pred=[0.9, float("nan"), None], gold=[True, False, True], session=test_session
    )
    assert evals.validate(
        c_null_float, pred="pred", gold="gold", threshold=0.5
    ).to_list(
        "n",
        "tp",
        "n_abstain",
        "n_error",
        "n_missing_pred",
        "n_missing_gold",
        "abstain_rate",
    ) == [(1, 1, 0, 0, 2, 0, 0.0)]

    # 3 labeled rows where 2 have Optional[Score] = None (e.g. after a left-join)
    labeled = dc.read_values(
        row_id=[1, 2, 3],
        gold=[True, False, True],
        session=test_session,
    )
    partial_scores = dc.read_values(
        row_id=[1],
        pred=[Score(value=1.0, status="ok")],
        session=test_session,
    )
    joined_opt = labeled.merge(partial_scores, on="row_id")
    opt_rec = evals.validate(joined_opt, pred="pred", gold="gold").to_records()[0]
    assert opt_rec["n"] == 1
    assert opt_rec["accuracy"] == pytest.approx(1.0)
    assert opt_rec["n_missing_pred"] == 2
    assert opt_rec["n_error"] == 0
    assert opt_rec["n_abstain"] == 0
    assert opt_rec["n_missing_gold"] == 0
    assert (
        opt_rec["tp"]
        + opt_rec["fp"]
        + opt_rec["tn"]
        + opt_rec["fn"]
        + opt_rec["n_abstain"]
        + opt_rec["n_error"]
        + opt_rec["n_missing_pred"]
        == 3
    )


def test_validate_column_name_alias_isolation(test_session):
    c_alias = dc.read_values(
        tp=[True, False], fp=[True, True], tn=["g1", "g1"], session=test_session
    )
    assert evals.validate(c_alias, pred="tp", gold="fp", by="tn").to_list(
        "group", "tp", "fn"
    ) == [("g1", 1, 1)]


def test_resampling_mcnemar_and_adjust_pvalues():
    t_start = time.perf_counter()
    assert mcnemar_exact_p(5000, 5000) == 1.0
    p_large = mcnemar_exact_p(5000, 4800)
    assert time.perf_counter() - t_start < 0.5
    assert 0.0 < p_large < 0.05

    assert adjust_pvalues([None, None], "holm") == [None, None]
    with pytest.raises(ValueError, match="correction"):
        adjust_pvalues([0.5], "bad")  # type: ignore[arg-type]


def test_compare_extreme_floats_and_empty_baseline(test_session):
    c_big = dc.read_values(
        arm=["a", "a", "b", "b"],
        val=[1e308, 1e308, 1e308, 1e308],
        session=test_session,
    )
    big_r = _cmp(
        c_big,
        "mean",
        "delta",
        "p_value",
        by="arm",
        metric="val",
        baseline="a",
        resamples=100,
    )
    assert big_r["b"] == (pytest.approx(1e308), 0.0, 1.0)

    c_eb = dc.read_values(
        arm=["a", "b"],
        g=[Score(status="abstain"), Score(value=1.0)],
        session=test_session,
    )
    assert _cmp(c_eb, "delta", by="arm", metric="g", baseline="a", resamples=0)[
        "a"
    ] == (None,)


def test_compare_pass_fail_score_mcnemar_and_rng_independence(test_session):
    # Default pass/fail judge Score(0/1) gets exact McNemar with resamples=0
    c_j = dc.read_values(
        arm=["v1"] * 13 + ["v2"] * 13,
        task=[f"t{i}" for i in range(13)] * 2,
        grade=[Score(value=0.0)] * 13 + [Score(value=1.0)] * 13,
        session=test_session,
    )
    assert _cmp(
        c_j, "p_value", by="arm", metric="grade", baseline="v1", on="task", resamples=0
    )["v2"][0] == pytest.approx(2.0 / (1 << 13))

    # Per-arm RNG independence: arm c's CI is unaffected by adding arm a
    c_only = dc.read_values(
        arm=["c"] * 6, val=[0.1, 0.2, 0.4, 0.6, 0.8, 0.9], session=test_session
    )
    c_extra = dc.read_values(
        arm=["a"] * 4 + ["c"] * 6,
        val=[1.0] * 4 + [0.1, 0.2, 0.4, 0.6, 0.8, 0.9],
        session=test_session,
    )
    ci_1 = _cmp(
        c_only, "ci_low", "ci_high", by="arm", metric="val", resamples=300, seed=7
    )["c"]
    ci_2 = _cmp(
        c_extra, "ci_low", "ci_high", by="arm", metric="val", resamples=300, seed=7
    )["c"]
    assert ci_1 == ci_2


def test_evals_preserve_chain_settings(test_session):
    c_set = dc.read_values(
        arm=["a", "b"],
        task=["t1", "t1"],
        p=[True, False],
        g=[True, True],
        session=test_session,
    ).settings(project="reviewproj", llm="test/model")
    for res in (
        evals.compare(c_set, by="arm", metric="p", resamples=0),
        evals.validate(c_set, pred="p", gold="g"),
        evals.diff(
            c_set.filter(C("arm") == "x"),
            by="arm",
            baseline="a",
            candidate="b",
            metric="p",
            on="task",
        ),
    ):
        assert res._settings.project == "reviewproj"
        assert res._settings.llm == "test/model"


def test_evals_strict_model_typing_and_input_validation(test_session, monkeypatch):
    monkeypatch.setattr(
        ModelStore, "store", {k: dict(v) for k, v in ModelStore.store.items()}
    )

    # Unrelated models matching Score/Check field names and types are NOT duck-typed
    class ScoreLookalike(DataModel):
        value: float | None
        status: str
        reason: str

    class CheckLookalike(DataModel):
        status: str
        rules: list[str]
        details: list[str]
        error: str | None

    c_models = dc.read_values(
        arm=["a", "b"],
        task=["t1", "t1"],
        sl=[ScoreLookalike(value=1.0, status="ok", reason="r")] * 2,
        cl=[CheckLookalike(status="pass", rules=[], details=[], error=None)] * 2,
        v=[1.0, 2.0],
        ok=[True, False],
        meta=[Meta(task="t1"), Meta(task="t1")],
        session=test_session,
    )
    with pytest.raises(TypeError, match="metric column"):
        evals.compare(c_models, by="arm", metric="sl")
    with pytest.raises(TypeError, match="metric column"):
        evals.compare(c_models, by="arm", metric="cl")

    # ModelStore-reconstructed versioned Score/Check from datachain modules still work,
    # while a same-named model from another module is rejected.
    class RebuiltScore(DataModel):
        value: float | None = None
        status: str = "ok"
        reason: str = ""

    RebuiltScore._modelstore_base_name = "Score"  # type: ignore[attr-defined]
    RebuiltScore._modelstore_module = Score.__module__  # type: ignore[attr-defined]

    class ForeignScore(DataModel):
        value: float | None = None
        status: str = "ok"
        reason: str = ""

    ForeignScore._modelstore_base_name = "Score"  # type: ignore[attr-defined]
    ForeignScore._modelstore_module = "user_app.models"  # type: ignore[attr-defined]

    c_rebuilt = dc.read_values(
        arm=["a", "b"],
        sv=[RebuiltScore(value=1.0, status="ok", reason="r")] * 2,
        session=test_session,
    )
    c_foreign = dc.read_values(
        arm=["a", "b"],
        fv=[ForeignScore(value=1.0, status="ok", reason="r")] * 2,
        session=test_session,
    )
    assert [
        r["mean"] for r in evals.compare(c_rebuilt, by="arm", metric="sv").to_records()
    ] == [
        1.0,
        1.0,
    ]
    with pytest.raises(TypeError, match="metric column"):
        evals.compare(c_foreign, by="arm", metric="fv")
    with pytest.raises(TypeError, match="system column"):
        evals.compare(c_models, by="arm", metric="v", on="sys__id")
    with pytest.raises(TypeError, match="sequence of names"):
        evals.compare(c_models, by="arm", metric="v", on={"task"})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cannot be the same as by"):
        evals.compare(c_models, by="arm", metric="v", on="arm")
    with pytest.raises(ValueError, match="non-negative int"):
        evals.compare(c_models, by="arm", metric="v", seed=-1)

    # All parameters after chain are strictly keyword-only
    with pytest.raises(TypeError):
        evals.compare(c_models, "arm", metric="v")  # type: ignore[misc]
    with pytest.raises(TypeError):
        evals.diff(c_models, "arm", "a", "b", metric="v", on="task")  # type: ignore[misc]
    with pytest.raises(TypeError):
        evals.validate(c_models, "ok", "ok")  # type: ignore[misc]

    assert (
        len(
            evals.diff(
                c_models,
                by="arm",
                baseline="a",
                candidate="b",
                metric="v",
                on="meta.task",
            ).to_records()
        )
        == 1
    )
    with pytest.raises(ValueError, match="not found in schema"):
        evals.diff(
            c_models,
            by="arm",
            baseline="a",
            candidate="b",
            metric="v",
            on="meta__task",
        )


def test_diff_datetime_microseconds_and_large_int_threshold(test_session):
    t_us = datetime(2026, 1, 1, 0, 0, 0, 123456, tzinfo=UTC)
    t_s = datetime(2026, 1, 1, 0, 0, 0, 0, tzinfo=UTC)
    c_dt = dc.read_values(
        arm=[t_s, t_us], task=["t1", "t1"], v=[2**53, 2**53 + 1], session=test_session
    )
    d_dt = evals.diff(
        c_dt,
        by="arm",
        baseline=t_s,
        candidate=t_us,
        metric="v",
        on="task",
        threshold=2**53 + 1,
    ).to_records()
    assert d_dt[0]["baseline_value"] == 0.0 and d_dt[0]["candidate_value"] == 1.0
    assert sorted([10.0, float("nan"), 1.0, None], key=arm_sort_key)[:2] == [1.0, 10.0]


def test_diff_compact_query_and_check_error(test_session):
    c_ce = dc.read_values(
        arm=["a", "b"],
        task=["t1", "t1"],
        chk=[Check(status="pass"), Check(status="error", error="io_err")],
        session=test_session,
    )
    rec = evals.diff(
        c_ce, by="arm", baseline="a", candidate="b", metric="chk", on="task"
    ).to_records()[0]
    assert rec["candidate_status"] == "error"
    assert rec["candidate_reason"] == "io_err"

    sql_text = str(
        evals.diff(c_ce, by="arm", baseline="a", candidate="b", metric="chk", on="task")
        ._query.apply_steps()
        .select()
        .compile(dialect=sa_sqlite.dialect())
    )
    assert len(sql_text.encode("utf-8")) < 16_000


def test_diff_arm_types_and_input_validation(test_session):
    c_bool = dc.read_values(
        arm=[True, False, None],
        task=[1.0, 1.0, 2.0],
        v=[1, 2, 3],
        session=test_session,
    )
    assert (
        len(
            evals.diff(
                c_bool, by="arm", baseline=True, candidate=False, metric="v", on="task"
            ).to_records()
        )
        == 1
    )
    assert (
        evals.diff(
            c_bool, by="arm", baseline=True, candidate=None, metric="v", on="task"
        ).count()
        == 2
    )
    with pytest.raises(ValueError, match="not found in schema"):
        evals.compare(c_bool, by="nope", metric="v")
    with pytest.raises(ValueError, match="non-empty string"):
        evals.compare(c_bool, by="", metric="v")
    with pytest.raises(ValueError, match="must not be empty"):
        evals.compare(c_bool, by="arm", metric="v", on=[])
    with pytest.raises(ValueError, match="must not be empty"):
        evals.compare(c_bool, by="arm", metric="v", on=())
    with pytest.raises(ValueError, match="must not be empty"):
        evals.diff(c_bool, by="arm", baseline=True, candidate=False, metric="v", on=[])
    with pytest.raises(ValueError, match="non-empty string"):
        evals.diff(
            c_bool, by="arm", baseline=True, candidate=False, metric="v", on=[""]
        )
    with pytest.raises(TypeError, match="seed must be an int"):
        evals.compare(c_bool, by="arm", metric="v", seed="bad")  # type: ignore[arg-type]


@pytest.mark.parametrize("errors", ["exclude", "as_failure"])
@pytest.mark.parametrize("kind", ["score", "check"])
def test_compare_invalid_keys_preserve_n_error(test_session, errors, kind):
    if kind == "score":
        a_metrics = [
            Score(value=1.0),
            Score(status="error", reason="null_key_err"),
            Score(status="error", reason="empty_key_err"),
            Score(status="error", reason="valid_key_err"),
        ]
        b_metrics = [
            Score(value=1.0),
            Score(value=0.0),
            Score(value=1.0),
            Score(status="abstain", reason="blurry"),
        ]
    else:
        a_metrics = [
            Check(status="pass"),
            Check(status="error", error="null_key_err"),
            Check(status="error", error="empty_key_err"),
            Check(status="error", error="valid_key_err"),
        ]
        b_metrics = [
            Check(status="pass"),
            Check(status="fail", rules=["r1"]),
            Check(status="pass"),
            Check(status="error", error="cand_err"),
        ]

    chain = dc.read_values(
        arm=["a", "a", "a", "a", "b", "b", "b", "b"],
        task=["t1", None, "", "t2", "t1", "t2", None, ""],
        m=[*a_metrics, *b_metrics],
        session=test_session,
    )
    rows = _cmp(
        chain,
        "n",
        "mean",
        "n_error",
        "n_unscored",
        "n_unpaired",
        "n_matched",
        "delta",
        by="arm",
        metric="m",
        baseline="a",
        on="task",
        errors=errors,
        resamples=0,
    )
    if errors == "exclude":
        assert rows["a"] == (1, pytest.approx(1.0), 3, 0, 2, None, 0.0)
        b_err = 0 if kind == "score" else 1
        assert rows["b"] == (2, pytest.approx(0.5), b_err, 0, 5, 1, 0.0)
    else:
        assert rows["a"] == (2, pytest.approx(0.5), 3, 0, 2, None, 0.0)
        b_err = 0 if kind == "score" else 1
        assert rows["b"] == (2, pytest.approx(0.5), b_err, 0, 4, 2, 0.0)


def test_validate_errors_policy_exclude_and_as_failure(test_session):
    chain = dc.read_values(
        pred=[
            Score(value=1.0, status="ok"),  # tp
            Score(value=0.0, status="ok"),  # tn
            Score(status="abstain", reason="blurry"),  # abstain
            Score(status="error", reason="timeout"),  # gold=True -> fn
            Score(status="error", reason="timeout"),  # gold=False -> tn
            None,  # missing_pred
            Score(value=1.0, status="ok"),  # missing_gold (gold=error)
        ],
        gold=[
            Score(value=1.0, status="ok"),
            Score(value=0.0, status="ok"),
            Score(value=1.0, status="ok"),
            Score(value=1.0, status="ok"),
            Score(value=0.0, status="ok"),
            Score(value=1.0, status="ok"),
            Score(status="error", reason="gold_err"),
        ],
        session=test_session,
    )
    rec_excl = evals.validate(chain, pred="pred", gold="gold").to_records()[0]
    assert (
        rec_excl["n"],
        rec_excl["tp"],
        rec_excl["fp"],
        rec_excl["tn"],
        rec_excl["fn"],
        rec_excl["n_abstain"],
        rec_excl["n_error"],
        rec_excl["n_missing_pred"],
        rec_excl["n_missing_gold"],
    ) == (2, 1, 0, 1, 0, 1, 2, 1, 1)
    assert rec_excl["precision"] == pytest.approx(1.0)
    assert rec_excl["recall"] == pytest.approx(1.0)
    assert rec_excl["accuracy"] == pytest.approx(1.0)
    assert rec_excl["cohen_kappa"] == pytest.approx(1.0)
    assert rec_excl["abstain_rate"] == pytest.approx(1.0 / 5.0)

    rec_fail = evals.validate(
        chain, pred="pred", gold="gold", errors="as_failure"
    ).to_records()[0]
    assert (
        rec_fail["n"],
        rec_fail["tp"],
        rec_fail["fp"],
        rec_fail["tn"],
        rec_fail["fn"],
        rec_fail["n_abstain"],
        rec_fail["n_error"],
        rec_fail["n_missing_pred"],
        rec_fail["n_missing_gold"],
    ) == (4, 1, 0, 2, 1, 1, 2, 1, 1)
    assert rec_fail["precision"] == pytest.approx(1.0)
    assert rec_fail["recall"] == pytest.approx(0.5)
    assert rec_fail["f1"] == pytest.approx(2.0 / 3.0)
    assert rec_fail["accuracy"] == pytest.approx(0.75)
    assert rec_fail["balanced_accuracy"] == pytest.approx(0.75)
    assert rec_fail["cohen_kappa"] == pytest.approx(0.5)
    # Error rows are not double-counted in abstain_rate denominator
    assert rec_fail["abstain_rate"] == pytest.approx(1.0 / 5.0)

    # Check column under positive=True vs positive=False (error -> 0.0 / fail)
    chk_chain = dc.read_values(
        pred=[
            Check(status="pass"),
            Check(status="fail", rules=["r1"]),
            Check(status="error", error="io1"),
            Check(status="error", error="io2"),
        ],
        gold=[True, False, True, False],
        session=test_session,
    )
    assert evals.validate(
        chk_chain, pred="pred", gold="gold", errors="as_failure", positive=True
    ).to_list("n", "tp", "fp", "tn", "fn", "n_error") == [(4, 1, 0, 2, 1, 2)]
    assert evals.validate(
        chk_chain, pred="pred", gold="gold", errors="as_failure", positive=False
    ).to_list("n", "tp", "fp", "tn", "fn", "n_error") == [(4, 2, 1, 1, 0, 2)]

    # Continuous Score with threshold + errors="as_failure"
    cont_chain = dc.read_values(
        pred=[Score(value=0.8), Score(value=0.2), Score(status="error")],
        gold=[True, False, True],
        session=test_session,
    )
    assert evals.validate(
        cont_chain,
        pred="pred",
        gold="gold",
        errors="as_failure",
        threshold=0.5,
    ).to_list("n", "tp", "tn", "fn", "n_error") == [(3, 1, 1, 1, 1)]

    with pytest.raises(ValueError, match="errors must be"):
        evals.validate(chain, pred="pred", gold="gold", errors="bad")  # type: ignore[arg-type]


def test_validate_delta_dataset(test_session):
    dc.read_values(
        task=["t1", "t2", "t3", "t4"],
        split=["val", "val", "test", "test"],
        pred=[Score(value=1.0), Score(value=0.0), Score(value=1.0), Score(value=0.0)],
        gold=[True, False, False, True],
        session=test_session,
    ).save("eval_validate_delta")
    ds = dc.read_dataset(
        "eval_validate_delta", delta=True, delta_on="task", session=test_session
    )
    assert ds.delta
    overall = evals.validate(ds, pred="pred", gold="gold")
    assert not overall.delta
    assert overall.to_list("n", "tp", "fp", "tn", "fn") == [(4, 1, 1, 1, 1)]

    grouped = evals.validate(ds, pred="pred", gold="gold", by="split")
    assert not grouped.delta
    assert grouped.to_list("group", "n", "tp", "fp", "tn", "fn") == [
        ("test", 2, 0, 1, 0, 1),
        ("val", 2, 1, 0, 1, 0),
    ]


def test_diff_schema_and_internal_alias_collisions(test_session):
    expected_schema = {
        "task": str,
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
    base = dc.read_values(
        arm=["v1", "v1", "v2", "v2"],
        task=["t1", "t2", "t1", "t3"],
        grade=[
            Score(value=1.0),
            Score(value=0.0),
            Score(value=0.0),
            Score(status="error", reason="boom"),
        ],
        session=test_session,
    )
    res = evals.diff(
        base, by="arm", baseline="v1", candidate="v2", metric="grade", on="task"
    )
    assert res.signals_schema.values == expected_schema

    all_invalid = dc.read_values(
        arm=["a", "b"], task=[None, ""], score=[1.0, 0.0], session=test_session
    )
    empty_keys = evals.diff(
        all_invalid, by="arm", baseline="a", candidate="b", metric="score", on="task"
    )
    assert empty_keys.to_records() == []
    assert empty_keys.signals_schema.values == expected_schema

    # Keys matching internal temp aliases, dotted on/by overlap, and group_by kwargs.
    tricky = dc.read_values(
        meta_task=["a", "b"],
        meta=[Meta(task="t1"), Meta(task="t1")],
        _ev_b_in=["k1", "k1"],
        _ev_val=["x1", "x1"],
        having=["h1", "h1"],
        partition_by=["p1", "p1"],
        self=["s1", "s1"],
        score=[0.2, 0.8],
        session=test_session,
    )
    on_cols = ["meta.task", "_ev_b_in", "_ev_val", "having", "partition_by", "self"]
    assert evals.diff(
        tricky, by="meta_task", baseline="a", candidate="b", metric="score", on=on_cols
    ).to_list(
        "meta_task", "_ev_b_in", "_ev_val", "having", "partition_by", "self", "delta"
    ) == [("t1", "k1", "x1", "h1", "p1", "s1", pytest.approx(0.6))]


@pytest.mark.parametrize(
    "arms,tasks,scores,baseline,candidate,match",
    [
        (
            ["a", "a", "b", "b"],
            ["t1"] * 4,
            [1.0, 0.5, 0.0, 0.5],
            "a",
            "b",
            "in arm 'a'",
        ),
        (["a", "b", "b"], ["t1"] * 3, [1.0, 0.0, 0.5], "a", "b", "in arm 'b'"),
        ([1, 2], ["t1", "t1"], [1.0, 0.0], "1", 2, "not found"),
        ([True, False], ["t1", "t1"], [1.0, 0.0], 1, False, "not found"),
    ],
)
def test_diff_duplicate_key_and_arm_type_errors(
    test_session, arms, tasks, scores, baseline, candidate, match
):
    chain = dc.read_values(arm=arms, task=tasks, score=scores, session=test_session)
    with pytest.raises(ValueError, match=match):
        evals.diff(
            chain,
            by="arm",
            baseline=baseline,
            candidate=candidate,
            metric="score",
            on="task",
        )
