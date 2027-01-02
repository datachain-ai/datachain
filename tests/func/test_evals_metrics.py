"""Functional tests for dc.evals.pass_at_k and dc.evals.pass_hat_k."""

import math

import pytest

import datachain as dc
from datachain import evals, func
from datachain.lib.data_model import unwrap_optional


def test_evals_pass_k_inline_and_preaggregated(test_session):
    assert {"pass_at_k", "pass_hat_k"} <= set(evals.__all__)
    tasks = (
        ["all_fail"] * 10
        + ["all_pass"] * 10
        + ["few"] * 10
        + ["many"] * 10
        + ["under"] * 5
    )
    passed = (
        [0] * 10 + [1] * 10 + [1, 1] + [0] * 8 + [1] * 8 + [0] * 2 + [1, 1, 1, 0, 0]
    )
    grouped = dc.read_values(
        task=tasks,
        passed=passed,
        score=[float(p) for p in passed],
        session=test_session,
    ).group_by(
        n=func.count(),
        c=func.sum("passed"),
        p1=evals.pass_at_k(func.count(), func.sum("passed"), 1),
        p8=evals.pass_at_k(func.count(), func.sum("passed"), 8),
        p8_e=evals.pass_at_k(
            func.count(), func.sum(func.ifelse(dc.C("score") >= 1.0, 1, 0)), 8
        ),
        ph1=evals.pass_hat_k(func.count(), func.sum("passed"), 1),
        ph4=evals.pass_hat_k(func.count(), func.sum("passed"), 4),
        ph8=evals.pass_hat_k(func.count(), func.sum("passed"), 8),
        ph4_e=evals.pass_hat_k(
            func.count(), func.sum(func.ifelse(dc.C("score") >= 1.0, 1, 0)), 4
        ),
        partition_by="task",
    )
    assert all(
        unwrap_optional(grouped.signals_schema.values[c]) == (float, True)
        for c in ("p1", "p8", "ph1", "ph4", "ph8")
    )
    grouped.save("pass_k_saved")
    sv = {
        r["task"]: r
        for r in dc.read_dataset("pass_k_saved", session=test_session).to_records()
    }
    af, ap, fw, mn, ud = (
        sv[k] for k in ("all_fail", "all_pass", "few", "many", "under")
    )
    assert (af["p1"], af["p8"], af["ph1"], af["ph8"]) == (0.0, 0.0, 0.0, 0.0)
    assert (ap["p1"], ap["p8"], ap["ph1"], ap["ph8"]) == (1.0, 1.0, 1.0, 1.0)
    assert fw["p8"] == pytest.approx(1.0 - 1.0 / 45.0)
    assert fw["p8_e"] == pytest.approx(1.0 - 1.0 / 45.0)
    assert (fw["ph1"], fw["ph4"], fw["ph8"]) == (pytest.approx(0.2), 0.0, 0.0)
    assert mn["ph4"] == pytest.approx(math.comb(8, 4) / math.comb(10, 4))
    assert mn["ph4_e"] == pytest.approx(math.comb(8, 4) / math.comb(10, 4))
    assert mn["ph8"] == pytest.approx(1.0 / 45.0)
    assert ud["p8"] is None and ud["p8_e"] is None and ud["ph8"] is None

    pre = grouped.mutate(
        p8_m=evals.pass_at_k("n", "c", 8), ph4_m=evals.pass_hat_k("n", "c", 4)
    )
    assert unwrap_optional(pre.signals_schema.values["p8_m"]) == (float, True)
    pr = {r["task"]: r for r in pre.to_records()}
    assert pr["under"]["p8_m"] is None and pr["few"]["p8_m"] == pytest.approx(
        1.0 - 1.0 / 45.0
    )
    assert pr["many"]["ph4_m"] == pytest.approx(math.comb(8, 4) / math.comb(10, 4))


def test_evals_pass_k_edge_cases_and_validation(test_session):
    for fn in (evals.pass_at_k, evals.pass_hat_k):
        for bad_k in (1.5, True, False, "2", None):
            with pytest.raises(TypeError, match="integer k"):
                fn("n", "c", bad_k)  # type: ignore[arg-type]

    ds = dc.read_values(
        case=[
            "c2",
            "c_zero",
            "c_neg",
            "c_gt_n",
            "nmc_eq_k",
            "nmc_lt_k",
            "c_eq_n",
            "n_null",
            "c_null",
        ],
        n=[10, 5, 5, 5, 5, 5, 5, None, 10],
        c=[2, 0, -1, 6, 3, 4, 5, 2, None],
        flag=[True, False, True, False, True, False, True, False, True],
        output={"case": str, "n": int | None, "c": int | None, "flag": bool},
        session=test_session,
    ).mutate(
        p2=evals.pass_at_k("n", "c", 2),
        p0=evals.pass_at_k("n", "c", 0),
        p_bcol=evals.pass_at_k("flag", "c", 1),
        p_blit=evals.pass_at_k(True, 1, 1),
        ph2=evals.pass_hat_k("n", "c", 2),
        ph_neg=evals.pass_hat_k("n", "c", -3),
        ph_bexpr=evals.pass_hat_k(dc.C("n") > 0, "c", 1),
    )
    rows = {r["case"]: r for r in ds.to_records()}
    assert rows["c2"]["p2"] == pytest.approx(1.0 - math.comb(8, 2) / math.comb(10, 2))
    assert rows["c2"]["ph2"] == pytest.approx(1.0 / 45.0)
    assert rows["c_zero"]["p2"] == 0.0 and rows["c_zero"]["ph2"] == 0.0
    assert rows["nmc_eq_k"]["p2"] == pytest.approx(0.9) and rows["nmc_eq_k"][
        "ph2"
    ] == pytest.approx(0.3)
    assert rows["nmc_lt_k"]["p2"] == pytest.approx(1.0) and rows["c_eq_n"]["ph2"] == 1.0
    for nc in ("c_neg", "c_gt_n", "n_null", "c_null"):
        assert rows[nc]["p2"] is None and rows[nc]["ph2"] is None
    assert all(
        r[col] is None
        for r in rows.values()
        for col in ("p0", "p_bcol", "p_blit", "ph_neg", "ph_bexpr")
    )


def test_evals_pass_k_into_compare_and_diff(test_session):
    # Aggregate multi-trial Score outcomes to per-(arm, task) pass@2, then compare/diff
    trials = dc.read_values(
        arm=["v1"] * 4 + ["v2"] * 4,
        task=["t1", "t1", "t2", "t2", "t1", "t1", "t2", "t2"],
        grade=[
            evals.Score(value=1.0),
            evals.Score(value=0.0),
            evals.Score(value=0.0),
            evals.Score(value=0.0),
            evals.Score(value=1.0),
            evals.Score(value=1.0),
            evals.Score(value=1.0),
            evals.Score(value=0.0),
        ],
        session=test_session,
    )
    per_task = trials.group_by(
        pass2=evals.pass_at_k(
            func.count(),
            func.sum(func.ifelse(dc.C("grade.value") >= 1.0, 1, 0)),
            2,
        ),
        partition_by=("arm", "task"),
    )
    cmp_rows = {
        r["group"]: r
        for r in evals.compare(
            per_task,
            by="arm",
            metric="pass2",
            baseline="v1",
            on="task",
            resamples=0,
        ).to_records()
    }
    assert cmp_rows["v1"]["mean"] == pytest.approx(0.5)
    assert cmp_rows["v2"]["mean"] == pytest.approx(1.0)
    assert cmp_rows["v2"]["delta"] == pytest.approx(0.5)

    diff_rows = (
        evals.diff(
            per_task,
            by="arm",
            baseline="v1",
            candidate="v2",
            metric="pass2",
            on="task",
        )
        .order_by("task")
        .to_records()
    )
    assert [(r["task"], r["change"], r["delta"]) for r in diff_rows] == [
        ("t1", "same", 0.0),
        ("t2", "improved", 1.0),
    ]


def test_evals_pass_k_bool_sum_column_and_expr(test_session):
    tasks = ["mixed"] * 5 + ["all_false"] * 4 + ["all_true"] * 4 + ["under"] * 2
    passed = [True] * 2 + [False] * 3 + [False] * 4 + [True] * 4 + [True, False]
    grouped = dc.read_values(
        task=tasks,
        passed=passed,
        score=[1.0 if p else 0.0 for p in passed],
        session=test_session,
    ).group_by(
        p1=evals.pass_at_k(func.count(), func.sum("passed"), 1),
        p3=evals.pass_at_k(func.count(), func.sum("passed"), 3),
        p3_expr=evals.pass_at_k(func.count(), func.sum(dc.C("score") >= 1.0), 3),
        ph2=evals.pass_hat_k(func.count(), func.sum("passed"), 2),
        ph2_expr=evals.pass_hat_k(func.count(), func.sum(dc.C("score") >= 1.0), 2),
        partition_by="task",
    )
    rows = {r["task"]: r for r in grouped.to_records()}
    assert rows["mixed"]["p1"] == pytest.approx(0.4)
    assert rows["mixed"]["p3"] == pytest.approx(1.0 - math.comb(3, 3) / math.comb(5, 3))
    assert rows["mixed"]["p3_expr"] == pytest.approx(rows["mixed"]["p3"])
    assert rows["mixed"]["ph2"] == pytest.approx(math.comb(2, 2) / math.comb(5, 2))
    assert rows["mixed"]["ph2_expr"] == pytest.approx(rows["mixed"]["ph2"])
    assert rows["all_false"]["p1"] == 0.0 and rows["all_false"]["p3"] == 0.0
    assert rows["all_false"]["ph2"] == 0.0
    assert rows["all_true"]["p1"] == 1.0 and rows["all_true"]["p3"] == 1.0
    assert rows["all_true"]["ph2"] == 1.0
    assert rows["under"]["p3"] is None and rows["under"]["p3_expr"] is None
    assert rows["under"]["ph2"] == 0.0

    # Nullable bool column: None entries are skipped by sum; all-None yields None
    # on SQLite (or 0 on ClickHouse; check mixed non-null task portably).
    opt_grouped = dc.read_values(
        task=["t1", "t1", "t1", "t2", "t2"],
        passed=[True, False, None, True, True],
        output={"task": str, "passed": bool | None},
        session=test_session,
    ).group_by(
        p1=evals.pass_at_k(func.count("passed"), func.sum("passed"), 1),
        ph2=evals.pass_hat_k(func.count("passed"), func.sum("passed"), 2),
        partition_by="task",
    )
    opt_rows = {r["task"]: r for r in opt_grouped.to_records()}
    assert opt_rows["t1"]["p1"] == pytest.approx(0.5)
    assert opt_rows["t1"]["ph2"] == 0.0
    assert opt_rows["t2"]["p1"] == 1.0 and opt_rows["t2"]["ph2"] == 1.0


def test_evals_pass_k_with_where_and_sibling_refs(test_session):
    trials = dc.read_values(
        task=["t_all_fail"] * 6 + ["t_frac"] * 6 + ["t_all_pass"] * 6 + ["t_under"],
        score=[0.0, None, 0.2, 0.0, None, 0.5]
        + [1.0, 1.0, 0.0, None, 0.4, 0.0]
        + [1.0] * 6
        + [1.0],
        output={"task": str, "score": float | None},
        session=test_session,
    )
    c_expr = func.count(where=dc.C("score") >= 1.0)
    rows = {
        r["task"]: r
        for r in trials.group_by(
            n=func.count(),
            c=c_expr,
            p3=evals.pass_at_k("n", "c", 3),
            ph2=evals.pass_hat_k("n", "c", 2),
            p3_inline=evals.pass_at_k(func.count(), c_expr, 3),
            ph2_inline=evals.pass_hat_k(func.count(), c_expr, 2),
            gap=dc.C("p3") - dc.C("ph2"),
            partition_by="task",
        ).to_records()
    }

    expected = {
        "t_all_fail": (6, 0, 0.0, 0.0, 0.0),
        "t_frac": (6, 2, 0.8, 1.0 / 15.0, 0.8 - 1.0 / 15.0),
        "t_all_pass": (6, 6, 1.0, 1.0, 0.0),
        "t_under": (1, 1, None, None, None),
    }
    for task, (n, c, p3, ph2, gap) in expected.items():
        r = rows[task]
        assert (r["n"], r["c"]) == (n, c)
        assert r["p3"] == (None if p3 is None else pytest.approx(p3))
        assert r["p3_inline"] == (None if p3 is None else pytest.approx(p3))
        assert r["ph2"] == (None if ph2 is None else pytest.approx(ph2))
        assert r["ph2_inline"] == (None if ph2 is None else pytest.approx(ph2))
        assert r["gap"] == (None if gap is None else pytest.approx(gap))


def test_evals_pass_k_zero_keeps_aggregate_cardinality(test_session):
    trials = dc.read_values(passed=[1, 0, 1, 1], session=test_session)
    rows = trials.group_by(
        p0=evals.pass_at_k(func.count(), func.sum("passed"), 0),
        ph0=evals.pass_hat_k(func.count(), func.sum("passed"), 0),
    ).to_list("p0", "ph0")
    assert rows == [(None, None)]


def test_compare_models_by_nested_task_id(test_session):
    class Example(dc.DataModel):
        task: str

    results = dc.read_values(
        model=["v1", "v2"],
        example=[Example(task="translation")] * 2,
        score=[0.5, 1.0],
        session=test_session,
    )
    changes = evals.diff(
        results,
        by="model",
        baseline="v1",
        candidate="v2",
        metric="score",
        on="example.task",
    )
    assert changes.to_list("example_task", "change") == [("translation", "improved")]


@pytest.mark.parametrize(
    ("margin", "expected"), [(0.5, [("yes", "no", 0.5)]), (0.6, [])]
)
def test_pair_by_fractional_score_margin(test_session, margin, expected):
    answers = dc.read_values(
        task=["a", "a"], answer=["yes", "no"], points=[1, 3], session=test_session
    )
    pairs = evals.pair_by(
        answers, "task", score=dc.C.points % 2.5, value="answer", min_margin=margin
    )
    assert pairs.to_list("high", "low", "margin") == expected
