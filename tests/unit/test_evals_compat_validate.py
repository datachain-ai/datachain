import math
import warnings
from datetime import UTC, datetime

import pytest

import datachain as dc
from datachain import C, evals
from datachain.checks import Check, Finding
from datachain.evals import Outcome, Score
from datachain.lib.data_model import DataModel


class _RunMeta(DataModel):
    task_id: str | None = None
    attempt: int = 1
    epoch: int = 1
    finished: datetime | None = None
    harness: str | None = None


class Score_v1(DataModel):  # noqa: N801
    value: float | None = None
    passed: bool | None = None
    source: str = ""
    config_hash: str = ""
    input_hash: str = ""
    rationale: str | None = None
    error: str | None = None


def _rows(cols, data, *, session, output=None):
    return dc.read_values(
        **dict(zip(cols, zip(*data, strict=True), strict=True)),
        output=output,
        session=session,
    )


def _cmp(chain, *cols, **kw):
    return {r[0]: r[1:] for r in evals.compare(chain, **kw).to_list("group", *cols)}


def test_exports_and_score_verdict_roundtrip(test_session):
    for removed in ("pair", "coverage", "breakdown", "regressions"):
        assert not hasattr(evals, removed)
        assert removed not in evals.__all__
    for kept in ("compare", "diff", "validate_detector"):
        assert hasattr(evals, kept)
        assert kept in evals.__all__

    default_score = Score(value=1.0, passed=True)
    assert default_score.verdict is None

    abstain_score = Score(
        value=None, passed=None, verdict="abstain", rationale="video occluded"
    )
    rows = list(
        dc.read_values(
            score=[default_score, abstain_score, Score(verdict="fail", passed=False)],
            session=test_session,
        ).to_values("score")
    )
    assert (rows[0].verdict, rows[0].passed) == (None, True)
    assert (
        rows[1].verdict,
        rows[1].value,
        rows[1].passed,
        rows[1].error,
        rows[1].rationale,
    ) == ("abstain", None, None, None, "video occluded")
    assert (rows[2].verdict, rows[2].passed) == ("fail", False)


def test_diff_all_statuses_and_require_equal(test_session):
    chain = _rows(
        ("uid", "arm", "task", "harness", "timeout"),
        [
            ("b1", "base", "t_ok", "h1", 60),
            ("b2", "base", "t_incompat", "h1", 60),
            ("b3", "base", "t_unk_one", None, 60),
            ("b4", "base", "t_unk_both", None, 60),
            ("b5", "base", "t_base_only", "h1", 60),
            ("c1", "cand", "t_ok", "h1", 60),
            ("c2", "cand", "t_incompat", "h2", 60),
            ("c3", "cand", "t_unk_one", "h1", 60),
            ("c4", "cand", "t_unk_both", None, 60),
            ("c6", "cand", "t_cand_only", "h1", 60),
        ],
        output={
            "uid": str,
            "arm": str,
            "task": str,
            "harness": str | None,
            "timeout": int,
        },
        session=test_session,
    )
    rows = {
        r[0]: r[1:]
        for r in evals.diff(
            chain,
            by="arm",
            baseline="base",
            candidate="cand",
            on="task",
            metric=None,
            require_equal=("harness", "timeout"),
        ).to_list("task", "status", "baseline_uid", "candidate_uid", "reason")
    }
    assert rows["t_ok"] == ("matched", "b1", "c1", None)
    assert rows["t_incompat"][:3] == ("incompatible", "b2", "c2")
    assert "harness" in (rows["t_incompat"][3] or "")
    assert "'h1' != 'h2'" in (rows["t_incompat"][3] or "")
    for key in ("t_unk_one", "t_unk_both"):
        assert rows[key][0] == "unknown_metadata"
        assert "harness" in (rows[key][3] or "")
    assert rows["t_base_only"] == ("baseline_only", "b5", None, None)
    assert rows["t_cand_only"] == ("candidate_only", None, "c6", None)


def test_diff_incompatible_takes_precedence_over_unknown_and_attempts(test_session):
    t1 = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 1, 1, 11, 0, tzinfo=UTC)

    c_mix = dc.read_values(
        arm=["b", "c"],
        task=["t1", "t1"],
        harness=["h1", "h2"],
        budget=[None, 100],
        output={"arm": str, "task": str, "harness": str, "budget": int | None},
        session=test_session,
    )
    row = evals.diff(
        c_mix,
        by="arm",
        baseline="b",
        candidate="c",
        on="task",
        metric=None,
        require_equal=("harness", "budget"),
    ).to_list("status", "baseline_uid", "candidate_uid", "reason")[0]
    assert row[:3] == ("incompatible", None, None)
    assert "harness" in row[3] and "budget" in row[3]

    def _run(tid, att, fin, h):
        return _RunMeta(task_id=tid, attempt=att, epoch=1, finished=fin, harness=h)

    c_retry = _rows(
        ("uid", "arm", "run"),
        [
            ("b_old", "b", _run("t1", 1, t1, "old")),
            ("b_new", "b", _run("t1", 2, t2, "h1")),
            ("c_new", "c", _run("t1", 1, t1, "h1")),
        ],
        session=test_session,
    )
    assert evals.diff(
        c_retry,
        by="arm",
        baseline="b",
        candidate="c",
        on="run.task_id",
        metric=None,
        require_equal="run.harness",
        attempts="latest",
    ).to_list("run_task_id", "epoch", "status", "baseline_uid", "candidate_uid") == [
        ("t1", 1, "matched", "b_new", "c_new")
    ]

    with pytest.raises(ValueError, match="attempt"):
        evals.diff(
            c_retry,
            by="arm",
            baseline="b",
            candidate="c",
            on="run.task_id",
            metric=None,
            attempts="all",
        )

    assert evals.diff(
        c_retry,
        by="arm",
        baseline="b",
        candidate="c",
        on=("run.task_id", "run.attempt"),
        metric=None,
        require_equal="run.harness",
        attempts="all",
    ).to_list("run_task_id", "run_attempt", "status", "baseline_uid") == [
        ("t1", 1, "incompatible", "b_old"),
        ("t1", 2, "baseline_only", "b_new"),
    ]


def test_diff_empty_chain_and_missing_arm_errors(test_session):
    empty = dc.read_records(
        [],
        schema={"uid": str, "arm": str, "task": str, "harness": str},
        session=test_session,
    )
    res = evals.diff(
        empty,
        by="arm",
        baseline="b",
        candidate="c",
        on="task",
        metric=None,
        require_equal="harness",
    )
    assert res.count() == 0
    assert set(res.signals_schema.values) - {"sys"} == {
        "task",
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
    }

    non_empty = dc.read_values(arm=["b", "c"], task=["t1", "t1"], session=test_session)
    for kw in (
        {"baseline": "missing", "candidate": "c"},
        {"baseline": "b", "candidate": "missing"},
    ):
        with pytest.raises(
            ValueError, match="baseline" if kw["baseline"] == "missing" else "candidate"
        ):
            evals.diff(non_empty, by="arm", on="task", metric=None, **kw)


def test_validate_detector_confusion_abstain_error_and_kappa(test_session):
    tp, tn = Score(value=1.0, passed=True), Score(value=0.0, passed=False)
    chain = _rows(
        ("pred", "gold"),
        [
            (tp, True),
            (tp, True),
            (tp, True),
            (tp, False),
            (tn, False),
            (tn, False),
            (tn, True),
            (Score(value=None, passed=None, verdict="abstain"), True),
            (None, False),
            (Score(error="rate_limit"), True),
            (tp, None),
        ],
        output={"pred": Score | None, "gold": bool | None},
        session=test_session,
    )
    cols = (
        "n",
        "tp",
        "fp",
        "tn",
        "fn",
        "n_abstain",
        "n_error",
        "precision",
        "recall",
        "f1",
        "accuracy",
        "balanced_accuracy",
        "abstain_rate",
        "cohen_kappa",
    )
    vals = evals.validate_detector(chain, pred="pred", gold="gold").to_list(*cols)[0]
    row = dict(zip(cols, vals, strict=True))
    assert (row["n"], row["tp"], row["fp"], row["tn"], row["fn"]) == (10, 3, 1, 2, 1)
    assert (row["n_abstain"], row["n_error"]) == (2, 1)
    assert math.isclose(row["precision"], 3 / 4)
    assert math.isclose(row["recall"], 3 / 4)
    assert math.isclose(row["f1"], 3 / 4)
    assert math.isclose(row["accuracy"], 5 / 7)
    assert math.isclose(row["balanced_accuracy"], (3 / 4 + 2 / 3) / 2)
    assert math.isclose(row["abstain_rate"], 2 / 10)
    # p_o = 5/7, p_e = (4/7)^2 + (3/7)^2 = 25/49 -> (35/49 - 25/49) / (1 - 25/49)
    assert math.isclose(row["cohen_kappa"], 10 / 24)


def test_validate_detector_splits_threshold_checks_and_outcomes(test_session):
    ok, fail = Outcome(status="success"), Outcome(status="failure")
    chain = _rows(
        ("split", "score", "gold"),
        [
            ("val", 0.9, ok),
            ("val", 0.2, fail),
            ("val", 0.6, fail),
            ("test", 0.8, ok),
            ("test", 0.1, fail),
            ("test", 0.4, ok),
        ],
        session=test_session,
    )
    by_split = {
        r[0]: r[1:]
        for r in evals.validate_detector(
            chain, pred="score", gold="gold", split_col="split", threshold=0.5
        ).to_list("split", "n", "tp", "fp", "tn", "fn", "accuracy")
    }
    assert by_split["val"] == (3, 1, 1, 1, 0, pytest.approx(2 / 3))
    assert by_split["test"] == (3, 1, 0, 1, 1, pytest.approx(2 / 3))

    c_chk = dc.read_values(
        pred=[
            Check(passed=True, findings=[], source="checks.sensors"),
            Check(
                passed=False,
                findings=[Finding(rule="missing_input", detail="none")],
                source="checks.sensors",
            ),
            Outcome(status="error"),
        ],
        gold=[1, 1, 0],
        output={"pred": Check | Outcome, "gold": int},
        session=test_session,
    )
    assert evals.validate_detector(c_chk, pred="pred", gold="gold").to_list(
        "n", "tp", "fn", "n_abstain", "n_error"
    ) == [(3, 1, 0, 1, 1)]


def test_validate_detector_edge_cases_empty_all_abstain_div_by_zero(test_session):
    metric_cols = (
        "precision",
        "recall",
        "f1",
        "accuracy",
        "balanced_accuracy",
        "abstain_rate",
        "cohen_kappa",
    )
    empty = dc.read_records(
        [], schema={"pred": Score | None, "gold": bool}, session=test_session
    )
    assert evals.validate_detector(empty, pred="pred", gold="gold").to_list(
        "n", *metric_cols
    ) == [(0, None, None, None, None, None, None, None)]

    empty_split = dc.read_records(
        [], schema={"split": str, "pred": bool, "gold": bool}, session=test_session
    )
    res_empty_split = evals.validate_detector(
        empty_split, pred="pred", gold="gold", split_col="split"
    )
    assert res_empty_split.count() == 0
    assert {"split", "balanced_accuracy"} <= set(res_empty_split.signals_schema.values)

    all_abs = dc.read_values(
        pred=[Score(verdict="abstain"), Score(verdict="abstain")],
        gold=[True, False],
        session=test_session,
    )
    assert evals.validate_detector(all_abs, pred="pred", gold="gold").to_list(
        "n", "n_abstain", *metric_cols
    ) == [(2, 2, None, None, None, None, None, 1.0, None)]

    all_tn = dc.read_values(
        pred=[False, False], gold=[False, False], session=test_session
    )
    assert evals.validate_detector(all_tn, pred="pred", gold="gold").to_list(
        "tp", "tn", *metric_cols[:5], "cohen_kappa"
    ) == [(0, 2, None, None, None, 1.0, None, None)]

    with pytest.raises(ValueError, match="threshold"):
        evals.validate_detector(
            dc.read_values(pred=[0.7], gold=[True], session=test_session),
            pred="pred",
            gold="gold",
        )
    with pytest.raises(ValueError, match="binary"):
        evals.validate_detector(
            dc.read_values(pred=[True], gold=[0.5], session=test_session),
            pred="pred",
            gold="gold",
        )


def test_abstain_score_is_unscored_in_compare_and_diff(test_session):
    ok = Score(value=1.0, passed=True, verdict="pass")
    abstain = Score(value=None, passed=None, verdict="abstain", rationale="unclear")
    chain = _rows(
        ("arm", "task", "score"),
        [
            ("base", "t1", ok),
            ("base", "t2", ok),
            ("cand", "t1", ok),
            ("cand", "t2", abstain),
        ],
        session=test_session,
    )
    cmp = _cmp(
        chain,
        "n",
        "mean",
        "n_excluded",
        "n_unscored",
        by="arm",
        metric="score",
        baseline="base",
        on="task",
        errors="as_failure",
        resamples=100,
        seed=0,
    )
    assert cmp["cand"] == (1, 1.0, 0, 1)

    df = evals.diff(
        chain,
        by="arm",
        baseline="base",
        candidate="cand",
        on="task",
        metric="score",
        errors="as_failure",
    )
    assert df.filter(C("change") == "regressed").count() == 0
    assert df.filter(C("task") == "t2").to_list("status", "change") == [
        ("matched", None)
    ]


def test_legacy_score_v1_supported_in_stats(test_session):
    s_ok = Score_v1(value=1.0, passed=True)
    chain = _rows(
        ("arm", "task", "score", "gold"),
        [
            ("base", "t1", s_ok, True),
            ("base", "t2", s_ok, True),
            ("base", "t3", Score_v1(error="old_err"), True),
            ("cand", "t1", s_ok, True),
            (
                "cand",
                "t2",
                Score_v1(value=0.0, passed=False, rationale="regressed"),
                True,
            ),
            ("cand", "t3", Score_v1(value=None, passed=None), False),
        ],
        session=test_session,
    )
    assert _cmp(
        chain,
        "n",
        "n_excluded",
        "n_unscored",
        by="arm",
        metric="score",
        baseline="base",
        resamples=50,
        seed=0,
    ) == {"base": (2, 1, 0), "cand": (2, 0, 1)}

    assert (
        evals.diff(
            chain,
            by="arm",
            baseline="base",
            candidate="cand",
            on="task",
            metric="score",
        )
        .filter(C("change") == "regressed")
        .to_list("task", "candidate_cause")
    ) == [("t2", "regressed")]
    assert evals.validate_detector(chain, pred="score", gold="gold").to_list(
        "n", "tp", "fn", "n_abstain", "n_error"
    ) == [(6, 3, 1, 1, 1)]


def test_diff_invalid_keys_ambiguous_ties_inf_and_same_arm(test_session):
    c_inv = dc.read_values(
        uid=["b_null", "c1"],
        arm=["base", "cand"],
        task=[None, "t1"],
        output={"uid": str, "arm": str, "task": str | None},
        session=test_session,
    )
    statuses = {
        r[1]: r
        for r in evals.diff(
            c_inv, by="arm", baseline="base", candidate="cand", on="task", metric=None
        ).to_list("task", "status", "baseline_uid", "candidate_uid", "reason")
    }
    assert statuses["invalid_key"][2:4] == ("b_null", None)
    assert "baseline" in (statuses["invalid_key"][4] or "")

    c_ambig = dc.read_values(
        arm=["base", "base", "cand"],
        task=["t1", "t1", "t1"],
        sim=["v1", "v2", "v1"],
        session=test_session,
    )
    with pytest.warns(UserWarning, match="collapsed"):
        ambig_row = evals.diff(
            c_ambig,
            by="arm",
            baseline="base",
            candidate="cand",
            on="task",
            metric=None,
            require_equal="sim",
        ).to_list("status", "reason")[0]
    assert ambig_row[0] == "incompatible"
    assert "ambiguous duplicate" in (ambig_row[1] or "")

    c_inf = dc.read_values(
        arm=["base", "cand"],
        task=["t1", "t1"],
        limit=[float("inf"), float("inf")],
        session=test_session,
    )
    assert evals.diff(
        c_inf,
        by="arm",
        baseline="base",
        candidate="cand",
        on="task",
        metric=None,
        require_equal="limit",
    ).to_list("status", "reason") == [("matched", None)]

    with pytest.raises(ValueError, match="different arms"):
        evals.diff(
            c_inf, by="arm", baseline="base", candidate="base", on="task", metric=None
        )


def test_validate_detector_f1_polarity_missing_gold_and_sorting(test_session):
    c_zero = dc.read_values(
        pred=[False, True], gold=[True, False], session=test_session
    )
    assert evals.validate_detector(c_zero, pred="pred", gold="gold").to_list(
        "tp", "fp", "fn", "precision", "recall", "f1"
    ) == [(0, 1, 1, 0.0, 0.0, 0.0)]

    c_chk = dc.read_values(
        chk=[
            Check(
                passed=False,
                findings=[Finding(rule="openai_key", detail="sk-...")],
                source="checks.secrets",
            ),
            Check(
                passed=False,
                findings=[Finding(rule="aws_key", detail="AKIA...")],
                source="checks.secrets",
            ),
            Check(passed=True, findings=[], source="checks.secrets"),
        ],
        has_secret=[True, True, False],
        session=test_session,
    )
    assert evals.validate_detector(
        c_chk, pred="chk", gold="has_secret", positive=False
    ).to_list("tp", "tn", "fp", "fn", "precision", "recall", "f1", "cohen_kappa") == [
        (2, 1, 0, 0, 1.0, 1.0, 1.0, 1.0)
    ]

    c_mg = dc.read_values(
        pred=[True, False, True, True],
        gold=[
            Outcome(status="success"),
            Outcome(status="incomplete"),
            Outcome(status="error"),
            None,
        ],
        output={"pred": bool, "gold": Outcome | None},
        session=test_session,
    )
    assert evals.validate_detector(c_mg, pred="pred", gold="gold").to_list(
        "n", "tp", "n_missing_gold"
    ) == [(1, 1, 3)]

    c_splits = dc.read_values(
        epoch=[10, 2], pred=[True, True], gold=[True, True], session=test_session
    )
    assert list(
        evals.validate_detector(
            c_splits, pred="pred", gold="gold", split_col="epoch"
        ).to_values("split")
    ) == [2, 10]

    with pytest.raises(TypeError, match="pred"):
        evals.validate_detector(
            dc.read_values(pred=["yes"], gold=[True], session=test_session),
            pred="pred",
            gold="gold",
        )


def test_compare_attempts_mean_passk_and_preserves_excluded(test_session):
    ok, fail, inc = (
        Outcome(status="success"),
        Outcome(status="failure"),
        Outcome(status="incomplete"),
    )
    base_spec = {
        "t0": [fail, fail, inc],
        "t1": [fail] * 3,
        "t2": [ok, fail, fail],
        "t3": [fail] * 3,
        "t4": [fail] * 3,
        "t5": [ok, fail, fail],
    }
    cand_spec = {
        "t0": [ok, ok, Outcome(status="error", cause="infra.timeout")],
        "t1": [ok, ok, Outcome(status="error", cause="infra.oom")],
        "t2": [ok] * 3,
        "t3": [ok, ok, fail],
        "t4": [ok] * 3,
        "t5": [ok] * 3,
        "t_all_err": [Outcome(status="error", cause="infra.docker")] * 2,
    }
    data = [
        (f"{arm}_{tid}_{idx}", arm, _RunMeta(task_id=tid, attempt=1, epoch=1), out)
        for arm, spec in (("base", base_spec), ("cand", cand_spec))
        for tid, outs in spec.items()
        for idx, out in enumerate(outs)
    ]
    chain = _rows(("uid", "arm", "run", "outcome"), data, session=test_session)

    with pytest.raises(ValueError, match="on="):
        evals.compare(
            chain, by="arm", metric="outcome", baseline="base", attempts="mean"
        )

    cols = (
        "n",
        "mean",
        "delta",
        "delta_ci_low",
        "delta_ci_high",
        "p_value",
        "n_excluded",
        "n_unscored",
        "n_matched",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        raw = _cmp(
            chain,
            *cols,
            by="arm",
            metric="outcome",
            baseline="base",
            on="run.task_id",
            attempts="mean",
            errors="exclude",
            resamples=500,
            seed=0,
        )
    by_grp = {k: dict(zip(cols, v, strict=True)) for k, v in raw.items()}
    assert (
        by_grp["base"]["n"],
        by_grp["base"]["n_excluded"],
        by_grp["base"]["n_unscored"],
    ) == (6, 0, 1)
    assert math.isclose(by_grp["base"]["mean"], 1 / 9)
    assert (
        by_grp["cand"]["n"],
        by_grp["cand"]["n_excluded"],
        by_grp["cand"]["n_unscored"],
        by_grp["cand"]["n_matched"],
    ) == (6, 4, 0, 6)
    assert math.isclose(by_grp["cand"]["mean"], 17 / 18)
    assert math.isclose(by_grp["cand"]["delta"], 17 / 18 - 1 / 9)
    assert (
        by_grp["cand"]["delta_ci_low"]
        <= by_grp["cand"]["delta"]
        <= by_grp["cand"]["delta_ci_high"]
    )
    assert math.isclose(by_grp["cand"]["p_value"], 2 / (2**6))

    res_fail = _cmp(
        chain,
        "n",
        "n_excluded",
        "n_matched",
        by="arm",
        metric="outcome",
        baseline="base",
        on="run.task_id",
        attempts="mean",
        errors="as_failure",
        resamples=100,
        seed=0,
    )
    assert res_fail["cand"] == (7, 0, 6)

    diff_mean = {
        r[0]: r[1:]
        for r in evals.diff(
            chain,
            by="arm",
            baseline="base",
            candidate="cand",
            on="run.task_id",
            attempts="mean",
        ).to_list(
            "run_task_id",
            "status",
            "change",
            "baseline_value",
            "candidate_value",
            "delta",
            "candidate_status",
            "candidate_cause",
        )
    }
    assert diff_mean["t0"][:2] == ("matched", "improved")
    assert math.isclose(diff_mean["t0"][4], 1.0)
    assert diff_mean["t3"][:2] == ("matched", "improved")
    assert math.isclose(diff_mean["t3"][4], 2 / 3)
    assert diff_mean["t_all_err"] == (
        "candidate_only",
        None,
        None,
        None,
        None,
        "error",
        "infra.docker",
    )
    assert all(v[1] != "regressed" for v in diff_mean.values())


def test_latest_duplicate_warning_and_guards(test_session):
    t1 = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 1, 1, 11, 0, tzinfo=UTC)
    ok, fail = Outcome(status="success"), Outcome(status="failure")

    def _run(att, fin):
        return _RunMeta(task_id="t1", attempt=att, epoch=1, finished=fin)

    passk = _rows(
        ("uid", "arm", "run", "outcome"),
        [
            ("b1", "base", _run(1, t1), ok),
            ("b2", "base", _run(1, t2), fail),
            ("c1", "cand", _run(1, t1), ok),
            ("c2", "cand", _run(1, t2), ok),
        ],
        session=test_session,
    )
    with pytest.warns(
        UserWarning, match=r"collapsed 2 duplicate row\(s\).*attempts='mean'"
    ):
        evals.compare(
            passk,
            by="arm",
            metric="outcome",
            baseline="base",
            on="run.task_id",
            attempts="latest",
            resamples=50,
            seed=0,
        )

    no_fin_dups = dc.read_values(
        arm=["base", "base", "cand", "cand"],
        task=["t1", "t1", "t1", "t1"],
        score=[0.1, 0.9, 0.2, 0.8],
        session=test_session,
    )
    with pytest.warns(UserWarning, match=r"collapsed 2 duplicate row\(s\)"):
        evals.compare(
            no_fin_dups,
            by="arm",
            metric="score",
            baseline="base",
            on="task",
            attempts="latest",
            resamples=0,
        )
    with pytest.warns(UserWarning, match=r"collapsed 2 duplicate row\(s\)"):
        evals.diff(
            no_fin_dups,
            by="arm",
            baseline="base",
            candidate="cand",
            on="task",
            metric="score",
            attempts="latest",
        ).to_list()

    same_fin = dc.read_values(
        arm=["base", "base", "cand"],
        task=["t1", "t1", "t1"],
        finished=[t1, t1, t1],
        outcome=[fail, ok, ok],
        session=test_session,
    )
    with pytest.warns(UserWarning, match=r"collapsed 1 duplicate row\(s\)"):
        evals.diff(
            same_fin,
            by="arm",
            baseline="base",
            candidate="cand",
            on="task",
            metric="outcome",
            attempts="latest",
        ).to_list()

    genuine_retries = _rows(
        ("uid", "arm", "run", "outcome"),
        [
            ("b1", "base", _run(1, t1), fail),
            ("b2", "base", _run(2, t2), ok),
            ("c1", "cand", _run(1, t1), ok),
        ],
        session=test_session,
    )
    superseded_dups = _rows(
        ("arm", "run", "outcome"),
        [
            ("base", _run(1, t1), fail),
            ("base", _run(1, t1), fail),
            ("base", _run(2, t2), ok),
            ("cand", _run(1, t1), ok),
        ],
        session=test_session,
    )
    diff_fin = dc.read_values(
        arm=["base", "base", "cand"],
        task=["t1", "t1", "t1"],
        finished=[t1, t2, t1],
        outcome=[fail, ok, ok],
        session=test_session,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        for ch, on_col in (
            (genuine_retries, "run.task_id"),
            (superseded_dups, "run.task_id"),
            (diff_fin, "task"),
        ):
            evals.compare(
                ch,
                by="arm",
                metric="outcome",
                baseline="base",
                on=on_col,
                attempts="latest",
                resamples=50,
                seed=0,
            )
        evals.diff(
            diff_fin,
            by="arm",
            baseline="base",
            candidate="cand",
            on="task",
            metric="outcome",
            attempts="latest",
        ).to_list()


def test_compare_and_diff_require_equal(test_session):
    ok, fail = Outcome(status="success"), Outcome(status="failure")
    chain = _rows(
        ("arm", "task", "task_checksum", "budget", "outcome"),
        [
            ("base", "t_ok1", "chk1", 60.0, ok),
            ("base", "t_ok2", "chk2", 60.0, ok),
            ("base", "t_mismatch", "chk_old", 60.0, ok),
            ("base", "t_none", None, 60.0, ok),
            ("base", "t_nan", "chk5", 60.0, ok),
            ("cand", "t_ok1", "chk1", 60.0, fail),
            ("cand", "t_ok2", "chk2", 60.0, fail),
            ("cand", "t_mismatch", "chk_new", 60.0, fail),
            ("cand", "t_none", "chk4", 60.0, fail),
            ("cand", "t_nan", "chk5", float("nan"), fail),
        ],
        output={
            "arm": str,
            "task": str,
            "task_checksum": str | None,
            "budget": float,
            "outcome": Outcome,
        },
        session=test_session,
    )
    cmp = _cmp(
        chain,
        "n_matched",
        "n_unpaired",
        "delta",
        by="arm",
        metric="outcome",
        baseline="base",
        on="task",
        require_equal=("task_checksum", "budget"),
        resamples=100,
        seed=0,
    )
    assert cmp["base"][1] == 3
    assert cmp["cand"] == (2, 3, -1.0)

    regs = (
        evals.diff(
            chain,
            by="arm",
            baseline="base",
            candidate="cand",
            on="task",
            require_equal=("task_checksum", "budget"),
        )
        .filter(C("change") == "regressed")
        .order_by("delta")
    )
    assert list(regs.to_values("task")) == ["t_ok1", "t_ok2"]

    all_incompat = _rows(
        ("arm", "task", "checksum", "outcome"),
        [
            ("base", "t1", "a1", ok),
            ("base", "t2", "a2", ok),
            ("cand", "t1", "b1", fail),
            ("cand", "t2", "b2", fail),
        ],
        session=test_session,
    )
    cmp_none = _cmp(
        all_incompat,
        "n_matched",
        "n_unpaired",
        "delta",
        "p_value",
        "p_adj",
        by="arm",
        metric="outcome",
        baseline="base",
        on="task",
        require_equal="checksum",
        resamples=100,
        seed=0,
    )
    assert cmp_none["cand"] == (0, 2, None, None, None)

    mean_meta = _rows(
        ("arm", "task", "checksum", "outcome"),
        [
            ("base", "t_ok", "c1", fail),
            ("base", "t_ok", "c1", fail),
            ("base", "t_drift", "c2", fail),
            ("base", "t_drift", "c2", fail),
            ("cand", "t_ok", "c1", ok),
            ("cand", "t_ok", "c1", ok),
            ("cand", "t_drift", "c2", ok),
            ("cand", "t_drift", "c3", ok),
        ],
        session=test_session,
    )
    cmp_mean = _cmp(
        mean_meta,
        "n_matched",
        "n_unpaired",
        by="arm",
        metric="outcome",
        baseline="base",
        on="task",
        require_equal="checksum",
        attempts="mean",
        resamples=100,
        seed=0,
    )
    assert cmp_mean["cand"] == (1, 1)

    with pytest.raises(ValueError, match="on="):
        evals.compare(
            all_incompat,
            by="arm",
            metric="outcome",
            baseline="base",
            require_equal="checksum",
        )
    with pytest.raises(ValueError, match="baseline"):
        evals.compare(
            all_incompat,
            by="arm",
            metric="outcome",
            on="task",
            require_equal="checksum",
            resamples=50,
            seed=0,
        )
    assert (
        evals.compare(
            all_incompat,
            by="arm",
            metric="outcome",
            baseline="base",
            on="task",
            require_equal=None,
            resamples=50,
            seed=0,
        ).count()
        == 2
    )
    assert (
        evals.diff(
            all_incompat,
            by="arm",
            baseline="base",
            candidate="cand",
            on="task",
            metric=None,
            require_equal=None,
        ).count()
        == 2
    )


def test_compare_mean_keeps_max_attempt_per_epoch(test_session):
    data = []
    for i in range(4):
        tid = f"t{i}"
        err = "error" if i < 2 else "failure"
        data.extend(
            [
                (
                    "base",
                    _RunMeta(task_id=tid, attempt=1, epoch=1),
                    Outcome(status="success"),
                ),
                (
                    "cand",
                    _RunMeta(task_id=tid, attempt=1, epoch=1),
                    Outcome(status=err, cause="infra.retry"),
                ),
                (
                    "cand",
                    _RunMeta(task_id=tid, attempt=2, epoch=1),
                    Outcome(status="success"),
                ),
            ]
        )

    chain = _rows(("arm", "run", "outcome"), data, session=test_session)
    for err_policy in ("exclude", "as_failure"):
        by_grp = _cmp(
            chain,
            "mean",
            "delta",
            "n_excluded",
            "n_matched",
            by="arm",
            metric="outcome",
            baseline="base",
            on="run.task_id",
            attempts="mean",
            errors=err_policy,
            resamples=50,
            seed=0,
        )
        assert by_grp["cand"] == (1.0, 0.0, 0, 4)


def test_sign_flip_exact_with_zero_diffs_over_14_tasks(test_session):
    tasks = [f"t{i}" for i in range(20)]
    ok, fail = Outcome(status="success"), Outcome(status="failure")
    chain = dc.read_values(
        arm=["base"] * 20 + ["cand"] * 20,
        task=tasks * 2,
        outcome=[ok] * 14 + [fail] * 6 + [ok] * 20,
        session=test_session,
    )
    by_grp = _cmp(
        chain,
        "p_value",
        "n_matched",
        by="arm",
        metric="outcome",
        baseline="base",
        on="task",
        attempts="mean",
        resamples=0,
        seed=0,
    )
    assert by_grp["cand"][1] == 20
    assert math.isclose(by_grp["cand"][0], 2 / (2**6))


def test_validate_detector_balanced_accuracy_cases(test_session):
    imbalanced = dc.read_values(
        pred=[True] + [False] * 9 + [True] * 10 + [False] * 90,
        gold=[True] * 10 + [False] * 100,
        session=test_session,
    )
    acc, bacc, rec = evals.validate_detector(
        imbalanced, pred="pred", gold="gold"
    ).to_list("accuracy", "balanced_accuracy", "recall")[0]
    assert math.isclose(acc, 91 / 110)
    assert math.isclose(bacc, 0.5)
    assert math.isclose(rec, 0.1)

    all_wrong = dc.read_values(
        pred=[False, True], gold=[True, False], session=test_session
    )
    assert evals.validate_detector(all_wrong, pred="pred", gold="gold").to_list(
        "accuracy", "balanced_accuracy"
    ) == [(0.0, 0.0)]

    all_pos = dc.read_values(
        pred=[Score(passed=True), Score(passed=False), Score(verdict="abstain")],
        gold=[True, True, False],
        session=test_session,
    )
    assert evals.validate_detector(all_pos, pred="pred", gold="gold").to_list(
        "tp", "fn", "tn", "fp", "accuracy", "balanced_accuracy"
    ) == [(1, 1, 0, 0, 0.5, None)]

    all_neg = dc.read_values(
        pred=[True, False], gold=[False, False], session=test_session
    )
    assert evals.validate_detector(all_neg, pred="pred", gold="gold").to_list(
        "tp", "fn", "tn", "fp", "accuracy", "balanced_accuracy"
    ) == [(0, 0, 1, 1, 0.5, None)]

    splits = _rows(
        ("split", "pred", "gold"),
        [
            ("balanced", False, True),
            ("balanced", False, False),
            ("balanced", True, False),
            ("pos_only", False, True),
            ("pos_only", True, True),
            ("neg_only", True, False),
        ],
        session=test_session,
    )
    by_split = {
        r[0]: r[1:]
        for r in evals.validate_detector(
            splits, pred="pred", gold="gold", split_col="split", positive=False
        ).to_list("split", "accuracy", "balanced_accuracy")
    }
    assert by_split["balanced"] == (pytest.approx(2 / 3), pytest.approx(0.75))
    assert by_split["pos_only"] == (0.5, None)
    assert by_split["neg_only"] == (1.0, None)


def test_diff_full_schema_changes_and_regression_recipe(test_session):
    ok = Outcome(status="success")

    def _out(st, cs=None):
        return Outcome(status=st, cause=cs)

    chain = _rows(
        ("uid", "arm", "task", "epoch", "harness", "outcome"),
        [
            ("b_reg", "base", "t_reg", 1, "h1", ok),
            ("b_imp", "base", "t_imp", 1, "h1", _out("failure", "task.old")),
            ("b_same", "base", "t_same", 1, "h1", ok),
            ("b_err", "base", "t_err", 1, "h1", ok),
            ("b_inc", "base", "t_inc", 1, "h1", ok),
            ("b_incompat", "base", "t_incompat", 1, "h1", ok),
            ("b_only", "base", "t_base_only", 1, "h1", ok),
            ("b_inv", "base", None, 1, "h1", ok),
            ("c_reg", "cand", "t_reg", 1, "h1", _out("failure", "safety.new")),
            ("c_imp", "cand", "t_imp", 1, "h1", ok),
            ("c_same", "cand", "t_same", 1, "h1", ok),
            ("c_err", "cand", "t_err", 1, "h1", _out("error", "infra.timeout")),
            ("c_inc", "cand", "t_inc", 1, "h1", _out("incomplete")),
            ("c_incompat", "cand", "t_incompat", 1, "h2", _out("failure", "task.diff")),
            ("c_only", "cand", "t_cand_only", 1, "h1", _out("failure", "task.only")),
            ("c_inv", "cand", "", 1, "h1", _out("failure", "task.inv")),
        ],
        output={
            "uid": str,
            "arm": str,
            "task": str | None,
            "epoch": int,
            "harness": str,
            "outcome": Outcome,
        },
        session=test_session,
    )
    df = evals.diff(
        chain,
        by="arm",
        baseline="base",
        candidate="cand",
        on="task",
        require_equal="harness",
    )
    assert list(df.signals_schema.values) == [
        "task",
        "epoch",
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
    ]
    rows = {
        (r[0], r[1]): r[2:]
        for r in df.to_list(
            "task",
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
    }
    assert rows[("t_reg", "matched")] == (
        "regressed",
        1.0,
        0.0,
        -1.0,
        "b_reg",
        "c_reg",
        "success",
        "failure",
        None,
        "safety.new",
        None,
    )
    assert rows[("t_imp", "matched")][:4] == ("improved", 0.0, 1.0, 1.0)
    assert rows[("t_same", "matched")][:4] == ("same", 1.0, 1.0, 0.0)
    assert rows[("t_err", "matched")][:4] == (None, 1.0, None, None)
    assert rows[("t_err", "matched")][7:10] == ("error", None, "infra.timeout")
    assert rows[("t_inc", "matched")][:4] == (None, 1.0, None, None)
    assert rows[("t_inc", "matched")][7] == "incomplete"
    assert rows[("t_incompat", "incompatible")][:4] == (None, 1.0, 0.0, None)
    assert rows[("t_base_only", "baseline_only")][:4] == (None, 1.0, None, None)
    assert rows[("t_cand_only", "candidate_only")][:4] == (None, None, 0.0, None)
    assert (rows[(None, "invalid_key")][4], rows[(None, "invalid_key")][1]) == (
        "b_inv",
        1.0,
    )
    assert (rows[("", "invalid_key")][5], rows[("", "invalid_key")][2]) == (
        "c_inv",
        0.0,
    )
    assert df.filter(C("change") == "regressed").order_by("delta").to_list(
        "task", "change", "delta"
    ) == [("t_reg", "regressed", -1.0)]

    mean_reg_chain = _rows(
        ("arm", "task", "outcome"),
        [
            ("base", "t_bad", ok),
            ("base", "t_bad", ok),
            ("base", "t_good", _out("failure")),
            ("base", "t_good", _out("failure")),
            ("cand", "t_bad", ok),
            ("cand", "t_bad", _out("failure", "task.flaky")),
            ("cand", "t_good", ok),
            ("cand", "t_good", ok),
        ],
        session=test_session,
    )
    diff_mean = evals.diff(
        mean_reg_chain,
        by="arm",
        baseline="base",
        candidate="cand",
        on="task",
        attempts="mean",
    )
    assert "epoch" not in diff_mean.signals_schema.values
    assert diff_mean.filter(C("change") == "regressed").order_by("delta").to_list(
        "task", "change", "baseline_value", "candidate_value", "delta"
    ) == [("t_bad", "regressed", 1.0, 0.5, -0.5)]


def test_diff_regression_recipe(test_session):
    tasks = ["a_small", "z_big", "m_tie", "b_tie", "imp"]
    chain = dc.read_values(
        arm=["base"] * 5 + ["cand"] * 5,
        task=tasks * 2,
        score=[
            Score(value=v) for v in (0.6, 1.0, 0.8, 0.8, 0.2, 0.4, 0.1, 0.3, 0.3, 0.9)
        ],
        session=test_session,
    )
    regs = (
        evals.diff(
            chain,
            by="arm",
            baseline="base",
            candidate="cand",
            on="task",
            metric="score",
        )
        .filter(C("change") == "regressed")
        .order_by("delta")
    )
    assert regs.to_list("task", "change", "delta") == [
        ("z_big", "regressed", pytest.approx(-0.9)),
        ("b_tie", "regressed", pytest.approx(-0.5)),
        ("m_tie", "regressed", pytest.approx(-0.5)),
        ("a_small", "regressed", pytest.approx(-0.2)),
    ]


def test_compare_threshold_consistent_across_all_modes_and_score_override(test_session):
    chain = _rows(
        ("arm", "task", "attempt", "score"),
        [
            ("base", "t1", 1, 0.2),
            ("base", "t2", 1, 0.4),
            ("base", "t3", 1, 0.6),
            ("base", "t4", 1, 0.8),
            ("cand", "t1", 1, 0.4),
            ("cand", "t2", 1, 0.6),
            ("cand", "t3", 1, 0.8),
            ("cand", "t4", 1, 0.9),
        ],
        session=test_session,
    )
    for on_col, policy in (
        (None, "latest"),
        ("task", "latest"),
        (("task", "attempt"), "all"),
        ("task", "mean"),
    ):
        rows = _cmp(
            chain,
            "mean",
            "delta",
            by="arm",
            metric="score",
            baseline="base",
            on=on_col,
            attempts=policy,
            threshold=0.5,
            resamples=100,
            seed=0,
        )
        assert math.isclose(rows["base"][0], 0.5)
        assert math.isclose(rows["cand"][0], 0.75)
        assert math.isclose(rows["cand"][1], 0.25)

    multi_rollout = dc.read_values(
        arm=["base"] * 4 + ["cand"] * 4,
        task=["t1", "t1", "t2", "t2"] * 2,
        score=[Score(value=v) for v in (0.4, 0.4, 0.4, 0.6, 0.6, 0.6, 0.6, 0.6)],
        session=test_session,
    )
    assert _cmp(
        multi_rollout,
        "mean",
        "delta",
        by="arm",
        metric="score",
        baseline="base",
        on="task",
        attempts="mean",
        threshold=0.5,
        resamples=100,
        seed=0,
    ) == {
        "base": (pytest.approx(0.25), pytest.approx(0.0)),
        "cand": (pytest.approx(1.0), pytest.approx(0.75)),
    }

    c_score = _rows(
        ("arm", "task", "score"),
        [
            ("base", "t1", Score(value=0.3, passed=True)),
            ("base", "t2", Score(value=0.9, passed=True)),
            ("cand", "t1", Score(value=0.8, passed=False)),
            ("cand", "t2", Score(value=0.9, passed=True)),
        ],
        session=test_session,
    )
    assert _cmp(
        c_score,
        "mean",
        "delta",
        by="arm",
        metric="score",
        baseline="base",
        on="task",
        threshold=0.5,
        resamples=50,
        seed=0,
    ) == {
        "base": (pytest.approx(0.5), pytest.approx(0.0)),
        "cand": (pytest.approx(1.0), pytest.approx(0.5)),
    }

    diff_thr = {
        r[0]: r[1:]
        for r in evals.diff(
            c_score,
            by="arm",
            baseline="base",
            candidate="cand",
            on="task",
            metric="score",
            threshold=0.5,
        ).to_list(
            "task",
            "change",
            "baseline_value",
            "candidate_value",
            "delta",
            "baseline_status",
            "candidate_status",
        )
    }
    assert diff_thr["t1"] == ("improved", 0.3, 0.8, 0.5, "fail", "pass")
    assert diff_thr["t2"] == ("same", 0.9, 0.9, 0.0, "pass", "pass")


def test_compare_keyword_only_metric_continuous_paired_and_multicluster(test_session):
    chain = _rows(
        ("arm", "task", "attempt", "region", "bucket", "score"),
        [
            ("base", "t1", 1, "us", 1, 0.1),
            ("base", "t2", 1, "us", 2, 0.2),
            ("base", "t3", 1, "eu", 1, 0.3),
            ("base", "t4", 1, "eu", 2, 0.4),
            ("cand", "t1", 1, "us", 1, 0.5),
            ("cand", "t2", 1, "us", 2, 0.6),
            ("cand", "t3", 1, "eu", 1, 0.7),
            ("cand", "t4", 1, "eu", 2, 0.8),
        ],
        session=test_session,
    )
    with pytest.raises(TypeError):
        evals.compare(chain, "arm", "score")  # type: ignore[misc]

    res_all = _cmp(
        chain,
        "delta",
        "p_value",
        by="arm",
        metric="score",
        baseline="base",
        on=("task", "attempt"),
        attempts="all",
        resamples=0,
    )
    assert math.isclose(res_all["cand"][0], 0.4)
    assert math.isclose(res_all["cand"][1], 2 / 16)

    for on_col, policy in ((None, "latest"), ("task", "latest"), ("task", "mean")):
        res_cl = _cmp(
            chain,
            "delta",
            "ci_low",
            "p_value",
            by="arm",
            metric="score",
            baseline="base",
            on=on_col,
            attempts=policy,
            cluster_on=("region", "bucket"),
            resamples=100,
            seed=0,
        )
        assert math.isclose(res_cl["cand"][0], 0.4)
        assert res_cl["cand"][1] is not None and res_cl["cand"][2] is not None

    # 2 clusters x 2 tasks x 2 rollouts -> cluster-level exact p=2/2^2=0.5
    mean_cl_chain = dc.read_values(
        arm=["base"] * 8 + ["cand"] * 8,
        task=["t1", "t1", "t2", "t2", "t3", "t3", "t4", "t4"] * 2,
        cluster=["c1", "c1", "c1", "c1", "c2", "c2", "c2", "c2"] * 2,
        outcome=[Outcome(status="failure")] * 8 + [Outcome(status="success")] * 8,
        session=test_session,
    )
    mean_cl = _cmp(
        mean_cl_chain,
        "delta",
        "p_value",
        "n_matched",
        by="arm",
        metric="outcome",
        baseline="base",
        on="task",
        cluster_on="cluster",
        attempts="mean",
        resamples=200,
        seed=0,
    )
    assert mean_cl["cand"] == (1.0, 0.5, 4)

    bad_cl = dc.read_values(
        arm=["base", "cand"],
        task=["t1", "t1"],
        region=["us", "us"],
        bucket=[1, 2],
        score=[0.1, 0.9],
        session=test_session,
    )
    with pytest.raises(ValueError, match="disagree on cluster_on"):
        evals.compare(
            bad_cl,
            by="arm",
            metric="score",
            baseline="base",
            on="task",
            cluster_on=("region", "bucket"),
            resamples=50,
        )


def test_compare_continuous_score_with_passed_true_uses_sign_flip(test_session):
    tasks = [f"t{i}" for i in range(20)]
    chain = dc.read_values(
        arm=["a"] * 20 + ["b"] * 20,
        task=tasks * 2,
        score=[Score(value=0.9, passed=True)] * 20
        + [Score(value=0.5, passed=True)] * 20,
        session=test_session,
    )
    delta, ci_lo, ci_hi, p_val = _cmp(
        chain,
        "delta",
        "delta_ci_low",
        "delta_ci_high",
        "p_value",
        by="arm",
        metric="score",
        baseline="a",
        on="task",
        resamples=500,
        seed=0,
    )["b"]
    assert delta == pytest.approx(-0.4)
    assert ci_lo == pytest.approx(-0.4)
    assert ci_hi == pytest.approx(-0.4)
    assert p_val < 0.01

    bin_tasks = [f"t{i}" for i in range(10)]
    bin_chain = dc.read_values(
        arm=["a"] * 10 + ["b"] * 10,
        task=bin_tasks * 2,
        score=[Score(value=1.0, passed=True)] * 10
        + [Score(value=0.0, passed=False)] * 10,
        session=test_session,
    )
    (bin_p,) = (
        evals.compare(
            bin_chain, by="arm", metric="score", baseline="a", on="task", resamples=0
        )
        .filter(C("group") == "b")
        .to_values("p_value")
    )
    assert bin_p == pytest.approx(2 / (1 << 10))
