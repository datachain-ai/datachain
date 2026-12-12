import math
from datetime import UTC, datetime

import pytest

import datachain as dc
from datachain import evals
from datachain.checks import Check, Finding
from datachain.evals import Outcome, Score
from datachain.lib.data_model import DataModel
from datachain.lib.file import File


class _RunMeta(DataModel):
    task_id: str | None = None
    sample_id: str | None = None
    attempt: int = 1
    epoch: int = 1
    finished: datetime | None = None


def test_diff_binary_outcome_and_error_policy(test_session):
    chain = dc.read_values(
        arm=["v1"] * 6 + ["v2"] * 6,
        task=["t_reg", "t_imp", "t_same", "t_err", "t_inc", "t_none"] * 2,
        outcome=[
            # baseline v1
            Outcome(status="success"),
            Outcome(status="failure", cause="task.wrong_answer"),
            Outcome(status="success"),
            Outcome(status="success"),
            Outcome(status="success"),
            Outcome(status="success"),
            # candidate v2
            Outcome(status="failure", cause="safety.collision"),
            Outcome(status="success"),
            Outcome(status="success"),
            Outcome(status="error", cause="infra.timeout"),
            Outcome(status="incomplete"),
            None,
        ],
        output={"arm": str, "task": str, "outcome": Outcome | None},
        session=test_session,
    )

    # errors="exclude" (default): only t_reg regressed; others ignored
    regs_excl = (
        evals.diff(chain, by="arm", baseline="v1", candidate="v2", on="task")
        .filter(dc.C("change") == "regressed")
        .order_by("delta")
    )
    rows_excl = list(
        regs_excl.to_list(
            "task",
            "baseline_value",
            "candidate_value",
            "delta",
            "baseline_status",
            "candidate_status",
            "baseline_cause",
            "candidate_cause",
        )
    )
    assert rows_excl == [
        ("t_reg", 1.0, 0.0, -1.0, "success", "failure", None, "safety.collision")
    ]

    # errors="as_failure": t_err also counts as a regression with status="error"
    regs_fail = (
        evals.diff(
            chain,
            by="arm",
            baseline="v1",
            candidate="v2",
            on="task",
            errors="as_failure",
        )
        .filter(dc.C("change") == "regressed")
        .order_by("delta")
    )
    rows_fail = list(
        regs_fail.to_list(
            "task",
            "baseline_value",
            "candidate_value",
            "delta",
            "baseline_status",
            "candidate_status",
            "candidate_cause",
        )
    )
    assert rows_fail == [
        ("t_err", 1.0, 0.0, -1.0, "success", "error", "infra.timeout"),
        ("t_reg", 1.0, 0.0, -1.0, "success", "failure", "safety.collision"),
    ]


def test_diff_scores_passed_numeric_threshold_errors_and_nan(test_session):
    # 1) Explicit passed bool: only passed=True -> passed=False is a regression
    c_pf = dc.read_values(
        arm=["b", "b", "b", "c", "c", "c"],
        task=["t1", "t2", "t3", "t1", "t2", "t3"],
        score=[
            Score(value=0.9, passed=True, rationale="ok"),
            Score(value=0.9, passed=True, rationale="ok"),
            Score(value=0.2, passed=False, rationale="bad"),
            Score(value=0.8, passed=True, rationale="still ok"),
            Score(value=0.4, passed=False, rationale="broke"),
            Score(value=0.1, passed=False, rationale="still bad"),
        ],
        session=test_session,
    )
    pf_rows = list(
        evals.diff(
            c_pf, by="arm", baseline="b", candidate="c", on="task", metric="score"
        )
        .filter(dc.C("change") == "regressed")
        .order_by("delta")
        .to_list(
            "task", "delta", "baseline_status", "candidate_status", "candidate_cause"
        )
    )
    assert len(pf_rows) == 1
    assert pf_rows[0][0] == "t2"
    assert math.isclose(pf_rows[0][1], -0.5)
    assert pf_rows[0][2:] == ("pass", "fail", "broke")

    # 2) Numeric Score(value=...) without passed, plus error / NaN / None
    c_num = dc.read_values(
        arm=["b"] * 6 + ["c"] * 6,
        task=["t_big", "t_small", "t_one_to_half", "t_err", "t_nan", "t_none"] * 2,
        score=[
            Score(value=0.9),
            Score(value=0.6),
            Score(value=1.0),
            Score(value=0.8),
            Score(value=0.8),
            Score(value=0.8),
            Score(value=0.2),  # delta -0.7
            Score(value=0.4),  # delta -0.2
            Score(value=0.5),  # delta -0.5 (1.0 has passed=True, 0.5 has passed=None)
            Score(error="judge_500"),
            Score(value=float("nan")),
            Score(value=None),
        ],
        session=test_session,
    )
    num_rows = list(
        evals.diff(
            c_num, by="arm", baseline="b", candidate="c", on="task", metric="score"
        )
        .filter(dc.C("change") == "regressed")
        .order_by("delta")
        .to_list("task", "baseline_value", "candidate_value", "delta")
    )
    # Ordered by worst delta first
    assert [r[0] for r in num_rows] == ["t_big", "t_one_to_half", "t_small"]
    assert math.isclose(num_rows[0][3], -0.7)
    assert math.isclose(num_rows[1][3], -0.5)
    assert math.isclose(num_rows[2][3], -0.2)

    # With errors="as_failure", t_err also shows up (0.8 -> 0.0, delta=-0.8)
    num_err_rows = list(
        evals.diff(
            c_num,
            by="arm",
            baseline="b",
            candidate="c",
            on="task",
            metric="score",
            errors="as_failure",
        )
        .filter(dc.C("change") == "regressed")
        .order_by("delta")
        .to_list("task", "candidate_status", "candidate_cause")
    )
    assert num_err_rows[0] == ("t_err", "error", "judge_500")

    # 3) Threshold mode: only crossings (>= threshold -> < threshold)
    c_thr = dc.read_values(
        arm=["b", "b", "b", "c", "c", "c"],
        task=[
            "above_both",
            "crossed",
            "below_both",
            "above_both",
            "crossed",
            "below_both",
        ],
        score=[
            Score(value=0.9),
            Score(value=0.6),
            Score(value=0.4),
            Score(value=0.7),
            Score(value=0.4),
            Score(value=0.1),
        ],
        session=test_session,
    )
    thr_rows = list(
        evals.diff(
            c_thr,
            by="arm",
            baseline="b",
            candidate="c",
            on="task",
            metric="score",
            threshold=0.5,
        )
        .filter(dc.C("change") == "regressed")
        .order_by("delta")
        .to_list("task", "baseline_status", "candidate_status")
    )
    assert thr_rows == [("crossed", "pass", "fail")]


def test_diff_check_metric_includes_finding_rules(test_session):
    chain = dc.read_values(
        arm=["b", "c"],
        task=["t1", "t1"],
        chk=[
            Check(passed=True, findings=[], source="checks.secrets"),
            Check(
                passed=False,
                findings=[Finding(rule="openai_key", detail="sk-...", offset=0)],
                source="checks.secrets",
            ),
        ],
        session=test_session,
    )
    rows = list(
        evals.diff(
            chain, by="arm", baseline="b", candidate="c", on="task", metric="chk"
        )
        .filter(dc.C("change") == "regressed")
        .to_list("task", "baseline_status", "candidate_status", "candidate_cause")
    )
    assert rows == [("t1", "pass", "fail", "openai_key")]


def test_diff_multikey_attempts_latest_and_all(test_session):
    t1 = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 1, 1, 11, 0, tzinfo=UTC)
    t3 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)

    chain = dc.read_values(
        uid=["b1", "b2", "b3", "c1", "c2", "c3", "c4"],
        arm=["base", "base", "base", "cand", "cand", "cand", "cand"],
        run=[
            # base: (tA, s1) epoch 1 attempt 1 fail, attempt 2 pass -> latest is pass
            _RunMeta(task_id="tA", sample_id="s1", attempt=1, epoch=1, finished=t1),
            _RunMeta(task_id="tA", sample_id="s1", attempt=2, epoch=1, finished=t2),
            # base: (tA, s1) epoch 2 attempt 1 pass -> latest is pass
            _RunMeta(task_id="tA", sample_id="s1", attempt=1, epoch=2, finished=t1),
            # cand: (tA, s1) epoch 1 attempt 2 ties broken by finished (t3 wins -> pass)
            _RunMeta(task_id="tA", sample_id="s1", attempt=1, epoch=1, finished=t1),
            _RunMeta(task_id="tA", sample_id="s1", attempt=2, epoch=1, finished=t2),
            _RunMeta(task_id="tA", sample_id="s1", attempt=2, epoch=1, finished=t3),
            # cand: (tA, s1) epoch 2 attempt 1 fail -> regression in epoch 2!
            _RunMeta(task_id="tA", sample_id="s1", attempt=1, epoch=2, finished=t1),
        ],
        outcome=[
            Outcome(status="failure"),
            Outcome(status="success"),
            Outcome(status="success"),
            Outcome(status="success"),
            Outcome(status="failure", cause="task.flaky"),
            Outcome(status="success"),
            Outcome(status="failure", cause="task.timeout"),
        ],
        session=test_session,
    )

    # attempts="latest": epoch 1 recovered on finished=t3, only epoch 2 regressed
    with pytest.warns(UserWarning, match="collapsed"):
        regs_latest = evals.diff(
            chain,
            by="arm",
            baseline="base",
            candidate="cand",
            on=("run.task_id", "run.sample_id"),
            attempts="latest",
        ).filter(dc.C("change") == "regressed")
    rows_latest = list(
        regs_latest.to_list(
            "run_task_id",
            "run_sample_id",
            "epoch",
            "baseline_uid",
            "candidate_uid",
            "candidate_cause",
        )
    )
    assert rows_latest == [("tA", "s1", 2, "b3", "c4", "task.timeout")]

    # attempts="all" without attempt key -> ValueError
    with pytest.raises(ValueError, match="attempt"):
        evals.diff(
            chain,
            by="arm",
            baseline="base",
            candidate="cand",
            on=("run.task_id", "run.sample_id"),
            attempts="all",
        )

    # attempts="all" with duplicate key in cand -> ValueError
    with pytest.raises(ValueError, match="1:1"):
        evals.diff(
            chain,
            by="arm",
            baseline="base",
            candidate="cand",
            on=("run.task_id", "run.sample_id", "run.epoch", "run.attempt"),
            attempts="all",
        )

    # Clean 1:1 chain for attempts="all"
    clean = dc.read_values(
        arm=["base", "base", "cand", "cand"],
        run=[
            _RunMeta(task_id="tA", sample_id="s1", attempt=1),
            _RunMeta(task_id="tA", sample_id="s1", attempt=2),
            _RunMeta(task_id="tA", sample_id="s1", attempt=1),
            _RunMeta(task_id="tA", sample_id="s1", attempt=2),
        ],
        outcome=[
            Outcome(status="success"),
            Outcome(status="success"),
            Outcome(status="failure", cause="task.err1"),
            Outcome(status="success"),
        ],
        session=test_session,
    )
    regs_all = evals.diff(
        clean,
        by="arm",
        baseline="base",
        candidate="cand",
        on=("run.task_id", "run.sample_id", "run.attempt"),
        attempts="all",
    ).filter(dc.C("change") == "regressed")
    assert list(regs_all.to_list("run_task_id", "run_sample_id", "run_attempt")) == [
        ("tA", "s1", 1)
    ]


def test_diff_empty_string_and_none_on_key_guard(test_session):
    chain = dc.read_values(
        arm=["b", "b", "b", "c", "c", "c"],
        task=["t1", "", None, "t1", "", None],
        outcome=[
            Outcome(status="success"),
            Outcome(status="success"),
            Outcome(status="success"),
            Outcome(status="success"),
            Outcome(status="failure"),
            Outcome(status="failure"),
        ],
        output={"arm": str, "task": str | None, "outcome": Outcome},
        session=test_session,
    )
    regs = evals.diff(chain, by="arm", baseline="b", candidate="c", on="task").filter(
        dc.C("change") == "regressed"
    )
    # "" and None must NOT collapse into pairs and trigger fake regressions
    assert list(regs.to_list("task")) == []

    with pytest.raises(ValueError, match="on"):
        evals.diff(chain, by="arm", baseline="b", candidate="c", on="")
    with pytest.raises(ValueError, match="on"):
        evals.diff(chain, by="arm", baseline="b", candidate="c", on=())


def test_diff_empty_chain_no_regressions_and_missing_arms(test_session):
    # 1) Empty chain returns empty DataChain with full expected schema
    empty = dc.read_records(
        [],
        schema={"uid": str, "arm": str, "task": str, "epoch": int, "outcome": Outcome},
        session=test_session,
    )
    regs_empty = evals.diff(
        empty, by="arm", baseline="b", candidate="c", on="task"
    ).filter(dc.C("change") == "regressed")
    assert regs_empty.count() == 0
    expected_cols = {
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
    }
    assert set(regs_empty.signals_schema.values) - {"sys"} == expected_cols

    # 2) Non-empty chain with no regressions returns empty DataChain with diff schema
    no_reg = dc.read_values(
        arm=["b", "c"],
        task=["t1", "t1"],
        outcome=[Outcome(status="success"), Outcome(status="success")],
        session=test_session,
    )
    regs_none = evals.diff(
        no_reg, by="arm", baseline="b", candidate="c", on="task"
    ).filter(dc.C("change") == "regressed")
    assert regs_none.count() == 0
    assert set(regs_none.signals_schema.values) - {"sys"} == expected_cols - {"epoch"}

    # 3) Missing baseline or candidate raises ValueError
    with pytest.raises(ValueError, match="baseline"):
        evals.diff(no_reg, by="arm", baseline="missing", candidate="c", on="task")
    with pytest.raises(ValueError, match="candidate"):
        evals.diff(no_reg, by="arm", baseline="b", candidate="missing", on="task")


def test_diff_end_to_end_trace_candidate_uid(test_session):
    chain = dc.read_values(
        uid=["u_b1", "u_b2", "u_c1", "u_c2"],
        arm=["base", "base", "cand", "cand"],
        task=["t1", "t2", "t1", "t2"],
        outcome=[
            Outcome(status="success"),
            Outcome(status="success"),
            Outcome(status="success"),
            Outcome(status="failure", cause="task.assertion"),
        ],
        artifact=[
            File(source="s3://evals", path="base/t1.json", etag="eb1", size=10),
            File(source="s3://evals", path="base/t2.json", etag="eb2", size=20),
            File(source="s3://evals", path="cand/t1.json", etag="ec1", size=11),
            File(source="s3://evals", path="cand/t2.json", etag="ec2", size=22),
        ],
        session=test_session,
    )

    regs = evals.diff(
        chain, by="arm", baseline="base", candidate="cand", on="task"
    ).filter(dc.C("change") == "regressed")
    cand_uids = list(regs.to_values("candidate_uid"))
    assert cand_uids == ["u_c2"]

    matched = list(
        chain.filter(dc.C("uid").in_(cand_uids)).to_list(
            "uid", "artifact.source", "artifact.path", "artifact.etag", "artifact.size"
        )
    )
    assert matched == [("u_c2", "s3://evals", "cand/t2.json", "ec2", 22)]


def test_compare_and_diff_pass_vs_over_budget_orthogonality(test_session):
    # Harbor: AgentTimeoutError (Outcome error) + verifier reward=1.0 (Score pass).
    tasks = [f"t{i}" for i in range(8)]
    base_outcomes = [Outcome(status="success")] * 8
    cand_outcomes = [Outcome(status="success")] * 2 + [
        Outcome(status="error", cause="infra.agent_timeout")
    ] * 6
    base_scores = [Score(value=1.0, passed=True)] * 8
    cand_scores = [Score(value=1.0, passed=True)] * 8

    chain = dc.read_values(
        arm=["base"] * 8 + ["cand"] * 8,
        task=tasks * 2,
        outcome=base_outcomes + cand_outcomes,
        score=base_scores + cand_scores,
        session=test_session,
    )

    # On verifier score: 100% pass for both arms, 0 regressions
    cmp_score = {
        r[0]: (r[1], r[2], r[3], r[4])
        for r in evals.compare(
            chain,
            by="arm",
            metric="score",
            baseline="base",
            on="task",
            resamples=200,
            seed=0,
        ).to_list("group", "mean", "delta", "p_value", "n_matched")
    }
    assert cmp_score["cand"] == (1.0, 0.0, 1.0, 8)
    assert (
        evals.diff(
            chain,
            by="arm",
            baseline="base",
            candidate="cand",
            on="task",
            metric="score",
        )
        .filter(dc.C("change") == "regressed")
        .count()
        == 0
    )

    # On outcome with errors="exclude": 6 timeouts excluded (n_excluded=6), n_matched=2
    cmp_excl = {
        r[0]: (r[1], r[2], r[3])
        for r in evals.compare(
            chain,
            by="arm",
            metric="outcome",
            baseline="base",
            on="task",
            errors="exclude",
            resamples=200,
            seed=0,
        ).to_list("group", "n", "n_excluded", "n_matched")
    }
    assert cmp_excl["cand"] == (2, 6, 2)

    # Outcome with errors="as_failure": OVER-BUDGET caught by McNemar + CI + diff
    cmp_fail = {
        r[0]: {
            "mean": r[1],
            "delta": r[2],
            "ci_lo": r[3],
            "ci_hi": r[4],
            "p_value": r[5],
            "n_matched": r[6],
        }
        for r in evals.compare(
            chain,
            by="arm",
            metric="outcome",
            baseline="base",
            on="task",
            errors="as_failure",
            resamples=500,
            seed=0,
        ).to_list(
            "group",
            "mean",
            "delta",
            "delta_ci_low",
            "delta_ci_high",
            "p_value",
            "n_matched",
        )
    }
    assert math.isclose(cmp_fail["cand"]["mean"], 0.25)
    assert math.isclose(cmp_fail["cand"]["delta"], -0.75)
    assert (
        cmp_fail["cand"]["ci_lo"]
        <= cmp_fail["cand"]["delta"]
        <= cmp_fail["cand"]["ci_hi"]
    )
    assert math.isclose(cmp_fail["cand"]["p_value"], 2.0 * (0.5**6), rel_tol=1e-9)
    assert cmp_fail["cand"]["n_matched"] == 8

    regs_fail = evals.diff(
        chain,
        by="arm",
        baseline="base",
        candidate="cand",
        on="task",
        metric="outcome",
        errors="as_failure",
    ).filter(dc.C("change") == "regressed")
    assert regs_fail.count() == 6
    assert set(regs_fail.to_values("candidate_cause")) == {"infra.agent_timeout"}


def test_compare_paired_edge_cases_empty_on_and_missing_baseline(test_session):
    chain = dc.read_values(
        arm=["base", "cand"],
        task=["t1", "t1"],
        score=[Score(passed=True), Score(passed=False)],
        session=test_session,
    )
    with pytest.raises(ValueError, match="on"):
        evals.compare(chain, by="arm", metric="score", baseline="base", on="")
    with pytest.raises(ValueError, match="on"):
        evals.compare(chain, by="arm", metric="score", baseline="base", on=())
    with pytest.raises(ValueError, match="baseline"):
        evals.compare(chain, by="arm", metric="score", baseline="nope", on="task")


# ---------------------------------------------------------------------------
# Stage 2 bug-hunt regressions (#1-#15)
# ---------------------------------------------------------------------------


class _UnionA(DataModel):
    name: str


class _UnionB(DataModel):
    other: int


class _NestedID(DataModel):
    ID: str


def test_bughunt_invalid_epoch_attempt_raises_value_error(test_session):
    # #1: invalid epoch/attempt string must raise ValueError naming col & value
    chain = dc.read_values(
        arm=["base", "cand"],
        task=["t1", "t1"],
        epoch=["oops", "1"],
        score=[Score(passed=True), Score(passed=False)],
        session=test_session,
    )
    with pytest.raises(ValueError, match=r"epoch.*oops"):
        evals.compare(chain, by="arm", metric="score", baseline="base", on="task")
    with pytest.raises(ValueError, match=r"epoch.*oops"):
        evals.diff(
            chain,
            by="arm",
            baseline="base",
            candidate="cand",
            on="task",
            metric="score",
        )


def test_bughunt_order_by_delta_limit_and_tie_determinism(test_session):
    # #2: 1-line regression recipe orders by worst delta first regardless of key order
    chain = dc.read_values(
        arm=["b", "b", "b", "c", "c", "c"],
        task=["a_small", "z_big", "m_imp", "a_small", "z_big", "m_imp"],
        val=[0.5, 1.0, 0.2, 0.3, 0.1, 0.9],
        session=test_session,
    )
    regs = (
        evals.diff(
            chain, by="arm", baseline="b", candidate="c", on="task", metric="val"
        )
        .filter(dc.C("change") == "regressed")
        .order_by("delta")
    )
    assert list(regs.to_list("task", "change", "delta")) == [
        ("z_big", "regressed", pytest.approx(-0.9)),
        ("a_small", "regressed", pytest.approx(-0.2)),
    ]

    # #4: tied attempt & finished=None is deterministic regardless of input order
    fwd = dc.read_values(
        arm=["b", "c", "c"],
        task=["t1", "t1", "t1"],
        attempt=[1, 1, 1],
        outcome=[
            Outcome(status="success"),
            Outcome(status="success"),
            Outcome(status="failure"),
        ],
        session=test_session,
    )
    rev = dc.read_values(
        arm=["b", "c", "c"],
        task=["t1", "t1", "t1"],
        attempt=[1, 1, 1],
        outcome=[
            Outcome(status="success"),
            Outcome(status="failure"),
            Outcome(status="success"),
        ],
        session=test_session,
    )
    with pytest.warns(UserWarning, match="collapsed"):
        r_fwd = list(
            evals.diff(fwd, by="arm", baseline="b", candidate="c", on="task")
            .filter(dc.C("change") == "regressed")
            .to_list("task", "delta")
        )
    with pytest.warns(UserWarning, match="collapsed"):
        r_rev = list(
            evals.diff(rev, by="arm", baseline="b", candidate="c", on="task")
            .filter(dc.C("change") == "regressed")
            .to_list("task", "delta")
        )
    assert r_fwd == r_rev


def test_bughunt_epoch_collision_and_canonical_attempt_all(test_session):
    # #3: top-level epoch=99 + run.epoch in (1, 2) -> both epoch and run_epoch emitted
    chain = dc.read_values(
        arm=["b", "b", "c", "c"],
        task=["x", "x", "x", "x"],
        epoch=[99, 99, 99, 99],
        run=[
            _RunMeta(task_id="x", attempt=1, epoch=1),
            _RunMeta(task_id="x", attempt=1, epoch=2),
            _RunMeta(task_id="x", attempt=1, epoch=1),
            _RunMeta(task_id="x", attempt=1, epoch=2),
        ],
        outcome=[
            Outcome(status="success"),
            Outcome(status="success"),
            Outcome(status="failure"),
            Outcome(status="failure"),
        ],
        session=test_session,
    )
    regs = evals.diff(
        chain, by="arm", baseline="b", candidate="c", on=("task", "epoch")
    ).filter(dc.C("change") == "regressed")
    assert list(regs.to_list("task", "epoch", "run_epoch")) == [
        ("x", 99, 1),
        ("x", 99, 2),
    ]

    # #6: canonical run.attempt required under attempts="all"
    c_att = dc.read_values(
        arm=["b", "c"],
        task=["t1", "t1"],
        attempt=[1, 1],
        run=[_RunMeta(task_id="t1", attempt=1), _RunMeta(task_id="t1", attempt=2)],
        outcome=[Outcome(status="success"), Outcome(status="failure")],
        session=test_session,
    )
    with pytest.raises(ValueError, match=r"run\.attempt"):
        evals.diff(
            c_att,
            by="arm",
            baseline="b",
            candidate="c",
            on=("task", "attempt"),
            attempts="all",
        )
    assert (
        evals.diff(
            c_att,
            by="arm",
            baseline="b",
            candidate="c",
            on=("task", "run.attempt"),
            attempts="all",
        )
        .filter(dc.C("change") == "regressed")
        .count()
        == 0
    )


def test_bughunt_int_finished_precision_and_int_metric_precision(test_session):
    # #5: nanosecond int finished timestamps keep exact int ordering
    c_fin = dc.read_values(
        arm=["b", "c", "c"],
        task=["t1", "t1", "t1"],
        attempt=[1, 1, 1],
        finished=[
            1_800_000_000_000_000_000,
            1_800_000_000_000_000_001,
            1_800_000_000_000_000_000,
        ],
        outcome=[
            Outcome(status="success"),
            Outcome(status="failure"),
            Outcome(status="success"),
        ],
        session=test_session,
    )
    with pytest.warns(UserWarning, match="collapsed"):
        assert (
            evals.diff(c_fin, by="arm", baseline="b", candidate="c", on="task")
            .filter(dc.C("change") == "regressed")
            .count()
            == 1
        )

    # #11: large int metric preserves exact comparison and delta=-1.0
    c_int = dc.read_values(
        arm=["b", "c"],
        task=["t1", "t1"],
        metric_i=[9007199254740993, 9007199254740992],
        session=test_session,
    )
    rows = list(
        evals.diff(
            c_int, by="arm", baseline="b", candidate="c", on="task", metric="metric_i"
        )
        .filter(dc.C("change") == "regressed")
        .to_list("task", "delta")
    )
    assert rows == [("t1", -1.0)]


def test_bughunt_case_insensitive_collisions_unions_and_alias_paths(test_session):
    # #7: case-insensitive collision with output column and normalized keys
    c_case = dc.read_values(
        arm=["b", "c"],
        Delta=["t1", "t1"],
        outcome=[Outcome(status="success"), Outcome(status="failure")],
        session=test_session,
    )
    with pytest.raises(ValueError, match="collide"):
        evals.diff(c_case, by="arm", baseline="b", candidate="c", on="Delta")

    c_norm = dc.read_values(
        arm=["b", "c"],
        a=[_NestedID(ID="x"), _NestedID(ID="x")],
        a_id=["y", "y"],
        outcome=[Outcome(status="success"), Outcome(status="failure")],
        session=test_session,
    )
    with pytest.raises(ValueError, match="collide"):
        evals.diff(c_norm, by="arm", baseline="b", candidate="c", on=("a.ID", "a_id"))

    # #8: scalar union key int | str works in diff()
    c_union = dc.read_values(
        arm=["b", "b", "c", "c"],
        k=[7, "7", 7, "7"],
        outcome=[
            Outcome(status="success"),
            Outcome(status="success"),
            Outcome(status="failure"),
            Outcome(status="failure"),
        ],
        output={"arm": str, "k": int | str, "outcome": Outcome},
        session=test_session,
    )
    union_keys = list(
        evals.diff(c_union, by="arm", baseline="b", candidate="c", on="k")
        .filter(dc.C("change") == "regressed")
        .to_values("k")
    )
    assert set(union_keys) == {7, "7"}

    # #9: equivalent union paths ("u.name", "u._UnionA.name") do not raise IndexError
    c_alias = dc.read_values(
        arm=["b", "c"],
        u=[_UnionA(name="x"), _UnionA(name="x")],
        outcome=[Outcome(status="success"), Outcome(status="failure")],
        output={"arm": str, "u": _UnionA | _UnionB, "outcome": Outcome},
        session=test_session,
    )
    alias_rows = list(
        evals.diff(
            c_alias,
            by="arm",
            baseline="b",
            candidate="c",
            on=("u.name", "u._UnionA.name"),
        )
        .filter(dc.C("change") == "regressed")
        .to_list("u_name", "u__UnionA_name")
    )
    assert alias_rows == [("x", "x")]


def test_bughunt_unrelated_arm_threshold_nan_unhashable_passed_and_nullable_uid(
    test_session,
):
    # #10: unrelated third arm with unsupported metric type is skipped
    c_third = dc.read_values(
        arm=["b", "c", "other"],
        task=["t1", "t1", "t1"],
        m=[True, False, "out of scope"],
        output={"arm": str, "task": str, "m": bool | str},
        session=test_session,
    )
    assert list(
        evals.diff(
            c_third, by="arm", baseline="b", candidate="c", on="task", metric="m"
        )
        .filter(dc.C("change") == "regressed")
        .to_list("task", "delta")
    ) == [("t1", -1.0)]

    # #12: threshold=NaN / inf rejected upfront in compare() and diff()
    for bad_thr in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="threshold"):
            evals.compare(c_third, by="arm", metric="m", threshold=bad_thr)
        with pytest.raises(ValueError, match="threshold"):
            evals.diff(
                c_third,
                by="arm",
                baseline="b",
                candidate="c",
                on="task",
                metric="m",
                threshold=bad_thr,
            )

    # #13: explicit Score.passed takes precedence even when value is NaN
    c_passed = dc.read_values(
        arm=["b", "c"],
        task=["t1", "t1"],
        score=[
            Score(value=0.5, passed=True),
            Score(value=float("nan"), passed=False),
        ],
        session=test_session,
    )
    assert list(
        evals.diff(
            c_passed, by="arm", baseline="b", candidate="c", on="task", metric="score"
        )
        .filter(dc.C("change") == "regressed")
        .to_list("task", "baseline_value", "candidate_value")
    ) == [("t1", 0.5, 0.0)]

    # #14: unhashable list/dict key fails upfront even on empty chain
    empty_list = dc.read_records(
        [],
        schema={"arm": str, "tags": list[str], "outcome": Outcome},
        session=test_session,
    )
    with pytest.raises(TypeError, match="tags"):
        evals.diff(empty_list, by="arm", baseline="b", candidate="c", on="tags")
    with pytest.raises(TypeError, match="tags"):
        evals.compare(empty_list, by="arm", metric="outcome", on="tags")

    # #15: nullable uid preserves regression row; filtering None yields valid uids
    c_null_uid = dc.read_values(
        uid=["u_b1", "u_b2", "u_c1", None],
        arm=["b", "b", "c", "c"],
        task=["t1", "t2", "t1", "t2"],
        outcome=[
            Outcome(status="success"),
            Outcome(status="success"),
            Outcome(status="failure"),
            Outcome(status="failure"),
        ],
        artifact=[
            File(source="s3://evals", path="b1.json", etag="e1", size=1),
            File(source="s3://evals", path="b2.json", etag="e2", size=2),
            File(source="s3://evals", path="c1.json", etag="e3", size=3),
            File(source="s3://evals", path="c2.json", etag="e4", size=4),
        ],
        output={
            "uid": str | None,
            "arm": str,
            "task": str,
            "outcome": Outcome,
            "artifact": File,
        },
        session=test_session,
    )
    regs_nu = evals.diff(
        c_null_uid, by="arm", baseline="b", candidate="c", on="task"
    ).filter(dc.C("change") == "regressed")
    assert list(regs_nu.to_list("task", "candidate_uid")) == [
        ("t1", "u_c1"),
        ("t2", None),
    ]
    valid_uids = [u for u in regs_nu.to_values("candidate_uid") if u is not None]
    assert list(
        c_null_uid.filter(dc.C("uid").in_(valid_uids)).to_values("artifact.path")
    ) == ["c1.json"]


def test_r2_diff_threshold_consistent_across_attempt_modes_and_compare_empty_baseline(
    test_session,
):
    # 1. diff() keeps raw units across latest/all/mean with threshold
    chain = dc.read_values(
        arm=["base"] * 5 + ["cand"] * 5,
        task=["t_both_pass", "t_reg", "t_imp", "t_both_fail", None] * 2,
        attempt=[1] * 10,
        score=[
            Score(value=0.9),
            Score(value=0.9),
            Score(value=0.3),
            Score(value=0.4),
            Score(value=0.9),
            Score(value=0.6),
            Score(value=0.4),
            Score(value=0.8),
            Score(value=0.1),
            Score(value=0.2),
        ],
        output={"arm": str, "task": str | None, "attempt": int, "score": Score},
        session=test_session,
    )
    cols = (
        "task",
        "status",
        "change",
        "baseline_value",
        "candidate_value",
        "delta",
        "baseline_status",
        "candidate_status",
    )
    by_mode = {}
    for on_col, policy in (
        ("task", "latest"),
        (("task", "attempt"), "all"),
        ("task", "mean"),
    ):
        d = evals.diff(
            chain,
            by="arm",
            baseline="base",
            candidate="cand",
            on=on_col,
            metric="score",
            attempts=policy,
            threshold=0.5,
        )
        rows = list(d.to_list(*cols))
        by_mode[policy] = rows
        reg_rows = list(
            d.filter(dc.C("change") == "regressed")
            .order_by("delta")
            .to_list("task", "baseline_value", "candidate_value", "delta")
        )
        assert reg_rows == [("t_reg", 0.9, 0.4, pytest.approx(-0.5))]

    assert by_mode["latest"] == by_mode["all"] == by_mode["mean"]
    by_task = {(r[0], r[1]): r[2:] for r in by_mode["mean"]}
    assert by_task[("t_both_pass", "matched")] == (
        "same",
        0.9,
        0.6,
        pytest.approx(-0.3),
        "pass",
        "pass",
    )
    assert by_task[("t_reg", "matched")] == (
        "regressed",
        0.9,
        0.4,
        pytest.approx(-0.5),
        "pass",
        "fail",
    )
    assert by_task[("t_imp", "matched")] == (
        "improved",
        0.3,
        0.8,
        pytest.approx(0.5),
        "fail",
        "pass",
    )
    assert by_task[("t_both_fail", "matched")] == (
        "same",
        0.4,
        0.1,
        pytest.approx(-0.3),
        "fail",
        "fail",
    )
    inv_rows = {r[2:] for r in by_mode["mean"] if r[1] == "invalid_key"}
    assert inv_rows == {
        (None, 0.9, None, None, "pass", None),
        (None, None, 0.2, None, None, "fail"),
    }

    # Explicit Score.passed without threshold also aligns between latest/all/mean
    c_passed = dc.read_values(
        arm=["b", "c"],
        task=["t1", "t1"],
        attempt=[1, 1],
        score=[Score(value=0.9, passed=True), Score(value=0.6, passed=True)],
        session=test_session,
    )
    for on_col, policy in (
        ("task", "latest"),
        (("task", "attempt"), "all"),
        ("task", "mean"),
    ):
        row = evals.diff(
            c_passed,
            by="arm",
            baseline="b",
            candidate="c",
            on=on_col,
            metric="score",
            attempts=policy,
        ).to_list("change", "baseline_value", "candidate_value", "delta")
        assert row == [("same", 0.9, 0.6, pytest.approx(-0.3))]

    # Multi-rollout attempts="mean" uses pass rate for change and keeps raw means
    multi = dc.read_values(
        arm=["b"] * 9 + ["c"] * 12,
        task=(
            ["t_same_all_pass"] * 2
            + ["t_imp_rate"] * 2
            + ["t_reg_rate"] * 2
            + ["t_eq_ratio"] * 3
            + ["t_same_all_pass"] * 2
            + ["t_imp_rate"] * 2
            + ["t_reg_rate"] * 2
            + ["t_eq_ratio"] * 6
        ),
        score=[
            # base
            0.9,
            0.7,  # 2/2 pass, mean 0.8
            0.9,
            0.4,  # 1/2 pass, mean 0.65
            0.6,
            0.6,  # 2/2 pass, mean 0.60
            0.9,
            0.4,
            0.4,  # 1/3 pass, mean 1.7/3
            # cand
            0.6,
            0.6,  # 2/2 pass, mean 0.60 -> same despite delta=-0.2
            0.6,
            0.6,  # 2/2 pass, mean 0.60 -> improved (0.5 -> 1.0) despite delta=-0.05
            0.9,
            0.4,  # 1/2 pass, mean 0.65 -> regressed (1.0 -> 0.5) despite delta=+0.05
            0.6,
            0.6,
            0.4,
            0.4,
            0.4,
            0.4,  # 2/6 pass -> exact 1/3 == 2/6 -> same
        ],
        session=test_session,
    )
    multi_rows = {
        r[0]: r[1:]
        for r in evals.diff(
            multi,
            by="arm",
            baseline="b",
            candidate="c",
            on="task",
            metric="score",
            attempts="mean",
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
    assert multi_rows["t_same_all_pass"] == (
        "same",
        pytest.approx(0.8),
        pytest.approx(0.6),
        pytest.approx(-0.2),
        "pass",
        "pass",
    )
    assert multi_rows["t_imp_rate"] == (
        "improved",
        pytest.approx(0.65),
        pytest.approx(0.60),
        pytest.approx(-0.05),
        None,
        "pass",
    )
    assert multi_rows["t_reg_rate"] == (
        "regressed",
        pytest.approx(0.60),
        pytest.approx(0.65),
        pytest.approx(0.05),
        "pass",
        None,
    )
    assert multi_rows["t_eq_ratio"][0] == "same"
    assert evals.diff(
        multi,
        by="arm",
        baseline="b",
        candidate="c",
        on="task",
        metric="score",
        attempts="mean",
        threshold=0.5,
    ).filter(dc.C("change") == "regressed").order_by("delta").to_list(
        "task", "change"
    ) == [("t_reg_rate", "regressed")]

    # 2. compare() on empty chain with baseline= returns empty 0-row DataChain
    empty = dc.read_records(
        [],
        schema={"arm": str, "task": str, "attempt": int, "outcome": Outcome},
        session=test_session,
    )
    expected_cmp_cols = {
        "group",
        "n",
        "mean",
        "ci_low",
        "ci_high",
        "delta",
        "delta_ci_low",
        "delta_ci_high",
        "p_value",
        "p_adj",
        "n_excluded",
        "n_unscored",
        "n_unpaired",
        "n_matched",
    }
    for kw in (
        {"baseline": "b"},
        {"baseline": "b", "on": "task", "attempts": "latest"},
        {"baseline": "b", "on": ("task", "attempt"), "attempts": "all"},
        {"baseline": "b", "on": "task", "attempts": "mean"},
    ):
        res = evals.compare(empty, by="arm", metric="outcome", **kw)
        assert res.count() == 0
        assert set(res.signals_schema.values) - {"sys"} == expected_cmp_cols

    # Non-empty chain with missing baseline still raises ValueError
    non_empty = dc.read_values(
        arm=["c"],
        task=["t1"],
        outcome=[Outcome(status="success")],
        session=test_session,
    )
    with pytest.raises(ValueError, match="baseline"):
        evals.compare(non_empty, by="arm", metric="outcome", baseline="b", on="task")
