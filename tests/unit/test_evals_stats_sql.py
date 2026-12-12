from datetime import UTC, datetime
from typing import Literal

import numpy as np
import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.engine.default import DefaultDialect
from sqlalchemy.sql import visitors

import datachain as dc
from datachain import C, evals
from datachain.checks import Check, Finding
from datachain.evals import Outcome, Score
from datachain.evals import stats as eval_stats
from datachain.evals._sql import (
    RetryCols,
    _canonical_leaf_cols,
    _CheckFindingsCause,
    _IsDiagnosticCheck,
    _IsFiniteBool,
    _IsIntStr,
    _IsUnknownFloat,
    _JoinNonNull,
    _PairPick,
    _ParseIntStr,
    _SqlRepr,
    _ToStringNullable,
    canonical_key_cols,
    dedup_arm_sql,
    extract_meta_leaves,
    finished_sql_exprs,
    has_unmaterialized_udf,
)
from datachain.evals.stats import (
    _bootstrap_unpaired_delta_clusters,
    _perm_threshold,
    _sign_flip_p,
    _unpaired_perm_p,
)
from datachain.lib.data_model import DataModel
from datachain.lib.dc import DataChain
from datachain.lib.dc import records as dc_records
from datachain.sql.types import Boolean, Float, Int64, String


class _TaskKey(DataModel):
    task: str | None = None
    env: str = "prod"


class _ArmCfg(DataModel):
    model: str
    temp: int | None = None


class _SingleFieldArm(DataModel):
    name: str


class _PairModel(DataModel):
    a: str
    b: int | None = None


class _SingleInt(DataModel):
    x: int | None = None


class _NullSortModel(DataModel):
    a: str | None = None
    b: int = 1
    lit: Literal["p", "q"] | None = None


class Score_v1(DataModel):  # noqa: N801
    value: float | None = None
    passed: bool | None = None
    error: str | None = None
    rationale: str | None = None


class _EpochRunMeta(DataModel):
    epoch: int
    attempt: int = 1
    finished: datetime | None = None


class _CustomOutcome(Outcome):
    extra_note: str = ""


class _CustomCheck(Check):
    severity: str = "warn"


class _CustomScore(Score):
    tag: str = ""


class _OwnerModel(DataModel):
    name: str


class _PetUnionArm(DataModel):
    owner: _OwnerModel


class _DogUnionArm(DataModel):
    breed: str


class _ClickHouseTestDialect(DefaultDialect):
    name = "clickhouse"
    driver = "clickhouse"


class _DuckDBTestDialect(DefaultDialect):
    name = "duckdb"
    driver = "duckdb"


def _rows(cols, data, *, session, output=None):
    return dc.read_values(
        **dict(zip(cols, zip(*data, strict=True), strict=True)),
        output=output,
        session=session,
    )


def _cmp(chain, *cols, key=None, **kw):
    return {
        (key(r[0]) if key else r[0]): r[1:]
        for r in evals.compare(chain, **kw).to_list("group", *cols)
    }


def _forbid_materialization(monkeypatch):
    def _fail_to_iter(self, *args, **kwargs):
        pytest.fail("SQL-native evals function must not call DataChain.to_iter()")

    def _fail_read_records(*args, **kwargs):
        pytest.fail("SQL-native evals function must not call read_records()")

    monkeypatch.setattr(DataChain, "to_iter", _fail_to_iter)
    monkeypatch.setattr(dc_records, "read_records", _fail_read_records)


def test_sql_evals_functions_never_call_to_iter_or_read_records(
    monkeypatch, test_session
):
    dt = datetime(2026, 1, 1, tzinfo=UTC)
    s1, s0 = Score(value=1.0, passed=True), Score(value=0.0, passed=False)
    s_abs, s_err = Score(verdict="abstain"), Score(error="timeout")
    ok = Outcome(status="success")
    f_col = Outcome(status="failure", cause="safety.collision")
    f_leak = Outcome(status="failure", cause="safety.leak")
    inc = Outcome(status="incomplete")
    err = Outcome(status="error", cause="infra.timeout")
    chain = _rows(
        ("uid", "arm", "task", "attempt", "finished", "env", "gold", "pred", "outcome"),
        [
            ("u1", "v1", "t1", 1, dt, "prod", True, s1, ok),
            ("u2", "v1", "t2", 1, dt, "prod", False, s0, f_col),
            ("u3", "v1", "", 1, dt, "prod", True, s_abs, inc),
            ("u4", "v2", "t1", 1, dt, "prod", True, s0, f_leak),
            ("u5", "v2", "t2", 1, dt, "staging", False, s_err, err),
            ("u6", "v2", None, 1, dt, "prod", True, s1, ok),
            ("u7", "v2", "t3", 1, dt, "prod", False, s1, ok),
        ],
        output={
            "uid": str,
            "arm": str,
            "task": str | None,
            "attempt": int,
            "finished": datetime | None,
            "env": str,
            "gold": bool,
            "pred": Score,
            "outcome": Outcome,
        },
        session=test_session,
    )
    empty = chain.filter(C("uid") == "__never__")

    _forbid_materialization(monkeypatch)

    vd = evals.validate_detector(chain, pred="pred", gold="gold", split_col="arm")
    vd_empty = evals.validate_detector(empty, pred="pred", gold="gold")
    pr = evals.diff(
        chain,
        by="arm",
        baseline="v1",
        candidate="v2",
        on="task",
        metric=None,
        require_equal="env",
        attempts="latest",
    )
    df_metric = evals.diff(
        chain,
        by="arm",
        baseline="v1",
        candidate="v2",
        on="task",
        metric="outcome",
        require_equal="env",
        attempts="latest",
    )
    rg = df_metric.filter(C("change") == "regressed").order_by("delta")

    vd.save("sql_eval_vd")
    vd_empty.save("sql_eval_vd_empty")
    pr.filter(C("status") != "invalid_key").save("sql_eval_pr")
    df_metric.filter(C("change") == "improved").save("sql_eval_df_m")
    rg.limit(5).save("sql_eval_rg")

    assert vd.count() == 2
    assert vd_empty.count() == 1
    assert pr.count() >= 3
    assert df_metric.count() >= 3
    assert rg.count() == 1


def test_sql_evals_preserve_upstream_laziness(test_session):
    udf_calls: list[str] = []

    def _score_row(val: str) -> tuple[bool, bool, str]:
        udf_calls.append(val)
        ok = val == "pass"
        return (ok, True, "cat.ok" if ok else "cat.bad")

    src = dc.read_values(val=["pass", "fail", "pass"], session=test_session).map(
        _score_row,
        params=["val"],
        output={"pred": bool, "gold": bool, "cause": str},
    )
    vd = evals.validate_detector(src, pred="pred", gold="gold")
    assert udf_calls == []
    assert vd.to_list("tp", "fp", "tn", "fn") == [(2, 0, 0, 1)]
    assert len(udf_calls) == 3


def test_sql_function_elements_and_queries_compile_for_all_dialects(test_session):
    sq_dialect = sqlite.dialect()
    ch_dialect = _ClickHouseTestDialect()
    duck_dialect = _DuckDBTestDialect()
    tbl = sa.table(
        "t",
        sa.column("f", Float()),
        sa.column("s", String()),
        sa.column("b", Boolean()),
        sa.column("i", Int64()),
    )
    elems = [
        _IsFiniteBool(tbl.c.f),
        _IsUnknownFloat(tbl.c.f),
        _IsDiagnosticCheck(tbl.c.s),
        _CheckFindingsCause(tbl.c.s),
        _IsIntStr(tbl.c.s),
        _ParseIntStr(tbl.c.s),
        _SqlRepr(tbl.c.s, "str"),
        _SqlRepr(tbl.c.b, "bool"),
        _SqlRepr(tbl.c.f, "float"),
        _SqlRepr(tbl.c.i, "int"),
        _ToStringNullable(tbl.c.b, is_bool=True),
        _ToStringNullable(tbl.c.i, is_bool=False),
        _JoinNonNull("; ", tbl.c.s, sa.literal("tail")),
        _PairPick(tbl.c.f, tbl.c.b == True),  # noqa: E712
    ]
    ch_by_name: dict[str, str] = {}
    duck_by_name: dict[str, str] = {}
    for el in elems:
        for d in (sq_dialect, DefaultDialect(), ch_dialect, duck_dialect):
            assert str(sa.select(el).compile(dialect=d))
        ch_by_name[type(el).__name__] = str(sa.select(el).compile(dialect=ch_dialect))
        duck_by_name[type(el).__name__] = str(
            sa.select(el).compile(dialect=duck_dialect)
        )

    assert "CASE WHEN isfinite(" in duck_by_name["_IsFiniteBool"]
    assert "isnan(" in duck_by_name["_IsUnknownFloat"]
    for name in ("_IsDiagnosticCheck", "_CheckFindingsCause"):
        assert "'ARRAY'" in duck_by_name[name]
        assert "json_extract_string(" in duck_by_name[name]
    assert "regexp_matches(" in duck_by_name["_IsIntStr"]
    assert "TRY_CAST(" in duck_by_name["_IsIntStr"]
    assert "BIGINT" in duck_by_name["_IsIntStr"]
    assert "GLOB" not in duck_by_name["_IsIntStr"]
    assert "AS BIGINT)" in duck_by_name["_ParseIntStr"]
    assert "AS INTEGER)" not in duck_by_name["_ParseIntStr"]
    assert "TRY_CAST(" in duck_by_name["_ParseIntStr"]
    assert "toInt64OrNull(" in ch_by_name["_ParseIntStr"]

    unk, fin = _IsUnknownFloat(tbl.c.f), _IsFiniteBool(tbl.c.f)
    sq_unk = str(sa.select(unk).compile(dialect=sq_dialect))
    assert "IS NULL" in sq_unk and "<>" not in sq_unk
    for d in (postgresql.dialect(), DefaultDialect()):
        sql_unk = str(sa.select(unk).compile(dialect=d))
        assert "IS NULL OR" in sql_unk and "<>" in sql_unk
        sql_fin = str(sa.select(fin).compile(dialect=d))
        assert "CASE WHEN" in sql_fin and "COALESCE(" not in sql_fin
    assert (
        "isNull(" in ch_by_name["_IsUnknownFloat"]
        and "isNaN(" in ch_by_name["_IsUnknownFloat"]
    )
    assert "IS NULL OR isnan(" in duck_by_name["_IsUnknownFloat"]

    sc_ok = Score(value=1.0, passed=True)
    chk_fail = Check(
        passed=False,
        findings=[Finding(rule="missing_input", detail="x")],
        source="checks.test",
    )
    out_ok = Outcome(status="success")
    out_fail = Outcome(status="failure", cause="a.b")
    chain = _rows(
        ("uid", "arm", "task", "env", "gold", "pred", "outcome"),
        [
            ("u1", "v1", "t1", "a", True, sc_ok, out_ok),
            ("u2", "v2", "t1", "a", False, chk_fail, out_fail),
        ],
        output={
            "uid": str,
            "arm": str,
            "task": str,
            "env": str,
            "gold": bool,
            "pred": Score | Check,
            "outcome": Outcome,
        },
        session=test_session,
    )
    chains = [
        evals.validate_detector(chain, pred="pred", gold="gold", split_col="arm"),
        evals.diff(
            chain,
            by="arm",
            baseline="v1",
            candidate="v2",
            on="task",
            metric=None,
            require_equal="env",
        ),
        evals.diff(
            chain,
            by="arm",
            baseline="v1",
            candidate="v2",
            on="task",
            metric="outcome",
            require_equal="env",
        ),
        evals.diff(
            chain,
            by="arm",
            baseline="v1",
            candidate="v2",
            on="task",
            metric="outcome",
            require_equal="env",
            attempts="mean",
        ),
        evals.diff(
            chain,
            by="arm",
            baseline="v1",
            candidate="v2",
            on="task",
            metric="pred",
            require_equal="env",
            attempts="mean",
            threshold=0.5,
        ),
    ]
    for res in chains:
        q = res._query.apply_steps().select()
        for d in (sq_dialect, ch_dialect, duck_dialect):
            assert str(q.compile(dialect=d))


def test_sql_edge_cases_models_unions_nulls_and_overflow(test_session):
    vd_mix = evals.validate_detector(
        dc.read_values(
            pred=[
                Check(passed=True, findings=[], source="checks.test"),
                Outcome(status="success"),
                Check(
                    passed=False,
                    findings=[Finding(rule="no_summary", detail="x")],
                    source="checks.test",
                ),
                Outcome(status="error"),
            ],
            gold=[
                Score_v1(value=1.0, passed=True),
                Score_v1(value=0.0, passed=False),
                Score_v1(value=1.0, passed=True),
                Score_v1(value=0.0, passed=False),
            ],
            output={"pred": Check | Outcome, "gold": Score_v1},
            session=test_session,
        ),
        pred="pred",
        gold="gold",
    )
    assert vd_mix.to_list("n", "tp", "fp", "tn", "fn", "n_abstain", "n_error") == [
        (4, 1, 1, 0, 0, 1, 1)
    ]

    big = (1 << 62) + 5
    int_chain = dc.read_values(
        arm=["base", "cand"],
        task=["t1", "t1"],
        env=["prod", "prod"],
        score=[big, -big],
        session=test_session,
    )
    rows = (
        evals.diff(
            int_chain,
            by="arm",
            baseline="base",
            candidate="cand",
            on=["task", "env"],
            metric="score",
            threshold=0.0,
        )
        .filter(C("change") == "regressed")
        .order_by("delta")
        .to_list("task", "env", "delta")
    )
    assert len(rows) == 1 and rows[0][:2] == ("t1", "prod") and rows[0][2] < 0.0


def test_compare_sql_hybrid_null_arm_multimodel_arm_and_zero_resamples(test_session):
    chain = _rows(
        ("arm", "task", "attempt", "score"),
        [
            ("base", "t1", 1, 1),
            ("base", "t2", 1, 1),
            ("c1", "t1", 1, 1),
            ("c1", "t2", 1, 0),
            (None, "t1", 1, 0),
            (None, "t2", 1, 0),
        ],
        output={"arm": str | None, "task": str, "attempt": int, "score": int},
        session=test_session,
    )
    for policy in ("latest", "mean"):
        by_grp = _cmp(
            chain,
            "n",
            "mean",
            "delta",
            "n_unpaired",
            "n_matched",
            "p_value",
            by="arm",
            metric="score",
            baseline="base",
            on="task",
            attempts=policy,
            resamples=0,
        )
        assert by_grp["base"] == (2, 1.0, 0.0, 0, None, None)
        assert by_grp["c1"][:4] == (2, 0.5, -0.5, 0)
        assert by_grp[None][:4] == (2, 0.0, -1.0, 0)

    arm_base = _ArmCfg(model="gpt", temp=0)
    arm_c1 = _ArmCfg(model="gpt", temp=1)
    arm_c2 = _ArmCfg(model="claude", temp=None)
    dm_chain = _rows(
        ("cfg", "task", "cluster", "ok"),
        [
            (arm_base, "t1", "c1", True),
            (arm_base, "t2", "c2", True),
            (arm_c1, "t1", "c1", True),
            (arm_c1, "t2", "c2", False),
            (arm_c2, "t1", "c1", False),
        ],
        session=test_session,
    )
    dm_rows = _cmp(
        dm_chain,
        "n",
        "delta",
        "n_unpaired",
        "n_matched",
        key=lambda k: (k.model, k.temp),
        by="cfg",
        metric="ok",
        baseline=arm_base,
        on="task",
        cluster_on="cluster",
        resamples=200,
        seed=42,
    )
    assert dm_rows[("gpt", 0)] == (2, 0.0, 1, None)
    assert dm_rows[("gpt", 1)] == (2, -0.5, 0, 2)
    assert dm_rows[("claude", None)] == (1, -1.0, 1, 1)


def test_compare_zero_resamples_skips_python_vector_pull(monkeypatch, test_session):
    def _fail_boot(*args, **kwargs):
        pytest.fail("resamples=0 must not pull per-row vectors from SQL")

    monkeypatch.setattr(eval_stats, "_fetch_arm_boot_vectors", _fail_boot)
    monkeypatch.setattr(eval_stats, "_fetch_paired_diffs", _fail_boot)

    ok, fail = Outcome(status="success"), Outcome(status="failure")
    chain = dc.read_values(
        arm=["base", "base", "base", "cand", "cand", "cand"],
        task=["t1", "t2", "t3", "t1", "t2", "t3"],
        outcome=[ok, fail, ok, fail, ok, fail],
        session=test_session,
    )
    assert (
        len(
            evals.compare(chain, by="arm", baseline="base", resamples=0).to_list(
                "group"
            )
        )
        == 2
    )
    paired_rows = _cmp(
        chain,
        "n",
        "mean",
        "delta",
        "p_value",
        by="arm",
        baseline="base",
        on="task",
        resamples=0,
    )
    assert paired_rows["cand"][0] == 3
    assert paired_rows["cand"][3] == pytest.approx(1.0)


def test_compare_uid_retry_tie_breaker(test_session):
    dt = datetime(2026, 1, 1, tzinfo=UTC)
    chain = _rows(
        ("uid", "arm", "task", "attempt", "finished", "score", "extra"),
        [
            ("a", "base", "t1", 1, dt, 1, "drop1"),
            ("z", "base", "t1", 1, dt, 0, "drop2"),
            ("c1", "cand", "t1", 1, dt, 0, "drop3"),
        ],
        session=test_session,
    )
    with pytest.warns(UserWarning, match="collapsed"):
        by_grp = _cmp(
            chain,
            "mean",
            "delta",
            by="arm",
            metric="score",
            baseline="base",
            on="task",
            attempts="latest",
            resamples=0,
        )
    assert by_grp == {"base": (0.0, 0.0), "cand": (0.0, 0.0)}


def test_composite_require_equal_nullable_fields_and_missing_models(test_session):
    chain = _rows(
        ("arm", "task", "meta", "score"),
        [
            ("base", "t_mismatch", _PairModel(a="same", b=None), 1),
            ("base", "t_match", _PairModel(a="same", b=None), 1),
            ("cand", "t_mismatch", _PairModel(a="same", b=1), 0),
            ("cand", "t_match", _PairModel(a="same", b=None), 0),
        ],
        session=test_session,
    )
    assert (
        evals.diff(
            chain,
            by="arm",
            baseline="base",
            candidate="cand",
            on="task",
            require_equal="meta",
            metric="score",
            threshold=0.5,
        )
        .filter(C("change") == "regressed")
        .to_values("task")
    ) == ["t_match"]
    assert _cmp(
        chain,
        "n_matched",
        "n_unpaired",
        by="arm",
        metric="score",
        baseline="base",
        on="task",
        require_equal="meta",
        resamples=0,
    )["cand"] == (1, 1)

    opt_chain = _rows(
        ("arm", "task", "meta", "single"),
        [
            ("base", "t_miss", None, _SingleInt(x=None)),
            ("base", "t_incompat", _PairModel(a="same", b=None), _SingleInt(x=None)),
            ("base", "t_match", _PairModel(a="same", b=None), _SingleInt(x=None)),
            ("cand", "t_miss", _PairModel(a="same", b=None), _SingleInt(x=None)),
            ("cand", "t_incompat", _PairModel(a="same", b=1), _SingleInt(x=1)),
            ("cand", "t_match", _PairModel(a="same", b=None), _SingleInt(x=None)),
        ],
        output={
            "arm": str,
            "task": str,
            "meta": _PairModel | None,
            "single": _SingleInt,
        },
        session=test_session,
    )
    assert dict(
        evals.diff(
            opt_chain,
            by="arm",
            baseline="base",
            candidate="cand",
            on="task",
            metric=None,
            require_equal="meta",
        ).to_list("task", "status")
    ) == {
        "t_miss": "unknown_metadata",
        "t_incompat": "incompatible",
        "t_match": "matched",
    }
    assert dict(
        evals.diff(
            opt_chain,
            by="arm",
            baseline="base",
            candidate="cand",
            on="task",
            metric=None,
            require_equal="single",
        ).to_list("task", "status")
    ) == {"t_miss": "matched", "t_incompat": "incompatible", "t_match": "matched"}


def test_nan_float_keys_never_collide_with_zero(test_session):
    chain = dc.read_values(
        arm=["base", "cand"],
        key=[float("nan"), 0.0],
        score=[True, False],
        session=test_session,
    )
    paired = evals.diff(
        chain, by="arm", baseline="base", candidate="cand", on="key", metric=None
    ).to_list("key", "status")
    assert len(paired) == 2 and {r[1] for r in paired} == {
        "invalid_key",
        "candidate_only",
    }
    assert (
        evals.diff(
            chain, by="arm", baseline="base", candidate="cand", on="key", metric="score"
        )
        .filter(C("change") == "regressed")
        .count()
        == 0
    )
    assert _cmp(
        chain,
        "n",
        "n_matched",
        "n_unpaired",
        by="arm",
        metric="score",
        baseline="base",
        on="key",
        resamples=0,
    ) == {"base": (0, None, 1), "cand": (1, 0, 1)}


def test_union_and_nullable_model_clusters_preserved_in_bootstrap(test_session):
    u_chain = _rows(
        ("arm", "task", "attempt", "cl", "score"),
        [
            ("base", "t1", 1, "x", True),
            ("base", "t2", 1, "x", False),
            ("base", "t3", 1, "y", True),
            ("base", "t4", 1, "y", False),
            ("cand", "t1", 1, "x", True),
            ("cand", "t2", 1, "x", False),
            ("cand", "t3", 1, "y", True),
            ("cand", "t4", 1, "y", False),
        ],
        output={
            "arm": str,
            "task": str,
            "attempt": int,
            "cl": int | str,
            "score": bool,
        },
        session=test_session,
    )
    for on_col, policy in ((None, "latest"), ("task", "latest"), ("task", "mean")):
        cand = _cmp(
            u_chain,
            "ci_low",
            "ci_high",
            "delta_ci_low",
            "delta_ci_high",
            "p_value",
            by="arm",
            metric="score",
            baseline="base",
            on=on_col,
            cluster_on="cl",
            attempts=policy,
            resamples=200,
            seed=0,
        )["cand"]
        assert all(v is not None for v in cand)
        assert cand[4] == pytest.approx(1.0)

    us, eu, eu1 = _PairModel(a="us"), _PairModel(a="eu"), _PairModel(a="eu", b=1)
    s0, s1 = _SingleInt(x=None), _SingleInt(x=1)
    m_chain = _rows(
        ("arm", "task", "cl", "cl_opt", "cl_single", "score"),
        [
            ("base", "t1", us, us, s0, True),
            ("base", "t2", eu, eu, s1, False),
            ("base", "t3", eu1, None, s1, True),
            ("cand", "t1", us, us, s0, False),
            ("cand", "t2", eu, eu, s1, True),
            ("cand", "t3", eu1, None, s1, False),
        ],
        output={
            "arm": str,
            "task": str,
            "cl": _PairModel,
            "cl_opt": _PairModel | None,
            "cl_single": _SingleInt,
            "score": bool,
        },
        session=test_session,
    )
    for cl_col in ("cl", "cl_opt", "cl_single"):
        cand = _cmp(
            m_chain,
            "ci_low",
            "delta_ci_low",
            "p_value",
            by="arm",
            metric="score",
            baseline="base",
            on="task",
            cluster_on=cl_col,
            resamples=200,
            seed=0,
        )["cand"]
        assert all(v is not None for v in cand)


def test_clustered_mean_disagree_sql_valid_for_duckdb_and_clickhouse(
    monkeypatch, test_session
):
    captured_sql: list[tuple[str, str]] = []
    db = test_session.catalog.warehouse.db
    orig_execute = db.execute

    def _spy_execute(stmt, *args, **kwargs):
        if isinstance(stmt, sa.Select) and "HAVING" in str(stmt).upper():
            captured_sql.append(
                (
                    str(stmt.compile(dialect=_DuckDBTestDialect())),
                    str(stmt.compile(dialect=_ClickHouseTestDialect())),
                )
            )
        return orig_execute(stmt, *args, **kwargs)

    monkeypatch.setattr(db, "execute", _spy_execute)

    chain = dc.read_values(
        arm=["base", "base", "cand", "cand"],
        task=["t1", "t1", "t1", "t1"],
        attempt=[1, 1, 1, 1],
        cl=["c1", "c1", "c1", "c1"],
        score=[1.0, 0.0, 1.0, 1.0],
        session=test_session,
    )
    res = evals.compare(
        chain,
        by="arm",
        metric="score",
        baseline="base",
        on="task",
        cluster_on="cl",
        attempts="mean",
        resamples=0,
    )
    assert res.count() == 2
    assert len(captured_sql) == 1
    for sql in captured_sql[0]:
        norm = " ".join(sql.split())
        select_part, rest = norm.split(" FROM ", 1)
        assert "_g_0" in select_part
        assert "_g_0" in rest.split(" GROUP BY ", 1)[1].split(" HAVING ", 1)[0]

    bad_chain = dc.read_values(
        arm=["base", "base"],
        task=["t1", "t1"],
        attempt=[1, 1],
        cl=["c1", "c2"],
        score=[1.0, 0.0],
        session=test_session,
    )
    with pytest.raises(ValueError, match="disagree on cluster_on"):
        evals.compare(
            bad_chain,
            by="arm",
            metric="score",
            on="task",
            cluster_on="cl",
            attempts="mean",
            resamples=0,
        )


def test_oversized_retry_integers_rejected_not_clamped(test_session):
    bad_strs = ("9223372036854775808", "9223372036854775809", "-9223372036854775809")
    for bad_str in bad_strs:
        ch_att = dc.read_values(
            arm=["base", "cand"],
            task=["t1", "t1"],
            attempt=[bad_str, "1"],
            score=[1, 0],
            session=test_session,
        )
        with pytest.raises(ValueError, match="invalid integer"):
            evals.compare(ch_att, by="arm", metric="score", on="task", resamples=0)
    with pytest.raises(ValueError, match="invalid integer"):
        evals.diff(
            dc.read_values(
                arm=["base", "cand"],
                task=["t1", "t1"],
                attempt=[bad_strs[0], "1"],
                score=[1, 0],
                session=test_session,
            ),
            by="arm",
            baseline="base",
            candidate="cand",
            on="task",
            metric=None,
        )
    with pytest.raises(ValueError, match="invalid integer"):
        evals.diff(
            dc.read_values(
                arm=["base", "cand"],
                task=["t1", "t1"],
                epoch=[bad_strs[0], "1"],
                score=[1, 0],
                session=test_session,
            ),
            by="arm",
            baseline="base",
            candidate="cand",
            on="task",
            metric="score",
        )

    for bad_flt in (float(1 << 63), 1e20, -1e20):
        ch_flt = dc.read_values(
            arm=["base", "cand"],
            task=["t1", "t1"],
            attempt=[bad_flt, 1.0],
            score=[1, 0],
            session=test_session,
        )
        with pytest.raises(ValueError, match="invalid integer"):
            evals.compare(ch_flt, by="arm", metric="score", on="task", resamples=0)

    ok_str = dc.read_values(
        arm=["base", "base", "base", "cand"],
        task=["t1", "t1", "t1", "t1"],
        attempt=[
            "-9223372036854775808",
            "000000000000000000001",
            "9223372036854775807",
            "1",
        ],
        score=[1, 1, 0, 0],
        session=test_session,
    )
    assert _cmp(
        ok_str,
        "delta",
        by="arm",
        metric="score",
        baseline="base",
        on="task",
        resamples=0,
    )["cand"] == (0.0,)


def test_mixed_int_float_metric_retry_ordering(test_session):
    dt = datetime(2026, 1, 1, tzinfo=UTC)
    chain = dc.read_values(
        arm=["base", "base", "cand"],
        task=["t1", "t1", "t1"],
        attempt=[1, 1, 1],
        finished=[dt, dt, dt],
        score=[1, 2.0, 0],
        output={
            "arm": str,
            "task": str,
            "attempt": int,
            "finished": datetime,
            "score": int | float,
        },
        session=test_session,
    )
    for thr in (None, 1.5):
        with pytest.warns(UserWarning, match="collapsed"):
            regs = (
                evals.diff(
                    chain,
                    by="arm",
                    baseline="base",
                    candidate="cand",
                    on="task",
                    metric="score",
                    threshold=thr,
                )
                .filter(C("change") == "regressed")
                .to_list("baseline_value", "candidate_value", "delta")
            )
        assert regs == [(2.0, 0.0, -2.0)]

    neg_chain = dc.read_values(
        arm=["base", "base", "cand", "base", "base", "base", "cand"],
        task=["neg", "neg", "neg", "big", "big", "big", "big"],
        attempt=[1] * 7,
        finished=[dt] * 7,
        score=[
            -5,
            -2.0,
            -10.0,
            -(1 << 53),
            -(1 << 53) + 1,
            float(-(1 << 53)),
            float(-(1 << 53) - 10),
        ],
        output={
            "arm": str,
            "task": str,
            "attempt": int,
            "finished": datetime,
            "score": int | float,
        },
        session=test_session,
    )
    with pytest.warns(UserWarning, match="collapsed"):
        neg_regs = {
            r[0]: r[1:]
            for r in evals.diff(
                neg_chain,
                by="arm",
                baseline="base",
                candidate="cand",
                on="task",
                metric="score",
            )
            .filter(C("change") == "regressed")
            .to_list("task", "baseline_value", "delta")
        }
    assert neg_regs["neg"] == (-2.0, -8.0)
    # -(1 << 53) + 1 beats -(1 << 53) and float(-(1 << 53)) -> delta = -10 - 1 = -11
    assert neg_regs["big"][1] == -11.0


def test_single_field_datamodel_arm_works_across_evals(test_session):
    base_arm, cand_arm = _SingleFieldArm(name="base"), _SingleFieldArm(name="cand")
    chain = dc.read_values(
        arm=[base_arm, cand_arm], task=["t1", "t1"], score=[1, 0], session=test_session
    )
    rows = _cmp(
        chain,
        "mean",
        "delta",
        key=lambda k: k.name,
        by="arm",
        metric="score",
        baseline=base_arm,
        on="task",
        resamples=0,
    )
    assert rows == {"base": (1.0, 0.0), "cand": (0.0, -1.0)}
    assert evals.diff(
        chain, by="arm", baseline=base_arm, candidate=cand_arm, on="task", metric=None
    ).to_list("task", "status") == [("t1", "matched")]
    assert (
        evals.diff(
            chain,
            by="arm",
            baseline=base_arm,
            candidate=cand_arm,
            on="task",
            metric="score",
            threshold=0.5,
        )
        .filter(C("change") == "regressed")
        .to_list("task", "delta")
    ) == [("t1", -1.0)]


def test_deterministic_bootstrap_and_sign_flip_ordering(test_session):
    tasks = [f"t{i:02d}" for i in range(20)]
    clusters = [f"c{i % 16:02d}" for i in range(20)]
    base_scores = [float((i * 3) % 5) / 4.0 for i in range(20)]
    cand_scores = [float((i * 7 + 1) % 5) / 4.0 for i in range(20)]
    rows_fwd = [
        ("base", t, 1, cl, sc)
        for t, cl, sc in zip(tasks, clusters, base_scores, strict=True)
    ] + [
        ("cand", t, 1, cl, sc)
        for t, cl, sc in zip(tasks, clusters, cand_scores, strict=True)
    ]
    c_fwd = _rows(
        ("arm", "task", "attempt", "cl", "score"), rows_fwd, session=test_session
    )
    c_rev = _rows(
        ("arm", "task", "attempt", "cl", "score"),
        list(reversed(rows_fwd)),
        session=test_session,
    )

    cols_out = (
        "group",
        "ci_low",
        "ci_high",
        "delta_ci_low",
        "delta_ci_high",
        "p_value",
        "p_adj",
    )
    for on_col, cluster_on, policy, thr in (
        (None, None, "latest", None),
        (None, "cl", "latest", None),
        ("task", None, "latest", 0.5),
        ("task", "cl", "latest", None),
        ("task", "cl", "mean", None),
    ):
        r_fwd = evals.compare(
            c_fwd,
            by="arm",
            metric="score",
            baseline="base",
            on=on_col,
            cluster_on=cluster_on,
            attempts=policy,
            threshold=thr,
            resamples=300,
            seed=7,
        ).to_list(*cols_out)
        r_rev = evals.compare(
            c_rev,
            by="arm",
            metric="score",
            baseline="base",
            on=on_col,
            cluster_on=cluster_on,
            attempts=policy,
            threshold=thr,
            resamples=300,
            seed=7,
        ).to_list(*cols_out)
        assert r_fwd == r_rev

    keys = [f"k_{i}" for i in range(18)]
    b_map = {k: (float(i % 3), 2) for i, k in enumerate(keys)}
    c_map = {k: (float((i * 2 + 1) % 4), 2) for i, k in enumerate(keys)}
    assert _bootstrap_unpaired_delta_clusters(
        b_map, c_map, ci=0.95, resamples=400, rng=np.random.default_rng(11)
    ) == _bootstrap_unpaired_delta_clusters(
        {k: b_map[k] for k in reversed(keys)},
        {k: c_map[k] for k in reversed(keys)},
        ci=0.95,
        resamples=400,
        rng=np.random.default_rng(11),
    )


def test_no_sqlalchemy_compiled_cache_for_value_inspecting_elements():
    tbl = sa.table("t", sa.column("s", String()), sa.column("b", Boolean()))
    for el in (
        _SqlRepr(tbl.c.s, "str"),
        _ToStringNullable(tbl.c.b, is_bool=True),
        _JoinNonNull("; ", tbl.c.s, sa.literal("x")),
    ):
        assert type(el).inherit_cache is False
        assert sa.select(el)._generate_cache_key() is None

    # Use a real SQLAlchemy engine with default compiled_cache enabled
    engine = sa.create_engine("sqlite:///:memory:")
    try:
        with engine.connect() as conn:
            for expr, expected in (
                (_SqlRepr(sa.literal("abc"), "str"), "'abc'"),
                (_SqlRepr(sa.literal("abc"), "other"), "abc"),
                (_ToStringNullable(sa.literal(1), is_bool=True), "True"),
                (_ToStringNullable(sa.literal(1), is_bool=False), "1"),
                (_JoinNonNull(";", sa.literal("a"), sa.literal("b")), "a;b"),
                (_JoinNonNull(":::", sa.literal("a"), sa.literal("b")), "a:::b"),
            ):
                assert conn.execute(sa.select(expr)).scalar() == expected
    finally:
        engine.dispose()


def test_outcome_check_score_subclasses(test_session):
    o_ok = _CustomOutcome(status="success", extra_note="ok")
    o_err = _CustomOutcome(status="error", cause="infra.timeout", extra_note="err")
    o_inc = _CustomOutcome(status="incomplete", extra_note="inc")
    o_fail = _CustomOutcome(status="failure", cause="safety.leak", extra_note="fail")
    c_ok = _CustomCheck(passed=True, findings=[], source="s")
    c_fail = _CustomCheck(passed=False, findings=[], source="s")
    c_diag = _CustomCheck(
        passed=False,
        findings=[Finding(rule="missing_input", detail="d")],
        source="s",
        severity="info",
    )
    s_hi = _CustomScore(value=1.0, passed=True, tag="hi")
    s_lo = _CustomScore(value=0.0, passed=False, tag="lo")
    s_err = _CustomScore(error="boom", tag="err")
    s_abs = _CustomScore(verdict="abstain", tag="abs")
    chain = _rows(
        ("arm", "task", "gold", "out", "chk", "scr"),
        [
            ("base", "t1", True, o_ok, c_ok, s_hi),
            ("base", "t2", False, o_err, c_diag, s_err),
            ("base", "t3", True, o_inc, c_fail, s_abs),
            ("cand", "t1", True, o_fail, c_fail, s_lo),
            ("cand", "t2", False, o_ok, c_ok, s_hi),
            ("cand", "t3", True, o_ok, c_ok, s_hi),
        ],
        session=test_session,
    )
    for metric in ("out", "chk", "scr"):
        cmp_rows = _cmp(
            chain,
            "n",
            "n_excluded",
            "n_unscored",
            by="arm",
            metric=metric,
            baseline="base",
            on="task",
            resamples=0,
        )
        assert sum(v[0] for v in cmp_rows.values()) >= 4

    assert (
        evals.diff(
            chain, by="arm", baseline="base", candidate="cand", on="task", metric="out"
        )
        .filter(C("change") == "regressed")
        .to_list("task", "delta")
    ) == [("t1", -1.0)]
    assert evals.validate_detector(chain, pred="chk", gold="gold").to_list(
        "tp", "fp", "tn", "fn", "n_abstain", "n_error"
    ) == [(2, 1, 0, 2, 1, 0)]


def test_full_whitespace_trim_int_parsing(test_session):
    s_col = sa.column("s", String())
    assert "char(9, 10, 11, 12, 13)" in str(
        sa.select(_IsIntStr(s_col)).compile(dialect=sqlite.dialect())
    )
    assert "trim(BOTH ' \\t\\n\\r\\f\\v' FROM" in str(
        sa.select(_IsIntStr(s_col)).compile(dialect=_ClickHouseTestDialect())
    )
    assert "E' \\t\\n\\r\\f\\v'" in str(
        sa.select(_IsIntStr(s_col)).compile(dialect=_DuckDBTestDialect())
    )

    chain = _rows(
        ("arm", "task", "attempt", "epoch", "score"),
        [
            ("base", "t1", "\t+2\n", "\n 4\t", 0),
            ("base", "t1", "3\r\n", "\t4\r", 0),
            ("base", "t1", " \v\f 10 \t\n", "\v004\f", 1),
            ("cand", "t1", " 1\f", "4\n", 0),
        ],
        session=test_session,
    )
    assert _cmp(
        chain, "mean", by="arm", metric="score", baseline="base", on="task", resamples=0
    ) == {"base": (1.0,), "cand": (0.0,)}

    for bad in (" \t\n\r\f\v", "1\n2", " + "):
        bad_chain = dc.read_values(
            arm=["base", "cand"],
            task=["t1", "t1"],
            attempt=[bad, "1"],
            score=[1, 0],
            session=test_session,
        )
        with pytest.raises(ValueError, match="invalid integer"):
            evals.compare(bad_chain, by="arm", metric="score", on="task", resamples=0)


def test_union_nested_model_key_does_not_vanish_when_null(test_session):
    chain = _rows(
        ("arm", "res", "score"),
        [
            ("base", _PetUnionArm(owner=_OwnerModel(name="alice")), 1),
            ("base", None, 0),
            ("cand", _PetUnionArm(owner=_OwnerModel(name="alice")), 1),
            ("cand", _DogUnionArm(breed="pug"), 0),
        ],
        output={"arm": str, "res": _PetUnionArm | _DogUnionArm | None, "score": int},
        session=test_session,
    )
    statuses = [
        r[0]
        for r in evals.diff(
            chain,
            by="arm",
            baseline="base",
            candidate="cand",
            on="res._PetUnionArm.owner",
            metric=None,
        ).to_list("status", "reason")
    ]
    assert statuses.count("invalid_key") == 2 and statuses.count("matched") == 1
    assert _cmp(
        chain,
        "n",
        "n_matched",
        "n_unpaired",
        by="arm",
        metric="score",
        baseline="base",
        on="res._PetUnionArm.owner",
        resamples=0,
    ) == {"base": (1, None, 1), "cand": (1, 1, 1)}


def test_literal_metadata_quoted_in_pair_reasons(test_session):
    chain = _rows(
        ("arm", "task", "outcome", "score"),
        [
            ("base", "t_incompat", Outcome(status="success"), Score(verdict="pass")),
            ("base", "t_unknown", Outcome(status="success"), Score(verdict=None)),
            ("cand", "t_incompat", Outcome(status="failure"), Score(verdict="pass")),
            ("cand", "t_unknown", Outcome(status="success"), Score(verdict="pass")),
        ],
        session=test_session,
    )
    reasons = {
        r[0]: r[1:]
        for r in evals.diff(
            chain,
            by="arm",
            baseline="base",
            candidate="cand",
            on="task",
            metric=None,
            require_equal=("outcome.status", "score.verdict"),
        ).to_list("task", "status", "reason")
    }
    assert reasons["t_incompat"] == (
        "incompatible",
        "outcome.status: 'success' != 'failure'",
    )
    assert reasons["t_unknown"] == (
        "unknown_metadata",
        "score.verdict: unknown (None vs 'pass')",
    )


def test_nested_udf_detection_and_compare_persist(monkeypatch, test_session):
    monkeypatch.setenv("DATACHAIN_IGNORE_CHECKPOINTS", "true")
    udf_calls: list[str] = []

    def _judge(task: str) -> int:
        udf_calls.append(task)
        return 1 if task == "t1" else 0

    base_left = dc.read_values(
        arm=["base", "cand"],
        task=["t1", "t1"],
        attempt=["1", "1"],
        session=test_session,
    )
    judged = dc.read_values(task=["t1"], session=test_session).map(
        _judge, params=["task"], output={"score": int}
    )
    merged = base_left.merge(judged, on="task")
    other = dc.read_values(
        arm=["base"], task=["t2"], attempt=["1"], score=[0], session=test_session
    )
    assert has_unmaterialized_udf(merged) is True
    assert (
        has_unmaterialized_udf(
            other.union(merged.select("arm", "task", "attempt", "score"))
        )
        is True
    )
    assert has_unmaterialized_udf(other.subtract(merged, on="task")) is True

    cmp_rows = evals.compare(
        merged,
        by="arm",
        metric="score",
        baseline="base",
        on="task",
        resamples=10,
        seed=0,
    ).to_list("group", "mean")
    assert len(cmp_rows) == 2 and udf_calls == ["t1"]


def test_compare_and_diff_canonicalize_baseline_types(test_session):
    def _check_canon(
        arm_vals,
        arm_type,
        base,
        cand,
        exp_cmp,
        *,
        expect_diff_err=False,
        expect_diff_reg=True,
    ):
        chain = dc.read_values(
            arm=arm_vals,
            task=["t1", "t2", "t1", "t2"],
            attempt=[1, 1, 1, 1],
            score=[1.0, 1.0, 0.0, 0.0],
            output={"arm": arm_type, "task": str, "attempt": int, "score": float},
            session=test_session,
        )
        kws = (
            ({}, {"on": "task"}, {"on": "task", "attempts": "mean"})
            if arm_type is float
            else ({}, {"on": "task"})
        )
        for kw in kws:
            got = _cmp(
                chain,
                "n",
                "mean",
                "delta",
                "n_unpaired",
                "n_matched",
                key=lambda k: (type(k), k),
                by="arm",
                metric="score",
                baseline=base,
                resamples=50,
                seed=0,
                **kw,
            )
            for k, prefix in exp_cmp.items():
                assert got[k][:4] == prefix[:4]
                assert got[k][4] == (prefix[4] if "on" in kw else None)
        if expect_diff_err:
            with pytest.raises(ValueError, match="different arms"):
                evals.diff(
                    chain,
                    by="arm",
                    baseline=base,
                    candidate=cand,
                    on="task",
                    metric=None,
                )
            return
        assert evals.diff(
            chain, by="arm", baseline=base, candidate=cand, on="task", metric=None
        ).to_list("task", "status") == [("t1", "matched"), ("t2", "matched")]
        if expect_diff_reg:
            assert (
                evals.diff(
                    chain,
                    by="arm",
                    baseline=base,
                    candidate=cand,
                    on="task",
                    metric="score",
                )
                .filter(C("change") == "regressed")
                .order_by("delta")
                .to_list("task", "delta")
            ) == [("t1", -1.0), ("t2", -1.0)]

    _check_canon(
        [1.0, 1.0, 0.5, 0.5],
        float,
        1,
        0.5,
        {(float, 1.0): (2, 1.0, 0.0, 0, None), (float, 0.5): (2, 0.0, -1.0, 0, 2)},
    )
    _check_canon(
        [1, 1, 2, 2],
        int,
        np.int64(1),
        np.int64(2),
        {(int, 1): (2, 1.0, 0.0, 0, None), (int, 2): (2, 0.0, -1.0, 0, 2)},
    )
    _check_canon(
        [True, True, False, False],
        bool,
        1,
        True,
        {(bool, True): (2, 1.0, 0.0, 0, None), (bool, False): (2, 0.0, -1.0, 0, 2)},
        expect_diff_err=True,
    )
    _check_canon(
        [True, True, 2, 2],
        bool | int,
        1,
        2,
        {(bool, True): (2, 1.0, 0.0, 0, None), (int, 2): (2, 0.0, -1.0, 0, 2)},
    )
    _check_canon(
        [True, True, 1, 1],
        bool | int,
        1,
        True,
        {(int, 1): (2, 0.0, 0.0, 0, None), (bool, True): (2, 1.0, 1.0, 0, 2)},
        expect_diff_reg=False,
    )


def test_nulls_sort_last_across_stats_and_dialects(test_session):
    m_b = _NullSortModel(a="b", lit="q")
    m_nil = _NullSortModel(a=None, lit=None)
    bob = _PetUnionArm(owner=_OwnerModel(name="bob"))
    alice = _PetUnionArm(owner=_OwnerModel(name="alice"))
    pug = _DogUnionArm(breed="pug")
    chain = _rows(
        ("arm", "split", "u", "m", "res", "pred", "gold", "cause", "score"),
        [
            ("b", "z", 1, m_b, bob, True, True, "x.y", 1.0),
            ("b", None, "x", None, None, False, True, "x.z", 1.0),
            ("b", "a", None, m_nil, alice, True, True, None, 1.0),
            ("c", "z", 1, m_b, bob, False, False, "x.y", 0.0),
            ("c", None, "x", None, pug, True, False, "x.z", 0.0),
            ("c", "a", None, m_nil, alice, False, False, None, 0.0),
        ],
        output={
            "arm": str,
            "split": str | None,
            "u": int | str | None,
            "m": _NullSortModel | None,
            "res": _PetUnionArm | _DogUnionArm | None,
            "pred": bool,
            "gold": bool,
            "cause": str | None,
            "score": float,
        },
        session=test_session,
    )

    vd_str = evals.validate_detector(chain, pred="pred", gold="gold", split_col="split")
    assert list(vd_str.to_values("split")) == ["a", "z", None]
    assert list(
        evals.validate_detector(
            chain, pred="pred", gold="gold", split_col="u"
        ).to_values("split")
    ) == [
        1,
        "x",
        None,
    ]
    assert list(
        evals.validate_detector(
            chain, pred="pred", gold="gold", split_col="m"
        ).to_values("split")
    ) == [
        _NullSortModel(a="b", lit="q"),
        _NullSortModel(a=None, lit=None),
        None,
    ]
    assert list(
        evals.validate_detector(
            chain, pred="pred", gold="gold", split_col="res._PetUnionArm.owner"
        ).to_values("split")
    ) == [_OwnerModel(name="alice"), _OwnerModel(name="bob"), None]

    pr_str = evals.diff(
        chain, by="arm", baseline="b", candidate="c", on="split", metric=None
    )
    assert pr_str.to_list("split", "status") == [
        ("a", "matched"),
        ("z", "matched"),
        (None, "invalid_key"),
        (None, "invalid_key"),
    ]
    assert evals.diff(
        chain, by="arm", baseline="b", candidate="c", on="m", metric=None
    ).to_list("m", "status") == [
        (_NullSortModel(a="b", lit="q"), "matched"),
        (_NullSortModel(a=None, lit=None), "matched"),
        (None, "invalid_key"),
        (None, "invalid_key"),
    ]
    assert evals.diff(
        chain,
        by="arm",
        baseline="b",
        candidate="c",
        on="res._PetUnionArm.owner",
        metric=None,
    ).to_list("res__PetUnionArm_owner", "status") == [
        (_OwnerModel(name="alice"), "matched"),
        (_OwnerModel(name="bob"), "matched"),
        (None, "invalid_key"),
        (None, "invalid_key"),
    ]

    c_reg = _rows(
        ("arm", "k", "score"),
        [
            ("b", _TaskKey(task=None), 1.0),
            ("b", _TaskKey(task="a"), 1.0),
            ("c", _TaskKey(task=None), 0.0),
            ("c", _TaskKey(task="a"), 0.0),
        ],
        session=test_session,
    )
    pr_k = evals.diff(
        c_reg, by="arm", baseline="b", candidate="c", on="k", metric="score"
    )
    assert [r.task for r in pr_k.to_values("k")] == ["a", None]

    for ch in (vd_str, pr_str, pr_k):
        q = ch._query.apply_steps().select()
        for d in (sqlite.dialect(), _ClickHouseTestDialect(), _DuckDBTestDialect()):
            sql = str(q.compile(dialect=d)).upper()
            assert "ORDER BY" in sql and "CASE WHEN" in sql


def test_permutation_tolerance_scales_with_magnitude():
    assert _perm_threshold(0.0) == -1e-12
    assert _perm_threshold(1.0) == 1.0 - 1e-12
    assert _perm_threshold(1e9) == 1e9 - 1e-3

    # Reordered 1e9 arrays drift > 1e-12 below obs, requiring relative tolerance
    b = np.array([1e9 + 0.1, 1e9 + 0.2, 1e9 + 0.3, 1e9 + 0.7, 1e9 + 1.1])
    c = np.array([2e9 + 0.1, 2e9 + 0.2, 2e9 + 0.3, 2e9 + 0.7, 2e9 + 1.1])
    obs = abs(float(c.mean() - b.mean()))
    pooled = np.concatenate([b, c])
    cs_rev = float(pooled[[9, 8, 7, 6, 5]].sum())
    diff_rev = abs(cs_rev / 5 - (float(pooled.sum()) - cs_rev) / 5)
    assert diff_rev < obs - 1e-12 and diff_rev >= _perm_threshold(obs)

    p_unpaired = _unpaired_perm_p(b, c, 500, np.random.default_rng(0))
    assert p_unpaired is not None and 0.0 < p_unpaired < 0.05
    assert (
        _sign_flip_p(np.array([1e9, 1e9, 1e9, 1e9]), 100, np.random.default_rng(0))
        == 2 / 16
    )
    assert _sign_flip_p(
        np.array([1e9] * 16), 200, np.random.default_rng(0)
    ) == pytest.approx(1 / 201)


def test_sql_diff_threshold_and_empty_compare_baseline(monkeypatch, test_session):
    chain = _rows(
        ("arm", "task", "attempt", "env", "score"),
        [
            ("b", "t1", 1, "prod", 0.9),
            ("b", "t2", 1, "prod", 0.8),
            ("c", "t1", 1, "prod", 0.6),
            ("c", "t2", 1, "prod", 0.3),
        ],
        session=test_session,
    )
    filtered_empty = chain.filter(C("arm") == "__nonexistent__")

    _forbid_materialization(monkeypatch)
    built = []
    for on_col, policy in (
        ("task", "latest"),
        (("task", "attempt"), "all"),
        ("task", "mean"),
    ):
        d = evals.diff(
            chain,
            by="arm",
            baseline="b",
            candidate="c",
            on=on_col,
            metric="score",
            attempts=policy,
            threshold=0.5,
        )
        rg = d.filter(C("change") == "regressed").order_by("delta")
        d.save(f"r2_diff_{policy}")
        rg.save(f"r2_reg_{policy}")
        assert d.count() == 2 and rg.count() == 1
        built.append((d, rg))

    monkeypatch.undo()
    for d, rg in built:
        assert d.to_list("task", "change", "delta") == [
            ("t1", "same", pytest.approx(-0.3)),
            ("t2", "regressed", pytest.approx(-0.5)),
        ]
        assert rg.to_list("task", "delta") == [("t2", pytest.approx(-0.5))]

    empty_cmp = evals.compare(
        filtered_empty,
        by="arm",
        metric="score",
        baseline="b",
        on="task",
        require_equal="env",
        cluster_on="env",
        attempts="mean",
        threshold=0.5,
    )
    assert empty_cmp.count() == 0
    assert set(empty_cmp.signals_schema.values) - {"sys"} == {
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

    all_none = dc.read_values(
        arm=[None],
        score=[1.0],
        output={"arm": str | None, "score": float},
        session=test_session,
    )
    with pytest.raises(ValueError, match="baseline"):
        evals.compare(all_none, by="arm", metric="score", baseline="b")


def test_cluster_significance_tests_are_row_weighted(test_session):
    # 7 size-1 clusters (+1) + 1 size-10 cluster (-0.7) -> delta == 0.0 -> p == 1.0
    tasks = [f"s{i}" for i in range(7)] + [f"b{j}" for j in range(10)]
    clusters = [f"c{i}" for i in range(7)] + ["big"] * 10
    paired_chain = dc.read_values(
        arm=["base"] * 17 + ["cand"] * 17,
        task=tasks * 2,
        cl=clusters * 2,
        score=[0.0] * 7 + [0.7] * 10 + [1.0] * 7 + [0.0] * 10,
        session=test_session,
    )
    for policy in ("latest", "mean"):
        res = _cmp(
            paired_chain,
            "delta",
            "p_value",
            by="arm",
            metric="score",
            baseline="base",
            on="task",
            cluster_on="cl",
            attempts=policy,
            resamples=500,
            seed=0,
        )
        assert res["cand"] == (pytest.approx(0.0), pytest.approx(1.0))

    unpaired_chain = dc.read_values(
        arm=["base"] * 17 + ["cand"] * 17,
        cl=[f"b_s{i}" for i in range(7)]
        + ["b_big"] * 10
        + [f"c_s{i}" for i in range(7)]
        + ["c_big"] * 10,
        score=[0.0] * 7 + [0.7] * 10 + [1.0] * 7 + [0.0] * 10,
        session=test_session,
    )
    assert _cmp(
        unpaired_chain,
        "delta",
        "p_value",
        by="arm",
        metric="score",
        baseline="base",
        cluster_on="cl",
        resamples=500,
        seed=0,
    )["cand"] == (pytest.approx(0.0), pytest.approx(1.0))

    b_map = {"c1": (1.0, 1), "c2": (1.0, 1), "c3": (0.0, 2), "c4": (0.0, 2)}
    c_map = {"c1": (0.0, 2), "c2": (0.0, 2), "c3": (1.0, 1), "c4": (1.0, 1)}
    lo, hi, p_val = _bootstrap_unpaired_delta_clusters(
        b_map, c_map, ci=0.95, resamples=400, rng=np.random.default_rng(0)
    )
    assert lo is not None and hi is not None and lo <= 0.0 <= hi
    assert p_val == pytest.approx(1.0)


def test_partial_cluster_overlap_returns_p_value_none(test_session):
    b_map = {"s0": (0.0, 1), "s1": (0.0, 1), **{f"b{i}": (0.0, 100) for i in range(10)}}
    c_map = {
        "s0": (0.0, 1),
        "s1": (0.0, 1),
        **{f"c{i}": (100.0, 100) for i in range(10)},
    }
    lo, hi, p_val = _bootstrap_unpaired_delta_clusters(
        b_map, c_map, ci=0.95, resamples=500, rng=np.random.default_rng(0)
    )
    assert (
        lo is not None and hi is not None and lo > 0.9 and hi <= 1.0 and p_val is None
    )

    chain = dc.read_values(
        arm=["base"] * 12 + ["cand"] * 12,
        cl=["s0", "s1"]
        + [f"b{i}" for i in range(10)]
        + ["s0", "s1"]
        + [f"c{i}" for i in range(10)],
        score=[0.0] * 12 + [0.0, 0.0] + [1.0] * 10,
        session=test_session,
    )
    delta, d_lo, d_hi, p_value, p_adj = _cmp(
        chain,
        "delta",
        "delta_ci_low",
        "delta_ci_high",
        "p_value",
        "p_adj",
        by="arm",
        metric="score",
        baseline="base",
        cluster_on="cl",
        resamples=500,
        seed=0,
    )["cand"]
    assert delta > 0.8 and d_lo is not None and d_hi is not None and d_lo > 0.4
    assert p_value is None and p_adj is None


def test_null_cluster_rows_excluded_consistently_across_stats(test_session):
    unpaired = dc.read_values(
        arm=["a"] * 5,
        cl=["c1", "c2", None, None, None],
        score=[
            Score(passed=False),
            Score(passed=False),
            Score(passed=True),
            Score(passed=True),
            Score(error="boom"),
        ],
        session=test_session,
    )
    assert evals.compare(
        unpaired, by="arm", metric="score", cluster_on="cl", resamples=200, seed=0
    ).to_list("n", "mean", "ci_low", "ci_high", "n_excluded") == [(2, 0.0, 0.0, 0.0, 0)]

    paired = _rows(
        ("arm", "task", "cl", "score"),
        [
            ("base", "t1", "c1", 0.0),
            ("base", "t2", "c2", 0.0),
            ("base", "t3", None, 1.0),
            ("cand", "t1", "c1", 0.0),
            ("cand", "t2", "c2", 1.0),
            ("cand", "t3", None, 0.0),
            ("cand", "t4", None, 1.0),
        ],
        session=test_session,
    )
    for policy in ("latest", "mean"):
        rows = _cmp(
            paired,
            "n",
            "mean",
            "ci_low",
            "ci_high",
            "n_matched",
            "n_unpaired",
            "delta",
            "delta_ci_low",
            "delta_ci_high",
            by="arm",
            metric="score",
            baseline="base",
            on="task",
            cluster_on="cl",
            attempts=policy,
            resamples=200,
            seed=0,
        )
        assert rows["base"] == (2, 0.0, 0.0, 0.0, None, 0, 0.0, None, None)
        assert rows["cand"] == (2, 0.5, 0.0, 1.0, 2, 0, 0.5, 0.0, 1.0)

    inter_bad = dc.read_values(
        arm=["base", "cand"],
        task=["t1", "t1"],
        cl=[None, "c1"],
        score=[1.0, 0.0],
        session=test_session,
    )
    with pytest.raises(ValueError, match="disagree on cluster_on"):
        evals.compare(
            inter_bad,
            by="arm",
            metric="score",
            baseline="base",
            on="task",
            cluster_on="cl",
            resamples=50,
        )

    intra_bad = dc.read_values(
        arm=["base", "base"],
        task=["t1", "t1"],
        attempt=[1, 1],
        cl=[None, "c1"],
        score=[1.0, 0.0],
        session=test_session,
    )
    with pytest.raises(ValueError, match="disagree on cluster_on"):
        evals.compare(
            intra_bad,
            by="arm",
            metric="score",
            on="task",
            cluster_on="cl",
            attempts="mean",
            resamples=50,
        )


def test_by_epoch_and_retry_col_arm_pairing_in_compare_and_diff(test_session):
    ch = dc.read_values(
        epoch=[1, 1, 2, 2],
        task=["t1", "t2", "t1", "t2"],
        ok=[True, False, True, True],
        session=test_session,
    )
    assert _cmp(
        ch,
        "n",
        "mean",
        "delta",
        "n_unpaired",
        "n_matched",
        "p_value",
        by="epoch",
        metric="ok",
        baseline=1,
        on="task",
        resamples=0,
    ) == {1: (2, 0.5, 0.0, 0, None, None), 2: (2, 1.0, 0.5, 0, 2, 1.0)}
    d_epoch = evals.diff(
        ch, by="epoch", baseline=1, candidate=2, on="task", metric="ok"
    )
    assert "epoch" not in d_epoch.signals_schema.values
    assert d_epoch.to_list("task", "status", "change", "delta") == [
        ("t1", "matched", "same", 0.0),
        ("t2", "matched", "improved", 1.0),
    ]

    with_attempts = _rows(
        ("epoch", "task", "attempt", "score"),
        [
            (1, "t1", 1, 0.0),
            (1, "t1", 2, 1.0),
            (1, "t2", 1, 0.0),
            (2, "t1", 1, 1.0),
            (2, "t2", 1, 0.0),
            (2, "t2", 2, 1.0),
        ],
        session=test_session,
    )
    assert _cmp(
        with_attempts,
        "n",
        "mean",
        "delta",
        "n_matched",
        by="epoch",
        metric="score",
        baseline=1,
        on="task",
        resamples=0,
    ) == {1: (2, 0.5, 0.0, None), 2: (2, 1.0, 0.5, 2)}
    for policy in ("latest", "mean"):
        assert evals.diff(
            with_attempts,
            by="epoch",
            baseline=1,
            candidate=2,
            on="task",
            metric="score",
            attempts=policy,
        ).to_list("task", "status", "change", "delta") == [
            ("t1", "matched", "same", 0.0),
            ("t2", "matched", "improved", 1.0),
        ]

    t1, t2 = (
        datetime(2026, 1, 1, 10, 0, tzinfo=UTC),
        datetime(2026, 1, 1, 11, 0, tzinfo=UTC),
    )
    nested = _rows(
        ("uid", "task", "run", "ok"),
        [
            ("u1", "t1", _EpochRunMeta(epoch=1, attempt=1, finished=t1), False),
            ("u1", "t1", _EpochRunMeta(epoch=1, attempt=2, finished=t2), True),
            ("u2", "t1", _EpochRunMeta(epoch=2, attempt=1, finished=t1), True),
            ("u2", "t1", _EpochRunMeta(epoch=2, attempt=2, finished=t2), False),
        ],
        session=test_session,
    )
    assert _cmp(
        nested,
        "n",
        "mean",
        "delta",
        "n_matched",
        by="run.epoch",
        metric="ok",
        baseline=1,
        on="task",
        resamples=0,
    ) == {1: (1, 1.0, 0.0, None), 2: (1, 0.0, -1.0, 1)}
    assert evals.diff(
        nested, by="run.epoch", baseline=1, candidate=2, on="task", metric="ok"
    ).to_list("task", "status", "change") == [("t1", "matched", "regressed")]

    arm_a, arm_b = (
        _EpochRunMeta(epoch=1, attempt=1, finished=t1),
        _EpochRunMeta(epoch=2, attempt=1, finished=t1),
    )
    comp_arm = dc.read_values(
        task=["t1", "t1"], run=[arm_a, arm_b], ok=[False, True], session=test_session
    )
    assert evals.diff(
        comp_arm, by="run", baseline=arm_a, candidate=arm_b, on="task", metric="ok"
    ).to_list("task", "status", "change") == [("t1", "matched", "improved")]

    uid_arm = dc.read_values(
        uid=["u1", "u2"], task=["t1", "t1"], ok=[True, False], session=test_session
    )
    assert evals.diff(
        uid_arm, by="uid", baseline="u1", candidate="u2", on="task", metric="ok"
    ).to_list("task", "status", "change", "baseline_uid", "candidate_uid") == [
        ("t1", "matched", "regressed", None, None)
    ]


def test_datetime_coalesce_casts_epoch_zero_for_clickhouse(test_session):
    dt1 = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
    dt2 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    epoch_dt = datetime(1970, 1, 1, tzinfo=UTC)
    chain = _rows(
        ("arm", "task", "finished", "attempt", "score"),
        [
            ("b", dt1, dt2, 1, 0.0),
            ("b", None, None, 1, 1.0),
            ("c", dt1, None, 1, 1.0),
            ("c", None, dt1, 1, 0.0),
        ],
        output={
            "arm": str,
            "task": datetime | None,
            "finished": datetime | None,
            "attempt": int,
            "score": float,
        },
        session=test_session,
    )
    _, fv, _ = finished_sql_exprs(chain, "finished")
    canon_cols = _canonical_leaf_cols(
        "_jk_0", sa.column("task"), datetime | None, is_nullable=True, emit_np=True
    )
    for expr in (fv, canon_cols[0][1]):
        sq_sql = str(
            sa.select(expr).compile(
                dialect=sqlite.dialect(), compile_kwargs={"literal_binds": True}
            )
        )
        assert "dt_cast('1970-01-01 00:00:00.000000')" in sq_sql
        for d in (_ClickHouseTestDialect(), _DuckDBTestDialect()):
            sql = str(
                sa.select(expr).compile(
                    dialect=d, compile_kwargs={"literal_binds": True}
                )
            )
            assert (
                "CAST('1970-01-01 00:00:00.000000' AS " in sql and "+00:00" not in sql
            )

    tie_chain = dc.read_values(
        arm=["b", "b", "c", "c"],
        task=[dt1] * 4,
        finished=[None, epoch_dt, dt1, dt2],
        score=[0.0, 1.0, 0.0, 1.0],
        session=test_session,
    )
    assert evals.diff(
        tie_chain, by="arm", baseline="b", candidate="c", on="task", metric="score"
    ).to_list("task", "status", "baseline_value", "candidate_value", "change") == [
        (dt1, "matched", 1.0, 1.0, "same")
    ]


def test_group_by_aggregates_do_not_shadow_input_column_aliases(test_session):
    chain = _rows(
        ("arm", "task", "attempt", "env", "cl", "score"),
        [
            ("b", "t1", 1, "prod", "c1", 0.0),
            ("b", "t1", 1, "prod", "c1", 1.0),
            ("c", "t1", 1, "prod", "c1", 1.0),
            ("c", "t1", 1, "prod", "c1", 1.0),
        ],
        session=test_session,
    )

    def _assert_no_agg_alias_shadowing(dc_out: DataChain) -> None:
        stmt = dc_out._query.apply_steps().select()
        for node in visitors.iterate(stmt):
            if not isinstance(node, sa.Select) or not node._group_by_clauses:
                continue
            gb_names = {getattr(g, "name", None) for g in node._group_by_clauses} - {
                None
            }
            out_aliases = {
                col.name
                for col in node.selected_columns
                if isinstance(col, sa.Label) and col.name not in gb_names
            }
            for col in node.selected_columns:
                if not isinstance(col, sa.Label) or col.name in gb_names:
                    continue
                referenced = {
                    sub.name
                    for sub in visitors.iterate(col.element)
                    if isinstance(sub, sa.ColumnClause)
                }
                assert not (out_aliases & referenced), (
                    f"Output alias shadowing in GROUP BY SELECT: "
                    f"aliases={sorted(out_aliases)}, referenced={sorted(referenced)}"
                )

    with pytest.warns(UserWarning, match="collapsed"):
        d_latest = evals.diff(
            chain,
            by="arm",
            baseline="b",
            candidate="c",
            on="task",
            metric="score",
            require_equal="env",
            attempts="latest",
        )
    d_mean = evals.diff(
        chain,
        by="arm",
        baseline="b",
        candidate="c",
        on="task",
        metric="score",
        require_equal="env",
        attempts="mean",
    )
    _assert_no_agg_alias_shadowing(d_latest)
    _assert_no_agg_alias_shadowing(d_mean)

    arm_k = canonical_key_cols(chain, ["arm"], "_ak", allow_null_keys=True)
    jk = canonical_key_cols(chain, ["task"], "_jk")
    _, flat_meta = extract_meta_leaves(chain, ["env"], "m")
    cmp_deduped, _ = dedup_arm_sql(
        chain,
        jk_cols=jk,
        orig_leaves=(),
        meta_flat=flat_meta,
        ep_expr=sa.literal(1),
        rcols=RetryCols(attempt="attempt"),
        metric="score",
        attempts="latest",
        side_prefix="_p_",
        arm_prefix_cols=arm_k,
        extra_cols=[("grp_0", sa.column("arm"), str)],
    )
    _assert_no_agg_alias_shadowing(cmp_deduped)

    ch_dialect = _ClickHouseTestDialect()
    for d_chain in (d_latest, d_mean):
        assert str(d_chain._query.apply_steps().select().compile(dialect=ch_dialect))
    assert d_mean.to_list("task", "status", "baseline_value", "candidate_value") == [
        ("t1", "matched", pytest.approx(0.5), pytest.approx(1.0))
    ]

    with pytest.warns(UserWarning, match="collapsed"):
        c_latest = evals.compare(
            chain,
            by="arm",
            metric="score",
            baseline="b",
            on="task",
            require_equal="env",
            cluster_on="cl",
            attempts="latest",
            resamples=0,
        )
    c_mean = evals.compare(
        chain,
        by="arm",
        metric="score",
        baseline="b",
        on="task",
        require_equal="env",
        cluster_on="cl",
        attempts="mean",
        resamples=0,
    )
    assert c_latest.count() == 2 and c_mean.count() == 2
