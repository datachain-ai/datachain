import math
import random
import sqlite3
from collections import Counter
from datetime import UTC, datetime, timedelta, timezone
from enum import Enum
from typing import Literal

import numpy as np
import pandas as pd
import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

import datachain as dc
from datachain import C, File
from datachain.lib.dc.sample import _parse_sample_args
from datachain.lib.signal_schema import SignalResolvingError, SignalSchema
from datachain.lib.utils import DataChainColumnError
from datachain.query.sample import SQLSample
from datachain.sql import types as sql_types


class _Episode(dc.DataModel):
    id: int
    task: str


class _LitItem(dc.DataModel):
    k: Literal["a", "b"]


class _Color(Enum):
    RED = "red"
    BLUE = "blue"


def test_sample_validation_errors(test_session):
    chain = dc.read_values(
        id=[1, 2, 3],
        grp=["a", "a", "b"],
        sub=["x", "y", "x"],
        ep=[_Episode(id=1, task="pick")] * 3,
        session=test_session,
    )
    cases: list[tuple[tuple, dict, type[Exception], str | None]] = [
        ((), {}, ValueError, "exactly one"),
        ((), {"n": 1, "frac": 0.5}, ValueError, "exactly one"),
        ((-1,), {}, ValueError, ">= 0"),
        (({"a": 1.0},), {"strata": "grp"}, ValueError, "non-negative int"),
        (({"a": -1},), {"strata": "grp"}, ValueError, ">= 0"),
        (({"a": 1},), {}, ValueError, "strata"),
        ((), {"frac": {"a": 0.5}}, ValueError, "strata"),
        ((1,), {"by": "nonexistent"}, SignalResolvingError, None),
        ((1,), {"strata": "nonexistent"}, SignalResolvingError, None),
        (({("a", "x"): 1},), {"strata": "grp"}, ValueError, "tuple"),
        (({"a": 1},), {"strata": ["grp", "sub"]}, ValueError, "tuple of length 2"),
        (({("a",): 1},), {"strata": ["grp", "sub"]}, ValueError, "tuple of length 2"),
        (({123: 1},), {"strata": "grp"}, ValueError, "must be a str"),
        (({"pick": 1},), {"strata": "ep"}, ValueError, "single scalar column"),
        (({"a": 1},), {"strata": ["grp", "grp"]}, ValueError, "Duplicate"),
        ((True,), {}, TypeError, None),
        ((), {"frac": True}, TypeError, None),
        ((1,), {"seed": True}, TypeError, None),
        ((1,), {"prob_col": 123}, TypeError, None),
        ((np.int64(-1),), {}, ValueError, ">= 0"),
        ((np.bool_(True),), {}, TypeError, None),
        (({"a": np.bool_(True)},), {"strata": "grp"}, ValueError, "non-negative int"),
        ((), {"frac": {"a": -0.1}, "strata": "grp"}, ValueError, r"\[0\.0, 1\.0\]"),
    ]
    for bad in (-0.1, 1.1, float("nan")):
        cases.append(((), {"frac": bad}, ValueError, r"\[0\.0, 1\.0\]"))
    for p in ("", "a.b", "sys.id", "sys__id"):
        cases.append(((), {"frac": 0.5, "prob_col": p}, ValueError, "prob_col"))
    cases += [
        ((1,), {"by": ""}, ValueError, "empty"),
        ((1,), {"strata": []}, ValueError, "empty"),
    ]
    for args, kwargs, exc, match in cases:
        with pytest.raises(exc, match=match):
            chain.sample(*args, **kwargs)

    for col in ("sys", "id", "ID", "grp", "ep"):
        with pytest.raises(DataChainColumnError):
            chain.sample(1, prob_col=col)
        with pytest.raises(DataChainColumnError):
            chain.sample(frac=0.5, prob_col=col)
    with pytest.raises(DataChainColumnError):
        chain.select("id").sample(1, prob_col="sys")


def test_sample_seeded_determinism(test_session):
    chain = dc.read_values(
        id=list(range(100)),
        grp=[f"g{i // 2:02d}" for i in range(100)],
        s=["a" if i < 50 else "b" for i in range(100)],
        session=test_session,
    )

    s0_a = sorted(chain.sample(15, seed=0).to_values("id"))
    s0_b = sorted(chain.sample(15, seed=0, prob_col="p").to_values("id"))
    s42_a = sorted(chain.sample(15, seed=42).to_values("id"))
    s42_b = sorted(chain.sample(15, seed=42, prob_col="p").to_values("id"))
    s99 = sorted(chain.sample(15, seed=99).to_values("id"))
    assert s0_a == s0_b
    assert s42_a == s42_b
    assert len(s42_a) == 15 and s42_a not in (s0_a, s99)

    f42_a = sorted(chain.sample(frac=0.3, seed=42).to_values("id"))
    f42_b = sorted(chain.sample(frac=0.3, seed=42, prob_col="p").to_values("id"))
    f0 = sorted(chain.sample(frac=0.3, seed=0).to_values("id"))
    assert f42_a == f42_b and f42_a != f0 and 10 < len(f42_a) < 55

    g42_a = sorted(chain.sample(10, by="grp", strata="s", seed=42).to_values("id"))
    g42_b = sorted(
        chain.sample(10, by="grp", strata="s", seed=42, prob_col="p").to_values("id")
    )
    assert g42_a == g42_b and len(g42_a) == 40

    d42_a = sorted(chain.sample({"a": 8, "b": 8}, strata="s", seed=42).to_values("id"))
    d42_b = sorted(
        chain.sample({"a": 8, "b": 8}, strata="s", seed=42, prob_col="p").to_values(
            "id"
        )
    )
    assert d42_a == d42_b and len(d42_a) == 16

    # seed=None must be non-deterministic across calls in every mode
    # (and unaffected by random.seed).
    rng_state = random.getstate()
    try:
        for kw in (
            {"n": 30},
            {"n": 30, "prob_col": "p"},
            {"frac": 0.5},
            {"frac": 0.5, "prob_col": "p"},
            {"n": 15, "by": "grp"},
            {"n": 15, "by": "grp", "prob_col": "p"},
            {"n": 30, "strata": "s"},
            {"frac": 0.5, "strata": "s"},
            {"n": {"a": 15, "b": 15}, "strata": "s"},
            {"frac": {"a": 0.5, "b": 0.5}, "strata": "s", "prob_col": "p"},
        ):
            draws = set()
            for _ in range(3):
                random.seed(0)
                draws.add(tuple(sorted(chain.sample(**kw).to_values("id"))))
            assert len(draws) > 1, f"Expected non-deterministic draws for {kw}"
    finally:
        random.setstate(rng_state)


def test_sample_nested_superset_property(test_session):
    chain = dc.read_values(
        id=list(range(50)),
        group_id=[i // 5 for i in range(50)],
        split=["train" if (i // 5) % 2 == 0 else "val" for i in range(50)],
        session=test_session,
    )
    r5, r10, r20 = (set(chain.sample(n, seed=7).to_values("id")) for n in (5, 10, 20))
    assert len(r5) == 5 and len(r10) == 10 and len(r20) == 20 and r5 < r10 < r20

    g2 = set(chain.sample(2, by="group_id", seed=11).to_values("group_id"))
    g5 = set(chain.sample(5, by="group_id", seed=11).to_values("group_id"))
    assert len(g2) == 2 and len(g5) == 5 and g2 < g5

    sg_s = set(
        chain.sample(
            {"train": 1, "val": 2}, by="group_id", strata="split", seed=3
        ).to_values("group_id")
    )
    sg_l = set(
        chain.sample(
            {"train": 3, "val": 4}, by="group_id", strata="split", seed=3
        ).to_values("group_id")
    )
    assert len(sg_s) == 3 and len(sg_l) == 7 and sg_s < sg_l


def test_sample_whole_group_preservation_variable_sizes(test_session):
    expected_sizes = {f"g{g:02d}": (g % 5) + 1 for g in range(12)}
    rows_grp = [name for name, sz in expected_sizes.items() for _ in range(sz)]
    chain = dc.read_values(
        id=list(range(len(rows_grp))), group_id=rows_grp, session=test_session
    )

    recs = chain.sample(4, by="group_id", seed=123, prob_col="prob").to_records()
    counts = Counter(r["group_id"] for r in recs)
    assert len(counts) == 4 and all(c == expected_sizes[g] for g, c in counts.items())
    assert all(math.isclose(r["prob"], 4 / 12) for r in recs)

    frecs = chain.sample(frac=0.5, by="group_id", seed=123, prob_col="p").to_records()
    fcounts = Counter(r["group_id"] for r in frecs)
    assert fcounts and all(c == expected_sizes[g] for g, c in fcounts.items())
    assert all(r["p"] == 0.5 for r in frecs)


def test_sample_multi_col_by_and_nested_model(test_session):
    tasks = ["pick", "pick", "place", "place"] * 2
    chain = dc.read_values(
        campaign=["c1"] * 4 + ["c2"] * 4,
        ep_id=[1, 1, 2, 2, 1, 1, 2, 2],
        ep=[_Episode(id=(i // 2) + 1, task=tasks[i]) for i in range(8)],
        frame=[0, 1] * 4,
        session=test_session,
    )
    recs = chain.sample(
        2, by=["campaign", "ep_id"], seed=5, prob_col="prob"
    ).to_records()
    groups = Counter((r["campaign"], r["ep_id"]) for r in recs)
    assert len(groups) == 2 and all(v == 2 for v in groups.values())
    assert all(r["prob"] == 0.5 for r in recs)

    s_nested = chain.sample(
        {"pick": 1, "place": 1}, by="ep.id", strata="ep.task", seed=5, prob_col="prob"
    )
    nrecs = s_nested.to_records()
    ep_counts = Counter(r["ep__id"] for r in nrecs)
    assert (
        len(nrecs) == 4
        and len(ep_counts) == 2
        and all(v == 2 for v in ep_counts.values())
    )
    assert all(r["prob"] == 0.5 for r in nrecs)
    assert all(isinstance(e, _Episode) for e in s_nested.to_values("ep"))

    opt = dc.read_values(
        id=[1, 2, 3, 4, 5, 6],
        ep=[None] * 2
        + [_Episode(id=0, task="")] * 2
        + [_Episode(id=1, task="pick")] * 2,
        output={"id": int, "ep": _Episode | None},
        session=test_session,
    )
    all_groups = opt.sample(10, by="ep", seed=0, prob_col="p").to_records()
    assert len(all_groups) == 6 and all(r["p"] == 1.0 for r in all_groups)
    for col in ("ep", "id"):
        with pytest.raises(DataChainColumnError):
            opt.sample(2, by="ep.id", seed=0, prob_col=col)


def test_sample_nullable_by_and_strata_distinguishes_none_from_empty(test_session):
    chain = dc.read_values(
        id=[1, 2, 3, 4, 5, 6],
        grp=[None, None, "", "", "g1", "g1"],
        label=["s0", "s0", "s1", "s1", "s1", "s1"],
        output={"id": int, "grp": str | None, "label": str},
        session=test_session,
    )
    all_groups = chain.sample(10, by="grp", seed=0, prob_col="p").to_records()
    assert len(all_groups) == 6 and {r["grp"] for r in all_groups} == {None, "", "g1"}
    assert all(r["p"] == 1.0 for r in all_groups)

    stratified = chain.sample(
        {"s0": 1, "s1": 1}, by="grp", strata="label", seed=1, prob_col="p"
    ).to_records()
    by_lbl = {r["label"]: r for r in stratified}
    assert len(stratified) == 4 and by_lbl["s0"]["grp"] is None
    assert math.isclose(by_lbl["s0"]["p"], 1.0) and math.isclose(by_lbl["s1"]["p"], 0.5)
    assert sorted(chain.sample(frac=1.0, by="grp", seed=0).to_values("id")) == list(
        range(1, 7)
    )


def test_sample_fractional_mode_and_prob_col_single_pass_sql(test_session):
    dialect = test_session.catalog.warehouse.db.dialect
    chain = dc.read_values(
        id=list(range(200)),
        split=["a" if i < 120 else "b" for i in range(200)],
        session=test_session,
    )

    def _sql(q):
        return str(q._query.apply_steps().select().compile(dialect=dialect)).upper()

    q_scalar = chain.sample(frac=0.5, seed=10, prob_col="p")
    assert q_scalar.schema["p"] is float
    assert "ORDER BY" not in _sql(q_scalar) and "JOIN" not in _sql(q_scalar)
    recs_s = q_scalar.to_records()
    assert 60 < len(recs_s) < 140 and all(r["p"] == 0.5 for r in recs_s)

    q_dict = chain.sample(
        frac={"a": 0.75, "b": 0.25}, strata="split", seed=10, prob_col="p"
    )
    assert "ORDER BY" not in _sql(q_dict) and "JOIN" not in _sql(q_dict)
    recs_d = q_dict.to_records()
    assert recs_d and all(
        r["p"] == (0.75 if r["split"] == "a" else 0.25) for r in recs_d
    )


def test_sample_stratified_quota_bool_and_multi_col(test_session):
    specs = [(f"t_{g}", True, "x" if g < 3 else "y", 2) for g in range(5)] + [
        (f"f_{g}", False, "x" if g == 0 else "y", 3) for g in range(2)
    ]
    rows = [(g, fl, sb) for g, fl, sb, cnt in specs for _ in range(cnt)]
    chain = dc.read_values(
        id=list(range(len(rows))),
        group_id=[r[0] for r in rows],
        success=[r[1] for r in rows],
        sub=[r[2] for r in rows],
        session=test_session,
    )
    sampled = chain.sample(
        {True: 3, False: 2}, by="group_id", strata="success", seed=42, prob_col="prob"
    )
    assert sampled.schema["prob"] is float
    recs = sampled.to_records()
    assert len({r["group_id"] for r in recs if r["success"] is True}) == 3
    assert len({r["group_id"] for r in recs if r["success"] is False}) == 2
    assert len(recs) == 12
    assert all(math.isclose(r["prob"], 3 / 5 if r["success"] else 1.0) for r in recs)

    multi = chain.sample(
        {(True, "x"): 2, (False, "y"): 1},
        by="group_id",
        strata=["success", "sub"],
        seed=42,
        prob_col="p",
    ).to_records()
    assert {r["sub"] for r in multi if r["success"] is True} == {"x"}
    assert {r["sub"] for r in multi if r["success"] is False} == {"y"}
    assert len({r["group_id"] for r in multi if r["success"] is True}) == 2
    assert len({r["group_id"] for r in multi if r["success"] is False}) == 1
    assert all(math.isclose(r["p"], 2 / 3 if r["success"] else 1.0) for r in multi)


def test_sample_stratum_splits_group_guard(test_session):
    bad = dc.read_values(
        id=[1, 2, 3, 4],
        group_id=["g1", "g1", "g2", "g2"],
        label=["a", "b", "a", "a"],
        session=test_session,
    )
    bad_null = dc.read_values(
        id=[1, 2, 3, 4],
        group_id=["g1", "g1", "g2", "g2"],
        label=["a", None, None, None],
        output={"id": int, "group_id": str, "label": str | None},
        session=test_session,
    )
    for src, kw in (
        (bad, {"n": 1}),
        (bad, {"frac": {"a": 1.0, "b": 0.0}}),
        (bad, {"frac": 0.5}),
        (bad.union(bad), {"frac": {"a": 1.0, "b": 0.0}}),
        (bad_null, {"n": 1}),
    ):
        with pytest.raises(ValueError, match="Stratum splits group"):
            src.sample(**kw, by="group_id", strata="label").to_records()

    good_null = dc.read_values(
        id=[1, 2, 3, 4],
        group_id=["g1", "g1", "g2", "g2"],
        label=[None, None, "a", "a"],
        output={"id": int, "group_id": str, "label": str | None},
        session=test_session,
    )
    assert len(good_null.sample(2, by="group_id", strata="label").to_records()) == 4

    ok = bad.sample(1, by=["group_id", "label"], strata="label").to_records()
    chosen = {(r["group_id"], r["label"]) for r in ok}
    assert ("g1", "b") in chosen and len(chosen) == 2
    assert len(ok) == (3 if ("g2", "a") in chosen else 2)


def test_sample_edge_cases(test_session):
    chain = dc.read_values(
        id=[1, 2, 3, 4, 5], grp=["a", "a", "b", "b", "c"], session=test_session
    )
    for kw in (
        {"n": 0},
        {"n": 0, "by": "grp"},
        {"frac": 0.0},
        {"n": {}, "strata": "grp"},
        {"frac": {}, "strata": "grp"},
    ):
        s = chain.sample(**kw, seed=1, prob_col="p")
        assert s.schema["p"] is float and s.to_records() == []
    for kw in ({"frac": 1.0}, {"n": 100}, {"n": 100, "by": "grp"}):
        recs = chain.sample(**kw, seed=1, prob_col="p").to_records()
        assert len(recs) == 5 and all(r["p"] == 1.0 for r in recs)

    dn = chain.sample(
        {"a": 1, "missing": 5}, strata="grp", seed=0, prob_col="p"
    ).to_records()
    assert len(dn) == 1 and dn[0]["grp"] == "a" and math.isclose(dn[0]["p"], 0.5)
    df = chain.sample(
        frac={"a": 1.0, "missing": 0.5}, strata="grp", seed=0, prob_col="p"
    ).to_records()
    assert sorted(r["id"] for r in df) == [1, 2] and all(r["p"] == 1.0 for r in df)

    empty = dc.read_values(
        id=[], grp=[], output={"id": int, "grp": str}, session=test_session
    )
    for kw in (
        {"n": 5},
        {"n": 5, "by": "grp", "strata": "grp"},
        {"frac": 0.5},
        {"frac": 1.0, "by": "grp"},
    ):
        assert empty.sample(**kw, seed=0, prob_col="p").to_records() == []


def test_sample_chains_without_sys_and_downstream_ops(test_session):
    left = dc.read_values(id=[1, 2, 3, 4], g=["a", "a", "b", "b"], session=test_session)
    right = dc.read_values(id=[1, 2, 3, 4], v=[10, 20, 30, 40], session=test_session)

    merged = left.merge(right, on="id")
    assert "sys" not in merged.signals_schema.values
    m1 = sorted(merged.sample(2, seed=7, prob_col="p").to_list("id", "v", "p"))
    m2 = sorted(merged.sample(2, seed=7, prob_col="p").to_list("id", "v", "p"))
    assert m1 == m2 and len(m1) == 2 and all(p == 0.5 for _, _, p in m1)
    assert "sys" not in merged.sample(2, seed=7).signals_schema.values

    first_stage = merged.sample(2, by="g", strata="g", seed=0, prob_col="p")
    with pytest.raises(DataChainColumnError):
        first_stage.sample(1, by="g", seed=1, prob_col="p")
    chained = first_stage.sample(1, by="g", seed=1, prob_col="p2").to_records()
    assert (
        len(chained) == 2
        and len({r["g"] for r in chained}) == 1
        and all(r["p"] == 1.0 and r["p2"] == 0.5 for r in chained)
    )

    unioned = left.union(left)
    assert sorted(unioned.sample(frac=0.5, seed=3).to_list("id", "g")) == sorted(
        unioned.sample(frac=0.5, seed=3).to_list("id", "g")
    )
    grouped = left.group_by(cnt=dc.func.count(), partition_by="g")
    assert len(grouped.sample(1, seed=0).to_records()) == 1

    sampled = (
        left.sample(frac=1.0, seed=0, prob_col="p")
        .filter(C("p") > 0.5)
        .order_by("id")
        .save("sampled_test_ds")
    )
    assert len(sampled.sample(2, seed=1, prob_col="p2").to_records()) == 2
    saved = dc.read_dataset("sampled_test_ds", session=test_session)
    assert saved.order_by("id").to_values("id") == [1, 2, 3, 4]

    limited = left.order_by("id").limit(2).sample(1, seed=0).to_values("id")
    assert len(limited) == 1 and limited[0] in {1, 2}
    with_sys = left.settings(sys=True).sample(2, by="g", seed=0, prob_col="p")
    assert "sys" in with_sys.schema and len(with_sys.to_records()) == 4
    assert len(left.sample({"a": 1}, strata=["g"], seed=0).to_records()) == 1
    assert len(left.sample({("a",): 1}, strata=["g"], seed=0).to_records()) == 1


def test_sample_ephemeral_lazy_and_single_udf_execution(test_session):
    metastore = test_session.catalog.metastore
    calls: list[int] = []

    def tag_fn(id: int, grp: str) -> str:
        calls.append(id)
        return f"s_{grp}"

    chain = (
        dc.read_values(id=[1, 2, 3, 4], grp=["a", "a", "b", "b"], session=test_session)
        .settings(ephemeral=True)
        .map(tag=tag_fn, params=["id", "grp"], output=str)
    )

    jobs_before = len(list(metastore.db.execute(metastore._jobs.select())))
    sampled_quota = chain.sample(1, by="grp", strata="tag", seed=0, prob_col="p")
    assert calls == []
    recs_quota = sampled_quota.to_records()
    assert len(list(metastore.db.execute(metastore._jobs.select()))) == jobs_before
    assert Counter(calls) == {1: 1, 2: 1, 3: 1, 4: 1}
    assert len(recs_quota) == 4 and {r["grp"] for r in recs_quota} == {"a", "b"}
    assert all(r["p"] == 1.0 for r in recs_quota)

    calls.clear()
    sampled_frac = chain.sample(
        frac={"s_a": 1.0, "s_b": 0.0}, by="grp", strata="tag", seed=0, prob_col="p"
    )
    assert calls == []
    recs_frac = sampled_frac.to_records()
    assert Counter(calls) == {1: 1, 2: 1, 3: 1, 4: 1}
    assert sorted(r["id"] for r in recs_frac) == [1, 2]


def test_sample_union_reverse_unordered_selects(test_session):
    left = dc.read_values(id=list(range(20)), session=test_session)
    right = dc.read_values(id=list(range(20, 40)), session=test_session)
    unioned, dups = left.union(right), left.union(left)

    def _run():
        return (
            sorted(unioned.sample(5, seed=7).to_values("id")),
            sorted(unioned.sample(frac=0.3, seed=7).to_values("id")),
            sorted(dups.sample(8, seed=7).to_values("id")),
        )

    db = test_session.catalog.warehouse.db
    q_normal, f_normal, d_normal = _run()
    if db.dialect.name == "sqlite":
        try:
            db.execute_str("PRAGMA reverse_unordered_selects = 1")
            q_rev, f_rev, d_rev = _run()
        finally:
            db.execute_str("PRAGMA reverse_unordered_selects = 0")
    else:
        q_rev, f_rev, d_rev = _run()

    assert q_normal == q_rev and len(q_normal) == 5
    assert f_normal == f_rev and d_normal == d_rev and len(d_normal) == 8


def test_sample_composite_key_delimiter_collision(test_session):
    for chain in (
        dc.read_values(id=[1, 2], a=["a|b", "a"], b=["c", "b|c"], session=test_session),
        dc.read_values(
            id=[1, 2],
            a=["a", "a|0"],
            b=[None, ""],
            output={"id": int, "a": str, "b": str | None},
            session=test_session,
        ),
    ):
        chosen: set[int] = set()
        for seed in range(20):
            recs = chain.sample(1, by=["a", "b"], seed=seed, prob_col="p").to_records()
            assert len(recs) == 1 and recs[0]["p"] == 0.5
            chosen.add(recs[0]["id"])
        assert chosen == {1, 2}


def test_sample_internal_column_name_collisions(test_session):
    extra = {
        f"__dc_sample_{k}": [1, 2, 3, 4]
        for k in ("u_1", "p", "rn", "ns", "rid", "prob", "jk_0_p", "jk_0_v")
    }
    chain = dc.read_values(
        id=[1, 2, 3, 4],
        __dc_sample_u=[None, None, "g1", "g1"],
        __dc_sample_q=["s0", "s0", "s1", "s1"],
        **extra,
        session=test_session,
    )
    f_recs = chain.sample(frac=1.0, seed=0, prob_col="p").to_records()
    assert len(f_recs) == 4 and all(r["p"] == 1.0 for r in f_recs)
    q_recs = chain.sample(2, seed=0, prob_col="p").to_records()
    assert len(q_recs) == 2 and all(r["p"] == 0.5 for r in q_recs)
    g_recs = chain.sample(
        1, by="__dc_sample_u", strata="__dc_sample_q", seed=0, prob_col="p"
    ).to_records()
    assert len(g_recs) == 4 and all(r["p"] == 1.0 for r in g_recs)
    assert len(chain.union(chain).sample(3, seed=0, prob_col="p").to_records()) == 3
    with pytest.raises(DataChainColumnError):
        chain.sample(2, by="__dc_sample_u", seed=0, prob_col="id")


def test_sample_binary_bytes_keys(test_session):
    chain = dc.read_values(
        id=[1, 2, 3, 4, 5, 6],
        b=[b"\xff", b"\xff", b"\x00\xfe", b"\x00\xfe", b"", b""],
        session=test_session,
    )
    fall = chain.sample(frac=1.0, by="b", seed=0, prob_col="p").to_records()
    assert len(fall) == 6 and {r["b"] for r in fall} == {b"\xff", b"\x00\xfe", b""}
    q2 = chain.sample(2, by="b", seed=0, prob_col="p").to_records()
    assert len(q2) == 4 and len({r["b"] for r in q2}) == 2
    assert all(math.isclose(r["p"], 2 / 3) for r in q2)
    assert sorted(
        chain.sample({b"\xff": 1}, by="b", strata="b", seed=0).to_values("id")
    ) == [1, 2]
    assert sorted(
        chain.sample(
            frac={b"\xff": 1.0, b"\x00\xfe": 0.0, b"": 0.0}, strata="b", seed=0
        ).to_values("id")
    ) == [1, 2]

    nb = dc.read_values(
        id=list(range(1, 9)),
        g=["g0", "g0", "g1", "g1", "g2", "g2", "g3", "g3"],
        b=[None, None, b"\xff", b"\xff", b"\x00\xfe", b"\x00\xfe", b"", b""],
        output={"id": int, "g": str, "b": bytes | None},
        session=test_session,
    )
    nb_all = nb.sample(10, by="b", seed=0, prob_col="p").to_records()
    assert len(nb_all) == 8 and {r["b"] for r in nb_all} == {
        None,
        b"\xff",
        b"\x00\xfe",
        b"",
    }
    assert len(nb.union(nb).sample(2, by="b", seed=0, prob_col="p").to_records()) == 8
    assert sorted(nb.sample({b"": 1}, by="g", strata="b", seed=0).to_values("id")) == [
        7,
        8,
    ]
    assert sorted(nb.sample({None: 1}, by="g", strata="b", seed=0).to_values("id")) == [
        1,
        2,
    ]


def test_sample_query_hash_stability_and_canonicalization(test_session):
    c = dc.read_values(
        id=[1, 2, 3, 4],
        grp=["a", "a", "b", None],
        output={"id": int, "grp": str | None},
        session=test_session,
    )

    def _h(*a, **kw):
        return c.sample(*a, **kw)._query.hash()

    assert _h(2, by="grp", seed=5, prob_col="p") == _h(
        2, by="grp", seed=5, prob_col="p"
    )
    assert _h(2, by="grp", seed=5, prob_col="p") != _h(
        2, by="grp", seed=6, prob_col="p"
    )
    assert _h({"a": 1, "b": 2}, strata="grp", seed=5) == _h(
        {"b": 2, "a": 1}, strata="grp", seed=5
    )
    assert _h(frac={"a": 0.2, "b": 0.8}, strata="grp", seed=5) == _h(
        frac={"b": 0.8, "a": 0.2}, strata="grp", seed=5
    )
    assert _h({None: 1, "a": 2}, strata="grp", seed=5) == _h(
        {"a": 2, None: 1}, strata="grp", seed=5
    )
    assert _h(3) == _h(3)
    assert _h(3, seed=42) == _h(3, seed=42)
    assert _h(frac=0.5) != _h(frac=0.5)
    assert _h(3, by="grp") != _h(3, by="grp")


def test_sample_numpy_types_and_huge_int64_clamp(test_session):
    c = dc.read_values(
        id=list(range(10)),
        grp=["a"] * 5 + ["b"] * 5,
        fval=[1.0] * 5 + [2.0] * 5,
        session=test_session,
    )
    assert len(c.sample(np.int64(4)).to_values("id")) == 4
    assert (
        c.sample(np.int32(0)).to_values("id") == []
        and len(c.sample(np.uint8(3)).to_values("id")) == 3
    )

    def _same(a, b, *, check_hash=False):
        if check_hash:
            assert a._query.hash() == b._query.hash()
        assert sorted(a.to_values("id")) == sorted(b.to_values("id"))

    _same(c.sample(np.int64(4), seed=7), c.sample(4, seed=7), check_hash=True)
    _same(
        c.sample({"a": np.int64(2), "b": np.int32(1)}, strata="grp", seed=3),
        c.sample({"a": 2, "b": 1}, strata="grp", seed=3),
        check_hash=True,
    )
    _same(c.sample(2, seed=np.int64(7)), c.sample(2, seed=7))  # type: ignore[arg-type]
    _same(c.sample(frac=np.float64(0.5), seed=7), c.sample(frac=0.5, seed=7))  # type: ignore[arg-type]
    assert (
        len(c.sample({np.int64(1): 1, 2.0: 1}, strata="fval", seed=0).to_values("id"))
        == 2
    )

    huge = (1 << 63) + 55
    assert len(c.sample(huge).to_values("id")) == 10
    over = c.sample(huge, by="grp", seed=0, prob_col="p").to_records()
    assert len(over) == 10 and all(r["p"] == 1.0 for r in over)

    with pytest.raises(ValueError, match="cannot be NaN"):
        c.sample({float("nan"): 1}, strata="fval")
    s = SignalSchema({"col": _Color})
    with pytest.raises(ValueError, match="Duplicate normalized stratum key"):
        _parse_sample_args(s, {_Color.RED: 1, "red": 2}, None, None, "col", 0, None)


def test_sample_delta_disabled(test_session):
    dc.read_values(id=[1, 2, 3], session=test_session).save("delta_sample_src")
    ds = dc.read_dataset("delta_sample_src", delta=True, session=test_session)
    with pytest.raises(NotImplementedError, match="delta_unsafe=True"):
        ds.sample(2)
    with pytest.raises(NotImplementedError, match="delta_unsafe=True"):
        ds.sample(frac=0.5)
    unsafe = dc.read_dataset(
        "delta_sample_src", delta=True, delta_unsafe=True, session=test_session
    )
    assert len(unsafe.sample(2, seed=0).to_values("id")) == 2


def test_sample_datetime_literal_nul_bytes_and_dup_sys_id(
    test_session, monkeypatch, with_duplicate_sys_ids
):
    t1, t2 = datetime(2025, 1, 1, 12, tzinfo=UTC), datetime(2025, 1, 2, 12, tzinfo=UTC)
    c_dt = dc.read_values(id=[1, 2, 3, 4], ts=[t1, t1, t2, t2], session=test_session)
    assert len(c_dt.sample({t1: 1, t2: 1}, strata="ts", seed=0).to_values("id")) == 2

    t1_est = t1.astimezone(timezone(timedelta(hours=-5)))
    t2_pd = pd.Timestamp("2025-01-02 12:00:00Z")
    assert (
        len(c_dt.sample({t1_est: 1, t2_pd: 1}, strata="ts", seed=0).to_values("id"))
        == 2
    )

    if test_session.catalog.warehouse.db.dialect.name == "sqlite":
        # Even if external code (e.g. pandas.to_sql) overwrote sqlite3's global
        # datetime adapter, SQLite queries must still match UTC-normalized rows.
        monkeypatch.setitem(
            sqlite3.adapters,
            (datetime, sqlite3.PrepareProtocol),
            lambda val: val.isoformat(" "),
        )
        assert (
            len(c_dt.sample({t1: 1, t2: 1}, strata="ts", seed=0).to_values("id")) == 2
        )

    c_lit = dc.read_values(
        id=[1, 2], item=[_LitItem(k="a"), _LitItem(k="b")], session=test_session
    )
    assert c_lit.sample({"a": 1}, strata="item.k").to_values("id") == [1]

    c_nul = dc.read_values(id=[1, 2], k=["a\x00b", "a\x00c"], session=test_session)
    chosen = {
        s
        for seed in range(20)
        for s in c_nul.sample(1, by="k", seed=seed).to_values("id")
    }
    assert chosen == {1, 2}

    # Duplicate sys__id with materialize=True must not hit PK IntegrityError
    recs = (
        with_duplicate_sys_ids(
            dc.read_values(
                id=[1, 2, 3, 4],
                g=["g1", "g1", "g2", "g2"],
                t=["s1"] * 4,
                session=test_session,
            )
        )
        .sample(1, by="g", strata="t", seed=0)
        .to_list("sys.id", "g")
    )
    assert (
        len(recs) == 2
        and all(s == 1 for s, _ in recs)
        and len({g for _, g in recs}) == 1
    )


def test_sample_simple_unseeded_uses_native_rand_fast_path(test_session):
    dialect = test_session.catalog.warehouse.db.dialect
    ordered = dc.read_values(k=list(range(30)), session=test_session).order_by("k")
    order_draws = {tuple(ordered.sample(3).to_values("k")) for _ in range(10)}
    assert len(order_draws) > 1 and order_draws != {(0, 1, 2)}

    chain = dc.read_values(id=list(range(100)), session=test_session)
    unseeded = chain.sample(3)
    assert unseeded._query.hash() == chain.sample(3)._query.hash()
    assert not any(isinstance(s, SQLSample) for s in unseeded._query.steps)
    sql_text = str(unseeded._query.apply_steps().select().compile(dialect=dialect))
    assert "ORDER BY" in sql_text.upper() and "LIMIT" in sql_text.upper()
    assert "string_hash" not in sql_text.lower()

    draws = {tuple(sorted(chain.sample(3).to_values("id"))) for _ in range(5)}
    assert len(draws) > 1

    saved1 = chain.sample(3).save("sample_fresh_save_ds")
    saved2 = chain.sample(3).save("sample_fresh_save_ds")
    assert saved1.version == "1.0.0" and saved2.version == "1.0.0"

    no_prob = sorted(chain.sample(3, seed=42).to_values("id"))
    with_prob = sorted(chain.sample(3, seed=42, prob_col="p").to_values("id"))
    assert len(no_prob) == 3 and no_prob == with_prob

    ord_no_prob = sorted(chain.order_by("id").sample(3, seed=42).to_list("id"))
    ord_with_prob = sorted(
        chain.order_by("id").sample(3, seed=42, prob_col="p").to_list("id")
    )
    assert len(ord_no_prob) == 3 and ord_no_prob == ord_with_prob


def test_sample_no_sys_id_skips_non_orderable_columns(test_session):
    ch = dc.read_values(
        id=[1, 2, 3, 4],
        file=[File(path=f"f{i}.txt") for i in range(4)],
        tags=[[f"t{i}"] for i in range(4)],
        meta=[{"k": i} for i in range(4)],
        session=test_session,
    )
    unioned = ch.union(ch)
    assert "sys" not in unioned.signals_schema.values

    sampled = unioned.sample(3, seed=42)
    recs = sampled.to_records()
    assert len(recs) == 3
    assert all(isinstance(f, File) for f in sampled.to_values("file"))
    assert sorted(r["id"] for r in recs) == sorted(
        unioned.sample(3, seed=42).to_values("id")
    )

    sql_text = str(
        sampled._query.apply_steps()
        .select()
        .compile(dialect=test_session.catalog.warehouse.db.dialect)
    )
    win_order = sql_text.rsplit("OVER (ORDER BY ", 1)[1].split(")", 1)[0]
    assert "file__path" in win_order
    assert "file__location" not in win_order
    assert "tags" not in win_order
    assert "meta" not in win_order

    unioned_sub, _ = SQLSample._ensure_row_keys(
        unioned._query.apply_steps().select().subquery(), ()
    )
    pg_win_sql = str(sa.select(unioned_sub).compile(dialect=postgresql.dialect()))
    pg_win_order = pg_win_sql.split("ORDER BY ", 1)[1].split(")", 1)[0]
    assert "file__path" in pg_win_order
    assert "file__location" not in pg_win_order
    assert "tags" not in pg_win_order
    assert "meta" not in pg_win_order

    non_orderable = dc.read_values(
        tags=[["a"], ["b"], ["c"]],
        meta=[{"k": 1}, {"k": 2}, {"k": 3}],
        session=test_session,
    ).union(
        dc.read_values(
            tags=[["d"], ["e"], ["f"]],
            meta=[{"k": 4}, {"k": 5}, {"k": 6}],
            session=test_session,
        )
    )
    no_ord_sample = non_orderable.sample(2, seed=42)
    assert len(no_ord_sample.to_records()) == 2
    no_ord_sub, _ = SQLSample._ensure_row_keys(
        non_orderable._query.apply_steps().select().subquery(), ()
    )
    no_ord_sql = str(sa.select(no_ord_sub).compile(dialect=postgresql.dialect()))
    assert "row_number() OVER ()" in no_ord_sql

    tbl = sa.table(
        "non_orderable_src",
        sa.column("j1", sql_types.JSON()),
        sa.column("j2", sa.types.JSON()),
        sa.column("a1", sql_types.Array(sql_types.String())),
        sa.column("a2", sa.types.ARRAY(sa.String())),
        sa.column("n1", sa.types.NullType()),
    )
    sub, key_names = SQLSample._ensure_row_keys(sa.select(tbl).subquery(), ())
    assert len(key_names) == 1
    sub_sql = str(sa.select(sub).compile(dialect=postgresql.dialect()))
    assert "row_number() OVER ()" in sub_sql


def test_sample_simple_n_uses_top_n_limit_without_window_sort(test_session):
    chain = dc.read_values(id=list(range(50)), session=test_session)
    dialect = test_session.catalog.warehouse.db.dialect

    for n in (10, 0, 100):
        sampled = chain.sample(n, seed=42)
        sql_text = str(sampled._query.apply_steps().select().compile(dialect=dialect))
        assert "LIMIT" in sql_text.upper()
        assert "ORDER BY" in sql_text.upper()
        assert "row_number" not in sql_text.lower()
        assert "over (" not in sql_text.lower()

        with_prob = chain.sample(n, seed=42, prob_col="p")
        assert (
            "row_number"
            in str(
                with_prob._query.apply_steps().select().compile(dialect=dialect)
            ).lower()
        )
        got = sampled.to_values("id")
        expected = with_prob.to_values("id")
        assert len(got) == min(n, 50)
        assert sorted(got) == sorted(expected)
        if dialect.name == "sqlite":
            assert got == expected

    assert chain.sample(0, seed=42).to_records() == []
    assert chain.sample(10, seed=42).limit(3).count() == 3
    assert chain.sample(10, seed=42).filter(C("id") >= 0).count() == 10


def test_sample_chunk_splits_quota_disjointly(test_session):
    ds = dc.read_values(
        id=list(range(100)),
        grp=[f"g{i // 4:02d}" for i in range(100)],
        s=["a" if i < 50 else "b" for i in range(100)],
        session=test_session,
    ).save("sample_chunk_unit_ds")

    u0 = ds.sample(4).chunk(0, 2).to_values("id")
    u1 = ds.sample(4).chunk(1, 2).to_values("id")
    assert [len(u0), len(u1)] == [2, 2]
    assert set(u0).isdisjoint(set(u1)) and len(set(u0) | set(u1)) == 4

    expected_4 = set(ds.sample(4, seed=42).to_values("id"))
    d0 = ds.sample(4, seed=42).chunk(0, 2).to_values("id")
    d1 = ds.sample(4, seed=42).chunk(1, 2).to_values("id")
    assert [len(d0), len(d1)] == [2, 2]
    assert set(d0).isdisjoint(set(d1)) and set(d0) | set(d1) == expected_4
    assert ds.sample(4, seed=42).chunk(0, 2).to_values("id") == d0
    assert ds.sample(4, seed=42).chunk(1, 2).to_values("id") == d1

    expected_5 = set(ds.sample(5, seed=42).to_values("id"))
    odd0 = ds.sample(5, seed=42).chunk(0, 2).to_values("id")
    odd1 = ds.sample(5, seed=42).chunk(1, 2).to_values("id")
    assert [len(odd0), len(odd1)] == [3, 2]
    assert set(odd0).isdisjoint(set(odd1)) and set(odd0) | set(odd1) == expected_5

    tri = [ds.sample(4, seed=42).chunk(i, 3).to_values("id") for i in range(3)]
    assert [len(c) for c in tri] == [2, 1, 1]
    assert set().union(*tri) == expected_4

    assert [
        len(ds.sample(1, seed=42).chunk(i, 2).to_values("id")) for i in range(2)
    ] == [1, 0]
    assert [
        len(ds.sample(0, seed=42).chunk(i, 2).to_values("id")) for i in range(2)
    ] == [0, 0]

    expected_st = set(ds.sample({"a": 4, "b": 2}, strata="s", seed=42).to_values("id"))
    st0 = ds.sample({"a": 4, "b": 2}, strata="s", seed=42).chunk(0, 2).to_records()
    st1 = ds.sample({"a": 4, "b": 2}, strata="s", seed=42).chunk(1, 2).to_records()
    assert [len(st0), len(st1)] == [3, 3]
    all_st = st0 + st1
    assert {r["id"] for r in all_st} == expected_st
    assert sum(1 for r in all_st if r["s"] == "a") == 4
    assert sum(1 for r in all_st if r["s"] == "b") == 2

    f0 = ds.sample(frac=0.5, seed=42).chunk(0, 2).to_values("id")
    f1 = ds.sample(frac=0.5, seed=42).chunk(1, 2).to_values("id")
    assert set(f0).isdisjoint(set(f1))
    assert set(f0) | set(f1) == set(ds.sample(frac=0.5, seed=42).to_values("id"))

    expected_sf = set(ds.sample(frac=0.2, strata="s", seed=42).to_values("id"))
    sf0 = ds.sample(frac=0.2, strata="s", seed=42).chunk(0, 2).to_values("id")
    sf1 = ds.sample(frac=0.2, strata="s", seed=42).chunk(1, 2).to_values("id")
    assert set(sf0).isdisjoint(set(sf1)) and set(sf0) | set(sf1) == expected_sf


def test_sample_chunk_preserves_by_prob_col_and_limits(test_session):
    ds = dc.read_values(
        id=list(range(100)),
        grp=[f"g{i // 4:02d}" for i in range(100)],
        s=["a" if i < 50 else "b" for i in range(100)],
        session=test_session,
    ).save("sample_chunk_advanced_ds")

    # Grouped by= sampling preserves whole groups in each chunk and matches unchunked
    expected_grp = set(ds.sample(4, by="grp", seed=42).to_values("id"))
    g0 = ds.sample(4, by="grp", seed=42, prob_col="p").chunk(0, 2).to_records()
    g1 = ds.sample(4, by="grp", seed=42, prob_col="p").chunk(1, 2).to_records()
    g0_groups = Counter(r["grp"] for r in g0)
    g1_groups = Counter(r["grp"] for r in g1)
    assert len(g0_groups) == 2 and len(g1_groups) == 2
    assert set(g0_groups).isdisjoint(set(g1_groups))
    assert all(cnt == 4 for cnt in (*g0_groups.values(), *g1_groups.values()))
    assert {r["id"] for r in g0 + g1} == expected_grp
    assert all(math.isclose(r["p"], 4 / 25) for r in g0 + g1)

    # prob_col computes full-population inclusion probabilities and preserves sys cols
    expected_4 = set(ds.sample(4, seed=42).to_values("id"))
    pf0 = (
        ds.sample(4, seed=42, prob_col="p").filter(C("p") > 0).chunk(0, 2).to_records()
    )
    pf1 = (
        ds.sample(4, seed=42, prob_col="p").filter(C("p") > 0).chunk(1, 2).to_records()
    )
    assert [len(pf0), len(pf1)] == [2, 2]
    assert {r["id"] for r in pf0}.isdisjoint({r["id"] for r in pf1})
    assert {r["id"] for r in pf0 + pf1} == expected_4
    assert all(math.isclose(r["p"], 4 / 100) for r in pf0 + pf1)

    # Preceding limit() is preserved before SQLSample
    expected_pre = set(ds.order_by("id").limit(20).sample(5, seed=42).to_values("id"))
    pre0 = ds.order_by("id").limit(20).sample(5, seed=42).chunk(0, 2).to_values("id")
    pre1 = ds.order_by("id").limit(20).sample(5, seed=42).chunk(1, 2).to_values("id")
    assert [len(pre0), len(pre1)] == [3, 2]
    assert set(pre0).isdisjoint(set(pre1)) and set(pre0) | set(pre1) == expected_pre
    assert all(i < 20 for i in expected_pre)

    # Trailing limit() is chunked after SQLSample
    assert [
        len(ds.sample(4).limit(2).chunk(i, 2).to_values("id")) for i in range(2)
    ] == [1, 1]
    assert [
        len(ds.sample(4).limit(0).chunk(i, 2).to_values("id")) for i in range(2)
    ] == [0, 0]
    post_lim_expected = set(ds.sample(10, seed=42).limit(2).to_values("id"))
    post_lim = [
        ds.sample(10, seed=42).limit(2).chunk(i, 2).to_values("id") for i in range(2)
    ]
    assert [len(c) for c in post_lim] == [1, 1]
    assert set(post_lim[0]).isdisjoint(set(post_lim[1]))
    assert set(post_lim[0]) | set(post_lim[1]) == post_lim_expected
    assert [
        len(ds.sample(10, seed=42).limit(0).chunk(i, 2).to_values("id"))
        for i in range(2)
    ] == [0, 0]

    # Leading limit() before native sample(n) is preserved across chunks
    assert [ds.limit(0).sample(8).chunk(i, 2).to_values("id") for i in range(2)] == [
        [],
        [],
    ]
    ord_lim_native = [
        ds.order_by("id").limit(2).sample(8).chunk(i, 2).to_values("id")
        for i in range(2)
    ]
    assert set(ord_lim_native[0]).isdisjoint(set(ord_lim_native[1]))
    assert set(ord_lim_native[0]) | set(ord_lim_native[1]) == {0, 1}

    # Trailing order_by().limit() after SQLSample preserves exact unchunked membership
    expected_ord_lim = set(
        ds.sample(10, seed=42).order_by("id").limit(2).to_values("id")
    )
    ord_lim_chunks = [
        ds.sample(10, seed=42).order_by("id").limit(2).chunk(i, 2).to_values("id")
        for i in range(2)
    ]
    assert [len(c) for c in ord_lim_chunks] == [1, 1]
    assert set(ord_lim_chunks[0]).isdisjoint(set(ord_lim_chunks[1]))
    assert set(ord_lim_chunks[0]) | set(ord_lim_chunks[1]) == expected_ord_lim

    assert [
        ds.sample(10, seed=42)
        .limit(0)
        .order_by("id")
        .limit(2)
        .chunk(i, 2)
        .to_values("id")
        for i in range(2)
    ] == [[], []]

    expected_filt_lim = set(
        ds.sample(10, seed=42)
        .filter(C("id") > 20)
        .order_by("id")
        .limit(2)
        .to_values("id")
    )
    filt_lim_chunks = [
        ds.sample(10, seed=42)
        .filter(C("id") > 20)
        .order_by("id")
        .limit(2)
        .chunk(i, 2)
        .to_values("id")
        for i in range(2)
    ]
    assert set(filt_lim_chunks[0]).isdisjoint(set(filt_lim_chunks[1]))
    assert set(filt_lim_chunks[0]) | set(filt_lim_chunks[1]) == expected_filt_lim

    # Works even when sys__rand was stripped before sample() (select / merge)
    sel_expected = set(ds.select("id").sample(4, seed=42).to_values("id"))
    sel0 = ds.select("id").sample(4, seed=42).chunk(0, 2).to_values("id")
    sel1 = ds.select("id").sample(4, seed=42).chunk(1, 2).to_values("id")
    assert [len(sel0), len(sel1)] == [2, 2]
    assert set(sel0).isdisjoint(set(sel1)) and set(sel0) | set(sel1) == sel_expected


def test_sample_env_chunking_matches_explicit_chunk_on_union(test_session, monkeypatch):
    left = dc.read_values(id=list(range(20)), session=test_session).save(
        "sample_env_chunk_left"
    )
    right = dc.read_values(id=list(range(20, 40)), session=test_session).save(
        "sample_env_chunk_right"
    )
    unioned = left.union(right).sample(10, seed=42)
    expected = set(unioned.to_values("id"))
    explicit = [unioned.chunk(i, 2).to_values("id") for i in range(2)]
    assert set(explicit[0]).isdisjoint(set(explicit[1]))
    assert set(explicit[0]) | set(explicit[1]) == expected

    env_chunks = []
    for i in range(2):
        monkeypatch.setenv("DATACHAIN_QUERY_CHUNK_INDEX", str(i))
        monkeypatch.setenv("DATACHAIN_QUERY_CHUNK_TOTAL", "2")
        env_chunks.append(unioned.to_values("id"))
    assert env_chunks == explicit


def test_sample_scalar_frac_with_strata_exact_per_stratum(test_session):
    # Stratum "a" has 10 rows, stratum "b" has 5 rows, stratum "c" has 3 rows.
    # At frac=0.5 (rounded half up): 5.0 -> 5, 2.5 -> 3, 1.5 -> 2.
    rows_s = ["a"] * 10 + ["b"] * 5 + ["c"] * 3
    chain = dc.read_values(
        id=list(range(len(rows_s))),
        s=rows_s,
        session=test_session,
    )

    recs = chain.sample(frac=0.5, strata="s", seed=42, prob_col="p").to_records()
    counts = Counter(r["s"] for r in recs)
    assert counts == {"a": 5, "b": 3, "c": 2}
    probs = {r["s"]: r["p"] for r in recs}
    assert math.isclose(probs["a"], 5 / 10)
    assert math.isclose(probs["b"], 3 / 5)
    assert math.isclose(probs["c"], 2 / 3)

    # Deterministic for fixed seed, different across seeds
    assert sorted(r["id"] for r in recs) == sorted(
        chain.sample(frac=0.5, strata="s", seed=42).to_values("id")
    )
    assert sorted(r["id"] for r in recs) != sorted(
        chain.sample(frac=0.5, strata="s", seed=99).to_values("id")
    )

    assert chain.sample(frac=0.0, strata="s", seed=42, prob_col="p").to_records() == []
    all_recs = chain.sample(frac=1.0, strata="s", seed=42, prob_col="p").to_records()
    assert len(all_recs) == len(rows_s) and all(r["p"] == 1.0 for r in all_recs)

    # With by= grouped strata (variable group sizes): exact per-stratum group counts
    # "a": 6 groups (sizes 1,2,3,1,2,3); "b": 5 groups (sizes 2,2,2,2,2)
    grp_specs = [(f"a{i}", "a", (i % 3) + 1) for i in range(6)] + [
        (f"b{i}", "b", 2) for i in range(5)
    ]
    g_rows = [(g, s) for g, s, sz in grp_specs for _ in range(sz)]
    g_sizes = {g: sz for g, _, sz in grp_specs}
    g_chain = dc.read_values(
        id=list(range(len(g_rows))),
        grp=[r[0] for r in g_rows],
        s=[r[1] for r in g_rows],
        session=test_session,
    )
    g_recs = g_chain.sample(
        frac=0.5, by="grp", strata="s", seed=7, prob_col="p"
    ).to_records()
    a_grps = {r["grp"] for r in g_recs if r["s"] == "a"}
    b_grps = {r["grp"] for r in g_recs if r["s"] == "b"}
    assert len(a_grps) == 3 and len(b_grps) == 3
    grp_row_counts = Counter(r["grp"] for r in g_recs)
    assert all(cnt == g_sizes[g] for g, cnt in grp_row_counts.items())
    assert all(math.isclose(r["p"], 3 / 6 if r["s"] == "a" else 3 / 5) for r in g_recs)


def test_sample_exact_column_resolution_and_case_insensitive_labels(test_session):
    c_prefix = dc.read_values(
        id=[1, 2, 3, 4],
        grp=["a", "a", "b", "b"],
        grp__extra=[10, 20, 30, 40],
        session=test_session,
    )
    pref_recs = c_prefix.sample({"a": 1, "b": 1}, strata="grp", seed=0).to_records()
    assert len(pref_recs) == 2 and {r["grp"] for r in pref_recs} == {"a", "b"}
    pref_by = c_prefix.sample(1, by="grp", seed=0).to_records()
    assert len(pref_by) == 2 and len({r["grp"] for r in pref_by}) == 1

    c_upper = dc.read_values(
        id=[1, 2, 3, 4],
        __DC_SAMPLE_U=["x", "x", "y", "y"],
        __DC_SAMPLE_Q=["a", "a", "b", "b"],
        __DC_SAMPLE_RN=[1, 2, 3, 4],
        session=test_session,
    )
    up_recs = c_upper.sample(
        1, by="__DC_SAMPLE_U", strata="__DC_SAMPLE_Q", seed=0, prob_col="p"
    ).to_records()
    assert len(up_recs) == 4 and all(r["p"] == 1.0 for r in up_recs)


def test_sample_large_int_strata_quotas_stay_exact(test_session):
    chain = dc.read_values(
        id=[1, 2, 3, 4], grp=["a", "a", "b", "b"], session=test_session
    )
    big_q = (1 << 53) + 5
    big_chain = chain.sample({"a": big_q}, strata="grp", seed=0)
    sample_step = next(s for s in big_chain._query.steps if isinstance(s, SQLSample))
    assert sample_step.target == ((("a",), big_q),)
    assert isinstance(sample_step.target[0][1], int)
    assert len(big_chain.to_records()) == 2


def test_sample_literal_and_enum_membership_validation(test_session):
    c_lit = dc.read_values(
        id=[1, 2], item=[_LitItem(k="a"), _LitItem(k="b")], session=test_session
    )
    assert (
        len(c_lit.sample({np.str_("a"): 1}, strata="item.k", seed=0).to_records()) == 1
    )
    with pytest.raises(ValueError, match="not a valid member"):
        c_lit.sample({"c": 1}, strata="item.k")

    s_ilit = SignalSchema({"k": Literal[1, 2]})
    assert _parse_sample_args(s_ilit, {np.int64(1): 1}, None, None, "k", 0, None)[
        1
    ] == (((1,), 1),)
    with pytest.raises(ValueError, match="not a valid member"):
        _parse_sample_args(s_ilit, {3: 1}, None, None, "k", 0, None)
    with pytest.raises(ValueError, match="not a valid member"):
        _parse_sample_args(s_ilit, {True: 1}, None, None, "k", 0, None)

    class _FloatEnum(Enum):
        OK = 1.0
        BIG = float(1 << 53)
        NAN = float("nan")

    s_enum = SignalSchema({"col": _Color})
    with pytest.raises(ValueError, match="not a valid _Color value"):
        _parse_sample_args(s_enum, {"green": 1}, None, None, "col", 0, None)
    s_fenum = SignalSchema({"col": _FloatEnum})
    with pytest.raises(ValueError, match="cannot be NaN"):
        _parse_sample_args(s_fenum, {_FloatEnum.NAN: 1}, None, None, "col", 0, None)
    assert _parse_sample_args(s_fenum, {1: 1}, None, None, "col", 0, None)[1] == (
        ((1.0,), 1),
    )
    with pytest.raises(ValueError, match="not a valid _FloatEnum value"):
        _parse_sample_args(s_fenum, {(1 << 53) + 1: 1}, None, None, "col", 0, None)


def test_sample_datetime_strata_microseconds_and_canonicalization(test_session):
    t_us = datetime(2025, 1, 1, 12, 0, 0, 123456, tzinfo=UTC)
    t_s = datetime(2025, 1, 1, 12, 0, 0, 0, tzinfo=UTC)
    c_us = dc.read_values(
        id=[1, 2, 3, 4], ts=[t_us, t_us, t_s, t_s], session=test_session
    )
    us_ids = sorted(
        c_us.sample(
            {t_us.astimezone(timezone(timedelta(hours=-5))): 2}, strata="ts", seed=0
        ).to_values("id")
    )
    assert us_ids == [1, 2]

    t_naive = datetime(2025, 1, 1, 12, 0, 0)
    t_utc = datetime(2025, 1, 1, 12, 0, 0, tzinfo=UTC)
    t_est = t_utc.astimezone(timezone(timedelta(hours=-5)))
    with pytest.raises(ValueError, match="Duplicate normalized stratum key"):
        c_us.sample({t_naive: 1, t_utc: 2}, strata="ts", seed=0)
    with pytest.raises(ValueError, match="Duplicate normalized stratum key"):
        c_us.sample({t_utc: 2, t_naive: 1}, strata="ts", seed=0)
    assert (
        c_us.sample({t_naive: 1}, strata="ts", seed=0)._query.hash()
        == c_us.sample({t_utc: 1}, strata="ts", seed=0)._query.hash()
        == c_us.sample({t_est: 1}, strata="ts", seed=0)._query.hash()
    )


def test_sample_outer_merge_nullable_columns(test_session):
    left = dc.read_values(
        id=[1, 2],
        file=[File(path="a.txt"), File(path="b.txt")],
        session=test_session,
    )
    right = dc.read_values(id=[1], extra=[10], session=test_session)
    outer = left.merge(right, on="id", inner=False)
    assert len(outer.sample(1, by="file", seed=0).to_records()) == 1


def test_sample_parquet_projection_pushdown(test_session, tmp_path):
    pq_path = tmp_path / "wide.parquet"
    pd.DataFrame(
        {
            "id": list(range(20)),
            "grp": [f"g{i // 2}" for i in range(20)],
            "s": ["a" if i < 10 else "b" for i in range(20)],
            "unused_col": ["payload"] * 20,
        }
    ).to_parquet(pq_path)
    pq_chain = (
        dc.read_parquet(pq_path.as_uri(), session=test_session)
        .sample(2, by="grp", strata="s", seed=42)
        .select("id")
    )
    sample_steps = [s for s in pq_chain._query.steps if isinstance(s, SQLSample)]
    assert len(sample_steps) == 1
    assert sample_steps[0].used_columns() == {"grp", "s"}
    from datachain.query.pushdown import narrow_step

    read_step = pq_chain._query.steps[0]
    projected = narrow_step(read_step, pq_chain._query.steps[1:])
    assert "unused_col" not in projected.udf.output
    assert len(pq_chain.to_values("id")) == 8
