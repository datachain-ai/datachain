import random
from collections import Counter
from decimal import Decimal
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

import datachain as dc
from datachain import C, File
from datachain.lib.signal_schema import SignalResolvingError
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.pushdown import narrow_step
from datachain.query.sample import SQLSplit
from datachain.toolkit import train_test_split
from tests.utils import clickhouse_dialect


class _Episode(dc.DataModel):
    id: int
    task: str


def test_split_validation_errors(test_session):
    chain = dc.read_values(
        id=[1, 2, 3, 4],
        grp=["a", "a", "b", "b"],
        s=["x", "x", "y", "y"],
        ep=[_Episode(id=1, task="pick")] * 4,
        session=test_session,
    )

    cases: list[tuple[tuple, dict, type[Exception], str | None]] = [
        # < 2 splits
        (([],), {}, ValueError, "at least two"),
        (([1.0],), {}, ValueError, "at least two"),
        (({},), {}, ValueError, "at least two"),
        (({"a": 1.0},), {}, ValueError, "at least two"),
        # invalid weights container / keys
        (("ab",), {}, TypeError, "weights must be"),
        ((b"ab",), {}, TypeError, "weights must be"),
        ((123,), {}, TypeError, "weights must be"),
        (({1: 0.5, 2: 0.5},), {}, TypeError, "Weight keys must be str"),
        # bool / non-real weights
        (([True, False],), {}, TypeError, "real numbers"),
        (([1, True],), {}, TypeError, "real numbers"),
        (([np.bool_(True), 1.0],), {}, TypeError, "real numbers"),
        (({"a": True, "b": 1},), {}, TypeError, "real numbers"),
        ((["0.5", "0.5"],), {}, TypeError, "real numbers"),
        # negative / NaN / inf / zero-sum weights
        (([-1, 1],), {}, ValueError, "non-negative"),
        (({"a": -0.5, "b": 1.0},), {}, ValueError, "non-negative"),
        (([float("nan"), 1.0],), {}, ValueError, "finite"),
        (([float("inf"), 1.0],), {}, ValueError, "finite"),
        (([float("-inf"), 1.0],), {}, ValueError, "finite"),
        (([0, 0],), {}, ValueError, "Sum of weights must be positive"),
        (([0.0, 0.0, 0.0],), {}, ValueError, "Sum of weights must be positive"),
        (({"a": 0, "b": 0},), {}, ValueError, "Sum of weights must be positive"),
        # exact / strata / seed / by / strata validation
        (([0.5, 0.5],), {"strata": "s", "exact": False}, ValueError, "exact=False"),
        (([0.5, 0.5],), {"exact": 1}, TypeError, "exact must be"),
        (([0.5, 0.5],), {"seed": True}, TypeError, "seed must be"),
        (([0.5, 0.5],), {"seed": "0"}, TypeError, "seed must be"),
        (([0.5, 0.5],), {"by": "nonexistent"}, SignalResolvingError, None),
        (([0.5, 0.5],), {"strata": "nonexistent"}, SignalResolvingError, None),
        (([0.5, 0.5],), {"by": ""}, ValueError, "empty"),
        (([0.5, 0.5],), {"strata": []}, ValueError, "empty"),
        (([0.5, 0.5],), {"by": 123}, TypeError, None),
        # split_col validation
        (([0.5, 0.5],), {"split_col": 123}, TypeError, "split_col"),
        (([0.5, 0.5],), {"split_col": ""}, ValueError, "split_col"),
        (([0.5, 0.5],), {"split_col": " "}, ValueError, "split_col"),
        (([0.5, 0.5],), {"split_col": "a.b"}, ValueError, "split_col"),
        (([0.5, 0.5],), {"split_col": "a__b"}, ValueError, "split_col"),
        (([0.5, 0.5],), {"split_col": "sys.id"}, ValueError, "split_col"),
        (([0.5, 0.5],), {"split_col": "sys__id"}, ValueError, "split_col"),
    ]
    for args, kwargs, exc, match in cases:
        with pytest.raises(exc, match=match):
            train_test_split(chain, *args, **kwargs)

    for col in ("sys", "SYS", "id", "ID", "grp", "ep"):
        with pytest.raises(DataChainColumnError):
            train_test_split(chain, [0.5, 0.5], split_col=col)

    # Iterables (tuples, generators), Decimal, and huge finite weights work cleanly
    gen_parts = train_test_split(chain, (w for w in (0.5, 0.5)), seed=0)
    assert sorted(gen_parts[0].to_values("id") + gen_parts[1].to_values("id")) == [
        1,
        2,
        3,
        4,
    ]
    dec_parts = train_test_split(
        chain, [Decimal("0.7"), Decimal("0.3")], seed=0, exact=True
    )
    assert [len(p.to_values("id")) for p in dec_parts] == [3, 1]
    dec_map = train_test_split(
        chain, {"train": Decimal("0.5"), "test": Decimal("0.5")}, seed=0, exact=True
    )
    assert [len(p.to_values("id")) for p in dec_map.values()] == [2, 2]
    with pytest.raises(ValueError, match="finite"):
        train_test_split(chain, [Decimal("NaN"), Decimal(1)])
    with pytest.raises(ValueError, match="non-negative"):
        train_test_split(chain, [Decimal("-0.1"), Decimal(1)])
    huge_parts = train_test_split(chain, [1e308, 1e308], seed=0, exact=True)
    assert [len(p.to_values("id")) for p in huge_parts] == [2, 2]

    # Non-scalar / unorderable by= and strata= columns (dict, list, whole File)
    non_scalar = dc.read_values(
        id=[1, 2, 3, 4],
        meta=[{"k": 1}, {"k": 2}, {"k": 1}, {"k": 2}],
        tags=[["a"], ["b"], ["a"], ["b"]],
        file=[File(path=f"f{i}.txt") for i in range(4)],
        session=test_session,
    )
    for col in ("meta", "tags", "file"):
        with pytest.raises(DataChainParamsError, match="unsupported non-scalar"):
            train_test_split(non_scalar, [0.5, 0.5], by=col)
        with pytest.raises(DataChainParamsError, match="unsupported non-scalar"):
            train_test_split(non_scalar, [0.5, 0.5], strata=col)
    # Scalar leaf of File works cleanly
    f_tr, f_te = train_test_split(
        non_scalar, [0.5, 0.5], seed=0, by="file.path", exact=True
    )
    assert len(f_tr.to_values("id")) == 2 and len(f_te.to_values("id")) == 2


def test_split_hash_mode_single_pass_and_seed_semantics(test_session):
    dialect = test_session.catalog.warehouse.db.dialect
    chain = dc.read_values(id=list(range(200)), session=test_session)

    train, test = train_test_split(chain, [0.7, 0.3], seed=42)
    sql = str(train._query.apply_steps().select().compile(dialect=dialect)).upper()
    assert "ORDER BY" not in sql
    assert "OVER (" not in sql

    tr_ids = set(train.to_values("id"))
    te_ids = set(test.to_values("id"))
    assert tr_ids.isdisjoint(te_ids)
    assert tr_ids | te_ids == set(range(200))
    assert 110 < len(tr_ids) < 170

    # Normalized weights produce identical hashes and results
    train_scaled, _ = train_test_split(chain, [7, 3], seed=42)
    assert train._query.hash() == train_scaled._query.hash()
    assert set(train_scaled.to_values("id")) == tr_ids

    # numpy integer seed matches Python int seed
    train_np, _ = train_test_split(chain, [0.7, 0.3], seed=np.int64(42))  # type: ignore[arg-type]
    assert train._query.hash() == train_np._query.hash()

    # seed=None draws ONE shared seed per call (disjoint & complete),
    # and draws a fresh seed across separate calls.
    rng_state = random.getstate()
    try:
        draws = set()
        for _ in range(4):
            random.seed(0)
            a, b = train_test_split(chain, [0.5, 0.5])
            sa_ids = set(a.to_values("id"))
            sb_ids = set(b.to_values("id"))
            assert sa_ids.isdisjoint(sb_ids)
            assert sa_ids | sb_ids == set(range(200))
            draws.add(tuple(sorted(sa_ids)))
        assert len(draws) > 1
    finally:
        random.setstate(rng_state)


def test_split_exact_unstratified_and_integer_products(test_session):
    for n, weights, expected in (
        (10, [0.7, 0.2, 0.1], [7, 2, 1]),
        (100, [0.7, 0.2, 0.1], [70, 20, 10]),
        (100, [0.29, 0.71], [29, 71]),
        (100, [0.14, 0.86], [14, 86]),
        (5, [1, 1], [3, 2]),
        (1, [0.7, 0.3], [1, 0]),
    ):
        chain = dc.read_values(id=list(range(n)), session=test_session)
        parts = train_test_split(chain, weights, seed=7, exact=True)
        id_sets = [set(p.to_values("id")) for p in parts]
        assert [len(s) for s in id_sets] == expected
        assert sum(len(s) for s in id_sets) == n
        assert set().union(*id_sets) == set(range(n))


def test_split_stratified_exact_integer_products_and_unbiased_singletons(test_session):
    # Exact integer products per stratum across many seeds (tests IEEE-754 boundaries)
    rows_s = ["a"] * 10 + ["b"] * 100
    chain = dc.read_values(
        id=list(range(len(rows_s))),
        s=rows_s,
        session=test_session,
    )
    for seed in range(5):
        parts = train_test_split(chain, [0.7, 0.2, 0.1], seed=seed, strata="s")
        counts_per_split = [Counter(p.to_values("s")) for p in parts]
        assert [c["a"] for c in counts_per_split] == [7, 2, 1]
        assert [c["b"] for c in counts_per_split] == [70, 20, 10]
        all_ids = [set(p.to_values("id")) for p in parts]
        assert sum(len(x) for x in all_ids) == 110
        assert set().union(*all_ids) == set(range(110))

        # IEEE-754 boundary products:
        # 0.29 * 100 = 28.999999999999996, 0.14 * 100 = 14.000000000000002
        p29 = train_test_split(chain, [0.29, 0.71], seed=seed, strata="s")
        assert [Counter(p.to_values("s"))["b"] for p in p29] == [29, 71]
        p14 = train_test_split(chain, [0.14, 0.86], seed=seed, strata="s")
        assert [Counter(p.to_values("s"))["b"] for p in p14] == [14, 86]

    # Singleton strata: unbiased systematic rounding avoids 100%/0% collapse
    singletons = dc.read_values(
        id=list(range(200)),
        s=[f"s{i}" for i in range(200)],
        session=test_session,
    )
    train_ds, test_ds = train_test_split(singletons, [0.7, 0.3], seed=42, strata="s")
    train_ids = set(train_ds.to_values("id"))
    test_ids = set(test_ds.to_values("id"))
    assert train_ids.isdisjoint(test_ids)
    assert train_ids | test_ids == set(range(200))
    assert 115 <= len(train_ids) <= 165
    assert 35 <= len(test_ids) <= 85

    # Tiny strata (size 2 each, 100 strata) with [0.7, 0.3] -> ~140/60 overall
    tiny = dc.read_values(
        id=list(range(200)),
        s=[f"t{i // 2}" for i in range(200)],
        session=test_session,
    )
    t_tr, t_te = train_test_split(tiny, [0.7, 0.3], seed=42, strata="s")
    t_tr_counts = Counter(t_tr.to_values("s"))
    t_te_counts = Counter(t_te.to_values("s"))
    # Each 2-row stratum gets either (2, 0) or (1, 1) under [0.7, 0.3]
    for k in {f"t{i}" for i in range(100)}:
        assert t_tr_counts[k] + t_te_counts[k] == 2
        assert t_tr_counts[k] in (1, 2)
    assert 120 <= sum(t_tr_counts.values()) <= 160


def test_split_by_group_preservation_and_strata_integrity(
    test_session, with_duplicate_sys_ids
):
    # Variable-size groups across 2 strata (10 groups in "a", 10 groups in "b")
    specs = [(f"a{i}", "a", (i % 3) + 1) for i in range(10)] + [
        (f"b{i}", "b", (i % 4) + 1) for i in range(10)
    ]
    rows = [(g, s) for g, s, sz in specs for _ in range(sz)]
    expected_sizes = {g: sz for g, _, sz in specs}
    chain = dc.read_values(
        id=list(range(len(rows))),
        grp=[r[0] for r in rows],
        s=[r[1] for r in rows],
        session=test_session,
    )

    # Hash mode with by=
    h_tr, h_te = train_test_split(chain, [0.7, 0.3], seed=42, by="grp")
    h_tr_grps = Counter(h_tr.to_values("grp"))
    h_te_grps = Counter(h_te.to_values("grp"))
    assert set(h_tr_grps).isdisjoint(set(h_te_grps))
    assert set(h_tr_grps) | set(h_te_grps) == set(expected_sizes)
    assert all(
        cnt == expected_sizes[g] for g, cnt in (*h_tr_grps.items(), *h_te_grps.items())
    )

    # Exact mode with by= (20 groups -> 14 / 6 groups)
    e_tr, e_te = train_test_split(chain, [0.7, 0.3], seed=42, by="grp", exact=True)
    e_tr_grps = Counter(e_tr.to_values("grp"))
    e_te_grps = Counter(e_te.to_values("grp"))
    assert len(e_tr_grps) == 14 and len(e_te_grps) == 6
    assert set(e_tr_grps).isdisjoint(set(e_te_grps))
    assert all(
        cnt == expected_sizes[g] for g, cnt in (*e_tr_grps.items(), *e_te_grps.items())
    )

    # Stratified + grouped: exact 7/3 groups in each stratum, whole groups preserved
    s_tr, s_te = train_test_split(chain, [0.7, 0.3], seed=42, by="grp", strata="s")
    s_tr_recs = s_tr.to_records()
    s_te_recs = s_te.to_records()
    assert len({r["grp"] for r in s_tr_recs if r["s"] == "a"}) == 7
    assert len({r["grp"] for r in s_te_recs if r["s"] == "a"}) == 3
    assert len({r["grp"] for r in s_tr_recs if r["s"] == "b"}) == 7
    assert len({r["grp"] for r in s_te_recs if r["s"] == "b"}) == 3
    all_grp_counts = Counter(r["grp"] for r in s_tr_recs)
    all_grp_counts_te = Counter(r["grp"] for r in s_te_recs)
    assert set(all_grp_counts).isdisjoint(set(all_grp_counts_te))
    assert all(
        cnt == expected_sizes[g]
        for g, cnt in (*all_grp_counts.items(), *all_grp_counts_te.items())
    )

    # Multi-column by= and nested DataModel columns
    ep_chain = dc.read_values(
        id=list(range(8)),
        ep=[
            _Episode(id=(i // 2) + 1, task="pick" if i < 4 else "place")
            for i in range(8)
        ],
        session=test_session,
    )
    ep_tr, ep_te = train_test_split(
        ep_chain, [0.5, 0.5], seed=5, by="ep.id", strata="ep.task"
    )
    assert len(ep_tr.to_records()) == 4 and len(ep_te.to_records()) == 4
    assert {e.id for e in ep_tr.to_values("ep")}.isdisjoint(
        {e.id for e in ep_te.to_values("ep")}
    )

    # Stratum-splits-group integrity check (non-null and null-vs-non-null)
    bad = dc.read_values(
        id=[1, 2, 3, 4],
        grp=["g1", "g1", "g2", "g2"],
        s=["a", "b", "a", "a"],
        session=test_session,
    )
    bad_null = dc.read_values(
        id=[1, 2, 3, 4],
        grp=["g1", "g1", "g2", "g2"],
        s=["a", None, None, None],
        output={"id": int, "grp": str, "s": str | None},
        session=test_session,
    )
    for src in (bad, bad_null):
        with pytest.raises(ValueError, match="Stratum splits group"):
            train_test_split(src, [0.5, 0.5], by="grp", strata="s")[0].to_records()
        with pytest.raises(ValueError, match="Stratum splits group"):
            train_test_split(
                src, [0.5, 0.5], by="grp", strata="s", split_col="sp"
            ).to_records()

    # Allowed when strata is a subset of by
    ok_parts = train_test_split(bad, [0.5, 0.5], seed=0, by=["grp", "s"], strata="s")
    assert sorted(p for part in ok_parts for p in part.to_values("id")) == [1, 2, 3, 4]

    # Single UDF execution + duplicate sys__id with materialize=True
    calls: list[int] = []

    def tag_fn(id: int, grp: str) -> str:
        calls.append(id)
        return f"s_{grp}"

    udf_chain = with_duplicate_sys_ids(
        dc.read_values(id=[1, 2, 3, 4], grp=["a", "a", "b", "b"], session=test_session)
        .settings(ephemeral=True)
        .map(tag=tag_fn, params=["id", "grp"], output=str),
        verify=False,
    )
    labeled_udf = train_test_split(
        udf_chain, [0.5, 0.5], seed=0, by="grp", strata="tag", split_col="sp"
    )
    assert calls == []
    rows_sys = labeled_udf.to_list("sys.id", "grp", "sp")
    assert Counter(calls) == {1: 1, 2: 1, 3: 1, 4: 1}
    assert len(rows_sys) == 4 and all(sid == 1 for sid, _, _ in rows_sys)


def test_split_dict_weights_and_split_col_agreement(test_session):
    chain = dc.read_values(
        id=list(range(60)),
        grp=[f"g{i // 2:02d}" for i in range(60)],
        s=["x" if i < 30 else "y" for i in range(60)],
        session=test_session,
    )

    for kw in (
        {},
        {"exact": True},
        {"strata": "s"},
        {"by": "grp"},
        {"by": "grp", "strata": "s"},
    ):
        # Sequence weights: filter mode vs split_col int
        seq_parts = train_test_split(chain, [0.5, 0.3, 0.2], seed=42, **kw)
        seq_lbl = train_test_split(
            chain, [0.5, 0.3, 0.2], seed=42, split_col="sp", **kw
        )
        assert seq_lbl.schema["sp"] is int
        lbl_by_sp: dict[int, set[int]] = {0: set(), 1: set(), 2: set()}
        for row_id, sp in seq_lbl.to_list("id", "sp"):
            assert isinstance(sp, int)
            lbl_by_sp[sp].add(row_id)
        for idx, part in enumerate(seq_parts):
            assert set(part.to_values("id")) == lbl_by_sp[idx]

        # Mapping weights: dict[str, DataChain] vs split_col str
        w_map = {"train": 0.5, "val": 0.3, "test": 0.2}
        map_parts = train_test_split(chain, w_map, seed=42, **kw)
        assert list(map_parts.keys()) == ["train", "val", "test"]
        map_lbl = train_test_split(chain, w_map, seed=42, split_col="split", **kw)
        assert map_lbl.schema["split"] is str
        lbl_by_name: dict[str, set[int]] = {"train": set(), "val": set(), "test": set()}
        for row_id, name in map_lbl.to_list("id", "split"):
            assert isinstance(name, str)
            lbl_by_name[name].add(row_id)
        for name, part in map_parts.items():
            assert set(part.to_values("id")) == lbl_by_name[name]
        # Sequence and mapping with identical weights produce identical partitions
        for idx, name in enumerate(("train", "val", "test")):
            assert lbl_by_sp[idx] == lbl_by_name[name]

    # Downstream filter and save on split_col chain
    saved = (
        train_test_split(
            chain, {"train": 0.8, "test": 0.2}, seed=7, split_col="split", exact=True
        )
        .filter(C("split") == "test")
        .save("split_col_saved_ds")
    )
    assert saved.count() == 12


def test_split_zero_weights_and_empty_chain(test_session):
    chain = dc.read_values(
        id=list(range(20)),
        s=["a"] * 10 + ["b"] * 10,
        session=test_session,
    )

    for exact_kw in ({"exact": False}, {"exact": True}, {"strata": "s"}):
        # [1.0, 0.0]
        p0, p1 = train_test_split(chain, [1.0, 0.0], seed=0, **exact_kw)
        assert sorted(p0.to_values("id")) == list(range(20))
        assert p1.to_values("id") == []
        lbl_10 = train_test_split(chain, [1.0, 0.0], seed=0, split_col="sp", **exact_kw)
        assert set(lbl_10.to_values("sp")) == {0}

        # [0.0, 1.0]
        q0, q1 = train_test_split(chain, [0.0, 1.0], seed=0, **exact_kw)
        assert q0.to_values("id") == []
        assert sorted(q1.to_values("id")) == list(range(20))
        lbl_01 = train_test_split(chain, [0.0, 1.0], seed=0, split_col="sp", **exact_kw)
        assert set(lbl_01.to_values("sp")) == {1}

        # [0.5, 0.0, 0.5] and mapping equivalent
        r0, r1, r2 = train_test_split(chain, [0.5, 0.0, 0.5], seed=0, **exact_kw)
        assert r1.to_values("id") == []
        s0, s2 = set(r0.to_values("id")), set(r2.to_values("id"))
        assert s0.isdisjoint(s2) and s0 | s2 == set(range(20))

        m_lbl = train_test_split(
            chain,
            {"train": 0.5, "val": 0.0, "test": 0.5},
            seed=0,
            split_col="sp",
            **exact_kw,
        )
        assert set(m_lbl.to_values("sp")) == {"train", "test"}

        # Single active named split
        m_one = train_test_split(
            chain,
            {"a": 0.0, "b": 1.0, "c": 0.0},
            seed=0,
            split_col="sp",
            **exact_kw,
        )
        assert set(m_one.to_values("sp")) == {"b"}

    # Empty chain across all modes
    empty = dc.read_values(
        id=[],
        grp=[],
        s=[],
        output={"id": int, "grp": str, "s": str},
        session=test_session,
    )
    for kw in (
        {},
        {"exact": True},
        {"strata": "s"},
        {"by": "grp", "strata": "s"},
    ):
        parts = train_test_split(empty, [0.7, 0.3], seed=0, **kw)
        assert [p.to_records() for p in parts] == [[], []]
        dparts = train_test_split(empty, {"train": 0.7, "test": 0.3}, seed=0, **kw)
        assert [p.to_records() for p in dparts.values()] == [[], []]
        lbl_i = train_test_split(empty, [0.7, 0.3], seed=0, split_col="sp", **kw)
        assert lbl_i.schema["sp"] is int and lbl_i.to_records() == []
        lbl_s = train_test_split(
            empty, {"train": 0.7, "test": 0.3}, seed=0, split_col="sp", **kw
        )
        assert lbl_s.schema["sp"] is str and lbl_s.to_records() == []


def test_split_null_by_strata_and_internal_col_collisions(test_session):
    chain = dc.read_values(
        id=list(range(1, 13)),
        grp=[None, None, "", "", "g1", "g1", "g2", "g2", "g3", "g3", "g4", "g4"],
        s=[None, None, "", "", "", "", "s1", "s1", "s1", "s1", "s1", "s1"],
        output={"id": int, "grp": str | None, "s": str | None},
        session=test_session,
    )
    train_ds, test_ds = train_test_split(
        chain, [0.5, 0.5], seed=0, by="grp", strata="s"
    )
    train_recs = train_ds.to_records()
    test_recs = test_ds.to_records()
    assert {r["grp"] for r in train_recs}.isdisjoint({r["grp"] for r in test_recs})
    assert {r["id"] for r in train_recs} | {r["id"] for r in test_recs} == set(
        range(1, 13)
    )
    # None and "" groups stay whole (2 rows each)
    for recs in (train_recs, test_recs):
        counts = Counter(r["grp"] for r in recs)
        assert all(c == 2 for c in counts.values())

    # Internal __dc_split_* column collisions (including uppercase)
    col_chain = dc.read_values(
        id=[1, 2, 3, 4],
        __dc_split_u=["g1", "g1", "g2", "g2"],
        __DC_SPLIT_RN=["s1", "s1", "s2", "s2"],
        __dc_split_ns=[1, 2, 3, 4],
        __dc_split_r=[1, 2, 3, 4],
        session=test_session,
    )
    c_lbl = train_test_split(
        col_chain,
        [0.5, 0.5],
        seed=0,
        by="__dc_split_u",
        strata="__DC_SPLIT_RN",
        split_col="sp",
    )
    assert len(c_lbl.to_records()) == 4


def test_split_unpersisted_parquet_union_projection_pushdown(
    test_session, tmp_path, monkeypatch
):
    pq_path = tmp_path / "wide.parquet"
    pd.DataFrame(
        {
            "id": list(range(40)),
            "grp": [f"g{i // 2:02d}" for i in range(40)],
            "s": ["a" if i < 20 else "b" for i in range(40)],
            "unused_col": ["payload"] * 40,
        }
    ).to_parquet(pq_path)

    monkeypatch.setattr(dc.DataChain, "persist", Mock(side_effect=AssertionError))

    pq_chain = dc.read_parquet(pq_path.as_uri(), session=test_session)
    # 1. Default hash mode projection pushdown (tracks sys__id like SQLSample)
    p_tr, p_te = train_test_split(pq_chain, [0.7, 0.3], seed=42)
    p_tr_sel = p_tr.select("id")
    split_step = next(s for s in p_tr_sel._query.steps if isinstance(s, SQLSplit))
    assert split_step.used_columns() == {"sys__id"}
    projected = narrow_step(p_tr_sel._query.steps[0], p_tr_sel._query.steps[1:])
    assert "unused_col" not in projected.udf.output

    # Deterministic across independent calls without persist
    p_tr2, p_te2 = train_test_split(pq_chain, [0.7, 0.3], seed=42)
    tr_ids = set(p_tr_sel.to_values("id"))
    te_ids = set(p_te.select("id").to_values("id"))
    assert tr_ids.isdisjoint(te_ids) and tr_ids | te_ids == set(range(40))
    assert tr_ids == set(p_tr2.to_values("id"))
    assert te_ids == set(p_te2.to_values("id"))

    # 2. Grouped + stratified split_col projection pushdown
    s_lbl = train_test_split(
        pq_chain,
        {"train": 0.5, "test": 0.5},
        seed=42,
        by="grp",
        strata="s",
        split_col="sp",
    ).select("id", "sp")
    lbl_step = next(s for s in s_lbl._query.steps if isinstance(s, SQLSplit))
    assert lbl_step.used_columns() == {"grp", "s"}
    projected_lbl = narrow_step(s_lbl._query.steps[0], s_lbl._query.steps[1:])
    assert "unused_col" not in projected_lbl.udf.output
    assert len(s_lbl.to_records()) == 40

    # 3. Union without sys__id stays lazy & deterministic
    left = dc.read_values(id=list(range(10)), session=test_session)
    right = dc.read_values(id=list(range(10, 20)), session=test_session)
    unioned = left.union(right)
    assert "sys" not in unioned.signals_schema.values
    u1 = [
        sorted(p.to_values("id")) for p in train_test_split(unioned, [0.6, 0.4], seed=9)
    ]
    u2 = [
        sorted(p.to_values("id")) for p in train_test_split(unioned, [0.6, 0.4], seed=9)
    ]
    assert u1 == u2
    assert sorted(u1[0] + u1[1]) == list(range(20))


def test_split_chunking_all_modes(test_session):
    ds = dc.read_values(
        id=list(range(80)),
        grp=[f"g{i // 4:02d}" for i in range(80)],
        s=["a" if i < 40 else "b" for i in range(80)],
        session=test_session,
    ).save("split_chunk_unit_ds")

    # Hash filter mode chunked
    tr, _te = train_test_split(ds, [0.7, 0.3], seed=42)
    expected_tr = set(tr.to_values("id"))
    tr_chunks = [tr.chunk(i, 3).to_values("id") for i in range(3)]
    assert sum(len(c) for c in tr_chunks) == len(expected_tr)
    assert set().union(*tr_chunks) == expected_tr

    # Exact stratified + grouped filter mode: chunks keep whole groups intact
    gtr, _ = train_test_split(ds, [0.6, 0.4], seed=42, by="grp", strata="s")
    expected_gtr = set(gtr.to_values("id"))
    g0 = gtr.chunk(0, 2).to_records()
    g1 = gtr.chunk(1, 2).to_records()
    g0_grps = Counter(r["grp"] for r in g0)
    g1_grps = Counter(r["grp"] for r in g1)
    assert set(g0_grps).isdisjoint(set(g1_grps))
    assert all(c == 4 for c in (*g0_grps.values(), *g1_grps.values()))
    assert {r["id"] for r in g0 + g1} == expected_gtr

    # split_col label mode chunked: labels match unchunked exactly, whole groups intact
    lbl = train_test_split(
        ds,
        {"train": 0.6, "test": 0.4},
        seed=42,
        by="grp",
        strata="s",
        split_col="sp",
    )
    expected_map = dict(lbl.to_list("id", "sp"))
    l0 = lbl.chunk(0, 2).to_records()
    l1 = lbl.chunk(1, 2).to_records()
    assert {r["grp"] for r in l0}.isdisjoint({r["grp"] for r in l1})
    assert {r["id"]: r["sp"] for r in l0 + l1} == expected_map


def test_split_clickhouse_sql_compilation(test_session, monkeypatch):
    import sqlalchemy as sa

    from datachain.sql import types as sql_types
    from datachain.sql.functions import numeric as sql_numeric
    from datachain.sql.functions import string as sql_string

    ch = clickhouse_dialect()
    # Register ClickHouse dialect compilers for OSS-unregistered generic functions
    # (provided by the ClickHouse backend in production) so the full SQLSplit
    # query compiles under the real "clickhouse" dialect (including Over).
    for fn, ch_name in (
        (sql_numeric.bit_and, "bitAnd"),
        (sql_string.string_hash, "cityHash64"),
        (sql_string.length, "length"),
    ):
        if "clickhouse" not in fn._compiler_dispatcher.specs:
            monkeypatch.setitem(
                fn._compiler_dispatcher.specs,
                "clickhouse",
                lambda el, comp, _n=ch_name, **kw: (
                    f"{_n}({comp.process(el.clauses, **kw)})"
                ),
            )

    chain = dc.read_values(
        id=list(range(20)),
        grp=[f"g{i // 2}" for i in range(20)],
        s=["a" if i < 10 else "b" for i in range(20)],
        session=test_session,
    )

    def _compile_ch(c: dc.DataChain) -> str:
        try:
            return str(c._query.apply_steps().select().compile(dialect=ch))
        finally:
            c._query.cleanup()

    def _compile_ch_with_col_type(c: dc.DataChain, col: str) -> tuple[str, object]:
        try:
            q = c._query.apply_steps().select()
            return str(q.compile(dialect=ch)), q.selected_columns[col].type
        finally:
            c._query.cleanup()

    # Derive expected compiled function names from the active clickhouse dialect
    # (Studio registers its own compilers for string_hash / bit_and).
    bitand_fn = (
        str(sql_numeric.bit_and(sa.literal(1), sa.literal(1)).compile(dialect=ch))
        .split("(")[0]
        .strip()
        + "("
    )
    hash_fn = (
        str(sql_string.string_hash(sa.literal("x")).compile(dialect=ch))
        .split("(")[0]
        .strip()
        + "("
    )

    # 1. Hash filter mode (single streaming pass: no ORDER BY, no window OVER)
    h_tr, h_te = train_test_split(chain, [0.7, 0.3], seed=42)
    h_sql = _compile_ch(h_tr)
    assert "ORDER BY" not in h_sql.upper()
    assert "OVER (" not in h_sql.upper()
    assert bitand_fn in h_sql and hash_fn in h_sql
    assert _compile_ch(h_te)

    # 2. Hash split_col (str & int) — verify explicit String / Int64 typing & CAST
    h_str = train_test_split(
        chain, {"train": 0.7, "test": 0.3}, seed=42, split_col="sp"
    )
    h_int = train_test_split(chain, [0.7, 0.3], seed=42, split_col="sp")
    h_str_sql, h_str_type = _compile_ch_with_col_type(h_str, "sp")
    h_int_sql, h_int_type = _compile_ch_with_col_type(h_int, "sp")
    assert isinstance(h_str_type, sql_types.String)
    assert isinstance(h_int_type, sql_types.Int64)
    assert "CASE" in h_str_sql.upper()
    assert "CASE" in h_int_sql.upper()
    expected_int64 = sql_types.Int64().compile(dialect=ch)
    assert "CAST(" in h_int_sql.upper() and f"AS {expected_int64}" in h_int_sql

    # 3. Exact stratified + grouped filter & split_col + chunked
    sg_tr, _ = train_test_split(chain, [0.7, 0.3], seed=42, by="grp", strata="s")
    sg_sql = _compile_ch(sg_tr).lower()
    assert "dense_rank()" in sg_sql
    assert "partition by" in sg_sql
    assert "max(" in sg_sql

    sg_lbl = train_test_split(
        chain,
        {"train": 0.7, "val": 0.2, "test": 0.1},
        seed=42,
        by="grp",
        strata="s",
        split_col="sp",
    )
    sg_lbl_sql, sg_lbl_type = _compile_ch_with_col_type(sg_lbl, "sp")
    assert isinstance(sg_lbl_type, sql_types.String)
    assert "CASE" in sg_lbl_sql.upper()
    assert "dense_rank()" in sg_lbl_sql.lower()

    # 4. Unstratified exact mode + trivial [1.0, 0.0] skips hash + chunk
    ex_tr, ex_zero = train_test_split(chain, [1.0, 0.0], seed=42, exact=True)
    ex_tr_sql = _compile_ch(ex_tr)
    assert hash_fn not in ex_tr_sql
    assert _compile_ch(ex_zero)
    ex_lbl_int = train_test_split(
        chain, [1.0, 0.0], seed=42, exact=True, split_col="sp"
    )
    ex_lbl_sql = _compile_ch(ex_lbl_int)
    assert hash_fn not in ex_lbl_sql
    assert "CAST(" in ex_lbl_sql.upper() and f"AS {expected_int64}" in ex_lbl_sql
    assert _compile_ch(sg_lbl.chunk(0, 2))


def test_split_delta_handling(test_session):
    dc.read_values(
        id=list(range(20)),
        grp=[f"g{i // 2}" for i in range(20)],
        s=["a" if i < 10 else "b" for i in range(20)],
        session=test_session,
    ).save("delta_split_unit_src")

    ds = dc.read_dataset(
        "delta_split_unit_src", delta=True, delta_on="id", session=test_session
    )

    # exact=True and strata= are blocked on delta without delta_unsafe=True
    with pytest.raises(NotImplementedError, match="delta_unsafe=True"):
        train_test_split(ds, [0.7, 0.3], exact=True)
    with pytest.raises(NotImplementedError, match="delta_unsafe=True"):
        train_test_split(ds, [0.7, 0.3], strata="s")
    with pytest.raises(NotImplementedError, match="delta_unsafe=True"):
        train_test_split(ds, [0.7, 0.3], strata="s", split_col="sp")

    # Default hash mode auto-extracts delta key ("id") as by_cols
    d_tr, d_te = train_test_split(ds, [0.7, 0.3], seed=0)
    step_tr = next(s for s in d_tr._query.steps if isinstance(s, SQLSplit))
    assert step_tr.by_cols == ("id",)
    assert set(d_tr.to_values("id")).isdisjoint(set(d_te.to_values("id")))
    assert set(d_tr.to_values("id")) | set(d_te.to_values("id")) == set(range(20))

    # Explicit by= is preserved on delta chains
    d_grp, _ = train_test_split(ds, [0.7, 0.3], seed=0, by="grp")
    step_grp = next(s for s in d_grp._query.steps if isinstance(s, SQLSplit))
    assert step_grp.by_cols == ("grp",)

    # delta_result_on renamed key is auto-extracted when present
    ds_renamed = dc.read_dataset(
        "delta_split_unit_src",
        delta=True,
        delta_on="id",
        delta_result_on="out_id",
        session=test_session,
    ).mutate(out_id=C("id"))
    r_tr, _ = train_test_split(ds_renamed, [0.7, 0.3], seed=0)
    step_ren = next(s for s in r_tr._query.steps if isinstance(s, SQLSplit))
    assert step_ren.by_cols == ("out_id",)

    # Dropping the delta key without explicit by= or delta_unsafe=True raises
    ds_dropped = ds.select("grp", "s")
    with pytest.raises(DataChainParamsError, match="Cannot infer split key"):
        train_test_split(ds_dropped, [0.7, 0.3], seed=0)
    # Passing explicit by= works even when delta key was dropped
    drop_by_tr, drop_by_te = train_test_split(ds_dropped, [0.7, 0.3], seed=0, by="grp")
    assert len(drop_by_tr.to_values("grp")) + len(drop_by_te.to_values("grp")) == 20

    # delta_unsafe=True allows exact=True, strata=, and dropped delta keys
    unsafe = dc.read_dataset(
        "delta_split_unit_src",
        delta=True,
        delta_on="id",
        delta_unsafe=True,
        session=test_session,
    )
    u_tr, u_te = train_test_split(unsafe, [0.7, 0.3], seed=0, strata="s")
    assert len(u_tr.to_values("id")) == 14 and len(u_te.to_values("id")) == 6
    u_drop_tr, u_drop_te = train_test_split(
        unsafe.select("grp", "s"), [0.7, 0.3], seed=0
    )
    assert len(u_drop_tr.to_values("grp")) + len(u_drop_te.to_values("grp")) == 20
