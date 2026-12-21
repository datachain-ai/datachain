import math
from decimal import Decimal

import numpy as np
import pytest
from sqlalchemy.ext.compiler import compiles

import datachain as dc
from datachain import DataModel
from datachain.lib.dc.datachain import SIMILARITY_SCORE_COL_NAME
from datachain.sql.functions import array as sql_array
from datachain.sql.sqlite.base import sqlite_dialect
from tests.utils import clickhouse_dialect


def _items_chain(test_session):
    return dc.read_values(
        name=["a", "b", "c", "d", "e"],
        emb=[
            [1.0, 0.0, 0.0],  # closest to query
            [0.9, 0.1, 0.0],
            [0.5, 0.5, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],  # farthest
        ],
        session=test_session,
    )


@pytest.mark.parametrize("metric", ["cosine", "euclidean", "l2"])
def test_returns_top_k_in_order(test_session, metric):
    """For all metrics, the closest match comes first and we get exactly k rows."""
    chain = _items_chain(test_session)
    result = chain.similarity_search(
        "emb", [1.0, 0.0, 0.0], k=3, metric=metric
    ).to_values("name")
    assert result[0] == "a"
    assert len(result) == 3


@pytest.mark.parametrize(
    "k,expected_count",
    [
        (0, 0),
        (1, 1),
        (3, 3),
        (10, 5),  # k > N → all rows
        (None, 5),  # no limit → all rows
    ],
)
def test_k_controls_result_size(test_session, k, expected_count):
    chain = _items_chain(test_session)
    result = chain.similarity_search("emb", [1.0, 0.0, 0.0], k=k).to_values("name")
    assert len(result) == expected_count
    if expected_count > 0:
        assert result[0] == "a"  # closest first regardless of k


def test_score_column_hidden_by_default(test_session):
    chain = _items_chain(test_session)
    result = chain.similarity_search("emb", [1.0, 0.0, 0.0], k=2)
    assert set(result.signals_schema.values) - {"sys"} == {"name", "emb"}


def test_score_column_visible_when_named(test_session):
    chain = _items_chain(test_session)
    rows = chain.similarity_search(
        "emb", [1.0, 0.0, 0.0], k=2, score_column="dist"
    ).to_list("name", "dist")
    assert [r[0] for r in rows] == ["a", "b"]
    assert rows[0][1] == pytest.approx(0.0, abs=1e-6)


def test_l2_matches_euclidean(test_session):
    chain = _items_chain(test_session)
    a = chain.similarity_search(
        "emb", [1.0, 0.0, 0.0], k=5, metric="euclidean", score_column="d"
    ).to_list("name", "d")
    b = chain.similarity_search(
        "emb", [1.0, 0.0, 0.0], k=5, metric="l2", score_column="d"
    ).to_list("name", "d")
    assert a == b


def test_invalid_metric_raises(test_session):
    chain = _items_chain(test_session)
    with pytest.raises(ValueError, match="Unsupported metric"):
        chain.similarity_search("emb", [1.0, 0.0, 0.0], metric="manhattan")


def _mixed_dirty_chain(test_session):
    return dc.read_values(
        name=[
            "zero",
            "nan",
            "inf",
            "ninf",
            "none",
            "empty",
            "wrong_dim",
            "opp",
            "ortho",
            "near",
            "same",
        ],
        emb=[
            [0.0, 0.0],
            [float("nan"), 1.0],
            [float("inf"), 1.0],
            [float("-inf"), 1.0],
            None,
            [],
            [1.0, 2.0, 3.0],
            [-1.0, 0.0],
            [0.0, 1.0],
            [0.8, 0.6],
            [1.0, 0.0],
        ],
        output={"name": str, "emb": list[float] | None},
        session=test_session,
    )


def test_dirty_rows_excluded_cosine(test_session):
    chain = _mixed_dirty_chain(test_session)
    rows = chain.similarity_search(
        "emb", [1.0, 0.0], k=10, metric="cosine", score_column="dist"
    ).to_list("name", "dist")
    assert [name for name, _ in rows] == ["same", "near", "ortho", "opp"]
    expected_dists = [0.0, 0.2, 1.0, 2.0]
    for (_, dist), exp in zip(rows, expected_dists, strict=True):
        assert dist == pytest.approx(exp, abs=1e-6)


@pytest.mark.parametrize("metric", ["euclidean", "l2"])
def test_dirty_rows_excluded_euclidean(test_session, metric):
    chain = _mixed_dirty_chain(test_session)
    rows = chain.similarity_search(
        "emb", [1.0, 0.0], k=10, metric=metric, score_column="dist"
    ).to_list("name", "dist")
    # Zero vector [0.0, 0.0] is valid in Euclidean space (distance 1.0 from [1.0, 0.0])
    assert [name for name, _ in rows] == ["same", "near", "zero", "ortho", "opp"]
    expected_dists = [0.0, math.sqrt(0.04 + 0.36), 1.0, math.sqrt(2.0), 2.0]
    for (_, dist), exp in zip(rows, expected_dists, strict=True):
        assert dist == pytest.approx(exp, abs=1e-6)


def test_zero_query_rejected_for_cosine_allowed_for_euclidean(test_session):
    chain = dc.read_values(
        name=["origin", "near", "far"],
        emb=[[0.0, 0.0], [1.0, 0.0], [3.0, 4.0]],
        session=test_session,
    )
    with pytest.raises(ValueError, match="non-zero norm"):
        chain.similarity_search("emb", [0.0, 0.0], metric="cosine")

    for metric in ("euclidean", "l2"):
        rows = chain.similarity_search(
            "emb", [0.0, 0.0], k=3, metric=metric, score_column="dist"
        ).to_list("name", "dist")
        assert [name for name, _ in rows] == ["origin", "near", "far"]
        assert [dist for _, dist in rows] == pytest.approx([0.0, 1.0, 5.0], abs=1e-6)


@pytest.mark.parametrize("metric", ["cosine", "euclidean", "l2"])
@pytest.mark.parametrize(
    "bad_query",
    [
        [],
        [float("nan"), 1.0],
        [float("inf"), 1.0],
        [float("-inf"), 1.0],
    ],
)
def test_invalid_query_values_raise_value_error(test_session, metric, bad_query):
    chain = _items_chain(test_session)
    with pytest.raises(ValueError):
        chain.similarity_search("emb", bad_query, metric=metric)


@pytest.mark.parametrize("metric", ["cosine", "euclidean", "l2"])
@pytest.mark.parametrize(
    "bad_query",
    [
        "12",
        b"12",
        {"a": 1.0, "b": 0.0},
        {1.0, 0.0},
        frozenset({1.0, 0.0}),
        [True, False],
        ["a", "b"],
        [[1.0, 0.0]],
        123,
    ],
)
def test_invalid_query_types_raise_type_error(test_session, metric, bad_query):
    chain = _items_chain(test_session)
    with pytest.raises(TypeError):
        chain.similarity_search("emb", bad_query, metric=metric)


def test_decimal_query_supported(test_session):
    chain = _items_chain(test_session)
    result = chain.similarity_search(
        "emb", [Decimal("1.0"), Decimal("0.0"), Decimal("0.0")], k=2
    ).to_values("name")
    assert result == ["a", "b"]


def test_collinear_and_antiparallel_cosine_not_dropped(test_session):
    """Collinear / antiparallel vectors whose floating-point cosine distance
    rounds slightly below 0.0 or above 2.0 (e.g. -1.19e-7 / 2.0000002 in
    usearch or ClickHouse) must not be dropped by post-filtering."""
    v = [5.489471269816491, -0.6192190473707413, -1.9475454028470125]
    u = [15.189653708678552, -1.7134114447590154, -5.388959846430512]
    neg_u = [-x for x in u]
    chain = dc.read_values(
        name=["collinear", "antiparallel", "zero"],
        emb=[u, neg_u, [0.0, 0.0, 0.0]],
        session=test_session,
    )
    rows = chain.similarity_search(
        "emb", v, k=5, metric="cosine", score_column="dist"
    ).to_list("name", "dist")
    assert [name for name, _ in rows] == ["collinear", "antiparallel"]
    assert rows[0][1] == pytest.approx(0.0, abs=1e-5)
    assert rows[1][1] == pytest.approx(2.0, abs=1e-5)


def test_tiny_orthogonal_vector_not_dropped_as_zero(test_session):
    """Small non-zero orthogonal vectors must not be mistaken for zero vectors
    when guarding against usearch's zero-vector cosine=1.0.

    Uses 1e-8 (whose squared norm 1e-16 and norm-product 1e-32 stay strictly
    normal in float32) so the test passes on SQLite Python, SQLite usearch
    (float32), and ClickHouse; sub-float32 magnitudes like 1e-200 are covered
    in unit tests for the Python fallback in ``tests/unit/sql/test_array.py``.
    """
    chain = dc.read_values(
        name=["tiny_ortho", "zero"],
        emb=[[1e-8, 0.0], [0.0, 0.0]],
        session=test_session,
    )
    rows = chain.similarity_search(
        "emb", [0.0, 1e-8], k=5, metric="cosine", score_column="dist"
    ).to_list("name", "dist")
    assert [name for name, _ in rows] == ["tiny_ortho"]
    assert rows[0][1] == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize(
    "bad_score_col,exc_type",
    [
        ("", ValueError),
        ("   ", ValueError),
        ("doc.emb", ValueError),
        ("doc.x", ValueError),
        (123, TypeError),
    ],
)
def test_invalid_score_column_raises(test_session, bad_score_col, exc_type):
    chain = _items_chain(test_session)
    with pytest.raises(exc_type, match="score_column"):
        chain.similarity_search("emb", [1.0, 0.0, 0.0], score_column=bad_score_col)


def test_existing_temp_score_column_name_preserved(test_session):
    chain = dc.read_values(
        name=["a", "b"],
        emb=[[1.0, 0.0], [0.0, 1.0]],
        **{SIMILARITY_SCORE_COL_NAME: [42, 99]},
        session=test_session,
    )
    rows = chain.similarity_search("emb", [1.0, 0.0], k=2).to_list(
        "name", SIMILARITY_SCORE_COL_NAME
    )
    assert rows == [("a", 42), ("b", 99)]


def test_non_array_column_rejected_eagerly(test_session):
    chain = _items_chain(test_session)
    with pytest.raises(TypeError, match="sequence/list"):
        chain.similarity_search("name", [1.0, 0.0])

    nested = dc.read_values(
        doc=[_Doc(emb=[1.0, 0.0], title="hello")],
        output={"doc": _Doc | None},
        session=test_session,
    )
    with pytest.raises(TypeError, match="sequence/list"):
        nested.similarity_search("doc.title", [1.0, 0.0])


def test_numpy_1d_query_supported(test_session):
    chain = _items_chain(test_session)
    result = chain.similarity_search(
        "emb", np.array([1.0, 0.0, 0.0], dtype=np.float32), k=2
    ).to_values("name")
    assert result == ["a", "b"]


@pytest.mark.parametrize("bad_k", [-1, -100, True, False, 1.5, "3"])
def test_invalid_k_raises(test_session, bad_k):
    chain = _items_chain(test_session)
    with pytest.raises(ValueError, match="k must be"):
        chain.similarity_search("emb", [1.0, 0.0, 0.0], k=bad_k)


@pytest.mark.parametrize(
    "bad_tie_break,exc_type",
    [
        ("", ValueError),
        ([""], ValueError),
        ([123], TypeError),
        (b"name", TypeError),
        (42, TypeError),
    ],
)
def test_invalid_tie_break_raises(test_session, bad_tie_break, exc_type):
    chain = _items_chain(test_session)
    with pytest.raises(exc_type, match="tie_break"):
        chain.similarity_search("emb", [1.0, 0.0, 0.0], tie_break=bad_tie_break)


def test_deterministic_tie_breaking_default_and_explicit(test_session):
    # All three vectors have identical distance to [1.0, 0.0]
    chain_order_1 = dc.read_values(
        grp=[2, 1, 1],
        name=["c", "b", "a"],
        emb=[[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
        session=test_session,
    )
    chain_order_2 = dc.read_values(
        grp=[1, 2, 1],
        name=["a", "c", "b"],
        emb=[[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
        session=test_session,
    )

    # Default tie-break is repeatable across repeated evaluations on the same chain
    first = chain_order_1.similarity_search("emb", [1.0, 0.0], k=3).to_values("name")
    second = chain_order_1.similarity_search("emb", [1.0, 0.0], k=3).to_values("name")
    assert first == second

    # Explicit tie_break produces identical order across shuffled input rows
    res_1 = chain_order_1.similarity_search(
        "emb", [1.0, 0.0], k=3, tie_break="name"
    ).to_values("name")
    res_2 = chain_order_2.similarity_search(
        "emb", [1.0, 0.0], k=3, tie_break="name"
    ).to_values("name")
    assert res_1 == res_2 == ["a", "b", "c"]

    # Multi-column tie_break
    multi_1 = chain_order_1.similarity_search(
        "emb", [1.0, 0.0], k=3, tie_break=["grp", "name"]
    ).to_values("name")
    multi_2 = chain_order_2.similarity_search(
        "emb", [1.0, 0.0], k=3, tie_break=["grp", "name"]
    ).to_values("name")
    assert multi_1 == multi_2 == ["a", "b", "c"]

    # Duplicate tie_break matching score_column does not fail
    rows = chain_order_1.similarity_search(
        "emb", [1.0, 0.0], k=2, score_column="dist", tie_break=["dist", "name"]
    ).to_values("name")
    assert rows == ["a", "b"]

    # Explicit empty tie_break=[] disables the default sys.id tie-breaker
    no_tb = chain_order_1.similarity_search(
        "emb", [1.0, 0.0], k=3, score_column="dist", tie_break=[]
    )
    no_tb_sql = str(no_tb._query.apply_steps().select().compile(dialect=sqlite_dialect))
    order_clause = no_tb_sql.split("ORDER BY", 1)[1]
    assert "sys__id" not in order_clause


class _Doc(DataModel):
    emb: list[float] | None = None
    title: str = ""


def test_nested_optional_embedding_column(test_session):
    chain = dc.read_values(
        name=["zero", "none_emb", "none_doc", "wrong_dim", "ortho", "same"],
        doc=[
            _Doc(emb=[0.0, 0.0]),
            _Doc(emb=None),
            None,
            _Doc(emb=[1.0, 2.0, 3.0]),
            _Doc(emb=[0.0, 1.0]),
            _Doc(emb=[1.0, 0.0]),
        ],
        output={"name": str, "doc": _Doc | None},
        session=test_session,
    )
    rows = chain.similarity_search(
        "doc.emb", [1.0, 0.0], k=5, metric="cosine", score_column="dist"
    ).to_list("name", "dist")
    assert [name for name, _ in rows] == ["same", "ortho"]
    assert [dist for _, dist in rows] == pytest.approx([0.0, 1.0], abs=1e-6)


def test_score_column_replaces_embedding_column(test_session):
    chain = _mixed_dirty_chain(test_session)
    q = chain.similarity_search(
        "emb",
        [1.0, 0.0],
        k=2,
        metric="cosine",
        score_column="emb",
        tie_break="emb",
    )
    sql = str(q._query.apply_steps().select().compile(dialect=sqlite_dialect))
    # ORDER BY ... LIMIT must be on the outermost query and not repeat "emb"
    assert "ORDER BY" in sql
    tail = sql.rsplit("ORDER BY", 1)[1]
    assert "LIMIT" in tail
    assert ") AS" not in tail
    order_expr = tail.split("LIMIT", 1)[0]
    assert order_expr.count("emb") == 1

    rows = q.to_list("name", "emb")
    assert [name for name, _ in rows] == ["same", "near"]
    assert [dist for _, dist in rows] == pytest.approx([0.0, 0.2], abs=1e-6)


def test_similarity_search_without_sys_column(test_session):
    chain = dc.read_values(
        grp=["a", "b"],
        emb=[[1.0, 0.0], [0.0, 1.0]],
        session=test_session,
    ).group_by(emb=dc.func.any_value("emb"), partition_by="grp")
    assert "sys" not in chain.signals_schema.values
    rows = chain.similarity_search("emb", [1.0, 0.0], k=2, score_column="dist").to_list(
        "grp", "dist"
    )
    assert [grp for grp, _ in rows] == ["a", "b"]
    assert [dist for _, dist in rows] == pytest.approx([0.0, 1.0], abs=1e-6)


def test_clickhouse_sql_compilation(test_session):
    base_ch = clickhouse_dialect()

    # Use real ClickHouse dialect if array compilers are registered; otherwise
    # register ClickHouse array compilers on a test-local dialect subclass so
    # global compiler registrations are untouched.
    try:
        sql_array.length(dc.C("emb")).compile(dialect=base_ch)
        ch_dialect = base_ch
    except NotImplementedError:
        ch_dialect = type(
            "_ClickHouseArrayTestDialect",
            (type(base_ch),),
            {"name": "clickhouse_array_test"},
        )()

        @compiles(sql_array.length, "clickhouse_array_test")
        def _ch_length(element, compiler, **kwargs):
            return f"length({compiler.process(element.clauses, **kwargs)})"

        @compiles(sql_array.cosine_distance, "clickhouse_array_test")
        def _ch_cosine(element, compiler, **kwargs):
            return f"cosineDistance({compiler.process(element.clauses, **kwargs)})"

        @compiles(sql_array.euclidean_distance, "clickhouse_array_test")
        def _ch_euclidean(element, compiler, **kwargs):
            return f"L2Distance({compiler.process(element.clauses, **kwargs)})"

    chain = _items_chain(test_session)

    cos_q = chain.similarity_search(
        "emb",
        [1.0, 0.0, 0.0],
        k=3,
        metric="cosine",
        score_column="dist",
        tie_break="name",
    )
    cos_sql = str(cos_q._query.apply_steps().select().compile(dialect=ch_dialect))
    assert "IS NOT NULL" in cos_sql
    assert "length(" in cos_sql
    assert "cosineDistance(" in cos_sql
    assert "dist - dist =" in cos_sql
    assert "dist >=" not in cos_sql
    assert "dist <=" not in cos_sql
    assert "CASE WHEN" in cos_sql
    assert "dist =" in cos_sql
    assert "L2Distance(" in cos_sql
    assert "ORDER BY" in cos_sql
    assert "dist" in cos_sql.split("ORDER BY", 1)[1]
    assert "name" in cos_sql.split("ORDER BY", 1)[1]
    assert "LIMIT" in cos_sql

    euc_q = chain.similarity_search(
        "emb", [1.0, 0.0, 0.0], k=3, metric="euclidean", score_column="dist"
    )
    euc_sql = str(euc_q._query.apply_steps().select().compile(dialect=ch_dialect))
    assert "IS NOT NULL" in euc_sql
    assert "CASE WHEN" in euc_sql
    assert "length(" in euc_sql
    assert "L2Distance(" in euc_sql
    assert "dist - dist =" in euc_sql
    assert "dist >=" not in euc_sql
    assert "ORDER BY" in euc_sql
    assert "sys__id" in euc_sql.split("ORDER BY", 1)[1]
    assert "LIMIT" in euc_sql
