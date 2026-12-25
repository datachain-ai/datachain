import datachain as dc
from datachain.data_storage.warehouse import AbstractWarehouse


def test_union_persist_no_duplication_large_session(test_session, monkeypatch):
    # See https://github.com/datachain-ai/datachain/issues/1356
    # Lower insert batch size to keep the test fast and still cross the boundary.
    monkeypatch.setattr(AbstractWarehouse, "INSERT_BATCH_SIZE", 20)
    n = 20 + 7

    x_ids = list(range(n))
    y_ids = list(range(n, 2 * n))

    x = dc.read_values(idx=x_ids, session=test_session)
    y = dc.read_values(idx=y_ids, session=test_session)

    xy = x.union(y)
    assert xy.count() == 2 * n

    xy_p = xy.persist()
    assert xy_p.count() == 2 * n

    distinct_idx = {v for (v,) in xy_p.select("idx").results()}
    assert len(distinct_idx) == 2 * n

    j = xy_p.merge(x, on="idx", inner=True)
    assert j.count() == n


def test_union_parallel_udf_ids_only_no_dup(test_session_tmpfile, monkeypatch):
    # Validate that after union, running a parallel UDF that uses the ids-only
    # path does not duplicate rows due to sys__id collisions across branches.
    # This specifically exercises the parallel dispatch path where input rows
    # are split by sys__id and fetched per worker using IN (...) filters.
    # See https://github.com/datachain-ai/datachain/issues/1356

    # Make worker/ids fetch batches small to exercise splitting on tiny inputs.
    monkeypatch.setattr("datachain.query.dispatch.DEFAULT_BATCH_SIZE", 5, raising=False)
    n = 30

    x_ids = list(range(n))
    y_ids = list(range(n, 2 * n))

    x = dc.read_values(idx=x_ids, session=test_session_tmpfile)
    y = dc.read_values(idx=y_ids, session=test_session_tmpfile)

    xy = x.union(y)
    mapped = xy.settings(parallel=2).map(
        out=lambda idx: idx, output=int, params=("idx",)
    )

    total = mapped.count()
    distinct_idx = {v for (v,) in mapped.select("idx").results()}

    assert total == 2 * n
    assert len(distinct_idx) == 2 * n
    assert total == len(distinct_idx)


def test_union_preserves_missing_readings_after_reload(test_session):
    class Reading(dc.DataModel):
        value: int

    class AnnotatedReading(dc.DataModel):
        value: int
        note: str | None = None

    older = dc.read_values(
        id=[1, 2],
        reading=[Reading(value=1), None],
        output={"reading": Reading | None, "id": int},
        session=test_session,
    )
    newer = dc.read_values(
        id=[3],
        reading=[AnnotatedReading(value=3, note="high")],
        output={"reading": AnnotatedReading | None, "id": int},
        session=test_session,
    )
    combined = older.union(newer)
    expected = [
        (1, AnnotatedReading(value=1)),
        (2, None),
        (3, AnnotatedReading(value=3, note="high")),
    ]
    assert combined.order_by("id").to_list("id", "reading") == expected
    reloaded = dc.read_dataset(combined.persist().name, session=test_session)
    assert reloaded.order_by("id").to_list("id", "reading") == expected
    missing = dc.func.isnone("reading")
    assert reloaded.filter(missing).to_values("id") == [2]
    assert reloaded.filter(dc.func.not_(missing)).order_by("id").to_values("id") == [
        1,
        3,
    ]


def test_union_after_flat_map_preserves_parent_and_child_types(test_session):
    base = dc.read_values(
        id=[1, 2],
        score=[10, 20],
        session=test_session,
    )
    expanded = base.flat_map(lambda id: [id, id + 10], output={"item": int})
    other = dc.read_values(
        id=[3],
        score=[None],
        item=[30],
        output={"id": int, "score": int | None, "item": int},
        session=test_session,
    )
    combined = expanded.union(other).order_by("id", "item")
    assert combined.schema["score"] == int | None
    assert combined.to_list("id", "score", "item") == [
        (1, 10, 1),
        (1, 10, 11),
        (2, 20, 2),
        (2, 20, 12),
        (3, None, 30),
    ]
