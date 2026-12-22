from unittest.mock import Mock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import datachain as dc
from datachain import C
from datachain.toolkit import train_test_split


@pytest.mark.parametrize(
    "weights,expected_sizes",
    [
        ([1, 1], [5, 5]),
        ([4, 1], [8, 2]),
        ([0.7, 0.2, 0.1], [7, 2, 1]),
    ],
)
def test_train_test_split_exact_sizes_and_determinism(
    test_session, weights, expected_sizes
):
    chain = dc.read_values(id=list(range(1, 11)), session=test_session)
    res_a = train_test_split(chain, weights, seed=42, exact=True)
    res_b = train_test_split(chain, weights, seed=42, exact=True)
    assert len(res_a) == len(expected_sizes)

    parts_a = [sorted(part.to_values("id")) for part in res_a]
    parts_b = [sorted(part.to_values("id")) for part in res_b]
    assert parts_a == parts_b
    assert [len(p) for p in parts_a] == expected_sizes
    assert sorted(x for p in parts_a for x in p) == list(range(1, 11))


@pytest.mark.parametrize("seed", [0, 1, 1234567890])
@pytest.mark.parametrize("weights", [[1, 1], [4, 1], [0.7, 0.2, 0.1]])
def test_train_test_split_seeded_hash_mode(test_session, seed, weights):
    chain = dc.read_values(id=list(range(1, 51)), session=test_session)
    res_a = train_test_split(chain, weights, seed=seed)
    res_b = train_test_split(chain, weights, seed=seed)
    assert len(res_a) == len(weights)

    parts_a = [sorted(part.to_values("id")) for part in res_a]
    parts_b = [sorted(part.to_values("id")) for part in res_b]
    assert parts_a == parts_b
    assert sorted(x for p in parts_a for x in p) == list(range(1, 51))

    # Different seeds produce different splits
    other = [
        sorted(part.to_values("id"))
        for part in train_test_split(chain, weights, seed=seed + 999)
    ]
    assert other != parts_a


def test_train_test_split_errors(test_session):
    chain = dc.read_values(id=list(range(10)), session=test_session)
    with pytest.raises(ValueError, match="Weights should have at least two elements"):
        train_test_split(chain, [0.5])
    with pytest.raises(ValueError, match="Weights should be non-negative"):
        train_test_split(chain, [-1, 1])


def test_split_after_merge(test_session, monkeypatch):
    left = dc.read_values(ids=[1, 2, 3, 4], session=test_session)
    right = dc.read_values(
        ids=[1, 2, 3, 4],
        extra=["a", "b", "c", "d"],
        session=test_session,
    )

    merged = left.merge(right, on="ids")
    assert "sys" not in merged.signals_schema.values
    monkeypatch.setattr(dc.DataChain, "persist", Mock(side_effect=AssertionError))

    train, test = train_test_split(merged, [0.5, 0.5], seed=0)
    train2, test2 = train_test_split(merged, [0.5, 0.5], seed=0)

    for split in (train, test):
        assert "sys" not in split.signals_schema.values

    train_rows = set(train.to_list("ids", "extra"))
    test_rows = set(test.to_list("ids", "extra"))
    assert train_rows.isdisjoint(test_rows)
    assert train_rows | test_rows == {
        (1, "a"),
        (2, "b"),
        (3, "c"),
        (4, "d"),
    }
    assert train_rows == set(train2.to_list("ids", "extra"))
    assert test_rows == set(test2.to_list("ids", "extra"))


@pytest.mark.parametrize("checkpoints", [True, False])
@pytest.mark.parametrize("weights", [[0.8, 0.2], [0.5, 0.3, 0.2]])
def test_split_of_a_file_read_with_other_columns_per_split(
    test_session, tmp_dir, monkeypatch, checkpoints, weights
):
    if not checkpoints:
        monkeypatch.setenv("DATACHAIN_IGNORE_CHECKPOINTS", "True")
    n = 1000
    table = {"id": range(n), "a": range(n), "b": range(n)}
    pq.write_table(pa.table(table), tmp_dir / "t.parquet")
    chain = dc.read_parquet(tmp_dir.as_uri() + "/t.parquet", session=test_session)
    monkeypatch.setattr(dc.DataChain, "persist", Mock(side_effect=AssertionError))

    splits = train_test_split(chain, weights)
    ids = [
        set(split.select("id", col).to_values("id"))
        for split, col in zip(splits, ["a", "b", "a"], strict=False)
    ]

    assert sum(map(len, ids)) == n
    assert set().union(*ids) == set(range(n))


def test_split_of_a_dataset_reads_it_in_place(test_session, monkeypatch):
    dc.read_values(x=list(range(10)), session=test_session).save("nums")
    chain = dc.read_dataset("nums", session=test_session).filter(C("x") > 2)
    monkeypatch.setattr(dc.DataChain, "persist", Mock(side_effect=AssertionError))

    train, test = train_test_split(chain, [0.5, 0.5])

    assert sorted(train.to_values("x") + test.to_values("x")) == list(range(3, 10))


@pytest.mark.parametrize("checkpoints", [True, False])
def test_split_of_a_dataset_with_map_stays_lazy(test_session, monkeypatch, checkpoints):
    if not checkpoints:
        monkeypatch.setenv("DATACHAIN_IGNORE_CHECKPOINTS", "True")
    n = 12
    dc.read_values(x=list(range(n)), session=test_session).save("mapped_nums")
    calls = 0

    def slow(x: int) -> int:
        nonlocal calls
        calls += 1
        return x * 10

    chain = dc.read_dataset("mapped_nums", session=test_session).map(y=slow)
    before = sorted(
        dc.read_dataset("mapped_nums", session=test_session).to_list("x", "sys.id")
    )
    monkeypatch.setattr(dc.DataChain, "persist", Mock(side_effect=AssertionError))

    train, test = train_test_split(chain, [0.5, 0.5])
    assert calls == 0

    train_rows = train.to_list("x", "y", "sys.id")
    test_rows = test.to_list("x", "y", "sys.id")
    assert calls == (n if checkpoints else 2 * n)
    assert set(train_rows).isdisjoint(test_rows)
    assert sorted((x, sid) for x, _, sid in train_rows + test_rows) == before
    assert all(y == x * 10 for x, y, _ in train_rows + test_rows)


@pytest.mark.parametrize("checkpoints", [True, False])
def test_split_of_an_ordered_slice_preserves_sys_ids(
    test_session, monkeypatch, checkpoints
):
    if not checkpoints:
        monkeypatch.setenv("DATACHAIN_IGNORE_CHECKPOINTS", "True")
    dc.read_values(a=list(range(32)), session=test_session).save("rows")
    sliced = (
        dc.read_dataset("rows", session=test_session).order_by("a").offset(6).limit(4)
    )
    before = sorted(sliced.to_list("a", "sys.id"))
    monkeypatch.setattr(dc.DataChain, "persist", Mock(side_effect=AssertionError))

    parts = train_test_split(sliced, [0.5, 0.5])
    after = sorted(row for part in parts for row in part.to_list("a", "sys.id"))

    assert after == before
