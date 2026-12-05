from unittest.mock import Mock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import datachain as dc
from datachain import C
from datachain.toolkit import train_test_split


@pytest.mark.parametrize(
    "seed,weights,expected",
    [
        [None, [1, 1], [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]],
        [None, [4, 1], [[1, 2, 3, 4, 5, 6, 7, 8], [9, 10]]],
        [None, [0.7, 0.2, 0.1], [[1, 2, 3, 4, 5, 6, 7], [8, 9], [10]]],
        [0, [1, 1], [[3, 5], [1, 2, 4, 6, 7, 8, 9, 10]]],
        [1, [1, 1], [[1, 3, 4, 6, 9, 10], [2, 5, 7, 8]]],
        [1234567890, [1, 1], [[2, 4, 5, 7, 9], [1, 3, 6, 8, 10]]],
    ],
)
def test_train_test_split_not_random(not_random_ds, seed, weights, expected):
    res = train_test_split(not_random_ds, weights, seed=seed)
    assert len(res) == len(expected)

    for i, chain in enumerate(res):
        assert chain.to_values("sys.id") == expected[i]


@pytest.mark.parametrize(
    "seed,weights,expected",
    [
        [None, [1, 1], [[1, 5, 6, 7, 8], [2, 3, 4, 9, 10]]],
        [None, [4, 1], [[1, 3, 5, 6, 7, 8, 9], [2, 4, 10]]],
        [None, [0.7, 0.2, 0.1], [[1, 3, 5, 6, 7, 8, 9], [2, 4], [10]]],
        [0, [1, 1], [[2, 5, 9, 10], [1, 3, 4, 6, 7, 8]]],
        [1, [1, 1], [[1, 2, 3, 4, 5, 6, 8], [7, 9, 10]]],
        [1234567890, [1, 1], [[1, 3, 5, 7, 9], [2, 4, 6, 8, 10]]],
        [0, [4, 1], [[1, 2, 4, 5, 7, 9, 10], [3, 6, 8]]],
        [1, [4, 1], [[1, 2, 3, 4, 5, 6, 7, 8], [9, 10]]],
        [1234567890, [4, 1], [[1, 3, 5, 6, 7, 9, 10], [2, 4, 8]]],
    ],
)
def test_train_test_split_random(pseudo_random_ds, seed, weights, expected):
    res = train_test_split(pseudo_random_ds, weights, seed=seed)
    assert len(res) == len(expected)

    for i, chain in enumerate(res):
        assert chain.to_values("sys.id") == expected[i]


def test_train_test_split_errors(not_random_ds):
    with pytest.raises(ValueError, match="Weights should have at least two elements"):
        train_test_split(not_random_ds, [0.5])
    with pytest.raises(ValueError, match="Weights should be non-negative"):
        train_test_split(not_random_ds, [-1, 1])


def test_split_after_merge(test_session):
    left = dc.read_values(ids=[1, 2, 3, 4], session=test_session)
    right = dc.read_values(
        ids=[1, 2, 3, 4],
        extra=["a", "b", "c", "d"],
        session=test_session,
    )

    merged = left.merge(right, on="ids")

    train, test = train_test_split(merged, [0.5, 0.5])

    for split in (train, test):
        sys_schema = split.signals_schema.resolve("sys.id", "sys.rand").values
        assert sys_schema["sys.id"] is int
        assert sys_schema["sys.rand"] is int

    combined_rows = set(train.to_list("ids", "extra")) | set(
        test.to_list("ids", "extra")
    )

    assert combined_rows == {
        (1, "a"),
        (2, "b"),
        (3, "c"),
        (4, "d"),
    }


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
