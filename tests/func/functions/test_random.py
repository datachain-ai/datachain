import datachain as dc
from datachain import func


def test_random_rand(test_session):
    ds = (
        dc.read_values(
            id=(1, 2, 3),
            session=test_session,
        )
        .mutate(t1=func.rand())
        .order_by("id")
    ).to_values("t1")

    assert len(ds) == 3
    assert all(isinstance(x, int) for x in ds)
    assert len(set(ds)) == 3  # check that we got different random numbers


def test_column_free_expression_keeps_type_when_nested(test_session):
    chain = dc.read_values(id=range(5), session=test_session)
    rows = chain.mutate(bits=func.bit_and(func.rand(), 1))
    assert rows.schema["bits"] is int
    bits = rows.to_values("bits")
    assert len(bits) == 5
    assert set(bits) <= {0, 1}
