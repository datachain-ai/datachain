import pyarrow as pa
import sqlalchemy as sa

import datachain as dc
from datachain.lib.arrow_filter import to_arrow_filter
from datachain.query.sql_filter import literal


def test_a_bind_of_another_declared_type_is_not_a_literal():
    assert literal(sa.literal(5)) == 5
    assert literal(sa.literal("001", sa.Integer())) is None
    assert literal(sa.literal(2**53 + 1, sa.Float())) is None
    expanding = sa.bindparam("p", [1, "x"], type_=sa.Integer(), expanding=True)
    assert literal(expanding) is None


def test_a_symmetric_between_is_left_to_sql():
    schema = pa.schema([pa.field("a", pa.int64(), nullable=False)])
    between = dc.C("a").between(3, 2, symmetric=True)
    assert to_arrow_filter([between], schema, {"a": int}) is None
    assert to_arrow_filter([dc.C("a").between(2, 3)], schema, {"a": int}) is not None
