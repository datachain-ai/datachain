import sqlalchemy as sa
from sqlalchemy.sql.elements import quoted_name

import datachain as dc
from datachain.lib.arrow_filter import to_arrow_filter
from datachain.query.sql_filter import literal


def test_a_bind_of_another_declared_type_is_not_a_literal():
    assert literal(sa.literal(5)) == 5
    assert literal(sa.literal("001", sa.Integer())) is None
    assert literal(sa.literal(2**53 + 1, sa.Float())) is None
    expanding = sa.column("a", sa.Integer()).in_([1, "x"]).right
    assert literal(expanding) is None
    assert literal(sa.column("a", sa.Integer()).in_([1, 2]).right) == [1, 2]
    assert literal(sa.literal(b"A", sa.LargeBinary(), literal_execute=True)) is None


def test_a_symmetric_between_is_left_to_sql():
    between = dc.C("a").between(3, 2, symmetric=True)
    assert to_arrow_filter([between], {"a": ("a", int)}) is None
    assert to_arrow_filter([dc.C("a").between(2, 3)], {"a": ("a", int)}) is not None


def test_a_column_of_another_relation_is_left_to_sql():
    from datachain.query.pushdown import validate_terms

    mine = sa.table("mine", sa.column("a"))
    other = sa.select(sa.literal(2).label("a")).subquery()
    fields = {"a": ("a", int)}

    assert to_arrow_filter([other.c.a == 2], fields) is None
    assert to_arrow_filter([other.c.a == 2], fields, table=mine) is None

    # Own table-bound column accepted by validate_terms(..., table=mine) is pushed
    terms = validate_terms([mine.c.a == 2], ("a",), table=mine)
    assert len(terms) == 1
    assert to_arrow_filter(terms, fields, table=mine) is not None
    assert to_arrow_filter(terms, fields) is None


def test_sql_text_is_left_to_sql():
    for column in (sa.literal_column("null"), sa.column(quoted_name("null", False))):
        expr = column.is_(None)
        assert to_arrow_filter([expr], {"null": ("null", int)}) is None
