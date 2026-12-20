"""Unit tests for the L3 query projection compiler."""

import sqlalchemy as sa

from datachain.query.projection import (
    bind_subquery_cols,
    compile_stage_projections,
    referenced_columns,
)
from datachain.query.schema import C
from datachain.sql.types import Int, String


def test_compile_stage_projections_empty_and_single_stage() -> None:
    stages, barrier = compile_stage_projections([], ["a", "b"])
    assert stages == [["a", "b"]]
    assert barrier is False

    expr = (C("a") + 1).label("a")
    stages, barrier = compile_stage_projections([{"a": expr}], ["a", "b"])
    assert len(stages) == 1
    assert barrier is True
    assert [getattr(c, "name", c) for c in stages[0]] == ["a", "b"]


def test_compile_stage_projections_prunes_dead_right_cols() -> None:
    s0 = {
        "t0": sa.case((C("del_flag").is_(None), C("r0")), else_=C("t0")).label("t0"),
        "unused_stage0": C("r_dead").label("unused_stage0"),
    }
    s1 = {
        "t1": sa.case(
            (C("del_flag").is_(None), sa.and_(C("t0").is_not(None), C("r1") == "x")),
            else_=C("t1"),
        ).label("t1")
    }
    compiled, barrier = compile_stage_projections([s0, s1], ["t0", "t1", "payload"])
    assert barrier is True
    assert len(compiled) == 2

    s0_names = [getattr(c, "name", c) for c in compiled[0]]
    assert set(s0_names) == {"t0", "t1", "payload", "del_flag", "r1"}
    assert "r0" not in s0_names
    assert "r_dead" not in s0_names
    assert "unused_stage0" not in s0_names

    s1_names = [getattr(c, "name", c) for c in compiled[1]]
    assert s1_names == ["t0", "t1", "payload"]


def test_compile_stage_projections_isolates_shadowed_stage0_output() -> None:
    s0 = {
        "k": sa.case((C("del_flag").is_(None), C("right_z")), else_=C("k")).label("k")
    }
    status_expr = sa.type_coerce(sa.literal("D"), String())
    compiled, barrier = compile_stage_projections(
        [s0],
        ["right_z", "k"],
        stage0_outputs={"right_z": status_expr},
        reserved_names={"k", "right_z", "del_flag"},
    )
    assert barrier is True
    assert len(compiled) == 2
    s0_names = [getattr(c, "name", c) for c in compiled[0]]
    assert "right_z" not in s0_names
    assert "k" in s0_names
    assert any(n.startswith("__dc_proj_right_z") for n in s0_names)
    assert [getattr(c, "name", c) for c in compiled[1]] == ["right_z", "k"]


def test_referenced_columns_and_bind_subquery_cols() -> None:
    expr = sa.and_(C("a") == 1, C("b") > C("c"))
    assert referenced_columns(expr) == {"a", "b", "c"}

    tbl = sa.table("t", sa.column("a", Int()), sa.column("b", Int()))
    subq = sa.select(tbl.c.a, tbl.c.b).subquery()
    bound = bind_subquery_cols(C("a") + C("b"), subq)
    cols = [
        el for el in sa.sql.visitors.iterate(bound) if isinstance(el, sa.ColumnClause)
    ]
    assert all(el.table is subq for el in cols)
