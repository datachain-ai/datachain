import datachain as dc
from datachain import func


def test_numeric_bit_operations(test_session):
    class Data(dc.DataModel):
        i: int
        j: int

    ds = (
        dc.read_values(
            id=(1, 2, 3),
            data=(
                Data(i=10, j=5),
                Data(i=20, j=15),
                Data(i=30, j=25),
            ),
            ii=(20, 40, 60),
            jj=(15, 30, 50),
            session=test_session,
        )
        .mutate(
            t1=func.bit_and("data.i", "data.j"),
            t2=func.bit_or(dc.C("data.i"), "data.j"),
            t3=func.bit_xor("data.i", dc.C("data.j")),
            t4=func.bit_and(dc.C("ii"), dc.C("jj")),
            t5=func.bit_or("ii", 0x0F),
            t6=func.bit_xor(dc.C("ii"), 0x0F),
        )
        .order_by("id")
    ).to_list("t1", "t2", "t3", "t4", "t5", "t6")

    assert ds == [
        (0, 15, 15, 4, 31, 27),
        (4, 31, 27, 8, 47, 39),
        (24, 31, 7, 48, 63, 51),
    ]


def test_numeric_bit_hamming_distance(test_session):
    class Data(dc.DataModel):
        i: int
        j: int

    ds = list(
        dc.read_values(
            id=(1, 2, 3),
            data=(
                Data(i=10, j=5),
                Data(i=20, j=15),
                Data(i=30, j=25),
            ),
            ii=(20, 40, 60),
            jj=(15, 30, 50),
            session=test_session,
        )
        .mutate(
            t1=func.bit_hamming_distance("data.i", "data.j"),
            t2=func.bit_hamming_distance(dc.C("data.i"), "data.j"),
            t3=func.bit_hamming_distance("data.i", dc.C("data.j")),
            t4=func.bit_hamming_distance(dc.C("data.i"), dc.C("data.j")),
            t5=func.bit_hamming_distance("ii", dc.C("jj")),
            t6=func.bit_hamming_distance(dc.C("ii"), "jj"),
            t7=func.bit_hamming_distance("ii", 45),
            t8=func.bit_hamming_distance(37, dc.C("data.j")),
        )
        .order_by("id")
        .to_list("t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8")
    )

    assert ds == [
        (4, 4, 4, 4, 4, 4, 4, 1),
        (4, 4, 4, 4, 4, 4, 2, 3),
        (3, 3, 3, 3, 3, 3, 2, 4),
    ]


def test_numeric_int_hash_64(test_session):
    class Data(dc.DataModel):
        i: int

    ds = list(
        dc.read_values(
            id=(1, 2, 3),
            data=(
                Data(i=10),
                Data(i=20),
                Data(i=30),
            ),
            ii=(20, 40, 60),
            session=test_session,
        )
        .mutate(
            t1=func.int_hash_64("data.i"),
            t2=func.int_hash_64(dc.C("data.i")),
            t3=func.int_hash_64("ii"),
            t4=func.int_hash_64(dc.C("ii")),
            t5=func.int_hash_64(42),
        )
        .order_by("id")
        .to_list("t1", "t2", "t3", "t4", "t5")
    )

    assert [tuple(col & (2**64 - 1) for col in row) for row in ds] == [
        (
            8496710636302058981,
            8496710636302058981,
            1626306447464072420,
            1626306447464072420,
            11490350930367293593,
        ),
        (
            1626306447464072420,
            1626306447464072420,
            2973782029276838589,
            2973782029276838589,
            11490350930367293593,
        ),
        (
            637170949039862475,
            637170949039862475,
            11899937643778244071,
            11899937643778244071,
            11490350930367293593,
        ),
    ]


def test_numeric_safe_divide(test_session):
    import pytest

    from datachain.lib.data_model import unwrap_optional

    base = dc.read_values(
        id=[1, 2, 3, 4, 5, 6],
        num=[1, 1, 0, 1, None, None],
        denom=[2, 0, 0, None, 2, 0],
        f_denom=[2.0, -0.0, 0.0, None, 4.0, 0.0],
        fallback=[9, 8, 7, 6, 5, 4],
        opt_fb=[9.0, None, 7.0, 6.0, None, 4.0],
        output={
            "id": int,
            "num": int | None,
            "denom": int | None,
            "f_denom": float | None,
            "fallback": int,
            "opt_fb": float | None,
        },
        session=test_session,
    )

    res = (
        base.mutate(
            r_none=func.safe_divide("num", "denom"),
            r_zero=func.safe_divide("num", "denom", default=0.0),
            r_int_lit=func.safe_divide("num", "denom", default=0),
            r_float_d=func.safe_divide("num", "f_denom"),
            r_col_fb=func.safe_divide("num", "denom", default="fallback"),
            r_opt_fb=func.safe_divide("num", "denom", default="opt_fb"),
            r_expr=func.safe_divide(dc.C("num") + 1, dc.C("denom") * 2, default=-1.0),
        )
        .persist()
        .order_by("id")
    )

    assert unwrap_optional(res.schema["r_none"]) == (float, True)
    assert res.schema["r_zero"] is float
    assert res.schema["r_int_lit"] is float
    assert unwrap_optional(res.schema["r_float_d"]) == (float, True)
    assert res.schema["r_col_fb"] is float
    assert unwrap_optional(res.schema["r_opt_fb"]) == (float, True)
    assert res.schema["r_expr"] is float

    assert res.to_list(
        "r_none",
        "r_zero",
        "r_int_lit",
        "r_float_d",
        "r_col_fb",
        "r_opt_fb",
        "r_expr",
    ) == [
        (0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5),
        (None, 0.0, 0.0, None, 8.0, None, -1.0),
        (None, 0.0, 0.0, None, 7.0, 7.0, -1.0),
        (None, 0.0, 0.0, None, 6.0, 6.0, -1.0),
        (None, 0.0, 0.0, None, 5.0, None, -1.0),
        (None, 0.0, 0.0, None, 4.0, 4.0, -1.0),
    ]

    # Inside group_by: both wrapping aggregates directly and via sibling refs
    grouped = (
        dc.read_values(
            grp=["a", "a", "a", "b", "b"],
            ok=[True, False, True, False, False],
            active=[True, True, False, False, False],
            session=test_session,
        )
        .group_by(
            n_active=func.count(where=dc.C("active")),
            n_ok_active=func.count(where=dc.C("ok") & dc.C("active")),
            sibling_rate=func.safe_divide("n_ok_active", "n_active", default=0.0),
            sibling_rate_opt=func.safe_divide("n_ok_active", "n_active"),
            direct_rate=func.safe_divide(
                func.count(where=dc.C("ok") & dc.C("active")),
                func.count(where=dc.C("active")),
                default=0.0,
            ),
            partition_by="grp",
        )
        .order_by("grp")
    )
    assert grouped.schema["sibling_rate"] is float
    assert unwrap_optional(grouped.schema["sibling_rate_opt"]) == (float, True)
    assert grouped.schema["direct_rate"] is float
    rows = grouped.to_records()
    assert rows[0]["grp"] == "a"
    assert rows[0]["sibling_rate"] == pytest.approx(0.5)
    assert rows[0]["sibling_rate_opt"] == pytest.approx(0.5)
    assert rows[0]["direct_rate"] == pytest.approx(0.5)
    assert rows[1] == {
        "grp": "b",
        "n_active": 0,
        "n_ok_active": 0,
        "sibling_rate": 0.0,
        "sibling_rate_opt": None,
        "direct_rate": 0.0,
    }
