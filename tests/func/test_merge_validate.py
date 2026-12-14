from collections import Counter

import pytest
import sqlalchemy as sa

import datachain as dc
from datachain import DataModel, func
from datachain.lib.dc import DatasetMergeError


@pytest.mark.parametrize("join_kind", ["inner", "left", "full"])
@pytest.mark.parametrize(
    ("mode", "norm", "left_ids", "right_ids", "fail_side"),
    [
        ("many_to_one", "many_to_one", [1, 1, 2], [1, 2, 3], None),
        ("m:1", "many_to_one", [1, 2], [1, 1, 2], "right"),
        ("one_to_many", "one_to_many", [1, 2], [1, 1, 2], None),
        ("1:m", "one_to_many", [1, 1, 2], [1, 2], "left"),
        ("one_to_one", "one_to_one", [1, 2], [1, 2], None),
        ("1:1", "one_to_one", [1, 1], [1, 2], "left"),
        ("1:1", "one_to_one", [1, 2], [1, 1], "right"),
    ],
)
def test_merge_validate_cardinality_matrix(
    test_session, join_kind, mode, norm, left_ids, right_ids, fail_side
):
    left = dc.read_values(
        id=left_ids, lval=[f"l{i}" for i in range(len(left_ids))], session=test_session
    )
    right = dc.read_values(
        id=right_ids,
        rval=[f"r{i}" for i in range(len(right_ids))],
        session=test_session,
    )
    kwargs = {"on": "id", "inner": join_kind == "inner", "full": join_kind == "full"}
    merged = left.merge(right, validate=mode, **kwargs)

    if fail_side is None:
        expected = left.merge(right, **kwargs).to_list()
        assert Counter(merged.to_list()) == Counter(expected)
    else:
        with pytest.raises(DatasetMergeError) as exc_info:
            merged.to_list()
        msg = str(exc_info.value)
        assert all(tok in msg for tok in (fail_side, "id", norm, "duplicate key: 1"))


def test_merge_validate_right_on_and_composite_keys(test_session):
    left = dc.read_values(lid=[1, 2], session=test_session)
    right = dc.read_values(rid=[1, 1], session=test_session)
    with pytest.raises(DatasetMergeError) as exc_info:
        left.merge(right, on="lid", right_on="rid", validate="m:1").to_list()
    assert all(tok in str(exc_info.value) for tok in ("right", "lid", "rid"))

    l_comp = dc.read_values(
        task_name=["t1", "t1", "t2"],
        checksum=["h1", "h1", "h2"],
        trial=[1, 2, 1],
        session=test_session,
    )
    r_unique = dc.read_values(
        task_name=["t1", "t1", "t2"],
        checksum=["h1", "h9", "h2"],
        meta=["m1", "m1b", "m2"],
        session=test_session,
    )
    assert (
        len(
            l_comp.merge(
                r_unique, on=["task_name", "checksum"], inner=True, validate="m:1"
            ).to_list()
        )
        == 3
    )

    r_dup = dc.read_values(
        task_name=["t1", "t1", "t2"],
        checksum=["h1", "h1", "h2"],
        session=test_session,
    )
    with pytest.raises(DatasetMergeError) as comp_exc:
        l_comp.merge(r_dup, on=["task_name", "checksum"], validate="m:1").to_list()
    msg = str(comp_exc.value)
    assert all(
        tok in msg for tok in ("task_name", "checksum", "duplicate key: ('t1', 'h1')")
    )


def test_merge_validate_expression_and_constant_keys(test_session):
    left = dc.read_values(
        path=["dir/a.txt", "dir/a.txt", "dir/b.txt"],
        trial=[1, 2, 1],
        session=test_session,
    )
    right_unique = dc.read_values(
        path=["other/a.json", "other/b.json"],
        label=["la", "lb"],
        session=test_session,
    )
    expected = [
        ("dir/a.txt", 1, "other/a.json", "la"),
        ("dir/a.txt", 2, "other/a.json", "la"),
        ("dir/b.txt", 1, "other/b.json", "lb"),
    ]
    for kwargs in (
        {"on": func.path.file_stem("path"), "right_on": func.path.file_stem("path")},
        {"on": func.path.file_stem("path")},
    ):
        rows = (
            left.merge(right_unique, inner=True, validate="m:1", **kwargs)
            .order_by("path", "trial")
            .to_list()
        )
        assert rows == expected

    right_dup = dc.read_values(path=["d1/a.json", "d2/a.yaml"], session=test_session)
    with pytest.raises(DatasetMergeError, match=r"file_stem\(\).*right"):
        left.merge(right_dup, on=func.path.file_stem("path"), validate="m:1").to_list()

    l_code = dc.read_values(code=["aa1", "bb2"], k=[1, 2], session=test_session)
    r_code = dc.read_values(code=["xx1", "yy2"], k=[1, 2], session=test_session)
    assert (
        l_code.merge(
            r_code,
            on=sa.func.substr(l_code.c("code"), 3, 1),
            right_on=sa.func.substr(r_code.c("code"), 3, 1),
            inner=True,
            validate="1:1",
        )
        .order_by("code")
        .to_list()
    ) == [("aa1", 1, "xx1", 1), ("bb2", 2, "yy2", 2)]

    assert (
        l_code.merge(r_code, on=l_code.c("k") + 1, inner=True, validate="1:1")
        .order_by("k")
        .to_list()
    ) == [("aa1", 1, "xx1", 1), ("bb2", 2, "yy2", 2)]

    one_l = dc.read_values(id=[1], session=test_session)
    one_r = dc.read_values(id=[2], session=test_session)
    assert one_l.merge(
        one_r, on=sa.false(), right_on=sa.false(), inner=True, validate="m:1"
    ).to_list() == [(1, 2)]

    assert (
        l_code.merge(
            r_code,
            on=sa.tuple_(l_code.c("k"), sa.func.substr(l_code.c("code"), 3, 1)),
            right_on=sa.tuple_(r_code.c("k"), sa.func.substr(r_code.c("code"), 3, 1)),
            inner=True,
            validate="1:1",
        )
        .order_by("k")
        .to_list()
    ) == [("aa1", 1, "xx1", 1), ("bb2", 2, "yy2", 2)]

    assert (
        l_code.merge(
            r_code,
            on=sa.tuple_(
                l_code.c("k"),
                sa.tuple_(l_code.c("k"), sa.func.substr(l_code.c("code"), 3, 1)),
            ).label("nested_key"),
            right_on=sa.tuple_(
                r_code.c("k"),
                sa.tuple_(r_code.c("k"), sa.func.substr(r_code.c("code"), 3, 1)),
            ).label("nested_key"),
            inner=True,
            validate="1:1",
        )
        .order_by("k")
        .to_list()
    ) == [("aa1", 1, "xx1", 1), ("bb2", 2, "yy2", 2)]


def test_merge_implicit_right_on_resolves_union_and_func_per_side(test_session):
    class A(DataModel):
        name: str

    class B(DataModel):
        code: int

    left = dc.read_values(obj=[A(name="x"), A(name="y")], session=test_session)
    right = dc.read_values(
        obj=[A(name="x"), B(code=1)],
        output={"obj": A | B},
        session=test_session,
    )
    for validate in (None, "1:1"):
        assert left.merge(
            right, on=left.c("obj.name"), inner=True, validate=validate
        ).to_list() == [(A(name="x"), A(name="x"))]

    l_scalar = dc.read_values(k=[1], session=test_session)
    r_opt = dc.read_values(
        k=[A(name="x")], output={"k": A | None}, session=test_session
    )
    for validate in (None, "1:1"):
        assert (
            len(
                l_scalar.merge(
                    r_opt, on=func.isnone("k"), inner=True, validate=validate
                ).to_list()
            )
            == 1
        )

    a = dc.read_values(name=["d1/a.txt", "d1/b.txt"], lv=[1, 2], session=test_session)
    b = dc.read_values(
        name=["d2/a.json", "d2/b.json"], rv=[10, 20], session=test_session
    )
    key = func.path.file_stem(dc.C("name"))
    for validate in (None, "1:1"):
        assert a.merge(b, on=key, inner=True, validate=validate).order_by(
            "lv"
        ).to_list() == [
            ("d1/a.txt", 1, "d2/a.json", 10),
            ("d1/b.txt", 2, "d2/b.json", 20),
        ]
        assert a.merge(a, on=key, inner=True, validate=validate).order_by(
            "lv"
        ).to_list() == [
            ("d1/a.txt", 1, "d1/a.txt", 1),
            ("d1/b.txt", 2, "d1/b.txt", 2),
        ]


def test_merge_validate_rejects_cross_table_key_expression(test_session):
    left = dc.read_values(k=[0], session=test_session)
    right = dc.read_values(k=[1, 2], session=test_session)
    with pytest.raises(
        DatasetMergeError, match="cannot reference the opposite dataset"
    ):
        left.merge(
            right, on=left.c("k") + right.c("k"), right_on="k", validate="m:1"
        ).to_list()


@pytest.mark.parametrize(
    ("mode", "left_ids", "right_ids", "fail_side"),
    [
        ("m:1", [1, 1, 2], [1, 2, 3], None),
        ("m:1", [1, 1, 2], [1, 1, 2], "right"),
        ("1:1", [1, 2], [1, 2], None),
        ("1:1", [1, 1], [1, 2], "left"),
        ("1:m", [1, 1], [1, 2], "left"),
    ],
)
def test_merge_validate_lazy_single_execution_and_fail_fast_udf(
    test_session, mode, left_ids, right_ids, fail_side
):
    left_calls: list[int] = []
    right_calls: list[int] = []

    def enrich_left(id: int) -> str:
        left_calls.append(id)
        return f"l_{id}"

    def enrich_right(id: int) -> str:
        right_calls.append(id)
        return f"r_{id}"

    left = dc.read_values(id=left_ids, session=test_session).map(
        lval=enrich_left, output=str
    )
    right = dc.read_values(id=right_ids, session=test_session).map(
        rval=enrich_right, output=str
    )

    merged = left.merge(right, on="id", inner=True, validate=mode)
    assert left_calls == []
    assert right_calls == []

    if fail_side is not None:
        with pytest.raises(DatasetMergeError, match=fail_side):
            merged.save(f"test_merge_validate_udf_fail_{mode.replace(':', '_')}")
        assert merged._query.temp_table_names == []
        if fail_side == "right":
            assert left_calls == []
            assert sorted(right_calls) == sorted(right_ids)
        else:
            assert sorted(left_calls) == sorted(left_ids)
            assert right_calls == []
    else:
        saved = merged.save(f"test_merge_validate_udf_{mode.replace(':', '_')}")
        assert len(saved.to_list()) == len(left_ids)
        assert sorted(left_calls) == sorted(left_ids)
        assert sorted(right_calls) == sorted(right_ids)


def test_merge_validate_null_keys_and_falsy_values(test_session):
    l_single = dc.read_values(k=[None, None, "a"], lv=[1, 2, 3], session=test_session)
    r_single = dc.read_values(
        k=[None, None, "a"], rv=[10, 20, 30], session=test_session
    )
    assert l_single.merge(r_single, on="k", inner=True, validate="1:1").to_list() == [
        ("a", 3, "a", 30)
    ]

    l_comp = dc.read_values(
        k1=["a", "a", None], k2=["x", None, "y"], lv=[1, 2, 3], session=test_session
    )
    r_comp = dc.read_values(
        k1=["a", "a", "a", None, None, None],
        k2=["x", None, None, "y", "y", None],
        rv=[10, 20, 21, 30, 31, 40],
        session=test_session,
    )
    assert l_comp.merge(
        r_comp, on=["k1", "k2"], inner=True, validate="m:1"
    ).to_list() == [("a", "x", 1, "a", "x", 10)]

    assert (
        len(l_single.merge(r_single, on="k", right_on=sa.null(), inner=True).to_list())
        == 6
    )
    with pytest.raises(DatasetMergeError, match="literal NULL"):
        l_single.merge(r_single, on="k", right_on=sa.null(), validate="1:1")

    for dup_vals in (["", ""], [0, 0]):
        with pytest.raises(DatasetMergeError, match="right"):
            dc.read_values(k=[dup_vals[0]], session=test_session).merge(
                dc.read_values(k=dup_vals, session=test_session),
                on="k",
                validate="m:1",
            ).to_list()


def test_merge_validate_temp_table_cleanup_across_merge_union_and_subtract(
    test_session,
):
    a = dc.read_values(k=[1, 2], av=["a1", "a2"], session=test_session)
    b = dc.read_values(k=[1, 2], bv=["b1", "b2"], session=test_session)
    c_dup = dc.read_values(k=[1, 1], cv=["c1", "c2"], session=test_session)

    warehouse = test_session.catalog.warehouse
    before_tmp = set(warehouse.get_temp_table_names())
    bad = b.merge(c_dup, on="k", validate="m:1")

    for failing in (
        a.merge(bad, on="k", validate="m:1"),
        bad.union(bad),
        a.subtract(bad, on="k"),
    ):
        with pytest.raises(DatasetMergeError, match="right"):
            failing.to_list()
        assert set(warehouse.get_temp_table_names()) == before_tmp
        assert failing._query.temp_table_names == []

    c_ok = dc.read_values(k=[1, 2], cv=["c1", "c2"], session=test_session)
    outer = a.merge(b.merge(c_ok, on="k", validate="1:1"), on="k", validate="1:1")
    for _ in range(3):
        assert len(outer.to_list()) == 2
        assert set(warehouse.get_temp_table_names()) == before_tmp


def test_merge_validate_sys_id_consistent_across_modes(test_session):
    dc.read_values(v=["a", "b", "c"], session=test_session).save(
        "test_merge_validate_sys_id_base"
    )
    left = dc.read_dataset(
        "test_merge_validate_sys_id_base", session=test_session
    ).filter(dc.C("v") != "a")
    right = dc.read_dataset("test_merge_validate_sys_id_base", session=test_session)

    expected = left.merge(right, on="sys.id", inner=True).order_by("v").to_list()
    assert expected == [("b", "b"), ("c", "c")]
    for mode in ("1:1", "1:m", "m:1", "m:m"):
        assert (
            left.merge(right, on="sys.id", inner=True, validate=mode)
            .order_by("v")
            .to_list()
            == expected
        )
    assert Counter(
        left.merge(right, on="sys.id", full=True, validate="1:1").to_list()
    ) == {("b", "b"): 1, ("c", "c"): 1, (None, "a"): 1}


def test_merge_validate_aliases_hash_errors_self_join_and_empty(test_session):
    left = dc.read_values(id=[1, 1], lval=["a", "b"], session=test_session)
    right = dc.read_values(id=[1, 1], rval=["x", "y"], session=test_session)

    h_none = left.merge(right, on="id")._query.hash()
    for noop in (None, "many_to_many", "m:m"):
        assert left.merge(right, on="id", validate=noop)._query.hash() == h_none
        assert len(left.merge(right, on="id", validate=noop).to_list()) == 4

    h_m1 = left.merge(right, on="id", validate="m:1")._query.hash()
    assert h_m1 == left.merge(right, on="id", validate="many_to_one")._query.hash()
    assert h_m1 != h_none
    assert h_m1 != left.merge(right, on="id", validate="1:1")._query.hash()

    for bad in ("invalid", "", 123, "1:2"):
        with pytest.raises(ValueError, match="Invalid validate argument"):
            left.merge(right, on="id", validate=bad)  # type: ignore[arg-type]

    with pytest.raises(DatasetMergeError, match="id in right"):
        left.merge(
            dc.read_values(other=[1, 2], session=test_session), on="id", validate="m:1"
        )
    with pytest.raises(DatasetMergeError, match=r"id.*in right"):
        left.merge(
            dc.read_values(other=[1, 2], session=test_session),
            on=left.c("id"),
            validate="m:1",
        )
    with pytest.raises(DatasetMergeError, match=r"id.*in right"):
        left.merge(
            dc.read_values(other=[1, 2], session=test_session),
            on=left.c("id") + 1,
            validate="m:1",
        )
    with pytest.raises(DatasetMergeError, match=r"got type '<class 'int'>'"):
        left.merge(right, on=123)  # type: ignore[arg-type]

    unique = dc.read_values(id=[1, 2], val=["a", "b"], session=test_session)
    assert len(unique.merge(unique, on="id", validate="1:1").to_list()) == 2
    with pytest.raises(DatasetMergeError, match="left"):
        left.merge(left, on="id", validate="1:1").to_list()

    empty = dc.read_values(
        id=[], val=[], output={"id": int, "val": str}, session=test_session
    )
    assert unique.merge(empty, on="id", inner=True, validate="1:1").to_list() == []
    assert empty.merge(unique, on="id", inner=True, validate="1:1").to_list() == []


def test_merge_validate_full_join_null_models_and_zero_extra_copies(
    test_session, monkeypatch
):
    class Item(DataModel):
        name: str

    dc.read_values(
        k=[1, None, None],
        item=[Item(name="l1"), Item(name="ln"), Item(name="ln")],
        output={"k": int | None, "item": Item},
        session=test_session,
    ).save("test_merge_validate_full_l")
    dc.read_values(
        k=[1, 2, None, None],
        item=[Item(name="r1"), Item(name="r2"), Item(name="rn"), Item(name="rn")],
        output={"k": int | None, "item": Item},
        session=test_session,
    ).save("test_merge_validate_full_r")
    left_m = dc.read_dataset("test_merge_validate_full_l", session=test_session)
    right_m = dc.read_dataset("test_merge_validate_full_r", session=test_session)

    wh = test_session.catalog.warehouse
    orig_insert = wh.insert_into
    inserts: list[str] = []

    def spy_insert(table, query, **kw):
        inserts.append(table.name)
        return orig_insert(table, query, **kw)

    monkeypatch.setattr(wh, "insert_into", spy_insert)

    res = left_m.merge(right_m, on="k", full=True, validate="1:1").to_list(
        "k", "item", "right_k", "right_item"
    )
    assert inserts == []
    expected = left_m.merge(right_m, on="k", full=True).to_list(
        "k", "item", "right_k", "right_item"
    )
    assert sorted(res, key=str) == sorted(expected, key=str)


def test_merge_validate_keyword_only_and_error_export(test_session):
    assert dc.DatasetMergeError is DatasetMergeError
    assert "DatasetMergeError" in dc.__all__
    assert issubclass(DatasetMergeError, dc.DataChainError)

    left = dc.read_values(id=[1], session=test_session)
    right = dc.read_values(id=[1], session=test_session)
    with pytest.raises(TypeError):
        left.merge(right, "id", None, False, False, "right_", "1:1")  # type: ignore[misc]


def test_merge_validate_nondeterministic_inputs_use_single_snapshot(
    test_session, monkeypatch
):
    wh = test_session.catalog.warehouse
    before_tmp = set(wh.get_temp_table_names())

    left = dc.read_values(k=[1, 2], lv=["l1", "l2"], session=test_session)
    right = dc.read_values(k=[1, 1, 2], rv=["a", "b", "c"], session=test_session)

    # Exact P0 repro: left.merge(right.sample(2), on="k", validate="m:1")
    # Every iteration must either raise DatasetMergeError or return true m:1 rows
    # with zero duplicate keys for k=1.
    for _ in range(40):
        merged = left.merge(right.sample(2), on="k", validate="m:1")
        try:
            rows = merged.to_list()
        except DatasetMergeError as exc:
            assert "right" in str(exc)
            assert "duplicate key: 1" in str(exc)
        else:
            assert len(rows) == 2
            assert Counter(r[0] for r in rows) == {1: 1, 2: 1}
            assert sorted(rows) in (
                [(1, "l1", 1, "a"), (2, "l2", 2, "c")],
                [(1, "l1", 1, "b"), (2, "l2", 2, "c")],
            )
        assert set(wh.get_temp_table_names()) == before_tmp
        assert merged._query.temp_table_names == []

    # Same guarantee on the left side (1:m) and with non-deterministic mutate(rand()).
    for _ in range(25):
        merged_1m = right.sample(2).merge(left, on="k", validate="1:m")
        try:
            rows = merged_1m.to_list()
        except DatasetMergeError as exc:
            assert "left" in str(exc)
            assert "duplicate key: 1" in str(exc)
        else:
            assert Counter(r[0] for r in rows) == {1: 1, 2: 1}
        assert set(wh.get_temp_table_names()) == before_tmp

    left_rand = dc.read_values(k=[0, 1], session=test_session)
    right_rand = dc.read_values(id=[1, 2], session=test_session).mutate(
        rk=func.ifelse(func.rand() % 2 == 0, 0, 1)
    )
    for _ in range(25):
        merged_rand = left_rand.merge(right_rand, on="k", right_on="rk", validate="m:1")
        try:
            rows = merged_rand.to_list()
        except DatasetMergeError as exc:
            assert "right" in str(exc)
        else:
            rks = [r[2] for r in rows if r[2] is not None]
            assert sorted(rks) == [0, 1]
        assert set(wh.get_temp_table_names()) == before_tmp

    # Static saved side has zero extra copies; validated sampled side snapshots once;
    # sys.id is preserved across the materialized snapshot.
    dc.read_values(k=[10, 20, 30], session=test_session).save(
        "test_merge_validate_sample_sys_id"
    )
    base = dc.read_dataset("test_merge_validate_sample_sys_id", session=test_session)

    orig_insert = wh.insert_into
    inserts: list[str] = []

    def spy_insert(table, query, **kw):
        inserts.append(table.name)
        return orig_insert(table, query, **kw)

    monkeypatch.setattr(wh, "insert_into", spy_insert)

    sys_rows = (
        base.sample(2).merge(base, on="sys.id", inner=True, validate="1:1").to_list()
    )
    assert len(inserts) == 1
    assert len(sys_rows) == 2
    assert all(left_val == right_val for left_val, right_val in sys_rows)
    assert set(wh.get_temp_table_names()) == before_tmp

    # Fail-fast UDF ordering and zero leaked temp tables on duplicate sample.
    left_calls: list[int] = []

    def enrich_left(k: int) -> str:
        left_calls.append(k)
        return f"l_{k}"

    left_udf = dc.read_values(k=[1, 2], session=test_session).map(
        lval=enrich_left, output=str
    )
    dup_sample = dc.read_values(k=[1, 1], rv=["a", "b"], session=test_session).sample(2)
    failing = left_udf.merge(dup_sample, on="k", validate="m:1")
    with pytest.raises(DatasetMergeError, match="right"):
        failing.to_list()
    assert left_calls == []
    assert set(wh.get_temp_table_names()) == before_tmp
    assert failing._query.temp_table_names == []
