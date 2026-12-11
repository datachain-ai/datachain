import fnmatch
import itertools
import math
from collections import Counter

import pandas as pd
import pytest
import sqlalchemy as sa
from pydantic import BaseModel
from sqlalchemy import func

import datachain as dc
from datachain import DataModel
from datachain.lib.dc import C, DatasetMergeError
from datachain.lib.signal_schema import SignalResolvingError
from tests.utils import skip_if_not_sqlite


class User(BaseModel):
    name: str | None = None
    age: int | None = None


class Player(User):
    weight: float | None = None
    height: int | None = None


class Employee(BaseModel):
    id: int | None = None
    person: User


class TeamMember(BaseModel):
    player: str | None = None
    sport: str | None = None
    weight: float | None = None
    height: float | None = None


employees = [
    Employee(id=151, person=User(name="Alice", age=31)),
    Employee(id=152, person=User(name="Bob", age=27)),
    Employee(id=153, person=User(name="Charlie", age=54)),
    Employee(id=154, person=User(name="David", age=29)),
]
team = [
    TeamMember(player="Alice", sport="volleyball", weight=120.3, height=5.5),
    TeamMember(player="Charlie", sport="football", weight=200.0, height=6.0),
    TeamMember(player="David", sport="football", weight=158.7, height=5.7),
    TeamMember(player="John", sport="basketball", weight=250.3, height=7.0),
]


def test_merge_objects(test_session):
    ch1 = dc.read_values(emp=employees, session=test_session)
    ch2 = dc.read_values(team=team, session=test_session)
    ch = ch1.merge(ch2, "emp.person.name", "team.player")

    i = 0
    j = 0
    for items in ch.order_by("emp.person.name", "team.player"):
        assert len(items) == 2

        empl, player = items
        assert isinstance(empl, Employee)
        assert empl == employees[i]
        i += 1

        if empl.person.name != "Bob":
            assert isinstance(player, TeamMember)
            assert player.player == team[j].player
            assert player.sport == team[j].sport
            assert math.isclose(player.weight, team[j].weight, rel_tol=1e-7)
            assert math.isclose(player.height, team[j].height, rel_tol=1e-7)
            j += 1
        else:
            assert player is None

    assert i == len(employees)
    assert j == len(team) - 1


@pytest.mark.parametrize("multiple_predicates", [True, False])
def test_merge_objects_full_join(test_session, multiple_predicates):
    ch1 = dc.read_values(emp=employees, session=test_session)
    ch2 = dc.read_values(team=team, session=test_session)
    if multiple_predicates:
        ch = ch1.merge(
            ch2,
            ["emp.person.name", "emp.person.name"],
            ["team.player", "team.player"],
            full=True,
        )
    else:
        ch = ch1.merge(ch2, "emp.person.name", "team.player", full=True)

    i = 0
    for items in ch.order_by("emp.person.name", "team.player"):
        assert len(items) == 2

        empl, player = items
        if empl is None:
            assert isinstance(player, TeamMember)
            assert player.player == "John"
            continue

        if player is None:
            assert isinstance(empl, Employee)
            assert empl.person.name == "Bob"
            continue

        assert isinstance(empl, Employee)
        assert isinstance(player, TeamMember)
        assert player.player == team[i].player
        assert player.sport == team[i].sport
        assert math.isclose(player.weight, team[i].weight, rel_tol=1e-7)
        assert math.isclose(player.height, team[i].height, rel_tol=1e-7)
        i += 1

    assert i == len(employees) - 1 == len(team) - 1


def test_merge_similar_objects(test_session):
    new_employees = [
        Employee(id=152, person=User(name="Bob", age=27)),
        Employee(id=201, person=User(name="Karl", age=18)),
        Employee(id=154, person=User(name="David", age=29)),
    ]

    ch1 = dc.read_values(emp=employees, session=test_session)
    ch2 = dc.read_values(emp=new_employees, session=test_session)

    rname = "qq"
    ch = ch1.merge(ch2, "emp.person.name", rname=rname)

    assert list(ch.signals_schema.values.keys()) == ["emp", rname + "emp"]

    empl = list(ch.to_list())
    assert len(empl) == 4
    assert len(empl[0]) == 2

    ch_inner = ch1.merge(ch2, "emp.person.name", rname=rname, inner=True)
    assert len(list(ch_inner.to_list())) == 2


def test_merge_similar_objects_in_memory():
    new_employees = [
        Employee(id=152, person=User(name="Bob", age=27)),
        Employee(id=201, person=User(name="Karl", age=18)),
        Employee(id=154, person=User(name="David", age=29)),
    ]

    ch1 = dc.read_values(emp=employees, in_memory=True)
    ch2 = dc.read_values(emp=new_employees, in_memory=True)
    assert ch1.session.catalog.in_memory is True
    assert ch1.session.catalog.metastore.db.db_file == ":memory:"
    assert ch1.session.catalog.warehouse.db.db_file == ":memory:"
    assert ch2.session.catalog.in_memory is True
    assert ch2.session.catalog.metastore.db.db_file == ":memory:"
    assert ch2.session.catalog.warehouse.db.db_file == ":memory:"

    rname = "qq"
    ch = ch1.merge(ch2, "emp.person.name", rname=rname)
    assert ch.session.catalog.in_memory is True
    assert ch.session.catalog.metastore.db.db_file == ":memory:"
    assert ch.session.catalog.warehouse.db.db_file == ":memory:"

    assert list(ch.signals_schema.values.keys()) == ["emp", rname + "emp"]

    empl = list(ch.to_list())
    assert len(empl) == 4
    assert len(empl[0]) == 2

    ch_inner = ch1.merge(ch2, "emp.person.name", rname=rname, inner=True)
    assert len(list(ch_inner.to_list())) == 2


def test_merge_values(test_session):
    order_ids = [11, 22, 33, 44]
    order_descr = ["water", "water", "paper", "water"]

    delivery_ids = [11, 44]
    delivery_time = [24.0, 16.5]

    ch1 = dc.read_values(id=order_ids, descr=order_descr, session=test_session)
    ch2 = dc.read_values(id=delivery_ids, time=delivery_time, session=test_session)

    ch = ch1.merge(ch2, "id")

    assert list(ch.signals_schema.values.keys()) == [
        "id",
        "descr",
        "right_id",
        "time",
    ]

    i = 0
    j = 0
    sorted_items_list = sorted(ch.to_list(), key=lambda x: x[0])
    for items in sorted_items_list:
        assert len(items) == 4
        id, name, _right_id, time = items

        assert id == order_ids[i]
        assert name == order_descr[i]
        i += 1

        if pd.notnull(time):
            assert id == delivery_ids[j]
            assert time == delivery_time[j]
            j += 1

    assert i == len(order_ids)
    assert j == len(delivery_ids)


def test_merge_nested_key_without_collision_matches_schema(test_session):
    class Item(DataModel):
        score: float

    class Metadata(DataModel):
        score: float

    left = dc.read_values(
        id=[1, 2],
        item=[Item(score=0.5), Item(score=0.7)],
        session=test_session,
    )
    right = dc.read_values(
        id=[1, 2],
        metadata=[Metadata(score=0.3), Metadata(score=0.4)],
        session=test_session,
    )

    merged = left.merge(right, "id", rname="right_")

    schema = merged.signals_schema
    resolved = schema.resolve("id", "item.score", "metadata.score", "right_id")

    assert resolved.values["id"] is int
    assert resolved.values["item.score"] is float
    assert resolved.values["metadata.score"] is float
    # right side of a left join widens to Optional (unmatched rows would be NULL)
    assert resolved.values["right_id"] == int | None

    with pytest.raises(SignalResolvingError):
        schema.resolve("right_metadata.score")

    rows = (
        merged.select("id", "item.score", "right_id", "metadata.score")
        .order_by("id")
        .results()
    )
    assert rows == [(1, 0.5, 1, 0.3), (2, 0.7, 2, 0.4)]


def test_merge_prefixed_root_suffix_matches_schema(test_session):
    class Item(DataModel):
        score: float

    class RightItem(DataModel):
        score: float

    class ItemMetrics(DataModel):
        score: int
        confidence: int

    left = dc.read_values(
        id=[1, 2],
        item=[Item(score=0.5), Item(score=0.7)],
        right_item=[RightItem(score=0.9), RightItem(score=0.95)],
        session=test_session,
    )
    right = dc.read_values(
        id=[1, 2],
        item=[ItemMetrics(score=3, confidence=30), ItemMetrics(score=4, confidence=40)],
        session=test_session,
    )

    merged = left.merge(right, "id", rname="right_")

    schema = merged.signals_schema
    resolved = schema.resolve(
        "id",
        "item.score",
        "right_item.score",
        "right_item_1.score",
        "right_item_1.confidence",
        "right_id",
    )

    assert resolved.values["id"] is int
    assert resolved.values["item.score"] is float
    assert resolved.values["right_item.score"] is float
    assert resolved.values["right_item_1.score"] is int
    assert resolved.values["right_item_1.confidence"] is int
    # right side of a left join widens to Optional (unmatched rows would be NULL)
    assert resolved.values["right_id"] == int | None

    rows = (
        merged.select(
            "id",
            "item.score",
            "right_item.score",
            "right_item_1.score",
            "right_item_1.confidence",
            "right_id",
        )
        .order_by("id")
        .results()
    )
    assert rows == [
        (1, 0.5, 0.9, 3, 30, 1),
        (2, 0.7, 0.95, 4, 40, 2),
    ]


@pytest.mark.parametrize("full", (False, True))
def test_merge_roots_inside_rname_match_schema_after_mutate(test_session, full):
    left = dc.read_values(i=[10], t=[100], session=test_session)
    right = dc.read_values(i=[10, 30], t=[100, 300], session=test_session)
    merged = left.merge(right.mutate(i=C("i") + 0), "i", full=full)
    assert sorted(merged.to_list("i", "right_", "right__1"), key=str) == (
        [(10, 10, 100), (None, 30, 300)] if full else [(10, 10, 100)]
    )


def test_merge_roots_inside_rname_keep_signal_order_names(test_session):
    left = dc.read_values(i=[1], t=[98], session=test_session)
    right = dc.read_values(t=[99], i=[1], session=test_session)
    merged = left.merge(right, "i")
    assert list(merged.signals_schema.values) == ["i", "t", "right_", "right__1"]
    assert merged.to_list("right_", "right__1") == [(99, 1)]


def test_merge_underscores_in_model_roots_preserve_names_and_tags(test_session):
    chain = dc.read_values(
        i=[10], t=[20], p=[User(age=1)], p_=[User(age=2)], session=test_session
    )
    merged = chain.merge(chain.mutate(i=C("i") + 0), "i")
    assert merged.to_list("right_", "right__1", "right_p", "right_p_") == [
        (10, 20, User(age=1), User(age=2))
    ]


def test_merge_nested_merge_of_model_renamed_to_rname(test_session):
    class Point(DataModel):
        x: int

    inner = dc.read_values(id=[1], i=[Point(x=1)], t=[100], session=test_session)
    inner = inner.merge(
        dc.read_values(id=[1], i=[Point(x=2)], t=[200], session=test_session), "id"
    )
    outer = dc.read_values(id=[1], i=[1], t=[2], session=test_session).merge(
        inner, "id"
    )
    assert outer.to_list("id", "right_", "right__1", "right__2", "right__3") == [
        (1, Point(x=2), 200, Point(x=1), 100)
    ]


def test_merge_empty_right_schema(test_session):
    left = dc.read_values(id=[1, 2], session=test_session)
    right = dc.read_values(id=[1, 2], session=test_session).select("sys.id")
    assert left.merge(right, "sys.id").order_by("id").to_values("id") == [1, 2]


def test_merge_keeps_distinct_root_ending_in_underscore(test_session):
    left = dc.read_values(id=[1], p=[42], session=test_session)
    right = dc.read_values(key=[1], p_=[User(age=7)], session=test_session)
    assert left.merge(right, "id", "key").to_list("p", "p_") == [(42, User(age=7))]


class Empty(dc.DataModel):
    pass


@pytest.mark.parametrize("keep_model", [False, True])
def test_merge_after_zero_leaf_projection(test_session, keep_model):
    left = dc.read_values(id=[1, 2], marker=[Empty(), Empty()], session=test_session)
    base = left.merge(left, "id", inner=True)
    right = (
        base.select("marker") if keep_model else base.select_except("id", "right_id")
    )
    saved = right.persist()
    keys = saved.to_values("sys.id")
    assert len(keys) == 2
    lookup = dc.read_values(key=keys, id=[7, 8], session=test_session)
    merged = lookup.merge(saved, "key", "sys.id", inner=True)
    assert sorted(merged.to_list("key", "id")) == sorted(zip(keys, [7, 8], strict=True))


def test_zero_leaf_projection_union(test_session):
    chain = dc.read_values(x=[1, 2], session=test_session).select_except("x", "sys")
    assert chain.union(chain).count() == 4


def test_merge_model_node_does_not_shadow_column(test_session):
    class B(DataModel):
        pass

    class A(DataModel):
        b: B

    left = dc.read_values(id=[1], a=[0], session=test_session)
    right = dc.read_values(id=[1], a__b=[5], a=[A(b=B())], session=test_session)
    assert left.merge(right, "id").to_values("a__b") == [5]


def test_raw_join_keeps_delimited_names(test_session):
    left = dc.read_values(id=[1], session=test_session)._query
    right = left.select(id=dc.C.id, id__=dc.C.id + 1)
    (row,) = left.join(right, left.c("id") == right.c("id")).to_db_records()
    assert row == {"id": 1, "right_id": 1, "right_id__": 2}


@pytest.mark.parametrize("renames", [(), (("id", "right_id"),)])
def test_join_skips_columns_outside_right_renames(test_session, renames):
    query = dc.read_values(id=[1], payload=["x"], session=test_session)._query
    (row,) = query.join(query, "id", right_renames=renames).to_db_records()
    assert "payload" in row
    assert set(row) - {"id", "payload"} == {t for _, t in renames}


def test_merge_ignores_unmodeled_column_in_saved_dataset(test_session):
    left = dc.read_values(id=[1], payload=["x"], session=test_session)
    left._query.save("old", feature_schema={"id": "int"})
    right = dc.read_dataset("old", session=test_session)
    assert left.merge(right, "id").to_list("id", "payload", "right_id") == [
        (1, "x", 1)
    ]


def test_merge_rename_collides_with_existing_column_matches_schema(test_session):
    class ItemFloat(DataModel):
        score: float

    class ItemInt(DataModel):
        score: int

    class RightItemStr(DataModel):
        score: str

    left = dc.read_values(
        id=[1, 2],
        item=[ItemFloat(score=0.5), ItemFloat(score=0.7)],
        session=test_session,
    )
    right = dc.read_values(
        id=[1, 2],
        item=[ItemInt(score=5), ItemInt(score=6)],
        right_item=[RightItemStr(score="high"), RightItemStr(score="low")],
        session=test_session,
    )

    merged = left.merge(right, "id", rname="right_")

    schema = merged.signals_schema
    resolved = schema.resolve(
        "id",
        "item.score",
        "right_item.score",
        "right_item_1.score",
        "right_id",
    )

    assert resolved.values["id"] is int
    assert resolved.values["item.score"] is float
    assert resolved.values["right_item.score"] is str
    assert resolved.values["right_item_1.score"] is int
    # right side of a left join widens to Optional (unmatched rows would be NULL)
    assert resolved.values["right_id"] == int | None

    rows = (
        merged.select(
            "id",
            "item.score",
            "right_item.score",
            "right_item_1.score",
            "right_id",
        )
        .order_by("id")
        .results()
    )
    assert rows == [
        (1, 0.5, "high", 5, 1),
        (2, 0.7, "low", 6, 2),
    ]


def test_merge_multi_conditions(test_session):
    order_ids = [11, 22, 33, 44]
    order_name = ["water", "water", "paper", "water"]
    order_descr = ["still water", "still water", "white paper", "sparkling water"]

    delivery_ids = [11, 44]
    delivery_name = ["water", "unknown"]
    delivery_time = [24.0, 16.5]

    ch1 = dc.read_values(
        id=order_ids, name=order_name, descr=order_descr, session=test_session
    )
    ch2 = dc.read_values(
        id=delivery_ids, d_name=delivery_name, time=delivery_time, session=test_session
    )

    ch = ch1.merge(ch2, ("id", "name"), ("id", C("d_name")))

    res = list(ch.to_list())

    assert len(res) == max(len(employees), len(team))
    success_ids = set()
    for items in res:
        if items[3]:
            success_ids.add(items[0])

    assert success_ids == {11}


def test_merge_errors(test_session):
    ch1 = dc.read_values(emp=employees, session=test_session)
    ch2 = dc.read_values(team=team, session=test_session)

    with pytest.raises(DatasetMergeError):
        ch1.merge(ch2, "unknown")

    with pytest.raises(DatasetMergeError):
        ch1.merge(ch2, ["emp.person.name"], "unknown")

    with pytest.raises(DatasetMergeError):
        ch1.merge(ch2, ["emp.person.name"], ["unknown"])

    with pytest.raises(DatasetMergeError):
        ch1.merge(
            ch2, ("emp.person.age", func.substr(["emp.person.name"], 2)), "unknown"
        )

    ch1.merge(ch2, ["emp.person.name"], ["team.sport"])
    ch1.merge(ch2, ["emp.person.name"], ["team.sport"])

    with pytest.raises(DatasetMergeError):
        ch1.merge(ch2, ["emp.person.name"], ["team.player", "team.sport"])

    with pytest.raises(DatasetMergeError):
        ch1.merge(ch2, 33)

    with pytest.raises(DatasetMergeError):
        ch1.merge(ch2, "emp.person.name", True)


def test_merge_with_itself(test_session):
    ch = dc.read_values(emp=employees, session=test_session)
    merged = ch.merge(ch, "emp.id")

    count = 0
    for left, right in merged.order_by("emp.id"):
        assert isinstance(left, Employee)
        assert isinstance(right, Employee)
        assert left == right == employees[count]
        count += 1

    assert count == len(employees)


def test_merge_with_itself_column(test_session):
    ch = dc.read_values(emp=employees, session=test_session)
    merged = ch.merge(ch, C("emp.id"))

    count = 0
    for left, right in merged.order_by("emp.id"):
        assert isinstance(left, Employee)
        assert isinstance(right, Employee)
        assert left == right == employees[count]
        count += 1

    assert count == len(employees)


def test_merge_on_expression(test_session):
    def _get_expr(chain):
        c = chain.c("team.sport")
        return func.substr(c, func.length(c) - 3)

    chain = dc.read_values(team=team, session=test_session)
    right_dc = chain.clone()

    # cross join on "ball" from sport
    merged = chain.merge(right_dc, on=_get_expr(chain), right_on=_get_expr(right_dc))

    cross_team = [
        (left_member, right_member) for left_member in team for right_member in team
    ]

    merged.show()
    count = 0
    for left, right_dc in merged.order_by("team.player", "right_team.player"):
        assert isinstance(left, TeamMember)
        assert isinstance(right_dc, TeamMember)
        left_member, right_member = cross_team[count]
        assert left == left_member
        assert right_dc == right_member
        count += 1

    assert count == len(team) * len(team)


def test_merge_with_drops_sys_columns(test_session):
    left = dc.read_values(id=[1, 1], lval=[10, 20], session=test_session)
    right = dc.read_values(id=[1, 1], rval=["a", "b"], session=test_session)

    merged = left.merge(right, on="id")

    assert "sys" not in merged.signals_schema.values

    cols = merged.settings(sys=True).to_pandas(flatten=True).columns
    assert all(not str(col).startswith("sys") for col in cols)

    ds_name = "merge_left_dups_sys_check_sys"
    merged.save(ds_name)

    df_with_sys = (
        dc.read_dataset(ds_name, session=test_session)
        .settings(sys=True)
        .to_pandas(flatten=True)
    )

    sys_cols = [c for c in df_with_sys.columns if str(c).startswith("sys")]
    assert sys_cols

    def _col(name: str) -> str:
        for col in df_with_sys.columns:
            if str(col) == f"sys.{name}":
                return str(col)
        raise AssertionError(f"Missing sys column for {name}")

    sys_id_col = _col("id")
    sys_rand_col = _col("rand")

    sys_ids = list(df_with_sys[sys_id_col])
    assert len(sys_ids) == len(set(sys_ids))

    sys_rand = list(df_with_sys[sys_rand_col])
    assert len(sys_rand) == len(set(sys_rand))


def _chains_with_size(session, right_paths=("x", "y"), right_sizes=(3, 1)):
    left = dc.read_values(path=["x", "y"], size=[1, 2], session=session)
    right = dc.read_values(
        path=list(right_paths), size=list(right_sizes), session=session
    )
    return left, right


def _select_count(chain) -> int:
    query = chain._query.apply_steps().select()
    return str(query.compile(dialect=chain._query.dialect)).count("SELECT")


@pytest.mark.parametrize(
    "expr,expected",
    [
        (lambda: C("size") > 1, "y"),
        (lambda: C("right_size") > 1, "x"),
        (lambda: C("size") > C("right_size"), "y"),
        (lambda: C("right_size") > C("size"), "x"),
    ],
    ids=["size", "right-size", "size-gt-right-size", "right-size-gt-size"],
)
def test_filter_after_merge_reads_size_from_left_and_right_size_from_right(
    test_session, expr, expected
):
    left, right = _chains_with_size(test_session)
    merged = left.merge(right, on="path")
    assert merged.filter(expr()).to_list("path") == [(expected,)]


@pytest.mark.parametrize(
    "descending,expected",
    [(False, "x"), (True, "y")],
    ids=["ascending", "descending"],
)
def test_order_by_size_after_merge_sorts_by_left_size(
    test_session, descending, expected
):
    left, right = _chains_with_size(test_session)
    merged = left.merge(right, on="path")
    top = merged.order_by("size", descending=descending).limit(1)
    assert top.to_list("path") == [(expected,)]


def test_distinct_size_after_merge_dedupes_by_left_size(test_session):
    left, right = _chains_with_size(test_session, right_sizes=(1, 1))
    merged = left.merge(right, on="path")
    assert sorted(merged.distinct("size").to_list("path")) == [("x",), ("y",)]


@pytest.mark.parametrize(
    "extend,expected",
    [
        (lambda c: c.filter(C("size") > C("right_size")), [("y",)]),
        (lambda c: c.order_by("size", descending=True).limit(1), [("y",)]),
        (lambda c: c.order_by("path").filter(C("size") > 1), [("y",)]),
        (lambda c: c.distinct("size"), [("x",), ("y",)]),
    ],
    ids=["filter", "order-by-limit", "order-by-filter", "distinct"],
)
def test_filter_order_by_distinct_after_merge_add_no_extra_select(
    test_session, extend, expected
):
    left, right = _chains_with_size(test_session)
    chain = extend(left.merge(right, on="path"))
    assert sorted(chain.to_list("path")) == expected
    assert _select_count(chain) == _select_count(left) + _select_count(right) + 1


def test_filter_after_merge_with_right_on_reads_size_from_left(test_session):
    left = dc.read_values(path=["x", "y"], size=[1, 2], session=test_session)
    right = dc.read_values(name=["x", "y"], size=[3, 1], session=test_session)
    merged = left.merge(right, on="path", right_on="name")
    assert merged.filter(C("size") > C("right_size")).to_list("path") == [("y",)]


@pytest.mark.parametrize("inner", [True, False], ids=["inner", "left"])
def test_filter_after_merge_with_rows_missing_on_right(test_session, inner):
    left, right = _chains_with_size(test_session, right_paths=("x",), right_sizes=(1,))
    merged = left.merge(right, on="path", inner=inner)
    assert merged.filter(C("size") == C("right_size")).to_list("path") == [("x",)]
    expected = [] if inner else [("y", None)]
    assert merged.filter(C("size") > 1).to_list("path", "right_size") == expected


def test_filter_after_full_merge_with_rows_missing_on_either_side(test_session):
    left, right = _chains_with_size(
        test_session, right_paths=("x", "z"), right_sizes=(1, 3)
    )
    merged = left.merge(right, on="path", full=True)
    assert merged.filter(C("size") > 1).to_list("path", "right_path") == [("y", None)]
    assert merged.filter(C("right_size") > 1).to_list("path", "right_path") == [
        (None, "z")
    ]
    assert merged.filter(C("size") == C("right_size")).to_list("path") == [("x",)]


def test_filter_after_merging_chain_with_itself_reads_size_from_left(test_session):
    chain = dc.read_values(path=["x", "y"], size=[1, 2], session=test_session)
    merged = chain.merge(chain, on="path")
    assert merged.filter(C("size") > 1).to_list("path", "right_size") == [("y", 2)]


def test_filter_and_order_by_file_size_after_merge_read_left_file(test_session):
    left = dc.read_values(
        file=[dc.File(path="a", size=1), dc.File(path="b", size=2)],
        session=test_session,
    )
    right = dc.read_values(
        file=[dc.File(path="a", size=3), dc.File(path="b", size=1)],
        session=test_session,
    )
    merged = left.merge(right, on="file.path")
    diff = merged.filter(C("file.size") > C("right_file.size"))
    assert diff.to_list("file.path", "file.size", "right_file.size") == [("b", 2, 1)]
    assert merged.filter(C("file.size") > 1).to_list("file.path") == [("b",)]
    assert merged.order_by("file.size", descending=True).to_list("file.path") == [
        ("b",),
        ("a",),
    ]


def test_filter_after_merge_does_not_bind_size_inside_sqlalchemy_select(test_session):
    # Artificial for now: only hand-written SQLAlchemy, not a DataChain call,
    # puts a select inside a filter
    left, right = _chains_with_size(test_session)
    merged = left.merge(right, on="path")
    allowed = sa.select(sa.literal(3).label("size")).subquery()
    in_allowed = C("right_size").in_(sa.select(C("size")).select_from(allowed))
    assert merged.filter(in_allowed).to_list("path", "right_size") == [("x", 3)]


def test_sql_join_hash_includes_model_tags(test_session):
    left = dc.read_values(id=[1], session=test_session)._query
    right = dc.read_values(id=[1], session=test_session)._query
    base = left.join(right, "id").steps[-1].hash()
    with_left = (
        left.join(right, "id", left_tags=(("p___type_tag", "Payload"),))
        .steps[-1]
        .hash()
    )
    with_right = (
        left.join(right, "id", right_tags=(("p___type_tag", "Payload"),))
        .steps[-1]
        .hash()
    )
    assert len({base, with_left, with_right}) == 3


@skip_if_not_sqlite
def test_sqlite_full_join_with_null_safe_predicate(test_session):
    warehouse = test_session.catalog.warehouse
    left = sa.union_all(
        *(sa.select(sa.literal(k).label("__DC_PRESENT")) for k in [None, None, 1])
    ).subquery()
    right = sa.union_all(
        *(sa.select(sa.literal(k).label("k")) for k in [None, 2, 2])
    ).subquery()
    key = left.c["__DC_PRESENT"]
    query = warehouse.join(
        left,
        right,
        key.is_not_distinct_from(right.c.k),
        full=True,
        columns=[key.label("l"), right.c.k.label("r")],
    )
    assert Counter(warehouse.db.execute(query)) == {
        (None, None): 2,
        (1, None): 1,
        (None, 2): 2,
    }


@skip_if_not_sqlite  # ClickHouse can't join on a constant key
def test_full_merge_on_constant_left_key_keeps_unmatched_right_rows(test_session):
    left = dc.read_values(id=[1], session=test_session).limit(0)
    right = dc.read_values(region=["US", "GB"], session=test_session)
    merged = left.merge(right, on=dc.func.literal("US"), right_on="region", full=True)
    assert sorted(merged.to_values("region")) == ["GB", "US"]


@skip_if_not_sqlite
def test_sqlite_nested_full_joins_grow_linearly(test_session):
    warehouse = test_session.catalog.warehouse
    table = sa.table("t", sa.column("id"), sa.column("v"))

    def nested(k):
        query = sa.select(table.c.id, table.c.v)
        for _ in range(k):
            left, right = query.subquery(), sa.select(table).subquery()
            query = warehouse.join(
                left,
                right,
                left.c.id == right.c.id,
                full=True,
                columns=[left.c.id, left.c.v],
            )
        return len(str(query.compile(dialect=warehouse.db.dialect)))

    sizes = [nested(k) for k in range(1, 6)]
    steps = {b - a for a, b in itertools.pairwise(sizes)}
    assert max(steps) - min(steps) < 64, sizes


@skip_if_not_sqlite
@pytest.mark.parametrize(
    "operation,lookups",
    [
        (lambda left, right: left.merge(right, "file.path", full=True), 2),
        (lambda left, right: left.diff(right, "file.path", deleted=True), 2),
        (lambda left, right: left.file_diff(right), 1),
    ],
    ids=["merge", "diff", "file_diff"],
)
def test_sqlite_unindexed_join_uses_index_for_each_lookup(
    test_session, operation, lookups
):
    def snapshot(name):
        files = [dc.File(path=name)]
        return dc.read_values(file=files, session=test_session).save(name)

    chain = operation(snapshot("lhs"), snapshot("rhs"))
    db = test_session.catalog.warehouse.db
    sql, params = db.compile_to_args(chain._query.apply_steps().select())
    plan = [row[-1] for row in db.execute_str("EXPLAIN QUERY PLAN " + sql, params)]
    assert not fnmatch.filter(plan, "*TEMP B-TREE*")
    assert not fnmatch.filter(plan, "*MATERIALIZE*")
    assert not fnmatch.filter(plan, "*RIGHT-JOIN*")
    assert not fnmatch.filter(plan, "SCAN * LEFT-JOIN")
    indexed = fnmatch.filter(plan, "SEARCH * USING AUTOMATIC *INDEX (*file__path=*)*")
    assert len(indexed) == lookups, plan
