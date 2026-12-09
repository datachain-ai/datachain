"""Functional tests for multi-arm ``Union[...]`` support (tagged unions).

Covers every union kind end to end — ``basic | basic``,
``Model | Model`` (arms declaring the same fields included), mixed
``basic | Model`` and nullable
``Union[...] | None`` — through ``read_values`` / ``map`` ingestion, ``save``
round-trips, parquet/JSON export, and the query ops (filter / mutate / select /
group_by / isnone / count / union). The active arm is stored under a ``_type_tag``
discriminator; inactive arms are NULL. These run on both SQLite and ClickHouse
(via ``scripts/run-clickhouse-tests.sh``).

Rows are read with an explicit ``id`` column and ordered by it; ``sys.id`` order
is not stable across backends for generated rows.
"""

import json
from typing import Literal, Union

import pytest
from pydantic import Field

import datachain as dc
from datachain import C, func
from datachain.lib.data_model import DataModel
from datachain.lib.signal_schema import SignalResolvingError
from datachain.lib.utils import (
    DataChainColumnError,
    DataChainError,
    DataChainParamsError,
)


class _Foo(DataModel):
    a: int = 0
    b: str = ""


class _Bar(DataModel):
    x: float = 0.0


class _Holder(DataModel):
    id: int = 0
    payload: str | int = 0


class _Cat(DataModel):
    name: str = ""


class _Dog(DataModel):
    name: str = ""


class _PetHolder(DataModel):
    pet: _Cat | _Dog


class _HumanLabel(DataModel):
    kind: Literal["human"] = "human"
    label: str = ""


class _ModelLabel(DataModel):
    kind: Literal["model"] = "model"
    label: str = ""


class _Labelled(DataModel):
    labels: list[_HumanLabel | _ModelLabel] = []  # noqa: RUF012


def _ordered(chain, *cols):
    return chain.order_by("id").to_list("id", *cols)


def test_scalar_union_roundtrip(test_session):
    dc.read_values(
        id=[1, 2, 3, 4],
        value=["hello", 42, "world", 7],
        output={"id": int, "value": str | int},
        session=test_session,
    ).save("u_scalar")
    back = dc.read_dataset("u_scalar", session=test_session)
    assert _ordered(back, "value") == [(1, "hello"), (2, 42), (3, "world"), (4, 7)]


def test_read_records_scalar_union(test_session):
    dc.read_records(
        [{"id": 1, "value": "a"}, {"id": 2, "value": 7}],
        schema={"id": int, "value": str | int},
        session=test_session,
    ).save("u_rec_scalar")
    back = dc.read_dataset("u_rec_scalar", session=test_session)
    assert _ordered(back, "value") == [(1, "a"), (2, 7)]


def test_list_of_model_union_rejected(test_session):
    with pytest.raises(DataChainParamsError, match="DataModel arm is not supported"):
        dc.read_values(
            items=[[_Foo(a=1), _Bar(x=2.0)]],
            output={"items": list[_Foo | _Bar]},
            session=test_session,
        )


def test_read_records_preflattened_union_key(test_session):
    chain = dc.read_records(
        [{"v__int": 99}, {"v__str": "z"}, {}],
        schema={"v": int | str | None},
        session=test_session,
    )
    assert sorted(chain.to_values("v"), key=lambda v: (v is None, str(v))) == [
        99,
        "z",
        None,
    ]


def test_records_round_trip_union_inside_model(test_session):
    covers = [_Holder(id=1, payload=7), _Holder(id=2, payload="z")]
    records = dc.read_values(m=covers, session=test_session).to_records()
    back = dc.read_records(records, schema={"m": _Holder}, session=test_session)
    assert sorted(back.to_values("m"), key=lambda m: m.id) == covers


def test_read_records_rejects_unsupported_schema_type(test_session):
    with pytest.raises(DataChainParamsError, match="is not supported"):
        dc.read_records([], schema={"v": str | list[str]}, session=test_session)


def test_read_records_model_union(test_session):
    items = [_Foo(a=1, b="z"), _Bar(x=2.5)]
    dc.read_records(
        [{"id": 1, "item": items[0]}, {"id": 2, "item": items[1]}],
        schema={"id": int, "item": _Foo | _Bar},
        session=test_session,
    ).save("u_rec_models")
    back = dc.read_dataset("u_rec_models", session=test_session)
    assert [v for _, v in _ordered(back, "item")] == items


def test_model_union_roundtrip(test_session):
    items = [_Foo(a=1, b="z"), _Bar(x=2.5), _Foo(a=9, b="q")]
    dc.read_values(
        id=[1, 2, 3],
        item=items,
        output={"id": int, "item": _Foo | _Bar},
        session=test_session,
    ).save("u_models")
    back = dc.read_dataset("u_models", session=test_session)
    assert [v for _, v in _ordered(back, "item")] == items


def test_mixed_union_roundtrip(test_session):
    items = ["txt", _Foo(a=2, b="m"), 5]
    dc.read_values(
        id=[1, 2, 3],
        value=items,
        output={"id": int, "value": str | int | _Foo},
        session=test_session,
    ).save("u_mixed")
    back = dc.read_dataset("u_mixed", session=test_session)
    assert [v for _, v in _ordered(back, "value")] == items


def test_nullable_union_roundtrip(test_session):
    dc.read_values(
        id=[1, 2, 3, 4],
        value=["a", 3, None, "c"],
        output={"id": int, "value": str | int | None},
        session=test_session,
    ).save("u_nullable")
    back = dc.read_dataset("u_nullable", session=test_session)
    assert [v for _, v in _ordered(back, "value")] == ["a", 3, None, "c"]


def test_union_float_arm_roundtrip(test_session):
    # A float arm works in a multi-arm union (the _type_tag disambiguates it),
    # unlike the single-arm float | None.
    items = [1.5, "txt", 2.0]
    dc.read_values(
        id=[1, 2, 3],
        value=items,
        output={"id": int, "value": str | float},
        session=test_session,
    ).save("u_float")
    back = dc.read_dataset("u_float", session=test_session)
    assert [v for _, v in _ordered(back, "value")] == items


def test_select_arm_path_on_union_nested_in_model(test_session):
    class Outer(DataModel):
        name: str = ""
        val: int | str = 0

    s = dc.read_values(o=[Outer(name="x", val=10)], output={"o": Outer}).save("u_sel")
    whole = s.select("o.val").to_records()
    assert s.select("o.val.int").to_records() == whole
    assert s.select("o.val.str").to_records() == whole


def test_union_nested_in_model_roundtrip(test_session):
    holders = [_Holder(id=1, payload="x"), _Holder(id=2, payload=99)]
    dc.read_values(
        id=[1, 2],
        h=holders,
        output={"id": int, "h": _Holder},
        session=test_session,
    ).save("u_nested")
    back = dc.read_dataset("u_nested", session=test_session)
    assert [v for _, v in _ordered(back, "h")] == holders


def test_union_nested_same_shaped_arms_roundtrip(test_session):
    dc.read_values(
        id=[1],
        h=[_PetHolder(pet=_Dog(name="fido"))],
        output={"id": int, "h": _PetHolder},
        session=test_session,
    ).save("u_nested_same_shape")
    back = _ordered(dc.read_dataset("u_nested_same_shape", session=test_session), "h")
    assert back[0][1].pet == _Dog(name="fido")


def test_same_shaped_arms_survive_ops(test_session, tmp_path):
    pets = [_Dog(name="fido"), _Cat(name="tom")]
    dc.read_values(
        id=[1, 2],
        pet=pets,
        output={"id": int, "pet": _Cat | _Dog},
        session=test_session,
    ).save("u_same_shape_ops")
    saved = dc.read_dataset("u_same_shape_ops", session=test_session)
    assert [v for _, v in _ordered(saved, "pet")] == pets

    path = str(tmp_path / "same_shape.parquet")
    saved.order_by("id").to_parquet(path)
    from_parquet = dc.read_parquet(path, session=test_session)
    assert [v for _, v in _ordered(from_parquet, "pet")] == pets

    assert saved.filter(func.isnone("pet._Cat.name")).to_values("pet") == [pets[0]]
    assert saved.group_by(n=func.count("pet")).to_values("n") == [2]

    right = dc.read_values(
        id=[1, 2], k=["x", "y"], output={"id": int, "k": str}, session=test_session
    )
    assert [v for _, v in _ordered(saved.merge(right, on="id"), "pet")] == pets

    other = dc.read_values(
        id=[3, 4],
        pet=[_Cat(name="mia"), _Dog(name="rex")],
        output={"id": int, "pet": _Cat | _Dog},
        session=test_session,
    )
    combined = saved.union(other)
    assert [v for _, v in _ordered(combined, "pet")] == [
        *pets,
        _Cat(name="mia"),
        _Dog(name="rex"),
    ]


def test_same_shaped_arms_in_a_collection_rejected(test_session):
    class _Pets(DataModel):
        pets: list[_Cat | _Dog] = []  # noqa: RUF012

    with pytest.raises(DataChainParamsError, match="declare the same field names"):
        dc.read_values(
            id=[1],
            p=[_Pets()],
            output={"id": int, "p": _Pets},
            session=test_session,
        )


def test_literal_discriminator_keeps_arm_inside_a_collection(test_session):
    dc.read_values(
        id=[1],
        s=[_Labelled(labels=[_ModelLabel(label="dog"), _HumanLabel(label="cat")])],
        output={"id": int, "s": _Labelled},
        session=test_session,
    ).save("u_json_discriminated")
    back = _ordered(dc.read_dataset("u_json_discriminated", session=test_session), "s")
    assert back[0][1].labels == [_ModelLabel(label="dog"), _HumanLabel(label="cat")]


def test_map_returns_union(test_session):
    base = dc.read_values(id=[1, 2, 3, 4], session=test_session)

    def f(id) -> str | int:
        return "even" if id % 2 == 0 else id

    base.map(r=f, output={"r": str | int}).save("u_map")
    back = dc.read_dataset("u_map", session=test_session)
    assert _ordered(back, "r") == [(1, 1), (2, "even"), (3, 3), (4, "even")]


def test_union_parquet_roundtrip(test_session, tmp_path):
    items = [_Foo(a=1, b="z"), _Bar(x=2.5)]
    path = str(tmp_path / "u.parquet")
    dc.read_values(
        id=[1, 2],
        item=items,
        output={"id": int, "item": _Foo | _Bar},
        session=test_session,
    ).order_by("id").to_parquet(path)
    back = dc.read_parquet(path, session=test_session)
    assert [v for _, v in _ordered(back, "item")] == items


def test_union_jsonl_export(test_session, tmp_path):
    path = str(tmp_path / "u.jsonl")
    dc.read_values(
        id=[1, 2],
        value=["hello", 42],
        output={"id": int, "value": str | int},
        session=test_session,
    ).order_by("id").to_jsonl(path)
    with open(path) as f:
        rows = [json.loads(line) for line in f.read().splitlines() if line]
    rows.sort(key=lambda r: r["id"])
    assert rows == [{"id": 1, "value": "hello"}, {"id": 2, "value": 42}]


def _nullable_union(test_session):
    return dc.read_values(
        id=[1, 2, 3, 4, 5],
        value=["hi", 42, "yo", 7, None],
        output={"id": int, "value": str | int | None},
        session=test_session,
    )


def test_union_isnone(test_session):
    chain = _nullable_union(test_session)
    assert chain.filter(func.isnone("value")).count() == 1
    assert chain.filter(func.not_(func.isnone("value"))).count() == 4


def test_union_count_present(test_session):
    chain = _nullable_union(test_session)
    assert chain.group_by(c=func.count("value")).to_values("c") == [4]


def test_union_filter_on_arm(test_session):
    chain = _nullable_union(test_session)
    assert chain.filter(C("value.int") == 42).to_values("value") == [42]
    assert chain.filter(C("value.str") == "hi").to_values("value") == ["hi"]


def test_union_mutate_on_arm(test_session):
    chain = _nullable_union(test_session)
    assert _ordered(chain.mutate(z=C("value.int")), "z") == [
        (1, None),
        (2, 42),
        (3, None),
        (4, 7),
        (5, None),
    ]


def test_union_filter_combined_arms(test_session):
    chain = dc.read_values(
        id=[1, 2, 3, 4],
        value=["hello", 42, "world", 7],
        output={"id": int, "value": str | int},
        session=test_session,
    )
    expr = (C("value.int") > 10) | (C("value.str") == "hello")
    assert chain.filter(expr).order_by("id").to_values("id") == [1, 2]
    assert chain.filter((C("value.int") > 0) & (C("value.int") < 50)).order_by(
        "id"
    ).to_values("id") == [2, 4]
    # 3+ clauses combine into one BooleanClauseList (variadic, not binary)
    assert chain.filter(
        (C("value.int") > 40) | (C("value.str") == "world") | (C("value.int") == 7)
    ).order_by("id").to_values("id") == [2, 3, 4]
    assert chain.filter(
        func.or_(C("value.int") > 10, C("value.str") == "hello")
    ).order_by("id").to_values("id") == [1, 2]
    assert _ordered(chain.mutate(z=(C("value.int") > 10)), "z") == [
        (1, None),
        (2, True),
        (3, None),
        (4, False),
    ]


def test_union_filter_negation_and_unary(test_session):
    chain = dc.read_values(
        id=[1, 2, 3, 4],
        value=[10, "hello", 20, 30],
        output={"id": int, "value": int | str},
        session=test_session,
    )
    # ~ over a clause list and unary - over an arm path (UnaryExpression nodes)
    assert chain.filter(~((C("value.int") == 10) | (C("value.int") == 20))).to_values(
        "id"
    ) == [4]
    # str row (id 2) has a NULL int slot whose sort position is backend-specific
    ids = chain.order_by(-C("value.int")).to_values("id")
    assert [i for i in ids if i != 2] == [4, 3, 1]


def test_union_case_ifelse_over_arm(test_session):
    chain = dc.read_values(
        k=[1, 2, 3],
        v=[10, "hi", 20],
        output={"k": int, "v": int | str},
        session=test_session,
    )
    out = chain.mutate(label=func.ifelse(C("v.int") > 15, "big", "small"))
    assert sorted((r["k"], r["label"]) for r in out.to_records()) == [
        (1, "small"),
        (2, "small"),
        (3, "big"),
    ]
    out2 = chain.mutate(
        g=func.case((C("v.int") > 15, "big"), (C("v.int") > 5, "mid"), else_="lo")
    )
    assert sorted((r["k"], r["g"]) for r in out2.to_records()) == [
        (1, "mid"),
        (2, "lo"),
        (3, "big"),
    ]


def test_union_select_except_atomic(test_session):
    from datachain.lib.signal_schema import SignalRemoveError

    chain = dc.read_values(
        id=[1, 2, 3],
        value=["a", 1, 2],
        name=["x", "y", "z"],
        output={"id": int, "value": str | int, "name": str},
        session=test_session,
    )
    for arg in ("value.int", "value.str"):
        with pytest.raises(SignalRemoveError, match="Union is atomic"):
            chain.select_except(arg).to_records()
    assert sorted(chain.select_except("value").to_records()[0]) == ["id", "name"]


def test_union_root_reference_raises_guard(test_session):
    from datachain.lib.utils import DataChainColumnError

    chain = dc.read_values(
        id=[1, 2],
        value=["x", 1],
        output={"id": int, "value": str | int},
        session=test_session,
    )
    with pytest.raises(DataChainColumnError, match="multi-arm Union"):
        chain.filter(C("value") == 1).to_values("id")


def test_union_select_keeps_whole_signal(test_session):
    chain = _nullable_union(test_session)
    assert [v for _, v in _ordered(chain.select("id", "value.int"), "value")] == [
        "hi",
        42,
        "yo",
        7,
        None,
    ]


def test_union_distinct_on_arm(test_session):
    # a union is atomic: distinct on an arm path dedups on the whole value, so
    # other-arm rows are not collapsed into one shared NULL-slot row
    chain = dc.read_values(
        id=[1, 2, 3, 4, 5],
        value=["a", "b", 1, 1, 2],
        output={"id": int, "value": str | int},
        session=test_session,
    )
    assert sorted(chain.distinct("value.str").to_values("value"), key=str) == [
        1,
        2,
        "a",
        "b",
    ]
    assert chain.distinct("value.str").count() == chain.distinct("value.int").count()


def test_readable_arm_access_across_ops(test_session):
    chain = dc.read_values(
        id=[1, 2, 3, 4],
        value=["hi", 42, "yo", 7],
        output={"id": int, "value": str | int},
        session=test_session,
    )
    assert chain.filter(C("value.int") == 42).to_values("id") == [2]
    assert chain.distinct("value.int").count() == 4  # atomic: hi, 42, yo, 7
    # id breaks the tie between the two str rows (NULL int arm), undefined otherwise
    assert chain.order_by("value.int", "id").to_values("value") == [7, 42, "hi", "yo"]
    assert _ordered(chain.select("id", "value.int"), "value") == [
        (1, "hi"),
        (2, 42),
        (3, "yo"),
        (4, 7),
    ]


def test_arm_path_works_in_c_and_merge(test_session):
    left = dc.read_values(
        id=[1, 2],
        value=["hi", 42],
        output={"id": int, "value": str | int},
        session=test_session,
    )
    assert left.c("value.str").name == "value__str"
    right = dc.read_values(
        rid=[9],
        value=["hi"],
        output={"rid": int, "value": str | int},
        session=test_session,
    )
    merged = left.merge(right, on="value.str", right_on="value.str", inner=True)
    assert merged.to_values("id") == [1]


def test_union_combination_same_type(test_session):
    left = dc.read_values(
        id=[1, 2],
        value=["a", 1],
        output={"id": int, "value": str | int},
        session=test_session,
    )
    right = dc.read_values(
        id=[3, 4],
        value=[2, "b"],
        output={"id": int, "value": str | int},
        session=test_session,
    )
    left.union(right).save("u_union_op")
    back = dc.read_dataset("u_union_op", session=test_session)
    assert _ordered(back, "value") == [(1, "a"), (2, 1), (3, 2), (4, "b")]


def test_merge_keeps_union_on_unmatched_rows(test_session):
    # An outer-join unmatched row pads the right columns with NULL; the union on the
    # left must survive (the _type_tag is nullable precisely for this).
    left = dc.read_values(
        id=[1, 2, 3],
        value=["a", 1, "b"],
        output={"id": int, "value": str | int},
        session=test_session,
    )
    right = dc.read_values(
        id=[1, 2], k=["x", "y"], output={"id": int, "k": str}, session=test_session
    )
    merged = left.merge(right, on="id", inner=False)
    assert _ordered(merged, "value") == [(1, "a"), (2, 1), (3, "b")]


def test_merge_widens_union_on_the_padded_side(test_session):
    left = dc.read_values(id=[1, 2], session=test_session)
    right = dc.read_values(
        right_id=[1],
        value=["x"],
        output={"right_id": int, "value": int | str},
        session=test_session,
    )
    merged = left.merge(right, on="id", right_on="right_id", inner=False)

    assert _ordered(merged, "value") == [(1, "x"), (2, None)]
    assert merged.signals_schema.values["value"] == int | str | None


def test_to_storage_takes_a_type_qualified_signal(tmp_path, test_session):
    from datachain.lib.file import ImageFile, TextFile

    src = tmp_path / "a.txt"
    src.write_text("hi")
    chain = dc.read_values(
        f=[TextFile(source=tmp_path.as_uri(), path="a.txt")],
        output={"f": TextFile | ImageFile},
        session=test_session,
    )
    out = tmp_path / "out"
    with pytest.raises(SignalResolvingError, match=r"ambiguous|not found"):
        chain.to_storage(out.as_posix(), signal="f", placement="filename")

    chain.to_storage(out.as_posix(), signal="f.TextFile", placement="filename")
    assert (out / "a.txt").read_text() == "hi"


def test_group_by_an_arm_path_groups_the_whole_union(test_session):
    chain = dc.read_values(
        v=[1, "a", 2, "b"], output={"v": int | str}, session=test_session
    )
    counts = [
        len(chain.group_by(n=func.count(), partition_by=key).to_records())
        for key in ("v", "v.str", C("v.str"))
    ]
    assert counts == [4, 4, 4]

    grouped = dc.read_values(
        id=[1, 2, 3],
        v=[_Foo(a=1), _Bar(x=2.0), _Bar(x=3.0)],
        output={"id": int, "v": _Foo | _Bar},
        session=test_session,
    ).group_by(n=func.count(), partition_by=C("v.a"))
    assert len(grouped.to_records()) == 3


def test_union_root_in_a_func_names_the_arms(test_session):
    chain = dc.read_values(
        id=[1], v=[1], output={"id": int, "v": int | str}, session=test_session
    )
    with pytest.raises(DataChainColumnError, match="no single column"):
        chain.group_by(t=func.sum("v"), partition_by="id").to_records()


def test_ambiguous_union_field_names_arms(test_session):
    chain = dc.read_values(
        pet=[_Cat(name="tom")], output={"pet": _Cat | _Dog}, session=test_session
    )
    msg = r"ambiguous across union arms: pet\._Cat\.name, pet\._Dog\.name"
    with pytest.raises(SignalResolvingError, match=msg):
        chain.filter(C("pet.name") == "tom")


def test_dotted_name_reads_a_model_field_and_double_underscore_writes_it(test_session):
    chain = dc.read_values(m=[_Foo(a=1)], session=test_session)
    assert chain.to_values("m.a") == [1]
    assert chain.select("m.a").to_values("m.a") == [1]
    assert chain.select_except("m.a").to_values("m.b") == [""]
    assert chain.filter(C("m__a") == 1).count() == 1
    assert chain.mutate(m__a=2).to_values("m.a") == [2]
    for op in (
        lambda: chain.select("m__a"),
        lambda: chain.to_values("m__a"),
        lambda: chain.select_except("m__a"),
    ):
        with pytest.raises(DataChainError):
            op()


def test_mutate_union_arms(test_session):
    chain = dc.read_values(
        id=[1, 2, 3],
        v=[1, "a", None],
        output={"id": int, "v": int | str | None},
        session=test_session,
    )
    assert chain.mutate(x=C("v.int")).schema["x"] == int | None
    updated = chain.mutate(
        v__int=C("v.int") + 4,
        v__str=func.string.replace("v.str", "a", "A"),
    )
    updated.save("u_mutate_arms")
    reloaded = dc.read_dataset("u_mutate_arms", session=test_session)
    assert reloaded.order_by("id").to_values("v") == [5, "A", None]
    assert reloaded.order_by("id").to_values("v.int") == [5, None, None]
    assert reloaded.filter(C("v.int") == 5).count() == 1


def test_mutate_optional_model_leaves_none_rows(test_session):
    class _WithTags(DataModel):
        b: str = ""
        tags: list[str] = Field(default_factory=list)

    chain = dc.read_values(
        id=[1, 2],
        foo=[_WithTags(b="old", tags=["x"]), None],
        new_tags=[["y"], ["z"]],
        output={"id": int, "foo": _WithTags | None, "new_tags": list[str]},
        session=test_session,
    ).mutate(foo__b="new", foo__tags=C("new_tags"))
    chain.save("u_mutate_opt_model")
    reloaded = dc.read_dataset("u_mutate_opt_model", session=test_session)
    assert reloaded.order_by("id").to_values("foo") == [
        _WithTags(b="new", tags=["y"]),
        None,
    ]
    assert reloaded.filter(C("foo.b") == "new").count() == 1


def test_mutate_union_field_short_path(test_session):
    chain = dc.read_values(
        id=[1, 2],
        v=[_Foo(a=1), _Bar(x=2.0)],
        output={"id": int, "v": _Foo | _Bar},
        session=test_session,
    ).mutate(v__a=5)
    assert chain.order_by("id").to_values("v.a") == [5, None]
    assert chain.order_by("id").to_values("v") == [_Foo(a=5), _Bar(x=2.0)]
    assert chain.filter(C("v.a") == 5).count() == 1


def test_isnone_and_count_nested_union_short_path(test_session):
    chain = dc.read_values(
        id=[1, 2],
        holder=[_PetHolder(pet=_Cat(name="tom")), _Foo(a=1)],
        output={"id": int, "holder": _PetHolder | _Foo},
        session=test_session,
    )
    missing = chain.mutate(missing=func.isnone("holder.pet"))
    assert missing.order_by("id").to_values("missing") == [False, True]
    assert chain.group_by(n=func.count("holder.pet")).to_values("n") == [1]
    with pytest.raises(DataChainColumnError, match="multi-arm Union"):
        chain.filter(C("holder.pet") == 1)


def test_mutate_optional_model_expressions(test_session):
    class _Opt(DataModel):
        a: int = 0
        b: str = ""
        opt: int | None = None

    chain = dc.read_values(
        id=[1, 2],
        g=[1, 1],
        foo=[None, _Opt(a=10, b="old", opt=99)],
        other=[_Foo(a=20, b="other"), None],
        output={"id": int, "g": int, "foo": _Opt | None, "other": _Foo | None},
        session=test_session,
    )
    chain.mutate(
        foo__a=C("foo.a") + 1,
        foo__b=func.string.replace("foo.b", "o", "O"),
    ).save("u_mutate_opt_expr")
    reloaded = dc.read_dataset("u_mutate_opt_expr", session=test_session)
    assert reloaded.order_by("id").to_values("foo") == [
        None,
        _Opt(a=11, b="Old", opt=99),
    ]

    assert chain.mutate(foo__opt=C("foo.a") + 1).order_by("id").to_values(
        "foo.opt"
    ) == [None, 11]
    assert chain.mutate(foo__opt=func.string.length("foo.b")).order_by("id").to_values(
        "foo.opt"
    ) == [None, 3]

    w = func.window(partition_by="g", order_by="id")
    win = chain.mutate(foo__opt=func.first("foo.a").over(w))
    win.save("u_mutate_opt_win")
    assert dc.read_dataset("u_mutate_opt_win", session=test_session).order_by(
        "id"
    ).to_values("foo") == [None, _Opt(a=10, b="old", opt=None)]

    plain = dc.read_values(
        id=[1],
        foo=[_Opt(a=10, b="old", opt=1)],
        output={"id": int, "foo": _Opt},
        session=test_session,
    )
    for bad in (
        lambda: chain.mutate(foo__a=C("other.a") + 1),
        lambda: chain.mutate(foo__a=C("other.a")),
        lambda: chain.mutate(foo__b=func.string.replace("other.b", "o", "O")),
        lambda: chain.mutate(foo__a=func.first("foo.a").over(w)),
        lambda: chain.mutate(foo__opt=5),
        lambda: plain.mutate(foo__opt=5),
    ):
        with pytest.raises(ValueError, match="Altering nested column type"):
            bad()


def test_mutate_rejects_overlapping_parent_and_field(test_session):
    class _Outer(DataModel):
        inner: _Foo | None = None

    chain = dc.read_values(
        id=[1, 2],
        v=[1, "x"],
        w=["y", 2],
        o=[_Outer(inner=_Foo(a=1)), _Outer()],
        u=[_Foo(a=1), _Bar(x=2.0)],
        output={
            "id": int,
            "v": int | str,
            "w": int | str,
            "o": _Outer,
            "u": _Foo | _Bar,
        },
        session=test_session,
    )
    for call in (
        lambda: chain.mutate(v=C("w"), v__int=5),
        lambda: chain.mutate(v__int=5, v=C("w")),
        lambda: chain.mutate(v=10, v__int=5),
        lambda: chain.mutate(x=C("v"), v__int=5),
        lambda: chain.mutate(o=10, o__inner__a=5),
    ):
        with pytest.raises(DataChainColumnError, match="chain two mutate"):
            call()
    with pytest.raises(DataChainColumnError, match="same column"):
        chain.mutate(u__a=1, u___Foo__a=2)
    assert chain.mutate(v=C("w")).mutate(v__int=5).order_by("id").to_values("v") == [
        "y",
        5,
    ]


def test_mutate_rejects_copying_model_or_union_out_of_tagged_parent(test_session):
    class _Outer(DataModel):
        inner: _Foo = Field(default_factory=_Foo)

    chain = dc.read_values(
        id=[1, 2],
        v=[_Foo(a=1), _Bar(x=2.0)],
        o=[_Outer(inner=_Foo(a=3)), None],
        h=[_Holder(id=1, payload=10), None],
        output={
            "id": int,
            "v": _Foo | _Bar,
            "o": _Outer | None,
            "h": _Holder | None,
        },
        session=test_session,
    )
    for call in (
        lambda: chain.mutate(f=C("v._Foo")),
        lambda: chain.mutate(f=C("o.inner")),
        lambda: chain.mutate(u=C("h.payload")),
    ):
        with pytest.raises(DataChainColumnError, match="copy its scalar fields"):
            call()

    plain = dc.read_values(
        id=[1],
        o=[_Outer(inner=_Foo(a=3))],
        output={"id": int, "o": _Outer},
        session=test_session,
    )
    assert plain.mutate(f=C("o.inner")).to_values("f") == [_Foo(a=3)]


def test_union_signal_with_trailing_underscore(test_session):
    chain = dc.read_values(
        id=[1, 2],
        file=[_Foo(a=1, b="f"), _Foo(a=2, b="f2")],
        file_=[_Foo(a=1, b="x"), _Bar(x=2.5)],
        a__b=[10, 20],
        output={"id": int, "file": _Foo, "file_": _Foo | _Bar, "a__b": int},
        session=test_session,
    )
    assert dict(chain.select("file").schema) == {"file": _Foo}
    assert chain.filter(C("file_.a") == 1).to_values("id") == [1]
    assert chain.mutate(file___a=9).order_by("id").to_values("file_") == [
        _Foo(a=9, b="x"),
        _Bar(x=2.5),
    ]
    assert chain.mutate(a__b=C("a__b") + 1).order_by("id").to_values("a__b") == [11, 21]
    roundtrip = dc.read_records(
        chain.select("id", "file_").order_by("id").to_records(),
        schema={"id": int, "file_": _Foo | _Bar},
        session=test_session,
    )
    assert roundtrip.order_by("id").to_values("file_") == [
        _Foo(a=1, b="x"),
        _Bar(x=2.5),
    ]


def test_dotted_top_level_signals_with_unions(test_session):
    scalar = dc.read_values(id=[1], session=test_session).map(
        lambda id: 10, output={"a.b": int}
    )
    assert scalar.mutate(x=C("a.b")).to_values("x") == [10]

    union = dc.read_values(id=[1, 2], session=test_session).map(
        lambda id: 1 if id == 1 else "s", output={"a.u": int | str}
    )
    with pytest.raises(DataChainError, match="atomic"):
        union.select_except("a.u.int")
    assert union.distinct("a.u.int").count() == 2


def test_group_by_nested_optional_model_keeps_outer_tag(test_session):
    class _Inner(DataModel):
        x: int = 0

    class _Outer(DataModel):
        inner: _Inner | None = None
        y: int = 0

    chain = dc.read_values(
        id=[1, 2, 3],
        o=[_Outer(inner=_Inner(x=1), y=10), _Outer(inner=None, y=20), None],
        output={"id": int, "o": _Outer | None},
        session=test_session,
    )
    for key in ("o.inner", "o.inner.x"):
        grouped = chain.group_by(cnt=func.count(), partition_by=key)
        assert sorted(grouped.to_values("cnt")) == [1, 1, 1]


def test_union_cannot_be_a_diff_key(test_session):
    def chain():
        return dc.read_values(
            id=[1, 2],
            v=[1, "a"],
            output={"id": int, "v": int | str},
            session=test_session,
        )

    left, right = chain(), chain()
    for key in ("v", "v.int"):
        with pytest.raises(DataChainColumnError, match="cannot be a diff"):
            left.diff(right, on=key)

    assert left.diff(right, on="id").to_list("id") == []


def test_subtract_on_a_union_key(test_session):
    left = dc.read_values(
        id=[1, 2, 3],
        v=[1, "a", 2],
        output={"id": int, "v": int | str},
        session=test_session,
    )
    right = dc.read_values(
        id=[9, 8],
        v=[1, "a"],
        output={"id": int, "v": int | str},
        session=test_session,
    )
    assert sorted(left.subtract(right, on=["v"]).to_values("id")) == [3]
    assert sorted(left.subtract(right, on=["v.int"]).to_values("id")) == [3]

    plain = dc.read_values(
        id=[1], w=[1], output={"id": int, "w": int}, session=test_session
    )
    with pytest.raises(DataChainParamsError, match="same shape on both sides"):
        left.subtract(plain, on=["v"], right_on=["w"])


def test_signal_colliding_with_a_union_column_rejected(test_session):
    with pytest.raises(DataChainColumnError, match="same export column"):
        dc.read_records(
            [{"value": 1, "value__int": 99}],
            schema={"value": int | str, "value__int": int},
            session=test_session,
        )


def test_return_annotation_gets_the_same_type_check(test_session):
    def f(id) -> list[_Cat | _Dog]:
        return [_Cat(name="c")]

    chain = dc.read_values(id=[1], session=test_session)
    with pytest.raises(DataChainParamsError, match="is not supported"):
        chain.map(x=f)
    with pytest.raises(DataChainParamsError, match="is not supported"):
        chain.map(x=f, output=list[_Cat | _Dog])


def test_group_by_union_with_model_arms(test_session):
    chain = dc.read_values(
        v=[_Cat(name="c"), _Dog(name="d")],
        output={"v": _Cat | _Dog},
        session=test_session,
    )
    rows = chain.group_by(n=func.count(), partition_by="v").to_records()
    got = {(r["v___Cat__name"], r["v___Dog__name"]): r["n"] for r in rows}
    assert got == {("c", None): 1, (None, "d"): 1}


def test_chained_union_with_an_optional_side(test_session):
    a = dc.read_values(v=[_Cat(name="x")], output={"v": _Cat}, session=test_session)
    b = dc.read_values(v=[_Cat(name="y")], output={"v": _Cat}, session=test_session)
    c = dc.read_values(v=[None], output={"v": _Cat | None}, session=test_session)

    chained = a.union(b).union(c)
    names = [v.name if v is not None else None for v in chained.to_values("v")]
    assert sorted(names, key=lambda n: (n is None, n)) == ["x", "y", None]
    assert chained.signals_schema.values["v"] == _Cat | None


def test_union_with_missing_signal_names_the_signal(test_session):
    from datachain.query.dataset import UnionSchemaMismatchError

    left = dc.read_values(
        id=[1],
        value=["a"],
        output={"id": int, "value": str | int},
        session=test_session,
    )
    right = dc.read_values(
        id=[2], other=["z"], output={"id": int, "other": str}, session=test_session
    )
    with pytest.raises(UnionSchemaMismatchError) as exc:
        left.union(right).count()
    msg = str(exc.value)
    assert "value" in msg and "_0" not in msg and "_1" not in msg


def test_to_database_readable_arm_columns(test_session):
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(":memory:")) as conn:
        dc.read_values(
            id=[1, 2, 3],
            value=["a", 1, "b"],
            output={"id": int, "value": str | int},
            session=test_session,
        ).to_database("t", conn)
        cols = [d[0] for d in conn.execute("SELECT * FROM t").description]
        assert {"value__int", "value__str"} <= set(cols)
        assert not any("_0" in c or "_1" in c or "_type_tag" in c for c in cols)


def test_union_optional_nested_in_model_roundtrip(test_session):
    class H(DataModel):
        v: str | int | None = None

    items = [H(v="a"), H(v=5), H(v=None)]
    dc.read_values(
        id=[1, 2, 3],
        h=items,
        output={"id": int, "h": H},
        session=test_session,
    ).save("u_opt_nested")
    back = dc.read_dataset("u_opt_nested", session=test_session)
    assert [h.v for _, h in _ordered(back, "h")] == ["a", 5, None]


def test_union_schema_canonical_order_both_spellings(test_session):
    a = dc.read_values(
        id=[1, 2],
        value=["x", 1],
        output={"id": int, "value": Union[str, int]},  # noqa: UP007
        session=test_session,
    )
    b = dc.read_values(
        id=[1, 2],
        value=["x", 1],
        output={"id": int, "value": Union[int, str]},  # noqa: UP007
        session=test_session,
    )
    assert a.signals_schema.db_signals() == b.signals_schema.db_signals()
    assert _ordered(a, "value") == _ordered(b, "value") == [(1, "x"), (2, 1)]


class _Animal(DataModel):
    legs: int = 0


class _Zebra(_Animal):
    stripes: int = 0


class _BabyZebra(_Zebra):
    age: int = 0


def test_union_model_subclass_arm_preserves_fields(test_session):
    dc.read_values(
        id=[1, 2],
        item=[_Animal(legs=4), _Zebra(legs=4, stripes=20)],
        output={"id": int, "item": _Animal | _Zebra},
        session=test_session,
    ).save("u_subclass")
    back = _ordered(dc.read_dataset("u_subclass", session=test_session), "item")
    assert [type(it).__name__ for _, it in back] == ["_Animal", "_Zebra"]
    assert back[1][1].stripes == 20


def test_union_subclass_of_arm_uses_narrowest_arm(test_session):
    dc.read_values(
        id=[1],
        item=[_BabyZebra(legs=4, stripes=9, age=2)],
        output={"id": int, "item": _Animal | _Zebra},
        session=test_session,
    ).save("u_deep_subclass")
    back = _ordered(dc.read_dataset("u_deep_subclass", session=test_session), "item")
    assert [type(it).__name__ for _, it in back] == ["_Zebra"]
    assert back[0][1].stripes == 9


def test_list_of_union_roundtrip(test_session):
    dc.read_values(
        id=[1, 2],
        xs=[["a", 1, "b"], [2, "c"]],
        output={"id": int, "xs": list[str | int]},
        session=test_session,
    ).save("u_list")
    back = _ordered(dc.read_dataset("u_list", session=test_session), "xs")
    assert [xs for _, xs in back] == [["a", 1, "b"], [2, "c"]]


def test_merge_on_union_signal_errors(test_session):
    from datachain.lib.utils import DataChainColumnError

    left = dc.read_values(
        id=[1, 2],
        value=["a", 1],
        output={"id": int, "value": str | int},
        session=test_session,
    )
    right = dc.read_values(
        rid=[9],
        rvalue=["a"],
        output={"rid": int, "rvalue": str | int},
        session=test_session,
    )
    with pytest.raises(DataChainColumnError, match="Union signal"):
        left.merge(right, on="value", right_on="rvalue").save("u_merge")


def test_union_indistinguishable_arms_rejected(test_session):
    from datachain.lib.utils import DataChainParamsError

    def _make(module):
        ns = {"__module__": module, "__annotations__": {"x": int}, "x": 0}
        return type("Thing", (DataModel,), ns)

    model_a, model_b = _make("pkg_a"), _make("pkg_b")
    with pytest.raises(DataChainParamsError, match="indistinguishable arms"):
        dc.read_values(
            id=[1],
            v=[model_a(x=1)],
            output={"id": int, "v": model_a | model_b},
            session=test_session,
        ).save("u_dup")


def test_union_numpy_scalar_matches_numeric_arm(test_session):
    import numpy as np

    chain = dc.read_values(x=[1, 2], session=test_session)
    ints = chain.map(r=lambda x: np.int64(x * 10), output={"r": float | int}).to_values(
        "r"
    )
    assert sorted((v, type(v).__name__) for v in ints) == [(10, "int"), (20, "int")]
    floats = chain.map(
        r=lambda x: np.float32(x) / 2, output={"r": str | float}
    ).to_values("r")
    assert sorted(floats) == [0.5, 1.0]


def test_union_no_arm_value_raises_multi_output(test_session):
    with pytest.raises(DataChainParamsError, match="does not match any arm"):
        dc.read_values(
            id=[1],
            v=[{"k": 1}],
            output={"id": int, "v": float | str},
            session=test_session,
        ).save("u_noarm")


def test_union_takes_what_the_arm_alone_takes(test_session):
    # a plain float column takes an int, so a float arm does too
    chain = dc.read_values(
        id=[1], v=[5], output={"id": int, "v": float | str}, session=test_session
    )
    assert chain.to_values("v") == [5.0]

    # an exact arm still wins, so an int stays an int next to a float arm
    both = dc.read_values(
        id=[1, 2],
        v=[5, 1.5],
        output={"id": int, "v": int | float},
        session=test_session,
    )
    assert [type(v).__name__ for v in both.order_by("id").to_values("v")] == [
        "int",
        "float",
    ]


def test_union_wrong_model_raises_multi_output(test_session):
    # fields deliberately line up with the union's columns
    class _Wrong(DataModel):
        tag: str = ""
        bar_x: float | None = None
        foo_a: int = 0
        foo_b: str = ""

    with pytest.raises(DataChainParamsError, match="does not match any arm"):
        dc.read_values(id=[1], session=test_session).map(
            lambda id: (id, _Wrong(tag="_Foo", foo_a=7, foo_b="z")),
            output={"id2": int, "v": _Foo | _Bar},
        ).save("u_wrong_model")


def test_union_none_value_raises_non_nullable(test_session):
    with pytest.raises(DataChainParamsError, match="does not match any arm"):
        dc.read_values(
            id=[1],
            v=[None],
            output={"id": int, "v": float | str},
            session=test_session,
        ).save("u_none_noarm")


def test_column_multi_arm_union_message(test_session):
    from datachain.lib.utils import DataChainColumnError

    chain = dc.read_values(
        id=[1],
        value=["x"],
        output={"id": int, "value": str | int},
        session=test_session,
    )
    with pytest.raises(DataChainColumnError, match="multi-arm Union"):
        chain.c("value")


def test_column_optional_model_message(test_session):
    from datachain.lib.utils import DataChainColumnError

    chain = dc.read_values(
        id=[1],
        addr=[_Foo(a=1, b="z")],
        output={"id": int, "addr": _Foo | None},
        session=test_session,
    )
    with pytest.raises(DataChainColumnError, match="Optional model"):
        chain.c("addr")


def test_window_over_readable_arm_path(test_session):
    chain = dc.read_values(
        id=[1, 2, 3, 4, 5],
        value=[5, "x", 5, "y", 2],
        output={"id": int, "value": str | int},
        session=test_session,
    )

    def row_numbers(arm_path):
        w = func.window(partition_by=arm_path, order_by="id")
        return chain.mutate(rn=func.row_number().over(w)).order_by("id").to_values("rn")

    # readable arm path and its DB-name form resolve to the same slot
    assert row_numbers("value.int") == row_numbers("value__int")


def test_union_arm_name_collision_errors(test_session):
    with pytest.raises(DataChainColumnError, match="same export column"):
        dc.read_values(
            id=[1, 2],
            value=["a", 1],
            value__int=[100, 200],
            output={"id": int, "value": str | int, "value__int": int},
            session=test_session,
        )


def test_union_udf_parent_and_child_overlap(test_session):
    def describe(number, value):
        return f"{number}:{value}"

    chain = dc.read_values(
        id=[1, 2],
        value=[1, "a"],
        output={"id": int, "value": int | str},
        session=test_session,
    )
    assert _ordered(
        chain.map(result=describe, params=["value.int", "value"], output=str),
        "result",
    ) == [(1, "1:1"), (2, "None:a")]
