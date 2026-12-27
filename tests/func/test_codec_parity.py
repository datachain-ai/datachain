import math
from datetime import UTC, datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pytest
import sqlalchemy as sa
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    SerializeAsAny,
    computed_field,
    field_serializer,
)

import datachain as dc
from datachain.data_storage.codec import (
    RowCodec,
    TypeCodec,
    decode_bool,
    decode_json,
    decode_list,
    encode_json,
    value_codec,
)
from datachain.data_storage.duckdb import DuckDBWarehouse
from datachain.lib.udf import JsonSerializationError, UdfError
from datachain.lib.utils import DataChainParamsError
from datachain.sql.types import JSON, Array, DateTime, Float, SQLType

DT_0 = datetime(2024, 1, 2, 3, 4, 5, 123456, tzinfo=UTC)
DT_1 = datetime(2024, 2, 3, 4, 5, 6, 654321, tzinfo=UTC)
DT_2 = datetime(2024, 3, 4, 5, 6, 7, tzinfo=UTC)

WRITERS = ["read_records", "read_values", "map"]


def _collection_chain(test_session, writer: str, annotation: Any, values: list[Any]):
    row_ids = list(range(len(values)))
    if writer == "read_records":
        return dc.read_records(
            [
                {"row_id": row_id, "value": value}
                for row_id, value in zip(row_ids, values, strict=True)
            ],
            schema={"row_id": int, "value": annotation},
            session=test_session,
        )
    if writer == "read_values":
        return dc.read_values(
            row_id=row_ids,
            value=values,
            output={"row_id": int, "value": annotation},
            session=test_session,
        )
    by_id = dict(zip(row_ids, values, strict=True))

    def emit(row_id: int):
        return by_id[row_id]

    return dc.read_values(row_id=row_ids, session=test_session).map(
        value=emit, output=annotation
    )


def _save_and_reload(chain, test_session, prefix: str):
    name = f"{prefix}_{uuid4().hex}"
    chain.save(name)
    return dc.read_dataset(name, session=test_session)


@pytest.mark.parametrize(
    ("annotation", "values"),
    [
        pytest.param(
            list[int],
            [[], [1], [1, 2]],
            id="int",
        ),
        pytest.param(
            list[float],
            [[], [1.25], [1.25, 2.5]],
            id="float",
        ),
        pytest.param(
            list[dict | None],
            [[], [None], [None, {"a": 1}], [{"a": 1}, None]],
            id="nullable-dict",
        ),
    ],
)
@pytest.mark.parametrize("writer", WRITERS)
def test_array_write_path_parity(test_session, writer, annotation, values):
    chain = _collection_chain(test_session, writer, annotation, values)
    assert chain.order_by("row_id").to_values("value") == values
    reloaded = _save_and_reload(chain, test_session, f"codec_array_{writer}")
    assert reloaded.order_by("row_id").to_values("value") == values


@pytest.mark.parametrize("writer", WRITERS)
def test_nested_datetime_round_trip(writer, test_session):
    values = [
        [[DT_0, DT_1], [DT_2]],
        [[DT_2]],
        [],
    ]
    chain = _collection_chain(test_session, writer, list[list[datetime]], values)
    reloaded = _save_and_reload(chain, test_session, f"codec_datetime_{writer}")

    actual = reloaded.order_by("row_id").to_values("value")
    assert actual == values
    assert isinstance(actual[0][0][0], datetime)
    assert isinstance(actual[1][0][0], datetime)


@pytest.mark.parametrize("writer", WRITERS)
def test_optional_json_array_distinguishes_none_from_empty(writer, test_session):
    values = [[None], [{}], [{"a": 1}]]
    chain = _collection_chain(test_session, writer, list[dict | None], values)
    reloaded = _save_and_reload(chain, test_session, f"codec_optional_{writer}")

    assert reloaded.order_by("row_id").to_values("value") == values


@pytest.mark.parametrize(
    ("annotation", "value"),
    [
        pytest.param(list[int], [1, 2, 3], id="int-list"),
        pytest.param(
            list[list[datetime]],
            [[DT_0, DT_1], [DT_2]],
            id="nested-datetime",
        ),
    ],
)
def test_read_values_single_signal_preserves_collection_as_one_value(
    annotation, value, test_session
):
    """A list value is one output, not a multi-output row wrapper."""
    chain = dc.read_values(
        value=[value], output={"value": annotation}, session=test_session
    )
    assert chain.to_values("value") == [value]

    reloaded = _save_and_reload(chain, test_session, "codec_single_signal")
    assert reloaded.to_values("value") == [value]


class _DatedModel(dc.DataModel):
    when: datetime


class _DictModel(dc.DataModel):
    d: dict


class _EmptyMarker(dc.DataModel):
    pass


def test_mixed_numeric_array_and_dict_keys_in_array(test_session):
    chain = _save_and_reload(
        dc.read_records(
            [{"v": [1.5, 2], "d": [{b"a": "bytes", (1, "x"): "tuple"}]}],
            schema={"v": list[float], "d": list[dict]},
            session=test_session,
        ),
        test_session,
        "codec_mixed_array",
    )
    assert chain.filter(dc.C("v") == [1.5, 2]).count() == 1
    assert chain.to_values("d") == [[{"a": "bytes", "(1, 'x')": "tuple"}]]


def test_leading_none_model_list_round_trip_and_key_collision(test_session):
    values = [None, _DatedModel(when=DT_0)]
    chain = _save_and_reload(
        dc.read_values(
            v=[values], output={"v": list[_DatedModel]}, session=test_session
        ),
        test_session,
        "codec_leading_none_model",
    )
    assert chain.to_values("v") == [values]

    with pytest.raises(UdfError, match="would be lost"):
        dc.read_records(
            [{"v": [None, _DictModel(d={"1": "first", 1: "second"})]}],
            schema={"v": list[_DictModel]},
            session=test_session,
        ).save("codec_leading_none_collision")


def test_mutable_and_nan_defaults_do_not_alias_across_rows():
    rc = RowCodec(
        [
            TypeCodec(frozenset(), lambda x: x, []),
            TypeCodec(frozenset(), lambda x: x, {}),
            TypeCodec(frozenset(), lambda x: x, float("nan")),
        ]
    )
    r1, r2 = rc.decode_rows([(None, None, None), (None, None, None)])
    r1[0].append(1)
    r1[1]["k"] = 2
    assert r2[0] == []
    assert r2[1] == {}
    assert math.isnan(r1[2]) and math.isnan(r2[2])

    cols = rc.decode_columns([[None, None], [None, None], [None, None]])
    cols[0][0].append(1)
    cols[1][0]["k"] = 2
    assert cols[0][1] == []
    assert cols[1][1] == {}
    assert math.isnan(cols[2][0]) and math.isnan(cols[2][1])

    assert decode_list(float, np.array([1, 2])) == [1.0, 2.0]
    for t in (JSON(), Float(), Array(Float())):
        assert isinstance(t.impl, sa.types.TypeEngine)


def test_empty_marker_columnar_chunks_keep_shape(test_session):
    chain = dc.read_records(
        [{"v": _EmptyMarker()}],
        schema={"v": _EmptyMarker | None},
        session=test_session,
    )
    names, chunks = chain.to_columnar_data_with_names(1, include_sentinels=False)
    assert names == []
    assert list(chunks) == [[]]
    batch0 = pa.record_batch({"x": [1, 2]}).select([])
    assert RowCodec([]).encode_arrow(batch0) == [(), ()]


def test_model_dict_key_check_edge_cases():
    assert decode_json(encode_json(RootModel[str]("hello"))) == "hello"
    assert decode_json(encode_json(RootModel[str]("123"))) == "123"
    assert decode_json(encode_json(np.str_('{"a": 1}'))) == {"a": 1}
    assert decode_bool(np.int64(0)) is False
    assert decode_bool(np.int64(1)) is True

    class WithExcluded(BaseModel):
        visible: int = 1
        hidden: dict = Field(default_factory=lambda: {1: "a", "1": "b"}, exclude=True)
        cond_hidden: dict = Field(
            default_factory=lambda: {1: "a", "1": "b"}, exclude_if=lambda _: True
        )

    assert decode_json(encode_json(WithExcluded())) == {"visible": 1}

    class WithUnlessNone(BaseModel):
        value: dict

        @field_serializer("value", when_used="unless-none")
        def serialize_value(self, v):
            return list(v.values())

    assert decode_json(encode_json(WithUnlessNone(value={1: "a", "1": "b"}))) == {
        "value": ["a", "b"]
    }

    class WithNumpyKey(BaseModel):
        value: dict

    assert decode_json(encode_json(WithNumpyKey(value={np.int64(2): "a"}))) == {
        "value": {"2": "a"}
    }

    class Parent(BaseModel):
        x: int = 1

    class Child(Parent):
        bad: dict = Field(default_factory=lambda: {1: "a", "1": "b"})

    class Holder(BaseModel):
        p: Parent
        opt: Parent | None = None
        items: list[Parent] = []
        pair: tuple[Child, Parent] | None = None

    assert decode_json(
        encode_json(
            Holder(
                p=Child(),
                opt=Child(),
                items=[Child()],
                pair=(Child(bad={}), Child()),
            )
        )
    ) == {
        "p": {"x": 1},
        "opt": {"x": 1},
        "items": [{"x": 1}],
        "pair": [{"x": 1, "bad": {}}, {"x": 1}],
    }

    class AnyHolder(BaseModel):
        p: SerializeAsAny[Parent]

    with pytest.raises(JsonSerializationError, match="would be lost"):
        encode_json(AnyHolder(p=Child()))

    class WithExtra(BaseModel):
        model_config = ConfigDict(extra="allow")

    with pytest.raises(JsonSerializationError, match="would be lost"):
        encode_json(WithExtra(d={1: "a", "1": "b"}))

    class WithJsonFilter(BaseModel):
        value: dict

        @field_serializer("value", when_used="json")
        def drop_none(self, v):
            return {k: val for k, val in v.items() if val is not None}

    assert decode_json(encode_json(WithJsonFilter(value={"a": 1, "b": None}))) == {
        "value": {"a": 1}
    }

    ch_json_array = value_codec(Array(JSON()), [], json_array_text=True)
    assert ch_json_array.encode([{b"a": "bytes", (1, "x"): "tuple"}]) == [
        '{"a":"bytes","(1, \'x\')":"tuple"}'
    ]

    with DuckDBWarehouse(in_memory=True) as wh:
        rc = wh.row_codec([SQLType.as_nullable(DateTime())])
        early = datetime(1, 1, 1, 0, 0, tzinfo=timezone(timedelta(hours=1)))
        batch = pa.record_batch({"dt": [early, None]})
        encoded = rc.encode_arrow(batch)
        assert encoded.column(0).to_pylist() == [rc.encode((early,))[0], None]


class _Base(dc.DataModel):
    x: int


class _Derived(_Base):
    y: int


@pytest.mark.parametrize("value", (3, _Base(x=3)))
def test_udf_returning_another_type_than_its_model_output_names_both(
    test_session, value
):
    chain = dc.read_values(k=[1], session=test_session)
    with pytest.raises(UdfError, match=r"'out'.*Expected _Derived, got"):
        chain.map(out=lambda k: value, output=_Derived).to_list()


def test_read_values_rejects_items_of_another_model(test_session):
    for items in ([_Base(x=1), _Derived(x=2, y=3)], [_Derived(x=2, y=3), _Base(x=1)]):
        with pytest.raises(DataChainParamsError, match="Expected model value of type"):
            dc.read_values(item=items, session=test_session).to_list()


def test_read_values_cuts_subclass_to_the_declared_model(test_session):
    chain = dc.read_values(
        item=[_Base(x=1), _Derived(x=2, y=3)],
        output={"item": _Base},
        session=test_session,
    )
    assert sorted(chain.to_values("item.x")) == [1, 2]


def test_read_records_rejects_unknown_keys(test_session):
    with pytest.raises(DataChainParamsError, match="Unexpected keys in record: typo"):
        dc.read_records([{"x": 1, "typo": 2}], schema={"x": int}, session=test_session)

    class Pt(BaseModel):
        x: int

    with pytest.raises(UdfError, match=r"'pt'.*Expected Pt, got"):
        dc.read_values(k=[1], session=test_session).map(
            pt=lambda k: {"x": k}, output=Pt
        ).to_list()

    once = iter([7])

    class Payload(BaseModel):
        @computed_field
        @property
        def number(self) -> int:
            return next(once)

    payload = Payload()
    assert dc.read_values(x=[1], session=test_session).map(
        value=lambda x: payload, output=dict
    ).to_values("value") == [{"number": 7}]
