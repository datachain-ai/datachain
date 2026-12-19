from datetime import UTC, datetime, timedelta, timezone
from enum import Enum, StrEnum
from typing import Any, Literal

import pytest
from pydantic import Field

import datachain as dc
from datachain import C, File, func
from datachain.data_storage.warehouse import AbstractWarehouse
from datachain.lib.data_model import DataModel
from datachain.lib.signal_schema import SignalResolvingError, SignalSchema
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.dataset import UDFStep
from datachain.query.unnest import SQLUnnest, UnnestColumnSpec


@pytest.fixture
def unnest_session(test_session):
    warehouse = test_session.catalog.warehouse
    if type(warehouse).unnest_query is AbstractWarehouse.unnest_query:
        pytest.skip("unnest_query not implemented on this warehouse")
    return test_session


class SubMeta(DataModel):
    label: str


class Event(DataModel):
    step: int
    name: str
    score: float
    ok: bool = True
    meta: SubMeta | None = None


class TimedEvent(DataModel):
    ts: datetime
    ok: bool = True


class UnionFieldModel(DataModel):
    v: int | str


class Doc(DataModel):
    title: str
    tags: list[str]


class _Color(StrEnum):
    RED = "red"
    BLUE = "blue"


class _Kind(Enum):
    A = "a"
    B = "b"


class _EnumItem(DataModel):
    color: _Color
    kind: _Kind = _Kind.A
    opt_color: _Color | None = None


class _BytesItem(DataModel):
    b: bytes = b""
    opt_b: bytes | None = None


class _TupleAndLiteralModel(DataModel):
    ints: tuple[int, ...] = ()
    strs: tuple[str, ...] = ()
    floats: tuple[float, ...] = ()
    bools: tuple[bool, ...] = ()
    opt_ints: tuple[int | None, ...] = ()
    opt_strs: tuple[str | None, ...] = ()
    times: tuple[datetime, ...] = ()
    colors: tuple[_Color, ...] = ()
    nested_tuples: list[tuple[int, ...]] = Field(default_factory=list)
    lit: list[Literal["a", "b"]] = Field(default_factory=list)
    lit_union: list[Literal["a"] | Literal["b"]] = Field(  # noqa: PYI030
        default_factory=list
    )
    lit_union_opt: list[Literal["a"] | Literal["b"] | None] = Field(  # noqa: PYI030
        default_factory=list
    )


def test_unnest_primitive_types_and_output(unnest_session):
    c_prim = dc.read_values(
        id=[1, 2],
        tags=[["a", "b"], ["c"]],
        nums=[[10, 20], [30]],
        vals=[[1.5, 2.25], [3.0]],
        flags=[[True, False], [True]],
        objs=[[{"k": 1}], [{"k": 2}]],
        mat=[[[1, 2]], [[3, 4]]],
        session=unnest_session,
    )
    assert c_prim.unnest("tags").schema["tags"] is str
    assert sorted(c_prim.unnest("tags").to_list("id", "tags")) == [
        (1, "a"),
        (1, "b"),
        (2, "c"),
    ]
    cases: list[tuple[str, str | None, str | None, Any, list[Any]]] = [
        ("tags", "tag", None, str, [(1, "a"), (1, "b"), (2, "c")]),
        ("nums", "n", "idx", int, [(1, 10, 0), (1, 20, 1), (2, 30, 0)]),
        ("vals", "v", None, float, [(1, 1.5), (1, 2.25), (2, 3.0)]),
        ("flags", None, "i", bool, [(1, True, 0), (1, False, 1), (2, True, 0)]),
        ("objs", None, "i", dict, [(1, {"k": 1}, 0), (2, {"k": 2}, 0)]),
        ("mat", None, "i", list[int], [(1, [1, 2], 0), (2, [3, 4], 0)]),
    ]
    for col, out, idx, typ, exp in cases:
        u = c_prim.unnest(col, output=out, index=idx)
        out_name = out or col
        assert u.schema[out_name] == typ
        cols = ("id", out_name, idx) if idx else ("id", out_name)
        assert u.order_by("id", idx or out_name).to_list(*cols) == exp


def test_unnest_keep_empty_and_none_values(unnest_session):
    chain = dc.read_values(
        id=[1, 2, 3, 4],
        tags=[["a", "b"], [], None, ["c"]],
        output={"id": int, "tags": list[str] | None},
        session=unnest_session,
    )
    dropped = chain.unnest("tags", output="tag", index="idx", keep_empty=False)
    assert dropped.schema == {"id": int, "tag": str, "idx": int}
    assert dropped.order_by("id", "idx").to_list() == [
        (1, "a", 0),
        (1, "b", 1),
        (4, "c", 0),
    ]

    kept = chain.unnest("tags", output="tag", index="idx", keep_empty=True)
    assert kept.schema == {"id": int, "tag": str | None, "idx": int | None}
    assert kept.order_by("id", "idx").to_list() == [
        (1, "a", 0),
        (1, "b", 1),
        (2, None, None),
        (3, None, None),
        (4, "c", 0),
    ]

    opt_elems = dc.read_values(
        id=[1],
        nums=[[10, None, 30]],
        output={"id": int, "nums": list[int | None]},
        session=unnest_session,
    ).unnest("nums", output="n", index="i")
    assert opt_elems.schema == {"id": int, "n": int | None, "i": int}
    assert opt_elems.order_by("i").to_list() == [(1, 10, 0), (1, None, 1), (1, 30, 2)]


def test_unnest_list_of_datamodel(unnest_session):
    ev0 = Event(step=0, name="start", score=0.5, ok=True, meta=SubMeta(label="s"))
    ev1 = Event(step=1, name="end", score=1.5, ok=False, meta=None)
    chain = dc.read_values(
        run_id=[1, 2], events=[[ev0, ev1], []], session=unnest_session
    )
    res = chain.unnest("events", output="ev", index="idx")
    assert res.schema == {"run_id": int, "ev": Event, "idx": int}
    assert res.order_by("run_id", "idx").to_list() == [(1, ev0, 0), (1, ev1, 1)]
    assert res.filter(C("ev.score") > 1.0).to_list("run_id", "ev.name", "ev.ok") == [
        (1, "end", False)
    ]

    kept = chain.unnest("events", output="ev", index="idx", keep_empty=True)
    assert kept.order_by("run_id", "idx").to_list() == [
        (1, ev0, 0),
        (1, ev1, 1),
        (2, None, None),
    ]


def test_unnest_nested_and_delimiter_column_names(unnest_session):
    chain = dc.read_values(
        id=[1, 2],
        doc=[Doc(title="first", tags=["x", "y"]), Doc(title="second", tags=["z"])],
        session=unnest_session,
    )
    expected = [(1, "first", "x", 0), (1, "first", "y", 1), (2, "second", "z", 0)]
    res = chain.unnest("doc.tags", output="tag", index="idx")
    assert res.schema == {"id": int, "doc": Doc, "tag": str, "idx": int}
    assert (
        res.order_by("id", "idx").to_list("id", "doc.title", "tag", "idx") == expected
    )
    with pytest.raises(SignalResolvingError, match=r"did you mean 'doc\.tags'"):
        chain.unnest("doc__tags", output="tag", index="idx")

    # Top-level column containing __ is still treated as a top-level drop_source column.
    flat = dc.read_values(id=[1], my__tags=[["a", "b"]], session=unnest_session)
    flat_res = flat.unnest("my__tags", output="tag", index="idx")
    assert flat_res.schema == {"id": int, "tag": str, "idx": int}
    assert flat_res.order_by("idx").to_list() == [(1, "a", 0), (1, "b", 1)]


def test_unnest_chaining_and_downstream_ops(unnest_session, tmp_path):
    chain = dc.read_values(
        id=[1, 2, 3],
        tags=[["a", "b", "a"], ["b", "c"], ["a"]],
        session=unnest_session,
    )
    counts = (
        chain.unnest("tags", output="tag")
        .filter(C("tag") != "c")
        .group_by(cnt=func.count(), partition_by="tag")
        .order_by("tag")
    )
    assert counts.to_list("tag", "cnt") == [("a", 3), ("b", 2)]

    unnested = chain.unnest("tags", output="tag", index="idx")
    pq_path = tmp_path / "unnested.parquet"
    unnested.to_parquet(str(pq_path))
    reloaded = dc.read_parquet(str(pq_path), session=unnest_session)
    assert sorted(reloaded.to_list("id", "tag", "idx")) == sorted(
        unnested.to_list("id", "tag", "idx")
    )
    assert unnested.save("unnested_ds").count() == 6

    c2 = dc.read_values(id=[1], xs=[["a", "b"]], ys=[[10, 20]], session=unnest_session)
    assert c2.unnest("xs", output="x").unnest("ys", output="y").order_by(
        "x", "y"
    ).to_list() == [(1, "a", 10), (1, "a", 20), (1, "b", 10), (1, "b", 20)]


def test_unnest_is_pure_sql(test_session):
    chain = dc.read_values(id=[1], tags=[["a", "b"]], session=test_session).save(
        "sql_unnest_src"
    )
    unnested = chain.unnest("tags", output="tag", index="idx")
    unnest_steps = [s for s in unnested._query.steps if isinstance(s, SQLUnnest)]
    assert len(unnest_steps) == 1
    assert not any(isinstance(s, UDFStep) for s in unnested._query.steps)
    assert all(
        isinstance(spec, UnnestColumnSpec) and spec.field_path == ()
        for spec in unnest_steps[0].output_columns
    )
    assert unnest_steps[0].hash_inputs() == unnest_steps[0].hash_inputs()

    if test_session.catalog.warehouse.db.dialect.name == "sqlite":
        q = unnested._query.apply_steps().select()
        compiled = str(q.compile(dialect=test_session.catalog.warehouse.db.dialect))
        assert "json_each" in compiled.lower()


def test_unnest_datetime_sql_comparisons(unnest_session):
    t0 = datetime(2024, 1, 2, 3, 4, 5, 123456, tzinfo=UTC)
    t1 = datetime(2024, 1, 2, 3, 4, 7, 623456, tzinfo=UTC)
    t0_plus2 = datetime(
        2024, 1, 2, 5, 4, 5, 123456, tzinfo=timezone(timedelta(hours=2))
    )
    cutoff = datetime(2024, 1, 2, 23, 0, 0, tzinfo=UTC)

    chain = dc.read_values(
        id=[1, 2], native_t=[t0, t0], times=[[t0_plus2, t1], []], session=unnest_session
    )
    u = chain.unnest("times", output="t", index="idx")
    assert u.filter(C("t") == C("native_t")).to_list("id", "t", "idx") == [(1, t0, 0)]
    assert u.filter(C("t") < cutoff).order_by("idx").to_list("t") == [(t0,), (t1,)]
    assert u.save("unnested_dt_ds").filter(C("t") == C("native_t")).count() == 1
    assert chain.unnest("times", output="t", index="idx", keep_empty=True).order_by(
        "id", "idx"
    ).to_list("id", "t", "idx") == [(1, t0, 0), (1, t1, 1), (2, None, None)]

    m_t0 = datetime(2024, 1, 2, 3, 4, 5, 0, tzinfo=UTC)
    m_u = dc.read_values(
        id=[1],
        native_t=[m_t0],
        events=[[TimedEvent(ts=m_t0 + timedelta(seconds=d)) for d in (0, 10, 55)]],
        session=unnest_session,
    ).unnest("events", output="ev", index="idx")
    assert m_u.filter(C("ev.ts") == C("native_t")).to_list("id", "idx") == [(1, 0)]
    assert m_u.filter(C("ev.ts") < m_t0 + timedelta(seconds=25)).order_by(
        "idx"
    ).to_list("ev.ts") == [(m_t0,), (m_t0 + timedelta(seconds=10),)]


def test_unnest_errors(test_session):
    p, c, s = DataChainParamsError, DataChainColumnError, SignalResolvingError
    base = dc.read_values(
        id=[1],
        tags=[["a"]],
        name=["foo"],
        ev__step=[99],
        doc=[Doc(title="first", tags=["x"])],
        session=test_session,
    )
    base_cases: list[tuple[str, dict[str, Any], type[Exception], str | None]] = [
        ("id", {}, c, "list/sequence"),
        ("nonexistent", {}, s, None),
        ("doc.tags", {}, p, "output must be specified"),
        ("tags", {"output": "name"}, c, "already exists"),
        ("tags", {"output": "tag", "index": "tag"}, c, "conflicts with output"),
        ("tags", {"output": "tag", "index": "id"}, c, "already exists"),
        ("tags", {"output": "sys"}, c, "reserved for system"),
        ("tags", {"output": "tag", "index": "sys__id"}, c, "reserved for system"),
        ("tags", {"output": "bad__name"}, p, "Invalid output column"),
        ("tags", {"output": "tag", "index": "ev__step"}, p, "Invalid index"),
    ]
    for col, kwargs, exc, match in base_cases:
        with pytest.raises(exc, match=match):
            base.unnest(col, **kwargs)

    with pytest.raises(c, match="maps to the same export column"):
        dc.read_values(
            tags=[[SubMeta(label="a")]], ev__label=["x"], session=test_session
        ).unnest("tags", output="ev")
    with pytest.raises(c, match="multi-arm Union"):
        dc.read_values(
            id=[1],
            mixed=[[1, "a"]],
            output={"id": int, "mixed": list[int | str]},
            session=test_session,
        ).unnest("mixed")
    with pytest.raises(c, match="multi-arm Union field"):
        dc.read_values(
            id=[1], items=[[UnionFieldModel(v=1)]], session=test_session
        ).unnest("items")
    with pytest.raises(c, match="homogeneous sequence"):
        dc.read_values(id=[1], t=[["a"]], session=test_session)._evolve(
            signal_schema=SignalSchema({"id": int, "t": tuple[int, str]})
        ).unnest("t")


def test_unnest_file_and_enum(unnest_session):
    f1, f2 = File(path="a.txt"), File(path="b.txt")
    files = dc.read_values(id=[1], files=[[f1, f2]], session=unnest_session)
    file_rows = (
        files.unnest("files", output="f", index="idx")
        .order_by("idx")
        .to_list("id", "f", "idx")
    )
    assert [(rid, f.path, idx) for rid, f, idx in file_rows] == [
        (1, "a.txt", 0),
        (1, "b.txt", 1),
    ]
    assert all(isinstance(f, File) for _, f, _ in file_rows)

    it1, it2 = (
        _EnumItem(color=_Color.RED),
        _EnumItem(color=_Color.BLUE, kind=_Kind.B, opt_color=_Color.RED),
    )
    enums = dc.read_values(id=[1], items=[[it1, it2]], session=unnest_session)
    assert enums.unnest("items", output="it", index="idx").order_by("idx").to_list(
        "id", "it", "idx"
    ) == [(1, it1, 0), (1, it2, 1)]


def test_unnest_variadic_tuples_and_literals(unnest_session):
    t0 = datetime(2024, 1, 2, 3, 4, 5, 123456, tzinfo=UTC)
    t0_plus2 = datetime(
        2024, 1, 2, 5, 4, 5, 123456, tzinfo=timezone(timedelta(hours=2))
    )
    t1 = datetime(2024, 1, 2, 3, 4, 7, 623456, tzinfo=UTC)

    chain = dc.read_values(
        id=[1, 2],
        native_t=[t0, t0],
        m=[
            _TupleAndLiteralModel(
                ints=(1, 10, 2),
                strs=("a", "1", "true", "null"),
                floats=(1.5, 10.0, 2.25),
                bools=(True, False, True),
                opt_ints=(1, None, 3),
                opt_strs=("a", None, "b"),
                times=(t0_plus2, t1),
                colors=(_Color.RED, _Color.BLUE),
                nested_tuples=[(1, 2), (3,)],
                lit=["a", "b"],
                lit_union=["a", "b"],
                lit_union_opt=["a", None, "b"],
            ),
            _TupleAndLiteralModel(),
        ],
        session=unnest_session,
    )

    u_int = chain.unnest("m.ints", output="x", index="idx")
    assert u_int.schema["x"] is int
    int_rows = u_int.order_by("x").to_list("id", "x", "idx")
    assert int_rows == [(1, 1, 0), (1, 2, 2), (1, 10, 1)]
    assert all(type(v) is int for _, v, _ in int_rows)
    assert u_int.filter(C("x") == 1).to_list("x") == [(1,)]
    assert u_int.filter(C("x") > 2).to_list("x") == [(10,)]
    assert chain.unnest("m.ints", output="x", index="idx", keep_empty=True).order_by(
        "id", "idx"
    ).to_list("id", "x", "idx") == [
        (1, 1, 0),
        (1, 10, 1),
        (1, 2, 2),
        (2, None, None),
    ]

    u_str = chain.unnest("m.strs", output="s", index="idx")
    assert u_str.schema["s"] is str
    assert u_str.order_by("idx").to_list("id", "s", "idx") == [
        (1, "a", 0),
        (1, "1", 1),
        (1, "true", 2),
        (1, "null", 3),
    ]
    assert u_str.filter(C("s") == "a").to_list("s") == [("a",)]
    assert u_str.filter(C("s") == "1").to_list("s") == [("1",)]
    assert u_str.filter(C("s") == "null").to_list("s") == [("null",)]
    assert (
        u_str.select("id", "s")
        .save("unnested_tuple_str_ds")
        .filter(C("s") == "a")
        .count()
        == 1
    )

    u_float = chain.unnest("m.floats", output="f", index="idx")
    assert u_float.schema["f"] is float
    float_rows = u_float.order_by("f").to_list("id", "f", "idx")
    assert float_rows == [(1, 1.5, 0), (1, 2.25, 2), (1, 10.0, 1)]
    assert all(type(v) is float for _, v, _ in float_rows)
    assert u_float.filter(C("f") == 1.5).to_list("f") == [(1.5,)]
    assert u_float.filter(C("f") > 2.0).order_by("f").to_list("f") == [(2.25,), (10.0,)]

    u_bool = chain.unnest("m.bools", output="b", index="idx")
    assert u_bool.schema["b"] is bool
    bool_rows = u_bool.order_by("idx").to_list("id", "b", "idx")
    assert bool_rows == [(1, True, 0), (1, False, 1), (1, True, 2)]
    assert all(type(v) is bool for _, v, _ in bool_rows)
    assert u_bool.filter(C("b") == True).count() == 2  # noqa: E712
    assert u_bool.filter(C("b") == False).count() == 1  # noqa: E712

    u_opt_int = chain.unnest("m.opt_ints", output="oi", index="idx")
    assert u_opt_int.order_by("idx").to_list("oi", "idx") == [
        (1, 0),
        (None, 1),
        (3, 2),
    ]
    assert u_opt_int.filter(C("oi") == 3).count() == 1
    assert u_opt_int.filter(C("oi").is_(None)).count() == 1

    u_opt_str = chain.unnest("m.opt_strs", output="os", index="idx")
    assert u_opt_str.order_by("idx").to_list("os", "idx") == [
        ("a", 0),
        (None, 1),
        ("b", 2),
    ]
    assert u_opt_str.filter(C("os") == "a").count() == 1
    assert u_opt_str.filter(C("os").is_(None)).count() == 1

    u_dt = chain.unnest("m.times", output="t", index="idx")
    assert u_dt.filter(C("t") == C("native_t")).to_list("id", "t", "idx") == [
        (1, t0, 0)
    ]

    u_color = chain.unnest("m.colors", output="c", index="idx")
    assert u_color.order_by("idx").to_list("c", "idx") == [
        (_Color.RED, 0),
        (_Color.BLUE, 1),
    ]
    assert u_color.order_by("c").to_list("c") == [(_Color.BLUE,), (_Color.RED,)]

    u_nested = (
        chain.unnest("m.nested_tuples", output="tup", index="i")
        .unnest("tup", output="n", index="j")
        .order_by("i", "j")
    )
    assert u_nested.to_list("id", "n", "i", "j") == [
        (1, 1, 0, 0),
        (1, 2, 0, 1),
        (1, 3, 1, 0),
    ]
    assert u_nested.filter(C("n") == 2).to_list("n") == [(2,)]

    for col in ("m.lit", "m.lit_union"):
        u_lit = chain.unnest(col, output="v", index="idx")
        assert u_lit.order_by("idx").to_list("id", "v", "idx") == [
            (1, "a", 0),
            (1, "b", 1),
        ]
        assert u_lit.filter(C("v") == "a").to_list("v") == [("a",)]
        assert chain.unnest(col, output="v", index="idx", keep_empty=True).order_by(
            "id", "idx"
        ).to_list("id", "v", "idx") == [(1, "a", 0), (1, "b", 1), (2, None, None)]

    u_lit_opt = chain.unnest("m.lit_union_opt", output="v", index="idx")
    assert u_lit_opt.order_by("idx").to_list("v", "idx") == [
        ("a", 0),
        (None, 1),
        ("b", 2),
    ]
    assert u_lit_opt.filter(C("v") == "b").count() == 1
    assert u_lit_opt.filter(C("v").is_(None)).count() == 1


def test_unnest_model_bytes_sql_blob(unnest_session):
    chain = dc.read_values(
        id=[1, 2],
        xs=[[_BytesItem(b=b"\x00\x01ab", opt_b=b"123")], [_BytesItem(b=b"123")]],
        session=unnest_session,
    )
    u = chain.unnest("xs", output="x")
    assert [
        u.filter(expr).count()
        for expr in (
            C("x.b") == b"\x00\x01ab",
            C("x.b") == b"123",
            C("x.opt_b") == b"123",
            C("x.opt_b").is_(None),
        )
    ] == [1, 1, 1, 1]

    grouped = u.group_by(cnt=func.count(), partition_by="x.b").order_by("x.b")
    assert grouped.to_list("x.b", "cnt") == [(b"\x00\x01ab", 1), (b"123", 1)]

    native = dc.read_values(tag=["matched"], b=[b"\x00\x01ab"], session=unnest_session)
    assert (
        u.merge(native, on=C("x.b"), right_on=C("b"))
        .filter(C("tag") == "matched")
        .count()
        == 1
    )
    saved = u.save("unnested_bytes_ds")
    assert (
        saved.filter((C("x.b") == b"\x00\x01ab") & (C("x.opt_b") == b"123")).count()
        == 1
    )


def test_unnest_followed_by_udf(unnest_session):
    def double(xs: int) -> int:
        return xs * 2

    lst = dc.read_values(
        id=[1, 2, 3],
        xs=[[1, 2], [], [3]],
        output={"id": int, "xs": list[int]},
        session=unnest_session,
    )
    assert lst.unnest("xs").map(y=double).order_by("id", "xs").to_list(
        "id", "xs", "y"
    ) == [(1, 1, 2), (1, 2, 4), (3, 3, 6)]
    assert sorted(
        lst.unnest("xs").gen(y=lambda xs: iter([xs, xs]), output=int).to_values("y")
    ) == [1, 1, 2, 2, 3, 3]
    assert lst.unnest("xs").mutate(z=C("xs") + 10).map(y=double).order_by(
        "id", "xs"
    ).to_list("id", "xs", "z", "y") == [
        (1, 1, 11, 2),
        (1, 2, 12, 4),
        (3, 3, 13, 6),
    ]


def test_unnest_nested_keep_empty_indices_save(unnest_session):
    chain = dc.read_values(
        id=[1, 2, 3],
        mat=[[], [[]], [[0]]],
        output={"id": int, "mat": list[list[int]]},
        session=unnest_session,
    )
    saved = (
        chain.unnest("mat", output="row", index="i", keep_empty=True)
        .unnest("row", output="x", index="j", keep_empty=True)
        .save("unnested_nested_keep_empty_ds")
    )
    assert saved.order_by("id").to_list("id", "i", "j", "x") == [
        (1, None, None, None),
        (2, 0, None, None),
        (3, 0, 0, 0),
    ]
