import copy
import os
import typing
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Literal, cast

import pytest
from pydantic import create_model

import datachain as dc
from datachain import func
from datachain.error import SchemaDriftError
from datachain.lib.data_model import DataModel
from datachain.lib.dc.schema_widening import _same_type
from datachain.lib.file import File, ImageFile, VideoFile, VideoFragment
from datachain.lib.model_store import ModelStore
from datachain.lib.signal_schema import (
    SignalSchema,
    SignalSchemaError,
)
from datachain.query.dataset import UnionSchemaMismatchError
from datachain.sql.types import Array


@pytest.fixture
def fresh_model_store():
    saved = {k: v.copy() for k, v in ModelStore.store.items()}
    try:
        yield
    finally:
        ModelStore.store = saved


def _uid(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def _set_empty_type_tag(wh: Any, table_name: str, col_name: str, row_id: int) -> None:
    parquet_path = getattr(wh.db, "parquet_path_for_table", lambda _: None)(table_name)
    if parquet_path is not None and os.path.isfile(parquet_path):
        import pyarrow as pa
        import pyarrow.parquet as pq

        pt = pq.read_table(parquet_path)
        ids = pt.column("id").to_pylist()
        tags = [
            "" if r_id == row_id else v
            for r_id, v in zip(ids, pt.column(col_name).to_pylist(), strict=True)
        ]
        idx = pt.schema.get_field_index(col_name)
        pt = pt.set_column(idx, pt.schema.field(idx), pa.array(tags, type=pa.string()))
        pq.write_table(pt, parquet_path)
    else:
        import sqlalchemy as sa

        tbl = wh.get_table(table_name)
        wh.db.execute(sa.update(tbl).where(tbl.c.id == row_id).values(**{col_name: ""}))


def _m(model_name: str, /, _base: type[DataModel] = DataModel, **fields: Any) -> Any:
    return create_model(model_name, __base__=_base, **fields)


def _row(session: Any, row_id: int, col: str, val: Any, typ: Any):
    return cast("Any", dc.read_values)(
        id=[row_id], **{col: [val]}, output={"id": int, col: typ}, session=session
    )


def _video_frag(path: str, start: float = 0.0, end: float = 1.0) -> VideoFragment:
    return VideoFragment(
        video=VideoFile(source="file:///tmp", path=path, size=100),
        start=start,
        end=end,
    )


@pytest.mark.parametrize("swap", [False, True])
def test_union_widens_additive_top_level_optional_columns(test_session, swap):
    dt1 = datetime(2025, 1, 2, 3, 4, 5, tzinfo=UTC)
    frag = _video_frag("cam_wrist_3.mp4", 0.0, 2.5)
    extras: dict[str, tuple[Any, Any]] = {
        "score": (int | None, 10),
        "note": (str | None, "hi"),
        "ratio": (float | None, 0.5),
        "flag": (bool | None, True),
        "ts": (datetime | None, dt1),
        "tags": (list[int] | None, [1, 2]),
        "meta": (dict[str, int] | None, {"k": 1}),
        "wrist": (VideoFragment | None, frag),
        "new_schema": (str | None, "ns"),
        "self": (str | None, "me"),
    }
    left = dc.read_values(id=[1, 2], label=["a", "b"], session=test_session)
    right = cast("Any", dc.read_values)(
        id=[3, 4],
        label=["c", "d"],
        **{k: [v, None] for k, (_, v) in extras.items()},
        output={"id": int, "label": str, **{k: t for k, (t, _) in extras.items()}},
        session=test_session,
    )

    ds_name = _uid(f"widen_cols_{swap}")
    (right.union(left) if swap else left.union(right)).save(ds_name)

    empty_tags = Array.default_value(test_session.catalog.warehouse.db.dialect)
    loaded = dc.read_dataset(ds_name, session=test_session).order_by("id")
    for col in ("score", "ts", "tags", "meta", "wrist"):
        assert loaded.schema[col] == extras[col][0]
    none_tail = (None, None, None, None, None, empty_tags, None, None, None, None)
    assert loaded.to_list("id", "label", *extras) == [
        (1, "a", *none_tail),
        (2, "b", *none_tail),
        (3, "c", *(v for _, v in extras.values())),
        (4, "d", *none_tail),
    ]


def test_delta_widens_additive_top_level_optional_column(test_session):
    src, res = _uid("widen_delta_top_src"), _uid("widen_delta_top_res")
    dc.read_values(id=[1, 2], session=test_session).save(src)
    calls: list[int] = []

    dc.read_dataset(src, session=test_session, delta=True, delta_on="id").map(
        score=lambda id: (calls.append(id), id * 10)[1], output=int
    ).save(res)
    assert sorted(calls) == [1, 2]

    dc.read_values(id=[1, 2, 3], session=test_session).save(src)
    calls.clear()
    dc.read_dataset(src, session=test_session, delta=True, delta_on="id").map(
        lambda id: (calls.append(id), (id * 10, f"note-{id}"))[1],
        output={"score": int, "note": str | None},
    ).save(res)
    assert calls == [3]

    v1 = dc.read_dataset(res, version="1.0.0", session=test_session).order_by("id")
    assert "note" not in v1.schema
    assert v1.to_list("id", "score") == [(1, 10), (2, 20)]

    v2 = dc.read_dataset(res, version="1.0.1", session=test_session).order_by("id")
    assert v2.schema["note"] == str | None
    assert v2.to_list("id", "score", "note") == [
        (1, 10, None),
        (2, 20, None),
        (3, 30, "note-3"),
    ]


def test_delta_widens_nested_datamodel_same_base_name_in_same_process(
    test_session, fresh_model_store
):
    src, res = _uid("widen_lerobot_src"), _uid("widen_lerobot_res")
    base_fields = {
        "cam_top": (VideoFragment | None, None),
        "cam_front": (VideoFragment | None, None),
    }
    videos_v1 = _m("LeRobotVideos", **base_fields)
    dc.read_values(id=[1, 2], session=test_session).save(src)

    calls: list[int] = []

    def _run_delta(cls: Any, **extra_prefix: str) -> None:
        calls.clear()

        def _build(id: int) -> Any:
            calls.append(id)
            return cls(
                cam_top=_video_frag(f"top_{id}.mp4"),
                cam_front=_video_frag(f"front_{id}.mp4"),
                **{k: _video_frag(f"{p}_{id}.mp4") for k, p in extra_prefix.items()},
            )

        dc.read_dataset(src, session=test_session, delta=True, delta_on="id").map(
            videos=_build, output=cls
        ).save(res)

    _run_delta(videos_v1)
    assert sorted(calls) == [1, 2]

    videos_v2 = _m(
        "LeRobotVideos", **base_fields, cam_wrist=(VideoFragment | None, None)
    )
    dc.read_values(id=[1, 2, 3], session=test_session).save(src)
    _run_delta(videos_v2, cam_wrist="wrist")
    assert calls == [3]

    for clear_store in (False, True):
        if clear_store:
            ModelStore.store = {}
        ds_v1 = dc.read_dataset(res, version="1.0.0", session=test_session).order_by(
            "id"
        )
        assert set(ds_v1.schema["videos"].model_fields) == {"cam_top", "cam_front"}
        assert ds_v1.to_list("id", "videos")[0][1].cam_top.video.path == "top_1.mp4"

        ds_v2 = dc.read_dataset(res, version="1.0.1", session=test_session).order_by(
            "id"
        )
        assert set(ds_v2.schema["videos"].model_fields) == set(videos_v2.model_fields)
        v2_rows = ds_v2.to_list("id", "videos")
        assert (v2_rows[0][1].cam_wrist, v2_rows[1][1].cam_wrist) == (None, None)
        assert v2_rows[2][1].cam_wrist.video.path == "wrist_3.mp4"


def test_union_opposite_side_and_deeply_nested_widening(
    test_session, fresh_model_store
):
    cams_v1 = _m("DeepCams", cam_top=(VideoFragment, ...))
    ep_v1 = _m("DeepEpisode", cams=(cams_v1, ...))
    cams_v2 = _m(
        "DeepCams",
        cam_top=(VideoFragment | None, None),
        cam_wrist=(VideoFragment | None, None),
    )
    ep_v2 = _m("DeepEpisode", cams=(cams_v2, ...))

    chain_a = dc.read_values(
        id=[1],
        left_note=["from_left"],
        ep=[ep_v1(cams=cams_v1(cam_top=_video_frag("dtop_1.mp4")))],
        output={"id": int, "left_note": str | None, "ep": ep_v1},
        session=test_session,
    )
    chain_b = dc.read_values(
        id=[2],
        right_note=["from_right"],
        ep=[ep_v2(cams=cams_v2(cam_top=None, cam_wrist=_video_frag("w_2.mp4")))],
        output={"id": int, "right_note": str | None, "ep": ep_v2},
        session=test_session,
    )

    ds_name = _uid("widen_sym_deep")
    unioned = chain_a.union(chain_b)
    assert unioned.schema["ep"] is ep_v2
    unioned.save(ds_name)

    loaded = dc.read_dataset(ds_name, session=test_session).order_by("id")
    (_, ln0, rn0, e0), (_, ln1, rn1, e1) = loaded.to_list(
        "id", "left_note", "right_note", "ep"
    )
    assert (ln0, rn0) == ("from_left", None)
    assert (ln1, rn1) == (None, "from_right")
    assert (e0.cams.cam_top.video.path, e0.cams.cam_wrist) == ("dtop_1.mp4", None)
    assert (e1.cams.cam_top, e1.cams.cam_wrist.video.path) == (None, "w_2.mp4")

    # Divergent nested models (neither side is a superset) fail cleanly.
    videos_a = _m(
        "SymVideos",
        cam_top=(VideoFragment | None, None),
        cam_left=(VideoFragment | None, None),
    )
    videos_b = _m(
        "SymVideos",
        cam_top=(VideoFragment | None, None),
        cam_right=(VideoFragment | None, None),
    )
    with pytest.raises(UnionSchemaMismatchError, match=r"videos\.cam_left"):
        _row(test_session, 1, "videos", videos_a(), videos_a).union(
            _row(test_session, 2, "videos", videos_b(), videos_b)
        )


def test_nested_type_tag_stays_null_when_optional_parent_is_absent(
    test_session, fresh_model_store
):
    leaf = _m("TagLeaf", x=(int, ...))
    p1 = _m("TagParent", child=(leaf, ...))
    p2 = _m("TagParent", child=(leaf | None, None))

    left = dc.read_values(
        id=[1, 2],
        p=[None, p1(child=leaf(x=1))],
        output={"id": int, "p": p1 | None},
        session=test_session,
    )
    right = _row(test_session, 3, "p", p2(child=None), p2 | None)

    unioned = left.union(right)
    rows = unioned.order_by("id").to_list("id", "p")
    assert rows[0] == (1, None)
    assert rows[1][1].child.x == 1
    assert rows[2][1].child is None
    assert unioned.group_by(n=func.count("p.child")).to_values("n") == [1]


def test_union_compatible_containers_and_reconstructed_list_models(
    test_session, fresh_model_store
):
    c1 = _row(test_session, 1, "xs", [1, 2], typing.List[int])  # noqa: UP006
    c2 = _row(test_session, 2, "xs", [3, 4], list[int])
    assert c1.union(c2).order_by("id").to_list("id", "xs") == [
        (1, [1, 2]),
        (2, [3, 4]),
    ]

    view_v1 = _m("ListView", x=(int, ...))
    ds1, ds2 = _uid("list_view_1"), _uid("list_view_2")
    _row(test_session, 1, "items", [view_v1(x=1)], list[view_v1]).save(ds1)
    _row(test_session, 2, "items", [view_v1(x=2)], list[view_v1]).save(ds2)

    _m("ListView", x=(int, ...), y=(int, ...))
    r1 = dc.read_dataset(ds1, session=test_session)
    r2 = dc.read_dataset(ds2, session=test_session)
    unioned = r1.union(r2).order_by("id").to_list("id", "items")
    assert [(i, [it.x for it in items]) for i, items in unioned] == [
        (1, [1]),
        (2, [2]),
    ]


def test_widened_superset_model_preserves_required_and_hidden_fields(
    test_session, fresh_model_store
):
    m_narrow = _m("ReqHidden", s=(str, ...), a=(int | None, None))
    m_narrow._hidden_fields = ["s"]
    m_sup = _m("ReqHiddenSup", s=(str, ...), a=(int | None, None), b=(int | None, None))
    m_sup._hidden_fields = ["s"]
    m_unhidden = _m(
        "ReqUnhiddenSup", s=(str, ...), a=(int | None, None), b=(int | None, None)
    )
    m_unhidden._hidden_fields = []

    c1 = _row(test_session, 1, "m", m_narrow(s="x", a=1), m_narrow)
    unioned_sup = c1.union(_row(test_session, 2, "m", m_sup(s="z", a=3, b=4), m_sup))
    assert unioned_sup.schema["m"] is m_sup
    assert unioned_sup.schema["m"].model_fields["s"].is_required()
    assert "s" in getattr(unioned_sup.schema["m"], "_hidden_fields", [])
    assert "m.s" not in unioned_sup.signals_schema.user_signals(include_hidden=False)

    with pytest.raises(UnionSchemaMismatchError):
        c1.union(_row(test_session, 3, "m", m_unhidden(s="w", a=5, b=6), m_unhidden))


@pytest.mark.parametrize(
    ("case_id", "swap", "match"),
    [
        ("non_optional_top_level", False, "required_col"),
        ("non_optional_top_level", True, "required_col"),
        ("non_optional_nested", False, r"item\.b"),
        ("non_optional_nested", True, r"item\.b"),
        ("incompatible_scalar", False, "score"),
        ("physical_sql_collision", False, "Conflicting physical SQL"),
        ("case_insensitive_collision", False, "Conflicting physical SQL"),
        ("nested_multiarm_union", False, r"m\.v"),
        ("dropped_empty_model", False, r"m\.req"),
    ],
)
def test_union_rejects_incompatible_schemas(
    test_session, fresh_model_store, case_id, swap, match
):
    if case_id == "non_optional_top_level":
        left = dc.read_values(id=[1], session=test_session)
        right = dc.read_values(id=[2], required_col=["a"], session=test_session)
    elif case_id == "non_optional_nested":
        m1 = _m("StrictNested", a=(int, ...))
        m2 = _m("StrictNested", a=(int, ...), b=(float, ...))
        left = _row(test_session, 1, "item", m1(a=1), m1)
        right = _row(test_session, 2, "item", m2(a=2, b=3.0), m2)
    elif case_id == "incompatible_scalar":
        left = dc.read_values(id=[1], score=[10], session=test_session)
        right = dc.read_values(id=[2], score=["ten"], session=test_session)
    elif case_id == "physical_sql_collision":
        foo = _m("PhysFoo", x=(int, ...))
        left = _row(test_session, 1, "foo__x", 7, int | None)
        right = _row(test_session, 2, "foo", foo(x=9), foo | None)
    elif case_id == "case_insensitive_collision":
        left = _row(test_session, 1, "score", 11, int | None)
        right = _row(test_session, 2, "Score", 22, int | None)
    elif case_id == "nested_multiarm_union":
        m1 = _m("NestedUnionM", v=(int | str, ...))
        m2 = _m("NestedUnionM", v=(int | str | None, None))
        left = _row(test_session, 1, "m", m1(v=1), m1)
        right = _row(test_session, 2, "m", m2(v=None), m2)
    else:
        empty_m = _m("EmptyLeaf")
        with_empty = _m("WithEmpty", x=(int, ...), req=(empty_m, ...))
        without_empty = _m("WithEmpty", x=(int, ...))
        left = _row(test_session, 1, "m", with_empty(x=1, req=empty_m()), with_empty)
        right = _row(test_session, 2, "m", without_empty(x=2), without_empty)

    a, b = (right, left) if swap else (left, right)
    with pytest.raises(UnionSchemaMismatchError, match=match):
        a.union(b)


@pytest.mark.parametrize(
    ("case_id", "match"),
    [
        ("incompatible_scalar_type", "score"),
        ("dropped_required_nested", r"item\.req"),
        ("root_tagged_union_drift", "schema drift"),
    ],
)
def test_delta_rejects_breaking_schema_drift(
    test_session, fresh_model_store, case_id, match
):
    src, res = _uid(f"drift_{case_id}_src"), _uid(f"drift_{case_id}_res")
    dc.read_values(id=[1, 2], session=test_session).save(src)

    def run_delta(col: str, fn: Any, out: Any) -> None:
        dc.read_dataset(src, session=test_session, delta=True, delta_on="id").map(
            **{col: fn}, output=out
        ).save(res)

    if case_id == "incompatible_scalar_type":
        run_delta("score", lambda id: id * 10, int)
        second = ("score", lambda id: f"s-{id}", str)
    elif case_id == "dropped_required_nested":
        m_full = _m("DropCheck", a=(int, ...), req=(str, ...))
        m_drop = _m("DropCheck", a=(int, ...))
        run_delta("item", lambda id: m_full(a=id, req=f"r-{id}"), m_full)
        second = ("item", lambda id: m_drop(a=id), m_drop)
    else:
        run_delta("v", lambda id: id, int | str)
        second = ("v", lambda id: None, int | str | None)

    dc.read_values(id=[1, 2, 3], session=test_session).save(src)
    with pytest.raises(SchemaDriftError, match=match):
        run_delta(*second)


def test_serialize_and_deserialize_model_store_safety(fresh_model_store):
    v1 = _m("ConflictView", x=(int, ...))
    v2 = _m("ConflictView", x=(int, ...), y=(int, ...))
    with pytest.raises(SignalSchemaError, match="conflicting definitions"):
        SignalSchema({"first": v1 | None, "second": v2 | None}).serialize()

    parent_v1 = _m("EvoParent", x=(int, ...))
    child_v1 = _m("EvoChild", _base=parent_v1, y=(int, ...))
    child_saved = SignalSchema({"c": child_v1}).serialize()
    _m("EvoParent", x=(int, ...), extra=(str, ...))
    restored_child = SignalSchema.deserialize(child_saved).values["c"]
    assert set(restored_child.model_fields) == {"x", "y"}

    rv1 = _m("ReconstView", x=(int, ...))
    rv1_saved = SignalSchema({"v": rv1}).serialize()
    ModelStore.store = {}
    restored_rv1_schema = SignalSchema.deserialize(rv1_saved)
    rv2 = _m("ReconstView", x=(int, ...), y=(int, ...))
    assert ModelStore.get("ReconstView", 1) is rv2
    restored_rv1_schema.serialize()
    assert ModelStore.get("ReconstView", 1) is rv2

    slot_before = ModelStore.get("ReconstView_v1", 1)
    assert slot_before is restored_rv1_schema.values["v"]
    SignalSchema.deserialize(rv1_saved)
    assert ModelStore.get("ReconstView_v1", 1) is slot_before
    ModelStore.remove(restored_rv1_schema.values["v"])
    assert ModelStore.get("ReconstView", 1) is rv2

    part_v1 = _m("NestedPart", a=(int, ...))
    root_v1 = _m("NestedRoot", part=(part_v1, ...))
    root_saved = SignalSchema({"r": root_v1}).serialize()
    ModelStore.remove(root_v1)
    part_v2 = _m("NestedPart", a=(int, ...), b=(int, ...))
    ModelStore.register(part_v2)
    restored_root_schema = SignalSchema.deserialize(root_saved)
    assert ModelStore.get("NestedPart", 1) is part_v2
    # Serializing a synthetic restored parent must not overwrite live child slot.
    restored_root_schema.serialize()
    assert ModelStore.get("NestedPart", 1) is part_v2

    # Serializing a real DataModel registers it under its own slot even when
    # another class with the same name was defined later, preserving direct identity.
    item_first = _m("ItemIdentity", a=(int, ...), b=(str | None, None))
    item_other = _m("ItemIdentity", x=(float, ...))
    assert ModelStore.get("ItemIdentity", 1) is item_other
    saved_first = SignalSchema({"m": item_first}).serialize()
    assert ModelStore.get("ItemIdentity", 1) is item_first
    assert SignalSchema.deserialize(saved_first).values["m"] is item_first


def test_union_validates_literal_fields_and_containers(test_session, fresh_model_store):
    assert not _same_type(Literal["a"], Literal["b"])
    assert not _same_type(Literal[1], Literal[True])
    assert _same_type(Literal["a", "b"], Literal["b", "a"])
    assert not _same_type(list[Literal["a"]], list[Literal["b"]])
    assert not _same_type(dict[str, Literal["a"]], dict[str, Literal["b"]])
    assert not _same_type(Sequence[int], Sequence[str])
    assert not _same_type(Mapping[str, int], Mapping[str, str])

    lit_a = _m("LitField", kind=(Literal["a"], ...))
    lit_b = _m("LitField", kind=(Literal["b"], ...))
    lit_str = _m("LitField", kind=(str, ...))
    c1 = _row(test_session, 1, "m", lit_a(kind="a"), lit_a)
    c2 = _row(test_session, 2, "m", lit_b(kind="b"), lit_b)
    c3 = _row(test_session, 3, "m", lit_str(kind="freeform"), lit_str)

    # Differing Literal sets and Literal-vs-str are rejected cleanly.
    with pytest.raises(UnionSchemaMismatchError, match=r"m\.kind"):
        c1.union(c2)
    with pytest.raises(UnionSchemaMismatchError, match=r"m\.kind"):
        c1.union(c3)

    list_a = _m("LitListField", tags=(list[Literal["a"]], ...))
    list_b = _m("LitListField", tags=(list[Literal["b"]], ...))
    list_int = _m("LitListField", tags=(list[int], ...))
    lc1 = _row(test_session, 1, "m", list_a(tags=["a"]), list_a)
    with pytest.raises(UnionSchemaMismatchError, match=r"m\.tags"):
        lc1.union(_row(test_session, 2, "m", list_b(tags=["b"]), list_b))
    with pytest.raises(UnionSchemaMismatchError, match=r"m\.tags"):
        lc1.union(_row(test_session, 3, "m", list_int(tags=[1]), list_int))
    lit_int = _m("LitIntField", kind=(int, ...))
    with pytest.raises(UnionSchemaMismatchError, match=r"m\.kind"):
        c1.union(_row(test_session, 4, "m", lit_int(kind=1), lit_int))


def test_union_rejects_cross_column_serialized_name_conflicts(
    test_session, fresh_model_store
):
    obj_v1 = _m("CrossOne", x=(int, ...))
    obj_v2 = _m("CrossOne", x=(int, ...), note=(str | None, None))
    c_l1 = dc.read_values(
        id=[1],
        a=[obj_v1(x=9)],
        b=[obj_v1(x=1)],
        output={"id": int, "a": obj_v1 | None, "b": obj_v1},
        session=test_session,
    )
    c_r1 = dc.read_values(
        id=[2],
        b=[obj_v2(x=2, note="hi")],
        output={"id": int, "b": obj_v2},
        session=test_session,
    )
    with pytest.raises(UnionSchemaMismatchError, match="CrossOne@v1"):
        c_l1.union(c_r1)

    twin_a = _m("TwinOne", a=(int, ...))
    twin_b = _m("TwinOne", b=(str, ...))
    c_ta = dc.read_values(
        id=[1],
        leftonly=[twin_a(a=1)],
        output={"id": int, "leftonly": twin_a | None},
        session=test_session,
    )
    c_tb = dc.read_values(
        id=[2],
        rightonly=[twin_b(b="z")],
        output={"id": int, "rightonly": twin_b | None},
        session=test_session,
    )
    with pytest.raises(UnionSchemaMismatchError, match="TwinOne@v1"):
        c_ta.union(c_tb)


@pytest.mark.parametrize("builtin_cls", [File, VideoFile])
def test_deserialize_evolved_builtin_file_preserves_native_class(
    fresh_model_store, builtin_cls
):
    saved = SignalSchema({"file": builtin_cls}).serialize()
    saved["_custom_types"][ModelStore.get_name(builtin_cls)]["fields"].pop(
        "location", None
    )

    for clear_store in (False, True):
        if clear_store:
            ModelStore.store = {}
        assert SignalSchema.deserialize(saved).values["file"] is builtin_cls


def test_deserialize_evolved_file_subclass_inherits_file(fresh_model_store):
    class OldCustomFile(File):
        tag: str

    sub_saved = SignalSchema({"file": OldCustomFile}).serialize()
    sub_saved["_custom_types"][ModelStore.get_name(OldCustomFile)]["fields"].pop(
        "location", None
    )
    ModelStore.remove(OldCustomFile)
    restored_sub = SignalSchema.deserialize(sub_saved).values["file"]
    assert issubclass(restored_sub, File)
    assert callable(getattr(restored_sub, "open", None))
    assert callable(getattr(restored_sub, "read", None))


def test_deserialize_file_subclass_legacy_added_columns(fresh_model_store):
    class LegacySubFile(File):
        tag: str = ""

    class LegacySubHolder(DataModel):
        f: LegacySubFile

    base_saved = SignalSchema({"f": LegacySubFile, "h": LegacySubHolder}).serialize()
    sub_name = ModelStore.get_name(LegacySubFile)

    for strip_cols in (("md5",), ("md5", "is_deleted")):
        for strip_hidden in (False, True):
            saved = copy.deepcopy(base_saved)
            ct = saved["_custom_types"][sub_name]
            for col in strip_cols:
                ct["fields"].pop(col, None)
                if strip_hidden and "hidden_fields" in ct:
                    ct["hidden_fields"] = [f for f in ct["hidden_fields"] if f != col]
            restored = SignalSchema.deserialize(saved)
            assert restored.values["f"] is LegacySubFile
            assert restored.values["h"] is LegacySubHolder

        v1_saved = copy.deepcopy(base_saved)
        v1_fields = dict(v1_saved["_custom_types"][sub_name]["fields"])
        for col in strip_cols:
            v1_fields.pop(col, None)
        v1_saved["_custom_types"][sub_name] = v1_fields
        assert SignalSchema.deserialize(v1_saved).values["f"] is LegacySubFile

    # Explicit excluded_added_fields must not match a live File subclass.
    excl_saved = copy.deepcopy(base_saved)
    excl_saved["_custom_types"][sub_name]["fields"].pop("md5", None)
    excl_saved["_custom_types"][sub_name]["excluded_added_fields"] = ["md5"]
    assert SignalSchema.deserialize(excl_saved).values["f"] is not LegacySubFile

    file_excl = SignalSchema({"file": File}).serialize()
    file_excl["_custom_types"]["File@v1"]["fields"].pop("md5", None)
    file_excl["_custom_types"]["File@v1"]["excluded_added_fields"] = ["md5"]
    assert SignalSchema.deserialize(file_excl).values["file"] is not File

    # Real schema evolution on File subclasses and plain models still synthesizes *_v1.
    evo_v1 = _m("EvoSubFile", _base=File, tag=(str, ""))
    evo_saved = SignalSchema({"f": evo_v1}).serialize()
    evo_saved["_custom_types"][ModelStore.get_name(evo_v1)]["fields"].pop("md5", None)

    evo_added = _m("EvoSubFile", _base=File, tag=(str, ""), extra=(int, 0))
    restored_added = SignalSchema.deserialize(evo_saved).values["f"]
    assert restored_added is not evo_added
    assert "extra" not in restored_added.model_fields

    evo_changed = _m("EvoSubFile", _base=File, tag=(int, 0))
    restored_changed = SignalSchema.deserialize(evo_saved).values["f"]
    assert restored_changed is not evo_changed
    assert restored_changed.model_fields["tag"].annotation is str

    evo_overridden_md5 = _m("EvoSubFile", _base=File, tag=(str, ""), md5=(int, 0))
    restored_overridden = SignalSchema.deserialize(evo_saved).values["f"]
    assert restored_overridden is not evo_overridden_md5
    assert restored_overridden.model_fields["md5"].annotation is str

    plain_v1 = _m("PlainAddedMd5", tag=(str, ""))
    plain_saved = SignalSchema({"m": plain_v1}).serialize()
    plain_v2 = _m("PlainAddedMd5", tag=(str, ""), md5=(str, ""))
    restored_plain = SignalSchema.deserialize(plain_saved).values["m"]
    assert restored_plain is not plain_v2
    assert "md5" not in restored_plain.model_fields

    # Missing child keeps live File parent when only added fields differ.
    class ParentLegacyFile(File):
        parent_tag: str = ""

    class ChildLegacyFile(ParentLegacyFile):
        child_tag: str = ""

    child_saved = SignalSchema({"f": ChildLegacyFile}).serialize()
    child_saved["_custom_types"][ModelStore.get_name(ChildLegacyFile)]["fields"].pop(
        "md5", None
    )
    ModelStore.remove(ChildLegacyFile)
    restored_child = SignalSchema.deserialize(child_saved).values["f"]
    assert restored_child is not ChildLegacyFile
    assert issubclass(restored_child, ParentLegacyFile)
    assert issubclass(restored_child, File)


def test_deserialize_preserves_user_class_across_legacy_type_formats(
    fresh_model_store,
):
    LegacyDog = _m("LegacyDog", woof=(int, ...))  # noqa: N806
    LegacyCat = _m("LegacyCat", meow=(int, ...))  # noqa: N806

    class LegacyNoteMeta(DataModel):
        note: str = None  # type: ignore[assignment]
        tags: list[int] = None  # type: ignore[assignment]
        pet: LegacyDog | LegacyCat  # type: ignore[valid-type]
        kind_or_str: str | Literal["a"]  # noqa: PYI051
        file: File

        def label(self) -> str:
            return self.note or "none"

    saved = SignalSchema({"m": LegacyNoteMeta}).serialize()
    meta_ct = saved["_custom_types"][ModelStore.get_name(LegacyNoteMeta)]
    meta_ct["fields"].update(
        {
            "note": "str",
            "tags": "list[int]",
            "pet": "Union[LegacyDog@v1, LegacyCat@v1]",
            "kind_or_str": "Union[str, Literal]",
        }
    )
    saved["_custom_types"]["File@v1"]["fields"].pop("location", None)

    assert SignalSchema.deserialize(saved).values["m"] is LegacyNoteMeta
    assert (
        LegacyNoteMeta(
            pet=LegacyDog(woof=1), kind_or_str="a", file=File(path="a.txt")
        ).label()
        == "none"
    )

    opt_holder = _m(
        "LegacyOptPetHolder",
        pet=(LegacyDog, None),
        tags=(list[int], None),
        choice=(int | str, None),
    )
    pet_saved = SignalSchema({"h": opt_holder}).serialize()
    pet_saved["_custom_types"][ModelStore.get_name(opt_holder)]["fields"]["pet"] = (
        ModelStore.get_name(LegacyDog)
    )
    assert SignalSchema.deserialize(pet_saved).values["h"] is not opt_holder

    for field_name, legacy_val in (
        ("tags", "List[int]"),
        ("choice", "Union[int, str]"),
    ):
        opt_saved = SignalSchema({"h": opt_holder}).serialize()
        opt_saved["_custom_types"][ModelStore.get_name(opt_holder)]["fields"][
            field_name
        ] = legacy_val
        assert SignalSchema.deserialize(opt_saved).values["h"] is opt_holder

    req_choice = _m("LegacyReqChoice", choice=(int | str | None, ...))
    req_saved = SignalSchema({"h": req_choice}).serialize()
    req_saved["_custom_types"][ModelStore.get_name(req_choice)]["fields"]["choice"] = (
        "Union[int, str]"
    )
    assert SignalSchema.deserialize(req_saved).values["h"] is not req_choice

    conflict_a = _m("LegacyConflict", note=(str, ...))
    conflict_b = _m("LegacyConflict", note=(str | None, None))
    with pytest.raises(SignalSchemaError, match="conflicting definitions"):
        SignalSchema({"a": conflict_a, "b": conflict_b}).serialize()


def test_union_widened_file_subclasses_preserve_file_base(
    test_session, tmp_path, fresh_model_store
):
    FileWide = _m("FileWide", _base=File, a=(str | None, None))  # noqa: N806
    ImgWide = _m("ImgWide", _base=ImageFile, tag_a=(str | None, None))  # noqa: N806

    (tmp_path / "one.txt").write_text("hello")
    (tmp_path / "two.txt").write_text("world")
    src = tmp_path.as_uri()

    left = dc.read_values(
        id=[1],
        f=[File(source=src, path="one.txt")],
        img=[ImageFile(source=src, path="one.txt")],
        output={"id": int, "f": File, "img": ImageFile},
        session=test_session,
    )
    right = dc.read_values(
        id=[2],
        f=[FileWide(source=src, path="two.txt", a="beta")],
        img=[ImgWide(source=src, path="two.txt", tag_a="y")],
        output={"id": int, "f": FileWide, "img": ImgWide},
        session=test_session,
    )

    unioned = left.union(right)
    assert unioned.schema["f"] is FileWide
    assert unioned.schema["img"] is ImgWide
    assert unioned.schema["f"]._inherits_added_field("md5")
    assert unioned.schema["f"]._inherits_added_field("is_deleted")
    assert set(unioned.signals_schema.get_signals(File)) == {"f", "img"}

    ds_name = _uid("widen_file_base")
    unioned.save(ds_name)
    ModelStore.store = {}
    loaded = dc.read_dataset(ds_name, session=test_session).order_by("id")
    assert issubclass(loaded.schema["f"], File)
    assert issubclass(loaded.schema["img"], ImageFile)
    assert [
        (i, f.read(), f.a, img.tag_a) for i, f, img in loaded.to_list("id", "f", "img")
    ] == [
        (1, b"hello", None, None),
        (2, b"world", "beta", "y"),
    ]


def test_union_widens_list_and_dict_of_models(test_session, fresh_model_store):
    pet_v1 = _m("CollPet", name=(str, ...))
    pet_v2 = _m("CollPet", name=(str, ...), age=(int | None, None))
    left = dc.read_values(
        id=[1],
        pets=[[pet_v1(name="rex")]],
        by_key=[{"first": pet_v1(name="rex")}],
        output={"id": int, "pets": list[pet_v1], "by_key": dict[str, pet_v1]},
        session=test_session,
    )
    right = dc.read_values(
        id=[2],
        pets=[[pet_v2(name="spot", age=4)]],
        by_key=[{"second": pet_v2(name="spot", age=4)}],
        output={"id": int, "pets": list[pet_v2], "by_key": dict[str, pet_v2]},
        session=test_session,
    )

    ds_name = _uid("widen_coll_models")
    left.union(right).save(ds_name)
    ModelStore.store = {}
    r0, r1 = (
        dc.read_dataset(ds_name, session=test_session)
        .order_by("id")
        .to_list("id", "pets", "by_key")
    )
    assert (r0[1][0].name, r0[1][0].age, r0[2]["first"].age) == ("rex", None, None)
    assert (r1[1][0].name, r1[1][0].age, r1[2]["second"].age) == ("spot", 4, 4)

    pet_req = _m("CollPet", name=(str, ...), req=(int, ...))
    bad = _row(test_session, 3, "pets", [pet_req(name="bad", req=1)], list[pet_req])
    with pytest.raises(UnionSchemaMismatchError, match=r"pets\.req"):
        left.select("id", "pets").union(bad)


def test_deserialize_caches_synthetic_models(fresh_model_store, mocker):
    import datachain.lib.signal_schema as signal_schema_mod

    meta_a = _m("StudioMeta", x=(int, ...))
    saved_a = SignalSchema({"m": meta_a}).serialize()
    meta_b = _m("StudioMeta", x=(int, ...), y=(str, ...))
    assert ModelStore.get("StudioMeta", 1) is meta_b

    spy = mocker.spy(signal_schema_mod, "create_feature_model")
    restored_1 = SignalSchema.deserialize(saved_a).values["m"]
    restored_2 = SignalSchema.deserialize(saved_a).values["m"]
    assert restored_1 is restored_2 and restored_1 is not meta_b
    assert spy.call_count == 1

    ca = _m("StudioChild", a=(int, ...))
    outer_saved_a = SignalSchema({"o": _m("StudioOuter", child=(ca, ...))}).serialize()
    cb = _m("StudioChild", a=(int, ...), b=(str, ...))
    outer_saved_b = SignalSchema({"o": _m("StudioOuter", child=(cb, ...))}).serialize()
    _m("StudioChild", c=(float, ...))
    _m("StudioOuter", c=(float, ...))

    ra1 = SignalSchema.deserialize(outer_saved_a).values["o"]
    rb1 = SignalSchema.deserialize(outer_saved_b).values["o"]
    assert ra1 is SignalSchema.deserialize(outer_saved_a).values["o"]
    assert rb1 is SignalSchema.deserialize(outer_saved_b).values["o"]
    assert ra1 is not rb1
    assert set(ra1.model_fields["child"].annotation.model_fields) == {"a"}
    assert set(rb1.model_fields["child"].annotation.model_fields) == {"a", "b"}


def test_serialize_conflicts_staging_and_plain_basemodel(fresh_model_store):
    from pydantic import BaseModel

    # Plain BaseModel redefinition updates ModelStore (regression guard vs main).
    class PlainP(BaseModel):
        x: int

    SignalSchema({"p": PlainP}).serialize()
    assert ModelStore.get("PlainP", 0) is PlainP

    class PlainP(BaseModel):  # type: ignore[no-redef]
        x: int
        y: int

        def tag(self) -> int:
            return self.x + self.y

    s2 = SignalSchema({"p": PlainP}).serialize()
    assert ModelStore.get("PlainP", 0) is PlainP
    assert SignalSchema.deserialize(s2).values["p"] is PlainP

    # Live BaseModel replaces a restored synthetic occupant.
    ModelStore.remove(PlainP)
    synth = SignalSchema.deserialize(s2).values["p"]
    assert synth is not PlainP
    SignalSchema({"p": PlainP}).serialize()
    assert ModelStore.get("PlainP", 0) is PlainP

    # Failed serialize does not mutate ModelStore for earlier columns.
    class FreshOnly(BaseModel):
        v: int

    c1 = _m("DupNested", a=(str, ...))
    c2 = _m("DupNested", b=(int, ...))
    p1 = _m("DupParent", child=(c1, ...))
    p2 = _m("DupParent", child=(c2, ...))
    with pytest.raises(SignalSchemaError, match="conflicting definitions"):
        SignalSchema({"ok": FreshOnly, "a": p1, "b": p2}).serialize()
    assert ModelStore.get("FreshOnly", 0, autoload=False) is None

    # Parent and child sharing the same logical name raise instead of recursing.
    inner_same = _m("SameName", v=(int, ...))
    outer_same = _m("SameName", child=(inner_same, ...))
    with pytest.raises(SignalSchemaError, match="SameName"):
        SignalSchema({"o": outer_same}).serialize()

    # Live model with internal collision falls back to synthetic on deserialize.
    live_conflict = _m("OuterLiveConflict", a=(c1, ...), b=(c2, ...))
    old_saved = SignalSchema({"o": _m("OuterLiveConflict", a=(c1, ...))}).serialize()
    ModelStore.register(live_conflict)
    restored = SignalSchema.deserialize(old_saved).values["o"]
    assert restored is not live_conflict
    assert set(restored.model_fields) == {"a"}


def test_aliases_and_cache_refill(fresh_model_store):
    # Legacy List[Union[int, NoneType]] matches live list[int | None], while
    # stored `int` does NOT match a live required `int | None`.
    class AliasLive(DataModel):
        items: list[int | None]

    saved_alias = SignalSchema({"m": AliasLive}).serialize()
    saved_alias["_custom_types"][ModelStore.get_name(AliasLive)]["fields"]["items"] = (
        "List[Union[int, NoneType]]"
    )
    assert SignalSchema.deserialize(saved_alias).values["m"] is AliasLive

    req_opt = _m("ReqOptLive", x=(int | None, ...))
    saved_req = SignalSchema({"m": req_opt}).serialize()
    saved_req["_custom_types"][ModelStore.get_name(req_opt)]["fields"]["x"] = "int"
    assert SignalSchema.deserialize(saved_req).values["m"] is not req_opt

    # Synthetic cache hit refills logical alias after live class is removed.
    old_x = _m("RefillX", a=(int, ...))
    saved_old = SignalSchema({"x": old_x}).serialize()
    new_x = _m("RefillX", a=(int, ...), b=(str, ...))
    r1 = SignalSchema.deserialize(saved_old).values["x"]
    assert r1 is not new_x
    ModelStore.remove(new_x)
    assert ModelStore.get("RefillX", 1, autoload=False) is None
    r2 = SignalSchema.deserialize(saved_old).values["x"]
    assert r2 is r1
    assert ModelStore.get("RefillX", 1, autoload=False) is r1


def test_union_regression_edge_cases(test_session, fresh_model_store):
    # 1. Collection element additive nullable fields without default=None are rejected.
    pet_narrow = _m("CollOptPet", x=(int, ...))
    pet_req_opt = _m("CollOptPet", x=(int, ...), age=(int | None, ...))
    pet_def7 = _m("CollOptPet", x=(int, ...), age=(int | None, 7))
    for wide_pet in (pet_req_opt, pet_def7):
        with pytest.raises(UnionSchemaMismatchError):
            _row(test_session, 1, "pets", [pet_narrow(x=1)], list[pet_narrow]).union(
                _row(test_session, 2, "pets", [wide_pet(x=2, age=5)], list[wide_pet])
            )

    # 2. dict[str, Any] vs dict[str, int] is rejected (no silent narrowing).
    m_any = _m("AnyMap", attrs=(dict[str, Any], ...))
    m_int = _m("AnyMap", attrs=(dict[str, int], ...))
    with pytest.raises(UnionSchemaMismatchError, match=r"m\.attrs"):
        _row(test_session, 1, "m", m_any(attrs={"k": "old"}), m_any).union(
            _row(test_session, 2, "m", m_int(attrs={"k": 1}), m_int)
        )

    # 3. Optional[A] union Optional[B] rewrites non-null _type_tag and preserves NULL.
    opt_a = _m("OptTagA", x=(int, ...))
    opt_b = _m("OptTagB", x=(int, ...), note=(str | None, None))
    c_opt_a = dc.read_values(
        id=[1, 2],
        f=[opt_a(x=1), None],
        output={"id": int, "f": opt_a | None},
        session=test_session,
    )
    c_opt_b = dc.read_values(
        id=[3],
        f=[opt_b(x=3, note="hi")],
        output={"id": int, "f": opt_b | None},
        session=test_session,
    )
    opt_u = c_opt_a.union(c_opt_b)
    assert opt_u.order_by("id").to_list("id", "f._type_tag") == [
        (1, "OptTagB"),
        (2, None),
        (3, "OptTagB"),
    ]

    # 4. Incompatible File added-field ownership is rejected.
    class OverrideDeletedFile(File):
        is_deleted: bool = False  # type: ignore[assignment]

    class InheritedDeletedWideFile(File):
        extra: str | None = None

    with pytest.raises(UnionSchemaMismatchError, match=r"f\.extra|f"):
        _row(
            test_session,
            1,
            "f",
            OverrideDeletedFile(path="a.txt", is_deleted=True),
            OverrideDeletedFile,
        ).union(
            _row(
                test_session,
                2,
                "f",
                InheritedDeletedWideFile(path="b.txt"),
                InheritedDeletedWideFile,
            )
        )

    # 5. SQLite ASCII case-folding keeps Unicode street/strasse distinct.
    u_chain = dc.read_values(straße=[1], strasse=[2], session=test_session)
    assert len(u_chain.union(u_chain).to_list("straße", "strasse")) == 2

    # 6. Legacy File md5 alignment validates sibling drift and additive Optionals.
    w_str = _m("LegWrapStr", f=(File, ...), score=(str, ...))
    w_int = _m("LegWrapInt", f=(File, ...), score=(int, ...))
    w_note = _m("LegWrapNote", f=(File, ...), score=(str, ...), note=(str | None, None))
    legacy_wrap = _row(
        test_session, 1, "p", w_str(f=File(path="a.txt"), score="abc"), w_str
    ).select_except("p.f.md5")
    file_partial = legacy_wrap.schema["p"].model_fields["f"].annotation
    saved_excluded = file_partial._excluded_file_fields
    file_partial._excluded_file_fields = ()
    try:
        with pytest.raises(UnionSchemaMismatchError, match=r"p\.score"):
            legacy_wrap.union(
                _row(test_session, 2, "p", w_int(f=File(path="b.txt"), score=5), w_int)
            )
        ok_wrap = legacy_wrap.union(
            _row(
                test_session,
                2,
                "p",
                w_note(f=File(path="b.txt", md5="m2"), score="def", note="ok"),
                w_note,
            )
        )
        assert ok_wrap.order_by("id").to_list("id", "p.f.md5", "p.score", "p.note") == [
            (1, "", "abc", None),
            (2, "m2", "def", "ok"),
        ]
    finally:
        file_partial._excluded_file_fields = saved_excluded


def test_delta_drift_reports_type_mismatch_with_additive_col(
    test_session, fresh_model_store
):
    src, res = _uid("drift_mix_src"), _uid("drift_mix_res")
    dc.read_values(id=[1], session=test_session).save(src)
    dc.read_dataset(src, session=test_session, delta=True, delta_on="id").map(
        score=lambda id: id, output=int
    ).save(res)

    dc.read_values(id=[1, 2], session=test_session).save(src)
    with pytest.raises(SchemaDriftError, match="score"):
        dc.read_dataset(src, session=test_session, delta=True, delta_on="id").map(
            lambda id: (f"{id}", None),
            output={"score": str, "note": str | None},
        ).save(res)


def test_error_hierarchy_and_top_level_exports():
    from datachain.error import DataChainError as ErrDataChainError
    from datachain.error import SchemaDriftError as ErrSchemaDriftError
    from datachain.lib.dc import DataChain
    from datachain.lib.utils import DataChainError as UtilsDataChainError
    from datachain.query.dataset import (
        UnionSchemaMismatchError as QueryUnionSchemaMismatchError,
    )

    assert dc.DataChain is DataChain
    assert dc.DataChainError is ErrDataChainError is UtilsDataChainError
    assert dc.SchemaDriftError is ErrSchemaDriftError
    assert dc.UnionSchemaMismatchError is QueryUnionSchemaMismatchError
    assert {"SchemaDriftError", "UnionSchemaMismatchError"} <= set(dc.__all__)

    assert issubclass(SchemaDriftError, dc.DataChainError)
    assert issubclass(SchemaDriftError, ErrDataChainError)
    assert issubclass(SchemaDriftError, RuntimeError)
    assert issubclass(UnionSchemaMismatchError, dc.DataChainError)
    assert issubclass(UnionSchemaMismatchError, ErrDataChainError)
    assert issubclass(UnionSchemaMismatchError, ValueError)

    for exc_type in (dc.DataChainError, ErrDataChainError, RuntimeError):
        with pytest.raises(exc_type, match="drift"):
            raise SchemaDriftError("drift")


def test_union_widen_false_enforces_strict_schema_equality(
    test_session, fresh_model_store
):
    a = dc.read_values(id=[1], label=["a"], session=test_session)
    b_reordered = dc.read_values(label=["b"], id=[2], session=test_session)
    strict_ok = a.union(b_reordered, widen=False).order_by("id")
    assert strict_ok.to_list("id", "label") == [(1, "a"), (2, "b")]

    # Equivalent spelling / reordered Union arms remain valid in strict mode.
    u1 = dc.read_values(
        id=[1],
        xs=[[1]],
        v=["x"],
        output={"id": int, "xs": typing.List[int], "v": str | int},  # noqa: UP006
        session=test_session,
    )
    u2 = dc.read_values(
        id=[2],
        xs=[[2]],
        v=[9],
        output={"id": int, "xs": list[int], "v": int | str},
        session=test_session,
    )
    assert u1.union(u2, widen=False).order_by("id").to_list("id", "xs", "v") == [
        (1, [1], "x"),
        (2, [2], 9),
    ]

    # Positional `widen` argument must be rejected (keyword-only).
    with pytest.raises(TypeError):
        a.union(b_reordered, False)  # type: ignore[misc]

    # Top-level additive Optional column fails fast when widen=False.
    b_opt = dc.read_values(
        id=[2],
        label=["b"],
        note=[None],
        output={"id": int, "label": str, "note": str | None},
        session=test_session,
    )
    with pytest.raises(UnionSchemaMismatchError, match="note"):
        a.union(b_opt, widen=False)
    with pytest.raises(UnionSchemaMismatchError, match="note"):
        b_opt.union(a, widen=False)

    # Plain T vs Optional[T] (scalar and DataModel) fails fast when widen=False.
    plain_s = dc.read_values(x=[1], output={"x": int}, session=test_session)
    opt_s = dc.read_values(x=[None], output={"x": int | None}, session=test_session)
    with pytest.raises(UnionSchemaMismatchError, match="x"):
        plain_s.union(opt_s, widen=False)

    m1 = _m("StrictVer", x=(int, ...))
    m2 = _m("StrictVer", x=(int, ...), note=(str | None, None))
    c_m1 = _row(test_session, 1, "m", m1(x=1), m1)
    c_m1_opt = _row(test_session, 2, "m", None, m1 | None)
    c_m2 = _row(test_session, 3, "m", m2(x=3, note="hi"), m2)
    with pytest.raises(UnionSchemaMismatchError, match="m"):
        c_m1.union(c_m1_opt, widen=False)
    with pytest.raises(UnionSchemaMismatchError, match="m"):
        c_m1.union(c_m2, widen=False)

    # Incompatible scalar or Literal types fail fast when widen=False.
    s_int = dc.read_values(score=[1], session=test_session)
    s_str = dc.read_values(score=["one"], session=test_session)
    with pytest.raises(UnionSchemaMismatchError, match="score"):
        s_int.union(s_str, widen=False)

    lit_a_m = _m("StrictLit", k=(Literal["a"], ...))
    lit_b_m = _m("StrictLit", k=(Literal["b"], ...))
    lit_a = _row(test_session, 1, "m", lit_a_m(k="a"), lit_a_m)
    lit_b = _row(test_session, 2, "m", lit_b_m(k="b"), lit_b_m)
    with pytest.raises(UnionSchemaMismatchError, match="m"):
        lit_a.union(lit_b, widen=False)

    # Multi-arm union vs scalar fails fast when widen=False.
    u_multi = dc.read_values(v=["a"], output={"v": str | int}, session=test_session)
    u_scalar = dc.read_values(v=["b"], output={"v": str}, session=test_session)
    with pytest.raises(UnionSchemaMismatchError, match="v"):
        u_multi.union(u_scalar, widen=False)

    # Partial File vs full File fails fast when widen=False.
    full_f = dc.read_values(file=[File(path="a.txt")], session=test_session)
    partial_f = full_f.select_except("file.location")
    with pytest.raises(UnionSchemaMismatchError, match="file"):
        full_f.union(partial_f, widen=False)


def test_union_widens_versioned_optional_models_v1_and_v2(
    test_session, fresh_model_store
):
    from pydantic import BaseModel

    class UsageV1(BaseModel):
        _version: typing.ClassVar[int] = 1
        _modelstore_base_name: typing.ClassVar[str] = "OptUsage"
        input_tokens: int = 0
        output_tokens: int = 0
        model: str = ""

    class UsageV2(BaseModel):
        _version: typing.ClassVar[int] = 2
        _modelstore_base_name: typing.ClassVar[str] = "OptUsage"
        input_tokens: int = 0
        output_tokens: int = 0
        model: str = ""
        cache_read_tokens: int | None = None
        cost_usd: float | None = None

    ds_u1 = _uid("usage_v1")
    _row(
        test_session,
        1,
        "usage",
        UsageV1(input_tokens=10, output_tokens=5, model="gpt-4o"),
        UsageV1,
    ).save(ds_u1)
    ModelStore.store = {}
    ModelStore.register(UsageV2)

    u1_loaded = dc.read_dataset(ds_u1, session=test_session)
    u2_chain = _row(
        test_session,
        2,
        "usage",
        UsageV2(
            input_tokens=20,
            output_tokens=8,
            model="claude",
            cache_read_tokens=4,
            cost_usd=0.01,
        ),
        UsageV2,
    )

    with pytest.raises(UnionSchemaMismatchError):
        u1_loaded.union(u2_chain, widen=False)

    for swap in (False, True):
        merged = (
            u2_chain.union(u1_loaded) if swap else u1_loaded.union(u2_chain)
        ).order_by("id")
        assert merged.schema["usage"] is UsageV2
        assert [
            (i, u.input_tokens, u.model, u.cache_read_tokens, u.cost_usd)
            for i, u in merged.to_list("id", "usage")
        ] == [
            (1, 10, "gpt-4o", None, None),
            (2, 20, "claude", 4, 0.01),
        ]

    # Non-Optional new fields (even with defaults) are rejected cleanly.
    class UsageV2NonOpt(BaseModel):
        _version: typing.ClassVar[int] = 2
        _modelstore_base_name: typing.ClassVar[str] = "OptUsage"
        input_tokens: int = 0
        output_tokens: int = 0
        model: str = ""
        flag: bool = False

    with pytest.raises(UnionSchemaMismatchError, match=r"usage\.flag"):
        u1_loaded.union(_row(test_session, 3, "usage", UsageV2NonOpt(), UsageV2NonOpt))


def test_delta_save_nullable_arrays_modelstore_and_legacy_empty_tag(
    test_session, fresh_model_store
):
    from pydantic import BaseModel

    # 1. Delta is strictly forward-only: dropping an Optional column raises
    # SchemaDriftError instead of silently resurrecting it, while adding an
    # Optional column widens forward and persists the widened schema.
    src, res = _uid("delta_wide_src"), _uid("delta_wide_res")
    dc.read_values(id=[1], session=test_session).save(src)
    dc.read_dataset(src, session=test_session, delta=True, delta_on="id").map(
        lambda id: (id * 10, "kept"),
        output={"a": int, "note": str | None},
    ).save(res)

    dc.read_values(id=[1, 2], session=test_session).save(src)
    with pytest.raises(SchemaDriftError, match="note"):
        dc.read_dataset(src, session=test_session, delta=True, delta_on="id").map(
            a=lambda id: id * 10, output=int
        ).save(res)

    saved_v2 = (
        dc.read_dataset(src, session=test_session, delta=True, delta_on="id")
        .map(
            lambda id: (id * 10, f"n-{id}", f"extra-{id}"),
            output={"a": int | None, "note": str | None, "extra": str | None},
        )
        .save(res)
    )
    assert saved_v2.schema["a"] == int | None
    assert saved_v2.schema["extra"] == str | None
    assert saved_v2.order_by("id").to_list("id", "a", "note", "extra") == [
        (1, 10, "kept", None),
        (2, 20, "n-2", "extra-2"),
    ]
    reloaded = dc.read_dataset(res, session=test_session)
    assert reloaded.order_by("id").to_list("id", "a", "note", "extra") == [
        (1, 10, "kept", None),
        (2, 20, "n-2", "extra-2"),
    ]
    # Narrowing a: int | None back to int is also rejected in delta=True.
    dc.read_values(id=[1, 2, 3], session=test_session).save(src)
    with pytest.raises(SchemaDriftError, match=r"'a'"):
        dc.read_dataset(src, session=test_session, delta=True, delta_on="id").map(
            lambda id: (id * 10, f"n-{id}", f"extra-{id}"),
            output={"a": int, "note": str | None, "extra": str | None},
        ).save(res)

    # 2. Reconstructed synthetic versioned models reject missing required fields.
    class GhostV1(DataModel):
        _version: typing.ClassVar[int] = 1
        _modelstore_base_name: typing.ClassVar[str] = "GhostReq"
        x: int

    class GhostV2(DataModel):
        _version: typing.ClassVar[int] = 2
        _modelstore_base_name: typing.ClassVar[str] = "GhostReq"
        x: int
        required_new: int

    ds_g1, ds_g2 = _uid("ghost_v1"), _uid("ghost_v2")
    _row(test_session, 1, "m", GhostV1(x=1), GhostV1).save(ds_g1)
    _row(test_session, 2, "m", GhostV2(x=2, required_new=9), GhostV2).save(ds_g2)
    ModelStore.store = {}
    with pytest.raises(UnionSchemaMismatchError, match=r"m\.required_new"):
        dc.read_dataset(ds_g1, session=test_session).union(
            dc.read_dataset(ds_g2, session=test_session)
        )

    # 3. list[int] U list[int | None] preserves dc_nullable=True in both orders.
    c_lint = dc.read_values(xs=[[1, 2]], output={"xs": list[int]}, session=test_session)
    c_lopt = dc.read_values(
        xs=[[None, 3]], output={"xs": list[int | None]}, session=test_session
    )
    for merged_l in (c_lint.union(c_lopt), c_lopt.union(c_lint)):
        cols_by_name = {c.name: c for c in merged_l._query.apply_steps().columns}
        assert cols_by_name["xs"].type.item_type.dc_nullable is True

    # 4. User-defined _modelstore_base_name replaces synthetic stub, and plain
    # BaseModel wrapping an older DataModel does not clobber live DataModel.
    class UserVerV2(DataModel):
        _version: typing.ClassVar[int] = 2
        _modelstore_base_name: typing.ClassVar[str] = "UserVer"
        x: int

    saved_uv = SignalSchema({"m": UserVerV2}).serialize()
    ModelStore.store = {}
    synth_uv = SignalSchema.deserialize(saved_uv).values["m"]
    assert synth_uv is not UserVerV2
    ModelStore.register(UserVerV2)
    assert ModelStore.get("UserVer", 2) is UserVerV2

    inner_v1 = _m("WrapChild", a=(int, ...))

    class OuterPlain(BaseModel):
        child: inner_v1  # type: ignore[valid-type]

    inner_v2 = _m("WrapChild", a=(int, ...), b=(str, ...))
    assert ModelStore.get("WrapChild", 1) is inner_v2
    outer_saved = SignalSchema({"o": OuterPlain}).serialize()
    assert ModelStore.get("WrapChild", 1) is inner_v1
    assert SignalSchema.deserialize(outer_saved).values["o"] is OuterPlain

    # 5. Legacy empty-string _type_tag stays None across Optional[A] U Optional[B].
    opt_a = _m("EmptyTagA", x=(str, ...))
    opt_b = _m("EmptyTagB", x=(str, ...), note=(str | None, None))
    ds_et = _uid("empty_tag")
    dc.read_values(
        id=[1, 2],
        f=[opt_a(x="ok"), opt_a(x="")],
        output={"id": int, "f": opt_a | None},
        session=test_session,
    ).save(ds_et)
    wh = test_session.catalog.warehouse
    ds_rec = test_session.catalog.get_dataset(ds_et, versions=None)
    tbl_name = wh.dataset_table_name(ds_rec, ds_rec.latest_version)
    _set_empty_type_tag(wh, tbl_name, "f___type_tag", 2)

    merged_et = dc.read_dataset(ds_et, session=test_session).union(
        dc.read_values(
            id=[3],
            f=[opt_b(x="hi", note="n")],
            output={"id": int, "f": opt_b | None},
            session=test_session,
        )
    )
    et_rows = merged_et.order_by("id").to_list("id", "f")
    assert (
        et_rows[0][1].x == "ok" and et_rows[1][1] is None and et_rows[2][1].note == "n"
    )


def test_nested_array_nullability_and_uint64_preservation(
    test_session, fresh_model_store
):
    import sqlalchemy as sa

    from datachain.sql.types import Int64, SQLType, UInt64

    # 1. 2D nested Array nullability preserved in both orders & persisted DDL.
    c_2d_int = dc.read_values(
        xs=[[[1, 2]]], output={"xs": list[list[int]]}, session=test_session
    )
    c_2d_opt = dc.read_values(
        xs=[[[None, 3]]], output={"xs": list[list[int | None]]}, session=test_session
    )
    for idx, merged in enumerate((c_2d_int.union(c_2d_opt), c_2d_opt.union(c_2d_int))):
        ds_name = _uid(f"nested_arr_{idx}")
        merged.save(ds_name)
        ds_rec = test_session.catalog.get_dataset(ds_name, versions=None)
        ver = ds_rec.get_version(ds_rec.latest_version)
        arr_t = ver.schema["xs"]
        assert arr_t.item_type.item_type.dc_nullable is True
        assert sorted(
            dc.read_dataset(ds_name, session=test_session).to_values("xs"),
            key=str,
        ) == sorted([[[1, 2]], [[None, 3]]], key=str)

    # 2. UInt64 physical SQL type preserved regardless of which side is missing it.
    u_ds = _uid("uint64_src")
    wh = test_session.catalog.warehouse
    cols = [sa.Column("id", Int64), sa.Column("u", SQLType.as_nullable(UInt64))]
    tbl_name = wh.temp_table_name()
    tbl = wh.create_dataset_rows_table(tbl_name, columns=cols)
    wh.db.execute(tbl.insert().values(id=1, u=42))
    ds_u = test_session.catalog.create_dataset(
        u_ds,
        test_session.catalog.metastore.default_project,
        feature_schema=SignalSchema({"id": int, "u": int | None}).serialize(),
        columns=cols,
    )
    ver_u = ds_u.versions[0].version
    wh.rename_table(tbl, wh.dataset_table_name(ds_u, ver_u))
    from datachain.dataset import DatasetStatus

    test_session.catalog.metastore.update_dataset_status(
        ds_u, DatasetStatus.COMPLETE, version=ver_u
    )

    c_with_u = dc.read_dataset(u_ds, session=test_session)
    c_no_u = dc.read_values(id=[2], output={"id": int}, session=test_session)
    for idx, merged_u in enumerate((c_no_u.union(c_with_u), c_with_u.union(c_no_u))):
        out_name = _uid(f"uint64_out_{idx}")
        merged_u.save(out_name)
        out_rec = test_session.catalog.get_dataset(out_name, versions=None)
        u_col_type = out_rec.get_version(out_rec.latest_version).schema["u"]
        assert isinstance(u_col_type, UInt64)
        assert u_col_type.dc_nullable is True
        assert merged_u.order_by("id").to_list("id", "u") == [(1, 42), (2, None)]


def test_type_tag_sql_no_cyclic_alias_and_same_name_empty_tag(
    test_session, fresh_model_store
):
    # Same-name optional model evolution normalizes legacy "" _type_tag to NULL
    # so filter(isnone("m")) works, and qualifies the input column in SQLMutate
    # to avoid ClickHouse CYCLIC_ALIASES.
    m_v1 = _m("SameNameTag", x=(str, ...))
    ds_name = _uid("same_name_tag")
    dc.read_values(
        id=[1, 2],
        m=[m_v1(x="ok"), m_v1(x="")],
        output={"id": int, "m": m_v1 | None},
        session=test_session,
    ).save(ds_name)
    wh = test_session.catalog.warehouse
    ds_rec = test_session.catalog.get_dataset(ds_name, versions=None)
    tbl_name = wh.dataset_table_name(ds_rec, ds_rec.latest_version)
    _set_empty_type_tag(wh, tbl_name, "m___type_tag", 2)

    m_v2 = _m("SameNameTag", x=(str, ...), note=(str | None, None))
    c_old = dc.read_dataset(ds_name, session=test_session)
    c_new = dc.read_values(
        id=[3],
        m=[m_v2(x="hi", note="n")],
        output={"id": int, "m": m_v2 | None},
        session=test_session,
    )
    merged = c_old.union(c_new)

    # Verify compiled SQL qualifies m___type_tag inside CASE WHEN (no cyclic alias).
    compiled = str(merged._query.apply_steps().select())
    assert "CASE WHEN (" in compiled
    assert ".m___type_tag IS NOT NULL" in compiled
    assert "CASE WHEN (m___type_tag IS NOT NULL" not in compiled

    assert merged.filter(dc.func.isnone("m")).to_values("id") == [2]
    rows = merged.order_by("id").to_list("id", "m")
    assert rows[0][1].x == "ok" and rows[1][1] is None and rows[2][1].note == "n"


def test_file_imagefile_symmetry_partial_override_and_no_store_mutation(
    test_session, fresh_model_store
):
    # 1. File U ImageFile and ImageFile U File both resolve to File.
    c_file = _row(test_session, 1, "f", File(path="a.txt"), File)
    c_img = _row(test_session, 2, "f", ImageFile(path="b.png"), ImageFile)
    for merged in (c_file.union(c_img), c_img.union(c_file)):
        assert merged.schema["f"] is File
        rows = merged.order_by("id").to_list("id", "f")
        assert [type(r[1]) for r in rows] == [File, File]

    # 2. FilePartial overriding an added File field is rejected vs File / FilePartial.
    class OverrideDelFile(File):
        is_deleted: bool = False  # type: ignore[assignment]

    c_ov_partial = _row(
        test_session,
        1,
        "f",
        OverrideDelFile(path="a.txt", is_deleted=True),
        OverrideDelFile,
    ).select_except("f.md5")
    c_file_partial = _row(test_session, 2, "f", File(path="b.txt"), File).select_except(
        "f.md5"
    )
    c_file_full = _row(test_session, 3, "f", File(path="c.txt"), File)
    for other in (c_file_partial, c_file_full):
        with pytest.raises(UnionSchemaMismatchError):
            c_ov_partial.union(other)
        with pytest.raises(UnionSchemaMismatchError):
            other.union(c_ov_partial)

    # 3. Failed union() validation must not mutate an empty ModelStore.
    c_part = _row(test_session, 1, "f", File(path="a.txt"), File).select_except("f.md5")
    c_bad = dc.read_values(
        id=[2],
        f=[File(path="b.txt")],
        req=[1],
        output={"id": int, "f": File, "req": int},
        session=test_session,
    )
    ModelStore.store.clear()
    with pytest.raises(UnionSchemaMismatchError):
        c_part.union(c_bad)
    assert ModelStore.store == {}


def test_annotated_and_sequence_mapping_widening(test_session, fresh_model_store):
    from typing import Annotated

    # Annotated metadata is transparent in _same_type and union().
    assert _same_type(Annotated[int, "doc"], int)
    assert _same_type(list[Annotated[int, "doc"]], list[int])
    m_ann = _m("AnnList", xs=(list[Annotated[int, "doc"]], ...))
    m_plain = _m("AnnList", xs=(list[int], ...))
    merged_ann = _row(test_session, 1, "m", m_ann(xs=[1, 2]), m_ann).union(
        _row(test_session, 2, "m", m_plain(xs=[3, 4]), m_plain)
    )
    assert merged_ann.order_by("id").to_list("id", "m.xs") == [
        (1, [1, 2]),
        (2, [3, 4]),
    ]

    # Sequence / Mapping are rejected for widening (cannot serialize element types).
    m_seq_a = _m("SeqA", xs=(Sequence[int], ...))
    m_seq_b = _m("SeqB", xs=(Sequence[int | None], ...))
    with pytest.raises(UnionSchemaMismatchError):
        _row(test_session, 1, "m", m_seq_a(xs=[1]), m_seq_a).union(
            _row(test_session, 2, "m", m_seq_b(xs=[None]), m_seq_b)
        )
    m_map_a = _m("MapA", kv=(Mapping[str, int], ...))
    m_map_b = _m("MapB", kv=(Mapping[str, int | None], ...))
    with pytest.raises(UnionSchemaMismatchError):
        _row(test_session, 1, "m", m_map_a(kv={"a": 1}), m_map_a).union(
            _row(test_session, 2, "m", m_map_b(kv={"a": None}), m_map_b)
        )


def test_legacy_file_schemas_deserialize_as_real_file_and_user_models_reconstruct(
    test_session, tmp_path, fresh_model_store
):
    from pydantic import create_model

    # 1. Legacy File@v1 schemas (with removed `vtype`, `Optional[int]` on `size`,
    # legacy `location` spelling, and both schema_version=2 and schema_version=1)
    # must deserialize as real `File`, not synthetic `File_v1`.
    (tmp_path / "legacy.txt").write_bytes(b"legacy-bytes")
    saved = SignalSchema({"file": File}).serialize()

    v2_vtype = copy.deepcopy(saved)
    v2_vtype["_custom_types"]["File@v1"]["fields"].pop("md5", None)
    v2_vtype["_custom_types"]["File@v1"]["fields"].pop("is_deleted", None)
    v2_vtype["_custom_types"]["File@v1"]["fields"]["vtype"] = "str"

    v2_altered = copy.deepcopy(saved)
    v2_altered["_custom_types"]["File@v1"]["fields"]["size"] = "Optional[int]"
    v2_altered["_custom_types"]["File@v1"]["fields"]["location"] = (
        "Optional[Union[dict, list[dict]]]"
    )

    v1_legacy = {
        "file": "File@v1",
        "_custom_types": {
            "File@v1": {
                "source": "str",
                "path": "str",
                "size": "Optional[int]",
                "version": "str",
                "etag": "str",
                "is_latest": "bool",
                "last_modified": "datetime",
                "location": "Union",
                "vtype": "str",
            }
        },
    }

    for label, legacy_schema in (
        ("v2_vtype", v2_vtype),
        ("v2_altered", v2_altered),
        ("v1_legacy", v1_legacy),
    ):
        restored = SignalSchema.deserialize(legacy_schema)
        assert restored.values["file"] is File, label
        assert restored.slice({"file": File}).values["file"] is File, label

    def _read_legacy(file: File) -> tuple[str, bytes]:
        return file.path, file.read()

    # End-to-end dataset read + `.map(fn(file: File))` + `file.read()` on legacy schema.
    for idx, legacy_schema in enumerate((v2_vtype, v2_altered, v1_legacy)):
        ds_name = _uid(f"legacy_file_{idx}")
        dc.read_values(
            file=[File(source=tmp_path.as_uri(), path="legacy.txt")],
            session=test_session,
        ).save(ds_name)
        ds_rec = test_session.catalog.get_dataset(ds_name, versions=None)
        test_session.catalog.metastore.update_dataset_version(
            ds_rec, ds_rec.latest_version, feature_schema=legacy_schema
        )
        loaded = dc.read_dataset(ds_name, session=test_session)
        assert loaded.schema["file"] is File
        assert loaded.map(
            _read_legacy,
            output={"path": str, "bytes": bytes},
        ).to_list("path", "bytes") == [("legacy.txt", b"legacy-bytes")]

    # Nested legacy File@v1 inside a user model preserves the live outer class.
    wrap = _m("FileWrapLegacy", f=(File, ...))
    wrap_saved = SignalSchema({"w": wrap}).serialize()
    wrap_saved["_custom_types"]["File@v1"]["fields"]["vtype"] = "str"
    wrap_saved["_custom_types"]["File@v1"]["fields"]["size"] = "Optional[int]"
    restored_wrap = SignalSchema.deserialize(wrap_saved).values["w"]
    assert restored_wrap is wrap
    assert restored_wrap.model_fields["f"].annotation is File

    # 2. Non-builtin / user-module models (even sharing a builtin name) with an
    # extra or modified field must still reconstruct a synthetic model.
    user_file = create_model(
        "File", __base__=DataModel, __module__="user_models", size=(int, ...)
    )
    user_saved = SignalSchema({"file": user_file}).serialize()
    user_rogue = copy.deepcopy(user_saved)
    user_rogue["_custom_types"]["File@v1"]["fields"]["rogue"] = "str"
    restored_user_rogue = SignalSchema.deserialize(user_rogue).values["file"]
    assert restored_user_rogue is not user_file
    assert "rogue" in restored_user_rogue.model_fields

    user_mod = copy.deepcopy(user_saved)
    user_mod["_custom_types"]["File@v1"]["fields"]["size"] = "str"
    restored_user_mod = SignalSchema.deserialize(user_mod).values["file"]
    assert restored_user_mod is not user_file
    assert restored_user_mod.model_fields["size"].annotation is str

    user_wrap = _m("UserFileWrap", f=(user_file, ...))
    user_wrap_saved = SignalSchema({"w": user_wrap}).serialize()
    user_wrap_saved["_custom_types"]["File@v1"]["fields"]["rogue"] = "str"
    restored_user_wrap = SignalSchema.deserialize(user_wrap_saved).values["w"]
    assert restored_user_wrap is not user_wrap
    assert "rogue" in restored_user_wrap.model_fields["f"].annotation.model_fields


def test_union_after_select_or_gen_dropping_column_does_not_leak_stale_sql_type(
    test_session, fresh_model_store
):
    from datachain.sql.types import String

    src_name = _uid("stale_drop_src")
    dc.read_values(id=[1], code=[123], session=test_session).save(src_name)

    base = dc.read_dataset(src_name, session=test_session)
    dropped_sides = [
        ("select", base.select("id")),
        ("select_except", base.select_except("code")),
        ("gen", base.gen(id=lambda id: [id], output={"id": int})),
    ]
    right = dc.read_values(
        id=[2],
        code=["007"],
        output={"id": int, "code": str | None},
        session=test_session,
    )

    for label, left in dropped_sides:
        for swap in (False, True):
            out_name = _uid(f"stale_drop_{label}_{swap}")
            merged = right.union(left) if swap else left.union(right)
            merged.save(out_name)

            out_rec = test_session.catalog.get_dataset(out_name, versions=None)
            col_sql_type = out_rec.get_version(out_rec.latest_version).schema["code"]
            assert isinstance(col_sql_type, String), (label, swap, col_sql_type)

            loaded = dc.read_dataset(out_name, session=test_session).order_by("id")
            assert loaded.schema["code"] == str | None
            rows = loaded.to_list("id", "code")
            assert rows == [(1, None), (2, "007")], (label, swap, rows)
            assert isinstance(rows[1][1], str) and rows[1][1] == "007"

    # Also verify replacing `code: int` with `code: str | None` via gen()/select().map()
    # does not keep stale Int64 from the source table when unioned with a narrower side.
    narrow_right = dc.read_values(id=[2], output={"id": int}, session=test_session)
    replaced_sides = [
        (
            "gen_replace",
            base.gen(
                lambda id: [(id, "007")],
                output={"id": int, "code": str | None},
            ),
        ),
        (
            "select_map_replace",
            base.select("id").map(code=lambda id: "007", output=str | None),
        ),
    ]
    for label, left in replaced_sides:
        for swap in (False, True):
            out_name = _uid(f"stale_replace_{label}_{swap}")
            (narrow_right.union(left) if swap else left.union(narrow_right)).save(
                out_name
            )
            loaded = dc.read_dataset(out_name, session=test_session).order_by("id")
            rows = loaded.to_list("id", "code")
            assert rows == [(1, "007"), (2, None)], (label, swap, rows)
            assert isinstance(rows[0][1], str) and rows[0][1] == "007"


def test_delta_safe_union_forward_only_and_nested_list_mismatch(
    test_session, fresh_model_store
):
    from datachain.delta import _safe_union

    item_v1 = _m("DeltaListItem", a=(int, ...))
    item_v2 = _m("DeltaListItem", a=(int, ...), req=(str, ...))
    # Additive Optional column combined with breaking nested list field reports both.
    left = dc.read_values(
        id=[1],
        items=[[item_v1(a=1)]],
        output={"id": int, "items": list[item_v1]},
        session=test_session,
    )
    right = dc.read_values(
        id=[2],
        note=["hi"],
        items=[[item_v2(a=2, req="x")]],
        output={"id": int, "note": str | None, "items": list[item_v2]},
        session=test_session,
    )
    with pytest.raises(SchemaDriftError) as excinfo:
        _safe_union(left, right, context="merging the delta output")
    msg = str(excinfo.value)
    assert "note" in msg
    assert "items.req" in msg

    # Dropping a nested Optional field in delta=True also raises SchemaDriftError.
    nested_wide = _m("DeltaNestedDrop", a=(int, ...), opt=(str | None, None))
    nested_narrow = _m("DeltaNestedDrop", a=(int, ...))
    src, res = _uid("delta_nested_drop_src"), _uid("delta_nested_drop_res")
    dc.read_values(id=[1], session=test_session).save(src)
    dc.read_dataset(src, session=test_session, delta=True, delta_on="id").map(
        item=lambda id: nested_wide(a=id, opt="ok"), output=nested_wide
    ).save(res)
    dc.read_values(id=[1, 2], session=test_session).save(src)
    with pytest.raises(SchemaDriftError, match=r"item\.opt"):
        dc.read_dataset(src, session=test_session, delta=True, delta_on="id").map(
            item=lambda id: nested_narrow(a=id), output=nested_narrow
        ).save(res)

    # Dropping an Optional column must raise SchemaDriftError even on early reuse
    # exits: (a) unchanged source and (b) newly added rows filtered out.
    src_e, res_e = _uid("delta_early_src"), _uid("delta_early_res")
    dc.read_values(id=[1], session=test_session).save(src_e)
    dc.read_dataset(src_e, session=test_session, delta=True, delta_on="id").map(
        lambda id: (id * 10, f"n-{id}"), output={"a": int, "note": str | None}
    ).save(res_e)

    # (a) Unchanged source (no changed rows).
    with pytest.raises(SchemaDriftError, match="note"):
        dc.read_dataset(src_e, session=test_session, delta=True, delta_on="id").map(
            a=lambda id: id * 10, output=int
        ).save(res_e)

    # (b) Newly added row filtered out before union.
    dc.read_values(id=[1, 2], session=test_session).save(src_e)
    with pytest.raises(SchemaDriftError, match="note"):
        (
            dc.read_dataset(src_e, session=test_session, delta=True, delta_on="id")
            .filter(dc.C("id") < 2)
            .map(a=lambda id: id * 10, output=int)
            .save(res_e)
        )


def test_union_model_selection_common_base_and_no_alphabetical_fallback(
    test_session, fresh_model_store
):
    # 1. Sibling File subclasses (ImageFile U VideoFile) resolve to common base File
    # in both orders rather than picking alphabetically.
    c_img = _row(test_session, 1, "f", ImageFile(path="a.png"), ImageFile)
    c_vid = _row(test_session, 2, "f", VideoFile(path="b.mp4"), VideoFile)
    for swap, merged in ((False, c_img.union(c_vid)), (True, c_vid.union(c_img))):
        assert merged.schema["f"] is File
        ds_name = _uid(f"img_vid_union_{swap}")
        merged.save(ds_name)
        loaded = dc.read_dataset(ds_name, session=test_session).order_by("id")
        assert loaded.schema["f"] is File
        rows = loaded.to_list("id", "f")
        assert [type(r[1]) for r in rows] == [File, File]
        assert [r[1].path for r in rows] == ["a.png", "b.mp4"]

    # Optional and list forms also resolve to File.
    c_opt_img = _row(test_session, 1, "f", None, ImageFile | None)
    assert c_opt_img.union(c_vid).schema["f"] == File | None
    assert c_vid.union(c_opt_img).schema["f"] == File | None

    c_l_img = _row(test_session, 1, "fs", [ImageFile(path="a.png")], list[ImageFile])
    c_l_vid = _row(test_session, 2, "fs", [VideoFile(path="b.mp4")], list[VideoFile])
    assert c_l_img.union(c_l_vid).schema["fs"] == list[File]
    assert c_l_vid.union(c_l_img).schema["fs"] == list[File]

    # 2. Sibling File subclass with extra optional field cannot coerce ImageFile
    # into VideoWide.
    VideoWide = _m("VideoWide", _base=VideoFile, fps=(float | None, None))  # noqa: N806
    c_vw = _row(test_session, 3, "f", VideoWide(path="c.mp4", fps=30.0), VideoWide)
    with pytest.raises(UnionSchemaMismatchError):
        c_img.union(c_vw)
    with pytest.raises(UnionSchemaMismatchError):
        c_vw.union(c_img)

    # 3. Sibling subclasses of a shared user DataModel base resolve to that base.
    class CommonBase(DataModel):
        x: int

    class SubAlpha(CommonBase):
        pass

    class SubZeta(CommonBase):
        pass

    c_sa = _row(test_session, 1, "m", SubAlpha(x=1), SubAlpha)
    c_sz = _row(test_session, 2, "m", SubZeta(x=2), SubZeta)
    for merged_sub in (c_sa.union(c_sz), c_sz.union(c_sa)):
        assert merged_sub.schema["m"] is CommonBase
        assert merged_sub.order_by("id").to_list("id", "m") == [
            (1, CommonBase(x=1)),
            (2, CommonBase(x=2)),
        ]

    # 4. Unrelated same-shape DataModels are rejected instead of picked alphabetically.
    alpha = _m("UnrelAlpha", x=(int, ...))
    beta = _m("UnrelBeta", x=(int, ...))
    c_a = _row(test_session, 1, "m", alpha(x=1), alpha)
    c_b = _row(test_session, 2, "m", beta(x=2), beta)
    with pytest.raises(UnionSchemaMismatchError, match="UnrelAlpha"):
        c_a.union(c_b)
    with pytest.raises(UnionSchemaMismatchError, match="UnrelBeta"):
        c_b.union(c_a)

    # 5. Redefining a custom File subclass to add an Optional field widens cleanly,
    # both in-memory and after a cold reload (synthetic v1 U live/synthetic v2).
    class CustomFile(File):
        tag: str

    c_cf1 = _row(test_session, 1, "f", CustomFile(path="a.bin", tag="v1"), CustomFile)
    ds_cf1 = _uid("custom_file_v1")
    c_cf1.save(ds_cf1)

    class CustomFile(File):  # type: ignore[no-redef]
        tag: str
        note: str | None = None

    c_cf2 = _row(
        test_session, 2, "f", CustomFile(path="b.bin", tag="v2", note="hi"), CustomFile
    )
    ds_cf2 = _uid("custom_file_v2")
    c_cf2.save(ds_cf2)

    for merged_cf in (c_cf1.union(c_cf2), c_cf2.union(c_cf1)):
        assert merged_cf.schema["f"] is CustomFile
        assert merged_cf.order_by("id").to_list("id", "f.path", "f.tag", "f.note") == [
            (1, "a.bin", "v1", None),
            (2, "b.bin", "v2", "hi"),
        ]

    # Cold reload: synthetic CustomFile_v1 unions with live redefined CustomFile.
    ModelStore.store = {}
    ModelStore.register(CustomFile)
    reloaded_cf1 = dc.read_dataset(ds_cf1, session=test_session)
    assert reloaded_cf1.schema["f"] is not CustomFile
    for merged_cold in (reloaded_cf1.union(c_cf2), c_cf2.union(reloaded_cf1)):
        assert merged_cold.schema["f"] is CustomFile
        assert merged_cold.order_by("id").to_list(
            "id", "f.path", "f.tag", "f.note"
        ) == [
            (1, "a.bin", "v1", None),
            (2, "b.bin", "v2", "hi"),
        ]

    # Cold reload with empty ModelStore: both sides synthetic still widen cleanly.
    ModelStore.store = {}
    synth_cf1 = dc.read_dataset(ds_cf1, session=test_session)
    synth_cf2 = dc.read_dataset(ds_cf2, session=test_session)
    for merged_synth in (synth_cf1.union(synth_cf2), synth_cf2.union(synth_cf1)):
        assert merged_synth.order_by("id").to_list(
            "id", "f.path", "f.tag", "f.note"
        ) == [
            (1, "a.bin", "v1", None),
            (2, "b.bin", "v2", "hi"),
        ]

    # Same logical name across distinct builtin File families is still rejected.
    media_img = _m("SameNameMedia", _base=ImageFile, tag=(str, ...))
    media_vid = _m(
        "SameNameMedia", _base=VideoFile, tag=(str, ...), note=(str | None, None)
    )
    with pytest.raises(UnionSchemaMismatchError):
        _row(test_session, 1, "f", media_img(path="a.png", tag="i"), media_img).union(
            _row(test_session, 2, "f", media_vid(path="b.mp4", tag="v"), media_vid)
        )


def test_union_int_float_error_includes_cast_hint(test_session, fresh_model_store):
    c_int = dc.read_values(id=[1], score=[10], session=test_session)
    c_flt = dc.read_values(id=[2], score=[2.5], session=test_session)

    for left, right, widen in (
        (c_int, c_flt, True),
        (c_flt, c_int, True),
        (c_int, c_flt, False),
    ):
        with pytest.raises(UnionSchemaMismatchError, match=r"func\.cast") as excinfo:
            left.union(right, widen=widen)
        assert ".mutate(score=func.cast('score', float))" in str(excinfo.value)

    # Optional[int] vs float also suggests func.cast.
    c_opt_int = _row(test_session, 1, "score", 10, int | None)
    with pytest.raises(UnionSchemaMismatchError, match=r"func\.cast"):
        c_opt_int.union(c_flt)

    # Nested int vs float field also suggests func.cast.
    m_int = _m("IntFloatM", score=(int, ...))
    m_flt = _m("IntFloatM", score=(float, ...))
    with pytest.raises(UnionSchemaMismatchError, match=r"m\.score.*func\.cast"):
        _row(test_session, 1, "m", m_int(score=1), m_int).union(
            _row(test_session, 2, "m", m_flt(score=1.5), m_flt)
        )

    # Keyword column names fall back to generic func.cast hint (valid Python).
    c_kw_int = dc.read_values(id=[1], **{"class": [1]}, session=test_session)
    c_kw_flt = dc.read_values(id=[2], **{"class": [1.5]}, session=test_session)
    with pytest.raises(UnionSchemaMismatchError) as kw_exc:
        c_kw_int.union(c_kw_flt)
    assert "func.cast(..., float)" in str(kw_exc.value)
    assert ".mutate(class=" not in str(kw_exc.value)

    # Following the hint resolves the union cleanly.
    merged = c_int.mutate(score=func.cast("score", float)).union(c_flt)
    assert merged.order_by("id").to_list("id", "score") == [(1, 10.0), (2, 2.5)]


def test_deserialize_read_order_preserves_required_vs_optional(fresh_model_store):
    req_cls = _m("OrderCheck", x=(int, ...))
    saved_req = SignalSchema({"m": req_cls}).serialize()

    opt_cls = _m("OrderCheck", x=(int | None, None))
    saved_opt = SignalSchema({"m": opt_cls}).serialize()

    # 1. With an explicit modern live class `x: int | None = None`, stored `x: int`
    # must NOT be falsely matched via legacy promotion.
    restored_against_live = SignalSchema.deserialize(saved_req).values["m"]
    assert restored_against_live is not opt_cls
    assert restored_against_live.model_fields["x"].annotation is int

    # 2. With an empty ModelStore (synthetic models), deserialization order must not
    # flip `T` vs `T | None`.
    ModelStore.store = {}
    a_first = SignalSchema.deserialize(saved_opt).values["m"]
    b_second = SignalSchema.deserialize(saved_req).values["m"]
    assert a_first.model_fields["x"].annotation == int | None
    assert b_second.model_fields["x"].annotation is int

    ModelStore.store = {}
    b_first = SignalSchema.deserialize(saved_req).values["m"]
    a_second = SignalSchema.deserialize(saved_opt).values["m"]
    assert b_first.model_fields["x"].annotation is int
    assert a_second.model_fields["x"].annotation == int | None

    # 3. Quoted optional type alias `MaybeInt = int | None; x: "MaybeInt" = None`
    # must NOT falsely match a stored required `x: int` as legacy-promoted.
    alias_req = _m("AliasOrderCheck", x=(int, ...))
    saved_alias_req = SignalSchema({"m": alias_req}).serialize()

    MaybeInt = int | None  # noqa: N806

    class AliasOrderCheck(DataModel):
        x: "MaybeInt" = None

    restored_alias_req = SignalSchema.deserialize(saved_alias_req).values["m"]
    assert restored_alias_req is not AliasOrderCheck
    assert restored_alias_req.model_fields["x"].annotation is int

    # 4. Unresolvable forward-ref / NameError from get_annotations fails closed
    # without raising during deserialization.
    from unittest.mock import patch

    from datachain.lib.signal_schema_compat import _is_legacy_promoted_field

    class ForwardRefCheck(DataModel):
        x: int = None  # type: ignore[assignment]

    assert _is_legacy_promoted_field(
        ForwardRefCheck, "x", ForwardRefCheck.model_fields["x"]
    )
    with patch(
        "datachain.lib.signal_schema_compat.inspect.get_annotations",
        side_effect=NameError("TypeCheckingOnly"),
    ):
        assert not _is_legacy_promoted_field(
            ForwardRefCheck, "x", ForwardRefCheck.model_fields["x"]
        )
    with patch(
        "datachain.lib.signal_schema_compat.inspect.get_annotations",
        return_value={"x": typing.ForwardRef("TypeCheckingOnly")},
    ):
        assert not _is_legacy_promoted_field(
            ForwardRefCheck, "x", ForwardRefCheck.model_fields["x"]
        )
