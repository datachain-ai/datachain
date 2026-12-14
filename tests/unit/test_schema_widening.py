import copy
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


def test_union_symmetric_and_deeply_nested_widening(test_session, fresh_model_store):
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
    registered_before = ModelStore.get("SymVideos", 1)
    assert registered_before is videos_b

    cams_v1 = _m("DeepCams", cam_top=(VideoFragment, ...))
    ep_v1 = _m("DeepEpisode", cams=(cams_v1, ...))
    cams_v2 = _m(
        "DeepCams",
        cam_top=(VideoFragment | None, None),
        cam_wrist=(VideoFragment | None, None),
    )
    ep_v2 = _m("DeepEpisode", cams=(cams_v2, ...))

    va = videos_a(cam_top=_video_frag("top_1.mp4"), cam_left=_video_frag("left_1.mp4"))
    vb = videos_b(
        cam_top=_video_frag("top_2.mp4"), cam_right=_video_frag("right_2.mp4")
    )
    chain_a = dc.read_values(
        id=[1],
        videos=[va],
        ep=[ep_v1(cams=cams_v1(cam_top=_video_frag("dtop_1.mp4")))],
        output={"id": int, "videos": videos_a, "ep": ep_v1},
        session=test_session,
    )
    chain_b = dc.read_values(
        id=[2],
        videos=[vb],
        ep=[ep_v2(cams=cams_v2(cam_top=None, cam_wrist=_video_frag("w_2.mp4")))],
        output={"id": int, "videos": videos_b, "ep": ep_v2},
        session=test_session,
    )

    ds_name = _uid("widen_sym_deep")
    chain_a.union(chain_b).save(ds_name)
    assert ModelStore.get("SymVideos", 1) is registered_before

    loaded = dc.read_dataset(ds_name, session=test_session).order_by("id")
    assert set(loaded.schema["videos"].model_fields) == (
        set(videos_a.model_fields) | {"cam_right"}
    )
    (_, v0, e0), (_, v1, e1) = loaded.to_list("id", "videos", "ep")
    assert (v0.cam_left.video.path, v0.cam_right) == ("left_1.mp4", None)
    assert (v1.cam_left, v1.cam_right.video.path) == (None, "right_2.mp4")
    assert (e0.cams.cam_top.video.path, e0.cams.cam_wrist) == ("dtop_1.mp4", None)
    assert (e1.cams.cam_top, e1.cams.cam_wrist.video.path) == (None, "w_2.mp4")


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


def test_synthetic_widened_model_preserves_required_fields_and_hidden_fields(
    test_session, fresh_model_store
):
    m_left = _m("ReqHidden", s=(str, ...), a=(int | None, None))
    m_left._hidden_fields = ["s"]
    m_right = _m("ReqHidden", s=(str, ...), b=(int | None, None))
    m_right._hidden_fields = []

    c1 = _row(test_session, 1, "m", m_left(s="x", a=1), m_left)
    c2 = _row(test_session, 2, "m", m_right(s="y", b=2), m_right)
    unioned = c1.union(c2)
    widened_cls = unioned.schema["m"]
    assert widened_cls.model_fields["s"].is_required()
    assert not widened_cls.model_fields["a"].is_required()
    assert not widened_cls.model_fields["b"].is_required()
    assert "s" in getattr(widened_cls, "_hidden_fields", [])
    assert "m.s" not in unioned.signals_schema.user_signals(include_hidden=False)

    m_sup = _m("ReqHiddenSup", s=(str, ...), a=(int | None, None), b=(int | None, None))
    m_sup._hidden_fields = []
    unioned_sup = c1.union(_row(test_session, 3, "m", m_sup(s="z", a=3, b=4), m_sup))
    assert "s" in getattr(unioned_sup.schema["m"], "_hidden_fields", [])
    assert "m.s" not in unioned_sup.signals_schema.user_signals(include_hidden=False)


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

    part_v1 = _m("NestedPart", a=(int, ...))
    root_saved = SignalSchema({"r": _m("NestedRoot", part=(part_v1, ...))}).serialize()
    part_v2 = _m("NestedPart", a=(int, ...), b=(int, ...))
    ModelStore.register(part_v2)
    restored_root_schema = SignalSchema.deserialize(root_saved)
    assert ModelStore.get("NestedPart", 1) is part_v2
    # Serializing restored parent must not overwrite live child slot, and removing
    # a reconstructed model must not delete the live slot.
    restored_root_schema.serialize()
    assert ModelStore.get("NestedPart", 1) is part_v2
    ModelStore.remove(restored_rv1_schema.values["v"])
    assert ModelStore.get("ReconstView", 1) is rv2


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


def test_union_widened_model_avoids_same_schema_and_sibling_collisions(
    test_session, fresh_model_store
):
    leaf_a = _m("ColLeaf", a=(int | None, None))
    leaf_b = _m("ColLeafB", b=(int | None, None))
    leaf_c = _m("ColLeafC", c=(int | None, None))
    o1_a = _m("OuterOne", leaf=(leaf_a, ...))
    o1_b = _m("OuterOne", leaf=(leaf_b, ...))
    o2_a = _m("OuterTwo", leaf=(leaf_a, ...))
    o2_c = _m("OuterTwo", leaf=(leaf_c, ...))

    left = dc.read_values(
        id=[1],
        m=[leaf_a(a=5)],
        keep=[leaf_a(a=9)],
        o1=[o1_a(leaf=leaf_a(a=1))],
        o2=[o2_a(leaf=leaf_a(a=2))],
        output={"id": int, "m": leaf_a, "keep": leaf_a, "o1": o1_a, "o2": o2_a},
        session=test_session,
    )
    right = dc.read_values(
        id=[2],
        m=[leaf_b(b=6)],
        keep=[leaf_a(a=10)],
        o1=[o1_b(leaf=leaf_b(b=3))],
        o2=[o2_c(leaf=leaf_c(c=4))],
        output={"id": int, "m": leaf_b, "keep": leaf_a, "o1": o1_b, "o2": o2_c},
        session=test_session,
    )

    ds_name = _uid("widen_no_collision")
    left.union(right).save(ds_name)
    ModelStore.store = {}
    cols = (
        "id",
        "m.a",
        "m.b",
        "keep.a",
        "o1.leaf.a",
        "o1.leaf.b",
        "o2.leaf.a",
        "o2.leaf.c",
    )
    assert dc.read_dataset(ds_name, session=test_session).order_by("id").to_list(
        *cols
    ) == [(1, 5, None, 9, 1, None, 2, None), (2, None, 6, 10, None, 3, None, 4)]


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
        tags: list[int] | None = None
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
        pet=(LegacyDog | None, None),
        choice=(int | str | None, None),
    )
    for field_name, legacy_val in (
        ("pet", ModelStore.get_name(LegacyDog)),
        ("choice", "Union[int, str]"),
    ):
        opt_saved = SignalSchema({"h": opt_holder}).serialize()
        opt_saved["_custom_types"][ModelStore.get_name(opt_holder)]["fields"][
            field_name
        ] = legacy_val
        assert SignalSchema.deserialize(opt_saved).values["h"] is not opt_holder

    conflict_a = _m("LegacyConflict", note=(str, ...))
    conflict_b = _m("LegacyConflict", note=(str | None, None))
    with pytest.raises(SignalSchemaError, match="conflicting definitions"):
        SignalSchema({"a": conflict_a, "b": conflict_b}).serialize()


def test_union_widened_file_subclasses_preserve_file_base(
    test_session, tmp_path, fresh_model_store
):
    FileA = _m("FileA", _base=File, a=(str | None, None))  # noqa: N806
    FileB = _m("FileB", _base=File, b=(str | None, None))  # noqa: N806
    ImgA = _m("ImgA", _base=ImageFile, tag_a=(str | None, None))  # noqa: N806
    ImgB = _m("ImgB", _base=ImageFile, tag_b=(str | None, None))  # noqa: N806

    (tmp_path / "one.txt").write_text("hello")
    (tmp_path / "two.txt").write_text("world")
    src = tmp_path.as_uri()

    left = dc.read_values(
        id=[1],
        f=[FileA(source=src, path="one.txt", a="alpha")],
        img=[ImgA(source=src, path="one.txt", tag_a="x")],
        output={"id": int, "f": FileA, "img": ImgA},
        session=test_session,
    )
    right = dc.read_values(
        id=[2],
        f=[FileB(source=src, path="two.txt", b="beta")],
        img=[ImgB(source=src, path="two.txt", tag_b="y")],
        output={"id": int, "f": FileB, "img": ImgB},
        session=test_session,
    )

    unioned = left.union(right)
    assert issubclass(unioned.schema["f"], File)
    assert issubclass(unioned.schema["img"], ImageFile)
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
        (i, f.read(), f.a, f.b, img.tag_a, img.tag_b)
        for i, f, img in loaded.to_list("id", "f", "img")
    ] == [
        (1, b"hello", "alpha", None, "x", None),
        (2, b"world", None, "beta", None, "y"),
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
    # 1. Cross-column name conflict in union output still saves cleanly.
    obj_v1 = _m("CrossObj", x=(int, ...))
    keep_m = _m("CrossKeep", x=(int, ...))
    obj_v2 = _m("CrossObj", x=(int, ...), note=(str | None, None))
    left_cc = dc.read_values(
        id=[1],
        keep=[obj_v1(x=1)],
        evolve=[obj_v1(x=1)],
        output={"id": int, "keep": obj_v1, "evolve": obj_v1},
        session=test_session,
    )
    right_cc = dc.read_values(
        id=[2],
        keep=[keep_m(x=2)],
        evolve=[obj_v2(x=2, note="hi")],
        output={"id": int, "keep": keep_m, "evolve": obj_v2},
        session=test_session,
    )
    cc_ds = _uid("cross_col_save")
    left_cc.union(right_cc).save(cc_ds)
    assert len(dc.read_dataset(cc_ds, session=test_session).to_list("id")) == 2

    # 2. Collection element additive nullable fields default to None (not required / 7).
    pet_narrow = _m("CollOptPet", x=(int, ...))
    pet_req_opt = _m("CollOptPet", x=(int, ...), age=(int | None, ...))
    pet_def7 = _m("CollOptPet", x=(int, ...), age=(int | None, 7))
    for wide_pet in (pet_req_opt, pet_def7):
        merged_coll = _row(
            test_session, 1, "pets", [pet_narrow(x=1)], list[pet_narrow]
        ).union(_row(test_session, 2, "pets", [wide_pet(x=2, age=5)], list[wide_pet]))
        rows = merged_coll.order_by("id").to_list("id", "pets")
        assert [(i, p[0].x, p[0].age) for i, p in rows] == [(1, 1, None), (2, 2, 5)]

    # 3. dict[str, Any] preserves Any instead of narrowing to int.
    m_any = _m("AnyMap", attrs=(dict[str, Any], ...))
    m_int = _m("AnyMap", attrs=(dict[str, int], ...))
    merged_any = _row(test_session, 1, "m", m_any(attrs={"k": "old"}), m_any).union(
        _row(test_session, 2, "m", m_int(attrs={"k": 1}), m_int)
    )
    assert [(i, m.attrs) for i, m in merged_any.order_by("id").to_list("id", "m")] == [
        (1, {"k": "old"}),
        (2, {"k": 1}),
    ]

    # 4. Optional[A] union Optional[B] rewrites non-null _type_tag and preserves NULL.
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

    # 5. Incompatible File added-field ownership is rejected.
    class OverrideDeletedFile(File):
        is_deleted: bool = False  # type: ignore[assignment]

    class InheritedDeletedWideFile(File):
        extra: str | None = None

    with pytest.raises(UnionSchemaMismatchError, match="Incompatible File field"):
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

    # 6. Changed shared defaults yield distinct widened defaults.
    d_a7 = _m("DefSharedA", k=(int, 7), a=(str | None, None))
    d_b7 = _m("DefSharedB", k=(int, 7), b=(str | None, None))
    w7 = (
        _row(test_session, 1, "m", d_a7(), d_a7)
        .union(_row(test_session, 2, "m", d_b7(), d_b7))
        .schema["m"]
    )
    d_a42 = _m("DefSharedA", k=(int, 42), a=(str | None, None))
    d_b42 = _m("DefSharedB", k=(int, 42), b=(str | None, None))
    w42 = (
        _row(test_session, 1, "m", d_a42(), d_a42)
        .union(_row(test_session, 2, "m", d_b42(), d_b42))
        .schema["m"]
    )
    assert w7().k == 7 and w42().k == 42

    # 7. SQLite ASCII case-folding keeps Unicode street/strasse distinct.
    u_chain = dc.read_values(straße=[1], strasse=[2], session=test_session)
    assert len(u_chain.union(u_chain).to_list("straße", "strasse")) == 2

    # 8. Legacy File md5 alignment validates sibling drift and additive Optionals.
    w_str = _m("LegWrapStr", f=(File, ...), score=(str, ...))
    w_int = _m("LegWrapInt", f=(File, ...), score=(int, ...))
    w_note = _m("LegWrapNote", f=(File, ...), score=(str, ...), note=(str | None, None))
    legacy_wrap = _row(
        test_session, 1, "p", w_str(f=File(path="a.txt"), score="abc"), w_str
    ).select_except("p.f.md5")
    legacy_wrap.schema["p"].model_fields["f"].annotation._excluded_file_fields = ()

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


def test_union_widens_versioned_compat_models_v1_and_v2(
    test_session, fresh_model_store
):
    from pydantic import BaseModel, Field

    class McapSliceV1(DataModel):
        _version: typing.ClassVar[int] = 1
        _modelstore_base_name: typing.ClassVar[str] = "CompatSlice"

        path: str
        start: int
        topics: list[str] = Field(default_factory=list)

    class McapSliceV2(DataModel):
        _version: typing.ClassVar[int] = 2
        _modelstore_base_name: typing.ClassVar[str] = "CompatSlice"
        _compat_versions: typing.ClassVar[tuple[type[DataModel], ...]] = (McapSliceV1,)

        path: str
        start: int
        topics: list[str] = Field(default_factory=list)
        allow_full_scan: bool = False
        note: str | None = None

    c_v1 = dc.read_values(
        id=[1],
        mcap=[McapSliceV1(path="a.mcap", start=10, topics=["/imu"])],
        opt_mcap=[None],
        slices=[[McapSliceV1(path="a.mcap", start=10)]],
        output={
            "id": int,
            "mcap": McapSliceV1,
            "opt_mcap": McapSliceV1 | None,
            "slices": list[McapSliceV1],
        },
        session=test_session,
    )
    c_v2 = dc.read_values(
        id=[2],
        mcap=[
            McapSliceV2(
                path="b.mcap",
                start=20,
                topics=["/cam"],
                allow_full_scan=True,
                note="full",
            )
        ],
        opt_mcap=[McapSliceV2(path="b_opt.mcap", start=30, allow_full_scan=True)],
        slices=[[McapSliceV2(path="b.mcap", start=20, allow_full_scan=True)]],
        output={
            "id": int,
            "mcap": McapSliceV2,
            "opt_mcap": McapSliceV2 | None,
            "slices": list[McapSliceV2],
        },
        session=test_session,
    )

    with pytest.raises(UnionSchemaMismatchError):
        c_v1.union(c_v2, widen=False)

    for swap in (False, True):
        unioned = c_v2.union(c_v1) if swap else c_v1.union(c_v2)
        assert unioned.schema["mcap"] is McapSliceV2
        assert unioned.schema["opt_mcap"] == McapSliceV2 | None
        assert unioned.schema["slices"] == list[McapSliceV2]

        ds_name = _uid(f"compat_slice_{swap}")
        unioned.save(ds_name)
        rows = (
            dc.read_dataset(ds_name, session=test_session)
            .order_by("id")
            .to_list("id", "mcap", "opt_mcap", "slices")
        )
        assert [(r[0], r[1].allow_full_scan, r[1].note) for r in rows] == [
            (1, False, None),
            (2, True, "full"),
        ]
        assert rows[0][2] is None
        assert rows[1][2] is not None and rows[1][2].allow_full_scan is True
        assert [s.allow_full_scan for s in rows[0][3]] == [False]
        assert [s.allow_full_scan for s in rows[1][3]] == [True]

    # Plain BaseModel versioned models (Usage@v0 / @v1 vs @v2) promote cleanly too,
    # including reconstructed synthetic @v1 after clearing ModelStore.
    class UsageV0(BaseModel):
        _modelstore_base_name: typing.ClassVar[str] = "CompatUsage"
        input_tokens: int = 0
        output_tokens: int = 0

    class UsageV1(BaseModel):
        _version: typing.ClassVar[int] = 1
        _modelstore_base_name: typing.ClassVar[str] = "CompatUsage"
        input_tokens: int = 0
        output_tokens: int = 0
        model: str = ""

    class UsageV2(BaseModel):
        _version: typing.ClassVar[int] = 2
        _modelstore_base_name: typing.ClassVar[str] = "CompatUsage"
        _compat_versions: typing.ClassVar[tuple[type[BaseModel], ...]] = (UsageV1,)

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
    u0_chain = _row(
        test_session, 0, "usage", UsageV0(input_tokens=3, output_tokens=2), UsageV0
    )

    merged_u = u1_loaded.union(u2_chain).union(u0_chain).order_by("id")
    assert merged_u.schema["usage"] is UsageV2
    assert [
        (i, u.input_tokens, u.model, u.cache_read_tokens, u.cost_usd)
        for i, u in merged_u.to_list("id", "usage")
    ] == [
        (0, 3, "", None, None),
        (1, 10, "gpt-4o", None, None),
        (2, 20, "claude", 4, 0.01),
    ]

    # Negative guards: required fields, incompatible types, or unrelated models fail.
    class UsageV2Req(BaseModel):
        _version: typing.ClassVar[int] = 2
        _modelstore_base_name: typing.ClassVar[str] = "CompatUsage"
        _compat_versions: typing.ClassVar[tuple[type[BaseModel], ...]] = (UsageV1,)
        input_tokens: int = 0
        output_tokens: int = 0
        model: str = ""
        required_new: int

    with pytest.raises(UnionSchemaMismatchError, match=r"usage\.required_new"):
        u1_loaded.union(
            _row(
                test_session,
                3,
                "usage",
                UsageV2Req(required_new=1),
                UsageV2Req,
            )
        )

    class UnrelatedOther(DataModel):
        path: str
        start: int
        topics: list[str] = Field(default_factory=list)
        allow_full_scan: bool = False

    with pytest.raises(UnionSchemaMismatchError, match=r"mcap\.allow_full_scan"):
        c_v1.select("id", "mcap").union(
            _row(
                test_session,
                4,
                "mcap",
                UnrelatedOther(path="c.mcap", start=1),
                UnrelatedOther,
            )
        )


def test_p0_p1_delta_save_reconstructed_req_and_nullable_columns(
    test_session, fresh_model_store
):
    from pydantic import BaseModel

    # 1. Delta save persists widened result_ds schema (not narrower input schema).
    src, res = _uid("delta_wide_src"), _uid("delta_wide_res")
    dc.read_values(id=[1], session=test_session).save(src)
    dc.read_dataset(src, session=test_session, delta=True, delta_on="id").map(
        lambda id: (id * 10, "kept"),
        output={"a": int, "note": str | None},
    ).save(res)

    dc.read_values(id=[1, 2], session=test_session).save(src)
    saved_v2 = (
        dc.read_dataset(src, session=test_session, delta=True, delta_on="id")
        .map(a=lambda id: id * 10, output=int)
        .save(res)
    )
    assert "note" in saved_v2.schema
    assert saved_v2.order_by("id").to_list("id", "a", "note") == [
        (1, 10, "kept"),
        (2, 20, None),
    ]
    reloaded = dc.read_dataset(res, session=test_session)
    assert reloaded.order_by("id").to_list("id", "a", "note") == [
        (1, 10, "kept"),
        (2, 20, None),
    ]
    dc.read_values(id=[1, 2, 3], session=test_session).save(src)
    saved_v3 = (
        dc.read_dataset(src, session=test_session, delta=True, delta_on="id")
        .map(a=lambda id: id * 10, output=int)
        .save(res)
    )
    assert saved_v3.order_by("id").to_list("id", "a", "note") == [
        (1, 10, "kept"),
        (2, 20, None),
        (3, 30, None),
    ]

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

    # 3. Guarded compat defaults and list[int] U list[int | None] keep dc_nullable=True.
    class GuardV1(DataModel):
        _version: typing.ClassVar[int] = 1
        _modelstore_base_name: typing.ClassVar[str] = "GuardNull"
        x: int

    class GuardV2(DataModel):
        _version: typing.ClassVar[int] = 2
        _modelstore_base_name: typing.ClassVar[str] = "GuardNull"
        x: int
        flag: bool = False

    c_gv1 = dc.read_values(
        id=[1, 2],
        opt=[GuardV1(x=1), None],
        output={"id": int, "opt": GuardV1 | None},
        session=test_session,
    )
    c_gv2 = dc.read_values(
        id=[3],
        opt=[GuardV2(x=3, flag=True)],
        output={"id": int, "opt": GuardV2 | None},
        session=test_session,
    )
    for merged_g in (c_gv1.union(c_gv2), c_gv2.union(c_gv1)):
        cols_by_name = {c.name: c for c in merged_g._query.apply_steps().columns}
        assert cols_by_name["opt__flag"].type.dc_nullable is True

    c_lint = dc.read_values(xs=[[1, 2]], output={"xs": list[int]}, session=test_session)
    c_lopt = dc.read_values(
        xs=[[None, 3]], output={"xs": list[int | None]}, session=test_session
    )
    for merged_l in (c_lint.union(c_lopt), c_lopt.union(c_lint)):
        cols_by_name = {c.name: c for c in merged_l._query.apply_steps().columns}
        assert cols_by_name["xs"].type.item_type.dc_nullable is True

    # 4. Re-running union() after cold-reloading its saved widened model succeeds.
    ma = _m("ReloadWideA", x=(int, ...), a=(str | None, None))
    mb = _m("ReloadWideB", x=(int, ...), b=(str | None, None))
    ds_rw = _uid("reload_wide")
    _row(test_session, 1, "m", ma(x=1, a="a"), ma).union(
        _row(test_session, 2, "m", mb(x=2, b="b"), mb)
    ).save(ds_rw)
    ModelStore.store = {}
    dc.read_dataset(ds_rw, session=test_session)
    re_merged = _row(test_session, 3, "m", ma(x=3), ma).union(
        _row(test_session, 4, "m", mb(x=4), mb)
    )
    assert [r[0] for r in re_merged.order_by("id").to_list("id")] == [3, 4]

    # 5. User-defined _modelstore_base_name replaces synthetic stub, and plain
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
    SignalSchema({"o": OuterPlain}).serialize()
    assert ModelStore.get("WrapChild", 1) is inner_v2


def test_p1_conflicts_codecs_legacy_empty_tag_and_collection_cold_reload(
    test_session, fresh_model_store
):
    from types import SimpleNamespace

    from datachain.lib.dc.schema_widening import _UnionSchemaWidener
    from datachain.sql.types import JSON, Binary, DateTime

    # 1. Cross-column / one-sided Optional / T-vs-Optional model conflicts save cleanly.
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
    ds_c1 = _uid("cross_one_sided")
    c_l1.union(c_r1).save(ds_c1)
    assert len(dc.read_dataset(ds_c1, session=test_session).to_list("id")) == 2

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
    ds_tw = _uid("cross_twins")
    c_ta.union(c_tb).save(ds_tw)
    tw_rows = (
        dc.read_dataset(ds_tw, session=test_session)
        .order_by("id")
        .to_list("id", "leftonly", "rightonly")
    )
    assert (tw_rows[0][1].a, tw_rows[0][2]) == (1, None)
    assert (tw_rows[1][1], tw_rows[1][2].b) == (None, "z")

    # 2. Array(JSON) default (tuple[int, float]) round-trips on SQLite + CH encoding.
    class TupV1(DataModel):
        _version: typing.ClassVar[int] = 1
        _modelstore_base_name: typing.ClassVar[str] = "TupCompat"
        x: int

    class TupV2(DataModel):
        _version: typing.ClassVar[int] = 2
        _modelstore_base_name: typing.ClassVar[str] = "TupCompat"
        x: int
        pair: tuple[int, float] = (1, 2.5)

    ds_tup = _uid("tup_compat")
    _row(test_session, 1, "m", TupV1(x=1), TupV1).union(
        _row(test_session, 2, "m", TupV2(x=2, pair=(3, 4.5)), TupV2)
    ).save(ds_tup)
    assert [
        (i, m.pair)
        for i, m in dc.read_dataset(ds_tup, session=test_session)
        .order_by("id")
        .to_list("id", "m")
    ] == [(1, (1, 2.5)), (2, (3, 4.5))]

    ch_w = _UnionSchemaWidener(SimpleNamespace(name="clickhouse"))
    assert ch_w._default_literal_expr({"a": 3}, JSON()).value == '{"a":3}'
    assert ch_w._default_literal_expr([{"x": 3}], Array(JSON())).value == ['{"x":3}']
    bin_sql = str(ch_w._default_literal_expr(b"\xff\x00", Binary()))
    assert "unhex" in bin_sql.lower()
    dt_expr = ch_w._default_literal_expr(
        datetime(2025, 1, 2, 3, 4, 5, 987654, tzinfo=UTC), DateTime()
    )
    assert dt_expr.clause.value == "2025-01-02 03:04:05.987654"

    # 3. Compat defaults inside list[Model] & dict[str, Model] survive cold reload.
    class CollVer1(DataModel):
        _version: typing.ClassVar[int] = 1
        _modelstore_base_name: typing.ClassVar[str] = "ColdColl"
        x: int

    class CollVer2(DataModel):
        _version: typing.ClassVar[int] = 2
        _modelstore_base_name: typing.ClassVar[str] = "ColdColl"
        x: int
        limit: int = 17
        flag: bool = False

    ds_cc = _uid("cold_coll")
    dc.read_values(
        id=[1],
        items=[[CollVer1(x=1)]],
        by_k=[{"a": CollVer1(x=2)}],
        output={"id": int, "items": list[CollVer1], "by_k": dict[str, CollVer1]},
        session=test_session,
    ).union(
        dc.read_values(
            id=[2],
            items=[[CollVer2(x=3, limit=99, flag=True)]],
            by_k=[{"b": CollVer2(x=4, limit=88, flag=True)}],
            output={"id": int, "items": list[CollVer2], "by_k": dict[str, CollVer2]},
            session=test_session,
        )
    ).save(ds_cc)
    ModelStore.store = {}
    cc_rows = (
        dc.read_dataset(ds_cc, session=test_session)
        .order_by("id")
        .to_list("id", "items", "by_k")
    )
    assert (cc_rows[0][1][0].limit, cc_rows[0][1][0].flag) == (17, False)
    assert (cc_rows[0][2]["a"].limit, cc_rows[0][2]["a"].flag) == (17, False)
    assert (cc_rows[1][1][0].limit, cc_rows[1][1][0].flag) == (99, True)

    # 4. Legacy empty-string _type_tag stays None across Optional[A] U Optional[B].
    import sqlalchemy as sa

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
    tbl = wh.get_table(wh.dataset_table_name(ds_rec, ds_rec.latest_version))
    wh.db.execute(sa.update(tbl).where(tbl.c.id == 2).values(f___type_tag=""))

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
