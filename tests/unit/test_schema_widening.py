import typing
import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal, cast

import pytest
from pydantic import create_model

import datachain as dc
from datachain import func
from datachain.error import SchemaDriftError
from datachain.lib.data_model import DataModel
from datachain.lib.file import File, ImageFile, VideoFile, VideoFragment
from datachain.lib.model_store import ModelStore
from datachain.lib.signal_schema import (
    SignalSchema,
    SignalSchemaError,
    SignalSchemaWarning,
    types_structurally_equal,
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

    lit_old = _m("LitState", state=(Literal["old"], ...))
    lit_saved = SignalSchema({"m": lit_old}).serialize()
    _m("LitState", state=(Literal["new"], ...))
    assert SignalSchema.deserialize(lit_saved).values["m"](state="old").state == "old"

    # Legacy schemas omit `literal_values`; keep registered model classes.
    class LegacyVerdict(DataModel):
        status: Literal["ok", "fail"]

        def is_ok(self) -> bool:
            return self.status == "ok"

    class LegacyWrapper(DataModel):
        verdict: LegacyVerdict

    nested_saved = SignalSchema({"w": LegacyWrapper}).serialize()
    for ct_dict in nested_saved["_custom_types"].values():
        ct_dict.pop("literal_values", None)
    restored_w = SignalSchema.deserialize(nested_saved).values["w"]
    assert restored_w is LegacyWrapper
    assert restored_w(verdict=LegacyVerdict(status="ok")).verdict.is_ok() is True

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
    SignalSchema.deserialize(root_saved)
    assert ModelStore.get("NestedPart", 1) is part_v2


def test_union_widens_and_validates_literal_fields_and_containers(
    test_session, fresh_model_store
):
    assert not types_structurally_equal(Literal["a"], Literal["b"])
    assert not types_structurally_equal(Literal[1], Literal[True])
    assert types_structurally_equal(Literal["a", "b"], Literal["b", "a"])
    assert not types_structurally_equal(list[Literal["a"]], list[Literal["b"]])
    assert not types_structurally_equal(
        dict[str, Literal["a"]], dict[str, Literal["b"]]
    )

    lit_a = _m("LitField", kind=(Literal["a"], ...))
    lit_b = _m("LitField", kind=(Literal["b"], ...))
    lit_str = _m("LitField", kind=(str, ...))
    c1 = _row(test_session, 1, "m", lit_a(kind="a"), lit_a)
    c2 = _row(test_session, 2, "m", lit_b(kind="b"), lit_b)
    c3 = _row(test_session, 3, "m", lit_str(kind="freeform"), lit_str)

    u_lit = c1.union(c2).order_by("id")
    assert u_lit.schema["m"].model_fields["kind"].annotation == Literal["a", "b"]
    assert [(i, m.kind) for i, m in u_lit.to_list("id", "m")] == [(1, "a"), (2, "b")]
    u_str = c1.union(c3).order_by("id")
    assert u_str.schema["m"].model_fields["kind"].annotation is str
    assert [(i, m.kind) for i, m in u_str.to_list("id", "m")] == [
        (1, "a"),
        (3, "freeform"),
    ]

    list_a = _m("LitListField", tags=(list[Literal["a"]], ...))
    list_b = _m("LitListField", tags=(list[Literal["b"]], ...))
    list_int = _m("LitListField", tags=(list[int], ...))
    lc1 = _row(test_session, 1, "m", list_a(tags=["a"]), list_a)
    lu = lc1.union(_row(test_session, 2, "m", list_b(tags=["b"]), list_b)).order_by(
        "id"
    )
    assert lu.schema["m"].model_fields["tags"].annotation == list[Literal["a", "b"]]
    assert [(i, m.tags) for i, m in lu.to_list("id", "m")] == [(1, ["a"]), (2, ["b"])]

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


def test_delta_and_union_with_evolved_literal_and_enum_models(
    test_session, fresh_model_store
):
    class Palette(StrEnum):
        RED = "red"
        BLUE = "blue"

    src, res = _uid("delta_lit_src"), _uid("delta_lit_res")
    dc.read_values(id=[1, 2], session=test_session).save(src)

    shared = {
        "tier": (Literal["free", "pro"] | None, None),
        "tags": (list[Literal["x", "y"]], ...),
        "palette": (dict[str, Palette], ...),
        "score": (float, ...),
    }

    def _save_meta(cls: Any, **kw: Any) -> None:
        dc.read_dataset(src, session=test_session, delta=True, delta_on="id").map(
            meta=lambda id: cls(**kw, score=float(id)), output=cls
        ).save(res)

    meta_v1 = _m("LitEnumMeta", kind=(Literal["cat", "dog"], ...), **shared)
    _save_meta(meta_v1, kind="cat", tier="free", tags=["x"], palette={"p": Palette.RED})

    meta_v2 = _m(
        "LitEnumMeta",
        kind=(Literal["cat", "dog", "bird"], ...),
        **shared,
        color=(str | None, None),
    )
    dc.read_values(id=[1, 2, 3], session=test_session).save(src)
    with pytest.warns(SignalSchemaWarning, match="Palette"):
        _save_meta(
            meta_v2,
            kind="bird",
            tier=None,
            tags=["y"],
            palette={"p": Palette.BLUE},
            color="brown",
        )

    rows = (
        dc.read_dataset(res, version="1.0.1", session=test_session)
        .order_by("id")
        .to_list("id", "meta")
    )
    assert [(i, m.kind, m.tier, m.tags, m.palette, m.color) for i, m in rows] == [
        (1, "cat", "free", ["x"], {"p": Palette.RED}, None),
        (2, "cat", "free", ["x"], {"p": Palette.RED}, None),
        (3, "bird", None, ["y"], {"p": Palette.BLUE}, "brown"),
    ]

    # Deserialized Enum in collection falls back to Any and widens cleanly via union().
    enum_ds = _uid("enum_union_ds")
    enum_v1 = _m("DictEnumEvo", palette=(dict[str, Palette], ...))
    _row(test_session, 1, "m", enum_v1(palette={"p": Palette.RED}), enum_v1).save(
        enum_ds
    )
    enum_v2 = _m(
        "DictEnumEvo", palette=(dict[str, Palette], ...), note=(str | None, None)
    )
    with pytest.warns(SignalSchemaWarning, match="Palette"):
        deser_enum = dc.read_dataset(enum_ds, session=test_session)
    rhs = _row(
        test_session, 2, "m", enum_v2(palette={"p": Palette.BLUE}, note="hi"), enum_v2
    )
    assert [
        (i, m.palette, m.note)
        for i, m in deser_enum.union(rhs).order_by("id").to_list("id", "m")
    ] == [(1, {"p": Palette.RED}, None), (2, {"p": Palette.BLUE}, "hi")]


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
            "tags": "List[int]",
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


def test_union_preserves_none_for_nullable_literal_and_annotated_fields(
    test_session, fresh_model_store
):
    m_v1 = _m("NullableLitMeta", kind=(Literal["a", "b"], ...))
    m_v2 = _m(
        "NullableLitMeta",
        kind=(Literal["a", "b"] | None, None),
        tier=(Literal["free", "pro"] | None, None),
        code=(Literal[1, 2] | None, None),
        flag=(Literal[True] | None, None),
        lit_none=(Literal["x", None], None),  # noqa: PYI061
        kind_or_str=(str | Literal["a"] | None, None),  # noqa: PYI051
        ann=(Annotated[Literal["p", "q"], "doc"] | None, None),
        ann_inner_opt=(Annotated[str | None, "doc"], None),
        opt_tags=(list[Literal["x", "y"] | None] | None, None),
    )

    c1 = _row(test_session, 1, "m", m_v1(kind="a"), m_v1)
    v2_row: dict[str, Any] = {
        "kind": "b",
        "tier": "pro",
        "code": 2,
        "flag": True,
        "lit_none": "x",
        "kind_or_str": "custom",
        "ann": "p",
        "ann_inner_opt": "note",
        "opt_tags": ["x", None],
    }
    c2 = dc.read_values(
        id=[2, 3],
        m=[m_v2(**v2_row), m_v2(opt_tags=[None, "y"])],
        output={"id": int, "m": m_v2},
        session=test_session,
    )

    empty_tags = Array.default_value(test_session.catalog.warehouse.db.dialect)
    for idx, combined in enumerate((c1.union(c2), c2.union(c1))):
        ds_name = _uid(f"nullable_lit_{idx}")
        combined.save(ds_name)
        loaded = dc.read_dataset(ds_name, session=test_session).order_by("id")
        rows = loaded.to_list("id", "m")
        assert [(i, *(getattr(m, f) for f in v2_row)) for i, m in rows] == [
            (1, "a", None, None, None, None, None, None, None, empty_tags),
            (2, *v2_row.values()),
            (3, None, None, None, None, None, None, None, None, [None, "y"]),
        ]
        assert loaded.filter(func.isnone("m.tier")).order_by("id").to_values("id") == [
            1,
            3,
        ]
        assert loaded.group_by(n=func.count("m.tier")).to_values("n") == [1]

    # Delta evolution adding nullable Literal & Annotated keeps None on old rows.
    src, res = _uid("delta_lit_null_src"), _uid("delta_lit_null_res")
    dc.read_values(id=[1], session=test_session).save(src)
    dc.read_dataset(src, session=test_session, delta=True, delta_on="id").map(
        m=lambda id: m_v1(kind="a"), output=m_v1
    ).save(res)
    dc.read_values(id=[1, 2], session=test_session).save(src)
    dc.read_dataset(src, session=test_session, delta=True, delta_on="id").map(
        m=lambda id: m_v2(), output=m_v2
    ).save(res)
    delta_loaded = dc.read_dataset(res, version="1.0.1", session=test_session).order_by(
        "id"
    )
    assert [
        (i, m.kind, m.tier, m.lit_none, m.ann_inner_opt)
        for i, m in delta_loaded.to_list("id", "m")
    ] == [(1, "a", None, None, None), (2, None, None, None, None)]

    # Required Literal under Optional[DataModel] stores real NULL when parent is None.
    opt_ds = _uid("opt_parent_lit")
    dc.read_values(
        id=[1, 2],
        m=[m_v1(kind="a"), None],
        output={"id": int, "m": m_v1 | None},
        session=test_session,
    ).save(opt_ds)
    opt_loaded = dc.read_dataset(opt_ds, session=test_session).order_by("id")
    assert opt_loaded.to_list("id", "m") == [(1, m_v1(kind="a")), (2, None)]
    assert opt_loaded.filter(dc.C("m.kind") == "").count() == 0
    assert opt_loaded.filter(func.isnone("m.kind")).to_values("id") == [2]
