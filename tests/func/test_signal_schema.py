import copy
import uuid

import pytest
from pydantic import Field

import datachain as dc
from datachain import DataModel, func
from datachain.lib.model_store import ModelStore
from datachain.lib.utils import DataChainColumnError


@pytest.mark.parametrize(
    "format, data, prefix",
    [
        ("json", '[{"xY": 1, "xy": 2}]', "json"),
        ("jsonl", '{"item": {"xy": 1, "xY": 2}}\n', "jsonl.item"),
    ],
)
def test_read_json_rejects_columns_differing_only_by_case(
    tmp_dir, test_session, format, data, prefix
):
    path = tmp_dir / f"input.{format}"
    path.write_text(data)

    with pytest.raises(DataChainColumnError, match="only by case") as exc:
        dc.read_json(path, format=format, session=test_session)

    assert f"{prefix}.xY" in str(exc.value)
    assert f"{prefix}.xy" in str(exc.value)


def test_read_json_allows_case_variants_under_different_parents(tmp_dir, test_session):
    path = tmp_dir / "input.json"
    path.write_text('{"left": {"xY": 1}, "right": {"xy": 2}}')

    chain = dc.read_json(path, session=test_session)

    assert chain.to_list("json.left.xY", "json.right.xy") == [(1, 2)]


def test_read_json_disambiguates_keys_with_a_field_alias(tmp_dir, test_session):
    class Record(DataModel):
        original: int = Field(validation_alias="xY")
        xy: int

    path = tmp_dir / "input.json"
    path.write_text('{"xY": 1, "xy": 2}')

    chain = dc.read_json(path, spec=Record, session=test_session)

    assert chain.to_list("json.original", "json.xy") == [(1, 2)]


def test_read_json_rejects_system_column_collision(tmp_dir, test_session):
    path = tmp_dir / "input.json"
    path.write_text('{"id": 1}')

    with pytest.raises(DataChainColumnError, match=r"SYS\.id.*sys\.id"):
        dc.read_json(path, column="SYS", session=test_session)


@pytest.mark.parametrize(
    "name, other, reason",
    [("xy", "xY", "only by case"), ("SYS__rand", "sys.rand", "reserved system column")],
)
@pytest.mark.parametrize("reader", ["values", "records"])
def test_read_rejects_case_collisions(test_session, reader, name, other, reason):
    row = {"xY": 1, name: 2}
    with pytest.raises(DataChainColumnError, match=reason) as exc:
        if reader == "values":
            dc.read_values(session=test_session, **{k: [v] for k, v in row.items()})
        else:
            dc.read_records(row, schema=dict.fromkeys(row, int), session=test_session)

    assert name in str(exc.value)
    assert other in str(exc.value)


def test_read_values_preserves_distinct_non_ascii_columns(test_session):
    chain = dc.read_values(session=test_session, Ä=[1], ä=[2])
    assert chain.to_records() == [{"Ä": 1, "ä": 2}]


def test_read_values_preserves_literal_underscores(test_session):
    chain = dc.read_values(a____b=[1], a__B=[2], x__=[3], X=[4], session=test_session)
    assert chain.to_records() == [{"a____b": 1, "a__B": 2, "x__": 3, "X": 4}]


def test_read_values_wrapped_columns_keep_both_normalized_values(test_session):
    chain = dc.read_values(xY=[1], xy=[2], column="row", session=test_session)
    assert chain.to_list("row.c0_xy", "row.xy") == [(1, 2)]


@pytest.mark.parametrize(
    "operation",
    [
        lambda c: c.map(xY=lambda xy: xy + 1, output=int),
        lambda c: c.batch_map(xY=lambda xy: [x + 1 for x in xy], batch=1, output=int),
        lambda c: c.mutate(xY=dc.C("xy") + 1),
        lambda c: c.select(xY=dc.C("xy") + 1),
        lambda c: c.distinct(xY=dc.C("xy") + 1),
        lambda c: c.group_by(xY=func.count(), partition_by="xy"),
    ],
    ids=["map", "batch_map", "mutate", "select", "distinct", "group_by"],
)
def test_reject_case_collision_with_existing_column(test_session, operation):
    chain = dc.read_values(xy=[10], session=test_session)
    with pytest.raises(DataChainColumnError, match=r"xY.*xy.*only by case"):
        operation(chain)


def test_mutate_allows_case_only_rename(test_session):
    chain = dc.read_values(xy=[10], session=test_session).mutate(xY=dc.C("xy"))
    assert chain.to_records() == [{"xY": 10}]


def test_merge_renames_case_collision_and_skips_taken_names(test_session):
    left = dc.read_values(id=[1], xY=[10], RIGHT_XY=[30], session=test_session)
    right = dc.read_values(id=[1], xy=[20], session=test_session)
    merged = left.merge(right, on="id")
    assert merged.to_list("xY", "right_xy_1", "RIGHT_XY") == [(10, 20, 30)]


def test_partial_collision_on_dataset_reload(test_session):
    """
    Simulate two runs:
    1) Create and save a dataset whose schema includes a partial of Info
       (partition by info.a).
    2) Reset the ModelStore, then create a different partial with the same
       generated name (partition by info.b), and finally read the saved
       dataset back.

    If partial names collide without structural checks, the dataset
    deserialization will reuse the incompatible partial, causing a schema
    mismatch.
    """

    class Info(DataModel):
        a: int
        b: str

    def make_chain():
        return dc.read_values(a=[1, 2], b=["x", "y"], session=test_session).map(
            lambda a, b: Info(a=a, b=b), params=["a", "b"], output={"info": Info}
        )

    # Preserve and restore ModelStore across the test to avoid leaking state.
    original_store = copy.deepcopy(ModelStore.store)
    try:
        # First run: build and save dataset using a partial on info.a.
        ModelStore.store = {}
        ds_name = f"partial-collision-{uuid.uuid4()}"
        make_chain().group_by(cnt=func.count(), partition_by="info.a").save(ds_name)

        partials_run1 = []
        for name, versions in ModelStore.store.items():
            if name.startswith("InfoPartial_"):
                partials_run1.extend(versions.values())
        assert len(partials_run1) == 2
        assert all(set(p.model_fields.keys()) == {"a"} for p in partials_run1)

        # Second run: reset registry and create a different partial with the
        # same base name but a different structure (partition by info.b).
        ModelStore.store = {}
        make_chain().group_by(cnt=func.count(), partition_by="info.b")

        # Now read back the saved dataset; it should bring in the original
        # partial definition and register it in ModelStore.
        dc.read_dataset(ds_name, session=test_session)

        partials = {
            name: model
            for name, versions in ModelStore.store.items()
            if name.startswith("InfoPartial_")
            for model in versions.values()
        }

        # There should be two distinct partial bases (info.a and info.b) registered
        # after reading the dataset.
        fields_by_base: dict[str, set[str]] = {}
        for name, model in partials.items():
            base = name.removesuffix("_v1")
            fields_by_base.setdefault(base, set()).update(model.model_fields.keys())

        assert len(fields_by_base) == 2
        actual_fields = sorted(
            tuple(sorted(fields)) for fields in fields_by_base.values()
        )
        assert actual_fields == [("a",), ("b",)]
    finally:
        ModelStore.store = original_store
