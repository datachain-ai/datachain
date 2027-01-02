"""Pipelines that work on main and must keep working with the compiled schema graph."""

from typing import Literal

import pytest
import sqlalchemy as sa

import datachain as dc
from datachain import C, DataModel, File, func
from datachain.lib.signal_schema import SignalResolvingTypeError
from datachain.lib.utils import DataChainParamsError


class Box(DataModel):
    label: str
    score: float | None = None


class Score(DataModel):
    a: int
    b: int


class Check(DataModel):
    name: str
    status: Literal["pass", "fail"]


class Pose(DataModel):
    width: int
    note: str | None = None


def test_diff_with_deleted_rows_keeps_the_file_type(test_session):
    before = dc.read_values(
        file=[File(path="b.txt")],
        output={"file": File | None},
        session=test_session,
    )
    after = dc.read_values(
        file=[File(path="b.txt"), File(path="c.txt")], session=test_session
    )
    changes = after.diff(before, on=["file.source", "file.path"], status_col="change")
    assert changes.schema["file"] is File
    assert "c.txt" in changes.map(name=lambda file: file.path).to_values("name")


def test_diff_required_left_key_against_optional_right_key_promotes_key(test_session):
    old = dc.read_values(
        key=[Score(a=1, b=2), None],
        output={"key": Score | None},
        session=test_session,
    )
    new = dc.read_values(
        key=[Score(a=1, b=2)],
        output={"key": Score},
        session=test_session,
    )
    changes = new.diff(old, on="key", same=True, status_col="st").order_by("st")
    assert changes.schema["key"] == Score | None
    assert changes.to_list("st", "key") == [("D", None), ("S", Score(a=1, b=2))]


@pytest.mark.parametrize(
    "expr",
    (
        lambda: func.ifnone(sa.func.round(C("score"), 2), 0),
        lambda: func.coalesce(sa.func.abs(C("score")), C("id")),
        lambda: func.ifelse(C("id") < 3, sa.func.round(C("score"), 2), 0),
    ),
    ids=["ifnone", "coalesce", "ifelse"],
)
def test_untyped_sql_function_is_not_cast_to_int(test_session, expr):
    chain = dc.read_values(id=[1, 2], score=[0.874, 2.96], session=test_session)
    with pytest.raises(DataChainParamsError, match="type"):
        chain.mutate(r=expr())


def test_case_over_list_without_else_raises(test_session):
    chain = dc.read_values(id=[1, 2], xs=[[1], [2]], session=test_session)
    with pytest.raises(ValueError, match="else_"):
        chain.mutate(out=sa.case((C("id") == 1, C("xs"))))


def test_filter_rejects_plain_string_column_name(test_session):
    chain = dc.read_values(size=[0, 1], session=test_session)
    with pytest.raises(SignalResolvingTypeError, match="column expressions such as"):
        chain.filter("size")


@pytest.mark.parametrize("side", ("left", "right", "both"))
def test_merge_on_expression_of_either_chain(test_session, side):
    left = dc.read_values(k=["a", "b"], n=[1, 2], session=test_session)
    right = dc.read_values(k=["B", "c"], m=[3, 4], session=test_session)
    lk, rk = (func.string.replace(ds.c("k"), "B", "b") for ds in (left, right))
    on = {"left": lk, "right": rk, "both": lk == rk}[side]
    assert left.merge(right, on=on, inner=True).to_list("n", "m") == [(2, 3)]


def test_count_optional_boxes_by_their_label(test_session):
    chain = dc.read_values(
        box=[Box(label="a"), None, Box(label="a")],
        output={"box": Box | None},
        session=test_session,
    )
    counts = chain.group_by(partition_by="box.label", n=func.count("box"))
    assert sorted(counts.to_list("box.label", "n"), key=str) == [("a", 2), (None, 0)]


def test_group_by_optional_field_with_derived_column_only(test_session):
    chain = dc.read_values(
        pose=[Pose(width=1), Pose(width=1), None],
        output={"pose": Pose | None},
        session=test_session,
    )
    groups = chain.group_by(partition_by="pose.width", twice=C("pose.width") * 2)
    rows = {(pose and pose.width, twice) for pose, twice in groups.to_list()}
    assert rows == {(1, 2), (None, None)}


@pytest.mark.parametrize("agg", ("max", "any_value", "collect"))
def test_append_todays_literal_aggregate_to_history(test_session, agg):
    def daily():
        checks = dc.read_values(
            check=[Check(name="a", status="pass")], session=test_session
        )
        return checks.group_by(
            partition_by="check.name", worst=getattr(func, agg)("check.status")
        )

    daily().save("history")
    both = dc.read_dataset("history", session=test_session).union(daily())
    assert both.count() == 2


@pytest.mark.parametrize("method", ("map", "gen"))
def test_udf_tuple_may_leave_out_trailing_optional_fields(test_session, method):
    chain = dc.read_values(id=[1], session=test_session)
    result = (1,) if method == "map" else [(1,)]
    poses = getattr(chain, method)(lambda id: result, output={"pose": Pose})
    assert poses.to_values("pose") == [Pose(width=1)]


def test_udf_and_records_accept_a_redefined_model_class(test_session):
    class Rerun(DataModel):
        width: int
        note: str | None = None

    chain = dc.read_values(id=[1], session=test_session)
    two = chain.map(lambda id: (Rerun(width=1), 2), output={"pose": Pose, "n": int})
    assert two.to_values("pose.width") == [1]
    records = dc.read_records(
        [{"pose": Rerun(width=1)}], schema={"pose": Pose}, session=test_session
    )
    assert records.to_values("pose.width") == [1]


@pytest.mark.parametrize("order", (("", "a", "b"), ("a", "", "b"), ("a", "b", "")))
def test_etag_export_rejects_two_checksums_in_any_order(test_session, tmp_path, order):
    files = [
        File(source="s3://bucket", path="x.txt", etag="e1", version="1", md5=md5)
        for md5 in order
    ]
    chain = dc.read_values(file=files, session=test_session)
    with pytest.raises(ValueError, match="same destination path"):
        chain.to_storage(tmp_path / "out", placement="etag")


@pytest.mark.parametrize(
    ("data", "column"),
    [
        ({"sys": [1, 2]}, ""),
        ({"_custom_types": [1, 2]}, ""),
        ({"foo___type_tag": ["a", "b"]}, ""),
        ({"a": [1, 2]}, "foo.bar"),
    ],
)
def test_read_pandas_arrow_fast_path_enforces_signal_name_rules(
    test_session, data, column
):
    import pandas as pd

    from datachain.error import DataChainColumnError

    with pytest.raises(DataChainColumnError):
        dc.read_pandas(pd.DataFrame(data), column=column, session=test_session)


@pytest.mark.parametrize("condition", [True, None])
def test_filter_rejects_boolean_and_none(test_session, condition):
    chain = dc.read_values(size=[0, 1], session=test_session)
    with pytest.raises(SignalResolvingTypeError):
        chain.filter(condition)
