from collections import Counter
from datetime import UTC

import pytest
from pydantic import BaseModel

import datachain as dc
from datachain import DatasetMergeError
from datachain.diff import CompareStatus, compare_and_split
from datachain.lib.file import File
from datachain.lib.signal_schema import SignalResolvingError
from datachain.lib.utils import DataChainColumnError
from datachain.query.dataset import SQLJoin
from tests.utils import sorted_dicts


class DiffKey(BaseModel):
    a: int
    b: str


@pytest.mark.parametrize(
    "drop_left,drop_right", [(True, False), (False, True), (True, True)]
)
def test_file_diff_without_md5_signal_uses_etag(test_session, drop_left, drop_right):
    def chain(etag, drop):
        result = dc.read_values(
            file=[File(source="gs://b", path="a", version="1", etag=etag, md5="same")],
            session=test_session,
        )
        return result.select_except("file.md5") if drop else result

    result = chain("new", drop_left).file_diff(
        chain("old", drop_right), status_col="status"
    )
    assert result.to_values("status") == [CompareStatus.MODIFIED]


def test_diff_on_optional_model_key_returns_deleted_key(test_session):
    def chain(ids):
        return dc.read_values(
            key=[DiffKey(a=id, b=str(id)) for id in ids],
            value=ids,
            output={"key": DiffKey | None, "value": int},
            session=test_session,
        )

    diff = chain([1]).diff(chain([1, 2]), on="key", status_col="status", same=True)
    assert sorted(diff.to_list("key", "status"), key=repr) == [
        (DiffKey(a=1, b="1"), CompareStatus.SAME),
        (DiffKey(a=2, b="2"), CompareStatus.DELETED),
    ]


def _as_utc(d):
    return d.replace(tzinfo=UTC)


@pytest.fixture
def model_leaf_str_default():
    # an unmatched model on an outer join hydrates as None on both backends
    return None


@pytest.mark.parametrize("added", (True, False))
@pytest.mark.parametrize("deleted", (True, False))
@pytest.mark.parametrize("modified", (True, False))
@pytest.mark.parametrize("same", (True, False))
def test_diff_flags_preserve_duplicate_and_null_keys(
    test_session, added, deleted, modified, same
):
    ds1 = dc.read_values(
        id=[1, 1, 2, 4, None],
        name=["John1", "John1", "Doe", "Andy", "left"],
        output={"id": int | None, "name": str},
        session=test_session,
    )

    ds2 = dc.read_values(
        id=[1, 1, 3, 4, None],
        name=["John", "John1", "Mark", "Andy", "right"],
        output={"id": int | None, "name": str},
        session=test_session,
    )

    if not any([added, deleted, modified, same]):
        with pytest.raises(ValueError) as exc_info:
            diff = ds1.diff(
                ds2,
                added=added,
                deleted=deleted,
                modified=modified,
                same=same,
                on=["id"],
                status_col="diff",
            )
        assert str(exc_info.value) == (
            "At least one of added, deleted, modified, same flags must be set"
        )
        return

    diff = ds1.diff(
        ds2,
        added=added,
        deleted=deleted,
        modified=modified,
        same=same,
        on=["id"],
        status_col="diff",
    )

    join = diff._query.steps[0]
    assert isinstance(join, SQLJoin)
    assert (join.inner, join.full) == (not added and not deleted, deleted)

    chains = compare_and_split(
        ds1,
        ds2,
        same=True,
        on=["id"],
    )

    expected = []

    for split in chains.values():
        schema = split.signals_schema
        assert schema.values == ds1.signals_schema.clone_without_sys_signals().values

    if modified:
        expected.extend([(CompareStatus.MODIFIED, 1, "John1")] * 2)

    if added:
        expected.extend(
            [(CompareStatus.ADDED, 2, "Doe"), (CompareStatus.ADDED, None, "left")]
        )

    if deleted:
        expected.extend(
            [(CompareStatus.DELETED, 3, None), (CompareStatus.DELETED, None, None)]
        )

    if same:
        expected.extend([(CompareStatus.SAME, 1, "John1")] * 2)
        expected.append((CompareStatus.SAME, 4, "Andy"))

    assert Counter(diff.to_list("diff", "id", "name")) == Counter(expected)


def test_diff_no_status_col(test_session):
    ds1 = dc.read_values(
        id=[1, 2, 4],
        name=["John1", "Doe", "Andy"],
        session=test_session,
    )

    ds2 = dc.read_values(
        id=[1, 3, 4],
        name=["John", "Mark", "Andy"],
        session=test_session,
    )

    diff = ds1.diff(
        ds2,
        same=True,
        on=["id"],
        status_col=None,
    )

    expected = [
        (1, "John1"),
        (2, "Doe"),
        (3, None),
        (4, "Andy"),
    ]

    assert diff.order_by("id").to_list() == expected


def test_diff_read_dataset(test_session):
    ds1 = dc.read_values(
        id=[1, 2, 4],
        name=["John1", "Doe", "Andy"],
        session=test_session,
    ).save("ds1")

    ds2 = dc.read_values(
        id=[1, 3, 4],
        name=["John", "Mark", "Andy"],
        session=test_session,
    ).save("ds2")

    # this adds sys columns to ds1 and ds2
    ds1 = dc.read_dataset("ds1")
    ds2 = dc.read_dataset("ds2")

    diff = ds1.diff(ds2, same=True, on=["id"], status_col="diff")

    assert diff.order_by("id").to_list("diff", "id", "name") == [
        (CompareStatus.MODIFIED, 1, "John1"),
        (CompareStatus.ADDED, 2, "Doe"),
        (CompareStatus.DELETED, 3, None),
        (CompareStatus.SAME, 4, "Andy"),
    ]


@pytest.mark.parametrize("right_name", ("other_name", "name"))
def test_diff_with_explicit_compare_fields(test_session, right_name):
    ds1 = dc.read_values(
        id=[1, 2, 4],
        name=["John1", "Doe", "Andy"],
        city=["New York", "Boston", "San Francisco"],
        session=test_session,
    ).save("ds1")

    ds2_data = {
        "id": [1, 3, 4],
        "city": ["Washington", "Seattle", "Miami"],
        f"{right_name}": ["John", "Mark", "Andy"],
        "session": test_session,
    }

    ds2 = dc.read_values(**ds2_data).save("ds2")

    diff = ds1.diff(
        ds2,
        on=["id"],
        compare=["name"],
        right_compare=[right_name],
        same=True,
        status_col="diff",
    )

    expected = [
        (CompareStatus.MODIFIED, 1, "John1", "New York"),
        (CompareStatus.ADDED, 2, "Doe", "Boston"),
        (CompareStatus.DELETED, 3, None, None),
        (CompareStatus.SAME, 4, "Andy", "San Francisco"),
    ]

    collect_fields = ["diff", "id", "name", "city"]
    assert diff.order_by("id").to_list(*collect_fields) == expected


def test_diff_different_left_right_on_columns(test_session):
    ds1 = dc.read_values(
        id=[1, 2, 4],
        name=["John1", "Doe", "Andy"],
        session=test_session,
    ).save("ds1")

    ds2 = dc.read_values(
        other_id=[1, 3, 4],
        name=["John", "Mark", "Andy"],
        session=test_session,
    ).save("ds2")

    diff = ds1.diff(
        ds2,
        same=True,
        on=["id"],
        right_on=["other_id"],
        status_col="diff",
    )

    expected = [
        (CompareStatus.MODIFIED, 1, "John1"),
        (CompareStatus.ADDED, 2, "Doe"),
        (CompareStatus.DELETED, 3, None),
        (CompareStatus.SAME, 4, "Andy"),
    ]

    collect_fields = ["diff", "id", "name"]
    assert diff.order_by("id").to_list(*collect_fields) == expected


@pytest.mark.parametrize("on_self", (True, False))
def test_diff_on_equal_datasets(test_session, on_self):
    ds1 = dc.read_values(
        id=[1, 2, 3],
        name=["John", "Doe", "Andy"],
        session=test_session,
    )

    if on_self:
        ds2 = ds1
    else:
        ds2 = dc.read_values(
            id=[1, 2, 3],
            name=["John", "Doe", "Andy"],
            session=test_session,
        )

    diff = ds1.diff(
        ds2,
        same=True,
        on=["id"],
        status_col="diff",
    )

    expected = [
        (CompareStatus.SAME, 1, "John"),
        (CompareStatus.SAME, 2, "Doe"),
        (CompareStatus.SAME, 3, "Andy"),
    ]

    collect_fields = ["diff", "id", "name"]
    assert diff.order_by("id").to_list(*collect_fields) == expected


def test_diff_only_on_columns_treated_as_same(test_session):
    ds1 = dc.read_values(
        id=[1, 2],
        session=test_session,
    )
    ds2 = dc.read_values(
        id=[1, 2],
        session=test_session,
    )

    diff = ds1.diff(ds2, on=["id"], same=True, status_col="diff")

    assert diff.order_by("id").to_list("diff", "id") == [
        (CompareStatus.SAME, 1),
        (CompareStatus.SAME, 2),
    ]


def test_diff_multiple_columns(test_session):
    ds1 = dc.read_values(
        id=[1, 2, 4],
        name=["John", "Doe", "Andy"],
        city=["London", "New York", "Tokyo"],
        session=test_session,
    )
    ds2 = dc.read_values(
        id=[1, 3, 4],
        name=["John", "Mark", "Andy"],
        city=["Paris", "Berlin", "Tokyo"],
        session=test_session,
    )

    diff = ds1.diff(ds2, same=True, on=["id"], status_col="diff")

    assert sorted_dicts(diff.to_records(), "id") == sorted_dicts(
        [
            {"diff": CompareStatus.MODIFIED, "id": 1, "name": "John", "city": "London"},
            {"diff": CompareStatus.ADDED, "id": 2, "name": "Doe", "city": "New York"},
            {
                "diff": CompareStatus.DELETED,
                "id": 3,
                "name": None,
                "city": None,
            },
            {"diff": CompareStatus.SAME, "id": 4, "name": "Andy", "city": "Tokyo"},
        ],
        "id",
    )


def test_diff_multiple_match_columns(test_session):
    ds1 = dc.read_values(
        id=[1, 2, 4],
        name=["John", "Doe", "Andy"],
        city=["London", "New York", "Tokyo"],
        session=test_session,
    )
    ds2 = dc.read_values(
        id=[1, 3, 4],
        name=["John", "John", "Andy"],
        city=["Paris", "Berlin", "Tokyo"],
        session=test_session,
    )

    diff = ds1.diff(ds2, same=True, on=["id", "name"], status_col="diff")

    assert sorted_dicts(diff.to_records(), "id") == sorted_dicts(
        [
            {"diff": CompareStatus.MODIFIED, "id": 1, "name": "John", "city": "London"},
            {"diff": CompareStatus.ADDED, "id": 2, "name": "Doe", "city": "New York"},
            {
                "diff": CompareStatus.DELETED,
                "id": 3,
                "name": "John",
                "city": None,
            },
            {"diff": CompareStatus.SAME, "id": 4, "name": "Andy", "city": "Tokyo"},
        ],
        "id",
    )


def test_diff_additional_column_on_left(test_session):
    ds1 = dc.read_values(
        id=[1, 2, 4],
        name=["John", "Doe", "Andy"],
        city=["London", "New York", "Tokyo"],
        session=test_session,
    ).save("ds1")
    ds2 = dc.read_values(
        id=[1, 3, 4],
        name=["John", "Mark", "Andy"],
        session=test_session,
    ).save("ds2")

    diff = ds1.diff(ds2, same=True, on=["id"], status_col="diff")

    assert sorted_dicts(diff.to_records(), "id") == sorted_dicts(
        [
            {"diff": CompareStatus.MODIFIED, "id": 1, "name": "John", "city": "London"},
            {"diff": CompareStatus.ADDED, "id": 2, "name": "Doe", "city": "New York"},
            {
                "diff": CompareStatus.DELETED,
                "id": 3,
                "name": None,
                "city": None,
            },
            {"diff": CompareStatus.MODIFIED, "id": 4, "name": "Andy", "city": "Tokyo"},
        ],
        "id",
    )


def test_diff_additional_column_on_right(test_session):
    ds1 = dc.read_values(
        id=[1, 2, 4],
        name=["John", "Doe", "Andy"],
        session=test_session,
    )
    ds2 = dc.read_values(
        id=[1, 3, 4],
        name=["John", "Mark", "Andy"],
        city=["London", "New York", "Tokyo"],
        session=test_session,
    )

    diff = ds1.diff(ds2, same=True, on=["id"], status_col="diff")

    assert sorted_dicts(diff.to_records(), "id") == sorted_dicts(
        [
            {"diff": CompareStatus.MODIFIED, "id": 1, "name": "John"},
            {"diff": CompareStatus.ADDED, "id": 2, "name": "Doe"},
            {"diff": CompareStatus.DELETED, "id": 3, "name": None},
            {"diff": CompareStatus.MODIFIED, "id": 4, "name": "Andy"},
        ],
        "id",
    )


@pytest.mark.parametrize("on", [None, []])
def test_diff_missing_on(test_session, on):
    ds1 = dc.read_values(id=[1, 2, 4], session=test_session)
    ds2 = dc.read_values(id=[1, 2, 4], session=test_session)

    with pytest.raises(ValueError) as exc_info:
        ds1.diff(ds2, on=on)

    assert str(exc_info.value) == "'on' must be specified"


def test_diff_int_key_rejects_deleted_rows_with_float_key(test_session):
    new = dc.read_values(id=[1, 2], session=test_session)
    old = dc.read_values(id=[1.0, 2.5], session=test_session)

    with pytest.raises(DatasetMergeError, match="need keys of the same type"):
        new.diff(old, on="id")


def test_diff_right_on_wrong_length(test_session):
    ds1 = dc.read_values(id=[1, 2, 4], session=test_session)
    ds2 = dc.read_values(id=[1, 2, 4], session=test_session)

    with pytest.raises(ValueError) as exc_info:
        ds1.diff(ds2, on=["id"], right_on=["id", "name"])

    assert str(exc_info.value) == "'on' and 'right_on' must be have the same length"


def test_diff_right_compare_wrong_length(test_session):
    ds1 = dc.read_values(id=[1, 2, 4], session=test_session)
    ds2 = dc.read_values(id=[1, 2, 4], session=test_session)

    with pytest.raises(ValueError) as exc_info:
        ds1.diff(ds2, on=["id"], compare=["name"], right_compare=["name", "city"])

    assert str(exc_info.value) == (
        "'compare' and 'right_compare' must have the same length"
    )


def test_diff_right_compare_defined_but_not_compare(test_session):
    ds1 = dc.read_values(id=[1, 2, 4], session=test_session)
    ds2 = dc.read_values(id=[1, 2, 4], session=test_session)

    with pytest.raises(ValueError) as exc_info:
        ds1.diff(ds2, on=["id"], right_compare=["name"])

    assert str(exc_info.value) == (
        "'compare' must be defined if 'right_compare' is defined"
    )


@pytest.mark.parametrize("status_col", ("diff", None))
@pytest.mark.parametrize("right_on", ("file2", None))
def test_file_diff(test_session, model_leaf_str_default, status_col, right_on):
    fs1 = File(source="s1://", path="p1", version="2", etag="e2")
    fs1_updated = File(source="s1://", path="p1", version="1", etag="e1")
    fs2 = File(source="s2://", path="p2", version="1", etag="e1")
    fs3 = File(source="s3://", path="p3", version="1", etag="e1")
    fs4 = File(source="s4://", path="p4", version="1", etag="e1")

    ds1 = dc.read_values(
        file1=[fs1_updated, fs2, fs4], score=[1, 2, 4], session=test_session
    )

    if right_on:
        ds2 = dc.read_values(
            file2=[fs1, fs3, fs4], score=[1, 3, 4], session=test_session
        )
    else:
        ds2 = dc.read_values(
            file1=[fs1, fs3, fs4], score=[1, 3, 4], session=test_session
        )

    diff = ds1.file_diff(
        ds2,
        added=True,
        deleted=True,
        modified=True,
        same=True,
        on="file1",
        right_on=right_on,
        status_col=status_col,
    )

    expected = [
        (CompareStatus.MODIFIED, "s1://", "p1", "1", "e1", 1),
        (CompareStatus.ADDED, "s2://", "p2", "1", "e1", 2),
        (
            CompareStatus.DELETED,
            "s3://",
            "p3",
            model_leaf_str_default,
            model_leaf_str_default,
            None,
        ),
        (CompareStatus.SAME, "s4://", "p4", "1", "e1", 4),
    ]

    collect_fields = [
        "diff",
        "file1.source",
        "file1.path",
        "file1.version",
        "file1.etag",
        "score",
    ]
    if not status_col:
        expected = [row[1:] for row in expected]
        collect_fields = collect_fields[1:]

    assert diff.order_by("file1.source").to_list(*collect_fields) == expected


@pytest.mark.parametrize("status_col", ("diff", None))
def test_file_diff_nested(test_session, model_leaf_str_default, status_col):
    class Nested(BaseModel):
        file: File

    fs1 = Nested(file=File(source="s1://", path="p1", version="2", etag="e2"))
    fs1_updated = Nested(file=File(source="s1://", path="p1", version="1", etag="e1"))
    fs2 = Nested(file=File(source="s2://", path="p2", version="1", etag="e1"))
    fs3 = Nested(file=File(source="s3://", path="p3", version="1", etag="e1"))
    fs4 = Nested(file=File(source="s4://", path="p4", version="1", etag="e1"))

    ds1 = dc.read_values(
        nested=[fs1_updated, fs2, fs4], score=[1, 2, 4], session=test_session
    )
    ds2 = dc.read_values(nested=[fs1, fs3, fs4], score=[1, 3, 4], session=test_session)

    diff = ds1.file_diff(
        ds2,
        added=True,
        deleted=True,
        modified=True,
        same=True,
        on="nested.file",
        status_col=status_col,
    )

    expected = [
        (CompareStatus.MODIFIED, fs1_updated, 1),
        (CompareStatus.ADDED, fs2, 2),
        (CompareStatus.DELETED, fs3, 3),
        (CompareStatus.SAME, fs4, 4),
    ]

    expected = [
        (CompareStatus.MODIFIED, "s1://", "p1", "1", "e1", 1),
        (CompareStatus.ADDED, "s2://", "p2", "1", "e1", 2),
        (
            CompareStatus.DELETED,
            "s3://",
            "p3",
            model_leaf_str_default,
            model_leaf_str_default,
            None,
        ),
        (CompareStatus.SAME, "s4://", "p4", "1", "e1", 4),
    ]

    collect_fields = [
        "diff",
        "nested.file.source",
        "nested.file.path",
        "nested.file.version",
        "nested.file.etag",
        "score",
    ]
    if not status_col:
        expected = [row[1:] for row in expected]
        collect_fields = collect_fields[1:]

    assert diff.order_by("nested.file.source").to_list(*collect_fields) == expected


def test_file_diff_uses_md5_only_when_both_sides_have_md5(test_session):
    left = dc.read_values(
        file=[
            File(source="gs://b", path="meta_only", version="1", etag="e2", md5="m1"),
            File(source="gs://b", path="content", version="1", etag="e2", md5="m2"),
            File(source="gs://b", path="old_same", version="1", etag="e1", md5="m1"),
            File(source="gs://b", path="old_mod", version="1", etag="e2", md5="m1"),
            File(source="s3://b", path="s3_mod", version="1", etag="e2"),
        ],
        session=test_session,
    )
    right = dc.read_values(
        file=[
            File(source="gs://b", path="meta_only", version="1", etag="e1", md5="m1"),
            File(source="gs://b", path="content", version="1", etag="e1", md5="m1"),
            File(source="gs://b", path="old_same", version="1", etag="e1", md5=""),
            File(source="gs://b", path="old_mod", version="1", etag="e1", md5=""),
            File(source="s3://b", path="s3_mod", version="1", etag="e1"),
        ],
        session=test_session,
    )

    diff = left.file_diff(
        right, added=True, deleted=True, modified=True, same=True, status_col="diff"
    )
    assert dict(diff.to_list("file.path", "diff")) == {
        "meta_only": CompareStatus.SAME,
        "content": CompareStatus.MODIFIED,
        "old_same": CompareStatus.SAME,
        "old_mod": CompareStatus.MODIFIED,
        "s3_mod": CompareStatus.MODIFIED,
    }


def test_multiple_diffs(test_session):
    ds1 = dc.read_values(
        id=[1, 2, 3, 4, 5],
        name=["John", "Doe", "Andy", "Matt", "Rick"],
        session=test_session,
    )
    ds2 = dc.read_values(
        id=[1, 2, 3],
        name=["John", "Doe", "Andy"],
        session=test_session,
    )
    ds3 = dc.read_values(
        id=[1, 2],
        name=["John", "Doe"],
        session=test_session,
    )

    diff = ds1.diff(
        ds2,
        added=True,
        deleted=False,
        modified=False,
        same=False,
        on=["id"],
        status_col="diff",
    ).diff(
        ds3,
        added=True,
        deleted=False,
        modified=False,
        same=False,
        on=["id"],
        status_col="diff",
    )

    assert diff.order_by("id").to_list(*["diff", "id", "name"]) == [
        ("A", 4, "Matt"),
        ("A", 5, "Rick"),
    ]


def test_diff_compare_optional_detects_null_changes(test_session):
    base = dc.read_values(
        id=[1, 2, 3, 4],
        x=[1, None, 3, None],
        output={"id": int, "x": int | None},
        session=test_session,
    ).save("diff_null_base")
    new = dc.read_values(
        id=[1, 2, 3, 4],
        x=[1, 5, None, None],
        output={"id": int, "x": int | None},
        session=test_session,
    ).save("diff_null_new")

    modified = new.diff(base, on=["id"], compare=["x"]).to_values("id")
    assert sorted(modified) == [2, 3]  # None->5 and 3->None


def test_diff_model_signal_composes_with_union_and_merge(test_session):
    a = dc.read_values(
        k=[1, 2],
        p=[DiffKey(a=1, b="x"), DiffKey(a=2, b="y")],
        session=test_session,
    )
    b = dc.read_values(
        k=[1],
        p=[DiffKey(a=1, b="x")],
        session=test_session,
    )
    d = a.diff(b, on="k")

    assert d.union(b).order_by("k").to_list("k", "p") == [
        (1, DiffKey(a=1, b="x")),
        (2, DiffKey(a=2, b="y")),
    ]
    assert b.union(d).order_by("k").to_list("k", "p") == [
        (1, DiffKey(a=1, b="x")),
        (2, DiffKey(a=2, b="y")),
    ]
    assert a.merge(d, on="k").order_by("k").to_list("k", "p", "right_p") == [
        (1, DiffKey(a=1, b="x"), None),
        (2, DiffKey(a=2, b="y"), DiffKey(a=2, b="y")),
    ]


def test_diff_renamed_composite_key_and_compare_column_collide_on_left(test_session):
    values = {name: ["a", "b"] for name in ("value", "old_value", "right_old_value")}
    left = dc.read_values(
        group=[1, 2], key=[10, 20], old_key=[0, 0], **values, session=test_session
    )
    right = dc.read_values(
        group=[1, 2, 3],
        old_key=[10, 20, 30],
        old_value=["a", "c", "d"],
        session=test_session,
    )
    diff = left.diff(
        right,
        on=["group", "key"],
        right_on=["group", "old_key"],
        compare="value",
        right_compare="old_value",
        status_col="change",
    )
    assert diff.order_by("group").to_list("group", "key", "value", "change") == [
        (2, 20, "b", "M"),
        (3, 30, None, "D"),
    ]


def test_diff_of_merge_with_all_null_row(test_session):
    base = dc.read_values(
        key=[None, 1], output={"key": int | None}, session=test_session
    )
    merged = base.merge(base.filter(dc.C("key") == 1), on="key").select("key")
    empty = merged.limit(0)
    assert Counter(merged.diff(empty, on="key", status_col="change").to_list()) == {
        ("A", None): 1,
        ("A", 1): 1,
    }
    assert Counter(empty.diff(merged, on="key", status_col="change").to_list()) == {
        ("D", None): 1,
        ("D", 1): 1,
    }


@pytest.mark.parametrize("status_col", ("change", None))
def test_diff_ops_see_restored_deleted_keys(test_session, status_col):
    left = dc.read_values(id=[1], name=["a"], session=test_session)
    right = dc.read_values(id=[1, 2, 3], name=["a", "b", "c"], session=test_session)
    diff = left.diff(right, on="id", status_col=status_col, same=True)

    assert diff.filter(dc.C("id") == 2).to_list("id", "name") == [(2, None)]
    assert sorted(diff.distinct("id").to_values("id")) == [1, 2, 3]
    assert sorted(
        diff.group_by(n=dc.func.count(), partition_by="id").to_list("id", "n")
    ) == [(1, 1), (2, 1), (3, 1)]
    assert diff.order_by("id").to_values("id") == [1, 2, 3]
    assert sorted(diff.mutate(x=dc.C("id") * 10).to_values("x")) == [10, 20, 30]

    deleted = left.diff(right, on="id", added=False, modified=False, same=False)
    assert deleted.filter(dc.C("id") == 3).to_values("id") == [3]

    split = compare_and_split(left, right, on="id")["D"]
    assert split.filter(dc.C("id") == 2).to_values("id") == [2]
    assert sorted(split.distinct("id").to_values("id")) == [2, 3]


@pytest.mark.parametrize("status_col", ("sys", "id", "sys__id", "x__y", "x.y"))
def test_diff_rejects_reserved_nested_or_non_str_status_col(test_session, status_col):
    left = dc.read_values(id=[1], name=["a"], session=test_session)
    right = dc.read_values(id=[2], name=["b"], session=test_session)
    with pytest.raises(DataChainColumnError, match="status_col"):
        left.diff(right, on="id", status_col=status_col)


def test_diff_equal_width_schema_change_marks_matched_rows_modified(test_session):
    left = dc.read_values(id=[1, 2], x=[4, 6], session=test_session)
    right = dc.read_values(id=[1, 3], y=[5, 7], session=test_session)
    assert sorted(left.diff(right, on="id", status_col="s").to_list("s", "id")) == [
        ("A", 2),
        ("D", 3),
        ("M", 1),
    ]


def test_diff_renamed_key_with_same_other_columns_compares_them(test_session):
    left = dc.read_values(id=[1, 2], x=[4, 6], session=test_session)
    right = dc.read_values(rid=[1, 2], x=[4, 7], session=test_session)
    diff = left.diff(right, on="id", right_on="rid", same=True, status_col="s")
    assert sorted(diff.to_list("s", "id")) == [("M", 2), ("S", 1)]


def test_diff_mutated_key_on_right_keeps_aliases(test_session):
    left = dc.read_values(i=[10], t=[100], session=test_session)
    right = dc.read_values(i=[10, 30], t=[100, 300], session=test_session)
    diff = left.diff(right.mutate(i=dc.C("i") + 0), on="i", same=True, status_col="s")
    assert sorted(diff.to_list("s", "i")) == [("D", 30), ("S", 10)]


class Marker(dc.DataModel):
    pass


def test_diff_fieldless_signal_rename_marks_matched_rows_modified(test_session):
    left = dc.read_values(id=[1], passed=[Marker()], session=test_session)
    right = dc.read_values(id=[1], failed=[Marker()], session=test_session)
    assert left.diff(right, on="id", status_col="s").to_list("s", "id") == [("M", 1)]


def test_diff_on_renamed_model_key_compares_remaining_columns(test_session):
    left = dc.read_values(
        key=[DiffKey(a=1, b="1"), DiffKey(a=2, b="2")], x=[1, 2], session=test_session
    )
    right = dc.read_values(
        other=[DiffKey(a=1, b="1"), DiffKey(a=2, b="2")], x=[1, 3], session=test_session
    )
    diff = left.diff(right, on="key", right_on="other", same=True, status_col="s")
    assert sorted(diff.to_list("s", "x")) == [("M", 2), ("S", 1)]


class KeyWithMarker(BaseModel):
    a: int
    m: Marker


def test_diff_on_renamed_model_key_with_fieldless_field(test_session):
    def chain(name, x):
        keys = [KeyWithMarker(a=i, m=Marker()) for i in (1, 2)]
        return dc.read_values(**{name: keys}, x=x, session=test_session)

    diff = chain("key", [1, 2]).diff(
        chain("other", [1, 3]), on="key", right_on="other", same=True, status_col="s"
    )
    assert sorted(diff.to_list("s", "x")) == [("M", 2), ("S", 1)]


@pytest.mark.parametrize(
    "keys",
    [
        {"on": "id", "compare": "sys.id"},
        {"on": "id", "compare": ["sys.id", "v"]},
        {"on": ["sys.id", "id"]},
        {"on": "sys.id"},
    ],
)
def test_diff_rejects_sys_keys_and_compare(test_session, keys):
    left = dc.read_values(id=[1, 2], v=[1, 2], session=test_session)
    right = dc.read_values(id=[1, 2], v=[1, 5], session=test_session)
    with pytest.raises(SignalResolvingError):
        left.diff(right, deleted=False, status_col="s", **keys)


class Point(BaseModel):
    x: int
    y: int


class PointYX(BaseModel):
    y: int
    x: int


def test_diff_compare_model_pairs_leaves_by_name(test_session):
    left = dc.read_values(id=[1], point=[Point(x=1, y=2)], session=test_session)
    right = dc.read_values(id=[1], point=[PointYX(x=2, y=1)], session=test_session)
    diff = left.diff(right, on="id", compare="point", status_col="s")
    assert diff.to_list("s", "id") == [("M", 1)]


@pytest.mark.parametrize("swap", (False, True))
def test_diff_leaf_turned_fieldless_model_marks_modified(test_session, swap):
    left = dc.read_values(id=[1], passed=[True], session=test_session)
    right = dc.read_values(id=[1], passed=[Marker()], session=test_session)
    if swap:
        left, right = right, left
    assert left.diff(right, on="id", status_col="s").to_list("s", "id") == [("M", 1)]


def test_diff_presence_marker_avoids_fieldless_signal(test_session):
    from datachain.diff import RIGHT_DIFF_COL_NAME

    left = dc.read_values(
        id=[1, 2], **{RIGHT_DIFF_COL_NAME: [Marker(), Marker()]}, session=test_session
    )
    right = left.filter(dc.C.id == 1)
    assert left.diff(right, on="id", status_col="s").to_list("id", "s") == [(2, "A")]


def test_diff_right_compare_on_merge_generated_column(test_session):
    def snapshot(t):
        return dc.read_values(id=[1], i=[1], t=[t], session=test_session)

    merged = snapshot(100).merge(snapshot(200), "id").save("merged")
    assert merged.to_list("right__1") == [(200,)]
    diff = snapshot(201).diff(
        merged, on="id", compare="t", right_compare="right__1", status_col="s"
    )
    assert diff.to_list("s", "id") == [("M", 1)]


@pytest.mark.parametrize("deleted", (False, True))
def test_diff_fieldless_signal_before_renamed_column(test_session, deleted):
    def chain(ids, t):
        return dc.read_values(
            id=ids, i=[Marker()] * len(ids), t=t, session=test_session
        )

    diff = chain([1, 2], [1, 2]).diff(
        chain([1, 3], [5, 3]), on="id", deleted=deleted, status_col="s"
    )
    expected = [("A", 2, 2), ("M", 1, 1)] + ([("D", 3, None)] if deleted else [])
    assert sorted(diff.to_list("s", "id", "t")) == sorted(expected)


def test_diff_on_model_key_with_reordered_fields(test_session):
    left = dc.read_values(key=[Point(x=1, y=2)], v=[1], session=test_session)
    right = dc.read_values(
        key=[PointYX(x=1, y=2), PointYX(x=3, y=4)], v=[1, 2], session=test_session
    )
    diff = left.diff(right, on="key", same=True, status_col="s")
    assert sorted(diff.to_list("s", "key.x", "key.y")) == [("D", 3, 4), ("S", 1, 2)]


class Payload(BaseModel):
    value: int


class VerifiedPayload(BaseModel):
    value: int
    verified: Marker


def test_diff_explicit_model_compare_sees_new_fieldless_child(test_session):
    left = dc.read_values(id=[1], payload=[Payload(value=5)], session=test_session)
    right = dc.read_values(
        id=[1],
        payload=[VerifiedPayload(value=5, verified=Marker())],
        session=test_session,
    )
    diff = left.diff(right, on="id", compare="payload", status_col="s")
    assert diff.to_list("s", "id") == [("M", 1)]


class Num(BaseModel):
    n: int


@pytest.mark.parametrize("old_ids", (["1", "x"], [True, False]))
def test_diff_with_deleted_rows_rejects_keys_of_different_types(test_session, old_ids):
    new = dc.read_values(id=[1, 2], session=test_session)
    old = dc.read_values(id=old_ids, session=test_session)

    with pytest.raises(DatasetMergeError, match="keys of the same type"):
        new.diff(old, on="id")


@pytest.mark.parametrize("compare", (["num", "checksum"], ["checksum", "num"]))
def test_diff_compare_rejects_missing_column_in_any_order(test_session, compare):
    left = dc.read_values(id=[1], num=[1], checksum=["a"], session=test_session)
    right = dc.read_values(id=[1], num=[Num(n=1)], session=test_session)
    with pytest.raises(SignalResolvingError):
        left.diff(right, on="id", compare=compare)


def test_diff_model_root_ending_in_underscore(test_session):
    left = dc.read_values(
        id=[1, 2], x_=[Point(x=1, y=2), Point(x=3, y=4)], session=test_session
    )
    right = dc.read_values(
        id=[1, 2], x_=[Point(x=1, y=2), Point(x=3, y=5)], session=test_session
    )
    diff = left.diff(right, on="id", same=True, status_col="s")
    assert sorted(diff.to_list("s", "id")) == [("M", 2), ("S", 1)]


def test_file_diff_ignores_overridden_md5_subclass_field(test_session):
    from datachain.lib.data_model import DataModel

    class TaggedFile(File):
        md5: str = "n/a"

    class IntMd5File(File):
        md5: int = 17  # type: ignore[assignment]

    class FakeFile(DataModel):
        source: str = ""
        path: str = ""
        version: str = ""
        etag: str = ""
        md5: str = "same"

    for cls, md5_val in (
        (TaggedFile, "n/a"),
        (IntMd5File, 17),
        (FakeFile, "same"),
    ):
        left = dc.read_values(
            file=[cls(source="gs://b", path="a", version="1", etag="e2", md5=md5_val)],
            session=test_session,
        )
        right = dc.read_values(
            file=[cls(source="gs://b", path="a", version="1", etag="e1", md5=md5_val)],
            session=test_session,
        )
        diff = left.file_diff(right, same=True, status_col="s")
        assert diff.to_values("s") == [CompareStatus.MODIFIED]


def test_diff_default_compare_scopes_empty_md5_suppression_to_legacy_tables(
    test_session,
):
    from tests.func.test_delta import _strip_file_md5_from_stored_dataset

    # Between two modern tables that both physically hold file__md5, '' -> 'abc' is M.
    modern_v1 = dc.read_values(
        file=[File(source="gs://b", path="p", size=5, etag="e1", md5="")],
        session=test_session,
    ).save("modern_md5_v1")
    modern_v2 = dc.read_values(
        file=[File(source="gs://b", path="p", size=5, etag="e1", md5="abc")],
        session=test_session,
    ).save("modern_md5_v2")
    assert modern_v2.diff(
        modern_v1, on="file.path", same=True, status_col="s"
    ).to_values("s") == [CompareStatus.MODIFIED]

    # Against a legacy table lacking file__md5, compare=None skips '' -> md5.
    dc.read_values(
        file=[
            File(source="gs://b", path="same.txt", size=5, etag="e1", md5="drop"),
            File(source="gs://b", path="etag_mod.txt", size=5, etag="e2", md5="drop"),
        ],
        session=test_session,
    ).save("legacy_md5_src")
    _strip_file_md5_from_stored_dataset(test_session, "legacy_md5_src")
    legacy = dc.read_dataset("legacy_md5_src", session=test_session)

    upgraded = dc.read_values(
        file=[
            File(source="gs://b", path="same.txt", size=5, etag="e1", md5="abc123"),
            File(source="gs://b", path="etag_mod.txt", size=5, etag="e1", md5="abc123"),
        ],
        session=test_session,
    )
    default_diff = upgraded.diff(legacy, on="file.path", same=True, status_col="s")
    assert dict(default_diff.to_list("file.path", "s")) == {
        "same.txt": CompareStatus.SAME,
        "etag_mod.txt": CompareStatus.MODIFIED,
    }

    explicit_diff = upgraded.diff(
        legacy, on="file.path", compare="file.md5", same=True, status_col="s"
    )
    assert dict(explicit_diff.to_list("file.path", "s")) == {
        "same.txt": CompareStatus.MODIFIED,
        "etag_mod.txt": CompareStatus.MODIFIED,
    }


def test_file_diff_detects_is_deleted_change_and_preserves_md5_and_subclasses(
    test_session,
):
    left = dc.read_values(
        file=[
            File(
                source="gs://b",
                path="same_meta.txt",
                version="1",
                etag="e2",
                md5="m1",
                is_deleted=False,
            ),
            File(
                source="gs://b",
                path="deleted_only.txt",
                version="1",
                etag="e1",
                md5="m1",
                is_deleted=True,
            ),
        ],
        session=test_session,
    )
    right = dc.read_values(
        file=[
            File(
                source="gs://b",
                path="same_meta.txt",
                version="1",
                etag="e1",
                md5="m1",
                is_deleted=False,
            ),
            File(
                source="gs://b",
                path="deleted_only.txt",
                version="1",
                etag="e1",
                md5="m1",
                is_deleted=False,
            ),
        ],
        session=test_session,
    )
    diff = left.file_diff(right, same=True, status_col="s")
    assert dict(diff.to_list("file.path", "s")) == {
        "same_meta.txt": CompareStatus.SAME,
        "deleted_only.txt": CompareStatus.MODIFIED,
    }

    # Dropping file.is_deleted or overriding it in a subclass falls back cleanly.
    no_del = left.select_except("file.is_deleted").file_diff(
        right, same=True, status_col="s"
    )
    assert dict(no_del.to_list("file.path", "s")) == {
        "same_meta.txt": CompareStatus.SAME,
        "deleted_only.txt": CompareStatus.SAME,
    }

    class StrDeletedFile(File):
        is_deleted: str = "no"  # type: ignore[assignment]

    sub_left = dc.read_values(
        file=[
            StrDeletedFile(
                source="s3://b", path="a", version="1", etag="e1", is_deleted="yes"
            )
        ],
        session=test_session,
    )
    sub_right = dc.read_values(
        file=[
            StrDeletedFile(
                source="s3://b", path="a", version="1", etag="e1", is_deleted="no"
            )
        ],
        session=test_session,
    )
    assert sub_left.file_diff(sub_right, same=True, status_col="s").to_values("s") == [
        CompareStatus.SAME
    ]

    # Multi-version histories compare cleanly with explicit version key in diff().
    history = dc.read_values(
        file=[
            File(source="s3://b", path="a", version="v1", etag="e1", is_deleted=False),
            File(source="s3://b", path="a", version="m1", etag="", is_deleted=True),
        ],
        session=test_session,
    )
    ver_diff = history.diff(
        history,
        on=["file.source", "file.path", "file.version"],
        same=True,
        status_col="s",
    )
    assert ver_diff.to_values("s") == [CompareStatus.SAME, CompareStatus.SAME]


def test_diff_scalar_type_drift_marks_rows_modified(test_session):
    left_str = dc.read_values(k=[1, 2], v=["10", "20"], session=test_session)
    right_int = dc.read_values(k=[1, 2], v=[10, 20], session=test_session)

    # Default and explicit compare both catch int vs str despite SQLite affinity.
    for kw in ({}, {"compare": "v"}):
        res = left_str.diff(right_int, on="k", same=True, status_col="s", **kw)
        assert dict(res.to_list("k", "s")) == {
            1: CompareStatus.MODIFIED,
            2: CompareStatus.MODIFIED,
        }

    # Optional widening on the same scalar type still compares values normally.
    left_opt = dc.read_values(
        k=[1, 2], v=[10, None], output={"k": int, "v": int | None}, session=test_session
    )
    opt_res = left_opt.diff(right_int, on="k", same=True, status_col="s")
    assert dict(opt_res.to_list("k", "s")) == {
        1: CompareStatus.SAME,
        2: CompareStatus.MODIFIED,
    }

    # String Literal model field vs reconstructed str avoids false type drift.
    from typing import Literal

    class LitItem(BaseModel):
        tag: Literal["a", "b"]

    class StrItem(BaseModel):
        tag: str

    lit_chain = dc.read_values(
        k=[1, 2],
        item=[LitItem(tag="a"), LitItem(tag="b")],
        session=test_session,
    )
    str_chain = dc.read_values(
        k=[1, 2],
        item=[StrItem(tag="a"), StrItem(tag="c")],
        session=test_session,
    )
    lit_res = lit_chain.diff(str_chain, on="k", same=True, status_col="s")
    assert dict(lit_res.to_list("k", "s")) == {
        1: CompareStatus.SAME,
        2: CompareStatus.MODIFIED,
    }


def test_subtract_on_nested_model_under_optional_parent_distinguishes_absent_parent(
    test_session,
):
    class Inner(dc.DataModel):
        opt_z: int | None = None

    class Outer(dc.DataModel):
        inner: Inner

    left = dc.read_values(
        id=[1, 2],
        o=[None, Outer(inner=Inner(opt_z=None))],
        output={"id": int, "o": Outer | None},
        session=test_session,
    )
    right = dc.read_values(
        id=[99],
        o=[Outer(inner=Inner(opt_z=None))],
        output={"id": int, "o": Outer | None},
        session=test_session,
    )
    assert left.subtract(right, on="o.inner").to_list("id", "o") == [(1, None)]


def test_diff_rejects_unequal_key_widths_and_restores_renamed_optional_keys(
    test_session,
):
    class _LeftWide(dc.DataModel):
        x: int
        y: int

    class _RightNarrow(dc.DataModel):
        x: int

    left_w = dc.read_values(
        k=[_LeftWide(x=1, y=2), _LeftWide(x=1, y=3)], session=test_session
    )
    right_n = dc.read_values(k=[_RightNarrow(x=1)], session=test_session)
    with pytest.raises(DatasetMergeError):
        left_w.diff(right_n, on="k", same=True, status_col="st").to_list()

    class _LeftKey(dc.DataModel):
        x: int

    class _RightKey(dc.DataModel):
        y: int

    left_k = dc.read_values(
        k=[_LeftKey(x=1)], output={"k": _LeftKey | None}, session=test_session
    )
    right_k = dc.read_values(
        k=[_RightKey(y=2)], output={"k": _RightKey | None}, session=test_session
    )
    diff = left_k.diff(right_k, on="k", status_col="st")
    deleted = diff.filter(dc.C("st") == CompareStatus.DELETED)
    assert deleted.to_list("k", "k.x") == [(_LeftKey(x=2), 2)]


def test_diff_optional_nested_keys_restoration_and_absence(test_session):
    class _Inner(dc.DataModel):
        x: int

    class _ReqWrap(dc.DataModel):
        inner: _Inner

    class _OptWrap(dc.DataModel):
        inner: _Inner | None = None

    # Required left vs optional right nested key widens leaf so NULL stays None.
    l_req = dc.read_values(
        id=[1, 2],
        k=[_ReqWrap(inner=_Inner(x=1)), _ReqWrap(inner=_Inner(x=2))],
        output={"id": int, "k": _ReqWrap},
        session=test_session,
    )
    r_opt = dc.read_values(
        id=[1, 3],
        k=[_OptWrap(inner=_Inner(x=1)), _OptWrap(inner=None)],
        output={"id": int, "k": _OptWrap},
        session=test_session,
    )
    k_diff = l_req.diff(r_opt, on="k", same=True, status_col="st")
    expected_x = {"A": 2, "D": None, "S": 1}
    assert dict(k_diff.to_list("st", "k.inner.x")) == expected_x
    assert {
        st: k.inner and k.inner.x for st, k in k_diff.to_list("st", "k")
    } == expected_x

    # Required left scalar field paired with nullable right key field widens and
    # survives persist + save/reload cleanly (for both required and optional parents).
    class _ReqPair(dc.DataModel):
        x: int
        y: int

    class _OptPair(dc.DataModel):
        x: int | None
        y: int

    for l_type, r_type, r_vals, expected in (
        (
            _ReqPair,
            _OptPair,
            [_OptPair(x=None, y=3)],
            [("A", 1, 2), ("D", None, 3)],
        ),
        (
            _ReqPair | None,
            _OptPair | None,
            [_OptPair(x=None, y=3), None],
            [("A", 1, 2), ("D", None, None), ("D", None, 3)],
        ),
    ):
        l_pair = dc.read_values(
            k=[_ReqPair(x=1, y=2)], output={"k": l_type}, session=test_session
        )
        r_pair = dc.read_values(k=r_vals, output={"k": r_type}, session=test_session)
        pair_diff = l_pair.diff(r_pair, on="k", same=True, status_col="st")

        def _row_key(r: tuple) -> tuple:
            return (r[0], r[1] is not None, r[1] or 0, r[2] is not None, r[2] or 0)

        def _extract(chain: dc.DataChain) -> list[tuple]:
            rows: list[tuple] = chain.to_list("st", "k")
            return sorted(
                (
                    (st, None if k is None else k.x, None if k is None else k.y)
                    for st, k in rows
                ),
                key=_row_key,
            )

        assert _extract(pair_diff) == sorted(expected, key=_row_key)
        assert _extract(pair_diff.persist()) == sorted(expected, key=_row_key)
        saved_pair = pair_diff.save(f"diff_widened_deleted_key_{len(r_vals)}")
        assert _extract(saved_pair) == sorted(expected, key=_row_key)

    # status_col colliding with right-side join alias must not clobber restored key.
    l_sc = dc.read_values(k=["a"], z=["lz"], session=test_session)
    r_sc = dc.read_values(k=["b"], z=["rz"], session=test_session)
    assert sorted(
        l_sc.diff(
            r_sc,
            on="k",
            right_on="z",
            added=False,
            modified=False,
            status_col="right_z",
        ).to_list("right_z", "k")
    ) == [("D", "rz")]

    # Whole optional model vs required model restores & survives save roundtrip.
    l_whole = dc.read_values(
        id=[1, 2],
        k=[_OptWrap(inner=_Inner(x=1)), _OptWrap(inner=_Inner(x=3))],
        output={"id": int, "k": _OptWrap | None},
        session=test_session,
    )
    r_whole = dc.read_values(
        id=[1, 2],
        k=[_ReqWrap(inner=_Inner(x=1)), _ReqWrap(inner=_Inner(x=2))],
        output={"id": int, "k": _ReqWrap},
        session=test_session,
    )
    whole_diff = l_whole.diff(r_whole, on="k", same=True, status_col="st").order_by(
        "st"
    )
    expected_whole = [
        ("A", _OptWrap(inner=_Inner(x=3))),
        ("D", _OptWrap(inner=_Inner(x=2))),
        ("S", _OptWrap(inner=_Inner(x=1))),
    ]
    assert whole_diff.to_list("st", "k") == expected_whole
    whole_diff.save("diff_deleted_whole_opt_key")
    assert (
        dc.read_dataset("diff_deleted_whole_opt_key", session=test_session)
        .order_by("st")
        .to_list("st", "k")
        == expected_whole
    )

    # Optional child under a REQUIRED parent restores cleanly when keyed on child.
    l_req_parent = dc.read_values(
        k=[_OptWrap(inner=_Inner(x=1))],
        output={"k": _OptWrap},
        session=test_session,
    )
    r_req_parent = dc.read_values(
        k=[_OptWrap(inner=_Inner(x=1)), _OptWrap(inner=_Inner(x=2))],
        output={"k": _OptWrap},
        session=test_session,
    )
    assert l_req_parent.diff(
        r_req_parent, on="k.inner", same=True, status_col="st"
    ).order_by("st").to_list("st", "k") == [
        ("D", _OptWrap(inner=_Inner(x=2))),
        ("S", _OptWrap(inner=_Inner(x=1))),
    ]

    # Present optional parent with absent optional child is preserved on deleted rows.
    for right_type in (_OptWrap | None, _OptWrap):
        l_p = dc.read_values(
            k=[_OptWrap(inner=_Inner(x=1))],
            output={"k": _OptWrap | None},
            session=test_session,
        )
        r_p = dc.read_values(
            k=[_OptWrap(inner=_Inner(x=1)), _OptWrap(inner=None)],
            output={"k": right_type},
            session=test_session,
        )
        assert l_p.diff(r_p, on="k", deleted=True, status_col="st").to_list(
            "st", "k"
        ) == [("D", _OptWrap(inner=None))]


def test_diff_deleted_rejects_unrestorable_optional_subfields_and_allows_whole_models(
    test_session,
):
    class _Inner(dc.DataModel):
        x: int

    class _OuterWithOther(dc.DataModel):
        inner: _Inner | None = None
        other: int

    class _Pair(dc.DataModel):
        a: int
        b: int

    class _SideA(dc.DataModel):
        a: int

    class _SideB(dc.DataModel):
        b: int

    class _Empty(dc.DataModel):
        pass

    class _OuterEmpty(dc.DataModel):
        a: _Empty | None = None

    # 1. Scalar subfield of an optional model: rejected when deleted=True,
    #    allowed when deleted=False.
    l_scalar = dc.read_values(
        a=[_Pair(a=1, b=10)], output={"a": _Pair | None}, session=test_session
    )
    r_scalar = dc.read_values(
        a=[_Pair(a=1, b=10), _Pair(a=2, b=20)],
        output={"a": _Pair | None},
        session=test_session,
    )
    with pytest.raises(DatasetMergeError, match="optional model 'a'"):
        l_scalar.diff(r_scalar, on="a.a", deleted=True, status_col="st")
    assert l_scalar.diff(
        r_scalar, on="a.a", deleted=False, same=True, status_col="st"
    ).to_list("st", "a") == [("S", _Pair(a=1, b=10))]

    # 2. Nested optional child under an unkeyed optional parent: rejected when
    #    deleted=True, allowed when deleted=False.
    l_nested = dc.read_values(
        o=[_OuterWithOther(inner=_Inner(x=10), other=100)],
        output={"o": _OuterWithOther | None},
        session=test_session,
    )
    r_nested = dc.read_values(
        o=[
            _OuterWithOther(inner=_Inner(x=10), other=100),
            _OuterWithOther(inner=_Inner(x=20), other=200),
        ],
        output={"o": _OuterWithOther | None},
        session=test_session,
    )
    with pytest.raises(DatasetMergeError, match="optional model 'o'"):
        l_nested.diff(r_nested, on="o.inner", deleted=True, status_col="st")
    assert l_nested.diff(
        r_nested, on="o.inner", deleted=False, same=True, status_col="st"
    ).to_list("st", "o") == [("S", _OuterWithOther(inner=_Inner(x=10), other=100))]

    # 3. Scattered subfields mapped across separate models or flat columns:
    #    rejected when deleted=True, allowed when deleted=False.
    left_pair = dc.read_values(
        x=[_Pair(a=1, b=2)], output={"x": _Pair | None}, session=test_session
    )
    right_split = dc.read_values(
        f=[_SideA(a=3)],
        g=[None],
        output={"f": _SideA | None, "g": _SideB | None},
        session=test_session,
    )
    with pytest.raises(DatasetMergeError, match="optional model 'x'"):
        left_pair.diff(
            right_split,
            on=["x.a", "x.b"],
            right_on=["f.a", "g.b"],
            deleted=True,
            status_col="st",
        )
    assert left_pair.diff(
        right_split,
        on=["x.a", "x.b"],
        right_on=["f.a", "g.b"],
        deleted=False,
        status_col="st",
    ).to_list("st", "x") == [("A", _Pair(a=1, b=2))]

    right_flat = dc.read_values(
        a=[9], b=[10], output={"a": int, "b": int}, session=test_session
    )
    with pytest.raises(DatasetMergeError, match="optional model 'x'"):
        left_pair.diff(
            right_flat,
            on=["x.a", "x.b"],
            right_on=["a", "b"],
            deleted=True,
            status_col="st",
        )

    # 4. Fieldless empty optional child under optional parent: rejected when
    #    keyed on subfield o.a, works cleanly when keyed on whole model o.
    l_oe = dc.read_values(
        id=[1],
        o=[_OuterEmpty(a=_Empty())],
        output={"id": int, "o": _OuterEmpty | None},
        session=test_session,
    )
    r_oe = dc.read_values(
        id=[1, 2],
        o=[_OuterEmpty(a=_Empty()), _OuterEmpty(a=_Empty())],
        output={"id": int, "o": _OuterEmpty | None},
        session=test_session,
    )
    with pytest.raises(DatasetMergeError, match="optional model 'o'"):
        l_oe.diff(r_oe, on=["id", "o.a"], deleted=True, status_col="st")
    assert l_oe.diff(r_oe, on=["id", "o"], same=True, status_col="st").order_by(
        "id"
    ).to_list("st", "id", "o") == [
        ("S", 1, _OuterEmpty(a=_Empty())),
        ("D", 2, _OuterEmpty(a=_Empty())),
    ]

    # 5. Positional fallback with an unpaired nested optional model on left is
    #    rejected rather than leaving a NULL child tag with populated leaves.
    class _LeftOptNested(dc.DataModel):
        inner: _Inner | None = None

    class _RightRenamedNested(dc.DataModel):
        other: _Inner

    l_pos = dc.read_values(
        k=[_LeftOptNested(inner=_Inner(x=1))],
        output={"k": _LeftOptNested},
        session=test_session,
    )
    r_pos = dc.read_values(
        k=[_RightRenamedNested(other=_Inner(x=2))],
        output={"k": _RightRenamedNested},
        session=test_session,
    )
    with pytest.raises(DatasetMergeError, match=r"optional model 'k\.inner'"):
        l_pos.diff(r_pos, on="k", deleted=True, status_col="st")
