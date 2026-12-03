from datetime import UTC

import pytest
from pydantic import BaseModel

import datachain as dc
from datachain.diff import CompareStatus, compare_and_split
from datachain.lib.file import File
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
def test_diff(test_session, added, deleted, modified, same):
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

    chains = compare_and_split(
        ds1,
        ds2,
        same=True,
        on=["id"],
    )

    expected = []

    if modified:
        assert "diff" not in chains[CompareStatus.MODIFIED].signals_schema.db_signals()
        expected.append((CompareStatus.MODIFIED, 1, "John1"))

    if added:
        assert "diff" not in chains[CompareStatus.ADDED].signals_schema.db_signals()
        expected.append((CompareStatus.ADDED, 2, "Doe"))

    if deleted:
        assert "diff" not in chains[CompareStatus.DELETED].signals_schema.db_signals()
        expected.append((CompareStatus.DELETED, 3, None))

    if same:
        assert "diff" not in chains[CompareStatus.SAME].signals_schema.db_signals()
        expected.append((CompareStatus.SAME, 4, "Andy"))

    assert diff.order_by("id").to_list("diff", "id", "name") == expected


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


def test_diff_missing_on(test_session):
    ds1 = dc.read_values(id=[1, 2, 4], session=test_session)
    ds2 = dc.read_values(id=[1, 2, 4], session=test_session)

    with pytest.raises(ValueError) as exc_info:
        ds1.diff(ds2, on=None)  # type: ignore[arg-type]

    assert str(exc_info.value) == "'on' must be specified"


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
        id=[1, 2, 3],
        x=[1, None, 3],
        output={"id": int, "x": int | None},
        session=test_session,
    ).save("diff_null_base")
    new = dc.read_values(
        id=[1, 2, 3],
        x=[1, 5, None],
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
