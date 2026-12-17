import pickle
from datetime import UTC, datetime, timedelta, timezone, tzinfo

import pytest
import sqlalchemy as sa
from sqlalchemy import bindparam, case, false, or_, true

import datachain as dc
from datachain import C, func
from datachain.client.gcs import GCSClient
from datachain.lib.dc.storage_pattern import list_scope
from datachain.lib.file import File, FileRow
from datachain.lib.listing import (
    ListScope,
    PageEncoder,
    PathFilter,
    _desanitize_ds_name,
    _sanitize_ds_name,
    file_row,
    filtered_listing_name,
    is_filtered_listing,
    is_listing_dataset,
    list_pages,
    listing_uri_from_name,
    parse_listing_uri,
    rows_digest,
)
from datachain.lib.listing_filter import (
    FILTER_COLUMNS,
    RowFilter,
    _is_listing_node,
    row_filter,
)
from datachain.query.dataset import DatasetQuery, SQLFilter
from datachain.query.pushdown import build_request
from datachain.sql.functions import path as pathfunc

T0 = datetime(2024, 5, 1, 12, tzinfo=UTC)
SECOND = timedelta(seconds=1)
file_path, file_size, modified = C("file.path"), C("file.size"), C("file.last_modified")


def _file(path, size, etag, **kwargs):
    return File(source="s3://b", path=path, size=size, etag=etag, **kwargs)


FILES = [
    _file("a.json", 1, "e1", last_modified=T0),
    _file("dir/a.json", 5, "e2", last_modified=T0),
    _file("dir/b.JSON", 7, "e3"),
    _file("dir/sub/C13_x.json", 9, "e1", last_modified=T0 + timedelta(days=1)),
    _file("Dir/C13.txt", 0, "", is_latest=False),
    _file("dir/sub/deep/c.txt", 2**40, "e4"),
    _file("d%r/_.json", 3, "e5"),
    _file("img1.jpg", 4, "e6"),
    _file("img[12]*.jpg", 4, "e7"),
    _file("dir\\sub.json", 4, "e8"),
]
QUERY_TABLE = DatasetQuery.get_table()
# the paths of a URI that ends in "{**/*.json,dir/*.JSON}"
BRACES = PathFilter(
    alternatives=(
        (("glob", "*.json"), ("pattern", "**/*.json")),
        (("glob", "dir/*.JSON"),),
    )
)
ONE_OF_BRACES = ((("path", "glob", "*.json"),), (("path", "glob", "dir/*.JSON"),))


class Zone(tzinfo):
    # five hours behind UTC in the repeated hour of a clock set back, else four

    def utcoffset(self, dt):
        return timedelta(hours=-5 if dt.fold else -4)

    def dst(self, dt):
        return timedelta(0)

    def tzname(self, dt):
        return "zone"


def _column(name, table):
    column = sa.column(name)
    column.table = table
    return column


def _row_filter(*exprs, prefix: str = ""):
    req = build_request(
        [SQLFilter(exprs)],
        FILTER_COLUMNS,
        table=QUERY_TABLE,
        extra_node=_is_listing_node,
    )
    return row_filter(req.terms, prefix=prefix) if req else None


def _conditions(*exprs, prefix: str = ""):
    keep = _row_filter(*exprs, prefix=prefix)
    return None if keep is None else keep.conditions


@pytest.mark.parametrize(
    "expr,condition",
    [
        (file_path.glob("*_a.json"), ("path", "glob", "*_a.json")),
        (file_path.like("d_r/*?[%"), ("path", "glob", "d?r/[*][?][[]*")),
        (func.path.parent("file.path") == "dir", ("path", "parent", "dir")),
        (_column("file__size", QUERY_TABLE) >= 5, ("size", "ge", 5)),
        (modified < T0, ("last_modified", "lt", T0 + SECOND)),
        (modified >= T0, ("last_modified", "ge", T0 - SECOND)),
        (
            modified < datetime(2026, 11, 1, 1, 30, tzinfo=Zone()),
            ("last_modified", "lt", datetime(2026, 11, 1, 5, 30, 1, tzinfo=UTC)),
        ),
        (
            modified < datetime(2026, 11, 1, 1, 30, fold=1, tzinfo=Zone()),
            ("last_modified", "lt", datetime(2026, 11, 1, 6, 30, 1, tzinfo=UTC)),
        ),
        # the CASE that PathFilter.sql() makes of a URI of several patterns
        (BRACES.sql(file_path)[0], ("", "any", ONE_OF_BRACES)),
        (
            or_(file_path == "a", file_path == "b"),
            ("", "any", ((("path", "eq", "a"),), (("path", "eq", "b"),))),
        ),
        (
            (file_path.glob("*.jpg") | file_path.glob("*.png"))
            | file_path.glob("*.gif"),
            (
                "",
                "any",
                (
                    (("path", "glob", "*.gif"),),
                    (("path", "glob", "*.jpg"),),
                    (("path", "glob", "*.png"),),
                ),
            ),
        ),
        (
            or_(
                (file_path.glob("dir/*") & (file_path != "dir/b.txt")),
                file_path == "a.json",
            ),
            (
                "",
                "any",
                (
                    (("path", "eq", "a.json"),),
                    (("path", "glob", "dir/*"), ("path", "ne", "dir/b.txt")),
                ),
            ),
        ),
    ],
)
def test_row_filter_takes_a_condition_on_a_file_column(expr, condition):
    assert _conditions(expr) == (condition,)


@pytest.mark.parametrize(
    "expr",
    [
        or_(file_path == "a", file_size > 1),
        or_(file_path == "a", C("x") == 1),
        or_(file_path == "a", file_path.regexp("b.*")),
        or_((file_path == "a") & (file_size > 1), file_path == "b"),
        ~or_(file_path == "a", file_path == "b"),
        or_(file_path == "a", ~(file_path.glob("*.b"))),
        file_path.regexp("a.*"),
        file_path.startswith("a"),
        file_path.like("a!%", escape="!"),
        file_path.like("a\\%"),
        file_path.glob("a%b.txt"),
        file_path.glob("it's\0*"),
        file_path == bindparam("p", "a", callable_=lambda: "b"),
        file_path == bindparam("p", "a"),
        case((C("x") == 1, true()), (file_path == "a", true()), else_=false()),
        case((file_path == "a", true()), (file_size > 1, true()), else_=false()),
        case((file_path == "a", true()), else_=true()),
        case(else_=false()),
        _column("file__size", DatasetQuery.get_table()) == 0,
        modified < datetime.max.replace(tzinfo=UTC),
        modified < datetime(2024, 5, 1),
        modified == T0,
        pathfunc.parent(file_path) != "dir",
        pathfunc.parent(file_path, file_path) == "dir",
        func.path.name("file.path") == "a.json",
        file_size == "5",
        file_size == True,  # noqa: E712
        C("other.path") == "a",
        modified < sa.literal(T0.astimezone(Zone()), literal_execute=True),
    ],
)
def test_row_filter_leaves_other_conditions_to_sql(expr):
    assert _conditions(expr, file_size > 0) == (("size", "gt", 0),)


@pytest.mark.parametrize(
    "exprs,conditions",
    [
        ((), None),
        ((C("x") == 1,), None),
        ((C("file.is_latest") == true(), or_(file_size > 1, C("x") == 1)), None),
        (
            (C("file.is_latest") == true(), (file_size > 1) & (C("x") == 1)),
            (("is_latest", "eq", True), ("size", "gt", 1)),
        ),
    ],
)
def test_row_filter_is_none_unless_a_conjunct_narrows_the_listing(exprs, conditions):
    assert _conditions(*exprs) == conditions


def test_row_filter_ignores_listing_own_prefix_condition():
    prefix_expr = PathFilter.ls("dir/", True).sql(file_path)[0]
    assert _conditions(C("file.is_latest") == true(), prefix_expr, prefix="dir/") is (
        None
    )
    assert _conditions(prefix_expr, file_size > 5, prefix="dir/") == (
        ("size", "gt", 5),
    )
    assert _conditions(prefix_expr, prefix="") == (
        ("", "any", ((("path", "eq", "dir/"),), (("path", "glob", "dir/*"),))),
    )


@pytest.mark.parametrize(
    "exprs,extra",
    [
        ((file_path.glob("dir/[a"),), []),
        ((file_path.like("d%r/_.json"), file_size > 3), []),
        ((file_path.like("%[%]*%"),), []),
        ((file_path != "dir/a.json", file_path < "dir/b"), []),
        ((pathfunc.parent(file_path) == "",), []),
        # a backend that ends a folder at a backslash as well keeps the second
        ((func.path.parent("file.path") == "dir",), ["dir\\sub.json"]),
        (BRACES.sql(file_path), []),
        ((C("file.etag") != "", file_size > 2**33), []),
        ((modified <= T0 - timedelta(hours=1),), []),
        ((C("file.is_latest") == true(), file_size <= 5), []),
        # a backend that reads brackets as themselves keeps the second
        ((file_path.glob("img[12]*.jpg"),), ["img[12]*.jpg"]),
        # a time within a second of the bound is left to SQL
        (
            (modified > T0.astimezone(timezone(SECOND * 18000)),),
            ["a.json", "dir/a.json"],
        ),
    ],
)
def test_row_filter_keeps_the_rows_sql_keeps_and_only_the_extra(
    test_session, exprs, extra
):
    chain = dc.read_values(file=FILES, session=test_session).filter(*exprs)
    keep = _row_filter(*exprs)

    kept = sorted(r.path for r in filter(keep.matcher(), map(file_row, FILES)))

    assert kept == sorted([*chain.to_values("file.path"), *extra])


@pytest.mark.parametrize("wildcards", ["%" * 40, "%y" * 40 + "%", "_%y" * 40])
def test_row_filter_matches_a_like_of_many_wildcards_in_linear_time(wildcards):
    keep = _row_filter(C("file.path").like(wildcards + "x"))

    assert not keep.matcher()(FileRow("s3://b", "y" * 200))
    assert keep.matcher()(FileRow("s3://b", "y" * 200 + "x"))


def test_list_pages_keeps_caller_scope_with_encode(test_session):
    calls, rows = (
        [],
        [FileRow("gs://b", "dir/a.json", 5), FileRow("gs://b", "dir/b.txt", 1)],
    )

    class _FakeGCS(GCSClient):
        async def scandir(self, prefix, *, method="prefix", **kwargs):
            calls.append((prefix, method, kwargs))
            yield rows

    wh = test_session.catalog.warehouse
    codec = wh.row_codec(wh.dataset_row_cls.listing_columns())
    scope = ListScope("dir/", "dir/", True, "**.json")
    keep = RowFilter((("size", "gt", 2),))
    encode = PageEncoder(codec, False, keep)
    pages = list(
        list_pages(
            "gs://b/dir/",
            None,
            encode=encode,
            scope=scope,
            client=object.__new__(_FakeGCS),
        )
    )
    assert calls == [("dir/", "level", {"keep": keep, "glob": "**.json"})]
    assert len(pages) == 1 and len(pages[0]) == 1


def test_list_pages_local_client_scans_whole_uri_with_scope_and_encode(
    test_session, tmp_path
):
    (tmp_path / "a.json").write_bytes(b"12345")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.json").write_bytes(b"12345")
    (tmp_path / "sub" / "c.txt").write_bytes(b"1")

    wh = test_session.catalog.warehouse
    codec = wh.row_codec(wh.dataset_row_cls.listing_columns())
    encode = PageEncoder(codec, False, RowFilter((("size", "gt", 2),)))
    scope = ListScope("", "", True, "**.json")
    uri = f"{tmp_path.as_uri()}/"

    pages = list(
        list_pages(uri, test_session.catalog.cache, encode=encode, scope=scope)
    )
    assert sorted(row[1] for page in pages for row in page.rows) == [
        "a.json",
        "sub/b.json",
    ]


def test_matcher_is_built_once_and_keeps_a_row_it_cannot_compare():
    keep = RowFilter((("last_modified", "gt", T0),))  # of a time with a zone
    naive = FileRow("s3://b", "a", last_modified=datetime(2020, 1, 1))

    assert keep.matcher()(naive)
    assert keep.matcher() is pickle.loads(pickle.dumps(keep)).matcher()  # noqa: S301


def test_page_encoder_stores_and_digests_only_the_rows_a_pickled_filter_keeps(
    test_session,
):
    warehouse = test_session.catalog.warehouse
    codec = warehouse.row_codec(warehouse.dataset_row_cls.listing_columns())
    rows = [*map(file_row, FILES)]
    kept = [r for r in rows if r.path.startswith("dir/") and r.size >= 5]
    keep = RowFilter((("path", "glob", "dir/*"), ("size", "ge", 5)))

    page = PageEncoder(codec, False, pickle.loads(pickle.dumps(keep)))(rows)  # noqa: S301

    assert page.rows == PageEncoder(codec, False)(kept).rows
    assert page.digest == rows_digest(kept, False)
    assert len(page) == len(kept) == 4


def test_filtered_listing_is_named_by_its_listing_and_conditions_in_any_order():
    name, _, _ = parse_listing_uri("s3://my.bucket/dir_x/")
    current, _, _ = parse_listing_uri("s3://my.bucket/dir_x/", versions=False)
    size, glob = C("file.size") > 5, C("file.path").glob("*.json")

    filtered = filtered_listing_name(name, _row_filter(size, glob))

    assert filtered == filtered_listing_name(name, _row_filter(glob, size, glob))
    assert filtered != filtered_listing_name(name, _row_filter(glob))
    assert filtered != filtered_listing_name(
        name, _row_filter(C("file.size") > 6, glob)
    )
    assert filtered_listing_name(current, _row_filter(size, glob)) == (
        current + filtered.removeprefix(name)
    )
    assert is_filtered_listing(filtered) and not is_filtered_listing(name)
    assert is_listing_dataset(filtered)
    assert listing_uri_from_name(filtered) == "s3://my.bucket/dir_x/"


def test_no_sanitized_name_is_the_name_of_a_filtered_listing():
    suffix = filtered_listing_name("", RowFilter((("size", "gt", 5),)))
    names = ["_x", "_x_", "/_x_filter_", "_x5f", "é/_x", "a/", suffix, f"a/{suffix}"]

    for raw in [*names, f"/{suffix[2:]}"]:
        name = _sanitize_ds_name(raw)
        assert not is_filtered_listing(name)
        assert is_filtered_listing(f"{name}/{suffix}")
        assert _desanitize_ds_name(name) == raw


@pytest.mark.parametrize(
    "path,conditions,scope",
    [
        ("dir/", [("glob", "dir/*.json")], ListScope("dir/", "dir/", False, "**.json")),
        ("", [("glob", "*C13*")], ListScope("", "", False)),
        # a prefix ends a folder: a storage may refuse to list any other
        ("dir", [("eq", "dir/a/b.txt")], ListScope("dir/", "dir/a/", False)),
        ("", [("glob", "a/b*"), ("parent", "a")], ListScope("", "a/", True, None)),
        # a folder below the listed one: with the keys a backslash ends it in
        ("", [("glob", "d*"), ("parent", "a/dir")], ListScope("", "a/", False)),
        ("dir", [("parent", "dir")], ListScope("dir/", "dir/", True)),
        ("", [("parent", "")], ListScope("", "", True)),
        ("dir/", [("glob", "other/*.txt")], ListScope("dir/", "dir/", False, "**.txt")),
        (
            "",
            [("glob", "dir/a[0-9]*"), ("glob", "*.txt"), ("glob", "*_C13.txt")],
            ListScope("", "dir/", False, "**_C13.txt"),
        ),
    ],
)
def test_list_scope_narrows_a_gcs_listing_to_the_folder_of_its_conditions(
    path, conditions, scope
):
    assert ListScope.of(path, conditions, GCSClient.match_glob) == scope
    no_glob = ListScope(scope.folder, scope.prefix, scope.one_level)
    assert ListScope.of(path, conditions) == no_glob


@pytest.mark.parametrize(
    "patterns,scope",
    [
        (["**/*.json"], ListScope("dir/", "dir/", False, "**.json")),
        (["img*.json"], ListScope("dir/", "dir/img", True, "**.json")),
        (["*.json", "*.txt"], ListScope("dir/", "dir/", True)),
    ],
)
def test_uri_scope_has_the_server_glob_of_a_single_pattern(patterns, scope):
    assert list_scope("dir/", patterns, True, GCSClient.match_glob) == scope
    assert list_scope("dir/", ["**/*.json"], True) is None


@pytest.mark.parametrize(
    "conditions,expected",
    [
        (
            (
                ("etag", "ne", "e2"),
                ("is_latest", "eq", True),
                ("path", "glob", "*.mp4"),
                ("size", "gt", 1024),
                ("size", "le", 2048),
            ),
            "etag != 'e2' AND path GLOB '*.mp4' AND size > 1024 AND size <= 2048",
        ),
        (
            (("etag", "eq", "a\0b\ud800'c"), ("path", "parent", "dir/it's")),
            "etag = 'a\\0b\\ud800''c' AND parent(path) = 'dir/it''s'",
        ),
        (
            (("last_modified", "gt", T0), ("size", "lt", 10), ("size", "ge", 5)),
            "last_modified > '2024-05-01T12:00:00+00:00' AND size < 10 AND size >= 5",
        ),
        (
            (
                (
                    "",
                    "any",
                    (
                        (("path", "glob", "*.json"), ("path", "parent", "dir")),
                        (("path", "glob", "*.txt"),),
                    ),
                ),
                ("size", "gt", 0),
            ),
            (
                "(path GLOB '*.json' AND parent(path) = 'dir' OR path GLOB '*.txt')"
                " AND size > 0"
            ),
        ),
    ],
)
def test_row_filter_describe_formats_conditions(conditions, expected):
    desc = RowFilter(conditions).describe()
    assert desc == expected
    assert "\0" not in desc
    desc.encode("utf-8")


def test_row_filter_describe_caps_at_400_characters():
    exact = RowFilter((("path", "eq", "a" * 391),)).describe()
    assert len(exact) == 400 and not exact.endswith("…")
    long = RowFilter((("path", "eq", "a" * 500),)).describe()
    assert len(long) == 400 and long.endswith("…")
