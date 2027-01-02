import tempfile
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import pytest
from gcsfs import GCSFileSystem
from sqlalchemy import bindparam, or_

import datachain as dc
import datachain.lib.listing as listing_lib
from datachain import C, func
from datachain.cli.commands.datasets import describe_dataset_cmd
from datachain.client.fsspec import RangeListedClient
from datachain.client.gcs import GCSClient
from datachain.dataset import DatasetDependencyType
from datachain.error import DatasetNotFoundError
from datachain.lib.convert.flatten import flatten
from datachain.lib.listing import is_filtered_listing
from tests.utils import reset_session_job_state

FILES = {
    "a.json": 10,
    "dir/a.json": 20,
    "dir/b.txt": 5,
    "dir/img_C13_1.jpg": 500,
    "dir/img_C14_1.jpg": 400,
    "dir/sub/c.json": 30,
    "dir/sub/img_C13_2.jpg": 50,
    "other/d.json": 40,
    "img1.jpg": 7,
    "img[12].jpg": 8,
}
file_path, file_size = C("file.path"), C("file.size")
is_json = file_path.glob("*.json")
since_2000 = C("file.last_modified") > datetime(2000, 1, 1, tzinfo=UTC)


@pytest.fixture
def short_tmp():
    with tempfile.TemporaryDirectory(prefix="dc_") as d:
        yield Path(d).resolve()


@pytest.fixture
def root(short_tmp):
    for path, size in {**FILES, "../extra/e.json": 60, "../extra/f.txt": 70}.items():
        file = short_tmp / "data" / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"x" * size)
    return (short_tmp / "data").as_uri()


@pytest.fixture
def extra(root):
    return root.removesuffix("data") + "extra"


@pytest.fixture
def read(test_session, root):
    def read_storage(uri=root, **kwargs):
        return dc.read_storage(uri, session=test_session, **kwargs)

    return read_storage


@pytest.fixture
def written(monkeypatch):
    names = []  # of the filtered listings written, one per time it is listed
    writer = listing_lib._listing_writer

    def record(uri, name, *args, **kwargs):
        if is_filtered_listing(name):
            names.append(name)
        return writer(uri, name, *args, **kwargs)

    monkeypatch.setattr(listing_lib, "_listing_writer", record)
    return names


def _listings(session, prefix: str) -> list[str]:
    base = prefix.rstrip("/") + "/"
    return [
        listing.name
        for listing in session.catalog.listings()
        if listing.uri.startswith(base)
    ]


def _dependencies(session, saved):
    dependencies = session.catalog.get_dataset_dependencies(saved.name, saved.version)
    return [dependency.name for dependency in dependencies]


def _local_path(root: str, *parts: str) -> Path:
    return Path(url2pathname(urlparse(root).path), *parts)


def _add(root: str, path: str) -> None:
    target = _local_path(root, path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("{}")


@pytest.mark.parametrize(
    "path,recursive,filters,stored,count",
    [
        ("", True, (file_path.glob("*C13*"), file_size >= 100), 1, 1),
        # stored with "img[12].jpg": a backend may read brackets as themselves
        ("", True, (file_path.glob("img[12].jpg"),), 2, 1),
        ("", True, (file_path.like("dir/%.jpg"), C("file.etag") != ""), 3, 3),
        (
            "",
            True,
            (func.path.parent(file_path) == "dir", file_path != "dir/b.txt"),
            3,
            3,
        ),
        (
            "",
            True,
            (since_2000, or_(file_size == 20, file_path.glob("*.jpg"))),
            len(FILES),
            6,
        ),
        ("", True, (file_path.glob("nothing*"),), 0, 0),
        (
            "",
            True,
            ((file_path.glob("*.jpg")) | (file_path.glob("*.txt")),),
            6,
            6,
        ),
        (
            "",
            True,
            ((file_path.glob("*.jpg")) | (file_path.glob("*.png")),),
            5,
            5,
        ),
        ("/**/*.{json,txt}", True, (), 5, 5),
        ("/dir", False, (), 4, 4),
    ],
)
def test_narrowed_read_saves_the_rows_a_whole_listing_read_saves(
    test_session, root, read, written, path, recursive, filters, stored, count
):
    def save(name):
        return read(root + path, recursive=recursive).filter(*filters).save(name)

    pushed = save("pushed")
    (name,) = written
    listing = test_session.catalog.get_dataset(name, versions=None)
    assert listing.versions[-1].num_objects == stored
    assert _listings(test_session, root) == []

    read(f"{root}{path.split('/*')[0]}/").exec()
    whole = save("whole")

    assert len(written) == 1
    assert sorted(map(flatten, pushed.to_values("file"))) == sorted(
        map(flatten, whole.to_values("file"))
    )
    assert pushed.count() == count


def test_dataset_saved_from_a_narrowed_read_depends_on_its_storage(
    test_session, root, read, written, capsys
):
    saved = read(f"{root}/dir/").filter(is_json).save("jsons")

    (dependency,) = test_session.catalog.get_dataset_dependencies(
        "jsons", saved.version
    )
    assert dependency.type == DatasetDependencyType.STORAGE
    assert [dependency.name] == written
    assert listing_lib.listing_uri_from_name(dependency.name) == f"{root}/dir/"
    (info,) = dc.describe("jsons", session=test_session).dependencies
    assert info.dataset.uri == f"{root}/dir/"
    assert info.num_objects == 2
    describe_dataset_cmd(test_session.catalog, "jsons")
    assert f"{root}/dir/@1.0.0 (filtered)" in capsys.readouterr().out


def test_filtered_listing_is_reused_by_the_same_read_only_and_is_not_shown(
    test_session, root, read, written
):
    catalog = test_session.catalog
    assert read().filter(is_json).count() == 4
    _add(root, "new.json")
    assert read().filter(is_json).count() == 4
    assert len(written) == 1
    assert read(f"{root}/**/*.txt").count() == 1
    assert len(set(written)) == 2
    root_uri = f"{root}/"
    shown_uris = lambda: [  # noqa: E731
        info.uri
        for info in dc.listings(session=test_session).to_values("listing")
        if info.uri.startswith(root_uri)
    ]
    assert shown_uris() == []

    assert read().count() == len(FILES) + 1
    assert shown_uris() == [root_uri]
    assert [info.uri for info in catalog.listings(root_uri)] == [root_uri]
    assert _listings(test_session, root) == [listing_lib.parse_listing_uri(root)[0]]
    assert catalog.get_dataset(written[0], versions=None).latest_version == "1.0.0"
    assert read().filter(is_json).count() == 5
    assert len(written) == 2


def test_catalog_listings_prefix_matches_encoded_uris(test_session, root, read):
    _add(root, "dir_x/a.txt")
    _add(root, "dir.v1/b.txt")
    dir_x_uri = f"{root}/dir_x/"
    dir_dot_uri = f"{root}/dir.v1/"
    assert read(dir_x_uri).count() == 1
    assert read(dir_dot_uri).count() == 1

    catalog = test_session.catalog
    assert [info.uri for info in catalog.listings(dir_x_uri)] == [dir_x_uri]
    assert [info.uri for info in catalog.listings(dir_dot_uri)] == [dir_dot_uri]
    # A trailing "_" must match "dir_x/" without matching "dir.v1/" ("dir_x2ev1/")
    assert [info.uri for info in catalog.listings(f"{root}/dir_")] == [dir_x_uri]


@pytest.mark.parametrize("fits", [True, False])
def test_filter_is_pushed_only_into_a_listing_name_that_fits_the_warehouse(
    test_session, root, read, written, monkeypatch, fits
):
    asked = []

    def fits_dataset_name(warehouse, name):
        asked.append(name)
        return fits

    warehouse = type(test_session.catalog.warehouse)
    monkeypatch.setattr(warehouse, "fits_dataset_name", fits_dataset_name)
    jsons = sorted(path for path in FILES if path.endswith(".json"))

    assert sorted(read().filter(is_json).to_values("file.path")) == jsons
    _add(root, "new.json")
    assert sorted(read().filter(is_json).to_values("file.path")) == jsons

    whole = listing_lib.parse_listing_uri(root)[0]
    assert is_filtered_listing(asked[0])
    assert written == ([asked[0]] if fits else [])
    assert _listings(test_session, root) == ([] if fits else [whole])


def test_update_lists_a_filtered_listing_again_and_a_fresh_whole_one_is_reused(
    test_session, root, read, written
):
    assert read().filter(is_json).count() == 4
    _add(root, "new.json")
    updated = read(update=True).filter(is_json)
    assert updated.count() == len(updated.to_list()) == 5
    assert read().filter(is_json).count() == 5
    assert len(written) == 2 == len(set(written)) + 1
    versions = test_session.catalog.get_dataset(written[0], versions=None).versions
    assert [v.version for v in versions] == ["1.0.0", "2.0.0"]

    read().exec()
    _local_path(root, "dir/a.json").unlink()
    assert read().filter(is_json).count() == 5
    assert read(f"{root}/dir/*.json").count() == 1
    assert len(written) == 2

    assert read(update=True).filter(is_json).count() == 4
    assert len(written) == 3
    assert read().count() == len(FILES) + 1


def test_saved_chain_reads_and_depends_on_its_filtered_listing_until_it_needs_the_whole(
    test_session, root, read, written, monkeypatch
):
    jsons = read().filter(is_json)
    jsons.save("first")
    _add(root, "new.json")

    assert jsons.filter(file_size > 10).count() == 3
    assert len(written) == 1
    assert _listings(test_session, root) == []

    assert jsons.filter(C("sys.rand") >= 0).count() == 5
    assert len(written) == 1
    (whole,) = _listings(test_session, root)

    second = jsons.save("second")
    assert second.count() == 4
    assert _dependencies(test_session, second) == written

    monkeypatch.setenv("DATACHAIN_QUERY_CHUNK_INDEX", "0")
    monkeypatch.setenv("DATACHAIN_QUERY_CHUNK_TOTAL", "1")
    chunk = jsons.save("chunk")
    assert chunk.count() == 5
    assert _dependencies(test_session, chunk) == [whole]


def test_save_reads_the_listing_it_hashed_when_a_whole_one_is_saved_meanwhile(
    test_session, root, read, written, monkeypatch
):
    resolve_checkpoint = dc.DataChain._resolve_checkpoint

    def list_whole_first(chain, *args, **kwargs):
        _add(root, "new.json")
        read().exec()
        return resolve_checkpoint(chain, *args, **kwargs)

    monkeypatch.setattr(dc.DataChain, "_resolve_checkpoint", list_whole_first)
    saved = read().filter(is_json).save("jsons")

    assert saved.count() == 4
    assert _dependencies(test_session, saved) == written


def test_join_on_sys_id_with_a_saved_narrowed_chain_pairs_each_file_with_itself(
    read, written
):
    jsons = read().filter(is_json)
    jsons.save("jsons")

    pairs = jsons.merge(read(), on="sys.id", inner=True).to_list(
        "file.path", "right_file.path"
    )

    assert len(written) == 1
    assert sorted(pairs) == sorted((p, p) for p in FILES if p.endswith(".json"))


def test_cleanup_filtered_listing_removes_old_unreferenced_and_keeps_referenced(
    test_session, root, read, written
):
    catalog = test_session.catalog
    assert read().filter(is_json).count() == 4
    filtered_name = written[0]

    old = datetime.now(UTC) - timedelta(days=10)
    dataset = catalog.get_dataset(filtered_name, versions=None)
    catalog.metastore.update_dataset_version(dataset, "1.0.0", finished_at=old)
    assert catalog.cleanup_dataset_versions() == 1
    with pytest.raises(DatasetNotFoundError):
        catalog.get_dataset(filtered_name, versions=None, include_incomplete=True)
    listing_names = {
        ds.name
        for ds in catalog.metastore.list_datasets(
            project_id=catalog.metastore.listing_project.id, include_removed=True
        )
    }
    assert filtered_name not in listing_names

    saved = read().filter(is_json).save("saved_jsons")
    ref_ds = catalog.get_dataset(filtered_name, versions=None)
    catalog.metastore.update_dataset_version(ref_ds, "1.0.0", finished_at=old)
    assert catalog.cleanup_dataset_versions() == 0
    assert catalog.get_dataset(filtered_name, versions=None).latest_version == "1.0.0"
    assert _dependencies(test_session, saved) == [filtered_name]
    (dep,) = dc.describe("saved_jsons", session=test_session).dependencies
    assert dep.dataset.uri == f"{root}/"


def test_filtered_refresh_publishes_new_version_when_old_or_renewal_loses(
    test_session, read, written, monkeypatch
):
    catalog = test_session.catalog
    assert read().filter(is_json).count() == 4
    (filtered_name,) = written

    ds = catalog.get_dataset(filtered_name, versions=None)
    catalog.metastore.update_dataset_version(
        ds, "1.0.0", finished_at=datetime.now(UTC) - timedelta(days=4)
    )
    assert read(update=True).filter(is_json).count() == 4
    assert catalog.get_dataset(filtered_name, versions=None).latest_version == "2.0.0"

    orig_update = catalog.metastore.update_dataset_version

    def fail_renewal(dataset, version, *args, **kwargs):
        if dataset.name == filtered_name and version == "2.0.0" and "sources" in kwargs:
            return None
        return orig_update(dataset, version, *args, **kwargs)

    monkeypatch.setattr(catalog.metastore, "update_dataset_version", fail_renewal)
    assert read(update=True).filter(is_json).count() == 4
    assert catalog.get_dataset(filtered_name, versions=None).latest_version == "3.0.0"


def _labels(session):
    return dc.read_values(
        path=["dir/a.json", "dir/sub/c.json", "x"], label=[1, 2, 3], session=session
    )


OPS = {
    "select": lambda c, extra, s: c.select("file.path", "file.size"),
    "order_by": lambda c, extra, s: c.order_by("file.size", descending=True).limit(2),
    "group_by": lambda c, extra, s: c.group_by(
        total=func.sum("file.size"),
        partition_by=func.path.file_ext("file.path"),
    ),
    "map": lambda c, extra, s: c.map(n=lambda file: len(file.path), output=int),
    "union": lambda c, extra, s: dc.read_storage(extra, session=s).union(c),
    "union_of_narrowed": lambda c, extra, s: c.union(
        dc.read_storage(f"{extra}/*.json", session=s)
    ),
    "merge": lambda c, extra, s: c.merge(_labels(s), on="file.path", right_on="path"),
    "subtract": lambda c, extra, s: c.subtract(
        _labels(s), on="file.path", right_on="path"
    ),
    "sample": lambda c, extra, s: c.sample(2, seed=42),
    "sample_by": lambda c, extra, s: c.sample(2, seed=42, by="file.path"),
    "chunk": lambda c, extra, s: c.chunk(0, 2).union(c.chunk(1, 2)),
}


@pytest.mark.parametrize("op", OPS)
def test_op_after_a_narrowed_read_gives_the_rows_it_gives_after_a_whole_read(
    test_session, extra, read, written, op
):
    def run():
        chain = read().filter(file_path.glob("dir/*"), file_size < 100)
        return sorted(map(repr, OPS[op](chain, extra, test_session).to_list()))

    pushed = run()
    # subtract, sample without by=, and chunk read sys.id: of the whole listing's rows
    filtered = {
        "subtract": 0,
        "sample": 0,
        "chunk": 0,
        "union_of_narrowed": 2,
    }.get(op, 1)
    assert len(written) == filtered

    read().exec()

    assert pushed == run()
    assert len(written) == filtered
    assert pushed


def test_sample_and_chunk_parity_between_filtered_and_whole_listing(
    test_session, short_tmp, written
):
    def _make_dir(name: str) -> str:
        data = short_tmp / name
        data.mkdir()
        for i in range(20):
            ext = "json" if i % 2 else "txt"
            (data / f"f_{i:02d}.{ext}").write_bytes(b"x" * (i + 1))
        return data.as_uri()

    uri = _make_dir("parity")

    # Without by=, sample() hashes sys__id and chunk() orders by sys__id, so
    # neither narrows the listing; both match the whole listing deterministically.
    sampled_no_by = (
        dc.read_storage(uri, session=test_session)
        .filter(is_json)
        .sample(5, seed=123)
        .to_values("file.path")
    )
    chunk_0 = (
        dc.read_storage(uri, session=test_session)
        .filter(is_json)
        .chunk(0, 2)
        .to_values("file.path")
    )
    chunk_1 = (
        dc.read_storage(uri, session=test_session)
        .filter(is_json)
        .chunk(1, 2)
        .to_values("file.path")
    )
    assert written == []
    assert len(_listings(test_session, uri)) == 1

    # Compare against an explicit whole-listing baseline.
    whole = dc.read_storage(uri, session=test_session)
    assert sampled_no_by == (
        whole.filter(is_json).sample(5, seed=123).to_values("file.path")
    )
    assert chunk_0 == whole.filter(is_json).chunk(0, 2).to_values("file.path")
    assert chunk_1 == whole.filter(is_json).chunk(1, 2).to_values("file.path")
    assert sorted(chunk_0 + chunk_1) == sorted(
        f"f_{i:02d}.json" for i in range(20) if i % 2
    )

    # With by=, sample() does not depend on sys__id and still uses a filtered
    # listing on a fresh directory, matching the whole listing once present.
    uri2 = _make_dir("parity_by")

    sampled_by_filtered = sorted(
        dc.read_storage(uri2, session=test_session)
        .filter(is_json)
        .sample(5, seed=123, by="file.path")
        .to_values("file.path")
    )
    assert len(written) == 1

    dc.read_storage(uri2, session=test_session).exec()
    sampled_by_whole = sorted(
        dc.read_storage(uri2, session=test_session)
        .filter(is_json)
        .sample(5, seed=123, by="file.path")
        .to_values("file.path")
    )
    assert sampled_by_filtered == sampled_by_whole
    assert len(sampled_by_filtered) == 5


@pytest.mark.parametrize("kind", ["uris", "brace", "three"])
def test_filter_after_several_uris_saves_one_filtered_listing_per_prefix_in_one_batch(
    test_session, short_tmp, root, extra, read, written, mocker, kind
):
    scope = short_tmp.as_uri()
    batches = mocker.spy(listing_lib, "write_listings")
    prefixes = [f"{root}/dir/", f"{root}/other/"]
    if kind == "three":
        prefixes.append(f"{extra}/")
    uris = f"{root}/{{dir,other}}/" if kind == "brace" else prefixes
    want = (
        ["a.json", "d.json", "e.json", "sub/c.json"]
        if kind == "three"
        else ["a.json", "d.json", "sub/c.json"]
    )
    counts, total = ([2, 1, 1], 9) if kind == "three" else ([2, 1], 7)
    jsons = lambda: sorted(  # noqa: E731
        read(uris).filter(is_json, file_size > 10).to_values("file.path")
    )

    assert jsons() == want
    assert sorted(map(listing_lib.listing_uri_from_name, written)) == prefixes
    stored = [
        test_session.catalog.get_dataset(name, versions=None).versions[-1].num_objects
        for name in sorted(written)
    ]
    assert stored == counts and _listings(test_session, scope) == []

    saved = read(uris).filter(is_json, file_size > 10).save("jsons")
    assert sorted(saved.to_values("file.path")) == want
    assert sorted(_dependencies(test_session, saved)) == sorted(written)
    batch_sizes = lambda: [len(c.args[0]) for c in batches.call_args_list if c.args[0]]  # noqa: E731
    assert batch_sizes() == [len(prefixes)]

    assert read(uris).count() == total
    assert batch_sizes() == [len(prefixes), len(prefixes)]
    listed_uris = map(listing_lib.listing_uri_from_name, _listings(test_session, scope))
    assert sorted(listed_uris) == prefixes
    assert jsons() == want and len(written) == len(prefixes)


def test_union_different_filters_read_own_rows(root, read, written):
    both = read([f"{root}/dir/", f"{root}/other/"])
    assert both.filter(is_json).count() == 3
    assert both.filter(file_size > 100).count() == 2
    assert both.filter(is_json).count() == 3 and len(written) == 4
    assert both.count() == 7
    assert both.filter(file_size > 100).count() == 2 and len(written) == 4


@pytest.mark.parametrize("case", ["user_union", "later_sys"])
def test_filter_after_union_does_not_push_for_user_union_or_later_sys(
    test_session, root, read, written, case
):
    if case == "user_union":
        chain = read(f"{root}/dir/").union(read(f"{root}/other/")).filter(is_json)
        want = ["a.json", "d.json", "sub/c.json"]
    else:
        labels = dc.read_values(path=["a.json", "x"], session=test_session)
        chain = (
            read([f"{root}/dir/", f"{root}/other/"])
            .filter(is_json)
            .subtract(labels, on="file.path", right_on="path")
        )
        want = ["d.json", "sub/c.json"]
    assert sorted(chain.to_values("file.path")) == want
    assert written == [] and len(_listings(test_session, root)) == 2


def test_delta_read_saves_the_whole_listing(test_session, root, read, written):
    def save():
        return read(delta=True, update=True).filter(is_json).save("delta")

    assert save().count() == 4
    _add(root, "new.json")

    assert save().count() == 5
    assert written == []
    assert len(set(_listings(test_session, root))) == 1


WHOLE_READS = {
    "sys.rand": lambda c: c.filter(file_size > 5, C("sys.rand") >= 0),
    "SYS.ID": lambda c: c.filter(file_size > 5, C("SYS.ID") > 0),
    "rowid": lambda c: c.filter(file_size > 5, C("rowid") > 0),
    "named-binds": lambda c: c.filter(
        file_path == bindparam("p", "a.json"), file_path == bindparam("p", "img1.jpg")
    ),
    "filter-after-limit": lambda c: c.limit(5).filter(file_size > 5),
    "no-filter": lambda c: c,
    "mixed-or-with-size": lambda c: c.filter(
        (file_path.glob("*.json")) | (file_size > 10)
    ),
    "branches-union": lambda c: c.filter(is_json).union(c.filter(file_size < 30)),
    "branches-merge": lambda c: c.filter(is_json).merge(
        c.filter(file_size < 30), on="file.etag", inner=True
    ),
}


@pytest.mark.parametrize("whole_read", WHOLE_READS)
def test_read_saves_the_whole_listing_when_a_filtered_one_cannot_serve_it(
    test_session, root, read, written, whole_read
):
    if (
        whole_read in ("rowid", "SYS.ID")
        and test_session.catalog.warehouse.db.dialect.name != "sqlite"
    ):
        pytest.skip(f"{whole_read} is SQLite-only")
    assert WHOLE_READS[whole_read](read()).count() > 0

    assert written == []
    assert len(_listings(test_session, root)) == 1


def test_rows_read_with_their_sys_columns_come_from_the_whole_listing(
    extra, read, written
):
    records = read().filter(is_json)._query.to_db_records()
    whole = read()._query.to_db_records()
    assert records == [r for r in whole if r["file__path"].endswith(".json")]
    assert written == []

    with read(extra).filter(is_json)._query.as_iterable(uses_sys=True) as rows:
        rows = list(rows)

    assert len(rows) == 1
    assert written == []


def test_chunks_of_a_query_read_whole_listings(
    test_session, short_tmp, root, extra, read, written, monkeypatch
):
    with monkeypatch.context() as chunk:
        chunk.setenv("DATACHAIN_QUERY_CHUNK_INDEX", "0")
        chunk.setenv("DATACHAIN_QUERY_CHUNK_TOTAL", "1")
        assert read(f"{root}/dir/").filter(is_json).count() == 2
    in_other = read(f"{root}/other/").filter(is_json)

    assert in_other.union(read(extra).filter(is_json)).chunk(0, 1).count() == 2
    assert written == []
    assert len(_listings(test_session, short_tmp.as_uri())) == 3


def test_listing_save_saves_the_whole_listing_of_a_glob_uri(
    test_session, root, read, written
):
    saved = dc.list_storage(f"{root}/dir/*.json", session=test_session).save()

    assert saved.to_values("file.path") == ["a.json"]
    assert written == []
    assert read(f"{root}/dir/").count() == 6


def test_rerun_reuses_the_dataset_and_udf_results_of_an_unchanged_filtered_listing(
    root, read, written, monkeypatch
):
    monkeypatch.setattr("datachain.query.session.is_script_run", lambda: True)
    calls, fail = [], True

    def double(n: int) -> int:
        calls.append(n)
        if fail and len(calls) == 3:
            raise RuntimeError("stop")
        return 2 * n

    def save(**kwargs):
        reset_session_job_state()
        chain = read(f"{root}/**/*.json", **kwargs).settings(batch_size=1)
        chain = chain.map(n=lambda file: len(file.path), output=int)
        return chain.map(m=double).save("sizes")

    with pytest.raises(RuntimeError, match="stop"):
        save()
    fail = False
    _add(root, "new.txt")
    saved = save(update=True)

    assert sorted(saved.to_list("file.path", "n", "m")) == sorted(
        (path, len(path), 2 * len(path)) for path in FILES if path.endswith(".json")
    )
    assert save(update=True).version == "1.0.0"
    _add(root, "dir/new.json")
    assert save().version == "1.0.0"
    assert len(written) == 3
    assert len(calls) == 5  # only the rows the first run did not map

    saved = save(update=True)
    assert saved.version == "1.0.1"
    assert saved.count() == 5


TREE = {
    "meta": {
        "metadata_1.json": '{"a": 1}',
        "sub": {"metadata_2.json": '{"a": 2}', "x.txt": "x", "deep": {"y.txt": "y"}},
        "{x}": {"metadata_3.json": '{"a": 3}'},
    },
    "other.json": '{"a": 4}',
}


@pytest.mark.parametrize("cloud_type", ["s3", "gs"], indirect=True)
@pytest.mark.parametrize("version_aware", [False, True], indirect=True)
@pytest.mark.parametrize("tree", [TREE], indirect=True)
def test_cloud_read_lists_only_the_scope_of_its_path_conditions(
    cloud_test_catalog, mocker
):
    ctc = cloud_test_catalog
    is_gcs = ctc.server.kind == "gs"
    listed = mocker.spy(RangeListedClient, "scandir")
    requests = mocker.spy(GCSFileSystem, "_call")
    chain = dc.read_storage(ctc.src_uri, session=ctc.session)

    in_sub = chain.filter(func.path.parent("file.path") == "meta/sub")
    assert sorted(in_sub.to_values("file.path")) == [
        "meta/sub/metadata_2.json",
        "meta/sub/x.txt",
    ]
    braces = chain.filter(C("file.path").glob("meta/{x}/*.json"), C("file.size") > 0)
    assert braces.to_values("file.path") == ["meta/{x}/metadata_3.json"]
    uri = f"{ctc.src_uri}/meta/sub/*.json"
    assert dc.read_json(uri, session=ctc.session).to_values("json.a") == [2]

    json_glob = "**.json" if is_gcs else None
    assert {
        (call.args[1], call.kwargs.get("method"), call.kwargs.get("glob"))
        for call in listed.call_args_list
    } == {
        ("meta/", "prefix", None),
        ("meta/{x}/", "prefix", json_glob),
        ("meta/sub/", "level", json_glob),
    }
    match_globs = {
        call.kwargs.get("matchGlob")
        for call in requests.call_args_list
        if call.args[2] == "b/{}/o"
    }
    assert match_globs == ({None, "**.json"} if is_gcs else set())
    assert _listings(ctc.session, ctc.src_uri) == []
    assert chain.count() == 6


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
@pytest.mark.parametrize("tree", [TREE], indirect=True)
def test_unfiltered_cloud_prefix_read_writes_whole_listing(cloud_test_catalog, written):
    ctc = cloud_test_catalog
    prefix_uri = f"{ctc.src_uri}/meta/"
    chain = dc.read_storage(prefix_uri, session=ctc.session)

    assert chain.count() == 5
    assert written == []
    assert _listings(ctc.session, prefix_uri) == [
        listing_lib.parse_listing_uri(prefix_uri)[0]
    ]


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [True], indirect=True)
@pytest.mark.parametrize("tree", [TREE], indirect=True)
def test_narrowed_reads_with_and_without_versions_save_separate_filtered_listings(
    cloud_test_catalog, written
):
    ctc = cloud_test_catalog

    def jsons(**kwargs):
        chain = dc.read_storage(ctc.src_uri, session=ctc.session, **kwargs)
        return sorted(chain.filter(is_json).to_values("file.path"))

    assert jsons() == jsons(versions=False) == jsons()

    with_versions, current = written
    assert current.startswith(listing_lib.CURRENT_LISTING_PREFIX)
    assert not with_versions.startswith(listing_lib.CURRENT_LISTING_PREFIX)
    assert listing_lib.listing_uri_from_name(current) == f"{ctc.src_uri}/"


class FakeGCS:
    # a bucket behind GCSFileSystem._call that lists as GCS documents it, matchGlob
    # included; a request scans at most 250 keys

    def __init__(self, keys):
        self.keys = sorted(keys)
        self.requests = []  # (matchGlob, items returned)
        self.probes = 0  # requests for one key
        self.fail_after = None  # this many requests list; the next finds no bucket

    async def call(self, fs, method, path, *args, **params):
        assert (method, path, params.get("delimiter")) == ("GET", "b/{}/o", None)
        limit, glob = params["maxResults"], params.get("matchGlob") or "**"
        if limit > 1 and len(self.requests) == self.fail_after:
            raise FileNotFoundError("no bucket")
        # the documented form: ** and the text that ends the name
        assert glob.startswith("**") and not set("*?\\") & set(glob[2:])
        prefix, token = params.get("prefix") or "", params.get("pageToken") or ""
        start, end = params.get("startOffset") or "", params.get("endOffset")
        keys = [
            key
            for key in self.keys
            if key.startswith(prefix) and key >= start and key > token
            if end is None or key < end
        ]
        page = keys[:250]
        items = [key for key in page if key.endswith(glob[2:])][:limit]
        if len(items) == limit:
            page = page[: page.index(items[-1]) + 1]
        self.probes += limit == 1
        self.requests += [(params.get("matchGlob"), len(items))] * (limit > 1)
        updated = "2026-10-01T00:00:00Z"
        listed = {
            "items": [{"name": k, "size": "7", "updated": updated} for k in items]
        }
        return listed | ({"nextPageToken": page[-1]} if len(page) < len(keys) else {})


@pytest.fixture
def fake_gcs(mocker, monkeypatch):
    keys = [f"logs/d{i % 30:02}/file_{i:05}.bin" for i in range(3000)]
    keys += [f"logs/d{i % 30:02}/metadata_{i:05}.json" for i in range(0, 3000, 50)]
    keys += ["logs/d00/sub/metadata_x.json", "logs/d00/other.json"]
    keys += ["other/metadata_y.json", "top.json"]
    fake = FakeGCS(keys)
    mocker.patch.object(GCSFileSystem, "_call", autospec=True, side_effect=fake.call)
    monkeypatch.setattr(GCSClient, "LIST_PAGE_SIZE", 100)
    return fake


@pytest.mark.parametrize("case", ["glob", "root", "per_scan", "errors"])
def test_gcs_match_glob(test_session, fake_gcs, case):
    kw = {"session": test_session, "anon": True}

    def run(read):
        fake_gcs.requests.clear()
        paths, items = sorted(read()), Counter()
        for glob, count in fake_gcs.requests:
            items[glob] += count
        return paths, items

    if case == "glob":
        uri = "gs://fake/logs/**/metadata_*.json"
        want = [k for k in fake_gcs.keys if k.startswith("logs/") and "/metadata_" in k]
        reads = (
            lambda: dc.read_storage(uri, **kw).to_values("file.path"),
            lambda: (
                dc.read_storage("gs://fake/logs/", **kw)
                .filter(file_path.glob("*/metadata_*.json"), file_size > 0)
                .to_values("file.path")
            ),
            lambda: [r.path for r in dc.list_storage(uri, **kw)],
        )
        for read in reads:
            assert run(read) == (want, {"**.json": 62})
            assert len(fake_gcs.requests) > 10
        assert _listings(test_session, "gs://fake/") == []
        assert run(reads[0]) == (want, {})
    elif case == "root":
        jsons = [k for k in fake_gcs.keys if k.endswith(".json")]
        bins = [k for k in fake_gcs.keys if k.endswith(".bin")]

        def root_read(*filters):
            chain = dc.read_storage("gs://fake/", **kw)
            return (chain.filter(*filters) if filters else chain).to_values("file.path")

        assert run(lambda: root_read(is_json)) == (jsons, {"**.json": len(jsons)})
        assert run(root_read) == (fake_gcs.keys, {None: len(fake_gcs.keys)})
        assert run(lambda: root_read(file_path.glob("*.bin"))) == (bins, {})
    elif case == "per_scan":
        uris = ["gs://fake/logs/**/*.bin", "gs://fake/other/**/*.json"]
        want = [
            *(k for k in fake_gcs.keys if k.endswith(".bin")),
            "other/metadata_y.json",
        ]
        for read in (
            lambda: [r.path for r in dc.list_storage(uris, **kw)],
            lambda: dc.read_storage(uris, **kw).to_values("file.path"),
        ):
            assert run(read) == (want, {"**.bin": 3000, "**.json": 1})
        assert _listings(test_session, "gs://fake/") == []
    else:
        assert dc.read_storage("gs://fake/logs/**/*.parquet", **kw).count() == 0
        assert list(dc.list_storage("gs://fake/logs/**/*.parquet", **kw)) == []
        with pytest.raises(FileNotFoundError):
            dc.read_storage("gs://fake/missing/**/*.parquet", **kw).count()
        probes = fake_gcs.probes
        assert (
            dc.read_storage("gs://fake/", **kw)
            .filter(file_path.glob("missing_prefix/*.parquet"))
            .count()
            == 0
        )
        assert fake_gcs.probes == probes
        with pytest.raises(FileNotFoundError):
            dc.read_storage("gs://fake/missing/", **kw).filter(file_size > 5).count()
        assert fake_gcs.probes == probes
        fake_gcs.fail_after = len(fake_gcs.requests) + 3
        with pytest.raises(FileNotFoundError, match="no bucket"):
            dc.read_storage("gs://fake/logs/**/*.json", **kw).count()
        fake_gcs.fail_after = None
        assert dc.read_storage("gs://fake/logs/**/*.json", **kw).count() == 62


def test_persist_stops_filter_pushdown_into_listing(
    test_session, root, read, monkeypatch
):
    writes = []
    writer = listing_lib._listing_writer

    def record(uri, name, *args, **kwargs):
        writes.append(name)
        return writer(uri, name, *args, **kwargs)

    monkeypatch.setattr(listing_lib, "_listing_writer", record)

    files = read().persist()

    assert files.filter(is_json).count() == 4
    assert files.filter(file_size > 100).count() == 2
    expected_name = listing_lib.parse_listing_uri(root)[0]
    assert writes == [expected_name]
    assert _listings(test_session, root) == [expected_name]
    listing = test_session.catalog.get_dataset(expected_name, versions=None)
    assert listing.description is None
    rows = test_session.catalog.ls_dataset_rows(listing, listing.latest_version)
    assert sorted(row["file__path"] for row in rows) == sorted(FILES)


def test_persist_after_filter_pushes_only_the_filter_before_persist(
    test_session, read, written
):
    chain = read().filter(is_json).persist().filter(file_size > 10)

    assert sorted(chain.to_values("file.path")) == [
        "dir/a.json",
        "dir/sub/c.json",
        "other/d.json",
    ]
    assert len(written) == 1
    listing = test_session.catalog.get_dataset(written[0], versions=None)
    assert listing.versions[-1].num_objects == 4
    assert listing.description == "path GLOB '*.json'"


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [True], indirect=True)
@pytest.mark.parametrize("tree", [TREE], indirect=True)
def test_versions_all_filtered_listing_keeps_deleted_and_checks_verified_cache(
    cloud_test_catalog, written
):
    ctc = cloud_test_catalog
    client = ctc.catalog.get_client(ctc.src_uri)
    client.fs.rm(f"{ctc.src_uri}/other.json")
    client.fs.rm(f"{ctc.src_uri}/meta/sub/x.txt")

    def read_filtered(**kwargs):
        return dc.read_storage(ctc.src_uri, session=ctc.session, **kwargs).filter(
            is_json
        )

    assert sorted(read_filtered(versions=True).to_values("file.path")) == [
        "meta/metadata_1.json",
        "meta/sub/metadata_2.json",
        "meta/{x}/metadata_3.json",
    ]
    all_rows = read_filtered(versions="all").to_list("file.path", "file.is_deleted")
    assert ("other.json", True) in all_rows
    assert all(path.endswith(".json") for path, _ in all_rows)
    assert len(set(written)) == 2
    all_ds = ctc.session.catalog.get_dataset(written[1], versions=None)
    assert (all_ds.versions[-1].content_hash or "").endswith(
        listing_lib.VERSIONS_COMPLETE
    )

    # An unverified cached whole listing is still rejected by versions="all".
    dc.read_storage(ctc.src_uri, session=ctc.session).exec()
    (whole_name,) = _listings(ctc.session, ctc.src_uri)
    whole_ds = ctc.session.catalog.get_dataset(whole_name, versions=None)
    ctc.session.catalog.metastore.update_dataset_version(
        whole_ds, whole_ds.latest_version, content_hash="listing-v2:0:0"
    )
    with pytest.raises(ValueError, match="verified version history"):
        read_filtered(versions="all").count()
    assert ("other.json", True) in read_filtered(versions="all", update=True).to_list(
        "file.path", "file.is_deleted"
    )


def test_save_to_external_uses_filtered_listing_and_records_dependency(
    test_session, root, read, written, tmp_path
):
    if not test_session.catalog._allows_local_storage():
        pytest.skip("Local external storage is not supported on this metastore")
    out = tmp_path / "jsons.parquet"
    saved = read().filter(is_json).save("ext_jsons", to=out)

    assert saved.count() == 4
    assert len(written) == 1
    assert _listings(test_session, root) == []
    assert _dependencies(test_session, saved) == written
