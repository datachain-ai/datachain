import os
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

import datachain as dc
from datachain.client import Client
from datachain.dataset import DatasetStatus
from datachain.error import ConcurrentDatasetModificationError
from datachain.lib import listing
from datachain.lib.file import File
from datachain.lib.listing import (
    LISTING_BATCH_SIZE,
    _sanitize_ds_name,
    get_listing,
    list_pages,
    parse_listing_uri,
    rows_digest,
)
from tests.data import ENTRIES


def test_list_pages_rows(cloud_test_catalog):
    ctc = cloud_test_catalog
    catalog = ctc.catalog
    pages = list_pages(f"{ctc.src_uri}/cats", catalog.cache, catalog.client_config)

    files = sorted((row for page in pages for row in page), key=lambda row: row.path)

    entries = sorted(
        [e for e in ENTRIES if e.path.startswith("cats/")], key=lambda e: e.path
    )
    for cat_file, cat_entry in zip(files, entries, strict=True):
        assert cat_file.source == ctc.src_uri
        assert cat_file.path == cat_entry.path
        assert cat_file.size == cat_entry.size
        assert cat_file.etag is not None
        # If version_aware is not passed it is enforced to be True internally
        if catalog.client_config.get("version_aware", True):
            assert cat_file.version is not None
        else:
            assert cat_file.version == ""
        assert cat_file.is_latest == cat_entry.is_latest
        assert cat_file.location is None


def test_read_storage_percent_encoding_is_opaque_across_backends(
    cloud_test_catalog_upload,
):
    ctc = cloud_test_catalog_upload
    src_uri = ctc.src_uri
    catalog = ctc.catalog

    prefix = "dir with space"
    payloads = {
        "hello#.txt": b"hi#",
        "file with space.txt": b"h i",
        "file%20literal.txt": b"hi %20",
    }
    # Windows does not allow '?' in file names; include only for non-file backends.
    if not str(src_uri).startswith("file://") or sys.platform != "win32":
        payloads["he?llo.txt"] = b"hi"

    for name, content in payloads.items():
        File.upload(content, f"{src_uri}/{prefix}/{name}", catalog)

    # Reading via the literal (non-encoded) storage URI works.
    listed = dc.read_storage(f"{src_uri}/{prefix}", session=ctc.session).to_values(
        "file"
    )
    listed_paths = {f.path for f in listed}
    expected_paths = (
        set(payloads)
        if str(src_uri).startswith("file://")
        else {f"{prefix}/{name}" for name in payloads}
    )
    assert listed_paths == expected_paths

    # Percent-encoding is treated literally: it addresses a different prefix.
    encoded_prefix = "dir%20with%20space"
    with pytest.raises(FileNotFoundError, match=r"dir%20with%20space"):
        dc.read_storage(
            f"{src_uri}/{encoded_prefix}",
            session=ctc.session,
        ).to_values("file")

    # And addressing a specific key with %20 in the path fails.
    for name in payloads:
        with pytest.raises(FileNotFoundError):
            File.at(
                f"{src_uri}/{encoded_prefix}/{name}",
                session=ctc.session,
            ).read()


def test_parse_listing_uri(cloud_test_catalog, cloud_type):
    ctc = cloud_test_catalog
    dataset_name, listing_uri, listing_path = parse_listing_uri(f"{ctc.src_uri}/dogs")
    assert dataset_name == _sanitize_ds_name(f"lst__{ctc.src_uri}/dogs/")
    assert listing_uri == f"{ctc.src_uri}/dogs/"
    if cloud_type == "file":
        assert listing_path == ""
    else:
        assert listing_path == "dogs/"


@pytest.mark.parametrize(
    "cloud_type",
    ["s3", "azure", "gs"],
    indirect=True,
)
def test_parse_listing_uri_with_glob(cloud_test_catalog):
    ctc = cloud_test_catalog
    dataset_name, listing_uri, listing_path = parse_listing_uri(f"{ctc.src_uri}/dogs/*")
    assert dataset_name == _sanitize_ds_name(f"lst__{ctc.src_uri}/dogs/")
    assert listing_uri == f"{ctc.src_uri}/dogs/"
    assert listing_path == "dogs/*"


def test_listing_update_unchanged_keeps_old_version(test_session, tmp_dir):
    """update=True with unchanged files should keep old listing version and UUID."""
    (tmp_dir / "a.txt").write_text("hello")
    (tmp_dir / "b.txt").write_text("world")
    uri = tmp_dir.as_uri()

    dc.read_storage(uri, session=test_session).exec()

    ds_name, _, _, _ = get_listing(uri, test_session)
    catalog = test_session.catalog
    ds = catalog.get_dataset(ds_name, versions=None)
    assert ds.latest_version == "1.0.0"
    original_uuid = ds.get_version("1.0.0").uuid
    original_finished_at = ds.get_version("1.0.0").finished_at

    # Re-list with update=True — same files
    dc.read_storage(uri, session=test_session, update=True).exec()

    ds = catalog.get_dataset(ds_name, versions=None)
    assert ds.latest_version == "1.0.0"
    assert ds.get_version("1.0.0").uuid == original_uuid
    assert len(ds.versions) == 1
    # finished_at is bumped so the TTL window is refreshed on no-op re-save
    assert ds.get_version("1.0.0").finished_at > original_finished_at


def test_listing_refresh_when_expired_after_construction(
    test_session, tmp_dir, monkeypatch
):
    """Regression test for ``AssertionError: self.listing_fn`` raised from
    ``DatasetQuery.resolve_listing`` when the listing dataset exists at chain
    construction time but is detected as expired at execution time. The
    listing function must be attached unconditionally so the refresh path can
    invoke it.
    """
    (tmp_dir / "a.txt").write_text("hello")
    uri = tmp_dir.as_uri()

    dc.read_storage(uri, session=test_session).exec()

    chain = dc.read_storage(uri, session=test_session)
    monkeypatch.setattr("datachain.lib.listing.LISTING_TTL", -1)

    assert chain.count() == 1


def test_listing_update_changed_creates_new_version(test_session, tmp_dir):
    """update=True with changed files should create a new listing version."""
    (tmp_dir / "a.txt").write_text("hello")
    uri = tmp_dir.as_uri()

    dc.read_storage(uri, session=test_session).exec()

    ds_name, _, _, _ = get_listing(uri, test_session)
    catalog = test_session.catalog
    ds = catalog.get_dataset(ds_name, versions=None)
    original_uuid = ds.get_version("1.0.0").uuid

    # Add a file and re-list
    (tmp_dir / "b.txt").write_text("world")
    dc.read_storage(uri, session=test_session, update=True).exec()

    ds = catalog.get_dataset(ds_name, versions=None)
    assert ds.latest_version == "2.0.0"
    assert ds.get_version("2.0.0").uuid != original_uuid


def test_listing_update_unchanged_preserves_chain_hash(test_session, tmp_dir):
    """Chain hash should stay stable when listing content hasn't changed."""
    (tmp_dir / "a.txt").write_text("hello")
    uri = tmp_dir.as_uri()

    chain1 = dc.read_storage(uri, session=test_session)
    chain1._query.resolve_listing()
    hash1 = chain1._query.hash()

    # Re-list with update=True — same content
    chain2 = dc.read_storage(uri, session=test_session, update=True)
    chain2._query.resolve_listing()
    hash2 = chain2._query.hash()

    assert hash1 == hash2


def _digest(storage: str, *files: File) -> int:
    with_etag = not Client.get_implementation(storage).PINNED_VERSION_IS_IMMUTABLE
    return rows_digest([listing.file_row(f) for f in files], with_etag)


def test_listing_digest_counts_duplicates_in_any_order():
    a, b = File(path="a.jpg", etag="e1"), File(path="b.jpg", etag="e2")
    assert _digest("s3://bucket", a, a, b) == _digest("s3://bucket", b, a, a)
    assert _digest("s3://bucket", a, a, b) != _digest("s3://bucket", a, b, b)
    assert _digest("s3://bucket", a, a, b) != _digest("s3://bucket", a, b)


def _save_listing(session, uri: str, file: File):
    """Save ``file`` as a listing of ``uri``; return the listing dataset."""
    name, _, _ = parse_listing_uri(uri)

    def pages(uri, cache, client_config, encode, *, client=None, **_):
        return [encode([listing.file_row(file)])]

    with patch.object(listing, "list_pages", side_effect=pages):
        listing.write_listing(uri, name, session, {})
    return session.catalog.get_dataset(name, versions=None)


def _etags(session, name: str, version: str) -> list:
    return _values(session, name, version, "etag")


def _values(session, name: str, version: str, column: str) -> list:
    metastore = session.catalog.metastore
    chain = dc.read_dataset(
        name,
        namespace=metastore.system_namespace_name,
        project=metastore.listing_project_name,
        version=version,
        session=session,
    )
    return sorted(chain.to_values(f"file.{column}"))


@pytest.mark.parametrize(
    "storage,etag_counts",
    [("s3://bucket", False), ("gs://bucket", False), ("az://container", True)],
    ids=["s3", "gs", "azure"],
)
def test_listing_digest_etag_counts_only_where_versions_change(storage, etag_counts):
    fp1 = _digest(storage, File(path="x.jpg", version="v1", etag="e1"))
    fp2 = _digest(storage, File(path="x.jpg", version="v1", etag="e2"))
    assert (fp1 != fp2) == etag_counts


def test_listing_digest_changes_when_version_stops_being_latest():
    fp1 = _digest("s3://bucket", File(path="x.jpg", version="v1"))
    fp2 = _digest("s3://bucket", File(path="x.jpg", version="v1", is_latest=False))
    assert fp1 != fp2


@pytest.mark.parametrize(
    "storage",
    ["s3://bucket", "gs://bucket", "az://container"],
    ids=["s3", "gs", "azure"],
)
def test_listing_digest_changes_when_size_changes(storage):
    fp1 = _digest(storage, File(path="x.jpg", version="v1", etag="e1", size=10))
    fp2 = _digest(storage, File(path="x.jpg", version="v1", etag="e1", size=20))
    assert fp1 != fp2


def test_listing_digest_counts_the_source():
    file = File(path="x.jpg", version="v1", etag="e1")
    a, b = File(source="s3://a", **file.model_dump(include={"path", "version"})), file
    assert _digest("s3://bucket", a) != _digest("s3://bucket", b)


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="tzset is unavailable")
def test_unversioned_digest_distinguishes_naive_times_across_dst_gap(monkeypatch):
    a, b = (File(path="x", last_modified=datetime(2026, 3, 8, h, 30)) for h in (2, 3))
    try:
        with monkeypatch.context() as patch:
            patch.setenv("TZ", "America/Los_Angeles")
            time.tzset()
            assert _digest("s3://bucket", a) != _digest("s3://bucket", b)
    finally:
        time.tzset()


def test_unversioned_digest_preserves_microseconds():
    dt = datetime(2243, 1, 1, tzinfo=UTC)
    a, b = (File(path="x", last_modified=dt.replace(microsecond=us)) for us in (1, 2))
    assert _digest("s3://bucket", a) != _digest("s3://bucket", b)


def test_listing_without_digest_is_not_reused(test_session):
    uri = "s3://bucket/data/"
    file = File(path="x.jpg", version="v1", etag="e1")
    ds = _save_listing(test_session, uri, file)
    assert ds.get_version("1.0.0").content_hash.startswith("listing-v2:")
    test_session.catalog.metastore.update_dataset_version(
        ds, "1.0.0", content_hash=None
    )

    ds = _save_listing(test_session, uri, file)

    assert [v.version for v in ds.versions] == ["1.0.0", "2.0.0"]


def test_gc_keeps_a_jobless_listing_that_runs_for_hours(test_session):
    uri = "s3://bucket/data/"
    name, _, _ = parse_listing_uri(uri)
    catalog = test_session.catalog
    clock = [0.0]

    def pages(uri, cache, client_config, encode, *, client=None, **_):
        yield encode([listing.file_row(File(path="a.jpg", etag="e1"))])
        ds = catalog.get_dataset(name, versions=None)
        catalog.metastore.update_dataset_version(
            ds,
            ds.versions[0].version,
            created_at=datetime.now(UTC) - timedelta(hours=2),
        )
        clock[0] += 2 * 3600
        yield encode([])  # an empty page of delete/folder markers still refreshes TTL
        catalog.cleanup_dataset_versions()
        yield encode([listing.file_row(File(path="b.jpg", etag="e2"))])

    with (
        patch.object(listing, "list_pages", side_effect=pages),
        patch.object(listing.time, "monotonic", side_effect=lambda: clock[0]),
    ):
        listing.write_listing(uri, name, test_session, {})

    assert _etags(test_session, name, "1.0.0") == ["e1", "e2"]


def test_listing_creates_no_job(test_session, tmp_dir, mocker):
    (tmp_dir / "a.txt").write_text("a")
    create_job = mocker.spy(test_session.catalog.metastore, "create_job")
    for update in (False, True):
        dc.read_storage(tmp_dir.as_uri(), session=test_session, update=update).exec()
    create_job.assert_not_called()


def test_listing_links_job_once(test_session, tmp_dir, mocker):
    (tmp_dir / "a.txt").write_text("a")
    metastore = test_session.catalog.metastore
    job_id = test_session.get_or_create_job().id
    link = mocker.spy(metastore, "link_dataset_version_to_job")

    dc.read_storage(tmp_dir.as_uri(), session=test_session).exec()

    name, *_ = get_listing(tmp_dir.as_uri(), test_session)
    version = metastore.get_dataset_version_for_job_ancestry(
        name, metastore.system_namespace_name, metastore.listing_project_name, job_id
    )
    assert version is not None
    link.assert_called_once_with(version.id, job_id, is_creator=True)


def test_unchanged_refresh_leaves_a_version_saved_meanwhile(test_session):
    uri = "s3://bucket/data/"
    name, _, _ = parse_listing_uri(uri)
    old, new = File(path="x.jpg", etag="e1"), File(path="y.jpg", etag="e2")
    first = _save_listing(test_session, uri, old).get_version("1.0.0")

    def racing(uri, cache, client_config, encode, *, client=None, **_):
        yield encode([listing.file_row(old)])
        _save_listing(test_session, uri, new)

    with patch.object(listing, "list_pages", side_effect=racing):
        listing.write_listing(uri, name, test_session, {})

    ds = test_session.catalog.get_dataset(name, versions=None)
    latest = ds.latest_complete_version
    assert ds.get_version("1.0.0").finished_at == first.finished_at
    assert _etags(test_session, name, latest) == ["e2"]


def test_overlapping_unchanged_refreshes_reuse_version(test_session):
    uri = "s3://bucket/data/"
    name, _, _ = parse_listing_uri(uri)
    entry = File(path="x.jpg", etag="e1")
    _save_listing(test_session, uri, entry)
    nested = True

    def overlapping(uri, cache, client_config, encode, *, client=None, **_):
        nonlocal nested
        yield encode([listing.file_row(entry)])
        if nested:
            nested = False
            listing.write_listing(uri, name, test_session, {})

    with patch.object(listing, "list_pages", side_effect=overlapping):
        listing.write_listing(uri, name, test_session, {})

    ds = test_session.catalog.get_dataset(name, versions=None)
    assert [v.version for v in ds.versions] == ["1.0.0"]


@pytest.mark.parametrize(
    "storage,version,reused",
    [
        ("s3://bucket", "v1", True),
        ("gs://bucket", "v1", True),
        ("az://container", "v1", False),
        ("s3://bucket", "", False),
    ],
    ids=["s3", "gs", "azure", "unversioned"],
)
def test_listing_save_reuses_version_only_when_etag_does_not_count(
    test_session, storage, version, reused
):
    uri = f"{storage}/data/"
    name, _, _ = parse_listing_uri(uri)
    ds = _save_listing(
        test_session, uri, File(path="x.jpg", version=version, etag="e1")
    )
    original_uuid = ds.get_version("1.0.0").uuid

    ds = _save_listing(
        test_session, uri, File(path="x.jpg", version=version, etag="e2")
    )

    assert len(ds.versions) == (1 if reused else 2)
    assert ds.get_version("1.0.0").uuid == original_uuid
    assert _etags(test_session, name, "1.0.0") == ["e1"]


@pytest.mark.parametrize("version", ["v1", ""], ids=["version-id", "no-version-id"])
def test_listing_save_reuses_version_after_last_modified_change_only_with_version_id(
    test_session, version
):
    uri = "s3://bucket/data/"
    listed = datetime(2026, 1, 1, tzinfo=UTC)
    old = File(path="x.jpg", version=version, etag="e1", last_modified=listed)
    new = old.model_copy(update={"last_modified": listed + timedelta(days=1)})
    _save_listing(test_session, uri, old)

    ds = _save_listing(test_session, uri, new)
    assert ds.latest_version == ("1.0.0" if version else "2.0.0")
    assert _values(test_session, ds.name, "1.0.0", "last_modified") == [listed]
    if not version:
        assert _values(test_session, ds.name, "2.0.0", "last_modified") == [
            new.last_modified
        ]
    assert _save_listing(test_session, uri, new).latest_version == ds.latest_version


@pytest.mark.parametrize(
    "tree", [{"deleted": {"gone": "one", "kept": "two"}}], indirect=True
)
@pytest.mark.parametrize("version_aware", [True], indirect=True)
def test_listing_update_drops_deleted_file_on_versioned_storage(cloud_test_catalog):
    ctc = cloud_test_catalog
    uri = f"{ctc.src_uri}/deleted/"
    dc.read_storage(uri, session=ctc.session).exec()

    client = ctc.catalog.get_client(ctc.src_uri)
    client.fs.rm(client.get_uri("deleted/gone"))

    paths = dc.read_storage(uri, session=ctc.session, update=True).to_values(
        "file.path"
    )
    assert paths == ["deleted/kept"]


def test_listing_digest_of_null_versions():
    t1 = datetime(2026, 10, 1, tzinfo=UTC)
    t2 = datetime(2026, 10, 2, tzinfo=UTC)
    file = File(path="x.jpg", version="null", etag="e1", last_modified=t1)
    deleted = file.model_copy(
        update={"etag": "", "is_latest": False, "is_deleted": True}
    )

    def fp(f, **changes):
        return _digest("s3://bucket", f.model_copy(update=changes))

    assert fp(file) == fp(file, last_modified=t2)
    assert fp(file) != fp(file, etag="e2")
    assert fp(deleted) != fp(deleted, last_modified=t2)
    assert fp(deleted) != fp(deleted, is_deleted=False)


@pytest.mark.parametrize("is_studio", [True])
@pytest.mark.parametrize(
    "pattern,recursive,expected",
    [
        ("", True, ["a.txt", "b.csv", "sub/c.txt"]),
        ("", False, ["a.txt", "b.csv"]),
        ("/*.txt", True, ["a.txt"]),
        ("/**/*.txt", True, ["a.txt", "sub/c.txt"]),
        ("/sub/", True, ["sub/c.txt"]),
        ("/a.txt", True, ["a.txt"]),
    ],
    ids=["dir", "not-recursive", "glob", "recursive-glob", "subdir", "file"],
)
def test_read_storage_in_studio_reads_local_paths_without_listing(
    test_session, local_tree, studio_job, pattern, recursive, expected
):
    chain = dc.read_storage(
        local_tree.as_uri() + pattern, recursive=recursive, session=test_session
    )
    paths = [Path(f.get_fs_path()) for f in chain.to_values("file")]
    assert sorted(p.relative_to(local_tree).as_posix() for p in paths) == expected
    assert test_session.catalog.listings() == []


@pytest.mark.parametrize(
    "is_studio,listings", [(False, 1), (True, 0)], ids=["local", "studio"]
)
def test_read_storage_saves_local_listing_only_outside_studio(
    test_session, local_tree, studio_job, listings
):
    dc.read_storage(local_tree.as_uri(), session=test_session).exec()
    assert len(test_session.catalog.listings()) == listings


@pytest.mark.parametrize("is_studio", [True])
@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
def test_read_storage_in_studio_saves_cloud_listing(cloud_test_catalog, studio_job):
    session = cloud_test_catalog.session
    dc.read_storage(cloud_test_catalog.src_uri, session=session).exec()
    assert len(session.catalog.listings()) == 1


@pytest.mark.parametrize("is_studio", [True])
def test_read_storage_in_studio_lists_local_files_again_on_each_call(
    test_session, local_tree, studio_job
):
    assert dc.read_storage(local_tree.as_uri(), session=test_session).count() == 3
    (local_tree / "d.txt").write_text("d")
    assert dc.read_storage(local_tree.as_uri(), session=test_session).count() == 4


@pytest.mark.parametrize("is_studio", [True])
def test_read_storage_in_studio_rejects_delta_on_local_paths(
    test_session, local_tree, studio_job
):
    with pytest.raises(ValueError, match="delta"):
        dc.read_storage(
            local_tree.as_uri(), delta=True, delta_on="file.path", session=test_session
        )
    temp = test_session.catalog.metastore.list_datasets_by_prefix(
        test_session.get_temp_prefix()
    )
    assert not list(temp)


@pytest.mark.parametrize("is_studio", [True])
def test_read_storage_in_studio_chunks_local_files(test_session, tmp_dir, studio_job):
    for i in range(20):
        (tmp_dir / f"{i}.txt").write_text(str(i))
    chain = dc.read_storage(tmp_dir.as_uri(), session=test_session)
    chunks = [set(chain.chunk(i, 2).to_values("file.path")) for i in range(2)]
    assert all(chunks)
    assert chunks[0] | chunks[1] == {f"{i}.txt" for i in range(20)}


@pytest.mark.parametrize("is_studio", [True])
@pytest.mark.parametrize(
    "patterns", [["/*.{txt,csv}"], ["/*.txt", "/*.csv"]], ids=["braces", "two-uris"]
)
def test_read_storage_in_studio_lists_a_directory_once_per_call(
    test_session, local_tree, studio_job, patterns
):
    uris = [local_tree.as_uri() + pattern for pattern in patterns]
    chain = dc.read_storage(uris, session=test_session)
    assert sorted(chain.to_values("file.path")) == ["a.txt", "b.csv"]
    temp = test_session.catalog.metastore.list_datasets_by_prefix(
        test_session.get_temp_prefix()
    )
    listing_project = test_session.catalog.metastore.listing_project_name
    assert len([d for d in temp if d.project.name == listing_project]) == 1


def test_read_storage_single_local_file_deterministic_hash(test_session, tmp_dir):
    (tmp_dir / "a.txt").write_text("hello")
    uri = (tmp_dir / "a.txt").as_uri()

    h1 = dc.read_storage(uri, session=test_session)._query.hash()
    h2 = dc.read_storage(uri, session=test_session)._query.hash()
    assert h1 == h2


def test_read_storage_single_local_file_hash_changes_on_edit(test_session, tmp_dir):
    f = tmp_dir / "a.txt"
    f.write_text("hello")
    uri = f.as_uri()

    h1 = dc.read_storage(uri, session=test_session)._query.hash()

    f.write_text("hello world")
    st = f.stat()
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 5 * 10**9))

    h2 = dc.read_storage(uri, session=test_session)._query.hash()
    assert h1 != h2


def test_read_storage_single_file_deterministic_hash_across_clouds(
    cloud_test_catalog,
):
    ctc = cloud_test_catalog
    uri = f"{ctc.src_uri}/description"

    h1 = dc.read_storage(uri, session=ctc.session)._query.hash()
    h2 = dc.read_storage(uri, session=ctc.session)._query.hash()
    assert h1 == h2


def test_read_storage_multiple_single_files_order_independent(test_session, tmp_dir):
    (tmp_dir / "a.txt").write_text("hello")
    (tmp_dir / "b.txt").write_text("world")
    uri_a = (tmp_dir / "a.txt").as_uri()
    uri_b = (tmp_dir / "b.txt").as_uri()

    h1 = dc.read_storage([uri_a, uri_b], session=test_session)._query.hash()
    h2 = dc.read_storage([uri_b, uri_a], session=test_session)._query.hash()
    assert h1 == h2


def test_read_storage_mixed_single_file_and_dir_deterministic(test_session, tmp_dir):
    sub = tmp_dir / "sub"
    sub.mkdir()
    (sub / "a.txt").write_text("hello")
    (sub / "b.txt").write_text("world")
    standalone = tmp_dir / "standalone.txt"
    standalone.write_text("solo")

    dir_uri = sub.as_uri()
    file_uri = standalone.as_uri()

    chain1 = dc.read_storage([dir_uri, file_uri], session=test_session)
    chain2 = dc.read_storage([dir_uri, file_uri], session=test_session)
    chain1._query.resolve_all_listings()
    chain2._query.resolve_all_listings()
    assert chain1._query.hash() == chain2._query.hash()


@pytest.mark.parametrize("settings", [None, {"batch_size": 7}])
def test_listing_insert_batch_size(test_session, tmp_dir, mocker, settings):
    # the user's batch_size tunes their UDFs, not the listing
    (tmp_dir / "a.txt").write_text("hello")
    spy = mocker.spy(test_session.catalog.warehouse, "insert_stored_rows")

    dc.read_storage(tmp_dir.as_uri(), session=test_session, settings=settings).exec()

    assert spy.call_args.args[-1] == LISTING_BATCH_SIZE


def test_overlapping_first_listings_reuse_version(test_session):
    uri = "s3://bucket/data/"
    name, _, _ = parse_listing_uri(uri)
    entry = File(path="x.jpg", etag="e1")
    nested = True

    def overlapping(uri, cache, client_config, encode, *, client=None, **_):
        nonlocal nested
        yield encode([listing.file_row(entry)])
        if nested:
            nested = False
            listing.write_listing(uri, name, test_session, {})

    with patch.object(listing, "list_pages", side_effect=overlapping):
        listing.write_listing(uri, name, test_session, {})

    ds = test_session.catalog.get_dataset(name, versions=None)
    assert [v.version for v in ds.versions] == ["2.0.0"]


def test_removed_and_rereserved_listing_does_not_clobber_replacement(test_session):
    uri = "s3://bucket/data/"
    name, _, _ = parse_listing_uri(uri)
    catalog = test_session.catalog
    old_file = File(path="a.jpg", etag="e1")
    new_file = File(path="b.jpg", etag="e2")
    _save_listing(test_session, uri, old_file)

    replacement_ds = None

    def stale_scan(uri, cache, client_config, encode, *, client=None, **_):
        nonlocal replacement_ds
        yield encode([listing.file_row(old_file), listing.file_row(new_file)])
        # Remove the in-flight 2.0.0 reservation and re-reserve 2.0.0 before A finishes
        ds = catalog.get_dataset(name, versions=None, include_incomplete=True)
        catalog.remove_dataset_version(ds, "2.0.0", keep_metadata=False)
        project = catalog.metastore.get_project(
            catalog.metastore.listing_project_name,
            catalog.metastore.system_namespace_name,
        )
        replacement_ds = catalog.create_dataset(
            name,
            project,
            columns=catalog.warehouse.dataset_row_cls.listing_columns(),
            listing=True,
            update_version="major",
        )
        assert replacement_ds.versions[0].version == "2.0.0"

    with (
        patch.object(listing, "list_pages", side_effect=stale_scan),
        pytest.raises(ConcurrentDatasetModificationError),
    ):
        listing.write_listing(uri, name, test_session, {})

    ds = catalog.get_dataset(name, versions=None, include_incomplete=True)
    assert ds.get_version("2.0.0").uuid == replacement_ds.versions[0].uuid
    assert ds.get_version("2.0.0").status == DatasetStatus.CREATED


@pytest.mark.parametrize("is_studio", [True])
def test_read_storage_in_studio_reads_a_local_file_rewritten_in_place(
    test_session, tmp_dir, studio_job
):
    path = tmp_dir / "a.txt"
    path.write_text("old")
    stat = path.stat()

    def texts():
        chain = dc.read_storage(tmp_dir.as_uri(), session=test_session)
        return chain.map(text=lambda file: file.read_text(), output=str).to_values(
            "text"
        )

    assert texts() == ["old"]
    path.write_text("new")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert texts() == ["new"]


def test_read_storage_negated_char_class_glob(test_session, tmp_dir):
    """read_storage with `[^...]` glob character class excludes matched chars."""
    (tmp_dir / "a").mkdir()
    (tmp_dir / "d").mkdir()
    (tmp_dir / "a" / "x.txt").write_text("keep")
    (tmp_dir / "d" / "x.txt").write_text("skip")

    files = dc.read_storage(f"{tmp_dir}/[^d]*/x*", session=test_session).to_values(
        "file.path"
    )
    assert files == ["a/x.txt"]
