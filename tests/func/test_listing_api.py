import json
import uuid

import pyarrow as pa
import pytest
from botocore.exceptions import ClientError

import datachain as dc
import datachain.lib.listing as listing_lib
from datachain.client.fsspec import RangeListedClient
from datachain.lib import storage_config
from datachain.lib.convert.flatten import flatten
from datachain.lib.dc import DataChain
from datachain.lib.file import File, FileRow
from datachain.lib.listing import get_listing
from datachain.lib.settings import Settings
from datachain.lib.signal_schema import SignalSchema
from datachain.query.dataset import DatasetQuery, QueryStep
from datachain.query.session import Session


def _read_listing(session, uri, versions):
    name, _, _, reused = get_listing(uri, session, versions=versions)
    assert reused
    query = DatasetQuery(name=name, session=session)
    query.resolve_listing()
    schema = SignalSchema({"sys": dc.Sys, "file": File})
    return DataChain(query, Settings(), schema).to_values("file")


@pytest.fixture
def mocked_history_listing(monkeypatch):
    from datachain.client.s3 import ClientS3

    state = {"complete": False, "scans": 0}

    async def scan(self, *args, **kwargs):
        state["scans"] += 1
        self._versions_complete = state["complete"]
        if self.fs_kwargs.get(self._REQUIRE_VERSIONS) and not state["complete"]:
            raise ClientError({"Error": {"Code": "AccessDenied"}}, "ListObjectVersions")
        yield [FileRow(self.uri, state.get("path", "key"), 1, "", "etag")]

    monkeypatch.setattr(ClientS3, "scandir", scan)
    return state


def test_all_reuses_only_verified_history_without_changing_data_identity(
    test_session, mocked_history_listing
):
    uri = "s3://history/"

    def read(versions=True, update=False):
        return dc.read_storage(
            uri, versions=versions, update=update, anon=True, session=test_session
        )

    before = read(update=True)
    assert before.to_values("file.path") == ["key"]
    name, _, _, _ = get_listing(uri, test_session)
    ns = test_session.catalog.metastore.system_namespace_name
    project = test_session.catalog.metastore.listing_project_name

    def version():
        ds = test_session.catalog.get_dataset(
            name, namespace_name=ns, project_name=project, versions=None
        )
        return ds, ds.get_version(ds.latest_version)

    old_ds, old_ver = version()
    before_hash = QueryStep(test_session.catalog, old_ds, old_ver.version).hash()
    scans = mocked_history_listing["scans"]
    with pytest.raises(ValueError, match="update=True"):
        read("all").to_values("file.path")
    assert mocked_history_listing["scans"] == scans

    mocked_history_listing["complete"] = True
    verified = read("all", update=True)
    assert verified.to_values("file.path") == ["key"]
    new_ds, new_ver = version()
    assert new_ds.latest_version == old_ds.latest_version
    assert new_ver.uuid == old_ver.uuid
    assert (
        QueryStep(test_session.catalog, new_ds, new_ver.version).hash() == before_hash
    )
    assert new_ver.content_hash.endswith(listing_lib.VERSIONS_COMPLETE)
    scans = mocked_history_listing["scans"]
    assert read("all").to_values("file.path") == ["key"]
    assert mocked_history_listing["scans"] == scans

    mocked_history_listing["complete"] = False
    assert read(update=True).to_values("file.path") == ["key"]
    with pytest.raises(ValueError, match="update=True"):
        read("all").to_values("file.path")


def test_all_failure_does_not_mutate_config_or_disable_normal_fallback(
    test_session, mocked_history_listing
):
    config = {"anon": True}
    test_session.catalog.client_config = config
    with pytest.raises(ClientError, match="AccessDenied"):
        dc.list_storage(
            "s3://history/", versions="all", session=test_session, anon=True
        ).to_list()
    assert config == {"anon": True}
    assert test_session.catalog.client_config is config
    assert [
        row.path
        for row in dc.list_storage("s3://history/", session=test_session, anon=True)
    ] == ["key"]


def test_refreshed_verified_prefix_wins_over_newer_unverified_parent(
    test_session, mocked_history_listing
):
    state = mocked_history_listing
    state.update(complete=True, path="sub/key")

    def read(uri, versions=True, update=False):
        return dc.read_storage(
            uri, versions=versions, update=update, session=test_session, anon=True
        ).to_values("file.path")

    assert read("s3://history/sub/", update=True) == ["sub/key"]
    state["complete"] = False
    assert read("s3://history/", update=True) == ["sub/key"]
    with pytest.raises(ValueError, match="update=True"):
        read("s3://history/sub/", "all")
    state["complete"] = True
    assert read("s3://history/sub/", "all", update=True) == ["sub/key"]
    scans = state["scans"]
    assert read("s3://history/sub/", "all") == ["sub/key"]
    assert state["scans"] == scans


@pytest.mark.parametrize("uri", ["s3://history/", "gs://history/", "az://history/"])
def test_all_rejects_disabled_version_listing(uri, test_session):
    with pytest.raises(ValueError, match="version_aware=True"):
        dc.read_storage(
            uri,
            versions="all",
            anon=True,
            session=test_session,
            client_config={"version_aware": False},
        )


@pytest.mark.parametrize("versions", [False, True])
def test_listing_rows_match_saved_listing(cloud_test_catalog, versions):
    ctc = cloud_test_catalog
    uri = f"{ctc.src_uri}/cats"

    rows = sorted(dc.list_storage(uri, versions=versions, session=ctc.session))
    chain = dc.list_storage(uri, versions=versions, session=ctc.session).save()

    assert {type(r) for r in rows} == {dc.FileRow}
    assert {r.path.removeprefix("cats/") for r in rows} == {"cat1", "cat2"}
    assert rows == sorted(flatten(f) for f in _read_listing(ctc.session, uri, versions))
    assert sorted(flatten(f) for f in chain.to_values("file")) == [
        r for r in rows if r.is_latest
    ]


@pytest.mark.parametrize(
    "cloud_type,version_aware", [("s3", True), ("gs", True)], indirect=True
)
@pytest.mark.parametrize(
    "suffix,recursive", [("/", True), ("/", False), ("/*", True), ("/sub/", True)]
)
def test_listing_all_versions_matches_read_and_save(
    cloud_test_catalog, cloud_prefix, suffix, recursive
):
    ctc = cloud_test_catalog
    for folder in ("", "sub/"):
        live = ctc.src / cloud_prefix / f"{folder}a"
        live.write_text("before")
        live.write_text("after")
        deleted = ctc.src / cloud_prefix / f"{folder}b"
        deleted.write_text("deleted")
        deleted.unlink()
    uri = f"{ctc.src_uri}/{cloud_prefix}{suffix}"
    kwargs = {"versions": "all", "recursive": recursive, "session": ctc.session}
    files = dc.read_storage(uri, **kwargs).to_values("file")
    expected = sorted(flatten(file) for file in files)
    listing = dc.list_storage(uri, **kwargs)

    assert any(file.is_deleted for file in files)
    assert len(files) > len({file.path for file in files})
    assert sorted(listing.to_list()) == expected
    assert sorted(flatten(f) for f in listing.save().to_values("file")) == expected


@pytest.mark.parametrize("versions", [False, True])
def test_listing_save_is_the_read_storage_cache(cloud_test_catalog, versions):
    ctc = cloud_test_catalog
    uri = f"{ctc.src_uri}/dogs/"

    saved = dc.list_storage(uri, versions=versions, session=ctc.session).save()
    _, _, _, reused = get_listing(uri, ctc.session, versions=versions)
    read = dc.read_storage(uri, versions=versions, session=ctc.session)

    assert reused
    assert saved.order_by("file.path").to_values("file") == read.order_by(
        "file.path"
    ).to_values("file")
    names = [lst.name for lst in dc.listings(session=ctc.session).to_values("listing")]
    assert len(names) == 1


def test_listing_to_arrow(cloud_test_catalog):
    ctc = cloud_test_catalog
    uri = f"{ctc.src_uri}/dogs/"
    rows = sorted(dc.list_storage(uri, session=ctc.session))
    table = dc.list_storage(uri, session=ctc.session).to_arrow()

    assert table.column_names == list(dc.FileRow._fields)
    assert table.schema.field("size").type == pa.int64()
    assert table.schema.field("last_modified").type == pa.timestamp("us", tz="UTC")
    assert sorted(tuple(r.values()) for r in table.to_pylist()) == rows
    df = dc.list_storage(uri, session=ctc.session).to_pandas()
    assert sorted(df["path"]) == [r.path for r in rows]


def test_listing_to_arrow_location_is_json(test_session, tmp_dir, mocker):
    location = {"vtype": "tar", "offset": 1}
    row = dc.FileRow("file:///d", "a", location=location)
    mocker.patch.object(dc.Listing, "_pages", return_value=iter([[row], []]))

    table = dc.list_storage(tmp_dir, session=test_session).to_arrow()

    assert table.column("location").to_pylist() == [json.dumps(location)]


def test_listing_empty_to_arrow(test_session, tmp_dir):
    (tmp_dir / "empty").mkdir()

    table = dc.list_storage(tmp_dir / "empty", session=test_session).to_arrow()

    assert table.num_rows == 0
    assert table.column_names == list(dc.FileRow._fields)


@pytest.mark.parametrize(
    "use",
    [
        list,
        dc.Listing.to_list,
        dc.Listing.to_objects,
        dc.Listing.to_arrow,
        dc.Listing.to_pandas,
        dc.Listing.save,
    ],
)
def test_each_use_of_a_listing_lists_again(test_session, tmp_dir, use):
    (tmp_dir / "a.txt").write_text("a")
    lst = dc.list_storage(tmp_dir, session=test_session)
    list(lst)
    (tmp_dir / "b.txt").write_text("b")

    result = use(lst)
    count = result.count() if isinstance(result, DataChain) else len(result)
    assert count == 2  # b.txt too: it lists the storage again


def test_listing_lists_again_when_called_again(test_session, tmp_dir):
    (tmp_dir / "a.txt").write_text("a")
    assert [r.path for r in dc.list_storage(tmp_dir, session=test_session)] == ["a.txt"]

    (tmp_dir / "b.txt").write_text("bb")
    rows = dc.list_storage(tmp_dir, session=test_session).to_list()

    assert sorted(r.path for r in rows) == ["a.txt", "b.txt"]
    assert not dc.listings(session=test_session).count()


def test_listing_rows_take_file_attributes(test_session, tmp_dir):
    (tmp_dir / "a.txt").write_text("hello")

    (row,) = dc.list_storage(tmp_dir, session=test_session)

    assert row.get_file_ext() == "txt"
    with pytest.raises(AttributeError):  # rows read no files: see to_objects()
        row.read_text()


def test_listing_to_objects(cloud_test_catalog):
    ctc = cloud_test_catalog
    uri = f"{ctc.src_uri}/cats"

    files = dc.list_storage(uri, session=ctc.session).to_objects(type="text")
    files.sort(key=lambda f: f.path)

    assert all(type(f) is dc.TextFile for f in files)
    assert [flatten(f) for f in files] == sorted(
        dc.list_storage(uri, session=ctc.session)
    )
    assert [f.read() for f in files] == ["meow", "mrow"]


def test_listing_to_objects_needs_no_session(tmp_dir, mocker):
    (tmp_dir / "a.txt").write_text("hello")
    mocker.patch.object(Session, "get", side_effect=AssertionError("no session"))

    (file,) = dc.list_storage(tmp_dir).to_objects()

    assert type(file) is File
    assert file.read() == b"hello"


@pytest.mark.parametrize("versions", [False, True])
def test_listing_single_object(cloud_test_catalog, versions):
    ctc = cloud_test_catalog
    uri = f"{ctc.src_uri}/description"

    (row,) = dc.list_storage(uri, versions=versions, session=ctc.session)
    (file,) = dc.read_storage(uri, versions=versions, session=ctc.session).to_values(
        "file"
    )

    assert row == flatten(file)
    saved = dc.list_storage(uri, versions=versions, session=ctc.session).save()
    assert saved.to_values("file") == [file]
    assert not dc.listings(session=ctc.session).count()


@pytest.mark.parametrize(
    "pattern",
    [
        "cats/",
        "cats",
        "*",
        "**/*",
        "dogs/*",
        "dogs/**/*",
        "dogs/dog?",
        "**/dog*",
        "{cats,dogs}/*",
        "dogs/dog{1..3}",
        "*/cat1",
        "none/*",
        "/cats/",
        "cats//",
        "dogs/dog1*",
        "dogs/zzz*",
        "d*/dog1",
        "dogs/**/dog?",
        "dogs/**/dog1",
        "**/dogs/dog1",
        "*/**/dog?",
        "dogs/dog{1,1*}",
        "{cats,dogs}/**/*{1,4}",
        "dogs/{,*/dog4}",
        "d*/",
        "dogs/others/*",
        "none/zzz*",
    ],
)
@pytest.mark.parametrize("recursive", [True, False])
def test_listing_patterns_match_read_storage(cloud_test_catalog, pattern, recursive):
    ctc = cloud_test_catalog
    uri = f"{ctc.src_uri}/{pattern}"

    try:
        expected = sorted(
            flatten(f)
            for f in dc.read_storage(
                uri, recursive=recursive, session=ctc.session
            ).to_values("file")
        )
    except FileNotFoundError:
        with pytest.raises(FileNotFoundError):
            dc.list_storage(uri, recursive=recursive, session=ctc.session).to_list()
        return
    rows = dc.list_storage(uri, recursive=recursive, session=ctc.session)

    assert sorted(r for r in rows if r.is_latest) == expected


@pytest.mark.parametrize(
    "patterns",
    [
        ["cats/", "dogs/"],
        ["cats/", "cats/"],
        ["dogs/*", "dogs/dog1"],
        ["description", "dogs/"],
        ["dogs/dog{1,2}", "cats/"],
        ["dogs/dog{1..3}*"],
        ["dogs/*", "dogs/d*"],
        ["{cats,dogs}/*{1,2}"],
    ],
)
def test_listing_uri_lists_match_read_storage(cloud_test_catalog, patterns):
    ctc = cloud_test_catalog
    uris = [f"{ctc.src_uri}/{p}" for p in patterns]

    expected = sorted(
        flatten(f) for f in dc.read_storage(uris, session=ctc.session).to_values("file")
    )
    rows = dc.list_storage(uris, session=ctc.session)

    assert sorted(r for r in rows if r.is_latest) == expected


def test_listing_save_with_pattern(cloud_test_catalog):
    ctc = cloud_test_catalog
    uri = f"{ctc.src_uri}/dogs/dog?"

    saved = dc.list_storage(uri, session=ctc.session).save()

    assert sorted(f.path.rsplit("/", 1)[-1] for f in saved.to_values("file")) == [
        "dog1",
        "dog2",
        "dog3",
    ]


def test_listing_needs_no_session(tmp_dir, mocker):
    (tmp_dir / "a.txt").write_text("a")
    mocker.patch.object(Session, "get", side_effect=AssertionError("no session"))

    assert [r.path for r in dc.list_storage(tmp_dir)] == ["a.txt"]
    assert dc.list_storage(tmp_dir).to_arrow().num_rows == 1


@pytest.mark.parametrize("cloud_type", ["s3", "gs"], indirect=True)
@pytest.mark.parametrize("version_aware", [True], indirect=True)
def test_listing_save_stores_every_version(cloud_test_catalog_upload):
    ctc = cloud_test_catalog_upload
    uri = f"{ctc.src_uri}/history/"
    File.upload(b"v1", f"{uri}a.txt", ctc.catalog)
    File.upload(b"v2", f"{uri}a.txt", ctc.catalog)

    rows = sorted(dc.list_storage(uri, session=ctc.session))
    saved = dc.list_storage(uri, session=ctc.session).save()
    snapshot = sorted(
        FileRow(*flatten(f)) for f in _read_listing(ctc.session, uri, True)
    )

    assert [r.is_latest for r in snapshot].count(False) == 1  # the old one stays
    # rows are current objects, as read_storage's, with their version ids
    assert rows == [r for r in snapshot if r.is_latest]
    assert rows[0].version
    assert [flatten(f) for f in saved.to_values("file")] == rows


def test_listing_takes_client_config_of_active_session(catalog, tmp_dir):
    config = {"endpoint_url": "https://minio.example.com"}
    configured = catalog.copy()
    configured.client_config = config
    with dc.Session("ingest", catalog=configured):
        assert dc.list_storage(tmp_dir).client_config == config
    own = {"endpoint_url": "https://other.example.com"}
    assert (
        dc.list_storage(tmp_dir, client_config=own).client_config["endpoint_url"]
        == (own["endpoint_url"])
    )


def test_read_storage_reuses_listing_saved_with_defaults(cloud_test_catalog):
    ctc = cloud_test_catalog
    uri = f"{ctc.src_uri}/dogs/"

    saved = dc.list_storage(uri, session=ctc.session).save()
    read = dc.read_storage(uri, session=ctc.session)

    assert read.order_by("file.path").to_values("file") == saved.order_by(
        "file.path"
    ).to_values("file")
    assert dc.listings(session=ctc.session).count() == 1


def test_listing_probes_and_keeps_active_session_config(catalog, mocker):
    config = {"endpoint_url": "https://minio.example.com"}
    configured = catalog.copy()
    configured.client_config = config
    probe = mocker.patch.object(
        storage_config, "_all_buckets_anonymous", return_value=True
    )

    with dc.Session("ingest", catalog=configured):
        lst = dc.list_storage("s3://bucket/data/")
        _, read_config = storage_config.client_configs(
            ["s3://bucket/data/"], None, None, None, True
        )

    assert probe.call_args.args[1] == config
    assert lst.client_config == config | {"anon": True}
    assert read_config == config | {"anon": True}


def test_client_config_replaces_the_session_config(catalog, mocker):
    own = {"endpoint_url": "https://a.example.com", "key": "k", "secret": "s"}
    given = {"endpoint_url": "https://b.example.com"}
    configured = catalog.copy()
    configured.client_config = own
    probe = mocker.patch.object(
        storage_config, "_all_buckets_anonymous", return_value=True
    )
    session = dc.Session("explicit", catalog=configured)

    lst = dc.list_storage("s3://bucket/data/", session=session, client_config=given)

    assert probe.call_args.args[1] == given  # probed where it lists
    assert lst.client_config == given | {"anon": True}
    assert lst.session.catalog.client_config == given | {"anon": True}
    assert configured.client_config == own  # the session is left unchanged


def test_save_of_an_explicit_session_lists_with_anon(test_session, tmp_dir, mocker):
    (tmp_dir / "a.txt").write_text("a")
    spy = mocker.spy(listing_lib, "get_listing")

    chain = dc.list_storage(f"{tmp_dir}/", session=test_session, anon=True).save()

    assert spy.call_args.args[1].catalog.client_config["anon"] is True
    assert "anon" not in test_session.catalog.client_config  # left unchanged
    assert chain.to_values("file")[0].read_text() == "a"
    assert any(
        d.name.startswith("lst__")
        for d in test_session.catalog.ls_datasets(include_listing=True)
    )  # saved in the session's database


def test_read_storage_of_an_explicit_session_lists_with_anon(
    test_session, tmp_dir, mocker
):
    (tmp_dir / "a.txt").write_text("a")
    spy = mocker.spy(listing_lib, "get_listing")

    chain = dc.read_storage(f"{tmp_dir}/", session=test_session, anon=True)

    assert spy.call_args.args[1].catalog.client_config["anon"] is True
    assert chain.to_values("file")[0].read_text() == "a"


def test_listing_save_lists_a_shared_listing_once(test_session, tmp_dir, mocker):
    (tmp_dir / "a.txt").write_text("a")
    (tmp_dir / "b.csv").write_text("b")
    write = mocker.spy(listing_lib, "write_listing")

    saved = dc.list_storage(f"{tmp_dir.as_uri()}/*.{{txt,csv}}", session=test_session)
    chain = saved.save()

    assert write.call_count == 1
    assert sorted(f.path for f in chain.to_values("file")) == ["a.txt", "b.csv"]
    assert dc.listings(session=test_session).count() == 1
    (listing,) = dc.listings(session=test_session).to_values("listing")
    assert listing.version == "1.0.0"


def test_listing_uses_cache_of_active_session(test_session, tmp_dir, mocker):
    (tmp_dir / "a.txt").write_text("a")
    pages = mocker.spy(listing_lib, "list_pages")

    catalog = test_session.catalog.copy()
    with dc.Session("active", catalog=catalog):
        (file,) = dc.list_storage(tmp_dir).to_objects()

    assert pages.call_args.args[1] is catalog.cache
    assert file._catalog.cache is catalog.cache


def _write_tree(tmp_dir):
    for path in ["a.txt", "d/c.txt", "d/e.jpg"]:
        (tmp_dir / path).parent.mkdir(exist_ok=True)
        (tmp_dir / path).write_text(path)


def test_listing_save_with_patterns_keeps_a_newer_parent_listing(test_session, tmp_dir):
    _write_tree(tmp_dir)
    dc.read_storage(f"{tmp_dir.as_uri()}/d/", session=test_session).count()
    dc.read_storage(tmp_dir.as_uri(), session=test_session).count()

    chain = dc.list_storage(f"{tmp_dir.as_uri()}/d/*.{{txt,jpg}}", session=test_session)
    root = dc.read_storage(tmp_dir.as_uri(), session=test_session)

    assert sorted(chain.save().to_values("file.path")) == ["c.txt", "e.jpg"]
    assert sorted(root.to_values("file.path")) == ["a.txt", "d/c.txt", "d/e.jpg"]


def test_expired_parent_listing_is_listed_whole(test_session, tmp_dir, mocker):
    _write_tree(tmp_dir)
    dc.read_storage(tmp_dir.as_uri(), session=test_session).count()
    chain = dc.read_storage(f"{tmp_dir.as_uri()}/d/", session=test_session)

    mocker.patch(
        "datachain.lib.listing.listing_dataset_expired", side_effect=[True, False]
    )
    assert sorted(chain.to_values("file.path")) == ["d/c.txt", "d/e.jpg"]

    root = dc.read_storage(tmp_dir.as_uri(), session=test_session)
    assert sorted(root.to_values("file.path")) == ["a.txt", "d/c.txt", "d/e.jpg"]


@pytest.mark.parametrize("cloud_type", ["s3", "gs"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
def test_listing_one_level_reads_nothing_below_it(cloud_test_catalog, mocker):
    ctc = cloud_test_catalog
    client = ctc.catalog.get_client(ctc.src_uri)
    prefix = f"level-{uuid.uuid4().hex[:8]}"
    top = [f"{prefix}/{i:02}.txt" for i in range(12)]
    for key in [*top, f"{prefix}/sub/deep.txt"]:
        client.fs.pipe_file(f"{client.name}/{key}", b"x")
    client.fs.invalidate_cache()
    mocker.patch.object(type(client), "LIST_PAGE_SIZE", 2)  # pages of 2: 6 or more
    list_page = type(client)._list_page
    calls, in_flight = [], [0, 0]

    async def counted(self, *args, **kwargs):
        calls.append(kwargs.get("delimiter"))
        in_flight[0] += 1
        in_flight[1] = max(in_flight)
        try:
            return await list_page(self, *args, **kwargs)
        finally:
            in_flight[0] -= 1

    mocker.patch.object(type(client), "_list_page", counted)
    ranges = mocker.spy(RangeListedClient, "_fetch_prefix")
    try:
        rows = dc.list_storage(
            f"{ctc.src_uri}/{prefix}/", recursive=False, session=ctc.session
        )
        paths = sorted(r.path for r in rows)
    finally:
        client.fs.rm(f"{client.name}/{prefix}", recursive=True)
        client.fs.invalidate_cache()

    assert paths == top
    assert not ranges.call_count  # the subfolder is never listed
    assert len(calls) > 5
    assert set(calls) == {"/"}
    if ctc.src_uri.startswith("s3://"):  # fake-gcs-server ignores startOffset
        assert in_flight[1] > 1  # the level lists in parallel key ranges


@pytest.mark.parametrize("cloud_type", ["s3", "gs"], indirect=True)
def test_listing_a_missing_bucket_raises(cloud_test_catalog):
    missing = cloud_test_catalog.src_uri.replace("://", "://missing-")
    lst = dc.list_storage(f"{missing}/a*/**", session=cloud_test_catalog.session)

    # the backend's error (NoSuchBucket on S3), not an empty listing
    with pytest.raises((FileNotFoundError, ClientError)):
        lst.to_list()


@pytest.mark.parametrize("cloud_type", ["s3", "gs"], indirect=True)
def test_brace_alternatives_of_one_folder_list_it_once(cloud_test_catalog, mocker):
    ctc = cloud_test_catalog
    client = ctc.catalog.get_client(ctc.src_uri)
    prefix = f"braces-{uuid.uuid4().hex[:8]}"
    for name in ("a.jpg", "b.png", "c.gif", "d.txt"):
        client.fs.pipe_file(f"{client.name}/{prefix}/{name}", b"x")
    client.fs.invalidate_cache()
    level = mocker.spy(RangeListedClient, "_fetch_level")
    try:
        rows = dc.list_storage(
            f"{ctc.src_uri}/{prefix}/*.{{jpg,png,gif}}", session=ctc.session
        )
        paths = sorted(r.path for r in rows)
    finally:
        client.fs.rm(f"{client.name}/{prefix}", recursive=True)
        client.fs.invalidate_cache()

    assert paths == [f"{prefix}/a.jpg", f"{prefix}/b.png", f"{prefix}/c.gif"]
    assert level.call_count == 1  # one scan for the three alternatives


def test_empty_client_config_replaces_session_config(test_session, tmp_dir):
    test_session.catalog.client_config = {"endpoint_url": "https://session.example"}
    listing = dc.list_storage(tmp_dir, session=test_session, client_config={})
    assert listing.client_config == {}
    assert listing.session.catalog.client_config == {}
    assert test_session.catalog.client_config == {
        "endpoint_url": "https://session.example"
    }


@pytest.fixture
def configured_listing_source(catalog, tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    (source / "a.txt").write_text("contents")
    with dc.Session("owner", catalog=catalog) as parent:
        kept = dc.read_values(value=[1], session=parent).persist()
        yield parent, str(source) + "/"
        assert kept.to_values("value") == [1]
        temporary = list(
            catalog.metastore.list_datasets_by_prefix(
                "session_", include_incomplete=True
            )
        )
        assert temporary
        assert all(d.name.startswith(parent.get_temp_prefix()) for d in temporary)
        assert catalog.client_config == {}
    assert not list(
        catalog.metastore.list_datasets_by_prefix("session_", include_incomplete=True)
    )


def test_catalog_config_override_keeps_parent_cleanup(configured_listing_source):
    parent, uri = configured_listing_source
    rows = [
        row
        for _, result in parent.catalog.ls(
            [uri],
            fields=["name"],
            update=True,
            client_config={"use_symlinks": True},
        )
        for row in result
    ]
    assert rows == [("a.txt",)]


def test_cli_config_override_keeps_parent_cleanup(configured_listing_source, capsys):
    from datachain.cli import ls

    parent, uri = configured_listing_source
    ls([uri], catalog=parent.catalog, client_config={"use_symlinks": True})
    assert capsys.readouterr().out.strip() == "a.txt"


def test_read_config_override_keeps_parent_cleanup(configured_listing_source):
    parent, uri = configured_listing_source
    chain = dc.read_storage(uri, session=parent, client_config={"use_symlinks": True})
    assert chain.to_values("file.path") == ["a.txt"]


def test_save_config_override_keeps_parent_cleanup(configured_listing_source):
    parent, uri = configured_listing_source
    saved = dc.list_storage(
        uri, session=parent, client_config={"use_symlinks": True}
    ).save()
    assert saved.to_values("file.path") == ["a.txt"]


def test_dataset_copy_config_override_keeps_parent_cleanup(configured_listing_source):
    parent, uri = configured_listing_source
    saved = dc.read_storage(uri, session=parent).save("source")
    parent.catalog.create_dataset_from_sources(
        "copy",
        [f"ds://{saved.dataset.full_name}"],
        client_config={"use_symlinks": True},
    )
    assert dc.read_dataset("copy", session=parent).to_values("file.path") == ["a.txt"]


@pytest.mark.parametrize(
    "uri,client_cls_path",
    [
        ("gs://legacy-gcs-bkt/", "datachain.client.gcs.GCSClient"),
        ("az://legacy-az-cnt/", "datachain.client.azure.AzureClient"),
    ],
)
def test_pre_upgrade_gcs_and_azure_saved_listing_rejected_for_versions_all(
    test_session, monkeypatch, uri, client_cls_path
):
    from datetime import UTC, datetime
    from unittest.mock import MagicMock

    from datachain.client.ranges import Page
    from datachain.utils import TIME_ZERO

    module_name, cls_name = client_cls_path.rsplit(".", 1)
    client_cls = getattr(__import__(module_name, fromlist=[cls_name]), cls_name)

    state = {"scans": 0, "include_deleted": False}

    async def fake_list_page(self, *args, **kwargs):
        state["scans"] += 1
        rows = [
            FileRow(
                self.uri,
                "live.txt",
                5,
                "v1",
                "e1",
                True,
                datetime(2026, 10, 1, tzinfo=UTC),
            )
        ]
        if state["include_deleted"]:
            rows.append(
                FileRow(
                    self.uri,
                    "gone.txt",
                    0,
                    "deleted:v1",
                    "",
                    False,
                    TIME_ZERO,
                    is_deleted=True,
                )
            )
        return Page(rows, rows[0].path, rows[-1].path, None, False, False, True)

    monkeypatch.setattr(
        client_cls,
        "create_fs",
        classmethod(
            lambda cls, **kw: MagicMock(version_aware=kw.get("version_aware", True))
        ),
    )
    monkeypatch.setattr(client_cls, "_list_page", fake_list_page)

    cfg = {} if uri.startswith("gs://") else {"account_name": "acct"}
    dc.read_storage(
        uri, update=True, anon=True, session=test_session, client_config=cfg
    ).to_list()
    name, _, _, _ = get_listing(uri, test_session)
    ns = test_session.catalog.metastore.system_namespace_name
    project = test_session.catalog.metastore.listing_project_name
    ds = test_session.catalog.get_dataset(
        name, namespace_name=ns, project_name=project, versions=None
    )
    ver = ds.get_version(ds.latest_version)
    assert (ver.content_hash or "").endswith(listing_lib.VERSIONS_COMPLETE)
    legacy_hash = (ver.content_hash or "").removesuffix(listing_lib.VERSIONS_COMPLETE)
    test_session.catalog.metastore.update_dataset_version(
        ds, ver.version, content_hash=legacy_hash
    )

    scans_before = state["scans"]
    with pytest.raises(ValueError, match="update=True"):
        dc.read_storage(
            uri, versions="all", anon=True, session=test_session, client_config=cfg
        ).to_list()
    assert state["scans"] == scans_before

    state["include_deleted"] = True
    refreshed = dc.read_storage(
        uri,
        versions="all",
        update=True,
        anon=True,
        session=test_session,
        client_config=cfg,
    )
    assert sorted((f.path, f.is_deleted) for f in refreshed.to_values("file")) == [
        ("gone.txt", True),
        ("live.txt", False),
    ]
    ds_after = test_session.catalog.get_dataset(
        name, namespace_name=ns, project_name=project, versions=None
    )
    ver_after = ds_after.get_version(ds_after.latest_version)
    assert (ver_after.content_hash or "").endswith(listing_lib.VERSIONS_COMPLETE)

    scans_after_refresh = state["scans"]
    reused = dc.read_storage(
        uri, versions="all", anon=True, session=test_session, client_config=cfg
    )
    assert sorted((f.path, f.is_deleted) for f in reused.to_values("file")) == [
        ("gone.txt", True),
        ("live.txt", False),
    ]
    assert state["scans"] == scans_after_refresh


@pytest.mark.parametrize("uri", ["s3://bkt/", "gs://bkt/", "az://cnt/"])
def test_list_storage_versions_all_validates_version_aware_eagerly(
    test_session, monkeypatch, uri
):
    monkeypatch.setattr(
        storage_config,
        "_all_buckets_anonymous",
        lambda *a, **kw: pytest.fail("must validate version_aware before probing"),
    )
    with pytest.raises(ValueError, match="version_aware=True"):
        dc.list_storage(
            uri,
            versions="all",
            client_config={"version_aware": False},
            session=test_session,
        )

    with Session("eagerval", client_config={"version_aware": False}) as sess:
        with pytest.raises(ValueError, match="version_aware=True"):
            dc.list_storage(uri, versions="all", session=sess)
