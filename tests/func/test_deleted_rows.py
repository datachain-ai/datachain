import time
from datetime import UTC, datetime

import pytest

import datachain as dc
from datachain import func
from datachain.lib.file import File, FileError
from tests.utils import make_tar, skip_if_not_sqlite

T0 = datetime(2026, 10, 1, tzinfo=UTC)


@pytest.fixture
def source(tmp_path):
    (tmp_path / "a.txt").write_text("v2")
    return tmp_path.as_uri()


@pytest.fixture
def files(source):
    return [
        File(source=source, path="a.txt", version="1", etag="e1", is_latest=False),
        File(source=source, path="a.txt", version="2", etag="e2", size=2),
        File(
            source=source,
            path="b.txt",
            version="m1",
            etag="",
            is_latest=False,
            last_modified=T0,
            is_deleted=True,
        ),
    ]


@pytest.fixture
def history(files, test_session):
    return dc.read_values(file=files, session=test_session)


def deleted_paths(chain, column="file"):
    return sorted((f.path, f.version) for f in chain.to_values(column) if f.is_deleted)


def test_row_for_deleted_object_round_trips_through_save(history):
    (row,) = [
        f
        for f in dc.read_dataset(history.save("history").name).to_values("file")
        if f.version == "m1"
    ]

    assert row.is_deleted
    assert (row.etag, row.size, row.is_latest) == ("", 0, False)
    assert row.last_modified == T0


@pytest.mark.parametrize(
    "expr,versions",
    [
        (lambda: dc.C("file.is_deleted"), ["m1"]),
        (lambda: dc.C("file.is_deleted") == False, ["1", "2"]),  # noqa: E712
        (lambda: dc.C("file.is_deleted") & dc.C("file.path").glob("b*"), ["m1"]),
    ],
)
def test_filter_rows_for_deleted_objects(history, expr, versions):
    assert sorted(history.filter(expr()).to_values("file.version")) == versions


def test_rows_for_deleted_objects_through_chain_ops(history, files, test_session):
    plain = dc.read_values(file=files[:1], session=test_session)
    names = dc.read_values(
        path=["a.txt", "b.txt"], tag=["x", "y"], session=test_session
    )

    assert deleted_paths(history.select("file")) == [("b.txt", "m1")]
    assert deleted_paths(history.union(plain)) == [("b.txt", "m1")]
    assert deleted_paths(plain.union(history)) == [("b.txt", "m1")]
    assert deleted_paths(history.merge(names, on="file.path", right_on="path")) == [
        ("b.txt", "m1")
    ]
    assert deleted_paths(history.distinct("file.path", "file.version")) == [
        ("b.txt", "m1")
    ]
    assert deleted_paths(history.order_by("file.last_modified")) == [("b.txt", "m1")]


def test_map_over_rows_for_deleted_objects_with_prefetch(source, files, test_session):
    live = test_session.catalog.get_client(source).get_file_info("a.txt")
    rows = (
        dc.read_values(file=[live, files[2]], session=test_session)
        .settings(prefetch=2)
        .map(d=lambda file: file.is_deleted, output=bool)
        .order_by("file.path")
    )

    assert rows.to_values("d") == [False, True]


def test_gen_over_rows_for_deleted_objects_passes_them_through(history):
    rows = history.filter(dc.C("file.is_deleted")).gen(
        f=lambda file: [file], output={"f": File}
    )

    assert deleted_paths(rows, "f") == [("b.txt", "m1")]


def _open(file, mode="rb"):
    with file.open(mode):
        pass


@pytest.mark.parametrize(
    "use",
    [
        lambda f, _: f.read_bytes(),
        lambda f, _: f.read_text(),
        lambda f, _: _open(f),
        lambda f, _: _open(f, "wb"),
        lambda f, _: f.ensure_cached(),
        lambda f, _: f.resolve(),
        lambda f, out: f.export(out),
        lambda f, out: f.export(out, link_type="symlink"),
        lambda f, out: f.save(str(out / "b.txt")),
    ],
    ids=[
        "read_bytes",
        "read_text",
        "open",
        "open_write",
        "ensure_cached",
        "resolve",
        "export",
        "export_symlink",
        "save",
    ],
)
def test_row_for_deleted_object_has_no_content(history, tmp_path, use):
    (row,) = history.filter(dc.C("file.is_deleted")).to_values("file")

    with pytest.raises(FileError, match="object was deleted"):
        use(row, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_rows_for_deleted_objects_round_trip_through_parquet(history, tmp_path):
    history.to_parquet(tmp_path / "history.parquet")
    back = dc.read_parquet(str(tmp_path / "history.parquet"), session=history.session)

    assert deleted_paths(back) == [("b.txt", "m1")]
    assert back.filter(dc.C("file.is_deleted")).to_values("file.version") == ["m1"]


@skip_if_not_sqlite
def test_register_parquet_partitioned_by_delete_marker(history, tmp_path):
    directory = tmp_path / "history"
    history.to_parquet(f"{directory}/", partition_cols=["file.is_deleted"])
    registered = dc.register_dataset("history", directory, session=history.session)
    assert sorted(registered.to_list("file.version", "file.is_deleted")) == [
        ("1", False),
        ("2", False),
        ("m1", True),
    ]


# phase: (writes before the cutoff, writes after it); "-" deletes
SCENARIOS = {
    "unchanged": ("A", ""),
    "overwritten_after": ("A", "C"),
    "deleted_after": ("A", "-"),
    "deleted_before": ("A-", ""),
    "deleted_before_recreated_after": ("A-", "C"),
    "overwritten_before": ("AB", ""),
    "overwritten_twice_after": ("A", "CD"),
    "overwritten_then_deleted_after": ("A", "C-"),
    "created_after": ("", "C"),
}


def _write_history(root, phases):
    # moto keeps whole seconds: one write per key per second keeps the order
    steps = max(len(p) for p in phases.values())
    for step in range(steps):
        for key, writes in phases.items():
            if step < len(writes):
                if writes[step] == "-":
                    (root / key).unlink()
                else:
                    (root / key).write_text(writes[step])
        time.sleep(1.1)


@pytest.mark.parametrize("cloud_type,version_aware", [("s3", True)], indirect=True)
def test_changes_since_a_cutoff(cloud_test_catalog, cloud_prefix):
    ctc = cloud_test_catalog
    prefix = cloud_prefix
    root = ctc.src / prefix
    _write_history(root, {k: before for k, (before, _) in SCENARIOS.items()})
    cutoff = datetime.now(UTC)
    time.sleep(1.1)
    _write_history(root, {k: after for k, (_, after) in SCENARIOS.items()})

    history = dc.read_storage(
        f"{ctc.src_uri}/{prefix}", session=ctc.session, versions="all"
    )
    newest = func.window(
        partition_by="file.path", order_by="file.last_modified", desc=True
    )
    then = (
        history.filter(dc.C("file.last_modified") <= cutoff)
        .mutate(rank=func.row_number().over(newest))
        .filter(dc.C("rank") == 1)
        .filter(dc.C("file.is_deleted") == False)  # noqa: E712
    )
    now = history.filter(dc.C("file.is_latest"))
    diff = then.merge(now, on="file.path", full=True, rname="now_")

    def name(path):
        return path.rsplit("/", 1)[-1]

    changes = {}
    for old, new in diff.to_list("file", "now_file"):
        key = name((old or new).path)
        if not old:
            changes[key] = "created"
        elif not new:
            changes[key] = ("deleted", old.read_text())
        elif old.version != new.version:
            changes[key] = ("overwritten", old.read_text())
        else:
            changes[key] = "unchanged"

    assert changes == {
        "unchanged": "unchanged",
        "overwritten_before": "unchanged",
        "overwritten_after": ("overwritten", "A"),
        "overwritten_twice_after": ("overwritten", "A"),
        "deleted_after": ("deleted", "A"),
        "overwritten_then_deleted_after": ("deleted", "A"),
        "deleted_before_recreated_after": "created",
        "created_after": "created",
    }
    deleted_now = history.group_by(
        latest=func.max(dc.C("file.is_latest")), partition_by="file.path"
    ).filter(dc.C("latest") == False)  # noqa: E712
    assert sorted(name(p) for p in deleted_now.to_values("file.path")) == [
        "deleted_after",
        "deleted_before",
        "overwritten_then_deleted_after",
    ]
    assert sorted(
        name(f.path) for f in history.filter(dc.C("file.is_deleted")).to_values("file")
    ) == [
        "deleted_after",
        "deleted_before",
        "deleted_before_recreated_after",
        "overwritten_then_deleted_after",
    ]


def test_parse_tabular_refuses_a_row_for_a_deleted_object(history):
    deleted = history.filter(dc.C("file.is_deleted"))

    with pytest.raises(FileError, match="object was deleted"):
        deleted.parse_tabular(format="csv").to_list()


@pytest.mark.parametrize(
    "cloud_type,version_aware", [("s3", True), ("gs", True)], indirect=True
)
def test_parse_tabular_reads_each_version(cloud_test_catalog, cloud_prefix):
    ctc = cloud_test_catalog
    for row in ("1", "2"):
        (ctc.src / cloud_prefix / "t.csv").write_text(f"x\n{row}\n")

    rows = (
        dc.read_storage(
            f"{ctc.src_uri}/{cloud_prefix}", session=ctc.session, versions="all"
        )
        .settings(prefetch=0)  # nothing in the cache
        .parse_tabular(format="csv", source=True)
        .to_list("x", "source")
    )

    assert sorted(x for x, _ in rows) == [1, 2]
    assert sorted(source.read()["x"] for _, source in rows) == [1, 2]


@pytest.mark.parametrize("cloud_type,version_aware", [("s3", True)], indirect=True)
def test_all_versions_read_a_noncurrent_null_version(cloud_test_catalog, cloud_prefix):
    ctc = cloud_test_catalog
    client = ctc.catalog.get_client(ctc.src_uri)

    def versioning(status):
        client.fs.call_s3(
            "put_bucket_versioning",
            Bucket=client.name,
            VersioningConfiguration={"Status": status},
        )

    versioning("Suspended")
    try:
        (ctc.src / cloud_prefix / "a").write_text("before versioning")
        (current,) = dc.read_storage(
            f"{ctc.src_uri}/{cloud_prefix}", session=ctc.session
        ).to_values("file")
        assert current.version == ""
    finally:
        versioning("Enabled")
    (ctc.src / cloud_prefix / "a").write_text("after")

    chain = dc.read_storage(
        f"{ctc.src_uri}/{cloud_prefix}",
        session=ctc.session,
        versions="all",
        update=True,
    )

    assert sorted(
        (f.version == "null", f.read_text()) for f in chain.to_values("file")
    ) == [
        (False, "after"),
        (True, "before versioning"),
    ]


@skip_if_not_sqlite
@pytest.mark.parametrize("use_symlinks", [False, True])
def test_copy_dataset_refuses_rows_for_deleted_objects(history, tmp_path, use_symlinks):
    saved = history.filter(dc.C("file.is_deleted")).save("deleted")
    (tmp_path / "b.txt").write_text("recreated")

    with pytest.raises(FileError, match="object was deleted"):
        history.session.catalog.cp(
            [f"ds://{saved.name}"],
            str(tmp_path / "out"),
            client_config={"use_symlinks": use_symlinks},
        )


@pytest.mark.parametrize(
    "operation", ["open", "download", "save", "read_bytes", "read_text"]
)
def test_deleted_object_cannot_use_cached_bytes(history, tmp_path, operation):
    (row,) = history.filter(dc.C("file.is_deleted")).to_values("file")
    catalog = history.session.catalog
    catalog.cache.store_data(row, b"cached")
    client = catalog.get_client(row.source)
    with pytest.raises(FileError, match="object was deleted"):
        if operation == "open":
            client.open_object(row)
        elif operation == "download":
            client.download(row)
        elif operation == "save":
            row.save(str(tmp_path / "out.bin"))
        elif operation == "read_bytes":
            row.read_bytes()
        else:
            row.read_text()


def test_local_video_input_refuses_deleted_file(source):
    from datachain.lib.file import VideoFile
    from datachain.lib.video import _local_video_input

    video = VideoFile(source=source, path="a.txt", is_deleted=True)
    with (
        pytest.raises(FileError, match="object was deleted"),
        _local_video_input(video),
    ):
        pytest.fail("a deleted file has no local video input")


@pytest.mark.parametrize("prefetch", [0, 2])
def test_partial_parquet_read_rejects_deleted_file_without_remote_io(
    test_session, mocker, prefetch
):
    row = File(source="s3://bucket", path="deleted.parquet", is_deleted=True)
    chain = dc.read_values(file=[row], session=test_session).settings(prefetch=prefetch)
    client = mocker.Mock()
    client.open_object.side_effect = AssertionError(
        "deleted objects must not perform I/O"
    )
    mocker.patch.object(test_session.catalog, "get_client", return_value=client)
    with pytest.raises(FileError, match="object was deleted"):
        chain.parse_tabular(
            format="parquet", columns=["x"], output={"x": int}
        ).to_list()


@pytest.mark.parametrize(
    "cloud_type,version_aware", [("s3", True), ("gs", True)], indirect=True
)
def test_deleted_archive_keeps_retained_version_members_readable(
    cloud_test_catalog, cloud_prefix
):
    from datachain.lib.tar import process_tar

    data = b"retained archive member"
    ctc = cloud_test_catalog
    key = f"{cloud_prefix}/archive.tar"
    (ctc.src / key).write_bytes(make_tar({"member.txt": data}))
    archive = dc.read_storage(f"{ctc.src_uri}/{key}", session=ctc.session)
    (file,) = archive.to_values("file")
    assert file.version
    members = archive.gen(file=process_tar).to_values("file")
    (ctc.src / key).unlink()
    ctc.catalog.cache.clear()
    history = dc.read_storage(
        f"{ctc.src_uri}/{cloud_prefix}/",
        versions="all",
        update=True,
        session=ctc.session,
    )
    (deleted,) = history.filter(dc.C("file.is_deleted")).to_values("file")
    assert deleted.is_deleted
    with pytest.raises(FileError, match="object was deleted"):
        list(process_tar(deleted))
    retained_members = (
        history.filter(
            dc.C("file.is_deleted") == False,  # noqa: E712
            dc.C("file.is_latest") == False,  # noqa: E712
        )
        .gen(file=process_tar)
        .to_values("file")
    )
    assert [m.read() for m in retained_members] == [data]
    assert [m.read() for m in members] == [data]
    assert all(not m.is_deleted for m in retained_members)


@pytest.mark.parametrize(
    "uri,client_cls_path",
    [
        ("s3://bucket", "datachain.client.s3.ClientS3"),
        ("gs://bucket", "datachain.client.gcs.GCSClient"),
    ],
)
def test_checked_read_paths_reject_deleted_file_without_remote_io(
    test_session, monkeypatch, uri, client_cls_path
):
    from unittest.mock import MagicMock

    from fsspec.asyn import sync

    from datachain.asyn import get_loop

    module_name, cls_name = client_cls_path.rsplit(".", 1)
    client_cls = getattr(__import__(module_name, fromlist=[cls_name]), cls_name)

    fake_fs = MagicMock()
    fake_fs.open.side_effect = AssertionError("deleted file must not open remote fs")
    client = client_cls("bucket", {"anon": True}, test_session.catalog.cache)
    client._fs = fake_fs
    deleted = File(
        source=uri,
        path="gone.txt",
        size=10,
        version="m1",
        etag="e1",
        is_latest=False,
        is_deleted=True,
    )
    deleted._set_stream(test_session.catalog)
    monkeypatch.setattr(test_session.catalog, "get_client", lambda *a, **kw: client)

    with pytest.raises(FileError, match="object was deleted"):
        client._open_checked(deleted, deleted.get_fs_path())
    with pytest.raises(FileError, match="object was deleted"):
        client._checked_file(deleted, "none")
    with pytest.raises(FileError, match="object was deleted"):
        client.read_checked(deleted)
    with pytest.raises(FileError, match="object was deleted"):
        sync(get_loop(), client._read_checked, deleted, -1)
    with pytest.raises(FileError, match="object was deleted"):
        with deleted._open_checked_read():
            pass


def test_non_parquet_exports_with_rows_for_deleted_objects(history, tmp_path):
    import csv
    import json

    import sqlalchemy as sa

    ordered = history.order_by("file.version")

    df_visible = ordered.to_pandas(include_hidden=False)
    assert len(df_visible) == 3
    assert ("file", "is_deleted") not in df_visible.columns

    df_all = ordered.to_pandas(include_hidden=True)
    assert ("file", "is_deleted") in df_all.columns
    assert list(df_all[("file", "is_deleted")]) == [False, False, True]

    csv_path = tmp_path / "history.csv"
    ordered.to_csv(csv_path)
    with open(csv_path, newline="") as f:
        rows_csv = list(csv.DictReader(f))
    assert [r["file.is_deleted"] for r in rows_csv] == ["false", "false", "true"]

    json_path = tmp_path / "history.json"
    ordered.to_json(json_path)
    json_rows = json.loads(json_path.read_text())
    assert [r["file"]["is_deleted"] for r in json_rows] == [False, False, True]

    jsonl_path = tmp_path / "history.jsonl"
    ordered.to_jsonl(jsonl_path)
    jsonl_rows = [json.loads(line) for line in jsonl_path.read_text().splitlines()]
    assert [r["file"]["is_deleted"] for r in jsonl_rows] == [False, False, True]

    records = ordered.to_records()
    assert [r["file__is_deleted"] for r in records] == [False, False, True]

    db_path = tmp_path / "export.db"
    engine = sa.create_engine(f"sqlite:///{db_path}")
    try:
        ordered.to_database("exported_history", connection=engine)
        with engine.connect() as conn:
            db_rows = conn.execute(
                sa.text(
                    "SELECT file__version, file__is_deleted "
                    "FROM exported_history ORDER BY file__version"
                )
            ).fetchall()
        assert [(v, bool(d)) for v, d in db_rows] == [
            ("1", False),
            ("2", False),
            ("m1", True),
        ]
    finally:
        engine.dispose()

    with pytest.raises(FileError, match="object was deleted"):
        ordered.filter(dc.C("file.version") != "1").to_storage(tmp_path / "storage_out")
    assert not (tmp_path / "storage_out").exists()


@pytest.mark.parametrize(
    "uri,client_cls_path,extra_cfg",
    [
        ("s3://exp-bkt/", "datachain.client.s3.ClientS3", {}),
        ("gs://exp-bkt/", "datachain.client.gcs.GCSClient", {}),
        (
            "az://exp-cnt/",
            "datachain.client.azure.AzureClient",
            {"account_name": "acct"},
        ),
    ],
)
def test_listing_exports_with_versions_all(
    test_session, monkeypatch, uri, client_cls_path, extra_cfg
):
    from unittest.mock import MagicMock

    from datachain.client.ranges import Page
    from datachain.lib.file import FileRow

    module_name, cls_name = client_cls_path.rsplit(".", 1)
    client_cls = getattr(__import__(module_name, fromlist=[cls_name]), cls_name)

    async def fake_settle(self, prefix):
        self._unversioned = False
        self._versions_complete = True

    async def fake_list_page(self, *args, **kwargs):
        rows = [
            FileRow(self.uri, "a.txt", 3, "v1", "e1", True, T0),
            FileRow(self.uri, "b.txt", 0, "m1", "", False, T0, is_deleted=True),
        ]
        return Page(rows, rows[0].path, rows[-1].path, None, False, False, True)

    monkeypatch.setattr(
        client_cls,
        "create_fs",
        classmethod(lambda cls, **kw: MagicMock(version_aware=True)),
    )
    monkeypatch.setattr(client_cls, "_settle_versions", fake_settle)
    monkeypatch.setattr(client_cls, "_list_page", fake_list_page)

    listing = dc.list_storage(
        uri, versions="all", anon=True, session=test_session, client_config=extra_cfg
    )
    arrow_tbl = listing.to_arrow()
    assert arrow_tbl.column("path").to_pylist() == ["a.txt", "b.txt"]
    assert arrow_tbl.column("is_deleted").to_pylist() == [False, True]

    pdf = listing.to_pandas()
    assert list(pdf["path"]) == ["a.txt", "b.txt"]
    assert list(pdf["is_deleted"]) == [False, True]

    objs = listing.to_objects()
    assert [(o.path, o.is_deleted) for o in objs] == [("a.txt", False), ("b.txt", True)]
    with pytest.raises(FileError, match="object was deleted"):
        objs[1].read_bytes()


def test_query_operations_mutate_subtract_agg_and_optional_file(
    history, files, test_session
):
    mutated = history.mutate(
        status=func.ifelse(dc.C("file.is_deleted"), "deleted", "live")
    ).order_by("file.version")
    assert mutated.to_list("file.version", "status") == [
        ("1", "live"),
        ("2", "live"),
        ("m1", "deleted"),
    ]

    live_only = dc.read_values(file=files[:2], session=test_session)
    deleted_only = dc.read_values(file=files[2:], session=test_session)
    assert deleted_paths(
        history.subtract(live_only, on=["file.path", "file.version"])
    ) == [("b.txt", "m1")]
    assert sorted(
        history.subtract(deleted_only, on=["file.path", "file.version"]).to_values(
            "file.version"
        )
    ) == ["1", "2"]

    def count_deleted(file: list[File]):
        yield file[0].path, sum(1 for f in file if f.is_deleted), len(file)

    agged = history.agg(
        count_deleted,
        params="file",
        output={"path": str, "deleted_n": int, "total_n": int},
        partition_by="file.path",
    ).order_by("path")
    assert agged.to_list("path", "deleted_n", "total_n") == [
        ("a.txt", 0, 2),
        ("b.txt", 1, 1),
    ]

    opt_chain = dc.read_values(
        id=[1, 2, 3],
        file=[files[1], files[2], None],
        output={"id": int, "file": File | None},
        session=test_session,
    )
    saved_opt = opt_chain.save("opt_deleted")
    reloaded = dc.read_dataset(saved_opt.name, session=test_session).order_by("id")
    vals = reloaded.to_values("file")
    assert vals[0] is not None and vals[0].is_deleted is False
    assert vals[1] is not None and vals[1].is_deleted is True
    assert vals[2] is None
    assert reloaded.filter(dc.C("file.is_deleted")).to_values("id") == [2]
    import pandas as pd

    opt_df = reloaded.to_pandas(include_hidden=True)
    assert [
        None if pd.isna(v) else bool(v) for v in opt_df[("file", "is_deleted")]
    ] == [False, True, None]


@pytest.mark.parametrize("file_type_name", ["binary", "text", "image"])
def test_read_storage_file_types_preserve_deleted_rows(
    test_session, monkeypatch, file_type_name
):
    from unittest.mock import MagicMock

    from datachain.client.gcs import GCSClient
    from datachain.client.ranges import Page
    from datachain.lib.file import FileRow, get_file_type

    async def fake_list_page(self, *args, **kwargs):
        rows = [
            FileRow(self.uri, "live.dat", 4, "1", "e1", True, T0),
            FileRow(
                self.uri, "gone.dat", 0, "deleted:1", "", False, T0, is_deleted=True
            ),
        ]
        return Page(rows, rows[0].path, rows[-1].path, None, False, False, True)

    monkeypatch.setattr(
        GCSClient,
        "create_fs",
        classmethod(lambda cls, **kw: MagicMock(version_aware=True)),
    )
    monkeypatch.setattr(GCSClient, "_list_page", fake_list_page)

    expected_cls = get_file_type(file_type_name)
    chain = dc.read_storage(
        f"gs://type-bkt-{file_type_name}/",
        type=file_type_name,
        versions="all",
        update=True,
        anon=True,
        session=test_session,
    ).order_by("file.path")
    rows = chain.to_values("file")
    assert [type(r) for r in rows] == [expected_cls, expected_cls]
    assert [(r.path, r.is_deleted) for r in rows] == [
        ("gone.dat", True),
        ("live.dat", False),
    ]
    with pytest.raises(FileError, match="object was deleted"):
        rows[0].read_bytes()
    with pytest.raises(FileError, match="object was deleted"):
        rows[0].read()


def test_negated_is_deleted_filter_and_optional_file(history, files, test_session):
    import pandas as pd
    import sqlalchemy as sa

    for expr in (
        ~dc.C("file.is_deleted"),
        sa.not_(dc.C("file.is_deleted")),
        ~history.c("file.is_deleted"),
        sa.not_(history.c("file.is_deleted")),
    ):
        assert sorted(history.filter(expr).to_values("file.version")) == ["1", "2"]

    assert history.filter(~~dc.C("file.is_deleted")).to_values("file.version") == ["m1"]
    assert dc.C("p.negation_clause").name == "p__negation_clause"
    with pytest.raises(AttributeError):
        _ = dc.C("p").negation_clause

    opt = dc.read_values(
        id=[1, 2, 3],
        file=[files[1], files[2], None],
        output={"id": int, "file": File | None},
        session=test_session,
    )
    for expr in (
        ~dc.C("file.is_deleted"),
        sa.not_(dc.C("file.is_deleted")),
        ~opt.c("file.is_deleted"),
        sa.not_(opt.c("file.is_deleted")),
    ):
        assert opt.filter(expr).to_values("id") == [1]

    mutated = opt.mutate(alive=~dc.C("file.is_deleted")).order_by("id")
    df = mutated.to_pandas(include_hidden=False)
    assert [None if pd.isna(v) else bool(v) for v in df["alive"]] == [
        True,
        False,
        None,
    ]


def test_arrow_row_and_file_dataset_reject_deleted_parquet_and_lance(
    tmp_path, test_session
):
    import lance
    import pyarrow as pa
    import pyarrow.parquet as pq

    from datachain.lib.arrow import file_dataset
    from datachain.lib.file import ArrowRow

    tbl = pa.table({"x": [10, 20]})
    pq_path = tmp_path / "data.parquet"
    pq.write_table(tbl, pq_path)
    lance_file = tmp_path / "data.lance"
    with lance.file.LanceFileWriter(str(lance_file), tbl.schema) as w:
        for b in tbl.to_batches():
            w.write_batch(b)
    lance_tbl = tmp_path / "tbl.lance"
    lance.write_dataset(tbl, lance_tbl)

    deleted_pq = File(
        source=tmp_path.as_uri(),
        path="data.parquet",
        size=pq_path.stat().st_size,
        is_deleted=True,
    )
    deleted_pq._set_stream(test_session.catalog)
    test_session.catalog.cache.store_data(deleted_pq, pq_path.read_bytes())

    with pytest.raises(FileError, match="object was deleted"):
        ArrowRow(file=deleted_pq, index=0, kwargs={"format": "parquet"}).read()
    with pytest.raises(FileError, match="object was deleted"):
        file_dataset(deleted_pq, {"format": "parquet"})
    with pytest.raises(FileError, match="object was deleted"):
        file_dataset(deleted_pq, {"format": "parquet"}, metadata_only=True)

    deleted_lf = File(
        source=tmp_path.as_uri(),
        path="data.lance",
        size=lance_file.stat().st_size,
        is_deleted=True,
    )
    deleted_lf._set_stream(test_session.catalog)
    with pytest.raises(FileError, match="object was deleted"):
        ArrowRow(file=deleted_lf, index=0, kwargs={"format": "lance"}).read()
    with pytest.raises(FileError, match="object was deleted"):
        file_dataset(deleted_lf, {"format": "lance"}, metadata_only=True)

    deleted_lt = File(source=tmp_path.as_uri(), path="tbl.lance", is_deleted=True)
    deleted_lt._set_stream(test_session.catalog)
    with pytest.raises(FileError, match="object was deleted"):
        ArrowRow(
            file=deleted_lt,
            index=0,
            kwargs={"lance_table": {"source": tmp_path.as_uri(), "path": "tbl.lance"}},
        ).read()
