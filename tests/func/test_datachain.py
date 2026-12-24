import gzip
import json
import math
import os
import posixpath
import re
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pyarrow.dataset import ParquetFileFormat

import datachain as dc
import datachain.lib.listing as listing_lib
from datachain import DataModel, func
from datachain.dataset import DatasetDependencyType
from datachain.fs.utils import path_to_fsspec_uri
from datachain.lib import arrow
from datachain.lib.arrow import PARTIAL_READ_PREFETCH_MAX_SIZE, SMALL_ROW_GROUP_BYTES
from datachain.lib.data_model import compute_model_fingerprint
from datachain.lib.file import File, FileError, ImageFile
from datachain.lib.listing import LISTING_TTL, is_listing_dataset, parse_listing_uri
from datachain.lib.model_store import ModelStore
from datachain.lib.tar import process_tar
from datachain.lib.webdataset import process_webdataset
from datachain.query.dataset import QueryStep, get_download_callback
from tests.utils import (
    ANY_VALUE,
    TARRED_TREE,
    df_equal,
    make_tar,
    skip_if_not_sqlite,
    sorted_dicts,
    text_embedding,
)

DF_DATA = {
    "first_name": ["Alice", "Bob", "Charlie", "David", "Eva"],
    "age": [25, 30, 35, 40, 45],
    "city": ["New York", "Los Angeles", "Chicago", "Houston", "Phoenix"],
}


def _get_listing_datasets(session):
    return sorted(
        [
            f"{ds.name}@v{ds.version}"
            for ds in dc.datasets(
                column="dataset", session=session, include_listing=True
            ).to_values("dataset")
            if is_listing_dataset(ds.name)
        ]
    )


@pytest.mark.parametrize("anon", [True, False])
def test_catalog_anon(tmp_dir, catalog, anon):
    chain = dc.read_storage(tmp_dir.as_uri(), anon=anon)
    assert chain.session.catalog.client_config.get("anon", False) is anon


def test_read_storage_client_config(tmp_dir):
    chain = dc.read_storage(tmp_dir.as_uri())
    assert chain.session.catalog.client_config == {}  # Default client config is set.

    chain = dc.read_storage(tmp_dir.as_uri(), client_config={"anon": True})
    assert chain.session.catalog.client_config == {
        "anon": True
    }  # New client config is set.


_UNREACHABLE = {"aws_endpoint_url": "http://127.0.0.1:9"}


def _anonymous(ctc):
    return {"aws_endpoint_url": ctc.client_config["aws_endpoint_url"], "anon": True}


def test_read_storage_records_no_source_configs_on_the_session_catalog(
    test_session, tmp_dir
):
    (tmp_dir / "note.txt").write_text("local")

    dc.read_storage(tmp_dir.as_uri(), session=test_session).to_values("file")

    assert test_session.catalog.source_client_configs == {}


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
@pytest.mark.parametrize("parallel", [1, 2], ids=["serial", "parallel"])
@pytest.mark.parametrize(
    "path,expected",
    [("cats/", ["local", "meow", "mrow"]), ("cats/cat1", ["local", "meow"])],
    ids=["folder", "file"],
)
def test_union_with_chain_of_other_config_reads_each_source_with_its_config(
    cloud_test_catalog_tmpfile, tmp_dir, parallel, path, expected
):
    ctc = cloud_test_catalog_tmpfile
    session = ctc.session
    (tmp_dir / "note.txt").write_text("local")
    local = dc.read_storage(
        tmp_dir.as_uri(), client_config=_anonymous(ctc), session=session
    )
    remote = dc.read_storage(f"{ctc.src_uri}/{path}", session=session)

    texts = (
        local.union(remote)
        .settings(parallel=parallel)
        .map(text=lambda file: file.read_text(), output=str)
    )

    assert sorted(texts.to_values("text")) == expected


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
def test_union_with_left_that_lists_nothing_reads_right_with_its_config(
    cloud_test_catalog, tmp_dir
):
    ctc = cloud_test_catalog
    (tmp_dir / "note.txt").write_text("local")
    anonymous = ctc.catalog.copy()
    anonymous.client_config = _anonymous(ctc)
    with dc.Session("anonymous", catalog=anonymous) as session:
        left = dc.read_values(
            file=[dc.File(source=tmp_dir.as_uri(), path="note.txt")], session=session
        )
        cats = dc.read_storage(
            f"{ctc.src_uri}/cats/", client_config=ctc.client_config, session=session
        )
        files = left.union(cats).to_values("file")
        assert sorted(f.read_text() for f in files) == ["local", "meow", "mrow"]


def test_union_after_parent_listing_reads_subfolder_files_with_their_config(
    test_session, tmp_dir
):
    (tmp_dir / "sub").mkdir()
    (tmp_dir / "sub" / "a.txt").write_text("a")
    dc.read_storage(tmp_dir.as_uri(), session=test_session).count()
    config = {"use_listings_cache": False}
    left = dc.read_values(
        file=[dc.File(source="s3://other-bucket", path="b.txt")], session=test_session
    )
    right = dc.read_storage(
        (tmp_dir / "sub").as_uri(), client_config=config, session=test_session
    )

    union = left.union(right)

    files = [f for f in union.to_values("file") if f.path == "sub/a.txt"]
    assert [union.session.catalog.client_config_for(f.source) for f in files] == [
        config
    ]


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
def test_union_reads_a_shared_source_with_the_left_config(cloud_test_catalog, tmp_dir):
    ctc = cloud_test_catalog
    session = ctc.session
    (tmp_dir / "note.txt").write_text("local")
    # Listed once with working credentials, so the right chain reuses this listing.
    dc.read_storage(ctc.src_uri, session=session).count()
    cats = dc.read_storage(f"{ctc.src_uri}/cats/", session=session)
    right = dc.read_storage(
        [f"{ctc.src_uri}/dogs/", tmp_dir.as_uri()],
        client_config=_UNREACHABLE,
        anon=False,
        session=session,
    )

    files = cats.union(right).to_values("file")

    assert sorted(f.read_text() for f in files) == [
        "arf",
        "bark",
        "local",
        "meow",
        "mrow",
        "ruff",
        "woof",
    ]


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
def test_merge_with_chain_of_other_config_reads_right_files_with_their_config(
    cloud_test_catalog, tmp_dir
):
    ctc = cloud_test_catalog
    session = ctc.session
    (tmp_dir / "note.txt").write_text("local")
    local = dc.read_storage(
        tmp_dir.as_uri(), client_config=_anonymous(ctc), session=session
    ).mutate(key=1)
    cats = dc.read_storage(f"{ctc.src_uri}/cats/", session=session).mutate(key=1)

    right_files = local.merge(cats, on="key").to_values("right_file")

    assert sorted(f.read_text() for f in right_files) == ["meow", "mrow"]


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
def test_export_under_prefix_after_union_with_other_config_uses_source_config(
    cloud_test_catalog, tmp_dir
):
    ctc = cloud_test_catalog
    session = ctc.session
    (tmp_dir / "note.txt").write_text("local")
    local = dc.read_storage(
        tmp_dir.as_uri(), client_config=_UNREACHABLE, session=session
    )
    cats = dc.read_storage(f"{ctc.src_uri}/cats/", session=session)
    cat = next(f for f in local.union(cats).to_values("file") if f.path == "cats/cat1")

    cat.export(f"{ctc.src_uri}/out/nested", placement="filename")

    assert (ctc.src / "out" / "nested" / "cat1").read_text() == "meow"


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
def test_to_parquet_after_union_with_other_config_writes_with_destination_config(
    cloud_test_catalog, tmp_dir
):
    ctc = cloud_test_catalog
    session = ctc.session
    (tmp_dir / "note.txt").write_text("local")
    local = dc.read_storage(
        tmp_dir.as_uri(), client_config=_UNREACHABLE, session=session
    )
    cats = dc.read_storage(f"{ctc.src_uri}/cats/", session=session)

    local.union(cats).to_parquet(f"{ctc.src_uri}/out.parquet")

    with (ctc.src / "out.parquet").open("rb") as f:
        assert pq.read_table(f).num_rows == 3


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
def test_list_storage_save_after_session_change_reads_with_listing_config(
    cloud_test_catalog,
):
    ctc = cloud_test_catalog
    anonymous_catalog = ctc.catalog.copy()
    anonymous_catalog.client_config = _anonymous(ctc)
    with ctc.session:
        listing = dc.list_storage(f"{ctc.src_uri}/cats/")
    with dc.Session("anonymous", catalog=anonymous_catalog):
        files = listing.save().to_values("file")

    assert sorted(f.read_text() for f in files) == ["meow", "mrow"]


def test_read_storage(cloud_test_catalog):
    ctc = cloud_test_catalog
    chain = dc.read_storage(ctc.src_uri, session=ctc.session)
    assert chain.count() == 7


def test_read_storage_non_recursive(cloud_test_catalog):
    ctc = cloud_test_catalog
    chain = dc.read_storage(f"{ctc.src_uri}/dogs", session=ctc.session, recursive=False)
    assert chain.count() == 3


def test_read_storage_glob(cloud_test_catalog):
    ctc = cloud_test_catalog
    chain = dc.read_storage(f"{ctc.src_uri}/dogs/*", session=ctc.session)
    assert chain.count() == 3


def test_read_storage_glob_with_dir_component(cloud_test_catalog):
    ctc = cloud_test_catalog
    chain = dc.read_storage(f"{ctc.src_uri}/dogs/oth*/*", session=ctc.session)
    assert chain.count() == 1


def test_read_storage_as_image(cloud_test_catalog):
    ctc = cloud_test_catalog
    chain = dc.read_storage(ctc.src_uri, session=ctc.session, type="image")
    for im in chain.to_values("file"):
        assert isinstance(im, ImageFile)


def test_read_storage_reindex(tmp_dir, test_session):
    tmp_dir = tmp_dir / "parquets"
    path = tmp_dir.as_uri()
    os.mkdir(tmp_dir)

    pd.DataFrame({"name": ["Alice", "Bob"]}).to_parquet(tmp_dir / "test1.parquet")
    assert dc.read_storage(path, session=test_session).count() == 1

    pd.DataFrame({"name": ["Charlie", "David"]}).to_parquet(tmp_dir / "test2.parquet")
    assert dc.read_storage(path, session=test_session).count() == 1
    assert dc.read_storage(path, session=test_session, update=True).count() == 2


def test_read_storage_update_lists_once_per_chain(tmp_dir, test_session):
    (tmp_dir / "a.txt").write_text("a")
    (tmp_dir / "bb.txt").write_text("bb")
    uri = tmp_dir.as_uri()
    dc.read_storage(uri, session=test_session).exec()

    with patch(
        "datachain.lib.listing.write_listing",
        wraps=dc.lib.listing.write_listing,
    ) as write_listing:
        chain = dc.read_storage(uri, session=test_session, update=True)
        large = chain.filter(dc.C("file.size") > 1)
        assert chain.count() == 2
        assert chain.sum("file.size") == 3
        assert large.count() == 1
        assert chain.union(large).count() == 3
        assert write_listing.call_count == 1

        (tmp_dir / "ccc.txt").write_text("ccc")
        updated = dc.read_storage(uri, session=test_session, update=True)
        assert updated.count() == 3
        assert updated.sum("file.size") == 6
        assert write_listing.call_count == 2

        assert chain.count() == 2
        assert large.count() == 1


def test_read_storage_reindex_expired(tmp_dir, test_session):
    tmp_dir = tmp_dir / "parquets"
    os.mkdir(tmp_dir)
    uri = tmp_dir.as_uri()

    lst_ds_name = parse_listing_uri(uri)[0]

    pd.DataFrame({"name": ["Alice", "Bob"]}).to_parquet(tmp_dir / "test1.parquet")
    assert dc.read_storage(uri, session=test_session).count() == 1
    pd.DataFrame({"name": ["Charlie", "David"]}).to_parquet(tmp_dir / "test2.parquet")
    # mark dataset as expired
    test_session.catalog.metastore.update_dataset_version(
        test_session.catalog.get_dataset(lst_ds_name, versions=["1.0.0"]),
        "1.0.0",
        finished_at=datetime.now(UTC) - timedelta(seconds=LISTING_TTL + 20),
    )

    # listing was updated because listing dataset was expired
    assert dc.read_storage(uri, session=test_session).count() == 2


def test_read_storage_with_fsspec_uri(tmp_dir, test_session):
    (tmp_dir / "alpha.txt").write_text("a")
    (tmp_dir / "beta.txt").write_text("b")
    uri = path_to_fsspec_uri(str(tmp_dir))
    assert sorted(
        dc.read_storage(uri, session=test_session).to_values("file.path")
    ) == ["alpha.txt", "beta.txt"]


def test_read_storage_special_chars_in_fsspec_uri(tmp_dir, test_session):
    base = tmp_dir / "dir #% special"
    base.mkdir()
    (base / "data.txt").write_text("x")
    uri = path_to_fsspec_uri(str(base))
    assert dc.read_storage(uri, session=test_session).to_values("file.path") == [
        "data.txt"
    ]


def test_read_storage_rfc_encoded_uri_targets_literal_path(tmp_dir, test_session):
    # Path.as_uri() encodes the space as %20; fsspec doesn't decode it,
    # so the listing resolves to the literal "dir%20name" dir on disk.
    space_dir = tmp_dir / "dir name"
    space_dir.mkdir()
    (space_dir / "real.txt").write_text("x")

    percent_dir = tmp_dir / "dir%20name"
    percent_dir.mkdir()
    (percent_dir / "wrong.txt").write_text("x")

    listed = dc.read_storage(space_dir.as_uri(), session=test_session).to_values(
        "file.path"
    )
    assert listed == ["wrong.txt"]


@pytest.mark.parametrize(
    "cloud_type,version_aware",
    [("s3", True), ("gs", False), ("gs", True), ("azure", False)],
    indirect=True,
)
def test_read_storage_reads_keys_with_double_slash(cloud_test_catalog):
    ctc = cloud_test_catalog
    client = ctc.catalog.get_client(ctc.src_uri)
    prefix = f"double-slash-{uuid.uuid4().hex[:8]}"
    client.fs.pipe_file(f"{client.name}/{prefix}/d//e.txt", b"inside")
    client.fs.invalidate_cache()
    try:
        chain = dc.read_storage(f"{ctc.src_uri}/{prefix}", session=ctc.session)
        (file,) = chain.to_values("file")
        file._set_stream(ctc.catalog)
        assert file.path == f"{prefix}/d//e.txt"
        assert file.read() == b"inside"
    finally:
        client.fs.rm(f"{client.name}/{prefix}", recursive=True)
        client.fs.invalidate_cache()


@pytest.mark.parametrize("cloud_type,version_aware", [("s3", False)], indirect=True)
@pytest.mark.parametrize("reuse_parent", [False, True])
@pytest.mark.parametrize(
    "suffix,recursive,expected",
    [
        ("d/", False, ["d/e.txt"]),
        ("d//*.txt", True, ["d//e.txt"]),
        ("d//", True, ["d//e.txt", "d///f.txt"]),
    ],
)
def test_read_storage_preserves_empty_folder_segments(
    cloud_test_catalog, cloud_prefix, reuse_parent, suffix, recursive, expected
):
    ctc = cloud_test_catalog
    client = ctc.catalog.get_client(ctc.src_uri)
    for key in ["d/e.txt", "d//e.txt", "d///f.txt"]:
        client.fs.pipe_file(f"{client.name}/{cloud_prefix}/{key}", key.encode())
    client.fs.invalidate_cache()
    if reuse_parent:
        dc.read_storage(f"{ctc.src_uri}/{cloud_prefix}/", session=ctc.session).exec()
    uri = f"{ctc.src_uri}/{cloud_prefix}/{suffix}"
    expected_paths = [f"{cloud_prefix}/{k}" for k in sorted(expected)]

    assert (
        sorted(
            dc.read_storage(uri, session=ctc.session, recursive=recursive).to_values(
                "file.path"
            )
        )
        == expected_paths
    )
    assert (
        sorted(
            f.path
            for f in dc.list_storage(uri, session=ctc.session, recursive=recursive)
        )
        == expected_paths
    )


@pytest.mark.parametrize(
    "cloud_type,version_aware",
    [("s3", True), ("gs", True)],
    indirect=True,
)
def test_read_storage_versions(cloud_test_catalog, cloud_prefix):
    ctc = cloud_test_catalog
    session = ctc.session
    prefix = cloud_prefix
    (ctc.src / prefix / "kept").write_text("1")
    (ctc.src / prefix / "kept").write_text("22")  # a second version
    (ctc.src / prefix / "gone").write_text("x")
    (ctc.src / prefix / "gone").unlink()  # a deleted object
    uri = f"{ctc.src_uri}/{prefix}"

    def listing(versions):
        name = parse_listing_uri(uri, versions=versions)[0]
        (info,) = [ls for ls in session.catalog.listings() if ls.name == name]
        return info

    full = dc.read_storage(uri, session=session).to_list("file.path", "file.size")
    current = dc.read_storage(uri, session=session, versions=False)

    assert full == [(f"{prefix}/kept", 2)]
    assert current.to_list("file.path", "file.size", "file.version") == [
        (f"{prefix}/kept", 2, "")
    ]
    rows = dc.list_storage(uri, session=session, versions=False)
    assert [(r.path, r.version) for r in rows] == [(f"{prefix}/kept", "")]
    # the two listings are cached apart and hold different rows
    assert listing(True).versions
    assert not listing(False).versions
    assert listing(True).uri == listing(False).uri == f"{uri}/"
    assert listing(False).num_objects == 1
    assert listing(True).num_objects > 1
    assert {ls.name for ls in session.catalog.listings(prefix=f"{uri}/")} == {
        listing(True).name,
        listing(False).name,
    }


@pytest.mark.parametrize(
    "cloud_type,version_aware",
    [("s3", True), ("gs", True)],
    indirect=True,
)
def test_read_storage_all_versions_reads_the_latest_listing(
    cloud_test_catalog, cloud_prefix, mocker
):
    ctc = cloud_test_catalog
    session = ctc.session
    prefix = cloud_prefix
    (ctc.src / prefix / "kept").write_text("1")
    (ctc.src / prefix / "kept").write_text("22")
    (ctc.src / prefix / "gone").write_text("x")
    (ctc.src / prefix / "gone").unlink()
    uri = f"{ctc.src_uri}/{prefix}"
    write_listing = mocker.spy(listing_lib, "write_listing")

    latest = dc.read_storage(uri, session=session)
    every = dc.read_storage(uri, session=session, versions="all")

    assert latest.to_list("file.path", "file.is_deleted") == [(f"{prefix}/kept", False)]
    assert [r.path for r in dc.list_storage(uri, session=session)] == [f"{prefix}/kept"]
    assert sorted(
        every.to_list("file.path", "file.size", "file.is_latest", "file.is_deleted")
    ) == [
        (f"{prefix}/gone", 0, False, True),
        (f"{prefix}/gone", 1, False, False),
        (f"{prefix}/kept", 1, False, False),
        (f"{prefix}/kept", 2, True, False),
    ]
    (listing,) = session.catalog.listings(prefix=f"{uri}/")
    assert listing.name == parse_listing_uri(uri)[0]
    assert write_listing.call_count == 1


@pytest.mark.parametrize("versions", [False, True, "all"])
def test_versions_of_unversioned_storage_give_the_same_rows(
    tmp_dir, test_session, versions
):
    (tmp_dir / "a.txt").write_text("a")
    uri = tmp_dir.as_uri()

    chain = dc.read_storage(uri, session=test_session, versions=versions)

    assert chain.to_list("file.path", "file.is_latest") == [("a.txt", True)]
    rows = dc.list_storage(uri, session=test_session, versions=versions)
    assert [r.path for r in rows] == ["a.txt"]
    assert [ls.name for ls in test_session.catalog.listings()] == [
        parse_listing_uri(f"{uri}/")[0]
    ]


@pytest.mark.parametrize("versions", ["latest", 2, 0, 1, 1.0, np.bool_(True)])
@pytest.mark.parametrize("reader", [dc.read_storage, dc.list_storage])
def test_storage_rejects_unknown_versions(tmp_dir, test_session, versions, reader):
    with pytest.raises(ValueError, match="versions must be"):
        reader(tmp_dir.as_uri(), session=test_session, versions=versions)


def test_read_storage_versions_none_lists_current_objects(tmp_dir, test_session):
    (tmp_dir / "a.txt").write_text("a")

    chain = dc.read_storage(tmp_dir.as_uri(), session=test_session, versions=None)

    assert chain.to_values("file.path") == ["a.txt"]


def test_read_storage_all_versions_refuses_delta(tmp_dir, test_session):
    with pytest.raises(ValueError, match="delta is not supported"):
        dc.read_storage(
            tmp_dir.as_uri(), session=test_session, versions="all", delta=True
        )


@pytest.mark.parametrize(
    "cloud_type",
    ["s3", "azure", "gs"],
    indirect=True,
)
def test_read_storage_partials(cloud_test_catalog):
    ctc = cloud_test_catalog
    src_uri = ctc.src_uri
    session = ctc.session

    def _list_dataset_name(uri: str) -> str:
        name = parse_listing_uri(uri)[0]
        assert name
        return name

    dogs_uri = f"{src_uri}/dogs"
    dc.read_storage(dogs_uri, session=session).exec()
    assert _get_listing_datasets(session) == [
        f"{_list_dataset_name(dogs_uri)}@v1.0.0",
    ]

    dc.read_storage(f"{src_uri}/dogs/others", session=session)
    assert _get_listing_datasets(session) == [
        f"{_list_dataset_name(dogs_uri)}@v1.0.0",
    ]

    dc.read_storage(src_uri, session=session).exec()
    assert _get_listing_datasets(session) == sorted(
        [
            f"{_list_dataset_name(dogs_uri)}@v1.0.0",
            f"{_list_dataset_name(src_uri)}@v1.0.0",
        ]
    )

    dc.read_storage(f"{src_uri}/cats", session=session).exec()
    assert _get_listing_datasets(session) == sorted(
        [
            f"{_list_dataset_name(dogs_uri)}@v1.0.0",
            f"{_list_dataset_name(src_uri)}@v1.0.0",
        ]
    )


@pytest.mark.parametrize(
    "cloud_type",
    ["s3", "azure", "gs"],
    indirect=True,
)
def test_read_storage_partials_with_update(cloud_test_catalog):
    ctc = cloud_test_catalog
    src_uri = ctc.src_uri
    session = ctc.session

    def _list_dataset_name(uri: str) -> str:
        name = parse_listing_uri(uri)[0]
        assert name
        return name

    uri = f"{src_uri}/cats"
    dc.read_storage(uri, session=session).exec()
    assert _get_listing_datasets(session) == sorted(
        [
            f"{_list_dataset_name(uri)}@v1.0.0",
        ]
    )

    dc.read_storage(uri, session=session, update=True).exec()
    assert _get_listing_datasets(session) == sorted(
        [
            f"{_list_dataset_name(uri)}@v1.0.0",
        ]
    )


def test_read_storage_listing_happens_once(cloud_test_catalog, cloud_type):
    ctc = cloud_test_catalog
    uri = f"{ctc.src_uri}"
    ds_name = "cats_dogs"

    chain = dc.read_storage(uri, session=ctc.session)
    dc_cats = chain.filter(dc.C("file.path").glob("cats*"))
    dc_dogs = chain.filter(dc.C("file.path").glob("dogs*"))
    dc_cats.union(dc_dogs).save(ds_name)

    lst_ds_name = parse_listing_uri(uri)[0]
    assert _get_listing_datasets(ctc.session) == [f"{lst_ds_name}@v1.0.0"]


def test_read_storage_dependencies(cloud_test_catalog, cloud_type):
    ctc = cloud_test_catalog
    src_uri = ctc.src_uri
    uri = f"{src_uri}/cats"
    dep_name, _, _ = parse_listing_uri(uri)
    ds_name = "dep"
    dc.read_storage(uri, session=ctc.session).save(ds_name)
    dependencies = ctc.session.catalog.get_dataset_dependencies(ds_name, "1.0.0")
    assert len(dependencies) == 1
    assert dependencies[0].type == DatasetDependencyType.STORAGE
    assert dependencies[0].name == dep_name


def test_persist_not_affects_dependencies(tmp_dir, test_session):
    for i in range(4):
        (tmp_dir / f"file{i}.txt").write_text(f"file{i}")

    uri = tmp_dir.as_uri()
    dep_name, _, _ = parse_listing_uri(uri)
    chain = dc.read_storage(uri, session=test_session)  # .persist()
    # calling multiple persists to create temp datasets
    chain = chain.persist()
    chain = chain.persist()
    chain = chain.persist()
    chain.save("test-data")
    dependencies = test_session.catalog.get_dataset_dependencies("test-data", "1.0.0")

    assert len(dependencies) == 1
    assert dependencies[0].name == dep_name
    assert dependencies[0].type == DatasetDependencyType.STORAGE


@pytest.mark.parametrize("use_cache", [False, True])
def test_read_file(cloud_test_catalog, use_cache):
    ctc = cloud_test_catalog

    chain = dc.read_storage(ctc.src_uri, session=ctc.session)
    for file in chain.settings(cache=use_cache).to_values("file"):
        assert file.get_local_path() is None
        file.read()
        assert bool(file.get_local_path()) is use_cache


@pytest.mark.parametrize(
    "cloud_type",
    ["s3", "azure", "gs"],
    indirect=True,
)
def test_read_storage_multiple_uris_cache(cloud_test_catalog):
    ctc = cloud_test_catalog
    src_uri = ctc.src_uri
    session = ctc.session

    with pytest.raises(ValueError):
        dc.read_storage([])  # No URIs provided

    with patch(
        "datachain.lib.listing.get_listing",
        wraps=dc.lib.listing.get_listing,
    ) as mock_get_listing:
        chain = dc.read_storage(
            [
                f"{src_uri}/cats",
                f"{src_uri}/dogs",
                f"{src_uri}/cats/cat*",
                f"{src_uri}/dogs/dog*",
            ],
            session=session,
            update=True,
        ).exec()

        assert chain.count() == 11

        files = chain.to_values("file")
        assert {f.name for f in files} == {
            "cat1",
            "cat2",
            "dog1",
            "dog2",
            "dog3",
            "dog4",
        }

        # Verify read_records was called exactly twice
        assert mock_get_listing.call_count == 4  # TODO FIX THIS


def test_progress_bar_cleanup(capsys, test_session):
    """tqdm bars should erase residual chars after closing (#1581)."""
    dc.read_values(val=[1, 2, 3], session=test_session).map(
        doubled=lambda val: val * 2, output=int
    ).to_pandas()
    captured = capsys.readouterr()
    assert "\033[K" in captured.err


def test_show(capsys, test_session):
    first_name = ["Alice", "Bob", "Charlie"]
    dc.read_values(
        first_name=first_name,
        age=[40, 30, None],
        city=[
            "Houston",
            "Los Angeles",
            None,
        ],
        session=test_session,
    ).order_by("first_name").show()
    captured = capsys.readouterr()
    normalized_output = re.sub(r"\s+", " ", captured.out)
    assert "first_name age city" in normalized_output
    for i in range(3):
        assert f"{i} {first_name[i]}" in normalized_output


@skip_if_not_sqlite
def test_show_preserves_none(capsys, test_session):
    chain = dc.read_values(
        score=[1, None],
        ts=[
            datetime(2020, 1, 1, tzinfo=UTC),
            None,
        ],
        session=test_session,
    )

    chain.show()

    captured = capsys.readouterr().out
    assert "NaN" not in captured
    assert "NaT" not in captured
    assert captured.count("None") >= 2


def test_show_without_temp_datasets(capsys, test_session):
    dc.read_values(
        key=[1, 2, 3, 4], session=test_session
    ).persist()  # creates temp dataset
    dc.datasets().show()
    captured = capsys.readouterr()
    normalized_output = re.sub(r"\s+", " ", captured.out)
    print(normalized_output)
    assert "Empty result" in normalized_output


def test_save(test_session, ignore_checkpoints):
    chain = dc.read_values(key=["a", "b", "c"])
    chain.save(
        name="new_name",
        version="1.0.0",
        description="new description",
        attrs=["new_label", "old_label"],
    )

    ds = test_session.catalog.get_dataset("new_name")
    assert ds.name == "new_name"
    assert ds.description == "new description"
    assert ds.attrs == ["new_label", "old_label"]

    chain.save(
        name="new_name",
        description="updated description",
        attrs=["new_label", "old_label", "new_label2"],
    )
    ds = test_session.catalog.get_dataset("new_name")
    assert ds.name == "new_name"
    assert ds.description == "updated description"
    assert ds.attrs == ["new_label", "old_label", "new_label2"]


def test_show_nested_empty(capsys, test_session):
    files = [
        File(size=s, path=p) for p, s in zip(list("abcde"), range(5), strict=False)
    ]
    dc.read_values(file=files, session=test_session).limit(0).show()

    captured = capsys.readouterr()
    normalized_output = re.sub(r"\s+", " ", captured.out)
    assert "Empty result" in normalized_output
    assert "('file', 'path')" in normalized_output


def test_show_empty(capsys, test_session):
    first_name = ["Alice", "Bob", "Charlie"]
    dc.read_values(first_name=first_name, session=test_session).limit(0).show()

    captured = capsys.readouterr()
    normalized_output = re.sub(r"\s+", " ", captured.out)
    assert "Empty result" in normalized_output
    assert "Columns: ['first_name']" in normalized_output


def test_show_limit(capsys, test_session):
    first_name = ["Alice", "Bob", "Charlie"]
    dc.read_values(
        first_name=first_name,
        age=[40, 30, None],
        city=[
            "Houston",
            "Los Angeles",
            None,
        ],
        session=test_session,
    ).limit(1).show()
    captured = capsys.readouterr()
    new_line_count = captured.out.count("\n")
    assert new_line_count == 2


def test_show_transpose(capsys, test_session):
    first_name = ["Alice", "Bob", "Charlie"]
    last_name = ["A", "B", "C"]
    dc.read_values(
        first_name=first_name,
        last_name=last_name,
        session=test_session,
    ).order_by("first_name", "last_name").show(transpose=True)
    captured = capsys.readouterr()
    stripped_output = re.sub(r"\s+", " ", captured.out)
    assert " ".join(first_name) in stripped_output
    assert " ".join(last_name) in stripped_output


def test_show_truncate(capsys, test_session):
    client = ["Alice A", "Bob B", "Charles C"]
    details = [
        (
            "This is a very long piece of text that would not fit in the default "
            "output "
            "because pandas will truncate the column"
        ),
        "Gives good tips",
        "Not very nice",
    ]

    chain = dc.read_values(
        client=client,
        details=details,
        session=test_session,
    )

    chain.show()
    captured = capsys.readouterr()
    normalized_output = re.sub(r"\s+", " ", captured.out)
    assert f"{client[0]} {details[0][:10]}" in normalized_output
    assert details[0] not in normalized_output
    for i in [1, 2]:
        assert f"{client[i]} {details[i]}" in normalized_output


def test_show_no_truncate(capsys, test_session):
    client = ["Alice A", "Bob B", "Charles C"]
    details = [
        (
            "This is a very long piece of text that would not fit in the default "
            "output "
            "because pandas will truncate the column"
        ),
        "Gives good tips",
        "Not very nice",
    ]

    chain = dc.read_values(
        client=client,
        details=details,
        session=test_session,
    )

    chain.show(truncate=False)
    captured = capsys.readouterr()
    normalized_output = re.sub(r"\s+", " ", captured.out)
    for i in range(3):
        assert client[i] in normalized_output
        assert details[i] in normalized_output


@pytest.mark.parametrize("ordered_by", ["letter", "number"])
def test_show_ordered(capsys, test_session, ordered_by):
    numbers = [6, 2, 3, 1, 5, 7, 4]
    letters = ["u", "y", "x", "z", "v", "t", "w"]

    dc.read_values(number=numbers, letter=letters, session=test_session).order_by(
        ordered_by
    ).show()

    captured = capsys.readouterr()
    normalized_lines = [
        re.sub(r"\s+", " ", line).strip() for line in captured.out.strip().split("\n")
    ]

    ordered_entries = sorted(
        zip(numbers, letters, strict=False),
        key=lambda x: x[0 if ordered_by == "number" else 1],
    )

    assert normalized_lines[0].strip() == "number letter"
    for i, line in enumerate(normalized_lines[1:]):
        number, letter = ordered_entries[i]
        assert line == f"{i} {number} {letter}"


def test_read_storage_dataset_stats(tmp_dir, test_session):
    for i in range(4):
        (tmp_dir / f"file{i}.txt").write_text(f"file{i}")

    chain = dc.read_storage(tmp_dir.as_uri(), session=test_session).save("test-data")
    version = test_session.catalog.get_dataset(
        chain.name,
        versions=[chain.version],
    ).get_version(chain.version)
    assert version.num_objects == 4
    assert version.size == 20


def test_read_storage_check_rows(tmp_dir, test_session):
    stats = {}
    for i in range(4):
        file = tmp_dir / f"{i}.txt"
        file.write_text(f"file{i}")
        stats[file.name] = file.stat()

    chain = dc.read_storage(tmp_dir.as_uri(), session=test_session).save("test-data")

    for file in chain.to_values("file"):
        assert isinstance(file, File)
        stat = stats[file.name]
        assert file == File(
            source=Path(tmp_dir).as_uri(),
            path=file.path,
            size=stat.st_size,
            version="",
            etag=stat.st_mtime.hex(),
            is_latest=True,
            last_modified=datetime.fromtimestamp(stat.st_mtime, tz=UTC),
            location=None,
        )


@pytest.mark.parametrize("processes", [False, 2, True])
@pytest.mark.xdist_group(name="tmpfile")
def test_parallel(processes, test_session_tmpfile):
    prefix = "t & "
    vals = ["a", "b", "c", "d", "e", "f", "g", "h", "i"]

    res = list(
        dc.read_values(key=vals, session=test_session_tmpfile)
        .settings(parallel=processes)
        .map(res=lambda key: prefix + key)
        .order_by("res")
        .to_values("res")
    )

    assert res == [prefix + v for v in vals]


@pytest.mark.parametrize(
    "cloud_type,version_aware",
    [("s3", True)],
    indirect=True,
)
def test_avoid_recalculation_after_save(cloud_test_catalog, monkeypatch):
    monkeypatch.delenv("DATACHAIN_DISTRIBUTED", raising=False)

    calls = 0

    def name_len(path):
        nonlocal calls
        calls += 1
        return (len(path),)

    uri = cloud_test_catalog.src_uri
    session = cloud_test_catalog.session
    ds = (
        dc.read_storage(uri, session=session)
        .filter(dc.C("file.path").glob("*/dog1"))
        .map(name_len, params=["file.path"], output={"name_len": int})
    )
    ds2 = ds.save("ds1")

    assert ds2._query.steps == []
    assert ds2._query.dependencies == set()
    assert isinstance(ds2._query.starting_step, QueryStep)
    ds2.save("ds2")
    assert calls == 1  # UDF should be called only once


@pytest.mark.parametrize(
    "cloud_type,version_aware",
    [("s3", True)],
    indirect=True,
)
def test_row_number_with_order_by_name_len_desc_and_name_asc(cloud_test_catalog):
    session = cloud_test_catalog.session

    path = cloud_test_catalog.src_uri
    ds_name = uuid.uuid4().hex

    def name_len(path):
        return (len(posixpath.basename(path)),)

    dc.read_storage(path, session=session).map(
        name_len, params=["file.path"], output={"name_len": int}
    ).order_by("name_len", descending=True).order_by("file.path").save(ds_name)

    assert dc.read_dataset(name=ds_name, session=session).to_list(
        "sys.id", "file.path"
    ) == [
        (1, "description"),
        (2, "cats/cat1"),
        (3, "cats/cat2"),
        (4, "dogs/dog1"),
        (5, "dogs/dog2"),
        (6, "dogs/dog3"),
        (7, "dogs/others/dog4"),
    ]


@pytest.mark.parametrize(
    "cloud_type,version_aware",
    [("s3", True)],
    indirect=True,
)
def test_row_number_with_order_by_before_map(cloud_test_catalog):
    session = cloud_test_catalog.session

    path = cloud_test_catalog.src_uri
    ds_name = uuid.uuid4().hex

    def name_len(path):
        return (len(posixpath.basename(path)),)

    dc.read_storage(path, session=session).order_by("file.path").map(
        name_len, params=["file.path"], output={"name_len": int}
    ).save(ds_name)

    # we should preserve order in final result based on order by which was added
    # before add_signals
    assert dc.read_dataset(name=ds_name, session=session).to_list(
        "sys.id", "file.path"
    ) == [
        (1, "cats/cat1"),
        (2, "cats/cat2"),
        (3, "description"),
        (4, "dogs/dog1"),
        (5, "dogs/dog2"),
        (6, "dogs/dog3"),
        (7, "dogs/others/dog4"),
    ]


@pytest.mark.parametrize(
    "cloud_type,version_aware",
    [("s3", True)],
    indirect=True,
)
@pytest.mark.xdist_group(name="tmpfile")
def test_gen_parallel(cloud_test_catalog_tmpfile):
    session = cloud_test_catalog_tmpfile.session

    def func(file) -> Iterator[tuple[str]]:
        for i in range(5):
            yield (f"{file.path}_{i}",)

    chain = (
        dc.read_storage(cloud_test_catalog_tmpfile.src_uri, session=session)
        .settings(parallel=True)
        .gen(gen=func, params=["file"], output={"val": str})
        .order_by("val")
    )
    assert chain.to_values("val") == [
        "cats/cat1_0",
        "cats/cat1_1",
        "cats/cat1_2",
        "cats/cat1_3",
        "cats/cat1_4",
        "cats/cat2_0",
        "cats/cat2_1",
        "cats/cat2_2",
        "cats/cat2_3",
        "cats/cat2_4",
        "description_0",
        "description_1",
        "description_2",
        "description_3",
        "description_4",
        "dogs/dog1_0",
        "dogs/dog1_1",
        "dogs/dog1_2",
        "dogs/dog1_3",
        "dogs/dog1_4",
        "dogs/dog2_0",
        "dogs/dog2_1",
        "dogs/dog2_2",
        "dogs/dog2_3",
        "dogs/dog2_4",
        "dogs/dog3_0",
        "dogs/dog3_1",
        "dogs/dog3_2",
        "dogs/dog3_3",
        "dogs/dog3_4",
        "dogs/others/dog4_0",
        "dogs/others/dog4_1",
        "dogs/others/dog4_2",
        "dogs/others/dog4_3",
        "dogs/others/dog4_4",
    ]


@pytest.mark.parametrize(
    "cloud_type,version_aware",
    [("s3", True)],
    indirect=True,
)
def test_gen_with_new_columns_numpy(cloud_test_catalog, dogs_dataset):
    session = cloud_test_catalog.session

    def gen_numpy():
        for _ in range(10):
            yield (
                np.int32(11),
                np.int64(12),
                np.float32(0.5),
                np.float64(0.5),
                np.int32(13),
                np.array([[0.5], [0.5]], dtype=np.float32),
                np.array([0.5, 0.5], dtype=np.float32),
                np.array([0.5, 0.5], dtype=np.float64),
                np.array([14, 15], dtype=np.int32),
                np.array([], dtype=np.float32),
            )

    dc.read_storage(cloud_test_catalog.src_uri, session=session).gen(
        subobject=gen_numpy,
        output={
            "int_col_32": int,
            "int_col_64": int,
            "float_col_32": float,
            "float_col_64": float,
            "int_float_col_32": float,
            "array_col_nested": list[list[float]],
            "array_col_32": list[float],
            "array_col_64": list[float],
            "array_int_float_col_32": list[float],
            "array_empty_col_32": list[float],
        },
    ).save("dogs_with_rows_and_signals")

    chain = dc.read_dataset(name="dogs_with_rows_and_signals", session=session)
    for r in chain.to_iter(
        "int_col_32",
        "int_col_64",
        "float_col_32",
        "float_col_64",
        "int_float_col_32",
        "array_col_nested",
        "array_col_32",
        "array_col_64",
        "array_int_float_col_32",
        "array_empty_col_32",
    ):
        assert r == (
            11,
            12,
            0.5,
            0.5,
            13.0,
            [[0.5], [0.5]],
            [0.5, 0.5],
            [0.5, 0.5],
            [14.0, 15.0],
            [],
        )


@pytest.mark.parametrize(
    "cloud_type,version_aware",
    [("s3", True)],
    indirect=True,
)
def test_gen_with_new_columns_wrong_type(cloud_test_catalog, dogs_dataset):
    session = cloud_test_catalog.session

    def gen_func():
        yield (0.5)

    with pytest.raises(dc.DataChainError) as exc_info:
        dc.read_storage(cloud_test_catalog.src_uri, session=session).gen(
            new_val=gen_func, output={"new_val": int}
        ).show()
    assert "invalid value" in str(exc_info.value)
    assert "new_val" in str(exc_info.value)
    assert "Expected int" in str(exc_info.value)
    assert "got 0.5" in str(exc_info.value)


def test_similarity_search(cloud_test_catalog):
    session = cloud_test_catalog.session
    src_uri = cloud_test_catalog.src_uri

    def calc_emb(file):
        text = file.read().decode("utf-8")
        return text_embedding(text)

    target_embedding = (
        dc.read_storage(src_uri, session=session)
        .filter(dc.C("file.path").glob("*description"))
        .order_by("file.path")
        .limit(1)
        .map(embedding=calc_emb, output={"embedding": list[float]})
    ).to_values("embedding")[0]

    chain = (
        dc.read_storage(src_uri, session=session)
        .map(embedding=calc_emb, output={"embedding": list[float]})
        .mutate(
            cos_dist=func.cosine_distance("embedding", target_embedding),
            eucl_dist=func.euclidean_distance("embedding", target_embedding),
        )
        .order_by("file.path")
    )
    count = chain.count()
    assert count == 7

    expected = [
        ("cats/cat1", 0.8508677010357059, 1.9078358385397216),
        ("cats/cat2", 0.8508677010357059, 1.9078358385397216),
        ("description", 0.0, 0.0),
        ("dogs/dog1", 0.7875133863812602, 1.8750659656122843),
        ("dogs/dog2", 0.7356502722055684, 1.775619888314893),
        ("dogs/dog3", 0.7695916496857775, 1.8344983482620636),
        ("dogs/others/dog4", 0.9789704524691446, 2.0531542018152322),
    ]

    for (p1, c1, e1), (p2, c2, e2) in zip(
        chain.to_iter("file.path", "cos_dist", "eucl_dist"), expected, strict=False
    ):
        assert p1.endswith(p2)
        assert math.isclose(c1, c2, abs_tol=1e-5)
        assert math.isclose(e1, e2, abs_tol=1e-5)


@pytest.mark.parametrize("process", [process_tar, process_webdataset()])
def test_tar_rejects_compressed_archive(tmp_dir, test_session, process):
    shard = make_tar({"0.jpg": "image", "0.txt": "caption"})
    (tmp_dir / "shard.tar").write_bytes(gzip.compress(shard))

    chain = dc.read_storage(tmp_dir.as_uri(), session=test_session).gen(out=process)
    with pytest.raises(FileError, match="compressed tars are not supported"):
        chain.to_list()


@pytest.mark.parametrize("tree", [TARRED_TREE], indirect=True)
def test_process_and_open_tar(cloud_test_catalog, cloud_type):
    ctc = cloud_test_catalog
    chain = (
        dc.read_storage(ctc.src_uri, session=ctc.session)
        .settings(cache=True, prefetch=2)
        .gen(file=process_tar)
        .map(content=lambda file: str(file.read(), encoding="utf-8"))
    )
    assert chain.count() == 7

    assert {
        (content, file.path) for file, content in chain.to_iter("file", "content")
    } == {
        ("meow", "animals.tar/cats/cat1"),
        ("mrow", "animals.tar/cats/cat2"),
        ("Cats and Dogs", "animals.tar/description"),
        ("woof", "animals.tar/dogs/dog1"),
        ("arf", "animals.tar/dogs/dog2"),
        ("bark", "animals.tar/dogs/dog3"),
        ("ruff", "animals.tar/dogs/others/dog4"),
    }


def test_group_by_signals(cloud_test_catalog):
    from datachain import func

    session = cloud_test_catalog.session
    src_uri = cloud_test_catalog.src_uri

    class FileInfo(DataModel):
        path: str = ""
        name: str = ""

    def file_info(file: File) -> FileInfo:
        full_path = file.source.rstrip("/") + "/" + file.path
        rel_path = posixpath.relpath(full_path, src_uri)
        path_parts = rel_path.split("/", 1)
        return FileInfo(
            path=path_parts[0] if len(path_parts) > 1 else "",
            name=path_parts[1] if len(path_parts) > 1 else path_parts[0],
        )

    ds = (
        dc.read_storage(src_uri, session=session)
        .map(file_info, params=["file"], output={"file_info": FileInfo})
        .group_by(
            cnt=func.count(),
            sum=func.sum("file.size"),
            value=func.any_value("file.size"),
            partition_by="file_info.path",
        )
        .save("my-ds")
    )

    fp_file_info_path = compute_model_fingerprint(FileInfo, {"path": None})
    fi_partial_base = f"FileInfoPartial_{fp_file_info_path[:10]}"
    fi_partial_name = f"{fi_partial_base}@v1"

    assert ds.signals_schema.serialize() == {
        "_custom_types": {
            fi_partial_name: {
                "bases": [
                    (
                        fi_partial_base,
                        "datachain.lib.signal_schema",
                        fi_partial_name,
                    ),
                    ("DataModel", "datachain.lib.data_model", "DataModel@v1"),
                    ("BaseModel", "pydantic.main", None),
                    ("object", "builtins", None),
                ],
                "fields": {"path": "str"},
                "hidden_fields": [],
                "name": fi_partial_name,
                "schema_version": 2,
                "partial_fingerprint": fp_file_info_path,
            }
        },
        "file_info": fi_partial_name,
        "cnt": "int",
        "sum": "int",
        "value": "int",
    }
    assert sorted_dicts(ds.to_records(), "file_info__path") == sorted_dicts(
        [
            {"file_info__path": "", "cnt": 1, "sum": 13, "value": ANY_VALUE(13)},
            {"file_info__path": "cats", "cnt": 2, "sum": 8, "value": ANY_VALUE(4)},
            {"file_info__path": "dogs", "cnt": 4, "sum": 15, "value": ANY_VALUE(3, 4)},
        ],
        "file_info__path",
    )


def test_group_by_signals_same_model(cloud_test_catalog):
    from datachain import func

    session = cloud_test_catalog.session
    src_uri = cloud_test_catalog.src_uri

    class FileInfo(DataModel):
        path: str = ""
        name: str = ""

    def file_info(file: File) -> FileInfo:
        full_path = file.source.rstrip("/") + "/" + file.path
        rel_path = posixpath.relpath(full_path, src_uri)
        path_parts = rel_path.split("/", 1)
        return FileInfo(
            path=path_parts[0] if len(path_parts) > 1 else "",
            name=path_parts[1] if len(path_parts) > 1 else path_parts[0],
        )

    ds = (
        dc.read_storage(src_uri, session=session)
        .map(f1=file_info)
        .map(f2=file_info)
        .group_by(
            cnt=func.count(),
            sum=func.sum("file.size"),
            partition_by=("f1.name", "f2.path"),
        )
        .save("my-ds")
    )

    fp_file_info_name = compute_model_fingerprint(FileInfo, {"name": None})
    fp_file_info_path = compute_model_fingerprint(FileInfo, {"path": None})
    fi_name_base = f"FileInfoPartial_{fp_file_info_name[:10]}"
    fi_name_full = f"{fi_name_base}@v1"
    fi_path_base = f"FileInfoPartial_{fp_file_info_path[:10]}"
    fi_path_full = f"{fi_path_base}@v1"

    assert ds.signals_schema.serialize() == {
        "_custom_types": {
            fi_name_full: {
                "bases": [
                    (fi_name_base, "datachain.lib.signal_schema", fi_name_full),
                    ("DataModel", "datachain.lib.data_model", "DataModel@v1"),
                    ("BaseModel", "pydantic.main", None),
                    ("object", "builtins", None),
                ],
                "fields": {"name": "str"},
                "hidden_fields": [],
                "name": fi_name_full,
                "schema_version": 2,
                "partial_fingerprint": fp_file_info_name,
            },
            fi_path_full: {
                "bases": [
                    (fi_path_base, "datachain.lib.signal_schema", fi_path_full),
                    ("DataModel", "datachain.lib.data_model", "DataModel@v1"),
                    ("BaseModel", "pydantic.main", None),
                    ("object", "builtins", None),
                ],
                "fields": {"path": "str"},
                "hidden_fields": [],
                "name": fi_path_full,
                "schema_version": 2,
                "partial_fingerprint": fp_file_info_path,
            },
        },
        "f1": fi_name_full,
        "f2": fi_path_full,
        "cnt": "int",
        "sum": "int",
    }
    assert sorted_dicts(ds.to_records(), "f1__name", "f2__path") == sorted_dicts(
        [
            {"f1__name": "cat1", "f2__path": "cats", "cnt": 1, "sum": 4},
            {"f1__name": "cat2", "f2__path": "cats", "cnt": 1, "sum": 4},
            {"f1__name": "description", "f2__path": "", "cnt": 1, "sum": 13},
            {"f1__name": "dog1", "f2__path": "dogs", "cnt": 1, "sum": 4},
            {"f1__name": "dog2", "f2__path": "dogs", "cnt": 1, "sum": 3},
            {"f1__name": "dog3", "f2__path": "dogs", "cnt": 1, "sum": 4},
            {"f1__name": "others/dog4", "f2__path": "dogs", "cnt": 1, "sum": 4},
        ],
        "f1__name",
        "f2__path",
    )


def test_group_by_signals_nested(cloud_test_catalog):
    from datachain import func

    session = cloud_test_catalog.session
    src_uri = cloud_test_catalog.src_uri

    class FileName(DataModel):
        name: str = ""
        ext: str = ""

    class FileInfo(DataModel):
        path: str = ""
        name: FileName

    def file_info(file: File) -> FileInfo:
        full_path = file.source.rstrip("/") + "/" + file.path
        rel_path = posixpath.relpath(full_path, src_uri)
        path_parts = rel_path.split("/", 1)
        file_name = path_parts[1] if len(path_parts) > 1 else path_parts[0]
        return FileInfo(
            path=path_parts[0] if len(path_parts) > 1 else "",
            name=FileName(
                name=file_name,
                ext=posixpath.splitext(file_name)[1].lstrip("."),
            ),
        )

    ds = (
        dc.read_storage(src_uri, session=session)
        .map(f1=file_info)
        .map(f2=file_info)
        .group_by(
            cnt=func.count(),
            sum=func.sum("file.size"),
            partition_by=("f1.name.name", "f2.path"),
        )
        .save("my-ds")
    )

    fp_file_info_name = compute_model_fingerprint(FileInfo, {"name": {"name": None}})
    fp_file_info_path = compute_model_fingerprint(FileInfo, {"path": None})
    fp_file_name = compute_model_fingerprint(FileName, {"name": None})

    fi_name_base = f"FileInfoPartial_{fp_file_info_name[:10]}"
    fi_name_full = f"{fi_name_base}@v1"
    fi_path_base = f"FileInfoPartial_{fp_file_info_path[:10]}"
    fi_path_full = f"{fi_path_base}@v1"
    fname_base = f"FileNamePartial_{fp_file_name[:10]}"
    fname_full = f"{fname_base}@v1"

    assert ds.signals_schema.serialize() == {
        "_custom_types": {
            fname_full: {
                "bases": [
                    (fname_base, "datachain.lib.signal_schema", fname_full),
                    ("DataModel", "datachain.lib.data_model", "DataModel@v1"),
                    ("BaseModel", "pydantic.main", None),
                    ("object", "builtins", None),
                ],
                "fields": {"name": "str"},
                "hidden_fields": [],
                "name": fname_full,
                "schema_version": 2,
                "partial_fingerprint": fp_file_name,
            },
            fi_name_full: {
                "bases": [
                    (fi_name_base, "datachain.lib.signal_schema", fi_name_full),
                    ("DataModel", "datachain.lib.data_model", "DataModel@v1"),
                    ("BaseModel", "pydantic.main", None),
                    ("object", "builtins", None),
                ],
                "fields": {"name": fname_full},
                "hidden_fields": [],
                "name": fi_name_full,
                "schema_version": 2,
                "partial_fingerprint": fp_file_info_name,
            },
            fi_path_full: {
                "bases": [
                    (fi_path_base, "datachain.lib.signal_schema", fi_path_full),
                    ("DataModel", "datachain.lib.data_model", "DataModel@v1"),
                    ("BaseModel", "pydantic.main", None),
                    ("object", "builtins", None),
                ],
                "fields": {"path": "str"},
                "hidden_fields": [],
                "name": fi_path_full,
                "schema_version": 2,
                "partial_fingerprint": fp_file_info_path,
            },
        },
        "f1": fi_name_full,
        "f2": fi_path_full,
        "cnt": "int",
        "sum": "int",
    }
    assert sorted_dicts(ds.to_records(), "f1__name__name", "f2__path") == sorted_dicts(
        [
            {"f1__name__name": "cat1", "f2__path": "cats", "cnt": 1, "sum": 4},
            {"f1__name__name": "cat2", "f2__path": "cats", "cnt": 1, "sum": 4},
            {"f1__name__name": "description", "f2__path": "", "cnt": 1, "sum": 13},
            {"f1__name__name": "dog1", "f2__path": "dogs", "cnt": 1, "sum": 4},
            {"f1__name__name": "dog2", "f2__path": "dogs", "cnt": 1, "sum": 3},
            {"f1__name__name": "dog3", "f2__path": "dogs", "cnt": 1, "sum": 4},
            {"f1__name__name": "others/dog4", "f2__path": "dogs", "cnt": 1, "sum": 4},
        ],
        "f1__name__name",
        "f2__path",
    )


def test_group_by_known_signals(cloud_test_catalog):
    from datachain import func
    from datachain.model import BBox

    session = cloud_test_catalog.session
    src_uri = cloud_test_catalog.src_uri

    def process(file: File) -> BBox:
        return BBox(title=file.path.split("/")[0], coords=[10, 20, 80, 90])

    ds = (
        dc.read_storage(src_uri, session=session)
        .map(box=process)
        .group_by(
            cnt=func.count(),
            value=func.any_value("box.coords"),
            partition_by="box.title",
        )
        .save("my-ds")
    )

    fp_bbox_title = compute_model_fingerprint(BBox, {"title": None})
    bbox_base = f"BBoxPartial_{fp_bbox_title[:10]}"
    bbox_full = f"{bbox_base}@v1"

    assert ds.signals_schema.serialize() == {
        "_custom_types": {
            bbox_full: {
                "bases": [
                    (bbox_base, "datachain.lib.signal_schema", bbox_full),
                    ("DataModel", "datachain.lib.data_model", "DataModel@v1"),
                    ("BaseModel", "pydantic.main", None),
                    ("object", "builtins", None),
                ],
                "fields": {"title": "str"},
                "hidden_fields": [],
                "name": bbox_full,
                "schema_version": 2,
                "partial_fingerprint": fp_bbox_title,
            }
        },
        "box": bbox_full,
        "cnt": "int",
        "value": "list[int]",
    }
    assert sorted_dicts(ds.to_records(), "box__title") == sorted_dicts(
        [
            {"box__title": "cats", "cnt": 2, "value": [10, 20, 80, 90]},
            {"box__title": "description", "cnt": 1, "value": [10, 20, 80, 90]},
            {"box__title": "dogs", "cnt": 4, "value": [10, 20, 80, 90]},
        ],
        "box__title",
    )


def test_group_by_func(cloud_test_catalog):
    from datachain import func

    session = cloud_test_catalog.session
    src_uri = cloud_test_catalog.src_uri

    ds = (
        dc.read_storage(src_uri, session=session)
        .group_by(
            cnt=func.count(),
            sum=func.sum("file.size"),
            partition_by=func.path.parent("file.path").label("file_dir"),
        )
        .save("my-ds")
    )

    assert ds.signals_schema.serialize() == {
        "file_dir": "str",
        "cnt": "int",
        "sum": "int",
    }
    assert sorted_dicts(ds.to_records(), "file_dir") == sorted_dicts(
        [
            {"file_dir": "", "cnt": 1, "sum": 13},
            {"file_dir": "cats", "cnt": 2, "sum": 8},
            {"file_dir": "dogs", "cnt": 3, "sum": 11},
            {"file_dir": "dogs/others", "cnt": 1, "sum": 4},
        ],
        "file_dir",
    )


def test_window_signals(cloud_test_catalog):
    from datachain import func

    session = cloud_test_catalog.session
    src_uri = cloud_test_catalog.src_uri

    class FileInfo(DataModel):
        path: str = ""
        name: str = ""

    def file_info(file: File) -> FileInfo:
        full_path = file.source.rstrip("/") + "/" + file.path
        rel_path = posixpath.relpath(full_path, src_uri)
        path_parts = rel_path.split("/", 1)
        return FileInfo(
            path=path_parts[0] if len(path_parts) > 1 else "",
            name=path_parts[1] if len(path_parts) > 1 else path_parts[0],
        )

    window = func.window(
        partition_by="file_info.path", order_by="file_info.name", desc=True
    )

    ds = (
        dc.read_storage(src_uri, session=session)
        .map(file_info, params=["file"], output={"file_info": FileInfo})
        .mutate(row_number=func.row_number().over(window))
        .save("my-ds")
    )

    results = {}
    for r in ds.to_records():
        filename = (
            r["file_info__path"] + "/" + r["file_info__name"]
            if r["file_info__path"]
            else r["file_info__name"]
        )
        results[filename] = r["row_number"]

    assert results == {
        "cats/cat2": 1,
        "cats/cat1": 2,
        "description": 1,
        "dogs/others/dog4": 1,
        "dogs/dog3": 2,
        "dogs/dog2": 3,
        "dogs/dog1": 4,
    }


def test_window_signals_random(cloud_test_catalog):
    from datachain import func

    session = cloud_test_catalog.session
    src_uri = cloud_test_catalog.src_uri

    class FileInfo(DataModel):
        path: str = ""
        name: str = ""

    def file_info(file: File) -> FileInfo:
        full_path = file.source.rstrip("/") + "/" + file.path
        rel_path = posixpath.relpath(full_path, src_uri)
        path_parts = rel_path.split("/", 1)
        return FileInfo(
            path=path_parts[0] if len(path_parts) > 1 else "",
            name=path_parts[1] if len(path_parts) > 1 else path_parts[0],
        )

    window = func.window(partition_by="file_info.path", order_by="sys.rand")

    ds = (
        dc.read_storage(src_uri, session=session)
        .map(file_info, params=["file"], output={"file_info": FileInfo})
        .mutate(row_number=func.row_number().over(window))
        .filter(dc.C("row_number") < 3)
        .select_except("row_number")
        .save("my-ds")
    )

    results: dict[str, list[str]] = {}
    for r in ds.to_records():
        results.setdefault(r["file_info__path"], []).append(r["file_info__name"])

    assert results[""] == ["description"]
    assert sorted(results["cats"]) == sorted(["cat1", "cat2"])

    assert len(results["dogs"]) == 2
    all_dogs = ["dog1", "dog2", "dog3", "others/dog4"]
    for dog in results["dogs"]:
        assert dog in all_dogs
        all_dogs.remove(dog)
    assert len(all_dogs) == 2


def test_select_except_top_level_preserves_nested_models(test_session):
    class Stats(DataModel):
        count: int
        mean: float

    class Metrics(DataModel):
        raw: Stats
        clean: Stats
        ratio: float

    metrics = [
        Metrics(
            raw=Stats(count=1, mean=0.1),
            clean=Stats(count=2, mean=0.2),
            ratio=1.0,
        ),
        Metrics(
            raw=Stats(count=3, mean=0.3),
            clean=Stats(count=4, mean=0.4),
            ratio=2.0,
        ),
    ]

    chain = dc.read_values(metrics=metrics, dropme=["a", "b"], session=test_session)

    # Excluding a top-level sibling column should not turn unrelated nested models
    # into Partial_* variants.
    selected = chain.select_except("dropme")

    assert set(selected.signals_schema.values) == {"metrics", "sys"}
    assert selected.signals_schema.values["metrics"] is Metrics


def test_select_except_nested_leaf_creates_partials(test_session):
    class Stats(DataModel):
        count: int
        mean: float

    class Metrics(DataModel):
        raw: Stats
        clean: Stats
        ratio: float

    metrics = [
        Metrics(
            raw=Stats(count=1, mean=0.1),
            clean=Stats(count=2, mean=0.2),
            ratio=1.0,
        ),
        Metrics(
            raw=Stats(count=3, mean=0.3),
            clean=Stats(count=4, mean=0.4),
            ratio=2.0,
        ),
    ]

    chain = dc.read_values(metrics=metrics, dropme=["a", "b"], session=test_session)

    # Excluding a nested leaf should create partial models for the affected parents.
    selected = chain.select_except("metrics.raw.mean", "dropme")

    assert set(selected.signals_schema.values) == {"metrics", "sys"}

    metrics_type = ModelStore.to_pydantic(selected.signals_schema.values["metrics"])
    assert metrics_type is not None
    assert metrics_type is not Metrics
    assert metrics_type.__name__.startswith("MetricsPartial")

    raw_type = ModelStore.to_pydantic(metrics_type.model_fields["raw"].annotation)
    assert raw_type is not None
    assert raw_type is not Stats
    assert raw_type.__name__.startswith("StatsPartial")

    # Sanity: the excluded field is really gone.
    assert "mean" not in raw_type.model_fields


def test_to_read_csv_remote(cloud_test_catalog_upload):
    ctc = cloud_test_catalog_upload
    path = f"{ctc.src_uri}/test.csv"

    df = pd.DataFrame(DF_DATA)
    dc_to = dc.read_pandas(df, session=ctc.session)
    dc_to.to_csv(path)

    dc_from = dc.read_csv(path, session=ctc.session)
    df1 = dc_from.select("first_name", "age", "city").to_pandas()
    assert df_equal(df1, df)


@pytest.mark.parametrize("chunk_size", (1000, 2))
@pytest.mark.parametrize("kwargs", ({}, {"compression": "gzip"}))
def test_to_read_parquet_remote(cloud_test_catalog_upload, chunk_size, kwargs):
    ctc = cloud_test_catalog_upload
    path = f"{ctc.src_uri}/test.parquet"

    df = pd.DataFrame(DF_DATA)
    dc_to = dc.read_pandas(df, session=ctc.session)
    f = dc_to.to_parquet(path, chunk_size=chunk_size, **kwargs)
    assert isinstance(f, File) and f.path == "test.parquet" and f.size > 0 and f.etag

    dc_from = dc.read_parquet(path, session=ctc.session)
    df1 = dc_from.select("first_name", "age", "city").to_pandas()

    assert df_equal(df1, df)


def test_to_read_parquet_partitioned_remote(cloud_test_catalog_upload):
    ctc = cloud_test_catalog_upload
    path = f"{ctc.src_uri}/parquets"

    df = pd.DataFrame(DF_DATA)
    dc_to = dc.read_pandas(df, session=ctc.session)
    files = dc_to.to_parquet(path, partition_cols=["first_name"], chunk_size=2)
    assert len(files) == len(set(df["first_name"]))
    assert all(isinstance(f, File) and f.size > 0 and f.etag for f in files)

    dc_from = dc.read_parquet(path, session=ctc.session)
    df1 = dc_from.select("first_name", "age", "city").to_pandas()
    df1 = df1.sort_values("first_name").reset_index(drop=True)
    assert df_equal(df1, df)


@pytest.mark.parametrize("fmt", ("parquet", "lance"))
def test_to_parquet_and_to_lance_mode_create_remote(
    cloud_test_catalog_upload, version_aware, fmt
):
    ctc = cloud_test_catalog_upload
    path = f"{ctc.src_uri}/created.{fmt}"
    chain = dc.read_values(x=[1, 2], session=ctc.session).order_by("x")
    export = getattr(chain, f"to_{fmt}")
    read = getattr(dc, f"read_{fmt}")

    kw = {"mode": "create", **({"table": False} if fmt == "lance" else {})}
    f = export(path, **kw)
    assert isinstance(f, File) and f.path == f"created.{fmt}" and f.size > 0 and f.etag
    if version_aware:
        assert f.version

    if not path.startswith("gs://"):  # fake-gcs-server skips resumable precondition
        other = dc.read_values(x=[99], session=ctc.session)
        with pytest.raises(FileExistsError):
            getattr(other, f"to_{fmt}")(path, **kw)
    assert sorted(read(path, session=ctc.session).to_values("x")) == [1, 2]


@pytest.fixture
def download_callbacks(monkeypatch):
    callbacks = []

    def download_callback(*args, **kwargs):
        callbacks.append(get_download_callback(*args, **kwargs))
        return callbacks[-1]

    monkeypatch.setattr(
        "datachain.query.dataset.get_download_callback", download_callback
    )
    return callbacks


@pytest.mark.filterwarnings("ignore:Sending a large body:ResourceWarning")
@pytest.mark.parametrize("cloud_type", ["s3", "gs", "azure"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
@pytest.mark.parametrize(
    "read",
    [
        lambda uri, session: dc.read_parquet(uri, session=session).select("c3"),
        lambda uri, session: (
            dc.read_storage(uri, session=session).parse_tabular().select("c3")
        ),
        lambda uri, session: (
            dc.read_storage(uri, session=session)
            .parse_tabular(format=ParquetFileFormat(), source=False)
            .select("c3")
        ),
    ],
    ids=[
        "read_parquet",
        "parse_tabular_without_format",
        "parquet_file_format",
    ],
)
def test_read_parquet_columns_fetch_only_those_columns(
    cloud_test_catalog_upload, fetched_bytes, download_callbacks, read
):
    ctc = cloud_test_catalog_upload
    rng = np.random.default_rng(0)
    table = pa.table({f"c{i}": rng.random(120_000) for i in range(10)})
    file = _put_parquet(ctc, "wide.parquet", table, row_group_size=10_000)
    chain = read(f"{ctc.src_uri}/wide.parquet", ctc.session)
    fetched_bytes[:] = [0, 0]

    values = chain.to_values("c3")

    assert sorted(values) == sorted(table["c3"].to_pylist())
    assert 0 < fetched_bytes[0] < file.size // 4
    assert sum(cb.value for cb in download_callbacks) > 0


@pytest.mark.filterwarnings("ignore:Sending a large body:ResourceWarning")
@pytest.mark.parametrize("cloud_type", ["s3", "gs", "azure"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
def test_read_parquet_filter_fetches_only_matching_row_groups(
    cloud_test_catalog_upload, fetched_bytes
):
    ctc = cloud_test_catalog_upload
    rng = np.random.default_rng(0)
    table = pa.table(
        {
            "id": np.arange(100_000),
            **{f"c{i}": rng.random(100_000) for i in range(10)},
        }
    )
    file = _put_parquet(ctc, "rg.parquet", table, row_group_size=10_000)
    chain = dc.read_parquet(
        f"{ctc.src_uri}/rg.parquet",
        settings={"prefetch": 0},
        session=ctc.session,
    )
    fetched_bytes[:] = [0, 0]

    rows = chain.filter(dc.C("id") >= 90_000).to_list("id", "c0", "c1")
    assert len(rows) == 10_000
    assert min(r[0] for r in rows) == 90_000
    assert 0 < fetched_bytes[0] < file.size // 4


@pytest.mark.filterwarnings("ignore:Sending a large body:ResourceWarning")
@pytest.mark.parametrize("cloud_type", ["s3", "gs", "azure"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
@pytest.mark.parametrize(
    "start_id,expected,small_bytes,max_requests",
    [
        (0, 50_000, SMALL_ROW_GROUP_BYTES, 4),
        (500, 49_500, SMALL_ROW_GROUP_BYTES, 4),
        (0, 50_000, 0, 60),
    ],
)
def test_read_parquet_filter_coalesces_reads_across_many_matching_row_groups(
    cloud_test_catalog_upload,
    fetched_bytes,
    monkeypatch,
    start_id,
    expected,
    small_bytes,
    max_requests,
):
    ctc = cloud_test_catalog_upload
    monkeypatch.setattr(arrow, "SMALL_ROW_GROUP_BYTES", small_bytes)
    rng = np.random.default_rng(0)
    table = pa.table(
        {
            "id": np.arange(50_000),
            **{f"c{i}": rng.random(50_000) for i in range(5)},
        }
    )
    _put_parquet(ctc, "many_rg.parquet", table, row_group_size=500)
    chain = dc.read_parquet(
        f"{ctc.src_uri}/many_rg.parquet",
        settings={"prefetch": 0},
        session=ctc.session,
    )
    fetched_bytes[:] = [0, 0]

    rows = chain.filter(dc.C("id") >= start_id).to_list()
    assert len(rows) == expected
    assert 0 < fetched_bytes[1] <= max_requests


class _Wide(DataModel):
    x: float
    a: float
    b: float
    c: float
    d: float
    e: float
    f: float
    g: float


def _put_wide(ctc, tmp_path, anno):
    rng = np.random.default_rng(0)
    rows = rng.random((10_000, 8))
    points = [_Wide(**dict(zip(_Wide.model_fields, r, strict=True))) for r in rows]
    local = tmp_path / "wide.parquet"
    dc.read_values(p=points, output={"p": anno}, session=ctc.session).to_parquet(local)
    uri = f"{ctc.src_uri}/wide.parquet"
    file = File.upload(local.read_bytes(), uri, ctc.catalog)
    return uri, file.size, points


class _WideX(DataModel):
    x: float


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
@pytest.mark.parametrize(
    "anno,output",
    [
        (_Wide, {"p": _WideX}),
        (_Wide | None, {"p": _WideX | None}),
    ],
)
def test_read_parquet_output_model_fetches_only_declared_fields_written_by_datachain(
    cloud_test_catalog_upload, fetched_bytes, tmp_path, anno, output
):
    ctc = cloud_test_catalog_upload
    uri, size, points = _put_wide(ctc, tmp_path, anno)
    chain = dc.read_parquet(
        uri,
        output=output,
        settings={"prefetch": 0},
        session=ctc.session,
    )
    fetched_bytes[:] = [0, 0]

    assert sorted(chain.to_values("p.x")) == sorted(p.x for p in points)
    assert 0 < fetched_bytes[0] < size // 2


def test_read_parquet_columns_over_http_without_ranges(
    http_server_without_ranges, download_callbacks, tmp_path, test_session
):
    table = pa.table({"value": [1, 2, 3], "other": [4, 5, 6]})
    pq.write_table(table, tmp_path / "x.parquet")
    uri = f"{http_server_without_ranges}/x.parquet"

    chain = dc.read_parquet(uri, session=test_session).select("value")

    assert sorted(chain.to_values("value")) == [1, 2, 3]
    assert sum(cb.value for cb in download_callbacks) > 0


def _put_csv(ctc, size, name="t.csv"):
    rows = "".join(f"{i},{i:0100}\n" for i in range(size // 100 + 1))
    data = f"a,pad\n{rows}".encode()
    return File.upload(data, f"{ctc.src_uri}/{name}", ctc.catalog)


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
@pytest.mark.parametrize(
    "size,prefetch,read_in_parts",
    [
        (1, 2, False),
        (PARTIAL_READ_PREFETCH_MAX_SIZE, 2, True),
        (1, 0, True),
    ],
    ids=["small", "over_the_limit", "small_without_prefetch"],
)
def test_read_csv_nrows_prefetch_only_files_up_to_the_limit(
    cloud_test_catalog_upload, fetched_bytes, size, prefetch, read_in_parts
):
    ctc = cloud_test_catalog_upload
    _put_csv(ctc, size)
    chain = dc.read_csv(
        f"{ctc.src_uri}/t.csv",
        nrows=1,
        settings={"prefetch": prefetch},
        session=ctc.session,
    )
    fetched_bytes[:] = [0, 0]

    assert chain.to_values("a") == [0]
    assert (fetched_bytes[0] > 0) is read_in_parts


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
def test_read_csv_nrows_prefetch_small_files_and_read_a_large_one_in_parts(
    cloud_test_catalog_upload, fetched_bytes
):
    ctc = cloud_test_catalog_upload
    for i in range(3):
        _put_csv(ctc, 1, f"parts/small{i}.csv")
    large = _put_csv(ctc, PARTIAL_READ_PREFETCH_MAX_SIZE, "parts/large.csv")
    chain = dc.read_csv(f"{ctc.src_uri}/parts/*.csv", nrows=1, session=ctc.session)
    fetched_bytes[:] = [0, 0]

    assert chain.to_values("a") == [0, 0, 0, 0]
    assert fetched_bytes[0] == large.size


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
def test_read_csv_nrows_read_files_of_unknown_size_in_parts(
    cloud_test_catalog_upload, fetched_bytes
):
    ctc = cloud_test_catalog_upload
    uploaded = _put_csv(ctc, 1)
    file = File(source=uploaded.source, path=uploaded.path)
    chain = dc.read_values(file=[file], session=ctc.session).parse_tabular(
        format="csv", nrows=1
    )
    fetched_bytes[:] = [0, 0]

    assert chain.to_values("a") == [0]
    assert fetched_bytes[0] > 0


def _put_json(ctc, name, size):
    rows = [{"a": i, "pad": f"{i:0100}"} for i in range(size // 100 + 1)]
    if name.endswith(".jsonl"):
        data = "".join(json.dumps(row) + "\n" for row in rows)
    else:
        data = json.dumps(rows)
    return File.upload(data.encode(), f"{ctc.src_uri}/{name}", ctc.catalog)


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
@pytest.mark.parametrize(
    "name,size,read_in_parts",
    [
        ("t.jsonl", 1, False),
        ("t.jsonl", PARTIAL_READ_PREFETCH_MAX_SIZE, True),
        ("t.json", PARTIAL_READ_PREFETCH_MAX_SIZE, False),
    ],
    ids=["jsonl_small", "jsonl_over_the_limit", "json_over_the_limit"],
)
def test_read_json_nrows_prefetch_json_and_jsonl_up_to_the_limit(
    cloud_test_catalog_upload, fetched_bytes, name, size, read_in_parts
):
    ctc = cloud_test_catalog_upload
    _put_json(ctc, name, size)
    format = name.rsplit(".", 1)[1]
    chain = dc.read_json(
        f"{ctc.src_uri}/{name}",
        format=format,
        nrows=1,
        session=ctc.session,
    )
    fetched_bytes[:] = [0, 0]

    assert chain.to_values(f"{format}.a") == [0]
    assert (fetched_bytes[0] > 0) is read_in_parts


def _put_parquet(ctc, name, table, **kwargs):
    buffer = pa.BufferOutputStream()
    pq.write_table(table, buffer, **kwargs)
    data = buffer.getvalue().to_pybytes()
    return File.upload(data, f"{ctc.src_uri}/{name}", ctc.catalog)


def _read_recorded(ctc, file):
    # Without prefetch, small files are read in parts too.
    chain = dc.read_values(file=[file], session=ctc.session).settings(prefetch=0)
    return chain.parse_tabular(format="parquet").select("value")


@pytest.mark.parametrize("cloud_type", ["s3", "gs", "azure"], indirect=True)
@pytest.mark.parametrize("version_aware", [True], indirect=True)
def test_read_parquet_columns_read_the_recorded_version(cloud_test_catalog_upload):
    ctc = cloud_test_catalog_upload
    old = _put_parquet(ctc, "v.parquet", pa.table({"value": [1]}))
    _put_parquet(ctc, "v.parquet", pa.table({"value": [2, 2, 2]}))

    assert _read_recorded(ctc, old).to_values("value") == [1]


@pytest.mark.parametrize("cloud_type", ["s3", "gs", "azure"], indirect=True)
@pytest.mark.parametrize("version_aware", [True], indirect=True)
def test_read_parquet_columns_read_a_recorded_version_deleted_since(
    cloud_test_catalog_upload,
):
    ctc = cloud_test_catalog_upload
    old = _put_parquet(ctc, "d.parquet", pa.table({"value": [1]}))
    chain = _read_recorded(ctc, old)
    ctc.src.fs.rm(str(ctc.src / "d.parquet"))
    ctc.catalog.get_client(ctc.src_uri).fs.invalidate_cache()

    assert chain.to_values("value") == [1]


@pytest.mark.parametrize("cloud_type", ["s3", "gs", "azure"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
def test_read_parquet_columns_reject_a_changed_file(cloud_test_catalog_upload):
    ctc = cloud_test_catalog_upload
    old = _put_parquet(ctc, "c.parquet", pa.table({"value": [1]}))
    _put_parquet(ctc, "c.parquet", pa.table({"value": [2, 2, 2]}))

    with pytest.raises(FileNotFoundError):
        _read_recorded(ctc, old).to_values("value")


@pytest.mark.parametrize("cloud_type", ["file"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
def test_read_parquet_columns_reject_a_changed_local_file(cloud_test_catalog_upload):
    ctc = cloud_test_catalog_upload
    old = _put_parquet(ctc, "c.parquet", pa.table({"value": [1]}))
    _put_parquet(ctc, "c.parquet", pa.table({"value": [2, 2, 2]}))
    path = str(ctc.src / "c.parquet")
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 5 * 10**9))

    with pytest.raises(FileNotFoundError):
        _read_recorded(ctc, old).to_values("value")


@pytest.mark.parametrize("cloud_type", ["s3", "gs"], indirect=True)
@pytest.mark.parametrize("version_aware", [True], indirect=True)
def test_read_parquet_columns_pinned_version_ignores_stale_etag(
    cloud_test_catalog_upload,
):
    ctc = cloud_test_catalog_upload
    old = _put_parquet(ctc, "p.parquet", pa.table({"value": [1]}))
    _put_parquet(ctc, "p.parquet", pa.table({"value": [2, 2, 2]}))
    stale = old.model_copy(update={"etag": "stale-etag"})

    assert _read_recorded(ctc, stale).to_values("value") == [1]


@pytest.mark.parametrize("cloud_type", ["s3", "gs", "azure"], indirect=True)
@pytest.mark.parametrize("version_aware", [True], indirect=True)
@pytest.mark.parametrize(
    "format,first,second",
    [
        ("csv", b"old\n1\n", b"new\n2\n"),
        ("json", b'{"old": 1}\n', b'{"new": 2}\n'),
    ],
    ids=["csv", "json"],
)
def test_parse_tabular_nrows_reads_the_recorded_version(
    cloud_test_catalog_upload, format, first, second
):
    ctc = cloud_test_catalog_upload
    old = File.upload(first, f"{ctc.src_uri}/v.{format}", ctc.catalog)
    File.upload(second, f"{ctc.src_uri}/v.{format}", ctc.catalog)

    chain = dc.read_values(file=[old], session=ctc.session).parse_tabular(
        format=format, nrows=1
    )

    assert chain.to_values("old") == [1]


@pytest.mark.parametrize("cloud_type", ["s3", "gs", "azure"], indirect=True)
@pytest.mark.parametrize("version_aware", [True], indirect=True)
def test_parse_tabular_source_row_reads_the_recorded_version(
    cloud_test_catalog_upload,
):
    ctc = cloud_test_catalog_upload
    old = File.upload(b"old\n1\n", f"{ctc.src_uri}/r.csv", ctc.catalog)
    chain = dc.read_values(file=[old], session=ctc.session).parse_tabular(
        format="csv", nrows=1
    )
    (row,) = chain.to_values("source")
    File.upload(b"new\n2\n", f"{ctc.src_uri}/r.csv", ctc.catalog)

    assert row.read() == {"old": 1}


# These deprecation warnings occur in the datamodel-code-generator package.
@pytest.mark.filterwarnings("ignore::pydantic.warnings.PydanticDeprecatedSince20")
def test_to_read_json(tmp_dir, test_session):
    df = pd.DataFrame(DF_DATA)
    dc_to = dc.read_pandas(df, session=test_session)
    path = tmp_dir / "test.json"
    dc_to.order_by("first_name", "age").to_json(path)

    with open(path) as f:
        values = json.load(f)
    assert values == [
        {"first_name": n, "age": a, "city": c}
        for n, a, c in zip(
            DF_DATA["first_name"], DF_DATA["age"], DF_DATA["city"], strict=False
        )
    ]

    dc_from = dc.read_json(path.as_uri(), session=test_session)
    df1 = dc_from.select("json.first_name", "json.age", "json.city").to_pandas()
    df1 = df1["json"]
    assert df_equal(df1, df)


# These deprecation warnings occur in the datamodel-code-generator package.
@pytest.mark.filterwarnings("ignore::pydantic.warnings.PydanticDeprecatedSince20")
def test_read_json_jmespath(tmp_dir, test_session):
    df = pd.DataFrame(DF_DATA)
    values = [
        {"first_name": n, "age": a, "city": c}
        for n, a, c in zip(
            DF_DATA["first_name"], DF_DATA["age"], DF_DATA["city"], strict=False
        )
    ]
    path = tmp_dir / "test.json"
    with open(path, "w") as f:
        json.dump({"author": "Test User", "version": 5, "values": values}, f)

    dc_from = dc.read_json(path, jmespath="values", session=test_session)
    df1 = dc_from.select("values.first_name", "values.age", "values.city").to_pandas()
    df1 = df1["values"]
    assert df_equal(df1, df)


# These deprecation warnings occur in the datamodel-code-generator package.
@pytest.mark.filterwarnings("ignore::pydantic.warnings.PydanticDeprecatedSince20")
def test_to_read_json_remote(cloud_test_catalog_upload):
    ctc = cloud_test_catalog_upload
    path = f"{ctc.src_uri}/test.json"

    df = pd.DataFrame(DF_DATA)
    dc_to = dc.read_pandas(df, session=ctc.session)
    dc_to.to_json(path)

    dc_from = dc.read_json(path, session=ctc.session)
    df1 = dc_from.select("json.first_name", "json.age", "json.city").to_pandas()
    df1 = df1["json"]
    assert df_equal(df1, df)


# These deprecation warnings occur in the datamodel-code-generator package.
@pytest.mark.filterwarnings("ignore::pydantic.warnings.PydanticDeprecatedSince20")
def test_to_read_jsonl_remote(cloud_test_catalog_upload):
    ctc = cloud_test_catalog_upload
    path = f"{ctc.src_uri}/test.jsonl"

    df = pd.DataFrame(DF_DATA)
    dc_to = dc.read_pandas(df, session=ctc.session)
    dc_to.to_jsonl(path)

    dc_from = dc.read_json(path, format="jsonl", session=ctc.session)
    df1 = dc_from.select("jsonl.first_name", "jsonl.age", "jsonl.city").to_pandas()
    df1 = df1["jsonl"]
    assert df_equal(df1, df)


@pytest.mark.filterwarnings("ignore::pydantic.warnings.PydanticDeprecatedSince20")
@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
def test_read_json_with_client_config_reads_its_schema_with_that_config(
    cloud_test_catalog_upload,
):
    ctc = cloud_test_catalog_upload
    path = f"{ctc.src_uri}/test.json"
    dc.read_values(first_name=["Alice"], session=ctc.session).to_json(path)
    unreachable = ctc.catalog.copy()
    unreachable.client_config = _UNREACHABLE

    with dc.Session("unreachable", catalog=unreachable):
        chain = dc.read_json(path, client_config=ctc.client_config)
        assert chain.to_values("json.first_name") == ["Alice"]


def test_read_pandas_multiindex(test_session):
    # Create a DataFrame with MultiIndex columns
    header = pd.MultiIndex.from_tuples(
        [("A", "cat"), ("B", "dog"), ("B", "cat"), ("A", "dog")]
    )
    data = [[1, 2, 3, 4], [5, 6, 7, 8]]
    df = pd.DataFrame(data, columns=header)

    # Read the DataFrame into a DataChain
    chain = dc.read_pandas(df, session=test_session)

    # Check the resulting column names and data
    expected_columns = ["a_cat", "b_dog", "b_cat", "a_dog"]
    assert set(chain.schema.keys()) == set(expected_columns)

    expected_data = [
        {"a_cat": 1, "b_dog": 2, "b_cat": 3, "a_dog": 4},
        {"a_cat": 5, "b_dog": 6, "b_cat": 7, "a_dog": 8},
    ]
    assert sorted_dicts(chain.to_records(), *expected_columns) == sorted_dicts(
        expected_data, *expected_columns
    )


def test_datachain_functional_after_exceptions(test_session):
    def func(key: str) -> str:
        raise Exception("Test Error!")

    keys = ["a", "b", "c"]
    values = [3, 1, 2]
    chain = dc.read_values(key=keys, val=values, session=test_session)
    # Running a few times, since sessions closing and cleaning up
    # DB connections on errors. We need to make sure that it reconnects
    # if needed.
    for _ in range(4):
        with pytest.raises(Exception, match="Test Error!"):
            chain.map(res=func).exec()


@pytest.mark.parametrize("parallel", [1, 2])
def test_agg(catalog_tmpfile, parallel):
    from datachain import func

    session = catalog_tmpfile.session

    def process(files: list[str]) -> Iterator[tuple[str, int]]:
        yield str(PurePosixPath(files[0]).parent), len(files)

    ds = (
        dc.read_values(
            filename=(
                "cats/cat1",
                "cats/cat2",
                "dogs/dog1",
                "dogs/dog2",
                "dogs/dog3",
                "dogs/others/dog4",
            ),
            session=session,
        )
        .settings(parallel=parallel)
        .agg(
            process,
            params=["filename"],
            output={"parent": str, "count": int},
            partition_by=func.path.parent("filename"),
        )
        .save("my-ds")
    )

    assert sorted_dicts(ds.to_records(), "parent") == sorted_dicts(
        [
            {"parent": "cats", "count": 2},
            {"parent": "dogs", "count": 3},
            {"parent": "dogs/others", "count": 1},
        ],
        "parent",
    )


@pytest.mark.parametrize("parallel", [1, 2])
@pytest.mark.parametrize(
    "offset,limit,files",
    [
        (None, 1000, [f"file{i:02d}" for i in range(100)]),
        (None, 3, ["file00", "file01", "file02"]),
        (0, 3, ["file00", "file01", "file02"]),
        (97, 1000, ["file97", "file98", "file99"]),
        (1, 2, ["file01", "file02"]),
        (50, 3, ["file50", "file51", "file52"]),
        (None, 0, []),
        (50, 0, []),
    ],
)
def test_agg_offset_limit(catalog_tmpfile, parallel, offset, limit, files):
    def process(filename: list[str]) -> Iterator[tuple[str, int]]:
        yield filename[0], len(filename)

    ds = dc.read_values(
        filename=[f"file{i:02d}" for i in range(100)],
        value=list(range(100)),
        session=catalog_tmpfile.session,
    )
    # Read values in general doesn't guarantee order, so we need to order first
    ds = ds.order_by("filename")
    if offset is not None:
        ds = ds.offset(offset)
    if limit is not None:
        ds = ds.limit(limit)

    limited_filenames = ds.to_values("filename")
    assert set(limited_filenames) == set(files)

    ds = (
        ds.settings(parallel=parallel)
        .agg(
            process,
            output={"filename": str, "count": int},
            partition_by="filename",
        )
        .save("my-ds")
    )

    records = list(ds.to_records())
    assert len(records) == len(files)
    assert all(row["count"] == 1 for row in records)
    assert sorted(row["filename"] for row in records) == sorted(files)


@pytest.mark.parametrize("parallel", [1, 2])
@pytest.mark.parametrize("sample", [0, 1, 3, 10, 50, 100])
def test_agg_sample(catalog_tmpfile, parallel, sample):
    def process(filename: list[str]) -> Iterator[tuple[str, int]]:
        yield filename[0], len(filename)

    ds = (
        dc.read_values(
            filename=[f"file{i:02d}" for i in range(100)],
            session=catalog_tmpfile.session,
        )
        .sample(sample)
        .settings(parallel=parallel)
        .agg(
            process,
            output={"filename": str, "count": int},
            partition_by="filename",
        )
        .save("my-ds")
    )

    records = list(ds.to_records())
    assert len(records) == sample
    assert all(row["count"] == 1 for row in records)


def test_sample_chunk(catalog_tmpfile):
    ds = dc.read_values(
        id=list(range(100)),
        grp=[f"g{i // 4:02d}" for i in range(100)],
        session=catalog_tmpfile.session,
    ).save("sample-chunk-func-ds")

    for _ in range(25):
        c0 = ds.sample(4).chunk(0, 2).to_values("id")
        c1 = ds.sample(4).chunk(1, 2).to_values("id")
        assert [len(c0), len(c1)] == [2, 2]
        assert set(c0).isdisjoint(set(c1))
        assert len(set(c0) | set(c1)) == 4

    u0 = ds.order_by("id").limit(20).sample(5).chunk(0, 2).to_values("id")
    u1 = ds.order_by("id").limit(20).sample(5).chunk(1, 2).to_values("id")
    assert [len(u0), len(u1)] == [3, 2]
    assert set(u0).isdisjoint(set(u1))
    assert all(i < 20 for i in u0 + u1)

    base20 = set(ds.sample(20, seed=42).to_values("id"))
    k0 = ds.sample(20, seed=42).sample(4).chunk(0, 2).to_values("id")
    k1 = ds.sample(20, seed=42).sample(4).chunk(1, 2).to_values("id")
    assert [len(k0), len(k1)] == [2, 2]
    assert set(k0).isdisjoint(set(k1))
    assert set(k0 + k1).issubset(base20)

    expected_s = set(ds.sample(4, seed=42).to_values("id"))
    s0 = ds.sample(4, seed=42).chunk(0, 2).to_values("id")
    s1 = ds.sample(4, seed=42).chunk(1, 2).to_values("id")
    assert [len(s0), len(s1)] == [2, 2]
    assert set(s0).isdisjoint(set(s1))
    assert set(s0) | set(s1) == expected_s

    expected_g = set(ds.sample(4, by="grp", seed=42).to_values("id"))
    g0 = ds.sample(4, by="grp", seed=42, prob_col="p").chunk(0, 2).to_records()
    g1 = ds.sample(4, by="grp", seed=42, prob_col="p").chunk(1, 2).to_records()
    assert {r["grp"] for r in g0}.isdisjoint({r["grp"] for r in g1})
    assert {r["id"] for r in g0 + g1} == expected_g
    assert all(r["p"] == pytest.approx(4 / 25) for r in g0 + g1)

    expected_lim = set(ds.order_by("id").limit(20).sample(5, seed=42).to_values("id"))
    l0 = ds.order_by("id").limit(20).sample(5, seed=42).chunk(0, 2).to_values("id")
    l1 = ds.order_by("id").limit(20).sample(5, seed=42).chunk(1, 2).to_values("id")
    assert [len(l0), len(l1)] == [3, 2]
    assert set(l0).isdisjoint(set(l1))
    assert set(l0) | set(l1) == expected_lim
    assert all(i < 20 for i in expected_lim)


def test_filter_products_by_original_code_after_renaming(test_session):
    products = dc.read_values(
        prefix=["UK", "JP"], code=["101", "102"], session=test_session
    ).save("products")
    catalog = products.select(region=dc.C.prefix, sku=dc.C.code)
    match = catalog.filter(dc.C.prefix + dc.C.code == "UK101")
    assert match.to_list("region", "sku") == [("UK", "101")]
