import copy
import errno
import os
import shutil
from importlib import import_module
from pathlib import Path

import pytest

import datachain as dc
from datachain.catalog import Catalog
from datachain.client.local import FileClient
from datachain.client.s3 import ClientS3
from datachain.data_storage import JobQueryType, JobStatus
from datachain.data_storage.duckdb import DuckDBWarehouse
from datachain.data_storage.sqlite import SQLiteMetastore
from datachain.dataset import DatasetStatus
from datachain.error import (
    ConcurrentDatasetModificationError,
    DataChainError,
    DatasetNotFoundError,
)
from datachain.fs.utils import path_to_fsspec_uri
from datachain.lib import arrow_write
from datachain.lib.dc import C
from datachain.lib.file import File
from datachain.lib.utils import DataChainParamsError
from datachain.query.dataset import DatasetQuery
from datachain.query.session import Session
from tests.utils import skip_if_not_sqlite

rv, rd = dc.read_values, dc.read_dataset


@skip_if_not_sqlite
@pytest.mark.parametrize("fmt", ["parquet", "lance", "csv"])
def test_save_to_compositions_ordering_lineage_and_delta(
    tmp_dir, test_session, monkeypatch, fmt
):
    cat, w_opts = test_session.catalog, {"delimiter": ";"} if fmt == "csv" else {}
    ord_src = rv(a=[2, 1, 1, 2], b=[10, 20, 30, 40], session=test_session)
    chained = (
        ord_src.order_by("a")
        .order_by("b", descending=True)
        .save(f"ord_chain_{fmt}", to=tmp_dir / f"ord_chain.{fmt}")
    )
    got_c = chained.settings(sys=True).order_by("sys.id").to_list("sys.id", "a", "b")
    assert got_c == [(1, 1, 30), (2, 1, 20), (3, 2, 40), (4, 2, 10)]
    dropped = (
        ord_src.select("a")
        .order_by(C("b").desc())
        .save(f"ord_drop_{fmt}", to=tmp_dir / f"ord_drop.{fmt}")
    )
    got_d = dropped.settings(sys=True).order_by("sys.id").to_list("sys.id", "a")
    assert got_d == [(1, 2), (2, 1), (3, 1), (4, 2)]

    base_src = rv(x=[1, 2, 3], session=test_session).save(
        f"base_src_{fmt}", to=tmp_dir / f"base_src.{fmt}"
    )
    derived = (
        base_src.filter(C("x") >= 2)
        .persist()
        .save(f"derived_{fmt}", to=tmp_dir / f"derived.{fmt}")
    )
    assert sorted(derived.to_values("x")) == [2, 3]
    deps = cat.get_dataset_dependencies(f"derived_{fmt}", "1.0.0")
    assert [d.name for d in deps if d is not None] == [f"base_src_{fmt}"]

    rv(id=[1, 2], val=["a", "b"], session=test_session).save(
        f"dsrc_{fmt}", version="1.0.0", to=tmp_dir / f"dsrc_v1.{fmt}"
    )
    seen: list[int] = []

    def make_delta():
        ds = rd(
            f"dsrc_{fmt}",
            delta=True,
            delta_on="id",
            delta_compare="val",
            session=test_session,
        )
        return ds.setup(tag=lambda: "ok").map(
            res=lambda id, val: seen.append(id) or f"{val}:{id}", output=str
        )

    out_v1 = tmp_dir / f"dout_v1.{fmt}"
    saved1 = make_delta().save(f"dout_{fmt}", to=out_v1, chunk_size=1, **w_opts)
    assert (saved1.version, sorted(seen)) == ("1.0.0", [1, 2])
    assert sorted(saved1.to_list("id", "res")) == [(1, "a:1"), (2, "b:2")]
    seen.clear()
    with monkeypatch.context() as mp:
        mp.setenv("DATACHAIN_IGNORE_CHECKPOINTS", "1")
        saved_noop = make_delta().save(
            f"dout_{fmt}", to=out_v1, chunk_size=1, query_script="q", **w_opts
        )
    assert (saved_noop.version, seen) == ("1.0.0", [])
    with pytest.raises(DataChainParamsError, match="delimiter"):
        make_delta().save(f"dout_{fmt}", to=out_v1, delimiter="::")
    with pytest.raises(
        DataChainParamsError, match="chunk_size must be a positive integer"
    ):
        make_delta().save(f"dout_{fmt}", to=out_v1, chunk_size=0)
    assert "tag" in saved_noop._setup
    rv(id=[1, 2, 3], val=["a", "b2", "c"], session=test_session).save(
        f"dsrc_{fmt}", version="2.0.0", to=tmp_dir / f"dsrc_v2.{fmt}"
    )
    out_v2 = tmp_dir / f"dout_v2.{fmt}"
    saved2 = make_delta().save(f"dout_{fmt}", to=out_v2, chunk_size=1, **w_opts)
    assert (saved2.version, sorted(seen), out_v2.exists()) == ("1.0.1", [2, 3], True)
    assert sorted(saved2.to_list("id", "res")) == [(1, "a:1"), (2, "b2:2"), (3, "c:3")]
    with pytest.raises(TypeError, match="unexpected keyword argument 'header'"):
        make_delta().save(f"dout_{fmt}", to=out_v2, header=False)
    with pytest.raises(TypeError, match="unexpected keyword argument 'delimiter'"):
        make_delta().save(f"dout_{fmt}", delimiter=";")


@skip_if_not_sqlite
@pytest.mark.parametrize(
    "first,second,fmt",
    [
        (Path("runs"), Path("runs/"), "parquet"),
        (Path("runs/2026.12"), Path("runs/2026.12"), "parquet"),
        (".hidden", ".hidden/", "parquet"),
        ("foo.", "foo./", "parquet"),
        ("runs/v1.0", "runs/v1.0/", "parquet"),
        ("runs", "runs/", "parquet"),
        ("runs/", "runs", "parquet"),
        ("runs/", "runs", "csv"),
        ("runs", "runs/", "tsv"),
    ],
)
def test_save_to_directory_writes_one_file_per_version(
    tmp_dir, test_session, first, second, fmt
):
    directory = tmp_dir / first
    kw = {} if fmt == "parquet" and first != "runs/" else {"format": fmt}
    rows = {"1.0.0": [0, 10], "1.0.1": [1, 11], "2.0.0": [7]}
    for to, (ver, x) in zip((first, second, directory), rows.items(), strict=True):
        saved = rv(x=x, session=test_session).save(
            "cats", to=to, version=ver if ver == "2.0.0" else None, **kw
        )
        assert saved.version == ver
    assert sorted(p.name for p in directory.iterdir()) == [f"{v}.{fmt}" for v in rows]
    dataset = test_session.catalog.get_dataset("cats", versions=None)
    for ver, x in rows.items():
        got = rd("cats", version=ver, session=test_session).to_values("x")
        storage = dataset.get_version(ver).storage
        assert (sorted(got), storage["format"], storage["files"][0]["uri"]) == (
            x,
            fmt,
            path_to_fsspec_uri(str(directory / f"{ver}.{fmt}")),
        )


@skip_if_not_sqlite
@pytest.mark.parametrize(
    "first,second,fmt",
    [
        ("cats.lance/", "cats.lance", None),
        ("cats.lance", "cats.lance/", None),
        (Path("data/emb"), Path("data/emb"), "lance"),
        ("data/emb/", "data/emb", "lance"),
    ],
)
def test_save_to_lance_commits_one_table_version_per_save(
    tmp_dir, test_session, first, second, fmt
):
    for to, x in ((first, 1), (second, 2)):
        rv(x=[x], session=test_session).save("cats", to=to, format=fmt)
    path = tmp_dir / first
    assert not list(path.rglob("*.parquet"))
    for ver, x in (("1.0.0", 1), ("1.0.1", 2)):
        got = rd("cats", version=ver, session=test_session)
        table = got.dataset.get_version(ver).storage["table"]
        assert (table["uri"], table["version"], got.to_values("x")) == (
            path_to_fsspec_uri(str(path)),
            x,
            [x],
        )


@skip_if_not_sqlite
@pytest.mark.parametrize(
    "to,taken,hint",
    [
        ("cats", "cats/1.0.0.parquet", "version="),
        (Path("runs/archive.parquet"), "runs/archive.parquet", 'to="runs"'),
        ("cats.PQ", "cats.PQ", 'to="runs"'),
        ("cats.csv", "cats.csv", 'to="runs"'),
        ("cats.tsv", "cats.tsv", 'to="runs"'),
        ("cats.lance", "cats.lance", "own dataset"),
    ],
)
def test_save_to_occupied_destination_raises_with_hint_and_keeps_it(
    tmp_dir, test_session, to, taken, hint
):
    cat, s, taken = test_session.catalog, test_session, tmp_dir / taken
    rv(x=[10, 20], session=s).save("owner", to=to, description="old", attrs=["old"])
    snap = lambda: {  # noqa: E731
        f: f.read_bytes() for f in (taken, *taken.rglob("*")) if f.is_file()
    }
    before, new = snap(), rv(x=[99], session=s)
    with pytest.raises(FileExistsError, match=hint) as e:
        new.save("other", to=to, description="new", attrs=["new"])
    assert (e.value.errno, e.value.filename) == (
        errno.EEXIST,
        path_to_fsspec_uri(str(taken)),
    )
    with pytest.raises(DatasetNotFoundError):
        cat.get_dataset("other", versions=None, include_incomplete=True)
    assert snap() == before

    versions = ["1.0.0", "1.0.1"]
    if taken == tmp_dir / to and taken.is_file():
        versions.pop()
        with pytest.raises(FileExistsError, match=hint):
            new.save("owner", to=to, description="new", attrs=["new"])
        assert snap() == before
    else:
        assert new.save("owner", to=to).to_values("x") == [99]
    ds = cat.get_dataset("owner", versions=None, include_incomplete=True)
    assert ([v.version for v in ds.versions], ds.description, ds.attrs) == (
        versions,
        "old",
        ["old"],
    )
    assert sorted(rd("owner", version="1.0.0", session=s).to_values("x")) == [10, 20]
    if taken != tmp_dir / to:
        assert new.save("other", to=to, version="2.0.0").to_values("x") == [99]


def _inject_lance_race(monkeypatch, after_verify: bool, action):
    if not after_verify:
        action()
        return
    orig_open = arrow_write.open_lance_dataset

    def wrapped(*args, **kwargs):
        res = orig_open(*args, **kwargs)
        action()
        return res

    monkeypatch.setattr(arrow_write, "open_lance_dataset", wrapped)


def _create_orphan_lance_head(lance, s, monkeypatch, tbl, prior_complete: bool):
    if prior_complete:
        rv(x=[1], session=s).save("cats", to=tbl)
        assert lance.dataset(str(tbl)).version == 1

    def boom(*args, **kwargs):
        raise RuntimeError("finalization failed")

    with monkeypatch.context() as m:
        m.setattr("datachain.lib.external.complete_external_dataset", boom)
        with pytest.raises(DataChainError, match="Failed to finalize"):
            rv(x=[2], session=s).save("cats", to=tbl)

    head = lance.dataset(str(tbl))
    assert head.version == (2 if prior_complete else 1)
    return head


@skip_if_not_sqlite
@pytest.mark.parametrize("after_verify,heads", [(False, 2), (True, 1), (True, 3)])
def test_save_to_lance_replaced_table_raises_and_keeps_its_head(
    tmp_dir, test_session, monkeypatch, after_verify, heads
):
    lance = pytest.importorskip("lance")
    path, s = tmp_dir / "cats.lance", test_session
    rv(x=[1], session=s).save("cats", to=path)
    rv(x=[2], session=s).save("cats", to=path)

    def replace():
        shutil.move(path, tmp_dir / "cats_old.lance")
        for i in range(heads):
            rv(y=[7], session=s).to_lance(path, mode="overwrite" if i else "create")

    _inject_lance_race(monkeypatch, after_verify, replace)
    with pytest.raises(FileExistsError, match="concurrent write"):
        rv(x=[3], session=s).save("cats", to=path)
    replaced = lance.dataset(str(path))
    assert (replaced.version, replaced.to_table().column("y").to_pylist()) == (
        heads,
        [7],
    )


@skip_if_not_sqlite
@pytest.mark.parametrize("directory", [False, True], ids=["file", "directory"])
def test_save_to_lance_reports_and_preserves_non_lance_target(
    tmp_dir, test_session, directory
):
    path = plain = tmp_dir / "plain.lance"
    if directory:
        path.mkdir()
        plain = path / "existing.txt"
    plain.write_bytes(b"not a table")
    with pytest.raises(FileExistsError, match="Not a Lance table, already exists") as e:
        rv(x=[1], session=test_session).save("bad", to=path)
    assert (e.value.errno, e.value.filename, plain.read_bytes()) == (
        errno.EEXIST,
        path_to_fsspec_uri(str(path)),
        b"not a table",
    )


@skip_if_not_sqlite
def test_save_to_lance_after_dataset_deletion(tmp_dir, test_session):
    path = tmp_dir / "cats.lance"
    rv(x=[1], session=test_session).save("cats", to=path)
    dc.delete_dataset("cats", session=test_session)
    saved = rv(x=[2], session=test_session).save("cats", to=path)
    assert saved.version == "1.0.1"
    assert saved.dataset.get_version(saved.version).storage["table"]["version"] == 2
    assert saved.to_values("x") == [2]


@skip_if_not_sqlite
def test_save_to_lance_uses_latest_table_commit_across_dataset_versions(
    tmp_dir, test_session, monkeypatch, mocker
):
    register = import_module("datachain.lib.dc.register")
    path = tmp_dir / "cats.lance"
    chain = rv(x=[1], session=test_session)
    reserve = register.create_external_version

    def reserve_with_overlapping_save(*args, **kwargs):
        reservation = reserve(*args, **kwargs)
        if reservation[1] == "1.0.0":
            chain.save("cats", to=path)
        return reservation

    with monkeypatch.context() as m:
        m.setattr(register, "create_external_version", reserve_with_overlapping_save)
        chain.save("cats", to=path)
    write = mocker.spy(arrow_write, "write_lance")
    rv(x=[2], session=test_session).save("cats", to=path)
    assert write.call_args.kwargs["expected_head"]["version"] == 2


@skip_if_not_sqlite
def test_incomplete_dataset_versions_do_not_own_lance_tables(tmp_dir, test_session):
    path = tmp_dir / "cats.lance"
    chain = rv(x=[1], session=test_session)
    saved = chain.save("cats", to=path)
    test_session.catalog.metastore.update_dataset_status(
        saved.dataset, DatasetStatus.REMOVING, version=saved.version
    )
    with pytest.raises(FileExistsError, match="own dataset"):
        chain.save("cats", to=path, version="2.0.0")
    assert pytest.importorskip("lance").dataset(str(path)).version == 1


@skip_if_not_sqlite
@pytest.mark.parametrize("fmt", ["parquet", "lance"])
def test_save_to_failure_lifecycle(tmp_dir, test_session, monkeypatch, fmt):
    cat = test_session.catalog
    chain = rv(x=[10, 20], session=test_session)

    def raise_err(exc):
        raise exc

    pre_publish_hook = (
        (cat.warehouse, "copy_query_to_file", "boom before publish")
        if fmt == "parquet" and cat.warehouse.supports_local_native_export
        else (arrow_write, "_tables", "boom before publish")
    )
    path_pre = tmp_dir / f"pre_fail.{fmt}"
    for obj, attr, msg in (
        (import_module("datachain.lib.dc.register"), "local_storage_uri", "in path"),
        (DatasetQuery, "apply_steps", "boom in planning"),
        pre_publish_hook,
    ):
        with monkeypatch.context() as m:
            m.setattr(obj, attr, lambda *a, msg=msg, **kw: raise_err(RuntimeError(msg)))
            with pytest.raises(RuntimeError, match=msg):
                chain.save(f"pre_fail_{fmt}", to=path_pre)
        assert not path_pre.exists()
        with pytest.raises(DatasetNotFoundError):
            cat.get_dataset(f"pre_fail_{fmt}", versions=None, include_incomplete=True)

    retried = chain.save(f"pre_fail_{fmt}", to=path_pre)
    assert (retried.version, sorted(retried.to_values("x"))) == ("1.0.0", [10, 20])

    orig_update_ver = cat.metastore.update_dataset_version
    cases = [
        (cat, "complete_dataset_version", "db fail", None),
        (
            cat.metastore,
            "update_dataset_version",
            "meta fail",
            lambda *a, **k: (
                raise_err(RuntimeError("meta fail"))
                if k.get("status") == DatasetStatus.COMPLETE
                else orig_update_ver(*a, **k)
            ),
        ),
    ]
    if fmt == "parquet":
        cases.append((FileClient, "info_to_file", "head fail", None))
    for idx, (obj, attr, msg, fn) in enumerate(cases):
        to = written = tmp_dir / f"post_fail_{idx}.{fmt}"
        if obj is FileClient:
            to, written = tmp_dir / "post_dir", tmp_dir / "post_dir" / f"1.0.0.{fmt}"
        ds_name = f"post_fail_{fmt}_{idx}"
        with monkeypatch.context() as m:
            m.setattr(
                obj,
                attr,
                fn or (lambda *a, msg=msg, **k: raise_err(RuntimeError(msg))),
            )
            with pytest.raises(DataChainError) as exc_info:
                chain.save(ds_name, to=to, format=fmt, description="d", attrs=["a"])
        err_text = str(exc_info.value)
        assert path_to_fsspec_uri(str(written)) in err_text and msg in err_text
        assert written.exists()
        v_post = cat.get_dataset(
            ds_name, versions=None, include_incomplete=True
        ).versions[-1]
        assert v_post.status == DatasetStatus.FAILED and msg in v_post.error_message


@skip_if_not_sqlite
def test_save_to_versioned_file_detects_replacement(tmp_dir, test_session, monkeypatch):
    p_race = tmp_dir / "race" / "1.0.0.parquet"
    orig_link = os.link

    def link_and_corrupt(s, d):
        orig_link(s, d)
        if os.path.abspath(os.fspath(d)) == os.path.abspath(str(p_race)):
            p_race.write_bytes(b"changed")

    with monkeypatch.context() as m:
        m.setattr(os, "link", link_and_corrupt)
        rv(x=[1], session=test_session).save("race", to=tmp_dir / "race")
    with pytest.raises(FileNotFoundError, match="changed in storage"):
        rd("race", session=test_session).to_list()


@skip_if_not_sqlite
def test_save_to_incomplete_file_can_be_retried(tmp_dir, test_session, monkeypatch):
    def cross_device(src, dst):
        raise OSError(errno.EXDEV, "xdev")

    def copy_part(src, dst):
        dst.write(src.read(8))
        raise OSError(errno.ENOSPC, "No space left on device")

    p_full = tmp_dir / "full.parquet"
    chain = rv(x=[10, 20], session=test_session)
    with monkeypatch.context() as m:
        m.setattr(os, "link", cross_device)
        m.setattr(shutil, "copyfileobj", copy_part)
        with pytest.raises(OSError, match="No space"):
            chain.save("full", to=p_full)
    assert not p_full.exists()
    assert chain.save("full", to=p_full).version == "1.0.0"


@skip_if_not_sqlite
def test_save_to_description_failure_warns_after_complete(
    tmp_dir, test_session, monkeypatch, caplog
):
    cat, ms = test_session.catalog, test_session.catalog.metastore
    orig_update_ds = ms.update_dataset
    rv(x=[1], session=test_session).save(
        "desc_atomic", description="good", attrs=["ok"]
    )
    with monkeypatch.context() as m, caplog.at_level("WARNING", logger="datachain"):
        m.setattr(
            ms,
            "update_dataset",
            lambda ds, **kw: (
                (_ for _ in ()).throw(RuntimeError("desc write boom"))
                if ds.name == "desc_atomic" and "status" not in kw
                else (_ for _ in ()).throw(RuntimeError("parent update failed"))
                if ds.name == "rollback_parent" and kw.get("status") == 4
                else orig_update_ds(ds, **kw)
            ),
        )
        warned = rv(x=[3], session=test_session).save(
            "desc_atomic",
            to=tmp_dir / "desc_atomic_warn.parquet",
            description="ignored",
            attrs=["ignored"],
        )
        with pytest.raises(DataChainError, match=r"\(file was kept\)"):
            rv(x=[1, 2, 3], session=test_session).save(
                "rollback_parent", to=tmp_dir / "rollback_parent.parquet"
            )
    d_upd = cat.get_dataset("desc_atomic", versions=None)
    assert (warned.version, sorted(warned.to_values("x")), d_upd.description) == (
        "1.0.1",
        [3],
        "good",
    )
    v_rb = cat.get_dataset(
        "rollback_parent", versions=["1.0.0"], include_incomplete=True
    ).get_version("1.0.0")
    assert (
        d_upd.attrs == ["ok"]
        and v_rb.status == DatasetStatus.FAILED
        and "version saved, description/attrs not updated: desc write boom"
        in caplog.text
    )


@pytest.mark.parametrize(
    "cloud_type,version_aware", [("s3", True), ("s3", False)], indirect=True
)
@pytest.mark.parametrize("fmt", ["parquet", "lance"])
def test_save_to_s3_emulator(cloud_test_catalog_upload, version_aware, fmt):
    ctc = cloud_test_catalog_upload
    session, cat = ctc.session, ctc.catalog
    uri, ds_name = f"{ctc.src_uri}/saved_s3_{fmt}.{fmt}", f"s3_ds_{fmt}"
    v1_rows, v2_rows = [(1, "alice"), (2, "bob")], [(3, "carol"), (4, "dave")]
    c1, c2 = (
        rv(id=[r[0] for r in rows], name=[r[1] for r in rows], session=session)
        for rows in (v1_rows, v2_rows)
    )
    saved = c1.order_by("id").save(ds_name, to=uri + "/" if fmt == "lance" else uri)
    assert saved.order_by("id").to_list("id", "name") == v1_rows

    v = cat.get_dataset(ds_name, versions=["1.0.0"]).get_version("1.0.0")
    with pytest.raises(
        FileExistsError, match="own dataset" if fmt == "lance" else 'to="runs"'
    ):
        rv(id=[9], session=session).save(f"s3_ds_other_{fmt}", to=uri)
    if fmt == "lance":
        tbl = v.storage["table"]
        assert (v.is_external, v.storage["format"], tbl["uri"], tbl["version"]) == (
            True,
            "lance",
            uri,
            1,
        )
        ow_s3 = c2.order_by("id").save(ds_name, to=uri)
        v2 = cat.get_dataset(ds_name, versions=["1.0.1"]).get_version("1.0.1")
        assert (ow_s3.version, v2.storage["table"]["version"]) == ("1.0.1", 2)
        for ver, exp in ((None, v2_rows), ("1.0.0", v1_rows)):
            got = rd(ds_name, version=ver, session=session).order_by("id")
            assert got.to_list("id", "name") == exp
    else:
        entry = v.storage["files"][0]
        assert (v.is_external, v.storage["format"], entry["uri"]) == (True, fmt, uri)
        assert entry["etag"] and bool(entry["version"]) is version_aware
        assert "md5" not in entry and entry["size"] > 0


@pytest.mark.parametrize(
    "cloud_type,version_aware", [("s3", True), ("s3", False)], indirect=True
)
@pytest.mark.parametrize("slash", ["", "/"])
def test_save_to_s3_versioned_directory(
    cloud_test_catalog_upload, version_aware, slash
):
    ctc = cloud_test_catalog_upload
    session, cat = ctc.session, ctc.catalog
    dir_uri = f"{ctc.src_uri}/a.b/runs"
    for x in (1, 2):
        rv(x=[x], session=session).save("s3_dir", to=dir_uri + slash)
    cat.cache.clear()
    for ver, x in (("1.0.0", 1), ("1.0.1", 2)):
        assert rd("s3_dir", version=ver, session=session).to_values("x") == [x]
        v_dir = cat.get_dataset("s3_dir", versions=[ver]).get_version(ver)
        assert v_dir.storage["files"][0]["uri"] == f"{dir_uri}/{ver}.parquet"

    occupied = File.at(f"{dir_uri}/1.0.2.parquet", session=session)
    with occupied.open("wb") as f:
        f.write(b"not ours")
    with pytest.raises(FileExistsError, match="version="):
        rv(x=[3], session=session).save("s3_dir", to=dir_uri + slash)
    assert occupied.read() == b"not ours"

    with File.at(f"{dir_uri}/1.0.0.parquet", session=session).open("wb") as f:
        f.write(b"tampered")
    cat.cache.clear()
    v1 = rd("s3_dir", version="1.0.0", session=session)
    if version_aware:
        assert v1.to_values("x") == [1]
    else:
        with pytest.raises(FileNotFoundError, match="changed in storage"):
            v1.to_list()


@pytest.mark.parametrize(
    "cloud_type,version_aware", [("s3", True), ("s3", False)], indirect=True
)
def test_save_to_requires_content_pin_when_head_denied(
    cloud_test_catalog_upload, version_aware, mocker
):
    from datachain.client import publish

    ctc = cloud_test_catalog_upload
    chain = rv(x=[1], session=ctc.session)
    uri = f"{ctc.src_uri}/saved.parquet"
    mocker.patch.object(
        ClientS3, "get_file_info", side_effect=PermissionError("denied")
    )
    saved = chain.save("saved", to=uri)
    entry = (
        ctc.catalog.get_dataset("saved", versions=["1.0.0"])
        .get_version("1.0.0")
        .storage["files"][0]
    )
    assert entry["version" if version_aware else "etag"]
    if version_aware:
        rv(x=[2], session=ctc.session).to_parquet(uri)
    assert saved.to_values("x") == [1]

    if not version_aware:
        # Without either version_id or upload_etag, never persist an unpinned file.
        mocker.patch.object(publish, "_extract_upload_etag", return_value=None)
        with pytest.raises(DataChainError, match="denied"):
            chain.save("unpinned", to=f"{ctc.src_uri}/unpinned.parquet")
        unpinned_ver = ctc.catalog.get_dataset(
            "unpinned", versions=["1.0.0"], include_incomplete=True
        ).get_version("1.0.0")
        assert unpinned_ver.status == DatasetStatus.FAILED


@pytest.mark.parametrize("fmt", ["parquet", "lance"])
def test_save_to_project_relative_paths_move_symlinks_md5_and_studio_rejection(
    tmp_path_factory, monkeypatch, fmt
):
    base = tmp_path_factory.mktemp(f"proj_move_{fmt}")
    proj_a, outside = base / "proj_a", base / "outside"
    for p in (proj_a / ".git", proj_a / ".datachain", outside):
        p.mkdir(parents=True)
    monkeypatch.chdir(proj_a)
    db_a, rel_uri, out_via = (
        str(proj_a / ".datachain/db"),
        f"data/cats.{fmt}",
        outside / f"via.{fmt}",
    )
    (link_dir := proj_a / "linked_out").symlink_to(outside, target_is_directory=True)
    ms_a = SQLiteMetastore(db_file=db_a)
    wh_a = DuckDBWarehouse(
        datasets_dir=str(proj_a / ".datachain" / "datasets"),
        checkpoints_dir=str(proj_a / ".datachain" / "checkpoints"),
        temp_dir=str(proj_a / ".datachain" / "tmp"),
    )
    with Catalog(ms_a, wh_a) as cat_a, Session("A", catalog=cat_a) as s_a:
        assert cat_a.project_root == str(proj_a)
        rv(id=[1, 2], n=["a", "b"], session=s_a).order_by("id").save(
            f"rel_{fmt}", to=rel_uri
        )
        assert rd(f"rel_{fmt}", session=s_a).order_by("id").to_list("id", "n") == [
            (1, "a"),
            (2, "b"),
        ]
        rv(id=[5], n=["e"], session=s_a).save(f"via_{fmt}", to=link_dir / f"via.{fmt}")
        e_rel, e_link = (
            (st["table"] if "table" in st else st["files"][0])
            for n in (f"rel_{fmt}", f"via_{fmt}")
            for st in (cat_a.get_dataset(n, versions=None).versions[0].storage,)
        )
        assert (e_rel["uri"], e_rel["version"]) == (
            rel_uri,
            1 if fmt == "lance" else None,
        )
        assert e_link["uri"] == path_to_fsspec_uri(str(out_via))

    monkeypatch.chdir(base)
    shutil.move(str(proj_a), r_b := str(proj_b := base / "proj_b"))
    mf = proj_b / rel_uri
    (notebooks := proj_b / "notebooks").mkdir()
    monkeypatch.chdir(notebooks)

    db_b = str(proj_b / ".datachain/db")
    ms_b = SQLiteMetastore(db_file=db_b)
    wh_b = DuckDBWarehouse(
        datasets_dir=str(proj_b / ".datachain" / "datasets"),
        checkpoints_dir=str(proj_b / ".datachain" / "checkpoints"),
        temp_dir=str(proj_b / ".datachain" / "tmp"),
    )
    with Catalog(ms_b, wh_b) as cat_b, Session("B", catalog=cat_b) as s_b:
        params, _ = cat_b.get_init_params(), monkeypatch.chdir(outside)
        w_cat = Catalog(ms_b, wh_b, **params)
        assert {cat_b.project_root, params["project_root"], w_cat.project_root} == {r_b}
        assert rd(f"rel_{fmt}", session=s_b).order_by("id").to_list("id", "n") == [
            (1, "a"),
            (2, "b"),
        ]

        if mf.is_dir():
            shutil.rmtree(mf)
        else:
            mf.unlink()
        mf.symlink_to(out_via, target_is_directory=out_via.is_dir())
        with pytest.raises(DataChainError, match="resolves outside project root"):
            rd(f"rel_{fmt}", session=s_b).to_list()

        with monkeypatch.context() as m:
            m.setenv("DATACHAIN_IS_STUDIO", "True")
            assert "project_root" not in cat_b.get_init_params()
            for name in (f"rel_{fmt}", f"via_{fmt}"):
                with pytest.raises(DataChainError, match="with this metastore"):
                    rd(name, session=s_b).to_list()

        with monkeypatch.context() as m:
            m.setattr(type(ms_b), "allows_local_storage", False)
            assert "project_root" not in cat_b.get_init_params()


def test_lance_ownership_after_git_init(tmp_dir, monkeypatch):
    import subprocess

    (tmp_dir / ".datachain").mkdir()
    db = str(tmp_dir / ".datachain" / "db")

    def save(value, path="cats.lance"):
        with (
            Catalog(
                SQLiteMetastore(db_file=db),
                DuckDBWarehouse(
                    datasets_dir=str(tmp_dir / ".datachain" / "datasets"),
                    checkpoints_dir=str(tmp_dir / ".datachain" / "checkpoints"),
                    temp_dir=str(tmp_dir / ".datachain" / "tmp"),
                ),
            ) as cat,
            Session("lance", catalog=cat) as session,
        ):
            saved = rv(x=[value], session=session).save("cats", to=path)
            table = saved.dataset.get_version(saved.version).storage["table"]
            assert saved.to_values("x") == [value]
            return table["uri"], table["version"]

    assert save(1) == ("cats.lance", 1)
    subprocess.run(["git", "init", "--quiet"], cwd=tmp_dir, check=True)  # noqa: S607
    assert save(2) == ("cats.lance", 2)
    monkeypatch.chdir(tmp_dir.parent)
    path = tmp_dir / "other.lance"
    assert save(3, path) == ("other.lance", 1)
    outside = tmp_dir.parent / "outside_db_root.lance"
    assert save(4, outside) == (path_to_fsspec_uri(str(outside)), 1)


@pytest.mark.parametrize("cloud_type,version_aware", [("s3", False)], indirect=True)
@pytest.mark.parametrize("same_size", [False, True], ids=["diff_size", "same_size"])
def test_save_to_s3_rejects_intervening_overwrite_before_pin(
    cloud_test_catalog_upload, version_aware, monkeypatch, same_size
):
    ctc = cloud_test_catalog_upload
    uri = f"{ctc.src_uri}/raced.parquet"
    orig_get_info = ClientS3.get_file_info

    def race_overwrite(self, path, version_id=None):
        if path.endswith("raced.parquet"):
            payload = (
                b"X" * self.fs.info(f"{self.name}/{path}")["size"]
                if same_size
                else b"replaced-by-other-writer"
            )
            with self.fs.open(f"{self.name}/{path}", "wb") as f:
                f.write(payload)
            self.fs.invalidate_cache(f"{self.name}/{path}")
        return orig_get_info(self, path, version_id=version_id)

    monkeypatch.setattr(ClientS3, "get_file_info", race_overwrite)
    with pytest.raises(DataChainError, match="changed during publish"):
        rv(x=[1, 2], session=ctc.session).save("raced", to=uri)
    ver = ctc.catalog.get_dataset(
        "raced", versions=["1.0.0"], include_incomplete=True
    ).get_version("1.0.0")
    assert ver.status == DatasetStatus.FAILED


@skip_if_not_sqlite
@pytest.mark.parametrize("after_verify", [False, True])
def test_save_to_lance_rejects_intervening_append_commit(
    tmp_dir, test_session, monkeypatch, after_verify
):
    import pyarrow as pa

    lance = pytest.importorskip("lance")
    path, s = tmp_dir / "append_race.lance", test_session
    rv(x=[1], session=s).save("cats", to=path)
    assert lance.dataset(str(path)).version == 1

    def append_v2():
        ds = lance.dataset(str(path))
        tbl = pa.table(
            {"sys": [{"id": 2, "rand": 99}], "x": [2]},
            schema=ds.schema,
        )
        lance.write_dataset(tbl, str(path), mode="append")

    _inject_lance_race(monkeypatch, after_verify, append_v2)

    with pytest.raises(FileExistsError, match="concurrent write"):
        rv(x=[3], session=s).save("cats", to=path)

    head = lance.dataset(str(path))
    assert head.version == 2
    assert sorted(head.to_table().column("x").to_pylist()) == [1, 2]


@skip_if_not_sqlite
def test_register_lance_table_does_not_grant_overwrite_ownership(tmp_dir, test_session):
    import pyarrow as pa

    lance = pytest.importorskip("lance")
    s = test_session
    tbl = tmp_dir / "owned.lance"
    rv(x=[1], session=s).save("owner_a", to=tbl)
    dc.register_dataset("reader_b", tbl, session=s)

    with pytest.raises(FileExistsError, match="own dataset"):
        rv(x=[2], session=s).save("reader_b", to=tbl)
    assert lance.dataset(str(tbl)).version == 1
    assert rd("owner_a", session=s).to_values("x") == [1]

    # Original owner can still overwrite cleanly.
    v2 = rv(x=[3], session=s).save("owner_a", to=tbl)
    assert v2.to_values("x") == [3]
    assert lance.dataset(str(tbl)).version == 2

    # Registering a third-party Lance table also refuses overwrite.
    third = tmp_dir / "third.lance"
    lance.write_dataset(pa.table({"x": [10]}), str(third))
    dc.register_dataset("reader_c", third, session=s)
    with pytest.raises(FileExistsError, match="own dataset"):
        rv(x=[20], session=s).save("reader_c", to=third)
    assert lance.dataset(str(third)).version == 1


@skip_if_not_sqlite
def test_relative_storage_paths_resolve_against_db_root_from_other_git_repo(
    tmp_path_factory, monkeypatch
):
    base = tmp_path_factory.mktemp("two_repos")
    proj_a, proj_b = base / "repo_a", base / "repo_b"
    for p in (proj_a / ".git", proj_a / ".datachain", proj_b / ".git"):
        p.mkdir(parents=True)
    db_a = str(proj_a / ".datachain" / "db")

    def _wh_a():
        return DuckDBWarehouse(
            datasets_dir=str(proj_a / ".datachain" / "datasets"),
            checkpoints_dir=str(proj_a / ".datachain" / "checkpoints"),
            temp_dir=str(proj_a / ".datachain" / "tmp"),
        )

    monkeypatch.chdir(proj_a)
    with (
        Catalog(SQLiteMetastore(db_file=db_a), _wh_a()) as cat_a,
        Session("A", catalog=cat_a) as s_a,
    ):
        rv(x=[1, 2], session=s_a).order_by("x").save("pq_a", to="data/a.parquet")
        rv(x=[3, 4], session=s_a).order_by("x").save("ln_a", to="data/a.lance")
        assert cat_a.project_root == str(proj_a)

    # Open repo A's DB while CWD is inside repo B (a different Git repo).
    monkeypatch.chdir(proj_b)
    with (
        Catalog(SQLiteMetastore(db_file=db_a), _wh_a()) as cat_b,
        Session("B", catalog=cat_b) as s_b,
    ):
        assert cat_b.project_root == str(proj_a)
        assert rd("pq_a", session=s_b).order_by("x").to_values("x") == [1, 2]
        assert rd("ln_a", session=s_b).order_by("x").to_values("x") == [3, 4]
        saved = rv(x=[5], session=s_b).save("pq_from_b", to=proj_a / "data/b.parquet")
        v = cat_b.get_dataset("pq_from_b", versions=["1.0.0"]).get_version("1.0.0")
        assert v.storage["files"][0]["uri"] == "data/b.parquet"
        assert saved.to_values("x") == [5]


@skip_if_not_sqlite
def test_save_to_lance_ownership_survives_rename_and_move(tmp_dir, test_session):
    lance = pytest.importorskip("lance")
    s, cat = test_session, test_session.catalog
    tbl = tmp_dir / "renamed.lance"

    rv(x=[1], session=s).save("cats", to=tbl)
    assert lance.dataset(str(tbl)).version == 1

    cat.edit_dataset("cats", new_name="felines")
    v2 = rv(x=[2], session=s).save("felines", to=tbl)
    assert v2.to_values("x") == [2]
    assert lance.dataset(str(tbl)).version == 2

    dc.move_dataset("felines", "moved_felines", session=s)
    v3 = rv(x=[3], session=s).save("moved_felines", to=tbl)
    assert v3.to_values("x") == [3]
    assert lance.dataset(str(tbl)).version == 3

    # Registering under a different dataset name still cannot overwrite it.
    dc.register_dataset("other_reader", tbl, session=s)
    with pytest.raises(FileExistsError, match="own dataset"):
        rv(x=[4], session=s).save("other_reader", to=tbl)
    assert lance.dataset(str(tbl)).version == 3


@skip_if_not_sqlite
@pytest.mark.parametrize("prior_complete", [False, True], ids=["first", "nth"])
def test_save_to_lance_recovers_after_failed_finalization(
    tmp_dir, test_session, monkeypatch, prior_complete
):
    lance = pytest.importorskip("lance")
    s, tbl = test_session, tmp_dir / f"orphan_{prior_complete}.lance"
    orphan_ver = _create_orphan_lance_head(
        lance, s, monkeypatch, tbl, prior_complete
    ).version

    recovered = rv(x=[3], session=s).save("cats", to=tbl)
    assert recovered.to_values("x") == [3]
    assert lance.dataset(str(tbl)).version == orphan_ver + 1

    # Subsequent saves continue cleanly.
    v_next = rv(x=[4], session=s).save("cats", to=tbl)
    assert v_next.to_values("x") == [4]
    assert lance.dataset(str(tbl)).version == orphan_ver + 2


@skip_if_not_sqlite
@pytest.mark.parametrize("prior_complete", [False, True], ids=["first", "nth"])
def test_save_to_lance_rejects_external_append_after_failed_commit(
    tmp_dir, test_session, monkeypatch, prior_complete
):
    import pyarrow as pa

    lance = pytest.importorskip("lance")
    s, tbl = test_session, tmp_dir / f"orphan_append_{prior_complete}.lance"
    head = _create_orphan_lance_head(lance, s, monkeypatch, tbl, prior_complete)
    orphan_ver = head.version
    ext_rows = pa.table(
        {"sys": [{"id": 99, "rand": 123}], "x": [99]},
        schema=head.schema,
    )
    lance.write_dataset(ext_rows, str(tbl), mode="append")
    assert lance.dataset(str(tbl)).version == orphan_ver + 1

    with pytest.raises(FileExistsError):
        rv(x=[3], session=s).save("cats", to=tbl)

    after = lance.dataset(str(tbl))
    assert after.version == orphan_ver + 1
    assert sorted(after.to_table().column("x").to_pylist()) == [2, 99]


@skip_if_not_sqlite
@pytest.mark.parametrize("prior_complete", [False, True], ids=["first", "nth"])
def test_save_to_lance_recovers_after_cleanup_dataset_versions_wipes_failed(
    tmp_dir, test_session, monkeypatch, prior_complete
):
    from datachain.data_storage.job import JobStatus

    lance = pytest.importorskip("lance")
    s, cat = test_session, test_session.catalog
    tbl = tmp_dir / f"orphan_wiped_{prior_complete}.lance"
    orphan_ver = _create_orphan_lance_head(
        lance, s, monkeypatch, tbl, prior_complete
    ).version

    # Simulate Session.except_hook finalizing the failed job and wiping FAILED rows.
    job = s.get_or_create_job()
    cat.metastore.set_job_status(job.id, JobStatus.FAILED)
    cat.cleanup_dataset_versions(job.id)
    if prior_complete:
        ds = cat.get_dataset("cats", versions=None, include_incomplete=True)
        assert [v.status for v in ds.all_versions] == [DatasetStatus.COMPLETE]
    else:
        with pytest.raises(DatasetNotFoundError):
            cat.get_dataset("cats", versions=None, include_incomplete=True)

    # Another dataset still cannot hijack the wiped orphan table.
    with pytest.raises(FileExistsError):
        rv(x=[99], session=s).save("other_ds", to=tbl)
    assert lance.dataset(str(tbl)).version == orphan_ver

    if prior_complete:
        # With durable prior COMPLETE version, retrying recovers cleanly.
        recovered = rv(x=[3], session=s).save("cats", to=tbl)
        assert recovered.to_values("x") == [3]
        assert lance.dataset(str(tbl)).version == orphan_ver + 1
    else:
        # Once the sole FAILED version & dataset are wiped, no durable proof of
        # ownership remains, so overwriting is refused (prevents rename hijack).
        with pytest.raises(FileExistsError):
            rv(x=[3], session=s).save("cats", to=tbl)
        assert lance.dataset(str(tbl)).version == orphan_ver


@skip_if_not_sqlite
def test_save_to_lance_rename_cannot_be_overwritten_by_reused_name(
    tmp_dir, test_session
):
    lance = pytest.importorskip("lance")
    s, tbl = test_session, tmp_dir / "renamed.lance"
    rv(x=[1, 2], session=s).save("cats", to=tbl)
    dc.move_dataset("cats", "felines", session=s)

    with pytest.raises(FileExistsError):
        rv(x=[99], session=s).save("cats", to=tbl)
    assert lance.dataset(str(tbl)).version == 1
    assert rd("felines", session=s).order_by("x").to_values("x") == [1, 2]


@skip_if_not_sqlite
def test_save_to_udf_failure_does_not_leave_created_version(tmp_dir, test_session):
    def boom(x: int) -> int:
        raise RuntimeError("udf exploded")

    with pytest.raises(RuntimeError, match="udf exploded"):
        rv(x=[1, 2], session=test_session).map(y=boom).save(
            "udf_fail_ext", version="1.0.0", to=tmp_dir / "out.parquet"
        )
    with pytest.raises(DatasetNotFoundError):
        test_session.catalog.get_dataset(
            "udf_fail_ext", versions=None, include_incomplete=True
        )


@skip_if_not_sqlite
def test_save_to_does_not_take_back_version_owned_by_another_job(
    tmp_dir, test_session, monkeypatch
):
    catalog = test_session.catalog
    metastore = catalog.metastore
    other_job = metastore.create_job(
        "other", "print(1)", query_type=JobQueryType.PYTHON, status=JobStatus.RUNNING
    )
    publish = metastore.publish_dataset_version

    def take_over_then_publish(dataset, version, **kwargs):
        if dataset.name == "taken_ext":
            metastore.update_dataset_version(
                copy.deepcopy(dataset), version, job_id=other_job
            )
        return publish(dataset, version, **kwargs)

    monkeypatch.setattr(metastore, "publish_dataset_version", take_over_then_publish)

    with pytest.raises(ConcurrentDatasetModificationError):
        rv(x=[1, 2], session=test_session).save(
            "taken_ext", version="1.0.0", to=tmp_dir / "out.parquet"
        )
    taken = catalog.get_dataset(
        "taken_ext", versions=["1.0.0"], include_incomplete=True
    )
    assert taken.get_version("1.0.0").job_id == other_job
    assert taken.get_version("1.0.0").status == DatasetStatus.CREATED


@skip_if_not_sqlite
def test_save_to_links_version_to_its_job(tmp_dir, test_session):
    metastore = test_session.catalog.metastore
    job_id = test_session.get_or_create_job().id

    rv(x=[1, 2], session=test_session).save("linked_ext", to=tmp_dir / "out.parquet")

    project = metastore.default_project
    version = metastore.get_dataset_version_for_job_ancestry(
        "linked_ext", project.namespace.name, project.name, job_id
    )
    assert version is not None
    assert version.job_id == job_id


@skip_if_not_sqlite
def test_delta_save_switching_destination_writes_new_target(tmp_dir, test_session):
    src = tmp_dir / "src"
    src.mkdir()
    (src / "a.txt").write_text("hello")
    out_dir = tmp_dir / "published"

    def build():
        return dc.read_storage(
            src.as_uri(), session=test_session, delta=True, delta_on="file.path"
        )

    v1 = build().save("delta_switch")
    assert not v1.dataset.get_version(v1.version).is_external

    v2 = build().save("delta_switch", to=out_dir)
    dv2 = v2.dataset.get_version(v2.version)
    assert dv2.is_external
    assert list(out_dir.glob("*.parquet"))
    assert v2.to_values("file.path") == ["a.txt"]


@skip_if_not_sqlite
@pytest.mark.parametrize("prior_complete", [False, True], ids=["first", "nth"])
def test_save_to_lance_rejects_copied_schema_after_orphan_commit(
    tmp_dir, test_session, monkeypatch, prior_complete
):
    import pyarrow as pa

    lance = pytest.importorskip("lance")
    s, tbl = test_session, tmp_dir / f"orphan_spoof_{prior_complete}.lance"
    orphan_head = _create_orphan_lance_head(lance, s, monkeypatch, tbl, prior_complete)
    saved_schema = orphan_head.schema
    orphan_ver = orphan_head.version

    # External writer replaces schema metadata at N+1, then writes N+2 reusing schema N.
    plain_schema = pa.schema([pa.field(f.name, f.type) for f in saved_schema])
    lance.write_dataset(
        pa.table({"sys": [{"id": 50, "rand": 50}], "x": [50]}, schema=plain_schema),
        str(tbl),
        mode="overwrite",
    )
    lance.write_dataset(
        pa.table({"sys": [{"id": 51, "rand": 51}], "x": [51]}, schema=saved_schema),
        str(tbl),
        mode="overwrite",
    )
    assert lance.dataset(str(tbl)).version == orphan_ver + 2

    with pytest.raises(FileExistsError):
        rv(x=[3], session=s).save("cats", to=tbl)
    after = lance.dataset(str(tbl))
    assert after.version == orphan_ver + 2
    assert after.to_table().column("x").to_pylist() == [51]


@skip_if_not_sqlite
@pytest.mark.parametrize("initial_saves", [1, 2], ids=["single_v1", "multi_v2"])
def test_save_to_lance_delete_and_recreate_advances_head(
    tmp_dir, test_session, initial_saves
):
    lance = pytest.importorskip("lance")
    s, tbl = test_session, tmp_dir / f"recreate_{initial_saves}.lance"
    for i in range(1, initial_saves + 1):
        rv(x=[i], session=s).save("cats", to=tbl)
    assert lance.dataset(str(tbl)).version == initial_saves

    shutil.rmtree(tbl)
    recreated = rv(x=[10], session=s).save("cats", to=tbl)
    assert recreated.to_values("x") == [10]
    assert lance.dataset(str(tbl)).version == 1

    next_save = rv(x=[20], session=s).save("cats", to=tbl)
    assert next_save.to_values("x") == [20]
    assert lance.dataset(str(tbl)).version == 2


@skip_if_not_sqlite
def test_symlinked_project_root_normalizes_lance_and_register_paths(
    tmp_path_factory, monkeypatch
):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pytest.importorskip("lance")
    base = tmp_path_factory.mktemp("sym_proj")
    real_proj = base / "real_proj"
    link_proj = base / "link_proj"
    outside = base / "outside"
    for p in (real_proj / ".git", real_proj / ".datachain", outside):
        p.mkdir(parents=True)
    link_proj.symlink_to(real_proj)
    (real_proj / "escaped").symlink_to(outside)

    monkeypatch.chdir(link_proj)
    db = str(link_proj / ".datachain" / "db")
    ms = SQLiteMetastore(db_file=db)
    wh = DuckDBWarehouse(
        datasets_dir=str(link_proj / ".datachain" / "datasets"),
        checkpoints_dir=str(link_proj / ".datachain" / "checkpoints"),
        temp_dir=str(link_proj / ".datachain" / "tmp"),
    )
    with Catalog(ms, wh) as cat, Session("sym", catalog=cat) as s:
        assert cat.project_root == str(link_proj)

        # (a) Relative path then resolved realpath save to the same Lance table.
        s1 = rv(x=[1], session=s).save("cats", to="cats.lance")
        s2 = rv(x=[2], session=s).save("cats", to=Path("cats.lance").resolve())
        assert (s1.version, s2.version, s2.to_values("x")) == ("1.0.0", "1.0.1", [2])
        v1 = cat.get_dataset("cats", versions=["1.0.0"]).get_version("1.0.0")
        v2 = cat.get_dataset("cats", versions=["1.0.1"]).get_version("1.0.1")
        assert v1.storage["table"]["uri"] == "cats.lance"
        assert v2.storage["table"]["uri"] == "cats.lance"
        assert v2.storage["table"]["version"] == 2

        # (b) Registering relative + resolved path deduplicates to one file entry.
        pq.write_table(pa.table({"x": [10, 20]}), link_proj / "a.parquet")
        reg_ds = dc.register_dataset(
            "dedup_sym",
            ["a.parquet", Path("a.parquet").resolve()],
            session=s,
        )
        assert sorted(reg_ds.to_values("x")) == [10, 20]
        v_reg = cat.get_dataset("dedup_sym", versions=["1.0.0"]).get_version("1.0.0")
        assert [f["uri"] for f in v_reg.storage["files"]] == ["a.parquet"]

        # (c) Symlink escape outside realpath(project_root) still stores absolute URI.
        out_pq = outside / "esc.parquet"
        pq.write_table(pa.table({"x": [99]}), out_pq)
        dc.register_dataset("esc_sym", link_proj / "escaped" / "esc.parquet", session=s)
        v_esc = cat.get_dataset("esc_sym", versions=["1.0.0"]).get_version("1.0.0")
        assert v_esc.storage["files"][0]["uri"] == path_to_fsspec_uri(
            str(out_pq.resolve())
        )


@skip_if_not_sqlite
def test_delta_no_change_respects_changed_external_destination(
    tmp_dir, test_session, monkeypatch
):
    monkeypatch.setenv("DATACHAIN_IGNORE_CHECKPOINTS", "0")
    test_session.get_or_create_job()
    rv(k=[1, 2], v=[10, 20], session=test_session).save("delta_src")

    def run_delta(name: str, to: Path):
        return (
            rd("delta_src", delta=True, delta_on="k", session=test_session)
            .map(y=lambda v: v * 2, params=["v"], output=int)
            .save(name, to=to)
        )

    # Single-file target: same path reuses v1.0.0; new path writes v1.0.1.
    a_pq, b_pq = tmp_dir / "a.parquet", tmp_dir / "b.parquet"
    r1 = run_delta("delta_file_out", a_pq)
    r2 = run_delta("delta_file_out", a_pq)
    r3 = run_delta("delta_file_out", b_pq)
    assert (r1.version, r2.version, r3.version) == ("1.0.0", "1.0.0", "1.0.1")
    assert b_pq.is_file()
    assert sorted(r3.to_list("k", "y")) == [(1, 20), (2, 40)]

    # Lance table target: same table reuses v1.0.0; new table writes v1.0.1.
    a_lance, b_lance = tmp_dir / "a.lance", tmp_dir / "b.lance"
    l1 = run_delta("delta_lance_out", a_lance)
    l2 = run_delta("delta_lance_out", a_lance)
    l3 = run_delta("delta_lance_out", b_lance)
    assert (l1.version, l2.version, l3.version) == ("1.0.0", "1.0.0", "1.0.1")
    assert b_lance.is_dir()
    assert sorted(l3.to_list("k", "y")) == [(1, 20), (2, 40)]


@skip_if_not_sqlite
def test_save_to_fails_fast_before_running_udf_when_target_exists(
    tmp_dir, test_session
):
    calls: list[int] = []

    def expensive(v: int) -> int:
        calls.append(v)
        return v * 2

    def chain():
        return rv(k=[1, 2], v=[10, 20], session=test_session).map(
            y=expensive, params=["v"], output=int
        )

    # 1. Existing single file fails before running mapper.
    existing_pq = tmp_dir / "taken.parquet"
    existing_pq.write_bytes(b"already here")
    with pytest.raises(FileExistsError, match='use to="runs"'):
        chain().save("ff_single", to=existing_pq)
    assert calls == []

    # 2. Existing next version file in directory fails before running mapper.
    runs_dir = tmp_dir / "runs"
    chain().save("ff_dir", to=runs_dir)
    assert len(calls) == 2
    calls.clear()
    (runs_dir / "1.0.1.parquet").write_bytes(b"manual collision")
    with pytest.raises(FileExistsError, match="pass version="):
        chain().save("ff_dir", to=runs_dir)
    assert calls == []

    # 3. Existing Lance table owned by another dataset fails before running mapper,
    # even when the target dataset already has unrelated warehouse history.
    lance_dir = tmp_dir / "owned.lance"
    rv(k=[1], v=[10], session=test_session).save("ff_lance_owner", to=lance_dir)
    rv(k=[1], v=[10], session=test_session).save("ff_lance_other")
    with pytest.raises(FileExistsError, match="A Lance table takes versions"):
        chain().save("ff_lance_other", to=lance_dir)
    assert calls == []

    # 4. Directory target pointing to an existing regular file fails fast.
    blocker = tmp_dir / "not_a_dir"
    blocker.write_bytes(b"regular file")
    with pytest.raises(FileExistsError, match="Target exists and is a file"):
        chain().save("ff_file_blocker", to=blocker)
    assert calls == []

    # 5. Filtered-out new source row under delta=True still reuses the existing
    # single-file version instead of falsely failing fast.
    rv(k=[1], v=[10], session=test_session).save("ff_delta_src")
    single_out = tmp_dir / "ff_delta_once.parquet"
    r1 = (
        rd("ff_delta_src", delta=True, delta_on="k", session=test_session)
        .filter(C("v") < 100)
        .map(y=expensive, params=["v"], output=int)
        .save("ff_delta_out", to=single_out)
    )
    assert calls == [10]
    calls.clear()
    rv(k=[1, 2], v=[10, 200], session=test_session).save("ff_delta_src")
    r2 = (
        rd("ff_delta_src", delta=True, delta_on="k", session=test_session)
        .filter(C("v") < 100)
        .map(y=expensive, params=["v"], output=int)
        .save("ff_delta_out", to=single_out)
    )
    assert r2.version == r1.version == "1.0.0"
    assert calls == []


@skip_if_not_sqlite
def test_save_to_sharded_parquet_max_rows_and_max_shard_bytes(tmp_dir, test_session):
    runs = tmp_dir / "sharded_runs"
    # Only the last row has None in note; dataset-wide schema must mark note Optional.
    notes = ["a"] * 9 + [None]
    ds1 = rv(
        k=list(range(10)),
        note=notes,
        output={"k": int, "note": str | None},
        session=test_session,
    ).save("sharded_ds", to=runs, max_rows_per_file=3)
    assert ds1.version == "1.0.0"
    ver1 = test_session.catalog.get_dataset(
        "sharded_ds", versions=["1.0.0"]
    ).get_version("1.0.0")
    assert len(ver1.storage["files"]) == 4
    assert "partitioning" not in ver1.storage
    assert len(list((runs / "1.0.0").glob("part-*.parquet"))) == 4
    assert sorted(
        rd("sharded_ds@1.0.0", session=test_session).to_list("k", "note")
    ) == list(zip(range(10), notes, strict=True))

    # Second version lands in runs/1.0.1/ without disturbing 1.0.0.
    ds2 = rv(k=[100, 101], note=["x", "y"], session=test_session).save(
        "sharded_ds", to=runs, max_rows_per_file=1
    )
    assert ds2.version == "1.0.1"
    assert sorted(
        rd("sharded_ds@1.0.1", session=test_session).to_list("k", "note")
    ) == [
        (100, "x"),
        (101, "y"),
    ]
    assert rd("sharded_ds@1.0.0", session=test_session).count() == 10

    # Byte-bounded sharding splits large strings into multiple shards.
    byte_runs = tmp_dir / "byte_runs"
    payloads = ["x" * 2048 for _ in range(8)]
    ds_bytes = rv(k=list(range(8)), payload=payloads, session=test_session).save(
        "byte_sharded", to=byte_runs, max_shard_bytes=4096
    )
    ver_b = test_session.catalog.get_dataset(
        "byte_sharded", versions=["1.0.0"]
    ).get_version("1.0.0")
    assert len(ver_b.storage["files"]) > 1
    assert sorted(ds_bytes.to_values("k")) == list(range(8))

    # Empty sharded save writes one empty shard and preserves schema.
    empty_runs = tmp_dir / "empty_sharded"
    empty = (
        rv(k=[1], v=["a"], session=test_session)
        .filter(C("k") < 0)
        .save("empty_sharded", to=empty_runs, max_rows_per_file=5)
    )
    assert empty.count() == 0
    assert rd("empty_sharded", session=test_session).to_list("k", "v") == []


@skip_if_not_sqlite
def test_save_to_hive_partitioned_parquet(tmp_dir, test_session):
    runs = tmp_dir / "hive_runs"
    ds = rv(
        dt=["2026-01", "2026-01", "2026-02", None],
        region=["us", "eu", "us", "eu"],
        val=[1, 2, 3, 4],
        output={"dt": str | None, "region": str, "val": int},
        session=test_session,
    ).save("hive_ds", to=runs, partition_cols=["dt", "region"], max_rows_per_file=1)
    assert ds.version == "1.0.0"
    ver = test_session.catalog.get_dataset("hive_ds", versions=["1.0.0"]).get_version(
        "1.0.0"
    )
    assert ver.storage["partitioning"] == {"flavor": "hive", "fields": ["dt", "region"]}
    assert len(ver.storage["files"]) == 4

    read_back = rd("hive_ds", session=test_session)
    assert sorted(read_back.to_list("dt", "region", "val"), key=lambda r: r[2]) == [
        ("2026-01", "us", 1),
        ("2026-01", "eu", 2),
        ("2026-02", "us", 3),
        (None, "eu", 4),
    ]
    assert read_back.filter(C("dt") == "2026-02").to_list("region", "val") == [
        ("us", 3)
    ]

    # Bool and special-char partition values round-trip cleanly on all platforms.
    special_runs = tmp_dir / "hive_special"
    ds_special = rv(
        grp=["alpha", "x/y", "k=v"],
        flag=[True, False, True],
        val=[1, 2, 3],
        session=test_session,
    ).save("hive_special_ds", to=special_runs, partition_cols=["grp", "flag"])
    assert sorted(ds_special.to_list("grp", "flag", "val"), key=lambda r: r[2]) == [
        ("alpha", True, 1),
        ("x/y", False, 2),
        ("k=v", True, 3),
    ]

    # Case-distinct partitions: succeed on case-sensitive FS, fail cleanly on
    # case-insensitive FS (e.g. macOS APFS, Windows NTFS) instead of corrupting.
    probe = tmp_dir / "CaseProbe"
    probe.mkdir()
    case_insensitive = (tmp_dir / "caseprobe").exists()
    case_runs = tmp_dir / "hive_case"
    case_chain = rv(grp=["A", "a"], val=[1, 2], session=test_session)
    if case_insensitive:
        with pytest.raises(ValueError, match="conflicts with another partition"):
            case_chain.save("hive_case_ds", to=case_runs, partition_cols=["grp"])
        assert not (case_runs / "1.0.0").exists()
    else:
        ds_case = case_chain.save("hive_case_ds", to=case_runs, partition_cols=["grp"])
        assert sorted(ds_case.to_list("grp", "val"), key=lambda r: r[1]) == [
            ("A", 1),
            ("a", 2),
        ]

    # Literal Hive null sentinel is rejected rather than silently becoming None.
    with pytest.raises(ValueError, match="reserved for Hive NULL"):
        rv(
            dt=["__HIVE_DEFAULT_PARTITION__", "ok"],
            val=[1, 2],
            session=test_session,
        ).save("hive_bad_sentinel", to=tmp_dir / "hive_sentinel", partition_cols=["dt"])

    # Single string partition_cols works the same as a 1-element sequence.
    ds_single = rv(dt=[2025, 2026], val=[10, 20], session=test_session).save(
        "hive_str_col", to=tmp_dir / "hive_str", partition_cols="dt"
    )
    assert sorted(ds_single.to_list("dt", "val")) == [(2025, 10), (2026, 20)]

    # Empty partitioned save writes one empty shard and preserves full schema.
    empty = (
        rv(dt=["2026-01"], val=[1], session=test_session)
        .filter(C("val") < 0)
        .save("hive_empty", to=tmp_dir / "hive_empty", partition_cols=["dt"])
    )
    ver_e = test_session.catalog.get_dataset(
        "hive_empty", versions=["1.0.0"]
    ).get_version("1.0.0")
    assert "partitioning" not in ver_e.storage
    assert len(ver_e.storage["files"]) == 1
    assert empty.count() == 0
    assert rd("hive_empty", session=test_session).to_list("dt", "val") == []


@skip_if_not_sqlite
def test_save_to_multi_file_validation_and_fail_fast(tmp_dir, test_session):
    base = rv(k=[1, 2], tags=[[1], [2]], session=test_session)

    with pytest.raises(TypeError, match="unexpected keyword argument"):
        base.save("bad_no_to", partition_cols=["k"])
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        base.save("bad_no_to2", max_rows_per_file=5)
    with pytest.raises(DataChainParamsError, match="Parquet directory target"):
        base.save("bad_file", to=tmp_dir / "one.parquet", max_rows_per_file=1)
    with pytest.raises(DataChainParamsError, match="Parquet directory target"):
        base.save("bad_csv", to=tmp_dir / "csv_dir", format="csv", max_rows_per_file=1)
    with pytest.raises(DataChainParamsError, match="cannot be combined"):
        base.save(
            "bad_combo",
            to=tmp_dir / "combo",
            partition_cols=["k"],
            max_shard_bytes=1024,
        )
    with pytest.raises(DataChainParamsError, match="not a scalar column"):
        base.save("bad_missing", to=tmp_dir / "missing", partition_cols=["nope"])
    with pytest.raises(DataChainParamsError, match="unsupported Hive type"):
        base.save("bad_list", to=tmp_dir / "badlist", partition_cols=["tags"])
    with pytest.raises(DataChainParamsError, match="unsupported Hive type"):
        rv(k=[1], raw=[b"abc"], session=test_session).save(
            "bad_bytes", to=tmp_dir / "badbytes", partition_cols=["raw"]
        )
    with pytest.raises(DataChainParamsError, match="leave at least one column"):
        rv(k=[1], session=test_session).save(
            "bad_all", to=tmp_dir / "allcols", partition_cols=["k"]
        )

    # Pre-existing version directory with a file fails fast before running mapper.
    calls: list[int] = []
    runs = tmp_dir / "occupied_runs"
    (runs / "1.0.0").mkdir(parents=True)
    (runs / "1.0.0" / "existing.parquet").write_bytes(b"taken")
    with pytest.raises(FileExistsError, match="pass version="):
        (
            rv(k=[1, 2], session=test_session)
            .map(y=lambda k: calls.append(k) or k, params=["k"], output=int)
            .save("ff_sharded", to=runs, max_rows_per_file=1)
        )
    assert calls == []


@skip_if_not_sqlite
def test_save_to_multi_file_delta_and_checkpoints(tmp_dir, test_session, monkeypatch):
    monkeypatch.setenv("DATACHAIN_IGNORE_CHECKPOINTS", "0")
    test_session.get_or_create_job()
    rv(k=[1, 2], dt=["2026-01", "2026-02"], v=[10, 20], session=test_session).save(
        "mf_delta_src"
    )
    runs = tmp_dir / "mf_delta_runs"

    def run(part_cols):
        return (
            rd("mf_delta_src", delta=True, delta_on="k", session=test_session)
            .map(y=lambda v: v * 2, params=["v"], output=int)
            .save("mf_delta_out", to=runs, partition_cols=part_cols)
        )

    r1 = run(["dt"])
    r2 = run(["dt"])
    assert (r1.version, r2.version) == ("1.0.0", "1.0.0")

    # Source update creates 1.0.1 under runs/1.0.1/dt=.../.
    rv(
        k=[1, 2, 3],
        dt=["2026-01", "2026-02", "2026-02"],
        v=[10, 25, 30],
        session=test_session,
    ).save("mf_delta_src")
    r3 = run(["dt"])
    assert r3.version == "1.0.1"
    assert sorted(r3.to_list("k", "dt", "y")) == [
        (1, "2026-01", 20),
        (2, "2026-02", 50),
        (3, "2026-02", 60),
    ]

    # Tightening max_rows_per_file under delta no-change writes a new version.
    sh_runs = tmp_dir / "mf_delta_sharded"
    s1 = rd("mf_delta_src", delta=True, delta_on="k", session=test_session).save(
        "mf_delta_sh_out", to=sh_runs, max_rows_per_file=10
    )
    s2 = rd("mf_delta_src", delta=True, delta_on="k", session=test_session).save(
        "mf_delta_sh_out", to=sh_runs, max_rows_per_file=1
    )
    assert (s1.version, s2.version) == ("1.0.0", "1.0.1")
    ver2 = test_session.catalog.get_dataset(
        "mf_delta_sh_out", versions=["1.0.1"]
    ).get_version("1.0.1")
    assert len(ver2.storage["files"]) == 3


@skip_if_not_sqlite
@pytest.mark.parametrize(
    "layout_kw",
    [{"max_rows_per_file": 2}, {"partition_cols": ["grp"]}],
)
def test_save_to_sharded_partial_failure_rolls_back_and_releases_version(
    tmp_dir, test_session, monkeypatch, layout_kw
):
    from datachain.lib import arrow_write

    orig = arrow_write._write_parquet_tables
    seen = 0

    def fail_on_second(*args, **kwargs):
        nonlocal seen
        seen += 1
        if seen == 2:
            raise OSError("simulated disk full")
        return orig(*args, **kwargs)

    monkeypatch.setattr(arrow_write, "_write_parquet_tables", fail_on_second)
    runs = tmp_dir / "rollback_runs"
    with pytest.raises(OSError, match="simulated disk full"):
        rv(k=[1, 2, 3, 4], grp=["a", "a", "b", "b"], session=test_session).save(
            "rb_sharded", to=runs, **layout_kw
        )
    # Committed shard 0 & empty partition dirs were removed and 1.0.0 was released.
    assert not (runs / "1.0.0").exists()
    monkeypatch.setattr(arrow_write, "_write_parquet_tables", orig)
    recovered = rv(k=[1, 2, 3, 4], grp=["a", "a", "b", "b"], session=test_session).save(
        "rb_sharded", to=runs, **layout_kw
    )
    assert recovered.version == "1.0.0"
    assert sorted(recovered.to_values("k")) == [1, 2, 3, 4]
