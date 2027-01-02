import errno
import io
import os
import shutil

import pytest
import sqlalchemy as sa

import datachain as dc
from datachain import func
from datachain.client.hf import HfClient
from datachain.error import DataChainError, TableMissingError
from datachain.fs.utils import path_to_fsspec_uri
from datachain.lib import arrow
from datachain.lib.arrow import ArrowGenerator
from datachain.lib.dc import C
from datachain.lib.external_storage import blob_sha1
from datachain.lib.file import File
from datachain.query import dataset as dq
from tests.unit.lib.test_read_datachain_files import Car, Inner, Pet, _rich_chain, _rows
from tests.utils import skip_if_not_sqlite

rv, rd = dc.read_values, dc.read_dataset


def _temp_tables(w) -> list[str]:
    return w.db.list_tables(pattern=f"{w.TMP_TABLE_NAME_PREFIX}%")


def _udf_tables(w) -> list[str]:
    return w.db.list_tables(pattern=f"{w.UDF_TABLE_NAME_PREFIX}%")


def _seed_external(
    chain: dc.DataChain, name: str, path, fmt: str = "parquet", **kw
) -> dc.DataChain:
    if fmt == "hive":
        chain.to_parquet(path, partition_cols=["val"])
        return dc.register_dataset(name, path, session=chain.session)
    return chain.save(name, to=path, format=fmt, **kw)


@skip_if_not_sqlite
@pytest.mark.parametrize("fmt", ["parquet", "lance", "csv", "tsv"])
def test_read_external_lazy_construction_rich_types_and_zero_rows(
    tmp_dir, test_session, mocker, fmt
):
    cat, wh = test_session.catalog, test_session.catalog.warehouse
    source = _rich_chain(test_session).save("source")
    source = source.settings(llm="openai/gpt-4o-mini").setup(offset=lambda: 5)
    open_spy = mocker.spy(arrow, "file_dataset")
    path = tmp_dir / ("rich.pq" if fmt == "parquet" else f"rich.{fmt}")
    name = "rich"
    chain = source.order_by("id").save(name, to=path, chunk_size=2)
    assert open_spy.call_count == 0
    assert (chain.name, chain.version, chain._settings.llm) == (
        name,
        "1.0.0",
        "openai/gpt-4o-mini",
    )
    mapped = chain.map(y=lambda id, offset: id + offset, output=int)
    assert sorted(mapped.to_values("y")) == [5, 6, 7, 8]
    assert chain._query.attached and chain._query.steps == []

    ds_rec = cat.get_dataset(name, versions=["1.0.0"], include_preview=True)
    version = ds_rec.get_version("1.0.0")
    assert (version.is_external, version.num_objects, version.size) == (True, 4, 26)
    assert wh.dataset_rows_count(ds_rec, "1.0.0") == 4
    assert [r["sys__id"] for r in version.preview] == [1, 2, 3, 4]
    assert version.storage["format"] == fmt
    if fmt == "lance":
        table = version.storage["table"]
        assert "files" not in version.storage
        assert (table["uri"], table["version"]) == (path_to_fsspec_uri(str(path)), 1)
        second = source.filter(C("id") < 2).order_by("id").save(name, to=path)
        assert second.order_by("id").to_values("id") == [0, 1]
        chain = rd(name, version="1.0.0", session=test_session)
    else:
        entry = version.storage["files"][0]
        assert (entry["etag"], entry["mtime"], entry.get("md5")) == (
            f"git:{blob_sha1(str(path))}",
            path.stat().st_mtime.hex(),
            None,
        )
        assert entry["size"] == path.stat().st_size != version.size
        if fmt in ("csv", "tsv"):
            assert version.storage["options"] == {"datachain_format_version": 2}
    before_udf = set(_udf_tables(wh))
    columns = chain.to_pandas(flatten=True, include_hidden=False).columns
    assert "file.path" in columns and "file.source" not in columns
    assert not any("_type_tag" in str(col) for col in columns)
    model_spy = mocker.spy(ArrowGenerator, "_signal_objects")
    leaves_spy = mocker.spy(ArrowGenerator, "_leaves")
    assert _rows(chain) == _rows(source)
    assert model_spy.call_count == 0 and all(leaves_spy.spy_return_list)
    s_age = source.order_by("id").select("id", "pet.Pet.age").to_list()
    assert chain.order_by("id").select("id", "pet.Pet.age").to_list() == s_age
    exp_pets = [
        Pet(name="rex", age=3, toy=Inner(a=7)),
        Car(model="T", year=1908),
        None,
        Pet(name="t", age=1),
    ]
    assert chain.order_by("id").select("pet").to_values("pet") == exp_pets
    assert not wh.db.has_table(wh.dataset_table_name(ds_rec, "1.0.0"))
    assert _temp_tables(wh) == [] and set(_udf_tables(wh)) == before_udf

    out = {"id": int, "maybe": Inner | None}
    empty_src = rv(id=[], maybe=[], output=out, session=test_session)
    empty_path = tmp_dir / f"empty.{fmt}"
    empty = empty_src.save("empty", to=empty_path)
    before_udf = set(_udf_tables(wh))
    assert (empty.count(), empty.to_list()) == (0, [])
    empty_version = cat.get_dataset(
        "empty", versions=None, include_preview=True
    ).versions[0]
    assert (empty_version.num_objects, empty_version.size, empty_version.preview) == (
        0,
        0,
        None,
    )
    dc.delete_dataset("empty", session=test_session)
    assert empty_path.exists()
    assert _temp_tables(wh) == [] and set(_udf_tables(wh)) == before_udf


@pytest.mark.parametrize("cloud_type,version_aware", [("s3", False)], indirect=True)
@pytest.mark.parametrize("fmt", ["parquet", "lance", "csv", "tsv"])
def test_read_external_sys_id_rand_projection_and_filter_pushdown(
    cloud_test_catalog_upload, monkeypatch, mocker, fmt
):
    ctc = cloud_test_catalog_upload
    session = ctc.session
    xs = list(range(23))
    base = rv(x=xs, y=[f"s{i}" for i in xs], z=xs, session=session).save("source")
    sys_cols = ("sys.id", "sys.rand", "x")
    exp_sys = sorted(base.settings(sys=True).to_list(*sys_cols))
    ext = base.order_by("sys.id").save(
        "external", to=f"{ctc.src_uri}/sys.{fmt}", chunk_size=2
    )
    version = session.catalog.get_dataset(
        "external", versions=[ext.version], include_preview=True
    ).get_version(ext.version)
    assert [(r["sys__id"], r["sys__rand"], r["x"]) for r in version.preview] == exp_sys[
        :20
    ]
    assert [sid for sid, _, _ in exp_sys] == list(range(1, len(xs) + 1))
    assert sorted(ext.settings(sys=True).to_list(*sys_cols)) == exp_sys
    only_rand = ext.select("sys.rand").save("only_rand", to=f"{ctc.src_uri}/rand.{fmt}")
    for chain in (only_rand, rd("only_rand", session=session).settings(sys=True)):
        assert sorted(chain.to_values("sys.rand")) == sorted(r[1] for r in exp_sys)
    assert ext.shuffle().to_values("x") == base.shuffle().to_values("x")
    for i in (0, 1):
        b_ch = sorted(base.chunk(i, 2).to_values("x"))
        assert sorted(ext.chunk(i, 2).to_values("x")) == b_ch
    exp_id_x = [(sid, x) for sid, _, x in exp_sys]
    assert sorted(ext.select("x").settings(sys=True).to_list("sys.id", "x")) == exp_id_x

    proj_spy = mocker.spy(ArrowGenerator, "narrow")
    projected = ext.select("x", source_id=C("sys.id"))
    copied = projected.save("copy")
    assert list(proj_spy.spy_return.source.output.values) == ["sys", "x"]

    monkeypatch.setenv("DATACHAIN_IGNORE_CHECKPOINTS", "0")
    session.get_or_create_job()
    mapped = projected.map(z=lambda x: x + 1, output=int).settings(sys=True)
    first = sorted(mapped.to_list("sys.id", "x", "z"))
    assert sorted(mapped.to_list("sys.id", "x", "z")) == first
    assert sorted((x, z) for _, x, z in first) == [(x, x + 1) for x in xs]
    for materialized in (copied.settings(sys=True), mapped):
        assert sorted(materialized.to_list("source_id", "sys.rand", "x")) == exp_sys
        assert sorted(materialized.to_values("sys.id")) == list(range(1, len(xs) + 1))

    filter_spy = mocker.spy(arrow, "filter_batches")
    got_y = ext.filter(C("x") > 20).select("y").order_by("y").to_values("y")
    assert got_y == ["s21", "s22"]
    assert proj_spy.spy_return is not None
    projected = proj_spy.spy_return.source
    assert list(projected.output.values) == ["sys", "x", "y"]
    expected_pushdown = ((), 0) if fmt in ("csv", "tsv") else (("x",), 1)
    assert (projected.filter_columns, filter_spy.call_count) == expected_pushdown


@skip_if_not_sqlite
def test_read_external_runs_in_parallel_processes(
    tmp_dir, test_session_tmpfile, mocker
):
    from datachain.query import coordinator

    s = test_session_tmpfile
    for i in range(3):
        rv(x=list(range(i * 10, i * 10 + 10)), session=s).to_parquet(
            tmp_dir / "par" / f"p{i}.parquet"
        )
    ext = dc.register_dataset("par", f"{tmp_dir}/par/", session=s)
    pickled_coord = mocker.spy(coordinator, "filtered_cloudpickle_dumps")
    pickled_legacy = mocker.spy(dq, "filtered_cloudpickle_dumps")
    assert sorted(ext.settings(parallel=2).to_values("x")) == list(range(30))
    assert pickled_coord.called or pickled_legacy.called


@skip_if_not_sqlite
def test_validated_merge_external_snapshot_preserves_ids_and_cleans_up(
    tmp_dir, test_session, monkeypatch
):
    base = rv(x=[10, 20, 30], session=test_session).save("base")
    external = base.save("external", to=tmp_dir / "external.parquet")
    subset = external.order_by("x", descending=True).limit(2)
    joined = subset.merge(base, on="sys.id", inner=True, validate="1:1")
    warehouse = test_session.catalog.warehouse
    assert sorted(joined.to_list("x", "right_x")) == [(20, 20), (30, 30)]
    assert not _temp_tables(warehouse)

    create_table = warehouse.create_dataset_rows_table

    def fail_after_snapshot(name, **kwargs):
        table = create_table(name, **kwargs)
        if "__dc_sys_id" in table.c:
            raise RuntimeError("snapshot creation failed")
        return table

    monkeypatch.setattr(warehouse, "create_dataset_rows_table", fail_after_snapshot)
    with pytest.raises(RuntimeError, match="snapshot creation failed"):
        joined.to_list()
    assert not _temp_tables(warehouse)


@skip_if_not_sqlite
@pytest.mark.parametrize("fmt", ["parquet", "lance"])
def test_read_external_temp_table_cleanup_on_failure(
    tmp_dir, test_session, monkeypatch, fmt
):
    wh = test_session.catalog.warehouse
    rows = rv(x=list(range(6)), session=test_session)
    ext1 = _seed_external(rows, f"c1_{fmt}", tmp_dir / f"c1.{fmt}", fmt, chunk_size=2)
    before_udf = set(_udf_tables(wh))
    orig_batches = ArrowGenerator._batches

    def fail_b1(self, ds, kw):
        yield next(orig_batches(self, ds, kw))
        raise RuntimeError("boom after batch 1")

    with monkeypatch.context() as m:
        m.setattr(ArrowGenerator, "_batches", fail_b1)
        with pytest.raises(RuntimeError, match="boom after batch 1"):
            ext1.to_list()
    assert _temp_tables(wh) == [] and set(_udf_tables(wh)) == before_udf

    part_res = (
        ext1.settings(ephemeral=True)
        .agg(total=lambda x: [sum(x)], params=["x"], output=int, partition_by="x")
        .to_list("total")
    )
    assert len(part_res) == 6 and _temp_tables(wh) == []
    assert set(_udf_tables(wh)) == before_udf


@skip_if_not_sqlite
@pytest.mark.parametrize("fmt", ["parquet", "lance"])
@pytest.mark.parametrize("op", [lambda c: c.to_list(), lambda c: c.count()])
def test_read_external_tampered_or_deleted_file_and_warm_cache(
    tmp_dir, test_session, fmt, op
):
    path = tmp_dir / f"tamper.{fmt}"
    source = rv(x=[1, 2, 3], session=test_session)
    if fmt == "lance":
        source.to_lance(path, table=False)
        saved = dc.register_dataset("tamper_lance", path, session=test_session)
    else:
        saved = source.save("tamper_parquet", to=path)
    ((listed_f,),) = dc.read_storage(path, session=test_session).to_list("file")
    entry = saved.dataset.get_version(saved.version).storage["files"][0]
    pinned_f = listed_f.model_copy(
        update={"etag": entry["etag"], "version": entry["mtime"]}
    )
    test_session.catalog.cache.store_data(pinned_f, b"corrupt")
    assert sorted(rd(f"tamper_{fmt}", session=test_session).to_values("x")) == [1, 2, 3]

    with open(path, "ab") as f:
        f.write(b"corrupt")
    os.utime(path, (946684800, 946684800))
    with pytest.raises(
        dc.FileChangedError, match=r"changed.*branch switch"
    ) as changed_exc:
        op(rd(f"tamper_{fmt}", session=test_session))
    assert "read_storage" not in str(changed_exc.value)
    assert "Restore the original file" in str(changed_exc.value)
    os.remove(path)
    with pytest.raises(FileNotFoundError, match=r"is missing.*branch switch") as exc:
        op(rd(f"tamper_{fmt}", session=test_session))
    assert exc.value.errno == errno.ENOENT and exc.value.filename
    test_session.catalog.cache.remove(pinned_f)
    with pytest.raises(FileNotFoundError) as raw_exc:
        listed_f.read_bytes()
    assert raw_exc.value.errno == errno.ENOENT and raw_exc.value.filename
    assert "branch switch" not in str(raw_exc.value)

    if fmt == "lance":
        tbl_path = tmp_dir / "tamper_tbl.lance"
        _seed_external(
            rv(x=[1, 2, 3], session=test_session), "tamper_tbl", tbl_path, "lance"
        )
        assert sorted(
            rd("tamper_tbl", session=test_session, settings={"cache": True}).to_values(
                "x"
            )
        ) == [1, 2, 3]
        assert test_session.catalog.cache.get_total_size() == 0
        shutil.rmtree(tbl_path)
        rv(x=[9, 10], session=test_session).to_lance(tbl_path)
        with pytest.raises(
            FileNotFoundError, match=r"changed on the source.*branch switch"
        ):
            op(rd("tamper_tbl", session=test_session))
        shutil.rmtree(tbl_path)
        with pytest.raises(
            FileNotFoundError, match=r"is missing.*branch switch"
        ) as t_exc:
            op(rd("tamper_tbl", session=test_session))
        assert t_exc.value.errno == errno.ENOENT and t_exc.value.filename


@pytest.mark.parametrize("fmt", ["parquet", "lance"])
def test_read_external_remote_cache_reuse_and_unchanged_check(
    tmp_dir, test_session, monkeypatch, mocker, fmt
):
    cat, downloads, checks = test_session.catalog, 0, 0
    live = tmp_dir / f"live.{fmt}"
    getattr(rv(x=[1], session=test_session).persist().settings(sys=True), f"to_{fmt}")(
        live, **({"table": False} if fmt == "lance" else {})
    )
    uri, sz = f"hf://datasets/mock/repo/live.{fmt}", live.stat().st_size
    entry = {"uri": uri, "etag": "e1", "size": sz}
    ds = cat.create_dataset(
        f"remote_{fmt}",
        columns=[sa.Column("x", dc.sql.types.Int64())],
        storage={"format": fmt, "files": [entry]},
    )
    cat.complete_dataset_version(ds, "1.0.0", num_objects=1, size=0, preview=[])
    remote_f = File.at(uri, session=test_session).model_copy(
        update={"etag": "e1", "version": "", "size": sz}
    )

    async def current_etag(self, file):
        nonlocal checks
        checks += 1
        return "e1"

    async def count_get(
        self, lpath, rpath, callback, version_id=None, expected_size=None
    ):
        nonlocal downloads
        downloads += 1
        shutil.copy2(live, rpath)

    monkeypatch.setattr(HfClient, "get_current_etag", current_etag)
    monkeypatch.setattr(HfClient, "get_file", count_get)
    monkeypatch.setattr(
        HfClient,
        "_open_remote",
        lambda s, f, block_size=None: (
            s.check_unchanged(f) or io.BytesIO(live.read_bytes())
        ),
    )
    cached = {"cache": True}

    def read_remote(**kw):
        return rd(f"remote_{fmt}", session=test_session, **kw)

    assert read_remote(settings=cached).to_values("x") == [1]
    assert downloads == 1 and checks >= 1 and cat.cache.contains(remote_f)
    prev_checks = checks
    isdir_spy = mocker.spy(cat.get_client(remote_f.source).fs, "isdir")
    assert read_remote(settings=cached).to_values("x") == [1]
    assert (downloads, checks, isdir_spy.call_count) == (1, prev_checks, 0)

    cat.cache.clear()
    assert read_remote().to_values("x") == [1]
    assert not cat.cache.contains(remote_f)

    no_prefetch = read_remote().settings(cache=True, prefetch=0)
    assert no_prefetch.to_values("x") == [1]
    assert cat.cache.contains(remote_f)
    cat.cache.clear()
    assert no_prefetch.reset_settings().to_values("x") == [1]
    assert not cat.cache.contains(remote_f)

    if fmt == "parquet":
        prev = (downloads, checks)
        monkeypatch.setattr(arrow, "PARTIAL_READ_PREFETCH_MAX_SIZE", 1)
        assert read_remote().to_values("x") == [1]
        assert (downloads, checks - prev[1]) == (prev[0], 3)
        assert read_remote(settings=cached).to_values("x") == [1]
        assert cat.cache.contains(remote_f)


@skip_if_not_sqlite
@pytest.mark.parametrize("fmt", ["parquet", "lance"])
def test_read_external_unknown_format_and_removed_version(tmp_dir, test_session, fmt):
    cat = test_session.catalog
    p1 = tmp_dir / f"f1.{fmt}"
    opened = _seed_external(rv(x=[1, 2], session=test_session), f"m1_{fmt}", p1, fmt)
    assert sorted(opened.to_values("x")) == [1, 2]

    ds_m1 = cat.get_dataset(f"m1_{fmt}", versions=["1.0.0"])
    dv = cat.metastore._datasets_versions
    orig_storage = ds_m1.get_version("1.0.0").storage
    cat.metastore.db.execute(
        dv.update()
        .where(dv.c.dataset_id == ds_m1.id)
        .values(storage={**(orig_storage or {}), "future_key": 1})
    )
    with pytest.raises(
        DataChainError, match="storage descriptor; please upgrade datachain"
    ):
        rd(f"m1_{fmt}", session=test_session).to_list()

    cat.metastore.db.execute(
        dv.update()
        .where(dv.c.dataset_id == ds_m1.id)
        .values(storage={"format": "jsonl", "files": []})
    )
    with pytest.raises(
        DataChainError, match="storage format 'jsonl'; please upgrade datachain"
    ):
        rd(f"m1_{fmt}", session=test_session).to_list()

    from types import SimpleNamespace

    from datachain.dataset import DatasetStatus
    from datachain.lib.external import lance_commit_history

    sf_ver = SimpleNamespace(
        status=DatasetStatus.COMPLETE,
        uuid="u-sf",
        storage={"format": "snowflake", "table": {"connection": "sf", "name": "DB.T"}},
    )
    assert lance_commit_history([sf_ver], "s3://b/t.lance", None) == (
        None,
        {"u-sf": DatasetStatus.COMPLETE},
    )

    cat.remove_dataset_version(
        cat.get_dataset(f"m1_{fmt}", versions=["1.0.0"]), "1.0.0", keep_metadata=True
    )
    assert p1.exists()
    with pytest.raises(TableMissingError):
        opened.count()


@pytest.mark.parametrize("cloud_type,version_aware", [("s3", False)], indirect=True)
@pytest.mark.parametrize("fmt", ["parquet", "lance", "csv", "tsv", "hive"])
def test_read_external_compositions_and_checkpoints(
    cloud_test_catalog_upload, monkeypatch, fmt
):
    ctc = cloud_test_catalog_upload
    s = ctc.session
    left_wh = rv(id=[1, 2], val=["a", "b"], session=s).save(f"left_wh_{fmt}")
    src_a, src_b = (
        rv(id=[2, 3], val=["b", "c"], session=s),
        rv(id=[1, 4], val=["a", "d"], session=s),
    )
    suffix = "" if fmt == "hive" else f".{fmt}"
    ext_a = _seed_external(src_a, f"ext_a_{fmt}", f"{ctc.src_uri}/ext_a{suffix}", fmt)
    ext_b = _seed_external(src_b, f"ext_b_{fmt}", f"{ctc.src_uri}/ext_b{suffix}", fmt)
    u, u_exp = ext_a.union(left_wh), [(1, "a"), (2, "b"), (2, "b"), (3, "c")]
    assert sorted(left_wh.union(ext_a).to_list("id", "val")) == u_exp
    assert sorted(u.to_list("id", "val")) == u_exp
    exp_ab = [(1, "a"), (2, "b"), (3, "c"), (4, "d")]
    assert sorted(ext_a.union(ext_b).to_list("id", "val")) == exp_ab
    m_cols = ("id", "val", "right_id", "right_val")
    got_l = left_wh.merge(ext_a, on="id", inner=False).order_by("id").to_list(*m_cols)
    assert got_l == [(1, "a", None, None), (2, "b", 2, "b")]
    full_rows = ext_a.merge(left_wh, on="id", full=True).to_list(*m_cols)
    exp_f = [(None, None, 1, "a"), (2, "b", 2, "b"), (3, "c", None, None)]
    assert sorted(full_rows, key=lambda r: r[0] or r[2]) == exp_f
    assert ext_a.subtract(left_wh, on="id").to_list("id", "val") == [(3, "c")]
    assert left_wh.subtract(ext_a, on="id").to_list("id", "val") == [(1, "a")]
    got_g = (
        u.group_by(cnt=func.count(), partition_by="id")
        .order_by("id")
        .to_list("id", "cnt")
    )
    assert got_g == [(1, 1), (2, 2), (3, 1)]
    assert sorted(u.distinct("id").to_values("id")) == [1, 2, 3]
    win = func.window(partition_by="val", order_by="id")
    got_w = sorted(ext_a.mutate(r=func.row_number().over(win)).to_list("id", "r"))
    assert got_w == [(2, 1), (3, 1)]

    monkeypatch.setenv("DATACHAIN_IGNORE_CHECKPOINTS", "0")
    s.get_or_create_job()
    calls, should_fail = [], True

    def flaky_udf(id: int) -> int:
        calls.append(id)
        if should_fail and id == 3:
            raise RuntimeError("udf failed on 3")
        return id * 10

    def run_ck():
        return sorted(
            rd(f"ext_a_{fmt}", session=s)
            .order_by("id")
            .map(y=flaky_udf)
            .to_list("id", "y")
        )

    with pytest.raises(Exception, match="udf failed on 3"):
        run_ck()
    assert calls == [2, 3]
    calls.clear()
    should_fail = False
    for exp_calls in ([3], []):
        assert (run_ck(), calls) == ([(2, 20), (3, 30)], exp_calls)
        calls.clear()


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
def test_diff_and_delta_on_external_file_columns(cloud_test_catalog_upload):
    ctc = cloud_test_catalog_upload
    dest = f"{ctc.src_uri}/versions"
    source = rv(file=[File(path="a", size=1)], session=ctc.session).save(
        "files", to=dest
    )

    def delta():
        return rd("files", session=ctc.session, delta=True, delta_on="file.path").save(
            "result"
        )

    assert delta().to_list("file.path", "file.size") == [("a", 1)]
    updated = rv(
        file=[File(path="a", size=2), File(path="b", size=3)], session=ctc.session
    ).save("files", to=dest)
    changes = updated.diff(source, on="file.path", status_col="change").order_by(
        "file.path"
    )
    assert changes.to_list("file.path", "change") == [("a", "M"), ("b", "A")]
    assert delta().order_by("file.path").to_list("file.path", "file.size") == [
        ("a", 2),
        ("b", 3),
    ]


@skip_if_not_sqlite
def test_two_generators_reading_different_columns_from_same_external_version(
    tmp_dir, test_session
):
    s = test_session
    rv(a=[1, 2], b=["x", "y"], c=[10, 20], session=s).save(
        "ext_cols", to=tmp_dir / "cols.parquet"
    )

    def gen_a(a: int):
        yield (a * 10,)

    def gen_b(b: str):
        yield (b.upper(),)

    for fn, param, out_col, out_type, expected in (
        (gen_a, "a", "res_a", int, [10, 20]),
        (gen_b, "b", "res_b", str, ["X", "Y"]),
    ):
        got = (
            rd("ext_cols", session=s)
            .gen(fn, params=[param], output={out_col: out_type})
            .order_by(out_col)
            .to_values(out_col)
        )
        assert got == expected

    # Distinct pushed predicates over the same external version also do not collide.
    for val, expected in ((1, [10]), (2, [20])):
        got = (
            rd("ext_cols", session=s)
            .filter(C("a") == val)
            .gen(gen_a, params=["a"], output={"res_a": int})
            .to_values("res_a")
        )
        assert got == expected


@skip_if_not_sqlite
def test_external_limit_and_count_do_not_materialize_full_dataset(
    tmp_dir, test_session, mocker
):
    import pyarrow as pa
    import pyarrow.parquet as pq

    s = test_session
    p = tmp_dir / "big.parquet"
    pq.write_table(
        pa.table({"x": list(range(1000))}),
        p,
        row_group_size=100,
    )
    dc.register_dataset("big_pq", p, session=s)

    # 1. Bounded limit(1) pushes nrows=1 and only reads 1 row, not all 1000.
    yielded_rows = 0
    orig_read_batches = arrow.read_batches

    def counting_read_batches(ds, nrows=None, **kw):
        nonlocal yielded_rows
        for start, batch in orig_read_batches(ds, nrows, **kw):
            yielded_rows += batch.num_rows
            yield start, batch

    mocker.patch.object(arrow, "read_batches", side_effect=counting_read_batches)
    vals = rd("big_pq", session=s).limit(1).to_values("x")
    assert vals == [0]
    assert yielded_rows == 1

    # limit + offset and order_by + limit still return exact results.
    assert rd("big_pq", session=s).limit(3).offset(2).to_values("x") == [2, 3, 4]
    assert rd("big_pq", session=s).order_by("x", descending=True).limit(2).to_values(
        "x"
    ) == [999, 998]

    # 2. Unfiltered count() uses verified num_objects without materializing rows.
    gen_spy = mocker.spy(arrow, "external_arrow_generator")
    assert rd("big_pq", session=s).count() == 1000
    gen_spy.assert_not_called()

    # Filtered count() still scans.
    assert rd("big_pq", session=s).filter(C("x") < 5).count() == 5

    # Registered CSV has num_objects=None, so count() falls back to scanning.
    csv_path = tmp_dir / "nums.csv"
    csv_path.write_text("x\n1\n2\n3\n")
    dc.register_dataset("nums_csv", csv_path, session=s)
    assert rd("nums_csv", session=s).count() == 3

    # Modifying the underlying file causes unfiltered count() to fail pin check.
    pq.write_table(pa.table({"x": [1]}), p)
    with pytest.raises(FileNotFoundError):
        rd("big_pq", session=s).count()


@skip_if_not_sqlite
def test_external_limit_preserves_consistent_sys_id_with_duplicate_stored_ids(
    tmp_dir, test_session
):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from datachain.lib.arrow_format import PARQUET_FORMAT_VERSION, parquet_metadata
    from datachain.lib.dc.utils import Sys
    from datachain.lib.signal_schema import SignalSchema

    s = test_session
    p = tmp_dir / "dup_sys_id.parquet"
    meta = parquet_metadata(
        SignalSchema({"sys": Sys, "x": str}), PARQUET_FORMAT_VERSION
    )
    tbl = pa.table(
        {
            "sys.id": pa.array([41, 41], type=pa.int64()),
            "sys.rand": pa.array([111, 222], type=pa.int64()),
            "x": pa.array(["a", "b"], type=pa.string()),
        }
    ).replace_schema_metadata(meta)
    pq.write_table(tbl, p)

    registered = dc.register_dataset("dup_sys_id_pq", p, session=s)
    full_rows = registered.settings(sys=True).order_by("sys.id").to_list("sys.id", "x")
    assert full_rows == [(1, "a"), (2, "b")]

    limited_rows = registered.limit(1).settings(sys=True).to_list("sys.id", "x")
    assert limited_rows == [(1, "a")]
