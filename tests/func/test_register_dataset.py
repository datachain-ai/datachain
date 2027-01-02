import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import datachain as dc
from datachain.client.s3 import ClientS3
from datachain.data_storage.writer import ID_BITS
from datachain.error import (
    DatasetInvalidVersionError,
    DatasetNotFoundError,
)
from datachain.lib import arrow
from datachain.lib.arrow import ArrowGenerator
from datachain.lib.data_model import DataModel, unwrap_optional
from datachain.lib.dc import C, DatasetPrepareError
from datachain.lib.external_storage import HIVE_NULL
from datachain.lib.utils import DataChainParamsError
from tests.unit.test_client_hf import hub as hub  # noqa: PLC0414 (pytest fixture)
from tests.utils import assert_registered_preview, nest_parquet, skip_if_not_sqlite

rv, rd, reg = dc.read_values, dc.read_dataset, dc.register_dataset


class ItemModel(DataModel):
    id: int
    name: str


class CamelModel(DataModel):
    FooBar: int


class InnerModel(DataModel):
    x: int


class BadLeafModel(DataModel):
    x: str


class MissingLeafModel(DataModel):
    x: int
    missing: int


def _to(ch, fmt: str, path, **kw) -> None:
    if fmt == "lance":
        kw = {"table": False, "mode": "overwrite", **kw}
    getattr(ch, f"to_{fmt}")(path, **kw)


def _write_raw(path, table: pa.Table, fmt: str, **kw) -> None:
    if fmt == "parquet":
        pq.write_table(table, str(path), **kw)
    else:
        from lance.file import LanceFileWriter

        with LanceFileWriter(str(path), table.schema, **kw) as w:
            w.write_batch(table)


@skip_if_not_sqlite
def test_register_dataset_reads_hive_partitions(tmp_dir, test_session, mocker):
    s, cat = test_session, test_session.catalog
    items = [ItemModel(id=i, name=n) for i, n in enumerate(["p", "q", "p", "r"])]
    region = ["eu", "001", None, "a b/c"]
    src = rv(
        id=[0, 1, 2, 3], region=region, n=[7, 7, None, 8], item=items,
        code=["x", HIVE_NULL, "x", "x"], blob=[b"\xff", b"a", b"\xff", None], session=s,
    ).map(opt=lambda id: None if id == 1 else "z", output=str)  # fmt: skip
    cols = ("id", "region", "n", "item", "blob", "opt")
    exp = sorted(src.to_list(*cols))
    src.to_parquet(f"{tmp_dir}/two/", partition_cols=["region", "item.name"])
    src.to_parquet(f"{tmp_dir}/etc/", partition_cols=["n", "code", "blob"])
    for name, sub, fields in (
        ("two", "two", ["region", "item.name"]),
        ("etc", "etc", ["n", "code", "blob"]),
        ("glob", "two/region=*/*/*.parquet", ["region", "item.name"]),
    ):
        ch = reg(name, f"{tmp_dir}/{sub}", session=s)
        assert sorted(ch.to_list(*cols)) == exp
        assert ch.signals_schema.values["item"] is ItemModel
        for col in ("region", "opt"):
            assert unwrap_optional(ch.signals_schema.values[col]) == (str, True)
        v = cat.get_dataset(name, versions=["1.0.0"]).get_version("1.0.0")
        assert v.storage["partitioning"] == {"flavor": "hive", "fields": fields}
        assert v.num_objects == len(v.storage["files"]) == 4
        assert len(assert_registered_preview(ch)) == 4
    etc, two = rd("etc", session=s), rd("two", session=s)
    assert sorted(etc.to_list("id", "code"))[:2] == [(0, "x"), (1, None)]
    assert sorted(etc.filter(C("blob") == b"\xff").to_values("id")) == [0, 2]
    eu = next((tmp_dir / "two").glob("region=eu/*/*.parquet"))
    for name, uri in (
        ("eu_dir", f"{tmp_dir}/two/region=eu/"),
        ("eu_file", eu),
        ("eu_list", [str(eu)]),
        ("eu_glob", f"{tmp_dir}/two/region=eu/*/*.parquet"),
    ):
        assert reg(name, uri, session=s).to_list(*cols) == exp[:1]

    scan_spy = mocker.spy(arrow, "_scan_groups")
    for col, val in (("region", "001"), ("item.name", "q")):
        scan_spy.reset_mock()
        assert two.filter(C(col) == val).select("id").to_values("id") == [1]
        assert scan_spy.call_count == 1
    assert two.filter(C("region") == None).to_values("id") == [2]  # noqa: E711
    assert sorted(two.settings(sys=True).to_values("sys.id")) == sorted(
        (i << ID_BITS) + 1 for i in range(4)
    )
    tagged = rv(id=[1, 2], m=[InnerModel(x=1), None], session=s).settings(sys=True)
    tagged.to_parquet(f"{tmp_dir}/sys/", partition_cols=["m._type_tag", "sys.rand"])
    got = reg("sys", tmp_dir / "sys", session=s).settings(sys=True)
    sc = ("id", "m", "sys.rand")
    assert sorted(got.to_list(*sc)) == sorted(tagged.to_list(*sc))

    data = eu.read_bytes()
    (added := tmp_dir / "two" / "region=new" / "item.name=z").mkdir(parents=True)
    (added / eu.name).write_bytes(data)
    (tmp_dir / "broken").mkdir()
    (tmp_dir / "broken" / eu.name).write_bytes(data)
    assert sorted(two.to_values("id")) == [0, 1, 2, 3]
    assert reg("two", tmp_dir / "two", session=s).count() == 5
    with pytest.raises(
        DatasetPrepareError, match=r"\['region', 'item.name'\].*not stored"
    ):
        reg("broken", tmp_dir / "broken", session=s)
    eu.write_bytes(data + b"x")
    with pytest.raises(FileNotFoundError, match="changed"):
        rd("two", version="1.0.0", session=s).to_list()
    (tmp_dir / "etc" / "n=8").rename(tmp_dir / "etc" / "n=oops")
    with pytest.raises(DatasetPrepareError, match="oops"):
        reg("etc", tmp_dir / "etc", session=s)


@skip_if_not_sqlite
def test_register_dataset_reads_third_party_hive_directories(tmp_dir, test_session):
    s = test_session
    tp_rows = [(1, 2020, "001"), (2, 2021, "10"), (3, None, "10"), (4, 2020, "10")]
    cols = dict(zip(("v", "My Year", "code"), zip(*tp_rows, strict=True), strict=True))
    pq.write_to_dataset(pa.table(cols), tmp_dir / "tp", partition_cols=[*cols][1:])
    odd = tmp_dir / "tp" / f"code=%5F{HIVE_NULL[1:]}" / "My%20Year=2022"
    odd.mkdir(parents=True)
    pq.write_table(pa.table({"v": [5]}), odd / "x.parquet")
    (tmp_dir / "tp" / "_SUCCESS").write_bytes(b"")
    tp = reg("tp", tmp_dir / "tp", session=s)
    want = {"v": int | None, "my_year": int | None, "code": str | None}
    assert {k: tp.signals_schema.values[k] for k in want} == want
    assert sorted(tp.to_list(), key=str) == sorted([*tp_rows, (5, 2022, None)], key=str)
    assert tp.filter(C("my_year") == 2020).order_by("v").to_values("v") == [1, 4]
    with pytest.raises(DatasetPrepareError, match="code must be optional"):
        schema = {"v": int | None, "my_year": int | None, "code": str}
        reg("tp_req", tmp_dir / "tp", format="parquet", schema=schema)
    st, v = pa.table({"A": pa.array([{"B": 1}])}), pa.table({"v": [1]})
    for i, (key, t, row) in enumerate(
        [
            ("a.b=hi", st, (1, "hi")),
            ("model_config=x", v, (1,)),
            ("model_dump=x", v, (1,)),
        ]
    ):
        (d := tmp_dir / "odd" / key).mkdir(parents=True)
        pq.write_table(t, d / "f.pq")
        ch = reg(f"odd_{i}", d, session=s)
        assert ch.to_list(*(("a.b", "a_b") if i == 0 else ("v",))) == [row]
    from datasets import ClassLabel, Dataset, Features, Value

    feats = Features(t=Value("string"), label=ClassLabel(names=["neg", "pos"]))
    hf = Dataset.from_dict({"t": ["x", None], "label": [0, 1]}, features=feats)
    pq.write_to_dataset(hf._data.table, str(tmp_dir / "hf"), partition_cols=["label"])
    ch = reg("hf", tmp_dir / "hf", session=s)
    assert unwrap_optional(ch.signals_schema.values["t"]) == (str, True)
    assert sorted(ch.to_list("label.integer", "label.string", "t"), key=str) == [
        (0, "neg", "x"), (1, "pos", None),
    ]  # fmt: skip


@skip_if_not_sqlite
@pytest.mark.parametrize("fmt", ["parquet", "lance"])
def test_register_dataset_discovery_dedup_footers_and_compositions(
    tmp_dir, test_session, mocker, monkeypatch, fmt
):
    s, cat, wh = test_session, test_session.catalog, test_session.catalog.warehouse
    monkeypatch.setattr(cat, "project_root", str(tmp_dir))
    monkeypatch.setattr(cat, "_db_file", str(tmp_dir / "db"))
    ext = "pq" if fmt == "parquet" else "lance"
    d = tmp_dir / f"parts_{fmt}"
    d.mkdir()
    p1, p2 = d / f"part-1.{ext}", d / f"part-2.{ext}"
    _to(rv(id=[1, 2], val=["a", "b"], session=s).order_by("id"), fmt, p1)
    _to(rv(id=[3, 4, 5], val=["a", "b", "c"], session=s).order_by("id"), fmt, p2)
    os.utime(p1, (946684800, 946684800))

    read_spy = mocker.spy(arrow, "read_batches")
    with pytest.raises(DataChainParamsError, match="Conflicting dataset versions"):
        reg(f"single_{fmt}@1.0.0", p1, version="2.0.0", session=s)
    c_s = reg(
        f"single_{fmt}@2.0.0",
        p1,
        version="2.0.0",
        description="d",
        attrs=["t1"],
        session=s,
    )
    assert [c.args[1] for c in read_spy.call_args_list] == [20]
    assert (c_s.name, c_s.version) == (f"single_{fmt}", "2.0.0")
    assert c_s.order_by("id").to_list("id", "val") == [(1, "a"), (2, "b")]
    ds_s = cat.get_dataset(f"single_{fmt}", versions=["2.0.0"], include_preview=True)
    v_s = ds_s.get_version("2.0.0")
    assert (ds_s.description, ds_s.attrs) == ("d", ["t1"])
    assert (v_s.num_objects, v_s.size) == (2, 0)
    assert [r["id"] for r in v_s.preview] == [1, 2]
    assert [e["uri"] for e in v_s.storage["files"]] == [f"parts_{fmt}/part-1.{ext}"]
    assert wh.dataset_rows_count(ds_s, "2.0.0") == 2

    expected_rows = [(1, "a"), (2, "b"), (3, "a"), (4, "b"), (5, "c")]
    exp_uris = [f"parts_{fmt}/part-1.{ext}", f"parts_{fmt}/part-2.{ext}"]
    dups = [str(p2), f"{d}/./part-1.{ext}", f"{d}/*.{ext}"]
    for tag, src in (("dir", d), ("glob", f"{d}/part-{{1..2}}.{ext}"), ("dup", dups)):
        c_dir = reg(f"{tag}_{fmt}", src, session=s)
        assert c_dir.order_by("id").to_list("id", "val") == expected_rows
        v = cat.get_dataset(f"{tag}_{fmt}", versions=["1.0.0"]).get_version("1.0.0")
        assert v.num_objects == 5 and [e["uri"] for e in v.storage["files"]] == exp_uris
        assert all(e["etag"] and "md5" not in e for e in v.storage["files"])

    for reg_name, reg_ver in (
        (f"single_{fmt}", "2.0.0"),
        (f"dir_{fmt}", "1.0.0"),
        (f"glob_{fmt}", "1.0.0"),
        (f"dup_{fmt}", "1.0.0"),
    ):
        reg_ds = cat.get_dataset(reg_name, versions=[reg_ver])
        assert not wh.has_table(wh.dataset_table_name(reg_ds, reg_ver))
    assert not wh.db.list_tables(pattern=f"{wh.DATASET_SOURCE_TABLE_PREFIX}%")
    assert cat.listings() == []

    (d / ".DS_Store").write_bytes(b"junk")
    (stg := d / ".datachain-staging-123").mkdir()
    (stg / "data").write_bytes(b"staging")
    for src in (stg, stg / "data"):
        with pytest.raises(FileNotFoundError, match="No files found"):
            reg("staging", src, session=s)
    assert ".datachain-staging-123" not in str(
        dc.read_storage(d, session=s).to_values("file.path")
    )
    c_clean = reg(f"clean_dir_{fmt}", d, session=s)
    assert c_clean.order_by("id").to_list("id", "val") == expected_rows


@skip_if_not_sqlite
@pytest.mark.parametrize("fmt", ["parquet", "lance"])
def test_register_glob_reads_only_first_file_for_preview(
    tmp_dir, test_session, mocker, fmt
):
    table = pa.table({"id": list(range(45)), "score": [float("nan"), None, *range(43)]})
    for i in range(2):
        opts = {"row_group_size": 20} if fmt == "parquet" else {}
        _write_raw(tmp_dir / f"part-{i}.{fmt}", table, fmt, **opts)
    opened = mocker.spy(arrow, "file_dataset")
    scans = mocker.spy(arrow, "read_batches")
    ch = reg("glob_preview", f"{tmp_dir}/part-*.{fmt}", session=test_session)
    reads = [
        c.args[0].name
        for c in opened.call_args_list
        if not c.kwargs.get("metadata_only")
    ]
    assert reads == [f"part-0.{fmt}"]
    assert scans.call_count == 1
    ds, nrows = scans.call_args.args
    assert nrows == 20
    if fmt == "parquet":
        assert [g.id for g in next(ds.get_fragments()).row_groups] == [0]
    assert [r["id"] for r in assert_registered_preview(ch)] == list(range(20))


@skip_if_not_sqlite
def test_register_rechecks_pin_for_preview(tmp_dir, test_session, monkeypatch):
    path = tmp_dir / "changed.parquet"
    pq.write_table(pa.table({"id": [1]}), path)
    schemas = arrow.schemas_from_files

    def replace_after_schema(*args, **kwargs):
        resolved = schemas(*args, **kwargs)
        pq.write_table(pa.table({"id": [2, 3]}), path)
        return resolved

    monkeypatch.setattr(arrow, "schemas_from_files", replace_after_schema)
    with pytest.raises(FileNotFoundError, match="changed"):
        reg("changed", path, session=test_session)
    with pytest.raises(DatasetNotFoundError):
        test_session.catalog.get_dataset(
            "changed", versions=None, include_incomplete=True
        )


@skip_if_not_sqlite
def test_register_dataset_reads_struct_parquet_of_format_3(tmp_dir, test_session):
    path = tmp_dir / "v3.parquet"
    chain = rv(id=[1, 2], inner=[InnerModel(x=i) for i in (1, 2)], session=test_session)
    chain.to_parquet(path)
    nest_parquet(path)
    assert pa.types.is_struct(pq.read_schema(path).field("inner").type)

    reg("v3", path, session=test_session)
    read = rd("v3", session=test_session)
    assert read.order_by("id").to_list() == chain.order_by("id").to_list()
    assert read.filter(C("inner.x") == 2).to_values("id") == [2]


@skip_if_not_sqlite
def test_register_dataset_lance_table_pinned_by_read_option(
    tmp_dir, test_session, monkeypatch, mocker
):
    import lance

    s, cat = test_session, test_session.catalog
    monkeypatch.setattr(cat, "project_root", str(tmp_dir))
    monkeypatch.setattr(cat, "_db_file", str(tmp_dir / "db"))

    t_dir = tmp_dir / "reg_table.lance"
    t1 = pa.table({"id": [1, 2], "val": ["a", "b"]})
    t2 = pa.table({"id": [3, 4, 5], "val": ["c", "d", "e"]})
    lds = lance.write_dataset(t1, t_dir)
    lds.tags.create("v1_tag", 1)
    lance.write_dataset(t2, t_dir, mode="overwrite", max_rows_per_file=2)

    c_lat = reg("tbl_latest", t_dir, session=s)
    c_v1 = reg("tbl_v1", t_dir, lance_version=1, session=s)
    c_tag = reg("tbl_tag", t_dir, version="2.0.0", lance_version="v1_tag", session=s)
    lance.write_dataset(pa.table({"id": [99], "val": ["z"]}), t_dir, mode="overwrite")

    v_lat = cat.get_dataset("tbl_latest", versions=["1.0.0"]).get_version("1.0.0")
    v_v1 = cat.get_dataset("tbl_v1", versions=["1.0.0"]).get_version("1.0.0")
    assert v_lat.storage["table"]["uri"] == "reg_table.lance"
    assert (v_lat.storage["table"]["version"], v_lat.num_objects) == (2, 3)
    assert (v_v1.storage["table"]["version"], v_v1.num_objects) == (1, 2)
    assert c_tag.version == "2.0.0"
    for ch_lat in (c_lat, rd("tbl_latest", session=s)):
        assert ch_lat.order_by("id").to_list("id", "val") == [
            (3, "c"),
            (4, "d"),
            (5, "e"),
        ]
    for ch_v1 in (c_v1, c_tag, rd("tbl_v1", session=s)):
        assert ch_v1.order_by("id").to_list("id", "val") == [(1, "a"), (2, "b")]
    for ch_t, ids in ((c_lat, [3, 4, 5]), (c_v1, [1, 2])):
        assert [r["id"] for r in assert_registered_preview(ch_t)] == ids

    from lance.fragment import LanceFragment

    lance.write_dataset(
        pa.table({"id": range(60)}), t_dir, mode="overwrite", max_rows_per_file=25
    )
    scanner = mocker.spy(LanceFragment, "scanner")
    first_fragment = reg("fragment_preview", t_dir, session=s)
    assert [c.kwargs["limit"] for c in scanner.call_args_list] == [20]
    assert [r["id"] for r in assert_registered_preview(first_fragment)] == list(
        range(20)
    )

    dc_tbl = tmp_dir / "dc_tbl.lance"
    rv(p=[InnerModel(x=10)], s=["ok"], session=s).to_lance(dc_tbl)
    c_dc = reg("reg_dc_tbl", dc_tbl, session=s)
    assert c_dc.to_list("p", "s") == [(InnerModel(x=10), "ok")]
    lance.dataset(dc_tbl).add_columns({"z": "cast(1 as bigint)"})
    c_mut = reg("reg_dc_mut", dc_tbl, session=s)
    assert c_mut.to_list("p.x", "s", "z") == [(10, "ok", 1)]
    assert rd("reg_dc_mut", session=s).to_list("p.x", "z") == [(10, 1)]
    _to(rv(id=[1], session=s), "lance", p1 := tmp_dir / "standalone.lance")
    with pytest.raises(DatasetPrepareError, match="not a Lance table"):
        reg("not_tbl_ver", p1, lance_version=1, session=s)
    for bad in (True, 1.5):
        with pytest.raises(DataChainParamsError, match="lance_version"):
            reg("bad_ver", t_dir, lance_version=bad, session=s)


@skip_if_not_sqlite
@pytest.mark.parametrize("fmt", ["parquet", "lance"])
def test_register_dataset_third_party_schemas_and_validation(
    tmp_dir, test_session, monkeypatch, fmt
):
    s, cat = test_session, test_session.catalog
    p1, p2 = tmp_dir / f"tp1.{fmt}", tmp_dir / f"tp2.{fmt}"
    t1 = pa.table({"id": pa.array([1, 2], pa.int64()), "name": ["x", "y"]})
    _write_raw(p1, t1, fmt)
    _write_raw(p2, pa.table({"id": pa.array([3], pa.int64()), "name": ["z"]}), fmt)

    d_sch = {"id": int, "name": str}
    forms = [("i", None), ("d", d_sch), ("m", ItemModel), ("s", ["id", "name"])]
    for tag, sch in forms:
        ch = reg(f"tp_{tag}_{fmt}", [p1, p2], schema=sch, session=s)
        assert ch.order_by("id").to_list("id", "name") == [(1, "x"), (2, "y"), (3, "z")]
    v_dict = cat.get_dataset(f"tp_d_{fmt}", versions=["1.0.0"]).get_version("1.0.0")
    assert not v_dict.schema["id"].dc_nullable and not v_dict.schema["name"].dc_nullable

    p_camel, p_struct = tmp_dir / f"camel.{fmt}", tmp_dir / f"struct.{fmt}"
    p_empty, p_reord = tmp_dir / f"tp_empty.{fmt}", tmp_dir / f"tp_reord.{fmt}"
    _write_raw(p_camel, pa.table({"FooBar": pa.array([7, 8], pa.int64())}), fmt)
    c_camel = reg(f"camel_{fmt}", p_camel, schema=CamelModel, session=s)
    assert c_camel.select("FooBar").to_values("FooBar") == [7, 8]

    st_arr = pa.array([None, {"x": 3}], pa.struct([("x", pa.int64())]))
    _write_raw(p_struct, pa.table({"s": st_arr}), fmt)
    c_struct = reg(f"struct_{fmt}", p_struct, session=s)
    assert unwrap_optional(c_struct.signals_schema.values["s"])[1]
    assert [r.x if r else None for r in c_struct.to_values("s")] == [None, 3]

    _write_raw(p_empty, t1.slice(0, 0), fmt)
    c_empty = reg(f"tp_empty_{fmt}", p_empty, session=s)
    assert (c_empty.count(), c_empty.to_list()) == (0, [])
    assert assert_registered_preview(c_empty) == []

    _write_raw(p_reord, pa.table({"name": ["z"], "id": pa.array([3], pa.int64())}), fmt)
    p_dc1, p_dc2 = tmp_dir / f"dc1.{fmt}", tmp_dir / f"dc2.{fmt}"
    _to(rv(p=[InnerModel(x=1)], m=[{"a": 1}], session=s), fmt, p_dc1)
    _to(rv(p=[InnerModel(x=2)], m=[{"a": "s"}], session=s), fmt, p_dc2)
    p_c1, p_c2, p_c3 = (
        tmp_dir / f"c1.{fmt}",
        tmp_dir / f"c2.{fmt}",
        tmp_dir / f"c3.{fmt}",
    )
    _write_raw(p_c1, pa.table({"Sys": [1]}), fmt)
    _write_raw(p_c2, pa.table({"sys_rand": [1], "Sys Rand": [2]}), fmt)
    _write_raw(p_c3, pa.table({"sys__foo": [1], "x": [2]}), fmt)
    for bad_f in ([p1, p_reord], [p_dc1, p_dc2], [p_dc1, p1], p_c1, p_c2, p_c3):
        with pytest.raises(DatasetPrepareError):
            reg(f"bad_f_{fmt}", bad_f, session=s)
    p_t2 = tmp_dir / f"tp_t2.{fmt}"
    _write_raw(p_t2, pa.table({"id": ["a"], "name": ["z"]}), fmt)
    with pytest.raises(DatasetPrepareError, match=r"int64.*string"):
        reg(f"bad_type_{fmt}", [p1, p_t2], session=s)

    for target, bad_sch in (
        (p1, {"a": int, "name": str}),
        (p1, ["a", "name"]),
        (p1, {"name": str, "id": int}),
        (p1, {"id": int}),
        (p1, {"id": str, "name": str}),
        (p_dc1, {"p": BadLeafModel, "m": dict}),
        (p_dc1, {"p": MissingLeafModel, "m": dict}),
    ):
        with pytest.raises(DatasetPrepareError):
            reg(f"bad_sch_{fmt}", target, schema=bad_sch, session=s)

    if fmt == "parquet":
        m_col = pa.array([[("k", "v")]], pa.map_(pa.string(), pa.string()))
        st_t, null_x = (
            pa.struct([("x", pa.int64())]),
            pa.table({"x": pa.array([None, 1], pa.int64())}),
        )
        p_st_ok = tmp_dir / "st_ok.parquet"
        pq.write_table(pa.table({"s": pa.array([{"x": 1}], st_t)}), p_st_ok)
        assert [
            r.x
            for r in reg(
                "ok_st", p_st_ok, schema={"s": InnerModel}, session=s
            ).to_values("s")
        ] == [1]
        for fname, tbl, w_kw, sch_bad in (
            ("map.parquet", pa.table({"m": m_col}), {}, {"m": dict[int, int]}),
            ("nulls.parquet", null_x, {}, {"x": int}),
            ("nostat.parquet", null_x, {"write_statistics": False}, {"x": int}),
            (
                "st_null.parquet",
                pa.table({"s": pa.array([{"x": None}], st_t)}),
                {},
                {"s": InnerModel},
            ),
            (
                "dot_null.parquet",
                pa.table({"a.b": pa.array([1, None], pa.int64()), "a": [1, 2]}),
                {},
                {"a_b": int, "a": int},
            ),
        ):
            pq.write_table(tbl, p_bad := tmp_dir / fname, **w_kw)
            with pytest.raises(DatasetPrepareError):
                reg("bad_pq", p_bad, schema=sch_bad, session=s)
        assert reg(
            "ok_nostat",
            tmp_dir / "nostat.parquet",
            schema={"x": int | None},
            session=s,
        ).to_values("x") == [None, 1]

    for bad_kw in (
        {"output": {"id": int}},
        {"nrows": 5},
        {"delimiter": ","},
        {"header": False},
        {"update_version": "bogus"},
        {"format": "json"},
        {"schema": 123},
        {"table": False},
    ):
        with pytest.raises(DataChainParamsError):
            reg(f"bad_kw_{fmt}", p1, session=s, **bad_kw)
    with pytest.raises(DatasetNotFoundError):
        cat.get_dataset(f"bad_kw_{fmt}", versions=None, include_incomplete=True)
    with pytest.raises(FileNotFoundError):
        reg(f"no_files_{fmt}", tmp_dir / f"nonexistent_*.{fmt}", session=s)
    with pytest.raises(DatasetInvalidVersionError):
        reg(f"tp_m_{fmt}@1.0.0", p1, session=s)

    with monkeypatch.context() as m:
        m.setenv("DATACHAIN_IS_STUDIO", "True")
        with pytest.raises(DataChainParamsError, match="with this metastore"):
            reg(f"studio_local_{fmt}", p1, session=s)


@skip_if_not_sqlite
@pytest.mark.parametrize("fmt", ["parquet", "lance"])
def test_register_dataset_sys_id_and_per_file_sys_rand_pushdown(
    tmp_dir, test_session, mocker, fmt
):
    s = test_session
    src_c = rv(x=list(range(1, 21)), session=s).persist().filter(C("x").in_([10, 20]))
    exp_c = sorted(src_c.settings(sys=True).to_list("sys.id", "sys.rand", "x"))
    p_custom = tmp_dir / f"custom_sys.{fmt}"
    _to(src_c.settings(sys=True), fmt, p_custom)
    c_c = reg(f"custom_sys_{fmt}", p_custom, session=s)
    assert sorted(c_c.settings(sys=True).to_list("sys.id", "sys.rand", "x")) == exp_c
    assert_registered_preview(c_c)

    if fmt == "parquet":
        rows = pa.table(
            {"sys.id": range(1, 23), "sys.rand": [*range(20), None, 21], "x": range(22)}
        )
        rows = rows.replace_schema_metadata(pq.read_schema(p_custom).metadata)
        pq.write_table(rows, p_custom)
        mixed = reg("partial_sys", p_custom, session=s)
        assert [r["sys__rand"] for r in assert_registered_preview(mixed)] == list(
            range(20)
        )

    p_tp = tmp_dir / f"tp_sys.{fmt}"
    _write_raw(
        p_tp, pa.table({"sys_id": [10, 10], "sys_rand": [101, 102], "x": [3, 4]}), fmt
    )
    with pytest.raises(DatasetPrepareError, match="invalid or collide"):
        reg(f"tp_sys_{fmt}", p_tp, session=s)
    p_norm = tmp_dir / f"tp_norm.{fmt}"
    _write_raw(p_norm, pa.table({"Score Id": [101, 102], "x": [3, 4]}), fmt)
    c_tp = reg(f"tp_norm_{fmt}", p_norm, session=s)
    assert c_tp.filter(C("score_id") == 101).to_list("score_id", "x") == [(101, 3)]

    xs_w, xs_wo = list(range(8)), list(range(10, 18))
    ch_w = rv(x=xs_w, y=[f"w{i}" for i in xs_w], z=xs_w, session=s).save(f"src_w_{fmt}")
    stored_rands = dict(ch_w.settings(sys=True).to_list("x", "sys.rand"))
    ch_wo = rv(x=xs_wo, y=[f"n{i}" for i in xs_wo], z=xs_wo, session=s)
    filter_spy = mocker.spy(arrow, "filter_batches")
    proj_spy = mocker.spy(ArrowGenerator, "narrow")

    sub = tmp_dir / f"mix_{fmt}"
    sub.mkdir()
    _to(ch_w.order_by("x").settings(sys=True), fmt, sub / f"a.{fmt}", chunk_size=2)
    _to(ch_wo.order_by("x").settings(sys=False), fmt, sub / f"b.{fmt}", chunk_size=2)
    ds = reg(f"mix_{fmt}", sub, session=s)
    derived = arrow.derive_sys_rand(
        np.array([(1 << ID_BITS) + r + 1 for r in range(len(xs_wo))], dtype=np.int64)
    ).to_pylist()
    expected = {x: (r + 1, stored_rands[x], f"w{x}") for r, x in enumerate(xs_w)} | {
        x: ((1 << ID_BITS) + r + 1, derived[r], f"n{x}") for r, x in enumerate(xs_wo)
    }
    exp_rows = sorted((x, *v) for x, v in expected.items())
    for ch_q in (ds, ds.select("x", "y")):
        got = ch_q.settings(sys=True).to_list("x", "sys.id", "sys.rand", "y")
        assert sorted(got) == exp_rows

    filter_spy.reset_mock()
    proj_spy.reset_mock()
    flt = ds.filter((C("x") == 6) | (C("x") == 15)).select("y").settings(sys=True)
    pushed = flt.to_list("sys.id", "sys.rand", "y")
    assert filter_spy.call_count == 2 and proj_spy.spy_return is not None
    assert list(proj_spy.spy_return.source.output.values) == ["sys", "x", "y"]
    assert sorted(pushed) == sorted([expected[6], expected[15]])


@pytest.mark.parametrize("cloud_type,version_aware", [("s3", True)], indirect=True)
@pytest.mark.parametrize("fmt", ["parquet", "lance"])
def test_register_dataset_s3_client_config_propagation(
    cloud_test_catalog_upload, monkeypatch, fmt
):
    ctc = cloud_test_catalog_upload
    s, cfg = ctc.session, dict(ctc.session.catalog.client_config)
    base = f"{ctc.src_uri}/reg_s3_{fmt}"
    u1, u2 = f"{base}/part-1.{fmt}", f"{base}/part-2.{fmt}"
    _to(rv(id=[1, 2], name=["a", "b"], session=s).order_by("id"), fmt, u1)
    _to(rv(id=[3], name=["c"], session=s).order_by("id"), fmt, u2)

    bare_cat = s.catalog.copy()
    bare_cat.client_config = {}
    b_s = s._with_catalog(bare_cat)
    chain = reg(
        f"s3_reg_{fmt}@1.2.0", f"{base}/*.{fmt}", session=b_s, client_config=cfg
    )
    assert chain.session.catalog.client_config.get("client_kwargs") == cfg.get(
        "client_kwargs"
    )
    assert chain.order_by("id").to_list("id", "name") == [(1, "a"), (2, "b"), (3, "c")]
    v = bare_cat.get_dataset(f"s3_reg_{fmt}", versions=["1.2.0"]).get_version("1.2.0")
    assert v.num_objects == 3 and [e["uri"] for e in v.storage["files"]] == [u1, u2]
    assert all(e["etag"] and e["version"] for e in v.storage["files"])
    if fmt == "parquet":
        src = rv(id=[1, 2, 3], name=["a", None, "a"], session=s)
        src.to_parquet(f"{base}/hive/", partition_cols=["name"])
        exp = sorted(src.to_list("id", "name"))
        hive = reg("s3_hive", f"{base}/hive/", session=s)
        assert sorted(hive.to_list("id", "name")) == exp
        assert sorted(hive.filter(C("name") == "a").to_values("id")) == [1, 3]
        cached = rd("s3_hive", session=s, settings={"cache": True})
        assert [sorted(cached.to_list("id", "name")) for _ in "ab"] == [exp, exp]

    _to(rv(id=[9], name=["z"], session=s), fmt, u1)
    with monkeypatch.context() as m:
        m.setattr(ClientS3, "clean_s3_version", staticmethod(lambda _v: ""))
        with pytest.raises(FileNotFoundError):
            rd(f"s3_reg_{fmt}", version="1.2.0", session=s).to_list()

    s.catalog.get_client(u1).fs.rm(u1)
    assert reg(f"latest_{fmt}", f"{base}/part-*.{fmt}", session=s).to_values("id") == [
        3
    ]
    assert sorted(chain.to_values("id")) == [1, 2, 3]


@pytest.mark.parametrize("fmt", ["parquet", "lance"])
def test_register_dataset_hf_revision_pinning_and_read_immutability(
    tmp_dir, test_session, hub, fmt
):
    s, cat = test_session, test_session.catalog
    p1_v1, p2_v1, p1_v2 = (
        tmp_dir / f"hf1_v1.{fmt}",
        tmp_dir / f"hf2_v1.{fmt}",
        tmp_dir / f"hf1_v2.{fmt}",
    )
    _to(rv(id=[1, 2], val=["a", "b"], session=s).order_by("id"), fmt, p1_v1)
    _to(rv(id=[3], val=["c"], session=s).order_by("id"), fmt, p2_v1)
    _to(rv(id=[9], val=["z"], session=s).order_by("id"), fmt, p1_v2)
    b1_v1, b2_v1, b1_v2 = p1_v1.read_bytes(), p2_v1.read_bytes(), p1_v2.read_bytes()
    c1, c2 = "1" * 40, "2" * 40
    k1, k2 = f"data/s1/part-1.{fmt}", f"data/s2/part-2.{fmt}"
    hub.commit(c1, {k1: b1_v1, k2: b2_v1}, "main", "v1")
    hub.commit(c2, {f"{k1}/c.{fmt}": b1_v2, k2: b1_v2}, "v2")

    def move_branch(request):
        if f"/tree/{c1}/data" in request.url.path:
            hub.refs["main"] = c2

    hub.intercept = move_branch
    u1, u2 = f"hf://org/repo/{k1}", f"hf://org/repo/{k2}"
    ch = reg(
        f"hf_ds_{fmt}",
        [
            f"hf://models/org/repo/{k1}",
            f"hf://org/repo@main/{k1}",
            f"hf://org/repo/data/*/*.{fmt}",
        ],
        anon=True,
        session=s,
    )
    v = cat.get_dataset(f"hf_ds_{fmt}", versions=["1.0.0"]).get_version("1.0.0")
    assert v.num_objects == 3
    assert v.storage["files"] == [
        {"uri": u1, "etag": f"blob-1111-{k1}", "version": c1, "size": len(b1_v1)},
        {"uri": u2, "etag": f"blob-1111-{k2}", "version": c1, "size": len(b2_v1)},
    ]

    assert hub.refs["main"] == c2
    cat.cache.clear()
    hub.requests.clear()
    assert ch.order_by("id").to_list("id", "val") == [(1, "a"), (2, "b"), (3, "c")]
    cat.cache.clear()
    assert rd(f"hf_ds_{fmt}", session=s).order_by("id").to_list("id", "val") == [
        (1, "a"),
        (2, "b"),
        (3, "c"),
    ]
    opened_revs = {
        p.split("/resolve/")[1].split("/")[0] for p in hub.requests if "/resolve/" in p
    }
    assert opened_revs == {c1}

    two_pins = [f"hf://org/repo@v1/{k2}", f"hf://org/repo@v2/{k2}"]
    with pytest.raises(DataChainParamsError, match=f"{c1}.* and {c2}"):
        reg(f"hf_two_pins_{fmt}", two_pins, anon=True, session=s)
    same_pin = reg(f"hf_same_pin_{fmt}", [two_pins[0]] * 2, anon=True, session=s)
    assert same_pin.to_values("id") == [3]


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
def test_register_skips_hidden_segments_below_each_root(cloud_test_catalog_upload):
    ctc = cloud_test_catalog_upload
    root = f"{ctc.src_uri}/_inputs/.snapshots"
    client = ctc.catalog.get_client(root)
    for i, path in enumerate(
        ("a/ok", "a/_temporary/copy", ".ipynb_checkpoints/copy", "_meta")
    ):
        with client.fs.open(f"{root}/{path}.parquet", "wb") as stream:
            pq.write_table(pa.table({"x": [i, None]}), stream)
    for i, uri in enumerate(
        (root, f"{root}/**/*.parquet", [root, f"{root}/a/ok.parquet"])
    ):
        registered = reg(f"visible_{i}", uri, session=ctc.session)
        assert registered.signals_schema.values["x"] == int | None
        assert registered.settings(sys=True).order_by("sys.id").to_values("x") == [
            0,
            None,
        ]


@skip_if_not_sqlite
def test_register_and_read_respect_metastore_allows_local_storage(
    tmp_dir, test_session, monkeypatch
):
    from datachain.error import DataChainError

    path = tmp_dir / "local_ext.parquet"
    pq.write_table(pa.table({"x": [1, 2]}), path)
    reg("local_ext_ok", path, session=test_session)

    monkeypatch.setattr(test_session.catalog.metastore, "allows_local_storage", False)

    # Reject local registration before touching local discovery (nonexistent path).
    for target in (
        tmp_dir / "does_not_exist.parquet",
        (tmp_dir / "does_not_exist.parquet").as_uri(),
        "local:///does_not_exist.parquet",
    ):
        with pytest.raises(
            DataChainParamsError, match="Local storage is not supported"
        ):
            reg("local_ext_blocked", target, session=test_session)

    with pytest.raises(DataChainError, match="not accessible with this metastore"):
        dc.read_dataset("local_ext_ok", session=test_session).to_values("x")


@skip_if_not_sqlite
def test_register_multi_file_parquet_nullability_independent_of_order(
    tmp_dir, test_session
):
    req_tbl = pa.table(
        {"x": pa.array([1], type=pa.int64())},
        schema=pa.schema([pa.field("x", pa.int64(), nullable=False)]),
    )
    null_tbl = pa.table(
        {"x": pa.array([None], type=pa.int64())},
        schema=pa.schema([pa.field("x", pa.int64(), nullable=True)]),
    )
    for name, first, second in (
        ("req_first", req_tbl, null_tbl),
        ("null_first", null_tbl, req_tbl),
    ):
        d = tmp_dir / name
        d.mkdir()
        pq.write_table(first, d / "a.parquet")
        pq.write_table(second, d / "b.parquet")
        ch = reg(f"order_{name}", d, session=test_session)
        assert ch.signals_schema.values["x"] == int | None
        assert sorted(ch.to_values("x"), key=lambda v: (v is None, v)) == [1, None]


@skip_if_not_sqlite
def test_register_standalone_lance_file_rejects_narrowing_nullable_with_nulls(
    tmp_dir, test_session
):
    lance = pytest.importorskip("lance")
    s = test_session
    tbl = pa.table(
        {
            "x": pa.array([1, None], type=pa.int64()),
            "y": pa.array([10, 20], type=pa.int64()),
        }
    )
    lf = tmp_dir / "nullable.lance"
    with lance.file.LanceFileWriter(str(lf), tbl.schema) as w:
        w.write_batch(tbl)

    with pytest.raises(DatasetPrepareError, match="x must be optional"):
        reg("bad_lance_file_req", lf, schema={"x": int, "y": int | None}, session=s)

    ok = reg("ok_lance_file_opt", lf, schema={"x": int | None, "y": int}, session=s)
    assert sorted(ok.to_list("x", "y"), key=lambda r: (r[0] is None, r[0])) == [
        (1, 10),
        (None, 20),
    ]

    lt = tmp_dir / "nullable_tbl.lance"
    lance.write_dataset(tbl, str(lt))
    with pytest.raises(DatasetPrepareError, match="x must be optional"):
        reg("bad_lance_tbl_req", lt, schema={"x": int, "y": int | None}, session=s)


@skip_if_not_sqlite
@pytest.mark.parametrize("fmt", ["parquet", "lance"])
def test_register_duplicate_stored_sys_id_synthesizes_unique_ids_preserving_rand(
    tmp_dir, test_session, fmt
):
    s = test_session
    seed = rv(x=["a", "b"], session=s).persist().settings(sys=True)
    seed_path = tmp_dir / f"seed.{fmt}"
    _to(seed, fmt, seed_path)

    if fmt == "parquet":
        meta = pq.read_schema(seed_path).metadata
        dup = pa.table(
            {
                "sys.id": pa.array([1, 1], type=pa.int64()),
                "sys.rand": pa.array([111, 222], type=pa.int64()),
                "x": ["a", "b"],
            }
        ).replace_schema_metadata(meta)
        dup_path = tmp_dir / "dup.parquet"
        pq.write_table(dup, dup_path)
    else:
        lance = pytest.importorskip("lance")
        raw_schema = lance.file.LanceFileReader(str(seed_path)).metadata().schema
        dup = pa.table(
            {
                "sys": [{"id": 1, "rand": 111}, {"id": 1, "rand": 222}],
                "x": ["a", "b"],
            },
            schema=raw_schema.remove_metadata(),
        )
        dup_path = tmp_dir / "dup.lance"
        with lance.file.LanceFileWriter(str(dup_path), dup.schema) as w:
            w.write_batch(dup)
            for k, v in (raw_schema.metadata or {}).items():
                w.add_schema_metadata(k.decode(), v.decode())

    registered = reg(f"dup_sys_{fmt}", dup_path, session=s)
    rows = (
        registered.settings(sys=True)
        .order_by("sys.id")
        .to_list("sys.id", "sys.rand", "x")
    )
    assert rows == [(1, 111, "a"), (2, 222, "b")]


@skip_if_not_sqlite
def test_register_multifragment_lance_duplicate_sys_id_with_limit_and_map(
    tmp_dir, test_session
):
    lance = pytest.importorskip("lance")
    s = test_session
    seed_tbl = tmp_dir / "seed.lance"
    rv(x=[1, 2], session=s).save("seed_ds", to=seed_tbl)
    raw_schema = lance.dataset(str(seed_tbl)).schema

    def write_dup_table(name: str, per_frag: int):
        path = tmp_dir / f"{name}.lance"
        for idx in range(2):
            frag = pa.table(
                {
                    "sys": [
                        {"id": i, "rand": i * 10 + idx} for i in range(1, per_frag + 1)
                    ],
                    "x": list(range(idx * per_frag + 1, (idx + 1) * per_frag + 1)),
                },
                schema=raw_schema,
            )
            lance.write_dataset(frag, str(path), mode="append" if idx else "create")
        return path

    # Two fragments each holding repeating stored sys.id 1..100.
    dup_tbl = write_dup_table("dup_multi", 100)
    assert len(lance.dataset(str(dup_tbl)).get_fragments()) == 2
    registered = reg("dup_multi_lance", dup_tbl, session=s)

    limited_rows = registered.limit(150).settings(sys=True).to_list("sys.id", "x")
    assert len(limited_rows) == 150
    assert len({row[0] for row in limited_rows}) == 150
    assert sorted(row[1] for row in limited_rows) == list(range(1, 151))

    mapped_rows = (
        registered.limit(150)
        .map(y=lambda x: x * 2, output={"y": int})
        .to_list("x", "y")
    )
    assert len(mapped_rows) == 150
    assert sorted(mapped_rows) == [(x, x * 2) for x in range(1, 151)]

    # Also verify _external_preview keeps unique sys__id across multi-fragment Lance.
    reg("dup_preview_lance", write_dup_table("dup_preview", 10), session=s)
    ds = s.catalog.get_dataset(
        "dup_preview_lance", versions=["1.0.0"], include_preview=True
    )
    preview = ds.get_version("1.0.0").preview
    assert preview is not None
    assert len(preview) == 20
    assert len({row["sys__id"] for row in preview}) == 20


@skip_if_not_sqlite
def test_register_nullable_hf_class_label_preserves_none(tmp_dir, test_session):
    datasets = pytest.importorskip("datasets")
    from datachain.lib.hf import HFClassLabel

    s = test_session
    features = datasets.Features(
        {
            "label": datasets.ClassLabel(names=["cat", "dog"]),
            "idx": datasets.Value("int64"),
        }
    )
    # Include None both inside the 20-row preview AND beyond row 20.
    labels = [0, None, 1] + [0] * 20 + [None, 1]
    ds = datasets.Dataset.from_dict(
        {"label": labels, "idx": list(range(len(labels)))}, features=features
    )
    p = tmp_dir / "hf_nullable.parquet"
    ds.to_parquet(str(p))

    registered = reg("hf_nullable_cls", p, session=s)
    assert registered.signals_schema.values["label"] == HFClassLabel | None
    rows = registered.order_by("idx").to_list("idx", "label")
    assert rows[0] == (0, HFClassLabel(string="cat", integer=0))
    assert rows[1] == (1, None)
    assert rows[2] == (2, HFClassLabel(string="dog", integer=1))
    assert rows[23] == (23, None)
    assert rows[24] == (24, HFClassLabel(string="dog", integer=1))


@skip_if_not_sqlite
@pytest.mark.parametrize("kind", ["table", "file"])
def test_register_lance_nested_struct_null_beyond_preview_rejected(
    tmp_dir, test_session, kind
):
    lance = pytest.importorskip("lance")

    class Mid(DataModel):
        x: int

    class Outer(DataModel):
        mid: Mid | None

    struct_type = pa.struct([("mid", pa.struct([("x", pa.int64())]))])
    # First 22 rows are valid (beyond 20-row preview), then a batch with mid=None
    # followed by mid={"x": None}.
    bad_vals = [{"mid": {"x": i}} for i in range(22)] + [
        {"mid": None},
        {"mid": {"x": None}},
    ]
    good_vals = [{"mid": {"x": i}} for i in range(22)] + [
        {"mid": None},
        {"mid": {"x": 99}},
    ]

    def _write(name: str, vals: list[dict]):
        tbl = pa.table({"outer": pa.array(vals, type=struct_type)})
        path = tmp_dir / f"{name}.lance"
        if kind == "table":
            lance.write_dataset(tbl, str(path))
        else:
            with lance.file.LanceFileWriter(str(path), tbl.schema) as w:
                w.write_batch(tbl)
        return path

    bad_path = _write(f"nested_bad_{kind}", bad_vals)
    with pytest.raises(DatasetPrepareError, match=r"outer\.mid\.x"):
        reg(
            f"nested_bad_ds_{kind}",
            bad_path,
            schema={"outer": Outer},
            session=test_session,
        )

    # When only optional mid is None and every non-null mid has non-null x, succeeds.
    good_path = _write(f"nested_good_{kind}", good_vals)
    ok = reg(
        f"nested_good_ds_{kind}",
        good_path,
        schema={"outer": Outer},
        session=test_session,
    )
    assert ok.count() == 24


@skip_if_not_sqlite
@pytest.mark.parametrize("fmt", ["parquet", "lance"])
def test_register_third_party_non_normalized_struct_fields_fresh_process_and_schema(
    tmp_dir, test_session, fmt
):
    from datachain.lib.model_store import ModelStore

    if fmt == "lance":
        lance = pytest.importorskip("lance")

    class CustomStruct(DataModel):
        b: int | None
        userid: int | None

    struct_type = pa.struct([("B", pa.int64()), ("UserID", pa.int64())])
    tbl = pa.table(
        {
            "s": pa.array(
                [{"B": 1, "UserID": 42}, {"B": 2, "UserID": 99}], type=struct_type
            ),
            "items": pa.array(
                [[{"B": 10, "UserID": 100}], [{"B": 20, "UserID": 200}]],
                type=pa.list_(struct_type),
            ),
        }
    )
    path = tmp_dir / f"non_norm_{fmt}.{fmt}"
    if fmt == "parquet":
        pq.write_table(tbl, path)
    else:
        lance.write_dataset(tbl, str(path))

    # 1. Inferred schema + simulated fresh-process ModelStore (no alias map).
    reg(f"non_norm_inferred_{fmt}", path, session=test_session)
    saved_models = {
        k: v
        for k, v in ModelStore.store.items()
        if any(p in k for p in ("ArrowDataModel_s", "ArrowDataModel_items"))
    }
    for k in saved_models:
        ModelStore.store.pop(k, None)
    try:
        fresh = rd(f"non_norm_inferred_{fmt}", session=test_session)
        rows = sorted(
            fresh.to_list("s", "items"),
            key=lambda r: (r[0].b, r[0].userid),
        )
        assert [(r[0].b, r[0].userid) for r in rows] == [(1, 42), (2, 99)]
        assert [[(it.b, it.userid) for it in r[1]] for r in rows] == [
            [(10, 100)],
            [(20, 200)],
        ]
    finally:
        ModelStore.store.update(saved_models)

    # 2. Explicit schema= with user DataModel for both struct and list<struct>.
    explicit = reg(
        f"non_norm_explicit_{fmt}",
        path,
        schema={"s": CustomStruct | None, "items": list[CustomStruct] | None},
        session=test_session,
    )
    exp_rows = sorted(
        explicit.to_list("s", "items"),
        key=lambda r: (r[0].b, r[0].userid),
    )
    assert exp_rows == [
        (CustomStruct(b=1, userid=42), [CustomStruct(b=10, userid=100)]),
        (CustomStruct(b=2, userid=99), [CustomStruct(b=20, userid=200)]),
    ]


@skip_if_not_sqlite
def test_register_hf_nested_struct_fresh_process_and_nullable_none(
    tmp_dir, test_session
):
    datasets = pytest.importorskip("datasets")
    from datachain.lib.hf import HFClassLabel
    from datachain.lib.model_store import ModelStore

    features = datasets.Features(
        {
            "idx": datasets.Value("int64"),
            "meta": {
                "Label": datasets.ClassLabel(names=["cat", "dog"]),
                "Sub": {"Score": datasets.Value("int64")},
            },
        }
    )
    metas = (
        [
            {"Label": 0, "Sub": {"Score": 5}},
            {"Label": None, "Sub": None},
            None,
            {"Label": 1, "Sub": {"Score": None}},
        ]
        + [{"Label": 0, "Sub": {"Score": 1}}] * 20
        + [{"Label": None, "Sub": {"Score": 9}}, {"Label": 1, "Sub": {"Score": 7}}]
    )
    ds = datasets.Dataset.from_dict(
        {"idx": list(range(len(metas))), "meta": metas},
        features=features,
    )
    p = tmp_dir / "hf_nested_nullable.parquet"
    ds.to_parquet(str(p))

    reg("hf_nested_ds", p, session=test_session)
    # Simulate fresh process by evicting generated HFDataModel_* from ModelStore.
    evicted = {k: v for k, v in ModelStore.store.items() if "HFDataModel_" in k}
    for k in evicted:
        ModelStore.store.pop(k, None)
    try:
        fresh = rd("hf_nested_ds", session=test_session)
        rows = fresh.order_by("idx").to_list("idx", "meta")
        assert rows[0][1].label == HFClassLabel(string="cat", integer=0)
        assert rows[0][1].sub.score == 5
        assert rows[1][1].label is None
        assert rows[1][1].sub is None
        assert rows[2][1] is None
        assert rows[3][1].label == HFClassLabel(string="dog", integer=1)
        assert rows[3][1].sub.score is None
        assert rows[24][1].label is None
        assert rows[24][1].sub.score == 9
        assert rows[25][1].label == HFClassLabel(string="dog", integer=1)
        assert rows[25][1].sub.score == 7
    finally:
        ModelStore.store.update(evicted)


@skip_if_not_sqlite
def test_register_lance_table_single_element_list_and_reject_mixed(
    tmp_dir, test_session
):
    lance = pytest.importorskip("lance")
    s = test_session
    tbl = tmp_dir / "one_elem.lance"
    lance.write_dataset(pa.table({"x": [1, 2]}), str(tbl), mode="create")
    lance.write_dataset(pa.table({"x": [10]}), str(tbl), mode="overwrite")
    assert lance.dataset(str(tbl)).version == 2

    registered = reg("lance_list_local", [tbl], session=s)
    v = s.catalog.get_dataset("lance_list_local", versions=["1.0.0"]).get_version(
        "1.0.0"
    )
    assert "table" in v.storage and v.storage["table"]["version"] == 2
    assert registered.to_values("x") == [10]

    other_pq = tmp_dir / "other.parquet"
    pq.write_table(pa.table({"x": [99]}), other_pq)
    with pytest.raises(DatasetPrepareError, match="Cannot combine a Lance table"):
        reg("lance_mixed", [tbl, other_pq], session=s)

    tbl2 = tmp_dir / "second.lance"
    lance.write_dataset(pa.table({"x": [20]}), str(tbl2), mode="create")
    with pytest.raises(DatasetPrepareError, match="Cannot combine a Lance table"):
        reg("lance_two", [tbl, tbl2], session=s)


@pytest.mark.parametrize("cloud_type,version_aware", [("s3", False)], indirect=True)
def test_register_s3_lance_table_single_element_list(
    cloud_test_catalog_upload, version_aware
):
    pytest.importorskip("lance")
    ctc = cloud_test_catalog_upload
    s, uri = ctc.session, f"{ctc.src_uri}/list_tbl.lance"
    rv(x=[1, 2], session=s).save("s3_src_tbl", to=uri)
    rv(x=[10], session=s).save("s3_src_tbl", to=uri)

    registered = reg("s3_lance_list", [uri], session=s)
    v = ctc.catalog.get_dataset("s3_lance_list", versions=["1.0.0"]).get_version(
        "1.0.0"
    )
    assert "table" in v.storage and v.storage["table"]["version"] == 2
    assert registered.to_values("x") == [10]

    other_uri = f"{ctc.src_uri}/other_s3.parquet"
    rv(x=[99], session=s).to_parquet(other_uri)
    with pytest.raises(DatasetPrepareError, match="Cannot combine a Lance table"):
        reg("s3_lance_mixed", [uri, other_uri], session=s)


@skip_if_not_sqlite
def test_register_hf_audio_parquet_decodes_physical_cell(tmp_dir, test_session):
    import io
    import struct
    import wave

    datasets = pytest.importorskip("datasets")
    from datachain.lib.hf import HFAudio

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(struct.pack("<4h", 0, 16384, -16384, 32767))
    wav_bytes = buf.getvalue()

    import json as std_json

    import pyarrow.parquet as pq

    features = datasets.Features(
        {"id": datasets.Value("int64"), "audio": datasets.Audio(decode=False)}
    )
    hf_meta = std_json.dumps({"info": {"features": features.to_dict()}}).encode()
    audio_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    schema = pa.schema(
        [("id", pa.int64()), ("audio", audio_type)],
        metadata={b"huggingface": hf_meta},
    )
    table = pa.table(
        {
            "id": pa.array([0, 1], type=pa.int64()),
            "audio": pa.array(
                [{"bytes": wav_bytes, "path": "clip.wav"}, None], type=audio_type
            ),
        },
        schema=schema,
    )
    p = tmp_dir / "hf_audio.parquet"
    pq.write_table(table, p)

    registered = reg("hf_audio_ds", p, session=test_session)
    rows = registered.order_by("id").to_list("id", "audio")
    assert rows[0][0] == 0
    assert isinstance(rows[0][1], HFAudio)
    assert rows[0][1].sampling_rate == 8000
    assert len(rows[0][1].array) == 4
    assert rows[1] == (1, None)


@skip_if_not_sqlite
def test_register_incompatible_hf_shards_rejected(tmp_dir, test_session):
    datasets = pytest.importorskip("datasets")

    s1 = tmp_dir / "shard_cls.parquet"
    s2 = tmp_dir / "shard_int.parquet"
    s3 = tmp_dir / "shard_cls_diff.parquet"

    datasets.Dataset.from_dict(
        {"label": [0, 1]},
        features=datasets.Features(
            {"label": datasets.ClassLabel(names=["cat", "dog"])}
        ),
    ).to_parquet(str(s1))
    datasets.Dataset.from_dict(
        {"label": [0, 1]},
        features=datasets.Features({"label": datasets.Value("int64")}),
    ).to_parquet(str(s2))
    datasets.Dataset.from_dict(
        {"label": [0, 1]},
        features=datasets.Features(
            {"label": datasets.ClassLabel(names=["dog", "cat"])}
        ),
    ).to_parquet(str(s3))

    with pytest.raises(DatasetPrepareError, match="Hugging Face features"):
        reg("bad_hf_cls_vs_int", [s1, s2], session=test_session)
    with pytest.raises(DatasetPrepareError, match="Hugging Face features"):
        reg("bad_hf_cls_names", [s1, s3], session=test_session)


@skip_if_not_sqlite
def test_register_local_pin_uses_atomic_fd_stat_and_hash(
    tmp_dir, test_session, monkeypatch
):
    import os

    from datachain.lib import external_storage as ext_storage
    from datachain.lib.dc import register as reg_mod

    p = tmp_dir / "swap.parquet"
    pq.write_table(pa.table({"x": [1]}), p)
    orig_bytes = p.read_bytes()
    orig_st = os.stat(p)

    # Replace file between discovery listing and _pin_files hashing.
    orig_stat_sha = ext_storage.stat_and_blob_sha1
    swapped = False

    def swap_before_hash(path: str):
        nonlocal swapped
        if not swapped and os.path.abspath(path) == os.path.abspath(str(p)):
            swapped = True
            pq.write_table(pa.table({"x": [999, 1000]}), p)
        return orig_stat_sha(path)

    monkeypatch.setattr(reg_mod, "stat_and_blob_sha1", swap_before_hash)
    registered = reg("atomic_pin_ds", p, session=test_session)
    assert sorted(registered.to_values("x")) == [999, 1000]

    # Restoring the original file (with its original size and mtime) must NOT fool
    # the stat cache into accepting it as the swapped file.
    p.write_bytes(orig_bytes)
    os.utime(p, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
    with pytest.raises(FileNotFoundError, match="changed"):
        rd("atomic_pin_ds", session=test_session).to_list()


@skip_if_not_sqlite
def test_register_rejects_mixed_datachain_and_plain_parquet(tmp_dir, test_session):
    mixed_dir = tmp_dir / "mixed_pq"
    mixed_dir.mkdir()
    rv(x=[1], session=test_session).to_parquet(mixed_dir / "a_dc.parquet")
    pq.write_table(pa.table({"x": [2]}), mixed_dir / "b_plain.parquet")

    with pytest.raises(
        DatasetPrepareError, match="Cannot mix files written by DataChain"
    ) as exc:
        reg("mixed_pq_ds", mixed_dir, session=test_session)
    assert "columns or output" not in str(exc.value)
