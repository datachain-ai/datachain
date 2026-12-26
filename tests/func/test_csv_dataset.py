from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

import pytest

import datachain as dc
from datachain import func
from datachain.cli.commands.datasets import print_dataset_description
from datachain.error import DatasetNotFoundError
from datachain.lib import arrow, csv_io
from datachain.lib.data_model import DataModel
from datachain.lib.dc import C, DatasetPrepareError
from datachain.lib.utils import DataChainParamsError
from tests.utils import assert_registered_preview, skip_if_not_sqlite

rv, rd, reg = dc.read_values, dc.read_dataset, dc.register_dataset


class ArmReq(DataModel):
    s: str
    b: bytes


class ArmAlt(DataModel):
    n: int


class SeqMap(DataModel):
    a: Sequence[float]
    m: Mapping[str, int]


class SeqBytes(DataModel):
    b: Sequence[bytes]


class BlobNote(DataModel):
    tag: str
    raw: bytes


class TagNote(DataModel):
    tag: str
    raw: str | ArmAlt
    scores: dict[str, int] | None = None


class TypedRow(DataModel):
    ZIP: str
    score: int | None
    tags: list[str] | None
    d: dict[str, int] | None
    raw: bytes
    ts: datetime | None
    req_s: str
    req_b: bytes


@skip_if_not_sqlite
@pytest.mark.parametrize("fmt", ["csv", "tsv"])
def test_csv_dataset_cell_reversibility_and_nested_compositions(
    tmp_dir, test_session, mocker, fmt
):
    s, cat = test_session, test_session.catalog
    ar, aa, tn, big_s = ArmReq, ArmAlt, TagNote, "a" * (3 << 20)
    b2 = [tn(tag="t2", raw="abc"), tn(tag="t3", raw="")]
    rows = [
        (0, "", b"", ar(s="", b=b""), [tn(tag="t0", raw="YWJj", scores={"abc": 1})]),
        (1, None, None, aa(n=7), []),
        (2, "a,b\tc", b"\xff\x00\xfe", None, b2),
        (3, "line1\nline2", b"5B\xcb", ar(s="NA", b=b"\x00"), []),
        (4, "NA", b"", aa(n=0), [tn(tag="t4", raw="1234", scores={"k": 9})]),
        (5, "null", None, ar(s="", b=b""), [tn(tag="t5", raw="null")]),
        (6, "nan", b"\xd7m\xf8", None, [tn(tag="t6", raw=aa(n=3))]),
        (7, "00123", b"ok", ar(s="x\ny", b=b"z"), [tn(tag="t7", raw="NULL")]),
        (8, big_s, b"big", None, []),
    ]
    u_t, b_t = ArmReq | ArmAlt | None, list[TagNote]
    edge_out = {"id": int, "s": str | None, "b": bytes | None, "u": u_t, "notes": b_t}
    cols = tuple(edge_out)
    in_cols = dict(zip(cols, map(list, zip(*rows, strict=True)), strict=True))
    edge_src = rv(**in_cols, output=edge_out, session=s).save(f"edge_wh_{fmt}")
    edge_src.order_by("id").save(f"e_{fmt}", to=tmp_dir / f"e.{fmt}", delimiter=";")
    for bad_out, bad_val in (
        ({"m": dict[str, bytes]}, {"m": [None]}),
        ({"m": dict[bytes, int]}, {"m": [None]}),
        ({"blobs": list[BlobNote]}, {"blobs": [[BlobNote(tag="t", raw=b"a")]]}),
    ):
        bad_ch = rv(**bad_val, output=bad_out, session=s)
        with pytest.raises(DataChainParamsError, match="bytes nested inside JSON"):
            bad_ch.save(f"bad_{fmt}", to=tmp_dir / f"bad.{fmt}")
    v_e = cat.get_dataset(f"e_{fmt}", versions=["1.0.0"]).get_version("1.0.0")
    assert v_e.storage["options"] == {"datachain_format_version": 2, "delimiter": ";"}

    edge_rd = rd(f"e_{fmt}", session=s)
    assert edge_rd.order_by("id").to_list(*cols) == rows

    other = rv(id=[0, 3, 99], tag=["z0", "z3", "z99"], session=s)
    m_ch = edge_rd.merge(other, on="id", inner=False).filter(C("id") < 2).order_by("id")
    res_m = [(0, "", b"", "z0"), (1, None, None, None)]
    assert m_ch.to_list("id", "s", "b", "tag") == res_m
    a_ch = edge_rd.filter(C("id") < 2).select("id", "s", "u")
    b_ch = edge_src.filter(C("id").in_([6, 7])).select("id", "s", "u")
    r0, r7 = (0, "", ar(s="", b=b"")), (7, "00123", ar(s="x\ny", b=b"z"))
    exp_u = [r0, (1, None, aa(n=7)), (6, "nan", None), r7]
    assert a_ch.union(b_ch).order_by("id").to_list("id", "s", "u") == exp_u
    assert b_ch.union(a_ch).order_by("id").to_list("id", "s", "u") == exp_u
    m_u = edge_rd.mutate(a=C("u.ArmAlt.n") + 1).filter(C("id") == 1)
    assert m_u.to_values("a") == [8]
    g_ch = edge_rd.group_by(cnt=func.count(), partition_by="u").order_by("cnt")
    assert g_ch.to_values("cnt") == [1, 1, 1, 1, 2, 3]
    g_path = tmp_dir / f"g.{fmt}"
    derive = mocker.spy(arrow, "derive_sys_rand")
    g_saved = g_ch.save(f"g_{fmt}", to=g_path, chunk_size=2)
    assert [call.args[0] for call in derive.call_args_list] == [[1, 2], [3, 4], [5, 6]]
    assert (
        g_path.read_text()
        .splitlines()[0]
        .startswith(
            '"sys.id"\t"sys.rand"\t' if fmt == "tsv" else '"sys.id","sys.rand",'
        )
    )
    assert g_saved.settings(sys=True).to_values("sys.id") == list(range(1, 7))
    dt_src = rv(
        m=[{datetime(2023, 1, 1, tzinfo=UTC): 1}],
        output={"m": dict[datetime, int]},
        session=s,
    )
    dt_ch = dt_src.save(f"dt_map_{fmt}", to=tmp_dir / f"dt_map.{fmt}")
    exp_dt = [{"2023-01-01T00:00:00Z": 1}]
    assert dt_ch.to_values("m") == dt_src.to_values("m") == exp_dt
    w1 = func.window(partition_by="u.ArmReq.s", order_by="id")
    w2 = func.window(partition_by=C("u__ArmReq__s"), order_by="id", desc=True)
    r1, r2 = func.row_number().over(w1), func.row_number().over(w2)
    w_ch = edge_rd.mutate(r1=r1, r2=r2).filter(C("id").in_([0, 5])).order_by("id")
    assert w_ch.to_list("id", "r1", "r2") == [(0, 1, 2), (5, 2, 1)]


@skip_if_not_sqlite
def test_register_dataset_csv_tsv_options_leading_nulls_and_unknown_count(  # noqa: PLR0915
    tmp_dir, test_session, capsys
):
    s, cat, wh = test_session, test_session.catalog, test_session.catalog.warehouse
    t1, t2 = datetime(2024, 1, 2, tzinfo=UTC), datetime(2024, 6, 7, 8, 9, tzinfo=UTC)
    pad = "x" * 5200
    r_pad = f',,"[""a""]","{{""k"":1}}",1234,2024-01-02T00:00:00Z,{pad},""'
    h_row = "ZIP,score,tags,d,raw,ts,req_s,req_b"
    q_row = '"quote_empty","","","","","2024-01-02T00:00:00Z","",""'
    l_row = '00999,42,"[""x"",""y""]","{""k"":7}",/wD+,2024-06-07 08:09:00,NA,""'
    lines = [h_row, *(f"00{i}{r_pad}" for i in range(210)), q_row, l_row]
    (p_csv := tmp_dir / "typed.csv").write_text("\n".join(lines) + "\n")
    ch = reg("typed_csv", p_csv, schema=TypedRow, session=s)
    assert len(assert_registered_preview(ch)) == 20
    ds_rec = cat.get_dataset("typed_csv", versions=["1.0.0"])
    assert (
        ds_rec.get_version("1.0.0").num_objects,
        wh.dataset_rows_count(ds_rec, "1.0.0"),
    ) == (None, None)
    print_dataset_description(dc.describe("typed_csv", session=s))
    assert "Rows: unknown\n" in capsys.readouterr().out and ch.count() == 212
    assert ch.select("ZIP").filter(C("ZIP") == "00999").to_values("ZIP") == ["00999"]
    c_names = tuple(TypedRow.model_fields)
    sub = ch.filter(C("ZIP").in_(["000", "quote_empty", "00999"])).order_by("ZIP")
    r_0 = ("000", None, ["a"], {"k": 1}, b"\xd7m\xf8", t1, pad, b"")
    r_9 = ("00999", 42, ["x", "y"], {"k": 7}, b"\xff\x00\xfe", t2, "NA", b"")
    r_q = ("quote_empty", None, None, None, b"", t1, "", b"")
    assert sub.to_list(*c_names) == [r_0, r_9, r_q]
    exp_1 = [(1, None), (2, ""), (3, None)]
    for hdr, body in ((True, 'v\n\n""\n\n'), (False, '\n""\n\n')):
        (p_one := tmp_dir / f"one_{hdr}.csv").write_text(body)
        c1 = reg(f"one_{hdr}", p_one, header=hdr, schema={"v": str | None}, session=s)
        assert c1.settings(sys=True).to_list("sys.id", "v") == exp_1
    s_vals = [None, "", "A", None]
    rv(v=s_vals, output={"v": str | None}, session=s).save("s1", to=tmp_dir / "s1.csv")
    assert rd("s1", session=s).order_by("sys.id").to_values("v") == s_vals
    dc.delete_dataset("s1", session=s)
    assert (tmp_dir / "s1.csv").exists()
    (d := tmp_dir / "parts_csv").mkdir()
    (d / "p1.csv").write_text("1;001\n2;002\n")
    (d / "p2.csv").write_text("3;003\n")
    nh_s = {"id": int, "c": str}
    ch_nh = reg("nh", f"{d}/*.csv", header=False, delimiter=";", schema=nh_s, session=s)
    v_nh = cat.get_dataset("nh", versions=["1.0.0"]).get_version("1.0.0")
    assert v_nh.storage["options"] == {"delimiter": ";", "header": False}
    exp_nh = [(1, "001"), (2, "002"), (3, "003")]
    assert (v_nh.num_objects, ch_nh.order_by("id").to_list("id", "c")) == (None, exp_nh)
    (p_norm := tmp_dir / "norm.csv").write_text("ZIP Code\n007\n")
    c_norm = reg("norm_csv", p_norm, schema={"zip_code": str}, session=s)
    assert c_norm.to_values("zip_code") == ["007"]
    (p_tsv := tmp_dir / "infer.tsv").write_text("id\tname\n10\talice\n20\tbob\n")
    c_tsv = reg("infer_tsv", p_tsv, session=s)
    assert [r["name"] for r in assert_registered_preview(c_tsv)] == ["alice", "bob"]
    assert c_tsv.to_list("id", "name") == [(10, "alice"), (20, "bob")]

    def bad_csv(fname, data, exc, match, *schemas):
        p = tmp_dir / fname
        p.write_bytes(data) if isinstance(data, bytes) else p.write_text(data)
        for sch in schemas or (None,):
            with pytest.raises(exc, match=match):
                reg(f"bad_{p.stem}", p, schema=sch, session=s)
        return p

    bad_sch = {"id": int, "b": bytes, "d": dict}
    p_bad = bad_csv(
        "bad_cells.csv",
        "id,b,d\n1,!!!!,[]\n",
        ValueError,
        r"bad_cells\.csv.*'b'",
        bad_sch,
    )
    with pytest.raises(DatasetNotFoundError):
        cat.get_dataset("bad_bad_cells", versions=None, include_incomplete=True)
    (first_file := tmp_dir / "a.csv").write_text("id,b,d\n" + "0,,{}\n" * 13)
    p_bad.write_text("id,b,d\n" + "0,,{}\n" * 7 + "1,!!!!,[]\n")
    ch_bad = reg("bad_c", [p_bad, first_file], schema=bad_sch, session=s)
    assert ch_bad.select("id").filter(C("id") == 1).to_values("id") == [1]
    for col in ("b", "d"):
        with pytest.raises(Exception, match=rf"bad_cells\.csv.*'{col}'"):
            ch_bad.select(col).to_list()
    bad_csv(
        "req_n.csv",
        "id,n\n1,\n",
        ValueError,
        r"req_n\.csv.*'n'.*Null value",
        {"id": int, "n": int},
    )
    bad_csv(
        "jbytes.csv",
        'id,m\n1,"{""k"":""/wD+""}"\n',
        DatasetPrepareError,
        "bytes nested inside JSON",
        {"id": int, "m": dict[str, bytes]},
    )
    bad_csv(
        "latin1.csv", b"a,name\n1,bad\xe9\n2,ok\n", DatasetPrepareError, "Non-UTF-8"
    )
    bad_csv(
        "tp_sys.csv",
        "sys.id,sys.rand,x\n10,101,3\n10,102,4\n",
        DatasetPrepareError,
        "invalid or collide",
        None,
        {"sys_id": int, "sys_rand": int, "x": int},
    )
    (p_req_sb := tmp_dir / "req_sb.csv").write_text("id,s,b\n1,,\n2,x,YQ==\n")
    ch_req_sb = reg(
        "req_sb", p_req_sb, schema={"id": int, "s": str, "b": bytes}, session=s
    )
    assert ch_req_sb.order_by("id").to_list("id", "s", "b") == [
        (1, "", b""),
        (2, "x", b"a"),
    ]
    h1, h2 = ("id,a\n1,x\n", "a,id\nx,2\n"), ("id\n1\n", "sys.rand,id\n9,2\n")
    for i, (a, b) in enumerate([h1, h2, ("ZIP Code\n1\n", "zip_code\n2\n")]):
        (p1 := tmp_dir / f"m1_{i}.csv").write_text(a)
        (p2 := tmp_dir / f"m2_{i}.csv").write_text(b)
        with pytest.raises(DatasetPrepareError, match="Inconsistent physical columns"):
            reg(f"bad_hdr_{i}", [p1, p2], session=s)
    with pytest.raises(DatasetPrepareError, match="do not match file columns"):
        reg("bad_rename_csv", p1, schema={"renamed": str}, session=s)
    b1 = [{"header": False}, {"header": "no"}, {"delimiter": "::"}]
    for bad_kw in [*b1, {"delimiter": "é"}, {"delimiter": 1}]:
        with pytest.raises(DataChainParamsError):
            reg("bad_opt_csv", p1, session=s, **bad_kw)


@skip_if_not_sqlite
@pytest.mark.parametrize("fmt", ["csv", "tsv"])
def test_csv_dataset_sequence_and_mapping_fields_round_trip(tmp_dir, test_session, fmt):
    vals = [SeqMap(a=[1.0, 2.5], m={"k": 1}), SeqMap(a=[], m={})]
    rv(r=vals, session=test_session).save(f"seq_{fmt}", to=tmp_dir / f"seq.{fmt}")
    assert (
        rd(f"seq_{fmt}", session=test_session).order_by("sys.id").to_values("r") == vals
    )
    with pytest.raises(DataChainParamsError, match="bytes nested"):
        rv(r=[SeqBytes(b=[b"x"])], session=test_session).save(
            f"seq_b_{fmt}", to=tmp_dir / f"seq_b.{fmt}"
        )


@skip_if_not_sqlite
def test_register_csv_reads_in_bounded_blocks(tmp_dir, test_session, monkeypatch):
    monkeypatch.setattr(csv_io, "CSV_BLOCK_SIZE", 1 << 12)
    rows = [f"{i}," for i in range(2000)]
    (p := tmp_dir / "sparse.csv").write_text("id,note\n" + "\n".join(rows) + "\n9,z\n")
    from fsspec.implementations.local import LocalFileOpener

    read = LocalFileOpener.read
    offsets = []

    def record_read(stream, size=-1):
        if stream.path.endswith("/sparse.csv"):
            offsets.append(stream.tell())
        return read(stream, size)

    with monkeypatch.context() as m:
        m.setattr(LocalFileOpener, "read", record_read)
        ch = reg("sparse_csv", p, session=test_session)
    assert set(offsets) == {0}
    assert ch.count() == 2001
    assert ch.filter(C("note") == "z").to_values("id") == [9]
    import gzip

    text = "id,t\r\n" + "".join(f'{i},"a""b\r\n{"c" * 700}"\r\n' for i in range(50))
    compressed = tmp_dir / "multiline.csv.gz"
    compressed.write_bytes(gzip.compress(text.encode()))
    multiline = reg("multiline", compressed, format="csv", session=test_session)
    assert [r["id"] for r in assert_registered_preview(multiline)] == list(range(20))
    (p_big := tmp_dir / "big_cell.csv").write_text(f'id,t\n1,"{"x" * 9000}"\n')
    with pytest.raises(DatasetPrepareError, match=r"big_cell\.csv.* exceeds"):
        reg("big_cell_csv", p_big, session=test_session)
    (p_late := tmp_dir / "late_big.csv").write_text(
        "id,t\n" + "1,a\n" * 2000 + f'2,"{"x" * 9000}"\n'
    )
    ch_late = reg(
        "late_big_csv", p_late, schema={"id": int, "t": str}, session=test_session
    )
    with pytest.raises(ValueError, match=r"late_big\.csv.* exceeds"):
        ch_late.to_list()
    cases = (
        ({"id": [1], "t": ['"' * 1900]}, True),
        ({"id": [1], "t": ['"' * 2100]}, False),
        ({"id": [1], "t": ["x" * 9000]}, False),
        ({f"c{i}": [1] for i in range(70)}, False),
        ({"h" * 3000: [1]}, False),
    )
    for i, (cols, ok) in enumerate(cases):
        out, chain = tmp_dir / f"saved_{i}.csv", rv(**cols, session=test_session)
        if ok:
            assert chain.save(out.stem, to=out).to_values("t") == cols["t"]
            continue
        with pytest.raises(ValueError, match="A CSV record exceeds"):
            chain.save(out.stem, to=out)
        assert not out.exists()
        with pytest.raises(DatasetNotFoundError):
            test_session.catalog.get_dataset(
                out.stem, versions=None, include_incomplete=True
            )


@pytest.mark.parametrize("cloud_type,version_aware", [("s3", True)], indirect=True)
@pytest.mark.parametrize("fmt", ["csv", "tsv"])
def test_csv_dataset_s3_save_and_register(cloud_test_catalog_upload, fmt):
    ctc = cloud_test_catalog_upload
    s, uri = ctc.session, f"{ctc.src_uri}/s3_ds_{fmt}.{fmt}"
    out = {"id": int, "note": str | None, "raw": bytes | None}
    src = rv(id=[1, 2], note=["", None], raw=[b"", None], output=out, session=s)
    saved = src.order_by("id").save(f"s3_saved_{fmt}", to=uri)
    exp = [(1, "", b""), (2, None, None)]
    assert saved.order_by("id").to_list("id", "note", "raw") == exp
    uri_reg = f"{ctc.src_uri}/s3_reg_{fmt}.{fmt}"
    src.order_by("id").to_csv(uri_reg, delimiter="\t" if fmt == "tsv" else ",")
    s3_reg = reg(f"s3_reg_{fmt}", uri_reg, schema=out, session=s).order_by("id")
    assert s3_reg.to_list("id", "note", "raw") == exp


@skip_if_not_sqlite
def test_csv_dataset_of_newer_format_version_fails_with_upgrade_hint(
    tmp_dir, test_session
):
    rv(id=[1], session=test_session).save("newer", to=tmp_dir / "newer.csv")
    catalog = test_session.catalog
    version = catalog.get_dataset("newer", versions=["1.0.0"]).get_version("1.0.0")
    newer = {**version.storage, "options": {"datachain_format_version": 3}}
    versions = catalog.metastore._datasets_versions
    catalog.metastore.db.execute(
        versions.update().where(versions.c.id == version.id).values(storage=newer)
    )
    hint = r"newer\.csv' was written by a newer DataChain \(format 3\); upgrade"
    with pytest.raises(ValueError, match=hint):
        rd("newer", session=test_session).to_list()
