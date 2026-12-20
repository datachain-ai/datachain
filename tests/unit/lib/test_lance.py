import enum
import errno
import io
import json
import math
import os
import shutil
import sys
import time
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Annotated, Literal
from unittest.mock import patch

import lance
import pyarrow as pa
import pytest
import sqlalchemy as sa
from lance.file import LanceFileWriter

import datachain as dc
from datachain.catalog import Catalog
from datachain.client import publish
from datachain.client.http import HTTPClient
from datachain.client.s3 import ClientS3
from datachain.lib import arrow, arrow_format, arrow_write, lance_io
from datachain.lib.dc import C, DatasetPrepareError
from datachain.lib.file import ArrowRow, File
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.storage_config import session_for
from datachain.utils import safe_closing
from tests.conftest import _RangeHandler, _serve
from tests.utils import skip_if_not_sqlite


def _write_lance(path, data, schema=None):
    table = data if isinstance(data, pa.Table) else pa.table(data, schema=schema)
    with LanceFileWriter(str(path), table.schema) as writer:
        writer.write_batch(table)


def test_read_lance_select_and_filter_pushdown(
    tmp_dir, test_session, mocker, monkeypatch
):
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "lance.file", None)
        with pytest.raises(ImportError, match="datachain\\[lance\\]"):
            lance_io.lance_file_reader()

    path = tmp_dir / "rows.lance"
    _write_lance(
        path,
        {"a": [3, 2, 1, 1], "b": [30, 20, 10, 10], "payload": ["p0", "p1", "p2", "p3"]},
    )
    monkeypatch.setattr(arrow, "PARTIAL_READ_PREFETCH_MAX_SIZE", 1)
    prefetch = mocker.spy(File, "_prefetch")
    rl = partial(dc.read_lance, session=test_session)
    chain = rl(path.as_uri())

    assert chain.select("b").to_values("b") == [30, 20, 10, 10]
    assert prefetch.call_count == 0
    renamed = rl(path.as_uri(), output={"x": int, "y": int, "p": str})
    assert renamed.to_list("p", "x") == [("p0", 3), ("p1", 2), ("p2", 1), ("p3", 1)]

    rows = chain.filter(C("a") == 1).to_list("source", "payload")
    assert [(s.index, p) for s, p in rows] == [(2, "p2"), (3, "p3")]
    source = rows[0][0]
    assert source.read() == {"a": 1, "b": 10, "payload": "p2"}
    rv = dc.read_values(
        file=[source.file], lance_fragment=["chapter-1"], session=test_session
    )
    assert rv.parse_tabular(format="lance").to_values("b") == [30, 20, 10, 10]
    with safe_closing(lance_io.LanceDataset(source.file)) as ds:
        assert ds.take([2, 0, 2]).to_pydict()["payload"] == ["p2", "p0", "p2"]
        assert ds._take_columns(["payload"], [1]).to_pydict() == {"payload": ["p1"]}
        assert ds._readers
    assert not ds._readers
    with pytest.raises(IndexError, match="out of range"):
        ArrowRow(file=source.file, index=99, kwargs=source.kwargs).read()

    assert chain.filter(C("a") == 999).to_values("payload") == []

    monkeypatch.setattr(arrow.ArrowGenerator, "DEFAULT_BATCH_SIZE", 2)
    res = chain.filter(C("a") >= 1).select("b").to_values("b")
    assert sorted(res) == [10, 10, 20, 30]

    (zero_path := tmp_dir / "zero.lance").write_bytes(b"")
    with pytest.raises(DatasetPrepareError, match="is 0 bytes"):
        rl(zero_path.as_uri())


def test_read_lance_table_versions_and_pushdown(
    tmp_dir, test_session, mocker, monkeypatch
):
    d = ds_dir = tmp_dir / "dataset_table.lance"
    rl = partial(dc.read_lance, session=test_session)
    b, cache = pa.array([1, 2, 3, 4], pa.uint8()), test_session.catalog.cache
    t = pa.table({"a": [10, 20, 30, 40], "b": b, "text": ["w0", "w1", "w2", "w3"]})
    ds = lance.write_dataset(t, ds_dir, max_rows_per_file=2, enable_stable_row_ids=True)
    ds.tags.create("v1_tag", 1)
    ds.delete("a = 20")
    det_t = pa.table({"a": [777], "b": pa.array([7], pa.uint8()), "text": ["det"]})
    det_op = lance.LanceOperation.Overwrite(
        t.schema, lance.fragment.write_fragments(det_t, ds_dir, schema=t.schema)
    )
    det_ds = lance.LanceDataset.commit(ds_dir, det_op, read_version=2, detached=True)

    monkeypatch.setattr(arrow, "PARTIAL_READ_PREFETCH_MAX_SIZE", 1)
    scanner_spy = mocker.spy(lance.LanceFragment, "scanner")
    read_storage_spy = mocker.spy(dc.lib.dc.storage, "read_storage")

    for ver in (1, "v1_tag"):
        assert set(rl(ds_dir, version=ver).to_values("a")) == {10, 20, 30, 40}
    assert rl(ds_dir, version=det_ds.version).to_values("a") == [777]

    pinned = rl(f"{ds_dir}/", settings={"cache": True})
    lance.write_dataset(t.slice(0, 1), ds_dir, mode="append")
    assert pinned.order_by("a").to_values("text") == ["w0", "w2", "w3"]
    assert not read_storage_spy.called and cache.get_total_size() == 0

    scanner_spy.reset_mock()
    v2 = rl(ds_dir.as_uri(), version=2)
    rows = v2.filter(C("a") >= 30).select("source", "text").to_list("source", "text")
    assert sorted(s.read()["a"] for s, _ in rows) == [30, 40]
    assert sorted((s.index, txt) for s, txt in rows) == [(2, "w2"), (3, "w3")]
    calls = [c.kwargs for c in scanner_spy.call_args_list]
    assert [c["columns"] for c in calls] == [["a", "text"]] * 2
    assert all(c["filter"] is not None for c in calls)
    for expr in (C("b") == 3, C("b").in_([3])):
        assert v2.filter(expr).to_values("a") == [30]
    r0 = rows[0][0]
    assert r0.file.read()[-4:] == b"LANC"
    with pytest.raises(ValueError, match="without a catalog"):
        ArrowRow.model_validate(r0.model_dump()).read()
    for bad_idx in (-1, 1, 99, 99 << 32):
        with pytest.raises(IndexError, match=r"out of range|Invalid"):
            ArrowRow(file=r0.file, index=bad_idx, kwargs=r0.kwargs).read()

    with pytest.raises(TypeError, match="not bool"):
        rl(d, version=True)
    with pytest.raises(
        DatasetPrepareError,
        match="Lance tag '1' not found; pass an int for a version number",
    ):
        rl(d, version="1")
    for kw in ({"bogus": 1}, {"delta": True}, {"update": True}, {"type": "image"}):
        with pytest.raises(TypeError):
            rl(d, **kw)
    g = f"{d.as_uri()}/data/*.lance"
    for u, v in ((d, 99), ([d, d], 1), (g, 1), (d, -1)):
        with pytest.raises(DatasetPrepareError):
            rl(u, version=v)
    for col in ("", "a`b"):
        try:
            lance.write_dataset(
                pa.table({col: [1]}), bad_col := tmp_dir / "bad_col.lance"
            )
        except OSError:  # newer Lance refuses the name itself
            continue
        with pytest.raises(DatasetPrepareError, match="not supported"):
            rl(bad_col)
        shutil.rmtree(bad_col)

    shutil.rmtree(ds_dir)
    lance.write_dataset(pa.table({"a": [99], "text": ["recreated"]}), ds_dir)
    stale_src = (stale := rl(ds_dir)).to_values("source")[0]
    shutil.rmtree(ds_dir)
    lance.write_dataset(pa.table({"a": [100], "text": ["v1_new"]}), ds_dir)
    with pytest.raises(FileNotFoundError, match="changed on the source"):
        stale_src.read()
    with pytest.raises(Exception, match="changed on the source"):
        stale.to_values("a")
    assert rl(ds_dir).to_values("a") == [100]


@skip_if_not_sqlite
def test_read_lance_table_parallel_over_fragments(tmp_dir, test_session_tmpfile):
    ds_dir = tmp_dir / "parallel_table.lance"
    tbl = pa.table({"n": list(range(80)), "v": [f"s{i}" for i in range(80)]})
    lance.write_dataset(tbl, ds_dir, max_rows_per_file=20)
    res = dc.read_lance(
        ds_dir, session=test_session_tmpfile, settings={"parallel": 2}
    ).save("parallel_lance")
    assert res.order_by("n").to_values("n") == list(range(80))
    sources = res.order_by("n").limit(3).to_values("source")
    assert [s.read()["v"] for s in sources] == ["s0", "s1", "s2"]


@pytest.mark.parametrize("parent", ["user", "user.lance"])
@pytest.mark.parametrize("folder", ["_indices", "_versions", "_refs", "data"])
def test_read_lance_allows_user_folder_names(tmp_dir, test_session, folder, parent):
    user_dir = tmp_dir / f"{folder}_{parent}" / folder
    user_dir.mkdir(parents=True)
    if folder == "data":
        (user_dir.parent / "_versions").write_text("not a dir")
    _write_lance(user_file := user_dir / "a.lance", {"a": [1, 2]})
    assert dc.read_lance(user_file, session=test_session).to_values("a") == [1, 2]


def test_read_lance_rejects_table_internals_and_clones(tmp_dir, test_session):
    rl = partial(dc.read_lance, session=test_session)
    parent_dir = tmp_dir / "tables"
    tagged_dir = parent_dir / "tagged.lance"
    ds = lance.write_dataset(pa.table({"a": [10, 20]}), tagged_dir)
    ds.tags.create("v1", 1)
    frag = next((tagged_dir / "data").glob("*.lance"))
    for bad_path in (parent_dir, frag, f"{tagged_dir.as_uri()}/data/*.lance"):
        with pytest.raises(
            DatasetPrepareError, match="pass the table path to read_lance"
        ):
            rl(bad_path)

    ds.shallow_clone(str(clone_dir := tmp_dir / "clone.lance"), "v1")
    with pytest.raises(DatasetPrepareError, match="shallow-cloned"):
        rl(clone_dir)

    ms, pfx = test_session.catalog.metastore, test_session.get_temp_prefix()
    n_tmp = len(list(ms.list_datasets_by_prefix(pfx)))
    with pytest.raises(
        DatasetPrepareError, match=r"tagged\.lance.*output has 2 fields"
    ):
        rl(tagged_dir, output={"a": int, "extra": int})
    assert len(list(ms.list_datasets_by_prefix(pfx))) == n_tmp


def test_read_lance_json_columns(tmp_dir, test_session):
    rl = partial(dc.read_lance, session=test_session)
    j = pa.array(['{"a":1}', '{"a":2}'], pa.json_())
    lance.write_dataset(pa.table({"id": [1, 2], "j": j}), t := tmp_dir / "j_t.lance")
    assert rl(t).filter(C("j") == '{"a":2}').to_list("id", "j") == [(2, '{"a":2}')]
    _write_lance(f := tmp_dir / "j_f.lance", {"id": [1, 2], "j": j})
    # a file's JSON reads as Lance's JSONB bytes
    assert [type(v) for v in rl(f).to_values("j")] == [bytes, bytes]
    assert rl(f).to_values("id") == [1, 2]
    for path in (f, "https://h/j_f.lance"):
        with pytest.raises(TypeError, match="Lance tables only"):
            rl(path, storage_options={"timeout": "5s"})


def test_read_lance_tables_scan_only_wanted_columns(tmp_dir, test_session, monkeypatch):
    rv = partial(dc.read_values, session=test_session)
    rv(a=[1, 2], only1=["u", "v"]).to_lance(t1 := tmp_dir / "t1.lance")
    rv(a=[3, 4], big=["x", "y"]).to_lance(t2 := tmp_dir / "t2.lance")
    scanned, scanner = [], lance.LanceFragment.scanner

    def spy(self, *args, **kwargs):
        scanned.append(tuple(kwargs["columns"]))
        return scanner(self, *args, **kwargs)

    monkeypatch.setattr(lance.LanceFragment, "scanner", spy)
    chain = dc.read_lance([t1, t2], session=test_session).select("only1")
    assert sorted(map(str, chain.to_values("only1"))) == ["None", "None", "u", "v"]
    assert sorted(scanned) == [(), ("only1",)]


def test_read_lance_directory_schema_drift(tmp_dir, test_session):
    drift_dir = tmp_dir / "lance_drift"
    drift_dir.mkdir()
    s1 = pa.schema([("a", pa.int64(), False), ("extra", pa.string(), False)])
    s2 = pa.schema([("a", pa.int64(), False)])
    _write_lance(drift_dir / "f1.lance", {"a": [1, 2], "extra": ["u", "v"]}, schema=s1)
    _write_lance(drift_dir / "f2.lance", {"a": [3, 4]}, schema=s2)
    _write_lance(drift_dir / "f3.lance", {"a": pa.array([], pa.int64())}, schema=s2)

    drift = dc.read_lance(f"{drift_dir.as_uri()}/", session=test_session)
    assert drift.order_by("a").to_values("extra") == ["u", "v", None, None]
    hit = drift.filter(C("extra").is_(None) & (C("a") == 4))
    assert hit.to_list("source.index", "a", "extra") == [(1, 4, None)]
    assert drift.filter(C("a") == 4).select("extra").to_values("extra") == [None]


def test_read_lance_table_pushed_not_in_keeps_null_rows(tmp_dir):
    from datachain.lib.arrow_filter import filter_fields, to_arrow_filter

    ds = lance.write_dataset(pa.table({"x": [1, None, 3]}), tmp_dir / "t.lance")
    output = {"x": int | None}
    rows = ds.to_table()["x"].to_pylist()
    for expr, keep in (
        (C("x").not_in([1, 2]), lambda x: x not in (1, 2)),  # ClickHouse keeps NULL
        (C("x").in_([1, 2]), lambda x: x in (1, 2)),
    ):
        pushed, _, _ = to_arrow_filter([expr], filter_fields(ds.schema, output))
        hits = ds.scanner(filter=pushed).to_table()["x"].to_pylist()
        assert hits == [x for x in rows if keep(x)]


def test_read_lance_filter_on_dictionary_bool(tmp_dir, test_session):
    b = pa.array([True, False, None]).dictionary_encode()
    _write_lance(path := tmp_dir / "b.lance", pa.table({"i": [0, 1, 2], "b": b}))
    chain = dc.read_lance(path.as_uri(), session=test_session)
    exprs = (C("b"), ~(C("b") | (C("i") == 2)))
    assert [chain.filter(e).to_values("i") for e in exprs] == [[0], [1]]


def test_read_lance_filter_on_file_missing_every_read_column(
    tmp_dir, test_session, monkeypatch, mocker
):
    (d := tmp_dir / "drift").mkdir()
    schema = pa.schema([("x", pa.int64(), False), ("day", pa.int32())])
    _write_lance(d / "a.lance", {"x": [1, 2], "day": [1, 2]}, schema=schema)
    _write_lance(d / "b.lance", {"z": [7, 8]})
    chain = dc.read_lance(f"{d.as_uri()}/", session=test_session)
    exprs = (C("x") == 1, C("x").is_(None), C("x") == 0)
    filtered = mocker.spy(lance_io.LanceDataset, "filtered_batches")
    pushed = [chain.filter(e).order_by("x").to_list("x", "day") for e in exprs]
    assert filtered.call_count == len(exprs)  # file b is read unfiltered
    monkeypatch.setattr(arrow, "to_arrow_filter", lambda *a, **k: None)
    assert pushed == [chain.filter(e).order_by("x").to_list("x", "day") for e in exprs]
    assert pushed[0] == [(1, 1)]


def test_read_lance_special_column_names_and_null_boolean_predicates(
    tmp_dir, test_session
):
    path = tmp_dir / "special.lance"
    _write_lance(
        path,
        {
            "": [0, 1, 2, 3],
            "`a`": [10, 20, 30, 40],
            "a": [100, 200, 300, 400],
            "b[0]": ["x", "y", "z", "w"],
            "flag": pa.array([True, None, False, True], type=pa.bool_()),
        },
    )
    chain, cols = (
        dc.read_lance(path.as_uri(), session=test_session),
        ("c0", "c1_a", "a", "b_0"),
    )
    exp = [(0, 10, 100, "x"), (1, 20, 200, "y"), (2, 30, 300, "z"), (3, 40, 400, "w")]
    assert chain.select(*cols).to_list(*cols) == exp
    assert chain.select("c1_a").to_values("c1_a") == [10, 20, 30, 40]
    assert chain.select("a").to_values("a") == [100, 200, 300, 400]
    assert chain.filter((C("flag") == False) | (C("c0") == 3)).to_values("c0") == [2, 3]  # noqa: E712


def test_read_lance_http_without_ranges(
    tmp_path, test_session, http_server_without_ranges
):
    _write_lance(tmp_path / "plain.lance", {"id": [1, 2]})
    url = f"{http_server_without_ranges}/plain.lance"
    assert dc.read_lance(url, session=test_session).to_values("id") == [1, 2]


@pytest.mark.skipif(os.name == "nt", reason="no sparse metadata copy on Windows")
def test_read_lance_remote_metadata_and_cache(
    tmp_dir, tmp_path, test_session, monkeypatch, http_server
):
    from tests.conftest import _RangeHandler

    path = tmp_dir / "wide.lance"
    b0, b1 = os.urandom(150_000), os.urandom(150_000)
    emb = pa.array(
        [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], pa.list_(pa.float32(), 4)
    )
    tags, pay = (
        pa.array([["t1", "t2"], ["t3"]], pa.large_list(pa.string())),
        pa.array([b0, b1], pa.large_binary()),
    )
    _write_lance(path, {"id": [1, 2], "emb": emb, "tags": tags, "payload": pay})
    raw_bytes = path.read_bytes()
    downloads = read_bytes = 0
    remote_bytes = raw_bytes

    class Stream(io.BytesIO):
        def read(self, n=-1):
            nonlocal read_bytes
            chunk = super().read(n)
            read_bytes += len(chunk)
            return chunk

    async def fake_get_file(self, lpath, rpath, callback, version_id=None, **kwargs):
        nonlocal downloads
        downloads += 1
        shutil.copy(path, rpath)

    monkeypatch.setattr(HTTPClient, "get_file", fake_get_file)
    monkeypatch.setattr(
        HTTPClient,
        "_open_remote",
        lambda self, file, block_size=None: Stream(remote_bytes),
    )
    cache = test_session.catalog.cache
    rv = partial(dc.read_values, session=test_session)
    file = File(source="http://mock", path="wide.lance", size=len(raw_bytes))
    f2 = File(source="http://mock", path="wide2.lance", size=len(raw_bytes))

    chain = rv(file=[file], settings={"prefetch": 0}).parse_tabular(format="lance")
    assert downloads == 0 and read_bytes <= 64 * 1024 < len(raw_bytes)
    assert cache.get_total_size() == 0 and not list(Path(cache.tmp_dir).glob("lance-*"))

    cols = ("source", "emb", "tags", "payload")
    ((src, e_val, t_val, p_val),) = (
        chain.filter(C("id") == 2).select(*cols).to_list(*cols)
    )
    assert (e_val, t_val, p_val) == ([5.0, 6.0, 7.0, 8.0], ["t3"], b1)
    assert (downloads, cache.get_total_size()) == (1, 0)
    exp_row = {"id": 2, "emb": [5.0, 6.0, 7.0, 8.0], "tags": ["t3"], "payload": b1}
    assert src.read() == exp_row and (downloads, cache.get_total_size()) == (2, 0)

    with monkeypatch.context() as mp:
        mp.setattr(os, "name", "nt")
        c_nt = rv(file=[file], settings={"prefetch": 0}).parse_tabular(format="lance")
        assert c_nt.to_values("id") == [1, 2] and downloads == 4

    c_cached = (
        rv(file=[file, f2], settings={"cache": True, "prefetch": 0})
        .parse_tabular(format="lance")
        .select("id")
    )
    assert sorted(c_cached.to_values("id")) == [1, 1, 2, 2]
    assert (downloads, cache.get_total_size()) == (6, 2 * len(raw_bytes))
    for _ in range(2):
        assert src.read()["id"] == 2
    assert downloads == 6

    f3 = File(source="http://mock", path="wide3.lance", size=len(raw_bytes))
    rv(file=[f3], settings={"cache": True}).parse_tabular(format="lance")
    assert (downloads, cache.get_total_size()) == (6, 2 * len(raw_bytes))
    (tmp_path / "b").mkdir(exist_ok=True)
    shutil.copy(path, tmp_path / "b" / "wide.lance")
    served_bytes = 0
    orig_send_head = _RangeHandler.send_head

    def tracked_send_head(self):
        nonlocal served_bytes
        body = orig_send_head(self)
        if self.command == "GET" and isinstance(body, io.BytesIO):
            served_bytes += len(body.getvalue())
        return body

    monkeypatch.setattr(_RangeHandler, "send_head", tracked_send_head)
    s3_session = session_for(
        test_session, {"aws_endpoint_url": http_server, "anon": True}, False
    )
    before_cache = s3_session.catalog.cache.get_total_size()
    s3_file = s3_session.catalog.get_client("s3://b").get_file_info("wide.lance")
    s3_chain = dc.read_values(file=[s3_file], session=s3_session).parse_tabular(
        format="lance"
    )
    assert s3_chain.select("id").to_values("id") == [1, 2]
    assert 0 < served_bytes < len(raw_bytes)
    assert s3_session.catalog.cache.get_total_size() == before_cache


@pytest.mark.skipif(os.name == "nt", reason="no sparse metadata copy on Windows")
def test_read_lance_remote_wide_file_reads_only_its_metadata(tmp_path, test_session):
    table = pa.table({f"c{i}": list(range(200)) for i in range(1000)})
    _write_lance(path := tmp_path / "wide.lance", table)
    ranges = []

    class Logged(_RangeHandler):
        def send_head(self):
            if self.command == "GET":
                ranges.append(self.headers.get("Range"))
            return super().send_head()

    server = _serve(tmp_path, Logged)
    try:
        chain = dc.read_lance(f"{next(server)}/wide.lance", session=test_session)
    finally:
        server.close()

    assert "c999" in chain.schema
    assert None not in ranges  # no full download
    spans = [r.removeprefix("bytes=").split("-") for r in ranges]
    assert sum(int(b) - int(a) + 1 for a, b in spans) < path.stat().st_size / 4


class Item(dc.DataModel):
    a: int
    b: str | None = None
    dt: datetime | None = None


class Inner(dc.DataModel):
    tag: str | int = 0
    foo__bar: Annotated[int, "meta"] = 12
    mode: Literal["fast", "slow"] = "fast"


class Outer(dc.DataModel):
    inner: Inner = Inner()
    note: str | None = None
    items: list[Item] = []  # noqa: RUF012
    matrix: list[list[int]] = []  # noqa: RUF012
    dts: list[datetime] = []  # noqa: RUF012
    meta: dict = {}  # noqa: RUF012
    scores: dict[int, int] = {}  # noqa: RUF012
    ts: datetime | None = None


class Alt(dc.DataModel):
    code: int = 0


T1 = datetime(2025, 1, 2, 3, 4, 5, tzinfo=UTC)
IT7 = Item(a=7, b="ok")
NESTED_ROWS = [
    Outer(
        inner=Inner(tag="x", foo__bar=91),
        items=[Item(a=1)],
    ),
    Alt(code=42),
    Outer(
        inner=Inner(tag=7, foo__bar=55),
        note="n2",
        items=[Item(a=2, b="z", dt=T1)],
        matrix=[[10, 20]],
        meta={"a": 1},
        scores={1: 10},
        ts=T1,
    ),
    Outer(
        inner=Inner(tag=8, foo__bar=66, mode="slow"),
        dts=[T1],
        meta={"b": "two", "nested": [1, 2]},
        scores={2: 20},
        ts=T1,
    ),
]
NESTED_UNIONS = [100, "hello", 200, "world"]


@pytest.fixture
def nested_chain(test_session):
    return dc.read_values(
        id=[1, 2, 3, 4],
        f=[float("nan"), 1.5, 2.5, float("inf")],
        o=NESTED_ROWS,
        m=[IT7, None, IT7, None],
        u=NESTED_UNIONS,
        output={
            "id": int,
            "f": float,
            "o": Outer | Alt,
            "m": Item | None,
            "u": int | str,
        },
        session=test_session,
    ).order_by("id")


@pytest.mark.parametrize("table", [True, False], ids=["table", "file"])
def test_to_lance_roundtrip(tmp_dir, test_session, nested_chain, table):
    path = tmp_dir / "exported.lance"
    ret = nested_chain.to_lance(path, chunk_size=1, table=table)
    assert ret is None if table else (isinstance(ret, File) and ret.size > 0)

    chain = dc.read_lance(path.as_uri(), session=test_session).order_by("id")
    assert chain.to_list("id", "o", "m", "u") == list(
        zip(
            [1, 2, 3, 4],
            NESTED_ROWS,
            [IT7, None, IT7, None],
            NESTED_UNIONS,
            strict=True,
        )
    )
    assert chain.to_values("f")[1:] == [1.5, 2.5, float("inf")]
    sources = chain.to_values("source")
    raw0, raw2 = sources[0].read(), sources[2].read()
    assert math.isnan(raw0["f"])
    assert (raw2["o.Outer.meta"], raw2["o.Outer.scores"]) == ({"a": 1}, {"1": 10})


@pytest.mark.parametrize("table", [True, False], ids=["table", "file"])
def test_read_lance_nested_columns(tmp_dir, test_session, nested_chain, table):
    path = tmp_dir / "exported.lance"
    nested_chain.to_lance(path, table=table)
    cols = ["o.Outer.inner.tag", "o.Outer.inner.foo__bar", "u"]

    chain = dc.read_lance(path.as_uri(), session=test_session).select(*cols)
    assert chain.to_list(*cols) == [
        ("x", 91, 100),
        (None, None, "hello"),
        (7, 55, 200),
        (8, 66, "world"),
    ]


@pytest.mark.parametrize("table", [True, False], ids=["table", "file"])
def test_to_lance_never_replaces_the_other_kind(tmp_dir, nested_chain, table):
    path = tmp_dir / "exported.lance"
    nested_chain.to_lance(path, table=table)

    with pytest.raises(FileExistsError):
        nested_chain.to_lance(path, table=table, mode="create")
    with pytest.raises(FileExistsError):
        nested_chain.to_lance(path, table=not table, mode="overwrite")


def test_to_lance_table_struct_layout(tmp_dir, nested_chain):
    path = tmp_dir / "exported.lance"
    nested_chain.to_lance(path, chunk_size=1, max_rows_per_file=2)

    ds = lance.dataset(path)
    assert [f.count_rows() for f in ds.get_fragments()] == [2, 2]
    schema = ds.to_table(
        columns=["o.Outer.inner.foo__bar", "o.Outer.dts", "o.Outer.items"]
    ).schema
    assert schema.field("o.Outer.inner.foo__bar").type == pa.int64()
    assert schema.field("o.Outer.dts").type == pa.list_(pa.timestamp("us", tz="UTC"))
    items = schema.field("o.Outer.items").type
    assert pa.types.is_list(items) and pa.types.is_struct(items.value_type)


@pytest.mark.parametrize("table", [True, False], ids=["table", "file"])
def test_to_lance_marks_a_column_with_nulls_optional(tmp_dir, test_session, table):
    path = tmp_dir / "null_mark.lance"
    arrow_write.write_lance(
        File.at(path, session=test_session),
        SignalSchema({"id": int, "w": int}),
        [[[1], [None]], [[2], [2]]],
        table=table,
    )

    meta = (
        lance.dataset(path).schema.metadata
        if table
        else lance_io.lance_file_reader()(str(path)).metadata().schema.metadata
    )
    assert SignalSchema.deserialize(
        dc.json.loads(meta[arrow_format.DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY])
    ).values == {"id": int, "w": int | None}


def test_read_lance_shard_without_metadata_reads_optional_as_none(
    tmp_dir, test_session, nested_chain
):
    nested_chain.to_lance(table_path := tmp_dir / "table.lance")
    nested_chain.to_lance(file_path := tmp_dir / "file.lance", table=False)
    table = lance.dataset(table_path).to_table().replace_schema_metadata(None)
    _write_lance(stripped := tmp_dir / "stripped.lance", table)

    chain = dc.read_lance([file_path.as_uri(), stripped.as_uri()], session=test_session)
    assert chain.to_values("m").count(None) == 4


def test_to_lance_file_without_hardlinks(tmp_dir, test_session, monkeypatch):
    def no_link(*args):
        raise OSError(errno.EPERM, "no hardlinks")

    monkeypatch.setattr(os, "link", no_link)
    copy_new = publish._copy_new

    def copy_with_distinct_mtime(src, dst):
        copy_new(src, dst)
        os.utime(dst, (1, 1))

    monkeypatch.setattr(publish, "_copy_new", copy_with_distinct_mtime)
    path = tmp_dir / "no_link.lance"
    written = dc.read_values(id=[9], session=test_session).to_lance(
        path, table=False, mode="create"
    )

    assert written.etag == path.stat().st_mtime.hex()
    assert written.read_bytes() == path.read_bytes()
    assert dc.read_lance(path, session=test_session).to_values("id") == [9]


@pytest.mark.parametrize("name", ["file.lance", "data/emb"])
def test_to_lance_file_overwrite(tmp_dir, test_session, name):
    path = tmp_dir / name
    dc.read_values(id=[1, 2], session=test_session).to_lance(path, table=False)
    dc.read_values(id=[9], session=test_session).to_lance(path, table=False)

    assert dc.read_lance(path, session=test_session).to_values("id") == [9]


@pytest.mark.parametrize("name", ["cats.lance", "data/emb"])
def test_to_lance_table_target_and_default_overwrite(tmp_dir, test_session, name):
    path = tmp_dir / name
    dc.read_values(id=[1], session=test_session).to_lance(f"{path}/")
    chain = dc.read_values(id=[2], session=test_session)
    chain.to_lance(path)
    with pytest.raises(FileExistsError):
        chain.to_lance(str(path), mode="create")
    ds = lance.dataset(path)
    assert ds.version == 2
    assert ds.to_table()["id"].to_pylist() == [2]
    assert lance.dataset(path, version=1).to_table()["id"].to_pylist() == [1]


def test_to_lance_empty_chain(tmp_dir, test_session, nested_chain):
    path = tmp_dir / "empty.lance"
    nested_chain.filter(C("id") < 0).to_lance(path)

    assert dc.read_lance(path.as_uri(), session=test_session).count() == 0


def test_to_lance_writes_enums_as_strings(tmp_dir, test_session):
    class Kind(enum.Enum):
        A = 1

    path = tmp_dir / "enum.lance"
    dc.read_values(id=[1, 2], session=test_session).mutate(
        k=sa.cast(sa.literal(1), sa.Enum(Kind))
    ).to_lance(path)

    values = lance.dataset(path).to_table().column("k").to_pylist()
    assert [type(dc.json.loads(v)) for v in values] == [str, str]


def test_to_lance_table_external_mutations_and_error_cleanup(tmp_dir, test_session):
    rl = partial(dc.read_lance, session=test_session)
    rv = partial(dc.read_values, session=test_session)

    p = tmp_dir / "mutated.lance"
    rv(x=[1, 2], s=["a", "b"]).to_lance(p, chunk_size=1)
    assert len(lance.dataset(p).get_fragments()) == 1
    rv(x=[10], s=["z"]).to_lance(p, mode="overwrite")
    assert (lance.dataset(p).version, rl(p, version=1).to_values("x")) == (2, [1, 2])

    lance.write_dataset(
        pa.table(
            {"x": pa.array([None], pa.int64()), "s": pa.array([None], pa.string())}
        ),
        p,
        mode="append",
    )
    assert rl(p).order_by("x").to_list("x", "s") == [(10, "z"), (None, None)]

    ds = lance.dataset(p)
    ds.add_columns({"z": "x * 2"})
    assert rl(p).order_by("x").to_list("x", "s", "z") == [
        (10, "z", 20),
        (None, None, None),
    ]
    lance.dataset(p).alter_columns({"path": "z", "name": "zz"})
    assert sorted(rl(p).to_values("zz"), key=lambda v: v or 0) == [None, 20]
    lance.dataset(p).drop_columns(["s", "zz"])
    assert rl(p).order_by("x").to_values("x") == [10, None]

    with pytest.raises(ValueError, match="Unsupported mode"):
        rv(x=[0]).to_lance(p, mode="append")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="table=False"):
        rv(x=[1]).to_lance("hf://org/repo/d.lance")
    with pytest.raises(TypeError, match="Lance tables only"):
        rv(x=[1]).to_lance(tmp_dir / "f.lance", table=False, storage_options={"k": "v"})

    (taken := tmp_dir / "taken").mkdir()
    (taken / "keep.txt").write_text("x")
    for mode in ("create", "overwrite"):
        with pytest.raises(FileExistsError, match="Not a Lance table"):
            rv(x=[1]).to_lance(taken, mode=mode)
    assert os.listdir(taken) == ["keep.txt"]
    (empty := tmp_dir / "empty").mkdir()
    rv(x=[1]).to_lance(empty)
    assert rl(empty).to_values("x") == [1]

    fail_path = tmp_dir / "failed_create.lance"
    f_fail = File.at(fail_path, session=test_session)
    with pytest.raises((pa.ArrowInvalid, pa.ArrowTypeError)):
        arrow_write.write_lance(
            f_fail,
            SignalSchema({"w": int}),
            iter([[[1]], [[1.75]]]),
            mode="create",
            max_rows_per_file=1,
        )
    assert not fail_path.exists()

    race_path = tmp_dir / "race_create.lance"
    f_race = File.at(race_path, session=test_session)
    race_chunks = (
        x
        for x in [[[1]]]
        if lance.write_dataset(pa.table({"w": [99]}), race_path) or True
    )
    with pytest.raises(FileExistsError, match="Lance table already exists"):
        arrow_write.write_lance(
            f_race, SignalSchema({"w": int}), race_chunks, mode="create"
        )
    assert rl(race_path).to_values("w") == [99]


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
def test_lance_s3_create_when_head_denied(cloud_test_catalog_upload):
    ctc = cloud_test_catalog_upload
    uri = f"{ctc.src_uri}/out.lance"

    def create(x):
        return dc.read_values(x=[x], session=ctc.session).to_lance(
            uri, table=False, mode="create"
        )

    with patch.object(
        ClientS3.FS_CLASS, "_info", side_effect=PermissionError("HeadObject denied")
    ):
        written = create(1)
        with pytest.raises(FileExistsError):
            create(2)
    assert written.get_fs_path() == uri and written.size > 0
    assert dc.read_lance(uri, session=ctc.session).to_values("x") == [1]


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
def test_lance_s3_and_storage_options(
    cloud_test_catalog, test_session, tmp_dir, monkeypatch
):
    ctc = cloud_test_catalog
    rv = partial(dc.read_values, session=ctc.session)
    uri, s_uri = f"{ctc.src_uri}/events.lance", f"{ctc.src_uri}/shards/s.lance"
    lance_opts = lance_io.lance_storage_options(ctc.src_uri, ctc.client_config)
    rv(id=[1, 2, 3], v=[10, 20, 30]).to_lance(
        uri,
        max_rows_per_file=2,
        storage_options=lance_opts,
    )
    bad = {"aws_endpoint_url": "http://127.0.0.1:9"}
    for scfg, kw in (
        (ctc.client_config, {}),
        (bad, {"client_config": ctc.client_config}),
        (ctc.client_config, {"storage_options": lance_opts}),
    ):
        s = session_for(test_session, bad, False)
        s.catalog.source_client_configs[ctc.src_uri] = scfg
        ch = dc.read_lance(uri, session=s, anon=False, **kw)
        ((src, val),) = ch.filter(C("id") == 3).to_list("source", "v")
        assert (val, src.read()["v"]) == (30, 30)
        assert "storage_options" not in json.dumps(src.kwargs)
    s = session_for(test_session, bad, False)
    s.catalog.source_client_configs[ctc.src_uri] = bad
    rl_opts = partial(dc.read_lance, uri, session=s, storage_options=lance_opts)
    assert sorted(rl_opts(anon=False).to_values("v")) == [10, 20, 30]
    ((src, val),) = rl_opts(anon=False).filter(C("id") == 3).to_list("source", "v")
    assert (val, src.read()["v"]) == (30, 30)
    # a merge reads the right side's table with its storage options
    left = session_for(test_session, bad, False)
    left.catalog.source_client_configs[ctc.src_uri] = bad
    merged = dc.read_values(id=[3], session=left).merge(rl_opts(anon=False), on="id")
    ((src, val),) = merged.to_list("source", "v")
    assert (val, src.read()["v"]) == (30, 30)
    dc.read_values(id=[4], v=[40], session=s).to_lance(uri, storage_options=lance_opts)
    assert rl_opts(anon=False).to_values("v") == [40]
    rv(id=[5], v=[50]).to_lance(uri)
    assert rl_opts(anon=False).to_values("v") == [50]
    assert rl_opts(anon=False, version=2).to_values("v") == [40]
    ch_cfg = dc.read_lance(uri, session=test_session, client_config=ctc.client_config)
    assert ch_cfg.session.catalog.client_config_for("s3://other") == ctc.client_config

    rl = partial(dc.read_lance, session=ctc.session, anon=False)
    rv(id=[7], v=[70]).to_lance(s_uri, table=False, fs_kwargs=ctc.client_config)
    with pytest.raises(FileExistsError):
        rv(id=[8], v=[80]).to_lance(s_uri, table=False, mode="create")
    rv(id=[7], v=[70]).to_lance(s_uri, table=False, mode="overwrite")
    assert rl(f"{ctc.src_uri}/shards/").to_values("v") == [70]
    with pytest.raises(DatasetPrepareError, match="union"):
        rl([uri, f"{ctc.src_uri}/shards/"])

    monkeypatch.setenv("DATACHAIN_GCP_CREDENTIALS", '{"a":1}')
    s3_cfg = {
        "aws_endpoint_url": "http://bad",
        "client_kwargs": {"endpoint_url": "http://ok"},
        "config_kwargs": {"region_name": "r1"},
        "anon": True,
    }
    s3_exp = {
        "aws_endpoint": "http://ok",
        "aws_region": "r1",
        "aws_skip_signature": "true",
        "allow_http": "true",
    }
    az_cfg = {
        "account_name": "a",
        "endpoint_url": "http://h/a",
        "sas_token": "?sv=1",
    }
    conn = (
        "DefaultEndpointsProtocol=http;AccountName=a;"
        "AccountKey=k1;BlobEndpoint=http://h/a;SharedAccessSignature=?sv=0"
    )
    az_exp = {
        "azure_storage_account_name": "a",
        "azure_storage_endpoint": "http://h/a",
        "azure_storage_sas_key": "sv=1",
        "allow_http": "true",
        "timeout": "30s",
    }
    az_conn_exp = {
        **az_exp,
        "azure_storage_account_key": "k1",
        "azure_storage_sas_key": "sv=0",
    }
    for u, cfg, so, expected in (
        ("s3://b", None, None, None),
        ("s3://b", s3_cfg, None, s3_exp),
        (
            "s3://b",
            {"username": "k", "password": "s"},
            None,
            {"aws_access_key_id": "k", "aws_secret_access_key": "s"},
        ),
        (
            "s3://b",
            {"key": "k", "secret": "s", "username": "u", "password": "p"},
            None,
            {"aws_access_key_id": "k", "aws_secret_access_key": "s"},
        ),
        ("gs://b", None, None, {"google_service_account_key": '{"a":1}'}),
        ("az://b", az_cfg, {"timeout": "30s"}, az_exp),
        (
            "s3://b",
            {"anon": True},
            {"aws_access_key_id": "k", "aws_secret_access_key": "s"},
            {"aws_access_key_id": "k", "aws_secret_access_key": "s"},
        ),
        (
            "s3://b",
            {"anon": True},
            {"timeout": "30s"},
            {"aws_skip_signature": "true", "timeout": "30s"},
        ),
        (
            "s3://b",
            {"anon": True},
            {"aws_session_token": None, "timeout": "30s"},
            {"aws_skip_signature": "true", "timeout": "30s"},
        ),
        (
            "az://b",
            {"connection_string": conn, "sas_token": "?sv=1"},
            {"timeout": "30s"},
            az_conn_exp,
        ),
        (
            "az://b",
            {"connection_string": conn},
            {"timeout": "30s", "azure_storage_sas_key": "sv=1"},
            {**az_conn_exp, "azure_storage_sas_key": "sv=1"},
        ),
        (
            "az://b",
            {"client_id": "c", "client_secret": "s", "tenant_id": "t"},
            None,
            {
                "azure_storage_client_id": "c",
                "azure_storage_client_secret": "s",
                "azure_storage_tenant_id": "t",
            },
        ),
        (
            "az://b",
            {
                "connection_string": "AccountName=a;AccountKey=k==;BlobEndpoint=http://h/a"
            },
            None,
            {
                "azure_storage_account_name": "a",
                "azure_storage_account_key": "k==",
                "azure_storage_endpoint": "http://h/a",
                "allow_http": "true",
            },
        ),
    ):
        assert lance_io.lance_storage_options(u, cfg, so) == expected
    monkeypatch.delenv("DATACHAIN_GCP_CREDENTIALS")
    for tok, expected in (("google_default", None), ("/k.json", "/k.json")):
        opts = lance_io.lance_storage_options("gs://b", {"token": tok})
        assert (opts or {}).get("google_service_account") == expected
    with monkeypatch.context() as mp:
        mp.setenv("AZURE_STORAGE_CONNECTION_STRING", conn)
        assert (
            lance_io.lance_storage_options("az://b", None, {"timeout": "30s"})
            == az_conn_exp
        )
    with pytest.raises(ValueError, match="Azure OIDC"):
        lance_io.lance_storage_options("az://b", {"credential": object()})
    with monkeypatch.context() as mp:
        mp.setenv("AZ_OIDC_CREDENTIAL", '{"client_id":"c"}')
        with pytest.raises(ValueError, match="Azure OIDC"):
            lance_io.lance_storage_options("az://b", None)
        assert lance_io.lance_storage_options("az://b", az_cfg) is not None
    sfx = "AccountName=a;AccountKey=k;EndpointSuffix=core.chinacloudapi.cn"
    opts = lance_io.lance_storage_options("az://b", {"connection_string": sfx})
    assert opts["azure_storage_endpoint"] == "https://a.blob.core.chinacloudapi.cn"
    for scheme in ("http", "https", "hf"):
        with pytest.raises(DatasetPrepareError, match="not supported"):
            dc.read_lance(f"{scheme}://h/t.lance", version=1, session=test_session)


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="needs time.tzset")
def test_lance_commit_time_is_timezone_independent(tmp_dir, monkeypatch):
    path = tmp_dir / "tz.lance"
    lance.write_dataset(pa.table({"a": [1]}), path)
    stamps = []
    for tz in ("America/Los_Angeles", "Asia/Tokyo"):
        monkeypatch.setenv("TZ", tz)
        time.tzset()
        stamps.append(lance_io.lance_commit_time(lance.dataset(path)))
    monkeypatch.undo()
    time.tzset()
    assert stamps[0] == stamps[1]


@pytest.mark.parametrize("table", [True, False])
def test_read_lance_keeps_required_types(tmp_dir, test_session, table):
    path = tmp_dir / "req.lance"
    dc.read_records(
        [{"id": 1, "s": "a"}, {"id": 2, "s": None}],
        schema={"id": int, "s": str | None},
        session=test_session,
    ).to_lance(path, table=table)
    vals = dc.read_lance(path, session=test_session).signals_schema.values
    assert (vals["id"], vals["s"]) == (int, str | None)


def test_to_lance_writes_a_file_when_the_buffer_fills(
    tmp_dir, test_session, monkeypatch
):
    monkeypatch.setattr(arrow_write, "LANCE_WRITE_BUFFER_BYTES", 1)
    path = tmp_dir / "buffered.lance"
    dc.read_values(x=list(range(6)), session=test_session).to_lance(path, chunk_size=2)

    assert len(lance.dataset(str(path)).get_fragments()) == 3
    assert sorted(dc.read_lance(path, session=test_session).to_values("x")) == list(
        range(6)
    )


@pytest.mark.parametrize("n,chunk", [(5000, 300), (3000, 1000)])
def test_to_lance_writes_full_files(tmp_dir, test_session, n, chunk):
    path = tmp_dir / "full.lance"
    dc.read_values(x=list(range(n)), session=test_session).to_lance(
        path, chunk_size=chunk, max_rows_per_file=1000
    )

    ds = lance.dataset(str(path))
    assert [f.count_rows() for f in ds.get_fragments()] == [1000] * (n // 1000)
    assert sorted(ds.to_table()["x"].to_pylist()) == list(range(n))


def test_read_lance_file_filter_reads_kept_rows_of_other_columns(
    tmp_dir, test_session, monkeypatch, mocker
):
    path = tmp_dir / "points.lance"
    _write_lance(
        path,
        {"id": range(10), "x": [i % 3 for i in range(10)], "y": list("abcdefghij")},
    )
    monkeypatch.setattr(arrow.ArrowGenerator, "DEFAULT_BATCH_SIZE", 4)
    chain = dc.read_lance(path.as_uri(), session=test_session)
    filtered = mocker.spy(lance_io.LanceDataset, "filtered_batches")

    def read():
        return (
            chain.filter(C("x") == 1).order_by("id").to_list("id", "y", "source.index")
        )

    pushed = read()
    assert filtered.call_count == 1
    monkeypatch.setattr(arrow, "to_arrow_filter", lambda *a, **k: None)
    assert pushed == read() == [(1, "b", 1), (4, "e", 4), (7, "h", 7)]


def test_read_lance_table_rows_keep_no_storage_options(tmp_dir, test_session):
    path = tmp_dir / "t.lance"
    dc.read_values(id=[1, 2], session=test_session).to_lance(path)
    chain = dc.read_lance(
        path, storage_options={"timeout": "30s"}, session=test_session
    )

    sources = chain.to_values("source")

    assert len(sources) == 2
    assert not [s for s in sources if "storage_options" in s.kwargs]
    assert not [s for s in sources if "storage_options" in s.kwargs["lance_table"]]


def test_lance_storage_options_stay_with_their_chain_and_reach_workers(
    tmp_dir, test_session
):
    path = tmp_dir / "t.lance"
    dc.read_values(id=[1, 2], session=test_session).to_lance(path)
    chain = dc.read_lance(
        path, storage_options={"timeout": "30s"}, session=test_session
    )
    catalog = chain.session.catalog

    assert catalog.lance_storage_options
    assert not test_session.catalog.lance_storage_options
    assert "lance_storage_options" not in test_session.catalog.get_init_params()
    worker = Catalog(catalog.metastore, catalog.warehouse, **catalog.get_init_params())
    assert worker.lance_storage_options == catalog.lance_storage_options


def test_read_lance_rejects_a_file_that_is_not_lance(tmp_dir, test_session):
    (path := tmp_dir / "bad.lance").write_bytes(b"not a lance file" * 10)
    with pytest.raises(
        DatasetPrepareError, match=r"'bad\.lance' is not a Lance v2 file"
    ):
        dc.read_lance(path, session=test_session).to_list()


@pytest.mark.parametrize(
    "replaced",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                sys.platform == "win32", reason="Windows can't replace an open file"
            ),
        ),
    ],
)
def test_a_failed_copy_removes_only_its_own_file(tmp_path, monkeypatch, replaced):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.write_bytes(b"data")

    def fail(_src, out):
        out.write(b"da")
        if replaced:  # a concurrent overwrite put its file there meanwhile
            (tmp_path / "other").write_bytes(b"theirs")
            os.replace(tmp_path / "other", dst)
        raise OSError("no space left")

    monkeypatch.setattr(publish.shutil, "copyfileobj", fail)
    with pytest.raises(OSError, match="no space"):
        publish._copy_new(str(src), str(dst))

    assert (dst.read_bytes() == b"theirs") if replaced else not dst.exists()


class _LanceExt(pa.ExtensionType):
    def __init__(self):
        super().__init__(pa.binary(), "lance.test")

    def __arrow_ext_serialize__(self):
        return b""

    @classmethod
    def __arrow_ext_deserialize__(cls, storage_type, serialized):
        return cls()


@pytest.mark.parametrize(
    "make,expected",
    [
        (pa.list_, pa.list_(pa.binary())),
        (pa.large_list, pa.large_list(pa.binary())),
        (lambda t: pa.list_(t, 2), pa.list_(pa.binary(), 2)),
        (
            lambda t: pa.struct([("b", pa.list_(t))]),
            pa.struct([("b", pa.list_(pa.binary()))]),
        ),
        (lambda t: pa.map_(pa.string(), t), pa.map_(pa.string(), pa.binary())),
    ],
)
def test_lance_extension_types_read_as_storage_when_nested(make, expected):
    assert (
        arrow_format._storage_field(pa.field("a", make(_LanceExt()))).type == expected
    )


def test_read_lance_table_with_nested_lance_extension(tmp_dir, test_session):
    import lance.arrow

    uris = lance.arrow.ImageURIArray.from_uris(["file:///a.png"])
    table = pa.table(
        {"id": [7], "img": uris, "imgs": pa.ListArray.from_arrays([0, 1], uris)}
    )
    lance.write_dataset(table, tmp_dir / "ext.lance")
    rl = partial(
        dc.read_lance, tmp_dir.joinpath("ext.lance").as_uri(), session=test_session
    )
    assert rl().select("id").to_values("id") == [7]
    assert rl().to_list("id", "img", "imgs") == [
        (7, "file:///a.png", ["file:///a.png"])
    ]


@pytest.mark.parametrize(
    "uri,cfg,so,expected",
    [
        # an upper-case secret signs the requests too, an empty one does not
        (
            "s3://b",
            {"anon": True},
            {"AWS_ACCESS_KEY_ID": "k"},
            {"AWS_ACCESS_KEY_ID": "k"},
        ),
        (
            "s3://b",
            {"anon": True},
            {"aws_access_key_id": ""},
            {"aws_skip_signature": "true", "aws_access_key_id": ""},
        ),
        # the endpoint the options set decides on plain HTTP
        (
            "s3://b",
            None,
            {"aws_endpoint": "http://h"},
            {"aws_endpoint": "http://h", "allow_http": "true"},
        ),
        (
            "s3://b",
            {"client_kwargs": {"endpoint_url": "http://h"}},
            {"aws_endpoint": "https://h"},
            {"aws_endpoint": "https://h"},
        ),
        # an option given in another case replaces the config's
        (
            "s3://b",
            {"anon": True},
            {"AWS_SKIP_SIGNATURE": "false"},
            {"AWS_SKIP_SIGNATURE": "false"},
        ),
        # a connection string fills a name the config leaves unset
        (
            "az://b",
            {"account_name": None, "connection_string": "AccountName=a"},
            None,
            {"azure_storage_account_name": "a"},
        ),
        (
            "az://b",
            {"connection_string": "DefaultEndpointsProtocol=http;AccountName=a"},
            None,
            {"azure_storage_account_name": "a", "allow_http": "true"},
        ),
    ],
)
def test_lance_storage_options_merge_the_given_options(uri, cfg, so, expected):
    assert lance_io.lance_storage_options(uri, cfg, so) == expected


def test_lance_storage_options_applies_fsspec_gcs_anon_config(monkeypatch):
    from fsspec.config import conf

    monkeypatch.setitem(conf, "gs", {"anon": True})
    assert lance_io.lance_storage_options("gs://public/a.lance", {}) == {
        "google_skip_signature": "true"
    }
    assert lance_io.lance_storage_options(
        "gs://public/a.lance", {}, {"google_service_account": "/sa.json"}
    ) == {"google_service_account": "/sa.json"}


def test_lance_azure_connection_string_overrides_conf_account_and_key(monkeypatch):
    from fsspec.config import conf

    monkeypatch.setitem(
        conf,
        "az",
        {
            "account_name": "defaultaccount",
            "account_key": "defaultkey",
            "sas_token": "defaultsas",
        },
    )
    opts = lance_io.lance_storage_options(
        "az://container/tbl.lance",
        {"connection_string": "AccountName=callaccount;AccountKey=callkey"},
    )
    assert opts == {
        "azure_storage_account_name": "callaccount",
        "azure_storage_account_key": "callkey",
    }


def test_lance_s3_explicit_storage_options_strip_inherited_session_token(monkeypatch):
    from fsspec.config import conf

    monkeypatch.setitem(
        conf,
        "s3",
        {"key": "OLD-KEY", "secret": "OLD-SECRET", "token": "OLD-TOKEN"},
    )
    opts = lance_io.lance_storage_options(
        "s3://bucket/tbl.lance",
        {},
        {"AWS_ACCESS_KEY_ID": "NEW-KEY", "AWS_SECRET_ACCESS_KEY": "NEW-SECRET"},
    )
    assert opts == {
        "AWS_ACCESS_KEY_ID": "NEW-KEY",
        "AWS_SECRET_ACCESS_KEY": "NEW-SECRET",
    }


def test_lance_s3_explicit_config_credentials_override_conf_anon_true(monkeypatch):
    from fsspec.config import conf

    monkeypatch.setitem(conf, "s3", {"anon": True})
    opts = lance_io.lance_storage_options(
        "s3://bucket/tbl.lance", {"key": "EK", "secret": "ES"}
    )
    assert opts == {"aws_access_key_id": "EK", "aws_secret_access_key": "ES"}


def test_lance_azure_connection_string_sdk_semantics_and_ini_bool(monkeypatch):
    from fsspec.config import conf

    assert lance_io.lance_storage_options(
        "az://c/tbl.lance",
        {"connection_string": "accountname=callacct;accountkey=callkey"},
    ) == {
        "azure_storage_account_name": "callacct",
        "azure_storage_account_key": "callkey",
    }

    assert lance_io.lance_storage_options(
        "az://c/tbl.lance",
        {
            "connection_string": (
                "DefaultEndpointsProtocol=https;AccountName=govacct;"
                "AccountKey=govkey;EndpointSuffix=core.usgovcloudapi.net"
            )
        },
    ) == {
        "azure_storage_account_name": "govacct",
        "azure_storage_account_key": "govkey",
        "azure_storage_endpoint": "https://govacct.blob.core.usgovcloudapi.net",
    }

    assert lance_io.lance_storage_options(
        "az://c/tbl.lance", {"connection_string": "UseDevelopmentStorage=true"}
    ) == {"azure_storage_use_emulator": "true"}

    assert lance_io.lance_storage_options(
        "az://c/tbl.lance",
        {
            "connection_string": (
                "BlobEndpoint=https://acct.blob.core.windows.net/c?sv=2023&sig=abc"
            )
        },
    ) == {
        "azure_storage_endpoint": "https://acct.blob.core.windows.net/c",
        "azure_storage_sas_key": "sv=2023&sig=abc",
    }

    monkeypatch.setitem(conf, "az", {"anon": "false", "account_name": "acct"})
    assert lance_io.lance_storage_options("az://c/tbl.lance", {}) == {
        "azure_storage_account_name": "acct"
    }


def test_lance_s3_short_aliases_and_single_field_override(monkeypatch):
    from fsspec.config import conf

    monkeypatch.setitem(
        conf,
        "s3",
        {"key": "OLDK", "secret": "OLDS", "token": "OLDT"},
    )
    assert lance_io.lance_storage_options(
        "s3://b/tbl.lance",
        {},
        {"access_key_id": "NK", "secret_access_key": "NS"},
    ) == {"access_key_id": "NK", "secret_access_key": "NS"}

    monkeypatch.setitem(conf, "s3", {"key": "OLDK", "secret": "OLDS"})
    assert lance_io.lance_storage_options(
        "s3://b/tbl.lance",
        {},
        {"aws_secret_access_key": "NS"},
    ) == {"aws_access_key_id": "OLDK", "aws_secret_access_key": "NS"}


@pytest.mark.parametrize("storage_version", ["2.0", None])
def test_read_lance_blob_columns_as_bytes(tmp_dir, test_session, storage_version):
    rl = partial(dc.read_lance, session=test_session)
    meta, lb = {b"lance-encoding:blob": b"true"}, pa.large_binary()
    blob = pa.field("payload", lb, metadata=meta)
    nested = pa.StructArray.from_arrays([pa.array([b"n1", b"n2"], lb)], fields=[blob])
    data = pa.table(
        {"payload": pa.array([b"a", b"bb"], lb), "nested": nested, "name": ["x", "y"]},
        schema=pa.schema(
            [blob, pa.field("nested", nested.type), ("name", pa.string())]
        ),
    )
    kw = {} if storage_version is None else {"data_storage_version": storage_version}
    lance.write_dataset(data, t := tmp_dir / "blob.lance", **kw)

    rows = rl(t).order_by("name")
    assert rows.to_list("name", "payload", "nested.payload") == [
        ("x", b"a", b"n1"),
        ("y", b"bb", b"n2"),
    ]
    assert rl(t).filter(C("name") == "y").to_values("payload") == [b"bb"]
    assert rows.to_values("source")[1].read() == {
        "payload": b"bb",
        "nested": {"payload": b"n2"},
        "name": "y",
    }


@pytest.mark.skipif(
    int(lance.__version__.split(".")[0]) < 15,
    reason="pylance 14 can't read a blob column of a data file",
)
def test_read_lance_file_blob_reads_as_lance_describes_it(tmp_dir, test_session):
    rl = partial(dc.read_lance, session=test_session)
    meta, lb = {b"lance-encoding:blob": b"true"}, pa.large_binary()
    schema = pa.schema([pa.field("payload", lb, metadata=meta), ("name", pa.string())])
    data = pa.table({"payload": [b"a", b"bb"], "name": ["x", "y"]}, schema=schema)
    lance.write_dataset(data, t := tmp_dir / "blob.lance")
    # a file's blob reads as where its bytes are, as Lance reads it
    shutil.copy(next((t / "data").glob("*.lance")), f := tmp_dir / "f.lance")
    (desc,) = rl(f).filter(C("name") == "y").to_values("payload")
    assert (desc.position, desc.size) == (64, 2)


def test_read_lance_counts_blob_rows_without_reading_blobs(
    tmp_dir, test_session, monkeypatch
):
    meta, lb = {b"lance-encoding:blob": b"true"}, pa.large_binary()
    schema = pa.schema([pa.field("payload", lb, metadata=meta)])
    lance.write_dataset(
        pa.table({"payload": [b"a", b"bb"]}, schema=schema), t := tmp_dir / "b.lance"
    )
    scanned, scanner = [], lance.LanceFragment.scanner

    def spy(self, *args, **kwargs):
        scanned.append(tuple(kwargs["columns"]))
        return scanner(self, *args, **kwargs)

    monkeypatch.setattr(lance.LanceFragment, "scanner", spy)
    assert dc.read_lance(t, session=test_session).count() == 2
    assert scanned == [()]
    assert dc.read_lance(t, session=test_session, source=False).count() == 2
    if test_session.catalog._allows_local_storage():
        registered = dc.register_dataset("blobs", t, session=test_session)
        scanned.clear()
        assert registered.count() == 2
        assert scanned == []
        assert registered.filter(dc.C("sys.id") >= 1).count() == 2
        assert scanned == [()]


def test_decode_lance_schema_keeps_nullability():
    schema = pa.schema([pa.field("a", pa.int64(), nullable=False)])
    assert (
        not arrow_format.decode_struct_schema(schema, dc_read=True).field("a").nullable
    )


def test_to_lance_file_names_an_existing_file(tmp_dir, test_session, mocker):
    chain = dc.read_values(a=[1], session=test_session)
    chain.to_lance(path := tmp_dir / "a.lance", table=False)
    write = mocker.spy(arrow_write, "staged_file")
    with pytest.raises(FileExistsError, match="File already exists"):
        chain.to_lance(path, table=False, mode="create")
    write.assert_not_called()


def test_read_lance_legacy_file_with_null_in_required_column(tmp_path, test_session):
    schema = pa.schema(
        [("x", pa.int64())],
        metadata={
            arrow_format.DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY: dc.json.dumps(
                SignalSchema({"x": int}).serialize()
            ).encode()
        },
    )
    path = tmp_path / "legacy.lance"
    _write_lance(path, {"x": [1, None]}, schema)
    assert dc.read_lance(path, session=test_session).to_values("x") == [1, None]


def test_read_lance_ignores_datachain_metadata_a_table_outgrew(tmp_dir, test_session):
    dc.read_values(x=[1, 2], session=test_session).to_lance(path := tmp_dir / "t.lance")
    ds = lance.dataset(path)
    ds.add_columns({"y": "concat('00', CAST(x AS STRING))"})
    ds.drop_columns(["x"])
    ds.alter_columns({"path": "y", "name": "x"})
    chain = dc.read_lance(path, session=test_session)
    assert sorted(chain.to_values("x")) == ["001", "002"]


@pytest.mark.skipif(sys.platform == "win32", reason="a backslash separates on Windows")
def test_to_lance_keeps_a_trailing_backslash_of_a_name(tmp_dir, test_session):
    chain = dc.read_values(a=[1], session=test_session)
    chain.to_lance(tmp_dir / "a.lance\\", table=False)
    assert (tmp_dir / "a.lance\\").is_file()
    assert not (tmp_dir / "a.lance").exists()


def test_read_lance_probes_a_bucket_once(tmp_dir, test_session, mocker):
    from datachain.lib.dc import lance as lance_dc

    for name in ("a", "b"):
        _write_lance(tmp_dir / f"{name}.lance", {"a": [1]})
    probe = mocker.spy(lance_dc, "client_configs")
    paths = [(tmp_dir / "a.lance").as_uri(), (tmp_dir / "b.lance").as_uri()]
    assert dc.read_lance(paths, session=test_session).to_values("a") == [1, 1]
    assert probe.call_count == 1


def test_read_lance_legacy_table_with_model_list_as_json(tmp_path, test_session):
    schema = SignalSchema({"items": list[Item]})
    physical = pa.schema(
        [pa.field("items", pa.string(), metadata={b"datachain:json": b"true"})],
        metadata={
            arrow_format.DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY: dc.json.dumps(
                schema.serialize()
            ).encode()
        },
    )
    path = tmp_path / "legacy.lance"
    lance.write_dataset(
        pa.table({"items": ['[{"a":7,"b":"ok"}]']}, schema=physical), path
    )
    assert dc.read_lance(path, session=test_session).to_values("items") == [[IT7]]


@pytest.mark.parametrize("as_table", [False, True])
@pytest.mark.parametrize(
    "drop_fields", [("md5",), ("is_deleted",), ("md5", "is_deleted")]
)
def test_read_lance_hydrates_legacy_file_missing_added_fields(
    tmp_dir, test_session, as_table, drop_fields
):
    key = arrow_format.DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY

    src = tmp_dir / f"current_{'_'.join(drop_fields)}.lance"
    dc.read_values(
        file=[
            File(source="gs://b", path="a.txt", size=5, etag="e1", md5="m1"),
            File(source="gs://b", path="b.txt", size=6, etag="e2", md5="m2"),
        ],
        opt_file=[
            File(source="gs://b", path="opt.txt", size=3, etag="eo", md5="mo"),
            None,
        ],
        output={"file": File, "opt_file": File | None},
        session=test_session,
    ).to_lance(src, table=False)

    raw = lance.file.LanceFileReader(str(src)).read_all().to_table()
    drop_set = set(drop_fields)
    new_fields, new_cols = [], []
    for f, col in zip(raw.schema, raw.columns, strict=True):
        if pa.types.is_struct(f.type):
            sub_fields = [sf for sf in f.type if sf.name not in drop_set]
            sub_arrs = [col.combine_chunks().field(sf.name) for sf in sub_fields]
            new_fields.append(pa.field(f.name, pa.struct(sub_fields)))
            new_cols.append(pa.StructArray.from_arrays(sub_arrs, fields=sub_fields))
        else:
            new_fields.append(f)
            new_cols.append(col)

    meta = dict(raw.schema.metadata)
    ss = json.loads(meta[key])
    for ct in ss.get("_custom_types", {}).values():
        if isinstance(ct, dict) and "fields" in ct:
            for field in drop_set:
                ct["fields"].pop(field, None)
    meta[key] = json.dumps(ss).encode()
    legacy_schema = pa.schema(new_fields, metadata=meta)
    legacy_table = pa.Table.from_arrays(new_cols, schema=legacy_schema)

    decoded = arrow_format.decode_struct_schema(legacy_schema, validate_metadata=True)
    assert key in (decoded.metadata or {})

    suffix = "_".join(drop_fields)
    target = tmp_dir / (
        f"legacy_{suffix}_table.lance" if as_table else f"legacy_{suffix}_file.lance"
    )
    if as_table:
        lance.write_dataset(legacy_table, target)
    else:
        with LanceFileWriter(str(target), legacy_schema) as w:
            for b in legacy_table.to_batches():
                w.write_batch(b)
            w.add_schema_metadata(key.decode(), meta[key].decode())

    if test_session.catalog._allows_local_storage():
        registered = dc.register_dataset("legacy_lance", target, session=test_session)
        assert registered.order_by("file.path").to_list(
            "file.is_deleted", "opt_file.is_deleted"
        ) == [(False, False), (False, None)]
    loaded = dc.read_lance(target, session=test_session).order_by("file.path")
    files = loaded.to_values("file")
    opts = loaded.to_values("opt_file")
    assert all(isinstance(f, File) for f in files)
    defaults = {"md5": "", "is_deleted": False}
    for field in drop_fields:
        default = defaults[field]
        assert [(f.path, getattr(f, field)) for f in files] == [
            ("a.txt", default),
            ("b.txt", default),
        ]
        assert isinstance(opts[0], File) and getattr(opts[0], field) == default
        assert opts[1] is None
        assert dc.read_lance(target, session=test_session).select(
            f"file.{field}"
        ).to_values(f"file.{field}") == [default, default]
        assert dc.read_lance(target, session=test_session).select(
            f"opt_file.{field}"
        ).to_values(f"opt_file.{field}") == [default, None]

    # Externally dropping a real File column still strips stale DataChain metadata.
    broken_fields = [
        pa.field(f.name, pa.struct([sf for sf in f.type if sf.name != "path"]))
        if f.name == "file"
        else f
        for f in legacy_schema
    ]
    broken = arrow_format.decode_struct_schema(
        pa.schema(broken_fields, metadata=meta), validate_metadata=True
    )
    assert key not in (broken.metadata or {})


_WRITER_DROPPED_FILE_CASES = [
    ("md5", File(source="gs://b", path="a.txt", size=5, etag="e1", md5="abc123")),
    (
        "is_deleted",
        File(
            source="gs://b",
            path="gone.txt",
            size=0,
            version="deleted:2",
            etag="",
            is_latest=False,
            is_deleted=True,
        ),
    ),
]


@pytest.mark.parametrize("as_table", [False, True])
@pytest.mark.parametrize(("field", "file_obj"), _WRITER_DROPPED_FILE_CASES)
def test_read_lance_strips_metadata_when_writer_advertised_file_field_is_dropped(
    tmp_dir, test_session, as_table, field, file_obj
):
    key = arrow_format.DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY

    path = tmp_dir / f"modern_{field}_table.lance"
    dc.read_values(file=[file_obj], session=test_session).to_lance(path)
    ds = lance.dataset(path)
    ds.drop_columns([f"file.{field}"])
    raw_schema = ds.schema
    if not as_table:
        path = tmp_dir / f"modern_{field}_file.lance"
        _write_lance(path, ds.to_table())
        raw_schema = lance_io.lance_file_reader()(str(path)).metadata().schema

    assert key in raw_schema.metadata
    decoded = arrow_format.decode_struct_schema(raw_schema, validate_metadata=True)
    assert key not in (decoded.metadata or {})
    loaded = dc.read_lance(path, session=test_session)
    assert f"file.{field}" not in loaded.signals_schema.values
    (row_file,) = loaded.to_values("file")
    assert not isinstance(row_file, File)
    assert not hasattr(row_file, field)


def test_read_lance_preserves_datachain_type_for_reordered_file_subclass(
    tmp_dir, test_session
):
    key = arrow_format.DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY

    class OwnedFile(File):
        label: int = 42
        md5: str = "prior-checksum"

    src = tmp_dir / "owned_cur.lance"
    dc.read_values(
        f=[OwnedFile(source="gs://b", path="a.txt", label=7, md5="prior-checksum")],
        session=test_session,
    ).to_lance(src, table=False)

    raw = lance.file.LanceFileReader(str(src)).read_all().to_table()
    # Reorder struct fields so label comes before md5.
    f_field = raw.schema.field("f")
    f_arr = raw.column("f").combine_chunks()
    reordered = [sf for sf in f_field.type if sf.name not in ("label", "md5")] + [
        f_field.type.field("label"),
        f_field.type.field("md5"),
    ]
    struct_arr = pa.StructArray.from_arrays(
        [f_arr.field(sf.name) for sf in reordered], fields=reordered
    )
    reordered_schema = pa.schema(
        [pa.field("f", pa.struct(reordered))], metadata=raw.schema.metadata
    )
    reordered_table = pa.Table.from_arrays([struct_arr], schema=reordered_schema)

    target = tmp_dir / "owned_legacy_order.lance"
    with LanceFileWriter(str(target), reordered_schema) as w:
        for b in reordered_table.to_batches():
            w.write_batch(b)
        w.add_schema_metadata(key.decode(), raw.schema.metadata[key].decode())

    loaded = dc.read_lance(target, session=test_session)
    (obj,) = loaded.to_values("f")
    assert isinstance(obj, OwnedFile)
    assert obj.label == 7
    assert obj.md5 == "prior-checksum"


@pytest.mark.parametrize(("field", "altered_file"), _WRITER_DROPPED_FILE_CASES)
def test_read_lance_multi_table_rejects_dropped_writer_file_field(
    tmp_dir, test_session, field, altered_file
):
    t1 = tmp_dir / f"a_intact_{field}.lance"
    t2 = tmp_dir / f"b_altered_{field}.lance"
    dc.read_values(
        file=[File(source="gs://b", path="a.txt", size=5, etag="e1", md5="m1")],
        session=test_session,
    ).to_lance(t1)
    dc.read_values(file=[altered_file], session=test_session).to_lance(t2)
    lance.dataset(t2).drop_columns([f"file.{field}"])

    with pytest.raises(ValueError, match=rf"missing file\.{field}"):
        dc.read_lance([t1, t2], session=test_session).to_values("file")


def test_failed_lance_writer_preserves_concurrent_uncommitted_fragment(
    tmp_dir, test_session
):
    shared = tmp_dir / "concurrent.lance"
    other_frag_path = None

    def chunks():
        nonlocal other_frag_path
        yield [[1]]
        # Concurrent writer creates an uncommitted fragment before _versions exists.
        other_frags = lance.fragment.write_fragments(pa.table({"w": [42]}), str(shared))
        other_frag_path = shared / "data" / str(other_frags[0].files[0].path)
        assert other_frag_path.exists()
        yield [[1.75]]

    target = File.at(shared, session=test_session)
    with pytest.raises((pa.ArrowInvalid, pa.ArrowTypeError)):
        arrow_write.write_lance(
            target, SignalSchema({"w": int}), chunks(), max_rows_per_file=1
        )

    assert other_frag_path is not None and other_frag_path.exists()
    assert [p.name for p in (shared / "data").iterdir()] == [other_frag_path.name]


def test_interrupt_after_lance_commit_preserves_committed_fragments(
    tmp_dir, test_session, monkeypatch
):
    dst = tmp_dir / "interrupted_after_commit.lance"
    real_commit = lance.LanceDataset.commit

    def commit_then_interrupt(*args, **kwargs):
        real_commit(*args, **kwargs)
        raise KeyboardInterrupt("simulated interrupt right after commit")

    monkeypatch.setattr(lance.LanceDataset, "commit", commit_then_interrupt)

    target = File.at(dst, session=test_session)
    with pytest.raises(KeyboardInterrupt):
        arrow_write.write_lance(
            target, SignalSchema({"a": int}), [[[1, 2, 3]]], max_rows_per_file=2
        )

    committed = lance.dataset(dst)
    assert committed.to_table().to_pydict() == {"a": [1, 2, 3]}
    assert sorted(dc.read_lance(dst, session=test_session).to_values("a")) == [1, 2, 3]
    for frag in committed.get_fragments():
        for df in frag.data_files():
            assert (dst / "data" / str(df.path)).exists()

    with pytest.raises(KeyboardInterrupt):
        arrow_write.write_lance(
            target, SignalSchema({"a": int}), [[[10, 20]]], mode="overwrite"
        )

    overwritten = lance.dataset(dst)
    assert overwritten.to_table().to_pydict() == {"a": [10, 20]}
    assert sorted(dc.read_lance(dst, session=test_session).to_values("a")) == [10, 20]


def test_read_lance_numeric_widening_and_deferred_conflict(tmp_dir, test_session):
    from lance.file import LanceFileWriter

    t1 = pa.table(
        {
            "id": pa.array([1], type=pa.int32()),
            "score": pa.array([0.125], type=pa.float32()),
            "bad": pa.array([10], type=pa.int64()),
        }
    )
    t2 = pa.table(
        {
            "id": pa.array([2**40], type=pa.int64()),
            "score": pa.array([1.1250000001], type=pa.float64()),
            "bad": pa.array(["abc"], type=pa.string()),
        }
    )

    # Standalone Lance files
    files_dir = tmp_dir / "files"
    files_dir.mkdir()
    for i, tbl in enumerate((t1, t2)):
        with LanceFileWriter(str(files_dir / f"{i}.lance"), tbl.schema) as writer:
            writer.write_batch(tbl)

    f_chain = dc.read_lance(files_dir.as_uri(), session=test_session)
    assert sorted(f_chain.select("id", "score").to_list("id", "score")) == [
        (1, 0.125),
        (2**40, 1.1250000001),
    ]
    assert f_chain.count() == 2
    with pytest.raises(DatasetPrepareError, match="Unable to merge"):
        f_chain.to_list()

    # Multiple Lance tables
    tbl1 = tmp_dir / "t1.lance"
    tbl2 = tmp_dir / "t2.lance"
    lance.write_dataset(t1, tbl1)
    lance.write_dataset(t2, tbl2)
    t_chain = dc.read_lance([tbl1.as_uri(), tbl2.as_uri()], session=test_session)
    assert sorted(t_chain.select("id", "score").to_list("id", "score")) == [
        (1, 0.125),
        (2**40, 1.1250000001),
    ]
    assert t_chain.count() == 2
    with pytest.raises(DatasetPrepareError, match="Unable to merge"):
        t_chain.to_values("bad")
