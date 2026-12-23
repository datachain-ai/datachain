import copy
import hashlib
import importlib.util
import json
import sqlite3
import uuid
from contextlib import closing, nullcontext

import attrs
import pyarrow as pa
import pyarrow.csv as pcsv
import pyarrow.parquet as pq
import pytest
import sqlalchemy as sa
from sqlalchemy.sql.elements import quoted_name

import datachain as dc
from datachain import C, func
from datachain.lib import arrow, listing, signal_schema, udf
from datachain.lib.dc import database
from datachain.query import dataset as ds
from datachain.query import pushdown as pd
from datachain.query.session import Session
from datachain.sql.functions import path as pathfunc
from tests.utils import skip_if_not_sqlite, unnarrowed

HAS_LANCE = importlib.util.find_spec("lance") is not None
_UUID = uuid.UUID("12345678-1234-5678-1234-567812345678")
_UT = sa.Uuid(as_uuid=False)
_UUID_LIT = sa.literal(str(_UUID), _UT)
_UUID_VAR = sa.literal(str(_UUID), sa.String().with_variant(_UT, "sqlite"))
_ROUNDED, _CHAR = sa.literal(2**53 + 1, sa.Float()), sa.literal("a", sa.CHAR(1))
_TBL = pa.table(
    {
        "id": [1, 2, 3, 4, 5, 6],
        "MixVal": [10, 20, None, 40, 20, 2**53],
        "tag": ["a", None, "b", "c", _UUID.hex, "b"],
        "flag": [True, False, None, True, False, True],
        "ok": [False, True, False, True, False, True],
        "extra": ["e1", "e2", "e3", "e4", "e5", "e6"],
    }
)


def _write_source(kind: str, tmp_dir, session, *, settings=None):
    kw = {"session": session, **({"settings": settings} if settings else {})}
    if kind == "lerobot":
        d = tmp_dir / "src_lerobot"
        if not d.exists():
            ep = d / "meta/episodes/chunk-000"
            ep.mkdir(parents=True)
            dpath = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
            vpath = (
                "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
            )
            info = {
                "codebase_version": "v3.0",
                "fps": 10,
                "data_path": dpath,
                "video_path": vpath,
                "features": {"cam": {"dtype": "video"}},
            }
            (d / "meta/info.json").write_text(json.dumps(info))
            dp = d / dpath.format(chunk_index=0, file_index=0)
            dp.parent.mkdir(parents=True)
            n = len(_TBL)
            pq.write_table(
                pa.table({"index": list(range(n)), "episode_index": list(range(n))}),
                dp,
            )
            vp = d / vpath.format(video_key="cam", chunk_index=0, file_index=0)
            vp.parent.mkdir(parents=True)
            vp.write_bytes(b"x")
            tbl = _TBL
            for col_name, vals in (
                ("episode_index", list(range(n))),
                ("length", [1] * n),
                ("data/chunk_index", [0] * n),
                ("data/file_index", [0] * n),
                ("dataset_from_index", list(range(n))),
                ("dataset_to_index", list(range(1, n + 1))),
                ("videos/cam/chunk_index", [0] * n),
                ("videos/cam/file_index", [0] * n),
                ("videos/cam/from_timestamp", [0.0] * n),
                ("videos/cam/to_timestamp", [1.0] * n),
            ):
                tbl = tbl.append_column(col_name, pa.array(vals))
            pq.write_table(tbl.slice(0, 0), ep / "file-000.parquet")
            pq.write_table(tbl.slice(0, 3), ep / "file-001.parquet", row_group_size=2)
            pq.write_table(tbl.slice(3, 3), ep / "file-002.parquet", row_group_size=2)
        return dc.read_lerobot(d.as_uri(), **kw)
    if kind == "database":
        p = tmp_dir / "src.db"
        if not p.exists():
            cols = [n.lower() for n in _TBL.column_names]
            rows = list(
                zip(*(_TBL[n].to_pylist() for n in _TBL.column_names), strict=True)
            )
            with closing(sqlite3.connect(p)) as con, con:
                con.execute(f"CREATE TABLE t ({', '.join(cols)})")
                q = f"INSERT INTO t VALUES ({', '.join('?' * len(cols))})"  # noqa: S608
                con.executemany(q, rows)
        return dc.read_database("SELECT * FROM t", f"sqlite:///{p}", **kw)
    if kind in ("parquet_multi", "external_parquet", "csv"):
        sub = "csv" if kind == "csv" else "parquet_multi"
        d = tmp_dir / f"src_{sub}"
        if not d.exists():
            d.mkdir()
            if sub == "parquet_multi":
                pq.write_table(_TBL.slice(0, 0), d / "00_empty.parquet")
                pq.write_table(_TBL.slice(0, 3), d / "01.parquet", row_group_size=2)
                pq.write_table(_TBL.slice(3, 3), d / "02.parquet", row_group_size=2)
            else:
                pcsv.write_csv(_TBL.slice(0, 3), d / "01.csv")
                pcsv.write_csv(_TBL.slice(3, 3), d / "02.csv")
        if kind == "external_parquet":
            c = dc.register_dataset(
                f"ext_pq_{session.name}", f"{d.as_uri()}/", session=session
            )
            return c.settings(**settings) if settings else c
        fn = dc.read_parquet if kind == "parquet_multi" else dc.read_csv
        return fn(f"{d.as_uri()}/", **kw)
    if not HAS_LANCE:
        pytest.skip("lance is not installed")
    if kind == "lance_file":
        from lance.file import LanceFileWriter

        p = tmp_dir / "single.lance"
        if not p.exists():
            with LanceFileWriter(str(p), _TBL.schema) as w:
                w.write_batch(_TBL)
        return dc.read_lance(p.as_uri(), **kw)
    import lance

    ds_dir = tmp_dir / "table.lance"
    if not ds_dir.exists():
        lance.write_dataset(_TBL, ds_dir, max_rows_per_file=2)
    return dc.read_lance(ds_dir.as_uri(), **kw)


@pytest.fixture(
    params=[
        "parquet_multi",
        "external_parquet",
        "lerobot",
        "lance_file",
        "lance_table",
        "csv",
        "database",
    ]
)
def source_kind(request, catalog):
    if request.param == "external_parquet" and not catalog._allows_local_storage():
        pytest.skip(
            "local external datasets require a metastore allowing local storage"
        )
    return request.param


def _rows(c, *cols):
    return c.order_by("id").to_list(*(cols or ("id",)))


def _cold(kind, tmp_dir, catalog, run, extra=None, ref=False):
    with (
        Session("ref" if ref else "pushed", catalog=catalog) as s,
        unnarrowed() if ref else nullcontext(),
    ):
        cfg = {"ephemeral": True, **(extra or {})}
        return run(_write_source(kind, tmp_dir, s, settings=cfg))


def _assert_matches(kind, tmp_dir, catalog, run, extra=None):
    pushed = _cold(kind, tmp_dir, catalog, run, extra)
    assert pushed == _cold(kind, tmp_dir, catalog, run, extra, ref=True)
    return pushed


def test_pushdown_contract_and_planner_validation():
    known, a, b, k = ("a", "b", "MixCol", "nested__k"), C("a"), C("b"), C("nested__k")
    mine, other = sa.table("mine", sa.column("a")), sa.table("other", sa.column("a"))
    grp, neg = sa.sql.elements.Grouping(a == 1), ~((a == 1) | (b == 2))
    val = lambda *xs: pd.validate_terms(xs, known, table=mine)  # noqa: E731
    ok = val((a == 1) & (b == 2), grp, neg, mine.c.a == 5, k == 9, a == _CHAR)
    assert len(ok) == 7 and ok[2] is grp and ok[3] is neg
    assert not val(C("A") == 1, C("unknown") == 1, other.c.a == 1, sa.true())
    assert not val(sa.text("a = 1"), (a == 1) | sa.text("b = 2"))
    assert not val(sa.literal_column("a") == 1, a == sa.bindparam("p", 1))
    assert not val(sa.column(quoted_name("a", False)).is_(None))
    assert not val(a.between(3, 2, symmetric=True))
    assert not val(a == sa.bindparam(None, callable_=lambda: 1), a > sa.func.random())
    assert not val(a.in_(sa.select(sa.literal(1))), (a == _UUID_LIT).label("k"))
    from datachain.lib.listing_filter import _is_listing_node

    braces = listing.PathFilter(
        alternatives=((("glob", "*.json"), ("pattern", "**/*.json")), (("glob", "d"),))
    ).sql(a)[0]
    labels = ((a == 1).label("k"), a.label("x") == 3, (a == _ROUNDED).label("k"))
    paths = (a.glob("*.json"), a.like("d/%"), pathfunc.parent(a) == "d", braces)
    listing_only = (*labels, *paths, (func.path.parent("a") == "d").get_column())
    assert pd.build_request([ds.SQLFilter(listing_only)], known, table=mine) is None
    lval = lambda *xs: pd.validate_terms(  # noqa: E731
        xs, known, table=mine, extra_node=_is_listing_node
    )
    assert len(lval(*listing_only)) == 8
    assert not lval(
        sa.case(else_=sa.false()),
        other.c.a.op("GLOB", is_comparison=True)("*.json"),
        a.like(sa.bindparam("p", "d/%")),
        pathfunc.parent(other.c.a) == "d",
        pathfunc.parent(a) == sa.func.random(),
        sa.case((other.c.a == 1, sa.true()), else_=sa.false()),
    )

    req, R, ab = pd.build_request, pd.ReadRequest, ("a", "b")  # noqa: N806
    assert req([ds.SQLCount()], ab) == R(frozenset(), ())
    assert req([ds.SQLSelect((a, C("sys__rand")))], ab) is None
    assert req([ds.SQLSelect((a, C("SYS__RAND")))], ab) is None
    assert req([ds.SQLSelect((a, C("sys__rand")))], ab, stable_row_ids=True) == R(
        frozenset({"a"}), ()
    )
    sys_s = [ds.SQLFilter((a == 1,)), ds.SQLSelect((a, C("sys__id")))]
    assert req(sys_s, ab) == R(frozenset({"a"}), ())
    st = req(sys_s, ab, stable_row_ids=True)
    assert st is not None and len(st.terms) == 1
    assert req([ds.SQLFilter((C("ROWID") == 1, a == 1))], ab) is None
    assert req([ds.SQLLimit(3)], ab, allow_limit=True) == R(None, (), 3)
    assert req([ds.SQLLimit(3), ds.SQLOffset(1)], ab, allow_limit=True) is None
    assert (
        pd._read_limit([ds.SQLSelect((other.c.a,)), ds.SQLLimit(3)], table=mine) is None
    )
    assert pd._read_limit([ds.SQLSelect((mine.c.a,)), ds.SQLLimit(3)], table=mine) == 3
    assert pd.sf.between_bounds(a.between(1, 5).right) == (1, 5)
    assert pd.sf.between_bounds(sa.sql.elements.ClauseList(sa.literal(1))) is None


_NULL = C("mixval").is_(None) | ((C("mixval") != 20) & C("tag").not_in(["a"]))
_GRP = sa.sql.elements.Grouping(C("flag") == sa.false())
_NEG = ~((C("id") == 1) | (C("id") == 4))
_RND = (C("mixval") == _ROUNDED).label("k")
_UVAR = (C("tag") == _UUID_VAR).label("k")
_RANGE = (
    C("id").between(1, 5) & ~C("mixval").between(35, 50) & C("id").not_in([3])
) | (C("id").in_([1, 3, 6]) & C("mixval").is_not(None))


def _merge(c):
    return c.filter(C("id") <= 4).merge(c.filter(C("id") >= 3), on="id", rname="r_")


_CASES = {
    "select": lambda c: _rows(c.select("id", "mixval"), "id", "mixval"),
    "mixed_raw": lambda c: _rows(c.filter(C("mixval") == 20), "id", "tag"),
    "nulls": lambda c: _rows(c.filter(_NULL), "id", "tag"),
    "not_bool": lambda c: _rows(c.filter(~C("flag"))),
    "grp_neg": lambda c: _rows(c.filter(_GRP, _NEG)),
    "char_lit": lambda c: _rows(c.filter(C("tag") == _CHAR), "id", "tag"),
    "rounded": lambda c: _rows(c.filter(_RND), "id", "mixval"),
    "uuid_var": lambda c: _rows(c.filter(_UVAR), "id", "tag"),
    "between_in": lambda c: _rows(c.filter(_RANGE), "id", "mixval", "tag"),
    "mutate": lambda c: _rows(c.mutate(id=C("id") + 100).filter(C("id") == 102)),
    "union_arms": lambda c: _rows(c.filter(C("id") <= 2).union(c.filter(C("id") >= 5))),
    "union_after": lambda c: _rows(c.union(c).filter(C("mixval") == 20)),
    "merge": lambda c: _rows(_merge(c), "id", "r_tag"),
    "subtract": lambda c: _rows(c.subtract(c.filter(C("id") > 3), on="id")),
}


@pytest.mark.parametrize("case", list(_CASES))
def test_pushdown_conformance(source_kind, tmp_dir, catalog, case):
    _assert_matches(source_kind, tmp_dir, catalog, _CASES[case])


def test_pushdown_conformance_sys_id(source_kind, tmp_dir, catalog):
    run = lambda c: _rows(c.filter(C("mixval") == 20), "id", "sys.id")  # noqa: E731
    pushed = _cold(source_kind, tmp_dir, catalog, run)
    ref = _cold(source_kind, tmp_dir, catalog, run, ref=True)
    assert [r[0] for r in pushed] == [r[0] for r in ref] == [2, 5]
    if source_kind in ("external_parquet", "csv"):
        assert pushed == ref
    elif source_kind == "database":
        # Pushed DB filters keep NULL rows (OR col IS NULL), so the read writes
        # 3 rows (numbered 1..3) before SQL drops the NULL row.
        ids = {r[1] for r in pushed}
        assert len(ids) == len(pushed) and ids <= {1, 2, 3}
    else:
        # For non-external pushed reads, sys.id numbers the table the read writes.
        assert sorted(r[1] for r in pushed) == list(range(1, len(pushed) + 1))


def test_pushdown_conformance_mixed_case_query_column(source_kind, tmp_dir, catalog):
    run = lambda c: _rows(c.filter(C("MIXVAL") == 20), "id", "mixval")  # noqa: E731
    if catalog.warehouse.db.dialect.name == "sqlite":
        _assert_matches(source_kind, tmp_dir, catalog, run)
    else:
        pat = (
            r"(?is)(unknown|missing|no such|does not exist).*MIXVAL"
            r"|MIXVAL.*(unknown|not found|does not exist)"
        )
        with pytest.raises(Exception, match=pat) as err:
            _cold(source_kind, tmp_dir, catalog, run)
        with pytest.raises(type(err.value), match=pat):
            _cold(source_kind, tmp_dir, catalog, run, ref=True)


def test_filter_volatile_and_char(tmp_dir, test_session, monkeypatch):
    c = _write_source("parquet_multi", tmp_dir, test_session)
    pushed, orig = [], arrow.filter_batches
    spy = lambda d, *a, **kw: (pushed.append(a), orig(d, *a, **kw))[1]  # noqa: E731
    monkeypatch.setattr(arrow, "filter_batches", spy)
    if test_session.catalog.warehouse.db.dialect.name == "sqlite":
        rnd = c.filter(C("id") > sa.func.random() * 0 + 4)
        assert rnd.order_by("id").to_values("id") == [5, 6] and pushed == []
    assert c.filter(C("tag") == _CHAR).to_values("id") == [1] and not pushed


def test_physical_switch_chunked_and_delta(tmp_dir, test_session, arrow_reads):
    c, ids = _write_source("parquet_multi", tmp_dir, test_session), [1, 2, 3, 4, 5, 6]

    def _expect(pred):
        assert arrow_reads and all(pred(x) for x in arrow_reads)
        arrow_reads.clear()

    assert c.select("id").order_by("id").to_values("id") == ids
    _expect(lambda x: x == ["id"])
    arm = c.select("id")
    with unnarrowed():
        assert len(arm.union(arm).to_values("id")) == 12
    _expect(lambda x: "extra" in x)
    assert sorted(c.chunk(0, 1).select("id").to_values("id")) == ids
    _expect(lambda x: x == ["id"])
    uri = f"{(tmp_dir / 'src_parquet_multi').as_uri()}/"
    dc.read_storage(uri, session=test_session).save("pq_files")
    kw = {"delta": True, "delta_on": "file.path", "delta_unsafe": True}
    delta = dc.read_dataset("pq_files", session=test_session, **kw).parse_tabular()
    assert delta.select("id").order_by("id").to_values("id") == ids
    _expect(lambda x: x == ["id"])


def test_checkpoint_identity_for_narrowed_sources(tmp_dir, test_session):
    step = _write_source("parquet_multi", tmp_dir, test_session)._query.steps[-1]
    assert isinstance(step, ds.RowGenerator)
    assert isinstance(step.udf.inner, arrow.ArrowGenerator)
    S, F = ds.SQLSelect, ds.SQLFilter  # noqa: N806
    grp = sa.sql.elements.Grouping(C("id") == 2)
    neg = ~((C("id") == 1) | (C("id") == 2))
    arrow_specs = (
        [S((C("id"),))],
        [F((C("id") == 2,)), S((C("id"),))],
        [F((grp,))],
        [F((neg,))],
    )
    narrowed = [pd.narrow_step(step, sp) for sp in arrow_specs]
    assert all(len({v.udf.hash(b) for v in narrowed}) == 4 for b in (True, False))  # type: ignore[attr-defined]
    assert pd.narrow_step(step, arrow_specs[1]).udf.hash() == narrowed[1].udf.hash()  # type: ignore[attr-defined]

    class _PartArrow(arrow.ArrowGenerator):
        part: str = ""

        def hash(self, include_body: bool = True) -> str:
            return hashlib.sha256(
                (super().hash(include_body) + self.part).encode()
            ).hexdigest()

    def _part(p: str):
        g = copy.copy(step.udf.inner)
        g.__class__, g.part = _PartArrow, p  # type: ignore[attr-defined]
        s = attrs.evolve(step, udf=attrs.evolve(step.udf, inner=g))
        return pd.narrow_step(s, [F((C("id") == 2,))])

    e_nar, w_nar = _part("east"), _part("west")
    assert all(e_nar.udf.hash(b) != w_nar.udf.hash(b) for b in (True, False))  # type: ignore[attr-defined]

    class _Retaining(udf.Generator):
        def narrow(self, req: pd.ReadRequest) -> pd.Narrowed["_Retaining"]:
            return pd.Narrowed(copy.copy(self), req.terms)

        def process(self):
            yield from ()

    gen = _Retaining()
    gen.output = signal_schema.SignalSchema({"a": int, "b": int})
    gstep = attrs.evolve(
        step, udf=attrs.evolve(step.udf, inner=gen, output=gen.output.to_udf_spec())
    )
    specs = ([S((C("a"),))], [F((C("a") == 1,))], [F((C("a") == 2,))])
    vs = [pd.narrow_step(gstep, sp) for sp in specs]
    assert all(len({v.udf.hash(b) for v in vs}) == 3 for b in (True, False))  # type: ignore[attr-defined]


def test_partial_recovery_different_filter(tmp_dir, test_session, monkeypatch):
    d = tmp_dir / "two_files"
    d.mkdir()
    for name in ("01.parquet", "02.parquet"):
        pq.write_table(pa.table({"a": [1, 2], "b": [10, 20]}), d / name)
    uri, cfg = f"{d.as_uri()}/", {"batch_size": 1}
    c = dc.read_parquet(uri, session=test_session, settings=cfg)
    fail, orig = iter((False, True)), arrow.filter_batches

    def fail_second(dset, *a, **kw):
        if next(fail, False):
            raise RuntimeError("interrupted on file 2")
        return orig(dset, *a, **kw)

    monkeypatch.setattr(arrow, "filter_batches", fail_second)
    with pytest.raises(RuntimeError, match="interrupted on file 2"):
        c.filter(C("a") == 1).select("a").to_values("a")
    job = test_session.get_or_create_job()
    cps = test_session.catalog.metastore.list_checkpoints([job.id])
    assert any(cp.partial for cp in cps)
    monkeypatch.setattr(arrow, "filter_batches", orig)
    assert c.filter(C("a") == 2).select("a").to_values("a") == [2, 2]


@skip_if_not_sqlite
@pytest.mark.parametrize(
    "kind", ["parquet_multi", "lerobot", "lance_table", "csv", "database"]
)
def test_pushdown_conformance_parallel_workers(kind, tmp_dir, catalog_tmpfile):
    run = lambda c: _rows(c.filter(C("mixval") == 20), "id", "mixval")  # noqa: E731
    res = [(2, 20), (5, 20)]
    assert _assert_matches(kind, tmp_dir, catalog_tmpfile, run, {"parallel": 2}) == res


def test_filter_pushdown_columns_and_output_options(tmp_dir, catalog, monkeypatch):
    class _Row(dc.DataModel):
        id: int
        x: int | None

    p_cols, p_out = tmp_dir / "cols.parquet", tmp_dir / "out.parquet"
    pq.write_table(
        pa.table({"id": [1, 2, 3, 4], "A": [10, 20, 30, 40], "a": [0, 1, None, 2]}),
        p_cols,
        row_group_size=2,
    )
    pq.write_table(
        pa.table({"id": [1, 2, 3, 4], "x": [0, 1, None, 2]}), p_out, row_group_size=2
    )
    calls, orig = [], arrow.filter_batches
    spy = lambda d, *a, **kw: (calls.append(a), orig(d, *a, **kw))[1]  # noqa: E731
    monkeypatch.setattr(arrow, "filter_batches", spy)

    def _check(path, pred, expect_pushed: bool, **read_kw):
        uri = f"{path.as_uri()}/" if path.is_dir() else path.as_uri()
        res = []
        for name, pd_on in (("pushed", True), ("ref", False)):
            calls.clear()
            with (
                Session(name, catalog=catalog) as s,
                nullcontext() if pd_on else unnarrowed(),
            ):
                cfg = {"ephemeral": True}
                c = dc.read_parquet(uri, session=s, settings=cfg, **read_kw)
                res.append(_rows(c.filter(pred)))
            assert bool(calls) is (expect_pushed and pd_on)
        assert res[0] == res[1]

    _check(p_cols, C("c0_a") == 40, True)
    _check(p_out, C("x") == 0, True, output={"id": int, "x": int})
    _check(p_out, C("x") == 1, False, output={"id": float, "x": int})
    _check(p_out, C("x") == 1, False, output=_Row)
    for tag, tbl, pred in (
        ("type", pa.table({"id": [3, 4], "x": ["20", "30"]}), C("x") == 20),
        ("miss", pa.table({"id": [3, 4]}), C("x").is_(None) | (C("x") == 20)),
    ):
        d = tmp_dir / f"drift_{tag}"
        d.mkdir()
        pq.write_table(pa.table({"id": [1, 2], "x": [10, 20]}), d / "01.parquet")
        pq.write_table(tbl, d / "02.parquet")
        _check(d, pred, True, output={"id": int, "x": int | None})
        if tag == "miss":
            _check(d, C("id") == 4, True, output={"id": int, "x": int | None})

    from pydantic import ValidationError

    d_bad = tmp_dir / "drift_bad"
    d_bad.mkdir()
    pq.write_table(pa.table({"id": [1, 2], "x": [10, 20]}), d_bad / "01.parquet")
    pq.write_table(
        pa.table({"id": [3, 4], "x": ["NOT_AN_INT", "40"]}), d_bad / "02.parquet"
    )
    for name, pd_on in (("pushed", True), ("ref", False)):
        calls.clear()
        with (
            Session(name, catalog=catalog) as s,
            nullcontext() if pd_on else unnarrowed(),
            pytest.raises(ValidationError),
        ):
            dc.read_parquet(
                f"{d_bad.as_uri()}/",
                output={"id": int, "x": int},
                session=s,
                settings={"ephemeral": True},
            ).filter(C("id") == 4).to_list()
        assert len(calls) <= 1 if pd_on else calls == []


def test_filter_pushdown_hf_metadata_output_dict(tmp_dir, catalog, monkeypatch):
    import json as std_json

    datasets = pytest.importorskip("datasets")

    features = datasets.Features(
        {"id": datasets.Value("int64"), "x": datasets.Value("int64")}
    )
    hf_meta = std_json.dumps({"info": {"features": features.to_dict()}}).encode()
    p_hf = tmp_dir / "hf.parquet"
    pq.write_table(
        pa.table({"id": [1, 2, 3, 4], "x": [0, 1, None, 2]}).replace_schema_metadata(
            {b"huggingface": hf_meta}
        ),
        p_hf,
        row_group_size=2,
    )
    calls, orig = [], arrow.filter_batches
    spy = lambda d, *a, **kw: (calls.append(a), orig(d, *a, **kw))[1]  # noqa: E731
    monkeypatch.setattr(arrow, "filter_batches", spy)

    res = []
    for name, pd_on in (("pushed", True), ("ref", False)):
        calls.clear()
        with (
            Session(name, catalog=catalog) as s,
            nullcontext() if pd_on else unnarrowed(),
        ):
            c = dc.read_parquet(
                p_hf.as_uri(),
                output={"id": int, "x": int},
                session=s,
                settings={"ephemeral": True},
            )
            res.append(_rows(c.filter(C("id") == 2), "id", "x"))
        assert calls == []
    assert res[0] == res[1] == [(2, 1)]


def test_column_pruning_group_runs_pair_by_unnest_select_except_unit():
    from datachain.data_storage.warehouse import UnnestColumnSpec
    from datachain.query.group_runs import SQLGroupRuns
    from datachain.query.pair_by import SQLPairBy
    from datachain.query.unnest import SQLUnnest
    from datachain.sql.types import Int64

    known = ("gid", "t", "speed", "score", "tb", "val", "vtag", "items", "extra")

    # SQLGroupRuns bounds columns and reports all referenced input columns.
    gr = SQLGroupRuns(
        where=C("speed") > 10,
        partition_cols=("gid",),
        order_by=(C("t"),),
        time_col="t",
        aggregates=(sa.func.max(C("score")).label("max_score"),),
        agg_input_cols=("score",),
    )
    assert gr.bounds_columns is True
    assert pd.build_request([gr], known) == pd.ReadRequest(
        frozenset({"gid", "t", "speed", "score"}), ()
    )
    gr_raw = SQLGroupRuns(
        where=sa.text("speed > 10"),
        partition_cols=("gid",),
        order_by=(C("t"),),
    )
    assert gr_raw.used_columns() is None
    assert pd.build_request([gr_raw], known) is None

    # SQLPairBy bounds columns and reports by, value, tag, score, and tie_break cols.
    pb = SQLPairBy(
        by_cols=("gid",),
        value_cols=(("val", ""),),
        score_expr=C("score"),
        score_nullable=False,
        tie_break=((C("tb"), False, False),),
        value_tag_expr=("vtag", "arm", None),
    )
    assert pb.bounds_columns is True
    assert pd.build_request([pb], known) == pd.ReadRequest(
        frozenset({"gid", "val", "score", "tb", "vtag"}), ()
    )
    pb_raw = SQLPairBy(
        by_cols=("gid",),
        value_cols=(("val", ""),),
        score_expr=sa.text("score"),
        score_nullable=False,
    )
    assert pb_raw.used_columns() is None
    assert pd.build_request([pb_raw], known) is None

    # SQLUnnest does NOT bound columns on its own, but keeps source_col when followed
    # by a bounding step.
    un = SQLUnnest(
        source_col="items",
        output_columns=(UnnestColumnSpec(name="item", sql_type=Int64()),),
    )
    assert un.bounds_columns is False
    assert un.used_columns() == {"items"}
    assert pd.build_request([un], known) is None
    assert pd.build_request([un, ds.SQLSelect((C("item"),))], known) == pd.ReadRequest(
        frozenset({"items"}), ()
    )
    assert pd.build_request([un, ds.SQLCount()], known) == pd.ReadRequest(
        frozenset({"items"}), ()
    )

    # SQLSelectExcept does NOT bound columns on its own, but preserves pruning when
    # followed by a bounding step.
    se = ds.SQLSelectExcept(("extra",))  # type: ignore[arg-type]
    assert se.bounds_columns is False
    assert se.used_columns() == set()
    assert pd.build_request([se], known) is None
    assert pd.build_request([se, ds.SQLSelect((C("gid"),))], known) == pd.ReadRequest(
        frozenset({"gid"}), ()
    )
    assert pd.build_request(
        [se, ds.SQLGroupBy((sa.func.count().label("cnt"),), (C("gid"),))], known
    ) == pd.ReadRequest(frozenset({"gid"}), ())

    # Dropping sys__* columns aborts pruning so SQLCount never emits an empty SELECT.
    se_sys = ds.SQLSelectExcept(("sys__id", "sys__rand", "gid"))  # type: ignore[arg-type]
    assert se_sys.used_columns() is None
    assert pd.build_request([se_sys, ds.SQLCount()], known) is None


def test_parquet_column_pruning_group_runs(tmp_dir, catalog, arrow_reads):
    p = tmp_dir / "runs.parquet"
    pq.write_table(
        pa.table(
            {
                "gid": ["a", "a", "a", "b", "b"],
                "t": [1, 2, 3, 1, 2],
                "speed": [12, 15, 2, 20, 25],
                "metric": [1.0, 3.0, 5.0, 2.0, 4.0],
                "extra": ["drop1", "drop2", "drop3", "drop4", "drop5"],
            }
        ),
        p,
    )

    def _run(session):
        return (
            dc.read_parquet(p.as_uri(), session=session, settings={"ephemeral": True})
            .group_runs(
                C("speed") > 10,
                time="t",
                partition_by="gid",
                peak=dc.func.max("metric"),
            )
            .order_by("gid", "start")
            .to_list("gid", "start", "end", "count", "peak")
        )

    arrow_reads.clear()
    with Session("pushed", catalog=catalog) as s:
        pushed = _run(s)
    assert arrow_reads and all(
        set(cols) == {"gid", "t", "speed", "metric"} for cols in arrow_reads
    )
    arrow_reads.clear()
    with Session("ref", catalog=catalog) as s, unnarrowed():
        ref = _run(s)
    assert arrow_reads and all("extra" in cols for cols in arrow_reads)
    assert pushed == ref == [("a", 1, 2, 2, 3.0), ("b", 1, 2, 2, 4.0)]


def test_parquet_column_pruning_pair_by(tmp_dir, catalog, arrow_reads):
    from datachain.evals import pair_by

    p = tmp_dir / "pairs.parquet"
    pq.write_table(
        pa.table(
            {
                "prompt": ["p1", "p1", "p2", "p2"],
                "response": ["good1", "bad1", "good2", "bad2"],
                "score": [0.9, 0.1, 0.8, 0.2],
                "extra": ["drop1", "drop2", "drop3", "drop4"],
            }
        ),
        p,
    )

    def _run(session):
        chain = dc.read_parquet(
            p.as_uri(), session=session, settings={"ephemeral": True}
        )
        return (
            pair_by(chain, by="prompt", value="response", score="score")
            .order_by("prompt")
            .to_list("prompt", "high", "low", "high_score", "low_score")
        )

    arrow_reads.clear()
    with Session("pushed", catalog=catalog) as s:
        pushed = _run(s)
    assert arrow_reads and all(
        set(cols) == {"prompt", "response", "score"} for cols in arrow_reads
    )
    arrow_reads.clear()
    with Session("ref", catalog=catalog) as s, unnarrowed():
        ref = _run(s)
    assert arrow_reads and all("extra" in cols for cols in arrow_reads)
    assert (
        pushed
        == ref
        == [
            ("p1", "good1", "bad1", 0.9, 0.1),
            ("p2", "good2", "bad2", 0.8, 0.2),
        ]
    )


def test_parquet_column_pruning_unnest(tmp_dir, catalog, arrow_reads):
    from datachain.data_storage.warehouse import AbstractWarehouse

    if type(catalog.warehouse).unnest_query is AbstractWarehouse.unnest_query:
        pytest.skip("unnest_query not implemented on this warehouse")

    p = tmp_dir / "unnest.parquet"
    pq.write_table(
        pa.table(
            {
                "id": [1, 2, 3],
                "items": [[10, 20], [30], []],
                "doc": [
                    {"tags": ["x", "y"]},
                    {"tags": ["z"]},
                    {"tags": []},
                ],
                "extra": ["drop1", "drop2", "drop3"],
            }
        ),
        p,
    )

    def _read(session):
        return dc.read_parquet(
            p.as_uri(), session=session, settings={"ephemeral": True}
        )

    # unnest(...).select("item") reads only "items".
    arrow_reads.clear()
    with Session("u1", catalog=catalog) as s:
        pushed = (
            _read(s)
            .unnest("items", output="item")
            .select("item")
            .order_by("item")
            .to_values("item")
        )
    assert arrow_reads and all(cols == ["items"] for cols in arrow_reads)
    with Session("u1ref", catalog=catalog) as s, unnarrowed():
        ref = (
            _read(s)
            .unnest("items", output="item")
            .select("item")
            .order_by("item")
            .to_values("item")
        )
    assert pushed == ref == [10, 20, 30]

    # unnest(...).group_by(...) reads only partition_by + source_col.
    arrow_reads.clear()
    with Session("u2", catalog=catalog) as s:
        pushed_gb = (
            _read(s)
            .unnest("items", output="item")
            .group_by(total=dc.func.sum("item"), partition_by="id")
            .order_by("id")
            .to_list("id", "total")
        )
    assert arrow_reads and all(set(cols) == {"id", "items"} for cols in arrow_reads)
    with Session("u2ref", catalog=catalog) as s, unnarrowed():
        ref_gb = (
            _read(s)
            .unnest("items", output="item")
            .group_by(total=dc.func.sum("item"), partition_by="id")
            .order_by("id")
            .to_list("id", "total")
        )
    assert pushed_gb == ref_gb == [(1, 30), (2, 30)]

    # unnest(...).count() still reads "items" (row count depends on list lengths).
    arrow_reads.clear()
    with Session("u3", catalog=catalog) as s:
        assert _read(s).unnest("items", output="item").count() == 3
    assert arrow_reads and all(cols == ["items"] for cols in arrow_reads)

    # Nested struct unnest keeps parent struct column and prunes siblings.
    arrow_reads.clear()
    with Session("u4", catalog=catalog) as s:
        tags = (
            _read(s)
            .unnest("doc.tags", output="tag")
            .select("id", "tag")
            .order_by("id", "tag")
            .to_list("id", "tag")
        )
    assert arrow_reads and all(set(cols) == {"id", "doc"} for cols in arrow_reads)
    assert tags == [(1, "x"), (1, "y"), (2, "z")]

    # Unbounded unnest does NOT prune sibling columns.
    arrow_reads.clear()
    with Session("u5", catalog=catalog) as s:
        rows = (
            _read(s)
            .unnest("items", output="item")
            .order_by("id", "item")
            .to_list("id", "item", "extra")
        )
    assert arrow_reads and all("extra" in cols for cols in arrow_reads)
    assert rows == [(1, 10, "drop1"), (1, 20, "drop1"), (2, 30, "drop2")]


def test_parquet_column_pruning_select_except(tmp_dir, catalog, arrow_reads):
    p = tmp_dir / "se.parquet"
    pq.write_table(
        pa.table(
            {
                "id": [1, 2, 3],
                "tmp": [10, 20, 30],
                "extra": ["drop1", "drop2", "drop3"],
            }
        ),
        p,
    )

    def _read(session):
        return dc.read_parquet(
            p.as_uri(), session=session, settings={"ephemeral": True}
        )

    # DataChain.select_except("tmp") drops "tmp" via SQLSelect(["id", "extra"]).
    arrow_reads.clear()
    with Session("se1", catalog=catalog) as s:
        ids = _read(s).select_except("tmp").order_by("id").to_values("id")
    assert arrow_reads and all(set(cols) == {"id", "extra"} for cols in arrow_reads)
    assert ids == [1, 2, 3]

    # Direct DatasetQuery.select_except (SQLSelectExcept step) + select("id")
    # reads only "id".
    arrow_reads.clear()
    with Session("se2", catalog=catalog) as s:
        q = _read(s)._query.select_except("tmp").select("id").order_by("id")
        assert any(isinstance(st, ds.SQLSelectExcept) for st in q.steps)
        assert [r[0] for r in q.db_results()] == [1, 2, 3]
    assert arrow_reads and all(cols == ["id"] for cols in arrow_reads)

    # SQLSelectExcept followed by SQLGroupBy reads only the grouped column.
    arrow_reads.clear()
    with Session("se3", catalog=catalog) as s:
        q = (
            _read(s)
            ._query.select_except("tmp")
            .group_by((sa.func.count().label("cnt"),), (C("id"),))
            .order_by("id")
        )
        assert any(isinstance(st, ds.SQLSelectExcept) for st in q.steps)
        assert [(r[0], r[1]) for r in q.db_results()] == [(1, 1), (2, 1), (3, 1)]
    assert arrow_reads and all(cols == ["id"] for cols in arrow_reads)

    # SQLSelectExcept as the last step (no bounding step after) keeps all columns.
    arrow_reads.clear()
    with Session("se4", catalog=catalog) as s:
        q = _read(s)._query.select_except("tmp").order_by("id")
        rows = q.db_results()
        assert len(rows) == 3
    assert arrow_reads and all("extra" in cols for cols in arrow_reads)


def test_database_between_in_pushes_range(tmp_dir, test_session):
    c = _write_source("database", tmp_dir, test_session)
    step = c._query.steps[-1]
    assert isinstance(step, ds.RowGenerator)
    gen = step.udf.inner
    assert isinstance(gen, database._DatabaseGenerator) and gen.output is not None
    later = c.filter(_RANGE)._query.steps[len(c._query.steps) :]
    req = pd.build_request(later, gen.output.db_signals(), table=c._query.table)
    assert req is not None and req.columns is None and len(req.terms) == 1
    nar = gen.narrow(req)
    assert nar is not None and len(nar.pushed_terms) == 1
    assert nar.pushed_terms[0] is req.terms[0]
    where = str(nar.source.query).split("WHERE", 1)[1]
    assert all(
        k in where
        for k in ("id BETWEEN", "NOT BETWEEN", "NOT IN", "id IN (", "IS NOT NULL")
    )


def _write_deferred_conflict_shards(tmp_dir):
    pq.write_table(
        pa.table(
            {
                "id": pa.array([1, 2], type=pa.int32()),
                "score": pa.array([0.25, 0.75], type=pa.float32()),
                "bad": pa.array([10, 20], type=pa.int64()),
            }
        ),
        tmp_dir / "1.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "id": pa.array([2**40, 2**40 + 1], type=pa.int64()),
                "score": pa.array([1.1250000001, 2.5], type=pa.float64()),
                "bad": pa.array(["x", "y"], type=pa.string()),
            }
        ),
        tmp_dir / "2.parquet",
    )

    def _read(session, **kwargs):
        return dc.read_parquet(
            tmp_dir.as_uri(),
            session=session,
            settings={"ephemeral": True, **kwargs},
        )

    return _read


def test_parquet_deferred_schema_conflict_pushdown(tmp_dir, catalog, monkeypatch):
    from datachain.lib import arrow as arrow_mod
    from datachain.lib.dc.utils import DatasetPrepareError

    _read = _write_deferred_conflict_shards(tmp_dir)

    scans: list[dict] = []
    orig_read = arrow_mod.read_batches
    orig_filter = arrow_mod.filter_batches

    def _record(method, ds, expr, kw):
        scans.append(
            {
                "method": method,
                "columns": list(kw.get("columns", ds.schema.names)),
                "filter": expr,
                "schema": ds.schema,
            }
        )

    def _spy_read(ds, nrows=None, **kw):
        _record("read_batches", ds, None, kw)
        return orig_read(ds, nrows, **kw)

    def _spy_filter(ds, expr, keys, nested=None, **kw):
        _record("filter_batches", ds, expr, kw)
        return orig_filter(ds, expr, keys, nested, **kw)

    monkeypatch.setattr(arrow_mod, "read_batches", _spy_read)
    monkeypatch.setattr(arrow_mod, "filter_batches", _spy_filter)

    # Projected read omits "bad" from the physical Arrow scan.
    scans.clear()
    with Session("sc1", catalog=catalog) as s:
        ids = _read(s).select("id").order_by("id").to_values("id")
    assert ids == [1, 2, 2**40, 2**40 + 1]
    assert scans
    assert all(sc["method"] == "read_batches" for sc in scans)
    assert all(sc["columns"] == ["id"] for sc in scans)
    assert all("bad" not in sc["schema"].names for sc in scans)

    # Promoted integer filter with a literal exceeding int32 range MUST push down
    # via filter_batches with a non-None predicate.
    scans.clear()
    with Session("sc2", catalog=catalog) as s:
        high = (
            _read(s)
            .filter(C("id") >= 2**40)
            .select("id")
            .order_by("id")
            .to_values("id")
        )
    assert high == [2**40, 2**40 + 1]
    assert scans
    assert all(sc["method"] == "filter_batches" for sc in scans)
    assert all(sc["filter"] is not None for sc in scans)
    assert all(sc["columns"] == ["id"] for sc in scans)
    assert all("bad" not in sc["schema"].names for sc in scans)

    # SQL-only float predicate on widened float32/float64 column MUST NOT push
    # a filter into filter_batches.
    scans.clear()
    with Session("sc3", catalog=catalog) as s:
        vals = (
            _read(s)
            .filter(C("score") > 0.5)
            .select("id", "score")
            .order_by("id")
            .to_list("id", "score")
        )
    assert vals == [(2, 0.75), (2**40, 1.1250000001), (2**40 + 1, 2.5)]
    assert scans
    assert all(sc["method"] == "read_batches" for sc in scans)
    assert all(sc["filter"] is None for sc in scans)
    assert all(set(sc["columns"]) == {"id", "score"} for sc in scans)
    assert all("bad" not in sc["schema"].names for sc in scans)

    # Source-only read and count scan ZERO data columns.
    scans.clear()
    with Session("sc4", catalog=catalog) as s:
        c = _read(s)
        assert c.count() == 4
        assert len(c.select("source").to_list()) == 4
    assert scans
    assert all(sc["columns"] == [] for sc in scans)

    # Validation still raises when narrowing is disabled.
    with Session("sc5", catalog=catalog) as s, unnarrowed():
        with pytest.raises(DatasetPrepareError, match="Unable to merge"):
            _read(s).select("id").to_list()


def test_parquet_deferred_schema_conflict_parallel_and_serialization(
    tmp_dir, catalog, test_session_tmpfile
):
    import cloudpickle

    from datachain.lib.dc.utils import DatasetPrepareError
    from datachain.query.pushdown import ReadRequest
    from datachain.utils import filtered_cloudpickle_dumps

    _read = _write_deferred_conflict_shards(tmp_dir)

    # Worker serialization preserves schema_conflicts, _row_count_only, and hash().
    with Session("sc6", catalog=catalog) as s:
        base_gen = _read(s)._query.steps[-1].udf.inner
        narrowed_count = base_gen.narrow(ReadRequest(columns=frozenset()))
        assert narrowed_count is not None
        orig_gen = narrowed_count.source
        restored = cloudpickle.loads(filtered_cloudpickle_dumps(orig_gen))
        assert restored.schema_conflicts == orig_gen.schema_conflicts
        assert restored._row_count_only == orig_gen._row_count_only is True
        assert restored.hash() == orig_gen.hash()

    # Parallel execution preserves projection, deferred validation, and
    # all-conflicting synthetic row counts in both source modes.
    ids_par = (
        _read(test_session_tmpfile, parallel=2)
        .select("id")
        .order_by("id")
        .to_values("id")
    )
    assert ids_par == [1, 2, 2**40, 2**40 + 1]
    with pytest.raises(DatasetPrepareError, match="Unable to merge"):
        _read(test_session_tmpfile, parallel=2).to_values("bad")

    all_bad_dir = tmp_dir / "all_bad"
    all_bad_dir.mkdir()
    pq.write_table(pa.table({"bad": [1, 2]}), all_bad_dir / "1.parquet")
    pq.write_table(pa.table({"bad": ["x", "y"]}), all_bad_dir / "2.parquet")
    for src in (True, False):
        c_bad = dc.read_parquet(
            all_bad_dir.as_uri(),
            source=src,
            update=True,
            session=test_session_tmpfile,
            settings={"ephemeral": True, "parallel": 2},
        )
        assert c_bad.count() == 4


def test_csv_narrowed_checkpoints_respect_parse_options(tmp_dir, catalog):
    import pyarrow.csv as pa_csv
    import pyarrow.dataset as pa_ds

    from datachain.query.pushdown import ReadRequest

    csv_path = tmp_dir / "mixed_delim.csv"
    csv_path.write_text("a,id,x;b;id;y\n0,10,2;3;20;5\n")

    for idx, order in enumerate(([",", ";"], [";", ","])):
        expected = {",": [10], ";": [20]}
        with Session(f"csvcp{idx}", catalog=catalog) as s:
            files = dc.read_storage(csv_path.as_uri(), session=s)
            generators = []
            for delim in order:
                fmt = pa_ds.CsvFileFormat(
                    parse_options=pa_csv.ParseOptions(delimiter=delim)
                )
                chain = files.parse_tabular(format=fmt)
                gen = chain._query.steps[-1].udf.inner
                narrowed = gen.narrow(ReadRequest(columns=frozenset({"id"})))
                assert narrowed is not None
                generators.append(narrowed.source)
                assert chain.to_values("id") == expected[delim]
            # Narrowed generators with different CSV delimiters must have
            # distinct full AND partial checkpoint hashes.
            assert generators[0].hash(include_body=True) != generators[1].hash(
                include_body=True
            )
            assert generators[0].hash(include_body=False) != generators[1].hash(
                include_body=False
            )

    # Same original and effective schemas with different parse options must
    # still produce distinct checkpoint hashes and distinct parsed values.
    same_schema_csv = tmp_dir / "quoted.csv"
    same_schema_csv.write_text('id,name\n1,"alice"\n')
    with Session("csvcpSameSchema", catalog=catalog) as s:
        files = dc.read_storage(same_schema_csv.as_uri(), session=s)
        fmt_quoted = pa_ds.CsvFileFormat(
            parse_options=pa_csv.ParseOptions(quote_char='"')
        )
        fmt_unquoted = pa_ds.CsvFileFormat(
            parse_options=pa_csv.ParseOptions(quote_char=False)
        )
        c_quoted = files.parse_tabular(format=fmt_quoted)
        c_unquoted = files.parse_tabular(format=fmt_unquoted)
        g_quoted = c_quoted._query.steps[-1].udf.inner.narrow(
            ReadRequest(columns=frozenset({"name"}))
        )
        g_unquoted = c_unquoted._query.steps[-1].udf.inner.narrow(
            ReadRequest(columns=frozenset({"name"}))
        )
        assert g_quoted is not None and g_unquoted is not None
        assert (
            g_quoted.source._orig_schema_fingerprint
            == g_unquoted.source._orig_schema_fingerprint
        )
        assert g_quoted.source.input_schema == g_unquoted.source.input_schema
        assert g_quoted.source.hash(include_body=True) != g_unquoted.source.hash(
            include_body=True
        )
        assert g_quoted.source.hash(include_body=False) != g_unquoted.source.hash(
            include_body=False
        )
        assert c_quoted.to_values("name") == ["alice"]
        assert c_unquoted.to_values("name") == ['"alice"']
