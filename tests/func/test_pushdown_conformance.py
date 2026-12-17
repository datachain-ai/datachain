import copy
import hashlib
import importlib.util
import json
import uuid
from contextlib import nullcontext

import attrs
import pyarrow as pa
import pyarrow.csv as pcsv
import pyarrow.parquet as pq
import pytest
import sqlalchemy as sa
from sqlalchemy.sql.elements import quoted_name

import datachain as dc
from datachain import C
from datachain.lib import arrow, signal_schema, udf
from datachain.query import dataset as ds
from datachain.query import pushdown as pd
from datachain.query.session import Session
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
    assert not val(a.in_(sa.select(sa.literal(1))), (a == 1).label("k"))
    assert not val(a.label("x") == 3, (a == _UUID_LIT).label("k"))
    assert not val((a == _ROUNDED).label("k"))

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
@pytest.mark.parametrize("kind", ["parquet_multi", "lerobot", "lance_table", "csv"])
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
