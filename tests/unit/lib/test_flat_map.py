from collections.abc import Callable, Iterator
from functools import partial

import pyarrow as pa
import pytest
from sqlalchemy.engine.default import DefaultDialect

import datachain as dc
from datachain import C, DataModel, File, Generator, Mapper, func
from datachain.lib.settings import Settings
from datachain.lib.udf import BatchMapper, BindContext, BoundSpec, GeneratorSpec
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.dataset import FlatMapStep
from tests.utils import reset_session_job_state

CE, PE = DataChainColumnError, DataChainParamsError


class SubMeta(DataModel):
    tag: str
    weight: float = 1.0


class BBox(DataModel):
    cls: str
    conf: float = 0.5
    meta: SubMeta | None = None


class ParentMeta(DataModel):
    source_id: str
    score: float


class TextChunk(DataModel):
    text: str
    length: int


class Box(DataModel):
    a: str
    b: int


class WordSplitterGen(Generator):
    def __init__(self, sep: str = " ") -> None:
        super().__init__()
        self.sep = sep

    def setup(self) -> None:
        self.seen_prefix = "tok:"

    def process(self, text: str) -> Iterator[str]:
        assert list(self.signal_names) == ["word"]
        yield from (self.seen_prefix + tok for tok in text.split(self.sep) if tok)


class ParallelSplitGen(Generator):
    def process(self, val: int) -> Iterator[int]:
        yield from (val * 10 + i for i in range(val))


class TokenizeSpec(GeneratorSpec):
    col, meta_col, spec_name, return_type = "text", "meta", "test.tokenize", TextChunk

    def __init__(self, upper: bool = False) -> None:
        self.upper = upper

    def input_columns(self) -> list[str]:
        return [self.col]

    def resolve_input_columns(self, ctx: BindContext) -> list[str]:
        has_m = bool(ctx.schema and self.meta_col in ctx.schema.values)
        return [self.col, self.meta_col] if has_m else [self.col]

    def bind(self, ctx: BindContext) -> Callable:
        self._validate_target(ctx.target)
        cols = self.resolve_input_columns(ctx)
        has_meta, upper = len(cols) == 2, self.upper

        def run(text: str, meta: ParentMeta | None = None) -> Iterator[TextChunk]:
            pfx = f"{meta.source_id}:" if has_meta and meta is not None else ""
            for tok in text.split():
                val = f"{pfx}{tok.upper() if upper else tok}"
                yield TextChunk(text=val, length=len(val))

        return self._bind_generator(run, (self.col, tuple(cols), upper), ctx=ctx)


class DummyRowSpec(BoundSpec):
    spec_name, return_type, output_count = "test.dummy_row", str, 1  # type: ignore[assignment]

    def input_columns(self) -> list[str]:
        return ["text"]

    def resolve_input_columns(self, ctx: BindContext) -> list[str]:
        has_p = bool(ctx.schema and "prefix" in ctx.schema.values)
        return ["prefix", "text"] if has_p else ["text"]

    def bind(self, ctx: BindContext) -> Callable:
        t = ctx.target
        if t and (
            getattr(t, "is_output_batched", False)
            or getattr(t, "is_input_batched", False)
        ):
            raise PE(f"{self.spec_name}() processes one row; use .map()")
        fn = lambda a, b=None: a.upper() if b is None else f"{a}:{b}"  # noqa: E731
        return self._wrap_bound(fn, "dummy", self.spec_name, str, ctx=ctx)


class _FnGenSpec(GeneratorSpec):
    spec_name, return_type = "test.fn_spec", int

    def __init__(self, fn: Callable[[int], Iterator[int]]) -> None:
        self.fn = fn

    def input_columns(self) -> list[str]:
        return ["n"]

    def bind(self, ctx: BindContext) -> Callable:
        self._validate_target(ctx.target)
        return self._bind_generator(self.fn, "fixed-cache-id", ctx=ctx)


class _DummyMapper(Mapper):
    def process(self, text: str) -> str:
        return text


class _DummyBatchMapper(BatchMapper):
    def process(self, text: list[str]) -> list[str]:
        return text


def _split(text: str) -> Iterator[str]:
    yield from text.split()


def test_flat_map_parent_columns_and_output_shapes(test_session):
    m1 = ParentMeta(source_id="s1", score=0.9)
    m2 = ParentMeta(source_id="s2", score=0.5)
    f1, f2 = File(path="a.txt", source="file://"), File(path="b.txt", source="file://")
    base = dc.read_values(
        id=[1, 2],
        text=["a b", "c"],
        meta=[m1, m2],
        file=[f1, f2],
        opt=["ok", None],
        session=test_session,
    )
    scalar = base.flat_map(word=_split)
    assert scalar.schema == {**base.schema, "word": str}
    assert scalar.order_by("id", "word").to_list() == [
        (1, "a b", m1, f1, "ok", "a"),
        (1, "a b", m1, f1, "ok", "b"),
        (2, "c", m2, f2, None, "c"),
    ]

    def detect(id: int) -> Iterator[BBox]:
        if id == 1:
            yield BBox(cls="car", conf=0.95, meta=SubMeta(tag="front"))
            yield BBox(cls="person", conf=0.8)

    c_model = base.select("id").flat_map(bbox=detect)
    assert c_model.schema == {"id": int, "bbox": BBox}
    assert c_model.count() == 2 and c_model.select("id").to_values("id") == [1, 1]
    assert c_model.order_by("bbox.cls").to_list() == [
        (1, BBox(cls="car", conf=0.95, meta=SubMeta(tag="front"))),
        (1, BBox(cls="person", conf=0.8, meta=None)),
    ]

    one = base.filter(C("id") == 1).select("id")
    c_dict = one.flat_map(
        lambda id: [("k0", 10), ("k1", 11)], output={"tag": str, "val": int}
    )
    assert c_dict.order_by("val").to_list() == [(1, "k0", 10), (1, "k1", 11)]

    def pair(id: int) -> Iterator[tuple[str, int]]:
        yield str(id), id + 100

    c_seq = one.flat_map(pair, output=["s", "n"])
    assert c_seq.schema == {"id": int, "s": str, "n": int}
    assert c_seq.to_list() == [(1, "1", 101)]


def test_flat_map_generator_subclass_setup_and_zero_arg(test_session):
    s = test_session
    c_gen = dc.read_values(id=[1, 2], text=["a-b", "c"], session=s).flat_map(
        word=WordSplitterGen("-")
    )
    assert c_gen.order_by("id", "word").to_list("id", "word") == [
        (1, "tok:a"),
        (1, "tok:b"),
        (2, "tok:c"),
    ]
    c_setup = (
        dc.read_values(id=[1], text=["a b"], session=s)
        .setup(prefix=lambda: "P:")
        .flat_map(tok=lambda text, prefix: iter([prefix + w for w in text.split()]))
    )
    assert c_setup.order_by("tok").to_list("id", "tok") == [(1, "P:a"), (1, "P:b")]
    c_zero = dc.read_values(id=[10], session=s).flat_map(
        item=lambda: iter(["x", "y"]), index="idx"
    )
    assert c_zero.order_by("idx").to_list() == [(10, "x", 0), (10, "y", 1)]


def test_flat_map_zero_parent_serialization(test_session, mocker):
    seen_queries = []
    seen_tables = []
    orig = FlatMapStep.populate_udf_output_table

    def spy_populate(self, udf_table, query, *args, **kwargs):
        read = {"sys__id", "sys__partition_id", *self.udf.inner.read_columns()}
        filtered = query.with_only_columns(
            *(c for c in query.selected_columns if c.name in read)
        )
        seen_queries.append(sorted(c.name for c in filtered.selected_columns))
        seen_tables.append(sorted(c.name for c in udf_table.columns))
        return orig(self, udf_table, query, *args, **kwargs)

    mocker.patch.object(FlatMapStep, "populate_udf_output_table", spy_populate)

    chain = dc.read_values(
        id=[1, 2],
        text=["a b", "c"],
        wide_blob=["huge" * 100, "blob" * 100],
        run=[
            ParentMeta(source_id="r1", score=1.0),
            ParentMeta(source_id="r2", score=2.0),
        ],
        session=test_session,
    ).flat_map(tok=lambda text: text.split())

    assert sorted(chain.to_list("id", "wide_blob", "run.source_id", "tok")) == [
        (1, "huge" * 100, "r1", "a"),
        (1, "huge" * 100, "r1", "b"),
        (2, "blob" * 100, "r2", "c"),
    ]
    assert seen_queries == [["sys__id", "text"]]
    assert seen_tables == [["sys__id", "sys__parent_id", "sys__rand", "tok"]]


def test_flat_map_keep_empty_scalar_datamodel_and_explicit_none(test_session):
    def emit_nums(id: int) -> Iterator[int]:
        if id == 1:
            yield from (10, 11)

    base = dc.read_values(id=[1, 2], session=test_session)
    dropped = base.flat_map(v=emit_nums, index="idx", keep_empty=False)
    assert dropped.schema == {"id": int, "v": int, "idx": int} and dropped.order_by(
        "idx"
    ).to_list() == [(1, 10, 0), (1, 11, 1)]

    kept = base.flat_map(v=emit_nums, index="idx", keep_empty=True)
    assert kept.schema == {"id": int, "v": int | None, "idx": int | None}
    assert kept.order_by("id", "idx").to_list() == [
        (1, 10, 0),
        (1, 11, 1),
        (2, None, None),
    ]
    sids = kept.settings(sys=True).to_values("sys.id")
    assert len(sids) == 3 and all(s and s > 0 for s in sids) and len(set(sids)) == 3

    none_res = base.flat_map(
        val=lambda id: iter([None, 42]) if id == 1 else iter(()),
        output=int | None,
        index="idx",
        keep_empty=True,
    )
    assert none_res.order_by("id", "idx").to_list() == [
        (1, None, 0),
        (1, 42, 1),
        (2, None, None),
    ]

    box = BBox(cls="car", conf=0.9, meta=SubMeta(tag="a", weight=2.0))
    kept_dm = base.flat_map(
        bbox=lambda id: [box] if id == 1 else [],
        output=BBox,
        index="idx",
        keep_empty=True,
    )
    assert kept_dm.schema == {"id": int, "bbox": BBox | None, "idx": int | None}
    assert kept_dm.filter(func.isnone("bbox")).to_values("id") == [2]
    assert kept_dm.filter(C("bbox.conf") > 0.4).to_values("id") == [1]
    assert kept_dm.map(
        label=lambda bbox: "EMPTY" if bbox is None else bbox.cls
    ).order_by("id").to_list("id", "label") == [(1, "car"), (2, "EMPTY")]
    kept_dm.save("flat_map_keep_empty_dm")
    assert dc.read_dataset("flat_map_keep_empty_dm", session=test_session).order_by(
        "id"
    ).to_list() == [(1, box, 0), (2, None, None)]


def test_flat_map_record_batch_and_keep_empty_promotion(test_session):
    class TaggedBox(DataModel):
        a: str
        items: list[int]

    rb = pa.record_batch
    base = dc.read_values(n=[1, 2], session=test_session)

    def emit_nums(n: int) -> Iterator[pa.RecordBatch]:
        if n == 2:
            yield rb([pa.array([], pa.int64())], names=["0"])
            return
        yield rb([[10, 11]], names=["0"])
        yield rb([[12]], names=["0"])

    got_nums = base.flat_map(
        val=emit_nums, output=int, index="idx", keep_empty=True
    ).order_by("n", "idx")
    assert got_nums.to_list() == [(1, 10, 0), (1, 11, 1), (1, 12, 2), (2, None, None)]

    def emit_box(n: int) -> Iterator[pa.RecordBatch]:
        if n == 1:
            yield rb([["hi"], [42]], names=["a", "b"])
        else:
            yield rb(
                [pa.array([], pa.string()), pa.array([], pa.int64())], names=["a", "b"]
            )

    got_f = base.flat_map(box=emit_box, output=Box, keep_empty=False, index="idx")
    assert got_f.to_list() == [(1, Box(a="hi", b=42), 0)]
    got_t = base.flat_map(box=emit_box, output=Box, keep_empty=True, index="idx")
    assert got_t.order_by("n").to_list() == [(1, Box(a="hi", b=42), 0), (2, None, None)]

    multi = rb(
        [["t1"], ["Box"], ["hi"], [7], ["s1"], [2.5]],
        names=["t", "opt_tag", "oa", "ob", "mt", "mw"],
    )
    res_multi = base.flat_map(
        lambda n: [multi] if n == 1 else [],
        output={"tag": str, "opt_box": Box | None, "meta": SubMeta},
        keep_empty=True,
        index="idx",
    )
    assert res_multi.order_by("n").to_list() == [
        (1, "t1", Box(a="hi", b=7), SubMeta(tag="s1", weight=2.5), 0),
        (2, None, None, None, None),
    ]
    res_tag = base.flat_map(
        box=lambda n: [rb([["k"], [[1, 2]]], names=["a", "items"])] if n == 1 else [],
        output=TaggedBox,
        keep_empty=True,
    )
    assert res_tag.order_by("n").to_list() == [
        (1, TaggedBox(a="k", items=[1, 2])),
        (2, None),
    ]


def test_flat_map_filter_before_runs_udf_only_on_surviving_rows(test_session):
    called: list[int] = []

    def expand(id: int) -> Iterator[str]:
        called.append(id)
        yield from (f"{id}-a", f"{id}-b")

    res = (
        dc.read_values(id=[1, 2, 3], keep=[False, True, False], session=test_session)
        .filter(C("keep"))
        .flat_map(item=expand, index="idx")
    )
    assert res.order_by("idx").to_list("id", "item", "idx") == [
        (2, "2-a", 0),
        (2, "2-b", 1),
    ] and called == [2]


def test_flat_map_integration_upstream_downstream_and_prefetch(test_session, tmp_path):
    s = test_session
    left, right = (
        dc.read_values(k=[2, 1], lval=["b", "a"], session=s),
        dc.read_values(k=[2, 4], rval=["x", "y"], session=s),
    )
    outer = (
        left.merge(right, on="k", inner=False)
        .order_by("k")
        .limit(2)
        .flat_map(
            out=lambda rval: [rval.upper()] if rval is not None else [],
            output=str,
            keep_empty=True,
            index="idx",
        )
    )
    assert outer.order_by("k").to_list("k", "rval", "out", "idx") == [
        (1, None, None, None),
        (2, "x", "X", 0),
    ]

    chained = (
        dc.read_values(doc_id=[1], line=["hi a"], session=s)
        .flat_map(
            chunk=lambda line: [TextChunk(text=p, length=len(p)) for p in line.split()],
            output=TextChunk,
            index="tok_idx",
        )
        .filter(C("chunk.length") >= 2)
        .flat_map(ch=lambda chunk: iter(chunk.text), output=str, index="char_idx")
        .save("flat_map_chained")
    )
    assert dc.read_dataset("flat_map_chained", session=s).order_by("char_idx").to_list(
        "char_idx", "ch"
    ) == [(0, "h"), (1, "i")]
    assert chained.group_by(n=func.count(), partition_by="doc_id").to_list(
        "doc_id", "n"
    ) == [(1, 2)]

    (tmp_path / "f1.txt").write_text("alpha")
    (tmp_path / "f2.txt").write_text("")
    pf = (
        dc.read_storage(tmp_path.as_uri(), session=s)
        .settings(prefetch=2, cache=True)
        .flat_map(
            line=lambda file: file.read_text().split(), keep_empty=True, index="i"
        )
    )
    assert [
        (f.name, ln, i)
        for f, ln, i in pf.order_by("file.path", "i").to_list("file", "line", "i")
    ] == [("f1.txt", "alpha", 0), ("f2.txt", None, None)]


@pytest.mark.xdist_group(name="tmpfile")
def test_flat_map_parallel(test_session_tmpfile):
    chain = (
        dc.read_values(val=[0, 1, 2, 3], session=test_session_tmpfile)
        .settings(parallel=2)
        .flat_map(out=ParallelSplitGen(), index="idx", keep_empty=True)
        .order_by("val", "idx")
    )
    assert chain.to_list() == [
        (0, None, None),
        (1, 10, 0),
        (2, 20, 0),
        (2, 21, 1),
        (3, 30, 0),
        (3, 31, 1),
        (3, 32, 2),
    ]


def test_flat_map_generator_spec_and_schema_context(test_session):
    s, spec, row_spec = test_session, TokenizeSpec(upper=True), DummyRowSpec()
    assert spec._bind_generator(lambda x: [x], "id")._dc_input_columns == ["text"]
    assert row_spec._wrap_bound(
        lambda x: x, "id", row_spec.spec_name, str
    )._dc_input_columns == ["text"]

    src = dc.read_values(
        id=[1, 2],
        text=["hi", ""],
        meta=[
            ParentMeta(source_id="s1", score=1.0),
            ParentMeta(source_id="s2", score=2.0),
        ],
        session=s,
    )
    wm = src.flat_map(chunk=spec, keep_empty=True, index="idx")
    assert wm.schema == {**src.schema, "chunk": TextChunk | None, "idx": int | None}
    assert wm.order_by("id").to_list("id", "chunk", "idx") == [
        (1, TextChunk(text="s1:HI", length=5), 0),
        (2, None, None),
    ]

    no_meta = dc.read_values(id=[1], text=["alpha"], session=s)
    assert no_meta.flat_map(chunk=spec, index="idx").to_list("chunk", "idx") == [
        (TextChunk(text="ALPHA", length=5), 0)
    ]
    assert no_meta.gen(chunk=spec).to_list("chunk") == [
        (TextChunk(text="ALPHA", length=5),)
    ]
    assert dc.read_values(prefix=["p1"], text=["a b"], session=s).map(
        res=row_spec
    ).to_list("prefix", "res") == [("p1", "p1:a b")]
    assert no_meta.map(res=row_spec).to_list("res") == [("ALPHA",)]

    bare = _FnGenSpec(_split)  # type: ignore[arg-type]
    bare.return_type = Iterator
    assert (
        bare.bind(
            BindContext(settings=Settings(), target=dc.Generator)
        ).__annotations__["return"]
        is Iterator
    )

    for fn in (
        lambda: no_meta.map(chunk=spec),
        lambda: no_meta.batch_map(chunk=spec, batch=1),
        lambda: no_meta.agg(chunk=spec, partition_by="id"),
    ):
        with pytest.raises(PE, match=r"use \.flat_map\(\) or \.gen\(\)"):
            fn()
    with pytest.raises(PE, match=r"use \.map\(\)"):
        no_meta.flat_map(out=row_spec)


def test_flat_map_delta_incremental_updates(test_session):
    processed: list[int] = []
    s = test_session

    def expand(uid: int, payload: str) -> Iterator[str]:
        processed.append(uid)
        yield from (p for p in payload.split(",") if p)

    dc.read_values(uid=[1, 2], payload=["a,b", ""], version=[1, 1], session=s).save(
        "delta_src"
    )
    run_delta = lambda: (  # noqa: E731
        dc.read_dataset(
            "delta_src", delta=True, delta_on="uid", delta_compare="version", session=s
        )
        .flat_map(item=expand, index="idx", keep_empty=True)
        .save("delta_out")
    )
    v1 = run_delta()
    assert sorted(processed) == [1, 2] and v1.order_by("uid", "idx").to_list(
        "uid", "item", "idx"
    ) == [(1, "a", 0), (1, "b", 1), (2, None, None)]

    dc.read_values(
        uid=[1, 2, 3], payload=["a,b", "x", ""], version=[1, 2, 1], session=s
    ).save("delta_src")
    processed.clear()
    v2 = run_delta()
    assert sorted(processed) == [2, 3] and v2.order_by("uid", "idx").to_list(
        "uid", "item", "idx"
    ) == [(1, "a", 0), (1, "b", 1), (2, "x", 0), (3, None, None)]


def test_flat_map_checkpoint_resume(test_session_tmpfile, monkeypatch):
    monkeypatch.setattr("datachain.query.session.is_script_run", lambda: True)
    dc.read_values(num=[1, 2, 3, 4], session=test_session_tmpfile).save("cp_src")
    processed, fail = [], True

    def gen_or_fail(num: int) -> Iterator[int]:
        processed.append(num)
        if num == 3 and fail:
            yield 300
            raise RuntimeError("boom at 3")
        if num != 2:
            yield num * 10

    run_cp = lambda: (  # noqa: E731
        dc.read_dataset("cp_src", session=test_session_tmpfile)
        .settings(batch_size=1)
        .flat_map(val=gen_or_fail, index="idx", keep_empty=True)
        .save("cp_out")
    )
    reset_session_job_state()
    with pytest.raises(RuntimeError, match="boom at 3"):
        run_cp()
    assert sorted(processed) == [1, 2, 3]

    fail = False
    processed.clear()
    reset_session_job_state()
    resumed = run_cp()
    # Rows 1 and 2 (empty sentinel) were committed and must not be re-processed.
    assert sorted(processed) == [3, 4] and resumed.order_by("num").to_list(
        "num", "val", "idx"
    ) == [(1, 10, 0), (2, None, None), (3, 30, 0), (4, 40, 0)]


@pytest.mark.parametrize(
    ("pos", "kw", "exc", "match"),
    [
        (False, {"File": _split}, CE, "conflicts with existing"),
        (True, {"output": {"file.sub": str}}, CE, "conflicts with existing"),
        (True, {"output": {"obj__X": str}}, CE, "conflicts with existing"),
        (False, {"sys__parent_id": _split}, CE, "reserved for system"),
        (True, {"output": {"dup": str, "DUP": str}}, CE, "conflicts with"),
        (True, {"output": {"dup__x": str, "dup__X": str}}, CE, "conflicts with"),
        (True, {"output": {"box": Box, "box__A": str}}, CE, "conflicts with"),
        (True, {"output": {"": str}}, CE, "Invalid output"),
        (True, {"output": {" w": str}}, CE, "Invalid output"),
        (False, {"word": _split, "index": "ID"}, CE, "already exists"),
        (False, {"word": _split, "index": "WORD"}, CE, "conflicts with output"),
        (False, {"word": _split, "index": "SYS"}, CE, "reserved for system"),
        (False, {"word": _split, "index": "sys__id"}, CE, "reserved for system"),
        (False, {"word": _split, "index": ""}, PE, "Invalid index"),
        (False, {"word": _split, "index": " idx"}, PE, "Invalid index"),
        (False, {"word": _split, "index": "a.b"}, PE, "Invalid index"),
        (False, {"word": _split, "index": "a__b"}, PE, "Invalid index"),
        (False, {"word": _split, "index": 123}, PE, "Invalid index"),
        (False, {"word": _split, "keep_empty": "yes"}, PE, "must be a bool"),
        (True, {"output": BBox}, PE, "signal name is not specified"),
        (False, {"a": _split, "b": _split}, PE, r"chain \.flat_map\(\.\.\.\)"),
        (True, {"a": _split}, PE, "can't combine 'func'"),
        (False, {"parallel": 2}, PE, "settings\\(parallel="),
        (False, {"word": 42}, PE, "is not callable"),
        (False, {"word": _DummyMapper()}, PE, "requires a Generator"),
        (False, {"word": _DummyBatchMapper()}, PE, "requires a Generator"),
    ],
)
def test_flat_map_validation_errors(test_session, pos, kw, exc, match):
    base = dc.read_values(
        id=[1],
        text=["hi"],
        file=[File(path="a.txt", source="file://")],
        obj__x=["p"],
        session=test_session,
    )
    with pytest.raises(exc, match=match):
        base.flat_map(*((_split,) if pos else ()), **kw)


def test_flat_map_type_tag_promotion_and_empty_chain(test_session):
    base = dc.read_values(n=[1], session=test_session)
    fn = lambda n: [(Box(a="a", b=n), "u")]  # noqa: E731
    ok = base.flat_map(fn, output={"box": Box, "box___type_tag": str}, keep_empty=False)
    assert ok.to_list() == [(1, Box(a="a", b=1), "u")]
    for out in (
        {"box": Box, "box___type_tag": str},
        {"box___TYPE_TAG": str, "box": Box},
    ):
        with pytest.raises(CE, match="conflicts with"):
            base.flat_map(fn, output=out, keep_empty=True)

    empty = dc.read_values(id=[], output={"id": int}, session=test_session)
    for ke in (False, True):
        res = empty.flat_map(v=lambda id: [id], output=int, index="idx", keep_empty=ke)
        exp = (int | None) if ke else int
        assert res.count() == 0 and res.to_list() == []
        assert res.schema == {"id": int, "v": exp, "idx": exp}


def test_flat_map_query_hash_distinctness(test_session):
    src = dc.read_values(id=[1, 2], text=["a b", "c"], session=test_session)
    src = src.save("hash_src")

    def fn2(text: str) -> Iterator[str]:
        yield from reversed(text.split())

    def fn1_opt(text: str) -> Iterator[str | None]:
        yield from text.split()

    qh = lambda **kw: src.flat_map(**kw)._query.hash()  # noqa: E731
    h0, h_ke = qh(w=_split), qh(w=_split, keep_empty=True)
    assert h0 == qh(w=_split)
    assert (
        len({h0, h_ke, qh(w=_split, index="a"), qh(w=_split, index="b"), qh(w=fn2)})
        == 5
    )
    # Already-Optional output must still hash differently for keep_empty=False vs True.
    assert qh(w=fn1_opt, keep_empty=False) != qh(w=fn1_opt, keep_empty=True)
    assert qh(w=TokenizeSpec(upper=False)) != qh(w=TokenizeSpec(upper=True))


def test_flat_map_generator_spec_callable_hashing_and_checkpoints(
    test_session_tmpfile, monkeypatch
):
    monkeypatch.setattr("datachain.query.session.is_script_run", lambda: True)

    def add(n: int, *, k: int = 0) -> Iterator[int]:
        yield n + k

    def mul(n: int, *, k: int = 1) -> Iterator[int]:
        yield n * k

    def same_qn(offset: int) -> Callable[[int], Iterator[int]]:
        def r0(n: int) -> Iterator[int]:
            yield n

        def r10(n: int) -> Iterator[int]:
            yield n + 10

        run = r0 if offset == 0 else r10
        run.__qualname__ = run.__name__ = "run"
        return run

    src = dc.read_values(n=[1, 2], session=test_session_tmpfile).save("spec_hash_src")
    uh = lambda c, inc: c._query.steps[-1].udf.hash(include_body=inc)  # noqa: E731
    qh = lambda fn: src.flat_map(out=_FnGenSpec(fn))._query.hash()  # noqa: E731

    ca, cb = src.flat_map(out=_FnGenSpec(add)), src.flat_map(out=_FnGenSpec(mul))
    assert ca._query.hash() != cb._query.hash()
    assert uh(ca, True) != uh(cb, True) and uh(ca, False) != uh(cb, False)

    # Same-qualname body edit invalidates checkpoints while keeping partial identity.
    cv1, cv2 = (
        src.flat_map(out=_FnGenSpec(same_qn(0))),
        src.flat_map(out=_FnGenSpec(same_qn(10))),
    )
    assert uh(cv1, True) != uh(cv2, True) and uh(cv1, False) == uh(cv2, False)

    reset_session_job_state()
    assert sorted(cv1.save("spec_out").to_list()) == [(1, 1), (2, 2)]
    reset_session_job_state()
    assert sorted(cv2.save("spec_out").to_list()) == [(1, 11), (2, 12)]

    # Partials and unhashable inner callables must stay deterministic and distinct.
    p, o = partial, object
    p10, pmul = p(add, k=10), p(mul, k=10)
    assert qh(p10) == qh(p(add, k=10)) != qh(p(add, k=20)) and qh(p10) != qh(pmul)
    c_p10, c_pmul = (
        src.flat_map(out=_FnGenSpec(p10)),
        src.flat_map(out=_FnGenSpec(pmul)),
    )
    assert uh(c_p10, False) != uh(c_pmul, False)
    assert sorted(c_p10.to_list()) == [(1, 11), (2, 12)]

    for sa, sb, diff in (
        (len, len, ord),
        (p(len), p(len), p(ord)),
        (p(add, o()), p(add, o()), p(mul, o())),
        (p(add, o(), k=10), p(add, o(), k=10), p(add, o(), k=20)),
    ):
        assert qh(sa) == qh(sb) and qh(sa) != qh(diff)


def test_flat_map_preserves_existing_sys_prefixed_user_columns(test_session):
    base = dc.read_values(
        n=[1, 2],
        sys__parent_id=[99, 100],
        sys__parent_id_1=[5, 6],
        sys__custom=["c1", "c2"],
        session=test_session,
    )
    fm = base.flat_map(
        out=lambda n: [str(n), str(n * 10)] if n == 1 else [],
        keep_empty=True,
        index="idx",
    )
    assert fm.schema == {**base.schema, "out": str | None, "idx": int | None}
    exp = [
        (1, 99, 5, "c1", "1", 0),
        (1, 99, 5, "c1", "10", 1),
        (2, 100, 6, "c2", None, None),
    ]
    assert fm.order_by("n", "idx").to_list() == exp
    sel = fm.filter(C("sys__parent_id") == 99).order_by("idx")
    assert sel.select("sys__parent_id", "out").to_list() == [(99, "1"), (99, "10")]
    dbl = fm.flat_map(doubled=lambda sys__parent_id: [sys__parent_id * 2], output=int)
    assert dbl.order_by("n", "idx").to_list(
        "n", "sys__parent_id", "out", "doubled"
    ) == [
        (1, 99, "1", 198),
        (1, 99, "10", 198),
        (2, 100, None, 200),
    ]
    assert fm.save("flat_map_sys_user_col").order_by("n", "idx").to_list() == exp


class _ClickHouseTestDialect(DefaultDialect):
    name = "clickhouse"


def test_flat_map_clickhouse_sql_explicit_labels_and_join_order(test_session):
    chain = dc.read_values(id=[1, 2], text=["a b", "c"], session=test_session).flat_map(
        word=lambda text: text.split()
    )

    qg = chain._query.apply_steps()
    full_sql = str(qg.select().compile(dialect=_ClickHouseTestDialect()))
    projected_sql = str(
        qg.select(["sys__id", "word"]).compile(dialect=_ClickHouseTestDialect())
    )

    for sql in (full_sql, projected_sql):
        assert " AS sys__id" in sql
        assert " AS word" in sql
        from_clause = sql.split("FROM ", 1)[1]
        assert from_clause.index("_output") < from_clause.index(" JOIN (SELECT ")

    assert " AS sys__rand" in full_sql
    assert " AS id" in full_sql
    assert " AS text" in full_sql
