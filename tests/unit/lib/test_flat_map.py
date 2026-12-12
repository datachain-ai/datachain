from collections.abc import Iterator

import pyarrow as pa
import pytest
from sqlalchemy.engine.default import DefaultDialect

import datachain as dc
from datachain import C, DataModel, File, Generator, Mapper, func
from datachain.lib.udf import BatchMapper, UdfError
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


def test_flat_map_record_batch_and_keep_empty_collections(test_session):
    class EmptyModel(DataModel):
        pass

    class Cover(DataModel):
        box: Box
        extra: str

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

    got_no_idx = base.flat_map(val=emit_nums, output=int, keep_empty=False).order_by(
        "n", "val"
    )
    assert got_no_idx.to_list() == [(1, 10), (1, 11), (1, 12)]

    def emit_box(n: int) -> Iterator[pa.RecordBatch]:
        if n == 1:
            yield rb([["hi"], [42]], names=["a", "b"])
        else:
            yield rb(
                [pa.array([], pa.string()), pa.array([], pa.int64())], names=["a", "b"]
            )

    got_f = base.flat_map(box=emit_box, output=Box, keep_empty=False, index="idx")
    assert got_f.to_list() == [(1, Box(a="hi", b=42), 0)]
    with pytest.raises(UdfError, match="RecordBatch"):
        base.flat_map(box=emit_box, output=Box, keep_empty=True).to_list()

    # Covering BaseModel with multi-signal output + keep_empty=True preserves _type_tag,
    # both standalone and in a tuple tail, and drops subclass extra fields.
    class SubBox(Box):
        extra_field: int = 777

    def emit_cover(n: int) -> Iterator[Cover]:
        if n == 1:
            yield Cover(box=SubBox(a="x", b=1), extra="e")

    got_cov = base.flat_map(
        emit_cover, output={"box": Box, "extra": str}, keep_empty=True, index="idx"
    ).order_by("n")
    assert got_cov.to_list() == [
        (1, Box(a="x", b=1), "e", 0),
        (2, None, None, None),
    ]

    def emit_tail_cover(n: int) -> Iterator[tuple[int, Cover]]:
        if n == 1:
            yield (10, Cover(box=SubBox(a="y", b=2), extra="t"))

    got_tail = base.flat_map(
        emit_tail_cover,
        output={"tag": int, "box": Box, "extra": str},
        keep_empty=True,
    ).order_by("n")
    assert got_tail.to_list() == [
        (1, 10, Box(a="y", b=2), "t"),
        (2, None, None, None),
    ]

    # Reordered fields and BaseModel method names must stay positional (no name lookup).
    class Reordered(DataModel):
        b: int
        a: int

    assert dc.read_values(n=[1], session=test_session).flat_map(
        lambda n: [Reordered(b=1, a=2)], output={"a": int, "b": int}
    ).to_list() == [(1, 1, 2)]
    assert dc.read_values(n=[1], session=test_session).flat_map(
        lambda n: [Reordered(b=3, a=4)], output={"copy": int, "a": int}
    ).to_list() == [(1, 3, 4)]

    # Renamed positional covering model under keep_empty=True preserves _type_tag.
    assert base.flat_map(
        emit_cover, output={"renamed": Box, "text": str}, keep_empty=True
    ).order_by("n").to_list() == [(1, Box(a="x", b=1), "e"), (2, None, None)]

    # Tuple-tail model with a self-named union field must not be treated as a cover;
    # non-union tuple subclasses must project to declared fields too.
    class SelfNamed(DataModel):
        box: int | str

    one = dc.read_values(n=[1], session=test_session)
    assert one.map(
        lambda n: (n, SelfNamed(box=7)), output={"tag": int, "box": SelfNamed}
    ).to_list("tag", "box") == [(1, SelfNamed(box=7))]
    assert one.flat_map(
        lambda n: [(SubBox(a="z", b=n), 99)],
        output={"box": Box, "num": int},
        keep_empty=False,
    ).to_list() == [(1, Box(a="z", b=1), 99)]

    # Collections stay non-optional ([]/{}); Optional collections preserve their schema.
    # File and EmptyModel become None.
    def emit_coll(
        n: int,
    ) -> Iterator[
        tuple[
            list[str],
            list[int] | None,
            list[int | str],
            dict[str, int],
            dict,
            File,
            EmptyModel,
        ]
    ]:
        if n == 1:
            yield (
                ["a"],
                [9],
                [1, "x"],
                {"k": 1},
                {"raw": 2},
                File(source="file://", path="p.txt"),
                EmptyModel(),
            )

    got_coll = base.flat_map(
        emit_coll,
        output={
            "tags": list[str],
            "opt_nums": list[int] | None,
            "mixed": list[int | str],
            "meta": dict[str, int],
            "raw": dict,
            "f": File,
            "empty": EmptyModel,
        },
        keep_empty=True,
        index="idx",
    ).order_by("n")
    assert got_coll.schema["tags"] == list[str]
    assert got_coll.schema["opt_nums"] == (list[int] | None)
    assert got_coll.schema["mixed"] == list[int | str]
    assert got_coll.schema["meta"] == dict[str, int]
    assert got_coll.schema["raw"] is dict
    assert got_coll.schema["f"] == (File | None)
    assert got_coll.schema["empty"] == (EmptyModel | None)
    assert got_coll.to_list() == [
        (
            1,
            ["a"],
            [9],
            [1, "x"],
            {"k": 1},
            {"raw": 2},
            File(source="file://", path="p.txt"),
            EmptyModel(),
            0,
        ),
        (2, [], [], [], {}, {}, None, None, None),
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
    assert sorted(processed) == [1, 2]
    assert v1.order_by("uid", "idx").to_list("uid", "item", "idx") == [
        (1, "a", 0),
        (1, "b", 1),
        (2, None, None),
    ]

    # Update row 2, add row 3, delete row 1.
    dc.read_values(uid=[2, 3], payload=["x", ""], version=[2, 1], session=s).save(
        "delta_src"
    )
    processed.clear()
    v2 = run_delta()
    assert sorted(processed) == [2, 3]
    assert v2.order_by("uid", "idx").to_list("uid", "item", "idx") == [
        (2, "x", 0),
        (3, None, None),
    ]

    # delta_result_on protection: index, keep_empty=True, and mutated key are blocked
    # (including partial composite delta_result_on where one key comes from parent).
    ds_res = dc.read_dataset(
        "delta_src", delta=True, delta_on="uid", delta_result_on="out_uid", session=s
    )
    with pytest.raises(PE, match="can't change delta key"):
        ds_res.flat_map(item=expand, index="out_uid")
    with pytest.raises(PE, match="can't change delta key"):
        ds_res.flat_map(out_uid=lambda uid: [uid], output=int, keep_empty=True)
    with pytest.raises(PE, match=r"flat_map\(\).*can't change delta key"):
        ds_res.flat_map(out_uid=lambda uid: [uid + 100], output=int).to_list()

    ds_comp = dc.read_dataset(
        "delta_src",
        delta=True,
        delta_on=("uid", "version"),
        delta_result_on=("uid", "out_ver"),
        session=s,
    )
    with pytest.raises(PE, match=r"flat_map\(\).*can't change delta key"):
        ds_comp.flat_map(out_ver=lambda version: [version + 1], output=int).to_list()
    comp_v1 = ds_comp.flat_map(out_ver=lambda version: [version], output=int).save(
        "delta_comp_out"
    )
    assert comp_v1.order_by("uid").to_list("uid", "out_ver") == [(2, 2), (3, 1)]
    dc.read_values(uid=[3], payload=[""], version=[1], session=s).save("delta_src")
    comp_v2 = (
        dc.read_dataset(
            "delta_src",
            delta=True,
            delta_on=("uid", "version"),
            delta_result_on=("uid", "out_ver"),
            session=s,
        )
        .flat_map(out_ver=lambda version: [version], output=int)
        .save("delta_comp_out")
    )
    assert comp_v2.order_by("uid").to_list("uid", "out_ver") == [(3, 1)]


@pytest.mark.parametrize("keep_empty", [True, False])
def test_flat_map_checkpoint_resume(test_session_tmpfile, monkeypatch, keep_empty):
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

    out_name = f"cp_out_{keep_empty}"
    run_cp = lambda: (  # noqa: E731
        dc.read_dataset("cp_src", session=test_session_tmpfile)
        .settings(batch_size=1)
        .flat_map(val=gen_or_fail, index="idx", keep_empty=keep_empty)
        .save(out_name)
    )
    reset_session_job_state()
    with pytest.raises(RuntimeError, match="boom at 3"):
        run_cp()
    assert sorted(processed) == [1, 2, 3]

    fail = False
    processed.clear()
    reset_session_job_state()
    resumed = run_cp()
    # Rows 1 and 2 (committed even when empty) must not be re-processed.
    assert sorted(processed) == [3, 4]
    expected = (
        [(1, 10, 0), (2, None, None), (3, 30, 0), (4, 40, 0)]
        if keep_empty
        else [(1, 10, 0), (3, 30, 0), (4, 40, 0)]
    )
    assert resumed.order_by("num").to_list("num", "val", "idx") == expected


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
        (False, {"word": _split, "batch": 32}, PE, "Named outputs must be functions"),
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
