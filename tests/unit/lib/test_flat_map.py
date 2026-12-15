import functools
import typing as t
from collections.abc import Iterator

import pyarrow as pa
import pytest
from sqlalchemy.engine.default import DefaultDialect

import datachain as dc
from datachain import C, DataModel, File, Generator, Mapper, func
from datachain.lib.dc.flat_map import FlatMapStep
from datachain.lib.udf import BatchMapper, UdfError
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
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
    got_rb_keep = base.flat_map(
        box=emit_box, output=Box, keep_empty=True, index="idx"
    ).order_by("n")
    assert got_rb_keep.to_list() == [(1, Box(a="hi", b=42), 0), (2, None, None)]

    # Covering BaseModel with multi-signal output + keep_empty=True preserves _type_tag,
    # both standalone and in a tuple tail (including renamed output columns).
    def emit_cover(n: int) -> Iterator[Cover]:
        if n == 1:
            yield Cover(box=Box(a="x", b=1), extra="e")

    got_cov = base.flat_map(
        emit_cover, output={"box": Box, "extra": str}, keep_empty=True, index="idx"
    ).order_by("n")
    assert got_cov.to_list() == [
        (1, Box(a="x", b=1), "e", 0),
        (2, None, None, None),
    ]

    def emit_tail_cover(n: int) -> Iterator[tuple[int, Cover]]:
        if n == 1:
            yield (10, Cover(box=Box(a="y", b=2), extra="t"))

    got_tail = base.flat_map(
        emit_tail_cover,
        output={"tag": int, "renamed": Box, "extra": str},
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
    with pytest.raises(PE, match="can't change delta key"):
        ds_res.flat_map(out_uid=lambda uid: [uid + 100], output=int).to_list()

    ds_comp = dc.read_dataset(
        "delta_src",
        delta=True,
        delta_on=("uid", "version"),
        delta_result_on=("uid", "out_ver"),
        session=s,
    )
    with pytest.raises(PE, match="can't change delta key"):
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


def test_flat_map_delta_nested_result_key(test_session):
    class DeltaInner(DataModel):
        c: int

    class DeltaOuter(DataModel):
        b: DeltaInner

    class DeltaItem(DataModel):
        uid: int
        val: int = 0

    class DeltaItemNoUid(DataModel):
        val: int

    s = test_session
    dc.read_values(uid=[1, 2], value=[10, 20], session=s).save("nested_delta_src")

    def make_item(value: int) -> list[DeltaItem]:
        return [DeltaItem(uid=value, val=value)]

    # Dropped source key + flat_map producing nested delta_result_on must fail.
    ds_nested = dc.read_dataset(
        "nested_delta_src",
        delta=True,
        delta_on="uid",
        delta_result_on="item.uid",
        session=s,
    )
    with pytest.raises(PE, match="can't change delta key"):
        ds_nested.select("value").flat_map(item=make_item)
    with pytest.raises(PE, match="can't change delta key"):
        ds_nested.select("value").flat_map(
            item=lambda value: [DeltaItem(uid=value)], output=DeltaItem
        )
    with pytest.raises(PE, match="can't change delta key"):
        ds_nested.select("value").flat_map(item__uid=lambda value: [value], output=int)
    # Re-creating dropped source key `delta_on` (output, keep_empty, or index) must
    # fail so a chained flat_map cannot mistake it for the original key.
    with pytest.raises(PE, match="can't change delta key"):
        ds_nested.select("value").flat_map(uid=lambda value: [value], output=int)
    with pytest.raises(PE, match="can't change delta key"):
        ds_nested.select("value").flat_map(
            uid=lambda value: [value], output=int, keep_empty=True
        )
    with pytest.raises(PE, match="can't change delta key"):
        ds_nested.select("value").flat_map(
            tag=lambda value: [value], output=int, index="uid"
        )
    with pytest.raises(PE, match="can't change delta key"):
        ds_nested.flat_map(
            item=lambda value: [DeltaItemNoUid(val=value)], output=DeltaItemNoUid
        )
    with pytest.raises(PE, match="can't change delta key"):
        ds_nested.flat_map(
            item=lambda uid, value: [DeltaItem(uid=value, val=uid)], output=DeltaItem
        ).to_list()

    # Deep nested delta_result_on ("a.b.c") and nested delta_on ("a.b.c") after select.
    ds_deep = dc.read_dataset(
        "nested_delta_src",
        delta=True,
        delta_on="uid",
        delta_result_on="a.b.c",
        session=s,
    )
    with pytest.raises(PE, match="can't change delta key"):
        ds_deep.select("value").flat_map(
            a=lambda value: [DeltaOuter(b=DeltaInner(c=value))], output=DeltaOuter
        )

    dc.read_values(a=[DeltaOuter(b=DeltaInner(c=1))], value=[10], session=s).save(
        "nested_key_src"
    )
    ds_nested_on = dc.read_dataset(
        "nested_key_src", delta=True, delta_on="a.b.c", session=s
    )
    with pytest.raises(PE, match="can't change delta key"):
        ds_nested_on.select("value").flat_map(
            a=lambda value: [DeltaOuter(b=DeltaInner(c=value))], output=DeltaOuter
        )

    ds_nested_on_renamed = dc.read_dataset(
        "nested_key_src",
        delta=True,
        delta_on="a.b.c",
        delta_result_on="out_c",
        session=s,
    )
    with pytest.raises(PE, match="can't change delta key"):
        ds_nested_on_renamed.select("value").flat_map(
            a=lambda value: [DeltaOuter(b=DeltaInner(c=value))], output=DeltaOuter
        )
    with pytest.raises(PE, match="can't change delta key"):
        ds_nested_on_renamed.select("value").flat_map(
            tag=lambda value: [value], output=int, index="a"
        )

    # Unrelated flat_map output is still permitted when delta_result_on is nested.
    unrelated = ds_nested.flat_map(tag=lambda value: [value], output=int).to_list(
        "uid", "tag"
    )
    assert sorted(unrelated) == [(1, 10), (2, 20)]

    # Composite delta_result_on: matching component doesn't get falsely blamed
    # when a different component is missing, while dropped nested component fails.
    ds_comp_nested = dc.read_dataset(
        "nested_delta_src",
        delta=True,
        delta_on=("uid", "value"),
        delta_result_on=("item.uid", "tag"),
        session=s,
    )
    partial_ok = ds_comp_nested.select("uid").flat_map(
        item=lambda uid: [DeltaItem(uid=uid, val=0)], output=DeltaItem
    )
    with pytest.raises(PE, match=r"delta_on.*delta_result_on"):
        partial_ok.save("nested_comp_missing_tag")

    ds_comp_both_nested = dc.read_dataset(
        "nested_delta_src",
        delta=True,
        delta_on=("uid", "value"),
        delta_result_on=("item.uid", "item.val"),
        session=s,
    )
    with pytest.raises(PE, match="can't change delta key"):
        ds_comp_both_nested.select("uid").flat_map(
            item=lambda uid: [DeltaItem(uid=uid, val=0)], output=DeltaItem
        )

    # Valid safe delta with nested delta_result_on preserves incremental updates.
    processed: list[int] = []

    def expand_items(uid: int, value: int) -> list[DeltaItem]:
        processed.append(uid)
        return [DeltaItem(uid=uid, val=value), DeltaItem(uid=uid, val=value + 1)]

    run_nested = lambda: (  # noqa: E731
        dc.read_dataset(
            "nested_delta_src",
            delta=True,
            delta_on="uid",
            delta_result_on="item.uid",
            session=s,
        )
        .flat_map(item=expand_items)
        .save("nested_delta_out")
    )
    v1 = run_nested()
    assert sorted(processed) == [1, 2]
    assert v1.order_by("item.uid", "item.val").to_list("item.uid", "item.val") == [
        (1, 10),
        (1, 11),
        (2, 20),
        (2, 21),
    ]

    # Modify row 1 and delete row 2: no stale rows should remain.
    dc.read_values(uid=[1], value=[30], session=s).save("nested_delta_src")
    processed.clear()
    v2 = run_nested()
    assert processed == [1]
    assert v2.order_by("item.uid", "item.val").to_list("item.uid", "item.val") == [
        (1, 30),
        (1, 31),
    ]

    # delta_unsafe=True continues to allow dropped source key + generated result key.
    unsafe_res = (
        dc.read_dataset(
            "nested_delta_src",
            delta=True,
            delta_on="uid",
            delta_result_on="item.uid",
            delta_unsafe=True,
            session=s,
        )
        .select("value")
        .flat_map(item=make_item)
        .to_list("item.uid", "item.val")
    )
    assert unsafe_res == [(30, 30)]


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


def test_flat_map_list_return_annotations(test_session):
    s = test_session

    def tokenize(text: str) -> list[str]:
        return text.split()

    def tokenize_typing(text: str) -> t.List[str]:  # noqa: UP006
        return text.split()

    def nums(id: int) -> list[int]:
        return [id, id * 10]

    def boxes(id: int) -> list[BBox]:
        return [BBox(cls="car", conf=0.9)] if id == 1 else []

    def nested(id: int) -> list[list[int]]:
        return [[id, id + 1], [id * 10]]

    def pairs(id: int) -> list[tuple[str, int]]:
        return [(f"v{id}", id), (f"v{id * 2}", id * 2)]

    def opt_items(text: str) -> list[str | None]:
        return [text, None] if text else []

    def str_ann(text: str) -> "list[str]":
        return text.split()

    base = dc.read_values(id=[1, 2], text=["a b", ""], session=s)

    # Same function works as 1:1 list[str] in map() and 1:N str rows in flat_map().
    mapped = base.map(tokens=tokenize)
    assert mapped.schema["tokens"] == list[str]
    assert mapped.order_by("id").to_values("tokens") == [["a", "b"], []]

    for fn in (tokenize, tokenize_typing, str_ann):
        fm = base.flat_map(tok=fn)
        assert fm.schema == {**base.schema, "tok": str}
        assert fm.order_by("id", "tok").to_list("id", "tok") == [(1, "a"), (1, "b")]

    # Empty list with keep_empty=True + index
    kept = base.flat_map(tok=tokenize, keep_empty=True, index="pos")
    assert kept.schema == {**base.schema, "tok": str | None, "pos": int | None}
    assert kept.order_by("id", "pos").to_list("id", "tok", "pos") == [
        (1, "a", 0),
        (1, "b", 1),
        (2, None, None),
    ]

    # Explicit matching output={"tok": str}
    explicit = base.flat_map(tokenize, output={"tok": str})
    assert explicit.order_by("id", "tok").to_list("id", "tok") == [(1, "a"), (1, "b")]

    # list[int]
    assert base.select("id").flat_map(n=nums).order_by("id", "n").to_list() == [
        (1, 1),
        (1, 10),
        (2, 2),
        (2, 20),
    ]

    # list[DataModel]
    c_box = base.select("id").flat_map(box=boxes)
    assert c_box.schema == {"id": int, "box": BBox}
    assert c_box.to_list() == [(1, BBox(cls="car", conf=0.9))]

    # list[list[int]] does NOT double-flatten
    c_nested = base.select("id").filter(C("id") == 1).flat_map(arr=nested)
    assert c_nested.schema == {"id": int, "arr": list[int]}
    assert c_nested.to_values("arr") == [[1, 2], [10]]

    # Untyped lambda returning list[list[str]] with explicit output=list[str]
    c_lam = base.filter(C("id") == 1).flat_map(
        words=lambda text: [text.split()], output=list[str]
    )
    assert c_lam.schema["words"] == list[str]
    assert c_lam.to_values("words") == [["a", "b"]]

    # list[tuple[str, int]]: suffix unpacking, dict output, and list output
    one = base.select("id").filter(C("id") == 1)
    assert one.flat_map(p=pairs).order_by("p_1").to_list() == [
        (1, "v1", 1),
        (1, "v2", 2),
    ]
    assert one.flat_map(pairs, output={"a": str, "b": int}).order_by("b").to_list() == [
        (1, "v1", 1),
        (1, "v2", 2),
    ]
    assert one.flat_map(pairs, output=["a", "b"]).order_by("b").to_list() == [
        (1, "v1", 1),
        (1, "v2", 2),
    ]

    # list[str | None]
    c_opt = base.flat_map(item=opt_items, index="idx")
    assert c_opt.schema == {**base.schema, "item": str | None, "idx": int}
    assert c_opt.order_by("idx").to_list("id", "item", "idx") == [
        (1, "a b", 0),
        (1, None, 1),
    ]

    # Generator subclass returning list[str] + partial + callable instance
    class ListGen(Generator):
        def process(self, text: str) -> list[str]:
            return text.split()

    class CallableList:
        def __call__(self, text: str) -> list[str]:
            return text.split()

    def sep_split(sep: str, text: str) -> list[str]:
        return [p for p in text.split(sep) if p]

    for fn_obj in (
        ListGen(),
        CallableList(),
        functools.partial(sep_split, " "),
    ):
        assert base.flat_map(tok=fn_obj).order_by("id", "tok").to_list("id", "tok") == [
            (1, "a"),
            (1, "b"),
        ]

    # Bare unparameterized list works when explicit output type is given
    def bare_list(id: int) -> list:
        return [id]

    assert one.flat_map(n=bare_list, output=int).to_list() == [(1, 1)]


def test_flat_map_list_validation_and_gen_strictness(test_session):
    base = dc.read_values(id=[1], text=["hi"], session=test_session)

    def bare_list(text: str) -> list:
        return text.split()

    with pytest.raises(PE, match=r"unparameterized 'list'.*pass a type via output="):
        base.flat_map(tok=bare_list)
    with pytest.raises(PE, match=r"unparameterized 'list'.*pass a type via output="):
        base.flat_map(bare_list, output="tok")

    def ret_str(text: str) -> str:
        return text

    def ret_bytes(text: str) -> bytes:
        return text.encode()

    def ret_dict(text: str) -> dict[str, int]:
        return {text: 1}

    def ret_int(id: int) -> int:
        return id

    def ret_set(text: str) -> set[str]:
        return set(text.split())

    for bad in (ret_str, ret_bytes, ret_dict, ret_int, ret_set):
        with pytest.raises(PE, match=r"Iterator/Generator or list\[T\]"):
            base.flat_map(out=bad)
        with pytest.raises(PE, match=r"Iterator/Generator or list\[T\]"):
            base.flat_map(out=bad, output=str)

    # gen() and agg() retain strict Iterator/Generator-only contract
    def tok_list(text: str) -> list[str]:
        return text.split()

    with pytest.raises(PE, match="cannot be used in generator/aggregator"):
        base.gen(tok=tok_list)
    with pytest.raises(PE, match="cannot be used in generator/aggregator"):
        base.agg(tok=tok_list, partition_by="id")


def test_flat_map_singleton_tuple_save_and_reload(test_session):
    def emit_union(x: str) -> list[tuple[int | str]]:
        return [("str",), ("int",), ("ab",), (42,)]

    saved_union = (
        dc.read_values(x=["ab"], session=test_session)
        .flat_map(y=emit_union, index="pos")
        .save("fm_singleton_union")
    )
    assert saved_union.order_by("pos").to_list() == [
        ("ab", "str", 0),
        ("ab", "int", 1),
        ("ab", "ab", 2),
        ("ab", 42, 3),
    ]
    assert dc.read_dataset("fm_singleton_union", session=test_session).order_by(
        "pos"
    ).to_list() == [
        ("ab", "str", 0),
        ("ab", "int", 1),
        ("ab", "ab", 2),
        ("ab", 42, 3),
    ]

    def emit_model(id: int) -> list[tuple[Box]]:
        return [(Box(a="x", b=id),)] if id == 1 else []

    saved_model = (
        dc.read_values(id=[1, 2], session=test_session)
        .flat_map(box=emit_model, keep_empty=True, index="pos")
        .save("fm_singleton_model")
    )
    assert saved_model.order_by("id", "pos").to_list() == [
        (1, Box(a="x", b=1), 0),
        (2, None, None),
    ]
    assert dc.read_dataset("fm_singleton_model", session=test_session).order_by(
        "id", "pos"
    ).to_list() == [
        (1, Box(a="x", b=1), 0),
        (2, None, None),
    ]


def test_flat_map_output_arity_and_duplicates(test_session):
    base = dc.read_values(text=["ab"], session=test_session)

    def pairs(text: str) -> list[tuple[str, int]]:
        return [(text, len(text))]

    def iter_pairs(text: str) -> Iterator[tuple[str, int]]:
        yield (text, len(text))

    def words(text: str) -> list[str]:
        return text.split()

    for fn in (pairs, iter_pairs):
        with pytest.raises(PE, match="does not match"):
            base.flat_map(fn, output=["a"])
        with pytest.raises(PE, match="duplicate"):
            base.flat_map(fn, output=["a", "a"])

    with pytest.raises(UdfError, match="multi-column output"):
        base.flat_map(words, output={"a": str, "b": str}).to_list()
    with pytest.raises(PE, match="duplicate"):
        base.flat_map(words, output=["a", "a"])

    # Cover DataModel with list[Model] still allowed
    class CoverBox(DataModel):
        box: Box
        extra: str

    def emit_cover(text: str) -> list[CoverBox]:
        return [CoverBox(box=Box(a=text, b=1), extra="ok")]

    assert base.flat_map(emit_cover, output={"box": Box, "extra": str}).to_list() == [
        ("ab", Box(a="ab", b=1), "ok")
    ]

    # map() rejects generator functions and yielding Mappers with a hint toward
    # flat_map() / gen(), but keeps BatchMapper on the Mapper/BatchMapper error.
    def gen_words(text: str) -> Iterator[str]:
        yield from text.split()

    class YieldingMapper(dc.Mapper):
        def process(self, text: str) -> Iterator[str]:
            yield from text.split()

    class YieldingBatchMapper(BatchMapper):
        def process(self, text: list[str]) -> Iterator[str]:
            for item in text:
                yield item.upper()

    with pytest.raises(PE, match=r"flat_map\(\).*gen\(\)"):
        base.map(word=gen_words)
    with pytest.raises(PE, match=r"flat_map\(\).*gen\(\)"):
        base.map(word=YieldingMapper())
    with pytest.raises(PE, match="requires a Mapper instance"):
        base.map(word=YieldingBatchMapper())
    assert base.batch_map(word=YieldingBatchMapper(), batch=2).to_values("word") == [
        "AB"
    ]


def test_flat_map_runtime_shape_guard_and_edge_annotations(test_session):
    base = dc.read_values(text=["one"], session=test_session)

    def make_bad(val):
        return lambda text: val

    for bad_ret in ("one", b"abc", bytearray(b"abc"), {"a": 1}, 42, Box(a="x", b=1)):
        with pytest.raises(UdfError, match=r"flat_map\(\) expects an iterable"):
            base.flat_map(out=make_bad(bad_ret), output=str).to_list()

    # None preserves 0-item behavior (and 1 empty row with keep_empty=True)
    def ret_none(text: str) -> list[str]:
        return None  # type: ignore[return-value]

    assert base.flat_map(out=ret_none).to_list() == []
    assert base.flat_map(out=ret_none, keep_empty=True, index="pos").to_list() == [
        ("one", None, None)
    ]

    # Async generator rejected cleanly in flat_map()
    async def async_gen(text: str):
        yield text

    with pytest.raises(PE, match="async generator"):
        base.flat_map(out=async_gen)
    with pytest.raises(PE, match="async generator"):
        base.flat_map(out=async_gen, output=str)

    # Checkpoint hash differs between Box and Box | None with keep_empty=True
    def emit_box_opt(text: str) -> list[Box]:
        return [Box(a=text, b=1)]

    h_box = (
        base.flat_map(box=emit_box_opt, output=Box, keep_empty=True)
        ._query.steps[-1]
        .udf.hash()
    )
    h_opt = (
        base.flat_map(box=emit_box_opt, output=Box | None, keep_empty=True)
        ._query.steps[-1]
        .udf.hash()
    )
    assert h_box != h_opt

    # Optional[list[T]] / Optional[Iterator[T]] annotations accepted cleanly
    def maybe_words(text: str) -> list[str] | None:
        return text.split() if text else None

    assert base.flat_map(w=maybe_words).to_list() == [("one", "one")]

    # Bare typing.List rejected without output=; _custom_types reserved
    def bare_typing_list(text: str) -> t.List:  # noqa: UP006
        return text.split()

    with pytest.raises(PE, match="unparameterized 'list'"):
        base.flat_map(w=bare_typing_list)
    with pytest.raises(CE, match="reserved"):
        base.flat_map(w=maybe_words, index="_custom_types")

    # Dict item for multi-column output and wrong-arity tuple for single-column rejected
    with pytest.raises(UdfError, match="multi-column output"):
        base.flat_map(
            lambda text: [{"a": "x", "b": "y"}], output={"a": str, "b": str}
        ).to_list()
    with pytest.raises(UdfError, match="2-tuple for single-column"):
        base.flat_map(w=lambda text: [(text, 42)], output=str).to_list()

    # Reordering params produces distinct checkpoint hashes
    xy = dc.read_values(x=[1], y=[3], session=test_session)
    h_xy = (
        xy.flat_map(d=lambda a, b: [a - b], params=("x", "y"), output=int)
        ._query.steps[-1]
        .udf.hash()
    )
    h_yx = (
        xy.flat_map(d=lambda a, b: [a - b], params=("y", "x"), output=int)
        ._query.steps[-1]
        .udf.hash()
    )
    assert h_xy != h_yx

    # Interleaved adapter.run() calls do not mutate shared Generator or its hash
    class _Gen(Generator):
        def process(self, text: str) -> list[str]:
            return [text]

    adapter = base.flat_map(w=_Gen())._query.steps[-1].udf
    h_before = adapter.hash()
    g1 = adapter.run(["sys__id", "text"], [(1, "a")], test_session.catalog, False)
    g2 = adapter.run(["sys__id", "text"], [(1, "b")], test_session.catalog, False)
    _, r1 = next(g1)
    _, r2 = next(g2)
    assert list(r1) == [("a", 1)] and list(r2) == [("b", 1)]
    assert list(g1) == [] and list(g2) == []
    assert adapter.hash() == h_before
