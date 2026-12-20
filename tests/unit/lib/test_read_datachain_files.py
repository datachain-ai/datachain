import math
from datetime import UTC, datetime

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import datachain as dc
from datachain.lib import arrow_format, arrow_write, lance_io
from datachain.lib.arrow import ArrowGenerator
from datachain.lib.arrow_write import write_parquet
from datachain.lib.dc import C, DatasetPrepareError
from datachain.lib.file import File, ImageFile
from datachain.lib.signal_schema import SignalSchema
from datachain.toolkit import train_test_split
from tests.utils import nest_parquet


@pytest.fixture(autouse=True)
def fresh_reads(monkeypatch):
    monkeypatch.setenv("DATACHAIN_IGNORE_CHECKPOINTS", "1")


class Inner(dc.DataModel):
    a: int
    b: str | None = None


class Outer(dc.DataModel):
    inner: Inner
    extra: Inner | None
    when: datetime
    score: float


class Pet(dc.DataModel):
    name: str
    age: int
    toy: Inner | None = None


class Car(dc.DataModel):
    model: str
    year: int


T0 = datetime(2024, 1, 2, 3, 4, 5, 123456, tzinfo=UTC)

RICH = {
    "id": int,
    "file": File,
    "image": ImageFile,
    "outer": Outer,
    "maybe": Inner | None,
    "pet": Pet | Car | None,
    "num": int | str,
    "meta": dict,
    "records": list[dict],
    "pets": list[Pet],
    "nums": list[int],
    "when": datetime,
    "blob": bytes,
    "ratio": float,
    "note": str | None,
}


def _rich_chain(session):
    n = range(4)
    return dc.read_values(
        id=list(n),
        file=[
            File(
                source="s3://b",
                path=f"d/f{i}.txt",
                size=i,
                etag=f"e{i}",
                last_modified=T0,
            )
            for i in n
        ],
        image=[ImageFile(source="s3://b", path=f"d/i{i}.jpg", size=5) for i in n],
        outer=[
            Outer(
                inner=Inner(a=i, b=None if i % 2 else f"b{i}"),
                extra=Inner(a=-i) if i % 2 else None,
                when=T0,
                score=math.nan if i == 1 else i / 3,
            )
            for i in n
        ],
        maybe=[None, Inner(a=1), None, Inner(a=3, b="x")],
        pet=[
            Pet(name="rex", age=3, toy=Inner(a=7)),
            Car(model="T", year=1908),
            None,
            Pet(name="t", age=1),
        ],
        num=[1, "one", 2, "two"],
        meta=[{"k": 1}, {}, {"nested": {"x": [1, None]}}, {"f": 1.5}],
        records=[[{"a": 1}], [], [{"b": None}], [{"a": 1}, {"c": "x"}]],
        pets=[[Pet(name="a", age=1)], [], [Pet(name="b", age=2)], []],
        nums=[[1, 2], [], [3], []],
        when=[T0, T0, T0, T0],
        blob=[b"\x00\x01", b"", b"x", b"yz"],
        ratio=[0.5, math.nan, 1.5, math.nan],
        note=["a", None, "c", None],
        output=RICH,
        session=session,
    )


FORMATS = ["parquet", "struct.parquet", "lance"]


def _write(chain, path, fmt):
    kw = {"table": False, "mode": "overwrite"} if fmt == "lance" else {}
    getattr(chain, f"to_{fmt.removeprefix('struct.')}")(path, **kw)
    if fmt == "struct.parquet":
        nest_parquet(path)


def _read(path, fmt, session, **kwargs):
    read = getattr(dc, f"read_{fmt.removeprefix('struct.')}")
    return read(str(path), session=session, **kwargs)


def _rows(chain, *order):
    """Rows and leaf records, as text so NaN compares equal."""
    chain = chain.order_by(*(order or ["id"]))
    return repr(chain.to_list()), repr(chain.to_records())


def _model_path(monkeypatch):
    monkeypatch.setattr(ArrowGenerator, "_leaves", lambda self, ds: None)
    monkeypatch.setattr(ArrowGenerator, "narrow", lambda self, *a, **kw: None)


def _leaf_path(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("read as models")

    monkeypatch.setattr(ArrowGenerator, "_signal_objects", fail)


def _both_ways(monkeypatch, results):
    with monkeypatch.context() as m:
        _leaf_path(m)
        leaf = results()
    with monkeypatch.context() as m:
        _model_path(m)
        model = results()
    assert leaf == model
    return leaf


@pytest.mark.parametrize("fmt", FORMATS)
def test_datachain_file_reads_leaf_by_leaf_as_models(
    tmp_dir, test_session, monkeypatch, fmt
):
    path = tmp_dir / f"rich.{fmt}"
    _write(_rich_chain(test_session), path, fmt)
    raw_schema = (
        pq.read_schema(path)
        if fmt != "lance"
        else lance_io.lance_file_reader()(str(path)).metadata().schema
    )
    version = raw_schema.metadata[arrow_format.DATACHAIN_FORMAT_VERSION_PARQUET_KEY]
    if fmt == "parquet":
        assert version == b"2"
        assert "outer.inner.a" in raw_schema.names
        assert not any(pa.types.is_struct(f.type) for f in raw_schema)
    else:
        assert version == b"3"
        assert pa.types.is_struct(raw_schema.field("outer").type)
        assert pa.types.is_struct(raw_schema.field("outer").type.field("inner").type)
    assert pa.types.is_list(raw_schema.field("pets").type)
    assert pa.types.is_struct(raw_schema.field("pets").type.value_type)
    meta_f = raw_schema.field("meta")
    assert (
        meta_f.type == pa.json_()
        if fmt != "lance"
        else (meta_f.metadata or {}).get(b"datachain:json") == b"true"
    )

    def results():
        out = {}
        for source in (True, False):
            chain = _read(path, fmt, test_session, source=source)
            out[source] = chain.signals_schema.serialize(), _rows(chain)
        chain = _read(path, fmt, test_session)
        for expr in (
            C("id") >= 2,
            C("file.size") == 1,
            C("note") == "a",
            C("maybe.a") == 3,
            C("pet.Pet.age") == 3,
        ):
            out[str(expr)] = _rows(
                chain.filter(expr).select("id", "file", "pet", "source")
            )
        out["index"] = chain.filter(C("id") == 2).to_values("source.index")
        out["count"] = chain.select("pet", "id").count()
        picked = _read(path, fmt, test_session).select("id", "pet.Pet", "maybe.a")
        out["picked"] = picked.signals_schema.serialize(), _rows(picked)
        renamed = _read(path, fmt, test_session, output=[f"r_{k}" for k in RICH])
        out["renamed"] = renamed.signals_schema.serialize(), _rows(renamed, "r_id")
        nested = _read(path, fmt, test_session, column="row").order_by("row.id")
        out["nested"] = nested.signals_schema.serialize(), repr(nested.to_list())
        return out

    leaf = _both_ways(monkeypatch, results)
    assert (leaf["index"], leaf["count"]) == ([2], 4)
    id_only = tmp_dir / f"id_only.{fmt}"
    _write(_rich_chain(test_session).select("id"), id_only, fmt)
    cast = _read(id_only, fmt, test_session, output={"x": float})
    assert cast.order_by("x").to_values("x") == [0.0, 1.0, 2.0, 3.0]


@pytest.mark.parametrize("fmt", FORMATS)
def test_datachain_file_with_stored_source_and_sys_reads_as_models(
    tmp_dir, test_session, monkeypatch, fmt
):
    first = tmp_dir / f"first.{fmt}"
    second = tmp_dir / f"second.{fmt}"
    _write(
        _rich_chain(test_session).select("id", "pet", "maybe").settings(sys=True),
        first,
        fmt,
    )
    _write(_read(first, fmt, test_session), second, fmt)

    def results():
        out = {"first": _rows(_read(first, fmt, test_session))}
        for source in (True, False):
            chain = _read(second, fmt, test_session, source=source)
            out[source] = chain.signals_schema.serialize(), _rows(chain)
        return out

    res = _both_ways(monkeypatch, results)
    assert "source" in res[True][0] and "source" in res[False][0]


@pytest.mark.parametrize("fmt", FORMATS)
def test_datachain_file_none_in_non_optional_field_fails_both_ways(
    tmp_dir, test_session, monkeypatch, fmt
):
    path = tmp_dir / f"nulls.{fmt}"
    schema = SignalSchema({"id": int, "outer": Inner})
    chunks = [[[1, 2], [5, None], ["x", "y"]]]
    if fmt != "lance":
        write_parquet(File.at(path, session=test_session), schema, chunks)
        if fmt == "struct.parquet":
            nest_parquet(path)
    else:
        arrow_write.write_lance(
            File.at(path, session=test_session),
            schema,
            chunks,
            table=False,
            mode="overwrite",
        )
    for way in (_leaf_path, _model_path):
        with monkeypatch.context() as m:
            way(m)
            with pytest.raises(ValueError, match="outer"):
                _read(path, fmt, test_session).to_list()


@pytest.mark.parametrize("version", [None, b"2"])
def test_datachain_file_of_format_version_1_reads_as_models(
    tmp_dir, test_session, monkeypatch, version
):
    path = tmp_dir / "old_flat.parquet"
    _rich_chain(test_session).to_parquet(path)
    table = pq.read_table(path)
    if version == b"2":
        i = table.schema.get_field_index("pets")
        pets_json = pa.array(
            [dc.json.dumps(v) for v in table.column("pets").to_pylist()], pa.json_()
        )
        table = table.set_column(i, pa.field("pets", pa.json_()), pets_json)
    metadata = dict(table.schema.metadata)
    if version is None:
        del metadata[arrow_format.DATACHAIN_FORMAT_VERSION_PARQUET_KEY]
    else:
        metadata[arrow_format.DATACHAIN_FORMAT_VERSION_PARQUET_KEY] = version
    pq.write_table(table.replace_schema_metadata(metadata), path)
    assert not any(pa.types.is_struct(f.type) for f in pq.read_schema(path))

    def results():
        chain = _read(path, "parquet", test_session)
        return chain.signals_schema.serialize(), _rows(chain)

    _both_ways(monkeypatch, results)


@pytest.mark.parametrize("fmt", FORMATS)
def test_datachain_file_lacking_a_column_reads_as_models(
    tmp_dir, test_session, monkeypatch, fmt
):
    rich = _rich_chain(test_session)
    _write(rich, tmp_dir / f"a.{fmt}", fmt)
    _write(rich.select(*(k for k in RICH if k != "note")), tmp_dir / f"b.{fmt}", fmt)

    def results():
        chain = _read(tmp_dir, fmt, test_session)
        order = "id", "source.file.path"
        return (
            chain.signals_schema.serialize(),
            _rows(chain, *order),
            _rows(chain.filter(C("note") == "a").select("id", "source"), *order),
            _rows(chain.filter(C("note") == None).select("id", "source"), *order),  # noqa: E711
            sorted(chain.filter(C("id") == 2).to_list("source.index", "note"), key=str),
        )

    read = results()
    with monkeypatch.context() as m:
        _model_path(m)
        assert results() == read
    assert read[2][0].count("ArrowRow") == 1
    assert read[3][0].count("ArrowRow") == 6
    assert read[4] == [(2, "c"), (2, None)]


@pytest.mark.parametrize("fmt", FORMATS)
def test_datachain_files_with_sys_read_with_fresh_ids_and_keep_order(
    tmp_dir, test_session, fmt
):
    for stored in (("a", "b"), ("a",)):
        sub = tmp_dir / "_".join(stored)
        sub.mkdir()
        rands = {}
        for name, ids in (("a", [10, 11]), ("b", [20, 21])):
            chain = dc.read_values(id=ids, session=test_session).save(name)
            if name in stored:
                chain = chain.settings(sys=True)
                rands.update(chain.to_list("id", "sys.rand"))
            _write(chain, sub / f"{name}.{fmt}", fmt)

        chain = _read(sub, fmt, test_session, source=False)
        plain = dc.read_values(id=[1], session=test_session)
        assert chain.signals_schema.values == plain.signals_schema.values
        rows = (
            chain.settings(sys=True).order_by("id").to_list("id", "sys.id", "sys.rand")
        )
        assert [i for i, _, _ in rows] == [10, 11, 20, 21]
        assert len({sys_id for _, sys_id, _ in rows}) == 4
        assert {i: rand for i, _, rand in rows if i in rands} == rands

    dc.read_values(id=list(range(50)), session=test_session).save("numbers")
    numbers = dc.read_dataset("numbers", session=test_session)
    path = tmp_dir / f"numbers.{fmt}"
    _write(numbers.settings(sys=True), path, fmt)
    chain = _read(path, fmt, test_session)

    assert sorted(chain.settings(sys=True).to_list("id", "sys.rand")) == sorted(
        numbers.settings(sys=True).to_list("id", "sys.rand")
    )
    assert chain.shuffle().to_values("id") == numbers.shuffle().to_values("id")
    assert [
        sorted(s.to_values("id")) for s in train_test_split(chain, [0.5, 0.5], seed=0)
    ] == [
        sorted(s.to_values("id")) for s in train_test_split(numbers, [0.5, 0.5], seed=0)
    ]


@pytest.mark.parametrize("fmt", ["parquet", "lance", "lance_table"])
def test_file_of_newer_format_version_fails_with_upgrade_hint(
    tmp_dir, test_session, fmt
):
    import lance
    from lance.file import LanceFileWriter

    newer = arrow_format.DATACHAIN_FORMAT_VERSION + 1
    metadata = arrow_format.parquet_metadata(SignalSchema({"id": int}), newer)
    table = pa.table({"id": [1]}).replace_schema_metadata(metadata)
    path = tmp_dir / f"newer.{fmt}"
    if fmt == "parquet":
        pq.write_table(table, path)
    elif fmt == "lance":
        with LanceFileWriter(str(path), table.schema) as writer:
            writer.write_batch(table)
            for key, value in metadata.items():
                writer.add_schema_metadata(key.decode(), value.decode())
    else:
        lance.write_dataset(table, path)

    read = dc.read_parquet if fmt == "parquet" else dc.read_lance
    hint = rf"newer\.{fmt}' was written by a newer DataChain \(format {newer}\); "
    with pytest.raises(DatasetPrepareError, match=hint + "upgrade datachain"):
        read(str(path), session=test_session).to_list()
    if fmt != "parquet":
        return
    mix = tmp_dir / "mix"
    mix.mkdir()
    dc.read_values(id=[1], session=test_session).to_parquet(mix / "a.parquet")
    pq.write_table(table, mix / "b.parquet")
    for output, error in (None, DatasetPrepareError), ({"id": int}, ValueError):
        with pytest.raises(error, match=r"b\.parquet' was written by a newer"):
            dc.read_parquet(f"{mix}/", output=output, session=test_session).to_list()


@pytest.mark.parametrize("struct_file", ["a", "b"])
def test_directory_of_flat_and_struct_parquet_reads_as_models(
    tmp_dir, test_session, monkeypatch, struct_file
):
    chain, mix = _rich_chain(test_session), tmp_dir / "mix"
    mix.mkdir()
    for name in "ab":
        chain.to_parquet(mix / f"{name}.parquet")
    nest_parquet(mix / f"{struct_file}.parquet")

    def results():
        read = dc.read_parquet(f"{mix}/", source=False, session=test_session)
        return _rows(read), read.filter(C("outer.inner.a") == 2).to_values("id")

    rows, picked = _both_ways(monkeypatch, results)
    assert rows == _rows(chain.union(chain))
    assert picked == [2, 2]


@pytest.mark.parametrize("fmt", ["parquet", "lance", "lance_table"])
def test_list_of_aliased_models_preserves_values_in_parquet_and_lance(
    tmp_dir, test_session, fmt
):
    from pydantic import ConfigDict, Field

    class AliasedItem(dc.DataModel):
        model_config = ConfigDict(serialize_by_alias=True, populate_by_name=True)
        value: int | None = Field(default=None, alias="v")

    class SerAliased(dc.DataModel):
        value: int | None = Field(default=None, serialization_alias="sv")

    class OuterAliased(dc.DataModel):
        inner: AliasedItem
        serialized: SerAliased

    chain = dc.read_values(
        id=[1, 2],
        items=[[AliasedItem(v=7)], []],
        nested=[
            [OuterAliased(inner=AliasedItem(v=9), serialized=SerAliased(value=3))],
            [],
        ],
        session=test_session,
    )
    path = tmp_dir / f"aliased.{fmt}"
    if fmt == "parquet":
        chain.to_parquet(path)
        read = dc.read_parquet(str(path), session=test_session)
    elif fmt == "lance":
        chain.to_lance(path, table=False, mode="overwrite")
        read = dc.read_lance(str(path), session=test_session)
    else:
        chain.to_lance(path, table=True, mode="overwrite")
        read = dc.read_lance(str(path), session=test_session)

    rows = read.order_by("id").to_list("items", "nested")
    assert rows[0][0][0].value == 7
    assert rows[0][1][0].inner.value == 9
    assert rows[0][1][0].serialized.value == 3
    assert rows[1] == ([], [])


def test_mixed_flat_ordinary_and_struct_datachain_parquet_directory(
    tmp_dir, test_session
):
    class Pt(dc.DataModel):
        x: int

    mix = tmp_dir / "mixed_struct"
    mix.mkdir()
    pq.write_table(
        pa.table({"p.x": pa.array([11], pa.int64()), "y": ["flat"]}),
        mix / "a.parquet",
    )
    dc.read_values(p=[Pt(x=22)], session=test_session).to_parquet(mix / "b.parquet")
    nest_parquet(mix / "b.parquet")

    chain = dc.read_parquet(f"{mix}/", source=False, session=test_session)
    assert sorted(chain.to_list("p_x", "y")) == [(11, "flat"), (22, None)]
    assert chain.filter(C("p_x") == 22).to_list("p_x", "y") == [(22, None)]


@pytest.mark.parametrize("fmt", ["parquet", "lance"])
def test_save_to_file_reads_with_output_dict_and_list(tmp_dir, test_session, fmt):
    if not test_session.catalog._allows_local_storage():
        pytest.skip("local storage disabled")
    path = tmp_dir / f"saved.{fmt}"
    saved = dc.read_values(x=[1, 2], y=["a", "b"], session=test_session).save(
        f"saved_{fmt}", to=path
    )
    expected_rands = sorted(saved.settings(sys=True).to_list("x", "sys.rand"))
    read = dc.read_parquet if fmt == "parquet" else dc.read_lance

    inferred = read(str(path), session=test_session)
    assert sorted(inferred.to_list("x", "y")) == [(1, "a"), (2, "b")]
    assert (
        sorted(inferred.settings(sys=True).to_list("x", "sys.rand")) == expected_rands
    )

    by_dict = read(str(path), output={"x": int, "y": str}, session=test_session)
    assert sorted(by_dict.to_list("x", "y")) == [(1, "a"), (2, "b")]

    renamed_dict = read(str(path), output={"nx": int, "ny": str}, session=test_session)
    assert sorted(renamed_dict.to_list("nx", "ny")) == [(1, "a"), (2, "b")]

    by_list = read(str(path), output=["x", "y"], session=test_session)
    assert sorted(by_list.to_list("x", "y")) == [(1, "a"), (2, "b")]
    assert sorted(by_list.settings(sys=True).to_list("x", "sys.rand")) == expected_rands

    renamed_list = read(str(path), output=["nx", "ny"], session=test_session)
    assert sorted(renamed_list.to_list("nx", "ny")) == [(1, "a"), (2, "b")]
    assert (
        sorted(renamed_list.settings(sys=True).to_list("nx", "sys.rand"))
        == expected_rands
    )

    for bad in (["a", "b", "c"], {"a": int, "b": str, "c": int}):
        with pytest.raises(
            DatasetPrepareError, match="output has 3 fields but 2 columns"
        ):
            read(str(path), output=bad, session=test_session)


def test_read_datachain_parquet_deferred_schema_conflict(tmp_path, test_session):
    dc.read_values(id=[1], bad=[10], session=test_session).to_parquet(
        tmp_path / "1.parquet"
    )
    dc.read_values(id=[2], bad=["abc"], session=test_session).to_parquet(
        tmp_path / "2.parquet"
    )

    chain = dc.read_parquet(tmp_path.as_uri(), session=test_session)
    assert sorted(chain.select("id").to_values("id")) == [1, 2]
    assert chain.count() == 2
    with pytest.raises(DatasetPrepareError, match="Unable to merge"):
        chain.to_values("bad")
    with pytest.raises(DatasetPrepareError, match="Unable to merge"):
        chain.to_list()


def test_mixed_ordinary_and_later_datachain_metadata_preserves_ordinary_mode(
    tmp_path, test_session
):
    # Case 1: ordinary files with a conflicting column followed by a DataChain file
    # must NOT switch to DataChain mode or silently drop the conflicting column.
    d1 = tmp_path / "conflict"
    d1.mkdir()
    pq.write_table(pa.table({"id": [1], "bad": [10]}), d1 / "1.parquet")
    pq.write_table(pa.table({"id": [2], "bad": ["oops"]}), d1 / "2.parquet")
    dc.read_values(id=[3], session=test_session).to_parquet(d1 / "3.parquet")

    chain = dc.read_parquet(d1.as_uri(), source=False, session=test_session)
    assert set(chain.schema) == {"id", "bad"}
    assert sorted(chain.select("id").to_values("id")) == [1, 2, 3]
    with pytest.raises(DatasetPrepareError, match="Unable to merge"):
        chain.to_list()

    # Case 2: ordinary file with extra compatible column + widened id followed by
    # a DataChain file must keep the extra column.
    d2 = tmp_path / "compat"
    d2.mkdir()
    pq.write_table(
        pa.table({"id": pa.array([1], pa.int32()), "extra": [99]}), d2 / "1.parquet"
    )
    dc.read_values(id=[2], session=test_session).to_parquet(d2 / "2.parquet")

    chain2 = dc.read_parquet(d2.as_uri(), source=False, session=test_session)
    assert set(chain2.schema) == {"id", "extra"}
    assert sorted(chain2.to_list("id", "extra")) == [(1, 99), (2, None)]


def test_read_datachain_parquet_select_compatible_nested_sibling(
    tmp_path, test_session
):
    class First(dc.DataModel):
        x: int
        y: int

    class Second(dc.DataModel):
        x: int
        y: str

    dc.read_values(p=[First(x=1, y=10)], session=test_session).to_parquet(
        tmp_path / "1.parquet"
    )
    dc.read_values(p=[Second(x=2, y="oops")], session=test_session).to_parquet(
        tmp_path / "2.parquet"
    )

    chain = dc.read_parquet(tmp_path.as_uri(), source=False, session=test_session)
    assert sorted(chain.to_values("p.x")) == [1, 2]
    assert chain.count() == 2
    with pytest.raises(DatasetPrepareError, match="Unable to merge"):
        chain.to_values("p.y")
    with pytest.raises(DatasetPrepareError, match="Unable to merge"):
        chain.to_values("p")


def test_read_datachain_parquet_json_logical_type_conflicts(tmp_path, test_session):
    # dict vs int must be recorded as a deferred conflict, not silently
    # normalized to JSON.
    d1 = tmp_path / "dict_vs_int"
    d1.mkdir()
    dc.read_values(id=[1], v=[{"a": 3}], session=test_session).to_parquet(
        d1 / "1.parquet"
    )
    dc.read_values(id=[2], v=[3], session=test_session).to_parquet(d1 / "2.parquet")

    chain = dc.read_parquet(d1.as_uri(), source=False, session=test_session)
    assert sorted(chain.select("id").to_values("id")) == [1, 2]
    assert chain.count() == 2
    with pytest.raises(DatasetPrepareError, match="Unable to merge"):
        chain.to_values("v")

    # dict vs str must also be recorded as a deferred conflict.
    d2 = tmp_path / "dict_vs_str"
    d2.mkdir()
    dc.read_values(id=[1], v=[{"a": 3}], session=test_session).to_parquet(
        d2 / "1.parquet"
    )
    dc.read_values(id=[2], v=["hello"], session=test_session).to_parquet(
        d2 / "2.parquet"
    )

    chain2 = dc.read_parquet(d2.as_uri(), source=False, session=test_session)
    assert sorted(chain2.select("id").to_values("id")) == [1, 2]
    with pytest.raises(DatasetPrepareError, match="Unable to merge"):
        chain2.to_values("v")

    # Legitimate alternate JSON vs Arrow list encoding of the same list
    # annotation still unifies cleanly.
    d3 = tmp_path / "list_alt"
    d3.mkdir()
    dc.read_values(id=[1], v=[[1, 2]], session=test_session).to_parquet(
        d3 / "1.parquet"
    )
    dc.read_values(id=[2], v=[[3, 4]], session=test_session).to_parquet(
        d3 / "2.parquet"
    )
    t1 = pq.read_table(d3 / "1.parquet")
    idx = t1.schema.get_field_index("v")
    json_col = pa.array(["[1, 2]"], type=pa.json_())
    t1_json = t1.set_column(idx, pa.field("v", pa.json_()), json_col)
    pq.write_table(t1_json, d3 / "1.parquet")

    chain3 = dc.read_parquet(d3.as_uri(), source=False, session=test_session)
    assert sorted(chain3.to_list("id", "v")) == [(1, [1, 2]), (2, [3, 4])]
