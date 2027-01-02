"""Parity and edge-case tests for native DuckDB COPY export (Parquet, CSV, JSONL)."""

import csv
import datetime as dt
import io
import json
import math
import warnings
from typing import Annotated

import pyarrow as pa
import pyarrow.csv as pa_csv
import pyarrow.parquet as pq
import pytest
from pydantic import (
    BaseModel,
    Field,
    PlainSerializer,
    RootModel,
    computed_field,
    field_validator,
)

import datachain as dc
from datachain import func
from datachain.lib.arrow_format import (
    DATACHAIN_FORMAT_VERSION_PARQUET_KEY,
    DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY,
)
from datachain.lib.file import File
from datachain.lib.signal_schema import SignalSchema
from datachain.query.parquet import NativeScanDeclined


@pytest.fixture(autouse=True)
def _require_native_export(test_session):
    if not test_session.catalog.warehouse.supports_local_native_export:
        pytest.skip("Warehouse does not support local native export")


class _Inner(BaseModel):
    nnn: str
    count: int


class _Outer(BaseModel):
    label: str
    fr: _Inner


class _KeywordFields(BaseModel):
    select: int
    order: str


def _same_val(a, b) -> bool:
    if (
        isinstance(a, float)
        and isinstance(b, float)
        and math.isnan(a)
        and math.isnan(b)
    ):
        return True
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_val(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and type(a) is type(b):
        return len(a) == len(b) and all(
            _same_val(x, y) for x, y in zip(a, b, strict=True)
        )
    return a == b


def test_native_export_parquet_parity_types_nested_and_roundtrip(
    tmp_path, test_session
):
    t0 = dt.datetime(2024, 1, 2, 3, 4, 5, 123456, tzinfo=dt.UTC)
    t1 = dt.datetime(2025, 6, 7, 8, 9, 10, tzinfo=dt.UTC)
    chain = dc.read_values(
        id=[1, 2, 3],
        f=[1.5, float("nan"), float("inf")],
        opt_f=[None, -0.0, float("-inf")],
        s=["hello", "", 'café,"\n'],
        opt_s=[None, "x", ""],
        b=[True, False, True],
        opt_b=[None, True, False],
        raw=[b"\x00\x01\xff", b"", b"abc"],
        ts=[t0, t1, t0],
        arr=[[1, 2], [], [3]],
        opt_arr=[None, [], [10, 20]],
        nested=[
            _Outer(label="l0", fr=_Inner(nnn="a", count=1)),
            _Outer(label="l1", fr=_Inner(nnn="b", count=2)),
            _Outer(label="l2", fr=_Inner(nnn="c", count=3)),
        ],
        output={
            "id": int,
            "f": float,
            "opt_f": float | None,
            "s": str,
            "opt_s": str | None,
            "b": bool,
            "opt_b": bool | None,
            "raw": bytes,
            "ts": dt.datetime,
            "arr": list[int],
            "opt_arr": list[int] | None,
            "nested": _Outer,
        },
        session=test_session,
    ).order_by("id")

    p_native = tmp_path / "native.parquet"
    p_py = tmp_path / "py.parquet"

    f_native = chain.settings(native_scan="require").to_parquet(p_native)
    chain.settings(native_scan="off").to_parquet(p_py)

    assert isinstance(f_native, File)
    assert f_native.size == p_native.stat().st_size

    s_native = pq.read_schema(p_native)
    s_py = pq.read_schema(p_py)
    assert s_native.names == s_py.names
    assert [f.type for f in s_native] == [f.type for f in s_py]
    assert (
        s_native.metadata[DATACHAIN_FORMAT_VERSION_PARQUET_KEY]
        == s_py.metadata[DATACHAIN_FORMAT_VERSION_PARQUET_KEY]
    )
    assert (
        SignalSchema.deserialize(
            json.loads(s_native.metadata[DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY])
        ).values
        == SignalSchema.deserialize(
            json.loads(s_py.metadata[DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY])
        ).values
    )

    cols = [
        "id",
        "f",
        "opt_f",
        "s",
        "opt_s",
        "b",
        "opt_b",
        "raw",
        "ts",
        "arr",
        "opt_arr",
        "nested.label",
        "nested.fr.nnn",
        "nested.fr.count",
    ]
    rt_native = (
        dc.read_parquet(p_native.as_uri(), session=test_session)
        .order_by("id")
        .to_list(*cols)
    )
    rt_py = (
        dc.read_parquet(p_py.as_uri(), session=test_session)
        .order_by("id")
        .to_list(*cols)
    )
    assert _same_val(rt_native, rt_py)


def test_native_export_parquet_null_downgrade_empty_uri_and_create(
    tmp_path, test_session
):
    # Left outer join produces NULL in non-optional right col -> metadata marks Optional
    left = dc.read_values(id=[1, 2], session=test_session)
    right = dc.read_values(rid=[1], val=[10], session=test_session)
    joined = left.merge(right, on="id", right_on="rid", inner=False).order_by("id")

    p_native = tmp_path / "joined_native.parquet"
    p_py = tmp_path / "joined_py.parquet"
    joined.settings(native_scan="require").to_parquet(p_native.as_uri())
    joined.settings(native_scan="off").to_parquet(p_py.as_uri())

    m_native = SignalSchema.deserialize(
        json.loads(
            pq.read_schema(p_native).metadata[DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY]
        )
    ).values
    m_py = SignalSchema.deserialize(
        json.loads(pq.read_schema(p_py).metadata[DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY])
    ).values
    assert m_native == m_py
    assert m_native["val"] == (int | None)

    # Empty table (0 rows)
    empty = left.filter(dc.C("id") < 0)
    p_e_native = tmp_path / "empty_native.parquet"
    p_e_py = tmp_path / "empty_py.parquet"
    empty.settings(native_scan="require").to_parquet(p_e_native)
    empty.settings(native_scan="off").to_parquet(p_e_py)
    assert pq.read_table(p_e_native).num_rows == 0
    assert pq.read_schema(p_e_native).names == pq.read_schema(p_e_py).names

    # mode="create"
    p_create = tmp_path / "create.parquet"
    left.settings(native_scan="require").to_parquet(p_create, mode="create")
    with pytest.raises(FileExistsError):
        left.settings(native_scan="require").to_parquet(p_create, mode="create")


def test_native_export_parquet_declines_cleanly(tmp_path, test_session, monkeypatch):
    chain = dc.read_values(id=[1, 2], s=["a", "b"], session=test_session)

    # BytesIO
    with pytest.raises(NativeScanDeclined):
        chain.settings(native_scan="require").to_parquet(io.BytesIO())
    buf = io.BytesIO()
    assert chain.settings(native_scan="auto").to_parquet(buf) is None
    assert len(buf.getvalue()) > 0

    # Directory target & partition_cols
    with pytest.raises(NativeScanDeclined):
        chain.settings(native_scan="require").to_parquet(tmp_path / "dir_out")
    with pytest.raises(NativeScanDeclined):
        chain.settings(native_scan="require").to_parquet(
            tmp_path / "part_out", partition_cols=["s"]
        )

    # Extra kwargs
    with pytest.raises(NativeScanDeclined):
        chain.settings(native_scan="require").to_parquet(
            tmp_path / "snappy.parquet", compression="snappy"
        )
    chain.settings(native_scan="auto").to_parquet(
        tmp_path / "snappy.parquet", compression="snappy"
    )

    # Unsupported types: list[dict] (Array(JSON)), Optional[DataModel], Union
    list_dict_chain = dc.read_values(ld=[[{"a": 1}]], session=test_session)
    with pytest.raises(NativeScanDeclined):
        list_dict_chain.settings(native_scan="require").to_parquet(
            tmp_path / "ld.parquet"
        )
    list_dict_chain.settings(native_scan="auto").to_parquet(tmp_path / "ld.parquet")

    opt_model = dc.read_values(
        m=[_Inner(nnn="a", count=1), None],
        output={"m": _Inner | None},
        session=test_session,
    )
    with pytest.raises(NativeScanDeclined):
        opt_model.settings(native_scan="require").to_parquet(tmp_path / "m.parquet")
    opt_model.settings(native_scan="auto").to_parquet(tmp_path / "m.parquet")

    # Env var kill switch
    monkeypatch.setenv("DATACHAIN_NATIVE_SCAN", "off")
    chain.to_parquet(tmp_path / "env_off.parquet")
    assert (tmp_path / "env_off.parquet").exists()


@pytest.mark.parametrize("sep", [",", "\t", ";"])
def test_native_export_csv_byte_for_byte_parity(tmp_path, test_session, sep):
    chain = dc.read_values(
        id=[1, 2, 3, 4],
        opt_i=[10, None, -5, 0],
        f=[1.5, 1.0, float("nan"), float("inf")],
        opt_f=[None, -0.0, float("-inf"), 1e20],
        s=["hello", "", 'a"b,c\nd', "café"],
        opt_s=[None, "", "ok", "x\ty"],
        b=[True, False, True, False],
        opt_b=[None, True, False, None],
        nested=[
            _Inner(nnn="n0", count=1),
            _Inner(nnn="n1", count=2),
            _Inner(nnn="n2", count=3),
            _Inner(nnn="n3", count=4),
        ],
        output={
            "id": int,
            "opt_i": int | None,
            "f": float,
            "opt_f": float | None,
            "s": str,
            "opt_s": str | None,
            "b": bool,
            "opt_b": bool | None,
            "nested": _Inner,
        },
        session=test_session,
    ).order_by("id")

    p_native = tmp_path / "native.csv"
    p_py = tmp_path / "py.csv"
    f_native = chain.settings(native_scan="require").to_csv(p_native, delimiter=sep)
    chain.settings(native_scan="off").to_csv(p_py, delimiter=sep)

    assert isinstance(f_native, File)
    assert f_native.size == p_native.stat().st_size
    assert p_native.read_bytes() == p_py.read_bytes()


def test_native_export_csv_all_strings_empty_sys_and_declines(tmp_path, test_session):
    # All-string table takes single-pass FORCE_QUOTE * path
    s_chain = dc.read_values(
        a=["x", "", None],
        b=["1", 'q"q', "z"],
        output={"a": str | None, "b": str},
        session=test_session,
    ).order_by("b")
    p_sn = tmp_path / "s_native.csv"
    p_sp = tmp_path / "s_py.csv"
    s_chain.settings(native_scan="require").to_csv(p_sn)
    s_chain.settings(native_scan="off").to_csv(p_sp)
    assert p_sn.read_bytes() == p_sp.read_bytes()

    # Empty table (0 rows)
    empty = s_chain.filter(dc.C("b") == "__none__")
    p_en = tmp_path / "e_native.csv"
    p_ep = tmp_path / "e_py.csv"
    empty.settings(native_scan="require").to_csv(p_en)
    empty.settings(native_scan="off").to_csv(p_ep)
    assert p_en.read_bytes() == p_ep.read_bytes()

    # sys=True
    p_sys_n = tmp_path / "sys_native.csv"
    p_sys_p = tmp_path / "sys_py.csv"
    s_chain.settings(sys=True, native_scan="require").to_csv(p_sys_n)
    s_chain.settings(sys=True, native_scan="off").to_csv(p_sys_p)
    assert p_sys_n.read_bytes() == p_sys_p.read_bytes()

    # Declines cleanly on non-default quoting, lineterminator, bytes, list, datetime
    with pytest.raises(NativeScanDeclined):
        s_chain.settings(native_scan="require").to_csv(
            tmp_path / "q.csv", quoting=csv.QUOTE_ALL
        )
    if hasattr(pa_csv.WriteOptions(), "eol"):
        with pytest.raises(NativeScanDeclined):
            s_chain.settings(native_scan="require").to_csv(
                tmp_path / "crlf.csv", lineterminator="\r\n"
            )
    list_chain = dc.read_values(xs=[[1, 2]], session=test_session)
    with pytest.raises(NativeScanDeclined):
        list_chain.settings(native_scan="require").to_csv(tmp_path / "l.csv")
    list_chain.settings(native_scan="auto").to_csv(tmp_path / "l.csv")

    # Invalid options still raise ValueError even in require mode
    with pytest.raises(ValueError):
        s_chain.settings(native_scan="require").to_csv(
            tmp_path / "bad.csv", delimiter=",,"
        )


def test_native_export_jsonl_parity_and_roundtrip(tmp_path, test_session):
    chain = dc.read_values(
        id=[1, 2, 3],
        opt_i=[10, None, -5],
        f=[1.5, float("nan"), float("inf")],
        sci=[1e-5, 1e16, -0.0],
        s=["hello/world", "\x1f", 'café "quoted"\nline'],
        opt_s=[None, "x", ""],
        b=[True, False, True],
        arr=[[1, 2], [], [3]],
        opt_arr=[None, ["a", "b"], []],
        nested=[
            _Outer(label="l0", fr=_Inner(nnn="a", count=1)),
            _Outer(label="l1", fr=_Inner(nnn="b", count=2)),
            _Outer(label="l2", fr=_Inner(nnn="c", count=3)),
        ],
        kw=[
            _KeywordFields(select=1, order="a"),
            _KeywordFields(select=2, order="b"),
            _KeywordFields(select=3, order="c"),
        ],
        output={
            "id": int,
            "opt_i": int | None,
            "f": float,
            "sci": float,
            "s": str,
            "opt_s": str | None,
            "b": bool,
            "arr": list[int],
            "opt_arr": list[str] | None,
            "nested": _Outer,
            "kw": _KeywordFields,
        },
        session=test_session,
    ).order_by("id")

    p_native = tmp_path / "native.jsonl"
    p_py = tmp_path / "py.jsonl"
    f_native = chain.settings(native_scan="require").to_jsonl(p_native)
    chain.settings(native_scan="off").to_jsonl(p_py)

    assert isinstance(f_native, File)
    assert f_native.size == p_native.stat().st_size
    assert not p_native.read_bytes().endswith(b"\n")
    rows_n = [json.loads(line) for line in p_native.read_text().split("\n")]
    rows_p = [json.loads(line) for line in p_py.read_text().split("\n")]
    assert len(rows_n) == len(rows_p) == 3
    for rn, rp in zip(rows_n, rows_p, strict=True):
        assert rn.keys() == rp.keys()
        for k in rn:
            assert _same_val(rn[k], rp[k])

    # Empty table -> 0 bytes
    empty = chain.filter(dc.C("id") < 0)
    p_en = tmp_path / "e_native.jsonl"
    p_ep = tmp_path / "e_py.jsonl"
    empty.settings(native_scan="require").to_jsonl(p_en)
    empty.settings(native_scan="off").to_jsonl(p_ep)
    assert p_en.read_bytes() == p_ep.read_bytes() == b""

    # Round-trip simple rows via dc.read_json(..., format="jsonl")
    simple = dc.read_values(
        id=[1, 2], name=["alice", "bob"], score=[1.5, 2.5], session=test_session
    ).order_by("id")
    p_rt = tmp_path / "rt.jsonl"
    simple.settings(native_scan="require").to_jsonl(p_rt.as_uri())
    assert dc.read_json(p_rt.as_uri(), format="jsonl", session=test_session).order_by(
        "jsonl.id"
    ).to_list("jsonl.id", "jsonl.name", "jsonl.score") == [
        (1, "alice", 1.5),
        (2, "bob", 2.5),
    ]


def test_native_export_jsonl_declines_cleanly(tmp_path, test_session):
    # Optional DataModel -> absent must serialize as null (declined to Python)
    opt_m = dc.read_values(
        id=[1, 2],
        m=[_Inner(nnn="a", count=1), None],
        output={"id": int, "m": _Inner | None},
        session=test_session,
    ).order_by("id")
    with pytest.raises(NativeScanDeclined):
        opt_m.settings(native_scan="require").to_jsonl(tmp_path / "opt_m.jsonl")
    p_auto = tmp_path / "opt_m_auto.jsonl"
    p_off = tmp_path / "opt_m_off.jsonl"
    opt_m.settings(native_scan="auto").to_jsonl(p_auto)
    opt_m.settings(native_scan="off").to_jsonl(p_off)
    assert p_auto.read_bytes() == p_off.read_bytes()

    # datetime & dict declined cleanly
    dt_chain = dc.read_values(
        ts=[dt.datetime(2024, 1, 1, tzinfo=dt.UTC)], session=test_session
    )
    with pytest.raises(NativeScanDeclined):
        dt_chain.settings(native_scan="require").to_jsonl(tmp_path / "dt.jsonl")
    dt_chain.settings(native_scan="auto").to_jsonl(tmp_path / "dt.jsonl")


def test_native_export_atomic_on_udf_failure(tmp_path, test_session):
    chain = dc.read_values(v=[1, 2], session=test_session)

    def boom(v: int) -> int:
        if v == 2:
            raise RuntimeError("boom")
        return v

    for ext, method in [
        ("parquet", "to_parquet"),
        ("csv", "to_csv"),
        ("jsonl", "to_jsonl"),
    ]:
        p = tmp_path / f"keep.{ext}"
        getattr(chain.settings(native_scan="require"), method)(p)
        before = p.read_bytes()
        with pytest.raises(RuntimeError, match="boom"):
            getattr(chain.map(w=boom).settings(native_scan="require"), method)(p)
        assert p.read_bytes() == before


class _ExcludedFieldModel(BaseModel):
    a: int
    hidden_val: str = Field(exclude=True)


class _ComputedFieldModel(BaseModel):
    a: int

    @computed_field  # type: ignore[prop-decorator]
    @property
    def dbl(self) -> int:
        return self.a * 2


class _ValidatedModel(BaseModel):
    s: str

    @field_validator("s")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.upper()


class _AnnotatedSerModel(BaseModel):
    n: Annotated[int, PlainSerializer(lambda x: f"#{x}", return_type=str)]


class _CustomDumpModel(BaseModel):
    a: int

    def model_dump(self, **kwargs):
        return {"z": self.a}


class _StrRoot(RootModel[str]):
    pass


def test_native_export_parquet_null_rewrite_hive_and_glob_paths(tmp_path, test_session):
    chain = dc.read_values(
        year=[1, None],
        xs=[[1], []],
        output={"year": int, "xs": list[int]},
        session=test_session,
    ).order_by("year")

    # Hive-style directory name must NOT inject or overwrite columns during rewrite.
    hive_dir = tmp_path / "year=2026"
    hive_dir.mkdir()
    p_hive_n = hive_dir / "native.parquet"
    p_hive_p = hive_dir / "py.parquet"
    chain.settings(native_scan="require").to_parquet(p_hive_n)
    chain.settings(native_scan="off").to_parquet(p_hive_p)

    assert pq.read_table(p_hive_n).to_pydict() == pq.read_table(p_hive_p).to_pydict()
    assert pq.read_table(p_hive_n).column("year").to_pylist() == [1, None]
    m_n = SignalSchema.deserialize(
        json.loads(
            pq.read_schema(p_hive_n).metadata[DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY]
        )
    ).values
    assert m_n == {"year": int | None, "xs": list[int]}

    # Glob metacharacters in path must NOT break read_parquet during rewrite.
    glob_dir = tmp_path / "runs[ab]"
    glob_dir.mkdir()
    p_glob = glob_dir / "out.parquet"
    chain.settings(native_scan="require").to_parquet(p_glob)
    assert pq.read_table(p_glob).column("year").to_pylist() == [1, None]


def test_native_export_jsonl_pydantic_customizations_and_null_model(
    tmp_path, test_session
):
    cases = [
        dc.read_values(
            m=[_ExcludedFieldModel(a=1, hidden_val="pw")], session=test_session
        ),
        dc.read_values(m=[_ComputedFieldModel(a=2)], session=test_session),
        dc.read_values(m=[_ValidatedModel(s="abc")], session=test_session),
        dc.read_values(m=[_AnnotatedSerModel(n=3)], session=test_session),
        dc.read_values(m=[_CustomDumpModel(a=4)], session=test_session),
        dc.read_values(m=[_StrRoot("hi")], session=test_session),
    ]
    for i, c in enumerate(cases):
        with pytest.raises(NativeScanDeclined):
            c.settings(native_scan="require").to_jsonl(tmp_path / f"req_{i}.jsonl")
        p_auto = tmp_path / f"auto_{i}.jsonl"
        p_off = tmp_path / f"off_{i}.jsonl"
        c.settings(native_scan="auto").to_jsonl(p_auto)
        c.settings(native_scan="off").to_jsonl(p_off)
        assert p_auto.read_bytes() == p_off.read_bytes()

    # Non-optional DataModel holding all-NULL row -> {"m":null}
    null_m = dc.read_values(m=[None], output={"m": _Inner}, session=test_session)
    p_mn = tmp_path / "null_m_native.jsonl"
    p_mp = tmp_path / "null_m_py.jsonl"
    null_m.settings(native_scan="require").to_jsonl(p_mn)
    null_m.settings(native_scan="off").to_jsonl(p_mp)
    assert p_mn.read_bytes() == p_mp.read_bytes() == b'{"m":null}'


def test_native_export_null_float_default_and_hugeint_parity(tmp_path, test_session):
    # func.avg on empty filtered group -> SQL NULL decoded as NaN by RowCodec
    avg_chain = (
        dc.read_values(x=[1.0], session=test_session)
        .filter(dc.C("x") < 0)
        .group_by(y=func.avg("x"))
    )
    for ext, method in [
        ("parquet", "to_parquet"),
        ("csv", "to_csv"),
        ("jsonl", "to_jsonl"),
    ]:
        pn = tmp_path / f"avg_n.{ext}"
        pp = tmp_path / f"avg_p.{ext}"
        getattr(avg_chain.settings(native_scan="require"), method)(pn)
        getattr(avg_chain.settings(native_scan="off"), method)(pp)
        if ext == "parquet":
            assert _same_val(
                pq.read_table(pn).column("y").to_pylist(),
                pq.read_table(pp).column("y").to_pylist(),
            )
            assert math.isnan(pq.read_table(pn).column("y").to_pylist()[0])
        else:
            assert pn.read_bytes() == pp.read_bytes()

    # SUM(BIGINT) producing HUGEINT >= 2**63 in JSONL
    sum_chain = dc.read_values(x=[2**62, 2**62], session=test_session).group_by(
        y=func.sum("x")
    )
    p_sn = tmp_path / "sum_n.jsonl"
    p_sp = tmp_path / "sum_p.jsonl"
    sum_chain.settings(native_scan="require").to_jsonl(p_sn)
    sum_chain.settings(native_scan="off").to_jsonl(p_sp)
    assert p_sn.read_bytes() == p_sp.read_bytes() == b'{"y":9223372036854775808}'


def test_native_export_validation_order_and_csv_option_edge_cases(
    tmp_path, test_session
):
    chain = dc.read_values(x=[1, -2], session=test_session).order_by("x")

    # delimiter=None normalizes to ","
    p_dn = tmp_path / "delim_none_n.csv"
    p_dp = tmp_path / "delim_none_p.csv"
    chain.settings(native_scan="require").to_csv(p_dn, delimiter=None)
    chain.settings(native_scan="off").to_csv(p_dp, delimiter=None)
    assert p_dn.read_bytes() == p_dp.read_bytes()

    # save=None does not error when native_scan="off"
    chain.settings(native_scan="off").to_csv(tmp_path / "save_none.csv", save=None)

    # Unsafe delimiter "-" declines cleanly
    with pytest.raises(NativeScanDeclined):
        chain.settings(native_scan="require").to_csv(
            tmp_path / "dash.csv", delimiter="-"
        )

    # Validation errors always raise ValueError (never NativeScanDeclined)
    with pytest.raises(ValueError, match="chunk_size"):
        chain.settings(native_scan="require").to_parquet(
            tmp_path / "c0.parquet", chunk_size=0
        )
    with pytest.raises(ValueError, match="chunk_size"):
        chain.settings(native_scan="require").to_csv(tmp_path / "c0.csv", chunk_size=0)
    with pytest.raises(ValueError, match="Unsupported write mode"):
        chain.settings(native_scan="require").to_parquet(
            tmp_path / "m.parquet", mode="bad"
        )
    with pytest.raises(ValueError, match="Unsupported write mode"):
        chain.settings(native_scan="require").to_csv(tmp_path / "m.csv", mode="bad")
    with pytest.raises(ValueError, match="stream target"):
        chain.settings(native_scan="require").to_parquet(io.BytesIO(), mode="create")


class _AllOptionalModel(BaseModel):
    a: int | None = None


class _ReqFloatAndIntModel(BaseModel):
    x: float
    y: int


class _ReqOnlyFloatModel(BaseModel):
    x: float


class _ExcludeIfModel(BaseModel):
    a: int
    b: int = Field(exclude_if=lambda v: v == 0)


class _CustomInitModel(BaseModel):
    a: int

    def __init__(self, **data):
        data["a"] = data["a"] + 100
        super().__init__(**data)


class _PostInitModel(BaseModel):
    a: int

    def model_post_init(self, context, /):
        self.a = self.a + 10


def test_native_export_qa_chunk_size_null_models_guards_and_collisions(
    tmp_path, test_session
):
    # 1. Custom chunk_size != DEFAULT_PARQUET_CHUNK_SIZE declines to Python
    #    and preserves row-group sizing in auto mode
    chain5 = dc.read_values(id=[1, 2, 3, 4, 5], session=test_session).order_by("id")
    with pytest.raises(NativeScanDeclined, match="chunk_size"):
        chain5.settings(native_scan="require").to_parquet(
            tmp_path / "cs_req.parquet", chunk_size=2
        )
    p_cs = tmp_path / "cs_auto.parquet"
    chain5.settings(native_scan="auto").to_parquet(p_cs, chunk_size=2)
    assert pq.ParquetFile(p_cs).num_row_groups == 3

    # 2. to_jsonl all-optional model emits {"m":{"a":null}}, NOT {"m":null},
    #    while required-field model with required float emits {"m":null}
    opt_m = dc.read_values(
        m=[_AllOptionalModel(a=None)],
        output={"m": _AllOptionalModel},
        session=test_session,
    )
    p_on, p_op = tmp_path / "all_opt_n.jsonl", tmp_path / "all_opt_p.jsonl"
    opt_m.settings(native_scan="require").to_jsonl(p_on)
    opt_m.settings(native_scan="off").to_jsonl(p_op)
    assert p_on.read_bytes() == p_op.read_bytes() == b'{"m":{"a":null}}'

    req_fl_none = dc.read_values(
        m=[None],
        output={"m": _ReqFloatAndIntModel},
        session=test_session,
    )
    p_rfn, p_rfp = tmp_path / "req_fl_n.jsonl", tmp_path / "req_fl_p.jsonl"
    req_fl_none.settings(native_scan="require").to_jsonl(p_rfn)
    req_fl_none.settings(native_scan="off").to_jsonl(p_rfp)
    assert p_rfn.read_bytes() == p_rfp.read_bytes() == b'{"m":null}'

    req_fl_val = dc.read_values(
        m=[_ReqFloatAndIntModel(x=float("nan"), y=5)],
        output={"m": _ReqFloatAndIntModel},
        session=test_session,
    )
    p_rfvn, p_rfvp = tmp_path / "req_flv_n.jsonl", tmp_path / "req_flv_p.jsonl"
    req_fl_val.settings(native_scan="require").to_jsonl(p_rfvn)
    req_fl_val.settings(native_scan="off").to_jsonl(p_rfvp)
    assert p_rfvn.read_bytes() == p_rfvp.read_bytes()

    only_fl = dc.read_values(
        m=[None],
        output={"m": _ReqOnlyFloatModel},
        session=test_session,
    )
    p_ofn, p_ofp = tmp_path / "only_fl_n.jsonl", tmp_path / "only_fl_p.jsonl"
    only_fl.settings(native_scan="require").to_jsonl(p_ofn)
    only_fl.settings(native_scan="off").to_jsonl(p_ofp)
    assert p_ofn.read_bytes() == p_ofp.read_bytes()

    # 3. JSONL declines json_encoders, exclude_if, custom __init__, model_post_init
    from datachain.lib.model_store import ModelStore

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        class _JsonEncoderModel(BaseModel):
            model_config = {"json_encoders": {int: lambda v: f"i:{v}"}}
            a: int

    try:
        guard_cases = [
            dc.read_values(m=[_JsonEncoderModel(a=1)], session=test_session),
            dc.read_values(m=[_ExcludeIfModel(a=1, b=0)], session=test_session),
            dc.read_values(m=[_CustomInitModel(a=1)], session=test_session),
            dc.read_values(m=[_PostInitModel(a=1)], session=test_session),
        ]
        for i, c in enumerate(guard_cases):
            with pytest.raises(NativeScanDeclined):
                c.settings(native_scan="require").to_jsonl(
                    tmp_path / f"g_req_{i}.jsonl"
                )
            pa_out = tmp_path / f"g_auto_{i}.jsonl"
            po_out = tmp_path / f"g_off_{i}.jsonl"
            c.settings(native_scan="auto").to_jsonl(pa_out)
            c.settings(native_scan="off").to_jsonl(po_out)
            assert pa_out.read_bytes() == po_out.read_bytes()
    finally:
        ModelStore.store.pop(ModelStore.get_name(_JsonEncoderModel), None)

    # 4. Non-regular device target (e.g. /dev/null) declines natively and works in auto
    import os

    if os.path.exists("/dev/null"):
        with pytest.raises(NativeScanDeclined, match=r"non-regular|non-writable"):
            chain5.settings(native_scan="require").to_jsonl("/dev/null")
        chain5.settings(native_scan="auto").to_jsonl("/dev/null")

    # 5. Case-insensitive column collision declines cleanly across Parquet/CSV/JSONL
    coll = dc.read_values(a=[1], session=test_session).mutate(A=dc.C("a") + 1)
    for ext, method in [
        ("parquet", "to_parquet"),
        ("csv", "to_csv"),
        ("jsonl", "to_jsonl"),
    ]:
        with pytest.raises(NativeScanDeclined, match="case-insensitive"):
            getattr(coll.settings(native_scan="require"), method)(
                tmp_path / f"coll.{ext}"
            )


class _NestedMeta(BaseModel):
    tag: str
    score: float | None = None
    extra: dict | None = None


class _RecordWithMeta(BaseModel):
    name: str
    meta: _NestedMeta
    tags: list[str]
    ts: dt.datetime | None = None


def _assert_parquet_parity(p_native, p_py, session):
    s_n = pq.read_schema(p_native)
    s_p = pq.read_schema(p_py)
    assert s_n.names == s_p.names
    assert [f.type for f in s_n] == [f.type for f in s_p]
    assert (
        s_n.metadata[DATACHAIN_FORMAT_VERSION_PARQUET_KEY]
        == s_p.metadata[DATACHAIN_FORMAT_VERSION_PARQUET_KEY]
    )
    ss_n = SignalSchema.deserialize(
        json.loads(s_n.metadata[DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY])
    )
    ss_p = SignalSchema.deserialize(
        json.loads(s_p.metadata[DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY])
    )
    assert ss_n.values == ss_p.values

    t_n = pq.read_table(p_native)
    t_p = pq.read_table(p_py)
    assert t_n.num_rows == t_p.num_rows
    for col in s_n.names:
        v_n = t_n.column(col).to_pylist()
        v_p = t_p.column(col).to_pylist()
        if str(s_n.field(col).type) == "extension<arrow.json>":
            assert [None if x is None else json.loads(x) for x in v_n] == [
                None if x is None else json.loads(x) for x in v_p
            ]
        else:
            assert _same_val(v_n, v_p)

    # Also verify dc.read_parquet round-trip preserves identical SignalSchema
    c_n = dc.read_parquet(p_native.as_uri(), source=False, session=session)
    c_p = dc.read_parquet(p_py.as_uri(), source=False, session=session)
    assert c_n._effective_signals_schema.values == c_p._effective_signals_schema.values


def test_native_export_parquet_file_source_and_nested_json_models(
    tmp_path, test_session
):
    """Native to_parquet supports File, ArrowRow (default source=True from
    read_csv / read_parquet), dict/JSON columns, and deeply nested DataModels."""
    # 1. dc.read_csv(dir).to_parquet(...) with default source=True
    csv_dir = tmp_path / "csv_in"
    csv_dir.mkdir()
    (csv_dir / "a.csv").write_text("id,name\n1,alice\n2,bob\n", encoding="utf-8")
    (csv_dir / "b.csv").write_text("id,name\n3,carol\n", encoding="utf-8")

    csv_chain = dc.read_csv(csv_dir.as_uri(), session=test_session).order_by("id")
    p_csv_n = tmp_path / "csv_src_native.parquet"
    p_csv_p = tmp_path / "csv_src_py.parquet"
    csv_chain.settings(native_scan="require").to_parquet(p_csv_n)
    csv_chain.settings(native_scan="off").to_parquet(p_csv_p)
    _assert_parquet_parity(p_csv_n, p_csv_p, test_session)

    # 2. dc.read_parquet(in).to_parquet(out) with default source=True
    pq_in = tmp_path / "pq_in.parquet"
    dc.read_values(id=[10, 20], v=["x", "y"], session=test_session).order_by(
        "id"
    ).to_parquet(pq_in)
    pq_chain = dc.read_parquet(pq_in.as_uri(), session=test_session).order_by("id")
    p_pq_n = tmp_path / "pq_src_native.parquet"
    p_pq_p = tmp_path / "pq_src_py.parquet"
    pq_chain.settings(native_scan="require").to_parquet(p_pq_n)
    pq_chain.settings(native_scan="off").to_parquet(p_pq_p)
    _assert_parquet_parity(p_pq_n, p_pq_p, test_session)

    # 3. dc.read_storage(dir).to_parquet(out) with File column
    st_chain = dc.read_storage(csv_dir.as_uri(), session=test_session).order_by(
        "file.path"
    )
    p_st_n = tmp_path / "storage_native.parquet"
    p_st_p = tmp_path / "storage_py.parquet"
    st_chain.settings(native_scan="require").to_parquet(p_st_n)
    st_chain.settings(native_scan="off").to_parquet(p_st_p)
    _assert_parquet_parity(p_st_n, p_st_p, test_session)

    # 4. Nested DataModel (Optional scalar + JSON) and top-level dict null downgrade
    t0 = dt.datetime(2025, 3, 4, 5, 6, 7, tzinfo=dt.UTC)
    nested_chain = dc.read_values(
        id=[1, 2],
        rec=[
            _RecordWithMeta(
                name="r1",
                meta=_NestedMeta(
                    tag="t1", score=1.25, extra={"k": [1, None], "u": "ü"}
                ),
                tags=["a", "b"],
                ts=t0,
            ),
            _RecordWithMeta(
                name="r2",
                meta=_NestedMeta(tag="t2", score=None, extra=None),
                tags=[],
                ts=None,
            ),
        ],
        top_meta=[{"ok": True}, None],
        output={
            "id": int,
            "rec": _RecordWithMeta,
            "top_meta": dict,  # non-optional -> must downgrade to Optional[dict]
        },
        session=test_session,
    ).order_by("id")
    p_nm_n = tmp_path / "nested_meta_native.parquet"
    p_nm_p = tmp_path / "nested_meta_py.parquet"
    nested_chain.settings(native_scan="require").to_parquet(p_nm_n)
    nested_chain.settings(native_scan="off").to_parquet(p_nm_p)
    _assert_parquet_parity(p_nm_n, p_nm_p, test_session)
    ss = SignalSchema.deserialize(
        json.loads(pq.read_schema(p_nm_n).metadata[DATACHAIN_SIGNAL_SCHEMA_PARQUET_KEY])
    )
    assert ss.values["top_meta"] == (dict | None)


def _staging_dirs(tmp_root: str) -> list[str]:
    import os

    if not os.path.isdir(tmp_root):
        return []
    return [d for d in os.listdir(tmp_root) if d.startswith(".datachain-staging-")]


def _norm_schema(schema: dict) -> dict:
    return {
        k: (v.to_dict() if not isinstance(v, type) else v) for k, v in schema.items()
    }


@pytest.mark.parametrize(
    "cloud_type,version_aware", [("s3", True), ("s3", False)], indirect=True
)
def test_native_export_remote_s3_emulator_parity_and_cleanup(
    cloud_test_catalog_upload, version_aware
):
    """Native to_parquet / to_csv / to_jsonl upload cleanly to local S3 emulator
    with File metadata parity, mode='create' conflict checks, fs_kwargs, and
    zero leaked staging directories on success or failure."""
    import os

    ctc = cloud_test_catalog_upload
    session = ctc.session
    chain = dc.read_values(
        id=[1, 2, 3],
        name=["alice", "bob", None],
        score=[1.5, float("nan"), 3.25],
        output={"id": int, "name": str | None, "score": float},
        session=session,
    ).order_by("id")

    tmp_root = session.catalog.cache.tmp_dir

    for ext, method in [
        ("parquet", "to_parquet"),
        ("csv", "to_csv"),
        ("jsonl", "to_jsonl"),
    ]:
        uri_n = f"{ctc.src_uri}/native_out.{ext}"
        uri_p = f"{ctc.src_uri}/py_out.{ext}"
        before_dirs = _staging_dirs(tmp_root)
        f_n = getattr(chain.settings(native_scan="require"), method)(
            uri_n, fs_kwargs={}
        )
        f_p = getattr(chain.settings(native_scan="off"), method)(uri_p, fs_kwargs={})
        assert _staging_dirs(tmp_root) == before_dirs

        assert isinstance(f_n, File) and isinstance(f_p, File)
        assert f_n.source == f_p.source
        assert f_n.etag and bool(f_n.version) is version_aware
        raw_n = f_n.read_bytes()
        raw_p = f_p.read_bytes()
        assert f_n.size == len(raw_n)
        if ext == "parquet":
            t_n = pq.read_table(io.BytesIO(raw_n))
            t_p = pq.read_table(io.BytesIO(raw_p))
            assert t_n.schema.names == t_p.schema.names
            assert _same_val(t_n.to_pydict(), t_p.to_pydict())
            assert dc.read_parquet(uri_n, source=False, session=session).order_by(
                "id"
            ).to_list("id", "name") == [(1, "alice"), (2, "bob"), (3, None)]
        else:
            assert f_n.size == f_p.size
            assert raw_n == raw_p

    # mode="create" succeeds once and raises FileExistsError on conflict
    create_uri = f"{ctc.src_uri}/create_once.parquet"
    f_c = chain.settings(native_scan="require").to_parquet(create_uri, mode="create")
    assert isinstance(f_c, File) and f_c.size > 0
    with pytest.raises(FileExistsError):
        chain.settings(native_scan="require").to_parquet(create_uri, mode="create")
    # mode="overwrite" succeeds over existing object
    f_ow = chain.settings(native_scan="require").to_parquet(
        create_uri, mode="overwrite"
    )
    assert isinstance(f_ow, File) and f_ow.size > 0

    # On UDF failure mid-export: no remote object uploaded and no leaked staging dir
    def boom(id: int) -> int:
        if id == 2:
            raise RuntimeError("remote boom")
        return id

    fail_uri = f"{ctc.src_uri}/never_created.parquet"
    before_dirs = _staging_dirs(tmp_root)
    with pytest.raises(RuntimeError, match="remote boom"):
        chain.map(x=boom).settings(native_scan="require").to_parquet(fail_uri)
    client = session.catalog.get_client(ctc.src_uri)
    assert not client.fs.exists(f"{client.name}/never_created.parquet")
    assert _staging_dirs(tmp_root) == before_dirs

    # Missing remote staging dir declines cleanly so to_jsonl falls back to streaming
    orig_tmp = client.cache.odb.tmp_dir
    client.cache.odb.tmp_dir = os.path.join(tmp_root, "nonexistent-staging-dir")
    try:
        j_uri = f"{ctc.src_uri}/fallback_stream.jsonl"
        with pytest.raises(NativeScanDeclined, match="remote staging directory"):
            chain.settings(native_scan="require").to_jsonl(j_uri)
        f_j = chain.settings(native_scan="auto").to_jsonl(j_uri)
        assert isinstance(f_j, File) and f_j.size > 0
    finally:
        client.cache.odb.tmp_dir = orig_tmp


def test_native_save_to_parquet_full_parity(tmp_path, test_session, mocker):
    """save(..., to=...) uses native DuckDB COPY TO and matches Python path 100%
    for preview, num_objects, size, feature_schema, File/DataModel/JSON, empty
    datasets, directory targets, and dc.read_dataset() round-trip."""
    from datachain.lib import arrow_write

    src_dir = tmp_path / "files"
    src_dir.mkdir()
    (src_dir / "a.txt").write_bytes(b"hello")
    (src_dir / "b.txt").write_bytes(b"world!!")

    # Rich chain with File, nested DataModel, JSON, lists, bytes, NaN, and NULLs.
    def enrich(file: File):
        is_a = file.path.endswith("a.txt")
        return (
            1 if is_a else 2,
            10 if is_a else None,
            1.5 if is_a else float("nan"),
            ["x", "y"] if is_a else [],
            b"\x00\x01" if is_a else b"ok",
            {"k": 1} if is_a else None,
            _Inner(nnn=file.path, count=1 if is_a else 2),
        )

    chain = (
        dc.read_storage(src_dir.as_uri(), session=test_session)
        .order_by("file.path")
        .map(
            enrich,
            params=["file"],
            output={
                "id": int,
                "opt_i": int | None,
                "score": float,
                "tags": list[str],
                "raw": bytes,
                "meta": dict | None,
                "box": _Inner,
            },
        )
        .order_by("id")
    )

    copy_spy = mocker.spy(test_session.catalog.warehouse, "copy_query_to_file")
    py_spy = mocker.spy(arrow_write, "write_single_file")

    p_native = tmp_path / "saved_native.parquet"
    p_py = tmp_path / "saved_py.parquet"
    ds_n = chain.settings(native_scan="require").save("sv_native", to=p_native)
    assert copy_spy.call_count >= 1
    assert py_spy.call_count == 0

    ds_p = chain.settings(native_scan="off").save("sv_py", to=p_py)
    assert py_spy.call_count == 1

    cat = test_session.catalog
    v_n = cat.get_dataset(
        "sv_native", versions=["1.0.0"], include_preview=True
    ).get_version("1.0.0")
    v_p = cat.get_dataset(
        "sv_py", versions=["1.0.0"], include_preview=True
    ).get_version("1.0.0")

    assert v_n.num_objects == v_p.num_objects == 2
    assert v_n.size == v_p.size == len(b"hello") + len(b"world!!")
    assert v_n.feature_schema == v_p.feature_schema
    assert _norm_schema(v_n.schema) == _norm_schema(v_p.schema)
    assert v_n.preview is not None and v_p.preview is not None
    assert len(v_n.preview) == len(v_p.preview) == 2
    for rn, rp in zip(v_n.preview, v_p.preview, strict=True):
        assert rn.keys() == rp.keys()
        for k in rn:
            assert _same_val(rn[k], rp[k]), (
                f"preview mismatch on {k}: {rn[k]!r} != {rp[k]!r}"
            )

    _assert_parquet_parity(p_native, p_py, test_session)
    rt_n = (
        dc.read_dataset("sv_native", session=test_session)
        .settings(sys=True)
        .order_by("sys.id")
    )
    rt_p = (
        dc.read_dataset("sv_py", session=test_session)
        .settings(sys=True)
        .order_by("sys.id")
    )
    assert _same_val(rt_n.to_list(), rt_p.to_list())
    assert ds_n.version == ds_p.version == "1.0.0"

    # Empty dataset (0 rows)
    empty = chain.filter(dc.C("id") < 0)
    empty.settings(native_scan="require").save(
        "sv_empty_n", to=tmp_path / "empty_n.parquet"
    )
    empty.settings(native_scan="off").save(
        "sv_empty_p", to=tmp_path / "empty_p.parquet"
    )
    ve_n = cat.get_dataset(
        "sv_empty_n", versions=["1.0.0"], include_preview=True
    ).get_version("1.0.0")
    ve_p = cat.get_dataset(
        "sv_empty_p", versions=["1.0.0"], include_preview=True
    ).get_version("1.0.0")
    assert (ve_n.num_objects, ve_n.size, ve_n.preview, ve_n.feature_schema) == (
        ve_p.num_objects,
        ve_p.size,
        ve_p.preview,
        ve_p.feature_schema,
    )
    assert dc.read_dataset("sv_empty_n", session=test_session).count() == 0

    # Directory target (single file per version) uses native COPY TO
    runs_dir = tmp_path / "runs"
    py_spy.reset_mock()
    copy_spy.reset_mock()
    ds_dir = (
        dc.read_values(x=[10, 20], session=test_session)
        .order_by("x")
        .settings(native_scan="require")
        .save("sv_dir", to=runs_dir)
    )
    assert copy_spy.call_count >= 1
    assert py_spy.call_count == 0
    assert (runs_dir / "1.0.0.parquet").is_file()
    assert ds_dir.order_by("x").to_values("x") == [10, 20]


def test_native_save_to_parquet_null_free_required_leaves_and_declines(
    tmp_path, test_session
):
    """null_free rewrite, required nested DataModel null validation, and declines."""
    cat = test_session.catalog
    left = dc.read_values(id=[1, 2], session=test_session)
    right = dc.read_values(id=[1], val=[42], session=test_session)
    joined = left.merge(right, on="id", inner=False).order_by("id")
    jn = joined.settings(native_scan="require").save(
        "sv_null_n", to=tmp_path / "null_n.parquet"
    )
    jp = joined.settings(native_scan="off").save(
        "sv_null_p", to=tmp_path / "null_p.parquet"
    )
    vn_null = cat.get_dataset(
        "sv_null_n", versions=["1.0.0"], include_preview=True
    ).get_version("1.0.0")
    vp_null = cat.get_dataset(
        "sv_null_p", versions=["1.0.0"], include_preview=True
    ).get_version("1.0.0")
    assert vn_null.feature_schema == vp_null.feature_schema
    assert vn_null.preview == vp_null.preview
    assert jn.order_by("id").to_list("id", "val") == jp.order_by("id").to_list(
        "id", "val"
    )

    # Required nested DataModel leaf holding NULL raises ValueError before publish
    import pyarrow as pa

    src_box = dc.read_values(
        id=[1, 2],
        box=[_Inner(nnn="a", count=1), _Inner(nnn="b", count=2)],
        session=test_session,
    ).save("sv_box_src")
    tbl_name = cat.warehouse.dataset_table_name(src_box.dataset, src_box.version)
    pq_path = cat.warehouse.db.parquet_path_for_table(tbl_name)
    assert pq_path is not None
    t_box = pq.read_table(pq_path)
    idx_nnn = t_box.schema.get_field_index("box__nnn")
    pq.write_table(
        t_box.set_column(idx_nnn, "box__nnn", pa.array(["a", None], type=pa.string())),
        pq_path,
    )
    bad_nested = dc.read_dataset("sv_box_src", session=test_session).order_by("id")
    bad_path = tmp_path / "bad_nested.parquet"
    with pytest.raises(ValueError, match=r"holds None in box\.nnn"):
        bad_nested.settings(native_scan="require").save("sv_bad_nested", to=bad_path)
    assert not bad_path.exists()
    with pytest.raises(ValueError, match=r"holds None in box\.nnn"):
        bad_nested.settings(native_scan="off").save("sv_bad_nested_py", to=bad_path)
    assert not bad_path.exists()

    # Declines cleanly on multi-file options, custom chunk_size, and optional models
    simple = dc.read_values(k=[1, 2], v=["a", "b"], session=test_session)
    with pytest.raises(NativeScanDeclined):
        simple.settings(native_scan="require").save(
            "sv_decl_part", to=tmp_path / "p_runs", partition_cols=["k"]
        )
    with pytest.raises(NativeScanDeclined):
        simple.settings(native_scan="require").save(
            "sv_decl_chunk", to=tmp_path / "c.parquet", chunk_size=1
        )
    opt_model = dc.read_values(
        id=[1, 2],
        box=[_Inner(nnn="a", count=1), None],
        output={"id": int, "box": _Inner | None},
        session=test_session,
    )
    with pytest.raises(NativeScanDeclined):
        opt_model.settings(native_scan="require").save(
            "sv_decl_opt", to=tmp_path / "opt.parquet"
        )
    assert (
        opt_model.settings(native_scan="auto")
        .save("sv_decl_opt_auto", to=tmp_path / "opt_auto.parquet")
        .count()
        == 2
    )


@pytest.mark.parametrize(
    "cloud_type,version_aware", [("s3", True), ("s3", False)], indirect=True
)
def test_native_save_to_s3_emulator_parity(cloud_test_catalog_upload, version_aware):
    """Native save(..., to='s3://...') matches Python path for preview, stats,
    schema, and dc.read_dataset round-trip with zero leaked staging dirs."""
    ctc = cloud_test_catalog_upload
    session, cat = ctc.session, ctc.catalog
    chain = dc.read_values(
        id=[1, 2, 3],
        name=["alice", "bob", None],
        score=[1.5, float("nan"), 3.25],
        output={"id": int, "name": str | None, "score": float},
        session=session,
    ).order_by("id")

    tmp_root = session.catalog.cache.tmp_dir
    before_dirs = _staging_dirs(tmp_root)
    uri_n = f"{ctc.src_uri}/save_native.parquet"
    uri_p = f"{ctc.src_uri}/save_py.parquet"
    chain.settings(native_scan="require").save("s3_sv_n", to=uri_n)
    chain.settings(native_scan="off").save("s3_sv_p", to=uri_p)
    assert _staging_dirs(tmp_root) == before_dirs

    v_n = cat.get_dataset(
        "s3_sv_n", versions=["1.0.0"], include_preview=True
    ).get_version("1.0.0")
    v_p = cat.get_dataset(
        "s3_sv_p", versions=["1.0.0"], include_preview=True
    ).get_version("1.0.0")

    assert (
        v_n.num_objects,
        v_n.size,
        v_n.feature_schema,
        _norm_schema(v_n.schema),
    ) == (
        v_p.num_objects,
        v_p.size,
        v_p.feature_schema,
        _norm_schema(v_p.schema),
    )
    assert _same_val(v_n.preview, v_p.preview)
    assert _same_val(
        dc.read_dataset("s3_sv_n", session=session).order_by("id").to_list(),
        dc.read_dataset("s3_sv_p", session=session).order_by("id").to_list(),
    )


def test_native_export_parquet_zstd_compression_allowed(tmp_path, test_session):
    """Explicit compression='zstd'/'ZSTD' stays native; other codecs/None decline."""
    chain = dc.read_values(id=[1, 2], s=["a", "b"], session=test_session).order_by("id")
    for codec in ("zstd", "ZSTD", "Zstd"):
        p_n = tmp_path / f"native_{codec}.parquet"
        p_p = tmp_path / f"py_{codec}.parquet"
        chain.settings(native_scan="require").to_parquet(p_n, compression=codec)
        chain.settings(native_scan="off").to_parquet(p_p, compression="zstd")
        _assert_parquet_parity(p_n, p_p, test_session)

    for bad_codec in ("snappy", "gzip", "none", None):
        with pytest.raises(NativeScanDeclined, match="extra Parquet options"):
            chain.settings(native_scan="require").to_parquet(
                tmp_path / f"decl_{bad_codec}.parquet", compression=bad_codec
            )


def test_native_export_csv_timestamp_json_file_and_source_parity(
    tmp_path, test_session
):
    """Native to_csv matches Python byte-for-byte on UTC timestamps, JSON/dict,
    File (read_storage), and source=True (read_parquet / read_csv)."""
    csv_dir = tmp_path / "src_dir"
    csv_dir.mkdir()
    (csv_dir / "a.csv").write_text("id,name\n1,alice\n2,bob\n", encoding="utf-8")
    pq_in = tmp_path / "in.parquet"
    dc.read_values(id=[1, 2], tag=["x", "y"], session=test_session).order_by(
        "id"
    ).to_parquet(pq_in)

    # 1. Timestamps + JSON/dict + File with location
    rich = dc.read_values(
        id=[1, 2, 3, 4],
        ts=[
            dt.datetime(1970, 1, 1, tzinfo=dt.UTC),
            dt.datetime(2024, 6, 15, 8, 9, 10, 123456, tzinfo=dt.UTC),
            dt.datetime(1, 1, 1, tzinfo=dt.UTC),
            None,
        ],
        meta=[
            {"a": 1, "b": "hi,there", "uri": "s3://b/a.tar", "eps": 1e-5, "big": 1e20},
            {},
            None,
            {"nested": [1, True, 'x"y'], "u": "café"},
        ],
        f=[
            File(
                source="s3://b",
                path="a.txt",
                size=10,
                location=[{"uri": "s3://b/a.tar", "o": 0}],
            ),
            File(source="s3://b", path="b.txt", size=20),
            File(
                source="s3://b",
                path="c.txt",
                size=30,
                last_modified=dt.datetime(2025, 1, 2, 3, 4, 5, tzinfo=dt.UTC),
            ),
            File(source="s3://b", path="d.txt", size=40),
        ],
        output={
            "id": int,
            "ts": dt.datetime | None,
            "meta": dict | None,
            "f": File,
        },
        session=test_session,
    ).order_by("id")
    p_rn, p_rp = tmp_path / "rich_n.csv", tmp_path / "rich_p.csv"
    rich.settings(native_scan="require").to_csv(p_rn)
    rich.settings(native_scan="off").to_csv(p_rp)
    assert p_rn.read_bytes() == p_rp.read_bytes()

    # 2. read_storage, read_csv(source=True), read_csv(delimiter="/"), read_parquet
    slash_csv = tmp_path / "slash.csv"
    slash_csv.write_text("id/name\n1/alice\n2/bob\n", encoding="utf-8")
    for label, ch in [
        (
            "storage",
            dc.read_storage(csv_dir.as_uri(), session=test_session).order_by(
                "file.path"
            ),
        ),
        (
            "csv_src",
            dc.read_csv(csv_dir.as_uri(), source=True, session=test_session).order_by(
                "id"
            ),
        ),
        (
            "csv_slash",
            dc.read_csv(
                slash_csv.as_uri(), delimiter="/", source=True, session=test_session
            )
            .persist()
            .order_by("id"),
        ),
        (
            "pq_src",
            dc.read_parquet(pq_in.as_uri(), source=True, session=test_session).order_by(
                "id"
            ),
        ),
    ]:
        p_n = tmp_path / f"{label}_n.csv"
        p_p = tmp_path / f"{label}_p.csv"
        ch.settings(native_scan="require").to_csv(p_n)
        ch.settings(native_scan="off").to_csv(p_p)
        assert p_n.read_bytes() == p_p.read_bytes(), label

    # 3. Timestamp-colliding delimiters decline cleanly
    for sep in (" ", ":", "Z"):
        with pytest.raises(NativeScanDeclined, match="delimiter="):
            rich.settings(native_scan="require").to_csv(
                tmp_path / f"sep_{ord(sep)}.csv", delimiter=sep
            )

    # 4. list[bytes] and dict[str, bytes] decline natively and succeed via Python
    lb_chain = dc.read_values(
        id=[1],
        lb=[[b"raw"]],
        output={"id": int, "lb": list[bytes]},
        session=test_session,
    )
    with pytest.raises(NativeScanDeclined):
        lb_chain.settings(native_scan="require").to_csv(tmp_path / "lb_req.csv")
    lb_auto = tmp_path / "lb_auto.csv"
    lb_off = tmp_path / "lb_off.csv"
    lb_chain.settings(native_scan="auto").to_csv(lb_auto)
    lb_chain.settings(native_scan="off").to_csv(lb_off)
    assert lb_auto.read_bytes() == lb_off.read_bytes()

    db_chain = dc.read_values(
        d=[None], output={"d": dict[str, bytes] | None}, session=test_session
    )
    with pytest.raises(NativeScanDeclined, match="bytes nested inside JSON"):
        db_chain.settings(native_scan="require").to_csv(tmp_path / "db_req.csv")
    db_auto = tmp_path / "db_auto.csv"
    db_off = tmp_path / "db_off.csv"
    db_chain.settings(native_scan="auto").to_csv(db_auto)
    db_chain.settings(native_scan="off").to_csv(db_off)
    assert db_auto.read_bytes() == db_off.read_bytes()


def test_native_export_csv_unlinks_body_before_publish_and_logs_debug_on_decline(
    tmp_path, test_session, mocker, caplog
):
    """staged.body is removed before publish runs, and decline emits a debug log."""
    import logging
    import os

    from datachain.client import publish as publish_mod

    chain = dc.read_values(id=[1, 2], s=["a", "b"], session=test_session).order_by("id")

    # Verify .body is already gone when staged_file exits (before publish/move)
    seen_body_exists: list[bool] = []
    orig_replace = os.replace

    def _spy_replace(src, dst):
        seen_body_exists.append(os.path.exists(str(src) + ".body"))
        return orig_replace(src, dst)

    mocker.patch.object(publish_mod.os, "replace", side_effect=_spy_replace)
    out = tmp_path / "out.csv"
    chain.settings(native_scan="require").to_csv(out)
    assert seen_body_exists == [False]
    assert not any(p.name.endswith(".body") for p in tmp_path.iterdir())

    # Verify logger.debug on decline in auto mode
    with caplog.at_level(logging.DEBUG, logger="datachain"):
        chain.settings(native_scan="auto").to_parquet(
            tmp_path / "snappy_dbg.parquet", compression="snappy"
        )
    assert any(
        "Native parquet export declined:" in rec.message for rec in caplog.records
    )


def test_native_export_parquet_nullable_concat_tables(tmp_path, test_session):
    """Parquet fields remain nullable=True so non-null and nullable exports
    can be combined with pa.concat_tables without schema mismatch."""
    a_path = tmp_path / "a.parquet"
    b_path = tmp_path / "b.parquet"
    dc.read_values(x=[1, 2], s=["a", "b"], session=test_session).settings(
        native_scan="require"
    ).to_parquet(a_path)
    dc.read_values(x=[3, None], s=["c", None], session=test_session).settings(
        native_scan="require"
    ).to_parquet(b_path)

    tbl_a = pq.read_table(a_path)
    tbl_b = pq.read_table(b_path)
    assert all(f.nullable for f in tbl_a.schema)
    assert all(f.nullable for f in tbl_b.schema)
    combined = pa.concat_tables([tbl_a, tbl_b])
    assert combined.column("x").to_pylist() == [1, 2, 3, None]
    assert combined.column("s").to_pylist() == ["a", "b", "c", None]
