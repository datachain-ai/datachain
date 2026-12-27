"""Parity and edge-case tests for native DuckDB COPY export (Parquet, CSV, JSONL)."""

import csv
import datetime as dt
import io
import json
import math
import warnings
from typing import Annotated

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

    # Unsupported types: dict (JSON), Optional[DataModel], Union
    dict_chain = dc.read_values(d=[{"a": 1}], session=test_session)
    with pytest.raises(NativeScanDeclined):
        dict_chain.settings(native_scan="require").to_parquet(tmp_path / "d.parquet")
    dict_chain.settings(native_scan="auto").to_parquet(tmp_path / "d.parquet")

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
