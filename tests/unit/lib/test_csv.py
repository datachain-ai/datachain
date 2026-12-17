import csv
from contextlib import nullcontext
from datetime import UTC, datetime

import pyarrow as pa
import pyarrow.csv as pacsv
import pytest
from pydantic import BaseModel, ConfigDict, field_validator

import datachain as dc
from datachain.lib.csv_io import encode_csv_cell, write_csv
from datachain.lib.data_model import DataModel
from datachain.lib.file import File
from datachain.lib.signal_schema import SignalSchema
from tests.utils import skip_if_not_sqlite


class BlobItem(BaseModel):
    model_config = ConfigDict(ser_json_bytes="base64", val_json_bytes="base64")
    name: str | dict[str, int]
    raw: bytes | int
    scores: dict[bytes, int] = {}


class HexBlobItem(BaseModel):
    model_config = ConfigDict(ser_json_bytes="hex", val_json_bytes="hex")
    raw: bytes
    scores: dict[bytes, int] = {}


class IncItem(DataModel):
    x: int

    @field_validator("x")
    @classmethod
    def _inc(cls, v: int) -> int:
        return v + 1


def test_encode_nested_csv_cells():
    t0 = datetime(2023, 1, 1, tzinfo=UTC)
    assert encode_csv_cell(None, bytes | None) is None
    assert encode_csv_cell("null", dict[str, int] | None) is None
    assert encode_csv_cell(t0, datetime) == t0
    assert encode_csv_cell((1, "a")) == '[1,"a"]'
    assert encode_csv_cell([b"a", b"b"], list[bytes]) == '["YQ==","Yg=="]'
    assert encode_csv_cell({"k": b"a"}, dict[str, bytes]) == '{"k":"YQ=="}'
    item = BlobItem(name="null", raw=b"\xff", scores={b"abc": 1})
    exp = '[{"name":"null","raw":"\\/w==","scores":{"YWJj":1}}]'
    raw_in = '[{"name":"null","raw":"_w==","scores":{"YWJj":1}}]'
    assert encode_csv_cell([item], list[BlobItem]) == exp
    assert encode_csv_cell(raw_in, list[BlobItem]) == exp
    hex_item = HexBlobItem(raw=b"\xff\x00", scores={b"\xab\xcd": 1})
    hex_exp = '[{"raw":"\\/wA=","scores":{"q80=":1}}]'
    hex_raw = '[{"raw":"ff00","scores":{"abcd":1}}]'
    assert encode_csv_cell([hex_item], list[HexBlobItem]) == hex_exp
    assert encode_csv_cell(hex_raw, list[HexBlobItem]) == hex_exp


def test_csv_quotes_json_with_custom_line_terminator(tmp_dir, test_session):
    target = File.at(tmp_dir / "nested.csv", session=test_session)
    with (
        nullcontext()
        if hasattr(pacsv.WriteOptions, "eol")
        else pytest.raises(ValueError, match="lineterminator")
    ):
        written = write_csv(
            target,
            SignalSchema({"m": dict[str, bytes]}),
            [[[{"k": b"\xff"}]]],
            lineterminator="\r\n",
            quoting=csv.QUOTE_ALL,
        )
        assert written.read_bytes() == b'"m"\r\n"{""k"":""\\/w==""}"\r\n'


def test_to_csv_rejects_unsupported_options(tmp_dir, test_session):
    (dest := tmp_dir / "existing.csv").write_text("keep\n")
    chain = dc.read_values(v=[1, 2], session=test_session)
    for bad_kw, opt in (
        ({"delimiter": "::"}, "delimiter"),
        ({"delimiter": "§"}, "delimiter"),
        ({"quotechar": "'"}, "quotechar"),
        ({"escapechar": "\\"}, "escapechar"),
        ({"dialect": "excel"}, "dialect"),
        ({"quoting": csv.QUOTE_NONNUMERIC}, "quoting"),
        ({"lineterminator": ""}, "lineterminator"),
    ):
        with pytest.raises(ValueError, match=opt):
            chain.to_csv(dest, **bad_kw)
    assert dest.read_text() == "keep\n"


@skip_if_not_sqlite
def test_to_csv_failure_cleans_up_query_and_preserves_file(tmp_dir, test_session):
    chain = dc.read_values(v=["ok", "a,b"], session=test_session)
    joined = chain.union(chain).merge(chain, on="v")
    dest = tmp_dir / "failed.csv"
    dest.write_bytes(b"original")
    with pytest.raises(pa.ArrowInvalid, match="quoting"):
        joined.to_csv(dest, chunk_size=1, quoting=csv.QUOTE_NONE)
    assert dest.read_bytes() == b"original"
    assert not test_session.catalog.warehouse.db.list_tables("tmp_%")


@skip_if_not_sqlite
def test_csv_stored_model_values(tmp_dir, test_session):
    for name, item, expected in (
        ("inc", IncItem(x=1), '[{"x":2}]'),
        (
            "hex",
            HexBlobItem(raw=b"\xff\x00", scores={b"\xab\xcd": 1}),
            '[{"raw":"\\/wA=","scores":{"q80=":1}}]',
        ),
    ):
        dest = tmp_dir / f"{name}_to.csv"
        dc.read_values(
            items=[[item]],
            output={"items": list[type(item)]},
            session=test_session,
        ).save(f"{name}_src").to_csv(dest)
        with open(dest, newline="") as fp:
            rows = list(csv.DictReader(fp))
        assert len(rows) == 1 and rows[0]["items"] == expected
