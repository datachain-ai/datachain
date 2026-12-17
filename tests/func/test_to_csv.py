import csv
import uuid
from pathlib import Path

import pytest
from pydantic import BaseModel

import datachain as dc
from datachain.lib.file import File


class MyFr(BaseModel):
    nnn: str
    count: int


class MyNested(BaseModel):
    label: str
    fr: MyFr


features = sorted(
    [MyFr(nnn="n1", count=3), MyFr(nnn="n2", count=5), MyFr(nnn="n1", count=1)],
    key=lambda f: (f.nnn, f.count),
)

features_nested = [
    MyNested(fr=fr, label=f"label_{num}") for num, fr in enumerate(features)
]


@pytest.mark.parametrize("sep", [",", "\t"])
def test_to_csv_features(tmp_dir, test_session, sep):
    dc_to = dc.read_values(f1=features, num=range(len(features)), session=test_session)
    path = tmp_dir / "test.csv"
    stored = dc_to.order_by("f1.nnn", "f1.count").to_csv(path, sep)
    assert isinstance(stored, File)
    with open(path, newline="") as f:
        rows = list(csv.reader(f, delimiter=sep))
    assert rows == [
        ["f1.nnn", "f1.count", "num"],
        ["n1", "1", "0"],
        ["n1", "3", "1"],
        ["n2", "5", "2"],
    ]


def test_to_csv_features_nested(tmp_dir, test_session):
    dc_to = dc.read_values(sign1=features_nested, session=test_session)
    path = tmp_dir / "test.csv"
    dc_to.order_by("sign1.fr.nnn", "sign1.fr.count").to_csv(path)
    with open(path) as f:
        lines = f.read().split("\n")
    assert lines == [
        '"sign1.label","sign1.fr.nnn","sign1.fr.count"',
        '"label_0","n1",1',
        '"label_1","n1",3',
        '"label_2","n2",5',
        "",
    ]


def test_to_csv_returns_file(tmp_dir, test_session):
    import os

    chain = dc.read_values(value=[1, 2], session=test_session)
    dest = tmp_dir / "values.csv"

    stored = chain.order_by("value").to_csv(dest)

    assert isinstance(stored, File)
    assert stored.source.startswith("file://")
    assert stored.path == dest.name
    assert stored.size == dest.stat().st_size

    with open(dest, newline="") as f:
        rows = list(csv.reader(f))

    assert rows[0] == ["value"]
    assert rows[1:] == [["1"], ["2"]]

    target = tmp_dir / "reports" / "current.csv"
    target.parent.mkdir()
    target.write_text("value\n0\n")
    rel_target = Path("reports/current.csv")
    latest = tmp_dir / "latest.csv"
    latest.symlink_to(rel_target)

    linked = chain.order_by("value").to_csv(latest)
    assert latest.is_symlink() and Path(os.readlink(latest)) == rel_target
    assert (linked.source, linked.path, linked.size) == (
        tmp_dir.as_uri(),
        "latest.csv",
        target.stat().st_size,
    )
    assert target.read_text() == latest.read_text() == dest.read_text()
    if os.name != "nt":
        priv = tmp_dir / "private.csv"
        priv.write_text("value\n0\n")
        os.chmod(priv, 0o600)
        old_umask = os.umask(0o022)
        try:
            chain.order_by("value").to_csv(priv)
        finally:
            os.umask(old_umask)
        assert (priv.stat().st_mode & 0o777) == 0o600


def test_to_csv_relative_path(tmp_dir, test_session, monkeypatch):
    monkeypatch.chdir(tmp_dir)

    chain = dc.read_values(value=[3, 4], session=test_session)
    dest = Path("rel.csv")

    stored = chain.to_csv(dest)

    assert stored.source == tmp_dir.as_uri()
    assert stored.path == dest.name

    output_path = tmp_dir / dest
    assert output_path.exists()
    assert stored.size == output_path.stat().st_size

    with open(output_path, newline="") as f:
        rows = list(csv.reader(f))

    assert rows[0] == ["value"]
    assert sorted(rows[1:]) == [["3"], ["4"]]


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [True], indirect=True)
def test_to_csv_returns_file_with_version(cloud_test_catalog_upload, cloud_type):
    ctc = cloud_test_catalog_upload

    chain = dc.read_values(value=[5, 6], session=ctc.session)
    dest = f"{ctc.src_uri}/to-csv-{uuid.uuid4().hex}.csv"

    stored = chain.order_by("value").to_csv(dest)

    assert isinstance(stored, File)
    assert stored.version
    assert stored.source == ctc.src_uri
    assert stored.path.endswith(".csv")

    parsed = list(csv.reader(stored.read_text().splitlines()))
    assert parsed[0] == ["value"]
    assert parsed[1:] == [["5"], ["6"]]


class MyBlob(BaseModel):
    nnn: str
    raw: bytes | int


def test_to_csv_nested_and_bytes(tmp_dir, test_session):
    from datetime import UTC, datetime

    t0, t1 = datetime(2023, 1, 1, tzinfo=UTC), datetime(2023, 1, 2, tzinfo=UTC)
    s0, s1 = "2023-01-01 00:00:00.000000Z", "2023-01-02 00:00:00.000000Z"
    cols = {
        "idx": (int, [0, 1]),
        "ts": (datetime, [t0, t1]),
        "d": (dict[str, int], [{"a": 1}, {"a": 2, "b": 3}]),
        "dt_d": (dict[datetime, int], [{t0: 1}, {t1: 2}]),
        "ld": (list[dict[str, int]], [[{"x": 10}], [{"x": 20, "y": 30}]]),
        "items": (
            list[MyBlob],
            [[MyBlob(nnn="n0", raw=b"YWJj")], [MyBlob(nnn="n1", raw=b"abc")]],
        ),
        "fl": (list[float], [[1.25, -2.5], []]),
        "digits_b": (bytes, [b"\xd7m\xf8", b"\xd7m\xf8"]),
        "b": (bytes, [b"5B\xcb", b"\xff\x00\xfe"]),
        "u": (MyFr | int | None, [MyFr(nnn="u0", count=7), None]),
        "opt_s": (str | None, ["", None]),
        "opt_b": (bytes | None, [b"", None]),
    }
    rows = {k: vals for k, (_, vals) in cols.items()}
    out = {k: ann for k, (ann, _) in cols.items()}
    dest = tmp_dir / "round_trip.csv"
    chain = dc.read_values(**rows, output=out, session=test_session).save("rt_src")
    chain.order_by("idx").to_csv(dest)

    with open(dest, newline="") as f:
        raw = list(csv.reader(f))
    u_cols = ["u.MyFr.nnn", "u.MyFr.count", "u.int"]
    exp_hdr = [*list(rows)[:9], *u_cols, "opt_s", "opt_b"]
    assert raw[0] == exp_hdr
    r1_head = ["0", s0, '{"a":1}', '{"2023-01-01T00:00:00Z":1}', '[{"x":10}]']
    r1_mid = ['[{"nnn":"n0","raw":"WVdKag=="}]', "[1.25,-2.5]", "1234", "NULL"]
    assert raw[1] == [*r1_head, *r1_mid, "u0", "7", "", "", ""]
    assert raw[2][:3] == ["1", s1, '{"a":2,"b":3}']
    assert raw[2][5:] == [
        '[{"nnn":"n1","raw":"YWJj"}]',
        "[]",
        "1234",
        "/wD+",
        "",
        "",
        "",
        "",
        "",
    ]
    raw_lines = dest.read_text().splitlines()
    assert raw_lines[1].endswith(',"",""')
    assert raw_lines[2].endswith(",,")

    dest_sys = tmp_dir / "sys.csv"
    chain.settings(sys=True).order_by("idx").to_csv(dest_sys)
    with open(dest_sys, newline="") as f:
        assert next(csv.reader(f)) == ["sys.id", "sys.rand", *exp_hdr]


def test_to_csv_single_column_null_roundtrip(tmp_dir, test_session):
    dest = tmp_dir / "single_null.csv"
    dc.read_values(
        x=[1, None, 2], output={"x": int | None}, session=test_session
    ).to_csv(dest)
    assert dc.read_csv(dest, session=test_session).to_values("x") == [1, 2]
    assert dc.read_csv(
        dest,
        parse_options={"ignore_empty_lines": False},
        settings={"ephemeral": True},
        session=test_session,
    ).to_values("x") == [1, None, 2]


def test_read_csv_multi_column_skips_blank_lines_by_default(tmp_dir, test_session):
    dest = tmp_dir / "blank_lines.csv"
    dest.write_text("a,b\n1,x\n\n2,y\n\n")
    rows = dc.read_csv(dest, session=test_session).order_by("a").to_list("a", "b")
    assert rows == [(1, "x"), (2, "y")]
