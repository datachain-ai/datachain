import json

import pytest
import sqlalchemy as sa
from sqlalchemy.exc import CompileError

import datachain as dc
from datachain import func
from datachain.hash_utils import hash_column_elements, serialize_column_element
from datachain.lib.utils import DataChainParamsError
from datachain.query.dataset import SQLMutate, SQLOrderBy
from datachain.sql.functions.json import json_extract, parse_path
from tests.utils import clickhouse_dialect


def test_paths(test_session):
    cases = [
        ("$.a.b", "nested"),
        ("a.b", "nested"),
        ('$.items[0]."my-key"', "first"),
        ("items[1][0]", "second"),
        ('$."a.b"', "quoted"),
        ("items[2]", None),
        ("$[0]", None),
        ("a[0]", None),
    ]
    doc = '{"a":{"b":"nested"},"items":[{"my-key":"first"},["second"]],"a.b":"quoted"}'
    chain = dc.read_values(doc=[doc], session=test_session).mutate(
        **{f"c{i}": func.json.extract(dc.C("doc"), p) for i, (p, _) in enumerate(cases)}
    )
    assert chain.to_list(*(f"c{i}" for i in range(len(cases)))) == [
        tuple(e for _, e in cases)
    ]


@pytest.mark.parametrize(
    "rt,values",
    [
        (str, ["", "N/A", None, None, None, None, None, None, None]),
        (int, [None, None, 0, 5, None, None, None, None, None]),
        (float, [None, None, 0.0, 5.0, 2.5, None, None, None, None]),
        (bool, [None, None, None, None, None, True, False, None, None]),
    ],
)
def test_types_and_nulls(test_session, rt, values):
    tokens = ['""', '"N/A"', "0", "5", "2.5", "true", "false", "{}", "[]"]
    docs: list[str | None] = [f'{{"v":{t}}}' for t in tokens] + [
        "{}",
        '{"v":null}',
        "",
        '{"v":5',
        None,
    ]
    actual = (
        dc.read_values(pos=list(range(len(docs))), doc=docs, session=test_session)
        .mutate(v=func.json_extract("doc", "v", result_type=rt))
        .order_by("pos")
        .to_values("v")
    )
    assert actual == [*values, None, None, None, None, None]
    assert all(type(v) is rt for v in actual if v is not None)


@pytest.mark.parametrize(
    "rt,values",
    [
        (str, ["", "hi", None, None, None, None, None, None, None, None]),
        (int, [None, None, 0, -5, None, None, None, None, None, None]),
        (float, [None, None, 0.0, -5.0, 2.5, None, None, None, None, None]),
        (bool, [None, None, None, None, None, True, False, None, None, None]),
    ],
)
def test_root_path_and_scalar_documents(test_session, rt, values):
    docs: list[str | None] = [
        '""',
        '"hi"',
        "0",
        "-5",
        "2.5",
        "true",
        "false",
        "null",
        "{}",
        "[]",
        "",
        "bad",
        None,
    ]
    actual = (
        dc.read_values(pos=list(range(len(docs))), doc=docs, session=test_session)
        .mutate(v=func.json_extract("doc", "$", result_type=rt))
        .order_by("pos")
        .to_values("v")
    )
    assert actual == [*values, None, None, None]
    assert all(type(v) is rt for v in actual if v is not None)


def test_object_vs_array_special_keys_and_escapes(test_session):
    doc = (
        '{"1":"one","0":"zero","it\'s":"sq","100%":"pct","":"empty",'
        '"a.b[0]":"dots","名":"值","arr":[{"2":"two"},["ok"]],'
        '"esc":"line1\\nline2\\t\\"q\\"\\\\slash\\u4e2d"}'
    )
    cases = [
        ("$[0]", None),
        ("$[1]", None),
        ('$."0"', "zero"),
        ('$."1"', "one"),
        ('$."it\'s"', "sq"),
        ('$."100%"', "pct"),
        ('$.""', "empty"),
        ('$."a.b[0]"', "dots"),
        ('$."名"', "值"),
        ("$.arr[0][0]", None),
        ("$.arr[0][2]", None),
        ('$.arr[0]."2"', "two"),
        ("$.arr[1][0]", "ok"),
        ('$.arr."0"', None),
        ('$."名"[0]', None),
        (f"$[{2**64}]", None),
        ("esc", 'line1\nline2\t"q"\\slash中'),
    ]
    chain = (
        dc.read_values(id=[1], doc=[doc], session=test_session)
        .filter(dc.C("id") > 0)
        .mutate(
            null_lit=func.json_extract(func.literal(None), "a", result_type=int),
            **{f"c{i}": func.json_extract("doc", p) for i, (p, _) in enumerate(cases)},
        )
    )
    assert chain.to_list("null_lit", *(f"c{i}" for i in range(len(cases)))) == [
        (None, *(e for _, e in cases))
    ]


def test_invalid_paths_and_result_type():
    for path in (
        "",
        ".",
        "a.",
        "$foo",
        "$..a",
        "$.*",
        'a."b',
        "a[]",
        "a[-1]",
        "a[1:2]",
        "a[0]x",
    ):
        with pytest.raises(ValueError, match="Invalid JSON path"):
            func.json_extract("doc", path)
    with pytest.raises(ValueError, match="result_type"):
        func.json_extract("doc", "v", result_type=dict)


@pytest.mark.parametrize("nested", [False, True])
def test_filter_mutate_group_by(test_session, nested):
    docs = ['{"v":20}', '{"v":20}', '{"v":"100"}', '{"v":2}', "bad"]
    chain = dc.read_values(
        doc=[json.dumps({"inner": d}) for d in docs] if nested else docs,
        session=test_session,
    )
    v = func.json_extract(
        func.json_extract("doc", "inner") if nested else "doc", "v", result_type=int
    )
    assert chain.filter(v > 10).mutate(v=v).to_values("v") == [20, 20]
    assert set(
        chain.group_by(partition_by=v.label("v"), n=func.count()).to_list("v", "n")
    ) == {(2, 1), (20, 2), (None, 2)}


def test_large_integers(test_session):
    numbers = [
        2**63 - 1,
        2**63,
        12345678901234567890,
        2**64 - 1,
        -(2**63),
        -(2**63) - 1,
    ]
    res = (
        dc.read_values(
            pos=list(range(len(numbers))),
            doc=[f'{{"id":{n}}}' for n in numbers],
            session=test_session,
        )
        .mutate(
            i=func.json_extract("doc", "id", result_type=int),
            s=func.json_extract("doc", "id"),
        )
        .order_by("pos")
    )
    rows = res.to_list("i", "s")
    assert [i for i, _ in rows] == [
        n if -(2**63) <= n < 2**63 else None for n in numbers
    ]
    is_ch = test_session.catalog.warehouse.db.dialect.name == "clickhouse"
    for n, (_, s) in zip(numbers, rows, strict=True):
        if is_ch and not (-(2**63) <= n < 2**64):
            # ClickHouse 26.10's SimdJSONParser promotes >64-bit JSON integers
            # to String before JSONType/JSONExtract* see them.
            assert s in (None, str(n))
        else:
            assert s is None


def test_duckdb_nested_extract_evaluates_input_once():
    from datachain.data_storage.duckdb import DuckDBDatabaseEngine

    calls = []

    def counted(doc: str) -> str:
        calls.append(doc)
        return doc

    db = DuckDBDatabaseEngine(in_memory=True)
    try:
        db._ensure_open()
        db.conn.create_function("counted", counted, ["VARCHAR"], "VARCHAR")
        docs = [
            json.dumps({"a": json.dumps({"b": 1})}),
            json.dumps({"a": json.dumps({"b": 2})}),
        ]
        rows = sa.union_all(
            *(sa.select(sa.literal(d).label("doc")) for d in docs)
        ).subquery()
        q = sa.select(
            json_extract(
                json_extract(sa.func.counted(rows.c.doc), parse_path("a"), str),
                parse_path("b"),
                int,
            )
        ).select_from(rows)
        assert str(q.compile(dialect=db.dialect)).count("counted(") == 1
        assert list(db.execute(q)) == [(1,), (2,)] and calls == docs
    finally:
        db.close_root()


def test_star_import_preserves_stdlib_json():
    ns = {"json": json}
    exec("from datachain.func import *", ns)  # noqa: S102
    assert ns["json"] is json and ns["json_extract"] is func.json.extract


def test_json_extract_over_window_and_embedded_nullability(test_session):
    w, we = (
        func.window(partition_by="g", order_by="ts"),
        func.window(partition_by="g", order_by="ts", rows=(-2, -1)),
    )
    ch = dc.read_values(
        g=["a", "a", "a"],
        ts=[1, 2, 3],
        ir=[10, 20, 30],
        doc=['{"x": 100}', '{"x": 200}', '{"y": 1}'],
        session=test_session,
    ).mutate(
        lx=func.json_extract(func.lag("doc", 1).over(w), "x", result_type=int),
        fx=func.json_extract(func.first("doc").over(we), "x", result_type=int),
        ls=func.least(func.json_extract("doc", "x", result_type=int) + dc.C("ir"), 999),
        gs=func.greatest(
            func.json_extract("doc", "x", result_type=int) + dc.C("ir"), 0
        ),
    )
    assert all(ch.schema[c] == int | None for c in ("lx", "fx", "ls", "gs"))
    assert ch.order_by("ts").to_list("ts", "lx", "fx", "ls", "gs") == [
        (1, None, None, 110, 110),
        (2, 100, 100, 220, 220),
        (3, 200, 100, None, None),
    ]


def test_json_extract_duckdb_aggregate_and_zero_arg_volatile(test_session):
    from datachain.data_storage.duckdb import DuckDBDatabaseEngine

    calls = 0

    def _next_doc() -> str:
        nonlocal calls
        calls += 1
        return f'{{"n": {calls}}}'

    db = DuckDBDatabaseEngine(in_memory=True)
    try:
        db._ensure_open()
        db.conn.create_function(
            "zero_arg_doc", _next_doc, [], "VARCHAR", side_effects=True
        )

        docs = ['{"a": 1}', '{"a": 2}']
        rows = sa.union_all(
            *(sa.select(sa.literal(d).label("doc")) for d in docs)
        ).subquery()

        agg_q = sa.select(
            json_extract(
                sa.func.last(rows.c.doc),
                parse_path("a"),
                int,
            )
        ).select_from(rows)
        assert list(db.execute(agg_q)) == [(2,)]

        vol_q = sa.select(
            json_extract(
                sa.func.zero_arg_doc(),
                parse_path("n"),
                int,
            )
        ).select_from(rows)
        assert list(db.execute(vol_q)) == [(1,), (2,)] and calls == 2

        # Non-standard JSON constants (NaN/Infinity), huge int-to-float overflow,
        # unpaired UTF-16 surrogates, and duplicate keys (first key wins).
        edge_docs = [
            '{"x": NaN}',
            '{"x": Infinity}',
            f'{{"x": {"9" * 400}}}',
        ]
        edge_rows = sa.union_all(
            *(sa.select(sa.literal(d).label("doc")) for d in edge_docs)
        ).subquery()
        edge_q = sa.select(
            json_extract(edge_rows.c.doc, parse_path("x"), float)
        ).select_from(edge_rows)
        assert list(db.execute(edge_q)) == [(None,), (None,), (None,)]

        surr_rows = sa.union_all(
            sa.select(sa.literal('{"s": "\\ud800"}').label("doc")),
            sa.select(sa.literal('{"s": "ok", "s": "second"}').label("doc")),
            sa.select(sa.literal(f'{{"big": {"9" * 4301}, "s": "yes"}}').label("doc")),
        ).subquery()
        surr_q = sa.select(
            json_extract(surr_rows.c.doc, parse_path("s"), str)
        ).select_from(surr_rows)
        assert list(db.execute(surr_q)) == [(None,), ("ok",), ("yes",)]
    finally:
        db.close_root()

    for bad_col, vals in (("n", [1, 2]), ("xs", [[1], [2]])):
        with pytest.raises(DataChainParamsError, match="requires a JSON string"):
            dc.read_values(**{bad_col: vals}, session=test_session).mutate(
                x=func.json_extract(bad_col, "a")
            )


def test_json_extract_over_aggregates_in_group_by(test_session):
    ds = dc.read_values(
        g=["g1", "g1", "g2", "g2", "g2"],
        doc=['{"a":10}', '{"a":20}', '{"a":30}', '{"a":40}', '{"a":50}'],
        s=[1, 2, 1, 2, 3],
        session=test_session,
    ).group_by(
        mx=func.json_extract(func.max("doc"), "a", result_type=int),
        av=func.json_extract(func.any_value("doc"), "a", result_type=int),
        am=func.json_extract(func.arg_max("doc", "s"), "a", result_type=int),
        ck=func.json_extract(
            func.ifelse(func.count() > 2, '{"k":1}', '{"k":2}'), "k", result_type=int
        ),
        partition_by="g",
    )
    rows = {r["g"]: r for r in ds.to_records()}
    assert (
        rows["g1"]["mx"] == 20
        and rows["g1"]["av"] in (10, 20)
        and rows["g1"]["am"] == 20
        and rows["g1"]["ck"] == 2
    )
    assert (
        rows["g2"]["mx"] == 50
        and rows["g2"]["av"] in (30, 40, 50)
        and rows["g2"]["am"] == 50
        and rows["g2"]["ck"] == 1
    )


def test_lag_isnone_nested_and_save(test_session):
    w = func.window(partition_by="g", order_by="pos")
    saved = (
        dc.read_values(
            pos=[1, 2, 3],
            g=["a", "a", "a"],
            doc=[
                '{"s":"hi","x":10,"f":2.5,"b":true,"n":{"m":{"k":7}}}',
                "bad",
                '{"s":null,"x":"30","f":false,"b":1,"n":{"m":{}}}',
            ],
            session=test_session,
        )
        .mutate(
            s=func.json_extract("doc", "s", result_type=str),
            x=func.json_extract("doc", "x", result_type=int),
            f=func.json_extract("doc", "f", result_type=float),
            b=func.json_extract("doc", "b", result_type=bool),
            k=func.json_extract("doc", "$.n.m.k", result_type=int),
            isn=func.isnone(func.json_extract("doc", "x", result_type=int)),
            px=func.lag(func.json_extract("doc", "x", result_type=int), 1).over(w),
        )
        .order_by("pos")
        .save("test_json_extract_save")
    )
    assert (
        saved.schema["s"],
        saved.schema["x"],
        saved.schema["f"],
        saved.schema["b"],
    ) == (str | None, int | None, float | None, bool | None)
    assert saved.order_by("pos").to_list(
        "pos", "s", "x", "f", "b", "k", "isn", "px"
    ) == [
        (1, "hi", 10, 2.5, True, 7, False, None),
        (2, None, None, None, None, None, True, 10),
        (3, None, None, None, None, None, True, None),
    ]


def test_clickhouse_sql_compilation():
    d = clickhouse_dialect()

    def ch(expr):
        return str(
            sa.select(expr).compile(dialect=d, compile_kwargs={"literal_binds": True})
        )

    si = ch(
        json_extract(
            sa.column("doc").label("lbl"), parse_path("items[0].count"), int
        ).label("out")
    )
    assert (
        "arrayMap(_dc_json ->" in si
        and "JSONType(_dc_json, 'items') = 'Array'" in si
        and "AS lbl" not in si
    )
    assert (
        "JSONType(_dc_json, 'items', 1, 'count') = 'Int64'" in si
        and "JSONExtractInt(_dc_json, 'items', 1, 'count')" in si
    )
    assert "CAST(NULL AS Nullable(Int64))" in si
    ss = ch(json_extract(sa.column("doc"), parse_path("$"), str))
    assert (
        "JSONType(_dc_json) = 'String'" in ss
        and "JSONExtractString(_dc_json)" in ss
        and "CAST(NULL AS Nullable(String))" in ss
        and "JSONExtractRaw" not in ss
    )
    sf = ch(json_extract(sa.column("doc"), parse_path("v"), float))
    assert (
        "IN ('Int64', 'UInt64', 'Double')" in sf
        and "JSONExtractFloat(_dc_json, 'v')" in sf
    )
    sb = ch(json_extract(sa.column("doc"), parse_path("v"), bool))
    assert (
        "JSONType(_dc_json, 'v') = 'Bool'" in sb
        and "CAST(JSONExtractBool(_dc_json, 'v') AS Bool)" in sb
        and "CAST(NULL AS Nullable(Bool))" in sb
    )
    assert str(
        json_extract(
            sa.func.max(sa.column("doc")), parse_path(f"$[{2**63}]"), int
        ).compile(dialect=d)
    ) == (
        "arrayMap(_dc_json -> CAST(NULL AS Nullable(Int64)), [ifNull(max(doc), '')])[1]"
    )
    with pytest.raises(CompileError, match="Unsupported json_extract result_type"):
        sa.select(json_extract(sa.column("doc"), parse_path("v"), dict)).compile(
            dialect=d
        )


def test_json_extract_hashing_includes_result_type(test_session):
    types = (str, int, float, bool)
    raw_col = sa.column("doc")
    path = parse_path("$.x")

    serialized = [
        serialize_column_element(json_extract(raw_col, path, rt)) for rt in types
    ]
    assert [item["result_type"] for item in serialized] == [rt.__name__ for rt in types]
    assert len({json.dumps(item, sort_keys=True) for item in serialized}) == len(types)
    assert len(
        {hash_column_elements([json_extract(raw_col, path, rt)]) for rt in types}
    ) == len(types)
    assert len(
        {SQLOrderBy((json_extract(raw_col, path, rt),)).hash() for rt in types}
    ) == len(types)
    assert len(
        {
            SQLMutate(
                (json_extract(raw_col, path, rt).label("x"),), new_schema=None
            ).hash()
            for rt in types
        }
    ) == len(types)

    chain = dc.read_values(doc=['{"x": 1}'], session=test_session)
    assert len(
        {
            chain.mutate(
                x=func.json_extract("doc", "$.x", result_type=rt)
            )._query.hash()
            for rt in types
        }
    ) == len(types)
    assert len(
        {
            chain.mutate(
                x=func.isnone(func.json_extract("doc", "$.x", result_type=rt))
            )._query.hash()
            for rt in types
        }
    ) == len(types)
    assert len(
        {
            chain.order_by(
                func.json_extract("doc", "$.x", result_type=rt)
            )._query.hash()
            for rt in types
        }
    ) == len(types)
    assert len(
        {
            chain.order_by(json_extract(dc.C("doc"), path, rt))._query.hash()
            for rt in types
        }
    ) == len(types)
