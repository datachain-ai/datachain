import asyncio
import http.server
import io
import pickle
import tarfile
import threading
import time
from collections.abc import Iterator
from contextlib import closing
from datetime import UTC, datetime

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from cloudpickle import dumps, loads
from fsspec.callbacks import DEFAULT_CALLBACK, TqdmCallback
from pydantic import BaseModel

import datachain as dc
from datachain import Generator, Mapper
from datachain.lib.data_model import DataModel
from datachain.lib.file import ArrowRow, File
from datachain.lib.settings import AUTO_PREFETCH, AUTO_PREFETCH_BYTES, DEFAULT_PREFETCH
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.tar import build_tar_member
from datachain.lib.udf import (
    PREFETCH_FILE_WORKERS,
    JsonSerializationError,
    UDFBase,
    UdfError,
    UdfRunError,
    _prefetch_input,
    _prefetch_inputs,
)
from datachain.lib.utils import DataChainError
from datachain.query import dataset

from .test_udf_signature import get_sign


def test_udf_error():
    orig_err = UdfError("test error")
    for err in (orig_err, loads(dumps(orig_err))):
        assert err.message == "test error"
        assert str(err) == "UdfError: test error"


def test_json_serialization_error_pickle():
    err = JsonSerializationError("bad value", "col_a", repr([1, 2]))
    restored = pickle.loads(pickle.dumps(err))  # noqa: S301
    assert str(restored) == str(err)
    assert restored.column_name == "col_a"
    assert restored.value_repr == repr([1, 2])


def test_json_serialization_error_pickle_unpicklable_value():
    val = object()
    err = JsonSerializationError("bad value", "col_b", repr(val))
    restored = pickle.loads(pickle.dumps(err))  # noqa: S301
    assert str(restored) == str(err)
    assert restored.column_name == "col_b"
    assert "object" in restored.value_repr


@pytest.mark.parametrize(
    "error,stacktrace,udf_name,expected_str,expected_type",
    [
        (
            "test error",
            None,
            None,
            "UdfRunError: test error",
            str,
        ),
        (
            "test error",
            "Traceback (most recent call last): ...",
            None,
            "UdfRunError: test error",
            str,
        ),
        (
            "test error",
            None,
            "MyUDF",
            "UdfRunError: test error",
            str,
        ),
        (
            "test error",
            "Traceback (most recent call last): ...",
            "MyUDF",
            "UdfRunError: test error",
            str,
        ),
        (
            ValueError("invalid value"),
            "Traceback (most recent call last): ...",
            "MyUDF",
            "ValueError: invalid value",
            ValueError,
        ),
        (
            UdfRunError("invalid value"),
            "Traceback (most recent call last): ...",
            "MyUDF",
            "UdfRunError: invalid value",
            UdfRunError,
        ),
        (
            UdfRunError(UdfRunError("invalid value")),
            "Traceback (most recent call last): ...",
            "MyUDF",
            "UdfRunError: invalid value",
            UdfRunError,
        ),
    ],
)
def test_udf_run_error(error, stacktrace, udf_name, expected_str, expected_type):
    orig_err = UdfRunError(error, stacktrace=stacktrace, udf_name=udf_name)
    for err in (orig_err, loads(dumps(orig_err))):
        assert isinstance(err.error, expected_type)
        assert err.stacktrace == stacktrace
        assert err.udf_name == udf_name
        assert str(err) == expected_str


def test_udf_verbose_name_class():
    class MyMapper(Mapper):
        def process(self, key: str) -> int:
            return len(key)

    sign = get_sign(MyMapper, output="res")
    udf = UDFBase._create(sign, sign.output_schema)
    assert udf.verbose_name == "MyMapper"


def test_udf_verbose_name_func():
    def process(key: str) -> int:
        return len(key)

    sign = get_sign(process, output="res")
    udf = UDFBase._create(sign, sign.output_schema)
    assert udf.verbose_name == "process"


def test_udf_verbose_name_lambda():
    sign = get_sign(lambda key: len(key), output="res")  # noqa: PLW0108
    udf = UDFBase._create(sign, sign.output_schema)
    assert udf.verbose_name == "<lambda>"


def test_udf_verbose_name_unknown():
    sign = get_sign(lambda key: len(key), output="res")  # noqa: PLW0108
    udf = UDFBase._create(sign, sign.output_schema)
    udf._func = None
    assert udf.verbose_name == "<unknown>"


def test_udf_verbose_name_multi_signal_mapper(test_session):
    chain = dc.read_values(name=["foo.txt"], session=test_session).map(
        stem=lambda name: name.rsplit(".", 1)[0],
        ext=lambda name: name.rsplit(".", 1)[1],
    )
    udf = chain._query.steps[-1].udf.inner
    assert udf.verbose_name == "stem, ext"


def test_udf_does_not_traverse_setup_value():
    value = {}
    value["self"] = value
    udf = UDFBase()
    udf.params = SignalSchema({"config": str}, setup={"config": lambda: value})

    assert udf._input_reader([], object(), False, DEFAULT_CALLBACK, include_id=False)(
        ()
    ) == [value]


def test_udf_sets_stream_on_setup_file():
    file = File(path="reference.txt")
    udf = UDFBase()
    udf.params = SignalSchema({"ref": str}, setup={"ref": lambda: file})
    catalog = object()

    udf._input_reader([], catalog, False, DEFAULT_CALLBACK, include_id=False)(())

    assert file._catalog is catalog


def test_udf_sets_stream_in_setup_model_collection():
    class Bundle(BaseModel):
        files: list[File]

    file = File(path="reference.txt")
    udf = UDFBase()
    udf.params = SignalSchema({"ref": str}, setup={"ref": lambda: Bundle(files=[file])})
    catalog = object()

    udf._input_reader([], catalog, False, DEFAULT_CALLBACK, include_id=False)(())

    assert file._catalog is catalog


def test_udf_does_not_traverse_bare_setup_collection():
    files = [File(path="reference.txt")]
    udf = UDFBase()
    udf.params = SignalSchema({"ref": str}, setup={"ref": lambda: files})

    udf._input_reader([], object(), False, DEFAULT_CALLBACK, include_id=False)(())

    assert files[0]._catalog is None


def test_udf_output_type_error_message(monkeypatch, test_session):
    monkeypatch.delenv("DATACHAIN_DISTRIBUTED", raising=False)

    chain = dc.read_values(a=["ok"], session=test_session)

    with pytest.raises(DataChainError) as excinfo:
        list(
            chain.map(
                measurement_ids=lambda a: "2",
                params="a",
                output={"measurement_ids": list[str]},
            ).to_list()
        )

    msg = str(excinfo.value)

    # Example message:
    # UdfError: UDF returned an invalid value for output column 'measurement_ids'.
    # Expected list[str], got '2' (type: str).
    assert "invalid value" in msg
    assert "measurement_ids" in msg
    assert "Expected list[str]" in msg
    assert "got '2'" in msg
    assert "type: str" in msg


def test_udf_output_type_error_message_scalar(monkeypatch, test_session):
    monkeypatch.delenv("DATACHAIN_DISTRIBUTED", raising=False)

    chain = dc.read_values(a=["ok"], session=test_session)

    with pytest.raises(DataChainError) as excinfo:
        list(chain.map(my_int=lambda a: "2", params="a", output=int).to_list())

    msg = str(excinfo.value)

    # Example message:
    # UdfError: UDF returned an invalid value for output column 'my_int'.
    # Expected int, got '2' (type: str).
    assert "invalid value" in msg
    assert "my_int" in msg
    assert "Expected int" in msg
    assert "got '2'" in msg
    assert "type: str" in msg


def test_udf_output_type_error_message_includes_missing_outputs(
    monkeypatch, test_session
):
    monkeypatch.delenv("DATACHAIN_DISTRIBUTED", raising=False)

    chain = dc.read_values(a=["ok"], session=test_session)

    # Output expects two columns, but UDF returns a single scalar.
    with pytest.raises(DataChainError) as excinfo:
        list(
            chain.map(
                lambda a: "2",
                params="a",
                output={"measurement_ids": list[str], "x": int},
            ).to_list()
        )

    msg = str(excinfo.value)

    # Example message:
    # UdfError: UDF returned an invalid value for output column 'measurement_ids'.
    # Expected list[str], got '2' (type: str). Note: UDF call returned 1 value
    # while 2 are expected per output definition.
    assert "measurement_ids" in msg
    assert "Expected list[str]" in msg
    assert "UDF call returned 1 value" in msg
    assert "while 2 are expected per output definition" in msg


def test_udf_output_type_error_message_agg_returning_tuple(monkeypatch, test_session):
    monkeypatch.delenv("DATACHAIN_DISTRIBUTED", raising=False)

    chain = dc.read_values(a=["ok"], session=test_session)

    # This mirrors an aggregation mistake:
    # returning a single tuple value instead of yielding rows.
    def bad_agg(a):
        return ("2",)

    with pytest.raises(DataChainError) as excinfo:
        list(
            chain.agg(
                func=bad_agg,
                params="a",
                output={"measurement_ids": list[str], "x": int},
            ).to_list()
        )

    msg = str(excinfo.value)

    # Example message:
    # UdfError: UDF returned an invalid value for output column 'measurement_ids'.
    # Expected list[str], got '2' (type: str). Note: UDF call returned 1 value
    # while 2 are expected per output definition, agg() UDFs usually use yield
    # and have return type Iterator.
    assert "measurement_ids" in msg
    assert "Expected list[str]" in msg
    assert "got '2'" in msg
    assert "type: str" in msg
    assert "UDF call returned 1 value" in msg
    assert "usually use yield" in msg


def test_udf_extra_return_values_raise(monkeypatch, test_session):
    monkeypatch.delenv("DATACHAIN_DISTRIBUTED", raising=False)

    chain = dc.read_values(a=["ok"], session=test_session)

    # A UDF returning more values than declared outputs is a misalignment, not a
    # silent truncation.
    with pytest.raises((ValueError, DataChainError), match="declared in output"):
        list(
            chain.map(
                lambda a: (1, 2, 3),
                params="a",
                output={"x": int, "y": int},
            ).to_list()
        )


def test_udf_output_type_error_message_json_serialization_failure(
    monkeypatch, test_session
):
    monkeypatch.delenv("DATACHAIN_DISTRIBUTED", raising=False)

    chain = dc.read_values(a=["ok"], session=test_session)

    # Create an object that can't be serialized to JSON
    class NonSerializable:
        pass

    def bad_func(a):
        return {"key": NonSerializable()}

    with pytest.raises(DataChainError) as exc_info:
        list(
            chain.map(
                bad_func,
                params="a",
                output={"data": dict},
            ).to_list()
        )

    msg = str(exc_info.value)

    # Example message:
    # UdfError: UDF returned an invalid value for output column 'data'.
    # Expected JSON-serializable dict.
    # JSON serialization error: Object of type NonSerializable is not JSON serializable
    assert "invalid value" in msg
    assert "data" in msg
    assert "JSON-serializable dict" in msg
    assert "JSON serialization error" in msg
    assert "not JSON serializable" in msg

    # The exception chain still preserves the underlying error
    # UdfError -> JsonSerializationError -> TypeError
    assert exc_info.value.__cause__ is not None
    assert isinstance(exc_info.value.__cause__, JsonSerializationError)
    assert exc_info.value.__cause__.__cause__ is not None
    assert isinstance(exc_info.value.__cause__.__cause__, TypeError)


@pytest.mark.parametrize("bad_path", [".", "..", "dir/../etc"])
def test_map_prefetch_skips_invalid_path_files(
    monkeypatch, test_session, caplog, bad_path
):
    monkeypatch.delenv("DATACHAIN_DISTRIBUTED", raising=False)

    files = [File(source="s3://bucket", path=bad_path) for _ in range(3)]

    def get_path(file: File) -> str:
        return file.path

    with caplog.at_level("WARNING", logger="datachain"):
        result = (
            dc.read_values(file=files, session=test_session)
            .settings(prefetch=2)
            .map(get_path, params="file", output={"p": str})
            .to_list("p")
        )

    assert result == [(bad_path,)] * 3
    assert any("Skipping prefetch" in m for m in caplog.messages)


def test_output_schema_is_built_once_per_run(test_session, mocker):
    spec = mocker.spy(SignalSchema, "to_udf_spec")
    chain = dc.read_values(x=list(range(200)), session=test_session)
    chain.map(y=lambda x: x + 1, output=int).gen(
        z=lambda y: iter([y]), output=int
    ).save("udf_spec")
    assert spec.call_count < 20


def test_an_insert_error_closes_the_udf_outputs(test_session, mocker):
    closed = []

    def numbers(n: int) -> Iterator[int]:
        try:
            yield from range(n)
        finally:
            closed.append(n)

    def failing_insert(self, table, columns, rows, parts=None, ledger=()):
        raise OSError(28, "No space left on device")

    chain = dc.read_values(n=[1000], session=test_session).save("inputs")
    mocker.patch.object(
        type(test_session.catalog.warehouse), "insert_block", failing_insert
    )
    mocker.patch.object(type(test_session.catalog.warehouse), "INSERT_BATCH_SIZE", 10)
    with pytest.raises(OSError, match="No space left") as error:
        chain.gen(x=numbers, output=int).save("numbers")
    # the error's traceback holds the generator: it must be closed already
    assert closed == [1000]
    assert error.value.__traceback__ is not None


UDF_CLASSES = {
    "map": dc.Mapper,
    "batch_map": dc.BatchMapper,
    "gen": dc.Generator,
    "agg": dc.Aggregator,
}


def _apply(chain, verb, **signal_map):
    kwargs = {"batch": 2} if verb == "batch_map" else {}
    return getattr(chain, verb)(output=int, **kwargs, **signal_map)


@pytest.mark.parametrize("verb", list(UDF_CLASSES))
@pytest.mark.parametrize("process_error", [False, True])
def test_teardown_runs_once_and_keeps_process_error(
    test_session, caplog, verb, process_error
):
    calls = []

    class Broken(UDF_CLASSES[verb]):
        def process(self, value):
            if process_error:
                raise ValueError("boom-process")
            return value if verb in ("map", "batch_map") else [1]

        def teardown(self):
            calls.append("teardown")
            raise RuntimeError("boom-teardown")

    chain = dc.read_values(value=[1, 2], session=test_session)
    with pytest.raises(
        ValueError if process_error else RuntimeError,
        match="boom-process" if process_error else "boom-teardown",
    ):
        _apply(chain, verb, result=Broken()).to_values("result")
    assert calls == ["teardown"]
    assert ("Failed to tear down" in caplog.text) == process_error


@pytest.mark.parametrize("verb", list(UDF_CLASSES))
def test_udf_instance_shared_by_chains(test_session, verb):
    process = {
        "map": lambda value: value * 2,
        "batch_map": lambda value: [v * 2 for v in value],
        "gen": lambda value: [value * 2],
        "agg": lambda value: [v * 2 for v in value],
    }[verb]

    class Twice(UDF_CLASSES[verb]):
        def process(self, value):
            return process(value)

    udf = Twice()
    chain = dc.read_values(value=[1, 2, 3], session=test_session)
    first = _apply(chain, verb, first=udf)
    second = _apply(chain, verb, second=udf)
    assert sorted(first.to_values("first")) == [2, 4, 6]
    assert sorted(second.to_values("second")) == [2, 4, 6]
    assert udf.params is None


@pytest.mark.parametrize(
    "output,value,stored",
    [(list[float], [1, 2.5], "[1.0, 2.5]"), (list[list[float]], [[1]], "[[1.0]]")],
)
def test_gen_tuple_rows_convert_list_items_to_the_column_type(
    test_session, output, value, stored
):
    def rows(n: int) -> Iterator[tuple]:
        yield (value,)

    chain = dc.read_values(n=[1], session=test_session).gen(v=rows, output=output)

    assert repr(chain.to_values("v")[0]) == stored


def test_gen_reports_generated_rows_once_per_interval(
    test_session, mocker, monkeypatch
):
    now = 0.0
    monkeypatch.setattr(time, "monotonic", lambda: now)
    callbacks = mocker.spy(dataset, "get_generated_callback")
    updates = mocker.spy(TqdmCallback, "relative_update")

    def rows(n: int) -> Iterator[int]:
        nonlocal now
        for i, seconds in enumerate([0, 0, 1, 1, 1, 2, 2]):
            now = seconds
            yield i

    chain = dc.read_values(n=[1], session=test_session).gen(v=rows, output=int)

    assert chain.count() == 7
    generated = callbacks.spy_return
    reported = [c.args[1] for c in updates.call_args_list if c.args[0] is generated]
    assert (len(reported), sum(reported)) == (4, 7)


MIN_HELD = 2 * DEFAULT_PREFETCH + 1  # rows prefetch=2 can hold


def _write(tmp_path, *sizes):
    files = []
    for i, size in enumerate(sizes):
        (tmp_path / f"f{i}").write_bytes(b"x" * size)
        files.append(File(source=tmp_path.as_uri(), path=f"f{i}", size=size))
    return files


def _shards(tmp_path, raw, names, member="member.bin"):
    """One tar member per shard; the shards are local files."""
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        info = tar.getmember(member)
    members = []
    for name in names:
        (tmp_path / name).write_bytes(raw)
        shard = File(source=tmp_path.as_uri(), path=name, size=len(raw))
        members.append(build_tar_member(shard, info))
    return members


def test_default_prefetch_raises_a_failed_download(test_session, tmp_path):
    files = _write(tmp_path, *[10] * 10)
    (tmp_path / "f3").unlink()
    chain = dc.read_values(file=files, session=test_session).map(
        p=lambda file: file.path, output=str
    )
    with pytest.raises((FileNotFoundError, UdfRunError)):
        chain.to_values("p")


@pytest.mark.parametrize(
    "method,settings,expected",
    [
        ("map", {}, (AUTO_PREFETCH, AUTO_PREFETCH_BYTES, MIN_HELD)),
        ("gen", {}, (AUTO_PREFETCH, AUTO_PREFETCH_BYTES, MIN_HELD)),
        ("map", {"prefetch": True}, (AUTO_PREFETCH, AUTO_PREFETCH_BYTES, MIN_HELD)),
        ("map", {"prefetch": 2}, (2, None, 1)),
        ("map", {"prefetch": 0}, (0, None, 1)),
        ("map", {"prefetch_bytes": 1000}, (AUTO_PREFETCH, 1000, 1)),
        ("map", {"prefetch": 1, "prefetch_bytes": 1000}, (1, 1000, 1)),
        ("gen", {"prefetch": 4, "prefetch_bytes": 1000}, (4, 1000, 1)),
        ("batch_map", {}, (DEFAULT_PREFETCH, None, 1)),
        ("batch_map", {"prefetch_bytes": 1000}, (DEFAULT_PREFETCH, None, 1)),
    ],
)
def test_prefetch_settings(test_session, method, settings, expected):
    files = [File(path="a"), File(path="b")]
    chain = dc.read_values(file=files, session=test_session).settings(**settings)
    if method == "map":
        chain = chain.map(y=lambda file: file.path, output=str)
    elif method == "gen":
        chain = chain.gen(y=lambda file: iter([file.path]), output=str)
    else:
        chain = chain.batch_map(
            y=lambda file: [f.path for f in file], output=str, batch=2
        )
    udf = chain._query.steps[-1].udf.inner
    assert (udf._prefetch, udf._prefetch_bytes, udf._prefetch_min_rows) == expected


def test_default_prefetch_without_files(test_session):
    chain = dc.read_values(x=[1, 2], session=test_session).map(
        y=lambda x: x, output=int
    )
    udf = chain._query.steps[-1].udf.inner
    assert (udf._prefetch, udf._prefetch_bytes) == (DEFAULT_PREFETCH, None)


def _cached(file) -> str:
    if isinstance(file, File):
        return "cached" if file.get_local_path() else "streamed"
    return file or "none"


@pytest.mark.parametrize(
    "file_type,other,expected",
    [
        (File | None, None, ["cached", "none", "cached"]),
        (File | str, "skip", ["cached", "skip", "cached"]),
    ],
)
def test_union_file_parameters_prefetch_only_the_file_arm(
    test_session, tmp_path, file_type, other, expected
):
    a, b = _write(tmp_path, 10, 20)
    chain = dc.read_values(
        file=[a, other, b], output={"file": file_type}, session=test_session
    ).map(y=_cached, params="file", output=str)
    assert chain.order_by("sys.id").to_values("y") == expected


def test_nested_data_model_file_parameters_do_not_enable_auto_prefetch(test_session):
    class Holder(DataModel):
        item: File

    holder = Holder(item=File(source="s3://bucket", path="a", size=10))
    chain = dc.read_values(holder=[holder], session=test_session)
    mapped = chain.map(y=lambda holder: holder.item.path, params="holder", output=str)
    udf = mapped._query.steps[-1].udf.inner
    assert (udf._prefetch, udf._prefetch_bytes, udf._effective_prefetch) == (
        DEFAULT_PREFETCH,
        None,
        0,
    )
    assert mapped.to_values("y") == ["a"]


def test_explicit_prefetch_fetches_a_setup_file(test_session, tmp_path):
    (ref,) = _write(tmp_path, 10)

    def ref_cached(ref: File) -> str:
        return _cached(ref)

    res = (
        dc.read_values(x=[1, 2], session=test_session)
        .setup(ref=lambda: ref)
        .settings(prefetch=2)
        .map(y=ref_cached, output=str)
        .to_values("y")
    )
    assert res == ["cached", "cached"]


def test_a_prefetched_file_reads_its_cached_copy(test_session, tmp_path):
    path = tmp_path / "t.parquet"
    pq.write_table(pa.table({"a": [1, 2]}), path)
    file = File(source=tmp_path.as_uri(), path="t.parquet", size=path.stat().st_size)

    def read(file: File) -> int:
        path.unlink()  # only the cached copy is left
        return ArrowRow(file=file, index=1, kwargs={}).read()["a"]

    res = (
        dc.read_values(file=[file], session=test_session)
        .settings(prefetch=2)
        .map(a=read, output=int)
        .to_values("a")
    )
    assert res == [2]


@pytest.mark.parametrize(
    "sizes,settings,ahead,listed",
    [
        # prefetch=1 holds 2*1+1 = 3 rows, though the bytes fit more
        ([200] * 6, {"prefetch": 1, "prefetch_bytes": 1000}, 3, True),
        # 1000 bytes hold three files of 300
        ([300] * 6, {"prefetch": 4, "prefetch_bytes": 1000}, 3, True),
        # a file over the budget still downloads, one at a time
        ([2000] * 6, {"prefetch": 4, "prefetch_bytes": 1000}, 1, True),
        # an unsized file counts as over the budget
        ([-1] * 6, {"prefetch": 4, "prefetch_bytes": 1000}, 1, True),
        # so does a size of 0 that was never listed
        ([0] * 6, {"prefetch": 4, "prefetch_bytes": 1000}, 1, False),
        # a listed empty file costs nothing; only the row count stops it
        ([0] * 6, {"prefetch": 1, "prefetch_bytes": 1000}, 3, True),
    ],
)
def test_prefetch_read_ahead_stops_at_the_budget(
    test_session, tmp_path, sizes, settings, ahead, listed
):
    files = _write(tmp_path, *(max(s, 50) for s in sizes))
    for file, size in zip(files, sizes, strict=True):
        file.size = size
        if listed:
            file.last_modified = datetime(2024, 1, 1, tzinfo=UTC)
    cache = test_session.catalog.cache
    counted: list[File] = []

    def held(file: File) -> int:
        # rows arrive in download order: count on the first, before any give-back
        if counted:
            return 0
        counted.append(file)
        deadline = time.monotonic() + 5
        while sum(map(cache.contains, files)) < ahead and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.1)  # time to overshoot, were the budget broken
        return sum(map(cache.contains, files))

    res = (
        dc.read_values(file=files, session=test_session)
        .settings(cache=True, **settings)
        .map(n=held, output=int)
        .to_values("n")
    )
    assert max(res) == ahead


@pytest.mark.parametrize(
    "method,settings",
    [
        ("map", {}),
        ("map", {"prefetch": 1}),
        ("map", {"prefetch": 2, "prefetch_bytes": 10000}),
        ("batch_map", {}),
    ],
)
def test_parent_file_downloads_once_per_run(
    test_session, tmp_path, small_tar_member_data, method, settings
):
    data, raw = small_tar_member_data
    # each shard comes back after the read-ahead has left it
    members = _shards(tmp_path, raw, ["a.tar", "b.tar", "c.tar", "d.tar"]) * 3

    def read(file: File) -> bytes:
        content = file.read()
        # a second download of this shard would fail
        (tmp_path / file.path.split("/")[0]).unlink(missing_ok=True)
        return content

    chain = dc.read_values(file=members, session=test_session).settings(**settings)
    if method == "map":
        chain = chain.map(data=read, output=bytes)
    else:
        chain = chain.batch_map(
            data=lambda file: [read(f) for f in file], output=bytes, batch=2
        )
    assert chain.to_values("data") == [data] * len(members)


def test_prefetch_skips_parent_files_over_max_size(
    test_session, tmp_path, small_tar_member_data
):
    _, raw = small_tar_member_data
    members = _shards(tmp_path, raw, ["shard.tar"], member="prefix.bin")

    class SmallOnlyGen(Generator):
        prefetch_max_size = 100

        def process(self, file: File) -> Iterator[int]:
            yield file.size

    res = (
        dc.read_values(file=members, session=test_session)
        .settings(cache=True)
        .gen(sz=SmallOnlyGen(), output=int)
        .to_values("sz")
    )
    assert res == [6]
    shard = File(source=tmp_path.as_uri(), path="shard.tar", size=len(raw))
    assert not test_session.catalog.cache.contains(shard)


def test_parent_file_read_as_a_file_stays_for_its_virtual_files(
    test_session, tmp_path, small_tar_member_data
):
    data, raw = small_tar_member_data
    member = _shards(tmp_path, raw, ["shard.tar"])[0]
    shard = File(source=tmp_path.as_uri(), path="shard.tar", size=len(raw))
    # the last member comes after the shard, read as a file, left the read-ahead
    others = _write(tmp_path, 1, 1, 1, 1)

    def read(file: File) -> int:
        size = len(file.read())
        # a second download of the shard would fail
        (tmp_path / "shard.tar").unlink(missing_ok=True)
        return size

    res = (
        dc.read_values(file=[member, shard, *others, member], session=test_session)
        .settings(prefetch=1)
        .map(size=read, output=int)
        .to_values("size")
    )
    assert res == [len(data), len(raw), 1, 1, 1, 1, len(data)]


@pytest.mark.parametrize("first_shard", [True, False])
def test_parent_file_in_a_batch_with_its_member_stays(
    test_session, tmp_path, small_tar_member_data, first_shard
):
    data, raw = small_tar_member_data
    member = _shards(tmp_path, raw, ["shard.tar"])[0]
    shard = File(source=tmp_path.as_uri(), path="shard.tar", size=len(raw))
    pair = [shard, member] if first_shard else [member, shard]
    others = _write(tmp_path, 1, 1, 1, 1)

    def read(file: list[File]) -> list[int]:
        sizes = [len(f.read()) for f in file]
        # a second download of the shard would fail
        (tmp_path / "shard.tar").unlink(missing_ok=True)
        return sizes

    res = (
        dc.read_values(file=[*pair, *others, member], session=test_session)
        .settings(prefetch=1)
        .batch_map(size=read, output=int, batch=2)
        .to_values("size")
    )
    sizes = [len(raw), len(data)] if first_shard else [len(data), len(raw)]
    assert res == [*sizes, 1, 1, 1, 1, len(data)]


@pytest.fixture
def slow_http(tmp_path):
    """Hold the GET for `slow` until `later` arrives or five seconds elapse."""
    later = threading.Event()
    waited: list[bool] = []

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(tmp_path), **kwargs)

        def do_GET(self):
            if self.path == "/slow":
                waited.append(later.wait(5))
            elif self.path == "/later":
                later.set()
            super().do_GET()

        def log_message(self, format, *args):
            pass

    class Server(http.server.ThreadingHTTPServer):
        request_queue_size = 64  # the batch connects all at once

    with Server(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_address[1]}", waited
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize(
    "names",
    [
        ["slow", *(f"f{i}" for i in range(PREFETCH_FILE_WORKERS - 1)), "later"],
        ["slow"] * PREFETCH_FILE_WORKERS + ["later"],
    ],
    ids=["distinct", "copies"],
)
def test_batch_files_download_concurrently(test_session, tmp_path, slow_http, names):
    url, waited = slow_http
    for name in set(names):
        (tmp_path / name).write_bytes(b"x")
    files = [File(source=url, path=name, size=1) for name in names]

    res = (
        dc.read_values(file=files, session=test_session)
        .settings(prefetch=1)
        .batch_map(
            n=lambda file: [len(f.read()) for f in file],
            output=int,
            batch=len(files),
        )
        .to_values("n")
    )

    assert res == [1] * len(files)
    # `later` started while `slow` was still downloading
    assert waited == [True]


def test_batch_download_failure_cancels_the_other_downloads(
    test_session, tmp_path, monkeypatch
):
    from datachain.client.local import FileClient

    started = asyncio.Event()
    cancelled = threading.Event()
    get_file = FileClient.get_file

    async def download(client, path, *args, **kwargs):
        if path.endswith("missing"):
            await asyncio.wait_for(started.wait(), timeout=5)
            return await get_file(client, path, *args, **kwargs)
        started.set()
        try:
            await asyncio.wait_for(asyncio.Event().wait(), timeout=5)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    monkeypatch.setattr(FileClient, "get_file", download)
    (tmp_path / "slow").write_bytes(b"x")
    slow = File(source=tmp_path.as_uri(), path="slow", size=1)
    missing = File(source=tmp_path.as_uri(), path="missing", size=1)
    chain = (
        dc.read_values(file=[missing, slow], session=test_session)
        .settings(prefetch=1, cache=True)
        .batch_map(n=lambda file: [len(f.read()) for f in file], output=int, batch=2)
    )

    with pytest.raises(FileNotFoundError, match="missing"):
        chain.to_values("n")
    assert cancelled.is_set()
    assert not test_session.catalog.cache.contains(slow)


@pytest.mark.asyncio
async def test_prefetch_external_cancellation_awaits_downloads():
    started = asyncio.Barrier(3)
    stopped = []

    async def prefetch(file, download_cb):
        try:
            await started.wait()
            await asyncio.Event().wait()
        finally:
            if file.path == "slow":
                await asyncio.sleep(0.01)
            stopped.append(file.path)

    files = [File(path=name) for name in ("fast", "slow")]
    task = asyncio.create_task(_prefetch_input(files, prefetch_file=prefetch))
    await asyncio.wait_for(started.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
    assert sorted(stopped) == ["fast", "slow"]


def test_closing_prefetch_waits_for_download_cleanup():
    started = threading.Event()
    stopped = threading.Event()

    async def prefetch(file, download_cb):
        if file.path == "ready":
            return True
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0.01)
            stopped.set()

    rows = [[File(path=name)] for name in ("ready", "blocked")]
    with closing(_prefetch_inputs(rows, prefetch=2, prefetch_file=prefetch)) as it:
        assert next(it)[0].path == "ready"
        assert started.wait(5)
    assert stopped.is_set()


@pytest.mark.asyncio
async def test_prefetch_caps_concurrent_file_downloads():
    active = peak = 0

    async def prefetch(file, download_cb):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        return True

    files = [File(path=str(i)) for i in range(45)]
    await _prefetch_input(files, prefetch_file=prefetch)
    assert peak == 20
