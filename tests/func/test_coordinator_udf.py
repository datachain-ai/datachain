import contextlib
import json
import os
import signal
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pytest

import datachain as dc
from datachain.catalog import QUERY_SCRIPT_CANCELED_EXIT_CODE
from datachain.lib.file import File
from datachain.lib.udf import Generator
from datachain.query import dispatch
from tests.utils import (
    e2e_subprocess_env,
    reset_session_job_state,
    run_test_subprocess,
    wait_for_test_subprocess,
)

KILL_WORKER = Path(__file__).parents[1] / "scripts" / "checkpoint_kill_worker.py"


@pytest.fixture
def coordinator_mode(monkeypatch):
    monkeypatch.setattr("datachain.query.session.is_script_run", lambda: True)


def test_coordinator_workers_never_open_warehouse_db(
    test_session_tmpfile, coordinator_mode, tmp_path, monkeypatch
):
    parent_pid = os.getpid()
    sample_file = tmp_path / "sample.txt"
    sample_file.write_text("hello-worker")
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()

    # Inject a sitecustomize that forbids ANY sqlite3.connect call in UDF workers.
    hook_dir = tmp_path / "hook"
    hook_dir.mkdir()
    (hook_dir / "sitecustomize.py").write_text(
        "import os, sqlite3\n"
        "parent = os.environ.get('_TEST_FORBID_SQLITE_PID')\n"
        "if parent and str(os.getpid()) != parent:\n"
        "    def _forbid(*args, **kwargs):\n"
        "        raise AssertionError(f'sqlite3.connect called in worker: {args!r}')\n"
        "    sqlite3.connect = _forbid\n"
    )
    monkeypatch.setenv("_TEST_FORBID_SQLITE_PID", str(parent_pid))
    existing_pp = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv(
        "PYTHONPATH",
        f"{hook_dir}{os.pathsep}{existing_pp}" if existing_pp else str(hook_dir),
    )

    def check_worker(num: int) -> tuple[int, str, list[float]]:
        from datachain.catalog.loader import get_metastore, get_warehouse

        assert os.getpid() != parent_pid
        assert "DATACHAIN_UDF_WORKER" not in os.environ
        assert "datachain.data_storage.sqlite" not in sys.modules
        assert "datachain.data_storage.metastore.sqlite" not in sys.modules
        assert "datachain.data_storage.duckdb" not in sys.modules
        assert "datachain.data_storage.warehouse.duckdb" not in sys.modules
        assert "duckdb" not in sys.modules

        with pytest.raises(RuntimeError, match="UDF worker"):
            get_metastore()
        with pytest.raises(RuntimeError, match="UDF worker"):
            get_warehouse()

        # File.at() and File.upload() must use the bound DB-free worker catalog.
        f = File.at(str(sample_file))
        content = f.read_text()
        uploaded = File.upload(f"{content}:{num}".encode(), upload_dir / f"{num}.txt")
        assert uploaded.read_text() == f"{content}:{num}"
        return num * 3, content, [float(num), 0.5]

    monkeypatch.setattr(
        test_session_tmpfile.catalog.warehouse,
        "clone_params",
        lambda: (_ for _ in ()).throw(AssertionError("worker should not clone DB")),
    )

    result = (
        dc.read_values(num=list(range(12)), session=test_session_tmpfile)
        .settings(parallel=2)
        .map(
            check_worker,
            output={"val": int, "text": str, "vec": list[float]},
        )
        .order_by("num")
        .to_list("val", "text", "vec")
    )
    assert result == [(i * 3, "hello-worker", [float(i), 0.5]) for i in range(12)]


def test_coordinator_map_works_with_in_memory_warehouse(coordinator_mode):
    result = (
        dc.read_values(num=list(range(20)), in_memory=True)
        .settings(parallel=2)
        .map(val=lambda num: num + 10, output=int)
        .order_by("num")
        .to_values("val")
    )
    assert result == [i + 10 for i in range(20)]


def test_coordinator_gen_zero_row_inputs_and_checkpoint_resume(
    test_session_tmpfile, coordinator_mode, tmp_path
):
    marker = tmp_path / "calls"
    fail_flag = tmp_path / "fail"
    fail_flag.write_text("1")

    def gen_with_empty(num: int) -> Iterator[int]:
        with marker.open("a") as f:
            f.write(f"{num}\n")
        if num == 8 and fail_flag.exists():
            raise RuntimeError("boom on 8")
        if num % 2 == 0:
            return
        yield num * 10
        yield num * 10 + 1

    dc.read_values(num=list(range(10)), session=test_session_tmpfile).save("nums")

    reset_session_job_state()
    chain = (
        dc.read_dataset("nums", session=test_session_tmpfile)
        .order_by("num")
        .settings(parallel=2, batch_size=1)
        .gen(val=gen_with_empty, output=int)
    )
    with pytest.raises(RuntimeError, match="UDF Execution Failed!"):
        chain.save("gen_out")

    first_calls = {int(x) for x in marker.read_text().split()}
    assert first_calls
    marker.unlink()
    fail_flag.unlink()

    reset_session_job_state()
    chain.save("gen_out")

    second_calls = {int(x) for x in marker.read_text().split()}
    assert 8 in second_calls
    assert len(second_calls) < 10

    values = (
        dc.read_dataset("gen_out", session=test_session_tmpfile)
        .order_by("val")
        .to_values("val")
    )
    expected = [n * 10 + o for n in range(10) if n % 2 == 1 for o in (0, 1)]
    assert values == expected


def test_coordinator_mid_input_multi_flush_crash_trims_to_ledger(
    test_session_tmpfile, coordinator_mode, tmp_path
):
    fail_flag = tmp_path / "fail"
    fail_flag.write_text("1")

    def multi_flush_gen(num: int) -> Iterator[int]:
        for i in range(5):
            if num == 7 and i == 3 and fail_flag.exists():
                raise RuntimeError("mid-input crash")
            yield num * 100 + i

    dc.read_values(num=list(range(1, 9)), session=test_session_tmpfile).save("nums")

    reset_session_job_state()
    chain = (
        dc.read_dataset("nums", session=test_session_tmpfile)
        .order_by("num")
        .settings(parallel=2, batch_size=1)
        .gen(val=multi_flush_gen, output=int)
    )
    with pytest.raises(RuntimeError, match="UDF Execution Failed!"):
        chain.save("trimmed")

    fail_flag.unlink()
    reset_session_job_state()
    chain.save("trimmed")

    values = (
        dc.read_dataset("trimmed", session=test_session_tmpfile)
        .order_by("val")
        .to_values("val")
    )
    expected = [n * 100 + i for n in range(1, 9) for i in range(5)]
    assert values == expected


def test_coordinator_partitioned_agg_and_checkpoint_resume(
    test_session_tmpfile, coordinator_mode, tmp_path
):
    fail_flag = tmp_path / "fail"
    fail_flag.write_text("1")

    def sum_group(group: list[str], num: list[int]) -> Iterator[tuple[str, int]]:
        key = group[0]
        if key == "D" and fail_flag.exists():
            raise RuntimeError("agg crash on D")
        yield (key, sum(num))

    dc.read_values(
        group=["A", "A", "B", "B", "C", "C", "D", "D", "E", "E"],
        num=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        session=test_session_tmpfile,
    ).save("grouped")

    reset_session_job_state()
    chain = (
        dc.read_dataset("grouped", session=test_session_tmpfile)
        .settings(parallel=2, batch_size=1)
        .agg(
            sum_group,
            partition_by="group",
            params=("group", "num"),
            output={"group": str, "total": int},
        )
    )
    with pytest.raises(RuntimeError, match="UDF Execution Failed!"):
        chain.save("agg_out")

    fail_flag.unlink()
    reset_session_job_state()
    chain.save("agg_out")

    rows = (
        dc.read_dataset("agg_out", session=test_session_tmpfile)
        .order_by("group")
        .to_list("group", "total")
    )
    assert rows == [("A", 3), ("B", 7), ("C", 11), ("D", 15), ("E", 19)]


def test_coordinator_batch_map_and_flat_map_keep_empty(
    test_session_tmpfile, coordinator_mode
):
    class DoubleBatch(dc.BatchMapper):
        def setup(self):
            self.factor = 2

        def process(self, x: list[int]) -> list[int]:
            assert 0 < len(x) <= 4
            return [v * self.factor for v in x]

    batched = (
        dc.read_values(x=list(range(15)), session=test_session_tmpfile)
        .settings(parallel=2)
        .batch_map(y=DoubleBatch(), batch=4)
        .order_by("x")
        .to_values("y")
    )
    assert batched == [i * 2 for i in range(15)]

    flat = (
        dc.read_values(x=[0, 1, 2, 3], session=test_session_tmpfile)
        .settings(parallel=2)
        .flat_map(
            item=lambda x: [] if x % 2 == 0 else [x, x * 10],
            output=int,
            keep_empty=True,
        )
        .order_by("x", "item")
        .to_list("x", "item")
    )
    assert flat == [(0, None), (1, 1), (1, 10), (2, None), (3, 3), (3, 30)]


def test_coordinator_arrow_record_batch_generator(
    test_session_tmpfile, coordinator_mode
):
    class ArrowBatchGen(Generator):
        def process(self, num: int) -> Iterator[pa.RecordBatch]:
            yield pa.record_batch([[num * 10, num * 10 + 1]], names=["val"])

    values = (
        dc.read_values(num=list(range(10)), session=test_session_tmpfile)
        .settings(parallel=2)
        .gen(val=ArrowBatchGen(), output=int)
        .order_by("val")
        .to_values("val")
    )
    assert values == [n * 10 + o for n in range(10) for o in (0, 1)]


@pytest.mark.skipif(
    sys.platform == "win32", reason="Requires SIGKILL and process groups"
)
@pytest.mark.parametrize("kind", ["map", "gen"])
def test_coordinator_sigkill_checkpoint_recovery(tmp_path, test_session_tmpfile, kind):
    expected = {
        "map": [num * 10 for num in range(10)],
        "gen": [num * 10 + offset for num in range(10) for offset in (0, 1)],
    }
    catalog = test_session_tmpfile.catalog
    dc.read_values(num=list(range(10)), session=test_session_tmpfile).save("nums")
    env = e2e_subprocess_env(catalog)
    env["DATACHAIN_COORDINATOR_ONLY_UDF"] = "1"
    metastore = catalog.metastore
    first_job = metastore.create_job("coord-kill", "")
    env["DATACHAIN_JOB_ID"] = first_job
    interval = str(catalog.warehouse.INSERT_FLUSH_INTERVAL)
    cmd = [sys.executable, str(KILL_WORKER), str(tmp_path), kind, "2", interval]

    killed = run_test_subprocess([*cmd, "kill"], env)
    rc, _, stderr = wait_for_test_subprocess(killed, int(float(interval)) + 60)
    assert rc == -signal.SIGKILL, stderr

    for path in tmp_path.glob("calls-*"):
        path.unlink()
    env["DATACHAIN_JOB_ID"] = metastore.create_job(
        "coord-kill", "", rerun_from_job_id=first_job, run_group_id=first_job
    )
    rc, _, stderr = wait_for_test_subprocess(run_test_subprocess(cmd, env), 60)
    assert rc == 0, stderr

    recomputed = {
        int(num)
        for path in tmp_path.glob("calls-*")
        for num in path.read_text().split()
    }
    assert recomputed >= {7, 8, 9}
    assert recomputed.isdisjoint(range(6))
    assert json.loads((tmp_path / "result.json").read_text()) == expected[kind]


def test_coordinator_script_without_main_guard(tmp_path, test_session_tmpfile):
    script = tmp_path / "no_main_guard.py"
    runs = tmp_path / "top_level_runs"
    out = tmp_path / "result.json"
    script.write_text(
        f"""
import json
from pathlib import Path
import datachain as dc

with Path({str(runs)!r}).open("a") as f:
    f.write("run\\n")

vals = (
    dc.read_values(x=list(range(10)))
    .settings(parallel=2)
    .map(y=lambda x: x * 2, output=int)
    .order_by("x")
    .to_values("y")
)
Path({str(out)!r}).write_text(json.dumps(vals))
"""
    )
    env = e2e_subprocess_env(test_session_tmpfile.catalog)
    env["DATACHAIN_COORDINATOR_ONLY_UDF"] = "1"
    proc = run_test_subprocess([sys.executable, str(script)], env)
    rc, _, stderr = wait_for_test_subprocess(proc, 60)
    assert rc == 0, stderr
    assert runs.read_text().splitlines() == ["run"]
    assert json.loads(out.read_text()) == [i * 2 for i in range(10)]


def test_coordinator_keyboard_interrupt_cancels_cleanly(
    test_session_tmpfile, coordinator_mode
):
    with (
        patch.object(
            dispatch, "run_coordinator_udf", side_effect=KeyboardInterrupt("ctrl-c")
        ),
        pytest.raises(SystemExit) as exc_info,
    ):
        (
            dc.read_values(x=list(range(6)), session=test_session_tmpfile)
            .settings(parallel=2)
            .map(y=lambda x: x, output=int)
            .to_values("y")
        )
    assert exc_info.value.code == QUERY_SCRIPT_CANCELED_EXIT_CODE


def test_coordinator_worker_crash_terminates_peers(
    test_session_tmpfile, coordinator_mode, tmp_path
):
    barrier = tmp_path / "barrier"
    barrier.mkdir()

    def crash_one(val: int) -> int:
        import multiprocess as mp

        name = mp.current_process().name
        (barrier / f"{name}.started").write_text("1")
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and len(list(barrier.glob("*.started"))) < 2:
            time.sleep(0.01)
        if name == "Worker-UDF-1":
            (barrier / "crashed").write_text(str(time.monotonic()))
            os._exit(1)
        time.sleep(30)
        return val

    with pytest.raises(RuntimeError, match="UDF Execution Failed! Exit code: 1"):
        (
            dc.read_values(val=list(range(20)), session=test_session_tmpfile)
            .settings(parallel=2)
            .map(res=crash_one, output=int)
            .to_values("res")
        )
    elapsed = time.monotonic() - float((barrier / "crashed").read_text())
    assert elapsed < 5.0


def test_coordinator_prefetch_downloads_to_temp_cache(
    test_session_tmpfile, tmp_path, http_server, coordinator_mode
):
    files = []
    for name in ("a", "b", "c", "d"):
        (tmp_path / name).write_bytes(b"payload")
        files.append(File(source=http_server, path=name, size=7))
    cache = test_session_tmpfile.catalog.cache

    paths = (
        dc.read_values(file=files, session=test_session_tmpfile)
        .settings(prefetch=1, cache=False, parallel=2)
        .map(path=lambda file: file.get_local_path() or "", output=str)
        .to_values("path")
    )
    for path, file in zip(paths, files, strict=True):
        assert path
        assert not path.startswith(cache.cache_dir)
        assert not os.path.exists(path)
        assert not cache.contains(file)


def test_coordinator_wide_embeddings_bounded_flushes(
    test_session_tmpfile, coordinator_mode, monkeypatch
):
    dim = 1536
    n_rows = 1000
    warehouse = test_session_tmpfile.catalog.warehouse
    flush_sizes: list[int] = []
    orig_insert = warehouse.insert_block

    def record_insert(table, cols, rows, parts=None, ledger=()):
        if "emb" in cols:
            flush_sizes.append(len(rows))
        orig_insert(table, cols, rows, parts, ledger)

    from datachain.query import coordinator

    monkeypatch.setattr(warehouse, "insert_block", record_insert)
    monkeypatch.setattr(coordinator, "DEFAULT_INPUT_BATCH_MAX_BYTES", 512 * 1024)

    def make_emb(num: int) -> list[float]:
        base = float(num)
        return [base + (i % 7) * 0.25 for i in range(dim)]

    dc.read_values(num=list(range(n_rows)), session=test_session_tmpfile).settings(
        parallel=2
    ).map(emb=make_emb, output=list[float]).save("wide_embs")

    assert len(flush_sizes) >= 3
    assert max(flush_sizes) <= 500

    def head(emb: list[float]) -> float:
        return emb[0]

    def length(emb: list[float]) -> int:
        return len(emb)

    norms = (
        dc.read_dataset("wide_embs", session=test_session_tmpfile)
        .settings(parallel=2)
        .map(head=head, length=length)
        .order_by("num")
        .to_list("head", "length")
    )
    assert norms == [(float(i), dim) for i in range(n_rows)]


def test_coordinator_arrow_ipc_compacts_and_chunks(
    test_session_tmpfile, coordinator_mode, monkeypatch
):
    warehouse = test_session_tmpfile.catalog.warehouse
    chunk_counts: list[int] = []
    orig_insert_arrow = warehouse.insert_arrow

    def record_arrow(t, batch):
        chunk_counts.append(batch.num_rows)
        orig_insert_arrow(t, batch)

    monkeypatch.setattr(warehouse, "insert_arrow", record_arrow)

    class BigArrowGen(Generator):
        def process(self, num: int) -> Iterator[pa.RecordBatch]:
            # Each batch has 20 rows of 300 KB strings (~6 MB > 4 MB default budget)
            vals = [f"{num}-{i}-" + ("x" * 300_000) for i in range(20)]
            yield pa.record_batch([vals], names=["text"])

    rows = (
        dc.read_values(num=list(range(4)), session=test_session_tmpfile)
        .settings(parallel=2)
        .gen(text=BigArrowGen(), output=str)
        .to_values("text")
    )
    assert len(rows) == 80
    assert sum(chunk_counts) == 80


def test_coordinator_unpicklable_exception_preserves_traceback(
    test_session_tmpfile, coordinator_mode, capsys
):
    def raise_local_exc(num: int) -> int:
        class LocalUnpicklableError(Exception):
            def __reduce__(self):
                raise TypeError("cannot pickle me")

        if num == 3:
            raise LocalUnpicklableError("secret boom on 3")
        return num

    with pytest.raises(RuntimeError, match="LocalUnpicklableError: secret boom on 3"):
        (
            dc.read_values(num=list(range(6)), session=test_session_tmpfile)
            .settings(parallel=2)
            .map(val=raise_local_exc, output=int)
            .to_values("val")
        )
    captured = capsys.readouterr()
    assert "LocalUnpicklableError: secret boom on 3" in captured.err
    assert "raise_local_exc" in captured.err


def test_coordinator_local_scalar_subclass_enum_output(
    test_session_tmpfile, coordinator_mode
):
    import enum

    class StatusCode(enum.IntEnum):
        EVEN = 10
        ODD = 20

    class Color(enum.StrEnum):
        RED = "red"
        BLUE = "blue"

    def classify(num: int) -> tuple[int, str]:
        return (
            StatusCode.EVEN if num % 2 == 0 else StatusCode.ODD,
            Color.RED if num % 2 == 0 else Color.BLUE,
        )

    rows = (
        dc.read_values(num=list(range(10)), session=test_session_tmpfile)
        .settings(parallel=2)
        .map(classify, output={"code": int, "color": str})
        .order_by("num")
        .to_list("code", "color")
    )
    assert rows == [(10, "red") if i % 2 == 0 else (20, "blue") for i in range(10)]


def test_coordinator_slow_commit_does_not_falsely_kill_finished_workers(
    test_session_tmpfile, coordinator_mode, monkeypatch
):
    warehouse = test_session_tmpfile.catalog.warehouse
    orig_insert = warehouse.insert_block
    slept = False

    def slow_first_insert(table, cols, rows, parts=None, ledger=()):
        nonlocal slept
        if "val" in cols and not slept:
            slept = True
            time.sleep(1.2)
        orig_insert(table, cols, rows, parts, ledger)

    monkeypatch.setattr(warehouse, "insert_block", slow_first_insert)

    result = (
        dc.read_values(num=list(range(12)), session=test_session_tmpfile)
        .settings(parallel=3)
        .map(val=lambda num: num * 5, output=int)
        .order_by("num")
        .to_values("val")
    )
    assert slept
    assert result == [i * 5 for i in range(12)]


def test_coordinator_worker_metastore_access_and_in_memory_session(
    test_session_tmpfile, coordinator_mode, monkeypatch
):
    from datachain.error import DataChainError, DatasetNotFoundError
    from datachain.query import metrics

    job_id = test_session_tmpfile.catalog.metastore.create_job("probe", "")
    monkeypatch.setenv("DATACHAIN_JOB_ID", job_id)

    def probe_worker(num: int) -> int:
        # Read-only dataset lookups work (missing dataset raises DatasetNotFoundError).
        with pytest.raises(DatasetNotFoundError):
            dc.read_dataset("nonexistent", namespace="local", project="local")

        # Write metastore operations remain blocked inside parallel UDF workers.
        with pytest.raises(
            DataChainError,
            match="Write metastore/dataset operations are not available",
        ):
            metrics.set("k", 1)

        # Opening any catalog (including in-memory) inside a UDF worker is blocked
        with pytest.raises(RuntimeError, match="Cannot open catalog"):
            dc.Session("localmem", in_memory=True)
        return num + 1

    result = (
        dc.read_values(num=list(range(6)), session=test_session_tmpfile)
        .settings(parallel=2)
        .map(val=probe_worker, output=int)
        .order_by("num")
        .to_values("val")
    )
    assert result == [i + 1 for i in range(6)]


def test_coordinator_broken_exc_str_preserves_traceback(
    test_session_tmpfile, coordinator_mode, capsys
):
    def raise_broken_str(num: int) -> int:
        class BrokenStrError(Exception):
            def __str__(self) -> str:
                raise RuntimeError("broken __str__")

        if num == 2:
            raise BrokenStrError("secret")
        return num

    with pytest.raises(RuntimeError, match="UDF Execution Failed! Exit code: 1"):
        (
            dc.read_values(num=list(range(6)), session=test_session_tmpfile)
            .settings(parallel=2)
            .map(val=raise_broken_str, output=int)
            .to_values("val")
        )
    captured = capsys.readouterr()
    assert "BrokenStrError" in captured.err
    assert "raise_broken_str" in captured.err


def test_coordinator_detects_nonzero_exit_after_finished(
    test_session_tmpfile, coordinator_mode
):
    def register_bad_atexit(num: int) -> int:
        import atexit

        import multiprocess as mp

        if mp.current_process().name == "Worker-UDF-1":
            atexit.register(os._exit, 9)
        return num

    with pytest.raises(RuntimeError, match="Exit code: 9"):
        (
            dc.read_values(num=list(range(6)), session=test_session_tmpfile)
            .settings(parallel=2)
            .map(val=register_bad_atexit, output=int)
            .to_values("val")
        )


@pytest.mark.skipif(sys.platform == "win32", reason="Requires os.fork")
def test_coordinator_detects_worker_exit_with_grandchild_holding_stdout(
    test_session_tmpfile, coordinator_mode, tmp_path
):
    child_pid_file = tmp_path / "grandchild.pid"

    def fork_and_die(num: int) -> int:
        import multiprocess as mp

        if mp.current_process().name == "Worker-UDF-1":
            pid = os.fork()
            if pid == 0:
                time.sleep(15)
                os._exit(0)
            child_pid_file.write_text(str(pid))
            os._exit(7)
        time.sleep(10)
        return num

    start = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="Exit code: 7"):
            (
                dc.read_values(num=list(range(10)), session=test_session_tmpfile)
                .settings(parallel=2)
                .map(val=fork_and_die, output=int)
                .to_values("val")
            )
        assert time.monotonic() - start < 8.0
    finally:
        if child_pid_file.exists():
            with contextlib.suppress(OSError):
                os.kill(int(child_pid_file.read_text()), signal.SIGKILL)


@pytest.mark.skipif(sys.platform == "win32", reason="Requires SIGKILL")
def test_coordinator_worker_exits_when_only_parent_is_killed(
    tmp_path, test_session_tmpfile
):
    worker_pid_file = tmp_path / "worker.pid"
    script = tmp_path / "parent_kill_test.py"
    script.write_text(
        f"""
import os, time
from pathlib import Path
import datachain as dc

def slow(x: int) -> int:
    Path({str(worker_pid_file)!r}).write_text(str(os.getpid()))
    time.sleep(30)
    return x

(
    dc.read_values(x=list(range(4)))
    .settings(parallel=2)
    .map(y=slow, output=int)
    .to_values("y")
)
"""
    )
    env = e2e_subprocess_env(test_session_tmpfile.catalog)
    env["DATACHAIN_COORDINATOR_ONLY_UDF"] = "1"
    proc = run_test_subprocess([sys.executable, str(script)], env)
    try:
        deadline = time.monotonic() + 15.0
        while not worker_pid_file.exists() and time.monotonic() < deadline:
            assert proc.poll() is None, "parent exited unexpectedly"
            time.sleep(0.05)
        assert worker_pid_file.exists()
        worker_pid = int(worker_pid_file.read_text())

        # Kill ONLY the coordinator process (not the process group)
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)

        # Worker watchdog should detect parent death and exit promptly
        exit_deadline = time.monotonic() + 5.0
        exited = False
        while time.monotonic() < exit_deadline:
            try:
                os.kill(worker_pid, 0)
            except ProcessLookupError:
                exited = True
                break
            time.sleep(0.1)
        assert exited, f"Orphan worker {worker_pid} still alive after parent SIGKILL"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()
        if worker_pid_file.exists():
            with contextlib.suppress(OSError):
                os.kill(int(worker_pid_file.read_text()), signal.SIGKILL)
        with test_session_tmpfile.catalog.warehouse.clone() as wh:
            wh.cleanup_tables(wh.get_temp_table_names())


def test_coordinator_udf_can_read_dataset_readonly(
    test_session_tmpfile, coordinator_mode
):
    dc.read_values(x=[10, 20, 30], session=test_session_tmpfile).save("lookup")

    def read_lookup(x: int) -> int:
        return len(dc.read_dataset("lookup").to_values("x"))

    result = (
        dc.read_values(x=[1, 2], session=test_session_tmpfile)
        .settings(parallel=2)
        .map(r=read_lookup, output=int)
        .to_values("r")
    )
    assert result == [3, 3]


def test_coordinator_udf_blocks_metastore_writes(
    test_session_tmpfile, coordinator_mode
):
    def try_write(x: int) -> int:
        dc.read_records([{"v": x}], schema={"v": int}).save(f"illegal_write_{x}")
        return x

    with pytest.raises(
        RuntimeError,
        match="Write metastore/dataset operations are not available",
    ):
        (
            dc.read_values(x=[1, 2], session=test_session_tmpfile)
            .settings(parallel=2)
            .map(r=try_write, output=int)
            .to_values("r")
        )


def test_coordinator_udf_print_goes_to_stdout_not_stderr(
    tmp_path, test_session_tmpfile
):
    """Mutation test #9: print() in parallel UDF writes to stdout without
    corrupting the worker protocol pipe."""
    import subprocess

    script = tmp_path / "print_udf.py"
    script.write_text(
        """
import datachain as dc

def noisy(x: int) -> int:
    print(f"UDF_STDOUT_MARKER_{x}", flush=True)
    return x * 10

vals = (
    dc.read_values(x=[1, 2, 3, 4])
    .settings(parallel=2)
    .map(y=noisy, output=int)
    .order_by("x")
    .to_values("y")
)
print(f"RESULT={vals}", flush=True)
"""
    )
    env = e2e_subprocess_env(test_session_tmpfile.catalog)
    res = subprocess.run(  # noqa: S603
        [sys.executable, str(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    for i in (1, 2, 3, 4):
        assert f"UDF_STDOUT_MARKER_{i}" in res.stdout
        assert f"UDF_STDOUT_MARKER_{i}" not in res.stderr
    assert "RESULT=[10, 20, 30, 40]" in res.stdout


def test_coordinator_udf_stdin_returns_eof_without_hanging(
    tmp_path, test_session_tmpfile
):
    """Mutation test #10: UDF reading stdin in parallel worker gets DEVNULL EOF
    and does NOT inherit or consume the parent process's stdin."""
    import subprocess

    script = tmp_path / "stdin_udf.py"
    script.write_text(
        """
import sys
import datachain as dc

def read_stdin(x: int) -> str:
    return sys.stdin.read()

vals = (
    dc.read_values(x=[1, 2, 3, 4])
    .settings(parallel=2)
    .map(s=read_stdin, output=str)
    .to_values("s")
)
parent_stdin = sys.stdin.read()
assert vals == ["", "", "", ""], f"worker read parent stdin: {vals!r}"
assert parent_stdin == "PARENT_STDIN_PAYLOAD\\n", f"parent stdin lost: {parent_stdin!r}"
print("STDIN_ISOLATED_OK", flush=True)
"""
    )
    env = e2e_subprocess_env(test_session_tmpfile.catalog)
    res = subprocess.run(  # noqa: S603
        [sys.executable, str(script)],
        input="PARENT_STDIN_PAYLOAD\n",
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert "STDIN_ISOLATED_OK" in res.stdout
