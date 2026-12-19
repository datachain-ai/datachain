"""Coordinator-only local parallel UDF execution (lazy read-only DB in workers)."""

import contextlib
import multiprocessing
import os
import pickle
import queue
import signal
import struct
import subprocess
import sys
import threading
import traceback
from collections.abc import Callable, Iterable, Iterator, Sequence
from functools import partial
from queue import Empty
from time import monotonic
from typing import IO, TYPE_CHECKING, Any

import multiprocess
from cloudpickle import loads
from fsspec import Callback
from fsspec.callbacks import DEFAULT_CALLBACK

from datachain.catalog import (
    QUERY_SCRIPT_ABORTED_EXIT_CODE,
    QUERY_SCRIPT_CANCELED_EXIT_CODE,
    Catalog,
)
from datachain.catalog.catalog import clone_catalog_with_cache
from datachain.catalog.loader import set_in_udf_worker
from datachain.data_storage.writer import Writer
from datachain.error import (
    DataChainError,
    QueryScriptAbortError,
    QueryScriptCancelError,
)
from datachain.lib.model_store import ModelStore
from datachain.lib.udf import _get_cache
from datachain.query.batch import DEFAULT_BATCH_SIZE, Batch, BatchingStrategy
from datachain.query.dataset import process_udf_outputs, run_local_udf
from datachain.query.schema_sql import schema_udf_spec
from datachain.utils import (
    _byte_bounded_batches,
    filtered_cloudpickle_dumps,
    safe_closing,
)

if TYPE_CHECKING:
    import pyarrow as pa
    from sqlalchemy import Select, Table

    from datachain.data_storage import AbstractWarehouse
    from datachain.data_storage.codec import RowCodec
    from datachain.lib.udf import UDFAdapter
    from datachain.query.batch import RowsOutput

DEFAULT_INPUT_BATCH_MAX_BYTES = 4 * 1024 * 1024
DEFAULT_OUTPUT_BATCH_MAX_BYTES = 4 * 1024 * 1024
DEFAULT_COORDINATOR_PAGE_SIZE = 4096
_FRAME_HEADER = struct.Struct("<Q")
_EOF = object()
_STOP_SENTINEL = object()
_TASK_MSG, _ACK_MSG, _BLOCK_MSG, _ARROW_MSG = "TASK", "ACK", "BLOCK", "ARROW"
_MIGRATE_LEGACY_MSG, _MIGRATE_RES_MSG = "MIGRATE_LEGACY", "MIGRATE_RES"
_EXIT_DRAIN_GRACE_SEC = 1.0
_GRACEFUL_SHUTDOWN_SEC = 10.0

_METASTORE_WRITE_PREFIXES = (
    "add_",
    "cleanup_",
    "create_",
    "delete_",
    "drop_",
    "expire_",
    "get_or_create_",
    "init_",
    "link_",
    "log_",
    "mark_",
    "move_",
    "publish_",
    "record_",
    "register_",
    "remove_",
    "rename_",
    "reserve_",
    "set_",
    "unlink_",
    "update_",
    "upsert_",
)

_WAREHOUSE_WRITE_PREFIXES = (
    "add_",
    "claim_",
    "cleanup_",
    "clone_table",
    "create_",
    "delete_",
    "drop_",
    "insert_",
    "migrate_",
    "prepare_",
    "publish_",
    "rename_",
    "stage_",
    "update_",
)

_WAREHOUSE_READ_ONLY_METHODS = frozenset({"add_node_type_where"})


class _PipeClosedError(OSError):
    pass


def _describe_ro_metastore(metastore: Any) -> tuple[str, Any] | None:
    """Return a pickle-free, import-free descriptor for lazy read-only worker access."""
    db_file = getattr(getattr(metastore, "db", None), "db_file", None)
    if isinstance(db_file, str) and db_file and db_file != ":memory:":
        return ("sqlite", db_file)
    if db_file == ":memory:":
        return None
    if hasattr(metastore, "serialize"):
        with contextlib.suppress(Exception):
            return ("serialized", metastore.serialize())
    return None


def _describe_ro_warehouse(
    warehouse: Any, metastore: Any = None
) -> tuple[str, Any] | None:
    """Return a descriptor for lazy read-only worker access."""
    db = getattr(warehouse, "db", None)
    if (
        getattr(db, "in_memory", False)
        or getattr(warehouse, "in_memory", False)
        or getattr(db, "db_file", None) == ":memory:"
        or (db is not None and hasattr(db, "datasets_dir") and db.datasets_dir is None)
    ):
        return None
    if (ds_dir := getattr(db, "datasets_dir", None)) is not None:
        root = getattr(db, "_root", None)
        resolve_legacy = getattr(warehouse, "_resolve_legacy_sqlite_db", None)
        legacy_db = (
            resolve_legacy(metastore)
            if callable(resolve_legacy)
            else getattr(db, "legacy_sqlite_db", None)
        )
        return (
            "duckdb",
            {
                "datasets_dir": ds_dir,
                "temp_dir": getattr(root, "temp_dir", None),
                "legacy_sqlite_db": legacy_db,
            },
        )
    if hasattr(warehouse, "clone_params"):
        with contextlib.suppress(Exception):
            params = warehouse.clone_params()
            if isinstance(params, tuple) and len(params) == 3 and callable(params[0]):
                return ("clone_params", params)
    return None


class _WorkerMetastore:
    """Lazy read-only metastore inside coordinator UDF workers.

    Avoids importing or opening any DB connection for UDFs that never access
    datasets; opens a read-only connection on demand when a UDF reads a dataset
    and rejects all write operations.
    """

    def __init__(
        self,
        allows_local_storage: bool,
        ro_spec: tuple[str, Any] | None = None,
    ) -> None:
        self.allows_local_storage = allows_local_storage
        self._ro_spec = ro_spec
        self._real: Any = None
        self._open_lock = threading.Lock()

    @property
    def db(self) -> Any:
        return self._real.db if self._real is not None else None

    def _open_ro(self) -> Any:
        with self._open_lock:
            if self._real is not None:
                return self._real
            if self._ro_spec is None:
                raise DataChainError(
                    "Metastore/dataset operations are not available inside "
                    "parallel UDF workers"
                )
            kind, payload = self._ro_spec
            if kind == "sqlite":
                try:
                    from datachain.data_storage.metastore.sqlite import (
                        SQLiteDatabaseEngine,
                        SQLiteMetastore,
                    )
                except ImportError:
                    from datachain.data_storage.sqlite import (  # type: ignore[no-redef]
                        SQLiteDatabaseEngine,
                        SQLiteMetastore,
                    )

                db = SQLiteDatabaseEngine.from_db_file(payload, read_only=True)
                self._real = SQLiteMetastore(db=db, _initialize=False)
            elif kind == "serialized":
                from datachain.data_storage.serializer import deserialize

                self._real = deserialize(payload)
            else:
                raise DataChainError(f"Unsupported worker metastore spec: {kind!r}")
            return self._real

    def record_dataset_version_access(self, *args: Any, **kwargs: Any) -> None:
        pass

    def close_on_exit(self) -> None:
        with self._open_lock:
            if self._real is not None:
                with contextlib.suppress(Exception):
                    self._real.close_on_exit()
                self._real = None

    def get_project(
        self,
        name: str,
        namespace_name: str,
        *,
        create: bool = False,
        **kwargs: Any,
    ) -> Any:
        ro = self._open_ro()
        try:
            return ro.get_project(name, namespace_name, create=False, **kwargs)
        except Exception:
            if create:
                raise DataChainError(
                    "Write metastore/dataset operations are not available inside "
                    "parallel UDF workers"
                ) from None
            raise

    @property
    def default_project(self) -> Any:
        ro = self._open_ro()
        return self.get_project(
            ro.default_project_name, ro.default_namespace_name, create=True
        )

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        if name.startswith(_METASTORE_WRITE_PREFIXES):
            raise DataChainError(
                "Write metastore/dataset operations are not available inside "
                "parallel UDF workers"
            )
        return getattr(self._open_ro(), name)


class _ReadOnlyWorkerWarehouse:
    """Lazy read-only warehouse attached to the worker's Catalog/Session.

    Normal UDFs never instantiate a DB connection; UDFs that read a dataset
    (e.g. ``dc.read_dataset("lookup").to_values("x")``) lazily open an isolated
    read-only warehouse connection.
    """

    def __init__(
        self,
        ro_spec: tuple[str, Any] | None = None,
        row_codecs: "dict[tuple[Any, ...], RowCodec] | None" = None,
        migrate_legacy: Callable[[Any, str], None] | None = None,
    ) -> None:
        self._ro_spec = ro_spec
        self._row_codecs = row_codecs or {}
        self._migrate_legacy = migrate_legacy
        self._real: Any = None
        self._open_lock = threading.Lock()

    @property
    def db(self) -> Any:
        return self._real.db if self._real is not None else None

    def row_codec(self, columns: Iterable[Any]) -> "RowCodec":
        if self._real is not None:
            return self._real.row_codec(columns)
        key = tuple(_sql_type_key(c) for c in columns)
        if (codec := self._row_codecs.get(key)) is not None:
            return codec
        return self._open_ro().row_codec(columns)

    def initialize_storage(self, metastore: Any) -> None:
        pass

    def _open_ro(self) -> Any:
        with self._open_lock:
            if self._real is not None:
                return self._real
            if self._ro_spec is None:
                raise DataChainError(
                    "Warehouse read operations are not available inside parallel "
                    "UDF workers with an in-memory warehouse"
                )
            kind, payload = self._ro_spec
            if kind == "duckdb":
                try:
                    from datachain.data_storage.warehouse.duckdb import DuckDBWarehouse
                except ImportError:
                    from datachain.data_storage.duckdb import (  # type: ignore[no-redef]
                        DuckDBWarehouse,
                    )

                wh = DuckDBWarehouse(
                    datasets_dir=payload["datasets_dir"],
                    checkpoints_dir=None,
                    temp_dir=payload["temp_dir"],
                    legacy_sqlite_db=payload["legacy_sqlite_db"],
                    read_only=True,
                )
                wh._migrate_legacy_hook = self._migrate_legacy
                self._real = wh
            elif kind == "clone_params":
                wh_cls, wh_args, wh_kwargs = payload
                self._real = wh_cls(*wh_args, **wh_kwargs)
            else:
                raise DataChainError(f"Unsupported worker warehouse spec: {kind!r}")
            return self._real

    def record_dataset_version_access(self, *args: Any, **kwargs: Any) -> None:
        pass

    def close_on_exit(self) -> None:
        with self._open_lock:
            if self._real is not None:
                with contextlib.suppress(Exception):
                    self._real.close_on_exit()
                self._real = None

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        if name not in _WAREHOUSE_READ_ONLY_METHODS and name.startswith(
            _WAREHOUSE_WRITE_PREFIXES
        ):
            raise DataChainError(
                "Write warehouse operations are not available inside "
                "parallel UDF workers"
            )
        return getattr(self._open_ro(), name)


def _start_daemon(target: Callable[..., Any], *args: Any) -> threading.Thread:
    t = threading.Thread(target=target, args=args, daemon=True)
    t.start()
    return t


def _write_frame(stream: IO[bytes], payload: bytes) -> None:
    stream.write(_FRAME_HEADER.pack(len(payload)) + payload)
    stream.flush()


def _read_exact(
    stream: IO[bytes], n: int, *, allow_eof_at_start: bool = False
) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        if not (chunk := stream.read(n - len(buf))):
            if allow_eof_at_start and not buf:
                return None
            raise EOFError(f"Truncated frame: expected {n} bytes, got {len(buf)}")
        buf.extend(chunk)
    return bytes(buf)


def _read_frame(stream: IO[bytes]) -> bytes | None:
    header = _read_exact(stream, _FRAME_HEADER.size, allow_eof_at_start=True)
    if header is None:
        return None
    (size,) = _FRAME_HEADER.unpack(header)
    if size == 0:
        return b""
    body = _read_exact(stream, size, allow_eof_at_start=False)
    assert body is not None
    return body


def _serialize_worker_msg(msg: Any) -> bytes:
    try:
        return pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL)
    except (pickle.PicklingError, TypeError, AttributeError):
        return filtered_cloudpickle_dumps(msg)


def _arrow_batch_to_ipc(batch: "pa.RecordBatch") -> bytes:
    import pyarrow as pa

    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, batch.schema) as writer:
        writer.write_batch(batch)
    return sink.getvalue().to_pybytes()


def _ipc_to_arrow_batch(data: bytes) -> "pa.RecordBatch":
    import pyarrow as pa

    with pa.ipc.open_stream(data) as reader:
        return reader.read_next_batch()


def _sql_type_key(col: Any) -> Any:
    t = getattr(col, "type", col)
    if isinstance(t, type):
        t = t()
    item_type = getattr(t, "item_type", None)
    return (
        type(t),
        getattr(t, "dc_nullable", None),
        _sql_type_key(item_type) if item_type is not None else None,
    )


def _build_worker_row_codecs(
    warehouse: "AbstractWarehouse", udf: "UDFAdapter"
) -> dict[tuple[Any, ...], "RowCodec"]:
    codecs: dict[tuple[Any, ...], RowCodec] = {}
    specs: list[Iterable[Any]] = [
        udf.output.values(),
        schema_udf_spec(udf.inner.output).values(),
    ]
    if (promoted := getattr(udf, "promoted_output", None)) is not None:
        specs.append(schema_udf_spec(promoted).values())
    for cols in specs:
        col_list = list(cols)
        key = tuple(_sql_type_key(c) for c in col_list)
        if key not in codecs:
            codecs[key] = warehouse.row_codec(col_list).for_encode()
    return codecs


def batch_input_items(
    items: Iterable[Any], *, max_rows: int, max_bytes: int, is_batching: bool
) -> Iterator[list[Any]]:
    """Group decoded inputs into tasks bounded by row count and byte budget."""
    return _byte_bounded_batches(
        items,
        row_limit=max_rows,
        byte_limit=max_bytes,
        is_batching=is_batching,
        row_overhead=64,
    )


class OutputSink:
    """Worker-side warehouse stand-in: serves pre-built codecs without a DB
    connection and forwards Writer blocks to the coordinator."""

    INSERT_BATCH_SIZE: int = DEFAULT_BATCH_SIZE
    INSERT_FLUSH_INTERVAL: float = 2.0

    def __init__(
        self,
        send_block: Callable[[Sequence[str], Sequence[tuple], Sequence[tuple]], None],
        send_arrow: Callable[["pa.RecordBatch"], None],
        row_codecs: "dict[tuple[Any, ...], RowCodec]",
        *,
        insert_max_bytes: int | None = DEFAULT_OUTPUT_BATCH_MAX_BYTES,
    ) -> None:
        self._send_block = send_block
        self._send_arrow = send_arrow
        self._row_codecs = row_codecs
        self.INSERT_MAX_BYTES = insert_max_bytes

    def initialize_storage(self, metastore: Any) -> None:
        pass

    def row_codec(self, columns: Iterable[Any]) -> "RowCodec":
        key = tuple(_sql_type_key(c) for c in columns)
        if (codec := self._row_codecs.get(key)) is not None:
            return codec
        raise RuntimeError(f"No pre-built RowCodec available for columns: {key!r}")

    def writer(
        self, table, columns, writer_no=0, parts=None, batch_size=None
    ) -> Writer:
        return Writer(self, table, columns, writer_no, parts, batch_size)  # type: ignore[arg-type]

    def insert_block(self, table, columns, rows, parts=None, ledger=()) -> None:
        self._send_block(columns, rows, ledger)

    def insert_arrow(self, table, batch: "pa.RecordBatch") -> None:
        self._send_arrow(batch)

    def record_dataset_version_access(self, *args: Any, **kwargs: Any) -> None:
        pass

    def close_on_exit(self) -> None:
        pass


def _worker_command_and_env() -> tuple[list[str], dict[str, str] | None]:
    path = [p for p in sys.path if isinstance(p, str)]
    code = (
        "import os, signal, sys\n"
        "signal.signal(signal.SIGINT, lambda *_: None)\n"
        "in_ref, out_ref = int(sys.argv[1]), int(sys.argv[2])\n"
        f"sys.path[:] = {path!r}\n"
        "if sys.platform == 'linux':\n"
        "    try:\n"
        "        __import__('ctypes').CDLL(None).prctl(1, 9)\n"
        "    except Exception:\n"
        "        pass\n"
        f"    if os.getppid() != {os.getpid()}: os._exit(0)\n"
        f"from {__name__} import _coordinator_worker_main\n"
        "_coordinator_worker_main(in_ref, out_ref)\n"
    )
    exe = sys.executable
    env: dict[str, str] | None = None
    if sys.platform == "win32":
        base_exe = getattr(sys, "_base_executable", exe)
        if base_exe and os.path.normcase(base_exe) != os.path.normcase(exe):
            env = {**os.environ, "__PYVENV_LAUNCHER__": exe}
            exe = base_exe
    return [exe, "-c", code], env


def _spawn_worker_proc(
    base_cmd: list[str], worker_env: dict[str, str] | None
) -> tuple[subprocess.Popen[bytes], IO[bytes], IO[bytes]]:
    """Spawn one worker with dedicated protocol pipes.

    Leaves fd 1 (stdout) untouched so user ``print()`` writes to stdout, and
    redirects fd 0 (stdin) to DEVNULL so UDFs reading stdin get EOF.
    """
    in_r, in_w = os.pipe()
    out_r, out_w = os.pipe()
    to_worker: IO[bytes] | None = None
    from_worker: IO[bytes] | None = None
    try:
        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "env": worker_env,
        }
        if sys.platform == "win32":
            import msvcrt

            os.set_inheritable(in_r, True)
            os.set_inheritable(out_w, True)
            in_ref = msvcrt.get_osfhandle(in_r)
            out_ref = msvcrt.get_osfhandle(out_w)
            popen_kwargs["startupinfo"] = subprocess.STARTUPINFO(
                lpAttributeList={"handle_list": [in_ref, out_ref]}
            )
            popen_kwargs["close_fds"] = True
            msvcrt.setmode(in_w, os.O_BINARY)
            msvcrt.setmode(out_r, os.O_BINARY)
        else:
            in_ref, out_ref = in_r, out_w
            popen_kwargs["pass_fds"] = (in_r, out_w)

        cmd = [*base_cmd, str(in_ref), str(out_ref)]
        proc = subprocess.Popen(cmd, **popen_kwargs)  # noqa: S603
        to_worker = os.fdopen(in_w, "wb")
        in_w = -1
        from_worker = os.fdopen(out_r, "rb")
        out_r = -1
        return proc, to_worker, from_worker
    except BaseException:
        if to_worker is not None:
            with contextlib.suppress(OSError):
                to_worker.close()
        if from_worker is not None:
            with contextlib.suppress(OSError):
                from_worker.close()
        raise
    finally:
        for fd in (in_r, out_w, in_w, out_r):
            if fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(fd)


def _open_worker_streams(in_ref: int, out_ref: int) -> tuple[IO[bytes], IO[bytes]]:
    if sys.platform == "win32":
        import msvcrt

        in_fd = msvcrt.open_osfhandle(in_ref, os.O_RDONLY | os.O_BINARY)
        out_fd = msvcrt.open_osfhandle(out_ref, os.O_WRONLY | os.O_BINARY)
    else:
        in_fd, out_fd = in_ref, out_ref
    return os.fdopen(out_fd, "wb"), os.fdopen(in_fd, "rb")


def _start_stdin_reader(
    inp: IO[bytes],
    task_queue: "queue.Queue[Any]",
    ack_cond: threading.Condition,
    ack_count: list[int],
    done: threading.Event,
    migrate_cond: threading.Condition | None = None,
    migrate_res: list[str | None] | None = None,
) -> None:
    from datachain.query.dispatch import STOP_SIGNAL

    def read_stdin() -> None:
        try:
            while (raw := _read_frame(inp)) is not None:
                msg = pickle.loads(raw)  # noqa: S301
                kind = msg[0]
                if kind == _TASK_MSG:
                    task_queue.put(msg[1])
                elif kind == STOP_SIGNAL:
                    task_queue.put(_STOP_SENTINEL)
                elif kind == _ACK_MSG:
                    with ack_cond:
                        ack_count[0] += 1
                        ack_cond.notify_all()
                elif (
                    kind == _MIGRATE_RES_MSG
                    and migrate_cond is not None
                    and migrate_res is not None
                ):
                    with migrate_cond:
                        migrate_res.append(msg[1])
                        migrate_cond.notify_all()
                else:
                    raise ValueError(f"Unknown coordinator message type: {kind!r}")
            if not done.is_set():
                raise EOFError("Unexpected EOF on coordinator input stream")
        except BaseException as err:  # noqa: BLE001
            sys.stderr.write(f"UDF worker stdin reader failed: {err}\n")
            sys.stderr.flush()
            os._exit(1)

    _start_daemon(read_stdin)


def _format_exc_msg(err: BaseException) -> str:
    try:
        return str(err)
    except Exception:  # noqa: BLE001
        try:
            return repr(err)
        except Exception:  # noqa: BLE001
            return f"<unformattable {type(err).__name__}>"


def _build_failure_msg(
    err: BaseException,
    counts: dict[str, int] | None = None,
    *,
    include_exc: bool = False,
) -> tuple[Any, ...]:
    from datachain.query.dispatch import FAILED_STATUS

    exc_payload: bytes | None = None
    if include_exc:
        try:
            exc_payload = pickle.dumps(err, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception:  # noqa: BLE001
            exc_payload = None
    return (
        FAILED_STATUS,
        type(err).__name__,
        _format_exc_msg(err),
        traceback.format_exc(),
        counts or {},
        exc_payload,
    )


def _run_coordinator_worker_body(
    spec: dict[str, Any],
    writer_no: int,
    task_queue: "queue.Queue[Any]",
    stats: Any,
    send_and_ack: Callable[[Any], None],
    request_migrate_legacy: Callable[[Any, str], None] | None = None,
) -> None:
    from datachain.query.dispatch import (
        OK_STATUS,
        DownloadCallback,
        ProcessedCallback,
    )
    from datachain.query.session import Session

    download_cb = DownloadCallback(stats)
    processed_cb = ProcessedCallback("processed", stats)
    generated_cb = ProcessedCallback("generated", stats)
    udf: UDFAdapter = loads(spec["udf_data"])
    ModelStore.rebuild_all()
    sink = OutputSink(
        send_block=lambda c, r, lg: send_and_ack((_BLOCK_MSG, c, r, lg)),
        send_arrow=lambda b: send_and_ack((_ARROW_MSG, _arrow_batch_to_ipc(b))),
        row_codecs=spec["row_codecs"],
    )
    metastore = _WorkerMetastore(spec["allows_local_storage"], spec.get("ro_metastore"))
    ro_warehouse = _ReadOnlyWorkerWarehouse(
        spec.get("ro_warehouse"),
        spec["row_codecs"],
        migrate_legacy=request_migrate_legacy,
    )
    catalog = Catalog(metastore, ro_warehouse, **spec["catalog_init"])  # type: ignore[arg-type]

    inputs_exhausted = False

    def get_inputs() -> Iterable["RowsOutput"]:
        nonlocal inputs_exhausted
        while (item := task_queue.get()) is not _STOP_SENTINEL:
            yield from item
            stats.send(OK_STATUS)
        inputs_exhausted = True

    try:
        with (
            stats.track(),
            _get_cache(catalog.cache, udf.prefetch, use_cache=spec["cache"]) as _cache,
        ):
            run_catalog = clone_catalog_with_cache(catalog, _cache)
            worker_session = Session("worker", catalog=run_catalog)
            Session._ALL_SESSIONS.discard(worker_session)
            Session.GLOBAL_SESSION_CTX = worker_session
            Session.SESSION_CONTEXTS.append(worker_session)
            udf_results = udf.run(
                spec["udf_fields"],
                get_inputs(),
                run_catalog,
                spec["cache"],
                download_cb=download_cb,
                processed_cb=processed_cb,
            )
            with safe_closing(udf_results):
                process_udf_outputs(
                    sink,  # type: ignore[arg-type]
                    spec["table_name"],
                    udf_results,
                    udf,
                    cb=generated_cb,
                    batch_size=spec["batch_size"],
                    writer_no=writer_no,
                    parts=True if spec["has_parts"] else None,  # type: ignore[arg-type]
                )
    finally:
        ro_warehouse.close_on_exit()
        metastore.close_on_exit()
    if not inputs_exhausted:
        raise RuntimeError("UDF worker finished before input stream reached STOP")


def _coordinator_worker_main(in_ref: int, out_ref: int) -> None:
    from datachain.query.dispatch import FINISHED_STATUS, WorkerStats

    set_in_udf_worker(True)
    out, inp = _open_worker_streams(in_ref, out_ref)
    write_lock = threading.Lock()
    stats: WorkerStats | None = None
    done = threading.Event()

    def send_msg(msg: Any) -> None:
        frame = _serialize_worker_msg(msg)
        try:
            with write_lock:
                _write_frame(out, frame)
        except OSError as err:
            raise _PipeClosedError from err

    try:
        if (spec_raw := _read_frame(inp)) is None:
            return
        if (init_raw := _read_frame(inp)) is None:
            raise EOFError("Unexpected EOF while reading worker init frame")
        spec = loads(spec_raw)
        worker_index, writer_no = pickle.loads(init_raw)  # noqa: S301
        name = f"Worker-UDF-{worker_index}"
        multiprocessing.current_process().name = multiprocess.current_process().name = (
            name
        )

        task_queue: queue.Queue[Any] = queue.Queue()
        ack_cond = threading.Condition()
        ack_count = [0]
        migrate_cond = threading.Condition()
        migrate_res: list[str | None] = []
        migrate_lock = threading.Lock()
        _start_stdin_reader(
            inp, task_queue, ack_cond, ack_count, done, migrate_cond, migrate_res
        )

        stats = WorkerStats(send_fn=lambda status, counts: send_msg((status, counts)))

        def send_and_ack(msg: Any) -> None:
            with ack_cond:
                target = ack_count[0] + 1
            send_msg(msg)
            with ack_cond:
                while ack_count[0] < target:
                    ack_cond.wait()

        def request_migrate_legacy(dataset: Any, version: str) -> None:
            ns = dataset.project.namespace.name
            proj = dataset.project.name
            with migrate_lock:
                with migrate_cond:
                    migrate_res.clear()
                send_msg((_MIGRATE_LEGACY_MSG, ns, proj, dataset.name, version))
                with migrate_cond:
                    while not migrate_res:
                        migrate_cond.wait()
                    err_msg = migrate_res.pop(0)
            if err_msg is not None:
                raise DataChainError(err_msg)

        _run_coordinator_worker_body(
            spec, writer_no, task_queue, stats, send_and_ack, request_migrate_legacy
        )
        done.set()
        stats.send(FINISHED_STATUS)
    except _PipeClosedError:
        done.set()
        return
    except (Exception, KeyboardInterrupt) as e:  # noqa: BLE001
        done.set()
        counts = stats.drain() if stats is not None else None
        with contextlib.suppress(_PipeClosedError):
            send_msg(_build_failure_msg(e, counts, include_exc=True))


def _apply_stats(
    counts: dict[str, int],
    download_cb: Callback,
    processed_cb: Callback,
    generated_cb: Callback,
) -> None:
    if n := counts.get("bytes_downloaded"):
        download_cb.relative_update(n)
    if n := counts.get("downloaded"):
        download_cb.increment_file_count(n)
    if n := counts.get("processed"):
        processed_cb.relative_update(n)
    if n := counts.get("generated"):
        generated_cb.relative_update(n)


def _shutdown_worker_procs(
    procs: list[subprocess.Popen[bytes]],
    readers: list[threading.Thread],
    senders: list[threading.Thread],
    outboxes: list["queue.Queue[bytes | None]"],
    in_streams: list[IO[bytes]],
    out_streams: list[IO[bytes]],
    *,
    graceful: bool = False,
) -> set[int]:
    for outbox in outboxes:
        if not graceful:
            while not outbox.empty():
                with contextlib.suppress(Empty):
                    outbox.get_nowait()
        outbox.put(None)

    if graceful:
        deadline = monotonic() + 5.0
        for thread in senders:
            thread.join(timeout=max(0.0, deadline - monotonic()))
        wait_deadline = monotonic() + _GRACEFUL_SHUTDOWN_SEC
        for proc in procs:
            if proc.poll() is None:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=max(0.0, wait_deadline - monotonic()))

    alive = [(i, p) for i, p in enumerate(procs) if p.poll() is None]
    terminated: set[int] = set()
    for i, proc in alive:
        terminated.add(i)
        with contextlib.suppress(OSError):
            proc.terminate()
    term_deadline = monotonic() + 1.0
    for _, proc in alive:
        if proc.poll() is None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=max(0.0, term_deadline - monotonic()))
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                proc.wait(timeout=0.5)

    for thread in (*senders, *readers):
        thread.join(timeout=1.0)
    for thread, stream in (
        *zip(senders, in_streams, strict=False),
        *zip(readers, out_streams, strict=False),
    ):
        if stream is not None and not thread.is_alive():
            with contextlib.suppress(OSError, ValueError):
                stream.close()
    return terminated


def _raise_worker_exit_error(idx: int, exitcode: int | None) -> None:
    if exitcode == QUERY_SCRIPT_CANCELED_EXIT_CODE:
        raise QueryScriptCancelError("UDF execution was canceled by the user.")
    if exitcode == QUERY_SCRIPT_ABORTED_EXIT_CODE:
        raise QueryScriptAbortError("UDF execution aborted: job already terminated.")
    raise RuntimeError(
        f"UDF Execution Failed! Exit code: {exitcode} "
        f"(Worker-UDF-{idx} exited unexpectedly)"
    )


def run_coordinator_udf(  # noqa: C901, PLR0912, PLR0915
    catalog: "Catalog",
    udf: "UDFAdapter",
    table: "Table",
    query: "Select",
    udf_fields: Sequence[str],
    batching: BatchingStrategy,
    processes: bool | int,
    *,
    cache: bool = False,
    rows_total: int = 0,
    batch_size: int | None = None,
    parts: "Table | None" = None,
    min_task_size: int | None = None,
    download_cb: Callback = DEFAULT_CALLBACK,
    processed_cb: Callback = DEFAULT_CALLBACK,
    generated_cb: Callback = DEFAULT_CALLBACK,
) -> None:
    """Run local parallel UDF workers with coordinator-only DB ownership."""
    from datachain.query.dispatch import (
        FAILED_STATUS,
        FINISHED_STATUS,
        NOTIFY_STATUS,
        OK_STATUS,
        STOP_SIGNAL,
        UDF_TASKS_PER_PROCESS,
        get_n_workers_from_arg,
    )

    warehouse = catalog.warehouse
    n_workers = get_n_workers_from_arg(None if processes is True else processes)
    if not batching.is_batching and rows_total > 0:
        n_workers = min(n_workers, rows_total)
    if n_workers <= 1:
        run_local_udf(
            catalog,
            udf,
            table,
            query,
            udf_fields,
            batching,
            cache=cache,
            batch_size=batch_size,
            parts=parts,
            download_cb=download_cb,
            processed_cb=processed_cb,
            generated_cb=generated_cb,
        )
        return

    base_spec = {
        "udf_data": filtered_cloudpickle_dumps(udf),
        "catalog_init": catalog.get_init_params(),
        "allows_local_storage": catalog._allows_local_storage(),
        "ro_metastore": _describe_ro_metastore(catalog.metastore),
        "ro_warehouse": _describe_ro_warehouse(warehouse, catalog.metastore),
        "row_codecs": _build_worker_row_codecs(warehouse, udf),
        "udf_fields": list(udf_fields),
        "cache": cache,
        "batch_size": batch_size,
        "table_name": table.name,
        "has_parts": parts is not None,
    }
    base_spec_bytes = filtered_cloudpickle_dumps(base_spec)
    writer_nos = [
        warehouse.claim_writer_no(parts) if parts is not None else i
        for i in range(n_workers)
    ]

    rows_per_item = batching.count if isinstance(batching, Batch) else 1
    min_rows = max(rows_per_item, min_task_size or 1)
    if isinstance(batching, Batch):
        min_rows = -(-min_rows // rows_per_item) * rows_per_item
    target_rows = min(
        rows_total // max(1, n_workers * UDF_TASKS_PER_PROCESS), DEFAULT_BATCH_SIZE
    )
    task_rows = max(target_rows, min_rows)

    inbox: queue.Queue[tuple[int, Any]] = queue.Queue()
    procs: list[subprocess.Popen[bytes]] = []
    readers: list[threading.Thread] = []
    senders: list[threading.Thread] = []
    outboxes: list[queue.Queue[bytes | None]] = []
    in_streams: list[IO[bytes]] = []
    out_streams: list[IO[bytes]] = []
    cmd, worker_env = _worker_command_and_env()
    graceful = False

    def send_frame(idx: int, payload: bytes) -> None:
        outboxes[idx].put(payload)

    def send_to(idx: int, msg: Any) -> None:
        send_frame(idx, pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL))

    def _pump_sender(stream: IO[bytes], outbox: "queue.Queue[bytes | None]") -> None:
        try:
            while (frame := outbox.get()) is not None:
                _write_frame(stream, frame)
        except (BrokenPipeError, OSError, ValueError):
            pass
        finally:
            with contextlib.suppress(OSError, ValueError):
                stream.close()

    def _pump_reader(idx: int, stream: IO[bytes]) -> None:
        try:
            while (raw := _read_frame(stream)) is not None:
                inbox.put((idx, pickle.loads(raw)))  # noqa: S301
        except BaseException as err:  # noqa: BLE001
            inbox.put((idx, _build_failure_msg(err)))
        finally:
            with contextlib.suppress(OSError, ValueError):
                stream.close()
            inbox.put((idx, _EOF))

    raw_inputs = batching(
        partial(
            warehouse.dataset_select_paginated, page_size=DEFAULT_COORDINATOR_PAGE_SIZE
        ),
        query,
    )
    tasks = batch_input_items(
        raw_inputs,
        max_rows=task_rows,
        max_bytes=DEFAULT_INPUT_BATCH_MAX_BYTES,
        is_batching=batching.is_batching,
    )

    try:
        for i in range(n_workers):
            proc, to_worker, from_worker = _spawn_worker_proc(cmd, worker_env)
            outbox: queue.Queue[bytes | None] = queue.Queue()
            procs.append(proc)
            in_streams.append(to_worker)
            out_streams.append(from_worker)
            outboxes.append(outbox)
            readers.append(_start_daemon(_pump_reader, i, from_worker))
            senders.append(_start_daemon(_pump_sender, to_worker, outbox))

        for i in range(n_workers):
            send_frame(i, base_spec_bytes)
            send_frame(
                i, pickle.dumps((i, writer_nos[i]), protocol=pickle.HIGHEST_PROTOCOL)
            )

        stopped: set[int] = set()

        def feed(idx: int) -> None:
            if idx in stopped:
                return
            if (batch := next(tasks, None)) is not None:
                send_to(idx, (_TASK_MSG, batch))
            else:
                stopped.add(idx)
                send_to(idx, (STOP_SIGNAL,))

        with contextlib.closing(raw_inputs):
            for i in range(n_workers):
                feed(i)

            active = set(range(n_workers))
            last_poll = monotonic()
            while active:
                try:
                    idx, msg = inbox.get(timeout=0.1)
                except Empty:
                    idx, msg = -1, None

                now = monotonic()
                if msg is None or now - last_poll >= 0.1:
                    last_poll = now
                    for w in active:
                        rc = procs[w].poll()
                        if rc is not None and readers[w].is_alive():
                            readers[w].join(_EXIT_DRAIN_GRACE_SEC)
                            if readers[w].is_alive():
                                _raise_worker_exit_error(w, rc)

                if msg is None:
                    continue

                if msg is _EOF:
                    if idx in active:
                        try:
                            exitcode: int | None = procs[idx].wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            exitcode = procs[idx].poll()
                        if exitcode is None:
                            raise RuntimeError(
                                f"UDF Execution Failed! Worker-UDF-{idx} "
                                "closed output stream unexpectedly"
                            )
                        _raise_worker_exit_error(idx, exitcode)
                    continue

                kind = msg[0]
                if kind == _BLOCK_MSG:
                    _, cols, rows, ledger = msg
                    warehouse.insert_block(table, cols, rows, parts, ledger)
                    send_to(idx, (_ACK_MSG,))
                elif kind == _ARROW_MSG:
                    warehouse.insert_arrow(table, _ipc_to_arrow_batch(msg[1]))
                    send_to(idx, (_ACK_MSG,))
                elif kind == _MIGRATE_LEGACY_MSG:
                    _, ns_name, proj_name, ds_name, version = msg
                    try:
                        ensure_migrated = getattr(
                            warehouse, "_ensure_legacy_migrated", None
                        )
                        if callable(ensure_migrated):
                            from datachain.error import DatasetNotFoundError

                            with contextlib.suppress(DatasetNotFoundError):
                                ds = catalog.metastore.get_dataset(
                                    ds_name,
                                    namespace_name=ns_name,
                                    project_name=proj_name,
                                    versions=[version],
                                    include_incomplete=False,
                                )
                                ensure_migrated(ds, version)
                        send_to(idx, (_MIGRATE_RES_MSG, None))
                    except Exception as err:  # noqa: BLE001
                        send_to(idx, (_MIGRATE_RES_MSG, _format_exc_msg(err)))
                elif kind == OK_STATUS:
                    _apply_stats(msg[1], download_cb, processed_cb, generated_cb)
                    if idx in stopped:
                        raise RuntimeError(
                            f"Worker-UDF-{idx} acknowledged task after STOP"
                        )
                    feed(idx)
                elif kind == NOTIFY_STATUS:
                    _apply_stats(msg[1], download_cb, processed_cb, generated_cb)
                elif kind == FINISHED_STATUS:
                    _apply_stats(msg[1], download_cb, processed_cb, generated_cb)
                    if idx not in stopped:
                        raise RuntimeError(
                            f"Worker-UDF-{idx} reported FINISHED before STOP"
                        )
                    active.discard(idx)
                elif kind == FAILED_STATUS:
                    _, exc_type_name, exc_msg, tb, counts, exc_payload = msg
                    _apply_stats(counts, download_cb, processed_cb, generated_cb)
                    if tb:
                        sys.stderr.write(tb)
                        sys.stderr.flush()
                    exc: BaseException | None = None
                    if exc_payload is not None:
                        try:
                            loaded = pickle.loads(exc_payload)  # noqa: S301
                            if isinstance(loaded, BaseException):
                                exc = loaded
                        except Exception:  # noqa: BLE001
                            exc = None
                    if exc is None:
                        exc = RuntimeError(f"{exc_type_name}: {exc_msg}")
                    if (
                        isinstance(exc, KeyboardInterrupt)
                        or exc_type_name == "KeyboardInterrupt"
                    ):
                        code = 3221225786 if sys.platform == "win32" else -signal.SIGINT
                        raise RuntimeError(
                            f"UDF Execution Failed! Exit code: {code}"
                        ) from exc
                    detail = _format_exc_msg(exc)
                    raise RuntimeError(
                        f"UDF Execution Failed! Exit code: 1: {detail}"
                    ) from exc
            graceful = True
    finally:
        terminated = _shutdown_worker_procs(
            procs,
            readers,
            senders,
            outboxes,
            in_streams,
            out_streams,
            graceful=graceful,
        )

    for i, proc in enumerate(procs):
        if (rc := proc.poll()) != 0 and not (
            i in terminated
            and (sys.platform == "win32" or rc in (-signal.SIGTERM, -signal.SIGKILL))
        ):
            _raise_worker_exit_error(i, rc)
