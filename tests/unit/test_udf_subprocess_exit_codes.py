import sys
from unittest.mock import patch

import pytest

import datachain as dc
from datachain.catalog import (
    QUERY_SCRIPT_ABORTED_EXIT_CODE,
    QUERY_SCRIPT_CANCELED_EXIT_CODE,
)
from datachain.error import QueryScriptAbortError, QueryScriptCancelError
from datachain.query.dispatch import _raise_worker_exit_error, _worker_command_and_env


def _build_parallel_chain(session):
    def identity(x: int) -> int:
        return x

    return (
        dc.read_values(x=list(range(5)), session=session)
        .settings(parallel=2)
        .map(identity, output={"result": int})
    )


def test_aborted_exit_code_causes_sys_exit(test_session_tmpfile, monkeypatch):
    monkeypatch.delenv("DATACHAIN_DISTRIBUTED", raising=False)
    chain = _build_parallel_chain(test_session_tmpfile)

    with patch(
        "datachain.query.dispatch.run_coordinator_udf",
        side_effect=lambda *a, **kw: _raise_worker_exit_error(
            0, QUERY_SCRIPT_ABORTED_EXIT_CODE
        ),
    ):
        with pytest.raises(SystemExit) as exc_info:
            chain.to_list()

    assert exc_info.value.code == QUERY_SCRIPT_ABORTED_EXIT_CODE


def test_canceled_exit_code_causes_sys_exit(test_session_tmpfile, monkeypatch):
    monkeypatch.delenv("DATACHAIN_DISTRIBUTED", raising=False)
    chain = _build_parallel_chain(test_session_tmpfile)

    with patch(
        "datachain.query.dispatch.run_coordinator_udf",
        side_effect=lambda *a, **kw: _raise_worker_exit_error(
            0, QUERY_SCRIPT_CANCELED_EXIT_CODE
        ),
    ):
        with pytest.raises(SystemExit) as exc_info:
            chain.to_list()

    assert exc_info.value.code == QUERY_SCRIPT_CANCELED_EXIT_CODE


def test_unknown_exit_code_raises_runtime_error(test_session_tmpfile, monkeypatch):
    monkeypatch.delenv("DATACHAIN_DISTRIBUTED", raising=False)
    chain = _build_parallel_chain(test_session_tmpfile)

    with patch(
        "datachain.query.dispatch.run_coordinator_udf",
        side_effect=lambda *a, **kw: _raise_worker_exit_error(0, 42),
    ):
        with pytest.raises(RuntimeError, match="UDF Execution Failed! Exit code: 42"):
            chain.to_list()


def test_keyboard_interrupt_causes_cancel_sys_exit(test_session_tmpfile, monkeypatch):
    monkeypatch.delenv("DATACHAIN_DISTRIBUTED", raising=False)
    chain = _build_parallel_chain(test_session_tmpfile)

    with patch(
        "datachain.query.dispatch.run_coordinator_udf",
        side_effect=KeyboardInterrupt("simulated ctrl-c"),
    ):
        with pytest.raises(SystemExit) as exc_info:
            chain.to_list()

    assert exc_info.value.code == QUERY_SCRIPT_CANCELED_EXIT_CODE


@pytest.mark.parametrize("exc_cls", [QueryScriptAbortError, QueryScriptCancelError])
def test_exit_error_closes_warehouse(test_session_tmpfile, monkeypatch, exc_cls):
    monkeypatch.delenv("DATACHAIN_DISTRIBUTED", raising=False)
    chain = _build_parallel_chain(test_session_tmpfile)

    warehouse = test_session_tmpfile.catalog.warehouse
    original_close = warehouse.close
    close_called = False

    def tracking_close():
        nonlocal close_called
        close_called = True
        original_close()

    monkeypatch.setattr(warehouse, "close", tracking_close)

    with patch(
        "datachain.query.dispatch.run_coordinator_udf",
        side_effect=exc_cls("stopped"),
    ):
        with pytest.raises(SystemExit):
            chain.to_list()

    assert close_called


def test_coordinator_worker_keeps_caller_sys_path(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "path", [str(tmp_path / "scripts"), *sys.path[1:]])
    cmd, _ = _worker_command_and_env()
    assert repr(str(tmp_path / "scripts")) in cmd[2]
