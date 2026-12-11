import logging

import pytest

import datachain as dc
from datachain.cli import main
from datachain.error import DataChainError
from datachain.telemetry import telemetry


def test_is_enabled():
    assert not telemetry.is_enabled()


def test_read_storage_sends_listing_source_without_uri(mocker, tmp_dir, test_session):
    send = mocker.patch.object(telemetry, "send_event_once")
    dc.read_storage(tmp_dir.as_uri(), session=test_session)
    send.assert_called_once_with("class", "datachain_init", source="listing")


def test_read_values_sends_temp_source(mocker, test_session):
    send = mocker.patch.object(telemetry, "send_event_once")
    dc.read_values(value=[1], session=test_session)
    send.assert_called_once_with("class", "datachain_init", source="temp")


def test_read_dataset_with_version_sends_dataset_source_without_name_or_version(
    mocker, test_session
):
    dc.read_values(value=[1], session=test_session).save("animals")
    send = mocker.patch.object(telemetry, "send_event_once")
    dc.read_dataset("animals", version="1.0.0", session=test_session)
    send.assert_called_once_with("class", "datachain_init", source="dataset")


@pytest.fixture(
    params=[
        PermissionError("telemetry config is read-only"),
        NotImplementedError("unsupported OS"),
    ]
)
def failing_telemetry(request, mocker):
    mocker.patch.object(telemetry, "_event_sent", False)
    return mocker.patch(
        "iterative_telemetry.IterativeTelemetryLogger.send",
        side_effect=request.param,
    )


def test_telemetry_error_does_not_break_api_call(
    failing_telemetry, test_session, caplog
):
    caplog.set_level(logging.DEBUG, logger="datachain.telemetry")
    chain = dc.read_values(value=[1, 2], session=test_session)
    assert sorted(chain.to_values("value")) == [1, 2]
    dc.read_values(value=[3], session=test_session)
    failing_telemetry.assert_called_once()
    assert "Failed to send telemetry" in caplog.text


@pytest.fixture
def cli_logger(monkeypatch):
    logger = logging.getLogger("datachain")
    monkeypatch.setattr(logger, "handlers", logger.handlers.copy())
    level = logger.level
    yield
    logger.setLevel(level)


@pytest.mark.parametrize(
    "command_error,exit_code", [(None, 0), (DataChainError("command failed"), 1)]
)
def test_telemetry_error_keeps_cli_exit_code(
    failing_telemetry, mocker, cli_logger, command_error, exit_code
):
    mocker.patch("datachain.catalog.get_catalog")
    mocker.patch(
        "datachain.cli.handle_command", return_value=0, side_effect=command_error
    )
    assert main(["dataset", "ls"]) == exit_code
    failing_telemetry.assert_called_once()
