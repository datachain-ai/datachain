import logging
from argparse import ArgumentTypeError

import pytest

from datachain.cli import get_logging_level, get_parser, main
from datachain.cli.parser.utils import CustomArgumentParser as ArgumentParser
from datachain.cli.parser.utils import find_columns_type
from datachain.cli.utils import CommaSeparatedArgs, determine_flavors


def test_find_columns_type():
    assert find_columns_type("") == ["path"]
    assert find_columns_type("du") == ["du"]
    assert find_columns_type("", default_colums_str="name") == ["name"]
    assert find_columns_type("du, name,PATH") == ["du", "name", "path"]

    with pytest.raises(ArgumentTypeError):
        find_columns_type("bogus")


def test_cli_parser():
    parser = get_parser()

    args = parser.parse_args(("ls", "s3://example-bucket/"))

    assert args.sources == ["s3://example-bucket/"]

    assert args.quiet == 0
    assert args.verbose == 0

    assert get_logging_level(args) == logging.INFO

    args = parser.parse_args(("ls", "s3://example-bucket/", "-vvv"))

    assert args.quiet == 0
    assert args.verbose == 3

    assert get_logging_level(args) == logging.DEBUG

    args = parser.parse_args(("ls", "s3://example-bucket/", "-q"))

    assert args.quiet == 1
    assert args.verbose == 0

    assert get_logging_level(args) == logging.CRITICAL


@pytest.mark.parametrize(
    "param,parsed",
    (
        ("p1", ["p1"]),
        ("p1,p2", ["p1", "p2"]),
    ),
)
def test_comma_separated_args(param, parsed):
    parser = ArgumentParser()
    parser.add_argument("--param", default=[], action=CommaSeparatedArgs)

    args = parser.parse_args(("--param", param))
    assert args.param == parsed


@pytest.mark.parametrize("param", (None, ""))
def test_comma_separated_args_error(param):
    parser = ArgumentParser()
    parser.add_argument("--param", default=[], action=CommaSeparatedArgs)

    cmd = ["--param"]
    if param:
        cmd.append(param)
    with pytest.raises(SystemExit):
        parser.parse_args(cmd)


def test_bucket_status_parser():
    parser = get_parser()
    args = parser.parse_args(("bucket", "status", "s3://my-bucket/"))
    assert args.command == "bucket"
    assert args.cmd == "status"
    assert args.uri == "s3://my-bucket/"


def test_bucket_status_account_name():
    parser = get_parser()
    args = parser.parse_args(
        ("bucket", "status", "--account-name", "myaccount", "az://my-container/")
    )
    assert args.account_name == "myaccount"
    assert args.uri == "az://my-container/"


def test_ls_flavor_defaults():
    parser = get_parser()
    args = parser.parse_args(("ls", "s3://example/"))
    assert args.local is False
    assert args.studio is False
    assert args.all is False


def test_datasets_ls_flavor_defaults():
    parser = get_parser()
    args = parser.parse_args(("dataset", "ls"))
    assert args.local is False
    assert args.studio is False
    assert args.all is False


@pytest.mark.parametrize(
    "studio,local,all,logged_in,expected",
    [
        # (show_local, show_studio). None: the login must not be checked.
        # No flags: local only.
        (False, False, False, None, (True, False)),
        # --all: both with a token for the team, local only without one.
        (False, False, True, True, (True, True)),
        (False, False, True, False, (True, False)),
        # --studio or --local: as given, and --all is cleared.
        (True, False, False, None, (False, True)),
        (False, True, False, None, (True, False)),
        (True, True, False, None, (True, True)),
        (True, False, True, None, (False, True)),
        (False, True, True, None, (True, False)),
        (True, True, True, None, (True, True)),
    ],
)
def test_determine_flavors(studio, local, all, logged_in, expected):
    def check_login():
        if logged_in is None:
            raise AssertionError("credentials read")
        return logged_in

    assert determine_flavors(studio, local, all, check_login) == expected


def test_dataset_describe_parser():
    args = get_parser().parse_args(("dataset", "describe", "labels@1.0.0", "--json"))
    assert (args.name, args.json_output) == ("labels@1.0.0", True)
    args = get_parser().parse_args(
        ("dataset", "describe", "dev.proj.labels", "--studio")
    )
    assert args.studio is True
    with pytest.raises(SystemExit):
        get_parser().parse_args(("dataset", "describe", "labels", "--version", "1.0.0"))


def test_dataset_help_lists_subcommands(capsys, monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    with pytest.raises(SystemExit) as exc:
        get_parser().parse_args(["dataset", "--help"])
    assert exc.value.code == 0
    listed = {
        line.split()[0]
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("    ")
    }
    assert {"pull", "edit", "ls", "describe", "rm"} <= listed


@pytest.mark.parametrize(
    "command,subcommand",
    [
        ("dataset", "pull"),
        ("ds", "pull"),
        ("bucket", "status"),
        ("skill", "install"),
        ("job", "run"),
        ("pipeline", "create"),
        ("auth", "login"),
    ],
)
def test_group_without_subcommand_prints_group_help(
    capsys, monkeypatch, tmp_path, command, subcommand
):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.chdir(tmp_path)
    assert main([command]) == 1
    err = capsys.readouterr().err
    listed = {line.split()[0] for line in err.splitlines() if line.startswith("    ")}
    assert "Available Commands:" in err
    assert subcommand in listed
    assert list(tmp_path.iterdir()) == []
