import argparse
import io
import logging
import sys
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
    assert args.bucket_cmd == "status"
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


@pytest.mark.parametrize(
    "command,subcommands",
    [
        ("dataset", {"pull", "edit", "ls", "describe", "rm"}),
        ("", {"auth", "bucket", "dataset", "job", "pipeline", "skill"}),
        ("bucket", {"status"}),
    ],
)
def test_help_lists_subcommands(capsys, monkeypatch, command, subcommands):
    monkeypatch.setenv("PYTHON_COLORS", "0")
    with pytest.raises(SystemExit) as exc:
        get_parser().parse_args([*command.split(), "--help"])
    assert exc.value.code == 0
    listed = {
        line.split()[0]
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("    ") and line[4:5].strip()
    }
    assert subcommands <= listed


@pytest.mark.parametrize(
    "command",
    ["", "dataset", "ds", "ds --anon", "bucket", "skill", "job", "pipeline", "auth"],
)
def test_command_without_subcommand_prints_its_help(
    capsys, monkeypatch, tmp_path, command
):
    args = command.split()
    monkeypatch.setenv("PYTHON_COLORS", "0")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main([*args, "--help"])
    assert exc.value.code == 0
    help_output = capsys.readouterr()
    assert main(args) == 1
    output = capsys.readouterr()
    assert (help_output.err, output.out) == ("", "")
    assert output.err == help_output.out
    assert list(tmp_path.iterdir()) == []


def test_command_without_subcommand_keeps_help_uncolored_when_only_stdout_is_a_terminal(
    capsys, monkeypatch
):
    class FakeTTY(io.StringIO):
        def isatty(self) -> bool:
            return True

    for name in ("PYTHON_COLORS", "NO_COLOR", "FORCE_COLOR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TERM", "xterm")
    if sys.platform == "win32" and sys.version_info >= (3, 14):
        monkeypatch.setattr("nt._supports_virtual_terminal", lambda: True)

    tty = FakeTTY()
    monkeypatch.setattr(sys, "stdout", tty)

    assert main(["bucket"]) == 1
    assert tty.getvalue() == ""
    err = capsys.readouterr().err
    assert "Available Commands:" in err
    assert "\x1b[" not in err

    with pytest.raises(SystemExit) as exc:
        main(["bucket", "--help"])
    assert exc.value.code == 0
    assert capsys.readouterr().err == ""
    help_out = tty.getvalue()
    assert "Available Commands:" in help_out
    if sys.version_info >= (3, 14):
        assert "\x1b[" in help_out


def test_add_subparsers_honors_caller_overrides(monkeypatch):
    monkeypatch.setenv("PYTHON_COLORS", "0")

    parser = ArgumentParser(prog="app")
    assert parser.subcommands is None
    sub = parser.add_subparsers(dest="cmd", metavar="ACTION")
    sub.add_parser("run", help="Run")
    assert parser.subcommands is sub
    assert sub.help == "Use `app ACTION --help` for command-specific help"
    assert "Available Commands:" in parser.format_help()

    default_metavar = ArgumentParser(prog="app")
    default_sub = default_metavar.add_subparsers(dest="cmd", metavar=None)
    default_sub.add_parser("run")
    assert default_sub.help == "Use `app COMMAND --help` for command-specific help"

    custom = ArgumentParser(prog="app")
    custom_sub = custom.add_subparsers(
        dest="cmd", title="Operations", metavar="OP", help="Pick an operation"
    )
    custom_sub.add_parser("run")
    assert (custom_sub.metavar, custom_sub.help) == ("OP", "Pick an operation")
    custom_help = custom.format_help()
    assert "Operations:" in custom_help
    assert "Available Commands:" not in custom_help


def test_missing_subcommand_parser():
    parser = ArgumentParser(prog="app")
    parser.add_subparsers(dest="cmd").add_parser("run")
    assert parser.missing_subcommand_parser(parser.parse_args(["run"])) is None
    assert parser.missing_subcommand_parser(parser.parse_args([])) is parser

    plain_leaf = ArgumentParser(prog="app")
    plain_leaf.add_subparsers(
        dest="cmd", parser_class=argparse.ArgumentParser
    ).add_parser("run")
    assert plain_leaf.missing_subcommand_parser(plain_leaf.parse_args(["run"])) is None

    no_dest = ArgumentParser(prog="app")
    no_dest.add_subparsers().add_parser("run")
    with pytest.raises(RuntimeError, match="must set dest"):
        no_dest.missing_subcommand_parser(no_dest.parse_args([]))
