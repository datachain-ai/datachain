import logging
import os
import sys
import traceback
from multiprocessing import freeze_support
from typing import TYPE_CHECKING

from datachain.cli.utils import get_logging_level
from datachain.lazy import lazy_exports

from .parser import get_parser

if TYPE_CHECKING:
    from datachain.studio import (  # noqa: F401
        process_auth_cli_args,
        process_jobs_args,
        process_pipeline_args,
    )

    from .commands.bucket import bucket_status_cmd  # noqa: F401
    from .commands.datasets import (  # noqa: F401
        describe_dataset_cmd,
        edit_dataset,
        list_datasets,
        register_dataset_cmd,
        rm_dataset,
    )
    from .commands.du import du  # noqa: F401
    from .commands.index import index  # noqa: F401
    from .commands.ls import ls  # noqa: F401
    from .commands.misc import clear_cache, completion, garbage_collect  # noqa: F401
    from .commands.show import show  # noqa: F401
    from .commands.skill import (  # noqa: F401
        install_skills,
        list_skills,
        uninstall_skills,
    )

_LAZY = {
    "bucket_status_cmd": "datachain.cli.commands.bucket:bucket_status_cmd",
    "clear_cache": "datachain.cli.commands.misc:clear_cache",
    "completion": "datachain.cli.commands.misc:completion",
    "describe_dataset_cmd": "datachain.cli.commands.datasets:describe_dataset_cmd",
    "du": "datachain.cli.commands.du:du",
    "edit_dataset": "datachain.cli.commands.datasets:edit_dataset",
    "garbage_collect": "datachain.cli.commands.misc:garbage_collect",
    "index": "datachain.cli.commands.index:index",
    "install_skills": "datachain.cli.commands.skill:install_skills",
    "list_datasets": "datachain.cli.commands.datasets:list_datasets",
    "list_skills": "datachain.cli.commands.skill:list_skills",
    "ls": "datachain.cli.commands.ls:ls",
    "process_auth_cli_args": "datachain.studio:process_auth_cli_args",
    "process_jobs_args": "datachain.studio:process_jobs_args",
    "process_pipeline_args": "datachain.studio:process_pipeline_args",
    "register_dataset_cmd": "datachain.cli.commands.datasets:register_dataset_cmd",
    "rm_dataset": "datachain.cli.commands.datasets:rm_dataset",
    "show": "datachain.cli.commands.show:show",
    "uninstall_skills": "datachain.cli.commands.skill:uninstall_skills",
}

lazy_exports(globals(), _LAZY)
_cli = sys.modules[__name__]

logger = logging.getLogger("datachain")

COMMANDS_WITHOUT_CATALOG = frozenset(
    {"auth", "bucket", "completion", "job", "ls", "skill"}
)


def main(argv: list[str] | None = None) -> int:
    # Required for Windows multiprocessing support
    freeze_support()

    parser = get_parser()
    args = parser.parse_args(argv)

    if args.command == "internal-run-udf":
        return handle_udf()
    if args.command == "internal-run-udf-worker":
        return handle_udf_runner()

    if (help_parser := parser.missing_command_parser(args)) is not None:
        if sys.version_info[:2] == (3, 14) and not sys.stderr.isatty():
            # Python 3.14 argparse picks colors by stdout, even for stderr.
            help_parser.color = False
        help_parser.print_help(sys.stderr)
        return 1

    logger.addHandler(logging.StreamHandler())
    logging_level = get_logging_level(args)
    logger.setLevel(logging_level)

    client_config = (
        {
            "anon": args.anon,
        }
        if getattr(args, "anon", False)
        else {}
    )

    if args.debug_sql:
        # This also sets this environment variable for any subprocesses
        os.environ["DEBUG_SHOW_SQL_QUERIES"] = "True"

    error = None

    catalog = None
    try:
        if args.command not in COMMANDS_WITHOUT_CATALOG:
            from datachain.catalog import get_catalog

            catalog = get_catalog(client_config=client_config)
        return handle_command(args, catalog, client_config)
    except BrokenPipeError as exc:
        error, return_code = handle_broken_pipe_error(exc)
        return return_code
    except (KeyboardInterrupt, Exception) as exc:  # noqa: BLE001
        error, return_code = handle_general_exception(exc, args, logging_level)
        return return_code
    finally:
        if catalog is not None:
            try:
                catalog.close()
            except Exception:
                logger.exception("Failed to close catalog")
        from datachain.telemetry import telemetry

        telemetry.send_cli_call(args.command, error=error)


def handle_command(args, catalog, client_config) -> int:
    """Handle the different CLI commands."""
    command_handlers = {
        "bucket": lambda: handle_bucket_command(args, client_config),
        "cp": lambda: handle_cp_command(args, catalog),
        "clone": lambda: handle_clone_command(args, catalog),
        "dataset": lambda: handle_dataset_command(args, catalog),
        "ds": lambda: handle_dataset_command(args, catalog),
        "ls": lambda: handle_ls_command(args, client_config),
        "show": lambda: handle_show_command(args, catalog),
        "du": lambda: handle_du_command(args, catalog, client_config),
        "find": lambda: handle_find_command(args, catalog),
        "index": lambda: handle_index_command(args, catalog),
        "completion": lambda: handle_completion_command(args),
        "clear-cache": lambda: _cli.clear_cache(catalog),
        "gc": lambda: _cli.garbage_collect(catalog, checkpoint_ttl=args.checkpoint_ttl),
        "auth": lambda: _cli.process_auth_cli_args(args),
        "job": lambda: _cli.process_jobs_args(args),
        "pipeline": lambda: _cli.process_pipeline_args(args, catalog),
        "skill": lambda: handle_skill_command(args),
    }

    handler = command_handlers.get(args.command)
    if handler:
        return_code = handler()
        if return_code is None:
            return 0
        return return_code
    print(f"invalid command: {args.command}", file=sys.stderr)
    return 1


def handle_bucket_command(args, client_config) -> int:
    if args.bucket_cmd == "status":
        cfg = dict(client_config)
        if getattr(args, "account_name", None):
            cfg["account_name"] = args.account_name
        return _cli.bucket_status_cmd(args.uri, client_config=cfg)
    raise NotImplementedError(f"Unexpected bucket subcommand: {args.bucket_cmd}")


def handle_cp_command(args, catalog):
    catalog.cp(
        args.sources,
        args.output,
        force=bool(args.force),
        update=bool(args.update),
        recursive=bool(args.recursive),
        no_glob=args.no_glob,
    )


def handle_clone_command(args, catalog):
    catalog.clone(
        args.sources,
        args.output,
        force=bool(args.force),
        update=bool(args.update),
        recursive=bool(args.recursive),
        no_glob=args.no_glob,
        no_cp=args.no_cp,
    )


def handle_dataset_command(args, catalog):
    dataset_commands = {
        "describe": lambda: _cli.describe_dataset_cmd(
            catalog,
            args.name,
            json_output=args.json_output,
            studio=args.studio,
        ),
        "register": lambda: _cli.register_dataset_cmd(
            catalog,
            args.name,
            args.uris,
            version=args.version,
            format=args.format,
            description=args.description,
            attrs=args.attrs,
            update_version=args.update_version,
            delimiter=args.delimiter,
            lance_version=args.lance_version,
            recursive=args.recursive,
            anon=bool(getattr(args, "anon", False)),
        ),
        "pull": lambda: catalog.pull_dataset(
            args.dataset,
            args.output,
            local_ds_name=args.local_name,
            local_ds_version=args.local_version,
            cp=args.cp,
            force=bool(args.force),
        ),
        "edit": lambda: _cli.edit_dataset(
            catalog,
            args.name,
            new_name=args.new_name,
            description=args.description,
            attrs=args.attrs,
            team=args.team,
        ),
        "ls": lambda: _cli.list_datasets(
            catalog=catalog,
            studio=args.studio,
            local=args.local,
            all=args.all,
            team=args.team,
            latest_only=not args.versions,
            name=args.name,
            include_removed=args.include_removed,
        ),
        "rm": lambda: _cli.rm_dataset(
            catalog,
            args.name,
            version=args.version,
            force=args.force,
            studio=args.studio,
            team=args.team,
        ),
        "remove": lambda: _cli.rm_dataset(
            catalog,
            args.name,
            version=args.version,
            force=args.force,
            studio=args.studio,
            team=args.team,
        ),
    }

    return dataset_commands[args.datasets_cmd]()


def handle_ls_command(args, client_config):
    _cli.ls(
        args.sources,
        long=bool(args.long),
        studio=args.studio,
        local=args.local,
        all=args.all,
        team=args.team,
        update=bool(args.update),
        client_config=client_config,
    )


def handle_show_command(args, catalog):
    _cli.show(
        catalog,
        args.name,
        args.version,
        limit=args.limit,
        offset=args.offset,
        columns=args.columns,
        no_collapse=args.no_collapse,
        schema=args.schema,
        include_hidden=args.hidden,
        script=args.script,
    )


def handle_du_command(args, catalog, client_config):
    _cli.du(
        catalog,
        args.sources,
        show_bytes=args.bytes,
        depth=args.depth,
        si=args.si,
        update=bool(args.update),
        client_config=client_config,
    )


def handle_find_command(args, catalog):
    results_found = False
    for result in catalog.find(
        args.sources,
        update=bool(args.update),
        names=args.name,
        inames=args.iname,
        paths=args.path,
        ipaths=args.ipath,
        size=args.size,
        typ=args.type,
        columns=args.columns,
    ):
        print(result)
        results_found = True
    if not results_found:
        print("No results")


def handle_index_command(args, catalog):
    _cli.index(
        catalog,
        args.sources,
        update=bool(args.update),
    )


def handle_skill_command(args):
    skill_commands = {
        "install": lambda: _cli.install_skills(
            skills=args.skills,
            target=args.target,
            local=args.local,
        ),
        "uninstall": lambda: _cli.uninstall_skills(
            skills=args.skills,
            target=args.target,
            local=args.local,
        ),
        "list": lambda: _cli.list_skills(),  # noqa: PLW0108
    }

    return skill_commands[args.skill_cmd]()


def handle_completion_command(args):
    print(_cli.completion(args.shell))


def handle_broken_pipe_error(exc):
    # Python flushes standard streams on exit; redirect remaining output
    # to devnull to avoid another BrokenPipeError at shutdown
    # See: https://docs.python.org/3/library/signal.html#note-on-sigpipe
    error = str(exc)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, sys.stdout.fileno())
    return error, 141  # 128 + 13 (SIGPIPE)


def handle_general_exception(exc, args, logging_level):
    error = str(exc)
    if isinstance(exc, KeyboardInterrupt):
        msg = "Operation cancelled by the user"
    else:
        msg = str(exc)
    print("Error:", msg, file=sys.stderr)
    if logging_level <= logging.DEBUG:
        traceback.print_exception(
            type(exc),
            exc,
            exc.__traceback__,
            file=sys.stderr,
        )
    if args.pdb:
        import pdb  # noqa: T100

        pdb.post_mortem()
    return error, 1


def handle_udf() -> int:
    from datachain.query.dispatch import udf_entrypoint

    return udf_entrypoint()


def handle_udf_runner() -> int:
    from datachain.query.dispatch import udf_worker_entrypoint

    return udf_worker_entrypoint()
