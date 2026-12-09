from argparse import SUPPRESS

from datachain.cli.parser.utils import CustomHelpFormatter


def add_auth_parser(subparsers, parent_parser) -> None:
    from dvc_studio_client.auth import AVAILABLE_ROLES, AVAILABLE_SCOPES

    auth_help = "Manage Studio authentication"
    auth_description = "Manage authentication and settings for Studio. "

    auth_parser = subparsers.add_parser(
        "auth",
        parents=[parent_parser],
        description=auth_description,
        help=auth_help,
        formatter_class=CustomHelpFormatter,
    )
    auth_subparser = auth_parser.add_subparsers(
        dest="cmd",
        help="Use `datachain auth CMD --help` to display command-specific help",
    )

    auth_login_help = "Authenticate with Studio"
    auth_login_description = (
        "Authenticate with Studio using default scopes. "
        "A random name will be assigned if the token name is not specified."
    )

    allowed_scopes = ", ".join(AVAILABLE_SCOPES)
    login_parser = auth_subparser.add_parser(
        "login",
        parents=[parent_parser],
        description=auth_login_description,
        help=auth_login_help,
        formatter_class=CustomHelpFormatter,
    )

    login_parser.add_argument(
        "-H",
        "--hostname",
        action="store",
        default=None,
        help="Hostname of a self-hosted Studio instance",
    )
    login_parser.add_argument(
        "-s",
        "--scopes",
        action="store",
        default=None,
        help=(
            "Comma-separated authentication token scopes. "
            f"Allowed scopes: {allowed_scopes} (default: all)"
        ),
    )
    login_parser.add_argument(
        "--role",
        choices=AVAILABLE_ROLES,
        type=str.lower,
        default=None,
        help=(
            "Access level for the token's scopes: up to this role, limited by "
            "your role in each team (default: admin)"
        ),
    )

    login_parser.add_argument(
        "-n",
        "--name",
        action="store",
        default=None,
        help="Authentication token name (shown in Studio profile)",
    )

    login_parser.add_argument(
        "--no-open",
        action="store_true",
        default=False,
        help="Use code-based authentication without browser",
    )
    # No longer supported; kept to fail with a hint.
    login_parser.add_argument("--local", action="store_true", help=SUPPRESS)

    login_parser.add_argument(
        "--team",
        action="append",
        help="Create a token for this team, used only for it (can specify multiple)",
    )

    # Expiration arguments
    login_parser.add_argument(
        "--expires-in",
        type=int,
        default=365,
        help="Token expiration in days (default: 365)",
    )

    auth_logout_help = "Log out from Studio"
    auth_logout_description = (
        "Revoke and remove the Studio token saved without --team. With --team, "
        "the token for that team instead; with --all, every token for the Studio."
    )

    logout_parser = auth_subparser.add_parser(
        "logout",
        parents=[parent_parser],
        description=auth_logout_description,
        help=auth_logout_help,
        formatter_class=CustomHelpFormatter,
    )
    # No longer supported; kept to fail with a hint.
    logout_parser.add_argument("--local", action="store_true", help=SUPPRESS)
    logout_tokens = logout_parser.add_mutually_exclusive_group()
    logout_tokens.add_argument(
        "--team",
        action="store",
        default=None,
        help="Remove the token for this team instead of the one saved without --team",
    )
    logout_tokens.add_argument(
        "--all",
        action="store_true",
        default=False,
        help="Remove every token for the Studio, saved with or without --team",
    )
    logout_parser.add_argument(
        "-H",
        "--hostname",
        action="store",
        default=None,
        help="Hostname of a self-hosted Studio instance (default: the one in use)",
    )

    auth_team_help = "Set or show default team for Studio operations"
    auth_team_description = (
        "Set or show the default team for Studio operations. "
        "This will be used globally by default. "
        "Use --local to set the team locally for the current project. "
        "If no team name is provided, the default team will be shown. "
        'An empty name ("") turns the default team off, so logins don\'t set one.'
    )

    team_parser = auth_subparser.add_parser(
        "team",
        parents=[parent_parser],
        description=auth_team_description,
        help=auth_team_help,
        formatter_class=CustomHelpFormatter,
    )
    team_parser.add_argument(
        "team_name",
        action="store",
        default=None,
        nargs="?",
        help='Name of the team to set as default, or "" to turn it off',
    )
    team_parser.add_argument(
        "--local",
        action="store_true",
        default=False,
        help="Set team locally for the current project",
    )

    auth_token_help = "View Studio authentication token"  # noqa: S105
    auth_token_description = (
        "Display the token DataChain uses for the default team or --team."  # noqa: S105
    )

    token_parser = auth_subparser.add_parser(
        "token",
        parents=[parent_parser],
        description=auth_token_description,
        help=auth_token_help,
        formatter_class=CustomHelpFormatter,
    )
    token_parser.add_argument(
        "--team",
        action="store",
        default=None,
        help="Show the token used for this team instead of the default team",
    )

    auth_list_help = "List saved Studio tokens"
    auth_list_description = "List the saved Studio tokens."

    auth_subparser.add_parser(
        "list",
        parents=[parent_parser],
        description=auth_list_description,
        help=auth_list_help,
        formatter_class=CustomHelpFormatter,
    )
