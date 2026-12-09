import asyncio
import contextlib
import json
import logging
import os
import random
import sys
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import dateparser
import requests
import tabulate

from datachain.catalog import get_catalog
from datachain.config import Config, ConfigLevel
from datachain.data_storage.job import JobQueryType, JobStatus
from datachain.dataset import (
    QUERY_DATASET_PREFIX,
    parse_dataset_name,
)
from datachain.error import DataChainError
from datachain.remote.credentials import (
    TOKEN_ENV,
    Login,
    add_login,
    config_url,
    conflicting_login,
    credentials_path,
    env_token_url,
    load_logins,
    normalize_url,
    remove_login,
    self_hosted,
)
from datachain.remote.studio import (
    StudioClient,
    get_studio_env_variable,
    get_studio_team,
    get_studio_url,
    reject_empty,
)
from datachain.utils import STUDIO_URL, flatten

logger = logging.getLogger("datachain")

if TYPE_CHECKING:
    from argparse import Namespace

    from datachain.catalog import Catalog

POST_LOGIN_MESSAGE = (
    "Once you've logged in, return here "
    "and you'll be ready to start using DataChain with Studio."
)
RECONNECT_MAX_ATTEMPTS = 15
RECONNECT_BACKOFF_BASE_SEC = 1
RECONNECT_BACKOFF_MAX_SEC = 60


def process_jobs_args(args: "Namespace"):
    if args.cmd is None:
        print(
            f"Use 'datachain {args.command} --help' to see available options",
            file=sys.stderr,
        )
        return 1

    if args.cmd == "run":
        return create_job(
            query_file=args.file,
            team_name=args.team,
            env_file=args.env_file,
            env=args.env,
            workers=args.workers,
            files=args.files,
            python_version=args.python_version,
            repository=args.repository,
            req=args.req,
            req_file=args.req_file,
            priority=args.priority,
            cluster=args.cluster,
            start_time=args.start_time,
            cron=args.cron,
            no_wait=args.no_wait,
            credentials_name=args.credentials_name,
            ignore_checkpoints=args.ignore_checkpoints,
            no_follow=args.no_follow,
        )

    if args.cmd == "cancel":
        return cancel_job(args.id, args.team)
    if args.cmd == "logs":
        return show_job_logs(args.id, args.team)

    if args.cmd == "ls":
        return list_jobs(args.status, args.team, args.limit, args.extended, args.json)

    if args.cmd == "clusters":
        return list_clusters(args.team, args.json)

    raise DataChainError(f"Unknown command '{args.cmd}'.")


def process_pipeline_args(args: "Namespace", catalog: "Catalog"):  # noqa: PLR0911
    if args.cmd is None:
        print(
            f"Use 'datachain {args.command} --help' to see available options",
            file=sys.stderr,
        )
        return 1

    if args.cmd == "create":
        return create_pipeline(
            catalog,
            args.datasets,
            args.team,
        )

    if args.cmd == "status":
        return get_pipeline_status(args.name, args.team)

    if args.cmd == "list":
        return list_pipelines(args.team, args.status, args.limit, args.search)

    if args.cmd == "pause":
        return pause_pipeline(args.name, args.team)
    if args.cmd == "resume":
        return resume_pipeline(args.name, args.team)

    if args.cmd == "remove-job":
        return remove_job_from_pipeline(
            name=args.name,
            job_id=args.job_id,
            team_name=args.team,
        )

    raise DataChainError(f"Unknown command '{args.cmd}'.")


def process_auth_cli_args(args: "Namespace"):
    if args.cmd is None:
        print(
            f"Use 'datachain {args.command} --help' to see available options",
            file=sys.stderr,
        )
        return 1

    if args.cmd in ("login", "logout") and args.local:
        raise DataChainError(
            "--local is no longer supported: Studio tokens are saved only in your "
            "config. Set the project's team with `datachain auth team <team> --local`."
        )
    if args.cmd == "login":
        return login(args)
    if args.cmd == "logout":
        return logout(args.team, args.hostname, args.all)
    if args.cmd == "token":
        return token(args.team)
    if args.cmd == "list":
        return list_logins()
    if args.cmd == "team":
        return set_team(args)
    raise DataChainError(f"Unknown command '{args.cmd}'.")


def _update_studio_config(level: ConfigLevel, **values: str | None) -> str:
    """Set keys in this level's `[studio]` section; None removes a key.

    The file is written only if something changed.
    """
    config = Config(level)
    conf = config.read()
    before = conf.as_string()
    studio = conf.get("studio", {})
    for key, value in values.items():
        if value is None:
            studio.pop(key, None)
        else:
            studio[key] = value
    if not studio:
        conf.pop("studio", None)
    elif "studio" not in conf:
        conf["studio"] = studio
    if conf.as_string() != before:
        config.write(conf)
    return config.config_file()


def set_team(args: "Namespace"):
    if args.team_name is None:
        team = get_studio_team()
        if team:
            print(f"Default team is '{team}'")
            return 0

        raise DataChainError(
            "No default team set. Use `datachain auth team <team_name>` to set one."
        )

    level = ConfigLevel.LOCAL if args.local else ConfigLevel.GLOBAL
    file_path = _update_studio_config(level, team=args.team_name)
    if args.team_name:
        print(f"Set default team to '{args.team_name}' in {file_path}")
    else:
        print(f"Turned off the default team in {file_path}")


def _login_exists_error(
    existing: Login, teams: list[str] | None, current_url: str
) -> DataChainError:
    team = next((t for t in teams or () if t in (existing.teams or ())), None)
    # -H also for a self-hosted Studio, so the command works without the env that
    # may have picked it.
    host = existing.url != current_url or bool(self_hosted(existing.url))
    command = existing.logout_command(team, host=host)
    return DataChainError(
        f"Token already exists{existing.for_teams()}{self_hosted(existing.url)} in "
        f"{credentials_path()}. To login with a different token, logout using "
        f"`{command}`."
    )


def login(args: "Namespace"):
    from dvc_studio_client.auth import StudioAuthError, get_access_token

    reject_empty("--hostname", args.hostname and normalize_url(args.hostname))
    for team_name in args.team or ():
        reject_empty("--team", team_name)
    reject_empty("--scopes", args.scopes)
    current_url = get_studio_url()
    name = args.name
    hostname = normalize_url(args.hostname or current_url)
    scopes = args.scopes
    if scopes is not None:
        parts = [part.strip() for part in scopes.split(",")]
        if not all(parts):
            raise DataChainError(
                "--scopes can't contain blank items "
                "(use a comma-separated list like DATASETS,JOBS)."
            )
        scopes = ",".join(parts)
    # `--team a --team a` is one team.
    team_names = list(dict.fromkeys(args.team)) if args.team else None
    expires_in_days = args.expires_in
    if expires_in_days < 1:
        # Studio issues its default lifetime for 0, not the one saved here.
        raise DataChainError("--expires-in must be at least 1 day.")

    # Before the check below, so a login here also cleans up a project's old token
    # when you already have a token.
    _remove_old_tokens()
    if existing := conflicting_login(hostname, team_names):
        raise _login_exists_error(existing, team_names, current_url)

    open_browser = not args.no_open
    try:
        token_name, access_token = get_access_token(
            token_name=name,
            # The client joins "api/..." to it: without the slash, a path prefix like
            # /workspace would be dropped.
            hostname=f"{hostname}/",
            scopes=scopes,
            role=args.role,
            team_names=team_names,
            expires_in_days=expires_in_days,
            open_browser=open_browser,
            client_name="DataChain",
            post_login_message=POST_LOGIN_MESSAGE,
        )
    except requests.HTTPError as exc:
        message = str(exc)
        response = exc.response
        # A 4xx response is falsy.
        if response is not None and response.status_code == 400:
            # dvc-studio-client 0.24 puts the raw body in str(exc).
            message = f"400 Client Error: {response.reason} for url: {response.url}"
            with contextlib.suppress(ValueError):  # Not JSON, e.g. a proxy's page.
                body = response.json()
                if isinstance(body, dict):
                    message = body.get("detail") or message
        raise DataChainError(f"Failed to authenticate with Studio: {message}") from exc
    except StudioAuthError as exc:
        raise DataChainError(f"Failed to authenticate with Studio: {exc}") from exc

    expires = datetime.now(UTC) + timedelta(days=expires_in_days)
    new = Login(
        url=hostname,
        token=access_token,
        teams=team_names,
        name=token_name,
        expires=expires.date(),
    )
    saved = False
    try:
        if existing := conflicting_login(hostname, team_names):
            # Another login saved it while the browser was open.
            raise _login_exists_error(existing, team_names, current_url)
        path = add_login(new)
        saved = True
        messages = _save_login_settings(hostname, bool(args.hostname), team_names)
    except Exception:
        # Nothing is kept, so the same login can be run again.
        if saved:
            _undo_saved_login(new)
        else:
            _revoke_or_warn(new, "new token")
        raise
    print(f"Authentication complete. Saved token to {path}.")
    if team_names:
        print(f"Token is for teams: {', '.join(team_names)}")
    print(f"Token will expire in {expires_in_days} days.")
    for message in messages:
        print(message)
    return 0


def _save_login_settings(
    hostname: str, switch_host: bool, team_names: list[str] | None
) -> list[str]:
    """Update your config for a login: the Studio URL with -H, and the default team.

    Writes the config once. Returns the messages to print once the login is saved.
    """
    user = ConfigLevel.GLOBAL
    own = Config(user).read().get("studio", {}) or {}
    system = Config(ConfigLevel.SYSTEM).read().get("studio", {}) or {}
    # The default team, yours over the system config's, is for the Studio in your
    # config. An empty team is the default turned off. A system config's team is
    # the machine's setting and applies to any Studio until you set your own.
    studio = {**system, **own}
    url = normalize_url(studio.get("url") or STUDIO_URL)
    team = studio.get("team")
    path = Config(user).config_file()
    updates: dict[str, str | None] = {}
    messages = []
    if switch_host and hostname != url:
        # A team you picked for another Studio means nothing on this one, so yours
        # is removed; a default turned off stays off, and the system config's team
        # still applies.
        url = updates["url"] = hostname
        if own.get("team"):
            updates["team"] = None
            team = system.get("team")
        messages.append(f"Set Studio URL to {hostname} in {path}")

    # A Studio set only by the environment or a project gets no default team here,
    # and a default team set or turned off stays.
    new_team = team_names[0] if team_names and len(team_names) == 1 else None
    if new_team and hostname == url and team is None:
        updates["team"] = new_team
        messages.append(f"Set default team to '{new_team}' in {path}")
    if updates:
        _update_studio_config(user, **updates)
    if (
        updates.get("team") is None
        and not get_studio_env_variable("TEAM")
        and "team" not in Config().read().get("studio", {})
    ):
        # Nothing picks a team for commands: not the env, a config, or a project.
        messages.append(
            "You can now use 'datachain auth team' to set the default team."
        )
    return messages


def _remove_old_tokens() -> None:
    """Remove, and try to revoke, tokens older versions saved in the config.

    Both this project's config and yours.
    """
    for level in (ConfigLevel.LOCAL, ConfigLevel.GLOBAL):
        if not (old_token := Config(level).read().get("studio", {}).get("token")):
            continue
        # Sent only to the Studio older versions used it with: the URL saved at
        # this level or a lower one, never the environment's.
        url = config_url(level)
        path = _update_studio_config(level, token=None)
        print(f"Removed the token an older version saved in {path}.")
        _revoke_or_warn(Login(url=url, token=old_token), "old token")


def _undo_saved_login(login: Login) -> None:
    """Revoke and remove a token whose login failed after saving it.

    If either step fails, the token stays saved, so `auth logout` can finish it.
    """
    try:
        _revoke(login)
        remove_login(login)
    except Exception:  # noqa: BLE001
        command = login.logout_command(host=bool(self_hosted(login.url)))
        print(
            f"Warning: the new token is still saved in {credentials_path()}. "
            f"Run `{command}` to remove it.",
            file=sys.stderr,
        )


def _revoke_or_warn(login: Login, what: str) -> None:
    """Revoke a token DataChain doesn't keep; warn if it may still work."""
    try:
        _revoke(login)
    except DataChainError:
        print(
            f"Warning: could not revoke the {what} on Studio{self_hosted(login.url)}, "
            "so it still works there. Revoke it in your Studio profile.",
            file=sys.stderr,
        )


def _revoke(login: Login) -> bool:
    """Revoke the token on Studio. False if Studio no longer accepts it."""
    try:
        response = requests.post(
            f"{login.url}/api/device-logout",
            headers={"Authorization": f"token {login.token}"},
            timeout=10,
        )
    except requests.RequestException as exc:
        raise DataChainError(
            "Could not reach Studio to revoke the token. Please try again later."
        ) from exc

    if response.status_code == 401:
        return False
    if not response.ok:
        raise DataChainError(
            f"Studio returned HTTP {response.status_code} while revoking "
            f"the token. Please try again later."
        )
    return True


def logout(
    team: str | None = None,
    hostname: str | None = None,
    all_tokens: bool = False,
):
    reject_empty("--team", team)
    # E.g. `-H "$STAGING_URL"` with it unset would log out from another Studio.
    reject_empty("--hostname", hostname and normalize_url(hostname))
    url = normalize_url(hostname or get_studio_url())
    # Fails on a file open to others, as removing a token from it would.
    saved = [lg for lg in load_logins(for_update=True) if lg.url == url]
    if all_tokens:
        logins, what = saved, "No token"
    elif team is not None:
        logins = [login for login in saved if team in (login.teams or ())]
        what = f"No token for team '{team}'"
    else:
        logins = [login for login in saved if login.teams is None]
        what = "No token saved without --team"

    if not logins:
        raise DataChainError(
            f"{what}{self_hosted(url)} in {credentials_path()}. "
            "Run `datachain auth list` to see the saved tokens."
        )

    for login in logins:
        # Removed one at a time, so a failed revoke keeps the tokens not yet revoked.
        if not _revoke(login):
            print("Token was already revoked or is invalid on Studio.", file=sys.stderr)
        remove_login(login)
        print(f"Logged out from Studio{self_hosted(url)}{login.for_teams()}.")

    # The default team in your config is for the Studio saved there, and goes with
    # that Studio's last token. An empty team, the default turned off, stays.
    user = ConfigLevel.GLOBAL
    if (
        Config(user).read().get("studio", {}).get("team")
        and config_url(user) == url
        and not any(lg.url == url for lg in load_logins())
    ):
        _update_studio_config(user, team=None)

    print("(you can log back in with 'datachain auth login')")


def token(team: str | None = None):
    print(StudioClient(team=team).token)


def list_logins():
    config = Config().read().get("studio", {}) or {}
    url, team = get_studio_url(config), get_studio_team(config)
    if self_hosted(url):
        print(f"Studio URL: {url}")
    print(f"Default team: {team or 'not set'}")
    env_token = bool(os.environ.get(TOKEN_ENV))
    if env_token and url != env_token_url():
        print(
            f"{TOKEN_ENV} is set, but not sent to {url}, which only a project's "
            "config sets."
        )
        env_token = False
    elif env_token:
        print(f"{TOKEN_ENV} is set: it is used for every team, not the saved tokens.")

    rows = [
        [
            login.url,
            # *: saved without --team, the fallback when no token is for the team.
            "*" if login.teams is None else ", ".join(login.teams),
            login.name or "",
            login.expires or "",
        ]
        for login in load_logins()
    ]
    if not rows:
        if not env_token:
            print("Not logged in to Studio. Log in with 'datachain auth login'.")
        return 0

    headers = ["Studio", "Teams", "Name", "Expires"]
    if not self_hosted(url) and not any(self_hosted(row[0]) for row in rows):
        # All for the default Studio, which is in use, so the column says nothing.
        headers, rows = headers[1:], [row[1:] for row in rows]
    print()
    # Team and token names stay as written, even when they look like numbers.
    print(tabulate.tabulate(rows, headers=headers, disable_numparse=True))
    return 0


def list_datasets(
    team: str | None = None,
    name: str | None = None,
    include_removed: bool = False,
):
    def ds_full_name(ds: dict) -> str:
        return (
            f"{ds['project']['namespace']['name']}.{ds['project']['name']}.{ds['name']}"
        )

    if name:
        yield from list_dataset_versions(team, name, include_removed=include_removed)
        return

    client = StudioClient(team=team)

    response = client.ls_datasets(include_removed=include_removed)

    if not response.ok:
        raise DataChainError(response.message)

    if not response.data:
        return

    for d in response.data:
        name = d.get("name")
        full_name = ds_full_name(d)
        if name and name.startswith(QUERY_DATASET_PREFIX):
            continue

        for v in d.get("versions", []):
            version = v.get("version")
            yield (full_name, version)


def list_dataset_versions(
    team: str | None = None,
    name: str = "",
    include_removed: bool = False,
):
    client = StudioClient(team=team)

    namespace_name, project_name, name = parse_dataset_name(name)
    if not namespace_name or not project_name:
        raise DataChainError(f"Missing namespace or project from dataset name {name}")
    response = client.dataset_info(
        namespace_name, project_name, name, include_removed=include_removed
    )

    if not response.ok:
        raise DataChainError(response.message)

    if not response.data:
        return

    for v in response.data.get("versions", []):
        version = v.get("version")
        yield (name, version)


def edit_studio_dataset(
    team_name: str | None,
    name: str,
    namespace: str,
    project: str,
    new_name: str | None = None,
    description: str | None = None,
    attrs: list[str] | None = None,
):
    client = StudioClient(team=team_name)
    response = client.edit_dataset(
        name, namespace, project, new_name, description, attrs
    )
    if not response.ok:
        raise DataChainError(response.message)

    print(f"Dataset '{name}' updated in Studio")


def remove_studio_dataset(
    team_name: str | None,
    name: str,
    namespace: str,
    project: str,
    version: str | None = None,
    force: bool | None = False,
):
    client = StudioClient(team=team_name)
    response = client.rm_dataset(name, namespace, project, version, force)
    if not response.ok:
        raise DataChainError(response.message)

    print(f"Dataset '{name}' removed from Studio")


def parse_start_time(start_time_str: str | None) -> str | None:
    if not start_time_str:
        return None

    parsed_datetime = dateparser.parse(start_time_str)

    if parsed_datetime is None:
        raise DataChainError(
            f"Could not parse datetime string: '{start_time_str}'. "
            f"Supported formats include: '2024-01-15 14:30:00', 'tomorrow 3pm', "
            f"'monday 9am', '2024-01-15T14:30:00Z', 'in 2 hours', etc."
        )

    # Convert to ISO format string
    return parsed_datetime.isoformat()


# Sync usage
async def _fetch_log_blob(blob_url: str, request_timeout: float) -> bytes:
    """Return the log blob content as bytes."""

    def _fetch():
        response = requests.get(blob_url, timeout=request_timeout)
        response.raise_for_status()
        return response.content

    return await asyncio.to_thread(_fetch)


async def _show_log_blobs(log_blobs: list[str], client):
    for blob_url in log_blobs:
        try:
            log_content = await _fetch_log_blob(blob_url, client.timeout)
            if log_content:
                sys.stdout.flush()
                sys.stdout.buffer.write(log_content)
                if not log_content.endswith(b"\n"):
                    sys.stdout.buffer.write(b"\n")
                sys.stdout.buffer.flush()
        except BrokenPipeError:
            raise
        except (requests.RequestException, OSError) as exc:
            response = getattr(exc, "response", None)
            detail = (
                f"HTTP {response.status_code}"
                if response is not None
                else type(exc).__name__
            )
            print(f"\n>>>> Warning: Failed to fetch logs from studio ({detail})")
            if response is not None and response.text:
                logger.debug("Log blob fetch failed, response body: %s", response.text)


def _get_job_status(client, job_id: str) -> str | None:
    try:
        response = client.get_jobs(job_id=job_id)
        if response.ok and response.data and len(response.data) > 0:
            return response.data[0].get("status")
    except (requests.RequestException, OSError, KeyError):
        logger.debug("Failed to get job status: %s", job_id)
    return None


def _print_reconnect_msg(sleep_sec: float) -> str:
    msg = f"\r>>>> WebSocket closed, reconnecting in {sleep_sec:.0f}s..."
    print(msg, end="", flush=True)
    return msg


def _clear_line(msg: str) -> str:
    if msg:
        print("\r" + " " * len(msg) + "\r", end="", flush=True)
    return ""


def _process_logs_message(
    logs: list, last_log_id: int, filter_up_to: int
) -> tuple[bool, int]:
    received = False
    for log in logs:
        log_id = log["id"]
        if log_id <= filter_up_to:
            continue
        last_log_id = max(last_log_id, log_id)
        received = True
        print(log["message"], end="")
    return received, last_log_id


async def _wait_before_reconnect(retry_count: int) -> str:
    sleep_sec = min(
        RECONNECT_BACKOFF_BASE_SEC * 2**retry_count,
        RECONNECT_BACKOFF_MAX_SEC,
    ) + random.uniform(0, 1)  # noqa: S311
    logger.debug(
        "WebSocket closed, reconnecting in %.1fs (attempt %d/%d)",
        sleep_sec,
        retry_count + 1,
        RECONNECT_MAX_ATTEMPTS,
    )
    msg = _print_reconnect_msg(sleep_sec)
    try:
        await asyncio.sleep(sleep_sec)
    except (asyncio.CancelledError, KeyboardInterrupt):
        _clear_line(msg)
        raise

    return msg


def show_logs_from_client(  # noqa: C901
    client, job_id: str, no_follow: bool = False
):
    async def _run():
        retry_count = last_log_id = 0
        latest_status = None
        processed_statuses = set()
        log_blobs_processed, reconnect_msg = False, ""
        while True:
            received_streaming_data = False
            session_start_id = last_log_id
            reconnect_msg = _clear_line(reconnect_msg)
            async for message in client.tail_job_logs(job_id, no_follow=no_follow):
                # A bare {"message": ...} frame is Studio's terminal error.
                if "message" in message:
                    raise DataChainError(message["message"])

                if "log_blobs" in message and not no_follow:
                    log_blobs = message.get("log_blobs", [])
                    if log_blobs and not log_blobs_processed:
                        log_blobs_processed = True
                        received_streaming_data = True
                        await _show_log_blobs(log_blobs, client)

                elif "logs" in message and not no_follow:
                    received, last_log_id = _process_logs_message(
                        message["logs"], last_log_id, session_start_id
                    )
                    received_streaming_data |= received
                elif "job" in message:
                    latest_status = message["job"]["status"]
                    if latest_status in processed_statuses:
                        continue
                    received_streaming_data = True
                    processed_statuses.add(latest_status)
                    print(f"\n>>>> Job is now in {latest_status} status.")

            if received_streaming_data:
                retry_count = 0

            rest_status = _get_job_status(client, job_id)
            if rest_status:
                if rest_status != latest_status:
                    print(f"\n>>>> Job is now in {rest_status} status.")
                latest_status = rest_status

            try:
                if latest_status and JobStatus[latest_status] in JobStatus.finished():
                    logger.debug("Job is in finished status: %s", latest_status)
                    break
                if retry_count >= RECONNECT_MAX_ATTEMPTS:
                    logger.debug("Max reconnect attempts reached: %d", retry_count)
                    break
                reconnect_msg = await _wait_before_reconnect(retry_count)
                retry_count += 1
            except KeyError:
                break

        return latest_status

    final_status = asyncio.run(_run())

    try:
        job_finished = final_status and JobStatus[final_status] in JobStatus.finished()
    except KeyError:
        logger.debug("Job status is not a valid status: %s", final_status)
        job_finished = False

    if not job_finished:
        logger.debug("Job is not finished: %s.", final_status or "unknown")
        print(
            f"\n>>>> Failed to reconnect after {RECONNECT_MAX_ATTEMPTS} attempts."
            f" Job status: {final_status or 'unknown'}."
            f"\nThe job may still be running. To resume monitoring:"
            f"\n    datachain job logs {job_id}"
        )
        return 1

    # Show dataset versions only for finished jobs
    response = client.dataset_job_versions(job_id)
    if not response.ok:
        raise DataChainError(response.message)

    if response.data and response.data.get("dataset_versions"):
        dataset_versions = response.data.get("dataset_versions", [])
        print("\n\n>>>> Dataset versions created during the job:")
        for version in dataset_versions:
            print(f"    - {version.get('dataset_name')}@v{version.get('version')}")
    else:
        print("\n\nNo dataset versions created during the job.")

    return {"COMPLETE": 0, "FAILED": 1, "CANCELED": 2}.get(final_status.upper(), 0)


def create_job(  # noqa: PLR0913
    query_file: str,
    team_name: str | None,
    env_file: str | None = None,
    env: list[str] | None = None,
    workers: int | None = None,
    files: list[str] | None = None,
    python_version: str | None = None,
    repository: str | None = None,
    req: list[str] | None = None,
    req_file: str | None = None,
    priority: int | None = None,
    cluster: str | None = None,
    start_time: str | None = None,
    cron: str | None = None,
    no_wait: bool | None = False,
    credentials_name: str | None = None,
    ignore_checkpoints: bool = False,
    no_follow: bool = False,
):
    catalog = get_catalog()

    query_type = "PYTHON" if query_file.endswith(".py") else "SHELL"
    with open(query_file) as f:
        query = f.read()

    env_values = list(flatten(env)) if env else []
    environment = "\n".join(env_values) if env_values else ""
    if env_file:
        with open(env_file) as f:
            environment = f.read() + "\n" + environment

    requirements = "\n".join(req) if req else ""
    if req_file:
        with open(req_file) as f:
            requirements = f.read() + "\n" + requirements

    script_path = os.path.abspath(query_file)

    rerun_from_job_id = None
    rerun_from_job = catalog.metastore.get_last_job_by_name(
        script_path, is_remote_execution=True
    )
    if rerun_from_job:
        rerun_from_job_id = rerun_from_job.id

    client = StudioClient(team=team_name)
    file_ids = upload_files(client, files) if files else []

    # Parse start_time if provided
    parsed_start_time = parse_start_time(start_time)
    if cron and parsed_start_time is None:
        parsed_start_time = datetime.now(UTC).isoformat()

    response = client.create_job(
        query=query,
        query_type=query_type,
        environment=environment,
        workers=workers,
        query_name=os.path.basename(query_file),
        rerun_from_job_id=rerun_from_job_id,
        reset=ignore_checkpoints,
        files=file_ids,
        python_version=python_version,
        repository=repository,
        requirements=requirements,
        priority=priority,
        cluster=cluster,
        start_time=parsed_start_time,
        cron=cron,
        credentials_name=credentials_name,
    )
    if not response.ok:
        raise DataChainError(response.message)

    if not response.data:
        raise DataChainError("Failed to create job")

    job_id = response.data.get("id")
    job_data = response.data

    query_type_value = (
        JobQueryType.PYTHON if query_type == "PYTHON" else JobQueryType.SHELL
    )
    catalog.metastore.create_job(
        name=script_path,  # Use local script path, not Studio's query_name
        query=query,
        query_type=query_type_value,
        status=JobStatus.CREATED,
        workers=job_data.get("workers", 0),
        python_version=job_data.get("python_version"),
        params=job_data.get("params", {}),
        parent_job_id=job_data.get("parent_job_id"),
        rerun_from_job_id=job_data.get("rerun_from_job_id"),
        run_group_id=job_data.get("run_group_id"),
        is_remote_execution=True,
        job_id=str(job_id),  # Use Studio's job ID
    )

    catalog.close()

    if parsed_start_time or cron:
        print(f"Job {job_id} is scheduled as a task in Studio.")
        return 0

    print(f"Job {job_id} created")
    print("Open the job in Studio at", job_data.get("url"))
    print("=" * 40)

    return (
        0
        if no_wait
        else show_logs_from_client(
            client=client, job_id=str(job_id), no_follow=no_follow
        )
    )


def upload_files(client: StudioClient, files: list[str]) -> list[str]:
    file_ids = []
    for file in files:
        file_name = os.path.basename(file)
        with open(file, "rb") as f:
            response = client.upload_file(f, file_name)
        if not response.ok:
            raise DataChainError(response.message)

        if not response.data:
            raise DataChainError(f"Failed to upload file {file_name}")

        if file_id := response.data.get("id"):
            file_ids.append(str(file_id))
    return file_ids


def cancel_job(job_id: str, team_name: str | None):
    client = StudioClient(team=team_name)
    response = client.cancel_job(job_id)
    if not response.ok:
        raise DataChainError(response.message)

    print(f"Job {job_id} canceled")


def list_jobs(
    status: str | None,
    team_name: str | None,
    limit: int,
    extended: bool = False,
    as_json: bool = False,
):
    client = StudioClient(team=team_name)
    response = client.get_jobs(status, limit, include_steps=extended)
    if not response.ok:
        raise DataChainError(response.message)

    jobs = response.data or []
    if as_json:
        print(json.dumps(jobs, indent=2))
        return

    if not jobs:
        print("No jobs found")
        return

    rows = []
    for job in jobs:
        row = {
            "ID": job.get("id"),
            "Name": job.get("name"),
            "Status": job.get("status"),
            "Created at": job.get("created_at"),
            "Started at": job.get("started_at") or "-",
            "Created by": job.get("created_by"),
        }
        if extended:
            row["Cluster"] = job.get("compute_cluster_name")
            row["Stages"] = _format_stages(
                job.get("steps") or [], job_finished=bool(job.get("finished_at"))
            )
        rows.append(row)

    # As in list_clusters: a job or cluster named "1e5" would render as 100000.
    print(
        tabulate.tabulate(rows, headers="keys", tablefmt="grid", disable_numparse=True)
    )


def _format_stages(steps: list[dict], job_finished: bool) -> str:
    lines = []
    for step in steps:
        name = step.get("label") or step.get("name")
        lines.append(f"{name}: {_stage_duration(step, job_finished)}")
    return "\n".join(lines)


def _stage_duration(step: dict, job_finished: bool) -> str:
    started, finished = step.get("started_at"), step.get("finished_at")
    if not started:
        return "-"
    if not finished:
        # A job can stop without closing its stages, so an open stage on a job that
        # has ended is one whose length was never recorded, not one still going.
        return "-" if job_finished else "running"

    duration = datetime.fromisoformat(finished) - datetime.fromisoformat(started)
    seconds = int(duration.total_seconds())
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m {seconds % 60}s"
    return f"{seconds // 3600}h {seconds % 3600 // 60}m"


def show_job_logs(job_id: str, team_name: str | None):
    client = StudioClient(team=team_name)
    return show_logs_from_client(client, job_id)


def list_clusters(team_name: str | None, as_json: bool = False):
    client = StudioClient(team=team_name)
    response = client.get_clusters()
    if not response.ok:
        raise DataChainError(response.message)

    clusters = response.data or []
    if as_json:
        print(json.dumps(clusters, indent=2))
        return

    if not clusters:
        print("No clusters found")
        return

    rows = [
        {
            "ID": cluster["id"],
            "Name": cluster["name"],
            "Status": cluster["status"],
            "Cloud Provider": cluster["cloud_provider"],
            "Region": cluster["cloud_region"],
            "Instance Type": cluster["instance_type"],
            "Compute Class": cluster["compute_class"],
            "Disk Request": cluster["disk_size"],
            "Busy/Active/Max": (
                f"{cluster['busy_workers']}/{cluster['active_workers']}"
                f"/{cluster['max_workers']}"
            ),
            "Is Default": cluster["default"],
        }
        for cluster in clusters
    ]

    # Nothing in this table is a number, and both the id and the name can look
    # like one: an id of "12345678e9" renders as 1.23457e+16 and a cluster named
    # "1e5" as 100000, neither of which can be pasted back into a command.
    print(
        tabulate.tabulate(
            rows, headers="keys", tablefmt="grid", missingval="-", disable_numparse=True
        )
    )


def create_pipeline(
    catalog: "Catalog",
    dataset_names: list[str],
    team_name: str | None = None,
):
    client = StudioClient(team=team_name)
    response = client.create_pipeline(
        datasets=dataset_names,
        team_name=team_name,
        review=True,
    )
    if not response.ok:
        raise DataChainError(response.message)

    pipeline = response.data["pipeline"]
    print(
        f"Pipeline created under name: {pipeline['name']} from:"
        f" {pipeline['triggered_from']} in paused state for review."
    )
    print(
        "Check the pipeline either in Studio or using `datachain pipeline status`, "
        "and resume it when ready using `datachain pipeline resume`"
    )

    return 0


def get_pipeline_status(name: str, team_name: str | None):
    client = StudioClient(team=team_name)
    response = client.get_pipeline(name)
    if not response.ok:
        raise DataChainError(response.message)

    data = response.data

    # Display pipeline summary
    print(f"Name: {data.get('name', 'N/A')}")
    print(f"Status: {data.get('status', 'N/A')}")

    completed = data.get("completed", 0)
    total = data.get("total", 0)
    print(f"Progress: {completed}/{total} jobs completed")

    if data.get("error_message"):
        print(f"Error: {data.get('error_message')}")

    # Display job runs
    job_runs = data.get("job_runs", [])
    if job_runs:
        print("\nJob Runs:")
        rows = [
            {
                "Name": job_run.get("name", "N/A"),
                "Status": job_run.get("status", "N/A"),
                "Job ID": job_run.get("created_job_id", "N/A"),
            }
            for job_run in job_runs
        ]
        print(tabulate.tabulate(rows, headers="keys", tablefmt="grid"))
    else:
        print("\nNo job runs found")

    return 0


def list_pipelines(
    team_name: str | None,
    status: str | None = None,
    limit: int = 20,
    search: str | None = None,
):
    client = StudioClient(team=team_name)
    response = client.list_pipelines(status, limit, search)
    if not response.ok:
        raise DataChainError(response.message)

    data = response.data
    if data:
        rows = [
            {
                "Name": pipeline.get("name", "N/A"),
                "Status": pipeline.get("status", "N/A"),
                "Target": pipeline.get("triggered_from", "N/A"),
                "Progress": (
                    f"{pipeline.get('completed', 0)}/{pipeline.get('total', 0)}"
                ),
                "Created At": pipeline.get("created_at", "N/A")[:19],
            }
            for pipeline in data
        ]
        print(tabulate.tabulate(rows, headers="keys", tablefmt="grid"))
    else:
        print("No pipelines found")

    return 0


def pause_pipeline(name: str, team_name: str | None):
    client = StudioClient(team=team_name)
    response = client.pause_pipeline(name)
    if not response.ok:
        raise DataChainError(response.message)

    print(f"Pipeline {name} paused")

    return 0


def resume_pipeline(name: str, team_name: str | None):
    client = StudioClient(team=team_name)
    response = client.resume_pipeline(name)
    if not response.ok:
        raise DataChainError(response.message)

    print(f"Pipeline {name} resumed")

    return 0


def remove_job_from_pipeline(name: str, job_id: str, team_name: str | None):
    client = StudioClient(team=team_name)
    response = client.remove_job_from_pipeline(name, job_id)
    if not response.ok:
        raise DataChainError(response.message)

    print(f"Job {job_id} removed from pipeline {name}")

    return 0
