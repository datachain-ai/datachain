import json
import logging
import os
from collections.abc import AsyncIterator, Iterable, Iterator
from datetime import datetime, timedelta, timezone
from struct import unpack
from typing import Any, BinaryIO, Generic, TypeVar
from urllib.parse import urlparse, urlunparse

import websockets
from requests.exceptions import HTTPError, Timeout
from typing_extensions import TypedDict

from datachain.config import Config
from datachain.dataset import DatasetRecord
from datachain.error import DataChainError
from datachain.remote.credentials import (
    TOKEN_ENV,
    URL_ENV,
    env_token_url,
    load_logins,
    normalize_url,
    resolve_token,
    self_hosted,
)
from datachain.utils import STUDIO_URL, retry_with_backoff

T = TypeVar("T")
LsData = list[dict[str, Any]] | None
DatasetInfoData = dict[str, Any] | None
DatasetRowsData = Iterable[dict[str, Any]] | None
DatasetJobVersionsData = dict[str, Any] | None
DatasetExportStatus = dict[str, Any]
DatasetExportData = dict[str, Any]
FileUploadData = dict[str, Any] | None
JobData = dict[str, Any] | None
JobListData = list[dict[str, Any]]


class ClusterData(TypedDict):
    """A compute cluster as Studio reports it.

    The nullable fields are null on a cluster that does not configure them - null is
    "not set", never zero.
    """

    id: str
    name: str
    status: str
    cloud_provider: str
    cloud_credentials: str | None
    is_active: bool
    default: bool
    max_workers: int
    active_workers: int
    busy_workers: int
    cloud_region: str | None
    instance_type: str | None
    compute_class: str | None
    disk_size: str | None


ClusterListData = list[ClusterData]

logger = logging.getLogger("datachain")

DATASET_ROWS_CHUNK_SIZE = 8192


def get_studio_env_variable(name: str) -> Any:
    return os.environ.get(f"DATACHAIN_STUDIO_{name}")


def get_studio_url(config: dict | None = None) -> str:
    if config is None:
        config = Config().read().get("studio", {}) or {}
    return normalize_url(
        get_studio_env_variable("URL") or config.get("url") or STUDIO_URL
    )


def get_studio_team(config: dict | None = None) -> str | None:
    if config is None:
        config = Config().read().get("studio", {}) or {}
    # An empty team is the default turned off: no team.
    return get_studio_env_variable("TEAM") or config.get("team") or None


def _is_server_error(status_code: int) -> bool:
    return str(status_code).startswith("5")


def reject_empty(option: str, value: str | None) -> None:
    """Fail on an option given as "", e.g. `--team "$TEAM"` with TEAM unset.

    Falling back to the default instead could act on another team or Studio.
    """
    if value == "":
        raise DataChainError(f"{option} can't be empty.")


def is_token_set(team: str | None = None) -> bool:
    """True if a token is available for the current Studio and this team.

    Without a team, the default team is used.
    """
    reject_empty("--team", team)
    config = Config().read().get("studio", {}) or {}
    url, team = get_studio_url(config), team or get_studio_team(config)
    return resolve_token(url, team) is not None


def _team_not_set() -> DataChainError:
    return DataChainError(
        "Studio team is not set. "
        "Use `datachain auth team <team_name>` "
        "or environment variable `DATACHAIN_STUDIO_TEAM` to set it. "
        "You can also set `studio.team` in the config file."
    )


def _parse_dates(obj: dict, date_fields: list[str]):
    """
    Function that converts string ISO dates to datetime.datetime instances in object
    """
    for date_field in date_fields:
        if obj.get(date_field):
            obj[date_field] = datetime.fromisoformat(obj[date_field])


class Response(Generic[T]):
    def __init__(self, data: T, ok: bool, message: str, status: int) -> None:
        self.data = data
        self.ok = ok
        self.message = message
        self.status = status

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(ok={self.ok}, data={self.data}"
            f", message={self.message})"
        )


class StudioClient:
    def __init__(self, timeout: float = 3600.0, team: str | None = None) -> None:
        reject_empty("--team", team)
        self._check_dependencies()
        self.timeout = timeout
        self._config = None
        self._team = team

    @property
    def token(self) -> str:
        url = get_studio_url(self.config)
        team = self._team or get_studio_team(self.config)
        if token := resolve_token(url, team):
            return token

        if os.environ.get(TOKEN_ENV) and url != env_token_url():
            raise DataChainError(
                f"{TOKEN_ENV} is not sent to {url}, which only a project's config "
                f"sets. Set {URL_ENV}={url} if you trust it."
            )
        if team is None and any(lg.url == url for lg in load_logins()):
            # Only tokens for teams are saved, so the team is what's missing.
            raise _team_not_set()
        for_team = f" for team '{team}'" if team else ""
        old = (
            " The token an older version saved in the config is no longer used."
            if self.config.get("token")
            else ""
        )
        raise DataChainError(
            f"Not logged in to Studio{self_hosted(url)}{for_team}.{old} Use "
            "`datachain auth login` or environment variable "
            "`DATACHAIN_STUDIO_TOKEN` to set a token."
        )

    @property
    def url(self) -> str:
        return f"{get_studio_url(self.config)}/api"

    @property
    def config(self) -> dict:
        if self._config is None:
            self._config = Config().read().get("studio", {})
        return self._config  # type: ignore [return-value]

    @property
    def team(self) -> str:
        if self._team is None:
            self._team = self._get_team()
        return self._team

    def _get_team(self) -> str:
        if not (team := get_studio_team(self.config)):
            raise _team_not_set()
        return team

    def check_auth(self) -> None:
        """Fail without a token or a team, before a command starts its work."""
        self._token_and_team()

    def _token_and_team(self) -> tuple[str, str]:
        # The token first: without a login there is usually no team either, and
        # "not logged in" is the error that tells the user what to do.
        return self.token, self.team

    def _check_dependencies(self) -> None:
        try:
            import msgpack  # noqa: F401
            import requests  # noqa: F401
        except ImportError as exc:
            raise Exception(
                f"Missing dependency: {exc.name}\n"
                "To install run:\n"
                "\tpip install 'datachain[remote]'"
            ) from None

    def _forbidden_message(self, content: bytes) -> str:
        import msgpack

        # A refusal can be JSON even on a msgpack route.
        for load in (json.loads, msgpack.unpackb):
            try:
                if message := load(content).get("message"):
                    return message
            except (AttributeError, ValueError):
                pass
        return f"Not authorized for the team {self.team}"

    def _send_request_msgpack(
        self, route: str, data: dict[str, Any], method: str | None = "POST"
    ) -> Response[Any]:
        import msgpack
        import requests

        token, team = self._token_and_team()
        kwargs = (
            {"params": {**data, "team_name": team}}
            if method == "GET"
            else {"json": {**data, "team_name": team}}
        )

        response = requests.request(
            method=method,  # type: ignore[arg-type]
            url=f"{self.url}/{route}",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"token {token}",
            },
            timeout=self.timeout,
            **kwargs,  # type: ignore[arg-type]
        )
        ok = response.ok
        if not ok:
            if response.status_code == 403:
                raise DataChainError(self._forbidden_message(response.content))
            logger.error("Got bad response from Studio")

        content = msgpack.unpackb(response.content, ext_hook=self._unpacker_hook)
        response_data = content.get("data")
        if ok and response_data is None:
            message = "Indexing in progress"
        else:
            message = content.get("message", "")
        return Response(response_data, ok, message, response.status_code)

    @retry_with_backoff(retries=3, errors=(HTTPError, Timeout))
    def _send_request(
        self, route: str, data: dict[str, Any], method: str | None = "POST"
    ) -> Response[Any]:
        """
        Function that communicate Studio API.
        It will raise an exception, and try to retry, if 5xx status code is
        returned, or if Timeout exceptions is thrown from the requests lib
        """
        import requests

        token, team = self._token_and_team()
        kwargs = (
            {"params": {**data, "team_name": team}}
            if method == "GET"
            else {"json": {**data, "team_name": team}}
        )

        response = requests.request(
            method=method,  # type: ignore[arg-type]
            url=f"{self.url}/{route}",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"token {token}",
            },
            timeout=self.timeout,
            **kwargs,  # type: ignore[arg-type]
        )
        try:
            response.raise_for_status()
        except HTTPError:
            if _is_server_error(response.status_code):
                # going to retry
                raise

        ok = response.ok
        try:
            data = json.loads(response.content.decode("utf-8"))
        except ValueError:
            data = {}

        if not ok:
            if response.status_code == 403:
                message = self._forbidden_message(response.content)
            else:
                message = data.get("message", "")
        else:
            message = ""

        return Response(data, ok, message, response.status_code)

    def _send_multipart_request(
        self, route: str, files: dict[str, Any], params: dict[str, Any] | None = None
    ) -> Response[Any]:
        """
        Function that communicates with Studio API using multipart/form-data.
        It will raise an exception, and try to retry, if 5xx status code is
        returned, or if Timeout exceptions is thrown from the requests lib
        """
        import requests

        token, team = self._token_and_team()
        request_params = {**(params or {}), "team_name": team}

        response = requests.post(
            url=f"{self.url}/{route}",
            files=files,
            params=request_params,
            headers={
                "Authorization": f"token {token}",
            },
            timeout=self.timeout,
        )

        ok = response.ok
        try:
            data = json.loads(response.content.decode("utf-8"))
        except ValueError:
            data = {}

        if not ok:
            if response.status_code == 403:
                message = self._forbidden_message(response.content)
            else:
                message = data.get("message", "")
        else:
            message = ""

        return Response(data, ok, message, response.status_code)

    @staticmethod
    def _unpacker_hook(code, data):
        import msgpack

        if code == 42:  # for parsing datetime objects
            has_timezone = False
            timezone_offset = None
            if len(data) == 8:
                # we send only timestamp without timezone if data is 8 bytes
                values = unpack("!d", data)
            else:
                has_timezone = True
                values = unpack("!dl", data)

            timestamp = values[0]
            if has_timezone:
                timezone_offset = values[1]
                return datetime.fromtimestamp(
                    timestamp, timezone(timedelta(seconds=timezone_offset))
                )
            return datetime.fromtimestamp(timestamp)  # noqa: DTZ006

        return msgpack.ExtType(code, data)

    async def tail_job_logs(
        self, job_id: str, no_follow: bool = False
    ) -> AsyncIterator[dict]:
        """
        Follow job logs via websocket connection.

        Args:
            job_id: ID of the job to follow logs for

        Yields:
            Dict containing either job status updates or log messages
        """
        token, team = self._token_and_team()
        parsed_url = urlparse(self.url)
        ws_url = urlunparse(
            parsed_url._replace(scheme="wss" if parsed_url.scheme == "https" else "ws")
        )
        ws_url = f"{ws_url}/logs/follow/?job_id={job_id}&team_name={team}"
        if no_follow:
            ws_url += "&no_follow=true"

        try:
            async with websockets.connect(
                ws_url,
                additional_headers={"Authorization": f"token {token}"},
            ) as websocket:
                while True:
                    try:
                        message = await websocket.recv()
                        data = json.loads(message)
                        if data.get("type") == "ping":
                            continue
                        # Yield the parsed message data
                        yield data

                    except websockets.exceptions.ConnectionClosed:
                        break
                    except Exception as e:  # noqa: BLE001
                        logger.error("Error receiving websocket message: %s", e)
                        break
        except (websockets.exceptions.WebSocketException, OSError) as e:
            # An auth refusal (401, 403) is terminal: the same request will be
            # refused again. Any other status (a 5xx from a gateway mid-deploy)
            # is worth another attempt.
            response = getattr(e, "response", None)
            status = getattr(response, "status_code", None) or getattr(
                e, "status_code", None
            )
            if status in (401, 403):
                raise DataChainError(
                    f"Studio refused the log stream connection (HTTP {status})."
                    f" Check the team name ({self.team}) and your token."
                ) from e

            logger.debug("WebSocket connection failed: %s", e)
            return

    def ls(self, paths: Iterable[str]) -> Iterator[tuple[str, Response[LsData]]]:
        # TODO: change LsData (response.data value) to be list of lists
        # to handle cases where a path will be expanded (i.e. globs)
        response: Response[LsData]
        for path in paths:
            response = self._send_request_msgpack("datachain/ls", {"source": path})
            yield path, response

    def ls_datasets(
        self, prefix: str | None = None, include_removed: bool = False
    ) -> Response[LsData]:
        params: dict[str, Any] = {"prefix": prefix}
        if include_removed:
            params["include_removed"] = True
        return self._send_request(
            "datachain/datasets",
            params,
            method="GET",
        )

    def edit_dataset(
        self,
        name: str,
        namespace: str,
        project: str,
        new_name: str | None = None,
        description: str | None = None,
        attrs: list[str] | None = None,
    ) -> Response[DatasetInfoData]:
        body = {
            "new_name": new_name,
            "name": name,
            "namespace": namespace,
            "project": project,
            "description": description,
            "attrs": attrs,
        }

        return self._send_request(
            "datachain/datasets",
            body,
        )

    def rm_dataset(
        self,
        name: str,
        namespace: str,
        project: str,
        version: str | None = None,
        force: bool | None = False,
    ) -> Response[DatasetInfoData]:
        return self._send_request(
            "datachain/datasets",
            {
                "name": name,
                "namespace": namespace,
                "project": project,
                "version": version,
                "force": force,
            },
            method="DELETE",
        )

    def dataset_info(
        self,
        namespace: str,
        project: str,
        name: str,
        include_removed: bool = False,
    ) -> Response[DatasetInfoData]:
        def _parse_dataset_info(dataset_info):
            _parse_dates(dataset_info, ["created_at", "finished_at"])
            for version in dataset_info.get("versions"):
                _parse_dates(version, ["created_at", "finished_at", "removed_at"])
            _parse_dates(dataset_info.get("project"), ["created_at"])
            _parse_dates(dataset_info.get("project").get("namespace"), ["created_at"])

            return dataset_info

        params: dict[str, Any] = {
            "namespace": namespace,
            "project": project,
            "name": name,
        }
        if include_removed:
            params["include_removed"] = True
        response = self._send_request(
            "datachain/datasets/info",
            params,
            method="GET",
        )
        if response.ok:
            response.data = _parse_dataset_info(response.data)
        return response

    def dataset_job_versions(self, job_id: str) -> Response[DatasetJobVersionsData]:
        return self._send_request(
            "datachain/datasets/dataset_job_versions",
            {"job_id": job_id},
            method="GET",
        )

    def export_dataset_table(
        self, dataset: DatasetRecord, version: str
    ) -> Response[DatasetExportData]:
        return self._send_request(
            "datachain/datasets/export",
            {
                "namespace": dataset.project.namespace.name,
                "project": dataset.project.name,
                "name": dataset.name,
                "version": version,
                "source": "cli",
                "compression": "none",
            },
            method="GET",
        )

    def dataset_export_status(self, export_id: int) -> Response[DatasetExportStatus]:
        return self._send_request(
            "datachain/datasets/export-status",
            {"export_id": export_id},
            method="GET",
        )

    def upload_file(
        self, file_obj: BinaryIO, file_name: str
    ) -> Response[FileUploadData]:
        # Prepare multipart form data
        files = {"file": (file_name, file_obj, "application/octet-stream")}

        return self._send_multipart_request("datachain/jobs/files", files)

    def create_job(
        self,
        query: str,
        query_type: str,
        environment: str | None = None,
        workers: int | None = None,
        query_name: str | None = None,
        rerun_from_job_id: str | None = None,
        reset: bool = False,
        files: list[str] | None = None,
        python_version: str | None = None,
        requirements: str | None = None,
        repository: str | None = None,
        priority: int | None = None,
        cluster: str | None = None,
        start_time: str | None = None,
        cron: str | None = None,
        credentials_name: str | None = None,
    ) -> Response[JobData]:
        data = {
            "query": query,
            "query_type": query_type,
            "environment": environment,
            "workers": workers,
            "query_name": query_name,
            "rerun_from_job_id": rerun_from_job_id,
            "reset": reset,
            "files": files,
            "python_version": python_version,
            "requirements": requirements,
            "repository": repository,
            "priority": priority,
            "compute_cluster_name": cluster,
            "start_after": start_time,
            "cron_expression": cron,
            "credentials_name": credentials_name,
        }
        return self._send_request("datachain/jobs/", data)

    def get_jobs(
        self,
        status: str | None = None,
        limit: int = 20,
        job_id: str | None = None,
        include_steps: bool = False,
    ) -> Response[JobListData]:
        """The team's jobs, newest first, or one job when `job_id` is given.

        Each job carries `id`, `name`, `status`, `created_at`, `created_by`,
        `started_at` (null if no worker claimed the job), `finished_at`, `workers`,
        `python_version`, `query`, `exit_code`, `error_message`, `metrics`, and the
        cluster it ran on as `compute_cluster_id` (joins to a cluster's `id`) and
        `compute_cluster_name`.

        With `include_steps`, `steps` holds the job's recorded stages and their
        timestamps - how long it spent queued as against running. Missing timestamps
        mean the duration is unavailable. Without it, `steps` is null.
        """
        params: dict[str, Any] = {"limit": limit}
        if status is not None:
            params["status"] = status
        if job_id is not None:
            params["job_id"] = job_id
        if include_steps:
            params["include_steps"] = True
        return self._send_request("datachain/jobs/", params, method="GET")

    def cancel_job(
        self,
        job_id: str,
    ) -> Response[JobData]:
        url = f"datachain/jobs/{job_id}/cancel"
        return self._send_request(url, data={}, method="POST")

    def get_clusters(self) -> Response[ClusterListData]:
        """The team's compute clusters, retired ones excluded.

        See `ClusterData` for the fields. `id` is what a job's
        `compute_cluster_id` points at.
        """
        return self._send_request("datachain/clusters/", {}, method="GET")

    # Pipeline API
    def create_pipeline(
        self,
        datasets: list[str],
        team_name: str | None = None,
        review: bool = False,
    ) -> Response[Any]:
        values = {
            "datasets": datasets,
            "review": review,
        }
        return self._send_request(
            "datachain/pipeline/trigger",
            data=values,
            method="POST",
        )

    def get_pipeline(self, name: str) -> Response[Any]:
        values = {
            "name": name,
        }
        return self._send_request("datachain/pipeline/status", values, method="GET")

    def list_pipelines(
        self,
        status: str | None = None,
        limit: int = 20,
        search: str | None = None,
    ) -> Response[Any]:
        values = {
            "status": [status.upper()] if status else None,
            "limit": limit,
            "search": search,
        }
        return self._send_request("datachain/pipeline/list", values, method="GET")

    def pause_pipeline(self, name: str) -> Response[Any]:
        values = {
            "name": name,
        }
        return self._send_request("datachain/pipeline/pause", values, method="POST")

    def resume_pipeline(self, name: str) -> Response[Any]:
        values = {
            "name": name,
        }
        return self._send_request("datachain/pipeline/resume", values, method="POST")

    def remove_job_from_pipeline(self, name: str, job_id: str) -> Response[Any]:
        values = {
            "name": name,
            "job_id": job_id,
        }
        return self._send_request(
            "datachain/pipeline/remove-job",
            values,
            method="POST",
        )
