import io
import json

import msgpack
import pytest

from datachain.error import DataChainError
from datachain.remote.studio import StudioClient
from datachain.utils import STUDIO_URL

REASON = "Access denied for this account."
FALLBACK = "Not authorized for the team team_name"


def msgpack_route(client, requests_mock, body):
    requests_mock.post(f"{STUDIO_URL}/api/datachain/ls", status_code=403, content=body)
    with pytest.raises(DataChainError) as exc_info:
        list(client.ls(["s3://bucket"]))
    return str(exc_info.value)


def json_route(client, requests_mock, body):
    requests_mock.get(
        f"{STUDIO_URL}/api/datachain/datasets", status_code=403, content=body
    )
    return client.ls_datasets().message


def multipart_route(client, requests_mock, body):
    requests_mock.post(
        f"{STUDIO_URL}/api/datachain/jobs/files", status_code=403, content=body
    )
    return client.upload_file(io.BytesIO(b"x"), "x.py").message


@pytest.mark.parametrize("route", [msgpack_route, json_route, multipart_route])
@pytest.mark.parametrize(
    "body,expected",
    [
        pytest.param(json.dumps({"message": REASON}).encode(), REASON, id="json"),
        pytest.param(b"", FALLBACK, id="empty"),
        pytest.param(b"<html>Forbidden</html>", FALLBACK, id="not-encoded"),
        pytest.param(b"<html>Acc\xe8s refus\xe9</html>", FALLBACK, id="not-utf8"),
        pytest.param(b"[]", FALLBACK, id="not-an-object"),
        pytest.param(b"{}", FALLBACK, id="no-message"),
    ],
)
def test_forbidden_message(requests_mock, studio_token, route, body, expected):
    assert route(StudioClient(), requests_mock, body) == expected


def test_forbidden_message_msgpack(requests_mock, studio_token):
    body = msgpack.packb({"message": REASON})
    assert msgpack_route(StudioClient(), requests_mock, body) == REASON
