import asyncio
import contextvars
import inspect
import pickle
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import botocore.session
import pytest
from aiobotocore.awsrequest import AioAWSResponse
from aiobotocore.session import AioSession
from botocore.exceptions import ClientError
from botocore.utils import parse_timestamp
from fsspec.asyn import get_loop, sync

from datachain.cache import Cache
from datachain.client import s3 as s3_mod
from datachain.client.s3 import (
    _FIELDS,
    ClientS3,
    _fields,
    _handle_200_error,
    _parse_timestamp,
    _rows_page,
)
from datachain.client.writeconfig import WriteConfig
from datachain.lib.file import File
from datachain.node import DirType, Node
from datachain.nodes_thread_pool import NodeChunk


@pytest.mark.parametrize("streaming", [True, False])
def test_write_kwargs_maps_all_fields(streaming):
    # s3fs forwards extra kwargs into s3_additional_kwargs (boto3 put_object /
    # multipart args), including the raw write_options escape hatch.
    cfg = WriteConfig(
        content_type="application/pdf",
        content_disposition="attachment",
        cache_control="max-age=3600",
        content_encoding="gzip",
        metadata={"a": "b"},
        write_options={"ACL": "public-read"},
    )
    assert ClientS3._write_kwargs(cfg, streaming=streaming) == {
        "ContentType": "application/pdf",
        "ContentDisposition": "attachment",
        "CacheControl": "max-age=3600",
        "ContentEncoding": "gzip",
        "Metadata": {"a": "b"},
        "ACL": "public-read",
    }


def test_write_kwargs_empty_config_maps_nothing():
    assert ClientS3._write_kwargs(WriteConfig(), streaming=False) == {}


@pytest.fixture
def nodes():
    return iter(
        [
            make_size_node(11, DirType.DIR, "a/f1", 100),
            make_size_node(12, DirType.FILE, "b/f2", 100),
            make_size_node(13, DirType.FILE, "c/f3", 100),
            make_size_node(14, DirType.FILE, "d/", 100),
            make_size_node(15, DirType.FILE, "e/f5", 100),
            make_size_node(16, DirType.DIR, "f/f6", 100),
            make_size_node(17, DirType.FILE, "g/f7", 100),
        ]
    )


def make_size_node(node_id, dir_type, path, size):
    return Node(
        node_id,
        dir_type=dir_type,
        path=path,
        size=size,
    )


class FakeCache:
    def contains(self, _):
        return False


def make_chunks(nodes, *args, **kwargs):
    return NodeChunk(FakeCache(), "s3://foo", nodes, *args, **kwargs)


def test_node_bucket_the_only_item():
    bkt = make_chunks(iter([make_size_node(20, DirType.FILE, "file.csv", 100)]), 201)

    result = next(bkt)
    assert len(result) == 1
    assert next(bkt, None) is None


def test_node_bucket_the_only_item_over_limit():
    bkt = make_chunks(iter([make_size_node(20, DirType.FILE, "file.csv", 100)]), 1)

    result = next(bkt)
    assert len(result) == 1
    assert next(bkt, None) is None


def test_node_bucket_the_last_one():
    bkt = make_chunks(iter([make_size_node(20, DirType.FILE, "file.csv", 100)]), 1)

    next(bkt)
    with pytest.raises(StopIteration):
        next(bkt)


def test_node_bucket_basic(nodes):
    bkt = list(make_chunks(nodes, 201))

    assert len(bkt) == 2
    assert len(bkt[0]) == 3
    assert len(bkt[1]) == 1


def test_node_bucket_full_split(nodes):
    bkt = list(make_chunks(nodes, 0))

    assert len(bkt) == 4
    assert len(bkt[0]) == 1
    assert len(bkt[1]) == 1
    assert len(bkt[2]) == 1
    assert len(bkt[3]) == 1


@pytest.mark.parametrize(
    "value",
    [
        "2026-09-30T23:00:00.000Z",
        "2026-09-30T23:00:00Z",
        "Wed, 30 Sep 2026 23:00:00 GMT",
        1790809200,
    ],
)
def test_parse_timestamp_matches_botocore(value):
    assert _parse_timestamp(value) == parse_timestamp(value)


LISTING = (
    '<?xml version="1.0" encoding="UTF-8"?><ListVersionsResult '
    'xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><Name>b</Name><Prefix>p/</Prefix>'
    "<KeyMarker></KeyMarker><VersionIdMarker></VersionIdMarker><MaxKeys>2</MaxKeys>"
    "<EncodingType>url</EncodingType><IsTruncated>true</IsTruncated>"
    "<NextKeyMarker>p%2Fb</NextKeyMarker><NextVersionIdMarker>v2</NextVersionIdMarker>"
    "<Version><Key>p%2Fa</Key><VersionId>v1</VersionId><IsLatest>true</IsLatest>"
    "<LastModified>2026-09-30T23:00:00.000Z</LastModified><ETag>&quot;e&quot;</ETag>"
    "<ChecksumAlgorithm>CRC32</ChecksumAlgorithm><Size>3</Size>"
    "<StorageClass>STANDARD</StorageClass><Owner><ID>o</ID></Owner>"
    "<RestoreStatus><IsRestoreInProgress>false</IsRestoreInProgress>"
    "<RestoreExpiryDate>2026-10-01T00:00:00.000Z</RestoreExpiryDate></RestoreStatus>"
    "</Version><DeleteMarker><Key>p%2Fb</Key><VersionId>v2</VersionId>"
    "<IsLatest>false</IsLatest><LastModified>2026-09-30T23:00:00.000Z</LastModified>"
    "</DeleteMarker><CommonPrefixes><Prefix>p%2Fc%2F</Prefix></CommonPrefixes>"
    "</ListVersionsResult>"
)


@pytest.mark.parametrize("operation", ["ListObjectVersions", "ListObjectsV2"])
def test_listing_parser_matches_botocore(operation):
    from aiobotocore.parsers import AioRestXMLParser
    from botocore.session import get_session
    from fsspec.asyn import get_loop, sync

    from datachain.client.s3 import _ListingParser

    body = LISTING.encode()
    if operation == "ListObjectsV2":
        body = (
            body.replace(b"ListVersionsResult", b"ListBucketResult")
            .replace(b"<Version>", b"<Contents>")
            .replace(b"</Version>", b"</Contents>")
        )
    shape = (
        get_session().get_service_model("s3").operation_model(operation).output_shape
    )

    async def parse(parser):
        response = {"status_code": 200, "headers": {}, "body": body}
        parsed = parser.parse(response, shape)
        return await parsed if inspect.isawaitable(parsed) else parsed

    expected = sync(get_loop(), parse, AioRestXMLParser())
    assert sync(get_loop(), parse, _ListingParser()) == expected


@pytest.mark.parametrize(
    "operation,body,status",
    [
        ("ListObjectsV2", b"<Error><Code>InternalError</Code></Error>", 200),
        ("CompleteMultipartUpload", b"<Error><Code>InternalError</Code></Error>", 500),
        ("CompleteMultipartUpload", b"<CompleteMultipartUploadResult/>", 200),
    ],
)
def test_200_error_check(operation, body, status):
    model = botocore.session.get_session().get_service_model("s3")
    response = {"status_code": 200, "body": body, "headers": {}}
    _handle_200_error(model.operation_model(operation), response)
    assert response["status_code"] == status


@pytest.mark.parametrize(
    "bucket, in_order", [("bucket", True), ("bucket--usw2-az1--x-s3", False)]
)
def test_directory_buckets_list_out_of_key_order(bucket, in_order):
    assert ClientS3(bucket, {}, None)._lists_in_key_order() is in_order


def test_r2_lists_out_of_key_order(mocker):
    client = ClientS3("bucket", {}, None)
    endpoint = "https://a.r2.cloudflarestorage.com"
    client._fs = mocker.Mock(_s3=mocker.Mock(meta=mocker.Mock(endpoint_url=endpoint)))
    assert not client._lists_in_key_order()


@pytest.mark.parametrize("versions", [False, True])
@pytest.mark.parametrize("requester_pays", [False, True])
def test_listing_pays_as_requester_when_asked(versions, requester_pays):
    s3 = MagicMock()
    s3.list_objects_v2 = s3.list_object_versions = AsyncMock(return_value={})
    req_kw = {"RequestPayer": "requester"} if requester_pays else {}
    client = _listing_client(versions, s3, req_kw=req_kw)

    sync(get_loop(), client._list_page, "", "", None, lambda _: True)

    sent = s3.list_objects_v2.call_args.kwargs
    assert sent.get("RequestPayer") == ("requester" if requester_pays else None)


def test_listing_fields_are_kept_once_per_shape_name():
    def shape():
        model = botocore.session.get_session().get_service_model("s3")
        return model.operation_model("ListObjectVersions").output_shape

    _fields(shape(), "")
    kept = len(_FIELDS)
    _fields(shape(), "")

    assert len(_FIELDS) == kept


PAGE = (
    b'<?xml version="1.0" encoding="UTF-8"?>\n<ListBucketResult '
    b'xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><Name>b</Name>'
    b"<KeyCount>1</KeyCount><MaxKeys>1000</MaxKeys><IsTruncated>false</IsTruncated>"
    b"<Contents><Key>a</Key><LastModified>2026-09-30T23:00:00.000Z</LastModified>"
    b"<ETag>&quot;e&quot;</ETag><Size>1</Size></Contents></ListBucketResult>"
)
ERROR_200 = b"<Error><Code>InternalError</Code><Message>retry</Message></Error>"
MALFORMED = PAGE.replace(b"</Key>", b"</Kee>")
TRUNCATED = PAGE[:-40]


@pytest.fixture
def s3_bodies(mocker):
    """An S3 endpoint that answers every list request with the next body."""
    bodies: list[bytes] = []
    requests: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            body = bodies.pop(0) if len(bodies) > 1 else bodies[0]
            self.send_response(200)
            self.send_header("Content-Type", "application/xml")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    mocker.patch("botocore.retryhandler.random.random", return_value=0.0)  # no backoff
    fs = ClientS3.create_fs(
        key="k",
        secret="s",  # noqa: S106
        client_kwargs={"endpoint_url": f"http://127.0.0.1:{server.server_port}"},
        config_kwargs={"retries": {"mode": "legacy"}},
        skip_instance_cache=True,
    )

    def page(*answers, versions=False, delimiter="", patterns=True):
        bodies[:] = answers
        requests.clear()
        client = ClientS3("b", {"version_aware": versions}, None)
        client._fs = fs
        client._unversioned = not versions  # these bodies are pages, not versioning
        if not patterns:
            client._declined_pages = 3
        fs.version_aware = versions
        return (
            sync(get_loop(), client._list_page, "", "", None, delimiter=delimiter),
            len(requests),
        )

    def listed(*answers, versions=False):
        listed_page, count = page(*answers, versions=versions)
        return [r.path for r in listed_page.rows], count

    listed.page = page
    listed.fs = fs
    listed.bodies = bodies
    yield listed
    server.shutdown()
    server.server_close()


def _as_versions_xml(body: bytes) -> bytes:
    version = b"<Version><VersionId>v1</VersionId><IsLatest>true</IsLatest>"
    return (
        body.replace(b"ListBucketResult", b"ListVersionsResult")
        .replace(b"<Contents>", version)
        .replace(b"</Contents>", b"</Version>")
    )


NBSP_TAG = PAGE.replace(b"</Size>", "</Size><StorageClass\u00a0/>".encode())


@pytest.mark.parametrize("versions", [False, True])
@pytest.mark.parametrize(
    "answers, keys, requests",
    [
        ([PAGE], ["a"], 1),
        ([PAGE + b"<!-- trailing comment -->"], ["a"], 1),
        ([b""], [], 1),
        ([MALFORMED, PAGE], ["a"], 2),
        ([TRUNCATED, PAGE], ["a"], 2),
        ([ERROR_200, PAGE], ["a"], 2),
        ([NBSP_TAG, PAGE], ["a"], 2),
        ([PAGE.replace(b"</Key>", b"\x0b</Key>"), PAGE], ["a"], 2),
        ([PAGE.replace(b"</Key>", "\ufffe".encode() + b"</Key>"), PAGE], ["a"], 2),
        ([PAGE.replace(b"version", b"VERSION"), PAGE], ["a"], 2),
        ([PAGE.replace(b"s3.amazonaws.com/doc/", b"doc.s3.amazonaws.com/")], ["a"], 1),
    ],
    ids=[
        "valid",
        "comment",
        "empty",
        "malformed",
        "truncated",
        "error",
        "nbsp-tag",
        "control",
        "nonchar",
        "upper-decl",
        "gcs-xml",
    ],
)
def test_s3_listing_retries_only_a_bad_200(
    s3_bodies, versions, answers, keys, requests
):
    bodies = [_as_versions_xml(b) if versions else b for b in answers]
    assert s3_bodies(*bodies, versions=versions) == (keys, requests)


@pytest.mark.parametrize(
    "body", [MALFORMED, TRUNCATED, ERROR_200], ids=["malformed", "truncated", "error"]
)
def test_s3_listing_gives_up_on_a_bad_200_at_the_retry_limit(s3_bodies, body):
    with pytest.raises(ClientError) as e:
        s3_bodies(body)
    assert e.value.response["ResponseMetadata"]["HTTPStatusCode"] == 500


def test_s3_filesystem_pickles():
    fs = ClientS3.create_fs(
        anon=True,
        client_kwargs={"region_name": "us-east-1"},
        skip_instance_cache=True,
    )
    fs.connect()

    assert isinstance(pickle.loads(pickle.dumps(fs)), type(fs))  # noqa: S301


def test_s3_sessions_parse_listings_and_take_new_credentials(monkeypatch):
    from datachain.client.s3 import _ListingParser

    def credentials(region):
        fs = ClientS3.create_fs(client_kwargs={"region_name": region})
        fs.connect()
        parser = fs.s3._endpoint._response_parser_factory.create_parser("rest-xml")
        return fs.s3._request_signer._credentials.access_key, parser

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "KEY_A")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    first, parser = credentials("us-east-1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "KEY_B")
    second, _ = credentials("us-west-2")

    assert (first, second) == ("KEY_A", "KEY_B")
    assert isinstance(parser, _ListingParser)


@pytest.mark.parametrize("refresh", ["explicit", "closed_http_sessions"])
def test_s3_sessions_keep_the_listing_parser_on_refresh(refresh):
    fs = ClientS3.create_fs(
        anon=True,
        client_kwargs={"region_name": "us-east-1"},
        skip_instance_cache=True,
    )
    fs.connect()
    if refresh == "explicit":
        fs.connect(refresh=True)
    else:
        sync(get_loop(), fs.s3._endpoint.http_session.close)
        fs.connect()

    factory = fs.s3._endpoint._response_parser_factory
    assert type(factory).__name__ == "_ParserFactory"


def test_s3_injected_session_refreshes():
    from aiobotocore.session import AioSession

    session = AioSession()
    fs = ClientS3.create_fs(
        anon=True,
        session=session,
        client_kwargs={"region_name": "us-east-1"},
        skip_instance_cache=True,
    )
    fs.connect()
    fs.connect(refresh=True)

    assert fs.session is session


def test_listing_parser_hooks_only_the_synchronous_parse():
    from datachain.client.s3 import _ListingParser

    # aiobotocore before 2.22 parses synchronously: an async override breaks it
    assert "parse" not in vars(_ListingParser)
    assert not inspect.iscoroutinefunction(_ListingParser._do_parse)


def _listing_client(versions, s3, bucket="bucket", req_kw=None):
    if not isinstance(s3.get_bucket_versioning, AsyncMock):
        s3.get_bucket_versioning = AsyncMock(return_value={"Status": "Enabled"})
    client = ClientS3(bucket, {}, None)
    client._fs = MagicMock(
        version_aware=versions,
        req_kw=req_kw or {},
        _s3=s3,
        set_session=AsyncMock(),
        get_s3=AsyncMock(return_value=s3),
    )
    return client


@pytest.mark.parametrize(
    "versions, token, code",
    [
        (True, None, "AccessDenied"),
        (True, ("k", "v"), "NotImplemented"),
        (False, None, "NotImplemented"),
    ],
    ids=["first-page", "after-first-page", "non-versioned"],
)
def test_list_page_errors(versions, token, code):
    error = ClientError({"Error": {"Code": code}}, "ListObjectVersions")
    s3 = MagicMock(
        list_object_versions=AsyncMock(side_effect=error),
        list_objects_v2=AsyncMock(side_effect=error),
    )
    client = _listing_client(versions, s3)

    with pytest.raises(ClientError, match=code):
        sync(get_loop(), client._list_page, "", "", token)
    assert not s3.list_objects_v2.call_count if versions else True


def _error(code, operation="ListObjectVersions"):
    return ClientError({"Error": {"Code": code}}, operation)


@pytest.mark.parametrize(
    "version_aware, bucket, endpoint, versioning, probe, lists_versions",
    [
        (True, "b", "", {}, None, False),
        (True, "b", "", {"Status": "Enabled"}, None, True),
        (True, "b", "", {"Status": "Suspended"}, None, True),
        (True, "b", "", _error("AccessDenied", "GetBucketVersioning"), {}, True),
        (
            True,
            "b",
            "",
            _error("AccessDenied", "GetBucketVersioning"),
            _error("AccessDenied"),
            False,
        ),
        (
            True,
            "b",
            "",
            _error("NotImplemented", "GetBucketVersioning"),
            _error("NotImplemented"),
            False,
        ),
        (False, "b", "", None, None, False),
        (True, "b--usw2-az1--x-s3", "", None, None, False),
        (True, "b", "https://a.r2.cloudflarestorage.com", None, None, False),
    ],
    ids=[
        "never-versioned",
        "enabled",
        "suspended",
        "check-denied",
        "check-and-versions-denied",
        "no-version-support",
        "versions-not-asked",
        "directory-bucket",
        "r2",
    ],
)
def test_list_page_lists_versions_only_where_the_bucket_may_hold_them(
    version_aware, bucket, endpoint, versioning, probe, lists_versions
):
    probes = [] if probe is None else [probe]
    s3 = MagicMock(
        get_bucket_versioning=AsyncMock(side_effect=[versioning]),
        list_object_versions=AsyncMock(side_effect=[*probes, {}, {}]),
        list_objects_v2=AsyncMock(return_value={}),
    )
    s3.meta.endpoint_url = endpoint
    client = _listing_client(version_aware, s3, bucket)

    for _ in range(2):
        sync(get_loop(), client._list_page, "", "", None)

    assert s3.get_bucket_versioning.call_count == int(versioning is not None)
    assert s3.list_object_versions.call_count == len(probes) + 2 * lists_versions
    assert s3.list_objects_v2.call_count == 2 * (not lists_versions)


@pytest.mark.parametrize(
    "check, probe",
    [("InternalError", None), ("AccessDenied", "NoSuchBucket")],
    ids=["check-fails", "check-denied-probe-fails"],
)
def test_a_versions_check_raises_errors_other_than_denials(check, probe):
    s3 = MagicMock(
        get_bucket_versioning=AsyncMock(
            side_effect=_error(check, "GetBucketVersioning")
        ),
        list_object_versions=AsyncMock(side_effect=_error(probe or "Unexpected")),
        list_objects_v2=AsyncMock(return_value={}),
    )
    client = _listing_client(True, s3)

    with pytest.raises(ClientError, match=probe or check):
        sync(get_loop(), client._list_page, "", "", None)
    assert s3.list_object_versions.call_count == int(probe is not None)
    assert not s3.list_objects_v2.called


def test_each_listing_settles_its_versions_before_its_first_page():
    s3 = MagicMock(
        get_bucket_versioning=AsyncMock(side_effect=[{}, {"Status": "Enabled"}]),
        list_object_versions=AsyncMock(return_value={}),
        list_objects_v2=AsyncMock(return_value={}),
    )
    client = _listing_client(True, s3)

    async def listing(method):
        return [page async for page in client.scandir("", method)]

    for method in ("default", "level"):
        sync(get_loop(), listing, method)

    assert s3.get_bucket_versioning.call_count == 2
    assert s3.list_objects_v2.call_count == s3.list_object_versions.call_count == 1


@pytest.mark.parametrize("outcome", ["cancelled_error", "cancelled_ok", "failed"])
def test_non_scan_bucket_versioning_failure_or_cancel_does_not_poison_scans(outcome):
    started = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def get_bucket_versioning(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            if outcome == "failed":
                raise _error("InternalError", "GetBucketVersioning")
            started.set()
            await release.wait()
            if outcome == "cancelled_error":
                raise _error("InternalError", "GetBucketVersioning")
            return {}
        return {"Status": "Enabled"}

    s3 = MagicMock(
        get_bucket_versioning=AsyncMock(side_effect=get_bucket_versioning),
        list_object_versions=AsyncMock(return_value={}),
        list_objects_v2=AsyncMock(return_value={}),
    )
    client = _listing_client(True, s3)

    async def scenario():
        if outcome == "failed":
            with pytest.raises(ClientError, match="InternalError"):
                await client._check_bucket_versioning()
        else:
            caller = asyncio.create_task(client._check_bucket_versioning())
            await asyncio.wait_for(started.wait(), timeout=5)
            caller.cancel()
            with pytest.raises(asyncio.CancelledError):
                await caller
            bg = client._bucket_versioning_task
            assert bg is not None
            release.set()
            await asyncio.gather(bg, return_exceptions=True)

        assert client._bucket_versioning_task is None
        return [page async for page in client.scandir("", "default")]

    sync(get_loop(), scenario)

    assert calls == 2
    assert s3.list_object_versions.call_count == 1
    assert not s3.list_objects_v2.called


@pytest.mark.parametrize("canonical", [False, True])
def test_configured_boto3_aliases_reach_s3_credentials(monkeypatch, canonical):
    from fsspec.config import conf

    aliases = {
        "aws_access_key_id": "alias-key",
        "aws_secret_access_key": "alias-secret",
        "aws_session_token": "alias-token",
    }
    monkeypatch.setitem(conf, "s3", aliases)
    kwargs = {"key": "key", "secret": "secret", "token": "token"} if canonical else {}
    fs = ClientS3.create_fs(anon=False, skip_instance_cache=True, **kwargs)
    fs.connect()
    credentials = fs.s3._request_signer._credentials
    prefix = "" if canonical else "alias-"
    assert (credentials.access_key, credentials.secret_key, credentials.token) == (
        f"{prefix}key",
        f"{prefix}secret",
        f"{prefix}token",
    )
    assert not aliases.keys() & fs.kwargs.keys()


@pytest.mark.parametrize("method", ["create_fs", "bucket_status"])
@pytest.mark.parametrize(
    "config_names", [("key", "secret", "token"), ("aws_key", "aws_secret", "aws_token")]
)
@pytest.mark.parametrize(
    "explicit_names",
    [
        ("aws_key", "aws_secret", "aws_token"),
        ("aws_access_key_id", "aws_secret_access_key", "aws_session_token"),
    ],
)
def test_explicit_credential_aliases_override_fsspec_defaults(
    monkeypatch, method, config_names, explicit_names
):
    from fsspec.config import conf

    monkeypatch.setitem(
        conf, "s3", dict(zip(config_names, ["configured"] * 3, strict=True))
    )
    kwargs = dict(
        zip(
            explicit_names,
            ["explicit-key", "explicit-secret", "explicit-token"],
            strict=True,
        )
    )

    def check(fs):
        fs.connect()
        credentials = fs.s3._request_signer._credentials
        assert (credentials.access_key, credentials.secret_key, credentials.token) == (
            "explicit-key",
            "explicit-secret",
            "explicit-token",
        )

    if method == "create_fs":
        check(ClientS3.create_fs(**kwargs, anon=False, skip_instance_cache=True))
    else:

        def head(fs, name):
            if fs.anon:
                return 403, None
            check(fs)
            return 200, None

        monkeypatch.setattr("datachain.client.s3._head_bucket", head)
        assert ClientS3.bucket_status("bucket", **kwargs).access == "authenticated"


@pytest.mark.parametrize("method", ["create_fs", "bucket_status"])
def test_explicit_connection_aliases_override_fsspec_defaults(monkeypatch, method):
    from fsspec.config import conf

    monkeypatch.setitem(
        conf,
        "s3",
        {
            "client_kwargs": {"endpoint_url": "http://configured"},
            "config_kwargs": {"region_name": "us-west-2"},
        },
    )

    def check(fs):
        assert fs.client_kwargs["endpoint_url"] == "http://explicit"
        assert fs.config_kwargs["region_name"] == "eu-central-1"

    kwargs = {"aws_endpoint_url": "http://explicit", "region_name": "eu-central-1"}
    if method == "create_fs":
        check(ClientS3.create_fs(**kwargs, anon=False, skip_instance_cache=True))
    else:

        def head(fs, name):
            check(fs)
            return 200, None

        monkeypatch.setattr("datachain.client.s3._head_bucket", head)
        assert ClientS3.bucket_status("bucket", **kwargs).access == "anonymous"


def test_bucket_status_accepts_configured_boto3_aliases(monkeypatch):
    from fsspec.config import conf

    monkeypatch.setitem(
        conf,
        "s3",
        {"aws_access_key_id": "key", "aws_secret_access_key": "secret"},
    )
    probes = []

    def head(fs, name):
        probes.append(fs.anon)
        fs.connect()
        if fs.anon:
            return 403, None
        assert fs.s3._request_signer._credentials.access_key == "key"
        return 200, None

    monkeypatch.setattr("datachain.client.s3._head_bucket", head)
    assert ClientS3.bucket_status("bucket").access == "authenticated"
    assert probes == [True, False]


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("code", ["AccessDenied", "NotImplemented"])
def test_explicit_all_does_not_silently_fall_back(strict, code):
    s3 = MagicMock(
        get_bucket_versioning=AsyncMock(
            side_effect=_error(code, "GetBucketVersioning")
        ),
        list_object_versions=AsyncMock(side_effect=_error(code)),
        list_objects_v2=AsyncMock(return_value={}),
    )
    s3.meta.endpoint_url = "https://s3.amazonaws.com"
    client = _listing_client(True, s3)
    client.fs_kwargs[client._REQUIRE_VERSIONS] = strict
    if strict:
        with pytest.raises(ClientError, match=code):
            sync(get_loop(), client._list_page, "", "", None)
        assert not s3.list_objects_v2.called
    else:
        sync(get_loop(), client._list_page, "", "", None)
        assert s3.list_objects_v2.called
        assert not client._versions_complete


@pytest.mark.parametrize(
    "bucket,endpoint",
    [("b", "https://x.r2.cloudflarestorage.com"), ("b--usw2-az1--x-s3", "")],
)
def test_explicit_all_accepts_known_stores_without_history(bucket, endpoint):
    s3 = MagicMock(list_objects_v2=AsyncMock(return_value={}))
    s3.meta.endpoint_url = endpoint
    client = _listing_client(True, s3, bucket)
    client.fs_kwargs[client._REQUIRE_VERSIONS] = True
    sync(get_loop(), client._list_page, "", "", None)
    assert client._versions_complete
    assert s3.list_objects_v2.called
    assert not s3.get_bucket_versioning.called


def test_strict_listing_intent_survives_worker_but_not_sdk(mocker):
    from datachain.client.listing_worker import _child_client

    config = {"version_aware": True, ClientS3._REQUIRE_VERSIONS: True}
    parent = ClientS3("bucket", config, None)
    child, _ = _child_client(
        pickle.loads(  # noqa: S301
            pickle.dumps(
                (
                    type(parent),
                    parent.name,
                    parent.fs_kwargs,
                    None,
                    parent.LIST_PAGE_SIZE,
                    "",
                    None,
                    False,
                )
            )
        )
    )
    assert child.fs_kwargs[ClientS3._REQUIRE_VERSIONS]
    create = mocker.patch.object(ClientS3, "create_fs", return_value=MagicMock())
    assert child.fs is create.return_value
    create.assert_called_once_with(version_aware=True)
    assert config == {"version_aware": True, ClientS3._REQUIRE_VERSIONS: True}


def test_parent_verifies_history_before_starting_listing_workers(mocker):
    s3 = MagicMock(get_bucket_versioning=AsyncMock(return_value={"Status": "Enabled"}))
    s3.meta.endpoint_url = "https://s3.amazonaws.com"
    client = _listing_client(True, s3)
    client.fs_kwargs[client._REQUIRE_VERSIONS] = True
    seen = []

    def pool(parent, prefix, size, *, unversioned=None):
        seen.append(
            (s3.get_bucket_versioning.call_count, unversioned, parent._unversioned)
        )

    mocker.patch("datachain.client.listing_worker.LIST_PROCESSES", 1)
    mocker.patch("datachain.client.listing_worker.Pool", side_effect=pool)
    mocker.patch(
        "datachain.client.fsspec.RangeListing", return_value=MagicMock(run=AsyncMock())
    )
    sync(get_loop(), client._fetch_prefix, "", MagicMock())
    assert seen == [(1, False, None)]


WHEN = _parse_timestamp("2026-09-30T23:00:00.000Z")
FOLDER = b"<CommonPrefixes><Prefix>p/z+1%26/</Prefix></CommonPrefixes>"


def _page(body: bytes, op: str = "ListObjectsV2"):
    model = botocore.session.get_session().get_service_model("s3")
    shape = model.operation_model(op).output_shape
    return _rows_page(body, shape, "s3://b")


ENCODED = (
    PAGE.replace(b"<Key>a</Key>", b"<Key>p/a+b%26c</Key>")
    .replace(
        b"<IsTruncated>false</IsTruncated>",
        b"<EncodingType>url</EncodingType><IsTruncated>true</IsTruncated>"
        b"<NextContinuationToken>t+1</NextContinuationToken>",
    )
    .replace(b"</Contents>", b"</Contents>" + FOLDER)
)
VERSIONS = (
    b'<?xml version="1.0" encoding="UTF-8"?>\n<ListVersionsResult '
    b'xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><Name>b</Name>'
    b"<MaxKeys>1000</MaxKeys><EncodingType>url</EncodingType>"
    b"<IsTruncated>true</IsTruncated><NextKeyMarker>p/d+1%26</NextKeyMarker>"
    b"<NextVersionIdMarker>v2</NextVersionIdMarker>"
    b"<Version><Key>p/a+b%26c</Key><VersionId>v1</VersionId><IsLatest>true</IsLatest>"
    b"<LastModified>2026-09-30T23:00:00.000Z</LastModified>"
    b"<ETag>&quot;e&quot;</ETag><Size>1</Size></Version>"
    b"<DeleteMarker><Key>p/d+1%26</Key><VersionId>v2</VersionId><IsLatest>true</IsLatest>"
    b"<LastModified>2026-09-30T23:00:00.000Z</LastModified></DeleteMarker>"
    + FOLDER
    + b"</ListVersionsResult>"
)


def test_patterns_read_a_page_as_s3_writes_it(s3_bodies):
    assert _page(ENCODED) is not None
    assert _page(VERSIONS, "ListObjectVersions") is not None

    page, count = s3_bodies.page(ENCODED, versions=False, delimiter="/")
    versions, v_count = s3_bodies.page(VERSIONS, versions=True, delimiter="/")

    assert (count, v_count) == (1, 1)
    assert [tuple(r) for r in page.rows] == [
        ("s3://b", "p/a b&c", 1, "", "e", True, WHEN, None, "", False)
    ]
    assert (page.folders, page.last, page.token) == (("p/z 1&/",), "p/z 1&/", "t+1")
    assert [tuple(r) for r in versions.rows] == [
        ("s3://b", "p/a b&c", 1, "v1", "e", True, WHEN, None, "", False),
        ("s3://b", "p/d 1&", 0, "v2", "", False, WHEN, None, "", True),
    ]
    assert (versions.folders, versions.last, versions.token) == (
        ("p/z 1&/",),
        "p/z 1&/",
        ("p/d 1&", "v2"),
    )


@pytest.mark.parametrize(
    "version_xml,expected_version",
    [
        (b"<VersionId>null</VersionId>", "null"),
        (b"<VersionId/>", ""),
        (b"<VersionId />", ""),
        (b"<VersionId></VersionId>", ""),
    ],
    ids=["null-version", "self-closing", "self-closing-space", "empty-tag"],
)
def test_patterns_parse_delete_marker_null_and_empty_version_id(
    s3_bodies, version_xml, expected_version
):
    body = (
        b'<?xml version="1.0" encoding="UTF-8"?>\n<ListVersionsResult '
        b'xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><Name>b</Name>'
        b"<MaxKeys>1000</MaxKeys><IsTruncated>false</IsTruncated>"
        b"<DeleteMarker><Key>deleted.txt</Key>"
        + version_xml
        + b"<IsLatest>true</IsLatest>"
        b"<LastModified>2026-09-30T23:00:00.000Z</LastModified></DeleteMarker>"
        b"</ListVersionsResult>"
    )
    fast = _page(body, "ListObjectVersions")
    assert fast is not None
    expected = [
        ("s3://b", "deleted.txt", 0, expected_version, "", False, WHEN, None, "", True)
    ]
    assert [tuple(r) for r in fast["FileRows"]] == expected

    page, _ = s3_bodies.page(body, versions=True)
    assert [tuple(r) for r in page.rows] == expected

    fallback_body = body.replace(b"<Name>", b"<!-- fallback --><Name>")
    assert _page(fallback_body, "ListObjectVersions") is None
    fallback_page, _ = s3_bodies.page(fallback_body, versions=True)
    assert [tuple(r) for r in fallback_page.rows] == expected


@pytest.mark.parametrize("versions", [False, True])
@pytest.mark.parametrize(
    "old, new, key",
    [
        (b"<Name>", b"<!-- c --><Name>", "a"),
        (b"<Size>1</Size>", b"<Size>1</Size><Extra/>", "a"),
        (b"</Key>", b"&#13;</Key>", "a\r"),
        (b"</Key>", b"\r</Key>", "a\n"),
        (b'"1.0" encoding="UTF-8"', b"'1.0' encoding='utf-8'", "a"),
    ],
    ids=["comment", "unknown-field", "char-reference", "cr", "single-quoted-decl"],
)
def test_elementtree_reads_a_page_the_patterns_do_not(
    s3_bodies, versions, old, new, key
):
    body = (_as_versions_xml(PAGE) if versions else PAGE).replace(old, new)
    op = "ListObjectVersions" if versions else "ListObjectsV2"

    assert _page(body, op) is None
    assert s3_bodies(body, versions=versions) == ([key], 1)


def test_client_stops_trying_patterns_after_three_declined_pages(
    s3_bodies, mocker, caplog
):
    declined = PAGE.replace(b"<Size>1</Size>", b"<Size>1</Size><Extra/>")
    spy = mocker.spy(s3_mod, "_rows_page")
    client = ClientS3("b", {"version_aware": False}, None)
    client._fs = s3_bodies.fs
    s3_bodies.fs.version_aware = False
    s3_bodies.bodies[:] = [declined, declined, declined, PAGE]

    with caplog.at_level("DEBUG", logger="datachain"):
        pages = [sync(get_loop(), client._list_page, "", "", None) for _ in range(4)]

    assert [[r.path for r in p.rows] for p in pages] == [["a"]] * 4
    assert spy.call_count == 3
    assert "reading pages with ElementTree" in caplog.text


ENTRY_A = (
    b"<Contents><Key>a&amp;lt;b&amp;c&lt;d&gt;&apos;&#34;&#39;</Key>"
    b"<LastModified>2026-09-30T23:00:00.000Z</LastModified>"
    b"<ETag>&quot;e1&quot;</ETag><ChecksumAlgorithm>CRC32</ChecksumAlgorithm>"
    b"<ChecksumType>FULL_OBJECT</ChecksumType><Size>1</Size>"
    b"<StorageClass>STANDARD</StorageClass>"
    b"<Owner><ID>o</ID><DisplayName>d</DisplayName></Owner></Contents>"
)
ENTRY_B = (
    b"<Contents><Key>b</Key>"
    b"<LastModified>2026-09-30T23:00:00.000Z</LastModified>"
    b"<ETag>&quot;e2&quot;</ETag><Size>2</Size>"
    b"<StorageClass \t\n/><Owner><ID/><DisplayName/></Owner></Contents>"
)
PAGE_ENTRY = (
    b"<Contents><Key>a</Key><LastModified>2026-09-30T23:00:00.000Z</LastModified>"
    b"<ETag>&quot;e&quot;</ETag><Size>1</Size></Contents>"
)


@pytest.mark.parametrize(
    "body",
    [
        PAGE.replace(b"UTF-8", b"utf-8"),
        PAGE.replace(PAGE_ENTRY, b""),
        PAGE.replace(PAGE_ENTRY, ENTRY_A + ENTRY_B + FOLDER),
        ENCODED,
        VERSIONS,
    ],
    ids=["utf-8-decl", "empty", "entities-and-checksums", "encoded", "versions"],
)
def test_patterns_agree_with_elementtree_on_accepted_pages(s3_bodies, body):
    versions = b"<ListVersionsResult" in body
    op = "ListObjectVersions" if versions else "ListObjectsV2"

    assert _page(body, op) is not None
    fast, _ = s3_bodies.page(body, versions=versions, delimiter="/")
    slow, _ = s3_bodies.page(body, versions=versions, delimiter="/", patterns=False)
    assert fast == slow


@pytest.mark.parametrize(
    "body, keys, folders",
    [
        # gap between entries: must decline so the second entry is not dropped
        (
            PAGE.replace(b"</Contents>", b"</Contents><Extra/>" + ENTRY_B),
            ["a", "b"],
            (),
        ),
        # trailing entry with reordered fields: must decline so it is not dropped
        (
            PAGE.replace(
                b"</Contents>",
                b"</Contents><Contents><Size>2</Size><Key>b</Key>"
                b"<LastModified>2026-09-30T23:00:00.000Z</LastModified>"
                b"<ETag>&quot;e2&quot;</ETag></Contents>",
            ),
            ["a", "b"],
            (),
        ),
        # nested entry inside another tag: must decline so it is not treated as root's
        (
            PAGE.replace(b"<Contents>", b"<Extra><Contents>").replace(
                b"</Contents>", b"</Contents></Extra>"
            ),
            [],
            (),
        ),
        # unread entry before matched entries: must decline so it is not skipped
        (
            PAGE.replace(
                b"<Contents>",
                b"<CommonPrefixes><Extra/><Prefix>z/</Prefix></CommonPrefixes><Contents>",
            ),
            ["a"],
            ("z/",),
        ),
    ],
    ids=["gap", "reordered-entry", "nested-entry", "unread-prefix"],
)
def test_elementtree_reads_entries_that_patterns_decline(
    s3_bodies, body, keys, folders
):
    assert _page(body) is None
    page, _ = s3_bodies.page(body, delimiter="/")
    assert ([r.path for r in page.rows], page.folders) == (keys, folders)


@pytest.mark.parametrize(
    "body",
    [
        PAGE + b"\xff",
        PAGE.replace(b"<Name>b</Name>", b"<Name>b</Tag>"),
        PAGE.replace(b"2026-09-30T23:00:00.000Z", b"not-a-date"),
        VERSIONS.replace(b"2026-09-30T23:00:00.000Z", b"not-a-date"),
        VERSIONS.replace(
            b"<LastModified>2026-09-30T23:00:00.000Z</LastModified></DeleteMarker>",
            b"<LastModified></LastModified></DeleteMarker>",
        ),
    ],
    ids=[
        "non-utf8",
        "bad-root-xml",
        "bad-object-date",
        "bad-marker-date",
        "empty-marker-date",
    ],
)
def test_patterns_decline_unparseable_pages(body):
    op = "ListObjectVersions" if b"<ListVersionsResult" in body else "ListObjectsV2"
    assert _page(body, op) is None


def test_s3_version_listing_retries_slowdown(mocker, monkeypatch):
    monkeypatch.delenv("AWS_RETRY_MODE", raising=False)
    monkeypatch.delenv("AWS_MAX_ATTEMPTS", raising=False)
    mocker.patch("aiobotocore.session.AioSession.get_scoped_config", return_value={})
    mocker.patch(
        "botocore.retries.standard.ExponentialBackoff.delay_amount", return_value=0
    )
    mocker.patch(
        "aiobotocore.retries.bucket.AsyncTokenBucket.acquire", return_value=True
    )
    slowdown = b"<Error><Code>SlowDown</Code><Message>Retry.</Message></Error>"
    slow = AioAWSResponse("", 503, {}, MagicMock(read=AsyncMock(return_value=slowdown)))
    ok = AioAWSResponse(
        "", 200, {}, MagicMock(read=AsyncMock(return_value=_as_versions_xml(PAGE)))
    )
    send = mocker.patch(
        "aiobotocore.endpoint.AioEndpoint._send", side_effect=[slow] * 5 + [ok]
    )
    client = ClientS3(
        "b",
        {"anon": True, "region_name": "us-east-1", "skip_instance_cache": True},
        None,
    )
    client._unversioned = False  # the replies are list pages only

    page = sync(get_loop(), client._list_page, "", "", ("0", "v0"))

    assert [row.path for row in page.rows] == ["a"]
    assert send.call_count == 6
    assert client.fs.s3.meta.config.retries["mode"] == "adaptive"


def test_checked_read_runs_on_the_loop_of_its_filesystem(tmp_path, monkeypatch):
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    ran_on = []

    async def read(self, file, length):
        ran_on.append(asyncio.get_running_loop())
        return b"meow"

    monkeypatch.setattr(ClientS3, "_read_checked", read)
    cache = Cache(str(tmp_path / "cache"), str(tmp_path / "tmp"))
    config = {"anon": True, "loop": loop, "skip_instance_cache": True}
    file = File(source="s3://bucket", path="cat", size=4, etag="e")
    try:
        assert ClientS3("bucket", config, cache).read_checked(file) == b"meow"
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join()
        loop.close()

    assert ran_on == [loop]


_UNEXPECTED, _INCOMPLETE, _CHANGED = "unexpected response", "incomplete", "changed in"
_SIZED = {"sized": True}
_OTHER_UNSIZED = {"sized": False, "version": "v2"}


@pytest.mark.parametrize(
    "versions,asked,status,content_range,content_length,body,headers,result",
    [
        (("v1", ""), (0, None), 200, None, 4, b"meow", {}, b"meow"),
        (("v1", ""), (0, 2), 206, "bytes 0-1/4", 2, b"me", {}, b"me"),
        (("v1", ""), (0, 2), 206, "bytes 0-1/4", None, b"me", {}, b"me"),
        (("v1", ""), (0, 16), 206, "bytes 0-3/4", 4, b"meow", {}, b"meow"),
        (("v1", ""), (0, 2), 200, None, 4, b"meow", {}, b"me"),
        (("v1",), (0, None), 200, None, None, b"meow", {}, b"meow"),
        (("v1", ""), (0, None), 200, None, 4, b"meow", {"version": "v1"}, b"meow"),
        (("",), (0, None), 200, None, None, b"meow", {}, None),
        (("",), (0, 2), 200, None, None, b"meow", {"etag": "other"}, None),
        (("v1", ""), (2, 4), 206, "bytes 2-3/4", 2, b"ow", _SIZED, b"ow"),
        (("v1", ""), (2, 9), 206, "bytes 2-3/4", 2, b"ow", _SIZED, b"ow"),
        (("v1", ""), (2, 4), 200, None, 4, b"meow", _SIZED, b"ow"),
        (("",), (2, 4), 200, None, None, b"meow", _SIZED, b"ow"),
        (("",), (0, 2), 206, "bytes 0-1/7", 2, b"me", {}, b"me"),
        (("v1", ""), (2, 4), 206, "bytes 0-1/4", 2, b"me", _SIZED, _UNEXPECTED),
        (("v1", ""), (2, 4), 206, "bytes 2-2/4", 1, b"o", _SIZED, _UNEXPECTED),
        (("",), (0, 2), 206, "bytes 0-1/7", 2, b"me", _SIZED, _CHANGED),
        (("",), (0, 2), 200, None, 7, b"meowing", _SIZED, _CHANGED),
        (("v1", ""), (0, None), 200, "bytes 0-1/4", 2, b"me", {}, _UNEXPECTED),
        (("v1", ""), (0, 2), 200, "bytes 2-3/4", 2, b"ow", {}, _UNEXPECTED),
        (("v1", ""), (0, None), 206, "bytes 0-3/4", 4, b"meow", {}, _UNEXPECTED),
        (("v1", ""), (0, None), 203, None, 4, b"meow", {}, _UNEXPECTED),
        (("v1", ""), (0, 2), 206, None, 2, b"me", {}, _UNEXPECTED),
        (("v1", ""), (0, 2), 206, "bytes */4", 2, b"me", {}, _UNEXPECTED),
        (("v1", ""), (0, 2), 206, "bytes 1-2/4", 2, b"eo", {}, _UNEXPECTED),
        (("v1", ""), (0, 2), 206, "bytes 0-0/4", 1, b"m", {}, _UNEXPECTED),
        (("v1", ""), (0, 2), 206, "bytes 0-1/4", 3, b"me", {}, _UNEXPECTED),
        (("v1",), (0, None), 200, None, 4, b"meow", {"version": "v2"}, _UNEXPECTED),
        (("v1",), (0, None), 200, None, None, b"meow", _OTHER_UNSIZED, _UNEXPECTED),
        (("v1",), (0, 1), 200, None, 1 << 38, b"", {}, _CHANGED),
        (("v1",), (0, 2), 206, "bytes 0-1/7", 2, b"me", {}, _CHANGED),
        (("",), (0, None), 200, None, 4, b"meow", {"etag": "other"}, _CHANGED),
        (("",), (0, 2), 206, "bytes 0-1/4", 2, b"me", {"etag": "other"}, _CHANGED),
        (("v1", ""), (0, None), 200, None, 4, b"meo", {}, _INCOMPLETE),
        (("v1", ""), (0, None), 200, None, 4, b"meow!", {}, _INCOMPLETE),
        (("v1", ""), (0, 2), 206, "bytes 0-1/4", 2, b"m", {}, _INCOMPLETE),
        (("v1", ""), (0, 2), 206, "bytes 0-1/4", None, b"meo", {}, _INCOMPLETE),
        (("v1",), (0, None), 200, None, None, b"me", {}, _INCOMPLETE),
        (("v1", ""), (0, None), 200, None, -1, b"meow", {}, _UNEXPECTED),
        (("v1", ""), (0, None), 200, None, "", b"meow", {}, _UNEXPECTED),
        (("v1", ""), (0, 2), 206, "bytes 0-1/4", "2, 2", b"me", {}, _UNEXPECTED),
        (("v1", ""), (2, 4), 206, "bytes 2-0/1", None, b"", {}, _UNEXPECTED),
        (("v1", ""), (2, 4), 206, "bytes 2-1/2", 0, b"", {}, _CHANGED),
        (("v1", ""), (2, 4), 206, "bytes 2-1/2", None, b"", {}, _CHANGED),
        (("v1", ""), (0, 2), 206, "bytes 0--1/0", 0, b"", {}, _CHANGED),
        (("v1",), (0, 2), 206, "bytes 0--1/0", 0, b"", {"version": "v2"}, _UNEXPECTED),
        (("v1", ""), (2, 4), 206, "bytes 2-1/2", 1, b"o", {}, _UNEXPECTED),
        (("v1", ""), (2, 4), 206, "bytes 2-1/4", 0, b"", {}, _UNEXPECTED),
        (("v1", ""), (2, 4), 206, "bytes 1-0/1", 0, b"", {}, _UNEXPECTED),
        (("v1", ""), (0, 2), 206, "bytes 0--2/0", 0, b"", {}, _UNEXPECTED),
        (("v1", ""), (0, 2), 206, "Bytes 0-1/4", 2, b"me", {}, b"me"),
        (("v1", ""), (0, 2), 206, "bytes 0-1/*", 2, b"me", {}, b"me"),
        (("v1", ""), (0, 2), 206, "bytes 0-1/*", None, b"me", {}, b"me"),
        (("v1", ""), (2, 9), 206, "bytes 2-3/*", 2, b"ow", _SIZED, b"ow"),
        (("v1", ""), (0, 4), 206, "bytes 0-1/*", 2, b"me", _SIZED, _CHANGED),
        (("v1", ""), (0, 9), 206, "bytes 0-8/*", 9, b"meowmeows", _SIZED, _CHANGED),
        (("v1", ""), (2, 4), 206, "bytes 2-1/*", 0, b"", {}, _CHANGED),
        (("v1", ""), (0, 2), 206, "bytes 0-1/*", 3, b"me", {}, _UNEXPECTED),
        (("v1", ""), (0, 2), 206, "bytes 1-2/*", 2, b"eo", {}, _UNEXPECTED),
        (("v1", ""), (0, 2), 206, "bytes 0-2/*", 3, b"meo", {}, _UNEXPECTED),
    ],
)
def test_checked_body_is_the_bytes_asked_for_or_an_error_before_a_wrong_body_is_read(
    tmp_path,
    versions,
    asked,
    status,
    content_range,
    content_length,
    body,
    headers,
    result,
):
    cache = Cache(str(tmp_path / "cache"), str(tmp_path / "tmp"))
    client = ClientS3("bucket", {"anon": True}, cache)
    for version in versions:
        file = File(source="s3://bucket", path="cat", size=4, etag="e", version=version)
        read = AsyncMock(return_value=body)
        kwargs = {"etag": "e", "sized": bool(version), **headers}
        checked = client._checked_body(
            file,
            kwargs.pop("sized"),
            *asked,
            read,
            status,
            content_range,
            content_length,
            **kwargs,
        )
        if not isinstance(result, str):
            assert asyncio.run(checked) == result
            assert read.await_count == (result is not None)
            continue
        with pytest.raises(OSError, match=f"bucket/cat.* {result}") as error:
            asyncio.run(checked)
        assert isinstance(error.value, FileNotFoundError) == (result == _CHANGED)
        assert read.await_count == (result == _INCOMPLETE)


@pytest.mark.parametrize("kwargs", ["s3_additional_kwargs", "req_kw"])
@pytest.mark.parametrize(
    "option", [{"Range": "bytes=0-1"}, {"PartNumber": 1}, {"VersionId": "v1"}]
)
def test_checked_read_leaves_a_range_of_its_caller_to_the_stream(
    tmp_path, monkeypatch, kwargs, option
):
    cache = Cache(str(tmp_path / "cache"), str(tmp_path / "tmp"))
    client = ClientS3("bucket", {"anon": True, "skip_instance_cache": True}, cache)
    monkeypatch.setattr(client.fs, kwargs, option)
    file = File(source="s3://bucket", path="cat", size=4, etag="e")

    assert client.read_checked(file, 3) is None


_PRECONDITION_FAILED = (
    b'<?xml version="1.0" encoding="UTF-8"?>\n<Error><Code>PreconditionFailed</Code>'
    b"<Message>At least one of the preconditions you specified did not hold."
    b"</Message></Error>"
)
_INVALID_RANGE = b"<Error><Code>InvalidRange</Code><Message>No.</Message></Error>"
_SLOW_DOWN = b"<Error><Code>SlowDown</Code><Message>Slow down.</Message></Error>"


@pytest.fixture
def s3_answers(tmp_path):
    """An S3 endpoint that answers each GET with ``answer`` and keeps its headers."""
    state: dict = {"answer": (200, {}, b""), "answers": [], "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.do_GET(send_body=False)

        def do_GET(self, send_body=True):
            headers = {k.lower(): v for k, v in self.headers.items()}
            state["requests"].append({"method": self.command, **headers})
            answers = state["answers"]
            status, headers, body = answers.pop(0) if answers else state["answer"]
            self.send_response(status)
            for name, value in {"Content-Length": len(body), **headers}.items():
                self.send_header(name, str(value))
            self.end_headers()
            if send_body:
                self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    config = {
        "key": "k",
        "secret": "s",
        "client_kwargs": {
            "endpoint_url": f"http://127.0.0.1:{server.server_port}",
            "region_name": "us-east-1",
        },
        "config_kwargs": {"retries": {"mode": "legacy", "total_max_attempts": 1}},
        "skip_instance_cache": True,
    }
    state["config"] = config
    state["cache"] = Cache(str(tmp_path / "cache"), str(tmp_path / "tmp"))
    state["client"] = ClientS3("bucket", config, state["cache"])
    yield state
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize(
    "length,status,headers,body",
    [
        (-1, 412, {"ETag": '"other"'}, _PRECONDITION_FAILED),
        (2, 412, {"ETag": '"other"'}, _PRECONDITION_FAILED),
        (2, 416, {"Content-Range": "bytes */0"}, _INVALID_RANGE),
    ],
)
def test_checked_read_of_a_changed_file_is_the_changed_error_despite_checksums(
    s3_answers, length, status, headers, body
):
    checksums = {
        "X-Amz-Checksum-Crc32": "ihBq/g==",
        "X-Amz-Checksum-Type": "FULL_OBJECT",
    }
    s3_answers["answer"] = (status, headers | checksums, body)
    file = File(source="s3://bucket", path="cat", size=4, etag="e")

    with pytest.raises(FileNotFoundError, match="bucket/cat changed in storage"):
        s3_answers["client"].read_checked(file, length)
    assert "x-amz-checksum-mode" not in s3_answers["requests"][-1]


def test_only_checked_reads_leave_out_the_checksum_mode(s3_answers):
    client = s3_answers["client"]
    s3_answers["answer"] = (200, {"ETag": '"e"'}, b"meow")
    file = File(source="s3://bucket", path="cat", size=4, etag="e")

    assert client.read_checked(file) == b"meow"
    assert client.fs.cat_file("bucket/cat") == b"meow"
    checked, *_, native = s3_answers["requests"]
    assert native["method"] == checked["method"] == "GET"
    assert "x-amz-checksum-mode" not in checked
    assert checked["if-match"] == '"e"'
    assert native["x-amz-checksum-mode"] == "ENABLED"


@pytest.mark.parametrize("kwargs", ["s3_additional_kwargs", "req_kw"])
def test_checked_read_leaves_a_checksum_mode_of_its_caller_to_the_stream(
    s3_answers, monkeypatch, kwargs
):
    client = s3_answers["client"]
    monkeypatch.setattr(client.fs, kwargs, {"ChecksumMode": "ENABLED"})
    file = File(source="s3://bucket", path="cat", size=4, etag="e")

    assert client.read_checked(file) is None
    assert s3_answers["requests"] == []


def test_checked_read_leaves_a_session_of_its_caller_to_the_stream(s3_answers):
    config = s3_answers["config"] | {"session": AioSession()}
    client = ClientS3("bucket", config, s3_answers["cache"])
    file = File(source="s3://bucket", path="cat", size=4, etag="e")

    assert client.read_checked(file) is None
    assert s3_answers["requests"] == []


@pytest.mark.parametrize(
    "real_size,content_range", [(0, "bytes 0--1/0"), (2, "bytes 2-1/2")]
)
def test_checked_stream_past_the_end_of_a_shorter_file_is_the_changed_error(
    s3_answers, real_size, content_range
):
    s3_answers["answer"] = (206, {"ETag": '"e"', "Content-Range": content_range}, b"")
    file = File(source="s3://bucket", path="cat", size=4, etag="e")
    stream = s3_answers["client"]._checked_file(file, "none", loc=real_size)

    with pytest.raises(
        FileNotFoundError, match=f"size was 4, now (at most )?{real_size}\\)"
    ):
        stream.read(2)
    assert s3_answers["requests"][-1]["range"] == f"bytes={real_size}-{real_size + 1}"


def test_checked_read_of_a_pinned_file_takes_no_weak_etag_for_its_version(s3_answers):
    s3_answers["answer"] = (200, {"ETag": 'W/"json"'}, b"[ 1]")
    config = s3_answers["config"] | {"version_aware": True}
    client = ClientS3("bucket", config, s3_answers["cache"])
    file = File(source="s3://bucket", path="cat", size=4, etag='W/"json', version="v1")

    with pytest.raises(FileNotFoundError, match="no strong etag"):
        client.read_checked(file)
    assert s3_answers["requests"][-1]["method"] == "GET"


def test_checked_read_asks_for_no_checksum_only_in_its_own_request(s3_answers):
    s3_answers["answers"] = [(503, {}, _SLOW_DOWN)]
    s3_answers["answer"] = (200, {"ETag": '"e"'}, b"meow")
    client = s3_answers["client"]
    contexts = []

    def before_send(**kwargs):
        contexts.append(contextvars.copy_context())

    client.fs.connect()
    client.fs.s3.meta.events.register("before-send.s3.GetObject", before_send)
    file = File(source="s3://bucket", path="cat", size=4, etag="e")

    assert client.read_checked(file) == b"meow"
    assert all("x-amz-checksum-mode" not in r for r in s3_answers["requests"])
    # a task the request started, sending after it
    assert contexts[-1].run(client.fs.cat_file, "bucket/cat") == b"meow"
    assert s3_answers["requests"][-1]["x-amz-checksum-mode"] == "ENABLED"


def test_checked_read_asks_for_no_checksum_only_for_its_object():
    def mode(key):
        params = {"Bucket": "bucket", "Key": key, "ChecksumMode": "ENABLED"}
        s3_mod._no_checksum_mode(params, SimpleNamespace(name="GetObject"))
        return params.get("ChecksumMode")

    checked = s3_mod._NO_CHECKSUM.set({"Bucket": "bucket", "Key": "cat"})
    try:
        assert (mode("cat"), mode("dog")) == (None, "ENABLED")
    finally:
        s3_mod._NO_CHECKSUM.reset(checked)
    assert mode("cat") == "ENABLED"


def test_checked_read_retried_by_s3fs_asks_for_no_checksum_again(s3_answers):
    checksums = {"X-Amz-Checksum-Crc32": "ihBq/g==", "ETag": '"other"'}
    s3_answers["answers"] = [(503, {}, _SLOW_DOWN)]
    s3_answers["answer"] = (412, checksums, _PRECONDITION_FAILED)
    file = File(source="s3://bucket", path="cat", size=4, etag="e")

    with pytest.raises(FileNotFoundError, match="bucket/cat changed in storage"):
        s3_answers["client"].read_checked(file)
    assert len(s3_answers["requests"]) == 2
    assert all("x-amz-checksum-mode" not in r for r in s3_answers["requests"])


@pytest.mark.parametrize(
    "configured",
    [
        {"aws_endpoint_url": "http://configured", "client_kwargs": {"verify": False}},
        {"client_kwargs": {"endpoint_url": "http://configured", "verify": False}},
    ],
)
def test_explicit_endpoint_url_reconciles_with_configured_endpoint_and_keeps_siblings(
    monkeypatch, configured
):
    from fsspec.config import conf

    monkeypatch.setitem(conf, "s3", configured)
    fs = ClientS3.create_fs(
        endpoint_url="http://explicit", anon=True, skip_instance_cache=True
    )
    fs.connect()

    assert fs.endpoint_url == "http://explicit"
    assert fs.client_kwargs == {"verify": False}
    assert fs.s3._endpoint.host == "http://explicit"


def test_alias_overrides_deep_merge_nested_kwargs_and_ignore_none(monkeypatch):
    from fsspec.config import conf

    monkeypatch.setitem(
        conf,
        "s3",
        {
            "client_kwargs": {"endpoint_url": "http://configured", "verify": False},
            "config_kwargs": {"region_name": "us-west-2", "connect_timeout": 30},
        },
    )

    fs = ClientS3.create_fs(
        aws_endpoint_url="http://explicit",
        region_name="eu-central-1",
        anon=True,
        skip_instance_cache=True,
    )
    assert fs.client_kwargs == {"endpoint_url": "http://explicit", "verify": False}
    assert fs.config_kwargs["region_name"] == "eu-central-1"
    assert fs.config_kwargs["connect_timeout"] == 30

    fs_none = ClientS3.create_fs(
        aws_endpoint_url=None,
        region_name=None,
        anon=True,
        skip_instance_cache=True,
    )
    assert fs_none.client_kwargs == {
        "endpoint_url": "http://configured",
        "verify": False,
    }
    assert fs_none.config_kwargs["region_name"] == "us-west-2"
    assert fs_none.config_kwargs["connect_timeout"] == 30


def test_overridden_configured_alias_secrets_do_not_leak_in_serialization(monkeypatch):
    from fsspec.config import conf
    from fsspec.spec import AbstractFileSystem

    monkeypatch.setitem(
        conf,
        "s3",
        {
            "aws_access_key_id": "conf-secret-key-id",
            "aws_secret_access_key": "conf-secret-access-key",
            "aws_session_token": "conf-secret-session-token",
        },
    )

    fs = ClientS3.create_fs(
        key="explicit-key",
        secret="explicit-secret",  # noqa: S106
        token="explicit-token",  # noqa: S106
        anon=False,
        skip_instance_cache=True,
    )
    raw_pickle = pickle.dumps(fs)
    raw_json = fs.to_json()

    for secret in (
        "conf-secret-key-id",
        "conf-secret-access-key",
        "conf-secret-session-token",
    ):
        assert secret not in str(fs.storage_options)
        assert secret.encode() not in raw_pickle
        assert secret not in raw_json

    for alias in ("aws_access_key_id", "aws_secret_access_key", "aws_session_token"):
        assert alias not in fs.storage_options

    restored = pickle.loads(raw_pickle)  # noqa: S301
    assert (restored.key, restored.secret, restored.token) == (
        "explicit-key",
        "explicit-secret",
        "explicit-token",
    )
    from_json = AbstractFileSystem.from_json(raw_json)
    assert (from_json.key, from_json.secret, from_json.token) == (
        "explicit-key",
        "explicit-secret",
        "explicit-token",
    )


def test_explicit_key_none_does_not_resurrect_configured_alias(monkeypatch):
    from fsspec.config import conf

    monkeypatch.setitem(
        conf,
        "s3",
        {
            "aws_access_key_id": "conf-key",
            "aws_secret_access_key": "conf-secret",
        },
    )

    fs = ClientS3.create_fs(key=None, secret=None, anon=True, skip_instance_cache=True)
    assert fs.key is None
    assert fs.secret is None
    assert "aws_access_key_id" not in fs.storage_options
    assert "conf-key" not in str(fs.storage_options)


def test_explicit_username_password_override_configured_boto3_aliases(monkeypatch):
    from fsspec.config import conf

    monkeypatch.setitem(
        conf,
        "s3",
        {
            "aws_access_key_id": "conf-key",
            "aws_secret_access_key": "conf-secret",
        },
    )

    fs = ClientS3.create_fs(
        username="explicit-user",
        password="explicit-password",  # noqa: S106
        anon=False,
        skip_instance_cache=True,
    )
    fs.connect()
    creds = fs.s3._request_signer._credentials
    assert (creds.access_key, creds.secret_key) == (
        "explicit-user",
        "explicit-password",
    )
    assert "conf-key" not in str(fs.storage_options)
    assert "conf-secret" not in str(fs.storage_options)
    assert b"conf-secret" not in pickle.dumps(fs)


@pytest.mark.parametrize(
    "client_kwargs",
    [
        {"aws_access_key_id": "k"},
        {"aws_secret_access_key": "s"},
        {"aws_session_token": "t"},
    ],
)
def test_has_explicit_credentials_detects_client_kwargs_and_skips_auto_anon(
    monkeypatch, client_kwargs
):
    from datachain.lib.storage_config import client_configs

    cfg = {"client_kwargs": client_kwargs}
    assert ClientS3.has_explicit_credentials(cfg)

    probe = MagicMock(side_effect=AssertionError("Should not probe bucket_status"))
    monkeypatch.setattr(ClientS3, "bucket_status", probe)
    session_cfg, list_cfg = client_configs(
        ["s3://public-bucket/file.txt"],
        session=None,
        anon=None,
        client_config=cfg,
        versions=False,
    )
    assert session_cfg.get("anon") is None
    assert list_cfg.get("anon") is None
    probe.assert_not_called()


def test_s3_cached_works_without_fsspec_2026_7_private_attrs(monkeypatch):
    from datachain.client.s3 import _S3Cached, _S3FileSystem

    class _LegacyCached(_S3Cached):
        def __getattribute__(self, name):
            if name in ("_check_instance_cache", "_instantiation_lock"):
                raise AttributeError(name)
            return super().__getattribute__(name)

    class _LegacyS3FS(_S3FileSystem, metaclass=_LegacyCached):
        pass

    monkeypatch.setattr(ClientS3, "FS_CLASS", _LegacyS3FS)
    fs1 = ClientS3.create_fs(anon=True)
    fs2 = ClientS3.create_fs(anon=True)
    assert fs1 is fs2
    assert fs1.anon is True


def test_explicit_client_kwargs_creds_override_conf_aliases_without_leak(monkeypatch):
    from fsspec.config import conf

    monkeypatch.setitem(
        conf,
        "s3",
        {
            "aws_access_key_id": "OLD-KEY",
            "aws_secret_access_key": "OLD-SECRET",
            "aws_session_token": "OLD-TOKEN",
        },
    )

    fs = ClientS3.create_fs(
        anon=False,
        client_kwargs={
            "aws_access_key_id": "NEW-KEY",
            "aws_secret_access_key": "NEW-SECRET",
        },
        skip_instance_cache=True,
    )
    raw_pickle = pickle.dumps(fs)
    raw_json = fs.to_json()
    for old in ("OLD-KEY", "OLD-SECRET", "OLD-TOKEN"):
        assert old not in str(fs.storage_options)
        assert old.encode() not in raw_pickle
        assert old not in raw_json

    fs.connect()
    creds = fs.s3._request_signer._credentials
    assert (creds.access_key, creds.secret_key, creds.token) == (
        "NEW-KEY",
        "NEW-SECRET",
        None,
    )


@pytest.mark.parametrize(
    "configured",
    [
        {"key": "OLD-KEY", "secret": "OLD-SECRET", "token": "OLD-TOKEN"},
        {
            "client_kwargs": {
                "aws_access_key_id": "OLD-KEY",
                "aws_secret_access_key": "OLD-SECRET",
                "aws_session_token": "OLD-TOKEN",
            }
        },
    ],
)
def test_explicit_partial_credentials_drop_inherited_session_token(
    monkeypatch, configured
):
    from fsspec.config import conf

    monkeypatch.setitem(conf, "s3", configured)
    fs = ClientS3.create_fs(
        anon=False,
        aws_access_key_id="NEW-KEY",
        aws_secret_access_key="NEW-SECRET",  # noqa: S106
        skip_instance_cache=True,
    )
    assert "OLD-TOKEN" not in str(fs.storage_options)
    assert b"OLD-TOKEN" not in pickle.dumps(fs)

    fs.connect()
    creds = fs.s3._request_signer._credentials
    assert (creds.access_key, creds.secret_key, creds.token) == (
        "NEW-KEY",
        "NEW-SECRET",
        None,
    )


def test_anon_true_scrubs_configured_s3_secrets_from_serialization(monkeypatch):
    from fsspec.config import conf

    monkeypatch.setitem(
        conf,
        "s3",
        {
            "aws_access_key_id": "OLD-KEY",
            "aws_secret_access_key": "OLD-SECRET",
            "client_kwargs": {
                "aws_session_token": "OLD-TOKEN",
                "verify": False,
            },
        },
    )

    fs = ClientS3.create_fs(anon=True, skip_instance_cache=True)
    raw_pickle = pickle.dumps(fs)
    raw_json = fs.to_json()
    for secret in ("OLD-KEY", "OLD-SECRET", "OLD-TOKEN"):
        assert secret not in str(fs.storage_options)
        assert secret.encode() not in raw_pickle
        assert secret not in raw_json
    assert fs.client_kwargs == {"verify": False}


def test_explicit_region_and_use_ssl_override_conf_client_kwargs_and_keep_verify(
    monkeypatch,
):
    from fsspec.config import conf

    monkeypatch.setitem(
        conf,
        "s3",
        {"client_kwargs": {"region_name": "us-west-1", "use_ssl": False}},
    )

    fs = ClientS3.create_fs(
        region_name="eu-west-1",
        use_ssl=True,
        client_kwargs={"verify": True},
        key="k",
        secret="s",  # noqa: S106
        anon=False,
        skip_instance_cache=True,
    )
    fs.connect()

    assert fs.client_kwargs == {"verify": True}
    assert fs.s3._endpoint.host == "https://s3.eu-west-1.amazonaws.com"


def test_same_call_endpoint_url_takes_precedence_over_client_kwargs_endpoint():
    fs = ClientS3.create_fs(
        endpoint_url="http://top:9000",
        client_kwargs={"endpoint_url": "http://nested:9000", "verify": False},
        anon=True,
        skip_instance_cache=True,
    )
    fs.connect()

    assert fs.client_kwargs == {"verify": False}
    assert fs.s3._endpoint.host == "http://top:9000"


def test_explicit_endpoint_url_none_preserves_configured_client_kwargs_endpoint(
    monkeypatch,
):
    from fsspec.config import conf

    monkeypatch.setitem(
        conf, "s3", {"client_kwargs": {"endpoint_url": "http://conf:9000"}}
    )
    fs = ClientS3.create_fs(endpoint_url=None, anon=True, skip_instance_cache=True)
    fs.connect()

    assert fs.s3._endpoint.host == "http://conf:9000"


def test_connect_does_not_mutate_global_conf_retries_or_break_cache(monkeypatch):
    from fsspec.config import conf

    from datachain.client.s3 import _S3FileSystem

    monkeypatch.setattr(_S3FileSystem, "_cache", {})
    monkeypatch.setitem(conf, "s3", {"config_kwargs": {"retries": {"max_attempts": 2}}})

    fs1 = ClientS3.create_fs(anon=True)
    fs1.connect()
    assert conf["s3"]["config_kwargs"]["retries"] == {"max_attempts": 2}

    fs2 = ClientS3.create_fs(anon=True)
    assert fs2 is fs1

    monkeypatch.setitem(
        conf, "s3", {"config_kwargs": {"retries": {"total_max_attempts": 1}}}
    )
    fs3 = ClientS3.create_fs(
        anon=True,
        config_kwargs={"retries": {"mode": "standard"}},
        skip_instance_cache=True,
    )
    assert fs3.config_kwargs["retries"] == {
        "total_max_attempts": 1,
        "mode": "standard",
    }


def test_s3_named_profile_with_credentials_skips_auto_anon(monkeypatch, tmp_path):
    from datachain.client.fsspec import BucketStatus
    from datachain.lib.storage_config import client_configs

    cfg_file = tmp_path / "config"
    creds_file = tmp_path / "credentials"
    cfg_file.write_text(
        "[profile endpoint-only]\n"
        "endpoint_url = http://127.0.0.1:9000\n"
        "region = us-east-1\n\n"
        "[profile role-prof]\n"
        "role_arn = arn:aws:iam::123456789012:role/demo\n"
        "source_profile = base\n\n"
        "[profile sso-prof]\n"
        "sso_start_url = https://example.awsapps.com/start\n"
    )
    creds_file.write_text(
        "[reader]\naws_access_key_id = AKIA\naws_secret_access_key = SECRET\n"
    )
    monkeypatch.setenv("AWS_CONFIG_FILE", str(cfg_file))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(creds_file))
    monkeypatch.setattr(
        "botocore.session.Session.get_credentials",
        MagicMock(side_effect=RuntimeError("ProxyConnectionError")),
    )

    probe = MagicMock(return_value=BucketStatus(exists=True, access="anonymous"))
    monkeypatch.setattr(ClientS3, "bucket_status", probe)

    for profile in ("reader", "role-prof", "sso-prof"):
        cfg, _ = client_configs(
            ["s3://public/a"],
            session=None,
            anon=None,
            client_config={"profile": profile},
            versions=False,
        )
        assert cfg == {"profile": profile}
    probe.assert_not_called()

    ep_cfg, _ = client_configs(
        ["s3://public/a"],
        session=None,
        anon=None,
        client_config={"profile": "endpoint-only"},
        versions=False,
    )
    assert ep_cfg == {"profile": "endpoint-only", "anon": True}
    probe.assert_called_once()


@pytest.mark.parametrize("raw_anon", ["true", "TRUE", "1", "yes"])
def test_s3_ini_string_boolean_anon_scrubs_configured_secrets(monkeypatch, raw_anon):
    from fsspec.config import conf

    monkeypatch.setitem(
        conf,
        "s3",
        {
            "anon": raw_anon,
            "aws_access_key_id": "OLD-KEY",
            "aws_secret_access_key": "OLD-SECRET",
            "client_kwargs": {"aws_session_token": "OLD-TOKEN"},
        },
    )
    fs = ClientS3.create_fs(skip_instance_cache=True)
    assert fs.anon is True
    raw_pickle = pickle.dumps(fs)
    raw_json = fs.to_json()
    for secret in ("OLD-KEY", "OLD-SECRET", "OLD-TOKEN"):
        assert secret not in str(fs.storage_options)
        assert secret.encode() not in raw_pickle
        assert secret not in raw_json


@pytest.mark.parametrize("conf_anon", [True, "true"])
def test_s3_conf_anon_true_displaced_by_explicit_credentials(monkeypatch, conf_anon):
    from fsspec.config import conf

    monkeypatch.setitem(conf, "s3", {"anon": conf_anon})
    fs = ClientS3.create_fs(
        key="EK",
        secret="ES",  # noqa: S106
        skip_instance_cache=True,
    )
    assert fs.anon is not True
    fs.connect()
    creds = fs.s3._request_signer._credentials
    assert (creds.access_key, creds.secret_key) == ("EK", "ES")


def test_s3_explicit_profile_strips_inherited_conf_static_credentials(monkeypatch):
    from fsspec.config import conf

    monkeypatch.setitem(
        conf,
        "s3",
        {
            "key": "CK",
            "secret": "CS",
            "token": "CT",
            "client_kwargs": {"aws_session_token": "CT2", "verify": False},
        },
    )
    fs = ClientS3.create_fs(profile="my-profile", skip_instance_cache=True)
    raw_pickle = pickle.dumps(fs)
    for secret in ("CK", "CS", "CT", "CT2"):
        assert secret not in str(fs.storage_options)
        assert secret.encode() not in raw_pickle
    assert fs.storage_options.get("profile") == "my-profile"
    assert fs.client_kwargs == {"verify": False}


def test_s3_same_call_credential_duplicates_do_not_crash_connect():
    fs_null = ClientS3.create_fs(
        key="TOP-K",
        secret="TOP-S",  # noqa: S106
        client_kwargs={
            "aws_access_key_id": None,
            "aws_secret_access_key": None,
            "verify": False,
        },
        anon=False,
        skip_instance_cache=True,
    )
    fs_null.connect()
    creds_null = fs_null.s3._request_signer._credentials
    assert (creds_null.access_key, creds_null.secret_key) == ("TOP-K", "TOP-S")
    assert fs_null.client_kwargs == {"verify": False}

    fs_conflict = ClientS3.create_fs(
        key="TOP-K",
        secret="TOP-S",  # noqa: S106
        client_kwargs={
            "aws_access_key_id": "NEST-K",
            "aws_secret_access_key": "NEST-S",
        },
        anon=False,
        skip_instance_cache=True,
    )
    fs_conflict.connect()
    creds_conflict = fs_conflict.s3._request_signer._credentials
    assert (creds_conflict.access_key, creds_conflict.secret_key) == ("TOP-K", "TOP-S")
    assert "NEST-S" not in str(fs_conflict.storage_options)


def test_s3_retries_merge_replaces_conflicting_attempt_count_spelling(monkeypatch):
    from fsspec.config import conf

    monkeypatch.setitem(
        conf,
        "s3",
        {"config_kwargs": {"retries": {"total_max_attempts": 9, "mode": "standard"}}},
    )
    fs = ClientS3.create_fs(
        anon=True,
        config_kwargs={"retries": {"max_attempts": 0}},
        skip_instance_cache=True,
    )
    assert fs.storage_options["config_kwargs"]["retries"] == {
        "max_attempts": 0,
        "mode": "standard",
    }
    fs.connect()
    assert fs.s3._client_config.retries["total_max_attempts"] == 1
    assert fs.s3._client_config.retries["mode"] == "standard"
    assert fs.storage_options["config_kwargs"]["retries"] == {
        "max_attempts": 0,
        "mode": "standard",
    }
    assert conf["s3"]["config_kwargs"]["retries"] == {
        "total_max_attempts": 9,
        "mode": "standard",
    }

    monkeypatch.setitem(
        conf,
        "s3",
        {"config_kwargs": {"retries": {"max_attempts": 5, "mode": "adaptive"}}},
    )
    fs2 = ClientS3.create_fs(
        anon=True,
        config_kwargs={"retries": {"total_max_attempts": 2}},
        skip_instance_cache=True,
    )
    assert fs2.config_kwargs["retries"] == {
        "total_max_attempts": 2,
        "mode": "adaptive",
    }


def test_s3_int_boolean_anon_scrubs_secrets_and_invalid_bool_raises(monkeypatch):
    from fsspec.config import conf

    monkeypatch.setitem(
        conf,
        "s3",
        {
            "anon": 1,
            "aws_access_key_id": "OLD-KEY",
            "aws_secret_access_key": "OLD-SECRET",
        },
    )
    fs = ClientS3.create_fs(skip_instance_cache=True)
    assert fs.anon is True
    raw_pickle = pickle.dumps(fs)
    raw_json = fs.to_json()
    for secret in ("OLD-KEY", "OLD-SECRET"):
        assert secret not in str(fs.storage_options)
        assert secret.encode() not in raw_pickle
        assert secret not in raw_json

    for bad in ("t", "", 2):
        monkeypatch.setitem(conf, "s3", {"anon": bad})
        with pytest.raises(ValueError, match="Invalid boolean value"):
            ClientS3.create_fs(skip_instance_cache=True)


def test_s3_credential_bearing_profile_displaces_conf_anon_true(monkeypatch, tmp_path):
    from fsspec.config import conf

    cfg_file = tmp_path / "config"
    creds_file = tmp_path / "credentials"
    cfg_file.write_text("[profile ep-only]\nendpoint_url = http://127.0.0.1:9000\n")
    creds_file.write_text(
        "[withkeys]\naws_access_key_id = AKIA\naws_secret_access_key = SECRET\n"
    )
    monkeypatch.setenv("AWS_CONFIG_FILE", str(cfg_file))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(creds_file))
    monkeypatch.setitem(conf, "s3", {"anon": True})

    fs_auth = ClientS3.create_fs(profile="withkeys", skip_instance_cache=True)
    assert fs_auth.anon is not True
    fs_auth.connect()
    creds = fs_auth.s3._request_signer._credentials
    assert (creds.access_key, creds.secret_key) == ("AKIA", "SECRET")

    fs_ep = ClientS3.create_fs(profile="ep-only", skip_instance_cache=True)
    assert fs_ep.anon is True


def test_s3_clearing_inherited_nested_credentials_with_none(monkeypatch):
    from fsspec.config import conf

    monkeypatch.setitem(
        conf,
        "s3",
        {
            "client_kwargs": {
                "aws_access_key_id": "OLD-KEY",
                "aws_secret_access_key": "OLD-SECRET",
                "aws_session_token": "OLD-TOKEN",
            }
        },
    )

    fs_no_tok = ClientS3.create_fs(
        anon=False,
        client_kwargs={"aws_session_token": None},
        skip_instance_cache=True,
    )
    assert "OLD-TOKEN" not in str(fs_no_tok.storage_options)
    fs_no_tok.connect()
    creds = fs_no_tok.s3._request_signer._credentials
    assert (creds.access_key, creds.secret_key, creds.token) == (
        "OLD-KEY",
        "OLD-SECRET",
        None,
    )

    fs_cleared = ClientS3.create_fs(
        client_kwargs={
            "aws_access_key_id": None,
            "aws_secret_access_key": None,
            "aws_session_token": None,
        },
        skip_instance_cache=True,
    )
    for old in ("OLD-KEY", "OLD-SECRET", "OLD-TOKEN"):
        assert old not in str(fs_cleared.storage_options)
    assert not ClientS3.has_explicit_credentials(fs_cleared.storage_options)
