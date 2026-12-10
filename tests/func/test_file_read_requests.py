import gzip
import io
import pickle
import random
import tarfile
import threading
from datetime import UTC, datetime
from urllib.parse import unquote

import aiohttp
import pytest
from azure.storage.blob._generated.aio.operations import BlobOperations
from botocore.exceptions import ClientError
from fsspec.asyn import sync
from fsspec.caching import caches
from fsspec.callbacks import Callback
from PIL import Image
from s3fs import S3FileSystem

from datachain.client.writeconfig import WriteConfig
from datachain.lib.dc import lerobot
from datachain.lib.file import File
from datachain.lib.tar import process_tar

TREE = {"cat": "meow", "empty": "", "dogs": {"dog1": "woof"}}
BLOCK = 16 * 1024
# the read, its result for "cat", the ``Range`` it sends
READS = [
    (lambda file: file.read(), b"meow", None),
    (lambda file: file.read_bytes(), b"meow", None),
    (lambda file: file.read_bytes(2), b"me", "bytes=0-1"),
    (lambda file: file.read_bytes(16384), b"meow", "bytes=0-16383"),
    (lambda file: file.read_text(), "meow", None),
]
READ_IDS = ["read", "read_bytes", "part", "past_the_end", "read_text"]

pytestmark = pytest.mark.parametrize("tree", [TREE], indirect=True)
both = pytest.mark.parametrize("cloud_type", ["s3", "gs"], indirect=True)
all_clouds = pytest.mark.parametrize("cloud_type", ["s3", "gs", "azure"], indirect=True)
checked_stream = pytest.mark.parametrize("cloud_type", ["s3", "azure"], indirect=True)
# gcsfs opens the file, and the s3fs request options are S3's
s3_only = pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
azure_only = pytest.mark.parametrize("cloud_type", ["azure"], indirect=True)
pinned_only = pytest.mark.parametrize("version_aware", [True], indirect=True)


class _Requests(list):
    replaced: dict  # header: the value to send in its place, None to send none


@pytest.fixture
def requests(monkeypatch):
    """The requests sent, as (method, url, headers, params)."""
    sent = _Requests()
    sent.replaced = {}
    request = aiohttp.ClientSession._request

    async def record(self, method, url, *args, **kwargs):
        headers = dict(kwargs.get("headers") or {})
        sent.append((method, str(url), headers, kwargs.get("params") or {}))
        if sent.replaced.keys() & headers.keys():
            headers = {**headers, **sent.replaced}
            kwargs["headers"] = {k: v for k, v in headers.items() if v is not None}
        return await request(self, method, url, *args, **kwargs)

    monkeypatch.setattr(aiohttp.ClientSession, "_request", record)
    return sent


@pytest.fixture
def s3_answers(monkeypatch):
    """Changes s3fs's responses to ``method`` in place with ``change(response,
    kwargs)``, for responses that moto doesn't send."""

    def answer(change, method="get_object"):
        call_s3 = S3FileSystem._call_s3

        async def s3(self, name, *args, **kwargs):
            response = await call_s3(self, name, *args, **kwargs)
            if name == method:
                change(response, kwargs)
            return response

        monkeypatch.setattr(S3FileSystem, "_call_s3", s3)

    return answer


@pytest.fixture
def client(cloud_test_catalog):
    return cloud_test_catalog.catalog.get_client(cloud_test_catalog.src_uri)


@pytest.fixture
def listed(cloud_test_catalog, client, requests):
    def listed(path, *, pinned=True, caches=False, data=None, **fields):
        if data is not None:
            client.fs.pipe_file(client.get_uri(path), data)
        file = client.get_file_info(path)
        if not pinned:
            file.version = ""
        for name, value in fields.items():
            setattr(file, name, value)
        file._set_stream(cloud_test_catalog.catalog, caching_enabled=caches)
        requests.clear()
        return file

    return listed


def _range_header(headers):
    return headers.get("Range") or headers.get("x-ms-range")


def _is_get_of(path, request):
    method, url, _, _ = request
    if "/storage/v1/" in url:
        return "alt=media" in url
    return method == "GET" and url.split("?")[0].endswith(f"/{path}")


def _stream_read(file):
    with file.open() as stream:
        return stream.read()


@all_clouds
@pytest.mark.parametrize("read,expected,byte_range", READS, ids=READ_IDS)
@pytest.mark.parametrize("pinned", [True, False])
def test_read_of_a_listed_file_is_one_request(
    cloud_type,
    version_aware,
    client,
    listed,
    requests,
    read,
    expected,
    byte_range,
    pinned,
):
    file = listed("cat", pinned=pinned)
    if client._is_pinned(file):
        file.etag = "stale"

    assert read(file) == expected

    [request] = requests
    assert _is_get_of("cat", request)
    assert file.version in unquote(request[1])
    assert _range_header(request[2]) == byte_range


@checked_stream
@pytest.mark.parametrize("pinned", [True, False])
@pytest.mark.parametrize("block_size", [None, BLOCK])
def test_open_sends_nothing_and_each_block_read_is_one_request(
    cloud_type, version_aware, listed, requests, pinned, block_size
):
    data = random.Random(0).randbytes(5 * BLOCK)  # noqa: S311
    file = listed("blocks", pinned=pinned, data=data)

    with file.open(block_size=block_size) as stream:
        assert requests == []
        assert stream.read(BLOCK) == data[:BLOCK]
        [request] = requests
        assert _is_get_of("blocks", request)
        assert file.version in unquote(request[1])
        if block_size:
            assert _range_header(request[2]) == f"bytes=0-{2 * BLOCK - 1}"
            stream.seek(3 * BLOCK)
            assert stream.read(1) == data[3 * BLOCK : 3 * BLOCK + 1]
            assert [_range_header(r[2]) for r in requests[1:]] == [
                f"bytes={3 * BLOCK}-{4 * BLOCK}"
            ]


@all_clouds
@pytest.mark.parametrize("pinned", [True, False])
def test_open_then_read_of_a_whole_file_is_one_request_on_s3_and_azure(
    cloud_type, version_aware, listed, requests, pinned
):
    file = listed("cat", pinned=pinned)

    assert _stream_read(file) == b"meow"

    gets = [_is_get_of("cat", request) for request in requests]
    if cloud_type in ("s3", "azure"):
        assert [_range_header(request[2]) for request in requests] == ["bytes=0-3"]
    else:
        assert gets.count(True) == 1 < len(gets)
    assert gets[-1]


@checked_stream
@pytest.mark.parametrize("pinned", [True, False])
def test_image_header_read_through_open_is_one_request(
    cloud_type, version_aware, listed, requests, pinned
):
    pixels = random.Random(0).randbytes(3 << 16)  # noqa: S311
    noise = Image.frombytes("RGB", (256, 256), pixels)
    jpeg = io.BytesIO()
    noise.save(jpeg, "JPEG", quality=95)
    assert jpeg.tell() > 4 * BLOCK
    file = listed("noise.jpg", pinned=pinned, data=jpeg.getvalue())

    with file.open(block_size=BLOCK) as stream, Image.open(stream) as image:
        assert image.size == (256, 256)

    [request] = requests
    assert _is_get_of("noise.jpg", request)


@checked_stream
@pytest.mark.parametrize("pinned", [True, False])
@pytest.mark.parametrize(
    "block_size,size,cache_type",
    [
        *((b, s, "readahead") for b in [None, 0, 1000] for s in [1, 5123]),
        (1000, 5123, "adaptive"),
    ],
)
def test_open_reads_seeks_and_tells_as_the_file_of_its_filesystem_does(
    cloud_type,
    version_aware,
    client,
    listed,
    requests,
    monkeypatch,
    pinned,
    block_size,
    size,
    cache_type,
):
    if cache_type not in caches:
        pytest.skip(f"fsspec has no {cache_type} cache")
    if cloud_type == "azure" and cache_type != "readahead":
        pytest.skip("adlfs._open ignores default_cache_type")
    monkeypatch.setattr(client.fs, "default_cache_type", cache_type)
    rng = random.Random(size)  # noqa: S311
    data = bytes(rng.choice(b"ab\n") for _ in range(size))
    file = listed("lines", pinned=pinned, data=data)
    native_kwargs = client._block_size_kwargs(block_size)
    calls = [
        lambda f, n: f.read(n),
        lambda f, n: f.readline(),
        lambda f, n: (f.readinto(buffer := bytearray(n)), bytes(buffer)),
        lambda f, n: f.seek(n),
        lambda f, n: f.seek(-min(n, f.tell()), 1),
        lambda f, n: f.seek(-n, 2),
        lambda f, n: f.read(),
    ]

    with file.open(block_size=block_size) as checked:
        assert requests == []
        with client.fs.open(file.get_fs_path(), **native_kwargs) as native:
            for _ in range(300):
                call = rng.choice(calls)
                n = rng.choice([0, 1, 7, 999, size, size + 9])
                n = min(n, size) if call is calls[5] else n
                assert call(checked, n) == call(native, n)
                assert checked.tell() == native.tell()


@checked_stream
@pytest.mark.parametrize(
    "pinned,change,message",
    [
        (False, {"data": b"MEOW"}, "etag was"),
        (False, {"size": 7}, r"size was 7, now 4\)"),
        (True, {"size": 7}, r"size was 7, now 4\)"),
        (True, {"size": 2}, r"size was 2, now 4\)"),
    ],
)
def test_open_of_a_file_changed_since_listed_fails_on_its_first_read(
    cloud_type, version_aware, client, listed, requests, pinned, change, message
):
    file = listed("cat", pinned=pinned, size=change.get("size", 4))
    if "data" in change:
        client.fs.pipe_file(file.get_fs_path(), change["data"])

    with file.open(block_size=BLOCK) as stream:
        for _ in range(2):
            requests.clear()
            with pytest.raises(FileNotFoundError, match=rf"changed .* \({message}"):
                stream.read(1)
            [request] = requests
            assert _is_get_of("cat", request)


@all_clouds
def test_open_reads_the_file_it_was_opened_for(cloud_type, version_aware, listed):
    file = listed("cat")

    with file.open() as stream:
        file.path, file.version, file.etag, file.size = "dogs/dog1", "", "stale", 2
        assert stream.read() == b"meow"


@checked_stream
@pytest.mark.parametrize("pinned", [True, False])
@pytest.mark.parametrize(
    "data,size,now", [(b"meowmeow", 4, "8"), (b"me", 4, "at most 3"), (b"meow", 4, "")]
)
@pytest.mark.parametrize("read", [lambda f: f.read(1), lambda f: f.read()])
def test_first_read_at_the_listed_end_of_an_open_file_checks_its_size(
    cloud_type, version_aware, listed, requests, pinned, data, size, now, read
):
    file = listed("cat", pinned=pinned, data=data, size=size)

    with file.open() as stream:
        stream.seek(size)
        if now:
            with pytest.raises(
                FileNotFoundError, match=rf"changed .* \(size was {size}, now {now}\)"
            ):
                read(stream)
        else:
            assert not read(stream)
            assert stream.read(1) == b""
        assert [_range_header(request[2]) for request in requests] == ["bytes=3-3"]
        if not now:
            stream.seek(0)
            assert (stream.read(4), stream.read(1)) == (data, b"")
            assert len(requests) == 2


@checked_stream
@pytest.mark.parametrize("pinned", [True, False])
def test_pickled_open_file_reads_on_from_the_file_it_was_opened_for(
    cloud_type, version_aware, client, listed, pinned
):
    file = listed("cat", pinned=pinned)

    with client._open_remote(file, 2) as stream:
        assert stream.read(1) == b"m"
        client.fs.pipe_file(file.get_fs_path(), b"MEOW")
        copy = pickle.loads(pickle.dumps(stream))  # noqa: S301

    with copy:
        assert (copy.tell(), copy.blocksize) == (1, 2)
        if version_aware:  # a stream keeps the version it read first
            assert copy.read() == b"eow"
        else:
            with pytest.raises(FileNotFoundError, match=r"changed .* \(etag was"):
                copy.read()


@checked_stream
def test_pickled_closed_open_file_reads_from_where_it_was_closed(
    cloud_type, version_aware, client, listed
):
    file = listed("cat")

    with client._open_remote(file, 2) as stream:
        assert stream.read(1) == b"m"
    copy = pickle.loads(pickle.dumps(stream))  # noqa: S301

    with copy:
        assert copy.read() == b"eow"


@checked_stream
def test_open_file_of_no_version_reads_on_from_the_version_its_first_range_read(
    cloud_type, version_aware, client, listed
):
    file = listed("cat", pinned=False, data=b"0123456789", size=10)

    with file.open(block_size=2) as stream:
        assert stream.read(2) == b"01"
        client.fs.pipe_file(file.get_fs_path(), b"ABCDEFGHIJ")
        if version_aware:
            assert stream.read() == b"23456789"
        else:
            with pytest.raises(FileNotFoundError, match=r"changed .* \(etag was"):
                stream.read()


@s3_only
@pinned_only
def test_open_file_of_a_null_version_reads_on_from_it(
    cloud_type, version_aware, client, listed, s3_answers
):
    # as S3 answers, unlike moto
    s3_answers(lambda response, _: response.setdefault("VersionId", "null"))

    def versioning(status):
        config = {"Status": status}
        client.fs.call_s3(
            "put_bucket_versioning", Bucket=client.name, VersioningConfiguration=config
        )

    versioning("Suspended")
    try:
        file = listed("null", pinned=False, data=b"0123456789", size=10)
    finally:
        versioning("Enabled")

    with file.open(block_size=2) as stream:
        assert stream.read(2) == b"01"
        client.fs.pipe_file(file.get_fs_path(), b"ABCDEFGHIJ")
        assert stream.read() == b"23456789"


@all_clouds
@pytest.mark.parametrize("pinned", [True, False])
def test_lerobot_metadata_open_checks_the_file_in_the_requests_of_open_object(
    cloud_type, version_aware, client, listed, requests, pinned
):
    file = listed("cat", pinned=pinned)

    with lerobot._open(file) as stream:
        assert stream.read() == b"meow"

    sent = [request[:2] for request in requests]
    requests.clear()
    client.open_object(file, use_cache=False, block_size=0).read()
    expected = [request[:2] for request in requests]
    if cloud_type in ("s3", "azure"):
        assert sent == expected
    else:  # gcsfs repeats a metadata GET of its own at times
        assert set(sent) == set(expected)
    if file.version:
        file.size = 7
    else:
        client.fs.pipe_file(file.get_fs_path(), b"MEOW")
    with pytest.raises(FileNotFoundError, match="changed on the source"):
        lerobot._open(file).read()


@s3_only
def test_s3_open_with_a_cache_it_does_not_check_for_is_left_to_s3fs(
    cloud_type, version_aware, client, listed, requests, monkeypatch
):
    monkeypatch.setattr(client.fs, "default_cache_type", "bytes")

    assert _stream_read(listed("cat")) == b"meow"

    assert [request[0] for request in requests] == ["HEAD", "GET"]


@all_clouds
@pytest.mark.parametrize("read", ["cached_read", "ensure_cached"])
def test_cache_reads_send_the_requests_of_download(
    cloud_type, version_aware, listed, requests, read
):
    file = listed("cat", caches=True)
    if read == "cached_read":
        assert file.read() == b"meow"
    else:
        file.ensure_cached()

    gets = [_is_get_of("cat", request) for request in requests]
    if cloud_type in ("s3", "azure"):
        assert [request[0] for request in requests] == ["HEAD", "GET"]
    assert gets.count(True) == 1 < len(gets)
    assert gets[-1]
    requests.clear()
    assert [read(file) for read, _, _ in READS] == [r for _, r, _ in READS]
    assert requests == []


@both
@pinned_only
def test_partial_read_under_a_prefixed_source_with_caching_enabled_is_one_request(
    cloud_type, version_aware, cloud_test_catalog, client, listed, requests, mocker
):
    file = listed("dogs/dog1", caches=True)
    file.source, file.path = f"{cloud_test_catalog.src_uri}/dogs", "dog1"
    file._download_cb = mocker.Mock()

    assert file.read_bytes(2) == b"wo"

    [request] = requests
    assert _is_get_of("dogs/dog1", request)
    assert client.cache.get_path(file) is None
    file._download_cb.relative_update.assert_called_once_with(2)


@all_clouds
@pytest.mark.parametrize(
    "contents,ignores_condition",
    [(b"MEOW", False), (b"MEOW", True), (b"meow meow", False), (b"", False)],
)
def test_read_of_an_unpinned_file_changed_since_listed_fails(
    cloud_type,
    version_aware,
    client,
    listed,
    requests,
    monkeypatch,
    contents,
    ignores_condition,
):
    file = listed("cat", pinned=False)
    client.fs.pipe_file(file.get_fs_path(), contents)
    if ignores_condition:
        if cloud_type == "azure":
            # Drop If-Match before SharedKey signing so Azurite accepts the request.
            download = BlobOperations.download

            async def drop_if_match(self, *args, **kwargs):
                headers = dict(kwargs.get("headers") or {})
                headers.pop("If-Match", None)
                kwargs["headers"] = headers
                return await download(self, *args, **kwargs)

            monkeypatch.setattr(BlobOperations, "download", drop_if_match)
        else:
            requests.replaced["If-Match"] = None

    for read, _, _ in READS:
        requests.clear()
        # a file with no bytes answers a range with no etag
        with pytest.raises(
            FileNotFoundError, match=r"changed .* \((etag|size) was"
        ) as e:
            read(file)
        [request] = requests
        if cloud_type == "s3":
            assert request[2]["If-Match"] == f'"{file.etag}"'
            assert ("now another" in str(e.value)) != ignores_condition
        elif cloud_type == "azure":
            if not ignores_condition:
                assert request[2]["If-Match"] == f'"{file.etag}"'
            assert ("now another" in str(e.value)) != ignores_condition


@pytest.mark.parametrize(
    "cloud_type,field,value",
    [
        *(
            (cloud, field, value)
            for cloud in ["s3", "gs", "azure"]
            for field, value in [("size", 0), ("size", -1), ("etag", "")]
        ),
        ("s3", "etag", 'W/"e'),
        ("azure", "etag", 'W/"e'),
        ("azure", "etag", "W/e"),
        ("s3", "local_expiry_check", 1),
        ("s3", "s3_additional_kwargs", {"IfNoneMatch": '"other"'}),
        ("s3", "req_kw", {"IfModifiedSince": datetime(2000, 1, 1, tzinfo=UTC)}),
    ],
    indirect=["cloud_type"],
)
def test_unpinned_read_that_cannot_be_checked_is_left_to_the_stream(
    cloud_type, version_aware, client, listed, requests, monkeypatch, field, value
):
    file = listed("cat", pinned=False)
    target = file if field in ("size", "etag") else client.fs
    monkeypatch.setattr(target, field, value, raising=False)

    if field == "etag" and value:
        with pytest.raises(FileNotFoundError, match=r"changed .* \(etag was"):
            file.read()
    else:
        assert [read(file) for read, _, _ in READS] == [r for _, r, _ in READS]

    assert (
        requests[0][0] == "HEAD"
        if cloud_type in ("s3", "azure")
        else not _is_get_of("cat", requests[0])
    )


@s3_only
@pytest.mark.parametrize("pinned", [True, False])
@pytest.mark.parametrize("kwargs", ["s3_additional_kwargs", "req_kw"])
def test_s3_read_fails_on_a_condition_of_its_caller_as_the_stream_does(
    cloud_type, version_aware, client, listed, requests, monkeypatch, kwargs, pinned
):
    file = listed("cat", pinned=pinned)
    monkeypatch.setattr(client.fs, kwargs, {"IfMatch": '"stale"'})

    for read in [_stream_read, *(read for read, _, _ in READS)]:
        requests.clear()
        with pytest.raises(OSError, match="Precondition Failed") as error:
            read(file)
        assert not isinstance(error.value, FileNotFoundError)
        [(method, _, headers, _)] = requests
        assert (method, headers["If-Match"]) == ("HEAD", '"stale"')


@s3_only
def test_s3_unpinned_read_of_a_response_of_no_length_is_left_to_the_stream(
    cloud_type, version_aware, listed, requests, s3_answers
):
    file = listed("cat", pinned=False)
    s3_answers(lambda response, _: response.pop("ContentLength"))

    for read, expected, byte_range in READS:
        requests.clear()
        assert read(file) == expected
        # the response to a range gives its length in ``Content-Range``
        ranges = [byte_range] if byte_range else [None, "bytes=0-3"]
        assert [request[2].get("Range") for request in requests] == ranges


@s3_only
def test_s3_unpinned_read_of_a_response_of_no_etag_checks_the_file_with_a_head(
    cloud_type, version_aware, listed, requests, s3_answers
):
    file = listed("cat", pinned=False)
    s3_answers(lambda response, _: response.pop("ETag"))

    for read, expected in [(_stream_read, b"meow"), *((r, e) for r, e, _ in READS)]:
        requests.clear()
        assert read(file) == expected
        assert [request[0] for request in requests] == ["GET", "HEAD"]


@s3_only
def test_s3_unpinned_read_of_a_response_of_no_etag_heads_on_one_connection(
    cloud_type, version_aware, cloud_test_catalog, listed, requests, s3_answers
):
    data = b"m" * (8 << 20)
    file = listed("big", pinned=False, data=data)
    config = {
        **cloud_test_catalog.client_config,
        "config_kwargs": {"max_pool_connections": 1},
        "skip_instance_cache": True,
    }
    client = cloud_test_catalog.catalog.get_client(
        cloud_test_catalog.src_uri, client_config=config
    )
    s3_answers(lambda response, _: response.pop("ETag"))

    assert sync(client.fs.loop, client._read_checked, file, -1, timeout=30) == data
    assert [request[0] for request in requests] == ["GET", "HEAD"]


@s3_only
def test_s3_unpinned_read_of_a_response_of_no_etag_and_no_length_reads_no_body(
    cloud_type, version_aware, listed, requests, s3_answers
):
    file = listed("cat", pinned=False)

    async def unread():
        raise AssertionError("a body of no length was read")

    def answer(response, kwargs):
        del response["ETag"]
        if "Range" not in kwargs:
            del response["ContentLength"]
            response["Body"].read = unread

    s3_answers(answer)

    assert file.read_bytes() == b"meow"
    # the stream's range read checks the file with one HEAD
    assert [(r[0], r[2].get("Range")) for r in requests] == [
        ("GET", None),
        ("GET", "bytes=0-3"),
        ("HEAD", None),
    ]


@s3_only
def test_s3_open_file_of_no_etag_heads_until_a_range_finds_its_version(
    cloud_type, version_aware, listed, requests, s3_answers
):
    data = random.Random(0).randbytes(5 * BLOCK)  # noqa: S311
    file = listed("blocks", pinned=False, data=data)
    s3_answers(lambda response, _: response.pop("ETag"))

    with file.open(block_size=BLOCK) as stream:
        assert stream.read(BLOCK) == data[:BLOCK]
        stream.seek(3 * BLOCK)
        assert stream.read(1) == data[3 * BLOCK : 3 * BLOCK + 1]

    methods = ["GET", "HEAD", "GET"] if version_aware else ["GET", "HEAD"] * 2
    assert [r[0] for r in requests] == methods
    assert "If-Match" in requests[2][2]


@s3_only
def test_s3_read_of_an_empty_etag_heads_past_s3fs_listings(
    cloud_type, version_aware, client, listed, requests, s3_answers
):
    file = listed("cat", pinned=False)
    s3_answers(lambda response, _: response.update(ETag='""'))
    listing = client.fs.ls(client.name, detail=True)
    client.fs.call_s3("put_object", Bucket=client.name, Key="cat", Body=b"NEW!")
    requests.replaced["If-Match"] = None
    reads = [
        lambda: client.read_checked(file),
        lambda: client.read_checked(file, 2),
        lambda: client._open_remote(file).read(),
    ]

    for read in reads:
        client.fs.dircache[client.name] = listing  # s3fs keeps the listed etag
        requests.clear()
        with pytest.raises(FileNotFoundError, match=r"changed .* \(etag was"):
            read()
        assert [request[0] for request in requests] == ["GET", "HEAD"]


def _ignoring_versions(monkeypatch, dropped, request="get_object"):
    """Answers a ``request`` of a version with the current object, without
    ``dropped``."""
    call_s3 = S3FileSystem._call_s3

    async def s3(self, method, *args, **kwargs):
        if method != request or "VersionId" not in kwargs:
            return await call_s3(self, method, *args, **kwargs)
        kwargs.pop("VersionId")
        response = await call_s3(self, method, *args, **kwargs)
        for header in dropped:
            response.pop(header, None)
        return response

    monkeypatch.setattr(S3FileSystem, "_call_s3", s3)


@s3_only
@pinned_only
@pytest.mark.parametrize("ignores_condition", [False, True])
@pytest.mark.parametrize("dropped", [["VersionId"], ["VersionId", "ETag"]])
def test_s3_open_file_fails_on_a_range_naming_no_version(
    cloud_type,
    version_aware,
    client,
    listed,
    requests,
    monkeypatch,
    ignores_condition,
    dropped,
):
    file = listed("blocks", pinned=False, data=b"a" * (4 * BLOCK))
    _ignoring_versions(monkeypatch, dropped)

    with file.open(block_size=BLOCK) as stream:
        assert stream.read(BLOCK) == b"a" * BLOCK
        client.fs.pipe_file(file.get_fs_path(), b"C" * (4 * BLOCK))
        if ignores_condition:
            requests.replaced["If-Match"] = None
        stream.seek(3 * BLOCK)
        with pytest.raises(FileNotFoundError, match=r"changed .* \(etag was"):
            stream.read(1)


@s3_only
@pinned_only
@pytest.mark.parametrize("ignores_condition", [False, True])
def test_s3_pickled_open_file_keeps_its_etag_check(
    cloud_type, version_aware, client, listed, requests, monkeypatch, ignores_condition
):
    file = listed("blocks", pinned=False, data=b"a" * (4 * BLOCK))
    _ignoring_versions(monkeypatch, ["VersionId"])

    with client._open_remote(file, BLOCK) as stream:
        assert stream.read(BLOCK) == b"a" * BLOCK
        copy = pickle.loads(pickle.dumps(stream))  # noqa: S301
    client.fs.pipe_file(file.get_fs_path(), b"C" * (4 * BLOCK))
    if ignores_condition:
        requests.replaced["If-Match"] = None

    with copy:
        copy.seek(3 * BLOCK)
        with pytest.raises(FileNotFoundError, match=r"changed .* \(etag was"):
            copy.read(1)


@s3_only
@pinned_only
@pytest.mark.parametrize("pickled", [False, True])
def test_s3_open_file_of_a_listed_version_fails_on_a_range_naming_none(
    cloud_type, version_aware, client, listed, monkeypatch, pickled
):
    file = listed("blocks", data=b"a" * (4 * BLOCK))

    with client._open_remote(file, BLOCK) as stream:
        assert stream.read(BLOCK) == b"a" * BLOCK
        copy = pickle.loads(pickle.dumps(stream)) if pickled else stream  # noqa: S301
        _ignoring_versions(monkeypatch, ["VersionId", "ETag"])
        client.fs.pipe_file(file.get_fs_path(), b"C" * (4 * BLOCK))
        copy.seek(3 * BLOCK)
        with pytest.raises(FileNotFoundError, match=r"changed .* \(etag was"):
            copy.read(1)


@s3_only
@pinned_only
@pytest.mark.parametrize("changed", [False, True])
def test_s3_pinned_read_of_a_response_naming_no_version_takes_only_the_listed_etag(
    cloud_type, version_aware, client, listed, monkeypatch, changed
):
    file = listed("cat", etag="")
    if changed:
        client.fs.pipe_file(file.get_fs_path(), b"MEOW")
    _ignoring_versions(monkeypatch, ["VersionId", "ETag"])

    for read in [_stream_read, lambda f: f.read_bytes(), lambda f: f.read_bytes(2)]:
        with pytest.raises(FileNotFoundError, match=r"changed .* \(etag was"):
            read(file)


@s3_only
@pinned_only
@pytest.mark.parametrize("changed", [False, True])
def test_s3_read_of_no_bytes_takes_a_head_naming_no_version_by_the_listed_etag(
    cloud_type, version_aware, client, listed, monkeypatch, changed
):
    file = listed("cat")
    if changed:
        client.fs.pipe_file(file.get_fs_path(), b"MEOW")
    _ignoring_versions(monkeypatch, ["VersionId"], "head_object")

    if not changed:
        assert file.read_bytes(0) == b""
        return
    with pytest.raises(FileNotFoundError, match=r"changed .* \(etag was"):
        file.read_bytes(0)


@s3_only
@pytest.mark.parametrize("pinned", [True, False])
def test_s3_read_with_a_local_expiry_check_is_left_to_s3fs(
    cloud_type, version_aware, client, listed, requests, monkeypatch, pinned
):
    file = listed("cat", pinned=pinned)
    monkeypatch.setattr(client.fs, "local_expiry_check", True)

    for read in [_stream_read, *(read for read, _, _ in READS)]:
        requests.clear()
        read(file)
        assert requests[0][0] == "HEAD"


class _LockedCallback(Callback):
    def __init__(self):
        super().__init__()
        self.lock = threading.Lock()


@s3_only
@pinned_only
def test_s3_pickled_open_file_keeps_only_what_reads_it(
    cloud_type, version_aware, cloud_test_catalog, client, listed
):
    class Local(File):
        pass

    file = Local(**listed("cat", pinned=False).model_dump())
    file._set_stream(cloud_test_catalog.catalog, download_cb=_LockedCallback())

    with client._open_remote(file, 2) as stream:
        assert stream.read(1) == b"m"
        copy = pickle.loads(pickle.dumps(stream))  # noqa: S301
    client.fs.pipe_file(file.get_fs_path(), b"MEOW")

    with copy:
        assert copy.read() == b"eow"


@s3_only
@pinned_only
def test_s3_read_of_no_bytes_fails_on_a_head_of_another_version(
    cloud_type, version_aware, listed, s3_answers
):
    file = listed("cat")
    s3_answers(lambda response, _: response.update(VersionId="v2"), "head_object")

    with pytest.raises(OSError, match=r"unexpected response .*version 'v2'") as error:
        file.read_bytes(0)
    assert not isinstance(error.value, FileNotFoundError)


@s3_only
@pinned_only
def test_s3_open_file_reads_on_from_the_version_read_0_found(
    cloud_type, version_aware, client, listed, requests
):
    file = listed("cat", pinned=False)

    with file.open() as stream:
        assert stream.read(0) == b""
        client.fs.pipe_file(file.get_fs_path(), b"MEOW")
        assert stream.read() == b"meow"
    assert [request[0] for request in requests] == ["HEAD", "PUT", "GET"]


@checked_stream
@pytest.mark.parametrize("pinned", [True, False])
def test_read_of_no_bytes_checks_the_file_with_a_head(
    cloud_type, version_aware, client, listed, requests, pinned
):
    file = listed("cat", pinned=pinned)
    if cloud_type == "s3":
        requests.replaced["Range"] = None  # a GET would read all of the file

    assert file.read_bytes(0) == b""
    assert [request[0] for request in requests] == ["HEAD"]

    if file.version:
        file.size = 7
    else:
        client.fs.pipe_file(file.get_fs_path(), b"MEOW")
    with pytest.raises(FileNotFoundError, match=r"changed .* \((size|etag) was"):
        file.read_bytes(0)


@all_clouds
@pytest.mark.parametrize("path,size", [("cat", 2), ("cat", 7), ("empty", 7)])
@pytest.mark.parametrize("pinned", [True, False])
def test_read_of_a_file_of_another_size_fails_in_one_request_if_it_is_pinned(
    cloud_type, version_aware, client, listed, requests, path, size, pinned
):
    file = listed(path, pinned=pinned, size=size)
    now = len(TREE[path])
    is_pinned = client._is_pinned(file)

    for read, expected, byte_range in READS:
        # a file with no bytes has none in the range of a partial read
        if not is_pinned and (now or not byte_range):
            assert read(file) == expected[:now]
            continue
        with pytest.raises(
            FileNotFoundError, match=rf"changed .* \(size was {size}, now {now}\)"
        ):
            read(file)

    assert not is_pinned or len(requests) == len(READS)


@all_clouds
@pytest.mark.parametrize("pinned", [True, False])
def test_read_of_a_file_deleted_since_listed_fails(
    cloud_type, version_aware, client, listed, pinned
):
    file = listed("cat", pinned=pinned)
    if file.version and cloud_type == "s3":
        client.fs.call_s3(
            "delete_object", Bucket=client.name, Key="cat", VersionId=file.version
        )
    elif file.version and cloud_type == "azure":
        file.version = "2000-01-01T00:00:00.0000000Z"
    elif file.version:
        file.version = "1"  # the emulator keeps a deleted generation
    else:
        client.fs.rm(file.get_fs_path())

    reads = [_stream_read, lambda f: f.read_bytes(0), *(r for r, _, _ in READS)]
    for read in reads:
        with pytest.raises(FileNotFoundError):
            read(file)


@both
@pinned_only
@pytest.mark.parametrize("sent_range", [None, "bytes=1-2"])
def test_partial_read_of_a_response_to_another_range(
    cloud_type, version_aware, listed, requests, sent_range
):
    file = listed("cat")
    requests.replaced["Range"] = sent_range

    if sent_range is None:
        assert file.read_bytes(2) == b"me"
    else:
        with pytest.raises(OSError, match="cat: unexpected response") as error:
            file.read_bytes(2)
        assert not isinstance(error.value, FileNotFoundError)

    assert len(requests) == 1


@azure_only
@pytest.mark.parametrize("sent_range", [None, "bytes=1-2"])
def test_azure_partial_read_of_a_response_to_another_range(
    cloud_type, version_aware, listed, requests, monkeypatch, sent_range
):
    file = listed("cat", pinned=False)
    download = BlobOperations.download

    async def replace_range(self, *args, **kwargs):
        kwargs["range"] = sent_range
        return await download(self, *args, **kwargs)

    monkeypatch.setattr(BlobOperations, "download", replace_range)

    if sent_range is None:
        assert file.read_bytes(2) == b"me"
    else:
        with pytest.raises(OSError, match="cat: unexpected response") as error:
            file.read_bytes(2)
        assert not isinstance(error.value, FileNotFoundError)

    assert len(requests) == 1


@azure_only
def test_azure_gzip_content_encoding_reads_raw_bytes_in_one_request(
    cloud_type, version_aware, cloud_test_catalog, client, requests
):
    payload = gzip.compress(b"hello azure gzip " * 50)
    file = client.upload(
        payload,
        "encoded.gz",
        write_config=WriteConfig(content_encoding="gzip"),
    )
    file._set_stream(cloud_test_catalog.catalog, caching_enabled=False)

    for read, expected in [
        (lambda f: f.read(), payload),
        (lambda f: f.read_bytes(16), payload[:16]),
        (_stream_read, payload),
    ]:
        requests.clear()
        assert read(file) == expected
        [request] = requests
        assert _is_get_of("encoded.gz", request)


@azure_only
@pytest.mark.parametrize("pinned", [True, False])
def test_azure_prefixed_source_partial_read_with_caching_is_one_request(
    cloud_type,
    version_aware,
    cloud_test_catalog,
    client,
    listed,
    requests,
    mocker,
    pinned,
):
    file = listed("dogs/dog1", pinned=pinned, caches=True)
    file.source, file.path = f"{cloud_test_catalog.src_uri}/dogs", "dog1"
    file._download_cb = mocker.Mock()

    assert file.read_bytes(2) == b"wo"

    [request] = requests
    assert _is_get_of("dogs/dog1", request)
    assert client.cache.get_path(file) is None
    file._download_cb.relative_update.assert_called_once_with(2)


@azure_only
@pytest.mark.parametrize("blob_name", ["dir/a #b.txt", "dir/a ?#b.txt", "?"])
def test_azure_special_character_blob_name_is_one_request(
    cloud_type, version_aware, cloud_test_catalog, client, requests, blob_name
):
    async def upload():
        async with client.fs.service_client.get_blob_client(
            client.name, blob_name
        ) as bc:
            return await bc.upload_blob(b"special!", overwrite=True)

    res = sync(client.fs.loop, upload)
    file = File(
        source=client.uri,
        path=blob_name,
        size=8,
        etag=res["etag"].strip('"'),
        version=(res.get("version_id") or "") if version_aware else "",
    )
    file._set_stream(cloud_test_catalog.catalog, caching_enabled=False)
    requests.clear()

    assert file.read_bytes() == b"special!"
    assert len(requests) == 1
    assert requests[0][0] == "GET"

    requests.clear()
    with file.open(block_size=4) as stream:
        assert stream.read(4) == b"spec"
    assert len(requests) == 1
    assert requests[0][0] == "GET"


@s3_only
@pinned_only
@pytest.mark.parametrize(
    "answer,error,message",
    [
        ("another_version", OSError, r"unexpected response .* version 'v2'"),
        ("condition", OSError, "no"),
        ("not_version_aware", ValueError, "not version aware"),
    ],
)
def test_s3_pinned_read_fails_on_a_version_or_a_condition_it_did_not_send(
    cloud_type,
    version_aware,
    cloud_test_catalog,
    listed,
    monkeypatch,
    answer,
    error,
    message,
):
    file = listed("cat")
    config = cloud_test_catalog.catalog.client_config
    monkeypatch.setitem(config, "version_aware", answer != "not_version_aware")
    call_s3 = S3FileSystem._call_s3

    async def s3(self, method, *args, **kwargs):
        if answer == "condition":
            failed = {"Code": "PreconditionFailed", "Message": "no"}
            metadata = {"HTTPStatusCode": 412}
            raise ClientError({"Error": failed, "ResponseMetadata": metadata}, method)
        return {**await call_s3(self, method, *args, **kwargs), "VersionId": "v2"}

    monkeypatch.setattr(S3FileSystem, "_call_s3", s3)

    with pytest.raises(error, match=message) as raised:
        file.read()
    assert not isinstance(raised.value, FileNotFoundError)


@both
@pinned_only
@pytest.mark.parametrize("read", [READS[0][0], _stream_read])
def test_read_sends_the_payer(
    cloud_type, version_aware, cloud_test_catalog, listed, requests, monkeypatch, read
):
    payer = 1 if cloud_type == "s3" else "payer"
    config = cloud_test_catalog.catalog.client_config
    monkeypatch.setitem(config, "requester_pays", payer)
    file = listed("cat")

    assert read(file) == b"meow"

    _, _, headers, params = requests[-1]
    sent = headers.get("x-amz-request-payer"), params.get("userProject")
    assert sent == (("requester", None) if cloud_type == "s3" else (None, "payer"))


@all_clouds
@pytest.mark.parametrize("is_checked", [True, False])
def test_read_reads_the_file_it_was_asked_for(
    cloud_type, version_aware, client, listed, monkeypatch, is_checked
):
    file = listed("cat")
    read_checked = type(client)._read_checked

    async def change_then_read(self, snapshot, length):
        file.path, file.version, file.location = "dogs/dog1", "", {"vtype": "tar"}
        return await read_checked(self, snapshot, length) if is_checked else None

    monkeypatch.setattr(type(client), "_read_checked", change_then_read)

    assert file.read_bytes(2) == b"me"


def _tar(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


@all_clouds
@pytest.mark.parametrize("pinned", [True, False])
def test_read_of_no_bytes_of_a_tar_member_checks_its_archive(
    cloud_type, version_aware, cloud_test_catalog, client, listed, pinned
):
    archive = listed("a.tar", data=_tar({"_SUCCESS": b"", "x": b"x"}), pinned=pinned)
    members = {member.name: member for member in process_tar(archive)}
    for member in members.values():
        member._set_stream(cloud_test_catalog.catalog, caching_enabled=False)
    client.fs.pipe_file(client.get_uri("a.tar"), _tar({"x": b"y"}))

    def read_past_the_end(member):
        with member.open() as stream:
            stream.seek(0, io.SEEK_END)
            return stream.read()

    reads = [
        members["_SUCCESS"].read,
        lambda: members["x"].read_bytes(0),
        lambda: read_past_the_end(members["x"]),
    ]
    for read in reads:
        if pinned and version_aware:
            assert read() == b""
            continue
        with pytest.raises(FileNotFoundError, match=r"a\.tar"):
            read()
