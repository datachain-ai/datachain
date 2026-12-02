import asyncio
import functools
import gzip
import io
import random
import threading
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import web
from dateutil.parser import isoparse
from fsspec.asyn import sync
from fsspec.callbacks import DEFAULT_CALLBACK
from gcsfs.core import GCSFile
from gcsfs.extended_gcsfs import BucketType

from datachain.asyn import get_loop
from datachain.cache import Cache
from datachain.client import Client
from datachain.client.gcs import GCSClient
from datachain.client.writeconfig import WriteConfig
from datachain.lib.file import File
from tests.utils import listing_pages


@pytest.mark.parametrize("block_size", [None, 256 * 1024])
def test_tar_member_versioned_gcs_read_ahead(
    catalog,
    monkeypatch,
    small_tar_member_data,
    small_tar_member,
    tar_member_range_requests,
    block_size,
):
    data, raw = small_tar_member_data
    client = GCSClient(
        "bucket",
        {"token": "anon", "default_block_size": 2 * 1024 * 1024, "version_aware": True},
        catalog.cache,
    )
    fs = client.fs
    monkeypatch.setattr(fs, "info", lambda *a, **kw: {"size": len(raw)})
    open_file = fs.open

    def open_readahead(path, **kwargs):
        kwargs.setdefault("cache_type", "readahead")
        return open_file(path, **kwargs)

    monkeypatch.setattr(fs, "open", open_readahead)
    member = small_tar_member(client, version="123")
    requests = tar_member_range_requests(GCSFile)

    with member.open(block_size=block_size) as stream:
        assert stream.read() == data
        assert stream.read() == b""

    for file, _, _ in requests:
        assert isinstance(file, GCSFile)
        assert file.path == "bucket/archive.tar#123"
        assert file.generation == "123"
    assert requests[0][1] == member.location[0]["offset"] > 0
    fetched = sum(end - start for _, start, end in requests)
    expected_block = len(data) if block_size is None else block_size
    assert len(data) <= fetched <= len(data) + expected_block + io.DEFAULT_BUFFER_SIZE
    if block_size is not None:
        assert fetched >= block_size


@pytest.mark.parametrize("streaming", [True, False])
def test_write_kwargs_maps_fields(streaming):
    # gcsfs takes content_type directly and the other content settings via
    # fixed_key_metadata; custom metadata goes to metadata.
    cfg = WriteConfig(
        content_type="application/pdf",
        content_disposition="attachment",
        cache_control="max-age=3600",
        content_encoding="gzip",
        metadata={"a": "b"},
    )
    assert GCSClient._write_kwargs(cfg, streaming=streaming) == {
        "content_type": "application/pdf",
        "metadata": {"a": "b"},
        "fixed_key_metadata": {
            "content_disposition": "attachment",
            "cache_control": "max-age=3600",
            "content_encoding": "gzip",
        },
    }


def test_write_kwargs_empty_config_maps_nothing():
    assert GCSClient._write_kwargs(WriteConfig(), streaming=False) == {}


def test_write_kwargs_rejects_write_options():
    # gcsfs has no raw write-kwargs passthrough, so the escape hatch is rejected.
    cfg = WriteConfig(write_options={"foo": "bar"})
    with pytest.raises(NotImplementedError, match="write_options"):
        GCSClient._write_kwargs(cfg, streaming=False)


_FAKE_SAS = "https://storage.googleapis.com/foo/bar?x-goog-signature=abc"
_VER = "1234567890"
_INFO = {
    "name": "gs://foo/blob.txt",
    "size": 42,
    "etag": "abc123",
    "updated": "2024-01-01T00:00:00Z",
}


def _make_client() -> GCSClient:
    client = GCSClient("foo", {}, MagicMock())
    client._fs = MagicMock()
    client._fs.storage_options = {}  # non-anon
    client._fs.sign.return_value = _FAKE_SAS
    client._fs._info = AsyncMock(return_value=_INFO)
    client._fs._get_file = AsyncMock(return_value=None)
    return client


def test_anon_url():
    client = Client.get_client("gs://foo", None, anon=True)
    assert client.url("bar") == "https://storage.googleapis.com/foo/bar"


def test_anon_versioned_url():
    client = Client.get_client("gs://foo", None, anon=True)
    assert (
        client.url("bar", version_id="1234566")
        == "https://storage.googleapis.com/foo/bar?generation=1234566"
    )


def test_anon_url_hash_in_key():
    client = Client.get_client("gs://foo", None, anon=True)
    assert client.url("dir/file#variant.txt") == (
        "https://storage.googleapis.com/foo/dir/file%23variant.txt"
    )


def test_url_versioned_sign_called_with_hash_generation():
    client = _make_client()
    client.url("blob.txt", version_id=_VER)
    assert f"#{_VER}" in client._fs.sign.call_args[0][0]


def test_url_unversioned_sign_called_with_clean_path():
    client = _make_client()
    client.url("blob.txt")
    assert "#" not in client._fs.sign.call_args[0][0]


# '#' and '?' are valid GCS object key characters, but gcsfs split_path uses
# urlsplit() to extract the generation fragment, which misparses keys that
# contain those characters.  Until that is fixed upstream we raise early with
# a clear error.  The tests below document the *desired* behavior and are
# marked xfail so they become regular passes once the upstream is fixed and our
# guard is removed.
_xfail_special_char_versioned = pytest.mark.xfail(
    reason="gcsfs split_path breaks with '#'/'?' in versioned key names",
    strict=True,
)


@_xfail_special_char_versioned
def test_url_versioned_hash_in_key():
    client = _make_client()
    client.url("dir/file#variant.txt", version_id=_VER)


@_xfail_special_char_versioned
def test_url_versioned_qmark_in_key():
    client = _make_client()
    client.url("dir/file?variant.txt", version_id=_VER)


@_xfail_special_char_versioned
def test_get_file_info_hash_in_key_with_version():
    client = _make_client()
    client.get_file_info("blob#file.txt", version_id=_VER)


@_xfail_special_char_versioned
def test_get_file_info_qmark_in_key_with_version():
    client = _make_client()
    client.get_file_info("blob?file.txt", version_id=_VER)


@_xfail_special_char_versioned
def test_get_size_hash_in_key_with_version():
    client = _make_client()
    sync(
        get_loop(),
        client.get_size,
        File(source="gs://foo", path="blob#file.txt", version=_VER),
    )


@_xfail_special_char_versioned
def test_get_size_qmark_in_key_with_version():
    client = _make_client()
    sync(
        get_loop(),
        client.get_size,
        File(source="gs://foo", path="blob?file.txt", version=_VER),
    )


@_xfail_special_char_versioned
def test_get_current_etag_hash_in_key_with_version():
    client = _make_client()
    sync(
        get_loop(),
        client.get_current_etag,
        File(source="gs://foo", path="blob#file.txt", version=_VER),
    )


@_xfail_special_char_versioned
def test_get_current_etag_qmark_in_key_with_version():
    client = _make_client()
    sync(
        get_loop(),
        client.get_current_etag,
        File(source="gs://foo", path="blob?file.txt", version=_VER),
    )


def test_get_file_with_version():
    client = _make_client()
    sync(
        get_loop(),
        client.get_file,
        "gs://foo/blob.txt",
        "/dev/null",
        DEFAULT_CALLBACK,
        version_id=_VER,
    )
    args, kwargs = client._fs._get_file.call_args
    assert args[0] == f"gs://foo/blob.txt#{_VER}"
    assert kwargs.get("generation") is None


@_xfail_special_char_versioned
def test_get_file_hash_in_key_with_version():
    client = _make_client()
    sync(
        get_loop(),
        client.get_file,
        "gs://foo/blob#file.txt",
        "/dev/null",
        DEFAULT_CALLBACK,
        version_id=_VER,
    )
    args, kwargs = client._fs._get_file.call_args
    assert args[0] == f"gs://foo/blob#file.txt#{_VER}"
    assert kwargs.get("generation") is None


@_xfail_special_char_versioned
def test_get_file_qmark_in_key_with_version():
    client = _make_client()
    sync(
        get_loop(),
        client.get_file,
        "gs://foo/blob?file.txt",
        "/dev/null",
        DEFAULT_CALLBACK,
        version_id=_VER,
    )
    args, kwargs = client._fs._get_file.call_args
    assert args[0] == f"gs://foo/blob?file.txt#{_VER}"
    assert kwargs.get("generation") is None


@pytest.mark.parametrize(
    "value",
    [
        "2026-09-30T23:00:00.123Z",
        "2026-09-30T23:00:00.12Z",
        "2026-09-30T23:00:00.123456789Z",
        "2026-09-30T23:00:00Z",
        "2026-09-30T23:00:00+02:00",
    ],
)
def test_parse_timestamp_matches_isoparse(value):
    parsed = GCSClient.parse_timestamp(value)
    assert parsed == isoparse(value)
    assert isinstance(parsed.tzinfo, timezone)


class _Recording(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.read = set()

    def __getitem__(self, key):
        self.read.add(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.read.add(key)
        return super().get(key, default)


_PLAIN = b"hello world " * 400
_GZIPPED = gzip.compress(_PLAIN)


@pytest.fixture
def gcs_stub_url():
    async def metadata(request):
        return web.json_response(
            {
                "kind": "storage#object",
                "bucket": "b",
                "name": "data.txt",
                "generation": _VER,
                "size": str(len(_GZIPPED)),
                "etag": "e1",
                "contentEncoding": "gzip",
                "updated": "2026-10-28T00:00:00Z",
            }
        )

    async def media(request):
        if "gzip" not in request.headers.get("Accept-Encoding", ""):
            return web.Response(body=_PLAIN)
        start, end = 0, len(_GZIPPED) - 1
        if rng := request.headers.get("Range"):
            first, last = rng.removeprefix("bytes=").split("-")
            start, end = int(first), int(last or end)
        return web.Response(
            status=206 if rng else 200,
            body=_GZIPPED[start : end + 1],
            headers={"Content-Encoding": "gzip"},
        )

    app = web.Application()
    app.router.add_get("/storage/v1/b/b/o/data.txt", metadata)
    app.router.add_get("/download/storage/v1/b/b/o/data.txt", media)
    runner = web.AppRunner(app)
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    run = functools.partial(asyncio.run_coroutine_threadsafe, loop=loop)
    try:
        run(runner.setup()).result()
        run(web.TCPSite(runner, "127.0.0.1", 0).start()).result()
        yield f"http://127.0.0.1:{runner.addresses[0][1]}"
    finally:
        run(runner.cleanup()).result()
        loop.call_soon_threadsafe(loop.stop)
        thread.join()
        loop.close()


@pytest.fixture
def stub_client(request, gcs_stub_url, tmp_path, mocker):
    mocker.patch(
        "gcsfs.extended_gcsfs.ExtendedGcsFileSystem._get_bucket_type",
        AsyncMock(return_value=BucketType.UNKNOWN),
    )
    client = GCSClient(
        "b",
        {
            "endpoint_url": gcs_stub_url,
            "token": "anon",
            "skip_instance_cache": True,
            "session_kwargs": getattr(request, "param", None),
        },
        Cache(str(tmp_path / "cache"), str(tmp_path / "tmp")),
    )
    yield client
    if client.fs._session is not None:
        sync(get_loop(), client.fs._session.close)


_STUB_FILE = File(
    source="gs://b", path="data.txt", version=_VER, etag="e1", size=len(_GZIPPED)
)


@pytest.mark.parametrize(
    "stub_client",
    [
        None,
        {"headers": None},
        {"headers": [("X-Caller", "1")]},
        {"headers": {"accept-encoding": "identity"}},
    ],
    ids=["default", "no-headers", "header-pairs", "caller-accept-encoding"],
    indirect=True,
)
def test_cached_read_of_gzip_encoded_object_keeps_stored_bytes(stub_client):
    stub_client.put_in_cache(_STUB_FILE)

    assert Path(stub_client.cache.get_path(_STUB_FILE)).read_bytes() == _GZIPPED


@pytest.mark.parametrize("offset", [0, 10], ids=["from-start", "seek"])
def test_uncached_read_of_gzip_encoded_object_keeps_stored_bytes(stub_client, offset):
    with stub_client.open_object(_STUB_FILE, use_cache=False, block_size=16) as f:
        f.seek(offset)
        data = f.read()

    assert data == _GZIPPED[offset:]


@pytest.mark.parametrize("version_aware", [False, True])
def test_listing_asks_for_every_field_it_reads(version_aware):
    client = _make_client()
    client._fs.version_aware = version_aware
    items = [
        _Recording(_gen("a", 1, 1, deleted=2)),
        _Recording(_gen("a", 2, 2)),
    ]
    client._fs._call = AsyncMock(return_value={"items": items})

    sync(get_loop(), client._list_page, "", "", None)

    fields = client._fs._call.call_args.kwargs["fields"]
    assert fields == GCSClient.LIST_FIELDS
    sent = set(fields.removeprefix("items(").split(")")[0].split(","))
    assert set().union(*(i.read for i in items)) <= sent


@pytest.mark.parametrize("cloud_type", ["gs"], indirect=True)
@pytest.mark.parametrize("version_aware", [True], indirect=True)
def test_gcs_small_reads_share_one_block_request(
    cloud_test_catalog_upload, fetched_bytes
):
    ctc = cloud_test_catalog_upload
    client = ctc.catalog.get_client(ctc.src_uri)
    file = client.upload(b"a" * 4096, "blocks.bin")
    with client.open_object(file, use_cache=False, block_size=1024) as stream:
        for _ in range(8):
            assert stream.read(16) == b"a" * 16
    assert fetched_bytes == [1040, 1]


def test_gcs_md5_decoded_to_hex_and_absent_fallback():
    import base64

    md5_hex = "d41d8cd98f00b204e9800998ecf8427e"
    md5_b64 = base64.b64encode(bytes.fromhex(md5_hex)).decode()
    client = _make_client()

    with_md5 = {
        "name": "a.txt",
        "size": "5",
        "generation": "7",
        "etag": "e1",
        "md5Hash": md5_b64,
        "updated": "2026-10-01T00:00:00Z",
    }
    assert client._file_row(with_md5).md5 == md5_hex
    assert client.info_to_file(with_md5, "a.txt").md5 == md5_hex

    composite = {k: v for k, v in with_md5.items() if k != "md5Hash"}
    assert client._file_row(composite).md5 == ""
    assert client.info_to_file(composite, "a.txt").md5 == ""


def test_gcs_unpinned_check_unchanged_uses_md5_when_present():
    import base64

    md5_1 = "d41d8cd98f00b204e9800998ecf8427e"
    md5_2 = "098f6bcd4621d373cade4e832627b4f6"
    b64_1 = base64.b64encode(bytes.fromhex(md5_1)).decode()
    b64_2 = base64.b64encode(bytes.fromhex(md5_2)).decode()

    client = _make_client()
    remote_info = {
        "name": "gs://foo/blob.txt",
        "size": 42,
        "etag": "etag-after-acl-change",
        "md5Hash": b64_1,
        "updated": "2024-01-02T00:00:00Z",
    }
    client._fs._info = AsyncMock(return_value=remote_info)

    file = File(source="gs://foo", path="blob.txt", etag="old-etag", md5=md5_1)
    client.check_unchanged(file)
    client.check_unchanged(file, info=remote_info)

    changed_info = {**remote_info, "md5Hash": b64_2}
    client._fs._info = AsyncMock(return_value=changed_info)
    with pytest.raises(FileNotFoundError, match=f"md5 was {md5_1}, now {md5_2}"):
        client.check_unchanged(file)
    with pytest.raises(FileNotFoundError, match=f"md5 was {md5_1}, now {md5_2}"):
        client.check_unchanged(file, info=changed_info)

    composite = File(source="gs://foo", path="blob.txt", etag="old-etag", md5="")
    with pytest.raises(
        FileNotFoundError, match="etag was old-etag, now etag-after-acl-change"
    ):
        client.check_unchanged(composite, info=remote_info)


def test_file_get_hash_uses_md5_when_present():
    g1 = File(source="gs://b", path="a.txt", etag="e1", md5="abc123")
    g2 = File(source="gs://b", path="a.txt", etag="e2", md5="abc123")
    g3 = File(source="gs://b", path="a.txt", etag="e2", md5="def456")
    assert g1.get_hash() == g2.get_hash()
    assert g1.get_hash() != g3.get_hash()

    s1 = File(source="s3://b", path="a.txt", etag="e1")
    s2 = File(source="s3://b", path="a.txt", etag="e2")
    assert s1.get_hash() != s2.get_hash()


def _gen(name, generation, created, deleted=None, updated=None):
    item = {
        "name": name,
        "generation": str(generation),
        "etag": f"e{generation}",
        "size": "1",
        "timeCreated": f"2026-10-01T00:00:0{created}Z",
        "updated": f"2026-10-01T00:00:0{created if updated is None else updated}Z",
    }
    if deleted is not None:
        item["timeDeleted"] = f"2026-10-01T00:00:0{deleted}Z"
    return item


def test_file_row_preserves_noncurrent_metadata_update_time():
    client = _make_client()
    client._fs.version_aware = True

    live = client._file_row(_gen("a", 2, 2, updated=9))
    noncurrent = client._file_row(_gen("a", 1, 1, deleted=2, updated=9))

    assert (live.last_modified.second, noncurrent.last_modified.second) == (9, 9)


def test_rows_for_deleted_objects_from_generations_across_pages():
    client = _make_client()
    client._fs.version_aware = True
    client._fs._call = AsyncMock(
        side_effect=[
            # overwritten at 2, deleted at 3, recreated at 4, deleted at 5
            {"items": [_gen("a", 1, 1, 2)], "nextPageToken": "t"},
            {
                "items": [
                    _gen("a", 2, 2, 3, updated=9),
                    _gen("a", 3, 4, 5),
                    _gen("b", 9, 1),
                ]
            },
        ]
    )

    pages = sync(get_loop(), listing_pages, client)
    rows = [
        (r.path, r.version, r.is_deleted, r.last_modified.second)
        for page in pages
        for r in page.rows
    ]

    assert [page.last for page in pages] == ["a", "b"]
    assert [len(page.rows) for page in pages] == [1, 4]
    assert rows == [
        ("a", "1", False, 1),
        ("a", "2", False, 9),
        ("a", "3", False, 4),
        ("a", "deleted:3", True, 5),
        ("b", "9", False, 1),
    ]


def test_live_generation_prevents_deleted_row_across_pages():
    client = _make_client()
    client._fs.version_aware = True
    client._fs._call = AsyncMock(
        side_effect=[
            # fake-gcs-server lists the current generation first
            {"items": [_gen("a", 2, 2), _gen("a", 1, 1, 2)], "nextPageToken": "t"},
            {"items": [_gen("b", 3, 1)]},
        ]
    )

    pages = sync(get_loop(), listing_pages, client)

    rows = [(r.path, r.version, r.is_deleted) for page in pages for r in page.rows]
    assert sorted(rows) == [("a", "1", False), ("a", "2", False), ("b", "3", False)]


@pytest.mark.parametrize(
    "items,expected",
    [
        ([_gen("a", 1, 1, 2), _gen("a", 3, 3)], []),
        ([_gen("a", 10, 2, 3), _gen("a", 20, 3), _gen("a", 30, 1, 2)], []),
        ([_gen("a", 10, 4, 5), _gen("a", 30, 1, 2)], [("deleted:10", 5)]),
    ],
)
def test_deleted_fact_does_not_assume_complete_or_chronological_generations(
    items, expected
):
    client = _make_client()
    client._fs.version_aware = True
    client._fs._call = AsyncMock(return_value={"items": items})
    pages = sync(get_loop(), listing_pages, client)
    assert [
        (row.version, row.last_modified.second)
        for page in pages
        for row in page.rows
        if row.is_deleted
    ] == expected


def test_live_generation_after_empty_page_prevents_deleted_row():
    client = _make_client()
    client._fs.version_aware = True
    client._fs._call = AsyncMock(
        side_effect=[
            {"items": [_gen("a", 1, 1, 2)], "nextPageToken": "one"},
            {"items": [], "nextPageToken": "two"},
            {"items": [_gen("a", 3, 3)]},
        ]
    )
    pages = sync(get_loop(), listing_pages, client)
    assert not any(row.is_deleted for page in pages for row in page.rows)


def test_page_past_hi_holds_no_generation():
    client = _make_client()
    client._fs.version_aware = True
    client._fs._call = AsyncMock(
        return_value={
            "items": [_gen("a", 1, 1, 2)],
            "prefixes": ["z/"],
            "nextPageToken": "t",
        }
    )

    page = sync(get_loop(), client._list_page, "", "", None, "b")

    assert [(r.path, r.version, r.is_deleted) for r in page.rows] == [
        ("a", "1", False),
        ("a", "deleted:1", True),
    ]


def _random_generations(rng):
    """Generations of random names: each is overwritten or deleted after a
    while, or stays live; and the rows for deleted objects they make."""
    t0, items, deletes, generation = (
        datetime(2026, 10, 1, tzinfo=UTC),
        [],
        [],
        0,
    )
    for name in sorted(
        {"".join(rng.choices("ab0123", k=rng.randint(1, 5))) for _ in range(150)}
    ):
        t = 0
        count = rng.choice([1, 1, 2, 4, 9])
        for i in range(count):
            generation += 1
            item = {
                "name": name,
                "generation": str(generation),
                "etag": "e",
                "size": "1",
            }
            item["timeCreated"] = item["updated"] = (
                t0 + timedelta(seconds=t)
            ).isoformat()
            t += 1
            if i < count - 1 or rng.random() < 0.5:
                deleted = rng.random() < 0.5 or i == count - 1
                item["timeDeleted"] = (t0 + timedelta(seconds=t)).isoformat()
                if deleted:
                    t += 1  # the next generation comes later
            items.append(item)
        if items[-1].get("timeDeleted"):
            deletes.append((name, f"deleted:{generation}"))
    return items, deletes


@pytest.mark.parametrize("seed", range(20))
def test_rows_for_deleted_objects_survive_ranges_that_split_in_flight(seed, mocker):
    mocker.patch("datachain.client.ranges.LIST_WORKERS", 8)
    mocker.patch("datachain.client.ranges.YOUNG_PAGES", 1)
    rng = random.Random(seed)  # noqa: S311
    items, deletes = _random_generations(rng)

    async def call(*_, **query):
        await asyncio.sleep(rng.random() / 200)
        start, end = query["startOffset"], query["endOffset"]
        chosen = [
            d
            for d in items
            if (start is None or d["name"] >= start)
            and (end is None or d["name"] < end)
        ]
        at, size = int(query["pageToken"] or 0), query["maxResults"]
        page = {"items": chosen[at : at + size]}
        if at + size < len(chosen):
            page["nextPageToken"] = str(at + size)
        return page

    client = _make_client()
    client._fs.version_aware = True
    client._fs._call = call
    client.LIST_PAGE_SIZE = 4

    async def listed():
        return [r async for page in client.scandir("") for r in page]

    rows = sync(get_loop(), listed)

    assert sorted((r.path, r.version) for r in rows if not r.is_deleted) == sorted(
        (d["name"], d["generation"]) for d in items
    )
    assert sorted((r.path, r.version) for r in rows if r.is_deleted) == sorted(deletes)
