import asyncio
import os
import signal
import sys
import time
from contextlib import aclosing
from unittest import mock

import pytest
from fsspec.asyn import sync

import datachain as dc
import datachain.lib.listing as listing_lib
from datachain.asyn import get_loop
from datachain.client import Client, listing_worker
from datachain.client.listing_worker import Pool
from datachain.lib.convert.flatten import flatten
from datachain.lib.dc.listings import read_listing_dataset
from datachain.lib.file import File, FileRow
from tests.utils import listing_pages

TREE = {
    "a": "1",
    "big": {f"{i:03}": "x" for i in range(60)},
    "flat": {f"{i * 7919 % 4096:03x}": "x" for i in range(30)},
    "z": "1",
}


@pytest.fixture(autouse=True)
def children_from_the_start(monkeypatch):
    monkeypatch.setattr("datachain.client.ranges.POOL_ROWS", 0)


@pytest.fixture
def client(cloud_server, cloud_server_credentials, mocker):
    uri = cloud_server.src_uri
    client = Client.get_implementation(uri).from_source(
        uri, cache=None, **cloud_server.client_config
    )
    mocker.patch.object(type(client), "LIST_PAGE_SIZE", 4)
    mocker.patch("datachain.client.listing_worker.LIST_PROCESSES", 2)
    return client


@pytest.fixture
def children(client, mocker):
    """Children of the listing; once they are starting, the parent lists no
    further page until one runs, so every listing past two pages moves to them."""
    started: list[Pool] = []
    pool_start, list_page = Pool.start, type(client)._list_page

    def start(self):
        started.append(self)
        pool_start(self)

    async def gated(self, *args, **kwargs):
        deadline = time.monotonic() + 30
        while starting(started) and time.monotonic() < deadline:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        return await list_page(self, *args, **kwargs)

    mocker.patch.object(Pool, "start", start)
    mocker.patch.object(type(client), "_list_page", gated)
    return started


@pytest.fixture
def remote_rows(mocker):
    got: list = []
    list_page = Pool.list_page

    async def recorded(self, *args):
        page = await list_page(self, *args)
        if page and len(page.rows):
            got.append(page.rows)
        return page

    mocker.patch.object(Pool, "list_page", recorded)
    return got


def starting(pools):
    pool = pools[-1] if pools else None
    return pool and not pool.children and any(not t.done() for t in pool.tasks)


async def _items(client, prefix):
    items = []
    async with aclosing(client.scandir(prefix)) as pages:
        async for page in pages:
            items.extend(page)
    return items


def items(client, prefix="", processes=True):
    processes_ = listing_worker.LIST_PROCESSES if processes else 0
    with mock.patch.object(listing_worker, "LIST_PROCESSES", processes_):
        return sync(get_loop(), _items, client, prefix)


def listing(client, prefix="", processes=True):
    return rows(items(client, prefix, processes))


def killing(pools, frames, should_kill):
    """``_receive`` that kills the child whose frame ``should_kill`` picks."""
    receive = listing_worker._receive

    async def received(stream):
        frame = await receive(stream)
        if isinstance(frame, tuple) and frame[1] and should_kill(frame[1][0]):
            procs = [p for pool in pools for p in pool.procs if p.stdout is stream]
            frames.append(frame)
            procs[0].kill()
        return frame

    return received


def rows(items):
    return sorted(tuple(i) if isinstance(i, tuple) else flatten(i) for i in items)


@pytest.mark.parametrize("cloud_type", ["s3", "gs", "azure"], indirect=True)
@pytest.mark.parametrize("tree", [TREE], indirect=True)
@pytest.mark.parametrize("prefix", ["", "big", "flat"])
def test_listing_in_children_is_exact(
    client, tree, prefix, children, remote_rows, mocker
):
    died = []
    run = Pool._run

    async def recorded(self):
        await run(self)  # cancelled when the pool closes
        died.append(self)

    mocker.patch.object(Pool, "_run", recorded)

    listed = items(client, prefix)

    assert remote_rows
    assert not died
    assert rows(listed) == listing(client, prefix, processes=False)


# fake-gcs-server repeats a page forever when one key's versions span pages
@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [True], indirect=True)
@pytest.mark.parametrize("tree", [TREE], indirect=True)
def test_versions_across_pages_are_exact(client, tree, children, remote_rows):
    for i in range(9):
        client.fs.pipe_file(f"{client.uri}/big/030", str(i).encode())

    listed = items(client)

    assert remote_rows
    assert rows(listed) == listing(client, processes=False)
    assert sum(i.path == "big/030" for i in listed) >= 10


# fake-gcs-server repeats a page forever when one key's versions span pages
@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [True], indirect=True)
@pytest.mark.parametrize("tree", [TREE], indirect=True)
def test_a_child_killed_inside_one_keys_versions_loses_none(
    client, tree, children, remote_rows, mocker
):
    for i in range(29):
        client.fs.pipe_file(f"{client.uri}/big/030", str(i).encode())
    killed: list = []

    def inside_the_key(page_rows):
        return any(row[1] == "big/030" for row in page_rows) and len(killed) < 2

    mocker.patch.object(
        listing_worker, "_receive", killing(children, killed, inside_the_key)
    )

    listed = items(client)

    expected = listing(client, processes=False)
    assert killed
    assert rows(listed) == expected
    assert sum(r[1] == "big/030" for r in expected) >= 30


@pytest.mark.parametrize("cloud_type", ["s3", "gs", "azure"], indirect=True)
@pytest.mark.parametrize("tree", [TREE], indirect=True)
@pytest.mark.parametrize("processes", [1, 2])
def test_ranges_of_a_dead_child_move_on(client, tree, processes, children, mocker):
    mocker.patch("datachain.client.listing_worker.LIST_PROCESSES", processes)
    killed: list = []
    mocker.patch.object(
        listing_worker, "_receive", killing(children, killed, lambda _: not killed)
    )

    assert listing(client) == listing(client, processes=False)
    assert killed


@pytest.mark.parametrize("cloud_type", ["s3", "gs", "azure"], indirect=True)
@pytest.mark.parametrize("tree", [TREE], indirect=True)
def test_children_that_never_start_leave_the_listing_exact(client, tree, mocker):
    mocker.patch.object(listing_worker, "_spawn", side_effect=OSError("no process"))

    assert listing(client) == listing(client, processes=False)


@pytest.mark.parametrize("cloud_type", ["s3", "gs", "azure"], indirect=True)
@pytest.mark.parametrize("tree", [TREE], indirect=True)
def test_children_stop_when_listing_is_closed_early(
    client, tree, children, remote_rows, mocker
):
    async def first_child_page():
        async with aclosing(client.scandir("")) as pages:
            async for _ in pages:
                if remote_rows:
                    return

    sync(get_loop(), first_child_page)
    procs = [p for pool in children for p in pool.procs]
    deadline = time.monotonic() + 10
    while any(p.returncode is None for p in procs) and time.monotonic() < deadline:
        time.sleep(0.05)

    assert procs
    assert all(p.returncode is not None for p in procs)


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("tree", [TREE], indirect=True)
def test_config_that_does_not_pickle_lists_in_process(client, tree, remote_rows):
    from aiobotocore.session import AioSession

    client.fs_kwargs = {**client.fs_kwargs, "session": AioSession()}

    assert Pool(client, "", 2).size == 0
    assert items(client)
    assert not remote_rows


@pytest.mark.parametrize("cloud_type", ["s3", "gs", "azure"], indirect=True)
@pytest.mark.parametrize("tree", [TREE], indirect=True)
@pytest.mark.parametrize(
    "file_type, file_cls",
    [
        ("binary", File),
        ("image", dc.ImageFile),
        ("text", dc.TextFile),
        ("video", dc.VideoFile),
        ("audio", dc.AudioFile),
    ],
)
def test_read_storage_rows_from_children(
    client, tree, children, remote_rows, test_session, file_type, file_cls
):
    chain = dc.read_storage(
        f"{client.uri}/",
        type=file_type,
        client_config=client.fs_kwargs,
        session=test_session,
    )

    files = chain.to_values("file")

    assert remote_rows
    assert {type(f) for f in files} == {file_cls}
    assert sorted(flatten(f) for f in files) == listing(client, processes=False)


@pytest.mark.parametrize("cloud_type", ["s3", "gs", "azure"], indirect=True)
@pytest.mark.parametrize("tree", [TREE], indirect=True)
def test_listing_rows_are_normalized_files(client, tree):
    rows = items(client, processes=False)

    assert rows
    assert all(type(r) is FileRow for r in rows)
    assert [flatten(File(**r._asdict())) for r in rows] == [tuple(r) for r in rows]


@pytest.fixture
def requests_in_flight(client, mocker):
    """The most page requests the parent had open at once."""
    peak = [0]
    now = 0
    list_page = type(client)._list_page

    async def counted(self, *args, **kwargs):
        nonlocal now
        now += 1
        peak[0] = max(peak[0], now)
        try:
            return await list_page(self, *args, **kwargs)
        finally:
            now -= 1

    mocker.patch.object(type(client), "_list_page", counted)
    return peak


@pytest.mark.parametrize("cloud_type", ["s3", "gs", "azure"], indirect=True)
@pytest.mark.parametrize("tree", [{f"{i:03}": "x" for i in range(60)}], indirect=True)
def test_parent_lists_with_its_own_budget_when_no_child_runs(
    client, tree, requests_in_flight, mocker, caplog
):
    mocker.patch("datachain.client.ranges.LIST_WORKERS", 3)
    mocker.patch.object(listing_worker, "_spawn", side_effect=OSError("no process"))

    with caplog.at_level("WARNING", logger="datachain"):
        assert len(listing(client)) == len(tree)

    assert requests_in_flight[0] <= 3
    warnings = [
        r for r in caplog.records if r.name == "datachain" and r.levelname == "WARNING"
    ]
    assert [r.getMessage() for r in warnings] == [
        "Listing in one process: no listing process runs"
    ]


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("tree", [TREE], indirect=True)
def test_children_import_datachain_whatever_the_cwd_holds(
    client, tree, children, remote_rows, tmp_path, monkeypatch
):
    (tmp_path / "fsspec.py").write_text("raise ImportError('shadowed')\n")
    monkeypatch.chdir(tmp_path)

    assert listing(client) == listing(client, processes=False)
    assert remote_rows


CREDENTIAL_PROCESS = """
import json, os, pathlib, stat, sys
(pathlib.Path(sys.argv[1]) / f"{os.getpid()}").write_text(
    f"{os.getppid()} {stat.S_ISFIFO(os.fstat(0).st_mode)}"
)
print(json.dumps({"Version": 1, "AccessKeyId": sys.argv[2],
                  "SecretAccessKey": sys.argv[3], "SessionToken": sys.argv[4]}))
"""


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("tree", [TREE], indirect=True)
def test_children_take_credentials_from_a_credential_process(
    client, tree, children, remote_rows, tmp_path, monkeypatch
):
    import os
    import sys

    script, log = tmp_path / "creds.py", tmp_path / "creds"
    log.mkdir()
    script.write_text(CREDENTIAL_PROCESS)
    kwargs = dict(client.fs_kwargs)
    keys = [kwargs.pop(k) for k in ("aws_key", "aws_secret", "aws_token")]
    config = tmp_path / "config"
    config.write_text(
        "[profile listing]\n"
        f"credential_process = {sys.executable} {script} {log} {' '.join(keys)}\n"
    )
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    for name in ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"]:
        monkeypatch.delenv(name, raising=False)
    client.fs_kwargs = {**kwargs, "profile": "listing"}
    client._fs = None

    assert len(listing(client)) == len(listing(client, processes=False))
    assert remote_rows
    calls = [p.read_text().split() for p in log.iterdir()]
    in_children = [fifo for ppid, fifo in calls if int(ppid) != os.getpid()]
    assert in_children
    assert set(in_children) == {"False"}  # the frame pipe is not their stdin


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.skipif(
    sys.platform == "darwin" and sys.version_info >= (3, 14),
    reason="asyncio takes a stopped child for an exited one and blocks reaping it",
)
@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("tree", [TREE], indirect=True)
def test_a_stopped_child_does_not_hang_the_listing(
    client, tree, children, remote_rows, mocker
):
    mocker.patch.object(listing_worker, "REPLY_TIMEOUT", 2)
    stopped: list = []
    list_page = Pool.list_page

    async def stop_one(self, *args):
        if not stopped and self.children:
            stopped.append(proc := next(iter(self.children)))
            os.kill(proc.pid, signal.SIGSTOP)  # alive, but never answers
        return await list_page(self, *args)

    mocker.patch.object(Pool, "list_page", stop_one)

    assert listing(client) == listing(client, processes=False)
    assert stopped
    assert stopped[0].returncode == -9


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [True], indirect=True)
@pytest.mark.parametrize("tree", [TREE], indirect=True)
def test_deletes_across_pages_are_exact(
    client, tree, cloud_prefix, children, remote_rows
):
    key, markers_only = f"{cloud_prefix}/031", f"{cloud_prefix}/0315"
    for i in range(4):
        client.fs.pipe_file(f"{client.uri}/{key}", str(i).encode())
        client.fs.rm_file(f"{client.uri}/{key}")
    client.fs.pipe_file(f"{client.uri}/{markers_only}", b"x")
    for _ in range(6):  # the newest entries fill pages with delete markers only
        sync(
            get_loop(),
            client.fs._call_s3,
            "delete_object",
            Bucket=client.name,
            Key=markers_only,
        )

    listed = items(client)
    deleted = [i for i in listed if i.is_deleted and i.path.startswith(cloud_prefix)]

    assert remote_rows
    assert rows(listed) == listing(client, processes=False)
    assert sum(i.path == key for i in listed) == 8  # 4 versions
    assert sum(i.path == markers_only for i in listed) == 7
    assert sorted(i.path for i in deleted) == [key] * 4 + [markers_only] * 6
    assert {(i.size, i.etag, i.is_latest) for i in deleted} == {(0, "", False)}
    assert len({i.version for i in deleted}) == 10


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [True], indirect=True)
@pytest.mark.parametrize("tree", [TREE], indirect=True)
def test_pages_with_deletes_keep_keys_in_order(client, tree, cloud_prefix):
    a, b = f"{cloud_prefix}/a", f"{cloud_prefix}/b"
    client.fs.pipe_file(f"{client.uri}/{a}", b"1")
    client.fs.rm_file(f"{client.uri}/{a}")
    for i in range(3):
        client.fs.pipe_file(f"{client.uri}/{b}", str(i).encode())

    pages = sync(get_loop(), listing_pages, client, f"{cloud_prefix}/")

    assert all(page.in_order for page in pages)
    assert [[(r.path, r.is_deleted) for r in page.rows] for page in pages] == [
        [(a, False), (a, True), (b, False), (b, False)],
        [(b, False)],
    ]


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
@pytest.mark.parametrize(
    "tree",
    [
        {
            "big-a": TREE["big"],
            "big-b": TREE["big"],
            **{f"tiny-{i}": {"file": "x"} for i in range(15)},
        }
    ],
    indirect=True,
)
@pytest.mark.parametrize("saved", [False, True], ids=["stream", "snapshot"])
def test_skewed_prefixes_share_requests_and_listing_children(
    client,
    tree,
    children,
    remote_rows,
    requests_in_flight,
    test_session,
    monkeypatch,
    saved,
):
    monkeypatch.setattr("datachain.client.ranges.LIST_WORKERS", 3)
    uris = [f"{client.uri}/{prefix}/" for prefix in tree]
    kwargs = {
        "client_config": client.fs_kwargs,
        "session": test_session,
        "versions": False,
    }
    if saved:
        paths = dc.read_storage(uris, **kwargs).to_values("file.path")
    else:
        paths = [row.path for row in dc.list_storage(uris, **kwargs)]

    assert sorted(paths) == sorted(
        f"{prefix}/{key}" for prefix, files in tree.items() for key in files
    )
    assert 1 < requests_in_flight[0] <= 3
    assert len(set(children)) == 1
    assert remote_rows


@pytest.mark.parametrize("cloud_type", ["s3"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
@pytest.mark.parametrize(
    "tree", [dict.fromkeys(("a", "b", "c"), TREE["big"])], indirect=True
)
def test_small_prefixes_share_progress_without_starting_children(client, tree, mocker):
    mocker.patch("datachain.client.ranges.POOL_ROWS", 64)
    start = mocker.patch.object(Pool, "start")
    bar = mocker.patch("datachain.client.ranges.tqdm")

    uris = [f"{client.uri}/{prefix}/" for prefix in tree]
    rows = dc.list_storage(uris, client_config=client.fs_kwargs, versions=False)

    assert sorted(row.path for row in rows) == sorted(
        f"{prefix}/{key}" for prefix, files in tree.items() for key in files
    )
    start.assert_not_called()
    bar.assert_called_once()
    bar.return_value.close.assert_called_once()


@pytest.mark.parametrize("cloud_type", ["s3", "gs"], indirect=True)
@pytest.mark.parametrize("version_aware", [False], indirect=True)
@pytest.mark.parametrize(
    "tree",
    [
        {
            folder: {
                f"{i:02}.{ext}": "x" * (1 + i % 2)
                for i in range(24)
                for ext in ("json", "txt")
            }
            for folder in ("a", "b")
        }
    ],
    indirect=True,
)
def test_filtered_listings_of_one_bucket_share_children_and_store_their_own_rows(
    client, tree, children, test_session, mocker
):
    writers = mocker.spy(listing_lib, "_listing_writer")
    list_page, asked = Pool.list_page, []

    async def recorded(self, prefix, *args, **scan):
        page = await list_page(self, prefix, *args, **scan)
        if page is not None:
            asked.append((prefix, scan.get("glob"), scan.get("keep")))
        return page

    mocker.patch.object(Pool, "list_page", recorded)
    uris = [f"{client.uri}/a/**/*.json", f"{client.uri}/b/**/*.txt"]
    chain = dc.read_storage(
        uris, client_config=client.fs_kwargs, session=test_session, versions=False
    )

    paths = chain.filter(dc.C("file.size") == 2).to_values("file.path")

    expected = {
        folder: [f"{folder}/{i:02}.{ext}" for i in range(1, 24, 2)]
        for folder, ext in (("a", "json"), ("b", "txt"))
    }
    assert sorted(paths) == expected["a"] + expected["b"]
    assert len(set(children)) == 1
    globs = ("**.json", "**.txt") if client.PREFIX == "gs://" else (None, None)
    assert {(prefix, glob) for prefix, glob, _ in asked} == {
        ("a/", globs[0]),
        ("b/", globs[1]),
    }
    assert len({keep for _, _, keep in asked} - {None}) == 2
    for call in writers.call_args_list:
        uri, name = call.args[:2]
        stored, _ = read_listing_dataset(name, session=test_session)
        folder = uri.rstrip("/").rsplit("/", 1)[-1]
        assert sorted(stored.to_values("file.path")) == expected[folder]
    assert len(writers.call_args_list) == 2
