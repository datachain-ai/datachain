import locale
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import sqlalchemy as sa
from filelock import FileLock, Timeout
from sqlalchemy.engine import make_url

from datachain import utils
from datachain.fs.utils import is_subpath, path_to_fsspec_uri
from datachain.testing import drop_all_tables
from datachain.utils import (
    _cpu_quotas,
    batched,
    checkpoints_enabled,
    datachain_paths_join,
    determine_processes,
    determine_workers,
    interprocess_file_lock,
    nested_dict_path_set,
    read_source,
    retry_with_backoff,
    row_batcher,
    row_to_nested_dict,
    sizeof_fmt,
    sql_escape_like,
    suffix_to_number,
    usable_cpu_count,
    uses_glob,
)

DATACHAIN_TEST_PATHS = ["/file1", "file2", "/dir/file3", "dir/file4"]
DATACHAIN_EX_ROOT = ["/file1", "/file2", "/dir/file3", "/dir/file4"]
DATACHAIN_EX_SUBDIR = [
    "subdir/file1",
    "subdir/file2",
    "subdir/dir/file3",
    "subdir/dir/file4",
]
DATACHAIN_EX_DOUBLE_SUBDIR = [
    "subdir/double/file1",
    "subdir/double/file2",
    "subdir/double/dir/file3",
    "subdir/double/dir/file4",
]


@pytest.mark.parametrize(
    "src,paths,expected",
    (
        ("", DATACHAIN_TEST_PATHS, DATACHAIN_EX_ROOT),
        ("/", DATACHAIN_TEST_PATHS, DATACHAIN_EX_ROOT),
        ("/*", DATACHAIN_TEST_PATHS, DATACHAIN_EX_ROOT),
        ("/file*", DATACHAIN_TEST_PATHS, DATACHAIN_EX_ROOT),
        ("subdir", DATACHAIN_TEST_PATHS, DATACHAIN_EX_SUBDIR),
        ("subdir/", DATACHAIN_TEST_PATHS, DATACHAIN_EX_SUBDIR),
        ("subdir/*", DATACHAIN_TEST_PATHS, DATACHAIN_EX_SUBDIR),
        ("subdir/file*", DATACHAIN_TEST_PATHS, DATACHAIN_EX_SUBDIR),
        ("subdir/double", DATACHAIN_TEST_PATHS, DATACHAIN_EX_DOUBLE_SUBDIR),
        ("subdir/double/", DATACHAIN_TEST_PATHS, DATACHAIN_EX_DOUBLE_SUBDIR),
        ("subdir/double/*", DATACHAIN_TEST_PATHS, DATACHAIN_EX_DOUBLE_SUBDIR),
        ("subdir/double/file*", DATACHAIN_TEST_PATHS, DATACHAIN_EX_DOUBLE_SUBDIR),
    ),
)
def test_datachain_paths_join(src, paths, expected):
    assert list(datachain_paths_join(src, paths)) == expected


@pytest.mark.parametrize(
    "num,suffix,si,expected",
    (
        (1, "", False, "   1"),
        (536, "", False, " 536"),
        (1000, "", False, "1000"),
        (1000, "", True, "1.0K"),
        (1000, " tests", False, "1000 tests"),
        (1000, " tests", True, "1.0K tests"),
        (100000, "", False, "97.7K"),
        (100000, "", True, "100.0K"),
        (1000000, "", True, "1.0M"),
        (1000000000, "", True, "1.0G"),
        (1000000000000, "", True, "1.0T"),
        (1000000000000000, "", True, "1.0P"),
        (1000000000000000000, "", True, "1.0E"),
        (1000000000000000000000, "", True, "1.0Z"),
        (1000000000000000000000000, "", True, "1.0Y"),
        (1000000000000000000000000000, "", True, "1.0R"),
        (1000000000000000000000000000000, "", True, "1.0Q"),
    ),
)
def test_sizeof_fmt(num, suffix, si, expected):
    assert sizeof_fmt(num, suffix, si) == expected


@pytest.mark.parametrize(
    "text,expected",
    (
        ("1", 1),
        ("50", 50),
        ("1K", 1024),
        ("1k", 1024),
        ("2M", 1024 * 1024 * 2),
    ),
)
def test_suffix_to_number(text, expected):
    assert suffix_to_number(text) == expected


@pytest.mark.parametrize(
    "text",
    (
        "",
        "Bogus",
        "50H",
    ),
)
def test_suffix_to_number_invalid(text):
    with pytest.raises(ValueError):
        suffix_to_number(text)


@pytest.mark.parametrize(
    "text,expected",
    (
        ("test like", "test like"),
        ("Can%t \\escape_this", "Can\\%t \\\\escape\\_this"),
    ),
)
def test_sql_escape_like(text, expected):
    assert sql_escape_like(text) == expected


def test_retry_with_backoff():
    called = 0
    retries = 2

    @retry_with_backoff(retries=retries, backoff_sec=0.05)
    def func_with_exception():
        nonlocal called
        called += 1
        raise RuntimeError("Error")

    with pytest.raises(RuntimeError):
        func_with_exception()
    assert called == retries + 1

    called = 0  # resetting called

    @retry_with_backoff(retries=retries, backoff_sec=0.05)
    def func_ok():
        nonlocal called
        called += 1

    func_ok()
    assert called == 1


@pytest.mark.parametrize(
    "workers,rows_total,settings,expected",
    (
        (False, None, None, False),
        (False, None, "-1", False),
        (False, None, "0", False),
        (False, None, "5", 5),
        (-1, None, "5", False),
        (0, None, "5", False),
        (10, None, "5", 10),
        (True, None, None, True),
        (True, None, "5", True),
        (10, 0, None, False),
        (10, 1, None, False),
        (10, 2, None, 10),
        (True, 0, None, False),
        (True, 1, None, False),
        (True, 2, None, True),
    ),
)
def test_determine_workers(workers, rows_total, settings, expected, monkeypatch):
    if settings is not None:
        monkeypatch.setenv("DATACHAIN_DISTRIBUTED", "some_defined_value")
        monkeypatch.setenv("DATACHAIN_SETTINGS_WORKERS", settings)
    assert determine_workers(workers, rows_total=rows_total) == expected


@pytest.mark.parametrize(
    "parallel,rows_total,settings,expected",
    (
        (None, None, None, False),
        (None, None, "-1", True),
        (None, None, "0", False),
        (None, None, "5", 5),
        (-1, None, "5", True),
        (0, None, "5", False),
        (10, None, "5", 10),
        (True, None, None, True),
        (True, None, "5", True),
        (10, 0, None, False),
        (10, 1, None, False),
        (10, 2, None, 10),
        (True, 0, None, False),
        (True, 1, None, False),
        (True, 2, None, True),
    ),
)
def test_determine_processes(parallel, rows_total, settings, expected, monkeypatch):
    if settings is not None:
        monkeypatch.setenv("DATACHAIN_SETTINGS_PARALLEL", settings)
    assert determine_processes(parallel, rows_total=rows_total) == expected


@pytest.mark.parametrize(
    "path,expected",
    (
        ("/dogs", False),
        ("/dogs/", False),
        ("/dogs/*", True),
        ("/home/user/bucket/animals/", False),
        ("/home/user/bucket/animals/*", True),
        ("", False),
        ("*", True),
    ),
)
def test_uses_glob(path, expected):
    assert uses_glob(path) is expected


@pytest.mark.parametrize(
    "data,path,value,expected",
    (
        ({}, ["test"], True, {"test": True}),
        ({"extra": False}, ["test"], True, {"extra": False, "test": True}),
        (
            {"extra": False},
            ["test", "nested"],
            True,
            {"extra": False, "test": {"nested": True}},
        ),
        (
            {"extra": False},
            ["test", "nested", "deep"],
            True,
            {"extra": False, "test": {"nested": {"deep": True}}},
        ),
        (
            {"extra": False, "test": {"test2": 5, "nested": {}}},
            ["test", "nested", "deep"],
            True,
            {"extra": False, "test": {"test2": 5, "nested": {"deep": True}}},
        ),
    ),
)
def test_nested_dict_path_set(data, path, value, expected):
    assert nested_dict_path_set(data, path, value) == expected


@pytest.mark.parametrize(
    "headers,row,expected",
    (
        ([["a"], ["b"]], (3, 7), {"a": 3, "b": 7}),
        ([["a"], ["b", "c"]], (3, 7), {"a": 3, "b": {"c": 7}}),
        (
            [["a", "b"], ["a", "c"], ["d"], ["a", "e", "f"]],
            (1, 5, "test", 11),
            {"a": {"b": 1, "c": 5, "e": {"f": 11}}, "d": "test"},
        ),
    ),
)
def test_row_to_nested_dict(headers, row, expected):
    assert row_to_nested_dict(headers, row) == expected


def test_batched_basic():
    """Test basic batching functionality."""
    data = list(range(10))
    batches = list(batched(data, 3))
    assert batches == [(0, 1, 2), (3, 4, 5), (6, 7, 8), (9,)]


def test_batched_row_limit():
    """Test dynamic batching with row count limit."""
    data = list(range(15))
    batches = list(batched(data, batch_size=4))
    assert len(batches) == 4  # 15 items / 4 max = 4 batches
    assert batches[0] == (0, 1, 2, 3)
    assert batches[1] == (4, 5, 6, 7)
    assert batches[2] == (8, 9, 10, 11)
    assert batches[3] == (12, 13, 14)


def test_row_batcher():
    rows = [(0, "a"), (1, "b"), (2, "é"), (3, "x" * 200), (4, "c")]
    assert [len(b) for b in row_batcher(2, None)(rows)] == [2, 2, 1]
    assert [len(b) for b in row_batcher(3, 26)(rows)] == [2, 1, 1, 1]
    with pytest.raises(ValueError, match="chunk_size"):
        row_batcher(0, None)
    with pytest.raises(ValueError, match="max_batch_bytes"):
        row_batcher(2, -1)


def test_interprocess_file_lock_writes_pid_and_releases(tmp_path):
    lock_path = tmp_path / "pull.lock"
    pid_path = Path(f"{lock_path.as_posix()}.pid")

    with interprocess_file_lock(lock_path.as_posix()):
        pid_in_lock = int(pid_path.read_text(encoding="utf-8").strip())
        assert pid_in_lock == os.getpid()

    # After release, a new acquire should succeed.
    with interprocess_file_lock(lock_path.as_posix(), timeout=0):
        pass


def test_interprocess_file_lock_cleans_up_pid_file(tmp_path):
    lock_path = tmp_path / "pull.lock"
    pid_path = Path(f"{lock_path.as_posix()}.pid")

    with interprocess_file_lock(lock_path.as_posix()):
        assert lock_path.exists()
        assert pid_path.exists()

    assert not pid_path.exists()


def test_interprocess_file_lock_timeout_without_wait_message(tmp_path):
    lock_path = tmp_path / "pull.lock"

    with interprocess_file_lock(lock_path.as_posix()):
        with pytest.raises(Timeout):
            with interprocess_file_lock(lock_path.as_posix(), timeout=0):
                pass


def test_interprocess_file_lock_prints_pid_when_blocked(tmp_path, capsys):
    lock_path = tmp_path / "pull.lock"
    pid_path = Path(f"{lock_path.as_posix()}.pid")
    wait_message = "Another pull is already in progress."

    with interprocess_file_lock(lock_path.as_posix()):
        with pytest.raises(Timeout):
            with interprocess_file_lock(
                lock_path.as_posix(),
                wait_message=wait_message,
                timeout=0,
            ):
                pass

    captured = capsys.readouterr().out
    assert wait_message in captured
    assert f"pid={os.getpid()}" in captured
    assert f"delete: {lock_path.as_posix()} (and {pid_path.as_posix()})" in captured
    assert f"ps -p {os.getpid()}" in captured


def test_interprocess_file_lock_wait_hint_without_pid(tmp_path, capsys):
    lock_path = tmp_path / "pull.lock"
    pid_path = Path(f"{lock_path.as_posix()}.pid")
    wait_message = "Another pull is already in progress."

    # Acquire the raw file lock without writing a PID sidecar.
    raw_lock = FileLock(lock_path.as_posix())
    raw_lock.acquire()
    try:
        with pytest.raises(Timeout):
            with interprocess_file_lock(
                lock_path.as_posix(),
                wait_message=wait_message,
                timeout=0,
            ):
                pass
    finally:
        raw_lock.release()

    captured = capsys.readouterr().out
    assert wait_message in captured
    assert "ps -p" not in captured
    assert f"delete: {lock_path.as_posix()} (and {pid_path.as_posix()})" in captured


def test_interprocess_file_lock_timeout_preserves_other_pid(tmp_path):
    lock_path = tmp_path / "pull.lock"
    pid_path = Path(f"{lock_path.as_posix()}.pid")

    # Simulate another process holding the lock with its own PID file.
    raw_lock = FileLock(lock_path.as_posix())
    raw_lock.acquire()
    holder_pid = "99999"
    pid_path.write_text(holder_pid)
    try:
        with pytest.raises(Timeout):
            with interprocess_file_lock(lock_path.as_posix(), timeout=0):
                pass

        # The holder's PID file must still exist and be untouched.
        assert pid_path.exists()
        assert pid_path.read_text() == holder_pid
    finally:
        raw_lock.release()


def test_interprocess_file_lock_no_dir_in_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bare = "bare_test.lock"
    with interprocess_file_lock(bare, timeout=0):
        assert (tmp_path / bare).exists()


def test_checkpoints_enabled_default():
    assert checkpoints_enabled() is True


def test_checkpoints_enabled_ephemeral():
    assert checkpoints_enabled(ephemeral=True) is False


def test_is_subpath_rejects_equal(tmp_path):
    output = (tmp_path / "out").as_posix()
    assert not is_subpath(output, output)


def test_is_subpath_rejects_outside(tmp_path):
    output = (tmp_path / "out").as_posix()
    dst = (tmp_path / "escape.txt").as_posix()
    assert not is_subpath(output, dst)


def test_is_subpath_rejects_prefix_overlap(tmp_path):
    output = (tmp_path / "out").as_posix()
    dst = (tmp_path / "out2" / "file.txt").as_posix()
    assert not is_subpath(output, dst)


def test_is_subpath_accepts_contained(tmp_path):
    output = (tmp_path / "out").as_posix()
    dst = (tmp_path / "out" / "sub" / "file.txt").as_posix()
    assert is_subpath(output, dst)


def test_is_subpath_asserts_parent_absolute():
    with pytest.raises(ValueError, match="parent must be absolute"):
        is_subpath("relative/dir", os.path.abspath("child"))


def test_is_subpath_asserts_child_absolute():
    with pytest.raises(ValueError, match="child must be absolute"):
        is_subpath(os.path.abspath("parent"), "relative/child")


@pytest.mark.skipif(os.name == "nt", reason="case-sensitive filesystem")
def test_is_subpath_case_sensitive_on_unix(tmp_path):
    parent = (tmp_path / "Out").as_posix()
    child = (tmp_path / "out" / "file.txt").as_posix()
    assert not is_subpath(parent, child)


@pytest.mark.skipif(os.name != "nt", reason="Windows-only case folding")
def test_is_subpath_case_insensitive_on_windows(tmp_path):
    parent = (tmp_path / "Out").as_posix()
    child = (tmp_path / "out" / "file.txt").as_posix()
    assert is_subpath(parent, child)


@pytest.mark.skipif(os.name != "nt", reason="Windows-only separator normalization")
def test_is_subpath_win_backslash_parent():
    assert is_subpath("C:\\Users\\out", "C:\\Users\\out\\file.txt")


@pytest.mark.skipif(os.name != "nt", reason="Windows-only separator normalization")
def test_is_subpath_win_forward_slash_parent():
    assert is_subpath("C:/Users/out", "C:/Users/out/file.txt")


@pytest.mark.skipif(os.name != "nt", reason="Windows-only separator normalization")
def test_is_subpath_win_mixed_separators():
    # normcase normalizes both to backslash, so mixed forms must match
    assert is_subpath("C:\\Users\\out", "C:/Users/out/file.txt")
    assert is_subpath("C:/Users/out", "C:\\Users\\out\\file.txt")


@pytest.mark.skipif(os.name != "nt", reason="Windows-only separator normalization")
def test_is_subpath_win_mixed_rejects_outside():
    assert not is_subpath("C:\\Users\\out", "C:/Users/out2/file.txt")
    assert not is_subpath("C:/Users/out", "C:\\Users\\escape.txt")


@pytest.mark.skipif(os.name != "nt", reason="Windows-only verbatim/drive-root check")
def test_is_subpath_win_verbatim_and_drive_root():
    assert is_subpath("C:\\Users\\out", "\\\\?\\C:\\Users\\out\\file.txt")
    assert is_subpath("\\\\?\\C:\\Users\\out", "C:\\Users\\out\\file.txt")
    assert is_subpath("C:\\", "C:\\file.txt")


def test_is_subpath_posix_root():
    if os.name != "nt":
        assert is_subpath("/", "/var/data/file.txt")
        assert not is_subpath("/", "/")


def test_is_subpath_rejects_dotdot_traversal(tmp_path):
    """Defence in depth: ``..`` in an absolute child must not bypass the check."""
    output = str(tmp_path / "output")
    # Craft a child that starts with the parent prefix but escapes via '..'
    child = str(tmp_path / "output" / ".." / "escaped.txt")
    assert not is_subpath(output, child)


def test_is_subpath_rejects_deep_dotdot_traversal(tmp_path):
    """Multiple ``..`` segments escaping several levels up."""
    output = str(tmp_path / "a" / "b" / "output")
    child = str(tmp_path / "a" / "b" / "output" / ".." / ".." / ".." / "etc" / "passwd")
    assert not is_subpath(output, child)


def test_is_subpath_accepts_dotdot_that_stays_inside(tmp_path):
    """``..`` that resolves back inside the parent should be accepted."""
    output = str(tmp_path / "output")
    # output/sub/../file.txt  →  output/file.txt  (still inside output)
    child = str(tmp_path / "output" / "sub" / ".." / "file.txt")
    assert is_subpath(output, child)


def test_is_subpath_rejects_dotdot_to_parent_itself(tmp_path):
    """``..`` resolving to exactly the parent (not strictly inside) → False."""
    output = str(tmp_path / "output")
    # output/sub/..  →  output  (equal, not strictly inside)
    child = str(tmp_path / "output" / "sub" / "..")
    assert not is_subpath(output, child)


def test_is_subpath_normalises_dot_segments(tmp_path):
    """Single ``.`` segments don't fool the check."""
    output = str(tmp_path / "output")
    child = str(tmp_path / "output" / "." / "file.txt")
    assert is_subpath(output, child)


def test_is_subpath_parent_with_dotdot(tmp_path):
    """``..`` in the parent path is also normalised."""
    parent = str(tmp_path / "a" / ".." / "output")
    child = str(tmp_path / "output" / "file.txt")
    assert is_subpath(parent, child)


def test_path_to_fsspec_uri_does_not_resolve_symlinks(tmp_path):
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    link_dir = tmp_path / "link"
    link_dir.symlink_to(real_dir)

    uri = path_to_fsspec_uri(str(link_dir))
    assert "link" in uri
    assert "real" not in uri


def test_path_to_fsspec_uri_preserves_trailing_slash(tmp_path):
    dir_path = tmp_path / "trail"
    dir_path.mkdir()

    uri = path_to_fsspec_uri(f"{dir_path}{os.sep}")
    base_uri = path_to_fsspec_uri(str(dir_path))

    # Trailing separator in the input should keep a trailing slash in the URI.
    assert uri.endswith("/")
    assert uri[:-1] == base_uri


def test_path_to_fsspec_uri_roundtrips_file_uri(tmp_path):
    """Applying path_to_fsspec_uri to an already-produced file:// URI is idempotent."""
    uri = path_to_fsspec_uri(str(tmp_path))
    assert path_to_fsspec_uri(uri) == uri


def test_path_to_fsspec_uri_keeps_chars_literal(tmp_path):
    base = tmp_path / "dir #% percent"
    base.mkdir(parents=True)

    uri = path_to_fsspec_uri(str(base))
    assert uri.startswith("file://")
    assert " " in uri
    assert "#" in uri
    assert "%" in uri


@pytest.mark.parametrize(
    "path",
    [
        "note:1.txt",
        "rev:abc.txt",
        "sub/12:30.txt",
        "12:30:00.wav",
        "recording_14:05:30.mp3",
        "file-with:colon.bin",
        "a:b/c:d/e.txt",
    ],
    ids=lambda p: p.replace("/", "_"),
)
def test_path_to_fsspec_uri_colon_in_filename_is_local(path):
    """A colon in a filename must NOT be mistaken for a URI scheme."""
    uri = path_to_fsspec_uri(path)
    assert uri.startswith("file:///"), f"expected file:// URI, got {uri!r}"


@pytest.mark.parametrize(
    "uri",
    [
        "s3://bucket/key.txt",
        "gs://bucket/key.txt",
        "az://container/blob.txt",
        "file:///tmp/data",
        "http://example.com/file.csv",
        "https://example.com/file.csv",
    ],
)
def test_path_to_fsspec_uri_passes_through_real_uris(uri):
    """URIs with a ``scheme://`` prefix must pass through unchanged."""
    assert path_to_fsspec_uri(uri) == uri


def test_drop_all_tables_refuses_non_test_database():
    db = SimpleNamespace(
        engine=SimpleNamespace(url=make_url("postgresql://x@localhost/database"))
    )

    with pytest.raises(RuntimeError, match="must contain 'test'"):
        drop_all_tables(db)


def test_drop_all_tables_drops_fk_linked_tables(tmp_path):
    engine = sa.create_engine(f"sqlite:///{tmp_path}/test.db")
    sa.event.listen(
        engine, "connect", lambda conn, _: conn.execute("PRAGMA foreign_keys = ON")
    )
    metadata = sa.MetaData()
    parents = sa.Table(
        "parents", metadata, sa.Column("id", sa.Integer, primary_key=True)
    )
    children = sa.Table(
        "children",
        metadata,
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("parent_id", sa.ForeignKey("parents.id")),
    )
    metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(parents.insert().values(id=1))
        conn.execute(children.insert().values(id=1, parent_id=1))

    drop_all_tables(SimpleNamespace(engine=engine, dialect=engine.dialect))

    assert sa.inspect(engine).get_table_names() == []
    engine.dispose()


@pytest.mark.parametrize(
    "membership,files,expected",
    [
        ("0::/user.slice\n", {"cpu.max": "max 100000"}, []),
        ("0::/user.slice\n", {"cpu.max": "150000 100000"}, [(150000, 100000)]),
        (
            "0::/user.slice\n",
            {"cpu.max": "max 100000", "user.slice/cpu.max": "200000 100000"},
            [(200000, 100000)],
        ),
        *[
            (
                "5:memory:/docker\n4:cpu,cpuacct:/docker\n",
                {
                    f"{mount}/docker/cpu.cfs_quota_us": "100000\n",
                    f"{mount}/docker/cpu.cfs_period_us": "100000\n",
                },
                [(100000, 100000)],
            )
            for mount in ("cpu,cpuacct", "cpu")
        ],
        ("invalid\n0::/\n", {"cpu.max": "800000 100000"}, [(800000, 100000)]),
        ("0::/\n", {"cpu.max": "garbage\n"}, []),
        (None, {}, []),
        (b"0::/\xff\n", {}, []),
    ],
)
def test_cpu_quotas_of_the_cgroup_and_its_parents(
    membership, files, expected, tmp_path
):
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    if membership is not None:
        (tmp_path / "cgroup").write_bytes(
            membership if isinstance(membership, bytes) else membership.encode()
        )
    assert _cpu_quotas(str(tmp_path), str(tmp_path / "cgroup")) == expected


@pytest.mark.parametrize(
    "api,affinity,host,quotas,expected",
    [
        ("process_cpu_count", 24, 32, [], 24),
        ("process_cpu_count", None, 24, [], 24),
        ("process_cpu_count", "unavailable", 24, [], 24),
        ("sched_getaffinity", 3, 32, [(800000, 100000)], 3),
        ("sched_getaffinity", None, 24, [], 24),
        ("sched_getaffinity", None, None, [], 1),
        *[
            ("process_cpu_count", 24, 32, quotas, expected)
            for quotas, expected in [
                ([(800000, 100000)], 8),
                ([(150000, 100000)], 2),
                ([(50000, 100000)], 1),
                ([(800000, 100000), (400000, 100000)], 4),
                ([(4800000, 100000)], 24),
                ([(100000, 0)], 24),
            ]
        ],
    ],
)
def test_usable_cpu_count_is_the_affinity_capped_by_quotas(
    monkeypatch, api, affinity, host, quotas, expected
):
    def read_affinity(*args):
        if affinity == "unavailable":
            raise OSError("affinity unavailable")
        if api == "sched_getaffinity":
            if affinity is None:
                raise OSError("affinity unavailable")
            return set(range(affinity))
        return affinity

    monkeypatch.delattr(os, "process_cpu_count", raising=False)
    monkeypatch.setattr(os, api, read_affinity, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: host)
    monkeypatch.setattr(utils, "_cpu_quotas", lambda: quotas)
    assert usable_cpu_count() == expected


@pytest.mark.parametrize(
    "encoding,source",
    [
        ("utf-8", "print('café 🌍')\n"),
        ("utf-8-sig", "print('café 🌍')\n"),
        ("latin-1", "# coding: latin-1\nprint('café')\n"),
        (
            "cp1251",
            "#!/usr/bin/env python\n# -*- coding: cp1251 -*-\nprint('Привет')\n",
        ),
        ("shift_jis", "# vim: set fileencoding=shift_jis :\r\nprint('日本語')\r\n"),
        ("utf-8", "\n\n# coding: latin-1\nprint('café')\n"),
    ],
)
def test_script_read_and_saved_as_utf8_prints_the_same(tmp_path, encoding, source):
    script = tmp_path / "script.py"
    script.write_bytes(source.encode(encoding))
    saved = tmp_path / "saved.py"
    saved.write_text(read_source(str(script)), encoding="utf-8")

    printed = [
        subprocess.check_output([sys.executable, "-X", "utf8", path])  # noqa: S603
        for path in (script, saved)
    ]
    assert printed[0] == printed[1]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16", "cp1252"])
def test_read_source_without_coding_line_detects_encoding(
    tmp_path, monkeypatch, encoding
):
    monkeypatch.setattr(locale, "getencoding", lambda: "cp1252")
    env_file = tmp_path / ".env"
    env_file.write_bytes("NAME=café\n".encode(encoding))

    assert read_source(str(env_file)) == "NAME=café\n"
