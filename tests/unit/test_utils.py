import os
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
    retry_with_backoff,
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


def test_worker_thread_env_caps_settings_at_the_worker_share(monkeypatch):
    for name in ("DATACHAIN_WORKER_THREADS", *utils._THREAD_ENVS):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "junk")
    monkeypatch.setattr(utils, "usable_cpu_count", lambda: 8)

    env = utils.worker_thread_env(4)

    assert env["DATACHAIN_WORKER_THREADS"] == env["OMP_NUM_THREADS"] == "2"
    assert env["MKL_NUM_THREADS"] == "1"
    assert env["OPENBLAS_NUM_THREADS"] == "2"
    assert utils.worker_thread_env(24)["NUMEXPR_NUM_THREADS"] == "1"


def test_worker_thread_env_of_one_worker_keeps_library_defaults(monkeypatch):
    for name in ("DATACHAIN_WORKER_THREADS", *utils._THREAD_ENVS):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MKL_NUM_THREADS", "16")
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    monkeypatch.setattr(utils, "usable_cpu_count", lambda: 8)

    env = utils.worker_thread_env(1)

    assert env == {"DATACHAIN_WORKER_THREADS": "8", "MKL_NUM_THREADS": "8"}


def test_single_worker_sets_import_time_limits_under_cpu_quota(monkeypatch):
    for name in utils._THREAD_ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    monkeypatch.setattr(utils, "usable_cpu_count", lambda: 2)

    with utils.worker_thread_limits(1):
        assert all(os.environ[name] == "2" for name in utils._THREAD_ENVS)


@pytest.mark.parametrize(
    "workers,omp,limit", [(1, "1,4", 1), (1, None, 8), (2, None, 4)]
)
def test_loaded_pools_follow_native_thread_budget(
    monkeypatch, mocker, workers, omp, limit
):
    for name in utils._THREAD_ENVS:
        monkeypatch.delenv(name, raising=False)
    if omp:
        monkeypatch.setenv("OMP_NUM_THREADS", omp)
    monkeypatch.setenv("DATACHAIN_WORKER_THREADS", "2")
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    monkeypatch.setattr(utils, "usable_cpu_count", lambda: 8)
    controller = mocker.patch("threadpoolctl.ThreadpoolController").return_value
    apis = ("mkl", "openblas", "openmp", "blis")
    controller.info.return_value = [
        {"internal_api": api, "prefix": api, "num_threads": 8} for api in apis
    ]

    with utils.worker_thread_limits(workers):
        assert utils.worker_threads() == 2
        controller.limit.assert_called_once_with(limits=dict.fromkeys(apis, limit))


@pytest.mark.parametrize(
    "value,expected", [(None, None), ("3", 3), ("0", 1), ("x", None)]
)
def test_worker_threads(value, expected, monkeypatch):
    if value is None:
        monkeypatch.delenv("DATACHAIN_WORKER_THREADS", raising=False)
    else:
        monkeypatch.setenv("DATACHAIN_WORKER_THREADS", value)

    assert utils.worker_threads() == expected


@pytest.mark.parametrize("workers", [0, -1])
def test_worker_thread_env_requires_positive_workers(workers):
    from datachain.utils import worker_thread_env

    with pytest.raises(ValueError, match="n_workers must be positive"):
        worker_thread_env(workers)


@pytest.mark.parametrize("fail", [False, True])
def test_worker_thread_limits_restore_environment(monkeypatch, fail):
    monkeypatch.setenv("OMP_NUM_THREADS", "1000")
    monkeypatch.delenv("DATACHAIN_WORKER_THREADS", raising=False)
    monkeypatch.setattr(utils, "usable_cpu_count", lambda: 8)
    before = dict(os.environ)

    def start_worker():
        with utils.worker_thread_limits(4):
            assert os.environ["OMP_NUM_THREADS"] == "2"
            assert utils.worker_threads() == 2
            if fail:
                raise RuntimeError("worker could not start")

    if fail:
        with pytest.raises(RuntimeError, match="could not start"):
            start_worker()
    else:
        start_worker()
    assert dict(os.environ) == before


def test_worker_thread_env_unset_library_limits_follow_openmp(monkeypatch):
    for name in ("DATACHAIN_WORKER_THREADS", *utils._THREAD_ENVS):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setattr(utils, "usable_cpu_count", lambda: 8)

    env = utils.worker_thread_env(2)

    assert all(env[name] == "1" for name in utils._THREAD_ENVS)
    assert env["DATACHAIN_WORKER_THREADS"] == "4"


@pytest.mark.parametrize(
    "value,expected", [("1,1", "1,1"), ("8,2", "4,1"), ("1,8", "1,4"), ("2,8", "2,2")]
)
def test_worker_thread_env_keeps_nested_openmp_limits(monkeypatch, value, expected):
    monkeypatch.setattr(utils, "usable_cpu_count", lambda: 8)
    monkeypatch.setenv("OMP_NUM_THREADS", value)
    assert utils.worker_thread_env(2)["OMP_NUM_THREADS"] == expected


def test_worker_thread_limits_resize_initialized_numpy_pool(monkeypatch):
    import numpy as np
    from threadpoolctl import ThreadpoolController

    np.ones((2, 2)) @ np.ones((2, 2))
    # Accelerate-backed NumPy has no runtime thread control; exercise SciPy BLAS.
    scipy_linalg = pytest.importorskip("scipy.linalg")
    scipy_linalg.blas.dgemm(1, np.ones((2, 2)), np.ones((2, 2)))
    controller = ThreadpoolController()
    if not controller.info():
        pytest.skip("NumPy has no supported native thread pool")
    for name in utils._THREAD_ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(utils, "usable_cpu_count", lambda: 1)
    with controller.limit(limits=2):
        before = controller.info()
        with utils.worker_thread_limits(1):
            assert all(pool["num_threads"] == 1 for pool in controller.info())
        assert controller.info() == before


def test_worker_thread_limits_handle_unknown_and_duplicate_native_pools(monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import Mock

    import threadpoolctl

    controller = Mock()
    controller.info.return_value = [
        {"prefix": "unknown", "internal_api": "openmp", "num_threads": None},
        {"prefix": "libgomp", "internal_api": "openmp", "num_threads": 1},
        {"prefix": "libgomp", "internal_api": "openmp", "num_threads": 8},
        {"prefix": "shared", "internal_api": "openmp", "num_threads": 8},
        {"prefix": "shared", "internal_api": "mkl", "num_threads": 8},
    ]
    controller.limit.return_value = nullcontext()
    monkeypatch.setattr(threadpoolctl, "ThreadpoolController", lambda: controller)
    monkeypatch.setattr(utils, "usable_cpu_count", lambda: 8)
    for name in utils._THREAD_ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MKL_NUM_THREADS", "2")
    with utils.worker_thread_limits(2):
        assert utils.worker_threads() is not None
    controller.limit.assert_called_once_with(limits={"libgomp": 1, "shared": 2})


@pytest.mark.parametrize("name", ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"])
@pytest.mark.parametrize("value", ["0", "-1"])
def test_worker_thread_env_uses_cpu_share_for_nonpositive_native_limits(
    monkeypatch, name, value
):
    for env_name in utils._THREAD_ENVS:
        monkeypatch.delenv(env_name, raising=False)
    monkeypatch.setattr(utils, "usable_cpu_count", lambda: 8)
    monkeypatch.setenv(name, value)
    assert utils.worker_thread_env(2)[name] == "4"


@pytest.mark.parametrize("value", ["4,0", "-1,2", "1,-1"])
def test_worker_thread_env_rejects_nonpositive_nested_openmp_limits(monkeypatch, value):
    monkeypatch.setattr(utils, "usable_cpu_count", lambda: 8)
    monkeypatch.setenv("OMP_NUM_THREADS", value)
    assert utils.worker_thread_env(2)["OMP_NUM_THREADS"] == "4"


@pytest.mark.parametrize("kmp", [None, "FALSE"])
def test_worker_thread_limits_first_import_preserves_openmp_policy(monkeypatch, kmp):
    import subprocess
    import sys

    if kmp is None:
        monkeypatch.delenv("KMP_DUPLICATE_LIB_OK", raising=False)
    else:
        monkeypatch.setenv("KMP_DUPLICATE_LIB_OK", kmp)
    code = """
import os
import sys
from datachain.utils import worker_thread_limits

assert "threadpoolctl" not in sys.modules
before = os.environ.get("KMP_DUPLICATE_LIB_OK")
with worker_thread_limits(1):
    assert os.environ.get("KMP_DUPLICATE_LIB_OK") == before
assert os.environ.get("KMP_DUPLICATE_LIB_OK") == before
"""
    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603
