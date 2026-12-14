import os
import pickle
import re
from datetime import UTC, datetime
from pathlib import Path

import pytest

import datachain as dc
from datachain.client.fsspec import Client
from datachain.client.local import FileClient
from datachain.client.writeconfig import WriteConfig
from datachain.fs.utils import path_to_fsspec_uri
from datachain.lib.file import File, FileChangedError, FileError


@pytest.mark.parametrize("streaming", [True, False])
def test_write_kwargs_ignores_all_fields(streaming):
    # Local files carry no content type or metadata, so every field is dropped
    # (including the write_options escape hatch, which is simply ignored).
    cfg = WriteConfig(
        content_type="application/pdf",
        metadata={"a": "b"},
        write_options={"ACL": "public-read"},
    )
    assert FileClient._write_kwargs(cfg, streaming=streaming) == {}


def test_format_etag_appends_mtime_only_for_local_client():
    mtime = 1234567890.25
    etag = mtime.hex()
    iso = datetime.fromtimestamp(mtime, UTC).isoformat()
    # Local listings store st_mtime.hex(); FileClient explains that value.
    assert FileClient.format_etag(etag) == f"{etag} (mtime {iso})"
    # Other clients leave the stored string alone, matching dc.show().
    assert Client.format_etag(etag) == etag


@pytest.mark.parametrize(
    "etag",
    [
        "d41d8cd98f00b204e9800998ecf8427e",
        '"abc123"',
        "abc",
        "0xzz",
        # HTTP ETags can look hex-prefixed after quote stripping, but are not
        # the canonical float.hex() form emitted for local mtimes.
        "0x123",
        "-0x123",
    ],
)
def test_format_etag_keeps_non_mtime_values(etag):
    assert FileClient.format_etag(etag) == etag
    assert Client.format_etag(etag) == etag


def test_put_in_cache_stale_etag_raises_when_client_ignores_versions(tmp_path, catalog):
    client = FileClient.from_source(str(tmp_path), catalog.cache)
    Path(tmp_path, "file.bin").write_bytes(b"hello")

    file = File(source=client.uri, path="file.bin", version="v1", etag="stale-etag")
    with pytest.raises(FileNotFoundError, match="changed in storage"):
        client.put_in_cache(file)


def test_local_check_unchanged_uses_etag_when_file_carries_user_md5(tmp_path, catalog):
    client = FileClient.from_source(str(tmp_path), catalog.cache)
    fpath = tmp_path / "file.bin"
    fpath.write_bytes(b"hello")
    current_etag = fpath.stat().st_mtime.hex()
    stale_etag = (fpath.stat().st_mtime - 1).hex()

    file = File(
        source=client.uri, path="file.bin", etag=current_etag, md5="user-supplied-md5"
    )
    client.check_unchanged(file)
    file._set_stream(catalog)
    assert file.read_bytes() == b"hello"

    stale = file.model_copy(update={"etag": stale_etag})
    with pytest.raises(FileNotFoundError, match=f"etag was {re.escape(stale_etag)}"):
        client.check_unchanged(stale)


def test_put_in_cache_stale_local_etag_reports_raw_value_and_mtime(tmp_path, catalog):
    client = FileClient.from_source(str(tmp_path), catalog.cache)

    rel_path = "folder/file.bin"
    fpath = Path(tmp_path, rel_path)
    fpath.parent.mkdir(parents=True)
    fpath.write_bytes(b"hello")

    current_etag = fpath.stat().st_mtime.hex()
    stale_etag = (fpath.stat().st_mtime - 1).hex()
    assert stale_etag != current_etag

    file = File(source=client.uri, path=rel_path, etag=stale_etag)
    with pytest.raises(FileChangedError) as excinfo:
        client.put_in_cache(file)

    err = excinfo.value
    assert isinstance(err, FileError)
    assert isinstance(err, FileNotFoundError)
    assert err.source == client.uri
    assert err.path == rel_path
    assert "etag" in err.change

    message = str(err)
    assert rel_path in message
    assert "changed in storage since it was recorded" in message
    assert "update=True" in message
    assert "original dc.read_storage" in message
    # source is the storage root, not necessarily the URI that created the listing
    assert f"read_storage('{client.uri}'" not in message
    # raw etag matches what dc.show() prints; local files also include mtime
    assert stale_etag in message
    assert "mtime " in message


def test_file_changed_error_export_and_pickle():
    assert dc.FileChangedError is FileChangedError
    err = FileChangedError("file:///tmp", "logs/a.jsonl", "etag changed")
    assert isinstance(err, FileError)
    assert isinstance(err, FileNotFoundError)
    assert "update=True" in str(err)
    assert "original dc.read_storage" in str(err)
    restored = pickle.loads(pickle.dumps(err))  # noqa: S301
    assert isinstance(restored, FileChangedError)
    assert restored.source == "file:///tmp"
    assert restored.path == "logs/a.jsonl"
    assert restored.change == "etag changed"
    assert str(restored) == str(err)


def test_split_url_directory_preserves_leaf(tmp_path):
    uri = path_to_fsspec_uri(str(tmp_path))
    bucket, rel = FileClient.split_url(uri)

    assert Path(bucket) == tmp_path.parent
    assert rel == tmp_path.name


def test_split_url_file_in_directory(tmp_path):
    file_path = tmp_path / "sub" / "file.bin"
    file_path.parent.mkdir(parents=True)
    uri = path_to_fsspec_uri(str(file_path))

    bucket, rel = FileClient.split_url(uri)

    # The bucket should be the directory containing the file;
    # rel should be the filename.
    assert Path(bucket) == file_path.parent
    assert rel == "file.bin"


def test_split_url_accepts_plain_directory_path(tmp_path):
    bucket, rel = FileClient.split_url(str(tmp_path))

    assert Path(bucket) == tmp_path.parent
    assert rel == tmp_path.name


def test_split_url_accepts_plain_file_path(tmp_path):
    file_path = tmp_path / "leaf.txt"
    file_path.write_text("data")

    bucket, rel = FileClient.split_url(str(file_path))

    assert Path(bucket) == file_path.parent
    assert rel == "leaf.txt"


@pytest.mark.skipif(os.name == "nt", reason="POSIX root-path behavior")
@pytest.mark.parametrize(
    "url,expected_bucket,expected_rel",
    [
        ("/tmp", "/", "tmp"),  # noqa: S108
        ("file:///tmp", "/", "tmp"),
        ("/tmp.txt", "/", "tmp.txt"),  # noqa: S108
        ("file:///tmp.txt", "/", "tmp.txt"),
        ("/tmp/", "/tmp", ""),  # noqa: S108
        ("file:///tmp/", "/tmp", ""),  # noqa: S108
        ("/", "/", ""),
        ("file:///", "/", ""),
    ],
    ids=[
        "plain-dir",
        "uri-dir",
        "plain-file",
        "uri-file",
        "plain-trailing-slash",
        "uri-trailing-slash",
        "root",
        "root-uri",
    ],
)
def test_split_url_preserves_posix_root(url, expected_bucket, expected_rel):
    bucket, rel = FileClient.split_url(url)

    assert bucket == expected_bucket
    assert rel == expected_rel


def test_split_url_does_not_decode_percent_escapes(tmp_path):
    # If the filename literally contains percent-escapes, split_url must not
    # decode them (e.g. %2f -> '/').
    filename = "file%2fescape%23hash.txt"
    uri = f"file://{tmp_path}/{filename}"
    bucket, rel = FileClient.split_url(uri)

    assert Path(bucket) == tmp_path
    assert rel == filename


@pytest.mark.parametrize(
    "url,expected_unix,expected_nt",
    [
        # Backslash: literal char on Unix, converted to / by fsspec on Windows
        (
            "file:///tmp/data/foo\\bar",
            ("/tmp/data", "foo\\bar"),  # noqa: S108
            ("C:/tmp/data/foo", "bar"),
        ),
        # Colon: preserved literally on both platforms
        (
            "file:///tmp/data/HH:MM:SS.txt",
            ("/tmp/data", "HH:MM:SS.txt"),  # noqa: S108
            ("C:/tmp/data", "HH:MM:SS.txt"),
        ),
        # Both backslash and colon
        (
            "file:///tmp/data/a\\b:c",
            ("/tmp/data", "a\\b:c"),  # noqa: S108
            ("C:/tmp/data/a", "b:c"),
        ),
        # Multiple backslashes become extra path segments on Windows
        (
            "file:///tmp/data/a\\b\\c",
            ("/tmp/data", "a\\b\\c"),  # noqa: S108
            ("C:/tmp/data/a/b", "c"),
        ),
    ],
)
def test_split_url_preserves_backslash_and_colon(url, expected_unix, expected_nt):
    """split_url uses forward-slash splitting only.

    On Unix, backslashes and colons are valid filename characters and are
    preserved literally.  On Windows, fsspec's make_path_posix converts
    backslashes to forward slashes *before* split_url splits, so the result
    has extra path segments instead.
    """
    bucket, rel = FileClient.split_url(url)
    if os.name == "nt":
        assert (bucket, rel) == expected_nt
    else:
        assert (bucket, rel) == expected_unix


@pytest.mark.parametrize(
    "path,expected,raises",
    [
        ("", None, "must not be empty"),
        ("/", None, "must not be a directory"),
        (".", None, "must not contain"),
        ("dir/..", None, "must not contain"),
        ("dir/file.txt", "dir/file.txt", None),
        ("dir//file.txt", None, "must not contain empty segments"),
        ("./dir/file.txt", None, "must not contain"),
        ("dir/./file.txt", None, "must not contain"),
        ("dir/../file.txt", None, "must not contain"),
        ("dir/foo/../file.txt", None, "must not contain"),
        ("./dir/./foo/.././../file.txt", None, "must not contain"),
        ("./dir", None, "must not contain"),
        ("dir/.", None, "must not contain"),
        ("./dir/.", None, "must not contain"),
        ("/dir", None, "must not be absolute"),
        ("/dir/file.txt", None, "must not be absolute"),
        ("/dir/../file.txt", None, "must not contain"),
        ("..", None, "must not contain"),
        ("../file.txt", None, "must not contain"),
        ("dir/../../file.txt", None, "must not contain"),
    ],
)
def test_get_fs_path_validates_local_paths(path, expected, raises):
    source = "file:///C:/tmp" if os.name == "nt" else "file:///tmp"
    file = File(path=path, source=source)
    if raises:
        with pytest.raises(FileError, match=raises):
            file.get_fs_path()
    else:
        assert file.get_fs_path().endswith(expected)


@pytest.mark.skipif(os.name == "nt", reason="Backslash is a separator on Windows")
def test_validate_relpath_unix_backslash_in_filename_accepted():
    FileClient.validate_file_path("dir\\file.txt")


@pytest.mark.skipif(os.name == "nt", reason="Backslash is a separator on Windows")
def test_validate_relpath_unix_trailing_backslash_accepted():
    # Trailing backslash is NOT a directory indicator on Unix — it's part
    # of the filename.
    FileClient.validate_file_path("dir\\")


@pytest.mark.skipif(os.name == "nt", reason="Backslash is a separator on Windows")
def test_validate_relpath_unix_colon_in_filename_accepted():
    # Colons are legal on Unix; "C:foo" is a valid relative filename.
    FileClient.validate_file_path("C:foo.txt")


@pytest.mark.skipif(os.name != "nt", reason="Windows-only separator semantics")
def test_validate_relpath_win_trailing_backslash_rejected():
    with pytest.raises(ValueError, match="must not be a directory"):
        FileClient.validate_file_path("dir\\")


@pytest.mark.skipif(os.name != "nt", reason="Windows-only separator semantics")
def test_validate_relpath_win_absolute_backslash_rejected():
    with pytest.raises(ValueError, match="must not be absolute"):
        FileClient.validate_file_path("\\dir\\file.txt")


@pytest.mark.skipif(os.name != "nt", reason="Windows-only separator semantics")
def test_validate_relpath_win_drive_letter_rejected():
    with pytest.raises(ValueError, match="must not be absolute"):
        FileClient.validate_file_path("C:\\secret\\file.txt")


@pytest.mark.skipif(os.name != "nt", reason="Windows-only separator semantics")
def test_validate_relpath_win_drive_relative_rejected():
    with pytest.raises(ValueError, match="must not be absolute"):
        FileClient.validate_file_path("D:file.txt")


@pytest.mark.skipif(os.name != "nt", reason="Windows-only separator semantics")
def test_validate_relpath_win_dot_segment_via_backslash_rejected():
    with pytest.raises(ValueError, match="must not contain"):
        FileClient.validate_file_path("dir\\..\\file.txt")


@pytest.mark.skipif(os.name != "nt", reason="Windows-only separator semantics")
def test_validate_relpath_win_empty_segment_via_backslash_rejected():
    with pytest.raises(ValueError, match="must not contain empty segments"):
        FileClient.validate_file_path("dir\\\\file.txt")


@pytest.mark.parametrize(
    "source,expected",
    [
        ("file:///C:/data", True),
        ("file:///D:/path/to/dir", True),
        ("file:///c:/lowercase", True),
        ("file:///bucket", False),
        ("file:///data/dir", False),
        ("file:////network/share", False),
        ("file:///123/numeric", False),
    ],
)
def test_has_drive_letter(source, expected):
    assert FileClient._has_drive_letter(source) is expected


def test_get_fs_path_with_drive_letter_uri():
    file = File(source="file:///C:/data", path="sub/file.txt")
    result = file.get_fs_path()

    # get_fs_path returns a bare OS path for local files
    if os.name == "nt":
        assert result == "C:/data/sub/file.txt"
    else:
        assert result == "/C:/data/sub/file.txt"


def test_get_fs_path_drive_letter_root():
    file = File(source="file:///D:/", path="readme.md")
    result = file.get_fs_path()
    if os.name == "nt":
        assert result == "D:/readme.md"
    else:
        assert result == "/D:/readme.md"


def test_get_fs_path_nested_drive_letter():
    file = File(source="file:///C:/Users/me/projects", path="repo/data.csv")
    result = file.get_fs_path()
    if os.name == "nt":
        assert result == "C:/Users/me/projects/repo/data.csv"
    else:
        assert result == "/C:/Users/me/projects/repo/data.csv"


def test_file_at_with_relative_path(tmp_path, monkeypatch, test_session):
    monkeypatch.chdir(tmp_path)

    file = File.at("sub/file.txt", session=test_session)

    expected_source = path_to_fsspec_uri(str(tmp_path / "sub"))
    assert file.path == "file.txt"
    assert file.source == expected_source


def test_file_at_with_absolute_path(tmp_path, test_session):
    abs_path = tmp_path / "deep" / "nested" / "file.txt"

    file = File.at(str(abs_path), session=test_session)

    expected_source = path_to_fsspec_uri(str(abs_path.parent))
    assert file.path == "file.txt"
    assert file.source == expected_source


def test_file_at_with_file_uri(tmp_path, test_session):
    abs_path = tmp_path / "data" / "file.txt"
    file_uri = path_to_fsspec_uri(str(abs_path))

    file = File.at(file_uri, session=test_session)

    expected_source = path_to_fsspec_uri(str(abs_path.parent))
    assert file.path == "file.txt"
    assert file.source == expected_source


def test_file_at_relative_and_absolute_agree(tmp_path, monkeypatch, test_session):
    monkeypatch.chdir(tmp_path)

    from_rel = File.at("dir/file.bin", session=test_session)
    from_abs = File.at(str(tmp_path / "dir" / "file.bin"), session=test_session)
    from_uri = File.at(
        path_to_fsspec_uri(str(tmp_path / "dir" / "file.bin")), session=test_session
    )

    assert from_rel.source == from_abs.source == from_uri.source
    assert from_rel.path == from_abs.path == from_uri.path == "file.bin"


def test_file_at_source_is_file_uri(tmp_path, test_session):
    file = File.at(str(tmp_path / "file.txt"), session=test_session)

    assert file.source.startswith("file:///")


@pytest.mark.skipif(os.name == "nt", reason="POSIX root-path behavior")
def test_file_at_posix_root_file_uses_root_as_source(test_session):
    file = File.at("/tmp.txt", session=test_session)  # noqa: S108

    assert file.source == "file:////"
    assert file.path == "tmp.txt"


@pytest.mark.skipif(os.name == "nt", reason="POSIX root-path behavior")
def test_file_at_posix_root_file_uri_uses_root_as_source(test_session):
    file = File.at("file:///tmp.txt", session=test_session)

    assert file.source == "file:////"
    assert file.path == "tmp.txt"


def test_file_at_path_inside_symlinked_directory(tmp_path, test_session):
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    link_dir = tmp_path / "link"
    link_dir.symlink_to(real_dir)

    file = File.at(str(link_dir / "file.txt"), session=test_session)

    assert "link" in file.source
    assert "real" not in file.source
    assert file.path == "file.txt"


def test_file_at_path_is_symlink_to_file(tmp_path, test_session):
    real_file = tmp_path / "src.txt"
    real_file.write_text("data")
    link_file = tmp_path / "link.txt"
    link_file.symlink_to(real_file)

    file = File.at(str(link_file), session=test_session)

    assert file.path == "link.txt"
    assert "src" not in file.path


def test_storage_uri_preserves_symlink_name(tmp_path):
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    link_dir = tmp_path / "link"
    link_dir.symlink_to(real_dir)

    uri = str(FileClient.storage_uri(str(link_dir)))
    assert "link" in uri
    assert "real" not in uri


def test_split_url_preserves_symlink_name(tmp_path):
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    link_dir = tmp_path / "link"
    link_dir.symlink_to(real_dir)

    _, rel = FileClient.split_url(str(link_dir))
    assert rel == "link"


def test_get_uri_preserves_symlink_root(tmp_path, catalog):
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    link_dir = tmp_path / "link"
    link_dir.symlink_to(real_dir)

    client = FileClient.from_source(str(link_dir), catalog.cache)
    uri = client.get_uri("file.txt")
    assert "link" in uri
    assert "real" not in uri


def test_file_save_destination_preserves_symlink(tmp_path, catalog):
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    link_dir = tmp_path / "link"
    link_dir.symlink_to(real_dir)

    (tmp_path / "src.txt").write_bytes(b"hello")
    file = File(path="src.txt", source=f"file://{tmp_path}")
    file._set_stream(catalog, False)

    file.save(str(link_dir / "out.txt"))

    assert (link_dir / "out.txt").read_bytes() == b"hello"


def test_upload_returned_file_path_is_relative_not_full_uri(tmp_path, catalog):
    client = FileClient.from_source(str(tmp_path), catalog.cache)
    uri = path_to_fsspec_uri(str(tmp_path / "out.txt"))

    result = client.upload(b"hello", uri)

    assert result.path == "out.txt"
    assert result.name == "out.txt"
    assert result.source == path_to_fsspec_uri(str(tmp_path))
    assert not result.path.startswith("file://")


def test_upload_returned_file_path_matches_relative_input(tmp_path, catalog):
    client = FileClient.from_source(str(tmp_path), catalog.cache)

    result = client.upload(b"bytes", "relative.bin")

    assert result.path == "relative.bin"
    assert result.name == "relative.bin"
    assert result.source == path_to_fsspec_uri(str(tmp_path))


def test_upload_accepts_binary_stream(tmp_path, catalog):
    client = FileClient.from_source(str(tmp_path), catalog.cache)

    src = tmp_path / "src.bin"
    src.write_bytes(b"streamed-content")

    with open(src, "rb") as fh:
        result = client.upload(fh, "out.bin")

    assert (tmp_path / "out.bin").read_bytes() == b"streamed-content"
    assert result.path == "out.bin"


@pytest.mark.parametrize(
    "path,match",
    [
        ("../escape.txt", "must not contain"),
        ("", "must not be empty"),
        ("dir/./file.txt", "must not contain"),
    ],
)
def test_upload_rejects_invalid_path(tmp_path, catalog, path, match):
    client = FileClient.from_source(str(tmp_path), catalog.cache)

    with pytest.raises(ValueError, match=match):
        client.upload(b"data", path)
