import io
import json
import os
import posixpath
import tarfile
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import Mock

import pytest
from fsspec.implementations.local import LocalFileSystem
from PIL import Image

from datachain.catalog import Catalog
from datachain.fs.utils import path_to_fsspec_uri
from datachain.lib.file import (
    Audio,
    AudioFile,
    File,
    FileError,
    ImageFile,
    TextFile,
    VFileError,
    VideoFile,
)
from datachain.lib.tar import build_tar_member, process_tar
from tests.utils import make_tar


@pytest.fixture
def create_file(catalog: Catalog):
    def _create_file(
        source: str,
        caching_enabled: bool = False,
        *,
        path: str = "dir1/dir2/test.txt",
        etag: str = "ed779276108738fdb2179ccabf9680d9",
    ) -> File:
        file = File(
            path=path,
            source=source,
            etag=etag,
        )
        file._set_stream(catalog, caching_enabled)
        return file

    return _create_file


def test_file_stem():
    s = File(path=".file.jpg.txt")
    assert s.get_file_stem() == ".file.jpg"


def test_file_ext():
    s = File(path=".file.jpg.txt")
    assert s.get_file_ext() == "txt"


def test_file_suffix():
    s = File(path=".file.jpg.txt")
    assert s.get_file_suffix() == ".txt"


def test_cache_get_path(catalog: Catalog):
    stream = File(path="test.txt1", source="s3://mybkt")
    stream._set_stream(catalog)

    data = b"some data is heRe"
    catalog.cache.store_data(stream, data)

    path = stream.get_local_path()
    assert path is not None

    with open(path, mode="rb") as f:
        assert f.read() == data


def test_export_unsupported_placement_raises(create_file, tmp_path):
    file = create_file("s3://mybkt")

    with pytest.raises(ValueError, match="Unsupported file export placement"):
        file.export(tmp_path, placement="wrong")  # type: ignore[arg-type]


def test_save_requires_catalog(create_file, tmp_path):
    file = create_file("s3://mybkt")
    object.__setattr__(file, "_catalog", None)
    with pytest.raises(RuntimeError, match="Cannot save file: catalog is not set"):
        file.save(tmp_path / "out.txt")


def test_export_requires_catalog(create_file, tmp_path):
    file = create_file("s3://mybkt")
    object.__setattr__(file, "_catalog", None)
    with pytest.raises(RuntimeError, match="Cannot export file: catalog is not set"):
        file.export(tmp_path / "output", use_cache=False)


def _output_dot(_tmp_path: Path) -> str:
    return "."


def _output_dotdot(_tmp_path: Path) -> str:
    return ".."


def _output_relative(_tmp_path: Path) -> str:
    return "relout"


def _output_empty(_tmp_path: Path) -> str:
    return ""


def _output_absolute(tmp_path: Path) -> Path:
    return tmp_path / "absolute"


@pytest.mark.parametrize(
    "source,expected_fullpath_prefix",
    [
        ("s3://mybkt", "mybkt"),
        ("gs://mybkt", "mybkt"),
        ("az://container", "container"),
        ("file://bucket", None),
        ("file:///", None),
    ],
)
@pytest.mark.parametrize(
    "output_factory",
    [
        _output_dot,
        _output_empty,
        _output_relative,
        _output_absolute,
        _output_dotdot,
    ],
    ids=["output=.", "output=empty", "output=relative", "output=absolute", "output=.."],
)
def test_export_placements_build_expected_destination_for_each_source(
    create_file,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    expected_fullpath_prefix: str | None,
    output_factory,
):
    file = create_file(source)

    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)

    output = output_factory(tmp_path)

    saved: list[str] = []

    monkeypatch.setattr(
        File,
        "save",
        lambda _self, destination, client_config=None, **kwargs: saved.append(
            destination
        ),
    )

    file.export(output, placement="filename", use_cache=False)
    file.export(output, placement="etag", use_cache=False)
    file.export(output, placement="filepath", use_cache=False)
    file.export(output, placement="fullpath", use_cache=False)

    # export() resolves output to absolute (os.path.abspath) and normalizes
    # backslashes to forward slashes on Windows, so build the expected prefix
    # the same way.
    expected_prefix = os.path.abspath(os.fspath(output)).replace("\\", "/")

    expected_fullpath_suffix = (
        f"{expected_fullpath_prefix}/dir1/dir2/test.txt"
        if expected_fullpath_prefix
        else "dir1/dir2/test.txt"
    )

    assert saved == [
        posixpath.join(expected_prefix, "test.txt"),
        posixpath.join(expected_prefix, "ed779276108738fdb2179ccabf9680d9.txt"),
        posixpath.join(expected_prefix, "dir1/dir2/test.txt"),
        posixpath.join(expected_prefix, expected_fullpath_suffix),
    ]


def test_export_rejects_traversal_path(create_file, tmp_path):
    file = create_file("s3://mybkt", path="../escape.txt", etag="etag")

    output = tmp_path / "output"
    with pytest.raises(FileError, match=r"must not contain"):
        file.export(output, placement="filepath", use_cache=False)


def test_export_rejects_traversal(create_file, tmp_path):
    file = create_file("s3://mybkt", path="..", etag="etag")

    output = tmp_path / "output"
    with pytest.raises(FileError, match=r"must not contain"):
        file.export(output, placement="filename", use_cache=False)


def test_export_rejects_empty_segments(create_file, tmp_path):
    file = create_file("s3://mybkt", path="dir//file.txt", etag="etag")

    output = tmp_path / "output"
    with pytest.raises(FileError, match="must not contain empty segments"):
        file.export(output, placement="filepath", use_cache=False)


@pytest.mark.parametrize(
    "path,parent",
    [("x.txt", "."), ("a/b.txt", "a"), ("d//e.txt", "d/"), ("a/b//c/d.txt", "a/b//c")],
)
def test_parent_keeps_empty_segments(path, parent):
    assert File(source="s3://bkt", path=path).parent == parent


def _uri_via_helper(p: Path) -> str:
    return path_to_fsspec_uri(str(p))


def _uri_no_drive(p: Path) -> str:
    return "file://" + str(p)


def _uri_with_drive(p: Path) -> str:
    drive = p.drive  # "" on Linux/macOS — fall back to no-drive form
    if not drive:
        return "file://" + str(p)
    rest = str(p)[len(drive) :].replace("\\", "/")
    return f"file:///{drive}{rest}"


@pytest.mark.parametrize(
    "make_uri",
    [
        pytest.param(_uri_via_helper, id="via-helper"),
        pytest.param(
            _uri_no_drive,
            id="no-drive",
            marks=pytest.mark.skipif(
                os.name == "nt",
                reason="file:// without drive letter is rejected on Windows",
            ),
        ),
        pytest.param(_uri_with_drive, id="with-drive"),
    ],
)
def test_export_accepts_fsspec_file_uri_as_output(tmp_path, catalog, make_uri):
    src_dir = tmp_path / "src"
    (src_dir / "dir1" / "dir2").mkdir(parents=True)
    (src_dir / "dir1" / "dir2" / "test.txt").write_text("hello")

    file = File(path="dir1/dir2/test.txt", source=path_to_fsspec_uri(str(src_dir)))
    file._set_stream(catalog, False)

    output_path = tmp_path / "out"
    output_uri = make_uri(output_path)
    assert output_uri.startswith("file://")

    file.export(output_uri, placement="filename", use_cache=False)
    file.export(output_uri, placement="filepath", use_cache=False)

    assert (output_path / "test.txt").is_file()
    assert (output_path / "dir1" / "dir2" / "test.txt").is_file()


def test_export_local_output_allows_literal_percent_encoded_traversal(
    tmp_path, catalog
):
    payload = "..%2f..%2fescape.txt"  # literal '%2f' — must not be decoded to '/'
    (tmp_path / payload).write_text("data")

    file = File(path=payload, source=tmp_path.as_uri())
    file._set_stream(catalog, False)

    output = tmp_path / "output"
    file.export(output, placement="filepath", use_cache=False)

    assert (output / payload).is_file()
    assert not (tmp_path / "escape.txt").exists()


@pytest.mark.parametrize(
    "source,path,is_error,expected",
    [
        ("", "", True, r"must not be empty"),
        ("", ".", True, r"must not contain"),
        ("", "..", True, r"must not contain"),
        ("", "/abs/file.txt", True, r"must not be absolute"),
        ("", "file.txt", False, "file.txt"),
        ("", "../escape.txt", True, r"must not contain"),
        ("", "dir/", True, r"must not be a directory"),
        # file:// source with drive letter — valid on both platforms.
        # Path validation fires first regardless of OS.
        ("file:///C:/bucket", "", True, r"must not be empty"),
        ("file:///C:/bucket", ".", True, r"must not contain"),
        ("file:///C:/bucket", "..", True, r"must not contain"),
        ("file:///C:/bucket", "/abs/file.txt", True, r"must not be absolute"),
        ("file:///C:/bucket", "./dir/../file.txt", True, r"must not contain"),
        pytest.param(
            "file:///bucket",
            "file#hash.txt",
            os.name == "nt",
            r"drive letter" if os.name == "nt" else "/bucket/file#hash.txt",
            id="file:///bucket-file#hash.txt",
        ),
        # Windows-style file:// URIs with drive letters (valid on all platforms).
        # On Unix, _strip_protocol keeps the leading '/' before the drive letter.
        pytest.param(
            "file:///C:/data",
            "file.txt",
            False,
            "C:/data/file.txt" if os.name == "nt" else "/C:/data/file.txt",
            id="drive-C-data-file",
        ),
        pytest.param(
            "file:///D:/path/to/dir",
            "sub/out.csv",
            False,
            "D:/path/to/dir/sub/out.csv"
            if os.name == "nt"
            else "/D:/path/to/dir/sub/out.csv",
            id="drive-D-nested",
        ),
        pytest.param(
            "file:///C:/",
            "readme.md",
            False,
            "C:/readme.md" if os.name == "nt" else "/C:/readme.md",
            id="drive-C-root",
        ),
        ("s3://mybkt", "", True, r"path must not be empty"),
        ("s3://mybkt", ".", True, r"must not contain"),
        ("s3://mybkt", "..", True, r"must not contain"),
        ("s3://mybkt", "/abs/file.txt", False, "s3://mybkt//abs/file.txt"),
        ("s3://mybkt", "dir/file#frag.txt", False, "s3://mybkt/dir/file#frag.txt"),
        ("gs://mybkt", "", True, r"path must not be empty"),
        ("gs://mybkt", ".", True, r"must not contain"),
        ("gs://mybkt", "..", True, r"must not contain"),
        ("gs://mybkt", "/abs/file.txt", False, "gs://mybkt//abs/file.txt"),
        ("gs://mybkt", "dir/file#frag.txt", False, "gs://mybkt/dir/file#frag.txt"),
        ("az://container", "", True, r"path must not be empty"),
        ("az://container", ".", True, r"must not contain"),
        ("az://container", "..", True, r"must not contain"),
        ("az://container", "/abs/file.txt", False, "az://container//abs/file.txt"),
        (
            "az://container",
            "dir/file#frag.txt",
            False,
            "az://container/dir/file#frag.txt",
        ),
    ],
)
def test_get_fs_path_contract(
    source: str,
    path: str,
    is_error: bool,
    expected: str,
):
    file = File(path=path, source=source)

    if is_error:
        with pytest.raises(FileError, match=expected):
            file.get_fs_path()
        return

    fs_path = file.get_fs_path()

    assert fs_path.replace("\\", "/") == expected


def test_get_fs_path_cache_hit():
    file = File(source="s3://mybkt", path="dir/file.txt")
    first = file.get_fs_path()
    second = file.get_fs_path()
    assert first == second
    assert file._fs_path_cache == ("s3://mybkt", "dir/file.txt", first)


def test_get_fs_path_cache_invalidated_on_source_change():
    file = File(source="s3://mybkt", path="dir/file.txt")
    first = file.get_fs_path()
    assert first == "s3://mybkt/dir/file.txt"

    object.__setattr__(file, "source", "gs://other")
    second = file.get_fs_path()
    assert second == "gs://other/dir/file.txt"
    assert file._fs_path_cache == ("gs://other", "dir/file.txt", second)


def test_get_fs_path_cache_invalidated_on_path_change():
    file = File(source="s3://mybkt", path="a.txt")
    first = file.get_fs_path()
    assert first == "s3://mybkt/a.txt"

    object.__setattr__(file, "path", "b.txt")
    second = file.get_fs_path()
    assert second == "s3://mybkt/b.txt"
    assert file._fs_path_cache == ("s3://mybkt", "b.txt", second)


def test_read_binary_data(tmp_path, catalog: Catalog):
    file_name = "myfile"
    data = b"some\x00data\x00is\x48\x65\x6c\x57\x6f\x72\x6c\x64\xff\xffheRe"

    file_path = tmp_path / file_name
    with open(file_path, "wb") as fd:
        fd.write(data)

    file = File(path=file_name, source=f"file://{tmp_path}")
    file._set_stream(catalog, False)
    assert file.read() == data


def test_read_binary_data_as_text(tmp_path, catalog: Catalog):
    file_name = "myfile43.txt"
    data = b"some\x00data\x00is\x48\x65\x6c\x57\x6f\x72\x6c\x64\xff\xffheRe"

    file_path = tmp_path / file_name
    with open(file_path, "wb") as fd:
        fd.write(data)

    file = TextFile(path=file_name, source=f"file://{tmp_path}")
    file._set_stream(catalog, False)
    with pytest.raises(UnicodeDecodeError):
        file.read()
    assert file.read(encoding="latin-1") == data.decode("latin-1")


def test_text_file_defaults_to_utf8(tmp_path, test_session, monkeypatch):
    path = tmp_path / "city.txt"
    file = TextFile.at(path, session=test_session)
    monkeypatch.setattr(
        io, "TextIOWrapper", partial(io.TextIOWrapper, encoding="cp1252")
    )

    with file.open("w") as stream:
        stream.write("Zürich")

    assert path.read_bytes() == "Zürich".encode()
    assert file.read() == "Zürich"
    with file.open() as stream:
        assert stream.read() == "Zürich"


def test_read_text_data(tmp_path, catalog: Catalog):
    file_name = "myfile"
    data = "this is a TexT data..."

    file_path = tmp_path / file_name
    with open(file_path, "w") as fd:
        fd.write(data)

    file = TextFile(path=file_name, source=f"file://{tmp_path}")
    file._set_stream(catalog, True)
    assert file.read() == data


def test_read_file_as_text(tmp_path, catalog: Catalog):
    file_name = "myfile"
    data = "this is a TexT data..."

    file_path = tmp_path / file_name
    with open(file_path, "w") as fd:
        fd.write(data)

    file = File(path=file_name, source=f"file://{tmp_path}")
    file._set_stream(catalog, True)
    assert file.as_text_file().read() == data
    assert file.as_text_file().as_text_file().read() == data


def test_save_binary_data(tmp_path, catalog: Catalog):
    file1_name = "myfile1"
    file2_name = "myfile2"
    data = b"some\x00data\x00is\x48\x65\x6c\x57\x6f\x72\x6c\x64\xff\xffheRe"

    with open(tmp_path / file1_name, "wb") as fd:
        fd.write(data)

    file1 = File(path=file1_name, source=f"file://{tmp_path}")
    file1._set_stream(catalog, False)

    result = file1.save(tmp_path / file2_name)

    assert isinstance(result, File)
    assert result.path == file2_name
    assert result.name == file2_name
    assert result.source == path_to_fsspec_uri(str(tmp_path))
    assert result.read() == data


def test_save_accepts_file_fsspec_uri_destination(tmp_path, catalog: Catalog):
    data = b"uri destination test"
    (tmp_path / "src.bin").write_bytes(data)
    dest = tmp_path / "dest.bin"
    file = File(path="src.bin", source=f"file://{tmp_path}")
    file._set_stream(catalog, False)

    result = file.save(path_to_fsspec_uri(str(dest)))

    assert isinstance(result, File)
    assert result.path == "dest.bin"
    assert result.name == "dest.bin"
    assert result.source == path_to_fsspec_uri(str(tmp_path))
    assert result.read() == data


def test_save_rfc_encoded_uri_writes_to_literal_path(tmp_path, catalog: Catalog):
    # Path.as_uri() encodes the space as %20; fsspec doesn't decode it,
    # so save() writes to the literal "dir%20name" dir, not "dir name".
    space_dir = tmp_path / "dir name"
    space_dir.mkdir()
    (tmp_path / "src.bin").write_bytes(b"data")
    file = File(path="src.bin", source=f"file://{tmp_path}")
    file._set_stream(catalog, False)
    file.save((space_dir / "out.bin").as_uri())
    assert not (space_dir / "out.bin").exists()
    assert (tmp_path / "dir%20name" / "out.bin").exists()


def test_save_text_data(tmp_path, catalog: Catalog):
    file1_name = "myfile1.txt"
    file2_name = "myfile2.txt"
    data = "some text"

    with open(tmp_path / file1_name, "w") as fd:
        fd.write(data)

    file1 = TextFile(path=file1_name, source=f"file://{tmp_path}")
    file1._set_stream(catalog, False)

    result = file1.save(tmp_path / file2_name)

    assert isinstance(result, TextFile)
    assert result.path == file2_name
    assert result.name == file2_name
    assert result.source == path_to_fsspec_uri(str(tmp_path))
    assert result.read_text() == data


def test_save_image_data(tmp_path, catalog: Catalog):
    from tests.utils import images_equal

    file1_name = "myfile1.jpg"
    file2_name = "myfile2.jpg"

    image = Image.new(mode="RGB", size=(64, 64))
    image.save(tmp_path / file1_name)

    file1 = ImageFile(path=file1_name, source=f"file://{tmp_path}")
    file1._set_stream(catalog, False)

    result = file1.save(str(tmp_path / file2_name))

    assert isinstance(result, ImageFile)
    assert result.path == file2_name
    assert result.name == file2_name
    assert result.source == path_to_fsspec_uri(str(tmp_path))
    assert images_equal(image, result.read())


def test_save_text_file_returns_textfile(tmp_path, catalog: Catalog):
    src = tmp_path / "src.txt"
    src.write_text("hello text")
    file = TextFile(path="src.txt", source=path_to_fsspec_uri(str(tmp_path)))
    file._set_stream(catalog, False)

    result = file.save(str(tmp_path / "dst.txt"))

    assert isinstance(result, TextFile)
    assert result.path == "dst.txt"
    assert result.name == "dst.txt"
    assert result.source == path_to_fsspec_uri(str(tmp_path))
    assert result.read_text() == "hello text"


def test_save_video_file_returns_videofile(tmp_path, catalog: Catalog):
    data = b"fake video bytes"
    (tmp_path / "src.mp4").write_bytes(data)
    file = VideoFile(path="src.mp4", source=path_to_fsspec_uri(str(tmp_path)))
    file._set_stream(catalog, False)

    result = file.save(str(tmp_path / "dst.mp4"))

    assert isinstance(result, VideoFile)
    assert result.path == "dst.mp4"
    assert result.name == "dst.mp4"
    assert result.source == path_to_fsspec_uri(str(tmp_path))
    assert result.read_bytes() == data


@pytest.mark.parametrize(
    "file_cls",
    [AudioFile, ImageFile, VideoFile],
)
def test_save_catalog_guard(file_cls):
    f = file_cls(source="s3://bucket", path="file.bin")
    assert f._catalog is None
    with pytest.raises(RuntimeError, match="Cannot save file: catalog is not set"):
        f.save("/unused/path")


def _save_dest_nested(tmp_path, _mp):
    p = tmp_path / "a" / "b" / "c" / "out.bin"
    return str(p), p


def _save_dest_fsspec_uri(tmp_path, _mp):
    p = tmp_path / "uri_out.bin"
    return path_to_fsspec_uri(str(p)), p


def _save_dest_relative_dotdot(tmp_path, mp):
    subdir = tmp_path / "sub"
    subdir.mkdir()
    mp.chdir(subdir)
    return "../out.bin", tmp_path / "out.bin"


def _save_dest_tilde(tmp_path, mp):
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    mp.setenv("HOME", str(fake_home))
    return "~/out.bin", fake_home / "out.bin"


@pytest.mark.parametrize(
    "make_dest",
    [
        pytest.param(_save_dest_nested, id="nested-abs"),
        pytest.param(_save_dest_fsspec_uri, id="fsspec-uri"),
        pytest.param(_save_dest_relative_dotdot, id="relative-dotdot"),
        pytest.param(
            _save_dest_tilde,
            id="tilde",
            marks=pytest.mark.skipif(
                os.name == "nt", reason="HOME env not used on Windows"
            ),
        ),
    ],
)
def test_save_destination_forms(tmp_path, catalog, monkeypatch, make_dest):
    dest, expected = make_dest(tmp_path, monkeypatch)

    (tmp_path / "src.bin").write_bytes(b"hello")
    file = File(path="src.bin", source=path_to_fsspec_uri(str(tmp_path)))
    file._set_stream(catalog, False)

    result = file.save(dest)

    assert expected.read_bytes() == b"hello"
    assert isinstance(result, File)
    assert result.path == expected.name
    assert result.name == expected.name
    assert result.source == path_to_fsspec_uri(str(expected.parent))
    assert result.read_bytes() == b"hello"


def test_cache_get_path_without_cache():
    stream = File(path="test.txt1", source="s3://mybkt")
    with pytest.raises(RuntimeError):
        stream.get_local_path()


def test_json_from_string():
    d = {"e": 12}

    file = File(path="something", location=d)
    assert file.location == d

    file = File(path="something", location=None)
    assert file.location is None

    file = File(path="something", location="")
    assert file.location is None

    file = File(path="something", location=json.dumps(d))
    assert file.location == d

    with pytest.raises(ValueError):
        File(path="something", location="{not a json}")


def test_file_info_jsons():
    file = File(path="something", location="")
    assert file.location is None

    d = {"e": 12}
    file = File(path="something", location=json.dumps(d))
    assert file.location == d


def test_get_fs(catalog):
    file = File(path="dir/file", source="file:///")
    file._catalog = catalog
    assert isinstance(file.get_fs(), LocalFileSystem)


def test_open_mode(tmp_path, catalog: Catalog):
    file_name = "myfile"
    data = "this is a TexT data..."

    file_path = tmp_path / file_name
    with open(file_path, "w") as fd:
        fd.write(data)

    file = File(path=file_name, source=f"file://{tmp_path}")
    file._set_stream(catalog, True)
    with file.open(mode="r") as stream:
        assert stream.read() == data


def test_read_length(tmp_path, catalog):
    file_name = "myfile"
    data = b"some\x00data\x00is\x48\x65\x6c\x57\x6f\x72\x6c\x64\xff\xffheRe"

    file_path = tmp_path / file_name
    with open(file_path, "wb") as fd:
        fd.write(data)

    file = File(path=file_name, source=f"file://{tmp_path}")
    file._set_stream(catalog, False)
    assert file.read(length=4) == data[:4]


def test_read_bytes(tmp_path, catalog):
    file_name = "myfile"
    data = b"some\x00data\x00is\x48\x65\x6c\x57\x6f\x72\x6c\x64\xff\xffheRe"

    file_path = tmp_path / file_name
    with open(file_path, "wb") as fd:
        fd.write(data)

    file = File(path=file_name, source=f"file://{tmp_path}")
    file._set_stream(catalog, False)
    assert file.read_bytes() == data


def test_read_text(tmp_path, catalog):
    file_name = "myfile"
    data = "this is a TexT data..."

    file_path = tmp_path / file_name
    with open(file_path, "w") as fd:
        fd.write(data)

    file = File(path=file_name, source=f"file://{tmp_path}")
    file._set_stream(catalog, True)
    assert file.read_text() == data


def test_read_text_virtual_tar_file(tmp_path, catalog):
    tar_path = tmp_path / "archive.tar"
    data = "hello from tar"

    with tarfile.open(tar_path, mode="w") as tf:
        info = tarfile.TarInfo("member.txt")
        payload = data.encode("utf-8")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))

    archive = File(path="archive.tar", source=path_to_fsspec_uri(str(tmp_path)))
    archive._set_stream(catalog, False)

    member = next(process_tar(archive))
    member._set_stream(catalog, False)

    with member.open(mode="r", encoding="utf-8") as stream:
        assert stream.read() == data

    assert member.read_text(encoding="utf-8") == data


def test_tar_member_cached_parent_skips_backend(catalog, monkeypatch):
    from datachain.client.s3 import ClientS3

    data = b"cached tar member"
    raw = make_tar({"member.bin": data})
    parent = File(
        source="s3://bucket", path="archive.tar", size=len(raw), etag="cached"
    )
    catalog.cache.store_data(parent, raw)
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        member = build_tar_member(parent, archive.getmember("member.bin"))
    member._set_stream(catalog, caching_enabled=False)

    def no_backend(*args, **kwargs):
        raise AssertionError("cached parent initialized the backend")

    monkeypatch.setattr(ClientS3, "create_fs", no_backend)

    with member.open() as stream:
        assert stream.read() == data


def test_resolve_unsupported_protocol():
    mock_catalog = Mock()
    mock_catalog.get_client.side_effect = NotImplementedError("Unsupported protocol")

    file = File(source="unsupported://example.com", path="test.txt")
    file._catalog = mock_catalog

    with pytest.raises(RuntimeError) as exc_info:
        file.resolve()

    assert (
        str(exc_info.value)
        == "Unsupported protocol for file source: unsupported://example.com"
    )


def test_file_resolve_no_catalog():
    file = File(path="test.txt", source="s3://mybucket")
    with pytest.raises(RuntimeError, match="Cannot resolve file: catalog is not set"):
        file.resolve()


def test_file_resolve_virtual_file_raises():
    location = [
        {
            "vtype": "tar",
            "parent": {"source": "s3://bucket", "path": "archive.tar"},
            "offset": 0,
            "size": 10,
        }
    ]
    file = File(source="s3://bucket", path="entry.txt", location=location)
    file._catalog = Mock()
    with pytest.raises(VFileError, match="Resolving a virtual file is not supported"):
        file.resolve()


@pytest.mark.parametrize("bad_path", ["dir/", "a/../b"])
def test_file_resolve_invalid_path_raises(bad_path, catalog):
    # validate_file_path raises ValueError for bad paths; resolve() must not swallow it.
    file = File(source="file:///tmp", path=bad_path)
    file._set_stream(catalog)
    with pytest.raises(ValueError):
        file.resolve()


def test_file_resolve_sets_catalog(tmp_path, catalog):
    # https://github.com/datachain-ai/datachain/pull/1393
    file_name = "myfile"
    file_path = tmp_path / file_name
    file_path.write_text("this is a TexT data...")

    file = File(path=file_name, source=f"file://{tmp_path}")
    file._set_stream(catalog, True)

    file_path.write_text("new data")
    new_file = file.resolve()

    assert new_file._catalog is catalog
    new_file.ensure_cached()
    assert new_file.read_text() == "new data"


def test_get_local_path(tmp_path, catalog):
    file_name = "myfile"
    data = b"some\x00data\x00is\x48\x65\x6c\x57\x6f\x72\x6c\x64\xff\xffheRe"

    file_path = tmp_path / file_name
    with open(file_path, "wb") as fd:
        fd.write(data)

    file = File(path=file_name, source=f"file://{tmp_path}")
    file._set_stream(catalog)

    assert file.get_local_path() is None
    file.ensure_cached()
    assert file.get_local_path() is not None


@pytest.mark.parametrize("use_cache", (True, False))
def test_export_with_symlink(tmp_path, catalog, use_cache):
    path = tmp_path / "myfile.txt"
    path.write_text("some text")

    file = File(path=path.name, source=tmp_path.as_uri())
    file._set_stream(catalog, use_cache)

    file.export(tmp_path / "dir", link_type="symlink", use_cache=use_cache)
    assert (tmp_path / "dir" / "myfile.txt").is_symlink()

    if use_cache:
        cached_path = file.get_local_path()
        assert cached_path is not None
        dst = Path(cached_path)
    else:
        dst = path

    assert (tmp_path / "dir" / "myfile.txt").resolve() == dst


def test_export_filename_percent_encoded_traversal_writes_outside_output(
    tmp_path, catalog
):
    payload = "..%2fescaped.txt"  # unquote -> ../escaped.txt
    (tmp_path / payload).write_text("poc")

    file = File(path=payload, source=tmp_path.as_uri())
    file._set_stream(catalog, False)

    output = tmp_path / "output"
    file.export(output, placement="filename", use_cache=False)

    # Expected-safe behavior: exported files must stay within the output dir.
    assert not (tmp_path / "escaped.txt").exists()


@pytest.mark.parametrize(
    "path,expected",
    [
        ("", ""),
        (".", "."),
        ("dir/file.txt", "dir/file.txt"),
        ("../dir/file.txt", "../dir/file.txt"),
        ("/dir/file.txt", "/dir/file.txt"),
    ],
)
def test_path_validation(path, expected):
    assert File(path=path, source="file:///").path == expected


def test_file_rebase_method():
    file = File(source="s3://bucket", path="data/audio/file.wav")

    # Basic rebase
    result = file.rebase("s3://bucket/data/audio", "s3://output-bucket/waveforms")
    assert result == "s3://output-bucket/waveforms/file.wav"

    # With suffix and extension
    result = file.rebase(
        "s3://bucket/data/audio",
        "s3://output-bucket/processed",
        suffix="_ch1",
        extension="npy",
    )
    assert result == "s3://output-bucket/processed/file_ch1.npy"


@pytest.mark.parametrize(
    "source,old_base,new_base,expected",
    [
        pytest.param(
            "file:///data/audio",
            "file:///data/audio",
            "/output/processed",
            "/output/processed/folder/file.mp3",
            id="unix",
            marks=pytest.mark.skipif(
                os.name == "nt", reason="No drive letter - rejected on Windows"
            ),
        ),
        pytest.param(
            "file:///C:/data/audio",
            "C:/data/audio",
            "C:/output/processed",
            "C:/output/processed/folder/file.mp3",
            id="windows",
            # old_base uses plain path form because _split_scheme("file:///C:/…")
            # yields "/C:/…" with a leading slash that won't match the native
            # path returned by get_fs_path() on Windows (C:\…).
            marks=pytest.mark.skipif(
                os.name != "nt", reason="Windows drive-letter path"
            ),
        ),
    ],
)
def test_file_rebase_local_path(source, old_base, new_base, expected):
    file = File(source=source, path="folder/file.mp3")
    result = file.rebase(old_base, new_base)
    assert result == expected


def test_audio_get_channel_name():
    # Test known channel configurations
    assert Audio.get_channel_name(1, 0) == "Mono"
    assert Audio.get_channel_name(2, 0) == "Left"
    assert Audio.get_channel_name(2, 1) == "Right"
    assert Audio.get_channel_name(4, 2) == "Y"  # Ambisonics
    assert Audio.get_channel_name(6, 3) == "LFE"  # 5.1 surround
    assert Audio.get_channel_name(8, 7) == "SR"  # 7.1 surround

    # Test fallback for unknown configurations
    assert Audio.get_channel_name(-1, 0) == "Ch1"
    assert Audio.get_channel_name(3, 0) == "Ch1"
    assert Audio.get_channel_name(5, 4) == "Ch5"
    assert Audio.get_channel_name(10, 9) == "Ch10"

    # Test out of range indices
    assert Audio.get_channel_name(2, 5) == "Ch6"
    assert Audio.get_channel_name(1, 1) == "Ch2"


def test_save_write_metadata_ignored_on_local(tmp_path, catalog: Catalog):
    data = b"local ignores object metadata"
    (tmp_path / "src.bin").write_bytes(data)
    file = File(path="src.bin", source=f"file://{tmp_path}")
    file._set_stream(catalog, False)

    result = file.save(
        tmp_path / "dest.bin",
        content_type="application/pdf",
        content_disposition="attachment",
        cache_control="max-age=60",
        content_encoding="gzip",
        metadata={"origin": "test"},
        write_options={"ignored": "value"},
    )

    assert result.read() == data


def test_open_write_metadata_ignored_on_local(tmp_path, catalog: Catalog):
    f = File(path="out.bin", source=f"file://{tmp_path}")
    f._set_stream(catalog, False)
    with f.open("wb", content_type="application/pdf", metadata={"a": "b"}) as h:
        h.write(b"payload")
    assert f.read() == b"payload"


@pytest.mark.parametrize(
    "mode",
    [
        "w",
        "wt",
        "tw",
        "w+",
        "wt+",
        "w+t",
        "tw+",
        "a",
        "at",
        "ta",
        "a+",
        "at+",
        "a+t",
        "x",
        "xt",
        "tx",
        "x+",
        "xt+",
        "x+t",
    ],
)
def test_open_text_write_modes(tmp_path, test_session, mode):
    path = tmp_path / "text.txt"
    initial = "first\r\n" if "a" in mode else ""
    if "x" not in mode:
        path.write_bytes(initial.encode("utf-16-le"))
    file = File.at(path, session=test_session)
    content = "世界\n"

    with file.open(mode, encoding="utf-16-le", newline="\r\n") as stream:
        assert stream.write(content) == len(content)
        if "+" in mode:
            stream.seek(0)
            assert stream.read() == (initial if "a" in mode else "") + "世界\r\n"

    expected = ((initial if "a" in mode else "") + "世界\r\n").encode("utf-16-le")
    assert path.read_bytes() == expected
    assert file.size == len(expected)
    assert file.read() == expected


@pytest.mark.parametrize("mode", ["r", "rt", "tr"])
def test_open_text_read_modes(tmp_path, test_session, mode):
    path = tmp_path / "text.txt"
    path.write_bytes("世界\r\n".encode("utf-16-le"))
    file = File.at(path, session=test_session)
    with file.open(mode, encoding="utf-16-le", newline=None) as stream:
        assert stream.read() == "世界\n"


@pytest.mark.parametrize("mode", ["wb", "ab", "xb", "w+b", "r+b"])
def test_open_binary_write_modes(tmp_path, test_session, mode):
    path = tmp_path / "binary.bin"
    initial = b"first" if "a" in mode else b""
    if "x" not in mode:
        path.write_bytes(initial)
    file = File.at(path, session=test_session)
    with file.open(mode) as stream:
        assert stream.write(b"payload") == 7
    assert path.read_bytes() == initial + b"payload"
    assert file.size == len(initial) + 7


@pytest.mark.parametrize("mode", ["wtt", "twt", "wbt", "w+btt", "att", "xtt"])
def test_open_invalid_text_write_modes(tmp_path, test_session, mode):
    path = tmp_path / "text.txt"
    file = File.at(path, session=test_session)
    with pytest.raises(ValueError):
        with file.open(mode):
            pass
    assert not path.exists()


@pytest.mark.parametrize("mode", ["w", "wt"])
def test_open_text_write_closes_on_error(tmp_path, test_session, mode):
    path = tmp_path / "text.txt"
    file = File.at(path, session=test_session)
    with pytest.raises(RuntimeError, match="write failed"):
        with file.open(mode, encoding="utf-16-le") as stream:
            stream.write("世界")
            raise RuntimeError("write failed")
    assert path.read_bytes() == "世界".encode("utf-16-le")


def test_open_read_mode_rejects_write_metadata(tmp_path, catalog: Catalog):
    (tmp_path / "src.bin").write_bytes(b"data")
    file = File(path="src.bin", source=f"file://{tmp_path}")
    file._set_stream(catalog, False)

    with pytest.raises(ValueError, match="write metadata"):
        with file.open("rb", content_disposition="attachment"):
            pass

    with pytest.raises(ValueError, match="write metadata"):
        with file.open("r", metadata={"a": "b"}):
            pass


def test_audio_file_save_forwards_write_config(tmp_path, catalog, monkeypatch):
    import datachain.lib.audio as audio_mod

    captured = {}
    monkeypatch.setattr(
        audio_mod,
        "save_audio",
        lambda *a, write_config=None, **k: captured.setdefault("cfg", write_config),
    )
    af = AudioFile(path="a.wav", source=f"file://{tmp_path}")
    af._set_stream(catalog, False)

    af.save(
        str(tmp_path / "out"),
        content_type="audio/wav",
        content_disposition="attachment",
        metadata={"k": "v"},
    )

    cfg = captured["cfg"]
    assert cfg.content_type == "audio/wav"
    assert cfg.content_disposition == "attachment"
    assert cfg.metadata == {"k": "v"}


def test_audio_fragment_save_forwards_write_config(tmp_path, catalog, monkeypatch):
    import datachain.lib.audio as audio_mod
    from datachain.lib.file import AudioFragment

    captured = {}
    monkeypatch.setattr(
        audio_mod,
        "save_audio",
        lambda *a, write_config=None, **k: captured.setdefault("cfg", write_config),
    )
    af = AudioFile(path="a.wav", source=f"file://{tmp_path}")
    af._set_stream(catalog, False)
    frag = AudioFragment(audio=af, start=0.0, end=1.0)

    frag.save(str(tmp_path / "out"), content_encoding="gzip")

    assert captured["cfg"].content_encoding == "gzip"


def test_video_fragment_save_forwards_write_config(tmp_path, catalog, monkeypatch):
    import datachain.lib.video as video_mod
    from datachain.lib.file import VideoFragment

    captured = {}
    monkeypatch.setattr(
        video_mod,
        "save_video_fragment",
        lambda *a, write_config=None, **k: captured.setdefault("cfg", write_config),
    )
    vf = VideoFile(path="v.mp4", source=f"file://{tmp_path}")
    vf._set_stream(catalog, False)
    frag = VideoFragment(video=vf, start=0.0, end=1.0)

    frag.save(str(tmp_path / "out"), cache_control="max-age=60")

    assert captured["cfg"].cache_control == "max-age=60"


def test_video_frame_save_forwards_write_config(tmp_path, catalog, monkeypatch):
    from datachain.client.local import FileClient
    from datachain.lib.file import VideoFrame

    captured = {}

    def fake_upload(self, data, path, *, write_config=None):
        captured["cfg"] = write_config
        f = File(path=path, source=f"file://{tmp_path}")
        f._set_stream(catalog, False)
        return f

    monkeypatch.setattr(FileClient, "upload", fake_upload)
    monkeypatch.setattr(VideoFrame, "read_bytes", lambda self, format: b"framebytes")

    vf = VideoFile(path="v.mp4", source=f"file://{tmp_path}")
    vf._set_stream(catalog, False)
    frame = VideoFrame(video=vf, frame=3, timestamp=0.1)

    frame.save(
        str(tmp_path / "out"),
        format="png",
        content_type="image/png",
        content_disposition="attachment",
        metadata={"k": "v"},
    )

    cfg = captured["cfg"]
    assert cfg.content_type == "image/png"
    assert cfg.content_disposition == "attachment"
    assert cfg.metadata == {"k": "v"}


def test_subclass_private_attributes_keep_their_values():
    from typing import Any

    from pydantic import PrivateAttr

    class CustomFile(File):
        _catalog: Any = PrivateAttr(default=None)
        _caching_enabled: bool = PrivateAttr(default=False)

    catalog = Mock()
    file = CustomFile(path="a")
    file._set_stream(catalog, caching_enabled=True)

    assert file._catalog is catalog
    assert file._caching_enabled


def test_read_of_a_tar_member_resolves_no_client_of_its_own_source(catalog):
    data = b"tar member"
    raw = make_tar({"member.bin": data})
    parent = File(
        source="s3://bucket", path="member-archive.tar", size=len(raw), etag="m1"
    )
    catalog.cache.store_data(parent, raw)
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        member = build_tar_member(parent, archive.getmember("member.bin"))
    member.source = "virtual://mount"
    member._set_stream(catalog, caching_enabled=False)

    assert member.read() == data
    assert member.read_bytes(3) == data[:3]


@pytest.fixture
def checked_bytes(catalog, monkeypatch):
    def checked_bytes(contents, *files):
        read_checked = Mock(return_value=contents)
        for file in files:
            file._set_stream(catalog, False)
            client = type(catalog.get_client(file.source))
            monkeypatch.setattr(client, "read_checked", read_checked)
        return read_checked

    return checked_bytes


@pytest.mark.parametrize(
    "contents,kwargs",
    [
        (b"a\r\nb\rc\n", {}),
        (b"a\r\nb\rc\n", {"newline": ""}),
        (b"a\r\nb\rc\n", {"newline": "\n"}),
        (b"a\r\nb\rc\n", {"newline": "\r\n"}),
        ("żółw\n".encode(), {"encoding": "utf-8"}),
        ("żółw\n".encode("utf-16"), {"encoding": "utf-16"}),
        ("żółw\n".encode("cp1250"), {"encoding": "cp1250"}),
        (b"\xff\xfeab", {"encoding": "utf-8", "errors": "ignore"}),
        (b"\xff\xfeab", {"encoding": "utf-8", "errors": "replace"}),
        (b"\xff\xfeab", {"encoding": "ascii", "errors": "backslashreplace"}),
        (b"\xff\xfeab", {"encoding": "utf-8"}),
        (b"ab", {"line_buffering": True, "write_through": True}),
        (b"ab", {"encoding": "no-such-encoding"}),
        (b"ab", {"newline": "x"}),
        (b"ab", {"encoding": 1}),
    ],
)
@pytest.mark.parametrize("file_type", [File, TextFile])
def test_read_text_of_checked_bytes_is_what_a_text_stream_reads(
    tmp_path, checked_bytes, contents, kwargs, file_type
):
    (tmp_path / "text").write_bytes(contents)
    file = file_type(path="text", source=f"file://{tmp_path}")
    read_checked = checked_bytes(contents, file)

    def outcome(read):
        try:
            return read()
        except (LookupError, TypeError, ValueError) as e:
            return type(e), str(e)

    def stream_read():
        with file.open(mode="r", **kwargs) as stream:
            return stream.read()

    expected = outcome(stream_read)
    options_fail = isinstance(expected, tuple) and expected[0] is not UnicodeDecodeError

    assert outcome(lambda: file.read_text(**kwargs)) == expected
    assert read_checked.call_count == (0 if options_fail else 1)


def test_read_of_a_file_with_its_own_open_is_read_through_it(tmp_path, checked_bytes):
    class View(TextFile):
        @contextmanager
        def open(self, mode="r", **open_kwargs):
            yield io.StringIO("view")

    class Raw(File):
        opened: int = 0

        @contextmanager
        def _open_read(self, *, block_size=None, cache=True):
            self.opened += 1
            yield io.BytesIO(b"view")

    class Text(TextFile):
        opened: int = 0

        @contextmanager
        def _open_read(self, *, block_size=None, client=None):
            self.opened += 1
            yield io.BytesIO(b"view")

    (tmp_path / "text").write_bytes(b"wire")
    view = View(path="text", source=f"file://{tmp_path}")
    raw = Raw(path="text", source=f"file://{tmp_path}")
    text = Text(path="text", source=f"file://{tmp_path}")
    read_checked = checked_bytes(b"wire", view, raw, text)

    assert view.read() == view.read_text() == "view"
    assert raw.read() == b"view"
    assert raw.read_bytes(2) == b"vi"
    assert text.read() == text.read_text() == "view"
    assert (raw.opened, text.opened) == (2, 2)
    assert read_checked.call_count == 0


def test_cached_partial_read_looks_its_cache_path_up_once(catalog, mocker):
    data = b"cached bytes"
    file = File(source="s3://bucket", path="cached.bin", size=len(data), etag="c1")
    catalog.cache.store_data(file, data)
    file._set_stream(catalog, caching_enabled=False)
    get_path = mocker.spy(type(catalog.cache), "get_path")

    assert file.read_bytes(6) == data[:6]
    assert get_path.call_count == 1


def test_unpickle_legacy_file_without_md5():
    import pickle

    for cls in (File, ImageFile):
        obj = cls(
            source="gs://b", path="a.txt", etag="e1", md5="dropme", is_deleted=True
        )
        state = obj.__getstate__()
        state["__dict__"] = {
            k: v for k, v in state["__dict__"].items() if k not in ("md5", "is_deleted")
        }
        restored = cls.__new__(cls)
        restored.__setstate__(state)
        assert restored.md5 == ""
        assert restored.is_deleted is False
        assert (
            restored.get_hash()
            == cls(source="gs://b", path="a.txt", etag="e1").get_hash()
        )
        roundtripped = pickle.loads(pickle.dumps(restored))  # noqa: S301
        assert (roundtripped.md5, roundtripped.is_deleted) == ("", False)

    class CustomAddedFieldsFile(File):
        md5: int = 17  # type: ignore[assignment]
        is_deleted: str = "no"  # type: ignore[assignment]

    custom = CustomAddedFieldsFile(
        source="gs://b", path="a.txt", etag="e1", md5=42, is_deleted="no"
    )
    restored_custom = CustomAddedFieldsFile.__new__(CustomAddedFieldsFile)
    restored_custom.__setstate__(custom.__getstate__())
    assert restored_custom.md5 == 42
    assert restored_custom.is_deleted == "no"


def test_file_subclass_overriding_is_deleted_is_not_treated_as_deleted(
    tmp_path, test_session
):
    from fsspec.asyn import sync

    import datachain as dc
    from datachain import Generator
    from datachain.asyn import get_loop
    from datachain.lib.udf import _row_prefetch_targets

    class Mine(File):
        is_deleted: str = "no"  # type: ignore[assignment]

    (tmp_path / "a.txt").write_bytes(b"hello")
    mine = Mine(source=tmp_path.as_uri(), path="a.txt", size=5, is_deleted="no")
    mine._set_stream(test_session.catalog, caching_enabled=True)

    assert mine._is_deleted_object() is False
    assert mine.read_bytes() == b"hello"
    assert mine.read_text() == "hello"
    with mine.open("rb") as f:
        assert f.read() == b"hello"

    to_fetch, targets = _row_prefetch_targets([mine], None)
    assert len(to_fetch) == 1 and len(targets) == 1

    class DummyGen(Generator):
        def process(self, file: File):
            yield file.path

    assert sync(get_loop(), DummyGen()._prefetch_file, mine) is True

    res = (
        dc.read_values(file=[mine], session=test_session)
        .settings(prefetch=2)
        .map(data=lambda file: file.read_bytes(), output=bytes)
        .to_values("data")
    )
    assert res == [b"hello"]


@pytest.mark.parametrize("file_type", [File, TextFile])
def test_read_text_of_a_file_without_a_catalog_is_the_catalog_error(file_type):
    with pytest.raises(RuntimeError, match="catalog is not set"):
        file_type(path="a").read_text(encoding="no-such-encoding")


def test_file_prefetch_skips_local_when_caching_disabled_and_caches_when_enabled(
    tmp_path, test_session
):
    from fsspec.asyn import sync

    from datachain.asyn import get_loop

    (tmp_path / "data.bin").write_bytes(b"hello")
    file = File(source=tmp_path.as_uri(), path="data.bin", size=5)
    file._set_stream(test_session.catalog, caching_enabled=False)

    assert sync(get_loop(), file._prefetch) is False
    assert file.get_local_path() is None
    assert not test_session.catalog.cache.contains(file)

    file._set_stream(test_session.catalog, caching_enabled=True)
    assert sync(get_loop(), file._prefetch) is True
    assert file.get_local_path() is not None
    assert test_session.catalog.cache.contains(file)


def test_tar_vfile_parent_forwards_stream_settings_and_validates_metadata(
    tmp_path, test_session
):
    from fsspec import Callback

    from datachain.lib.file import TarVFile

    cb = Callback()
    parent_meta = {"source": tmp_path.as_uri(), "path": "archive.tar", "size": 128}
    member = File(
        source=tmp_path.as_uri(),
        path="archive.tar/item.txt",
        size=10,
        location=[{"vtype": "tar", "parent": parent_meta, "offset": 0, "size": 10}],
    )

    for caching_enabled in (False, True):
        member._set_stream(
            test_session.catalog, caching_enabled=caching_enabled, download_cb=cb
        )
        parent = TarVFile.parent(member, member.location)  # type: ignore[arg-type]
        assert parent.source == tmp_path.as_uri()
        assert parent.path == "archive.tar"
        assert parent._catalog is test_session.catalog
        assert parent._caching_enabled is caching_enabled
        assert parent._download_cb is cb

    member._set_stream(test_session.catalog, caching_enabled=False)
    with pytest.raises(VFileError, match="'parent' is not specified"):
        TarVFile.parent(member, [{"vtype": "tar", "parent": "not-a-dict"}])
    with pytest.raises(VFileError, match="invalid 'parent' metadata"):
        TarVFile.parent(member, [{"vtype": "tar", "parent": {"size": "bad-int"}}])
