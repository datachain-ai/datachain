"""User-scenario tests for ``to_storage()`` over unions and optional files."""

import hashlib
import tarfile

import pytest

import datachain as dc
from datachain import (
    AudioFragment,
    C,
    DataModel,
    File,
    FileError,
    ImageFile,
    TextFile,
    VideoFile,
    VideoFragment,
)
from datachain.lib.tar import process_tar
from datachain.lib.utils import DataChainParamsError


class NamedError(DataModel):
    path: str


class NumberedError(DataModel):
    path: int


class MediaItem(DataModel):
    media: ImageFile | VideoFile


class TextOrStrBox(DataModel):
    f: TextFile | str


@pytest.fixture
def media_files(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"img")
    (tmp_path / "b.mp4").write_bytes(b"vid")
    return (
        ImageFile(source=tmp_path.as_uri(), path="a.bin"),
        VideoFile(source=tmp_path.as_uri(), path="b.mp4"),
    )


@pytest.mark.parametrize(
    ("signal", "expected_suggestions"),
    [
        ("frag", ("frag.video",)),
        ("frags", ("frags.AudioFragment.audio", "frags.VideoFragment.video")),
        ("media_item", ("media_item.media",)),
        ("outer_media", ("outer_media.MediaItem.media",)),
        ("mixed", ()),
    ],
    ids=["frag", "frags", "media_item", "outer_media", "non_file_union"],
)
def test_to_storage_rejects_a_signal_without_files(
    test_session, tmp_path, signal, expected_suggestions
):
    file = VideoFile(source=tmp_path.as_uri(), path="v.mp4")
    fragment = VideoFragment(video=file, start=0, end=1)
    output = {
        "frag": VideoFragment,
        "frags": VideoFragment | AudioFragment,
        "media_item": MediaItem,
        "outer_media": MediaItem | int,
        "mixed": int | str,
    }
    values = [fragment, fragment, MediaItem(media=file), MediaItem(media=file), 1]
    chain = dc.read_values(
        **{k: [v] for k, v in zip(output, values, strict=True)},
        output=output,
        session=test_session,
    )
    with pytest.raises(DataChainParamsError) as exc:
        chain.to_storage(tmp_path / "out", signal=signal)
    msg = str(exc.value)
    assert signal in msg and "not a file" in msg
    if expected_suggestions:
        for suggestion in expected_suggestions:
            assert suggestion in msg
    else:
        assert "did you mean" not in msg


@pytest.mark.parametrize(
    ("values", "exported"),
    [
        (["file", "a", None], ["content"]),
        (["a", None], []),
        ([], []),
        ([None], []),
    ],
    ids=["mixed_with_file", "non_file_only", "empty", "all_none"],
)
def test_to_storage_exports_files_and_skips_non_file_union_rows(
    test_session, tmp_path, values, exported
):
    (tmp_path / "a.txt").write_text("content")
    file = File(source=tmp_path.as_uri(), path="a.txt")
    resolved = [file if v == "file" else v for v in values]
    chain = dc.read_values(
        value=resolved, output={"value": File | str | None}, session=test_session
    )
    output = tmp_path / "out"
    chain.to_storage(output, signal="value")
    assert [p.read_text() for p in output.rglob("*.txt")] == exported


@pytest.mark.parametrize("other", [NamedError(path="a.txt"), NumberedError(path=1)])
def test_to_storage_reads_paths_only_from_the_file_types_of_a_union(
    test_session, tmp_path, other
):
    (tmp_path / "a.txt").write_text("content")
    file = File(source=tmp_path.as_uri(), path="a.txt")
    chain = dc.read_values(
        value=[file, other], output={"value": File | type(other)}, session=test_session
    )
    chain.to_storage(tmp_path / "out", signal="value", placement="filename")
    assert [p.read_text() for p in (tmp_path / "out").iterdir()] == ["content"]


@pytest.mark.parametrize(
    ("signal", "second", "extra", "exported"),
    [
        ("value", "b.bin", (), {"a.bin": b"image", "b.bin": b"video"}),
        ("value.ImageFile", "a.bin", (), {"a.bin": b"image"}),
        ("value", "b.bin", (1, None), {"a.bin": b"image", "b.bin": b"video"}),
    ],
    ids=["both_arms", "image_arm_only", "multi_file_with_non_file_and_none"],
)
def test_to_storage_exports_union_arms_with_filename_placement(
    test_session, tmp_path, signal, second, extra, exported
):
    for path, data in (("left/a.bin", b"image"), (f"right/{second}", b"video")):
        (tmp_path / path).parent.mkdir()
        (tmp_path / path).write_bytes(data)
    values: list[object] = [
        ImageFile(source=tmp_path.as_uri(), path="left/a.bin"),
        *extra,
        VideoFile(source=tmp_path.as_uri(), path=f"right/{second}"),
    ]
    out_type = ImageFile | VideoFile | int | None if extra else ImageFile | VideoFile
    chain = dc.read_values(
        value=values, output={"value": out_type}, session=test_session
    )
    output = tmp_path / "out"
    chain.to_storage(output, signal=signal, placement="filename")
    assert {p.name: p.read_bytes() for p in output.iterdir()} == exported


@pytest.mark.parametrize("name", ["a.bin", "A.bin"])
def test_to_storage_union_duplicate_filename_raises(test_session, tmp_path, name):
    for path, data in (("left/a.bin", b"image"), (f"right/{name}", b"video")):
        (tmp_path / path).parent.mkdir()
        (tmp_path / path).write_bytes(data)
    if not (tmp_path / "left" / name).exists():
        pytest.skip("Different filenames on a case-sensitive volume")
    chain = dc.read_values(
        value=[
            ImageFile(source=tmp_path.as_uri(), path="left/a.bin"),
            VideoFile(source=tmp_path.as_uri(), path=f"right/{name}"),
        ],
        output={"value": ImageFile | VideoFile},
        session=test_session,
    )
    with pytest.raises(ValueError, match="Files with the same name found"):
        chain.to_storage(tmp_path / "out", signal="value", placement="filename")
    assert not (tmp_path / "out").exists()


def test_to_storage_zero_active_file_rows_is_noop(test_session, tmp_path, media_files):
    img, vid = media_files

    class DocFile(File):
        thumbnail: ImageFile

    cases = [
        (
            dc.read_values(
                v=[VideoFragment(video=vid, start=0, end=1)],
                output={"v": ImageFile | VideoFragment},
                session=test_session,
            ),
            "v",
        ),
        (
            dc.read_values(v=[1], output={"v": DocFile | int}, session=test_session),
            "v",
        ),
        (
            dc.read_values(
                v=[img], output={"v": ImageFile | VideoFile}, session=test_session
            ),
            "v.VideoFile",
        ),
        (
            dc.read_values(
                v=[42, 99], output={"v": TextOrStrBox | int}, session=test_session
            ),
            "v.TextOrStrBox.f",
        ),
    ]
    for i, (chain, sig) in enumerate(cases):
        out_dir = tmp_path / f"empty_{i}"
        chain.to_storage(out_dir, signal=sig, placement="filename")
        assert not out_dir.exists()


def test_to_storage_exports_saved_optional_and_nested_file_unions(
    test_session, tmp_path, media_files
):
    img, vid = media_files
    chain = dc.read_values(
        outer=[MediaItem(media=img), None, MediaItem(media=vid)],
        media=[img, None, vid],
        output={"outer": MediaItem | None, "media": ImageFile | VideoFile | None},
        session=test_session,
    )
    chain.save("saved_media_union")
    reloaded = dc.read_dataset("saved_media_union", session=test_session)

    for target, signal in [
        ("nested", "outer.media"),
        ("nullable", "media"),
        ("nested_col", C("outer.media")),
    ]:
        out_dir = tmp_path / target
        reloaded.to_storage(out_dir, signal=signal, placement="filename")
        assert {p.name: p.read_bytes() for p in out_dir.iterdir()} == {
            "a.bin": b"img",
            "b.mp4": b"vid",
        }


@pytest.mark.parametrize(
    ("signal", "expected"),
    [
        ("v.video", {"b.mp4"}),
        ("frag.video", {"b.mp4"}),
        (C("plain"), {"a.bin", "b.mp4"}),
    ],
)
def test_to_storage_exports_nested_and_column_ref_files(
    test_session, tmp_path, media_files, signal, expected
):
    img, vid = media_files
    mixed = dc.read_values(
        plain=[img, vid],
        v=[img, VideoFragment(video=vid, start=0, end=1)],
        frag=[VideoFragment(video=vid, start=0, end=1), None],
        output={
            "plain": File,
            "v": ImageFile | VideoFragment,
            "frag": VideoFragment | None,
        },
        session=test_session,
    )
    out_dir = tmp_path / f"out_{str(signal).replace('.', '_')}"
    mixed.to_storage(out_dir, signal=signal, placement="filename")
    assert {p.name for p in out_dir.iterdir()} == expected


def test_to_storage_union_of_file_and_optional_file_exports_present_rows(
    test_session, tmp_path
):
    (tmp_path / "a.txt").write_text("hello")
    plain_file = dc.read_values(
        file=[File(source=tmp_path.as_uri(), path="a.txt")],
        output={"file": File},
        session=test_session,
    )
    none_file = dc.read_values(
        file=[None], output={"file": File | None}, session=test_session
    )
    out = tmp_path / "union_opt"
    plain_file.union(none_file).to_storage(out, placement="filename")
    assert {p.name: p.read_text() for p in out.iterdir()} == {"a.txt": "hello"}


def test_to_storage_union_rejects_deleted_active_file_arm(test_session, tmp_path):
    (tmp_path / "a.bin").write_bytes(b"img")
    deleted_img = ImageFile(source=tmp_path.as_uri(), path="a.bin", is_deleted=True)
    chain = dc.read_values(
        value=[deleted_img, "skip"],
        output={"value": ImageFile | VideoFile | str},
        session=test_session,
    )
    out = tmp_path / "out_deleted"
    with pytest.raises(FileError, match="object was deleted"):
        chain.to_storage(out, signal="value", placement="filename")
    assert not out.exists()


@pytest.mark.parametrize("placement", ["filepath", "fullpath", "etag"])
def test_to_storage_union_rejects_cross_arm_destination_collision(
    test_session, tmp_path, placement
):
    d1, d2 = tmp_path / "s1", tmp_path / "s2"
    d1.mkdir()
    d2.mkdir()
    (d1 / "dup.bin").write_bytes(b"v1")
    (d2 / "dup.bin").write_bytes(b"v2")
    if placement == "filepath":
        f1 = ImageFile(source=d1.as_uri(), path="dup.bin")
        f2 = VideoFile(source=d2.as_uri(), path="dup.bin")
    elif placement == "fullpath":
        f1 = ImageFile(source=d1.as_uri(), path="dup.bin", version="v1", etag="e1")
        f2 = VideoFile(source=d1.as_uri(), path="dup.bin", version="v2", etag="e2")
    else:
        (d1 / "other.bin").write_bytes(b"v2")
        f1 = ImageFile(source=d1.as_uri(), path="dup.bin", etag="")
        f2 = VideoFile(source=d1.as_uri(), path="other.bin", etag="")

    chain = dc.read_values(
        value=[f1, f2],
        output={"value": ImageFile | VideoFile},
        session=test_session,
    )
    out = tmp_path / f"out_{placement}"
    with pytest.raises(ValueError, match=r"same destination path|etag"):
        chain.to_storage(out, signal="value", placement=placement)
    assert not out.exists()


@pytest.mark.parametrize("reverse", [False, True], ids=["fwd", "rev"])
@pytest.mark.parametrize(
    ("placement", "f1_kw", "f2_kw", "expected_msg"),
    [
        (
            "fullpath",
            {"source": "s3://bucket", "path": "a.txt", "etag": "e1"},
            {"source": "gs://bucket", "path": "a.txt", "etag": "e2"},
            "bucket/a.txt",
        ),
        (
            "fullpath",
            {"source": "file:///tmp", "path": "///file.bin", "etag": "e1"},
            {"source": "file:///tmp", "path": "/file.bin", "etag": "e2"},
            "file.bin",
        ),
        (
            "filepath",
            {"source": "s3://b1", "path": "/a.txt", "etag": "e1"},
            {"source": "s3://b2", "path": "a.txt", "etag": "e2"},
            "a.txt",
        ),
        (
            "filepath",
            {"source": "file:///tmp", "path": "//file.bin", "etag": "e1"},
            {"source": "file:///tmp", "path": "file.bin", "etag": "e2"},
            "file.bin",
        ),
        (
            "etag",
            {"source": "s3://b1", "path": "f.txt", "etag": "abc"},
            {"source": "s3://b1", "path": "README", "etag": "abc.txt"},
            "abc.txt",
        ),
        (
            "etag",
            {"source": "s3://b1", "path": "dir/f.txt/", "etag": "abc"},
            {"source": "s3://b1", "path": "README", "etag": "abc.txt"},
            "abc.txt",
        ),
        (
            "etag",
            {"source": "s3://b1", "path": "a/.", "etag": "abc", "md5": "m1"},
            {"source": "s3://b1", "path": "README", "etag": "abc", "md5": "m2"},
            "abc",
        ),
        (
            "filename",
            {"source": "s3://b1", "path": "folder/file.txt/", "etag": "e1"},
            {"source": "s3://b1", "path": "file.txt", "etag": "e2"},
            "Files with the same name found",
        ),
    ],
    ids=[
        "fullpath_cross_scheme",
        "fullpath_multi_leading_slash",
        "filepath_leading_slash",
        "filepath_double_leading_slash",
        "etag_ext_boundary",
        "etag_trailing_slash",
        "etag_dot_segment",
        "filename_trailing_slash",
    ],
)
def test_to_storage_rejects_canonical_destination_collisions(
    test_session, tmp_path, placement, f1_kw, f2_kw, expected_msg, reverse
):
    files = (
        [File(**f2_kw), File(**f1_kw)] if reverse else [File(**f1_kw), File(**f2_kw)]
    )
    chain = dc.read_values(
        file=files,
        output={"file": File},
        session=test_session,
    )
    out = tmp_path / f"out_canon_{placement}_{int(reverse)}"
    with pytest.raises(ValueError, match=expected_msg):
        chain.to_storage(out, placement=placement)
    assert not out.exists()


@pytest.mark.parametrize("reverse", [False, True], ids=["fwd", "rev"])
@pytest.mark.parametrize("placement", ["filepath", "fullpath", "etag"])
def test_to_storage_rejects_cached_files_differing_only_by_inherited_md5(
    test_session, tmp_path, placement, reverse
):
    from datachain.lib.image import ImageFile
    from datachain.lib.video import VideoFile

    f1 = ImageFile(
        source="s3://bucket", path="dir/item.bin", version="v1", etag="same", md5="m1"
    )
    f2 = VideoFile(
        source="s3://bucket", path="dir/item.bin", version="v1", etag="same", md5="m2"
    )

    files = [f2, f1] if reverse else [f1, f2]
    chain = dc.read_values(
        value=files, output={"value": ImageFile | VideoFile}, session=test_session
    )
    out = tmp_path / f"out_md5_{placement}_{int(reverse)}"
    with pytest.raises(ValueError, match="same destination path"):
        chain.to_storage(out, signal="value", placement=placement)
    assert not out.exists()


def test_export_rejects_conflicting_checksums_before_writing(test_session, tmp_path):
    report = tmp_path / "report.txt"
    report.write_text("final")
    file = File(source=tmp_path.as_uri(), path=report.name)
    first = file.model_copy(update={"md5": "a" * 32})
    second = file.model_copy(update={"md5": "b" * 32})
    files = dc.read_values(file=[first, file, second], session=test_session)

    output = tmp_path / "out"
    with pytest.raises(ValueError, match="same destination path"):
        files.to_storage(output, placement="filepath")
    assert not (output / "report.txt").exists()


@pytest.mark.parametrize("placement", ["filepath", "fullpath"])
def test_export_same_file_before_and_after_checksum(test_session, tmp_path, placement):
    source = tmp_path / "documents"
    source.mkdir()
    (source / "sample.txt").write_bytes(b"test")
    (listed,) = dc.read_storage(source, session=test_session).to_values("file")
    checked = listed.model_copy(update={"md5": "098f6bcd4621d373cade4e832627b4f6"})
    files = dc.read_values(file=[listed, checked], session=test_session)

    output = tmp_path / "out"
    files.to_storage(output, placement=placement)
    assert [p.read_bytes() for p in output.rglob("*.txt")] == [b"test"]


def test_export_members_of_repeated_archive(test_session, tmp_path):
    document = tmp_path / "sample.txt"
    document.write_bytes(b"test")
    archive = tmp_path / "bundle.tar"
    with tarfile.open(archive, "w") as tar:
        tar.add(document, arcname=document.name)
    (listed,) = dc.read_storage(archive, session=test_session).to_values("file")
    digest = hashlib.md5(archive.read_bytes(), usedforsecurity=False).hexdigest()
    checked = listed.model_copy(update={"md5": digest})
    archives = dc.read_values(file=[listed, checked], session=test_session)

    output = tmp_path / "out"
    archives.gen(file=process_tar).to_storage(output, placement="filepath")
    assert [p.read_bytes() for p in output.rglob("*.txt")] == [b"test"]


def test_export_new_documents_from_audit(test_session, tmp_path):
    (tmp_path / "new.txt").write_text("new")

    def documents(*names):
        return dc.read_values(
            name=list(names),
            file=[dc.File(source=tmp_path.as_uri(), path=name) for name in names],
            session=test_session,
        )

    old = documents("draft.txt", "copy.txt")
    changes = documents("new.txt").diff(old, on="name", status_col="change")
    output = tmp_path / "published"
    changes.to_storage(output, placement="filename")
    assert [p.name for p in output.iterdir()] == ["new.txt"]


def test_export_unversioned_file_before_and_after_checksum(test_session, tmp_path):
    document = tmp_path / "report.txt"
    document.write_bytes(b"test")
    file = dc.File(source=tmp_path.as_uri(), path=document.name)
    digest = hashlib.md5(document.read_bytes(), usedforsecurity=False).hexdigest()
    checked = file.model_copy(update={"md5": digest})
    files = dc.read_values(file=[file, checked], session=test_session)

    output = tmp_path / "out"
    files.to_storage(output, placement="filepath")
    assert (output / "report.txt").read_bytes() == b"test"


@pytest.mark.parametrize("placement", ["filepath", "fullpath"])
def test_to_storage_rejects_two_etags_of_one_path(test_session, tmp_path, placement):
    files = [File(source="s3://b", path="a.txt", etag=etag) for etag in ("e1", "e2")]
    chain = dc.read_values(file=files, session=test_session)
    with pytest.raises(ValueError, match="same destination path"):
        chain.to_storage(tmp_path / "out", placement=placement)
    assert not (tmp_path / "out").exists()


def test_empty_export_still_requires_tree_files_for_relpath(test_session, tmp_path):
    files = dc.read_values(file=[File(path="photo.jpg")], session=test_session)
    with pytest.raises(ValueError, match="requires TreeFile"):
        files.filter(C.file.size > 0).to_storage(tmp_path / "out", placement="relpath")


def test_export_optional_report_attachments(test_session, tmp_path):
    class Report(DataModel):
        attachment: File | None
        body: bytes

    (tmp_path / "notes.txt").write_text("notes")
    notes = File(source=tmp_path.as_uri(), path="notes.txt")
    reports = dc.read_values(
        report=[
            Report(attachment=notes, body=b"first"),
            Report(attachment=None, body=b"second"),
        ],
        session=test_session,
    )
    reports.save("reports")
    saved = dc.read_dataset("reports", session=test_session)
    for target, chain in [
        ("saved", saved),
        ("filtered", saved.filter(C.report.body != b"")),
    ]:
        out = tmp_path / target
        chain.to_storage(out, signal="report.attachment", placement="filename")
        assert [p.read_text() for p in out.iterdir()] == ["notes"]


def test_export_http_file_before_and_after_checksum(
    test_session, http_server, tmp_path
):
    (tmp_path / "report.txt").write_bytes(b"test")
    (remote,) = dc.read_storage(
        f"{http_server}/report.txt", session=test_session
    ).to_values("file")
    checked = remote.model_copy(update={"md5": "098f6bcd4621d373cade4e832627b4f6"})
    files = dc.read_values(file=[remote, checked], session=test_session)

    output = tmp_path / "out"
    files.to_storage(output, placement="etag")
    assert (output / f"{remote.etag}.txt").read_bytes() == b"test"
