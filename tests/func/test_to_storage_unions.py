"""User-scenario tests for ``to_storage()`` over unions and optional files."""

import os

import pytest

import datachain as dc
from datachain import C, DataModel
from datachain.lib.file import (
    AudioFragment,
    File,
    FileError,
    ImageFile,
    VideoFile,
    VideoFragment,
)
from datachain.lib.utils import DataChainParamsError


class NamedError(DataModel):
    path: str


class NumberedError(DataModel):
    path: int


class MediaItem(DataModel):
    media: ImageFile | VideoFile


@pytest.mark.parametrize(
    ("signal", "expected_suggestions"),
    [
        ("frag", ("frag.video",)),
        ("frags", ("frags.AudioFragment.audio", "frags.VideoFragment.video")),
        ("media_item", ("media_item.media",)),
        ("outer_media", ("outer_media.MediaItem.media",)),
    ],
    ids=["frag", "frags", "media_item", "outer_media"],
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
    }
    values = [fragment, fragment, MediaItem(media=file), MediaItem(media=file)]
    chain = dc.read_values(
        **{k: [v] for k, v in zip(output, values, strict=True)},
        output=output,
        session=test_session,
    )
    with pytest.raises(DataChainParamsError) as exc:
        chain.to_storage(tmp_path / "out", signal=signal)
    msg = str(exc.value)
    assert signal in msg and "not a file" in msg
    for suggestion in expected_suggestions:
        assert suggestion in msg


def test_to_storage_rejects_non_file_union_without_suggestions(test_session, tmp_path):
    chain = dc.read_values(mixed=[1], output={"mixed": int | str}, session=test_session)
    with pytest.raises(DataChainParamsError) as exc:
        chain.to_storage(tmp_path / "out", signal="mixed")
    msg = str(exc.value)
    assert "mixed" in msg and "not a file" in msg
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
    ("signal", "second", "exported"),
    [
        ("value", "b.bin", {"a.bin": b"image", "b.bin": b"video"}),
        ("value.ImageFile", "a.bin", {"a.bin": b"image"}),
    ],
    ids=["both_arms", "image_arm_only"],
)
def test_to_storage_exports_union_arms_with_filename_placement(
    test_session, tmp_path, signal, second, exported
):
    for path, data in (("left/a.bin", b"image"), (f"right/{second}", b"video")):
        (tmp_path / path).parent.mkdir()
        (tmp_path / path).write_bytes(data)
    chain = dc.read_values(
        value=[
            ImageFile(source=tmp_path.as_uri(), path="left/a.bin"),
            VideoFile(source=tmp_path.as_uri(), path=f"right/{second}"),
        ],
        output={"value": ImageFile | VideoFile},
        session=test_session,
    )
    output = tmp_path / "out"
    chain.to_storage(output, signal=signal, placement="filename")
    assert {p.name: p.read_bytes() for p in output.iterdir()} == exported


def test_to_storage_union_duplicate_filename_raises(test_session, tmp_path):
    for path, data in (("left/a.bin", b"image"), ("right/a.bin", b"video")):
        (tmp_path / path).parent.mkdir()
        (tmp_path / path).write_bytes(data)
    chain = dc.read_values(
        value=[
            ImageFile(source=tmp_path.as_uri(), path="left/a.bin"),
            VideoFile(source=tmp_path.as_uri(), path="right/a.bin"),
        ],
        output={"value": ImageFile | VideoFile},
        session=test_session,
    )
    with pytest.raises(ValueError, match="Files with the same name found"):
        chain.to_storage(tmp_path / "out", signal="value", placement="filename")


def test_to_storage_file_union_with_no_file_rows_is_noop(test_session, tmp_path):
    (tmp_path / "b.mp4").write_bytes(b"vid")
    vid = VideoFile(source=tmp_path.as_uri(), path="b.mp4")

    no_file_arm = dc.read_values(
        v=[VideoFragment(video=vid, start=0, end=1)],
        output={"v": ImageFile | VideoFragment},
        session=test_session,
    )
    out_mixed = tmp_path / "mixed_no_files"
    no_file_arm.to_storage(out_mixed, signal="v")
    assert not out_mixed.exists()

    class DocFile(File):
        thumbnail: ImageFile

    no_files = dc.read_values(v=[1], output={"v": DocFile | int}, session=test_session)
    out_doc = tmp_path / "doc_empty"
    no_files.to_storage(out_doc, signal="v")
    assert not out_doc.exists()


@pytest.fixture
def media_files(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"img")
    (tmp_path / "b.mp4").write_bytes(b"vid")
    return (
        ImageFile(source=tmp_path.as_uri(), path="a.bin"),
        VideoFile(source=tmp_path.as_uri(), path="b.mp4"),
    )


def test_to_storage_accepts_column_ref_for_plain_file(
    test_session, tmp_path, media_files
):
    img, _ = media_files
    dc.read_values(file=[img], session=test_session).to_storage(
        tmp_path / "col_ref", signal=C("file"), placement="filename"
    )
    assert [p.name for p in (tmp_path / "col_ref").iterdir()] == ["a.bin"]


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


@pytest.mark.parametrize("signal", ["v.video", "frag.video"])
def test_to_storage_exports_nested_file_from_union_and_optional_model(
    test_session, tmp_path, media_files, signal
):
    img, vid = media_files
    mixed = dc.read_values(
        v=[img, VideoFragment(video=vid, start=0, end=1)],
        frag=[VideoFragment(video=vid, start=0, end=1), None],
        output={"v": ImageFile | VideoFragment, "frag": VideoFragment | None},
        session=test_session,
    )
    out_dir = tmp_path / f"out_{signal.replace('.', '_')}"
    mixed.to_storage(out_dir, signal=signal, placement="filename")
    assert [p.name for p in out_dir.iterdir()] == ["b.mp4"]


def test_to_storage_absent_union_arm_is_noop(test_session, tmp_path, media_files):
    img, _ = media_files
    dc.read_values(
        media=[img], output={"media": ImageFile | VideoFile}, session=test_session
    ).to_storage(
        tmp_path / "absent_arm", signal="media.VideoFile", placement="filename"
    )
    assert not (tmp_path / "absent_arm").exists()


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


def test_to_storage_multi_file_arm_union_skips_non_file_rows(
    test_session, tmp_path, media_files
):
    img, vid = media_files
    chain = dc.read_values(
        value=[img, 1, 2, vid, None],
        output={"value": ImageFile | VideoFile | int | None},
        session=test_session,
    )
    out = tmp_path / "out"
    chain.to_storage(out, signal="value", placement="filename")
    assert {p.name: p.read_bytes() for p in out.iterdir()} == {
        "a.bin": b"img",
        "b.mp4": b"vid",
    }


def test_to_storage_accepts_double_underscore_column_ref_for_union_file_arm(
    test_session, tmp_path
):
    (tmp_path / "a.txt").write_text("ok")
    f = File(source=tmp_path.as_uri(), path="a.txt")
    chain = dc.read_values(v=[f, 1], output={"v": File | int}, session=test_session)
    out = tmp_path / "double_underscore_out"
    chain.to_storage(out, signal=dc.C("v__File"), placement="filename")
    assert {p.name: p.read_text() for p in out.iterdir()} == {"a.txt": "ok"}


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


@pytest.mark.parametrize("placement", ["filepath", "fullpath"])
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
    else:
        f1 = ImageFile(source=d1.as_uri(), path="dup.bin", version="v1", etag="e1")
        f2 = VideoFile(source=d1.as_uri(), path="dup.bin", version="v2", etag="e2")

    chain = dc.read_values(
        value=[f1, f2],
        output={"value": ImageFile | VideoFile},
        session=test_session,
    )
    out = tmp_path / f"out_{placement}"
    with pytest.raises(ValueError, match="same destination path"):
        chain.to_storage(out, signal="value", placement=placement)
    assert not out.exists()


def test_to_storage_etag_placement_rejects_colliding_empty_etags(
    test_session, tmp_path
):
    (tmp_path / "a.txt").write_text("first")
    (tmp_path / "b.txt").write_text("second")
    f1 = ImageFile(source=tmp_path.as_uri(), path="a.txt", etag="")
    f2 = VideoFile(source=tmp_path.as_uri(), path="b.txt", etag="")
    chain = dc.read_values(
        value=[f1, f2],
        output={"value": ImageFile | VideoFile},
        session=test_session,
    )
    out = tmp_path / "out_etag"
    with pytest.raises(ValueError, match=r"same destination path|etag"):
        chain.to_storage(out, signal="value", placement="etag")
    assert not out.exists()


def test_to_storage_etag_placement_dotfile_parity(test_session, tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for name, body in [
        (".env", "env"),
        (".ini", "ini"),
        ("README", "readme"),
        ("config.env", "cfg"),
    ]:
        p = src / name
        p.write_text(body)
        os.utime(p, (1700000000, 1700000000))

    by_name = {
        f.name: f
        for (f,) in dc.read_storage(str(src), session=test_session).to_list("file")
    }

    # Distinct destinations (<etag> vs <etag>.env) must both export.
    ok_out = tmp_path / "ok_out"
    dc.read_values(
        file=[by_name[".env"], by_name["config.env"]], session=test_session
    ).to_storage(ok_out, placement="etag")
    assert len(list(ok_out.iterdir())) == 2

    # Same destination (<etag>) must fail preflight for (.env, .ini) and (.env, README).
    for pair_name, other in [("two_dotfiles", ".ini"), ("dotfile_noext", "README")]:
        bad_out = tmp_path / f"bad_{pair_name}"
        with pytest.raises(ValueError, match="same destination path"):
            dc.read_values(
                file=[by_name[".env"], by_name[other]], session=test_session
            ).to_storage(bad_out, placement="etag")
        assert not bad_out.exists()


def test_to_storage_mixed_union_exports_only_file_rows_and_handles_zero_files(
    test_session, tmp_path
):
    src = tmp_path / "src"
    src.mkdir()
    p = src / "only.txt"
    p.write_text("hello")
    file_obj = dc.read_storage(str(src), session=test_session).to_values("file")[0]

    empty_out = tmp_path / "empty_out"
    dc.read_values(
        value=["x" * 1000, "y" * 1000],
        extra=["big" * 500, "big" * 500],
        output={"value": File | str, "extra": str},
        session=test_session,
    ).to_storage(empty_out, signal="value")
    assert not empty_out.exists()

    mixed_out = tmp_path / "mixed_out"
    dc.read_values(
        value=[file_obj, "x" * 1000, "y" * 1000],
        extra=["ignored", "ignored", "ignored"],
        output={"value": File | str, "extra": str},
        session=test_session,
    ).to_storage(mixed_out, signal="value")
    exported = list(mixed_out.rglob("only.txt"))
    assert len(exported) == 1
    assert exported[0].read_text() == "hello"


def test_to_storage_union_rejects_corrupt_type_tag(test_session, tmp_path):
    opt_chain = dc.read_records(
        [{"v___type_tag": "bogus", "v__int": 1}],
        schema={"v": File | int | None},
        session=test_session,
    )
    with pytest.raises(DataChainParamsError, match="not one of the declared Union"):
        opt_chain.to_storage(tmp_path / "opt_corrupt", signal="v")

    empty_tag_chain = dc.read_records(
        [{"v___type_tag": "", "v__int": 1}],
        schema={"v": File | int},
        session=test_session,
    )
    with pytest.raises(DataChainParamsError, match="not one of the declared Union"):
        empty_tag_chain.to_storage(tmp_path / "empty_corrupt", signal="v")

    null_tag_chain = dc.read_records(
        [
            {"v___type_tag": None, "v__File__path": "stale.txt", "v__int": 1},
            {"v___type_tag": None, "v__File__path": "stale.txt", "v__int": 2},
        ],
        schema={"v": File | int},
        session=test_session,
    )
    null_out = tmp_path / "null_tag_out"
    null_tag_chain.to_storage(null_out, signal="v")
    assert not null_out.exists()
