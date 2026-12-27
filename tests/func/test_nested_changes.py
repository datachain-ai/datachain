"""Tracking additions and removals across datasets with nested values."""

from collections import Counter

import datachain as dc
from datachain import C, DataModel, func


def test_diff_replaces_existing_status_after_comparison(test_session):
    before = dc.read_values(id=[1, 2], status=["done", "open"], session=test_session)
    after = dc.read_values(id=[1, 2], status=["done", "failed"], session=test_session)

    changes = after.diff(before, on="id", status_col="status")
    assert changes.to_list("id", "status") == [(2, "M")]


def test_saved_diff_preserves_missing_measurement(test_session):
    before = dc.read_values(reading=[1.5], session=test_session)
    after = dc.read_values(
        reading=[None, 2.5], output={"reading": float | None}, session=test_session
    )
    changes = after.diff(before, on="reading", status_col="change")
    changes.save("measurements")
    saved = dc.read_dataset("measurements", session=test_session)
    assert Counter(saved.to_list("change", "reading")) == Counter(
        [("A", None), ("A", 2.5), ("D", 1.5)]
    )


def test_subtract_uses_only_shared_metadata_fields(test_session):
    class Photo(DataModel):
        width: int

    class Recording(DataModel):
        duration: float

    photos = dc.read_values(
        id=[1, 2],
        metadata=[None, Photo(width=640)],
        session=test_session,
    )
    processed = dc.read_values(
        id=[1], metadata=[Recording(duration=5.0)], session=test_session
    )
    assert photos.subtract(processed).to_values("id") == [2]


class Image(DataModel):
    path: str | None


class Capture(DataModel):
    image: Image | None
    camera: str


def test_select_images_from_incomplete_captures(test_session):
    photo = Image(path="bird.jpg")
    captures = dc.read_values(
        id=[1, 2, 3],
        capture=[
            Capture(image=photo, camera="A"),
            Capture(image=None, camera="B"),
            None,
        ],
        output={"id": int, "capture": Capture | None},
        session=test_session,
    )
    photos = captures.select("id", image=C.capture.image).save("photos")
    assert photos.order_by("id").to_values("image") == [photo, None, None]


def test_generate_labels_for_new_files(test_session):
    def label(file):
        yield file, "photo"

    photo = dc.File(path="cat.jpg")
    dc.read_values(file=[photo], session=test_session).save("photos")
    photos = dc.read_dataset(
        "photos", delta=True, delta_on="file", session=test_session
    )
    labeled = photos.gen(label, output={"file": dc.File, "label": str}).save("labels")
    assert labeled.to_list("file.path", "label") == [("cat.jpg", "photo")]


def test_refresh_manifest_after_adding_capture_location(test_session):
    class TaggedCapture(Capture):
        location: str = "studio"

    def manifest(capture):
        yield capture.image, capture.camera

    for model, expected in [
        (Capture, [("cat.jpg", "A"), ("dog.jpg", "A")]),
        (TaggedCapture, [("dog.jpg", "B"), ("bird.jpg", "A")]),
        (TaggedCapture, [("dog.jpg", "B"), ("rabbit.jpg", "C")]),
    ]:
        captures = [
            model(image=Image(path=name), camera=camera) for name, camera in expected
        ]
        dc.read_values(
            capture=captures, output={"capture": model | None}, session=test_session
        ).save("captures")
        rows = dc.read_dataset(
            "captures",
            delta=True,
            delta_on="capture.image",
            delta_result_on="image",
            session=test_session,
        )
        rows.gen(manifest, output={"image": Image | None, "camera": str}).save(
            "manifest"
        )
        saved = dc.read_dataset("manifest", session=test_session)
        assert sorted(saved.to_list("image.path", "camera")) == sorted(expected)


class Playlist(DataModel):
    tracks: list[str]


def test_find_playlists_starting_with_song(test_session):
    music = dc.read_values(
        playlist=[Playlist(tracks=["Intro", "Song"]), None],
        session=test_session,
    ).save("music")
    first = music.mutate(playlist__tracks=func.array.slice("playlist.tracks", 0, 1))
    intro = first.filter(func.array.contains("playlist.tracks", "Intro"))
    assert intro.to_values("playlist.tracks") == [["Intro"]]


def test_count_empty_and_missing_playlists(test_session):
    music = dc.read_values(
        playlist=[Playlist(tracks=[]), None, Playlist(tracks=[])],
        session=test_session,
    ).save("music")
    counts = music.group_by(partition_by="playlist.tracks", n=func.count())
    assert sorted(counts.to_values("n")) == [1, 2]


def test_empty_playlist_differs_from_missing_playlist(test_session):
    before = dc.read_values(
        playlist=[None], output={"playlist": Playlist | None}, session=test_session
    )
    after = dc.read_values(
        playlist=[Playlist(tracks=[])],
        output={"playlist": Playlist | None},
        session=test_session,
    )
    changes = after.diff(before, on="playlist", status_col="change").order_by("change")
    assert changes.to_list("change", "playlist") == [
        ("A", Playlist(tracks=[])),
        ("D", None),
    ]


def test_required_empty_playlist_differs_from_optional_missing_playlist(test_session):
    before = dc.read_values(
        playlist=[None], output={"playlist": Playlist | None}, session=test_session
    )
    after = dc.read_values(
        playlist=[Playlist(tracks=[])],
        output={"playlist": Playlist},
        session=test_session,
    )
    changes = after.diff(before, on="playlist", status_col="change").order_by("change")
    assert changes.to_list("change", "playlist") == [
        ("A", Playlist(tracks=[])),
        ("D", None),
    ]
