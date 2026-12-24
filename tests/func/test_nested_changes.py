"""Tracking additions and removals across datasets with nested values."""

from collections import Counter

import pytest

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


class CaptureWithImage(DataModel):
    image: Image
    camera: str


class LocatedCapture(CaptureWithImage):
    location: str | None = None


def _captures(session, capture_type, *paths):
    return dc.read_values(
        capture=[capture_type(image=Image(path=p), camera="A") for p in paths],
        output={"capture": capture_type | None},
        session=session,
    )


@pytest.mark.parametrize(
    "old_type,new_type",
    [
        (Capture, Capture),
        (CaptureWithImage, CaptureWithImage),
        (CaptureWithImage, LocatedCapture),
    ],
)
def test_saved_diff_keeps_deleted_image_key(test_session, old_type, new_type):
    before = _captures(test_session, old_type, "cat.jpg", None, "dog.jpg")
    after = _captures(test_session, new_type, "dog.jpg", "bird.jpg")
    previous = before.select("capture.image") if old_type != new_type else before
    changes = after.diff(previous, on="capture.image", status_col="status")
    changes.save("image_changes")

    saved = dc.read_dataset("image_changes", session=test_session)
    removed = saved.filter(C.status == "D")
    assert Counter(removed.to_values("capture.image.path")) == Counter(
        ["cat.jpg", None]
    )
    assert saved.filter(C.capture.image.path == "cat.jpg").to_values("status") == ["D"]
    retained = before.subtract(removed, on="capture.image")
    assert retained.to_values("capture.image.path") == ["dog.jpg"]


def test_combine_image_removals_from_two_catalogues(test_session):
    before = _captures(test_session, CaptureWithImage, "cat.jpg", "dog.jpg", "fox.jpg")
    after = _captures(test_session, CaptureWithImage, "dog.jpg", "fox.jpg")
    removed = after.diff(before, on="capture.image", added=False, modified=False)
    withdrawn = _captures(test_session, LocatedCapture, "fox.jpg")
    remaining = before.subtract(removed.union(withdrawn), on="capture.image")
    assert remaining.to_values("capture.image.path") == ["dog.jpg"]


def test_recover_deleted_image_from_saved_audit(test_session):
    before = _captures(test_session, CaptureWithImage, "cat.jpg", "dog.jpg")
    after = _captures(test_session, CaptureWithImage, "dog.jpg")
    after.diff(before, on="capture.image", added=False, modified=False).save("removed")
    removed = dc.read_dataset("removed", session=test_session)
    assert removed.to_values("capture.image") == [Image(path="cat.jpg")]
    restored = before.union(removed).distinct("capture.image")
    assert sorted(restored.to_values("capture.image.path")) == ["cat.jpg", "dog.jpg"]


def test_recover_deleted_image_from_optional_attachment(test_session):
    class Report(DataModel):
        attachment: CaptureWithImage | None
        author: str

    def reports(*names):
        return dc.read_values(
            report=[
                Report(
                    attachment=CaptureWithImage(image=Image(path=name), camera="A"),
                    author="Sam",
                )
                for name in names
            ],
            output={"report": Report | None},
            session=test_session,
        )

    key = "report.attachment.image"
    changes = reports("dog.jpg").diff(reports("dog.jpg", "cat.jpg"), on=key)
    assert changes.save("removed").to_values(key) == [Image(path="cat.jpg")]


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
    changes = after.diff(before, on="playlist", status_col="change")
    assert sorted(changes.to_values("change")) == ["A", "D"]


@pytest.mark.parametrize("keys_only", [False, True])
def test_remove_discontinued_playlists(test_session, keys_only):
    class Release(DataModel):
        playlist: Playlist
        artist: str | int

    def catalogue(*tracks):
        return dc.read_values(
            release=[
                Release(playlist=Playlist(tracks=items), artist="Ada")
                for items in tracks
            ],
            output={"release": Release | None},
            session=test_session,
        )

    before = catalogue(["Sun"], [], ["Moon"])
    previous = before.select("release.playlist") if keys_only else before
    changes = catalogue(["Moon"]).diff(
        previous, on="release.playlist", status_col="change"
    )
    removed = changes.save("audit").filter(C.change == "D")
    retained = before.subtract(removed, on="release.playlist")
    assert retained.to_values("release.playlist.tracks") == [["Moon"]]
    added = before.diff(removed, on="release.playlist", deleted=False, modified=False)
    assert added.to_values("release.playlist.tracks") == [["Moon"]]


def test_subtract_deleted_address_keeps_absent_customer(test_session):
    class Address(dc.DataModel):
        city: str | None

    class Customer(dc.DataModel):
        address: Address
        name: str

    customers = dc.read_values(
        customer=[Customer(address=Address(city=None), name="Ana"), None],
        output={"customer": Customer | None},
        session=test_session,
    )
    previous = customers.filter(dc.C("customer.name") == "Ana").select(
        "customer.address"
    )
    removed = customers.limit(0).diff(previous, on="customer.address").save("removed")
    retained = customers.subtract(removed, on="customer.address")
    assert retained.to_values("customer") == [None]
    assert removed.to_values("customer") == [None]
    assert removed.group_by(n=dc.func.count("customer")).to_values("n") == [0]
