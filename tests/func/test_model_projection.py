"""Saving and selecting records produced by map, gen and unnest."""

from collections import Counter
from typing import Literal

import pytest
from pydantic import BaseModel

import datachain as dc
from datachain import C, DataModel
from tests.utils import skip_if_not_sqlite


class Point(DataModel):
    x: int
    y: int


def test_generate_word_counts_as_named_rows(test_session):
    class WordCount(DataModel):
        word: str
        count: int

    def counts(text):
        for word, count in Counter(text.split()).items():
            yield WordCount(word=word, count=count)

    docs = dc.read_values(text=["red fox red"], session=test_session)
    result = docs.gen(counts, output={"word": str, "count": int}).save("word_counts")
    assert result.order_by("word").to_list("word", "count") == [("fox", 1), ("red", 2)]


def test_update_saved_pydantic_record(test_session):
    class Person(BaseModel):
        name: str
        age: int

    def birthday(person) -> Person:
        return person.model_copy(update={"age": person.age + 1})

    dc.read_values(person=[Person(name="Ana", age=37)], session=test_session).save(
        "people"
    )
    people = dc.read_dataset("people", session=test_session)
    updated = people.map(updated=birthday)
    assert updated.to_list("updated.name", "updated.age") == [("Ana", 38)]


def test_select_position_from_optional_fix(test_session):
    class Fix(DataModel):
        position: Point

    point = Point(x=4, y=5)
    samples = dc.read_values(
        id=[1, 2], fix=[Fix(position=point), None], session=test_session
    )
    positions = samples.select("id", position=C.fix.position).persist()
    assert positions.order_by("id").to_values("position") == [point, None]
    unique = samples.distinct(position=C.fix.position)
    assert set(unique.to_values("position.x")) == {4, None}


class Score(DataModel):
    confidence: int


def test_generate_flat_predictions(test_session):
    class Prediction(DataModel):
        point: Point
        score: int

    def predict(label):
        yield Prediction(point=Point(x=label, y=label + 1), score=99)

    labels = dc.read_values(label=[1, 2], session=test_session)
    predictions = labels.gen(predict, output={"x": int, "y": int, "score": int})
    assert predictions.order_by("x").to_list("x", "y", "score") == [
        (1, 2, 99),
        (2, 3, 99),
    ]


@pytest.mark.parametrize("operation", ["map", "gen"])
def test_save_predictions_with_missing_coordinates(test_session, operation):
    class Location(Point):
        altitude: int

    class Prediction(DataModel):
        point: Point | None
        score: int

    def predict(label):
        point = Location(x=1, y=2, altitude=30) if label else None
        return Prediction(point=point, score=99)

    labels = dc.read_values(label=[True, False], session=test_session)

    def predictions(output):
        if operation == "map":
            return labels.map(predict, output=output)
        return labels.gen(lambda label: [predict(label)], output=output)

    flat = predictions({"x": int | None, "y": int | None, "score": int})
    saved = flat.save("predictions")
    assert Counter(saved.to_list("x", "y", "score")) == Counter(
        [(1, 2, 99), (None, None, 99)]
    )

    locations = predictions({"point": Location | None, "score": int})
    rows = locations.to_list("point", "score")
    assert len(rows) == 2
    assert (Location(x=1, y=2, altitude=30), 99) in rows
    assert (None, 99) in rows


@pytest.mark.parametrize("score_type", [int, Score])
def test_generate_coordinates_with_score(test_session, score_type):
    def predict(label):
        yield Point(x=label, y=label + 1), Score(confidence=99)

    labels = dc.read_values(label=[1], session=test_session)
    predictions = labels.gen(predict, output={"x": int, "y": int, "score": score_type})
    score = 99 if score_type is int else Score(confidence=99)
    assert predictions.to_list("x", "y", "score") == [(1, 2, score)]


@pytest.mark.parametrize("location", [1, Point(x=1, y=2)], ids=["index", "point"])
def test_generate_score_with_location(test_session, location):
    def score(confidence):
        yield Score(confidence=confidence), location

    inputs = dc.read_values(confidence=[99], session=test_session)
    results = inputs.gen(score, output={"score": int, "location": type(location)})
    assert results.to_list("score", "location") == [(99, location)]


class ScoredPoint(Point):
    score: int


class FlatPrediction(DataModel):
    x: int
    y: int
    score: int


def test_generate_points_from_flat_predictions(test_session):
    def predict(label):
        yield FlatPrediction(x=label, y=label + 1, score=99)

    labels = dc.read_values(label=[1], session=test_session)
    predictions = labels.gen(predict, output={"point": Point, "score": int})
    assert predictions.to_list("point", "score") == [(Point(x=1, y=2), 99)]


def test_generate_named_points(test_session):
    def predict(image):
        yield image, ScoredPoint(x=1, y=2, score=99)

    images = dc.read_values(image=["left.jpg"], session=test_session)
    predictions = images.gen(
        predict, output={"image": str, "point": Point, "score": int}
    )
    assert predictions.to_list("image", "point", "score") == [
        ("left.jpg", Point(x=1, y=2), 99)
    ]


@skip_if_not_sqlite
def test_save_stops_with_missing_destinations(test_session):
    class Destination(DataModel):
        city: str

    class Stop(DataModel):
        destination: Destination | None

    stops = [Stop(destination=Destination(city="Seattle")), Stop(destination=None)]
    trips = dc.read_values(trip=[1, 2], stops=[stops, []], session=test_session)
    routes = trips.unnest("stops", output="stop", index="position", keep_empty=True)
    saved = routes.save("routes").order_by("trip", "position")
    assert saved.select("trip", city=C.stop.destination.city).to_list(
        "trip", "city"
    ) == [
        (1, "Seattle"),
        (1, None),
        (2, None),
    ]


def test_filter_images_by_omitted_coordinates(test_session):
    images = dc.read_values(
        image=["left.jpg", "right.jpg"],
        center=[Point(x=10, y=50), Point(x=85, y=40)],
        session=test_session,
    ).save("images")
    names = images.select("image")
    assert names.filter(C.center.x > 50).to_values("image") == ["right.jpg"]


def test_generate_scored_points_with_optional_image(test_session):
    class Image(DataModel):
        path: str | None

    def predict(label):
        yield Image(path="a.jpg"), ScoredPoint(x=label, y=2, score=99)

    labels = dc.read_values(label=[1], session=test_session)
    predictions = labels.gen(
        predict, output={"image": Image | None, "point": Point, "score": int}
    )
    assert predictions.to_list("image", "point", "score") == [
        (Image(path="a.jpg"), Point(x=1, y=2), 99)
    ]


Success = Literal["ok", "cached"]
Failure = Literal["error", "timeout"]


class Event(DataModel):
    status: Success | Failure | None = None


@skip_if_not_sqlite
def test_save_event_statuses(test_session):
    batches = dc.read_values(
        events=[[Event(status="ok"), Event(status="timeout"), Event()]],
        session=test_session,
    )
    events = batches.unnest("events", output="event", index="position").save("events")
    assert events.order_by("position").to_values("event.status") == [
        "ok",
        "timeout",
        None,
    ]


def test_generate_scores_from_percentages(test_session):
    def predict(probability):
        yield round(probability * 100)

    predictions = dc.read_values(probability=[0.85], session=test_session)
    scores = predictions.gen(predict, output={"score": Score})
    assert scores.to_values("score") == [Score(confidence=85)]


def test_generate_named_scores_for_points(test_session):
    def predict(label):
        yield Point(x=label, y=label + 1), 99

    labels = dc.read_values(label=[1], session=test_session)
    predictions = labels.gen(predict, output={"point": Point, "score": Score})
    assert predictions.to_list("point", "score") == [
        (Point(x=1, y=2), Score(confidence=99))
    ]


def test_generate_scores_from_flat_predictions(test_session):
    def predict(label):
        yield FlatPrediction(x=label, y=label + 1, score=99)

    labels = dc.read_values(label=[1], session=test_session)
    predictions = labels.gen(predict, output={"x": int, "y": int, "score": Score})
    assert predictions.to_list("x", "y", "score") == [(1, 2, Score(confidence=99))]
