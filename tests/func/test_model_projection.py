"""Saving and selecting records produced by map, gen and unnest."""

from collections import Counter
from typing import Literal

import pytest
from pydantic import BaseModel

import datachain as dc
from datachain import C, DataModel
from datachain.lib.udf import UdfError


class Point(DataModel):
    x: int
    y: int


class Score(DataModel):
    confidence: int


class ScoredPoint(Point):
    score: int


class FlatPrediction(DataModel):
    x: int
    y: int
    score: int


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


Success = Literal["ok", "cached"]
Failure = Literal["error", "timeout"]


class Event(DataModel):
    status: Success | Failure | None = None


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


def test_udf_output_rejects_cross_slot_flattening_and_missing_required_slots(
    test_session,
):
    class Prediction(DataModel):
        point: Point
        score: int

    labels = dc.read_values(label=[1], session=test_session)

    # Subclass returned in base slot must not spill extra fields OR pad required output.
    with pytest.raises(UdfError, match="output column 'score'"):
        labels.gen(
            lambda label: [("left.jpg", ScoredPoint(x=label, y=2, score=99))],
            output={"image": str, "point": Point, "score": int},
        ).to_list()

    # Short tuple omitting a required scalar output must raise, not store None.
    with pytest.raises(UdfError, match="output column 'b'"):
        labels.map(
            lambda label: (label,),
            output={"a": int, "b": int},
        ).to_list()

    # Cross-slot nested-model unpacking into flat scalars is rejected.
    with pytest.raises(ValueError, match="expected 3 values declared in output"):
        labels.gen(
            lambda label: [Prediction(point=Point(x=label, y=2), score=99)],
            output={"x": int, "y": int, "score": int},
        ).to_list()

    # Cross-slot regrouping of flat model fields into a nested model is rejected.
    with pytest.raises(ValueError, match="expected 2 values declared in output"):
        labels.gen(
            lambda label: [FlatPrediction(x=label, y=2, score=99)],
            output={"point": Point, "score": int},
        ).to_list()

    # Raw scalar where a DataModel output is declared is rejected.
    with pytest.raises((ValueError, UdfError)):
        labels.gen(lambda label: [85], output={"score": Score}).to_list()
    with pytest.raises(ValueError, match="expected Score"):
        labels.gen(
            lambda label: [(Point(x=label, y=2), 99)],
            output={"point": Point, "score": Score},
        ).to_list()


def test_udf_output_allows_short_tuples_for_trailing_optional_slots(test_session):
    labels = dc.read_values(label=[1, 2], session=test_session)

    opt_scalar = labels.map(
        lambda label: (label,) if label == 1 else (label, 10),
        output={"a": int, "b": int | None},
    )
    assert opt_scalar.order_by("a").to_list("a", "b") == [(1, None), (2, 10)]

    opt_model = labels.map(
        lambda label: (label,) if label == 1 else (label, Point(x=label, y=3)),
        output={"a": int, "pt": Point | None},
    )
    assert opt_model.order_by("a").to_list("a", "pt") == [
        (1, None),
        (2, Point(x=2, y=3)),
    ]

    # When all declared slots are provided, subclass projects cleanly onto base slot.
    projected = labels.gen(
        lambda label: [("img.jpg", ScoredPoint(x=label, y=2, score=99), 7)],
        output={"image": str, "point": Point, "score": int},
    )
    assert projected.order_by("point.x").to_list("image", "point", "score") == [
        ("img.jpg", Point(x=1, y=2), 7),
        ("img.jpg", Point(x=2, y=2), 7),
    ]


@pytest.mark.parametrize("optional", [False, True])
def test_store_address_without_apartment_number(test_session, optional):
    class Address(DataModel):
        unit: str | None
        city: str

    people = dc.read_values(city=["Boston"], session=test_session)
    people.map(
        lambda city: (None, city),
        output={"address": Address | None if optional else Address},
    ).save("addresses")
    saved = dc.read_dataset("addresses", session=test_session)
    assert saved.to_values("address") == [Address(unit=None, city="Boston")]


def test_save_prediction_as_metadata(test_session):
    images = dc.read_values(score=[85], session=test_session)
    results = images.map(
        lambda score: Score(confidence=score), output={"metadata": dict[str, int]}
    )
    assert results.to_values("metadata") == [{"confidence": 85}]


def test_save_report_as_metadata(test_session):
    class Report(DataModel):
        tags: dict

    images = dc.read_values(label=["cat"], session=test_session)
    reports = images.map(
        lambda label: Report(tags={"label": label}), output={"metadata": dict}
    )
    reports.save("reports")
    saved = dc.read_dataset("reports", session=test_session)
    assert saved.to_values("metadata") == [{"tags": {"label": "cat"}}]


def test_prediction_metadata_with_optional_score(test_session):
    class Prediction(DataModel):
        label: str

    def predict(name):
        if name == "blank.jpg":
            return (Prediction(label="unknown"),)
        return Prediction(label="cat"), 85

    images = dc.read_values(name=["blank.jpg", "cat.jpg"], session=test_session)
    result = images.map(predict, output={"metadata": dict, "score": int | None})
    assert result.order_by("name").to_list("metadata", "score") == [
        ({"label": "unknown"}, None),
        ({"label": "cat"}, 85),
    ]


@pytest.mark.parametrize("confidence", [C.result.confidence, C("result__confidence")])
def test_flag_confident_predictions_after_rename(test_session, confidence):
    scores = dc.read_values(
        prediction=[Score(confidence=90), None], session=test_session
    )
    for project in (scores.select, scores.mutate):
        results = project(result=C.prediction, confident=confidence > 85)
        assert set(results.to_list("result.confidence", "confident")) == {
            (90, True),
            (None, None),
        }


@pytest.mark.parametrize("operation", ["map", "gen"])
def test_prediction_keeps_optional_location_and_score(test_session, operation):
    class Location(Point):
        altitude: int

    class Prediction(DataModel):
        point: Point | None
        score: int

    def predict(score_in):
        point = Location(x=1, y=2, altitude=30) if score_in > 50 else None
        return Prediction(point=point, score=score_in)

    labels = dc.read_values(score_in=[20, 99], session=test_session)
    output = {"point": Location | None, "score": int}
    if operation == "map":
        rows = labels.map(predict, output=output)
    else:
        rows = labels.gen(lambda score_in: [predict(score_in)], output=output)
    saved = rows.save("predictions")
    assert saved.order_by("score").to_list("point", "score") == [
        (None, 20),
        (Location(x=1, y=2, altitude=30), 99),
    ]


def test_unpack_prediction_into_renamed_location(test_session):
    class Prediction(DataModel):
        point: ScoredPoint

    def predict(x):
        return Prediction(point=ScoredPoint(x=x, y=2, score=99))

    rows = dc.read_values(x=[3], session=test_session)
    locations = rows.map(predict, output={"location": Point})
    assert locations.to_values("location") == [Point(x=3, y=2)]

    result = rows.map(
        lambda x: (x * 10, predict(x)), output={"score": int, "location": Point}
    )
    assert result.to_list("score", "location") == [(30, Point(x=3, y=2))]
