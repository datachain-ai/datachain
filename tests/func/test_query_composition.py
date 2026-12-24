"""Combining projections, expressions, filters and joins."""

from datetime import UTC, datetime
from typing import Literal

import pytest

import datachain as dc
from datachain import C, DataModel, func
from tests.utils import skip_if_not_sqlite


def test_collected_timestamps_match_original_events(test_session):
    events = dc.read_values(
        device=["left", "right"],
        at=[datetime(2025, 1, 1, 9, tzinfo=UTC), datetime(2025, 1, 1, 14, tzinfo=UTC)],
        session=test_session,
    )
    history = events.group_by(partition_by="device", times=func.collect("at"))
    first = history.mutate(start=func.array.get_element("times", 0)).save("starts")

    matches = first.merge(events, on="start", right_on="at", inner=True)
    assert matches.order_by("device").to_list("device", "right_device") == [
        ("left", "left"),
        ("right", "right"),
    ]


def test_find_devices_reporting_at_scheduled_time(test_session):
    morning = datetime(2025, 1, 6, 9, tzinfo=UTC)
    afternoon = datetime(2025, 1, 6, 14, tzinfo=UTC)
    events = dc.read_values(
        device=["left", "left", "right"],
        at=[morning, afternoon, afternoon],
        scheduled=[morning, morning, morning],
        session=test_session,
    )
    history = events.group_by(
        partition_by=["device", "scheduled"], times=func.collect("at")
    )
    on_time = history.filter(func.array.contains("times", C.scheduled))
    assert on_time.to_values("device") == ["left"]


def test_pair_predictions_with_examples_by_top_k_accuracy(test_session):
    predictions = dc.read_values(
        id=[1, 2],
        top_k=[["cat", "dog"], ["fox", "bear"]],
        expected=["dog", "wolf"],
        session=test_session,
    ).save("predictions")
    examples = dc.read_values(
        example=["miss", "hit"],
        top_k=[["pear", "apple"], ["melon", "berry"]],
        expected=["plum", "melon"],
        session=test_session,
    ).save("examples")
    correct = func.array.contains("top_k", predictions.c("expected"))
    pairs = predictions.merge(examples, on=correct, inner=True)
    assert pairs.order_by("id").to_list("id", "example") == [(1, "hit"), (2, "miss")]


def test_flag_missing_samples(test_session):
    class Quality(DataModel):
        has_gaps: int = 0

    readings = dc.read_values(
        samples=[[1, None], [2, 3]],
        quality=[Quality(), Quality()],
        output={"samples": list[int | None], "quality": Quality},
        session=test_session,
    )
    checked = readings.mutate(quality__has_gaps=func.array.contains("samples", None))
    assert sorted(checked.to_values("quality.has_gaps")) == [0, 1]


def test_select_only_row_id_and_device(test_session):
    events = dc.read_values(device=["camera"], session=test_session).settings(sys=True)
    identified = events.select("sys.id", "device")
    assert set(identified.schema.flatten()) == {"sys.id", "device"}
    assert identified.to_list("sys.id", "device") == [(1, "camera")]


def test_select_order_total_with_service_fee(test_session):
    orders = dc.read_values(price=[10, 15, 8], session=test_session)
    invoice = orders.select(total=func.sum("price") + 1)
    assert invoice.to_values("total") == [34]


@pytest.mark.parametrize("threshold, expected", [(0, 2), (20, 0)])
def test_select_labeled_order_count(test_session, threshold, expected):
    orders = dc.read_values(price=[10, 15], session=test_session)
    summary = orders.filter(C.price > threshold).select(
        category="paid", orders=func.count()
    )
    assert summary.to_list("category", "orders") == [("paid", expected)]


def test_previous_reading_with_initial_value(test_session):
    samples = dc.read_values(
        time=[1, 2], reading=[None, 3], initial=[7, 8], session=test_session
    )
    previous = func.lag("reading", 1, C.initial).over(func.window(order_by="time"))
    history = samples.mutate(previous=previous).order_by("time")
    assert history.to_values("previous") == [7, None]


def test_read_packet_flags(test_session):
    packets = dc.read_values(header=[0, 4, 12], session=test_session)
    flags = func.cast("header", int) >> 2
    marked = packets.mutate(valid=(1 & flags) == 1, urgent=(flags & 2) != 0)
    assert marked.order_by("header").to_list("valid", "urgent") == [
        (False, False),
        (True, False),
        (True, True),
    ]


def test_match_images_and_annotations_by_file_stem(test_session):
    images = dc.read_values(
        path=["images/cat.jpg", "images/dog.jpg"], session=test_session
    )
    labels = dc.read_values(
        path=["labels/dog.json", "labels/bird.json"],
        label=["dog", "bird"],
        reviewer=["Sam", "Ann"],
        session=test_session,
    )
    stem = func.path.file_stem(labels.c("path"))
    matches = images.merge(labels.select("path", "label"), on=stem, inner=True)
    assert matches.to_list("path", "label") == [("images/dog.jpg", "dog")]


def test_match_image_names_to_jpeg_files(test_session):
    images = dc.read_values(stem=["cat", "dog"], session=test_session)
    files = dc.read_values(name=["dog.jpg", "bird.jpg"], session=test_session)
    matches = images.merge(
        files, on=images.c("stem") + ".jpg", right_on="name", inner=True
    )
    assert matches.to_list("stem", "name") == [("dog", "dog.jpg")]


def test_rank_images_by_normalized_name_and_camera(test_session):
    class ImageKey(DataModel):
        path: str
        camera: str

    images = dc.read_values(
        key=[
            ImageKey(path="cam/a.jpg", camera="x"),
            ImageKey(path="a.jpg", camera="x"),
            ImageKey(path="a.jpg", camera="y"),
            ImageKey(path="b.jpg", camera="x"),
        ],
        ts=[2, 1, 3, 4],
        session=test_session,
    )
    cleaned = images.mutate(key__path=func.path.name("key.path"))
    window = func.window(partition_by="key", order_by="ts")
    ranked = cleaned.mutate(rank=func.row_number().over(window))
    assert ranked.order_by("ts").to_values("rank") == [1, 2, 1, 1]


def test_flag_books_without_tags(test_session):
    class Flags(DataModel):
        missing: bool = False

    books = dc.read_values(
        tags=[[], ["classic"]],
        flags=[Flags(), Flags()],
        output={"tags": list[str], "flags": Flags},
        session=test_session,
    )
    first = func.array.get_element("tags", 0)
    marked = books.mutate(flags__missing=first == None, tagged=first != None)  # noqa: E711
    assert sorted(marked.to_list("flags.missing", "tagged")) == [
        (False, True),
        (True, False),
    ]


def test_restore_order_status_after_undo(test_session):
    class Order(DataModel):
        status: Literal["open", "closed"]
        previous: Literal["open", "closed"]

    orders = dc.read_values(
        order=[Order(status="closed", previous="open")] * 2,
        undo=[True, False],
        session=test_session,
    )
    restored = orders.mutate(
        order__status=func.ifelse(C.undo, C.order.previous, C.order.status)
    )
    assert sorted(restored.to_list("undo", "order.status")) == [
        (False, "closed"),
        (True, "open"),
    ]


@skip_if_not_sqlite
def test_filter_selected_products_by_price(test_session):
    products = dc.read_values(
        product=["tea", "coffee"], price=[5, 15], session=test_session
    ).save("products")
    expensive = products.select("product").filter(C("PRICE") > 10)
    assert expensive.to_values("product") == ["coffee"]


def test_discounted_products_filtered_by_original_price(test_session):
    products = dc.read_values(
        product=["tea", "coffee"], price=[5, 15], session=test_session
    ).save("products")
    discounts = products.select("product", sale=C.price - 2)
    assert discounts.filter(C.price > 10).to_list("product", "sale") == [("coffee", 13)]


@pytest.mark.parametrize("minimum, expected", [(0, 2), (20, 0)])
def test_count_orders_in_sales_report(test_session, minimum, expected):
    sales = dc.read_values(orders=[101, 102], amount=[10, 15], session=test_session)
    report = sales.filter(C.amount > minimum).select("orders", orders=func.count())
    assert report.to_values("orders") == [expected]
