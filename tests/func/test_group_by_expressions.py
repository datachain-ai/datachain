"""Grouping and calculating totals with shared expressions."""

import pytest

import datachain as dc
from datachain import C, DataModel, func


@pytest.mark.parametrize(
    ("device", "cols"),
    [
        (C.device, ("device", "gr_0", "events")),
        (C.device.label("source"), ("source", "gr_0", "events")),
    ],
    ids=["column", "labeled"],
)
def test_count_events_by_device_and_minute(test_session, device, cols):
    events = dc.read_values(
        device=[7, 7, 9], seconds=[121, 131, 60], session=test_session
    )
    counts = events.group_by(
        partition_by=[device, C.seconds // 60], events=func.count()
    ).save("per_minute")
    assert counts.order_by(cols[0]).to_list(*cols) == [
        (7, 2, 2),
        (9, 1, 1),
    ]


def test_count_events_by_location_and_minute(test_session):
    class Location(DataModel):
        site: int

    events = dc.read_values(
        location=[Location(site=7), Location(site=7), Location(site=9)],
        seconds=[121, 131, 60],
        session=test_session,
    )
    counts = events.group_by(
        partition_by=[C.location.site, C.seconds // 60], events=func.count()
    )
    assert sorted(counts.to_list("location.site", "gr_0", "events")) == [
        (7, 2, 2),
        (9, 1, 1),
    ]


def test_total_characters_by_word_length(test_session):
    words = dc.read_values(
        word=["cat", "dog", "tree"], copies=[2, 1, 5], session=test_session
    )
    length = func.string.length("word").label("length")
    totals = words.group_by(partition_by=length, characters=func.sum("copies") * length)
    assert totals.order_by("length").to_list("length", "characters") == [
        (3, 9),
        (4, 20),
    ]


def test_saved_counts_by_country(test_session):
    class Geo(DataModel):
        country: str
        city: str

    visits = dc.read_values(
        geo=[Geo(country="US", city="SF"), None, Geo(country="US", city="NY")],
        session=test_session,
    )
    visits.group_by(partition_by="geo.country", n=func.count()).save("country_totals")
    totals = dc.read_dataset("country_totals", session=test_session)
    assert totals.order_by("n").to_list("geo.country", "n") == [(None, 1), ("US", 2)]


def test_order_totals_including_packing(test_session):
    orders = dc.read_values(
        price=[1, 2, 1], tax=[3, 4, 3], qty=[2, 3, 1], session=test_session
    )
    packed = orders.c("price") + orders.c("tax") + 1
    totals = orders.group_by(
        partition_by=C.price + C.tax, total=func.sum("qty") * packed
    )
    assert sorted(totals.to_values("total")) == [15, 21]


def test_count_orders_with_a_balance_after_refunds(test_session):
    orders = dc.read_values(
        price=[5.00, 6.00],
        shipping=[4.20, 4.20],
        refund=[-9.20, -9.20],
        fee=[0.0, 0.0],
        session=test_session,
    )
    balance = C.price + C.shipping + C.refund
    report = orders.group_by(
        partition_by=["price", C.shipping + C.refund],
        outstanding=func.sum(func.ifelse(balance > 0, 1, 0)),
    )
    assert sorted(report.to_values("outstanding")) == [0, 1]

    by_status = orders.group_by(
        partition_by=[balance > 0, C.shipping + C.refund], orders=func.count()
    )
    assert by_status.to_values("orders") == [1, 1]

    amounts = orders.group_by(
        partition_by=[balance, C.shipping + C.refund, "price", "fee"],
        outstanding=func.sum("price") * func.ifelse(balance + C.fee > 0, 1.0, 0.0),
    )
    assert sorted(amounts.to_list("gr_0", "outstanding")) == [(0.0, 0.0), (1.0, 6.0)]


def test_sample_price_per_item_in_a_pack(test_session):
    packs = dc.read_values(
        kind=["pens", "pens"], price=[9, 9], tax=[1, 1], session=test_session
    )
    prices = packs.group_by(
        partition_by="kind", unit_price=func.any_value(C.price + C.tax) / 10.0
    )
    assert prices.to_list("kind", "unit_price") == [("pens", 1.0)]


def test_count_orders_by_key_that_repeats_a_column(test_session):
    orders = dc.read_values(side=[2, 2, 3], city=["a", "a", "b"], session=test_session)

    by_area = orders.group_by(partition_by=C.side * C.side * 2, n=func.count())
    by_name = orders.group_by(partition_by=C.city + "-" + C.city, n=func.count())
    by_labeled = orders.group_by(
        partition_by=(C.side * C.side * 2).label("area"), n=func.count()
    )

    assert sorted(by_area.to_list()) == [(8, 2), (18, 1)]
    assert sorted(by_name.to_list()) == [("a-a", 2), ("b-b", 1)]
    assert sorted(by_labeled.to_list("area", "n")) == [(8, 2), (18, 1)]
