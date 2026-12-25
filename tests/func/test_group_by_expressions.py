"""Grouping and calculating totals with shared expressions."""

import pytest

import datachain as dc
from datachain import C, DataModel, func


@pytest.mark.parametrize(
    ("device", "cols"),
    [
        (C.device, ("device", "gr_0", "events")),
        (C.device.label("source"), ("gr_0", "gr_1", "events")),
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


def test_total_invoice_including_shipping(test_session):
    orders = dc.read_values(freight=[2, 2, 4], amount=[10, 15, 8], session=test_session)
    shipping = C.freight + 1
    totals = orders.group_by(partition_by=shipping, total=func.sum("amount") + shipping)
    assert sorted(totals.to_values("total")) == [13, 28]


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


def test_total_including_round_trip_shipping(test_session):
    orders = dc.read_values(freight=[2, 2, 4], amount=[10, 15, 8], session=test_session)
    shipping = C.freight * 3
    totals = orders.group_by(
        partition_by=shipping, total=func.sum("amount") + shipping * 2
    )
    assert sorted(totals.to_values("total")) == [32, 37]


@pytest.mark.parametrize("shipping", [C.freight + 1, 1 + C.freight])
def test_include_return_shipping_in_order_totals(test_session, shipping):
    orders = dc.read_values(freight=[2, 2, 4], amount=[10, 15, 8], session=test_session)
    round_trip = shipping + shipping
    totals = orders.group_by(
        partition_by=shipping, total=func.sum("amount") + round_trip
    )
    assert sorted(totals.to_values("total")) == [18, 31]


def test_order_totals_with_itemized_fees(test_session):
    orders = dc.read_values(
        price=[1, 2],
        tax=[3, 2],
        freight=[5, 5],
        quantity=[10, 20],
        session=test_session,
    )
    subtotal = C.price + C.tax
    shipping = C.freight + 1
    fees = C.tax + C.freight + 1
    totals = orders.group_by(
        partition_by=[subtotal, shipping, fees],
        total=func.sum("quantity") * (subtotal + shipping),
    )
    assert sorted(totals.to_values("total")) == [100, 200]


def test_order_total_by_price_and_delivery(test_session):
    orders = dc.read_values(
        price=[1, 2],
        tax=[3, 2],
        freight=[4, 4],
        quantity=[10, 20],
        session=test_session,
    )
    price, tax, freight = orders.c("price"), orders.c("tax"), orders.c("freight")
    delivery = tax + freight
    totals = orders.group_by(
        partition_by=["price", delivery, price + tax],
        total=func.sum("quantity") * (price + delivery),
    )
    assert sorted(totals.to_values("total")) == [80, 160]


def test_latest_report_by_market(test_session):
    reports = dc.read_values(
        region=["UK", "JP", "UK"],
        code=["1", "2", "1"],
        year=["2024", "2022", "2023"],
        session=test_session,
    )
    market = C.region + C.code
    latest = reports.group_by(partition_by=market, report=func.max("year") + market)
    assert sorted(latest.to_values("report")) == ["2022JP2", "2024UK1"]


def test_order_totals_including_packing(test_session):
    orders = dc.read_values(
        price=[1, 2, 1], tax=[3, 4, 3], qty=[2, 3, 1], session=test_session
    )
    packed = orders.c("price") + orders.c("tax") + 1
    totals = orders.group_by(
        partition_by=C.price + C.tax, total=func.sum("qty") * packed
    )
    assert sorted(totals.to_values("total")) == [15, 21]


def test_group_totals_with_handling_and_delivery(test_session):
    orders = dc.read_values(
        price=[1, 2], tax=[3, 3], shipping=[4, 5], qty=[1, 2], session=test_session
    )
    cost = C.price + C.tax
    delivery = C.shipping + 1
    totals = orders.group_by(
        partition_by=[cost, delivery],
        total=func.sum("qty") + cost + (delivery + 1) * 2,
    )
    assert sorted(totals.to_values("total")) == [17, 21]


def test_cost_for_pairs_with_tax_and_shipping(test_session):
    orders = dc.read_values(
        price=[1, 2], tax=[3, 3], shipping=[4, 5], qty=[1, 2], session=test_session
    )
    subtotal = C.price * 2 + C.tax
    totals = orders.group_by(
        partition_by=[subtotal, C.tax + C.shipping, "shipping"],
        total=func.sum("qty") * (subtotal + C.shipping),
    )
    assert sorted(totals.to_values("total")) == [9, 24]


def test_total_cost_including_packaging(test_session):
    orders = dc.read_values(
        price=[1, 2], tax=[3, 2], quantity=[2, 3], session=test_session
    )
    unit_cost = C.price + C.tax + 1
    packaged = orders.group_by(
        partition_by=unit_cost, total=func.sum("quantity") * (unit_cost + 1)
    )
    assert packaged.to_values("total") == [30]


def test_group_order_totals_by_shipping_and_fees(test_session):
    orders = dc.read_values(
        shipping=[1, 2, 1], tax=[4, 5, 4], price=[10, 7, 8], session=test_session
    )
    delivery = C.shipping + 1
    fees = delivery + C.tax
    totals = orders.group_by(
        partition_by=[delivery, fees], total=func.sum("price") + fees
    )
    assert sorted(totals.to_values("total")) == [15, 24]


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


def test_total_orders_by_delivery_fee(test_session):
    orders = dc.read_values(distance=[1, 2, 5], amount=[5, 3, 7], session=test_session)
    fee = func.ifelse(C.distance > 3, 3, 1)
    totals = orders.group_by(partition_by=fee, total=func.sum("amount") + fee)
    assert sorted(totals.to_values("total")) == [9, 10]
