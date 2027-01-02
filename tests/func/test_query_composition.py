"""Combining projections, expressions, filters and joins."""

from datetime import UTC, datetime
from typing import Literal

import pytest

import datachain as dc
from datachain import C, DataModel, func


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
    right = labels.select("path", "label")
    for on, right_on in (
        (func.path.file_stem("path"), None),
        (func.path.file_stem(images.c("path")), None),
        (
            func.path.file_stem(images.c("path")),
            func.path.file_stem(right.c("path")),
        ),
    ):
        matches = images.merge(right, on=on, right_on=right_on, inner=True)
        assert matches.to_list("path", "label") == [("images/dog.jpg", "dog")]

    # A column explicitly bound to an unrelated/earlier chain must not be
    # silently rebound onto the left side.
    with pytest.raises(ValueError, match="not found in left or right"):
        images.merge(
            right, on=func.path.file_stem(labels.c("path")), inner=True
        ).to_list("path", "label")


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


def test_select_winner_by_score(test_session):
    scores = dc.read_values(
        player=["Ana", "Sam", "Ray", "Kim"],
        score=[15, 24, 12, None],
        session=test_session,
    )
    players = scores.select("player", "score")
    assert players.order_by(C.score.desc()).to_values("player") == [
        "Sam",
        "Ana",
        "Ray",
        "Kim",
    ]
    assert players.order_by(C.score.desc()).limit(1).to_values("player") == ["Sam"]
    assert players.order_by(C.score).limit(1).to_values("player") == ["Ray"]


def test_reorder_player_directory_by_score(test_session):
    scores = dc.read_values(
        player=["Zoe", "Amy", "Nic"], score=[9, 3, 6], session=test_session
    )
    for players in (scores, scores.select("player", "score")):
        directory = players.order_by("player")
        ranked = directory.order_by("score", descending=True)
        assert ranked.to_values("player") == ["Zoe", "Nic", "Amy"]


def test_order_by_selected_dimensions(test_session):
    class Size(DataModel):
        width: int
        height: int

    images = dc.read_values(
        size=[Size(width=100, height=400), Size(width=200, height=300)],
        session=test_session,
    )
    heights = images.select("size.height").order_by("size")
    assert heights.to_values("size.height") == [300, 400]


@pytest.mark.parametrize("minimum, expected", [(0, 2), (20, 0)])
def test_count_orders_in_sales_report(test_session, minimum, expected):
    sales = dc.read_values(orders=[101, 102], amount=[10, 15], session=test_session)
    report = sales.filter(C.amount > minimum).select("orders", orders=func.count())
    assert report.to_values("orders") == [expected]


def test_refresh_price_report_keeps_requested_column_order(test_session):
    prices = dc.read_values(
        sku=[1], product=["tea"], price=[2], session=test_session
    ).save("prices")
    prices.select("product", "sku", cents=C.price * 100).save("report")
    prices.select("sku", "product", cents=C.price * 100).save("report")
    report = dc.read_dataset("report", session=test_session)
    assert report.to_list() == [(1, "tea", 200)]


def test_best_remaining_player(test_session):
    scores = dc.read_values(
        player=["Ana", "Sam", "Ray"], score=[15, 24, 12], session=test_session
    )
    eligible = scores.select("player", "score").filter(C.player != "Sam")
    assert eligible.order_by(C.score.desc()).limit(1).to_values("player") == ["Ana"]


def test_price_difference_from_average_requires_window(test_session):
    sales = dc.read_values(price=[10, 20], session=test_session)
    with pytest.raises(dc.DataChainError, match="over"):
        sales.select(difference=C.price - func.avg("price")).to_list()
    average = func.avg("price").over(func.window())
    report = sales.select(difference=C.price - average)
    assert sorted(report.to_values("difference")) == [-5.0, 5.0]


def test_best_offer_by_rank_in_price_report(test_session):
    offers = dc.read_values(
        sku=["tea", "soda"], price=[2, 1], rank=[1, 4], session=test_session
    )
    report = offers.select("sku", "rank", cents=C.price * 100)
    best = report.order_by(C.rank.desc()).limit(1)
    assert best.to_list("sku", "cents") == [("soda", 100)]


def test_best_offer_after_discount(test_session):
    class Offer(DataModel):
        cents: int
        rank: int

    offers = dc.read_values(
        offer=[Offer(cents=250, rank=1), Offer(cents=150, rank=4)],
        session=test_session,
    )
    priced = offers.mutate(offer__cents=C.offer.cents + 10)
    report = priced.select("offer.cents", "offer.rank", discounted=C.offer.cents - 50)
    best = report.order_by(C.offer.rank.desc()).limit(1)
    assert best.to_list("offer.cents", "discounted") == [(160, 110)]


def test_save_fractional_quantity_and_remainder(test_session):
    orders = dc.read_values(
        id=[1, 2], qty=[1.75, 2.5], pack=[1, 2], session=test_session
    )
    orders.mutate(half=C.id / 2, remaining=C.qty % C.pack).save("portions")
    saved = dc.read_dataset("portions", session=test_session)
    assert saved.order_by("id").to_list("half", "remaining") == [
        (0.5, 0.75),
        (1.0, 0.5),
    ]


def test_read_image_dimensions_as_one_field(test_session):
    images = dc.read_values(
        column="image",
        size=[(640, 480)],
        output={"size": list[int]},
        session=test_session,
    )
    assert images.to_values("image.size") == [[640, 480]]


def test_match_orders_to_products(test_session):
    orders = dc.read_values(sku=[1, 2], session=test_session)
    products = dc.read_values(sku=[2, 3], price=[8, 9], session=test_session)
    priced = orders.merge(products, on=orders.c("sku") == products.c("sku"), inner=True)
    assert priced.to_list("sku", "price") == [(2, 8)]


@pytest.mark.parametrize("combined", [False, True], ids=["list", "and"])
def test_match_orders_to_daily_prices(test_session, combined):
    orders = dc.read_values(
        sku=[1, 1, 2], day=["Mon", "Wed", "Tue"], session=test_session
    )
    prices = dc.read_values(
        sku=[1, 2, 2], day=["Mon", "Tue", "Mon"], price=[5, 8, 9], session=test_session
    )
    sku = orders.c("sku") == prices.c("sku")
    day = orders.c("day") == prices.c("day")
    priced = orders.merge(prices, on=sku & day if combined else [sku, day], inner=True)
    assert sorted(priced.to_list("sku", "price")) == [(1, 5), (2, 8)]


def test_merge_rejects_a_filter_mixed_with_join_keys(test_session):
    current = dc.read_values(sku=[1], stock=[0], session=test_session)
    previous = dc.read_values(sku=[1], stock=[0], session=test_session)
    same_item = current.c("sku") == previous.c("sku")
    with pytest.raises(dc.DataChainError, match="merge key"):
        current.merge(previous, on=same_item & (previous.c("stock") > 0), inner=True)


def test_match_codes_by_format(test_session):
    left = dc.read_values(code=["US", "CAN"], session=test_session)
    right = dc.read_values(code=["MX", "FRA"], session=test_session)
    short = func.string.length("code") == func.literal(2)
    matches = left.merge(right, on=short, inner=True)
    assert sorted(matches.to_list("code", "right_code")) == [
        ("CAN", "FRA"),
        ("US", "MX"),
    ]


def test_sales_report_without_orders(test_session):
    sales = dc.read_values(amount=[10, 20], session=test_session)
    report = sales.filter(C.amount > 100).select(
        orders=func.count(), total=func.sum("amount"), lowest=func.min("amount")
    )
    assert report.fillna(total=0, lowest=0).to_list() == [(0, 0, 0)]


def test_report_profit_after_fees(test_session):
    orders = dc.read_values(price=[15, 8], cost=[10, 5], session=test_session)
    report = orders.select(profit=C.price - C.cost, net=C.profit * 0.75)
    assert sorted(report.to_list()) == [(3, 2.25), (5, 3.75)]

    amounts = orders.select(profit=C.price - C.cost, amount=func.cast(C.profit, float))
    assert sorted(amounts.to_list()) == [(3, 3.0), (5, 5.0)]

    sales = orders.mutate(fee=0.25, profit=C.price - C.cost, net=C.profit * 0.75)
    assert sorted(sales.to_list()) == [(8, 5, 0.25, 3, 2.25), (15, 10, 0.25, 5, 3.75)]


def test_invoice_totals_after_matching_prices(test_session):
    orders = dc.read_values(sku=["A", "B"], units=[2, 3], session=test_session)
    prices = dc.read_values(sku=["A", "B"], price=[5, 8], session=test_session)
    invoice = orders.merge(prices, on="sku", inner=True).select(
        "sku",
        subtotal=C.units * C.price,
        discounted=C.subtotal - 2,
        total=C.discounted + 3,
    )
    assert invoice.filter(C.total > 20).to_list("sku", "subtotal", "total") == [
        ("B", 24, 25)
    ]


def test_combine_video_segments(test_session):
    clips = dc.read_values(
        intro=[b"abc"], body=[b"def"], first=[[1, 2]], rest=[[3]], session=test_session
    )
    joined = clips.select(video=C.intro.concat(C.body), frames=C.first.concat(C.rest))
    assert joined.to_list() == [(b"abcdef", [1, 2, 3])]
    assert clips.select(frames=C.first.concat([3])).to_values("frames") == [[1, 2, 3]]


def test_report_total_with_unit_price(test_session):
    orders = dc.read_values(units=[2, 5], session=test_session)
    report = orders.select(price=4, revenue=func.sum(C.units * C.price))
    assert report.to_list() == [(4, 28)]


def test_report_unit_and_pair_price(test_session):
    orders = dc.read_values(price=[4, 8], session=test_session)
    report = orders.select(unit=C.price, pair=C.unit * 2)
    assert sorted(report.to_list()) == [(4, 8), (8, 16)]
    renamed = orders.mutate(unit=C.price, pair=C.price + C.unit)
    assert sorted(renamed.to_list()) == [(4, 8), (8, 16)]


def test_list_affordable_products(test_session):
    offers = dc.read_values(sku=["tea", "juice"], price=[2, 5], session=test_session)
    names = offers.select("sku", "price").filter(C.price < 4)
    assert names.to_values("sku") == ["tea"]

    bundles = offers.select("sku", pair_price=C.price * 2)
    assert bundles.filter(C.pair_price < 8).to_list() == [("tea", 4)]


def test_total_training_hours_by_session_length(test_session):
    classes = dc.read_values(minutes=[60, 60, 120], session=test_session)
    hours = C.minutes // 60
    report = classes.group_by(partition_by=hours, total=func.count() * hours)
    assert sorted(report.to_list()) == [(1, 2), (2, 2)]


def test_total_by_unit_price(test_session):
    sales = dc.read_values(
        cost=[8.0, 12.0, 9.0], liters=[2.0, 3.0, 3.0], session=test_session
    )
    price = C.cost / C.liters
    totals = sales.group_by(partition_by=price, revenue=func.sum("liters") * price)
    assert sorted(totals.to_list()) == [(3.0, 9.0), (4.0, 20.0)]


def test_sales_by_region_and_hour(test_session):
    sales = dc.read_values(region=[1, 2], minute=[61, 5], session=test_session)
    counts = sales.group_by(
        partition_by=[C.region, C.minute // 60], orders=func.count(), having=C.gr_0 == 0
    )
    assert counts.to_list("region", "gr_0", "orders") == [(2, 0, 1)]
