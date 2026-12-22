from datetime import datetime, timedelta

import polars as pl
import pytest

from rebalance.chains.links import (
    add_minutes,
    build_breaks,
    build_chains,
    model_report,
    pair_trips,
    quality_report,
    summarise,
)
from rebalance.chains.schema import (
    BREAK_SCHEMA,
    CHAIN_SCHEMA,
    EPOCH,
    TRIP_LINK_SCHEMA,
    GapClass,
    ModelReportRow,
    QualityReportRow,
    SummaryReportRow,
)
from rebalance.trips.schema import TRIP_SCHEMA


# add_minutes tests
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param(EPOCH, 0, id="epoch"),
        pytest.param(EPOCH + timedelta(minutes=1), 1, id="one_minute"),
        pytest.param(EPOCH + timedelta(seconds=59), 0, id="floors_seconds"),
        pytest.param(EPOCH + timedelta(days=1), 1440, id="one_day"),
        pytest.param(EPOCH - timedelta(minutes=1), -1, id="minute_before_epoch"),
        pytest.param(EPOCH - timedelta(seconds=1), -1, id="second_before_epoch_floors"),
    ],
)
def test_add_minutes_values(value: datetime, expected: int) -> None:
    # End is 5 minutes after start, so end_minute is always expected + 5. That keeps
    # the two columns different, which catches a start/end mix-up.
    df = pl.DataFrame(
        {"start_time": [value], "end_time": [value + timedelta(minutes=5)]},
        schema={"start_time": pl.Datetime("us"), "end_time": pl.Datetime("us")},
    )

    result = add_minutes(df)

    assert result["start_minute"].to_list() == [expected]
    assert result["end_minute"].to_list() == [expected + 5]


def test_add_minutes_adds_int32_columns_after_existing() -> None:
    df = pl.DataFrame(
        {"start_time": [EPOCH], "end_time": [EPOCH]},
        schema={"start_time": pl.Datetime("us"), "end_time": pl.Datetime("us")},
    )

    result = add_minutes(df)

    assert result.columns == ["start_time", "end_time", "start_minute", "end_minute"]
    assert result.schema["start_minute"] == pl.Int32
    assert result.schema["end_minute"] == pl.Int32


# pair_trips tests
def make_trips(
    rows: list[tuple[int, int, int, int, int, int]],
):  # rows: (trip_id, bike_id, start_min, end_min, from_st, to_st)
    df = pl.DataFrame(
        {
            "trip_id": [row[0] for row in rows],
            "start_time": [EPOCH + timedelta(minutes=r[2]) for r in rows],
            "end_time": [EPOCH + timedelta(minutes=r[3]) for r in rows],
            "start_station_id": [f"{row[4]:06d}" for row in rows],
            "end_station_id": [f"{row[5]:06d}" for row in rows],
            "bike_id": [row[1] for row in rows],
            "bike_model": ["CLASSIC" for _ in rows],
            "duration_ms": [(row[3] - row[2]) * 60000 for row in rows],
        },
        schema=TRIP_SCHEMA,
    )
    return add_minutes(df)


# Each case is one bike with two trips. Trip 1 runs minute 0 to `parked`, ending at
# station `parked_at`. Trip 2 starts at minute `taken` from station `taken_at`.
# Minutes are chosen against the 1440-minute day boundaries (day 0 = 0-1439).
@pytest.mark.parametrize(
    ("parked", "taken", "parked_at", "taken_at", "pair_kind", "gap_class"),
    [
        pytest.param(100, 200, 1, 1, "consistent", "same_day", id="consistent"),
        pytest.param(100, 200, 1, 2, "break", "same_day", id="break_same_day"),
        pytest.param(1400, 1500, 1, 2, "break", "overnight", id="break_overnight"),
        pytest.param(
            100, 3100, 1, 2, "break", "two_or_more_days", id="break_two_or_more_days"
        ),
        pytest.param(
            100, 100, 1, 1, "consistent", "same_day", id="equal_minute_same_station"
        ),
        pytest.param(
            100, 100, 1, 2, "break", "same_day", id="equal_minute_other_station"
        ),
        pytest.param(200, 150, 1, 1, "overlap", None, id="overlap_same_station"),
        pytest.param(200, 150, 1, 2, "overlap", None, id="overlap_other_station"),
        pytest.param(
            1439, 1440, 1, 2, "break", "overnight", id="one_minute_across_midnight"
        ),
        pytest.param(1380, 1439, 1, 2, "break", "same_day", id="late_same_day"),
    ],
)
def test_pair_trips_classifies_a_pair(
    parked: int,
    taken: int,
    parked_at: int,
    taken_at: int,
    pair_kind: str,
    gap_class: str | None,
) -> None:
    trips = make_trips(
        [
            (1, 1, 0, parked, 9, parked_at),
            (2, 1, taken, taken + 10, taken_at, 9),
        ]
    )

    links = pair_trips(trips)

    assert links.height == 1
    link = links.row(0, named=True)
    assert link["previous_trip_id"] == 1
    assert link["next_trip_id"] == 2
    assert link["parked_minute"] == parked
    assert link["taken_minute"] == taken
    assert link["from_station_id"] == f"{parked_at:06d}"
    assert link["to_station_id"] == f"{taken_at:06d}"
    assert link["pair_kind"] == pair_kind
    assert link["gap_class"] == gap_class


def test_pair_trips_first_trip_has_no_link() -> None:
    trips = make_trips(
        [(1, 1, 0, 100, 9, 1), (2, 1, 200, 300, 1, 2), (3, 1, 400, 500, 2, 3)]
    )
    links = pair_trips(trips)

    assert links.height == 2
    assert links.get_column("previous_trip_id").to_list() == [1, 2]
    assert links.get_column("next_trip_id").to_list() == [2, 3]


def test_pair_trips_single_trip_bike_has_no_link() -> None:
    trips = make_trips(
        [
            (1, 1, 0, 100, 9, 1),
            (2, 2, 50, 150, 9, 2),
            (3, 2, 200, 300, 2, 3),
        ]
    )

    links = pair_trips(trips)

    assert links.get_column("previous_trip_id").to_list() == [2]
    assert links.get_column("next_trip_id").to_list() == [3]

    single_trip_links = pair_trips(trips.filter(pl.col("bike_id") == 1))
    assert single_trip_links.is_empty()
    assert single_trip_links.schema == TRIP_LINK_SCHEMA


def test_pair_trips_two_bikes_interleaved() -> None:
    trips = make_trips(
        [
            (1, 1, 0, 100, 9, 1),
            (2, 2, 50, 150, 9, 2),
            (3, 1, 200, 300, 1, 3),
            (4, 2, 250, 350, 2, 4),
        ]
    )
    links = pair_trips(trips)

    assert links.height == 2
    assert links.get_column("previous_trip_id").to_list() == [1, 2]
    assert links.get_column("next_trip_id").to_list() == [3, 4]
    assert links.get_column("from_station_id").to_list() == ["000001", "000002"]
    assert links.get_column("to_station_id").to_list() == ["000001", "000002"]


def test_pair_trips_unsorted_input() -> None:
    trips = make_trips(
        [
            (1, 1, 0, 100, 9, 1),
            (2, 2, 50, 150, 9, 2),
            (3, 1, 200, 300, 1, 3),
            (4, 2, 250, 350, 2, 4),
        ]
    )
    shuffled = trips.reverse()

    links = pair_trips(shuffled)

    assert links.height == 2
    assert links.sort("next_trip_id").equals(pair_trips(trips).sort("next_trip_id"))


def test_pair_trips_tiebreak() -> None:
    trips1 = make_trips([(1, 1, 0, 100, 9, 1), (2, 1, 0, 200, 1, 2)])
    trips2 = make_trips([(2, 1, 0, 200, 1, 2), (1, 1, 0, 100, 9, 1)])

    links1 = pair_trips(trips1)
    links2 = pair_trips(trips2)

    assert links1.equals(links2)
    assert links1.get_column("previous_trip_id").to_list() == [1]
    assert links1.get_column("next_trip_id").to_list() == [2]


def test_pair_trips_same_start_shorter_trip_first() -> None:
    # Both trips start at minute 0. Trip 2 is the shorter one (ends at 100), so it
    # comes first even though trip 1 has the lower trip_id.
    rows = [(1, 1, 0, 200, 9, 1), (2, 1, 0, 100, 9, 2)]

    links = pair_trips(make_trips(rows))

    assert links.get_column("previous_trip_id").to_list() == [2]
    assert links.get_column("next_trip_id").to_list() == [1]
    assert links.get_column("parked_minute").to_list() == [100]
    assert links.get_column("from_station_id").to_list() == ["000002"]
    assert links.get_column("pair_kind").to_list() == ["overlap"]
    assert links.equals(pair_trips(make_trips(rows[::-1])))


# gap_class invariant: null exactly when the pair is an overlap, so a break always has
# a gap class. Checked here, not in build_breaks.
@pytest.fixture
def mixed_trips() -> pl.DataFrame:
    # Bike 1 links: 1->2 consistent, 2->3 overnight break, 3->4 overlap,
    # 4->5 two-or-more-days break. Bike 2 adds a consistent pair.
    return make_trips(
        [
            (1, 1, 0, 100, 9, 1),
            (2, 1, 200, 300, 1, 2),
            (3, 1, 1500, 1600, 3, 4),
            (4, 1, 1550, 1700, 4, 5),
            (5, 1, 4400, 4500, 6, 7),
            (6, 2, 10, 50, 9, 7),
            (7, 2, 60, 80, 7, 8),
        ]
    )


@pytest.fixture
def mixed_links(mixed_trips: pl.DataFrame) -> pl.DataFrame:
    return pair_trips(mixed_trips)


def test_pair_trips_gap_class_is_null_only_for_overlaps(
    mixed_links: pl.DataFrame,
) -> None:
    holds = mixed_links.select(
        (pl.col("gap_class").is_null() == (pl.col("pair_kind") == "overlap")).all()
    ).item()

    assert holds
    # Guard against a vacuous pass: the frame must contain all three kinds.
    assert set(mixed_links["pair_kind"].to_list()) == {"consistent", "break", "overlap"}


# build_breaks tests
def make_links(rows: list[tuple[int, str, str | None]]) -> pl.DataFrame:
    """Build a links frame from (next_trip_id, pair_kind, gap_class) rows.

    The other columns are fixed, so a case only states what the filter depends on.
    The previous trip is always next_trip_id - 1.
    """
    return pl.DataFrame(
        {
            "bike_id": [1 for _ in rows],
            "previous_trip_id": [row[0] - 1 for row in rows],
            "next_trip_id": [row[0] for row in rows],
            "parked_minute": [100 for _ in rows],
            "taken_minute": [200 for _ in rows],
            "from_station_id": ["000001" for _ in rows],
            "to_station_id": ["000002" for _ in rows],
            "pair_kind": [row[1] for row in rows],
            "bike_model": ["CLASSIC" for _ in rows],
            "gap_class": [row[2] for row in rows],
        },
        schema=TRIP_LINK_SCHEMA,
    )


@pytest.mark.parametrize(
    ("links", "expected"),
    [
        pytest.param([], [], id="no_links"),
        pytest.param([(2, "break", "same_day")], [(2, "same_day")], id="one_break"),
        pytest.param([(2, "consistent", "same_day")], [], id="consistent_excluded"),
        pytest.param([(2, "overlap", None)], [], id="overlap_excluded"),
        pytest.param(
            [(2, "break", "same_day")],
            [(2, "same_day")],
            id="gap_same_day",
        ),
        pytest.param(
            [(2, "break", "overnight")],
            [(2, "overnight")],
            id="gap_overnight",
        ),
        pytest.param(
            [(2, "break", "two_or_more_days")],
            [(2, "two_or_more_days")],
            id="gap_two_or_more_days",
        ),
        pytest.param(
            [
                (2, "consistent", "same_day"),
                (3, "break", "overnight"),
                (4, "overlap", None),
                (5, "break", "same_day"),
            ],
            [(3, "overnight"), (5, "same_day")],
            id="mixed_keeps_breaks_in_order",
        ),
    ],
)
def test_build_breaks_keeps_only_breaks(
    links: list[tuple[int, str, str | None]],
    expected: list[tuple[int, str]],
) -> None:
    breaks = build_breaks(make_links(links))

    assert breaks.schema == BREAK_SCHEMA
    assert (
        list(
            zip(
                breaks["next_trip_id"].to_list(),
                breaks["gap_class"].to_list(),
                strict=True,
            )
        )
        == expected
    )


def test_build_breaks_carries_link_columns_across() -> None:
    links = make_links([(7, "break", "overnight")]).with_columns(
        bike_id=pl.lit(42, dtype=pl.Int32),
        parked_minute=pl.lit(1400, dtype=pl.Int32),
        taken_minute=pl.lit(1500, dtype=pl.Int32),
        from_station_id=pl.lit("000123"),
        to_station_id=pl.lit("000456"),
    )

    breaks = build_breaks(links)

    assert breaks.row(0, named=True) == {
        "bike_id": 42,
        "previous_trip_id": 6,
        "next_trip_id": 7,
        "parked_minute": 1400,
        "taken_minute": 1500,
        "from_station_id": "000123",
        "to_station_id": "000456",
        "gap_class": "overnight",
    }


def test_build_breaks_multiple_bikes() -> None:
    links = pl.DataFrame(
        {
            "bike_id": [1, 1, 2, 2],
            "previous_trip_id": [1, 2, 1, 2],
            "next_trip_id": [2, 3, 2, 3],
            "parked_minute": [100, 200, 100, 200],
            "taken_minute": [200, 300, 200, 300],
            "from_station_id": ["000001", "000002", "000003", "000004"],
            "to_station_id": ["000002", "000003", "000004", "000005"],
            "pair_kind": ["break", "consistent", "break", "break"],
            "bike_model": ["CLASSIC", "CLASSIC", "CLASSIC", "CLASSIC"],
            "gap_class": ["same_day", "same_day", "overnight", "two_or_more_days"],
        },
        schema=TRIP_LINK_SCHEMA,
    )

    breaks = build_breaks(links)

    assert breaks.schema == BREAK_SCHEMA
    assert breaks.height == 3
    assert breaks.get_column("bike_id").to_list() == [1, 2, 2]
    assert breaks.get_column("next_trip_id").to_list() == [2, 2, 3]
    assert breaks.get_column("gap_class").to_list() == [
        "same_day",
        "overnight",
        "two_or_more_days",
    ]


def test_build_breaks_wrong_schema_raises() -> None:
    links = make_links([(2, "break", "same_day")]).drop("pair_kind")
    with pytest.raises(AssertionError):
        build_breaks(links)


def test_build_breaks_from_pair_trips_has_no_null_gap_class(
    mixed_links: pl.DataFrame,
) -> None:
    breaks = build_breaks(mixed_links)

    assert breaks["next_trip_id"].to_list() == [3, 5]
    assert breaks["gap_class"].null_count() == 0


# build_chains tests
# Each case is a list of trips (trip_id, bike_id, start, end, start_st, end_st) and the
# chains coming out as (bike_id, first_trip_id, last_trip_id, n_trips), in order.
@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        pytest.param([(1, 1, 0, 100, 9, 1)], [(1, 1, 1, 1)], id="single_trip"),
        pytest.param(
            [
                (1, 1, 0, 100, 9, 1),
                (2, 1, 200, 300, 1, 2),
                (3, 1, 400, 500, 2, 3),
            ],
            [(1, 1, 3, 3)],
            id="all_consistent_is_one_chain",
        ),
        pytest.param(
            [(1, 1, 0, 100, 9, 1), (2, 1, 200, 300, 5, 2)],
            [(1, 1, 1, 1), (1, 2, 2, 1)],
            id="break_splits",
        ),
        pytest.param(
            [(1, 1, 0, 200, 9, 1), (2, 1, 150, 300, 1, 2)],
            [(1, 1, 1, 1), (1, 2, 2, 1)],
            id="overlap_splits",
        ),
        pytest.param(
            [
                (1, 1, 0, 100, 9, 1),
                (2, 1, 200, 300, 5, 2),
                (3, 1, 250, 400, 2, 3),
            ],
            [(1, 1, 1, 1), (1, 2, 2, 1), (1, 3, 3, 1)],
            id="break_then_overlap",
        ),
        pytest.param(
            [
                (1, 1, 0, 100, 9, 1),
                (2, 1, 200, 300, 5, 2),
                (3, 1, 400, 500, 2, 3),
            ],
            [(1, 1, 1, 1), (1, 2, 3, 2)],
            id="consistent_run_after_break",
        ),
        pytest.param(
            [(1, 1, 0, 100, 9, 1), (2, 2, 200, 300, 1, 2)],
            [(1, 1, 1, 1), (2, 2, 2, 1)],
            id="two_bikes_do_not_merge",
        ),
        pytest.param(
            [
                (1, 1, 0, 100, 9, 1),
                (2, 2, 50, 150, 9, 2),
                (3, 1, 200, 300, 1, 3),
                (4, 2, 250, 350, 2, 4),
            ],
            [(1, 1, 3, 2), (2, 2, 4, 2)],
            id="two_bikes_interleaved",
        ),
        pytest.param(
            [(1, 1, 0, 200, 9, 1), (2, 1, 0, 100, 9, 2)],
            [(1, 2, 2, 1), (1, 1, 1, 1)],
            id="same_start_shorter_trip_first",
        ),
    ],
)
def test_build_chains_splits_at_breaks_and_overlaps(
    rows: list[tuple[int, int, int, int, int, int]],
    expected: list[tuple[int, int, int, int]],
) -> None:
    trips = make_trips(rows)

    chains = build_chains(trips, pair_trips(trips))

    assert chains.schema == CHAIN_SCHEMA
    assert (
        chains.select("bike_id", "first_trip_id", "last_trip_id", "n_trips").rows()
        == expected
    )


def test_build_chains_carries_chain_columns_across() -> None:
    trips = make_trips(
        [
            (1, 5, 0, 100, 9, 1),
            (2, 5, 200, 300, 1, 2),
            (3, 5, 400, 500, 2, 3),
        ]
    )

    chains = build_chains(trips, pair_trips(trips))

    assert chains.row(0, named=True) == {
        "chain_id": 1,
        "bike_id": 5,
        "first_trip_id": 1,
        "last_trip_id": 3,
        "n_trips": 3,
        "start_minute": 0,
        "end_minute": 500,
        "first_station_id": "000009",
        "last_station_id": "000003",
    }


def test_build_chains_unsorted_input() -> None:
    trips = make_trips(
        [
            (1, 1, 0, 100, 9, 1),
            (2, 2, 50, 150, 9, 2),
            (3, 1, 200, 300, 1, 3),
            (4, 2, 250, 350, 2, 4),
        ]
    )
    shuffled = trips.reverse()

    chains = build_chains(shuffled, pair_trips(shuffled))

    assert chains.equals(build_chains(trips, pair_trips(trips)))


def test_build_chains_invariants(
    mixed_trips: pl.DataFrame, mixed_links: pl.DataFrame
) -> None:
    chains = build_chains(mixed_trips, mixed_links)

    n_bikes = mixed_trips["bike_id"].n_unique()
    n_breaks = mixed_links.filter(pl.col("pair_kind") == "break").height
    n_overlaps = mixed_links.filter(pl.col("pair_kind") == "overlap").height

    assert chains.height == n_bikes + n_breaks + n_overlaps
    assert chains["n_trips"].sum() == mixed_trips.height
    assert chains["chain_id"].n_unique() == chains.height
    assert chains.select("first_trip_id", "last_trip_id").rows() == [
        (1, 2),
        (3, 3),
        (4, 4),
        (5, 5),
        (6, 7),
    ]


def test_build_chains_wrong_trips_schema_raises() -> None:
    trips = make_trips([(1, 1, 0, 100, 9, 1)])
    links = pair_trips(trips)

    with pytest.raises(AssertionError):
        build_chains(trips.drop("end_minute"), links)


# quality_report tests
# Each case is the links going in, as (next_trip_id, pair_kind, gap_class), and the
# report coming out: (pairs, breaks) for same_day, overnight, two_or_more_days. Every
# class is always reported, and overlaps are never counted.
@pytest.mark.parametrize(
    ("links", "expected"),
    [
        pytest.param([], [(0, 0), (0, 0), (0, 0)], id="no_links"),
        pytest.param(
            [(2, "overlap", None), (3, "overlap", None)],
            [(0, 0), (0, 0), (0, 0)],
            id="overlaps_only_are_not_counted",
        ),
        pytest.param(
            [(2, "consistent", "same_day")],
            [(1, 0), (0, 0), (0, 0)],
            id="consistent_pair_is_a_pair_not_a_break",
        ),
        pytest.param(
            [
                (2, "break", "same_day"),
                (3, "break", "overnight"),
                (4, "break", "two_or_more_days"),
            ],
            [(1, 1), (1, 1), (1, 1)],
            id="one_break_per_class",
        ),
        pytest.param(
            [
                (2, "consistent", "same_day"),
                (3, "consistent", "same_day"),
                (4, "break", "same_day"),
                (5, "consistent", "overnight"),
                (6, "break", "two_or_more_days"),
                (7, "overlap", None),
            ],
            [(3, 1), (1, 0), (1, 1)],
            id="mixed",
        ),
    ],
)
def test_quality_report_counts_pairs_and_breaks_per_class(
    links: list[tuple[int, str, str | None]],
    expected: list[tuple[int, int]],
) -> None:
    report = quality_report(make_links(links))

    gap_classes: list[GapClass] = ["same_day", "overnight", "two_or_more_days"]

    assert report == [
        QualityReportRow(gap_class, pairs, breaks)
        for gap_class, (pairs, breaks) in zip(gap_classes, expected, strict=True)
    ]


def test_quality_report_rows_are_plain_ints() -> None:
    report = quality_report(make_links([(2, "break", "same_day")]))

    assert all(isinstance(row, QualityReportRow) for row in report)
    assert all(type(row.pairs) is int and type(row.breaks) is int for row in report)


def test_model_report_counts_pairs_and_breaks_per_model_and_class() -> None:
    links = make_links(
        [
            (2, "consistent", "same_day"),
            (3, "break", "same_day"),
            (4, "overlap", None),  # ignored: not a pair in any gap class
            (5, "break", "overnight"),
            (6, "consistent", "overnight"),
            (7, "consistent", "overnight"),
        ]
    ).with_columns(
        bike_model=pl.Series(
            ["CLASSIC"] * 3 + ["PBSC_EBIKE"] * 3,
            dtype=TRIP_SCHEMA["bike_model"],
        )
    )

    report = model_report(links)

    assert report == [
        ModelReportRow("CLASSIC", "same_day", 2, 1),
        ModelReportRow("PBSC_EBIKE", "overnight", 3, 1),
    ]
    assert all(type(r.pairs) is int and type(r.breaks) is int for r in report)


def test_quality_report_wrong_schema_raises() -> None:
    links = make_links([(2, "break", "same_day")]).drop("pair_kind")

    with pytest.raises(AssertionError):
        quality_report(links)


# summarise tests
# Each case is a list of trips (trip_id, bike_id, start, end, start_st, end_st) and the
# summary coming out.
@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        pytest.param([], SummaryReportRow(0, 0, 0, 0, 0), id="empty"),
        pytest.param(
            [(1, 1, 0, 100, 9, 1), (2, 2, 50, 150, 9, 2)],
            SummaryReportRow(2, 2, 0, 0, 0),
            id="single_trip_bikes_have_no_pairs",
        ),
        pytest.param(
            [
                (1, 1, 0, 100, 9, 1),
                (2, 1, 200, 300, 1, 2),
                (3, 1, 400, 500, 2, 3),
            ],
            SummaryReportRow(3, 1, 2, 0, 0),
            id="all_consistent",
        ),
        pytest.param(
            [(1, 1, 0, 100, 9, 1), (2, 1, 200, 300, 5, 2)],
            SummaryReportRow(2, 1, 1, 0, 1),
            id="one_break",
        ),
        pytest.param(
            [(1, 1, 0, 200, 9, 1), (2, 1, 150, 300, 1, 2)],
            SummaryReportRow(2, 1, 1, 1, 0),
            id="one_overlap_counts_as_a_pair",
        ),
    ],
)
def test_summarise_counts(
    rows: list[tuple[int, int, int, int, int, int]], expected: SummaryReportRow
) -> None:
    trips = make_trips(rows)

    assert summarise(trips, pair_trips(trips)) == expected


def test_summarise_mixed(mixed_trips: pl.DataFrame, mixed_links: pl.DataFrame) -> None:
    assert summarise(mixed_trips, mixed_links) == SummaryReportRow(
        n_trips=7, n_bikes=2, n_pairs=5, n_overlaps=1, n_breaks=2
    )


def test_report_and_summary_agree(
    mixed_trips: pl.DataFrame, mixed_links: pl.DataFrame
) -> None:
    summary = summarise(mixed_trips, mixed_links)
    report = quality_report(mixed_links)

    assert summary.n_pairs == summary.n_trips - summary.n_bikes
    assert sum(row.pairs for row in report) == summary.n_pairs - summary.n_overlaps
    assert sum(row.breaks for row in report) == summary.n_breaks
