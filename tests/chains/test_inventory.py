from datetime import datetime, timedelta

import polars as pl
import pytest

from rebalance.chains.inventory import (
    bike_positions,
    daily_coverage,
    long_trip_bike_days,
    midnight_inventory,
)
from rebalance.chains.links import add_minutes
from rebalance.chains.schema import (
    BIKE_POSITION_SCHEMA,
    DAILY_COVERAGE_SCHEMA,
    EPOCH,
    LONG_TRIP_REPORT_DAYS,
    MIDNIGHT_INVENTORY_SCHEMA,
)
from rebalance.trips.schema import TRIP_SCHEMA

# The day under test is two days after EPOCH, so its midnight is minute 2880.
DAY = EPOCH.date() + timedelta(days=2)
# The multi-day tests start at EPOCH itself, so day i has its midnight at minute
# i * 1440.
DAY0 = EPOCH.date()
MIDNIGHT = 2880


def make_trips(
    rows: list[tuple[int, int, int, int, int, int]],
) -> pl.DataFrame:  # rows: (trip_id, bike_id, start_min, end_min, from_st, to_st)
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


# bike_positions tests
# Each case is one bike on one day (midnight = minute 2880), and the position coming
# out as (status, station_id, last_trip_id). The last trip is the last to START before
# midnight; whether it has ended by midnight decides docked or in transit.
@pytest.mark.parametrize(
    ("rows", "stale_after_days", "expected"),
    [
        pytest.param(
            [(1, 1, 2000, 2500, 9, 1)],
            30,
            ("located", "000001", 1),
            id="ended_before_midnight_is_located",
        ),
        pytest.param(
            [(1, 1, 2000, 2880, 9, 1)],
            30,
            ("located", "000001", 1),
            id="ending_exactly_at_midnight_is_located",
        ),
        pytest.param(
            [(1, 1, 2000, 2500, 9, 1), (2, 1, 2880, 2900, 1, 2)],
            30,
            ("located", "000001", 1),
            id="starting_exactly_at_midnight_has_not_started",
        ),
        pytest.param(
            [(1, 1, 2000, 3000, 9, 1)],
            30,
            ("in_transit", None, 1),
            id="first_trip_in_progress_is_in_transit",
        ),
        pytest.param(
            [(1, 1, 1000, 1100, 9, 1), (2, 1, 2800, 3000, 1, 2)],
            30,
            ("in_transit", None, 2),
            id="in_transit_ignores_the_earlier_trip",
        ),
        pytest.param(
            [(1, 1, 100, 100 + 40 * 1440, 9, 1)],
            30,
            ("in_transit", None, 1),
            id="long_trip_in_progress_is_in_transit_not_stale",
        ),
        pytest.param(
            [(1, 1, 3000, 3100, 9, 1)],
            30,
            ("not_yet_seen", None, None),
            id="first_trip_after_midnight_is_not_yet_seen",
        ),
        pytest.param(
            [(1, 1, 2880, 2900, 9, 1)],
            30,
            ("not_yet_seen", None, None),
            id="only_trip_starting_at_midnight_is_not_yet_seen",
        ),
        pytest.param(
            [(1, 1, 1000, 1440, 9, 1)],
            1,
            ("located", "000001", 1),
            id="gap_of_exactly_the_stale_cutoff_is_located",
        ),
        pytest.param(
            [(1, 1, 1000, 1439, 9, 1)],
            1,
            ("stale", "000001", 1),
            id="one_minute_past_the_stale_cutoff_is_stale",
        ),
        pytest.param(
            [(1, 1, 50, 100, 9, 1)],
            30,
            ("located", "000001", 1),
            id="stays_at_last_station_over_a_quiet_gap",
        ),
        pytest.param(
            [(1, 1, 1000, 1100, 9, 1), (2, 1, 1200, 1300, 1, 2)],
            30,
            ("located", "000002", 2),
            id="latest_started_trip_decides",
        ),
        pytest.param(
            [(1, 1, 0, 5000, 9, 1), (2, 1, 100, 200, 1, 2)],
            30,
            ("located", "000002", 2),
            id="overlap_last_started_trip_wins",
        ),
        pytest.param(
            [(1, 1, 1000, 1100, 9, 1), (2, 1, 1000, 1200, 9, 2)],
            30,
            ("located", "000002", 2),
            id="start_tie_higher_trip_id_wins",
        ),
    ],
)
def test_bike_positions_places_a_bike(
    rows: list[tuple[int, int, int, int, int, int]],
    stale_after_days: int,
    expected: tuple[str, str | None, int | None],
) -> None:
    trips = make_trips(rows)

    positions = bike_positions(trips, [DAY], stale_after_days=stale_after_days)

    assert positions.schema == BIKE_POSITION_SCHEMA
    assert positions.height == 1
    position = positions.row(0, named=True)
    assert position["bike_id"] == 1
    assert position["day"] == DAY
    assert (
        position["status"],
        position["station_id"],
        position["last_trip_id"],
    ) == expected


def test_bike_positions_multi_day_timeline_for_one_bike() -> None:
    trips = make_trips(
        [
            (1, 1, 1500, 1600, 9, 1),
            (2, 1, 5800, 7400, 1, 2),
        ]
    )

    positions = bike_positions(
        trips, [DAY0 + timedelta(days=i) for i in range(7)], stale_after_days=2
    )

    expected_statuses: list[tuple[str, str | None, int | None]] = [
        ("not_yet_seen", None, None),
        ("not_yet_seen", None, None),
        ("located", "000001", 1),
        ("located", "000001", 1),
        ("stale", "000001", 1),
        ("in_transit", None, 2),
        ("located", "000002", 2),
    ]

    assert positions.schema == BIKE_POSITION_SCHEMA
    assert positions.height == 7
    for i, expected in enumerate(expected_statuses):
        position = positions.row(i, named=True)
        assert position["day"] == DAY0 + timedelta(days=i)
        assert (
            position["status"],
            position["station_id"],
            position["last_trip_id"],
        ) == expected


def test_bike_positions_row_count_and_uniqueness() -> None:
    trips = make_trips(
        [
            (1, 1, 1500, 1600, 9, 1),
            (2, 1, 5800, 7400, 1, 2),
            (3, 2, 1000, 1100, 9, 3),
            (4, 2, 2000, 2100, 3, 4),
            (5, 3, 8000, 8100, 5, 6),
        ]
    )

    positions = bike_positions(
        trips, [DAY + timedelta(days=i) for i in range(4)], stale_after_days=2
    )

    assert positions.height == 12

    # Check that (bike_id, day) is unique
    seen: set[tuple[int, datetime]] = set()
    for i in range(12):
        position = positions.row(i, named=True)
        key = (position["bike_id"], position["day"])
        assert key not in seen
        seen.add(key)


def test_bike_positions_bikes_are_independent() -> None:
    trips = make_trips(
        [
            (1, 1, 1500, 1600, 9, 1),
            (2, 1, 5800, 7400, 1, 2),
            (3, 2, 1000, 1100, 9, 3),
            (4, 2, 2000, 2100, 3, 4),
        ]
    )

    positions = bike_positions(
        trips, [DAY0 + timedelta(days=i) for i in range(4)], stale_after_days=2
    )

    bike1_positions = positions.filter(pl.col("bike_id") == 1)
    bike2_positions = positions.filter(pl.col("bike_id") == 2)

    expected_bike1_statuses: list[tuple[str, str | None, int | None]] = [
        ("not_yet_seen", None, None),
        ("not_yet_seen", None, None),
        ("located", "000001", 1),
        ("located", "000001", 1),
    ]
    expected_bike2_statuses: list[tuple[str, str | None, int | None]] = [
        ("not_yet_seen", None, None),
        ("located", "000003", 3),
        ("located", "000004", 4),
        ("located", "000004", 4),
    ]

    for i, expected in enumerate(expected_bike1_statuses):
        position = bike1_positions.row(i, named=True)
        assert position["day"] == DAY0 + timedelta(days=i)
        assert (
            position["status"],
            position["station_id"],
            position["last_trip_id"],
        ) == expected

    for i, expected in enumerate(expected_bike2_statuses):
        position = bike2_positions.row(i, named=True)
        assert position["day"] == DAY0 + timedelta(days=i)
        assert (
            position["status"],
            position["station_id"],
            position["last_trip_id"],
        ) == expected


def test_bike_positions_with_shuffled_input() -> None:
    trips = make_trips(
        [
            (1, 1, 1500, 1600, 9, 1),
            (2, 1, 5800, 7400, 1, 2),
            (3, 2, 1000, 1100, 9, 3),
            (4, 2, 2000, 2100, 3, 4),
        ]
    ).reverse()

    days = [DAY + timedelta(days=i) for i in range(4)]
    days.reverse()

    positions = bike_positions(trips, days, stale_after_days=2)

    expected_positions = bike_positions(
        trips.reverse(), sorted(days), stale_after_days=2
    )

    assert positions.equals(expected_positions)


def test_bike_positions_duplicate_and_unsorted_days() -> None:
    trips = make_trips(
        [
            (1, 1, 1500, 1600, 9, 1),
            (2, 1, 5800, 7400, 1, 2),
        ]
    )

    days = [DAY + timedelta(days=1), DAY, DAY]

    positions = bike_positions(trips, days, stale_after_days=2)

    expected_positions = bike_positions(trips, sorted(set(days)), stale_after_days=2)

    assert positions.equals(expected_positions)


def test_bike_positions_column_rules() -> None:
    trips = make_trips(
        [
            (1, 1, 1500, 1600, 9, 1),
            (2, 1, 5800, 7400, 1, 2),
            (3, 2, 1000, 1100, 9, 3),
            (4, 2, 2000, 2100, 3, 4),
            (5, 3, 8000, 8100, 5, 6),
        ]
    )

    days = [DAY + timedelta(days=i) for i in range(4)]

    positions = bike_positions(trips, days, stale_after_days=2)

    # Check that the output is as expected
    for i in range(positions.height):
        position = positions.row(i, named=True)
        status = position["status"]
        station_id = position["station_id"]
        last_trip_id = position["last_trip_id"]

        if status == "not_yet_seen":
            assert station_id is None
            assert last_trip_id is None
        elif status == "in_transit":
            assert station_id is None
            assert last_trip_id is not None
        else:  # located or stale
            assert station_id is not None
            assert last_trip_id is not None


def test_bike_positions_empty_days_returns_empty_frame_with_schema() -> None:
    trips = make_trips(
        [
            (1, 1, 1500, 1600, 9, 1),
            (2, 1, 5800, 7400, 1, 2),
        ]
    )

    positions = bike_positions(trips, [], stale_after_days=2)

    assert positions.schema == BIKE_POSITION_SCHEMA
    assert positions.height == 0


# midnight_inventory tests
def make_positions(
    rows: list[tuple[int, int, int | None, str]],
) -> pl.DataFrame:  # rows: (bike_id, day_offset, station, status)
    """Build a positions frame; day_offset counts days from EPOCH.

    last_trip_id is 1 for every status except not_yet_seen, where it is null.
    """
    return pl.DataFrame(
        {
            "bike_id": [row[0] for row in rows],
            "day": [DAY0 + timedelta(days=row[1]) for row in rows],
            "station_id": [None if row[2] is None else f"{row[2]:06d}" for row in rows],
            "status": [row[3] for row in rows],
            "last_trip_id": [None if row[3] == "not_yet_seen" else 1 for row in rows],
        },
        schema=BIKE_POSITION_SCHEMA,
    )


# Each case is the positions going in, as (bike_id, day_offset, station, status), and
# the inventory coming out, as (day_offset, station_id, bikes). Only located bikes are
# counted, and a (day, station) with no located bikes has no row.
@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        pytest.param([], [], id="no_positions"),
        pytest.param(
            [(1, 0, 1, "located")],
            [(0, "000001", 1)],
            id="one_located_bike",
        ),
        pytest.param(
            [(1, 0, 1, "located"), (2, 0, 1, "located")],
            [(0, "000001", 2)],
            id="two_bikes_at_one_station",
        ),
        pytest.param(
            [(1, 0, 1, "located"), (2, 0, 2, "located")],
            [(0, "000001", 1), (0, "000002", 1)],
            id="two_stations_same_day",
        ),
        pytest.param(
            [(1, 0, 1, "located"), (1, 1, 1, "located")],
            [(0, "000001", 1), (1, "000001", 1)],
            id="same_station_two_days",
        ),
        pytest.param(
            [
                (1, 0, 1, "located"),
                (2, 0, 1, "stale"),
                (3, 0, None, "in_transit"),
                (4, 0, None, "not_yet_seen"),
            ],
            [(0, "000001", 1)],
            id="only_located_bikes_are_counted",
        ),
        pytest.param(
            [
                (1, 0, 1, "stale"),
                (2, 0, None, "in_transit"),
                (3, 0, None, "not_yet_seen"),
            ],
            [],
            id="no_located_bikes_gives_no_rows",
        ),
        pytest.param(
            [
                (1, 1, 2, "located"),
                (2, 0, 2, "located"),
                (3, 1, 1, "located"),
                (4, 0, 1, "located"),
            ],
            [
                (0, "000001", 1),
                (0, "000002", 1),
                (1, "000001", 1),
                (1, "000002", 1),
            ],
            id="sorted_by_day_then_station",
        ),
    ],
)
def test_midnight_inventory_counts_located_bikes(
    rows: list[tuple[int, int, int | None, str]],
    expected: list[tuple[int, str, int]],
) -> None:
    inventory = midnight_inventory(make_positions(rows))

    assert inventory.schema == MIDNIGHT_INVENTORY_SCHEMA
    assert inventory.rows() == [
        (DAY0 + timedelta(days=day), station_id, bikes)
        for day, station_id, bikes in expected
    ]


def test_midnight_inventory_from_bike_positions() -> None:
    # Midnights are 0, 1440, 2880 and 4320 (days 0 to 3), stale after 2 days.
    # Bikes 1 and 2 are docked at station 1 from day 2. Bike 3 is on a trip across the
    # day 2 midnight, then docked at station 5 on day 3.
    trips = make_trips(
        [
            (1, 1, 1500, 1600, 9, 1),
            (2, 2, 2000, 2100, 9, 1),
            (3, 3, 2500, 3000, 9, 5),
        ]
    )
    positions = bike_positions(
        trips, [DAY0 + timedelta(days=i) for i in range(4)], stale_after_days=2
    )

    inventory = midnight_inventory(positions)

    assert inventory.rows() == [
        (DAY0 + timedelta(days=2), "000001", 2),
        (DAY0 + timedelta(days=3), "000001", 2),
        (DAY0 + timedelta(days=3), "000005", 1),
    ]


# daily_coverage tests
# Each case is the positions going in, as (bike_id, day_offset, station, status), and
# the coverage coming out, as (day_offset, located, in_transit, not_yet_seen, stale).
# Every status has a column on every day, so a status that doesn't occur is 0.
@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        pytest.param([], [], id="no_positions"),
        pytest.param(
            [
                (1, 0, 1, "located"),
                (2, 0, None, "in_transit"),
                (3, 0, None, "not_yet_seen"),
                (4, 0, 1, "stale"),
            ],
            [(0, 1, 1, 1, 1)],
            id="one_bike_per_status",
        ),
        pytest.param(
            [(1, 0, 1, "located"), (2, 0, 1, "located"), (3, 0, 2, "located")],
            [(0, 3, 0, 0, 0)],
            id="several_bikes_in_one_status",
        ),
        pytest.param(
            [(1, 0, 1, "located")],
            [(0, 1, 0, 0, 0)],
            id="absent_statuses_are_zero",
        ),
        pytest.param(
            [
                (1, 0, None, "not_yet_seen"),
                (2, 0, 1, "located"),
                (1, 1, 1, "located"),
                (2, 1, 1, "located"),
            ],
            [(0, 1, 0, 1, 0), (1, 2, 0, 0, 0)],
            id="two_days_with_different_splits",
        ),
        pytest.param(
            [
                (1, 1, 1, "located"),
                (2, 1, None, "in_transit"),
                (1, 0, None, "not_yet_seen"),
                (2, 0, None, "not_yet_seen"),
            ],
            [(0, 0, 0, 2, 0), (1, 1, 1, 0, 0)],
            id="sorted_by_day",
        ),
    ],
)
def test_daily_coverage_counts_each_status_per_day(
    rows: list[tuple[int, int, int | None, str]],
    expected: list[tuple[int, int, int, int, int]],
) -> None:
    coverage = daily_coverage(make_positions(rows))

    assert coverage.schema == DAILY_COVERAGE_SCHEMA
    assert coverage.rows() == [
        (DAY0 + timedelta(days=day), located, in_transit, not_yet_seen, stale)
        for day, located, in_transit, not_yet_seen, stale in expected
    ]


@pytest.fixture
def four_bike_positions() -> pl.DataFrame:
    # Days 0 to 3 have midnights 0, 1440, 2880 and 4320; stale after 2 days.
    # Bike 1 and 2: unseen until day 2, then docked at station 1.
    # Bike 3: unseen, then in transit across the day 2 midnight, docked at station 5.
    # Bike 4: docked at station 7 from day 1, stale by day 3.
    trips = make_trips(
        [
            (1, 1, 1500, 1600, 9, 1),
            (2, 2, 2000, 2100, 9, 1),
            (3, 3, 2500, 3000, 9, 5),
            (4, 4, 100, 200, 9, 7),
        ]
    )
    return bike_positions(
        trips, [DAY0 + timedelta(days=i) for i in range(4)], stale_after_days=2
    )


def test_daily_coverage_from_bike_positions(four_bike_positions: pl.DataFrame) -> None:
    coverage = daily_coverage(four_bike_positions)

    assert coverage.rows() == [
        (DAY0 + timedelta(days=0), 0, 0, 4, 0),
        (DAY0 + timedelta(days=1), 1, 0, 3, 0),
        (DAY0 + timedelta(days=2), 3, 1, 0, 0),
        (DAY0 + timedelta(days=3), 3, 0, 0, 1),
    ]


def test_daily_coverage_counts_add_up_to_the_fleet(
    four_bike_positions: pl.DataFrame,
) -> None:
    coverage = daily_coverage(four_bike_positions)

    n_bikes = four_bike_positions["bike_id"].n_unique()
    totals = coverage.select(
        pl.sum_horizontal(pl.exclude("day")).alias("total")
    ).get_column("total")
    assert totals.to_list() == [n_bikes] * coverage.height


def test_daily_coverage_located_matches_the_inventory(
    four_bike_positions: pl.DataFrame,
) -> None:
    coverage = daily_coverage(four_bike_positions)
    inventory = midnight_inventory(four_bike_positions)

    inventory_by_day = dict(
        inventory.group_by("day").agg(pl.col("bikes").sum()).iter_rows()
    )
    for day, located in coverage.select("day", "bikes_located").iter_rows():
        assert located == inventory_by_day.get(day, 0)


# long_trip_bike_days tests
def test_long_trip_bike_days_keeps_only_days_after_a_long_trip() -> None:
    long_minutes = LONG_TRIP_REPORT_DAYS * 1440
    # Bike 1's trip is exactly the threshold, bike 2's is a minute under it.
    # The function asserts TRIP_SCHEMA exactly, so drop the minute columns.
    trips = make_trips(
        [
            (1, 1, 0, long_minutes, 9, 1),
            (2, 2, 0, long_minutes - 1, 9, 2),
        ]
    ).select(TRIP_SCHEMA.names())
    # Bike 1 is located on two days after its long trip, so days are counted, not
    # bikes.
    positions = make_positions(
        [(1, 0, 1, "located"), (1, 1, 1, "located"), (2, 0, 2, "located")]
    ).with_columns(last_trip_id=pl.Series([1, 1, 2], dtype=pl.Int64))

    assert long_trip_bike_days(positions, trips) == 2
