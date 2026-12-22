"""Schemas and rules for bike chains, trip links and midnight inventory.

This module holds the types and the rules; the functions that use them are in
links.py (links, breaks, chains, report) and inventory.py (positions, inventory,
coverage).

Each consecutive pair of a bike's trips is exactly one of:
- consistent (the bike was docked at a station and its next trip started from that
    same station)
- a break (the bike was docked at one station and its next trip started from another,
    with no trips in between)
- an overlap (the next trip started before the previous one ended)

An overlap is specifically next_start < previous_end; equal minutes is consistent.
An overlap is not a break, so it is not in the break log or the gap classes. An
overlap does end the chain. Overlaps are counted, not logged row by row (revisit if
many are found).

Invariants:
- n_links == n_trips - n_bikes (a bike's first trip has no link)
- n_chains == n_bikes + n_breaks + n_overlaps

Time axis: minute columns are integer minutes since EPOCH, a naive local midnight
(2023-01-02), so minute // 1440 is the local calendar day. Clock changes repeat or
skip an hour of local time, so the 01:00 hour on the fall-back Sundays is unreliable,
and the seven clock-change nights are excluded from evaluation. In CHAIN_SCHEMA,
start_minute and end_minute are the first trip's start and the last trip's end.

The inventory and coverage rules are on MIDNIGHT_INVENTORY_SCHEMA and
DAILY_COVERAGE_SCHEMA.
"""

from datetime import datetime
from typing import Literal, NamedTuple, get_args

import polars as pl

from rebalance.trips.schema import TRIP_SCHEMA

EPOCH = datetime(2023, 1, 2)  # noqa: DTZ001  (naive local London time, like the trips)

CHAIN_SCHEMA = pl.Schema(
    {
        "chain_id": pl.Int64,
        "bike_id": pl.Int32,
        "first_trip_id": pl.Int64,
        "last_trip_id": pl.Int64,
        "n_trips": pl.Int32,
        "start_minute": pl.Int32,
        "end_minute": pl.Int32,
        "first_station_id": pl.String,
        "last_station_id": pl.String,
    }
)

GapClass = Literal["same_day", "overnight", "two_or_more_days"]
PairKind = Literal["consistent", "break", "overlap"]


class QualityReportRow(NamedTuple):
    """One row of the quality report: the pairs and breaks in one gap class.

    Attributes:
        gap_class (GapClass): The gap class this row counts.
        pairs (int): Consecutive trip pairs in this class, excluding overlaps.
        breaks (int): How many of those pairs are breaks.
    """

    gap_class: GapClass
    pairs: int
    breaks: int


class ModelReportRow(NamedTuple):
    """A row in the bike model report.

    Attributes:
        bike_model (str): The bike model.
        gap_class (GapClass): The gap class.
        pairs (int): The number of consecutive trip pairs in this gap class for
            this bike model.
        breaks (int): The number of breaks in this gap class for this bike model.
    """

    bike_model: str
    gap_class: GapClass
    pairs: int
    breaks: int


class SummaryReportRow(NamedTuple):
    """A row in the summary report.

    Attributes:
        n_trips (int): The total number of trips processed.
        n_bikes (int): The total number of unique bikes processed.
        n_pairs (int): The total number of consecutive trip pairs processed,
            including overlaps.
        n_overlaps (int): The total number of overlaps processed.
        n_breaks (int): The total number of breaks processed.
    """

    n_trips: int
    n_bikes: int
    n_pairs: int
    n_overlaps: int
    n_breaks: int


GAP_CLASS = pl.Enum(get_args(GapClass))

BREAK_SCHEMA = pl.Schema(
    {
        "bike_id": pl.Int32,
        "previous_trip_id": pl.Int64,
        "next_trip_id": pl.Int64,
        "parked_minute": pl.Int32,
        "taken_minute": pl.Int32,
        "from_station_id": pl.String,
        "to_station_id": pl.String,
        "gap_class": GAP_CLASS,
    }
)

# Midnight inventory, one row per (day, station_id). `bikes` counts the bikes whose
# last trip ended at that station at or before 00:00 on `day` and are not stale. A
# bike stays at its last-seen station until its next trip starts, because the
# overnight rebalancing move happens inside that break. Total bikes only; an
# e-bike split could be added later. bikes in transit at 00:00 aren't docked, so they
# aren't counted, and they appear in the coverage as in_transit
MIDNIGHT_INVENTORY_SCHEMA = pl.Schema(
    {"day": pl.Date, "station_id": pl.String, "bikes": pl.Int32}
)

# Applies only to docked bikes. in_transit has no age limit.
STALE_AFTER_DAYS = 22

# Trip length at which we count a bike's position as suspect in the quality report.
# After a trip 30 days long, the recorded end station matches the next start only about
# 15% of the time, against about 75% for comparable gaps.
LONG_TRIP_REPORT_DAYS = 30

# Daily coverage: how the fleet seen in the window splits on day.
# located: the last trip to start before midnight ended by midnight, within
# STALE_AFTER_DAYS.
# in_transit: that trip ends after midnight. This includes lost or serviced bikes on
# very long trips, by design.
# not_yet_seen: no trip had started before that midnight.
# stale: docked, but the last trip ended more than STALE_AFTER_DAYS ago.
# The invariant is located + in_transit + not_yet_seen + stale == n_bikes, and
# bikes_located equals the sum of the inventory's bikes for that day.
DAILY_COVERAGE_SCHEMA = pl.Schema(
    {
        "day": pl.Date,
        "bikes_located": pl.Int32,
        "bikes_in_transit": pl.Int32,
        "bikes_not_yet_seen": pl.Int32,
        "bikes_stale": pl.Int32,
    }
)

PAIR_KIND = pl.Enum(get_args(PairKind))

# Link between consecutive trips, one row per pair.
# The first trip of a bike has no link.
# gap_class is null for overlaps, which are not breaks.
TRIP_LINK_SCHEMA = pl.Schema(
    {
        "bike_id": pl.Int32,
        "previous_trip_id": pl.Int64,
        "next_trip_id": pl.Int64,
        "parked_minute": pl.Int32,
        "taken_minute": pl.Int32,
        "from_station_id": pl.String,
        "to_station_id": pl.String,
        "pair_kind": PAIR_KIND,
        "bike_model": TRIP_SCHEMA["bike_model"],
        "gap_class": GAP_CLASS,
    }
)

BikeStatus = Literal["located", "in_transit", "stale", "not_yet_seen"]
BIKE_STATUS = pl.Enum(get_args(BikeStatus))

# station_id is null for not_yet_seen and in_transit. Located and stale bikes are at the
# end station of their last trip.
# last_trip_id is the last trip to start before that midnight. It is null only for
# not_yet_seen, and it is non-null for in_transit, so the in-progress trip can be joined
# back to trips.
BIKE_POSITION_SCHEMA = pl.Schema(
    {
        "bike_id": pl.Int32,
        "day": pl.Date,
        "station_id": pl.String,
        "status": BIKE_STATUS,
        "last_trip_id": pl.Int64,
    }
)


def minutes_since_epoch(dt: datetime) -> int:
    """Convert a datetime to minutes since EPOCH.

    Args:
        dt (datetime): A datetime object.

    Returns:
        int: The number of minutes since EPOCH.
    """
    return int((dt - EPOCH).total_seconds() // 60)
