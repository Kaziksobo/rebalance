"""Place every bike at each midnight, then count the inventory and the coverage.

For each day, a bike sits at the end station of its last trip starting before 00:00,
or is in transit, stale, or not yet seen if it can't be placed (BIKE_POSITION_SCHEMA).
Counting those positions per station gives the midnight inventory
(MIDNIGHT_INVENTORY_SCHEMA), and per status gives the daily coverage
(DAILY_COVERAGE_SCHEMA). The placement rules and the stale cutoff are in schema.py.
"""

from collections.abc import Sequence
from datetime import date

import polars as pl

from rebalance.chains.schema import (
    BIKE_POSITION_SCHEMA,
    BIKE_STATUS,
    DAILY_COVERAGE_SCHEMA,
    EPOCH,
    LONG_TRIP_REPORT_DAYS,
    MIDNIGHT_INVENTORY_SCHEMA,
    STALE_AFTER_DAYS,
)
from rebalance.trips.schema import TRIP_SCHEMA


def bike_positions(
    trips: pl.DataFrame, days: Sequence[date], stale_after_days: int = STALE_AFTER_DAYS
) -> pl.DataFrame:
    """Build a DataFrame of bike positions from a DataFrame of trips.

    Args:
        trips (pl.DataFrame): A DataFrame with the TRIP_SCHEMA, with minutes added.
        days (Sequence[date]): A sequence of dates to build the inventory for.
        stale_after_days (int): The number of days after which a bike is
            considered stale.

    Returns:
        pl.DataFrame: A DataFrame with the BIKE_POSITION_SCHEMA.
    """
    expected_schema = pl.Schema(
        {**TRIP_SCHEMA, "start_minute": pl.Int32, "end_minute": pl.Int32}
    )
    assert trips.schema == expected_schema, (
        "Input trips DataFrame does not match the expected schema"
    )

    bikes = trips.select("bike_id").unique()
    day_frame = pl.DataFrame(
        {"day": sorted(set(days))}, schema={"day": pl.Date}
    ).with_columns(
        day_minute=((pl.col("day") - pl.lit(EPOCH.date())).dt.total_days() * 1440).cast(
            pl.Int32
        )
    )

    grid = bikes.join(day_frame, how="cross").sort("day_minute")

    positions = grid.join_asof(
        trips.sort(["start_minute", "trip_id"]).select(
            "bike_id", "trip_id", "start_minute", "end_minute", "end_station_id"
        ),
        left_on="day_minute",
        right_on="start_minute",
        by="bike_id",
        strategy="backward",
        allow_exact_matches=False,
        # Both sides are sorted by their asof key above. Polars can't verify that
        # when `by` is given, and warns on every call, so skip the check.
        check_sortedness=False,
    )

    stale_cutoff_minutes = stale_after_days * 1440
    result = (
        positions.with_columns(
            pl.when(pl.col("trip_id").is_null())
            .then(pl.lit("not_yet_seen"))
            .when(pl.col("end_minute") > pl.col("day_minute"))
            .then(pl.lit("in_transit"))
            .when(pl.col("day_minute") - pl.col("end_minute") > stale_cutoff_minutes)
            .then(pl.lit("stale"))
            .otherwise(pl.lit("located"))
            .cast(BIKE_STATUS)
            .alias("status")
        )
        .with_columns(
            pl.when(pl.col("status").is_in(["located", "stale"]))
            .then(pl.col("end_station_id"))
            .otherwise(None)
            .alias("station_id")
        )
        .rename({"trip_id": "last_trip_id"})
        .select(list(BIKE_POSITION_SCHEMA))
        .sort(["day", "bike_id"])
    )
    assert result.schema == BIKE_POSITION_SCHEMA
    return result


def midnight_inventory(positions: pl.DataFrame) -> pl.DataFrame:
    """Build a DataFrame of midnight inventory from a DataFrame of bike positions.

    Only rows with at least one bike are returned. A missing
    ``(day, station_id)`` pair means that the bike count is zero.

    Args:
        positions (pl.DataFrame): A DataFrame with the BIKE_POSITION_SCHEMA.

    Returns:
        pl.DataFrame: A DataFrame with the MIDNIGHT_INVENTORY_SCHEMA.
    """
    assert positions.schema == BIKE_POSITION_SCHEMA, (
        "Input positions DataFrame does not match the expected schema"
    )

    if positions.is_empty():
        return pl.DataFrame(schema=MIDNIGHT_INVENTORY_SCHEMA)

    inventory = (
        positions.filter(pl.col("status") == "located")
        .group_by(["day", "station_id"])
        .agg(pl.len().cast(pl.Int32).alias("bikes"))
        .select(list(MIDNIGHT_INVENTORY_SCHEMA))
        .sort(["day", "station_id"])
    )
    assert inventory.schema == MIDNIGHT_INVENTORY_SCHEMA
    return inventory


def daily_coverage(positions: pl.DataFrame) -> pl.DataFrame:
    """Build a DataFrame of daily coverage from a DataFrame of bike positions.

    Args:
        positions (pl.DataFrame): A DataFrame with the BIKE_POSITION_SCHEMA.

    Returns:
        pl.DataFrame: A DataFrame with the DAILY_COVERAGE_SCHEMA.
    """
    assert positions.schema == BIKE_POSITION_SCHEMA, (
        "Input positions DataFrame does not match the expected schema"
    )

    if positions.is_empty():
        return pl.DataFrame(schema=DAILY_COVERAGE_SCHEMA)

    coverage = (
        positions.group_by("day")
        .agg(
            bikes_located=(pl.col("status") == "located").sum().cast(pl.Int32),
            bikes_in_transit=(pl.col("status") == "in_transit").sum().cast(pl.Int32),
            bikes_not_yet_seen=(pl.col("status") == "not_yet_seen")
            .sum()
            .cast(pl.Int32),
            bikes_stale=(pl.col("status") == "stale").sum().cast(pl.Int32),
        )
        .select(list(DAILY_COVERAGE_SCHEMA))
        .sort("day")
    )

    assert coverage.schema == DAILY_COVERAGE_SCHEMA, (
        "Output coverage DataFrame does not match the expected schema"
    )
    return coverage


def long_trip_bike_days(positions: pl.DataFrame, trips: pl.DataFrame) -> int:
    """Find bike days with long trips.

    The bike days are the days when a bike is located at midnight,
    and the long trips are those with duration at least LONG_TRIP_REPORT_DAYS.

    Args:
        positions (pl.DataFrame): A DataFrame with the BIKE_POSITION_SCHEMA.
        trips (pl.DataFrame): A DataFrame with the TRIP_SCHEMA.

    Returns:
        int: The number of bike days with long trips.
    """
    assert positions.schema == BIKE_POSITION_SCHEMA, (
        "Input positions DataFrame does not match the expected schema"
    )
    assert trips.schema == TRIP_SCHEMA, (
        "Input trips DataFrame does not match the expected schema"
    )

    located_positions = positions.filter(pl.col("status") == "located")

    long_trip_bike_days = located_positions.join(
        trips.filter(
            pl.col("duration_ms") >= LONG_TRIP_REPORT_DAYS * 24 * 60 * 60 * 1000
        ).select(pl.col("trip_id").alias("last_trip_id")),
        on="last_trip_id",
        how="semi",
    )

    return long_trip_bike_days.height
