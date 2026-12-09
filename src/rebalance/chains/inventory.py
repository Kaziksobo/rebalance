"""Place every bike at each midnight, then count the inventory and the coverage.

For each day, a bike sits at the end station of its last trip ending by 00:00, or is
stale or not yet seen if it can't be placed (BIKE_POSITION_SCHEMA). Counting those
positions per station gives the midnight inventory (MIDNIGHT_INVENTORY_SCHEMA), and
per status gives the daily coverage (DAILY_COVERAGE_SCHEMA). The placement rules and
the stale cutoff are in schema.py.
"""

from collections.abc import Sequence
from datetime import date

import polars as pl

from rebalance.chains.schema import STALE_AFTER_DAYS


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
    raise NotImplementedError


def midnight_inventory(positions: pl.DataFrame) -> pl.DataFrame:
    """Build a DataFrame of midnight inventory from a DataFrame of bike positions.

    Args:
        positions (pl.DataFrame): A DataFrame with the BIKE_POSITION_SCHEMA.

    Returns:
        pl.DataFrame: A DataFrame with the MIDNIGHT_INVENTORY_SCHEMA.
    """
    raise NotImplementedError


def daily_coverage(positions: pl.DataFrame) -> pl.DataFrame:
    """Build a DataFrame of daily coverage from a DataFrame of bike positions.

    Args:
        positions (pl.DataFrame): A DataFrame with the BIKE_POSITION_SCHEMA.

    Returns:
        pl.DataFrame: A DataFrame with the DAILY_COVERAGE_SCHEMA.
    """
    raise NotImplementedError
