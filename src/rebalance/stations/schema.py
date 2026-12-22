"""Schemas for station dock capacity, built from the live logger feed.

The source is data/live/YYYY-MM-DD.jsonl.gz: one line per minute-long poll,
whose payload lists every station with its NbDocks (a string in the feed).
Stations are identified by the feed's TerminalName, which should match the trip
files' station IDs (checked in the capacity notebook). Not every TerminalName is
six digits.

Two tables, written by scripts/build_station_capacity.py:
- the daily table: one row per station per UTC day, with the number of
    snapshots and the smallest and largest NbDocks seen
- the station table: one row per station with its docks, written only while
    NbDocks is constant for every station

day is the UTC date of fetched_at, not London local time like the trips and the
midnight inventory, so don't join the two by day.
"""

from datetime import date
from typing import NamedTuple

import polars as pl

from rebalance.paths import INTERIM, PROCESSED

DAILY_CAPACITIES_TABLE = INTERIM / "daily_capacities.parquet"
STATION_CAPACITIES_TABLE = PROCESSED / "station_capacities.parquet"

DOCKS_KEY = "NbDocks"
STATION_ID_KEY = "TerminalName"

# One row per station per day, with the number of snapshots and min/max docks seen.
DAILY_SCHEMA = pl.Schema(
    {
        "day": pl.Date,
        "station_id": pl.String,
        "n_snapshots": pl.Int32,
        "min_docks": pl.Int32,
        "max_docks": pl.Int32,
    }
)

# One row per station, with its capacity.
# Only written once it is confirmed that the capacity is constant.
STATION_SCHEMA = pl.Schema(
    {
        "station_id": pl.String,
        "docks": pl.Int32,
    }
)


class StationRow(NamedTuple):
    """One station in one poll.

    Attributes:
        day (date): The UTC date of the poll's fetched_at.
        station_id (str): The feed's TerminalName.
        docks (int): The feed's NbDocks, the station's total docks.
    """

    day: date
    station_id: str
    docks: int
