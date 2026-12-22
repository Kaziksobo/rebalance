"""Build the station dock capacity tables from the live logger feed.

The steps, run by scripts/build_station_capacity.py: pick the log files not yet
processed, parse each successful poll into one StationRow per station, group those
into the daily table (one row per station per UTC day), then collapse the daily
table into the station table (one row per station). If the station's NbDocks isn't
constant, the largest value seen is taken as the station's capacity.
"""

import gzip
import json
from datetime import date
from pathlib import Path

import polars as pl

from rebalance.stations.schema import (
    DOCKS_KEY,
    STATION_ID_KEY,
    StationRow,
)


def parse_log_line(line: str) -> list[StationRow]:
    """Parse one line of the log file into a list of StationRow.

    Returns an empty list when payload_ok is False. A station missing its
    TerminalName or NbDocks is skipped, and the rest of the line is still parsed.

    Args:
        line (str): One line of the log file.

    Returns:
        list[StationRow]: One StationRow per complete station in the line's payload.
    """
    data = json.loads(line)

    if not data["payload_ok"]:
        return []

    stations = json.loads(data["payload"])

    rows: list[StationRow] = []
    day = date.fromisoformat(data["fetched_at"][:10])  # YYYY-MM-DD from fetched_at
    for station in stations:
        properties: dict[str, str] = {
            item["key"]: item["value"] for item in station["additionalProperties"]
        }
        station_id: str | None = properties.get(STATION_ID_KEY)
        docks: str | None = properties.get(DOCKS_KEY)

        # TfL sometimes returns a partial or empty record for a station in a poll
        if station_id is None or docks is None:
            continue

        rows.append(
            StationRow(
                day=day,
                station_id=station_id,
                docks=int(docks),
            )
        )

    return rows


def build_daily_table(parsed_rows: list[StationRow]) -> pl.DataFrame:
    """Build the daily table from a list of StationRow.

    The rows are from one log file, so the result covers that file's day.

    Args:
        parsed_rows (list[StationRow]): One row per station per poll in that file.

    Returns:
        pl.DataFrame: The daily table, one row per station per day.
            Matches the DAILY_SCHEMA.
    """
    input_schema = pl.Schema(
        {
            "day": pl.Date,
            "station_id": pl.String,
            "docks": pl.Int32,
        }
    )
    df = pl.DataFrame(parsed_rows, schema=input_schema, orient="row")

    daily_table = (
        df.group_by(["day", "station_id"])
        .agg(
            [
                pl.len().cast(pl.Int32).alias("n_snapshots"),
                pl.min("docks").alias("min_docks"),
                pl.max("docks").alias("max_docks"),
            ]
        )
        .sort(["day", "station_id"])
    )

    return daily_table


def file_day(path: Path) -> date:
    """Return the date encoded at the start of a log filename."""
    return date.fromisoformat(path.name[:10])


def files_to_process(
    days_already_processed: set[date], log_files: list[Path]
) -> list[Path]:
    """Decide which log files to process, based on which days have already been seen.

    Files to be processed are every file whose day isn't in the table yet, plus the
    newest day that is (as the file may have only been partial when it was last read).

    If no days have been processed yet, all files are returned.

    Args:
        days_already_processed (set[date]): The set of days that have already been
            processed, from the daily table.
        log_files (list[Path]): The list of log files to consider,
            sorted by name (oldest first).

    Returns:
        list[Path]: The list of log files to process.
    """
    if not days_already_processed:
        return log_files

    newest_day = max(days_already_processed)

    files_to_keep = [
        path
        for path in log_files
        if file_day(path) not in days_already_processed or file_day(path) == newest_day
    ]

    return files_to_keep


def parse_log_file(path: Path) -> list[StationRow]:
    """Parse one log file into a list of StationRow.

    Opens the gz, calls parse_log_line on each line and collects the rows.

    Args:
        path (Path): The path to the log file.

    Returns:
        list[StationRow]: One row per station per poll in that file.
    """
    rows: list[StationRow] = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            rows.extend(parse_log_line(line))
    return rows


def build_station_table(daily_table: pl.DataFrame) -> pl.DataFrame:
    """Build the station table from the daily table.

    A station's capacity is the largest max_docks seen on any day. Dips below the
    normal value (such as the feed reporting 0 docks) are transient, so the largest
    daily maximum is taken as the capacity.

    Args:
        daily_table (pl.DataFrame): The daily table, one row per station per day.

    Returns:
        pl.DataFrame: The station table, one row per station.
            Matches the STATION_SCHEMA.
    """
    return (
        daily_table.group_by("station_id")
        .agg(pl.max("max_docks").alias("docks"))
        .sort("station_id")
    )
