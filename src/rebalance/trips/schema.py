"""Schema for the trips data.

This is used to validate the data after reading it from the raw CSV files, and
before writing it to Parquet. It defines the raw columns that are expected in
the CSV files, and the schema that the data should conform to after processing.

One row per trip, from TfL usage-stats files 2 Jan 2023 to 31 May 2026.
Timestamps are naive local clock time at minute resolution.
Station IDs are always 6-character zero-padded strings after cleaning.
trip_id is always unique.
"""

from typing import Literal, NamedTuple

import polars as pl

RAW_COLUMNS = (  # Order varies by file
    "Number",
    "Start date",
    "Start station number",
    "Start station",  # Ignored, as we have "Start station number" instead
    "End date",
    "End station number",
    "End station",  # Ignored, as we have "End station number" instead
    "Bike number",
    "Bike model",
    "Total duration",  # Ignored, as we have "Total duration (ms)" instead
    "Total duration (ms)",
)  # All columns are read as strings, and types are applied later

TRIP_SCHEMA = pl.Schema(
    {
        "trip_id": pl.Int64,  # Unique trip ID
        "start_time": pl.Datetime,  # Trip start datetime down to the minute
        "end_time": pl.Datetime,  # Trip end datetime down to the minute
        "start_station_id": pl.String,  # Cleaned 6-character zero-padded string.
        "end_station_id": pl.String,  # Cleaned 6-character zero-padded string.
        "bike_id": pl.Int32,  # Bike identifier; the same bike appears on many trips
        # Closed set of the two bike model values, fails loudly on unexpected value
        "bike_model": pl.Enum(["CLASSIC", "PBSC_EBIKE"]),
        "duration_ms": pl.Int32,  # Total duration in milliseconds
    }
)


# Loader report:
class PerFileReportRow(NamedTuple):
    """Represents a row in the per-file report.

    rows_kept + rows_dropped == rows_read

    Attributes:
        file_name (str): The name of the file being processed.
        rows_read (int): The number of rows read from the file.
        rows_kept (int): The number of rows kept after processing.
        rows_dropped (int): The number of rows dropped during processing.
        rows_cleaned (int): The number of rows with at least one station number changed.
    """

    file_name: str
    rows_read: int
    rows_kept: int
    rows_dropped: int
    rows_cleaned: int


class ChangesReportRow(NamedTuple):
    """Represents a row in the changes report.

    Either a station number was padded/trimmed, or a row was dropped.

    Attributes:
        file_name (str): The name of the file being processed.
        trip_id (int): The ID of the trip.
        column (Literal["start_station_id", "end_station_id"]):
            The name of the column that was changed.
        new_value (str): The new value of the column.
        old_value (str): The old value of the column.
        action (Literal["padded", "trimmed", "dropped"]):
            The action that was taken (e.g. padded, trimmed, dropped).
        reason (str): The reason for the change (only needed for dropped rows).
    """

    file_name: str
    trip_id: int
    column: Literal["start_station_id", "end_station_id"]
    new_value: str
    old_value: str
    action: Literal["padded", "trimmed", "dropped"]
    reason: str


# Dev/test split:
# Label per calendar day, with the rule set in the split task.
Split = Literal["dev", "test"]
