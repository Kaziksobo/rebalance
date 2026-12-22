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

# Most files use ISO format, but a files 401-404 use dd/mm/yyyy,
# so both formats are tried.
DATE_FORMATS = ("%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M")

CLOCK_CHANGE_SECONDS = 3600
CLOCK_CHANGE_TOLERANCE_SECONDS = 120

TRIP_SCHEMA = pl.Schema(
    {
        "trip_id": pl.Int64,  # Unique trip ID
        "start_time": pl.Datetime("us"),  # Trip start datetime down to the minute
        # Trip end datetime down to the minute, can be before
        # start_time if clock change issue.
        "end_time": pl.Datetime("us"),
        "start_station_id": pl.String,  # Cleaned 6-character zero-padded string.
        "end_station_id": pl.String,  # Cleaned 6-character zero-padded string.
        "bike_id": pl.Int32,  # Bike identifier; the same bike appears on many trips
        # Closed set of the two bike model values, fails loudly on unexpected value
        "bike_model": pl.Enum(["CLASSIC", "PBSC_EBIKE"]),
        # # Total duration in milliseconds, int64 as 71 trips in file 421 exceed Int32
        "duration_ms": pl.Int64,
    }
)

RAW_TO_TRIP: dict[str, str] = {
    "Number": "trip_id",
    "Start date": "start_time",
    "End date": "end_time",
    "Start station number": "start_station_id",
    "End station number": "end_station_id",
    "Bike number": "bike_id",
    "Bike model": "bike_model",
    "Total duration (ms)": "duration_ms",
}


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
            counted before the time checks, so it can include rows
            later dropped by check_times.
    """

    file_name: str
    rows_read: int
    rows_kept: int
    rows_dropped: int
    rows_cleaned: int


# Log has one row per change.
# Repairs(padded or trimmed) are logged only for rows that are kept
# A dropped row get's a single line with column="row"
CHANGES_SCHEMA = pl.Schema(
    {
        "file_name": pl.String,
        "trip_id": pl.Int64,
        "column": pl.Enum(["start_station_id", "end_station_id", "row", "bike_model"]),
        # old_value contains the value before the change. For row drops, the format
        # depends on the stage: all TRIP_SCHEMA columns joined by "|" (raw strings,
        # in TRIP_SCHEMA order) for station/missing-value drops, and
        # start|end|duration_ms for time drops.
        "old_value": pl.String,
        "new_value": pl.String,  # The repaired value, or null for drops.
        "action": pl.Enum(["padded", "trimmed", "dropped", "relabelled"]),
        "reason": pl.Enum(
            [
                "unknown_station_id",
                "missing_value",
                "start_after_end",
                "non_positive_duration",
            ]
        ),  # Why a row was dropped, null for repairs
    }
)

# These six are in the e-bike ID range but have some trips labelled CLASSIC.
MISLABELLED_EBIKE_IDS = (
    62308,
    62309,
    62524,
    62598,
    62732,
    62737,
)


# Dev/test split:
# Label per calendar day, with the rule set in the split task.
Split = Literal["dev", "test"]
