"""Load the raw trip CSVs into one typed DataFrame plus two reports.

Turns the 95 raw CSV files into a single frame that matches TRIP_SCHEMA, a
per-file report (one PerFileReportRow per CSV) and a changes report (one row
per repaired or dropped record, using CHANGES_SCHEMA).

Each file goes through load_file() in this order:
    1. read everything as strings and check the header
    2. select and rename columns
    3. clean() station IDs and drop invalid rows
    4. parse datetimes
    5. cast to TRIP_SCHEMA
    6. check for nulls, then check_times() for bad time ranges
    7. fix_bike_model() relabels CLASSIC trips of known e-bikes as PBSC_EBIKE

clean() runs on strings, before the cast, because the raw files contain empty
end dates. Casting first would turn those into nulls and lose the original
value; on strings they are caught as "missing_value" drops and logged with the
full raw row.

load_trips() returns (trips, per_file_report, changes_report). Invariants:
    - trip_id is unique across the combined frame (checked, raises otherwise)
    - for every file, rows_kept + rows_dropped == rows_read

This module only loads and reports; it does not write anything to disk
(scripts/load_trips.py does that) and it does not split the data yet.

Timestamps are naive London clock time, with no timezone attached. Around DST
changes, their difference can disagree with the actual elapsed time. check_times()
accounts for the configured one-hour clock-change offset (within its configured
tolerance) when checking start-after-end rows; use duration_ms for elapsed time.
"""

from pathlib import Path

import polars as pl

from rebalance.trips.schema import (
    CHANGES_SCHEMA,
    CLOCK_CHANGE_SECONDS,
    CLOCK_CHANGE_TOLERANCE_SECONDS,
    DATE_FORMATS,
    MISLABELLED_EBIKE_IDS,
    RAW_COLUMNS,
    RAW_TO_TRIP,
    TRIP_SCHEMA,
    PerFileReportRow,
)

STATION_COLUMNS = ("start_station_id", "end_station_id")


def fix_bike_model(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Relabel CLASSIC trips of known e-bikes as PBSC_EBIKE.

    The bikes in MISLABELLED_EBIKE_IDS are in the e-bike ID range but have some
    trips labelled CLASSIC. The check is done after check_times(), so only rows
    that are kept are relabelled and logged. The frame is already typed, and
    bike_model keeps its enum dtype.

    Args:
        df (pl.DataFrame): DataFrame typed to TRIP_SCHEMA.

    Returns:
        pl.DataFrame: DataFrame with the same schema, with the models fixed.
        pl.DataFrame: DataFrame containing the relabels, one row each.
    """
    model_dtype = TRIP_SCHEMA["bike_model"]
    mislabelled = pl.col("bike_id").is_in(MISLABELLED_EBIKE_IDS) & (
        pl.col("bike_model") == "CLASSIC"
    )

    changes_report = df.filter(mislabelled).select(
        pl.col("trip_id").cast(pl.Int64),
        pl.lit("bike_model").alias("column"),
        pl.lit("CLASSIC").alias("old_value"),
        pl.lit("PBSC_EBIKE").alias("new_value"),
        pl.lit("relabelled").alias("action"),
        pl.lit(None, dtype=pl.String).alias("reason"),
    )

    df = df.with_columns(
        pl.when(mislabelled)
        .then(pl.lit("PBSC_EBIKE").cast(model_dtype))
        .otherwise(pl.col("bike_model"))
        .alias("bike_model")
    )

    return df, changes_report


def load_file(
    file_path: Path, known_station_id_set: set[str]
) -> tuple[pl.DataFrame, PerFileReportRow, pl.DataFrame]:
    """Read a trip csv file and return a DataFrame with the cleaned data.

    Order:
    1. Read and check header
    2. Select and rename columns
    3. Clean station IDs and drop invalid rows
    4. Parse datetimes
    5. Cast to TRIP_SCHEMA
    6. Check for nulls in required columns
    7. Check that start_time <= end_time and duration > 0
    8. Relabel CLASSIC trips of known e-bikes as PBSC_EBIKE
    9. Build changes report and per-file row

    Args:
        file_path (Path): Path to the CSV file to read.
        known_station_id_set (set[str]): Set of known station IDs to validate against.

    Returns:
        pl.DataFrame: DataFrame containing the cleaned data from the CSV file.
        PerFileReportRow: Report row containing information about the file.
        pl.DataFrame: DataFrame containing the changes made during cleaning.

    Raises:
        ValueError: If the columns in the CSV file do not match RAW_COLUMNS,
            or if there are null values in required columns after processing,
            or if the schema does not match TRIP_SCHEMA after processing.
    """
    raw_df = pl.read_csv(source=file_path, has_header=True, infer_schema=False)
    if set(raw_df.columns) != set(RAW_COLUMNS):
        raise ValueError(
            f"Columns in {file_path} do not match expected RAW_COLUMNS. "
            f"Found: {raw_df.columns}, Expected: {RAW_COLUMNS}"
        )

    parsed_df = raw_df.select(list(RAW_TO_TRIP)).rename(RAW_TO_TRIP)

    cleaned_df, changes_report, rows_cleaned = clean(parsed_df, known_station_id_set)

    def parse_datetime(column: str) -> pl.Expr:
        return pl.coalesce(
            [
                pl.col(column).str.to_datetime(date_format, strict=False)
                for date_format in DATE_FORMATS
            ]
        )

    cleaned_df = cleaned_df.with_columns(
        parse_datetime("start_time"),
        parse_datetime("end_time"),
    )

    cleaned_df = cleaned_df.cast(TRIP_SCHEMA)

    null_columns = [
        column
        for column, null_count in cleaned_df.null_count().row(0, named=True).items()
        if null_count > 0
    ]
    if null_columns:
        raise ValueError(
            "Null values found in required columns "
            f"after processing {file_path}: {null_columns}"
        )

    assert cleaned_df.schema == TRIP_SCHEMA, (
        f"Schema mismatch after processing {file_path}"
    )

    cleaned_df, time_changes_report = check_times(cleaned_df)

    assert cleaned_df.schema == TRIP_SCHEMA, (
        f"Schema mismatch after time checks for {file_path}"
    )

    cleaned_df, model_changes_report = fix_bike_model(cleaned_df)

    assert cleaned_df.schema == TRIP_SCHEMA, (
        f"Schema mismatch after bike model fix for {file_path}"
    )

    changes_report = pl.concat(
        [changes_report, time_changes_report, model_changes_report], rechunk=True
    )

    changes_report = (
        changes_report.with_columns(file_name=pl.lit(file_path.name))
        .select(CHANGES_SCHEMA.names())
        .cast(CHANGES_SCHEMA)
    )

    assert changes_report.schema == CHANGES_SCHEMA, (
        f"Schema mismatch for changes report after processing {file_path}"
    )

    per_file_report_row = PerFileReportRow(
        file_name=file_path.name,
        rows_read=raw_df.height,
        rows_kept=cleaned_df.height,
        rows_dropped=raw_df.height - cleaned_df.height,
        rows_cleaned=rows_cleaned,
    )

    return cleaned_df, per_file_report_row, changes_report


def clean(
    df: pl.DataFrame, known_station_id_set: set[str]
) -> tuple[pl.DataFrame, pl.DataFrame, int]:
    """Clean the DataFrame by fixing station IDs and dropping invalid rows.

    Station ID cleaning rules:
    - Trim junk suffix by length (regex alternation alone is ambiguous for IDs
      ending in 4): 7 or 9 chars -> strip "444"; 10 chars -> strip
      "4444", "old2" or "_old"; any other length > 6 is left alone and
      dropped by the known-ID check
    - If a station or time value is null or empty, drop the row with reason
        "missing_value"
    - Then left-pad with zeros to 6 chars
    - Result must be in the set of known station IDs
    - If not, drop the row and log the reason

    Args:
        df (pl.DataFrame): DataFrame containing csv data with correctly named columns
            but still all strings.
        known_station_id_set (set[str]): Set of known station IDs to validate against.

    Returns:
        pl.DataFrame: DataFrame containing the cleaned data from the CSV file.
            Returned frame is still all strings.
        pl.DataFrame: DataFrame containing changes made during cleaning.
        int: counts kept rows where at least one station ID was repaired,
            before time checks.
    """
    df = df.fill_null("")
    # Captured before any helper columns (_fixed, _changed, drop_reason) are added.
    required_columns = df.columns

    def repaired(column: str) -> pl.Expr:
        col = pl.col(column)
        length = col.str.len_chars()
        return (
            # 7 or 9 chars: a "444" suffix was appended
            pl.when(length.is_in([7, 9]))
            .then(col.str.replace(r"444$", ""))
            # 10 chars: a 4-character suffix was appended
            .when(length == 10)
            .then(col.str.replace(r"(4444|old2|_old)$", ""))
            .otherwise(col)
            .str.zfill(6)
        )

    df = df.with_columns(*[repaired(c).alias(f"{c}_fixed") for c in STATION_COLUMNS])

    any_empty = pl.any_horizontal([pl.col(c) == "" for c in required_columns])
    unknown_either = pl.any_horizontal(
        [~pl.col(f"{c}_fixed").is_in(known_station_id_set) for c in STATION_COLUMNS]
    )
    drop_reason = (
        pl.when(any_empty)
        .then(pl.lit("missing_value"))
        .when(unknown_either)
        .then(pl.lit("unknown_station_id"))
        .alias("drop_reason")
    )

    df = df.with_columns(
        *[
            (pl.col(c) != pl.col(f"{c}_fixed")).alias(f"{c}_changed")
            for c in STATION_COLUMNS
        ],
        drop_reason,
    )

    dropped = df.filter(pl.col("drop_reason").is_not_null())
    kept = df.filter(pl.col("drop_reason").is_null())

    rows_cleaned = kept.filter(
        pl.any_horizontal([pl.col(f"{c}_changed") for c in STATION_COLUMNS])
    ).height

    fixed_pieces = [
        kept.filter(pl.col(f"{c}_changed")).select(
            pl.col("trip_id").cast(pl.Int64),
            pl.lit(c).alias("column"),
            pl.col(c).alias("old_value"),
            pl.col(f"{c}_fixed").alias("new_value"),
            pl.when(pl.col(c).str.len_chars() < 6)
            .then(pl.lit("padded"))
            .otherwise(pl.lit("trimmed"))
            .alias("action"),
            pl.lit(None, dtype=pl.String).alias("reason"),
        )
        for c in STATION_COLUMNS
    ]

    dropped_pieces = dropped.select(
        # Non-strict: a dropped row may have an empty trip_id
        pl.col("trip_id").cast(pl.Int64, strict=False),
        pl.lit("row").alias("column"),
        pl.concat_str([pl.col(c) for c in required_columns], separator="|").alias(
            "old_value"
        ),
        pl.lit(None, dtype=pl.String).alias("new_value"),
        pl.lit("dropped").alias("action"),
        pl.col("drop_reason").alias("reason"),
    )

    changes_report = pl.concat([*fixed_pieces, dropped_pieces], rechunk=True)

    # Kept tidying:
    kept = kept.drop(STATION_COLUMNS)
    kept = kept.rename({f"{c}_fixed": c for c in STATION_COLUMNS})
    kept = kept.drop([f"{c}_changed" for c in STATION_COLUMNS] + ["drop_reason"])
    kept = kept.select(TRIP_SCHEMA.names())

    return kept, changes_report, rows_cleaned


def check_times(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Drop start-after-end rows not explained by a clock change, and bad durations.

    The check is done after parsing datetimes and casting to TRIP_SCHEMA, so the
    DataFrame is already typed. The check is done after cleaning station IDs, so
    the changes report can include any station ID repairs.

    A start-after-end row is retained when duration_ms/1000 minus the naive
    end_time/start_time difference is within CLOCK_CHANGE_TOLERANCE_SECONDS of
    CLOCK_CHANGE_SECONDS. Otherwise it is dropped as "start_after_end". Rows
    with duration_ms <= 0 are dropped as "non_positive_duration" regardless
    of the clock-change check. This validates ranges; duration_ms remains the
    source for elapsed time across clock changes.

    Args:
        df (pl.DataFrame): DataFrame containing the cleaned data from the CSV file.

    Returns:
        pl.DataFrame: DataFrame containing the cleaned data from the CSV file.
        pl.DataFrame: DataFrame containing changes made during cleaning.
    """
    explained = (
        pl.col("duration_ms") / 1000
        - (pl.col("end_time") - pl.col("start_time")).dt.total_seconds()
        - CLOCK_CHANGE_SECONDS
    ).abs() <= CLOCK_CHANGE_TOLERANCE_SECONDS
    time_issue = (
        pl.when((pl.col("start_time") > pl.col("end_time")) & ~explained)
        .then(pl.lit("start_after_end"))
        .when(pl.col("duration_ms") <= 0)
        .then(pl.lit("non_positive_duration"))
        .alias("reason")
    )

    df = df.with_columns(time_issue)

    dropped = df.filter(pl.col("reason").is_not_null())
    kept = df.filter(pl.col("reason").is_null())

    changes_report = dropped.select(
        pl.col("trip_id").cast(pl.Int64),
        pl.lit("row").alias("column"),
        pl.concat_str(
            [pl.col(c) for c in ["start_time", "end_time", "duration_ms"]],
            separator="|",
        ).alias("old_value"),
        pl.lit(None, dtype=pl.String).alias("new_value"),
        pl.lit("dropped").alias("action"),
        pl.col("reason"),
    )

    kept = kept.drop("reason")

    return kept, changes_report


def known_station_ids(files: list[Path]) -> set[str]:
    """Get the set of known station IDs from a list of CSV files.

    Args:
        files (list[Path]): List of paths to the CSV files.

    Returns:
        set[str]: Set of known station IDs.
    """
    columns = ["Start station number", "End station number"]
    frames = [
        pl.scan_csv(file, has_header=True, infer_schema=False).select(
            pl.col(c).alias("station_id")
        )
        for file in files
        for c in columns
    ]
    ids = (
        pl.concat(frames, how="vertical")
        .select(pl.col("station_id").str.strip_chars())
        .filter(pl.col("station_id").str.contains(r"^[0-9]{6}$"))
        .select(pl.col("station_id").unique())
        .collect()
    )
    return set(ids["station_id"].to_list())


def load_trips(
    folder: Path,
) -> tuple[pl.DataFrame, list[PerFileReportRow], pl.DataFrame]:
    """Loops over every CSV file in the folder, concatenating results.

    Trip files are looped over in file-number order, load_file() is called on each,
    and the resulting dataframes are concatenated into a single df.

    Args:
        folder (Path): Path to the folder containing the trip CSV files.

    Returns:
        pl.DataFrame: DataFrame containing the cleaned data
            from all CSV files in the folder.
        list[PerFileReportRow]: List of PerFileReportRow objects containing information
            about each file processed.
        pl.DataFrame: DataFrame containing all changes made during cleaning,
            using CHANGES_SCHEMA

    Raises:
        AssertionError: If the concatenated dataframe does not match TRIP_SCHEMA.
        ValueError: If there are duplicate trip_id values after concatenating all files.
    """
    file_list = sorted(folder.glob("*.csv"))
    known_station_id_set = known_station_ids(file_list)
    all_dfs: list[pl.DataFrame] = []
    all_per_file_report_rows: list[PerFileReportRow] = []
    all_changes_reports: list[pl.DataFrame] = []
    for file_path in file_list:
        df, per_file_report_row, changes_report = load_file(
            file_path, known_station_id_set
        )
        all_dfs.append(df)
        all_per_file_report_rows.append(per_file_report_row)
        all_changes_reports.append(changes_report)

    combined_df = pl.concat(all_dfs, rechunk=True)
    combined_changes = pl.concat(all_changes_reports, rechunk=True)

    assert combined_df.schema == TRIP_SCHEMA, (
        "Schema mismatch after concatenating all files"
    )

    if combined_df["trip_id"].n_unique() != combined_df.height:
        duplicate_trip_ids = combined_df.filter(pl.col("trip_id").is_duplicated())
        raise ValueError(
            f"{duplicate_trip_ids.height} rows with duplicate trip_id values "
            f"found after concatenating all files. First 5:\n"
            f"{duplicate_trip_ids.head()}"
        )

    return combined_df, all_per_file_report_rows, combined_changes
