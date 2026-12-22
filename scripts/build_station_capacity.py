import time
from collections.abc import Generator
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import polars as pl

from rebalance.paths import LIVE
from rebalance.stations.capacity import (
    build_daily_table,
    build_station_table,
    files_to_process,
    parse_log_file,
)
from rebalance.stations.schema import (
    DAILY_CAPACITIES_TABLE,
    DAILY_SCHEMA,
    STATION_CAPACITIES_TABLE,
    StationRow,
)


@contextmanager
def timed(name: str, timings: dict[str, float]) -> Generator[None]:
    start = time.perf_counter()
    yield
    timings[name] = time.perf_counter() - start
    print(f"{name}: {timings[name]:.1f}s")


def load_daily_table() -> pl.DataFrame:
    """Load the daily capacities table from disk.

    If the table doesn't exist, an empty one with correct schema is returned.

    Returns:
        pl.DataFrame: The daily capacities table.
    """
    try:
        return pl.read_parquet(DAILY_CAPACITIES_TABLE)
    except FileNotFoundError:
        return pl.DataFrame(schema=DAILY_SCHEMA)


def get_days_already_processed(daily_table: pl.DataFrame) -> set[date]:
    """Get the set of days that have already been processed.

    Args:
        daily_table (pl.DataFrame): The daily capacities table.

    Returns:
        set[date]: The set of days that have already been processed.
    """
    return set(daily_table["day"].to_list())


def write_daily_table(daily_table: pl.DataFrame) -> None:
    """Write the daily capacities table to disk.

    If the table doesn't exist, it will be created. If it does exist,
    it will be overwritten.

    Args:
        daily_table (pl.DataFrame): The daily capacities table.
    """
    daily_table.write_parquet(DAILY_CAPACITIES_TABLE, compression="snappy")


def collect_daily_tables(log_files: list[Path]) -> list[pl.DataFrame]:
    """Collect daily tables from log files.

    Args:
        log_files (list[Path]): The list of log files to process.

    Returns:
        list[pl.DataFrame]: The list of daily tables.
    """
    daily_tables: list[pl.DataFrame] = []
    for file in log_files:
        print(f"Processing {file.name}...")
        rows: list[StationRow] = parse_log_file(file)
        daily_table: pl.DataFrame = build_daily_table(rows)
        daily_tables.append(daily_table)
        print(f"Processed {len(rows)} rows from {file.name}.")
    return daily_tables


def combine_daily_tables(
    new_daily_tables: list[pl.DataFrame], current_daily_table: pl.DataFrame
) -> pl.DataFrame:
    """Combine new daily tables with the current daily table.

    Args:
        new_daily_tables (list[pl.DataFrame]): The list of new daily tables to combine.
        current_daily_table (pl.DataFrame): The current daily table to combine with.

    Returns:
        pl.DataFrame: The combined daily table.
    """
    if new_daily_tables:
        reread = pl.concat(new_daily_tables, how="vertical")
        reread_days = reread["day"].unique()
        current_daily_table = current_daily_table.filter(
            ~pl.col("day").is_in(reread_days.implode())
        )
        daily = pl.concat([current_daily_table, reread], how="vertical")
    else:
        daily = current_daily_table

    daily = daily.sort(["day", "station_id"])
    assert daily.schema == DAILY_SCHEMA, (
        "Daily table schema does not match DAILY_SCHEMA."
    )
    return daily


def count_varying_stations(daily_table: pl.DataFrame) -> int:
    """Count the stations whose max_docks differs between days.

    These are the stations where the largest daily maximum was chosen over
    other values, so the count is worth watching as logs are added.

    Args:
        daily_table (pl.DataFrame): The daily capacities table.

    Returns:
        int: The number of stations with more than one distinct daily max.
    """
    return (
        daily_table.group_by("station_id")
        .agg(
            (pl.min("max_docks") != pl.max("max_docks")).alias("varies"),
        )
        .filter(pl.col("varies"))
        .height
    )


def main() -> None:
    timings: dict[str, float] = {}

    with timed("load", timings):
        daily: pl.DataFrame = load_daily_table()
        days_processed: set[date] = get_days_already_processed(daily)

        log_files: list[Path] = sorted(LIVE.glob("*.jsonl.gz"))
        assert log_files, "No station log files found in the live directory."

        needed_files: list[Path] = files_to_process(days_processed, log_files)

    # Print how many files will be read and how many skipped
    print(
        f"Found {len(log_files)} log files, {len(needed_files)} to process, "
        f"{len(log_files) - len(needed_files)} skipped."
    )

    with timed("collect_daily_tables", timings):
        new_daily_tables: list[pl.DataFrame] = collect_daily_tables(needed_files)

    if needed_files:
        per_file = timings["collect_daily_tables"] / len(needed_files)
        print(f"collect_daily_tables per file: {per_file:.2f}s")

    with timed("combine_daily_tables", timings):
        daily = combine_daily_tables(new_daily_tables, daily)

    with timed("write_daily_table", timings):
        write_daily_table(daily)

    with timed("station_table", timings):
        station_table: pl.DataFrame = build_station_table(daily)
        station_table.write_parquet(STATION_CAPACITIES_TABLE, compression="snappy")

    varying_stations = count_varying_stations(daily)

    print(
        f"Daily table has {len(daily)} rows, covering {daily['day'].n_unique()} days."
    )
    print(f"Station table has {len(station_table)} rows.")
    print(f"Stations with a varying daily max: {varying_stations}")
    print(f"Total: {sum(timings.values()):.1f}s")


if __name__ == "__main__":
    main()
