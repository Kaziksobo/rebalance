"""Assign every day in the study window a role in the warmup, dev, gap, test split.

Each day from WINDOW_START up to WINDOW_END gets one role (SPLIT_SCHEMA): warmup, dev,
gap or test by date, or excluded if it is a clock change day (CLOCK_CHANGE_DATES). The
role boundaries are the DEV_START, GAP_START and TEST_START constants in this module.
"""

from datetime import date
from typing import Literal, get_args

import polars as pl

WINDOW_START: date = date(2023, 1, 2)
WINDOW_END: date = date(2026, 6, 1)
DEV_START: date = date(2023, 3, 3)
GAP_START: date = date(2025, 5, 25)
TEST_START: date = date(2025, 6, 1)

CLOCK_CHANGE_DATES: tuple[date, ...] = (
    date(2023, 3, 26),
    date(2023, 10, 29),
    date(2024, 3, 31),
    date(2024, 10, 27),
    date(2025, 3, 30),
    date(2025, 10, 26),
    date(2026, 3, 29),
)

Role = Literal["warmup", "dev", "gap", "test", "excluded"]

SPLIT_SCHEMA = pl.Schema(
    {
        "date": pl.Date,
        "role": pl.Enum(get_args(Role)),
    }
)


def build_split() -> pl.DataFrame:
    """Build a DataFrame assigning every day in the study window a role.

    The window runs from WINDOW_START up to, but not including, WINDOW_END. Days in
    CLOCK_CHANGE_DATES are always "excluded". The remaining days are assigned by date:
    "warmup" before DEV_START, "dev" before GAP_START, "gap" before TEST_START, and
    "test" from TEST_START onwards.

    Returns:
        pl.DataFrame: A DataFrame with the SPLIT_SCHEMA, with one row per day.
    """
    df = pl.DataFrame(
        {"date": pl.date_range(WINDOW_START, WINDOW_END, closed="left", eager=True)}
    )

    df = df.with_columns(
        pl.when(pl.col("date").is_in(CLOCK_CHANGE_DATES))
        .then(pl.lit("excluded"))
        .when(pl.col("date") < DEV_START)
        .then(pl.lit("warmup"))
        .when(pl.col("date") < GAP_START)
        .then(pl.lit("dev"))
        .when(pl.col("date") < TEST_START)
        .then(pl.lit("gap"))
        .otherwise(pl.lit("test"))
        .alias("role")
    )

    df = df.cast(SPLIT_SCHEMA)

    assert df.height == (WINDOW_END - WINDOW_START).days, (
        f"Expected {WINDOW_END - WINDOW_START} rows, got {df.height}"
    )

    assert df.filter(pl.col("date").is_in(CLOCK_CHANGE_DATES)).height == len(
        CLOCK_CHANGE_DATES
    ), "Some clock change dates are outside the window"

    return df
