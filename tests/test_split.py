from datetime import date

import polars as pl
import pytest

from rebalance.split import SPLIT_SCHEMA, build_split


@pytest.fixture(scope="module")
def split() -> pl.DataFrame:
    return build_split()


def role_on(split: pl.DataFrame, day: date) -> str:
    return split.filter(pl.col("date") == day)["role"].item()


def test_split_has_the_split_schema(split: pl.DataFrame) -> None:
    assert split.schema == SPLIT_SCHEMA


# The counts are entered by hand: 60 + 809 + 7 + 363 + 7 = 1246 days in the window.
@pytest.mark.parametrize(
    ("role", "count"),
    [
        pytest.param("warmup", 60, id="warmup"),
        pytest.param("dev", 809, id="dev"),
        pytest.param("gap", 7, id="gap"),
        pytest.param("test", 363, id="test"),
        pytest.param("excluded", 7, id="excluded"),
    ],
)
def test_role_counts(split: pl.DataFrame, role: str, count: int) -> None:
    assert split.filter(pl.col("role") == role).height == count


@pytest.mark.parametrize(
    ("day", "role"),
    [
        pytest.param(date(2023, 3, 2), "warmup", id="last_warmup_day"),
        pytest.param(date(2023, 3, 3), "dev", id="first_dev_day"),
        pytest.param(date(2025, 5, 24), "dev", id="last_dev_day"),
        pytest.param(date(2025, 5, 25), "gap", id="first_gap_day"),
        pytest.param(date(2025, 6, 1), "test", id="first_test_day"),
        pytest.param(date(2025, 10, 26), "excluded", id="clock_change_day"),
    ],
)
def test_role_on_boundary_days(split: pl.DataFrame, day: date, role: str) -> None:
    assert role_on(split, day) == role
