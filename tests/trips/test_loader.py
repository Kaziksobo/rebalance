import csv
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from rebalance.trips.loader import (
    check_times,
    clean,
    fix_bike_model,
    known_station_ids,
    load_file,
    load_trips,
)
from rebalance.trips.schema import (
    CHANGES_SCHEMA,
    MISLABELLED_EBIKE_IDS,
    RAW_COLUMNS,
    RAW_TO_TRIP,
    TRIP_SCHEMA,
)

KNOWN = {"002680", "000004"}  # Known station IDs for testing purposes
DEFAULT_ROW: dict[str, str] = {
    "Number": "1",
    "Start date": "2023-01-01 12:00",
    "End date": "2023-01-01 12:30",
    "Start station number": "002680",
    "Start station": "Station A",
    "End station number": "000004",
    "End station": "Station B",
    "Bike number": "12345",
    "Bike model": "CLASSIC",
    "Total duration": "0:30:00",
    "Total duration (ms)": "1800000",
}

# One valid typed row, keyed by the TRIP_SCHEMA names.
TYPED_DEFAULT_ROW: dict[str, Any] = {
    "trip_id": 1,
    "start_time": datetime(2023, 1, 1, 12, 0, tzinfo=UTC),
    "end_time": datetime(2023, 1, 1, 12, 30, tzinfo=UTC),
    "start_station_id": "002680",
    "end_station_id": "000004",
    "bike_id": 12345,
    "bike_model": "CLASSIC",
    "duration_ms": 1_800_000,
}


def _write_csv(
    file_path: Path,
    rows: list[dict[str, str]],
    columns: tuple[str, ...] = RAW_COLUMNS,
) -> Path:
    """Write rows (overrides on DEFAULT_ROW) to a CSV headed by `columns`.

    `columns` is widened to list[str]: DictWriter would otherwise infer its key
    type as the RAW_COLUMNS literals and reject plain dict[str, str] rows.
    """
    fieldnames: list[str] = list(columns)
    with file_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({**DEFAULT_ROW, **row} for row in rows)
    return file_path


def _parsed_df(rows: list[dict[str, str]]) -> pl.DataFrame:
    """Build the all-string frame that clean() takes, from raw-keyed overrides."""
    renamed = [
        {
            RAW_TO_TRIP[k]: v
            for k, v in {**DEFAULT_ROW, **row}.items()
            if k in RAW_TO_TRIP
        }
        for row in rows
    ]
    return pl.DataFrame(
        renamed, schema={name: pl.String for name in TRIP_SCHEMA.names()}
    )


def _typed_df(rows: list[dict[str, Any]]) -> pl.DataFrame:
    """Build a TRIP_SCHEMA frame for check_times, from typed overrides."""
    return pl.DataFrame(
        [{**TYPED_DEFAULT_ROW, **row} for row in rows], schema=TRIP_SCHEMA
    )


# clean tests
@pytest.mark.parametrize(
    ("raw", "expected_id", "expected_action", "expected_reason"),
    [
        pytest.param("002680", "002680", None, None, id="already-valid"),
        pytest.param("2680", "002680", "padded", None, id="short-padded"),
        pytest.param("2680444", "002680", "trimmed", None, id="7-char-444-suffix"),
        pytest.param("0004444", "000004", "trimmed", None, id="7-char-id-ending-in-4"),
        pytest.param("002680444", "002680", "trimmed", None, id="9-char-444-suffix"),
        pytest.param("0026804444", "002680", "trimmed", None, id="10-char-4444-suffix"),
        pytest.param("002680old2", "002680", "trimmed", None, id="10-char-old2-suffix"),
        pytest.param("002680_old", "002680", "trimmed", None, id="10-char-_old-suffix"),
        pytest.param("", None, "dropped", "missing_value", id="empty"),
        pytest.param(
            "999999", None, "dropped", "unknown_station_id", id="unknown-6-digit"
        ),
        pytest.param(
            "12345678", None, "dropped", "unknown_station_id", id="unknown-8-char"
        ),
    ],
)
def test_clean_station_id(
    raw: str,
    expected_id: str | None,
    expected_action: str | None,
    expected_reason: str | None,
) -> None:
    df = _parsed_df([{"Start station number": raw}])

    kept, changes, rows_cleaned = clean(df, KNOWN)

    if expected_id is None:
        assert kept.height == 0
    else:
        assert kept["start_station_id"].to_list() == [expected_id]

    if expected_action is None:
        assert changes.height == 0
    else:
        assert changes.height == 1
        assert changes["action"].to_list() == [expected_action]
        assert changes["reason"].to_list() == [expected_reason]

    if expected_action in ("padded", "trimmed"):
        assert rows_cleaned == 1
    else:
        assert rows_cleaned == 0


def test_clean_counts_row_once_when_both_stations_fixed() -> None:
    df = _parsed_df(
        [
            {
                "Start station number": "2680",
                "End station number": "0004444",
            }
        ]
    )

    kept, changes, rows_cleaned = clean(df, KNOWN)

    assert kept.height == 1
    assert changes.height == 2
    assert rows_cleaned == 1
    assert changes["column"].to_list() == ["start_station_id", "end_station_id"]
    assert changes["action"].to_list() == ["padded", "trimmed"]


def test_clean_logs_only_the_drop_when_fixable_start_has_unknown_end() -> None:
    df = _parsed_df(
        [
            {
                "Start station number": "2680",
                "End station number": "999999",
            }
        ]
    )

    kept, changes, rows_cleaned = clean(df, KNOWN)

    assert kept.height == 0
    assert rows_cleaned == 0
    assert changes["column"].to_list() == ["row"]
    assert changes["action"].to_list() == ["dropped"]
    assert changes["reason"].to_list() == ["unknown_station_id"]


def test_clean_drop_old_value_joins_all_trip_columns() -> None:
    df = _parsed_df([{"Start station number": "999999"}])

    _, changes, _ = clean(df, KNOWN)

    assert changes["old_value"].to_list() == [
        "1|2023-01-01 12:00|2023-01-01 12:30|999999|000004|12345|CLASSIC|1800000"
    ]


@pytest.mark.parametrize(
    "raw_column",
    ["Number", "Bike number", "Bike model", "Total duration (ms)"],
)
def test_clean_drops_row_with_empty_non_station_column(raw_column: str) -> None:
    df = _parsed_df([{raw_column: ""}])

    kept, changes, rows_cleaned = clean(df, KNOWN)

    assert kept.height == 0
    assert rows_cleaned == 0
    assert changes["action"].to_list() == ["dropped"]
    assert changes["reason"].to_list() == ["missing_value"]


# check_times tests
@pytest.mark.parametrize(
    ("offset", "duration_ms", "expected_reason"),
    [
        pytest.param(30, 1800000, None, id="valid"),
        # 1800000 ms with a -30 min gap would be a valid clock-change fall-back
        pytest.param(-30, 600000, "start_after_end", id="start-after-end"),
        pytest.param(30, 0, "non_positive_duration", id="zero-duration"),
        pytest.param(30, -1, "non_positive_duration", id="negative-duration"),
        pytest.param(0, 60000, None, id="start-equals-end-positive-duration"),
        pytest.param(-30, 0, "start_after_end", id="both-bad-start-after-end-wins"),
    ],
)
def test_check_times(
    offset: int, duration_ms: int, expected_reason: str | None
) -> None:
    end_time = TYPED_DEFAULT_ROW["start_time"] + timedelta(minutes=offset)
    df = _typed_df([{"end_time": end_time, "duration_ms": duration_ms}])

    kept, changes = check_times(df)

    assert kept.columns == TRIP_SCHEMA.names()
    assert kept["trip_id"].to_list() == ([1] if expected_reason is None else [])
    assert changes["reason"].to_list() == (
        [] if expected_reason is None else [expected_reason]
    )


def test_check_times_keeps_clock_fall_back_trip() -> None:
    # Clocks go back 02:00 -> 01:00, so a 20 min trip starting at 01:50 ends at
    # 01:10 on the naive clock. Clock gap = -2400 s; duration_ms/1000 = 1200 s;
    # 1200 - (-2400) = 3600 s, exactly CLOCK_CHANGE_SECONDS, so it is explained.
    df = _typed_df(
        [
            {
                "start_time": datetime(2023, 10, 29, 1, 50, tzinfo=UTC),
                "end_time": datetime(2023, 10, 29, 1, 10, tzinfo=UTC),
                "duration_ms": 1_200_000,
            }
        ]
    )

    kept, changes = check_times(df)

    assert kept["trip_id"].to_list() == [1]
    assert changes.height == 0


def test_check_times_still_drops_start_after_end_not_explained_by_clock_change() -> (
    None
):
    # Clock gap = -3600 s; duration_ms/1000 = 3600 s; 3600 - (-3600) = 7200 s,
    # which is 3600 s away from CLOCK_CHANGE_SECONDS, far outside the tolerance.
    df = _typed_df(
        [
            {
                "start_time": datetime(2023, 10, 29, 11, 0, tzinfo=UTC),
                "end_time": datetime(2023, 10, 29, 10, 0, tzinfo=UTC),
                "duration_ms": 3_600_000,
            }
        ]
    )

    kept, changes = check_times(df)

    assert kept.height == 0
    assert changes["reason"].to_list() == ["start_after_end"]


# fix_bike_model tests
def test_fix_bike_model_relabels_listed_bike_only() -> None:
    listed_id = MISLABELLED_EBIKE_IDS[0]
    df = _typed_df(
        [
            {"trip_id": 1, "bike_id": listed_id, "bike_model": "CLASSIC"},
            {"trip_id": 2, "bike_id": 12345, "bike_model": "CLASSIC"},
        ]
    )

    fixed, changes = fix_bike_model(df)

    assert fixed.schema == TRIP_SCHEMA
    assert fixed["bike_model"].to_list() == ["PBSC_EBIKE", "CLASSIC"]
    assert changes.height == 1
    assert changes.row(0, named=True) == {
        "trip_id": 1,
        "column": "bike_model",
        "old_value": "CLASSIC",
        "new_value": "PBSC_EBIKE",
        "action": "relabelled",
        "reason": None,
    }


# load_file
def test_load_file_loads_iso_file_into_trip_schema(tmp_path: Path) -> None:
    path = _write_csv(
        tmp_path / "trips.csv",
        [
            {"Number": "1"},
            {"Number": "2", "Start station number": "2680"},
            {"Number": "3", "Start station number": "999999"},
        ],
    )

    df, report, changes = load_file(path, KNOWN)

    assert df.schema == TRIP_SCHEMA
    assert changes.schema == CHANGES_SCHEMA

    assert report.file_name == "trips.csv"
    assert report.rows_read == 3
    assert report.rows_kept == 2
    assert report.rows_dropped == 1
    assert report.rows_cleaned == 1
    assert report.rows_kept + report.rows_dropped == report.rows_read


def test_load_file_parses_day_first_dates(tmp_path: Path) -> None:
    path = _write_csv(
        tmp_path / "trips.csv",
        [{"Start date": "07/08/2023 10:00", "End date": "07/08/2023 10:30"}],
    )

    df, _, _ = load_file(path, KNOWN)

    assert df["start_time"].to_list() == [datetime(2023, 8, 7, 10, 0)]  # noqa: DTZ001
    assert df["end_time"].to_list() == [datetime(2023, 8, 7, 10, 30)]  # noqa: DTZ001


def test_load_file_drops_row_with_empty_end_date(tmp_path: Path) -> None:
    path = _write_csv(
        tmp_path / "trips.csv",
        [{"Number": "1"}, {"Number": "2", "End date": ""}],
    )

    df, report, changes = load_file(path, KNOWN)

    assert df["trip_id"].to_list() == [1]
    assert changes["reason"].to_list() == ["missing_value"]
    assert (report.rows_read, report.rows_kept, report.rows_dropped) == (2, 1, 1)


def test_load_file_loads_duration_above_int32(tmp_path: Path) -> None:
    path = _write_csv(tmp_path / "trips.csv", [{"Total duration (ms)": "3000000000"}])

    df, _, _ = load_file(path, KNOWN)

    assert df["duration_ms"].to_list() == [3_000_000_000]


def test_load_file_raises_when_header_is_missing_a_column(tmp_path: Path) -> None:
    columns = tuple(c for c in RAW_COLUMNS if c != "Bike model")
    path = _write_csv(tmp_path / "trips.csv", [{}], columns=columns)

    with pytest.raises(ValueError, match="RAW_COLUMNS"):
        load_file(path, KNOWN)


def test_load_file_accepts_any_column_order(tmp_path: Path) -> None:
    path = _write_csv(
        tmp_path / "trips.csv", [{}], columns=tuple(reversed(RAW_COLUMNS))
    )

    df, _, _ = load_file(path, KNOWN)

    assert df.schema == TRIP_SCHEMA
    assert df.height == 1


# known_station_ids and load_trips
def test_known_station_ids_collects_exact_six_digit_ids_from_both_columns(
    tmp_path: Path,
) -> None:
    first = _write_csv(
        tmp_path / "1.csv",
        [{"Start station number": "002680", "End station number": "2680"}],
    )
    second = _write_csv(
        tmp_path / "2.csv",
        [
            {"Start station number": "abc", "End station number": "000004"},
            {"Start station number": "2680444", "End station number": "002680"},
        ],
    )

    result = known_station_ids([first, second])

    assert result == {"002680", "000004"}


def test_load_trips_raises_on_duplicate_trip_id_across_files(tmp_path: Path) -> None:
    _write_csv(tmp_path / "1.csv", [{"Number": "1"}])
    _write_csv(tmp_path / "2.csv", [{"Number": "1"}])

    with pytest.raises(ValueError, match="duplicate"):
        load_trips(tmp_path)


def test_load_trips_returns_one_report_row_per_file(tmp_path: Path) -> None:
    _write_csv(tmp_path / "1.csv", [{"Number": "1"}, {"Number": "2"}])
    _write_csv(tmp_path / "2.csv", [{"Number": "3"}])

    df, reports, changes = load_trips(tmp_path)

    assert [report.file_name for report in reports] == ["1.csv", "2.csv"]
    assert [report.rows_read for report in reports] == [2, 1]
    assert sorted(df["trip_id"].to_list()) == [1, 2, 3]
    assert df.schema == TRIP_SCHEMA
    assert changes.schema == CHANGES_SCHEMA
