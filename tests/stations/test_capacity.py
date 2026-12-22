import gzip
import json
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from rebalance.stations.capacity import (
    build_daily_table,
    build_station_table,
    files_to_process,
    parse_log_file,
    parse_log_line,
)
from rebalance.stations.schema import DAILY_SCHEMA, STATION_SCHEMA, StationRow


# parse_log_line tests
def make_station(
    terminal_name: str | None, nb_docks: str | None
) -> dict[str, list[dict[str, str]]]:
    output: list[dict[str, str]] = []
    if terminal_name is not None:
        output.append({"key": "TerminalName", "value": terminal_name})
    # Decoy: sits where a positional parser would look for NbDocks.
    output.append({"key": "NbBikes", "value": "7"})
    if nb_docks is not None:
        output.append({"key": "NbDocks", "value": nb_docks})

    return {"additionalProperties": output}


def make_line(stations, payload_ok=True):
    return json.dumps(
        {
            "fetched_at": "2026-11-08T14:34:55.048Z",
            "payload": json.dumps(stations) if payload_ok else None,
            "payload_ok": payload_ok,
        }
    )


def test_parse_log_line_two_station_payload() -> None:
    line = make_line(
        [
            make_station("001023", "20"),
            make_station("200001", "35"),
        ]
    )

    log_rows = parse_log_line(line)

    assert len(log_rows) == 2
    assert log_rows[0] == StationRow(
        day=date(2026, 11, 8), station_id="001023", docks=20
    )
    assert log_rows[1] == StationRow(
        day=date(2026, 11, 8), station_id="200001", docks=35
    )


def test_parse_log_line_failed_poll() -> None:
    line = make_line(None, payload_ok=False)

    log_rows = parse_log_line(line)

    assert log_rows == []


@pytest.mark.parametrize(
    "incomplete_station",
    [
        pytest.param(make_station("001023", None), id="missing_nb_docks"),
        pytest.param(make_station(None, "20"), id="missing_terminal_name"),
    ],
)
def test_parse_log_line_skips_incomplete_station(
    incomplete_station: dict[str, list[dict[str, str]]],
) -> None:
    # The complete neighbour shows the skip is per station, not per poll.
    line = make_line([incomplete_station, make_station("200001", "35")])

    log_rows = parse_log_line(line)

    assert log_rows == [
        StationRow(day=date(2026, 11, 8), station_id="200001", docks=35)
    ]


# build_daily_table tests
same_station_rows: list[StationRow] = [
    StationRow(day=date(2026, 11, 8), station_id="001023", docks=20),
    StationRow(day=date(2026, 11, 8), station_id="001023", docks=22),
]

same_station_expected: list[tuple[date, str, int, int, int]] = [
    (date(2026, 11, 8), "001023", 2, 20, 22)
]


def test_build_daily_table_same_station_twice_gives_one_row() -> None:
    daily_table = build_daily_table(same_station_rows)

    assert daily_table.height == 1
    assert daily_table.schema == DAILY_SCHEMA
    assert daily_table.rows() == same_station_expected


def test_build_daily_table_two_stations_same_day_give_two_rows() -> None:
    day = date(2026, 11, 8)
    # Interleaved, so a bug that groups by position or collapses stations shows up.
    two_station_rows = [
        StationRow(day=day, station_id="001023", docks=20),
        StationRow(day=day, station_id="200001", docks=35),
        StationRow(day=day, station_id="001023", docks=22),
    ]

    daily_table = build_daily_table(two_station_rows)

    assert daily_table.schema == DAILY_SCHEMA
    assert daily_table.rows() == [
        (day, "001023", 2, 20, 22),
        (day, "200001", 1, 35, 35),
    ]


# files_to_process tests
def make_paths(days: list[int]) -> list[Path]:
    paths: list[Path] = [Path(f"2026-11-{day:02d}.jsonl.gz") for day in days]
    return paths


@pytest.mark.parametrize(
    ("done_days", "file_days", "expected_days"),
    [
        pytest.param([], [1, 2, 3, 4, 5], [1, 2, 3, 4, 5], id="nothing_done"),
        pytest.param(
            [1, 2, 3], [1, 2, 3, 4, 5], [3, 4, 5], id="newest_done_plus_new_files"
        ),
        pytest.param([1, 2, 3], [1, 2, 3], [3], id="all_done_rereads_newest"),
    ],
)
def test_files_to_process(
    done_days: list[int], file_days: list[int], expected_days: list[int]
) -> None:
    done = {date(2026, 11, day) for day in done_days}

    result = files_to_process(done, make_paths(file_days))

    assert result == make_paths(expected_days)


# parse_log_file tests
def test_parse_log_file_collects_rows_from_every_line(tmp_path: Path) -> None:
    path = tmp_path / "2026-11-08.jsonl.gz"
    lines = [
        make_line([make_station("001023", "20")]),
        make_line(None, payload_ok=False),
        make_line([make_station("200001", "35")]),
    ]
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")

    rows = parse_log_file(path)

    assert rows == [
        StationRow(day=date(2026, 11, 8), station_id="001023", docks=20),
        StationRow(day=date(2026, 11, 8), station_id="200001", docks=35),
    ]


# build_station_table tests
def make_daily(rows):
    return pl.DataFrame(rows, schema=DAILY_SCHEMA, orient="row")


def test_build_station_table_constant_station_over_days() -> None:
    # Rows for 001023 on three days, all with min_docks=20 and max_docks=20.
    daily_table = make_daily(
        [
            (date(2026, 11, 8), "001023", 2, 20, 20),
            (date(2026, 11, 9), "001023", 3, 20, 20),
            (date(2026, 11, 10), "001023", 1, 20, 20),
        ]
    )

    station_table = build_station_table(daily_table)

    assert station_table.height == 1
    assert station_table.schema == STATION_SCHEMA
    assert station_table.rows() == [("001023", 20)]


def test_build_station_table_two_stations() -> None:
    daily_table = make_daily(
        [
            (date(2026, 11, 8), "200001", 2, 35, 35),
            (date(2026, 11, 8), "001023", 3, 20, 20),
            (date(2026, 11, 9), "200001", 1, 35, 35),
            (date(2026, 11, 9), "001023", 2, 20, 20),
        ]
    )
    station_table = build_station_table(daily_table)
    assert station_table.height == 2
    assert station_table.schema == STATION_SCHEMA
    assert station_table.rows() == [("001023", 20), ("200001", 35)]


def test_build_station_table_station_changes_within_day() -> None:
    daily_table = make_daily(
        [
            (date(2026, 11, 8), "001023", 2, 0, 25),
        ]
    )

    station_table = build_station_table(daily_table)

    assert station_table.schema == STATION_SCHEMA
    assert station_table.rows() == [("001023", 25)]


def test_build_station_table_station_changes_across_days() -> None:
    daily_table = make_daily(
        [
            (date(2026, 11, 8), "001023", 2, 25, 25),
            (date(2026, 11, 8), "200001", 2, 35, 35),
            (date(2026, 11, 9), "001023", 3, 27, 27),
            (date(2026, 11, 9), "200001", 3, 35, 35),
        ]
    )

    station_table = build_station_table(daily_table)

    assert station_table.schema == STATION_SCHEMA
    assert station_table.rows() == [("001023", 27), ("200001", 35)]


def test_build_station_table_station_dips_to_zero_on_one_day() -> None:
    # Mirrors the real feed: one day the station reports 0 docks, but on every
    # day it reaches its normal value, so the normal value is the capacity.
    daily_table = make_daily(
        [
            (date(2026, 11, 8), "001023", 3, 25, 25),
            (date(2026, 11, 9), "001023", 3, 0, 25),
            (date(2026, 11, 10), "001023", 3, 25, 25),
        ]
    )

    station_table = build_station_table(daily_table)

    assert station_table.schema == STATION_SCHEMA
    assert station_table.rows() == [("001023", 25)]
