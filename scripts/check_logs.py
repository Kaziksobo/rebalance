import argparse
import csv
import gzip
import os
import re
import zlib
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Literal, NamedTuple, get_args
from urllib.parse import quote

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
)

from rebalance.logger.collect import (
    CLOCK_FLOOR,
    DEFAULT_DEADLINE_S,
    DEFAULT_REQUEST_TIMEOUT_S,
    SCHEMA_VERSION,
    Settings,
    load_settings,
    looks_like_json,
)
from rebalance.paths import OUTPUTS

OFF_GRID_TOLERANCE_S = 1.0

SEARCH_FROM = Path(__file__).resolve().parent

MIN_SUCCESS_RATE = 0.98
MAX_GAP_S = 10 * 60
GAP_THRESHOLD_S = 90
ELAPSED_LIMIT_MS = int((DEFAULT_DEADLINE_S + DEFAULT_REQUEST_TIMEOUT_S) * 1000)
EXPECTED_RECORDS_PER_DAY = 1_440

ODD_RECORDS_TO_SHOW_ON_REPORT = 40

type Rule = Literal[
    "in_future",
    "off_grid",
    "not_utc",
    "elapsed_out_of_range",
    "no_status_no_error",
    "no_payload_no_error",
    "payload_ok_mismatch",
    "unexpected_schema_version",
    "status_not_http",
    # Produced by loop, not model:
    "wrong_day_file",
    "out_of_order",
    "duplicate_minute",
]

FAILING_RULES: frozenset[Rule] = frozenset(
    {
        # The sample run has expected off-grid records, so that rule is
        # intentionally informational rather than a failing check.
        "in_future",
        "not_utc",
        "elapsed_out_of_range",
        "no_status_no_error",
        "no_payload_no_error",
        "payload_ok_mismatch",
        "unexpected_schema_version",
        "status_not_http",
        "wrong_day_file",
        "out_of_order",
        "duplicate_minute",
    }
)


class FileResult(NamedTuple):
    date: date
    records: int
    successes: int
    malformed_lines: int
    first_fetched_at: datetime | None
    last_fetched_at: datetime | None
    missing_mins: tuple[datetime, ...]
    max_elapsed_ms: int | None
    read_error: str | None


class Gap(NamedTuple):
    start: datetime
    end: datetime


class OddRecord(NamedTuple):
    file: Path
    line_number: int
    fetched_at: datetime
    status: int | None
    error: str | None
    payload_ok: bool
    payload_len: int | None
    rules_broken: list[Rule]
    elapsed_ms: int


class MalformedLine(NamedTuple):
    file: Path
    line_number: int
    errors: list[str]


class Combination(NamedTuple):
    status: int | None
    error: str | None
    payload_ok: bool
    payload_is_none: bool


class RunResults(NamedTuple):
    files: list[FileResult]
    gaps: list[Gap]
    odd_records: list[OddRecord]
    malformed: list[MalformedLine]
    key_hits: list[tuple[Path, int]]
    combinations: Counter[Combination]
    missing_dates: list[date]
    bad_file_names: list[Path]


class ReportTotals(NamedTuple):
    total_successes: int
    total_records: int
    total_missing: int
    total_scheduled: int
    success_rate: float


class ScanState(NamedTuple):
    previous_fetched_at: datetime | None
    previous_success: datetime | None


def poll_is_success(error: str | None, payload_ok: bool) -> bool:
    return error is None and payload_ok


class RawRecord(BaseModel):
    """A raw record as written to disk, before any processing."""

    model_config = ConfigDict(strict=True, hide_input_in_errors=True, extra="forbid")

    schema_version: int = Field(
        ..., description="The version of the schema used for this record."
    )
    fetched_at: AwareDatetime = Field(
        ...,
        description="The timestamp when the data was fetched.",
        ge=datetime.fromtimestamp(CLOCK_FLOOR, UTC),
    )
    status: int | None = Field(
        ..., description="The HTTP status code returned by the API."
    )
    elapsed_ms: int = Field(
        ..., description="The time taken to fetch the data in milliseconds.", ge=0
    )
    error: str | None = Field(
        ...,
        description=(
            "Any label from collect.error_class describing the error that occurred."
        ),
    )
    payload_ok: bool = Field(
        ...,
        description=(
            "Cheap shape check of the payload, to ensure "
            "it starts with '[' and ends with ']'"
        ),
    )
    payload: str | None = Field(..., description="The raw response body from the API.")

    @property
    def is_success(self) -> bool:
        return poll_is_success(self.error, self.payload_ok)

    def rules_broken(self, now: datetime) -> list[Rule]:
        broken: list[Rule] = []
        if self.fetched_at > now + timedelta(minutes=1):
            broken.append("in_future")

        s = self.fetched_at.second + self.fetched_at.microsecond / 1_000_000
        if min(s, 60 - s) > OFF_GRID_TOLERANCE_S:
            broken.append("off_grid")

        if self.fetched_at.utcoffset() != timedelta(0):
            broken.append("not_utc")

        if self.elapsed_ms > ELAPSED_LIMIT_MS:
            broken.append("elapsed_out_of_range")

        if self.status is None and self.error is None:
            broken.append("no_status_no_error")

        if self.payload is None and self.error is None:
            broken.append("no_payload_no_error")

        if self.payload_ok != (
            self.payload is not None and looks_like_json(self.payload)
        ):
            broken.append("payload_ok_mismatch")

        if self.schema_version != SCHEMA_VERSION:
            broken.append("unexpected_schema_version")

        if self.status is not None and not 100 <= self.status <= 599:
            broken.append("status_not_http")
        return broken


def calculate_totals(results: RunResults) -> ReportTotals:
    total_successes = sum(file.successes for file in results.files)
    total_records = sum(file.records for file in results.files)
    total_missing = sum(len(file.missing_mins) for file in results.files)
    total_scheduled = total_records + total_missing
    success_rate = total_successes / total_scheduled if total_scheduled > 0 else 0
    return ReportTotals(
        total_successes,
        total_records,
        total_missing,
        total_scheduled,
        success_rate,
    )


def interior_day_failures(files: list[FileResult]) -> list[str]:
    if not files:
        return []

    first_date = min(file.date for file in files)
    last_date = max(file.date for file in files)
    return [
        f"{file.date} has {file.records} records (expected {EXPECTED_RECORDS_PER_DAY})"
        for file in files
        if first_date < file.date < last_date
        and file.records != EXPECTED_RECORDS_PER_DAY
    ]


def failed_checks(results: RunResults, totals: ReportTotals | None = None) -> list[str]:
    totals = totals or calculate_totals(results)

    failures: list[str] = []
    if totals.success_rate < MIN_SUCCESS_RATE:
        failures.append(
            f"success rate {totals.success_rate:.2%} (limit {MIN_SUCCESS_RATE:.2%})"
        )
    if results.key_hits:
        failures.append(f"{len(results.key_hits)} key hits")

    longest_gap = longest_gap_seconds(results.gaps)
    if longest_gap > MAX_GAP_S:
        failures.append(
            f"longest gap {longest_gap / 60:.1f} min (limit {MAX_GAP_S // 60})"
        )

    if results.missing_dates:
        failures.append(f"{len(results.missing_dates)} missing dates")
    if results.bad_file_names:
        failures.append(f"{len(results.bad_file_names)} bad file names")

    failures.extend(interior_day_failures(results.files))

    if results.malformed:
        malformed_counts: Counter[str] = Counter(
            error for line in results.malformed for error in line.errors
        )
        for error, count in malformed_counts.most_common():
            failures.append(f"{count} malformed lines ({error})")

    read_errors = [file for file in results.files if file.read_error]
    if read_errors:
        failures.append(f"{len(read_errors)} read errors")

    rule_counts: Counter[Rule] = Counter(
        rule for record in results.odd_records for rule in record.rules_broken
    )
    for rule in get_args(Rule.__value__):
        if rule in FAILING_RULES and (count := rule_counts[rule]):
            failures.append(f"{count} {rule} rule hits")

    return failures


def longest_gap_seconds(gaps: Iterable[Gap]) -> float:
    return max(
        ((gap.end - gap.start).total_seconds() for gap in gaps),
        default=0.0,
    )


def report_header(
    data_dir: Path,
    generated_at: datetime,
    csv_name: str,
    since: date | None,
) -> list[str]:
    return [
        f"Log check report generated at {generated_at.isoformat()}",
        f"Report generated by script: {Path(__file__).resolve()}",
        f"Data directory: {data_dir.resolve()}",
        f"Odd record log file: {csv_name}",
        "All times are in UTC",
        f"Files checked from: {since.isoformat() if since else 'all'}",
        (
            f"Thresholds: success rate {MIN_SUCCESS_RATE * 100}%, longest gap "
            f"{MAX_GAP_S // 60} min, gaps listed above {GAP_THRESHOLD_S} s, "
            f"off-grid {OFF_GRID_TOLERANCE_S} s, elapsed limit {ELAPSED_LIMIT_MS} ms"
        ),
    ]


def report_totals(
    results: RunResults, totals: ReportTotals, failures: list[str]
) -> list[str]:
    start_date: date | None = min((file.date for file in results.files), default=None)
    end_date: date | None = max((file.date for file in results.files), default=None)
    lines = [f"Result: {'FAIL' if failures else 'PASS'}"]
    lines.extend(f"{i}. {failure}" for i, failure in enumerate(failures, start=1))
    lines.extend(
        [
            f"No. of files: {len(results.files)} ({start_date} to {end_date})",
            f"No. of records: {totals.total_records}",
            f"No. of successes: {totals.total_successes}",
            f"No. of failures: {totals.total_records - totals.total_successes}",
            f"No. of missing minutes: {totals.total_missing}",
            (
                f"Success rate: {totals.success_rate:.2%} "
                f"({totals.total_successes} out of {totals.total_scheduled})"
            ),
        ]
    )
    return lines


def report_per_day(results: RunResults) -> list[str]:
    lines = [
        "Per-day results",
        (
            "Date        Records  Successes  Missing  Malformed  "
            "First fetched_at          Last fetched_at           Max ms  Read error"
        ),
    ]
    for file in results.files:
        first_fetched_at = (
            file.first_fetched_at.strftime("%H:%M") if file.first_fetched_at else ""
        )
        last_fetched_at = (
            file.last_fetched_at.strftime("%H:%M") if file.last_fetched_at else ""
        )
        lines.append(
            f"{file.date}  {file.records:7d}  {file.successes:9d}  "
            f"{len(file.missing_mins):7d}  {file.malformed_lines:9d}  "
            f"{first_fetched_at:<24}  {last_fetched_at:<24}  "
            f"{file.max_elapsed_ms or '':>6}  {file.read_error or ''}"
        )
    return lines


def report_gaps(results: RunResults) -> list[str]:
    reportable_gaps = [
        gap
        for gap in results.gaps
        if (gap.end - gap.start).total_seconds() > GAP_THRESHOLD_S
    ]
    lines = [f"Gaps over {GAP_THRESHOLD_S}s: {len(reportable_gaps)}"]
    for i, gap in enumerate(reportable_gaps, start=1):
        gap_duration = gap.end - gap.start
        lines.append(
            f"{i}. {gap.start:%Y-%m-%d %H:%M} to {gap.end:%Y-%m-%d %H:%M} "
            f"({gap_duration.total_seconds() / 60:.1f} min)"
        )
    longest_gap = longest_gap_seconds(results.gaps)
    lines.append(f"Longest gap between successful polls: {longest_gap / 60:.1f} min")
    return lines


def report_rule_hits(results: RunResults) -> list[str]:
    lines: list[str] = []
    key_locations = ", ".join(
        f"{file.name}:{line_number}" for file, line_number in results.key_hits[:5]
    )
    lines.append(
        f"Key hits: {len(results.key_hits)}"
        + (f" ({key_locations})" if key_locations else "")
    )
    malformed_counts: Counter[str] = Counter()
    malformed_locations: defaultdict[str, list[str]] = defaultdict(list)
    for malformed in results.malformed:
        location = f"{malformed.file.name}:{malformed.line_number}"
        for error in malformed.errors:
            malformed_counts[error] += 1
            if len(malformed_locations[error]) < 5:
                malformed_locations[error].append(location)
    lines.append(f"Malformed lines: {len(results.malformed)}")
    for error, count in malformed_counts.most_common():
        lines.append(f"{error}: {count} ({', '.join(malformed_locations[error])})")
    lines.append("Rule hits:")
    rule_counter: Counter[Rule] = Counter(
        rule for record in results.odd_records for rule in record.rules_broken
    )
    rule_locations: defaultdict[Rule, list[str]] = defaultdict(list)
    for record in results.odd_records:
        for rule in record.rules_broken:
            if len(rule_locations[rule]) < 5:
                rule_locations[rule].append(f"{record.file.name}:{record.line_number}")
    for rule in get_args(Rule.__value__):
        locations = ", ".join(rule_locations[rule])
        lines.append(
            f"{rule}: {rule_counter[rule]}" + (f" ({locations})" if locations else "")
        )
    return lines


def report_combinations(results: RunResults) -> list[str]:
    lines = [
        "Combinations",
        (
            f"{'Status':>6}  {'Error':<20}  {'Payload ok':<10}  {'No payload':<10}  "
            f"{'Count':>6}  {'Share':>6}  {'Success':>7}"
        ),
    ]
    total_combinations = sum(results.combinations.values())
    for combination, count in results.combinations.most_common():
        share = count / total_combinations
        success = (
            "yes"
            if poll_is_success(combination.error, combination.payload_ok)
            else "no"
        )
        lines.append(
            f"{combination.status or '':>6}  {combination.error or '':<20}  "
            f"{combination.payload_ok!s:<10}  {combination.payload_is_none!s:<10}  "
            f"{count:>6}  {share:>6.2%}  {success:>7}"
        )
    return lines


def report_failures_by_minute(results: RunResults) -> list[str]:
    lines = ["Failures by minute of day (two or more)"]
    failures_by_minute: defaultdict[tuple[int, int], set[date]] = defaultdict(set)
    for record in results.odd_records:
        if poll_is_success(record.error, record.payload_ok):
            continue
        minute = (record.fetched_at.hour, record.fetched_at.minute)
        failures_by_minute[minute].add(record.fetched_at.date())
    for minute, dates in sorted(
        failures_by_minute.items(), key=lambda item: (-len(item[1]), item[0])
    ):
        if len(dates) >= 2:
            lines.append(
                f"{minute[0]:02d}:{minute[1]:02d}: {len(dates)} "
                f"({', '.join(str(d) for d in sorted(dates))})"
            )
    return lines


def report_odd_records(results: RunResults) -> list[str]:
    lines = [f"Odd records: {len(results.odd_records)} (full list in csv)"]
    for i, record in enumerate(
        results.odd_records[:ODD_RECORDS_TO_SHOW_ON_REPORT], start=1
    ):
        payload_len_str = (
            "no payload"
            if record.payload_len is None
            else f"{record.payload_len:,} characters"
        )
        lines.append(
            f"{i}. {record.fetched_at:%Y-%m-%d %H:%M}  status {record.status or ''}, "
            f"{record.error or ''}, {record.elapsed_ms:,} ms, "
            f"{payload_len_str}, rules broken: {', '.join(record.rules_broken)}"
        )
    return lines


def report_file_issues(results: RunResults) -> list[str]:
    lines = [f"Missing dates: {len(results.missing_dates)}"]
    lines.extend(str(missing_date) for missing_date in results.missing_dates)
    lines.append(f"Bad file names: {len(results.bad_file_names)}")
    lines.extend(path.name for path in results.bad_file_names)
    return lines


def format_report(
    results: RunResults,
    data_dir: Path,
    generated_at: datetime,
    csv_name: str,
    since: date | None,
) -> str:
    """Format a report of the run results."""
    totals = calculate_totals(results)
    failures = failed_checks(results, totals)
    sections = [
        report_header(data_dir, generated_at, csv_name, since),
        report_totals(results, totals, failures),
        report_per_day(results),
        report_gaps(results),
        report_rule_hits(results),
        report_combinations(results),
        report_failures_by_minute(results),
        report_odd_records(results),
        report_file_issues(results),
    ]
    return "\n\n".join("\n".join(section) for section in sections) + "\n"


def write_odd_records_csv(
    output_path: Path,
    records: Iterable[OddRecord],
) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "file",
                "line_number",
                "fetched_at",
                "status",
                "error",
                "payload_ok",
                "payload_len",
                "elapsed_ms",
                "rules_broken",
            ]
        )

        for record in records:
            writer.writerow(
                [
                    record.file.name,
                    record.line_number,
                    record.fetched_at.isoformat(timespec="milliseconds"),
                    "" if record.status is None else record.status,
                    "" if record.error is None else record.error,
                    record.payload_ok,
                    "" if record.payload_len is None else record.payload_len,
                    record.elapsed_ms,
                    ";".join(record.rules_broken),
                ]
            )


def find_missing_dates(files: list[FileResult]) -> list[date]:
    dates = {file.date for file in files}
    if not dates:
        return []

    first = min(dates)
    last = max(dates)
    missing: list[date] = []

    current = first
    while current <= last:
        if current not in dates:
            missing.append(current)
        current += timedelta(days=1)

    return missing


def check_logs(
    data_dir: Path,
    now: datetime,
    api_key: str,
    since: date | None = None,
) -> RunResults:
    files: list[FileResult] = []
    gaps: list[Gap] = []
    odd_records: list[OddRecord] = []
    malformed: list[MalformedLine] = []
    key_hits: list[tuple[Path, int]] = []
    combinations: Counter[Combination] = Counter()
    bad_file_names: list[Path] = []
    state = ScanState(previous_fetched_at=None, previous_success=None)

    for path in sorted(data_dir.glob("*.jsonl.gz")):
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}\.jsonl\.gz", path.name):
            bad_file_names.append(path)
            continue
        if since is not None and date.fromisoformat(path.name[:10]) < since:
            continue

        file_results, file_gaps, state = check_file(
            path,
            now=now,
            state=state,
            api_key=api_key,
            odd_records=odd_records,
            malformed=malformed,
            key_hits=key_hits,
            combinations=combinations,
        )
        files.append(file_results)
        gaps.extend(file_gaps)

    missing_dates = find_missing_dates(files)

    return RunResults(
        files=files,
        gaps=gaps,
        odd_records=odd_records,
        malformed=malformed,
        key_hits=key_hits,
        combinations=combinations,
        missing_dates=missing_dates,
        bad_file_names=bad_file_names,
    )


def missing_minutes(
    first: datetime | None,
    last: datetime | None,
    seen: set[datetime],
) -> tuple[datetime, ...]:
    if first is None or last is None:
        return ()

    expected = first.replace(second=0, microsecond=0)
    end = last.replace(second=0, microsecond=0)
    missing: list[datetime] = []

    while expected <= end:
        if expected not in seen:
            missing.append(expected)
        expected += timedelta(minutes=1)

    return tuple(missing)


def check_file(
    path: Path,
    *,
    now: datetime,
    api_key: str,
    state: ScanState,
    odd_records: list[OddRecord],
    malformed: list[MalformedLine],
    key_hits: list[tuple[Path, int]],
    combinations: Counter[Combination],
) -> tuple[FileResult, list[Gap], ScanState]:
    records = 0
    successes = 0
    malformed_lines = 0
    first_fetched_at: datetime | None = None
    last_fetched_at: datetime | None = None
    max_elapsed_ms: int | None = None
    seen_minutes: set[datetime] = set()
    gaps: list[Gap] = []
    previous_fetched_at = state.previous_fetched_at
    previous_success = state.previous_success
    expected_date = date.fromisoformat(path.name[:10])
    read_error: str | None = None
    key_needles = {api_key, quote(api_key, safe="")}

    try:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if any(needle in line for needle in key_needles):
                    key_hits.append((path, line_number))
                try:
                    record: RawRecord = RawRecord.model_validate_json(line)
                except ValidationError as exc:
                    malformed_lines += 1
                    malformed.append(
                        MalformedLine(
                            file=path,
                            line_number=line_number,
                            errors=[
                                err["type"]
                                for err in exc.errors(
                                    include_input=False, include_url=False
                                )
                            ],
                        )
                    )
                    continue

                records += 1
                fetched_at = record.fetched_at
                first_fetched_at = first_fetched_at or fetched_at
                last_fetched_at = fetched_at
                max_elapsed_ms = max(max_elapsed_ms or 0, record.elapsed_ms)

                combination = Combination(
                    record.status,
                    record.error,
                    record.payload_ok,
                    record.payload is None,
                )
                combinations[combination] += 1

                broken: list[Rule] = record.rules_broken(now)

                if fetched_at.date() != expected_date:
                    broken.append("wrong_day_file")

                if (
                    previous_fetched_at is not None
                    and record.fetched_at < previous_fetched_at
                ):
                    broken.append("out_of_order")

                minute: datetime = fetched_at.replace(second=0, microsecond=0)
                if minute in seen_minutes:
                    broken.append("duplicate_minute")
                else:
                    seen_minutes.add(minute)

                if poll_is_success(record.error, record.payload_ok):
                    successes += 1
                    if previous_success is not None:
                        gaps.append(Gap(previous_success, record.fetched_at))
                    previous_success = record.fetched_at
                previous_fetched_at = record.fetched_at

                if broken or not record.is_success:
                    odd_records.append(
                        OddRecord(
                            file=path,
                            line_number=line_number,
                            fetched_at=record.fetched_at,
                            status=record.status,
                            error=record.error,
                            payload_ok=record.payload_ok,
                            payload_len=(
                                len(record.payload)
                                if record.payload is not None
                                else None
                            ),
                            rules_broken=broken,
                            elapsed_ms=record.elapsed_ms,
                        )
                    )
    except (OSError, EOFError, zlib.error, UnicodeDecodeError) as exc:
        read_error = type(exc).__name__

    missing_mins = missing_minutes(first_fetched_at, last_fetched_at, seen_minutes)

    file_result = FileResult(
        date=expected_date,
        records=records,
        successes=successes,
        malformed_lines=malformed_lines,
        first_fetched_at=first_fetched_at,
        last_fetched_at=last_fetched_at,
        missing_mins=missing_mins,
        max_elapsed_ms=max_elapsed_ms,
        read_error=read_error,
    )

    return (
        file_result,
        gaps,
        ScanState(
            previous_fetched_at=previous_fetched_at, previous_success=previous_success
        ),
    )


def main() -> None:
    now = datetime.now(UTC)
    settings: Settings = load_settings(search_from=SEARCH_FROM, environ=os.environ)
    parser = argparse.ArgumentParser(description="Check collected live-feed logs")
    parser.add_argument("data_dir", nargs="?", type=Path, default=None)
    parser.add_argument(
        "--test",
        action="store_true",
        help="check the repository sample logs in outputs/logsample",
    )
    parser.add_argument(
        "--since",
        type=date.fromisoformat,
        metavar="YYYY-MM-DD",
        help="only check day files on or after this UTC date",
    )
    args = parser.parse_args()
    if args.test and args.data_dir is not None:
        parser.error("--test cannot be combined with data_dir")
    if args.test:
        data_dir = OUTPUTS / "logsample"
        report_filename = "log_check_test.txt"
        odd_records_filename = "log_check_odd_records_test.csv"
    else:
        data_dir = args.data_dir or settings.data_dir
        stamp = now.strftime("%Y%m%d_%H%M%S")
        report_filename = f"log_check_{stamp}.txt"
        odd_records_filename = f"log_check_odd_records_{stamp}.csv"
    api_key: str = settings.api_key
    results = check_logs(data_dir, now, api_key, since=args.since)

    output_dir = OUTPUTS / "log_check"
    output_dir.mkdir(parents=True, exist_ok=True)

    report_path = output_dir / report_filename
    odd_records_path = output_dir / odd_records_filename

    report = format_report(
        results, data_dir, now, odd_records_filename, since=args.since
    )
    report_path.write_text(report, encoding="utf-8")

    write_odd_records_csv(odd_records_path, results.odd_records)

    failures = failed_checks(results)
    verdict = "FAIL" if failures else "PASS"
    print(f"Result: {verdict}")
    print(f"Report: {report_path}")
    print(f"Odd records CSV: {odd_records_path}")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
