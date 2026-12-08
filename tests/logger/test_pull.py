import gzip
import hashlib
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest

from rebalance.logger.pull import (
    CONNECT_ATTEMPTS,
    CONNECT_RETRY_WAIT_S,
    EXIT_FAILED,
    EXIT_OK,
    EXIT_UNREACHABLE,
    HASH_TIMEOUT_S,
    STALE_STATUS_LIMIT_S,
    TEMP_SUFFIX,
    CanConnect,
    Config,
    CopyResult,
    DayPlan,
    DayResult,
    Outcome,
    PiCommandError,
    PiFile,
    PiState,
    Runner,
    RunOutcome,
    RunReport,
    VerifyResult,
    check_host,
    copy_to_laptop,
    copy_to_onedrive,
    day_from_name,
    exit_code,
    finish_copy,
    format_manifest,
    is_complete,
    local_sizes,
    parse_listing,
    parse_manifest,
    parse_pi_now,
    parse_status,
    plan_days,
    pull_day,
    read_pi_state,
    remote_hash,
    run_pull,
    verify_copy,
)

# Real output from the Pi (outputs/logsample/pi-stat.txt), trimmed to two lines
LISTING = """\
/home/kaziksobo/logger/data/live/2026-11-08.jsonl.gz 44719884 1794182343
/home/kaziksobo/logger/data/live/2026-11-09.jsonl.gz 117374324 1794268744
"""

CONFIG = Config(
    host="pi.local",
    pi_dir="/home/kaziksobo/logger/data/live",
    local_dir=Path("/home/kaziksobo/logger/data/live"),
    onedrive_dir=Path("/home/kaziksobo/logger/data/live"),
)


# day_from_name tests
@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("2026-11-09.jsonl.gz", date(2026, 11, 9)),
        ("2026-11-09.jsonl.gz.part", None),
        ("2026-13-45.jsonl.gz", None),
        ("logger.log", None),
        ("/home/kaziksobo/logger/data/live/2026-11-09.jsonl.gz", None),
        ("2026-1-9.jsonl.gz", None),
        ("", None),
    ],
)
def test_day_from_name(name: str, expected: date | None) -> None:
    assert day_from_name(name) == expected


# parse_listing tests
def test_parse_listing_keeps_file_name_size_and_mtime() -> None:
    files: list[PiFile] = parse_listing(LISTING)

    assert files[0] == PiFile("2026-11-08.jsonl.gz", 44719884, 1794182343)
    assert len(files) == 2


def test_parse_listing_skips_blank_lines_and_non_day_files() -> None:
    listing = LISTING + "\n\nnot-a-day-file.txt 123 456\n"
    files: list[PiFile] = parse_listing(listing)

    assert len(files) == 2


def test_parse_listing_raises_on_a_line_it_cannot_read() -> None:
    listing = (
        LISTING
        + "/home/kaziksobo/logger/data/live/2026-11-10.jsonl.gz not-a-number 123\n"
    )
    with pytest.raises(ValueError, match="Malformed"):
        parse_listing(listing)


def test_parse_listing_keeps_input_order() -> None:
    listing = (
        "/home/kaziksobo/logger/data/live/2026-11-09.jsonl.gz 117374324 1794268744\n"
        "/home/kaziksobo/logger/data/live/2026-11-08.jsonl.gz 44719884 1794182343\n"
    )
    files: list[PiFile] = parse_listing(listing)

    assert files[0].name == "2026-11-09.jsonl.gz"
    assert files[1].name == "2026-11-08.jsonl.gz"


# parse_pi_now tests
def test_parse_pi_now_reads_epoch_seconds_as_utc() -> None:
    assert parse_pi_now("1794409203\n") == datetime.fromtimestamp(1794409203, tz=UTC)


def test_parse_pi_now_raises_on_bad_input() -> None:
    with pytest.raises(ValueError, match="invalid"):
        parse_pi_now("not-a-number\n")


# parse_status tests
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"last_success": 1794409203.5}', 1794409203.5),
        ('{"last_success": null}', None),
        ("{}", None),
        ("not json", None),
        ("[1, 2]", None),
        ('{"last_success": true}', None),
        ('{"last_success": "1794409203"}', None),
        ("", None),
    ],
)
def test_parse_status(text: str, expected: float | None) -> None:
    assert parse_status(text) == expected


# is_complete tests
DAY = date(2026, 11, 9)


@pytest.mark.parametrize(
    ("pi_now", "expected"),
    [
        (datetime(2026, 11, 10, 0, 9, 59, tzinfo=UTC), False),
        (datetime(2026, 11, 10, 0, 10, 0, tzinfo=UTC), True),
        (datetime(2026, 11, 9, 12, 0, 0, tzinfo=UTC), False),
        (datetime(2026, 11, 11, 0, 0, 0, tzinfo=UTC), True),
        (datetime(2026, 11, 8, 0, 0, 0, tzinfo=UTC), False),
    ],
)
def test_is_complete_boundary(pi_now: datetime, expected: bool) -> None:
    assert is_complete(DAY, pi_now) == expected


# parse_manifest and format_manifest tests
HASH_A = "a" * 64
HASH_B = "b" * 64
NAME_09 = "2026-11-09.jsonl.gz"
NAME_10 = "2026-11-10.jsonl.gz"


def test_parse_manifest_reads_hash_and_name() -> None:
    text = f"{HASH_A}  {NAME_09}\n{HASH_B}  {NAME_10}\n"

    assert parse_manifest(text) == {NAME_09: HASH_A, NAME_10: HASH_B}


def test_parse_manifest_keeps_only_the_file_name_of_a_path() -> None:
    text = f"{HASH_A}  /home/kaziksobo/logger/data/live/{NAME_09}\n"

    assert parse_manifest(text) == {NAME_09: HASH_A}


def test_parse_manifest_skips_blank_lines() -> None:
    assert parse_manifest(f"\n{HASH_A}  {NAME_09}\n\n") == {NAME_09: HASH_A}


@pytest.mark.parametrize(
    "line",
    [
        f"{'a' * 63}  {NAME_09}",  # hash too short
        f"{'G' * 64}  {NAME_09}",  # not hex
        f"{HASH_A} {NAME_09}",  # one space
        "garbage",
    ],
)
def test_parse_manifest_raises_on_a_malformed_line(line: str) -> None:
    with pytest.raises(ValueError, match="Malformed"):
        parse_manifest(line)


def test_format_manifest_sorts_by_name_and_ends_with_a_newline() -> None:
    text = format_manifest({NAME_10: HASH_B, NAME_09: HASH_A})

    assert text == f"{HASH_A}  {NAME_09}\n{HASH_B}  {NAME_10}\n"


def test_manifest_round_trips() -> None:
    manifest = {NAME_09: HASH_A, NAME_10: HASH_B}

    assert parse_manifest(format_manifest(manifest)) == manifest


# plan_days tests
NOW = datetime(
    2026, 11, 12, 12, 0, tzinfo=UTC
)  # 9 and 10 Nov are complete, 12 Nov is not


def pi_file(day: str, size: int = 100) -> PiFile:
    return PiFile(f"{day}.jsonl.gz", size, 0)


def pi_state(*files: PiFile) -> PiState:
    return PiState(now=NOW, files=list(files), status_last_success=None)


def test_plan_days_a_day_missing_everywhere_needs_both_copies() -> None:
    file = pi_file("2026-11-09")

    plan = plan_days(pi_state(file), laptop={}, onedrive={})

    assert plan == [DayPlan(file, date(2026, 11, 9), True, True, False)]


def test_plan_days_a_day_missing_only_from_onedrive() -> None:
    file = pi_file("2026-11-09")

    plan = plan_days(pi_state(file), laptop={file.name: 100}, onedrive={})

    assert plan == [DayPlan(file, date(2026, 11, 9), False, True, False)]


def test_plan_days_omits_a_day_that_has_both_copies() -> None:
    file = pi_file("2026-11-09")

    plan = plan_days(pi_state(file), {file.name: 100}, {file.name: 100})

    assert plan == []


def test_plan_days_skips_incomplete_days_and_non_day_files() -> None:
    today = pi_file("2026-11-12")
    other = PiFile("logger.log", 5, 0)

    assert plan_days(pi_state(today, other), {}, {}) == []


def test_plan_days_flags_a_size_mismatch_without_asking_for_a_copy() -> None:
    file = pi_file("2026-11-09")

    plan = plan_days(pi_state(file), {file.name: 99}, {file.name: 100})

    assert plan == [DayPlan(file, date(2026, 11, 9), False, False, True)]


def test_plan_days_returns_the_oldest_day_first() -> None:
    newer, older = pi_file("2026-11-10"), pi_file("2026-11-09")

    plan = plan_days(pi_state(newer, older), {}, {})

    assert [p.file.name for p in plan] == [older.name, newer.name]


# check_host tests
def make_connect(*results: bool) -> tuple[CanConnect, list[tuple[str, int, float]]]:
    calls: list[tuple[str, int, float]] = []
    outcomes = iter(results)

    def can_connect(host: str, port: int, timeout: float) -> bool:
        calls.append((host, port, timeout))
        return next(outcomes)

    return can_connect, calls


def test_check_host_succeeds_first_time_without_sleeping() -> None:
    can_connect, calls = make_connect(True)
    sleeps: list[float] = []

    assert check_host(CONFIG, can_connect, sleeps.append) is True
    assert len(calls) == 1
    assert sleeps == []


def test_check_host_retries_then_succeeds() -> None:
    can_connect, calls = make_connect(False, False, True)
    sleeps: list[float] = []

    assert check_host(CONFIG, can_connect, sleeps.append) is True
    assert len(calls) == 3
    assert sleeps == [CONNECT_RETRY_WAIT_S] * 2


def test_check_host_gives_up_without_a_trailing_sleep() -> None:
    can_connect, calls = make_connect(*[False] * CONNECT_ATTEMPTS)
    sleeps: list[float] = []

    assert check_host(CONFIG, can_connect, sleeps.append) is False
    assert len(calls) == CONNECT_ATTEMPTS
    assert len(sleeps) == CONNECT_ATTEMPTS - 1


# read_pi_state tests
def ok(stdout: str = "") -> RunOutcome:
    return RunOutcome(return_code=0, stdout=stdout, stderr="")


def failed(stderr: str = "boom") -> RunOutcome:
    return RunOutcome(return_code=1, stdout="", stderr=stderr)


def make_runner(*, now: RunOutcome, listing: RunOutcome, status: RunOutcome) -> Runner:
    def run(argv: list[str], timeout: float) -> RunOutcome:
        command = argv[-1]
        if command.startswith("date"):
            return now
        if command.startswith("stat"):
            return listing
        return status

    return run


def test_read_pi_state_assembles_the_three_outputs() -> None:
    run = make_runner(
        now=ok("1799000000\n"),
        listing=ok(LISTING),
        status=ok('{"last_success": 1798999990.5}'),
    )

    state = read_pi_state(CONFIG, run)

    assert state.now == datetime.fromtimestamp(1799000000, tz=UTC)
    assert state.files == parse_listing(LISTING)
    assert state.status_last_success == 1798999990.5


def test_read_pi_state_tolerates_a_missing_status_file() -> None:
    run = make_runner(now=ok("1799000000\n"), listing=ok(LISTING), status=failed())

    assert read_pi_state(CONFIG, run).status_last_success is None


@pytest.mark.parametrize("broken", ["now", "listing"])
def test_read_pi_state_raises_when_a_required_command_fails(broken: str) -> None:
    run = make_runner(
        now=failed() if broken == "now" else ok("1799000000\n"),
        listing=failed() if broken == "listing" else ok(LISTING),
        status=ok("{}"),
    )

    with pytest.raises(PiCommandError):
        read_pi_state(CONFIG, run)


# verify_copy tests
# verify_copy tests
DATA = b"hello day file"
DATA_SHA = hashlib.sha256(DATA).hexdigest()


def test_verify_copy_accepts_a_matching_file(tmp_path: Path) -> None:
    path = tmp_path / NAME_09
    path.write_bytes(DATA)

    assert verify_copy(path, len(DATA), DATA_SHA) == VerifyResult(True, True, None)


def test_verify_copy_rejects_a_missing_file(tmp_path: Path) -> None:
    result = verify_copy(tmp_path / NAME_09, len(DATA), DATA_SHA)

    assert result == VerifyResult(False, False, None)


def test_verify_copy_rejects_a_wrong_size(tmp_path: Path) -> None:
    path = tmp_path / NAME_09
    path.write_bytes(DATA)

    assert verify_copy(path, len(DATA) + 1, DATA_SHA) == VerifyResult(
        False, False, None
    )


def test_verify_copy_rejects_a_wrong_hash(tmp_path: Path) -> None:
    path = tmp_path / NAME_09
    path.write_bytes(DATA)

    assert verify_copy(path, len(DATA), HASH_B) == VerifyResult(True, False, None)


# remote_hash tests
def recording_runner(
    outcome: RunOutcome,
) -> tuple[Runner, list[tuple[list[str], float]]]:
    calls: list[tuple[list[str], float]] = []

    def run(argv: list[str], timeout: float) -> RunOutcome:
        calls.append((argv, timeout))
        return outcome

    return run, calls


def test_remote_hash_returns_the_hash_for_the_file() -> None:
    run, calls = recording_runner(ok(f"{HASH_A}  {CONFIG.pi_dir}/{NAME_09}\n"))

    assert remote_hash(CONFIG, run, NAME_09) == HASH_A

    argv, timeout = calls[0]
    assert "nice" in argv[-1]
    assert f"{CONFIG.pi_dir}/{NAME_09}" in argv[-1]
    assert timeout == HASH_TIMEOUT_S


def test_remote_hash_raises_when_the_command_fails() -> None:
    run, _ = recording_runner(failed("No such file"))

    with pytest.raises(PiCommandError):
        remote_hash(CONFIG, run, NAME_09)


def test_remote_hash_raises_when_the_output_is_for_another_file() -> None:
    run, _ = recording_runner(ok(f"{HASH_A}  {CONFIG.pi_dir}/{NAME_10}\n"))

    with pytest.raises(PiCommandError):
        remote_hash(CONFIG, run, NAME_09)


def test_remote_hash_rejects_a_name_that_is_not_a_day_file() -> None:
    run, calls = recording_runner(ok())

    with pytest.raises(ValueError, match="day file"):
        remote_hash(CONFIG, run, "x; rm -rf ~")

    assert calls == []


# copy tests
GZ = gzip.compress(b"row 1\nrow 2\n")
GZ_SHA = hashlib.sha256(GZ).hexdigest()
GZ_FILE = PiFile(NAME_09, len(GZ), 0)


def dirs(tmp_path: Path) -> Config:
    return CONFIG._replace(
        local_dir=tmp_path / "laptop", onedrive_dir=tmp_path / "onedrive"
    )


def scp_writing(
    data: bytes, *, return_code: int = 0, stderr: str = ""
) -> tuple[Runner, list[list[str]]]:
    calls: list[list[str]] = []

    def run(argv: list[str], timeout: float) -> RunOutcome:
        calls.append(argv)
        Path(argv[-1]).write_bytes(data)
        return RunOutcome(return_code=return_code, stdout="", stderr=stderr)

    return run, calls


# finish_copy tests
def test_finish_copy_promotes_a_good_file(tmp_path: Path) -> None:
    part, final = tmp_path / (NAME_09 + TEMP_SUFFIX), tmp_path / NAME_09
    part.write_bytes(GZ)

    result = finish_copy(part, final, GZ_FILE, GZ_SHA)

    assert result == CopyResult("copied", None, None)
    assert final.read_bytes() == GZ
    assert not part.exists()


@pytest.mark.parametrize(
    ("file", "sha", "expected_error"),
    [
        (PiFile(NAME_09, len(GZ) + 1, 0), GZ_SHA, "Size mismatch"),
        (GZ_FILE, HASH_B, "Hash mismatch"),
    ],
)
def test_finish_copy_rejects_a_bad_copy_and_cleans_up(
    tmp_path: Path, file: PiFile, sha: str, expected_error: str
) -> None:
    part, final = tmp_path / (NAME_09 + TEMP_SUFFIX), tmp_path / NAME_09
    part.write_bytes(GZ)

    result = finish_copy(part, final, file, sha)

    assert result.outcome == "failed"
    assert result.error is not None
    assert expected_error in result.error
    assert not part.exists()
    assert not final.exists()


@pytest.mark.parametrize(
    "data",
    [GZ[:-5], b"not gzip at all", GZ[:10] + bytes([0xFF]) * (len(GZ) - 18) + GZ[-8:]],
    ids=["truncated", "not-gzip", "corrupt-body"],
)
def test_finish_copy_keeps_a_corrupt_gzip(tmp_path: Path, data: bytes) -> None:
    part, final = tmp_path / (NAME_09 + TEMP_SUFFIX), tmp_path / NAME_09
    part.write_bytes(data)
    file = PiFile(NAME_09, len(data), 0)  # size and hash match, only the gzip is bad

    result = finish_copy(part, final, file, hashlib.sha256(data).hexdigest())

    assert result.outcome == "copied"
    assert result.gzip_error is not None
    assert result.error is None
    assert final.read_bytes() == data
    assert not part.exists()


# copy_to_laptop tests
def test_copy_to_laptop_copies_and_verifies(tmp_path: Path) -> None:
    config = dirs(tmp_path)
    run, calls = scp_writing(GZ)

    result = copy_to_laptop(config, run, GZ_FILE, GZ_SHA)

    assert result.outcome == "copied"
    assert (config.local_dir / NAME_09).read_bytes() == GZ
    assert not (config.local_dir / (NAME_09 + TEMP_SUFFIX)).exists()
    argv = calls[0]
    assert argv[0] == "scp"
    assert argv[-2] == f"{config.host}:{config.pi_dir}/{NAME_09}"
    assert argv[-1].endswith(TEMP_SUFFIX)


def test_copy_to_laptop_cleans_up_when_scp_fails(tmp_path: Path) -> None:
    config = dirs(tmp_path)
    run, _ = scp_writing(GZ[:10], return_code=1, stderr="connection lost")

    result = copy_to_laptop(config, run, GZ_FILE, GZ_SHA)

    assert result.outcome == "failed"
    assert result.error is not None
    assert "connection lost" in result.error
    assert list(config.local_dir.iterdir()) == []


def test_copy_to_laptop_replaces_a_stale_part_file(tmp_path: Path) -> None:
    config = dirs(tmp_path)
    config.local_dir.mkdir()
    (config.local_dir / (NAME_09 + TEMP_SUFFIX)).write_bytes(b"junk from a crash")
    run, _ = scp_writing(GZ)

    assert copy_to_laptop(config, run, GZ_FILE, GZ_SHA).outcome == "copied"


def test_copy_to_laptop_fails_the_day_when_local_dir_is_a_file(tmp_path: Path) -> None:
    config = dirs(tmp_path)
    config.local_dir.write_bytes(b"a file where the folder should be")

    def never_run(argv: list[str], timeout: float) -> RunOutcome:
        raise AssertionError("scp must not run when the folder can't be made")

    result = copy_to_laptop(config, never_run, GZ_FILE, GZ_SHA)

    assert result.outcome == "failed"
    assert result.error is not None
    assert "Failed to copy to laptop" in result.error


def test_copy_to_laptop_fails_the_day_when_the_runner_raises_oserror(
    tmp_path: Path,
) -> None:
    config = dirs(tmp_path)

    def broken(argv: list[str], timeout: float) -> RunOutcome:
        raise OSError("boom")

    result = copy_to_laptop(config, broken, GZ_FILE, GZ_SHA)

    assert result == CopyResult("failed", None, "Failed to copy to laptop: boom")
    assert not list(config.local_dir.glob("*.part"))


# copy_to_onedrive tests
def test_copy_to_onedrive_copies_the_laptop_file(tmp_path: Path) -> None:
    config = dirs(tmp_path)
    config.local_dir.mkdir()
    (config.local_dir / NAME_09).write_bytes(GZ)

    result = copy_to_onedrive(config, GZ_FILE, GZ_SHA)

    assert result.outcome == "copied"
    assert (config.onedrive_dir / NAME_09).read_bytes() == GZ
    assert not (config.onedrive_dir / (NAME_09 + TEMP_SUFFIX)).exists()


def test_copy_to_onedrive_fails_when_the_laptop_file_is_missing(tmp_path: Path) -> None:
    config = dirs(tmp_path)

    result = copy_to_onedrive(config, GZ_FILE, GZ_SHA)

    assert result.outcome == "failed"
    assert result.error is not None
    assert "OneDrive" in result.error
    assert list(config.onedrive_dir.iterdir()) == []


# pull_day tests
PLAN_DAY = date(2026, 11, 9)


def pi_runner(
    *, hash_out: RunOutcome | None = None, scp_fails: bool = False
) -> tuple[Runner, list[list[str]]]:
    calls: list[list[str]] = []

    def run(argv: list[str], timeout: float) -> RunOutcome:
        calls.append(argv)
        if argv[0] == "ssh":
            return hash_out or ok(f"{GZ_SHA}  {CONFIG.pi_dir}/{NAME_09}\n")
        if scp_fails:
            return failed("connection lost")
        Path(argv[-1]).write_bytes(GZ)
        return ok()

    return run, calls


def day_plan(*, laptop: bool, onedrive: bool) -> DayPlan:
    return DayPlan(GZ_FILE, PLAN_DAY, laptop, onedrive, False)


def test_pull_day_copies_to_both_with_one_hash_call(tmp_path: Path) -> None:
    config = dirs(tmp_path)
    run, calls = pi_runner()

    result = pull_day(config, run, day_plan(laptop=True, onedrive=True))

    assert result == DayResult(PLAN_DAY, "copied", "copied", None, None)
    assert (config.local_dir / NAME_09).read_bytes() == GZ
    assert (config.onedrive_dir / NAME_09).read_bytes() == GZ
    assert [c[0] for c in calls] == ["ssh", "scp"]


def test_pull_day_onedrive_only_copies_from_the_laptop_file(tmp_path: Path) -> None:
    config = dirs(tmp_path)
    config.local_dir.mkdir()
    (config.local_dir / NAME_09).write_bytes(GZ)
    run, calls = pi_runner()

    result = pull_day(config, run, day_plan(laptop=False, onedrive=True))

    assert result == DayResult(PLAN_DAY, "present", "copied", None, None)
    assert "scp" not in [c[0] for c in calls]


def test_pull_day_laptop_only_leaves_onedrive_present(tmp_path: Path) -> None:
    config = dirs(tmp_path)
    run, _ = pi_runner()

    result = pull_day(config, run, day_plan(laptop=True, onedrive=False))

    assert result == DayResult(PLAN_DAY, "copied", "present", None, None)
    assert not config.onedrive_dir.exists()


def test_pull_day_skips_onedrive_when_the_laptop_copy_fails(tmp_path: Path) -> None:
    config = dirs(tmp_path)
    run, _ = pi_runner(scp_fails=True)

    result = pull_day(config, run, day_plan(laptop=True, onedrive=True))

    assert (result.laptop, result.onedrive) == ("failed", "skipped")
    assert result.error is not None
    assert not (config.onedrive_dir / NAME_09).exists()


def test_pull_day_reports_a_failed_hash_call_without_copying(tmp_path: Path) -> None:
    config = dirs(tmp_path)
    run, calls = pi_runner(hash_out=failed("No such file"))

    result = pull_day(config, run, day_plan(laptop=True, onedrive=True))

    assert (result.laptop, result.onedrive) == ("failed", "skipped")
    assert result.error is not None
    assert "No such file" in result.error
    assert "scp" not in [c[0] for c in calls]


def test_pull_day_keeps_the_laptop_copy_when_onedrive_is_unavailable(
    tmp_path: Path,
) -> None:
    blocked = tmp_path / "blocked"
    blocked.write_text("a file where the OneDrive folder should be")
    config = dirs(tmp_path)._replace(onedrive_dir=blocked)
    run, _ = pi_runner()

    result = pull_day(config, run, day_plan(laptop=True, onedrive=True))

    assert (result.laptop, result.onedrive) == ("copied", "failed")
    assert (config.local_dir / NAME_09).exists()


# local_sizes tests
def test_local_sizes_returns_empty_for_a_missing_folder(tmp_path: Path) -> None:
    assert local_sizes(tmp_path / "nope") == {}


def test_local_sizes_counts_only_day_files(tmp_path: Path) -> None:
    (tmp_path / NAME_09).write_bytes(b"abc")
    (tmp_path / (NAME_10 + TEMP_SUFFIX)).write_bytes(b"partial")
    (tmp_path / "notes.txt").write_bytes(b"x")

    assert local_sizes(tmp_path) == {NAME_09: 3}


# run_pull tests
LIST_09 = f"{CONFIG.pi_dir}/{NAME_09} {len(GZ)} 0\n"
FRESH_STATUS = ok(f'{{"last_success": {NOW.timestamp() - 60}}}')


def pi_world(
    *,
    listing: str = LIST_09,
    status: RunOutcome = FRESH_STATUS,
    clock_fails: bool = False,
) -> tuple[Runner, list[list[str]]]:
    calls: list[list[str]] = []

    def run(argv: list[str], timeout: float) -> RunOutcome:
        calls.append(argv)
        if argv[0] == "scp":
            Path(argv[-1]).write_bytes(GZ)
            return ok()
        command = argv[-1]
        if command.startswith("date"):
            return (
                failed("no route") if clock_fails else ok(f"{int(NOW.timestamp())}\n")
            )
        if command.startswith("stat"):
            return ok(listing)
        if command.startswith("cat"):
            return status
        return ok(f"{GZ_SHA}  {CONFIG.pi_dir}/{NAME_09}\n")  # nice ... sha256sum

    return run, calls


def reachable(host: str, port: int, timeout: float) -> bool:
    return True


def unreachable(host: str, port: int, timeout: float) -> bool:
    return False


def no_sleep(seconds: float) -> None:
    return None


def test_run_pull_reports_an_unreachable_pi_without_running_anything(
    tmp_path: Path,
) -> None:
    def never_run(argv: list[str], timeout: float) -> RunOutcome:
        raise AssertionError("run must not be called")

    report = run_pull(dirs(tmp_path), never_run, unreachable, no_sleep)

    assert report.host_check == "unreachable"
    assert report.results == []


def test_run_pull_reports_ssh_failed_when_the_pi_state_cannot_be_read(
    tmp_path: Path,
) -> None:
    run, _ = pi_world(clock_fails=True)

    report = run_pull(dirs(tmp_path), run, reachable, no_sleep)

    assert report.host_check == "ssh_failed"
    assert report.results == []
    assert len(report.warnings) == 1


def test_run_pull_copies_a_missing_day_to_both_folders(tmp_path: Path) -> None:
    config = dirs(tmp_path)
    run, _ = pi_world()

    report = run_pull(config, run, reachable, no_sleep)

    assert report.host_check == "ok"
    assert report.pi_now == NOW
    assert report.results == [
        DayResult(date(2026, 11, 9), "copied", "copied", None, None)
    ]
    assert report.warnings == []
    assert (config.local_dir / NAME_09).read_bytes() == GZ
    assert (config.onedrive_dir / NAME_09).read_bytes() == GZ


def test_run_pull_does_nothing_the_second_time(tmp_path: Path) -> None:
    config = dirs(tmp_path)
    run, calls = pi_world()
    run_pull(config, run, reachable, no_sleep)
    calls.clear()

    report = run_pull(config, run, reachable, no_sleep)

    assert report.results == []
    assert "scp" not in [c[0] for c in calls]


def test_run_pull_reports_a_size_mismatch_without_copying(tmp_path: Path) -> None:
    config = dirs(tmp_path)
    config.local_dir.mkdir()
    config.onedrive_dir.mkdir()
    (config.local_dir / NAME_09).write_bytes(b"wrong size")
    (config.onedrive_dir / NAME_09).write_bytes(GZ)
    run, calls = pi_world()

    report = run_pull(config, run, reachable, no_sleep)

    assert report.results == []
    assert report.size_mismatches == [
        DayPlan(GZ_FILE, date(2026, 11, 9), False, False, True)
    ]
    assert "scp" not in [c[0] for c in calls]


@pytest.mark.parametrize(
    "status",
    [
        ok(f'{{"last_success": {NOW.timestamp() - STALE_STATUS_LIMIT_S - 1}}}'),
        failed("No such file"),
    ],
    ids=["stale", "missing"],
)
def test_run_pull_warns_when_the_logger_status_is_stale_or_missing(
    tmp_path: Path, status: RunOutcome
) -> None:
    run, _ = pi_world(status=status)

    report = run_pull(dirs(tmp_path), run, reachable, no_sleep)

    assert len(report.warnings) == 1


# exit_code tests
def report(**overrides: Any) -> RunReport:
    """A clean, successful RunReport; override any field to make it something else."""
    fields: dict[str, Any] = {
        "host_check": "ok",
        "pi_now": NOW,
        "results": [],
        "size_mismatches": [],
        "warnings": [],
    }
    return RunReport(**(fields | overrides))


def day_result(
    laptop: Outcome = "copied",
    onedrive: Outcome = "copied",
    gzip_error: str | None = None,
) -> DayResult:
    return DayResult(
        day=PLAN_DAY,
        laptop=laptop,
        onedrive=onedrive,
        gzip_error=gzip_error,
        error=None,
    )


@pytest.mark.parametrize(
    ("run_report", "expected"),
    [
        (report(results=[day_result()]), EXIT_OK),
        (report(results=[day_result(gzip_error="invalid gzip")]), EXIT_FAILED),
        (report(host_check="unreachable", pi_now=None), EXIT_UNREACHABLE),
        (report(host_check="ssh_failed", pi_now=None), EXIT_UNREACHABLE),
        (
            report(results=[day_result(laptop="failed", onedrive="skipped")]),
            EXIT_FAILED,
        ),
        (report(results=[day_result(onedrive="failed")]), EXIT_FAILED),
        (
            report(size_mismatches=[DayPlan(GZ_FILE, PLAN_DAY, False, False, True)]),
            EXIT_FAILED,
        ),
    ],
    ids=[
        "ok",
        "gzip_error",
        "unreachable",
        "ssh_failed",
        "laptop_failed",
        "onedrive_failed",
        "size_mismatch",
    ],
)
def test_exit_code(run_report: RunReport, expected: int) -> None:
    assert exit_code(run_report) == expected
